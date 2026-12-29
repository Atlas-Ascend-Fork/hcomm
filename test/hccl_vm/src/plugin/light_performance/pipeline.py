#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""性能仿真共享 pipeline: db → 任务图 → 仿真 → perf_profiling.json。

供两个入口复用 (设计文档 3.1 节):
    - 仓库根目录 run_perf_sim.py              源码树手动入口 (argparse)
    - light_performance/main.py               安装树 @estimate 插件入口 (manifest setting)

完整串联端到端流程 (设计文档 1.1 节):
    ① db_reader 读取 hccl_vm_data.db (第 4 章)
    ② graph_builder 成图 (SQE 映射 + CCU 微码展开, 第 5、6 章)
    ③ HcclSimulator 性能仿真 (第 7 章)
    ④ 调用 export_trace() 生成 perf_profiling.json (Chrome tracing 格式,
       多算子按 pid 分进程组)
"""

from __future__ import annotations

import json
import os

from .__main__ import _find_ranktable
from .db_reader import (build_rank_index, drop_collection_ops,
                        load_op_executions, load_pair_jetty_counts,
                        load_port_roles, load_port_type, load_soc_version,
                        resolve_group_jetty_num)
from .device_spec import load_bandwidth_spec_for_soc
from .graph_builder import GraphBuilder, _DATA_TYPE_NAMES
from .graph_dumper import dump_group
from .simulator.bandwidth_profile import BandwidthProfileSet
from .simulator.config import SimConfig
from .simulator.input_builder import load_config
from .simulator.report import export_trace, generate_report
from .simulator.simulator import HcclSimulator
from .simulator.task_model import TRANSFER_TYPES
from .simulator.topo_resolver import TopoResolver
from .sqe_group_merge import merge_sqe_group_tasks, merge_dpu_write_sequences

# HcclCMDType (checker/header/external/hccl_types.h) 常见值 → 名称
OP_NAMES = {0: "INVALID", 1: "BROADCAST", 2: "ALLREDUCE", 3: "REDUCE",
            4: "SEND", 5: "RECEIVE", 6: "ALLGATHER", 7: "REDUCE_SCATTER",
            8: "ALLTOALLV", 9: "ALLTOALLVC", 10: "ALLTOALL", 11: "GATHER",
            12: "SCATTER", 13: "BATCH_SEND_RECV", 16: "ALLGATHER_V",
            17: "REDUCE_SCATTER_V", 20: "HALF_ALLTOALLV", 100: "FINALIZE",
            102: "INIT", 103: "BARRIER"}


def _dtype_name(data_type: int) -> str:
    return _DATA_TYPE_NAMES.get(data_type, f"type{data_type}")


def build_op_summary(group, result, op_name: str, task_count: int = 0) -> dict:
    """组装算子综合信息 (每轮 comm_iter 的 trace 首行)。

    args 字段: 算法选择结果 (opDetails.algorithmName, 日志截取回填)、
    数据类型、数据量 (元素数, V2 布局的 AllToAll/AllToAllV/AllToAllVC
    为收发两侧, 其余算子为 count)、task_count (成图后任务总数; CCU 模式
    即微码指令翻译成 task 图后的数量) 及 op 上下文; 算子起始时间与整体
    持续时间由汇总切片自身的 ts/dur 承载 (取任务最早 start 到最晚 end)。
    """
    tasks = [t for t in result["tasks"]
             if t.start_time >= 0 and t.end_time >= 0]
    if tasks:
        start_s = min(t.start_time for t in tasks)
        wall_us = round((max(t.end_time for t in tasks) - start_s) * 1e6, 3)
        start_us = round(start_s * 1e6, 3)
    else:
        start_us = 0.0
        wall_us = 0.0

    algorithm_name = group.algorithm_name or "unknown"
    if group.op_type in (8, 9, 10):  # AllToAllV/AllToAllVC/AllToAll (V2 布局)
        data_type = (f"send={_dtype_name(group.send_data_type)}, "
                     f"recv={_dtype_name(group.recv_data_type)}")
        data_count = (f"send={group.send_count}, "
                      f"recv={group.recv_count}")
    else:
        data_type = _dtype_name(group.data_type)
        data_count = f"{group.data_size}"

    args = {
        "algorithm_name": algorithm_name,
        "op_type": op_name,
        "data_type": data_type,
        "data_count": data_count,
        "task_count": task_count,
        "comm_id": group.comm_id,
        "op_iter": group.op_iter,
        "rank": group.rank_id,
        "rank_size": group.rank_size,
    }
    if group.mem_info is not None:
        args["input_bytes"] = group.mem_info.input_size
        args["output_bytes"] = group.mem_info.output_size
        # 算法带宽(GB/s): 取 input/output 较大值作为算法数据量 (gather 型取
        # output, scatter 型取 input, 对称型二者相等), 除以算子 Wall Duration。
        # 与 task_model.bandwidth_gbs 同公式: bytes / us / 1000 → GB/s。
        data_bytes = max(group.mem_info.input_size, group.mem_info.output_size)
        if wall_us > 0 and data_bytes > 0:
            args["alg_bw(GB/s)"] = round(data_bytes / wall_us / 1000.0, 4)
        else:
            args["alg_bw(GB/s)"] = 0.0
    return {
        "name": f"{op_name} | {algorithm_name}",
        "start_us": start_us,
        "wall_duration_us": wall_us,
        "args": args,
    }


def run_perf_pipeline(
    db_path: str,
    out_path: str,
    *,
    config_path: str = None,
    bw_profile_path: str = None,
    ranktable_path: str = None,
    device_spec_dir: str = None,
    device: int = None,
    iter_filter: int = None,
    jetty_num: int = None,
    port_type: str = None,
    soc_version: str = None,
    trace_dir: str = None,
    dump_dir: str = None,
    max_trace_events: int = 0,
    verbose: bool = False,
    summary_only: bool = False,
    exclude_collection_ops: bool = True,
) -> int:
    """端到端仿真: 逐算子成图 + 仿真, 汇总输出 perf_profiling.json。

    Args:
        db_path: hccl_vm_data.db 路径 (必填)
        out_path: perf_profiling.json 输出路径 (必填)
        config_path / bw_profile_path: 可选调试覆盖 JSON (legacy 格式兼容,
            第 7.2 节, 单位 us/GBps); 缺省 None = 不加载。仿真参数唯一权威
            已迁至 device yaml bandwidth 段 (notify 时延/带宽/利用率标定),
            原随包 sim_config.json / bw_profile.json 已删除
        ranktable_path: 拓扑文件 (缺省取 db 同目录 ranktable.json;
            存在走网任务且无拓扑时该算子跳过仿真)
        device_spec_dir: device yaml 目录覆盖 (缺省自动定位
            <installRoot>/config/device, 源码树回退
            asset/cluster_model/config/device, 见 device_spec.py)
        device: 单 rank 成图的目标 deviceId (缺省取 opDetails 首个设备)
        iter_filter: 仅仿真指定 opIter 的算子 (缺省全部)
        jetty_num: 覆盖 db 解析的 UB 多 channel(jetty)数; 缺省 None 时按
            "db 实际值 (任务 jettyId 命中 > CCU 图搬运命中 > RaJetty >
            CcuChannelTab) 优先, env 落库值 (opDetails.ubMultiChannelNum,
            proxy 读 HCCL_UB_MULTI_CHANNEL_NUM) 仅旧库兜底; 现代 db 绝不
            回退 env, 无多 jetty 证据时按单 jetty 折算并告警"逐算子折算
            (resolve_group_jetty_num)
        port_type: 覆盖 db 落库的端口类型 (Server.port_type, x2/x4);
            缺省 None 即读 db 值 (旧库无该列时默认 x4)。作为 device yaml
            速率表 port_gbps[linktype][port_type] 的宽度键; ascend950
            只有 x4 端口, x2 组合缺失报错 (simulator/config.py)
        soc_version: 覆盖 db 落库的芯片版本 (Device.soc_version, 如
            Ascend950DT_95A1/Ascend960); 缺省 None 即读 db 值 (旧库无该列时
            默认 Ascend950)。按大小写不敏感最长前缀匹配 device yaml
            (device_spec.match_device_spec), 零命中报错
        trace_dir: 额外输出单算子 Chrome tracing (每算子一个文件)
        dump_dir: 额外输出任务图 dump (DOT/JSON, 每算子)
        max_trace_events: trace 事件上限 (0=全部)
        verbose / summary_only: 任务级明细 / 仅汇总
        exclude_collection_ops: 剔除嵌套的 warmup/收集算子 (缺省 True)。判据
            对齐 store PR1279 并推广到多主算子: opIter 为开始序、endSeq 为
            完成序, 主算子先开始后完成, 嵌套 warmup 后开始先完成; alltoall
            系按 opIter/endSeq 嵌套关系剔除 warmup, 仅保留主算子任务序列,
            主算子调 N 次保留 N 个。仅作用于本性能仿真 pipeline, checker/
            runner 等插件不受影响 (见 db_reader.drop_collection_ops)

    Returns:
        进程退出码 (0=成功)。
    """
    if not os.path.isfile(db_path):
        print(f"ERROR: db file not found: {db_path}")
        return 1

    groups = load_op_executions(db_path, target_device=device)
    if not groups:
        print("ERROR: no operator execution data read from db")
        return 1
    if iter_filter is not None:
        groups = [g for g in groups if g.op_iter == iter_filter]
        if not groups:
            print(f"ERROR: opIter={iter_filter} not found")
            return 1

    # 剔除嵌套 warmup/收集算子 (仅 estimate 仿真): opIter 开始序/endSeq 完成序
    # 判定嵌套, warmup 后开始先完成; 主算子调 N 次保留 N 个
    if exclude_collection_ops:
        groups, dropped = drop_collection_ops(groups)
        for g in dropped:
            print(f"[DROP-COLLECT] comm{g.comm_id}/iter{g.op_iter} "
                  f"({OP_NAMES.get(g.op_type, f'OP_{g.op_type}')}): "
                  "nested warmup/collection op (larger opIter than its main "
                  "op), excluded from estimate simulation")

    # ① 配置与拓扑
    config = load_config(config_path) if config_path else SimConfig()
    if bw_profile_path:
        config.bw_profile_set = BandwidthProfileSet.from_json(bw_profile_path)
    # 芯片版本与端口类型: db Device.soc_version / Server.port_type 为准 (集群配置
    # soc_version / server/pod 拓扑配置 port_type 字段), 入参非空时整体覆盖
    # (调试/旧库无该列); soc_version 匹配 device yaml, port_type 为速率表宽度键
    db_soc_version = soc_version or load_soc_version(db_path, groups[0].device_id)
    db_port_type = port_type or load_port_type(db_path, groups[0].device_id)
    config = config.with_soc_and_port_type(soc_version=db_soc_version,
                                           port_type=db_port_type)
    # 带宽规格注入: device yaml (config/device/*.yaml) bandwidth 段为唯一权威
    # (设计文档 T11/O7 第二期收敛), JSON 显式字段优先; device spec 为必选项,
    # 定位/解析失败直接抛错中止 (无静态默认带宽回退)
    spec, _spec_dir = load_bandwidth_spec_for_soc(config.soc_version,
                                                  device_spec_dir)
    config = config.apply_bandwidth_spec(spec)
    print(f"[DEVICE_SPEC] bandwidth spec: {spec.name} ({spec.path})")
    # per-device 端口角色 (direct/clos): db Link.type join EndPointPortMapping/
    # Port (拓扑权威为 server/pod 配置 pin_map); 旧库无数据返回 None,
    # 端口带宽在 get_port_bandwidth 中按 port_type 查速率表派生
    # (宽度不随是否有记录变化)
    port_roles = load_port_roles(db_path)
    print(f"[SOC/PORT_TYPE] soc_version={config.soc_version}, "
          f"port_type={config.port_type}, port bandwidth: "
          f"{config.describe_bandwidth_source()}")
    ranktable = _find_ranktable(db_path, ranktable_path)
    topo = None
    if ranktable:
        topo = TopoResolver(ranktable_path=ranktable)
    else:
        print("WARNING: ranktable.json not found, network tasks will skip simulation")

    # eid→rank 索引 (4.7 节): RankEidMap 表优先, ranktable.json 回退
    rank_map = build_rank_index(db_path, ranktable)

    # 实际 jetty 数兜底通路 (runnerdb RaJetty, mode=3, 每 eid 对聚合): env 落库值
    # (opDetails.ubMultiChannelNum) 只是业务配置意图, hcomm 实际可能仍按单
    # jetty 建链, 按 env 折算会偏乐观; 主数据源为走网任务 jettyId 命中
    # (resolve_task_jetty_num) 与 CCU 图搬运命中 (resolve_ccu_graph_jetty_num),
    # 本查询供任务 meta 无 jetty/eid 时兜底 (旧库无 RaJetty 表时为 None)
    pair_counts = None
    if not jetty_num:
        pair_counts = load_pair_jetty_counts(db_path, groups[0].device_id)

    if trace_dir:
        os.makedirs(trace_dir, exist_ok=True)
    if dump_dir:
        os.makedirs(dump_dir, exist_ok=True)

    # ②③ 逐算子: SQE 批合并 + DPU 序列合并 + 成图 + 仿真
    op_count = 0
    sim_results = []  # (group, result, builder): 已仿真的算子
    for group in groups:
        # SQE 批合并: 同批同键 UDMA 任务并成 1 个 (见 sqe_group_merge)
        group.tasks, merged = merge_sqe_group_tasks(group.tasks)
        if merged:
            print(f"[MERGE] comm{group.comm_id}/iter{group.op_iter}: "
                  f"{merged} UDMA data task(s) merged into the group "
                  f"(remaining {len(group.tasks)})")
        # DPU 序列合并: 大消息前块并入 WRITE_WITH_NOTIFY, 与其他入口口径一致
        group.tasks, merged = merge_dpu_write_sequences(group.tasks)
        if merged:
            print(f"[MERGE-DPU] comm{group.comm_id}/iter{group.op_iter}: "
                  f"{merged} leading-block MEM_CPY merged into WRITE_WITH_NOTIFY "
                  f"(remaining {len(group.tasks)})")
        builder = GraphBuilder(group, config, rank_map=rank_map,
                               aiv_data_dirs=[os.path.dirname(
                                   os.path.abspath(db_path))])
        _, dep = builder.build()
        if dep.task_count == 0:
            print(f"[SKIP] comm{group.comm_id}/iter{group.op_iter}: "
                  "dependency graph is empty")
            continue
        op_count += 1
        op_name = OP_NAMES.get(group.op_type, f"OP_{group.op_type}")

        # 多 jetty 折算: db 实际值 (任务 jettyId 命中 > CCU 图搬运命中 >
        # RaJetty > CcuChannelTab) 优先, env 落库值 (proxy 读
        # HCCL_UB_MULTI_CHANNEL_NUM) 仅旧库兜底; 现代 db 绝不回退 env,
        # 无多 jetty 证据时按单 jetty 折算并告警; 传入成图任务供 CCU 模式
        # 判定实际命中通道与走网流量 (CCU SQE meta 无 jetty/eid);
        # jetty_num 入参非空时整体覆盖 (调试/旧库无该列)
        group_jetty_num, jetty_src, jetty_warn = resolve_group_jetty_num(
            group, pair_counts, jetty_num, graph_tasks=dep.tasks.values())
        if jetty_warn:
            print(f"[JETTY][WARN] comm{group.comm_id}/iter{group.op_iter}: "
                  f"{jetty_warn}")
        sim_config = config.for_jetty_num(group_jetty_num)
        # per-device 端口带宽派生: 有角色记录的端口 bw = port_gbps[linktype]
        # [port_type] (角色来自 db Link.type join, 见 load_port_roles);
        # 无角色数据 (旧库/standalone) 或无记录端口由 get_port_bandwidth
        # 同样按 port_type 查速率表派生 (linktype 缺省 clos), 端口宽度
        # 不随是否有记录变化
        sim_config = sim_config.with_device_ports(
            port_roles.get(group.device_id) if port_roles else None)
        if group_jetty_num > 1:
            print(f"[JETTY] comm{group.comm_id}/iter{group.op_iter}: "
                  f"{sim_config.describe_jetty_num(group_jetty_num)} "
                  f"(source={jetty_src})")

        has_transfer = any(t.task_type in TRANSFER_TYPES
                           for t in dep.tasks.values())
        result = None
        if has_transfer and topo is None:
            print(f"[SKIP] comm{group.comm_id}/iter{group.op_iter} "
                  f"({op_name}): network tasks present but no ranktable "
                  "(eid→port unresolved), skip simulation")
        else:
            sim = HcclSimulator(sim_config, dep, topo)
            result = sim.run()
            sim_results.append((group, result, builder, dep))
            print(f"[OK] comm{group.comm_id}/iter{group.op_iter} "
                  f"({op_name}): {builder.stats.summary()} → "
                  f"makespan {result['makespan_us']:.3f} us")
            print(generate_report(result["tasks"],
                                  result["tasks_by_stream"],
                                  result["ports"], sim_config,
                                  result["makespan"],
                                  stream_meta=builder.stream_meta,
                                  verbose=verbose,
                                  summary_only=summary_only))
            print(f"Software runtime: {result['sim_time_s']:.4f} s")

        if result is not None and trace_dir:
            path = os.path.join(trace_dir,
                                f"trace_comm{group.comm_id}"
                                f"_iter{group.op_iter}.json")
            count = len(export_trace(result["tasks"],
                                      result["tasks_by_stream"], path,
                                      max_events=max_trace_events,
                                      stream_meta=builder.stream_meta,
                                      op_summary=build_op_summary(
                                          group, result, op_name,
                                          dep.task_count)))
            print(f"      trace: {path} ({count} events)")
        if dump_dir:
            prefix = os.path.join(dump_dir,
                                  f"graph_comm{group.comm_id}"
                                  f"_iter{group.op_iter}_dev{group.device_id}")
            meta = {"op_desc": op_name,
                    "makespan_us": (result["makespan_us"]
                                    if result is not None else None)}
            for path in dump_group(dep, prefix, meta, stats=builder.stats,
                                   stream_labels=builder.stream_labels,
                                   stream_meta=builder.stream_meta):
                print(f"      dump: {path}")

    # ④ 汇总输出 perf_profiling.json: 调用 export_trace() 获取 Chrome
    #    tracing 事件; 多算子时按 pid 分进程组合并到同一文件
    multi_op = len(sim_results) > 1
    events = []
    for pid, (group, result, builder, dep) in enumerate(sim_results):
        op_name = OP_NAMES.get(group.op_type, f"OP_{group.op_type}")
        events.extend(export_trace(
            result["tasks"], result["tasks_by_stream"],
            pid=pid,
            process_name=(f"comm{group.comm_id}/iter{group.op_iter} "
                           f"{op_name}") if multi_op else None,
            stream_meta=builder.stream_meta,
            op_summary=build_op_summary(group, result, op_name,
                                        dep.task_count),
        ))

    out_dir = os.path.dirname(os.path.abspath(out_path))
    os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        # Chrome Trace Event 格式: ts/dur 值单位为 us (规范约定);
        # displayTimeUnit 指定查看器显示单位为 ns (缺省 ms)
        json.dump({"displayTimeUnit": "ns", "traceEvents": events}, f,
                  separators=(",", ":"))

    print(f"\n{op_count} operator(s) total ({len(sim_results)} simulated), "
          f"output: {os.path.abspath(out_path)} ({len(events)} events)")
    return 0
