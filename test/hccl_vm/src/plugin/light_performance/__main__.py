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

"""light_performance db → 任务图 → 仿真 CLI 入口 (hccl_sim 新版任务模型)。

用法:
    python -m light_performance --db /path/to/hccl_vm_data.db [--device 1]
        [--iter 0] [--config override.json] [--bw-profile override.json]
        [--device-spec-dir config/device] [--ranktable ranktable.json]
        [-v] [-s] [--trace trace.json]

仿真参数 (notify 时延/带宽/利用率标定) 唯一权威为 device yaml 的 bandwidth 段
(config/device/*.yaml, 自动定位加载, 见 device_spec.py); --config/--bw-profile
为可选调试覆盖通道 (legacy JSON 格式, 显式提供的键优先)。
"""

from __future__ import annotations

import argparse
import os
import time

from .db_reader import (build_rank_index, drop_collection_ops,
                        load_op_executions, load_pair_jetty_counts,
                        load_port_roles, load_port_type, load_soc_version,
                        resolve_group_jetty_num)
from .device_spec import load_bandwidth_spec_for_soc
from .graph_builder import GraphBuilder
from .graph_dumper import dump_group
from .sqe_group_merge import merge_sqe_group_tasks, merge_dpu_write_sequences
from .simulator.bandwidth_profile import BandwidthProfileSet
from .simulator.config import SimConfig
from .simulator.input_builder import load_config
from .simulator.report import export_trace, generate_report
from .simulator.simulator import HcclSimulator
from .simulator.task_model import TRANSFER_TYPES


def _find_ranktable(db_path: str, explicit: str = None):
    """ranktable 定位: 显式指定优先, 缺省取 db 同目录 ranktable.json。"""
    if explicit:
        if os.path.isfile(explicit):
            return explicit
        print(f"WARNING: specified ranktable does not exist: {explicit}")
        return None
    candidate = os.path.join(os.path.dirname(os.path.abspath(db_path)),
                            "ranktable.json")
    return candidate if os.path.isfile(candidate) else None


def main():
    parser = argparse.ArgumentParser(
        description="light_performance: hccl db → 任务图 → 仿真 (基于 simpy)")
    parser.add_argument("--db", required=True, help="hccl_vm_data.db 路径")
    parser.add_argument("--device", type=int, default=None,
                        help="目标 deviceId (默认取 opDetails 首个设备)")
    parser.add_argument("--iter", type=int, default=None,
                        help="仅仿真指定 opIter (默认全部)")
    parser.add_argument("--keep-collection-ops", action="store_true",
                        help="保留嵌套的 warmup/收集算子 (默认剔除: 判据对齐 "
                             "store PR1279, opIter 开始序/endSeq 完成序判定嵌套, "
                             "warmup 后开始先完成, alltoall 系剔除 warmup 仅保留 "
                             "主算子; 与 @estimate 插件 exclude_collection_ops "
                             "口径一致)")
    parser.add_argument("--jetty-num", type=int, default=None,
                        help="覆盖 db 解析的 UB 多 channel(jetty)数; 缺省按 "
                             "\"db 实际值 (任务 jettyId 命中 > CCU 图搬运命中 > "
                             "RaJetty > CcuChannelTab) 优先, env 落库值 "
                             "(HCCL_UB_MULTI_CHANNEL_NUM) 仅旧库兜底; 现代 db "
                             "绝不回退 env, 无多 jetty 证据时按单 jetty 折算并告警\" "
                             "折算带宽利用率")
    parser.add_argument("--port-type", choices=["x2", "x4"], default=None,
                        help="覆盖 db 落库的端口类型 (Server.port_type); "
                              "作为 device yaml 速率表 port_gbps[linktype]"
                              "[port_type] 的宽度键, ascend950 仅支持 x4 "
                              "(缺省读 db 值)")
    parser.add_argument("--soc-version", default=None,
                        help="覆盖 db 落库的芯片版本 (Device.soc_version, 如 "
                              "Ascend950/Ascend960); 按最长前缀匹配 device yaml "
                              "带宽规格 (缺省读 db 值)")
    parser.add_argument("--device-spec-dir", default=None,
                        help="device yaml 目录覆盖 (缺省自动定位 "
                              "<installRoot>/config/device, 源码树回退 "
                              "asset/cluster_model/config/device)")
    parser.add_argument("--config", help="可选调试覆盖 JSON (legacy 格式, 单位 "
                                          "us/GBps; 仿真参数唯一权威在 device yaml "
                                          "bandwidth 段, 显式提供的键优先)")
    parser.add_argument("--bw-profile", help="可选调试覆盖: 带宽利用率 JSON "
                                             "(缺省由 device yaml "
                                             "bandwidth.utilization 注入)")
    parser.add_argument("--ranktable",
                        help="ranktable.json (eid→端口解析; 默认取 db 同目录)")
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="输出任务级明细")
    parser.add_argument("--summary", "-s", action="store_true",
                        help="仅输出汇总")
    parser.add_argument("--trace", metavar="FILE",
                        help="导出 Chrome tracing JSON")
    parser.add_argument("--dump-dir", metavar="DIR",
                        help="任务图 dump 目录 (每算子输出 .json + .html)")
    parser.add_argument("--max-trace-events", type=int, default=0,
                        help="trace 事件上限 (0=全部)")
    args = parser.parse_args()

    groups = load_op_executions(args.db, target_device=args.device)
    if not groups:
        print("ERROR: no operator execution data read from db")
        return
    if args.iter is not None:
        groups = [g for g in groups if g.op_iter == args.iter]
        if not groups:
            print("ERROR: specified opIter not found")
            return

    # 剔除嵌套 warmup/收集算子 (仅 estimate 仿真), 与 pipeline 入口口径一致
    if not args.keep_collection_ops:
        groups, dropped = drop_collection_ops(groups)
        for g in dropped:
            print(f"[DROP-COLLECT] comm{g.comm_id}/iter{g.op_iter}: "
                  "nested warmup/collection op (larger opIter than its main "
                  "op), excluded from estimate simulation")

    config = load_config(args.config) if args.config else SimConfig()
    if args.bw_profile:
        config.bw_profile_set = BandwidthProfileSet.from_json(args.bw_profile)
    # 芯片版本与端口类型: db Device.soc_version / Server.port_type 为准 (集群配置
    # soc_version / server/pod 拓扑配置 port_type 字段), 命令行非空时整体覆盖
    # (调试/旧库无该列); soc_version 匹配 device yaml, port_type 为速率表宽度键
    config = config.with_soc_and_port_type(
        soc_version=args.soc_version
                    or load_soc_version(args.db, groups[0].device_id),
        port_type=args.port_type
                  or load_port_type(args.db, groups[0].device_id))
    # 带宽规格注入: device yaml (config/device/*.yaml) bandwidth 段为唯一权威,
    # JSON 显式字段优先; device spec 为必选项, 定位/解析失败直接抛错中止
    # (无静态默认带宽回退)
    spec, _spec_dir = load_bandwidth_spec_for_soc(config.soc_version,
                                                  args.device_spec_dir)
    config = config.apply_bandwidth_spec(spec)
    print(f"[DEVICE_SPEC] bandwidth spec: {spec.name} ({spec.path})")
    # per-device 端口角色 (direct/clos): db Link.type join EndPointPortMapping/
    # Port; 旧库无数据返回 None, 端口带宽在 get_port_bandwidth 中按
    # port_type 查速率表派生 (宽度不随是否有记录变化)
    port_roles = load_port_roles(args.db)
    print(f"[SOC/PORT_TYPE] soc_version={config.soc_version}, "
          f"port_type={config.port_type}, port bandwidth: "
          f"{config.describe_bandwidth_source()}")

    ranktable = _find_ranktable(args.db, args.ranktable)
    topo = None
    if ranktable:
        from .simulator.topo_resolver import TopoResolver
        topo = TopoResolver(ranktable_path=ranktable)
    else:
        print("WARNING: ranktable.json not found, network tasks cannot resolve "
              "ports (simulation skipped when network tasks exist)")

    # eid→rank 索引 (4.7 节): RankEidMap 表优先, ranktable.json 回退
    rank_map = build_rank_index(args.db, ranktable)

    # 实际 jetty 数兜底通路 (runnerdb RaJetty, mode=3, 每 eid 对聚合): env 落库值
    # (opDetails.ubMultiChannelNum) 只是业务配置意图, 实际可能仍单 jetty 建链,
    # 按 env 折算会偏乐观; 主数据源为走网任务 jettyId 命中
    # (resolve_task_jetty_num) 与 CCU 图搬运命中 (resolve_ccu_graph_jetty_num),
    # 本查询供任务 meta 无 jetty/eid 时兜底 (旧库无 RaJetty 表时为 None),
    # 与 pipeline 入口口径一致
    pair_counts = None
    if not args.jetty_num:
        pair_counts = load_pair_jetty_counts(args.db, groups[0].device_id)

    for group in groups:
        t0 = time.perf_counter()
        # SQE 批合并: 同批同键 UDMA 任务并成 1 个 (见 sqe_group_merge), 与 pipeline 入口口径一致
        group.tasks, merged = merge_sqe_group_tasks(group.tasks)
        if merged:
            print(f"[MERGE] comm{group.comm_id}/iter{group.op_iter}: "
                  f"{merged} UDMA data tasks merged into one group "
                  f"({len(group.tasks)} remaining)")
        # DPU 序列合并: 大消息前块并入 WRITE_WITH_NOTIFY, 与 pipeline 入口口径一致
        group.tasks, merged = merge_dpu_write_sequences(group.tasks)
        if merged:
            print(f"[MERGE-DPU] comm{group.comm_id}/iter{group.op_iter}: "
                  f"{merged} leading MEM_CPY merged into WRITE_WITH_NOTIFY "
                  f"({len(group.tasks)} remaining)")
        builder = GraphBuilder(group, config, rank_map=rank_map,
                               aiv_data_dirs=[os.path.dirname(
                                   os.path.abspath(args.db))])
        _, dep = builder.build()
        if dep.task_count == 0:
            print(f"comm{group.comm_id}/iter{group.op_iter}: dependency graph is empty, skip")
            continue
        print(f"[OK] comm{group.comm_id}/iter{group.op_iter}: "
              f"{builder.stats.summary()}")

        # 多 jetty 折算: db 实际值 (任务 jettyId 命中 > CCU 图搬运命中 >
        # RaJetty > CcuChannelTab) 优先, env 落库值 (proxy 读
        # HCCL_UB_MULTI_CHANNEL_NUM) 仅旧库兜底; 现代 db 绝不回退 env,
        # 无多 jetty 证据时按单 jetty 折算并告警; 传入成图任务供 CCU 模式
        # 判定实际命中通道与走网流量, 与 pipeline 入口口径一致;
        # --jetty-num 非空时整体覆盖 (调试/旧库无该列)
        group_jetty_num, jetty_src, jetty_warn = resolve_group_jetty_num(
            group, pair_counts, args.jetty_num,
            graph_tasks=dep.tasks.values())
        if jetty_warn:
            print(f"[JETTY][WARN] comm{group.comm_id}/iter{group.op_iter}: "
                  f"{jetty_warn}")
        sim_config = config.for_jetty_num(group_jetty_num)
        # per-device 端口带宽派生: 有角色记录的端口 bw = port_gbps[linktype]
        # [port_type] (角色来自 db Link.type join, 见 load_port_roles);
        # 无记录端口由 get_port_bandwidth 同样按 port_type 查速率表派生
        sim_config = sim_config.with_device_ports(
            port_roles.get(group.device_id) if port_roles else None)
        if group_jetty_num > 1:
            print(f"[JETTY] comm{group.comm_id}/iter{group.op_iter}: "
                  f"{sim_config.describe_jetty_num(group_jetty_num)} "
                  f"(source={jetty_src})")

        has_transfer = any(t.task_type in TRANSFER_TYPES
                           for t in dep.tasks.values())
        makespan = None
        if has_transfer and topo is None:
            print(f"comm{group.comm_id}/iter{group.op_iter}: network tasks exist but "
                  "no ranktable (eid→port unresolvable), skip simulation")
        else:
            sim = HcclSimulator(sim_config, dep, topo)
            result = sim.run()
            makespan = result["makespan"]
            tasks_by_stream = result["tasks_by_stream"]
            print(generate_report(
                result["tasks"], tasks_by_stream, result["ports"], sim_config,
                makespan, stream_meta=builder.stream_meta,
                verbose=args.verbose, summary_only=args.summary))
            print(f"Software runtime: {result['sim_time_s']:.3f} s "
                  f"(build {time.perf_counter() - t0:.3f} s)")

            if args.trace:
                base, ext = os.path.splitext(args.trace)
                path = (f"{base}_comm{group.comm_id}_iter{group.op_iter}"
                        f"{ext or '.json'}")
                count = len(export_trace(result["tasks"], tasks_by_stream,
                                          path, max_events=args.max_trace_events,
                                          stream_meta=builder.stream_meta))
                print(f"Trace exported: {path} ({count} events)")

        if args.dump_dir:
            os.makedirs(args.dump_dir, exist_ok=True)
            prefix = os.path.join(
                args.dump_dir,
                f"graph_comm{group.comm_id}_iter{group.op_iter}"
                f"_dev{group.device_id}")
            meta = {"op_desc": f"comm{group.comm_id}/iter{group.op_iter}"
                               f"/dev{group.device_id}",
                    "makespan_us": makespan * 1e6 if makespan else None}
            for path in dump_group(dep, prefix, meta, stats=builder.stats,
                                   stream_labels=builder.stream_labels,
                                   stream_meta=builder.stream_meta):
                print(f"Graph dump: {path}")


if __name__ == "__main__":
    try:
        main()
    except ValueError as exc:
        # 配置类 fail-fast (device spec 定位/解析失败、port_type/速率表组合
        # 缺失等): 一行 ERROR + 非零退出码, 不落仿真输出
        print(f"ERROR: {exc}")
        raise SystemExit(1)
