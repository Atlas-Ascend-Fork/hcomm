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

"""HCCL 算子性能仿真工具 CLI 入口。

CLI 包装层, 不含功能逻辑。所有功能在 HcclSimulator.run() 中实现。

用法:
    python -m hccl_sim --demo --ranktable ranktable.json
    python -m hccl_sim --tasks tasks.json --ranktable ranktable.json
        [--config override.json] [--bw-profile override.json]

仿真参数 (时延/带宽/利用率标定) 唯一权威为 device yaml 的 bandwidth 段
(config/device/*.yaml, 经 device_spec.py 自动定位加载); --config/--bw-profile
为可选调试覆盖通道 (legacy JSON 格式, 显式提供的键优先)。
"""

from __future__ import annotations

import argparse
import os
import sys

from .config import SimConfig
from .simulator import HcclSimulator
from .topo_resolver import TopoResolver
from .bandwidth_profile import BandwidthProfileSet
from .input_builder import _streams_to_dep_graph, load_config
from .report import generate_report
from .task_model import Task, TaskType, INVALID

try:
    # device yaml 带宽规格注入 (light_performance.device_spec);
    # simulator 作为独立包部署时无父包, 注入不可用 → main() 直接报错中止
    # (device spec 为必选项, 无静态默认带宽回退)
    from ..device_spec import load_bandwidth_spec_for_soc
except ImportError:
    load_bandwidth_spec_for_soc = None


def build_demo_input():
    """构造内置演示场景。

    端口带宽走派生模式: 不设显式 per-port 表/静态表, device spec 注入
    port_gbps 后由 get_port_bandwidth 按 port_type 查表派生 (无静态默认
    带宽回退)。
    """
    config = SimConfig(
        local_record_delay=1e-6, remote_record_delay=1e-6,
        remote_wait_delay=1e-6,
        hbm_bandwidth=1.4e12,
    )
    _EID_SDMA = "000000000040000000000000c0010001"
    streams = [
        {"stream_id": "0", "tasks": [
            {"task_id": "t0", "type": "Notify_Record", "notify_id": "1",
             "src_rank": 0, "dst_rank": 0},
            {"task_id": "t1", "type": "Ub_Write_Or_Read",
             "size": 2 * 1024 * 1024,
             "src_eid": _EID_SDMA, "dst_eid": _EID_SDMA,
             "src_rank": 0, "dst_rank": 1},
            {"task_id": "t2", "type": "Notify_Wait", "notify_id": "2",
             "src_rank": 0, "dst_rank": 0},
        ]},
        {"stream_id": "1", "tasks": [
            {"task_id": "t3", "type": "Notify_Wait", "notify_id": "1",
             "src_rank": 0, "dst_rank": 0},
            {"task_id": "t4", "type": "Ub_Write_Or_Read",
             "size": 2 * 1024 * 1024,
             "src_eid": _EID_SDMA, "dst_eid": _EID_SDMA,
             "src_rank": 0, "dst_rank": 2},
            {"task_id": "t5", "type": "Notify_Record", "notify_id": "2",
             "src_rank": 0, "dst_rank": 0},
        ]},
        {"stream_id": "2", "tasks": [
            {"task_id": "t6", "type": "Memcpy",
             "size": 4 * 1024 * 1024,
             "src_rank": 0, "dst_rank": 0},
        ]},
    ]
    dep_graph = _streams_to_dep_graph(streams)
    return config, dep_graph


def main():
    parser = argparse.ArgumentParser(
        description="HCCL 算子性能仿真工具 (基于 simpy)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument("--config", help="可选调试覆盖 JSON (legacy 格式; 仿真参数 "
                                         "唯一权威在 device yaml bandwidth 段)")
    parser.add_argument("--bw-profile", help="可选调试覆盖: 带宽利用率 JSON "
                                             "(缺省由 device yaml "
                                             "bandwidth.utilization 注入)")
    parser.add_argument("--jetty-num", type=int, default=None,
                        help="UB 多 channel(jetty)数 (db 入口自动按 \"任务 jettyId "
                             "命中 > CCU 图搬运命中 > RaJetty > CcuChannelTab, env "
                             "HCCL_UB_MULTI_CHANNEL_NUM 仅旧库兜底\" 解析, 本入口"
                             "无 db 需显式指定), >1 时按 device yaml "
                             "bandwidth.utilization (或 --bw-profile) 的 "
                             "jetty_utilization_step 折算利用率")
    parser.add_argument("--port-type", choices=["x2", "x4"], default=None,
                        help="端口类型 (db 入口自动读 Server.port_type, 本入口无 db "
                              "需显式指定): 作为 device yaml 速率表 "
                              "port_gbps[linktype][port_type] 的宽度键; "
                              "ascend950 仅支持 x4")
    parser.add_argument("--soc-version", default=None,
                        help="芯片版本 (db 入口自动读 Device.soc_version, 本入口无 db "
                              "需显式指定, 如 Ascend950/Ascend960): 按最长前缀匹配 "
                              "device yaml 带宽规格, 不匹配报错")
    parser.add_argument("--device-spec-dir", default=None,
                        help="device yaml 目录覆盖 (缺省自动定位 "
                              "<installRoot>/config/device, 源码树回退 "
                              "asset/cluster_model/config/device)")
    parser.add_argument("--ranktable", required=True,
                        help="ranktable.json 文件路径 (必选, 用于 eid→端口查询)")
    parser.add_argument("--tasks", help="JSON 格式任务序列文件")
    parser.add_argument("--demo", action="store_true", help="运行内置演示场景")
    parser.add_argument("--verbose", "-v", action="store_true", help="输出任务级明细")
    parser.add_argument("--summary", "-s", action="store_true", help="仅输出汇总")
    parser.add_argument("--trace", metavar="FILE", default="trace.json",
                        help="Chrome tracing JSON 输出路径 (默认: trace.json)")
    parser.add_argument("--no-trace", action="store_true", help="不输出 trace 文件")
    parser.add_argument("--max-trace-events", type=int, default=0, help="trace 事件上限")
    args = parser.parse_args()

    # --- 构建拓扑解析器 ---
    topo_resolver = TopoResolver(ranktable_path=args.ranktable)

    # --- 加载输入 ---
    if args.tasks:
        import json
        with open(args.tasks, "r", encoding="utf-8") as f:
            data = json.load(f)
        streams = data if isinstance(data, list) else data.get("streams", [])
        dep_graph = _streams_to_dep_graph(streams)
        config = SimConfig()
    elif args.demo:
        config, dep_graph = build_demo_input()
    else:
        parser.print_help()
        print("\nPlease provide task input: --tasks / --demo")
        return

    if dep_graph.task_count == 0:
        print("ERROR: no tasks in dependency graph")
        return

    if args.config:
        config = load_config(args.config)

    if args.bw_profile:
        config.bw_profile_set = BandwidthProfileSet.from_json(args.bw_profile)

    # 带宽规格注入: device yaml bandwidth 段为唯一权威 (JSON 显式字段/显式
    # --bw-profile 优先)。本入口无 db, 无端口角色 (Link/pin_map) 来源,
    # 不做 per-device 角色派生; 端口带宽仍按 port_gbps[linktype][port_type]
    # 查速率表派生 (角色未知端口 linktype 缺省 clos, 宽度只由 port_type
    # 决定)。device spec 为必选项: 加载器不可用或定位/解析失败直接报错
    # 中止 (无静态默认带宽回退)
    if load_bandwidth_spec_for_soc is None:
        print("ERROR: device spec loader unavailable "
              "(light_performance.device_spec not importable); performance "
              "simulation requires device yaml bandwidth rates, aborting")
        sys.exit(1)
    try:
        spec, _spec_dir = load_bandwidth_spec_for_soc(
            args.soc_version or config.soc_version, args.device_spec_dir)
    except ValueError as exc:
        print(f"ERROR: device spec not loaded: {exc}")
        sys.exit(1)
    config = config.apply_bandwidth_spec(spec)
    print(f"[DEVICE_SPEC] bandwidth spec: {spec.name} ({spec.path})")

    # 多 jetty 折算 (HCCL_UB_MULTI_CHANNEL_NUM): 本入口无 db, 只能显式指定。
    # 须在 device yaml 注入之后执行 (utilization 曲线此时才可用)
    if args.jetty_num:
        config = config.for_jetty_num(args.jetty_num)
        print(f"[JETTY] {config.describe_jetty_num(args.jetty_num)}")

    # soc_version / port_type: 本入口无 db, 只能显式指定 (port_type 为速率表
    # 宽度键, legacy 静态表模式下决定选表; 组合非法如 ascend950+x2 报错)
    if args.port_type or args.soc_version:
        config = config.with_soc_and_port_type(soc_version=args.soc_version,
                                               port_type=args.port_type)
    print(f"[SOC/PORT_TYPE] soc_version={config.soc_version}, "
          f"port_type={config.port_type}, port bandwidth: "
          f"{config.describe_bandwidth_source()}")

    # --- 仿真 ---
    trace_path = None if args.no_trace else args.trace
    sim = HcclSimulator(config, dep_graph, topo_resolver)
    result = sim.run(
        trace_filepath=trace_path,
        max_trace_events=args.max_trace_events,
    )

    # --- 输出报告 ---
    print(generate_report(
        result["tasks"], result["tasks_by_stream"], result["ports"],
        config, result["makespan"],
        verbose=args.verbose, summary_only=args.summary,
    ))
    print(f"Software runtime: {result['sim_time_s']:.3f} s")

    if result["trace_file"]:
        fsize = os.path.getsize(result["trace_file"]) / 1e6
        print(f"Trace: {result['trace_file']}")
        print(f"  events: {result['trace_events']}, file size: {fsize:.2f} MB")

    return result


if __name__ == "__main__":
    main()
