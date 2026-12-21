#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""
convert_hlt_rank_info.py — 真机 hltRankInfo → 仿真全局 hltRankInfo 换算/拼接工具

背景(设计文档 docs/rank_mapping_extension_design.md §5.3):
  真机: 每 host 一份 hltRankInfo(首行=全局rankSize, 其后每行 "devId,rankId");
  仿真: 单终端运行整个集群, 需要一份**全局**文件, 行序 == MPI rank 序,
        且 devId 为**仿真叶子口径物理id**(server形态=server内物理id; POD形态=board内物理id 0..7)。
        hlt 用例读取物理id后经 drvDeviceGetIndexByPhyId 换算逻辑id, 再调 aclrtSetDevice(逻辑id)。

用法:
  # server 形态(每 host 一个 8 卡 server): 按叶子顺序直接拼接
  python3 convert_hlt_rank_info.py -o hltRankInfo host0.txt host1.txt ...

  # POD 形态(每 host 一个 64 卡 POD, devId 为 POD 全局物理id 0..63):
  # 按 board(默认8卡)切块换算 devId%=cards_per_board, 并校验 devId//cards_per_board==块序
  python3 convert_hlt_rank_info.py -o hltRankInfo --pod host0.txt host1.txt ...

  文件参数顺序必须与 hostfile 行序(叶子顺序)一致。

校验(fail-fast):
  - 各输入文件首行 rankSize 必须一致, 且 == 全部行数之和;
  - 每行格式 "devId,rankId"(与 hlt gethltRankInfo 语义对齐, 空行跳过);
  - --pod 时: 每 host 行数可被 cards_per_board 整除; devId//cbp 必须等于 host 内块序
    (否则说明该 rank 绑卡跨 board, 与仿真 board 叶子模型冲突)。
"""

import argparse
import sys


def parse_host_file(path):
    """解析单份真机 hltRankInfo: 返回 (rankSize, [(devId, rankId), ...])"""
    with open(path, "r", encoding="utf-8") as f:
        raw_lines = f.read().splitlines()
    entries = []
    rank_size = None
    for lineno, line in enumerate(raw_lines, start=1):
        line = line.strip()
        if not line:
            continue
        if rank_size is None:
            try:
                rank_size = int(line)
            except ValueError:
                sys.exit(f"[错误] {path}:{lineno}: 首行 rankSize 非法: '{line}'")
            if rank_size <= 0:
                sys.exit(f"[错误] {path}:{lineno}: rankSize 必须为正整数")
            continue
        if "," not in line:
            sys.exit(f"[错误] {path}:{lineno}: 期望 'devId,rankId', 实际 '{line}'")
        dev_str, _, rank_str = line.partition(",")
        try:
            dev_id = int(dev_str.strip())
            rank_id = int(rank_str.strip())
        except ValueError:
            sys.exit(f"[错误] {path}:{lineno}: 数字非法: '{line}'")
        if dev_id < 0 or rank_id < 0:
            sys.exit(f"[错误] {path}:{lineno}: devId/rankId 不能为负: '{line}'")
        entries.append((dev_id, rank_id))
    if rank_size is None:
        sys.exit(f"[错误] {path}: 空文件(缺 rankSize 首行)")
    return rank_size, entries


def convert_pod_entries(path, entries, cards_per_board):
    """POD 形态口径换算: host 全局物理id(0..63) → board 内物理id(devId % cbp)。
    行序保持不变(host 内 MPI rank 序); 每 cbp 行一个 board 块, 校验 devId//cbp == 块序。"""
    if len(entries) % cards_per_board != 0:
        sys.exit(
            f"[错误] {path}: POD 形态行数 {len(entries)} 不能被 cards_per_board={cards_per_board} 整除")
    converted = []
    for idx, (dev_id, rank_id) in enumerate(entries):
        block = idx // cards_per_board
        if dev_id // cards_per_board != block:
            sys.exit(
                f"[错误] {path}: 第 {idx} 个条目 devId={dev_id} 属于 board{dev_id // cards_per_board}, "
                f"但按行序应属 board{block} —— rank 绑卡跨 board, 与仿真 board 叶子模型冲突, "
                f"请检查真机文件是否按 rank 顺序排列")
        converted.append((dev_id % cards_per_board, rank_id))
    return converted


def main():
    parser = argparse.ArgumentParser(
        description="真机分 host hltRankInfo → 仿真全局 hltRankInfo(换算+拼接)")
    parser.add_argument("-o", "--output", required=True, help="输出的全局 hltRankInfo 路径")
    parser.add_argument("--pod", action="store_true",
                        help="POD 形态: 输入文件 devId 为 POD 全局口径(0..63), 按 board 换算")
    parser.add_argument("--cards-per-board", type=int, default=8,
                        help="POD 形态每 board 卡数(默认 8)")
    parser.add_argument("files", nargs="+", help="各 host 的 hltRankInfo, 顺序=hostfile 行序(叶子顺序)")
    args = parser.parse_args()

    all_entries = []
    expected_rank_size = None
    for path in args.files:
        rank_size, entries = parse_host_file(path)
        if expected_rank_size is None:
            expected_rank_size = rank_size
        elif rank_size != expected_rank_size:
            sys.exit(f"[错误] {path}: 首行 rankSize={rank_size} 与首个文件 {expected_rank_size} 不一致")
        if args.pod:
            entries = convert_pod_entries(path, entries, args.cards_per_board)
        all_entries.extend(entries)

    if len(all_entries) != expected_rank_size:
        sys.exit(
            f"[错误] 总行数 {len(all_entries)} != rankSize {expected_rank_size} "
            f"(host 文件数量或每 host 行数与通信域规模不符)")

    with open(args.output, "w", encoding="utf-8") as out:
        out.write(f"{expected_rank_size}\n")
        for i, (dev_id, rank_id) in enumerate(all_entries):
            out.write(f"{dev_id},{rank_id}")
            out.write("\n" if i != len(all_entries) - 1 else "")


if __name__ == "__main__":
    main()
