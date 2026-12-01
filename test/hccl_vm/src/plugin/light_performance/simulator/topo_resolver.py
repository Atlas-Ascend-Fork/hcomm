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

"""拓扑解析模块: 基于 ranktable.json 查找端口。

ranktable.json 结构:
  rank_list[].level_list[].rank_addr_list[]:
    addr (EID值) → ports (端口列表如 ["1/0"] 或 ["0/0","0/1",...,"0/7"])
    UBOE 层地址为 addr_type=="IPV4" 的点分 IPv4 (如 "1.1.0.9", ports 如 ["1/8"]),
    需转为 v4-mapped EID 串后方可与任务 eid (lcEid/rmEid 字节 hex) 对口径。

查询方式:
  write 任务 → task.src_eid → ranktable[eid] → ports
  read 任务  → task.dst_eid → ranktable[eid] → ports
"""

from __future__ import annotations

import json
import socket

# v4-mapped EID 高 96 位全 0 对应的 hex 前缀 (12 字节 × 2 字符)
_V4MAPPED_EID_ZERO_PREFIX = "0" * 24


def ipv4_to_v4mapped_eid(ip: str) -> str:
    """点分 IPv4 → v4-mapped EID 十六进制串 (小写 32 字符)。

    高 96 位全 0, 低 32 位 (eid[12..15]) 为 IPv4 网络字节序, 与宿主侧
    ipToV4MappedEid / EndPoint.eid / RankEidMap.eid 及任务 lcEid/rmEid
    的 bytes.hex() 口径逐字节一致 (如 "1.1.0.9" →
    "00000000000000000000000001010009")。非法 IPv4 返回空串。
    """
    try:
        packed = socket.inet_pton(socket.AF_INET, str(ip))
    except (OSError, ValueError):
        return ""
    return _V4MAPPED_EID_ZERO_PREFIX + packed.hex()


class TopoResolver:
    """拓扑解析器: eid → port 查询。"""

    def __init__(self, ranktable_path: str):
        if not ranktable_path:
            raise ValueError("ranktable_path must not be empty")
        self._eid_to_ports: dict[str, list[str]] = {}
        self.load_ranktable(ranktable_path)

    def load_ranktable(self, filepath: str) -> None:
        """加载 ranktable.json, 构建 eid → ports 映射。

        addr_type=="EID": addr 即 32 字符 hex EID 串, 直接作 key (统一小写);
        addr_type=="IPV4" (UBOE 层): addr 为点分 IPv4, 转 v4-mapped EID 串作
        key, 否则 UBOE 任务 (eid 为 v4-mapped 形态) 查端口必然失配报错。
        """
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)

        for rank_entry in data.get("rank_list", []):
            for level in rank_entry.get("level_list", []):
                for addr in level.get("rank_addr_list", []):
                    addr_type = addr.get("addr_type")
                    raw_addr = str(addr.get("addr", ""))
                    if addr_type == "EID":
                        eid = raw_addr.lower()
                    elif addr_type == "IPV4":
                        eid = ipv4_to_v4mapped_eid(raw_addr)
                    else:
                        continue
                    ports = addr.get("ports", [])
                    if eid and ports:
                        self._eid_to_ports[eid] = ports

    def get_ports_by_eid(self, eid: str) -> list[str]:
        """通过 eid 查找端口列表, 未找到则报错。"""
        ports = self._eid_to_ports.get(eid)
        if ports is None:
            raise ValueError(
                f"eid='{eid}' has no corresponding port in ranktable.json, "
                f"please check that ranktable matches the cluster topology config")
        return ports

    @property
    def eid_count(self) -> int:
        return len(self._eid_to_ports)
