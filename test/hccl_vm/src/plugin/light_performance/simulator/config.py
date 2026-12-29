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

"""配置模块: 固定时延、带宽、带宽利用率等仿真参数。

JSON 配置单位 (在 JSON 文件中用注释标注):
  时延: us (微秒)   — 1 us = 1e-6 s
  带宽: GBps (字节) — 1 GBps = 1e9 B/s

端口标识格式 (参考 ranktable.json):
  "die_id/port_number", 如 "1/0", "0/7"
  一个 eid 可对应多个端口, ports 为列表: ["0/0", "0/1", ..., "0/7"]
  配置按端口编号逐个配带宽, 多端口时总带宽 = 各端口带宽之和。

仿真参数唯一权威 (设计文档 ccu_memory_model_refactor_design.md T11/O7 第二期):
  device yaml (asset/cluster_model/config/device/*.yaml) 的 bandwidth 段,
  经 light_performance/device_spec.py 加载注入 (apply_bandwidth_spec)。
  原插件目录 sim_config.json / bw_profile.json 已删除, 内容全部并入该段:
  notify 固定时延 (notify_latency_us)、带宽利用率标定 (utilization, 按芯片
  代际各自标定)、hbm/d2h/默认端口带宽, 以及端口基础速率常数表 port_gbps
  (linktype × port_type → GBps)。
  per-port 带宽**不再静态配置**, 运行时纯函数派生 (with_device_ports /
  get_port_bandwidth):
      bw(port) = port_gbps[linktype][port_type]
  端口宽度 (x2/x4) **只由 port_type 决定, 与端口是否有 Link/角色记录无关**
  (port_type 为 server 级拓扑配置字段, 声明该 server 全部端口的宽度):
  有角色记录的端口 linktype (direct/clos) 取 db Link.type +
  EndPointPortMapping/Port join (db_reader.load_port_roles, 端口角色的
  拓扑权威为 server/pod 配置 pin_map); 无记录端口 linktype 缺省取 clos
  (无 clos 档取任一含该宽度的档位), 同样按 port_type 查速率表。
  port_type (x2/x4) 来自 db Server.port_type (server/pod 拓扑配置字段,
  缺省 x4);
  d2h 端口不走速率表, 恒用 d2h_bandwidth。
  device spec 为性能仿真必选项: 定位失败 (无 config/device 目录) 即
  fail-fast 报错中止 (device_spec.load_bandwidth_spec_for_soc); 无速率表
  (legacy JSON 静态表/显式 per-port 配置) 时表外端口查询同样 fail-fast
  报错, 不再回退任何静态默认带宽 (原 default_port_bandwidth 已删除)。
  旧格式 JSON (per-port 静态表 "<表名>_port_bandwidth" / "port_bandwidth",
  及其余带宽/时延/利用率键) 仍兼容 (legacy 模式, 弃用告警), 显式提供的键
  优先于 device yaml (经 --config / --bw-profile 调试覆盖通道)。
"""

from __future__ import annotations

import logging

from dataclasses import dataclass, field, replace
from typing import Optional, Union

from .bandwidth_profile import BandwidthProfileSet

_logger = logging.getLogger(__name__)

_GBPS_TO_BPS = 1e9
_US_TO_S = 1e-6

# 端口类型合法值与缺省值: 来自 server/pod 拓扑配置 port_type 字段
# (servers_info.json 透传, C++ 集群解析器入库 Server.port_type);
# 派生模式下按 port_type 查 device yaml 速率表 port_gbps[linktype][port_type]
# (ascend960 有 x2/x4 两档, ascend950 只有 x4 端口, x2 组合缺失报错)
_PORT_TYPES = ("x2", "x4")
_PORT_TYPE_DEFAULT = "x4"

# soc_version 家族: 旧格式静态表按芯片代际划分 (<family>_xxx_port_bandwidth),
# 家族由 soc_version 前缀匹配 (大小写不敏感, 如 Ascend950DT_95A1 → ascend950);
# 派生模式下 soc_version 用于匹配 device yaml (device_spec.match_device_spec)
_SOC_FAMILIES = ("ascend950", "ascend960")
# soc_version 缺失时的默认家族: 与旧版行为一致 (原 8p_server/1d_pod 表即 ascend950)
_SOC_FAMILY_DEFAULT = "ascend950"
_SOC_VERSION_DEFAULT = "Ascend950"


def _normalize_port_type(value) -> str:
    """端口类型归一化(小写): 仅接受 x2/x4(不区分大小写), 非法值报错。"""
    normalized = str(value if value is not None else _PORT_TYPE_DEFAULT).strip().lower()
    if normalized not in _PORT_TYPES:
        raise ValueError(
            f"invalid port_type '{value}', only {list(_PORT_TYPES)} supported "
            "(case-insensitive)")
    return normalized


def _normalize_soc_family(value) -> str:
    """soc_version 归一化为家族名: 大小写不敏感前缀匹配 ascend950/ascend960。

    空值回退默认家族 ascend950 (旧库无 Device.soc_version 列);
    非空但不匹配任何家族报错 (device yaml 按家族前缀匹配, 无法选规格)。
    """
    text = str(value if value is not None else "").strip()
    if not text:
        return _SOC_FAMILY_DEFAULT
    lowered = text.lower()
    for family in _SOC_FAMILIES:
        if lowered.startswith(family):
            return family
    raise ValueError(
        f"invalid soc_version '{value}', only {list(_SOC_FAMILIES)} prefixes "
        "supported (case-insensitive)")


@dataclass
class SimConfig:
    """仿真配置参数。

    内部单位: 时延=秒, 带宽=bytes/s。
    JSON 配置单位: 时延=us, 带宽=GBps (from_dict 自动转换)。

    Attributes:
        port_bandwidth: {"die/port": 带宽 (bytes/s)}, 当前生效的 per-port 带宽。
            派生模式下由 with_device_ports() 按 device yaml 速率表 ×
            db 端口角色逐 device 生成 (仅覆盖有角色记录的端口, 其余端口
            由 get_port_bandwidth 按 port_type 查速率表派生, 宽度不随
            记录变化); 旧格式 JSON / standalone 直接配置时即为静态值
            (不被派生覆盖)
        port_gbps: device yaml bandwidth.port_gbps 速率常数表
            {linktype: {port_type: GBps}} (apply_bandwidth_spec 注入);
            None 表示未注入 (legacy JSON 静态表 / 显式 per-port 配置),
            此时表外端口查询将 fail-fast 报错 (无静态默认带宽回退)
        all_port_bandwidths: {"表名": {"die/port": 带宽}}, 旧格式全部端口带宽表
            (表名即配置键 "<表名>_port_bandwidth" 去掉后缀); 非空即 legacy 模式
        topo_type: 旧格式静态表选表键 (legacy 模式专用, 派生模式下无意义)
        soc_version: 芯片版本 (默认 "Ascend950"), 来自 db Device.soc_version 字段
            (集群配置 soc_version 字段经 servers_info.json 入库); 用于匹配
            device yaml (大小写不敏感最长前缀) 与旧格式选表
        port_type: 端口类型 ("x2"/"x4", 默认 "x4"), 来自 db Server.port_type 字段
            (server/pod 拓扑配置 port_type 字段经 servers_info.json 入库);
            派生模式下作为 port_gbps 速率表的宽度键 (ascend950 只有 x4 端口,
            x2 组合缺失报错); d2h 带宽不受影响
        hbm_bandwidth: HBM 总带宽 (bytes/s), 用于 Reduce_Inline / Memcpy
        hbm_utilization: HBM 带宽利用率, 有效带宽 = hbm_bandwidth × hbm_utilization
        hbm_latency: HBM 固定时延 (秒), 默认 50ns, 用于 Reduce_Inline / Memcpy
        bw_profile_set: 带宽利用率配置集 (含多端口 profile_low/high + 单端口 single_port_utilization)
        d2h_bandwidth: DPU d2h (Device-to-Host) 端口带宽 (bytes/s), 用于 DPU 数据传输任务
        d2h_utilization: d2h 带宽利用率, 有效带宽 = d2h_bandwidth × d2h_utilization;
            d2h 默认代表一个端口, 带宽和利用率需配置为单卡可使用的 DPU 带宽
    """
    # 时延 (JSON 配置单位: us)
    local_record_delay: float = 30e-9         # local_record 固定耗时 (秒), 默认 30ns, JSON 值单位: us
    remote_record_delay: float = 1e-6         # remote_record 固定耗时 (秒), 默认 1us, JSON 值单位: us
    local_wait_delay: float = 30e-9           # local_wait 固定耗时 (秒), 默认 30ns, JSON 值单位: us
    remote_wait_delay: float = 1e-6           # remote_wait 固定耗时 (秒), 默认 1us, JSON 值单位: us
    hbm_latency: float = 50e-9               # HBM 固定时延 (秒), 默认 50ns, JSON 值单位: us
    # 带宽 (JSON 配置单位: GBps)
    topo_type: str = "8p_server"              # 旧格式静态表选表键 (legacy 模式专用)
    port_bandwidth: dict[str, float] = field(default_factory=dict)  # 当前生效的端口带宽
    all_port_bandwidths: dict[str, dict[str, float]] = field(default_factory=dict)  # 旧格式全部端口带宽表
    # device yaml bandwidth.port_gbps 速率常数表 {linktype: {port_type: GBps}}
    # (apply_bandwidth_spec 注入; None = 未注入, 表外端口查询 fail-fast 报错)
    port_gbps: Optional[dict] = None
    # 芯片版本 (db Device.soc_version): 匹配 device yaml (最长前缀) 与旧格式选表
    soc_version: str = _SOC_VERSION_DEFAULT
    # 端口类型 ("x2"/"x4", db Server.port_type): 派生模式下为速率表宽度键;
    # ascend950 只有 x4 端口 (x2 组合缺失报错)
    port_type: str = "x4"
    hbm_bandwidth: float = 4e12             # 4000 GB/s, JSON 值单位: GBps
    hbm_utilization: float = 0.7            # HBM 带宽利用率, 有效带宽 = hbm_bandwidth × hbm_utilization
    bw_profile_set: Optional[BandwidthProfileSet] = None
    # DPU d2h (Device-to-Host) 端口带宽与利用率, 用于 DPU 数据传输任务;
    # d2h 默认代表一个端口, 带宽和利用率需配置为单卡可使用的 DPU 带宽
    d2h_bandwidth: float = 32e9            # 32 GB/s, JSON 值单位: GBps
    d2h_utilization: float = 0.8          # d2h 带宽利用率
    # JSON 配置显式提供过的键 (apply_bandwidth_spec 注入时的优先级依据:
    # JSON 显式值 > device yaml > 代码默认); 不参与 repr/eq
    _json_provided: set = field(default_factory=set, repr=False, compare=False)

    @classmethod
    def from_dict(cls, d: dict) -> "SimConfig":
        """从 JSON 字典加载, 时延按 us→s 转换, 带宽按 GBps→B/s 转换。

        旧格式端口带宽表 (legacy 模式, 弃用告警) 按 soc_version +
        topo_type/port_type 选择:
          - 读取 "topo_type" (默认 "8p_server")、"soc_version" (默认 Ascend950)、
            "port_type" (默认 x4)
          - 全部 "<xxx>_port_bandwidth" 存入 all_port_bandwidths
          - ascend950 → "ascend950_<topo_type>" 表 (仅支持 x4, x2 报错);
            ascend960 → "ascend960_<port_type>" 表; 无匹配表报错
          - 兼容更旧格式: 若无任何 "<xxx>_port_bandwidth" 且有 "port_bandwidth",
            直接使用
        新格式 JSON 只应含时延标定项 (notify delay); 带宽规格由 device yaml
        注入 (apply_bandwidth_spec), JSON 显式提供的带宽键优先级更高。
        """
        cfg = cls()
        cfg._json_provided = set(d.keys())
        if "local_record_delay" in d:
            cfg.local_record_delay = float(d["local_record_delay"]) * _US_TO_S
        if "remote_record_delay" in d:
            cfg.remote_record_delay = float(d["remote_record_delay"]) * _US_TO_S
        if "local_wait_delay" in d:
            cfg.local_wait_delay = float(d["local_wait_delay"]) * _US_TO_S
        if "remote_wait_delay" in d:
            cfg.remote_wait_delay = float(d["remote_wait_delay"]) * _US_TO_S
        # topo_type (legacy 选表键)
        cfg.topo_type = d.get("topo_type", "8p_server")
        # 收集旧格式全部 <xxx>_port_bandwidth 配置
        legacy_tables = {key for key in d
                         if key.endswith("_port_bandwidth")
                         and isinstance(d[key], dict)}
        for key in legacy_tables:
            topo_name = key[:-len("_port_bandwidth")]
            cfg.all_port_bandwidths[topo_name] = {
                k: float(v) * _GBPS_TO_BPS for k, v in d[key].items()}
        # 兼容更旧格式: 无任何分组表但有 port_bandwidth
        if not cfg.all_port_bandwidths and "port_bandwidth" in d:
            cfg.port_bandwidth = {k: float(v) * _GBPS_TO_BPS
                                  for k, v in d["port_bandwidth"].items()}
        if cfg.all_port_bandwidths or "port_bandwidth" in d:
            _logger.warning(
                "deprecated per-port bandwidth table(s) in JSON config %s: "
                "port bandwidth is now derived from device yaml "
                "bandwidth.port_gbps (linktype x port_type rates), see "
                "config/device/*.yaml and device_spec.py",
                sorted(legacy_tables) if legacy_tables else ["port_bandwidth"])
        if "default_port_bandwidth" in d:
            raise ValueError(
                "config key 'default_port_bandwidth' is no longer supported: "
                "port bandwidth is derived from device yaml "
                "bandwidth.port_gbps (linktype x port_type rates) and device "
                "spec is now mandatory (fail-fast when not locatable); "
                "remove the key and migrate to config/device/*.yaml")
        # soc_version / port_type: 派生模式下匹配 device yaml / 作速率表宽度键;
        # legacy 模式下共同决定静态表选择。权威来源为 db Device.soc_version /
        # Server.port_type (pipeline 覆盖); 配置文件可给缺省值。
        if "soc_version" in d:
            cfg.soc_version = str(d["soc_version"] or "").strip() \
                or _SOC_VERSION_DEFAULT
            _normalize_soc_family(cfg.soc_version)
        if "port_type" in d:
            cfg.port_type = _normalize_port_type(d["port_type"])
        cfg._select_port_bandwidth()
        if "hbm_bandwidth" in d:
            cfg.hbm_bandwidth = float(d["hbm_bandwidth"]) * _GBPS_TO_BPS
        if "hbm_utilization" in d:
            cfg.hbm_utilization = float(d["hbm_utilization"])
        if "hbm_latency" in d:
            cfg.hbm_latency = float(d["hbm_latency"]) * _US_TO_S
        if "bw_profile_set" in d:
            cfg.bw_profile_set = BandwidthProfileSet.from_dict(d["bw_profile_set"])
        if "d2h_bandwidth" in d:
            cfg.d2h_bandwidth = float(d["d2h_bandwidth"]) * _GBPS_TO_BPS
        if "d2h_utilization" in d:
            cfg.d2h_utilization = float(d["d2h_utilization"])
        return cfg

    def to_dict(self) -> dict:
        """序列化为 JSON 字典, 时延按 s→us, 带宽按 B/s→GBps。"""
        d = {
            "local_record_delay": self.local_record_delay / _US_TO_S,
            "remote_record_delay": self.remote_record_delay / _US_TO_S,
            "local_wait_delay": self.local_wait_delay / _US_TO_S,
            "remote_wait_delay": self.remote_wait_delay / _US_TO_S,
            "topo_type": self.topo_type,
        }
        # 输出旧格式全部端口带宽表
        for topo_name, bw_dict in self.all_port_bandwidths.items():
            d[f"{topo_name}_port_bandwidth"] = {
                k: v / _GBPS_TO_BPS for k, v in bw_dict.items()}
        # 若无分组配置, 回退为 port_bandwidth
        if not self.all_port_bandwidths:
            d["port_bandwidth"] = {k: v / _GBPS_TO_BPS
                                   for k, v in self.port_bandwidth.items()}
        if self.port_gbps is not None:
            d["port_gbps"] = self.port_gbps
        d["soc_version"] = self.soc_version
        d["port_type"] = self.port_type
        d["hbm_bandwidth"] = self.hbm_bandwidth / _GBPS_TO_BPS
        d["hbm_utilization"] = self.hbm_utilization
        d["hbm_latency"] = self.hbm_latency / _US_TO_S
        if self.bw_profile_set is not None:
            d["bw_profile_set"] = self.bw_profile_set.to_dict()
        d["d2h_bandwidth"] = self.d2h_bandwidth / _GBPS_TO_BPS
        d["d2h_utilization"] = self.d2h_utilization
        return d

    # ------------------------------------------------------------------
    # device yaml 带宽规格注入与端口带宽派生
    # ------------------------------------------------------------------

    def apply_bandwidth_spec(self, spec) -> "SimConfig":
        """注入 device yaml bandwidth 段 (device_spec.BandwidthSpec)。

        优先级: JSON 显式提供 (from_dict 记录 _json_provided) / 显式
        --bw-profile > device yaml > 代码默认。注入项: hbm 带宽/利用率/时延、
        d2h 带宽/利用率、notify 固定时延 4 项
        (notify_latency_us, 原 sim_config.json)、带宽利用率标定
        (utilization, 原 bw_profile.json; 仅 bw_profile_set 为 None 时注入),
        以及速率常数表 port_gbps (仅在未提供旧格式静态表/per-port 表时注入,
        legacy 模式不被派生覆盖)。注入后端口带宽由 with_device_ports() 按
        bw = port_gbps[linktype][port_type] 派生。
        """
        updates = {}
        notify = spec.notify_latency_us
        mapping = (
            ("hbm_bandwidth", spec.hbm_gbps * _GBPS_TO_BPS),
            ("hbm_utilization", spec.hbm_utilization),
            ("hbm_latency", spec.hbm_latency_us * _US_TO_S),
            ("d2h_bandwidth", spec.d2h_gbps * _GBPS_TO_BPS),
            ("d2h_utilization", spec.d2h_utilization),
            ("local_record_delay", notify["local_record"] * _US_TO_S),
            ("remote_record_delay", notify["remote_record"] * _US_TO_S),
            ("local_wait_delay", notify["local_wait"] * _US_TO_S),
            ("remote_wait_delay", notify["remote_wait"] * _US_TO_S),
        )
        for key, value in mapping:
            if key not in self._json_provided:
                updates[key] = value
        if not self.all_port_bandwidths and not self.port_bandwidth:
            updates["port_gbps"] = spec.port_gbps
        # 利用率标定: 显式 --bw-profile / JSON bw_profile_set 优先, 缺失才注入
        if self.bw_profile_set is None and spec.utilization:
            updates["bw_profile_set"] = BandwidthProfileSet.from_dict(
                spec.utilization)
        cfg = replace(self, **updates)
        if updates.get("port_gbps"):
            # 注入速率表后立即校验当前 port_type 宽度存在 (ascend950+x2 早期报错)
            cfg._validate_port_type_rates()
        return cfg

    def with_device_ports(self, port_roles: Optional[dict]) -> "SimConfig":
        """按 per-device 端口角色派生扁平 port_bandwidth 表的 config 副本。

        Args:
            port_roles: {port_name: "direct"|"clos"} (db_reader.load_port_roles
                按设备查出的该设备端口角色); None/空 (旧库、standalone、无
                Link 记录) 或无速率表时原样返回 self, 端口带宽在
                get_port_bandwidth 中同样按 port_type 查速率表派生
                (宽度不随是否有记录变化, linktype 缺省 clos);
                无速率表时表外端口查询 fail-fast 报错。

        派生公式: bw(port) = port_gbps[role][port_type] (GBps → bytes/s),
        仅覆盖 port_roles 中有角色记录的端口; 无记录端口不走本表, 由
        get_port_bandwidth 按 port_type 查表 (见 _default_link_type)。
        legacy 模式 (JSON 显式提供静态表) 与已显式配置 per-port 带宽时不派生。
        d2h 端口不入角色表 (get_port_bandwidth 特判恒走 d2h_bandwidth)。
        (linktype, port_type) 组合在速率表缺失 → fail-fast 报错
        (如 ascend950 + x2: 950 只有 x4 端口)。
        """
        if not port_roles or not self.port_gbps:
            return self
        if self.all_port_bandwidths or self.port_bandwidth:
            return self
        port_bw = {name: self._rate_gbps(role) * _GBPS_TO_BPS
                   for name, role in port_roles.items()}
        return replace(self, port_bandwidth=port_bw)

    def _rate_gbps(self, link_type: str) -> float:
        """查速率常数表 port_gbps[linktype][port_type] (GBps), 组合缺失报错。"""
        rates = (self.port_gbps or {}).get(link_type)
        if not rates:
            raise ValueError(
                f"device spec port_gbps has no linktype '{link_type}' "
                f"(available: {sorted(self.port_gbps or {})}); "
                f"soc_version='{self.soc_version}'")
        if self.port_type not in rates:
            raise ValueError(
                f"soc_version '{self.soc_version}' ({link_type} ports) only "
                f"supports port_type {sorted(rates)}, got '{self.port_type}'")
        return float(rates[self.port_type])

    def _default_link_type(self) -> str:
        """角色未知 (无 Link 记录) 端口的缺省 linktype, 宽度键仍为 port_type。

        优先 clos (交换网为无 Link 记录端口的常态形态);
        clos 档缺失或不含当前 port_type 宽度时, 取任一含该宽度的档位
        (名称序); 全部档位均不含该宽度时回退 clos/首档, 由 _rate_gbps
        统一 fail-fast 报出组合缺失 (正常已被 _validate_port_type_rates
        在配置阶段拦截, 此处兜底)。
        """
        rates = self.port_gbps or {}
        if not rates:
            return "clos"
        if self.port_type in (rates.get("clos") or {}):
            return "clos"
        candidates = sorted(link_type for link_type, widths in rates.items()
                            if self.port_type in (widths or {}))
        if candidates:
            return candidates[0]
        return "clos" if "clos" in rates else sorted(rates)[0]

    def _validate_port_type_rates(self) -> None:
        """派生模式下的 port_type 早期校验: 速率表须含该宽度的任一档位。

        与旧版 "ascend950 配置 x2 报错" 同语义 (950 速率表只有 x4);
        逐 linktype 的组合校验推迟到 with_device_ports 派生时。
        """
        widths = set()
        for rates in (self.port_gbps or {}).values():
            widths |= set(rates)
        if widths and self.port_type not in widths:
            raise ValueError(
                f"soc_version '{self.soc_version}' has no port_gbps rates for "
                f"port_type '{self.port_type}' (available: {sorted(widths)})")

    def describe_bandwidth_source(self) -> str:
        """当前端口带宽来源的一行说明 (供各入口打印)。"""
        if self.all_port_bandwidths:
            return (f"legacy static table '{self.bandwidth_table_key}"
                    f"_port_bandwidth' (deprecated, migrate to device yaml "
                    f"bandwidth.port_gbps)")
        if self.port_bandwidth and self.port_gbps is None:
            return "explicit per-port bandwidth (json/standalone)"
        if self.port_gbps:
            return (f"derived from device spec rates "
                    f"port_gbps[linktype][{self.port_type}]={self.port_gbps} "
                    f"(all ports keyed by port_type, ports without link "
                    f"records default to linktype "
                    f"'{self._default_link_type()}')")
        return ("no port bandwidth source (no device spec rates and no "
                "per-port table); port queries will fail fast")

    # ------------------------------------------------------------------
    # 端口带宽查询
    # ------------------------------------------------------------------

    def get_port_bandwidth(self, port_id: str) -> float:
        """查单个端口带宽 (bytes/s)。

        d2h 端口使用 d2h_bandwidth, 不受速率表/派生影响。
        其余端口取当前 port_bandwidth 表 (派生模式为 with_device_ports
        生成, legacy 模式为静态表选择结果); 表中无该端口 (无 Link/角色
        记录) 时, 派生模式下**同样按 port_type 查速率表派生** —— 端口
        宽度 (x2/x4) 只由 port_type 决定, 与是否有建链记录无关,
        linktype 缺省取 clos (无 clos 档取任一含该宽度的档位)。
        无速率表 (legacy JSON 静态表 / 显式 per-port 配置) 时无任何默认
        带宽回退, 表外端口直接 fail-fast 报错 (device spec 为必选项)。
        """
        if port_id == "d2h":
            return self.d2h_bandwidth
        if port_id in self.port_bandwidth:
            return self.port_bandwidth[port_id]
        if self.port_gbps:
            link_type = self._default_link_type()
            rate = self._rate_gbps(link_type)
            _logger.info(
                "port '%s' has no role record, bandwidth derived from device "
                "spec rates port_gbps[%s][%s] = %.4f GBps (port_type only, "
                "independent of link records)",
                port_id, link_type, self.port_type, rate)
            return rate * _GBPS_TO_BPS
        raise ValueError(
            f"port '{port_id}' has no bandwidth source: not in the per-port "
            f"bandwidth map and no device spec rate table "
            f"(soc_version={self.soc_version}, port_type={self.port_type}); "
            f"legacy JSON static table / explicit per-port config must cover "
            f"every queried port, or migrate to device yaml "
            f"bandwidth.port_gbps (config/device/*.yaml, mandatory)")

    @property
    def soc_family(self) -> str:
        """soc_version 归一化家族 (ascend950/ascend960), 非法值报错。"""
        return _normalize_soc_family(self.soc_version)

    @property
    def bandwidth_table_key(self) -> str:
        """[legacy] 旧格式静态表表名 (配置键 '<表名>_port_bandwidth' 的 <表名>)。

        仅 all_port_bandwidths 非空 (JSON 提供旧格式表) 时有意义:
        ascend950 按 topo_type 选表 (仅支持 x4 端口, port_type=x2 报错);
        ascend960 按 port_type 选表 (ascend960_x2/ascend960_x4)。
        """
        family = self.soc_family
        if family == "ascend950":
            if self.port_type != "x4":
                raise ValueError(
                    f"soc_version '{self.soc_version}' (ascend950) only supports "
                    f"port_type 'x4' (no x2 ports), got '{self.port_type}'")
            return f"ascend950_{self.topo_type}"
        return f"ascend960_{self.port_type}"

    def _select_port_bandwidth(self) -> None:
        """[legacy] 按 soc_version + topo_type/port_type 选择旧格式静态表。

        无分组表 (新格式/缺省构造) 时不选择;
        选出的表不在配置中 (soc_version 与带宽表不匹配) 报错。
        """
        if not self.all_port_bandwidths:
            return
        key = self.bandwidth_table_key
        if key not in self.all_port_bandwidths:
            available = ", ".join(sorted(self.all_port_bandwidths)) or "(none)"
            raise ValueError(
                f"soc_version='{self.soc_version}' topo_type='{self.topo_type}' "
                f"port_type='{self.port_type}' has no corresponding "
                f"'{key}_port_bandwidth' in config, available: {available}")
        self.port_bandwidth = self.all_port_bandwidths[key]

    def with_soc_and_port_type(self, soc_version: str = None,
                               port_type: str = None) -> "SimConfig":
        """返回设置 soc_version/port_type 后的 config 副本。

        soc_version 权威来源为 db Device.soc_version (集群配置 soc_version 字段),
        port_type 权威来源为 db Server.port_type (server/pod 拓扑配置 port_type
        字段)。派生模式下 port_type 作为速率表宽度键, 设置后立即校验该宽度在
        port_gbps 中存在 (ascend950+x2 组合缺失报错, 与旧版行为一致);
        legacy 模式下同时设置后再选表, 避免逐项生效时按旧值选表产生中间态
        误报 (如目标为 ascend960+x2 时, 先按 ascend950 校验 x2 报错)。
        值均不变时原样返回 self。
        """
        new_soc = (self.soc_version if soc_version is None
                   else str(soc_version).strip() or _SOC_VERSION_DEFAULT)
        new_port = (self.port_type if port_type is None
                    else _normalize_port_type(port_type))
        _normalize_soc_family(new_soc)
        if new_soc == self.soc_version and new_port == self.port_type:
            return self
        cfg = replace(self, soc_version=new_soc, port_type=new_port)
        if cfg.all_port_bandwidths:
            cfg._select_port_bandwidth()
        elif cfg.port_gbps:
            cfg._validate_port_type_rates()
        return cfg

    def with_soc_version(self, soc_version: str) -> "SimConfig":
        """返回设置 soc_version 后的 config 副本 (其余字段共享)。"""
        return self.with_soc_and_port_type(soc_version=soc_version)

    def with_port_type(self, port_type: str) -> "SimConfig":
        """返回设置 port_type 后的 config 副本 (其余字段共享)。

        port_type 权威来源为 db Server.port_type (server/pod 拓扑配置 port_type
        字段经 servers_info.json 入库); 派生模式下为速率表宽度键,
        legacy 模式下决定旧格式静态表选择 (ascend960_x2/ascend960_x4)。
        """
        return self.with_soc_and_port_type(port_type=port_type)

    def get_ports_total_bandwidth(self, port_ids: Union[str, list[str]]) -> float:
        """查一个或多个端口的总带宽 (bytes/s), 多端口求和。"""
        if isinstance(port_ids, str):
            port_ids = [port_ids]
        return sum(self.get_port_bandwidth(pid) for pid in port_ids)

    def for_jetty_num(self, jetty_num: int) -> "SimConfig":
        """返回按 jetty 数折算 bw_profile_set 后的 config 副本 (其余字段共享)。

        jetty_num 为折算用实际并行 jetty 数 (db 入口由 resolve_group_jetty_num
        解析: 任务 jettyId 命中 > CCU 图搬运命中 > RaJetty > CcuChannelTab,
        env 落库值 OpDetailTab.ubMultiChannelNum 仅旧库兜底, 现代 db 绝不
        回退 env; 无 db 入口显式指定):
        >1 时 multi_port_utilization_low 各档利用率抬升
        (jetty_num - 1) × jetty_utilization_step (见 bandwidth_profile)。
        未配置 bw_profile_set (利用率恒 1.0) 或 jetty_num <= 1 时原样返回 self。
        """
        if self.bw_profile_set is None or int(jetty_num or 1) <= 1:
            return self
        return replace(self, bw_profile_set=
                       self.bw_profile_set.for_jetty_num(jetty_num))

    def describe_jetty_num(self, jetty_num: int) -> str:
        """多 jetty 折算的一行说明 (供各入口打印, 未折算时说明原因)。"""
        num = int(jetty_num or 1)
        if num <= 1:
            return f"jetty_num={num}, using original multi_port_utilization_low table"
        if self.bw_profile_set is None:
            return (f"jetty_num={num}, but bw_profile not configured "
                    "(utilization constant 1.0), not scaled")
        step = self.bw_profile_set.jetty_utilization_step
        return (f"jetty_num={num}, multi_port_utilization_low each tier "
                f"+{(num - 1) * step:.6f} (step={step})")

    @classmethod
    def default_for_task_txt(cls) -> "SimConfig":
        """task.txt 解析模式下的默认配置。"""
        return cls(
            local_record_delay=30e-9,
            remote_record_delay=1e-6,
            local_wait_delay=30e-9,
            remote_wait_delay=1e-6,
            topo_type="8p_server",
            port_bandwidth={},
            all_port_bandwidths={},
            soc_version=_SOC_VERSION_DEFAULT,
            hbm_bandwidth=4e12,
            hbm_utilization=0.7,
            hbm_latency=50e-9,
            d2h_bandwidth=32e9,
            d2h_utilization=0.8,
        )
