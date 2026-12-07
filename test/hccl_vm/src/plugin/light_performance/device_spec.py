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

"""device spec yaml 加载模块 (config/device/*.yaml 的 bandwidth 段)。

轻量性能仿真参数的唯一权威源为 device yaml (设计文档
ccu_memory_model_refactor_design.md T11/O7 第二期收敛; 原插件目录
sim_config.json / bw_profile.json 已删除, 内容全部并入本段):
    hbm 带宽/利用率/时延、d2h 带宽/利用率、端口基础速率常数表 port_gbps (linktype × port_type → GBps),
    notify 固定时延 notify_latency_us (原 sim_config.json 4 项),
    带宽利用率标定 utilization (原 bw_profile.json, 按芯片代际各自标定,
    A5/A6 当前恰好同值, 两份独立演化)。

per-port 带宽不再静态配置, 由仿真运行时纯函数派生 (simulator/config.py):
    bw(port) = port_gbps[linktype][port_type]
端口宽度 (x2/x4) 只由 port_type 决定, 与端口是否有 Link 记录无关:
linktype (direct/clos) 取 db Link.type + EndPointPortMapping/Port join
(db_reader.load_port_roles, 端口角色的拓扑权威为 server/pod 配置 pin_map),
无记录端口 linktype 缺省取 clos (无 clos 档取任一含该宽度的档位);
port_type (x2/x4) 来自 db Server.port_type (server/pod 拓扑配置字段,
server 级声明、缺省 x4);
d2h 端口不走速率表, 恒用 d2h_gbps × d2h_utilization。

匹配规则与 C++ DeviceSpecRegistry 一致 (device_spec_registry.cc):
    以 yaml 的 name 字段对 soc_version 做**大小写不敏感最长前缀**匹配
    (如 "Ascend950DT_95A1".startswith("ascend950"));
    多份命中取 name 最长者, 最长仍并列或零命中 → 报错。

目录定位 (find_device_config_dir, 依次尝试):
    1. 调用方显式指定 (manifest setting device_spec_dir / CLI --device-spec-dir)
    2. 环境变量 HCCL_VM_DEVICE_SPEC_DIR
    3. 自插件目录逐级上溯找 <ancestor>/config/device (安装树 <installRoot>)
    4. 自插件目录逐级上溯找 <ancestor>/asset/cluster_model/config/device (源码树)
定位失败 fail-fast 报错中止 (device spec 为性能仿真必选项, 无静态默认带宽
回退); 目录存在但 yaml 缺失 bandwidth 段任一必填子项或值非法 → 同样
fail-fast 报错 (配置错不允许静默)。
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

# 环境变量覆盖 device yaml 目录 (与 C++ 侧 hccl-vm device spec show --dir 同语义)
DEVICE_SPEC_DIR_ENV = "HCCL_VM_DEVICE_SPEC_DIR"

# 安装树/源码树的 device 配置相对目录 (CMakeLists.txt 安装 config/device;
# 源码树为 asset/cluster_model/config/device)
_DEVICE_DIR_RELPATHS = (
    os.path.join("config", "device"),
    os.path.join("asset", "cluster_model", "config", "device"),
)

# port_gbps 的 linktype 合法值: 与 server/pod 拓扑配置 pin_map 对应
# (1=device直连→direct, 2=device连交换机→clos; 3=d2h 走独立 d2h_gbps 不入表)
LINK_TYPES = ("direct", "clos")
# port_type 合法值: 与 server/pod 拓扑配置 port_type 字段一致 (x2 带宽为 x4 一半)
PORT_TYPES = ("x2", "x4")

# notify_latency_us 必填键 (原 sim_config.json 4 项): 本端/远端 record/wait 固定时延
NOTIFY_LATENCY_KEYS = ("local_record", "remote_record", "local_wait", "remote_wait")
# utilization 曲线键 (原 bw_profile.json 键名, BandwidthProfileSet.from_dict 直接复用;
# profile_low/profile_high 为其历史别名, 校验时同样接受)
UTILIZATION_CURVE_ALIASES = (
    ("multi_port_utilization_low", "profile_low"),
    ("multi_port_utilization_high", "profile_high"),
)


@dataclass
class BandwidthSpec:
    """device yaml bandwidth 段 (单位: 带宽 GBps, 时延 us; 消费侧自行换算 SI)。

    Attributes:
        name: spec 标识 (yaml name 字段, 如 "ascend950")
        path: yaml 文件路径 (报错信息用)
        port_gbps: 端口基础速率常数表 {linktype: {port_type: GBps}},
            每端口带宽 = port_gbps[linktype][port_type] (派生, 不按端口平铺)
        hbm_gbps: HBM 带宽 (GBps)
        hbm_utilization: HBM 带宽利用率 (有效带宽 = hbm_gbps × hbm_utilization)
        hbm_latency_us: HBM 固定时延 (us)
        d2h_gbps: DPU d2h 单卡可用带宽 (GBps), 不受 port_type 影响
        d2h_utilization: d2h 带宽利用率
        notify_latency_us: notify 固定时延 {local_record/remote_record/
            local_wait/remote_wait: us} (原 sim_config.json 4 项)
        utilization: 带宽利用率标定 dict (原 bw_profile.json 原样键名,
            由 BandwidthProfileSet.from_dict 消费; 按芯片代际各自标定)
    """
    name: str
    path: str
    port_gbps: dict = field(default_factory=dict)
    hbm_gbps: float = 0.0
    hbm_utilization: float = 0.0
    hbm_latency_us: float = 0.0
    d2h_gbps: float = 0.0
    d2h_utilization: float = 0.0
    notify_latency_us: dict = field(default_factory=dict)
    utilization: dict = field(default_factory=dict)

    def get_port_gbps(self, link_type: str, port_type: str) -> float:
        """查 (linktype, port_type) 的基础速率 (GBps), 组合缺失 fail-fast 报错。"""
        rates = self.port_gbps.get(link_type)
        if rates is None:
            raise ValueError(
                f"{self.path}: bandwidth.port_gbps has no linktype '{link_type}' "
                f"(available: {sorted(self.port_gbps)})")
        if port_type not in rates:
            raise ValueError(
                f"{self.path}: bandwidth.port_gbps.{link_type} has no port_type "
                f"'{port_type}' (available: {sorted(rates)}), soc '{self.name}' "
                f"does not support {port_type} on {link_type} ports")
        return float(rates[port_type])


def _require_positive(node: dict, key: str, path: str,
                      allow_zero: bool = False) -> float:
    """读取数值字段并校验为正 (allow_zero 时允许 0), 缺失/非法 fail-fast。"""
    if key not in node:
        raise ValueError(f"{path}: missing required key '{key}'")
    try:
        value = float(node[key])
    except (TypeError, ValueError):
        raise ValueError(f"{path}.{key}: not a number: {node[key]!r}")
    limit = ">= 0" if allow_zero else "> 0"
    if value < 0 or (value == 0 and not allow_zero):
        raise ValueError(f"{path}.{key}: must be {limit}, got {value}")
    return value


def _parse_port_gbps(node, path: str) -> dict:
    """解析并校验 port_gbps 常数表 {linktype: {port_type: GBps}}。"""
    if not isinstance(node, dict) or not node:
        raise ValueError(f"{path}: port_gbps must be a non-empty mapping "
                         f"{{linktype: {{port_type: GBps}}}}, got {node!r}")
    table = {}
    for link_type, widths in node.items():
        if link_type not in LINK_TYPES:
            raise ValueError(
                f"{path}.port_gbps: invalid linktype '{link_type}' "
                f"(allowed: {list(LINK_TYPES)})")
        if not isinstance(widths, dict) or not widths:
            raise ValueError(
                f"{path}.port_gbps.{link_type}: must be a non-empty mapping "
                f"{{port_type: GBps}}, got {widths!r}")
        rates = {}
        for port_type, gbps in widths.items():
            if port_type not in PORT_TYPES:
                raise ValueError(
                    f"{path}.port_gbps.{link_type}: invalid port_type "
                    f"'{port_type}' (allowed: {list(PORT_TYPES)})")
            try:
                value = float(gbps)
            except (TypeError, ValueError):
                raise ValueError(
                    f"{path}.port_gbps.{link_type}.{port_type}: "
                    f"not a number: {gbps!r}")
            if value <= 0:
                raise ValueError(
                    f"{path}.port_gbps.{link_type}.{port_type}: "
                    f"must be > 0, got {value}")
            rates[port_type] = value
        table[link_type] = rates
    return table


def _parse_utilization(node: dict, key: str, path: str) -> float:
    """读取利用率字段并校验 (0, 1] 区间, 缺失/非法 fail-fast。"""
    value = _require_positive(node, key, path)
    if value > 1.0:
        raise ValueError(f"{path}.{key}: utilization must be in (0, 1], "
                         f"got {value}")
    return value


def _parse_notify_latency_us(node, path: str) -> dict:
    """解析并校验 notify_latency_us 段 (原 sim_config.json 4 项, 单位 us)。

    4 个键全部必填 (fail-fast), 值须为 >= 0 的数值; 返回 {key: float}。
    """
    if not isinstance(node, dict):
        raise ValueError(
            f"{path}: missing required section 'notify_latency_us' "
            f"(notify 固定时延, 原 sim_config.json 4 项), got {node!r}")
    result = {}
    for key in NOTIFY_LATENCY_KEYS:
        if key not in node:
            raise ValueError(
                f"{path}.notify_latency_us: missing required key '{key}' "
                f"(required: {list(NOTIFY_LATENCY_KEYS)})")
        try:
            value = float(node[key])
        except (TypeError, ValueError):
            raise ValueError(
                f"{path}.notify_latency_us.{key}: not a number: {node[key]!r}")
        if value < 0:
            raise ValueError(
                f"{path}.notify_latency_us.{key}: must be >= 0, got {value}")
        result[key] = value
    return result


def _parse_utilization_profile(node, path: str) -> dict:
    """解析并校验 utilization 段 (原 bw_profile.json, 键名原样复用)。

    校验后返回**原始 dict** (BandwidthProfileSet.from_dict 直接消费, 含
    profile_low/profile_high 历史别名兼容); 校验规则:
      - multi_port_utilization_low/high (或别名): 必填, 非空, 键可转 int 且
        > 0 (数据量 bytes), 值 ∈ [0, 1] (利用率)
      - single_port_utilization: 必填, ∈ [0, 1]
      - jetty_utilization_step: 必填, > 0 (区间夹取 [0.0109, 0.044] 在
        bandwidth_profile.py 消费侧处理, 此处不重复)
    """
    if not isinstance(node, dict) or not node:
        raise ValueError(
            f"{path}: missing required section 'utilization' "
            f"(带宽利用率标定, 原 bw_profile.json), got {node!r}")
    for canon, alias in UTILIZATION_CURVE_ALIASES:
        curve = node.get(canon, node.get(alias))
        if not isinstance(curve, dict) or not curve:
            raise ValueError(
                f"{path}.utilization: '{canon}' must be a non-empty mapping "
                f"{{data_size_bytes: utilization}}, got {curve!r}")
        for size_key, util in curve.items():
            try:
                size = int(size_key)
                value = float(util)
            except (TypeError, ValueError):
                raise ValueError(
                    f"{path}.utilization.{canon}: invalid entry "
                    f"{size_key!r}: {util!r} (expect int bytes -> float)")
            if size <= 0:
                raise ValueError(
                    f"{path}.utilization.{canon}: data size must be > 0, "
                    f"got {size}")
            if not 0.0 <= value <= 1.0:
                raise ValueError(
                    f"{path}.utilization.{canon}[{size}]: utilization must be "
                    f"in [0, 1], got {value}")
    if "single_port_utilization" not in node:
        raise ValueError(
            f"{path}.utilization: missing required key "
            f"'single_port_utilization'")
    single = node["single_port_utilization"]
    try:
        single = float(single)
    except (TypeError, ValueError):
        raise ValueError(
            f"{path}.utilization.single_port_utilization: not a number: "
            f"{single!r}")
    if not 0.0 <= single <= 1.0:
        raise ValueError(
            f"{path}.utilization.single_port_utilization: must be in [0, 1], "
            f"got {single}")
    if "jetty_utilization_step" not in node:
        raise ValueError(
            f"{path}.utilization: missing required key 'jetty_utilization_step'")
    step = node["jetty_utilization_step"]
    try:
        step = float(step)
    except (TypeError, ValueError):
        raise ValueError(
            f"{path}.utilization.jetty_utilization_step: not a number: {step!r}")
    if step <= 0:
        raise ValueError(
            f"{path}.utilization.jetty_utilization_step: must be > 0, "
            f"got {step}")
    return dict(node)


def load_bandwidth_spec(yaml_path: str) -> BandwidthSpec:
    """加载单份 device yaml 的 bandwidth 段, 缺段/缺字段/非法值 fail-fast 报错。"""
    import yaml  # 延迟导入: PyYAML 为 generate_cluster_topo.sh 既有依赖
    with open(yaml_path, "r", encoding="utf-8") as f:
        doc = yaml.safe_load(f)
    if not isinstance(doc, dict):
        raise ValueError(f"{yaml_path}: not a yaml mapping")
    name = str(doc.get("name") or "").strip()
    if not name:
        raise ValueError(f"{yaml_path}: missing 'name' field")
    bandwidth = doc.get("bandwidth")
    if not isinstance(bandwidth, dict):
        raise ValueError(
            f"{yaml_path}: missing 'bandwidth' section (device spec 带宽规格"
            f"为性能仿真必填段, 见 ccu_memory_model_refactor_design.md T11)")
    path = f"{yaml_path}: bandwidth"
    if "default_port_gbps" in bandwidth:
        # 已删除的键: 端口带宽只按 port_gbps[linktype][port_type] 派生,
        # 残留键静默忽略会掩盖迁移遗漏, fail-fast 提示删除
        raise ValueError(
            f"{path}: 'default_port_gbps' is no longer supported (port "
            f"bandwidth is derived from port_gbps[linktype][port_type] "
            f"only, no static default fallback); remove the key")
    spec = BandwidthSpec(
        name=name,
        path=yaml_path,
        port_gbps=_parse_port_gbps(bandwidth.get("port_gbps"), path),
        hbm_gbps=_require_positive(bandwidth, "hbm_gbps", path),
        hbm_utilization=_parse_utilization(bandwidth, "hbm_utilization", path),
        hbm_latency_us=_require_positive(bandwidth, "hbm_latency_us", path,
                                         allow_zero=True),
        d2h_gbps=_require_positive(bandwidth, "d2h_gbps", path),
        d2h_utilization=_parse_utilization(bandwidth, "d2h_utilization", path),
        notify_latency_us=_parse_notify_latency_us(
            bandwidth.get("notify_latency_us"), path),
        utilization=_parse_utilization_profile(
            bandwidth.get("utilization"), path),
    )
    return spec


def find_device_config_dir(explicit: str = None) -> str:
    """定位 device yaml 目录, 找不到返回 None (由调用方 fail-fast 报错)。

    查找顺序见模块 docstring; explicit 非空但不存在时报错 (显式指定不容错)。
    """
    if explicit:
        if not os.path.isdir(explicit):
            raise ValueError(
                f"device spec dir not found: {explicit}")
        return explicit
    env_dir = os.environ.get(DEVICE_SPEC_DIR_ENV)
    if env_dir:
        if not os.path.isdir(env_dir):
            raise ValueError(
                f"{DEVICE_SPEC_DIR_ENV}={env_dir} is not a directory")
        return env_dir
    here = os.path.dirname(os.path.abspath(__file__))
    ancestor = here
    while True:
        for rel in _DEVICE_DIR_RELPATHS:
            candidate = os.path.join(ancestor, rel)
            if os.path.isdir(candidate):
                return candidate
        parent = os.path.dirname(ancestor)
        if parent == ancestor:
            return None
        ancestor = parent


def load_device_specs(spec_dir: str) -> dict:
    """加载目录下全部 device yaml, 返回 {name(小写): BandwidthSpec}。

    与 C++ DeviceSpecRegistry.LoadAll 同口径: 目录下无 *.yaml 报错;
    任一文件解析失败即整体失败 (fail-fast, 不留半成品)。
    """
    paths = sorted(
        os.path.join(spec_dir, f) for f in os.listdir(spec_dir)
        if f.endswith((".yaml", ".yml")))
    if not paths:
        raise ValueError(
            f"device spec dir is empty (expect at least one *.yaml): {spec_dir}")
    specs = {}
    for path in paths:
        spec = load_bandwidth_spec(path)
        key = spec.name.lower()
        if key in specs:
            raise ValueError(
                f"duplicate device spec name '{spec.name}': "
                f"{specs[key].path} vs {path}")
        specs[key] = spec
    return specs


def match_device_spec(soc_version: str, specs: dict) -> BandwidthSpec:
    """按 soc_version 匹配 spec: 大小写不敏感最长前缀 (同 C++ 匹配规则)。

    "Ascend950DT_95A1" → name="ascend950"; 多份命中取 name 最长者,
    最长仍并列或零命中报错 (fail-fast)。
    """
    text = str(soc_version or "").strip().lower()
    if not text:
        raise ValueError("cannot match device spec: empty soc_version")
    hits = [spec for key, spec in specs.items() if text.startswith(key)]
    if not hits:
        raise ValueError(
            f"soc_version '{soc_version}' matches no device spec "
            f"(available: {sorted(specs)})")
    longest = max(len(s.name) for s in hits)
    best = [s for s in hits if len(s.name) == longest]
    if len(best) > 1:
        raise ValueError(
            f"soc_version '{soc_version}' ambiguously matches device specs: "
            f"{sorted(s.name for s in best)}")
    return best[0]


def load_bandwidth_spec_for_soc(soc_version: str, spec_dir: str = None):
    """组合入口: 定位目录 → 加载全部 spec → 按 soc_version 匹配。

    device spec 为性能仿真必选项: 目录定位失败 (无 config/device, 显式
    指定/环境变量路径无效, 自动上溯两级均未命中) 直接 raise ValueError
    中止 —— 不再回退任何静态默认带宽; 目录存在但 yaml 解析/匹配失败
    同样 raise (fail-fast, 配置错不允许静默)。

    Returns:
        (BandwidthSpec, spec_dir)。
    """
    resolved = find_device_config_dir(spec_dir)
    if resolved is None:
        raise ValueError(
            f"device spec dir not found (looked for "
            f"{list(_DEVICE_DIR_RELPATHS)} upward from the plugin dir, env "
            f"{DEVICE_SPEC_DIR_ENV} unset): performance simulation requires "
            f"device yaml bandwidth rates and has no static default "
            f"fallback; install config/device/*.yaml or set "
            f"{DEVICE_SPEC_DIR_ENV}/--device-spec-dir")
    specs = load_device_specs(resolved)
    spec = match_device_spec(soc_version, specs)
    logger.info("device spec matched: %s (%s)", spec.name, spec.path)
    return spec, resolved
