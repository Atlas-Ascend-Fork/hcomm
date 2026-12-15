#!/bin/bash
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# 根据集群拓扑配置文件，生成集群组网目录结构
# 功能：
#   a. 解析集群YAML文件，在输出目录下创建所有超节点组网目录
#   b. 支持两种集群配置格式：
#      - 新格式(扁平)：集群YAML直接包含server_list，每个server通过super_pod_id归属超节点；
#        super_pod_id_range支持闭区间[start, end]或id列表展开，与id/id_range组合为笛卡尔积
#        (每个超节点各自分配一份完整的server id列表，如 super_pod_id_range: [0, 15] +
#        id_range: [0, 127] 表示16个超节点、每超节点128个server，共2048个server)
#      - 旧格式(三层)：集群YAML通过super_node_list引用超节点YAML，超节点YAML中定义server_list
#   c. 支持两种方式获取server拓扑文件：
#      - 如果server_topo是yaml文件，调用generate_server_topo.sh生成topo.json和rootinfo.json
#        (POD形态即yaml中board_num>1时，topo.json为POD级单份放在server目录下
#        (local_id为POD全局id = board_id*每board卡数 + board内物理id)，
#        并在server目录下生成board{b}/子目录，每board一份hccl_rootinfo.json)
#      - 如果server_topo是目录名，从topo_bank/server_topo_bank目录拷贝(递归拷贝，含board子目录)
#   d. 支持id_range扩展：集群配置中super_node_list的id_range，server_list的id_range
#   e. 调用allocate_eid.sh脚本，统一分配叶子节点host和device ports的IP地址/EID
#      (IP按集群规模动态分配: 默认模式S<=255且N<=255时AA=sp+1/BB=srv+1;
#       超出时按动态模式计算AA.BB联合位宽, 详见设计文档IPV4_address_dynamic_allocation_design.md;
#       POD形态下CC段为board_id、DD段为board内endPoint计数, host IP为AA.BB.{board_id}.0)
#   f. 生成servers_info.json文件，记录所有叶子节点的host IP和soc_version信息
#      (每叶子节点一条: server形态=每server一条; POD形态=每board一条;
#       并写入显式super_pod_id/server_id/board_id, 供C++解析器按id匹配而非按位置序匹配)

set -e

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

# 脚本日志级别定义与C++日志一致: 0-trace 1-debug 2-info 3-warn 4-error 5-critical 6-off
# 级别来源优先级: 环境变量SCRIPT_LOG_LEVEL > config/log_config.yaml中script段console_level > 默认info(2)
error_exit() {
    if [[ "$SCRIPT_LOG_LEVEL" -le 4 ]]; then
        echo -e "${RED}[错误] $1${NC}" >&2
    fi
    exit 1
}

success_msg() {
    if [[ "$SCRIPT_LOG_LEVEL" -le 2 ]]; then
        echo -e "${GREEN}[成功] $1${NC}"
    fi
}

info_msg() {
    if [[ "$SCRIPT_LOG_LEVEL" -le 2 ]]; then
        echo -e "${BLUE}[信息] $1${NC}"
    fi
}

warn_msg() {
    if [[ "$SCRIPT_LOG_LEVEL" -le 3 ]]; then
        echo -e "${YELLOW}[警告] $1${NC}"
    fi
}

debug_msg() {
    if [[ "$SCRIPT_LOG_LEVEL" -le 1 ]]; then
        echo -e "$1"
    fi
}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIR="$(dirname "${SCRIPT_DIR}")"

# 从config/log_config.yaml的script段读取console_level作为脚本日志级别;
# 环境变量SCRIPT_LOG_LEVEL已设置合法值时优先使用(支持父脚本/用户注入), 配置缺失时默认info(2)
load_log_level() {
    if [[ "${SCRIPT_LOG_LEVEL:-}" =~ ^[0-6]$ ]]; then
        return
    fi
    local lvl=""
    local cfg="${BASE_DIR}/config/log_config.yaml"
    if [[ -f "$cfg" ]]; then
        lvl=$(awk '/^script:[[:space:]]*(#.*)?$/ {in_script=1; next}
                   in_script && /^[^[:space:]#]/ {exit}
                   in_script && /^[[:space:]]*console_level:/ {
                       sub(/.*console_level:[[:space:]]*/, "")
                       sub(/[[:space:]]*#.*$/, "")
                       gsub(/[[:space:]]/, "")
                       print; exit}' "$cfg")
    fi
    if [[ "$lvl" =~ ^[0-6]$ ]]; then
        SCRIPT_LOG_LEVEL="$lvl"
    else
        SCRIPT_LOG_LEVEL=2
    fi
}
load_log_level
export SCRIPT_LOG_LEVEL

# 拓扑配置目录: 优先使用asset/cluster_model布局(本仓库实际路径), 兼容旧config布局
if [[ -d "${SCRIPT_DIR}/cluster_model/config/cluster" ]]; then
    CLUSTER_CONFIG_DIR="${SCRIPT_DIR}/cluster_model/config/cluster"
    SUPERPOD_CONFIG_DIR="${SCRIPT_DIR}/cluster_model/config/super_pod"
    SERVER_CONFIG_DIR="${SCRIPT_DIR}/cluster_model/config/server_or_pod"
else
    CLUSTER_CONFIG_DIR="${BASE_DIR}/config/cluster"
    SUPERPOD_CONFIG_DIR="${BASE_DIR}/config/super_pod"
    SERVER_CONFIG_DIR="${BASE_DIR}/config/server_or_pod"
fi
SERVER_TOPO_BANK_DIR="${BASE_DIR}/topo_bank/server_topo_bank"
GENERATE_TOPO_SCRIPT="${SCRIPT_DIR}/generate_server_topo.sh"
ALLOCATE_EID_SCRIPT="${SCRIPT_DIR}/allocate_eid.sh"
DEFAULT_OUTPUT_DIR="${BASE_DIR}/config/network/cluster"

resolve_path() {
    local input="$1"
    local default_dir="$2"
    if [[ "$input" = /* ]]; then
        if [[ ! -f "$input" ]]; then
            error_exit "文件不存在: $input"
        fi
        realpath "$input"
    else
        local full_path="${default_dir}/${input}"
        if [[ ! -f "$full_path" ]]; then
            error_exit "文件不存在: $full_path (默认路径: ${default_dir})"
        fi
        realpath "$full_path"
    fi
}

show_usage() {
    cat << EOF
用法: $(basename "$0") [OPTIONS] <集群配置文件>

参数:
    集群配置文件       配置文件路径或文件名
                       绝对路径: 直接使用
                       文件名/相对路径: 在 ${CLUSTER_CONFIG_DIR} 下查找

选项:
    -o, --output DIR   指定输出目录 (默认: ${DEFAULT_OUTPUT_DIR})
    -h, --help         显示帮助信息

示例:
    $(basename "$0") ascend950_cluster_4_server_normal.yaml
    $(basename "$0") /absolute/path/to/cluster_config.yaml
    $(basename "$0") -o /tmp/my_output ascend950_cluster_4_server_normal.yaml

说明:
    1. 解析集群YAML文件，自动检测配置格式（新格式/旧格式）
    2. 新格式：server_list直接在集群YAML中，通过super_pod_id归属超节点；
       super_pod_id_range支持闭区间[start, end]或id列表展开，与id/id_range组合为
       笛卡尔积(每个超节点各自分配一份完整的server id列表)
    3. 旧格式：通过super_node_list引用超节点YAML，超节点YAML中定义server_list
    4. 在输出目录下为每个超节点创建目录
    5. 在超节点目录下为每个server创建目录
    6. 根据server_topo配置生成或拷贝topo.json和rootinfo.json
    7. 调用allocate_eid.sh统一分配IP/EID地址
    8. 生成servers_info.json文件

EOF
}

CLUSTER_YAML_INPUT=""
OUTPUT_DIR=""

while [[ $# -gt 0 ]]; do
    case $1 in
        -h|--help)
            show_usage
            exit 0
            ;;
        -o|--output)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        *)
            CLUSTER_YAML_INPUT="$1"
            shift
            ;;
    esac
done

if [[ -z "$CLUSTER_YAML_INPUT" ]]; then
    error_exit "请指定集群配置文件\n$(show_usage)"
fi

CLUSTER_YAML_PATH="$(resolve_path "$CLUSTER_YAML_INPUT" "$CLUSTER_CONFIG_DIR")"

if [[ -z "$OUTPUT_DIR" ]]; then
    OUTPUT_DIR="${DEFAULT_OUTPUT_DIR}"
fi

if [[ "$SCRIPT_LOG_LEVEL" -le 2 ]]; then
    debug_msg "=========================================="
    debug_msg "  昇腾集群组网拓扑生成工具"
    debug_msg "=========================================="
    debug_msg ""
    debug_msg "集群配置文件: $CLUSTER_YAML_PATH"
    debug_msg "输出根目录: $OUTPUT_DIR"
    debug_msg ""
fi

CLUSTER_BASENAME=$(basename "$CLUSTER_YAML_PATH" .yaml)

OUTPUT_DIR="${OUTPUT_DIR}/${CLUSTER_BASENAME}"

if [[ "$SCRIPT_LOG_LEVEL" -le 2 ]]; then
    echo "集群输出目录: $OUTPUT_DIR"
fi

rm -rf "$OUTPUT_DIR"
mkdir -p "$OUTPUT_DIR"

export CLUSTER_YAML_PATH
export OUTPUT_DIR
export CLUSTER_CONFIG_DIR
export SUPERPOD_CONFIG_DIR
export SERVER_CONFIG_DIR
export SERVER_TOPO_BANK_DIR
export GENERATE_TOPO_SCRIPT
export ALLOCATE_EID_SCRIPT

python3 << 'PYTHON_SCRIPT'
import json
import os
import re
import shutil
import subprocess
import sys
import socket

# 脚本日志级别(与C++日志一致: 0-trace 1-debug 2-info 3-warn 4-error 5-critical 6-off):
# bash侧从config/log_config.yaml的script段读取console_level后经SCRIPT_LOG_LEVEL环境变量传入
try:
    LOG_LEVEL = max(0, min(6, int(os.environ.get('SCRIPT_LOG_LEVEL', '2'))))
except ValueError:
    LOG_LEVEL = 2

def log_error(msg):
    if LOG_LEVEL <= 4:
        print(msg)

def log_warn(msg):
    if LOG_LEVEL <= 3:
        print(msg)

def log_info(msg):
    if LOG_LEVEL <= 2:
        print(msg)

def log_debug(msg):
    if LOG_LEVEL <= 1:
        print(msg)

try:
    import yaml
except ImportError:
    log_error("[错误] 需要PyYAML库，请安装: pip install pyyaml")
    sys.exit(1)

CLUSTER_YAML_PATH = os.environ.get('CLUSTER_YAML_PATH', '')
OUTPUT_DIR = os.environ.get('OUTPUT_DIR', '')
SUPERPOD_CONFIG_DIR = os.environ.get('SUPERPOD_CONFIG_DIR', '')
SERVER_CONFIG_DIR = os.environ.get('SERVER_CONFIG_DIR', '')
SERVER_TOPO_BANK_DIR = os.environ.get('SERVER_TOPO_BANK_DIR', '')
GENERATE_TOPO_SCRIPT = os.environ.get('GENERATE_TOPO_SCRIPT', '')
ALLOCATE_EID_SCRIPT = os.environ.get('ALLOCATE_EID_SCRIPT', '')

URMA_EID_LEN = 16

# PG端口(portgroup端口)的固定端口号
EID_PG_PORT_NUM = 0x3F

def build_eid_string(ip, superpod_id=0, die_id=0, port_num=0):
    """按EID地址分配规则构造128bit EID字符串 (与allocate_eid.sh保持一致):
      127~104: 保留位, 固定全0
      103~96:  super pod id[20:13] (eid[3]; 超节点数>8192时非零)
      95~88:   super pod id[12:5] (eid[4]; 低5位[4:0]由IPV4的superpod段承载;
               超节点数<=511时仅低4位[8:5]非零, 与旧4bit编码逐字节兼容)
      87~86:  die id
      85~80:  端口号 (普通物理端口0-62; PG端口固定0x3F)
      79~32:  保留位, 固定全0
      31~0:   IPV4地址 (AA.BB.CC.DD)
    输出为不带"0x"前缀的32位十六进制字符串, 与hcomm的AddrSetEID输出格式一致
    (解析侧兼容带前缀的旧格式产物)"""
    ip_bytes = socket.inet_pton(socket.AF_INET, ip)
    eid = bytearray(URMA_EID_LEN)
    # super pod id高位[20:5]承载于eid[3..4](低5位[4:0]由IPV4 superpod段承载):
    #   eid[4]=sp_id[12:5](95~88), eid[3]=sp_id[20:13](103~96)。
    # superpod_id<=511时sp_high<=15, 仅eid[4]低4位([8:5])非零且eid[3]=0, 与旧4bit编码逐字节兼容。
    sp_high = superpod_id >> 5
    eid[4] = sp_high & 0xFF                                # 95~88: super pod id[12:5]
    eid[3] = (sp_high >> 8) & 0xFF                         # 103~96: super pod id[20:13]
    eid[5] = ((die_id & 0x3) << 6) | (port_num & 0x3F)     # 87~86: die id; 85~80: 端口号
    eid[12:16] = ip_bytes                                  # 31~0: IPV4地址
    hex_str = ''.join(f'{b:02x}' for b in eid)
    return hex_str

def expand_id_range(entry):
    ids = []
    if 'id' in entry:
        raw = entry['id']
        if isinstance(raw, list):
            ids.extend([int(x) for x in raw])
        else:
            ids.append(int(raw))
    if 'id_range' in entry:
        rng = entry['id_range']
        if isinstance(rng, list) and len(rng) == 2:
            ids.extend(list(range(int(rng[0]), int(rng[1]) + 1)))
        elif isinstance(rng, list):
            ids.extend([int(x) for x in rng])
    return ids

def expand_super_pod_ids(entry):
    """展开server_list条目的超节点归属, 返回超节点id列表。
    支持的字段(与expand_id_range的id/id_range约定一致):
      - super_pod_id_range: 闭区间[start, end]或超节点id列表, 与条目内id/id_range
        组合为笛卡尔积——每个超节点各自分配一份完整的server id列表
      - super_pod_id: 单个超节点id(或id列表)
    未指定时默认归属超节点0(兼容旧配置);
    同时指定super_pod_id_range与super_pod_id时, 以super_pod_id_range为准
    """
    if 'super_pod_id_range' in entry:
        rng = entry['super_pod_id_range']
        if isinstance(rng, list):
            if len(rng) == 2:
                return list(range(int(rng[0]), int(rng[1]) + 1))
            return [int(x) for x in rng]
        return [int(rng)]
    if 'super_pod_id' in entry:
        raw = entry['super_pod_id']
        if isinstance(raw, list):
            return [int(x) for x in raw]
        return [int(raw)]
    return [0]

def find_superpod_yaml(topo_name):
    if not topo_name:
        return None
    if os.path.isfile(topo_name):
        return topo_name
    candidates = [
        os.path.join(SUPERPOD_CONFIG_DIR, topo_name),
        os.path.join(SUPERPOD_CONFIG_DIR, topo_name if topo_name.endswith('.yaml') else topo_name + '.yaml'),
    ]
    for c in candidates:
        if os.path.isfile(c):
            return c
    return None

def find_server_topo(topo_name):
    if not topo_name:
        return None, None
    yaml_candidates = [
        os.path.join(SERVER_CONFIG_DIR, topo_name),
        os.path.join(SERVER_CONFIG_DIR, topo_name if topo_name.endswith('.yaml') else topo_name + '.yaml'),
    ]
    for c in yaml_candidates:
        if os.path.isfile(c):
            return 'yaml', c
    dir_candidates = [
        os.path.join(SERVER_TOPO_BANK_DIR, topo_name),
    ]
    for c in dir_candidates:
        if os.path.isdir(c):
            return 'bank', c
    return None, None

def generate_server_topo(yaml_path, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    cmd = ['bash', GENERATE_TOPO_SCRIPT, yaml_path, '-o', output_dir, '-b']
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        # 子脚本日志全走stdout(generate_server_topo.sh的log_error=print), stderr常为空;
        # 失败时透出stdout尾部(校验报错等关键信息在最后一行)定位根因
        detail = (result.stderr or '').strip()
        if not detail:
            tail_lines = [l for l in result.stdout.strip().splitlines() if l.strip()]
            detail = tail_lines[-1] if tail_lines else '(无输出)'
        log_error(f"  [错误] 生成server拓扑失败: {detail}")
        return False
    # 成功时透传子脚本的warning日志(如net_layer超出layer0~3保留范围被忽略的提示),
    # 避免capture_output导致用户在集群生成主流程中看不到告警
    for line in result.stdout.splitlines():
        if '[警告]' in line:
            log_warn(line.strip())
    return True

def list_leaf_dirs(node_dir):
    """列出一个server目录下的所有"叶子节点"目录(即含topo/rootinfo的目录):
      - POD形态: server目录下有 board{b}/ 子目录, 每个board为一个叶子节点(按board序号数值排序)
      - server形态: server目录自身即叶子节点(返回[node_dir])
    叶子节点是host IP/EID分配与servers_info.json条目的基本单位"""
    if not os.path.isdir(node_dir):
        return [node_dir]
    board_dirs = []
    for name in os.listdir(node_dir):
        full = os.path.join(node_dir, name)
        if os.path.isdir(full) and re.match(r'^board\d+$', name):
            board_dirs.append((int(name[len('board'):]), full))
    if not board_dirs:
        return [node_dir]
    return [d for _, d in sorted(board_dirs)]

def rewrite_leaf_topo_file_path(leaf_dir):
    """把叶子节点目录内rootinfo的topo_file_path改写为该叶子节点实际使用的topo.json路径。
    rootinfo中的topo_file_path为生成时输出目录的绝对路径, 拷贝/复用缓存后须改写,
    保持与逐台生成一致:
      - server形态: 叶子节点即server目录, topo.json在本目录;
      - POD形态: 叶子节点为board{b}/目录, topo.json为POD级单份, 位于server目录(上级目录)"""
    topo_path = os.path.join(leaf_dir, 'topo.json')
    if not os.path.isfile(topo_path):
        parent_topo_path = os.path.join(os.path.dirname(os.path.abspath(leaf_dir)), 'topo.json')
        if os.path.isfile(parent_topo_path):
            topo_path = parent_topo_path
    for name in os.listdir(leaf_dir):
        if 'rootinfo' in name and name.endswith('.json'):
            rootinfo_path = os.path.join(leaf_dir, name)
            try:
                with open(rootinfo_path, 'r') as f:
                    rootinfo = json.load(f)
            except (OSError, ValueError):
                continue
            if 'topo_file_path' in rootinfo:
                rootinfo['topo_file_path'] = topo_path
                with open(rootinfo_path, 'w') as f:
                    json.dump(rootinfo, f, indent=4, ensure_ascii=False)

def copy_tree_with_dirs(src_dir, output_dir):
    """递归拷贝目录内容(含子目录)。
    注意: 不能只拷贝文件 —— POD形态下hccl_rootinfo.json位于 board{b}/ 子目录中
    (topo.json为POD级单份, 位于server目录), 仅遍历文件会整棵丢失board目录
    (同一server_topo复用缓存时会导致大部分server没有board)"""
    os.makedirs(output_dir, exist_ok=True)
    copied = 0
    for root, dirs, files in os.walk(src_dir):
        rel = os.path.relpath(root, src_dir)
        dst_root = output_dir if rel == '.' else os.path.join(output_dir, rel)
        os.makedirs(dst_root, exist_ok=True)
        for f in files:
            shutil.copy2(os.path.join(root, f), os.path.join(dst_root, f))
            copied += 1
    return copied

def copy_server_topo_from_dir(src_dir, output_dir):
    copied_files = copy_tree_with_dirs(src_dir, output_dir)
    # 逐叶子节点(server形态=server目录本身; POD形态=各board目录)改写topo_file_path
    for leaf_dir in list_leaf_dirs(output_dir):
        rewrite_leaf_topo_file_path(leaf_dir)
    return copied_files

def copy_server_topo_from_bank(bank_dir, output_dir):
    return copy_tree_with_dirs(bank_dir, output_dir)

# ============================================================
# Step A: 解析集群YAML文件，自动检测格式
# ============================================================
log_debug("[信息] Step A: 解析集群配置文件...")

with open(CLUSTER_YAML_PATH, 'r') as f:
    cluster_config = yaml.safe_load(f)

cluster_name = cluster_config.get('name', 'unknown')
super_node_num = cluster_config.get('super_node_num', 0)
server_list_raw = cluster_config.get('server_list', [])
super_node_list_raw = cluster_config.get('super_node_list', [])

is_new_format = bool(server_list_raw and not super_node_list_raw)

log_debug(f"  集群名称: {cluster_name}")
log_debug(f"  超节点数量: {super_node_num}")
log_debug(f"  配置格式: {'新格式(扁平)' if is_new_format else '旧格式(三层)'}")

if super_node_num == 0 and not is_new_format:
    log_error("[错误] 集群配置文件中未定义超节点 (super_node_num=0)")
    sys.exit(1)

# ============================================================
# Step B: 构建超节点→server映射，创建目录结构
# ============================================================
# sp_servers: {sp_id: [{'id': srv_id, 'server_topo': ..., 'soc_version': ...}, ...]}
sp_servers = {}

if is_new_format:
    # 新格式：server_list直接在集群YAML中，通过super_pod_id归属超节点
    server_num = cluster_config.get('server_num', 0)
    log_debug(f"  Server数量: {server_num}")

    for entry in server_list_raw:
        # 超节点归属展开: super_pod_id_range与id/id_range组合为笛卡尔积,
        # 每个超节点各自分配一份完整的server id列表
        sp_ids = expand_super_pod_ids(entry)
        ids = expand_id_range(entry)
        srv_topo = entry.get('server_topo', '')
        soc_version = entry.get('soc_version', '')
        for sp_id in sp_ids:
            for sid in ids:
                if sp_id not in sp_servers:
                    sp_servers[sp_id] = []
                sp_servers[sp_id].append({
                    'id': sid,
                    'server_topo': srv_topo,
                    'soc_version': soc_version
                })

    actual_server_count = sum(len(v) for v in sp_servers.values())
    actual_super_node_count = len(sp_servers)
    log_debug(f"  展开后: {actual_super_node_count} 个超节点, {actual_server_count} 个server")

    if server_num > 0 and actual_server_count != server_num:
        log_error(f"[错误] server_num({server_num})与server_list展开后的实际server数量({actual_server_count})不一致")
        sys.exit(1)

    if super_node_num > 0 and actual_super_node_count != super_node_num:
        log_error(f"[错误] super_node_num({super_node_num})与server_list中实际超节点数量({actual_super_node_count})不一致")
        sys.exit(1)
else:
    # 旧格式：通过super_node_list引用超节点YAML
    expanded_super_nodes = []
    for entry in super_node_list_raw:
        ids = expand_id_range(entry)
        topo = entry.get('superpod_topo', '')
        for sid in ids:
            expanded_super_nodes.append({'id': sid, 'superpod_topo': topo})

    log_info(f"  展开后超节点数: {len(expanded_super_nodes)}")

    if super_node_num > 0 and len(expanded_super_nodes) != super_node_num:
        log_error(f"[错误] super_node_num({super_node_num})与super_node_list展开后的实际超节点数量({len(expanded_super_nodes)})不一致")
        sys.exit(1)

    for sp_entry in expanded_super_nodes:
        sp_id = sp_entry['id']
        sp_topo_name = sp_entry['superpod_topo']

        sp_yaml_path = find_superpod_yaml(sp_topo_name)
        if not sp_yaml_path:
            log_error(f"  [错误] 超节点拓扑配置文件不存在: {sp_topo_name}")
            continue

        with open(sp_yaml_path, 'r') as f:
            sp_config = yaml.safe_load(f)

        sp_name = sp_config.get('name', 'unknown')
        sp_form_type = sp_config.get('form_type', 'server')
        server_num = sp_config.get('server_num', 0)
        sp_server_list_raw = sp_config.get('server_list', [])

        log_debug(f"  [信息] 超节点{sp_id}: {sp_name}, 形态: {sp_form_type}, Server数量: {server_num}")

        expanded_servers = []
        for srv_entry in sp_server_list_raw:
            ids = expand_id_range(srv_entry)
            srv_topo = srv_entry.get('server_topo', '')
            soc_version = srv_entry.get('soc_version', '')
            for sid in ids:
                expanded_servers.append({
                    'id': sid,
                    'server_topo': srv_topo,
                    'soc_version': soc_version
                })

        sp_servers[sp_id] = expanded_servers
        log_debug(f"  [信息] 展开后Server数: {len(expanded_servers)}")

        if server_num > 0 and len(expanded_servers) != server_num:
            log_error(f"[错误] 超节点{sp_id}的server_num({server_num})与server_list展开后的实际server数量({len(expanded_servers)})不一致")
            sys.exit(1)

log_debug("")

# ============================================================
# Step C: 创建目录结构，生成/拷贝server拓扑文件
# 相同server_topo的server只调用一次generate_server_topo.sh生成,
# 其余server直接拷贝首次生成结果: generate_server_topo.sh的输出与
# server序号无关(topo/rootinfo中IP为占位值), server间EID差异由Step D
# 的allocate_eid.sh按superpod/server(/board)路径统一重分配
# POD形态(server_topo中board_num>1)下, generate_server_topo.sh生成POD级单份topo.json
# (server目录, local_id为POD全局id), 并在server目录内生成 board{b}/ 子目录
# (每board一份hccl_rootinfo.json), 拷贝时必须递归
# ============================================================
topo_gen_cache = {}  # server_topo名 -> 首次生成成功的server目录

for sp_id in sorted(sp_servers.keys()):
    sp_dir = os.path.join(OUTPUT_DIR, f'superpod{sp_id}')
    os.makedirs(sp_dir, exist_ok=True)
    log_debug(f"[成功] 创建超节点目录: superpod{sp_id}")

    for srv in sp_servers[sp_id]:
        srv_id = srv['id']
        srv_topo_name = srv['server_topo']
        srv_soc_version = srv['soc_version']

        srv_dir = os.path.join(sp_dir, f'server{srv_id}')

        if srv_topo_name in topo_gen_cache:
            copied = copy_server_topo_from_dir(topo_gen_cache[srv_topo_name], srv_dir)
            log_debug(f"  [成功] server{srv_id}: 复用拓扑缓存, 拷贝 {copied} 个文件 ({srv_topo_name})")
            continue

        topo_type, topo_path = find_server_topo(srv_topo_name)

        if topo_type == 'yaml':
            if generate_server_topo(topo_path, srv_dir):
                leaf_num = len(list_leaf_dirs(srv_dir))
                log_debug(f"  [成功] server{srv_id}: 生成拓扑 ({srv_topo_name})"
                          + (f", {leaf_num}个board" if leaf_num > 1 else ""))
                topo_gen_cache[srv_topo_name] = srv_dir
            else:
                log_error(f"  [错误] server{srv_id}: 生成拓扑失败 ({srv_topo_name})")
        elif topo_type == 'bank':
            copied = copy_server_topo_from_bank(topo_path, srv_dir)
            log_debug(f"  [成功] server{srv_id}: 拷贝 {copied} 个文件 ({srv_topo_name})")
        else:
            log_error(f"  [错误] server{srv_id}: 找不到拓扑配置 ({srv_topo_name})")

    log_debug("")

TOTAL_LEAF_NODES = 0
for sp_id in sorted(sp_servers.keys()):
    for srv in sp_servers[sp_id]:
        srv_dir = os.path.join(OUTPUT_DIR, f'superpod{sp_id}', f'server{srv["id"]}')
        TOTAL_LEAF_NODES += len(list_leaf_dirs(srv_dir))
log_debug(f"  [成功] 共生成/拷贝 {sum(len(v) for v in sp_servers.values())} 个server/POD拓扑目录, "
          f"{TOTAL_LEAF_NODES} 个叶子节点(host节点)")

# ============================================================
# Step D: 调用allocate_eid.sh分配EID/IP地址
# ============================================================
log_debug("[信息] Step D: 调用allocate_eid.sh分配EID/IP地址...")

if os.path.isfile(ALLOCATE_EID_SCRIPT):
    result = subprocess.run(['bash', ALLOCATE_EID_SCRIPT, '-d', OUTPUT_DIR], capture_output=True, text=True)
    if result.returncode != 0:
        log_warn(f"  [警告] EID分配失败: {result.stderr}")
    else:
        # allocate_eid.sh按同一日志级别过滤输出, 此处原样透传
        if result.stdout:
            print(result.stdout, end='')
else:
    log_warn(f"  [警告] allocate_eid.sh脚本不存在: {ALLOCATE_EID_SCRIPT}")

# ============================================================
# Step E: 生成servers_info.json
# ============================================================
log_debug("[信息] Step E: 生成servers_info.json...")

def extract_soc_version(filename):
    match = re.match(r'(ascend\d+)', filename)
    if match:
        return match.group(1)
    return 'unknown'

# IP分配模式判断与位宽计算 (与allocate_eid.sh保持一致, 按设计文档规则:
#   IPV4_address_dynamic_allocation_design.md 3.2/3.3节)
#   默认模式 (S<=255且N<=255): AA = sp_id + 1, BB = srv_id + 1
#   动态模式 (S>255或N>255):   W_bb = ceil(log2(N+1)), W_aa = 16 - W_bb,
#     V = ((sp_id+1)<<W_bb) + (srv_id+1), AA = V>>8, BB = V&0xFF
def compute_ip_layout(s_num, n_num):
    """计算IP分配模式与AA.BB联合16bit位宽划分, 返回 (mode, w_aa, w_bb)"""
    if s_num <= 255 and n_num <= 255:
        return 'default', 8, 8
    w_bb = max(1, n_num.bit_length())
    w_aa = 16 - w_bb
    if w_aa < 1 or s_num > (1 << w_aa) - 1:
        log_error(f"[错误] 集群规模超出AA.BB段总容量: S={s_num}, N={n_num} "
                  f"(W_aa={w_aa}), 请缩减超节点数或增加每超节点server数")
        sys.exit(1)
    return 'dynamic', w_aa, w_bb

def compute_host_aa_bb(sp_idx, srv_idx, mode, w_bb):
    """按分配模式计算server的host IP地址段AA/BB (host IP = AA.BB.0.0)"""
    if mode == 'default':
        return sp_idx + 1, srv_idx + 1
    v = ((sp_idx + 1) << w_bb) + (srv_idx + 1)
    return (v >> 8) & 0xFF, v & 0xFF

def sim_host_ip(sp_idx, srv_idx):
    """共置仿真下"每server一个回环IPv4"的HOST地址: 127.(1+sp%256).(srv/256%256).(srv%256)。

    与allocate_eid.sh的sim_host_ip及C++侧SimServerHostIp (src/topo/topo_cluster_ir.cc)
    逐字节一致——三处同一公式: servers_info.json的addr、rootinfo/ranktable的HOST层addr
    均由此派生, C++侧ParseServersInfoJson→Host.ip_addr与一致性校验
    (ValidateClusterConsistency)按同式核对。同server(POD形态同server各board亦同值)的
    所有rank取同一值, 还原真机"1 server = 1 宿主IP"形态; 详细动机(共置仿真共享宿主IP
    打穿内核临时口池EADDRINUSE)见allocate_eid.sh的sim_host_ip注释。
    """
    return f"127.{1 + (sp_idx % 256)}.{(srv_idx // 256) % 256}.{srv_idx % 256}"

# 集群规模: S = 超节点数(max sp_id + 1), N = 单超节点server数(取各超节点最大值)
S_NUM = (max(sp_servers.keys()) + 1) if sp_servers else 0
N_NUM = (max((srv['id'] for srvs in sp_servers.values() for srv in srvs), default=-1)) + 1
# EID高位(eid[3..4], 103~88位)承载 super pod id[20:5](16bit), 与IPV4 superpod段低5位合计21bit,
# 超节点id值域0~2097151, 已远超IPv4 AA.BB联合16bit对超节点数的上限(S<=2^W_aa-1<=32767)。
# 故不再对超节点数设EID侧硬上限(原511上限源于旧4bit编码, 现已扩展, 与allocate_eid.sh同口径);
# 真实规模上限由compute_ip_layout的AA.BB位宽校验保证(超限时报错"集群规模超出AA.BB段总容量")。
IP_MODE, W_AA, W_BB = compute_ip_layout(S_NUM, N_NUM)
log_debug(f"  [信息] IP分配模式: {IP_MODE} (S={S_NUM}, N={N_NUM}"
          + (f", W_aa={W_AA}, W_bb={W_BB}" if IP_MODE == 'dynamic' else "") + ")")

# port_type解析: 从server/pod拓扑配置yaml读取port_type字段(x2/x4, 不区分大小写,
# 未配置默认x4, 非法值报错; ascend950只有x4端口, port_type配置为x2报错),
# 写入servers_info.json各server条目。servers_info.json为hccl-vm工具专属文件
# (仅C++集群解析器消费), 由解析器入库到Server.port_type, 供light_performance
# 性能仿真选择端口带宽表(ascend960按port_type选x2/x4表); 不写入topo.json/
# rootinfo/ranktable等hccl业务原生格式文件。bank等无yaml来源的拓扑按缺省x4处理
server_topo_attrs_cache = {}

def resolve_server_topo_attrs(topo_name):
    """解析server/pod拓扑配置的hccl-vm工具专属属性(port_type, form_type), 带缓存:
    port_type: x2/x4, 缺省x4(ascend950仅支持x4, 配置x2报错);
    form_type: server/pod, 显式声明优先, 缺省按board_num>1推导
    (判定规则与generate_server_topo.sh一致, 此处不重做交叉校验——server_topo yaml
    生成产物阶段已经generate_server_topo.sh校验拦截); 非法值报错退出"""
    if topo_name in server_topo_attrs_cache:
        return server_topo_attrs_cache[topo_name]
    port_type = 'x4'
    form_type = 'server'
    topo_type, topo_path = find_server_topo(topo_name)
    if topo_type == 'yaml':
        with open(topo_path, 'r') as f:
            srv_config = yaml.safe_load(f) or {}
        raw = srv_config.get('port_type', None)
        if raw is not None:
            norm = str(raw).strip().lower()
            if norm not in ('x2', 'x4'):
                log_error(f"[错误] {topo_name}: port_type字段值非法: {raw} (只支持x2/x4, 不区分大小写)")
                sys.exit(1)
            port_type = norm
        # ascend950只有x4端口(无x2端口带宽表): port_type只能为x4, 配置x2报错
        topo_soc = str(srv_config.get('soc_version', '') or '').strip().lower()
        if port_type == 'x2' and topo_soc.startswith('ascend950'):
            log_error(f"[错误] {topo_name}: ascend950不支持port_type=x2 "
                      f"(ascend950只有x4端口, port_type只能为x4)，请检查配置文件")
            sys.exit(1)
        form_type_raw = srv_config.get('form_type', None)
        if form_type_raw is not None:
            form_type = str(form_type_raw).strip().lower()
            if form_type not in ('server', 'pod'):
                log_error(f"[错误] {topo_name}: form_type字段值非法: {form_type_raw} "
                          f"(只支持server/pod, 不区分大小写)")
                sys.exit(1)
        else:
            board_num_raw = srv_config.get('board_num', 1)
            try:
                board_num = int(board_num_raw)
            except (TypeError, ValueError):
                log_error(f"[错误] {topo_name}: board_num字段值非法: {board_num_raw} (需为正整数)")
                sys.exit(1)
            form_type = 'pod' if board_num > 1 else 'server'
    server_topo_attrs_cache[topo_name] = (port_type, form_type)
    return port_type, form_type

server_ip_list = []
# pod级host IP列表(仅POD形态集群非空): 每POD一条, 供hostfile "ip:64"行匹配(设计文档§4.2)
pod_host_list = []

def resolve_soc_version(srv_dir, leaf_dirs, srv_soc_version):
    """解析叶子节点的soc_version: 优先取集群配置中声明的值;
    未声明时从该叶子节点目录内的rootinfo文件名或topo.json回退提取。
    POD形态下rootinfo位于 board{b}/ 子目录、topo.json为POD级单份位于server目录,
    故rootinfo按叶子节点目录查找、topo.json优先查server目录"""
    if srv_soc_version:
        return srv_soc_version
    soc_version = 'unknown'
    for leaf_dir in leaf_dirs:
        if not os.path.isdir(leaf_dir):
            continue
        for f in os.listdir(leaf_dir):
            if 'rootinfo' in f and f.endswith('.json'):
                soc_version = extract_soc_version(f)
                break
        if soc_version != 'unknown':
            break
    if soc_version == 'unknown':
        topo_candidates = [os.path.join(srv_dir, 'topo.json')]
        topo_candidates += [os.path.join(leaf_dir, 'topo.json') for leaf_dir in leaf_dirs]
        for topo_json_path in topo_candidates:
            if os.path.isfile(topo_json_path):
                try:
                    with open(topo_json_path) as tf:
                        topo_data = json.load(tf)
                    soc_version = topo_data.get('soc_version', 'unknown')
                except Exception:
                    pass
            if soc_version != 'unknown':
                break
    return soc_version

for sp_id in sorted(sp_servers.keys()):
    sp_idx = sp_id
    for srv in sp_servers[sp_id]:
        srv_idx = srv['id']
        srv_dir = os.path.join(OUTPUT_DIR, f'superpod{sp_id}', f'server{srv_idx}')
        # 叶子节点: server形态=[server目录]; POD形态=[board0, board1, ...](按序号升序)
        leaf_dirs = list_leaf_dirs(srv_dir)
        soc_version = resolve_soc_version(srv_dir, leaf_dirs, srv['soc_version'])
        port_type, form_type = resolve_server_topo_attrs(srv['server_topo'])

        # host IP: 共置仿真下"每server一个回环IPv4"(sim_host_ip), 与HOST层链路addr同一来源,
        # 公式 127.(1+sp%256).(srv/256%256).(srv%256) 与allocate_eid.sh的sim_host_ip及C++侧
        # SimServerHostIp (src/topo/topo_cluster_ir.cc) 逐字节一致; server/POD形态同server
        # 各board取同一值(还原真机"1 server = 1 宿主IP"形态)。不再使用设备编号空间的
        # AA.BB.{board_id}.0——该空间仅供device EID使用(见allocate_eid.sh的host段说明)。
        host_ip = sim_host_ip(sp_idx, srv_idx)

        # pod级host IP(设计文档§4.2, rank_mapping_extension_design.md): POD形态每POD一条,
        # 供mock-comm hostfile校验真机习惯的"每POD一行 ip:64"写法。CC=255为pod级保留段
        # (board级host占用回环IP空间, device占用AA.BB.{board}.{dd>=1}, 与255保留段互不冲突)。
        # 仅进工具专属servers_info.json, 不进rootinfo/topo.json等hccl业务原生格式文件。
        aa, bb = compute_host_aa_bb(sp_idx, srv_idx, IP_MODE, W_BB)
        if form_type == 'pod':
            if len(leaf_dirs) > 254:
                log_error(f"[错误] superpod{sp_idx}/server{srv_idx} board数 {len(leaf_dirs)} 超过254, "
                          f"与pod级host IP保留段(CC=255)冲突, 请调整拓扑")
                sys.exit(1)
            pod_host_ip = f"{aa}.{bb}.255.0"
            pod_host_list.append({
                "super_pod_id": sp_idx,
                "server_id": srv_idx,
                "addr": build_eid_string(pod_host_ip, sp_idx, 0, 0),
                "form_type": "pod"
            })

        for leaf_idx, leaf_dir in enumerate(leaf_dirs):
            # board_id: POD形态为board序号(从目录名解析); server形态恒为0
            board_id = 0
            leaf_name = os.path.basename(leaf_dir)
            m = re.match(r'^board(\d+)$', leaf_name)
            if m:
                board_id = int(m.group(1))
            # host EID按EID地址分配规则: die id=0, 端口号=0 (host非端口, 高位字段填0)
            host_eid = build_eid_string(host_ip, sp_idx, 0, 0)

            entry = {
                # 显式三元id: C++集群解析器按id匹配(而非按条目位置序), 避免目录字典序
                # 遍历(server10 < server2)导致的 id/host IP 错位
                "super_pod_id": sp_idx,
                "server_id": srv_idx,
                "board_id": board_id,
                "soc_version": soc_version,
                "addr": host_eid,
                "port_type": port_type,
                # 拓扑形态(server/pod): C++解析器入库到Server.form_type, 消费方按形态
                # 分派server目录布局(如rootinfo.json: server形态在server根目录,
                # POD形态在board{b}/子目录)
                "form_type": form_type
            }
            server_ip_list.append(entry)

servers_info = {
    "version": "2.0",
    # server_count语义: 叶子节点(host节点)总数。server形态=server数; POD形态=POD数×board数
    "server_count": len(server_ip_list),
    "server_ip_list": server_ip_list
}
# pod_host_list: 仅POD形态集群输出(server形态集群不含该键, 保持既有产物零差异);
# 消费方: C++集群解析器(topo_cluster_parser)入Host表level=1行, mock-comm hostfile校验用
if pod_host_list:
    servers_info["pod_host_list"] = pod_host_list

output_path = os.path.join(OUTPUT_DIR, 'servers_info.json')
with open(output_path, 'w') as f:
    json.dump(servers_info, f, indent=4, ensure_ascii=False)

log_debug(f"  [成功] 生成servers_info.json: {output_path}")
log_debug(f"         叶子节点(host节点)数量: {len(server_ip_list)}")
for i, entry in enumerate(server_ip_list):
    log_debug(f"         [{i}] sp{entry['super_pod_id']}/srv{entry['server_id']}"
              f"/board{entry['board_id']} {entry['soc_version']}: {entry['addr']}")

PYTHON_SCRIPT

TOTAL_SUPERPODS=$(find "$OUTPUT_DIR" -maxdepth 1 -type d -name "superpod*" | wc -l | tr -d ' ')
TOTAL_SERVERS=$(find "$OUTPUT_DIR" -mindepth 2 -maxdepth 2 -type d -name "server*" | wc -l | tr -d ' ')
TOTAL_BOARDS=$(find "$OUTPUT_DIR" -mindepth 3 -maxdepth 3 -type d -name "board*" | wc -l | tr -d ' ')
TOTAL_FILES=$(find "$OUTPUT_DIR" -type f | wc -l | tr -d ' ')

debug_msg ""
debug_msg "=========================================="
debug_msg "  生成完成"
debug_msg "=========================================="
debug_msg "输出目录: ${OUTPUT_DIR}"
debug_msg ""

debug_msg "超节点目录数: ${TOTAL_SUPERPODS}"
debug_msg "Server/POD目录数: ${TOTAL_SERVERS}"
if [[ "${TOTAL_BOARDS}" -gt 0 ]]; then
    debug_msg "Board目录数: ${TOTAL_BOARDS} (POD形态: 每board一个叶子节点/host节点)"
    debug_msg "叶子节点总数: ${TOTAL_BOARDS}"
else
    debug_msg "叶子节点总数: ${TOTAL_SERVERS} (server形态: 每server一个叶子节点)"
fi
debug_msg "文件总数: ${TOTAL_FILES}"

if [[ -f "${OUTPUT_DIR}/servers_info.json" ]]; then
    debug_msg "servers_info.json: 已生成"
fi

debug_msg ""
debug_msg "目录结构:"

if [[ "$SCRIPT_LOG_LEVEL" -le 1 ]]; then
    if command -v tree &>/dev/null; then
        tree -L 3 "$OUTPUT_DIR" 2>/dev/null || find "$OUTPUT_DIR" -type f | head -30
    else
        find "$OUTPUT_DIR" -type f | head -30
    fi
fi

if [[ "$SCRIPT_LOG_LEVEL" -le 2 ]]; then
    debug_msg ""
fi
success_msg "集群拓扑目录生成完成！"
