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

set -e

readonly SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

function usage() {
  echo "Usage:"
  echo "  sh build.sh [-h | --help]"
  echo "              [--pkg]"
  echo "              [--package-path <PATH>] [--hcomm-path <PATH>]"
  echo "              [--version <VERSION>]"
  echo ""
  echo "Options:"
  echo "    -h, --help     Print usage"
  echo "    --pkg          Package the installation after build and AICPU deployment"
  echo "    --full         Build host and device, then deploy AICPU kernel packages from CANN"
  echo "    --aicpu        Build device side only"
  echo "    --aiv          Also build the aiv kernel"
  echo "    --package-path <PATH>"
  echo "                   Set ascend package install path, default /usr/local/Ascend/cann"
  echo "    --hcomm-path <PATH>"
  echo "                   Set hcomm code path, default /home/teamserver/xx/hcomm"
  echo "    --hccl-path <PATH>"
  echo "                   Set hccl code path, default from HCCL_CODE_HOME"
  echo "    --level1       Build northbound subset (proxy level0/1/2 + support libs"
  echo "                   + hccl-vm + aiv_kernel) AND the device side (aarch64),"
  echo "                   consistent with --full; hcomm repo is optional: when"
  echo "                   present (--hcomm-path/HCOMM_CODE_HOME) the hcomm-dependent"
  echo "                   plugins (checker/runner) are also built. Mutually"
  echo "                   exclusive with --full/--aicpu"
  echo "                   Deploys AICPU kernel packages from CANN after building"
  echo "    --version <VERSION>"
  echo "                   Set build version to <VERSION>"
  echo "    --cmake-arg <ARG>"
  echo "                   Pass a single CMake argument through to the configure"
  echo "                   step (repeatable, e.g. --cmake-arg -DBUILD_TESTS=ON)"
  echo ""
echo "Environment:"
echo "    (存储后端模块随 src/storage_backends/ 目录编入，无环境变量开关；"
echo "     后端模块自身的构建选项经 --cmake-arg 透传)"
  echo ""
}

BUILD_MODE="HCCLVM"
aiv_build_enable="OFF"
level1_only_enable="OFF"
package_enable=false
cmake_extra_args=()

function need_value() {
  if [[ $# -lt 2 || -z "$2" ]]; then
    echo "Error: option $1 requires a non-empty value."
    usage
    exit 1
  fi
}

function need_value_no_dash() {
  need_value "$@"
  if [[ "$2" == -* ]]; then
    echo "Error: option $1 requires a value, got option-like token '$2'."
    usage
    exit 1
  fi
}

while [[ $# -gt 0 ]]; do
    case "$1" in
      -h | --help)
        usage
        exit 0
        ;;
    --pkg)
        package_enable=true
        shift 1
        ;;
    --aicpu)
        if [[ "${BUILD_MODE}" == "LEVEL1" ]]; then
            echo "Error: --aicpu is mutually exclusive with --level1."
            exit 1
        fi
        BUILD_MODE="DEVICE"
        shift 1
        ;;
    --aiv)
        aiv_build_enable="ON"
        shift 1
        ;;
    --cmake-arg)
        need_value "$1" "$2"
        case "$2" in
          -h|--help|--pkg|--aicpu|--aiv|--full|--level1|--cmake-arg|--package-path|--hcomm-path|--hccl-path|--version)
            echo "Error: option --cmake-arg expects a CMake argument, got build.sh option '$2'."
            usage
            exit 1
            ;;
        esac
        cmake_extra_args+=("$2")
        shift 2
        ;;
    --full)
        if [[ "${BUILD_MODE}" == "LEVEL1" ]]; then
            echo "Error: --full is mutually exclusive with --level1."
            exit 1
        fi
        BUILD_MODE="FULL"
        aiv_build_enable="ON"
        shift 1
        ;;
    --level1)
        if [[ "${BUILD_MODE}" != "HCCLVM" ]]; then
            echo "Error: --level1 is mutually exclusive with --full/--aicpu."
            exit 1
        fi
        BUILD_MODE="LEVEL1"
        # aiv_kernel 仅依赖 HCCL 仓(不依赖 hcomm), level1 模式保留构建
        aiv_build_enable="ON"
        level1_only_enable="ON"
        shift 1
        ;;
    --package-path)
        need_value_no_dash "$1" "$2"
        ascend_package_path="$2"
        shift 2
        ;;
    --hcomm-path)
        need_value_no_dash "$1" "$2"
        hcomm_code_path="$2"
        shift 2
        ;;
    --hccl-path)
        need_value_no_dash "$1" "$2"
        hccl_code_path="$2"
        shift 2
        ;;
    --version)
        need_value_no_dash "$1" "$2"
        VERSION_INFO="$2"
        shift 2
        ;;
    *)
        echo "Error: Undefined option: $1"
        usage
        exit 1
        ;;
    esac
done

# 检查 HCOMM_CODE_HOME 是否配置(level1 裁剪模式不强制依赖 hcomm 源码仓;
# 显式指定 --hcomm-path 时仍导出, 用于按需构建 checker/runner 插件)
if [[ "${BUILD_MODE}" != "LEVEL1" ]]; then
    if [ -n "${hcomm_code_path}" ];then
        HCOMM_CODE_PATH=${hcomm_code_path}
        export HCOMM_CODE_HOME=${HCOMM_CODE_PATH}  # hcomm仓代码根路径
    elif [[ -n "${HCOMM_CODE_HOME}" ]]; then
        HCOMM_CODE_PATH=${HCOMM_CODE_HOME}
    else
        echo "Error: Please set the hcomm code path through parameter --hcomm-path or HCOMM_CODE_HOME environment variable."
        echo "Set by environment variable: export HCOMM_CODE_HOME=/path/to/hcomm"
        echo "Set by parameter: bash build.sh --hcomm-path /path/to/hcomm"
        exit 1
    fi

    # 检查 HCOMM_CODE_HOME 路径是否存在
    if [[ ! -d "${HCOMM_CODE_PATH}" ]]; then
        echo "Error: HCOMM_CODE_PATH directory does not exist: ${HCOMM_CODE_PATH}"
        exit 1
    fi
elif [[ -n "${hcomm_code_path}" ]]; then
    export HCOMM_CODE_HOME=${hcomm_code_path}
fi

# 当 BUILD_MODE 为 FULL/DEVICE 或 指定构建aiv时检查 HCCL_CODE_HOME 是否配置
if [[ "$BUILD_MODE" == "FULL" || "$BUILD_MODE" == "DEVICE" || "$aiv_build_enable" == "ON" ]]; then
    if [ -n "${hccl_code_path}" ]; then
        HCCL_CODE_PATH=${hccl_code_path}
        export HCCL_CODE_HOME=${HCCL_CODE_PATH}  # 设置 hccl 仓代码根路径
    elif [[ -n "${HCCL_CODE_HOME}" ]]; then
        HCCL_CODE_PATH=${HCCL_CODE_HOME}
    else
        echo "Error: BUILD_MODE is $BUILD_MODE. Please set the hccl code path through parameter --hccl-path or HCCL_CODE_HOME environment variable."
        echo "Set by environment variable: export HCCL_CODE_HOME=/path/to/hccl"
        echo "Set by parameter: bash build.sh --hccl-path /path/to/hccl"
        exit 1
    fi

    # 检查 HCCL_CODE_PATH 路径是否存在
    if [[ ! -d "${HCCL_CODE_PATH}" ]]; then
        echo "Error: HCCL_CODE_PATH directory does not exist: ${HCCL_CODE_PATH}"
        exit 1
    fi
    
    echo "HCCL_CODE_PATH is set to: ${HCCL_CODE_PATH}"
fi

# Resolve CANN toolkit path via priority chain
_non_empty_candidates=("${ascend_package_path}" "${ASCEND_HOME_PATH}")
[ -n "${ASCEND_OPP_PATH}" ] && _non_empty_candidates+=("$(dirname "${ASCEND_OPP_PATH}")")
_dir_candidates=("${DEFAULT_TOOLKIT_INSTALL_DIR}" "${DEFAULT_INSTALL_DIR}")

_resolved=false
for _p in "${_non_empty_candidates[@]}"; do
    [ -n "${_p}" ] && { ASCEND_CANN_PACKAGE_PATH="${_p}"; _resolved=true; break; }
done
if ! ${_resolved}; then
    for _p in "${_dir_candidates[@]}"; do
        [ -d "${_p}" ] && { ASCEND_CANN_PACKAGE_PATH="${_p}"; _resolved=true; break; }
    done
fi

if ${_resolved} && [ "${ASCEND_CANN_PACKAGE_PATH}" = "${ascend_package_path}" ]; then
    source "${ASCEND_CANN_PACKAGE_PATH}/set_env.sh"
fi
${_resolved} || { echo "Error: Unable to locate toolkit installation path. Use --package-path to specify it."; exit 1; }

# 检查 source 是否成功（可选）
if [[ $? -ne 0 ]]; then
    echo "Error: Failed to source set_env.sh of cann"
    exit 1
fi

# CMake 选项均取目录默认（存储后端模块随目录编入）；模块专属配置（如后端模块
# 的链接形态选项）经 --cmake-arg 逐项透传，本脚本不感知具体后端名。

# ccache 存在则前置 PATH(Debian 系 wrapper 位于 /usr/lib/ccache), 对 host、
# device 交叉编译及 ExternalProject 子工程全部透明生效
if command -v ccache >/dev/null 2>&1 && [ -d /usr/lib/ccache ]; then
    export PATH="/usr/lib/ccache:${PATH}"
fi

# 按 MemAvailable/1GB 估算并行度(实测最大编译单元峰值~0.9GB), 夹在 [1, nproc];
# 可用环境变量 HVM_MAKE_JOBS 直接指定, 如 HVM_MAKE_JOBS=20 bash build.sh --full
function calc_make_jobs() {
    if [[ -n "${HVM_MAKE_JOBS:-}" ]]; then
        echo "${HVM_MAKE_JOBS}"
        return
    fi
    local jobs
    jobs=$(nproc)
    local mem_kb
    mem_kb=$(awk '/MemAvailable/ {print $2}' /proc/meminfo)
    local mem_jobs=$(( mem_kb / 1024 / 1024 ))
    if (( mem_jobs < jobs )); then
        jobs=$mem_jobs
    fi
    if (( jobs < 1 )); then
        jobs=1
    fi
    echo "$jobs"
}

# 编译期环境检查(阻断式): 拓扑探测放行后, 真实 hcomm 会优先直读 /etc/hccl_rootinfo.json,
# 旧部署遗留的极简格式(仅 version+topo_file_path)缺 rank_count/rank_list, level2 南向
# 建域时必然校验失败。仿真 rootinfo 已由 TopoAddrInfo 桩供给, 该文件无需存在。
# 检测到即红色 [ERROR] 并中断编译, 须删除后重编; 干净环境无此文件则不受影响。
function check_etc_rootinfo_file() {
    local rootinfo_file="/etc/hccl_rootinfo.json"
    [ -f "${rootinfo_file}" ] || return 0
    local red=$'\033[1;31m'
    local reset=$'\033[0m'
    {
        echo "${red}######################################################################${reset}"
        echo "${red}# [ERROR] 检测到遗留文件 ${rootinfo_file}${reset}"
        echo "${red}# level2 南向拓扑探测会直读该文件, 旧极简格式缺 rank_count/rank_list,${reset}"
        echo "${red}# 将导致建域校验失败。仿真 rootinfo 已由 TopoAddrInfo 桩供给, 无需该文件。${reset}"
        echo "${red}# 请删除后重新编译: sudo rm -f ${rootinfo_file}${reset}"
        echo "${red}######################################################################${reset}"
    } >&2
    exit 1
}

configure_host() {
    mkdir -p build
    (cd build && cmake -DBUILD_DEVICE_ARM=OFF -DBUILD_AIV=$aiv_build_enable -DBUILD_LEVEL1_ONLY=$level1_only_enable ${cmake_extra_args[@]+"${cmake_extra_args[@]}"} ..)
}

configure_device() {
    # 独立顶层配置目录(与 hcc 子构建同居 build_device/): 若与 host 共用 build/,
    # --full 会先后以 ON/OFF 翻转 BUILD_DEVICE_ARM, 每次翻转都触发全量重新配置与 host 对象重编
    mkdir -p build_device
    # 与 host 一致透传 level1 开关: 否则 level1 模式下 device 配置
    # (BUILD_DEVICE_ARM=ON) 仍会触发顶层对 HCOMM_CODE_HOME 的强制检查
    (cd build_device && cmake -DBUILD_DEVICE_ARM=ON -DBUILD_LEVEL1_ONLY=$level1_only_enable ${cmake_extra_args[@]+"${cmake_extra_args[@]}"} ..)
}

build_host() {
    echo "Running cmake and make..."
    configure_host
    (cd build && make -j"$(calc_make_jobs)" && make install)
    echo "Host build completed successfully!"
}

build_device() {
    configure_device
    (cd build_device && make -j"$(calc_make_jobs)")
}

check_etc_rootinfo_file

if [[ "${BUILD_MODE}" == "HCCLVM" ]]; then
    build_host
elif [[ "${BUILD_MODE}" == "DEVICE" ]]; then
    build_device
elif [[ "${BUILD_MODE}" == "FULL" || "${BUILD_MODE}" == "LEVEL1" ]]; then
    # level1 与 full 一致: device 侧(bin/device 及设备侧打桩库) + host 北向组件;
    # 缺 device 会在 aclrtSetDevice 拉起 AICPU 子进程时失败
    jobs_total=$(calc_make_jobs)
    if (( jobs_total >= 2 )) && [[ "${HVM_PARALLEL_BUILD:-1}" != "0" ]]; then
        # configure 串行(第三方缓存下载/解包只在 configure 期, 并发互踩); make 产物目录互不相交, 各取一半并发
        configure_host
        # 冷缓存: 先串行构建宿主 yaml-cpp 落盘共享 tarball, device 配置即复用本地包
        if (cd build && make help 2>/dev/null | grep -q 'third_party_yaml_cpp$'); then
            (cd build && make third_party_yaml_cpp)
        fi
        configure_device
        half_jobs=$(( jobs_total / 2 ))
        echo "Building device and host in parallel (${half_jobs}+${half_jobs} jobs), 输出前缀 [device]/[host]..."
        # 两路输出实时转发终端(带前缀)并留档日志; pipefail 保留 make 退出码
        (
            set -o pipefail
            cd build_device && make -j"$half_jobs" 2>&1 | sed -u 's/^/[device] /' | tee parallel_build.log
        ) &
        pid_device=$!
        (
            set -o pipefail
            cd build && { make -j"$half_jobs" && make install; } 2>&1 | sed -u 's/^/[host] /' | tee parallel_build.log
        ) &
        pid_host=$!
        set +e
        wait "$pid_device"; rc_device=$?
        wait "$pid_host"; rc_host=$?
        set -e
        if (( rc_device != 0 )); then
            echo "Device build failed! Log: build_device/parallel_build.log"
            cat build_device/parallel_build.log
            exit 1
        fi
        if (( rc_host != 0 )); then
            echo "Host build failed! Log: build/parallel_build.log"
            cat build/parallel_build.log
            exit 1
        fi
        echo "Parallel device+host build completed successfully!"
    else
        build_device
        build_host
    fi
    # 默认模式仅从已安装的 CANN 解包部署，不重新构建 HCCL/HCOMM。
    # 显式绑定本次构建目录和 CANN 路径，避免继承其他安装的环境变量。
    echo "Deploying AICPU kernel packages from CANN..."
    ASCEND_HOME_PATH="${ASCEND_CANN_PACKAGE_PATH}" HCCL_VM_PATH="${SCRIPT_DIR}" \
        bash "${SCRIPT_DIR}/build_pkg.sh" --tool_path "${SCRIPT_DIR}"
    echo "AICPU kernel deployment completed successfully!"
fi

# 完整构建必须在部署后打包，确保归档中包含 AICPU 算子库。
if [[ $package_enable == true && "${BUILD_MODE}" != "DEVICE" ]]; then
    tar -czvf hccl_vm_install.tar.gz hccl_vm_install
    echo "Package completed successfully!"
fi
