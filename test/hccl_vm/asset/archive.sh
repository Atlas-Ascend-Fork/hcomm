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

MAX_ARCHIVE_COUNT=10

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

error_exit() {
    echo -e "${RED}[ERROR] $1${NC}" >&2
    exit 1
}

success_msg() {
    echo -e "${GREEN}[SUCCESS] $1${NC}"
}

info_msg() {
    echo -e "${BLUE}[INFO] $1${NC}"
}

warn_msg() {
    echo -e "${YELLOW}[WARN] $1${NC}"
}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
case "$(basename "${SCRIPT_DIR}")" in
    bin|script)
        INSTALL_DIR="$(dirname "${SCRIPT_DIR}")"
        ;;
    *)
        INSTALL_DIR="${SCRIPT_DIR}"
        ;;
esac

ARCHIVE_DIR="${INSTALL_DIR}/archive"
LOGS_DIR="${INSTALL_DIR}/logs"
DATA_DIR="${INSTALL_DIR}/data"

mkdir -p "${ARCHIVE_DIR}"

TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
ARCHIVE_SUBDIR="${ARCHIVE_DIR}/${TIMESTAMP}"
mkdir -p "${ARCHIVE_SUBDIR}/logs"
mkdir -p "${ARCHIVE_SUBDIR}/data"

info_msg "Archive directory created: ${ARCHIVE_SUBDIR}"

ARCHIVE_DIRS=($(ls -1dt "${ARCHIVE_DIR}"/*/  2>/dev/null))
ARCHIVE_COUNT=${#ARCHIVE_DIRS[@]}

if [[ ${ARCHIVE_COUNT} -gt ${MAX_ARCHIVE_COUNT} ]]; then
    DELETE_COUNT=$((ARCHIVE_COUNT - MAX_ARCHIVE_COUNT))
    info_msg "Archive count (${ARCHIVE_COUNT}) exceeds limit (${MAX_ARCHIVE_COUNT}), removing ${DELETE_COUNT} oldest"
    for ((i=0; i<DELETE_COUNT; i++)); do
        OLDEST="${ARCHIVE_DIRS[$((ARCHIVE_COUNT - 1 - i))]%/}"
        # 大规模场景下单份归档可达数百 GB, 同步 rm 会阻塞退出: 先移出 archive 命名空间,
        # 再交给后台进程删除, 保证退出路径不被回收动作拖慢.
        TRASH="${ARCHIVE_DIR}/.trash_${TIMESTAMP}_${i}"
        if mv "${OLDEST}" "${TRASH}" 2>/dev/null; then
            warn_msg "Removing old archive: ${OLDEST}"
            nohup rm -rf "${TRASH}" >/dev/null 2>&1 &
        else
            warn_msg "Removing old archive: ${OLDEST}"
            rm -rf "${OLDEST}"
        fi
    done
fi

# logs 与 archive 同处安装目录(同一文件系统), 大体积的 proxy/checker 等条目用 mv 完成归档,
# 避免 721P 等大规模场景全量 cp 在退出路径阻塞数分钟.
if [[ -d "${LOGS_DIR}" ]]; then
    shopt -s dotglob nullglob
    MOVE_ITEMS=()
    for item in "${LOGS_DIR}"/*; do
        base="${item##*/}"
        # 只有未轮转的 hccl_vm_<pid>.log 可能在脚本返回后再次 rename, 必须保留源文件;
        # 复制归档保证可独立分发, reflink 支持时零数据复制, 不支持时自动回退普通 cp.
        if [[ "${base}" =~ ^hccl_vm_[0-9]+\.log$ ]]; then
            cp -a --reflink=auto -- "${item}" "${ARCHIVE_SUBDIR}/logs/"
        else
            # 已轮转主日志和其他条目均可直接移动; 分批 mv 避免大量日志时逐条 fork.
            MOVE_ITEMS+=("${item}")
            if [[ ${#MOVE_ITEMS[@]} -eq 256 ]]; then
                mv -- "${MOVE_ITEMS[@]}" "${ARCHIVE_SUBDIR}/logs/"
                MOVE_ITEMS=()
            fi
        fi
    done
    if [[ ${#MOVE_ITEMS[@]} -gt 0 ]]; then
        mv -- "${MOVE_ITEMS[@]}" "${ARCHIVE_SUBDIR}/logs/"
    fi
    shopt -u dotglob nullglob
    info_msg "Archived logs to ${ARCHIVE_SUBDIR}/logs/ (kept active hccl_vm_<pid>.log in source)"
else
    warn_msg "Logs directory not found: ${LOGS_DIR}"
fi

# data 体积很小, 且框架退出后会从 ${DATA_DIR} 拷贝留档, 因此保持复制而非移动.
if [[ -d "${DATA_DIR}" ]]; then
    cp -aL "${DATA_DIR}/." "${ARCHIVE_SUBDIR}/data/"
  	info_msg "Copied data to ${ARCHIVE_SUBDIR}/data/"
else
    warn_msg "Data directory not found: ${DATA_DIR}"
fi

success_msg "Archive completed: ${ARCHIVE_SUBDIR}"
