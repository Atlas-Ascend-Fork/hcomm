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

set -euo pipefail

keep_logs=0
while [[ $# -gt 1 ]]; do
    case $1 in
        --transport=ub) ;;
        --keep-logs) keep_logs=1 ;;
        *) echo "Unsupported option: $1 (only UB_CTP D2D is supported)" >&2; exit 2 ;;
    esac
    shift
done
if [[ $# -ne 1 || ! -x $1 || ${HCCL_VM_LEVEL:-} != 2 || ${LD_PRELOAD:-} == *libhccl_proxy_level1.so* ]]; then
    echo "Usage (under hccl-vm run-hixl --level 2): $0 [--transport=ub] [--keep-logs] /path/to/hixl_comm_bench" >&2
    exit 2
fi
benchmark=$(realpath "$1")
build_root=$(cd "$(dirname "$benchmark")/../.." && pwd)
export LD_LIBRARY_PATH="$build_root/src/hixl:${LD_LIBRARY_PATH:-}"
install=${HCCL_VM_INSTALL_ROOT:?Run this script through hccl-vm run-hixl}
for file in bin/device lib/aarch64/libhccl_device_proxy.so lib/aarch64/libccl_kernel.so \
    lib/aarch64/libccl_kernel_plf.so lib/aarch64/libcann_hixl_kernel.so \
    lib/$(uname -m)/libhixl_ra_loader.so; do
    if [[ ! -f $install/$file ]]; then echo "Missing $install/$file" >&2; exit 2; fi
done
if [[ $(uname -m) != aarch64 && ! -x ${HCCL_VM_QEMU_PATH:-$(command -v qemu-aarch64-static || true)} ]]; then
    echo "Set HCCL_VM_QEMU_PATH to qemu-aarch64-static" >&2; exit 2
fi
for file in lib64/libhcomm.so opp/built-in/op_impl/aicpu/config/libcann_hixl_kernel.json \
    opp/built-in/op_impl/aicpu/config/ccl_kernel.json; do
    if [[ ! -f ${ASCEND_HOME_PATH:?Source CANN set_env.sh}/$file ]]; then
        echo "Missing CANN dependency: $file" >&2; exit 2
    fi
done
export HCCL_VM_HIXL_RA_PROXY="$install/lib/$(uname -m)/libhccl_proxy_level2.so"
export LD_PRELOAD="$install/lib/$(uname -m)/libhixl_ra_loader.so:${LD_PRELOAD:-}"
export HCCL_VM_HIXL_TRANSPORT=ub HCCL_OP_EXPANSION_MODE=AI_CPU
work_dir=$(mktemp -d /tmp/hccl_vm_hixl_ctp.XXXXXX)
target_pid=""
cleanup()
{
    if [[ -n $target_pid ]]; then
        kill "$target_pid" 2>/dev/null || true
        wait "$target_pid" 2>/dev/null || true
    fi
    if ((keep_logs)); then echo "HiXL smoke logs retained at: $work_dir"; else rm -rf -- "$work_dir"; fi
}
trap cleanup EXIT
printf 'proxy:\n  console_level: 2\n  file_level: 2\n  file_path: logs/proxy\n' >"$work_dir/log_config.yaml"
export HCCL_VM_LOG_CONFIG_PATH="$work_dir/log_config.yaml"
if [[ -n ${HCCL_VM_VALIDATE_EXPECTATION_PATH:-} ]]; then
    printf '{"version":2,"level":2,"protocol":"ub_ctp","bytes":1048576}\n' >"$HCCL_VM_VALIDATE_EXPECTATION_PATH"
fi
resource='{"comm_resource_config.max_active_channels":1}'
local_resource()
{
    printf '{"version":"1.3","net_instance_id":"hccl_vm","endpoint_list":[{"protocol":"ub_ctp","comm_id":"%s","placement":"device"}]}' "$1"
}
for operation in write read; do
    target_log="$work_dir/target_$operation.log"
    initiator_log="$work_dir/initiator_$operation.log"
    output_dir="$work_dir/output_$operation"
    HCCL_VM_HIXL_OPERATION="$operation" OMPI_COMM_WORLD_RANK=1 \
        ASCEND_GLOBAL_LOG_LEVEL=1 ASCEND_SLOG_PRINT_TO_STDOUT=1 "$benchmark" \
        --role=target --data_verify=true --device_id=1 --local_engine=127.0.0.1:16001 \
        --transport=ub --memory=device --buffer_size=1M --transfer_size=1M --peer_count=1 --peer_wait_s=30 \
        -H="LocalCommRes=$(local_resource 0000000000400000000000000101000a)" \
        -H="GlobalResourceConfig=$resource" >"$target_log" 2>&1 &
    target_pid=$!
    sleep 1
    if ! HCCL_VM_HIXL_OPERATION="$operation" OMPI_COMM_WORLD_RANK=0 \
        ASCEND_GLOBAL_LOG_LEVEL=1 ASCEND_SLOG_PRINT_TO_STDOUT=1 "$benchmark" \
        --role=initiator --data_verify=true --device_id=0 --local_engine=127.0.0.1:16000 \
        --remote_engine=127.0.0.1:16001 --transport=ub --memory=device --remote_memory=device \
        --op="$operation" --buffer_size=1M --transfer_size=1M --block_sizes=64K --loops=1 --output_dir="$output_dir" \
        -H="LocalCommRes=$(local_resource 00000000004000000000000001010001)" \
        -H="GlobalResourceConfig=$resource" 2>&1 | tee "$initiator_log"; then
        cat "$target_log" >&2; exit 1
    fi
    if ! wait "$target_pid"; then target_pid=""; cat "$target_log" >&2; exit 1; fi
    target_pid=""
    for log in "$target_log" "$initiator_log"; do
        for symbol in HcommEndpointCreate HcommMemReg HcommChannelCreate HcommThreadAlloc; do
            grep -q "HiXL real Host HCOMM: symbol=$symbol library=.*libhcomm[.]so" "$log"
        done
    done
    grep -q 'EndpointMatcher selected link.*protocol:ub_ctp' "$initiator_log"
    if [[ $operation == read ]]; then grep -Rqs '"consistency":"pass"' "$output_dir"; fi
done
echo "HiXL HCCL-VM smoke passed (UB_CTP D2D write/read)."
