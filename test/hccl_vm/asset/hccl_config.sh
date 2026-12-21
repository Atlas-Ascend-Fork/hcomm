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

# hccl_config.sh - HCCL 环境变量配置

remove_files_by_prefix() {
  if [ "$#" -ne 1 ]; then
    echo "Usage: remove_files_by_prefix <prefix>" >&2
    return 2
  fi

  local prefix="$1"
  if [ -z "$prefix" ]; then
    return 0
  fi

  shopt -s nullglob
  local any_deleted=0
  for f in "${prefix}"*; do
    if [ -f "$f" ]; then
      rm -f -- "$f" && any_deleted=1
    fi
  done
  shopt -u nullglob

  # 无论是否删除了文件，均返回 0，确保脚本继续执行
  return 0
}

# 清理执行目录的冗余文件
remove_files_by_prefix "sqe_info_rank_"
remove_files_by_prefix "mc_instr_info_rank_"
rm -f "all_rank_input_output.txt"

# 设置CANN环境变量
source /home/teamserver/workspace/Ascend/cann/set_env.sh

# 设置 HCCL_VM 安装路径，基于脚本自身位置推断（兼容 bin/ 与 script/ 子目录）
_INSTALL_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
case "$(basename "${_INSTALL_SCRIPT_DIR}")" in
    bin|script)
        export HCCL_VM_INSTALL_DIR="$(dirname "${_INSTALL_SCRIPT_DIR}")"
        ;;
    *)
        export HCCL_VM_INSTALL_DIR="${_INSTALL_SCRIPT_DIR}"
        ;;
esac
unset _INSTALL_SCRIPT_DIR

# 设置 ranktable.json文件路径 (与 mock-comm 生成路径保持一致)
export RANK_TABLE_FILE=${HCCL_VM_INSTALL_DIR}/data/ranktable.json

# 设置日志级别
export ASCEND_GLOBAL_LOG_LEVEL=1

# 设置日志打屏输出
export ASCEND_SLOG_PRINT_TO_STDOUT=1

# 设置 HCCL 运行模式（CCU、AI_CPU、AIV等展开模式）
export HCCL_OP_EXPANSION_MODE="CCU_SCHED"
# 或设置 HCCL 运行参数(AI_CPU展开模式) AI_CPU模式环境变量与其他模式不可同时设置
# export HCCL_OP_EXPANSION_MODE="AI_CPU"
# 或设置 HCCL 运行参数(AIV展开模式) AIV模式环境变量与其他模式不可同时设置
# export HCCL_OP_EXPANSION_MODE="AIV"

# =====================================================================================================
# 可选环境变量配置说明（业务用例选卡/组网相关，按需取消注释启用；默认全注释，不影响现有流程）
# 注: 下列 1~4 项 HCCL_VM 当前均不消费、暂不适配（仅背景说明，真机侧语义）；
#     本期兼容方案专注 hostfile / hltRankInfo / 通信域yaml 三份配置输入，
#     待其稳定后再评估环境变量适配（第 5 项 HLT_RANK_INFO 属 hltRankInfo 发现机制，规划中）。
# 详细说明见 docs/rank_mapping_extension_design.md §7 与附录B
# =====================================================================================================

# 1. HCCL_TEST_USE_DEVS —— 测试工具层选卡约定（hccl_test/hlt 用例消费，非 HCCL 库官方变量）
#    格式: 逗号分隔设备号列表，如 0,1,2,3,4,5,6,7（设备号为进程可见编号）
#    作用: 指定本次测试可用的设备号列表；各 MPI 进程按 dev_ids[proc_rank % 列表长度] 选卡；
#          未设置时 hccl_test 回退为 dev_id = proc_rank % 可见卡数(aclrtGetDeviceCount)。
#          列表长度隐含每 host 进程数，须与 hostfile slots 一致，否则跨 server 错位。
#    仿真现状: HCCL_VM 暂未复刻该选卡方式（ranktable 按取余方式生成，扩展方案见设计文档 F4）；
#          参与卡集合由通信域 yaml 的 ranks/ranks_range 声明。
# export HCCL_TEST_USE_DEVS=0,1,2,3,4,5,6,7

# 2. HCCL_USE_DEVS —— hlt 专用变体（注意: 无 TEST 前缀）
#    作用: 与 HCCL_TEST_USE_DEVS 语义相同（dev_id = dev_ids[local_rank]），但仅 hlt 的
#          mpi_get_para 路径（hlt_hccl_mpi_op_base_test.cc getHltDavicAviDevs）识别此名；
#          hlt 其余用例（opbase_thread 系列等）识别的是 HCCL_TEST_USE_DEVS。
#          两个名字在 hlt 中并存，请按具体用例的说明配置，必要时两者同时导出。
# export HCCL_USE_DEVS=0,1,2,3,4,5,6,7

# 3. ASCEND_RT_VISIBLE_DEVICES —— CANN 运行时层设备可见性掩码（等价 CUDA_VISIBLE_DEVICES）
#    格式: 逗号分隔物理设备号列表
#    作用: 控制当前进程可见哪些 NPU 并按列表重编号（userId 0..k-1），影响 aclrtGetDeviceCount
#          返回值；真机上由 runtime/驱动消费，qqtest 在每 host 的 run.sh 中按 server 导出。
#    仿真现状: HCCL_VM 不消费该变量；进程可见卡由通信域 yaml 与 rank→server 映射决定，
#          Device.logic_id 即 yaml ranks 列表下标（效果等价于掩码后重编号语义）。
# export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

# 4. HCCL_LOGIC_SUPERPOD_ID —— HCCL 库层逻辑超节点身份（A3/Ascend950 超节点组网，官方变量）
#    格式: 字符串，长度 <=128 字节，默认空
#    作用: rootinfo 模式（不使用 ranktable）下指定当前进程所属逻辑超节点 ID，用于把一个物理
#          超节点划分为多个逻辑超节点；hcomm 据此构建 serverId(hostIP_逻辑ID)、决定超节点
#          内/间链路选择（同逻辑超节点走 UB/HCCS，不同走 vnic/RDMA）。未配置时取驱动物理
#          Super Pod ID（npu-smi info -t spod-info）。配错会致选路超时(EI0006)/SDID重复(EI0014)。
#    约束: 使用 ranktable 时该变量被忽略（以 ranktable 的 super_pod_list 配置优先）；
#          不支持把不同物理超节点的 rank 合入同一逻辑超节点。
#    仿真现状: HCCL_VM 走 ranktable 路径，超节点归属由集群模型/通信域 yaml 显式建库，
#          该变量在仿真中不生效、无需配置。
# export HCCL_LOGIC_SUPERPOD_ID=0

# 5. HLT_RANK_INFO —— hltRankInfo 全局映射文件路径（hlt 用例消费；本工具 F2 特性同规则）
#    作用: 指定全局 hltRankInfo 文件（首行 rankSize，后续每行 devId,rankId，行序=MPI rank 序；
#          devId 为叶子内物理id，hlt 用例经 drvDeviceGetIndexByPhyId 换算逻辑id后 aclrtSetDevice）；
#          配置该环境变量且文件存在时进入 hlt 模式，rankid↔物理id 优先遵从
#          文件而非取余方式；未配置则为默认取余模式（不探测 cwd 的 ./hltRankInfo，
#          避免接口用例因 cwd 残留文件被误判为 hlt 模式）。
#          详见 docs/rank_mapping_extension_design.md §5。
# export HLT_RANK_INFO=${HCCL_VM_INSTALL_DIR}/data/hltRankInfo

echo "HCCL_VM environment configured successfully!"
echo "HCCL_VM_INSTALL_DIR: ${HCCL_VM_INSTALL_DIR}"
