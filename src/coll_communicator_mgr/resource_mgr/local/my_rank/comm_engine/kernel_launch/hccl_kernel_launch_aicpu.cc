/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "hccl/hccl_launch.h"
#include "acl/acl_rt.h"
#include "log.h"
#include "hccl_kernel_launch_aicpu.h"

HcclResult HcclAicpuKernelLaunch(
    HcclComm comm, const HcclOpDesc* opInfo, const HcclKernelFuncInfo* funcInfo, ThreadHandle aicpuThreadHandle,
    aclrtStream userStream, const HcclKernelLaunchCfg* kernelLaunchCfg)
{
    // 校验共享参数
    CHK_PTR_NULL(comm);
    CHK_PTR_NULL(opInfo);
    CHK_PTR_NULL(funcInfo);
    CHK_PTR_NULL(kernelLaunchCfg);

    // 根据opDescType确定分支
    const uint32_t opDescType = opInfo->opDescType;
    if (opDescType == HCCL_OP_DESC_TYPE_P2P) {
        return HcclAicpuKernelLaunchP2p(comm, opInfo, funcInfo, aicpuThreadHandle, userStream, kernelLaunchCfg);
    }

    // OpDesc版本校验, 不合法返回HCCL_E_NOT_SUPPORT, hccl会回退旧下发流程, 不使能重执行
    const auto& opHeader = opInfo->header;
    CHK_PRT_RET(
        opHeader.version != HCCL_OPDESC_VERSION || opHeader.magicWord != HCCL_OPDESC_MAGIC_WORD,
        HCCL_ERROR(
            "[HcclAicpuKernelLaunch] opInfo header version or magicWord not match, version[%u], magicWord[0x%08x]",
            opHeader.version, opHeader.magicWord),
        HCCL_E_NOT_SUPPORT);

    // KernelLaunchCfg版本校验, 不合法返回HCCL_E_NOT_SUPPORT, hccl会回退旧下发流程, 不使能重执行
    const auto& cfgHeader = kernelLaunchCfg->header;
    CHK_PRT_RET(
        cfgHeader.version != HCCL_KERNEL_LAUNCH_CFG_VERSION || cfgHeader.magicWord != HCCL_KERNEL_LAUNCH_CFG_MAGIC_WORD,
        HCCL_ERROR(
            "[HcclAicpuKernelLaunch] kernelLaunchCfg header version or magicWord not match, version[%u], "
            "magicWord[0x%08x]",
            cfgHeader.version, cfgHeader.magicWord),
        HCCL_E_NOT_SUPPORT);

    if (opDescType == HCCL_OP_DESC_TYPE_COLL) {
        return HcclAicpuKernelLaunchColl(comm, opInfo, funcInfo, aicpuThreadHandle, kernelLaunchCfg);
    } else if (opDescType == HCCL_OP_DESC_TYPE_INVALID) {
        HCCL_ERROR("[HcclAicpuKernelLaunch] opDescType[%u] is not initialized", opDescType);
        return HCCL_E_PARA;
    } else {
        HCCL_ERROR("[HcclAicpuKernelLaunch] opDescType[%u] is not supported", opDescType);
        return HCCL_E_PARA;
    }
}
