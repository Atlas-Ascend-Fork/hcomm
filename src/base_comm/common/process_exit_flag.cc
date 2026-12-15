/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "process_exit_flag.h"

#include <atomic>
#include <cstdlib>

#include "hccl_common.h"
#include "log.h"
#include "adapter_rts_common.h"

namespace hcomm {

std::atomic<bool>* InitExitFlag()
{
    auto* f = new std::atomic<bool>(false);
    if (std::atexit(&ProcessExitFlag::SetExiting) != 0) {
        HCCL_ERROR("[ProcessExitFlag] register atexit callback failed, exit-flag fallback disabled");
    }
    return f;
}

std::atomic<bool>& ProcessExitFlag::Ref()
{
    static std::atomic<bool>* flag = InitExitFlag();
    return *flag;
}

void ProcessExitFlag::RegisterExitHook() { (void)Ref(); }

void ProcessExitFlag::SetExiting() { Ref().store(true); }

bool ProcessExitFlag::IsExiting() { return Ref().load(); }

void ProcessExitFlag::ResetForTest() { Ref().store(false); }

namespace {
    std::atomic<bool> g_TeardownFailFlags[MAX_MODULE_DEVICE_NUM + 1];

    uint32_t DeviceSlot()
    {
#ifndef CCL_KERNEL_AICPU
        int32_t deviceId = 0;
        if (hrtGetDevice(&deviceId) != HCCL_SUCCESS) {
            return MAX_MODULE_DEVICE_NUM;
        }
        return (deviceId >= 0 && static_cast<uint32_t>(deviceId) < MAX_MODULE_DEVICE_NUM) ?
                   static_cast<uint32_t>(deviceId) :
                   MAX_MODULE_DEVICE_NUM;
#else
        return MAX_MODULE_DEVICE_NUM;
#endif
    }
} // namespace

void ResetTeardownKernelFailed()
{
    uint32_t deviceId = DeviceSlot();
    g_TeardownFailFlags[deviceId].store(false);
    g_TeardownFailFlags[MAX_MODULE_DEVICE_NUM].store(false);
}

HcclResult LaunchTeardownKernel(const std::function<HcclResult()>& launch)
{
    if (ProcessExitFlag::IsExiting()) {
        HCCL_INFO("[%s] process exiting, skip teardown kernel.", __func__);
        return HCCL_SUCCESS;
    }
    uint32_t deviceId = DeviceSlot();
    if (g_TeardownFailFlags[deviceId].load()) {
        HCCL_INFO("[%s] teardown kernel failed before, skip teardown kernel, deviceId[%u].", __func__, deviceId);
        return HCCL_SUCCESS;
    }
    HcclResult ret = launch();
    if (ret != HCCL_SUCCESS) {
        g_TeardownFailFlags[deviceId].store(true);
        HCCL_ERROR(
            "[%s] teardown kernel failed, ret[0x%llx], deviceId[%u]; subsequent "
            "teardown kernels will be skipped until Resume/Init succeeds.",
            __func__, HCCL_ERROR_CODE(ret), deviceId);
    }
    return ret;
}
} // namespace hcomm
