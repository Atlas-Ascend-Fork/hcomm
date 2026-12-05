/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "cpu_abort_flag.h"
#include "log.h"

namespace hccl {
namespace {
    thread_local std::atomic<bool>* g_cpuAbortFlag = nullptr;
} // namespace

void SetCpuAbortFlag(std::atomic<bool>* abortFlag)
{
    if (g_cpuAbortFlag != nullptr) {
        HCCL_ERROR("[%s] abort flag is already set, setting it repeatedly is not supported", __func__);
        return;
    }
    g_cpuAbortFlag = abortFlag;
}

void UnsetCpuAbortFlag() { g_cpuAbortFlag = nullptr; }

bool IsCpuAbortFlagSet()
{
    if (g_cpuAbortFlag == nullptr) {
        return false;
    }
    return g_cpuAbortFlag->load(std::memory_order_acquire);
}
} // namespace hccl
