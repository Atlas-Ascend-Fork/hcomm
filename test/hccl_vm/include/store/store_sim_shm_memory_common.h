/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SIM_SHM_MEMORY_COMMON_H
#define SIM_SHM_MEMORY_COMMON_H

#include "runtime_state/sim_models.h"

namespace sim {
// 在非Host进程中映射可用的设备地址（虚拟地址 --> 进程可用的共享内存地址）
void* AcquireDevPtrInNoHostProcess(void* virPtr, sim::runtime::PhyMemBlock& phyMem);
void* AcquireDevPtrInNoHostProcess(
    void* virPtr, uint32_t deviceId, uint64_t requiredSize, sim::runtime::PhyMemBlock& phyMem);
void ReleaseInNoHostProcess(const sim::runtime::PhyMemBlock& phyMem);
} // namespace sim

#endif // SIM_SHM_MEMORY_COMMON_H
