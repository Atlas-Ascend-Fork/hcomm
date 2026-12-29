/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SIM_TASK_IDENTITY_H
#define SIM_TASK_IDENTITY_H

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace HcclSim {
constexpr uint8_t HIXL_CTP_PROTOCOL = 4U;
inline bool IsHixlCtpEnabled()
{
    const char* level = std::getenv("HCCL_VM_LEVEL");
    const char* transport = std::getenv("HCCL_VM_HIXL_TRANSPORT");
    return level != nullptr && std::strcmp(level, "2") == 0 && transport != nullptr
           && std::strcmp(transport, "ub") == 0;
}
// Capture group for standalone HCOMM southbound tasks, not a product communicator handle.
constexpr uint64_t HCOMM_LEVEL2_CAPTURE_ID = UINT64_MAX - 2U;

struct HcommCapturedSpan {
    uint64_t id;
    uint64_t src;
    uint64_t dst;
    uint64_t length;
};

struct HcommLevel2Context {
    uint32_t rankId = UINT32_MAX;
    uint32_t deviceId = UINT32_MAX;
    uint8_t phase = 0U;
    bool active = false;
    bool failed = false;
    bool payloadKernel = false;
    uint64_t remoteFlag = 0U;
    uint64_t localFlag = 0U;
    uint32_t flagSize = 0U;
    std::vector<HcommCapturedSpan> spans;
};

inline thread_local HcommLevel2Context g_hcommLevel2Context;
} // namespace HcclSim

#endif
