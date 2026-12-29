/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SIM_HIXL_CAPTURE_H
#define SIM_HIXL_CAPTURE_H

#include <atomic>
#include <cstdint>
#include <cstring>
#include <string>

#include "hccl_device_pub.h"
#include "sim_task_identity.h"

namespace sim {
// Decode only to associate southbound tasks with the real kernel input. This code
// neither calls HCOMM nor executes payload, Fence, Notify or context operations.
struct HixlCaptureBatchArgs {
    uint64_t thread;
    uint64_t channel;
    uint32_t count;
    uint32_t flagSize;
    uint64_t descriptors;
    uint64_t remoteFlag;
    uint64_t localFlag;
    uint32_t notifyId;
    uint32_t useNotifyRecord;
    uint32_t reserved[18];
};

struct HixlCaptureDescriptor {
    uint64_t remote;
    uint64_t local;
    uint64_t length;
};

static_assert(sizeof(HixlCaptureBatchArgs) == 128U, "HiXL batch argument ABI mismatch");
static_assert(sizeof(HixlCaptureDescriptor) == 24U, "HiXL descriptor ABI mismatch");

inline bool PrepareHixlCapture(const std::string& kernel, const void* args, uint32_t size)
{
    auto& context = HcclSim::g_hcommLevel2Context;
    if (!context.active || (kernel != "HixlBatchPut" && kernel != "HixlBatchGet")) {
        return true;
    }
    if (args == nullptr || size != sizeof(HixlCaptureBatchArgs)) {
        return false;
    }
    HixlCaptureBatchArgs batch{};
    std::memcpy(&batch, args, sizeof(batch));
    if (batch.count == 0U || batch.count > 8192U) {
        return false;
    }
    const auto range
        = ResolveTaskAddress(batch.descriptors, context.deviceId, batch.count * sizeof(HixlCaptureDescriptor));
    if (!range.ok()) {
        return false;
    }
    const auto address = GetDevMapperAddrByDevAddr(batch.descriptors);
    if (address == 0U) {
        return false;
    }
    static std::atomic<uint64_t> nextSpan{1U};
    const auto* descriptors = reinterpret_cast<const HixlCaptureDescriptor*>(address);
    for (uint32_t index = 0; index < batch.count; ++index) {
        const auto& descriptor = descriptors[index];
        if (descriptor.length == 0U || descriptor.length > UINT64_MAX - descriptor.local
            || descriptor.length > UINT64_MAX - descriptor.remote) {
            return false;
        }
        const bool read = kernel == "HixlBatchGet";
        context.spans.push_back(
            {nextSpan.fetch_add(1U), read ? descriptor.remote : descriptor.local,
             read ? descriptor.local : descriptor.remote, descriptor.length});
    }
    context.payloadKernel = true;
    context.remoteFlag = batch.remoteFlag;
    context.localFlag = batch.localFlag;
    context.flagSize = batch.flagSize;
    return true;
}
} // namespace sim

#endif
