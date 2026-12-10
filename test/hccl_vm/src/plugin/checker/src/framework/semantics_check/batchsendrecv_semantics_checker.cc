/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "batchsendrecv_semantics_checker.h"

#include <algorithm>
#include <map>

#include "base.h"
#include "check_utils.h"
#include "sim_log.h"
#include "utils/error_codes.h"

namespace HcclSim {
HcclResult TaskCheckBatchSendRecvSemantics(
    const PhysicalMemorySemantics& memorySemantics,
    const std::map<RankId, std::vector<sim::operation::BatchSendRecvItemRecord>>& itemsByRank,
    const std::vector<DeviceId>& rankToDevice)
{
    for (const auto& [rank, items] : itemsByRank) {
        for (size_t i = 0; i < items.size(); ++i) {
            const auto& item = items[i];
            if (item.direction != HCCL_RECV || item.bytes == 0) {
                continue;
            }
            if (rank >= rankToDevice.size() || item.remoteRank >= rankToDevice.size()
                || item.bytes > UINT64_MAX - item.address) {
                HCCL_VM_ERROR("Invalid BatchSendRecv receive item, rank={}, item={}", rank, i);
                return HCCL_E_PARA;
            }
            const auto device = memorySemantics.find(rankToDevice[rank]);
            const DeviceId peer = rankToDevice[item.remoteRank];
            uint64_t cursor = item.address;
            const uint64_t end = item.address + item.bytes;
            if (device != memorySemantics.end() && peer != TaskGraphGeneratorV3::INVALID_DEVICE_ID) {
                const auto& segments = device->second;
                auto segment = segments.upper_bound(cursor);
                if (segment != segments.begin()) {
                    --segment;
                }
                for (; cursor < end && segment != segments.end(); ++segment) {
                    const auto& output = segment->second;
                    const uint64_t outputEnd = output.startAddr + output.size;
                    if (outputEnd <= cursor) {
                        continue;
                    }
                    if (output.startAddr > cursor) {
                        break;
                    }
                    if (output.isReduce || output.srcBufs.size() != 1 || output.srcBufs.begin()->deviceId != peer
                        || output.srcBufs.begin()->bufType != INPUT) {
                        HCCL_VM_ERROR(
                            "{} BatchSendRecv output for rank {} item {} should come from rank {}.INPUT at "
                            "result address 0x{:x}.\nCurrent result range detail:\n{}",
                            MakeErrorCodeText(ErrorCode::SEMANTIC_FINAL_SRC_ERROR), rank, i, item.remoteRank, cursor,
                            output.Describe());
                        return HCCL_E_PARA;
                    }
                    cursor = std::min(end, outputEnd);
                }
            }
            if (cursor != end) {
                HCCL_VM_ERROR(
                    "{} BatchSendRecv output for rank {} item {} is incomplete: expected range [0x{:x},0x{:x}), "
                    "first missing address=0x{:x}",
                    MakeErrorCodeText(ErrorCode::SEMANTIC_FINAL_MISSING), rank, i, item.address, end, cursor);
                return HCCL_E_PARA;
            }
        }
    }
    return HCCL_SUCCESS;
}

} // namespace HcclSim
