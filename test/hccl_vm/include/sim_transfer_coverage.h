/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SIM_TRANSFER_COVERAGE_H
#define SIM_TRANSFER_COVERAGE_H

#include <cstdint>
#include <iterator>
#include <map>

namespace HcclSim {
class TransferCoverage {
public:
    bool Add(uint64_t src, uint64_t dst, uint64_t length, uint64_t srcBase, uint64_t dstBase, uint64_t total)
    {
        if (length == 0U || total == 0U || srcBase > UINT64_MAX - total || dstBase > UINT64_MAX - total || src < srcBase
            || dst < dstBase || src - srcBase != dst - dstBase) {
            return false;
        }
        if (!ranges_.empty() && (srcBase_ != srcBase || dstBase_ != dstBase || total_ != total)) {
            return false;
        }
        const uint64_t offset = src - srcBase;
        if (offset >= total || length > total - offset) {
            return false;
        }
        auto next = ranges_.lower_bound(offset);
        if (next != ranges_.end() && length > next->first - offset) {
            return false;
        }
        if (next != ranges_.begin()) {
            const auto previous = std::prev(next);
            if (previous->second > offset - previous->first) {
                return false;
            }
        }
        if (!ranges_.emplace(offset, length).second) {
            return false;
        }
        srcBase_ = srcBase;
        dstBase_ = dstBase;
        total_ = total;
        return true;
    }

    bool Complete() const
    {
        uint64_t covered = 0U;
        for (const auto& range : ranges_) {
            if (range.first != covered) {
                return false;
            }
            covered += range.second;
        }
        return total_ != 0U && covered == total_;
    }

private:
    uint64_t srcBase_ = 0U;
    uint64_t dstBase_ = 0U;
    uint64_t total_ = 0U;
    std::map<uint64_t, uint64_t> ranges_;
};
} // namespace HcclSim

#endif
