/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef DEV_EP_MEM_TABLE_H
#define DEV_EP_MEM_TABLE_H

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include "endpoint_pair/channel/channel_param_pub.h"

namespace Hccl {
class DevEpMemTable {
public:
    // ABI 头（首成员）：kernel 下发侧校验，防悬垂/错指针写花 AICPU 堆
    struct AbiHeader {
        uint32_t magic{};
        uint32_t version{};
        uint32_t entryNum{};
        uint32_t rsv{};
    };
    struct EpMemKey {
        uint64_t addr{};
        uint64_t size{};
        bool operator<(const EpMemKey& other) const
        {
            return addr < other.addr || (addr == other.addr && size < other.size);
        }
    };
    struct EpMemEntry {
        LocUbBufLite info{};
        uint32_t ref{1};
    };

    DevEpMemTable();
    ~DevEpMemTable();

    HcclResult Update(const LocUbBufLite& entry);
    HcclResult Remove(uint64_t addr, uint64_t size);
    HcclResult Find(uintptr_t addr, size_t size, LocUbBufLite& out) const;
    bool CheckAbi() const;

    AbiHeader abi{};

private:
    using Table = std::map<EpMemKey, EpMemEntry>;
    using Snapshot = const Table;
    static std::shared_ptr<Snapshot> EmptySnapshot();
    void Publish(std::shared_ptr<Snapshot> next);
    // 返回的引用指向线程本地缓存，同一线程上所有 endpoint 的 device 表实例共用，每次调用都可能改写它
    // 只可在本线程下次调用任一表实例的 Find 或 ReadSnapshot 之前使用，此后可能已指向其他快照
    const std::shared_ptr<Snapshot>& ReadSnapshot() const;

    std::mutex wMtx_;
    std::shared_ptr<Snapshot> published_{};
    std::atomic<Snapshot*> snapshotHint_{nullptr};
};
} // namespace Hccl
#endif // DEV_EP_MEM_TABLE_H
