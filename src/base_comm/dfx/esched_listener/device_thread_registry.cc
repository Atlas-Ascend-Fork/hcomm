/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "device_thread_registry.h"

namespace hcomm {

DeviceThreadRegistry* DeviceThreadRegistry::Get(int32_t userDevId)
{
    static DeviceThreadRegistry instances[MAX_DEVICE_NUM];
    if (userDevId < 0 || userDevId >= MAX_DEVICE_NUM) {
        return nullptr;
    }
    return &instances[userDevId];
}

void DeviceThreadRegistry::RegisterHandles(const ThreadHandle* threads, uint32_t threadNum)
{
    std::lock_guard<std::mutex> lock(mutex_);
    for (uint32_t i = 0; i < threadNum; ++i) {
        if (threads[i] == 0) {
            HCCL_WARNING("[DeviceThreadRegistry][%s] skip invalid thread handle[%u]", __func__, i);
            continue;
        }
        if (!handles_.insert(threads[i]).second) {
            HCCL_WARNING("[DeviceThreadRegistry][%s] duplicate thread handle[0x%llx]", __func__, threads[i]);
        }
    }
}

void DeviceThreadRegistry::UnregisterHandles(const ThreadHandle* threads, uint32_t threadNum)
{
    std::lock_guard<std::mutex> lock(mutex_);
    for (uint32_t i = 0; i < threadNum; ++i) {
        if (handles_.erase(threads[i]) > 0) {
            HCCL_INFO(
                "[DeviceThreadRegistry][%s] unregister handle[0x%llx], remaining[%zu]", __func__, threads[i],
                handles_.size());
        }
    }
}

uint32_t DeviceThreadRegistry::GetCount() const
{
    std::lock_guard<std::mutex> lock(mutex_);
    return static_cast<uint32_t>(handles_.size());
}

void DeviceThreadRegistry::Clear()
{
    std::lock_guard<std::mutex> lock(mutex_);
    handles_.clear();
}

} // namespace hcomm
