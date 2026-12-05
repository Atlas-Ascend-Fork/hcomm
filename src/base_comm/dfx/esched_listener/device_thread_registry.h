/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ESCHED_DEVICE_THREAD_REGISTRY_H
#define ESCHED_DEVICE_THREAD_REGISTRY_H

#include <cstdint>
#include <mutex>
#include <unordered_set>
#include "hccl_common.h"
#include "hccl_types.h"
#include "hcomm_res_defs.h"

namespace hcomm {

/**
 * @brief 设备线程句柄登记表（每设备一个实例，按 userDevId 路由的静态数组单例）
 * @note 句柄为 device 侧共享内存地址（各卡独立地址空间，数值可能跨卡相等），
 *       归属由登记时的设备路由确定，卡内句柄唯一用 set 承载即可。
 */
class DeviceThreadRegistry {
public:
    static DeviceThreadRegistry* Get(int32_t userDevId);

    void RegisterHandles(const ThreadHandle* threads, uint32_t threadNum);
    void UnregisterHandles(const ThreadHandle* threads, uint32_t threadNum);
    uint32_t GetCount() const;
    void Clear();

private:
    DeviceThreadRegistry() = default;
    ~DeviceThreadRegistry() = default;
    DeviceThreadRegistry(const DeviceThreadRegistry&) = delete;
    DeviceThreadRegistry& operator=(const DeviceThreadRegistry&) = delete;

public:
    /* 数组容量对齐仓内其他常量（单 server 双模组最大设备数） */
    static constexpr int32_t MAX_DEVICE_NUM = static_cast<int32_t>(MAX_MODULE_DEVICE_NUM);

private:
    mutable std::mutex mutex_;
    std::unordered_set<ThreadHandle> handles_;
};

} // namespace hcomm

#endif // ESCHED_DEVICE_THREAD_REGISTRY_H
