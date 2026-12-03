/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef HCCL_DPU_NOTIFY_MANAGER_H
#define HCCL_DPU_NOTIFY_MANAGER_H

#include <memory>
#include <vector>
#include <mutex>
#include "hccl_types.h"

namespace hcomm {

class DpuNotifyManager {
public:
    explicit DpuNotifyManager(int numEntries, uint32_t idBase = 0);
    ~DpuNotifyManager();

    HcclResult AllocNotifyIds(uint32_t notifyNum, std::vector<uint32_t>& notifyIds);
    HcclResult FreeNotifyIds(uint32_t notifyNum, std::vector<uint32_t>& notifyIds);

private:
    std::vector<unsigned char> notifyIdBitMap; // 存放notify的位图
    std::vector<uint32_t> freeBit;             // 存放每个字节第一个非0的位
    uint32_t byteSize;                         // 字节为单位，即8192的bit对应1024字节
    uint32_t idBase;                           // 本实例 id 空间起点

    void UpdateFreeBit(uint32_t index);

    int AllocSingleNotifyId();                  // 申请单个notify
    void FreeSingleNotifyId(uint32_t notifyId); // 回收单个notify

    // alloc 与 free 改同一张 notifyIdBitMap，必须共用一把锁，否则同字节的 |= / &=~ 读改写会互相覆盖
    std::mutex mtxIdBitmap_;
};
} // namespace hcomm

#endif // HCCL_DPU_NOTIFY_MANAGER_H
