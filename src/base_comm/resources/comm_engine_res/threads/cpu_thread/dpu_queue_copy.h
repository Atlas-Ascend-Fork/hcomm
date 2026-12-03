/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef DPU_QUEUE_COPY_H
#define DPU_QUEUE_COPY_H

#include <cstddef>
#include <cstdint>
#include "dpu_sync_layout.h"

/**
 * @note SQ/CQ 元素拷贝
 */
namespace hccl {

static_assert(DPU_SQE_SIZE == DPU_CQE_SIZE, "SQ/CQ element copy requires equal width");
static_assert(DPU_SQE_SIZE % sizeof(uint64_t) == 0, "element width must be word multiple");

inline void CopyQueueElem(void* dst, const void* src)
{
    uint8_t* d = reinterpret_cast<uint8_t*>(dst);
    const uint8_t* s = reinterpret_cast<const uint8_t*>(src);
    for (size_t off = 0; off < DPU_SQE_SIZE; off += sizeof(uint64_t)) {
        *reinterpret_cast<uint64_t*>(d + off) = *reinterpret_cast<const uint64_t*>(s + off);
    }
}

} // namespace hccl

#endif // DPU_QUEUE_COPY_H
