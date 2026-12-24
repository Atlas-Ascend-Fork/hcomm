/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef THREAD_ENTITY_UTILS_H
#define THREAD_ENTITY_UTILS_H

#include "hcomm_res_entity_defs.h"
#include "hccl_common.h"
#include "common/cast_utils_pub.h"
#include <cstddef>

namespace hccl {
inline constexpr size_t COMPAT_THREAD_OFFSET = offsetof(HcommThreadEntity, compatThreadHandle);

// 仅在 device 上解包；handle 必须是有效的 HcommThreadEntity 地址。
inline HcclResult UnwrapThreadHandle(ThreadHandle& handle)
{
    handle = *reinterpret_cast<ThreadHandle*>(handle + COMPAT_THREAD_OFFSET);
    return HCCL_SUCCESS;
}
} // namespace hccl

#endif // THREAD_ENTITY_UTILS_H
