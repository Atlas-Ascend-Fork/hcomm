/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef HCOMM_THREAD_ENTITY_TEST_UTILS_H
#define HCOMM_THREAD_ENTITY_TEST_UTILS_H

#include "hcomm_res_entity_defs.h"

namespace hccl {
class Thread;

inline HcommThreadEntity MakeTestThreadEntity(Thread& thread)
{
    HcommThreadEntity entity{};
    entity.abiHeader = {HCOMM_THREAD_ENTITY_VERSION, HCOMM_THREAD_ENTITY_MAGIC_WORD, sizeof(entity), 0};
    entity.compatThreadHandle = reinterpret_cast<ThreadHandle>(&thread);
    return entity;
}
} // namespace hccl

#endif // HCOMM_THREAD_ENTITY_TEST_UTILS_H
