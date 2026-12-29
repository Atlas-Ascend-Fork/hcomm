/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>
#include "acl/acl_rt.h"

namespace sim {
enum class ComputeCopyKernel { Unknown, TensorMove, ForeachCopy, ConcatD };

// 逻辑元素宽度来自算子二进制，可能与拼接内核选用的搬运单位不同。
struct ComputeCopyType {
    ComputeCopyKernel kernel = ComputeCopyKernel::Unknown;
    uint64_t width = 0;
    // 静态编译的 TensorMove 已在 ELF 中确定字节数。动态入口留 0，从下发的切分参数计算。
    uint64_t staticBytes = 0;
};

struct ComputeCopySpan {
    uint64_t src;
    uint64_t dst;
    uint64_t bytes;
};

// 只识别一个已确定入口的函数。普通内核或不支持的布局返回 Unknown，不参与搬运模拟。
ComputeCopyType IdentifyComputeCopy(std::string_view name, uint64_t entry, const uint8_t* metadata, size_t size);
bool ComputeCopyDecode(
    ComputeCopyType type, uint64_t key, uint32_t blocks, const void* args, size_t size,
    const aclrtPlaceHolderInfo* placeholders, size_t count, std::vector<ComputeCopySpan>& spans);
aclError ComputeCopyLaunch(
    ComputeCopyType type, uint64_t key, uint32_t blocks, aclrtStream stream, const void* args, size_t size,
    const aclrtPlaceHolderInfo* placeholders, size_t count);
} // namespace sim
