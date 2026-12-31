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
enum class ComputeCopyKernel {
    Unknown,
    TensorMove,
    ForeachCopy,
    ConcatD,
    SplitV,
    StridedSliceV2,
    TensorEqual,
    CastBf16ToFp32
};

// 加载二进制时确定的算子属性。算子可以来自预编译包或现场编译。
// 描述中是否已知形状、下发时参数位于 Host 还是 Device，均独立于上层的图模式。
struct ComputeCopyType {
    ComputeCopyKernel kernel = ComputeCopyKernel::Unknown;
    uint64_t elementBytes = 0;       // 一个逻辑元素的字节数，可能与 ConcatD 的搬运单位不同。
    uint64_t outputBytesFromElf = 0; // TensorMove 的拷贝长度或 StridedSliceV2 的输出长度校验值。
    uint64_t contiguousElements = 0; // ConcatD 输出、SplitV 输入或 StridedSliceV2 输入的总元素数。
    uint64_t elementsPerRow = 0;     // StridedSliceV2 沿第 0 维切片时，一整行含多少个元素。
    uint64_t splitOutputCount = 0;   // SplitV 的输出张量数，由 size_splits 的元素数确定。
    uint32_t equalInfinity = 0;      // TensorEqual 浮点正无穷的编码，0 表示按字节比较。

    // 当前支持的入口中，仅从设备参数区读取地址的三种布局会填充 contiguousElements。
    // TensorMove 即使已知拷贝长度，也从 HostArgs 读取地址。
    bool UsesDeviceArgs() const { return contiguousElements != 0; }
};

struct ComputeCopySpan {
    uint64_t src;
    uint64_t dst;
    uint64_t bytes;
};

// ELF TLV 4 (DFX_TYPE) 的载荷视图，仅在注册函数时有效，不能保存在 FuncHandle 中。
struct TensorDescriptors {
    const uint8_t* data = nullptr;
    size_t size = 0;
};

// 只识别一个已确定入口的函数。普通内核或不支持的布局返回 Unknown，不参与模拟。
ComputeCopyType IdentifyComputeCopy(std::string_view name, uint64_t entry, TensorDescriptors descriptors = {});
bool ComputeCopyDecode(
    ComputeCopyType type, uint64_t key, uint32_t blocks, const void* args, size_t size,
    const aclrtPlaceHolderInfo* placeholders, size_t count, std::vector<ComputeCopySpan>& spans);
aclError ComputeCopyLaunch(
    ComputeCopyType type, uint64_t key, uint32_t blocks, aclrtStream stream, const void* args, size_t size,
    const aclrtPlaceHolderInfo* placeholders, size_t count);
aclError
ComputeCopyDeviceLaunch(ComputeCopyType type, uint64_t key, aclrtStream stream, const void* deviceArgs, size_t size);
} // namespace sim
