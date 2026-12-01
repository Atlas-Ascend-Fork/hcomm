/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef HCCL_VM_ASCENDC_MATH_STUB_H
#define HCCL_VM_ASCENDC_MATH_STUB_H

#include <cstdint>
#include "ai_core_stub.h"
#include "ascendc_base_stub.h"
#include "ascendc_memory_stub.h"

namespace AscendC {
template <typename T>
__aicore__ inline void LocalCompute(
    const LocalTensor<T>& dst, const LocalTensor<T>& src0, const LocalTensor<T>& src1, const int32_t& count,
    AivSim::ReduceOp reduceOp)
{
    const auto curBlockIdx = GetBlockIdx();
    auto& executor = AivSim::AivKernelExecutor::GetInstance();
    auto aiv = executor.GetAivCore(curBlockIdx);
    if (aiv == nullptr) {
        HCCL_VM_ERROR("Get AIV core failed, curBlockIdx={:d}", curBlockIdx);
        return;
    }

    const uint64_t size = static_cast<uint64_t>(count) * sizeof(T);
    const auto src0Slice = executor.ResolveGlobalDataSlice(src0.GetPhyAddr(), size, nullptr, curBlockIdx);
    const auto src1Slice = executor.ResolveGlobalDataSlice(src1.GetPhyAddr(), size, nullptr, curBlockIdx);
    const auto dstSlice = executor.ResolveGlobalDataSlice(dst.GetPhyAddr(), size, nullptr, curBlockIdx);
    aiv->AppendScalar(std::make_shared<AivSim::AivTaskCompute>(
        src0Slice, src1Slice, dstSlice, executor.GetCurOp().dataType, static_cast<uint32_t>(reduceOp)));
}

template <typename T>
__aicore__ inline void
Add(const LocalTensor<T>& dst, const LocalTensor<T>& src0, const LocalTensor<T>& src1, const int32_t& count)
{
    LocalCompute(dst, src0, src1, count, AivSim::ReduceOp::REDUCE_SUM);
}

template <typename T>
__aicore__ inline void
Max(const LocalTensor<T>& dst, const LocalTensor<T>& src0, const LocalTensor<T>& src1, const int32_t& count)
{
    LocalCompute(dst, src0, src1, count, AivSim::ReduceOp::REDUCE_MAX);
}

template <typename T>
__aicore__ inline void
Min(const LocalTensor<T>& dst, const LocalTensor<T>& src0, const LocalTensor<T>& src1, const int32_t& count)
{
    LocalCompute(dst, src0, src1, count, AivSim::ReduceOp::REDUCE_MIN);
}

enum class RoundMode {
    CAST_NONE,
    CAST_RZERO,
    CAST_ROUND,
    CAST_OFFSET,
    CAST_MAX,
};

template <typename DstT, typename SrcT>
__aicore__ inline void
Cast(LocalTensor<DstT>& dst, const LocalTensor<SrcT>& src, RoundMode roundMode, const int32_t& count)
{}
} // namespace AscendC

#endif // HCCL_VM_ASCENDC_MATH_STUB_H
