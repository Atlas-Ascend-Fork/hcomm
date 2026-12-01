/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AIV_LOCAL_TENSOR_STUB_H
#define AIV_LOCAL_TENSOR_STUB_H

#include "ai_core_stub.h"
#include "aiv_task.h"
#include "ascendc_base_stub.h"
#include "sim_log.h"

namespace AscendC {
template <typename T>
class LocalTensor {
public:
    __aicore__ LocalTensor() = default;
    __aicore__ LocalTensor(TPosition pos, void* ptr, uint32_t size) : ptr_(static_cast<T*>(ptr)), size_(size) {}
    __aicore__ LocalTensor(TPosition pos, uint32_t addr, uint32_t size) : ptr_(reinterpret_cast<T*>(addr)), size_(size)
    {}
    __aicore__ ~LocalTensor() = default;

    __aicore__ __inout_pipe__(S) void SetValue(const uint32_t index, const T value) const
    {
        if (index >= size_) {
            HCCL_VM_ERROR("LocalTensor SetValue out-of-bounds, index={:d}, size={:d}", index, size_);
            return;
        }
        T* hostPtr = GetHostPtr();
        if (hostPtr == nullptr) {
            // 失败原因（block 未分配 / 地址越界 / 无宿主映射）已由 GetUbHostPtr 上报并计入首错。
            HCCL_VM_DEBUG("LocalTensor SetValue skipped without UB host mapping, index={:d}", index);
            return;
        }
        hostPtr[index] = value;
    }

    __aicore__ __inout_pipe__(S) T GetValue(const uint32_t offset) const
    {
        if (offset >= size_) {
            HCCL_VM_ERROR("LocalTensor GetValue out-of-bounds, offset={:d}, size={:d}", offset, size_);
            return T{};
        }
        const T* hostPtr = GetHostPtr();
        if (hostPtr == nullptr) {
            HCCL_VM_DEBUG("LocalTensor GetValue returns default without UB host mapping, offset={:d}", offset);
            return T{};
        }
        return *(hostPtr + offset);
    }

    __aicore__ LocalTensor operator[](const uint32_t offset) const
    {
        if (offset >= size_) {
            HCCL_VM_ERROR("LocalTensor operator[] out-of-bounds, offset={:d}", offset);
        }
        T* newPtr = ptr_ + offset;
        uint32_t newSize = size_ - offset;
        return LocalTensor<T>{TPosition::LCM, newPtr, newSize};
    }

    __aicore__ uint64_t GetPhyAddr() const { return reinterpret_cast<uint64_t>(ptr_); }
    __aicore__ const T* GetPtr() const { return ptr_; }
    __aicore__ void SetPtr(void* ptr) { ptr_ = static_cast<T*>(ptr); }

    __aicore__ void SetSize(const uint32_t size) { size_ = size; }
    __aicore__ uint32_t GetSize() const { return size_; }
    __aicore__ uint32_t GetLength() const { return size_ * sizeof(T); } // LocalTensor数据长度，单位为字节

private:
    // TBuf/TQue 里的 ptr_ 是 UB 虚拟地址（任务切片用）；读写值时映射回宿主地址。
    __aicore__ T* GetHostPtr() const
    {
        const int64_t blockIdx = GetBlockIdx();
        if (blockIdx < 0) {
            return nullptr; // launch 侧尚未 aiv_set_block_idx：没有 block 就没有 UB 归属
        }
        return static_cast<T*>(AivSim::AivKernelExecutor::GetInstance().GetUbHostPtr(
            static_cast<AivSim::BlockId>(blockIdx), reinterpret_cast<uint64_t>(ptr_)));
    }

    T* ptr_{nullptr};
    uint32_t size_{0}; // 元素个数
};
} // namespace AscendC

#endif // AIV_LOCAL_TENSOR_STUB_H
