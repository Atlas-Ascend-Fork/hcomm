/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AIV_T_PIPE_H
#define AIV_T_PIPE_H

#include <atomic>
#include <cstdint>
#include <map>

#include "ai_core_stub.h"
#include "ascendc_base_stub.h"
#include "local_tensor_stub.h"
#include "t_buf_stub.h"
#include "t_que_bind_stub.h"

namespace AscendC {
class TPipe {
public:
    __aicore__ TPipe() = default;
    __aicore__ ~TPipe() = default;

    // UB 分配口径：每个 block 都有自己的 UB 区间和自己的 bump 游标（ubOffsetPerBlock_ 按
    // blockId 记账），同一次执行内的多个 TQue/TBuf 互不重叠
    template <class T>
    __aicore__ bool InitBuffer(T& que, uint8_t num, uint32_t len)
    {
        uint64_t base = 0;
        if (!AllocUbRange(static_cast<uint64_t>(num) * len, base)) {
            return false;
        }
        for (uint32_t i = 0; i < num; i++) {
            TensorMem tensorMem;
            tensorMem.ptr = reinterpret_cast<void*>(base + static_cast<uint64_t>(i) * len);
            tensorMem.len = len;
            que.blocks_.push_back(tensorMem);
        }
        que.tensorLen_ = len;
        que.srcEventID_ = AllocEventID<HardEvent::MAX>();
        que.dstEventID_ = AllocEventID<HardEvent::MAX>();
        return true;
    }

    template <TPosition pos>
    __aicore__ bool InitBuffer(TBuf<pos>& buf, uint32_t len)
    {
        uint64_t base = 0;
        if (!AllocUbRange(len, base)) {
            return false;
        }
        buf.block_.ptr = reinterpret_cast<void*>(base);
        buf.block_.len = len;
        return true;
    }

    // 池初始化：仅形式占位，不实现真实 UB 池语义。
    template <TPosition pos>
    __aicore__ void InitBufPool(TBufPool<pos>& pool, uint32_t size)
    {}

    template <TPosition pos>
    __aicore__ void InitBufPool(TBufPool<pos>& pool, uint32_t size, TBufPool<pos>& srcPool)
    {}

    __aicore__ void Reset()
    {
        eventIdGen_.store(0);
        ubOffsetPerBlock_.clear();
    }

    // 事件管理: 当前先简单实现, EventID的数量限制先不支持
    template <HardEvent evt>
    __aicore__ TEventID AllocEventID()
    {
        return eventIdGen_.fetch_add(1);
    }
    template <HardEvent evt>
    __aicore__ void ReleaseEventID(TEventID id)
    {}

private:
    static constexpr uint64_t UB_ALIGN_BYTES = 32U;

    static __aicore__ uint64_t AlignUp(uint64_t value, uint64_t alignment)
    {
        return (value + alignment - 1U) / alignment * alignment;
    }

    // 从本 block 的持久 UB 区间切一段，返回其虚拟地址，并把该 block 自己的游标推进到对齐后的下一个位置。
    // 不做容量上限判断
    __aicore__ bool AllocUbRange(uint64_t bytes, uint64_t& base)
    {
        const int64_t curBlockIdx = GetBlockIdx();
        if (curBlockIdx < 0) {
            // blockIdx 由 launch 侧的 aiv_set_block_idx 注入；为负说明根本没进 block 上下文，
            // 此时既取不到 UB 区间，也无法把后面的切片归到某个 core 上。
            HCCL_VM_ERROR("TPipe InitBuffer with negative AIV blockIdx={}, requestedBytes={}", curBlockIdx, bytes);
            AivSim::AivKernelExecutor::GetInstance().ReportRecordError("TPipe has an invalid AIV blockIdx");
            return false;
        }
        const auto blockId = static_cast<AivSim::BlockId>(curBlockIdx);
        const auto ubBuffer = AivSim::AivKernelExecutor::GetInstance().GetUbBuffer(blockId);
        if (ubBuffer.addr == 0 || ubBuffer.size == 0) {
            // UB 硬件缓冲尚未建立（InitAivUB 未跑或 blockIdx 越界）：直接失败，
            // 否则 TBuf/TQue 会拿到 0 地址，后续任务切片全部无法解析。
            HCCL_VM_ERROR("TPipe InitBuffer without AIV hardware UB, blockIdx={}, requestedBytes={}", blockId, bytes);
            AivSim::AivKernelExecutor::GetInstance().ReportRecordError("TPipe has no AIV hardware UB backing");
            return false;
        }
        // 持久 UB 的基址不保证 32B 对齐；先对齐基址。
        const uint64_t alignedAddr = AlignUp(ubBuffer.addr, UB_ALIGN_BYTES);
        // 按 blockId 取本 block 的独立游标；operator[] 首次访问即插入 0，新 block 从区间起点开始。
        uint64_t& ubOffset = ubOffsetPerBlock_[blockId];
        const uint64_t alignedOffset = AlignUp(ubOffset, UB_ALIGN_BYTES);
        base = alignedAddr + alignedOffset;
        ubOffset = alignedOffset + bytes;
        return true;
    }

    std::atomic<TEventID> eventIdGen_{0}; // EventID Generator
    // 各 block 的 UB bump 游标（key = blockId）。每个 block 有自己的一份 UB 缓存与分配进度
    std::map<AivSim::BlockId, uint64_t> ubOffsetPerBlock_{};
};
} // namespace AscendC

#endif // AIV_T_PIPE_H
