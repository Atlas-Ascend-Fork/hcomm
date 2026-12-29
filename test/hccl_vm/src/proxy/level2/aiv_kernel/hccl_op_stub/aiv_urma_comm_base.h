/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AIV_URMA_COMM_BASE_H
#define AIV_URMA_COMM_BASE_H

// 仿真桩：对应 hccl 同名头；控制面读取与等待改为宿主侧建模，其余与真机一致。

#include "version/hcomm_version.h"
#include "version/asc_devkit_version.h"

#if (ASC_DEVKIT_VERSION_NUM >= 90200000) && (HCOMM_VERSION_NUM >= 90200000)
#include <cstring>
#include "aiv_defines.h"
#include "hcomm_sim.h"

struct AivUrmaChannelInfo {
    uint32_t rankSize;
    uint32_t channelsPerRank[MAX_RANK_SIZE];
    uint64_t channelHandle[MAX_RANK_SIZE * MAX_CHANNELS_PER_RANK];
    uint32_t portNum[MAX_RANK_SIZE * MAX_CHANNELS_PER_RANK];
};

class AivUrmaCommBase {
public:
    __aicore__ inline AivUrmaCommBase() = default;

    __aicore__ inline void Init(
        GM_ADDR buffIn, uint64_t input, uint64_t output, uint32_t rank, uint32_t sendRecvRemoteRank,
        uint32_t subCommRankSize, uint64_t len, uint32_t dataType, uint32_t reduceOp, uint32_t root,
        uint64_t inputSliceStride, uint64_t outputSliceStride, uint64_t repeatNum, uint64_t inputRepeatStride,
        uint64_t outputRepeatStride, GM_ADDR headCountMem, GM_ADDR tailCountMem, GM_ADDR addOneMem,
        uint32_t counterMemSize, bool isEnableCounter, uint32_t numBlocks, uint32_t subCommRankLevel,
        uint32_t level0ChannelNumPerRank)
    {
        buffIn_ = (uint64_t)buffIn;
        input_ = input;
        output_ = output;
        rank_ = rank;
        sendRecvRemoteRank_ = sendRecvRemoteRank;
        subCommRankSize_ = subCommRankSize;
        len_ = len;
        dataType_ = dataType;
        reduceOp_ = reduceOp;
        root_ = root;
        inputSliceStride_ = inputSliceStride;
        outputSliceStride_ = outputSliceStride;
        repeatNum_ = repeatNum;
        inputRepeatStride_ = inputRepeatStride;
        outputRepeatStride_ = outputRepeatStride;
        headCountMem_ = (uint64_t)headCountMem;
        tailCountMem_ = (uint64_t)tailCountMem;
        addOneMem_ = (uint64_t)addOneMem;
        counterMemSize_ = counterMemSize;
        isEnableCounter_ = isEnableCounter;
        numBlocks_ = numBlocks;
        subCommRankLevel_ = subCommRankLevel;
        level0ChannelNumPerRank_ = level0ChannelNumPerRank;
        blockIdx_ = GetBlockIdx();

        // 仿真：UB 工作区按真机顺序分配；控制信息来自宿主缓存。
        pipe_.InitBuffer(hcommBuf_, HCOMM_INIT_SIZE);
        pipe_.InitBuffer(dataBuf_, DATA_BUF_SIZE);
        pipe_.InitBuffer(hcommBatchBuf_, BATCH_BUFFER_BYTES);
        pipe_.InitBuffer(inOutQue_, 2, UB_DB_DATA_BATCH_SIZE);
        auto hcommTensor = hcommBuf_.Get<uint8_t>();
        hcomm_.Init(hcommTensor, HCOMM_INIT_SIZE);

        auto& executor = AivSim::AivKernelExecutor::GetInstance();
        myCommInfoBase_ = executor.GetAivCommInfoBuffer(rank_).addr;
        // peer commInfo 基址 = 该 rank 的 aivCommInfo buffer 地址（与真机 peerCommInfoBase 同义）。

        outputAddrSlotPtr_ = (__gm__ uint64_t*)(myCommInfoBase_ + AIV_URMA_OUTPUT_ADDR_SLOT_OFFSET);
        notifyBase_ = myCommInfoBase_ + FLAG1_OFFSET;

        GetTag();
        LoadChannelInfo();
        LoadSubCommRanks();
        HCCL_VM_INFO(
            "[AivUrmaCommBase] Init rank={}, level={}, tag={}, blk={}, subRankSize={}, numBlocks={}, mySubRankIdx={}, "
            "len={}",
            rank_, subCommRankLevel_, tag_, blockIdx_, subCommRankSize_, numBlocks_, mySubCommRankIdx_, len_);
    }

    __aicore__ inline uint64_t GetPeerCommInfoBase(uint32_t peerRank)
    {
        return AivSim::AivKernelExecutor::GetInstance().GetAivCommInfoBuffer(peerRank).addr;
    }

    __aicore__ inline void HeadCounter() {}

    __aicore__ inline void TailCounter() {}

    __aicore__ inline uint64_t ReadPeerOutputAddr(uint32_t peerRank)
    {
        // 值来自 host 预填的输出槽（已含本 rank 的偏移），记录期不依赖地址交换任务先执行。
        auto& executor = AivSim::AivKernelExecutor::GetInstance();
        const uint64_t outputAddr = executor.GetUrmaPeerOutputAddr(peerRank);

        __gm__ uint64_t* srcGM = outputAddrSlotPtr_ + peerRank;
        LocalTensor<uint64_t> tmp = dataBuf_.GetWithOffset<uint64_t>(1, 0);
        // 仿真：读任务不执行，先把宿主登记的地址放进 UB，保持与真机相同的读+屏障+GetValue 流程。
        GlobalTensor<uint64_t> srcGT;
        srcGT.SetGlobalBuffer(srcGM, 1);
        DataCopyGM2UB(tmp, srcGT, 1);
        PipeBarrier<PIPE_ALL>();
        return outputAddr;
    }

    __aicore__ inline void SubmitDataOnBatch(
        uint64_t channel, uint64_t remoteDst, uint64_t localSrc, uint64_t dataLen, bool needNotify, uint64_t notifyAddr,
        uint64_t notifyVal)
    {
        static constexpr struct UrmaWqeEntry DATA_CFG = {.odr = 5, .fence = 1, .se = 0, .cqe = 0, .inlineEn = 0};
        static constexpr struct UrmaWqeEntry LAST_DATA_CFG = {.odr = 6, .fence = 1, .se = 0, .cqe = 1, .inlineEn = 0};

        uint32_t numChunks = (dataLen + WQE_MAX_LEN - 1) / WQE_MAX_LEN;
        for (uint32_t c = 0; c < numChunks; c++) {
            uint64_t offset = (uint64_t)c * WQE_MAX_LEN;
            uint64_t thisLen = (c == numChunks - 1) ? (dataLen - offset) : WQE_MAX_LEN;
            bool isLast = (c == numChunks - 1);

            if (batchCount_ >= BATCH_CAPACITY) {
                hcomm_.BatchCommit(activeBatchHandle_);
                batchCount_ = 0;
            }

            if (batchCount_ == 0) {
                auto batchTensor = hcommBatchBuf_.Get<uint8_t>();
                activeBatchHandle_
                    = hcomm_.MakeBatchHandle(static_cast<ChannelHandle>(channel), batchTensor, BATCH_BUFFER_BYTES);
            }

            if (isLast && needNotify) {
                hcomm_.WriteWithNotifyNbi<LAST_DATA_CFG>(
                    activeBatchHandle_, (GM_ADDR)(remoteDst + offset), (GM_ADDR)(localSrc + offset), (uint32_t)thisLen,
                    (GM_ADDR)notifyAddr, notifyVal);
            } else {
                hcomm_.WriteNbi<DATA_CFG>(
                    activeBatchHandle_, (GM_ADDR)(remoteDst + offset), (GM_ADDR)(localSrc + offset), (uint32_t)thisLen);
            }
            batchCount_++;
        }
    }

    __aicore__ inline void FlushBatch()
    {
        if (batchCount_ > 0) {
            hcomm_.BatchCommit(activeBatchHandle_);
            batchCount_ = 0;
        }
    }

    __aicore__ inline void DrainAllChannels()
    {
        for (uint32_t i = assignedRankStart_; i < assignedRankEnd_; i++) {
            uint32_t peerRank = GetSubCommRank(i);
            if (peerRank == rank_) {
                continue;
            }
            uint32_t chCount = GetChannelsPerRank(peerRank);
            for (uint32_t ch = 0; ch < chCount; ch++) {
                int32_t ret = hcomm_.Drain(static_cast<ChannelHandle>(GetChannelHandle(peerRank, ch)));
                if (ret != 0) {
                    HCCL_VM_ERROR(
                        "[AivUrmaCommBase] Drain failed, rank={}, blk={}, peer={}, ch={}, ret={}", rank_, blockIdx_,
                        peerRank, ch, ret);
                }
            }
        }
    }

    // 仿真：RecvFlag 同时表达"等待"和"消费后清零"（clearAfter）。
    __aicore__ inline void WaitNotify(uint64_t notifySlot, uint32_t expectedVal, bool clearAfter)
    {
        auto& executor = AivSim::AivKernelExecutor::GetInstance();
        // notify 槽 -> 对端 rank：地址就绪槽在数据槽区之前，数据槽按 (peer, ch) 线性排布。
        constexpr uint64_t addrNotifyBytes = MAX_RANK_SIZE * sizeof(uint64_t);
        if (notifySlot < notifyBase_) {
            HCCL_VM_ERROR(
                "[AivUrmaCommBase] notify slot is outside the FLAG1 notify region, rank={}, blk={}, slot=0x{:x}", rank_,
                blockIdx_, notifySlot);
            executor.ReportRecordError("URMA notify slot is outside the notify region");
            return;
        }
        const uint64_t notifyOffset = notifySlot - notifyBase_;
        const uint32_t peerRank
            = (notifyOffset < addrNotifyBytes) ?
                  static_cast<uint32_t>(notifyOffset / sizeof(uint64_t)) :
                  static_cast<uint32_t>((notifyOffset - addrNotifyBytes) / sizeof(uint64_t) / MAX_CHANNELS_PER_RANK);
        AivSim::AivDataSlice flagSlice{};
        if (!ResolveUrmaSlice(notifySlot, URMA_NOTIFY_BYTES, flagSlice)) {
            HCCL_VM_ERROR(
                "[AivUrmaCommBase] invalid notify slot, rank={}, blk={}, slot=0x{:x}", rank_, blockIdx_, notifySlot);
            executor.ReportRecordError("URMA notify slot is not resolvable");
            return;
        }
        auto aiv = executor.GetAivCore(blockIdx_);
        if (aiv == nullptr) {
            HCCL_VM_ERROR("[AivUrmaCommBase] notify wait has no AIV core, rank={}, blk={}", rank_, blockIdx_);
            executor.ReportRecordError("URMA notify wait has no AIV core");
            return;
        }
        // 等待 + 消费合并在一个同步任务上：clearAfter 表示"匹配成功后把该槽写回 0"。
        // 宽度由 flagSlice 的大小（8B）表达，不再单独传宽度。
        aiv->AppendScalar(std::make_shared<AivSim::AivTaskRecvFlag>(
            peerRank, flagSlice, static_cast<AivSim::flag_t>(expectedVal), clearAfter));
        pipe_barrier(PIPE_ALL);
    }

    __aicore__ inline void SendRecvOutputAddr()
    {
        const uint64_t myOutputAddr = output_;

        for (uint32_t i = assignedRankStart_; i < assignedRankEnd_; i++) {
            uint32_t peerRank = GetSubCommRank(i);
            if (peerRank == rank_) {
                continue;
            }
            const uint64_t channel = GetChannelHandle(peerRank, 0);
            const uint64_t peerCommInfoBase = GetPeerCommInfoBase(peerRank);

            const uint64_t peerOutputSlotAddr
                = peerCommInfoBase + AIV_URMA_OUTPUT_ADDR_SLOT_OFFSET + rank_ * sizeof(uint64_t);

            static constexpr struct UrmaWqeEntry ADDR_CFG = {.odr = 5, .fence = 1, .se = 0, .cqe = 1, .inlineEn = 1};
            hcomm_.WriteValueNbi<uint64_t, true, PIPE_S, PIPE_MTE3, ADDR_CFG>(
                static_cast<ChannelHandle>(channel), (GM_ADDR)peerOutputSlotAddr, myOutputAddr);

            const uint64_t peerNotifyAddr = peerCommInfoBase + FLAG1_OFFSET + rank_ * sizeof(uint64_t);
            static constexpr struct UrmaWqeEntry NOTIFY_CFG = {.odr = 6, .fence = 1, .se = 0, .cqe = 1, .inlineEn = 1};
            hcomm_.WriteValueNbi<uint64_t, true, PIPE_S, PIPE_MTE3, NOTIFY_CFG>(
                static_cast<ChannelHandle>(channel), (GM_ADDR)peerNotifyAddr, 1ULL);
        }

        for (uint32_t i = assignedRankStart_; i < assignedRankEnd_; i++) {
            uint32_t peerRank = GetSubCommRank(i);
            if (peerRank == rank_) {
                continue;
            }
            int32_t ret = hcomm_.Drain(static_cast<ChannelHandle>(GetChannelHandle(peerRank, 0)));
            if (ret != 0) {
                HCCL_VM_ERROR(
                    "[AivUrmaCommBase] SendRecvOutputAddr Drain failed, rank={}, blk={}, peer={}, ret={}", rank_,
                    blockIdx_, peerRank, ret);
            }
        }
    }

    __aicore__ inline void LocalCopy(uint64_t dst, uint64_t src, uint64_t len)
    {
        uint64_t offset = 0;
        const uint32_t maxCount = UB_DB_DATA_BATCH_SIZE / sizeof(uint8_t);
        while (offset < len) {
            const uint32_t chunkLen
                = (len - offset > UB_DB_DATA_BATCH_SIZE) ? maxCount : (uint32_t)((len - offset) / sizeof(uint8_t));
            LocalTensor<uint8_t> ubBuf = inOutQue_.AllocTensor<uint8_t>();
            GlobalTensor<uint8_t> srcGT;
            srcGT.SetGlobalBuffer((__gm__ uint8_t*)(src + offset), chunkLen);
            DataCopyGM2UB(ubBuf, srcGT, chunkLen);
            inOutQue_.EnQue(ubBuf);
            LocalTensor<uint8_t> ubOut = inOutQue_.DeQue<uint8_t>();
            GlobalTensor<uint8_t> dstGT;
            dstGT.SetGlobalBuffer((__gm__ uint8_t*)(dst + offset), chunkLen);
            DataCopyUB2GM(dstGT, ubOut, chunkLen);
            inOutQue_.FreeTensor(ubOut);
            offset += chunkLen * sizeof(uint8_t);
        }
    }

    __aicore__ inline void ClearGM(uint64_t dst, uint64_t len)
    {
        const uint64_t emptySrc = myCommInfoBase_ + AIV_FLAG_EMPTY_OFFSET;
        uint64_t offset = 0;
        const uint32_t maxCount = UB_DB_DATA_BATCH_SIZE / sizeof(uint8_t);
        while (offset < len) {
            const uint32_t chunkLen
                = (len - offset > UB_DB_DATA_BATCH_SIZE) ? maxCount : (uint32_t)((len - offset) / sizeof(uint8_t));
            LocalTensor<uint8_t> ubBuf = inOutQue_.AllocTensor<uint8_t>();
            GlobalTensor<uint8_t> srcGT;
            srcGT.SetGlobalBuffer((__gm__ uint8_t*)(emptySrc + offset), chunkLen);
            DataCopyGM2UB(ubBuf, srcGT, chunkLen);
            inOutQue_.EnQue(ubBuf);
            LocalTensor<uint8_t> ubOut = inOutQue_.DeQue<uint8_t>();
            GlobalTensor<uint8_t> dstGT;
            dstGT.SetGlobalBuffer((__gm__ uint8_t*)(dst + offset), chunkLen);
            DataCopyUB2GM(dstGT, ubOut, chunkLen);
            inOutQue_.FreeTensor(ubOut);
            offset += chunkLen * sizeof(uint8_t);
        }
    }

protected:
    AscendC::Hcomm<AscendC::COMM_PROTOCOL_UBC_CTP> hcomm_;
    TPipe pipe_;
    TBuf<> hcommBuf_;
    TBuf<> dataBuf_;
    TBuf<> hcommBatchBuf_;
    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, 1> inOutQue_;
    static constexpr uint32_t HCOMM_INIT_SIZE = 512U;
    static constexpr uint32_t DATA_BUF_SIZE = 512U;
    static constexpr uint32_t BATCH_CAPACITY = 128U;
    static constexpr uint32_t BATCH_BUFFER_BYTES = BATCH_CAPACITY * 64U;
    static constexpr uint64_t WQE_MAX_LEN = 256ULL * 1024 * 1024;
    static constexpr uint64_t URMA_NOTIFY_BYTES = 8ULL;

    uint64_t buffIn_{0};
    uint64_t input_{0};
    uint64_t output_{0};
    uint32_t rank_{0};
    uint32_t sendRecvRemoteRank_{0};
    uint32_t subCommRankSize_{0};
    uint64_t len_{0};
    uint32_t dataType_{0};
    uint32_t reduceOp_{0};
    uint32_t root_{0};
    uint64_t inputSliceStride_{0};
    uint64_t outputSliceStride_{0};
    uint64_t repeatNum_{0};
    uint64_t inputRepeatStride_{0};
    uint64_t outputRepeatStride_{0};
    uint64_t headCountMem_{0};
    uint64_t tailCountMem_{0};
    uint64_t addOneMem_{0};
    uint32_t counterMemSize_{0};
    bool isEnableCounter_{false};
    uint32_t numBlocks_{0};
    uint32_t blockIdx_{0};
    uint32_t tag_{0};
    uint32_t subCommRankLevel_{0};
    uint32_t level0ChannelNumPerRank_{0};

    uint64_t myCommInfoBase_{0};
    __gm__ uint64_t* outputAddrSlotPtr_{nullptr};
    uint64_t notifyBase_{0};
    __gm__ AivUrmaChannelInfo* channelInfoPtr_{nullptr};
    __gm__ uint32_t* subCommRanksPtr_{nullptr};
    uint32_t mySubCommRankIdx_{0};

    uint32_t assignedRankStart_{0};
    uint32_t assignedRankEnd_{0};

    using HcommBatchHandle = AscendC::BatchHandle<AscendC::ChannelHandle>;
    HcommBatchHandle activeBatchHandle_{};
    uint32_t batchCount_{0};

private:
    __aicore__ inline void GetTag()
    {
        if (buffIn_ == 0) {
            AivSim::AivKernelExecutor::GetInstance().ReportRecordError(
                "URMA GetTag requires a mapped communication buffer");
            tag_ = 0;
            return;
        }
        // buffIn_ 保存宿主映射地址。模拟器按核号串行录制，后续核直接读取 0 核写回的新 tag。
        auto* slot = reinterpret_cast<uint8_t*>(buffIn_) + AIV_FLAG_CLEAR_OFFSET;
        std::memcpy(&tag_, slot, sizeof(tag_));
        if (blockIdx_ == 0) {
            tag_ = (tag_ >= TAG_RESET_COUNT) ? TAG_INIT_VALUE : tag_ + 1;
            std::memcpy(slot, &tag_, sizeof(tag_));
        }
    }

    __aicore__ inline bool
    ResolveUrmaSlice(uint64_t addr, uint64_t size, AivSim::AivDataSlice& slice, uint32_t ubBlockId = UINT32_MAX)
    {
        auto& executor = AivSim::AivKernelExecutor::GetInstance();
        slice = executor.ResolveGlobalDataSlice(addr, size, nullptr, static_cast<AivSim::BlockId>(ubBlockId));
        return slice.GetDeviceId() != UINT32_MAX;
    }

    __aicore__ inline void LoadChannelInfo()
    {
        channelInfoPtr_
            = (__gm__ AivUrmaChannelInfo*)AivSim::AivKernelExecutor::GetInstance().GetUrmaChannelInfoCache();
    }

    __aicore__ inline void LoadSubCommRanks()
    {
        subCommRanksPtr_ = (__gm__ uint32_t*)AivSim::AivKernelExecutor::GetInstance().GetUrmaSubCommRanksData();
        mySubCommRankIdx_ = 0;
        bool found = false;
        for (uint32_t i = 0; i < subCommRankSize_; i++) {
            if (subCommRanksPtr_[i] == rank_) {
                mySubCommRankIdx_ = i;
                found = true;
                break;
            }
        }
        HCCL_VM_INFO(
            "[AivUrmaCommBase] LoadSubCommRanks rank={}, level={}, subRankSize={}, found={}, mySubRankIdx={}", rank_,
            subCommRankLevel_, subCommRankSize_, found, mySubCommRankIdx_);
    }

public:
    __aicore__ inline uint32_t GetSubCommRank(uint32_t idx) { return subCommRanksPtr_[idx]; }

    __aicore__ inline uint32_t GetChannelsPerRank(uint32_t peerRank)
    {
        return channelInfoPtr_->channelsPerRank[peerRank];
    }

    __aicore__ inline uint64_t GetChannelHandle(uint32_t peerRank, uint32_t ch)
    {
        return channelInfoPtr_->channelHandle[peerRank * MAX_CHANNELS_PER_RANK + ch];
    }

    __aicore__ inline uint32_t GetPortNum(uint32_t peerRank, uint32_t ch)
    {
        return channelInfoPtr_->portNum[peerRank * MAX_CHANNELS_PER_RANK + ch];
    }
};

#endif // (ASC_DEVKIT_VERSION_NUM >= 90200000) && (HCOMM_VERSION_NUM >= 90200000)

#endif // AIV_URMA_COMM_BASE_H
