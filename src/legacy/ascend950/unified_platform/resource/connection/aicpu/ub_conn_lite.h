/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef HCCLV2_UB_CONN_LITE_H_
#define HCCLV2_UB_CONN_LITE_H_

#include "data_type.h"
#include "reduce_op.h"
#include "rma_buf_slice_lite.h"
#include "rmt_rma_buf_slice_lite.h"
#include "rma_conn_lite.h"
#include "udma_data_struct.h"
#include "kernel_param_lite.h"
#include "stream_lite.h"
#include <algorithm>
#include <utility>

namespace Hccl {

enum class SlicePosition { ONLY = 0, FIRST = 1, MIDDLE = 2, LAST = 3 };
struct UbConnLiteParam {
    u32 dieId;
    u32 funcId;
    u32 jettyId;

    u64 dbAddr;
    u64 sqVa;
    u32 sqDepth;
    u32 tpn;
    bool dwqeCacheLocked;
    u32 jfcPollMode; // 0代表STARS POLL， 1代表软件Poll
    u64 sqCiAddr;    // 预留给 软件poll CQ 的Jetty使用

    Eid rmtEid;
    Eid locEid;
    uint64_t jettyHandle{0};

    u32 maxReadSize;
    u32 maxWriteSize;

    UbConnLiteParam(std::vector<char>& uniqueId);

    std::string Describe() const;
};

class UbConnLite : public RmaConnLite {
public:
    UbConnLite(const UbJettyLiteId& id, const UbJettyLiteAttr& attr, const Eid& rmtInfo);

    explicit UbConnLite(const UbConnLiteParam& liteParam);

    // piSlot_/ciSlot_ 默认指向本对象成员，拷贝或移动会使指针指向源对象，故禁止
    UbConnLite(const UbConnLite&) = delete;
    UbConnLite& operator=(const UbConnLite&) = delete;
    UbConnLite(UbConnLite&&) = delete;
    UbConnLite& operator=(UbConnLite&&) = delete;

    std::string Describe() final;

    HcclResult FillCommSqe(
        UdmaSqeCommon* sqe, const RmtRmaBufSliceLite& rmt, const SqeConfigLite& cfg, u32 opCode,
        SlicePosition slicePos = SlicePosition::ONLY);

    HcclResult Read(
        const RmaBufSliceLite& loc, const RmtRmaBufSliceLite& rmt, const SqeConfigLite& cfg, const StreamLite& stream,
        ConnLiteOperationOut& out) override;

    HcclResult ReadReduce(
        ReduceIn reduceIn, const RmaBufSliceLite& loc, const RmtRmaBufSliceLite& rmt, const StreamLite& stream,
        const SqeConfigLite& cfg, ConnLiteOperationOut& out) override;

    HcclResult Write(
        const RmaBufSliceLite& loc, const RmtRmaBufSliceLite& rmt, const SqeConfigLite& cfg, const StreamLite& stream,
        ConnLiteOperationOut& out) override;

    HcclResult InlineWrite(
        const u8* data, u16 size, const RmtRmaBufSliceLite& rmt, const SqeConfigLite& cfg, const StreamLite& stream,
        ConnLiteOperationOut& out) override;

    HcclResult WriteReduce(
        DataType dataType, ReduceOp reduceOp, const RmaBufSliceLite& loc, const StreamLite& stream,
        const RmtRmaBufSliceLite& rmt, const SqeConfigLite& cfg, ConnLiteOperationOut& out) override;

    void FillNotifySqe(struct UdmaSqeNotify* sqe, const RmtRmaBufSliceLite& notify, u64 notifyData) const;
    void FillLocalSgeSqe(UdmaNormalSge* sqe, const RmaBufSliceLite& loc) const;

    HcclResult WriteWithNotify(
        const RmaBufSliceLite& loc, const RmtRmaBufSliceLite& rmt, const SqeConfigLite& cfg, ConnLiteOperationOut& out,
        const RmtRmaBufSliceLite& notify, const StreamLite& stream, u64 notifyData) override;

    HcclResult WriteReduceWithNotify(
        DataType dataType, ReduceOp reduceOp, const RmaBufSliceLite& loc, const RmtRmaBufSliceLite& rmt,
        const SqeConfigLite& cfg, const StreamLite& stream, ConnLiteOperationOut& out, const RmtRmaBufSliceLite& notify,
        u64 notifyData) override;

    void CustomizeSqeByOneSidedComm(UdmaSqeCommon* sqe, bool isLastWqe) const;

    HcclResult FillBatchOneWqe(
        const RmaBufSliceLite& loc, const RmtRmaBufSliceLite& rmt, const SqeConfigLite& cfg, bool isLastWqe, u32 opCode,
        const StreamLite& stream);

    void BatchProcessOneSlice(
        const RmaBufSliceLite& loc, const RmtRmaBufSliceLite& rmt, const SqeConfigLite& cfg, u32 maxSliceSize,
        bool isLastSlice, u32 opCode, const StreamLite& stream);

    void BatchCommDataProcess(
        const vector<RmaBufSliceLite>& loc, const vector<RmtRmaBufSliceLite>& rmt, const SqeConfigLite& cfg,
        u32 maxSliceSize, u32 opCode, const StreamLite& stream);

    void BatchOneSidedRead(
        const vector<RmaBufSliceLite>& loc, const vector<RmtRmaBufSliceLite>& rmt, const SqeConfigLite& cfg,
        const StreamLite& stream, ConnLiteOperationOut& out) override;
    void BatchOneSidedWrite(
        const vector<RmaBufSliceLite>& loc, const vector<RmtRmaBufSliceLite>& rmt, const SqeConfigLite& cfg,
        const StreamLite& stream, ConnLiteOperationOut& out) override;

    // 用于aicpu task cache或者WQE打印
    inline HcclResult EnableWqeTasks()
    {
        isTrackWqeTasks_ = true;
        wqeTasks_.clear();
        return HCCL_SUCCESS;
    }
    inline HcclResult DisableWqeTasks()
    {
        isTrackWqeTasks_ = false;
        wqeTasks_.clear();
        return HCCL_SUCCESS;
    }
    inline const std::vector<WqeTask>& GetWqeTasks() const { return wqeTasks_; }

    // 用于aicpu task cache下发刷新后的WQE
    HcclResult LaunchOneWqe(UdmaSqeWrite* sqe, UdmaSqOpcode opCode);
    HcclResult LaunchOneWqeWithNotify(UdmaSqeWriteWithNotify* sqe, u32 opCode);

    // 用于aicpu task cache更新DbSqe
    uint16_t GetPiAndIncrementSeq(u16& seq)
    {
        seq = dbSendSeq_++;
        return GetPi();
    }

    inline HcclResult SetSqPiCi(uint32_t* pi, uint32_t* ci)
    {
        if (UNLIKELY(pi == nullptr || ci == nullptr)) {
            HCCL_ERROR("[UbConnLite::%s] pi or ci is null, pi[%p], ci[%p]", __func__, pi, ci);
            return HCCL_E_PTR;
        }
        // 绑定即重锚：把实体槽位归零，与本次 jetty 的消费起点对齐。
        // 快恢/复用场景下实体 ubJfs.sqHead/sqTail 可能携带上一段生命周期的残留值
        // （WQE 环形落位与 doorbell 值都由 pi 推导，残留会导致硬件消费到垃圾 WQE，
        // CQE error 262402）。正常建链时实体本就是零值，此清零为无操作。
        piSlot_ = pi;
        ciSlot_ = ci;
        *piSlot_ = 0;
        *ciSlot_ = 0;
        return HCCL_SUCCESS;
    }

    // 背景线程调用：批量存入完成的(seqIdx, piValue)，按seqIdx顺序推进ci
    inline void UpdateCi(const std::pair<u16, u16>* slots, size_t count) override
    {
        u16 seqIdx = dbDoneSeq_;
        u16 lastCi = GetCi();

        // Phase 1: slots头部大概率从dbDoneSeq_开始连续，直接消费
        size_t i = 0;
        for (; i < count; i++) {
            if (slots[i].first != seqIdx) {
                break;
            }
            lastCi = slots[i].second;
            seqIdx++;
        }

        // Phase 2: 剩余乱序slot暂存到outOfOrderCis_
        for (; i < count; i++) {
            outOfOrderCis_.emplace_back(slots[i].first, slots[i].second);
        }

        // Phase 3: 从outOfOrderCis_中找连续的seqIdx消费出队
        while (!outOfOrderCis_.empty()) {
            auto it
                = std::find_if(outOfOrderCis_.begin(), outOfOrderCis_.end(), [seqIdx](const std::pair<u16, u16>& p) {
                      return p.first == seqIdx;
                  });
            if (it == outOfOrderCis_.end()) {
                break;
            }
            lastCi = it->second;
            seqIdx++;
            *it = std::move(outOfOrderCis_.back());
            outOfOrderCis_.pop_back();
        }

        dbDoneSeq_ = seqIdx;
        SetCi(lastCi);
    }

    inline bool CheckOverflow(u32 wqeCount) const { return (static_cast<u32>(GetInflight()) + wqeCount) > sqDepth_; }

    HcclResult MakeSureAvailableSpace(u32 wqeCount) const;

    // 单次传输拆 slice 的粒度上限（经连接协商，默认 256MiB，可被设备侧 SetMaxReadSize/SetMaxWriteSize 覆盖）
    inline u32 GetMaxReadSize() const { return maxReadSize; }
    inline u32 GetMaxWriteSize() const { return maxWriteSize; }

    // 切片上限按数据元素大小向下对齐：reduce 类必须保证每片是数据类型的整数倍。
    // dataTypeSize 为 0/1 时不对齐（非 reduce 类型传 0）。ProcessSlices/ProcessSlicesWithNotify 与
    // WQEBB 预算 GetDescWqeCount 共用本规则，避免预算与实际下发两套算法漂移。
    static inline u32 AlignSliceSize(u32 maxSliceSize, u32 dataTypeSize)
    {
        if (dataTypeSize <= 1) {
            return maxSliceSize;
        }
        return maxSliceSize / dataTypeSize * dataTypeSize;
    }

    // 按切片大小计算数据展开的 WQE 个数（每片 1 个普通 WQE），是 WQEBB 计数的唯一入口
    static inline u64 CalcSliceNum(u64 bufSize, u64 sliceSize)
    {
        if (sliceSize == 0) {
            return 0;
        }
        return bufSize / sliceSize + ((bufSize % sliceSize) != 0 ? 1U : 0U);
    }

private:
    inline u16 GetPi() const { return static_cast<u16>(*piSlot_); }
    inline u16 GetCi() const { return static_cast<u16>(*ciSlot_); }
    // 写设备可见的 pi/ci 共享账本槽：修改的是指针目标，成员本身不变，故可 const
    inline void SetPi(u16 v) const { *piSlot_ = v; }
    inline void SetCi(u16 v) const { *ciSlot_ = v; }

    // 未绑定时使用本实例自有槽位，避免多个实例共用同一默认槽而互相改写 pi/ci
    uint32_t piSlotStorage_{0};
    uint32_t ciSlotStorage_{0};
    uint32_t* piSlot_{&piSlotStorage_};
    uint32_t* ciSlot_{&ciSlotStorage_};
    u32 piDetourCount{0};
    u32 ciDetourCount{0};
    u32 maxReadSize{0};
    u32 maxWriteSize{0};
    // outOfOrderCis_/dbDoneSeq_仅背景线程访问
    std::vector<std::pair<u16, u16>> outOfOrderCis_; // (seqIdx, piValue)
    HcclResult ProcessSlices(
        const RmaBufSliceLite& loc, const RmtRmaBufSliceLite& rmt, u32 maxSliceSize,
        std::function<HcclResult(const RmaBufSliceLite&, const RmtRmaBufSliceLite&, SlicePosition)> processOneSlice,
        DataType dataType = DataType::INVALID) const;
    HcclResult ProcessSlicesWithNotify(
        const RmaBufSliceLite& loc, const RmtRmaBufSliceLite& rmt, u32 maxSliceSize,
        std::function<HcclResult(const RmaBufSliceLite&, const RmtRmaBufSliceLite&, SlicePosition)> processOneSlice,
        std::function<HcclResult(const RmaBufSliceLite&, const RmtRmaBufSliceLite&, SlicePosition)>
            processOneSliceWithNotify,
        DataType dataType = DataType::INVALID) const;
    inline HcclResult ProcessOneWqe(UdmaSqeWrite* sqe, UdmaSqOpcode opCode, const StreamLite& stream)
    {
        (void)stream;
        return LaunchOneWqe(sqe, opCode);
    }
    HcclResult FillOneWqeWithNotify(
        const RmaBufSliceLite& loc, const RmtRmaBufSliceLite& rmt, const SqeConfigLite& cfg,
        UdmaSqeWriteWithNotify* sqe, const RmtRmaBufSliceLite& notify, u64 notifyData, u32 opCode,
        SlicePosition slicePos);
    inline HcclResult ProcessOneWqeWithNotify(UdmaSqeWriteWithNotify* sqe, u32 opCode, const StreamLite& stream)
    {
        (void)stream;
        return LaunchOneWqeWithNotify(sqe, opCode);
    }
    HcclResult
    FillCommSqeReduceInfo(UdmaSqeCommon& sqeComm, ReduceOp reduceOp, DataType dataType, u32 udfType = 0) const;
    HcclResult FillOneSqeWrite(
        const RmaBufSliceLite& loc, const RmtRmaBufSliceLite& rmt, const SqeConfigLite& cfg, UdmaSqeWrite* sqe,
        UdmaSqOpcode opCode, SlicePosition slicePos);
    HcclResult MemorySetAndCopy(u8* va, u32 destSize, const void* sqe, u32 srcSize) const;

    // 用于aicpu task cache或者WQE打印
    bool isTrackWqeTasks_{false};
    std::vector<WqeTask> wqeTasks_;
    inline void UpdateWqeTasks(UdmaSqeWrite& sqe)
    {
        if (isTrackWqeTasks_) {
            wqeTasks_.emplace_back(sqe);
        }
    }
    inline void UpdateWqeTasks(UdmaSqeWriteWithNotify& sqe)
    {
        if (isTrackWqeTasks_) {
            wqeTasks_.emplace_back(sqe);
        }
    }

    inline u16 GetInflight() const { return GetPi() - GetCi(); }
};
} // namespace Hccl

#endif // HCCLV2_UB_CONN_LITE_H_
