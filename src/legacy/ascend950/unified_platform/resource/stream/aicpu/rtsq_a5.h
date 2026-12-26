/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef HCCLV2_RTSQ_A5_H
#define HCCLV2_RTSQ_A5_H
#include "rtsq_base.h"
#include "sqe_v82.h"
#include "log.h"
#include "dfx/res_pub.h"
#include "hcomm_res_defs.h"
#include <chrono>
#include <vector>

namespace hccl {
class AicpuTsThread;
}

namespace Hccl {

struct DbSendSlotMeta {
    UbTransportLiteImpl* transport{nullptr}; // 所属的transport
    u32 wrapSlotIdx{0}; // 绝对槽位号, 在[0, baseSqHeadMaxSize_)回绕, 对其sqDepth_取模就是真实槽位
    u16 seqIdx{0}; // 每个transport的DbSendSlotMeta都用seqIdx编序，用来保持在本transport里面顺序更新ci
    u16 piValue{0}; // 携带的pi信息
};

class RtsqA5 : public RtsqBase {
public:
    RtsqA5(u32 devPhyId, u32 streamId, u32 sqId);

    RtsqA5(u32 devPhyId, u32 streamId, u32 sqId, bool launchFlag);

    void Reset(bool reset) override;

    void LaunchTask() override;

    void TryLaunchTask() override;

    void NotifyWait(u32 notifyId) override;

    void NotifyWait(u32 notifyId, u32 timeout);

    void NotifyRecordLoc(u32 notifyId) override;

    void Cnt1toNNotifyWait(u32 notifyId, u32 value) override;

    void Cnt1toNNotifyRecord(u32 notifyId, u32 value) override;

    void CntNto1NotifyWait(u32 notifyId, u32 value) override;

    void CntNto1NotifyRecord(u32 notifyId, u32 value) override;

    void SdmaCopy(u64 srcAddr, u64 dstAddr, u32 size, u32 partId) override;

    void SdmaReduce(u64 srcAddr, u64 dstAddr, u32 size, u32 partId, const ReduceIn& reduceIn) override;

    void P2PWriteValue(u64 remoteAddr, u32 writeValue) override;

    void UbDbSend(const UbJettyLiteId& jettyLiteId, u16 piValue, u16 seqIdx, UbTransportLiteImpl* transport) override;

    void RdmaDbSend(const uint64_t& dbAddr, const uint64_t& dbValue) override;

    void UbDirectSend(const UbJettyLiteId& jettyLiteId, u32 dwqeSize, const u8* wqe) override
    {
        // 构造UBDMA的command，这个里面，SQE可能占用 128Byte 或者 192Byte
        (void)jettyLiteId;
        (void)dwqeSize;
        (void)wqe;
    }

    void UbWriteValue(u64 dbAddr, u32 piValue) override
    {
        (void)dbAddr;
        (void)piValue;
    }

    bool IsRtsqQueueSpaceSufficient() override;

    HcclResult CCoreNotifyWait(u64 waitAddr, u64 curTurnCntAddr, bool last) override;

    HcclResult CCoreNotifyRecord(u64 recordAddr, u64 curTurnCntAddr) override;

    HcclResult SetPreStreamSyncReady() override;

    HcclResult SetPreStreamSyncFin() override;

    bool GetPreStreamSyncStatus() override;

    HcclResult GetLastStreamIdAndTaskId(uint16_t& streamId, uint16_t& taskId) const override;

    // 用于aicpu task cache
    uint32_t GetPendingSqeCnt() const override { return pendingSqeCnt_; }

    inline HcclResult SetAicpuTsThreadPtr(hccl::AicpuTsThread* threadPtr)
    {
        CHK_PTR_NULL(threadPtr);
        aicpuTsThreadPtr_ = threadPtr;
        return HCCL_SUCCESS;
    }

    // 共享 HcommThreadEntity 实体地址(等同 ThreadHandle，非 compatThreadHandle)，用于把完成头定向通知到
    // 注册了该线程的消费者；未绑定(如 Notify-only/假流线程)时保持 0，Invoke 未注册即 no-op。
    inline void SetThreadHandle(ThreadHandle thread) { threadHandle_ = thread; }
    inline ThreadHandle GetThreadHandle() const { return threadHandle_; }

    // 取 tail，即发送队列下一个待写入的位置。
    // 读的是 hcomm 与 asc-comm 共用的那块内存（SetSqTailShared 传入的指针），两边都会更新，读到的总是最新值。
    inline u32 GetSharedTail() const { return (sqTailShared_ != nullptr) ? *sqTailShared_ : RtsqBase::GetTail(); }
    // 绑定共享槽后 SetTail 只写共享槽，不更新基类镜像 sqTail_。若以 RtsqA5 具体类型调用继承来的
    // GetTail() 会读到不随共享槽推进的旧值，故在此禁用；经 RtsqBase* 调用的既有路径不受影响。
    u32 GetTail() const = delete;
    inline void SetTail(u32 v)
    {
        if (sqTailShared_ != nullptr) {
            *sqTailShared_ = v;
        } else {
            sqTail_ = v;
        }
    }
    inline void SetSqTailShared(uint32_t* p)
    {
        sqTailShared_ = p;
        HCCL_INFO("RtsqA5: SQ_TAIL_DIRECT bind slot[%p]", static_cast<void*>(p));
    }

    void SetTaskIdShared(uint32_t* next, uint32_t* end)
    {
        taskIdSharedNext_ = next;
        taskIdSharedEnd_ = end;
        HCCL_INFO(
            "RtsqA5: TASK_ID_DIRECT bind range[%p, %p)", static_cast<void*>(taskIdSharedNext_),
            static_cast<void*>(taskIdSharedEnd_));
    }

    inline void SetSqTailTotalShared(uint32_t* sqTailTotal)
    {
        // 实体由控制面零初始化：只在首次绑定且实体值为 0 时把当前累计 tail 搬运过去。
        const uint32_t carried = GetSqTailTotal();
        sqTailTotalShared_ = sqTailTotal;
        if (sqTailTotal != nullptr && *sqTailTotal == 0 && carried != 0 && carried != UINT32_MAX) {
            *sqTailTotal = carried;
        }
        HCCL_INFO(
            "RtsqA5: SQ_TAIL_TOTAL_DIRECT bind tail[%p] carried[%u]", static_cast<void*>(sqTailTotalShared_), carried);
    }
    uint32_t GetSqTailTotal() const { return (sqTailTotalShared_ != nullptr) ? *sqTailTotalShared_ : sqTailTotal_; }
    void StoreSqTailTotal(uint32_t value)
    {
        if (sqTailTotalShared_ != nullptr) {
            *sqTailTotalShared_ = value;
        } else {
            sqTailTotal_ = value;
        }
    }
    inline void UpdateTaskId()
    {
        if (taskIdSharedNext_ != nullptr) {
            taskId_ = *taskIdSharedNext_;
            taskIdEnd_ = *taskIdSharedEnd_;
        }
    }
    inline void IncreaseTaskId()
    {
        if (taskIdSharedNext_ != nullptr) {
            ++taskId_;
            *taskIdSharedNext_ = taskId_;
        } else {
            SetTaskIdBySqeId();
        }
    }
    u32 CurrentTaskId();

    inline HcclResult SetNeedCacheTaskCallback(std::function<bool()> callback)
    {
        CHK_PTR_NULL(callback);
        needCacheTaskCallback_ = callback;
        return HCCL_SUCCESS;
    }

    inline HcclResult SetAddSqeArrayCallback(std::function<HcclResult(
                                                 Hccl::RtsqA5*, hccl::AicpuTsThread*, uint64_t, const uint8_t*,
                                                 const uint32_t, const u64*, const u8*, const u8*)>
                                                 callback)
    {
        CHK_PTR_NULL(callback);
        addSqeArrayCallback_ = callback;
        return HCCL_SUCCESS;
    }

    void RefreshSqeHeaderTaskField(Rt91095StarsSqeHeader* sqeHeaderPtr);

    HcclResult LaunchNewTask(uint8_t* sqeArray, uint32_t sqeCount);

    u64 GetSqeAddr() const override;

    void SetCurrentTransportContext(u64 channelHandle, u8 linkType, u8 transportType) override;

    HcclResult RecordDbSendSlot(UbTransportLiteImpl* transport, u32 dbSqeIdx, u16 seqIdx, u16 piValue);
    // 内部互斥锁串行化同一实例的 PollCompletion，允许数据面与后台线程并发调用
    void PollCompletion() override;

private:
    u32 pendingSqeCnt_{0};

    u32 sqFullTimeout_ = RTSQ_FULL_TIMEOUT_DEFAULT;

    std::chrono::steady_clock::time_point lastPrintTime_{}; // MakeSureAvailableSpace循环日志限流

    bool isPreStreamSync = false;

    bool launchFlag_ = false;

    u64 lastSqeAddr_{0};

    u8 locBuf[RTSQ_SQE_SIZE * PER_LAUNCH_SQE_CNT]{0};

    u64 pendingSqeTransports_[PER_LAUNCH_SQE_CNT]{DFX_INVALID_U64};
    u8 pendingSqeLinkTypes_[PER_LAUNCH_SQE_CNT]{0};
    u8 pendingSqeTransportTypes_[PER_LAUNCH_SQE_CNT]{0};
    u64 currentTransport_{DFX_INVALID_U64};
    u8 currentLinkType_{0};
    u8 currentTransportType_{static_cast<u8>(DfxTransportType::DFX_TRANSPORT_TYPE_LOCAL)};

    std::function<bool()> needCacheTaskCallback_{nullptr};
    std::function<HcclResult(
        Hccl::RtsqA5*, hccl::AicpuTsThread*, uint64_t, const uint8_t*, const uint32_t, const u64*, const u8*,
        const u8*)>
        addSqeArrayCallback_{nullptr};
    hccl::AicpuTsThread* aicpuTsThreadPtr_{nullptr};
    ThreadHandle threadHandle_{0}; // 共享 HcommThreadEntity 实体地址，绑定后只读
    uint32_t* sqTailShared_{nullptr};
    uint32_t* sqTailTotalShared_{nullptr};
    uint32_t* taskIdSharedNext_{nullptr};
    uint32_t* taskIdSharedEnd_{nullptr};

    u8* GetCurrSqeBuffer();

    void RefreshInfo();

    void RecordCCoreDfxTask(bool isWait) const;

    HcclResult CopySqeBufToSq(u8* sqeBuf) const;

    HcclResult MakeSureAvailableSpace();

    u32 GetTailToHeadDist() const;

    void RefreshSqHead();

    u32 DeriveUnwrappedSqHead() const;

    u32 WrapAdd(u32 value, u32 step) const;

    void UpdateSqTailTotal();

    HcclResult CheckLaunchTaskStatus(
        const std::chrono::steady_clock::time_point& startTime, const std::chrono::steady_clock::time_point& curTime,
        const char* waitReason);

    void PreLaunchSqeForCache(bool& needCacheTask);

    void PostLaunchSqeForCache();

    void InitSendTrackingState();

    u32 dbSendDepth_{0}; // dbSendSlots_的长度
    u32 dbSendHead_{0};  // dbSendSlots_的消费者指针
    u32 dbSendTail_{0};  // dbSendSlots_的生产者指针
    std::vector<DbSendSlotMeta> dbSendSlots_;

    u32 baseSqHeadMaxSize_{0}; // sqDepth_整数倍的一个很大的值,具体数值看它赋值的地方
    u32 lastHead_{0};   // PollCompletion推进,保存上次ci推进到的绝对槽位号,baseSqHeadMaxSize_内回绕
    u32 baseSqHead_{0}; // 数据面写,调用QuerySqHead()后计算相对上次推进的值，累加到此变量;
                        // 仅作 InitSendTrackingState 的账本种子与 RefreshSqHead 解回绕基准。
    u32 anchorLagPrintCnt_{0}; // 记录打印日志次数, 防止PollCompletion周期调用刷屏
    u32 sqTailTotal_{0};       // 未绑定 Entity 指针时的本地累计 tail（与主线私有字段一致）
    std::vector<std::pair<u16, u16>> pollSnapshot_; // (seqIdx, piValue)，复用避免每次PollCompletion栈上分配
};

} // namespace Hccl

#endif
