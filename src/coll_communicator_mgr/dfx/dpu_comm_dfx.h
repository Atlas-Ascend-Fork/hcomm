/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef DPU_COMM_DFX_H
#define DPU_COMM_DFX_H

#include <memory>
#include <unordered_map>
#include <mutex>
#include <array>
#include <atomic>
#include <functional>
#include "hccl_common.h"
#include "common.h"
#include "task_param.h"
#include "task_info.h"
#include "dfx/task_dfx_reporter_pub.h"

namespace hccl {

class DpuCommDfx {
public:
    using EnqueueTaskFunc = std::function<HcclResult(
        u32 streamId, u32 taskId, const Hccl::TaskParam& taskParam, u64 handle,
        std::shared_ptr<Hccl::DfxOpInfo> opInfo)>;
    using GetCurrDfxOpInfoFunc = std::function<std::shared_ptr<Hccl::DfxOpInfo>()>;

    DpuCommDfx();
    ~DpuCommDfx();

    void
    Init(u32 deviceId, const std::string& commTag, EnqueueTaskFunc enqueueFunc, GetCurrDfxOpInfoFunc getCurrOpInfoFunc);

    HcclResult AddDpuTaskInfoCallback(const Hccl::TaskParam& taskParam, u64 handle);
    HcclResult AddDpuTaskInfoCallback(const Hccl::TaskParam& taskParam, u64 handle, const TaskDfxCtx& ctx);
    std::function<HcclResult(const Hccl::TaskParam&, u64)> GetDpuCallback() const { return dpuCallback_; }
    void SetDpuStreamId(u32 dpuStreamId);
    void InitPendingWriteInfo(u64 handle);
    void SetDpuTaskOpInfo(std::shared_ptr<Hccl::DfxOpInfo> dfxOpInfo);
    bool IsDpuOpInfoEnabled() const { return dpuOpInfoEnabled_.load(std::memory_order_relaxed); }
    // 镜像任务是否有消费者：task exception 与 profiling 都关时不必上报
    static bool IsTaskReportEnabled();
    // 任务号按本通信域自增：多个通信域共用一张表会互相串号
    u32 GetTaskId(u32 streamId);

    struct DpuTaskInfoEntry {
        u32 taskId{0};
        u32 streamId{0};
    };
    const DpuTaskInfoEntry& GetDpuTaskInfo() const { return dpuTaskInfo_; }
    u32 GetChannelDfxIdBase() const { return channelDfxIdBase_; }
    // channel handle 映射的 DFX stream id，分配时与 DPU 线程 runtime stream id 不重复；未注册返回
    // TASK_DFX_INVALID_STREAM_ID
    u32 GetChannelDfxId(u64 handle);
    // 转为上报 stream id，不在本域 DFX 基址范围内的原样返回
    u32 GetReportDfxId(u32 streamId) const
    {
        if (streamId < channelDfxIdBase_ || streamId >= channelDfxIdBase_ + CHANNEL_DFX_ID_RANGE) {
            return streamId;
        }
        return streamId - channelDfxIdBase_;
    }

private:
    struct TaskIdentity {
        u32 streamId{0};
        u32 taskId{0};
    };
    bool GetExecutingTaskInfo(TaskDfxCtx& ctx) const;
    // legacy 分配：channel 任务取 DFX 映射的 stream id，其余落 DPU 的 runtime stream id
    TaskIdentity AllocLegacyIdentity(Hccl::TaskParamType taskType, u64 handle);
    // queue 模式channel任务stream id为映射id，task id由SQ分配
    TaskIdentity ResolveChannelIdentity(Hccl::TaskParamType taskType, u64 handle, const TaskDfxCtx& ctx);
    // 调用方须持有 channelDfxIdMutex_
    u32 AllocChannelDfxIdLocked();
    struct CacheWriteResult {
        std::shared_ptr<Hccl::TaskParam> failedTaskParam;
        std::shared_ptr<Hccl::TaskParam> cachedTaskParam;
        u64 cachedTotalSize{0};
        u64 cachedTotalSizeLog{0};
        u64 failTime{0};
        u32 cachedLastTaskId{0};
        u32 cachedCount{0};
        bool cached{false};
        bool needFlushCached{false};
        bool needEnqueueFailed{false};
        bool cachedLastTaskIdValid{false};
    };
    bool HandleWriteCache(
        const Hccl::TaskParam& taskParam, u64 handle, std::shared_ptr<Hccl::DfxOpInfo> dpuOpInfo,
        const TaskDfxCtx& ctx);
    void CacheWrite(const Hccl::TaskParam& taskParam, u64 handle, CacheWriteResult& result, const TaskDfxCtx& ctx);
    HcclResult EnqueueWriteFailed(
        u64 handle, std::shared_ptr<Hccl::DfxOpInfo> dpuOpInfo, const CacheWriteResult& result, const TaskDfxCtx& ctx);
    HcclResult HandleFenceOrDrain(
        const Hccl::TaskParam& taskParam, u64 handle, std::shared_ptr<Hccl::DfxOpInfo> dpuOpInfo,
        const TaskDfxCtx& ctx);
    std::shared_ptr<Hccl::DfxOpInfo> GetDpuTaskOpInfo();
    std::shared_ptr<Hccl::DfxOpInfo> GetDpuTaskOpInfo(u32 opIndex);
    u32 ResolveAicpuTaskId(const TaskDfxCtx& ctx) const;

    EnqueueTaskFunc enqueueTaskFunc_{};
    GetCurrDfxOpInfoFunc getCurrDfxOpInfoFunc_{};
    u32 deviceId_{0};
    std::string commTag_{};

    struct PendingWriteInfo {
        std::shared_ptr<Hccl::TaskParam> taskParam;
        u64 totalSize{0};
        u32 count{0};
        u32 lastTaskId{0};
        bool valid{false};
        bool lastTaskIdValid{false};
    };
    std::unordered_map<u64, PendingWriteInfo> pendingWriteInfos_;
    std::unordered_map<u64, u32> channelDfxIdMap_;
    mutable std::mutex pendingWriteMutex_;
    mutable std::mutex channelDfxIdMutex_;
    static constexpr u32 CHANNEL_DFX_ID_BASE = 0x80000000;
    static constexpr u32 CHANNEL_DFX_ID_RANGE = 0x1000;
    u32 channelDfxIdBase_{CHANNEL_DFX_ID_BASE};
    u32 nextChannelDfxId_{channelDfxIdBase_};
    DpuTaskInfoEntry dpuTaskInfo_{};
    u32 dpuStreamId_{0}; // DPU 的 runtime stream id
    std::function<HcclResult(const Hccl::TaskParam&, u64)> dpuCallback_{};
    static constexpr u32 DPU_OP_INFO_RING_CAPACITY = 4096;
    std::array<std::shared_ptr<Hccl::DfxOpInfo>, DPU_OP_INFO_RING_CAPACITY> opInfoRing_{};
    std::mutex opInfoRingMutex_;
    std::atomic<bool> dpuOpInfoEnabled_{false};
    std::mutex taskIdMutex_;
    std::unordered_map<u32, u32> streamIdToTaskId_;
    // DFX 按通信域映射 stream id 的基址，各通信域的上报 stream id 不重复
    static std::atomic<u32> g_nextChannelDfxIdBase;
};

} // namespace hccl

#endif
