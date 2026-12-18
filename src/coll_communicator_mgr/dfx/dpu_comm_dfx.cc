/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "dpu_comm_dfx.h"
#include "dfx/prof_utils_pub.h"
#include "coll_comm_mgr.h"
#include "dfx/channel_profiling_adpt_pub.h"
#include "cpu_thread.h"
#include "config/env_config.h"
#include "env_config/env_config_v2.h"
#include "dfx/dfx_profiling_handler_pub.h"

namespace hccl {

std::atomic<u32> DpuCommDfx::g_nextChannelDfxIdBase{DpuCommDfx::CHANNEL_DFX_ID_BASE};

DpuCommDfx::DpuCommDfx() {}

DpuCommDfx::~DpuCommDfx() { dpuCallback_ = nullptr; }

void DpuCommDfx::Init(
    u32 deviceId, const std::string& commTag, EnqueueTaskFunc enqueueFunc, GetCurrDfxOpInfoFunc getCurrOpInfoFunc)
{
    deviceId_ = deviceId;
    commTag_ = commTag;
    enqueueTaskFunc_ = std::move(enqueueFunc);
    getCurrDfxOpInfoFunc_ = std::move(getCurrOpInfoFunc);
    channelDfxIdBase_ = g_nextChannelDfxIdBase.fetch_add(CHANNEL_DFX_ID_RANGE, std::memory_order_relaxed);
    nextChannelDfxId_ = channelDfxIdBase_;
    dpuCallback_ = [this](const Hccl::TaskParam& taskParam, u64 handle) {
        return this->AddDpuTaskInfoCallback(taskParam, handle);
    };
}

bool DpuCommDfx::GetExecutingTaskInfo(TaskDfxCtx& ctx) const
{
    std::shared_ptr<CpuThread> cpuThread;
    if (CollCommMgr::GetInstance().GetCpuThread(commTag_, cpuThread) != HCCL_SUCCESS || cpuThread == nullptr) {
        return false;
    }
    const CpuTaskPipe* pipe = cpuThread->GetTaskPipe();
    if (pipe == nullptr) {
        return false;
    }
    if (!pipe->GetDfxCurrTask(ctx.streamId, ctx.taskId)) {
        return false;
    }
    (void)pipe->GetDfxCurrOpIndex(ctx.opIndex);
    ctx.aicpuTaskId = pipe->GetDfxCurrAicpuTaskId();
    return true;
}

HcclResult DpuCommDfx::AddDpuTaskInfoCallback(const Hccl::TaskParam& taskParam, u64 handle)
{
    TaskDfxCtx ctx{};
    ctx.valid = GetExecutingTaskInfo(ctx);
    return AddDpuTaskInfoCallback(taskParam, handle, ctx);
}

HcclResult DpuCommDfx::AddDpuTaskInfoCallback(const Hccl::TaskParam& taskParam, u64 handle, const TaskDfxCtx& ctx)
{
    auto dpuOpInfo
        = (ctx.valid && ctx.opIndex != TASK_DFX_OP_INDEX_INVALID) ? GetDpuTaskOpInfo(ctx.opIndex) : GetDpuTaskOpInfo();
    if (taskParam.taskType == Hccl::TaskParamType::TASK_DPU_WRITE_WITH_NOTIFY
        || taskParam.taskType == Hccl::TaskParamType::TASK_DPU_WRITE
        || taskParam.taskType == Hccl::TaskParamType::TASK_DPU_WRITE_REDUCE_WITH_NOTIFY) {
        if (HandleWriteCache(taskParam, handle, dpuOpInfo, ctx)) {
            return HCCL_SUCCESS;
        }
    }

    if (taskParam.taskType == Hccl::TaskParamType::TASK_DPU_CHANNEL_FENCE
        || taskParam.taskType == Hccl::TaskParamType::TASK_DPU_CHANNEL_DRAIN) {
        return HandleFenceOrDrain(taskParam, handle, dpuOpInfo, ctx);
    }

    // queue 模式 channel 任务取映射 stream id、taskId 取 SQE；legacy 按原逻辑分配
    TaskIdentity id{};
    if (handle != DFX_INVALID_U64) {
        id = ResolveChannelIdentity(taskParam.taskType, handle, ctx);
    } else if (ctx.valid) {
        id = TaskIdentity{ctx.streamId, ctx.taskId};
    } else {
        id = AllocLegacyIdentity(taskParam.taskType, handle);
    }
    Hccl::TaskParam localTaskParam = taskParam;
    localTaskParam.aicpuTaskId = ResolveAicpuTaskId(ctx);
    localTaskParam.npuDevId = deviceId_;
    if (taskParam.taskType != Hccl::TaskParamType::TASK_DPU_KERNEL) {
        dpuTaskInfo_ = {id.taskId, id.streamId};
    }
    localTaskParam.reportDfxId = GetReportDfxId(id.streamId);
    HCCL_INFO(
        "[%s] taskType[%s], streamId[%u], taskId[%u], ctxHit[%d], aicpuTaskId[%llu], npuDevId[%u].", __func__,
        localTaskParam.taskType.Describe().c_str(), id.streamId, id.taskId, ctx.valid ? 1 : 0,
        localTaskParam.aicpuTaskId, static_cast<u32>(localTaskParam.npuDevId));
    return enqueueTaskFunc_(id.streamId, id.taskId, localTaskParam, handle, dpuOpInfo);
}

bool DpuCommDfx::HandleWriteCache(
    const Hccl::TaskParam& taskParam, u64 handle, std::shared_ptr<Hccl::DfxOpInfo> dpuOpInfo, const TaskDfxCtx& ctx)
{
    CacheWriteResult result;
    CacheWrite(taskParam, handle, result, ctx);
    if (result.cached) {
        HCCL_INFO(
            "[%s] cached W+Notify, handle[0x%llx], count[%u], totalSize[%llu].", __func__, handle, result.cachedCount,
            result.cachedTotalSizeLog);
        return true;
    }
    if (result.needEnqueueFailed) {
        HcclResult enqueueRet = EnqueueWriteFailed(handle, dpuOpInfo, result, ctx);
        if (enqueueRet != HCCL_SUCCESS) {
            HCCL_WARNING("[%s] EnqueueWriteFailed failed, ret[%d].", __func__, enqueueRet);
        }
        return true;
    }
    HCCL_INFO("[%s] handle[0x%llx] not found in pendingWriteInfos_, fall through to default.", __func__, handle);
    return false;
}

void DpuCommDfx::CacheWrite(
    const Hccl::TaskParam& taskParam, u64 handle, CacheWriteResult& result, const TaskDfxCtx& ctx)
{
    std::lock_guard<std::mutex> lock(pendingWriteMutex_);
    auto it = pendingWriteInfos_.find(handle);
    if (it == pendingWriteInfos_.end()) {
        return;
    }
    auto& info = it->second;
    if (taskParam.isFailed) {
        result.failTime = hcomm::GetProfCycleTime();
        result.failedTaskParam = std::make_shared<Hccl::TaskParam>(taskParam);
        result.failedTaskParam->endTime = result.failTime;
        result.failedTaskParam->aicpuTaskId = ResolveAicpuTaskId(ctx);
        result.failedTaskParam->npuDevId = deviceId_;
        if (info.valid) {
            result.cachedTaskParam = info.taskParam;
            result.cachedTotalSize = info.totalSize;
            result.cachedLastTaskId = info.lastTaskId;
            result.cachedLastTaskIdValid = info.lastTaskIdValid;
            result.needFlushCached = true;
        }
        info.valid = false;
        info.count = 0;
        info.totalSize = 0;
        info.lastTaskIdValid = false;
        result.needEnqueueFailed = true;
    } else if (info.count == 0) {
        info.taskParam = std::make_shared<Hccl::TaskParam>(taskParam);
        info.totalSize = taskParam.taskPara.DMA.size;
        info.count = 1;
        info.valid = true;
        info.lastTaskId = ctx.taskId;
        info.lastTaskIdValid = ctx.valid;
        result.cached = true;
        result.cachedCount = info.count;
        result.cachedTotalSizeLog = info.totalSize;
    } else {
        if (taskParam.beginTime < info.taskParam->beginTime) {
            info.taskParam->beginTime = taskParam.beginTime;
        }
        info.totalSize += taskParam.taskPara.DMA.size;
        info.count++;
        info.lastTaskId = ctx.taskId;
        info.lastTaskIdValid = ctx.valid;
        result.cached = true;
        result.cachedCount = info.count;
        result.cachedTotalSizeLog = info.totalSize;
    }
}

HcclResult DpuCommDfx::EnqueueWriteFailed(
    u64 handle, std::shared_ptr<Hccl::DfxOpInfo> dpuOpInfo, const CacheWriteResult& result, const TaskDfxCtx& ctx)
{
    if (result.needFlushCached) {
        auto cachedTaskParam = result.cachedTaskParam;
        cachedTaskParam->taskPara.DMA.size = result.cachedTotalSize;
        cachedTaskParam->endTime = result.failTime;
        cachedTaskParam->aicpuTaskId = ResolveAicpuTaskId(ctx);
        cachedTaskParam->npuDevId = deviceId_;
        TaskIdentity id{};
        if (ctx.valid && result.cachedLastTaskIdValid) {
            TaskDfxCtx flushCtx = ctx;
            flushCtx.taskId = result.cachedLastTaskId;
            id = ResolveChannelIdentity(cachedTaskParam->taskType, handle, flushCtx);
        } else {
            id = AllocLegacyIdentity(cachedTaskParam->taskType, handle);
        }
        cachedTaskParam->reportDfxId = GetReportDfxId(id.streamId);
        dpuTaskInfo_ = {id.taskId, id.streamId};
        HCCL_INFO(
            "[%s] flush cached W+Notify before re-enqueue, handle[0x%llx], taskId[%u].", __func__, handle, id.taskId);
        (void)enqueueTaskFunc_(id.streamId, id.taskId, *cachedTaskParam, handle, dpuOpInfo);
    }
    if (result.needEnqueueFailed) {
        auto failedTaskParam = result.failedTaskParam;
        const TaskIdentity id = ResolveChannelIdentity(failedTaskParam->taskType, handle, ctx);
        dpuTaskInfo_ = {id.taskId, id.streamId};
        failedTaskParam->reportDfxId = GetReportDfxId(id.streamId);
        HCCL_INFO("[%s] W+Notify abnormal, direct enqueue, handle[0x%llx], taskId[%u].", __func__, handle, id.taskId);
        return enqueueTaskFunc_(id.streamId, id.taskId, *failedTaskParam, handle, dpuOpInfo);
    }
    return HCCL_SUCCESS;
}

HcclResult DpuCommDfx::HandleFenceOrDrain(
    const Hccl::TaskParam& taskParam, u64 handle, std::shared_ptr<Hccl::DfxOpInfo> dpuOpInfo, const TaskDfxCtx& ctx)
{
    std::shared_ptr<Hccl::TaskParam> writeTaskParam;
    u64 totalSize = 0;
    u32 count = 0;
    bool needEnqueue = false;
    {
        std::lock_guard<std::mutex> lock(pendingWriteMutex_);
        auto it = pendingWriteInfos_.find(handle);
        if (it != pendingWriteInfos_.end() && it->second.valid) {
            auto& info = it->second;
            writeTaskParam = std::make_shared<Hccl::TaskParam>(*info.taskParam);
            totalSize = info.totalSize;
            count = info.count;
            info.valid = false;
            info.count = 0;
            info.totalSize = 0;
            needEnqueue = true;
        }
    }
    if (needEnqueue) {
        writeTaskParam->taskPara.DMA.size = totalSize;
        writeTaskParam->endTime = taskParam.endTime;
        writeTaskParam->aicpuTaskId = ResolveAicpuTaskId(ctx);
        writeTaskParam->npuDevId = deviceId_;
        const TaskIdentity id = ResolveChannelIdentity(writeTaskParam->taskType, handle, ctx);
        writeTaskParam->reportDfxId = GetReportDfxId(id.streamId);
        dpuTaskInfo_ = {id.taskId, id.streamId};
        HCCL_INFO(
            "[%s] fence->write enqueued, handle[0x%llx], taskId[%u], count[%u], beginTime[%llu], endTime[%llu], "
            "totalSize[%llu].",
            __func__, handle, id.taskId, count, writeTaskParam->beginTime, writeTaskParam->endTime, totalSize);
        return enqueueTaskFunc_(id.streamId, id.taskId, *writeTaskParam, handle, dpuOpInfo);
    }
    HCCL_INFO("[%s] no pending W+Notify for handle[0x%llx], skip fence.", __func__, handle);
    return HCCL_SUCCESS;
}

void DpuCommDfx::InitPendingWriteInfo(u64 handle)
{
    dpuOpInfoEnabled_.store(true, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lock(pendingWriteMutex_);
        pendingWriteInfos_[handle] = PendingWriteInfo{};
    }
    {
        std::lock_guard<std::mutex> lock(channelDfxIdMutex_);
        if (channelDfxIdMap_.find(handle) == channelDfxIdMap_.end()) {
            channelDfxIdMap_[handle] = AllocChannelDfxIdLocked();
        }
    }
}

u32 DpuCommDfx::AllocChannelDfxIdLocked()
{
    for (;;) {
        const u32 dfxId = nextChannelDfxId_++;
        const u32 reportId = dfxId - channelDfxIdBase_;
        if (reportId == dpuStreamId_) {
            continue;
        }
        return dfxId;
    }
}

u32 DpuCommDfx::GetChannelDfxId(u64 handle)
{
    std::lock_guard<std::mutex> lock(channelDfxIdMutex_);
    auto it = channelDfxIdMap_.find(handle);
    if (it == channelDfxIdMap_.end()) {
        return TASK_DFX_INVALID_STREAM_ID;
    }
    return it->second;
}

void DpuCommDfx::SetDpuTaskOpInfo(std::shared_ptr<Hccl::DfxOpInfo> dfxOpInfo)
{
    if (dfxOpInfo == nullptr) {
        HCCL_ERROR("[%s] dfxOpInfo is nullptr, skip set dpu task op info.", __func__);
        return;
    }
    std::lock_guard<std::mutex> lock(opInfoRingMutex_);
    opInfoRing_[dfxOpInfo->opIndex_ % DPU_OP_INFO_RING_CAPACITY] = dfxOpInfo;
}

std::shared_ptr<Hccl::DfxOpInfo> DpuCommDfx::GetDpuTaskOpInfo()
{
    // 收编后异常区随 DPU 线程走 ThreadMgr 链，不再跨 so 读 g_taskExpMemMap；经 commTag_(=commId) 反查。
    // expRef 须活到本函数用完地址：keepAlive 是异常区所在实体的保活引用
    DpuTaskExpMemRef expRef;
    (void)CollCommMgr::GetInstance().GetDpuTaskExpMem(commTag_, expRef);
    void* taskexpShmem = expRef.addr;
    if (taskexpShmem == nullptr) {
        HCCL_WARNING(
            "[%s] commTag[%s] deviceId[%u] not found in taskExpMem, fallback to GetCurrDfxOpInfo", __func__,
            commTag_.c_str(), deviceId_);
        return getCurrDfxOpInfoFunc_();
    }
    constexpr u32 OPINDEX_OFFSET = 5;
    u32 opIndex = 0;
    auto ret
        = memcpy_s(&opIndex, sizeof(opIndex), static_cast<uint8_t*>(taskexpShmem) + OPINDEX_OFFSET, sizeof(opIndex));
    if (ret != EOK) {
        HCCL_ERROR("[%s] memcpy_s failed, fallback to GetCurrDfxOpInfo, ret[%d]", __func__, ret);
        return getCurrDfxOpInfoFunc_();
    }
    return GetDpuTaskOpInfo(opIndex);
}

std::shared_ptr<Hccl::DfxOpInfo> DpuCommDfx::GetDpuTaskOpInfo(u32 opIndex)
{
    std::lock_guard<std::mutex> lock(opInfoRingMutex_);
    auto& opInfo = opInfoRing_[opIndex % DPU_OP_INFO_RING_CAPACITY];
    if (opInfo == nullptr) {
        HCCL_WARNING(
            "[%s] opInfoRing_[%u] is nullptr, fallback to GetCurrDfxOpInfo", __func__,
            opIndex % DPU_OP_INFO_RING_CAPACITY);
        return getCurrDfxOpInfoFunc_();
    }
    return opInfo;
}

void DpuCommDfx::SetDpuStreamId(u32 dpuStreamId)
{
    std::lock_guard<std::mutex> lock(channelDfxIdMutex_);
    if (dpuStreamId_ == dpuStreamId) {
        return;
    }
    dpuStreamId_ = dpuStreamId;
    for (auto& entry : channelDfxIdMap_) {
        if (entry.second - channelDfxIdBase_ == dpuStreamId) {
            entry.second = AllocChannelDfxIdLocked();
        }
    }
}

u32 DpuCommDfx::ResolveAicpuTaskId(const TaskDfxCtx& ctx) const
{
    if (!ctx.valid) {
        return TASK_DFX_AICPU_TASK_ID_INVALID;
    }
    HCCL_INFO(
        "[%s] taskId[%u] streamId[%u] opIndex[%u] -> aicpuTaskId[%u]", __func__, ctx.taskId, ctx.streamId, ctx.opIndex,
        ctx.aicpuTaskId);
    return ctx.aicpuTaskId;
}

DpuCommDfx::TaskIdentity
DpuCommDfx::ResolveChannelIdentity(Hccl::TaskParamType taskType, u64 handle, const TaskDfxCtx& ctx)
{
    if (ctx.valid) {
        const u32 mapped = GetChannelDfxId(handle);
        return {mapped == TASK_DFX_INVALID_STREAM_ID ? ctx.streamId : mapped, ctx.taskId};
    }
    return AllocLegacyIdentity(taskType, handle);
}

DpuCommDfx::TaskIdentity DpuCommDfx::AllocLegacyIdentity(Hccl::TaskParamType taskType, u64 handle)
{
    u32 streamId = 0;
    u32 dpuStreamId = 0;
    {
        /* dpuStreamId_ 与 channelDfxIdMap_ 共用 channelDfxIdMutex_;
           GetTaskId 放锁外, 两把锁不嵌套 */
        std::lock_guard<std::mutex> lock(channelDfxIdMutex_);
        dpuStreamId = dpuStreamId_;
        streamId = dpuStreamId;
        if (taskType != Hccl::TaskParamType::TASK_DPU_KERNEL && handle != DFX_INVALID_U64) {
            auto it = channelDfxIdMap_.find(handle);
            if (it != channelDfxIdMap_.end()) {
                streamId = it->second;
            }
        }
    }
    return {streamId, GetTaskId(dpuStreamId)};
}

bool DpuCommDfx::IsTaskReportEnabled()
{
    const bool taskExceptionEnable = Hccl::EnvConfig::GetInstance().GetLogConfig().GetDfsConfig().taskExceptionEnable;
    const bool profilingEnabled = Hccl::DfxProfilingHandler::GetInstance().GetHcclL0State()
                                  || Hccl::DfxProfilingHandler::GetInstance().GetHcclL1State();
    return taskExceptionEnable || profilingEnabled;
}

u32 DpuCommDfx::GetTaskId(u32 streamId)
{
    std::lock_guard<std::mutex> lock(taskIdMutex_);
    // 本表的键只有本通信域的流，跨通信域不再共享计数
    auto& taskIdRef = streamIdToTaskId_[streamId];
    constexpr u32 TASK_ID_MODULO = 65536;
    taskIdRef = (taskIdRef + 1) % TASK_ID_MODULO;
    u32 retTaskId = taskIdRef;
    return retTaskId;
}

} // namespace hccl
