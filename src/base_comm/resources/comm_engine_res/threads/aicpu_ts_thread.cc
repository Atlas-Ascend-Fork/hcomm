/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "common/cast_utils_pub.h"
#include "aicpu_ts_thread.h"
#include "dfx/res_pub.h"
#include "common/dev_type_utils_pub.h"
#include "hccl_common.h"
#include "aicpu/aicpu_hccl_sqcq.h"
#include "device_capacity.h"
#include "dtype_common.h"
#include "unified_platform/pub_inc/config_plf_log_v2.h"
#include "ub_transport_lite_impl.h"
#include "rtsq_a5.h"
#include "aicpu_ts_channel_entity.h"
#include "launch_context.h"
#include <atomic>
#include <string>

using hcomm::UnwrapChannelHandle;

namespace hccl {
AicpuTsThread::AicpuTsThread(StreamType streamType, uint32_t notifyNum, const NotifyLoadType notifyLoadType)
    : streamType_(streamType),
      notifyNum_(notifyNum),
      notifyLoadType_(notifyLoadType)
{}

AicpuTsThread::AicpuTsThread(const std::string& uniqueIdStr) : uniqueIdStr_(uniqueIdStr) {}

AicpuTsThread::~AicpuTsThread() { DeInitImpl(); }

#ifndef CCL_KERNEL_AICPU
HcclResult AicpuTsThread::PreAllocThreadEntity(ThreadHandle& handle, CommEngine targetEngine)
{
    return PreAllocThreadEntityCommon(*this, threadHandleMap_, handle, targetEngine);
}

ThreadEntityResources* AicpuTsThread::GetThreadEntityResources(CommEngine targetEngine) const
{
    return GetThreadEntityResourcesCommon(threadHandleMap_, targetEngine);
}
#endif

HcclResult AicpuTsThread::FillThreadEntityRtsq(HcommThreadEntity& entity) const
{
    auto isGe950 = hcomm::EqualToOrGreaterThan950();
    CHK_PRT_RET(!isGe950.has_value(), HCCL_ERROR("[%s] get device type failed.", __func__), HCCL_E_RUNTIME);
    if (!*isGe950) {
        return HCCL_SUCCESS;
    }
    // Notify-only 线程没有 Device 流，Entity 不含 RTSQ 上下文（sqContextAddr 为空），Device 端无需刷新。
    if (IsFakeDeviceRes()) {
        return HCCL_SUCCESS;
    }
    CHK_PTR_NULL(entity.sqContextAddr);
    auto* streamLite = static_cast<Hccl::StreamLite*>(GetStreamLitePtr());
    CHK_PTR_NULL(streamLite);
    auto* rtsq = streamLite->GetRtsq();
    CHK_PTR_NULL(rtsq);

    const uint64_t sqBaseAddr = rtsq->GetSqBaseAddr();
    const uint32_t sqDepth = rtsq->GetSqDepth();
    const uint32_t sqHead = rtsq->GetHead();
    const uint32_t sqTail = rtsq->GetTail();
    CHK_PRT_RET(
        sqBaseAddr == 0 || sqDepth == 0,
        HCCL_ERROR("[%s] invalid RTSQ resource, base[%llu], depth[%u]", __func__, sqBaseAddr, sqDepth), HCCL_E_PARA);

    // asc-comm 消费前需要控制面完成 RTSQ 初始值发布；Device 只刷新硬件字段，
    // taskId/taskIdEnd/pendingSqeCnt 仍由 asc-comm 运行时维护。
    HcommThreadSqContext& sq = *entity.sqContextAddr;
    sq.contextInfo.rtsqContext.sqBaseAddr = sqBaseAddr;
    sq.contextInfo.rtsqContext.sqDepth = sqDepth;
    sq.contextInfo.rtsqContext.sqHead = sqHead;
    sq.contextInfo.rtsqContext.sqTail = sqTail;
    // 平台门已保证 950 平台 rtsq 恒为 RtsqA5（全仓唯一子类），直接静态转换。
    auto* rtsqA5 = static_cast<Hccl::RtsqA5*>(rtsq);
    // 完成头回调按线程定向：entity 即共享 HcommThreadEntity 实体地址，等同 asc-comm 的 ThreadHandle
    // (非 compatThreadHandle)；在此绑定后 RtsqA5 通知时原样带回该句柄。
    rtsqA5->SetThreadHandle(ReinterpretAs<ThreadHandle>(&entity));
    sq.contextInfo.rtsqContext.sqTail = rtsq->QuerySqTail();
    rtsqA5->SetSqTailShared(&sq.contextInfo.rtsqContext.sqTail);
    if (sq.contextInfo.rtsqContext.taskId >= sq.contextInfo.rtsqContext.taskIdEnd) {
        sq.contextInfo.rtsqContext.taskId = rtsq->GetTaskId();
        sq.contextInfo.rtsqContext.taskIdEnd = rtsq->GetTaskIdEnd();
    }
    rtsqA5->SetTaskIdShared(&sq.contextInfo.rtsqContext.taskId, &sq.contextInfo.rtsqContext.taskIdEnd);
    return HCCL_SUCCESS;
}

HcclResult AicpuTsThread::GetExportRtsqInfo(int32_t& streamId, uint32_t& sqId)
{
    CHK_PTR_NULL(stream_);
    streamId = stream_->id();
    sqId = stream_->sqId();
    return HCCL_SUCCESS;
}

HcclResult AicpuTsThread::Init()
{
    CHK_RET(GetRunSideIsDevice(isDeviceSide_));
    if (!isDeviceSide_) {
        // host侧申请资源
        CHK_RET(HostInit());
    } else {
        // device侧反序列化，恢复资源
        CHK_RET(DeviceInit());
    }
    HCCL_INFO("[AicpuTsThread::%s] %s, isDeviceSide[%d].", __func__, FormatThreadInfo().c_str(), isDeviceSide_);
    return HCCL_SUCCESS;
}

HcclResult AicpuTsThread::DeInit() { return DeInitImpl(); }

HcclResult AicpuTsThread::DeInitImpl()
{
    HCCL_INFO("[AicpuTsThread::%s] %s.", __func__, FormatThreadInfo().c_str());
    streamType_ = StreamType::STREAM_TYPE_RESERVED;
    notifyNum_ = 0;
    if (stream_) {
        stream_->SetInvalidFlag();
    }
    stream_ = nullptr;
    notifys_.clear();
    if (threadDispatcherCtx_ != nullptr) {
        (void)DestroyDispatcherCtx(threadDispatcherCtx_, threadDispatcherCommId_.c_str());
        threadDispatcherCtx_ = nullptr;
        threadDispatcherCommId_ = std::string();
    }
    uniqueIdStr_ = std::string();
    devType_ = DevType::DEV_TYPE_COUNT;
    return HCCL_SUCCESS;
}

std::string& AicpuTsThread::GetUniqueId()
{
    if (!uniqueIdStr_.empty()) {
        return uniqueIdStr_;
    }

    return UpdateUniqueId();
}

std::string& AicpuTsThread::UpdateUniqueId()
{
    // 序列化信息
    std::ostringstream oss;
    oss.write(ReinterpretAs<const char_t*>(&streamType_), sizeof(streamType_));
    oss.write(ReinterpretAs<const char_t*>(&notifyLoadType_), sizeof(notifyLoadType_));
    oss.write(ReinterpretAs<const char_t*>(&devId_), sizeof(devId_));
    oss.write(ReinterpretAs<const char_t*>(&notifyNum_), sizeof(notifyNum_));

    int32_t streamId = 0;
    uint32_t sqId = 0;
    if (GetExportRtsqInfo(streamId, sqId) != HCCL_SUCCESS) {
        HCCL_ERROR("[AicpuTsThread][UpdateUniqueId]GetExportRtsqInfo failed");
        uniqueIdStr_ = std::string();
        return uniqueIdStr_;
    }
    HcclStreamParam streamParam;
    streamParam.streamInfo.streamIds = streamId;
    streamParam.streamInfo.sqIds = sqId;
    streamParam.streamInfo.cqIds = stream_->cqId();
    streamParam.streamInfo.logicCqids = stream_->logicCqId();
    streamParam.sqCqContextAddr = ReinterpretAs<uint64_t>(sqCqeContext_.ptr());
    streamParam.sqCqContextSize = sqCqeContext_.size();
    oss.write(ReinterpretAs<const char_t*>(&streamParam), sizeof(streamParam));

    HcclResult ret = HCCL_SUCCESS;
    for (uint32_t idx = 0; idx < notifyNum_; idx++) {
        HcclSignalInfo notifyInfo;
        ret = notifys_[idx]->GetNotifyData(notifyInfo);
        if (ret != HCCL_SUCCESS) {
            HCCL_ERROR("[AicpuTsThread][UpdateUniqueId]GetNotifyData failed, ret[%d]", ret);
            uniqueIdStr_ = std::string();
            return uniqueIdStr_;
        }
        HCCL_INFO(
            "[AicpuTsThread][UpdateUniqueId]get local notify data success, resId[%u], tsId[%d], devId[%u]",
            notifyInfo.resId, notifyInfo.tsId, notifyInfo.devId);
        oss.write(ReinterpretAs<const char_t*>(&notifyInfo), sizeof(notifyInfo));
    }
    HCCL_DEBUG("[AicpuTsThread][UpdateUniqueId] stream[%p], notifyNum[%u]", stream_->ptr(), notifyNum_);

    uniqueIdStr_ = oss.str();
    return uniqueIdStr_;
}

#ifdef CCL_KERNEL_AICPU
HcclResult AicpuTsThread::BuildComStreamInfo(const HcclStreamInfo& streamInfo, HcclComStreamInfo& comStreamInfo) const
{
    comStreamInfo.sqId = streamInfo.sqIds;
    comStreamInfo.actualStreamId = streamInfo.streamIds;
    comStreamInfo.logicCqId = streamInfo.logicCqids;
    u64 sqAddr = 0;
    CHK_RET(QuerySqBaseAddr(devId_, streamInfo.sqIds, sqAddr));
    comStreamInfo.sqBaseAddr = ReinterpretAs<void*>(sqAddr);
    if (comStreamInfo.sqBaseAddr == nullptr) {
        HCCL_ERROR("[AicpuTsThread::InitStream] sqe base addr ptr is null.");
        return HCCL_E_PARA;
    }
    CHK_RET(QuerySqStatusByType(devId_, streamInfo.sqIds, DRV_SQCQ_PROP_SQ_DEPTH, comStreamInfo.sqDepth));
    HCCL_DEBUG(
        "[AicpuTsThread::InitStream] get stream data success, "
        "streamId[%d], sqId[%d], logicCqId[%u], sqDepth[%u]",
        comStreamInfo.actualStreamId, comStreamInfo.sqId, comStreamInfo.logicCqId, comStreamInfo.sqDepth);
    return HCCL_SUCCESS;
}
#endif

HcclResult AicpuTsThread::InitStream([[maybe_unused]] HcclStreamParam& streamParam)
{
#ifdef CCL_KERNEL_AICPU
    HcclStreamInfo& streamInfo = streamParam.streamInfo;

    static bool isCustom = false;
    static bool init = false;

    if (UNLIKELY(!init)) {
        uint32_t cpType = DEVDRV_PROCESS_CPTYPE_MAX;
        unsigned int hostpid = 0;
        CHK_RET(HrtHalDrvQueryProcessHostPid(getpid(), nullptr, nullptr, &hostpid, &cpType));
        isCustom = cpType == static_cast<uint32_t>(DEVDRV_PROCESS_CP2) ? true : false;
        init = true;
    }
    HcclResult ret = hrtHalResourceIdRestore(devId_, 0, DRV_STREAM_ID, streamInfo.streamIds, 0);
    // custom进程需要恢复stream资源, custom进程调用失败直接报错，aicpu进程调用失败做兼容性处理
    if (ret == HCCL_E_NOT_SUPPORT) {
        CHK_PRT_RET(
            isCustom,
            HCCL_ERROR(
                "%s hrtHalResourceIdRestore fail, drv not support, custom[%d], ret[%d]", __func__, isCustom, ret),
            HCCL_E_DRV);
    } else if (ret != HCCL_SUCCESS) {
        HCCL_ERROR("%s hrtHalResourceIdRestore fail, ret[%d]", __func__, ret);
        return HCCL_E_DRV;
    }

    HcclComStreamInfo comStreamInfo{};
    CHK_RET(BuildComStreamInfo(streamInfo, comStreamInfo));

    stream_.reset(new (std::nothrow) Stream(comStreamInfo));
    CHK_SMART_PTR_NULL(stream_);

    // 初始化stream的sqeContext
    SqCqeContext* sqCqeContext = ReinterpretAs<SqCqeContext*>(streamParam.sqCqContextAddr);
    uint64_t sqCqContextSize = streamParam.sqCqContextSize;
    if (sqCqeContext == nullptr || sqCqContextSize != sizeof(SqCqeContext)) {
        HCCL_ERROR(
            "%s fail, sqCqeContext[%p] is null or size[%llu] is not equal to SqCqeContext size[%llu]", __func__,
            sqCqeContext, sqCqContextSize, sizeof(SqCqeContext));
        return HCCL_E_PARA;
    }
    sqCqeContext_ = DeviceMem::create(ReinterpretAs<void*>(sqCqeContext), sqCqContextSize);

    uint32_t sqTail = 0;
    uint32_t sqHead = 0;
    CHK_RET(QuerySqStatusByType(devId_, streamInfo.sqIds, DRV_SQCQ_PROP_SQ_TAIL, sqTail));
    CHK_RET(QuerySqStatusByType(devId_, streamInfo.sqIds, DRV_SQCQ_PROP_SQ_HEAD, sqHead));
    HCCL_DEBUG("[AicpuTsThread::InitStream] sqHead[%u], sqTail[%u]", sqHead, sqTail);

    ret = stream_->InitSqAndCqeContext(sqHead, sqTail, sqCqeContext);
    CHK_PRT_RET(ret != HCCL_SUCCESS, HCCL_ERROR("%s InitSqAndCqeContext failed", __func__), ret);
    HCCL_INFO("%s success, streamId[%d]", __func__, stream_->id());
#endif
    return HCCL_SUCCESS;
}

HcclResult AicpuTsThread::InitStreamLite(HcclStreamInfo& streamParam, uint32_t hostPhyId)
{
    // 在aicpu侧查询cqe时，需要使用logicCqids，而不是cqIds
    EXCEPTION_CATCH(
        pImpl_ = std::make_unique<Hccl::IAicpuTsThread>(
            streamParam.streamIds, streamParam.sqIds, hostPhyId, streamParam.logicCqids),
        return HCCL_E_PTR);
    CHK_PRT_RET(
        GetStreamLitePtr() == nullptr, HCCL_ERROR("[AicpuTsThread][%s] GetStreamLitePtr return nullptr", __func__),
        HCCL_E_PTR);
    return HCCL_SUCCESS;
}

uint32_t AicpuTsThread::GetNotifyNum() const { return notifyNum_; }

size_t AicpuTsThread::GetNotifySize() const { return notifys_.size(); }

LocalNotify* AicpuTsThread::GetNotify(uint32_t index) const
{
    if (UNLIKELY(index >= notifyNum_ || index >= notifys_.size() || notifys_[index] == nullptr)) {
        HCCL_ERROR(
            "[AicpuTsThread][GetNotify] this[%p], streamId[%d], notifyNum[%u], index[%u], notifySize[%zu], "
            "index out of range[0, %u) or notify is null",
            this, stream_ ? stream_->id() : -1, notifyNum_, index, notifys_.size(), notifyNum_);
        return nullptr;
    }
    return notifys_[index].get();
}

// A3 Stream
Stream* AicpuTsThread::GetStream() const
{
    // 幂等绑定Thread私有dispatcher：本thread上的所有dispatcher操作统一使用私有dispatcher，
    // 保证(dispatcher, stream)配对唯一；绑定变化时才调用Set，避免热路径日志刷屏
    if (threadDispatcherCtx_ != nullptr && GetDispatcherCtx() != threadDispatcherCtx_) {
        (void)SetDispatcherCtx(threadDispatcherCtx_);
    }
    return stream_.get();
}

s32 AicpuTsThread::GetStreamId() const
{
    // device侧 && 950：streamId 来自 StreamLite，避免走带副作用的 GetStream()
    if (isDeviceSide_ && hcomm::EqualToOrGreaterThan950().value_or(false)) {
        Hccl::StreamLite* streamLite = static_cast<Hccl::StreamLite*>(GetStreamLitePtr());
        return streamLite != nullptr ? static_cast<s32>(streamLite->GetId()) : -1;
    }
    return stream_ ? stream_->id() : -1;
}

void AicpuTsThread::LaunchTask() const
{
    pImpl_->LaunchTask();
    return;
}

void AicpuTsThread::TryLaunchTask() const
{
    pImpl_->TryLaunchTask();
    return;
}

// Local Data Plane Functions
HcclResult AicpuTsThread::LocalNotifyWait([[maybe_unused]] uint32_t notifyId) const
{
    HCCL_ERROR("[AicpuTsThread][%s] without timeout not support", __func__);
    return HCCL_E_NOT_SUPPORT;
}

void AicpuTsThread::ReportNotifyRecordDfxSlot(Hccl::StreamLite* streamLite, uint32_t taskId, uint32_t notifyId) const
{
    auto* slot = streamLite->NextTaskSlot();
    slot->taskType = Hccl::TaskParamTypeVal::TASK_NOTIFY_RECORD;
    slot->sqId = streamLite->GetSqId();
    slot->taskId = taskId;
    const void* opInfo = streamLite->GetLatestDfxOpInfo();
    slot->dfxOpInfo = (opInfo != nullptr) ? ReinterpretAs<u64>(opInfo) : DFX_INVALID_U64;
    slot->linkType = Hccl::DfxLinkTypeVal::LINK_ONCHIP;
    slot->transportType = static_cast<u8>(Hccl::DfxTransportType::DFX_TRANSPORT_TYPE_LOCAL);
    slot->channelHandle = DFX_INVALID_U64;
    slot->taskPara.Notify.notifyId = notifyId;
    PLF_CONFIG_INFO(Hccl::PLF_TASK, "[%s] %s", __func__, slot->Describe().c_str());
}

HcclResult AicpuTsThread::LocalNotifyRecord(uint32_t notifyId) const
{
    if (fakeDeviceRes_) { // host侧流导出线程无流，无法作为record src提交SQE
        HCCL_ERROR("[%s] fakeDeviceRes thread, not support.", __func__);
        return HCCL_E_NOT_SUPPORT;
    }
    Hccl::StreamLite* streamLite = static_cast<Hccl::StreamLite*>(GetStreamLitePtr());
    Hccl::RtsqBase* rtsq = streamLite->GetRtsq();
    u32 taskId = rtsq->GetTaskId();

    CHK_RET(pImpl_->NotifyRecordLoc(notifyId));

    ReportNotifyRecordDfxSlot(streamLite, taskId, notifyId);

    return HCCL_SUCCESS;
}

HcclResult
AicpuTsThread::LocalNotifyRecord([[maybe_unused]] ThreadHandle dstThread, [[maybe_unused]] uint32_t dstNotifyIdx) const
{
#ifdef CCL_KERNEL_AICPU
    if (fakeDeviceRes_) {
        HCCL_ERROR("[%s] fakeDeviceRes thread, not support.", __func__);
        return HCCL_E_NOT_SUPPORT;
    }
    Thread* dst = ReinterpretAs<Thread*>(dstThread);
    CHK_PTR_NULL(dst);
    uint64_t devShmAddr = 0;
    HcclResult ret = dst->GetNotifyDevShmAddr(dstNotifyIdx, devShmAddr);
    if (ret == HCCL_SUCCESS) {
        Hccl::StreamLite* streamLite = static_cast<Hccl::StreamLite*>(GetStreamLitePtr());
        CHK_PTR_NULL(streamLite);
        u32 taskId = streamLite->GetRtsq()->GetTaskId();
        CHK_RET(pImpl_->P2PWriteValue(devShmAddr, 1));

        uint32_t dstNotifyId = INVALID_U32;
        (void)dst->GetDfxNotifyId(dstNotifyIdx, dstNotifyId);
        ReportNotifyRecordDfxSlot(streamLite, taskId, dstNotifyId);
        return HCCL_SUCCESS;
    }
    if (ret != HCCL_E_NOT_SUPPORT) {
        return ret;
    }
    uint32_t notifyId = 0;
    CHK_RET(dst->GetNotifyId(dstNotifyIdx, notifyId));
    return LocalNotifyRecord(notifyId);
#else
    HCCL_ERROR("[AicpuTsThread][%s]not support", __func__);
    return HCCL_E_NOT_SUPPORT;
#endif
}

HcclResult AicpuTsThread::LocalNotifyWait(uint32_t notifyIdx, uint32_t timeout) const
{
    LocalNotify* const notifyPtr = GetNotify(notifyIdx);
    CHK_PTR_NULL(notifyPtr);
    return LocalNotifyWaitById(notifyPtr->notifyId_, timeout);
}

HcclResult AicpuTsThread::LocalChannelNotifyWait(ChannelHandle channel, uint32_t notifyIdx, uint32_t timeout) const
{
    CHK_RET(hcomm::UnwrapChannelHandle(channel));
    g_threadLaunchCtx.AddThread(ReinterpretAs<ThreadHandle>(this));
    HCCL_DEBUG("[%s] Running on A5.", __func__);
    auto* const transportLitePtr = ReinterpretAs<Hccl::BaseTransportLiteImpl*>(channel);
    CHK_PTR_NULL(transportLitePtr);
    auto* const streamLitePtr = static_cast<Hccl::StreamLite*>(GetStreamLitePtr());
    CHK_PTR_NULL(streamLitePtr);

    HcclResult ret = HCCL_SUCCESS;
    EXCEPTION_CATCH(transportLitePtr->WaitWithTimeout(notifyIdx, *streamLitePtr, timeout), ret = HCCL_E_INTERNAL);
    return ret;
}

HcclResult AicpuTsThread::LocalChannelNotifyRecord(ChannelHandle channel, uint32_t notifyIdx) const
{
    CHK_RET(hcomm::UnwrapChannelHandle(channel));
    g_threadLaunchCtx.AddThread(ReinterpretAs<ThreadHandle>(this));
    HCCL_DEBUG("[%s] Running on A5.", __func__);
    auto* const transportLitePtr = ReinterpretAs<Hccl::BaseTransportLiteImpl*>(channel);
    CHK_PTR_NULL(transportLitePtr);
    auto* const streamLitePtr = static_cast<Hccl::StreamLite*>(GetStreamLitePtr());
    CHK_PTR_NULL(streamLitePtr);
    HCCL_INFO("channel streamlite ptr %p.", streamLitePtr);

    HcclResult ret = HCCL_SUCCESS;
    EXCEPTION_CATCH(ret = transportLitePtr->Post(notifyIdx, *streamLitePtr), ret = HCCL_E_INTERNAL);
    return ret;
}

HcclResult AicpuTsThread::LocalChannelDrain(ChannelHandle channel) const
{
    CHK_RET(hcomm::UnwrapChannelHandle(channel));
    g_threadLaunchCtx.AddThread(ReinterpretAs<ThreadHandle>(this));
    HCCL_DEBUG("[%s] Running on A5.", __func__);
    auto* const transportLitePtr = ReinterpretAs<Hccl::BaseTransportLiteImpl*>(channel);
    CHK_PTR_NULL(transportLitePtr);
    auto* const streamLitePtr = static_cast<Hccl::StreamLite*>(GetStreamLitePtr());
    CHK_PTR_NULL(streamLitePtr);

    HcclResult ret = HCCL_SUCCESS;
    EXCEPTION_CATCH(transportLitePtr->Drain(*streamLitePtr), ret = HCCL_E_INTERNAL);
    return ret;
}

HcclResult AicpuTsThread::LocalChannelFence(ChannelHandle channel) const
{
    CHK_RET(hcomm::UnwrapChannelHandle(channel));
    auto* const transportLitePtr = ReinterpretAs<Hccl::BaseTransportLiteImpl*>(channel);
    CHK_PTR_NULL(transportLitePtr);
    return transportLitePtr->Fence();
}

HcclResult AicpuTsThread::LocalChannelWriteReduceWithNotify(
    const ChannelHandle channel, void* dst, const void* src, uint64_t count, HcommDataType dataType,
    HcommReduceOp reduceOp, uint32_t notifyIdx) const
{
#ifdef CCL_KERNEL_AICPU
    // 句柄解包已上移到 C 入口 HcommWriteReduceWithNotifyOnThread，此处 channel 已是可解引用的 device 句柄
    auto* const transportLitePtr = ReinterpretAs<Hccl::BaseTransportLiteImpl*>(channel);
    CHK_PTR_NULL(transportLitePtr);
    auto* const streamLitePtr = static_cast<Hccl::StreamLite*>(GetStreamLitePtr());
    CHK_PTR_NULL(streamLitePtr);

    const uint64_t len = count * SIZE_TABLE[dataType];
    Hccl::RmaBufferLite locRmaBuf;
    CHK_RET(transportLitePtr->BuildLocRmaBufferLite(ReinterpretAs<uintptr_t>(src), len, locRmaBuf));
    const Hccl::Buffer rmtBuf{ReinterpretAs<uintptr_t>(dst), len};
    // HcommDataType/HcommReduceOp 与 Hccl::DataType/Hccl::ReduceOp 枚举值一一对应，经底层 Value 转换
    const Hccl::ReduceIn reduceIn{
        Hccl::DataType(static_cast<Hccl::DataType::Value>(static_cast<uint32_t>(dataType))),
        Hccl::ReduceOp(static_cast<Hccl::ReduceOp::Value>(static_cast<uint32_t>(reduceOp)))};
    const Hccl::WithNotifyIn withNotify{Hccl::TransportNotifyType::NORMAL, notifyIdx};

    HcclResult ret = HCCL_SUCCESS;
    EXCEPTION_CATCH(
        ret = transportLitePtr->WriteReduceWithNotify(locRmaBuf, rmtBuf, reduceIn, withNotify, *streamLitePtr),
        ret = HCCL_E_INTERNAL);
    return ret;
#else
    // host 侧不编入 legacy RmaBufferLite 实现（见 base_comm/CMakeLists.txt），
    // 通道级 inline-reduce-over-write 下发仅在 AICPU(CCL_KERNEL_AICPU) 侧支持，host 侧返回不支持。
    (void)channel;
    (void)dst;
    (void)src;
    (void)count;
    (void)dataType;
    (void)reduceOp;
    (void)notifyIdx;
    return HCCL_E_NOT_SUPPORT;
#endif
}

HcclResult AicpuTsThread::LocalNotifyWaitById(uint32_t notifyId, uint32_t timeout) const
{
    if (fakeDeviceRes_) {
        HCCL_ERROR("[%s] fakeDeviceRes thread, not support.", __func__);
        return HCCL_E_NOT_SUPPORT;
    }
    Hccl::StreamLite* streamLite = static_cast<Hccl::StreamLite*>(GetStreamLitePtr());
    CHK_PTR_NULL(streamLite);
    Hccl::RtsqBase* rtsq = streamLite->GetRtsq();
    u32 taskId = rtsq->GetTaskId();

    CHK_RET(pImpl_->NotifyWait(notifyId, timeout));

    auto* slot = streamLite->NextTaskSlot();
    slot->taskType = Hccl::TaskParamTypeVal::TASK_NOTIFY_WAIT;
    slot->sqId = streamLite->GetSqId();
    slot->taskId = taskId;
    const void* notifyWaitOpInfo = streamLite->GetLatestDfxOpInfo();
    slot->dfxOpInfo = (notifyWaitOpInfo != nullptr) ? ReinterpretAs<u64>(notifyWaitOpInfo) : DFX_INVALID_U64;
    slot->linkType = Hccl::DfxLinkTypeVal::LINK_ONCHIP;
    slot->transportType = static_cast<u8>(Hccl::DfxTransportType::DFX_TRANSPORT_TYPE_LOCAL);
    slot->channelHandle = DFX_INVALID_U64;
    slot->taskPara.Notify.notifyId = notifyId;
    PLF_CONFIG_INFO(Hccl::PLF_TASK, "[%s] %s", __func__, slot->Describe().c_str());

    return HCCL_SUCCESS;
}

HcclResult AicpuTsThread::GetNotifyId(uint32_t notifyIdx, uint32_t& notifyId) const
{
    LocalNotify* const notifyPtr = GetNotify(notifyIdx);
    CHK_PTR_NULL(notifyPtr);
    notifyId = notifyPtr->notifyId_;
    return HCCL_SUCCESS;
}

HcclResult AicpuTsThread::LocalCopyReport(uint32_t taskId, uint64_t srcAddr, uint64_t dstAddr, uint64_t size) const
{
    Hccl::StreamLite* sl = static_cast<Hccl::StreamLite*>(GetStreamLitePtr());
    auto* slot = sl->NextTaskSlot();
    slot->taskType = Hccl::TaskParamTypeVal::TASK_SDMA;
    slot->sqId = sl->GetSqId();
    slot->taskId = taskId;
    const void* copyOpInfo = sl->GetLatestDfxOpInfo();
    slot->dfxOpInfo = (copyOpInfo != nullptr) ? ReinterpretAs<u64>(copyOpInfo) : DFX_INVALID_U64;
    slot->linkType = Hccl::DfxLinkTypeVal::LINK_ONCHIP;
    slot->transportType = static_cast<u8>(Hccl::DfxTransportType::DFX_TRANSPORT_TYPE_LOCAL);
    slot->channelHandle = DFX_INVALID_U64;
    slot->taskPara.Dma.srcAddr = srcAddr;
    slot->taskPara.Dma.dstAddr = dstAddr;
    slot->taskPara.Dma.size = size;
    slot->taskPara.Dma.notifyId = INVALID_U32;
    PLF_CONFIG_INFO(Hccl::PLF_TASK, "[%s] %s", __func__, slot->Describe().c_str());
    return HCCL_SUCCESS;
}

HcclResult AicpuTsThread::LocalReduceReport(
    uint32_t taskId, void* dst, const void* src, uint64_t size, HcommReduceOp reduceOp) const
{
    Hccl::StreamLite* sl = static_cast<Hccl::StreamLite*>(GetStreamLitePtr());
    auto* slot = sl->NextTaskSlot();
    slot->taskType = Hccl::TaskParamTypeVal::TASK_REDUCE_INLINE;
    slot->sqId = sl->GetSqId();
    slot->taskId = taskId;
    const void* reduceOpInfo = sl->GetLatestDfxOpInfo();
    slot->dfxOpInfo = (reduceOpInfo != nullptr) ? ReinterpretAs<u64>(reduceOpInfo) : DFX_INVALID_U64;
    slot->linkType = Hccl::DfxLinkTypeVal::LINK_ONCHIP;
    slot->transportType = static_cast<u8>(Hccl::DfxTransportType::DFX_TRANSPORT_TYPE_LOCAL);
    slot->channelHandle = DFX_INVALID_U64;
    slot->taskPara.Reduce.srcAddr = ReinterpretAs<u64>(src);
    slot->taskPara.Reduce.dstAddr = ReinterpretAs<u64>(dst);
    slot->taskPara.Reduce.size = size;
    slot->taskPara.Reduce.notifyId = INVALID_U32;
    slot->taskPara.Reduce.reduceOp = static_cast<u8>(reduceOp);
    PLF_CONFIG_INFO(Hccl::PLF_TASK, "[%s] %s", __func__, slot->Describe().c_str());
    return HCCL_SUCCESS;
}

HcclResult AicpuTsThread::LocalCopy(void* dst, const void* src, uint64_t size) const
{
    if (fakeDeviceRes_) { // host侧流导出线程无流，无法提交SDMA任务
        HCCL_ERROR("[%s] fakeDeviceRes thread, not support.", __func__);
        return HCCL_E_NOT_SUPPORT;
    }
    Hccl::StreamLite* streamLite = static_cast<Hccl::StreamLite*>(GetStreamLitePtr());
    Hccl::RtsqBase* rtsq = streamLite->GetRtsq();

    uint64_t dstAddr = ReinterpretAs<uint64_t>(dst);
    uint64_t srcAddr = ReinterpretAs<uint64_t>(src);
    uint64_t remainSize = size;
    uint64_t doneSize = 0;

    while (remainSize > 0) {
        uint64_t realSize = remainSize > SDMA_SEND_MAX_SIZE ? SDMA_SEND_MAX_SIZE : remainSize;
        u32 taskId = rtsq->GetTaskId();

        CHK_RET(pImpl_->SdmaCopy(dstAddr + doneSize, srcAddr + doneSize, realSize));
        CHK_RET(LocalCopyReport(taskId, srcAddr + doneSize, dstAddr + doneSize, realSize));

        doneSize += realSize;
        remainSize -= realSize;
    }
    return HCCL_SUCCESS;
}

HcclResult AicpuTsThread::LocalReduce(
    void* dst, const void* src, uint64_t size, HcommDataType dataType, HcommReduceOp reduceOp) const
{
    if (fakeDeviceRes_) { // host侧流导出线程无流，无法提交SDMA任务
        HCCL_ERROR("[%s] fakeDeviceRes thread, not support.", __func__);
        return HCCL_E_NOT_SUPPORT;
    }
    uint32_t dataTypeRaw = static_cast<uint32_t>(dataType);
    Hccl::StreamLite* streamLite = static_cast<Hccl::StreamLite*>(GetStreamLitePtr());
    Hccl::RtsqBase* rtsq = streamLite->GetRtsq();

    uint64_t dstAddr = ReinterpretAs<uint64_t>(dst);
    uint64_t srcAddr = ReinterpretAs<uint64_t>(src);
    uint64_t remainSize = size;
    uint64_t doneSize = 0;

    while (remainSize > 0) {
        uint64_t realSize = remainSize > SDMA_SEND_MAX_SIZE ? SDMA_SEND_MAX_SIZE : remainSize;
        u32 taskId = rtsq->GetTaskId();

        CHK_RET(pImpl_->SdmaReduce(dstAddr + doneSize, srcAddr + doneSize, realSize, dataTypeRaw, reduceOp));
        CHK_RET(LocalReduceReport(
            taskId, static_cast<uint8_t*>(dst) + doneSize, static_cast<const uint8_t*>(src) + doneSize, realSize,
            reduceOp));

        doneSize += realSize;
        remainSize -= realSize;
    }
    return HCCL_SUCCESS;
}

// Private functions
HcclResult AicpuTsThread::HostInit()
{
    CHK_PRT_RET(
        !uniqueIdStr_.empty(), HCCL_ERROR("[AicpuTsThread][Init]not support init with uniqueId on host"),
        HCCL_E_NOT_SUPPORT);
    s32 deviceLogicId;
    CHK_RET(hrtGetDevice(&deviceLogicId));
    CHK_RET(hrtGetDevicePhyIdByIndex(static_cast<uint32_t>(deviceLogicId), devId_));
    CHK_RET(hrtGetDeviceType(devType_));
    auto isGe950 = hcomm::EqualToOrGreaterThan950();
    CHK_PRT_RET(!isGe950.has_value(), HCCL_ERROR("[%s] get device type failed.", __func__), HCCL_E_RUNTIME);
    if (stream_ == nullptr) {
        stream_.reset(new (std::nothrow) Stream(streamType_));
        CHK_SMART_PTR_NULL(stream_);
    }
    // 流创建/初始化失败时 Stream 构造函数仅打日志不置失败态（内部 rtStream 为空），
    // 须显式拦截，防止坏流线程静默创建成功导致接口返回 SUCCESS
    CHK_PRT_RET(
        stream_->ptr() == nullptr,
        HCCL_ERROR("[%s] create stream failed, ptr is null, streamType[%d]", __func__, static_cast<s32>(streamType_)),
        HCCL_E_RUNTIME);

    for (uint32_t idx = 0; idx < notifyNum_; idx++) {
        notifys_.emplace_back(nullptr);
        notifys_[idx].reset(new (std::nothrow) LocalNotify());
        CHK_SMART_PTR_NULL(notifys_[idx]);
        CHK_RET(notifys_[idx]->Init(notifyLoadType_));
        if (!(*isGe950)) {
            CHK_RET(notifys_[idx]->SetIpc());
        }
    }

    if (streamType_ == StreamType::STREAM_TYPE_DEVICE && !(*isGe950)) {
        uint64_t size = sizeof(SqCqeContext);
        sqCqeContext_ = DeviceMem::alloc(size);
        CHK_PTR_NULL(sqCqeContext_.ptr());
        CHK_RET(hrtMemSet(sqCqeContext_.ptr(), size, size));
    }
    return HCCL_SUCCESS;
}

HcclResult AicpuTsThread::DeviceInit()
{
    CHK_PRT_RET(uniqueIdStr_.empty(), HCCL_ERROR("[AicpuTsThread][Init]uniqueIdStr is empty"), HCCL_E_INTERNAL);
    std::istringstream iss(uniqueIdStr_);
    CHK_RET(hrtGetDeviceType(devType_));
    auto isGe950 = hcomm::EqualToOrGreaterThan950();
    CHK_PRT_RET(!isGe950.has_value(), HCCL_ERROR("[%s] get device type failed.", __func__), HCCL_E_RUNTIME);
    uint32_t hostPhyId = 0;
    iss.read(ReinterpretAs<char_t*>(&streamType_), sizeof(streamType_));
    iss.read(ReinterpretAs<char_t*>(&notifyLoadType_), sizeof(notifyLoadType_));
    HCCL_INFO("[AicpuTsThread][Init]streamType[%d], notifyLoadType[%d].", streamType_, notifyLoadType_);
    iss.read(ReinterpretAs<char_t*>(&hostPhyId), sizeof(hostPhyId));
    CHK_RET(hrtDrvGetLocalDevIDByHostDevID(hostPhyId, &devId_));
    iss.read(ReinterpretAs<char_t*>(&notifyNum_), sizeof(notifyNum_));

    HcclStreamParam streamParam;
    iss.read(ReinterpretAs<char_t*>(&streamParam), sizeof(streamParam));
    const HcclStreamInfo& streamInfo = streamParam.streamInfo;
    const bool isFakeStream = streamType_ == StreamType::STREAM_TYPE_ONLINE && streamInfo.streamIds == 0
                              && streamInfo.sqIds == 0U && streamInfo.cqIds == 0U && streamInfo.logicCqids == 0U;
    if (isFakeStream) {
        fakeDeviceRes_ = true; // 后续资源注册/任务下发按此标志统一拦截
        HCCL_INFO("[AicpuTsThread][Init] streamType[%d] is host online stream, skip stream init.", streamType_);
    } else if (*isGe950) {
        // 91095初始化streamlite，初始化rtsq接口
        CHK_RET(InitStreamLite(streamParam.streamInfo, hostPhyId));
    } else {
        CHK_RET(InitStream(streamParam));
    }

    // dispatcher归属Thread：随thread创建/销毁，确保(dispatcher, stream)配对稳定，
    // channel复用thread时不会出现同一stream被多个dispatcher交错写入。
    // commId用devId+进程内自增序列保证唯一（uniqueIdStr_为二进制序列，c_str会在首个\0截断，不可直接拼接）
    // GE保序桩线程（fakeDeviceRes_）无真实设备流，不创建thread dispatcher
    if (!fakeDeviceRes_) {
        static std::atomic<uint64_t> threadDispatcherSeq{0};
        threadDispatcherCommId_
            = "hcomm_ts_thread_" + std::to_string(devId_) + "_" + std::to_string(threadDispatcherSeq.fetch_add(1));
        HcclResult dispatcherRet = CreateDispatcherCtx(&threadDispatcherCtx_, devId_, threadDispatcherCommId_.c_str());
        if (dispatcherRet != HCCL_SUCCESS || threadDispatcherCtx_ == nullptr) {
            // 创建失败不阻断thread初始化：任务下发时GetOpDispatcher()会显式报错，保证可诊断
            HCCL_WARNING(
                "[AicpuTsThread][Init] create thread dispatcher failed, ret[%d], commId[%s]",
                static_cast<int>(dispatcherRet), threadDispatcherCommId_.c_str());
            threadDispatcherCtx_ = nullptr;
        } else {
            HCCL_INFO(
                "[AicpuTsThread][Init] thread dispatcher create success, commId[%s]", threadDispatcherCommId_.c_str());
        }
    }

    notifys_.reserve(notifyNum_);

    for (uint32_t idx = 0; idx < notifyNum_; idx++) {
        notifys_.emplace_back(nullptr);
        HcclSignalInfo notifyInfo;
        iss.read(ReinterpretAs<char_t*>(&notifyInfo), sizeof(notifyInfo));
        notifys_[idx].reset(new (std::nothrow) LocalNotify());
        CHK_SMART_PTR_NULL(notifys_[idx]);
        if (*isGe950) {
            CHK_RET(notifys_[idx]->InitNotifyLite(notifyInfo));
            HCCL_INFO(
                "[AicpuTsThread][Init]local notifyLite init success, resId[%u], devId[%u]", notifyInfo.resId,
                notifyInfo.devId);
        } else {
            CHK_RET(notifys_[idx]->Init(notifyInfo, notifyLoadType_));
            HCCL_INFO(
                "[AicpuTsThread][Init]local notifyLite init success, resId[%u], tsId:%d, devId[%u]", notifyInfo.resId,
                notifyInfo.tsId, notifyInfo.devId);
        }
    }

    return HCCL_SUCCESS;
}

HcclResult AicpuTsThread::GetSqHeadAndTail([[maybe_unused]] uint32_t& sqHead, [[maybe_unused]] uint32_t& sqTail) const
{
#ifdef CCL_KERNEL_AICPU

    if (fakeDeviceRes_) { // host侧流导出线程无SQ，视为无任务在途（head==tail）
        sqHead = 0U;
        sqTail = 0U;
        return HCCL_SUCCESS;
    }

    uint32_t sqIds = pImpl_->GetSqId();

    CHK_RET(QuerySqStatusByType(devId_, sqIds, DRV_SQCQ_PROP_SQ_TAIL, sqTail));
    CHK_RET(QuerySqStatusByType(devId_, sqIds, DRV_SQCQ_PROP_SQ_HEAD, sqHead));
#endif
    return HCCL_SUCCESS;
}

bool AicpuTsThread::GetMaster() const { return isMaster_; }

void AicpuTsThread::SetIsMaster(bool isMaster) { isMaster_ = isMaster; }

HcclResult AicpuTsThread::SupplementNotify(uint32_t notifyNum)
{
    HCCL_INFO("[%s]supplement notifyNum[%u], notifyNum_[%u]", __func__, notifyNum, notifyNum_);
    const u32 beginIdx = notifyNum_;
    const u32 allNotifyNum = notifyNum_ + notifyNum;
    notifys_.resize(allNotifyNum);
    auto isGe950 = hcomm::EqualToOrGreaterThan950().value_or(false);

    for (uint32_t idx = beginIdx; idx < allNotifyNum; idx++) {
        notifys_[idx].reset(new (std::nothrow) LocalNotify());
        CHK_SMART_PTR_NULL(notifys_[idx]);
        CHK_RET(notifys_[idx]->Init(notifyLoadType_));
        if (!isGe950) {
            CHK_RET(notifys_[idx]->SetIpc());
        }
        notifyNum_++;
    }

    uniqueIdStr_.clear();
    UpdateUniqueId();
    return HCCL_SUCCESS;
}

HcclResult AicpuTsThread::GetNotifyByUniqueId(u32& notifyNum, std::string& notifyDesc)
{
    CHK_PRT_RET(
        uniqueIdStr_.empty(), HCCL_ERROR("[AicpuTsThread][GetNotifyByUniqueId]uniqueIdStr is empty"), HCCL_E_INTERNAL);
    std::istringstream iss(uniqueIdStr_);
    StreamType streamType = StreamType::STREAM_TYPE_RESERVED;
    NotifyLoadType notifyLoadType = NotifyLoadType::HOST_NOTIFY;
    uint32_t hostPhyId = 0;
    HcclStreamParam streamParam;
    iss.read(ReinterpretAs<char_t*>(&streamType), sizeof(streamType));
    iss.read(ReinterpretAs<char_t*>(&notifyLoadType), sizeof(notifyLoadType));
    iss.read(ReinterpretAs<char_t*>(&hostPhyId), sizeof(hostPhyId));
    iss.read(ReinterpretAs<char_t*>(&notifyNum), sizeof(notifyNum));
    iss.read(ReinterpretAs<char_t*>(&streamParam), sizeof(streamParam));

    // 序列化信息
    std::ostringstream oss;
    for (uint32_t idx = 0; idx < notifyNum; idx++) {
        HcclSignalInfo notifyInfo;
        iss.read(ReinterpretAs<char_t*>(&notifyInfo), sizeof(notifyInfo));
        HCCL_INFO(
            "[AicpuTsThread][%s]get local notify data success, resId[%u], tsId:%d, devId[%u]", __func__,
            notifyInfo.resId, notifyInfo.tsId, notifyInfo.devId);
        oss.write(ReinterpretAs<const char_t*>(&notifyInfo), sizeof(notifyInfo));
    }

    notifyDesc = oss.str();
    return HCCL_SUCCESS;
}

HcclResult AicpuTsThread::SupplementNotify(u32 notifyNum, const std::string& notifyDesc)
{
    if (notifyNum <= notifyNum_) {
        HCCL_WARNING("[%s]supplement notifyNum[%u], notifyNum_[%u]", __func__, notifyNum, notifyNum_);
        return HCCL_SUCCESS;
    }
    HCCL_INFO("[%s]supplement notifyNum[%u], notifyNum_[%u]", __func__, notifyNum, notifyNum_);

    std::istringstream iss(notifyDesc);
    const u32 beginIdx = notifyNum_;
    notifys_.resize(notifyNum);
    auto isGe950 = hcomm::EqualToOrGreaterThan950().value_or(false);
    for (uint32_t idx = 0; idx < beginIdx; idx++) {
        HcclSignalInfo notifyInfo;
        iss.read(ReinterpretAs<char_t*>(&notifyInfo), sizeof(notifyInfo));
        HCCL_INFO(
            "[AicpuTsThread][SupplementNotify]skip init, resId[%u], tsId:%d, devId[%u]", notifyInfo.resId,
            notifyInfo.tsId, notifyInfo.devId);
    }

    for (uint32_t idx = beginIdx; idx < notifyNum; idx++) {
        HcclSignalInfo notifyInfo;
        iss.read(ReinterpretAs<char_t*>(&notifyInfo), sizeof(notifyInfo));
        notifys_[idx].reset(new (std::nothrow) LocalNotify());
        CHK_SMART_PTR_NULL(notifys_[idx]);
        if (isGe950) {
            CHK_RET(notifys_[idx]->InitNotifyLite(notifyInfo));
            HCCL_INFO(
                "[AicpuTsThread][SupplementNotify]local notifyLite init success, resId[%u], devId[%u]",
                notifyInfo.resId, notifyInfo.devId);
        } else {
            CHK_RET(notifys_[idx]->Init(notifyInfo, notifyLoadType_));
            HCCL_INFO(
                "[AicpuTsThread][SupplementNotify]local notifyLite init success, resId[%u], tsId:%d, devId[%u]",
                notifyInfo.resId, notifyInfo.tsId, notifyInfo.devId);
        }
        notifyNum_++;
    }
    return HCCL_SUCCESS;
}

HcclResult AicpuTsThread::SetCheckExecStatusCallback(std::function<HcclResult(bool)> callback)
{
    Hccl::StreamLite* streamLite = static_cast<Hccl::StreamLite*>(GetStreamLitePtr());
    CHK_PTR_NULL(streamLite);
    Hccl::RtsqBase* rtsq = streamLite->GetRtsq();
    CHK_PTR_NULL(rtsq);
    rtsq->SetCheckExecStatusCallback(callback);
    return HCCL_SUCCESS;
}

Hccl::TaskInfoCircularQueue* AicpuTsThread::GetTaskInfos() const
{
    Hccl::StreamLite* streamLite = static_cast<Hccl::StreamLite*>(GetStreamLitePtr());
    if (streamLite == nullptr) {
        return nullptr;
    }
    return streamLite->GetTaskInfos();
}

HcclResult AicpuTsThread::GetTaskInfoCount(u32& count) const
{
    Hccl::StreamLite* streamLite = static_cast<Hccl::StreamLite*>(GetStreamLitePtr());
    CHK_PTR_NULL(streamLite);
    Hccl::TaskInfoCircularQueue* taskInfos = streamLite->GetTaskInfos();
    count = static_cast<u32>(taskInfos->GetCount());
    return HCCL_SUCCESS;
}

void AicpuTsThread::SetReportStreamTaskCallback(std::function<void(Hccl::TaskInfoCircularQueue*)> callback) const
{
    Hccl::StreamLite* streamLite = static_cast<Hccl::StreamLite*>(GetStreamLitePtr());
    if (streamLite != nullptr) {
        streamLite->SetReportStreamTaskCallback(std::move(callback));
    }
}

void AicpuTsThread::SetGetLatestDfxOpInfoCallback(std::function<const void*()> callback) const
{
    Hccl::StreamLite* streamLite = static_cast<Hccl::StreamLite*>(GetStreamLitePtr());
    if (streamLite != nullptr) {
        streamLite->SetGetLatestDfxOpInfoCallback(std::move(callback));
    }
}
} // namespace hccl
