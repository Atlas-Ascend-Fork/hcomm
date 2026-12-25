/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "cpu_task_pipe.h"
#include <chrono>
#include <thread>
#include "common/cast_utils_pub.h"
#include "cpu_abort_flag.h"
#include "dpu_queue_copy.h"
#include "flush_manager.h"
#include "log.h"
#include "securec.h"
#include "driver/ascend_hal.h"
#include "hcomm_primitives.h"
#include "acl/acl_rt.h"
#include "dfx/res_pub.h"
#include "common/cast_utils_pub.h"

namespace hccl {

namespace {
    constexpr uint32_t DPU_QUEUE_WAIT_INTERVAL_US = 1;

    uint32_t ToDfxOpIndex(const DpuSqe& sqe)
    {
        if (sqe.userDfxData == DPU_SQE_DFX_DATA_NONE) {
            return TASK_DFX_OP_INDEX_INVALID;
        }
        return static_cast<uint32_t>(sqe.userDfxData);
    }

    uint32_t ToDfxAicpuTaskId(const DpuSqe& sqe)
    {
        if (sqe.userDfxData == DPU_SQE_DFX_DATA_NONE) {
            return TASK_DFX_AICPU_TASK_ID_INVALID;
        }
        return static_cast<uint32_t>(sqe.userDfxData >> 32);
    }
} // namespace

HcclResult CpuTaskPipe::Init(const DpuSyncLayout& layout)
{
    if (layout.sqMeta == 0 || layout.sqElem == 0 || layout.cqMeta == 0 || layout.cqElem == 0) {
        HCCL_ERROR("[CpuTaskPipe][%s] layout is null", __func__);
        return HCCL_E_PARA;
    }
    if (layout.sqDepth == 0 || (layout.sqDepth & (layout.sqDepth - 1U)) != 0 || layout.cqDepth == 0
        || layout.elemSize != DPU_SQE_SIZE) {
        HCCL_ERROR(
            "[CpuTaskPipe][%s] invalid layout: sqDepth[%u] cqDepth[%u] elemSize[%u]", __func__, layout.sqDepth,
            layout.cqDepth, layout.elemSize);
        return HCCL_E_PARA;
    }

    // DpuShmemMgr::Alloc 只清零首字节，游标与算子序号必须在此显式清零，否则是上一轮的垃圾值
    auto zero = [](uint64_t addr, uint64_t bytes) -> HcclResult {
        if (memset_s(ReinterpretAs<void*>(addr), bytes, 0, bytes) != EOK) {
            return HCCL_E_INTERNAL;
        }
        return HCCL_SUCCESS;
    };
    CHK_RET(zero(layout.sqMeta, sizeof(DpuSqMeta)));
    CHK_RET(zero(layout.cqMeta, sizeof(DpuCqMeta)));

    layout_ = layout;

    DpuSqMeta* sqMeta = SqMeta();
    DpuCqMeta* cqMeta = CqMeta();
    sqMeta->depth = layout.sqDepth;
    sqMeta->elemSize = layout.elemSize;
    cqMeta->depth = layout.cqDepth;
    cqMeta->elemSize = layout.elemSize;

    inited_ = true;
    HCCL_INFO(
        "[CpuTaskPipe][%s] sqMeta[0x%llx] sqElem[0x%llx] cqMeta[0x%llx] cqElem[0x%llx] sqDepth[%u] cqDepth[%u]",
        __func__, static_cast<unsigned long long>(layout.sqMeta), static_cast<unsigned long long>(layout.sqElem),
        static_cast<unsigned long long>(layout.cqMeta), static_cast<unsigned long long>(layout.cqElem), layout.sqDepth,
        layout.cqDepth);
    return HCCL_SUCCESS;
}

HcclResult CpuTaskPipe::Run()
{
    if (!inited_) {
        HCCL_ERROR("[CpuTaskPipe][%s] pipe is not inited", __func__);
        return HCCL_E_INTERNAL;
    }

    hccl::ScopedCpuAbortFlag abortGuard(&abortFlag_);
    const HcclResult ret = RunLoop();
    hasExited_.store(true, std::memory_order_release);
    return ret;
}

HcclResult CpuTaskPipe::RunLoop()
{
    HCCL_RUN_INFO("[CpuTaskPipe][%s] start polling SQ", __func__);
    for (;;) {
        if (destroyFlag_.load(std::memory_order_acquire)) {
            ReportAllDfx();
            destroyFlag_.store(false, std::memory_order_release);
            HCCL_RUN_INFO("[CpuTaskPipe][%s] recv destroy request, exit", __func__);
            return HCCL_SUCCESS;
        }

        if (abortFlag_.load(std::memory_order_acquire)) {
            CHK_RET(ResetSq());
            ReportAllDfx();
            abortFlag_.store(false, std::memory_order_release);
            HCCL_RUN_INFO("[CpuTaskPipe][%s] recv abort request, SQ cleared", __func__);
            continue;
        }

        const uint32_t pi = ReadU32(&SqMeta()->pi);
        const uint32_t ci = ReadU32(&SqMeta()->ci);
        if (pi == ci) {
            std::this_thread::sleep_for(std::chrono::microseconds(DPU_QUEUE_WAIT_INTERVAL_US));
            continue;
        }

        DpuSqe sqe{};
        CopyQueueElem(&sqe, SqeAt(ci % layout_.sqDepth));
        HcclResult ret = ExecuteByOpKind(sqe);
        // 本条任务的标识只在本条执行期间有效，离开即清，非执行路径的回调才不会挂错
        ClearDfxCurrTask();
        if (ret == HCCL_E_SUSPENDING) {
            HCCL_RUN_INFO("[CpuTaskPipe][%s] task suspended, taskId[%u]", __func__, sqe.taskId);
            continue;
        }
        if (ret != HCCL_SUCCESS) {
            const bool isReplayableOp
                = (sqe.opKind == DPU_OP_CHANNEL_WRITE_NBI || sqe.opKind == DPU_OP_CHANNEL_WRITE_REDUCE_WITH_NOTIFY);
            if (ret == HCCL_E_AGAIN && isReplayableOp && againRetryCnt_ < DPU_AGAIN_MAX_DRAIN_RETRY) {
                const ChannelHandle channel = (sqe.opKind == DPU_OP_CHANNEL_WRITE_NBI) ?
                                                  sqe.u.channelWrite.channelHandle :
                                                  sqe.u.channelWriteReduceWithNotify.channelHandle;
                const int32_t drainRet = HcommChannelDrainOnThread(0, channel);
                if (drainRet != HCCL_SUCCESS) {
                    HCCL_ERROR(
                        "[CpuTaskPipe][%s] reclaim WQE by drain failed, ret[%d], taskId[%u]", __func__, drainRet,
                        sqe.taskId);
                } else {
                    ++againRetryCnt_;
                    std::this_thread::sleep_for(std::chrono::microseconds(DPU_QUEUE_WAIT_INTERVAL_US));
                    continue;
                }
            }
            // 任何失败都要回执：CQ 是队列唯一的失败通知通道，漏掉这一格上层只能看到后续操作超时
            const uint32_t cqeStreamId = ResolveCqeStreamId(sqe);
            const uint32_t opIndex = ToDfxOpIndex(sqe);
            HCCL_ERROR(
                "[CpuTaskPipe][%s] dpu task failed, opKind[%u], taskId[%u], streamId[%u], opIndex[%u], "
                "aicpuTaskId[%u], cpuWaitAicpuNotifyId[%u], ret[%d]",
                __func__, static_cast<uint32_t>(sqe.opKind), sqe.taskId, ConvertToReportDfxId(cqeStreamId), opIndex,
                ToDfxAicpuTaskId(sqe), sqe.cpuWaitAicpuNotifyId, static_cast<int32_t>(ret));
            DpuCqe cqe{};
            cqe.hcclErrCode = static_cast<int32_t>(ret);
            cqe.taskId = sqe.taskId;
            cqe.streamId = cqeStreamId;
            cqe.cpuWaitAicpuNotifyId = sqe.cpuWaitAicpuNotifyId;
            RecordDpuException(cqe, opIndex);
            (void)PushCqe(cqe);
            return ret;
        }
        againRetryCnt_ = 0;
        WriteU32(&SqMeta()->ci, ci + 1U);
    }
    return HCCL_SUCCESS;
}

HcclResult CpuTaskPipe::ResetSq()
{
    // SQ 元素区与 pi/ci 仍落共享内存（生产侧是 device 侧 AICPU，跨地址空间），故照旧走共享内存写
    const uint64_t sqElemBytes = static_cast<uint64_t>(layout_.sqDepth) * layout_.elemSize;
    if (memset_s(ReinterpretAs<void*>(layout_.sqElem), sqElemBytes, 0, sqElemBytes) != EOK) {
        HCCL_ERROR("[CpuTaskPipe][%s] clear SQ elem failed", __func__);
        return HCCL_E_INTERNAL;
    }
    WriteU32(&SqMeta()->pi, 0);
    WriteU32(&SqMeta()->ci, 0);
    againRetryCnt_ = 0;
    HCCL_INFO("[CpuTaskPipe][%s] SQ cleared, pi/ci reset", __func__);
    return HCCL_SUCCESS;
}

HcclResult CpuTaskPipe::PushCqe(const DpuCqe& cqe)
{
    if (!inited_) {
        return HCCL_E_INTERNAL;
    }
    const uint32_t pi = ReadU32(&CqMeta()->pi);
    const uint32_t ci = ReadU32(&CqMeta()->ci);
    // CQ 满则丢弃本事件
    if (pi - ci >= layout_.cqDepth) {
        HCCL_WARNING("[CpuTaskPipe][%s] cq full, drop cqe of taskId[%u]", __func__, cqe.taskId);
        return HCCL_SUCCESS;
    }
    CopyQueueElem(CqeAt(pi % layout_.cqDepth), &cqe);
    WriteU32(&CqMeta()->pi, pi + 1U);
    return HCCL_SUCCESS;
}

void CpuTaskPipe::RecordDpuException(const DpuCqe& cqe, uint32_t opIndex)
{
    if (!inited_) {
        return;
    }
    DpuCqMeta* meta = CqMeta();
    WriteU32(&meta->errTaskId, cqe.taskId);
    WriteU32(&meta->errStreamId, cqe.streamId);
    WriteU32(&meta->errOpIndex, opIndex);
    // 错误码最后写：读侧见到非 0 即说明其余字段已经落全
    WriteU32(&meta->errCode, static_cast<uint32_t>(cqe.hcclErrCode));
}

bool CpuTaskPipe::GetDpuException(uint32_t& errCode, uint32_t& taskId, uint32_t& streamId, uint32_t& opIndex) const
{
    if (!inited_) {
        return false;
    }
    DpuCqMeta* meta = CqMeta();
    const uint32_t code = ReadU32(&meta->errCode);
    if (code == 0) {
        return false;
    }
    errCode = code;
    taskId = ReadU32(&meta->errTaskId);
    streamId = ReadU32(&meta->errStreamId);
    opIndex = ReadU32(&meta->errOpIndex);
    return true;
}

void CpuTaskPipe::ClearDpuException()
{
    if (!inited_) {
        return;
    }
    WriteU32(&CqMeta()->errCode, 0);
}

bool CpuTaskPipe::GetDfxCurrOpIndex(uint32_t& opIndex) const
{
    const uint32_t index = dfxCurrOpIndex_.load(std::memory_order_acquire);
    if (index == TASK_DFX_OP_INDEX_INVALID) {
        return false;
    }
    opIndex = index;
    return true;
}

uint32_t CpuTaskPipe::GetDfxCurrAicpuTaskId() const { return dfxCurrAicpuTaskId_.load(std::memory_order_acquire); }

bool CpuTaskPipe::GetDfxCurrTask(uint32_t& streamId, uint32_t& taskId) const
{
    const uint32_t invalidId = static_cast<uint32_t>(DPU_DFX_TASK_ID_INVALID);
    const uint32_t id = dfxCurrTaskId_.load(std::memory_order_acquire);
    if (id == invalidId || dpuStreamId_ == invalidId) {
        return false;
    }
    streamId = dpuStreamId_;
    taskId = id;
    return true;
}

void CpuTaskPipe::SetDfxCurrTask(const DpuSqe& sqe)
{
    // 先写算子序再写任务号：读到有效任务号时，算子序一定已经是本条的值
    dfxCurrOpIndex_.store(ToDfxOpIndex(sqe), std::memory_order_release);
    dfxCurrAicpuTaskId_.store(ToDfxAicpuTaskId(sqe), std::memory_order_release);
    dfxCurrTaskId_.store(sqe.taskId, std::memory_order_release);
}

void CpuTaskPipe::ClearDfxCurrTask()
{
    // 先清任务号：读侧以它为有效性判据，清掉即不再读算子序
    dfxCurrTaskId_.store(static_cast<uint32_t>(DPU_DFX_TASK_ID_INVALID), std::memory_order_release);
    dfxCurrOpIndex_.store(TASK_DFX_OP_INDEX_INVALID, std::memory_order_release);
    dfxCurrAicpuTaskId_.store(TASK_DFX_AICPU_TASK_ID_INVALID, std::memory_order_release);
}

uint32_t CpuTaskPipe::ResolveCqeStreamId(const DpuSqe& sqe) const
{
    uint64_t channelHandle = DPU_CHANNEL_NONE;
    switch (sqe.opKind) {
        case DPU_OP_CHANNEL_NOTIFY_WAIT:
            channelHandle = sqe.u.channelNotifyWait.channelHandle;
            break;
        case DPU_OP_CHANNEL_NOTIFY_RECORD:
            channelHandle = sqe.u.channelNotifyRecord.channelHandle;
            break;
        case DPU_OP_CHANNEL_WRITE_NBI:
            channelHandle = sqe.u.channelWrite.channelHandle;
            break;
        case DPU_OP_CHANNEL_WRITE_WITH_NOTIFY_NBI:
            channelHandle = sqe.u.channelWriteWithNotify.channelHandle;
            break;
        case DPU_OP_CHANNEL_WRITE_REDUCE_WITH_NOTIFY:
            channelHandle = sqe.u.channelWriteReduceWithNotify.channelHandle;
            break;
        case DPU_OP_CHANNEL_DRAIN:
        case DPU_OP_CHANNEL_FENCE:
            channelHandle = sqe.u.channelDrainOrFence.channelHandle;
            break;
        default:
            return dpuStreamId_;
    }
    if (channelHandle == DPU_CHANNEL_NONE) {
        return dpuStreamId_;
    }
    auto resolve = GetChannelDfxId();
    if (!resolve) {
        return dpuStreamId_;
    }
    const uint32_t mapped = resolve(channelHandle);
    return (mapped == TASK_DFX_INVALID_STREAM_ID) ? dpuStreamId_ : mapped;
}

uint32_t CpuTaskPipe::ConvertToReportDfxId(uint32_t dfxId) const
{
    std::function<uint32_t(uint32_t)> convert;
    {
        std::lock_guard<std::mutex> lock(dfxReporterMtx_);
        convert = dfxReporter_.convertToReportDfxId;
    }
    return convert ? convert(dfxId) : dfxId;
}

HcclResult CpuTaskPipe::ExecuteByOpKind(const DpuSqe& sqe)
{
    SetDfxCurrTask(sqe);
    switch (sqe.opKind) {
        case DPU_OP_THREAD_NOTIFY_WAIT:
            return ExecuteThreadNotifyWait(sqe.u.threadNotifyWait);
        case DPU_OP_THREAD_NOTIFY_RECORD_TO_DPU:
            return ExecuteThreadNotifyRecordToDpu(sqe.u.threadNotifyRecordToDpu);
        case DPU_OP_THREAD_NOTIFY_RECORD_TO_NPU:
            return ExecuteThreadNotifyRecordToNpu(sqe.u.threadNotifyRecordToNpu);
        case DPU_OP_CHANNEL_NOTIFY_WAIT:
            return ExecuteChannelNotifyWait(sqe.u.channelNotifyWait);
        case DPU_OP_CHANNEL_NOTIFY_RECORD:
            return ExecuteChannelNotifyRecord(sqe.u.channelNotifyRecord);
        case DPU_OP_CHANNEL_WRITE_NBI:
            return ExecuteChannelWriteNbi(sqe.u.channelWrite);
        case DPU_OP_CHANNEL_WRITE_WITH_NOTIFY_NBI:
            return ExecuteChannelWriteWithNotifyNbi(sqe.u.channelWriteWithNotify);
        case DPU_OP_CHANNEL_WRITE_REDUCE_WITH_NOTIFY:
            return ExecuteChannelWriteReduceWithNotify(sqe.u.channelWriteReduceWithNotify);
        case DPU_OP_CHANNEL_DRAIN:
            return ExecuteChannelDrain(sqe.u.channelDrainOrFence);
        case DPU_OP_CHANNEL_FENCE:
            return ExecuteChannelFence(sqe.u.channelDrainOrFence);
        case DPU_OP_COMM_FENCE:
            return ExecuteFence();
        case DPU_OP_LOCAL_COPY:
            return ExecuteLocalCopy(sqe.u.localCopy);
        default:
            HCCL_WARNING(
                "[CpuTaskPipe][%s] opKind[0x%x] taskId[%u] is not supported in control plane", __func__, sqe.opKind,
                sqe.taskId);
            return HCCL_E_NOT_SUPPORT;
    }
}

/**
 * @brief 模拟器 LD_PRELOAD 桩（libhccl_proxy_level2）的劫持锚点：被劫持的是 libccl_dpu.so 内部对
 *        本符号的调用，ccl_dpu.map 独占导出；刻意不登记 hcomm.map、不进 include/ 对外头，非公共 API。
 * @note 符号名与形参类型/顺序即跨 so ABI，不得增删重排；Release 不挂 -Wl,-Bsymbolic 才可被桩抢占；
 *       与调用点同文件，noinline/noclone 防止内联与 IPA 克隆重定向绕开 PLT，属性属劫持契约不得移除；
 *       deviceId 与 threadHandle（CpuThread 对象地址，host 形态句柄）仅供桩识别线程，真身不消费。
 */
extern "C" __attribute__((visibility("default"), noinline, noclone)) HcclResult HcommCpuThreadNotifyWaitHook(
    uint8_t* notifyBase, uint32_t notifyNum, uint32_t notifyIdx, uint32_t timeOut, const std::atomic<bool>* abortFlag,
    uint32_t, ThreadHandle)
{
    if (notifyBase == nullptr) {
        HCCL_ERROR("[CpuTaskPipe][%s] notify shmem is not set", __func__);
        return HCCL_E_PARA;
    }

    if (abortFlag == nullptr) {
        HCCL_ERROR("[CpuTaskPipe][%s] abortFlag is null", __func__);
        return HCCL_E_PARA;
    }

    if (notifyIdx >= notifyNum) {
        HCCL_ERROR("[CpuTaskPipe][%s] notifyIdx[%u] out of range, capacity[%u]", __func__, notifyIdx, notifyNum);
        return HCCL_E_PARA;
    }
    uint8_t* const notifyAddr = notifyBase + notifyIdx;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(timeOut);
    while (true) {
        if (__atomic_load_n(notifyAddr, __ATOMIC_ACQUIRE) == 1U) {
            __atomic_store_n(notifyAddr, 0U, __ATOMIC_RELEASE);
            return HCCL_SUCCESS;
        }
        if (abortFlag->load(std::memory_order_acquire)) {
            HCCL_RUN_INFO(
                "[CpuTaskPipe][%s] recv abort request during notify wait, notifyIdx[%u]", __func__, notifyIdx);
            return HCCL_E_SUSPENDING;
        }
        std::this_thread::sleep_for(std::chrono::microseconds(DPU_QUEUE_WAIT_INTERVAL_US));

        if (timeOut != 0 && std::chrono::steady_clock::now() >= deadline) {
            HCCL_ERROR(
                "[CpuTaskPipe][%s] timeout, notifyIdx[%u], notifyAddr[%p], timeout[%u]s", __func__, notifyIdx,
                notifyAddr, timeOut);
            return HCCL_E_TIMEOUT;
        }
    }
}

HcclResult CpuTaskPipe::ExecuteThreadNotifyWait(const DpuThreadNotifyWaitInfo& info) const
{
    const uint64_t dfxBeginTime = NowForDfx();
    const HcclResult ret = HcommCpuThreadNotifyWaitHook(
        notifyAddr_, notifyNum_, info.notifyIdx, info.timeOut, &abortFlag_, devId_, threadHandle_);
    // 上报放在调用侧：hook 是跨 so ABI，桩替换后上报仍要生效
    ReportDfxNotifyTask(
        Hccl::TaskParamType::TASK_DPU_THREAD_NOTIFY_WAIT, NotifyDfxIdByIndex(info.notifyIdx), dfxBeginTime, NowForDfx(),
        ret != HCCL_SUCCESS);
    return ret;
}

HcclResult CpuTaskPipe::ExecuteThreadNotifyRecordToDpu(const DpuThreadNotifyRecordToDpuInfo& info) const
{
    const uint64_t dfxBeginTime = NowForDfx();
    const uint64_t dfxNotifyId = info.notifyId;
    if (notifyAddr_ == nullptr) {
        HCCL_ERROR("[CpuTaskPipe][%s] notify shmem is not set", __func__);
        ReportDfxNotifyTask(
            Hccl::TaskParamType::TASK_DPU_THREAD_NOTIFY_RECORD, dfxNotifyId, dfxBeginTime, NowForDfx(), true);
        return HCCL_E_INTERNAL;
    }
    const uintptr_t dst = static_cast<uintptr_t>(info.addr);
    const uintptr_t base = ReinterpretAs<uintptr_t>(notifyAddr_);
    if (dst < base || dst - base >= notifyNum_) {
        HCCL_ERROR(
            "[CpuTaskPipe][%s] notify addr[0x%llx] out of range, notifyId[%u], base[0x%llx] capacity[%u]", __func__,
            static_cast<unsigned long long>(info.addr), info.notifyId, static_cast<unsigned long long>(base),
            notifyNum_);
        ReportDfxNotifyTask(
            Hccl::TaskParamType::TASK_DPU_THREAD_NOTIFY_RECORD, dfxNotifyId, dfxBeginTime, NowForDfx(), true);
        return HCCL_E_PARA;
    }
    WriteU8(ReinterpretAs<uint8_t*>(info.addr), 1U);
    ReportDfxNotifyTask(
        Hccl::TaskParamType::TASK_DPU_THREAD_NOTIFY_RECORD, dfxNotifyId, dfxBeginTime, NowForDfx(), false);
    return HCCL_SUCCESS;
}

HcclResult CpuTaskPipe::ExecuteThreadNotifyRecordToNpu(const DpuThreadNotifyRecordToNpuInfo& info) const
{
    const uint64_t dfxBeginTime = NowForDfx();
    struct halResourceIdInputInfo in {};
    in.type = DRV_NOTIFY_ID;
    in.tsId = 0;
    in.resourceId = info.notifyId;
    struct halResourceConfigInfo para {};
    para.prop = DRV_ID_RECORD;
    para.value[0] = 1;
    drvError_t ret = halResourceConfig(logicDevId_, &in, &para);
    if (ret != DRV_ERROR_NONE) {
        HCCL_ERROR(
            "[CpuTaskPipe][%s] notify record to npu failed, logicDevId[%u], notifyId[%u], ret[%d]", __func__,
            logicDevId_, info.notifyId, ret);
        ReportDfxNotifyTask(
            Hccl::TaskParamType::TASK_DPU_THREAD_NOTIFY_RECORD, info.notifyId, dfxBeginTime, NowForDfx(), true);
        return HCCL_E_INTERNAL;
    }
    ReportDfxNotifyTask(
        Hccl::TaskParamType::TASK_DPU_THREAD_NOTIFY_RECORD, info.notifyId, dfxBeginTime, NowForDfx(), false);
    // 临时方案：上报时机挂在完成 record 上（与 legacy 对齐），后续按算子边界统一演进
    ReportAllDfx();
    return HCCL_SUCCESS;
}

void CpuTaskPipe::ReportDfxTask(Hccl::TaskParam& taskParam) const
{
    auto report = GetDfxReport();
    if (!report) {
        return;
    }
    TaskDfxCtx ctx{};
    ctx.valid = GetDfxCurrTask(ctx.streamId, ctx.taskId);
    if (!ctx.valid) {
        ctx.streamId = dpuStreamId_;
    } else {
        (void)GetDfxCurrOpIndex(ctx.opIndex);
        ctx.aicpuTaskId = dfxCurrAicpuTaskId_.load(std::memory_order_acquire);
    }
    report(taskParam, taskParam.isFailed, ctx);
}

uint64_t CpuTaskPipe::NotifyDfxIdByIndex(uint32_t notifyIdx) const
{
    if (notifyIds_ == nullptr || notifyIdx >= notifyNum_) {
        return DFX_INVALID_U64;
    }
    return notifyIds_[notifyIdx];
}

void CpuTaskPipe::ReportDfxNotifyTask(
    Hccl::TaskParamType taskType, uint64_t notifyId, uint64_t beginTime, uint64_t endTime, bool isFailed) const
{
    Hccl::TaskParam taskParam{};
    taskParam.taskType = taskType;
    taskParam.taskPara.Notify.notifyID = (notifyId == static_cast<uint64_t>(INVALID_U32)) ? DFX_INVALID_U64 : notifyId;
    taskParam.taskPara.Notify.value = 1U;
    taskParam.beginTime = beginTime;
    taskParam.endTime = endTime;
    taskParam.isFailed = isFailed;
    ReportDfxTask(taskParam);
}

void CpuTaskPipe::ReportDfxLocalCopy(
    const DpuLocalCopyInfo& info, uint64_t beginTime, uint64_t endTime, bool isFailed) const
{
    Hccl::TaskParam taskParam{};
    taskParam.taskType = Hccl::TaskParamType::TASK_SDMA;
    taskParam.taskPara.DMA.src = reinterpret_cast<const void*>(info.src);
    taskParam.taskPara.DMA.dst = reinterpret_cast<const void*>(info.dst);
    taskParam.taskPara.DMA.size = info.len;
    taskParam.taskPara.DMA.notifyID = DFX_INVALID_U64;
    taskParam.taskPara.DMA.linkType = Hccl::DfxLinkType::ONCHIP;
    taskParam.taskPara.DMA.dmaOp = Hccl::DmaOp::HCCL_DMA_READ;
    taskParam.beginTime = beginTime;
    taskParam.endTime = endTime;
    taskParam.isFailed = isFailed;
    ReportDfxTask(taskParam);
}

void CpuTaskPipe::ReportDfxThreadFence(uint64_t beginTime, uint64_t endTime, bool isFailed) const
{
    Hccl::TaskParam taskParam{};
    taskParam.taskType = Hccl::TaskParamType::TASK_DPU_THREAD_FENCE;
    taskParam.beginTime = beginTime;
    taskParam.endTime = endTime;
    taskParam.isFailed = isFailed;
    ReportDfxTask(taskParam);
}

HcclResult CpuTaskPipe::ExecuteChannelNotifyWait(const DpuChannelNotifyWaitInfo& info) const
{
    const int32_t ret = HcommChannelNotifyWaitOnThread(0, info.channelHandle, info.notifyIdx, info.timeOut);
    if (ret != HCCL_SUCCESS) {
        HCCL_ERROR("[CpuTaskPipe][%s] channel notify wait failed, ret[%d]", __func__, ret);
        return static_cast<HcclResult>(ret);
    }
    return HCCL_SUCCESS;
}

HcclResult CpuTaskPipe::ExecuteChannelNotifyRecord(const DpuChannelNotifyRecordInfo& info) const
{
    const int32_t ret = HcommChannelNotifyRecordOnThread(0, info.channelHandle, info.notifyIdx);
    if (ret != HCCL_SUCCESS) {
        HCCL_ERROR("[CpuTaskPipe][%s] channel notify record failed, ret[%d]", __func__, ret);
        return static_cast<HcclResult>(ret);
    }
    return HCCL_SUCCESS;
}

HcclResult CpuTaskPipe::ExecuteChannelWriteNbi(const DpuChannelWriteInfo& info) const
{
    const int32_t ret = HcommWriteNbiOnThread(
        0, info.channelHandle, ReinterpretAs<void*>(info.dstAddr), ReinterpretAs<const void*>(info.srcAddr), info.len);
    if (ret != HCCL_SUCCESS) {
        HCCL_ERROR("[CpuTaskPipe][%s] channel write nbi failed, ret[%d]", __func__, ret);
        return static_cast<HcclResult>(ret);
    }
    return HCCL_SUCCESS;
}

HcclResult CpuTaskPipe::ExecuteChannelWriteWithNotifyNbi(const DpuChannelWriteWithNotifyInfo& info) const
{
    const int32_t ret = HcommWriteWithNotifyNbiOnThread(
        0, info.channelHandle, ReinterpretAs<void*>(info.dstAddr), ReinterpretAs<const void*>(info.srcAddr), info.len,
        info.notifyIdx);
    if (ret != HCCL_SUCCESS) {
        HCCL_ERROR("[CpuTaskPipe][%s] channel write with notify nbi failed, ret[%d]", __func__, ret);
        return static_cast<HcclResult>(ret);
    }
    return HCCL_SUCCESS;
}

HcclResult CpuTaskPipe::ExecuteChannelWriteReduceWithNotify(const DpuChannelWriteReduceWithNotifyInfo& info) const
{
    const int32_t ret = HcommWriteReduceWithNotifyOnThread(
        0, info.channelHandle, ReinterpretAs<void*>(info.dstAddr), ReinterpretAs<const void*>(info.srcAddr), info.count,
        static_cast<HcommDataType>(info.dataType), static_cast<HcommReduceOp>(info.reduceOp), info.notifyIdx);
    if (ret != HCCL_SUCCESS) {
        HCCL_ERROR("[CpuTaskPipe][%s] channel write reduce with notify failed, ret[%d]", __func__, ret);
        return static_cast<HcclResult>(ret);
    }
    return HCCL_SUCCESS;
}

HcclResult CpuTaskPipe::ExecuteChannelDrain(const DpuChannelDrainOrFenceInfo& info) const
{
    const int32_t ret = HcommChannelDrainOnThread(0, info.channelHandle);
    if (ret != HCCL_SUCCESS) {
        HCCL_ERROR("[CpuTaskPipe][%s] channel drain failed, ret[%d]", __func__, ret);
        return static_cast<HcclResult>(ret);
    }
    return HCCL_SUCCESS;
}

HcclResult CpuTaskPipe::ExecuteChannelFence(const DpuChannelDrainOrFenceInfo& info) const
{
    const int32_t ret = HcommChannelFenceOnThread(0, info.channelHandle);
    if (ret != HCCL_SUCCESS) {
        HCCL_ERROR("[CpuTaskPipe][%s] channel fence failed, ret[%d]", __func__, ret);
        return static_cast<HcclResult>(ret);
    }
    return HCCL_SUCCESS;
}

HcclResult CpuTaskPipe::ExecuteFence() const
{
    const uint64_t dfxBeginTime = NowForDfx();
    const HcclResult ret = Hccl::FlushManager::GetInstance().Flush();
    ReportDfxThreadFence(dfxBeginTime, NowForDfx(), ret != HCCL_SUCCESS);
    if (ret != HCCL_SUCCESS) {
        HCCL_ERROR("[CpuTaskPipe][%s] fence failed, ret[%d]", __func__, ret);
        return ret;
    }
    return HCCL_SUCCESS;
}

HcclResult CpuTaskPipe::ExecuteLocalCopy(const DpuLocalCopyInfo& info) const
{
    const uint64_t dfxBeginTime = NowForDfx();
    aclError ret = aclrtMemcpy(
        ReinterpretAs<void*>(info.dst), info.len, ReinterpretAs<const void*>(info.src), info.len,
        ACL_MEMCPY_DEVICE_TO_DEVICE);
    if (info.len != 0) {
        ReportDfxLocalCopy(info, dfxBeginTime, NowForDfx(), ret != ACL_SUCCESS);
    }
    if (ret != ACL_SUCCESS) {
        HCCL_ERROR(
            "[CpuTaskPipe][%s] local copy failed, ret[%d], dst[0x%llx], src[0x%llx], len[%llu].", __func__, ret,
            info.dst, info.src, info.len);
        return HCCL_E_INTERNAL;
    }
    return HCCL_SUCCESS;
}

void CpuTaskPipe::WriteU8(uint8_t* dst, uint8_t value) { __atomic_store_n(dst, value, __ATOMIC_RELEASE); }

uint32_t CpuTaskPipe::ReadU32(const uint32_t* src) { return __atomic_load_n(src, __ATOMIC_ACQUIRE); }

void CpuTaskPipe::WriteU32(uint32_t* dst, uint32_t value) { __atomic_store_n(dst, value, __ATOMIC_RELEASE); }

} // namespace hccl
