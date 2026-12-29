/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "hcclCommTaskExceptionLite.h"
#include "dfx/device/dfx_res_pub.h"
#include "dfx/res_pub.h"
#include "dpu_task_exception_lite.h"
#include "adapter_hal_pub.h"
#include "cpu_device_thread.h"
#include "cpu_device_thread_registry.h"
#include "error_message_v2.h"
#include "stream_lite.h"
#include "comm_engine/thread/device/device_thread_pub.h"
#include "hcomm_task_scheduler_error.h"
#include "dfx/hcomm_exception_execute_callback_pub.h"
#include "task_param.h"
#include "task_struct_v2.h"
#include "dlhal_function_v2.h"
#include <shared_mutex>
#include <string>
#include "common/device/aicpu_indop_env_pub.h"
#include "common/dev_type_utils_pub.h"
#include "kernel_entrance.h"
#include "ub_transport_lite_impl.h"
#include "res_TE.h"
#include "aicpu_op_retry_log_control.h"
#include <chrono>
#include <thread>

namespace hcomm {
constexpr u32 RT_SDMA_COMPERR = 0x9; // A3 sdma error类型为0x9时，表示写拷贝发生超时代答，或者数据搬移时地址译码错误
constexpr u32 RT_SDMA_COMPDATAERR = 0xa; // A3 sdma error类型为0xa时，表示读拷贝发生超时代答，或者读HBM返回ERROR
constexpr u32 RT_SDMA_DATAERR = 0x8;            // A3 sdma error类型为0x8时，表示读HBM返回ERROR
constexpr u32 RT_UB_LOCAL_OPERATIOINERR = 0x2;  // A5 ub error类型为0x2时，表示UB本端返回ERROR
constexpr u32 RT_UB_REMOTE_OPERATIOINERR = 0x3; // A5 ub error类型为0x3时，表示UB远端返回ERROR
constexpr u32 RT_UB_LINK_FAILEDERR = 0x5;       // A5 ub error类型为0x5时，表示网络异常，taack超时
constexpr uint8_t ubSqeType = 9;                // A5 sqeType为9表示UBDMA任务
constexpr uint8_t sdmaSqeType = 11;             // A5 sqeType为11表示SDMA任务

constexpr uint32_t TASK_CONTEXT_SIZE = 50; // task 执行失败时打印前序task信息的数量
constexpr uint32_t TASK_CONTEXT_INFO_SIZE
    = LOG_TMPBUF_SIZE - TASK_CONTEXT_SIZE; // task 执行失败时打印前序task信息的长度限制
constexpr u32 MAX_NAME_LEN = 64;
constexpr u32 TASK_ID_SHIFT_BITS = 16;
constexpr u32 ADDR_WORD_SHIFT_BITS = 32;      // 将32位高位地址与低地址拼接为64位地址的移位数
constexpr uint32_t UB_CQE_STATUS_MASK = 0xFF; // ubCqeStatus取低8位
constexpr uint16_t UB_CQE_STATUS_INVALID = 0xFF; // 获取ubCqeStatus调用hrtGetDeviceType失败时或其他场景的无效标志

HcclCommTaskExceptionLite& HcclCommTaskExceptionLite::GetInstance()
{
    static HcclCommTaskExceptionLite instance; // aicpu侧一个dev一个进程，不需要按dev区分单例对象
    return instance;
}

void HcclCommTaskExceptionLite::Init(u32 devId)
{
    devId_ = devId;
    HCCL_INFO("[%s]success, devId_[%u]", __func__, devId_);
}

void HcclCommTaskExceptionLite::Call()
{
    if (stopCall_ == true) {
        return;
    }

    HcclResult ret = HandleExceptionCqe();
    if (ret != HCCL_SUCCESS) {
        stopCall_ = true;
        HCCL_ERROR(
            "[%s]HandleExceptionCqe fail, set stopCall_[%d]", __func__, stopCall_); // 函数调用失败，停止调用避免刷屏
    }
}

HcclResult HcclCommTaskExceptionLite::HandleDpuTaskexception(CollCommAicpu* aicpuComm)
{
    return DpuTaskExceptionLite::HandleDpuTaskexception(aicpuComm);
}

HcclResult HcclCommTaskExceptionLite::HandleExceptionCqe()
{
    std::shared_lock<std::shared_mutex> rwlock(CollCommAicpuMgr::GetInstance().GetMutex());

    std::vector<std::pair<std::string, CollCommAicpu*>> aicpuCommInfo;
    CHK_RET(CollCommAicpuMgr::GetInstance().GetAllComms(aicpuCommInfo));

    for (auto& commInfo : aicpuCommInfo) {
        CollCommAicpu* aicpuComm = commInfo.second;
        CHK_PTR_NULL(aicpuComm);

        if ((aicpuComm->GetCommmStatus() == HcclCommStatus::HCCL_COMM_STATUS_INVALID)
            || (aicpuComm->GetCommmStatus() == HcclCommStatus::HCCL_COMM_STATUS_SUSPENDING)) {
            continue;
        }

        // 如果使能重执行, 避免aicpu背景线程轮询CQ与host清流冲突;
        // 如果后续对SR/BSR支持重执行, 则需更细粒度控制 (只对当前通信域下故障BSR相关的streams跳过CQE轮询,
        // 避免遗漏其他CQE)
        const bool commRetryEnable = aicpuComm->GetCommRetryEnable();
        hccl::OpRetryLite& opRetryLite = aicpuComm->GetOpRetryLite();
        bool isAcquired = false;
        if (commRetryEnable) {
            HcclResult acquireRet = opRetryLite.AcquireRetryFlag(hccl::BACKGROUND_LITE_TYPE_TASK_EXCEPTION, isAcquired);

            // 因枚举越界/backgroundLiteStatus已占用返回错误码, 不属于不可恢复错误, 打印error日志后继续等待下一轮处理
            if (UNLIKELY(acquireRet != HCCL_SUCCESS)) {
                bool isReported = false;
                // 注意: IsRetryFlagErrorReported 的入参均为合法枚举常量, 一定不会因越界返回错误码;
                // 此处不处理返回值, 避免错误日志刷屏
                (void)(opRetryLite.IsRetryFlagErrorReported(
                    hccl::BACKGROUND_LITE_TYPE_TASK_EXCEPTION, hccl::RETRY_FLAG_OP_TYPE_ACQUIRE, isReported));
                if (!isReported) {
                    HCCL_ERROR(
                        "[TaskException][AICPU][%s]AcquireRetryFlag fail, ret[%u], group[%s]", __func__,
                        static_cast<u32>(acquireRet), aicpuComm->GetIdentifier().c_str());
                    // 标记error日志已打印, 避免重复打印 (同上不处理返回值)
                    (void)(opRetryLite.SetRetryFlagErrorReported(
                        hccl::BACKGROUND_LITE_TYPE_TASK_EXCEPTION, hccl::RETRY_FLAG_OP_TYPE_ACQUIRE, true));
                }
                continue;
            }

            // 因aicpu kernel正在重执行流程未获取retryFlag, 继续等待下一轮处理
            if (!isAcquired) {
                continue;
            }

            // 成功获取retryFlag后, 重置error日志打印状态 (同上不处理返回值)
            (void)(opRetryLite.SetRetryFlagErrorReported(
                hccl::BACKGROUND_LITE_TYPE_TASK_EXCEPTION, hccl::RETRY_FLAG_OP_TYPE_ACQUIRE, false));
        }

        // CHK_RET等提前返回只退出此处理块；外层统一释放引用，避免失败路径遗留处理中状态。
        HcclResult ret = HCCL_SUCCESS;
        ret = [&]() -> HcclResult {
            std::shared_lock<std::shared_mutex> threadRwlock(aicpuComm->GetCommEngineResMgr()->GetThreadMutex());
            // 算子侧保证一个通信域只选择一种host dpu方式：拿到队列名片的就不会再有 legacy kernel 往 taskexp 写错误
            // 注意: 无论是namecard还是taskException, 发生host dpu错误后都会设置aicpuComm->errorReported状态,
            //     后续ReportErrMsg不会检查AICPU error, 也不会触发重执行 (A5 AICPU重执行暂不支持host dpu)
            bool hasCqNamecard = false;
            for (auto handle : aicpuComm->GetCommEngineResMgr()->GetAllCpuDeviceThread()) {
                std::shared_ptr<hccl::CpuDeviceThread> entity = FindCpuDeviceThread(handle);
                if (entity == nullptr || !entity->IsNamecardReady()) {
                    continue;
                }
                hasCqNamecard = true;
                CHK_RET(DpuTaskExceptionLite::HandleDpuCq(aicpuComm, entity->GetCqDesc())); // SQ/CQ 队列的 CQ 回执轮询
            }
            if (!hasCqNamecard) {
                CHK_RET(HandleDpuTaskexception(aicpuComm)); // task exception 通道
            }

            const std::vector<ThreadHandle>& threads = aicpuComm->GetCommEngineResMgr()->GetAllThread();
            for (auto thread : threads) {
                rtLogicCqReport_t cqeException;
                dfx::CqeStatus cqeStatus = dfx::CqeStatus::kDefault;
                void* streamLitePtr = nullptr;
                CHK_RET(static_cast<HcclResult>(HcommThreadGetStreamLite(thread, &streamLitePtr)));
                Hccl::StreamLite* streamLite = static_cast<Hccl::StreamLite*>(streamLitePtr);
                CHK_PTR_NULL(streamLite);

                HcclResult ret = GetThreadCqe(thread, cqeException, cqeStatus);
                CHK_PRT_RET(
                    ret != HCCL_SUCCESS,
                    HCCL_ERROR(
                        "[TaskException][AICPU][%s]GetThreadCqe fail, aicpuComm[%s], streamId[%u]", __func__,
                        aicpuComm->GetIdentifier().c_str(), streamLite->GetId()),
                    ret);

                // 检测到 error CQE 时，标记线程异常状态，使 HcommThreadSynchronize 能退出 sqHead != sqTail 死循环
                if (cqeStatus == dfx::CqeStatus::kCqeException) {
                    HcommResult markRet = HcommThreadSetStatus(thread, ThreadStatus::THREAD_EXCEPTION);
                    if (markRet != HCOMM_SUCCESS) {
                        HCCL_ERROR(
                            "[%s]HcommThreadSetStatus fail, thread[0x%llx], ret[%d]", __func__,
                            static_cast<unsigned long long>(thread), static_cast<int>(markRet));
                    }
                }

                ret = ProcessCqe(aicpuComm, cqeException, cqeStatus, aicpuCommInfo, isAcquired);
                CHK_PRT_RET(
                    ret != HCCL_SUCCESS,
                    HCCL_ERROR(
                        "[TaskException][AICPU][%s]ProcessCqe fail, aicpuComm[%s], streamId[%u], cqeStatus[%lld], "
                        "commRetryEnable[%d] isAcquired[%d]",
                        __func__, aicpuComm->GetIdentifier().c_str(), streamLite->GetId(),
                        static_cast<long long>(cqeStatus), commRetryEnable, isAcquired),
                    ret);

                // 重执行开启且遇到error CQE, retryFlag已释放引用, 应停止本通信域后续thread CQE查询, 避免与重执行冲突
                if (commRetryEnable && !isAcquired) {
                    break;
                }
            }
            return HCCL_SUCCESS;
        }();

        // 如果isAcquired为true, 表示前面的lambda函数未触发重执行/ns快恢, 或者直接返回失败,
        // 当前模块仍占用flag, 需在此处释放flag.
        // 注意: 如果不使能重执行, isAcquired一定是false
        if (isAcquired) {
            const HcclResult releaseRet = opRetryLite.ReleaseRetryFlag(hccl::BACKGROUND_LITE_TYPE_TASK_EXCEPTION);

            // 因refCnt不一致/枚举越界/backgroundLiteStatus已占用返回错误码, 不属于不可恢复错误,
            // 打印error日志后继续等待下一轮处理
            if (UNLIKELY(releaseRet != HCCL_SUCCESS)) {
                bool isReported = false;
                // 注意: IsRetryFlagErrorReported 的入参均为合法枚举常量, 一定不会因越界返回错误码;
                // 此处不处理返回值, 避免错误日志刷屏
                (void)(opRetryLite.IsRetryFlagErrorReported(
                    hccl::BACKGROUND_LITE_TYPE_TASK_EXCEPTION, hccl::RETRY_FLAG_OP_TYPE_RELEASE, isReported));
                if (!isReported) {
                    HCCL_ERROR(
                        "[TaskException][AICPU][%s]ReleaseRetryFlag fail, ret[%u], group[%s]", __func__,
                        static_cast<u32>(releaseRet), aicpuComm->GetIdentifier().c_str());
                    // 标记error日志已打印, 避免重复打印 (同上不处理返回值)
                    (void)(opRetryLite.SetRetryFlagErrorReported(
                        hccl::BACKGROUND_LITE_TYPE_TASK_EXCEPTION, hccl::RETRY_FLAG_OP_TYPE_RELEASE, true));
                }
            } else {
                // 成功释放retryFlag后, 重置error日志打印状态 (同上不处理返回值)
                (void)(opRetryLite.SetRetryFlagErrorReported(
                    hccl::BACKGROUND_LITE_TYPE_TASK_EXCEPTION, hccl::RETRY_FLAG_OP_TYPE_RELEASE, false));
            }
        }
        CHK_RET(ret);
    }
    return HCCL_SUCCESS;
}

HcclResult HcclCommTaskExceptionLite::PrintAllCommTaskException()
{
    std::shared_lock<std::shared_mutex> rwlock(CollCommAicpuMgr::GetInstance().GetMutex());

    std::vector<std::pair<std::string, CollCommAicpu*>> aicpuCommInfo;
    CHK_RET(CollCommAicpuMgr::GetInstance().GetAllComms(aicpuCommInfo));

    HCCL_RUN_INFO("[TaskException][AICPU]%s start, comm size[%u]", __func__, aicpuCommInfo.size());
    HcclResult ret = HCCL_SUCCESS;
    for (auto& commInfo : aicpuCommInfo) {
        CollCommAicpu* aicpuComm = commInfo.second;
        HcclResult pRet = PrintCommTaskException(aicpuComm);
        CHK_PRT_CONT(
            pRet != HCCL_SUCCESS,
            HCCL_ERROR("PrintCommTaskException fail, comm[%s]", aicpuComm->GetIdentifier().c_str()));
        ret = (pRet != HCCL_SUCCESS) ? pRet : ret;
    }
    HCCL_RUN_INFO("[TaskException][AICPU]%s end, ret[%d]", __func__, ret);
    return ret;
}

HcclResult HcclCommTaskExceptionLite::PrintCommTaskException(CollCommAicpu* aicpuComm)
{
    CHK_PTR_NULL(aicpuComm);
    HcclResult ret = HCCL_SUCCESS;
    HCCL_RUN_INFO("[TaskException][AICPU]%s comm[%s] start", __func__, aicpuComm->GetIdentifier().c_str());
    std::shared_lock<std::shared_mutex> threadRwlock(aicpuComm->GetCommEngineResMgr()->GetThreadMutex());
    const std::vector<ThreadHandle>& threads = aicpuComm->GetCommEngineResMgr()->GetAllThread();
    for (auto thread : threads) {
        void* streamLitePtr = nullptr;
        CHK_RET(static_cast<HcclResult>(HcommThreadGetStreamLite(thread, &streamLitePtr)));
        Hccl::StreamLite* streamLite = static_cast<Hccl::StreamLite*>(streamLitePtr);
        CHK_PTR_NULL(streamLite);
        u32 sqHead = 0U;
        u32 sqTail = 0U;
        ret = QuerySqStatus(devId_, streamLite->GetSqId(), sqHead, sqTail);
        if (ret != HCCL_SUCCESS || sqHead == sqTail) { // 此流为空时，不打印
            HCCL_RUN_INFO(
                "[TaskException][AICPU]PrintTaskExceptionBySqeId skip, "
                "QuerySqStatus ret[%d], aicpuComm[%s], sqId[%u], sqHead[%u], sqTail[%u]",
                ret, aicpuComm->GetIdentifier().c_str(), streamLite->GetSqId(), sqHead, sqTail);
            continue;
        }
        uint16_t streamId = 0;
        uint16_t taskId = 0;
        u8 sqeType = 0;
        u32 notifyId = 0;
        if (streamLite->GetRtsq()->GetSqeHeaderFieldsBySqIdx(sqHead, streamId, taskId, sqeType, notifyId)
            != HCCL_SUCCESS) {
            continue;
        }
        const u32 sqeId = GetSqeId(taskId, streamId);
        HcclResult pRet = PrintTaskExceptionBySqeId(aicpuComm, streamLite->GetSqId(), sqeId, false);
        CHK_PRT_CONT(
            pRet != HCCL_SUCCESS, HCCL_ERROR(
                                      "PrintTaskExceptionBySqeId fail, comm[%s], sqId[%u], sqeId[%u]",
                                      aicpuComm->GetIdentifier().c_str(), streamLite->GetSqId(), sqeId));
        ret = (pRet != HCCL_SUCCESS) ? pRet : ret;
    }
    HCCL_RUN_INFO("[TaskException][AICPU]%s comm[%s] end, ret[%d]", __func__, aicpuComm->GetIdentifier().c_str(), ret);
    return ret;
}

HcclResult
HcclCommTaskExceptionLite::GetThreadCqe(ThreadHandle thread, rtLogicCqReport_t& cqeException, dfx::CqeStatus& cqeStatus)
{
    void* streamLitePtr = nullptr;
    CHK_RET(static_cast<HcclResult>(HcommThreadGetStreamLite(thread, &streamLitePtr)));
    Hccl::StreamLite* streamLite = static_cast<Hccl::StreamLite*>(streamLitePtr);
    CHK_PTR_NULL(streamLite);

    constexpr u32 reportSize = MAX_REPORT_CNT;
    rtLogicCqReport_t streamReport[reportSize];

    CqeQueryInput cqeQueryInput;
    cqeQueryInput.devId = devId_;
    cqeQueryInput.streamId = streamLite->GetId();
    cqeQueryInput.sqId = streamLite->GetSqId();
    cqeQueryInput.cqId = streamLite->GetCqId();
    cqeQueryInput.type = static_cast<uint32_t>(DRV_LOGIC_TYPE);
    cqeQueryInput.cqeAddr = reinterpret_cast<uint8_t*>(streamReport);

    cqeStatus = CqReportRecv(cqeQueryInput, cqeException);
    if (cqeStatus == dfx::CqeStatus::kCqeInnerError) {
        HCCL_ERROR("[%s]CqReportRecv fail, CqeQueryInput:%s", __func__, cqeQueryInput.ToString().c_str());
        return HCCL_E_INTERNAL;
    }
    return HCCL_SUCCESS;
}

HcclResult HcclCommTaskExceptionLite::ProcessCqe(
    CollCommAicpu* aicpuComm, const rtLogicCqReport_t& exceptionInfo, const CqeStatus& cqeStatus,
    const std::vector<std::pair<std::string, CollCommAicpu*>>& aicpuCommInfo, bool& isAcquired)
{
    if (cqeStatus == dfx::CqeStatus::kDefault) {
        return HCCL_SUCCESS;
    }

    // 先回传再走报告开关
    if (cqeStatus == dfx::CqeStatus::kCqeException) {
        HcommExceptionInfo info{};
        FillExceptionInfo(info, exceptionInfo);
        HCCL_RUN_INFO(
            "[AICPU]send exception info from hcomm to asc-comm: sqId[%u], rawTaskId[%u], streamId[%u], "
            "fullTaskId[%u], errorCode[0x%x], errorType[0x%x], sqeType[%u]",
            exceptionInfo.sqId, exceptionInfo.taskId, exceptionInfo.streamId, info.taskId, exceptionInfo.errorCode,
            exceptionInfo.errorType, exceptionInfo.sqeType);
        hcomm::HcommExceptionExecuteCallback(info);
    }

    if (hcomm::GetTaskExceptionEnable() == false) {
        HCCL_ERROR("[TaskException][AICPU]taskException enable is false, skip print taskException");
        return HCCL_SUCCESS;
    }

    // A3 Ns快恢不包含RT_SDMA_DATAERR， A5当前包含
    const bool commRetryEnable = aicpuComm->GetCommRetryEnable();
    const bool isSdmaTypeErr = cqeStatus == CqeStatus::kCqeException && exceptionInfo.sqeType == sdmaSqeType;
    const u32 sdmaStatus = exceptionInfo.errorCode; // 不需要& SDMA_CQE_STATUS_MASK (0xFF)
    const bool isSdmaDataErr = sdmaStatus == RT_SDMA_COMPDATAERR || sdmaStatus == RT_SDMA_COMPERR;

    // 注意: RT_UB_LOCAL_OPERATIOINERR || RT_UB_REMOTE_OPERATIOINERR会有HBM UCE引发, 不在重执行支持范围内
    const bool isUbTypeErr = cqeStatus == CqeStatus::kCqeException && exceptionInfo.sqeType == ubSqeType;
    const u32 ubStatus = exceptionInfo.errorCode & UB_CQE_STATUS_MASK;
    const bool isUbDataErr = ubStatus == RT_UB_LINK_FAILEDERR;
    const bool isRetryableCqe = (isSdmaTypeErr && isSdmaDataErr) || (isUbTypeErr && isUbDataErr);

    const u32 sqeId = GetSqeId(exceptionInfo.taskId, exceptionInfo.streamId);
    Hccl::DfxTaskInfo* curTask = FindDfxTaskInfo(aicpuComm, exceptionInfo.sqId, sqeId);
    const Hccl::DfxDfxOpInfo* opInfo = (curTask != nullptr && curTask->dfxOpInfo != DFX_INVALID_U64) ?
                                           reinterpret_cast<const Hccl::DfxDfxOpInfo*>(curTask->dfxOpInfo) :
                                           nullptr;
    const uint8_t opRetryEnable = opInfo != nullptr ? opInfo->opRetryEnable : 0;
    const bool isOpIndexMatched = opInfo != nullptr && opInfo->opIndex == aicpuComm->GetIndex();
    const bool canRetry = isRetryableCqe && commRetryEnable && isOpIndexMatched && (opRetryEnable == 1);

    HcclResult ret = HCCL_SUCCESS;
    ret = PrintTaskExceptionBySqeId(aicpuComm, exceptionInfo.sqId, sqeId, canRetry);
    CHK_PRT_CONT(
        ret != HCCL_SUCCESS, HCCL_ERROR(
                                 "[PrintTaskExceptionBySqeId]fail, ret[%d], group[%s], sqId[%u], taskId[%u]", ret,
                                 aicpuComm->GetIdentifier().c_str(), exceptionInfo.sqId,
                                 exceptionInfo.taskId)); // 如果上报失败，继续打印taskException

    ret = ReportErrMsg(aicpuComm, exceptionInfo, canRetry, isRetryableCqe, isAcquired);
    CHK_PRT_CONT(
        ret != HCCL_SUCCESS,
        HCCL_ERROR(
            "[ReportErrMsg]fail, ret[%d], group[%s], sqId[%u], taskId[%u]", ret, aicpuComm->GetIdentifier().c_str(),
            exceptionInfo.sqId, exceptionInfo.taskId)); // 如果上报失败，继续打印taskException

    // notify超时场景：step1 打印当前流信息；step2 打印当前通信域信息；step3 打印其他通信域信息
    if (cqeStatus == dfx::CqeStatus::kCqeException && exceptionInfo.sqeType == RT_STARS_SQE_TYPE_PLACE_HOLDER) {
        CHK_RET(PrintCommTaskException(aicpuComm));
        for (auto& commInfo : aicpuCommInfo) {
            CollCommAicpu* comm = commInfo.second;
            if (comm != nullptr && comm->GetIdentifier() != aicpuComm->GetIdentifier()) {
                CHK_RET(PrintCommTaskException(comm));
            }
        }
    }
    return ret;
}

u32 HcclCommTaskExceptionLite::GetSqeId(uint16_t taskId, uint16_t streamId)
{
    return (static_cast<u32>(taskId) << TASK_ID_SHIFT_BITS) | static_cast<u32>(streamId);
}

static std::string GetUbCqeStatusDesc(uint8_t status)
{
    switch (status) {
        case static_cast<uint8_t>(RT_UB_LOCAL_OPERATIOINERR):
            return "(local operation error!)";
        case static_cast<uint8_t>(RT_UB_REMOTE_OPERATIOINERR):
            return "(remote operation error!)";
        case static_cast<uint8_t>(RT_UB_LINK_FAILEDERR):
            return "(transaction ack timeout!)";
        default:
            return "(reserved)";
    }
}

static std::string GetUbCqeSubStatusDesc(uint8_t status, uint8_t subStatus)
{
    if (status == static_cast<uint8_t>(RT_UB_LOCAL_OPERATIOINERR)) {
        switch (subStatus) {
            case 1U:
                return "(local length error!)";
            case 2U:
                return "(local access error!)";
            case 3U:
                return "(remote response length error!)";
            case 4U:
                return "(local data poison!)";
            default:
                return "(reserved)";
        }
    }
    if (status == static_cast<uint8_t>(RT_UB_REMOTE_OPERATIOINERR)) {
        switch (subStatus) {
            case 1U:
                return "(remote unsupported request!)";
            case 2U:
                return "(remote access abort!)";
            case 4U:
                return "(remote data poison!)";
            default:
                return "(reserved)";
        }
    }
    return "(reserved)";
}

static void ResolveUbCqeStatus(const rtLogicCqReport_t& exceptionInfo, const char* caller, uint16_t& ubCqeStatus)
{
    if (exceptionInfo.sqeType != ubSqeType) {
        return;
    }
    const auto devType = hcomm::devtype_detail::FetchDevType(caller);
    if (!devType.has_value()) {
        ubCqeStatus = UB_CQE_STATUS_INVALID; // hrtGetDeviceType 失败（取不到设备型号）时的无效标志
    } else if (*devType == DevType::DEV_TYPE_950) {
        ubCqeStatus = static_cast<uint16_t>(exceptionInfo.errorCode & UB_CQE_STATUS_MASK);
    } else if (*devType == DevType::DEV_TYPE_960) {
        ubCqeStatus = static_cast<uint16_t>(exceptionInfo.u1.info[0].status);
    } else {
        ubCqeStatus = UB_CQE_STATUS_INVALID;
        HCCL_ERROR(
            "[TaskException][AICPU][%s] this chip type[%u] is not supported yet", caller,
            static_cast<uint32_t>(*devType));
    }
}

// 组装异常回调载荷
void HcclCommTaskExceptionLite::FillExceptionInfo(HcommExceptionInfo& info, const rtLogicCqReport_t& exceptionInfo)
{
    info.taskId = GetSqeId(exceptionInfo.taskId, exceptionInfo.streamId); // 32 位拼合全量
    info.retCode = exceptionInfo.errorCode;                               // 原始 CQE errorCode
    info.expandInfo.type = HCOMM_EXCEPTION_STARS;
    info.expandInfo.detail.starsInfo.starsErrcode = exceptionInfo.errorType;
    info.expandInfo.detail.starsInfo.sqeType = exceptionInfo.sqeType;
    uint16_t statusMerged = exceptionInfo.errorCode & UB_CQE_STATUS_MASK;
    ResolveUbCqeStatus(exceptionInfo, __func__, statusMerged);
    info.expandInfo.detail.starsInfo.statusMerged = statusMerged;
}

HcclResult HcclCommTaskExceptionLite::ReportErrMsg(
    CollCommAicpu* aicpuComm, const rtLogicCqReport_t& exceptionInfo, const bool canRetry, const bool isRetryableCqe,
    bool& isAcquired)
{
    CHK_PTR_NULL(aicpuComm);

    if (aicpuComm->IsErrorReported()) {
        return HCCL_SUCCESS;
    }

    const u32 sqeId = GetSqeId(exceptionInfo.taskId, exceptionInfo.streamId);
    Hccl::DfxTaskInfo* curTask = FindDfxTaskInfo(aicpuComm, exceptionInfo.sqId, sqeId);
    const Hccl::DfxDfxOpInfo* opInfo = (curTask != nullptr && curTask->dfxOpInfo != DFX_INVALID_U64) ?
                                           reinterpret_cast<const Hccl::DfxDfxOpInfo*>(curTask->dfxOpInfo) :
                                           nullptr;
    HCCL_INFO(
        "[TaskException][AICPU][%s]commId[%s], sqeId[0x%x], taskId[%u], streamId[%u], canRetry[%d], isAcquired[%d], "
        "dfxOpInfo.opIndex[%u], aicpuComm.index_[%u].",
        __func__, aicpuComm->GetIdentifier().c_str(), sqeId, exceptionInfo.taskId, exceptionInfo.streamId, canRetry,
        isAcquired, opInfo != nullptr ? opInfo->opIndex : INVALID_U32, aicpuComm->GetIndex());

    // 仅针对UB/SDMA可重执行CQE打印被通信域/算子约束禁止的原因，避免对不可重执行错误产生误导日志。
    if (isRetryableCqe) {
        if (!aicpuComm->GetCommRetryEnable()) {
            HCCL_ERROR(
                "[TaskException][AICPU]commId[%s] hccl aicpu can not retry, commRetryEnable is false, "
                "commRetryDisableCause[%s].",
                aicpuComm->GetIdentifier().c_str(), aicpuComm->GetCommRetryDisableCause());
        } else if (opInfo != nullptr && opInfo->opRetryEnable == 0) {
            HCCL_ERROR(
                "[TaskException][AICPU]commId[%s] hccl aicpu can not retry, opRetryEnable is 0, "
                "opRetryDisableCause[%s], opType[%u], algTag[%s], inputPtr[0x%llx], outputPtr[0x%llx].",
                aicpuComm->GetIdentifier().c_str(), opInfo->opRetryDisableCause, static_cast<u32>(opInfo->opType),
                opInfo->algTag, static_cast<unsigned long long>(opInfo->srcAddr),
                static_cast<unsigned long long>(opInfo->dstAddr));
        }
    }

    CHK_PTR_NULL(curTask);
    CHK_PTR_NULL(opInfo);

    Hccl::ErrorMessageReport errMsgInfo{};
    CHK_RET(GenerateErrorMessageReport(aicpuComm, *curTask, exceptionInfo, errMsgInfo));
    CHK_RET(aicpuComm->SendErrorMessageReportToHost(errMsgInfo));

    // 注意: 如果commRetryEnable=false, canRetry和isAcquired一定也是false
    if (!canRetry) {
        // 当前异常不触发重执行，仅释放本模块实际取得的引用。
        // 注意: 如果不使能重执行, isAcquired一定是false
        if (isAcquired) {
            const HcclResult releaseRet
                = aicpuComm->GetOpRetryLite().ReleaseRetryFlag(hccl::BACKGROUND_LITE_TYPE_TASK_EXCEPTION);

            // 因refCnt不一致/枚举越界/backgroundLiteStatus未占用返回错误码, 不属于不可恢复错误,
            // 打印error日志后继续等待下一轮处理;
            // 注意: 本函数要么返回成功设置errorReported=true, 要么返回失败stopCall=true, error日志不会刷屏
            CHK_PRT_CONT(
                releaseRet != HCCL_SUCCESS,
                HCCL_ERROR(
                    "[TaskException][AICPU][%s]ReleaseRetryFlag fail, ret[%u], group[%s]", __func__,
                    static_cast<u32>(releaseRet), aicpuComm->GetIdentifier().c_str()));
        }
        isAcquired = false; // 不再占用retry flag

        // 触发非SDMA/UB错误、不使能重执行触发SDMA/UB错误、使能重执行触发无法重执行的错误时，进行故障上报
        u32 notifyId = opInfo->cpuWaitAicpuNotifyId;
        CHK_RET(SendTaskExceptionByMBox(notifyId, 0, exceptionInfo));
    } else {
        hccl::OpRetryLite& opRetryLite = aicpuComm->GetOpRetryLite();
        // 尝试释放refcnt并设置retry flag, 使能重执行触发SDMA/UB错误时, 触发重执行;
        // 注意: 只有refcnt=1 (即当前只有TaskException模块在占用retry flag), 才能安全地清理refcnt并设置flag.
        // 注意: 当前背景线程不同lite模块是串行执行的, 因此这里refcnt一定是1; 这里防御性编程防止后续出现并行背景模块.
        bool isMarked = false;
        bool isRetryErrorReported = false;
        const auto startTime = std::chrono::steady_clock::now();
        while (!isMarked) {
            const HcclResult tryRet
                = opRetryLite.TryMarkRetryingAndDecRefCnt(hccl::BACKGROUND_LITE_TYPE_TASK_EXCEPTION, isMarked);

            // 因backgroundLiteType不是TaskException/枚举越界/backgroundLiteStatus未占用返回错误码,
            // 不属于不可恢复错误, 打印error日志后继续等待下一轮处理
            if (UNLIKELY(tryRet != HCCL_SUCCESS)) {
                if (!isRetryErrorReported) { // 避免日志刷屏
                    HCCL_ERROR(
                        "[TaskException][AICPU][%s]TryMarkRetryingAndDecRefCnt fail, ret[%u], group[%s]", __func__,
                        static_cast<u32>(tryRet), aicpuComm->GetIdentifier().c_str());
                    isRetryErrorReported = true;
                }
            }

            // 超时检查
            if (std::chrono::steady_clock::now() - startTime
                >= std::chrono::milliseconds(hccl::OpRetryLite::RETRY_STATE_WAIT_TIMEOUT_MS)) {
                HCCL_ERROR(
                    "[TaskException][AICPU][%s]wait background query timeout[%u ms], retryFlag[%u], group[%s]; "
                    "background exec status: %s",
                    __func__, hccl::OpRetryLite::RETRY_STATE_WAIT_TIMEOUT_MS, opRetryLite.GetRetryFlag(),
                    aicpuComm->GetIdentifier().c_str(), opRetryLite.GetBackgroundLiteStatusStr().c_str());

                // 标记重执行失败, 降级走非重执行上报路径: 补发MBox事件, 否则下发侧收不到故障通知会一直挂住
                // 注意: 此处不返回错误码, 避免冒泡到Call()置stopCall_, 使TaskException守护对所有通信域永久停止
                // 注意: TryMarkRetryingAndDecRefCnt失败时未扣减refCnt, 本模块仍持有引用,
                //      因此保持isAcquired=true, 由外层HandleExceptionCqe统一释放
                const u32 notifyId = opInfo->cpuWaitAicpuNotifyId;
                CHK_RET(SendTaskExceptionByMBox(notifyId, 0, exceptionInfo));
                aicpuComm->SetErrorReported(true);
                return HCCL_SUCCESS;
            }
            std::this_thread::yield();
        }
        isAcquired = false; // 不再占用retry flag
    }

    // 只关注首报错, 避免重复触发ns快恢/重执行
    aicpuComm->SetErrorReported(true);
    return HCCL_SUCCESS;
}

HcclResult
HcclCommTaskExceptionLite::PrintTaskExceptionBySqeId(CollCommAicpu* aicpuComm, u32 sqId, u32 sqeId, bool canRetry)
{
    CHK_PTR_NULL(aicpuComm);

    auto it = threadsPrinted_.find(sqId);
    if (it != threadsPrinted_.end() && it->second == sqeId) {
        HCCL_RUN_INFO("[TaskException][AICPU]sqId:%u, sqeId:%u has been printed, skip", sqId, sqeId);
        return HCCL_SUCCESS;
    }
    threadsPrinted_[sqId] = sqeId;

    Hccl::DfxTaskInfo* curTask = FindDfxTaskInfo(aicpuComm, sqId, sqeId);
    CHK_PTR_NULL(curTask);

    u32 sqHead = 0U;
    u32 sqTail = 0U;
    (void)QuerySqStatus(devId_, sqId, sqHead, sqTail);

    // 如果使能重执行, 按照warning级别打印task exception
    hcomm::OpRetryLogControl retryLog(false, canRetry);

    const u32 streamId = GetStreamIdBySqId(aicpuComm, curTask->sqId);
    HCCL_ERROR(
        "[TaskException][AICPU]base information is streamID:[%u], taskID:[%u], taskType:[%s], %s, "
        "sqId:[%u], localRank:[%u], sqHead:%u, sqTail:%u",
        streamId, curTask->taskId, Hccl::TaskParamTypeValToStr(curTask->taskType).c_str(),
        GetParaInfo(*curTask).c_str(), curTask->sqId, aicpuComm->GetTopoInfo().userRank, sqHead, sqTail);

    HCCL_ERROR("[TaskException][AICPU]group information is %s.", GetGroupInfo(aicpuComm).c_str());

    if (curTask->taskType != static_cast<u8>(Hccl::TaskParamTypeVal::TASK_NOTIFY_WAIT)
        && curTask->taskType != static_cast<u8>(Hccl::TaskParamTypeVal::TASK_DPU_THREAD_NOTIFY_WAIT)) {
        PrintOpDataInfo(curTask);
    } else {
        CHK_RET(PrintTaskContextInfo(aicpuComm, sqId, sqeId));
    }
    return HCCL_SUCCESS;
}

HcclResult HcclCommTaskExceptionLite::GenerateErrorMessageReport(
    CollCommAicpu* aicpuComm, const Hccl::DfxTaskInfo& taskInfo, const rtLogicCqReport_t& exceptionInfo,
    Hccl::ErrorMessageReport& errMsgInfo)
{
    const Hccl::DfxDfxOpInfo* opInfo = (taskInfo.dfxOpInfo != DFX_INVALID_U64) ?
                                           reinterpret_cast<const Hccl::DfxDfxOpInfo*>(taskInfo.dfxOpInfo) :
                                           nullptr;
    CHK_PTR_NULL(opInfo);

    errMsgInfo.remoteUserRank = GetRemoteRankId(taskInfo);
    errMsgInfo.streamId = taskInfo.sqId;
    errMsgInfo.taskId = taskInfo.taskId;
    errMsgInfo.rankId = aicpuComm->GetTopoInfo().userRank;
    errMsgInfo.rankSize = aicpuComm->GetTopoInfo().userRankSize;

    errMsgInfo.opIndex = opInfo->opIndex;
    errMsgInfo.opType = opInfo->opType;
    errMsgInfo.count = opInfo->count;
    errMsgInfo.dataType = opInfo->dataType;
    errMsgInfo.srcAddr = opInfo->srcAddr;
    errMsgInfo.dstAddr = opInfo->dstAddr;
    CHK_SAFETY_FUNC_RET(memcpy_s(
        errMsgInfo.tag, sizeof(errMsgInfo.tag), opInfo->algTag, strnlen(opInfo->algTag, sizeof(opInfo->algTag)) + 1));

    errMsgInfo.taskType = Hccl::TaskParamType(static_cast<Hccl::TaskParamType::Value>(taskInfo.taskType));
    errMsgInfo.rtCqErrorType = exceptionInfo.errorType;
    errMsgInfo.rtCqErrorCode = exceptionInfo.errorCode;

    auto linkTypeVal = static_cast<Hccl::DfxLinkTypeVal>(taskInfo.linkType);
    if (linkTypeVal == Hccl::DfxLinkTypeVal::LINK_UB || linkTypeVal == Hccl::DfxLinkTypeVal::LINK_UBoE) {
        errMsgInfo.jettyHandle = taskInfo.taskPara.ubDma.jettyHandle;
        errMsgInfo.jettyId = taskInfo.taskPara.ubDma.jettyId;
        errMsgInfo.tpn = taskInfo.taskPara.ubDma.tpn;
    } else {
        errMsgInfo.jettyHandle = 0;
        errMsgInfo.jettyId = 0;
        errMsgInfo.tpn = 0;
    }

    CHK_SAFETY_FUNC_RET(memcpy_s(
        errMsgInfo.group, sizeof(errMsgInfo.group), aicpuComm->GetIdentifier().c_str(),
        aicpuComm->GetIdentifier().size() + 1));

    GenerateTaskErrMsg(taskInfo, errMsgInfo, exceptionInfo);

    HCCL_RUN_INFO("[TaskException][AICPU]ErrorMessageReport: %s", errMsgInfo.Describe().c_str());

    return HCCL_SUCCESS;
}

void HcclCommTaskExceptionLite::GenerateTaskErrMsg(
    const Hccl::DfxTaskInfo& taskInfo, Hccl::ErrorMessageReport& errMsgInfo, const rtLogicCqReport_t& exceptionInfo)
{
    auto taskType = static_cast<Hccl::TaskParamTypeVal>(taskInfo.taskType);
    switch (taskType) {
        case Hccl::TaskParamTypeVal::TASK_CCORE_NOTIFY_WAIT:
        case Hccl::TaskParamTypeVal::TASK_CCORE_NOTIFY_RECORD:
            // CONDITION has no equivalent in the legacy host error-report task enum.
            errMsgInfo.taskType = Hccl::TaskParamType::INVALID;
            errMsgInfo.notifyId = INVALID_U32;
            errMsgInfo.notifyValue = INVALID_U32;
            break;
        case Hccl::TaskParamTypeVal::TASK_NOTIFY_WAIT:
        case Hccl::TaskParamTypeVal::TASK_NOTIFY_RECORD:
        case Hccl::TaskParamTypeVal::TASK_DPU_THREAD_NOTIFY_RECORD:
        case Hccl::TaskParamTypeVal::TASK_DPU_THREAD_NOTIFY_WAIT:
            FillNotifyErrMsg(taskInfo, errMsgInfo);
            break;
        case Hccl::TaskParamTypeVal::TASK_UB_REDUCE_INLINE:
        case Hccl::TaskParamTypeVal::TASK_WRITE_REDUCE_WITH_NOTIFY:
        case Hccl::TaskParamTypeVal::TASK_DPU_WRITE_REDUCE_WITH_NOTIFY:
            FillReduceErrMsg(taskInfo, errMsgInfo, exceptionInfo);
            break;
        case Hccl::TaskParamTypeVal::TASK_REDUCE_INLINE:
            FillReduceInlineErrMsg(taskInfo, errMsgInfo);
            break;
        case Hccl::TaskParamTypeVal::TASK_DPU_WRITE:
        case Hccl::TaskParamTypeVal::TASK_UB_INLINE_WRITE:
        case Hccl::TaskParamTypeVal::TASK_WRITE_WITH_NOTIFY:
            FillDmaErrMsg(taskInfo, errMsgInfo, exceptionInfo);
            break;
        case Hccl::TaskParamTypeVal::TASK_UB:
            FillUbErrMsg(taskInfo, errMsgInfo, exceptionInfo);
            break;
        case Hccl::TaskParamTypeVal::TASK_SDMA:
            FillSdmaErrMsg(taskInfo, errMsgInfo);
            break;
        case Hccl::TaskParamTypeVal::TASK_RDMA:
            FillRdmaErrMsg(taskInfo, errMsgInfo);
            break;
        default:
            HCCL_ERROR(
                "[TaskException][AICPU]%s taskType[%s] is not support", __func__,
                Hccl::TaskParamTypeValToStr(taskInfo.taskType).c_str());
            return;
    }
}

void HcclCommTaskExceptionLite::FillNotifyErrMsg(
    const Hccl::DfxTaskInfo& taskInfo, Hccl::ErrorMessageReport& errMsgInfo)
{
    errMsgInfo.notifyId = taskInfo.taskPara.Notify.notifyId;
    errMsgInfo.notifyValue = 1; // 非cnt notify统一赋值为1，cnt notify当前未使用
    // 按任务登记的真实链路类型上报（与 FillSdmaErrMsg/FillRdmaErrMsg 一致）：
    // NOTIFY_WAIT/RECORD 也存在于 UB/UBoE、PCIe、OnChip、RoCE 链路上，host 侧 NDA 分流依赖该字段，
    // 不能固定写 STANDARD_ROCE，否则非 RoCE 链路的 notify 超时会被 NDA 误接管
    errMsgInfo.linkType = Hccl::DfxLinkType(static_cast<Hccl::DfxLinkType::Value>(taskInfo.linkType));
}

static void PrintUbLinkErrInfo(
    const Hccl::ErrorMessageReport& errMsgInfo, const rtLogicCqReport_t& exceptionInfo, const char* caller)
{
    if (exceptionInfo.sqeType != ubSqeType) {
        HCCL_ERROR(
            "[TaskException][AICPU]Error UB link info: ubCqeStatus[%u], localEid[%s], remoteEid[%s]. ",
            errMsgInfo.ubCqeStatus, errMsgInfo.locEid.Describe().c_str(), errMsgInfo.rmtEid.Describe().c_str());
        return;
    }
    const auto devType = hcomm::devtype_detail::FetchDevType(caller);
    if (!devType.has_value()) {
        HCCL_ERROR(
            "[TaskException][AICPU][%s] hrtGetDeviceType failed, ubCqeStatus[%u] may be invalid, "
            "localEid[%s], remoteEid[%s].",
            caller, errMsgInfo.ubCqeStatus, errMsgInfo.locEid.Describe().c_str(), errMsgInfo.rmtEid.Describe().c_str());
        return;
    }
    if (*devType == DevType::DEV_TYPE_950) {
        HCCL_ERROR(
            "[TaskException][AICPU]Error UB link info: ubCqeStatus[%u], localEid[%s], remoteEid[%s]. ",
            errMsgInfo.ubCqeStatus, errMsgInfo.locEid.Describe().c_str(), errMsgInfo.rmtEid.Describe().c_str());
    } else if (*devType == DevType::DEV_TYPE_960) {
        const TaskJettyStatus& jetty0 = exceptionInfo.u1.info[0];
        HCCL_ERROR(
            "[TaskException][AICPU]Error UB link info: localEid[%s], remoteEid[%s], "
            "jetty0[jettyId=%u, ubCqeStatus=0x%02x%s, ubCqeSubStatus=0x%02x%s].",
            errMsgInfo.locEid.Describe().c_str(), errMsgInfo.rmtEid.Describe().c_str(),
            static_cast<unsigned int>(jetty0.jettyId), static_cast<unsigned int>(jetty0.status),
            GetUbCqeStatusDesc(jetty0.status).c_str(), static_cast<unsigned int>(jetty0.subStatus),
            GetUbCqeSubStatusDesc(jetty0.status, jetty0.subStatus).c_str());
    } else {
        HCCL_ERROR(
            "[TaskException][AICPU]Error UB link info: ubCqeStatus[%u], localEid[%s], remoteEid[%s]. "
            "this device type[%u] is not adapted yet, ubCqeStatus is invalid, please confirm against Runtime.",
            errMsgInfo.ubCqeStatus, errMsgInfo.locEid.Describe().c_str(), errMsgInfo.rmtEid.Describe().c_str(),
            static_cast<unsigned int>(*devType));
    }
}

void HcclCommTaskExceptionLite::FillReduceErrMsg(
    const Hccl::DfxTaskInfo& taskInfo, Hccl::ErrorMessageReport& errMsgInfo, const rtLogicCqReport_t& exceptionInfo)
{
    errMsgInfo.reduceType = taskInfo.taskPara.Reduce.reduceOp;
    errMsgInfo.notifyId = taskInfo.taskPara.Reduce.notifyId;
    errMsgInfo.notifyValue = INVALID_U32;
    GetEidFromChannelHandle(taskInfo, errMsgInfo.locEid, errMsgInfo.rmtEid);
    errMsgInfo.ubCqeStatus = exceptionInfo.errorCode & UB_CQE_STATUS_MASK;
    ResolveUbCqeStatus(exceptionInfo, __func__, errMsgInfo.ubCqeStatus);
    errMsgInfo.linkType = Hccl::DfxLinkType(static_cast<Hccl::DfxLinkType::Value>(taskInfo.linkType));
    errMsgInfo.size = taskInfo.taskPara.Reduce.size;
    errMsgInfo.taskSrcAddr = taskInfo.taskPara.Reduce.srcAddr;
    errMsgInfo.taskDstAddr = taskInfo.taskPara.Reduce.dstAddr;
    PrintUbLinkErrInfo(errMsgInfo, exceptionInfo, __func__);
}

void HcclCommTaskExceptionLite::FillDmaErrMsg(
    const Hccl::DfxTaskInfo& taskInfo, Hccl::ErrorMessageReport& errMsgInfo, const rtLogicCqReport_t& exceptionInfo)
{
    errMsgInfo.notifyId = taskInfo.taskPara.ubDma.notifyId;
    errMsgInfo.notifyValue = 1; // 非cnt notify统一赋值为1，cnt notify当前未使用
    FillUbErrMsg(taskInfo, errMsgInfo, exceptionInfo);
}

void HcclCommTaskExceptionLite::FillSdmaErrMsg(const Hccl::DfxTaskInfo& taskInfo, Hccl::ErrorMessageReport& errMsgInfo)
{
    errMsgInfo.linkType = Hccl::DfxLinkType(static_cast<Hccl::DfxLinkType::Value>(taskInfo.linkType));
    errMsgInfo.taskSrcAddr = taskInfo.taskPara.Dma.srcAddr;
    errMsgInfo.taskDstAddr = taskInfo.taskPara.Dma.dstAddr;
    errMsgInfo.size = static_cast<std::size_t>(taskInfo.taskPara.Dma.size);
}

void HcclCommTaskExceptionLite::FillRdmaErrMsg(const Hccl::DfxTaskInfo& taskInfo, Hccl::ErrorMessageReport& errMsgInfo)
{
    errMsgInfo.linkType = Hccl::DfxLinkType(static_cast<Hccl::DfxLinkType::Value>(taskInfo.linkType));
    errMsgInfo.taskSrcAddr = taskInfo.taskPara.Dma.srcAddr;
    errMsgInfo.taskDstAddr = taskInfo.taskPara.Dma.dstAddr;
    errMsgInfo.size = static_cast<std::size_t>(taskInfo.taskPara.Dma.size);
    errMsgInfo.notifyId = taskInfo.taskPara.Dma.notifyId;
    errMsgInfo.notifyValue = 1;
}

void HcclCommTaskExceptionLite::FillUbErrMsg(
    const Hccl::DfxTaskInfo& taskInfo, Hccl::ErrorMessageReport& errMsgInfo, const rtLogicCqReport_t& exceptionInfo)
{
    GetEidFromChannelHandle(taskInfo, errMsgInfo.locEid, errMsgInfo.rmtEid);
    errMsgInfo.ubCqeStatus = exceptionInfo.errorCode & UB_CQE_STATUS_MASK;
    ResolveUbCqeStatus(exceptionInfo, __func__, errMsgInfo.ubCqeStatus);
    errMsgInfo.linkType = Hccl::DfxLinkType(static_cast<Hccl::DfxLinkType::Value>(taskInfo.linkType));
    errMsgInfo.size = taskInfo.taskPara.ubDma.size;
    errMsgInfo.taskSrcAddr = taskInfo.taskPara.ubDma.srcAddr;
    errMsgInfo.taskDstAddr = taskInfo.taskPara.ubDma.dstAddr;
    PrintUbLinkErrInfo(errMsgInfo, exceptionInfo, __func__);
}

void HcclCommTaskExceptionLite::FillReduceInlineErrMsg(
    const Hccl::DfxTaskInfo& taskInfo, Hccl::ErrorMessageReport& errMsgInfo)
{
    errMsgInfo.reduceType = taskInfo.taskPara.Reduce.reduceOp;
}

HcclResult HcclCommTaskExceptionLite::SendTaskExceptionByMBox(
    const u32 notifyId, const u32 tsId, const rtLogicCqReport_t& exceptionInfo)
{
    ts_aicpu_msg_info_t aicpuSqe = {};
    u32 hostpid = 0;
    u32 vfId = 0;
    int pid = getpid();
    HCCL_INFO("[%s]getpid[%d]", __func__, pid);
    // 调整drvQueryProcessHostPid获取pid和vf_id的值
    CHK_RET(HrtHalDrvQueryProcessHostPid(pid, nullptr, &vfId, &hostpid, nullptr));

    aicpuSqe.pid = hostpid;
    aicpuSqe.cmd_type = TS_AICPU_RECORD;
    aicpuSqe.vf_id = vfId;
    aicpuSqe.tid = 0U; // notify is no need tid
    aicpuSqe.u.aicpu_record.record_type = AICPU_MSG_NOTIFY_RECORD_V2;
    aicpuSqe.u.aicpu_record.record_id = notifyId;
    aicpuSqe.ts_id = static_cast<uint8_t>(tsId);
    aicpuSqe.u.aicpu_record.fault_task_id = 0xffffffff;

    if (exceptionInfo.sqeType == ubSqeType) {
        uint16_t ubCqeErrCode = exceptionInfo.errorCode & UB_CQE_STATUS_MASK;
        ResolveUbCqeStatus(exceptionInfo, __func__, ubCqeErrCode);
        aicpuSqe.u.aicpu_record.ret_code = SwitchUBCqeErrCodeToTsErrCode(ubCqeErrCode);
    } else if (exceptionInfo.sqeType == sdmaSqeType) {
        aicpuSqe.u.aicpu_record.ret_code
            = SwitchSdmaCqeErrCodeToTsErrCode(exceptionInfo.errorCode); // 不需要& SDMA_CQE_STATUS_MASK (0xFF)
    } else if (exceptionInfo.errorCode == TS_ERROR_AICPU_HCCL_OP_RETRY_FAILED) {
        aicpuSqe.u.aicpu_record.ret_code = TS_ERROR_AICPU_HCCL_OP_RETRY_FAILED;
    } else {
        aicpuSqe.u.aicpu_record.ret_code = TS_ERROR_HCCL_OTHER_ERROR;
    }

    struct event_summary event;
    event.dst_engine = TS_CPU;
    event.policy = ONLY;
    event.pid = 0;
    event.grp_id = 0;
    event.event_id = EVENT_TS_CTRL_MSG;
    event.subevent_id = 0U;
    event.msg_len = static_cast<uint32_t>(sizeof(ts_aicpu_msg_info_t));
    event.msg = reinterpret_cast<char_t*>(&aicpuSqe);
    drvError_t ret = Hccl::DlHalFunctionV2::GetInstance().dlHalEschedSubmitEvent(devId_, &event);
    if (ret != DRV_ERROR_NONE) {
        HCCL_ERROR(
            "[%s]dlHalEschedSubmitEvent failed, ret=%d, notifyId=%u, hostpid=%u, vfId=%u, tsId=%u", __func__, ret,
            notifyId, hostpid, vfId, tsId);
        return HCCL_E_DRV;
    }
    HCCL_RUN_INFO(
        "[%s]finished, notifyId=%u, hostpid=%u, vfId=%u, tsId=%u, errorType=%u, errorCode=0x%x, ret_code=%u", __func__,
        notifyId, hostpid, vfId, tsId, exceptionInfo.errorType, exceptionInfo.errorCode,
        aicpuSqe.u.aicpu_record.ret_code);
    return HCCL_SUCCESS;
}

// 把UB类错误码转换成Ts对应的错误码
uint16_t HcclCommTaskExceptionLite::SwitchUBCqeErrCodeToTsErrCode(u32 cqeErrCode)
{
    switch (cqeErrCode) {
        case RT_UB_LOCAL_OPERATIOINERR:
            return TS_ERROR_HCCL_OP_UB_DDRC_FAILED;
        case RT_UB_REMOTE_OPERATIOINERR:
            return TS_ERROR_HCCL_OP_UB_POISON_FAILED;
        case RT_UB_LINK_FAILEDERR:
            return TS_ERROR_HCCL_OP_UB_LINK_FAILED;
        default:
            return TS_ERROR_HCCL_OTHER_ERROR;
    }
}

// 把SDMA类错误码转换成Ts对应的错误码
uint16_t HcclCommTaskExceptionLite::SwitchSdmaCqeErrCodeToTsErrCode(u32 cqeErrCode)
{
    switch (cqeErrCode) {
        case RT_SDMA_COMPERR:
            return TS_ERROR_SDMA_LINK_ERROR;
        case RT_SDMA_COMPDATAERR:
            return TS_ERROR_SDMA_POISON_ERROR;
        case RT_SDMA_DATAERR:
            return TS_ERROR_SDMA_DDRC_ERROR;
        default:
            return TS_ERROR_HCCL_OTHER_ERROR;
    }
}

HcclResult HcclCommTaskExceptionLite::CollectTaskContext(
    CollCommAicpu* aicpuComm, u32 sqId, u32 taskId, std::vector<Hccl::DfxTaskInfo*>& taskContext)
{
    Hccl::TaskInfoCircularQueue* queue = GetTaskQueueBySqId(aicpuComm, sqId);
    CHK_PRT_RET(
        queue == nullptr, HCCL_ERROR("[%s]GetTaskQueueBySqId nullptr, devId[%u], sqId[%u].", __func__, devId_, sqId),
        HCCL_E_PARA);

    u32 targetTaskId = taskId;
    u16 begin = queue->GetBegin();
    Hccl::DfxTaskInfo* found = nullptr;
    u16 foundIdx = 0;
    for (u16 idx = 0; idx < queue->GetCapacity(); idx++) {
        Hccl::DfxTaskInfo* slot = queue->GetSlot(idx);
        if (slot != nullptr && slot->dfxOpInfo != 0 && slot->taskId == targetTaskId) {
            found = slot;
            foundIdx = idx;
            break;
        }
    }
    CHK_PRT_RET(
        found == nullptr,
        HCCL_ERROR("[%s]exception task not found, devId[%u], sqId[%u], taskId[%u]", __func__, devId_, sqId, taskId),
        HCCL_E_PARA);

    for (u32 ctxCount = 0; ctxCount < TASK_CONTEXT_SIZE; ++ctxCount) {
        u32 idx = (foundIdx + queue->GetCapacity() - ctxCount) % queue->GetCapacity();

        Hccl::DfxTaskInfo* slot = queue->GetSlot(idx);
        if (slot == nullptr || slot->taskId > targetTaskId) {
            HCCL_ERROR(
                "[%s]prev taskId[%u] is bigger than err taskId[%u], taskNum[%u], stop traversal", __func__,
                slot != nullptr ? slot->taskId : INVALID_U32, targetTaskId, taskContext.size());
            break;
        }
        if (slot->dfxOpInfo == 0) {
            HCCL_INFO("[%s] slot->dfxOpInfo[%llu], stop traversal", __func__, slot->dfxOpInfo);
            break;
        }
        taskContext.push_back(slot);

        CHK_PRT_BREAK(
            idx == begin,
            HCCL_ERROR("[%s]reach queue begin, taskNum[%u], stop traversal", __func__, taskContext.size()), );
    }
    return HCCL_SUCCESS;
}

HcclResult HcclCommTaskExceptionLite::PrintTaskContextInfo(CollCommAicpu* aicpuComm, u32 sqId, u32 taskId)
{
    std::vector<Hccl::DfxTaskInfo*> taskContext{};
    CHK_PRT_RET(
        CollectTaskContext(aicpuComm, sqId, taskId, taskContext) != HCCL_SUCCESS,
        HCCL_ERROR("[%s]CollectTaskContext failed, devId[%u], sqId[%u], taskId[%u]", __func__, devId_, sqId, taskId),
        HCCL_E_PARA);

    std::string taskContextInfo = "";
    Hccl::DfxTaskInfo* lastTask = nullptr;
    for (u32 i = 0; i < taskContext.size(); ++i) {
        if (taskContext[i] == nullptr) {
            continue;
        }
        if (lastTask == nullptr) {
            lastTask = taskContext[i];
        }
        std::string conciseInfo = GetConciseTaskName(*taskContext[i]) + ",";
        u32 lastOpIndex = GetOpIndex(lastTask);
        u32 curOpIndex = GetOpIndex(taskContext[i]);
        bool overSize = (taskContextInfo.size() + conciseInfo.size()) >= TASK_CONTEXT_INFO_SIZE;
        if (overSize || (lastOpIndex != curOpIndex)) {
            PrintOpDataInfo(lastTask);
            HCCL_ERROR("[TaskException][AICPU]task sequence is OP(%u): %s", lastOpIndex, taskContextInfo.c_str());
            taskContextInfo = "";
            lastTask = taskContext[i];
        }
        taskContextInfo += conciseInfo;
    }

    if (!taskContextInfo.empty() && lastTask != nullptr) {
        u32 lastOpIndex = GetOpIndex(lastTask);
        PrintOpDataInfo(lastTask);
        HCCL_ERROR("[TaskException][AICPU]task sequence is OP(%u): %s", lastOpIndex, taskContextInfo.c_str());
    }
    HCCL_ERROR("[TaskException][AICPU]task sequence end.");
    return HCCL_SUCCESS;
}

std::string HcclCommTaskExceptionLite::GetGroupInfo(CollCommAicpu* aicpuComm)
{
    if (aicpuComm == nullptr) {
        HCCL_ERROR("[%s]aicpuComm is nullptr, return empty string.", __func__);
        return "";
    }
    return Hccl::StringFormat(
        "group:[%s], hcclUdi:[%s], rankSize:[%u], localRank:[%u]", aicpuComm->GetIdentifier().c_str(),
        aicpuComm->GetUdi().c_str(), aicpuComm->GetTopoInfo().userRankSize, aicpuComm->GetTopoInfo().userRank);
}

Hccl::DfxTaskInfo* HcclCommTaskExceptionLite::FindDfxTaskInfo(CollCommAicpu* aicpuComm, u32 sqId, u32 sqeId)
{
    Hccl::TaskInfoCircularQueue* queue = GetTaskQueueBySqId(aicpuComm, sqId);
    if (queue == nullptr) {
        return nullptr;
    }
    u32 targetTaskId = sqeId;
    for (u16 idx = 0; idx < queue->GetCapacity(); idx++) {
        Hccl::DfxTaskInfo* slot = queue->GetSlot(idx);
        if (slot != nullptr && slot->dfxOpInfo != 0 && slot->taskId == targetTaskId) {
            return slot;
        }
    }
    return nullptr;
}

Hccl::TaskInfoCircularQueue* HcclCommTaskExceptionLite::GetTaskQueueBySqId(CollCommAicpu* aicpuComm, u32 sqId)
{
    const std::vector<ThreadHandle>& threads = aicpuComm->GetCommEngineResMgr()->GetAllThread();
    for (auto& thread : threads) {
        void* streamLitePtr = nullptr;
        if (HcommThreadGetStreamLite(thread, &streamLitePtr) != HCOMM_SUCCESS) {
            continue;
        }
        Hccl::StreamLite* streamLite = static_cast<Hccl::StreamLite*>(streamLitePtr);
        if (streamLite != nullptr && streamLite->GetSqId() == sqId) {
            return streamLite->GetTaskInfos();
        }
    }
    return nullptr;
}

u32 HcclCommTaskExceptionLite::GetStreamIdBySqId(CollCommAicpu* aicpuComm, u32 sqId)
{
    const std::vector<ThreadHandle>& threads = aicpuComm->GetCommEngineResMgr()->GetAllThread();
    for (auto& thread : threads) {
        void* streamLitePtr = nullptr;
        if (HcommThreadGetStreamLite(thread, &streamLitePtr) != HCOMM_SUCCESS) {
            continue;
        }
        Hccl::StreamLite* streamLite = static_cast<Hccl::StreamLite*>(streamLitePtr);
        if (streamLite != nullptr && streamLite->GetSqId() == sqId) {
            return streamLite->GetId();
        }
    }
    HCCL_ERROR("[TaskException][AICPU][%s] streamId not found by sqId[%u], devId[%u].", __func__, sqId, devId_);
    return INVALID_UINT;
}

void HcclCommTaskExceptionLite::GetEidFromChannelHandle(
    const Hccl::DfxTaskInfo& taskInfo, Hccl::Eid& locEid, Hccl::Eid& rmtEid)
{
    auto linkTypeVal = static_cast<Hccl::DfxLinkTypeVal>(taskInfo.linkType);
    if (linkTypeVal != Hccl::DfxLinkTypeVal::LINK_UB && linkTypeVal != Hccl::DfxLinkTypeVal::LINK_UBoE) {
        HCCL_RUN_INFO(
            "[TaskException][AICPU][%s] linkType[%s] is not UB, skip GetEidFromChannelHandle, sqId[%u], taskId[%u].",
            __func__, Hccl::DfxLinkTypeValToStr(taskInfo.linkType).c_str(), taskInfo.sqId, taskInfo.taskId);
        return;
    }
    if (taskInfo.channelHandle != DFX_INVALID_U64) {
        auto* transport = reinterpret_cast<Hccl::UbTransportLiteImpl*>(taskInfo.channelHandle);
        locEid = transport->GetLocEid();
        rmtEid = transport->GetRmtEid();
    } else {
        HCCL_ERROR(
            "[TaskException][AICPU][%s] channelHandle is invalid, sqId[%u], taskId[%u], taskType[%s]", __func__,
            taskInfo.sqId, taskInfo.taskId, Hccl::TaskParamTypeValToStr(taskInfo.taskType).c_str());
    }
}

u32 HcclCommTaskExceptionLite::GetRemoteRankId(const Hccl::DfxTaskInfo& taskInfo)
{
    CHK_PRT_RET(
        taskInfo.dfxOpInfo == 0 || taskInfo.dfxOpInfo == DFX_INVALID_U64,
        HCCL_ERROR(
            "[TaskException][AICPU][%s] fail, dfxOpInfo[%llu] is invalid, sqId[%u], taskId[%u], taskType[%s]", __func__,
            taskInfo.dfxOpInfo, taskInfo.sqId, taskInfo.taskId, Hccl::TaskParamTypeValToStr(taskInfo.taskType).c_str()),
        Hccl::DFX_INVALID_RANKID);

    auto* opInfo = reinterpret_cast<const Hccl::DfxDfxOpInfo*>(taskInfo.dfxOpInfo);
    CHK_PRT_RET(
        opInfo->hcclCommDfxLite == nullptr,
        HCCL_ERROR(
            "[TaskException][AICPU][%s] fail, hcclCommDfxLite is nullptr, sqId[%u], taskId[%u], algTag[%s]", __func__,
            taskInfo.sqId, taskInfo.taskId, opInfo->algTag),
        Hccl::DFX_INVALID_RANKID);

    return static_cast<hccl::HcclCommDfxLite*>(opInfo->hcclCommDfxLite)->GetChannelRemoteRankId(taskInfo.channelHandle);
}

std::string HcclCommTaskExceptionLite::GetNotifyInfo(const Hccl::DfxTaskInfo& taskInfo)
{
    auto taskType = static_cast<Hccl::TaskParamTypeVal>(taskInfo.taskType);
    u32 notifyId = INVALID_U32;
    switch (taskType) {
        case Hccl::TaskParamTypeVal::TASK_UB_INLINE_WRITE:
        case Hccl::TaskParamTypeVal::TASK_WRITE_WITH_NOTIFY:
            notifyId = taskInfo.taskPara.ubDma.notifyId;
            break;
        case Hccl::TaskParamTypeVal::TASK_WRITE_REDUCE_WITH_NOTIFY:
        case Hccl::TaskParamTypeVal::TASK_DPU_WRITE_REDUCE_WITH_NOTIFY:
            notifyId = taskInfo.taskPara.Reduce.notifyId;
            break;
        case Hccl::TaskParamTypeVal::TASK_NOTIFY_RECORD:
        case Hccl::TaskParamTypeVal::TASK_NOTIFY_WAIT:
        case Hccl::TaskParamTypeVal::TASK_SEND_NOTIFY:
        case Hccl::TaskParamTypeVal::TASK_DPU_THREAD_NOTIFY_RECORD:
        case Hccl::TaskParamTypeVal::TASK_DPU_THREAD_NOTIFY_WAIT: {
            notifyId = taskInfo.taskPara.Notify.notifyId;
            break;
        }
        case Hccl::TaskParamTypeVal::TASK_RDMA: {
            notifyId = taskInfo.taskPara.Dma.notifyId;
            break;
        }
        default:
            return "/";
    }
    return (notifyId == INVALID_U32) ? "/" : std::to_string(notifyId);
}

std::string HcclCommTaskExceptionLite::GetConciseTaskName(const Hccl::DfxTaskInfo& taskInfo)
{
    const auto& taskConciseNameMap = Hccl::GetTaskConciseNameMap();
    auto it = taskConciseNameMap.find(taskInfo.taskType);
    std::string name = (it != taskConciseNameMap.end()) ? it->second : "UNKNOWN";
    u32 remoteRank = GetRemoteRankId(taskInfo);
    std::string rankStr = (remoteRank == Hccl::DFX_INVALID_RANKID) ? "/" : std::to_string(remoteRank);
    auto taskType = static_cast<Hccl::TaskParamTypeVal>(taskInfo.taskType);
    const std::string taskIdStr = std::to_string(taskInfo.taskId); // 与 base information 的 taskID、asccomm 报告同键
    if (taskType == Hccl::TaskParamTypeVal::TASK_RDMA || taskType == Hccl::TaskParamTypeVal::TASK_NOTIFY_RECORD
        || taskType == Hccl::TaskParamTypeVal::TASK_NOTIFY_WAIT || taskType == Hccl::TaskParamTypeVal::TASK_SEND_NOTIFY
        || taskType == Hccl::TaskParamTypeVal::TASK_DPU_THREAD_NOTIFY_RECORD
        || taskType == Hccl::TaskParamTypeVal::TASK_DPU_THREAD_NOTIFY_WAIT
        || taskType == Hccl::TaskParamTypeVal::TASK_WRITE_WITH_NOTIFY
        || taskType == Hccl::TaskParamTypeVal::TASK_WRITE_REDUCE_WITH_NOTIFY
        || taskType == Hccl::TaskParamTypeVal::TASK_DPU_WRITE_REDUCE_WITH_NOTIFY
        || taskType == Hccl::TaskParamTypeVal::TASK_UB_INLINE_WRITE) {
        return name + "[" + taskIdStr + "](" + rankStr + "," + GetNotifyInfo(taskInfo) + ")";
    }
    return name + "[" + taskIdStr + "](" + rankStr + ")";
}

u32 HcclCommTaskExceptionLite::GetOpIndex(const Hccl::DfxTaskInfo* taskInfo)
{
    if (taskInfo == nullptr) {
        HCCL_ERROR("[TaskException][AICPU][%s] taskInfo is nullptr", __func__);
        return UINT32_MAX;
    }
    if (taskInfo->dfxOpInfo == DFX_INVALID_U64) {
        HCCL_ERROR(
            "[TaskException][AICPU][%s] dfxOpInfo is invalid, sqId[%u], taskId[%u], taskType[%s]", __func__,
            taskInfo->sqId, taskInfo->taskId, Hccl::TaskParamTypeValToStr(taskInfo->taskType).c_str());
        return UINT32_MAX;
    }
    return reinterpret_cast<const Hccl::DfxDfxOpInfo*>(taskInfo->dfxOpInfo)->opIndex;
}

void HcclCommTaskExceptionLite::PrintOpDataInfo(const Hccl::DfxTaskInfo* taskInfo)
{
    if (taskInfo == nullptr || taskInfo->dfxOpInfo == DFX_INVALID_U64) {
        HCCL_ERROR("[TaskException][AICPU]opData information is (dfxOpInfo unavailable).");
        return;
    }
    const Hccl::DfxDfxOpInfo* opInfo = reinterpret_cast<const Hccl::DfxDfxOpInfo*>(taskInfo->dfxOpInfo);
    HCCL_ERROR(
        "[TaskException][AICPU]opData information is opIndex[%u], algTag[%s], count[%llu], "
        "dataType[%u], input: ptr[0x%llx] size[%llu], output: ptr[0x%llx] size[%llu].",
        opInfo->opIndex, opInfo->algTag, opInfo->count, opInfo->dataType, opInfo->srcAddr, opInfo->srcSize,
        opInfo->dstAddr, opInfo->dstSize);
}

std::string HcclCommTaskExceptionLite::GetParaInfo(const Hccl::DfxTaskInfo& taskInfo)
{
    auto taskType = static_cast<Hccl::TaskParamTypeVal>(taskInfo.taskType);
    u32 remoteRank = GetRemoteRankId(taskInfo);
    std::string remoteRankStr = (remoteRank == Hccl::DFX_INVALID_RANKID) ? "local" : std::to_string(remoteRank);
    std::string linkTypeStr = Hccl::DfxLinkTypeValToStr(taskInfo.linkType);

    switch (taskType) {
        case Hccl::TaskParamTypeVal::TASK_UB:
        case Hccl::TaskParamTypeVal::TASK_UB_INLINE_WRITE:
        case Hccl::TaskParamTypeVal::TASK_WRITE_WITH_NOTIFY:
            return Hccl::StringFormat(
                "src:[0x%llx], dst:[0x%llx], size:[0x%llx], notify id:[%u], link type:[%s], remote rank:[%s]",
                taskInfo.taskPara.ubDma.srcAddr, taskInfo.taskPara.ubDma.dstAddr, taskInfo.taskPara.ubDma.size,
                taskInfo.taskPara.ubDma.notifyId, linkTypeStr.c_str(), remoteRankStr.c_str());
        case Hccl::TaskParamTypeVal::TASK_UB_REDUCE_INLINE:
        case Hccl::TaskParamTypeVal::TASK_WRITE_REDUCE_WITH_NOTIFY:
        case Hccl::TaskParamTypeVal::TASK_DPU_WRITE_REDUCE_WITH_NOTIFY:
        case Hccl::TaskParamTypeVal::TASK_REDUCE_INLINE:
            return Hccl::StringFormat(
                "src:[0x%llx], dst:[0x%llx], size:[0x%llx], notify id:[%u], op:[%u], link type:[%s], remote "
                "rank:[%s]",
                taskInfo.taskPara.Reduce.srcAddr, taskInfo.taskPara.Reduce.dstAddr, taskInfo.taskPara.Reduce.size,
                taskInfo.taskPara.Reduce.notifyId, static_cast<u32>(taskInfo.taskPara.Reduce.reduceOp),
                linkTypeStr.c_str(), remoteRankStr.c_str());
        case Hccl::TaskParamTypeVal::TASK_SDMA:
        case Hccl::TaskParamTypeVal::TASK_DPU_WRITE: {
            return Hccl::StringFormat(
                "src:[0x%llx], dst:[0x%llx], size:[0x%llx], link type:[%s], remote rank:[%s]",
                taskInfo.taskPara.Dma.srcAddr, taskInfo.taskPara.Dma.dstAddr, taskInfo.taskPara.Dma.size,
                linkTypeStr.c_str(), remoteRankStr.c_str());
        }
        case Hccl::TaskParamTypeVal::TASK_NOTIFY_RECORD:
        case Hccl::TaskParamTypeVal::TASK_NOTIFY_WAIT:
        case Hccl::TaskParamTypeVal::TASK_DPU_THREAD_NOTIFY_RECORD:
        case Hccl::TaskParamTypeVal::TASK_DPU_THREAD_NOTIFY_WAIT:
            return Hccl::StringFormat(
                "notify id:[%u], value:[%u], remote rank:[%s]", taskInfo.taskPara.Notify.notifyId, 1,
                remoteRankStr.c_str());
        default:
            return Hccl::StringFormat("taskType[%s] not match", Hccl::TaskParamTypeValToStr(taskInfo.taskType).c_str());
    }
    return "";
}
} // namespace hcomm
