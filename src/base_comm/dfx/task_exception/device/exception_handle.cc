/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "common/cast_utils_pub.h"
#include "common/dev_type_utils_pub.h"
#include "exception_handle.h"
#include "log.h"
#include "thread.h"
#include "stream_lite.h"
#include "aicpu_thread_process.h"
#include "exception_callback_mgr.h"
#include "exception_util.h"
#include "ascend_hal.h"
#include "task_exception/device/esched_event_dev.h"
#include "adapter_hal_pub.h"
#include <unistd.h>

#ifdef __cplusplus
extern "C" {
#endif
__attribute__((weak)) drvError_t
halEschedSubmitEventEx(unsigned int devId, unsigned int hostId, struct event_summary* event);
__attribute__((weak)) drvError_t halGetHostID(uint32_t* host_id);
#ifdef __cplusplus
}
#endif

using Hccl::HcclException;
using std::exception;
using std::string;

HcclResult HcommEschedNotifyHost(uint32_t devId, uint32_t subEventId, HcommEschedExceptionMsg* msg)
{
    CHK_PTR_NULL(msg);
    if (halEschedSubmitEventEx == nullptr) {
        HCCL_ERROR("[HcommEschedNotifyHost] esched symbols unavailable, skip notify");
        return HCCL_E_NOT_SUPPORT;
    }

    uint32_t hostPid = 0;
    uint32_t vfId = 0;
    HcclResult pidRet = HrtHalDrvQueryProcessHostPid(getpid(), nullptr, &vfId, &hostPid, nullptr);
    CHK_PRT_RET(
        pidRet != HCCL_SUCCESS, HCCL_ERROR("[HcommEschedNotifyHost] query process host pid failed, ret[%d]", pidRet),
        HCCL_E_DRV);
    if (hostPid == 0) {
        HCCL_RUN_WARNING("[HcommEschedNotifyHost] hostpid unavailable, skip notify");
        return HCCL_E_NOT_SUPPORT;
    }

    if (halGetHostID == nullptr) {
        HCCL_ERROR("[HcommEschedNotifyHost] halGetHostID unavailable, skip notify");
        return HCCL_E_NOT_SUPPORT;
    }
    uint32_t hostId = 0;
    drvError_t hostIdRet = halGetHostID(&hostId);
    CHK_PRT_RET(
        hostIdRet != DRV_ERROR_NONE, HCCL_ERROR("[HcommEschedNotifyHost] halGetHostID failed, ret[%d]", hostIdRet),
        HCCL_E_INTERNAL);
    struct event_summary event = {};
    event.pid = hostPid;                       /* host 业务进程 pid，事件按此路由 */
    event.grp_id = HCOMM_ESCHED_HOST_GROUP_ID; /* 与 host CreateGrp 的组号一致 */
    event.dst_engine = CCPU_HOST;              /* host 侧引擎，内核据此跨设备转发 */
    event.policy = ONLY;
    event.event_id = static_cast<EVENT_ID>(HCOMM_ESCHED_EVENT_ID);
    event.subevent_id = subEventId;
    event.msg_len = sizeof(HcommEschedExceptionMsg);
    event.msg = ReinterpretAs<char_t*>(msg);

    drvError_t ret = halEschedSubmitEventEx(devId, hostId, &event);
    CHK_PRT_RET(
        ret != DRV_ERROR_NONE,
        HCCL_ERROR(
            "[HcommEschedNotifyHost] SubmitEventEx failed, ret[%d], devId[%u], hostId[%u], eventId[%u], subEvent[%u]",
            ret, devId, hostId, event.event_id, subEventId),
        HCCL_E_DRV);
    HCCL_INFO(
        "[HcommEschedNotifyHost] notify submitted, devId[%u], hostId[%u], eventId[%u], subEvent[%u], taskId[%u]", devId,
        hostId, event.event_id, subEventId, msg->taskId);
    return HCCL_SUCCESS;
}

namespace hcomm {
constexpr u32 URMA_STARTS_CQE_FAILEDERR = 0x5;

ExceptionHandle& ExceptionHandle::GetInstance()
{
    static ExceptionHandle instance;
    return instance;
}

uint32_t ExceptionHandle::GetSqeId(uint16_t taskId, uint16_t streamId)
{
    constexpr uint32_t TASK_ID_SHIFT_BITS = 16;
    return (static_cast<uint32_t>(taskId) << TASK_ID_SHIFT_BITS) | static_cast<uint32_t>(streamId);
}

HcclResult ExceptionHandle::CheckRepeatBySqeId(
    Hccl::StreamLite* streamLite, [[maybe_unused]] uint32_t devId, uint16_t taskId, uint16_t streamId)
{
    CHK_PTR_NULL(streamLite);

    const uint32_t sqId = streamLite->GetSqId();
    const uint32_t sqeId = GetSqeId(taskId, streamId);

    auto it = threadsPrinted_.find(sqId);
    if (it != threadsPrinted_.end() && it->second == sqeId) {
        return HCCL_E_AGAIN;
    }
    threadsPrinted_[sqId] = sqeId;
    return HCCL_SUCCESS;
}

dfx::CqeStatus
ExceptionHandle::ReceiveCqeReport(uint32_t devId, Hccl::StreamLite* streamLite, rtLogicCqReport_t& cqeException)
{
    // halCqReportRecv 按 recvInfo.cqe_num 写入接收缓冲，为兼容驱动最大上报数量，缓冲按 MAX_REPORT_CNT 分配
    constexpr uint32_t REPORT_SIZE = MAX_REPORT_CNT;
    rtLogicCqReport_t streamReport[REPORT_SIZE] = {};

    CqeQueryInput cqeQueryInput{};
    cqeQueryInput.devId = devId;
    cqeQueryInput.streamId = streamLite->GetId();
    cqeQueryInput.sqId = streamLite->GetSqId();
    cqeQueryInput.cqId = streamLite->GetCqId();
    cqeQueryInput.type = static_cast<uint32_t>(DRV_LOGIC_TYPE);
    cqeQueryInput.cqeAddr = ReinterpretAs<uint8_t*>(streamReport);

    return CqReportRecv(cqeQueryInput, cqeException);
}

HcclResult ExceptionHandle::CheckExceptionCqe(hccl::Thread* thread, uint32_t devId, ThreadHandle threadHandle)
{
    CHK_PTR_NULL(thread);

    Hccl::StreamLite* streamLite = static_cast<Hccl::StreamLite*>(thread->GetStreamLitePtr());
    CHK_PTR_NULL(streamLite);

    uint32_t sqId = streamLite->GetSqId();
    if (sqCqeErrorSet_.count(sqId) > 0) {
        return HCCL_SUCCESS;
    }

    rtLogicCqReport_t cqeException{};
    dfx::CqeStatus cqeStatus = ReceiveCqeReport(devId, streamLite, cqeException);
    if (cqeStatus == dfx::CqeStatus::kCqeTimeOut) {
        cqeException.taskId = 0xFFFF;
    }

    if (cqeStatus == dfx::CqeStatus::kCqeInnerError) {
        HCCL_ERROR(
            "[ExceptionHandle][CheckExceptionCqe] CqReportRecv internal error, "
            "devId[%u], streamId[%u], sqId[%u], skip this sq in future polls",
            devId, streamLite->GetId(), sqId);
        sqCqeErrorSet_.insert(sqId);
        return HCCL_E_INTERNAL;
    }

    if (cqeStatus == dfx::CqeStatus::kDefault) {
        return HCCL_SUCCESS;
    }

    if (cqeException.sqeType != DFX_SQE_TYPE_UDMA) {
        return HCCL_SUCCESS;
    }

    if (CheckRepeatBySqeId(streamLite, devId, cqeException.taskId, cqeException.streamId) != HCCL_SUCCESS) {
        return HCCL_SUCCESS;
    }

    // 前6位为0，则表示无错误
    if ((cqeException.errorType & RT_STARS_EXIST_ERROR) == 0U) {
        return HCCL_SUCCESS;
    }

    HcommExceptionInfo exceptionInfo{};
    CHK_RET(FillExceptionInfo(exceptionInfo, thread, cqeException.taskId, cqeException));
    LogCqeException(devId, cqeException);
    ExceptionCallbackMgr::GetInstance().NotifyAll(exceptionInfo);

    // 跨设备投递给 host 侧 EschedEventListener
    HcommEschedExceptionMsg eschedMsg = {};
    /* 异常上报的 thread 是 HcommThreadAlloc 返回的线程句柄，由调用方随线程传入 */
    eschedMsg.thread = ReinterpretAs<uint64_t>(threadHandle);
    eschedMsg.taskId = cqeException.taskId;
    eschedMsg.retCode = exceptionInfo.retCode; /* 复用 FillExceptionInfo 已换算的错误码 */

    int32_t userDevId = userDevId_;
    if (userDevId < 0) {
        HCCL_RUN_WARNING("[ExceptionHandle][CheckExceptionCqe] userDevId unavailable, fallback to local[%u]", devId);
        userDevId = static_cast<int32_t>(devId);
    }
    eschedMsg.deviceId = static_cast<uint32_t>(userDevId);
    (void)HcommEschedNotifyHost(devId, HCOMM_ESCHED_SUB_EVENT_EXCEPTION, &eschedMsg);

    return HCCL_E_ROCE_TRANSFER;
}

// 把UB类错误码转换成hccl result对应的错误码
uint32_t ExceptionHandle::SwitchCqeErrCodeToHcclErrCode(uint32_t cqeErrCode)
{
    switch (cqeErrCode) {
        case URMA_STARTS_CQE_FAILEDERR:
            return HCCL_E_INTERNAL;
        default:
            return HCCL_E_ROCE_TRANSFER;
    }
}

HcclResult ExceptionHandle::FillExceptionInfo(
    HcommExceptionInfo& exceptionInfo, hccl::Thread* thread, uint32_t taskId, const rtLogicCqReport_t& cqeException)
{
    CHK_PTR_NULL(thread);

    exceptionInfo = {};
    exceptionInfo.header.version = HCOMM_EXCEPTION_VERSION;
    exceptionInfo.header.magicWord = HCOMM_EXCEPTION_MAGIC_WORD;
    exceptionInfo.header.size = sizeof(HcommExceptionInfo);
    exceptionInfo.expandInfo.type = HCOMM_EXCEPTION_INVALID;

    exceptionInfo.thread = ReinterpretAs<uint64_t>(thread);
    exceptionInfo.channel = 0;
    exceptionInfo.taskId = taskId;
    constexpr uint32_t UB_CQE_STATUS_INVALID = 0xFF; // 获取ubCqeStatus调用hrtGetDeviceType失败时或其他场景的无效标志
    uint32_t ubCqeErrCode = 0;
    const auto devType = hcomm::devtype_detail::FetchDevType(__func__);
    if (!devType.has_value()) {
        ubCqeErrCode = UB_CQE_STATUS_INVALID;
    } else if (*devType == DevType::DEV_TYPE_950) {
        constexpr uint32_t UB_CQE_STATUS_MASK = 0xFF; // ubCqeStatus取低8位
        ubCqeErrCode = static_cast<uint32_t>(cqeException.errorCode & UB_CQE_STATUS_MASK);
    } else if (*devType == DevType::DEV_TYPE_960) {
        ubCqeErrCode = static_cast<uint32_t>(cqeException.u1.info[0].status);
    } else {
        ubCqeErrCode = UB_CQE_STATUS_INVALID;
        HCCL_ERROR(
            "[ExceptionHandle][FillExceptionInfo] this chip type[%u] is not supported yet",
            static_cast<uint32_t>(*devType));
    }
    exceptionInfo.retCode = SwitchCqeErrCodeToHcclErrCode(ubCqeErrCode);
    exceptionInfo.expandInfo.type = HCOMM_EXCEPTION_STARS;
    exceptionInfo.expandInfo.detail.starsInfo.starsErrcode = cqeException.errorType;
    exceptionInfo.expandInfo.detail.starsInfo.sqeType = cqeException.sqeType;
    exceptionInfo.expandInfo.detail.starsInfo.statusMerged = ubCqeErrCode;

    return HCCL_SUCCESS;
}

void ExceptionHandle::LogCqeException(uint32_t devId, const rtLogicCqReport_t& cqeException) const
{
    const auto devType = hcomm::devtype_detail::FetchDevType(__func__);
    if (devType.has_value() && *devType == DevType::DEV_TYPE_960) {
        /* 960 的 UB CQE status 存放于 u1.info[0]，errorCode 字段在 960 上无实际意义，改打印 u1.info[0] 的信息 */
        HCCL_ERROR(
            "[ExceptionHandle][LogCqeException] CQE exception detected, "
            "devId[%u], streamId[%u], taskId[%u], errorType[0x%x], "
            "jettyId[%u], ubCqeStatus[%u], ubCqeSubStatus[%u]",
            devId, cqeException.streamId, cqeException.taskId, cqeException.errorType,
            static_cast<uint32_t>(cqeException.u1.info[0].jettyId),
            static_cast<uint32_t>(cqeException.u1.info[0].status),
            static_cast<uint32_t>(cqeException.u1.info[0].subStatus));
    } else {
        HCCL_ERROR(
            "[ExceptionHandle][LogCqeException] CQE exception detected, "
            "devId[%u], streamId[%u], taskId[%u], errorCode[0x%x], errorType[0x%x]",
            devId, cqeException.streamId, cqeException.taskId, cqeException.errorCode, cqeException.errorType);
    }
}

HcclResult ExceptionHandle::HandleExceptionCqe()
{
    std::shared_lock<std::shared_mutex> rwlock(AicpuThreadProcess::GetMutex());
    const auto& handleThreads = AicpuThreadProcess::GetHandleThreadMap();

    for (const auto& [threadHandle, thread] : handleThreads) {
        if (thread == nullptr) {
            continue;
        }
        Hccl::StreamLite* streamLite = static_cast<Hccl::StreamLite*>(thread->GetStreamLitePtr());
        if (streamLite == nullptr) {
            continue;
        }

        uint32_t phyId = streamLite->GetDevPhyId();
        uint32_t localDevId = 0;
        drvError_t drvRet = drvGetLocalDevIDByHostDevID(phyId, &localDevId);
        if (drvRet != DRV_ERROR_NONE) {
            HCCL_ERROR(
                "[ExceptionHandle][HandleExceptionCqe] drvGetLocalDevIDByHostDevID failed, "
                "phyId=%u, ret=%d",
                phyId, drvRet);
            continue;
        }

        CheckExceptionCqe(thread, localDevId, threadHandle);
    }
    return HCCL_SUCCESS;
}

void ExceptionHandle::Call()
{
    // host 回调注册后 device 侧回调表常态为空，移除 IsEmpty 判空改为无条件轮询
    TRY_CATCH_PRINT_ERROR(HandleExceptionCqe());
}

void ExceptionHandle::ClearStreamState(uint32_t sqId)
{
    threadsPrinted_.erase(sqId);
    sqCqeErrorSet_.erase(sqId);
    HCCL_INFO("[ExceptionHandle][%s] sqId[%u] state cleared", __func__, sqId);
}

} // namespace hcomm
