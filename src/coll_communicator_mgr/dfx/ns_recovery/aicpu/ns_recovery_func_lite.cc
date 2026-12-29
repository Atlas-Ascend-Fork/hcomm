/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "ns_recovery_func_lite.h"
#include "kfc.h"
#include "sal_pub.h"
#include "ns_recovery_lite.h"
#include "coll_comm_aicpu_mgr.h"
#include <chrono>
#include <thread>

namespace hccl {
NsRecoveryFuncLite& NsRecoveryFuncLite::GetInstance()
{
    static NsRecoveryFuncLite func;
    return func;
}

void NsRecoveryFuncLite::Call()
{
    std::shared_lock<std::shared_mutex> rwlock(CollCommAicpuMgr::GetInstance().GetMutex());

    std::vector<std::pair<std::string, CollCommAicpu*>> aicpuCommInfo;
    auto ret = CollCommAicpuMgr::GetInstance().GetAllComms(aicpuCommInfo);
    if (ret != HCCL_SUCCESS) {
        HCCL_ERROR("[NsRecovery][BackGround] AicpuGetCommAll failed, errNo[0x%016llx]", ret);
        return;
    }
    for (auto& commInfo : aicpuCommInfo) {
        CollCommAicpu* deviceComm = commInfo.second;
        if (deviceComm->GetCommmStatus() == HcclCommStatus::HCCL_COMM_STATUS_INVALID) {
            continue;
        }
        HandleStopLaunch(deviceComm);
        HandleClean(deviceComm);
    }
}

void NsRecoveryFuncLite::HandleStopLaunch(CollCommAicpu* deviceComm) const
{
    if (deviceComm->GetCommmStatus() == HcclCommStatus::HCCL_COMM_STATUS_SUSPENDING) {
        return;
    }

    Hccl::KfcCommand cmd = deviceComm->GetNsRecoveryLitePtr()->BackGroundGetCmd();
    if (cmd != Hccl::KfcCommand::NS_STOP_LAUNCH) {
        return;
    }

    // 避免拿不到RecoveryStatus时日志刷屏
    if (!deviceComm->IsRecoveryStatusErrorReported()) {
        HCCL_RUN_INFO(
            "[BackGround][NsRecovery][%s] received KfcCommand[NS_STOP_LAUNCH], commId[%s], commStatus[%d]", __func__,
            deviceComm->GetIdentifier().c_str(), static_cast<int>(deviceComm->GetCommmStatus()));
    }

    // 设置NeedClean, 让aicpu kernel重执行流程 (if any) 感知ns快恢并退出kernel
    deviceComm->GetNsRecoveryLitePtr()->SetNeedClean(true);

    // 如果使能重执行, 检查aicpu kernel重执行流程是否退出, 以便占用recovery status
    if (deviceComm->GetCommRetryEnable()) {
        RecoveryStatus oldStatus = RecoveryStatus::RECOVERY_STATUS_DEFAULT;
        if (!deviceComm->GetOpRetryLite().RecoveryStatusCheck0AndSet(hccl::RECOVERY_STATUS_NS_RECOVERY, oldStatus)) {
            // 如果当前状态不是默认状态, 则说明aicpu kernel正处理重执行流程, 直接返回;
            // 等待aicpu kernel感知到NeedClean后退出, 背景线程再次调用HandleStopLaunch时,
            // 设置NS_RECOVERY状态并继续后续流程
            if (!deviceComm->IsRecoveryStatusErrorReported()) {
                HCCL_RUN_INFO(
                    "[Background][NsRecovery] wait aicpu kernel with opretry to exit, oldStatus[%d]", oldStatus);
                deviceComm->SetRecoveryStatusErrorReported(true);
            }
            return;
        }
        // 获取recovery status, 说明aicpu kernel重执行流程已退出; 本函数正式进入ns快恢流程
    }

    // 重置恢复日志打印
    deviceComm->SetRecoveryStatusErrorReported(false);

    deviceComm->SetCommmStatus(HcclCommStatus::HCCL_COMM_STATUS_SUSPENDING);
    auto* resMgr = deviceComm->GetCommEngineResMgr();
    if (resMgr == nullptr) {
        HCCL_WARNING(
            "[BackGround][NsRecovery][%s] commEngineResMgr is null, skip resume handle status write, commId[%s]",
            __func__, deviceComm->GetIdentifier().c_str());
    } else {
        std::shared_lock<std::shared_mutex> threadRwlock(resMgr->GetThreadMutex());
        const auto& resumeHandles = resMgr->GetAllThreadHandle();
        for (auto handle : resumeHandles) {
            (void)HcommThreadSetNsStatus(handle, HCOMM_THREAD_STATUS_SUSPENDING);
        }
    }
    deviceComm->GetNsRecoveryLitePtr()->BackGroundSetStatus(Hccl::KfcStatus::STOP_LAUNCH_DONE);
    HCCL_RUN_INFO(
        "[BackGround][NsRecovery][%s] commId[%s] send KfcStatus[STOP_LAUNCH_DONE]", __func__,
        deviceComm->GetIdentifier().c_str());
}

void NsRecoveryFuncLite::HandleClean(CollCommAicpu* deviceComm)
{
    if (!deviceComm->GetNsRecoveryLitePtr()->IsNeedClean()) {
        return;
    }
    Hccl::KfcCommand cmd = deviceComm->GetNsRecoveryLitePtr()->BackGroundGetCmd();
    if (cmd != Hccl::KfcCommand::NS_CLEAN) {
        return;
    }
    HCCL_INFO(
        "[BackGround][NsRecovery][%s] received KfcCommand[NS_CLEAN], commId[%s].", __func__,
        deviceComm->GetIdentifier().c_str());
    StreamClean(deviceComm);
    deviceComm->Clean();
    deviceComm->GetNsRecoveryLitePtr()->SetNeedClean(false);
    deviceComm->GetNsRecoveryLitePtr()->BackGroundSetStatus(Hccl::KfcStatus::CLEAN_DONE);

    HCCL_RUN_INFO(
        "[BackGround][NsRecovery][%s] commId[%s] send KfcStatus[CLEAN_DONE]", __func__,
        deviceComm->GetIdentifier().c_str());

    // 注意: 此时通信域状态为suspending,
    // 背景线程hcclCommTaskExceptionLite和CollRtsqPollCompletionDaemon不会再次进入处理流程

    // 如果使能重执行, 尝试重置retry flag
    if (deviceComm->GetCommRetryEnable()) {
        hccl::OpRetryLite& opRetryLite = deviceComm->GetOpRetryLite();
        const auto startTime = std::chrono::steady_clock::now();
        while (!opRetryLite.TryMarkNoNeedRetry()) {
            if (std::chrono::steady_clock::now() - startTime
                >= std::chrono::milliseconds(OpRetryLite::RETRY_STATE_WAIT_TIMEOUT_MS)) {
                HCCL_ERROR(
                    "[BackGround][NsRecovery][%s] wait background query timeout[%u ms], retryFlag[%u]; "
                    "background exec status: %s",
                    __func__, OpRetryLite::RETRY_STATE_WAIT_TIMEOUT_MS, opRetryLite.GetRetryFlag(),
                    opRetryLite.GetBackgroundLiteStatusStr().c_str());
                return;
            }
            std::this_thread::yield();
        }
    }
}

void NsRecoveryFuncLite::StreamClean(CollCommAicpu* deviceComm)
{
    // 查询停流是否完成
    u32 localDevId{0};
    auto ret = drvGetLocalDevIDByHostDevID(deviceComm->GetTopoInfo().devicePhyId, &localDevId);
    if (ret != DRV_ERROR_NONE) {
        HCCL_ERROR(
            "[BackGround][NsRecovery][%s] call drvGetLocalDevIDByHostDevID failed, commId[%s], devPhyId %u, ret %d",
            __func__, deviceComm->GetIdentifier().c_str(), deviceComm->GetTopoInfo().devicePhyId, ret);
        return;
    }
    if (DeviceQuery(localDevId, APP_ABORT_STAUTS::APP_ABORT_KILL_FINISH, 0U) != HCCL_SUCCESS) {
        deviceComm->GetNsRecoveryLitePtr()->BackGroundSetStatus(Hccl::KfcStatus::ERROR, Hccl::KfcErrType::EXEC);
        HCCL_ERROR(
            "[BackGround][NsRecovery][%s] Stream Stop failed, commId[%s]", __func__,
            deviceComm->GetIdentifier().c_str());
        return;
    }
    HCCL_INFO(
        "[BackGround][NsRecovery][%s] commId[%s] streamClean success.", __func__, deviceComm->GetIdentifier().c_str());
}

constexpr u64 NSEC_PER_SEC = 1000000000U;
inline u64 GetCurCpuTimestamp()
{
    struct timespec timestamp {
        0, 0
    };
    (void)clock_gettime(CLOCK_MONOTONIC_RAW, &timestamp);
    return static_cast<u64>((timestamp.tv_sec * NSEC_PER_SEC) + (timestamp.tv_nsec));
}

constexpr u32 FIVE_MILLISECOND_OF_USLEEP = 5000U;

HcclResult NsRecoveryFuncLite::DeviceQuery(const uint32_t devId, const uint32_t step, const uint64_t timeout)
{
    uint32_t status;
    uint64_t endTime;
    const uint64_t startTime = GetCurCpuTimestamp();
    bool flag = true;
    while (flag) {
        ts_ctrl_msg_body_t queryIn = {};
        ts_ctrl_msg_body_t queryAck = {};
        size_t ackCount = sizeof(ts_ctrl_msg_body_t);
        queryIn.type = OPERATION_TYPE::OP_QUERY_ABORT_STATUS;
        queryIn.u.query_task_info.choice = APP_ABORT_STS_QUERY_CHOICE::APP_ABORT_STS_QUERY_BY_PID;
        struct tsdrv_ctrl_msg para;
        para.tsid = 0;
        para.msg_len = sizeof(ts_ctrl_msg_body_t);
        para.msg = static_cast<void*>(&queryIn);
        const drvError_t ret = halTsdrvCtl(
            devId, TSDRV_CTL_CMD_CTRL_MSG, static_cast<void*>(&para), sizeof(tsdrv_ctrl_msg),
            static_cast<void*>(&queryAck), &ackCount);
        if ((ret != DRV_ERROR_NONE) || (ackCount != sizeof(ts_ctrl_msg_body_t))) {
            HCCL_ERROR("halTsdrvCtl failed. ret = %d", ret);
            return HcclResult::HCCL_E_DRV;
        }

        status = queryAck.u.query_task_ack_info.status;
        if (status >= step) {
            flag = false;
            break;
        }
        endTime = GetCurCpuTimestamp();
        if ((timeout != 0U) && ((endTime - startTime) > timeout)) {
            HCCL_ERROR("[DeviceQuery]kill query timeout.");
            return HcclResult::HCCL_E_TIMEOUT;
        }
        SaluSleep(FIVE_MILLISECOND_OF_USLEEP);
    }
    return HcclResult::HCCL_SUCCESS;
}

} // namespace hccl
