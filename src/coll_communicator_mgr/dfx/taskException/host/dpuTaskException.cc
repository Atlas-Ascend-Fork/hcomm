/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "dpuTaskException.h"
#include <memory>
#include "log.h"
#include "coll_comm.h"
#include "coll_comm_mgr.h"
#include "orion_adapter_hccp.h"
#include "hcomm_adapter_hccp.h"
#include <adapter_error_manager_pub.h>
#include "hccl_types.h"
#include "hcclCommTaskException.h"
#include "common/hccl_log_keywords_pub.h"
#include "task_info.h"
#include "global_mirror_tasks.h"
#include "cpu_thread.h" // 队列模式的失败痕迹落在 CpuTaskPipe 上，无异常区可读

namespace hcomm {

using namespace std;

constexpr uint32_t TASK_CONTEXT_SIZE = 50;
constexpr uint32_t TASK_CONTEXT_INFO_SIZE = LOG_TMPBUF_SIZE - 50;

std::string AicpuGetAndPrintClusterMonitorErr(const rtExceptionInfo* exceptionInfo);

HcclResult DpuTaskException::ProcessDpuException(const rtExceptionInfo_t* exceptionInfo, const TaskExceptionHost& host)
{
    DpuExceptionRecord record;
    std::string commId;
    // 痕迹随 DPU 线程实体释放，expRef 与 cpuThread 须持有到读完并清零为止
    hccl::DpuTaskExpMemRef expRef;
    std::shared_ptr<hccl::CpuThread> cpuThread;
    CHK_RET(GetDpuExceptionInfo(exceptionInfo, record, commId, expRef, cpuThread));
    if (record.errCode == 0) {   // 没有dpu任务出错
        return HCCL_E_NOT_FOUND; // 调用处根据返回值判断执行逻辑，如果是success则代表dpu
                                 // taskexception执行成功，流程结束。notfound则表示不是dpu任务出错，执行后续流程。
    }

    HCCL_ERROR("[DpuTaskException][ProcessDpuException] Task from HCCL run failed.");

    CHK_RET(ReportDpuException(exceptionInfo, record, commId, host));

    hccl::CpuTaskPipe* queuePipe = (record.fromQueue && cpuThread != nullptr) ? cpuThread->GetTaskPipe() : nullptr;
    return ClearDpuExceptionInfo(exceptionInfo, commId, queuePipe);
}

HcclResult DpuTaskException::GetDpuExceptionInfo(
    const rtExceptionInfo_t* exceptionInfo, DpuExceptionRecord& record, std::string& commId,
    hccl::DpuTaskExpMemRef& expRef, std::shared_ptr<hccl::CpuThread>& cpuThread)
{
    expRef.addr = nullptr;
    expRef.keepAlive = nullptr;
    cpuThread = nullptr;
    // 收编后异常区随 DPU 线程走 ThreadMgr 链，不再跨 so 读 g_taskExpMemMap；快照只取 commId，
    // 遍历中按 id 反查，避免直接解引用快照里的裸指针（可能已被并发销毁）。
    std::vector<std::string> commIds = hccl::CollCommMgr::GetInstance().SnapshotCollComms();
    for (const std::string& curCommId : commIds) {
        HcclResult ret = GetLegacyExceptionInfo(exceptionInfo, curCommId, record, expRef);
        if (ret == HCCL_SUCCESS) {
            commId = curCommId;
            return HCCL_SUCCESS;
        }
        CHK_PRT_RET(ret != HCCL_E_NOT_FOUND, HCCL_ERROR("[%s] get legacy exception info failed", __func__), ret);

        ret = GetQueueExceptionInfo(exceptionInfo, curCommId, record, cpuThread);
        if (ret == HCCL_SUCCESS) {
            commId = curCommId;
            return HCCL_SUCCESS;
        }
        CHK_PRT_RET(ret != HCCL_E_NOT_FOUND, HCCL_ERROR("[%s] get queue exception info failed", __func__), ret);
    }
    HCCL_RUN_WARNING("[%s] no dpu exception found. maybe not dpu task, please check if dpu ERROR before.", __func__);
    return HCCL_SUCCESS;
}

HcclResult DpuTaskException::GetLegacyExceptionInfo(
    const rtExceptionInfo_t* exceptionInfo, const std::string& commId, DpuExceptionRecord& record,
    hccl::DpuTaskExpMemRef& expRef)
{
    uint32_t devId = 0;
    if (hccl::CollCommMgr::GetInstance().GetDpuDevId(commId, devId) != HCCL_SUCCESS
        || devId != exceptionInfo->deviceid) {
        return HCCL_E_NOT_FOUND; // 该通信域未拉起 DPU 线程，或 legacy 实体缺失、非本设备的 DPU 任务
    }
    hccl::DpuTaskExpMemRef curRef;
    if (hccl::CollCommMgr::GetInstance().GetDpuTaskExpMem(commId, curRef) != HCCL_SUCCESS || curRef.addr == nullptr) {
        return HCCL_E_NOT_FOUND;
    }
    // 排布：|stopflag[1]|hcclret[2]|dstret[2]|opIndex[4]|taskId[4]|streamId[4]|reserved[3]|
    // dstret 是 host 侧读出的槽位；hcclret 由 AICPU 侧读完即清零，host 读它可能已被清零。
    uint8_t* const base = static_cast<uint8_t*>(curRef.addr);
    constexpr size_t DSTRET_OFFSET = sizeof(uint8_t) + sizeof(uint16_t);
    constexpr size_t OPINDEX_OFFSET = DSTRET_OFFSET + sizeof(uint16_t);
    constexpr size_t TASKID_OFFSET = OPINDEX_OFFSET + sizeof(u32);
    constexpr size_t STREAMID_OFFSET = TASKID_OFFSET + sizeof(u32);
    uint16_t dpuErrCode = 0;
    errno_t ret = memcpy_s(&dpuErrCode, sizeof(uint16_t), base + DSTRET_OFFSET, sizeof(uint16_t));
    if (ret != EOK) {
        HCCL_ERROR("[%s] memcpy_s get dpu dstRet failed, ret[%d].", __func__, ret);
        return HCCL_E_INTERNAL;
    }
    if (dpuErrCode == 0) {
        return HCCL_E_NOT_FOUND; // 错误码为空说明不是本通信域的异常，继续找
    }
    ret = memcpy_s(&record.opIndex, sizeof(u32), base + OPINDEX_OFFSET, sizeof(u32));
    CHK_PRT_RET(
        ret != EOK, HCCL_ERROR("[%s] memcpy_s get dpu opIndex failed, ret[%d].", __func__, ret), HCCL_E_INTERNAL);
    ret = memcpy_s(&record.taskId, sizeof(u32), base + TASKID_OFFSET, sizeof(u32));
    CHK_PRT_RET(
        ret != EOK, HCCL_ERROR("[%s] memcpy_s get dpu taskId failed, ret[%d].", __func__, ret), HCCL_E_INTERNAL);
    ret = memcpy_s(&record.streamId, sizeof(u32), base + STREAMID_OFFSET, sizeof(u32));
    CHK_PRT_RET(
        ret != EOK, HCCL_ERROR("[%s] memcpy_s get dpu streamId failed, ret[%d].", __func__, ret), HCCL_E_INTERNAL);
    record.errCode = dpuErrCode;
    record.fromQueue = false;
    expRef = curRef;
    return HCCL_SUCCESS;
}

HcclResult DpuTaskException::GetQueueExceptionInfo(
    const rtExceptionInfo_t* exceptionInfo, const std::string& commId, DpuExceptionRecord& record,
    std::shared_ptr<hccl::CpuThread>& cpuThread)
{
    std::shared_ptr<hccl::CpuThread> curThread;
    if (hccl::CollCommMgr::GetInstance().GetCpuThread(commId, curThread) != HCCL_SUCCESS || curThread == nullptr) {
        return HCCL_E_NOT_FOUND;
    }
    hccl::CpuTaskPipe* pipe = curThread->GetTaskPipe();
    if (pipe == nullptr || pipe->GetDevId() != exceptionInfo->deviceid) {
        return HCCL_E_NOT_FOUND; // 未走队列模式，或不是本设备的失败记录
    }
    uint32_t errCode = 0;
    if (!pipe->GetDpuException(errCode, record.taskId, record.streamId, record.opIndex)) {
        return HCCL_E_NOT_FOUND;
    }
    record.errCode = static_cast<u16>(errCode);
    record.fromQueue = true;
    cpuThread = curThread;
    return HCCL_SUCCESS;
}

HcclResult DpuTaskException::ReportDpuException(
    const rtExceptionInfo_t* exceptionInfo, const DpuExceptionRecord& record, const std::string& commId,
    const TaskExceptionHost& host)
{
    const uint16_t dpuErrCode = record.errCode;
    const u32 infoStreamId = record.streamId;
    const u32 infoTaskId = record.taskId;
    Hccl::TaskInfo* lastDpuTask = nullptr;
    if (infoTaskId != 0 || infoStreamId != 0) {
        HcclResult findRet = Hccl::GlobalMirrorTasks::Instance().FindTaskInfo(
            exceptionInfo->deviceid, infoStreamId, infoTaskId, lastDpuTask);
        if (findRet != HCCL_SUCCESS || lastDpuTask == nullptr) {
            HCCL_ERROR(
                "[DpuTaskException][%s] FindTaskInfo fail, deviceId[%u], streamId[%u], taskId[%u], opIndex[%u], "
                "ret[%d], dpuErrCode[%u], commId[%s].",
                __func__, exceptionInfo->deviceid, StoredToReportStreamId(commId, infoStreamId), infoTaskId,
                record.opIndex, findRet, dpuErrCode, commId.c_str());
            return HCCL_SUCCESS;
        }
    }

    if (lastDpuTask != nullptr) {
        HandleDpuErrorReport(exceptionInfo, *lastDpuTask, dpuErrCode, commId, host);
    } else {
        HCCL_ERROR(
            "[DpuTaskException][%s] errorCode[%d], devId[%u], opIndex[%u], commId[%s] (task info not found in queue)",
            __func__, dpuErrCode, exceptionInfo->deviceid, record.opIndex, commId.c_str());
    }
    return HCCL_SUCCESS;
}

HcclResult DpuTaskException::ClearDpuExceptionInfo(
    const rtExceptionInfo_t* exceptionInfo, const std::string& commId, hccl::CpuTaskPipe* queuePipe)
{
    if (queuePipe != nullptr) {
        // 不清会导致下一次回调重复上报
        queuePipe->ClearDpuException();
        return HCCL_SUCCESS;
    }
    hccl::DpuTaskExpMemRef expRef;
    if (hccl::CollCommMgr::GetInstance().GetDpuTaskExpMem(commId, expRef) != HCCL_SUCCESS || expRef.addr == nullptr) {
        HCCL_ERROR(
            "[%s] commId[%s] deviceId[%u] not found during memset, may have been destroyed.", __func__, commId.c_str(),
            exceptionInfo->deviceid);
        return HCCL_E_NOT_FOUND;
    }
    void* taskExpPtr = expRef.addr;
    constexpr size_t CLEAR_OFFSET = sizeof(uint8_t) + sizeof(uint16_t);
    constexpr size_t CLEAR_SIZE
        = sizeof(uint16_t) + sizeof(u32) + sizeof(u32) + sizeof(u32); // dstRet + opIndex + taskId + streamId
    errno_t ret = memset_s(static_cast<uint8_t*>(taskExpPtr) + CLEAR_OFFSET, CLEAR_SIZE, 0, CLEAR_SIZE);
    CHK_PRT_RET(
        ret != EOK, HCCL_ERROR("[%s] memset_s clean dpu taskexception failed, ret[%d].", __func__, ret),
        HCCL_E_INTERNAL);
    return HCCL_SUCCESS;
}

void DpuTaskException::HandleDpuErrorReport(
    const rtExceptionInfo_t* exceptionInfo, const Hccl::TaskInfo& taskInfo, uint16_t hcclRet, const std::string& commId,
    const TaskExceptionHost& host)
{
    std::string stageErrInfo = "[TaskExec][RunFailed][DPU]";
    HCCL_ERROR(
        "%sTask from HCCL run failed, errorCode[%u], commId[%s].", stageErrInfo.c_str(), hcclRet, commId.c_str());
    HCCL_ERROR(
        "%sTask run failed, base information is deviceID:[%u], streamID(sqId):[%u], taskID(sqeId):[%u], taskType:[%s].",
        stageErrInfo.c_str(), exceptionInfo->deviceid, taskInfo.taskParam_.reportStreamId, taskInfo.taskId_,
        taskInfo.taskParam_.taskType.Describe().c_str());
    HCCL_ERROR("%sTask run failed, para information is %s.", stageErrInfo.c_str(), taskInfo.GetParaInfo().c_str());
    HCCL_ERROR(
        "%sTask run failed, groupRank information is %s.", stageErrInfo.c_str(), GetGroupRankInfo(taskInfo).c_str());
    PrintDpuTaskContextInfo(exceptionInfo->deviceid, taskInfo, stageErrInfo);
    std::string clusterMonitorErrMsg = AicpuGetAndPrintClusterMonitorErr(exceptionInfo);
    if (host.ShouldReportError()) {
        std::string baseInfo = Hccl::StringFormat(
            "streamID(sqId):[%u], taskID(sqeId):[%u], taskType:[%s]", taskInfo.taskParam_.reportStreamId,
            taskInfo.taskId_, taskInfo.taskParam_.taskType.Describe().c_str());
        RPT_INPUT_ERR(
            true, "EI0002",
            std::vector<std::string>({"remote_rankid", "base_information", "task_information", "group_rank_content"}),
            std::vector<std::string>(
                {std::to_string(taskInfo.remoteRank_), baseInfo, (taskInfo.GetParaInfo() + clusterMonitorErrMsg), ""}));
    } else {
        HCCL_WARNING(
            "[DpuTaskException] EI0002 already reported on device[%u], skip duplicate.", exceptionInfo->deviceid);
    }
}

void DpuTaskException::PrintDpuTaskContextInfo(
    uint32_t deviceId, const Hccl::TaskInfo& taskInfo, const std::string& stageErrInfo)
{
    Hccl::TaskInfoQueue* queue = nullptr;
    try {
        queue = Hccl::GlobalMirrorTasks::Instance().GetQueue(deviceId, taskInfo.streamId_);
    } catch (Hccl::HcclException& e) {
        HCCL_ERROR(
            "Exception task queue not found. deviceId[%u], streamId[%u].", deviceId,
            taskInfo.taskParam_.reportStreamId);
        return;
    }

    if (queue == nullptr) {
        HCCL_ERROR(
            "Exception task queue not found. deviceId[%u], streamId[%u].", deviceId,
            taskInfo.taskParam_.reportStreamId);
        return;
    }

    const u32 taskId = taskInfo.taskId_;
    auto func = [taskId](const unique_ptr<Hccl::TaskInfo>& task) {
        return task->taskId_ == taskId;
    };
    auto taskIterPtr = queue->Find(func);
    if (taskIterPtr == nullptr || *taskIterPtr == *queue->End()) {
        HCCL_ERROR(
            "Exception task queue not found. deviceId[%u], streamId[%u], taskId[%u].", deviceId,
            taskInfo.taskParam_.reportStreamId, taskId);
        return;
    }

    vector<Hccl::TaskInfo*> taskContext{};
    for (uint32_t i = 0; i < TASK_CONTEXT_SIZE; ++i) {
        if ((**taskIterPtr)->taskId_ > taskId) {
            HCCL_ERROR(
                "[%s]prev taskId[%u] is bigger than err taskId[%u], traversal end.", __func__, (**taskIterPtr)->taskId_,
                taskId);
            break;
        }
        taskContext.emplace_back((**taskIterPtr).get());
        if (*taskIterPtr == *queue->Begin()) {
            break;
        }
        --(*taskIterPtr);
    }

    HCCL_ERROR(
        "%s Task run failed, context sequence before error task is "
        "[SDMA:M(rank), DpuNotifyWait:DPU_NW(rank,id), DpuInlineWrite:DPU_IW(rank,id), "
        "DpuWriteWithNotify:DPU_WWN(rank,id), "
        "DpuWriteReduceWithNotify:DPU_WRN(rank,id), DpuChannelFence:DPU_CF(rank), DpuThreadFence:DPU_TF(rank), "
        "DpuThreadNotifyRecord:DPU_TNR(rank,id), DpuThreadNotifyWait:DPU_TNW(rank,id)]:",
        stageErrInfo.c_str());

    std::string taskContextInfo = "";
    Hccl::TaskInfo* lastTask = nullptr;
    for (size_t i = 0; i < taskContext.size(); ++i) {
        if (taskContext[i] == nullptr) {
            continue;
        }
        if (lastTask == nullptr) {
            lastTask = taskContext[i];
        }
        std::string conciseInfo = taskContext[i]->GetConciseBaseInfo();
        conciseInfo += ",";
        u32 lastOpIndex = GetOpIndex(lastTask);
        u32 curOpIndex = GetOpIndex(taskContext[i]);
        bool overSize = (taskContextInfo.size() + conciseInfo.size()) >= TASK_CONTEXT_INFO_SIZE;
        if (overSize || (lastOpIndex != curOpIndex)) {
            HCCL_ERROR(
                "%sTask run failed, opData information is %s.", stageErrInfo.c_str(),
                lastTask->GetIndopDataInfo().c_str());
            HCCL_ERROR("%s task sequence is OP(%u): %s", stageErrInfo.c_str(), lastOpIndex, taskContextInfo.c_str());
            taskContextInfo = "";
            lastTask = taskContext[i];
        }
        taskContextInfo += conciseInfo;
    }
    if (!taskContextInfo.empty() && lastTask != nullptr) {
        u32 lastOpIndex = GetOpIndex(lastTask);
        HCCL_ERROR(
            "%sTask run failed, opData information is %s.", stageErrInfo.c_str(), lastTask->GetIndopDataInfo().c_str());
        HCCL_ERROR("%s task sequence is OP(%u): %s", stageErrInfo.c_str(), lastOpIndex, taskContextInfo.c_str());
    }
    HCCL_ERROR("%s task sequence end.", stageErrInfo.c_str());
}

std::string DpuTaskException::GetGroupRankInfo(const Hccl::TaskInfo& taskInfo)
{
    if (taskInfo.dfxOpInfo_ == nullptr || taskInfo.dfxOpInfo_->comm_ == nullptr) {
        HCCL_ERROR("[DpuTaskException][%s]TaskInfo communicator is nullptr.", __func__);
        return "";
    }

    hccl::CollComm* communicator = static_cast<hccl::CollComm*>(taskInfo.dfxOpInfo_->comm_);
    return Hccl::StringFormat(
        "group:[%s], rankSize[%u], rankId[%u]", communicator->GetCommId().c_str(), communicator->GetRankSize(),
        communicator->GetMyRankId());
}

u32 DpuTaskException::GetOpIndex(const Hccl::TaskInfo* taskInfo)
{
    if (taskInfo == nullptr || taskInfo->dfxOpInfo_ == nullptr) {
        return UINT32_MAX;
    }
    return taskInfo->dfxOpInfo_->opIndex_;
}

u32 DpuTaskException::StoredToReportStreamId(const std::string& commId, u32 stored)
{
    u32 base = 0;
    if (hccl::CollCommMgr::GetInstance().GetChannelStreamIdBase(commId, base) != HCCL_SUCCESS) {
        return stored;
    }
    if (stored < base) {
        return stored;
    }
    return stored - base;
}
} // namespace hcomm
