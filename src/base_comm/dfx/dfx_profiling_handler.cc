/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstring>
#include <algorithm>
#include <string_view>
#include "dfx_profiling_handler.h"
#include "dfx/res_pub.h"
#include "dfx_dlprof_function.h"
#include "internal_exception.h"
#include "sal.h"
#include "task_param.h"
#include "aprof_pub.h"
#include "orion_adapter_rts.h"
#include "data_type.h"
#include "common/cast_utils_pub.h"
namespace Hccl {
constexpr uint32_t DPU_DEV_ID_MASK = (1U << 12);

namespace {
    std::string_view ExtractAlgNameFromTag(std::string_view algTag)
    {
        std::string_view algName;
        std::string_view prevToken;
        size_t start = 0;
        while (start <= algTag.size()) {
            size_t end = algTag.find('_', start);
            std::string_view token
                = (end == std::string_view::npos) ? algTag.substr(start) : algTag.substr(start, end - start);
            if (token == "host" || token == "device") {
                algName = prevToken;
            }
            prevToken = token;
            if (end == std::string_view::npos) {
                break;
            }
            start = end + 1;
        }
        return algName;
    }
} // namespace

// 防刷屏标志：与 device 侧 dfx_profiling_handler_lite.cc 中的实现独立，各自文件内 static
static std::atomic<bool> g_msprofErrWarned{false};
static void WarnMsprofErrorOnce(const char* func, int32_t ret)
{
    if (!g_msprofErrWarned.exchange(true)) {
        HCCL_RUN_WARNING(
            "[Profiling][%s] msprof interface call failed, ret[%d], subsequent errors will be suppressed", func, ret);
    }
}

DfxProfilingHandler DfxProfilingHandler::instance_;
std::atomic<uint64_t> DfxProfilingHandler::g_profSwitchVersion{0};

DfxProfilingHandler::DfxProfilingHandler() {}

DfxProfilingHandler::~DfxProfilingHandler() {}

DfxProfilingHandler& DfxProfilingHandler::GetInstance() { return instance_; }

uint32_t DfxProfilingHandler::GetCachedTid()
{
    thread_local uint32_t tid = static_cast<uint32_t>(SalGetTid());
    return tid;
}

void DfxProfilingHandler::InitLog() const
{
    if (LIKELY(HcclCheckLogLevel(HCCL_LOG_INFO) == 0)) {
        return;
    }
    for (auto i = 0; i < TaskParamType::__COUNT__; ++i) {
        TaskParamType type(static_cast<TaskParamType::Value>(i));
        std::string nameInfo = type.Describe();
        uint64_t hashId = GetProfHashId(nameInfo.c_str(), nameInfo.length());
        HCCL_INFO("[TaskParamType] nameInfo[%s] ret[%llu]", nameInfo.c_str(), hashId);
    }
}

HcclResult DfxProfilingHandler::Init()
{
    if (initializedFlag_.load(std::memory_order_relaxed)) {
        return HCCL_SUCCESS;
    }
    if (Hccl::DfxDlProfFunction::GetInstance().DfxDlProfFunctionInit() != HCCL_SUCCESS) {
        WarnMsprofErrorOnce("DfxDlProfFunctionInit", static_cast<int32_t>(HCCL_E_PROFILING));
        return HCCL_SUCCESS;
    }
    ProfCommandHandle callback = CommandHandleWrapper;
    auto ret = DfxDlProfFunction::GetInstance().dlMsprofRegisterCallback(HCCL, callback);
    if (ret != 0) {
        WarnMsprofErrorOnce("dlMsprofRegisterCallback", ret);
        return HCCL_SUCCESS;
    }
    cachedAlgTypeHashId_.store(GetProfHashId("AlgType::NA", strlen("AlgType::NA")));
    initializedFlag_.store(true, std::memory_order_relaxed);
    InitLog();
    return HCCL_SUCCESS;
}

int32_t DfxProfilingHandler::CommandHandleWrapper(uint32_t rtType, void* data, uint32_t len)
{
    return static_cast<int32_t>(instance_.CommandHandle(rtType, data, len));
}

void DfxProfilingHandler::ReportKernel() const {}

HcclResult
DfxProfilingHandler::ReportHostApi(OpType opType, uint64_t beginTime, uint64_t endTime, bool cachedReq, bool isAiCpu)
{
    uint32_t threadId = GetCachedTid();
    std::string profName(GetProfOpName(opType));
    if (isAiCpu) {
        profName += "AicpuKernel";
    }
    uint64_t cmdItemId = DfxDlProfFunction::GetInstance().dlMsprofStr2Id(profName.c_str(), profName.length());
    CHK_RET(ReportAclApi(opType, beginTime, endTime, cmdItemId, threadId, cachedReq));
    CHK_RET(ReportNodeApi(beginTime, endTime, cmdItemId, threadId, cachedReq));
    CHK_RET(ReportNodeBasicInfo(endTime, cmdItemId, threadId, cachedReq));
    return HCCL_SUCCESS;
}

HcclResult DfxProfilingHandler::ReportHcclOp(const DfxOpInfo& opInfo, bool cachedReq)
{
    uint32_t threadId = GetCachedTid();
    CHK_RET(ReportHcclOpInfo(opInfo.endTime_, opInfo, threadId, cachedReq));
    return HCCL_SUCCESS;
}

HcclResult DfxProfilingHandler::ReportHcclTaskApi(
    TaskParamType taskType, uint64_t beginTime, uint64_t endTime, bool isMasterStream, bool cachedReq, bool ignoreLevel,
    uint32_t threadId)
{
    MsprofApi reporterData{};
    reporterData.level = MSPROF_REPORT_HCCL_NODE_LEVEL;
    reporterData.type = isMasterStream ? MSPROF_REPORT_HCCL_MASTER_TYPE : MSPROF_REPORT_HCCL_SLAVE_TYPE;
    reporterData.threadId = threadId;
    reporterData.beginTime = beginTime;
    reporterData.endTime = endTime;
    if (IsSkipReportTaskType(taskType)) {
        return HCCL_SUCCESS;
    }
    const std::string proName(GetProfTaskOpNameV2(taskType));
    reporterData.itemId = GetProfHashId(proName.c_str(), proName.length());
    if (cachedReq) {
        std::lock_guard<std::mutex> lock(cachedTaskApiInfoMutex_);
        cachedTaskApiInfo_.push(reporterData);
    }
    if ((!enableHcclNode_) || (!ignoreLevel && !enableHcclL1_)) {
        return HCCL_SUCCESS;
    }
    HCCL_INFO(
        "ReportHcclTaskApi, enableHcclNode_[%d],ignoreLevel[%d],enableHcclL1_[%d],taskType[%s], beginTime[%llu], "
        "endTime[%llu], isMasterStream[%d], cachedReq[%d]",
        enableHcclNode_.load(), ignoreLevel, enableHcclL1_.load(), proName.c_str(), beginTime, endTime, isMasterStream,
        cachedReq);
    s32 ret = DfxDlProfFunction::GetInstance().dlMsprofReportApi(1, &reporterData);
    if (ret != 0) {
        WarnMsprofErrorOnce("dlMsprofReportApi", ret);
        return HCCL_SUCCESS;
    }
    return HCCL_SUCCESS;
}

void DfxProfilingHandler::SetCachedCclTag()
{
    std::lock_guard<std::mutex> lock(cachedCclTagMutex_);
    cachedNewCclTag_.clear();
    for (const auto& item : CMD_OP_TYPE_INFO_MAP) {
        const std::string& cclTag = item.second.second;
        cachedNewCclTag_[item.second.first] = GetProfHashId(cclTag.c_str(), cclTag.length());
    }
    if (cachedNewCclTag_.find(static_cast<uint32_t>(OpType::HCCLGROUPOP)) == cachedNewCclTag_.end()) {
        const std::string cclTag = "OpType::HCCLGROUPOP";
        cachedNewCclTag_[OpType::HCCLGROUPOP] = GetProfHashId(cclTag.c_str(), cclTag.length());
    }
}

uint32_t DfxProfilingHandler::GetTaskTypeValue(TaskParamType taskType) const
{
    switch (taskType) {
        case TaskParamType::TASK_DPU_WRITE:
        case TaskParamType::TASK_DPU_INLINE_WRITE:
        case TaskParamType::TASK_DPU_NOTIFY_WAIT:
        case TaskParamType::TASK_DPU_WRITE_WITH_NOTIFY:
        case TaskParamType::TASK_DPU_WRITE_REDUCE_WITH_NOTIFY:
        case TaskParamType::TASK_DPU_CHANNEL_FENCE:
        case TaskParamType::TASK_DPU_THREAD_FENCE:
        case TaskParamType::TASK_DPU_THREAD_NOTIFY_RECORD:
        case TaskParamType::TASK_DPU_THREAD_NOTIFY_WAIT:
            return static_cast<uint32_t>(ProfTaskType::TASK_DPU_HCCL_INFO);
        default:
            return static_cast<uint32_t>(ProfTaskType::TASK_HCCL_INFO);
    }
}

bool DfxProfilingHandler::IsSkipReportTaskType(TaskParamType taskType) const
{
    switch (taskType) {
        case TaskParamType::TASK_DPU_WRITE:
        case TaskParamType::TASK_DPU_INLINE_WRITE:
        case TaskParamType::TASK_DPU_NOTIFY_WAIT:
        case TaskParamType::TASK_DPU_WRITE_WITH_NOTIFY:
        case TaskParamType::TASK_DPU_WRITE_REDUCE_WITH_NOTIFY:
        case TaskParamType::TASK_DPU_CHANNEL_FENCE:
        case TaskParamType::TASK_DPU_THREAD_FENCE:
        case TaskParamType::TASK_DPU_THREAD_NOTIFY_RECORD:
        case TaskParamType::TASK_DPU_THREAD_NOTIFY_WAIT:
        case TaskParamType::TASK_DPU_KERNEL:
        case TaskParamType::TASK_AICPU_KERNEL:
            return true;
        default:
            return false;
    }
}

HcclResult DfxProfilingHandler::FillTaskAdditionInfo(const TaskInfo& taskInfo, MsprofAdditionalInfo& reporterData) const
{
    reporterData.level = MSPROF_REPORT_HCCL_NODE_LEVEL;
    reporterData.threadId = taskInfo.taskParam_.tid;
    FillProfCommonInfo(taskInfo, reporterData);

    switch (taskInfo.taskParam_.taskType) {
        case TaskParamType::TASK_DPU_WRITE:
        case TaskParamType::TASK_DPU_INLINE_WRITE:
        case TaskParamType::TASK_DPU_NOTIFY_WAIT:
        case TaskParamType::TASK_DPU_WRITE_WITH_NOTIFY:
        case TaskParamType::TASK_DPU_WRITE_REDUCE_WITH_NOTIFY:
        case TaskParamType::TASK_DPU_CHANNEL_FENCE:
        case TaskParamType::TASK_DPU_THREAD_FENCE:
        case TaskParamType::TASK_DPU_THREAD_NOTIFY_RECORD:
        case TaskParamType::TASK_DPU_THREAD_NOTIFY_WAIT:
            reporterData.type = static_cast<uint32_t>(ProfTaskType::TASK_DPU_HCCL_INFO);
            FillDpuProfInfo(taskInfo, reporterData);
            break;
        case TaskParamType::TASK_DPU_KERNEL:
        case TaskParamType::TASK_AICPU_KERNEL:
            return HCCL_SUCCESS;
        default:
            reporterData.type = static_cast<uint32_t>(ProfTaskType::TASK_HCCL_INFO);
            CHK_RET(FillProfTaskSpecificInfo(taskInfo, ReinterpretAs<MsprofHcclInfo*>(reporterData.data)));
            break;
    }
    DumpHCCLReportData(taskInfo, reporterData);
    s32 ret
        = DfxDlProfFunction::GetInstance().dlMsprofReportAdditionalInfo(1, &reporterData, sizeof(MsprofAdditionalInfo));
    if (ret != 0) {
        WarnMsprofErrorOnce("dlMsprofReportAdditionalInfo", ret);
        return HCCL_SUCCESS;
    }
    return HCCL_SUCCESS;
}

HcclResult DfxProfilingHandler::ReportHcclTaskDetails(const TaskInfo& taskInfo, bool cachedReq)
{
    if (enableHcclL1_ == false && !cachedReq) {
        return HCCL_SUCCESS;
    }
    if (taskInfo.dfxOpInfo_ == nullptr) {
        HCCL_WARNING("[%s] dfxOpInfo_ is nullptr, skip ReportHcclTaskDetails!", __func__);
        return HCCL_SUCCESS;
    }
    if (taskInfo.dfxOpInfo_->comm_ == nullptr) {
        HCCL_WARNING("[%s] comm_ is nullptr, skip ReportHcclTaskDetails!", __func__);
        return HCCL_SUCCESS;
    }
    if (cachedReq) {
        std::lock_guard<std::mutex> lock(cacheTaskInfosMutex_);
        cacheTaskInfos_.push_back(taskInfo);
    }
    if (enableHcclL1_ == false) {
        return HCCL_SUCCESS;
    }
    MsprofAdditionalInfo reporterData{};
    CHK_RET(FillTaskAdditionInfo(taskInfo, reporterData));
    return HCCL_SUCCESS;
}

void DfxProfilingHandler::ReportHcclTaskDetailsBatchLog(const std::vector<TaskInfo*>& taskInfos) const
{
    if (LIKELY(HcclCheckLogLevel(HCCL_LOG_INFO) == 0)) {
        return;
    }
    for (const auto& taskInfo : taskInfos) {
        HCCL_INFO("ReportHcclTaskDetailsBatchLog, taskType[%u]", GetTaskTypeValue(taskInfo->taskParam_.taskType));
    }
}

HcclResult DfxProfilingHandler::ReportHcclTaskDetailsBatch(const std::vector<TaskInfo*>& taskInfos, bool cachedReq)
{
    if (taskInfos.empty()) {
        HCCL_WARNING("[DfxProfilingHandler::ReportHcclTaskDetailsBatch] taskInfos is empty!");
        return HCCL_SUCCESS;
    }
    if (taskInfos[0]->dfxOpInfo_ == nullptr) {
        HCCL_WARNING("[DfxProfilingHandler::ReportHcclTaskDetailsBatch] taskInfo.dfxOpInfo_ is nullptr, skip!");
        return HCCL_SUCCESS;
    }
    if (taskInfos[0]->dfxOpInfo_->comm_ == nullptr) {
        HCCL_WARNING("[DfxProfilingHandler::ReportHcclTaskDetailsBatch] taskInfo.dfxOpInfo_->comm_ is nullptr, skip!");
        return HCCL_SUCCESS;
    }
    if (enableHcclL1_ == false && !cachedReq) {
        return HCCL_SUCCESS;
    }
    if (cachedReq) {
        std::lock_guard<std::mutex> lock(cacheTaskInfosMutex_);
        for (const auto& taskInfo : taskInfos) {
            cacheTaskInfos_.push_back(*taskInfo);
        }
    }
    if (enableHcclL1_ == false) {
        return HCCL_SUCCESS;
    }
    ReportHcclTaskDetailsBatchLog(taskInfos);
    for (const auto& taskInfo : taskInfos) {
        MsprofAdditionalInfo reporterData{};
        CHK_RET(FillTaskAdditionInfo(*taskInfo, reporterData));
    }
    return HCCL_SUCCESS;
}

void DfxProfilingHandler::FillProfCommonInfo(const TaskInfo& taskInfo, MsprofAdditionalInfo& reporterData) const
{
    if (taskInfo.dfxOpInfo_ == nullptr) {
        HCCL_WARNING("[ProfilingHandler][%s]taskInfo.dfxOpInfo_ is nullptr, skip GetProfCommonInfo.", __func__);
        return;
    }
    reporterData.timeStamp = taskInfo.taskParam_.endTime;
    reporterData.dataLen = sizeof(MsprofHcclInfo);
    auto* profInfo = reinterpret_cast<MsprofHcclInfo*>(reporterData.data);
    *profInfo = MsprofHcclInfo();

    const auto& profName = GetProfTaskOpNameV2(taskInfo.taskParam_.taskType);
    profInfo->itemId = GetProfHashId(profName.c_str(), profName.length());
    uint64_t cclTag = INVALID_U64;
    {
        std::lock_guard<std::mutex> lock(cachedCclTagMutex_);
        auto newCclTagIt = cachedNewCclTag_.find(taskInfo.dfxOpInfo_->op_.opType);
        cclTag = (newCclTagIt != cachedNewCclTag_.end()) ? newCclTagIt->second : INVALID_U64;
    }
    profInfo->cclTag = cclTag;
    if (taskInfo.dfxOpInfo_->comm_ == nullptr) {
        HCCL_WARNING("[ProfilingHandler][%s]taskInfo.dfxOpInfo_->comm_ is nullptr, skip GetProfCommonInfo.", __func__);
        return;
    }
    profInfo->groupName = taskInfo.dfxOpInfo_->groupNameHash_;
    profInfo->rankSize = taskInfo.dfxOpInfo_->rankSize_;
    profInfo->workFlowMode = static_cast<u32>(HcclWorkflowMode::HCCL_WORKFLOW_MODE_OP_BASE);
    profInfo->planeID = 0;
    profInfo->stage = 0;
    profInfo->role = static_cast<uint32_t>(TaskRole::DST);
    // durationEstimated 已废弃：msprof 不再读取该字段，固定填 0（910/950 仍在赋值，同样无效）。
    // 字段本身不能删：msprof 按固定的字段位置解析上报数据，删字段会导致解析错位。
    profInfo->durationEstimated = 0;
    profInfo->localRank = taskInfo.dfxOpInfo_->op_.myRank;
    profInfo->remoteRank = taskInfo.remoteRank_;
    profInfo->dataType = taskInfo.dfxOpInfo_->op_.dataType;
    profInfo->opType = taskInfo.dfxOpInfo_->op_.opType;
    profInfo->transportType = static_cast<int32_t>(SimpleTaskType::UB);
    if (profInfo->remoteRank == INVALID_VALUE_RANKID) {
        profInfo->transportType = static_cast<int32_t>(SimpleTaskType::LOCAL);
        profInfo->remoteRank = profInfo->localRank;
        profInfo->linkType = 0;
    }
}

HcclResult DfxProfilingHandler::FillProfTaskSpecificInfo(const TaskInfo& taskInfo, MsprofHcclInfo* profInfo) const
{
    const auto& taskType = taskInfo.taskParam_.taskType;
    const auto& taskPara = taskInfo.taskParam_.taskPara;
    switch (taskType) {
        case TaskParamType::TASK_SDMA:
        case TaskParamType::TASK_RDMA:
            profInfo->srcAddr = static_cast<u64>(reinterpret_cast<uintptr_t>(taskPara.DMA.src));
            profInfo->dstAddr = static_cast<u64>(reinterpret_cast<uintptr_t>(taskPara.DMA.dst));
            profInfo->dataSize = static_cast<u32>(taskPara.DMA.size);
            profInfo->notifyID = taskPara.DMA.notifyID;
            profInfo->linkType = static_cast<uint16_t>(taskPara.DMA.linkType);
            break;
        case TaskParamType::TASK_REDUCE_INLINE:
        case TaskParamType::TASK_REDUCE_TBE:
            profInfo->srcAddr = static_cast<u64>(reinterpret_cast<uintptr_t>(taskPara.Reduce.src));
            profInfo->dstAddr = static_cast<u64>(reinterpret_cast<uintptr_t>(taskPara.Reduce.dst));
            profInfo->dataSize = static_cast<u32>(taskPara.Reduce.size);
            profInfo->notifyID = taskPara.Reduce.notifyID;
            profInfo->linkType = static_cast<uint16_t>(taskPara.Reduce.linkType);
            break;
        case TaskParamType::TASK_NOTIFY_RECORD:
        case TaskParamType::TASK_NOTIFY_WAIT:
            profInfo->notifyID = taskPara.Notify.notifyID;
            break;
        case TaskParamType::TASK_CCU:
            HCCL_INFO("current taskType is TASK_CCU");
            CHK_RET(ReportCcuInfo(taskInfo));
            break;
        default:
            break;
    }
    return HCCL_SUCCESS;
}

void DfxProfilingHandler::ConvertHcclInfoToDpuTrack(MsprofAdditionalInfo& reporterData) const
{
    auto* profInfo = reinterpret_cast<MsprofHcclInfo*>(reporterData.data);
    uint64_t itemId = profInfo->itemId;
    uint64_t cclTag = profInfo->cclTag;
    uint64_t groupName = profInfo->groupName;
    uint32_t localRank = profInfo->localRank;
    uint32_t remoteRank = profInfo->remoteRank;
    uint32_t rankSize = profInfo->rankSize;
    uint32_t workFlowMode = profInfo->workFlowMode;
    uint16_t planeID = static_cast<uint16_t>(profInfo->planeID);
    uint32_t stage = profInfo->stage;
    uint32_t role = profInfo->role;
    // durationEstimated 已废弃：msprof 不再读取该字段，仅原样拷贝到 DPU 结构体，无业务含义
    // 字段本身不能删：msprof 按固定的字段位置解析上报数据，删字段会导致解析错位。
    double durationEstimated = profInfo->durationEstimated;

    reporterData.dataLen = sizeof(MsprofDpuHcclTrack);
    auto* dpuProfInfo = reinterpret_cast<MsprofDpuHcclTrack*>(reporterData.data);
    *dpuProfInfo = MsprofDpuHcclTrack();

    dpuProfInfo->itemId = itemId;
    dpuProfInfo->cclTag = cclTag;
    dpuProfInfo->groupName = groupName;
    dpuProfInfo->localRank = localRank;
    dpuProfInfo->remoteRank = remoteRank;
    dpuProfInfo->rankSize = rankSize;
    dpuProfInfo->workFlowMode = static_cast<uint8_t>(workFlowMode);
    dpuProfInfo->planeID = planeID;
    dpuProfInfo->stage = stage;
    dpuProfInfo->role = static_cast<uint8_t>(role);
    dpuProfInfo->durationEstimated = durationEstimated;
}

void DfxProfilingHandler::FillDpuTaskParaDetails(const TaskInfo& taskInfo, MsprofDpuHcclTrack* dpuProfInfo) const
{
    const auto& taskPara = taskInfo.taskParam_.taskPara;
    switch (taskInfo.taskParam_.taskType) {
        case TaskParamType::TASK_DPU_WRITE:
        case TaskParamType::TASK_DPU_INLINE_WRITE:
        case TaskParamType::TASK_DPU_WRITE_WITH_NOTIFY:
            dpuProfInfo->srcAddr = static_cast<u64>(reinterpret_cast<uintptr_t>(taskPara.DMA.src));
            dpuProfInfo->dstAddr = static_cast<u64>(reinterpret_cast<uintptr_t>(taskPara.DMA.dst));
            dpuProfInfo->dataSize = static_cast<u32>(taskPara.DMA.size);
            dpuProfInfo->notifyID = taskPara.DMA.notifyID;
            break;
        case TaskParamType::TASK_DPU_WRITE_REDUCE_WITH_NOTIFY:
            dpuProfInfo->srcAddr = ReinterpretAs<u64>(taskPara.Reduce.src);
            dpuProfInfo->dstAddr = ReinterpretAs<u64>(taskPara.Reduce.dst);
            dpuProfInfo->dataSize = static_cast<u32>(taskPara.Reduce.size);
            dpuProfInfo->notifyID = taskPara.Reduce.notifyID;
            break;
        case TaskParamType::TASK_DPU_NOTIFY_WAIT:
        case TaskParamType::TASK_DPU_CHANNEL_FENCE:
        case TaskParamType::TASK_DPU_THREAD_NOTIFY_RECORD:
        case TaskParamType::TASK_DPU_THREAD_NOTIFY_WAIT:
            dpuProfInfo->notifyID = taskPara.Notify.notifyID;
            break;
        default:
            break;
    }
}

void DfxProfilingHandler::FillDpuProfInfo(const TaskInfo& taskInfo, MsprofAdditionalInfo& reporterData) const
{
    if (taskInfo.dfxOpInfo_ == nullptr) {
        HCCL_WARNING("[DfxProfilingHandler::FillDpuProfInfo] taskInfo.dfxOpInfo_ is nullptr, skip GetDpuProfInfo!");
        return;
    }
    ConvertHcclInfoToDpuTrack(reporterData);
    auto* dpuProfInfo = reinterpret_cast<MsprofDpuHcclTrack*>(reporterData.data);
    dpuProfInfo->dataType = static_cast<uint32_t>(taskInfo.dfxOpInfo_->op_.dataType);
    uint32_t reduceOpValue = static_cast<uint32_t>(taskInfo.dfxOpInfo_->op_.reduceOp);
    dpuProfInfo->opType = (reduceOpValue > static_cast<uint32_t>(ReduceOp::EQUAL)) ? INVALID_TYPE_VALUE : reduceOpValue;
    dpuProfInfo->transportType = static_cast<uint32_t>(SimpleTaskType::ROCE);
    dpuProfInfo->aicpu_task_id = taskInfo.taskParam_.aicpuTaskId;
    dpuProfInfo->npuDevId = taskInfo.taskParam_.npuDevId;
    dpuProfInfo->dpuDevId = DPU_DEV_ID_MASK;
    const auto& taskPara = taskInfo.taskParam_.taskPara;
    dpuProfInfo->linkType = (taskInfo.taskParam_.taskType == TaskParamType::TASK_DPU_WRITE_REDUCE_WITH_NOTIFY) ?
                                static_cast<uint16_t>(taskPara.Reduce.linkType) :
                                static_cast<uint16_t>(taskPara.DMA.linkType);
    if (dpuProfInfo->remoteRank == INVALID_VALUE_RANKID) {
        dpuProfInfo->transportType = static_cast<uint32_t>(SimpleTaskType::LOCAL);
        dpuProfInfo->remoteRank = dpuProfInfo->localRank;
        dpuProfInfo->linkType = 0;
    }
    dpuProfInfo->taskId = taskInfo.taskId_;
    dpuProfInfo->streamId = static_cast<uint16_t>(taskInfo.taskParam_.reportDfxId);
    dpuProfInfo->timeStamp = taskInfo.taskParam_.beginTime;
    HCCL_INFO(
        "[FillDpuProfInfo]taskId[%u], streamId[%u], npuDevId[%u], dpuDevId[%u], "
        "starttime[%llu], endtime[%llu], aicputaskId[%u].",
        dpuProfInfo->taskId, dpuProfInfo->streamId, dpuProfInfo->npuDevId, dpuProfInfo->dpuDevId,
        dpuProfInfo->timeStamp, reporterData.timeStamp, dpuProfInfo->aicpu_task_id);
    FillDpuTaskParaDetails(taskInfo, dpuProfInfo);
}

void DfxProfilingHandler::DumpHCCLReportData(const TaskInfo& taskInfo, const MsprofAdditionalInfo& reporterData) const
{
    if (LIKELY(HcclCheckLogLevel(HCCL_LOG_INFO) == 0)) {
        return;
    }
    if (reporterData.type == static_cast<uint32_t>(ProfTaskType::TASK_HCCL_INFO)) {
        auto* profInfo = reinterpret_cast<const MsprofHcclInfo*>(reporterData.data);
        HCCL_INFO(
            "MsprofAdditionalInfo profInfo: timeStamp[%llu], itemId[%llu], cclTag[%llu], groupName[%llu], "
            "localRank[%u], remoteRank[%u], rankSize[%u], workFlowMode[%u], planeID[%u], ctxId[%u], "
            "stage[%u], role[%u], durationEstimated[%f us], taskType[%d]",
            reporterData.timeStamp, profInfo->itemId, profInfo->cclTag, profInfo->groupName, profInfo->localRank,
            profInfo->remoteRank, profInfo->rankSize, profInfo->workFlowMode, profInfo->planeID, profInfo->ctxId,
            profInfo->stage, profInfo->role, profInfo->durationEstimated,
            static_cast<int>(taskInfo.taskParam_.taskType));
        HCCL_INFO(
            "MsprofAdditionalInfo profInfo detail: srcAddr[0x%llx], dstAddr[0x%llx], dataSize[%llu], notifyID[%llu], "
            "linkType[%u], opType[%s], transportType[%u], dataType[%s], rdmaType[%u]",
            profInfo->srcAddr, profInfo->dstAddr, profInfo->dataSize, profInfo->notifyID, profInfo->linkType,
            OpTypeToSerialString(profInfo->opType).c_str(), profInfo->transportType,
            DataTypeToSerialString(profInfo->dataType).c_str(), profInfo->rdmaType);
    } else {
        auto* dpuProfInfo = reinterpret_cast<const MsprofDpuHcclTrack*>(reporterData.data);
        HCCL_INFO(
            "MsprofAdditionalInfo dpuProfInfo: timeStamp[%llu], itemId[%llu], cclTag[%llu], groupName[%llu], "
            "localRank[%u], remoteRank[%u], rankSize[%u], workFlowMode[%u], planeID[%u], "
            "stage[%u], role[%u], durationEstimated[%f us], taskType[%d]",
            reporterData.timeStamp, dpuProfInfo->itemId, dpuProfInfo->cclTag, dpuProfInfo->groupName,
            dpuProfInfo->localRank, dpuProfInfo->remoteRank, dpuProfInfo->rankSize, dpuProfInfo->workFlowMode,
            dpuProfInfo->planeID, dpuProfInfo->stage, dpuProfInfo->role, dpuProfInfo->durationEstimated,
            static_cast<int>(taskInfo.taskParam_.taskType));
        HCCL_INFO(
            "MsprofAdditionalInfo dpuProfInfo detail: srcAddr[0x%llx], dstAddr[0x%llx], dataSize[%llu], "
            "notifyID[%llu], "
            "linkType[%u], opType[%s], transportType[%u], dataType[%s], rdmaType[%u], "
            "taskId[%u], aicpu_task_id[%u], streamId[%u], npuDevId[%u], dpuDevId[%u], timeStamp[%llu]",
            dpuProfInfo->srcAddr, dpuProfInfo->dstAddr, dpuProfInfo->dataSize, dpuProfInfo->notifyID,
            dpuProfInfo->linkType,
            ReduceOpToString(ReduceOp(static_cast<ReduceOp::Value>(dpuProfInfo->opType))).c_str(),
            dpuProfInfo->transportType, DataTypeToSerialString(dpuProfInfo->dataType).c_str(), dpuProfInfo->rdmaType,
            dpuProfInfo->taskId, dpuProfInfo->aicpu_task_id, dpuProfInfo->streamId, dpuProfInfo->npuDevId,
            dpuProfInfo->dpuDevId, dpuProfInfo->timeStamp);
    }
}

void DfxProfilingHandler::LogCcuTaskInfo(
    const CcuProfilingInfo& info, const TaskInfo& taskInfo, uint64_t itemId, uint64_t groupName, u32 rankId,
    u32 ranksize) const
{
    HCCL_INFO(
        "[ProfilingHandler]GetCcuTaskInfo, ccuTaskInfo data is: version[%u], workFlowMode[%u], itemId[%llu], "
        "groupName[%llu], rankId[%u], ranksize[%u], streamId[%u], taskId[%u], dieId[%u], "
        "missionId[%u],instrId[%u]",
        0, static_cast<u32>(HcclWorkflowMode::HCCL_WORKFLOW_MODE_OP_BASE), itemId, groupName, rankId, ranksize,
        taskInfo.streamId_, taskInfo.taskId_, info.dieId, info.missionId, info.instrId);
}

void DfxProfilingHandler::LogCcuWaitSignalInfo(
    const CcuProfilingInfo& info, const TaskInfo& taskInfo, uint64_t itemId, uint64_t groupName, u32 rankId,
    u32 ranksize) const
{
    HCCL_INFO(
        "[ProfilingHandler]GetCcuWaitSignalInfo, waitSignalInfo data is: version[%u], itemId[%llu], groupName[%llu], "
        "rankId[%u], ranksize[%u], workFlowMode[%u], streamId[%u], taskId[%u], dieId[%u],instrId[%u],missionId[%u], "
        "ckeId[%u],mask[%u]",
        0, itemId, groupName, rankId, ranksize, static_cast<u32>(HcclWorkflowMode::HCCL_WORKFLOW_MODE_OP_BASE),
        taskInfo.streamId_, taskInfo.taskId_, info.dieId, info.instrId, info.missionId, info.ckeId, info.mask);
}

void DfxProfilingHandler::LogCcuGroupInfo(
    const CcuProfilingInfo& info, const TaskInfo& taskInfo, uint64_t itemId, uint64_t groupName, u32 rankId,
    u32 ranksize) const
{
    HCCL_INFO(
        "[ProfilingHandler]GetCcuGroupInfo, ccuGroupInfo data is: version[%u], itemId[%llu], "
        "groupName[%llu], rankId[%u], ranksize[%u], workFlowMode[%u], streamId[%u], taskId[%u], "
        "dieId[%u],instrId[%u],missionId[%u], dataSize[%llu]",
        0, itemId, groupName, rankId, ranksize, static_cast<u32>(HcclWorkflowMode::HCCL_WORKFLOW_MODE_OP_BASE),
        taskInfo.streamId_, taskInfo.taskId_, info.dieId, info.instrId, info.missionId, info.dataSize);
    if (info.reduceOpType != INVALID_TYPE_VALUE) {
        HCCL_INFO("ccuGroupInfo reduceOpType is [%d]", static_cast<int>(info.reduceOpType));
    }
    if (info.inputDataType != INVALID_TYPE_VALUE) {
        HCCL_INFO("ccuGroupInfo inputDataType is [%d]", static_cast<int>(info.inputDataType));
    }
    if (info.outputDataType != INVALID_TYPE_VALUE) {
        HCCL_INFO("ccuGroupInfo outputDataType is [%d]", static_cast<int>(info.outputDataType));
    }
    for (auto i = 0; i < CCU_MAX_CHANNEL_NUM; i++) {
        if (info.channelId[i] != INVALID_VALUE_CHANNELID) {
            u32 remoteRankId = (taskInfo.getRemoteRankByHandle_ != nullptr) ?
                                   taskInfo.getRemoteRankByHandle_(info.channelHandle[i]) :
                                   INVALID_VALUE_RANKID;
            if (remoteRankId != INVALID_VALUE_RANKID) {
                HCCL_INFO(
                    "[ProfilingHandler]GetCcuGroupInfo, ccuGroupInfo data is: channelId[%d] = %u, "
                    "remoteRankId[%d] = %u",
                    i, info.channelId[i], i, remoteRankId);
            }
        }
    }
}

void DfxProfilingHandler::ReportCcuInfoLog(const TaskInfo& taskInfo) const
{
    if (LIKELY(HcclCheckLogLevel(HCCL_LOG_INFO) == 0)) {
        return;
    }
    if (!enableHcclL1_) {
        return;
    }
    if (taskInfo.dfxOpInfo_ == nullptr) {
        return;
    }
    uint64_t groupName = taskInfo.dfxOpInfo_->groupNameHash_;
    u32 rankId = taskInfo.dfxOpInfo_->op_.myRank;
    u32 ranksize = taskInfo.dfxOpInfo_->rankSize_;
    auto logFn = [this, &taskInfo, groupName, rankId,
                  ranksize](const std::shared_ptr<std::vector<CcuProfilingInfo>>& detailInfo) {
        if (detailInfo == nullptr) {
            return;
        }
        for (const auto& info : *detailInfo) {
            uint64_t itemId = GetProfHashId(info.name.c_str(), info.name.length());
            if (info.type == static_cast<uint8_t>(CcuProfilinType::CCU_TASK_PROFILING)) {
                LogCcuTaskInfo(info, taskInfo, itemId, groupName, rankId, ranksize);
            } else if (info.type == static_cast<uint8_t>(CcuProfilinType::CCU_WAITCKE_PROFILING)) {
                LogCcuWaitSignalInfo(info, taskInfo, itemId, groupName, rankId, ranksize);
            } else if (info.type == static_cast<uint8_t>(CcuProfilinType::CCU_LOOPGROUP_PROFILING)) {
                LogCcuGroupInfo(info, taskInfo, itemId, groupName, rankId, ranksize);
            }
        }
    };
    logFn(taskInfo.taskParam_.ccuStaticInfo);
    logFn(taskInfo.taskParam_.ccuDetailInfo);
}

HcclResult DfxProfilingHandler::ReportCcuInfo(const TaskInfo& taskInfo) const
{
    ReportCcuInfoLog(taskInfo);
    if (!enableHcclL1_) {
        return HCCL_SUCCESS;
    }
    if (taskInfo.taskParam_.ccuDetailInfo == nullptr && taskInfo.taskParam_.ccuStaticInfo == nullptr) {
        HCCL_WARNING("[ProfilingHandler]ReportCcuInfo ccuDetailInfo and ccuStaticInfo are both nullptr.");
        return HCCL_SUCCESS;
    }
    if (taskInfo.dfxOpInfo_ == nullptr) {
        HCCL_WARNING("[ProfilingHandler]ReportCcuInfo dfxOpInfo_ is nullptr, skip ReportCcuInfo.");
        return HCCL_SUCCESS;
    }
    // 批量时间戳优化：同一批 CCU 元素属于同一 kernel launch，共享一个时间戳，N 次 dlsym 调用降为 1 次
    uint64_t batchTimestamp = DfxDlProfFunction::GetInstance().dlMsprofSysCycleTime();
    uint64_t groupName = taskInfo.dfxOpInfo_->groupNameHash_;
    u32 rankId = taskInfo.dfxOpInfo_->op_.myRank;
    u32 ranksize = taskInfo.dfxOpInfo_->rankSize_;

    auto reportFn = [this, &taskInfo, batchTimestamp, groupName, rankId, ranksize,
                     func = __func__](const std::shared_ptr<std::vector<CcuProfilingInfo>>& detailInfo) -> HcclResult {
        if (detailInfo == nullptr) {
            return HCCL_SUCCESS;
        }
        // itemId 由 GetCcuProfilingInfo 预填充到 CcuProfilingInfo.itemId，跨 launch 复用，不再每次调 GetProfHashId
        for (const auto& info : *detailInfo) {
            CcuReportCtx ctx{batchTimestamp, groupName, rankId, ranksize, info.itemId};
            if (info.type == static_cast<uint8_t>(CcuProfilinType::CCU_TASK_PROFILING)) {
                CHK_RET(GetCcuTaskInfo(taskInfo, info, ctx), func);
            } else if (info.type == static_cast<uint8_t>(CcuProfilinType::CCU_WAITCKE_PROFILING)) {
                CHK_RET(GetCcuWaitSignalInfo(taskInfo, info, ctx), func);
            } else if (info.type == static_cast<uint8_t>(CcuProfilinType::CCU_LOOPGROUP_PROFILING)) {
                CHK_RET(GetCcuGroupInfo(taskInfo, info, ctx), func);
            }
        }
        return HCCL_SUCCESS;
    };
    CHK_RET(reportFn(taskInfo.taskParam_.ccuStaticInfo));
    CHK_RET(reportFn(taskInfo.taskParam_.ccuDetailInfo));
    return HCCL_SUCCESS;
}

HcclResult DfxProfilingHandler::GetCcuTaskInfo(
    const TaskInfo& taskInfo, const CcuProfilingInfo& info, const CcuReportCtx& ctx) const
{
    MsprofAdditionalInfo reporterData{};
    reporterData.level = MSPROF_REPORT_HCCL_NODE_LEVEL;
    reporterData.type = MSPROF_REPORT_CCU_TASK_INFO;
    reporterData.threadId = taskInfo.taskParam_.tid;
    reporterData.dataLen = sizeof(MsprofCcuTaskInfo);
    reporterData.timeStamp = ctx.timeStamp;
    auto* ccuTaskInfo = reinterpret_cast<MsprofCcuTaskInfo*>(reporterData.data);
    ccuTaskInfo->version = 0;
    ccuTaskInfo->workFlowMode = static_cast<u32>(HcclWorkflowMode::HCCL_WORKFLOW_MODE_OP_BASE);
    ccuTaskInfo->itemId = ctx.itemId;
    ccuTaskInfo->groupName = ctx.groupName;
    ccuTaskInfo->rankId = ctx.rankId;
    ccuTaskInfo->ranksize = ctx.ranksize;
    ccuTaskInfo->streamId = taskInfo.streamId_;
    ccuTaskInfo->taskId = taskInfo.taskId_;
    ccuTaskInfo->dieId = info.dieId;
    ccuTaskInfo->missionId = info.missionId;
    ccuTaskInfo->instrId = info.instrId;
    CHK_RET(ReportAdditionInfo(reporterData));
    return HCCL_SUCCESS;
}

// 缓冲区写入失败时记日志并返回 HCCL_SUCCESS，不中断 launch 也不上抛错误。
// 失败时该条 profiling 数据静默丢失（ReportAdditionInfo 被跳过），不影响主流程。
HcclResult DfxProfilingHandler::GetCcuGroupInfo(
    const TaskInfo& taskInfo, const CcuProfilingInfo& info, const CcuReportCtx& ctx) const
{
    MsprofAdditionalInfo reporterData{};
    reporterData.level = MSPROF_REPORT_HCCL_NODE_LEVEL;
    reporterData.type = MSPROF_REPORT_CCU_GROUP_INFO;
    reporterData.threadId = taskInfo.taskParam_.tid;
    reporterData.dataLen = sizeof(MsprofCcuGroupInfo);
    reporterData.timeStamp = ctx.timeStamp;
    auto* ccuGroupInfo = reinterpret_cast<MsprofCcuGroupInfo*>(reporterData.data);
    ccuGroupInfo->version = 0;
    ccuGroupInfo->itemId = ctx.itemId;
    ccuGroupInfo->groupName = ctx.groupName;
    ccuGroupInfo->rankId = ctx.rankId;
    ccuGroupInfo->ranksize = ctx.ranksize;
    ccuGroupInfo->workFlowMode = static_cast<u32>(HcclWorkflowMode::HCCL_WORKFLOW_MODE_OP_BASE);
    ccuGroupInfo->streamId = taskInfo.streamId_;
    ccuGroupInfo->taskId = taskInfo.taskId_;
    ccuGroupInfo->dieId = info.dieId;
    ccuGroupInfo->instrId = info.instrId;
    ccuGroupInfo->missionId = info.missionId;
    ccuGroupInfo->reduceOpType = info.reduceOpType;
    ccuGroupInfo->inputDataType = info.inputDataType;
    ccuGroupInfo->outputDataType = info.outputDataType;
    ccuGroupInfo->dataSize = info.dataSize;
    s32 sret
        = memcpy_s(ccuGroupInfo->channelId, sizeof(ccuGroupInfo->channelId), info.channelId, sizeof(info.channelId));
    if (UNLIKELY(sret != EOK)) {
        HCCL_ERROR(
            "[%s] memcpy_s channelId failed, ret[%d], name[%s], type[%u]", __func__, sret, info.name.c_str(),
            static_cast<uint32_t>(info.type));
        return HCCL_SUCCESS;
    }
    sret = memset_s(
        ccuGroupInfo->remoteRankId, sizeof(ccuGroupInfo->remoteRankId), INVALID_VALUE_RANKID,
        sizeof(ccuGroupInfo->remoteRankId));
    if (UNLIKELY(sret != EOK)) {
        HCCL_ERROR("[%s] memset_s remoteRankId failed, ret[%d], name[%s]", __func__, sret, info.name.c_str());
        return HCCL_SUCCESS;
    }
    for (int i = 0; i < CCU_MAX_CHANNEL_NUM; ++i) {
        if (info.channelId[i] == INVALID_VALUE_CHANNELID) {
            break;
        }
        ccuGroupInfo->remoteRankId[i] = (taskInfo.getRemoteRankByHandle_ != nullptr) ?
                                            taskInfo.getRemoteRankByHandle_(info.channelHandle[i]) :
                                            INVALID_VALUE_RANKID;
    }
    CHK_RET(ReportAdditionInfo(reporterData));
    return HCCL_SUCCESS;
}

void DfxProfilingHandler::DumpCcuGroupInfo([[maybe_unused]] const MsprofCcuGroupInfo& ccuGroupInfo) const
{
    if (LIKELY(HcclCheckLogLevel(HCCL_LOG_INFO) == 0)) {
        return;
    }
    // HCCL_INFOs migrated to ReportCcuInfoLog
}

// 缓冲区写入失败时记日志并返回 HCCL_SUCCESS，不中断 launch 也不上抛错误。
// 失败时该条 profiling 数据静默丢失（ReportAdditionInfo 被跳过），不影响主流程。
HcclResult DfxProfilingHandler::GetCcuWaitSignalInfo(
    const TaskInfo& taskInfo, const CcuProfilingInfo& info, const CcuReportCtx& ctx) const
{
    MsprofAdditionalInfo reporterData{};
    reporterData.level = MSPROF_REPORT_HCCL_NODE_LEVEL;
    reporterData.type = MSPROF_REPORT_CCU_WAIT_SIGNAL_INFO;
    reporterData.threadId = taskInfo.taskParam_.tid;
    reporterData.dataLen = sizeof(MsprofCcuWaitSignalInfo);
    reporterData.timeStamp = ctx.timeStamp;
    auto* waitSignalInfo = reinterpret_cast<MsprofCcuWaitSignalInfo*>(reporterData.data);
    waitSignalInfo->version = 0;
    waitSignalInfo->itemId = ctx.itemId;
    waitSignalInfo->groupName = ctx.groupName;
    waitSignalInfo->rankId = ctx.rankId;
    waitSignalInfo->ranksize = ctx.ranksize;
    waitSignalInfo->workFlowMode = static_cast<u32>(HcclWorkflowMode::HCCL_WORKFLOW_MODE_OP_BASE);
    waitSignalInfo->streamId = taskInfo.streamId_;
    waitSignalInfo->taskId = taskInfo.taskId_;
    waitSignalInfo->dieId = info.dieId;
    waitSignalInfo->instrId = info.instrId;
    waitSignalInfo->missionId = info.missionId;
    waitSignalInfo->ckeId = info.ckeId;
    waitSignalInfo->mask = info.mask;
    s32 sret = memcpy_s(
        waitSignalInfo->channelId, sizeof(waitSignalInfo->channelId), info.channelId, sizeof(info.channelId));
    if (UNLIKELY(sret != EOK)) {
        HCCL_ERROR(
            "[%s] memcpy_s channelId failed, ret[%d], name[%s], type[%u]", __func__, sret, info.name.c_str(),
            static_cast<uint32_t>(info.type));
        return HCCL_SUCCESS;
    }
    sret = memset_s(
        waitSignalInfo->remoteRankId, sizeof(waitSignalInfo->remoteRankId), INVALID_VALUE_RANKID,
        sizeof(waitSignalInfo->remoteRankId));
    if (UNLIKELY(sret != EOK)) {
        HCCL_ERROR("[%s] memset_s remoteRankId failed, ret[%d], name[%s]", __func__, sret, info.name.c_str());
        return HCCL_SUCCESS;
    }
    for (int i = 0; i < CCU_MAX_CHANNEL_NUM; ++i) {
        if (info.channelId[i] == INVALID_VALUE_CHANNELID) {
            break;
        }
        waitSignalInfo->remoteRankId[i] = (taskInfo.getRemoteRankByHandle_ != nullptr) ?
                                              taskInfo.getRemoteRankByHandle_(info.channelHandle[i]) :
                                              INVALID_VALUE_RANKID;
    }
    CHK_RET(ReportAdditionInfo(reporterData));
    return HCCL_SUCCESS;
}

HcclResult DfxProfilingHandler::ReportAclApi(
    uint32_t cmdType, uint64_t beginTime, uint64_t endTime, uint64_t cmdItemId, uint32_t threadId, bool cachedReq)
{
    MsprofApi reporterData{};
    reporterData.level = MSPROF_REPORT_ACL_LEVEL;
    reporterData.type = static_cast<int32_t>(cmdType) + MSPROF_REPORT_ACL_HOST_HCCL_BASE_TYPE;
    reporterData.threadId = threadId;
    reporterData.beginTime = beginTime;
    reporterData.endTime = endTime;
    reporterData.itemId = cmdItemId;

    if (cachedReq) {
        std::lock_guard<std::mutex> lock(cachedAclApiInfoMutex_);
        HCCL_INFO(
            "ReportAclApi MSPROF_REPORT_ACL_LEVEL type[%u] beginTime[%llu]", reporterData.type, reporterData.beginTime);
        cachedAclApiInfo_.push(reporterData);
    }

    HCCL_INFO(
        "[ProfilingHandler][ReportAclApi], reporterData data is: level[%u], type[%u], threadId[%u], "
        "beginTime[%llu], endTime[%llu], itemId[%llu]",
        reporterData.level, reporterData.type, reporterData.threadId, reporterData.beginTime, reporterData.endTime,
        reporterData.itemId);
    if (!enableHostApi_) {
        return HCCL_SUCCESS;
    }

    s32 ret = DfxDlProfFunction::GetInstance().dlMsprofReportApi(1, &reporterData);
    HCCL_INFO("Call dlMsprofReportApi, return value[%d]", ret);
    if (ret != 0) {
        WarnMsprofErrorOnce("dlMsprofReportApi", ret);
        return HCCL_SUCCESS;
    }
    return HCCL_SUCCESS;
}

HcclResult DfxProfilingHandler::ReportNodeApi(
    uint64_t beginTime, uint64_t endTime, uint64_t cmdItemId, uint32_t threadId, bool cachedReq)
{
    MsprofApi reporterData{};
    reporterData.level = MSPROF_REPORT_NODE_LEVEL;
    reporterData.type = MSPROF_REPORT_NODE_LAUNCH_TYPE;
    reporterData.threadId = threadId;
    reporterData.beginTime = beginTime;
    reporterData.endTime = endTime;
    reporterData.itemId = cmdItemId;

    if (cachedReq) {
        std::lock_guard<std::mutex> lock(cachedTaskApiInfoMutex_);
        cachedTaskApiInfo_.push(reporterData);
    }
    if (!enableHostApi_) {
        return HCCL_SUCCESS;
    }

    s32 ret = DfxDlProfFunction::GetInstance().dlMsprofReportApi(1, &reporterData);
    HCCL_INFO(
        "[ProfilingHandler][ReportNodeApi], reporterData data is: level[%u], type[%u], threadId[%u], "
        "beginTime[%llu], endTime[%llu], itemId[%llu], return value[%d]",
        reporterData.level, reporterData.type, reporterData.threadId, reporterData.beginTime, reporterData.endTime,
        reporterData.itemId, ret);
    if (ret != 0) {
        WarnMsprofErrorOnce("dlMsprofReportApi", ret);
        return HCCL_SUCCESS;
    }
    return HCCL_SUCCESS;
}

HcclResult
DfxProfilingHandler::ReportNodeBasicInfo(uint64_t timeStamp, uint64_t cmdItemId, uint32_t threadId, bool cachedReq)
{
    MsprofCompactInfo reporterData{};
    reporterData.level = MSPROF_REPORT_NODE_LEVEL;
    reporterData.type = MSPROF_REPORT_NODE_BASIC_INFO_TYPE;
    reporterData.threadId = threadId;
    reporterData.dataLen = sizeof(MsprofNodeBasicInfo);
    reporterData.timeStamp = timeStamp;
    reporterData.data.nodeBasicInfo.opName = cmdItemId;
    reporterData.data.nodeBasicInfo.taskType = MSPROF_GE_TASK_TYPE_HCCL;
    reporterData.data.nodeBasicInfo.opType = cmdItemId;
    reporterData.data.nodeBasicInfo.opFlag = 0;
    HCCL_INFO(
        "[ProfilingHandler][ReportNodeBasicInfo], reporterData data is: level[%u], type[%u], threadId[%u], "
        "dataLen[%u], taskType[%u], opFlag[%u]",
        reporterData.level, reporterData.type, reporterData.threadId, reporterData.dataLen,
        reporterData.data.nodeBasicInfo.taskType, reporterData.data.nodeBasicInfo.opFlag);
    if (cachedReq) {
        std::lock_guard<std::mutex> lock(cacheNodeBasicInfoMutex_);
        cacheNodeBasicInfo_.push(reporterData);
    }
    if (!enableHcclL1_) {
        return HCCL_SUCCESS;
    }
    s32 ret = DfxDlProfFunction::GetInstance().dlMsprofReportCompactInfo(1, &reporterData, sizeof(MsprofCompactInfo));
    HCCL_INFO("Call MsprofReportCompactInfo, return value[%d]", ret);
    if (ret != 0) {
        WarnMsprofErrorOnce("dlMsprofReportCompactInfo", ret);
        return HCCL_SUCCESS;
    }
    return HCCL_SUCCESS;
}

HcclResult
DfxProfilingHandler::ReportHcclOpInfo(uint64_t timeStamp, const DfxOpInfo& opInfo, uint32_t threadId, bool cachedReq)
{
    MsprofCompactInfo reporterData{};
    reporterData.level = MSPROF_REPORT_NODE_LEVEL;
    reporterData.type = MSPROF_REPORT_NODE_HCCL_OP_INFO_TYPE;
    reporterData.threadId = threadId;
    reporterData.dataLen = sizeof(MsprofHCCLOPInfo);
    reporterData.timeStamp = timeStamp;
    reporterData.data.hcclopInfo.relay = 0;
    reporterData.data.hcclopInfo.retry = 0;
    reporterData.data.hcclopInfo.dataType = opInfo.op_.dataType;
    uint64_t algTypeHash = cachedAlgTypeHashId_.load();
    std::string_view algName = ExtractAlgNameFromTag(opInfo.algTag_);
    if (!algName.empty()) {
        uint64_t hashVal = GetProfHashId(algName.data(), static_cast<uint32_t>(algName.size()));
        if (hashVal != 0 && hashVal != INVALID_U64) {
            algTypeHash = hashVal;
        }
    }
    reporterData.data.hcclopInfo.algType = algTypeHash;
    reporterData.data.hcclopInfo.groupName = opInfo.groupNameHash_;
    reporterData.data.hcclopInfo.count = opInfo.op_.dataCount;
    if (cachedReq) {
        std::lock_guard<std::mutex> lock(cacheHcclOpInfoMutex_);
        cacheHcclOpInfo_.push(reporterData);
    }
    if (!enableHostApi_) {
        return HCCL_SUCCESS;
    }
    HCCL_INFO(
        "[ProfilingHandler][ReportHcclOpInfo], data is: level[%u], type[%u], threadId[%u], dataLen[%u], "
        "timeStamp[%llu], relay [%u], retry[%u], dataType[%s], algType[%llu], groupName[%llu], count[%llu]",
        reporterData.level, reporterData.type, reporterData.threadId, reporterData.dataLen, reporterData.timeStamp,
        reporterData.data.hcclopInfo.relay, reporterData.data.hcclopInfo.retry,
        DataTypeToSerialString(reporterData.data.hcclopInfo.dataType).c_str(), reporterData.data.hcclopInfo.algType,
        reporterData.data.hcclopInfo.groupName, reporterData.data.hcclopInfo.count);
    s32 ret = DfxDlProfFunction::GetInstance().dlMsprofReportCompactInfo(1, &reporterData, sizeof(MsprofCompactInfo));
    if (ret != 0) {
        WarnMsprofErrorOnce("dlMsprofReportCompactInfo", ret);
        return HCCL_SUCCESS;
    }
    return HCCL_SUCCESS;
}

HcclResult DfxProfilingHandler::ReportAdditionInfo(MsprofAdditionalInfo& reporterData) const
{
    s32 ret
        = DfxDlProfFunction::GetInstance().dlMsprofReportAdditionalInfo(0, &reporterData, sizeof(MsprofAdditionalInfo));
    HCCL_INFO(
        "[ProfilingHandler][ReportAdditionInfo], level[%u], type[%u], threadId[%u], dataLen[%u], "
        "timeStamp[%llu], return value[%d]",
        reporterData.level, reporterData.type, reporterData.threadId, reporterData.dataLen, reporterData.timeStamp,
        ret);
    if (ret != 0) {
        WarnMsprofErrorOnce("dlMsprofReportAdditionalInfo", ret);
        return HCCL_SUCCESS;
    }
    return HCCL_SUCCESS;
}

HcclResult DfxProfilingHandler::CommandHandle(uint32_t rtType, void* data, uint32_t len) const
{
    if (data == nullptr || len < sizeof(rtProfCommandHandle_t) || rtType != rtProfCtrlType_t::RT_PROF_CTRL_SWITCH) {
        WarnMsprofErrorOnce("CommandHandle", static_cast<int32_t>(HCCL_E_PARA));
        return HCCL_E_PARA;
    }
    rtProfCommandHandle_t* profConfigParam = static_cast<rtProfCommandHandle_t*>(data);
    auto type = profConfigParam->type;
    auto profconfig = profConfigParam->profSwitch;
    HCCL_RUN_INFO(
        "[Profiling][CommandHandle] CommandHandle's rtType is %u. CommandHandle_switch type[%u], "
        "profconfig[%llu], deviceLogicId[%u]",
        rtType, type, profconfig, profConfigParam->devIdList[0]);
    switch (type) {
        case PROF_COMMANDHANDLE_TYPE_START:
            CHK_RET(instance_.StartSubscribe(profconfig));
            break;
        case PROF_COMMANDHANDLE_TYPE_STOP:
            instance_.StopSubscribe();
            break;
        default:
            HCCL_RUN_INFO("[Profiling][CommandHandle] Unexpected behavior.");
    }
    return HCCL_SUCCESS;
}

HcclResult DfxProfilingHandler::StartSubscribe(uint64_t profconfig)
{
    HCCL_RUN_INFO("[Profiling][CommandHandle] profSwitch is[%llu]", profconfig);
    SetCachedCclTag();
    cachedAlgTypeHashId_.store(GetProfHashId("AlgType::NA", strlen("AlgType::NA")));
    NotifyProfSwitchChanged();

    CHK_RET(StartHostApiSubscribe());
    CHK_RET(StartTaskApiSubscribe());
    CHK_RET(StartHostHcclOpSubscribe());

    if ((profconfig & PROF_TASK_TIME_L1_MASK) != 0) {
        CHK_RET(StartAdditionInfoSubscribe());
        CHK_RET(StartCcuSubscribe());
    }
    HCCL_RUN_INFO("[Profiling][CommandHandle] profSwitch is[%llu]", profconfig);
    return HCCL_SUCCESS;
}

HcclResult DfxProfilingHandler::StartHostApiSubscribe()
{
    enableHostApi_ = true;
    CHK_RET(CallProfRegHostApi());
    CHK_RET(ReportMc2AdditionInfo());
    CHK_RET(ReportStoragedAclApi());
    HCCL_RUN_INFO("SetHostApiSubscribe:[%d]", enableHostApi_.load());
    return HCCL_SUCCESS;
}

HcclResult DfxProfilingHandler::CallProfRegHostApi() const
{
    if (!enableHostApi_) {
        return HCCL_SUCCESS;
    }
    auto& profFunction = DfxDlProfFunction::GetInstance();
    for (auto i = 0; i < OpType::__COUNT__; ++i) {
        OpType type(static_cast<OpType::Value>(i));
        s32 ret = profFunction.dlMsprofRegTypeInfo(
            MSPROF_REPORT_ACL_LEVEL, static_cast<uint32_t>(type) + MSPROF_REPORT_ACL_HOST_HCCL_BASE_TYPE,
            type.Describe().c_str());
        if (ret != 0) {
            WarnMsprofErrorOnce("dlMsprofRegTypeInfo", ret);
            return HCCL_SUCCESS;
        }
    }
    for (auto i = 0; i < OpType::__COUNT__; ++i) {
        OpType type(static_cast<OpType::Value>(i));
        s32 ret = profFunction.dlMsprofRegTypeInfo(
            MSPROF_REPORT_NODE_LEVEL, static_cast<uint32_t>(type) + MSPROF_REPORT_NODE_HCCL_BASE_TYPE,
            type.Describe().c_str());
        if (ret != 0) {
            WarnMsprofErrorOnce("dlMsprofRegTypeInfo", ret);
            return HCCL_SUCCESS;
        }
    }
    const std::string hcclType("hccl_op_info");
    s32 ret = profFunction.dlMsprofRegTypeInfo(
        MSPROF_REPORT_NODE_LEVEL, MSPROF_REPORT_NODE_HCCL_OP_INFO_TYPE, hcclType.c_str());
    if (ret != 0) {
        WarnMsprofErrorOnce("dlMsprofRegTypeInfo", ret);
        return HCCL_SUCCESS;
    }

    ret = DfxDlProfFunction::GetInstance().dlMsprofRegTypeInfo(
        MSPROF_REPORT_NODE_LEVEL, MSPROF_REPORT_NODE_MC2_COMMINFO_TYPE, "mc2_comm_info");
    if (ret != 0) {
        WarnMsprofErrorOnce("dlMsprofRegTypeInfo", ret);
        return HCCL_SUCCESS;
    }
    return HCCL_SUCCESS;
}

HcclResult DfxProfilingHandler::ReportStoragedCompactInfo()
{
    std::lock_guard<std::mutex> lock(cacheHcclOpInfoMutex_);
    HCCL_INFO("[ReportStoragedCompactInfo] The size of the storageCompactInfo_ is [%zu]", cacheHcclOpInfo_.size());
    std::queue<MsprofCompactInfo> tempCompactInfo = cacheHcclOpInfo_;
    while (!tempCompactInfo.empty()) {
        MsprofCompactInfo reportData = tempCompactInfo.front();
        tempCompactInfo.pop();
        s32 ret = DfxDlProfFunction::GetInstance().dlMsprofReportCompactInfo(0, &reportData, sizeof(MsprofCompactInfo));
        if (ret != 0) {
            WarnMsprofErrorOnce("dlMsprofReportCompactInfo", ret);
            return HCCL_SUCCESS;
        }
    }
    return HCCL_SUCCESS;
}

HcclResult DfxProfilingHandler::ReportStoragedNodeBasicInfo()
{
    std::lock_guard<std::mutex> lock(cacheNodeBasicInfoMutex_);
    HCCL_INFO("[ReportStoragedNodeBasicInfo] The size of the cacheNodeBasicInfo_ is [%zu]", cacheNodeBasicInfo_.size());
    std::queue<MsprofCompactInfo> tempNodeBasicInfo = cacheNodeBasicInfo_;
    while (!tempNodeBasicInfo.empty()) {
        MsprofCompactInfo reportData = tempNodeBasicInfo.front();
        tempNodeBasicInfo.pop();
        s32 ret = DfxDlProfFunction::GetInstance().dlMsprofReportCompactInfo(0, &reportData, sizeof(MsprofCompactInfo));
        if (ret != 0) {
            WarnMsprofErrorOnce("dlMsprofReportCompactInfo", ret);
            return HCCL_SUCCESS;
        }
    }
    return HCCL_SUCCESS;
}

HcclResult DfxProfilingHandler::ReportMc2AdditionInfo()
{
    std::lock_guard<std::mutex> lock(cacheHcclAdditionInfoMutex_);
    HCCL_INFO("[ReportMc2AdditionInfo] The size of the storageCompactInfo_ is [%zu]", cacheHcclAdditionInfo_.size());
    std::queue<MsprofAdditionalInfo> tempCompactInfo = cacheHcclAdditionInfo_;
    while (!tempCompactInfo.empty()) {
        MsprofAdditionalInfo reportData = tempCompactInfo.front();
        tempCompactInfo.pop();
        s32 ret = DfxDlProfFunction::GetInstance().dlMsprofReportAdditionalInfo(
            1, &reportData, sizeof(MsprofAdditionalInfo));
        if (ret != 0) {
            WarnMsprofErrorOnce("dlMsprofReportAdditionalInfo", ret);
            return HCCL_SUCCESS;
        }
    }
    return HCCL_SUCCESS;
}

HcclResult DfxProfilingHandler::StartTaskApiSubscribe()
{
    enableHcclNode_ = true;
    CHK_RET(CallProfRegTaskTypeApi());
    CHK_RET(ReportStoragedTaskApi());
    HCCL_INFO("SetTaskApiSubscribe:[%d]", enableHcclNode_.load());
    return HCCL_SUCCESS;
}

HcclResult DfxProfilingHandler::CallProfRegTaskTypeApi() const
{
    if (!enableHcclNode_) {
        HCCL_INFO("[ProfilingHandler] enableHostApi_ is false.");
        return HCCL_SUCCESS;
    }
    const std::string hcclType("hccl_info");
    s32 sret = DfxDlProfFunction::GetInstance().dlMsprofRegTypeInfo(
        MSPROF_REPORT_HCCL_NODE_LEVEL, static_cast<uint32_t>(ProfTaskType::TASK_HCCL_INFO), hcclType.c_str());
    if (sret != 0) {
        WarnMsprofErrorOnce("dlMsprofRegTypeInfo", sret);
        return HCCL_SUCCESS;
    }

    const std::string dpuhcclType("dpu_hccl_info");
    sret = DfxDlProfFunction::GetInstance().dlMsprofRegTypeInfo(
        MSPROF_REPORT_HCCL_NODE_LEVEL, static_cast<uint32_t>(ProfTaskType::TASK_DPU_HCCL_INFO), dpuhcclType.c_str());
    if (sret != 0) {
        WarnMsprofErrorOnce("dlMsprofRegTypeInfo", sret);
        return HCCL_SUCCESS;
    }
    const std::vector<std::pair<uint32_t, std::string>> taskTypes
        = {{MSPROF_REPORT_NODE_CONTEXT_ID_INFO_TYPE, "context_id_info"}};
    const std::vector<std::pair<uint32_t, std::string>> taskOtherTypes
        = {{MSPROF_REPORT_NODE_BASIC_INFO_TYPE, "node_basic_info"}};

    for (auto& it : taskTypes) {
        s32 ret = DfxDlProfFunction::GetInstance().dlMsprofRegTypeInfo(
            MSPROF_REPORT_HCCL_NODE_LEVEL, it.first, it.second.c_str());
        if (ret != 0) {
            WarnMsprofErrorOnce("dlMsprofRegTypeInfo", ret);
            return HCCL_SUCCESS;
        }
    }
    for (auto& it : taskOtherTypes) {
        s32 ret = DfxDlProfFunction::GetInstance().dlMsprofRegTypeInfo(
            MSPROF_REPORT_NODE_LEVEL, it.first, it.second.c_str());
        if (ret != 0) {
            WarnMsprofErrorOnce("dlMsprofRegTypeInfo", ret);
            return HCCL_SUCCESS;
        }
    }
    return HCCL_SUCCESS;
}

HcclResult DfxProfilingHandler::ReportStoragedTaskApi()
{
    std::lock_guard<std::mutex> lock(cachedTaskApiInfoMutex_);
    HCCL_INFO("[ReportStoragedTaskApi] taskApiQueueSize is [%zu]", cachedTaskApiInfo_.size());
    if (!cachedTaskApiInfo_.empty()) {
        std::queue<MsprofApi> tempTaskApi = cachedTaskApiInfo_;
        while (!tempTaskApi.empty()) {
            MsprofApi reportData = tempTaskApi.front();
            tempTaskApi.pop();
            s32 ret = DfxDlProfFunction::GetInstance().dlMsprofReportApi(0, &reportData);
            if (ret != 0) {
                WarnMsprofErrorOnce("dlMsprofReportApi", ret);
                return HCCL_SUCCESS;
            }
        }
    }
    return HCCL_SUCCESS;
}

HcclResult DfxProfilingHandler::ReportStoragedAclApi()
{
    std::lock_guard<std::mutex> lock(cachedAclApiInfoMutex_);
    HCCL_INFO("[ReportStoragedAclApi] aclApiQueueSize is [%zu]", cachedAclApiInfo_.size());
    if (!cachedAclApiInfo_.empty()) {
        std::queue<MsprofApi> tempAclApi = cachedAclApiInfo_;
        while (!tempAclApi.empty()) {
            MsprofApi reportData = tempAclApi.front();
            tempAclApi.pop();
            s32 ret = DfxDlProfFunction::GetInstance().dlMsprofReportApi(0, &reportData);
            if (ret != 0) {
                WarnMsprofErrorOnce("dlMsprofReportApi", ret);
                return HCCL_SUCCESS;
            }
        }
    }
    return HCCL_SUCCESS;
}

HcclResult DfxProfilingHandler::StartHostHcclOpSubscribe()
{
    enableHcclNode_ = true;
    enableHcclL0_ = true;
    CHK_RET(CallProfRegHcclOpApi());
    CHK_RET(ReportStoragedCompactInfo());
    HCCL_RUN_INFO(
        "StartHostHcclOpSubscribe:enableHcclNode_[%d],enableHcclL0_[%d]", enableHcclNode_.load(), enableHcclL0_.load());
    return HCCL_SUCCESS;
}

HcclResult DfxProfilingHandler::CallProfRegHcclOpApi() const
{
    if (enableHcclL0_ == false) {
        HCCL_INFO("[ProfilingHandler] enableHcclNode_ is false.");
        return HCCL_SUCCESS;
    }
    for (auto i = 0; i < OpType::__COUNT__; ++i) {
        OpType type(static_cast<OpType::Value>(i));
        s32 ret = DfxDlProfFunction::GetInstance().dlMsprofRegTypeInfo(
            MSPROF_REPORT_HCCL_NODE_LEVEL, static_cast<uint32_t>(type) + MSPROF_REPORT_ACL_HOST_HCCL_BASE_TYPE,
            type.Describe().c_str());
        if (ret != 0) {
            WarnMsprofErrorOnce("dlMsprofRegTypeInfo", ret);
            return HCCL_SUCCESS;
        }
    }
    return HCCL_SUCCESS;
}

HcclResult DfxProfilingHandler::StartAdditionInfoSubscribe()
{
    enableHcclL1_ = true;
    CHK_RET(ReportStoragedNodeBasicInfo());
    CHK_RET(ReportStoragedAdditionInfo());
    HCCL_RUN_INFO("StartAdditionInfoSubscribe:enableHcclL1_[%d]", enableHcclL1_.load());
    return HCCL_SUCCESS;
}

void DfxProfilingHandler::ReportStoragedAdditionInfoLog() const
{
    if (LIKELY(HcclCheckLogLevel(HCCL_LOG_INFO) == 0)) {
        return;
    }
    if (cacheTaskInfos_.empty()) {
        return;
    }
    for (const auto& taskInfo : cacheTaskInfos_) {
        HCCL_INFO("ReportStoragedAdditionInfoLog, taskType[%u]", GetTaskTypeValue(taskInfo.taskParam_.taskType));
    }
}

HcclResult DfxProfilingHandler::ReportStoragedAdditionInfo()
{
    std::lock_guard<std::mutex> lock(cacheTaskInfosMutex_);
    ReportStoragedAdditionInfoLog();
    if (cacheTaskInfos_.empty()) {
        HCCL_INFO("[ProfilingHandler]ReportStoragedAdditionInfo cacheTaskInfos_ is empty.");
        return HCCL_SUCCESS;
    }
    for (auto& taskInfo : cacheTaskInfos_) {
        MsprofAdditionalInfo reporterData{};
        CHK_RET(FillTaskAdditionInfo(taskInfo, reporterData));
    }
    return HCCL_SUCCESS;
}

HcclResult DfxProfilingHandler::StartCcuSubscribe()
{
    enableHcclNode_ = true;
    enableHcclL1_ = true;
    HCCL_INFO("ProfilingHandler StartCcuSubscribe");
    const std::vector<std::pair<uint32_t, std::string>> ccuInfoTypes
        = {{MSPROF_REPORT_CCU_TASK_INFO, "ccu_task_info"},
           {MSPROF_REPORT_CCU_WAIT_SIGNAL_INFO, "ccu_wait_signal_info"},
           {MSPROF_REPORT_CCU_GROUP_INFO, "ccu_group_info"}};
    for (auto& it : ccuInfoTypes) {
        s32 ret = DfxDlProfFunction::GetInstance().dlMsprofRegTypeInfo(
            MSPROF_REPORT_HCCL_NODE_LEVEL, it.first, it.second.c_str());
        if (ret != 0) {
            WarnMsprofErrorOnce("dlMsprofRegTypeInfo", ret);
            return HCCL_SUCCESS;
        }
    }
    std::lock_guard<std::mutex> lock(cacheTaskInfosMutex_);
    if (cacheTaskInfos_.empty()) {
        HCCL_INFO("[ProfilingHandler]StartL2Subscribe cacheTaskInfos_ is empty.");
        return HCCL_SUCCESS;
    }
    for (auto& taskInfo : cacheTaskInfos_) {
        CHK_RET(ReportCcuInfo(taskInfo));
    }
    return HCCL_SUCCESS;
}

void DfxProfilingHandler::StopSubscribe()
{
    enableHostApi_ = false;
    enableHcclNode_ = false;
    enableHcclL0_ = false;
    enableHcclL1_ = false;
    HCCL_RUN_INFO("[ProfilingHandler]StopSubscribe.");
}

bool DfxProfilingHandler::GetHostApiState() const { return enableHostApi_; }
bool DfxProfilingHandler::GetHcclNodeState() const { return enableHcclNode_; }
bool DfxProfilingHandler::GetHcclL0State() const { return enableHcclL0_; }

bool DfxProfilingHandler::GetHcclL1State() const { return enableHcclL1_; }

uint64_t DfxProfilingHandler::GetProfHashId(const char* name, uint32_t len) const
{
    if (name == nullptr || len == 0) {
        HCCL_WARNING("HashData is empty. name:%s, len:%u", name == nullptr ? "(null)" : name, len);
        return INVALID_U64;
    }
    return DfxDlProfFunction::GetInstance().dlMsprofStr2Id(name, len);
}

void DfxProfilingHandler::ReportHcclMC2CommInfoLog(
    [[maybe_unused]] const Stream& kfcStream, const Stream& stream, const std::vector<Stream*>& aicpuStreams,
    [[maybe_unused]] const std::string& id, [[maybe_unused]] RankId myRank, [[maybe_unused]] u32 rankSize,
    [[maybe_unused]] RankId rankInParentComm) const
{
    if (LIKELY(HcclCheckLogLevel(HCCL_LOG_INFO) == 0)) {
        return;
    }
    if (aicpuStreams.empty()) {
        HCCL_INFO("only exist main stream, streamId(sqId):%u", stream.GetSqId());
        return;
    }
    uint32_t reportId = 0;
    for (uint32_t streamIndex = 0; streamIndex < aicpuStreams.size(); streamIndex++) {
        HCCL_INFO(
            "streamIndex:%u, reportId:%u, streamId(sqId):%u", streamIndex, reportId,
            aicpuStreams[streamIndex]->GetSqId());
        reportId++;
    }
}

HcclResult DfxProfilingHandler::ReportHcclMC2CommInfo(
    const Stream& kfcStream, const Stream& stream, const std::vector<Stream*>& aicpuStreams, const std::string& id,
    RankId myRank, u32 rankSize, RankId rankInParentComm)
{
    ReportHcclMC2CommInfoLog(kfcStream, stream, aicpuStreams, id, myRank, rankSize, rankInParentComm);
    ProfilingDeviceCommResInfo hcclMc2Info;
    hcclMc2Info.groupName = GetProfHashId(id.c_str(), id.length());
    hcclMc2Info.rankSize = rankSize;
    hcclMc2Info.rankId = myRank;
    hcclMc2Info.usrRankId = rankInParentComm;
    hcclMc2Info.aicpuKfcStreamId = static_cast<uint32_t>(kfcStream.GetSqId());
    hcclMc2Info.reserve = 0;
    const uint32_t ONCE_REPORT_STREAM_NUM_MAX = 8;
    for (uint32_t streamIndex = 0, reportId = 0; streamIndex < aicpuStreams.size(); streamIndex++) {
        hcclMc2Info.commStreamIds[reportId++] = aicpuStreams[streamIndex]->GetSqId();
        if (reportId == ONCE_REPORT_STREAM_NUM_MAX) {
            hcclMc2Info.commStreamSize = reportId;
            CHK_RET(ReportMc2AdditionInfo(
                DfxDlProfFunction::GetInstance().dlMsprofSysCycleTime(), &hcclMc2Info, sizeof(hcclMc2Info)));
            reportId = 0;
        }
        if (streamIndex == (aicpuStreams.size() - 1)) {
            hcclMc2Info.commStreamIds[reportId++] = stream.GetSqId();
            hcclMc2Info.commStreamSize = reportId;
            CHK_RET(ReportMc2AdditionInfo(
                DfxDlProfFunction::GetInstance().dlMsprofSysCycleTime(), &hcclMc2Info, sizeof(hcclMc2Info)));
            reportId = 0;
        }
    }
    if (aicpuStreams.empty()) {
        hcclMc2Info.commStreamIds[0] = stream.GetSqId();
        hcclMc2Info.commStreamSize = 1;
        CHK_RET(ReportMc2AdditionInfo(
            DfxDlProfFunction::GetInstance().dlMsprofSysCycleTime(), &hcclMc2Info, sizeof(hcclMc2Info)));
    }
    return HCCL_SUCCESS;
}

void DfxProfilingHandler::ReportHcclMC2CommInfoLog(
    [[maybe_unused]] const u32 kfcStreamId, const std::vector<u32>& aicpuStreamsId, const std::string& id,
    [[maybe_unused]] RankId myRank, [[maybe_unused]] u32 rankSize, [[maybe_unused]] RankId rankInParentComm) const
{
    if (LIKELY(HcclCheckLogLevel(HCCL_LOG_INFO) == 0)) {
        return;
    }
    uint64_t groupName = GetProfHashId(id.c_str(), id.length());
    uint32_t reportId = 0;
    for (uint32_t streamIndex = 0; streamIndex < aicpuStreamsId.size(); streamIndex++) {
        HCCL_INFO(
            "streamIndex:[%u], reportId:[%u], streamId:[%u] id [%s] hcclMC2Info.groupName:[%llu]", streamIndex,
            reportId, aicpuStreamsId[streamIndex], id.c_str(), groupName);
        reportId++;
    }
}

HcclResult DfxProfilingHandler::ReportHcclMC2CommInfo(
    const u32 kfcStreamId, const std::vector<u32>& aicpuStreamsId, const std::string& id, RankId myRank, u32 rankSize,
    RankId rankInParentComm)
{
    ReportHcclMC2CommInfoLog(kfcStreamId, aicpuStreamsId, id, myRank, rankSize, rankInParentComm);
    ProfilingDeviceCommResInfo hcclMc2Info;
    hcclMc2Info.groupName = GetProfHashId(id.c_str(), id.length());
    hcclMc2Info.rankSize = rankSize;
    hcclMc2Info.rankId = myRank;
    hcclMc2Info.usrRankId = rankInParentComm;
    hcclMc2Info.aicpuKfcStreamId = static_cast<uint32_t>(kfcStreamId);
    hcclMc2Info.reserve = 0;

    const uint32_t ONCE_REPORT_STREAM_NUM_MAX = 8;
    uint32_t reportId = 0;
    for (uint32_t streamIndex = 0; streamIndex < aicpuStreamsId.size(); streamIndex++) {
        hcclMc2Info.commStreamIds[reportId++] = aicpuStreamsId[streamIndex];
        if (reportId == ONCE_REPORT_STREAM_NUM_MAX) {
            hcclMc2Info.commStreamSize = reportId;
            CHK_RET(ReportMc2AdditionInfo(
                DfxDlProfFunction::GetInstance().dlMsprofSysCycleTime(), &hcclMc2Info, sizeof(hcclMc2Info)));
            reportId = 0;
        }
    }
    if (reportId > 0) {
        hcclMc2Info.commStreamSize = reportId;
        CHK_RET(ReportMc2AdditionInfo(
            DfxDlProfFunction::GetInstance().dlMsprofSysCycleTime(), &hcclMc2Info, sizeof(hcclMc2Info)));
        reportId = 0;
    }
    return HCCL_SUCCESS;
}
HcclResult DfxProfilingHandler::ReportMc2AdditionInfo(uint64_t timeStamp, const void* data, int len)
{
    MsprofAdditionalInfo reporterData{};
    reporterData.level = MSPROF_REPORT_NODE_LEVEL;
    reporterData.type = MSPROF_REPORT_NODE_MC2_COMMINFO_TYPE;
    reporterData.threadId = GetCachedTid();
    reporterData.dataLen = len;
    reporterData.timeStamp = timeStamp;
    s32 sret = memcpy_s(reporterData.data, sizeof(reporterData.data), data, len);
    if (sret != EOK) {
        HCCL_ERROR("[%s] Call memcpy_s failed, errorno[%d]", __func__, sret);
        return HCCL_E_INTERNAL;
    }
    HCCL_INFO(
        "[ProfilingHandler][ReportMc2CommInfo], level [%u], type[%u], threadId[%u], dataLen[%u], timeStamp[%llu]",
        reporterData.level, reporterData.type, reporterData.threadId, reporterData.dataLen, reporterData.timeStamp);
    {
        std::lock_guard<std::mutex> lock(cacheHcclAdditionInfoMutex_);
        cacheHcclAdditionInfo_.push(reporterData);
    }
    if (!enableHostApi_) {
        return HCCL_SUCCESS;
    }
    s32 ret
        = DfxDlProfFunction::GetInstance().dlMsprofReportAdditionalInfo(1, &reporterData, sizeof(MsprofAdditionalInfo));
    HCCL_INFO("Call MsprofReportAdditionalInfo, return value[%d]", ret);
    if (ret != 0) {
        WarnMsprofErrorOnce("dlMsprofReportAdditionalInfo", ret);
        return HCCL_SUCCESS;
    }
    return HCCL_SUCCESS;
}

} // namespace Hccl
