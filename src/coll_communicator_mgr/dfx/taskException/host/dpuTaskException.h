/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef DPU_TASKEXCEPTION_H
#define DPU_TASKEXCEPTION_H

#include <memory>
#include "global_mirror_tasks.h"
#include "orion_adapter_rts.h"
#include "coll_comm.h"
#include "coll_comm_mgr.h" // DpuTaskExpMemRef（异常区地址 + 保活引用）

namespace hccl {
class CpuThread;
class CpuTaskPipe;
} // namespace hccl

namespace hcomm {

class TaskExceptionHost;

// 异常定位痕迹：legacy 读异常区，队列读 CQ 元数据的失败记录
struct DpuExceptionRecord {
    u16 errCode{0};
    u32 taskId{0};
    u32 streamId{0};
    u32 opIndex{0};
    bool fromQueue{false};
};

class DpuTaskException {
public:
    DpuTaskException() = default;
    ~DpuTaskException() = default;
    static HcclResult ProcessDpuException(const rtExceptionInfo_t* exceptionInfo, const TaskExceptionHost& host);

private:
    // 逐通信域查找，命中即回填 record 并带出实体保活引用
    static HcclResult GetDpuExceptionInfo(
        const rtExceptionInfo_t* exceptionInfo, DpuExceptionRecord& record, std::string& commId,
        hccl::DpuTaskExpMemRef& expRef, std::shared_ptr<hccl::CpuThread>& cpuThread);
    static HcclResult GetLegacyExceptionInfo(
        const rtExceptionInfo_t* exceptionInfo, const std::string& commId, DpuExceptionRecord& record,
        hccl::DpuTaskExpMemRef& expRef);
    static HcclResult GetQueueExceptionInfo(
        const rtExceptionInfo_t* exceptionInfo, const std::string& commId, DpuExceptionRecord& record,
        std::shared_ptr<hccl::CpuThread>& cpuThread);
    static HcclResult ReportDpuException(
        const rtExceptionInfo_t* exceptionInfo, const DpuExceptionRecord& record, const std::string& commId,
        const TaskExceptionHost& host);
    static HcclResult ClearDpuExceptionInfo(
        const rtExceptionInfo_t* exceptionInfo, const std::string& commId, hccl::CpuTaskPipe* queuePipe);
    static void HandleDpuErrorReport(
        const rtExceptionInfo_t* exceptionInfo, const Hccl::TaskInfo& taskInfo, uint16_t hcclRet,
        const std::string& commId, const TaskExceptionHost& host);
    static void
    PrintDpuTaskContextInfo(uint32_t deviceId, const Hccl::TaskInfo& taskInfo, const std::string& stageErrInfo);
    static std::string GetGroupRankInfo(const Hccl::TaskInfo& taskInfo);
    static u32 GetOpIndex(const Hccl::TaskInfo* taskInfo);
    static u32 StoredToReportStreamId(const std::string& commId, u32 stored);
};
} // namespace hcomm

#endif
