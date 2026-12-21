/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CHECKER_NO_TASK_CHECK_H
#define CHECKER_NO_TASK_CHECK_H

#include <algorithm>
#include <cstring>

#include "framework/big_graph_check/big_graph_checker.h"
#include "sim_common_defs.h"

namespace HcclSim {
inline bool IsNoTaskCheckAllowed(const sim::operation::OpDetailTab& detail, const sim::operation::OpMemInfoTab& memInfo)
{
    // 多卡 Barrier 即便没有用户数据，也必须有真实的跨卡同步任务。
    const uint32_t rankSize = detail.rankSize;
    if (rankSize > 1 && detail.opDetail.size() >= sizeof(::OpDetails)) {
        ::OpDetails op{};
        std::memcpy(&op, detail.opDetail.data(), sizeof(op));
        if (op.opType == HCCL_CMD_BARRIER) {
            return false;
        }
    }
    return rankSize == 1 || (rankSize > 1 && memInfo.inputSize == 0 && memInfo.outputSize == 0);
}

// 工具自设计任务类型（SYNC_STREAM=流同步桩、MODEL_EXEC=图重放边界桩）仅由工具的运行时接口桩插入，
// 不反映算子数据面工作；判断"算子是否产生任务"时须排除，防止算子失败但框架收尾同步导致误判已执行。
inline bool IsToolDesignedTaskType(uint32_t taskType)
{
    return taskType == static_cast<uint32_t>(HccLTaskMetaType::SYNC_STREAM)
           || taskType == static_cast<uint32_t>(HccLTaskMetaType::MODEL_EXEC);
}

inline bool HasRealOpTask(const std::vector<sim::operation::OpTaskTab>& tasks)
{
    return std::any_of(tasks.begin(), tasks.end(), [](const sim::operation::OpTaskTab& task) {
        return !IsToolDesignedTaskType(task.taskType);
    });
}

inline bool HasRealTaskMeta(const std::vector<HcclTaskMetaData>& taskMetas)
{
    return std::any_of(taskMetas.begin(), taskMetas.end(), [](const HcclTaskMetaData& meta) {
        return !IsToolDesignedTaskType(static_cast<uint32_t>(meta.taskType));
    });
}

inline bool CanSkipNoTaskCheck(const sim::operation::OpExecution& opExecution)
{
    if (opExecution.deviceRecords.empty()) {
        return false;
    }

    for (const auto& op : opExecution.deviceRecords) {
        if (HasRealOpTask(op.tasks) || !IsNoTaskCheckAllowed(op.detail, op.memInfo)) {
            return false;
        }
    }
    return true;
}

inline bool CanSkipNoTaskCheck(const BigGraphCheckV3::BigGraphData& data)
{
    if (data.operators.empty()) {
        return false;
    }

    for (const BigGraphCheckV3::OpParam& opParam : data.operators) {
        if (opParam.ranks.empty()) {
            return false;
        }
        for (const auto& rankData : opParam.ranks) {
            if (HasRealOpTask(rankData.op.tasks) || HasRealTaskMeta(rankData.taskMetas)
                || !IsNoTaskCheckAllowed(rankData.op.detail, rankData.op.memInfo)) {
                return false;
            }
        }
    }
    return true;
}

} // namespace HcclSim
#endif // CHECKER_NO_TASK_CHECK_H
