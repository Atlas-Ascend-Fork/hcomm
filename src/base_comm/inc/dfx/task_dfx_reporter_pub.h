/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef TASK_DFX_REPORTER_PUB_H
#define TASK_DFX_REPORTER_PUB_H

#include <cstdint>
#include <functional>
#include "task_param.h"

namespace hccl {

// 算子序未知：上报点不带执行段痕迹，任务不归属任何算子
constexpr uint32_t TASK_DFX_OP_INDEX_INVALID = 0xFFFFFFFFU;
constexpr uint32_t TASK_DFX_AICPU_TASK_ID_INVALID = 0xFFFFFFFFU;
constexpr uint32_t TASK_DFX_INVALID_STREAM_ID = 0xFFFFFFFFU;

// 执行段当前任务标识；valid 为 false 时由上报侧自分配
struct TaskDfxCtx {
    uint32_t streamId{0};
    uint32_t taskId{0};
    // 随 SQE 带出的算子序号；上报侧据此把任务挂到所属算子的 opInfo 上
    uint32_t opIndex{TASK_DFX_OP_INDEX_INVALID};
    uint32_t aicpuTaskId{TASK_DFX_AICPU_TASK_ID_INVALID};
    bool valid{false};
};

/**
 * @brief 线程级任务的 DFX 出口
 * @note 取时与上报都由上层注入，本模块不依赖上层的取时与上报实现。
 *       上层未注入（为空）即不上报；注入后开关的判定由上层在出口内完成。
 */
struct TaskDfxReporter {
    std::function<uint64_t()> now;
    std::function<void(Hccl::TaskParam& taskParam, bool isFailed, const TaskDfxCtx& ctx)> report;
    std::function<void()> reportAll;
    // 按 channel 句柄取 DFX 映射的 stream id，用于任务上报与记录（非 TaskParam::reportDfxId）
    std::function<uint32_t(uint64_t channelHandle)> getChannelDfxId;
    // 将 DFX 映射的 stream id 转为上报域 stream id，仅日志展示用；其余 stream id 原样返回
    std::function<uint32_t(uint32_t dfxId)> convertToReportDfxId;
};

} // namespace hccl

#endif // TASK_DFX_REPORTER_PUB_H
