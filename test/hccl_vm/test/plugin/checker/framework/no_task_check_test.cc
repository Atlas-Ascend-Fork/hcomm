/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>

#include "framework/no_task_check.h"

namespace HcclSim {
namespace {
    // 单算子从数据库任务判断，整图还会读取展开后的任务元数据。两条入口必须给出一致结论。
    void ExpectNoTaskSkip(HcclCMDType type, uint32_t rankSize, bool toolOnly, bool expected)
    {
        ::OpDetails details{};
        details.opType = type;
        sim::operation::OpExecution single{};
        BigGraphCheckV3::BigGraphData graph{};
        auto& ranks = graph.operators.emplace_back().ranks;
        for (uint32_t rank = 0; rank < rankSize; ++rank) {
            auto& record = single.deviceRecords.emplace_back();
            record.detail.rankId = rank;
            record.detail.rankSize = rankSize;
            record.detail.opDetail.resize(sizeof(details));
            std::memcpy(record.detail.opDetail.data(), &details, sizeof(details));

            auto& groupRank = ranks.emplace_back();
            groupRank.op.detail = record.detail;
            if (toolOnly) {
                for (auto task : {HccLTaskMetaType::SYNC_STREAM, HccLTaskMetaType::MODEL_EXEC}) {
                    record.tasks.emplace_back().taskType = static_cast<uint32_t>(task);
                    groupRank.taskMetas.emplace_back().taskType = task;
                }
            }
        }
        EXPECT_EQ(CanSkipNoTaskCheck(single), expected);
        EXPECT_EQ(CanSkipNoTaskCheck(graph), expected);
    }

    TEST(NoTaskCheckTest, MultiRankBarrierRequiresTasks) { ExpectNoTaskSkip(HCCL_CMD_BARRIER, 2, false, false); }

    TEST(NoTaskCheckTest, ToolOnlyTasksCannotExemptMultiRankBarrier)
    {
        ExpectNoTaskSkip(HCCL_CMD_BARRIER, 2, true, false);
    }

    TEST(NoTaskCheckTest, SingleRankBarrierCanBeEmpty) { ExpectNoTaskSkip(HCCL_CMD_BARRIER, 1, false, true); }

    TEST(NoTaskCheckTest, ZeroCountAllReduceCanStillBeEmpty)
    {
        ExpectNoTaskSkip(HCCL_CMD_ALLREDUCE, 2, false, true);
        ExpectNoTaskSkip(HCCL_CMD_ALLREDUCE, 2, true, true);
    }
} // namespace
} // namespace HcclSim
