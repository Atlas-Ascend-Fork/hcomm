/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include <memory>

#include <gtest/gtest.h>

#define private public
#include "hccl_task_sequential_execute_v2.h"
#undef private

#include "operation_data/operation_data_ops.h"
#include "runtime_state/db_sim_runner_ops.h"
#include "runtime_state/sim_models.h"
#include "sqlite/simulation_storage_test_helper.h"

namespace {

const std::string kRunnerDbPath = "/tmp/test_event_executor_v2.db";
const std::string kOpDataDbPath = "/tmp/test_event_executor_v2.db.opdata";

HcclTaskMetaData MakeEventTask(HccLTaskMetaType type, uint64_t eventId, uint64_t recordSeq, uint64_t deviceId)
{
    HcclTaskMetaData task{};
    task.taskType = type;
    task.deviceId = deviceId;
    task.streamId = 1;
    task.taskData.event.eventId = eventId;
    task.taskData.event.recordSeq = recordSeq;
    return task;
}

sim::runtime::Event MakeEvent(uint64_t deviceId, uint64_t latestRecordSeq)
{
    sim::runtime::Event event{};
    event.device_id = deviceId;
    event.latest_record_seq = latestRecordSeq;
    event.latest_completed_record_seq = 0;
    event.wait_count = 1;
    event.completed_wait_count = 0;
    event.lifecycle = sim::runtime::EVENT_ACTIVE;
    return event;
}

class EventExecutorV2Test : public testing::Test {
protected:
    void SetUp() override
    {
        runnerdb_test::CleanUpDatabases(kRunnerDbPath, kOpDataDbPath);
        (void)runnerdb_test::ResetTestSession(kRunnerDbPath, kOpDataDbPath);
        loader_ = std::make_unique<loader::Loader>();
        executor_ = std::make_unique<VirtualRunTime::SequentialExecutorV2>(*loader_);
    }

    void TearDown() override
    {
        executor_.reset();
        loader_.reset();
        runnerdb_test::CleanUpDatabases(kRunnerDbPath, kOpDataDbPath);
    }

    std::unique_ptr<loader::Loader> loader_;
    std::unique_ptr<VirtualRunTime::SequentialExecutorV2> executor_;
};

TEST_F(EventExecutorV2Test, ModelStartReleasesOnlyItsOwnEndStreamOnce)
{
    HcclTaskMetaData start{};
    start.taskType = HccLTaskMetaType::MODEL_EXEC;
    start.deviceId = 0;
    start.streamId = 10;
    start.taskData.modelExec = {1, ModelExecTask::START, 3, 20};
    HcclTaskMetaData sub{};
    sub.taskType = HccLTaskMetaType::MODEL_EXEC;
    sub.deviceId = 0;
    sub.streamId = 20;
    sub.taskData.modelExec = {1, ModelExecTask::START_SUB, 3, 10};

    EXPECT_EQ(executor_->ExecuteOneTask(sub), HcclVmResult::HCCL_SIM_VRT_HOLD_CMD);
    ASSERT_EQ(executor_->ExecuteOneTask(start), HcclVmResult::HCCL_SIM_SUCCESS);
    VirtualRunTime::SequentialExecutorV2 other(*loader_);
    EXPECT_EQ(other.ExecuteOneTask(sub), HcclVmResult::HCCL_SIM_VRT_HOLD_CMD);
    sub.deviceId = uint64_t{1} << 32;
    EXPECT_EQ(executor_->ExecuteOneTask(sub), HcclVmResult::HCCL_SIM_E_INTERNAL);
    sub.deviceId = 1;
    EXPECT_EQ(executor_->ExecuteOneTask(sub), HcclVmResult::HCCL_SIM_VRT_HOLD_CMD);
    sub.deviceId = 0;
    sub.taskData.modelExec.modelId = 4;
    EXPECT_EQ(executor_->ExecuteOneTask(sub), HcclVmResult::HCCL_SIM_VRT_HOLD_CMD);
    sub.taskData.modelExec.modelId = 3;
    sub.taskData.modelExec.execSeq = 2;
    EXPECT_EQ(executor_->ExecuteOneTask(sub), HcclVmResult::HCCL_SIM_VRT_HOLD_CMD);
    sub.taskData.modelExec.execSeq = 1;
    // 同一轮的第二个 START 即使声明另一对流也属于重复提交。错误端点不能消费正确的 START。
    start.streamId = 11;
    start.taskData.modelExec.peerStreamId = 21;
    EXPECT_EQ(executor_->ExecuteOneTask(start), HcclVmResult::HCCL_SIM_E_INTERNAL);
    sub.streamId = 21;
    EXPECT_EQ(executor_->ExecuteOneTask(sub), HcclVmResult::HCCL_SIM_E_INTERNAL);
    sub.streamId = 20;
    sub.taskData.modelExec.peerStreamId = 11;
    EXPECT_EQ(executor_->ExecuteOneTask(sub), HcclVmResult::HCCL_SIM_E_INTERNAL);
    sub.taskData.modelExec.peerStreamId = 10;
    EXPECT_EQ(executor_->ExecuteOneTask(sub), HcclVmResult::HCCL_SIM_SUCCESS);
    EXPECT_EQ(executor_->ExecuteOneTask(sub), HcclVmResult::HCCL_SIM_VRT_HOLD_CMD);
}

TEST_F(EventExecutorV2Test, QueuedModelExecutionsCanCompleteInDifferentOrder)
{
    HcclTaskMetaData task{};
    task.taskType = HccLTaskMetaType::MODEL_EXEC;
    task.deviceId = 1;
    task.streamId = 10;
    for (uint32_t seq : {1U, 2U, 3U}) {
        task.taskData.modelExec = {seq, ModelExecTask::START, 3, 20};
        ASSERT_EQ(executor_->ExecuteOneTask(task), HcclVmResult::HCCL_SIM_SUCCESS);
    }
    task.streamId = 20;
    for (uint32_t seq : {2U, 1U, 3U}) {
        task.taskData.modelExec = {seq, ModelExecTask::START_SUB, 3, 10};
        EXPECT_EQ(executor_->ExecuteOneTask(task), HcclVmResult::HCCL_SIM_SUCCESS);
        EXPECT_EQ(executor_->ExecuteOneTask(task), HcclVmResult::HCCL_SIM_VRT_HOLD_CMD);
    }
    EXPECT_TRUE(executor_->modelStarts_.empty());
}

TEST_F(EventExecutorV2Test, DestroyedHandleStillAllowsQueuedTasksToComplete)
{
    auto event = MakeEvent(1, 1);
    event.lifecycle = sim::runtime::EVENT_DESTROYED;
    const auto id = runnerdb_test::InsertRecord(event);
    ASSERT_NE(id, 0U);
    auto record = MakeEventTask(HccLTaskMetaType::EVENT_RECORD, id, 1, 1);
    auto wait = MakeEventTask(HccLTaskMetaType::EVENT_WAIT, id, 1, 1);
    ASSERT_EQ(executor_->ExecuteOneTask(record), HcclVmResult::HCCL_SIM_SUCCESS);
    ASSERT_EQ(executor_->ExecuteOneTask(wait), HcclVmResult::HCCL_SIM_SUCCESS);
    const auto history = sim::runtime::Db::GetById<sim::runtime::Event>(id);
    ASSERT_TRUE(history.ok());
    EXPECT_EQ(history->lifecycle, sim::runtime::EVENT_DESTROYED);
    EXPECT_EQ(history->latest_completed_record_seq, 1U);
    EXPECT_EQ(history->completed_wait_count, 1U);
}

TEST_F(EventExecutorV2Test, ReusingEventIdAfterMockCommCannotReleaseNewWait)
{
    auto event = MakeEvent(1, 1);
    const auto id = runnerdb_test::InsertRecord(event);
    ASSERT_NE(id, 0U);
    auto record = MakeEventTask(HccLTaskMetaType::EVENT_RECORD, id, 1, 1);
    ASSERT_EQ(executor_->ExecuteOneTask(record), HcclVmResult::HCCL_SIM_SUCCESS);
    // 上轮没有 Wait。模拟 mock-comm 清表后，原 Runner 来不及观察到表为空就收到了新任务。
    ASSERT_TRUE(sim::runtime::Db::DeleteAll<sim::runtime::Event>(HcclSim::Storage::ClearMode::RESET_SEQUENCE).ok());
    auto next = MakeEvent(1, 2);
    ASSERT_EQ(runnerdb_test::InsertRecord(next), id);
    auto wait = MakeEventTask(HccLTaskMetaType::EVENT_WAIT, id, 1, 1);
    EXPECT_EQ(executor_->ExecuteOneTask(wait), HcclVmResult::HCCL_SIM_VRT_HOLD_CMD);
    auto second = MakeEventTask(HccLTaskMetaType::EVENT_RECORD, id, 2, 1);
    ASSERT_EQ(executor_->ExecuteOneTask(second), HcclVmResult::HCCL_SIM_SUCCESS);
    EXPECT_EQ(executor_->ExecuteOneTask(wait), HcclVmResult::HCCL_SIM_VRT_HOLD_CMD);
    ASSERT_EQ(executor_->ExecuteOneTask(record), HcclVmResult::HCCL_SIM_SUCCESS);
    EXPECT_EQ(executor_->ExecuteOneTask(wait), HcclVmResult::HCCL_SIM_SUCCESS);
}

TEST_F(EventExecutorV2Test, MissingEventRecordDoesNotReleaseWait)
{
    constexpr uint64_t missingEventId = UINT64_MAX - 100;
    auto record = MakeEventTask(HccLTaskMetaType::EVENT_RECORD, missingEventId, 1, 1);
    EXPECT_EQ(executor_->ExecuteOneTask(record), HcclVmResult::HCCL_SIM_E_INTERNAL);

    auto wait = MakeEventTask(HccLTaskMetaType::EVENT_WAIT, missingEventId, 1, 1);
    EXPECT_EQ(executor_->ExecuteOneTask(wait), HcclVmResult::HCCL_SIM_VRT_HOLD_CMD);
}

TEST_F(EventExecutorV2Test, DeviceMismatchRecordDoesNotReleaseWait)
{
    auto eventToAdd = MakeEvent(1, 1);
    auto inserted = sim::runtime::Db::Add<sim::runtime::Event>(eventToAdd);
    ASSERT_TRUE(inserted.ok() && inserted.value.has_value());
    const uint64_t eventId = inserted.value->value;

    auto record = MakeEventTask(HccLTaskMetaType::EVENT_RECORD, eventId, 1, 2);
    EXPECT_EQ(executor_->ExecuteOneTask(record), HcclVmResult::HCCL_SIM_E_INTERNAL);

    auto wait = MakeEventTask(HccLTaskMetaType::EVENT_WAIT, eventId, 1, 2);
    EXPECT_EQ(executor_->ExecuteOneTask(wait), HcclVmResult::HCCL_SIM_VRT_HOLD_CMD);

    const auto event = sim::runtime::Db::GetById<sim::runtime::Event>(eventId);
    ASSERT_TRUE(event.ok()) << event.diagnostic;
    EXPECT_EQ(event->latest_completed_record_seq, 0U);
    EXPECT_EQ(event->completed_wait_count, 0U);
}

TEST_F(EventExecutorV2Test, EachGenerationReleasesOnlyOneWait)
{
    auto eventToAdd = MakeEvent(1, 2);
    eventToAdd.wait_count = 2;
    auto inserted = sim::runtime::Db::Add<sim::runtime::Event>(eventToAdd);
    ASSERT_TRUE(inserted.ok() && inserted.value.has_value());
    const uint64_t eventId = inserted.value->value;

    auto record = MakeEventTask(HccLTaskMetaType::EVENT_RECORD, eventId, 1, 1);
    ASSERT_EQ(executor_->ExecuteOneTask(record), HcclVmResult::HCCL_SIM_SUCCESS);

    auto wait = MakeEventTask(HccLTaskMetaType::EVENT_WAIT, eventId, 1, 1);
    EXPECT_EQ(executor_->ExecuteOneTask(wait), HcclVmResult::HCCL_SIM_SUCCESS);

    wait.streamId = 2;
    EXPECT_EQ(executor_->ExecuteOneTask(wait), HcclVmResult::HCCL_SIM_VRT_HOLD_CMD);
    auto next = MakeEventTask(HccLTaskMetaType::EVENT_RECORD, eventId, 2, 1);
    ASSERT_EQ(executor_->ExecuteOneTask(next), HcclVmResult::HCCL_SIM_SUCCESS);
    EXPECT_EQ(executor_->ExecuteOneTask(wait), HcclVmResult::HCCL_SIM_VRT_HOLD_CMD);
    wait.taskData.event.recordSeq = 2;
    EXPECT_EQ(executor_->ExecuteOneTask(wait), HcclVmResult::HCCL_SIM_SUCCESS);
    const auto event = sim::runtime::Db::GetById<sim::runtime::Event>(eventId);
    ASSERT_TRUE(event.ok()) << event.diagnostic;
    EXPECT_EQ(event->latest_completed_record_seq, 2U);
    EXPECT_EQ(event->completed_wait_count, 2U);
}

} // namespace
