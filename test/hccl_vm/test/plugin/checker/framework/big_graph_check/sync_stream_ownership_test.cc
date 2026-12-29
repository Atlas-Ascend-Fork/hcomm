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

#include <array>
#include <cstring>
#include <string>
#include <unistd.h>

#include "big_graph_check/big_graph_checker.h"
#include "checker/checker.h"
#include "operation_data/operation_data_ops.h"
#include "utils/storage_manager.h"

namespace sync_stream_test {
bool ResetDatabase(const std::string& runner, const std::string& opdata);
void CleanDatabase(const std::string& runner, const std::string& opdata);
uint64_t SeedCommunicator(
    uint32_t deviceId, uint32_t rankId = 0, uint32_t rankSize = 1, const char* name = "sync_stream_regression");
void SetCurrentDevice(uint32_t deviceId);
} // namespace sync_stream_test

namespace {
using namespace sim::operation;
using namespace HcclSim::TaskGraphGeneratorV3;

TEST(ModelStartPairingTest, SeparatesDevicesModelsAndExecutions)
{
    const auto key = [](uint32_t device, uint64_t model, uint32_t seq, bool start) {
        TaskPosition pos{};
        pos.deviceId = device;
        pos.streamId = start ? 11 : 45;
        TaskModelExec node(
            start ? TaskType::MODEL_EXEC_START : TaskType::MODEL_EXEC_START_SUB, seq, start ? 45 : 11, model);
        node.SetPosition(pos);
        return node.Key();
    };
    const auto start = key(1, 2, 1, true);
    EXPECT_EQ(start, key(1, 2, 1, false));
    EXPECT_NE(start, key(2, 2, 1, false));
    EXPECT_NE(start, key(1, 3, 1, false));
    EXPECT_NE(start, key(1, 2, 2, false));
}

class SyncStreamBigGraphTest : public testing::Test {
protected:
    void SetUp() override
    {
        const std::string prefix = "/tmp/checker_sync_stream_" + std::to_string(getpid());
        runner_ = prefix + "_runner.db";
        opdata_ = prefix + "_opdata.db";
        ASSERT_TRUE(sync_stream_test::ResetDatabase(runner_, opdata_));
        RestoreOpContext({});
        commId_ = sync_stream_test::SeedCommunicator(1);
        ASSERT_NE(commId_, 0U);
    }

    void TearDown() override
    {
        HcclSim::StorageManager::GetInstance().Reset();
        sync_stream_test::SetCurrentDevice(0);
        sync_stream_test::CleanDatabase(runner_, opdata_);
    }

    void AddOp(uint64_t stream, uint64_t input, uint64_t output, OpDetailTab& detail)
    {
        OpDetails params{};
        params.opType = HCCL_CMD_BROADCAST;
        params.dataType = HCCL_DATA_TYPE_FP32;
        params.opV1.count = 4;
        detail.pid = static_cast<uint32_t>(getpid());
        detail.deviceId = 1;
        detail.rankSize = 1;
        detail.commId = commId_;
        detail.streamId = stream;
        const auto* bytes = reinterpret_cast<const uint8_t*>(&params);
        detail.opDetail.assign(bytes, bytes + sizeof(params));
        OpMemInfoTab mem{};
        mem.inputAddr = input;
        mem.outputAddr = output;
        mem.inputSize = mem.outputSize = 64;
        ASSERT_EQ(InsertOpDetailAndMem(detail, mem), 0);
    }

    void AddTask(const HcclTaskMetaData& meta, OpTaskTab& task)
    {
        task.deviceId = meta.deviceId;
        task.streamId = meta.streamId;
        task.taskType = static_cast<uint32_t>(meta.taskType);
        const auto* bytes = reinterpret_cast<const uint8_t*>(&meta);
        task.optaskMeta.assign(bytes, bytes + sizeof(meta));
        ASSERT_EQ(InsertOpTask(task), 0);
    }

    void AddCopy(uint64_t stream, uint64_t input, uint64_t output)
    {
        HcclTaskMetaData meta{};
        meta.taskType = HccLTaskMetaType::MEM_CPY;
        meta.commId = commId_;
        meta.deviceId = 1;
        meta.rankId = 0;
        meta.streamId = stream;
        meta.taskData.transMem.srcDeviceId = meta.taskData.transMem.dstDeviceId = 1;
        meta.taskData.transMem.srcOffset = input;
        meta.taskData.transMem.dstOffset = output;
        meta.taskData.transMem.len = 16;
        OpTaskTab task{};
        AddTask(meta, task);
    }

    void AddSync(uint64_t stream, uint32_t expectedOwner)
    {
        HcclTaskMetaData meta{};
        meta.taskType = HccLTaskMetaType::SYNC_STREAM;
        meta.deviceId = 1;
        meta.streamId = stream;
        OpTaskTab task{};
        AddTask(meta, task);
        ASSERT_EQ(task.opDetailId, expectedOwner);
    }

    void AddRuntimeSync(HccLTaskMetaType type, uint64_t stream, uint64_t resource, uint64_t seq = 0)
    {
        HcclTaskMetaData meta{};
        meta.taskType = type;
        meta.deviceId = 1;
        meta.streamId = stream;
        if (type == HccLTaskMetaType::EVENT_RECORD || type == HccLTaskMetaType::EVENT_WAIT) {
            meta.taskData.event = {resource, seq};
        } else {
            meta.taskData.notify.srcDeviceId = meta.taskData.notify.dstDeviceId = 1;
            meta.taskData.notify.notifyId = resource;
        }
        OpTaskTab task{};
        AddTask(meta, task);
        ASSERT_EQ(task.opDetailId, 0U);
    }

    // 算子窗口内落库的 Runtime Event：与生产侧 MakeEventTask 完全同形（commId=0、rankId=UINT32_MAX），
    // 但按默认 OpBinding::Current 绑定到当前算子，因此 opDetailId != 0。
    void AddOpBoundEvent(HccLTaskMetaType type, uint64_t stream, uint64_t eventId, uint64_t seq, OpTaskTab& task)
    {
        HcclTaskMetaData meta{};
        meta.taskType = type;
        meta.deviceId = 1;
        meta.streamId = stream;
        meta.taskData.event = {eventId, seq};
        AddTask(meta, task);
        ASSERT_NE(task.opDetailId, 0U);
        ASSERT_EQ(meta.commId, 0U);
    }

    void BuildGraph()
    {
        ASSERT_EQ(checker_.LoadOpData(loader_), HCCL_SUCCESS);
        ASSERT_EQ(checker_.TranslateTask(), HCCL_SUCCESS);
        ASSERT_EQ(checker_.GenerateBigGraph(), HCCL_SUCCESS);
        ASSERT_EQ(checker_.SyncCheck(), HCCL_SUCCESS);
    }

    NodeId FindNode(TaskType type, StreamId stream, uint32_t opIter) const
    {
        for (const auto& node : checker_.GetGraph()->GetNodes()) {
            if (node != nullptr && node->GetType() == type && node->GetPosition().streamId == stream
                && node->GetPosition().opIter == opIter) {
                return node->GetNodeId();
            }
        }
        return INVALID_NODE_ID;
    }

    void CheckNestedWarmup(StreamId warmupStream);

    void AddPairingCall(
        uint64_t commId, uint32_t rank, HcclCMDType type, uint64_t count, OpDetailTab& detail, uint64_t buffer = 0)
    {
        sync_stream_test::SetCurrentDevice(rank + 1);
        detail.pid = static_cast<uint32_t>(getpid());
        detail.deviceId = rank + 1;
        detail.rankId = rank;
        detail.rankSize = 3;
        detail.commId = commId;
        detail.srcRank = 0;
        detail.dstRank = 1;
        OpDetails params{};
        params.opType = type;
        params.dataType = HCCL_DATA_TYPE_FP32;
        params.opV1.count = count;
        const auto* bytes = reinterpret_cast<const uint8_t*>(&params);
        detail.opDetail.assign(bytes, bytes + sizeof(params));
        OpMemInfoTab mem{};
        if (type == HCCL_CMD_SEND && buffer != 0) {
            mem.inputAddr = buffer;
            mem.inputSize = count * sizeof(float);
        } else if (type == HCCL_CMD_RECEIVE && buffer != 0) {
            mem.outputAddr = buffer;
            mem.outputSize = count * sizeof(float);
        }
        ASSERT_EQ(InsertOpDetailAndMem(detail, mem), 0);
    }

    std::string runner_;
    std::string opdata_;
    uint64_t commId_{0};
    loader::Loader loader_;
    HcclSim::BigGraphCheckV3::BigGraphCheckerV3 checker_;
};

void SyncStreamBigGraphTest::CheckNestedWarmup(StreamId warmupStream)
{
    OpDetailTab outer{};
    ASSERT_NO_FATAL_FAILURE(AddOp(0, 0x100000, 0x200000, outer));
    const auto outerContext = SaveOpContext();
    OpDetailTab inner{};
    ASSERT_NO_FATAL_FAILURE(AddOp(warmupStream, 0x300000, 0x400000, inner));
    ASSERT_NO_FATAL_FAILURE(AddCopy(warmupStream, 0x300000, 0x400000));
    ASSERT_EQ(AssignOpEndSeq(inner.id), 0);
    RestoreOpContext(outerContext);
    ASSERT_NO_FATAL_FAILURE(AddSync(warmupStream, inner.id));
    ASSERT_NO_FATAL_FAILURE(AddCopy(0, 0x100000, 0x200000));
    ASSERT_EQ(AssignOpEndSeq(outer.id), 0);
    RestoreOpContext({});
    ASSERT_NO_FATAL_FAILURE(AddSync(0, outer.id));

    ASSERT_NO_FATAL_FAILURE(BuildGraph());
    const auto* graph = checker_.GetGraph();
    const auto warmupCopy = FindNode(TaskType::TRANS_MEM, warmupStream, inner.opIter);
    const auto warmupSync = FindNode(TaskType::SYNC_STREAM, warmupStream, inner.opIter);
    const auto outerCopy = FindNode(TaskType::TRANS_MEM, 0, outer.opIter);
    const auto outerSync = FindNode(TaskType::SYNC_STREAM, 0, outer.opIter);
    ASSERT_NE(warmupCopy, INVALID_NODE_ID);
    ASSERT_NE(warmupSync, INVALID_NODE_ID);
    ASSERT_NE(outerCopy, INVALID_NODE_ID);
    ASSERT_NE(outerSync, INVALID_NODE_ID);
    EXPECT_NE(warmupSync, outerSync);
    EXPECT_TRUE(graph->HasPath(warmupCopy, warmupSync));
    EXPECT_TRUE(graph->HasPath(outerCopy, outerSync));
    EXPECT_FALSE(graph->HasPath(outerSync, outerCopy));
}

TEST_F(SyncStreamBigGraphTest, QueryReturnsOnlyModelExecEventNotifyWithoutOpInSubmissionOrder)
{
    using Type = HccLTaskMetaType;
    AddSync(99, 0);
    AddCopy(2, 0x100000, 0x200000);
    AddRuntimeSync(Type::EVENT_RECORD, 2, 22, 1);
    ASSERT_EQ(InsertModelExecStart(1, 1, 100, 2), 0);
    AddRuntimeSync(Type::EVENT_WAIT, 1, 22, 1);
    AddRuntimeSync(Type::NOTIFY_RECORD, 2, 45);
    AddRuntimeSync(Type::NOTIFY_WAIT, 1, 45);

    // 查询层保留已完成、没有模型启动记录的设备以及带通信域的任务，交给 Checker 筛选。
    HcclTaskMetaData event{};
    event.taskType = Type::EVENT_RECORD;
    event.deviceId = 2;
    event.streamId = 3;
    event.commId = commId_;
    event.taskData.event = {23, 1};
    OpTaskTab done{};
    done.isDone = true;
    AddTask(event, done);
    OpDetailTab op{};
    AddOp(2, 0x100000, 0x200000, op);
    event.deviceId = 1;
    event.streamId = 2;
    OpTaskTab owned{};
    AddTask(event, owned);
    ASSERT_NE(owned.opDetailId, 0U);

    std::vector<OpTaskTab> rows;
    ASSERT_EQ(QueryModelExecEventNotifyTasksWithoutOp(getpid(), rows), 0);
    const std::vector<Type> expected{Type::EVENT_RECORD,  Type::MODEL_EXEC,  Type::MODEL_EXEC,  Type::EVENT_WAIT,
                                     Type::NOTIFY_RECORD, Type::NOTIFY_WAIT, Type::EVENT_RECORD};
    ASSERT_EQ(rows.size(), expected.size());
    uint64_t previous = 0;
    for (size_t i = 0; i < rows.size(); ++i) {
        EXPECT_GT(rows[i].id, previous);
        previous = rows[i].id;
        EXPECT_EQ(rows[i].taskType, static_cast<uint32_t>(expected[i]));
        EXPECT_EQ(rows[i].opDetailId, 0U);
    }
    EXPECT_EQ(rows.back().deviceId, 2U);
    EXPECT_TRUE(rows.back().isDone);
}

TEST_F(SyncStreamBigGraphTest, RejectsUnknownModelExecRole)
{
    HcclTaskMetaData meta{};
    meta.taskType = HccLTaskMetaType::MODEL_EXEC;
    meta.deviceId = 1;
    meta.streamId = 4;
    meta.taskData.modelExec = {1, 2, 100, 1};
    OpTaskTab row{};
    AddTask(meta, row);
    OpDetailTab op{};
    AddOp(4, 0x100000, 0x200000, op);
    AddCopy(4, 0x100000, 0x200000);
    ASSERT_EQ(AssignOpEndSeq(op.id), 0);
    RestoreOpContext({});
    ASSERT_EQ(checker_.LoadOpData(loader_), HCCL_SUCCESS);
    EXPECT_EQ(checker_.TranslateTask(), HCCL_E_PARA);
}

TEST_F(SyncStreamBigGraphTest, GeEndStreamPairsWithTriggerAndEventsOrderDifferentCommunicationStreams)
{
    // 两张图复用触发流 1，通过不同的 EndGraph 流激活，各自的通信主流没有直接的启动边。
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t end = 4 + i;
        const uint32_t comm = 2 + i;
        ASSERT_EQ(InsertModelExecStart(1, 1, 100 + i, end), 0);
        AddRuntimeSync(HccLTaskMetaType::EVENT_RECORD, end, 22, i + 1);
        AddRuntimeSync(HccLTaskMetaType::EVENT_WAIT, comm, 22, i + 1);
        OpDetailTab op{};
        AddOp(comm, 0x100000, 0x200000, op);
        AddCopy(comm, 0x100000, 0x200000);
        ASSERT_EQ(AssignOpEndSeq(op.id), 0);
        RestoreOpContext({});
        AddRuntimeSync(HccLTaskMetaType::EVENT_RECORD, comm, 23, i + 1);
        AddRuntimeSync(HccLTaskMetaType::EVENT_WAIT, end, 23, i + 1);
        AddRuntimeSync(HccLTaskMetaType::NOTIFY_RECORD, end, 45 + i);
        AddRuntimeSync(HccLTaskMetaType::NOTIFY_WAIT, 1, 45 + i);
    }
    ASSERT_NO_FATAL_FAILURE(BuildGraph());
    const auto* graph = checker_.GetGraph();
    const auto& queues = graph->GetTaskQueues().at(1);
    ASSERT_EQ(queues.at(1).size(), 4U);
    ASSERT_EQ(queues.at(2).size(), 3U);
    ASSERT_EQ(queues.at(3).size(), 3U);
    EXPECT_EQ(graph->GetNode(queues.at(4).front())->GetType(), TaskType::MODEL_EXEC_START_SUB);
    const auto* wait = graph->GetNode(queues.at(2).front());
    EXPECT_EQ(wait->GetType(), TaskType::WAIT);
    EXPECT_NE(AsTaskEvent(wait), nullptr);
    EXPECT_FALSE(IsNotifyWait(wait));
    EXPECT_TRUE(graph->HasPath(queues.at(2)[1], queues.at(3)[1]));
    EXPECT_FALSE(graph->HasPath(queues.at(3)[1], queues.at(2)[1]));
    for (const auto& op : checker_.GetOpParams()) {
        ASSERT_EQ(op.ranks.front().op.tasks.size(), 1U);
    }
}

TEST_F(SyncStreamBigGraphTest, GeReplaysUseStreamOrderAndEventGenerations)
{
    for (uint32_t i = 1; i <= 2; ++i) {
        ASSERT_EQ(InsertModelExecStart(1, 1, 100, 4), 0);
        AddRuntimeSync(HccLTaskMetaType::EVENT_RECORD, 4, 22, i);
        AddRuntimeSync(HccLTaskMetaType::EVENT_WAIT, 2, 22, i);
        OpDetailTab op{};
        AddOp(2, 0x100000, 0x200000, op);
        AddCopy(2, 0x100000, 0x200000);
        ASSERT_EQ(AssignOpEndSeq(op.id), 0);
        RestoreOpContext({});
        AddRuntimeSync(HccLTaskMetaType::EVENT_RECORD, 2, 23, i);
        AddRuntimeSync(HccLTaskMetaType::EVENT_WAIT, 4, 23, i);
        AddRuntimeSync(HccLTaskMetaType::NOTIFY_RECORD, 4, 45);
        AddRuntimeSync(HccLTaskMetaType::NOTIFY_WAIT, 1, 45);
    }
    ASSERT_NO_FATAL_FAILURE(BuildGraph());
    const auto* graph = checker_.GetGraph();
    const auto& queues = graph->GetTaskQueues().at(1);
    ASSERT_EQ(queues.at(1).size(), 4U);
    ASSERT_EQ(queues.at(4).size(), 8U);
    ASSERT_EQ(queues.at(2).size(), 6U);
    // 每轮由 EndGraph 流的 START_SUB 先行。Record 的直接前驱只有同流任务。
    for (size_t i = 0; i < 2; ++i) {
        const auto sub = queues.at(4)[4 * i];
        const auto record = queues.at(4)[4 * i + 1];
        EXPECT_EQ(graph->GetNode(sub)->GetType(), TaskType::MODEL_EXEC_START_SUB);
        const auto* event = AsTaskEvent(graph->GetNode(record));
        ASSERT_NE(event, nullptr);
        EXPECT_EQ(event->GetType(), TaskType::RECORD);
        EXPECT_EQ(event->GetRecordSeq(), i + 1);
        const auto* wait = AsTaskEvent(graph->GetNode(queues.at(2)[3 * i]));
        ASSERT_NE(wait, nullptr);
        EXPECT_EQ(wait->GetType(), TaskType::WAIT);
        EXPECT_EQ(event->Key(), wait->Key());
        EXPECT_FALSE(IsNotifyEdge(event, wait));
        EXPECT_TRUE(IsNotifyEdge(graph->GetNode(queues.at(4)[4 * i + 3]), graph->GetNode(queues.at(1)[2 * i + 1])));
        ASSERT_EQ(graph->GetParents(record).size(), 1U);
        EXPECT_EQ(graph->GetParents(record).front()->GetNodeId(), sub);
        EXPECT_TRUE(graph->HasPath(record, queues.at(2)[3 * i + 1]));
    }
    EXPECT_TRUE(graph->HasPath(queues.at(2)[1], queues.at(1)[2]));
    EXPECT_TRUE(graph->HasPath(queues.at(1)[2], queues.at(2)[4]));
    EXPECT_FALSE(graph->HasPath(queues.at(4)[5], queues.at(2)[1]));
}

TEST_F(SyncStreamBigGraphTest, CaptureStreamCanRecordBeforeModelStartAndLeaveOneRecordUnpaired)
{
    AddRuntimeSync(HccLTaskMetaType::EVENT_RECORD, 4, 21, 1);
    AddRuntimeSync(HccLTaskMetaType::EVENT_WAIT, 2, 21, 1);
    ASSERT_EQ(InsertModelExecStart(1, 1, 100, 4), 0);
    AddRuntimeSync(HccLTaskMetaType::EVENT_RECORD, 4, 22, 1);
    OpDetailTab op{};
    AddOp(2, 0x100000, 0x200000, op);
    AddCopy(2, 0x100000, 0x200000);
    ASSERT_EQ(AssignOpEndSeq(op.id), 0);
    RestoreOpContext({});
    ASSERT_EQ(checker_.LoadOpData(loader_), HCCL_SUCCESS);
    ASSERT_EQ(checker_.TranslateTask(), HCCL_SUCCESS);
    EXPECT_EQ(checker_.GenerateBigGraph(), HCCL_SUCCESS);
}

// 回归：业务在算子下发窗口内 record event（AllToAllV 大规模 by-ptr 形态先 aclrtMemcpyAsync 拷四段表，
// 再 aclrtRecordEvent 标记 host 槽可复用），任务被绑到当前算子，只能走 TranslateOneTaskMeta。
// 修复前该路径没有 EVENT_* 分支，任务在 commId==0 门禁被拒（"reject non-SYNC_STREAM task without a
// communicator"），单算子与大图建图同时失败；1024p alltoallv 实测 result=failed。
TEST_F(SyncStreamBigGraphTest, OpBoundEventRecordAloneIsTranslated)
{
    OpDetailTab op{};
    ASSERT_NO_FATAL_FAILURE(AddOp(2, 0x100000, 0x200000, op));
    ASSERT_NO_FATAL_FAILURE(AddCopy(2, 0x100000, 0x200000));
    OpTaskTab record{};
    ASSERT_NO_FATAL_FAILURE(AddOpBoundEvent(HccLTaskMetaType::EVENT_RECORD, 2, 77, 1, record));
    ASSERT_EQ(AssignOpEndSeq(op.id), 0);
    RestoreOpContext({});

    ASSERT_NO_FATAL_FAILURE(BuildGraph());
    const auto recordNode = FindNode(TaskType::RECORD, 2, op.opIter);
    ASSERT_NE(recordNode, INVALID_NODE_ID);
    const auto* event = AsTaskEvent(checker_.GetGraph()->GetNode(recordNode));
    ASSERT_NE(event, nullptr);
    EXPECT_EQ(event->GetType(), TaskType::RECORD);
    EXPECT_EQ(event->GetEventId(), 77U);
    EXPECT_EQ(event->GetRecordSeq(), 1U);
    // 大图侧把提交进程号传给翻译器，Event 资源身份必须与 AppendRuntimeSyncTasks 造的节点同键。
    EXPECT_EQ(event->GetPid(), static_cast<uint32_t>(getpid()));
    EXPECT_EQ(event->GetPosition().deviceId, 1U);
}

// 算子内成对的 Record/Wait：翻译后由 AddRuntimeSyncEdges 按代次连边，且不与 AICPU Notify 混淆。
TEST_F(SyncStreamBigGraphTest, OpBoundEventRecordPairsWithWaitAcrossStreams)
{
    OpDetailTab op{};
    ASSERT_NO_FATAL_FAILURE(AddOp(2, 0x100000, 0x200000, op));
    ASSERT_NO_FATAL_FAILURE(AddCopy(2, 0x100000, 0x200000));
    OpTaskTab record{};
    OpTaskTab wait{};
    ASSERT_NO_FATAL_FAILURE(AddOpBoundEvent(HccLTaskMetaType::EVENT_RECORD, 2, 88, 3, record));
    ASSERT_NO_FATAL_FAILURE(AddOpBoundEvent(HccLTaskMetaType::EVENT_WAIT, 3, 88, 3, wait));
    ASSERT_EQ(AssignOpEndSeq(op.id), 0);
    RestoreOpContext({});

    ASSERT_NO_FATAL_FAILURE(BuildGraph());
    const auto* graph = checker_.GetGraph();
    const auto recordNode = FindNode(TaskType::RECORD, 2, op.opIter);
    const auto waitNode = FindNode(TaskType::WAIT, 3, op.opIter);
    ASSERT_NE(recordNode, INVALID_NODE_ID);
    ASSERT_NE(waitNode, INVALID_NODE_ID);
    const auto* recordEvent = AsTaskEvent(graph->GetNode(recordNode));
    const auto* waitEvent = AsTaskEvent(graph->GetNode(waitNode));
    ASSERT_NE(recordEvent, nullptr);
    ASSERT_NE(waitEvent, nullptr);
    EXPECT_EQ(recordEvent->Key(), waitEvent->Key());
    EXPECT_FALSE(IsNotifyWait(waitEvent));
    EXPECT_TRUE(graph->HasPath(recordNode, waitNode));
    EXPECT_FALSE(graph->HasPath(waitNode, recordNode));
}

TEST_F(SyncStreamBigGraphTest, NotifyCannotSatisfyEventWaitWithSameId)
{
    ASSERT_EQ(InsertModelExecStart(1, 1, 100, 4), 0);
    // Notify 已正常配对，Event 缺少自己的 Record，不能借用同编号的 Notify。
    AddRuntimeSync(HccLTaskMetaType::NOTIFY_RECORD, 4, 22);
    AddRuntimeSync(HccLTaskMetaType::NOTIFY_WAIT, 2, 22);
    AddRuntimeSync(HccLTaskMetaType::EVENT_WAIT, 2, 22, 1);
    OpDetailTab op{};
    AddOp(2, 0x100000, 0x200000, op);
    AddCopy(2, 0x100000, 0x200000);
    ASSERT_EQ(AssignOpEndSeq(op.id), 0);
    RestoreOpContext({});
    ASSERT_EQ(checker_.LoadOpData(loader_), HCCL_SUCCESS);
    ASSERT_EQ(checker_.TranslateTask(), HCCL_SUCCESS);
    EXPECT_EQ(checker_.GenerateBigGraph(), HCCL_E_PARA);
}

TEST_F(SyncStreamBigGraphTest, GeRejectsMultipleWaitsOnOneEventGeneration)
{
    ASSERT_EQ(InsertModelExecStart(1, 1, 100, 4), 0);
    AddRuntimeSync(HccLTaskMetaType::EVENT_RECORD, 4, 22, 1);
    AddRuntimeSync(HccLTaskMetaType::EVENT_WAIT, 2, 22, 1);
    AddRuntimeSync(HccLTaskMetaType::EVENT_WAIT, 2, 22, 1);
    OpDetailTab op{};
    AddOp(2, 0x100000, 0x200000, op);
    AddCopy(2, 0x100000, 0x200000);
    ASSERT_EQ(AssignOpEndSeq(op.id), 0);
    RestoreOpContext({});
    ASSERT_EQ(checker_.LoadOpData(loader_), HCCL_SUCCESS);
    ASSERT_EQ(checker_.TranslateTask(), HCCL_SUCCESS);
    EXPECT_NE(checker_.GenerateBigGraph(), HCCL_SUCCESS);
}

TEST_F(SyncStreamBigGraphTest, WarmupAndOuterSyncRemainDistinctAndFollowTheirTasks)
{
    ASSERT_NO_FATAL_FAILURE(CheckNestedWarmup(2));
}

TEST_F(SyncStreamBigGraphTest, SameStreamNestedWarmupSyncFollowsOuterCompletion)
{
    ASSERT_NO_FATAL_FAILURE(CheckNestedWarmup(0));
}

TEST_F(SyncStreamBigGraphTest, NewTasklessOperatorOnReusedMainStreamKeepsItsSync)
{
    OpDetailTab first{};
    ASSERT_NO_FATAL_FAILURE(AddOp(0, 0x100000, 0x200000, first));
    ASSERT_NO_FATAL_FAILURE(AddCopy(0, 0x100000, 0x200000));
    ASSERT_EQ(AssignOpEndSeq(first.id), 0);
    RestoreOpContext({});
    ASSERT_NO_FATAL_FAILURE(AddSync(0, first.id));

    OpDetailTab next{};
    ASSERT_NO_FATAL_FAILURE(AddOp(0, 0x300000, 0x400000, next));
    ASSERT_EQ(AssignOpEndSeq(next.id), 0);
    RestoreOpContext({});
    ASSERT_NO_FATAL_FAILURE(AddSync(0, next.id));

    ASSERT_NO_FATAL_FAILURE(BuildGraph());
    const auto* graph = checker_.GetGraph();
    const auto& queue = graph->GetTaskQueues().at(1).at(0);
    ASSERT_EQ(queue.size(), 3U);
    EXPECT_EQ(graph->GetNode(queue[0])->GetType(), TaskType::TRANS_MEM);
    EXPECT_EQ(graph->GetNode(queue[1])->GetType(), TaskType::SYNC_STREAM);
    EXPECT_EQ(graph->GetNode(queue[2])->GetType(), TaskType::SYNC_STREAM);
    EXPECT_TRUE(graph->HasPath(queue[0], queue[2]));
    EXPECT_FALSE(graph->HasPath(queue[2], queue[0]));
}

TEST_F(SyncStreamBigGraphTest, PairsSparseSendRecvInLocalCallOrderAcrossCollectives)
{
    std::array<uint64_t, 3> commIds{};
    for (uint32_t rank = 0; rank < commIds.size(); ++rank) {
        commIds[rank] = sync_stream_test::SeedCommunicator(rank + 1, rank, commIds.size(), "send_recv_order");
        ASSERT_NE(commIds[rank], 0U);
    }
    OpDetailTab sends[2]{};
    OpDetailTab recvs[2]{};
    OpDetailTab broadcast[3]{};
    ASSERT_NO_FATAL_FAILURE(AddPairingCall(commIds[0], 0, HCCL_CMD_SEND, 0, sends[0]));
    ASSERT_NO_FATAL_FAILURE(AddPairingCall(commIds[0], 0, HCCL_CMD_BROADCAST, 0, broadcast[0]));
    ASSERT_NO_FATAL_FAILURE(AddPairingCall(commIds[0], 0, HCCL_CMD_SEND, 0, sends[1]));
    ASSERT_NO_FATAL_FAILURE(AddPairingCall(commIds[1], 1, HCCL_CMD_BROADCAST, 0, broadcast[1]));
    ASSERT_NO_FATAL_FAILURE(AddPairingCall(commIds[1], 1, HCCL_CMD_RECEIVE, 0, recvs[0]));
    ASSERT_NO_FATAL_FAILURE(AddPairingCall(commIds[1], 1, HCCL_CMD_RECEIVE, 0, recvs[1]));
    ASSERT_NO_FATAL_FAILURE(AddPairingCall(commIds[2], 2, HCCL_CMD_BROADCAST, 0, broadcast[2]));
    ASSERT_NE(sends[0].opIter, recvs[0].opIter);

    std::vector<OpExecution> groups;
    ASSERT_EQ(loader_.LoadAllOpExecutions(groups), HCCL_SUCCESS);
    ASSERT_EQ(groups.size(), 3U);
    size_t pairIndex = 0;
    for (const auto& group : groups) {
        if (group.deviceRecords.size() == 3) {
            for (size_t rank = 0; rank < 3; ++rank) {
                EXPECT_EQ(group.deviceRecords[rank].detail.id, broadcast[rank].id);
            }
            continue;
        }
        ASSERT_EQ(group.deviceRecords.size(), 2U);
        ASSERT_LT(pairIndex, 2U);
        EXPECT_EQ(group.deviceRecords[0].detail.id, sends[pairIndex].id);
        EXPECT_EQ(group.deviceRecords[1].detail.id, recvs[pairIndex].id);
        ++pairIndex;
    }
    EXPECT_EQ(pairIndex, 2U);
}

TEST_F(SyncStreamBigGraphTest, RejectsMismatchedCountsWithoutReorderingSendRecv)
{
    const auto srcComm = sync_stream_test::SeedCommunicator(1, 0, 3, "send_recv_mismatch");
    const auto dstComm = sync_stream_test::SeedCommunicator(2, 1, 3, "send_recv_mismatch");
    const auto idleComm = sync_stream_test::SeedCommunicator(3, 2, 3, "send_recv_mismatch");
    OpDetailTab detail{};
    ASSERT_NO_FATAL_FAILURE(AddPairingCall(srcComm, 0, HCCL_CMD_BROADCAST, 0, detail));
    ASSERT_NO_FATAL_FAILURE(AddPairingCall(dstComm, 1, HCCL_CMD_BROADCAST, 0, detail));
    ASSERT_NO_FATAL_FAILURE(AddPairingCall(idleComm, 2, HCCL_CMD_BROADCAST, 0, detail));
    ASSERT_NO_FATAL_FAILURE(AddPairingCall(srcComm, 0, HCCL_CMD_SEND, 4, detail));
    ASSERT_NO_FATAL_FAILURE(AddPairingCall(srcComm, 0, HCCL_CMD_SEND, 8, detail));
    ASSERT_NO_FATAL_FAILURE(AddPairingCall(dstComm, 1, HCCL_CMD_RECEIVE, 8, detail));
    std::vector<OpExecutionKey> keys;
    EXPECT_EQ(loader_.LoadOpExecutionKeys(keys, true), HCCL_E_PARA); // 缺少第二个接收
    EXPECT_TRUE(keys.empty());
    ASSERT_NO_FATAL_FAILURE(AddPairingCall(dstComm, 1, HCCL_CMD_RECEIVE, 4, detail));
    EXPECT_EQ(loader_.LoadOpExecutionKeys(keys, true), HCCL_E_PARA); // 两端数量相同，但第一对长度不同
    EXPECT_TRUE(keys.empty());
}

TEST_F(SyncStreamBigGraphTest, ChecksReceiveDataFromPairedTaskRecords)
{
    const auto srcComm = sync_stream_test::SeedCommunicator(1, 0, 3, "send_recv_replay");
    const auto dstComm = sync_stream_test::SeedCommunicator(2, 1, 3, "send_recv_replay");
    ASSERT_NE(sync_stream_test::SeedCommunicator(3, 2, 3, "send_recv_replay"), 0U);
    constexpr uint64_t input = 0x100000;
    constexpr uint64_t output = 0x200000;
    OpDetailTab send{};
    OpDetailTab recv{};
    ASSERT_NO_FATAL_FAILURE(AddPairingCall(srcComm, 0, HCCL_CMD_SEND, 4, send, input));
    HcclTaskMetaData copy{};
    copy.taskType = HccLTaskMetaType::MEM_CPY;
    copy.commId = srcComm;
    copy.deviceId = 1;
    copy.rankId = 0;
    copy.streamId = send.streamId;
    copy.taskData.transMem.srcDeviceId = 1;
    copy.taskData.transMem.dstDeviceId = 2;
    copy.taskData.transMem.srcOffset = input;
    copy.taskData.transMem.dstOffset = output;
    copy.taskData.transMem.len = 16;
    OpTaskTab task{};
    ASSERT_NO_FATAL_FAILURE(AddTask(copy, task));

    // 发送端写完远端输出再发通知。接收端通过同一 Notify 等待数据到达，
    // 后续的 SYNC_STREAM 只负责框架收尾，不能单独证明 Receive 执行过。
    HcclTaskMetaData record{};
    record.taskType = HccLTaskMetaType::NOTIFY_RECORD;
    record.commId = srcComm;
    record.deviceId = 1;
    record.rankId = 0;
    record.streamId = send.streamId;
    record.taskData.notify.srcDeviceId = 1;
    record.taskData.notify.dstDeviceId = 2;
    record.taskData.notify.notifyId = 7;
    OpTaskTab recordTask{};
    ASSERT_NO_FATAL_FAILURE(AddTask(record, recordTask));

    ASSERT_NO_FATAL_FAILURE(AddPairingCall(dstComm, 1, HCCL_CMD_RECEIVE, 4, recv, output));
    HcclTaskMetaData wait = record;
    wait.taskType = HccLTaskMetaType::NOTIFY_WAIT;
    wait.commId = dstComm;
    wait.deviceId = 2;
    wait.rankId = 1;
    wait.streamId = recv.streamId;
    OpTaskTab waitTask{};
    ASSERT_NO_FATAL_FAILURE(AddTask(wait, waitTask));

    HcclTaskMetaData sync{};
    sync.taskType = HccLTaskMetaType::SYNC_STREAM;
    sync.commId = dstComm;
    sync.deviceId = 2;
    sync.rankId = 1;
    sync.streamId = recv.streamId;
    task = {};
    ASSERT_NO_FATAL_FAILURE(AddTask(sync, task));

    std::vector<OpExecution> groups;
    ASSERT_EQ(loader_.LoadAllOpExecutions(groups), HCCL_SUCCESS);
    ASSERT_EQ(groups.size(), 1U);
    ASSERT_EQ(groups.front().deviceRecords.size(), 2U);
    const auto& group = groups.front();
    const auto& key = group.key;
    auto& storage = HcclSim::StorageManager::GetInstance();
    storage.Reset();
    storage.BeginOpGroup(key.commName, key.commHash, key.opIter);
    std::vector<CcuChannelTab> channels;
    std::vector<HalfRTTTab> halfRTT;
    std::vector<std::vector<OpTaskTab>> tasks;
    for (const auto& record : group.deviceRecords) {
        auto detail = record.detail;
        ASSERT_EQ(
            storage.LoadHcclVmSynthesisData(
                record.deviceId, detail.commId, key.commName, key.commHash, key.opIter, record.rankId, record.memInfo,
                channels, halfRTT),
            HCCL_SUCCESS);
        OpDetails params{};
        std::memcpy(&params, detail.opDetail.data(), sizeof(params));
        ASSERT_EQ(storage.Trans2CheckerParam(detail, params), HCCL_SUCCESS);
        tasks.push_back(record.tasks);
    }
    ASSERT_EQ(storage.FinalizeOpGroup(), HCCL_SUCCESS);
    ASSERT_EQ(storage.LoadHcclVmTaskMetaData(tasks), HCCL_SUCCESS);
    EXPECT_EQ(HcclSim::GenAndCheckGraphV3(), HCCL_SUCCESS);

    copy.taskData.transMem.len = 8;
    ASSERT_EQ(tasks[0].size(), 2U);
    ASSERT_EQ(tasks[0][0].taskType, static_cast<uint32_t>(HccLTaskMetaType::MEM_CPY));
    ASSERT_EQ(tasks[0][0].optaskMeta.size(), sizeof(copy));
    std::memcpy(tasks[0][0].optaskMeta.data(), &copy, sizeof(copy));
    ASSERT_EQ(storage.LoadHcclVmTaskMetaData(tasks), HCCL_SUCCESS);
    EXPECT_EQ(HcclSim::GenAndCheckGraphV3(), HCCL_E_PARA);
}
} // namespace
