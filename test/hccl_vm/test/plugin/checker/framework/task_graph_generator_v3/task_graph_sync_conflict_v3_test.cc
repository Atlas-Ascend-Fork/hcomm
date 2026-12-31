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

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "task_graph_sync_conflict_v3.h"

namespace HcclSim {
namespace {
    using namespace TaskGraphGeneratorV3;

    class ScopedSyncHighwayMode {
    public:
        ScopedSyncHighwayMode()
        {
            const char* original = std::getenv("CHECKER_SYNC_HIGHWAY_MODE");
            if (original != nullptr) {
                hasOriginal_ = true;
                originalValue_ = original;
            }
        }

        ~ScopedSyncHighwayMode()
        {
            if (hasOriginal_) {
                ::setenv("CHECKER_SYNC_HIGHWAY_MODE", originalValue_.c_str(), 1);
            } else {
                ::unsetenv("CHECKER_SYNC_HIGHWAY_MODE");
            }
        }

    private:
        bool hasOriginal_{false};
        std::string originalValue_;
    };

    class SyncConflictTest : public testing::Test {
    protected:
        template <typename T>
        T* AddNode(std::unique_ptr<T> node)
        {
            T* raw = node.get();
            raw->SetNodeId(static_cast<NodeId>(nodes_.size()));
            nodes_.emplace_back(std::move(node));
            return raw;
        }

        template <typename T>
        T* AddNode(std::unique_ptr<T> node, const TaskPosition& position)
        {
            T* raw = AddNode(std::move(node));
            raw->SetPosition(position);
            return raw;
        }

        static TaskPosition MakeLane(size_t lane)
        {
            TaskPosition position;
            position.deviceId = static_cast<DeviceId>(lane / 4U);
            position.rankId = static_cast<RankId>(lane / 4U);
            position.streamId = static_cast<StreamId>(lane % 4U);
            position.queueId = static_cast<QueueId>(lane);
            position.launchIdx = 0;
            return position;
        }

        static TaskPosition MakeAivPosition(DeviceId deviceId, uint64_t launchIdx, uint32_t blockId = 0)
        {
            TaskPosition position;
            position.deviceId = deviceId;
            position.launchIdx = launchIdx;
            position.blockId = blockId;
            return position;
        }

        TaskStart* AddMainStart()
        {
            auto node = std::make_unique<TaskStart>(BoundaryType::MAIN_GRAPH);
            node->SetNodeId(MAIN_START_NODE_ID);
            TaskStart* raw = node.get();
            nodes_.emplace_back(std::move(node));
            return raw;
        }

        TaskRecordAICPU* AddRecord(uint64_t notifyId)
        {
            AicpuNotify notify;
            notify.recordDeviceId = 0;
            notify.waitDeviceId = 0;
            notify.notifyId = notifyId;
            return AddNode(std::make_unique<TaskRecordAICPU>(notify, ProtocolType::SDMA));
        }

        TaskWaitAICPU* AddWait(uint64_t notifyId)
        {
            AicpuNotify notify;
            notify.recordDeviceId = 0;
            notify.waitDeviceId = 0;
            notify.notifyId = notifyId;
            return AddNode(std::make_unique<TaskWaitAICPU>(notify, ProtocolType::SDMA));
        }

        TaskRecordAICPU* AddRecord(uint64_t notifyId, const TaskPosition& position)
        {
            return AddNode(std::make_unique<TaskRecordAICPU>(MakeAicpuNotify(notifyId), ProtocolType::SDMA), position);
        }

        TaskWaitAICPU* AddWait(uint64_t notifyId, const TaskPosition& position)
        {
            return AddNode(std::make_unique<TaskWaitAICPU>(MakeAicpuNotify(notifyId), ProtocolType::SDMA), position);
        }

        TaskRecordCCU* AddCcuRecord(uint16_t mask)
        {
            CcuNotify notify;
            notify.waitDeviceId = 0;
            notify.dieId = 0;
            notify.ckeId = 1;
            notify.ckeMask = mask;
            return AddNode(std::make_unique<TaskRecordCCU>(notify, ProtocolType::CCU));
        }

        TaskWaitCCU* AddCcuWait(uint16_t mask)
        {
            CcuNotify notify;
            notify.waitDeviceId = 0;
            notify.dieId = 0;
            notify.ckeId = 1;
            notify.ckeMask = mask;
            return AddNode(std::make_unique<TaskWaitCCU>(notify, ProtocolType::CCU));
        }

        static AicpuNotify MakeAicpuNotify(uint64_t notifyId)
        {
            AicpuNotify notify;
            notify.recordDeviceId = 0;
            notify.waitDeviceId = 0;
            notify.notifyId = notifyId;
            return notify;
        }

        static AivPipeEvent MakeEvent(int32_t eventId, uint32_t srcPipe = 3, uint32_t dstPipe = 4)
        {
            return {srcPipe, dstPipe, eventId};
        }

        static AivFlagSync MakeFlag(uint64_t commInfoOffset, DeviceId flagOwnerDevice = 0, int32_t value = 0)
        {
            return {flagOwnerDevice, commInfoOffset, value};
        }

        static void AddEdge(TaskNode* parent, TaskNode* child)
        {
            ASSERT_NE(parent, nullptr);
            ASSERT_NE(child, nullptr);
            ASSERT_TRUE(parent->AddChild(child));
            ASSERT_TRUE(child->AddParent(parent));
        }

        std::vector<std::unique_ptr<TaskNode>> nodes_;
    };

    TEST_F(SyncConflictTest, SinglePairBucketIsSkippedAndOriginalGraphIsUnchanged)
    {
        TaskStart* start = AddMainStart();
        TaskRecordAICPU* post = AddRecord(1);
        TaskWaitAICPU* wait = AddWait(1);
        AddEdge(start, post);
        AddEdge(post, wait);

        const std::vector<TaskNode*> originalChildren = post->GetChildren();
        const std::vector<TaskNode*> originalParents = wait->GetParents();
        SyncConflictCheckStats stats;
        EXPECT_EQ(CheckSyncResourceConflict(start, &stats), HCCL_SUCCESS);
        EXPECT_EQ(stats.resourceBucketCount, 1U);
        EXPECT_EQ(stats.pairCount, 1U);
        EXPECT_EQ(stats.checkedBucketCount, 0U);
        EXPECT_EQ(stats.conflictCount, 0U);
        EXPECT_EQ(post->GetChildren(), originalChildren);
        EXPECT_EQ(wait->GetParents(), originalParents);
    }

    TEST_F(SyncConflictTest, RuntimeEventOrdersNotifyReuseWithoutSplittingEventWait)
    {
        // Event 和 Notify 故意使用相同编号。Event 连接两轮 Notify，只提供先后关系。
        auto* start = AddMainStart();
        auto* post1 = AddRecord(7);
        auto* wait1 = AddWait(7);
        auto* record = AddNode(std::make_unique<TaskEvent>(TaskType::RECORD, 1, 7, 1));
        auto* wait = AddNode(std::make_unique<TaskEvent>(TaskType::WAIT, 1, 7, 1));
        auto* post2 = AddRecord(7);
        auto* wait2 = AddWait(7);
        AddEdge(start, post1);
        AddEdge(post1, wait1);
        AddEdge(wait1, record);
        AddEdge(record, wait);
        AddEdge(wait, post2);
        AddEdge(post2, wait2);

        SyncConflictCheckStats stats;
        ASSERT_EQ(CheckSyncResourceConflict(start, &stats), HCCL_SUCCESS);
        EXPECT_EQ(stats.resourceBucketCount, 1U);
        EXPECT_EQ(stats.pairCount, 2U);
        EXPECT_EQ(stats.checkedBucketCount, 1U);
        EXPECT_EQ(stats.conflictCount, 0U);
        // 只有两个 Notify Wait 各自拆为两个节点，Event Wait 仍为一个节点。
        EXPECT_EQ(stats.copiedNodeCount, stats.originalNodeCount + 2);
        EXPECT_FALSE(IsNotifyEdge(post1, wait));
        EXPECT_FALSE(IsNotifyEdge(record, wait2));
    }

    TEST_F(SyncConflictTest, NullStartIsRejected)
    {
        SyncConflictCheckStats stats;
        EXPECT_EQ(CheckSyncResourceConflict(nullptr, &stats), HCCL_E_PTR);
        EXPECT_EQ(stats.originalNodeCount, 0U);
        EXPECT_EQ(stats.conflictCount, 0U);
    }

    TEST_F(SyncConflictTest, NullStatsArgumentIsAllowed)
    {
        TaskStart* start = AddMainStart();
        TaskRecordAICPU* post = AddRecord(1);
        TaskWaitAICPU* wait = AddWait(1);
        AddEdge(start, post);
        AddEdge(post, wait);

        EXPECT_EQ(CheckSyncResourceConflict(start), HCCL_SUCCESS);
    }

    TEST_F(SyncConflictTest, NullNotifyResourceIsIgnored)
    {
        TaskStart* start = AddMainStart();
        TaskRecordAICPU* post
            = AddNode(std::make_unique<TaskRecordAICPU>(MakeAicpuNotify(INVALID_NOTIFY_ID), ProtocolType::SDMA));
        TaskWaitAICPU* wait
            = AddNode(std::make_unique<TaskWaitAICPU>(MakeAicpuNotify(INVALID_NOTIFY_ID), ProtocolType::SDMA));
        AddEdge(start, post);
        AddEdge(post, wait);

        SyncConflictCheckStats stats;
        EXPECT_EQ(CheckSyncResourceConflict(start, &stats), HCCL_SUCCESS);
        EXPECT_EQ(stats.resourceBucketCount, 0U);
        EXPECT_EQ(stats.pairCount, 0U);
        EXPECT_EQ(stats.checkedBucketCount, 0U);
    }

    TEST_F(SyncConflictTest, DifferentAicpuResourcesAreCheckedIndependently)
    {
        TaskStart* start = AddMainStart();
        TaskRecordAICPU* post1 = AddRecord(1);
        TaskWaitAICPU* wait1 = AddWait(1);
        TaskRecordAICPU* post2 = AddRecord(2);
        TaskWaitAICPU* wait2 = AddWait(2);
        AddEdge(start, post1);
        AddEdge(post1, wait1);
        AddEdge(start, post2);
        AddEdge(post2, wait2);

        SyncConflictCheckStats stats;
        EXPECT_EQ(CheckSyncResourceConflict(start, &stats), HCCL_SUCCESS);
        EXPECT_EQ(stats.resourceBucketCount, 2U);
        EXPECT_EQ(stats.pairCount, 2U);
        EXPECT_EQ(stats.checkedBucketCount, 0U);
        EXPECT_EQ(stats.conflictCount, 0U);
    }

    TEST_F(SyncConflictTest, FewerPostsThanWaitsIsRejectedBeforePeerCheck)
    {
        TaskStart* start = AddMainStart();
        TaskRecordAICPU* post = AddRecord(1);
        TaskWaitAICPU* wait1 = AddWait(1);
        TaskWaitAICPU* wait2 = AddWait(1);
        AddEdge(start, post);
        AddEdge(post, wait1);
        AddEdge(post, wait2);

        SyncConflictCheckStats stats;
        EXPECT_NE(CheckSyncResourceConflict(start, &stats), HCCL_SUCCESS);
        EXPECT_EQ(stats.resourceBucketCount, 1U);
        EXPECT_EQ(stats.pairCount, 2U);
        EXPECT_EQ(stats.checkedBucketCount, 1U);
        EXPECT_EQ(stats.conflictCount, 1U);
    }

    TEST_F(SyncConflictTest, CycleInCopiedSyncGraphIsRejected)
    {
        TaskStart* start = AddMainStart();
        TaskRecordAICPU* post = AddRecord(1);
        TaskWaitAICPU* wait = AddWait(1);
        AddEdge(start, post);
        AddEdge(post, wait);
        AddEdge(wait, post);

        EXPECT_NE(CheckSyncResourceConflict(start), HCCL_SUCCESS);
    }

    TEST_F(SyncConflictTest, OrderedReuseReachesNextPostAndStartWait)
    {
        TaskStart* start = AddMainStart();
        TaskRecordAICPU* post1 = AddRecord(1);
        TaskWaitAICPU* wait1 = AddWait(1);
        TaskRecordAICPU* post2 = AddRecord(1);
        TaskNode* order2 = AddNode(std::make_unique<TaskEnd>(BoundaryType::MAIN_GRAPH));
        TaskWaitAICPU* wait2 = AddWait(1);
        AddEdge(start, post1);
        AddEdge(post1, wait1);
        AddEdge(wait1, post2);
        AddEdge(wait1, order2);
        AddEdge(post2, order2);
        AddEdge(post2, wait2);
        AddEdge(order2, wait2);

        SyncConflictCheckStats stats;
        EXPECT_EQ(CheckSyncResourceConflict(start, &stats), HCCL_SUCCESS);
        EXPECT_EQ(stats.pairCount, 2U);
        EXPECT_EQ(stats.checkedBucketCount, 1U);
        EXPECT_EQ(stats.conflictCount, 0U);
    }

    TEST_F(SyncConflictTest, MissingReceiveWaitToNextPostIsRejected)
    {
        TaskStart* start = AddMainStart();
        TaskRecordAICPU* post1 = AddRecord(1);
        TaskWaitAICPU* wait1 = AddWait(1);
        TaskRecordAICPU* post2 = AddRecord(1);
        TaskWaitAICPU* wait2 = AddWait(1);
        AddEdge(start, post1);
        AddEdge(post1, wait1);
        AddEdge(start, post2);
        AddEdge(post2, wait2);

        SyncConflictCheckStats stats;
        EXPECT_NE(CheckSyncResourceConflict(start, &stats), HCCL_SUCCESS);
        EXPECT_EQ(stats.checkedBucketCount, 1U);
        EXPECT_EQ(stats.conflictCount, 1U);
    }

    TEST_F(SyncConflictTest, MissingReceiveWaitToNextStartWaitIsRejected)
    {
        TaskStart* start = AddMainStart();
        TaskRecordAICPU* post1 = AddRecord(1);
        TaskWaitAICPU* wait1 = AddWait(1);
        TaskRecordAICPU* post2 = AddRecord(1);
        TaskNode* unrelatedOrder = AddNode(std::make_unique<TaskEnd>(BoundaryType::MAIN_GRAPH));
        TaskWaitAICPU* wait2 = AddWait(1);
        AddEdge(start, post1);
        AddEdge(post1, wait1);
        AddEdge(wait1, post2);
        AddEdge(start, unrelatedOrder);
        AddEdge(post2, wait2);
        AddEdge(unrelatedOrder, wait2);

        TaskPosition waitLane;
        waitLane.rankId = 0;
        waitLane.streamId = 0;
        waitLane.queueId = 0;
        wait2->SetPosition(waitLane);
        unrelatedOrder->SetPosition(waitLane);

        TaskPosition syncLane;
        syncLane.rankId = 1;
        syncLane.streamId = 1;
        syncLane.queueId = 1;
        post2->SetPosition(syncLane);

        SyncConflictCheckStats stats;
        EXPECT_NE(CheckSyncResourceConflict(start, &stats), HCCL_SUCCESS);
        EXPECT_EQ(stats.checkedBucketCount, 1U);
        EXPECT_EQ(stats.conflictCount, 1U);
    }

    TEST_F(SyncConflictTest, PairedPostOnSameLaneAlsoReachesNextStartWait)
    {
        TaskStart* start = AddMainStart();
        TaskRecordAICPU* post1 = AddRecord(1);
        TaskWaitAICPU* wait1 = AddWait(1);
        TaskRecordAICPU* post2 = AddRecord(1);
        TaskNode* unrelatedOrder = AddNode(std::make_unique<TaskEnd>(BoundaryType::MAIN_GRAPH));
        TaskWaitAICPU* wait2 = AddWait(1);
        AddEdge(start, post1);
        AddEdge(post1, wait1);
        AddEdge(wait1, post2);
        AddEdge(start, unrelatedOrder);
        AddEdge(post2, wait2);
        AddEdge(unrelatedOrder, wait2);

        TaskPosition waitLane;
        waitLane.rankId = 0;
        waitLane.streamId = 0;
        waitLane.queueId = 0;
        post2->SetPosition(waitLane);
        wait2->SetPosition(waitLane);

        TaskPosition unrelatedLane;
        unrelatedLane.rankId = 1;
        unrelatedLane.streamId = 1;
        unrelatedLane.queueId = 1;
        unrelatedOrder->SetPosition(unrelatedLane);

        SyncConflictCheckStats stats;
        EXPECT_EQ(CheckSyncResourceConflict(start, &stats), HCCL_SUCCESS);
        EXPECT_EQ(stats.checkedBucketCount, 1U);
        EXPECT_EQ(stats.conflictCount, 0U);
    }

    TEST_F(SyncConflictTest, StartWaitLaneMatchRequiresDeviceStreamLaunchAndQueue)
    {
        const TaskPosition waitLane = MakeLane(0);
        const auto checkLane = [&](const TaskPosition& syncLane, bool expectConflict) {
            TaskStart* start = AddMainStart();
            TaskRecordAICPU* post1 = AddRecord(1);
            TaskWaitAICPU* wait1 = AddWait(1);
            TaskRecordAICPU* post2 = AddRecord(1, syncLane);
            TaskNode* unrelatedOrder = AddNode(std::make_unique<TaskEnd>(BoundaryType::MAIN_GRAPH), waitLane);
            TaskWaitAICPU* wait2 = AddWait(1, waitLane);
            AddEdge(start, post1);
            AddEdge(post1, wait1);
            AddEdge(wait1, post2);
            AddEdge(start, unrelatedOrder);
            AddEdge(post2, wait2);
            AddEdge(unrelatedOrder, wait2);

            SyncConflictCheckStats stats;
            EXPECT_EQ(CheckSyncResourceConflict(start, &stats), expectConflict ? HCCL_E_INTERNAL : HCCL_SUCCESS);
            EXPECT_EQ(stats.checkedBucketCount, 1U);
            EXPECT_EQ(stats.conflictCount, expectConflict ? 1U : 0U);
        };

        // 通信域内的 rank 可以变化，设备、流、launch 和队列共同决定是否有流内顺序。
        auto lane = waitLane;
        ++lane.rankId;
        checkLane(lane, false);
        lane = waitLane;
        ++lane.deviceId;
        checkLane(lane, true);
        lane = waitLane;
        ++lane.streamId;
        checkLane(lane, true);
        lane = waitLane;
        ++lane.launchIdx;
        checkLane(lane, true);
        lane = waitLane;
        ++lane.queueId;
        checkLane(lane, true);
    }

    TEST_F(SyncConflictTest, OnePostToMultipleWaitsIsRejected)
    {
        TaskStart* start = AddMainStart();
        TaskRecordAICPU* post = AddRecord(1);
        TaskWaitAICPU* wait1 = AddWait(1);
        TaskWaitAICPU* wait2 = AddWait(1);
        AddEdge(start, post);
        AddEdge(post, wait1);
        AddEdge(post, wait2);

        SyncConflictCheckStats stats;
        EXPECT_NE(CheckSyncResourceConflict(start, &stats), HCCL_SUCCESS);
        EXPECT_EQ(stats.checkedBucketCount, 1U);
        EXPECT_EQ(stats.conflictCount, 1U);
    }

    TEST_F(SyncConflictTest, MultiplePostsToOneWaitIsRejected)
    {
        TaskStart* start = AddMainStart();
        TaskRecordAICPU* post1 = AddRecord(1);
        TaskRecordAICPU* post2 = AddRecord(1);
        TaskWaitAICPU* wait = AddWait(1);
        AddEdge(start, post1);
        AddEdge(start, post2);
        AddEdge(post1, wait);
        AddEdge(post2, wait);

        SyncConflictCheckStats stats;
        EXPECT_NE(CheckSyncResourceConflict(start, &stats), HCCL_SUCCESS);
        EXPECT_EQ(stats.checkedBucketCount, 1U);
        EXPECT_EQ(stats.conflictCount, 1U);
    }

    TEST_F(SyncConflictTest, ResidualPostBeforeFirstPairIsRejected)
    {
        TaskStart* start = AddMainStart();
        TaskRecordAICPU* residualPost = AddRecord(1);
        TaskRecordAICPU* pairedPost = AddRecord(1);
        TaskWaitAICPU* wait = AddWait(1);
        AddEdge(start, residualPost);
        AddEdge(start, pairedPost);
        AddEdge(pairedPost, wait);

        SyncConflictCheckStats stats;
        EXPECT_NE(CheckSyncResourceConflict(start, &stats), HCCL_SUCCESS);
        EXPECT_EQ(stats.pairCount, 2U);
        EXPECT_EQ(stats.checkedBucketCount, 1U);
        EXPECT_EQ(stats.conflictCount, 1U);
    }

    TEST_F(SyncConflictTest, ResidualPostNotOrderedAfterReceiveWaitIsRejected)
    {
        TaskStart* start = AddMainStart();
        TaskRecordAICPU* pairedPost = AddRecord(1);
        TaskWaitAICPU* wait = AddWait(1);
        TaskRecordAICPU* residualPost = AddRecord(1);
        AddEdge(start, pairedPost);
        AddEdge(pairedPost, wait);
        AddEdge(start, residualPost);

        SyncConflictCheckStats stats;
        EXPECT_NE(CheckSyncResourceConflict(start, &stats), HCCL_SUCCESS);
        EXPECT_EQ(stats.pairCount, 2U);
        EXPECT_EQ(stats.checkedBucketCount, 1U);
        EXPECT_EQ(stats.conflictCount, 1U);
    }

    TEST_F(SyncConflictTest, MultipleResidualPostsAfterReceiveWaitAreAllowed)
    {
        TaskStart* start = AddMainStart();
        TaskRecordAICPU* pairedPost = AddRecord(1);
        TaskWaitAICPU* wait = AddWait(1);
        TaskRecordAICPU* residualPost1 = AddRecord(1);
        TaskRecordAICPU* residualPost2 = AddRecord(1);
        AddEdge(start, pairedPost);
        AddEdge(pairedPost, wait);
        AddEdge(wait, residualPost1);
        AddEdge(residualPost1, residualPost2);

        SyncConflictCheckStats stats;
        EXPECT_EQ(CheckSyncResourceConflict(start, &stats), HCCL_SUCCESS);
        EXPECT_EQ(stats.pairCount, 3U);
        EXPECT_EQ(stats.checkedBucketCount, 1U);
        EXPECT_EQ(stats.conflictCount, 0U);
    }

    TEST_F(SyncConflictTest, CcuMaskBitsUseIndependentResourceBuckets)
    {
        TaskStart* start = AddMainStart();
        TaskRecordCCU* post = AddCcuRecord(0x3);
        TaskWaitCCU* wait = AddCcuWait(0x3);
        AddEdge(start, post);
        AddEdge(post, wait);

        SyncConflictCheckStats stats;
        EXPECT_EQ(CheckSyncResourceConflict(start, &stats), HCCL_SUCCESS);
        EXPECT_EQ(stats.resourceBucketCount, 2U);
        EXPECT_EQ(stats.pairCount, 2U);
        EXPECT_EQ(stats.checkedBucketCount, 0U);
    }

    TEST_F(SyncConflictTest, CcuMultiplePostsToOneWaitIsRejected)
    {
        TaskStart* start = AddMainStart();
        TaskRecordCCU* post1 = AddCcuRecord(0x1);
        TaskRecordCCU* post2 = AddCcuRecord(0x1);
        TaskWaitCCU* wait = AddCcuWait(0x1);
        AddEdge(start, post1);
        AddEdge(start, post2);
        AddEdge(post1, wait);
        AddEdge(post2, wait);

        SyncConflictCheckStats stats;
        EXPECT_NE(CheckSyncResourceConflict(start, &stats), HCCL_SUCCESS);
        EXPECT_EQ(stats.resourceBucketCount, 1U);
        EXPECT_EQ(stats.pairCount, 2U);
        EXPECT_EQ(stats.checkedBucketCount, 1U);
        EXPECT_EQ(stats.conflictCount, 1U);
    }

    TEST_F(SyncConflictTest, CcuOnePostToMultipleWaitsIsRejected)
    {
        TaskStart* start = AddMainStart();
        TaskRecordCCU* post = AddCcuRecord(0x1);
        TaskWaitCCU* wait1 = AddCcuWait(0x1);
        TaskWaitCCU* wait2 = AddCcuWait(0x1);
        AddEdge(start, post);
        AddEdge(post, wait1);
        AddEdge(post, wait2);

        SyncConflictCheckStats stats;
        EXPECT_NE(CheckSyncResourceConflict(start, &stats), HCCL_SUCCESS);
        EXPECT_EQ(stats.resourceBucketCount, 1U);
        EXPECT_EQ(stats.pairCount, 2U);
        EXPECT_EQ(stats.checkedBucketCount, 1U);
        EXPECT_EQ(stats.conflictCount, 1U);
    }

    TEST_F(SyncConflictTest, CcuOrderedReuseAcrossMultiplePairsIsAllowed)
    {
        TaskStart* start = AddMainStart();
        const TaskPosition lane = MakeLane(0);
        TaskRecordCCU* post1 = AddNode(
            std::make_unique<TaskRecordCCU>(CcuNotify{INVALID_CHANNEL_ID, 0, 0, 0, 1, 1}, ProtocolType::CCU), lane);
        TaskWaitCCU* wait1 = AddNode(
            std::make_unique<TaskWaitCCU>(CcuNotify{INVALID_CHANNEL_ID, 0, 0, 0, 1, 1}, ProtocolType::CCU), lane);
        TaskRecordCCU* post2 = AddNode(
            std::make_unique<TaskRecordCCU>(CcuNotify{INVALID_CHANNEL_ID, 0, 0, 0, 1, 1}, ProtocolType::CCU), lane);
        TaskWaitCCU* wait2 = AddNode(
            std::make_unique<TaskWaitCCU>(CcuNotify{INVALID_CHANNEL_ID, 0, 0, 0, 1, 1}, ProtocolType::CCU), lane);
        AddEdge(start, post1);
        AddEdge(post1, wait1);
        AddEdge(wait1, post2);
        AddEdge(post2, wait2);

        SyncConflictCheckStats stats;
        EXPECT_EQ(CheckSyncResourceConflict(start, &stats), HCCL_SUCCESS);
        EXPECT_EQ(stats.resourceBucketCount, 1U);
        EXPECT_EQ(stats.pairCount, 2U);
        EXPECT_EQ(stats.checkedBucketCount, 1U);
        EXPECT_EQ(stats.conflictCount, 0U);
    }

    TEST_F(SyncConflictTest, CcuResourceFieldsCreateIndependentBuckets)
    {
        auto makeNotify = [](DeviceId waitDeviceId, uint32_t dieId, uint16_t ckeId) {
            CcuNotify notify;
            notify.waitDeviceId = waitDeviceId;
            notify.dieId = dieId;
            notify.ckeId = ckeId;
            notify.ckeMask = 0x1;
            return notify;
        };

        TaskStart* start = AddMainStart();
        const TaskPosition lane = MakeLane(0);
        const std::vector<CcuNotify> resources{
            makeNotify(0, 0, 1),
            makeNotify(1, 0, 1),
            makeNotify(0, 1, 1),
            makeNotify(0, 0, 2),
        };
        for (const CcuNotify& notify : resources) {
            TaskRecordCCU* post = AddNode(std::make_unique<TaskRecordCCU>(notify, ProtocolType::CCU), lane);
            TaskWaitCCU* wait = AddNode(std::make_unique<TaskWaitCCU>(notify, ProtocolType::CCU), lane);
            AddEdge(start, post);
            AddEdge(post, wait);
        }

        SyncConflictCheckStats stats;
        EXPECT_EQ(CheckSyncResourceConflict(start, &stats), HCCL_SUCCESS);
        EXPECT_EQ(stats.resourceBucketCount, resources.size());
        EXPECT_EQ(stats.pairCount, resources.size());
        EXPECT_EQ(stats.checkedBucketCount, 0U);
        EXPECT_EQ(stats.conflictCount, 0U);
    }

    TEST_F(SyncConflictTest, CcuZeroMaskIsIgnored)
    {
        TaskStart* start = AddMainStart();
        TaskRecordCCU* post = AddCcuRecord(0x0);
        TaskWaitCCU* wait = AddCcuWait(0x0);
        AddEdge(start, post);
        AddEdge(post, wait);

        SyncConflictCheckStats stats;
        EXPECT_EQ(CheckSyncResourceConflict(start, &stats), HCCL_SUCCESS);
        EXPECT_EQ(stats.resourceBucketCount, 0U);
        EXPECT_EQ(stats.pairCount, 0U);
        EXPECT_EQ(stats.checkedBucketCount, 0U);
    }

    TEST_F(SyncConflictTest, AivEventAndFlagResourcesAreDistinct)
    {
        TaskStart* start = AddMainStart();
        AivPipeEvent event;
        event.srcPipe = 3;
        event.dstPipe = 4;
        event.eventId = 5;
        TaskAivSetFlag* setFlag = AddNode(std::make_unique<TaskAivSetFlag>(event));
        TaskAivWaitFlag* waitFlag = AddNode(std::make_unique<TaskAivWaitFlag>(event));

        AivFlagSync flag;
        flag.flagOwnerDevice = 0;
        flag.commInfoOffset = 0x100;
        TaskAivSendFlag* sendFlag = AddNode(std::make_unique<TaskAivSendFlag>(flag));
        TaskAivRecvFlag* recvFlag = AddNode(std::make_unique<TaskAivRecvFlag>(flag));

        AddEdge(start, setFlag);
        AddEdge(setFlag, waitFlag);
        AddEdge(start, sendFlag);
        AddEdge(sendFlag, recvFlag);

        SyncConflictCheckStats stats;
        EXPECT_EQ(CheckSyncResourceConflict(start, &stats), HCCL_SUCCESS);
        EXPECT_EQ(stats.resourceBucketCount, 2U);
        EXPECT_EQ(stats.pairCount, 2U);
        EXPECT_EQ(stats.checkedBucketCount, 1U);
    }

    TEST_F(SyncConflictTest, AivEventMultiplePostsToOneWaitIsRejected)
    {
        TaskStart* start = AddMainStart();
        const AivPipeEvent event = MakeEvent(7);
        TaskAivSetFlag* set1 = AddNode(std::make_unique<TaskAivSetFlag>(event));
        TaskAivSetFlag* set2 = AddNode(std::make_unique<TaskAivSetFlag>(event));
        TaskAivWaitFlag* wait = AddNode(std::make_unique<TaskAivWaitFlag>(event));
        AddEdge(start, set1);
        AddEdge(start, set2);
        AddEdge(set1, wait);
        AddEdge(set2, wait);

        SyncConflictCheckStats stats;
        EXPECT_NE(CheckSyncResourceConflict(start, &stats), HCCL_SUCCESS);
        EXPECT_EQ(stats.resourceBucketCount, 1U);
        EXPECT_EQ(stats.pairCount, 2U);
        EXPECT_EQ(stats.checkedBucketCount, 1U);
        EXPECT_EQ(stats.conflictCount, 1U);
    }

    TEST_F(SyncConflictTest, AivEventOnePostToMultipleWaitsIsRejected)
    {
        TaskStart* start = AddMainStart();
        const AivPipeEvent event = MakeEvent(7);
        TaskAivSetFlag* setFlag = AddNode(std::make_unique<TaskAivSetFlag>(event));
        TaskAivWaitFlag* wait1 = AddNode(std::make_unique<TaskAivWaitFlag>(event));
        TaskAivWaitFlag* wait2 = AddNode(std::make_unique<TaskAivWaitFlag>(event));
        AddEdge(start, setFlag);
        AddEdge(setFlag, wait1);
        AddEdge(setFlag, wait2);

        SyncConflictCheckStats stats;
        EXPECT_NE(CheckSyncResourceConflict(start, &stats), HCCL_SUCCESS);
        EXPECT_EQ(stats.resourceBucketCount, 1U);
        EXPECT_EQ(stats.pairCount, 2U);
        EXPECT_EQ(stats.checkedBucketCount, 1U);
        EXPECT_EQ(stats.conflictCount, 1U);
    }

    TEST_F(SyncConflictTest, AivEventOrderedReuseAcrossMultiplePairsIsAllowed)
    {
        TaskStart* start = AddMainStart();
        const AivPipeEvent event = MakeEvent(7);
        const TaskPosition lane = MakeLane(1);
        TaskAivSetFlag* set1 = AddNode(std::make_unique<TaskAivSetFlag>(event), lane);
        TaskAivWaitFlag* wait1 = AddNode(std::make_unique<TaskAivWaitFlag>(event), lane);
        TaskAivSetFlag* set2 = AddNode(std::make_unique<TaskAivSetFlag>(event), lane);
        TaskAivWaitFlag* wait2 = AddNode(std::make_unique<TaskAivWaitFlag>(event), lane);
        AddEdge(start, set1);
        AddEdge(set1, wait1);
        AddEdge(wait1, set2);
        AddEdge(set2, wait2);

        SyncConflictCheckStats stats;
        EXPECT_EQ(CheckSyncResourceConflict(start, &stats), HCCL_SUCCESS);
        EXPECT_EQ(stats.resourceBucketCount, 1U);
        EXPECT_EQ(stats.pairCount, 2U);
        EXPECT_EQ(stats.checkedBucketCount, 1U);
        EXPECT_EQ(stats.conflictCount, 0U);
    }

    TEST_F(SyncConflictTest, AivEventWaitWithoutMatchingPostIsRejected)
    {
        TaskStart* start = AddMainStart();
        TaskAivSetFlag* set = AddNode(std::make_unique<TaskAivSetFlag>(MakeEvent(1)));
        TaskAivWaitFlag* wait = AddNode(std::make_unique<TaskAivWaitFlag>(MakeEvent(2)));
        AddEdge(start, set);
        AddEdge(set, wait);

        SyncConflictCheckStats stats;
        EXPECT_NE(CheckSyncResourceConflict(start, &stats), HCCL_SUCCESS);
        EXPECT_EQ(stats.resourceBucketCount, 2U);
        EXPECT_EQ(stats.pairCount, 1U);
        EXPECT_EQ(stats.checkedBucketCount, 1U);
        EXPECT_EQ(stats.conflictCount, 1U);
    }

    TEST_F(SyncConflictTest, AivEventFieldsCreateIndependentBuckets)
    {
        // Event 只保存流水线方向和编号，设备、launch 和 block 来自两个端点各自的位置。
        const std::vector<std::pair<TaskPosition, AivPipeEvent>> resources{
            {MakeAivPosition(0, 1, 2), MakeEvent(1)},       {MakeAivPosition(1, 1, 2), MakeEvent(1)},
            {MakeAivPosition(0, 2, 2), MakeEvent(1)},       {MakeAivPosition(0, 1, 3), MakeEvent(1)},
            {MakeAivPosition(0, 1, 2), MakeEvent(1, 4, 4)}, {MakeAivPosition(0, 1, 2), MakeEvent(1, 3, 5)},
            {MakeAivPosition(0, 1, 2), MakeEvent(2)},
        };

        TaskStart* start = AddMainStart();
        for (const auto& [position, event] : resources) {
            TaskAivSetFlag* setFlag = AddNode(std::make_unique<TaskAivSetFlag>(event), position);
            TaskAivWaitFlag* waitFlag = AddNode(std::make_unique<TaskAivWaitFlag>(event), position);
            AddEdge(start, setFlag);
            AddEdge(setFlag, waitFlag);
        }

        SyncConflictCheckStats stats;
        EXPECT_EQ(CheckSyncResourceConflict(start, &stats), HCCL_SUCCESS);
        EXPECT_EQ(stats.resourceBucketCount, resources.size());
        EXPECT_EQ(stats.pairCount, resources.size());
        EXPECT_EQ(stats.checkedBucketCount, 0U);
        EXPECT_EQ(stats.conflictCount, 0U);
    }

    TEST_F(SyncConflictTest, AivFlagMultiplePostsToOneWaitIsRejected)
    {
        TaskStart* start = AddMainStart();
        const AivFlagSync flag = MakeFlag(0x200);
        TaskAivSendFlag* send1 = AddNode(std::make_unique<TaskAivSendFlag>(flag));
        TaskAivSendFlag* send2 = AddNode(std::make_unique<TaskAivSendFlag>(flag));
        TaskAivRecvFlag* recv = AddNode(std::make_unique<TaskAivRecvFlag>(flag));
        AddEdge(start, send1);
        AddEdge(start, send2);
        AddEdge(send1, recv);
        AddEdge(send2, recv);

        SyncConflictCheckStats stats;
        EXPECT_NE(CheckSyncResourceConflict(start, &stats), HCCL_SUCCESS);
        EXPECT_EQ(stats.resourceBucketCount, 1U);
        EXPECT_EQ(stats.pairCount, 2U);
        EXPECT_EQ(stats.checkedBucketCount, 1U);
        EXPECT_EQ(stats.conflictCount, 1U);
    }

    TEST_F(SyncConflictTest, AivFlagOnePostToMultipleWaitsIsAllowed)
    {
        TaskStart* start = AddMainStart();
        const AivFlagSync flag = MakeFlag(0x200);
        TaskAivSendFlag* send = AddNode(std::make_unique<TaskAivSendFlag>(flag));
        TaskAivRecvFlag* recv1 = AddNode(std::make_unique<TaskAivRecvFlag>(flag));
        TaskAivRecvFlag* recv2 = AddNode(std::make_unique<TaskAivRecvFlag>(flag));
        AddEdge(start, send);
        AddEdge(send, recv1);
        AddEdge(send, recv2);

        SyncConflictCheckStats stats;
        EXPECT_EQ(CheckSyncResourceConflict(start, &stats), HCCL_SUCCESS);
        EXPECT_EQ(stats.resourceBucketCount, 1U);
        EXPECT_EQ(stats.pairCount, 2U);
        EXPECT_EQ(stats.checkedBucketCount, 1U);
        EXPECT_EQ(stats.conflictCount, 0U);
    }

    TEST_F(SyncConflictTest, AivFlagOrderedReuseAcrossMultiplePairsIsAllowed)
    {
        TaskStart* start = AddMainStart();
        const AivFlagSync flag = MakeFlag(0x200);
        const TaskPosition lane = MakeLane(2);
        TaskAivSendFlag* send1 = AddNode(std::make_unique<TaskAivSendFlag>(flag), lane);
        TaskAivRecvFlag* recv1 = AddNode(std::make_unique<TaskAivRecvFlag>(flag), lane);
        TaskAivSendFlag* send2 = AddNode(std::make_unique<TaskAivSendFlag>(flag), lane);
        TaskAivRecvFlag* recv2 = AddNode(std::make_unique<TaskAivRecvFlag>(flag), lane);
        AddEdge(start, send1);
        AddEdge(send1, recv1);
        AddEdge(recv1, send2);
        AddEdge(send2, recv2);

        SyncConflictCheckStats stats;
        EXPECT_EQ(CheckSyncResourceConflict(start, &stats), HCCL_SUCCESS);
        EXPECT_EQ(stats.resourceBucketCount, 1U);
        EXPECT_EQ(stats.pairCount, 2U);
        EXPECT_EQ(stats.checkedBucketCount, 1U);
        EXPECT_EQ(stats.conflictCount, 0U);
    }

    TEST_F(SyncConflictTest, AivFlagFieldsCreateIndependentBuckets)
    {
        // 多通信域修复后，非 SendRecv 的 flag cell 键取 commHash+opIter（launchIdx 不再参与键值）。
        auto makePosition = [](uint64_t commHash, uint32_t opIter) {
            TaskPosition position;
            position.deviceId = 0;
            position.launchIdx = 1;
            position.commHash = commHash;
            position.opIter = opIter;
            return position;
        };
        const std::vector<std::pair<TaskPosition, AivFlagSync>> resources{
            {makePosition(0x10, 1), MakeFlag(0x100, 0)}, {makePosition(0x10, 1), MakeFlag(0x100, 1)},
            {makePosition(0x20, 1), MakeFlag(0x100, 0)}, {makePosition(0x10, 2), MakeFlag(0x100, 0)},
            {makePosition(0x10, 1), MakeFlag(0x200, 0)},
        };

        TaskStart* start = AddMainStart();
        for (const auto& [position, flag] : resources) {
            TaskAivSendFlag* sendFlag = AddNode(std::make_unique<TaskAivSendFlag>(flag), position);
            TaskAivRecvFlag* recvFlag = AddNode(std::make_unique<TaskAivRecvFlag>(flag), position);
            AddEdge(start, sendFlag);
            AddEdge(sendFlag, recvFlag);
        }

        SyncConflictCheckStats stats;
        EXPECT_EQ(CheckSyncResourceConflict(start, &stats), HCCL_SUCCESS);
        EXPECT_EQ(stats.resourceBucketCount, resources.size());
        EXPECT_EQ(stats.pairCount, resources.size());
        EXPECT_EQ(stats.checkedBucketCount, resources.size());
        EXPECT_EQ(stats.conflictCount, 0U);
    }

    TEST_F(SyncConflictTest, AivSendRecvFlagsPairByCommAndOpIterAcrossDifferentLaunches)
    {
        TaskStart* start = AddMainStart();
        const auto flag = MakeFlag(0x100, 1);
        // 两端的本地 launch 不同。相同通信域、同一轮次应配对，换轮次或通信域则独立检查。
        for (const auto& [comm, iter] : std::vector<std::pair<uint64_t, uint32_t>>{{7, 1}, {7, 2}, {8, 1}}) {
            auto send = MakeAivPosition(0, 10);
            send.isAivSendRecv = true;
            send.commHash = comm;
            send.opIter = iter;
            auto recv = send;
            recv.deviceId = 1;
            recv.launchIdx = 20;
            auto* post = AddNode(std::make_unique<TaskAivSendFlag>(flag), send);
            auto* wait = AddNode(std::make_unique<TaskAivRecvFlag>(flag), recv);
            AddEdge(start, post);
            AddEdge(post, wait);
        }
        SyncConflictCheckStats stats;
        ASSERT_EQ(CheckSyncResourceConflict(start, &stats), HCCL_SUCCESS);
        EXPECT_EQ(stats.resourceBucketCount, 3U);
        EXPECT_EQ(stats.pairCount, 3U);
        EXPECT_EQ(stats.conflictCount, 0U);
    }

    TEST_F(SyncConflictTest, AivFlagValuesCreateIndependentBuckets)
    {
        TaskStart* start = AddMainStart();
        const AivFlagSync flagValue1 = MakeFlag(0xa000, 0, 1);
        const AivFlagSync flagValue2 = MakeFlag(0xa000, 0, 2);
        TaskAivSendFlag* send1 = AddNode(std::make_unique<TaskAivSendFlag>(flagValue1));
        TaskAivRecvFlag* recv1 = AddNode(std::make_unique<TaskAivRecvFlag>(flagValue1));
        TaskAivSendFlag* send2 = AddNode(std::make_unique<TaskAivSendFlag>(flagValue2));
        TaskAivRecvFlag* recv2 = AddNode(std::make_unique<TaskAivRecvFlag>(flagValue2));
        AddEdge(start, send1);
        AddEdge(send1, recv1);
        AddEdge(start, send2);
        AddEdge(recv1, send2);
        AddEdge(send2, recv2);

        SyncConflictCheckStats stats;
        EXPECT_EQ(CheckSyncResourceConflict(start, &stats), HCCL_SUCCESS);
        EXPECT_EQ(stats.resourceBucketCount, 2U);
        EXPECT_EQ(stats.pairCount, 2U);
        EXPECT_EQ(stats.checkedBucketCount, 2U);
        EXPECT_EQ(stats.conflictCount, 0U);
    }

    TEST_F(SyncConflictTest, AivFlagDifferentValuesAllowConcurrentReceives)
    {
        TaskStart* start = AddMainStart();
        const AivFlagSync firstFlag = MakeFlag(0xa000, 0, 1);
        const AivFlagSync secondFlag = MakeFlag(0xa000, 0, 2);
        const TaskPosition producerLane = MakeLane(3);
        const TaskPosition firstReceiveLane = MakeLane(3);
        const TaskPosition secondReceiveLane = MakeLane(0);

        TaskAivSendFlag* send1 = AddNode(std::make_unique<TaskAivSendFlag>(firstFlag), producerLane);
        TaskAivRecvFlag* recv1 = AddNode(std::make_unique<TaskAivRecvFlag>(firstFlag), firstReceiveLane);
        TaskAivSendFlag* send2 = AddNode(std::make_unique<TaskAivSendFlag>(secondFlag), producerLane);
        TaskAivRecvFlag* recv2 = AddNode(std::make_unique<TaskAivRecvFlag>(secondFlag), secondReceiveLane);
        AddEdge(start, send1);
        AddEdge(send1, recv1);
        AddEdge(recv1, send2);
        AddEdge(send2, recv2);

        SyncConflictCheckStats stats;
        EXPECT_EQ(CheckSyncResourceConflict(start, &stats), HCCL_SUCCESS);
        EXPECT_EQ(stats.resourceBucketCount, 2U);
        EXPECT_EQ(stats.pairCount, 2U);
        EXPECT_EQ(stats.checkedBucketCount, 2U);
        EXPECT_EQ(stats.conflictCount, 0U);
    }

    TEST_F(SyncConflictTest, AivFlagDifferentValuesStillRequireProducerOrdering)
    {
        TaskStart* start = AddMainStart();
        const AivFlagSync firstFlag = MakeFlag(0xa000, 0, 1);
        const AivFlagSync secondFlag = MakeFlag(0xa000, 0, 2);
        const TaskPosition firstLane = MakeLane(3);
        const TaskPosition secondReceiveLane = MakeLane(0);

        TaskAivSendFlag* send1 = AddNode(std::make_unique<TaskAivSendFlag>(firstFlag), firstLane);
        TaskAivRecvFlag* recv1 = AddNode(std::make_unique<TaskAivRecvFlag>(firstFlag), firstLane);
        TaskAivSendFlag* send2 = AddNode(std::make_unique<TaskAivSendFlag>(secondFlag), firstLane);
        TaskAivRecvFlag* recv2 = AddNode(std::make_unique<TaskAivRecvFlag>(secondFlag), secondReceiveLane);
        AddEdge(start, send1);
        AddEdge(send1, recv1);
        AddEdge(start, send2);
        AddEdge(send2, recv2);

        SyncConflictCheckStats stats;
        EXPECT_NE(CheckSyncResourceConflict(start, &stats), HCCL_SUCCESS);
        EXPECT_EQ(stats.resourceBucketCount, 2U);
        EXPECT_EQ(stats.pairCount, 2U);
        EXPECT_EQ(stats.checkedBucketCount, 2U);
        EXPECT_EQ(stats.conflictCount, 1U);
    }

    TEST_F(SyncConflictTest, AivFlagFanOutGroupsRequireAllPreviousReceivesToReachNextGroup)
    {
        TaskStart* start = AddMainStart();
        const AivFlagSync flag = MakeFlag(0xa000, 0, 7);
        const TaskPosition lane = MakeLane(0);
        TaskAivSendFlag* send1 = AddNode(std::make_unique<TaskAivSendFlag>(flag), lane);
        TaskAivRecvFlag* recv1 = AddNode(std::make_unique<TaskAivRecvFlag>(flag), lane);
        TaskAivRecvFlag* recv2 = AddNode(std::make_unique<TaskAivRecvFlag>(flag), lane);
        TaskAivSendFlag* send2 = AddNode(std::make_unique<TaskAivSendFlag>(flag), lane);
        TaskAivRecvFlag* recv3 = AddNode(std::make_unique<TaskAivRecvFlag>(flag), lane);
        TaskAivRecvFlag* recv4 = AddNode(std::make_unique<TaskAivRecvFlag>(flag), lane);
        AddEdge(start, send1);
        AddEdge(send1, recv1);
        AddEdge(send1, recv2);
        AddEdge(recv1, send2);
        AddEdge(recv2, send2);
        AddEdge(send2, recv3);
        AddEdge(send2, recv4);

        SyncConflictCheckStats stats;
        EXPECT_EQ(CheckSyncResourceConflict(start, &stats), HCCL_SUCCESS);
        EXPECT_EQ(stats.resourceBucketCount, 1U);
        EXPECT_EQ(stats.pairCount, 4U);
        EXPECT_EQ(stats.checkedBucketCount, 1U);
        EXPECT_EQ(stats.conflictCount, 0U);
    }

    TEST_F(SyncConflictTest, AivFlagFanOutGroupsRejectMissingPreviousReceiveOrdering)
    {
        auto makeVirtualQueue = [](QueueId queueId) {
            TaskPosition position;
            position.deviceId = 0;
            position.streamId = INVALID_STREAM_ID;
            position.launchIdx = 1;
            position.queueId = queueId;
            return position;
        };
        TaskStart* start = AddMainStart();
        const AivFlagSync flag = MakeFlag(0xa000, 0, 7);
        TaskAivSendFlag* send1 = AddNode(std::make_unique<TaskAivSendFlag>(flag), makeVirtualQueue(0));
        TaskAivRecvFlag* recv1 = AddNode(std::make_unique<TaskAivRecvFlag>(flag), makeVirtualQueue(0));
        TaskAivRecvFlag* recv2 = AddNode(std::make_unique<TaskAivRecvFlag>(flag), makeVirtualQueue(1));
        TaskAivSendFlag* send2 = AddNode(std::make_unique<TaskAivSendFlag>(flag), makeVirtualQueue(2));
        TaskAivRecvFlag* recv3 = AddNode(std::make_unique<TaskAivRecvFlag>(flag), makeVirtualQueue(2));
        TaskAivRecvFlag* recv4 = AddNode(std::make_unique<TaskAivRecvFlag>(flag), makeVirtualQueue(3));
        TaskEnd* order = AddNode(std::make_unique<TaskEnd>(BoundaryType::MAIN_GRAPH));
        AddEdge(start, send1);
        AddEdge(send1, recv1);
        AddEdge(send1, recv2);
        AddEdge(recv1, send2);
        AddEdge(start, order);
        AddEdge(order, send2);
        AddEdge(send2, recv3);
        AddEdge(send2, recv4);

        // recv1->send2 先由虚拟 FIFO 快路证明，recv2->send2 必须由 DFS 判为不可达并报冲突。
        ScopedSyncHighwayMode modeGuard;
        ASSERT_EQ(::setenv("CHECKER_SYNC_HIGHWAY_MODE", "0", 1), 0);
        SyncConflictCheckStats reference;
        const HcclResult referenceRet = CheckSyncResourceConflict(start, &reference);
        ASSERT_EQ(::setenv("CHECKER_SYNC_HIGHWAY_MODE", "2", 1), 0);
        SyncConflictCheckStats optimized;
        const HcclResult optimizedRet = CheckSyncResourceConflict(start, &optimized);
        EXPECT_NE(referenceRet, HCCL_SUCCESS);
        EXPECT_EQ(optimizedRet, referenceRet);
        EXPECT_EQ(optimized.resourceBucketCount, 1U);
        EXPECT_EQ(optimized.pairCount, 4U);
        EXPECT_EQ(optimized.checkedBucketCount, 1U);
        EXPECT_EQ(optimized.conflictCount, 1U);
        EXPECT_EQ(optimized.transferIndexQueryCount, 2U);
        EXPECT_EQ(optimized.transferIndexHitCount, 1U);
        EXPECT_EQ(optimized.transferIndexFallbackCount, 1U);
        EXPECT_EQ(optimized.transferIndexAuditCount, 1U);
        EXPECT_EQ(optimized.transferIndexMismatchCount, 0U);
    }

    TEST_F(SyncConflictTest, UnmatchedAivPostIsRejected)
    {
        TaskStart* start = AddMainStart();
        AivPipeEvent event;
        event.srcPipe = 3;
        event.dstPipe = 4;
        event.eventId = 5;
        TaskAivSetFlag* firstSet = AddNode(std::make_unique<TaskAivSetFlag>(event));
        TaskAivSetFlag* unmatchedSet = AddNode(std::make_unique<TaskAivSetFlag>(event));
        TaskAivWaitFlag* wait = AddNode(std::make_unique<TaskAivWaitFlag>(event));
        AddEdge(start, firstSet);
        AddEdge(firstSet, unmatchedSet);
        AddEdge(firstSet, wait);

        SyncConflictCheckStats stats;
        EXPECT_NE(CheckSyncResourceConflict(start, &stats), HCCL_SUCCESS);
        EXPECT_EQ(stats.resourceBucketCount, 1U);
        EXPECT_EQ(stats.pairCount, 2U);
        EXPECT_EQ(stats.checkedBucketCount, 1U);
        EXPECT_EQ(stats.conflictCount, 1U);
    }

    TEST_F(SyncConflictTest, SingleUnmatchedAivPostIsAllowed)
    {
        TaskStart* start = AddMainStart();
        AivPipeEvent event;
        event.srcPipe = 3;
        event.dstPipe = 4;
        TaskAivSetFlag* setFlag = AddNode(std::make_unique<TaskAivSetFlag>(event));
        AddEdge(start, setFlag);

        SyncConflictCheckStats stats;
        EXPECT_EQ(CheckSyncResourceConflict(start, &stats), HCCL_SUCCESS);
        EXPECT_EQ(stats.resourceBucketCount, 1U);
        EXPECT_EQ(stats.pairCount, 1U);
        EXPECT_EQ(stats.checkedBucketCount, 0U);
        EXPECT_EQ(stats.conflictCount, 0U);
    }

    TEST_F(SyncConflictTest, MultipleUnmatchedAivPostsAreNotPeerConflict)
    {
        TaskStart* start = AddMainStart();
        AivPipeEvent event;
        event.srcPipe = 3;
        event.dstPipe = 4;
        TaskAivSetFlag* firstSet = AddNode(std::make_unique<TaskAivSetFlag>(event));
        TaskAivSetFlag* secondSet = AddNode(std::make_unique<TaskAivSetFlag>(event));
        AddEdge(start, firstSet);
        AddEdge(firstSet, secondSet);

        SyncConflictCheckStats stats;
        EXPECT_EQ(CheckSyncResourceConflict(start, &stats), HCCL_SUCCESS);
        EXPECT_EQ(stats.resourceBucketCount, 1U);
        EXPECT_EQ(stats.pairCount, 2U);
        EXPECT_EQ(stats.checkedBucketCount, 0U);
        EXPECT_EQ(stats.conflictCount, 0U);
    }

    TEST_F(SyncConflictTest, UnmatchedAivPostAfterWaitIsAllowed)
    {
        TaskStart* start = AddMainStart();
        AivPipeEvent event;
        event.srcPipe = 3;
        event.dstPipe = 4;
        TaskAivSetFlag* firstSet = AddNode(std::make_unique<TaskAivSetFlag>(event));
        TaskAivWaitFlag* wait = AddNode(std::make_unique<TaskAivWaitFlag>(event));
        TaskAivSetFlag* unmatchedSet = AddNode(std::make_unique<TaskAivSetFlag>(event));
        TaskAivSetFlag* secondUnmatchedSet = AddNode(std::make_unique<TaskAivSetFlag>(event));
        AddEdge(start, firstSet);
        AddEdge(firstSet, wait);
        AddEdge(wait, unmatchedSet);
        AddEdge(unmatchedSet, secondUnmatchedSet);

        SyncConflictCheckStats stats;
        EXPECT_EQ(CheckSyncResourceConflict(start, &stats), HCCL_SUCCESS);
        EXPECT_EQ(stats.resourceBucketCount, 1U);
        EXPECT_EQ(stats.pairCount, 3U);
        EXPECT_EQ(stats.checkedBucketCount, 1U);
        EXPECT_EQ(stats.conflictCount, 0U);
    }

    TEST_F(SyncConflictTest, CrossStreamTransferIndexKeepsEarliestReachablePosition)
    {
        // 索引要求 deviceId/streamId 有效，这里单独构造带 deviceId 的通道，
        // 不改动其他用例共用的 MakePosition/MakeLane 语义。
        auto makeStream = [](uint32_t lane) {
            TaskPosition position;
            position.deviceId = lane;
            position.streamId = lane;
            position.queueId = lane;
            return position;
        };

        TaskStart* start = AddMainStart();
        TaskRecordAICPU* post1 = AddRecord(1, makeStream(0));
        TaskWaitAICPU* wait1 = AddWait(1, makeStream(0));
        TaskNode* bridge = AddNode(std::make_unique<TaskEnd>(BoundaryType::MAIN_GRAPH), makeStream(1));
        TaskNode* early = AddNode(std::make_unique<TaskEnd>(BoundaryType::MAIN_GRAPH), makeStream(2));
        TaskNode* late = AddNode(std::make_unique<TaskEnd>(BoundaryType::MAIN_GRAPH), makeStream(2));
        TaskRecordAICPU* post2 = AddRecord(1, makeStream(3));
        TaskWaitAICPU* wait2 = AddWait(1, makeStream(3));
        AddEdge(start, post1);
        AddEdge(post1, wait1);
        AddEdge(wait1, bridge);
        AddEdge(wait1, late);
        AddEdge(bridge, early);
        // early->late 使通道 2 成为已验证的顺序链；late 本身到不了 post2，
        // 因此只有“先记下 late 的较晚位置、再回退采用 early 的较早位置”才能证明可达。
        AddEdge(early, late);
        AddEdge(early, post2);
        AddEdge(post2, wait2);

        SyncConflictCheckStats stats;
        EXPECT_EQ(CheckSyncResourceConflict(start, &stats), HCCL_SUCCESS);
        EXPECT_EQ(stats.checkedBucketCount, 1U);
        EXPECT_EQ(stats.conflictCount, 0U);
        EXPECT_EQ(stats.transferIndexHitCount, 2U);
    }

    TEST_F(SyncConflictTest, LargeMultiLaneGraphWithOrderedReuseIsAccepted)
    {
        TaskStart* start = AddMainStart();
        constexpr size_t laneCount = 4U;
        constexpr size_t roundCount = 10U;
        std::vector<TaskNode*> tails(laneCount, start);

        for (size_t round = 0; round < roundCount; ++round) {
            TaskNode* barrier = AddNode(std::make_unique<TaskEnd>(BoundaryType::MAIN_GRAPH));
            if (round == 0U) {
                AddEdge(start, barrier);
            } else {
                for (TaskNode* tail : tails) {
                    AddEdge(tail, barrier);
                }
            }

            for (size_t lane = 0; lane < laneCount; ++lane) {
                const TaskPosition position = MakeLane(lane);
                TaskRecordAICPU* post = AddRecord(static_cast<uint32_t>(lane + 1U), position);
                TaskWaitAICPU* wait = AddWait(static_cast<uint32_t>(lane + 1U), position);
                AddEdge(barrier, post);
                AddEdge(post, wait);
                tails[lane] = wait;
            }
        }

        SyncConflictCheckStats stats;
        EXPECT_EQ(CheckSyncResourceConflict(start, &stats), HCCL_SUCCESS);
        EXPECT_EQ(stats.originalNodeCount, 91U);
        EXPECT_EQ(stats.copiedNodeCount, 131U);
        EXPECT_EQ(stats.resourceBucketCount, laneCount);
        EXPECT_EQ(stats.pairCount, laneCount * roundCount);
        EXPECT_EQ(stats.checkedBucketCount, laneCount);
        EXPECT_EQ(stats.conflictCount, 0U);
    }

    TEST_F(SyncConflictTest, LargeMultiLaneGraphWithOneBrokenDependencyIsRejected)
    {
        TaskStart* start = AddMainStart();
        constexpr size_t laneCount = 4U;
        constexpr size_t roundCount = 10U;
        constexpr size_t brokenRound = 5U;
        constexpr size_t brokenLane = 0U;
        std::vector<TaskNode*> tails(laneCount, start);

        for (size_t round = 0; round < roundCount; ++round) {
            TaskNode* barrier = AddNode(std::make_unique<TaskEnd>(BoundaryType::MAIN_GRAPH));
            if (round == 0U) {
                AddEdge(start, barrier);
            } else {
                for (size_t lane = 0; lane < laneCount; ++lane) {
                    if (round == brokenRound && lane == brokenLane) {
                        continue;
                    }
                    AddEdge(tails[lane], barrier);
                }
            }

            for (size_t lane = 0; lane < laneCount; ++lane) {
                const TaskPosition position = MakeLane(lane);
                TaskRecordAICPU* post = AddRecord(static_cast<uint32_t>(lane + 1U), position);
                TaskWaitAICPU* wait = AddWait(static_cast<uint32_t>(lane + 1U), position);
                AddEdge(barrier, post);
                AddEdge(post, wait);
                tails[lane] = wait;
            }
        }

        SyncConflictCheckStats stats;
        EXPECT_NE(CheckSyncResourceConflict(start, &stats), HCCL_SUCCESS);
        EXPECT_EQ(stats.originalNodeCount, 91U);
        EXPECT_EQ(stats.copiedNodeCount, 131U);
        EXPECT_EQ(stats.resourceBucketCount, laneCount);
        EXPECT_EQ(stats.pairCount, laneCount * roundCount);
        EXPECT_EQ(stats.checkedBucketCount, 1U);
        EXPECT_EQ(stats.conflictCount, 1U);
    }

    TEST_F(SyncConflictTest, SameStreamIndexWorksWithoutCrossStreamEdges)
    {
        TaskPosition position;
        position.deviceId = 0;
        position.streamId = 7;
        position.launchIdx = 1;
        position.queueId = 9;
        TaskStart* start = AddMainStart();
        TaskRecordAICPU* post0 = AddRecord(1, position);
        TaskWaitAICPU* wait0 = AddWait(1, position);
        TaskRecordAICPU* post1 = AddRecord(1, position);
        TaskWaitAICPU* wait1 = AddWait(1, position);
        AddEdge(start, post0);
        AddEdge(post0, wait0);
        AddEdge(wait0, post1);
        AddEdge(post1, wait1);

        SyncConflictCheckStats stats;
        EXPECT_EQ(CheckSyncResourceConflict(start, &stats), HCCL_SUCCESS);
        EXPECT_EQ(stats.conflictCount, 0U);
        EXPECT_EQ(stats.transferIndexHitCount, 2U);
    }

    TEST_F(SyncConflictTest, AivVirtualQueuesAccelerateFanOutWithVerifiedChains)
    {
        auto makeVirtualQueue = [](QueueId queueId) {
            TaskPosition position;
            position.deviceId = 0;
            position.streamId = INVALID_STREAM_ID;
            position.launchIdx = 1;
            position.queueId = queueId;
            return position;
        };
        const AivFlagSync flag = MakeFlag(0xa000, 0, 7);
        TaskStart* start = AddMainStart();
        TaskAivSendFlag* send1 = AddNode(std::make_unique<TaskAivSendFlag>(flag), makeVirtualQueue(0));
        TaskAivRecvFlag* recv1 = AddNode(std::make_unique<TaskAivRecvFlag>(flag), makeVirtualQueue(0));
        TaskAivRecvFlag* recv2 = AddNode(std::make_unique<TaskAivRecvFlag>(flag), makeVirtualQueue(1));
        TaskAivSendFlag* send2 = AddNode(std::make_unique<TaskAivSendFlag>(flag), makeVirtualQueue(2));
        TaskAivRecvFlag* recv3 = AddNode(std::make_unique<TaskAivRecvFlag>(flag), makeVirtualQueue(2));
        TaskNode* unlock4 = AddNode(std::make_unique<TaskEnd>(BoundaryType::MAIN_GRAPH), makeVirtualQueue(3));
        TaskAivRecvFlag* recv4 = AddNode(std::make_unique<TaskAivRecvFlag>(flag), makeVirtualQueue(3));
        AddEdge(start, send1);
        AddEdge(send1, recv1);
        AddEdge(send1, recv2);
        AddEdge(recv1, send2);
        AddEdge(recv2, send2);
        AddEdge(recv1, unlock4);
        AddEdge(recv2, unlock4);
        AddEdge(unlock4, recv4);
        AddEdge(send2, recv3);
        AddEdge(send2, recv4);

        ScopedSyncHighwayMode modeGuard;
        ASSERT_EQ(::setenv("CHECKER_SYNC_HIGHWAY_MODE", "2", 1), 0);
        SyncConflictCheckStats stats;
        const HcclResult ret = CheckSyncResourceConflict(start, &stats);
        EXPECT_EQ(ret, HCCL_SUCCESS);
        EXPECT_EQ(stats.conflictCount, 0U);
        EXPECT_GT(stats.transferIndexHitCount, 0U);
        EXPECT_EQ(stats.transferIndexAuditCount, stats.transferIndexHitCount);
        EXPECT_EQ(stats.transferIndexMismatchCount, 0U);
    }

    TEST_F(SyncConflictTest, BrokenStreamChainFallsBackToDfsWithoutLosingPath)
    {
        const TaskPosition lane = MakeLane(0);
        TaskStart* start = AddMainStart();
        TaskRecordAICPU* post1 = AddRecord(1, lane);
        TaskWaitAICPU* wait1 = AddWait(1, lane);
        TaskNode* middle = AddNode(std::make_unique<TaskEnd>(BoundaryType::MAIN_GRAPH), lane);
        TaskRecordAICPU* post2 = AddRecord(1, lane);
        TaskWaitAICPU* wait2 = AddWait(1, lane);
        TaskNode* unindexedBridge = AddNode(std::make_unique<TaskEnd>(BoundaryType::MAIN_GRAPH));
        AddEdge(start, post1);
        AddEdge(post1, wait1);
        AddEdge(wait1, unindexedBridge);
        AddEdge(start, unindexedBridge);
        AddEdge(unindexedBridge, middle);
        AddEdge(middle, post2);
        AddEdge(post2, wait2);

        // wait1 -> middle 没有直接边，整条流退出索引；真实路径经无位置 bridge 仍存在。
        SyncConflictCheckStats stats;
        EXPECT_EQ(CheckSyncResourceConflict(start, &stats), HCCL_SUCCESS);
        EXPECT_EQ(stats.conflictCount, 0U);
        EXPECT_EQ(stats.transferIndexQueryCount, 2U);
        EXPECT_EQ(stats.transferIndexHitCount, 0U);
        EXPECT_EQ(stats.transferIndexFallbackCount, 2U);
    }

    TEST_F(SyncConflictTest, AivBrokenVirtualQueueFallsBackToDfsWithoutLosingPath)
    {
        TaskPosition lane;
        lane.deviceId = 0;
        lane.streamId = INVALID_STREAM_ID;
        lane.launchIdx = 1;
        lane.queueId = 7;
        const AivFlagSync flag = MakeFlag(0xa000, 0, 7);
        TaskStart* start = AddMainStart();
        TaskAivSendFlag* send1 = AddNode(std::make_unique<TaskAivSendFlag>(flag), lane);
        TaskAivRecvFlag* recv1 = AddNode(std::make_unique<TaskAivRecvFlag>(flag), lane);
        TaskNode* middle = AddNode(std::make_unique<TaskEnd>(BoundaryType::MAIN_GRAPH), lane);
        TaskAivSendFlag* send2 = AddNode(std::make_unique<TaskAivSendFlag>(flag), lane);
        TaskAivRecvFlag* recv2 = AddNode(std::make_unique<TaskAivRecvFlag>(flag), lane);
        TaskNode* unindexedBridge = AddNode(std::make_unique<TaskEnd>(BoundaryType::MAIN_GRAPH));
        AddEdge(start, send1);
        AddEdge(send1, recv1);
        AddEdge(recv1, unindexedBridge);
        AddEdge(start, unindexedBridge);
        AddEdge(unindexedBridge, middle);
        AddEdge(middle, send2);
        AddEdge(send2, recv2);

        SyncConflictCheckStats stats;
        EXPECT_EQ(CheckSyncResourceConflict(start, &stats), HCCL_SUCCESS);
        EXPECT_EQ(stats.conflictCount, 0U);
        EXPECT_EQ(stats.transferIndexQueryCount, 2U);
        EXPECT_EQ(stats.transferIndexHitCount, 0U);
        EXPECT_EQ(stats.transferIndexFallbackCount, 2U);
    }

    TEST_F(SyncConflictTest, AivUnmatchedProducerUsesVerifiedVirtualQueue)
    {
        TaskPosition lane;
        lane.deviceId = 0;
        lane.streamId = INVALID_STREAM_ID;
        lane.launchIdx = 1;
        lane.queueId = 7;
        const AivFlagSync flag = MakeFlag(0xa000, 0, 7);
        TaskStart* start = AddMainStart();
        TaskAivSendFlag* send1 = AddNode(std::make_unique<TaskAivSendFlag>(flag), lane);
        TaskAivRecvFlag* recv1 = AddNode(std::make_unique<TaskAivRecvFlag>(flag), lane);
        TaskAivSendFlag* unmatched = AddNode(std::make_unique<TaskAivSendFlag>(flag), lane);
        AddEdge(start, send1);
        AddEdge(send1, recv1);
        AddEdge(recv1, unmatched);

        ScopedSyncHighwayMode modeGuard;
        ASSERT_EQ(::setenv("CHECKER_SYNC_HIGHWAY_MODE", "2", 1), 0);
        SyncConflictCheckStats stats;
        const HcclResult ret = CheckSyncResourceConflict(start, &stats);
        EXPECT_EQ(ret, HCCL_SUCCESS);
        EXPECT_EQ(stats.pairCount, 2U);
        EXPECT_EQ(stats.conflictCount, 0U);
        EXPECT_EQ(stats.transferIndexQueryCount, 1U);
        EXPECT_EQ(stats.transferIndexHitCount, 1U);
        EXPECT_EQ(stats.transferIndexAuditCount, 1U);
        EXPECT_EQ(stats.transferIndexMismatchCount, 0U);
    }

    TEST_F(SyncConflictTest, TransferIndexScanBudgetHasExactBoundaryAndDfsFallback)
    {
        constexpr size_t maxScanCount = 16384U;
        for (size_t scenario = 0; scenario < 2U; ++scenario) {
            nodes_.clear();
            const bool exactBoundaryHit = scenario == 0U;
            const size_t noiseCount = exactBoundaryHit ? maxScanCount - 1U : maxScanCount + 1U;
            TaskPosition sourceLane;
            sourceLane.deviceId = 0;
            sourceLane.streamId = 0;
            sourceLane.queueId = 0;
            sourceLane.launchIdx = 0;
            TaskPosition targetLane = sourceLane;
            targetLane.streamId = static_cast<StreamId>(maxScanCount + 3U);
            targetLane.queueId = static_cast<QueueId>(maxScanCount + 3U);

            TaskStart* start = AddMainStart();
            TaskRecordAICPU* post1 = AddRecord(1, sourceLane);
            TaskWaitAICPU* wait1 = AddWait(1, sourceLane);
            AddEdge(start, post1);
            AddEdge(post1, wait1);
            for (size_t index = 0; index < noiseCount; ++index) {
                TaskPosition noiseLane = sourceLane;
                noiseLane.streamId = static_cast<StreamId>(index + 2U);
                noiseLane.queueId = static_cast<QueueId>(index + 2U);
                TaskNode* noise = AddNode(std::make_unique<TaskEnd>(BoundaryType::MAIN_GRAPH), noiseLane);
                AddEdge(wait1, noise);
            }

            TaskNode* unindexedBridge = nullptr;
            if (!exactBoundaryHit) {
                unindexedBridge = AddNode(std::make_unique<TaskEnd>(BoundaryType::MAIN_GRAPH));
                AddEdge(wait1, unindexedBridge);
            }
            TaskRecordAICPU* post2 = AddRecord(1, targetLane);
            TaskWaitAICPU* wait2 = AddWait(1, targetLane);
            if (exactBoundaryHit) {
                // 目标流最后登记，因此第 16384 次扫描才命中，验证预算边界不是 16383。
                AddEdge(wait1, post2);
            } else {
                // 快路耗尽预算后，DFS 经无位置 bridge 找回两条真实路径。
                AddEdge(unindexedBridge, post2);
            }
            AddEdge(post2, wait2);

            SyncConflictCheckStats stats;
            EXPECT_EQ(CheckSyncResourceConflict(start, &stats), HCCL_SUCCESS) << "scenario=" << scenario;
            EXPECT_EQ(stats.conflictCount, 0U) << "scenario=" << scenario;
            EXPECT_EQ(stats.transferIndexQueryCount, 2U) << "scenario=" << scenario;
            if (exactBoundaryHit) {
                EXPECT_EQ(stats.transferIndexHitCount, 2U);
                EXPECT_EQ(stats.transferIndexFallbackCount, 0U);
                EXPECT_EQ(stats.transferIndexBudgetFallbackCount, 0U);
            } else {
                EXPECT_EQ(stats.transferIndexHitCount, 0U);
                EXPECT_EQ(stats.transferIndexFallbackCount, 2U);
                EXPECT_EQ(stats.transferIndexBudgetFallbackCount, 2U);
            }
        }
    }

    TEST_F(SyncConflictTest, RandomDagOptimizedResultMatchesReferenceDfs)
    {
        // 最终轻量实现的端到端逐查询差分：mode=0 关闭索引，mode=2 对每个快路 TRUE 再跑原 DFS。
        // 每轮资源按 lane 独立，避免配对计数冲突掩盖可达性差异；随机断链和跨流边
        // 同时覆盖多打一、一打多、快路命中及回退。原图在两次检查中保持只读。
        auto makeIndexedLane = [](size_t lane) {
            TaskPosition position;
            position.deviceId = static_cast<DeviceId>(lane / 4U);
            position.streamId = static_cast<StreamId>(lane % 4U);
            position.queueId = static_cast<QueueId>(lane);
            position.launchIdx = 0;
            return position;
        };

        size_t totalPairCount = 0;
        size_t totalQueryCount = 0;
        size_t totalIndexHits = 0;
        size_t totalFallbackCount = 0;
        size_t totalAuditCount = 0;
        size_t successRunCount = 0;
        size_t conflictRunCount = 0;
        constexpr uint32_t seedCount = 1024U;
        for (uint32_t seed = 1U; seed <= seedCount; ++seed) {
            nodes_.clear();
            std::mt19937 rng(seed);
            std::uniform_int_distribution<int> dropDist(0, 99);
            std::uniform_int_distribution<size_t> laneDist(0, 5U);
            TaskStart* start = AddMainStart();
            constexpr size_t laneCount = 6U;
            constexpr size_t roundCount = 8U;
            std::vector<TaskNode*> tails(laneCount, start);

            for (size_t round = 0; round < roundCount; ++round) {
                for (size_t lane = 0; lane < laneCount; ++lane) {
                    const TaskPosition position = makeIndexedLane(lane);
                    TaskRecordAICPU* post = AddRecord(static_cast<uint32_t>(lane + 1U), position);
                    TaskWaitAICPU* wait = AddWait(static_cast<uint32_t>(lane + 1U), position);
                    AddEdge(start, post); // 保证所有节点从 mainStart 可达，但不证明上一轮已完成
                    const bool forcedConflict = seed == 2U && round == 1U && lane == 0U;
                    if (round > 0U && (seed == 1U || dropDist(rng) >= 12) && !forcedConflict) {
                        AddEdge(tails[lane], post);
                    }
                    if (round > 0U && !forcedConflict && dropDist(rng) < 35) {
                        const size_t other = laneDist(rng);
                        if (other != lane) {
                            AddEdge(tails[other], post);
                        }
                    }
                    AddEdge(post, wait);
                    tails[lane] = wait;
                }
            }

            ScopedSyncHighwayMode modeGuard;
            ASSERT_EQ(::setenv("CHECKER_SYNC_HIGHWAY_MODE", "0", 1), 0);
            SyncConflictCheckStats reference;
            const HcclResult referenceRet = CheckSyncResourceConflict(start, &reference);
            ASSERT_EQ(::setenv("CHECKER_SYNC_HIGHWAY_MODE", "2", 1), 0);
            SyncConflictCheckStats optimized;
            const HcclResult optimizedRet = CheckSyncResourceConflict(start, &optimized);

            EXPECT_EQ(optimizedRet, referenceRet) << "seed=" << seed;
            EXPECT_EQ(optimized.conflictCount, reference.conflictCount) << "seed=" << seed;
            EXPECT_EQ(optimized.originalNodeCount, reference.originalNodeCount) << "seed=" << seed;
            EXPECT_EQ(optimized.copiedNodeCount, reference.copiedNodeCount) << "seed=" << seed;
            EXPECT_EQ(optimized.resourceBucketCount, reference.resourceBucketCount) << "seed=" << seed;
            EXPECT_EQ(optimized.pairCount, reference.pairCount) << "seed=" << seed;
            EXPECT_EQ(optimized.checkedBucketCount, reference.checkedBucketCount) << "seed=" << seed;
            EXPECT_EQ(optimized.transferIndexQueryCount, reference.transferIndexQueryCount) << "seed=" << seed;
            EXPECT_EQ(optimized.transferIndexMismatchCount, 0U) << "seed=" << seed;
            EXPECT_EQ(optimized.transferIndexAuditCount, optimized.transferIndexHitCount) << "seed=" << seed;
            EXPECT_EQ(reference.transferIndexHitCount, 0U) << "seed=" << seed;
            EXPECT_EQ(reference.transferIndexFallbackCount, reference.transferIndexQueryCount) << "seed=" << seed;
            if (referenceRet == HCCL_SUCCESS) {
                ++successRunCount;
            } else {
                ++conflictRunCount;
            }
            totalPairCount += optimized.pairCount;
            totalQueryCount += optimized.transferIndexQueryCount;
            totalIndexHits += optimized.transferIndexHitCount;
            totalFallbackCount += optimized.transferIndexFallbackCount;
            totalAuditCount += optimized.transferIndexAuditCount;
            if (HasFailure()) {
                break;
            }
        }
        EXPECT_GT(totalPairCount, 1000U);
        EXPECT_EQ(totalQueryCount, totalIndexHits + totalFallbackCount);
        EXPECT_GT(totalQueryCount, 1000U);
        EXPECT_GT(totalIndexHits, 0U); // 防止差分因全部回退而失去优化路径覆盖
        EXPECT_GT(totalFallbackCount, 0U);
        EXPECT_EQ(totalAuditCount, totalIndexHits); // 每个快路 TRUE 都已用原 DFS 复核
        EXPECT_GT(successRunCount, 0U);
        EXPECT_GT(conflictRunCount, 0U);
        std::cout << "Random DAG differential: seeds=" << seedCount << ", queries=" << totalQueryCount
                  << ", auditedHits=" << totalAuditCount << ", dfsFallbacks=" << totalFallbackCount << ", mismatches=0"
                  << std::endl;
    }

    // =====================================================================
    // A4a 裁判网：钉死 CopiedGraph 三张节点查找表（normalNodes/startWaitNodes/
    // receiveWaitNodes）从 pointer-keyed hash map 改 NodeId 直索引数组之前的
    // 可观测行为。改造后须原样通过，证明容器交换零语义变化。
    // =====================================================================

    // 拷贝图形状精确钉住（SinglePair 形状，手工推导）：
    // 原始 3 节点；wait 拆为 START_WAIT + RECEIVE_WAIT（多 1 份拷贝），共 4 个拷贝节点。
    // 边：start→post(1) + post→startWait(1，isSameQueue) + post→receiveWait(1，isSyncParent)
    //     + startWait→receiveWait 内部边(1) = 4 条拷贝边。
    TEST_F(SyncConflictTest, CopiedGraphShapeForSinglePairIsExact)
    {
        TaskStart* start = AddMainStart();
        TaskRecordAICPU* post = AddRecord(1);
        TaskWaitAICPU* wait = AddWait(1);
        AddEdge(start, post);
        AddEdge(post, wait);

        SyncConflictCheckStats stats;
        ASSERT_EQ(CheckSyncResourceConflict(start, &stats), HCCL_SUCCESS);
        EXPECT_EQ(stats.originalNodeCount, 3U);
        EXPECT_EQ(stats.copiedNodeCount, 4U);
        EXPECT_EQ(stats.copiedEdgeCount, 4U);
        EXPECT_EQ(stats.resourceBucketCount, 1U);
        EXPECT_EQ(stats.pairCount, 1U);
        EXPECT_EQ(stats.conflictCount, 0U);
    }

    // 稀疏 NodeId（大空洞 + MAIN_START=-1 负 id）下行为与稠密 id 完全一致：
    // 钉住直索引表的空洞容忍（nullptr 槽位等价 hash miss）与负 id 槽位语义，
    // 以及 wait 类型分发（AICPU WAIT / AIV_WAIT_FLAG 各拆两份拷贝）不依赖 id 稠密性。
    TEST_F(SyncConflictTest, SparseNodeIdsWithHolesProduceIdenticalResults)
    {
        TaskStart* start = AddMainStart(); // id = MAIN_START_NODE_ID = -1
        TaskRecordAICPU* post = AddRecord(1);
        TaskWaitAICPU* wait = AddWait(1);

        AivPipeEvent event;
        event.srcPipe = 3;
        event.dstPipe = 4;
        event.eventId = 5;
        TaskAivSetFlag* setFlag = AddNode(std::make_unique<TaskAivSetFlag>(event));
        TaskAivWaitFlag* waitFlag = AddNode(std::make_unique<TaskAivWaitFlag>(event));

        AddEdge(start, post);
        AddEdge(post, wait);
        AddEdge(start, setFlag);
        AddEdge(setFlag, waitFlag);

        // 重排为稀疏 id：覆盖大空洞与负 id 两种直索引边界。
        post->SetNodeId(100);
        wait->SetNodeId(7000);
        setFlag->SetNodeId(100000);
        waitFlag->SetNodeId(200000);

        SyncConflictCheckStats stats;
        ASSERT_EQ(CheckSyncResourceConflict(start, &stats), HCCL_SUCCESS);
        EXPECT_EQ(stats.originalNodeCount, 5U);
        EXPECT_EQ(stats.copiedNodeCount, 7U);
        // start→post(1) + post→startWait(1) + post→receiveWait(1) + startWait→receiveWait(1)
        // + start→setFlag(1) + setFlag→startWaitFlag(1) + setFlag→receiveWaitFlag(1)
        // + startWaitFlag→receiveWaitFlag(1) = 8
        EXPECT_EQ(stats.copiedEdgeCount, 8U);
        EXPECT_EQ(stats.resourceBucketCount, 2U);
        EXPECT_EQ(stats.pairCount, 2U);
        EXPECT_EQ(stats.conflictCount, 0U);
    }

    // =====================================================================
    // A9/A7 裁判网：布局重排与 SyncPair resource 指针化只改变存储方式，
    // 不得改变 AICPU/AIV/CCU 的资源身份、配对及冲突检查行为。
    // =====================================================================

    TEST_F(SyncConflictTest, AivFlagCellIdentitySurvivesLayoutOptimization)
    {
        TaskPosition sendPosition = MakeAivPosition(3, 17, 9);
        sendPosition.isAivSendRecv = true;
        sendPosition.commHash = 0xabcdef;
        sendPosition.opIter = 7;
        const AivFlagCellKey sendKey = MakeAivFlagCellKey(sendPosition, 2, 0x1000);
        EXPECT_TRUE(sendKey.isSendRecv);
        EXPECT_EQ(sendKey.commHash, 0xabcdefU);
        EXPECT_EQ(sendKey.scopeIndex, 7U);
        EXPECT_EQ(sendKey.flagOwnerDevice, 2U);
        EXPECT_EQ(sendKey.commInfoOffset, 0x1000U);

        TaskPosition launchPosition = sendPosition;
        launchPosition.isAivSendRecv = false;
        launchPosition.launchIdx = 23;
        const AivFlagCellKey launchKey = MakeAivFlagCellKey(launchPosition, 2, 0x1000);
        EXPECT_FALSE(launchKey.isSendRecv);
        // 多通信域修复后：非 SendRecv 同样取 commHash+opIter，launchIdx 不参与键值。
        EXPECT_EQ(launchKey.commHash, 0xabcdefU);
        EXPECT_EQ(launchKey.scopeIndex, 7U);
        EXPECT_EQ(launchKey.flagOwnerDevice, 2U);
        EXPECT_EQ(launchKey.commInfoOffset, 0x1000U);
        EXPECT_NE(sendKey < launchKey, launchKey < sendKey);

        // operator< 的字段优先级必须与布局优化前一致：isSendRecv 最先，commHash 其次。
        AivFlagCellKey base{};
        AivFlagCellKey bySendRecv = base;
        bySendRecv.isSendRecv = true;
        AivFlagCellKey byCommHash = base;
        byCommHash.commHash = 1;
        EXPECT_LT(base, bySendRecv);
        EXPECT_LT(byCommHash, bySendRecv);
    }

    TEST_F(SyncConflictTest, ResourceIndirectionPreservesAicpuCcuAndAivChecks)
    {
        TaskStart* start = AddMainStart();

        // AICPU notify 与 CCU CKE 各保留一条正常配对路径。
        TaskRecordAICPU* aicpuPost = AddRecord(41);
        TaskWaitAICPU* aicpuWait = AddWait(41);
        AddEdge(start, aicpuPost);
        AddEdge(aicpuPost, aicpuWait);
        TaskRecordCCU* ccuPost = AddCcuRecord(0x1);
        TaskWaitCCU* ccuWait = AddCcuWait(0x1);
        AddEdge(start, ccuPost);
        AddEdge(ccuPost, ccuWait);

        // 同一 AIV flag cell 的两个 value 分属不同 bucket；跨组顺序必须保留。
        const AivFlagSync firstFlag = MakeFlag(0xa000, 0, 1);
        const AivFlagSync secondFlag = MakeFlag(0xa000, 0, 2);
        TaskAivSendFlag* send1 = AddNode(std::make_unique<TaskAivSendFlag>(firstFlag));
        TaskAivRecvFlag* recv1 = AddNode(std::make_unique<TaskAivRecvFlag>(firstFlag));
        TaskAivSendFlag* send2 = AddNode(std::make_unique<TaskAivSendFlag>(secondFlag));
        TaskAivRecvFlag* recv2 = AddNode(std::make_unique<TaskAivRecvFlag>(secondFlag));
        AddEdge(start, send1);
        AddEdge(send1, recv1);
        AddEdge(recv1, send2);
        AddEdge(send2, recv2);

        // unmatched post 也保存 resource 指针，单独覆盖该构造路径。
        TaskAivSetFlag* unmatchedSet = AddNode(std::make_unique<TaskAivSetFlag>(MakeEvent(5)));
        AddEdge(start, unmatchedSet);

        SyncConflictCheckStats stats;
        ASSERT_EQ(CheckSyncResourceConflict(start, &stats), HCCL_SUCCESS);
        EXPECT_EQ(stats.originalNodeCount, 10U);
        EXPECT_EQ(stats.resourceBucketCount, 5U);
        EXPECT_EQ(stats.pairCount, 5U);
        EXPECT_EQ(stats.checkedBucketCount, 2U);
        EXPECT_EQ(stats.conflictCount, 0U);
    }
} // namespace
} // namespace HcclSim
