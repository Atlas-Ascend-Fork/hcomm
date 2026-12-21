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
#include <limits>
#include <memory>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "task_graph_reachability_shard_v3.h"
#include "task_graph_reachability_v3.h"

namespace HcclSim {
namespace {
    using namespace TaskGraphGeneratorV3;

    // 压力测试：随机 DAG + 各种真实图结构（多父、菱形、孤儿子图、高入度、深链、宽扇出），
    // 验证 BuildShardContext/BuildTargetedReachabilityClosure 的一致性。
    class ShardReachabilityStressTest : public testing::Test {
    protected:
        void SetUp() override { start_ = AddMainStart(); }

        template <typename T>
        T* AddNode(std::unique_ptr<T> node)
        {
            T* raw = node.get();
            raw->SetNodeId(static_cast<NodeId>(nodes_.size()));
            nodes_.emplace_back(std::move(node));
            return raw;
        }

        TaskStart* AddMainStart()
        {
            auto node = std::make_unique<TaskStart>(BoundaryType::MAIN_GRAPH);
            node->SetNodeId(MAIN_START_NODE_ID);
            TaskStart* raw = node.get();
            nodes_.emplace_back(std::move(node));
            return raw;
        }

        TaskTransMem* AddTransMem(RankId dstRank, uint64_t dstOffset, uint64_t len)
        {
            MemSlice src;
            src.rankId = dstRank;
            src.deviceId = dstRank;
            src.memType = MemType::INPUT;
            src.offset = 0x10000U;
            src.len = len;
            MemSlice dst;
            dst.rankId = dstRank;
            dst.deviceId = dstRank;
            dst.memType = MemType::CCL;
            dst.offset = dstOffset;
            dst.len = len;
            return AddNode(std::make_unique<TaskTransMem>(src, dst));
        }

        TaskRecordAICPU* AddRecord(uint32_t notifyId)
        {
            AicpuNotify notify;
            notify.recordDeviceId = 0;
            notify.waitDeviceId = 0;
            notify.notifyId = notifyId;
            return AddNode(std::make_unique<TaskRecordAICPU>(notify, ProtocolType::SDMA));
        }

        TaskStart* start_ = nullptr;
        std::vector<std::unique_ptr<TaskNode>> nodes_;
    };

    // 随机 DAG 压力：任意形状（多父/菱形/链/扇出），验证 Init + BuildClosureForNodes 不报错
    // 且与稠密闭包结果一致。
    TEST_F(ShardReachabilityStressTest, RandomDagShardMatchesDense)
    {
        for (uint32_t round = 0; round < 200; ++round) {
            std::mt19937 rng(round);
            const size_t nodeCount = 5 + rng() % 120;

            // 生成随机 DAG：节点 i 可以指向 j > i。
            std::vector<TaskTransMem*> tasks;
            tasks.reserve(nodeCount);
            for (size_t i = 0; i < nodeCount; ++i) {
                tasks.push_back(AddTransMem(rng() % 4, rng() % 0x1000U, 0x100U));
            }
            // start -> 第一个节点
            start_->AddChild(tasks[0]);
            for (size_t i = 0; i + 1 < nodeCount; ++i) {
                // 每个节点至少连向下一个（保证全图可达）
                tasks[i]->AddChild(tasks[i + 1]);
                // 随机前向边
                const size_t extraEdges = rng() % 3;
                for (size_t e = 0; e < extraEdges; ++e) {
                    const size_t j = i + 1 + rng() % (nodeCount - i - 1);
                    tasks[i]->AddChild(tasks[j]);
                }
            }

            ReachabilityShardBuilder builder;
            ASSERT_EQ(builder.Init(start_), HCCL_SUCCESS) << "round=" << round;

            // 全部数据节点作为目标
            std::vector<NodeId> allIds;
            for (const TaskTransMem* task : tasks) {
                allIds.push_back(task->GetNodeId());
            }
            ReachabilityClosure shardedClosure;
            ASSERT_EQ(builder.BuildClosureForNodes(allIds, shardedClosure), HCCL_SUCCESS) << "round=" << round;

            // 与稠密闭包对比
            ReachabilityClosure denseClosure;
            ASSERT_EQ(GenReachabilityClosure(start_, denseClosure), HCCL_SUCCESS) << "round=" << round;
            for (const NodeId fromId : allIds) {
                for (const NodeId toId : allIds) {
                    bool denseReachable = false;
                    bool shardedReachable = false;
                    ASSERT_EQ(IsReachable(denseClosure, fromId, toId, denseReachable), HCCL_SUCCESS);
                    ASSERT_EQ(IsReachable(shardedClosure, fromId, toId, shardedReachable), HCCL_SUCCESS);
                    ASSERT_EQ(shardedReachable, denseReachable)
                        << "round=" << round << ", from=" << fromId << ", to=" << toId;
                }
            }

            // 随机子集目标也要一致（多次分片）
            for (uint32_t shardRound = 0; shardRound < 5; ++shardRound) {
                std::vector<NodeId> subsetIds;
                for (const NodeId id : allIds) {
                    if (rng() % 2 == 0) {
                        subsetIds.push_back(id);
                    }
                }
                ReachabilityClosure subsetClosure;
                ASSERT_EQ(builder.BuildClosureForNodes(subsetIds, subsetClosure), HCCL_SUCCESS)
                    << "round=" << round << ", shardRound=" << shardRound;
            }

            // 重建下一轮之前清空图
            nodes_.clear();
            start_ = AddMainStart();
        }
    }

    // 孤儿子图边指向可达节点：notify 边 record(孤儿)->wait(可达)，Kahn/BFS 一致性。
    TEST_F(ShardReachabilityStressTest, OrphanEdgeIntoReachableSet)
    {
        // 主链：start -> A -> B
        TaskTransMem* taskA = AddTransMem(0U, 0x0U, 0x100U);
        TaskTransMem* taskB = AddTransMem(0U, 0x80U, 0x100U);
        start_->AddChild(taskA);
        taskA->AddChild(taskB);
        // 孤儿 record（不从 start 可达）指向 taskB
        TaskRecordAICPU* orphanRecord = AddRecord(7);
        orphanRecord->AddChild(taskB);

        ReachabilityShardBuilder builder;
        EXPECT_EQ(builder.Init(start_), HCCL_SUCCESS);
        ReachabilityClosure closure;
        const std::vector<NodeId> closureIds = {taskA->GetNodeId(), taskB->GetNodeId()};
        EXPECT_EQ(builder.BuildClosureForNodes(closureIds, closure), HCCL_SUCCESS);
    }

    // start 的孩子同时也是普通节点的孩子（多父）。
    TEST_F(ShardReachabilityStressTest, ChildOfStartAndRegularNode)
    {
        TaskTransMem* taskA = AddTransMem(0U, 0x0U, 0x100U);
        TaskTransMem* taskB = AddTransMem(0U, 0x80U, 0x100U);
        TaskTransMem* taskC = AddTransMem(0U, 0x100U, 0x100U);
        start_->AddChild(taskA);
        start_->AddChild(taskC); // C 既是 start 的孩子
        taskA->AddChild(taskB);
        taskB->AddChild(taskC); // 也是 B 的孩子（多父）

        ReachabilityShardBuilder builder;
        EXPECT_EQ(builder.Init(start_), HCCL_SUCCESS);
        ReachabilityClosure closure;
        EXPECT_EQ(
            builder.BuildClosureForNodes({taskA->GetNodeId(), taskB->GetNodeId(), taskC->GetNodeId()}, closure),
            HCCL_SUCCESS);
        bool reachable = false;
        EXPECT_EQ(IsReachable(closure, taskA->GetNodeId(), taskC->GetNodeId(), reachable), HCCL_SUCCESS);
        EXPECT_TRUE(reachable);
    }

    // 深链 + 高入度 + 宽扇出。
    TEST_F(ShardReachabilityStressTest, DeepChainHighIndegreeWideFanout)
    {
        const size_t chainLen = 2000;
        std::vector<TaskTransMem*> chain;
        for (size_t i = 0; i < chainLen; ++i) {
            chain.push_back(AddTransMem(0U, static_cast<uint64_t>(i) * 0x100U, 0x100U));
        }
        start_->AddChild(chain[0]);
        for (size_t i = 0; i + 1 < chainLen; ++i) {
            chain[i]->AddChild(chain[i + 1]);
        }
        // 宽扇出：chain[0] -> 后半段全部
        for (size_t i = chainLen / 2; i < chainLen; ++i) {
            chain[0]->AddChild(chain[i]);
        }
        // 高入度：所有前 100 个节点 -> chain 尾
        for (size_t i = 0; i < 100 && i < chainLen; ++i) {
            chain[i]->AddChild(chain[chainLen - 1]);
        }

        ReachabilityShardBuilder builder;
        ASSERT_EQ(builder.Init(start_), HCCL_SUCCESS);
        std::vector<NodeId> ids;
        for (const TaskTransMem* task : chain) {
            ids.push_back(task->GetNodeId());
        }
        ReachabilityClosure closure;
        ASSERT_EQ(builder.BuildClosureForNodes(ids, closure), HCCL_SUCCESS);
    }

    // 比较两个闭包逐位一致：矩阵内容、nodeId 映射完全相同。
    void ExpectClosuresEqual(const ReachabilityClosure& lhs, const ReachabilityClosure& rhs, const std::string& tag)
    {
        ASSERT_EQ(lhs.matrix.size(), rhs.matrix.size()) << tag;
        for (size_t rowIndex = 0; rowIndex < lhs.matrix.size(); ++rowIndex) {
            ASSERT_EQ(lhs.matrix[rowIndex], rhs.matrix[rowIndex]) << tag << ", row=" << rowIndex;
        }
        ASSERT_EQ(lhs.dataIndexByNodeId, rhs.dataIndexByNodeId) << tag;
        ASSERT_EQ(lhs.dataNodeIdByIndex, rhs.dataNodeIdByIndex) << tag;
    }

    // 验证 scratch 复用后的"调用边界全零"不变量：矩阵全零、热标记全 0、清单为空、
    // 查找表全 INVALID。不变量闭合是跨卡复用结果正确的充要条件。
    void ExpectScratchInvariant(const ShardMatrixScratch& scratch, const std::string& tag)
    {
        constexpr uint32_t invalidMemIndex = std::numeric_limits<uint32_t>::max();
        for (size_t wordIndex = 0; wordIndex < scratch.matrixData.size(); ++wordIndex) {
            ASSERT_EQ(scratch.matrixData[wordIndex], 0ULL) << tag << ", wordIndex=" << wordIndex;
        }
        for (size_t rowIndex = 0; rowIndex < scratch.rowHotFlags.size(); ++rowIndex) {
            ASSERT_EQ(scratch.rowHotFlags[rowIndex], 0U) << tag << ", rowIndex=" << rowIndex;
        }
        ASSERT_TRUE(scratch.hotRows.empty()) << tag;
        for (size_t colIndex = 0; colIndex < scratch.targetCols.size(); ++colIndex) {
            ASSERT_EQ(scratch.targetCols[colIndex], invalidMemIndex) << tag << ", colIndex=" << colIndex;
        }
        ASSERT_TRUE(scratch.touchedTargetCols.empty()) << tag;
    }

    // 复用 scratch 连续多轮调用（覆盖 大列数->小列数 stride 复用、小列数->大列数扩容、
    // 单列等形态）：每轮结果都与"全新临时缓冲单次调用"逐位一致，验证热行精确复位
    // 无遗漏、无跨轮污染。
    TEST_F(ShardReachabilityStressTest, ScratchReuseMatchesFreshCalls)
    {
        // 链 + 菱形分支 + 尾部收敛，保证存在非平凡的多热行传播路径。
        TaskTransMem* task0 = AddTransMem(0U, 0x0U, 0x100U);
        TaskTransMem* task1 = AddTransMem(1U, 0x80U, 0x100U);
        TaskTransMem* task2 = AddTransMem(0U, 0x100U, 0x100U);
        TaskTransMem* task3 = AddTransMem(1U, 0x180U, 0x100U);
        TaskTransMem* task4 = AddTransMem(0U, 0x200U, 0x100U);
        start_->AddChild(task0);
        task0->AddChild(task1);
        task0->AddChild(task2);
        task1->AddChild(task3);
        task2->AddChild(task3);
        task3->AddChild(task4);

        ReachabilityShardBuilder builder;
        ASSERT_EQ(builder.Init(start_), HCCL_SUCCESS);

        const std::vector<std::vector<NodeId>> targetSets = {
            {task0->GetNodeId(), task3->GetNodeId(), task4->GetNodeId()}, // 3 列
            {task1->GetNodeId(), task2->GetNodeId()},                     // 2 列（stride 复用）
            {task0->GetNodeId(), task1->GetNodeId(), task2->GetNodeId(), task3->GetNodeId(),
             task4->GetNodeId()}, // 5 列（触发扩容重建）
            {task4->GetNodeId()}, // 单列
            {},                   // 空目标集（早退路径）
        };

        ShardMatrixScratch scratch;
        for (size_t round = 0; round < targetSets.size(); ++round) {
            ReachabilityClosure reusedClosure;
            ASSERT_EQ(builder.BuildClosureForNodes(targetSets[round], reusedClosure, scratch), HCCL_SUCCESS)
                << "round=" << round;
            ReachabilityClosure freshClosure;
            ASSERT_EQ(builder.BuildClosureForNodes(targetSets[round], freshClosure), HCCL_SUCCESS) << "round=" << round;
            ExpectClosuresEqual(reusedClosure, freshClosure, "round=" + std::to_string(round));
        }
        // 多轮复用后不变量仍闭合：热行复位完整，无残留非零位。
        ExpectScratchInvariant(scratch, "after-reuse");
    }

    // 随机 DAG + 随机目标子集序列复用 scratch：每轮与全新调用逐位一致（压力形态，
    // 覆盖任意热行组合与 stride 增长路径）。
    TEST_F(ShardReachabilityStressTest, ScratchReuseRandomSequenceMatchesFresh)
    {
        for (uint32_t round = 0; round < 50; ++round) {
            std::mt19937 rng(round);
            const size_t nodeCount = 5 + rng() % 60;
            std::vector<TaskTransMem*> tasks;
            tasks.reserve(nodeCount);
            for (size_t i = 0; i < nodeCount; ++i) {
                tasks.push_back(AddTransMem(rng() % 4, rng() % 0x1000U, 0x100U));
            }
            start_->AddChild(tasks[0]);
            for (size_t i = 0; i + 1 < nodeCount; ++i) {
                tasks[i]->AddChild(tasks[i + 1]);
                const size_t extraEdges = rng() % 3;
                for (size_t e = 0; e < extraEdges; ++e) {
                    const size_t j = i + 1 + rng() % (nodeCount - i - 1);
                    tasks[i]->AddChild(tasks[j]);
                }
            }
            std::vector<NodeId> allIds;
            for (const TaskTransMem* task : tasks) {
                allIds.push_back(task->GetNodeId());
            }

            ReachabilityShardBuilder builder;
            ASSERT_EQ(builder.Init(start_), HCCL_SUCCESS) << "round=" << round;

            ShardMatrixScratch scratch;
            for (uint32_t seq = 0; seq < 8; ++seq) {
                std::vector<NodeId> subsetIds;
                for (const NodeId id : allIds) {
                    if (rng() % 2 == 0) {
                        subsetIds.push_back(id);
                    }
                }
                ReachabilityClosure reusedClosure;
                ASSERT_EQ(builder.BuildClosureForNodes(subsetIds, reusedClosure, scratch), HCCL_SUCCESS)
                    << "round=" << round << ", seq=" << seq;
                ReachabilityClosure freshClosure;
                ASSERT_EQ(builder.BuildClosureForNodes(subsetIds, freshClosure), HCCL_SUCCESS)
                    << "round=" << round << ", seq=" << seq;
                ExpectClosuresEqual(
                    reusedClosure, freshClosure, "round=" + std::to_string(round) + ", seq=" + std::to_string(seq));
            }
            ExpectScratchInvariant(scratch, "round=" + std::to_string(round));

            nodes_.clear();
            start_ = AddMainStart();
        }
    }

    // 预分配：PrepareScratch 一次性扩到最大列宽，之后各较小列数的分片 stride 复用零重建，
    // 结果与全新调用逐位一致；覆盖未初始化失败与零目标早退两个边界。
    TEST_F(ShardReachabilityStressTest, PrepareScratchCoversAllShardSizes)
    {
        constexpr size_t nodeCount = 200; // 200 个数据节点链：max wordCount = ceil(200/64) = 4
        std::vector<TaskTransMem*> chain;
        chain.reserve(nodeCount);
        for (size_t i = 0; i < nodeCount; ++i) {
            chain.push_back(AddTransMem(0U, i * 0x100U, 0x100U));
        }
        start_->AddChild(chain[0]);
        for (size_t i = 0; i + 1 < nodeCount; ++i) {
            chain[i]->AddChild(chain[i + 1]);
        }
        std::vector<NodeId> allIds;
        for (const TaskTransMem* task : chain) {
            allIds.push_back(task->GetNodeId());
        }

        ReachabilityShardBuilder builder;
        ASSERT_EQ(builder.Init(start_), HCCL_SUCCESS);

        // 未初始化：PrepareScratch 必须失败。
        ReachabilityShardBuilder unpreparedBuilder;
        ShardMatrixScratch unpreparedScratch;
        EXPECT_NE(unpreparedBuilder.PrepareScratch(unpreparedScratch, 10U), HCCL_SUCCESS);

        // maxTargetCount=0：早退成功且不分配（rowCount 保持 0）。
        ShardMatrixScratch zeroScratch;
        ASSERT_EQ(builder.PrepareScratch(zeroScratch, 0U), HCCL_SUCCESS);
        ASSERT_EQ(zeroScratch.rowCount, 0U);

        // 预分配 200 列：stride 一次性到 4，行数 = 全图内存节点数（200 个 TransMem）。
        ShardMatrixScratch scratch;
        ASSERT_EQ(builder.PrepareScratch(scratch, nodeCount), HCCL_SUCCESS);
        const size_t expectedStride = (nodeCount + 63U) / 64U;
        ASSERT_EQ(scratch.strideWords, expectedStride);
        ASSERT_EQ(scratch.rowCount, nodeCount);

        // 较小列数的分片（130 → wordCount=3 < stride 4）：stride 复用不重建，
        // 结果与全新调用逐位一致；stride 保持不变证明未触发扩容重建。
        const std::vector<NodeId> subset130(allIds.begin(), allIds.begin() + 130U);
        ReachabilityClosure reusedClosure130;
        ASSERT_EQ(builder.BuildClosureForNodes(subset130, reusedClosure130, scratch), HCCL_SUCCESS);
        ASSERT_EQ(scratch.strideWords, expectedStride);
        ReachabilityClosure freshClosure130;
        ASSERT_EQ(builder.BuildClosureForNodes(subset130, freshClosure130), HCCL_SUCCESS);
        ExpectClosuresEqual(reusedClosure130, freshClosure130, "subset130");

        // 等宽分片（200 → wordCount=4 == stride 4）：同样复用零重建。
        ReachabilityClosure reusedClosureAll;
        ASSERT_EQ(builder.BuildClosureForNodes(allIds, reusedClosureAll, scratch), HCCL_SUCCESS);
        ASSERT_EQ(scratch.strideWords, expectedStride);
        ReachabilityClosure freshClosureAll;
        ASSERT_EQ(builder.BuildClosureForNodes(allIds, freshClosureAll), HCCL_SUCCESS);
        ExpectClosuresEqual(reusedClosureAll, freshClosureAll, "all200");

        // 极小分片（2 列 → wordCount=1 << stride 4）：复用，结果一致。
        const std::vector<NodeId> subset2(allIds.begin(), allIds.begin() + 2U);
        ReachabilityClosure reusedClosure2;
        ASSERT_EQ(builder.BuildClosureForNodes(subset2, reusedClosure2, scratch), HCCL_SUCCESS);
        ASSERT_EQ(scratch.strideWords, expectedStride);
        ReachabilityClosure freshClosure2;
        ASSERT_EQ(builder.BuildClosureForNodes(subset2, freshClosure2), HCCL_SUCCESS);
        ExpectClosuresEqual(reusedClosure2, freshClosure2, "subset2");

        // 多轮复用后不变量闭合：热行/查找表精确复位，buffer 全零。
        ExpectScratchInvariant(scratch, "after-prepare-reuse");
    }
} // namespace
} // namespace HcclSim
