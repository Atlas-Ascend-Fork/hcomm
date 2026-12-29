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
#include <limits>
#include <memory>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "task_graph_reachability_shard_v3.h"
#include "task_graph_reachability_v3.h"

namespace HcclSim {
namespace {
    using namespace TaskGraphGeneratorV3;

    // 环境变量守卫：设置指定环境变量，析构时恢复原值（原值不存在则删除）。
    // 用于按用例固定 REACHABILITY_COMPRESSED_MODE，避免用例间环境串扰。
    class ScopedEnvGuard {
    public:
        ScopedEnvGuard(const char* name, const char* value) : name_(name)
        {
            const char* originalValue = std::getenv(name);
            hadOriginalValue_ = (originalValue != nullptr);
            if (hadOriginalValue_) {
                originalValue_ = originalValue;
            }
            (void)::setenv(name, value, 1);
        }

        ~ScopedEnvGuard()
        {
            if (hadOriginalValue_) {
                (void)::setenv(name_, originalValue_.c_str(), 1);
            } else {
                (void)::unsetenv(name_);
            }
        }

        ScopedEnvGuard(const ScopedEnvGuard&) = delete;
        ScopedEnvGuard& operator=(const ScopedEnvGuard&) = delete;

    private:
        const char* name_;
        std::string originalValue_;
        bool hadOriginalValue_{false};
    };

    // 压力测试：随机 DAG + 各种真实图结构（多父、菱形、孤儿子图、高入度、深链、宽扇出），
    // 验证 BuildShardContext/BuildTargetedReachabilityClosure 的一致性。
    class ShardReachabilityStressTest : public testing::Test {
    protected:
        void SetUp() override { start_ = AddMainStart(); }

        template <typename T>
        T* AddNode(std::unique_ptr<T> node)
        {
            T* raw = node.get();
            // mainStart 占位 nodes_[0] 但生产上 id 独立（-1 不进 nodes_）：真实节点
            // id 保持 0-based 顺序发放，与生产生成器口径一致（nodes 按 NodeId 直索引）。
            raw->SetNodeId(static_cast<NodeId>(nodes_.size() - 1U));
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

        // 构造 URMA 直驱写值节点（数据搬运节点变体，IsDataMoveTaskNode 覆盖类型之一）。
        TaskAivUrmaTransValue* AddUrmaTransValue(RankId dstRank, uint64_t dstOffset, uint64_t len)
        {
            MemSlice dst;
            dst.rankId = dstRank;
            dst.deviceId = dstRank;
            dst.memType = MemType::CCL;
            dst.offset = dstOffset;
            dst.len = len;
            return AddNode(std::make_unique<TaskAivUrmaTransValue>(dst, 1ULL, 4U, dstRank));
        }

        // 构造 cpGm 合并批次节点（数据搬运节点变体，batch 保留全切片但闭包只关心图结构）。
        TaskBatchTransMem* AddBatchTransMem(RankId dstRank, uint64_t dstOffset, uint64_t len)
        {
            auto node = std::make_unique<TaskBatchTransMem>();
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
            node->AddSrcMemSlice(src);
            node->AddDstMemSlice(dst);
            return AddNode(std::move(node));
        }

        // hub 形态图：parentCount 个内存父节点扇入非内存 hub 记录节点，hub 并联扇出
        // frontierCount 个内存 frontier 节点。parentCount/refs 与 frontierCount/slice
        // 由调用方控制，用于精确命中/避开 hub 选择阈值（refs≥2 且 slice≥16）。
        struct HubShapeGraph {
            std::vector<TaskTransMem*> parents;
            TaskRecordAICPU* hub{nullptr};
            std::vector<TaskTransMem*> frontier;
            std::vector<NodeId> memIds;
        };

        HubShapeGraph BuildHubShape(size_t parentCount, size_t frontierCount)
        {
            HubShapeGraph graph;
            graph.hub = AddRecord(7);
            for (size_t i = 0; i < parentCount; ++i) {
                TaskTransMem* parent = AddTransMem(0U, static_cast<uint64_t>(i) * 0x1000U, 0x100U);
                start_->AddChild(parent);
                parent->AddChild(graph.hub);
                graph.parents.push_back(parent);
                graph.memIds.push_back(parent->GetNodeId());
            }
            for (size_t j = 0; j < frontierCount; ++j) {
                TaskTransMem* node = AddTransMem(0U, 0x80000U + j * 0x100U, 0x100U);
                graph.hub->AddChild(node);
                graph.frontier.push_back(node);
                graph.memIds.push_back(node->GetNodeId());
            }
            return graph;
        }

        // 分片闭包与稠密闭包对 memIds 全组合逐位比对（hub 专项用例的统一裁判）。
        void ExpectShardedClosureEqualsDense(ReachabilityShardBuilder& builder, const std::vector<NodeId>& memIds)
        {
            ReachabilityClosure shardedClosure;
            ASSERT_EQ(builder.BuildClosureForNodes(memIds, shardedClosure), HCCL_SUCCESS);
            ReachabilityClosure denseClosure;
            ASSERT_EQ(GenReachabilityClosure(start_, denseClosure), HCCL_SUCCESS);
            for (const NodeId fromId : memIds) {
                for (const NodeId toId : memIds) {
                    bool denseReachable = false;
                    bool shardedReachable = false;
                    ASSERT_EQ(IsReachable(denseClosure, fromId, toId, denseReachable), HCCL_SUCCESS);
                    ASSERT_EQ(IsReachable(shardedClosure, fromId, toId, shardedReachable), HCCL_SUCCESS);
                    ASSERT_EQ(shardedReachable, denseReachable) << "from=" << fromId << ", to=" << toId;
                }
            }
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

    // hub 形态一（跨卡 recv_flag 同款）：N 个内存父节点经同步枢纽 fan-in，hub 再 fan-out 到
    // M 个内存 frontier 节点。这是压缩折叠"父数×frontier"放大最极端的形态，分片闭包必须与
    // 稠密闭包逐位一致（该用例同时是后续 hub 压缩改动的前置回归网）。
    TEST_F(ShardReachabilityStressTest, ShardedClosureHighFanInFanOutNonMemHub)
    {
        constexpr size_t parentCount = 8U;
        constexpr size_t frontierCount = 8U;
        // 父链：每根父节点各带一小段前驱链（模拟 send 侧数据链）。
        std::vector<TaskTransMem*> parents;
        for (size_t i = 0; i < parentCount; ++i) {
            TaskTransMem* prev = AddTransMem(0U, static_cast<uint64_t>(i) * 0x1000U, 0x100U);
            start_->AddChild(prev);
            // 父链上再串两个数据节点，验证链内传播不被 hub 干扰。
            TaskTransMem* mid = AddTransMem(0U, static_cast<uint64_t>(i) * 0x1000U + 0x100U, 0x100U);
            prev->AddChild(mid);
            parents.push_back(mid);
        }
        // hub：非内存同步节点，fan-in = parentCount（8 个父），fan-out = frontierCount（8 个）。
        TaskRecordAICPU* hub = AddRecord(42);
        for (TaskTransMem* parent : parents) {
            parent->AddChild(hub);
        }
        // frontier：hub 之后的数据链（模拟 recv 之后的本卡后续任务）。
        std::vector<TaskTransMem*> frontier;
        TaskTransMem* prevFrontier = nullptr;
        for (size_t i = 0; i < frontierCount; ++i) {
            TaskTransMem* node = AddTransMem(0U, 0x9000U + i * 0x100U, 0x100U);
            if (prevFrontier == nullptr) {
                hub->AddChild(node);
            } else {
                prevFrontier->AddChild(node);
            }
            prevFrontier = node;
            frontier.push_back(node);
        }

        ReachabilityShardBuilder builder;
        ASSERT_EQ(builder.Init(start_), HCCL_SUCCESS);
        std::vector<NodeId> allIds;
        for (const TaskTransMem* parent : parents) {
            allIds.push_back(parent->GetNodeId());
        }
        for (const TaskTransMem* node : frontier) {
            allIds.push_back(node->GetNodeId());
        }
        ReachabilityClosure shardedClosure;
        ASSERT_EQ(builder.BuildClosureForNodes(allIds, shardedClosure), HCCL_SUCCESS);
        ReachabilityClosure denseClosure;
        ASSERT_EQ(GenReachabilityClosure(start_, denseClosure), HCCL_SUCCESS);
        for (const NodeId fromId : allIds) {
            for (const NodeId toId : allIds) {
                bool denseReachable = false;
                bool shardedReachable = false;
                ASSERT_EQ(IsReachable(denseClosure, fromId, toId, denseReachable), HCCL_SUCCESS);
                ASSERT_EQ(IsReachable(shardedClosure, fromId, toId, shardedReachable), HCCL_SUCCESS);
                ASSERT_EQ(shardedReachable, denseReachable) << "from=" << fromId << ", to=" << toId;
            }
        }
        // 抽查核心事实：每个父经 hub 可达每个 frontier 节点。
        bool reachable = false;
        ASSERT_EQ(
            IsReachable(shardedClosure, parents.front()->GetNodeId(), frontier.back()->GetNodeId(), reachable),
            HCCL_SUCCESS);
        EXPECT_TRUE(reachable);
    }

    // hub 形态二（链中穿透 + hub→hub）：refs1 链中间夹 hub 时，hub 边必须沿链穿透上传给
    // 链头内存节点；hub 后再接 hub 的链式结构可达关系同样逐位一致。
    TEST_F(ShardReachabilityStressTest, ShardedClosureNonMemHubChainAndPenetration)
    {
        TaskTransMem* headA = AddTransMem(0U, 0x0U, 0x100U);
        TaskTransMem* headB = AddTransMem(0U, 0x1000U, 0x100U);
        start_->AddChild(headA);
        start_->AddChild(headB);
        // refs1 链节点 r1：headA 的唯一孩子，再指向 hub（hub 的父引用数由此为 2）。
        TaskRecordAICPU* r1 = AddRecord(1);
        headA->AddChild(r1);
        TaskRecordAICPU* hub = AddRecord(2);
        r1->AddChild(hub);
        headB->AddChild(hub); // hub 的第二父：headB 直连
        // hub 之后再串一个 refs1 链节点 r2，r2 指向 hub2（hub→链→hub 形态）。
        TaskRecordAICPU* r2 = AddRecord(3);
        hub->AddChild(r2);
        TaskRecordAICPU* hub2 = AddRecord(4);
        r2->AddChild(hub2);
        // hub 与 hub2 各自的 frontier 数据节点。
        TaskTransMem* tailA = AddTransMem(0U, 0x2000U, 0x100U);
        TaskTransMem* tailB = AddTransMem(0U, 0x3000U, 0x100U);
        hub->AddChild(tailA);
        hub2->AddChild(tailB);
        // hub2 也构造两个父（r2 之外再直连一个内存节点），验证多父 hub 链。
        TaskTransMem* headC = AddTransMem(0U, 0x4000U, 0x100U);
        start_->AddChild(headC);
        headC->AddChild(hub2);

        ReachabilityShardBuilder builder;
        ASSERT_EQ(builder.Init(start_), HCCL_SUCCESS);
        const std::vector<NodeId> allIds
            = {headA->GetNodeId(), headB->GetNodeId(), headC->GetNodeId(), tailA->GetNodeId(), tailB->GetNodeId()};
        ReachabilityClosure shardedClosure;
        ASSERT_EQ(builder.BuildClosureForNodes(allIds, shardedClosure), HCCL_SUCCESS);
        ReachabilityClosure denseClosure;
        ASSERT_EQ(GenReachabilityClosure(start_, denseClosure), HCCL_SUCCESS);
        for (const NodeId fromId : allIds) {
            for (const NodeId toId : allIds) {
                bool denseReachable = false;
                bool shardedReachable = false;
                ASSERT_EQ(IsReachable(denseClosure, fromId, toId, denseReachable), HCCL_SUCCESS);
                ASSERT_EQ(IsReachable(shardedClosure, fromId, toId, shardedReachable), HCCL_SUCCESS);
                ASSERT_EQ(shardedReachable, denseReachable) << "from=" << fromId << ", to=" << toId;
            }
        }
        // 抽查穿透事实：headA 经 r1→hub 可达 tailA，经 r1→hub→r2→hub2 可达 tailB。
        bool reachable = false;
        ASSERT_EQ(IsReachable(shardedClosure, headA->GetNodeId(), tailA->GetNodeId(), reachable), HCCL_SUCCESS);
        EXPECT_TRUE(reachable);
        ASSERT_EQ(IsReachable(shardedClosure, headA->GetNodeId(), tailB->GetNodeId(), reachable), HCCL_SUCCESS);
        EXPECT_TRUE(reachable);
        // headC 不可达 tailA（headC 只接到 hub2）：负向事实也要一致。
        ASSERT_EQ(IsReachable(shardedClosure, headC->GetNodeId(), tailA->GetNodeId(), reachable), HCCL_SUCCESS);
        EXPECT_FALSE(reachable);
    }

    // 数据搬运节点变体覆盖：BATCH_TRANS_MEM（cpGm 合并批次）与 AIV_URMA_TRANS_VALUE
    // （URMA 直驱写值）同样作为闭包目标，与稠密闭包逐位一致。
    TEST_F(ShardReachabilityStressTest, ShardedClosureBatchAndUrmaDataMoveShapes)
    {
        TaskTransMem* head = AddTransMem(0U, 0x0U, 0x100U);
        start_->AddChild(head);
        TaskBatchTransMem* batch = AddBatchTransMem(0U, 0x1000U, 0x100U);
        head->AddChild(batch);
        // batch 之后经非内存节点再到 URMA 写值节点，覆盖变体间的混合传播。
        TaskRecordAICPU* sync = AddRecord(9);
        batch->AddChild(sync);
        TaskAivUrmaTransValue* urma = AddUrmaTransValue(1U, 0x2000U, 0x8U);
        sync->AddChild(urma);
        // URMA 节点之后继续挂普通数据节点，验证变体行同样参与双向传播。
        TaskTransMem* tail = AddTransMem(0U, 0x3000U, 0x100U);
        urma->AddChild(tail);
        // 并行分支：普通数据节点不经任何变体，验证变体分支不影响邻支判定。
        TaskTransMem* side = AddTransMem(1U, 0x4000U, 0x100U);
        start_->AddChild(side);

        ReachabilityShardBuilder builder;
        ASSERT_EQ(builder.Init(start_), HCCL_SUCCESS);
        const std::vector<NodeId> allIds
            = {head->GetNodeId(), batch->GetNodeId(), urma->GetNodeId(), tail->GetNodeId(), side->GetNodeId()};
        ReachabilityClosure shardedClosure;
        ASSERT_EQ(builder.BuildClosureForNodes(allIds, shardedClosure), HCCL_SUCCESS);
        ReachabilityClosure denseClosure;
        ASSERT_EQ(GenReachabilityClosure(start_, denseClosure), HCCL_SUCCESS);
        for (const NodeId fromId : allIds) {
            for (const NodeId toId : allIds) {
                bool denseReachable = false;
                bool shardedReachable = false;
                ASSERT_EQ(IsReachable(denseClosure, fromId, toId, denseReachable), HCCL_SUCCESS);
                ASSERT_EQ(IsReachable(shardedClosure, fromId, toId, shardedReachable), HCCL_SUCCESS);
                ASSERT_EQ(shardedReachable, denseReachable) << "from=" << fromId << ", to=" << toId;
            }
        }
        // 抽查：head 经 batch→sync 可达 urma，urma 可达 tail；side 与主链互不可达。
        bool reachable = false;
        ASSERT_EQ(IsReachable(shardedClosure, head->GetNodeId(), urma->GetNodeId(), reachable), HCCL_SUCCESS);
        EXPECT_TRUE(reachable);
        ASSERT_EQ(IsReachable(shardedClosure, urma->GetNodeId(), tail->GetNodeId(), reachable), HCCL_SUCCESS);
        EXPECT_TRUE(reachable);
        ASSERT_EQ(IsReachable(shardedClosure, head->GetNodeId(), side->GetNodeId(), reachable), HCCL_SUCCESS);
        EXPECT_FALSE(reachable);
    }

    // hub 模式：32 父 × 32 frontier 的扇入扇出枢纽命中阈值（refs=32≥2、slice=32≥16），
    // hub 留 1 行，边数从 fold 的乘法放大（32×32=1024）降为加法量级（32+32=64），
    // 闭包结果与稠密闭包逐位一致。
    TEST_F(ShardReachabilityStressTest, HubModeReducesEdgesAndMatchesDense)
    {
        const ScopedEnvGuard modeGuard("REACHABILITY_COMPRESSED_MODE", "hub");
        constexpr size_t parentCount = 32U;
        constexpr size_t frontierCount = 32U;
        HubShapeGraph graph = BuildHubShape(parentCount, frontierCount);

        ReachabilityShardBuilder builder;
        ASSERT_EQ(builder.Init(start_), HCCL_SUCCESS);
        EXPECT_EQ(builder.GetCompressedMode(), ReachabilityCompressedMode::HUB);
        EXPECT_EQ(builder.GetHubRowCount(), 1U);
        EXPECT_EQ(builder.GetCompressedRowCount(), parentCount + frontierCount + 1U);
        EXPECT_EQ(builder.GetCompressedEdgeCount(), parentCount + frontierCount);

        ExpectShardedClosureEqualsDense(builder, graph.memIds);
        // 抽查 hub 穿透事实：每个父经 hub 可达每个 frontier 节点。
        ReachabilityClosure shardedClosure;
        ASSERT_EQ(builder.BuildClosureForNodes(graph.memIds, shardedClosure), HCCL_SUCCESS);
        bool reachable = false;
        ASSERT_EQ(
            IsReachable(
                shardedClosure, graph.parents.front()->GetNodeId(), graph.frontier.back()->GetNodeId(), reachable),
            HCCL_SUCCESS);
        EXPECT_TRUE(reachable);
    }

    // fold 基线：同一形态 hub 行数为 0，边数保持乘法放大（32×32=1024），
    // 闭包同样与稠密闭包逐位一致——旧折叠路径永久保留且行为不变。
    TEST_F(ShardReachabilityStressTest, FoldModeKeepsZeroHubRowsAndFullEdges)
    {
        const ScopedEnvGuard modeGuard("REACHABILITY_COMPRESSED_MODE", "fold");
        constexpr size_t parentCount = 32U;
        constexpr size_t frontierCount = 32U;
        HubShapeGraph graph = BuildHubShape(parentCount, frontierCount);

        ReachabilityShardBuilder builder;
        ASSERT_EQ(builder.Init(start_), HCCL_SUCCESS);
        EXPECT_EQ(builder.GetCompressedMode(), ReachabilityCompressedMode::FOLD);
        EXPECT_EQ(builder.GetHubRowCount(), 0U);
        EXPECT_EQ(builder.GetCompressedRowCount(), parentCount + frontierCount);
        EXPECT_EQ(builder.GetCompressedEdgeCount(), parentCount * frontierCount);

        ExpectShardedClosureEqualsDense(builder, graph.memIds);
    }

    // verify 双跑模式：主图为 hub 图，内部再跑 fold 对照并逐位比对（不一致会直接
    // 返回错误，本用例成功即证明该形态下 hub 与 fold 结论一致），同时与稠密闭包比对。
    TEST_F(ShardReachabilityStressTest, VerifyModeDoubleRunsAndMatchesDense)
    {
        const ScopedEnvGuard modeGuard("REACHABILITY_COMPRESSED_MODE", "verify");
        constexpr size_t parentCount = 32U;
        constexpr size_t frontierCount = 32U;
        HubShapeGraph graph = BuildHubShape(parentCount, frontierCount);

        ReachabilityShardBuilder builder;
        ASSERT_EQ(builder.Init(start_), HCCL_SUCCESS);
        EXPECT_EQ(builder.GetCompressedMode(), ReachabilityCompressedMode::VERIFY);
        EXPECT_EQ(builder.GetHubRowCount(), 1U);
        EXPECT_EQ(builder.GetCompressedRowCount(), parentCount + frontierCount + 1U);
        EXPECT_EQ(builder.GetCompressedEdgeCount(), parentCount + frontierCount);

        ExpectShardedClosureEqualsDense(builder, graph.memIds);
    }

    // hub→链→hub 递归坍缩：refs1 链节点夹在两个 hub 之间时，链节点的切片坍缩为
    // 单个 hub 行号（只留 1 条边），两个 hub 各留 1 行；闭包与稠密闭包逐位一致。
    TEST_F(ShardReachabilityStressTest, HubModeRecursiveCollapseHubChain)
    {
        const ScopedEnvGuard modeGuard("REACHABILITY_COMPRESSED_MODE", "hub");
        constexpr size_t frontierCount = 16U;
        TaskTransMem* headA = AddTransMem(0U, 0x0U, 0x100U);
        TaskTransMem* headB = AddTransMem(0U, 0x1000U, 0x100U);
        TaskTransMem* headC = AddTransMem(0U, 0x2000U, 0x100U);
        start_->AddChild(headA);
        start_->AddChild(headB);
        start_->AddChild(headC);
        // headA 经 refs1 链节点 r1 指向 hub1（hub1 的父引用：r1、headB，refs=2）。
        TaskRecordAICPU* r1 = AddRecord(1);
        headA->AddChild(r1);
        TaskRecordAICPU* hub1 = AddRecord(2);
        r1->AddChild(hub1);
        headB->AddChild(hub1);
        // hub1 → refs1 链节点 r2 → hub2（hub2 的父引用：r2、headC，refs=2）。
        TaskRecordAICPU* r2 = AddRecord(3);
        hub1->AddChild(r2);
        TaskRecordAICPU* hub2 = AddRecord(4);
        r2->AddChild(hub2);
        headC->AddChild(hub2);
        // 两个 hub 各扇出 16 个并联 frontier 内存节点（slice=16 达阈值）。
        std::vector<NodeId> memIds = {headA->GetNodeId(), headB->GetNodeId(), headC->GetNodeId()};
        std::vector<NodeId> fIds;
        std::vector<NodeId> gIds;
        for (size_t j = 0; j < frontierCount; ++j) {
            TaskTransMem* fNode = AddTransMem(0U, 0x10000U + j * 0x100U, 0x100U);
            hub1->AddChild(fNode);
            fIds.push_back(fNode->GetNodeId());
            TaskTransMem* gNode = AddTransMem(0U, 0x20000U + j * 0x100U, 0x100U);
            hub2->AddChild(gNode);
            gIds.push_back(gNode->GetNodeId());
        }
        memIds.insert(memIds.end(), fIds.begin(), fIds.end());
        memIds.insert(memIds.end(), gIds.begin(), gIds.end());

        ReachabilityShardBuilder builder;
        ASSERT_EQ(builder.Init(start_), HCCL_SUCCESS);
        EXPECT_EQ(builder.GetHubRowCount(), 2U);
        // 行数 = 35 个内存节点 + 2 个 hub 行；边数 = headA→hub1(1) + headB→hub1(1)
        // + hub1→16 frontier + hub1→hub2(1) + headC→hub2(1) + hub2→16 frontier = 36。
        EXPECT_EQ(builder.GetCompressedRowCount(), memIds.size() + 2U);
        EXPECT_EQ(builder.GetCompressedEdgeCount(), 36U);

        ExpectShardedClosureEqualsDense(builder, memIds);
        // 抽查递归坍缩后的穿透事实：headA 经 r1→hub1→r2→hub2 可达 g frontier。
        ReachabilityClosure shardedClosure;
        ASSERT_EQ(builder.BuildClosureForNodes(memIds, shardedClosure), HCCL_SUCCESS);
        bool reachable = false;
        ASSERT_EQ(IsReachable(shardedClosure, headA->GetNodeId(), fIds.front(), reachable), HCCL_SUCCESS);
        EXPECT_TRUE(reachable);
        ASSERT_EQ(IsReachable(shardedClosure, headA->GetNodeId(), gIds.front(), reachable), HCCL_SUCCESS);
        EXPECT_TRUE(reachable);
        // headC 只接到 hub2：不可达 hub1 的 f frontier（负向事实也逐位一致）。
        ASSERT_EQ(IsReachable(shardedClosure, headC->GetNodeId(), fIds.front(), reachable), HCCL_SUCCESS);
        EXPECT_FALSE(reachable);
    }

    // 小扇入形态（AICPU 窄图同型）：refs=4≥2 但 slice=4<16 不达阈值，hub 模式
    // 零触发（hubRowCount=0），压缩图与 fold 完全一致——非 hub 形态的行为零影响。
    TEST_F(ShardReachabilityStressTest, HubModeSmallFanInShapeNoHubRows)
    {
        const ScopedEnvGuard modeGuard("REACHABILITY_COMPRESSED_MODE", "hub");
        constexpr size_t parentCount = 4U;
        constexpr size_t frontierCount = 4U;
        HubShapeGraph graph = BuildHubShape(parentCount, frontierCount);

        ReachabilityShardBuilder builder;
        ASSERT_EQ(builder.Init(start_), HCCL_SUCCESS);
        EXPECT_EQ(builder.GetHubRowCount(), 0U);
        EXPECT_EQ(builder.GetCompressedRowCount(), parentCount + frontierCount);
        EXPECT_EQ(builder.GetCompressedEdgeCount(), parentCount * frontierCount);

        ExpectShardedClosureEqualsDense(builder, graph.memIds);
    }

    // 非法模式环境变量回退到默认 auto（防御性解析，不放行未知配置）。UT 图为窄图
    // （节点数 < HUB_AUTO_MIN_GRAPH_NODES），auto 落地为 fold。
    TEST_F(ShardReachabilityStressTest, InvalidCompressedModeEnvFallsBackToAuto)
    {
        const ScopedEnvGuard modeGuard("REACHABILITY_COMPRESSED_MODE", "nonsense");
        HubShapeGraph graph = BuildHubShape(32U, 32U);

        ReachabilityShardBuilder builder;
        ASSERT_EQ(builder.Init(start_), HCCL_SUCCESS);
        EXPECT_EQ(builder.GetCompressedMode(), ReachabilityCompressedMode::FOLD);
        EXPECT_EQ(builder.GetHubRowCount(), 0U);

        ReachabilityClosure closure;
        EXPECT_EQ(builder.BuildClosureForNodes(graph.memIds, closure), HCCL_SUCCESS);
    }

    // auto 窄图分支（AICPU/CCU 同型规模）：不设环境变量、节点数远低于阈值 →
    // 落地 fold，hub 行为零介入，边数保持旧折叠口径，闭包与稠密闭包逐位一致。
    TEST_F(ShardReachabilityStressTest, AutoModeSmallGraphFallsToFold)
    {
        const ScopedEnvGuard modeGuard("REACHABILITY_COMPRESSED_MODE", "auto");
        HubShapeGraph graph = BuildHubShape(32U, 32U);

        ReachabilityShardBuilder builder;
        ASSERT_EQ(builder.Init(start_), HCCL_SUCCESS);
        EXPECT_EQ(builder.GetCompressedMode(), ReachabilityCompressedMode::FOLD);
        EXPECT_EQ(builder.GetHubRowCount(), 0U);
        EXPECT_EQ(builder.GetCompressedRowCount(), graph.memIds.size());
        EXPECT_EQ(builder.GetCompressedEdgeCount(), 32U * 32U);

        ExpectShardedClosureEqualsDense(builder, graph.memIds);
    }

    // auto 大图分支（128 卡 AIV 同型触发条件）：节点数 ≥ 阈值 → 落地 hub，
    // 扇入扇出枢纽留行，边数从乘法降为加法，闭包与稠密闭包逐位一致。
    TEST_F(ShardReachabilityStressTest, AutoModeLargeGraphSwitchesToHub)
    {
        const ScopedEnvGuard modeGuard("REACHABILITY_COMPRESSED_MODE", "auto");
        // 大链底图把节点数推过阈值，枢纽形态（32父×32frontier）挂在其后。
        constexpr size_t chainCount = HUB_AUTO_MIN_GRAPH_NODES + 8U;
        TaskTransMem* chainHead = AddTransMem(0U, 0x0U, 0x100U);
        start_->AddChild(chainHead);
        TaskTransMem* prev = chainHead;
        std::vector<NodeId> memIds = {chainHead->GetNodeId()};
        for (size_t i = 1U; i < chainCount; ++i) {
            TaskTransMem* node = AddTransMem(0U, 0x100000U + i * 0x100U, 0x100U);
            prev->AddChild(node);
            prev = node;
            memIds.push_back(node->GetNodeId());
        }
        HubShapeGraph graph = BuildHubShape(32U, 32U);
        prev->AddChild(graph.parents.front()); // 枢纽挂在链尾，参与拓扑
        memIds.insert(memIds.end(), graph.memIds.begin(), graph.memIds.end());

        ReachabilityShardBuilder builder;
        ASSERT_EQ(builder.Init(start_), HCCL_SUCCESS);
        EXPECT_EQ(builder.GetCompressedMode(), ReachabilityCompressedMode::HUB);
        EXPECT_EQ(builder.GetHubRowCount(), 1U);
        EXPECT_EQ(builder.GetCompressedRowCount(), memIds.size() + 1U);
        // 精确边数：链每行 1 条出边（chainCount 条，含链尾→首个 parent）+ 32 个父各 1 条
        // 到 hub 行 + hub 行 32 条到 frontier = chainCount + 64。fold 口径同形态为
        // chainCount + 32×32(hub 复印) + 32×32 - 32... 简化对比：hub 恰为 64 条替代 1024。
        EXPECT_EQ(builder.GetCompressedEdgeCount(), chainCount + 64U);

        ExpectShardedClosureEqualsDense(builder, memIds);
    }

    // raw 隔离实验路径（阶段一"不压缩"）：由 REACHABILITY_COMPRESSED_MODE=raw 激活。
    // 行数=全图节点数（不做任何折叠/压缩），边数=原图去重边数，闭包与稠密闭包
    // （独立实现）逐位一致——raw 路径的逐位裁判用例。
    TEST_F(ShardReachabilityStressTest, RawGraphActivatedByDedicatedMode)
    {
        const ScopedEnvGuard modeGuard("REACHABILITY_COMPRESSED_MODE", "raw");
        HubShapeGraph graph = BuildHubShape(32U, 32U);
        // 图节点：32父(内存节点) + 1个record(同步节点) + 32个frontier(内存节点) = 65
        // （mainStart 属边界节点，不进节点表，与 fold/hub 同一口径）；
        // 原图边：32父→hub + hub→32frontier = 64（无重复边，无折叠增殖）。
        ReachabilityShardBuilder builder;
        ASSERT_EQ(builder.Init(start_), HCCL_SUCCESS);
        EXPECT_EQ(builder.GetCompressedMode(), ReachabilityCompressedMode::RAW);
        EXPECT_EQ(builder.GetHubRowCount(), 0U);
        EXPECT_EQ(builder.GetCompressedRowCount(), 65U);
        EXPECT_EQ(builder.GetCompressedEdgeCount(), 64U);

        ExpectShardedClosureEqualsDense(builder, graph.memIds);
    }

    // 旧写法 REACHABILITY_COMPRESSED_MODE=plain 作别名兼容：等价于 raw 构图 + plain
    // 矩阵（旧捆绑语义原样保留，WARN 引导到正交写法 raw + REACHABILITY_PLAIN_MODE=1），
    // 避免既有复现脚本行为漂移。
    TEST_F(ShardReachabilityStressTest, RawGraphActivatedByDeprecatedPlainAlias)
    {
        const ScopedEnvGuard modeGuard("REACHABILITY_COMPRESSED_MODE", "plain");
        HubShapeGraph graph = BuildHubShape(32U, 32U);

        ReachabilityShardBuilder builder;
        ASSERT_EQ(builder.Init(start_), HCCL_SUCCESS);
        EXPECT_EQ(builder.GetCompressedMode(), ReachabilityCompressedMode::RAW);
        EXPECT_TRUE(builder.IsPlainMatrixEnabled());
        EXPECT_EQ(builder.GetCompressedRowCount(), 65U);
        EXPECT_EQ(builder.GetCompressedEdgeCount(), 64U);

        ExpectShardedClosureEqualsDense(builder, graph.memIds);
    }

    // plain 矩阵开关非法值：plain 矩阵保持关闭（WARN），阶段一模式照常解析——
    // 未设 COMPRESSED_MODE 时默认 auto，窄图（66节点 < 阈值）落地 fold。
    TEST_F(ShardReachabilityStressTest, InvalidPlainEnvKeepsPlainOff)
    {
        const ScopedEnvGuard plainGuard("REACHABILITY_PLAIN_MODE", "nonsense");
        HubShapeGraph graph = BuildHubShape(32U, 32U);

        ReachabilityShardBuilder builder;
        ASSERT_EQ(builder.Init(start_), HCCL_SUCCESS);
        EXPECT_EQ(builder.GetCompressedMode(), ReachabilityCompressedMode::FOLD);
        EXPECT_FALSE(builder.IsPlainMatrixEnabled());
        EXPECT_EQ(builder.GetHubRowCount(), 0U);
        EXPECT_EQ(builder.GetCompressedRowCount(), graph.memIds.size());
        EXPECT_EQ(builder.GetCompressedEdgeCount(), 32U * 32U);

        ExpectShardedClosureEqualsDense(builder, graph.memIds);
    }

    // plain 矩阵开关显式关闭（=0）：与未设置行为一致，且不影响 COMPRESSED_MODE 的
    // 正常解析——此处显式 hub，验证两个变量互不串扰。
    TEST_F(ShardReachabilityStressTest, PlainEnvZeroKeepsCompressedModeIntact)
    {
        const ScopedEnvGuard plainGuard("REACHABILITY_PLAIN_MODE", "0");
        const ScopedEnvGuard modeGuard("REACHABILITY_COMPRESSED_MODE", "hub");
        HubShapeGraph graph = BuildHubShape(32U, 32U);

        ReachabilityShardBuilder builder;
        ASSERT_EQ(builder.Init(start_), HCCL_SUCCESS);
        EXPECT_EQ(builder.GetCompressedMode(), ReachabilityCompressedMode::HUB);
        EXPECT_FALSE(builder.IsPlainMatrixEnabled());
        EXPECT_EQ(builder.GetHubRowCount(), 1U);
        EXPECT_EQ(builder.GetCompressedEdgeCount(), 64U);

        ExpectShardedClosureEqualsDense(builder, graph.memIds);
    }

    // 【正交性裁判】plain 矩阵叠加 fold：压缩策略不受影响（行数=内存节点数、
    // 边数=fold 折叠口径），矩阵分配切到按需分配，闭包与稠密闭包逐位一致——
    // 证明 plain 只决定"行怎么存"，不碰"算哪些行"。
    TEST_F(ShardReachabilityStressTest, PlainMatrixStacksOnFoldMode)
    {
        const ScopedEnvGuard plainGuard("REACHABILITY_PLAIN_MODE", "1");
        const ScopedEnvGuard modeGuard("REACHABILITY_COMPRESSED_MODE", "fold");
        HubShapeGraph graph = BuildHubShape(32U, 32U);

        ReachabilityShardBuilder builder;
        ASSERT_EQ(builder.Init(start_), HCCL_SUCCESS);
        EXPECT_EQ(builder.GetCompressedMode(), ReachabilityCompressedMode::FOLD);
        EXPECT_TRUE(builder.IsPlainMatrixEnabled());
        EXPECT_EQ(builder.GetHubRowCount(), 0U);
        EXPECT_EQ(builder.GetCompressedRowCount(), graph.memIds.size());
        EXPECT_EQ(builder.GetCompressedEdgeCount(), 32U * 32U); // fold 复印口径与无 plain 时一致

        ExpectShardedClosureEqualsDense(builder, graph.memIds);
    }

    // 【正交性裁判】plain 矩阵叠加 hub：hub 行保留（1 个枢纽行、64 条替代边），
    // 矩阵按需分配，闭包与稠密闭包逐位一致——hub+plain 即目标终态组合。
    TEST_F(ShardReachabilityStressTest, PlainMatrixStacksOnHubMode)
    {
        const ScopedEnvGuard plainGuard("REACHABILITY_PLAIN_MODE", "1");
        const ScopedEnvGuard modeGuard("REACHABILITY_COMPRESSED_MODE", "hub");
        HubShapeGraph graph = BuildHubShape(32U, 32U);

        ReachabilityShardBuilder builder;
        ASSERT_EQ(builder.Init(start_), HCCL_SUCCESS);
        EXPECT_EQ(builder.GetCompressedMode(), ReachabilityCompressedMode::HUB);
        EXPECT_TRUE(builder.IsPlainMatrixEnabled());
        EXPECT_EQ(builder.GetHubRowCount(), 1U);
        EXPECT_EQ(builder.GetCompressedRowCount(), graph.memIds.size() + 1U);
        EXPECT_EQ(builder.GetCompressedEdgeCount(), 64U);

        ExpectShardedClosureEqualsDense(builder, graph.memIds);
    }

    // plain 路径 scratch 的"调用边界干净"不变量：arena 逻辑清空（matrixData 为空）、
    // 行热标记全 0、行 arena 偏移全 NONE、清单为空、目标列查找表全 INVALID。
    // 不变量闭合是 plain 模式跨分片复用 scratch 结果正确的充要条件。
    void ExpectPlainScratchInvariant(const ShardMatrixScratch& scratch, const std::string& tag)
    {
        constexpr size_t arenaOffsetNone = std::numeric_limits<size_t>::max();
        constexpr uint32_t invalidMemIndex = std::numeric_limits<uint32_t>::max();
        ASSERT_TRUE(scratch.matrixData.empty()) << tag << ", matrixData.size=" << scratch.matrixData.size();
        for (size_t rowIndex = 0; rowIndex < scratch.rowHotFlags.size(); ++rowIndex) {
            ASSERT_EQ(scratch.rowHotFlags[rowIndex], 0U) << tag << ", rowIndex=" << rowIndex;
        }
        for (size_t rowIndex = 0; rowIndex < scratch.rowArenaOffset.size(); ++rowIndex) {
            ASSERT_EQ(scratch.rowArenaOffset[rowIndex], arenaOffsetNone) << tag << ", rowIndex=" << rowIndex;
        }
        ASSERT_TRUE(scratch.hotRows.empty()) << tag;
        for (size_t colIndex = 0; colIndex < scratch.targetCols.size(); ++colIndex) {
            ASSERT_EQ(scratch.targetCols[colIndex], invalidMemIndex) << tag << ", colIndex=" << colIndex;
        }
        ASSERT_TRUE(scratch.touchedTargetCols.empty()) << tag;
    }

    // raw 随机混合图裁判：内存节点与同步节点（record）混合的随机 DAG——raw 的
    // 传播行包含同步节点（与压缩模式的本质差异所在），全目标集与随机子集都必须与
    // 稠密闭包（独立实现，跑原始 DAG）逐位一致。
    TEST_F(ShardReachabilityStressTest, RawModeRandomDagMixedNodesMatchesDense)
    {
        const ScopedEnvGuard modeGuard("REACHABILITY_COMPRESSED_MODE", "raw");
        for (uint32_t round = 0; round < 100; ++round) {
            std::mt19937 rng(round);
            const size_t nodeCount = 5 + rng() % 96; // 5~100 个节点
            std::vector<TaskNode*> tasks;
            tasks.reserve(nodeCount);
            std::vector<NodeId> memIds;
            for (size_t i = 0; i < nodeCount; ++i) {
                // 强制首节点为内存节点（保证目标集非空）；其余约 1/3 为同步节点。
                const bool asRecord = (i > 0U) && (rng() % 3U == 0U);
                if (asRecord) {
                    tasks.push_back(AddRecord(static_cast<uint32_t>(i)));
                } else {
                    TaskTransMem* mem = AddTransMem(rng() % 4, rng() % 0x1000U, 0x100U);
                    tasks.push_back(mem);
                    memIds.push_back(mem->GetNodeId());
                }
            }
            start_->AddChild(tasks[0]);
            for (size_t i = 0; i + 1 < nodeCount; ++i) {
                tasks[i]->AddChild(tasks[i + 1]); // 保证全图可达
                const size_t extraEdges = rng() % 3U;
                for (size_t e = 0; e < extraEdges; ++e) {
                    const size_t j = i + 1 + rng() % (nodeCount - i - 1);
                    tasks[i]->AddChild(tasks[j]);
                }
            }

            ReachabilityShardBuilder builder;
            ASSERT_EQ(builder.Init(start_), HCCL_SUCCESS) << "round=" << round;
            ASSERT_EQ(builder.GetCompressedMode(), ReachabilityCompressedMode::RAW) << "round=" << round;

            // 全目标集 + 3 个随机子集，全部对 dense 逐位比对。
            ExpectShardedClosureEqualsDense(builder, memIds);
            for (uint32_t shardRound = 0; shardRound < 3U; ++shardRound) {
                std::vector<NodeId> subsetIds;
                for (const NodeId id : memIds) {
                    if (rng() % 2U == 0U) {
                        subsetIds.push_back(id);
                    }
                }
                ExpectShardedClosureEqualsDense(builder, subsetIds);
            }

            nodes_.clear();
            start_ = AddMainStart();
        }
    }

    // plain 矩阵 scratch 复用（定向形态：fold 压缩行 + 链/菱形/同步节点穿透/尾部收敛）：
    // 连续多轮不同列数的目标集（3列→2列→5列→1列→空集），每轮与"全新临时缓冲单次
    // 调用"逐位一致——覆盖 plain 特有的"当次调用 wordCount 寻址 + arena 惰性物化"
    // 复用路径，且行空间是压缩行（证明 plain 与压缩策略正交）。
    TEST_F(ShardReachabilityStressTest, PlainMatrixScratchReuseMatchesFreshCalls)
    {
        const ScopedEnvGuard plainGuard("REACHABILITY_PLAIN_MODE", "1");
        const ScopedEnvGuard modeGuard("REACHABILITY_COMPRESSED_MODE", "fold");
        TaskTransMem* task0 = AddTransMem(0U, 0x0U, 0x100U);
        TaskTransMem* task1 = AddTransMem(1U, 0x80U, 0x100U);
        TaskTransMem* task2 = AddTransMem(0U, 0x100U, 0x100U);
        TaskTransMem* task3 = AddTransMem(1U, 0x180U, 0x100U);
        TaskRecordAICPU* record = AddRecord(3U); // 尾部链中穿一个同步节点
        TaskTransMem* task4 = AddTransMem(0U, 0x200U, 0x100U);
        start_->AddChild(task0);
        task0->AddChild(task1);
        task0->AddChild(task2);
        task1->AddChild(task3);
        task2->AddChild(task3);
        task3->AddChild(record);
        record->AddChild(task4);

        ReachabilityShardBuilder builder;
        ASSERT_EQ(builder.Init(start_), HCCL_SUCCESS);
        ASSERT_EQ(builder.GetCompressedMode(), ReachabilityCompressedMode::FOLD);
        ASSERT_TRUE(builder.IsPlainMatrixEnabled());

        const std::vector<std::vector<NodeId>> targetSets = {
            {task0->GetNodeId(), task3->GetNodeId(), task4->GetNodeId()}, // 3 列
            {task1->GetNodeId(), task2->GetNodeId()},                     // 2 列
            {task0->GetNodeId(), task1->GetNodeId(), task2->GetNodeId(), task3->GetNodeId(),
             task4->GetNodeId()}, // 5 列
            {task4->GetNodeId()}, // 单列（链尾，热行少、冷目标行）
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
        ExpectPlainScratchInvariant(scratch, "after-plain-reuse");
    }

    // plain 矩阵 scratch 复用（随机压力形态：fold 压缩行 + 随机 DAG）：随机目标子集
    // 序列复用 scratch，每轮与全新调用逐位一致——覆盖任意热行组合与 arena 增长/复用
    // 路径（含同步节点被 fold 折叠后，压缩行上的惰性物化）。
    TEST_F(ShardReachabilityStressTest, PlainMatrixScratchReuseRandomSequenceMatchesFresh)
    {
        const ScopedEnvGuard plainGuard("REACHABILITY_PLAIN_MODE", "1");
        const ScopedEnvGuard modeGuard("REACHABILITY_COMPRESSED_MODE", "fold");
        for (uint32_t round = 0; round < 50; ++round) {
            std::mt19937 rng(round);
            const size_t nodeCount = 5 + rng() % 60;
            std::vector<TaskNode*> tasks;
            tasks.reserve(nodeCount);
            std::vector<NodeId> memIds;
            for (size_t i = 0; i < nodeCount; ++i) {
                const bool asRecord = (i > 0U) && (rng() % 4U == 0U);
                if (asRecord) {
                    tasks.push_back(AddRecord(static_cast<uint32_t>(i)));
                } else {
                    TaskTransMem* mem = AddTransMem(rng() % 4, rng() % 0x1000U, 0x100U);
                    tasks.push_back(mem);
                    memIds.push_back(mem->GetNodeId());
                }
            }
            start_->AddChild(tasks[0]);
            for (size_t i = 0; i + 1 < nodeCount; ++i) {
                tasks[i]->AddChild(tasks[i + 1]);
                const size_t extraEdges = rng() % 3U;
                for (size_t e = 0; e < extraEdges; ++e) {
                    const size_t j = i + 1 + rng() % (nodeCount - i - 1);
                    tasks[i]->AddChild(tasks[j]);
                }
            }

            ReachabilityShardBuilder builder;
            ASSERT_EQ(builder.Init(start_), HCCL_SUCCESS) << "round=" << round;

            ShardMatrixScratch scratch;
            for (uint32_t seq = 0; seq < 8U; ++seq) {
                std::vector<NodeId> subsetIds;
                for (const NodeId id : memIds) {
                    if (rng() % 2U == 0U) {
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
            ExpectPlainScratchInvariant(scratch, "round=" + std::to_string(round));

            nodes_.clear();
            start_ = AddMainStart();
        }
    }

    // plain 矩阵预分配：PrepareScratch 按行数建行级查找表 + 按最大列宽 reserve 虚拟
    // 空间（不触物理页），之后各较小列数分片复用零重建，结果与全新调用逐位一致；
    // 覆盖未初始化失败、零目标早退两个边界。行空间为 fold 压缩行（纯内存链两种
    // 口径行数一致）。
    TEST_F(ShardReachabilityStressTest, PlainMatrixPrepareScratchCoversAllShardSizes)
    {
        const ScopedEnvGuard plainGuard("REACHABILITY_PLAIN_MODE", "1");
        const ScopedEnvGuard modeGuard("REACHABILITY_COMPRESSED_MODE", "fold");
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
        ASSERT_EQ(builder.GetCompressedMode(), ReachabilityCompressedMode::FOLD);
        ASSERT_TRUE(builder.IsPlainMatrixEnabled());

        // 未初始化：PrepareScratch 必须失败。
        ReachabilityShardBuilder unpreparedBuilder;
        ShardMatrixScratch unpreparedScratch;
        EXPECT_NE(unpreparedBuilder.PrepareScratch(unpreparedScratch, 10U), HCCL_SUCCESS);

        // maxTargetCount=0：早退成功且不分配（rowCount 保持 0）。
        ShardMatrixScratch zeroScratch;
        ASSERT_EQ(builder.PrepareScratch(zeroScratch, 0U), HCCL_SUCCESS);
        ASSERT_EQ(zeroScratch.rowCount, 0U);

        // 预分配 200 列：行数 = 压缩行数（纯内存链 fold 不行折叠，200 个 TransMem 全是行），
        // 行级查找表（含 rowArenaOffset）一次建齐，stride 观察值一次到 4。
        ShardMatrixScratch scratch;
        ASSERT_EQ(builder.PrepareScratch(scratch, nodeCount), HCCL_SUCCESS);
        const size_t expectedStride = (nodeCount + 63U) / 64U;
        ASSERT_EQ(scratch.strideWords, expectedStride);
        ASSERT_EQ(scratch.rowCount, nodeCount);
        ASSERT_EQ(scratch.rowArenaOffset.size(), nodeCount);

        // 较小列数分片（130 → wordCount=3 < stride 4）：复用不重建，与全新调用逐位一致。
        const std::vector<NodeId> subset130(allIds.begin(), allIds.begin() + 130U);
        ReachabilityClosure reusedClosure130;
        ASSERT_EQ(builder.BuildClosureForNodes(subset130, reusedClosure130, scratch), HCCL_SUCCESS);
        ASSERT_EQ(scratch.strideWords, expectedStride);
        ReachabilityClosure freshClosure130;
        ASSERT_EQ(builder.BuildClosureForNodes(subset130, freshClosure130), HCCL_SUCCESS);
        ExpectClosuresEqual(reusedClosure130, freshClosure130, "plain-subset130");

        // 等宽分片（200 → wordCount=4）：复用零重建。
        ReachabilityClosure reusedClosureAll;
        ASSERT_EQ(builder.BuildClosureForNodes(allIds, reusedClosureAll, scratch), HCCL_SUCCESS);
        ASSERT_EQ(scratch.strideWords, expectedStride);
        ReachabilityClosure freshClosureAll;
        ASSERT_EQ(builder.BuildClosureForNodes(allIds, freshClosureAll), HCCL_SUCCESS);
        ExpectClosuresEqual(reusedClosureAll, freshClosureAll, "plain-all200");

        // 极小分片（2 列 → wordCount=1）：复用，结果一致。
        const std::vector<NodeId> subset2(allIds.begin(), allIds.begin() + 2U);
        ReachabilityClosure reusedClosure2;
        ASSERT_EQ(builder.BuildClosureForNodes(subset2, reusedClosure2, scratch), HCCL_SUCCESS);
        ASSERT_EQ(scratch.strideWords, expectedStride);
        ReachabilityClosure freshClosure2;
        ASSERT_EQ(builder.BuildClosureForNodes(subset2, freshClosure2), HCCL_SUCCESS);
        ExpectClosuresEqual(reusedClosure2, freshClosure2, "plain-subset2");

        ExpectPlainScratchInvariant(scratch, "after-plain-prepare-reuse");
    }

    // raw 定向形态：同步节点深链穿透（mem→record→record→record→mem）+ 同步枢纽
    // 扇入扇出——raw 的传播行包含全部同步节点，行数/边数取原图口径精确断言，
    // 闭包与稠密闭包逐位一致。
    TEST_F(ShardReachabilityStressTest, RawModeNonMemChainPenetrationMatchesDense)
    {
        const ScopedEnvGuard modeGuard("REACHABILITY_COMPRESSED_MODE", "raw");
        // 链1：memA → r1 → r2 → r3 → memB（同步节点深链穿透）。
        TaskTransMem* memA = AddTransMem(0U, 0x0U, 0x100U);
        TaskRecordAICPU* r1 = AddRecord(1U);
        TaskRecordAICPU* r2 = AddRecord(2U);
        TaskRecordAICPU* r3 = AddRecord(3U);
        TaskTransMem* memB = AddTransMem(0U, 0x1000U, 0x100U);
        start_->AddChild(memA);
        memA->AddChild(r1);
        r1->AddChild(r2);
        r2->AddChild(r3);
        r3->AddChild(memB);
        // 链2：memC → r4 → memD。
        TaskTransMem* memC = AddTransMem(0U, 0x2000U, 0x100U);
        TaskRecordAICPU* r4 = AddRecord(4U);
        TaskTransMem* memD = AddTransMem(0U, 0x3000U, 0x100U);
        start_->AddChild(memC);
        memC->AddChild(r4);
        r4->AddChild(memD);
        // 同步枢纽：memE/memF → r5 → memG/memH。
        TaskTransMem* memE = AddTransMem(0U, 0x4000U, 0x100U);
        TaskTransMem* memF = AddTransMem(0U, 0x5000U, 0x100U);
        TaskRecordAICPU* r5 = AddRecord(5U);
        TaskTransMem* memG = AddTransMem(0U, 0x6000U, 0x100U);
        TaskTransMem* memH = AddTransMem(0U, 0x7000U, 0x100U);
        start_->AddChild(memE);
        start_->AddChild(memF);
        memE->AddChild(r5);
        memF->AddChild(r5);
        r5->AddChild(memG);
        r5->AddChild(memH);

        ReachabilityShardBuilder builder;
        ASSERT_EQ(builder.Init(start_), HCCL_SUCCESS);
        EXPECT_EQ(builder.GetCompressedMode(), ReachabilityCompressedMode::RAW);
        // 行数 = 全图节点数（8 内存 + 5 同步 = 13；mainStart 属边界节点不进表，无压缩剔除）。
        EXPECT_EQ(builder.GetCompressedRowCount(), 13U);
        // 原图边：链1四条 + 链2两条 + 枢纽四条 = 10（mainStart 边不进 CSR，无折叠增殖）。
        EXPECT_EQ(builder.GetCompressedEdgeCount(), 10U);

        const std::vector<NodeId> memIds = {memA->GetNodeId(), memB->GetNodeId(), memC->GetNodeId(), memD->GetNodeId(),
                                            memE->GetNodeId(), memF->GetNodeId(), memG->GetNodeId(), memH->GetNodeId()};
        ExpectShardedClosureEqualsDense(builder, memIds);
    }

    // plain 矩阵并发安全：builder Init 后只读，多线程各自持有 scratch 并发构建不同
    // 目标子集的闭包（fold 压缩行 + 惰性物化矩阵），全部结果与稠密闭包逐位一致——
    // 钉住 plain 矩阵在压缩行空间上的线程安全契约。
    TEST_F(ShardReachabilityStressTest, PlainMatrixConcurrentClosuresMatchDense)
    {
        const ScopedEnvGuard plainGuard("REACHABILITY_PLAIN_MODE", "1");
        const ScopedEnvGuard modeGuard("REACHABILITY_COMPRESSED_MODE", "fold");
        std::mt19937 rng(42U);
        constexpr size_t nodeCount = 96; // 2/3 内存节点 + 1/3 同步节点
        std::vector<TaskNode*> tasks;
        tasks.reserve(nodeCount);
        std::vector<NodeId> memIds;
        for (size_t i = 0; i < nodeCount; ++i) {
            if (i > 0U && i % 3U == 2U) {
                tasks.push_back(AddRecord(static_cast<uint32_t>(i)));
            } else {
                TaskTransMem* mem = AddTransMem(rng() % 4, rng() % 0x1000U, 0x100U);
                tasks.push_back(mem);
                memIds.push_back(mem->GetNodeId());
            }
        }
        start_->AddChild(tasks[0]);
        for (size_t i = 0; i + 1 < nodeCount; ++i) {
            tasks[i]->AddChild(tasks[i + 1]);
            const size_t extraEdges = rng() % 3U;
            for (size_t e = 0; e < extraEdges; ++e) {
                const size_t j = i + 1 + rng() % (nodeCount - i - 1);
                tasks[i]->AddChild(tasks[j]);
            }
        }

        ReachabilityShardBuilder builder;
        ASSERT_EQ(builder.Init(start_), HCCL_SUCCESS);
        ASSERT_EQ(builder.GetCompressedMode(), ReachabilityCompressedMode::FOLD);
        ASSERT_TRUE(builder.IsPlainMatrixEnabled());
        ReachabilityClosure denseClosure;
        ASSERT_EQ(GenReachabilityClosure(start_, denseClosure), HCCL_SUCCESS);

        constexpr size_t threadCount = 4U;
        std::vector<char> oks(threadCount, 1); // 各线程只写自己的槽位
        std::vector<std::thread> threads;
        for (size_t t = 0; t < threadCount; ++t) {
            threads.emplace_back([&builder, &denseClosure, &memIds, &oks, t]() {
                std::mt19937 threadRng(1000U + static_cast<uint32_t>(t));
                ShardMatrixScratch scratch; // 每线程独立 scratch（契约：禁止跨线程共享）
                for (uint32_t seq = 0; seq < 4U; ++seq) {
                    std::vector<NodeId> subset;
                    for (const NodeId id : memIds) {
                        if (threadRng() % 2U == 0U) {
                            subset.push_back(id);
                        }
                    }
                    ReachabilityClosure closure;
                    if (builder.BuildClosureForNodes(subset, closure, scratch) != HCCL_SUCCESS) {
                        oks[t] = 0;
                        return;
                    }
                    for (const NodeId fromId : subset) {
                        for (const NodeId toId : subset) {
                            bool denseReachable = false;
                            bool shardedReachable = false;
                            if (IsReachable(denseClosure, fromId, toId, denseReachable) != HCCL_SUCCESS
                                || IsReachable(closure, fromId, toId, shardedReachable) != HCCL_SUCCESS
                                || denseReachable != shardedReachable) {
                                oks[t] = 0;
                                return;
                            }
                        }
                    }
                }
            });
        }
        for (std::thread& thread : threads) {
            thread.join();
        }
        for (size_t t = 0; t < threadCount; ++t) {
            EXPECT_EQ(oks[t], 1) << "thread=" << t;
        }
    }

    // raw 是显式模式、绕过 auto 阈值：大图（节点数 ≥ HUB_AUTO_MIN_GRAPH_NODES）在
    // auto 下会落 hub，但显式 raw 优先——行数仍取全图口径，闭包抽样与 dense 逐位一致。
    TEST_F(ShardReachabilityStressTest, RawModeBypassesAutoThresholdOnLargeGraph)
    {
        const ScopedEnvGuard modeGuard("REACHABILITY_COMPRESSED_MODE", "raw");
        constexpr size_t chainCount = HUB_AUTO_MIN_GRAPH_NODES + 8U;
        std::vector<TaskTransMem*> chain;
        chain.reserve(chainCount);
        for (size_t i = 0; i < chainCount; ++i) {
            chain.push_back(AddTransMem(0U, 0x100000U + i * 0x100U, 0x100U));
        }
        start_->AddChild(chain[0]);
        for (size_t i = 0; i + 1 < chainCount; ++i) {
            chain[i]->AddChild(chain[i + 1]);
        }

        ReachabilityShardBuilder builder;
        ASSERT_EQ(builder.Init(start_), HCCL_SUCCESS);
        EXPECT_EQ(builder.GetCompressedMode(), ReachabilityCompressedMode::RAW);
        EXPECT_EQ(builder.GetHubRowCount(), 0U);
        EXPECT_EQ(builder.GetCompressedRowCount(), chainCount);
        EXPECT_EQ(builder.GetCompressedEdgeCount(), chainCount - 1U);

        // 抽样裁判：链首/链中/链尾三个节点的可达性与 dense 逐位一致。
        ExpectShardedClosureEqualsDense(
            builder, {chain.front()->GetNodeId(), chain[chainCount / 2U]->GetNodeId(), chain.back()->GetNodeId()});
    }

    // plain 矩阵开关不影响 auto 分流：大图只设 PLAIN_MODE=1 时阶段一仍按 auto 落地
    // hub（正交性的反向验证——矩阵策略不劫持压缩策略），闭包抽样与 dense 逐位一致。
    TEST_F(ShardReachabilityStressTest, PlainMatrixKeepsAutoRoutingOnLargeGraph)
    {
        const ScopedEnvGuard plainGuard("REACHABILITY_PLAIN_MODE", "1");
        constexpr size_t chainCount = HUB_AUTO_MIN_GRAPH_NODES + 8U;
        std::vector<TaskTransMem*> chain;
        chain.reserve(chainCount);
        for (size_t i = 0; i < chainCount; ++i) {
            chain.push_back(AddTransMem(0U, 0x100000U + i * 0x100U, 0x100U));
        }
        start_->AddChild(chain[0]);
        for (size_t i = 0; i + 1 < chainCount; ++i) {
            chain[i]->AddChild(chain[i + 1]);
        }

        ReachabilityShardBuilder builder;
        ASSERT_EQ(builder.Init(start_), HCCL_SUCCESS);
        EXPECT_EQ(builder.GetCompressedMode(), ReachabilityCompressedMode::HUB); // auto 大图落 hub
        EXPECT_TRUE(builder.IsPlainMatrixEnabled());
        // 纯内存链：无同步节点可成 hub，行数 = 内存节点数（两种口径一致）。
        EXPECT_EQ(builder.GetHubRowCount(), 0U);
        EXPECT_EQ(builder.GetCompressedRowCount(), chainCount);
        EXPECT_EQ(builder.GetCompressedEdgeCount(), chainCount - 1U);

        // 抽样裁判：链首/链中/链尾三个节点的可达性与 dense 逐位一致。
        ExpectShardedClosureEqualsDense(
            builder, {chain.front()->GetNodeId(), chain[chainCount / 2U]->GetNodeId(), chain.back()->GetNodeId()});
    }

    // 稀疏 NodeId 裁判：可达集 id 带空洞（生产 AIV 图存在 mainStart 不可达节点，
    // 可达 id 只是全图 id 空间的子集）时 Init 必须容忍空洞，且闭包与 dense 逐位一致。
    // nodes 直索引下空洞槽为 nullptr 哨兵，槽位存在性检查等价于"不在可达集合"。
    TEST_F(ShardReachabilityStressTest, SparseNodeIdGraphMatchesDense)
    {
        // 主链 start -> A -> B，B 的 id 跳号留出空洞槽（模拟 AIV 不可达节点占 id）。
        TaskTransMem* taskA = AddTransMem(0U, 0x0U, 0x100U);
        TaskTransMem* taskB = AddTransMem(0U, 0x80U, 0x100U);
        start_->AddChild(taskA);
        taskA->AddChild(taskB);
        taskB->SetNodeId(taskB->GetNodeId() + 5); // id 跳号：可达 id = {0, 6}，1~5 为空洞

        ReachabilityShardBuilder builder;
        ASSERT_EQ(builder.Init(start_), HCCL_SUCCESS);
        EXPECT_EQ(builder.GetNodeCount(), 2U); // 实际可达节点数不含空洞槽
        ExpectShardedClosureEqualsDense(builder, {taskA->GetNodeId(), taskB->GetNodeId()});
    }

    // 重复 NodeId 裁判：两个不同节点共享同一 id 时 Init 必须失败
    // （等价旧 map insert 判重语义，直索引下由槽位占用/指针一致性捕获）。
    TEST_F(ShardReachabilityStressTest, DuplicateNodeIdRejected)
    {
        TaskTransMem* taskA = AddTransMem(0U, 0x0U, 0x100U);
        TaskTransMem* taskB = AddTransMem(0U, 0x80U, 0x100U);
        start_->AddChild(taskA);
        taskA->AddChild(taskB);
        taskB->SetNodeId(taskA->GetNodeId()); // 伪造重复 id

        ReachabilityShardBuilder builder;
        EXPECT_NE(builder.Init(start_), HCCL_SUCCESS);
    }

    // 负 NodeId 裁判：非起始节点携带负 id 时 Init 必须失败（与历史行为一致，
    // 直索引下负 id 无法作为合法下标）。
    TEST_F(ShardReachabilityStressTest, NegativeNodeIdRejected)
    {
        TaskTransMem* taskA = AddTransMem(0U, 0x0U, 0x100U);
        start_->AddChild(taskA);
        taskA->SetNodeId(INVALID_NODE_ID); // 伪造负 id

        ReachabilityShardBuilder builder;
        EXPECT_EQ(builder.Init(start_), HCCL_E_PARA);
    }
} // namespace
} // namespace HcclSim
