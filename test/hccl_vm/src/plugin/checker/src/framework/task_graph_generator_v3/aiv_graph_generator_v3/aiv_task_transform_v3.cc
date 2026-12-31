/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aiv_task_transform_v3.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <deque>
#include <limits>
#include <map>
#include <memory>
#include <queue>
#include <set>
#include <sstream>
#include <thread>
#include <unordered_map>
#include <utility>

#include "aiv_snapshot_json_loader_v3.h"
#include "sim_log.h"
#include "stage_timer.h"
#include "utils/error_codes.h"

namespace HcclSim {
namespace TaskGraphGeneratorV3 {
    namespace {
        constexpr uint32_t PIPE_S = 0U;
        constexpr uint32_t PIPE_MTE2 = 1U;
        constexpr uint32_t PIPE_MTE3 = 2U;
        constexpr uint32_t PIPE_ALL = 3U;
        // AIV_PIPE_NUM / URMA_QUEUE_ID_FLAG / URMA_QUEUE_ID_MAX 统一取自 task_def_v3.h
        // 共享常量（queueId 编码唯一口径），本文件不再持有副本。
        constexpr uint64_t AIV_URMA_NOTIFY_BYTES = 8ULL;

        using AivExpandClock = std::chrono::steady_clock;

        struct AivNodeRecord {
            NodeId nodeId{INVALID_NODE_ID};
            const AivRuntimeTaskV3* task{nullptr};
            uint64_t order{0};
        };

        struct AivLaunchContext {
            TaskGraphGeneratorV3* graph{nullptr};
            StorageManager* storage{nullptr};
            TaskAivGraph* placeholder{nullptr};
            AivRuntimeTaskSnapshotV3 snapshot;
            NodeId headNodeId{INVALID_NODE_ID};
            NodeId endNodeId{INVALID_NODE_ID};
            std::unordered_map<uint32_t, AivNodeRecord> taskIdToNode;
            std::vector<NodeId> internalNodeIds;
            std::set<NodeId> inactiveNodeIds;
            std::unordered_map<NodeId, std::vector<uint32_t>> cpGmMergeSourceTaskIds;
            uint32_t nextSyntheticTaskId{0};
            size_t setWaitEdgeCount{0};
            size_t pipeBarrierMergeCount{0};
            size_t syncAllMergeCount{0};
            size_t taskJsonTotalTaskCount{0};
            size_t dagNodeCountBeforeCpGmMerge{0};
            size_t dagNodeCountAfterCpGmMerge{0};
            size_t cpGmLoopMergeCount{0};
            size_t cpGmMergedIterationCount{0};
            size_t cpGmMergedOriginalNodeCount{0};
            size_t cpGmGeneratedNodeCount{0};
            size_t cpGmInactiveNodeCount{0};
            size_t cpGmLoopSkipCount{0};
            // URMA 计数审计不一致次数：只进日志与汇总，不参与任何判定。
            size_t urmaCountMismatchCount{0};
            // 各展开阶段耗时/内存记录，展开结束时汇总进 AivGraphGenerateOutputV3。
            std::vector<StageRecord> stageStats;
        };

        // 本 launch 的内部节点由 graph 连续分配 NodeId，集合状态可直接按局部下标索引。
        class AivLocalNodeIndex {
        public:
            explicit AivLocalNodeIndex(const std::vector<NodeId>& internalNodeIds)
                : firstNodeId_(internalNodeIds.front()),
                  nodeCount_(internalNodeIds.size())
            {}

            bool Contains(NodeId nodeId) const
            {
                return nodeId >= firstNodeId_ && static_cast<size_t>(nodeId - firstNodeId_) < nodeCount_;
            }
            size_t Index(NodeId nodeId) const { return static_cast<size_t>(nodeId - firstNodeId_); }
            NodeId NodeAt(size_t index) const { return firstNodeId_ + static_cast<NodeId>(index); }
            size_t Size() const { return nodeCount_; }

        private:
            NodeId firstNodeId_;
            size_t nodeCount_;
        };

        struct SetWaitKey {
            RankId rankId{INVALID_RANK_ID};
            uint64_t launchIdx{0};
            uint32_t blockId{0};
            uint32_t srcPipe{0};
            uint32_t dstPipe{0};
            int32_t eventId{0};

            bool operator<(const SetWaitKey& rhs) const
            {
                if (rankId != rhs.rankId) {
                    return rankId < rhs.rankId;
                }
                if (launchIdx != rhs.launchIdx) {
                    return launchIdx < rhs.launchIdx;
                }
                if (blockId != rhs.blockId) {
                    return blockId < rhs.blockId;
                }
                if (srcPipe != rhs.srcPipe) {
                    return srcPipe < rhs.srcPipe;
                }
                if (dstPipe != rhs.dstPipe) {
                    return dstPipe < rhs.dstPipe;
                }
                return eventId < rhs.eventId;
            }
        };

        struct FlagCellState {
            int32_t currentValue{0};
            std::vector<NodeId> producerNodes;
        };

        struct MergeGroup {
            std::vector<NodeId> memberNodeIds;
            std::vector<uint32_t> memberTaskIds;
            std::vector<uint32_t> memberPipes;
            uint64_t topoOrder{0};
            uint32_t blockId{0};
            uint32_t pipeType{std::numeric_limits<uint32_t>::max()};
            uint32_t syncRound{std::numeric_limits<uint32_t>::max()};
        };

        using CpGmIter = std::array<TaskNode*, 6>;

        struct CpGmLoopGather {
            std::vector<CpGmIter> templateLoop;
            std::array<TaskNode*, 6> merged{};
        };

        uint64_t ElapsedNs(AivExpandClock::time_point start, AivExpandClock::time_point end)
        {
            return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count());
        }

        uint64_t TimePointNs(AivExpandClock::time_point time)
        {
            return static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(time.time_since_epoch()).count());
        }

        bool IsValidPipe(uint32_t pipe) { return pipe < AIV_PIPE_NUM; }

        TaskPosition MakeAivPosition(
            DeviceId deviceId, RankId rankId, uint64_t launchIdx, uint32_t blockId, uint32_t pipe, uint32_t taskId,
            OperatorId operatorId, StorageManager* storage, const TaskPosition& sourcePosition)
        {
            TaskPosition position;
            position.operatorId = operatorId;
            position.commHash = sourcePosition.commHash;
            position.opIter = sourcePosition.opIter;
            position.isAivSendRecv = sourcePosition.isAivSendRecv;
            // GetCheckerParam 返回 const 引用：这里只取 commId，绝不能按值拷贝整份
            // CheckerParam —— 1024p 下其 all2all 标签表达到 8MB，按节点拷贝
            // （每 launch ~11 万节点）会让 AIV 展开耗时增加数十秒。
            position.commId = storage == nullptr ? CheckerParam{}.commId : storage->GetCheckerParam(operatorId).commId;
            position.deviceId = deviceId;
            position.rankId = rankId;
            position.streamId = INVALID_STREAM_ID;
            position.launchIdx = launchIdx;
            position.blockId = blockId;
            position.pipe = pipe;
            position.taskId = taskId;
            const uint32_t queueBlockId = blockId == std::numeric_limits<uint32_t>::max() ? 0U : blockId;
            const uint32_t queuePipe = IsValidPipe(pipe) ? pipe : 0U;
            // queueId 只表达"设备内某 block 的某条 pipe"，不再编码 launch：
            // 不同 launch 的同一 (block, pipe) 落在同一个 queueId 上，DFX 按队列分行时天然横向对齐；
            // launch 由 position.launchIdx 独立表达（校验不以 queueId 区分 launch）。
            position.queueId = static_cast<QueueId>(static_cast<uint64_t>(queueBlockId) * AIV_PIPE_NUM + queuePipe);
            return position;
        }

        TaskPosition MakeUrmaPosition(
            DeviceId deviceId, RankId rankId, uint64_t launchIdx, uint32_t blockId, uint32_t taskId,
            uint64_t channelQueueId, OperatorId operatorId, StorageManager* storage, const TaskPosition& sourcePosition)
        {
            TaskPosition position = MakeAivPosition(
                deviceId, rankId, launchIdx, blockId, PIPE_ALL, taskId, operatorId, storage, sourcePosition);
            // channel 队列同样不带 launch：同一通道号跨 launch 对齐。
            position.queueId = URMA_QUEUE_ID_FLAG | (static_cast<uint32_t>(channelQueueId) & URMA_QUEUE_ID_MAX);
            // pipe 只对 AIV 的三条 pipe 有意义；channel 任务由 URMA 硬件执行，不落在任何 AIV pipe 上。
            position.pipe = std::numeric_limits<uint32_t>::max();
            return position;
        }

        MemType ConvertAivMemType(AivBufferTypeV3 bufferType)
        {
            switch (bufferType) {
                case AivBufferTypeV3::INPUT:
                    return MemType::INPUT;
                case AivBufferTypeV3::OUTPUT:
                    return MemType::OUTPUT;
                case AivBufferTypeV3::CCL:
                    return MemType::CCL;
                case AivBufferTypeV3::UB:
                    return MemType::AIV_UB;
                case AivBufferTypeV3::AIV_COMM:
                    return MemType::AIV_COMM;
                default:
                    return MemType::INVALID;
            }
        }

        MemSlice ConvertAivSlice(const AivDataSliceV3& slice)
        {
            MemSlice result;
            result.deviceId = slice.deviceId;
            result.rankId = INVALID_RANK_ID;
            result.memType = ConvertAivMemType(slice.type);
            result.offset = slice.offset;
            result.len = slice.size;
            result.rawAddr = slice.virtualAddr;
            return result;
        }

        SetWaitKey MakeSetWaitKey(const TaskNode& node, const AivPipeEvent& event)
        {
            const TaskPosition& position = node.GetPosition();
            return SetWaitKey{position.deviceId, position.launchIdx, position.blockId,
                              event.srcPipe,     event.dstPipe,      event.eventId};
        }

        AivFlagCellKey MakeFlagCellKey(const TaskNode& node, const AivFlagSync& flag)
        {
            return MakeAivFlagCellKey(node.GetPosition(), flag.flagOwnerDevice, flag.commInfoOffset);
        }

        std::unique_ptr<TaskNode> TranslateAivRuntimeTask(const AivRuntimeTaskV3& task)
        {
            switch (task.taskType) {
                case AivRuntimeTaskTypeV3::MEM_COPY: {
                    const MemSlice src = ConvertAivSlice(task.src);
                    const MemSlice dst = ConvertAivSlice(task.dst);
                    return std::make_unique<TaskTransMem>(src, dst, ProtocolType::SDMA);
                }
                case AivRuntimeTaskTypeV3::REDUCE: {
                    const MemSlice src = ConvertAivSlice(task.src);
                    const MemSlice dst = ConvertAivSlice(task.dst);
                    auto node = std::make_unique<TaskReduce>(
                        src, dst, static_cast<uint8_t>(task.dataType), static_cast<uint8_t>(task.reduceOp),
                        ProtocolType::SDMA);
                    return node;
                }
                case AivRuntimeTaskTypeV3::COMPUTE: {
                    const MemSlice src = ConvertAivSlice(task.src);
                    const MemSlice dst = ConvertAivSlice(task.dst);
                    auto node = std::make_unique<TaskReduce>(
                        src, dst, static_cast<uint8_t>(task.dataType), static_cast<uint8_t>(task.reduceOp),
                        ProtocolType::SDMA);
                    return node;
                }
                case AivRuntimeTaskTypeV3::SET_FLAG: {
                    AivPipeEvent event;
                    event.srcPipe = task.srcPipe;
                    event.dstPipe = task.dstPipe;
                    event.eventId = task.eventId;
                    return std::make_unique<TaskAivSetFlag>(event);
                }
                case AivRuntimeTaskTypeV3::WAIT_FLAG: {
                    AivPipeEvent event;
                    event.srcPipe = task.srcPipe;
                    event.dstPipe = task.dstPipe;
                    event.eventId = task.eventId;
                    return std::make_unique<TaskAivWaitFlag>(event);
                }
                case AivRuntimeTaskTypeV3::PIPE_BARRIER: {
                    AivBarrierInfo info;
                    info.pipeType = task.pipeType;
                    info.memberTaskIds = task.barrierGroupTaskIds;
                    return std::make_unique<TaskAivPipeBarrier>(std::move(info));
                }
                case AivRuntimeTaskTypeV3::SYNC_ALL: {
                    AivSyncAllInfo info;
                    info.syncRound = task.syncRound;
                    return std::make_unique<TaskAivSyncAll>(std::move(info));
                }
                case AivRuntimeTaskTypeV3::SEND_FLAG: {
                    AivFlagSync flag;
                    flag.flagOwnerDevice = task.flagBuffer.deviceId;
                    flag.commInfoOffset = task.flagBuffer.offset;
                    flag.value = task.flagValue;
                    flag.width = static_cast<uint32_t>(task.flagBuffer.size);
                    return std::make_unique<TaskAivSendFlag>(flag);
                }
                case AivRuntimeTaskTypeV3::RECV_FLAG: {
                    AivFlagSync flag;
                    flag.flagOwnerDevice = task.flagBuffer.deviceId;
                    flag.commInfoOffset = task.flagBuffer.offset;
                    flag.value = task.flagValue;
                    flag.width = static_cast<uint32_t>(task.flagBuffer.size);
                    flag.clearAfter = task.clearAfter;
                    return std::make_unique<TaskAivRecvFlag>(flag);
                }
                case AivRuntimeTaskTypeV3::TRANS_VALUE: {
                    const MemSlice dst = ConvertAivSlice(task.urmaDst);
                    return std::make_unique<TaskAivUrmaTransValue>(
                        dst, task.urmaValue, task.urmaValueSize, task.targetRank);
                }
                case AivRuntimeTaskTypeV3::COMMIT_START:
                    return std::make_unique<TaskAivUrmaBoundary>(TaskType::AIV_URMA_COMMIT_START, task.channelHandle);
                case AivRuntimeTaskTypeV3::COMMIT_END:
                    return std::make_unique<TaskAivUrmaBoundary>(TaskType::AIV_URMA_COMMIT_END, task.channelHandle);
                case AivRuntimeTaskTypeV3::DRAIN_START:
                    return std::make_unique<TaskAivUrmaBoundary>(TaskType::AIV_URMA_DRAIN_START, task.channelHandle);
                case AivRuntimeTaskTypeV3::DRAIN_END:
                    return std::make_unique<TaskAivUrmaBoundary>(TaskType::AIV_URMA_DRAIN_END, task.channelHandle);
                default:
                    return nullptr;
            }
        }

        constexpr size_t AIV_PREPARE_BATCH_SIZE = 48U;

        using AivPreparedTaskNodes = std::vector<std::unique_ptr<TaskNode>>;

        struct AivPreparedBlockNodes {
            AivPreparedTaskNodes scalarTasks;
            AivPreparedTaskNodes mte2Tasks;
            AivPreparedTaskNodes mte3Tasks;
        };

        enum class AivPrepareStage {
            LOAD_SNAPSHOT,
            PIPE_TRANSLATION,
            URMA_TRANSLATION,
        };

        struct AivPrepareInterval {
            uint64_t beginNs{0};
            uint64_t endNs{0};
            bool valid{false};
        };

        struct AivPreparedGraph {
            const AivPrepareInterval& GetInterval(AivPrepareStage stage) const
            {
                switch (stage) {
                    case AivPrepareStage::LOAD_SNAPSHOT:
                        return loadInterval;
                    case AivPrepareStage::PIPE_TRANSLATION:
                        return pipeTranslationInterval;
                    case AivPrepareStage::URMA_TRANSLATION:
                        return urmaTranslationInterval;
                }
                return loadInterval;
            }

            AivRuntimeTaskSnapshotV3 snapshot;
            HcclResult loadResult{HCCL_SUCCESS};
            std::string errorMessage;
            uint64_t loadNs{0};
            AivPrepareInterval loadInterval;
            uint64_t pipeTranslationNs{0};
            AivPrepareInterval pipeTranslationInterval;
            uint64_t urmaTranslationNs{0};
            AivPrepareInterval urmaTranslationInterval;
            std::vector<AivPreparedBlockNodes> blocks;
            std::vector<AivPreparedTaskNodes> urmaChannels;
        };

        struct AivPreparedCostGuard {
            std::vector<StageRecord>& stageStats;
            uint64_t costNs;

            ~AivPreparedCostGuard()
            {
                if (!stageStats.empty()) {
                    stageStats.back().costNs += costNs;
                }
            }
        };

        uint64_t
        CalculatePrepareIntervalUnionNs(const std::vector<AivPreparedGraph>& preparedBatch, AivPrepareStage stage)
        {
            std::vector<std::pair<uint64_t, uint64_t>> intervals;
            intervals.reserve(preparedBatch.size());
            for (const AivPreparedGraph& prepared : preparedBatch) {
                const AivPrepareInterval& interval = prepared.GetInterval(stage);
                if (interval.valid && interval.endNs >= interval.beginNs) {
                    intervals.emplace_back(interval.beginNs, interval.endNs);
                }
            }
            std::sort(intervals.begin(), intervals.end());

            uint64_t unionNs = 0;
            uint64_t currentBegin = 0;
            uint64_t currentEnd = 0;
            bool hasCurrent = false;
            for (const auto& interval : intervals) {
                if (!hasCurrent || interval.first > currentEnd) {
                    if (hasCurrent) {
                        unionNs += currentEnd - currentBegin;
                    }
                    currentBegin = interval.first;
                    currentEnd = interval.second;
                    hasCurrent = true;
                } else {
                    currentEnd = std::max(currentEnd, interval.second);
                }
            }
            if (hasCurrent) {
                unionNs += currentEnd - currentBegin;
            }
            return unionNs;
        }

        void PrepareAivTaskNodes(const std::vector<AivRuntimeTaskV3>& tasks, AivPreparedTaskNodes& nodes)
        {
            nodes.resize(tasks.size());
            for (size_t taskIndex = 0; taskIndex < tasks.size(); ++taskIndex) {
                nodes[taskIndex] = TranslateAivRuntimeTask(tasks[taskIndex]);
            }
        }

        void PrepareOneAivGraph(TaskAivGraph* aivGraph, AivPreparedGraph& result)
        {
            if (aivGraph == nullptr) {
                result.loadResult = HCCL_E_PTR;
                return;
            }

            AivSnapshotJsonLoaderV3 loader;
            const auto loadStart = AivExpandClock::now();
            result.loadInterval.beginNs = TimePointNs(loadStart);
            result.loadResult = loader.LoadByDeviceAndLaunch(
                aivGraph->GetDeviceId(), aivGraph->GetLaunchIdx(), result.snapshot, result.errorMessage);
            const auto loadEnd = AivExpandClock::now();
            result.loadInterval.endNs = TimePointNs(loadEnd);
            result.loadNs = ElapsedNs(loadStart, loadEnd);
            result.loadInterval.valid = true;
            if (result.loadResult != HCCL_SUCCESS) {
                return;
            }

            const auto pipeTranslationStart = AivExpandClock::now();
            result.pipeTranslationInterval.beginNs = TimePointNs(pipeTranslationStart);
            result.blocks.resize(result.snapshot.blocks.size());
            for (size_t blockIndex = 0; blockIndex < result.snapshot.blocks.size(); ++blockIndex) {
                const AivRuntimeBlockSnapshotV3& block = result.snapshot.blocks[blockIndex];
                AivPreparedBlockNodes& nodes = result.blocks[blockIndex];
                PrepareAivTaskNodes(block.scalarTasks, nodes.scalarTasks);
                PrepareAivTaskNodes(block.mte2Tasks, nodes.mte2Tasks);
                PrepareAivTaskNodes(block.mte3Tasks, nodes.mte3Tasks);
            }
            const auto pipeTranslationEnd = AivExpandClock::now();
            result.pipeTranslationInterval.endNs = TimePointNs(pipeTranslationEnd);
            result.pipeTranslationNs = ElapsedNs(pipeTranslationStart, pipeTranslationEnd);
            result.pipeTranslationInterval.valid = true;

            const auto urmaTranslationStart = AivExpandClock::now();
            result.urmaTranslationInterval.beginNs = TimePointNs(urmaTranslationStart);
            result.urmaChannels.resize(result.snapshot.urmaChannels.size());
            for (size_t channelIndex = 0; channelIndex < result.snapshot.urmaChannels.size(); ++channelIndex) {
                PrepareAivTaskNodes(
                    result.snapshot.urmaChannels[channelIndex].tasks, result.urmaChannels[channelIndex]);
            }
            const auto urmaTranslationEnd = AivExpandClock::now();
            result.urmaTranslationInterval.endNs = TimePointNs(urmaTranslationEnd);
            result.urmaTranslationNs = ElapsedNs(urmaTranslationStart, urmaTranslationEnd);
            result.urmaTranslationInterval.valid = true;
        }

        HcclResult AddEdge(TaskGraphGeneratorV3* graph, NodeId parent, NodeId child)
        {
            if (graph == nullptr) {
                return HCCL_E_PTR;
            }
            if (parent == child) {
                return HCCL_SUCCESS;
            }
            return graph->AddEdge(parent, child);
        }

        bool IsInactive(const AivLaunchContext& ctx, NodeId nodeId) { return ctx.inactiveNodeIds.count(nodeId) != 0; }

        HcclResult RewireGroupMember(TaskGraphGeneratorV3* graph, NodeId memberNodeId, NodeId mergeNodeId)
        {
            if (graph == nullptr) {
                return HCCL_E_PTR;
            }
            TaskNode* member = graph->GetNode(memberNodeId);
            if (member == nullptr) {
                return HCCL_E_PTR;
            }

            std::vector<TaskNode*> parents = member->GetParents();
            std::vector<TaskNode*> children = member->GetChildren();
            for (TaskNode* parent : parents) {
                if (parent == nullptr || parent->GetNodeId() == mergeNodeId) {
                    continue;
                }
                HcclResult ret = graph->RemoveEdge(parent->GetNodeId(), memberNodeId);
                if (ret != HCCL_SUCCESS) {
                    return ret;
                }
                ret = AddEdge(graph, parent->GetNodeId(), mergeNodeId);
                if (ret != HCCL_SUCCESS) {
                    return ret;
                }
            }

            for (TaskNode* child : children) {
                if (child == nullptr || child->GetNodeId() == mergeNodeId) {
                    continue;
                }
                HcclResult ret = graph->RemoveEdge(memberNodeId, child->GetNodeId());
                if (ret != HCCL_SUCCESS) {
                    return ret;
                }
                ret = AddEdge(graph, mergeNodeId, child->GetNodeId());
                if (ret != HCCL_SUCCESS) {
                    return ret;
                }
            }
            return HCCL_SUCCESS;
        }

        HcclResult ValidateSnapshot(const AivLaunchContext& ctx)
        {
            if (ctx.storage == nullptr || ctx.placeholder == nullptr) {
                return HCCL_E_PTR;
            }
            const CheckerParam param = ctx.storage->GetCheckerParam(ctx.placeholder->GetOperatorId());
            if (ctx.snapshot.rankSize != 0 && param.rankSize != 0 && ctx.snapshot.rankSize != param.rankSize) {
                HCCL_VM_ERROR(
                    "{} The AIV snapshot was captured for a different rank count than the current "
                    "checker input, rankId={}, launchId={}, snapshotRankCount={}, currentRankCount={}, snapshotFile={}",
                    MakeErrorCodeText(ErrorCode::GRAPH_SNAPSHOT_MISMATCH), ctx.placeholder->GetDeviceId(),
                    ctx.placeholder->GetLaunchIdx(), ctx.snapshot.rankSize, param.rankSize, ctx.snapshot.filePath);
                return HCCL_E_PARA;
            }
            return HCCL_SUCCESS;
        }

        HcclResult UpdateAivBufferSize(
            uint64_t snapshotSize, const char* fieldName, const AivLaunchContext& ctx, uint64_t& bufferSize)
        {
            if (snapshotSize == 0) {
                return HCCL_SUCCESS;
            }
            if (bufferSize == 0) {
                bufferSize = snapshotSize;
                return HCCL_SUCCESS;
            }
            if (bufferSize == snapshotSize) {
                return HCCL_SUCCESS;
            }

            HCCL_VM_ERROR(
                "{} AIV buffer size is inconsistent across snapshots, field={}, rankId={}, "
                "launchId={}, expectedSize={}, actualSize={}, expectedSource=firstNonZeroSnapshot, snapshotFile={}",
                MakeErrorCodeText(ErrorCode::GRAPH_SNAPSHOT_MISMATCH), fieldName, ctx.placeholder->GetDeviceId(),
                ctx.placeholder->GetLaunchIdx(), bufferSize, snapshotSize, ctx.snapshot.filePath);
            return HCCL_E_PARA;
        }

        HcclResult AppendRuntimeTask(
            AivLaunchContext& ctx, const AivRuntimeTaskV3& task, uint32_t pipe, std::unique_ptr<TaskNode>& node,
            uint64_t order, NodeId& nodeId)
        {
            if (node == nullptr) {
                HCCL_VM_ERROR(
                    "{} One AIV runtime task type is not supported, "
                    "rankId={}, launchId={}, taskId={}, taskType={}, snapshotFile={}",
                    MakeErrorCodeText(ErrorCode::GRAPH_UNSUPPORTED), ctx.placeholder->GetDeviceId(),
                    ctx.placeholder->GetLaunchIdx(), task.taskId, static_cast<uint32_t>(task.taskType),
                    ctx.snapshot.filePath);
                return HCCL_E_NOT_SUPPORT;
            }

            const DeviceId taskDeviceId = task.deviceId == INVALID_DEVICE_ID ? ctx.snapshot.deviceId : task.deviceId;
            // pipe 一律以任务实际所在的 FIFO 链为准(listPipe):queueId 从该 pipe 派生,
            // 保证“同 queueId 必然同链”,内存冲突校验的同队列剪枝才有依据。
            // 快照缺失 curPipe 时采用 listPipe 回填(视为该链任务),语义与链归属一致。
            const TaskPosition position = MakeAivPosition(
                taskDeviceId, task.rankId, ctx.placeholder->GetLaunchIdx(), task.blockId, pipe, task.taskId,
                ctx.placeholder->GetOperatorId(), ctx.storage, ctx.placeholder->GetPosition());
            HcclResult ret = ctx.graph->AppendGeneratedNode(std::move(node), position, nodeId);
            if (ret != HCCL_SUCCESS) {
                return ret;
            }

            ctx.internalNodeIds.push_back(nodeId);
            ctx.taskIdToNode[task.taskId] = AivNodeRecord{nodeId, &task, order};
            return HCCL_SUCCESS;
        }

        HcclResult AppendPipeTasks(
            AivLaunchContext& ctx, const std::vector<AivRuntimeTaskV3>& tasks, uint32_t listPipe,
            AivPreparedTaskNodes& nodes, NodeId headNodeId, uint64_t& order, std::vector<NodeId>& tailNodes)
        {
            NodeId prevNodeId = INVALID_NODE_ID;
            for (size_t taskIndex = 0; taskIndex < tasks.size(); ++taskIndex) {
                const AivRuntimeTaskV3& task = tasks[taskIndex];
                // 一致性校验:快照明确给出 curPipe 时必须与所在数组(链)一致,否则 queueId 与
                // 实际 FIFO 链会错位,破坏“同 queueId 必然同链”的剪枝前提,直接拒绝该快照。
                if (IsValidPipe(task.curPipe) && task.curPipe != listPipe) {
                    HCCL_VM_ERROR(
                        "{} AIV task curPipe does not match its pipe task array, rankId={}, launchId={}, "
                        "taskId={}, curPipe={}, arrayPipe={}, snapshotFile={}",
                        MakeErrorCodeText(ErrorCode::GRAPH_SNAPSHOT_MISMATCH), ctx.placeholder->GetDeviceId(),
                        ctx.placeholder->GetLaunchIdx(), task.taskId, task.curPipe, listPipe, ctx.snapshot.filePath);
                    return HCCL_E_PARA;
                }
                const uint32_t effectivePipe = IsValidPipe(task.curPipe) ? task.curPipe : listPipe;
                NodeId currNodeId = INVALID_NODE_ID;
                HcclResult ret = AppendRuntimeTask(ctx, task, effectivePipe, nodes[taskIndex], order++, currNodeId);
                if (ret != HCCL_SUCCESS) {
                    return ret;
                }
                ret = (prevNodeId == INVALID_NODE_ID) ? AddEdge(ctx.graph, headNodeId, currNodeId) :
                                                        AddEdge(ctx.graph, prevNodeId, currNodeId);
                if (ret != HCCL_SUCCESS) {
                    return ret;
                }
                prevNodeId = currNodeId;
            }
            if (prevNodeId != INVALID_NODE_ID) {
                tailNodes.push_back(prevNodeId);
            }
            return HCCL_SUCCESS;
        }

        // URMA channel 虚拟流骨架：一条 channel 一条 FIFO 链。
        // 首节点暂不接任何入边 —— 它的父节点只能是对应提交组的 CommitStart
        HcclResult AppendUrmaRuntimeTask(
            AivLaunchContext& ctx, const AivRuntimeTaskV3& task, std::unique_ptr<TaskNode>& node,
            uint64_t channelQueueId, uint64_t order, NodeId& nodeId)
        {
            if (node == nullptr) {
                HCCL_VM_ERROR(
                    "{} One AIV URMA task type is not supported, rankId={}, launchId={}, taskId={}, taskType={}, "
                    "snapshotFile={}",
                    MakeErrorCodeText(ErrorCode::GRAPH_UNSUPPORTED), ctx.placeholder->GetDeviceId(),
                    ctx.placeholder->GetLaunchIdx(), task.taskId, static_cast<uint32_t>(task.taskType),
                    ctx.snapshot.filePath);
                return HCCL_E_NOT_SUPPORT;
            }
            const DeviceId taskDeviceId = task.deviceId == INVALID_DEVICE_ID ? ctx.snapshot.deviceId : task.deviceId;
            const TaskPosition position = MakeUrmaPosition(
                taskDeviceId, task.rankId, ctx.placeholder->GetLaunchIdx(), task.blockId, task.taskId, channelQueueId,
                ctx.placeholder->GetOperatorId(), ctx.storage, ctx.placeholder->GetPosition());
            HcclResult ret = ctx.graph->AppendGeneratedNode(std::move(node), position, nodeId);
            if (ret != HCCL_SUCCESS) {
                return ret;
            }
            ctx.internalNodeIds.push_back(nodeId);
            ctx.taskIdToNode[task.taskId] = AivNodeRecord{nodeId, &task, order};
            return HCCL_SUCCESS;
        }

        HcclResult BuildUrmaChannelSkeleton(
            AivLaunchContext& ctx, std::vector<AivPreparedTaskNodes>& channelNodes, uint64_t& order)
        {
            for (size_t channelIndex = 0; channelIndex < ctx.snapshot.urmaChannels.size(); ++channelIndex) {
                const AivRuntimeUrmaChannelV3& channel = ctx.snapshot.urmaChannels[channelIndex];
                AivPreparedTaskNodes& nodes = channelNodes[channelIndex];
                NodeId prevNodeId = INVALID_NODE_ID;
                for (size_t taskIndex = 0; taskIndex < channel.tasks.size(); ++taskIndex) {
                    const AivRuntimeTaskV3& task = channel.tasks[taskIndex];
                    // 与 producer 的队列语义对齐：
                    //   channel 侧只承载 CommitEnd（组头下发标记）、DrainStart（组尾完成点）和效果任务；
                    //   CommitStart/DrainEnd/RecvFlag 属于 AIV scalar，不能出现在 channel。
                    if (task.taskType == AivRuntimeTaskTypeV3::COMMIT_START
                        || task.taskType == AivRuntimeTaskTypeV3::DRAIN_END
                        || task.taskType == AivRuntimeTaskTypeV3::RECV_FLAG) {
                        HCCL_VM_ERROR(
                            "{} AIV-side task appears in a URMA channel queue, queueId={}, taskId={}, "
                            "taskType={}, snapshotFile={}",
                            MakeErrorCodeText(ErrorCode::GRAPH_SNAPSHOT_MISMATCH), channel.queueId, task.taskId,
                            static_cast<uint32_t>(task.taskType), ctx.snapshot.filePath);
                        return HCCL_E_PARA;
                    }
                    NodeId currNodeId = INVALID_NODE_ID;
                    HcclResult ret
                        = AppendUrmaRuntimeTask(ctx, task, nodes[taskIndex], channel.queueId, order++, currNodeId);
                    if (ret != HCCL_SUCCESS) {
                        return ret;
                    }
                    if (prevNodeId != INVALID_NODE_ID) {
                        ret = AddEdge(ctx.graph, prevNodeId, currNodeId);
                        if (ret != HCCL_SUCCESS) {
                            return ret;
                        }
                    }
                    prevNodeId = currNodeId;
                }
            }
            return HCCL_SUCCESS;
        }

        struct UrmaCommitGroup {
            NodeId commitEndNodeId{INVALID_NODE_ID};
            uint32_t effectCount{0};
            uint32_t declaredCount{0};
            uint32_t blockId{std::numeric_limits<uint32_t>::max()};
            uint64_t channelHandle{0};
            uint32_t commitStartCount{0};
        };

        struct UrmaDrainMark {
            NodeId drainStartNodeId{INVALID_NODE_ID};
            uint64_t targetCommitSeq{0};
            bool endSeen{false};
        };

        // channel 队列的新语义（与 producer 对齐）：
        //   [CommitEnd(seq)] wqe...wqe [DrainStart(target)] ...
        //   CommitEnd 是 AIV 把这一组下发给 channel 的组头标记；
        //   DrainStart 是目标组最后一个 WQE 的完成点，放在组尾；
        //   CommitStart / DrainEnd 都在 AIV scalar。
        // 跨域只连两条边：
        //   CommitStart(seq)  -> CommitEnd(seq)       AIV 下发，channel 接收
        //   DrainStart(target)-> DrainEnd(target)     channel 完成，AIV 等待返回
        HcclResult LinkUrmaBoundaries(AivLaunchContext& ctx)
        {
            if (ctx.snapshot.urmaChannels.empty()) {
                return HCCL_SUCCESS;
            }

            // 纯结构连线：成对任务互指（pairTaskId）；Drain 的等待集合由它在 channel FIFO 中的位置表达。
            // 组序与组内条数不再需要显式字段——由 CommitEnd 在 channel 队列中的位置决定。
            size_t groupCount = 0;
            size_t commitStartCount = 0;
            size_t drainMarkCount = 0;
            size_t drainEndCount = 0;
            std::map<uint64_t, size_t> commitEndCountByQueue;

            auto findNode = [&ctx](uint32_t taskId, NodeId& nodeId) -> HcclResult {
                const auto iter = ctx.taskIdToNode.find(taskId);
                if (iter == ctx.taskIdToNode.end()) {
                    HCCL_VM_ERROR(
                        "{} URMA paired task is missing from graph, taskId={}, snapshotFile={}",
                        MakeErrorCodeText(ErrorCode::GRAPH_SNAPSHOT_MISMATCH), taskId, ctx.snapshot.filePath);
                    return HCCL_E_PARA;
                }
                nodeId = iter->second.nodeId;
                return HCCL_SUCCESS;
            };

            // 1) channel 侧：CommitEnd 是组边界；DrainStart 记录排空位置并连到它等待的 CommitEnd。
            for (const auto& channel : ctx.snapshot.urmaChannels) {
                for (const auto& task : channel.tasks) {
                    NodeId nodeId = INVALID_NODE_ID;
                    HcclResult ret = findNode(task.taskId, nodeId);
                    if (ret != HCCL_SUCCESS) {
                        return ret;
                    }
                    if (task.taskType == AivRuntimeTaskTypeV3::COMMIT_END) {
                        ++commitEndCountByQueue[channel.queueId];
                        ++groupCount;
                    } else if (task.taskType == AivRuntimeTaskTypeV3::DRAIN_START) {
                        // 等待集合完全由它在 channel FIFO 中的位置表达：排在它前面的组就是要等的组，
                        // channel 骨架已经给出前后顺序，这里不需要（也不应该）再加一条等待边。
                        ++drainMarkCount;
                    }
                }
            }

            // 2) scalar 侧：CommitStart -> CommitEnd；DrainEnd 连到配对的 DrainStart。
            for (const auto& block : ctx.snapshot.blocks) {
                for (const auto& task : block.scalarTasks) {
                    if (task.taskType != AivRuntimeTaskTypeV3::COMMIT_START
                        && task.taskType != AivRuntimeTaskTypeV3::DRAIN_END) {
                        continue;
                    }
                    NodeId nodeId = INVALID_NODE_ID;
                    HcclResult ret = findNode(task.taskId, nodeId);
                    if (ret != HCCL_SUCCESS) {
                        return ret;
                    }
                    if (task.pairTaskId == 0U) {
                        HCCL_VM_ERROR(
                            "{} URMA boundary task has no paired task, type={}, taskId={}, snapshotFile={}",
                            MakeErrorCodeText(ErrorCode::GRAPH_SNAPSHOT_MISMATCH), static_cast<uint32_t>(task.taskType),
                            task.taskId, ctx.snapshot.filePath);
                        return HCCL_E_PARA;
                    }
                    NodeId pairNodeId = INVALID_NODE_ID;
                    ret = findNode(task.pairTaskId, pairNodeId);
                    if (ret != HCCL_SUCCESS) {
                        return ret;
                    }
                    if (task.taskType == AivRuntimeTaskTypeV3::COMMIT_START) {
                        // 下发动作 -> 组尾完成：CommitStart -> CommitEnd
                        ret = AddEdge(ctx.graph, nodeId, pairNodeId);
                        ++commitStartCount;
                    } else {
                        // 排空位置 -> 等待返回：DrainStart -> DrainEnd
                        ret = AddEdge(ctx.graph, pairNodeId, nodeId);
                        ++drainEndCount;
                    }
                    if (ret != HCCL_SUCCESS) {
                        return ret;
                    }
                }
            }

            // 3) 结构校验：每个 CommitEnd 都要有 CommitStart；每个 DrainStart 都要有 DrainEnd；
            //    每条 channel 的组数与其 submittedSeq 一致。
            if (drainEndCount != drainMarkCount) {
                HCCL_VM_ERROR(
                    "{} URMA DrainStart/DrainEnd count mismatch, drains={}, drainEnds={}, snapshotFile={}",
                    MakeErrorCodeText(ErrorCode::GRAPH_SNAPSHOT_MISMATCH), drainMarkCount, drainEndCount,
                    ctx.snapshot.filePath);
                return HCCL_E_PARA;
            }
            if (commitStartCount != groupCount) {
                HCCL_VM_ERROR(
                    "{} URMA commit groups are not all activated by CommitStart, groups={}, commitStarts={}, "
                    "snapshotFile={}",
                    MakeErrorCodeText(ErrorCode::GRAPH_SNAPSHOT_MISMATCH), groupCount, commitStartCount,
                    ctx.snapshot.filePath);
                return HCCL_E_PARA;
            }
            for (const auto& channel : ctx.snapshot.urmaChannels) {
                const auto iter = commitEndCountByQueue.find(channel.queueId);
                const size_t endCount = (iter == commitEndCountByQueue.end()) ? 0U : iter->second;
                if (channel.submittedSeq != 0U && channel.submittedSeq != endCount) {
                    HCCL_VM_ERROR(
                        "{} URMA channel submittedSeq does not match its commit groups, queueId={}, "
                        "submittedSeq={}, groups={}, snapshotFile={}",
                        MakeErrorCodeText(ErrorCode::GRAPH_SNAPSHOT_MISMATCH), channel.queueId, channel.submittedSeq,
                        endCount, ctx.snapshot.filePath);
                    return HCCL_E_PARA;
                }
            }

            HCCL_VM_DEBUG(
                "URMA boundaries linked, channels={}, groups={}, commitStarts={}, drainMarks={}",
                ctx.snapshot.urmaChannels.size(), groupCount, commitStartCount, drainMarkCount);
            return HCCL_SUCCESS;
        }

        HcclResult BuildPipeSkeleton(
            AivLaunchContext& ctx, std::vector<AivPreparedBlockNodes>& blockNodes, std::vector<NodeId>& tailNodes)
        {
            uint64_t order = 0;
            for (size_t blockIndex = 0; blockIndex < ctx.snapshot.blocks.size(); ++blockIndex) {
                const AivRuntimeBlockSnapshotV3& block = ctx.snapshot.blocks[blockIndex];
                AivPreparedBlockNodes& nodes = blockNodes[blockIndex];
                // listPipe 显式传入:任务 queueId 一律从实际所在链派生,不依赖快照自带的 curPipe。
                HcclResult ret = AppendPipeTasks(
                    ctx, block.scalarTasks, PIPE_S, nodes.scalarTasks, ctx.headNodeId, order, tailNodes);
                if (ret != HCCL_SUCCESS) {
                    return ret;
                }
                ret = AppendPipeTasks(
                    ctx, block.mte2Tasks, PIPE_MTE2, nodes.mte2Tasks, ctx.headNodeId, order, tailNodes);
                if (ret != HCCL_SUCCESS) {
                    return ret;
                }
                ret = AppendPipeTasks(
                    ctx, block.mte3Tasks, PIPE_MTE3, nodes.mte3Tasks, ctx.headNodeId, order, tailNodes);
                if (ret != HCCL_SUCCESS) {
                    return ret;
                }
            }
            return HCCL_SUCCESS;
        }

        HcclResult AddSetWaitFlagEdges(AivLaunchContext& ctx)
        {
            const AivLocalNodeIndex nodeIndex(ctx.internalNodeIds);
            std::deque<NodeId> readyQueue;
            std::vector<uint8_t> queued(nodeIndex.Size(), 0U);
            std::vector<uint8_t> executed(nodeIndex.Size(), 0U);
            std::map<SetWaitKey, std::deque<NodeId>> seenSetFlags;

            TaskNode* head = ctx.graph->GetNode(ctx.headNodeId);
            if (head == nullptr) {
                return HCCL_E_PTR;
            }
            for (TaskNode* child : head->GetChildren()) {
                if (child == nullptr) {
                    return HCCL_E_PTR;
                }
                if (nodeIndex.Contains(child->GetNodeId())) {
                    queued[nodeIndex.Index(child->GetNodeId())] = 1U;
                    readyQueue.push_back(child->GetNodeId());
                }
            }

            auto isExecutable = [&nodeIndex, &executed](const TaskNode* node) {
                if (node == nullptr) {
                    return false;
                }
                for (const TaskNode* parent : node->GetParents()) {
                    if (parent == nullptr) {
                        return false;
                    }
                    if (parent->GetType() == TaskType::START) {
                        continue;
                    }
                    const NodeId parentId = parent->GetNodeId();
                    if (!nodeIndex.Contains(parentId) || executed[nodeIndex.Index(parentId)] == 0U) {
                        return false;
                    }
                }
                return true;
            };
            auto enqueueChildren = [&ctx, &nodeIndex, &queued, &readyQueue](const TaskNode* node) -> HcclResult {
                if (node == nullptr) {
                    return HCCL_E_PTR;
                }
                for (TaskNode* child : node->GetChildren()) {
                    if (child == nullptr) {
                        return HCCL_E_PTR;
                    }
                    const NodeId childId = child->GetNodeId();
                    if (!nodeIndex.Contains(childId) || queued[nodeIndex.Index(childId)] != 0U) {
                        continue;
                    }
                    readyQueue.push_back(childId);
                    queued[nodeIndex.Index(childId)] = 1U;
                }
                return HCCL_SUCCESS;
            };

            size_t unmatchedCnt = 0;
            while (!readyQueue.empty()) {
                if (unmatchedCnt >= readyQueue.size()) {
                    TaskNode* node = ctx.graph->GetNode(readyQueue.front());
                    size_t seenMatchingSetFlagCount = 0;
                    if (node != nullptr && node->GetType() == TaskType::AIV_WAIT_FLAG) {
                        const auto* waitFlag = dynamic_cast<const TaskAivWaitFlag*>(node);
                        if (waitFlag != nullptr) {
                            const SetWaitKey key = MakeSetWaitKey(*node, waitFlag->GetEvent());
                            const auto iter = seenSetFlags.find(key);
                            seenMatchingSetFlagCount = (iter == seenSetFlags.end()) ? 0U : iter->second.size();
                        }
                    }
                    HCCL_VM_ERROR(
                        "{} AIV SetFlag/WaitFlag matching is stuck. Some WaitFlag tasks are still "
                        "blocked, but no matching SetFlag has become available, firstBlockedWaitFlagNode={}, "
                        "blockedWaitFlagNodeCount={}, availableSetFlagCountForThisWait={}, snapshotFile={}",
                        MakeErrorCodeText(ErrorCode::GRAPH_DEADLOCK), node == nullptr ? "node=null" : node->Describe(),
                        readyQueue.size(), seenMatchingSetFlagCount, ctx.snapshot.filePath);
                    return HCCL_E_INTERNAL;
                }

                const NodeId nodeId = readyQueue.front();
                readyQueue.pop_front();
                queued[nodeIndex.Index(nodeId)] = 0U;
                if (executed[nodeIndex.Index(nodeId)] != 0U) {
                    unmatchedCnt = 0;
                    continue;
                }

                TaskNode* node = ctx.graph->GetNode(nodeId);
                if (node == nullptr) {
                    return HCCL_E_PTR;
                }
                if (!isExecutable(node)) {
                    readyQueue.push_back(nodeId);
                    queued[nodeIndex.Index(nodeId)] = 1U;
                    ++unmatchedCnt;
                    continue;
                }

                if (node->GetType() == TaskType::AIV_SET_FLAG) {
                    const auto* setFlag = dynamic_cast<const TaskAivSetFlag*>(node);
                    if (setFlag == nullptr) {
                        return HCCL_E_PTR;
                    }
                    seenSetFlags[MakeSetWaitKey(*node, setFlag->GetEvent())].push_back(nodeId);
                    executed[nodeIndex.Index(nodeId)] = 1U;
                    HcclResult ret = enqueueChildren(node);
                    if (ret != HCCL_SUCCESS) {
                        return ret;
                    }
                    unmatchedCnt = 0;
                    continue;
                }
                if (node->GetType() != TaskType::AIV_WAIT_FLAG) {
                    executed[nodeIndex.Index(nodeId)] = 1U;
                    HcclResult ret = enqueueChildren(node);
                    if (ret != HCCL_SUCCESS) {
                        return ret;
                    }
                    unmatchedCnt = 0;
                    continue;
                }
                const auto* waitFlag = dynamic_cast<const TaskAivWaitFlag*>(node);
                if (waitFlag == nullptr) {
                    return HCCL_E_PTR;
                }
                const SetWaitKey key = MakeSetWaitKey(*node, waitFlag->GetEvent());
                auto iter = seenSetFlags.find(key);
                if (iter == seenSetFlags.end() || iter->second.empty()) {
                    readyQueue.push_back(nodeId);
                    queued[nodeIndex.Index(nodeId)] = 1U;
                    ++unmatchedCnt;
                    continue;
                }
                const NodeId setNodeId = iter->second.front();
                iter->second.pop_front();
                HcclResult ret = AddEdge(ctx.graph, setNodeId, nodeId);
                if (ret != HCCL_SUCCESS) {
                    return ret;
                }
                ++ctx.setWaitEdgeCount;
                executed[nodeIndex.Index(nodeId)] = 1U;
                ret = enqueueChildren(node);
                if (ret != HCCL_SUCCESS) {
                    return ret;
                }
                unmatchedCnt = 0;
            }

            for (const auto& entry : seenSetFlags) {
                if (!entry.second.empty()) {
                    TaskNode* node = ctx.graph->GetNode(entry.second.front());
                    HCCL_VM_TRACE(
                        "{} Found SetFlag tasks that were never consumed by any WaitFlag task, "
                        "firstUnconsumedSetFlagNode={}, unconsumedSetFlagCount={}, snapshotFile={}",
                        MakeErrorCodeText(ErrorCode::GRAPH_UNMATCHED), node == nullptr ? "node=null" : node->Describe(),
                        entry.second.size(), ctx.snapshot.filePath);
                }
            }
            return HCCL_SUCCESS;
        }

        size_t CountAivSnapshotTasks(const AivRuntimeTaskSnapshotV3& snapshot)
        {
            size_t count = 0;
            for (const auto& block : snapshot.blocks) {
                count += block.scalarTasks.size();
                count += block.mte2Tasks.size();
                count += block.mte3Tasks.size();
            }
            // URMA channel 虚拟流里的任务同样是本次 launch 的任务，不能漏计。
            for (const auto& channel : snapshot.urmaChannels) {
                count += channel.tasks.size();
            }
            return count;
        }

        // URMA 边界任务（CommitStart/CommitEnd/DrainStart/DrainEnd）的合计计数标签。
        // 展开分析时关心"哪种任务有多少、能否合并"，这里按运行时任务类型给出全量计数。
        std::string DescribeSnapshotTaskTypeCounts(const AivRuntimeTaskSnapshotV3& snapshot)
        {
            std::map<AivRuntimeTaskTypeV3, size_t> typeCounts;
            size_t scalarCount = 0;
            size_t mte2Count = 0;
            size_t mte3Count = 0;
            auto collect = [&typeCounts](const std::vector<AivRuntimeTaskV3>& tasks) {
                for (const auto& task : tasks) {
                    ++typeCounts[task.taskType];
                }
            };
            for (const auto& block : snapshot.blocks) {
                scalarCount += block.scalarTasks.size();
                mte2Count += block.mte2Tasks.size();
                mte3Count += block.mte3Tasks.size();
                collect(block.scalarTasks);
                collect(block.mte2Tasks);
                collect(block.mte3Tasks);
            }
            for (const auto& channel : snapshot.urmaChannels) {
                collect(channel.tasks);
            }

            auto countOf = [&typeCounts](AivRuntimeTaskTypeV3 type) {
                const auto iter = typeCounts.find(type);
                return iter == typeCounts.end() ? 0U : iter->second;
            };
            const size_t urmaBoundaryCount
                = countOf(AivRuntimeTaskTypeV3::COMMIT_START) + countOf(AivRuntimeTaskTypeV3::COMMIT_END)
                  + countOf(AivRuntimeTaskTypeV3::DRAIN_START) + countOf(AivRuntimeTaskTypeV3::DRAIN_END);

            std::ostringstream os;
            os << "blockCount=" << snapshot.blocks.size() << ", pipeTasks=[scalar=" << scalarCount
               << ",mte2=" << mte2Count << ",mte3=" << mte3Count << "]"
               << ", urmaChannelCount=" << snapshot.urmaChannels.size()
               << ", memCopy=" << countOf(AivRuntimeTaskTypeV3::MEM_COPY)
               << ", reduce=" << countOf(AivRuntimeTaskTypeV3::REDUCE)
               << ", compute=" << countOf(AivRuntimeTaskTypeV3::COMPUTE)
               << ", setFlag=" << countOf(AivRuntimeTaskTypeV3::SET_FLAG)
               << ", waitFlag=" << countOf(AivRuntimeTaskTypeV3::WAIT_FLAG)
               << ", pipeBarrier=" << countOf(AivRuntimeTaskTypeV3::PIPE_BARRIER)
               << ", syncAll=" << countOf(AivRuntimeTaskTypeV3::SYNC_ALL)
               << ", sendFlag=" << countOf(AivRuntimeTaskTypeV3::SEND_FLAG)
               << ", recvFlag=" << countOf(AivRuntimeTaskTypeV3::RECV_FLAG)
               << ", transValue=" << countOf(AivRuntimeTaskTypeV3::TRANS_VALUE)
               << ", urmaBoundary=" << urmaBoundaryCount;
            return os.str();
        }

        uint32_t FindMaxTaskId(const AivRuntimeTaskSnapshotV3& snapshot)
        {
            uint32_t maxTaskId = 0;
            for (const auto& block : snapshot.blocks) {
                auto update = [&maxTaskId](const std::vector<AivRuntimeTaskV3>& tasks) {
                    for (const auto& task : tasks) {
                        maxTaskId = std::max(maxTaskId, task.taskId);
                    }
                };
                update(block.scalarTasks);
                update(block.mte2Tasks);
                update(block.mte3Tasks);
            }
            // URMA 任务与 AIV 任务共用一个 taskId 空间，合成任务号必须越过它们。
            for (const auto& channel : snapshot.urmaChannels) {
                for (const auto& task : channel.tasks) {
                    maxTaskId = std::max(maxTaskId, task.taskId);
                }
            }
            return maxTaskId;
        }

        size_t CountReachableActiveInternalNodes(const AivLaunchContext& ctx)
        {
            if (ctx.graph == nullptr || ctx.headNodeId == INVALID_NODE_ID) {
                return 0;
            }
            const AivLocalNodeIndex nodeIndex(ctx.internalNodeIds);
            std::vector<uint8_t> visited(nodeIndex.Size(), 0U);
            std::queue<NodeId> nodeQueue;
            nodeQueue.push(ctx.headNodeId);
            visited[nodeIndex.Index(ctx.headNodeId)] = 1U;
            size_t visitedCount = 1;

            while (!nodeQueue.empty()) {
                const NodeId nodeId = nodeQueue.front();
                nodeQueue.pop();
                const TaskNode* node = ctx.graph->GetNode(nodeId);
                if (node == nullptr) {
                    continue;
                }
                for (const TaskNode* child : node->GetChildren()) {
                    if (child == nullptr) {
                        continue;
                    }
                    const NodeId childId = child->GetNodeId();
                    if (!nodeIndex.Contains(childId) || IsInactive(ctx, childId)) {
                        continue;
                    }
                    const size_t childIndex = nodeIndex.Index(childId);
                    if (visited[childIndex] == 0U) {
                        visited[childIndex] = 1U;
                        ++visitedCount;
                        nodeQueue.push(childId);
                    }
                }
            }
            return visitedCount;
        }

        bool IsCpGmExternalMemType(MemType memType)
        {
            return memType == MemType::INPUT || memType == MemType::CCL || memType == MemType::OUTPUT
                   || memType == MemType::AIV_COMM;
        }

        bool SameSliceIdentity(const MemSlice& lhs, const MemSlice& rhs)
        {
            return lhs.deviceId == rhs.deviceId && lhs.memType == rhs.memType;
        }

        bool IsContinuousAfter(const MemSlice& prev, const MemSlice& next)
        {
            return SameSliceIdentity(prev, next) && next.offset == prev.offset + prev.len
                   && next.rawAddr == prev.rawAddr + prev.len;
        }

        bool HasSameAddressMapping(const MemSlice& lhs, const MemSlice& rhs)
        {
            return lhs.rawAddr >= lhs.offset && rhs.rawAddr >= rhs.offset
                   && lhs.rawAddr - lhs.offset == rhs.rawAddr - rhs.offset;
        }

        bool SliceExactEqual(const MemSlice& lhs, const MemSlice& rhs)
        {
            return SameSliceIdentity(lhs, rhs) && lhs.offset == rhs.offset && lhs.len == rhs.len
                   && lhs.rawAddr == rhs.rawAddr;
        }

        bool IntervalsOverlap(const MemSlice& lhs, const MemSlice& rhs)
        {
            if (!SameSliceIdentity(lhs, rhs)) {
                return false;
            }
            return lhs.offset < rhs.offset + rhs.len && rhs.offset < lhs.offset + lhs.len;
        }

        std::vector<MemSlice> MergeMemSliceIntervals(std::vector<MemSlice> slices)
        {
            if (slices.empty()) {
                return {};
            }
            std::sort(slices.begin(), slices.end(), [](const MemSlice& lhs, const MemSlice& rhs) {
                if (lhs.deviceId != rhs.deviceId) {
                    return lhs.deviceId < rhs.deviceId;
                }
                if (lhs.memType != rhs.memType) {
                    return static_cast<uint32_t>(lhs.memType) < static_cast<uint32_t>(rhs.memType);
                }
                if (lhs.offset != rhs.offset) {
                    return lhs.offset < rhs.offset;
                }
                if (lhs.rawAddr != rhs.rawAddr) {
                    return lhs.rawAddr < rhs.rawAddr;
                }
                return lhs.len < rhs.len;
            });

            std::vector<MemSlice> merged;
            merged.push_back(slices.front());
            for (size_t index = 1; index < slices.size(); ++index) {
                MemSlice& last = merged.back();
                const MemSlice& cur = slices[index];
                if (!SameSliceIdentity(last, cur)) {
                    merged.push_back(cur);
                    continue;
                }
                const uint64_t lastEnd = last.offset + last.len;
                const uint64_t curEnd = cur.offset + cur.len;
                if (cur.offset <= lastEnd && HasSameAddressMapping(last, cur)) {
                    last.len = std::max(lastEnd, curEnd) - last.offset;
                    continue;
                }
                merged.push_back(cur);
            }
            return merged;
        }

        bool BuildContinuousMergedSlices(const std::vector<MemSlice>& slices, std::vector<MemSlice>& merged)
        {
            merged.clear();
            if (slices.empty()) {
                return false;
            }
            MemSlice cur = slices.front();
            for (size_t index = 1; index < slices.size(); ++index) {
                if (!IsContinuousAfter(cur, slices[index])) {
                    return false;
                }
                cur.len += slices[index].len;
            }
            merged.push_back(cur);
            return true;
        }

        bool GetDataSlices(const TaskNode* node, MemSlice& src, MemSlice& dst, uint8_t& dataType, uint8_t& reduceOp)
        {
            if (node == nullptr) {
                return false;
            }
            if (node->GetType() == TaskType::TRANS_MEM) {
                const auto* task = dynamic_cast<const TaskTransMem*>(node);
                if (task == nullptr) {
                    return false;
                }
                src = task->GetSrc();
                dst = task->GetDst();
                dataType = 0;
                reduceOp = 0;
                return true;
            }
            if (node->GetType() == TaskType::REDUCE) {
                const auto* task = dynamic_cast<const TaskReduce*>(node);
                if (task == nullptr || task->GetSrcs().size() != 1U) {
                    return false;
                }
                src = task->GetSrc();
                dst = task->GetDst();
                dataType = task->GetDataType();
                reduceOp = task->GetReduceOp();
                return true;
            }
            return false;
        }

        bool IsValidCpGmDataNode(const TaskNode* node, uint32_t pipe, bool ubAsDst)
        {
            MemSlice src;
            MemSlice dst;
            uint8_t dataType = 0;
            uint8_t reduceOp = 0;
            if (!GetDataSlices(node, src, dst, dataType, reduceOp)) {
                return false;
            }
            if (node->GetPosition().pipe != pipe) {
                return false;
            }
            const MemSlice& ubSlice = ubAsDst ? dst : src;
            const MemSlice& externalSlice = ubAsDst ? src : dst;
            return ubSlice.memType == MemType::AIV_UB && IsCpGmExternalMemType(externalSlice.memType);
        }

        bool
        MatchPipeEventNode(const TaskNode* node, TaskType type, uint32_t curPipe, uint32_t srcPipe, uint32_t dstPipe)
        {
            if (node == nullptr || node->GetType() != type || node->GetPosition().pipe != curPipe) {
                return false;
            }
            const AivPipeEvent* event = nullptr;
            if (type == TaskType::AIV_SET_FLAG) {
                const auto* setFlag = dynamic_cast<const TaskAivSetFlag*>(node);
                event = setFlag == nullptr ? nullptr : &setFlag->GetEvent();
            } else {
                const auto* waitFlag = dynamic_cast<const TaskAivWaitFlag*>(node);
                event = waitFlag == nullptr ? nullptr : &waitFlag->GetEvent();
            }
            return event != nullptr && event->srcPipe == srcPipe && event->dstPipe == dstPipe;
        }

        const AivPipeEvent* GetPipeEvent(const TaskNode* node)
        {
            if (node == nullptr) {
                return nullptr;
            }
            if (node->GetType() == TaskType::AIV_SET_FLAG) {
                const auto* setFlag = dynamic_cast<const TaskAivSetFlag*>(node);
                return setFlag == nullptr ? nullptr : &setFlag->GetEvent();
            }
            if (node->GetType() == TaskType::AIV_WAIT_FLAG) {
                const auto* waitFlag = dynamic_cast<const TaskAivWaitFlag*>(node);
                return waitFlag == nullptr ? nullptr : &waitFlag->GetEvent();
            }
            return nullptr;
        }

        bool SamePositionScope(const TaskPosition& lhs, const TaskPosition& rhs)
        {
            return lhs.deviceId == rhs.deviceId && lhs.rankId == rhs.rankId && lhs.launchIdx == rhs.launchIdx
                   && lhs.blockId == rhs.blockId;
        }

        bool SameEventExceptTaskId(const TaskNode* lhsNode, const TaskNode* rhsNode)
        {
            if (lhsNode == nullptr || rhsNode == nullptr || lhsNode->GetType() != rhsNode->GetType()) {
                return false;
            }
            const AivPipeEvent* lhs = GetPipeEvent(lhsNode);
            const AivPipeEvent* rhs = GetPipeEvent(rhsNode);
            if (lhs == nullptr || rhs == nullptr) {
                return false;
            }
            return SamePositionScope(lhsNode->GetPosition(), rhsNode->GetPosition())
                   && lhsNode->GetPosition().pipe == rhsNode->GetPosition().pipe && lhs->srcPipe == rhs->srcPipe
                   && lhs->dstPipe == rhs->dstPipe && lhs->eventId == rhs->eventId;
        }

        bool SameSetWaitEvent(const TaskNode* setNode, const TaskNode* waitNode)
        {
            const AivPipeEvent* setEvent = GetPipeEvent(setNode);
            const AivPipeEvent* waitEvent = GetPipeEvent(waitNode);
            if (setEvent == nullptr || waitEvent == nullptr) {
                return false;
            }
            return SamePositionScope(setNode->GetPosition(), waitNode->GetPosition())
                   && setEvent->srcPipe == waitEvent->srcPipe && setEvent->dstPipe == waitEvent->dstPipe
                   && setEvent->eventId == waitEvent->eventId;
        }

        bool SameDataTypeAndOp(const TaskNode* lhsNode, const TaskNode* rhsNode)
        {
            if (lhsNode == nullptr || rhsNode == nullptr || lhsNode->GetType() != rhsNode->GetType()) {
                return false;
            }
            if (lhsNode->GetType() != TaskType::REDUCE) {
                return true;
            }
            MemSlice lhsSrc;
            MemSlice lhsDst;
            uint8_t lhsDataType = 0;
            uint8_t lhsReduceOp = 0;
            MemSlice rhsSrc;
            MemSlice rhsDst;
            uint8_t rhsDataType = 0;
            uint8_t rhsReduceOp = 0;
            return GetDataSlices(lhsNode, lhsSrc, lhsDst, lhsDataType, lhsReduceOp)
                   && GetDataSlices(rhsNode, rhsSrc, rhsDst, rhsDataType, rhsReduceOp) && lhsDataType == rhsDataType
                   && lhsReduceOp == rhsReduceOp;
        }

        bool DataSliceShapeValid(const CpGmIter& iter)
        {
            MemSlice t0Src;
            MemSlice t0Dst;
            MemSlice t3Src;
            MemSlice t3Dst;
            uint8_t dataType = 0;
            uint8_t reduceOp = 0;
            if (!GetDataSlices(iter[0], t0Src, t0Dst, dataType, reduceOp)
                || !GetDataSlices(iter[3], t3Src, t3Dst, dataType, reduceOp)) {
                return false;
            }
            if (t0Dst.memType != MemType::AIV_UB || t3Src.memType != MemType::AIV_UB) {
                return false;
            }
            if (!IsCpGmExternalMemType(t0Src.memType) || !IsCpGmExternalMemType(t3Dst.memType)) {
                return false;
            }
            if (t0Dst.len != t3Src.len) {
                return false;
            }
            return true;
        }

        bool SameUbLayout(const CpGmIter& iter)
        {
            MemSlice t0Src;
            MemSlice t0Dst;
            MemSlice t3Src;
            MemSlice t3Dst;
            uint8_t dataType = 0;
            uint8_t reduceOp = 0;
            if (!GetDataSlices(iter[0], t0Src, t0Dst, dataType, reduceOp)
                || !GetDataSlices(iter[3], t3Src, t3Dst, dataType, reduceOp)) {
                return false;
            }
            return SliceExactEqual(t0Dst, t3Src);
        }

        bool SameExternalIdentityAsFirst(const CpGmIter& first, const CpGmIter& iter)
        {
            MemSlice firstT0Src;
            MemSlice firstT0Dst;
            MemSlice firstT3Src;
            MemSlice firstT3Dst;
            MemSlice curT0Src;
            MemSlice curT0Dst;
            MemSlice curT3Src;
            MemSlice curT3Dst;
            uint8_t dataType = 0;
            uint8_t reduceOp = 0;
            if (!GetDataSlices(first[0], firstT0Src, firstT0Dst, dataType, reduceOp)
                || !GetDataSlices(first[3], firstT3Src, firstT3Dst, dataType, reduceOp)
                || !GetDataSlices(iter[0], curT0Src, curT0Dst, dataType, reduceOp)
                || !GetDataSlices(iter[3], curT3Src, curT3Dst, dataType, reduceOp)) {
                return false;
            }
            return SameSliceIdentity(firstT0Src, curT0Src) && SameSliceIdentity(firstT3Dst, curT3Dst);
        }

        bool ExternalSlicesContinuous(const CpGmLoopGather& gather)
        {
            if (gather.templateLoop.empty()) {
                return false;
            }
            std::vector<MemSlice> t0Srcs;
            std::vector<MemSlice> t3Dsts;
            t0Srcs.reserve(gather.templateLoop.size());
            t3Dsts.reserve(gather.templateLoop.size());
            for (const CpGmIter& iter : gather.templateLoop) {
                MemSlice t0Src;
                MemSlice t0Dst;
                MemSlice t3Src;
                MemSlice t3Dst;
                uint8_t dataType = 0;
                uint8_t reduceOp = 0;
                if (!GetDataSlices(iter[0], t0Src, t0Dst, dataType, reduceOp)
                    || !GetDataSlices(iter[3], t3Src, t3Dst, dataType, reduceOp)) {
                    return false;
                }
                t0Srcs.push_back(t0Src);
                t3Dsts.push_back(t3Dst);
            }
            std::vector<MemSlice> merged;
            return BuildContinuousMergedSlices(t0Srcs, merged) && BuildContinuousMergedSlices(t3Dsts, merged);
        }

        bool HasValidSyntheticTaskIdBudget(const AivLaunchContext& ctx)
        {
            const uint32_t maxTaskId = std::numeric_limits<uint32_t>::max();
            return ctx.nextSyntheticTaskId <= maxTaskId - 6U;
        }

        bool CanMergeCpGmRun(const AivLaunchContext& ctx, const CpGmLoopGather& gather)
        {
            if (!HasValidSyntheticTaskIdBudget(ctx)) {
                return false;
            }
            return ExternalSlicesContinuous(gather);
        }

        TaskNode* FindOnlyChildByType(const AivLaunchContext& ctx, const TaskNode* node, TaskType type)
        {
            if (node == nullptr) {
                return nullptr;
            }
            TaskNode* matched = nullptr;
            for (TaskNode* child : node->GetChildren()) {
                if (child == nullptr || IsInactive(ctx, child->GetNodeId()) || child->GetType() != type) {
                    continue;
                }
                if (matched != nullptr) {
                    return nullptr;
                }
                matched = child;
            }
            return matched;
        }

        TaskNode* FindOnlyWaitChildForSet(const AivLaunchContext& ctx, const TaskNode* setNode)
        {
            if (setNode == nullptr) {
                return nullptr;
            }
            TaskNode* matched = nullptr;
            for (TaskNode* child : setNode->GetChildren()) {
                if (child == nullptr || IsInactive(ctx, child->GetNodeId())
                    || child->GetType() != TaskType::AIV_WAIT_FLAG || !SameSetWaitEvent(setNode, child)) {
                    continue;
                }
                if (matched != nullptr) {
                    return nullptr;
                }
                matched = child;
            }
            return matched;
        }

        TaskNode* FindOnlySetParentForWait(const AivLaunchContext& ctx, const TaskNode* waitNode)
        {
            if (waitNode == nullptr) {
                return nullptr;
            }
            TaskNode* matched = nullptr;
            for (TaskNode* parent : waitNode->GetParents()) {
                if (parent == nullptr || IsInactive(ctx, parent->GetNodeId())
                    || parent->GetType() != TaskType::AIV_SET_FLAG || !SameSetWaitEvent(parent, waitNode)) {
                    continue;
                }
                if (matched != nullptr) {
                    return nullptr;
                }
                matched = parent;
            }
            return matched;
        }

        bool HasActiveChild(const AivLaunchContext& ctx, const TaskNode* parent, const TaskNode* target)
        {
            if (parent == nullptr || target == nullptr) {
                return false;
            }
            const NodeId targetId = target->GetNodeId();
            if (IsInactive(ctx, targetId)) {
                return false;
            }
            for (const TaskNode* child : parent->GetChildren()) {
                if (child != nullptr && child->GetNodeId() == targetId && !IsInactive(ctx, child->GetNodeId())) {
                    return true;
                }
            }
            return false;
        }

        bool MatchCpGmTemplateFromNode(TaskNode* start, const AivLaunchContext& ctx, CpGmIter& iter)
        {
            if (start == nullptr || IsInactive(ctx, start->GetNodeId())) {
                return false;
            }
            iter = CpGmIter{};
            iter[0] = start;
            if (!IsValidCpGmDataNode(iter[0], PIPE_MTE2, true)) {
                return false;
            }
            iter[1] = FindOnlyChildByType(ctx, iter[0], TaskType::AIV_SET_FLAG);
            iter[2] = FindOnlyWaitChildForSet(ctx, iter[1]);
            iter[3] = FindOnlyChildByType(ctx, iter[2], TaskType::TRANS_MEM);
            if (iter[3] == nullptr) {
                iter[3] = FindOnlyChildByType(ctx, iter[2], TaskType::REDUCE);
            }
            iter[4] = FindOnlyChildByType(ctx, iter[3], TaskType::AIV_SET_FLAG);
            iter[5] = FindOnlyWaitChildForSet(ctx, iter[4]);
            for (TaskNode* node : iter) {
                if (node == nullptr || IsInactive(ctx, node->GetNodeId())) {
                    return false;
                }
            }

            if (!HasActiveChild(ctx, iter[1], iter[5])) {
                return false;
            }

            if (FindOnlySetParentForWait(ctx, iter[2]) != iter[1]) {
                return false;
            }
            if (FindOnlySetParentForWait(ctx, iter[5]) != iter[4]) {
                return false;
            }

            if (!IsValidCpGmDataNode(iter[0], PIPE_MTE2, true)
                || !MatchPipeEventNode(iter[1], TaskType::AIV_SET_FLAG, PIPE_MTE2, PIPE_MTE2, PIPE_MTE3)
                || !MatchPipeEventNode(iter[2], TaskType::AIV_WAIT_FLAG, PIPE_MTE3, PIPE_MTE2, PIPE_MTE3)
                || !IsValidCpGmDataNode(iter[3], PIPE_MTE3, false)
                || !MatchPipeEventNode(iter[4], TaskType::AIV_SET_FLAG, PIPE_MTE3, PIPE_MTE3, PIPE_MTE2)
                || !MatchPipeEventNode(iter[5], TaskType::AIV_WAIT_FLAG, PIPE_MTE2, PIPE_MTE3, PIPE_MTE2)) {
                return false;
            }
            if (!SameSetWaitEvent(iter[1], iter[2]) || !SameSetWaitEvent(iter[4], iter[5])) {
                return false;
            }
            const TaskPosition& position = iter[0]->GetPosition();
            for (TaskNode* node : iter) {
                if (!SamePositionScope(position, node->GetPosition())) {
                    return false;
                }
            }
            return true;
        }

        bool ValidateCpGmRun(const CpGmLoopGather& gather)
        {
            if (gather.templateLoop.size() <= 1U) {
                return false;
            }
            const CpGmIter& first = gather.templateLoop.front();
            for (const CpGmIter& iter : gather.templateLoop) {
                if (iter[0]->GetType() != first[0]->GetType() || iter[3]->GetType() != first[3]->GetType()) {
                    return false;
                }
                if (!DataSliceShapeValid(iter) || !SameUbLayout(iter) || !SameExternalIdentityAsFirst(first, iter)) {
                    return false;
                }
                for (size_t idx : {1U, 2U, 4U, 5U}) {
                    if (!SameEventExceptTaskId(first[idx], iter[idx])) {
                        return false;
                    }
                }
                for (size_t idx : {0U, 3U}) {
                    if (!SameDataTypeAndOp(first[idx], iter[idx])) {
                        return false;
                    }
                }
            }
            return true;
        }

        bool CollectCpGmBlockTopo(
            const AivLaunchContext& ctx, const std::set<NodeId>& candidateNodeIds, std::vector<NodeId>& topo)
        {
            topo.clear();
            std::set<NodeId> blockNodes;
            for (NodeId nodeId : candidateNodeIds) {
                if (IsInactive(ctx, nodeId)) {
                    continue;
                }
                blockNodes.insert(nodeId);
            }
            if (blockNodes.empty()) {
                return true;
            }

            std::map<NodeId, uint32_t> indegree;
            std::map<NodeId, std::vector<NodeId>> children;
            for (NodeId nodeId : blockNodes) {
                indegree[nodeId] = 0;
            }
            for (NodeId nodeId : blockNodes) {
                const TaskNode* node = ctx.graph->GetNode(nodeId);
                if (node == nullptr) {
                    return false;
                }
                for (const TaskNode* child : node->GetChildren()) {
                    if (child == nullptr) {
                        return false;
                    }
                    const NodeId childId = child->GetNodeId();
                    if (blockNodes.count(childId) == 0) {
                        continue;
                    }
                    children[nodeId].push_back(childId);
                    ++indegree[childId];
                }
            }

            auto lessByTaskId = [&ctx](NodeId lhs, NodeId rhs) {
                const TaskNode* lhsNode = ctx.graph->GetNode(lhs);
                const TaskNode* rhsNode = ctx.graph->GetNode(rhs);
                const uint32_t lhsTaskId
                    = lhsNode == nullptr ? std::numeric_limits<uint32_t>::max() : lhsNode->GetPosition().taskId;
                const uint32_t rhsTaskId
                    = rhsNode == nullptr ? std::numeric_limits<uint32_t>::max() : rhsNode->GetPosition().taskId;
                if (lhsTaskId != rhsTaskId) {
                    return lhsTaskId > rhsTaskId;
                }
                return lhs > rhs;
            };
            std::priority_queue<NodeId, std::vector<NodeId>, decltype(lessByTaskId)> ready(lessByTaskId);
            for (const auto& entry : indegree) {
                if (entry.second == 0) {
                    ready.push(entry.first);
                }
            }
            while (!ready.empty()) {
                const NodeId nodeId = ready.top();
                ready.pop();
                topo.push_back(nodeId);
                for (NodeId childId : children[nodeId]) {
                    auto iter = indegree.find(childId);
                    if (iter == indegree.end()) {
                        continue;
                    }
                    if (--iter->second == 0) {
                        ready.push(childId);
                    }
                }
            }
            return topo.size() == blockNodes.size();
        }

        uint32_t AllocateSyntheticTaskId(AivLaunchContext& ctx) { return ctx.nextSyntheticTaskId++; }

        TaskPosition MakeSyntheticPosition(AivLaunchContext& ctx, const TaskNode* source)
        {
            TaskPosition position = source == nullptr ? TaskPosition{} : source->GetPosition();
            position.taskId = AllocateSyntheticTaskId(ctx);
            return position;
        }

        std::unique_ptr<TaskNode> CloneSyntheticSyncNode(const TaskNode* source, const TaskPosition& position)
        {
            if (source == nullptr) {
                return nullptr;
            }
            if (source->GetType() == TaskType::AIV_SET_FLAG) {
                const auto* setFlag = dynamic_cast<const TaskAivSetFlag*>(source);
                if (setFlag == nullptr) {
                    return nullptr;
                }
                return std::make_unique<TaskAivSetFlag>(setFlag->GetEvent());
            }
            if (source->GetType() == TaskType::AIV_WAIT_FLAG) {
                const auto* waitFlag = dynamic_cast<const TaskAivWaitFlag*>(source);
                if (waitFlag == nullptr) {
                    return nullptr;
                }
                return std::make_unique<TaskAivWaitFlag>(waitFlag->GetEvent());
            }
            return nullptr;
        }

        std::vector<uint32_t> CollectSourceTaskIds(const CpGmLoopGather& gather, size_t column)
        {
            std::vector<uint32_t> taskIds;
            taskIds.reserve(gather.templateLoop.size());
            for (const CpGmIter& iter : gather.templateLoop) {
                taskIds.push_back(iter[column]->GetPosition().taskId);
            }
            return taskIds;
        }

        std::unique_ptr<TaskNode> BuildBatchNodeForColumn(const CpGmLoopGather& gather, size_t column)
        {
            std::vector<MemSlice> srcs;
            std::vector<MemSlice> dsts;
            srcs.reserve(gather.templateLoop.size());
            dsts.reserve(gather.templateLoop.size());

            const TaskType taskType = gather.templateLoop.front()[column]->GetType();
            uint8_t dataType = 0;
            uint8_t reduceOp = 0;
            for (const CpGmIter& iter : gather.templateLoop) {
                MemSlice src;
                MemSlice dst;
                uint8_t curDataType = 0;
                uint8_t curReduceOp = 0;
                if (!GetDataSlices(iter[column], src, dst, curDataType, curReduceOp)) {
                    return nullptr;
                }
                if (iter == gather.templateLoop.front()) {
                    dataType = curDataType;
                    reduceOp = curReduceOp;
                }
                srcs.push_back(src);
                dsts.push_back(dst);
            }

            std::vector<MemSlice> mergedSrcs;
            std::vector<MemSlice> mergedDsts;
            const bool srcIsUb = !srcs.empty() && srcs.front().memType == MemType::AIV_UB;
            const bool dstIsUb = !dsts.empty() && dsts.front().memType == MemType::AIV_UB;
            if (srcIsUb) {
                mergedSrcs = MergeMemSliceIntervals(srcs);
            } else if (!BuildContinuousMergedSlices(srcs, mergedSrcs)) {
                return nullptr;
            }
            if (dstIsUb) {
                mergedDsts = MergeMemSliceIntervals(dsts);
            } else if (!BuildContinuousMergedSlices(dsts, mergedDsts)) {
                return nullptr;
            }

            if (taskType == TaskType::TRANS_MEM) {
                auto batch = std::make_unique<TaskBatchTransMem>(ProtocolType::SDMA);
                batch->SetSrcMemSlices(std::move(srcs));
                batch->SetDstMemSlices(std::move(dsts));
                batch->SetMergedSrcMemSlices(std::move(mergedSrcs));
                batch->SetMergedDstMemSlices(std::move(mergedDsts));
                return batch;
            }
            if (taskType == TaskType::REDUCE) {
                auto batch = std::make_unique<TaskBatchReduce>(dataType, reduceOp, ProtocolType::SDMA);
                std::vector<std::vector<MemSlice>> srcGroups;
                srcGroups.reserve(srcs.size());
                for (const MemSlice& src : srcs) {
                    srcGroups.push_back({src});
                }
                std::vector<std::vector<MemSlice>> mergedSrcGroups;
                if (mergedDsts.size() == 1U && !mergedSrcs.empty()) {
                    mergedSrcGroups.push_back(mergedSrcs);
                } else {
                    for (const MemSlice& src : srcs) {
                        mergedSrcGroups.push_back({src});
                    }
                    mergedDsts = dsts;
                }
                batch->SetSrcMemSlices(std::move(srcGroups));
                batch->SetDstMemSlices(std::move(dsts));
                batch->SetMergedSrcMemSlices(std::move(mergedSrcGroups));
                batch->SetMergedDstMemSlices(std::move(mergedDsts));
                return batch;
            }
            return nullptr;
        }

        HcclResult AppendCpGmMergedNode(
            AivLaunchContext& ctx, CpGmLoopGather& gather, size_t column, std::unique_ptr<TaskNode> node,
            const TaskPosition& position)
        {
            if (node == nullptr) {
                return HCCL_E_INTERNAL;
            }
            NodeId nodeId = INVALID_NODE_ID;
            HcclResult ret = ctx.graph->AppendGeneratedNode(std::move(node), position, nodeId);
            if (ret != HCCL_SUCCESS) {
                return ret;
            }
            ctx.internalNodeIds.push_back(nodeId);
            gather.merged[column] = ctx.graph->GetNode(nodeId);
            ctx.cpGmMergeSourceTaskIds[nodeId] = CollectSourceTaskIds(gather, column);
            ++ctx.cpGmGeneratedNodeCount;
            return HCCL_SUCCESS;
        }

        bool CollectCpGmBoundaryNodes(
            const CpGmLoopGather& gather, std::set<NodeId>& runNodes,
            std::set<std::pair<NodeId, size_t>>& externalParentEdges,
            std::set<std::pair<size_t, NodeId>>& externalChildEdges)
        {
            runNodes.clear();
            externalParentEdges.clear();
            externalChildEdges.clear();
            for (const CpGmIter& iter : gather.templateLoop) {
                for (TaskNode* node : iter) {
                    runNodes.insert(node->GetNodeId());
                }
            }
            const NodeId firstNodeId = gather.templateLoop.front()[0]->GetNodeId();
            const NodeId firstMte3NodeId = gather.templateLoop.front()[2]->GetNodeId();
            const NodeId lastMte3NodeId = gather.templateLoop.back()[4]->GetNodeId();
            const NodeId lastMte2NodeId = gather.templateLoop.back()[5]->GetNodeId();
            for (const CpGmIter& iter : gather.templateLoop) {
                for (TaskNode* node : iter) {
                    for (TaskNode* parent : node->GetParents()) {
                        if (parent == nullptr) {
                            return false;
                        }
                        const NodeId parentId = parent->GetNodeId();
                        if (runNodes.count(parentId) == 0) {
                            const NodeId nodeId = node->GetNodeId();
                            if (nodeId == firstNodeId) {
                                externalParentEdges.insert({parentId, 0U});
                            } else if (nodeId == firstMte3NodeId) {
                                externalParentEdges.insert({parentId, 2U});
                            } else {
                                return false;
                            }
                        }
                    }
                    for (TaskNode* child : node->GetChildren()) {
                        if (child == nullptr) {
                            return false;
                        }
                        const NodeId childId = child->GetNodeId();
                        if (runNodes.count(childId) == 0) {
                            const NodeId nodeId = node->GetNodeId();
                            if (nodeId == lastMte3NodeId) {
                                externalChildEdges.insert({4U, childId});
                            } else if (nodeId == lastMte2NodeId) {
                                externalChildEdges.insert({5U, childId});
                            } else {
                                return false;
                            }
                        }
                    }
                }
            }
            return true;
        }

        HcclResult RemoveRunEdges(AivLaunchContext& ctx, const std::set<NodeId>& runNodes)
        {
            std::vector<std::pair<NodeId, NodeId>> edges;
            for (NodeId nodeId : runNodes) {
                TaskNode* node = ctx.graph->GetNode(nodeId);
                if (node == nullptr) {
                    return HCCL_E_PTR;
                }
                for (TaskNode* parent : node->GetParents()) {
                    if (parent != nullptr) {
                        edges.push_back({parent->GetNodeId(), nodeId});
                    }
                }
                for (TaskNode* child : node->GetChildren()) {
                    if (child != nullptr) {
                        edges.push_back({nodeId, child->GetNodeId()});
                    }
                }
            }
            std::sort(edges.begin(), edges.end());
            edges.erase(std::unique(edges.begin(), edges.end()), edges.end());
            for (const auto& edge : edges) {
                HcclResult ret = ctx.graph->RemoveEdge(edge.first, edge.second);
                if (ret != HCCL_SUCCESS) {
                    return ret;
                }
            }
            return HCCL_SUCCESS;
        }

        HcclResult ReplaceCpGmRun(AivLaunchContext& ctx, CpGmLoopGather& gather)
        {
            if (!ValidateCpGmRun(gather) || !CanMergeCpGmRun(ctx, gather)) {
                ++ctx.cpGmLoopSkipCount;
                return HCCL_SUCCESS;
            }

            std::set<NodeId> runNodes;
            std::set<std::pair<NodeId, size_t>> externalParentEdges;
            std::set<std::pair<size_t, NodeId>> externalChildEdges;
            if (!CollectCpGmBoundaryNodes(gather, runNodes, externalParentEdges, externalChildEdges)) {
                ++ctx.cpGmLoopSkipCount;
                return HCCL_SUCCESS;
            }

            HcclResult ret = AppendCpGmMergedNode(
                ctx, gather, 0, BuildBatchNodeForColumn(gather, 0),
                MakeSyntheticPosition(ctx, gather.templateLoop.front()[0]));
            if (ret != HCCL_SUCCESS) {
                return ret;
            }
            for (size_t column : {1U, 2U}) {
                const TaskPosition position = MakeSyntheticPosition(ctx, gather.templateLoop.front()[column]);
                ret = AppendCpGmMergedNode(
                    ctx, gather, column, CloneSyntheticSyncNode(gather.templateLoop.front()[column], position),
                    position);
                if (ret != HCCL_SUCCESS) {
                    return ret;
                }
            }
            ret = AppendCpGmMergedNode(
                ctx, gather, 3, BuildBatchNodeForColumn(gather, 3),
                MakeSyntheticPosition(ctx, gather.templateLoop.front()[3]));
            if (ret != HCCL_SUCCESS) {
                return ret;
            }
            for (size_t column : {4U, 5U}) {
                const TaskPosition position = MakeSyntheticPosition(ctx, gather.templateLoop.front()[column]);
                ret = AppendCpGmMergedNode(
                    ctx, gather, column, CloneSyntheticSyncNode(gather.templateLoop.front()[column], position),
                    position);
                if (ret != HCCL_SUCCESS) {
                    return ret;
                }
            }

            ret = RemoveRunEdges(ctx, runNodes);
            if (ret != HCCL_SUCCESS) {
                return ret;
            }
            for (const auto& edge : externalParentEdges) {
                TaskNode* target = gather.merged[edge.second];
                if (target == nullptr) {
                    return HCCL_E_INTERNAL;
                }
                ret = AddEdge(ctx.graph, edge.first, target->GetNodeId());
                if (ret != HCCL_SUCCESS) {
                    return ret;
                }
            }
            const std::array<std::pair<size_t, size_t>, 6> internalEdges{
                {{0U, 1U}, {1U, 5U}, {1U, 2U}, {2U, 3U}, {3U, 4U}, {4U, 5U}}};
            for (const auto& edge : internalEdges) {
                TaskNode* source = gather.merged[edge.first];
                TaskNode* target = gather.merged[edge.second];
                if (source == nullptr || target == nullptr) {
                    return HCCL_E_INTERNAL;
                }
                ret = AddEdge(ctx.graph, source->GetNodeId(), target->GetNodeId());
                if (ret != HCCL_SUCCESS) {
                    return ret;
                }
            }
            for (const auto& edge : externalChildEdges) {
                TaskNode* source = gather.merged[edge.first];
                if (source == nullptr) {
                    return HCCL_E_INTERNAL;
                }
                ret = AddEdge(ctx.graph, source->GetNodeId(), edge.second);
                if (ret != HCCL_SUCCESS) {
                    return ret;
                }
            }
            for (NodeId nodeId : runNodes) {
                ctx.inactiveNodeIds.insert(nodeId);
            }
            ++ctx.cpGmLoopMergeCount;
            ctx.cpGmMergedIterationCount += gather.templateLoop.size();
            ctx.cpGmMergedOriginalNodeCount += runNodes.size();
            ctx.cpGmInactiveNodeCount += runNodes.size();
            return HCCL_SUCCESS;
        }

        HcclResult FlushCpGmGather(AivLaunchContext& ctx, CpGmLoopGather& gather)
        {
            if (gather.templateLoop.size() > 1U) {
                HcclResult ret = ReplaceCpGmRun(ctx, gather);
                if (ret != HCCL_SUCCESS) {
                    return ret;
                }
            }
            gather = CpGmLoopGather{};
            return HCCL_SUCCESS;
        }

        HcclResult MergeCpGM2GMLoops(AivLaunchContext& ctx)
        {
            ctx.dagNodeCountBeforeCpGmMerge = CountReachableActiveInternalNodes(ctx);
            // 按 block 分桶（只收 MTE2/MTE3 管线节点）：原实现每个 block 都全量扫一遍
            // internalNodeIds，block 数多时是逐 block × 全节点 的重复扫描。
            std::map<uint32_t, std::set<NodeId>> mteNodesByBlock;
            for (NodeId nodeId : ctx.internalNodeIds) {
                const TaskNode* node = ctx.graph->GetNode(nodeId);
                if (node == nullptr) {
                    continue;
                }
                const TaskPosition& position = node->GetPosition();
                if (position.pipe == PIPE_MTE2 || position.pipe == PIPE_MTE3) {
                    mteNodesByBlock[position.blockId].insert(nodeId);
                }
            }
            for (const auto& block : ctx.snapshot.blocks) {
                const auto bucketIter = mteNodesByBlock.find(block.blockIdx);
                if (bucketIter == mteNodesByBlock.end()) {
                    continue; // 该 block 无 MTE 管线节点，拓扑为空，原实现同样直接跳过
                }
                std::vector<NodeId> topo;
                if (!CollectCpGmBlockTopo(ctx, bucketIter->second, topo)) {
                    HCCL_VM_WARN(
                        "Skip CpGM-to-GM merge for one block because the block DAG order could not "
                        "be determined, rankId={}, launchId={}, blockId={}, snapshotFile={}",
                        ctx.placeholder->GetDeviceId(), ctx.placeholder->GetLaunchIdx(), block.blockIdx,
                        ctx.snapshot.filePath);
                    continue;
                }

                CpGmLoopGather gather;
                std::set<NodeId> consumed; // 记录节点已经作为某个完整模板的一部分被识别过
                for (size_t index = 0; index < topo.size(); ++index) {
                    CpGmIter iter{};
                    TaskNode* node = ctx.graph->GetNode(topo[index]);
                    if (node == nullptr) {
                        continue;
                    }
                    if (consumed.count(node->GetNodeId()) != 0) {
                        continue;
                    }
                    if (MatchCpGmTemplateFromNode(node, ctx, iter)) {
                        gather.templateLoop.push_back(iter);
                        for (TaskNode* matchedNode : iter) {
                            consumed.insert(matchedNode->GetNodeId());
                        }
                        continue;
                    }
                    HcclResult ret = FlushCpGmGather(ctx, gather);
                    if (ret != HCCL_SUCCESS) {
                        return ret;
                    }
                }
                HcclResult ret = FlushCpGmGather(ctx, gather);
                if (ret != HCCL_SUCCESS) {
                    return ret;
                }
            }
            ctx.dagNodeCountAfterCpGmMerge = CountReachableActiveInternalNodes(ctx);
            HCCL_VM_INFO(
                "Finished CpGM-to-GM merge analysis:\n"
                "  ctx: rankId={}, launchId={}\n"
                "  tasks: taskJsonTotalTaskCount={}, dagNodeCountBeforeMerge={}, dagNodeCountAfterMerge={}\n"
                "  merge: cpGmLoopMergeCount={}, cpGmMergedIterationCount={}, cpGmMergedOriginalNodeCount={}\n"
                "  nodes: cpGmGeneratedNodeCount={}, cpGmInactiveNodeCount={}",
                ctx.placeholder->GetDeviceId(), ctx.placeholder->GetLaunchIdx(), ctx.taskJsonTotalTaskCount,
                ctx.dagNodeCountBeforeCpGmMerge, ctx.dagNodeCountAfterCpGmMerge, ctx.cpGmLoopMergeCount,
                ctx.cpGmMergedIterationCount, ctx.cpGmMergedOriginalNodeCount, ctx.cpGmGeneratedNodeCount,
                ctx.cpGmInactiveNodeCount);
            return HCCL_SUCCESS;
        }

        class DisjointSet {
        public:
            explicit DisjointSet(size_t size) : parent_(size), rank_(size, 0)
            {
                for (size_t i = 0; i < size; ++i) {
                    parent_[i] = i;
                }
            }

            size_t Find(size_t index)
            {
                if (parent_[index] != index) {
                    parent_[index] = Find(parent_[index]);
                }
                return parent_[index];
            }

            void Union(size_t lhs, size_t rhs)
            {
                size_t lhsRoot = Find(lhs);
                size_t rhsRoot = Find(rhs);
                if (lhsRoot == rhsRoot) {
                    return;
                }
                if (rank_[lhsRoot] < rank_[rhsRoot]) {
                    parent_[lhsRoot] = rhsRoot;
                } else if (rank_[lhsRoot] > rank_[rhsRoot]) {
                    parent_[rhsRoot] = lhsRoot;
                } else {
                    parent_[rhsRoot] = lhsRoot;
                    ++rank_[lhsRoot];
                }
            }

        private:
            std::vector<size_t> parent_;
            std::vector<uint8_t> rank_;
        };

        std::vector<MergeGroup> BuildPipeBarrierGroups(const AivLaunchContext& ctx)
        {
            std::vector<AivNodeRecord> barriers;
            for (const auto& entry : ctx.taskIdToNode) {
                if (entry.second.task != nullptr && entry.second.task->taskType == AivRuntimeTaskTypeV3::PIPE_BARRIER) {
                    barriers.push_back(entry.second);
                }
            }
            if (barriers.empty()) {
                return {};
            }
            // taskIdToNode 改为哈希索引后，仅在依赖有序语义的合并入口恢复 taskId 升序。
            std::sort(barriers.begin(), barriers.end(), [](const AivNodeRecord& lhs, const AivNodeRecord& rhs) {
                return lhs.task->taskId < rhs.task->taskId;
            });

            std::unordered_map<uint32_t, size_t> taskIdToIndex;
            taskIdToIndex.reserve(barriers.size());
            for (size_t i = 0; i < barriers.size(); ++i) {
                taskIdToIndex[barriers[i].task->taskId] = i;
            }
            DisjointSet dsu(barriers.size());
            for (size_t i = 0; i < barriers.size(); ++i) {
                dsu.Union(i, i);
                for (uint32_t peerTaskId : barriers[i].task->barrierGroupTaskIds) {
                    auto peerIter = taskIdToIndex.find(peerTaskId);
                    if (peerIter != taskIdToIndex.end()) {
                        dsu.Union(i, peerIter->second);
                    }
                }
            }

            std::map<size_t, MergeGroup> groupsByRoot;
            for (size_t i = 0; i < barriers.size(); ++i) {
                MergeGroup& group = groupsByRoot[dsu.Find(i)];
                group.memberNodeIds.push_back(barriers[i].nodeId);
                group.memberTaskIds.push_back(barriers[i].task->taskId);
                group.memberPipes.push_back(barriers[i].task->curPipe);
                group.topoOrder = group.memberNodeIds.size() == 1 ? barriers[i].order :
                                                                    std::min(group.topoOrder, barriers[i].order);
                group.blockId = barriers[i].task->blockId;
                group.pipeType = barriers[i].task->pipeType;
            }

            std::vector<MergeGroup> groups;
            groups.reserve(groupsByRoot.size());
            for (auto& entry : groupsByRoot) {
                std::sort(entry.second.memberTaskIds.begin(), entry.second.memberTaskIds.end());
                groups.push_back(std::move(entry.second));
            }
            std::sort(groups.begin(), groups.end(), [](const MergeGroup& lhs, const MergeGroup& rhs) {
                return lhs.topoOrder < rhs.topoOrder;
            });
            return groups;
        }

        std::vector<MergeGroup> BuildSyncAllGroups(const AivLaunchContext& ctx)
        {
            std::vector<AivNodeRecord> syncTasks;
            for (const auto& entry : ctx.taskIdToNode) {
                const AivNodeRecord& record = entry.second;
                if (record.task != nullptr && record.task->taskType == AivRuntimeTaskTypeV3::SYNC_ALL) {
                    syncTasks.push_back(record);
                }
            }
            std::sort(syncTasks.begin(), syncTasks.end(), [](const AivNodeRecord& lhs, const AivNodeRecord& rhs) {
                return lhs.task->taskId < rhs.task->taskId;
            });

            std::map<uint32_t, MergeGroup> groupsByRound;
            for (const AivNodeRecord& record : syncTasks) {
                MergeGroup& group = groupsByRound[record.task->syncRound];
                group.memberNodeIds.push_back(record.nodeId);
                group.memberTaskIds.push_back(record.task->taskId);
                group.memberPipes.push_back(record.task->curPipe);
                group.topoOrder
                    = group.memberNodeIds.size() == 1 ? record.order : std::min(group.topoOrder, record.order);
                group.syncRound = record.task->syncRound;
            }

            std::vector<MergeGroup> groups;
            groups.reserve(groupsByRound.size());
            for (auto& entry : groupsByRound) {
                std::sort(entry.second.memberTaskIds.begin(), entry.second.memberTaskIds.end());
                groups.push_back(std::move(entry.second));
            }
            std::sort(groups.begin(), groups.end(), [](const MergeGroup& lhs, const MergeGroup& rhs) {
                return lhs.topoOrder < rhs.topoOrder;
            });
            return groups;
        }

        HcclResult MergePipeBarrierGroups(AivLaunchContext& ctx)
        {
            const std::vector<MergeGroup> groups = BuildPipeBarrierGroups(ctx);
            for (const MergeGroup& group : groups) {
                if (group.memberNodeIds.empty()) {
                    continue;
                }
                std::set<uint32_t> memberPipes;
                for (NodeId memberNodeId : group.memberNodeIds) {
                    TaskNode* member = ctx.graph->GetNode(memberNodeId);
                    const auto* barrier = dynamic_cast<const TaskAivPipeBarrier*>(member);
                    if (barrier == nullptr) {
                        HCCL_VM_ERROR(
                            "{} One PipeBarrier group member is not a valid PipeBarrier node, "
                            "rankId={}, launchId={}, nodeId={}, snapshotFile={}",
                            MakeErrorCodeText(ErrorCode::GRAPH_STRUCTURE_INVALID), ctx.placeholder->GetDeviceId(),
                            ctx.placeholder->GetLaunchIdx(), memberNodeId, ctx.snapshot.filePath);
                        return HCCL_E_INTERNAL;
                    }
                    const TaskPosition& memberPosition = barrier->GetPosition();
                    if (memberPosition.blockId != group.blockId) {
                        HCCL_VM_ERROR(
                            "{} One PipeBarrier group mixes tasks from different blocks, rankId={}, "
                            "launchId={}, expectedBlockId={}, actualBlockId={}, memberTaskId={}, snapshotFile={}",
                            MakeErrorCodeText(ErrorCode::GRAPH_STRUCTURE_INVALID), ctx.placeholder->GetDeviceId(),
                            ctx.placeholder->GetLaunchIdx(), group.blockId, memberPosition.blockId,
                            memberPosition.taskId, ctx.snapshot.filePath);
                        return HCCL_E_INTERNAL;
                    }
                    if (!memberPipes.insert(memberPosition.pipe).second) {
                        HCCL_VM_ERROR(
                            "{} One PipeBarrier group contains two tasks from the same pipe, "
                            "rankId={}, launchId={}, blockId={}, duplicatedPipeId={}, snapshotFile={}",
                            MakeErrorCodeText(ErrorCode::GRAPH_STRUCTURE_INVALID), ctx.placeholder->GetDeviceId(),
                            ctx.placeholder->GetLaunchIdx(), group.blockId, memberPosition.pipe, ctx.snapshot.filePath);
                        return HCCL_E_INTERNAL;
                    }
                }
                if (group.pipeType == PIPE_ALL) {
                    for (uint32_t pipe = 0; pipe < AIV_PIPE_NUM; ++pipe) {
                        if (memberPipes.count(pipe) != 0) {
                            continue;
                        }
                        std::ostringstream existingPipeIds;
                        existingPipeIds << "[";
                        for (size_t i = 0; i < group.memberPipes.size(); ++i) {
                            if (i != 0) {
                                existingPipeIds << ",";
                            }
                            existingPipeIds << group.memberPipes[i];
                        }
                        existingPipeIds << "]";
                        std::ostringstream memberTaskIds;
                        memberTaskIds << "[";
                        for (size_t i = 0; i < group.memberTaskIds.size(); ++i) {
                            if (i != 0) {
                                memberTaskIds << ",";
                            }
                            memberTaskIds << group.memberTaskIds[i];
                        }
                        memberTaskIds << "]";
                        HCCL_VM_ERROR(
                            "{} One PIPE_ALL PipeBarrier is incomplete because one pipe is missing, "
                            "rankId={}, launchId={}, blockId={}, missingPipeId={}, existingPipeIds={}, "
                            "memberTaskIds={}, "
                            "snapshotFile={}",
                            MakeErrorCodeText(ErrorCode::GRAPH_MEMBER_MISSING), ctx.placeholder->GetDeviceId(),
                            ctx.placeholder->GetLaunchIdx(), group.blockId, pipe, existingPipeIds.str(),
                            memberTaskIds.str(), ctx.snapshot.filePath);
                        return HCCL_E_INTERNAL;
                    }
                }
                AivBarrierInfo info;
                const uint32_t mergedTaskId
                    = group.memberTaskIds.empty() ? std::numeric_limits<uint32_t>::max() : group.memberTaskIds.front();
                info.pipeType = group.pipeType;
                info.merged = true;
                info.memberNodeIds = group.memberNodeIds;
                info.memberTaskIds = group.memberTaskIds;
                info.memberPipes = group.memberPipes;

                NodeId mergeNodeId = INVALID_NODE_ID;
                const TaskPosition position = MakeAivPosition(
                    ctx.snapshot.deviceId, ctx.snapshot.rankId, ctx.placeholder->GetLaunchIdx(), group.blockId,
                    std::numeric_limits<uint32_t>::max(), mergedTaskId, ctx.placeholder->GetOperatorId(), ctx.storage,
                    ctx.placeholder->GetPosition());
                HcclResult ret = ctx.graph->AppendGeneratedNode(
                    std::make_unique<TaskAivPipeBarrier>(std::move(info)), position, mergeNodeId);
                if (ret != HCCL_SUCCESS) {
                    return ret;
                }
                ctx.internalNodeIds.push_back(mergeNodeId);
                for (NodeId memberNodeId : group.memberNodeIds) {
                    ret = RewireGroupMember(ctx.graph, memberNodeId, mergeNodeId);
                    if (ret != HCCL_SUCCESS) {
                        return ret;
                    }
                }
                ++ctx.pipeBarrierMergeCount;
            }
            return HCCL_SUCCESS;
        }

        HcclResult MergeSyncAllGroups(AivLaunchContext& ctx)
        {
            const std::vector<MergeGroup> groups = BuildSyncAllGroups(ctx);
            const size_t expectedMemberCount = ctx.snapshot.blocks.size() * AIV_PIPE_NUM;
            for (const MergeGroup& group : groups) {
                if (group.memberNodeIds.empty()) {
                    continue;
                }
                if (expectedMemberCount != 0 && group.memberNodeIds.size() != expectedMemberCount) {
                    HCCL_VM_ERROR(
                        "{} One SyncAll group is incomplete because it does not contain one member "
                        "for every expected block/pipe pair, rankId={}, launchId={}, syncRound={}, actualCount={}, "
                        "expectedCount={}, snapshotFile={}",
                        MakeErrorCodeText(ErrorCode::GRAPH_MEMBER_MISSING), ctx.placeholder->GetDeviceId(),
                        ctx.placeholder->GetLaunchIdx(), group.syncRound, group.memberNodeIds.size(),
                        expectedMemberCount, ctx.snapshot.filePath);
                    return HCCL_E_INTERNAL;
                }
                std::set<std::pair<uint32_t, uint32_t>> members;
                for (NodeId memberNodeId : group.memberNodeIds) {
                    TaskNode* member = ctx.graph->GetNode(memberNodeId);
                    const auto* syncAll = dynamic_cast<const TaskAivSyncAll*>(member);
                    if (syncAll == nullptr) {
                        HCCL_VM_ERROR(
                            "{} One SyncAll group member is not a valid SyncAll node, rankId={}, "
                            "launchId={}, syncRound={}, nodeId={}, snapshotFile={}",
                            MakeErrorCodeText(ErrorCode::GRAPH_STRUCTURE_INVALID), ctx.placeholder->GetDeviceId(),
                            ctx.placeholder->GetLaunchIdx(), group.syncRound, memberNodeId, ctx.snapshot.filePath);
                        return HCCL_E_INTERNAL;
                    }
                    const TaskPosition& position = syncAll->GetPosition();
                    if (!members.insert({position.blockId, position.pipe}).second) {
                        HCCL_VM_ERROR(
                            "{} One SyncAll group contains duplicate members for the same "
                            "block/pipe pair, rankId={}, launchId={}, syncRound={}, blockId={}, pipeId={}, "
                            "snapshotFile={}",
                            MakeErrorCodeText(ErrorCode::GRAPH_STRUCTURE_INVALID), ctx.placeholder->GetDeviceId(),
                            ctx.placeholder->GetLaunchIdx(), group.syncRound, position.blockId, position.pipe,
                            ctx.snapshot.filePath);
                        return HCCL_E_INTERNAL;
                    }
                }
                for (const auto& block : ctx.snapshot.blocks) {
                    for (uint32_t pipe = 0; pipe < AIV_PIPE_NUM; ++pipe) {
                        if (members.count({block.blockIdx, pipe}) != 0) {
                            continue;
                        }
                        HCCL_VM_ERROR(
                            "{} One SyncAll group is incomplete because a block/pipe member is "
                            "missing, rankId={}, launchId={}, syncRound={}, missingBlockId={}, missingPipeId={}, "
                            "snapshotFile={}",
                            MakeErrorCodeText(ErrorCode::GRAPH_MEMBER_MISSING), ctx.placeholder->GetDeviceId(),
                            ctx.placeholder->GetLaunchIdx(), group.syncRound, block.blockIdx, pipe,
                            ctx.snapshot.filePath);
                        return HCCL_E_INTERNAL;
                    }
                }
                AivSyncAllInfo info;
                const uint32_t mergedTaskId
                    = group.memberTaskIds.empty() ? std::numeric_limits<uint32_t>::max() : group.memberTaskIds.front();
                info.syncRound = group.syncRound;
                info.merged = true;
                info.memberNodeIds = group.memberNodeIds;
                info.memberTaskIds = group.memberTaskIds;
                info.memberPipes = group.memberPipes;

                NodeId mergeNodeId = INVALID_NODE_ID;
                const TaskPosition position = MakeAivPosition(
                    ctx.snapshot.deviceId, ctx.snapshot.rankId, ctx.placeholder->GetLaunchIdx(),
                    std::numeric_limits<uint32_t>::max(), std::numeric_limits<uint32_t>::max(), mergedTaskId,
                    ctx.placeholder->GetOperatorId(), ctx.storage, ctx.placeholder->GetPosition());
                HcclResult ret = ctx.graph->AppendGeneratedNode(
                    std::make_unique<TaskAivSyncAll>(std::move(info)), position, mergeNodeId);
                if (ret != HCCL_SUCCESS) {
                    return ret;
                }
                ctx.internalNodeIds.push_back(mergeNodeId);
                for (NodeId memberNodeId : group.memberNodeIds) {
                    ret = RewireGroupMember(ctx.graph, memberNodeId, mergeNodeId);
                    if (ret != HCCL_SUCCESS) {
                        return ret;
                    }
                }
                ++ctx.syncAllMergeCount;
            }
            return HCCL_SUCCESS;
        }

        HcclResult ConnectCurrentTailsToEnd(AivLaunchContext& ctx)
        {
            if (ctx.headNodeId == INVALID_NODE_ID || ctx.endNodeId == INVALID_NODE_ID) {
                return HCCL_E_PARA;
            }

            const AivLocalNodeIndex nodeIndex(ctx.internalNodeIds);
            std::vector<uint8_t> reachableInternalNodes(nodeIndex.Size(), 0U);
            std::queue<NodeId> nodeQueue;
            nodeQueue.push(ctx.headNodeId);
            reachableInternalNodes[nodeIndex.Index(ctx.headNodeId)] = 1U;
            while (!nodeQueue.empty()) {
                const NodeId nodeId = nodeQueue.front();
                nodeQueue.pop();
                TaskNode* node = ctx.graph->GetNode(nodeId);
                if (node == nullptr) {
                    return HCCL_E_PTR;
                }
                for (TaskNode* child : node->GetChildren()) {
                    if (child == nullptr) {
                        return HCCL_E_PTR;
                    }
                    const NodeId childId = child->GetNodeId();
                    if (!nodeIndex.Contains(childId) || IsInactive(ctx, childId)) {
                        continue;
                    }
                    const size_t childIndex = nodeIndex.Index(childId);
                    if (reachableInternalNodes[childIndex] != 0U) {
                        continue;
                    }
                    reachableInternalNodes[childIndex] = 1U;
                    nodeQueue.push(childId);
                }
            }

            std::vector<NodeId> tails;
            // 按局部下标递增扫描，保持原 std::set 的 NodeId 升序。
            for (size_t index = 0; index < nodeIndex.Size(); ++index) {
                if (reachableInternalNodes[index] == 0U) {
                    continue;
                }
                const NodeId nodeId = nodeIndex.NodeAt(index);
                TaskNode* node = ctx.graph->GetNode(nodeId);
                if (node == nullptr) {
                    return HCCL_E_PTR;
                }
                if (node->GetType() == TaskType::START || node->GetType() == TaskType::END) {
                    continue;
                }
                bool hasInternalChild = false;
                for (TaskNode* child : node->GetChildren()) {
                    if (child != nullptr && nodeIndex.Contains(child->GetNodeId())) {
                        hasInternalChild = true;
                        break;
                    }
                }
                if (!hasInternalChild) {
                    tails.push_back(nodeId);
                }
            }

            if (tails.empty()) {
                return AddEdge(ctx.graph, ctx.headNodeId, ctx.endNodeId);
            }
            for (NodeId tailNodeId : tails) {
                HcclResult ret = AddEdge(ctx.graph, tailNodeId, ctx.endNodeId);
                if (ret != HCCL_SUCCESS) {
                    return ret;
                }
            }
            return HCCL_SUCCESS;
        }

        HcclResult ReconnectPlaceholder(AivLaunchContext& ctx)
        {
            TaskNode* placeholder = ctx.graph->GetNode(ctx.placeholder->GetNodeId());
            if (placeholder == nullptr) {
                return HCCL_E_PTR;
            }
            std::vector<TaskNode*> originalChildren = placeholder->GetChildren();
            HcclResult ret = AddEdge(ctx.graph, placeholder->GetNodeId(), ctx.headNodeId);
            if (ret != HCCL_SUCCESS) {
                return ret;
            }

            for (TaskNode* child : originalChildren) {
                if (child == nullptr || child->GetNodeId() == ctx.headNodeId) {
                    continue;
                }
                ret = ctx.graph->RemoveEdge(placeholder->GetNodeId(), child->GetNodeId());
                if (ret != HCCL_SUCCESS) {
                    return ret;
                }
                ret = AddEdge(ctx.graph, ctx.endNodeId, child->GetNodeId());
                if (ret != HCCL_SUCCESS) {
                    return ret;
                }
            }
            return HCCL_SUCCESS;
        }

        HcclResult ExpandOneAivGraph(
            TaskGraphGeneratorV3* graph, StorageManager* storage, TaskAivGraph* aivGraph, AivPreparedGraph& prepared,
            AivGraphGenerateOutputV3& output)
        {
            if (graph == nullptr || storage == nullptr || aivGraph == nullptr) {
                return HCCL_E_PTR;
            }

            AivLaunchContext ctx;
            ctx.graph = graph;
            ctx.storage = storage;
            ctx.placeholder = aivGraph;
            // Task JSON filenames are keyed by physical device id. The JSON payload
            // still carries the logical communicator rank for task semantics.
            const DeviceId deviceId = aivGraph->GetDeviceId();
            HcclResult ret = HCCL_SUCCESS;
            // 逐图明细走 DEBUG（防止多 launch 刷屏）并写入 stageStats 供跨图汇总；
            // 汇总结果由 ExpandAivSubGraphs 以 INFO 输出。
            StageTimerOptions stageOptions;
            stageOptions.infoLevel = false;
            stageOptions.logPrefix = "AIV expand stage finished";
            stageOptions.parent = "BuildDagEdges.ExpandAiv";
            stageOptions.sink = &ctx.stageStats;
            {
                // 先于 StageTimer 构造，提前返回时也先落 StageRecord，再补并行准备耗时。
                AivPreparedCostGuard preparedCostGuard{ctx.stageStats, prepared.loadNs};
                StageTimer stageTimer("LoadSnapshot", stageOptions);
                ret = prepared.loadResult;
                if (ret != HCCL_SUCCESS) {
                    HCCL_VM_ERROR(
                        "{} Failed to load the AIV runtime snapshot file, deviceId={}, launchId={}, "
                        "ret={}, loaderMessage={}",
                        MakeErrorCodeText(ErrorCode::GRAPH_RESOURCE_NOT_FOUND), deviceId, aivGraph->GetLaunchIdx(),
                        static_cast<uint32_t>(ret), prepared.errorMessage);
                    return ret;
                }
                ctx.snapshot = std::move(prepared.snapshot);
                ret = ValidateSnapshot(ctx);
                if (ret != HCCL_SUCCESS) {
                    return ret;
                }
                ret = UpdateAivBufferSize(ctx.snapshot.ubBufferSize, "ubBufferSize", ctx, g_checkerAivUbBufferSize);
                if (ret != HCCL_SUCCESS) {
                    return ret;
                }
                ret = UpdateAivBufferSize(
                    ctx.snapshot.aivCommInfoSize, "aivCommInfoSize", ctx, g_checkerAivCommInfoSize);
                if (ret != HCCL_SUCCESS) {
                    return ret;
                }
                ctx.taskJsonTotalTaskCount = CountAivSnapshotTasks(ctx.snapshot);
                ctx.taskIdToNode.reserve(ctx.taskJsonTotalTaskCount);
                ctx.internalNodeIds.reserve(ctx.taskJsonTotalTaskCount + 2U);
                stageTimer.SetExtra(DescribeSnapshotTaskTypeCounts(ctx.snapshot));
            }
            const uint32_t maxTaskId = FindMaxTaskId(ctx.snapshot);
            ctx.nextSyntheticTaskId = maxTaskId == std::numeric_limits<uint32_t>::max() ?
                                          std::numeric_limits<uint32_t>::max() :
                                          maxTaskId + 1U;

            const TaskPosition basePosition = aivGraph->GetPosition();
            std::vector<NodeId> tailNodes;
            {
                AivPreparedCostGuard preparedCostGuard{ctx.stageStats, prepared.pipeTranslationNs};
                StageTimer stageTimer("BuildPipeSkeleton", stageOptions);
                ret = graph->AppendGeneratedNode(
                    std::make_unique<TaskStart>(BoundaryType::AIV_SUB_GRAPH), basePosition, ctx.headNodeId);
                if (ret != HCCL_SUCCESS) {
                    return ret;
                }
                ctx.internalNodeIds.push_back(ctx.headNodeId);
                ret = BuildPipeSkeleton(ctx, prepared.blocks, tailNodes);
                if (ret != HCCL_SUCCESS) {
                    return ret;
                }
                stageTimer.SetExtra(
                    "skeletonNodes=" + std::to_string(ctx.internalNodeIds.size())
                    + ", jsonTasks=" + std::to_string(ctx.taskJsonTotalTaskCount));
            }
            {
                // URMA channel 虚拟流：先建链，再补 commit/drain 边。
                AivPreparedCostGuard preparedCostGuard{ctx.stageStats, prepared.urmaTranslationNs};
                StageTimer stageTimer("BuildUrmaChannel", stageOptions);
                const size_t nodeCountBeforeUrma = ctx.internalNodeIds.size();
                uint64_t urmaOrder = ctx.taskIdToNode.size();
                ret = BuildUrmaChannelSkeleton(ctx, prepared.urmaChannels, urmaOrder);
                if (ret != HCCL_SUCCESS) {
                    return ret;
                }
                ret = LinkUrmaBoundaries(ctx);
                if (ret != HCCL_SUCCESS) {
                    return ret;
                }
                stageTimer.SetExtra(
                    "urmaChannelCount=" + std::to_string(ctx.snapshot.urmaChannels.size())
                    + ", urmaNodes=" + std::to_string(ctx.internalNodeIds.size() - nodeCountBeforeUrma));
            }
            {
                StageTimer stageTimer("AddSetWaitFlagEdges", stageOptions);
                ret = AddSetWaitFlagEdges(ctx);
                if (ret != HCCL_SUCCESS) {
                    return ret;
                }
                stageTimer.SetExtra("setWaitEdgeCount=" + std::to_string(ctx.setWaitEdgeCount));
            }
            {
                StageTimer stageTimer("MergeCpGMLoops", stageOptions);
                ret = MergeCpGM2GMLoops(ctx);
                if (ret != HCCL_SUCCESS) {
                    return ret;
                }
                stageTimer.SetExtra(
                    "loopMergeCount=" + std::to_string(ctx.cpGmLoopMergeCount)
                    + ", mergedIterationCount=" + std::to_string(ctx.cpGmMergedIterationCount)
                    + ", mergedOriginalNodes=" + std::to_string(ctx.cpGmMergedOriginalNodeCount)
                    + ", generatedNodes=" + std::to_string(ctx.cpGmGeneratedNodeCount)
                    + ", inactiveNodes=" + std::to_string(ctx.cpGmInactiveNodeCount)
                    + ", dagNodesBeforeMerge=" + std::to_string(ctx.dagNodeCountBeforeCpGmMerge)
                    + ", dagNodesAfterMerge=" + std::to_string(ctx.dagNodeCountAfterCpGmMerge));
            }
            {
                StageTimer stageTimer("MergePipeBarrierGroups", stageOptions);
                ret = MergePipeBarrierGroups(ctx);
                if (ret != HCCL_SUCCESS) {
                    return ret;
                }
                stageTimer.SetExtra("pipeBarrierMergeCount=" + std::to_string(ctx.pipeBarrierMergeCount));
            }
            {
                StageTimer stageTimer("MergeSyncAllGroups", stageOptions);
                ret = MergeSyncAllGroups(ctx);
                if (ret != HCCL_SUCCESS) {
                    return ret;
                }
                stageTimer.SetExtra("syncAllMergeCount=" + std::to_string(ctx.syncAllMergeCount));
            }

            {
                StageTimer stageTimer("FinalizeSubGraph", stageOptions);
                ret = graph->AppendGeneratedNode(
                    std::make_unique<TaskEnd>(BoundaryType::AIV_SUB_GRAPH), basePosition, ctx.endNodeId);
                if (ret != HCCL_SUCCESS) {
                    return ret;
                }
                ctx.internalNodeIds.push_back(ctx.endNodeId);
                ret = ConnectCurrentTailsToEnd(ctx);
                if (ret != HCCL_SUCCESS) {
                    return ret;
                }
                ret = ReconnectPlaceholder(ctx);
                if (ret != HCCL_SUCCESS) {
                    return ret;
                }
                stageTimer.SetExtra(
                    "internalNodeCount=" + std::to_string(ctx.internalNodeIds.size())
                    + ", inactiveNodeCount=" + std::to_string(ctx.inactiveNodeIds.size()));
            }

            output.internalNodeCount += ctx.internalNodeIds.size();
            output.setWaitEdgeCount += ctx.setWaitEdgeCount;
            output.pipeBarrierMergeCount += ctx.pipeBarrierMergeCount;
            output.syncAllMergeCount += ctx.syncAllMergeCount;
            output.taskJsonTotalTaskCount += ctx.taskJsonTotalTaskCount;
            output.dagNodeCountBeforeCpGmMerge += ctx.dagNodeCountBeforeCpGmMerge;
            output.dagNodeCountAfterCpGmMerge += ctx.dagNodeCountAfterCpGmMerge;
            output.cpGmLoopMergeCount += ctx.cpGmLoopMergeCount;
            output.cpGmMergedIterationCount += ctx.cpGmMergedIterationCount;
            output.cpGmMergedOriginalNodeCount += ctx.cpGmMergedOriginalNodeCount;
            output.cpGmGeneratedNodeCount += ctx.cpGmGeneratedNodeCount;
            output.cpGmInactiveNodeCount += ctx.cpGmInactiveNodeCount;
            // totalNs 保留跨图累计成本；wallNs 只累计当前串行部分，并行 Prepare 按批次区间并集补记。
            for (const StageRecord& record : ctx.stageStats) {
                AivStageSummaryV3& summary = output.stageSummaries[record.stage];
                summary.totalNs += record.costNs;
                summary.peakHwmKb = std::max(summary.peakHwmKb, record.hwmKb);

                uint64_t preparedCostNs = 0;
                if (record.stage == "LoadSnapshot") {
                    preparedCostNs = prepared.loadNs;
                } else if (record.stage == "BuildPipeSkeleton") {
                    preparedCostNs = prepared.pipeTranslationNs;
                } else if (record.stage == "BuildUrmaChannel") {
                    preparedCostNs = prepared.urmaTranslationNs;
                }
                const uint64_t serialCostNs = record.costNs >= preparedCostNs ? record.costNs - preparedCostNs : 0U;
                summary.wallNs += serialCostNs;
                if (record.stage == "LoadSnapshot") {
                    output.loadSnapshotWallNs += serialCostNs;
                }
            }
            return HCCL_SUCCESS;
        }

        bool
        IsExecutableForFlagMatch(const TaskGraphGeneratorV3* graph, NodeId nodeId, const std::set<NodeId>& executed)
        {
            if (graph == nullptr) {
                return false;
            }
            const TaskNode* node = graph->GetNode(nodeId);
            if (node == nullptr) {
                return false;
            }
            for (const TaskNode* parent : node->GetParents()) {
                if (parent == nullptr) {
                    return false;
                }
                const NodeId parentId = parent->GetNodeId();
                if (parentId == MAIN_START_NODE_ID) {
                    continue;
                }
                if (executed.count(parentId) == 0) {
                    return false;
                }
            }
            return true;
        }

        HcclResult EnqueueChildrenForFlagMatch(
            const TaskGraphGeneratorV3* graph, NodeId nodeId, std::deque<NodeId>& readyQueue, std::set<NodeId>& queued)
        {
            const TaskNode* node = graph->GetNode(nodeId);
            if (node == nullptr) {
                return HCCL_E_PTR;
            }
            for (const TaskNode* child : node->GetChildren()) {
                if (child == nullptr) {
                    return HCCL_E_PTR;
                }
                const NodeId childId = child->GetNodeId();
                if (queued.insert(childId).second) {
                    readyQueue.push_back(childId);
                }
            }
            return HCCL_SUCCESS;
        }

        HcclResult
        MatchSendRecvFlagEdges(TaskGraphGeneratorV3* graph, const std::string& snapshotFile, size_t& matchedEdgeCount)
        {
            matchedEdgeCount = 0;
            if (graph == nullptr || graph->GetMainStartNode() == nullptr) {
                return HCCL_E_PTR;
            }

            std::map<AivFlagCellKey, FlagCellState> flagStates;
            std::deque<NodeId> readyQueue;
            std::set<NodeId> queued;
            std::set<NodeId> executed;

            for (const TaskNode* child : graph->GetMainStartNode()->GetChildren()) {
                if (child == nullptr) {
                    return HCCL_E_PTR;
                }
                const NodeId childId = child->GetNodeId();
                queued.insert(childId);
                readyQueue.push_back(childId);
            }

            size_t unmatchedCnt = 0;
            while (!readyQueue.empty()) {
                if (unmatchedCnt >= readyQueue.size()) {
                    const TaskNode* node = graph->GetNode(readyQueue.front());
                    std::string flagCellStateText = "{}";
                    if (node != nullptr && node->GetType() == TaskType::AIV_RECV_FLAG) {
                        const auto* recvFlag = dynamic_cast<const TaskAivRecvFlag*>(node);
                        if (recvFlag != nullptr) {
                            const auto stateIter = flagStates.find(MakeFlagCellKey(*node, recvFlag->GetFlag()));
                            if (stateIter != flagStates.end()) {
                                std::ostringstream os;
                                os << "{currentValue=" << stateIter->second.currentValue
                                   << ", producerCount=" << stateIter->second.producerNodes.size()
                                   << ", producerNodeIds=[";
                                for (size_t i = 0; i < stateIter->second.producerNodes.size(); ++i) {
                                    if (i != 0) {
                                        os << ",";
                                    }
                                    os << stateIter->second.producerNodes[i];
                                }
                                os << "]}";
                                flagCellStateText = os.str();
                            }
                        }
                    }
                    HCCL_VM_ERROR(
                        "{} AIV SendFlag/RecvFlag matching is stuck. Some RecvFlag tasks are still "
                        "blocked, but no matching SendFlag value has become available, firstBlockedRecvFlagNode={}, "
                        "blockedRecvFlagNodeCount={}, currentFlagCellState={}, snapshotFile={}",
                        MakeErrorCodeText(ErrorCode::GRAPH_DEADLOCK), node == nullptr ? "node=null" : node->Describe(),
                        readyQueue.size(), flagCellStateText, snapshotFile);
                    return HCCL_E_INTERNAL;
                }

                const NodeId nodeId = readyQueue.front();
                readyQueue.pop_front();
                queued.erase(nodeId);
                if (executed.count(nodeId) != 0) {
                    unmatchedCnt = 0;
                    continue;
                }
                if (!IsExecutableForFlagMatch(graph, nodeId, executed)) {
                    readyQueue.push_back(nodeId);
                    queued.insert(nodeId);
                    ++unmatchedCnt;
                    continue;
                }

                TaskNode* node = graph->GetNode(nodeId);
                if (node == nullptr) {
                    return HCCL_E_PTR;
                }
                if (node->GetType() == TaskType::AIV_SEND_FLAG) {
                    const auto* sendFlag = dynamic_cast<const TaskAivSendFlag*>(node);
                    if (sendFlag == nullptr) {
                        return HCCL_E_PTR;
                    }
                    FlagCellState& state = flagStates[MakeFlagCellKey(*node, sendFlag->GetFlag())];
                    if (state.currentValue == sendFlag->GetFlag().value && !state.producerNodes.empty()) {
                        HCCL_VM_WARN(
                            "The same flag cell received the same SendFlag value again before any "
                            "new RecvFlag consumed it, node={}",
                            node == nullptr ? "node=null" : node->Describe());
                    }
                    state.currentValue = sendFlag->GetFlag().value;
                    state.producerNodes.clear();
                    state.producerNodes.push_back(nodeId);
                } else if (node->GetType() == TaskType::AIV_URMA_TRANS_VALUE) {
                    // WriteValueNbi 写 notify 槽（地址就绪 1 / 数据完成 2）在语义上等同一次通知，
                    // 必须参与 RecvFlag 配对，否则对端的等待节点永远匹配不到生产者。
                    const auto* transValue = dynamic_cast<const TaskAivUrmaTransValue*>(node);
                    if (transValue == nullptr) {
                        return HCCL_E_PTR;
                    }
                    const MemSlice& dst = transValue->GetDst();
                    // 判据与内存冲突分析同源（task_def_v3.h::IsUrmaNotifySyncSlice），
                    // 避免两处各写一份 flag 区间导致“一边当同步、一边当数据写”的口径漂移。
                    const bool isNotifySlot = IsUrmaNotifySyncSlice(dst);
                    if (isNotifySlot) {
                        AivFlagSync flag;
                        flag.flagOwnerDevice = dst.deviceId;
                        flag.commInfoOffset = dst.offset;
                        flag.value = static_cast<int32_t>(transValue->GetValue());
                        flag.width = static_cast<uint32_t>(AIV_URMA_NOTIFY_BYTES);
                        FlagCellState& state = flagStates[MakeFlagCellKey(*node, flag)];
                        if (state.currentValue == flag.value && !state.producerNodes.empty()) {
                            HCCL_VM_WARN(
                                "The same URMA notify cell received the same inline value again before any "
                                "new RecvFlag consumed it, node={}",
                                node->Describe());
                        }
                        state.currentValue = flag.value;
                        state.producerNodes.clear();
                        state.producerNodes.push_back(nodeId);
                    }
                } else if (node->GetType() == TaskType::AIV_RECV_FLAG) {
                    const auto* recvFlag = dynamic_cast<const TaskAivRecvFlag*>(node);
                    if (recvFlag == nullptr) {
                        return HCCL_E_PTR;
                    }
                    FlagCellState& state = flagStates[MakeFlagCellKey(*node, recvFlag->GetFlag())];
                    if (state.currentValue != recvFlag->GetFlag().value) {
                        readyQueue.push_back(nodeId);
                        queued.insert(nodeId);
                        ++unmatchedCnt;
                        continue;
                    }
                    for (NodeId producerNodeId : state.producerNodes) {
                        HcclResult ret = AddEdge(graph, producerNodeId, nodeId);
                        if (ret != HCCL_SUCCESS) {
                            return ret;
                        }
                        ++matchedEdgeCount;
                    }
                    if (recvFlag->GetFlag().clearAfter) {
                        // 等待并消费是一个同步动作：清零由该 RecvFlag 自身表达，不再拆出写任务。
                        state.currentValue = 0;
                        state.producerNodes.clear();
                    }
                }

                executed.insert(nodeId);
                HcclResult ret = EnqueueChildrenForFlagMatch(graph, nodeId, readyQueue, queued);
                if (ret != HCCL_SUCCESS) {
                    return ret;
                }
                unmatchedCnt = 0;
            }
            return HCCL_SUCCESS;
        }
    } // namespace

    HcclResult ExpandAivGraphsV3(const AivGraphsGenerateInputV3& input, AivGraphGenerateOutputV3& output)
    {
        const auto start = AivExpandClock::now();
        output = AivGraphGenerateOutputV3{};
        if (input.graph == nullptr || input.storage == nullptr) {
            return HCCL_E_PTR;
        }

        const unsigned int hardwareConcurrency = std::thread::hardware_concurrency();
        const size_t maxWorkers = hardwareConcurrency == 0U ? 1U : static_cast<size_t>(hardwareConcurrency);
        for (size_t batchBegin = 0; batchBegin < input.aivGraphs.size(); batchBegin += AIV_PREPARE_BATCH_SIZE) {
            const size_t batchSize = std::min(AIV_PREPARE_BATCH_SIZE, input.aivGraphs.size() - batchBegin);
            std::vector<AivPreparedGraph> preparedBatch(batchSize);
            const size_t workerCount = std::min(batchSize, maxWorkers);
            auto prepareWorker = [&](size_t workerIndex) {
                for (size_t slotIndex = workerIndex; slotIndex < batchSize; slotIndex += workerCount) {
                    PrepareOneAivGraph(input.aivGraphs[batchBegin + slotIndex], preparedBatch[slotIndex]);
                }
            };

            std::vector<std::thread> workers;
            workers.reserve(workerCount - 1U);
            for (size_t workerIndex = 1U; workerIndex < workerCount; ++workerIndex) {
                workers.emplace_back(prepareWorker, workerIndex);
            }
            prepareWorker(0U);
            for (std::thread& worker : workers) {
                worker.join();
            }
            const uint64_t loadIntervalNs
                = CalculatePrepareIntervalUnionNs(preparedBatch, AivPrepareStage::LOAD_SNAPSHOT);
            output.stageSummaries["LoadSnapshot"].wallNs += loadIntervalNs;
            output.loadSnapshotWallNs += loadIntervalNs;
            output.stageSummaries["BuildPipeSkeleton"].wallNs
                += CalculatePrepareIntervalUnionNs(preparedBatch, AivPrepareStage::PIPE_TRANSLATION);
            output.stageSummaries["BuildUrmaChannel"].wallNs
                += CalculatePrepareIntervalUnionNs(preparedBatch, AivPrepareStage::URMA_TRANSLATION);

            for (size_t slotIndex = 0; slotIndex < batchSize; ++slotIndex) {
                TaskAivGraph* aivGraph = input.aivGraphs[batchBegin + slotIndex];
                HcclResult ret
                    = ExpandOneAivGraph(input.graph, input.storage, aivGraph, preparedBatch[slotIndex], output);
                if (ret != HCCL_SUCCESS) {
                    output.expandNs = ElapsedNs(start, AivExpandClock::now());
                    return ret;
                }
            }
        }

        const std::string snapshotFileHint
            = input.aivGraphs.empty() ? "aiv_snapshot_unavailable" : "multiple_aiv_snapshots";
        const auto flagMatchStart = AivExpandClock::now();
        HcclResult ret = MatchSendRecvFlagEdges(input.graph, snapshotFileHint, output.sendRecvEdgeCount);
        output.flagMatchNs = ElapsedNs(flagMatchStart, AivExpandClock::now());
        output.expandNs = ElapsedNs(start, AivExpandClock::now());
        return ret;
    }

} // namespace TaskGraphGeneratorV3
} // namespace HcclSim
