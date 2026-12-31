/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "task_graph_mem_conflict_v3.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <queue>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#include "sim_log.h"
#include "stage_timer.h"
#include "task_graph_reachability_v3.h"
#include "task_graph_reachability_shard_v3.h"
#include "thread_affinity.h"
#include "utils/error_codes.h"

namespace HcclSim {
namespace TaskGraphGeneratorV3 {
    namespace {
        enum class MemoryAccessKind : uint8_t {
            READ = 0,
            WRITE,
        };

        struct MemoryKey {
            DeviceId deviceId{INVALID_DEVICE_ID};
            MemType memType{MemType::INVALID};
            uint64_t aivUbIdx{0};

            bool operator<(const MemoryKey& rhs) const
            {
                if (deviceId != rhs.deviceId) {
                    return deviceId < rhs.deviceId;
                }
                if (memType != rhs.memType) {
                    return static_cast<uint32_t>(memType) < static_cast<uint32_t>(rhs.memType);
                }
                return aivUbIdx < rhs.aivUbIdx;
            }
        };

        // 建桶前的单 task 临时记录：需要完整 key 做精确去重，生命周期仅限当前 task。
        struct PendingMemoryAccess {
            MemoryKey key;
            uint64_t start{0};
            uint64_t end{0};
            MemoryAccessKind kind{MemoryAccessKind::READ};
            NodeId nodeId{INVALID_NODE_ID};
            const TaskNode* node{nullptr};
        };

        // 长期驻留的桶内记录：key 指向 std::map 稳定键，避免重复保存 16B 的键。
        // map 后续插入不会使既有 key 失效，桶内 vector 排序/扩容只移动指针值。
        // NodeId 填充自然对齐空隙，保留后记录仍为 40B，且避免排序热路径反复解引用 node。
        struct MemoryAccess {
            const MemoryKey* key{nullptr};
            uint64_t start{0};
            uint64_t end{0};
            MemoryAccessKind kind{MemoryAccessKind::READ};
            NodeId nodeId{INVALID_NODE_ID};
            const TaskNode* node{nullptr};
        };

        using PendingMemoryAccesses = std::vector<PendingMemoryAccess>;
        using TaskMemoryAccesses = std::vector<MemoryAccess>;
        using MemoryAccessBuckets = std::map<MemoryKey, TaskMemoryAccesses>;
        using MemConflictClock = std::chrono::steady_clock;

        struct AccessStartLess {
            bool operator()(const MemoryAccess& lhs, const MemoryAccess& rhs) const
            {
                if (lhs.start != rhs.start) {
                    return lhs.start < rhs.start;
                }
                if (lhs.end != rhs.end) {
                    return lhs.end < rhs.end;
                }
                if (lhs.nodeId != rhs.nodeId) {
                    return lhs.nodeId < rhs.nodeId;
                }
                return static_cast<uint32_t>(lhs.kind) < static_cast<uint32_t>(rhs.kind);
            }
        };

        struct AccessExactLess {
            bool operator()(const PendingMemoryAccess& lhs, const PendingMemoryAccess& rhs) const
            {
                if (lhs.key.deviceId != rhs.key.deviceId) {
                    return lhs.key.deviceId < rhs.key.deviceId;
                }
                if (lhs.key.memType != rhs.key.memType) {
                    return static_cast<uint32_t>(lhs.key.memType) < static_cast<uint32_t>(rhs.key.memType);
                }
                if (lhs.key.aivUbIdx != rhs.key.aivUbIdx) {
                    return lhs.key.aivUbIdx < rhs.key.aivUbIdx;
                }
                if (lhs.start != rhs.start) {
                    return lhs.start < rhs.start;
                }
                if (lhs.end != rhs.end) {
                    return lhs.end < rhs.end;
                }
                if (lhs.kind != rhs.kind) {
                    return static_cast<uint32_t>(lhs.kind) < static_cast<uint32_t>(rhs.kind);
                }
                return lhs.nodeId < rhs.nodeId;
            }
        };

        struct AccessEndLess {
            bool operator()(const MemoryAccess* lhs, const MemoryAccess* rhs) const
            {
                if (lhs == rhs) {
                    return false;
                }
                if (lhs->end != rhs->end) {
                    return lhs->end < rhs->end;
                }
                if (lhs->start != rhs->start) {
                    return lhs->start < rhs->start;
                }
                if (lhs->nodeId != rhs->nodeId) {
                    return lhs->nodeId < rhs->nodeId;
                }
                if (lhs->kind != rhs->kind) {
                    return static_cast<uint32_t>(lhs->kind) < static_cast<uint32_t>(rhs->kind);
                }
                return std::less<const MemoryAccess*>()(lhs, rhs);
            }
        };

        using ActiveAccesses = std::multiset<const MemoryAccess*, AccessEndLess>;

        struct OverlapCandidateStatsCollector {
            std::unordered_set<NodeId> nodeIds;
            std::map<std::string, size_t> pairCountByBucket;
            std::map<std::string, size_t> pairCountByTaskTypePair;
        };

        struct ConflictCandidate {
            const MemoryAccess* current{nullptr};
            const MemoryAccess* history{nullptr};
        };

        using ConflictCandidates = std::vector<ConflictCandidate>;

        const char* AccessKindName(MemoryAccessKind kind) { return kind == MemoryAccessKind::WRITE ? "WRITE" : "READ"; }

        struct TaskTypeNameEntry {
            TaskType type;
            const char* name;
        };

        const char* TaskTypeName(TaskType taskType)
        {
            static constexpr TaskTypeNameEntry kTaskTypeNames[] = {
                {TaskType::TRANS_MEM, "TRANS_MEM"},
                {TaskType::BATCH_TRANS_MEM, "BATCH_TRANS_MEM"},
                {TaskType::REDUCE, "REDUCE"},
                {TaskType::BATCH_REDUCE, "BATCH_REDUCE"},
                {TaskType::RECORD, "RECORD"},
                {TaskType::WAIT, "WAIT"},
                {TaskType::CCU_GRAPH, "CCU_GRAPH"},
                {TaskType::AIV_GRAPH, "AIV_GRAPH"},
                {TaskType::AIV_SET_FLAG, "AIV_SET_FLAG"},
                {TaskType::AIV_WAIT_FLAG, "AIV_WAIT_FLAG"},
                {TaskType::AIV_PIPE_BARRIER, "AIV_PIPE_BARRIER"},
                {TaskType::AIV_SYNC_ALL, "AIV_SYNC_ALL"},
                {TaskType::AIV_SEND_FLAG, "AIV_SEND_FLAG"},
                {TaskType::AIV_RECV_FLAG, "AIV_RECV_FLAG"},
                {TaskType::AIV_URMA_TRANS_VALUE, "AIV_URMA_TRANS_VALUE"},
                {TaskType::AIV_URMA_COMMIT_START, "AIV_URMA_COMMIT_START"},
                {TaskType::AIV_URMA_COMMIT_END, "AIV_URMA_COMMIT_END"},
                {TaskType::AIV_URMA_DRAIN_START, "AIV_URMA_DRAIN_START"},
                {TaskType::AIV_URMA_DRAIN_END, "AIV_URMA_DRAIN_END"},
                {TaskType::START, "START"},
                {TaskType::END, "END"},
                {TaskType::SYNC_STREAM, "SYNC_STREAM"},
            };
            for (const auto& entry : kTaskTypeNames) {
                if (entry.type == taskType) {
                    return entry.name;
                }
            }
            return "INVALID";
        }

        // 阶段耗时/内存统一走 checker 共享计时器（手动起点变体）；
        // 相邻阶段 hwmKb 的差值即该阶段新推高的峰值内存。
        void LogMemConflictStageTime(const char* stage, const char* status, MemConflictClock::time_point start)
        {
            HcclSim::StageTimerOptions options;
            options.logPrefix = "CheckerV3 stage finished";
            options.parent = "MemConflict";
            HcclSim::StageTimer::Log(stage, status, start, "", options);
        }

        std::string DescribeCpuList(const std::vector<int>& cpuList)
        {
            std::ostringstream cpuText;
            for (size_t index = 0; index < cpuList.size(); ++index) {
                if (index != 0) {
                    cpuText << ",";
                }
                cpuText << cpuList[index];
            }
            return cpuText.str();
        }

        std::string DescribeKey(const MemoryKey& key)
        {
            std::ostringstream os;
            os << "rank ";
            if (key.deviceId == INVALID_DEVICE_ID) {
                os << "invalid";
            } else {
                os << key.deviceId;
            }
            os << ", " << DescribeMemType(key.memType);
            if (key.memType == MemType::AIV_UB) {
                os << ",(aivBlockIndex=" << key.aivUbIdx << ")";
            }
            return os.str();
        }

        std::string DescribeAccess(const MemoryAccess& access)
        {
            std::ostringstream os;
            os << "    node " << access.nodeId
               << ", action=" << (access.kind == MemoryAccessKind::WRITE ? "write" : "read")
               << "\n    access range : [0x" << std::hex << access.start << ",0x" << access.end << ")" << std::dec;
            if (access.node != nullptr) {
                os << "\n    task         : " << access.node->Describe();
            }
            return os.str();
        }

        std::string MakeTaskTypePairKey(TaskType lhs, TaskType rhs)
        {
            std::string lhsName = TaskTypeName(lhs);
            std::string rhsName = TaskTypeName(rhs);
            if (lhsName > rhsName) {
                std::swap(lhsName, rhsName);
            }
            return lhsName + "<->" + rhsName;
        }

        void LogCountBreakdown(const char* prefix, const std::map<std::string, size_t>& counts)
        {
            (void)prefix;
            (void)counts;
        }

        HcclResult CollectReachableTaskNodes(const TaskNode* start, std::vector<const TaskNode*>& nodes)
        {
            nodes.clear();
            if (start == nullptr) {
                return HCCL_E_PTR;
            }

            // 先用 BFS 收集 start 可达的全部节点，后续所有统计/冲突分析都只在这个闭包里进行。
            std::queue<const TaskNode*> nodeQue;
            std::set<const TaskNode*> visited;
            nodeQue.push(start);
            visited.insert(start);
            while (!nodeQue.empty()) {
                const TaskNode* node = nodeQue.front();
                nodeQue.pop();
                if (node != start) {
                    nodes.push_back(node);
                }

                for (const TaskNode* childNode : node->GetChildren()) {
                    if (childNode == nullptr) {
                        HCCL_VM_ERROR(
                            "{} Graph structure is broken because one child node is null, "
                            "parent={}",
                            MakeErrorCodeText(ErrorCode::MEMCONFLICT_DAG_INVALID), node->Describe());
                        return HCCL_E_PTR;
                    }
                    if (visited.count(childNode) != 0) {
                        continue;
                    }
                    visited.insert(childNode);
                    nodeQue.push(childNode);
                }
            }
            return HCCL_SUCCESS;
        }

        size_t CountDataMoveTaskNodes(const std::vector<const TaskNode*>& nodes)
        {
            size_t count = 0;
            for (const TaskNode* node : nodes) {
                if (IsDataMoveTaskNode(node)) {
                    ++count;
                }
            }
            return count;
        }

        uint64_t MakeAivUbIdx(const TaskPosition& position)
        {
            if (position.launchIdx == std::numeric_limits<uint64_t>::max()
                || position.blockId == std::numeric_limits<uint32_t>::max()) {
                return 0;
            }
            return (position.launchIdx << 32U) | static_cast<uint64_t>(position.blockId);
        }

        uint64_t GetAivUbIdx(const MemSlice& slice, const TaskNode* node)
        {
            if (slice.memType != MemType::AIV_UB || node == nullptr) {
                return 0;
            }
            return MakeAivUbIdx(node->GetPosition());
        }

        HcclResult
        AddAccess(const MemSlice& slice, MemoryAccessKind kind, const TaskNode* node, PendingMemoryAccesses& accesses)
        {
            if (node == nullptr) {
                return HCCL_E_PTR;
            }
            if (node->GetNodeId() < 0) {
                HCCL_VM_ERROR(
                    "{} Data task node id is invalid, nodeId={}, task={}",
                    MakeErrorCodeText(ErrorCode::CHECKER_RUNTIME_ERROR), node->GetNodeId(), node->Describe());
                return HCCL_E_PARA;
            }
            if (slice.len == 0) {
                return HCCL_SUCCESS;
            }
            if (slice.deviceId == INVALID_DEVICE_ID || slice.memType == MemType::INVALID) {
                HCCL_VM_ERROR(
                    "{} One memory slice is missing a valid rank or memory type, "
                    "task={}, deviceId={}, memType={}, offset=0x{:x}, length=0x{:x}",
                    MakeErrorCodeText(ErrorCode::SINGLETASK_SLICE_INVALID), node->Describe(),
                    slice.deviceId == INVALID_DEVICE_ID ? "invalid" : std::to_string(slice.deviceId),
                    DescribeMemType(slice.memType), slice.offset, slice.len);
                return HCCL_E_PARA;
            }
            PendingMemoryAccess access;
            access.key.deviceId = slice.deviceId;
            if (!slice.HasMemoryAddress() || slice.len > std::numeric_limits<uint64_t>::max() - slice.MemoryBegin()) {
                HCCL_VM_ERROR(
                    "{} Memory slice address is missing or its end overflows, task={}, memType={}, "
                    "rawAddr=0x{:x}, offset=0x{:x}, length=0x{:x}",
                    MakeErrorCodeText(ErrorCode::SINGLETASK_SLICE_INVALID), node->Describe(),
                    DescribeMemType(slice.memType), slice.rawAddr, slice.offset, slice.len);
                return HCCL_E_PARA;
            }
            // 全局逻辑视图按物理地址合桶；MS 和 AIV 保持各自独立的地址空间。
            const bool isGlobal = IsGlobalPhysicalMemoryType(slice.memType);
            access.key.memType = isGlobal ? MemType::PHYSICAL_GLOBAL : slice.memType;
            access.key.aivUbIdx = isGlobal ? 0 : GetAivUbIdx(slice, node);
            access.start = slice.MemoryBegin();
            access.end = slice.MemoryEnd();
            access.kind = kind;
            access.nodeId = node->GetNodeId();
            access.node = node;
            accesses.push_back(access);
            return HCCL_SUCCESS;
        }

        bool IsUrmaNotifySyncNode(const TaskAivUrmaTransValue& node)
        {
            // 判据与同步冲突分析共用，定义在 task_def_v3.h。
            return IsUrmaNotifySyncSlice(node.GetDst());
        }

        HcclResult BuildTaskMemoryAccesses(const TaskNode* node, PendingMemoryAccesses& accesses)
        {
            accesses.clear();
            if (!IsDataMoveTaskNode(node)) {
                return HCCL_SUCCESS;
            }

            if (node->GetType() == TaskType::TRANS_MEM) {
                const auto* transMem = dynamic_cast<const TaskTransMem*>(node);
                if (transMem == nullptr) {
                    return HCCL_E_PTR;
                }
                HcclResult ret = AddAccess(transMem->GetSrc(), MemoryAccessKind::READ, node, accesses);
                if (ret != HCCL_SUCCESS) {
                    return ret;
                }
                return AddAccess(transMem->GetDst(), MemoryAccessKind::WRITE, node, accesses);
            }

            // WriteValueNbi 写 notify 槽时只表达同步，不再把它当普通数据写；
            // 写 output 地址槽等非同步地址时才登记目的端写区间。
            if (node->GetType() == TaskType::AIV_URMA_TRANS_VALUE) {
                const auto* transValue = dynamic_cast<const TaskAivUrmaTransValue*>(node);
                if (transValue == nullptr) {
                    return HCCL_E_PTR;
                }
                if (IsUrmaNotifySyncNode(*transValue)) {
                    return HCCL_SUCCESS;
                }
                return AddAccess(transValue->GetDst(), MemoryAccessKind::WRITE, node, accesses);
            }

            if (node->GetType() == TaskType::REDUCE) {
                const auto* reduce = dynamic_cast<const TaskReduce*>(node);
                if (reduce == nullptr) {
                    return HCCL_E_PTR;
                }
                const std::vector<MemSlice>& srcs = reduce->GetSrcs();
                if (srcs.empty()) {
                    HCCL_VM_ERROR(
                        "{} This reduce task has no source data, task={}",
                        MakeErrorCodeText(ErrorCode::SINGLETASK_SLICE_INVALID), node->Describe());
                    return HCCL_E_PARA;
                }
                for (size_t index = 0; index < srcs.size(); ++index) {
                    HcclResult ret = AddAccess(srcs[index], MemoryAccessKind::READ, node, accesses);
                    if (ret != HCCL_SUCCESS) {
                        return ret;
                    }
                }
                return AddAccess(reduce->GetDst(), MemoryAccessKind::WRITE, node, accesses);
            }

            if (node->GetType() == TaskType::BATCH_TRANS_MEM) {
                const auto* transMem = dynamic_cast<const TaskBatchTransMem*>(node);
                if (transMem == nullptr) {
                    return HCCL_E_PTR;
                }
                const auto& srcs = transMem->GetMergedSrcs();
                const auto& dsts = transMem->GetMergedDsts();
                for (const auto& src : srcs) {
                    HcclResult ret = AddAccess(src, MemoryAccessKind::READ, node, accesses);
                    if (ret != HCCL_SUCCESS) {
                        return ret;
                    }
                }
                for (const auto& dst : dsts) {
                    HcclResult ret = AddAccess(dst, MemoryAccessKind::WRITE, node, accesses);
                    if (ret != HCCL_SUCCESS) {
                        return ret;
                    }
                }
                return HCCL_SUCCESS;
            }

            if (node->GetType() == TaskType::BATCH_REDUCE) {
                const auto* reduce = dynamic_cast<const TaskBatchReduce*>(node);
                if (reduce == nullptr) {
                    return HCCL_E_PTR;
                }
                const auto& srcGroups = reduce->GetMergedSrcs();
                const auto& dsts = reduce->GetMergedDsts();
                if (srcGroups.empty() || srcGroups.size() != dsts.size()) {
                    HCCL_VM_ERROR(
                        "{} Batch reduce has different counts of source groups and target "
                        "memory slices, task={}, srcGroupCount={}, dstCount={}",
                        MakeErrorCodeText(ErrorCode::SINGLETASK_SLICE_INVALID), node->Describe(), srcGroups.size(),
                        dsts.size());
                    return HCCL_E_PARA;
                }
                for (size_t groupIndex = 0; groupIndex < srcGroups.size(); ++groupIndex) {
                    if (srcGroups[groupIndex].empty()) {
                        HCCL_VM_ERROR(
                            "{} One reduce group has no source data at all, task={}, "
                            "groupIndex={}",
                            MakeErrorCodeText(ErrorCode::SINGLETASK_SLICE_INVALID), node->Describe(), groupIndex);
                        return HCCL_E_PARA;
                    }
                    for (const auto& src : srcGroups[groupIndex]) {
                        HcclResult ret = AddAccess(src, MemoryAccessKind::READ, node, accesses);
                        if (ret != HCCL_SUCCESS) {
                            return ret;
                        }
                    }
                    HcclResult ret = AddAccess(dsts[groupIndex], MemoryAccessKind::WRITE, node, accesses);
                    if (ret != HCCL_SUCCESS) {
                        return ret;
                    }
                }
                return HCCL_SUCCESS;
            }

            return HCCL_SUCCESS;
        }

        void DedupTaskMemoryAccesses(PendingMemoryAccesses& accesses)
        {
            if (accesses.size() <= 1) {
                return;
            }

            // 同一task可能抽取出重复区间，先做去重，减少后续扫描线候选数量。
            std::sort(accesses.begin(), accesses.end(), AccessExactLess());
            accesses.erase(
                std::unique(
                    accesses.begin(), accesses.end(),
                    [](const PendingMemoryAccess& lhs, const PendingMemoryAccess& rhs) {
                        return lhs.key.deviceId == rhs.key.deviceId && lhs.key.memType == rhs.key.memType
                               && lhs.key.aivUbIdx == rhs.key.aivUbIdx && lhs.start == rhs.start && lhs.end == rhs.end
                               && lhs.kind == rhs.kind && lhs.nodeId == rhs.nodeId;
                    }),
                accesses.end());
        }

        bool HasWriteAccess(const MemoryAccess& lhs, const MemoryAccess& rhs)
        {
            return lhs.kind == MemoryAccessKind::WRITE || rhs.kind == MemoryAccessKind::WRITE;
        }

        /**
         * @brief 判断节点是否是原始任务队列中的任务(而非 CCU/AIV 展开产生的内部节点)。
         * @param queueEntryFlags 输入：队列任务身份表(可为 nullptr,表示不可用)。
         * @param nodeId          输入：待判定的任务节点 ID。
         * @return nodeId 在表范围内且标记非 0 返回 true;表不可用或越界返回 false。
         */
        bool IsQueueEntryTask(const std::vector<uint8_t>* queueEntryFlags, NodeId nodeId)
        {
            if (queueEntryFlags == nullptr || nodeId < 0) {
                return false;
            }
            const size_t index = static_cast<size_t>(nodeId);
            return index < queueEntryFlags->size() && (*queueEntryFlags)[index] != 0U;
        }

        /**
         * @brief 判断节点是否是 AIV 子图展开产生、且落在 FIFO 执行链上的内部节点。
         *
         * AIV 展开节点的 position 由 MakeAivPosition/MakeUrmaPosition 构造：streamId 恒为
         * INVALID_STREAM_ID，launchIdx/queueId 恒有效(queueId=blockId*AIV_PIPE_NUM+pipe,
         * 或 URMA_QUEUE_ID_FLAG|channelId)。同一 (deviceId, launchIdx, queueId) 的节点由
         * AppendPipeTasks 的 pipe FIFO 链 / URMA channel FIFO 链顺序连边(cpGm loop merge
         * 原位重接不改变链内次序),程序序已保证不会并发,可与原始队列任务同样剪枝。
         *
         * 自洽校验（兜底映射破口防护）：MakeAivPosition 对非法 blockId/pipe 有兜底映射
         * （blockId=max→0、pipe 非法→0），会把合成节点（barrier/syncAll 合并节点等）的
         * queueId 映射到 block0-scalar 队列，与真实链节点撞号。这类节点不在任何 FIFO 链上，
         * 必须排除在剪枝之外（宁可走闭包，也不能误判"同链有序"漏掉真冲突）。URMA channel
         * 队列由 flag 位标识、channel FIFO 链由 BuildUrmaChannelSkeleton 保证，直接合法。
         *
         * 原始队列任务不满足该判定(streamId 有效或 launchIdx 无效),CCU 展开节点
         * launchIdx 恒为无效值,两类节点均不会误命中。
         *
         * @param node 输入：待判定的任务节点。
         * @return 是 AIV 展开 FIFO 链节点返回 true。
         */
        bool IsAivExpandedFifoNode(const TaskNode* node)
        {
            if (node == nullptr) {
                return false;
            }
            const TaskPosition& position = node->GetPosition();
            if (position.streamId != INVALID_STREAM_ID || position.launchIdx == std::numeric_limits<uint64_t>::max()
                || position.queueId == INVALID_QUEUE_ID) {
                return false;
            }
            // URMA channel 队列：flag 位即身份，链完整性由构图侧保证。
            if ((position.queueId & URMA_QUEUE_ID_FLAG) != 0U) {
                return true;
            }
            // 普通 AIV queue：要求 blockId/pipe 合法且与 queueId 严格自洽，
            // 把经兜底映射撞号的合成节点排除在 FIFO 剪枝之外。
            if (position.pipe >= AIV_PIPE_NUM || position.blockId == std::numeric_limits<uint32_t>::max()) {
                return false;
            }
            const uint64_t derivedQueueId = static_cast<uint64_t>(position.blockId) * AIV_PIPE_NUM + position.pipe;
            return position.queueId == static_cast<QueueId>(derivedQueueId);
        }

        void RefreshOverlapCandidateStats(const OverlapCandidateStatsCollector& collector, MemConflictCheckStats& stats)
        {
            stats.overlapCandidateTaskNodeCount = collector.nodeIds.size();
        }

        void RecordOverlapCandidateTaskNodes(NodeId lhs, NodeId rhs, OverlapCandidateStatsCollector& collector)
        {
            collector.nodeIds.insert(lhs);
            collector.nodeIds.insert(rhs);
        }

        HcclResult CanRunInParallel(const ReachabilityClosure& closure, NodeId lhs, NodeId rhs, bool& canRunInParallel)
        {
            canRunInParallel = false;
            if (lhs == rhs) {
                return HCCL_SUCCESS;
            }

            bool lhsReachRhs = false;
            HcclResult ret = IsReachable(closure, lhs, rhs, lhsReachRhs);
            if (ret != HCCL_SUCCESS) {
                return ret;
            }

            bool rhsReachLhs = false;
            ret = IsReachable(closure, rhs, lhs, rhsReachLhs);
            if (ret != HCCL_SUCCESS) {
                return ret;
            }

            canRunInParallel = !lhsReachRhs && !rhsReachLhs;
            return HCCL_SUCCESS;
        }

        HcclResult CollectConflictCandidate(
            const MemoryAccess& current, const MemoryAccess& history, const std::vector<uint8_t>* queueEntryFlags,
            bool& needReachabilityClosure, ConflictCandidates& candidates, MemConflictCheckStats& stats,
            OverlapCandidateStatsCollector& collector)
        {
            const NodeId currentNodeId = current.nodeId;
            const NodeId historyNodeId = history.nodeId;
            // 同一节点内部重叠不在这里判冲突；纯读读重叠也不会形成冲突。
            if (currentNodeId == historyNodeId || !HasWriteAccess(current, history)) {
                return HCCL_SUCCESS;
            }

            ++stats.overlapCandidatePairCount;
            RecordOverlapCandidateTaskNodes(currentNodeId, historyNodeId, collector);
            collector.pairCountByBucket[DescribeKey(*current.key)]++;
            if (current.node != nullptr && history.node != nullptr) {
                collector
                    .pairCountByTaskTypePair[MakeTaskTypePairKey(current.node->GetType(), history.node->GetType())]++;
            }

            // 同队列剪枝:两个任务同 (deviceId, streamId, launchIdx, queueId) 且各自属于
            // “构图时顺序边已保证链内有序”的执行链时,不可能并发冲突,直接丢弃,不产生候选
            // 也不建可达闭包。两类互斥身份分别对应各自的顺序边保证:
            //   1. 原始队列任务(在 queueEntryFlags 表中):相邻队列任务构图时连了顺序边;
            //   2. AIV 展开 FIFO 链节点(不在表中,历史上漏剪):pipe/channel FIFO 链顺序边定序。
            // 剪枝结论与可达闭包判定一致(闭包只会再判一次“有序”),只是免去建闭包的开销。
            if (IsSameTaskQueue(current.node, history.node)) {
                if (IsQueueEntryTask(queueEntryFlags, currentNodeId)
                    && IsQueueEntryTask(queueEntryFlags, historyNodeId)) {
                    ++stats.sameStreamPrunedPairCount;
                    return HCCL_SUCCESS;
                }
                if (IsAivExpandedFifoNode(current.node) && IsAivExpandedFifoNode(history.node)) {
                    ++stats.aivFifoPrunedPairCount;
                    return HCCL_SUCCESS;
                }
            }

            needReachabilityClosure = true;
            candidates.push_back(ConflictCandidate{&current, &history});
            return HCCL_SUCCESS;
        }

        void RemoveInactiveAccesses(ActiveAccesses& activeAccesses, uint64_t sweepStart)
        {
            while (!activeAccesses.empty()) {
                const MemoryAccess* access = *activeAccesses.begin();
                // 扫描线推进到 sweepStart 后，所有已经完全结束的区间都可以移出活动集合。
                if (access->end > sweepStart) {
                    return;
                }
                activeAccesses.erase(activeAccesses.begin());
            }
        }

        HcclResult CheckActiveAccesses(
            const MemoryAccess& current, const ActiveAccesses& activeAccesses,
            const std::vector<uint8_t>* queueEntryFlags, bool& needReachabilityClosure, ConflictCandidates& candidates,
            MemConflictCheckStats& stats, OverlapCandidateStatsCollector& collector)
        {
            for (const MemoryAccess* activeAccess : activeAccesses) {
                if (activeAccess == nullptr) {
                    return HCCL_E_PTR;
                }
                HcclResult ret = CollectConflictCandidate(
                    current, *activeAccess, queueEntryFlags, needReachabilityClosure, candidates, stats, collector);
                if (ret != HCCL_SUCCESS) {
                    return ret;
                }
            }
            return HCCL_SUCCESS;
        }

        HcclResult ScanMemoryBucket(
            TaskMemoryAccesses& bucketAccesses, const std::vector<uint8_t>* queueEntryFlags,
            bool& needReachabilityClosure, ConflictCandidates& candidates, MemConflictCheckStats& stats,
            OverlapCandidateStatsCollector& collector)
        {
            // 同一个 bucket 内 deviceId/memType 相同，只需要按区间起点做一次扫描线检查。
            std::sort(bucketAccesses.begin(), bucketAccesses.end(), AccessStartLess());

            ActiveAccesses activeReads;
            ActiveAccesses activeWrites;
            for (const MemoryAccess& current : bucketAccesses) {
                RemoveInactiveAccesses(activeReads, current.start);
                RemoveInactiveAccesses(activeWrites, current.start);

                if (current.kind == MemoryAccessKind::READ) {
                    // 读只需要和当前仍活跃的写比较。
                    HcclResult ret = CheckActiveAccesses(
                        current, activeWrites, queueEntryFlags, needReachabilityClosure, candidates, stats, collector);
                    if (ret != HCCL_SUCCESS) {
                        return ret;
                    }
                    activeReads.insert(&current);
                    continue;
                }

                // 写需要同时检查读/写两个集合，因为读写、写写都可能冲突。
                HcclResult ret = CheckActiveAccesses(
                    current, activeReads, queueEntryFlags, needReachabilityClosure, candidates, stats, collector);
                if (ret != HCCL_SUCCESS) {
                    return ret;
                }
                ret = CheckActiveAccesses(
                    current, activeWrites, queueEntryFlags, needReachabilityClosure, candidates, stats, collector);
                if (ret != HCCL_SUCCESS) {
                    return ret;
                }
                activeWrites.insert(&current);
            }
            return HCCL_SUCCESS;
        }

        /**
         * @brief 估算当前主机的空余线程数，用于动态决定扫描线/分片闭包并行的线程数。
         *
         * 硬件线程数减去系统 1 分钟平均负载（向上取整，保守估计已被占用的线程数），
         * 剩余即空余线程数；硬件并发度未知或负载不可读时退化为硬件线程数。
         * 结果恒不小于 1，保证极端情况下也能继续逐桶/逐卡推进。
         *
         * @return 空余线程数，恒不小于 1。
         */
        size_t GetIdleThreadCount()
        {
            const unsigned int hardwareThreadCount = std::thread::hardware_concurrency();
            if (hardwareThreadCount == 0U) {
                return 1U;
            }
            std::ifstream loadavgFile("/proc/loadavg");
            double loadAverage = 0.0;
            loadavgFile >> loadAverage;
            if (!loadavgFile || loadAverage <= 0.0) {
                return static_cast<size_t>(hardwareThreadCount);
            }
            const double busyThreadCount = std::ceil(loadAverage);
            if (busyThreadCount >= static_cast<double>(hardwareThreadCount)) {
                return 1U;
            }
            return static_cast<size_t>(hardwareThreadCount) - static_cast<size_t>(busyThreadCount);
        }

        /**
         * @brief 分片闭包并行的线程数上限（env 门控）。
         *
         * 默认沿用 SHARDED_REACHABILITY_MAX_WORKER_THREADS，保证未设置环境变量时行为与
         * 原先完全一致；仅当显式设置 HCCL_VM_SHARD_MAX_WORKERS 为正整数时覆盖。该覆盖
         * 只影响并行度（仍受空余线程数与内存感知上限约束），各分片结果独立写入自己的
         * 槽位、汇合按卡序归并，故校验语义与结论不受线程数影响。
         */
        size_t ResolveShardWorkerCap()
        {
            const char* envValue = std::getenv("HCCL_VM_SHARD_MAX_WORKERS");
            if (envValue == nullptr || *envValue == '\0') {
                return SHARDED_REACHABILITY_MAX_WORKER_THREADS;
            }
            char* end = nullptr;
            const unsigned long parsed = std::strtoul(envValue, &end, 10);
            if (end == envValue || *end != '\0' || parsed == 0UL) {
                return SHARDED_REACHABILITY_MAX_WORKER_THREADS;
            }
            return static_cast<size_t>(parsed);
        }

        /**
         * @brief 按可用内存反推分片闭包并行的线程数上限。
         *
         * 每个 worker 的传播矩阵最坏要物化 nodeCount×分片列宽 个 word（512p AIV
         * 大图单片可达百 GB 级），若按最坏规模全量并发物化会瞬间挤爆物理内存
         * （历史 48 线程并发实触 2.1TB 触发全局 OOM）。矩阵实际只物化热点行，
         * 正常场景远低于最坏值；本上限以 MemAvailable 的固定比例做软预算按最坏
         * 规模反推，仅在大图接近物理内存时收窄并发，小图不受影响。
         *
         * @param nodeCount      输入：主图可达节点总数（矩阵行数）。
         * @param maxTargetCount 输入：各分片中最大的目标节点数（矩阵列数上界）。
         * @return 线程数上限，恒不小于 1。
         */
        size_t GetMemoryBoundedShardWorkerCap(size_t nodeCount, size_t maxTargetCount)
        {
            constexpr double MEMORY_BUDGET_RATIO = 0.6; // MemAvailable 软预算占比
            const size_t wordCount = (maxTargetCount + 63U) / 64U;
            const size_t perWorkerWorstBytes = nodeCount * wordCount * sizeof(uint64_t);
            if (perWorkerWorstBytes == 0U) {
                return SHARDED_REACHABILITY_MAX_WORKER_THREADS;
            }
            std::ifstream meminfoFile("/proc/meminfo");
            size_t memAvailableKb = 0U;
            std::string key;
            while (meminfoFile >> key) {
                if (key == "MemAvailable:") {
                    meminfoFile >> memAvailableKb;
                    break;
                }
                std::string restOfLine;
                std::getline(meminfoFile, restOfLine); // 对齐到下一行行首
            }
            if (memAvailableKb == 0U) {
                return 1U; // 内存信息不可读时保守单线程，避免不可控并发物化
            }
            const size_t budgetBytes
                = static_cast<size_t>(static_cast<double>(memAvailableKb) * 1024.0 * MEMORY_BUDGET_RATIO);
            return std::max<size_t>(1U, budgetBytes / perWorkerWorstBytes);
        }

        /** @brief 扫描线按桶并行的启用阈值与工作线程数上限(桶数太少时串行更划算)。 */
        constexpr size_t MEM_CONFLICT_PARALLEL_SCAN_BUCKET_THRESHOLD = 16U;
        constexpr size_t MEM_CONFLICT_PARALLEL_SCAN_MAX_WORKER_THREADS = 48U;

        /** @brief 按桶并行扫描的单线程局部结果：各线程只写自己的槽位，汇合时按线程序归并。 */
        struct ScanBucketLocalResult {
            HcclResult ret{HCCL_SUCCESS};
            bool needReachabilityClosure{false};
            ConflictCandidates candidates;
            MemConflictCheckStats stats;
            OverlapCandidateStatsCollector collector;
        };

        /**
         * @brief 处理一段连续内存桶:桶内排序 + 扫描线收集候选,结果写入线程局部槽位。
         *
         * 串行与多线程并行路径共用的处理单元;每桶相互独立(候选指针指向桶内元素,
         * 桶间无共享写),可安全并发。
         */
        HcclResult ScanBucketRange(
            const std::vector<TaskMemoryAccesses*>& bucketPtrs, size_t begin, size_t end,
            const std::vector<uint8_t>* queueEntryFlags, ScanBucketLocalResult& local)
        {
            for (size_t index = begin; index < end; ++index) {
                HcclResult ret = ScanMemoryBucket(
                    *bucketPtrs[index], queueEntryFlags, local.needReachabilityClosure, local.candidates, local.stats,
                    local.collector);
                if (ret != HCCL_SUCCESS) {
                    return ret;
                }
            }
            return HCCL_SUCCESS;
        }

        /**
         * @brief 归并按桶并行扫描的线程局部结果:candidates 按线程序拼接(保证与串行逐桶
         *        扫描逐项一致),统计与计数器求和,needReachabilityClosure 取或。
         */
        void MergeScanBucketLocalResult(
            const ScanBucketLocalResult& local, bool& needReachabilityClosure, ConflictCandidates& candidates,
            MemConflictCheckStats& stats, OverlapCandidateStatsCollector& collector)
        {
            needReachabilityClosure = needReachabilityClosure || local.needReachabilityClosure;
            candidates.insert(candidates.end(), local.candidates.begin(), local.candidates.end());
            stats.overlapCandidatePairCount += local.stats.overlapCandidatePairCount;
            stats.sameStreamPrunedPairCount += local.stats.sameStreamPrunedPairCount;
            stats.aivFifoPrunedPairCount += local.stats.aivFifoPrunedPairCount;
            collector.nodeIds.insert(local.collector.nodeIds.begin(), local.collector.nodeIds.end());
            for (const auto& bucketCount : local.collector.pairCountByBucket) {
                collector.pairCountByBucket[bucketCount.first] += bucketCount.second;
            }
            for (const auto& taskTypeCount : local.collector.pairCountByTaskTypePair) {
                collector.pairCountByTaskTypePair[taskTypeCount.first] += taskTypeCount.second;
            }
        }

        /**
         * @brief 逐桶扫描内存访问区间收集重叠候选;桶数足够且有空余线程时按桶多线程并行。
         *
         * 并行正确性:桶间相互独立,各线程只追加自己分区的候选;按 map 顺序连续分区、
         * candidates 按线程序拼接,候选列表与串行逐桶扫描逐项一致,去重保留的候选对
         * 与报错内容不变,校验结论与串行一致。
         */
        HcclResult ScanMemoryBuckets(
            MemoryAccessBuckets& accessBuckets, const std::vector<uint8_t>* queueEntryFlags,
            bool& needReachabilityClosure, ConflictCandidates& candidates, MemConflictCheckStats& stats,
            OverlapCandidateStatsCollector& collector)
        {
            // 按 map 顺序固化桶指针:并行分区与 candidates 归并都以该顺序为准,保证与串行一致。
            std::vector<TaskMemoryAccesses*> bucketPtrs;
            bucketPtrs.reserve(accessBuckets.size());
            for (auto& bucketItem : accessBuckets) {
                bucketPtrs.push_back(&bucketItem.second);
            }
            const size_t bucketCount = bucketPtrs.size();

            // 决定执行模式:桶数超过阈值且有空余线程时按桶并行,线程数 =
            // min(空余线程数, 桶数, 上限)(主线程参与干活);否则保持串行逐桶。
            size_t workerThreadCount = 1U;
            if (bucketCount >= MEM_CONFLICT_PARALLEL_SCAN_BUCKET_THRESHOLD) {
                const size_t idleThreadCount = GetIdleThreadCount();
                workerThreadCount
                    = std::min(std::min(idleThreadCount, bucketCount), MEM_CONFLICT_PARALLEL_SCAN_MAX_WORKER_THREADS);
                HCCL_VM_INFO(
                    "Mem conflict overlap scan thread plan, bucketCount={}, workerThreadCount={}, "
                    "createdThreadCount={}, hardwareThreadCount={}, idleThreadCount={}, bucketThreshold={}, "
                    "maxWorkerThreadCount={}",
                    bucketCount, workerThreadCount, workerThreadCount - 1U, std::thread::hardware_concurrency(),
                    idleThreadCount, MEM_CONFLICT_PARALLEL_SCAN_BUCKET_THRESHOLD,
                    MEM_CONFLICT_PARALLEL_SCAN_MAX_WORKER_THREADS);
            }

            // 按 map 顺序连续分区,均分余数依次多分一桶;每个线程只处理自己的连续段。
            std::vector<ScanBucketLocalResult> locals(workerThreadCount);
            const size_t baseCount = bucketCount / workerThreadCount;
            const size_t remainder = bucketCount % workerThreadCount;
            std::vector<std::thread> workers;
            workers.reserve(workerThreadCount - 1U);
            size_t begin = 0U;
            for (size_t threadIndex = 0U; threadIndex < workerThreadCount; ++threadIndex) {
                const size_t rangeCount = baseCount + (threadIndex < remainder ? 1U : 0U);
                const size_t end = begin + rangeCount;
                if (threadIndex + 1U == workerThreadCount) {
                    // 主线程处理最后一段(前面已创建 workerThreadCount-1 个线程)。
                    locals[threadIndex].ret
                        = ScanBucketRange(bucketPtrs, begin, end, queueEntryFlags, locals[threadIndex]);
                } else {
                    workers.emplace_back([&bucketPtrs, begin, end, queueEntryFlags, &locals, threadIndex]() {
                        locals[threadIndex].ret
                            = ScanBucketRange(bucketPtrs, begin, end, queueEntryFlags, locals[threadIndex]);
                    });
                }
                begin = end;
            }
            for (std::thread& worker : workers) {
                worker.join();
            }

            // 按线程序归并:candidates 拼接顺序与串行逐桶扫描逐项一致,结论不变。
            HcclResult firstFailedRet = HCCL_SUCCESS;
            for (const ScanBucketLocalResult& local : locals) {
                MergeScanBucketLocalResult(local, needReachabilityClosure, candidates, stats, collector);
                if (local.ret != HCCL_SUCCESS && firstFailedRet == HCCL_SUCCESS) {
                    firstFailedRet = local.ret;
                }
            }
            return firstFailedRet;
        }

        /**
         * @brief 按无序节点对 (minId, maxId) 对候选去重,保留扫描序中首次出现的候选用于报错。
         * @param candidates 输入/输出：候选列表,原地压缩为去重后的列表。
         * @return 被删掉的重复候选对数。
         * @note 可达性判定只依赖节点对,与地址桶/区间无关,同一对节点只需判定一次;
         *       复杂度 O(n log n),n 为候选数。
         */
        size_t DedupConflictCandidatesByNodePair(ConflictCandidates& candidates)
        {
            const size_t candidateCount = candidates.size();
            if (candidateCount <= 1U) {
                return 0U;
            }
            std::vector<std::pair<uint64_t, uint32_t>> pairKeys;
            pairKeys.reserve(candidateCount);
            for (size_t index = 0; index < candidateCount; ++index) {
                const NodeId first = candidates[index].current->nodeId;
                const NodeId second = candidates[index].history->nodeId;
                const uint32_t lo = static_cast<uint32_t>(std::min(first, second));
                const uint32_t hi = static_cast<uint32_t>(std::max(first, second));
                pairKeys.emplace_back(
                    (static_cast<uint64_t>(lo) << 32U) | static_cast<uint64_t>(hi), static_cast<uint32_t>(index));
            }
            std::sort(pairKeys.begin(), pairKeys.end());

            std::vector<uint8_t> keep(candidateCount, 0U);
            size_t uniquePairCount = 0U;
            uint64_t lastKey = 0U;
            bool hasLastKey = false;
            for (const auto& pairKey : pairKeys) {
                if (hasLastKey && pairKey.first == lastKey) {
                    continue;
                }
                keep[pairKey.second] = 1U;
                lastKey = pairKey.first;
                hasLastKey = true;
                ++uniquePairCount;
            }
            size_t writeIndex = 0U;
            for (size_t index = 0; index < candidateCount; ++index) {
                if (keep[index] != 0U) {
                    candidates[writeIndex++] = candidates[index];
                }
            }
            candidates.resize(writeIndex);
            return candidateCount - uniquePairCount;
        }

        template <typename ReachabilityClosureT>
        HcclResult CheckCollectedConflictCandidates(
            const ConflictCandidates& candidates, const ReachabilityClosureT& closure, MemConflictCheckStats& stats)
        {
            for (const ConflictCandidate& candidate : candidates) {
                if (candidate.current == nullptr || candidate.history == nullptr) {
                    return HCCL_E_PTR;
                }

                bool canRunInParallel = false;
                HcclResult ret
                    = CanRunInParallel(closure, candidate.current->nodeId, candidate.history->nodeId, canRunInParallel);
                if (ret != HCCL_SUCCESS) {
                    return ret;
                }
                // 若两个任务在图上已有先后约束，则即使地址重叠也不是并发冲突。
                if (!canRunInParallel) {
                    ++stats.orderedCandidatePairCount;
                    continue;
                }

                ++stats.parallelCandidatePairCount;
                const uint64_t overlapStart = std::max(candidate.current->start, candidate.history->start);
                const uint64_t overlapEnd = std::min(candidate.current->end, candidate.history->end);
                HCCL_VM_ERROR(
                    "{} Two tasks may access the same memory range in parallel, and at least one "
                    "access is a write.\n  Conflict memory : {}\n  Overlap range    : [0x{:x},0x{:x})\n"
                    "  Conflict task 1:\n{}\n  Conflict task 2:\n{}",
                    MakeErrorCodeText(ErrorCode::MEMCONFLICT_DETECTED), DescribeKey(*candidate.current->key),
                    overlapStart, overlapEnd, DescribeAccess(*candidate.current), DescribeAccess(*candidate.history));
                return HCCL_E_MEMORY;
            }
            return HCCL_SUCCESS;
        }

        HcclResult CheckCandidatesWithDenseReachability(
            const TaskNode* start, const ConflictCandidates& candidates, MemConflictCheckStats& stats)
        {
            const auto closureStart = MemConflictClock::now();
            ReachabilityClosure closure;
            // 只有扫描线阶段确实发现候选重叠时，才构建可达闭包做精确判定。
            HcclResult ret = GenReachabilityClosure(start, closure);
            LogMemConflictStageTime(
                "GenReachabilityClosure(Dense)", ret == HCCL_SUCCESS ? "success" : "failed", closureStart);
            if (ret != HCCL_SUCCESS) {
                return ret;
            }

            const auto checkStart = MemConflictClock::now();
            ret = CheckCollectedConflictCandidates(candidates, closure, stats);
            LogMemConflictStageTime(
                "CheckCollectedConflictCandidates(Dense)", ret == HCCL_SUCCESS ? "success" : "failed", checkStart);
            return ret;
        }

        /** @brief 单卡分片校验的固化输入：卡号、目标节点列表与该卡候选对，串行/并行路径共用。 */
        struct ShardWorkItem {
            DeviceId deviceId{INVALID_DEVICE_ID};
            std::vector<NodeId> targetNodeIds;
            const ConflictCandidates* candidates{nullptr};
        };

        /** @brief 单卡分片校验的独立结果：各卡写入自己的槽位，避免多线程直接累加共享统计。 */
        struct ShardRankResult {
            HcclResult ret{HCCL_SUCCESS}; /**< 本卡校验返回码，HCCL_E_MEMORY 表示发现并发冲突。 */
            bool processed{false}; /**< 本卡是否真正执行过分片校验（失败早退时部分卡会被跳过）。 */
            MemConflictCheckStats stats{}; /**< 本卡统计，最终按卡序合并进总统计。 */
        };

        /**
         * @brief 处理单张内存归属卡：构建该卡分片闭包 -> 判定候选对，结果写入独立槽位。
         *
         * 串行与多线程并行路径共用的单卡处理单元；builder 在 Init 后内部状态只读，
         * 可被多线程并发调用（见 task_graph_reachability_shard_v3.h 说明）。
         *
         * @param builder    输入：已完成 Init 的分块闭包构建器（只读，线程安全）。
         * @param shardIndex 输入：当前卡序号（1 起始），仅用于日志。
         * @param shardCount 输入：参与校验的总卡数，仅用于日志。
         * @param item       输入：该卡的卡号、目标节点列表与候选对。
         * @param result     输出：本卡校验返回码与统计信息。
         */
        void ProcessShardRank(
            const ReachabilityShardBuilder& builder, size_t shardIndex, size_t shardCount, const ShardWorkItem& item,
            ShardRankResult& result, ShardMatrixScratch& scratch)
        {
            // 每次生成日志：shardIndex 即当前是第几次生成分块矩阵，targetNodeCount 为本片的列数，
            // 行数恒为内存节点数（见上面的 shard plan 日志），两者相乘即本片矩阵规模。
            HCCL_VM_INFO(
                "Mem conflict reachability shard begin, shardIndex={}/{}, deviceId={}, "
                "targetNodeCount={}, candidatePairCount={}",
                shardIndex, shardCount, item.deviceId, item.targetNodeIds.size(), item.candidates->size());

            // 只为本卡候选节点构建分片闭包：临时矩阵宽度 = 本卡候选节点数。
            // scratch 为线程级复用矩阵：同一线程内跨卡复用单块连续矩阵，热行精确复位，
            // 省掉逐卡的 malloc/全量清零/free；闭包结果与逐卡新建矩阵逐位一致。
            const auto closureStart = MemConflictClock::now();
            ReachabilityClosure closure;
            HcclResult ret = builder.BuildClosureForNodes(item.targetNodeIds, closure, scratch);
            LogMemConflictStageTime(
                "GenReachabilityClosure(Sharded)", ret == HCCL_SUCCESS ? "success" : "failed", closureStart);
            result.processed = true;
            if (ret != HCCL_SUCCESS) {
                result.ret = ret;
                return;
            }

            // 用该卡闭包判定候选对：双向均不可达才判并发冲突，已有先后约束则放过。
            const auto checkStart = MemConflictClock::now();
            ret = CheckCollectedConflictCandidates(*item.candidates, closure, result.stats);
            LogMemConflictStageTime(
                "CheckCollectedConflictCandidates(Sharded)", ret == HCCL_SUCCESS ? "success" : "failed", checkStart);
            result.ret = ret;
            // 本卡闭包随作用域自动析构；矩阵 buffer 在 scratch 上跨卡复用（热行复位维持全零不变量），
            // 峰值内存仍为 单卡宽度矩阵×线程数，不跨卡累计。
        }

        /**
         * @brief 按内存归属卡分块构建可达闭包，校验扫描线收集到的重叠候选对（大图路径）。
         *
         * 分块策略见 task_graph_reachability_shard_v3：校验一张卡时其他卡不参与，
         * 每张卡只构建 全部内存节点×该卡候选节点 的分片可达矩阵（内存节点诱导
         * 压缩图上传播，非内存同步节点不占行）。矩阵落在线程级复用的
         * ShardMatrixScratch 上：单块连续分配、同线程跨卡复用、热行精确复位，
         * 消除逐卡 malloc/全量清零/free，闭包结果与逐卡新建矩阵逐位一致。
         * 候选对判定与报错复用本文件已有的
         * CheckCollectedConflictCandidates，分块构建由 ReachabilityShardBuilder 提供。
         *
         * 执行模式：卡数不超过 SHARDED_REACHABILITY_PARALLEL_RANK_THRESHOLD 时串行逐卡；
         * 超过阈值时按卡并行，线程数 = min(空余线程数, 卡数, 线程数上限) 动态决定
         * （上限 SHARDED_REACHABILITY_MAX_WORKER_THREADS=48，主线程同样参与），
         * 工作线程通过原子计数动态领卡保证负载均衡，任一卡失败后其余线程尽快收工。
         * 独占机器场景可设置环境变量 HCCL_VM_BIND_CORE=1，并行线程按“优先不同物理核”
         * 的顺序绑核，减少线程迁移与缓存失效；开关未开启、无可用 CPU 或绑定失败时
         * 自动退化为普通多线程，校验结论不受影响。
         * 各卡分片相互独立、零交互，结果按卡序合并，错误码取卡序最前的失败，
         * 与串行逐卡的结论保持一致。
         *
         * @param start      输入：主图起始节点。
         * @param candidates 输入：扫描线阶段收集的重叠候选对（每个候选两个访问的内存归属卡相同）。
         * @param stats      输出：内存冲突检查统计信息。
         * @return 成功返回 HCCL_SUCCESS；发现并发冲突返回 HCCL_E_MEMORY，以卡序最前的冲突为准。
         */
        HcclResult CheckCandidatesWithShardedReachability(
            const TaskNode* start, const ConflictCandidates& candidates, MemConflictCheckStats& stats)
        {
            const auto builderStart = MemConflictClock::now();
            // 入口日志：确认大图分支确实进入分块流程（nodeCount > 阈值时才会走到这里）；
            // 内存信息作为基线，后续各阶段日志的 hwmKb 与其相减即该阶段的峰值内存增量。
            const HcclSim::ProcessMemoryKb beginMemory = HcclSim::ReadProcessMemoryKb();
            HCCL_VM_INFO(
                "Mem conflict sharded reachability path begin, candidatePairCount={}, "
                "nodeThreshold={}, rssKb={}, hwmKb={}",
                candidates.size(), REACHABILITY_SHARD_NODE_THRESHOLD, beginMemory.rssKb, beginMemory.hwmKb);

            // 【核心步骤 1】按内存归属卡（候选访问的 deviceId）把候选对分组，
            // 并收集每张卡涉及的候选节点集合（后续分片矩阵的目标列）。
            // 同一候选对的两个访问必然属于同一张卡（桶键相同），按 current 即可归组。
            std::map<DeviceId, ConflictCandidates> candidatesByDevice;
            std::map<DeviceId, std::set<NodeId>> targetNodeIdSetByDevice;
            for (const ConflictCandidate& candidate : candidates) {
                if (candidate.current == nullptr || candidate.history == nullptr) {
                    return HCCL_E_PTR;
                }
                const DeviceId deviceId = candidate.current->key->deviceId;
                candidatesByDevice[deviceId].push_back(candidate);
                targetNodeIdSetByDevice[deviceId].insert(candidate.current->nodeId);
                targetNodeIdSetByDevice[deviceId].insert(candidate.history->nodeId);
            }

            // 【核心步骤 2】全图 BFS/拓扑上下文只构建一次，供后续各卡分片复用；
            // Init 后内部状态只读，是各卡（含并行）并发构建分片闭包的基础。
            ReachabilityShardBuilder builder;
            HcclResult ret = builder.Init(start);
            LogMemConflictStageTime(
                "ReachabilityShardBuilderInit(Sharded)", ret == HCCL_SUCCESS ? "success" : "failed", builderStart);
            if (ret != HCCL_SUCCESS) {
                return ret;
            }
            // 计划日志：matrixGenerateCount 即本次校验分块矩阵将要生成的次数（有候选对的卡数），
            // graphNodeCount 为全图节点数（每次生成矩阵的行数），提前打印便于与实际生成次数核对。
            HCCL_VM_INFO(
                "Mem conflict shard plan, graphNodeCount={}, matrixGenerateCount={}", builder.GetNodeCount(),
                candidatesByDevice.size());

            // 【核心步骤 3】把每张卡的输入（卡号、目标节点、候选对）固化成数组，串行/并行路径共用。
            std::vector<ShardWorkItem> workItems;
            workItems.reserve(candidatesByDevice.size());
            for (const auto& deviceItem : candidatesByDevice) {
                const auto targetSetIter = targetNodeIdSetByDevice.find(deviceItem.first);
                if (targetSetIter == targetNodeIdSetByDevice.end()) {
                    return HCCL_E_INTERNAL;
                }
                ShardWorkItem item;
                item.deviceId = deviceItem.first;
                item.targetNodeIds.assign(targetSetIter->second.begin(), targetSetIter->second.end());
                item.candidates = &deviceItem.second;
                workItems.push_back(item);
            }
            const size_t shardCount = workItems.size();
            std::vector<ShardRankResult> shardResults(shardCount);
            // 并行路径的失败标志提前声明，供结果合并阶段做防御性校验（详见步骤 5）。
            std::atomic<bool> hasFailure(false);

            // 预分配尺寸：全部分片目标列数的最大值。每线程的 scratch 一次性扩到该 stride，
            // 之后跨卡复用全程零重建；列数较小的分片只读写每行前 wordCount 个 word，
            // stride 内多余 word 自分配起恒为零不参与运算，语义与按需扩容完全一致。
            size_t maxTargetCount = 0U;
            for (const ShardWorkItem& item : workItems) {
                maxTargetCount = std::max(maxTargetCount, item.targetNodeIds.size());
            }

            // 【核心步骤 4】决定执行模式：卡数超过并行阈值且有空余线程时按卡并行，
            // 线程数 = min(空余线程数, 卡数, 线程数上限, 内存感知上限)（主线程参与干活，
            // 只额外创建 threadCount-1 个线程）；否则保持串行逐卡，避免小规模场景引入
            // 线程创建开销。内存感知上限按"每 worker 矩阵最坏物化规模"反推，防止大图
            // 并发物化挤爆物理内存（详见 GetMemoryBoundedShardWorkerCap）。
            size_t workerThreadCount = 1U;
            size_t idleThreadCount = 1U;
            // [性能·env 门控] 分片并行上限默认沿用 SHARDED_REACHABILITY_MAX_WORKER_THREADS，
            // 仅当显式设置 HCCL_VM_SHARD_MAX_WORKERS 时才放开（只改并行度，不改校验语义与
            // 结果：各线程只写自己的结果槽位，汇合按卡序归并）。默认未设置时与原行为一致。
            const size_t configuredWorkerThreadCap = ResolveShardWorkerCap();
            size_t memoryBoundedWorkerThreadCount = configuredWorkerThreadCap;
            if (shardCount > SHARDED_REACHABILITY_PARALLEL_RANK_THRESHOLD) {
                idleThreadCount = GetIdleThreadCount();
                memoryBoundedWorkerThreadCount = GetMemoryBoundedShardWorkerCap(builder.GetNodeCount(), maxTargetCount);
                workerThreadCount = std::min(
                    std::min(std::min(idleThreadCount, shardCount), configuredWorkerThreadCap),
                    memoryBoundedWorkerThreadCount);
            }
            // 线程数日志：workerThreadCount 为参与干活的线程总数（含主线程），实际额外创建线程数为其减一，
            // 硬件线程数/空余线程数/内存感知上限用于核对线程数是如何动态决定的。
            HCCL_VM_INFO(
                "Mem conflict sharded reachability thread plan, rankCount={}, workerThreadCount={}, "
                "createdThreadCount={}, hardwareThreadCount={}, idleThreadCount={}, parallelRankThreshold={}, "
                "maxWorkerThreadCount={}, memoryBoundedWorkerThreadCount={}",
                shardCount, workerThreadCount, workerThreadCount - 1U, std::thread::hardware_concurrency(),
                idleThreadCount, SHARDED_REACHABILITY_PARALLEL_RANK_THRESHOLD, configuredWorkerThreadCap,
                memoryBoundedWorkerThreadCount);

            if (workerThreadCount > 1U) {
                // 并行模式：原子计数动态领卡，先完成的线程继续领下一张卡，天然负载均衡；
                // 任一卡失败即置位退出标志，其余线程完成在途卡后尽快收工（各线程只写自己的结果槽位）。
                // 独占机器场景（HCCL_VM_BIND_CORE=1）额外按“优先不同物理核”的顺序给各线程绑核；
                // 开关未开启、无可用 CPU 或绑定失败时退化为普通多线程，不影响校验流程与结论。
                std::vector<int> bindCpuList;
                const bool coreBindEnabled = IsThreadCoreBindEnabled();
                if (coreBindEnabled) {
                    bindCpuList = BuildPreferredBindCpuList();
                }
                const auto bindCpuForSlot = [&bindCpuList](size_t slotIndex) -> int {
                    return bindCpuList.empty() ? -1 : bindCpuList[slotIndex % bindCpuList.size()];
                };
                if (!bindCpuList.empty()) {
                    // 绑核计划日志：bindCpuCount 即可绑定的 CPU 数（物理核优先排序），
                    // preferredCpuList 前若干个即各线程槽位实际使用的 CPU。
                    HCCL_VM_INFO(
                        "Mem conflict sharded reachability core bind plan, workerThreadCount={}, "
                        "bindCpuCount={}, preferredCpuList=[{}]",
                        workerThreadCount, bindCpuList.size(), DescribeCpuList(bindCpuList));
                } else if (coreBindEnabled) {
                    HCCL_VM_WARN("Core binding is enabled but no bindable cpu was found, sharded reachability "
                                 "runs without core binding");
                }
                std::atomic<size_t> nextShardIndex(0);
                auto workerFunc = [&builder, &workItems, &shardResults, &nextShardIndex, &hasFailure, shardCount,
                                   maxTargetCount]() {
                    // 线程级复用矩阵 buffer：在 lambda 体内声明，每个 worker 线程（含主线程）
                    // 各自持有一份，本线程内跨卡复用；禁止跨线程共享，否则构成数据竞争。
                    ShardMatrixScratch scratch;
                    // 一次性预扩到最大分片列宽，之后跨卡复用零重建。
                    // 失败仅可能在 builder 未初始化时（入口 Init 成功后不可达），防御性置失败标志。
                    const HcclResult prepareRet = builder.PrepareScratch(scratch, maxTargetCount);
                    if (prepareRet != HCCL_SUCCESS) {
                        hasFailure.store(true, std::memory_order_relaxed);
                        return;
                    }
                    while (!hasFailure.load(std::memory_order_relaxed)) {
                        const size_t shardIndex = nextShardIndex.fetch_add(1U, std::memory_order_relaxed);
                        if (shardIndex >= shardCount) {
                            return;
                        }
                        ProcessShardRank(
                            builder, shardIndex + 1U, shardCount, workItems[shardIndex], shardResults[shardIndex],
                            scratch);
                        if (shardResults[shardIndex].ret != HCCL_SUCCESS) {
                            hasFailure.store(true, std::memory_order_relaxed);
                        }
                    }
                };
                std::vector<std::thread> workers;
                workers.reserve(workerThreadCount - 1U);
                for (size_t threadIndex = 1U; threadIndex < workerThreadCount; ++threadIndex) {
                    const int bindCpu = bindCpuForSlot(threadIndex);
                    workers.emplace_back([bindCpu, &workerFunc]() {
                        // 工作线程退出即销毁，绑定无需恢复；绑定失败只告警，不影响校验。
                        BindCurrentThreadToCpu(bindCpu);
                        workerFunc();
                    });
                }
                // 主线程同样参与领卡干活；绑核场景下临时绑定 0 号槽位的 CPU，作用域结束自动恢复原亲和性。
                ScopedThreadCpuBinder mainThreadBinder(bindCpuForSlot(0U));
                workerFunc();
                for (std::thread& worker : workers) {
                    worker.join();
                }
            } else {
                // 串行模式：逐卡处理，失败即停（与历史行为一致）。
                // 单线程同样持有一份 scratch 跨卡复用矩阵，一次性预扩到最大分片列宽后零重建。
                ShardMatrixScratch scratch;
                ret = builder.PrepareScratch(scratch, maxTargetCount);
                if (ret != HCCL_SUCCESS) {
                    return ret;
                }
                for (size_t shardIndex = 0; shardIndex < shardCount; ++shardIndex) {
                    ProcessShardRank(
                        builder, shardIndex + 1U, shardCount, workItems[shardIndex], shardResults[shardIndex], scratch);
                    if (shardResults[shardIndex].ret != HCCL_SUCCESS) {
                        break;
                    }
                }
            }

            // 【核心步骤 5】按卡序合并结果：统计累加所有已处理卡，错误码取卡序最前的失败，
            // 与串行逐卡的结论保持一致；全部成功时才打印收尾汇总日志。
            HcclResult firstFailedRet = HCCL_SUCCESS;
            size_t processedShardCount = 0;
            for (const ShardRankResult& shardResult : shardResults) {
                if (!shardResult.processed) {
                    continue;
                }
                ++processedShardCount;
                stats.orderedCandidatePairCount += shardResult.stats.orderedCandidatePairCount;
                stats.parallelCandidatePairCount += shardResult.stats.parallelCandidatePairCount;
                if (shardResult.ret != HCCL_SUCCESS && firstFailedRet == HCCL_SUCCESS) {
                    firstFailedRet = shardResult.ret;
                }
            }
            if (firstFailedRet != HCCL_SUCCESS) {
                return firstFailedRet;
            }
            // 防御：worker 预分配失败（builder 未初始化，入口 Init 成功后不可达）时
            // 无任何已处理槽位，若失败标志置位却无失败码，不得以"全部成功"收尾。
            if (hasFailure.load(std::memory_order_relaxed)) {
                return HCCL_E_INTERNAL;
            }
            // 汇总日志：matrixGenerateCount 即分块矩阵实际生成的次数（真正执行过分片校验的卡数），
            // 与入口的 shard plan 日志、循环内的 shardIndex 相互印证，确认没有漏生成或多生成；
            // hwmKb 与入口日志的 hwmKb 相减即整个分块校验路径的峰值内存增量。
            const HcclSim::ProcessMemoryKb finishedMemory = HcclSim::ReadProcessMemoryKb();
            HCCL_VM_INFO(
                "Mem conflict sharded reachability path finished, matrixGenerateCount={}, "
                "candidatePairCount={}, rssKb={}, hwmKb={}",
                processedShardCount, candidates.size(), finishedMemory.rssKb, finishedMemory.hwmKb);
            return HCCL_SUCCESS;
        }

        HcclResult CollectMemoryAccessBuckets(
            const std::vector<const TaskNode*>& nodes, MemoryAccessBuckets& accessBuckets, MemConflictCheckStats& stats)
        {
            accessBuckets.clear();
            std::map<std::string, size_t> accessCountByTaskType;
            std::map<std::string, size_t> accessCountByTaskTypeAndKind;
            std::map<std::string, size_t> accessCountByMemType;
            std::map<std::string, size_t> accessCountByMemTypeAndKind;
            std::map<std::string, size_t> accessCountByBucket;
            for (const TaskNode* node : nodes) {
                if (!IsDataMoveTaskNode(node)) {
                    continue;
                }

                PendingMemoryAccesses currentAccesses;
                HcclResult ret = BuildTaskMemoryAccesses(node, currentAccesses);
                if (ret != HCCL_SUCCESS) {
                    return ret;
                }
                DedupTaskMemoryAccesses(currentAccesses);

                for (const PendingMemoryAccess& pending : currentAccesses) {
                    const auto bucket = accessBuckets.emplace(pending.key, TaskMemoryAccesses{}).first;
                    MemoryAccess access;
                    access.key = &bucket->first;
                    access.start = pending.start;
                    access.end = pending.end;
                    access.kind = pending.kind;
                    access.nodeId = pending.nodeId;
                    access.node = pending.node;
                    bucket->second.push_back(access);
                    ++stats.accessIntervalCount;
                    accessCountByTaskType[TaskTypeName(node->GetType())]++;
                    accessCountByTaskTypeAndKind
                        [std::string(TaskTypeName(node->GetType())) + ":" + AccessKindName(pending.kind)]++;
                    accessCountByMemType[DescribeMemType(pending.key.memType)]++;
                    accessCountByMemTypeAndKind
                        [std::string(DescribeMemType(pending.key.memType)) + ":" + AccessKindName(pending.kind)]++;
                    accessCountByBucket[DescribeKey(pending.key)]++;
                }
                ++stats.processedDataTaskNodeCount;
            }

            stats.memoryBucketCount = accessBuckets.size();
            LogCountBreakdown("AccessCountByTaskType", accessCountByTaskType);
            LogCountBreakdown("AccessCountByTaskTypeAndKind", accessCountByTaskTypeAndKind);
            LogCountBreakdown("AccessCountByMemType", accessCountByMemType);
            LogCountBreakdown("AccessCountByMemTypeAndKind", accessCountByMemTypeAndKind);
            LogCountBreakdown("AccessCountByBucket", accessCountByBucket);
            return HCCL_SUCCESS;
        }

        /**
         * @brief 执行扫描线阶段:BFS 收集可达节点、抽取访问区间并扫描重叠候选。
         * @param start                 输入：主图起始节点。
         * @param queueEntryFlags       输入：队列任务身份表(可为 nullptr,剪枝关闭)。
         * @param accessBuckets         输入/输出：内存访问桶,由调用方持有生命周期;
         *                              候选指针指向桶内元素,桶必须活到闭包判定结束。
         * @param candidates            输出：扫描出的重叠候选列表。
         * @param needReachabilityClosure 输出：是否存在需要可达闭包精确判定的候选。
         * @param stats                 输出/更新：本阶段统计(节点数、桶数、剪枝数等)。
         * @return 成功返回 HCCL_SUCCESS;任一子步骤失败返回相应错误码。
         */
        HcclResult RunOverlapScanStage(
            const TaskNode* start, const std::vector<uint8_t>* queueEntryFlags, MemoryAccessBuckets& accessBuckets,
            ConflictCandidates& candidates, bool& needReachabilityClosure, MemConflictCheckStats& stats)
        {
            const auto scanLineStart = MemConflictClock::now();
            std::vector<const TaskNode*> nodes;
            HcclResult ret = CollectReachableTaskNodes(start, nodes);
            if (ret != HCCL_SUCCESS) {
                LogMemConflictStageTime("CollectReachableTaskNodesToScanMemoryBuckets", "failed", scanLineStart);
                return ret;
            }

            stats.nodeCount = nodes.size() + 1U;
            stats.dataTaskNodeCount = CountDataMoveTaskNodes(nodes);

            ret = CollectMemoryAccessBuckets(nodes, accessBuckets, stats);
            if (ret != HCCL_SUCCESS) {
                LogMemConflictStageTime("CollectReachableTaskNodesToScanMemoryBuckets", "failed", scanLineStart);
                return ret;
            }

            OverlapCandidateStatsCollector overlapCandidateStats;
            ret = ScanMemoryBuckets(
                accessBuckets, queueEntryFlags, needReachabilityClosure, candidates, stats, overlapCandidateStats);
            RefreshOverlapCandidateStats(overlapCandidateStats, stats);
            LogCountBreakdown("OverlapCandidatePairsByBucket", overlapCandidateStats.pairCountByBucket);
            LogCountBreakdown("OverlapCandidatePairsByTaskTypePair", overlapCandidateStats.pairCountByTaskTypePair);
            LogMemConflictStageTime(
                "CollectReachableTaskNodesToScanMemoryBuckets", ret == HCCL_SUCCESS ? "success" : "failed",
                scanLineStart);
            return ret;
        }

        /**
         * @brief 对候选列表按无序节点对去重并打印去重统计日志。
         * @param candidates              输入/输出：候选列表,原地压缩为去重后的列表。
         * @param needReachabilityClosure 输入/输出：去重后候选为空则重置为 false。
         * @param stats                   输出：更新 duplicatePairPrunedCount。
         */
        void DedupConflictCandidates(
            ConflictCandidates& candidates, bool& needReachabilityClosure, MemConflictCheckStats& stats)
        {
            const auto dedupStart = MemConflictClock::now();
            const size_t rawCandidatePairCount = candidates.size();
            stats.duplicatePairPrunedCount = DedupConflictCandidatesByNodePair(candidates);
            if (candidates.empty()) {
                needReachabilityClosure = false;
            }
            HCCL_VM_INFO(
                "Mem conflict candidate pairs deduped, rawPairCount={}, uniquePairCount={}, "
                "sameStreamPrunedPairCount={}, aivFifoPrunedPairCount={}, duplicatePairPrunedCount={}",
                rawCandidatePairCount, candidates.size(), stats.sameStreamPrunedPairCount, stats.aivFifoPrunedPairCount,
                stats.duplicatePairPrunedCount);
            LogMemConflictStageTime("DedupConflictCandidatesByNodePair", "success", dedupStart);
        }
    } // namespace

    /**
     * @brief 校验数据搬运任务的内存并发冲突(流程见函数内注释)。
     * @param start           输入：主图起始节点。
     * @param queueEntryFlags 输入：队列任务身份表(可为 nullptr,表示不可用,跳过原始队列
     *                        任务同队列剪枝;AIV 展开 FIFO 链剪枝不依赖该表,不受影响)。
     * @param stats           输出：校验统计信息(可为 nullptr)。
     * @return 成功返回 HCCL_SUCCESS,发现并发冲突返回 HCCL_E_MEMORY。
     */
    HcclResult CheckDataMoveTaskMemConflict(
        const TaskNode* start, const std::vector<uint8_t>* queueEntryFlags, MemConflictCheckStats* stats)
    {
        // 整体流程：
        // 1. BFS 收集可达节点；
        // 2. 为数据搬运类节点抽取读写区间并按内存桶归类；
        // 3. 在每个桶内扫描重叠候选(同队列任务对在此处按程序序剪枝);
        // 4. 按无序节点对去重(可达判定只依赖节点对,同一对只判一次);
        // 5. 只有真正存在候选时才计算可达闭包做精确判定。
        // accessBuckets 必须在本作用域内活到闭包判定结束:候选列表里的指针指向桶内访问记录。
        MemConflictCheckStats localStats;
        MemoryAccessBuckets accessBuckets;
        ConflictCandidates candidates;
        bool needReachabilityClosure = false;
        HcclResult ret = RunOverlapScanStage(
            start, queueEntryFlags, accessBuckets, candidates, needReachabilityClosure, localStats);
        if (ret != HCCL_SUCCESS) {
            if (stats != nullptr) {
                *stats = localStats;
            }
            return ret;
        }

        DedupConflictCandidates(candidates, needReachabilityClosure, localStats);

        if (needReachabilityClosure) {
            if (localStats.nodeCount > REACHABILITY_SHARD_NODE_THRESHOLD) {
                // 节点总数超过阈值：可达闭包按内存归属卡分块构建（卡数超过并行阈值时按卡并行），降低峰值内存。
                ret = CheckCandidatesWithShardedReachability(start, candidates, localStats);
            } else {
                ret = CheckCandidatesWithDenseReachability(start, candidates, localStats);
                // ret = CheckCandidatesWithCRoaringReachability(start, candidates, localStats);
            }
            if (ret != HCCL_SUCCESS) {
                if (stats != nullptr) {
                    *stats = localStats;
                }
                return ret;
            }
        } else {
            LogMemConflictStageTime("GenReachabilityClosure", "skipped", MemConflictClock::now());
        }

        if (stats != nullptr) {
            *stats = localStats;
        }
        return HCCL_SUCCESS;
    }
} // namespace TaskGraphGeneratorV3
} // namespace HcclSim
