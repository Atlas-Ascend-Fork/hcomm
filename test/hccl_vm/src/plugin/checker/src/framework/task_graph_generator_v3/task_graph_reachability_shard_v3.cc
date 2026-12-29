/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "task_graph_reachability_shard_v3.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <map>
#include <queue>
#include <set>
#include <string>
#include <utility>

#include "sim_log.h"
#include "utils/error_codes.h"

namespace HcclSim {
namespace TaskGraphGeneratorV3 {
    namespace {
        constexpr size_t BITS_PER_WORD = 64U;
        constexpr uint32_t INVALID_MEM_INDEX = std::numeric_limits<uint32_t>::max();

        // 口径统一到 task_def_v3.h 的 IsDataMoveTaskNode，避免与内存冲突分析漂移。
        bool IsDataMoveTask(const TaskNode* node) { return IsDataMoveTaskNode(node); }

        bool IsMainGraphStartNode(const TaskNode* node)
        {
            if (node == nullptr || node->GetType() != TaskType::START || node->GetNodeId() != MAIN_START_NODE_ID) {
                return false;
            }

            const auto* start = dynamic_cast<const TaskStart*>(node);
            return start != nullptr && start->GetBoundaryType() == BoundaryType::MAIN_GRAPH;
        }

        void ClearShardClosure(ReachabilityClosure& closure)
        {
            closure.matrix.clear();
            closure.dataIndexByNodeId.clear();
            closure.dataNodeIdByIndex.clear();
        }

        // 分块构建的内部只读上下文：BFS 可达集合 + 全图拓扑序 + 数据搬运节点索引。
        // Init 完成后不再修改，是按卡并行构建分片闭包的基础。
        //
        // NodeId 直索引：nodes 直接按 NodeId 索引（nodes[nodeId] = node），指针/NodeId ->
        // 节点索引不再需要任何映射结构，查找从 map 的 O(logN) 树跳转降为一次数组直取。
        // 空洞容忍：可达集 id 只是全图 id 空间的子集（生产 AIV 图存在 mainStart 不可达
        // 节点），空洞槽位保持 nullptr 哨兵；槽位存在性 + 指针一致性检查天然覆盖空洞
        // （命中空洞等价于"不在可达集合"），nodeCount 单独记录实际可达节点数。
        struct ShardTaskNodes {
            std::vector<const TaskNode*> nodes; // nodes[nodeId] = node；空洞槽 nullptr 哨兵
            size_t nodeCount{0}; // 实际可达节点数（空洞槽不计，DAG 完整性校验/统计口径用）
        };

        // 内存节点诱导压缩图（fold 模式）：只在内存节点（数据搬运节点）之间保留边，边语义为
        // "u 到 v 存在路径且路径中间节点全部为非内存节点"。分片传播时临时矩阵
        // 只给内存节点分配行（而非全图节点），这是降内存的关键。
        // 逆拓扑序保证父节点合并孩子集合时孩子集合必已算好，全程迭代无递归。
        //
        // hub 模式（选择性折叠）：refs≥HUB_MIN_REFS 且 frontier≥HUB_MIN_SLICE 的非内存
        // 节点（hub）同样保留为压缩行，其父引用只留一条指向 hub 的边，不再逐父复印
        // frontier；refs1 链照旧折叠。行节点集合 = 内存节点 ∪ hub 节点，行号按全图
        // 拓扑序统一编号（后继行号必更大，单趟传播无递归的性质保持不变）。hub 行的
        // 传播结果 = 从 hub 出发可达的全部目标列，与折叠语义逐位一致（归纳可证：
        // 折叠语义下父行 OR 的是 hub frontier 各行的并，hub 行 OR 的是同样的并）。
        struct CompressedMemGraph {
            std::vector<const TaskNode*> rowTopoNodes; // 行节点（内存 ∪ hub）按全图拓扑序排列
            std::vector<uint32_t> rowIndexByNode; // 全图节点索引（=NodeId）-> 压缩行号（折叠的非内存节点为 INVALID）
            std::vector<uint32_t> rowSuccOffsets; // CSR 偏移，size = rowCount + 1
            std::vector<uint32_t> rowSuccTargets; // CSR 目标数组（值为压缩行号）
            size_t memRowCount{0};                // 内存行数（目标节点必为内存节点，校验/统计用）
            size_t hubRowCount{0}; // hub 行数（fold 模式恒为 0，统计/AICPU 零触发断言用）
        };

        // raw 实验路径的原图 CSR（独立结构，与上方压缩图并存、互不影响）：全图节点一比一
        // 保留，行号 = 全图节点索引（=NodeId），无任何折叠（阶段一"不压缩"）。闭包传播走独立的
        // plain 矩阵（惰性物化）路径，仅作 hub 的对拍对照与研究用途。
        struct RawGraphCsr {
            bool active{false};                // raw 模式置位：闭包构建分派到独立的原图传播路径
            std::vector<uint32_t> succOffsets; // CSR 偏移，size = nodeCount + 1
            std::vector<uint32_t> succTargets; // CSR 目标数组（值为全图节点索引，=NodeId）
            std::vector<uint32_t> topoRowIndexByPos; // 拓扑位置 -> 全图节点索引（=NodeId，传播逆拓扑遍历用）
        };
        constexpr size_t ARENA_OFFSET_NONE = std::numeric_limits<size_t>::max();

        struct ShardBuildContext {
            ShardTaskNodes reachable;
            // 数据搬运节点索引：NodeId -> 数据节点序号，非数据节点为 INVALID_MEM_INDEX。
            // 与 ShardTaskNodes 同一索引语义（NodeId 即索引），替代原指针 map。
            std::vector<uint32_t> dataIndexByNodeId;
            std::vector<const TaskNode*> taskTopoNodes;
            CompressedMemGraph memGraph;
            RawGraphCsr rawGraph; // raw 实验路径的原图 CSR（独立路径；其余模式 inactive 空置）
            const TaskNode* mainStart{nullptr}; // 主图起始节点（refs 统计需要把它的边计入扇入）
            ReachabilityCompressedMode effectiveMode{ReachabilityCompressedMode::FOLD}; // auto 落地后的实际模式
        };

        HcclResult AddShardTaskNode(const TaskNode* node, ShardTaskNodes& reachable)
        {
            if (node == nullptr) {
                return HCCL_E_PTR;
            }

            const NodeId nodeId = node->GetNodeId();
            if (nodeId < 0) {
                HCCL_VM_ERROR(
                    "{} Task node id is invalid, nodeId={}, node={}",
                    MakeErrorCodeText(ErrorCode::MEMCONFLICT_DAG_INVALID), nodeId, node->Describe());
                return HCCL_E_PARA;
            }
            if (static_cast<size_t>(nodeId) >= MAX_NODE_COUNT) {
                return HCCL_E_MEMORY;
            }

            // 按 NodeId 直索引：几何扩容摊还拷贝（密集契约下尺寸最终收回到精确
            // nodeCount，扩容只是临时容量余量），槽位占用即重复插入。
            if (static_cast<size_t>(nodeId) >= reachable.nodes.size()) {
                const size_t grownSize = std::max(reachable.nodes.size() * 2U, static_cast<size_t>(nodeId) + 1U);
                reachable.nodes.resize(grownSize, nullptr);
            }
            const TaskNode* previousNode = reachable.nodes[nodeId];
            if (previousNode != nullptr) {
                if (previousNode == node) {
                    HCCL_VM_ERROR(
                        "{} The same task node object was inserted more than once, node={}",
                        MakeErrorCodeText(ErrorCode::MEMCONFLICT_DAG_INVALID), node->Describe());
                    return HCCL_E_INTERNAL;
                }
                HCCL_VM_ERROR(
                    "{} Two different nodes share the same task node id, nodeId={}, "
                    "firstNode={}, secondNode={}",
                    MakeErrorCodeText(ErrorCode::MEMCONFLICT_DAG_INVALID), nodeId, previousNode->Describe(),
                    node->Describe());
                return HCCL_E_PARA;
            }

            reachable.nodes[nodeId] = node;
            ++reachable.nodeCount;
            return HCCL_SUCCESS;
        }

        HcclResult GetShardChildIndex(
            const TaskNode* parent, const TaskNode* child, const ShardTaskNodes& reachable, size_t& childIndex)
        {
            if (parent == nullptr || child == nullptr) {
                HCCL_VM_ERROR(
                    "{} Graph structure is broken because one node is null, parent={}, child={}",
                    MakeErrorCodeText(ErrorCode::MEMCONFLICT_DAG_INVALID),
                    parent == nullptr ? "null" : parent->Describe(), child == nullptr ? "null" : child->Describe());
                return HCCL_E_PTR;
            }

            // NodeId 即索引：槽位存在且指针一致才合法（指针不一致说明 NodeId 冲突或图损坏，
            // 语义等价于旧 map find 未命中）。
            const NodeId childId = child->GetNodeId();
            if (childId < 0 || static_cast<size_t>(childId) >= reachable.nodes.size()
                || reachable.nodes[childId] != child) {
                HCCL_VM_ERROR(
                    "{} One graph edge is invalid, so sharded reachability analysis cannot "
                    "continue, parent={}, child={}",
                    MakeErrorCodeText(ErrorCode::GRAPH_STRUCTURE_INVALID), parent->Describe(), child->Describe());
                return HCCL_E_PARA;
            }

            childIndex = static_cast<size_t>(childId);
            return HCCL_SUCCESS;
        }

        // 节点自索引：与 GetShardChildIndex 同一索引语义（NodeId 即索引），用于 topo 行/
        // 目标节点的"必须在可达集合内"校验。返回 false 等价于旧 map find 未命中，
        // 错误信息由各调用方按自身语境打印。
        bool GetShardNodeIndex(const TaskNode* node, const ShardTaskNodes& reachable, size_t& nodeIndex)
        {
            if (node == nullptr) {
                return false;
            }
            const NodeId nodeId = node->GetNodeId();
            if (nodeId < 0 || static_cast<size_t>(nodeId) >= reachable.nodes.size()
                || reachable.nodes[nodeId] != node) {
                return false;
            }
            nodeIndex = static_cast<size_t>(nodeId);
            return true;
        }

        // hub 选择阈值：refs≥2（存在扇入复印放大）且 frontier≥16（折叠拷贝量足够大）才留行。
        // 探针实测：slice 16~255 档为空（断层），16/64/256 三档候选集相同，阈值选型无敏感性。
        constexpr uint32_t HUB_MIN_REFS = 2U;
        constexpr size_t HUB_MIN_SLICE = 16U;

        // 阶段一压缩模式环境变量：auto/fold/hub/verify/raw（默认 auto，见头文件枚举说明）。
        constexpr const char* COMPRESSED_MODE_ENV = "REACHABILITY_COMPRESSED_MODE";
        // hub 探针开关（纯统计日志，默认关闭；只在 fold 上下文上输出）。
        constexpr const char* HUB_PROBE_ENV = "REACHABILITY_HUB_PROBE";
        // 阶段二矩阵分配策略开关：=1 启用 plain 矩阵（按需分配/惰性物化），默认关闭
        // （预分配连续矩阵）。plain 只决定矩阵行的物理内存何时分配，与 fold/hub/raw
        // 的构图语义完全正交，可叠加在任意压缩策略之上。
        constexpr const char* PLAIN_MODE_ENV = "REACHABILITY_PLAIN_MODE";

        const char* CompressedModeName(ReachabilityCompressedMode mode)
        {
            switch (mode) {
                case ReachabilityCompressedMode::FOLD:
                    return "fold";
                case ReachabilityCompressedMode::HUB:
                    return "hub";
                case ReachabilityCompressedMode::VERIFY:
                    return "verify";
                case ReachabilityCompressedMode::RAW:
                    return "raw";
                case ReachabilityCompressedMode::AUTO:
                    return "auto";
                default:
                    return "unknown";
            }
        }

        ReachabilityCompressedMode ResolveCompressedMode()
        {
            const char* raw = std::getenv(COMPRESSED_MODE_ENV);
            const std::string value = (raw == nullptr) ? "" : raw;
            if (value.empty() || value == "auto") {
                return ReachabilityCompressedMode::AUTO;
            }
            if (value == "hub") {
                return ReachabilityCompressedMode::HUB;
            }
            if (value == "fold") {
                return ReachabilityCompressedMode::FOLD;
            }
            if (value == "verify") {
                return ReachabilityCompressedMode::VERIFY;
            }
            if (value == "raw") {
                return ReachabilityCompressedMode::RAW;
            }
            HCCL_VM_WARN("Unknown {}={}, fallback to default auto mode", COMPRESSED_MODE_ENV, value);
            return ReachabilityCompressedMode::AUTO;
        }

        // 阶段二 plain 矩阵开关解析：=1 启用，=0/未设置关闭，非法值 WARN 并保持关闭。
        bool IsPlainMatrixEnvEnabled()
        {
            const char* raw = std::getenv(PLAIN_MODE_ENV);
            if (raw == nullptr) {
                return false;
            }
            const std::string value(raw);
            if (value == "1") {
                return true;
            }
            if (value != "0") {
                HCCL_VM_WARN("Unknown {}={}, plain matrix stays off", PLAIN_MODE_ENV, value);
            }
            return false;
        }

        // 入口模式解析：旧写法 COMPRESSED_MODE=plain 作别名兼容——等价于 raw 构图 +
        // plain 矩阵（旧捆绑语义原样保留，避免既有复现脚本行为漂移），WARN 引导到
        // 正交写法 raw + REACHABILITY_PLAIN_MODE=1；legacyPlainBundle 置位表示走别名。
        ReachabilityCompressedMode ResolveEntryMode(bool& legacyPlainBundle)
        {
            legacyPlainBundle = false;
            const char* raw = std::getenv(COMPRESSED_MODE_ENV);
            if (raw != nullptr && std::string(raw) == "plain") {
                HCCL_VM_WARN(
                    "{}=plain is deprecated, use {}=raw with {}=1 instead", COMPRESSED_MODE_ENV, COMPRESSED_MODE_ENV,
                    PLAIN_MODE_ENV);
                legacyPlainBundle = true;
                return ReachabilityCompressedMode::RAW;
            }
            return ResolveCompressedMode();
        }

        // auto 模式的按图落地规则：大图（≥HUB_AUTO_MIN_GRAPH_NODES 节点）走 hub 吃收益，
        // 窄图走 fold 与旧路径逐位一致。BuildShardContext 内落地与 Init 记录有效模式
        // 共用本函数，两处判定口径不可能漂移。
        ReachabilityCompressedMode ResolveAutoMode(size_t nodeCount)
        {
            return (nodeCount >= HUB_AUTO_MIN_GRAPH_NODES) ? ReachabilityCompressedMode::HUB :
                                                             ReachabilityCompressedMode::FOLD;
        }

        bool IsHubProbeEnabled()
        {
            const char* raw = std::getenv(HUB_PROBE_ENV);
            return raw != nullptr && raw[0] == '1';
        }

        HcclResult
        BuildCompressedMemGraph(ShardBuildContext& context, ReachabilityCompressedMode mode, bool probeEnabled);

        /**
         * @brief hub 压缩收益探针：统计非内存节点的(父引用数, frontier大小)分布，
         * 并模拟 hub 候选（refs≥2 且 slice 超阈值）保留为压缩行后的边数变化。
         * 纯统计日志：不修改任何建边逻辑、不进入任何后续计算，结论与无探针逐位一致。
         *
         * 估算口径说明：estFoldedEdges = Σ refs×slice 是把"每个直接父引用都抄一份
         * frontier"的拷贝量当作折叠边数的一阶近似——同一父内多孩子 frontier 重叠会被
         * 去重（高估），非内存父继续向上游折叠会放大（低估），故仅作量级参考。
         */
        void LogHubProbe(
            const ShardBuildContext& context, const std::vector<size_t>& succBegin, const std::vector<size_t>& succEnd,
            const std::vector<uint32_t>& refs, const std::vector<uint32_t>& memRefs);

        /**
         * @brief 构建原图 CSR（raw 实验路径，两趟迭代，无折叠）。
         *
         * 第 1 趟逐节点统计去重孩子数并做前缀和，第 2 趟按前缀和定位回填去重孩子
         * 行号；同时预建 拓扑位置->全图行号 映射数组，闭包传播的逆拓扑遍历热路径
         * 零 map 查找。行号 = 全图节点索引，同步节点与数据搬运节点一比一保留，
         * 语义等同于原图 DAG 可达性，无折叠等价链。与压缩图（fold/hub）完全独立。
         */
        HcclResult BuildRawGraphCsr(ShardBuildContext& context)
        {
            RawGraphCsr& graph = context.rawGraph;
            const size_t nodeCount = context.reachable.nodes.size();
            graph.succOffsets.assign(nodeCount + 1U, 0);
            graph.succTargets.clear();
            graph.topoRowIndexByPos.assign(context.taskTopoNodes.size(), 0U);
            for (size_t pos = 0; pos < context.taskTopoNodes.size(); ++pos) {
                size_t nodeIndex = 0;
                if (!GetShardNodeIndex(context.taskTopoNodes[pos], context.reachable, nodeIndex)) {
                    HCCL_VM_ERROR(
                        "{} This node is missing its topological index, node={}",
                        MakeErrorCodeText(ErrorCode::MEMCONFLICT_DAG_INVALID), context.taskTopoNodes[pos]->Describe());
                    return HCCL_E_INTERNAL;
                }
                graph.topoRowIndexByPos[pos] = static_cast<uint32_t>(nodeIndex);
            }

            // 【第 1 趟】逐节点统计去重孩子数，累加到 succOffsets[行号 + 1]。
            std::vector<uint32_t> markStamp(nodeCount, INVALID_MEM_INDEX);
            uint32_t round = 0;
            for (const TaskNode* node : context.taskTopoNodes) {
                size_t succCount = 0;
                const uint32_t stamp = round++;
                for (const TaskNode* childNode : node->GetChildren()) {
                    size_t childIndex = 0;
                    HcclResult ret = GetShardChildIndex(node, childNode, context.reachable, childIndex);
                    if (ret != HCCL_SUCCESS) {
                        return ret;
                    }
                    if (markStamp[childIndex] != stamp) {
                        markStamp[childIndex] = stamp;
                        ++succCount;
                    }
                }
                size_t nodeIndex = 0;
                if (!GetShardNodeIndex(node, context.reachable, nodeIndex)) {
                    HCCL_VM_ERROR(
                        "{} This node is missing its topological index, node={}",
                        MakeErrorCodeText(ErrorCode::MEMCONFLICT_DAG_INVALID), node->Describe());
                    return HCCL_E_INTERNAL;
                }
                graph.succOffsets[nodeIndex + 1U] = static_cast<uint32_t>(succCount);
            }
            for (size_t nodeIndex = 1U; nodeIndex <= nodeCount; ++nodeIndex) {
                graph.succOffsets[nodeIndex] += graph.succOffsets[nodeIndex - 1U];
            }
            const uint32_t totalEdgeCount = graph.succOffsets[nodeCount];

            // 【第 2 趟】按前缀和定位回填去重孩子行号。
            graph.succTargets.resize(totalEdgeCount);
            for (const TaskNode* node : context.taskTopoNodes) {
                const uint32_t stamp = round++;
                // 第 1 趟已校验存在（NodeId 直索引，直取即命中）。
                size_t rowIndex = 0;
                if (!GetShardNodeIndex(node, context.reachable, rowIndex)) {
                    HCCL_VM_ERROR(
                        "{} This node is missing its topological index, node={}",
                        MakeErrorCodeText(ErrorCode::MEMCONFLICT_DAG_INVALID), node->Describe());
                    return HCCL_E_INTERNAL;
                }
                const uint32_t fillEnd = graph.succOffsets[rowIndex + 1U];
                uint32_t fillPos = graph.succOffsets[rowIndex];
                for (const TaskNode* childNode : node->GetChildren()) {
                    size_t childIndex = 0;
                    HcclResult ret = GetShardChildIndex(node, childNode, context.reachable, childIndex);
                    if (ret != HCCL_SUCCESS) {
                        return ret;
                    }
                    if (fillPos >= fillEnd) {
                        HCCL_VM_ERROR(
                            "{} This graph child count changed between CSR passes, node={}",
                            MakeErrorCodeText(ErrorCode::MEMCONFLICT_DAG_INVALID), node->Describe());
                        return HCCL_E_INTERNAL;
                    }
                    if (markStamp[childIndex] != stamp) {
                        markStamp[childIndex] = stamp;
                        graph.succTargets[fillPos] = static_cast<uint32_t>(childIndex);
                        ++fillPos;
                    }
                }
            }
            graph.active = true;

            HCCL_VM_INFO(
                "Raw graph csr built, nodeCount={}, edgeCount={}, edgePerNode={}", nodeCount,
                static_cast<size_t>(totalEdgeCount),
                (nodeCount == 0U) ? 0.0 : (static_cast<double>(totalEdgeCount) / static_cast<double>(nodeCount)));
            return HCCL_SUCCESS;
        }

        /**
         * @brief 构建全图上下文：BFS 收集可达节点并求全图拓扑序，为数据搬运节点编号并构建压缩图。
         *
         * @param start        输入：主图起始节点。
         * @param context      输出：分块构建的内部只读上下文。
         * @param mode         输入：压缩图构建模式（FOLD 构建纯内存行图，HUB 构建 mem∪hub 混合行图；
         *                     VERIFY 由 Init 拆成两次独立构建，不直接传入）。
         * @param probeEnabled 输入：是否输出 hub 探针统计日志（仅 fold 上下文有意义）。
         * @return 成功返回 HCCL_SUCCESS，图结构非法（非 DAG、空指针、重复 nodeId）返回相应错误码。
         */
        HcclResult BuildShardContext(
            const TaskNode* start, ShardBuildContext& context, ReachabilityCompressedMode mode, bool probeEnabled)
        {
            context = ShardBuildContext();
            context.mainStart = start;
            if (!IsMainGraphStartNode(start)) {
                HCCL_VM_ERROR(
                    "{} Sharded reachability analysis cannot start because the main start node "
                    "is invalid, mainStartNode={}",
                    MakeErrorCodeText(ErrorCode::MEMCONFLICT_DAG_INVALID),
                    start == nullptr ? "null" : start->Describe());
                return HCCL_E_PARA;
            }

            // 【核心步骤 1】BFS 收集主图可达的全部任务节点。
            // visited 按 NodeId 直索引（stamp 数组）：key 即下标，插入/查询均 O(1)，
            // 替代原指针 std::set（每条边一次树查找）；几何扩容摊还拷贝。
            // mainStart（id=-1）无法索引，单独按指针对等特判（与旧 visited 语义一致）。
            std::queue<const TaskNode*> nodeQue;
            std::vector<uint8_t> visitedById;
            nodeQue.push(start);
            while (!nodeQue.empty()) {
                const TaskNode* node = nodeQue.front();
                nodeQue.pop();
                if (node != start) {
                    HcclResult ret = AddShardTaskNode(node, context.reachable);
                    if (ret != HCCL_SUCCESS) {
                        return ret;
                    }
                }

                for (const TaskNode* childNode : node->GetChildren()) {
                    if (childNode == nullptr) {
                        HCCL_VM_ERROR(
                            "{} Graph structure is broken because one child node is null, "
                            "parent={}",
                            MakeErrorCodeText(ErrorCode::MEMCONFLICT_DAG_INVALID), node->Describe());
                        return HCCL_E_PTR;
                    }
                    if (childNode == start) {
                        continue; // 回到 mainStart 的边忽略（等价旧 visited 含 start 的语义）
                    }
                    const NodeId childId = childNode->GetNodeId();
                    if (childId >= 0) {
                        if (static_cast<size_t>(childId) >= visitedById.size()) {
                            const size_t grownSize
                                = std::max(visitedById.size() * 2U, static_cast<size_t>(childId) + 1U);
                            visitedById.resize(grownSize, 0U);
                        }
                        if (visitedById[childId] != 0U) {
                            continue;
                        }
                        visitedById[childId] = 1U;
                    }
                    nodeQue.push(childNode);
                }
            }

            // 尾部超配收回：几何扩容只在尾部留空槽（容量余量），pop 到最后一个
            // 真实节点为止，nodes.size() 精确 = maxId+1。中间空洞槽（不可达节点 id）
            // 保持 nullptr 哨兵，槽位数组一律按 nodes.size() 开空间、按 id 直索引；
            // 实际可达节点数由 reachable.nodeCount 记录。
            while (!context.reachable.nodes.empty() && context.reachable.nodes.back() == nullptr) {
                context.reachable.nodes.pop_back();
            }

            // 【核心步骤 2】Kahn 入度消减求全图拓扑序（起始节点不计入），同时校验图是完整 DAG。
            // 槽位数组按 nodes.size()（含空洞）开空间、按 id 直索引；空洞槽的入度恒为 0
            // 且不参与遍历。
            const size_t slotCount = context.reachable.nodes.size();
            const size_t nodeCount = context.reachable.nodeCount; // 实际可达节点数（不含空洞）
            std::vector<uint32_t> indegree(slotCount, 0);
            auto addChildrenIndegree = [&context](const TaskNode* parent, std::vector<uint32_t>& indeg) -> HcclResult {
                for (const TaskNode* childNode : parent->GetChildren()) {
                    size_t childIndex = 0;
                    HcclResult ret = GetShardChildIndex(parent, childNode, context.reachable, childIndex);
                    if (ret != HCCL_SUCCESS) {
                        return ret;
                    }
                    ++indeg[childIndex];
                }
                return HCCL_SUCCESS;
            };

            HcclResult ret = addChildrenIndegree(start, indegree);
            if (ret != HCCL_SUCCESS) {
                return ret;
            }
            for (const TaskNode* node : context.reachable.nodes) {
                if (node == nullptr) {
                    continue; // 空洞槽（不可达节点 id）：无节点可遍历
                }
                ret = addChildrenIndegree(node, indegree);
                if (ret != HCCL_SUCCESS) {
                    return ret;
                }
            }

            std::queue<const TaskNode*> topoQue;
            topoQue.push(start);
            context.taskTopoNodes.reserve(nodeCount);
            while (!topoQue.empty()) {
                const TaskNode* node = topoQue.front();
                topoQue.pop();
                if (node != start) {
                    context.taskTopoNodes.push_back(node);
                }

                for (const TaskNode* childNode : node->GetChildren()) {
                    size_t childIndex = 0;
                    ret = GetShardChildIndex(node, childNode, context.reachable, childIndex);
                    if (ret != HCCL_SUCCESS) {
                        return ret;
                    }
                    if (indegree[childIndex] == 0) {
                        return HCCL_E_PARA;
                    }
                    if (--indegree[childIndex] == 0) {
                        topoQue.push(childNode);
                    }
                }
            }
            if (context.taskTopoNodes.size() != nodeCount) {
                HCCL_VM_ERROR(
                    "{} This V3 graph is not a complete DAG from the main start node, "
                    "topoSize={}, expectedTopoSize={}, mainStartNodeId={}",
                    MakeErrorCodeText(ErrorCode::MEMCONFLICT_DAG_INVALID), context.taskTopoNodes.size(), nodeCount,
                    MAIN_START_NODE_ID);
                return HCCL_E_INTERNAL;
            }

            // 【核心步骤 3】为数据搬运节点（内存节点）建立索引，供分片目标校验与闭包抽取使用。
            // 按 NodeId 直索引（与 ShardTaskNodes 同一索引语义，槽位数组按 nodes.size()
            // 开空间含空洞，空洞恒为 INVALID），替代原指针 map。
            context.dataIndexByNodeId.assign(slotCount, INVALID_MEM_INDEX);
            uint32_t dataIndex = 0;
            for (const TaskNode* node : context.reachable.nodes) {
                if (node == nullptr) {
                    continue; // 空洞槽（不可达节点 id）
                }
                if (!IsDataMoveTask(node)) {
                    continue;
                }
                context.dataIndexByNodeId[node->GetNodeId()] = dataIndex;
                ++dataIndex;
            }

            // 【核心步骤 4】构建内存节点诱导压缩图（fold）或 mem∪hub 混合行压缩图（hub），
            // 分片传播只在压缩行上进行；plain 模式走独立的原图 CSR 路径（arena 惰性物化）。
            // auto 模式在节点数可知后按图落地（大图 hub / 窄图 fold），有效模式记入上下文。
            // 阈值口径 = 实际可达节点数（不含空洞槽），与历史 nodes.size() 语义一致。
            if (mode == ReachabilityCompressedMode::AUTO) {
                mode = ResolveAutoMode(context.reachable.nodeCount);
            }
            context.effectiveMode = mode;
            if (mode == ReachabilityCompressedMode::RAW) {
                return BuildRawGraphCsr(context);
            }
            return BuildCompressedMemGraph(context, mode, probeEnabled);
        }

        /**
         * @brief 构建压缩图（非递归，三趟迭代）。
         *
         * fold 模式：压缩图只在内存节点（数据搬运节点）之间保留边，u->v 有边当且仅当
         * 原图上 u 到 v 存在路径且路径中间节点全部为非内存节点。之后分片闭包传播只需给
         * 内存节点分配临时矩阵行（而非全图节点行），这是降内存的关键。
         *
         * hub 模式（选择性折叠，与 fold 长期共存）：refs≥HUB_MIN_REFS 且 frontier（切
         * 片大小）≥HUB_MIN_SLICE 的非内存节点保留为压缩行（hub 行），其父引用只留一条
         * 指向 hub 的边而不复印 frontier；refs1 链与未达标节点照旧折叠。hub 行的传播
         * 结果 = 从 hub 出发可达的全部目标列，与 fold 语义逐位一致（归纳可证：fold 下
         * 父行 OR 的是 hub frontier 各行之并，hub 行 OR 的是同一个并）。
         *
         * 全程迭代无递归（递归深度等于最长链长度，大图下会栈溢出）：
         * 第 0 趟（正拓扑序）统计 refs（父引用数，含 mainStart 的边）——hub 判定需要
         *     完整扇入，而逆拓扑趟里处理节点时其父尚未被处理，refs 必须提前独立统计；
         * 第 1 趟（逆拓扑序）逐节点把（行节点孩子 ∪ 折叠孩子的已算好切片）并入扁平
         *     arena，时间戳数组 O(1) 去重——处理任意节点时其全部孩子必已算好（拓扑
         *     序保证），孩子的 hub 状态也在此时刻定型，本趟末即可确定性判定本节点
         *     是否为 hub，结构记录完全替代递归栈；
         * 第 2 趟（正拓扑序）给行节点（内存 ∪ hub）统一编号（行号即拓扑相对序号，
         *     后继行号必更大），并把行节点的 arena 切片（全图行号）映射为压缩行号
         *     压实为最终 CSR，折叠节点的临时集合随 arena 一起释放。
         *
         * @param context      输入/输出：全图 BFS/拓扑上下文，成功时 context.memGraph 被填充。
         * @param mode         输入：FOLD 只保留内存行，HUB 叠加 hub 行。
         * @param probeEnabled 输入：是否输出 hub 探针统计日志（纯统计，不影响结果）。
         * @return 成功返回 HCCL_SUCCESS，图结构非法返回相应错误码。
         */
        HcclResult
        BuildCompressedMemGraph(ShardBuildContext& context, ReachabilityCompressedMode mode, bool probeEnabled)
        {
            CompressedMemGraph& memGraph = context.memGraph;
            const size_t nodeCount = context.reachable.nodes.size();
            memGraph.rowTopoNodes.clear();
            memGraph.rowIndexByNode.assign(nodeCount, INVALID_MEM_INDEX);
            memGraph.rowSuccOffsets.clear();
            memGraph.rowSuccTargets.clear();
            memGraph.memRowCount = 0U;
            memGraph.hubRowCount = 0U;
            const bool hubEnabled = (mode == ReachabilityCompressedMode::HUB);

            // 【第 0 趟】refs 统计：refs[c] = c 的父引用数（父可为任意类型，含 mainStart），
            // memRefs[c] = 其中父为内存节点的引用数。仅 hub 模式与探针需要；fold 模式跳过
            // 保持与历史一致的零开销。扇入统计含 mainStart 的出边，主图顶层节点的 refs 不缺项。
            std::vector<uint32_t> refs;
            std::vector<uint32_t> memRefs;
            if (hubEnabled || probeEnabled) {
                refs.assign(nodeCount, 0U);
                memRefs.assign(nodeCount, 0U);
                auto accumulateRefs = [&](const TaskNode* parent) -> HcclResult {
                    const bool parentIsMem = IsDataMoveTask(parent);
                    for (const TaskNode* childNode : parent->GetChildren()) {
                        size_t childIndex = 0;
                        HcclResult ret = GetShardChildIndex(parent, childNode, context.reachable, childIndex);
                        if (ret != HCCL_SUCCESS) {
                            return ret;
                        }
                        ++refs[childIndex];
                        if (parentIsMem) {
                            ++memRefs[childIndex];
                        }
                    }
                    return HCCL_SUCCESS;
                };
                HcclResult ret = accumulateRefs(context.mainStart);
                if (ret != HCCL_SUCCESS) {
                    return ret;
                }
                for (const TaskNode* node : context.taskTopoNodes) {
                    ret = accumulateRefs(node);
                    if (ret != HCCL_SUCCESS) {
                        return ret;
                    }
                }
            }

            // 【第 1 趟】逆拓扑序填 arena：succBegin/succEnd 按全图行号索引，切片内容为该节点
            // 的行节点后继集合（全图行号）。markStamp 按全图行号做 O(1) 去重（轮次值域远小于
            // UINT32_MAX，不会与初值冲突）。行节点 = 内存节点 ∪ 已定型的 hub 节点；折叠的非
            // 内存孩子并入其已算好的切片（逆拓扑序保证此时切片与 hub 状态均已定型）。
            std::vector<uint32_t> succArena;
            std::vector<size_t> succBegin(nodeCount, 0);
            std::vector<size_t> succEnd(nodeCount, 0);
            std::vector<uint32_t> markStamp(nodeCount, INVALID_MEM_INDEX);
            std::vector<uint8_t> hubFlag(nodeCount, 0U);
            uint32_t round = 0;
            for (auto iter = context.taskTopoNodes.rbegin(); iter != context.taskTopoNodes.rend(); ++iter) {
                const TaskNode* node = *iter;
                size_t nodeIndex = 0;
                if (!GetShardNodeIndex(node, context.reachable, nodeIndex)) {
                    HCCL_VM_ERROR(
                        "{} This node is missing its topological index, node={}",
                        MakeErrorCodeText(ErrorCode::MEMCONFLICT_DAG_INVALID), node->Describe());
                    return HCCL_E_INTERNAL;
                }
                const bool nodeIsMem = IsDataMoveTask(node);
                const uint32_t stamp = round++;
                succBegin[nodeIndex] = succArena.size();
                for (const TaskNode* childNode : node->GetChildren()) {
                    size_t childIndex = 0;
                    HcclResult ret = GetShardChildIndex(node, childNode, context.reachable, childIndex);
                    if (ret != HCCL_SUCCESS) {
                        return ret;
                    }
                    const bool childIsMem = IsDataMoveTask(childNode);
                    if (childIsMem || hubFlag[childIndex] != 0U) {
                        // 行节点孩子（内存孩子，或已判定为 hub 的非内存孩子）：直达压缩边。
                        // hub 孩子只留一条边，其父引用不再复印 frontier——递归坍缩的来源。
                        if (markStamp[childIndex] != stamp) {
                            markStamp[childIndex] = stamp;
                            succArena.push_back(static_cast<uint32_t>(childIndex));
                        }
                        continue;
                    }
                    // 折叠的非内存孩子：并入其已算好的切片（逆拓扑序保证此时切片已填好）。
                    for (size_t pos = succBegin[childIndex]; pos < succEnd[childIndex]; ++pos) {
                        const uint32_t targetIndex = succArena[pos];
                        if (markStamp[targetIndex] != stamp) {
                            markStamp[targetIndex] = stamp;
                            succArena.push_back(targetIndex);
                        }
                    }
                }
                succEnd[nodeIndex] = succArena.size();
                // hub 判定：非内存节点、扇入 refs≥HUB_MIN_REFS、frontier ≥ HUB_MIN_SLICE。
                // refs 在第 0 趟已完整统计；slice 已是 hub 语义（孩子的 hub 状态定型于本趟
                // 更早时刻），判定结果确定，与遍历批次无关。
                if (hubEnabled && !nodeIsMem && refs[nodeIndex] >= HUB_MIN_REFS
                    && (succEnd[nodeIndex] - succBegin[nodeIndex]) >= HUB_MIN_SLICE) {
                    hubFlag[nodeIndex] = 1U;
                }
            }

            // 【第 2 趟】正拓扑序给行节点（内存 ∪ hub）统一编号：行号即拓扑相对序号，
            // 后继行号必更大（拓扑序保证），传播单趟无递归的性质与 fold 路径一致。
            // 随后把行节点的 arena 切片（全图行号）映射为压缩行号，压实为最终 CSR；
            // arena 等临时结构随作用域释放。
            std::vector<size_t> rowNodeIndex;
            rowNodeIndex.reserve(nodeCount);
            for (const TaskNode* node : context.taskTopoNodes) {
                size_t nodeIndex = 0;
                if (!GetShardNodeIndex(node, context.reachable, nodeIndex)) {
                    HCCL_VM_ERROR(
                        "{} This row node is missing its topological index, node={}",
                        MakeErrorCodeText(ErrorCode::MEMCONFLICT_DAG_INVALID), node->Describe());
                    return HCCL_E_INTERNAL;
                }
                const bool nodeIsMem = IsDataMoveTask(node);
                if (!nodeIsMem && hubFlag[nodeIndex] == 0U) {
                    continue; // 折叠的非内存节点不占行
                }
                memGraph.rowIndexByNode[nodeIndex] = static_cast<uint32_t>(memGraph.rowTopoNodes.size());
                memGraph.rowTopoNodes.push_back(node);
                rowNodeIndex.push_back(nodeIndex);
                if (nodeIsMem) {
                    ++memGraph.memRowCount;
                } else {
                    ++memGraph.hubRowCount;
                }
            }
            const size_t rowCount = memGraph.rowTopoNodes.size();
            size_t compressedEdgeCount = 0;
            for (size_t rowId = 0; rowId < rowCount; ++rowId) {
                compressedEdgeCount += succEnd[rowNodeIndex[rowId]] - succBegin[rowNodeIndex[rowId]];
            }
            memGraph.rowSuccTargets.resize(compressedEdgeCount);
            memGraph.rowSuccOffsets.assign(rowCount + 1U, 0U);
            size_t fillPos = 0;
            for (size_t rowId = 0; rowId < rowCount; ++rowId) {
                memGraph.rowSuccOffsets[rowId] = static_cast<uint32_t>(fillPos);
                const size_t nodeIndex = rowNodeIndex[rowId];
                for (size_t pos = succBegin[nodeIndex]; pos < succEnd[nodeIndex]; ++pos) {
                    // 切片内必为行节点（构造保证），映射不会拿到 INVALID。
                    memGraph.rowSuccTargets[fillPos++] = memGraph.rowIndexByNode[succArena[pos]];
                }
            }
            memGraph.rowSuccOffsets[rowCount] = static_cast<uint32_t>(fillPos);

            // hub 探针：打印(refs, slice)分布与候选阈值扫描，纯统计不影响结果（仅 fold 上下文）。
            if (probeEnabled) {
                LogHubProbe(context, succBegin, succEnd, refs, memRefs);
            }

            HCCL_VM_INFO(
                "Compressed mem graph built, mode={}, graphNodeCount={}, memRowCount={}, hubRowCount={}, "
                "compressedEdgeCount={}, compressedEdgePerRow={}",
                CompressedModeName(mode), nodeCount, memGraph.memRowCount, memGraph.hubRowCount, compressedEdgeCount,
                (rowCount == 0U) ? 0.0 : (static_cast<double>(compressedEdgeCount) / static_cast<double>(rowCount)));
            return HCCL_SUCCESS;
        }

        void LogHubProbe(
            const ShardBuildContext& context, const std::vector<size_t>& succBegin, const std::vector<size_t>& succEnd,
            const std::vector<uint32_t>& refs, const std::vector<uint32_t>& memRefs)
        {
            const auto& rowIndexByNode = context.memGraph.rowIndexByNode;
            const auto refBucketIndex = [](uint32_t refs) -> size_t {
                if (refs == 1U) {
                    return 0U;
                }
                if (refs == 2U) {
                    return 1U;
                }
                if (refs <= 4U) {
                    return 2U;
                }
                if (refs <= 8U) {
                    return 3U;
                }
                if (refs <= 16U) {
                    return 4U;
                }
                if (refs <= 64U) {
                    return 5U;
                }
                if (refs <= 256U) {
                    return 6U;
                }
                return 7U;
            };
            const auto sliceBucketIndex = [](size_t slice) -> size_t {
                if (slice == 0U) {
                    return 0U;
                }
                if (slice <= 3U) {
                    return 1U;
                }
                if (slice <= 15U) {
                    return 2U;
                }
                if (slice <= 63U) {
                    return 3U;
                }
                if (slice <= 255U) {
                    return 4U;
                }
                if (slice <= 1023U) {
                    return 5U;
                }
                if (slice <= 4095U) {
                    return 6U;
                }
                return 7U;
            };
            size_t refBuckets[8] = {};
            size_t sliceBuckets[8] = {};
            size_t referencedNonMemCount = 0;
            // arena 合并总拷贝量 = Σ refs×slice，是 Init 第 2 趟的成本主项（也是折叠边数的来源）。
            size_t totalMergeVolume = 0;
            // 阈值扫描：refs≥2 且 slice≥T 的非内存节点转 hub 后的边数变化模拟。
            constexpr size_t HUB_PROBE_THRESHOLD_COUNT = 4;
            const size_t hubProbeThresholds[HUB_PROBE_THRESHOLD_COUNT] = {16U, 64U, 256U, 1024U};
            size_t candCount[HUB_PROBE_THRESHOLD_COUNT] = {};
            size_t candFoldedEdges[HUB_PROBE_THRESHOLD_COUNT] = {}; // Σ refs×slice（折叠边数一阶近似）
            size_t candHubEdges[HUB_PROBE_THRESHOLD_COUNT] = {};    // Σ refs+slice（hub 留行后边数）
            // Top 贡献者定位：确认大 volume 节点是否为 recv_flag/合并 barrier 形态。
            struct HubProbeContributor {
                size_t volume;
                size_t nodeIndex;
            };
            std::vector<HubProbeContributor> contributors;
            for (size_t nodeIndex = 0; nodeIndex < refs.size(); ++nodeIndex) {
                const uint32_t nodeRefs = refs[nodeIndex];
                if (nodeRefs == 0U || rowIndexByNode[nodeIndex] != INVALID_MEM_INDEX) {
                    continue; // 未被引用的节点与内存节点（frontier 挂在自身行上）不参与 hub 统计
                }
                const size_t slice = succEnd[nodeIndex] - succBegin[nodeIndex];
                ++referencedNonMemCount;
                const size_t volume = static_cast<size_t>(nodeRefs) * slice;
                totalMergeVolume += volume;
                ++refBuckets[refBucketIndex(nodeRefs)];
                ++sliceBuckets[sliceBucketIndex(slice)];
                for (size_t t = 0; t < HUB_PROBE_THRESHOLD_COUNT; ++t) {
                    if (nodeRefs >= 2U && slice >= hubProbeThresholds[t]) {
                        ++candCount[t];
                        candFoldedEdges[t] += volume;
                        candHubEdges[t] += static_cast<size_t>(nodeRefs) + slice;
                    }
                }
                contributors.push_back({volume, nodeIndex});
            }

            HCCL_VM_INFO(
                "Hub probe summary: referencedNonMemNodeCount={}, totalMergeVolume={} "
                "(arena merge copy volume, Init cost driver)",
                referencedNonMemCount, totalMergeVolume);
            HCCL_VM_INFO(
                "Hub probe refs distribution: refs1={}, refs2={}, refs3to4={}, refs5to8={}, "
                "refs9to16={}, refs17to64={}, refs65to256={}, refs257plus={}",
                refBuckets[0], refBuckets[1], refBuckets[2], refBuckets[3], refBuckets[4], refBuckets[5], refBuckets[6],
                refBuckets[7]);
            HCCL_VM_INFO(
                "Hub probe slice distribution: slice0={}, slice1to3={}, slice4to15={}, slice16to63={}, "
                "slice64to255={}, slice256to1023={}, slice1024to4095={}, slice4096plus={}",
                sliceBuckets[0], sliceBuckets[1], sliceBuckets[2], sliceBuckets[3], sliceBuckets[4], sliceBuckets[5],
                sliceBuckets[6], sliceBuckets[7]);
            for (size_t t = 0; t < HUB_PROBE_THRESHOLD_COUNT; ++t) {
                const size_t estSavedEdges
                    = (candFoldedEdges[t] > candHubEdges[t]) ? (candFoldedEdges[t] - candHubEdges[t]) : 0U;
                HCCL_VM_INFO(
                    "Hub probe threshold refs>=2, slice>={}: candidates={}, estFoldedEdges={}, "
                    "estHubEdges={}, estSavedEdges={}, hubRowsAdded={}",
                    hubProbeThresholds[t], candCount[t], candFoldedEdges[t], candHubEdges[t], estSavedEdges,
                    candCount[t]);
            }

            std::sort(
                contributors.begin(), contributors.end(),
                [](const HubProbeContributor& lhs, const HubProbeContributor& rhs) {
                    return lhs.volume > rhs.volume;
                });
            constexpr size_t HUB_PROBE_TOP_COUNT = 10;
            const size_t topCount = std::min(contributors.size(), HUB_PROBE_TOP_COUNT);
            for (size_t rank = 0; rank < topCount; ++rank) {
                const size_t nodeIndex = contributors[rank].nodeIndex;
                const TaskNode* node = context.reachable.nodes[nodeIndex];
                HCCL_VM_INFO(
                    "Hub probe top contributor rank={}: refs={}, memRefs={}, slice={}, volume={}, node={}", rank,
                    refs[nodeIndex], memRefs[nodeIndex], succEnd[nodeIndex] - succBegin[nodeIndex],
                    contributors[rank].volume, node == nullptr ? "null" : node->Describe());
            }
        }

        /**
         * @brief 保证 scratch 容量并维持"调用边界全零"不变量。
         *
         * 行数一致且步长足够时直接复用旧 buffer（不变量保证此刻全零）；
         * 行数变化或步长不足时整块重建并清零（扩容是唯一做全量清零的时机，
         * 一个线程生命周期内最多发生 log 次），hotFlags/targetCols 同步重建。
         */
        void EnsureScratchCapacity(ShardMatrixScratch& scratch, size_t memNodeCount, size_t wordCount)
        {
            if (scratch.rowCount == memNodeCount && scratch.strideWords >= wordCount) {
                return; // 复用：调用边界不变量保证 matrixData 全零、flags/清单已复位
            }
            scratch.strideWords = std::max(scratch.strideWords, wordCount);
            scratch.matrixData.assign(memNodeCount * scratch.strideWords, 0ULL);
            scratch.rowHotFlags.assign(memNodeCount, 0U);
            scratch.targetCols.assign(memNodeCount, INVALID_MEM_INDEX);
            scratch.hotRows.clear();
            scratch.touchedTargetCols.clear();
            scratch.rowCount = memNodeCount;
        }

        /**
         * @brief 复位 scratch 的本次调用痕迹：只清理写热的行与写过的 targetCols 条目。
         *
         * 传播只写过热行的前 wordCount 个 word（SetBit 列号 < targetCount ≤ wordCount*64，
         * OR 循环只写前 wordCount 个 word），因此复位同样只需覆盖前 wordCount 个 word；
         * 步长内超出 wordCount 的 word 自分配起从未被写过，恒为零。
         */
        void ResetScratchState(ShardMatrixScratch& scratch, size_t wordCount)
        {
            for (const uint32_t hotRow : scratch.hotRows) {
                uint64_t* row = scratch.matrixData.data() + static_cast<size_t>(hotRow) * scratch.strideWords;
                std::fill(row, row + wordCount, 0ULL);
                scratch.rowHotFlags[hotRow] = 0U;
            }
            scratch.hotRows.clear();
            for (const uint32_t touched : scratch.touchedTargetCols) {
                scratch.targetCols[touched] = INVALID_MEM_INDEX;
            }
            scratch.touchedTargetCols.clear();
        }

        /**
         * @brief 按目标节点子集构建分片可达闭包（压缩行上传播）。
         *
         * 逆拓扑序做按位 OR 传播：使用 scratch 中 全部压缩行×stride 的连续矩阵，
         * 沿压缩图 CSR 边传播后只保留目标节点的行，得到目标节点之间的可达闭包。
         * 压缩行 = 内存节点 ∪ hub 节点（hub 模式）；折叠的非内存节点（notify/wait、
         * set_flag/wait_flag 等同步节点）不分配行，其传播作用已在压缩图构建时
         * 折叠进压缩边或经 hub 行间接表达，跨卡先后关系不漏判。
         *
         * 热行机制：只有"后继是目标节点"或"后继行非零"的行才会被写成非零，
         * 全零后继行的 OR 是无操作直接跳过；调用结束仅按 hotRows 精确复位，
         * 结果与"全量清零 + 全量传播"逐位一致（冷行读出来即全零）。
         *
         * @param context           输入：全图 BFS/拓扑上下文（含压缩图）。
         * @param targetIndexByNode 输入：目标节点到分片列编号的映射。
         * @param closure           输出：目标节点之间的可达闭包。
         * @param scratch           输入/输出：线程级复用矩阵缓冲区（不变量见头文件）。
         * @return 成功返回 HCCL_SUCCESS，图结构非法返回相应错误码。
         */
        // raw 实验路径的独立传播与 plain 矩阵的 scratch 管理（定义见下，前置声明供分派）。
        HcclResult BuildTargetedReachabilityClosureRaw(
            const ShardBuildContext& context, const std::map<const TaskNode*, size_t>& targetIndexByNode,
            ReachabilityClosure& closure, ShardMatrixScratch& scratch);
        void EnsureLazyScratchCapacity(ShardMatrixScratch& scratch, size_t nodeCount, size_t wordCount);
        void ResetLazyScratchState(ShardMatrixScratch& scratch);

        HcclResult BuildTargetedReachabilityClosure(
            const ShardBuildContext& context, const std::map<const TaskNode*, size_t>& targetIndexByNode,
            ReachabilityClosure& closure, ShardMatrixScratch& scratch, bool plainMatrix)
        {
            ClearShardClosure(closure);
            const size_t targetCount = targetIndexByNode.size();
            if (targetCount == 0U) {
                return HCCL_SUCCESS;
            }
            // raw 实验路径分派：原图 CSR + plain 矩阵传播，与压缩行传播完全独立。
            if (context.rawGraph.active) {
                return BuildTargetedReachabilityClosureRaw(context, targetIndexByNode, closure, scratch);
            }
            const CompressedMemGraph& memGraph = context.memGraph;
            const size_t rowCount = memGraph.rowTopoNodes.size();
            const size_t wordCount = (targetCount + BITS_PER_WORD - 1U) / BITS_PER_WORD;

            // 阶段二矩阵分配策略：plain=按需分配（惰性物化），否则预分配连续矩阵。
            // 两策略传播语义逐位一致，仅行的物理内存分配方式不同。
            if (plainMatrix) {
                EnsureLazyScratchCapacity(scratch, rowCount, wordCount);
            } else {
                EnsureScratchCapacity(scratch, rowCount, wordCount);
            }
            const auto resetScratch = [&scratch, wordCount, plainMatrix]() {
                if (plainMatrix) {
                    ResetLazyScratchState(scratch);
                } else {
                    ResetScratchState(scratch, wordCount);
                }
            };

            // 【核心步骤 1】目标列查找表：压缩行号 -> 分片列号（复用 scratch 中的表，
            // 调用边界不变量保证条目全 INVALID，写过的条目登记到 touchedTargetCols）。
            // 目标节点必为内存节点（BuildClosureForNodes 已校验），hub 行不是目标节点，
            // 其 targetCols 条目恒为 INVALID，传播时不会误置直达位。
            for (const auto& targetItem : targetIndexByNode) {
                const TaskNode* node = targetItem.first;
                size_t nodeIndex = 0;
                if (!GetShardNodeIndex(node, context.reachable, nodeIndex)
                    || nodeIndex >= memGraph.rowIndexByNode.size()) {
                    resetScratch();
                    HCCL_VM_ERROR(
                        "{} This target node is missing its reachability index, node={}",
                        MakeErrorCodeText(ErrorCode::MEMCONFLICT_DAG_INVALID), node->Describe());
                    return HCCL_E_INTERNAL;
                }
                const uint32_t rowIndex = memGraph.rowIndexByNode[nodeIndex];
                if (rowIndex == INVALID_MEM_INDEX || rowIndex >= rowCount) {
                    resetScratch();
                    HCCL_VM_ERROR(
                        "{} This target node is not a row node in the compressed graph, node={}",
                        MakeErrorCodeText(ErrorCode::MEMCONFLICT_DAG_INVALID), node->Describe());
                    return HCCL_E_INTERNAL;
                }
                scratch.targetCols[rowIndex] = static_cast<uint32_t>(targetItem.second);
                scratch.touchedTargetCols.push_back(rowIndex);
            }

            // 【核心步骤 2】传播矩阵行访问（阶段二两态，传播数学完全一致）：
            //   预分配：连续 buffer，行 i 起始于 i*strideWords 直取，前 wordCount 个
            //     word 为本片有效位域；stride 扩容才重建清零，同一 stride 下逐卡复用。
            //   plain：arena 虚拟空间已 reserve（不触物理页，reserve 容量内 resize
            //     不搬地址），父行首写时才把 该行×本片行宽 的零化区域 resize 物化进
            //     arena，偏移登记到 rowArenaOffset；冷行永不物化零成本。
            // 两种策略下 hot ⟺ 行已可读写，热行清单均为调用末精确复位的依据。
            uint64_t* const matrixBase = scratch.matrixData.data();
            const size_t stride = scratch.strideWords;
            const auto ensureParentRow
                = [&scratch, matrixBase, stride, wordCount, plainMatrix](uint32_t rowIndex) -> uint64_t* {
                if (!plainMatrix) {
                    if (scratch.rowHotFlags[rowIndex] == 0U) {
                        scratch.rowHotFlags[rowIndex] = 1U;
                        scratch.hotRows.push_back(rowIndex);
                    }
                    return matrixBase + static_cast<size_t>(rowIndex) * stride;
                }
                if (scratch.rowHotFlags[rowIndex] == 0U) {
                    scratch.rowArenaOffset[rowIndex] = scratch.matrixData.size();
                    scratch.matrixData.resize(scratch.matrixData.size() + wordCount, 0ULL);
                    scratch.rowHotFlags[rowIndex] = 1U;
                    scratch.hotRows.push_back(rowIndex);
                }
                return matrixBase + scratch.rowArenaOffset[rowIndex];
            };
            HCCL_VM_INFO(
                "Shard reachability matrix generated, matrixRowCount={}, matrixColCount={}, "
                "wordCount={}, plainMatrix={}",
                rowCount, targetCount, wordCount, plainMatrix);

            // 【核心步骤 3】逆压缩拓扑序（压缩行号即拓扑序号）单趟迭代传播：
            // m 的行 = 所有压缩后继行的按位 OR ∪ 后继自身（若后继是目标节点）。
            // 后继必为严格后代，压缩行号必更大，倒序遍历保证其行已算好，无递归。
            // 热行机制：全零后继行跳过 OR（无操作等价）；行首次被写非零时登记到 hotRows。
            for (size_t revPos = rowCount; revPos > 0U; --revPos) {
                const size_t rowIndex = revPos - 1U;
                uint64_t* row = nullptr; // 行惰性获取：预分配直取 / plain 首写物化
                const size_t edgeEnd = memGraph.rowSuccOffsets[rowIndex + 1U];
                for (size_t edgePos = memGraph.rowSuccOffsets[rowIndex]; edgePos < edgeEnd; ++edgePos) {
                    const uint32_t succRowIndex = memGraph.rowSuccTargets[edgePos];
                    // 压缩后继本身是目标节点：直达，置位 m 行中该目标节点的列。
                    const uint32_t succCol = scratch.targetCols[succRowIndex];
                    if (succCol != INVALID_MEM_INDEX) {
                        row = ensureParentRow(rowIndex);
                        row[succCol / BITS_PER_WORD] |= (1ULL << (succCol % BITS_PER_WORD));
                    }
                    // 全零后继行的 OR 是无操作：跳过既不改行内容也不物化父行。
                    if (scratch.rowHotFlags[succRowIndex] == 0U) {
                        continue;
                    }
                    row = ensureParentRow(rowIndex);
                    // 后继可达的目标节点 m 也全部可达：按位 OR 合并后继行（64bit/word 位并行）。
                    // plain 下后继行热即已物化，经 arena 偏移直取。
                    const uint64_t* const succRow = plainMatrix ?
                                                        (matrixBase + scratch.rowArenaOffset[succRowIndex]) :
                                                        (matrixBase + static_cast<size_t>(succRowIndex) * stride);
                    for (size_t wordIndex = 0; wordIndex < wordCount; ++wordIndex) {
                        row[wordIndex] |= succRow[wordIndex];
                    }
                }
            }

            // 【核心步骤 4】只保留目标节点的行，得到 目标节点×目标节点 的闭包并建立 nodeId 映射。
            // 冷行按不变量恒为全零，直接按 wordCount 拷贝即与原"清零后传播"的结果一致。
            closure.dataNodeIdByIndex.assign(targetCount, INVALID_NODE_ID);
            closure.matrix.assign(targetCount, BitRow(wordCount, 0));
            for (const auto& targetItem : targetIndexByNode) {
                const TaskNode* node = targetItem.first;
                const size_t targetIndex = targetItem.second;
                size_t nodeIndex = 0;
                if (!GetShardNodeIndex(node, context.reachable, nodeIndex) || targetIndex >= closure.matrix.size()
                    || nodeIndex >= memGraph.rowIndexByNode.size()) {
                    resetScratch();
                    HCCL_VM_ERROR(
                        "{} This target node is missing its reachability index, node={}",
                        MakeErrorCodeText(ErrorCode::MEMCONFLICT_DAG_INVALID), node->Describe());
                    return HCCL_E_INTERNAL;
                }
                const uint32_t rowIndex = memGraph.rowIndexByNode[nodeIndex];
                if (rowIndex == INVALID_MEM_INDEX || rowIndex >= rowCount) {
                    resetScratch();
                    HCCL_VM_ERROR(
                        "{} This target node is not a row node in the compressed graph, node={}",
                        MakeErrorCodeText(ErrorCode::MEMCONFLICT_DAG_INVALID), node->Describe());
                    return HCCL_E_INTERNAL;
                }
                const NodeId nodeId = node->GetNodeId();
                closure.dataIndexByNodeId[nodeId] = targetIndex;
                closure.dataNodeIdByIndex[targetIndex] = nodeId;
                if (!plainMatrix) {
                    // 预分配：冷行按不变量恒为全零，直接按 wordCount 拷贝。
                    const uint64_t* row = matrixBase + static_cast<size_t>(rowIndex) * stride;
                    closure.matrix[targetIndex].assign(row, row + wordCount);
                } else if (scratch.rowHotFlags[rowIndex] != 0U) {
                    // plain：冷目标行从不物化，保持零行（BitRow 已零初始化），逐位一致。
                    const uint64_t* row = matrixBase + scratch.rowArenaOffset[rowIndex];
                    closure.matrix[targetIndex].assign(row, row + wordCount);
                }
            }

            // 精确复位本次写热行与 targetCols 条目，维持"调用边界干净"不变量供下次复用。
            resetScratch();
            return HCCL_SUCCESS;
        }

        /**
         * @brief 保证 plain 矩阵 scratch 容量并维持"调用边界干净"不变量。
         *
         * 行查找表（rowHotFlags/targetCols/rowArenaOffset）只在行数变化时重建一次并
         * 跨卡复用；矩阵 arena 每次调用逻辑清空，但虚拟地址空间一次性 reserve 到
         * 全量 word 数（reserve 只留虚拟空间不触物理页），传播首写行时才 resize
         * 物化该行的零化区域——冷行永不占物理页，物理页高水位不超过单卡热点内存。
         * 与行空间语义无关：压缩行（fold/hub）与全图行（raw）均可使用。
         */
        void EnsureLazyScratchCapacity(ShardMatrixScratch& scratch, size_t nodeCount, size_t wordCount)
        {
            if (scratch.rowCount != nodeCount || scratch.rowArenaOffset.size() != nodeCount) {
                // 首次（或行数变更）：一次性建好 nodeCount 尺寸的行级查找表，复用到线程结束。
                scratch.rowHotFlags.assign(nodeCount, 0U);
                scratch.targetCols.assign(nodeCount, INVALID_MEM_INDEX);
                scratch.rowArenaOffset.assign(nodeCount, ARENA_OFFSET_NONE);
                scratch.hotRows.clear();
                scratch.touchedTargetCols.clear();
                scratch.rowCount = nodeCount;
            }
            // 行宽观察值：跨调用单调不减，供外部观察/测试断言；arena 寻址一律使用
            // 当次调用的 wordCount，不经该字段。
            // arena 逻辑清空（capacity 保留），虚拟空间不足时一次补齐；
            // reserve 后 resize 在容量内扩展，data() 指针全程稳定，新区域按 0 初始化。
            scratch.strideWords = std::max(scratch.strideWords, wordCount);
            scratch.matrixData.clear();
            const size_t fullWords = nodeCount * wordCount;
            if (scratch.matrixData.capacity() < fullWords) {
                scratch.matrixData.reserve(fullWords);
            }
        }

        /**
         * @brief 复位 plain 矩阵 scratch 的本次调用痕迹：按清单精确复位行级查找表。
         *
         * arena 仅逻辑清空——下次调用传播首写行时 resize 会按行重新零初始化所触
         * 区域，语义等价于"全量清零后传播"；全零冷行从不物化，无需任何复位。
         */
        void ResetLazyScratchState(ShardMatrixScratch& scratch)
        {
            scratch.matrixData.clear();
            for (const uint32_t hotRow : scratch.hotRows) {
                scratch.rowHotFlags[hotRow] = 0U;
                scratch.rowArenaOffset[hotRow] = ARENA_OFFSET_NONE;
            }
            scratch.hotRows.clear();
            for (const uint32_t touched : scratch.touchedTargetCols) {
                scratch.targetCols[touched] = INVALID_MEM_INDEX;
            }
            scratch.touchedTargetCols.clear();
        }

        /**
         * @brief 按目标节点子集构建分片可达闭包（raw 实验路径：原图上传播，独立路径）。
         *
         * 逆拓扑序做按位 OR 传播：使用 scratch 中"虚拟预留 + 热行惰性物化"的
         * plain 矩阵，沿原图 CSR 边传播后只保留目标节点的行，得到目标节点之间
         * 的可达闭包。同步节点（notify/wait、set_flag/wait_flag 等）与数据搬运
         * 节点一样参与行传播，语义等同于原图 DAG 可达性，无折叠等价链。
         *
         * 热行机制：只有"后继是目标节点"或"后继行非零"的行才会被物化成非零，
         * 全零后继行的 OR 是无操作直接跳过；冷行永不物化（不占物理页），结果
         * 与"全量清零 + 全量传播"逐位一致（冷行读出来即全零）。
         */
        HcclResult BuildTargetedReachabilityClosureRaw(
            const ShardBuildContext& context, const std::map<const TaskNode*, size_t>& targetIndexByNode,
            ReachabilityClosure& closure, ShardMatrixScratch& scratch)
        {
            ClearShardClosure(closure);
            const size_t targetCount = targetIndexByNode.size();
            if (targetCount == 0U) {
                return HCCL_SUCCESS;
            }
            const RawGraphCsr& graph = context.rawGraph;
            const size_t nodeCount = context.reachable.nodes.size();
            const size_t wordCount = (targetCount + BITS_PER_WORD - 1U) / BITS_PER_WORD;

            EnsureLazyScratchCapacity(scratch, nodeCount, wordCount);

            // 目标列查找表：全图行号 -> 分片列号（复用 scratch 中的表，调用边界不变量
            // 保证条目全 INVALID，写过的条目登记到 touchedTargetCols）。
            for (const auto& targetItem : targetIndexByNode) {
                const TaskNode* node = targetItem.first;
                size_t nodeIndex = 0;
                if (!GetShardNodeIndex(node, context.reachable, nodeIndex) || nodeIndex >= nodeCount) {
                    ResetLazyScratchState(scratch);
                    HCCL_VM_ERROR(
                        "{} This target node is missing its reachability index, node={}",
                        MakeErrorCodeText(ErrorCode::MEMCONFLICT_DAG_INVALID), node->Describe());
                    return HCCL_E_INTERNAL;
                }
                const uint32_t rowIndex = static_cast<uint32_t>(nodeIndex);
                scratch.targetCols[rowIndex] = static_cast<uint32_t>(targetItem.second);
                scratch.touchedTargetCols.push_back(rowIndex);
            }

            // 传播矩阵：arena 虚拟空间已 reserve（不触物理页），data() 在 reserve 容量内
            // 稳定，全程物化不换地址。物化父行：行内首写时把 该行×本片行宽 的零化区域
            // resize 进 arena（只触该行物理页），偏移登记到 rowArenaOffset；后续命中直接
            // 返回行首指针。
            uint64_t* const matrixBase = scratch.matrixData.data();
            const auto ensureParentRow = [&scratch, matrixBase, wordCount](uint32_t rowIndex) -> uint64_t* {
                if (scratch.rowHotFlags[rowIndex] == 0U) {
                    scratch.rowArenaOffset[rowIndex] = scratch.matrixData.size();
                    scratch.matrixData.resize(scratch.matrixData.size() + wordCount, 0ULL);
                    scratch.rowHotFlags[rowIndex] = 1U;
                    scratch.hotRows.push_back(rowIndex);
                }
                return matrixBase + scratch.rowArenaOffset[rowIndex];
            };

            // 逆拓扑序单趟迭代传播：m 的行 = 所有孩子行的按位 OR ∪ 孩子自身（若孩子是
            // 目标节点）。孩子必为严格后代，逆拓扑序遍历保证其行已算好，无递归。
            // 行号通过 拓扑位置->行号 映射数组直取，热路径零 map 查找。
            // 热行机制：全零孩子行跳过 OR（无操作等价），永不物化。
            for (size_t reversePos = graph.topoRowIndexByPos.size(); reversePos > 0U; --reversePos) {
                const uint32_t rowIndex = graph.topoRowIndexByPos[reversePos - 1U];
                uint64_t* row = nullptr; // 父行惰性物化：首写时才触物理页
                const size_t edgeEnd = graph.succOffsets[rowIndex + 1U];
                for (size_t edgePos = graph.succOffsets[rowIndex]; edgePos < edgeEnd; ++edgePos) {
                    const uint32_t succIndex = graph.succTargets[edgePos];
                    // 孩子本身是目标节点：直达，置位 m 行中该目标节点的列。
                    const uint32_t succCol = scratch.targetCols[succIndex];
                    if (succCol != INVALID_MEM_INDEX) {
                        row = ensureParentRow(rowIndex);
                        row[succCol / BITS_PER_WORD] |= (1ULL << (succCol % BITS_PER_WORD));
                    }
                    // 全零孩子行的 OR 是无操作：跳过既不改行内容也不物化父行。
                    if (scratch.rowHotFlags[succIndex] == 0U) {
                        continue;
                    }
                    row = ensureParentRow(rowIndex);
                    // 孩子可达的目标节点 m 也全部可达：按位 OR 合并孩子行（64bit/word 位并行）。
                    const uint64_t* const succRow = matrixBase + scratch.rowArenaOffset[succIndex];
                    for (size_t wordIndex = 0; wordIndex < wordCount; ++wordIndex) {
                        row[wordIndex] |= succRow[wordIndex];
                    }
                }
            }

            // 只保留目标节点的行，得到 目标节点×目标节点 的闭包并建立 nodeId 映射。
            // 冷目标行从不物化，保持零行（BitRow 已零初始化），与"全量清零后传播"逐位一致。
            closure.dataNodeIdByIndex.assign(targetCount, INVALID_NODE_ID);
            closure.matrix.assign(targetCount, BitRow(wordCount, 0));
            for (const auto& targetItem : targetIndexByNode) {
                const TaskNode* node = targetItem.first;
                const size_t targetIndex = targetItem.second;
                size_t nodeIndex = 0;
                if (!GetShardNodeIndex(node, context.reachable, nodeIndex) || targetIndex >= closure.matrix.size()
                    || nodeIndex >= nodeCount) {
                    ResetLazyScratchState(scratch);
                    HCCL_VM_ERROR(
                        "{} This target node is missing its reachability index, node={}",
                        MakeErrorCodeText(ErrorCode::MEMCONFLICT_DAG_INVALID), node->Describe());
                    return HCCL_E_INTERNAL;
                }
                const NodeId nodeId = node->GetNodeId();
                closure.dataIndexByNodeId[nodeId] = targetIndex;
                closure.dataNodeIdByIndex[targetIndex] = nodeId;
                if (scratch.rowHotFlags[nodeIndex] != 0U) {
                    const uint64_t* row = matrixBase + scratch.rowArenaOffset[nodeIndex];
                    closure.matrix[targetIndex].assign(row, row + wordCount);
                }
            }

            // 矩阵物化统计：hotRowCount 为本片物化行数（占全图行数比例即物理页压缩比），
            // arenaWordCount 为 arena 实际占用的 word 数，与全量预留的差值即省下的物理页。
            HCCL_VM_INFO(
                "Shard reachability matrix generated, matrixRowCount={}, matrixColCount={}, "
                "wordCount={}, hotRowCount={}, arenaWordCount={}",
                nodeCount, targetCount, wordCount, scratch.hotRows.size(), scratch.matrixData.size());

            // 精确复位本次物化行与 targetCols 条目，维持"调用边界干净"不变量供下次复用。
            ResetLazyScratchState(scratch);
            return HCCL_SUCCESS;
        }
    } // namespace

    /** @brief 构建器的 pimpl 内部上下文，持有全图 BFS/拓扑结果，Init 后只读。 */
    struct ReachabilityShardBuilder::Impl {
        ShardBuildContext context; // 主上下文（fold 图 / hub 图 / raw 原图 CSR，按有效模式构建）
        ShardBuildContext verifyContext; // verify 模式的对照 fold 图（其余模式空置零开销）
        ReachabilityCompressedMode mode{ReachabilityCompressedMode::AUTO}; // Init 后为 auto 落地后的有效模式
        bool plainMatrix{false}; // 阶段二矩阵分配策略：true=plain 按需分配，false=预分配（默认）
        bool initialized{false};
    };

    ReachabilityShardBuilder::ReachabilityShardBuilder() : impl_(new Impl()) {}

    ReachabilityShardBuilder::~ReachabilityShardBuilder() = default;

    // 接口说明见 task_graph_reachability_shard_v3.h 中的类声明。
    HcclResult ReachabilityShardBuilder::Init(const TaskNode* start)
    {
        impl_->initialized = false;
        bool legacyPlainBundle = false;
        impl_->mode = ResolveEntryMode(legacyPlainBundle);
        // 阶段二矩阵分配策略：独立开关启用，或旧别名 =plain 的捆绑语义（raw+plain）。
        impl_->plainMatrix = IsPlainMatrixEnvEnabled() || legacyPlainBundle;
        const bool probeEnabled = IsHubProbeEnabled();
        // 主上下文：fold 模式构建 fold 图，hub/verify 模式构建 hub 图，raw 模式构建原图
        // CSR，auto 模式透传给上下文构建（BFS 后按节点数落地，见 BuildShardContext）。
        const ReachabilityCompressedMode primaryMode = [this]() {
            switch (impl_->mode) {
                case ReachabilityCompressedMode::FOLD:
                    return ReachabilityCompressedMode::FOLD;
                case ReachabilityCompressedMode::RAW:
                    return ReachabilityCompressedMode::RAW;
                case ReachabilityCompressedMode::AUTO:
                    return ReachabilityCompressedMode::AUTO;
                default:
                    return ReachabilityCompressedMode::HUB;
            }
        }();
        HcclResult ret = BuildShardContext(start, impl_->context, primaryMode, probeEnabled);
        if (ret != HCCL_SUCCESS) {
            return ret;
        }
        // auto 落地为实际模式：后续闭包分派、verify 双跑判定与统计口径全部按有效模式执行。
        if (impl_->mode == ReachabilityCompressedMode::AUTO) {
            impl_->mode = impl_->context.effectiveMode;
        }
        // verify 模式再构建一份 fold 对照图，BuildClosureForNodes 双跑逐位比对。
        if (impl_->mode == ReachabilityCompressedMode::VERIFY) {
            ret = BuildShardContext(start, impl_->verifyContext, ReachabilityCompressedMode::FOLD, probeEnabled);
            if (ret != HCCL_SUCCESS) {
                return ret;
            }
        }
        impl_->initialized = true;
        return HCCL_SUCCESS;
    }

    size_t ReachabilityShardBuilder::GetNodeCount() const
    {
        // 返回实际可达节点数（不含空洞槽），与历史 nodes.size()（map 时代无空洞）语义一致。
        return impl_->initialized ? impl_->context.reachable.nodeCount : 0U;
    }

    HcclResult ReachabilityShardBuilder::BuildClosureForNodes(
        const std::vector<NodeId>& targetNodeIds, ReachabilityClosure& closure) const
    {
        // 无 scratch 重载：每次调用自建一份临时缓冲（建完即弃），行为与历史一致。
        // 按卡逐次调用的大图路径应使用带 scratch 的重载复用矩阵，省掉逐次分配/清零/析构。
        ShardMatrixScratch scratch;
        return BuildClosureForNodes(targetNodeIds, closure, scratch);
    }

    HcclResult ReachabilityShardBuilder::BuildClosureForNodes(
        const std::vector<NodeId>& targetNodeIds, ReachabilityClosure& closure, ShardMatrixScratch& scratch) const
    {
        ClearShardClosure(closure);
        if (!impl_->initialized) {
            HCCL_VM_ERROR(
                "{} Sharded reachability closure builder has not been initialized yet",
                MakeErrorCodeText(ErrorCode::MEMCONFLICT_DAG_INVALID));
            return HCCL_E_PARA;
        }

        // 【核心步骤 1】目标节点按 nodeId 升序去重后顺序编号，保证分片闭包的列顺序确定。
        const std::set<NodeId> targetNodeIdSet(targetNodeIds.begin(), targetNodeIds.end());
        std::map<const TaskNode*, size_t> targetIndexByNode;

        // 【核心步骤 2】逐个校验目标节点：必须在主图可达集合内，且必须是数据搬运任务节点。
        // NodeId 即索引：越界/空槽即"不在主图可达集合"（等价旧 map find 未命中）。
        const ShardTaskNodes& reachable = impl_->context.reachable;
        for (const NodeId nodeId : targetNodeIdSet) {
            const TaskNode* node = (nodeId >= 0 && static_cast<size_t>(nodeId) < reachable.nodes.size()) ?
                                       reachable.nodes[nodeId] :
                                       nullptr;
            if (node == nullptr) {
                HCCL_VM_ERROR(
                    "{} Sharded reachability found one target node outside the main graph, "
                    "targetNodeId={}",
                    MakeErrorCodeText(ErrorCode::MEMCONFLICT_DAG_INVALID), nodeId);
                return HCCL_E_PARA;
            }
            if (impl_->context.dataIndexByNodeId[nodeId] == INVALID_MEM_INDEX) {
                HCCL_VM_ERROR(
                    "{} Sharded reachability only covers data-move task nodes, but one "
                    "target node is not, targetNodeId={}",
                    MakeErrorCodeText(ErrorCode::MEMCONFLICT_DAG_INVALID), nodeId);
                return HCCL_E_PARA;
            }
            const size_t dataIdx = targetIndexByNode.size();
            targetIndexByNode[node] = dataIdx;
        }

        // 【核心步骤 3】复用已构建的全图上下文，生成该目标子集的分片可达闭包
        // （矩阵落在调用方注入的 scratch 上，线程内跨卡复用，结果与临时矩阵逐位一致；
        // 矩阵分配策略 plainMatrix 只影响行的物理分配，不影响逐位结论）。
        // verify 模式：hub（注入 scratch 复用）与 fold（局部 scratch）各跑一遍并逐位比对，
        // 任何不一致都说明 hub 压缩破坏语义，立即报错返回（不放行可疑结果）。
        if (impl_->mode != ReachabilityCompressedMode::VERIFY) {
            return BuildTargetedReachabilityClosure(
                impl_->context, targetIndexByNode, closure, scratch, impl_->plainMatrix);
        }
        HcclResult ret
            = BuildTargetedReachabilityClosure(impl_->context, targetIndexByNode, closure, scratch, impl_->plainMatrix);
        if (ret != HCCL_SUCCESS) {
            return ret;
        }
        ShardMatrixScratch foldScratch;
        ReachabilityClosure foldClosure;
        ret = BuildTargetedReachabilityClosure(
            impl_->verifyContext, targetIndexByNode, foldClosure, foldScratch, impl_->plainMatrix);
        if (ret != HCCL_SUCCESS) {
            return ret;
        }
        if (foldClosure.matrix != closure.matrix || foldClosure.dataIndexByNodeId != closure.dataIndexByNodeId
            || foldClosure.dataNodeIdByIndex != closure.dataNodeIdByIndex) {
            HCCL_VM_ERROR(
                "{} Hub-compressed reachability closure mismatch against the fold baseline, "
                "targetCount={}",
                MakeErrorCodeText(ErrorCode::MEMCONFLICT_DAG_INVALID), targetIndexByNode.size());
            return HCCL_E_INTERNAL;
        }
        return HCCL_SUCCESS;
    }

    HcclResult ReachabilityShardBuilder::PrepareScratch(ShardMatrixScratch& scratch, size_t maxTargetCount) const
    {
        if (!impl_->initialized) {
            HCCL_VM_ERROR(
                "{} Sharded reachability closure builder has not been initialized yet",
                MakeErrorCodeText(ErrorCode::MEMCONFLICT_DAG_INVALID));
            return HCCL_E_PARA;
        }
        if (maxTargetCount == 0U) {
            return HCCL_SUCCESS; // 无目标列无需矩阵，保持空 scratch（边界不变量天然成立）
        }
        const size_t maxWordCount = (maxTargetCount + BITS_PER_WORD - 1U) / BITS_PER_WORD;
        // raw 实验路径：行数 = 全图节点数，plain 矩阵 arena 虚拟预留一次到位（独立路径）。
        if (impl_->mode == ReachabilityCompressedMode::RAW) {
            EnsureLazyScratchCapacity(scratch, impl_->context.reachable.nodes.size(), maxWordCount);
            return HCCL_SUCCESS;
        }
        const size_t rowCount = impl_->context.memGraph.rowTopoNodes.size();
        // 一次性扩到最大宽度：之后各分片（wordCount ≤ maxWordCount）全程复用零重建；
        // plain 矩阵只 reserve 虚拟空间（不触物理页），预分配矩阵一次建齐并清零。
        if (impl_->plainMatrix) {
            EnsureLazyScratchCapacity(scratch, rowCount, maxWordCount);
        } else {
            EnsureScratchCapacity(scratch, rowCount, maxWordCount);
        }
        return HCCL_SUCCESS;
    }

    size_t ReachabilityShardBuilder::GetCompressedRowCount() const
    {
        if (!impl_->initialized) {
            return 0U;
        }
        // raw 实验路径：无压缩行，传播在全图节点上进行，行数 = 全图节点数。
        if (impl_->mode == ReachabilityCompressedMode::RAW) {
            return impl_->context.reachable.nodes.size();
        }
        return impl_->context.memGraph.rowTopoNodes.size();
    }

    size_t ReachabilityShardBuilder::GetCompressedEdgeCount() const
    {
        if (!impl_->initialized) {
            return 0U;
        }
        // raw 实验路径：原图 CSR 边数（无折叠，独立统计口径）。
        if (impl_->mode == ReachabilityCompressedMode::RAW) {
            return impl_->context.rawGraph.succTargets.size();
        }
        return impl_->context.memGraph.rowSuccTargets.size();
    }

    size_t ReachabilityShardBuilder::GetHubRowCount() const
    {
        return impl_->initialized ? impl_->context.memGraph.hubRowCount : 0U;
    }

    ReachabilityCompressedMode ReachabilityShardBuilder::GetCompressedMode() const { return impl_->mode; }

    bool ReachabilityShardBuilder::IsPlainMatrixEnabled() const { return impl_->plainMatrix; }
} // namespace TaskGraphGeneratorV3
} // namespace HcclSim
