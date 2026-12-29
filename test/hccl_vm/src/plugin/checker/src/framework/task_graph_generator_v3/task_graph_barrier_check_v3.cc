/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "task_graph_semantic_check_v3.h"

#include <algorithm>
#include <functional>
#include <future>
#include <thread>

#include "sim_log.h"

namespace HcclSim::TaskGraphGeneratorV3 {
namespace {
    using Nodes = std::vector<std::unique_ptr<TaskNode>>;
    constexpr size_t BITS_PER_BATCH = 64;

    struct Boundary {
        NodeId first = INVALID_NODE_ID;
        NodeId last = INVALID_NODE_ID;
    };

    // 只从原始主流队列取边界，图展开得到的内部节点和从流仍参与可达性传播。
    bool CollectBoundaries(const Nodes& nodes, const AllRankNodeQueues& queues, std::vector<Boundary>& bounds)
    {
        for (const auto& [device, streams] : queues) {
            for (const auto& stream : streams) {
                for (NodeId id : stream) {
                    if (id < 0 || static_cast<size_t>(id) >= nodes.size() || !nodes[id]) {
                        return false;
                    }
                    const auto& pos = nodes[id]->GetPosition();
                    const auto type = nodes[id]->GetType();
                    // 排除工具附加的流同步、模型重放边界与 Runtime Event，防止业务侧同步掩盖错误。
                    // RECORD/WAIT 同时被 AICPU Notify 复用，必须用 AsTaskEvent 只排除运行时 Event 节点。
                    if (pos.streamId != pos.mainStreamId || pos.mainStreamId == INVALID_STREAM_ID
                        || type == TaskType::SYNC_STREAM || type == TaskType::MODEL_EXEC_START
                        || type == TaskType::MODEL_EXEC_START_SUB || AsTaskEvent(nodes[id].get()) != nullptr) {
                        continue;
                    }
                    if (pos.rankId >= bounds.size() || pos.deviceId != device) {
                        return false;
                    }
                    auto& bound = bounds[pos.rankId];
                    if (bound.first == INVALID_NODE_ID) {
                        bound.first = id;
                    }
                    bound.last = id;
                }
            }
        }
        for (size_t rank = 0; rank < bounds.size(); ++rank) {
            if (bounds[rank].first == INVALID_NODE_ID) {
                HCCL_VM_ERROR("Barrier missing main stream tasks, rank={}", rank);
                return false;
            }
        }
        return true;
    }

    // 仅做一次拓扑排序，按拓扑序连续存放后继编号，避免每批重复访问 TaskNode 对象。
    struct BarrierDag {
        std::vector<NodeId> order;
        std::vector<size_t> offsets;
        std::vector<NodeId> children;

        bool Build(const Nodes& nodes)
        {
            std::vector<uint32_t> indegree(nodes.size());
            size_t edgeCount = 0;
            for (const auto& node : nodes) {
                if (!node) {
                    return false;
                }
                edgeCount += node->GetChildren().size();
                for (const auto* child : node->GetChildren()) {
                    if (!child || static_cast<size_t>(child->GetNodeId()) >= nodes.size()
                        || nodes[child->GetNodeId()].get() != child) {
                        return false;
                    }
                    ++indegree[child->GetNodeId()];
                }
            }
            children.reserve(edgeCount);
            order.reserve(nodes.size());
            offsets.reserve(nodes.size() + 1);
            for (size_t i = 0; i < nodes.size(); ++i) {
                if (indegree[i] == 0) {
                    order.push_back(static_cast<NodeId>(i));
                }
            }
            for (size_t i = 0; i < order.size(); ++i) {
                offsets.push_back(children.size());
                for (const auto* child : nodes[order[i]]->GetChildren()) {
                    const NodeId id = child->GetNodeId();
                    children.push_back(id);
                    if (--indegree[id] == 0) {
                        order.push_back(id);
                    }
                }
            }
            offsets.push_back(children.size());
            return order.size() == nodes.size();
        }
    };

    bool CheckBatches(const BarrierDag& dag, const std::vector<Boundary>& bounds, size_t worker, size_t workers)
    {
        // 每个线程复用一份每节点 64 位的工作区，位 k 表示本批第 k 个起点可达。
        std::vector<uint64_t> reach(dag.order.size());
        for (size_t base = worker * BITS_PER_BATCH; base < bounds.size(); base += workers * BITS_PER_BATCH) {
            std::fill(reach.begin(), reach.end(), 0);
            const size_t count = std::min(BITS_PER_BATCH, bounds.size() - base);
            for (size_t k = 0; k < count; ++k) {
                reach[bounds[base + k].first] |= uint64_t{1} << k;
            }
            for (size_t i = 0; i < dag.order.size(); ++i) {
                const uint64_t mask = reach[dag.order[i]];
                if (mask == 0) {
                    continue;
                }
                for (size_t j = dag.offsets[i]; j < dag.offsets[i + 1]; ++j) {
                    reach[dag.children[j]] |= mask;
                }
            }
            // 尾批只检查有效位。同一 Rank 的首尾由主流顺序保证。
            const uint64_t expected = UINT64_MAX >> (BITS_PER_BATCH - count);
            for (size_t dst = 0; dst < bounds.size(); ++dst) {
                const uint64_t missing = expected & ~reach[bounds[dst].last];
                if (missing != 0) {
                    const size_t src = base + __builtin_ctzll(missing);
                    HCCL_VM_ERROR(
                        "Barrier unreachable: srcRank={}, firstNode={}, dstRank={}, lastNode={}", src,
                        bounds[src].first, dst, bounds[dst].last);
                    return false;
                }
            }
        }
        return true;
    }
} // namespace

HcclResult CheckBarrierSemantics(const Nodes& nodes, const AllRankNodeQueues& queues, uint32_t rankSize)
{
    if (rankSize == 1) {
        return HCCL_SUCCESS;
    }
    if (rankSize == 0 || queues.size() != rankSize) {
        HCCL_VM_ERROR("Barrier rank count mismatch, expected={}, actual={}", rankSize, queues.size());
        return HCCL_E_PARA;
    }
    std::vector<Boundary> bounds(rankSize);
    BarrierDag dag;
    if (!CollectBoundaries(nodes, queues, bounds) || !dag.Build(nodes)) {
        HCCL_VM_ERROR("Invalid Barrier graph or main stream boundaries, rankSize={}", rankSize);
        return HCCL_E_PARA;
    }

    // 按批次并行，限制额外位图总量；超大图至少允许单线程执行一批。
    constexpr size_t bitmapBudget = 64ULL * 1024 * 1024;
    const size_t batches = (rankSize + BITS_PER_BATCH - 1) / BITS_PER_BATCH;
    const size_t workers = std::max<size_t>(
        1, std::min<size_t>(
               {batches, 8, std::thread::hardware_concurrency(), bitmapBudget / sizeof(uint64_t) / nodes.size()}));
    HCCL_VM_INFO(
        "Barrier reachability: ranks={}, nodes={}, batches={}, workers={}", rankSize, nodes.size(), batches, workers);
    std::vector<std::future<bool>> futures;
    for (size_t i = 1; i < workers; ++i) {
        futures.push_back(std::async(
            std::launch::async | std::launch::deferred, CheckBatches, std::cref(dag), std::cref(bounds), i, workers));
    }
    bool passed = CheckBatches(dag, bounds, 0, workers);
    for (auto& future : futures) {
        passed = future.get() && passed;
    }
    return passed ? HCCL_SUCCESS : HCCL_E_PARA;
}
} // namespace HcclSim::TaskGraphGeneratorV3
