/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CHECKER_TASK_GRAPH_GENERATOR_V3_AIV_TASK_TRANSFORM_V3_H
#define CHECKER_TASK_GRAPH_GENERATOR_V3_AIV_TASK_TRANSFORM_V3_H

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "../task_graph_generator_v3.h"
#include "storage_manager.h"

namespace HcclSim {
namespace TaskGraphGeneratorV3 {

    struct AivGraphsGenerateInputV3 {
        TaskGraphGeneratorV3* graph{nullptr};
        std::vector<TaskAivGraph*> aivGraphs;
        StorageManager* storage{nullptr};
    };

    // 单个展开阶段的跨图累计统计：用于定位哪个阶段耗时最长、哪个阶段推高峰值内存。
    struct AivStageSummaryV3 {
        uint64_t totalNs{0}; // 跨图累计耗时，并行准备部分会累加各图成本
        uint64_t wallNs{0};  // 墙钟：并行准备区间取并集，再累计串行执行部分
        size_t peakHwmKb{0}; // 各图该阶段结束时 VmHWM 的最大值（KB）
    };

    struct AivGraphGenerateOutputV3 {
        size_t internalNodeCount{0};
        size_t setWaitEdgeCount{0};
        size_t pipeBarrierMergeCount{0};
        size_t syncAllMergeCount{0};
        size_t sendRecvEdgeCount{0};
        size_t taskJsonTotalTaskCount{0};
        size_t dagNodeCountBeforeCpGmMerge{0};
        size_t dagNodeCountAfterCpGmMerge{0};
        size_t cpGmLoopMergeCount{0};
        size_t cpGmMergedIterationCount{0};
        size_t cpGmMergedOriginalNodeCount{0};
        size_t cpGmGeneratedNodeCount{0};
        size_t cpGmInactiveNodeCount{0};
        uint64_t expandNs{0};
        // LoadSnapshot 墙钟：并行文件加载区间取并集（重叠只计一次），再累加各图串行校验/统计耗时；
        // 区别于 stageSummaries[LoadSnapshot].totalNs 的跨图累计耗时。
        uint64_t loadSnapshotWallNs{0};
        // SendFlag/RecvFlag 全局配对（MatchSendRecvFlagEdges）耗时：它跨图执行，
        // 不属于任何单图阶段，单独计时避免与 expandNs 混排。
        uint64_t flagMatchNs{0};
        // 各展开阶段（快照加载/建骨架/URMA 连线/event 配对/合并/收尾）跨图累计统计。
        std::map<std::string, AivStageSummaryV3> stageSummaries;
    };

    HcclResult ExpandAivGraphsV3(const AivGraphsGenerateInputV3& input, AivGraphGenerateOutputV3& output);

} // namespace TaskGraphGeneratorV3
} // namespace HcclSim

#endif // CHECKER_TASK_GRAPH_GENERATOR_V3_AIV_TASK_TRANSFORM_V3_H
