/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "rank_graph_builder_bridge.h"

#include <exception>
#include <new>

#include "hccl_exception.h"
#include "net_layer_config.h"
#include "log.h"
#include "rank_graph_builder.h"

namespace Hccl {
namespace {

    // RankGraph 的实现和分配均位于 hcomm，跨 SO 持有时也必须回到 hcomm 执行析构。
    void DestroyRankGraphImpl(RankGraph* rankGraph) { delete rankGraph; }

    HcclResult AdoptRankGraphImpl(std::unique_ptr<RankGraph> rankGraph, std::shared_ptr<RankGraph>& sharedRankGraph)
    {
        if (rankGraph == nullptr) {
            HCCL_ERROR("[%s] input rankGraph is nullptr.", __func__);
            return HCCL_E_PTR;
        }

        RankGraph* rawRankGraph = rankGraph.release();
        try {
            // shared_ptr 构造失败时会自行调用 deleter，禁止在 catch 中再次释放 rawRankGraph。
            std::shared_ptr<RankGraph> adoptedRankGraph(rawRankGraph, DestroyRankGraphImpl);
            sharedRankGraph = std::move(adoptedRankGraph);
        } catch (const std::bad_alloc& e) {
            HCCL_ERROR("[%s] create shared RankGraph failed: %s", __func__, e.what());
            return HCCL_E_MEMORY;
        }
        return HCCL_SUCCESS;
    }

    HcclResult FillBuildResult(
        RankGraphBuilder& rankGraphBuilder, std::unique_ptr<RankGraph> rankGraph, RankGraphBuildResult& result)
    {
        // 在栈上 builder 析构前转移完整结果，保证 RankGraph、RankTableInfo 与 TopoInfo 来自同一次构建。
        std::unique_ptr<RankTableInfo> rankTableInfo = rankGraphBuilder.GetRankTableInfo();
        std::shared_ptr<TopoInfo> topoInfo = rankGraphBuilder.GetTopoInfo();
        if (rankGraph == nullptr || rankTableInfo == nullptr || topoInfo == nullptr) {
            HCCL_ERROR("[%s] rank graph build result is invalid.", __func__);
            return HCCL_E_INTERNAL;
        }

        CHK_RET(AdoptRankGraphImpl(std::move(rankGraph), result.rankGraph));
        result.rankTableInfo = std::move(*rankTableInfo);
        result.topoInfo = *topoInfo;
        return HCCL_SUCCESS;
    }

    // 默认和显式选层共用一次构造、构图和结果发布，仅策略不同。
    template <typename BuildFunc>
    HcclResult
    RunBuild(const char* funcName, BuildFunc&& buildFunc, RankGraphBuildResult& result, const char* netLayerExpression)
    {
        try {
            CHK_PTR_NULL(netLayerExpression);
            hccl::NetLayerSelection selection;
            // 空串保持默认构图；不读取通信域的其他配置。
            if (netLayerExpression[0] != '\0') {
                CHK_RET(hccl::ReadNetLayerSelection(netLayerExpression, selection));
            }
            RankGraphBuilder::LayerSelector selector;
            if (selection.GetMode() != hccl::NetLayerSelectionMode::DEFAULT) {
                // 按值保存策略，在读取真实候选层后解析，不重新读取环境。
                selector = [selection](u32 available, u32& effective) {
                    return selection.Resolve(available, effective);
                };
            }
            RankGraphBuilder builder(selector);
            return FillBuildResult(builder, buildFunc(builder), result);
        } catch (const HcclException& e) {
            HCCL_ERROR("[%s] failed: %s", funcName, e.what());
            return e.GetErrorCode();
        } catch (const std::bad_alloc& e) {
            HCCL_ERROR("[%s] failed: %s", funcName, e.what());
            return HCCL_E_MEMORY;
        } catch (const std::exception& e) {
            HCCL_ERROR("[%s] failed: %s", funcName, e.what());
            return HCCL_E_INTERNAL;
        } catch (...) {
            HCCL_ERROR("[%s] failed: unknown exception", funcName);
            return HCCL_E_INTERNAL;
        }
    }

    // 三个窄入口分别承接字符串初始化、RootInfoDetect 结果初始化和故障恢复，
    HcclResult BuildFromStringImpl(
        const std::string& rankTable, const std::string& topoPath, RankId myRank, const char* netLayerExpression,
        RankGraphBuildResult& result)
    {
        return RunBuild(
            __func__,
            [&](RankGraphBuilder& rankGraphBuilder) {
                return rankGraphBuilder.Build(rankTable, topoPath, myRank);
            },
            result, netLayerExpression);
    }

    HcclResult BuildFromRankTableImpl(
        const RankTableInfo& rankTable, const std::string& topoPath, RankId myRank, const char* netLayerExpression,
        RankGraphBuildResult& result)
    {
        return RunBuild(
            __func__,
            [&rankTable, &topoPath, myRank](RankGraphBuilder& rankGraphBuilder) {
                return rankGraphBuilder.Build(rankTable, topoPath, myRank);
            },
            result, netLayerExpression);
    }

    HcclResult RecoverBuildImpl(
        const RankTableInfo& rankTable, const TopoInfo& topoInfo, RankId myRank, const char* netLayerExpression,
        RankGraphBuildResult& result)
    {
        return RunBuild(
            __func__,
            [&](RankGraphBuilder& rankGraphBuilder) {
                return rankGraphBuilder.RecoverBuild(rankTable, topoInfo, myRank);
            },
            result, netLayerExpression);
    }

    HcclResult CreateSubGraphImpl(
        const RankGraph& parent, const std::vector<u32>& rankIds, const char* netLayerExpression,
        std::unique_ptr<RankGraph>& result)
    {
        try {
            CHK_PTR_NULL(netLayerExpression);
            if (netLayerExpression[0] == '\0') {
                return parent.CreateSubRankGraph(rankIds, result);
            }
            u32 available = 0;
            for (u32 layer : parent.GetLevels(parent.GetMyRank())) {
                if (layer >= MAX_NET_LAYER) {
                    HCCL_ERROR(
                        "[%s] parent rank[%d] has invalid netLayer[%u], expected less than[%u]", __func__,
                        parent.GetMyRank(), layer, MAX_NET_LAYER);
                    return HCCL_E_PARA;
                }
                available |= 1U << layer;
            }
            const auto& built = parent.GetBuildLayerSelection();
            const u32 allowed = built ? built->selectedLayers : available;
            u32 selected = 0;
            CHK_RET(hccl::NetLayerSelection::ResolveForSubComm(netLayerExpression, allowed, available, selected));
            return parent.CreateSubRankGraph(rankIds, result, selected);
        } catch (const HcclException& e) {
            HCCL_ERROR("[%s] failed: %s", __func__, e.what());
            return e.GetErrorCode();
        } catch (const std::bad_alloc& e) {
            HCCL_ERROR("[%s] allocate subgraph for rank count[%zu] failed: %s", __func__, rankIds.size(), e.what());
            return HCCL_E_MEMORY;
        } catch (...) {
            HCCL_ERROR("[%s] failed to build subgraph", __func__);
            return HCCL_E_INTERNAL;
        }
    }

    // 默认和显式选层共用原注册表，只传递构图所需的选层字段。
    const RankGraphBuilderBridge RANK_GRAPH_BUILDER_BRIDGE = {
        BuildFromStringImpl, BuildFromRankTableImpl, RecoverBuildImpl, AdoptRankGraphImpl, CreateSubGraphImpl,
    };

    // hcomm 装载时向 hccl_v2 发布窄回调接口，legacy 调用方无需链接 RankGraphBuilder 的具体实现。
    struct RankGraphBuilderBridgeRegistrar {
        RankGraphBuilderBridgeRegistrar()
        {
            HcclResult ret = RegisterRankGraphBuilderBridge(
                RANK_GRAPH_BUILDER_BRIDGE, RANK_GRAPH_BUILDER_BRIDGE_VERSION, sizeof(RANK_GRAPH_BUILDER_BRIDGE));
            if (ret != HCCL_SUCCESS) {
                HCCL_ERROR("[%s] register RankGraphBuilder bridge failed, ret[%d].", __func__, static_cast<int>(ret));
            }
        }
    };

    RankGraphBuilderBridgeRegistrar g_rankGraphBuilderBridgeRegistrar;

} // namespace
} // namespace Hccl
