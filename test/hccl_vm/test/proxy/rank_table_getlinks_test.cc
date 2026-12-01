/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*
 * RankTable::GetLinks / GetCommLinks 同实例约束回归单测。
 *
 * 背景：北向拓扑查询桩曾对 netLayer>0 的 CLOS 层只按 planeId 匹配源/目的，
 * 不校验两者是否属于同一 netInstanceId，导致分属不同 superpod（sp_0 / sp_1）
 * 的 rank 在 layer1 被误连，inter 通道数翻倍并触发下游 notify 越界。
 * 修复对齐 HComm RankGraph::GetPaths 语义：源 rank 所在实例必须包含目的 rank，
 * 否则本层返回空 link（SUCCESS + empty），由上层落到更高层建链。
 *
 * 本测试用真实 2-superpod 16-rank fixture（data/getlinks/ranktable.json + topo.json）
 * 固化以下回归性质，方便后续修改时快速发现行为漂移：
 *   - 跨实例（layer0/layer1）查询返回 SUCCESS 且 link 为空；
 *   - 同实例（同 server / 同 superpod）查询行为不变，link 非空；
 *   - layer2 cluster（所有 rank 同实例）跨 server 仍可建链；
 *   - GetCommLinks 与 GetLinks 结论一致；
 *   - rank/layer 不存在时错误码不变。
 */

#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>
#include <gtest/gtest.h>

#include "level1_proxy_common.h"

#ifndef GETLINKS_TEST_DATA_DIR
#error "GETLINKS_TEST_DATA_DIR must be defined by the build system"
#endif

namespace {

std::string FixturePath(const char* name) { return std::string(GETLINKS_TEST_DATA_DIR) + "/" + name; }

class RankTableGetLinksTest : public testing::Test {
protected:
    void SetUp() override
    {
        // 避免环境里的 RANK_TABLE_FILE / rootinfo 干扰 fixture 加载。
        unsetenv("RANK_TABLE_FILE");
        sim::RankTable::Instance().Reset();
        ASSERT_TRUE(sim::RankTable::Instance().Load(FixturePath("ranktable.json").c_str()));
        ASSERT_TRUE(sim::RankTable::Instance().IsLoaded());
    }

    void TearDown() override
    {
        sim::RankTable::Instance().Reset();
        unsetenv("RANK_TABLE_FILE");
    }

    sim::RankTableQueryStatus
    Links(uint32_t rankId, uint32_t layer, uint32_t src, uint32_t dst, std::vector<sim::RankLinkInfo>& out)
    {
        return sim::RankTable::Instance().GetLinks(rankId, layer, src, dst, out);
    }
};

// ---- 核心修复：跨实例本层不连通，返回 SUCCESS + 空 link ----

TEST_F(RankTableGetLinksTest, CrossInstance_Layer1_ReturnsEmpty)
{
    // rank0(sp_0_idx_0) 与 rank8(sp_1_idx_0) 在 layer1 属不同 CLOS 实例。
    std::vector<sim::RankLinkInfo> links;
    EXPECT_EQ(Links(0, 1, 0, 8, links), sim::RankTableQueryStatus::SUCCESS);
    EXPECT_TRUE(links.empty());

    // 反向同样为空。
    EXPECT_EQ(Links(0, 1, 8, 0, links), sim::RankTableQueryStatus::SUCCESS);
    EXPECT_TRUE(links.empty());

    // 以 rank8 为本 rank 查询，结论一致。
    EXPECT_EQ(Links(8, 1, 8, 0, links), sim::RankTableQueryStatus::SUCCESS);
    EXPECT_TRUE(links.empty());
}

TEST_F(RankTableGetLinksTest, CrossInstance_Layer0_ReturnsEmpty)
{
    // rank0(sp_0_srv_0_idx_0) 与 rank8(sp_1_srv_0_idx_0) 跨 server，layer0 不应连通。
    std::vector<sim::RankLinkInfo> links;
    EXPECT_EQ(Links(0, 0, 0, 8, links), sim::RankTableQueryStatus::SUCCESS);
    EXPECT_TRUE(links.empty());
}

// ---- 回归保护：同实例路径行为不变，link 非空 ----

TEST_F(RankTableGetLinksTest, SameInstance_Layer1_IntraNonEmpty)
{
    // rank0 与 rank7 同属 sp_0_idx_0，intra 建链必须保留。
    std::vector<sim::RankLinkInfo> links;
    EXPECT_EQ(Links(0, 1, 0, 7, links), sim::RankTableQueryStatus::SUCCESS);
    EXPECT_FALSE(links.empty());
}

TEST_F(RankTableGetLinksTest, SameInstance_Layer0_NonEmpty)
{
    // rank0 与 rank1 同 server，layer0 建链必须保留。
    std::vector<sim::RankLinkInfo> links;
    EXPECT_EQ(Links(0, 0, 0, 1, links), sim::RankTableQueryStatus::SUCCESS);
    EXPECT_FALSE(links.empty());
}

TEST_F(RankTableGetLinksTest, Layer2_Cluster_CrossServerNonEmpty)
{
    // layer2 所有 rank 同属 cluster 实例，跨 server 的 inter 链路应在此层建立。
    std::vector<sim::RankLinkInfo> links;
    EXPECT_EQ(Links(0, 2, 0, 8, links), sim::RankTableQueryStatus::SUCCESS);
    EXPECT_FALSE(links.empty());
}

// ---- GetCommLinks 与 GetLinks 结论一致 ----

TEST_F(RankTableGetLinksTest, GetCommLinks_CrossInstance_Layer1_Empty)
{
    std::vector<CommLink> links;
    EXPECT_EQ(sim::RankTable::Instance().GetCommLinks(0, 1, 0, 8, links), sim::RankTableQueryStatus::SUCCESS);
    EXPECT_TRUE(links.empty());
}

TEST_F(RankTableGetLinksTest, GetCommLinks_SameInstance_Layer1_NonEmpty)
{
    std::vector<CommLink> commLinks;
    EXPECT_EQ(sim::RankTable::Instance().GetCommLinks(0, 1, 0, 7, commLinks), sim::RankTableQueryStatus::SUCCESS);
    EXPECT_FALSE(commLinks.empty());

    // 与结构化查询数量一致。
    std::vector<sim::RankLinkInfo> links;
    EXPECT_EQ(Links(0, 1, 0, 7, links), sim::RankTableQueryStatus::SUCCESS);
    EXPECT_EQ(commLinks.size(), links.size());
}

// ---- 错误码保持不变 ----

TEST_F(RankTableGetLinksTest, RankNotFound_ReturnsRankNotFound)
{
    std::vector<sim::RankLinkInfo> links;
    EXPECT_EQ(Links(0, 1, 0, 999, links), sim::RankTableQueryStatus::RANK_NOT_FOUND);
}

TEST_F(RankTableGetLinksTest, LayerNotFound_ReturnsLayerNotFound)
{
    std::vector<sim::RankLinkInfo> links;
    EXPECT_EQ(Links(0, 99, 0, 8, links), sim::RankTableQueryStatus::LAYER_NOT_FOUND);
}

} // namespace
