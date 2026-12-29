/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// AIV launch host 参数 ABI 镜像与防呆分派 UT（aiv_host_args_abi.h，header-only）。
//
// 背景事故（2026-12-23，1024p alltoallv check-only）：hccl 对 rankSize > 768 走"混合传参"
// （标量 + tablesAddr 单指针），旧桩未识别该形态、按无表 ABI 调用 kernel，tablesAddr 落到 0，
// kernel CalcLoopInfo 解引用空表基址 → 全 rank SIGSEGV（mpirun rc=139）。本 UT 锁死：
//   1. 三种形态镜像结构的字节级布局（大小/偏移/POD 性质）；
//   2. 名称 × 大小的分派矩阵——所有不成对组合必须 kMismatch 显式拒绝，绝不猜布局；
//   3. by-ptr 四段表几何（recvDispls 段偏移 = 3 × rankSize）。
#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>

#include "level2/aiv_host_args_abi.h"

using namespace ops_hccl;

namespace {

// ---------------------------------------------------------------------------
// 1. 字节级布局
// ---------------------------------------------------------------------------

TEST(AivHostArgsAbi, InlineTableSizes)
{
    EXPECT_EQ(sizeof(ExtraArgs), 4u * AIV_STUB_MAX_RANK_SIZE_V * sizeof(uint64_t));
    EXPECT_EQ(sizeof(ExtraArgsLarge), 4u * AIV_STUB_MAX_RANK_SIZE_V_LARGE * sizeof(uint64_t));
    EXPECT_EQ(AIV_STUB_MAX_RANK_SIZE_V, 256u);       // hccl MAX_RANK_SIZE_V
    EXPECT_EQ(AIV_STUB_MAX_RANK_SIZE_V_LARGE, 768u); // hccl MAX_RANK_SIZE_V_LARGE
    EXPECT_EQ(AIV_STUB_MAX_RANK_SIZE_BY_PTR, 1024u); // hccl AIV_ALLTOALLV_MAX_RANK_SIZE
}

TEST(AivHostArgsAbi, ScalarSectionIdenticalAcrossForms)
{
    // 三种带标量段的形态：表/指针必须落在同一偏移（hccl 侧同名 static_assert 的镜像）
    EXPECT_EQ(offsetof(AivExtraKernelArgs, extraArgs), offsetof(AivExtraLargeKernelArgs, extraArgs));
    EXPECT_EQ(offsetof(AivExtraKernelArgs, extraArgs), offsetof(AivByPtrKernelArgs, tablesAddr));
    // by-ptr = 标量段 + 单指针；large = 标量段 + 内联大表
    EXPECT_EQ(sizeof(AivByPtrKernelArgs), sizeof(AivKernelArgs) + sizeof(const void*));
    EXPECT_EQ(sizeof(AivExtraLargeKernelArgs), sizeof(AivKernelArgs) + sizeof(ExtraArgsLarge));
}

TEST(AivHostArgsAbi, MirrorsStayTriviallyCopyable)
{
    // 采集/重放按 POD 整块 memcpy 序列化，任何非平凡成员都会破坏该契约
    EXPECT_TRUE((std::is_trivially_copyable<AivKernelArgs>::value));
    EXPECT_TRUE((std::is_trivially_copyable<AivExtraKernelArgs>::value));
    EXPECT_TRUE((std::is_trivially_copyable<AivExtraLargeKernelArgs>::value));
    EXPECT_TRUE((std::is_trivially_copyable<AivByPtrKernelArgs>::value));
}

// ---------------------------------------------------------------------------
// 2. 分派矩阵
// ---------------------------------------------------------------------------

TEST(AivHostArgsAbi, ClassifyKnownGoodCombinations)
{
    EXPECT_EQ(ClassifyAivHostArgs("aiv_allgather_int32_t", sizeof(AivKernelArgs)), AivHostArgsAbi::kPlain);
    EXPECT_EQ(ClassifyAivHostArgs("aiv_alltoallv_int32_t", sizeof(AivExtraKernelArgs)), AivHostArgsAbi::kInlineExtra);
    EXPECT_EQ(
        ClassifyAivHostArgs("aiv_alltoallv_large_int32_t", sizeof(AivExtraLargeKernelArgs)),
        AivHostArgsAbi::kInlineExtraLarge);
    EXPECT_EQ(
        ClassifyAivHostArgs("aiv_alltoallv_large_by_ptr_int32_t", sizeof(AivByPtrKernelArgs)),
        AivHostArgsAbi::kByPtrTables);
    EXPECT_EQ(
        ClassifyAivHostArgs("aiv_urma_alltoallv_large_by_ptr_half", sizeof(AivByPtrKernelArgs)),
        AivHostArgsAbi::kByPtrTables);
    // 历史 >= 语义：hccl 在内联表尾部追加字段仍可解析公共前缀
    EXPECT_EQ(
        ClassifyAivHostArgs("aiv_alltoallv_int32_t", sizeof(AivExtraKernelArgs) + 8), AivHostArgsAbi::kInlineExtra);
}

TEST(AivHostArgsAbi, ClassifyRejectsIncidentCombination)
{
    // 事故组合：by-ptr 名称 + 无表大小 —— 旧实现按 kPlain 解析并调用，tablesAddr 落到 0 → SIGSEGV
    EXPECT_EQ(
        ClassifyAivHostArgs("aiv_alltoallv_large_by_ptr_int32_t", sizeof(AivKernelArgs)), AivHostArgsAbi::kMismatch);
    EXPECT_EQ(
        ClassifyAivHostArgs("aiv_alltoallv_large_by_ptr_int32_t", sizeof(AivExtraKernelArgs)),
        AivHostArgsAbi::kMismatch);
}

TEST(AivHostArgsAbi, ClassifyRejectsNameSizeDrift)
{
    // large 名称必须配 large 大小；反之 large 大小必须配 large 名称
    EXPECT_EQ(
        ClassifyAivHostArgs("aiv_alltoallv_large_int32_t", sizeof(AivExtraKernelArgs)), AivHostArgsAbi::kMismatch);
    EXPECT_EQ(ClassifyAivHostArgs("aiv_alltoallv_large_int32_t", sizeof(AivKernelArgs)), AivHostArgsAbi::kMismatch);
    EXPECT_EQ(ClassifyAivHostArgs("aiv_alltoallv_int32_t", sizeof(AivExtraLargeKernelArgs)), AivHostArgsAbi::kMismatch);
    // 小于最小标量段：无从解析
    EXPECT_EQ(ClassifyAivHostArgs("aiv_alltoallv_int32_t", sizeof(AivKernelArgs) - 1), AivHostArgsAbi::kMismatch);
}

// ---------------------------------------------------------------------------
// 3. by-ptr 四段表几何与字节级 round-trip
// ---------------------------------------------------------------------------

TEST(AivHostArgsAbi, ByPtrTableSegmentOffsets)
{
    const uint32_t rankSize = 1024;
    EXPECT_EQ(AivByPtrRecvDisplsElemOffset(rankSize), 3u * rankSize);
    // 按 kernel 侧同款构造（tablesBase + rankSize × 段序）验证四段互不重叠且顺序正确：
    // [sendCounts][sendDispls][recvCounts][recvDispls]
    std::vector<uint64_t> tables(4ull * rankSize, 0);
    for (uint32_t i = 0; i < rankSize; ++i) {
        tables[i] = 0x1000 + i;                   // sendCounts
        tables[rankSize + i] = 0x2000 + i;        // sendDispls
        tables[2ull * rankSize + i] = 0x3000 + i; // recvCounts
        tables[3ull * rankSize + i] = 0x4000 + i; // recvDispls
    }
    const uint64_t* sendCounts = tables.data();
    const uint64_t* recvDispls = tables.data() + AivByPtrRecvDisplsElemOffset(rankSize);
    EXPECT_EQ(sendCounts[rankSize - 1], 0x1000 + rankSize - 1);
    EXPECT_EQ(recvDispls[0], 0x4000);
    EXPECT_EQ(recvDispls[rankSize - 1], 0x4000 + rankSize - 1);
}

TEST(AivHostArgsAbi, ByPtrTablesPhysicalRangeChecks)
{
    constexpr uint32_t rankSize = 1024;
    constexpr uint64_t tableBytes = 4ULL * rankSize * sizeof(uint64_t);
    EXPECT_EQ(AivByPtrTablesBytes(rankSize), tableBytes);
    EXPECT_TRUE(IsAivByPtrTablesRangeValid(0, tableBytes, rankSize));
    EXPECT_TRUE(IsAivByPtrTablesRangeValid(64, tableBytes + 64, rankSize));
    EXPECT_FALSE(IsAivByPtrTablesRangeValid(1, tableBytes, rankSize));
    EXPECT_FALSE(IsAivByPtrTablesRangeValid(tableBytes, tableBytes, rankSize));
    EXPECT_FALSE(IsAivByPtrTablesRangeValid(tableBytes + 1, tableBytes, rankSize));
    EXPECT_FALSE(IsAivByPtrTablesRangeValid(0, tableBytes, 0));
}

TEST(AivHostArgsAbi, ByPtrArgsByteRoundTrip)
{
    // 模拟 hccl 打包 → 桩解析：按字节缓冲整块传输后，标量段与 tablesAddr 均须无损还原
    AivByPtrKernelArgs packed{};
    packed.buffersIn = reinterpret_cast<const void*>(0x1122334455667788ull);
    packed.input = 0xa1;
    packed.output = 0xb2;
    packed.rank = 199;
    packed.sendRecvRemoteRank = 0;
    packed.rankSize = 1024;
    packed.len = 65536;
    packed.dataType = 2;
    packed.numBlocks = 64;
    packed.isEnableCounter = true;
    packed.subCommRankLevel = 0;
    packed.level0ChannelNumPerRank = 0;
    packed.tablesAddr = reinterpret_cast<const void*>(0x4001019d2000ull);

    std::vector<uint8_t> wire(sizeof(packed));
    std::memcpy(wire.data(), &packed, sizeof(packed));

    ASSERT_EQ(ClassifyAivHostArgs("aiv_alltoallv_large_by_ptr_int32_t", wire.size()), AivHostArgsAbi::kByPtrTables);
    const auto& parsed = *reinterpret_cast<const AivByPtrKernelArgs*>(wire.data());
    EXPECT_EQ(parsed.buffersIn, packed.buffersIn);
    EXPECT_EQ(parsed.rank, 199u);
    EXPECT_EQ(parsed.rankSize, 1024u);
    EXPECT_EQ(parsed.len, 65536u);
    EXPECT_TRUE(parsed.isEnableCounter);
    EXPECT_EQ(reinterpret_cast<uint64_t>(parsed.tablesAddr), 0x4001019d2000ull);
}

TEST(AivHostArgsAbi, ExtraLargeArgsByteRoundTrip)
{
    // 内联大表形态：512p 场景（256 < rankSize <= 768）表值经字节缓冲无损还原
    AivExtraLargeKernelArgs packed{};
    packed.rankSize = 512;
    for (uint32_t i = 0; i < 512; ++i) {
        packed.extraArgs.sendCounts[i] = 0x5000 + i;
        packed.extraArgs.recvDispls[i] = 0x6000 + i;
    }

    std::vector<uint8_t> wire(sizeof(packed));
    std::memcpy(wire.data(), &packed, sizeof(packed));

    ASSERT_EQ(ClassifyAivHostArgs("aiv_alltoallv_large_int32_t", wire.size()), AivHostArgsAbi::kInlineExtraLarge);
    const auto& parsed = *reinterpret_cast<const AivExtraLargeKernelArgs*>(wire.data());
    EXPECT_EQ(parsed.rankSize, 512u);
    EXPECT_EQ(parsed.extraArgs.sendCounts[511], 0x5000 + 511);
    EXPECT_EQ(parsed.extraArgs.recvDispls[511], 0x6000 + 511);
    EXPECT_EQ(parsed.extraArgs.sendCounts[256], 0x5000 + 256); // 越过旧 256 上限的表段
}

} // namespace
