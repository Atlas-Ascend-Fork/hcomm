/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <cstdint>
#include <memory>
#include <numeric>
#include <utility>
#include <vector>
#include <gtest/gtest.h>

#include "aiv_communication_base_v2.h"
#include "aiv_urma_all_gather_mesh_1d.h"
#include "aiv_urma_all_to_all_v_mesh_1d.h"

#if (ASC_DEVKIT_VERSION_NUM >= 90200000) && (HCOMM_VERSION_NUM >= 90200000)
namespace {
using Type = AivSim::AivTaskType;
using Tasks = std::vector<std::shared_ptr<AivSim::AivTask>>;

std::vector<Type> TaskTypes(const Tasks& tasks)
{
    std::vector<Type> types;
    for (const auto& task : tasks) {
        types.push_back(task->GetTaskType());
    }
    return types;
}

class AivUrmaTest : public testing::Test {
protected:
    static constexpr uint64_t INPUT_BASE = 0x100000;
    static constexpr uint64_t BUFFER_BYTES = 0x10000;
    static uint64_t Output(uint32_t rank) { return 0x200000 + rank * BUFFER_BYTES; }

    void Prepare(const std::vector<uint32_t>& ranks, uint32_t rank, uint32_t blocks, uint32_t channels = 1)
    {
        ASSERT_FALSE(ranks.empty());
        const uint32_t rankSize = *std::max_element(ranks.begin(), ranks.end()) + 1;
        executor.Init(rank, blocks, rankSize);
        executor.ClearUbBufferInfosForTest();
        AscendC::block_num = blocks;
        AscendC::block_idx = 0;
        for (uint32_t block = 0; block < blocks; ++block) {
            ASSERT_TRUE(executor.AddUbBuffer({0x1000000 + block * AivSim::AIV_UB_SIZE, AivSim::AIV_UB_SIZE}));
        }
        executor.SetIoBuffer(INPUT_BASE, BUFFER_BYTES, Output(rank), BUFFER_BYTES, 0, 0);
        ASSERT_TRUE(executor.SetUrmaSubCommRanks(ranks));
        AivSim::SimUrmaChannelInfo info{};
        std::vector<uint64_t> addrs(rankSize);
        std::vector<AivSim::SimUrmaOutputView> views(rankSize);
        for (uint32_t peer : ranks) {
            ASSERT_TRUE(executor.SetDeviceId(peer, peer));
            const uint64_t commBase = 0x10000000ULL + peer * AivCommInfoLayout::SIZE_BYTES;
            executor.SetCommBuffer(peer, 0, 0, commBase, AivCommInfoLayout::SIZE_BYTES);
            addrs[peer] = Output(peer);
            views[peer] = {peer, Output(peer), BUFFER_BYTES};
            if (peer == rank) {
                continue;
            }
            info.channelsPerRank[peer] = channels;
            for (uint32_t ch = 0; ch < channels; ++ch) {
                const uint32_t slot = peer * AivSim::AIV_URMA_MAX_CHANNELS_PER_RANK + ch;
                info.channelHandle[slot] = slot + 1;
                info.portNum[slot] = 1;
                ASSERT_NE(executor.RegisterUrmaChannel(slot + 1, peer, ch, 1), 0U);
            }
        }
        ASSERT_TRUE(executor.SetUrmaChannelInfo(info.channelsPerRank, info.channelHandle, info.portNum, rankSize));
        executor.SetUrmaPeerOutputAddrs(std::move(addrs));
        executor.SetUrmaOutputViews(std::move(views));
    }

    void TearDown() override
    {
        EXPECT_FALSE(executor.HasRecordError()) << executor.GetRecordError();
        executor.SetUrmaPeerOutputAddrs({});
        executor.SetUrmaOutputViews({});
        executor.ClearUbBufferInfosForTest();
        executor.Reset();
        AscendC::block_idx = savedIdx;
        AscendC::block_num = savedNum;
    }

    void InitKernel(AivUrmaCommBase& op, uint32_t activeBlocks, uint64_t count, uint32_t level, bool inPlace = false)
    {
        const uint64_t output = Output(executor.GetRankId());
        const uint64_t stride = count * sizeof(int32_t);
        op.Init(
            tagBuffer.data(), inPlace ? output : INPUT_BASE, output, executor.GetRankId(), 0,
            executor.GetUrmaSubCommRankSize(), count, 0, 0, 0, stride, stride, 1, 0, 0, nullptr, nullptr, nullptr, 0,
            false, activeBlocks, level, 0);
    }

    void RunGather(uint32_t activeBlocks, uint64_t count, bool inPlace = false)
    {
        for (const auto& core : executor.GetAivCores()) {
            AscendC::block_idx = core->GetBlockIdx();
            AivUrmaAllGatherMesh1D<int32_t> op;
            InitKernel(op, activeBlocks, count, inPlace ? 0 : 1, inPlace);
            op.Process();
            for (const auto* pipe : {&core->GetScalarPipe(), &core->GetMTE2Pipe(), &core->GetMTE3Pipe()}) {
                ASSERT_FALSE(pipe->empty());
                EXPECT_EQ(pipe->back()->GetTaskType(), Type::SYNC_ALL);
                if (core->GetBlockIdx() >= activeBlocks) {
                    EXPECT_EQ(pipe->size(), 1U);
                }
            }
        }
    }

    // 每段小于 UB 分块大小，按核检查实际写回的切片，0 表示该核不应写回。
    void ExpectLocalCopies(uint64_t offset, const std::vector<uint64_t>& sizes)
    {
        ASSERT_EQ(sizes.size(), executor.GetAivCores().size());
        for (const auto& core : executor.GetAivCores()) {
            const auto size = sizes[core->GetBlockIdx()];
            size_t copies = 0;
            for (const auto& task : core->GetMTE3Pipe()) {
                if (task->GetTaskType() == Type::MEM_COPY) {
                    const auto& dst = static_cast<const AivSim::AivTaskMemCopy&>(*task).GetDst();
                    EXPECT_EQ(dst.GetVirtualAddr(), Output(executor.GetRankId()) + offset);
                    EXPECT_EQ(dst.GetSize(), size);
                    ++copies;
                }
            }
            EXPECT_EQ(copies, size == 0 ? 0U : 1U);
            offset += size;
        }
    }

    AivSim::AivKernelExecutor& executor = AivSim::AivKernelExecutor::GetInstance();
    std::vector<uint8_t> tagBuffer = std::vector<uint8_t>(AivCommInfoLayout::TAG_OFFSET + sizeof(uint32_t));
    const int64_t savedIdx = AscendC::block_idx;
    const int64_t savedNum = AscendC::block_num;
};

TEST_F(AivUrmaTest, NotifyReservesTwoSlotsBeforeSubmission)
{
    ASSERT_NO_FATAL_FAILURE(Prepare({0, 1}, 0, 1));
    AivUrmaCommBase op;
    InitKernel(op, 1, 1, 1);
    ASSERT_EQ(executor.GetUrmaChannels().size(), 1U);
    const auto& channel = executor.GetUrmaChannels().front();
    const uint64_t notify = executor.GetAivCommInfoBuffer(1).addr + AivCommInfoLayout::FLAG1_OFFSET;
    for (uint32_t ordinary : {126U, 127U}) {
        const auto before = channel.submittedSeq;
        for (uint32_t i = 0; i < ordinary; ++i) {
            op.SubmitDataOnBatch(channel.meta.channelHandle, Output(1), INPUT_BASE, 4, false, 0, 0);
        }
        op.SubmitDataOnBatch(channel.meta.channelHandle, Output(1), INPUT_BASE, 4, true, notify, 2);
        EXPECT_EQ(channel.submittedSeq - before, ordinary == 126 ? 0U : 1U);
        EXPECT_EQ(channel.pendingWqeBb, ordinary == 126 ? 128U : 2U);
        op.CommitByBatchHandle();
        op.CommitByBatchHandle(); // 空批不能再次提交
        EXPECT_EQ(channel.submittedSeq - before, ordinary == 126 ? 1U : 2U);
        EXPECT_EQ(channel.pendingWqeBb, 0U);
        EXPECT_TRUE(channel.pendingTasks.empty());
        ASSERT_FALSE(channel.tasks.empty());
        EXPECT_EQ(channel.tasks.back()->GetTaskType(), Type::SEND_FLAG);
    }
}

TEST_F(AivUrmaTest, GatherInPlaceSkipsOwnCopy)
{
    ASSERT_NO_FATAL_FAILURE(Prepare({0, 1, 2, 3}, 0, 3));
    RunGather(3, 100, true);
    ExpectLocalCopies(0, {0, 0, 0});
}

TEST_F(AivUrmaTest, GatherSingleRankCopiesWithoutChannels)
{
    ASSERT_NO_FATAL_FAILURE(Prepare({0}, 0, 1));
    RunGather(1, 3);
    ExpectLocalCopies(0, {12});
    EXPECT_TRUE(executor.GetUrmaChannels().empty());
}

TEST_F(AivUrmaTest, AllToAllVRetainsAddressDrainInEachRound)
{
    std::vector<uint32_t> ranks(AIV_URMA_ALLTOALLV_GROUP_SIZE + 2);
    std::iota(ranks.begin(), ranks.end(), 0U);
    ASSERT_NO_FATAL_FAILURE(Prepare(ranks, 0, 2));
    ExtraArgs args{};
    for (uint32_t peer : ranks) {
        args.sendCounts[peer] = args.recvCounts[peer] = 1 + peer % 2;
        args.sendDispls[peer] = args.recvDispls[peer] = 2 * peer;
    }
    for (const auto& core : executor.GetAivCores()) {
        AscendC::block_idx = core->GetBlockIdx();
        AivUrmaAllToAllVMesh1D<int32_t> op;
        InitKernel(op, 2, 1, 0);
        op.Process(args);
    }
    ExpectLocalCopies(0, {4, 0});
    const std::vector<Type> expected
        = {Type::COMMIT_END, Type::TRANS_VALUE, Type::COMMIT_END, Type::TRANS_VALUE, Type::DRAIN_START,
           Type::COMMIT_END, Type::MEM_COPY,    Type::SEND_FLAG,  Type::DRAIN_START};
    for (const auto& channel : executor.GetUrmaChannels()) {
        EXPECT_EQ(TaskTypes(channel.tasks), expected) << "peer=" << channel.meta.peerRank;
    }
}
} // namespace
#endif
