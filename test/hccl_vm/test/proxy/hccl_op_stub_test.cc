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

#include "runtime_state/db_sim_runner_ops.h"

// 用固定的双卡通信域走真实 SetupCommunicator 路径，无需连接 Runner 数据库。
namespace sim::runtime::Db {
template <>
HcclSim::Storage::DbResult<Communicator> GetById<Communicator>(uint64_t id)
{
    HcclSim::Storage::DbResult<Communicator> result;
    auto& member = result.value.emplace();
    member.id = id;
    member.device_id = 1;
    member.rank_id = 0;
    member.rank_size = 2;
    return result;
}
} // namespace sim::runtime::Db

// RecordOpDbInfo has internal linkage. Include the implementation to exercise the
// production function without adding a test-only API to the proxy library.
#include "../../src/proxy/level0/hccl_op_stub.cc"

namespace {
constexpr uint64_t kInputBase = 0x10000;
constexpr uint64_t kOutputBase = 0x20000;
constexpr uint64_t kCclBase = 0x30000;
constexpr uint64_t kAllocationSize = 4096;
constexpr uint64_t kVirtualOffset = 0x100000;
constexpr uint64_t kCommId = 7;

struct RecordState {
    std::vector<uint64_t> lookups;
    sim::operation::OpDetailTab detail{};
    sim::operation::OpMemInfoTab mem{};
    unsigned inserts = 0;
    unsigned cclQueries = 0;
    unsigned cclUpdates = 0;
    bool emptyCcl = false;
    unsigned sends = 0;
    unsigned recvs = 0;
    unsigned batches = 0;
    unsigned barriers = 0;
    HcclResult forwardResult = HCCL_SUCCESS;
    sim::operation::OpContextSnapshot context{};
    unsigned groupDepth = 0;
    bool missingGroupStatus = false;
    HcclResult statusResult = HCCL_SUCCESS;
} state;

HcclResult GetTestHcclBuffer(HcclComm comm, void** buffer, uint64_t* size)
{
    EXPECT_EQ(reinterpret_cast<uint64_t>(comm), kCommId);
    ++state.cclQueries;
    *buffer = state.emptyCcl ? nullptr : reinterpret_cast<void*>(kCclBase);
    *size = state.emptyCcl ? 0 : kAllocationSize;
    return HCCL_SUCCESS;
}

struct BufferCase {
    const char* name;
    uint64_t input;
    uint64_t inputSize;
    uint64_t output;
    uint64_t outputSize;
    uint64_t expectedInput;
    uint64_t expectedOutput;
};

class RecordOpDbInfoTest : public testing::TestWithParam<BufferCase> {
protected:
    void SetUp() override
    {
        state = {};
        savedCommId_ = sim::runtime::g_cur_comm_key;
        sim::runtime::g_cur_comm_key = kCommId;
    }

    void TearDown() override { sim::runtime::g_cur_comm_key = savedCommId_; }

    int Record(const BufferCase& buffers, uint32_t rankSize = 8)
    {
        return RecordOpDbInfo(
            HCCL_CMD_ALLTOALLV, 0, 11, reinterpret_cast<void*>(buffers.input), buffers.inputSize,
            reinterpret_cast<void*>(buffers.output), buffers.outputSize, {1, 2, 3}, 0, rankSize, 0, 0, {4, 5},
            reinterpret_cast<HcclComm>(kCommId));
    }

private:
    uint64_t savedCommId_ = 0;
};
} // namespace

// Replace only the dependencies of RecordOpDbInfo; address lookup models the
// same [base, end) contract as the real virtual-memory mapping.
namespace sim {
uint64_t GetVirPtrByDevPtr(uint64_t address)
{
    state.lookups.push_back(address);
    for (uint64_t base : {kInputBase, kOutputBase, kCclBase}) {
        if (address >= base && address < base + kAllocationSize) {
            return address + kVirtualOffset;
        }
    }
    ADD_FAILURE() << "Address lookup outside a registered allocation: " << address;
    return 0;
}

uint64_t TryGetVirPtrByDevPtr(uint64_t address)
{
    for (uint64_t base : {kInputBase, kOutputBase, kCclBase}) {
        if (address >= base && address < base + kAllocationSize) {
            return address + kVirtualOffset;
        }
    }
    return 0;
}
} // namespace sim

namespace sim::runtime {
thread_local uint64_t g_cur_device_key = 1;
thread_local uint64_t g_cur_comm_key = 0;

aclError GetDeviceByCommRank(uint64_t commId, uint32_t rankId, Device& device)
{
    EXPECT_EQ(commId, kCommId);
    device.id = rankId + 1;
    return ACL_SUCCESS;
}
} // namespace sim::runtime

namespace sim::operation {
// 模拟算子上下文的入栈和恢复，以便从代理入口验证记录次数。
OpContextSnapshot SaveOpContext() { return state.context; }
void RestoreOpContext(const OpContextSnapshot& snapshot) { state.context = snapshot; }
uint32_t& CurrOpDetailId() { return state.context.opDetailId; }
int AssignOpEndSeq(uint32_t id)
{
    EXPECT_EQ(id, state.inserts);
    return 0;
}

} // namespace sim::operation

int graph::RecordOp(sim::operation::OpDetailTab& detail, sim::operation::OpMemInfoTab& mem)
{
    sim::operation::CurrOpDetailId() = ++state.inserts;
    state.detail = detail;
    state.mem = mem;
    return 0;
}

namespace sim::operation {
int UpdateOpMemCclBuffer(uint64_t address, uint64_t size)
{
    ++state.cclUpdates;
    state.mem.cclAddr = address;
    state.mem.cclSize = size;
    return 0;
}

int UpdateOpMemCounterBuffer(uint64_t counterAddr, uint64_t counterSize, uint64_t counterDevAddr)
{
    state.mem.counterAddr = counterAddr;
    state.mem.counterSize = counterSize;
    state.mem.counterDevAddr = counterDevAddr;
    return 0;
}
} // namespace sim::operation

extern "C" HcclResult hrtGetDeviceType(DevType& deviceType)
{
    deviceType = static_cast<DevType>(0);
    return HCCL_SUCCESS;
}

extern "C" bool SimFindHcclCommMember(HcclComm comm, uint64_t* communicatorId)
{
    *communicatorId = reinterpret_cast<uint64_t>(comm);
    return *communicatorId == kCommId;
}

namespace {
const auto kComm = reinterpret_cast<HcclComm>(kCommId);
const auto kStream = reinterpret_cast<aclrtStream>(11);

template <HcclSendRecvType direction>
HcclResult
ForwardPointToPoint(void* buf, uint64_t count, HcclDataType type, uint32_t peer, HcclComm comm, aclrtStream stream)
{
    EXPECT_EQ(reinterpret_cast<uint64_t>(buf), direction == HCCL_SEND ? kInputBase : kOutputBase);
    EXPECT_EQ(count, 8u);
    EXPECT_EQ(type, HCCL_DATA_TYPE_FP32);
    EXPECT_EQ(peer, 1u);
    EXPECT_EQ(comm, kComm);
    EXPECT_EQ(stream, kStream);
    ++(direction == HCCL_SEND ? state.sends : state.recvs);
    return state.forwardResult;
}

HcclResult ForwardBatch(HcclSendRecvItem* items, uint32_t count, HcclComm comm, aclrtStream stream)
{
    EXPECT_NE(items, nullptr);
    EXPECT_EQ(count, 2u);
    EXPECT_EQ(comm, kComm);
    EXPECT_EQ(stream, kStream);
    ++state.batches;
    return HCCL_SUCCESS;
}
} // namespace

extern "C" void* __real_dlsym(void* handle, const char* name);
extern "C" void* __wrap_dlsym(void* handle, const char* name)
{
    if (std::strcmp(name, "HcclBarrier") == 0) {
        return reinterpret_cast<void*>(+[](HcclComm comm, aclrtStream stream) {
            // 真实下发期间，通知任务必须能取得本轮 Barrier 的算子和通信域身份。
            EXPECT_EQ(comm, kComm);
            EXPECT_EQ(stream, kStream);
            EXPECT_EQ(sim::runtime::g_cur_comm_key, kCommId);
            EXPECT_EQ(sim::operation::CurrOpDetailId(), state.barriers + 1);
            ++state.barriers;
            return state.forwardResult;
        });
    }
    if (std::strcmp(name, "HcclSend") == 0) {
        return reinterpret_cast<void*>(&ForwardPointToPoint<HCCL_SEND>);
    }
    if (std::strcmp(name, "HcclRecv") == 0) {
        return reinterpret_cast<void*>(&ForwardPointToPoint<HCCL_RECV>);
    }
    if (std::strcmp(name, "HcclBatchSendRecv") == 0) {
        return reinterpret_cast<void*>(&ForwardBatch);
    }
    if (std::strcmp(name, "HcclGroupStatusGet") == 0) {
        if (state.missingGroupStatus) {
            return nullptr;
        }
        return reinterpret_cast<void*>(+[](bool* enabled) {
            *enabled = state.groupDepth > 0;
            return state.statusResult;
        });
    }
    if (std::strcmp(name, "HcclGetHcclBuffer") == 0) {
        return reinterpret_cast<void*>(&GetTestHcclBuffer);
    }
    return __real_dlsym(handle, name);
}

TEST(BarrierTest, RecordsEachRoundWithoutUserBuffers)
{
    state = {};
    const auto previousComm = sim::runtime::g_cur_comm_key;
    state.context.opDetailId = 17;
    // 连续两轮分别覆盖有、无 CCL 缓冲区的通信域。
    for (bool empty : {false, true}) {
        state.emptyCcl = empty;
        ASSERT_EQ(HcclBarrier(kComm, kStream), HCCL_SUCCESS);
        EXPECT_EQ(state.detail.opDetail, BuildOpDetailsV1(0, HCCL_DATA_TYPE_FP32, 0, 0, HCCL_CMD_BARRIER));
        EXPECT_EQ(state.detail.streamId, 11u);
        EXPECT_EQ(state.detail.commId, kCommId);
        EXPECT_EQ(state.detail.rankId, 0u);
        EXPECT_EQ(state.detail.rankSize, 2u);
        EXPECT_EQ(state.mem.inputAddr, 0u);
        EXPECT_EQ(state.mem.outputAddr, 0u);
        EXPECT_EQ(state.mem.inputSize, 0u);
        EXPECT_EQ(state.mem.outputSize, 0u);
        EXPECT_EQ(state.mem.cclSize, empty ? 0u : kAllocationSize);
        EXPECT_EQ(sim::operation::CurrOpDetailId(), 17u);
        EXPECT_EQ(sim::runtime::g_cur_comm_key, previousComm);
    }
    EXPECT_EQ(state.inserts, 2u);
    EXPECT_EQ(state.barriers, 2u);
}

TEST(BarrierTest, RejectsNullArgumentsBeforeRecording)
{
    state = {};
    EXPECT_EQ(HcclBarrier(nullptr, kStream), HCCL_E_PTR);
    EXPECT_EQ(HcclBarrier(kComm, nullptr), HCCL_E_PTR);
    EXPECT_EQ(state.inserts, 0u);
    EXPECT_EQ(state.barriers, 0u);
}

TEST(BarrierTest, RestoresContextOnDispatchFailure)
{
    state = {};
    state.forwardResult = HCCL_E_INTERNAL;
    EXPECT_EQ(HcclBarrier(kComm, kStream), HCCL_E_INTERNAL);
    EXPECT_EQ(state.barriers, 1u);
    EXPECT_EQ(sim::operation::CurrOpDetailId(), 0u);
}

class GroupedSendRecvTest : public testing::Test {
protected:
    void SetUp() override { state = {}; }

    HcclResult Send()
    {
        return HcclSend(reinterpret_cast<void*>(kInputBase), 8, HCCL_DATA_TYPE_FP32, 1, kComm, kStream);
    }

    HcclResult Recv()
    {
        return HcclRecv(reinterpret_cast<void*>(kOutputBase), 8, HCCL_DATA_TYPE_FP32, 1, kComm, kStream);
    }

    void CheckOrdinarySendRecv()
    {
        const auto before = state.inserts;
        ASSERT_EQ(Send(), HCCL_SUCCESS);
        ASSERT_EQ(state.inserts, before + 1);
        EXPECT_EQ(state.detail.opDetail, BuildOpDetailsV1(8, HCCL_DATA_TYPE_FP32, 0, 0, HCCL_CMD_SEND));
        EXPECT_EQ(state.detail.dstRank, 1u);
        ASSERT_EQ(Recv(), HCCL_SUCCESS);
        ASSERT_EQ(state.inserts, before + 2);
        EXPECT_EQ(state.detail.opDetail, BuildOpDetailsV1(8, HCCL_DATA_TYPE_FP32, 0, 0, HCCL_CMD_RECEIVE));
        EXPECT_EQ(state.detail.srcRank, 1u);
    }
};

TEST_F(GroupedSendRecvTest, UsesCurrentGroupStatusUntilOutermostEnd)
{
    // 模拟三层嵌套，内层 GroupEnd 返回后仍处于 Group 中。
    for (unsigned depth : {0u, 1u, 2u, 3u, 2u, 1u, 0u}) {
        state.groupDepth = depth;
        EXPECT_EQ(IsGroupEnabled(), depth > 0);
    }
}

TEST_F(GroupedSendRecvTest, KeepsRecordingWithoutGroupStatusSymbol)
{
    // 函数地址首次解析后会静态缓存，在独立进程内模拟旧版 HCOMM 缺少接口。
    testing::FLAGS_gtest_death_test_style = "threadsafe";
    ASSERT_EXIT(
        {
            state.missingGroupStatus = true;
            CheckOrdinarySendRecv();
            std::_Exit(HasFailure() || state.sends != 1 || state.recvs != 1 ? 1 : 0);
        },
        testing::ExitedWithCode(0), "");
}

TEST_F(GroupedSendRecvTest, RecordsOnlyBatchAfterOutermostEnd)
{
    // 三层嵌套中发送，退出两层后接收，两个接口均只透传。
    state.groupDepth = 3;
    ASSERT_EQ(Send(), HCCL_SUCCESS);
    state.groupDepth = 1;
    ASSERT_EQ(Recv(), HCCL_SUCCESS);
    EXPECT_EQ(state.sends, 1u);
    EXPECT_EQ(state.recvs, 1u);
    EXPECT_EQ(state.inserts, 0u);
    EXPECT_EQ(state.cclQueries, 0u);
    EXPECT_TRUE(state.lookups.empty());

    // 模拟最外层 GroupEnd 下发一批任务，检查两项的方向和虚拟地址。
    state.groupDepth = 0;
    HcclSendRecvItem items[]
        = {{HCCL_SEND, reinterpret_cast<void*>(kInputBase), 8, HCCL_DATA_TYPE_FP32, 1},
           {HCCL_RECV, reinterpret_cast<void*>(kOutputBase), 8, HCCL_DATA_TYPE_FP32, 1}};
    ASSERT_EQ(HcclBatchSendRecv(items, 2, kComm, kStream), HCCL_SUCCESS);
    EXPECT_EQ(state.batches, 1u);
    ASSERT_EQ(state.inserts, 1u);
    EXPECT_EQ(state.detail.opDetail, BuildOpDetailsV1(0, HCCL_DATA_TYPE_INT8, 0, 0, HCCL_CMD_BATCH_SEND_RECV));
    sim::operation::BatchSendRecvItemRecord records[2]{};
    ASSERT_EQ(state.detail.opExtInfo.size(), sizeof(records));
    std::memcpy(records, state.detail.opExtInfo.data(), sizeof(records));
    EXPECT_EQ(records[0].direction, HCCL_SEND);
    EXPECT_EQ(records[0].address, kInputBase + kVirtualOffset);
    EXPECT_EQ(records[1].direction, HCCL_RECV);
    EXPECT_EQ(records[1].address, kOutputBase + kVirtualOffset);
    CheckOrdinarySendRecv();
    EXPECT_EQ(state.sends, 2u);
    EXPECT_EQ(state.recvs, 2u);
}

TEST_F(GroupedSendRecvTest, PropagatesEnqueueErrorsWithoutRecording)
{
    state.groupDepth = 1;
    state.forwardResult = HCCL_E_PARA;
    EXPECT_EQ(Send(), HCCL_E_PARA);
    EXPECT_EQ(Recv(), HCCL_E_PARA);
    EXPECT_EQ(state.sends, 1u);
    EXPECT_EQ(state.recvs, 1u);
    EXPECT_EQ(state.inserts, 0u);
}

TEST_F(GroupedSendRecvTest, KeepsRecordingWhenStatusQueryFails)
{
    // 即使出参为 true，查询返回失败时也不能跳过算子记录。
    state.groupDepth = 1;
    state.statusResult = HCCL_E_INTERNAL;
    CheckOrdinarySendRecv();
    EXPECT_EQ(state.sends, 1u);
    EXPECT_EQ(state.recvs, 1u);
}

TEST_P(RecordOpDbInfoTest, RecordsBufferLayoutAndStillUpdatesCcl)
{
    const auto& buffers = GetParam();
    ASSERT_EQ(Record(buffers), 0);
    ASSERT_EQ(state.inserts, 1u);
    EXPECT_EQ(state.mem.inputAddr, buffers.expectedInput);
    EXPECT_EQ(state.mem.inputSize, buffers.inputSize);
    EXPECT_EQ(state.mem.outputAddr, buffers.expectedOutput);
    EXPECT_EQ(state.mem.outputSize, buffers.outputSize);
    EXPECT_EQ(state.detail.commId, kCommId);
    EXPECT_EQ(state.detail.streamId, 11u);
    EXPECT_EQ(state.detail.rankSize, 8u);
    EXPECT_EQ(state.detail.opDetail, (std::vector<uint8_t>{1, 2, 3}));
    EXPECT_EQ(state.detail.opExtInfo, (std::vector<uint8_t>{4, 5}));

    std::vector<uint64_t> expectedLookups;
    if (buffers.expectedInput != 0) {
        expectedLookups.push_back(buffers.input);
    }
    if (buffers.expectedOutput != 0) {
        expectedLookups.push_back(buffers.output);
    }
    expectedLookups.push_back(kCclBase);
    EXPECT_EQ(state.lookups, expectedLookups);
    EXPECT_EQ(state.cclQueries, 1u);
    EXPECT_EQ(state.cclUpdates, 1u);
    EXPECT_EQ(state.mem.cclAddr, kCclBase + kVirtualOffset);
    EXPECT_EQ(state.mem.cclSize, kAllocationSize);
}

INSTANTIATE_TEST_SUITE_P(
    BufferLayouts, RecordOpDbInfoTest,
    testing::Values(
        BufferCase{"BothZeroAtAllocationEnd", kInputBase + kAllocationSize, 0, kOutputBase + kAllocationSize, 0, 0, 0},
        BufferCase{
            "ZeroInputAtAllocationEnd", kInputBase + kAllocationSize, 0, kOutputBase + 32, 64, 0,
            kOutputBase + 32 + kVirtualOffset},
        BufferCase{
            "ZeroOutputAtAllocationEnd", kInputBase + 16, 64, kOutputBase + kAllocationSize, 0,
            kInputBase + 16 + kVirtualOffset, 0},
        BufferCase{
            "BothNonzero", kInputBase + 16, 64, kOutputBase + 32, 128, kInputBase + 16 + kVirtualOffset,
            kOutputBase + 32 + kVirtualOffset},
        BufferCase{"ZeroSizeMappedPointers", kInputBase, 0, kOutputBase, 0, 0, 0},
        BufferCase{"BothNull", 0, 0, 0, 0, 0, 0},
        BufferCase{"NullInputWithNonzeroSize", 0, 64, kOutputBase, 64, 0, kOutputBase + kVirtualOffset},
        BufferCase{"NullOutputWithNonzeroSize", kInputBase, 64, 0, 64, kInputBase + kVirtualOffset, 0},
        BufferCase{
            "InPlaceNonzero", kInputBase, 64, kInputBase, 64, kInputBase + kVirtualOffset,
            kInputBase + kVirtualOffset}),
    [](const testing::TestParamInfo<BufferCase>& info) {
        return info.param.name;
    });

TEST_F(RecordOpDbInfoTest, SingleRankStillAcceptsEmptyCclBuffer)
{
    state.emptyCcl = true;
    const BufferCase buffers{"Zero", kInputBase + kAllocationSize, 0, kOutputBase + kAllocationSize, 0, 0, 0};
    ASSERT_EQ(Record(buffers, 1), 0);
    EXPECT_EQ(state.inserts, 1u);
    EXPECT_TRUE(state.lookups.empty());
    EXPECT_EQ(state.mem.inputAddr, 0u);
    EXPECT_EQ(state.mem.outputAddr, 0u);
    EXPECT_EQ(state.cclQueries, 1u);
    EXPECT_EQ(state.cclUpdates, 0u);
}
