/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <memory>
#include <vector>

#include "ai_core_stub.h"
#include "aiv_mode_stub_base.h"
#include "aiv_task.h"
#include "aiv_task_json.h"
#include "aiv_snapshot_binary_format_v3.h"
#include "ascendc_base_stub.h"
#include "t_pipe.h"

namespace AivSim {
extern nlohmann::json SerializeTaskBase(const AivTask& task);
extern nlohmann::json
SerializeTaskByDynamicType(const AivKernelExecutor& executor, const std::shared_ptr<AivTask>& task);
extern nlohmann::json
SerializeTaskArray(const AivKernelExecutor& executor, const std::vector<std::shared_ptr<AivTask>>& tasks);
extern nlohmann::json SerializeCore(const AivKernelExecutor& executor, const AivCore& core);
extern nlohmann::json SerializeDataSlice(const AivKernelExecutor& executor, const AivDataSlice& slice);
extern nlohmann::json SerializeOpParam(const AivOpParam& opParam);
extern std::string SerializeKernelName(const AivOpParam& opParam);
extern uint64_t ResolveBufferSize(const AivKernelExecutor& executor, bool useCclBuffer);
extern bool ResolveExecutorJsonFilePath(const AivKernelExecutor& executor, uint32_t launchIndex, std::string& filePath);
extern bool WriteJsonAtomically(const nlohmann::json& content, const std::string& filePath);
} // namespace AivSim

using namespace AivSim;
using json = nlohmann::json;
namespace fs = std::filesystem;

static AivOpParam MakeOpParam(const char* kernelName = "test_kernel")
{
    AivOpParam opParam{};
    opParam.dataType = 1;
    opParam.len = 1024;
    opParam.reduceOp = 0;
    opParam.root = 0;
    opParam.sliceId = 1;
    opParam.inputStride = 64;
    opParam.outputStride = 128;
    if (kernelName != nullptr) {
        std::strncpy(opParam.kernelName, kernelName, AIV_OP_KERNEL_NAME_MAX_LEN - 1);
    }
    return opParam;
}

static void InitBasicExecutor(uint32_t rankId = 0)
{
    auto& executor = AivKernelExecutor::GetInstance();
    executor.ClearUbBufferInfosForTest();
    executor.Reset();
    executor.Init(rankId, 2, 4);
    ASSERT_TRUE(executor.SetCommIdentity(123, "test/comm"));
    ASSERT_TRUE(executor.SetDeviceId(0, 10));
    ASSERT_TRUE(executor.SetDeviceId(1, 11));
    ASSERT_TRUE(executor.SetDeviceId(2, 12));
    ASSERT_TRUE(executor.SetDeviceId(3, 13));

    auto opParam = MakeOpParam();
    executor.SetCurOp(opParam);

    executor.SetIoBuffer(0x1000, 0x100, 0x2000, 0x200, 0x10000, 0x20000);
    executor.SetCommBuffer(0, 0x3000, 0x400, 0x5000, 0x100);
    executor.SetCommBuffer(1, 0x3100, 0x410, 0x5100, 0x110);
}

class AivTaskJsonTest : public testing::Test {
protected:
    void SetUp() override { InitBasicExecutor(); }

    void TearDown() override
    {
        auto& executor = AivKernelExecutor::GetInstance();
        // URMA output 视图不随 Reset 清理（只在换通信域时清），用例间必须显式复位，
        // 否则上一个用例的视图会串进下一个用例的地址解析。
        executor.SetUrmaOutputViews({});
        executor.ClearUbBufferInfosForTest();
        executor.Reset();
    }
};

TEST_F(AivTaskJsonTest, ResetPreservesHardwareUbBufferInfoAcrossOperators)
{
    auto& executor = AivKernelExecutor::GetInstance();
    ASSERT_TRUE(executor.AddUbBuffer({0x900000, AIV_UB_SIZE}));

    executor.Reset();
    ASSERT_EQ(executor.GetUbBufferInfos().size(), 1U);
    EXPECT_EQ(executor.GetUbBuffer(0).addr, 0x900000U);

    executor.Init(0, 2, 4);
    ASSERT_EQ(executor.GetUbBufferInfos().size(), 1U);
    EXPECT_EQ(executor.GetUbBuffer(0).size, AIV_UB_SIZE);
}

TEST_F(AivTaskJsonTest, ResetPreservesCommunicationDomainStateUntilCommIdChanges)
{
    auto& executor = AivKernelExecutor::GetInstance();
    ASSERT_EQ(executor.GetCommId(), 123U);
    ASSERT_EQ(executor.GetCommName(), "test/comm");
    ASSERT_EQ(executor.GetDeviceId(0), 10U);

    executor.Reset();
    EXPECT_EQ(executor.GetCommId(), 123U);
    EXPECT_EQ(executor.GetCommName(), "test/comm");
    EXPECT_EQ(executor.GetDeviceId(0), 10U);

    executor.Init(0, 2, 4);
    ASSERT_TRUE(executor.SetCommIdentity(123, "test/comm"));
    EXPECT_EQ(executor.GetDeviceId(0), 10U);

    ASSERT_TRUE(executor.SetCommIdentity(456, "other/comm"));
    EXPECT_EQ(executor.GetCommId(), 456U);
    EXPECT_EQ(executor.GetCommName(), "other/comm");
    EXPECT_EQ(executor.GetDeviceId(0), UINT32_MAX);
}

TEST_F(AivTaskJsonTest, ResolveGlobalDataSliceResolvesCurrentCoreUbAddress)
{
    auto& executor = AivKernelExecutor::GetInstance();
    ASSERT_TRUE(executor.AddUbBuffer({0xA00000, AIV_UB_SIZE}));

    RankId rank = UINT32_MAX;
    AivDataSlice slice = executor.ResolveGlobalDataSlice(0xA00120, 0x80, &rank, 0);
    EXPECT_EQ(rank, executor.GetRankId());
    EXPECT_EQ(slice.GetType(), AivBufferType::UB);
    EXPECT_EQ(slice.GetOffset(), 0x120U);
    EXPECT_EQ(slice.GetSize(), 0x80U);

    rank = UINT32_MAX;
    slice = executor.ResolveGlobalDataSlice(0xA00000 + AIV_UB_SIZE - 0x20, 0x40, &rank, 0);
    EXPECT_EQ(rank, UINT32_MAX);
    EXPECT_EQ(slice.GetSize(), 0U);

    rank = UINT32_MAX;
    slice = executor.ResolveGlobalDataSlice(0xA00120, 0x80, &rank, 1);
    EXPECT_EQ(rank, UINT32_MAX);
    EXPECT_EQ(slice.GetSize(), 0U);
}

TEST_F(AivTaskJsonTest, TPipeAllocatesNonOverlappingUnifiedVirtualAddresses)
{
    auto& executor = AivKernelExecutor::GetInstance();
    ASSERT_TRUE(executor.AddUbBuffer({0xC00000, AIV_UB_SIZE}));

    AscendC::block_idx = 0;
    AscendC::TPipe pipe;
    AscendC::TQueBind<AscendC::TPosition::VECIN, AscendC::TPosition::VECOUT, 1> firstQueue;
    AscendC::TQueBind<AscendC::TPosition::VECIN, AscendC::TPosition::VECOUT, 1> secondQueue;

    ASSERT_TRUE(pipe.InitBuffer(firstQueue, 1, 64));
    ASSERT_TRUE(pipe.InitBuffer(secondQueue, 2, 128));
    EXPECT_EQ(firstQueue.AllocTensor<uint8_t>().GetPhyAddr(), 0xC00000U);
    EXPECT_EQ(secondQueue.AllocTensor<uint8_t>().GetPhyAddr(), 0xC00040U);
}

// ========== SerializeKernelName ==========

TEST_F(AivTaskJsonTest, SerializeKernelName_Normal)
{
    auto opParam = MakeOpParam("hello_kernel");
    EXPECT_EQ(SerializeKernelName(opParam), "hello_kernel");
}

TEST_F(AivTaskJsonTest, SerializeKernelName_Empty)
{
    auto opParam = MakeOpParam("");
    EXPECT_EQ(SerializeKernelName(opParam), "");
}

TEST_F(AivTaskJsonTest, SerializeKernelName_Partial)
{
    auto opParam = MakeOpParam();
    opParam.kernelName[0] = 'a';
    opParam.kernelName[1] = 'b';
    opParam.kernelName[2] = '\0';
    opParam.kernelName[3] = 'c';
    EXPECT_EQ(SerializeKernelName(opParam), "ab");
}

// ========== SerializeOpParam ==========

TEST_F(AivTaskJsonTest, SerializeOpParam_AllFields)
{
    auto opParam = MakeOpParam("my_kernel");
    json j = SerializeOpParam(opParam);
    EXPECT_EQ(j["dataType"], 1);
    EXPECT_EQ(j["len"], 1024);
    EXPECT_EQ(j["reduceOp"], 0);
    EXPECT_EQ(j["root"], 0);
    EXPECT_EQ(j["sliceId"], 1);
    EXPECT_EQ(j["inputStride"], 64);
    EXPECT_EQ(j["outputStride"], 128);
    EXPECT_EQ(j["kernelName"], "my_kernel");
}

// ========== SerializeDataSlice ==========

TEST_F(AivTaskJsonTest, SerializeDataSlice_Input)
{
    AivDataSlice slice(AivBufferType::INPUT, 10, 0x10, 0x1010, 0x80);
    json j = SerializeDataSlice(AivKernelExecutor::GetInstance(), slice);
    EXPECT_EQ(j["bufferType"], 0);
    EXPECT_EQ(j["bufferTypeName"], "INPUT");
    EXPECT_EQ(j["deviceId"], 10);
    EXPECT_EQ(j["offset"], 0x10010);
    EXPECT_EQ(j["virtualAddr"], 0x1010);
    EXPECT_EQ(j["size"], 0x80);
}

TEST_F(AivTaskJsonTest, SerializeDataSlice_Output)
{
    AivDataSlice slice(AivBufferType::OUTPUT, 10, 0x20, 0x2020, 0x100);
    json j = SerializeDataSlice(AivKernelExecutor::GetInstance(), slice);
    EXPECT_EQ(j["bufferTypeName"], "OUTPUT");
    EXPECT_EQ(j["offset"], 0x20020);
    EXPECT_EQ(j["virtualAddr"], 0x2020);
    EXPECT_EQ(j["size"], 0x100);
}

TEST_F(AivTaskJsonTest, SerializeDataSlice_Ccl)
{
    AivDataSlice slice(AivBufferType::CCL, 11, 0x40, 0x3040, 0x200);
    json j = SerializeDataSlice(AivKernelExecutor::GetInstance(), slice);
    EXPECT_EQ(j["bufferTypeName"], "CCL");
    EXPECT_EQ(j["offset"], 0x40);
    EXPECT_EQ(j["virtualAddr"], 0x3040);
    EXPECT_EQ(j["size"], 0x200);
}

// ========== URMA output 视图解析 ==========

// 每个 owner 的视图大小必须各取各的：AllToAllV / AllGatherV 各 rank 的 output 总量本来可以不同。
TEST_F(AivTaskJsonTest, UrmaOutputViewsUsePerOwnerViewSize)
{
    auto& executor = AivKernelExecutor::GetInstance();
    std::vector<SimUrmaOutputView> views(2);
    views[0] = {10, 0x100000, 0x100};
    views[1] = {11, 0x200000, 0x800};
    executor.SetUrmaOutputViews(views);

    RankId rank = UINT32_MAX;
    AivDataSlice slice = executor.ResolveGlobalDataSlice(0x100080, 0x80, &rank);
    EXPECT_EQ(slice.GetType(), AivBufferType::OUTPUT);
    EXPECT_EQ(rank, 0U);
    EXPECT_EQ(slice.GetDeviceId(), 10U);
    EXPECT_EQ(slice.GetOffset(), 0x80U);

    // 0x600 远超本 rank 自己的 outputSize（0x200），但仍在 owner1 的真实视图内：
    // 若沿用本 rank 的视图大小，这里会解析失败并报 record error。
    rank = UINT32_MAX;
    slice = executor.ResolveGlobalDataSlice(0x200600, 0x100, &rank);
    EXPECT_EQ(slice.GetType(), AivBufferType::OUTPUT);
    EXPECT_EQ(rank, 1U);
    EXPECT_EQ(slice.GetDeviceId(), 11U);
    EXPECT_EQ(slice.GetOffset(), 0x600U);
}

// 相邻 owner 视图之间不能靠"本 rank 的放大视图"互相吞并：按 ownerRank 顺序匹配，
// 首个命中即返回，owner 视图偏大就会把下一个 owner 的写误判成自己的。
TEST_F(AivTaskJsonTest, UrmaOutputViewsDisambiguateAdjacentOwnerViews)
{
    auto& executor = AivKernelExecutor::GetInstance();
    std::vector<SimUrmaOutputView> views(2);
    views[0] = {10, 0x100000, 0x100};
    views[1] = {11, 0x100100, 0x400};
    executor.SetUrmaOutputViews(views);

    // 0x100150 距 owner0 视图基址 0x150，已超出 owner0 的 0x100，只能属于 owner1；
    // 若两个 owner 都套用本 rank 的视图大小（0x200），这里会被 owner0 抢先命中。
    RankId rank = UINT32_MAX;
    AivDataSlice slice = executor.ResolveGlobalDataSlice(0x100150, 0x10, &rank);
    EXPECT_EQ(slice.GetType(), AivBufferType::OUTPUT);
    EXPECT_EQ(rank, 1U);
    EXPECT_EQ(slice.GetDeviceId(), 11U);
    EXPECT_EQ(slice.GetOffset(), 0x50U);
}

// owner 视图的边界必须按真实大小收紧：越界 1 字节就不能再算成该 owner 的 OUTPUT 切片，
// 否则真正越界写的 kernel 会被静默放行。
TEST_F(AivTaskJsonTest, UrmaOutputViewsRespectOwnerViewSizeBoundary)
{
    auto& executor = AivKernelExecutor::GetInstance();
    std::vector<SimUrmaOutputView> views(1);
    views[0] = {10, 0x100000, 0x100};
    executor.SetUrmaOutputViews(views);

    RankId rank = UINT32_MAX;
    const AivDataSlice lastByte = executor.ResolveGlobalDataSlice(0x1000FF, 1, &rank);
    EXPECT_EQ(lastByte.GetType(), AivBufferType::OUTPUT);
    EXPECT_EQ(rank, 0U);
    EXPECT_EQ(lastByte.GetOffset(), 0xFFU);

    rank = UINT32_MAX;
    const AivDataSlice pastEnd = executor.ResolveGlobalDataSlice(0x100100, 1, &rank);
    EXPECT_EQ(pastEnd.GetSize(), 0U);
    EXPECT_EQ(rank, UINT32_MAX);
}

// 未参与本轮汇合的 owner 以 {0, 0} 占位，必须整条跳过，不能命中最前面的零区间。
TEST_F(AivTaskJsonTest, UrmaOutputViewsSkipUnregisteredOwners)
{
    auto& executor = AivKernelExecutor::GetInstance();
    std::vector<SimUrmaOutputView> views(3);
    views[0] = {UINT32_MAX, 0, 0};
    views[1] = {UINT32_MAX, 0, 0};
    views[2] = {12, 0x300000, 0x100};
    executor.SetUrmaOutputViews(views);

    RankId rank = UINT32_MAX;
    const AivDataSlice slice = executor.ResolveGlobalDataSlice(0x300040, 0x40, &rank);
    EXPECT_EQ(slice.GetType(), AivBufferType::OUTPUT);
    EXPECT_EQ(rank, 2U);
    EXPECT_EQ(slice.GetDeviceId(), 12U);
    EXPECT_EQ(slice.GetOffset(), 0x40U);
}

// ========== SerializeTaskBase ==========

TEST_F(AivTaskJsonTest, SerializeTaskBase_AllFields)
{
    AivTask task(AivTaskType::MEM_COPY, 42, 0, 1, AscendC::PIPE_MTE2, 123, 10);
    json j = SerializeTaskBase(task);
    EXPECT_EQ(j["taskType"], 0);
    EXPECT_EQ(j["taskTypeName"], "MemCopy");
    EXPECT_EQ(j["taskId"], 42);
    EXPECT_EQ(j["rankId"], 0);
    EXPECT_EQ(j["deviceId"], 10);
    EXPECT_EQ(j["commId"], 123);
    EXPECT_EQ(j["blockId"], 1);
    EXPECT_EQ(j["curPipe"], 1);
    EXPECT_EQ(j["curPipeName"], "MTE2");
}

TEST_F(AivTaskJsonTest, SerializeTaskBase_ReduceType)
{
    AivTask task(AivTaskType::REDUCE, 10, 1, 3, AscendC::PIPE_S);
    json j = SerializeTaskBase(task);
    EXPECT_EQ(j["taskTypeName"], "Reduce");
    EXPECT_EQ(j["curPipeName"], "SCALAR");
}

TEST_F(AivTaskJsonTest, SerializeTaskBase_DefaultCtor)
{
    AivTask task(AivTaskType::INVALID_TYPE);
    json j = SerializeTaskBase(task);
    EXPECT_EQ(j["taskType"], static_cast<uint32_t>(AivTaskType::INVALID_TYPE));
    EXPECT_EQ(j["taskTypeName"], "UnknownTask");
    EXPECT_EQ(j["taskId"], UINT32_MAX);
}

// ========== SerializeTaskByDynamicType ==========

TEST_F(AivTaskJsonTest, DynamicType_NullTask)
{
    auto& executor = AivKernelExecutor::GetInstance();
    json j = SerializeTaskByDynamicType(executor, nullptr);
    EXPECT_TRUE(j.is_null());
}

TEST_F(AivTaskJsonTest, DynamicType_MemCopy)
{
    auto& executor = AivKernelExecutor::GetInstance();
    AivDataSlice src(AivBufferType::INPUT, 10, 0x0, 0x1000, 0x100);
    AivDataSlice dst(AivBufferType::OUTPUT, 11, 0x0, 0x2000, 0x100);
    auto task = std::make_shared<AivTaskMemCopy>(src, dst);

    json j = SerializeTaskByDynamicType(executor, task);
    EXPECT_EQ(j["taskTypeName"], "MemCopy");
    EXPECT_EQ(j["payload"]["src"]["deviceId"], 10);
    EXPECT_EQ(j["payload"]["dst"]["deviceId"], 11);
    EXPECT_EQ(j["payload"]["src"]["bufferTypeName"], "INPUT");
    EXPECT_EQ(j["payload"]["dst"]["bufferTypeName"], "OUTPUT");
}

TEST_F(AivTaskJsonTest, DynamicType_Reduce)
{
    auto& executor = AivKernelExecutor::GetInstance();
    AivDataSlice src(AivBufferType::INPUT, 10, 0x0, 0x1000, 0x80);
    AivDataSlice dst(AivBufferType::OUTPUT, 11, 0x0, 0x2000, 0x80);
    auto task = std::make_shared<AivTaskReduce>(src, dst, 1, 0);

    json j = SerializeTaskByDynamicType(executor, task);
    EXPECT_EQ(j["taskTypeName"], "Reduce");
    EXPECT_EQ(j["payload"]["dataType"], 1);
    EXPECT_EQ(j["payload"]["reduceOp"], 0);
    EXPECT_EQ(j["payload"]["reduceOpName"], "SUM");
}

TEST_F(AivTaskJsonTest, DynamicType_SetFlag)
{
    auto& executor = AivKernelExecutor::GetInstance();
    auto task = std::make_shared<AivTaskSetFlag>(AscendC::PIPE_S, AscendC::PIPE_MTE2, 5);

    json j = SerializeTaskByDynamicType(executor, task);
    EXPECT_EQ(j["taskTypeName"], "SetFlag");
    EXPECT_EQ(j["payload"]["srcPipe"], 0);
    EXPECT_EQ(j["payload"]["srcPipeName"], "SCALAR");
    EXPECT_EQ(j["payload"]["dstPipe"], 1);
    EXPECT_EQ(j["payload"]["dstPipeName"], "MTE2");
    EXPECT_EQ(j["payload"]["eventId"], 5);
}

TEST_F(AivTaskJsonTest, DynamicType_WaitFlag)
{
    auto& executor = AivKernelExecutor::GetInstance();
    auto task = std::make_shared<AivTaskWaitFlag>(AscendC::PIPE_MTE2, AscendC::PIPE_MTE3, 3);

    json j = SerializeTaskByDynamicType(executor, task);
    EXPECT_EQ(j["taskTypeName"], "WaitFlag");
    EXPECT_EQ(j["payload"]["srcPipe"], 1);
    EXPECT_EQ(j["payload"]["dstPipe"], 2);
    EXPECT_EQ(j["payload"]["eventId"], 3);
}

TEST_F(AivTaskJsonTest, DynamicType_PipeBarrier)
{
    auto& executor = AivKernelExecutor::GetInstance();
    auto task = std::make_shared<AivTaskPipeBarrier>(AscendC::PIPE_MTE2);

    json j = SerializeTaskByDynamicType(executor, task);
    EXPECT_EQ(j["taskTypeName"], "PipeBarrier");
    EXPECT_EQ(j["payload"]["pipeType"], 1);
    EXPECT_EQ(j["payload"]["pipeTypeName"], "MTE2");
    EXPECT_TRUE(j["payload"]["barrierGroupTaskIds"].is_array());
}

TEST_F(AivTaskJsonTest, DynamicType_SyncAll)
{
    auto& executor = AivKernelExecutor::GetInstance();
    auto task = std::make_shared<AivTaskSyncAll>(3);

    json j = SerializeTaskByDynamicType(executor, task);
    EXPECT_EQ(j["taskTypeName"], "SyncAll");
    EXPECT_EQ(j["payload"]["syncRound"], 3);
}

TEST_F(AivTaskJsonTest, DynamicType_SendFlag)
{
    auto& executor = AivKernelExecutor::GetInstance();
    auto task = std::make_shared<AivTaskSendFlag>(1, AivDataSlice(AivBufferType::AIV_COMM, 11, 0x200, 0x5200, 4), 99);

    json j = SerializeTaskByDynamicType(executor, task);
    EXPECT_EQ(j["taskTypeName"], "SendFlag");
    EXPECT_EQ(j["payload"]["targetRank"], 1);
    EXPECT_EQ(j["payload"]["flagBuffer"]["deviceId"], 11);
    EXPECT_EQ(j["payload"]["flagBuffer"]["offset"], 0x200);
    EXPECT_EQ(j["payload"]["flagValue"], 99);
}

TEST_F(AivTaskJsonTest, DynamicType_RecvFlag)
{
    auto& executor = AivKernelExecutor::GetInstance();
    auto task = std::make_shared<AivTaskRecvFlag>(2, AivDataSlice(AivBufferType::AIV_COMM, 12, 0x300, 0x6300, 4), 88);

    json j = SerializeTaskByDynamicType(executor, task);
    EXPECT_EQ(j["taskTypeName"], "RecvFlag");
    EXPECT_EQ(j["payload"]["targetRank"], 2);
    EXPECT_EQ(j["payload"]["flagBuffer"]["deviceId"], 12);
    EXPECT_EQ(j["payload"]["flagBuffer"]["offset"], 0x300);
    EXPECT_EQ(j["payload"]["flagValue"], 88);
}

TEST_F(AivTaskJsonTest, DynamicType_TransValueThreeBytes)
{
    auto& executor = AivKernelExecutor::GetInstance();
    AivDataSlice dst(AivBufferType::AIV_COMM, 11, 0x200, 0x5200, 8);
    AivInlineValue<3> value{};
    value.bytes[0] = 0x01;
    value.bytes[1] = 0x02;
    value.bytes[2] = 0x03;
    auto task = std::make_shared<AivTaskTransValue<AivInlineValue<3>>>(dst, value, 0x1234ULL);

    json j = SerializeTaskByDynamicType(executor, task);
    EXPECT_EQ(j["taskTypeName"], "TransValue");
    EXPECT_EQ(j["payload"]["valueSize"], 3);
    EXPECT_EQ(j["payload"]["value"], 0x030201U);
    EXPECT_FALSE(j["payload"].contains("valueBytes"));
}

TEST_F(AivTaskJsonTest, DynamicType_TransValueEightBytes)
{
    auto& executor = AivKernelExecutor::GetInstance();
    AivDataSlice dst(AivBufferType::AIV_COMM, 11, 0x200, 0x5200, 8);
    auto task = std::make_shared<AivTaskTransValue<uint64_t>>(dst, 0x0807060504030201ULL, 0x1234ULL);

    json j = SerializeTaskByDynamicType(executor, task);
    EXPECT_EQ(j["taskTypeName"], "TransValue");
    EXPECT_EQ(j["payload"]["valueSize"], 8);
    EXPECT_EQ(j["payload"]["value"], 0x0807060504030201ULL);
    EXPECT_FALSE(j["payload"].contains("valueBytes"));
}

// ========== SerializeTaskArray ==========

TEST_F(AivTaskJsonTest, SerializeTaskArray_Empty)
{
    auto& executor = AivKernelExecutor::GetInstance();
    std::vector<std::shared_ptr<AivTask>> tasks;
    json j = SerializeTaskArray(executor, tasks);
    EXPECT_TRUE(j.is_array());
    EXPECT_EQ(j.size(), 0);
}

TEST_F(AivTaskJsonTest, SerializeTaskArray_WithNullsAndTasks)
{
    auto& executor = AivKernelExecutor::GetInstance();
    std::vector<std::shared_ptr<AivTask>> tasks;
    tasks.push_back(
        std::make_shared<AivTaskSendFlag>(1, AivDataSlice(AivBufferType::AIV_COMM, 11, 0x100, 0x5100, 4), 11));
    tasks.push_back(nullptr);
    tasks.push_back(
        std::make_shared<AivTaskRecvFlag>(2, AivDataSlice(AivBufferType::AIV_COMM, 12, 0x200, 0x6200, 4), 22));

    json j = SerializeTaskArray(executor, tasks);
    EXPECT_EQ(j.size(), 3);
    EXPECT_EQ(j[0]["taskTypeName"], "SendFlag");
    EXPECT_EQ(j[0]["payload"]["flagValue"], 11);
    EXPECT_TRUE(j[1].is_null()); // null task produces null
    EXPECT_EQ(j[2]["taskTypeName"], "RecvFlag");
    EXPECT_EQ(j[2]["payload"]["flagValue"], 22);
}

// ========== SerializeCore ==========

TEST_F(AivTaskJsonTest, SerializeCore_AllFields)
{
    auto& executor = AivKernelExecutor::GetInstance();
    AivCore core(3);

    auto scalarTask = std::make_shared<AivTaskSetFlag>(AscendC::PIPE_S, AscendC::PIPE_MTE2, 10);
    core.AppendScalar(scalarTask);

    auto mte2Task = std::make_shared<AivTaskMemCopy>(
        AivDataSlice(AivBufferType::INPUT, 10, 0, 0x1000, 16), AivDataSlice(AivBufferType::OUTPUT, 11, 0, 0x2000, 16));
    core.AppendMTE2(mte2Task);

    json j = SerializeCore(executor, core);
    EXPECT_EQ(j["blockIdx"], 3);
    EXPECT_EQ(j["scalarTasks"].size(), 1);
    EXPECT_EQ(j["scalarTasks"][0]["taskTypeName"], "SetFlag");
    EXPECT_EQ(j["mte2Tasks"].size(), 1);
    EXPECT_EQ(j["mte2Tasks"][0]["taskTypeName"], "MemCopy");
    EXPECT_EQ(j["mte3Tasks"].size(), 0);
}

TEST_F(AivTaskJsonTest, SerializeCore_NoTasks)
{
    auto& executor = AivKernelExecutor::GetInstance();
    AivCore core(0);
    json j = SerializeCore(executor, core);
    EXPECT_EQ(j["blockIdx"], 0);
    EXPECT_EQ(j["scalarTasks"].size(), 0);
    EXPECT_EQ(j["mte2Tasks"].size(), 0);
    EXPECT_EQ(j["mte3Tasks"].size(), 0);
}

// ========== ResolveBufferSize ==========

TEST_F(AivTaskJsonTest, ResolveBufferSize_CclFound)
{
    auto& executor = AivKernelExecutor::GetInstance();
    uint64_t size = ResolveBufferSize(executor, true);
    EXPECT_EQ(size, 0x400);
}

TEST_F(AivTaskJsonTest, ResolveBufferSize_AivCommInfoFound)
{
    auto& executor = AivKernelExecutor::GetInstance();
    uint64_t size = ResolveBufferSize(executor, false);
    EXPECT_EQ(size, 0x100);
}

TEST_F(AivTaskJsonTest, ResolveBufferSize_CclZero)
{
    auto& executor = AivKernelExecutor::GetInstance();
    executor.Reset();
    executor.Init(1, 1, 1);
    executor.SetCommBuffer(0, 0, 0, 0, 0);
    uint64_t size = ResolveBufferSize(executor, true);
    EXPECT_EQ(size, 0);
}

TEST_F(AivTaskJsonTest, ResolveBufferSize_AivCommInfoZero)
{
    auto& executor = AivKernelExecutor::GetInstance();
    executor.Reset();
    executor.Init(0, 1, 1);
    executor.SetCommBuffer(0, 0x1000, 0, 0x1000, 0);
    uint64_t size = ResolveBufferSize(executor, false);
    EXPECT_EQ(size, 0);
}

// ========== SerializeExecutor ==========

TEST_F(AivTaskJsonTest, SerializeExecutor_Basic)
{
    auto& executor = AivKernelExecutor::GetInstance();
    json j = SerializeExecutor(executor, 0);
    EXPECT_EQ(j["mode"], "aiv");
    EXPECT_EQ(j["commId"], 123);
    EXPECT_EQ(j["commName"], "test/comm");
    EXPECT_EQ(j["rank"], 0);
    EXPECT_EQ(j["launchIndex"], 0);
    EXPECT_EQ(j["rankSize"], 4);
    EXPECT_EQ(j["inputGlobalOffsetBase"], 0x10000);
    EXPECT_EQ(j["outputGlobalOffsetBase"], 0x20000);
    EXPECT_EQ(j["inBufferSize"], 0x100);
    EXPECT_EQ(j["outBufferSize"], 0x200);
    EXPECT_EQ(j["cclBufferSize"], 0x400);
    EXPECT_EQ(j["aivCommInfoSize"], 0x100);
    EXPECT_EQ(j["ubBufferSize"], 256 * 1024);
    EXPECT_EQ(j["curOp"]["kernelName"], "test_kernel");
    EXPECT_EQ(j["aivCores"].size(), 2);
}

TEST_F(AivTaskJsonTest, SerializeExecutor_IncludesUbBufferAddressInfo)
{
    auto& executor = AivKernelExecutor::GetInstance();
    ASSERT_TRUE(executor.AddUbBuffer({0xB00000, AIV_UB_SIZE}));

    const json j = SerializeExecutor(executor, 0);
    ASSERT_EQ(j["ubBuffers"].size(), 1U);
    EXPECT_EQ(j["ubBuffers"][0]["Addr"], 0xB00000U);
    EXPECT_FALSE(j["ubBuffers"][0].contains("virtualAddress"));
    EXPECT_EQ(j["ubBuffers"][0]["blockId"], 0U);
    EXPECT_EQ(j["ubBuffers"][0]["size"], AIV_UB_SIZE);

    ASSERT_EQ(j["aivCommInfoBuffers"].size(), 2U);
    EXPECT_EQ(j["aivCommInfoBuffers"][0]["Addr"], 0x5000U);
    EXPECT_FALSE(j["aivCommInfoBuffers"][0].contains("virtualAddress"));
}

TEST_F(AivTaskJsonTest, SerializeExecutor_WithTasks)
{
    auto& executor = AivKernelExecutor::GetInstance();
    auto core = executor.GetAivCore(0);
    ASSERT_NE(core, nullptr);

    core->AppendScalar(std::make_shared<AivTaskSetFlag>(AscendC::PIPE_S, AscendC::PIPE_MTE2, 1));
    core->AppendMTE2(std::make_shared<AivTaskMemCopy>(
        AivDataSlice(AivBufferType::INPUT, 10, 0, 0x1000, 64), AivDataSlice(AivBufferType::OUTPUT, 11, 0, 0x2000, 64)));

    core = executor.GetAivCore(1);
    ASSERT_NE(core, nullptr);
    core->AppendMTE3(
        std::make_shared<AivTaskSendFlag>(2, AivDataSlice(AivBufferType::AIV_COMM, 12, 0x200, 0x5200, 4), 7));

    json j = SerializeExecutor(executor, 5);
    EXPECT_EQ(j["launchIndex"], 5);
    EXPECT_EQ(j["aivCores"].size(), 2);
    EXPECT_EQ(j["aivCores"][0]["scalarTasks"].size(), 1);
    EXPECT_EQ(j["aivCores"][0]["mte2Tasks"].size(), 1);
    EXPECT_EQ(j["aivCores"][1]["mte3Tasks"].size(), 1);
    EXPECT_EQ(j["aivCores"][1]["mte3Tasks"][0]["taskTypeName"], "SendFlag");
}

// ========== ResolveExecutorJsonFilePath ==========

TEST_F(AivTaskJsonTest, ResolveExecutorJsonFilePath_Success)
{
    setenv("HCCL_VM_INSTALL_ROOT", "/tmp/hccl_test", 1);
    auto& executor = AivKernelExecutor::GetInstance();
    std::string filePath;
    bool result = ResolveExecutorJsonFilePath(executor, 3, filePath);
    EXPECT_TRUE(result);
    EXPECT_NE(
        filePath.find(
            "hcclvm_aiv_device" + std::to_string(executor.GetDeviceId(executor.GetRankId())) + "_launch3_task.json"),
        std::string::npos);
    unsetenv("HCCL_VM_INSTALL_ROOT");
}

// ========== WriteJsonAtomically ==========

TEST_F(AivTaskJsonTest, WriteJsonAtomically_Success)
{
    std::error_code ec;
    json content = {{"test", "value"}};
    std::string filePath = "/tmp/aiv_json_test_output.json";
    fs::remove(filePath, ec);

    bool result = WriteJsonAtomically(content, filePath);
    EXPECT_TRUE(result);
    EXPECT_TRUE(fs::exists(filePath));

    std::ifstream ifs(filePath);
    std::string readContent((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    EXPECT_NE(readContent.find("\"test\""), std::string::npos);
    EXPECT_NE(readContent.find("\"value\""), std::string::npos);

    fs::remove(filePath, ec);
}

TEST_F(AivTaskJsonTest, WriteJsonAtomically_NestedDir)
{
    std::error_code ec;
    json content = {{"nested", true}};
    std::string filePath = "/tmp/aiv_test_dir/sub/dir/output.json";
    fs::remove_all("/tmp/aiv_test_dir", ec);

    bool result = WriteJsonAtomically(content, filePath);
    EXPECT_TRUE(result);

    fs::remove_all("/tmp/aiv_test_dir", ec);
}

TEST_F(AivTaskJsonTest, WriteJsonAtomically_RenameFallback)
{
    std::error_code ec;
    json content = {{"fallback", "test"}};
    // Ensure target exists so rename may fail (platform-dependent)
    std::string filePath = "/tmp/aiv_json_rename_to_existing.json";
    std::string tempPath = filePath + ".tmp";
    fs::remove(filePath, ec);
    fs::remove(tempPath, ec);

    json firstContent = {{"first", "write"}};
    WriteJsonAtomically(firstContent, filePath);
    EXPECT_TRUE(fs::exists(filePath));

    // Write again - renames over existing
    bool result = WriteJsonAtomically(content, filePath);
    EXPECT_TRUE(result);

    fs::remove(filePath, ec);
    fs::remove(tempPath, ec);
}

// ========== DumpExecutorToJsonFile ==========

TEST_F(AivTaskJsonTest, DumpExecutorToJsonFile_Success)
{
    std::error_code ec;
    auto& executor = AivKernelExecutor::GetInstance();
    auto core = executor.GetAivCore(0);
    ASSERT_NE(core, nullptr);
    core->AppendScalar(std::make_shared<AivTaskSetFlag>(AscendC::PIPE_S, AscendC::PIPE_MTE2, 42));

    std::string expectedPath;
    ASSERT_TRUE(ResolveExecutorJsonFilePath(executor, 0, expectedPath));
    fs::remove(expectedPath, ec);

    bool result = DumpExecutorToJsonFile(executor, 0);
    EXPECT_TRUE(result);

    EXPECT_TRUE(fs::exists(expectedPath));

    std::ifstream ifs(expectedPath);
    std::string content((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    EXPECT_NE(content.find("\"mode\""), std::string::npos);
    EXPECT_NE(content.find("\"aiv\""), std::string::npos);

    const std::string binaryPath = expectedPath.substr(0, expectedPath.size() - 5U) + ".bin";
    std::ifstream binaryFile(binaryPath, std::ios::binary);
    ASSERT_TRUE(binaryFile.is_open());
    AivSnapshotBinaryV3::Header header;
    binaryFile.read(reinterpret_cast<char*>(&header), sizeof(header));
    ASSERT_TRUE(binaryFile.good());
    uint64_t sourceJsonSize = 0;
    uint64_t sourceJsonMtimeNs = 0;
    ASSERT_TRUE(AivSnapshotBinaryV3::GetJsonSourceSignature(expectedPath, sourceJsonSize, sourceJsonMtimeNs));
    EXPECT_EQ(header.magic, AivSnapshotBinaryV3::kMagic);
    EXPECT_EQ(header.version, AivSnapshotBinaryV3::kVersion);
    EXPECT_EQ(header.fileSize, fs::file_size(binaryPath));
    EXPECT_EQ(header.launchIndex, 0);
    EXPECT_EQ(header.sourceJsonSize, sourceJsonSize);
    EXPECT_EQ(header.sourceJsonMtimeNs, sourceJsonMtimeNs);

    fs::remove(expectedPath, ec);
    fs::remove(binaryPath, ec);
}

// ========== aiv_task.h coverage: AivTask base ==========

TEST_F(AivTaskJsonTest, AivTask_GetUUID)
{
    AivTask task(AivTaskType::MEM_COPY, 0xABCD, 0x12, 0, AscendC::PIPE_S);
    uint64_t uuid = task.GetUUID();
    EXPECT_EQ(uuid, (static_cast<uint64_t>(0x12) << 32) | 0xABCD);
}

TEST_F(AivTaskJsonTest, AivTask_GetUUID_Zero)
{
    AivTask task(AivTaskType::SET_FLAG, 0, 0, 0, AscendC::PIPE_MTE2);
    uint64_t uuid = task.GetUUID();
    EXPECT_EQ(uuid, 0);
}

TEST_F(AivTaskJsonTest, AivTask_Describe)
{
    AivTask task(AivTaskType::MEM_COPY, 42, 0, 1, AscendC::PIPE_MTE2);
    std::string desc = task.Describe();
    EXPECT_NE(desc.find("[MemCopy]"), std::string::npos);
    EXPECT_NE(desc.find("RankId=0"), std::string::npos);
    EXPECT_NE(desc.find("TaskId=42"), std::string::npos);
    EXPECT_NE(desc.find("BlockId=1"), std::string::npos);
    EXPECT_NE(desc.find("OnPipe=MTE2"), std::string::npos);
}

TEST_F(AivTaskJsonTest, AivTask_SetTaskType)
{
    AivTask task(AivTaskType::INVALID_TYPE);
    EXPECT_EQ(task.GetTaskType(), AivTaskType::INVALID_TYPE);
    task.SetTaskType(AivTaskType::REDUCE);
    EXPECT_EQ(task.GetTaskType(), AivTaskType::REDUCE);
}

TEST_F(AivTaskJsonTest, AivTask_SetTaskId)
{
    AivTask task(AivTaskType::SET_FLAG);
    task.SetTaskId(99);
    EXPECT_EQ(task.GetTaskId(), 99);
}

TEST_F(AivTaskJsonTest, AivTask_SetRankId)
{
    AivTask task(AivTaskType::SET_FLAG);
    task.SetRankId(3);
    EXPECT_EQ(task.GetRankId(), 3);
}

TEST_F(AivTaskJsonTest, AivTask_SetBlockId)
{
    AivTask task(AivTaskType::SET_FLAG);
    task.SetBlockId(5);
    EXPECT_EQ(task.GetBlockId(), 5);
}

TEST_F(AivTaskJsonTest, AivTask_SetCurPipe)
{
    AivTask task(AivTaskType::SET_FLAG);
    task.SetCurPipe(AscendC::PIPE_MTE3);
    EXPECT_EQ(task.GetCurPipe(), AscendC::PIPE_MTE3);
}

// ========== aiv_task.h coverage: AivTaskMemCopy ==========

TEST_F(AivTaskJsonTest, MemCopy_Describe)
{
    AivDataSlice src(AivBufferType::INPUT, 1, 0, 0x1000, 64);
    AivDataSlice dst(AivBufferType::OUTPUT, 2, 0, 0x2000, 64);
    AivTaskMemCopy task(src, dst);
    task.SetTaskId(10);
    std::string desc = task.Describe();
    EXPECT_NE(desc.find("[MemCopy]"), std::string::npos);
    EXPECT_NE(desc.find("deviceId=1"), std::string::npos);
    EXPECT_NE(desc.find("deviceId=2"), std::string::npos);
}

TEST_F(AivTaskJsonTest, MemCopy_SetSrc)
{
    AivDataSlice src, dst;
    AivTaskMemCopy task(src, dst);
    AivDataSlice newSrc(AivBufferType::CCL, 5, 0x100, 0x3100, 0x80);
    task.SetSrc(newSrc);
    EXPECT_EQ(task.GetSrc().GetType(), AivBufferType::CCL);
    EXPECT_EQ(task.GetSrc().GetDeviceId(), 5);
    EXPECT_EQ(task.GetSrc().GetOffset(), 0x100);
}

TEST_F(AivTaskJsonTest, MemCopy_SetDst)
{
    AivDataSlice src, dst;
    AivTaskMemCopy task(src, dst);
    AivDataSlice newDst(AivBufferType::UB, 3, 0x200, 0xA200, 0x40);
    task.SetDst(newDst);
    EXPECT_EQ(task.GetDst().GetType(), AivBufferType::UB);
    EXPECT_EQ(task.GetDst().GetOffset(), 0x200);
}

// ========== aiv_task.h coverage: AivTaskReduce ==========

TEST_F(AivTaskJsonTest, Reduce_Describe)
{
    AivDataSlice src(AivBufferType::INPUT, 1, 0, 0x1000, 32);
    AivDataSlice dst(AivBufferType::OUTPUT, 2, 0, 0x2000, 32);
    AivTaskReduce task(src, dst, 2, 1); // dataType=2, reduceOp=1(PROD)
    task.SetTaskId(20);
    std::string desc = task.Describe();
    EXPECT_NE(desc.find("[Reduce]"), std::string::npos);
    EXPECT_NE(desc.find("DataType=2"), std::string::npos);
    EXPECT_NE(desc.find("PROD"), std::string::npos);
}

TEST_F(AivTaskJsonTest, Reduce_SetSrc)
{
    AivDataSlice src, dst;
    AivTaskReduce task(src, dst, 0, 0);
    AivDataSlice newSrc(AivBufferType::AIV_COMM, 7, 0x500, 0x6500, 0x10);
    task.SetSrc(newSrc);
    EXPECT_EQ(task.GetSrc().GetType(), AivBufferType::AIV_COMM);
}

TEST_F(AivTaskJsonTest, Reduce_SetDst)
{
    AivDataSlice src, dst;
    AivTaskReduce task(src, dst, 0, 0);
    AivDataSlice newDst(AivBufferType::CCL, 6, 0x300, 0x3300, 0x60);
    task.SetDst(newDst);
    EXPECT_EQ(task.GetDst().GetType(), AivBufferType::CCL);
}

TEST_F(AivTaskJsonTest, Reduce_SetDataType)
{
    AivDataSlice src, dst;
    AivTaskReduce task(src, dst, 0, 0);
    task.SetDataType(3);
    EXPECT_EQ(task.GetDataType(), 3);
}

TEST_F(AivTaskJsonTest, Reduce_SetReduceOp)
{
    AivDataSlice src, dst;
    AivTaskReduce task(src, dst, 0, 0);
    task.SetReduceOp(2); // MAX
    EXPECT_EQ(task.GetReduceOp(), 2);
}

// ========== aiv_task.h coverage: AivTaskCompute ==========

TEST_F(AivTaskJsonTest, Compute_Describe)
{
    AivDataSlice src0(AivBufferType::INPUT, 1, 0, 0x1000, 32);
    AivDataSlice src1(AivBufferType::INPUT, 1, 0, 0x2000, 32);
    AivDataSlice dst(AivBufferType::OUTPUT, 2, 0, 0x3000, 32);
    AivTaskCompute task(src0, src1, dst, 2, 2); // dataType=2, reduceOp=2(MAX)
    task.SetTaskId(25);
    std::string desc = task.Describe();
    EXPECT_NE(desc.find("[Compute]"), std::string::npos);
    EXPECT_NE(desc.find("Src0="), std::string::npos);
    EXPECT_NE(desc.find("Src1="), std::string::npos);
    EXPECT_NE(desc.find("Dst="), std::string::npos);
    EXPECT_NE(desc.find("DataType=2"), std::string::npos);
    EXPECT_NE(desc.find("MAX"), std::string::npos);
}

TEST_F(AivTaskJsonTest, Compute_SetSrc0)
{
    AivDataSlice src0, src1, dst;
    AivTaskCompute task(src0, src1, dst, 0, 0);
    AivDataSlice newSrc0(AivBufferType::AIV_COMM, 7, 0x500, 0x6500, 0x10);
    task.SetSrc0(newSrc0);
    EXPECT_EQ(task.GetSrc0().GetType(), AivBufferType::AIV_COMM);
}

TEST_F(AivTaskJsonTest, Compute_SetSrc1)
{
    AivDataSlice src0, src1, dst;
    AivTaskCompute task(src0, src1, dst, 0, 0);
    AivDataSlice newSrc1(AivBufferType::CCL, 8, 0x600, 0x7600, 0x20);
    task.SetSrc1(newSrc1);
    EXPECT_EQ(task.GetSrc1().GetType(), AivBufferType::CCL);
}

TEST_F(AivTaskJsonTest, Compute_SetDst)
{
    AivDataSlice src0, src1, dst;
    AivTaskCompute task(src0, src1, dst, 0, 0);
    AivDataSlice newDst(AivBufferType::UB, 3, 0x200, 0xA200, 0x40);
    task.SetDst(newDst);
    EXPECT_EQ(task.GetDst().GetType(), AivBufferType::UB);
    EXPECT_EQ(task.GetDst().GetOffset(), 0x200);
}

TEST_F(AivTaskJsonTest, Compute_SetDataType)
{
    AivDataSlice src0, src1, dst;
    AivTaskCompute task(src0, src1, dst, 0, 0);
    task.SetDataType(3);
    EXPECT_EQ(task.GetDataType(), 3);
}

TEST_F(AivTaskJsonTest, Compute_SetReduceOp)
{
    AivDataSlice src0, src1, dst;
    AivTaskCompute task(src0, src1, dst, 0, 0);
    task.SetReduceOp(2); // MAX
    EXPECT_EQ(task.GetReduceOp(), 2);
}

// ========== aiv_task.h coverage: AivTaskSetFlag ==========

TEST_F(AivTaskJsonTest, SetFlag_Describe)
{
    AivTaskSetFlag task(AscendC::PIPE_MTE2, AscendC::PIPE_MTE3, 7);
    task.SetTaskId(30);
    std::string desc = task.Describe();
    EXPECT_NE(desc.find("[SetFlag]"), std::string::npos);
    EXPECT_NE(desc.find("SrcPipe=MTE2"), std::string::npos);
    EXPECT_NE(desc.find("DstPipe=MTE3"), std::string::npos);
    EXPECT_NE(desc.find("EventId=7"), std::string::npos);
}

TEST_F(AivTaskJsonTest, SetFlag_SetSrcPipe)
{
    AivTaskSetFlag task(AscendC::PIPE_S, AscendC::PIPE_S, 0);
    task.SetSrcPipe(AscendC::PIPE_MTE3);
    EXPECT_EQ(task.GetSrcPipe(), AscendC::PIPE_MTE3);
}

TEST_F(AivTaskJsonTest, SetFlag_SetDstPipe)
{
    AivTaskSetFlag task(AscendC::PIPE_S, AscendC::PIPE_S, 0);
    task.SetDstPipe(AscendC::PIPE_MTE2);
    EXPECT_EQ(task.GetDstPipe(), AscendC::PIPE_MTE2);
}

TEST_F(AivTaskJsonTest, SetFlag_SetEventId)
{
    AivTaskSetFlag task(AscendC::PIPE_S, AscendC::PIPE_S, 0);
    task.SetEventId(42);
    EXPECT_EQ(task.GetEventId(), 42);
}

// ========== aiv_task.h coverage: AivTaskWaitFlag ==========

TEST_F(AivTaskJsonTest, WaitFlag_Describe)
{
    AivTaskWaitFlag task(AscendC::PIPE_MTE3, AscendC::PIPE_S, 4);
    task.SetTaskId(40);
    std::string desc = task.Describe();
    EXPECT_NE(desc.find("[WaitFlag]"), std::string::npos);
    EXPECT_NE(desc.find("SrcPipe=MTE3"), std::string::npos);
    EXPECT_NE(desc.find("DstPipe=SCALAR"), std::string::npos);
    EXPECT_NE(desc.find("EventId=4"), std::string::npos);
}

TEST_F(AivTaskJsonTest, WaitFlag_SetSrcPipe)
{
    AivTaskWaitFlag task(AscendC::PIPE_S, AscendC::PIPE_S, 0);
    task.SetSrcPipe(AscendC::PIPE_MTE2);
    EXPECT_EQ(task.GetSrcPipe(), AscendC::PIPE_MTE2);
}

TEST_F(AivTaskJsonTest, WaitFlag_SetDstPipe)
{
    AivTaskWaitFlag task(AscendC::PIPE_S, AscendC::PIPE_S, 0);
    task.SetDstPipe(AscendC::PIPE_MTE3);
    EXPECT_EQ(task.GetDstPipe(), AscendC::PIPE_MTE3);
}

TEST_F(AivTaskJsonTest, WaitFlag_SetEventId)
{
    AivTaskWaitFlag task(AscendC::PIPE_S, AscendC::PIPE_S, 0);
    task.SetEventId(88);
    EXPECT_EQ(task.GetEventId(), 88);
}

// ========== aiv_task.h coverage: AivTaskPipeBarrier ==========

TEST_F(AivTaskJsonTest, PipeBarrier_Describe)
{
    AivTaskPipeBarrier task(AscendC::PIPE_MTE2);
    task.SetTaskId(50);

    auto sub1 = std::make_shared<AivTaskPipeBarrier>(AscendC::PIPE_MTE2);
    sub1->SetTaskId(100);
    auto sub2 = std::make_shared<AivTaskPipeBarrier>(AscendC::PIPE_MTE2);
    sub2->SetTaskId(200);
    task.AddBarrierGroupTaskId(sub1->GetTaskId());
    task.AddBarrierGroupTaskId(sub2->GetTaskId());

    std::string desc = task.Describe();
    EXPECT_NE(desc.find("[PipeBarrier]"), std::string::npos);
    EXPECT_NE(desc.find("PipeType=MTE2"), std::string::npos);
    EXPECT_NE(desc.find("BarrierGroup=[100,200]"), std::string::npos);
}

TEST_F(AivTaskJsonTest, PipeBarrier_SetPipeType)
{
    AivTaskPipeBarrier task(AscendC::PIPE_S);
    task.SetPipeType(AscendC::PIPE_MTE3);
    EXPECT_EQ(task.GetPipeType(), AscendC::PIPE_MTE3);
}

TEST_F(AivTaskJsonTest, PipeBarrier_AddBarrierGroup)
{
    AivTaskPipeBarrier task(AscendC::PIPE_MTE3);
    auto sub = std::make_shared<AivTaskPipeBarrier>(AscendC::PIPE_MTE3);
    sub->SetTaskId(77);
    task.AddBarrierGroupTaskId(sub->GetTaskId());
    EXPECT_EQ(task.GetBarrierGroupTaskIds().size(), 1);
    EXPECT_EQ(task.GetBarrierGroupTaskIds()[0], 77);
}

// ========== aiv_task.h coverage: AivTaskSyncAll ==========

TEST_F(AivTaskJsonTest, SyncAll_Describe)
{
    AivTaskSyncAll task(2);
    task.SetTaskId(60);
    std::string desc = task.Describe();
    EXPECT_NE(desc.find("[SyncAll]"), std::string::npos);
    EXPECT_NE(desc.find("SyncRound=2"), std::string::npos);
}

// ========== aiv_task.h coverage: AivTaskSendFlag ==========

TEST_F(AivTaskJsonTest, SendFlag_Describe)
{
    AivTaskSendFlag task(2, AivDataSlice(AivBufferType::AIV_COMM, 2, 0x400, 0x5400, 4), -1);
    task.SetTaskId(90);
    std::string desc = task.Describe();
    EXPECT_NE(desc.find("[SendFlag]"), std::string::npos);
    EXPECT_NE(desc.find("TargetRank=2"), std::string::npos);
    EXPECT_NE(desc.find("offset=0x400"), std::string::npos);
    EXPECT_NE(desc.find("Value=-1"), std::string::npos);
}

TEST_F(AivTaskJsonTest, SendFlag_SetTargetAndBuffer)
{
    AivTaskSendFlag task(0, AivDataSlice(), 0);
    task.SetTargetRank(4);
    task.SetFlagBuffer(AivDataSlice(AivBufferType::AIV_COMM, 4, 0x800, 0x5800, 4));
    EXPECT_EQ(task.GetTargetRank(), 4);
    EXPECT_EQ(task.GetFlagBuffer().GetOffset(), 0x800);
}

TEST_F(AivTaskJsonTest, SendFlag_SetFlagValue)
{
    AivTaskSendFlag task(0, AivDataSlice(), 0);
    task.SetFlagValue(42);
    EXPECT_EQ(task.GetFlagValue(), 42);
}

// ========== aiv_task.h coverage: AivTaskRecvFlag ==========

TEST_F(AivTaskJsonTest, RecvFlag_Describe)
{
    AivTaskRecvFlag task(3, AivDataSlice(AivBufferType::AIV_COMM, 3, 0x600, 0x6600, 4), 77);
    task.SetTaskId(100);
    std::string desc = task.Describe();
    EXPECT_NE(desc.find("[RecvFlag]"), std::string::npos);
    EXPECT_NE(desc.find("TargetRank=3"), std::string::npos);
    EXPECT_NE(desc.find("offset=0x600"), std::string::npos);
    EXPECT_NE(desc.find("Value=77"), std::string::npos);
}

TEST_F(AivTaskJsonTest, RecvFlag_SetTargetAndBuffer)
{
    AivTaskRecvFlag task(0, AivDataSlice(), 0);
    task.SetTargetRank(5);
    task.SetFlagBuffer(AivDataSlice(AivBufferType::AIV_COMM, 5, 0x900, 0x6900, 4));
    EXPECT_EQ(task.GetTargetRank(), 5);
    EXPECT_EQ(task.GetFlagBuffer().GetOffset(), 0x900);
}

TEST_F(AivTaskJsonTest, RecvFlag_SetFlagValue)
{
    AivTaskRecvFlag task(0, AivDataSlice(), 0);
    task.SetFlagValue(33);
    EXPECT_EQ(task.GetFlagValue(), 33);
}
