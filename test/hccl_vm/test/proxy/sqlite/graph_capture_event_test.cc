/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <chrono>
#include <cstdint>
#include <set>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unistd.h>
#include <vector>

#include <gtest/gtest.h>

#include "acl/acl_rt.h"
#include "acl/acl_mdl.h"
#include "runtime_model_stub.h"
#include "compute_copy.h"
#include "hccl_task_sequential_execute_v2.h"
#include "runtime/base.h"
#include "super_kernel/super_kernel.h"
#include "rt_external_mem.h"
#include "rt_external_stars.h"
#include "store_sim_store_pub.h"
#include "sim_capacity_limits.h"
#include "operation_data/operation_data_ops.h"
#include "runtime_state/db_sim_runner_common.h"
#include "runtime_state/db_sim_runner_ops.h"
#include "runtime_state/sim_models.h"
#include "sqlite/simulation_storage_test_helper.h"

extern "C" {
rtError_t rtMemcpyAsyncWithCfg(void*, uint64_t, const void*, uint64_t, rtMemcpyKind_t, rtStream_t, uint32_t);
rtError_t rtModelGetId(rtModel_t, uint32_t*);
rtError_t rtModelAddHcclStream(rtStream_t, rtModel_t);
rtError_t rtModelGetHcclStream(rtModel_t, rtStream_t*, uint32_t*);
rtError_t rtGetModelByStream(rtStream_t, rtModel_t*);
rtError_t rtStreamAddToModel(rtStream_t, rtModel_t);
rtError_t rtModelExecuteSync(rtModel_t, rtStream_t, uint32_t, int32_t);
rtError_t rtModelCreate(rtModel_t*, uint32_t);
rtError_t rtModelBindStream(rtModel_t, rtStream_t, uint32_t);
rtError_t rtEndGraph(rtModel_t, rtStream_t);
rtError_t rtModelLoadComplete(rtModel_t);
rtError_t rtModelDestroy(rtModel_t);
rtError_t rtsModelCreate(rtModel_t*, uint32_t);
rtError_t rtsModelBindStream(rtModel_t, rtStream_t, uint32_t);
rtError_t rtsModelUnbindStream(rtModel_t, rtStream_t);
rtError_t rtsEndGraph(rtModel_t, rtStream_t);
rtError_t rtsModelLoadComplete(rtModel_t, void*);
rtError_t rtsModelExecute(rtModel_t, int32_t);
rtError_t rtsModelDestroy(rtModel_t);
}

extern uint64_t g_cur_server_key;
namespace sim::runtime {
extern thread_local Runner g_runner;
}

namespace {

const std::string kRunnerDb = "/tmp/test_graph_capture_event_" + std::to_string(getpid()) + ".db";
const std::string kOpDataDb = kRunnerDb + ".opdata";

class GraphCaptureEventTest : public testing::Test {
protected:
    aclrtStream head{};
    aclrtStream comm{};
    aclrtStream other{};
    aclrtEvent event{};
    uint64_t deviceId{};
    uint64_t contextId{};

    aclrtStream AddStream()
    {
        sim::runtime::Stream stream{};
        stream.ctx_id = contextId;
        return reinterpret_cast<aclrtStream>(runnerdb_test::InsertRecord(stream));
    }

    void SetUp() override { StartSession(); }
    void TearDown() override { CloseSession(); }

    void StartSession()
    {
        ASSERT_TRUE(runnerdb_test::ResetTestSession(kRunnerDb, kOpDataDb));
        sim::runtime::Server server{};
        g_cur_server_key = runnerdb_test::InsertRecord(server);
        ASSERT_NE(g_cur_server_key, 0U);
        sim::runtime::Host host{};
        host.server_id = g_cur_server_key;
        ASSERT_NE(runnerdb_test::InsertRecord(host), 0U);
        sim::runtime::Device device{};
        device.server_id = g_cur_server_key;
        std::strcpy(device.soc_version, "Ascend950DT_95A1");
        deviceId = runnerdb_test::InsertRecord(device);
        ASSERT_NE(deviceId, 0U);
        sim::runtime::Runner runner{};
        ASSERT_TRUE(sim::runtime::GetCurrRunnerTls(g_cur_server_key, runner));
        ASSERT_NE(runner.id, 0U);
        sim::runtime::Context context{};
        context.device_id = deviceId;
        context.run_id = runner.id;
        contextId = runnerdb_test::InsertRecord(context);
        ASSERT_NE(contextId, 0U);
        ASSERT_TRUE(sim::runtime::SetCurrCtxTls(contextId));

        head = AddStream();
        comm = AddStream();
        other = AddStream();
        ASSERT_NE(head, nullptr);
        ASSERT_NE(comm, nullptr);
        ASSERT_NE(other, nullptr);
        ASSERT_EQ(aclrtCreateEventExWithFlag(&event, ACL_EVENT_SYNC), ACL_SUCCESS);
        ASSERT_EQ(aclmdlRICaptureBegin(head, ACL_MODEL_RI_CAPTURE_MODE_GLOBAL), ACL_SUCCESS);
    }

    void CloseSession()
    {
        graph::ResetSession();
        sim::operation::RestoreOpContext({});
        sim::runtime::g_runner = {};
        sim::runtime::InvalidateCurrDeviceTls();
        g_cur_server_key = 0;
        runnerdb_test::CleanUpDatabases(kRunnerDb, kOpDataDb);
    }

    void ExpectNoTasks(bool pendingOnly = false)
    {
        std::vector<sim::operation::OpTaskTab> tasks;
        ASSERT_EQ(sim::operation::QueryAllOpTasks(tasks, pendingOnly), 0);
        EXPECT_TRUE(tasks.empty());
    }
};

HcclTaskMetaData Decode(const sim::operation::OpTaskTab& row)
{
    HcclTaskMetaData task;
    EXPECT_EQ(row.optaskMeta.size(), sizeof(task));
    if (row.optaskMeta.size() == sizeof(task)) {
        std::memcpy(&task, row.optaskMeta.data(), sizeof(task));
    }
    EXPECT_EQ(task.streamId, row.streamId);
    EXPECT_EQ(task.deviceId, row.deviceId);
    return task;
}

void DrainRunner()
{
    loader::Loader loader;
    VirtualRunTime::SequentialExecutorV2 executor(loader);
    std::vector<sim::operation::OpTaskTab> pending;
    ASSERT_EQ(sim::operation::QueryAllOpTasks(pending, true), 0);
    while (!pending.empty()) {
        auto lastCount = pending.size();
        ASSERT_EQ(executor.Execute(), HcclSim::HcclVmResult::HCCL_SIM_SUCCESS);
        ASSERT_EQ(sim::operation::QueryAllOpTasks(pending, true), 0);
        ASSERT_LT(pending.size(), lastCount) << "no stream made progress";
    }
}

TEST_F(GraphCaptureEventTest, Bf16EqualInputCastPreservesSignAndNaN)
{
    aclrtStream stream{};
    ASSERT_EQ(aclrtCreateStream(&stream), ACL_SUCCESS);
    void* memory{};
    ASSERT_EQ(aclrtMalloc(&memory, 4096, ACL_MEM_MALLOC_NORMAL_ONLY), ACL_SUCCESS);
    const auto base = reinterpret_cast<uintptr_t>(memory);
    uint16_t input[]{0x8000, 0x3f80, 0x7fc1};
    ASSERT_EQ(aclrtMemcpy(memory, sizeof(input), input, sizeof(input), ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS);
    uint64_t args[9]{base, base + 16, 0, 0, 0, 3, 1};
    aclrtPlaceHolderInfo ph{24, 40};
    const auto cast = sim::IdentifyComputeCopy("Cast_b2717900ea7de2d41ea9c63d23aa269b_high_performance_0", 0);
    ASSERT_EQ(sim::ComputeCopyLaunch(cast, 0, 1, stream, args, sizeof(args), &ph, 1), ACL_SUCCESS);
    uint32_t output[3]{};
    auto src = reinterpret_cast<void*>(args[1]);
    ASSERT_EQ(aclrtMemcpy(output, sizeof(output), src, sizeof(output), ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS);
    EXPECT_EQ(output[0], 0x80000000U);
    EXPECT_EQ(output[1], 0x3f800000U);
    EXPECT_EQ(output[2], 0x7fc10000U);
    args[1] = base + 4;
    EXPECT_NE(sim::ComputeCopyLaunch(cast, 0, 1, stream, args, sizeof(args), &ph, 1), ACL_SUCCESS);
    ASSERT_EQ(aclrtFree(memory), ACL_SUCCESS);
    ASSERT_EQ(aclrtDestroyStream(stream), ACL_SUCCESS);
}

TEST_F(GraphCaptureEventTest, TensorEqualComparesMappedSlicesAndWritesOneByte)
{
    aclrtStream stream{};
    ASSERT_EQ(aclrtCreateStream(&stream), ACL_SUCCESS);
    void* memory{};
    ASSERT_EQ(aclrtMalloc(&memory, 4096, ACL_MEM_MALLOC_NORMAL_ONLY), ACL_SUCCESS);
    const auto base = reinterpret_cast<uintptr_t>(memory);
    uint64_t args[18]{base + 8, base + 12, base + 16, 0, 0, 0, 2, 2, 1, 0, 0, 0, 0, 0, 0, 121};
    aclrtPlaceHolderInfo ph{32, 48};
    const auto fp16
        = sim::IdentifyComputeCopy("TensorEqual_493c5303765d8d03bed3dd3e01206ee8_high_performance_121_mix_aiv", 121);
    const auto bf16
        = sim::IdentifyComputeCopy("TensorEqual_b59ec32576b93bdcc97e3adbf0e0da26_high_performance_121_mix_aiv", 121);
    const auto i16
        = sim::IdentifyComputeCopy("TensorEqual_95a3fbd1c6616ab9d71522b00f8e6c8b_high_performance_121_mix_aiv", 121);
    auto launch = [&](sim::ComputeCopyType type) {
        return sim::ComputeCopyLaunch(type, args[15], 1, stream, args, sizeof(args), &ph, 1);
    };
    uint16_t data[]{0, 0, 0, 0, 0, 0x3c00, 0x8000, 0x3c00, 0xa555};
    auto check = [&](sim::ComputeCopyType type, uint8_t expected) {
        ASSERT_EQ(aclrtMemcpy(memory, sizeof(data), data, sizeof(data), ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS);
        ASSERT_EQ(launch(type), ACL_SUCCESS);
        uint8_t output[2]{};
        ASSERT_EQ(
            aclrtMemcpy(output, 2, reinterpret_cast<void*>(base + 16), 2, ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS);
        EXPECT_EQ(output[0], expected);
        EXPECT_EQ(output[1], 0xa5);
    };
    check(fp16, 1); // +0 == -0
    check(i16, 0);  // 同样的位模式按整数比较
    data[7] = 0x3c01;
    check(fp16, 0);
    args[1] = args[0];
    data[5] = 0x7e00;
    check(fp16, 0); // 同一地址的 NaN 也不相等
    data[5] = 0x7fc0;
    check(bf16, 0);
    args[15] = 111;
    check(fp16, 0);
    args[15] = 101;
    check(fp16, 1);

    args[15] = 121;
    EXPECT_NE(sim::ComputeCopyLaunch(fp16, 121, 1, head, args, sizeof(args), &ph, 1), ACL_SUCCESS);
    EXPECT_NE(sim::ComputeCopyLaunch(fp16, 121, 1, stream, args, 64, &ph, 1), ACL_SUCCESS);
    ph.dataOffset = 40;
    EXPECT_NE(launch(fp16), ACL_SUCCESS);
    ph.dataOffset = 48;
    args[6] = UINT64_MAX;
    EXPECT_NE(launch(fp16), ACL_SUCCESS);
    args[6] = 2;
    args[0] = base + 4094;
    EXPECT_NE(launch(fp16), ACL_SUCCESS);
    ASSERT_EQ(aclrtFree(memory), ACL_SUCCESS);
    ASSERT_EQ(aclrtDestroyStream(stream), ACL_SUCCESS);
}

TEST_F(GraphCaptureEventTest, DynamicSplitVReplaysFourOutputsWithoutRetainingHostArgs)
{
    void* memory{};
    ASSERT_EQ(aclrtMalloc(&memory, 4096, ACL_MEM_MALLOC_NORMAL_ONLY), ACL_SUCCESS);
    const auto base = reinterpret_cast<uintptr_t>(memory);
    {
        // key 100，4 片各含 2 个 uint32。模拟形状区有预留空间、输出地址倒序的下发。
        uint64_t args[23 + 16]{base};
        aclrtPlaceHolderInfo ph[]{{24, 184}, {40, 48}};
        args[7] = 4;
        args[8] = 2;
        args[9] = args[11] = 1;
        auto* list = args + 23;
        list[0] = 96;
        for (size_t i = 0; i < 4; ++i) {
            list[1 + 2 * i] = 1;
            list[2 + 2 * i] = 2;
            list[12 + i] = base + 256 + (3 - i) * 8;
        }
        ASSERT_EQ(
            sim::ComputeCopyLaunch({sim::ComputeCopyKernel::SplitV, 4}, 100, 1, head, args, sizeof(args), ph, 2),
            ACL_SUCCESS);
    }
    ExpectNoTasks();
    aclmdlRI model{};
    ASSERT_EQ(aclmdlRICaptureEnd(head, &model), ACL_SUCCESS);
    for (uint32_t first : {1, 99}) {
        uint32_t input[]{first, 2, 3, 4, 5, 6, 7, 8};
        ASSERT_EQ(aclrtMemcpy(memory, sizeof(input), input, sizeof(input), ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS);
        ASSERT_EQ(aclmdlRIExecuteAsync(model, other), ACL_SUCCESS);
        ASSERT_NO_FATAL_FAILURE(DrainRunner());
        uint32_t output[8]{};
        auto* dst = reinterpret_cast<void*>(base + 256);
        ASSERT_EQ(aclrtMemcpy(output, sizeof(output), dst, sizeof(output), ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS);
        uint32_t expected[]{7, 8, 5, 6, 3, 4, first, 2};
        EXPECT_EQ(std::memcmp(output, expected, sizeof(output)), 0);
    }
    EXPECT_EQ(aclmdlRIDestroy(model), ACL_SUCCESS);
    EXPECT_EQ(aclrtFree(memory), ACL_SUCCESS);
}

TEST_F(GraphCaptureEventTest, StaticSlicesReadCurrentDeviceArgumentsAndRejectStrides)
{
    void* memory{};
    ASSERT_EQ(aclrtMalloc(&memory, 4096, ACL_MEM_MALLOC_NORMAL_ONLY), ACL_SUCCESS);
    const auto base = reinterpret_cast<uintptr_t>(memory);
    uint64_t slots[]{base + 256, base + 64, base + 72, base + 80, base + 88, base + 512, 0, 0, 0, 1, 0, 1};
    const sim::ComputeCopyType type{sim::ComputeCopyKernel::StridedSliceV2, 4, 8, 4, 2};
    uint32_t source[]{1, 2, 3, 4};
    ASSERT_EQ(aclrtMemcpy(reinterpret_cast<void*>(base + 256), 16, source, 16, ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS);
    for (size_t i = 0; i < 2; ++i) {
        slots[8] = i;
        slots[9] = i + 1;
        slots[5] = base + 512 + 8 * i;
        ASSERT_EQ(aclrtMemcpy(memory, sizeof(slots), slots, sizeof(slots), ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS);
        ASSERT_EQ(sim::ComputeCopyDeviceLaunch(type, 101, other, memory, 64), ACL_SUCCESS);
        ASSERT_NO_FATAL_FAILURE(DrainRunner());
    }
    uint32_t result[4]{};
    ASSERT_EQ(aclrtMemcpy(result, 16, reinterpret_cast<void*>(base + 512), 16, ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS);
    EXPECT_EQ(std::memcmp(result, source, sizeof(source)), 0);
    slots[11] = 2;
    ASSERT_EQ(aclrtMemcpy(memory, sizeof(slots), slots, sizeof(slots), ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS);
    EXPECT_NE(sim::ComputeCopyDeviceLaunch(type, 101, other, memory, 64), ACL_SUCCESS);
    ExpectNoTasks(/*pendingOnly=*/true);
    ASSERT_EQ(aclrtFree(memory), ACL_SUCCESS);
}

TEST_F(GraphCaptureEventTest, StaticConcatAndSplitUseDeviceListsInOrder)
{
    void* memory{};
    ASSERT_EQ(aclrtMalloc(&memory, 4096, ACL_MEM_MALLOC_NORMAL_ONLY), ACL_SUCCESS);
    const auto base = reinterpret_cast<uintptr_t>(memory);
    uint64_t data[]{base + 16, base + 256, 40, 1, 2, 1, 2, base + 80, base + 88, 0, 17, 29};
    ASSERT_EQ(aclrtMemcpy(memory, sizeof(data), data, sizeof(data), ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS);
    const sim::ComputeCopyType concat{sim::ComputeCopyKernel::ConcatD, 4, 0, 4};
    ASSERT_EQ(sim::ComputeCopyDeviceLaunch(concat, 20004, other, memory, 72), ACL_SUCCESS);
    ASSERT_NO_FATAL_FAILURE(DrainRunner());
    uint64_t split[]{base + 256, base + 88, base + 104, base + 32, 40, 1, 2, 1, 2, base + 520, base + 512, 2, 2, 0};
    ASSERT_EQ(aclrtMemcpy(memory, sizeof(split), split, sizeof(split), ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS);
    const sim::ComputeCopyType type{sim::ComputeCopyKernel::SplitV, 4, 0, 4, 0, 2};
    ASSERT_EQ(sim::ComputeCopyDeviceLaunch(type, 100, other, memory, 88), ACL_SUCCESS);
    ASSERT_NO_FATAL_FAILURE(DrainRunner());
    uint64_t result[2]{};
    ASSERT_EQ(aclrtMemcpy(result, 16, reinterpret_cast<void*>(base + 512), 16, ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS);
    EXPECT_EQ(result[0], 29U);
    EXPECT_EQ(result[1], 17U);
    EXPECT_NE(sim::ComputeCopyDeviceLaunch(type, 100, other, memory, 80), ACL_SUCCESS);
    ExpectNoTasks(/*pendingOnly=*/true);
    ASSERT_EQ(aclrtFree(memory), ACL_SUCCESS);
}

TEST_F(GraphCaptureEventTest, FreeDoesNotWaitForPendingFrameworkCopies)
{
    void* src{};
    void* dst{};
    ASSERT_EQ(aclrtMalloc(&src, 4096, ACL_MEM_MALLOC_NORMAL_ONLY), ACL_SUCCESS);
    ASSERT_EQ(aclrtMalloc(&dst, 4096, ACL_MEM_MALLOC_NORMAL_ONLY), ACL_SUCCESS);
    ASSERT_EQ(aclrtMemcpyAsync(dst, 4096, src, 4096, ACL_MEMCPY_DEVICE_TO_DEVICE, other), ACL_SUCCESS);
    sim::runtime::Plugin plugin{};
    std::strcpy(plugin.tag, "runner");
    ASSERT_NE(runnerdb_test::InsertRecord(plugin), 0U);

    // 故意不启动 Runner。释放本身不承担同步，队列应保持原样。
    EXPECT_EQ(aclrtFree(src), ACL_SUCCESS);
    EXPECT_EQ(aclrtFree(dst), ACL_SUCCESS);
    std::vector<sim::operation::OpTaskTab> pending;
    ASSERT_EQ(sim::operation::QueryAllOpTasks(pending, true), 0);
    ASSERT_EQ(pending.size(), 1U);
    EXPECT_EQ(pending.front().opDetailId, 0U);
}

TEST_F(GraphCaptureEventTest, UnownedD2DQueuesInStreamOrderAndReplaysWithoutAnOperator)
{
    void* memory = nullptr;
    ASSERT_EQ(aclrtMalloc(&memory, 4096, ACL_MEM_MALLOC_NORMAL_ONLY), ACL_SUCCESS);
    auto* src = static_cast<uint8_t*>(memory);
    auto* mid = src + 64;
    auto* dst = src + 128;
    constexpr auto d2d = ACL_MEMCPY_DEVICE_TO_DEVICE;
    // 模拟同一设备的其他线程已注册算子。框架搬运不能继承该槽位。
    ASSERT_EQ(sim::runtime::g_cur_comm_key, 0U);
    sim::operation::CurrOpDetailId() = 12345;
    ASSERT_EQ(aclrtMemcpyAsync(mid, 1, src, 1, d2d, head), ACL_SUCCESS);
    ASSERT_EQ(aclrtMemcpyAsync(dst, 1, mid, 1, d2d, head), ACL_SUCCESS);
    ExpectNoTasks();
    aclmdlRI model{};
    ASSERT_EQ(aclmdlRICaptureEnd(head, &model), ACL_SUCCESS);

    // 未注册 Runner 插件，手动推进队列，验证提交本身不修改目标地址。
    for (uint8_t value : {1, 2, 3}) {
        ASSERT_EQ(aclrtMemset(memory, 4096, 0, 4096), ACL_SUCCESS);
        ASSERT_EQ(aclrtMemcpy(src, 1, &value, 1, ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS);
        if (value == 1) {
            ASSERT_EQ(aclrtMemcpyAsync(mid, 1, src, 1, d2d, head), ACL_SUCCESS);
            ASSERT_EQ(aclrtMemcpyAsync(dst, 1, mid, 1, d2d, head), ACL_SUCCESS);
        } else {
            ASSERT_EQ(aclmdlRIExecuteAsync(model, other), ACL_SUCCESS);
        }
        EXPECT_EQ(sim::operation::CurrOpDetailId(), 12345U);
        std::vector<sim::operation::OpTaskTab> pending;
        ASSERT_EQ(sim::operation::QueryAllOpTasks(pending, true), 0);
        ASSERT_EQ(pending.size(), value == 1 ? 2U : 6U);
        const size_t first = value == 1 ? 0 : 2;
        for (size_t i = first; i < first + 2; ++i) {
            const auto& row = pending[i];
            EXPECT_EQ(row.opDetailId, 0U);
            EXPECT_EQ(row.streamId, reinterpret_cast<uint64_t>(head));
            auto task = Decode(row);
            EXPECT_EQ(task.taskType, HccLTaskMetaType::MEM_CPY);
            EXPECT_EQ(task.commId, 0U);
            EXPECT_EQ(task.rankId, UINT32_MAX);
        }
        uint8_t result = 0;
        ASSERT_EQ(aclrtMemcpy(&result, 1, dst, 1, ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS);
        EXPECT_EQ(result, 0U);
        ASSERT_NO_FATAL_FAILURE(DrainRunner());
        ASSERT_EQ(aclrtMemcpy(&result, 1, dst, 1, ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS);
        EXPECT_EQ(result, value);
    }
    EXPECT_EQ(aclmdlRIDestroy(model), ACL_SUCCESS);
    EXPECT_EQ(aclrtFree(memory), ACL_SUCCESS);
}

TEST_F(GraphCaptureEventTest, OnlyCommunicatorD2DIsVisibleInOperatorTasks)
{
    sim::runtime::Communicator communicator{};
    std::memcpy(communicator.comm_id, "copy", sizeof("copy"));
    communicator.device_id = deviceId;
    communicator.rank_size = 1;
    sim::operation::OpDetailTab detail{};
    detail.commId = runnerdb_test::InsertRecord(communicator);
    ASSERT_NE(detail.commId, 0U);
    detail.deviceId = deviceId;
    detail.streamId = reinterpret_cast<uint64_t>(other);
    detail.pid = static_cast<uint32_t>(getpid());
    detail.rankSize = 1;
    sim::operation::OpMemInfoTab mem{};
    ASSERT_EQ(sim::operation::InsertOpDetailAndMem(detail, mem), 0);

    void* memory = nullptr;
    ASSERT_EQ(aclrtMalloc(&memory, 4096, ACL_MEM_MALLOC_NORMAL_ONLY), ACL_SUCCESS);
    auto* src = static_cast<uint8_t*>(memory);
    auto* mid = src + 64;
    auto* dst = src + 128;
    // 同一条流上，框架拷贝和域内拷贝共享数据依赖，只有后者属于通信算子。
    ASSERT_EQ(sim::runtime::g_cur_comm_key, 0U);
    ASSERT_EQ(aclrtMemcpyAsync(mid, 1, src, 1, ACL_MEMCPY_DEVICE_TO_DEVICE, other), ACL_SUCCESS);
    sim::runtime::g_cur_comm_key = detail.commId;
    const auto ret = aclrtMemcpyAsync(dst, 1, mid, 1, ACL_MEMCPY_DEVICE_TO_DEVICE, other);
    sim::runtime::g_cur_comm_key = 0;
    ASSERT_EQ(ret, ACL_SUCCESS);

    std::vector<sim::operation::OpTaskTab> pending;
    ASSERT_EQ(sim::operation::QueryAllOpTasks(pending, true), 0);
    ASSERT_EQ(pending.size(), 2U);
    sim::operation::CompositeOpDetail op{};
    ASSERT_EQ(sim::operation::QueryCompositeOpDetailById(detail.id, op), 0);
    ASSERT_EQ(op.tasks.size(), 1U);
    EXPECT_EQ(Decode(op.tasks.front()).commId, detail.commId);
    ASSERT_NO_FATAL_FAILURE(DrainRunner());
    EXPECT_EQ(aclrtFree(memory), ACL_SUCCESS);
}

TEST_F(GraphCaptureEventTest, CapturePreservesUpstreamNotifyPairOnOriginalStreams)
{
    sim::runtime::Communicator communicator{};
    std::memcpy(communicator.comm_id, "launch", sizeof("launch"));
    communicator.device_id = deviceId;
    communicator.rank_size = 1;
    ASSERT_NE(runnerdb_test::InsertRecord(communicator), 0U);
    aclmdlRI model{};
    ASSERT_TRUE(QueryCapturingModel(reinterpret_cast<uint64_t>(head), &model));
    ASSERT_EQ(rtStreamAddToModel(other, model), RT_ERROR_NONE);
    aclrtNotify notify{};
    ASSERT_EQ(aclrtCreateNotify(&notify, 0), ACL_SUCCESS);
    uint32_t id = 0;
    ASSERT_EQ(aclrtGetNotifyId(notify, &id), ACL_SUCCESS);
    ASSERT_EQ(aclrtRecordNotify(notify, other), ACL_SUCCESS);
    ASSERT_EQ(aclrtWaitAndResetNotify(notify, head, 0), ACL_SUCCESS);
    ExpectNoTasks();
    ASSERT_EQ(aclmdlRICaptureEnd(head, &model), ACL_SUCCESS);
    ASSERT_EQ(aclmdlRIExecuteAsync(model, comm), ACL_SUCCESS);
    std::vector<sim::operation::OpTaskTab> rows;
    ASSERT_EQ(sim::operation::QueryAllOpTasks(rows, false), 0);
    ASSERT_EQ(rows.size(), 6U);
    const auto record = Decode(rows[2]);
    const auto wait = Decode(rows[3]);
    EXPECT_EQ(record.taskType, HccLTaskMetaType::NOTIFY_RECORD);
    EXPECT_EQ(wait.taskType, HccLTaskMetaType::NOTIFY_WAIT);
    EXPECT_EQ(record.streamId, reinterpret_cast<uint64_t>(other));
    EXPECT_EQ(wait.streamId, reinterpret_cast<uint64_t>(head));
    EXPECT_EQ(record.taskData.notify.notifyId, HcclSim::MakeNotifyTaskId(deviceId, id));
    EXPECT_EQ(wait.taskData.notify.notifyId, record.taskData.notify.notifyId);
    DrainRunner();
    EXPECT_EQ(aclrtDestroyNotify(notify), ACL_SUCCESS);
    EXPECT_EQ(aclmdlRIDestroy(model), ACL_SUCCESS);
}

TEST_F(GraphCaptureEventTest, CaptureSubmitsOriginalEventsOnceAndReleasesAllStreams)
{
    aclmdlRI model{};
    ASSERT_TRUE(QueryCapturingModel(reinterpret_cast<uint64_t>(head), &model));
    EXPECT_TRUE(graph::ShouldDeferTaskToModel(reinterpret_cast<uint64_t>(head)));
    EXPECT_FALSE(graph::ShouldDeferEventToExplicitModel(reinterpret_cast<uint64_t>(head)));
    ASSERT_EQ(rtStreamAddToModel(other, model), RT_ERROR_NONE);
    ASSERT_EQ(aclrtRecordEvent(event, head), ACL_SUCCESS);
    ASSERT_EQ(aclrtStreamWaitEvent(comm, event), ACL_SUCCESS);
    aclmdlRI joined{};
    ASSERT_TRUE(QueryCapturingModel(reinterpret_cast<uint64_t>(comm), &joined));
    EXPECT_EQ(joined, model);
    ASSERT_EQ(aclrtRecordEvent(event, comm), ACL_SUCCESS);
    ASSERT_EQ(aclrtStreamWaitEvent(head, event), ACL_SUCCESS);
    std::vector<sim::operation::OpTaskTab> rows;
    ASSERT_EQ(sim::operation::QueryAllOpTasks(rows, false), 0);
    ASSERT_EQ(rows.size(), 4U);
    for (size_t i = 0; i < rows.size(); ++i) {
        auto task = Decode(rows[i]);
        EXPECT_EQ(task.taskType, i % 2 ? HccLTaskMetaType::EVENT_WAIT : HccLTaskMetaType::EVENT_RECORD);
        EXPECT_EQ(task.taskData.event.eventId, reinterpret_cast<uint64_t>(event));
        EXPECT_EQ(task.taskData.event.recordSeq, 1 + i / 2);
        EXPECT_EQ(task.streamId, reinterpret_cast<uint64_t>(i == 0 || i == 3 ? head : comm));
    }
    DrainRunner();
    ASSERT_EQ(aclmdlRICaptureEnd(head, &model), ACL_SUCCESS);
    for (auto stream : {head, comm, other}) {
        EXPECT_FALSE(QueryCapturingModel(reinterpret_cast<uint64_t>(stream), nullptr));
    }
    ASSERT_EQ(aclmdlRICaptureBegin(head, ACL_MODEL_RI_CAPTURE_MODE_GLOBAL), ACL_SUCCESS);
    ASSERT_EQ(aclmdlRIExecuteAsync(model, other), ACL_SUCCESS);
    ASSERT_EQ(aclmdlRIExecuteAsync(model, nullptr), ACL_SUCCESS);
    ASSERT_EQ(aclmdlRIDestroy(model), ACL_SUCCESS);
    EXPECT_NE(aclmdlRIExecuteAsync(model, head), ACL_SUCCESS);
    EXPECT_TRUE(QueryCapturingModel(reinterpret_cast<uint64_t>(head), nullptr));
    rows.clear();
    ASSERT_EQ(sim::operation::QueryAllOpTasks(rows, false), 0);
    // 4 个原始事件任务，两次回放各有 4 个私有事件任务，只有显式 trigger 有 4 个边界任务。
    ASSERT_EQ(rows.size(), 16U);
    ASSERT_NO_FATAL_FAILURE(DrainRunner());
}

TEST_F(GraphCaptureEventTest, ReplayOrdersCopyOnJoinedStreamAfterProducer)
{
    void* buffer = nullptr;
    ASSERT_EQ(aclrtMalloc(&buffer, 4096, ACL_MEM_MALLOC_NORMAL_ONLY), ACL_SUCCESS);
    auto* src = static_cast<uint8_t*>(buffer);
    auto* mid = src + 64;
    auto* dst = src + 128;
    {
        // 主机参数只在本作用域有效，回放只能使用已解析的拷贝信息。
        uint64_t args[13]{
            reinterpret_cast<uintptr_t>(src), reinterpret_cast<uintptr_t>(mid), 0, 0, 0, 64, 1, 1, 1, 32, 1, 4};
        aclrtPlaceHolderInfo tiling{24, 40};
        ASSERT_EQ(
            sim::ComputeCopyLaunch({sim::ComputeCopyKernel::TensorMove, 4}, 4, 1, head, args, sizeof(args), &tiling, 1),
            ACL_SUCCESS);
    }
    ASSERT_EQ(aclrtRecordEvent(event, head), ACL_SUCCESS);
    ASSERT_EQ(aclrtStreamWaitEvent(comm, event), ACL_SUCCESS);
    ASSERT_EQ(aclrtMemcpyAsync(dst, 1, mid, 1, ACL_MEMCPY_DEVICE_TO_DEVICE, comm), ACL_SUCCESS);
    aclmdlRI model{};
    ASSERT_EQ(aclmdlRICaptureEnd(head, &model), ACL_SUCCESS);
    ASSERT_NO_FATAL_FAILURE(DrainRunner());
    ASSERT_EQ(aclrtDestroyEvent(event), ACL_SUCCESS);
    for (uint8_t value : {7, 9}) {
        ASSERT_EQ(aclrtMemcpy(src, 1, &value, 1, ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS);
        ASSERT_EQ(aclmdlRIExecuteAsync(model, other), ACL_SUCCESS);
        std::vector<sim::operation::OpTaskTab> rows;
        ASSERT_EQ(sim::operation::QueryAllOpTasks(rows, true), 0);
        ASSERT_EQ(rows.size(), 8U);
        EXPECT_EQ(Decode(rows[2]).taskType, HccLTaskMetaType::MEM_CPY);
        EXPECT_EQ(Decode(rows[3]).taskType, HccLTaskMetaType::EVENT_RECORD);
        EXPECT_EQ(Decode(rows[4]).taskType, HccLTaskMetaType::EVENT_WAIT);
        EXPECT_EQ(Decode(rows[5]).taskType, HccLTaskMetaType::MEM_CPY);
        EXPECT_EQ(Decode(rows[3]).taskData.event.eventId, Decode(rows[4]).taskData.event.eventId);
        ASSERT_NO_FATAL_FAILURE(DrainRunner());
        uint8_t result{};
        ASSERT_EQ(aclrtMemcpy(&result, 1, dst, 1, ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS);
        EXPECT_EQ(value, result);
    }
    EXPECT_EQ(aclmdlRIDestroy(model), ACL_SUCCESS);
    EXPECT_EQ(aclrtFree(buffer), ACL_SUCCESS);
}

TEST_F(GraphCaptureEventTest, ReusedCaptureReadsLiveBuffersInSubmissionOrder)
{
    const auto stream = reinterpret_cast<uint64_t>(comm);
    EXPECT_FALSE(graph::AddTaskToModel(stream, [] {
        return false;
    })); // 尚未加入捕获。
    ASSERT_EQ(aclrtRecordEvent(event, head), ACL_SUCCESS);
    ASSERT_EQ(aclrtStreamWaitEvent(comm, event), ACL_SUCCESS);
    int input = 1;
    std::vector<int> calls;
    for (int offset : {0, 1}) {
        ASSERT_TRUE(graph::AddTaskToModel(stream, [&, offset] {
            calls.push_back(input + offset);
            return true;
        }));
    }
    aclmdlRI model{};
    ASSERT_EQ(aclmdlRICaptureEnd(head, &model), ACL_SUCCESS);
    EXPECT_FALSE(graph::AddTaskToModel(stream, [] {
        return false;
    })); // 结束捕获时已解除绑定。
    DrainRunner();
    EXPECT_TRUE(calls.empty());
    for (int value : {10, 20}) {
        input = value;
        ASSERT_EQ(aclmdlRIExecuteAsync(model, other), ACL_SUCCESS);
    }
    EXPECT_EQ(calls, (std::vector<int>{10, 11, 20, 21}));
    ASSERT_EQ(aclmdlRIDestroy(model), ACL_SUCCESS);
    EXPECT_NE(aclmdlRIExecuteAsync(model, other), ACL_SUCCESS);
}

class CapturedOpTest : public GraphCaptureEventTest {
protected:
    uint64_t commId{};

    void SetUp() override
    {
        ASSERT_NO_FATAL_FAILURE(GraphCaptureEventTest::SetUp());
        sim::runtime::Communicator communicator{};
        std::memcpy(communicator.comm_id, "capture", sizeof("capture"));
        communicator.device_id = deviceId;
        communicator.rank_size = 2;
        commId = runnerdb_test::InsertRecord(communicator);
        ASSERT_NE(commId, 0U);
    }

    void BeginOp(aclrtStream stream, sim::operation::OpDetailTab& detail)
    {
        detail.pid = getpid();
        detail.commId = commId;
        detail.deviceId = deviceId;
        detail.rankSize = 2;
        detail.streamId = reinterpret_cast<uint64_t>(stream);
        sim::operation::OpMemInfoTab mem{};
        mem.inputSize = mem.outputSize = 100;
        ASSERT_EQ(graph::RecordOp(detail, mem), 0);
        EXPECT_EQ(sim::operation::GetCurOpIter(), detail.opIter);
    }

    void Record(aclrtStream stream, sim::operation::OpDetailTab& detail)
    {
        ASSERT_NO_FATAL_FAILURE(BeginOp(stream, detail));
        ASSERT_EQ(sim::operation::AssignOpEndSeq(detail.id), 0);
        sim::operation::RestoreOpContext({});
    }
};

TEST_F(CapturedOpTest, UnreplayedCaptureKeepsIterationButIsExcludedFromExecutionIndex)
{
    sim::operation::OpDetailTab first{}, captured{}, eager{};
    ASSERT_NO_FATAL_FAILURE(Record(other, first));
    ASSERT_EQ(aclrtRecordEvent(event, head), ACL_SUCCESS);
    ASSERT_EQ(aclrtStreamWaitEvent(comm, event), ACL_SUCCESS);
    ASSERT_NO_FATAL_FAILURE(Record(comm, captured));
    aclmdlRI model{};
    ASSERT_EQ(aclmdlRICaptureEnd(head, &model), ACL_SUCCESS);
    std::vector<sim::operation::OpExecutionIndexEntry> entries;
    ASSERT_EQ(sim::operation::QueryOpExecutionIndexEntries(entries), 0);
    ASSERT_EQ(entries.size(), 1U);
    EXPECT_EQ(entries.front().opDetailId, first.id);
    ASSERT_EQ(aclmdlRIDestroy(model), ACL_SUCCESS);

    ASSERT_NO_FATAL_FAILURE(Record(comm, eager));
    ASSERT_EQ(sim::operation::QueryOpExecutionIndexEntries(entries), 0);
    ASSERT_EQ(entries.size(), 2U);
    EXPECT_EQ(entries.back().opDetailId, eager.id);
    EXPECT_EQ(captured.opIter, first.opIter + 1);
    EXPECT_EQ(entries.back().opIter, captured.opIter + 1);
    sim::operation::CompositeOpDetail op{};
    EXPECT_NE(sim::operation::QueryCompositeOpDetailById(eager.id, op), 0);
}

TEST_F(CapturedOpTest, FirstReplayOnlyClearsCaptureFlagAndPreservesNestedOrder)
{
    using namespace sim::operation;
    OpDetailTab outer{}, inner{}, eager{};
    ASSERT_NO_FATAL_FAILURE(BeginOp(head, outer));
    const auto saved = SaveOpContext();
    ASSERT_NO_FATAL_FAILURE(BeginOp(head, inner));
    ASSERT_EQ(inner.opIter, outer.opIter + 1);
    ASSERT_EQ(AssignOpEndSeq(inner.id), 0);
    RestoreOpContext(saved);
    ASSERT_EQ(AssignOpEndSeq(outer.id), 0);
    RestoreOpContext({});
    aclmdlRI model{};
    ASSERT_EQ(aclmdlRICaptureEnd(head, &model), ACL_SUCCESS);
    ASSERT_NO_FATAL_FAILURE(Record(head, eager));
    EXPECT_EQ(eager.opIter, inner.opIter + 1);
    ASSERT_EQ(QueryOpDetailById(inner.id, inner), 0);
    ASSERT_EQ(QueryOpDetailById(outer.id, outer), 0);
    ASSERT_NE(inner.endSeq, 0U);
    ASSERT_LT(inner.endSeq, outer.endSeq);

    ASSERT_EQ(aclmdlRIExecuteAsync(model, other), ACL_SUCCESS);
    ASSERT_NO_FATAL_FAILURE(DrainRunner());
    ASSERT_EQ(aclmdlRIDestroy(model), ACL_SUCCESS);
    for (const auto* captured : {&inner, &outer}) {
        EXPECT_EQ(captured->captureOnly, 1U);
        OpDetailTab active{};
        ASSERT_EQ(QueryOpDetailById(captured->id, active), 0);
        EXPECT_EQ(active.captureOnly, 0U);
        EXPECT_EQ(active.opIter, captured->opIter);
        EXPECT_EQ(active.endSeq, captured->endSeq);
        EXPECT_EQ(active.syncIter, captured->syncIter);
    }
}

TEST_F(CapturedOpTest, ReplayWithoutAnyOperatorActionStillRequiresTasksEveryRound)
{
    sim::operation::OpDetailTab detail{};
    ASSERT_NO_FATAL_FAILURE(Record(head, detail));
    aclmdlRI model{};
    ASSERT_EQ(aclmdlRICaptureEnd(head, &model), ACL_SUCCESS);
    ASSERT_EQ(aclmdlRIExecuteAsync(model, other), ACL_SUCCESS);
    ASSERT_EQ(aclmdlRIExecuteAsync(model, other), ACL_SUCCESS);
    ASSERT_NO_FATAL_FAILURE(DrainRunner());
    ASSERT_EQ(aclmdlRIDestroy(model), ACL_SUCCESS);
    std::vector<sim::operation::OpExecutionIndexEntry> entries;
    ASSERT_EQ(sim::operation::QueryOpExecutionIndexEntries(entries), 0);
    ASSERT_EQ(entries.size(), 2U);
    EXPECT_EQ(entries.front().opDetailId, detail.id);
    EXPECT_EQ(entries.back().opIter, entries.front().opIter + 1);
    for (const auto& entry : entries) {
        sim::operation::CompositeOpDetail op{};
        EXPECT_NE(sim::operation::QueryCompositeOpDetailById(entry.opDetailId, op), 0);
    }
}

TEST_F(CapturedOpTest, FailedFirstReplayKeepsOperatorVisibleAfterDestroy)
{
    sim::operation::OpDetailTab detail{};
    ASSERT_NO_FATAL_FAILURE(BeginOp(head, detail));
    ASSERT_TRUE(graph::AddTaskToModel(detail.streamId, [] {
        return false;
    }));
    ASSERT_EQ(sim::operation::AssignOpEndSeq(detail.id), 0);
    sim::operation::RestoreOpContext({});
    aclmdlRI model{};
    ASSERT_EQ(aclmdlRICaptureEnd(head, &model), ACL_SUCCESS);
    EXPECT_NE(aclmdlRIExecuteAsync(model, other), ACL_SUCCESS);
    EXPECT_EQ(aclmdlRIDestroy(model), ACL_SUCCESS);
    std::vector<sim::operation::OpExecutionIndexEntry> entries;
    ASSERT_EQ(sim::operation::QueryOpExecutionIndexEntries(entries), 0);
    ASSERT_EQ(entries.size(), 1U);
    EXPECT_EQ(entries.front().opDetailId, detail.id);
    sim::operation::CompositeOpDetail op{};
    EXPECT_NE(sim::operation::QueryCompositeOpDetailById(detail.id, op), 0);
}

TEST_F(CapturedOpTest, FailedSecondReplayKeepsUnreachedOperatorVisible)
{
    using namespace sim::operation;
    int rounds = 0;
    int completed = 0;
    OpDetailTab first{}, second{};
    ASSERT_NO_FATAL_FAILURE(BeginOp(head, first));
    ASSERT_TRUE(graph::AddTaskToModel(first.streamId, [&] {
        return ++rounds == 1;
    }));
    ASSERT_EQ(AssignOpEndSeq(first.id), 0);
    RestoreOpContext({});
    ASSERT_NO_FATAL_FAILURE(BeginOp(head, second));
    ASSERT_TRUE(graph::AddTaskToModel(second.streamId, [&] {
        ++completed;
        return true;
    }));
    ASSERT_EQ(AssignOpEndSeq(second.id), 0);
    RestoreOpContext({});
    aclmdlRI model{};
    ASSERT_EQ(aclmdlRICaptureEnd(head, &model), ACL_SUCCESS);
    ASSERT_EQ(aclmdlRIExecuteAsync(model, other), ACL_SUCCESS);
    ASSERT_NO_FATAL_FAILURE(DrainRunner());
    EXPECT_NE(aclmdlRIExecuteAsync(model, other), ACL_SUCCESS);
    ASSERT_EQ(aclmdlRIDestroy(model), ACL_SUCCESS);
    EXPECT_EQ(completed, 1);
    std::vector<OpExecutionIndexEntry> entries;
    ASSERT_EQ(QueryOpExecutionIndexEntries(entries), 0);
    ASSERT_EQ(entries.size(), 4U);
    EXPECT_EQ(entries.back().opIter, second.opIter + 2);
    CompositeOpDetail op{};
    EXPECT_NE(QueryCompositeOpDetailById(entries.back().opDetailId, op), 0);
}

TEST_F(GraphCaptureEventTest, ReplaySharesOneOpPerRoundAndRestoresCaller)
{
    sim::runtime::Communicator communicator{};
    std::memcpy(communicator.comm_id, "replay", sizeof("replay"));
    communicator.device_id = deviceId;
    communicator.rank_size = 1;
    sim::operation::OpDetailTab detail{};
    detail.commId = runnerdb_test::InsertRecord(communicator);
    ASSERT_NE(detail.commId, 0U);
    detail.deviceId = deviceId;
    detail.streamId = reinterpret_cast<uint64_t>(head);
    sim::operation::OpMemInfoTab mem{};
    ASSERT_EQ(graph::RecordOp(detail, mem), 0);

    std::vector<sim::operation::OpContextSnapshot> launches;
    const auto caller = sim::runtime::g_cur_comm_key;
    sim::runtime::g_cur_comm_key = detail.commId;
    auto launch = [&] {
        EXPECT_EQ(sim::runtime::g_cur_comm_key, detail.commId);
        launches.push_back(sim::operation::SaveOpContext());
        return true;
    };
    EXPECT_TRUE(graph::AddTaskToModel(detail.streamId, launch));
    EXPECT_TRUE(graph::AddTaskToModel(detail.streamId, launch));
    sim::runtime::g_cur_comm_key = caller;
    // 非 D2D 动作即使没有通信域，也应继承当前算子以及下一轮重建的上下文。
    ASSERT_EQ(caller, 0U);
    std::vector<sim::operation::OpContextSnapshot> withoutComm;
    ASSERT_TRUE(graph::AddTaskToModel(detail.streamId, [&] {
        EXPECT_EQ(sim::runtime::g_cur_comm_key, 0U);
        withoutComm.push_back(sim::operation::SaveOpContext());
        return true;
    }));
    sim::operation::RestoreOpContext({});
    aclmdlRI model{};
    ASSERT_EQ(aclmdlRICaptureEnd(head, &model), ACL_SUCCESS);
    for (int i = 0; i < 4; ++i) {
        ASSERT_EQ(aclmdlRIExecuteAsync(model, other), ACL_SUCCESS);
        EXPECT_EQ(sim::runtime::g_cur_comm_key, caller);
        EXPECT_EQ(sim::operation::SaveOpContext().opDetailId, 0U);
    }
    ASSERT_EQ(launches.size(), 8U);
    ASSERT_EQ(withoutComm.size(), 4U);
    for (size_t i = 0; i < withoutComm.size(); ++i) {
        EXPECT_EQ(withoutComm[i].opDetailId, launches[2 * i].opDetailId);
        EXPECT_EQ(withoutComm[i].opMemId, launches[2 * i].opMemId);
        EXPECT_EQ(withoutComm[i].opIter, launches[2 * i].opIter);
    }
    EXPECT_EQ(launches[0].opDetailId, detail.id);
    EXPECT_EQ(launches[1].opDetailId, detail.id);
    EXPECT_NE(launches[2].opDetailId, detail.id);
    EXPECT_EQ(launches[2].opDetailId, launches[3].opDetailId);
    EXPECT_NE(launches[2].opMemId, mem.id);
    EXPECT_EQ(launches[2].opMemId, launches[3].opMemId);
    EXPECT_EQ(launches[2].opIter, detail.opIter + 1);
    std::set<uint32_t> details;
    std::set<uint64_t> memories;
    for (size_t i = 0; i < 4; ++i) {
        const auto& first = launches.at(2 * i);
        EXPECT_EQ(first.opIter, detail.opIter + i);
        EXPECT_EQ(first.opDetailId, launches.at(2 * i + 1).opDetailId);
        EXPECT_TRUE(details.insert(first.opDetailId).second);
        EXPECT_TRUE(memories.insert(first.opMemId).second);
    }
    ASSERT_NO_FATAL_FAILURE(DrainRunner());
    EXPECT_EQ(aclmdlRIDestroy(model), ACL_SUCCESS);
}

TEST_F(GraphCaptureEventTest, PartialCaptureReplayCannotBeRetried)
{
    const auto stream = reinterpret_cast<uint64_t>(head);
    int calls = 0;
    graph::AddTaskToModel(stream, [&] {
        ++calls;
        return false;
    });
    graph::AddTaskToModel(stream, [&] {
        ++calls;
        return true;
    });
    aclmdlRI model{};
    ASSERT_EQ(aclmdlRICaptureEnd(head, &model), ACL_SUCCESS);
    EXPECT_NE(aclmdlRIExecuteAsync(model, other), ACL_SUCCESS);
    EXPECT_NE(aclmdlRIExecuteAsync(model, other), ACL_SUCCESS);
    EXPECT_EQ(calls, 1);
    EXPECT_EQ(aclmdlRIDestroy(model), ACL_SUCCESS);
}

// 注册 Runner 但手动控制其推进。缩短无进展的超时，防止缺少同步时的回归测试卡住。
class ModelWaitTest : public GraphCaptureEventTest {
protected:
    aclmdlRI model{};
    bool hadTimeout = false;
    std::string oldTimeout;

    void SetUp() override
    {
        if (const auto* timeout = std::getenv("HCCL_EXEC_TIMEOUT")) {
            hadTimeout = true;
            oldTimeout = timeout;
        }
        ASSERT_EQ(setenv("HCCL_EXEC_TIMEOUT", "1", 1), 0);
        ASSERT_NO_FATAL_FAILURE(GraphCaptureEventTest::SetUp());
        ASSERT_EQ(aclmdlRICaptureEnd(head, &model), ACL_SUCCESS);
        sim::runtime::Plugin plugin{};
        std::strcpy(plugin.tag, "runner");
        ASSERT_NE(runnerdb_test::InsertRecord(plugin), 0U);
    }

    void TearDown() override
    {
        GraphCaptureEventTest::TearDown();
        if (hadTimeout) {
            setenv("HCCL_EXEC_TIMEOUT", oldTimeout.c_str(), 1);
        } else {
            unsetenv("HCCL_EXEC_TIMEOUT");
        }
    }
};

TEST_F(ModelWaitTest, DeviceSyncCoversSubmittedWaitButNotNextReplay)
{
    ASSERT_EQ(aclmdlRIExecuteAsync(model, comm), ACL_SUCCESS);
    EXPECT_EQ(aclrtSynchronizeDeviceWithTimeout(0), ACL_ERROR_RT_STREAM_SYNC_TIMEOUT);
    ASSERT_NO_FATAL_FAILURE(DrainRunner());
    ASSERT_EQ(aclrtSynchronizeDeviceWithTimeout(1000), ACL_SUCCESS);
    ASSERT_EQ(aclmdlRIExecuteAsync(model, comm), ACL_SUCCESS);
    EXPECT_EQ(aclrtSynchronizeDeviceWithTimeout(0), ACL_ERROR_RT_STREAM_SYNC_TIMEOUT);
    ASSERT_NO_FATAL_FAILURE(DrainRunner());
    EXPECT_EQ(aclrtSynchronizeDevice(), ACL_SUCCESS);
    EXPECT_EQ(aclmdlRIDestroy(model), ACL_SUCCESS);
}

TEST_F(ModelWaitTest, TriggerChangeWaitsForLaterWorkOnPreviousStream)
{
    ASSERT_EQ(aclmdlRIExecuteAsync(model, comm), ACL_SUCCESS);
    ASSERT_NO_FATAL_FAILURE(DrainRunner());
    ASSERT_EQ(aclrtSynchronizeDeviceWithTimeout(1000), ACL_SUCCESS);
    // 设备同步只覆盖调用时已有的任务。切换触发流要等原流，包含随后提交的 Event。
    ASSERT_EQ(aclrtRecordEvent(event, comm), ACL_SUCCESS);
    EXPECT_NE(aclmdlRIExecuteAsync(model, other), ACL_SUCCESS);
    std::vector<sim::operation::OpTaskTab> pending;
    ASSERT_EQ(sim::operation::QueryAllOpTasks(pending, true), 0);
    ASSERT_EQ(pending.size(), 1U);
    EXPECT_EQ(Decode(pending.front()).taskType, HccLTaskMetaType::EVENT_RECORD);
    ASSERT_NO_FATAL_FAILURE(DrainRunner());
    EXPECT_EQ(aclmdlRIDestroy(model), ACL_SUCCESS);
}

TEST_F(ModelWaitTest, DestroyWaitsForLaterWorkOnLastTrigger)
{
    ASSERT_EQ(aclmdlRIExecuteAsync(model, comm), ACL_SUCCESS);
    ASSERT_NO_FATAL_FAILURE(DrainRunner());
    ASSERT_EQ(aclrtRecordEvent(event, comm), ACL_SUCCESS);
    EXPECT_NE(aclmdlRIDestroy(model), ACL_SUCCESS);
    ASSERT_NO_FATAL_FAILURE(DrainRunner());
    EXPECT_EQ(aclmdlRIDestroy(model), ACL_SUCCESS);
}

TEST_F(ModelWaitTest, DestroyCannotReleaseNotifyBeforeLastWait)
{
    ASSERT_EQ(aclmdlRIExecuteAsync(model, comm), ACL_SUCCESS);
    EXPECT_NE(aclmdlRIDestroy(model), ACL_SUCCESS);
    ASSERT_NO_FATAL_FAILURE(DrainRunner());
    EXPECT_EQ(aclmdlRIDestroy(model), ACL_SUCCESS);
}

TEST_F(ModelWaitTest, TriggerChangeCannotReuseUnconsumedNotify)
{
    ASSERT_EQ(aclmdlRIExecuteAsync(model, comm), ACL_SUCCESS);
    EXPECT_NE(aclmdlRIExecuteAsync(model, other), ACL_SUCCESS);
    ASSERT_NO_FATAL_FAILURE(DrainRunner());
    EXPECT_EQ(aclmdlRIDestroy(model), ACL_SUCCESS);
}

TEST_F(ModelWaitTest, SyncExecuteCannotReturnSuccessBeforeRunner)
{
    EXPECT_NE(rtModelExecuteSync(model, comm, 0, -1), RT_ERROR_NONE);
    EXPECT_NE(aclmdlRIDestroy(model), ACL_SUCCESS);
    ASSERT_NO_FATAL_FAILURE(DrainRunner());
    EXPECT_EQ(aclmdlRIDestroy(model), ACL_SUCCESS);
}

TEST_F(ModelWaitTest, LegacyModelWithoutEndTaskMustWaitForTriggerBeforeSubmittingWork)
{
    rtModel_t legacy{};
    ASSERT_EQ(rtModelCreate(&legacy, 0), RT_ERROR_NONE);
    ASSERT_EQ(rtModelBindStream(legacy, comm, 0), RT_ERROR_NONE);
    int launches = 0;
    ASSERT_TRUE(graph::AddTaskToModel(reinterpret_cast<uint64_t>(comm), [&] {
        ++launches;
        return true;
    }));
    ASSERT_EQ(rtModelLoadComplete(legacy), RT_ERROR_NONE);
    ASSERT_EQ(aclrtRecordEvent(event, other), ACL_SUCCESS);
    EXPECT_NE(aclmdlRIExecuteAsync(legacy, other), ACL_SUCCESS);
    EXPECT_EQ(launches, 0);
    ASSERT_NO_FATAL_FAILURE(DrainRunner());
    EXPECT_EQ(rtModelDestroy(legacy), RT_ERROR_NONE);
    EXPECT_EQ(aclmdlRIDestroy(model), ACL_SUCCESS);
}

TEST_F(ModelWaitTest, SyncExecuteWithoutTriggerStillWaitsForModelWork)
{
    aclmdlRI ge{};
    ASSERT_EQ(aclmdlRIBuildBegin(&ge, 0), ACL_SUCCESS);
    ASSERT_EQ(aclmdlRIBindStream(ge, comm, ACL_MODEL_STREAM_FLAG_HEAD), ACL_SUCCESS);
    ASSERT_EQ(aclrtRecordEvent(event, comm), ACL_SUCCESS);
    ASSERT_EQ(aclmdlRIEndTask(ge, comm), ACL_SUCCESS);
    ASSERT_EQ(aclmdlRIBuildEnd(ge, nullptr), ACL_SUCCESS);
    EXPECT_NE(aclmdlRIExecute(ge, -1), ACL_SUCCESS);
    ASSERT_NO_FATAL_FAILURE(DrainRunner());
    EXPECT_EQ(aclmdlRIDestroy(ge), ACL_SUCCESS);
    EXPECT_EQ(aclmdlRIDestroy(model), ACL_SUCCESS);
}

TEST_F(GraphCaptureEventTest, PendingTriggerWorkBlocksExecutionButAllowsSubmission)
{
    sim::runtime::Plugin plugin{};
    std::strcpy(plugin.tag, "runner");
    ASSERT_NE(runnerdb_test::InsertRecord(plugin), 0U);
    aclmdlRI model{};
    ASSERT_EQ(aclmdlRICaptureEnd(head, &model), ACL_SUCCESS);
    ASSERT_EQ(aclrtRecordEvent(event, other), ACL_SUCCESS);
    ASSERT_EQ(aclmdlRIExecuteAsync(model, other), ACL_SUCCESS);
    ASSERT_EQ(aclrtStreamWaitEvent(other, event), ACL_SUCCESS);
    loader::Loader loader;
    VirtualRunTime::SequentialExecutorV2 executor(loader);
    std::vector<sim::operation::OpTaskTab> rows;
    ASSERT_EQ(executor.Execute(), HcclSim::HcclVmResult::HCCL_SIM_SUCCESS);
    ASSERT_EQ(sim::operation::QueryAllOpTasks(rows, false), 0);
    ASSERT_EQ(rows.size(), 6U);
    EXPECT_TRUE(rows[0].isDone);
    EXPECT_FALSE(rows[1].isDone);
    EXPECT_FALSE(rows[2].isDone);
    EXPECT_EQ(Decode(rows[1]).taskData.modelExec.role, ModelExecTask::START);
    EXPECT_EQ(Decode(rows[2]).taskData.modelExec.role, ModelExecTask::START_SUB);
    EXPECT_EQ(Decode(rows[3]).taskType, HccLTaskMetaType::NOTIFY_RECORD);
    EXPECT_EQ(Decode(rows[4]).taskType, HccLTaskMetaType::NOTIFY_WAIT);
    EXPECT_EQ(Decode(rows[3]).taskData.notify.notifyId, Decode(rows[4]).taskData.notify.notifyId);
    for (int i = 0; i < 6; ++i) {
        ASSERT_EQ(executor.Execute(), HcclSim::HcclVmResult::HCCL_SIM_SUCCESS);
    }
    rows.clear();
    ASSERT_EQ(sim::operation::QueryAllOpTasks(rows, true), 0);
    EXPECT_TRUE(rows.empty());
    EXPECT_EQ(aclmdlRIDestroy(model), ACL_SUCCESS);
}

TEST_F(GraphCaptureEventTest, TriggerCopyGraphCopyAndConsumerStayOrderedAcrossThreeReplays)
{
    void* memory = nullptr;
    ASSERT_EQ(aclrtMalloc(&memory, 4096, ACL_MEM_MALLOC_NORMAL_ONLY), ACL_SUCCESS);
    auto* data = static_cast<uint8_t*>(memory);
    const uint8_t inputs[] = {7, 19, 42};
    ASSERT_EQ(aclrtMemcpy(data, 3, inputs, 3, ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS);
    constexpr auto d2d = ACL_MEMCPY_DEVICE_TO_DEVICE;
    ASSERT_EQ(aclrtMemcpyAsync(data + 32, 1, data + 16, 1, d2d, head), ACL_SUCCESS);
    aclmdlRI model{};
    ASSERT_EQ(aclmdlRICaptureEnd(head, &model), ACL_SUCCESS);
    // 先提交三轮，复用图内输入输出。若 START 或 EndGraph 任一方向缺边，结果会错轮。
    for (size_t i = 0; i < 3; ++i) {
        ASSERT_EQ(aclrtMemcpyAsync(data + 16, 1, data + i, 1, d2d, other), ACL_SUCCESS);
        ASSERT_EQ(aclmdlRIExecuteAsync(model, other), ACL_SUCCESS);
        ASSERT_EQ(aclrtMemcpyAsync(data + 48 + i, 1, data + 32, 1, d2d, other), ACL_SUCCESS);
    }
    ASSERT_NO_FATAL_FAILURE(DrainRunner());
    uint8_t results[3]{};
    ASSERT_EQ(aclrtMemcpy(results, 3, data + 48, 3, ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS);
    for (size_t i = 0; i < 3; ++i) {
        EXPECT_EQ(inputs[i], results[i]);
    }
    EXPECT_EQ(aclmdlRIDestroy(model), ACL_SUCCESS);
    EXPECT_EQ(aclrtFree(memory), ACL_SUCCESS);
}

TEST_F(GraphCaptureEventTest, CaptureAcceptsOnlyOneWaitPerRecordGeneration)
{
    ASSERT_EQ(aclrtRecordEvent(event, head), ACL_SUCCESS);
    ASSERT_EQ(aclrtStreamWaitEvent(comm, event), ACL_SUCCESS);
    EXPECT_NE(aclrtStreamWaitEvent(other, event), ACL_SUCCESS);
    EXPECT_FALSE(graph::ShouldDeferTaskToModel(reinterpret_cast<uint64_t>(other)));
    ASSERT_EQ(aclrtRecordEvent(event, head), ACL_SUCCESS);
    ASSERT_EQ(aclrtStreamWaitEvent(other, event), ACL_SUCCESS);
    ASSERT_NO_FATAL_FAILURE(DrainRunner());
}

TEST_F(GraphCaptureEventTest, PrivateEventHistoryRemainsAfterQueuedWaitCompletes)
{
    ASSERT_EQ(aclrtRecordEvent(event, head), ACL_SUCCESS);
    ASSERT_EQ(aclrtStreamWaitEvent(comm, event), ACL_SUCCESS);
    ASSERT_EQ(aclrtRecordEvent(event, comm), ACL_SUCCESS);
    ASSERT_EQ(aclrtStreamWaitEvent(head, event), ACL_SUCCESS);
    aclmdlRI model{};
    ASSERT_EQ(aclmdlRICaptureEnd(head, &model), ACL_SUCCESS);
    ASSERT_EQ(aclmdlRIExecuteAsync(model, other), ACL_SUCCESS);
    std::vector<sim::operation::OpTaskTab> rows;
    ASSERT_EQ(sim::operation::QueryAllOpTasks(rows, false), 0);
    ASSERT_EQ(rows.size(), 12U);
    auto id = Decode(rows.at(6)).taskData.event.eventId;
    const auto queued = sim::runtime::Db::GetById<sim::runtime::Event>(id);
    ASSERT_TRUE(queued.ok());
    EXPECT_EQ(queued->lifecycle, sim::runtime::EVENT_DESTROYED);
    ASSERT_NO_FATAL_FAILURE(DrainRunner());
    const auto done = sim::runtime::Db::GetById<sim::runtime::Event>(id);
    ASSERT_TRUE(done.ok());
    EXPECT_EQ(done->lifecycle, sim::runtime::EVENT_DESTROYED);
    EXPECT_EQ(done->latest_completed_record_seq, 1U);
    EXPECT_EQ(done->completed_wait_count, 1U);
    EXPECT_EQ(aclmdlRIDestroy(model), ACL_SUCCESS);
}

TEST_F(GraphCaptureEventTest, EventMembershipExpiresOnEndAndCannotMergeCaptures)
{
    aclmdlRI first{}, second{};
    ASSERT_EQ(aclmdlRICaptureBegin(other, ACL_MODEL_RI_CAPTURE_MODE_GLOBAL), ACL_SUCCESS);
    ASSERT_EQ(aclrtRecordEvent(event, head), ACL_SUCCESS);
    EXPECT_NE(aclrtStreamWaitEvent(other, event), ACL_SUCCESS);
    ASSERT_EQ(aclmdlRICaptureEnd(head, &first), ACL_SUCCESS);
    ASSERT_EQ(aclrtStreamWaitEvent(comm, event), ACL_SUCCESS);
    EXPECT_FALSE(QueryCapturingModel(reinterpret_cast<uint64_t>(comm), nullptr));
    ASSERT_EQ(aclmdlRICaptureEnd(other, &second), ACL_SUCCESS);
    EXPECT_NE(first, second);
    EXPECT_EQ(aclmdlRIDestroy(first), ACL_SUCCESS);
    EXPECT_EQ(aclmdlRIDestroy(second), ACL_SUCCESS);
    DrainRunner();
}

TEST_F(GraphCaptureEventTest, GeneralCtrlRejectsNonMemcpyTypes)
{
    uintptr_t args[7]{};
    for (uint32_t type = 1; type <= RT_GNL_CTRL_TYPE_MAX; ++type) {
        EXPECT_EQ(rtGeneralCtrl(args, 7, type), ACL_ERROR_RT_FEATURE_NOT_SUPPORT) << "type=" << type;
    }
    EXPECT_EQ(rtGeneralCtrl(nullptr, 0, UINT32_MAX), ACL_ERROR_RT_FEATURE_NOT_SUPPORT);
    ExpectNoTasks();
}

TEST_F(GraphCaptureEventTest, SuperKernelOptimizePreservesBothDirectCopiesAcrossReplays)
{
    void* memory{};
    ASSERT_EQ(aclrtMalloc(&memory, 4096, ACL_MEM_MALLOC_NORMAL_ONLY), ACL_SUCCESS);
    auto* src = static_cast<uint8_t*>(memory);
    auto* mid = src + 64;
    auto* dst = src + 128;
    uintptr_t args[]
        = {reinterpret_cast<uintptr_t>(mid),  1, reinterpret_cast<uintptr_t>(src), 1, RT_MEMCPY_DEVICE_TO_DEVICE,
           reinterpret_cast<uintptr_t>(head), 0};
    ASSERT_EQ(rtGeneralCtrl(args, 7, RT_GNL_CTRL_TYPE_MEMCPY_ASYNC_CFG), RT_ERROR_NONE);
    ASSERT_EQ(rtMemcpyAsyncWithCfg(dst, 1, mid, 1, RT_MEMCPY_DEVICE_TO_DEVICE, head, 0), RT_ERROR_NONE);
    aclmdlRI model{};
    ASSERT_EQ(aclmdlRICaptureEnd(head, &model), ACL_SUCCESS);
    ASSERT_EQ(aclskOptimize(model, nullptr), ACL_SUCCESS);
    ExpectNoTasks();

    for (uint8_t value : {1, 2, 3}) {
        ASSERT_EQ(aclrtMemset(memory, 4096, 0, 4096), ACL_SUCCESS);
        ASSERT_EQ(aclrtMemcpy(src, 1, &value, 1, ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS);
        ASSERT_EQ(aclmdlRIExecuteAsync(model, other), ACL_SUCCESS);
        std::vector<sim::operation::OpTaskTab> pending;
        ASSERT_EQ(sim::operation::QueryAllOpTasks(pending, true), 0);
        ASSERT_EQ(pending.size(), 6U); // 两条启动任务、两次 D2D、完成 Notify 的 Record 和 Wait。
        uint8_t result = 0;
        ASSERT_EQ(aclrtMemcpy(&result, 1, dst, 1, ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS);
        EXPECT_EQ(result, 0U);
        ASSERT_NO_FATAL_FAILURE(DrainRunner());
        ASSERT_EQ(aclrtMemcpy(&result, 1, dst, 1, ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS);
        EXPECT_EQ(result, value);
    }
    EXPECT_EQ(aclmdlRIDestroy(model), ACL_SUCCESS);
    EXPECT_EQ(aclskOptimize(model, nullptr), ACL_ERROR_INVALID_PARAM);
    EXPECT_EQ(aclrtFree(memory), ACL_SUCCESS);
}

TEST_F(GraphCaptureEventTest, EmptyConfiguredCopyDoesNotRequireStreamOrDeviceSlots)
{
    uintptr_t args[] = {0, 0, 0, 0, RT_MEMCPY_ADDR_DEVICE_TO_DEVICE, 0, 0};
    EXPECT_EQ(rtGeneralCtrl(args, 7, RT_GNL_CTRL_TYPE_MEMCPY_ASYNC_CFG), RT_ERROR_NONE);
    ExpectNoTasks();
}

TEST_F(GraphCaptureEventTest, GeneralCtrlRejectsIndirectCopyOutsideModelBuild)
{
    uintptr_t args[] = {0, 1, 0, 1, RT_MEMCPY_ADDR_DEVICE_TO_DEVICE, reinterpret_cast<uintptr_t>(comm), 0};
    EXPECT_EQ(rtGeneralCtrl(args, 7, RT_GNL_CTRL_TYPE_MEMCPY_ASYNC_CFG), ACL_ERROR_RT_FEATURE_NOT_SUPPORT);

    aclmdlRI model{};
    ASSERT_EQ(aclmdlRIBuildBegin(&model, 0), ACL_SUCCESS);
    ASSERT_EQ(aclmdlRIBindStream(model, comm, ACL_MODEL_STREAM_FLAG_HEAD), ACL_SUCCESS);
    ASSERT_EQ(aclmdlRIBuildEnd(model, nullptr), ACL_SUCCESS);
    EXPECT_EQ(rtGeneralCtrl(args, 7, RT_GNL_CTRL_TYPE_MEMCPY_ASYNC_CFG), ACL_ERROR_RT_FEATURE_NOT_SUPPORT);
    ExpectNoTasks();
    EXPECT_EQ(aclmdlRIDestroy(model), ACL_SUCCESS);
}

TEST_F(GraphCaptureEventTest, GeMemcpyReadsDeviceSlotsOnEachExecution)
{
    void* memory{};
    ASSERT_EQ(aclrtMalloc(&memory, 4096, ACL_MEM_MALLOC_NORMAL_ONLY), ACL_SUCCESS);
    const auto base = reinterpret_cast<uintptr_t>(memory);
    aclmdlRI model{};
    ASSERT_EQ(aclmdlRIBuildBegin(&model, 0), ACL_SUCCESS);
    ASSERT_EQ(aclmdlRIBindStream(model, comm, ACL_MODEL_STREAM_FLAG_HEAD), ACL_SUCCESS);
    uintptr_t args[]
        = {base + sizeof(uintptr_t), 1, base, 1, RT_MEMCPY_ADDR_DEVICE_TO_DEVICE, reinterpret_cast<uintptr_t>(comm), 0};
    EXPECT_NE(rtGeneralCtrl(args, 6, RT_GNL_CTRL_TYPE_MEMCPY_ASYNC_CFG), RT_ERROR_NONE);
    ASSERT_EQ(rtGeneralCtrl(args, 7, RT_GNL_CTRL_TYPE_MEMCPY_ASYNC_CFG), RT_ERROR_NONE);
    ASSERT_EQ(aclmdlRIBuildEnd(model, nullptr), ACL_SUCCESS);
    ExpectNoTasks();
    for (uint8_t value : {1, 2}) {
        uintptr_t slots[] = {base + 64U * value, base + 256U * value};
        ASSERT_EQ(
            aclrtMemcpyAsync(memory, sizeof(slots), slots, sizeof(slots), ACL_MEMCPY_HOST_TO_BUF_TO_DEVICE, other),
            ACL_SUCCESS);
        ASSERT_EQ(aclrtMemcpy(reinterpret_cast<void*>(slots[0]), 1, &value, 1, ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS);
        ASSERT_EQ(aclmdlRIExecuteAsync(model, other), ACL_SUCCESS);
        ASSERT_NO_FATAL_FAILURE(DrainRunner());
        uint8_t result = 0;
        ASSERT_EQ(
            aclrtMemcpy(&result, 1, reinterpret_cast<void*>(slots[1]), 1, ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS);
        EXPECT_EQ(result, value);
    }
    EXPECT_EQ(aclmdlRIDestroy(model), ACL_SUCCESS);
    EXPECT_EQ(aclrtFree(memory), ACL_SUCCESS);
}

TEST_F(GraphCaptureEventTest, PendingDeviceSlotWriteMustFinishBeforeHostResolvesAddresses)
{
    void* memory{};
    ASSERT_EQ(aclrtMalloc(&memory, 4096, ACL_MEM_MALLOC_NORMAL_ONLY), ACL_SUCCESS);
    const auto base = reinterpret_cast<uintptr_t>(memory);
    // 槽内旧、新地址都合法。若只依赖 START_SUB，Proxy 会在 Runner 写槽前固化旧地址。
    uintptr_t slots[] = {base + 64, base + 128, base + 256};
    ASSERT_EQ(aclrtMemcpy(memory, sizeof(slots), slots, sizeof(slots), ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS);
    aclmdlRI model{};
    ASSERT_EQ(aclmdlRIBuildBegin(&model, 0), ACL_SUCCESS);
    ASSERT_EQ(aclmdlRIBindStream(model, comm, ACL_MODEL_STREAM_FLAG_HEAD), ACL_SUCCESS);
    uintptr_t args[]
        = {base + sizeof(uintptr_t), 1, base, 1, RT_MEMCPY_ADDR_DEVICE_TO_DEVICE, reinterpret_cast<uintptr_t>(comm), 0};
    ASSERT_EQ(rtGeneralCtrl(args, 7, RT_GNL_CTRL_TYPE_MEMCPY_ASYNC_CFG), RT_ERROR_NONE);
    ASSERT_EQ(aclmdlRIEndTask(model, comm), ACL_SUCCESS);
    ASSERT_EQ(aclmdlRIBuildEnd(model, nullptr), ACL_SUCCESS);
    ASSERT_EQ(
        aclrtMemcpyAsync(
            memory, sizeof(uintptr_t), reinterpret_cast<void*>(base + 2 * sizeof(uintptr_t)), sizeof(uintptr_t),
            ACL_MEMCPY_DEVICE_TO_DEVICE, other),
        ACL_SUCCESS);
    sim::runtime::Plugin plugin{};
    std::strcpy(plugin.tag, "runner");
    ASSERT_NE(runnerdb_test::InsertRecord(plugin), 0U);
    const char* old = std::getenv("HCCL_EXEC_TIMEOUT");
    const std::string saved = old ? old : "";
    ASSERT_EQ(setenv("HCCL_EXEC_TIMEOUT", "1", 1), 0);
    const auto result = aclmdlRIExecuteAsync(model, other);
    if (old) {
        setenv("HCCL_EXEC_TIMEOUT", saved.c_str(), 1);
    } else {
        unsetenv("HCCL_EXEC_TIMEOUT");
    }
    EXPECT_NE(result, ACL_SUCCESS);
    std::vector<sim::operation::OpTaskTab> rows;
    ASSERT_EQ(sim::operation::QueryAllOpTasks(rows, true), 0);
    ASSERT_EQ(rows.size(), 1U);
    ASSERT_NO_FATAL_FAILURE(DrainRunner());
    EXPECT_EQ(aclmdlRIDestroy(model), ACL_SUCCESS);
    EXPECT_EQ(aclrtFree(memory), ACL_SUCCESS);
}

TEST_F(GraphCaptureEventTest, GeMemcpyRejectsInvalidSlotBeforeEnqueuingCopy)
{
    void* memory{};
    constexpr size_t size = 4096;
    ASSERT_EQ(aclrtMalloc(&memory, size, ACL_MEM_MALLOC_NORMAL_ONLY), ACL_SUCCESS);
    const auto base = reinterpret_cast<uintptr_t>(memory);
    constexpr size_t count = 2;
    uintptr_t args[] = {base + sizeof(uintptr_t),          count, base, count, RT_MEMCPY_ADDR_DEVICE_TO_DEVICE,
                        reinterpret_cast<uintptr_t>(comm), 0};
    // 分别覆盖空源地址、空目的地址、源和目的仅剩一个字节的情况。
    uintptr_t cases[][2]
        = {{0, base + 128}, {base + 64, 0}, {base + size - 1, base + 128}, {base + 64, base + size - 1}};
    for (const auto& slots : cases) {
        aclmdlRI model{};
        ASSERT_EQ(aclmdlRIBuildBegin(&model, 0), ACL_SUCCESS);
        ASSERT_EQ(aclmdlRIBindStream(model, comm, ACL_MODEL_STREAM_FLAG_HEAD), ACL_SUCCESS);
        ASSERT_EQ(rtGeneralCtrl(args, 7, RT_GNL_CTRL_TYPE_MEMCPY_ASYNC_CFG), RT_ERROR_NONE);
        ASSERT_EQ(aclmdlRIBuildEnd(model, nullptr), ACL_SUCCESS);
        ASSERT_EQ(aclrtMemcpy(memory, sizeof(slots), slots, sizeof(slots), ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS);
        EXPECT_NE(aclmdlRIExecuteAsync(model, other), ACL_SUCCESS);
        ExpectNoTasks();
        ASSERT_EQ(aclmdlRIDestroy(model), ACL_SUCCESS);
    }
    EXPECT_EQ(aclrtFree(memory), ACL_SUCCESS);
}

TEST_F(GraphCaptureEventTest, SynchronizeWithoutRunnerPreservesPendingEvent)
{
    ASSERT_EQ(aclrtRecordEvent(event, comm), ACL_SUCCESS);
    EXPECT_EQ(aclrtSynchronizeEventWithTimeout(event, 0), ACL_SUCCESS);
    EXPECT_EQ(aclrtSynchronizeEvent(event), ACL_SUCCESS);
    const auto pending = sim::runtime::Db::GetById<sim::runtime::Event>(reinterpret_cast<uint64_t>(event));
    ASSERT_TRUE(pending.ok());
    EXPECT_EQ(pending->latest_record_seq, 1U);
    EXPECT_EQ(pending->latest_completed_record_seq, 0U);
    aclrtEventRecordedStatus status{};
    ASSERT_EQ(aclrtQueryEventStatus(event, &status), ACL_SUCCESS);
    EXPECT_EQ(status, ACL_EVENT_RECORDED_STATUS_NOT_READY);
    ASSERT_NO_FATAL_FAILURE(DrainRunner());
    ASSERT_EQ(aclrtQueryEventStatus(event, &status), ACL_SUCCESS);
    EXPECT_EQ(status, ACL_EVENT_RECORDED_STATUS_COMPLETE);
}

TEST_F(GraphCaptureEventTest, ShortEventTimeoutLeavesRecordPendingUntilRunnerCompletes)
{
    sim::runtime::Plugin plugin{};
    std::strcpy(plugin.tag, "runner");
    ASSERT_NE(runnerdb_test::InsertRecord(plugin), 0U);
    ASSERT_EQ(aclrtRecordEvent(event, comm), ACL_SUCCESS);

    constexpr int32_t timeoutMs = 10;
    const auto start = std::chrono::steady_clock::now();
    const auto ret = aclrtSynchronizeEventWithTimeout(event, timeoutMs);
    const auto elapsed = std::chrono::steady_clock::now() - start;
    EXPECT_EQ(ret, ACL_ERROR_RT_EVENT_SYNC_TIMEOUT);
    EXPECT_GE(elapsed, std::chrono::milliseconds(timeoutMs));
    // 为调度抖动留出余量，同时防止短超时再次固定休眠 500 ms。
    EXPECT_LT(elapsed, std::chrono::milliseconds(400));
    EXPECT_EQ(aclrtSynchronizeEventWithTimeout(event, 0), ACL_ERROR_RT_EVENT_SYNC_TIMEOUT);
    ASSERT_NO_FATAL_FAILURE(DrainRunner());
    EXPECT_EQ(aclrtSynchronizeEventWithTimeout(event, 0), ACL_SUCCESS);
}

TEST_F(GraphCaptureEventTest, RecordWithoutWaitKeepsItsCompletionHistoryAfterDestroy)
{
    sim::runtime::Plugin plugin{};
    std::strcpy(plugin.tag, "runner");
    ASSERT_NE(runnerdb_test::InsertRecord(plugin), 0U);
    ASSERT_EQ(aclrtSynchronizeEvent(event), ACL_SUCCESS);
    ASSERT_EQ(aclrtRecordEvent(event, comm), ACL_SUCCESS);
    aclrtEventRecordedStatus status{};
    ASSERT_EQ(aclrtQueryEventStatus(event, &status), ACL_SUCCESS);
    EXPECT_EQ(status, ACL_EVENT_RECORDED_STATUS_NOT_READY);
    EXPECT_EQ(aclrtSynchronizeEventWithTimeout(event, 0), ACL_ERROR_RT_EVENT_SYNC_TIMEOUT);
    ASSERT_EQ(aclrtDestroyEvent(event), ACL_SUCCESS);
    ASSERT_NO_FATAL_FAILURE(DrainRunner());
    const auto history = sim::runtime::Db::GetById<sim::runtime::Event>(reinterpret_cast<uint64_t>(event));
    ASSERT_TRUE(history.ok());
    EXPECT_EQ(history->lifecycle, sim::runtime::EVENT_DESTROYED);
    EXPECT_EQ(history->latest_completed_record_seq, 1U);
    EXPECT_EQ(history->wait_count, 0U);
    EXPECT_EQ(history->completed_wait_count, 0U);
    EXPECT_EQ(aclrtQueryEventStatus(event, &status), ACL_ERROR_INVALID_PARAM);
}

TEST_F(GraphCaptureEventTest, DestroyedEventRejectsPublicCallsBeforeAndAfterRunnerCompletes)
{
    aclrtEvent stale{};
    ASSERT_EQ(aclrtCreateEvent(&stale), ACL_SUCCESS);
    ASSERT_EQ(aclrtRecordEvent(stale, comm), ACL_SUCCESS);
    ASSERT_EQ(aclrtStreamWaitEvent(other, stale), ACL_SUCCESS);
    ASSERT_EQ(aclrtDestroyEvent(stale), ACL_SUCCESS);
    const auto checkInvalid = [&] {
        aclrtEventRecordedStatus recorded{};
        aclrtEventWaitStatus waited{};
        uint32_t id{};
        uint64_t timestamp{};
        float elapsed{};
        EXPECT_EQ(aclrtDestroyEvent(stale), ACL_ERROR_INVALID_PARAM);
        EXPECT_EQ(aclrtRecordEvent(stale, comm), ACL_ERROR_INVALID_PARAM);
        EXPECT_EQ(aclrtResetEvent(stale, comm), ACL_ERROR_INVALID_PARAM);
        EXPECT_EQ(aclrtStreamWaitEvent(other, stale), ACL_ERROR_INVALID_PARAM);
        EXPECT_EQ(aclrtStreamWaitEventWithTimeout(other, stale, 0), ACL_ERROR_INVALID_PARAM);
        EXPECT_EQ(aclrtStreamWaitEventWithTimeout(other, stale, 1), ACL_ERROR_INVALID_PARAM);
        EXPECT_EQ(aclrtQueryEventStatus(stale, &recorded), ACL_ERROR_INVALID_PARAM);
        EXPECT_EQ(aclrtQueryEventWaitStatus(stale, &waited), ACL_ERROR_INVALID_PARAM);
        EXPECT_EQ(aclrtSynchronizeEvent(stale), ACL_ERROR_INVALID_PARAM);
        EXPECT_EQ(aclrtSynchronizeEventWithTimeout(stale, 1), ACL_ERROR_INVALID_PARAM);
        EXPECT_EQ(aclrtEventElapsedTime(&elapsed, stale, event), ACL_ERROR_INVALID_PARAM);
        EXPECT_EQ(aclrtEventElapsedTime(&elapsed, event, stale), ACL_ERROR_INVALID_PARAM);
        EXPECT_EQ(aclrtEventGetTimestamp(stale, &timestamp), ACL_ERROR_INVALID_PARAM);
        EXPECT_EQ(aclrtGetEventId(stale, &id), ACL_ERROR_INVALID_PARAM);
    };
    checkInvalid();
    ASSERT_NO_FATAL_FAILURE(DrainRunner());
    checkInvalid();
    const auto history = sim::runtime::Db::GetById<sim::runtime::Event>(reinterpret_cast<uint64_t>(stale));
    ASSERT_TRUE(history.ok());
    EXPECT_EQ(history->lifecycle, sim::runtime::EVENT_DESTROYED);
    EXPECT_EQ(history->latest_record_seq, 1U);
    EXPECT_EQ(history->latest_completed_record_seq, 1U);
    EXPECT_EQ(history->wait_count, 1U);
    EXPECT_EQ(history->completed_wait_count, 1U);
}

TEST_F(GraphCaptureEventTest, AvailableEventsFollowAllocationAndRelease)
{
    uint32_t before = 0;
    EXPECT_NE(aclrtGetEventAvailNum(nullptr), ACL_SUCCESS);
    ASSERT_EQ(aclrtGetEventAvailNum(&before), ACL_SUCCESS);
    ASSERT_GE(before, 2U);
    aclrtEvent created{};
    ASSERT_EQ(aclrtCreateEvent(&created), ACL_SUCCESS);
    uint32_t available = 0;
    ASSERT_EQ(aclrtGetEventAvailNum(&available), ACL_SUCCESS);
    EXPECT_EQ(available, before - 1);
    ASSERT_EQ(aclrtDestroyEvent(created), ACL_SUCCESS);
    const auto history = sim::runtime::Db::GetById<sim::runtime::Event>(reinterpret_cast<uint64_t>(created));
    ASSERT_TRUE(history.ok());
    EXPECT_EQ(history->lifecycle, sim::runtime::EVENT_DESTROYED);
    EXPECT_EQ(history->latest_record_seq, 0U);
    ASSERT_EQ(aclrtGetEventAvailNum(&available), ACL_SUCCESS);
    EXPECT_EQ(available, before);
}

TEST_F(GraphCaptureEventTest, AvailableStreamsFollowAllocationAndRelease)
{
    uint32_t before = 0;
    EXPECT_NE(aclrtGetStreamAvailableNum(nullptr), ACL_SUCCESS);
    ASSERT_EQ(aclrtGetStreamAvailableNum(&before), ACL_SUCCESS);
    ASSERT_GE(before, 3U);
    aclrtStream created{};
    ASSERT_EQ(aclrtCreateStream(&created), ACL_SUCCESS);
    uint32_t available = 0;
    ASSERT_EQ(aclrtGetStreamAvailableNum(&available), ACL_SUCCESS);
    EXPECT_EQ(available, before - 1);
    ASSERT_EQ(aclrtDestroyStream(created), ACL_SUCCESS);
    ASSERT_EQ(aclrtGetStreamAvailableNum(&available), ACL_SUCCESS);
    EXPECT_EQ(available, before);
}

TEST_F(GraphCaptureEventTest, ModelBindsCurrentContextIdWithoutLookingItUp)
{
    aclmdlRI model{};
    ASSERT_TRUE(sim::runtime::SetCurrCtxTls(0));
    EXPECT_NE(aclmdlRIBuildBegin(&model, 0), ACL_SUCCESS);

    // 只设置线程当前的 Context ID，不插入 Context 表，验证创建和回收都按这个 ID 关联。
    const auto otherId = contextId + 1;
    ASSERT_TRUE(sim::runtime::SetCurrCtxTls(otherId));
    ASSERT_EQ(aclmdlRIBuildBegin(&model, 0), ACL_SUCCESS);
    ASSERT_TRUE(sim::runtime::SetCurrCtxTls(contextId));
    graph::CloseContext(otherId);
    uint32_t id{};
    EXPECT_NE(aclmdlRIGetId(model, &id), ACL_SUCCESS);
}

TEST_F(GraphCaptureEventTest, CreationContextOwnsModelBeforeFirstBind)
{
    aclmdlRI model{};
    ASSERT_EQ(aclmdlRIBuildBegin(&model, 0), ACL_SUCCESS);
    sim::runtime::Context second{};
    second.device_id = deviceId;
    second.run_id = sim::runtime::g_runner.id;
    const auto secondId = runnerdb_test::InsertRecord(second);
    ASSERT_NE(secondId, 0U);
    ASSERT_TRUE(sim::runtime::SetCurrCtxTls(secondId));
    sim::runtime::Stream stream{};
    stream.ctx_id = secondId;
    const auto alternate = reinterpret_cast<aclrtStream>(runnerdb_test::InsertRecord(stream));
    ASSERT_NE(alternate, nullptr);
    EXPECT_NE(aclmdlRIBindStream(model, alternate, ACL_MODEL_STREAM_FLAG_HEAD), ACL_SUCCESS);

    aclmdlRI unbound{};
    ASSERT_EQ(aclmdlRIBuildBegin(&unbound, 0), ACL_SUCCESS);
    graph::CloseContext(secondId);
    uint32_t id{};
    EXPECT_NE(aclmdlRIGetId(unbound, &id), ACL_SUCCESS);
    ASSERT_TRUE(sim::runtime::SetCurrCtxTls(contextId));
    ASSERT_EQ(aclmdlRIBindStream(model, comm, ACL_MODEL_STREAM_FLAG_HEAD), ACL_SUCCESS);
    ASSERT_EQ(aclmdlRIBuildEnd(model, nullptr), ACL_SUCCESS);
    ASSERT_EQ(aclmdlRIDestroy(model), ACL_SUCCESS);
}

TEST_F(GraphCaptureEventTest, GeModelRecordsUntilBuildEndAndReplaysOnBothExecuteApis)
{
    aclmdlRI model{};
    ASSERT_EQ(aclmdlRIBuildBegin(&model, 0), ACL_SUCCESS);
    ASSERT_EQ(aclmdlRISetName(model, "ge_114"), ACL_SUCCESS);
    char name[16]{};
    EXPECT_NE(aclmdlRIGetName(model, 2, name), ACL_SUCCESS);
    ASSERT_EQ(aclmdlRIGetName(model, sizeof(name), name), ACL_SUCCESS);
    EXPECT_STREQ(name, "ge_114");
    uint32_t modelId{}, runtimeId{};
    ASSERT_EQ(rtModelGetId(model, &runtimeId), RT_ERROR_NONE);
    ASSERT_EQ(aclmdlRIGetId(model, &modelId), ACL_SUCCESS);
    EXPECT_EQ(modelId, runtimeId);
    ASSERT_EQ(aclmdlRIBindStream(model, comm, ACL_MODEL_STREAM_FLAG_HEAD), ACL_SUCCESS);
    ASSERT_EQ(aclmdlRIBindStream(model, other, ACL_MODEL_STREAM_FLAG_DEFAULT), ACL_SUCCESS);
    EXPECT_NE(aclmdlRIExecuteAsync(model, nullptr), ACL_SUCCESS);
    EXPECT_NE(aclmdlRIEndTask(model, head), ACL_SUCCESS);
    ASSERT_EQ(aclmdlRIEndTask(model, comm), ACL_SUCCESS);
    int launches = 0;
    ASSERT_TRUE(graph::AddTaskToModel(reinterpret_cast<uint64_t>(other), [&] {
        ++launches;
        return true;
    }));
    ASSERT_EQ(aclmdlRIBuildEnd(model, nullptr), ACL_SUCCESS);
    EXPECT_EQ(launches, 0);
    EXPECT_FALSE(graph::ShouldDeferTaskToModel(reinterpret_cast<uint64_t>(other)));
    EXPECT_NE(aclmdlRIBuildEnd(model, nullptr), ACL_SUCCESS);
    ASSERT_EQ(aclmdlRIExecuteAsync(model, nullptr), ACL_SUCCESS);
    ASSERT_EQ(aclmdlRIExecute(model, -1), ACL_SUCCESS);
    EXPECT_EQ(launches, 2);
    ASSERT_EQ(aclmdlRIAbort(model), ACL_SUCCESS);
    EXPECT_NE(aclmdlRIExecute(model, -1), ACL_SUCCESS);
    ASSERT_EQ(aclmdlRIUnbindStream(model, other), ACL_SUCCESS);
    ASSERT_EQ(aclmdlRIUnbindStream(model, comm), ACL_SUCCESS);
    ASSERT_EQ(aclmdlRIDestroy(model), ACL_SUCCESS);
    EXPECT_NE(aclmdlRIGetId(model, &modelId), ACL_SUCCESS);
    EXPECT_NE(aclmdlRIDestroy(model), ACL_SUCCESS);
}

TEST_F(GraphCaptureEventTest, GeEndGraphOrdersTriggerAndReusesOneNotify)
{
    aclmdlRI model{};
    ASSERT_EQ(aclmdlRIBuildBegin(&model, 0), ACL_SUCCESS);
    ASSERT_EQ(aclmdlRIBindStream(model, comm, ACL_MODEL_STREAM_FLAG_HEAD), ACL_SUCCESS);
    ASSERT_EQ(aclmdlRIBindStream(model, other, ACL_MODEL_STREAM_FLAG_HEAD), ACL_SUCCESS);
    ASSERT_EQ(aclrtRecordEvent(event, comm), ACL_SUCCESS);
    ASSERT_EQ(aclrtStreamWaitEvent(other, event), ACL_SUCCESS);
    ASSERT_EQ(aclrtResetEvent(event, other), ACL_SUCCESS);
    ASSERT_EQ(aclmdlRIEndTask(model, other), ACL_SUCCESS);
    EXPECT_NE(aclmdlRIEndTask(model, comm), ACL_SUCCESS);
    const auto resources = sim::runtime::Db::GetByPred<sim::runtime::Notify>(
        HcclSim::Storage::Eq(&sim::runtime::Notify::create_ctx_id, contextId));
    ASSERT_TRUE(resources.ok());
    ASSERT_EQ(resources->size(), 1U);
    const auto resource = resources->front();
    ASSERT_EQ(aclmdlRIBuildEnd(model, nullptr), ACL_SUCCESS);
    EXPECT_NE(aclmdlRIEndTask(model, other), ACL_SUCCESS);
    ExpectNoTasks();

    // 不注册后台 Runner，手动推进每条流，检查触发流上的后继任务不会越过 Wait。
    aclrtStream trigger = AddStream();
    aclrtEvent after{};
    ASSERT_EQ(aclrtCreateEvent(&after), ACL_SUCCESS);
    uint32_t lastSeq = 0;
    for (auto stream : {trigger, trigger, AddStream()}) {
        sim::operation::CurrOpDetailId() = 12345;
        ASSERT_EQ(aclmdlRIExecuteAsync(model, stream), ACL_SUCCESS);
        EXPECT_EQ(sim::operation::CurrOpDetailId(), 12345U);
        sim::operation::RestoreOpContext({});
        ASSERT_EQ(aclrtRecordEvent(after, stream), ACL_SUCCESS);
        std::vector<sim::operation::OpTaskTab> rows;
        ASSERT_EQ(sim::operation::QueryAllOpTasks(rows, true), 0);
        ASSERT_EQ(rows.size(), 7U);
        const auto start = Decode(rows[0]);
        const auto sub = Decode(rows[1]);
        ASSERT_EQ(start.taskType, HccLTaskMetaType::MODEL_EXEC);
        ASSERT_EQ(sub.taskType, HccLTaskMetaType::MODEL_EXEC);
        EXPECT_EQ(rows[0].opDetailId, 0U);
        EXPECT_EQ(rows[1].opDetailId, 0U);
        EXPECT_EQ(start.streamId, reinterpret_cast<uint64_t>(stream));
        // comm 先绑定且流号更小，实际下发 EndGraph 的是 other。
        EXPECT_EQ(sub.streamId, reinterpret_cast<uint64_t>(other));
        EXPECT_EQ(start.taskData.modelExec.role, ModelExecTask::START);
        EXPECT_EQ(sub.taskData.modelExec.role, ModelExecTask::START_SUB);
        EXPECT_EQ(start.taskData.modelExec.peerStreamId, sub.streamId);
        EXPECT_EQ(sub.taskData.modelExec.peerStreamId, start.streamId);
        EXPECT_EQ(sub.taskData.modelExec.modelId, start.taskData.modelExec.modelId);
        EXPECT_EQ(sub.taskData.modelExec.execSeq, start.taskData.modelExec.execSeq);
        EXPECT_EQ(start.taskData.modelExec.modelId, reinterpret_cast<uint64_t>(model));
        EXPECT_NE(start.taskData.modelExec.execSeq, lastSeq);
        lastSeq = start.taskData.modelExec.execSeq;
        const auto eventRecord = Decode(rows[2]);
        const auto eventWait = Decode(rows[3]);
        ASSERT_EQ(eventRecord.taskType, HccLTaskMetaType::EVENT_RECORD);
        ASSERT_EQ(eventWait.taskType, HccLTaskMetaType::EVENT_WAIT);
        EXPECT_EQ(eventRecord.taskData.event.eventId, eventWait.taskData.event.eventId);
        EXPECT_EQ(eventRecord.taskData.event.recordSeq, eventWait.taskData.event.recordSeq);
        const auto record = Decode(rows[4]);
        const auto wait = Decode(rows[5]);
        EXPECT_EQ(record.taskType, HccLTaskMetaType::NOTIFY_RECORD);
        EXPECT_EQ(wait.taskType, HccLTaskMetaType::NOTIFY_WAIT);
        EXPECT_EQ(record.streamId, reinterpret_cast<uint64_t>(other));
        EXPECT_EQ(wait.streamId, reinterpret_cast<uint64_t>(stream));
        EXPECT_EQ(record.taskData.notify.notifyId, resource.device_notify_seq);
        EXPECT_EQ(wait.taskData.notify.notifyId, resource.device_notify_seq);
        EXPECT_EQ(record.commId, 0U);
        EXPECT_EQ(wait.commId, 0U);
        EXPECT_EQ(rows[4].opDetailId, 0U);
        EXPECT_EQ(rows[5].opDetailId, 0U);

        loader::Loader loader;
        VirtualRunTime::SequentialExecutorV2 executor(loader);
        ASSERT_EQ(executor.Execute(), HcclSim::HcclVmResult::HCCL_SIM_SUCCESS);
        ASSERT_EQ(sim::operation::QueryAllOpTasks(rows, true), 0);
        ASSERT_EQ(rows.size(), 4U); // START、START_SUB 和独立的 Event Record 已完成。
        ASSERT_EQ(executor.Execute(), HcclSim::HcclVmResult::HCCL_SIM_SUCCESS);
        uint64_t total = 0, done = 0;
        ASSERT_EQ(sim::operation::QueryOpTaskCompletionByStreamId(wait.streamId, total, done), 0);
        EXPECT_EQ(total - done, 2U);
        ASSERT_NO_FATAL_FAILURE(DrainRunner());
        ASSERT_EQ(sim::operation::QueryOpTaskCompletionByStreamId(wait.streamId, total, done), 0);
        EXPECT_EQ(done, total);
    }
    EXPECT_EQ(aclrtDestroyEvent(after), ACL_SUCCESS);
    EXPECT_EQ(aclmdlRIDestroy(model), ACL_SUCCESS);
    EXPECT_FALSE(sim::runtime::Db::GetById<sim::runtime::Notify>(resource.id).ok());
}

TEST_F(GraphCaptureEventTest, GeQueuedReplaysDoNotBlockEarlierTasksOnTheSameHead)
{
    aclmdlRI model{};
    const auto trigger = AddStream();
    ASSERT_EQ(aclmdlRIBuildBegin(&model, 0), ACL_SUCCESS);
    ASSERT_EQ(aclmdlRIBindStream(model, comm, ACL_MODEL_STREAM_FLAG_HEAD), ACL_SUCCESS);
    ASSERT_EQ(aclmdlRIEndTask(model, comm), ACL_SUCCESS);
    ASSERT_EQ(aclmdlRIBuildEnd(model, nullptr), ACL_SUCCESS);
    ASSERT_EQ(aclmdlRIExecuteAsync(model, trigger), ACL_SUCCESS);
    ASSERT_EQ(aclmdlRIExecuteAsync(model, trigger), ACL_SUCCESS);

    loader::Loader loader;
    VirtualRunTime::SequentialExecutorV2 executor(loader);
    ASSERT_EQ(executor.Execute(), HcclSim::HcclVmResult::HCCL_SIM_SUCCESS);
    ASSERT_EQ(executor.Execute(), HcclSim::HcclVmResult::HCCL_SIM_SUCCESS);
    std::vector<sim::operation::OpTaskTab> rows;
    ASSERT_EQ(sim::operation::QueryAllOpTasks(rows, false), 0);
    ASSERT_EQ(rows.size(), 8U);
    EXPECT_TRUE(rows[2].isDone); // 前一轮的 Record 在第二个 START 之前，必须能执行。
    EXPECT_FALSE(rows[4].isDone);
    EXPECT_FALSE(rows[5].isDone); // 第二轮 START_SUB 在第一轮 Wait 之前无法消费。
    EXPECT_FALSE(rows[6].isDone);
    EXPECT_EQ(Decode(rows[2]).taskData.notify.notifyId, Decode(rows[6]).taskData.notify.notifyId);
    ASSERT_NO_FATAL_FAILURE(DrainRunner());
    EXPECT_EQ(aclmdlRIDestroy(model), ACL_SUCCESS);
}

TEST_F(GraphCaptureEventTest, GeEndGraphTwoModelsShareTriggerButOwnDistinctNotifies)
{
    // 先把两轮都入队，排除 Host 等流的影响，单独观察 Runner 的流内顺序。
    aclmdlRI first{}, second{};
    const auto trigger = AddStream();
    ASSERT_EQ(aclmdlRIBuildBegin(&first, 0), ACL_SUCCESS);
    ASSERT_EQ(aclmdlRIBindStream(first, comm, ACL_MODEL_STREAM_FLAG_HEAD), ACL_SUCCESS);
    ASSERT_EQ(aclrtRecordEvent(event, comm), ACL_SUCCESS);
    ASSERT_EQ(aclmdlRIEndTask(first, comm), ACL_SUCCESS);
    ASSERT_EQ(aclmdlRIBuildEnd(first, nullptr), ACL_SUCCESS);
    ASSERT_EQ(aclmdlRIBuildBegin(&second, 0), ACL_SUCCESS);
    ASSERT_EQ(aclmdlRIBindStream(second, other, ACL_MODEL_STREAM_FLAG_HEAD), ACL_SUCCESS);
    ASSERT_EQ(aclmdlRIEndTask(second, other), ACL_SUCCESS);
    ASSERT_EQ(aclmdlRIBuildEnd(second, nullptr), ACL_SUCCESS);
    ASSERT_EQ(aclmdlRIExecuteAsync(first, trigger), ACL_SUCCESS);
    ASSERT_EQ(aclmdlRIExecuteAsync(second, trigger), ACL_SUCCESS);

    loader::Loader loader;
    VirtualRunTime::SequentialExecutorV2 executor(loader);
    ASSERT_EQ(executor.Execute(), HcclSim::HcclVmResult::HCCL_SIM_SUCCESS);
    std::vector<sim::operation::OpTaskTab> rows;
    ASSERT_EQ(sim::operation::QueryAllOpTasks(rows, false), 0);
    ASSERT_EQ(rows.size(), 9U);
    EXPECT_EQ(Decode(rows[0]).taskType, HccLTaskMetaType::MODEL_EXEC);
    EXPECT_EQ(Decode(rows[5]).taskType, HccLTaskMetaType::MODEL_EXEC);
    const auto firstWait = Decode(rows[4]);
    const auto secondWait = Decode(rows[8]);
    ASSERT_EQ(firstWait.taskType, HccLTaskMetaType::NOTIFY_WAIT);
    ASSERT_EQ(secondWait.taskType, HccLTaskMetaType::NOTIFY_WAIT);
    EXPECT_EQ(firstWait.streamId, reinterpret_cast<uint64_t>(trigger));
    EXPECT_EQ(secondWait.streamId, firstWait.streamId);
    EXPECT_NE(firstWait.taskData.notify.notifyId, secondWait.taskData.notify.notifyId);
    // A 和 B 分别有一对启动任务和完成 Notify，A 的启动与完成之间还有 Event。
    // 每一步检查前置依赖，尤其是 B 的通知不能在 A 等待完成前发出。
    std::string trace;
    for (int step = 0; step < 10; ++step) {
        for (const auto& row : rows) {
            trace += row.isDone ? '1' : '0';
        }
        trace += ' ';
        for (size_t i = 1; i < rows.size(); ++i) {
            EXPECT_FALSE(rows[i].isDone && !rows[i - 1].isDone) << trace;
        }
        if (rows[8].isDone) {
            break;
        }
        ASSERT_EQ(executor.Execute(), HcclSim::HcclVmResult::HCCL_SIM_SUCCESS);
        ASSERT_EQ(sim::operation::QueryAllOpTasks(rows, false), 0);
        ASSERT_EQ(rows.size(), 9U);
    }
    RecordProperty("model_progress", trace);
    EXPECT_TRUE(rows[8].isDone) << trace;
    EXPECT_EQ(aclmdlRIDestroy(first), ACL_SUCCESS);
    EXPECT_EQ(aclmdlRIDestroy(second), ACL_SUCCESS);
}

TEST_F(GraphCaptureEventTest, GeIndependentTriggersCanProgressTogether)
{
    aclmdlRI first{}, second{};
    ASSERT_EQ(aclmdlRIBuildBegin(&first, 0), ACL_SUCCESS);
    ASSERT_EQ(aclmdlRIBindStream(first, comm, ACL_MODEL_STREAM_FLAG_HEAD), ACL_SUCCESS);
    ASSERT_EQ(aclrtRecordEvent(event, comm), ACL_SUCCESS);
    ASSERT_EQ(aclmdlRIEndTask(first, comm), ACL_SUCCESS);
    ASSERT_EQ(aclmdlRIBuildEnd(first, nullptr), ACL_SUCCESS);
    ASSERT_EQ(aclmdlRIBuildBegin(&second, 0), ACL_SUCCESS);
    ASSERT_EQ(aclmdlRIBindStream(second, other, ACL_MODEL_STREAM_FLAG_HEAD), ACL_SUCCESS);
    ASSERT_EQ(aclmdlRIEndTask(second, other), ACL_SUCCESS);
    ASSERT_EQ(aclmdlRIBuildEnd(second, nullptr), ACL_SUCCESS);
    ASSERT_EQ(aclmdlRIExecuteAsync(first, AddStream()), ACL_SUCCESS);
    ASSERT_EQ(aclmdlRIExecuteAsync(second, AddStream()), ACL_SUCCESS);

    loader::Loader loader;
    VirtualRunTime::SequentialExecutorV2 executor(loader);
    ASSERT_EQ(executor.Execute(), HcclSim::HcclVmResult::HCCL_SIM_SUCCESS);
    ASSERT_EQ(executor.Execute(), HcclSim::HcclVmResult::HCCL_SIM_SUCCESS);
    std::vector<sim::operation::OpTaskTab> rows;
    ASSERT_EQ(sim::operation::QueryAllOpTasks(rows, false), 0);
    ASSERT_EQ(rows.size(), 9U);
    EXPECT_FALSE(rows[3].isDone); // A 尚未通知，B 已经可以发出自己的通知。
    EXPECT_TRUE(rows[7].isDone);
    ASSERT_NO_FATAL_FAILURE(DrainRunner());
    EXPECT_EQ(aclmdlRIDestroy(first), ACL_SUCCESS);
    EXPECT_EQ(aclmdlRIDestroy(second), ACL_SUCCESS);
}

TEST_F(GraphCaptureEventTest, FinalizeReleasesLastCapturedModelWithoutExplicitDestroy)
{
    aclmdlRI model{};
    ASSERT_EQ(aclmdlRICaptureEnd(head, &model), ACL_SUCCESS);
    const auto resources = sim::runtime::Db::GetByPred<sim::runtime::Notify>(
        HcclSim::Storage::Eq(&sim::runtime::Notify::create_ctx_id, contextId));
    ASSERT_TRUE(resources.ok());
    ASSERT_EQ(resources->size(), 1U);
    ASSERT_EQ(aclmdlRIExecuteAsync(model, other), ACL_SUCCESS);
    ASSERT_NO_FATAL_FAILURE(DrainRunner());
    graph::ResetSession();
    graph::ResetSession();
    EXPECT_FALSE(graph::Exists(reinterpret_cast<uint64_t>(model)));
    EXPECT_FALSE(sim::runtime::Db::GetById<sim::runtime::Notify>(resources->front().id).ok());
}

TEST_F(GraphCaptureEventTest, GeEndGraphReleasesUnexecutedNotifyOnContextClose)
{
    aclmdlRI model{};
    ASSERT_EQ(aclmdlRIBuildBegin(&model, 0), ACL_SUCCESS);
    ASSERT_EQ(aclmdlRIBindStream(model, comm, ACL_MODEL_STREAM_FLAG_HEAD), ACL_SUCCESS);
    ASSERT_EQ(aclmdlRIEndTask(model, comm), ACL_SUCCESS);
    const auto resources = sim::runtime::Db::GetByPred<sim::runtime::Notify>(
        HcclSim::Storage::Eq(&sim::runtime::Notify::create_ctx_id, contextId));
    ASSERT_TRUE(resources.ok());
    ASSERT_EQ(resources->size(), 1U);
    graph::CloseContext(contextId);
    EXPECT_FALSE(sim::runtime::Db::GetById<sim::runtime::Notify>(resources->front().id).ok());
    ExpectNoTasks();
}

TEST_F(GraphCaptureEventTest, GeRestoresInterleavedCommunicatorsAndOwnsVariableParameters)
{
    aclmdlRI model{};
    ASSERT_EQ(aclmdlRIBuildBegin(&model, 0), ACL_SUCCESS);
    ASSERT_EQ(aclmdlRIBindStream(model, comm, ACL_MODEL_STREAM_FLAG_HEAD), ACL_SUCCESS);
    ASSERT_EQ(aclmdlRIBindStream(model, other, ACL_MODEL_STREAM_FLAG_DEFAULT), ACL_SUCCESS);
    sim::runtime::Communicator communicator{};
    communicator.device_id = deviceId;
    communicator.rank_size = 2;
    std::strcpy(communicator.comm_id, "first");
    const auto first = runnerdb_test::InsertRecord(communicator);
    std::strcpy(communicator.comm_id, "second");
    const auto second = runnerdb_test::InsertRecord(communicator);
    ASSERT_NE(first, 0U);
    ASSERT_NE(second, 0U);
    ASSERT_NE(first, second);
    std::vector<uint64_t> launches;
    std::vector<uint32_t> iterations;
    for (const auto group : {first, second, first}) {
        sim::runtime::g_cur_comm_key = group;
        sim::operation::OpDetailTab detail{};
        detail.deviceId = deviceId;
        detail.commId = group;
        detail.rankSize = 2;
        detail.streamId = reinterpret_cast<uint64_t>(comm);
        const uint64_t counts[] = {group == first ? 3U : 5U, 7U};
        const uint64_t params[] = {counts[0], counts[0], counts[1], 0, counts[0]};
        detail.opExtInfo.resize(sizeof(params));
        std::memcpy(detail.opExtInfo.data(), params, sizeof(params));
        sim::operation::OpMemInfoTab memory{};
        memory.inputSize = counts[0] * sizeof(float);
        memory.outputSize = (counts[0] + counts[1]) * sizeof(float);
        ASSERT_EQ(sim::operation::InsertOpDetailAndMem(detail, memory), 0);
        for (auto stream : {comm, other}) {
            ASSERT_TRUE(
                graph::AddTaskToModel(reinterpret_cast<uint64_t>(stream), [&, group, expected = detail.opExtInfo] {
                    const auto id = sim::operation::SaveOpContext().opDetailId;
                    sim::operation::OpDetailTab actual{};
                    if (sim::operation::QueryOpDetailById(id, actual) != 0) {
                        return false;
                    }
                    EXPECT_EQ(actual.commId, group);
                    EXPECT_EQ(actual.opExtInfo, expected);
                    launches.push_back(sim::runtime::g_cur_comm_key);
                    iterations.push_back(actual.opIter);
                    return true;
                }));
        }
        detail.opExtInfo.clear();
    }
    sim::runtime::g_cur_comm_key = 0;
    sim::operation::RestoreOpContext({});
    ASSERT_EQ(aclmdlRIBuildEnd(model, nullptr), ACL_SUCCESS);
    EXPECT_TRUE(launches.empty());
    for (int round = 0; round < 2; ++round) {
        ASSERT_EQ(aclmdlRIExecuteAsync(model, nullptr), ACL_SUCCESS);
        EXPECT_EQ(sim::runtime::g_cur_comm_key, 0U);
        EXPECT_EQ(sim::operation::SaveOpContext().opDetailId, 0U);
    }
    EXPECT_EQ(
        launches, (std::vector<uint64_t>{
                      first, first, second, second, first, first, first, first, second, second, first, first}));
    EXPECT_EQ(iterations, (std::vector<uint32_t>{0, 0, 0, 0, 1, 1, 2, 2, 1, 1, 3, 3}));
    ASSERT_EQ(aclmdlRIDestroy(model), ACL_SUCCESS);
}

TEST_F(GraphCaptureEventTest, GeReplaysCrossStreamEventsWithFreshSequences)
{
    uint32_t availableBefore{};
    ASSERT_EQ(aclrtGetEventAvailNum(&availableBefore), ACL_SUCCESS);
    aclmdlRI model{};
    ASSERT_EQ(aclmdlRIBuildBegin(&model, 0), ACL_SUCCESS);
    ASSERT_EQ(aclmdlRIBindStream(model, comm, ACL_MODEL_STREAM_FLAG_HEAD), ACL_SUCCESS);
    ASSERT_EQ(aclmdlRIBindStream(model, other, ACL_MODEL_STREAM_FLAG_HEAD), ACL_SUCCESS);
    // 即使 GE 建图时存在外层算子，Event 也不能继承其 opDetailId。
    sim::operation::CurrOpDetailId() = 12345;
    ASSERT_EQ(aclrtRecordEvent(event, comm), ACL_SUCCESS);
    ASSERT_EQ(aclrtStreamWaitEvent(other, event), ACL_SUCCESS);
    ASSERT_EQ(aclrtResetEvent(event, other), ACL_SUCCESS);
    sim::operation::RestoreOpContext({});
    ASSERT_EQ(aclmdlRIBuildEnd(model, nullptr), ACL_SUCCESS);
    ExpectNoTasks();
    for (uint64_t round = 1; round <= 2; ++round) {
        ASSERT_EQ(aclmdlRIExecuteAsync(model, nullptr), ACL_SUCCESS);
        std::vector<sim::operation::OpTaskTab> pending;
        ASSERT_EQ(sim::operation::QueryAllOpTasks(pending, true), 0);
        ASSERT_EQ(pending.size(), 2U);
        EXPECT_EQ(pending.front().opDetailId, 0U);
        EXPECT_EQ(pending.back().opDetailId, 0U);
        const auto record = Decode(pending.front());
        const auto wait = Decode(pending.back());
        EXPECT_EQ(record.taskType, HccLTaskMetaType::EVENT_RECORD);
        EXPECT_EQ(wait.taskType, HccLTaskMetaType::EVENT_WAIT);
        EXPECT_EQ(record.streamId, reinterpret_cast<uint64_t>(comm));
        EXPECT_EQ(wait.streamId, reinterpret_cast<uint64_t>(other));
        EXPECT_EQ(record.taskData.event.eventId, reinterpret_cast<uint64_t>(event));
        EXPECT_EQ(wait.taskData.event.eventId, record.taskData.event.eventId);
        EXPECT_EQ(record.taskData.event.recordSeq, round);
        EXPECT_EQ(wait.taskData.event.recordSeq, round);
        ASSERT_NO_FATAL_FAILURE(DrainRunner());
        uint32_t availableAfter{};
        ASSERT_EQ(aclrtGetEventAvailNum(&availableAfter), ACL_SUCCESS);
        EXPECT_EQ(availableAfter, availableBefore);
    }
    ASSERT_EQ(aclmdlRIDestroy(model), ACL_SUCCESS);
}

TEST_F(GraphCaptureEventTest, GeOrderedStreamWaitUsesRecordedEvent)
{
    EXPECT_NE(aclrtStreamWaitEventWithTimeout(other, event, 0), ACL_SUCCESS);
    ASSERT_EQ(aclrtRecordEvent(event, comm), ACL_SUCCESS);
    EXPECT_EQ(aclrtStreamWaitEventWithTimeout(other, event, 1), ACL_ERROR_RT_FEATURE_NOT_SUPPORT);
    ASSERT_EQ(aclrtStreamWaitEventWithTimeout(other, event, 0), ACL_SUCCESS);
    const auto recorded = sim::runtime::Db::GetById<sim::runtime::Event>(reinterpret_cast<uint64_t>(event));
    ASSERT_TRUE(recorded.ok());
    EXPECT_EQ(recorded->wait_count, 1U);
}

TEST_F(GraphCaptureEventTest, GeExternalStreamRegistrationDoesNotBind)
{
    aclmdlRI model{};
    ASSERT_EQ(aclmdlRIBuildBegin(&model, 0), ACL_SUCCESS);
    ASSERT_EQ(aclmdlRIBindStream(model, comm, ACL_MODEL_STREAM_FLAG_HEAD), ACL_SUCCESS);
    ASSERT_EQ(rtModelAddHcclStream(other, model), RT_ERROR_NONE);
    ASSERT_EQ(rtModelAddHcclStream(other, model), RT_ERROR_NONE);
    rtModel_t bound{};
    ASSERT_EQ(rtGetModelByStream(comm, &bound), RT_ERROR_NONE);
    EXPECT_EQ(bound, model);
    ASSERT_EQ(rtGetModelByStream(other, &bound), RT_ERROR_NONE);
    EXPECT_EQ(bound, nullptr);
    rtStream_t registered{};
    uint32_t count = 0;
    EXPECT_NE(rtModelGetHcclStream(model, &registered, &count), RT_ERROR_NONE);
    EXPECT_EQ(count, 0U);
    ASSERT_EQ(rtModelGetHcclStream(model, nullptr, &count), RT_ERROR_NONE);
    ASSERT_EQ(count, 1U);
    ASSERT_EQ(rtModelGetHcclStream(model, &registered, &count), RT_ERROR_NONE);
    EXPECT_EQ(registered, other);
    EXPECT_FALSE(graph::ShouldDeferTaskToModel(reinterpret_cast<uint64_t>(other)));
    EXPECT_FALSE(graph::ShouldDeferEventToExplicitModel(reinterpret_cast<uint64_t>(other)));
    ASSERT_EQ(aclmdlRIDestroy(model), ACL_SUCCESS);
    EXPECT_FALSE(graph::ShouldDeferTaskToModel(reinterpret_cast<uint64_t>(comm)));
}

TEST_F(GraphCaptureEventTest, ExplicitModelAcceptsTasksOnlyDuringBuildWithoutReportingCapture)
{
    rtModel_t model{};
    ASSERT_EQ(rtModelCreate(&model, 0), RT_ERROR_NONE);
    ASSERT_EQ(rtModelBindStream(model, comm, 0), RT_ERROR_NONE);
    const auto stream = reinterpret_cast<uint64_t>(comm);
    EXPECT_TRUE(graph::ShouldDeferTaskToModel(stream));
    EXPECT_TRUE(graph::ShouldDeferEventToExplicitModel(stream));
    aclmdlRICaptureStatus status{};
    aclmdlRI captured{};
    ASSERT_EQ(aclmdlRICaptureGetInfo(comm, &status, &captured), ACL_SUCCESS);
    EXPECT_EQ(status, ACL_MODEL_RI_CAPTURE_STATUS_NONE);
    EXPECT_EQ(captured, nullptr);

    int input = 2;
    std::vector<int> calls;
    ASSERT_TRUE(graph::AddTaskToModel(stream, [&] {
        calls.push_back(input);
        return true;
    }));
    // HLT 允许直接 LoadComplete。
    ASSERT_EQ(rtModelLoadComplete(model), RT_ERROR_NONE);
    rtModel_t bound{};
    ASSERT_EQ(rtGetModelByStream(comm, &bound), RT_ERROR_NONE);
    EXPECT_EQ(bound, model);
    EXPECT_FALSE(graph::ShouldDeferTaskToModel(stream));
    EXPECT_FALSE(graph::ShouldDeferEventToExplicitModel(stream));
    EXPECT_FALSE(graph::AddTaskToModel(stream, [] {
        return false;
    }));
    EXPECT_FALSE(QueryCapturingModel(stream, &captured));
    EXPECT_TRUE(calls.empty());
    for (int value : {3, 4}) {
        input = value;
        ASSERT_EQ(rtModelExecuteSync(model, other, 0, -1), RT_ERROR_NONE);
    }
    EXPECT_EQ(calls, (std::vector<int>{3, 4}));
    EXPECT_EQ(rtModelDestroy(model), RT_ERROR_NONE);
}

TEST_F(GraphCaptureEventTest, ExplicitNotifyReplaysOnBoundStreamsEveryRound)
{
    sim::runtime::Communicator communicator{};
    std::memcpy(communicator.comm_id, "hcom", sizeof("hcom"));
    communicator.device_id = deviceId;
    communicator.rank_size = 1;
    ASSERT_NE(runnerdb_test::InsertRecord(communicator), 0U);
    rtModel_t model{};
    ASSERT_EQ(rtsModelCreate(&model, 0), RT_ERROR_NONE);
    ASSERT_EQ(rtsModelBindStream(model, comm, 0), RT_ERROR_NONE);
    ASSERT_EQ(rtsModelBindStream(model, other, 1), RT_ERROR_NONE);
    aclrtNotify notify{};
    ASSERT_EQ(aclrtCreateNotify(&notify, 0), ACL_SUCCESS);
    const auto created = sim::runtime::Db::GetById<sim::runtime::Notify>(reinterpret_cast<uint64_t>(notify));
    ASSERT_TRUE(created.ok());
    ASSERT_EQ(aclrtRecordNotify(notify, other), ACL_SUCCESS);
    ASSERT_EQ(aclrtWaitAndResetNotify(notify, comm, 0), ACL_SUCCESS);
    ASSERT_EQ(rtsEndGraph(model, comm), RT_ERROR_NONE);
    EXPECT_FALSE(graph::ShouldDeferTaskToModel(reinterpret_cast<uint64_t>(other)));
    ASSERT_EQ(rtsModelLoadComplete(model, nullptr), RT_ERROR_NONE);
    ExpectNoTasks();
    for (size_t round = 1; round <= 2; ++round) {
        ASSERT_EQ(rtsModelExecute(model, -1), RT_ERROR_NONE);
        std::vector<sim::operation::OpTaskTab> rows;
        ASSERT_EQ(sim::operation::QueryAllOpTasks(rows, false), 0);
        ASSERT_EQ(rows.size(), round * 2);
        auto record = Decode(rows[rows.size() - 2]);
        auto wait = Decode(rows.back());
        EXPECT_EQ(record.taskType, HccLTaskMetaType::NOTIFY_RECORD);
        EXPECT_EQ(wait.taskType, HccLTaskMetaType::NOTIFY_WAIT);
        EXPECT_EQ(record.streamId, reinterpret_cast<uint64_t>(other));
        EXPECT_EQ(wait.streamId, reinterpret_cast<uint64_t>(comm));
        EXPECT_EQ(record.taskData.notify.notifyId, created->device_notify_seq);
        EXPECT_EQ(record.taskData.notify.notifyId, wait.taskData.notify.notifyId);
        DrainRunner();
    }
    EXPECT_EQ(aclrtDestroyNotify(notify), ACL_SUCCESS);
    EXPECT_EQ(rtsModelUnbindStream(model, other), RT_ERROR_NONE);
    EXPECT_EQ(rtsModelUnbindStream(model, comm), RT_ERROR_NONE);
    EXPECT_EQ(rtsModelDestroy(model), RT_ERROR_NONE);
}

TEST_F(GraphCaptureEventTest, ExplicitFailureStopsReplayAndRejectsRetry)
{
    rtModel_t model{};
    ASSERT_EQ(rtModelCreate(&model, 0), RT_ERROR_NONE);
    ASSERT_EQ(rtModelBindStream(model, comm, 0), RT_ERROR_NONE);
    const auto stream = reinterpret_cast<uint64_t>(comm);
    std::vector<int> calls;
    for (int i : {1, 2, 3}) {
        ASSERT_TRUE(graph::AddTaskToModel(stream, [&, i] {
            EXPECT_FALSE(graph::ShouldDeferTaskToModel(stream));
            EXPECT_NE(rtModelDestroy(model), RT_ERROR_NONE);
            calls.push_back(i);
            return i != 2;
        }));
    }
    ASSERT_EQ(rtEndGraph(model, comm), RT_ERROR_NONE);
    ASSERT_EQ(rtModelLoadComplete(model), RT_ERROR_NONE);
    EXPECT_NE(rtModelExecuteSync(model, other, 0, -1), RT_ERROR_NONE);
    EXPECT_NE(rtModelExecuteSync(model, other, 0, -1), RT_ERROR_NONE);
    EXPECT_EQ(calls, (std::vector<int>{1, 2}));
    graph::CloseContext(contextId);
    EXPECT_NE(rtModelDestroy(model), RT_ERROR_NONE);
    EXPECT_FALSE(QueryCapturingModel(reinterpret_cast<uint64_t>(head), nullptr));
}
} // namespace
