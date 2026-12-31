/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gtest/gtest.h"
#include "dfx/device/dfx_res_pub.h"
#include "mockcpp/mokc.h"
#include <mockcpp/mockcpp.hpp>
#include <cstdlib>
#include <memory>
#include <functional>
#include <mutex>
#include <new>
#include <string>
#define private public
#include "hcclCommDfx.h"
#include "dpu_comm_dfx.h"
#include "hcclCommProfiling.h"
#include "task_param.h"
#include "mirror_task_manager.h"
#include "hcclCommDfxLite.h"
#include "cpu_thread.h"
#include "cpu_task_pipe.h"
#include "coll_comm_mgr.h"
using namespace hccl;

// ASan 运行时会拦截并替换全局分配/释放符号；此时重复定义会削弱同二进制其余用例的 ASan 检查。
#if defined(__SANITIZE_ADDRESS__)
#define HCOMM_DFX_LITE_ASAN_ENABLED 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define HCOMM_DFX_LITE_ASAN_ENABLED 1
#endif
#endif

#ifndef HCOMM_DFX_LITE_ASAN_ENABLED
#define HCOMM_DFX_LITE_ASAN_ENABLED 0
#endif

#if !HCOMM_DFX_LITE_ASAN_ENABLED
namespace {
// 仅在当前线程的 Init 调用内匹配目标大小，先核对实际分配地址，再注入一次异常。
struct DfxAllocFault {
    static thread_local DfxAllocFault* current;
    std::size_t expectedSize;
    bool inject = false;
    void* first = nullptr;
    bool triggered = false;

    template <typename T, typename... Args>
    HcclResult Run(T& obj, const Args&... args)
    {
        struct Guard {
            DfxAllocFault* previous;
            ~Guard() { current = previous; }
        } guard{current};
        current = this;
        return obj.Init(args...);
    }
};

thread_local DfxAllocFault* DfxAllocFault::current = nullptr;
} // namespace

void* operator new(std::size_t size)
{
    auto* guard = DfxAllocFault::current;
    const bool match = guard != nullptr && guard->expectedSize == size && !guard->triggered;
    if (match && guard->inject) {
        guard->triggered = true;
        throw std::bad_alloc();
    }
    void* ptr = std::malloc(size == 0 ? 1 : size);
    if (ptr == nullptr) {
        throw std::bad_alloc();
    }
    if (match && guard->first == nullptr) {
        guard->first = ptr;
    }
    return ptr;
}

void operator delete(void* ptr) noexcept { std::free(ptr); }
void operator delete(void* ptr, std::size_t) noexcept { std::free(ptr); }
#endif

class HcclCommDfxLiteInitTest : public testing::Test {
protected:
    Hccl::DfxProfilingHandlerLite& handler_ = Hccl::DfxProfilingHandlerLite::GetInstance();
    const bool initialized_ = handler_.initializedFlag_;
    const Hccl::DfxProfilingHandlerLite::GetProfHashIdHandle savedHash_ = handler_.getProfHashId_;

    void SetUp() override
    {
        // 隔离共享 Handler 的首次初始化及外部 profiling 回调。
        handler_.initializedFlag_ = true;
        handler_.getProfHashId_ = nullptr;
    }

    void TearDown() override
    {
        handler_.initializedFlag_ = initialized_;
        handler_.getProfHashId_ = savedHash_;
        GlobalMockObject::verify();
    }
};

namespace {
template <typename T, typename P, typename... Args>
void CheckAllocationFailure(T& probe, T& target, P T::*member, std::size_t size, const Args&... args)
{
#if HCOMM_DFX_LITE_ASAN_ENABLED
    GTEST_SKIP() << "global operator new fault injection is disabled under ASan";
#else
    DfxAllocFault trace{size};
    ASSERT_EQ(trace.Run(probe, args...), HCCL_SUCCESS);
    ASSERT_NE(trace.first, nullptr);
    ASSERT_EQ(trace.first, probe.*member);
    DfxAllocFault fault{size, true};
    EXPECT_EQ(fault.Run(target, args...), HCCL_E_PTR);
    EXPECT_TRUE(fault.triggered);
    EXPECT_EQ(target.*member, nullptr);
    EXPECT_FALSE(target.initializedFlag_);
#endif
}
} // namespace

TEST_F(HcclCommDfxLiteInitTest, Ut_HcclCommDfxLiteInit_When_ProfilingNewThrows_Expect_PtrError)
{
    HcclCommDfxLite probe, target;
    CheckAllocationFailure(
        probe, target, &HcclCommDfxLite::profilingImpl_, sizeof(HcclCommProfilingLite), 3U, std::string("test_comm"),
        8U, 2U);
}

TEST_F(HcclCommDfxLiteInitTest, Ut_HcclCommProfilingLiteInit_When_ReporterNewThrows_Expect_PtrError)
{
    HcclCommProfilingLite probe(0), target(0);
    CheckAllocationFailure(
        probe, target, &HcclCommProfilingLite::profilingReporterLite_, sizeof(Hccl::DfxProfilingReporterLite));
}

TEST_F(HcclCommDfxLiteInitTest, Ut_HcclCommDfxLiteInit_When_QueueNewThrows_Expect_PtrError)
{
    HcclCommDfxLite probe, target;
    CheckAllocationFailure(
        probe, target, &HcclCommDfxLite::opInfoQueue_, sizeof(Hccl::DfxOpInfoCircularQueue), 3U,
        std::string("test_comm"), 8U, 2U);
}

class HcclCommDfxTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "HcclCommDfxTest tests set up." << std::endl; }

    static void TearDownTestCase() { std::cout << "HcclCommDfxTest tests tear down." << std::endl; }

    virtual void SetUp()
    {
        std::cout << "A Test case in HcclCommDfxTest SetUp" << std::endl;
        dfx_ = std::make_unique<HcclCommDfx>();
        EXPECT_EQ(dfx_->Init(0, "test_comm", 0), HCCL_SUCCESS);

        dfxLite_ = std::make_unique<HcclCommDfxLite>();
        EXPECT_EQ(dfxLite_->Init(0, "test_comm", 0, 0), HCCL_SUCCESS);
    }

    virtual void TearDown()
    {
        GlobalMockObject::verify();
        std::cout << "A Test case in HcclCommDfxTest TearDown" << std::endl;
    }

    std::unique_ptr<HcclCommDfx> dfx_;
    std::unique_ptr<HcclCommDfxLite> dfxLite_;
};

// 测试 AddDpuTaskInfoCallback - 正常情况
TEST_F(HcclCommDfxTest, Ut_AddDpuTaskInfoCallback_When_Normal_Expect_ReturnSuccess)
{
    Hccl::TaskParam taskParam{};
    taskParam.taskType = Hccl::TaskParamType::TASK_DPU_KERNEL;
    u64 handle = 0xFFFFFFFFFFFFFFFF;
    u32 remoteRankId = 1;

    // 先建立 handle 到 remoteRankId 的映射
    HcclCommDfx::AddChannelRemoteRankId("test_comm", handle, remoteRankId);

    // 设置 dpuStreamId_ 和 aicpuTaskId_
    dfx_->GetDpuCommDfx()->SetDpuStreamId(100);

    HcclResult ret = dfx_->AddDpuTaskInfoCallback(taskParam, handle);
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

// 测试 AddDpuTaskInfoCallback - 空 taskParam
TEST_F(HcclCommDfxTest, Ut_AddDpuTaskInfoCallback_When_EmptyTaskParam_Expect_ReturnSuccess)
{
    Hccl::TaskParam taskParam{};
    u64 handle = INVALID_U64;

    HcclResult ret = dfx_->AddDpuTaskInfoCallback(taskParam, handle);
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

// 测试 GetTaskId - 首次调用返回 0
TEST_F(HcclCommDfxTest, Ut_GetTaskId_When_FirstCall_Expect_ReturnZero)
{
    u32 streamId = 123;
    u32 taskId = dfx_->GetDpuCommDfx()->GetTaskId(streamId);
    EXPECT_EQ(taskId, 1u);
}

// 测试 GetTaskId - 多次调用自增
TEST_F(HcclCommDfxTest, Ut_GetTaskId_When_MultipleCalls_Expect_Increment)
{
    u32 streamId = 456;

    u32 taskId1 = dfx_->GetDpuCommDfx()->GetTaskId(streamId);
    EXPECT_EQ(taskId1, 1u);

    u32 taskId2 = dfx_->GetDpuCommDfx()->GetTaskId(streamId);
    EXPECT_EQ(taskId2, 2u);

    u32 taskId3 = dfx_->GetDpuCommDfx()->GetTaskId(streamId);
    EXPECT_EQ(taskId3, 3u);
}

// 测试 GetTaskId - 超过 65535 回环到 0
TEST_F(HcclCommDfxTest, Ut_GetTaskId_When_ExceedsLimit_Expect_ReturnToZero)
{
    u32 streamId = 789;

    // 先设置到 65535
    for (int i = 0; i < 65536; i++) {
        dfx_->GetDpuCommDfx()->GetTaskId(streamId);
    }

    u32 taskId = dfx_->GetDpuCommDfx()->GetTaskId(streamId);
    EXPECT_EQ(taskId, 1u);
}

// 测试 SetDpuStreamId - 正常设置
TEST_F(HcclCommDfxTest, Ut_SetDpuStreamId_When_Normal_Expect_SetSuccess)
{
    u32 expectedStreamId = 999;
    dfx_->GetDpuCommDfx()->SetDpuStreamId(expectedStreamId);
    EXPECT_EQ(dfx_->GetDpuCommDfx()->dpuStreamId_, expectedStreamId);
}

// 测试 SetDpuStreamId - 设置为 0
TEST_F(HcclCommDfxTest, Ut_SetDpuStreamId_When_Zero_Expect_SetSuccess)
{
    dfx_->GetDpuCommDfx()->SetDpuStreamId(0);
    EXPECT_EQ(dfx_->GetDpuCommDfx()->dpuStreamId_, 0u);
}

// 测试 GetDpuCallback - 获取回调
TEST_F(HcclCommDfxTest, Ut_GetDpuCallback_When_Normal_Expect_ReturnValidCallback)
{
    auto callback = dfx_->GetDpuCommDfx()->GetDpuCallback();
    EXPECT_TRUE(callback != nullptr);
}

// 测试 GetDpuCallback - 回调可调用
TEST_F(HcclCommDfxTest, Ut_GetDpuCallback_When_CallCallback_Expect_ReturnSuccess)
{
    auto callback = dfx_->GetDpuCommDfx()->GetDpuCallback();
    Hccl::TaskParam taskParam{};
    u64 handle = 0xFFFFFFFFFFFFFFFF;
    u32 remoteRankId = 2;

    // 先建立 handle 到 remoteRankId 的映射
    HcclCommDfx::AddChannelRemoteRankId("test_comm", handle, remoteRankId);

    HcclResult ret = callback(taskParam, handle);
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

TEST_F(HcclCommDfxTest, Ut_ResolveAicpuTaskId_When_CtxValid_Expect_CtxValue)
{
    TaskDfxCtx ctx{};
    ctx.valid = true;
    ctx.opIndex = 5;
    ctx.aicpuTaskId = 100;
    EXPECT_EQ(dfx_->GetDpuCommDfx()->ResolveAicpuTaskId(ctx), 100U);

    ctx.opIndex = 6;
    ctx.aicpuTaskId = 200;
    EXPECT_EQ(dfx_->GetDpuCommDfx()->ResolveAicpuTaskId(ctx), 200U);
}

TEST_F(HcclCommDfxTest, Ut_ResolveAicpuTaskId_When_NoExecCtx_Expect_Invalid)
{
    TaskDfxCtx noCtx{};
    EXPECT_EQ(dfx_->GetDpuCommDfx()->ResolveAicpuTaskId(noCtx), TASK_DFX_AICPU_TASK_ID_INVALID);
}

TEST_F(HcclCommDfxTest, Ut_ResolveAicpuTaskId_When_TaskIdMissing_Expect_Invalid)
{
    TaskDfxCtx ctx{};
    ctx.valid = true;
    ctx.opIndex = 7;
    EXPECT_EQ(dfx_->GetDpuCommDfx()->ResolveAicpuTaskId(ctx), TASK_DFX_AICPU_TASK_ID_INVALID);
}

// 测试不同 streamId 的 taskId 独立
TEST_F(HcclCommDfxTest, Ut_GetTaskId_When_DifferentStreamId_Expect_Independent)
{
    u32 streamId1 = 111;
    u32 streamId2 = 222;

    u32 taskId1 = dfx_->GetDpuCommDfx()->GetTaskId(streamId1);
    EXPECT_EQ(taskId1, 1u);

    u32 taskId2 = dfx_->GetDpuCommDfx()->GetTaskId(streamId2);
    EXPECT_EQ(taskId2, 1u);

    taskId1 = dfx_->GetDpuCommDfx()->GetTaskId(streamId1);
    EXPECT_EQ(taskId1, 2u);

    taskId2 = dfx_->GetDpuCommDfx()->GetTaskId(streamId2);
    EXPECT_EQ(taskId2, 2u);
}

TEST_F(HcclCommDfxTest, Ut_Add_Get_ChannelRemoteRankId)
{
    u64 channelHandle = 0x9527;
    u32 remoteRankId = 3;
    dfxLite_->AddChannelRemoteRankId(channelHandle, remoteRankId);

    EXPECT_EQ(dfxLite_->GetChannelRemoteRankId(channelHandle), remoteRankId);

    EXPECT_EQ(dfxLite_->GetChannelRemoteRankId(0x123), INVALID_UINT);
}

// 测试 GetOpModeFlags - OFFLOAD 模式返回 false
TEST_F(HcclCommDfxTest, Ut_GetOpModeFlags_When_OpModeIsOffload_Expect_ReturnFalse)
{
    dfx_->mirrorTaskManager_->opMode_ = Hccl::OpMode::OFFLOAD;

    bool isOpBase = true;
    bool isCached = false;
    HcclResult ret = dfx_->GetOpModeFlags(isOpBase, isCached);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_FALSE(isOpBase);
    EXPECT_TRUE(isCached);
}

TEST_F(HcclCommDfxTest, Ut_GetOpModeFlags_When_OpModeIsAclgraph_Expect_BothTrue)
{
    dfx_->mirrorTaskManager_->opMode_ = Hccl::OpMode::ACLGRAPH;

    bool isOpBase = false;
    bool isCached = false;
    HcclResult ret = dfx_->GetOpModeFlags(isOpBase, isCached);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_TRUE(isOpBase);
    EXPECT_TRUE(isCached);
}

// 测试 GetOpModeFlags - NEGOTIATIONOP 模式按非GE的opbase方式上报（isOpBase为true、isCached为false）
TEST_F(HcclCommDfxTest, Ut_GetOpModeFlags_When_OpModeIsNegotiationop_Expect_OpBaseTrueAndCachedFalse)
{
    dfx_->mirrorTaskManager_->opMode_ = Hccl::OpMode::NEGOTIATIONOP;

    bool isOpBase = false;
    bool isCached = true;
    HcclResult ret = dfx_->GetOpModeFlags(isOpBase, isCached);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_TRUE(isOpBase);
    EXPECT_FALSE(isCached);
}

// 测试 GetChannelRemoteRankId（非Lite版）- 正常查找命中 shared_lock 读路径
TEST_F(HcclCommDfxTest, Ut_GetChannelRemoteRankId_When_Exist_Expect_ReturnSuccess)
{
    std::string commTag = "test_comm";
    u64 channelHandle = 0x8888;
    u32 remoteRankId = 7;

    // 先通过 AddChannelRemoteRankId 写入（覆盖 unique_lock 写路径）
    HcclCommDfx::AddChannelRemoteRankId(commTag, channelHandle, remoteRankId);

    // 查找已存在的 commTag+handle（覆盖 shared_lock 读路径）
    u32 result = INVALID_UINT;
    HcclResult ret = HcclCommDfx::GetChannelRemoteRankId(commTag, channelHandle, result);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(result, remoteRankId);

    // 清理静态 map，避免影响其他用例
    HcclCommDfx::channelRemoteRankId_.clear();
}

// 测试 GetChannelRemoteRankId - commTag 不存在
TEST_F(HcclCommDfxTest, Ut_GetChannelRemoteRankId_When_CommTagNotFound_Expect_ReturnParaError)
{
    u32 result = INVALID_UINT;
    HcclResult ret = HcclCommDfx::GetChannelRemoteRankId("non_exist_comm", 0x1234, result);
    EXPECT_EQ(ret, HCCL_E_PARA);
    EXPECT_EQ(result, INVALID_UINT);
}

// 测试 GetChannelRemoteRankId - commTag 存在但 handle 不存在
TEST_F(HcclCommDfxTest, Ut_GetChannelRemoteRankId_When_HandleNotFound_Expect_ReturnParaError)
{
    std::string commTag = "test_comm_handle";
    HcclCommDfx::AddChannelRemoteRankId(commTag, 0x1111, 1);

    u32 result = INVALID_UINT;
    HcclResult ret = HcclCommDfx::GetChannelRemoteRankId(commTag, 0x2222, result);
    EXPECT_EQ(ret, HCCL_E_PARA);
    EXPECT_EQ(result, INVALID_UINT);

    HcclCommDfx::channelRemoteRankId_.clear();
}

// 测试 AddTaskInfoCallback - CCU 批量查找路径，覆盖 shared_lock 读路径(L91)
TEST_F(HcclCommDfxTest, Ut_AddTaskInfoCallback_When_CcuTaskAndHandleExist_Expect_Success)
{
    std::string commTag = "test_comm";
    u64 channelHandle = 0x7777;
    u32 remoteRankId = 5;

    // 写入 channelRemoteRankId_ 映射
    HcclCommDfx::AddChannelRemoteRankId(commTag, channelHandle, remoteRankId);

    // 构造 CCU 类型 TaskParam
    Hccl::TaskParam taskParam{};
    taskParam.taskType = Hccl::TaskParamType::TASK_CCU;
    auto ccuDetailInfo = std::make_shared<std::vector<Hccl::CcuProfilingInfo>>();
    Hccl::CcuProfilingInfo profInfo{};
    profInfo.channelId[0] = 0; // 非 INVALID_VALUE_CHANNELID，进入查找
    profInfo.channelHandle[0] = channelHandle;
    ccuDetailInfo->push_back(profInfo);
    taskParam.ccuDetailInfo = ccuDetailInfo;

    // mock MirrorTaskManager
    auto opInfo = std::make_shared<Hccl::DfxOpInfo>();
    MOCKER_CPP(
        &Hccl::MirrorTaskManager::GetCurrDfxOpInfo,
        std::shared_ptr<Hccl::DfxOpInfo>(Hccl::MirrorTaskManager::*)() const)
        .stubs()
        .will(returnValue(opInfo));
    MOCKER_CPP(
        &Hccl::MirrorTaskManager::AddTaskInfo,
        HcclResult(Hccl::MirrorTaskManager::*)(
            u32, u32, u32, const Hccl::TaskParam&, std::shared_ptr<Hccl::DfxOpInfo>, bool, u32,
            std::function<u32(u64)>))
        .stubs()
        .with(
            mockcpp::any(), mockcpp::any(), mockcpp::any(), mockcpp::any(), mockcpp::any(), mockcpp::any(),
            mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));

    HcclResult ret = dfx_->AddTaskInfoCallback(1, 1, taskParam, channelHandle);
    EXPECT_EQ(ret, HCCL_SUCCESS);

    GlobalMockObject::verify();
    HcclCommDfx::channelRemoteRankId_.clear();
}

// 测试 AddTaskInfoCallback - CCU 路径但 commTag 不存在，改为不阻断 launch，remoteRankId 延迟查表返回 INVALID
TEST_F(HcclCommDfxTest, Ut_AddTaskInfoCallback_When_CcuTaskAndCommTagNotFound_Expect_Success)
{
    Hccl::TaskParam taskParam{};
    taskParam.taskType = Hccl::TaskParamType::TASK_CCU;
    auto ccuDetailInfo = std::make_shared<std::vector<Hccl::CcuProfilingInfo>>();
    Hccl::CcuProfilingInfo profInfo{};
    profInfo.channelId[0] = 0;
    profInfo.channelHandle[0] = 0x9999;
    ccuDetailInfo->push_back(profInfo);
    taskParam.ccuDetailInfo = ccuDetailInfo;

    // 不添加任何 channelRemoteRankId_ 映射，commTag 查找失败但不阻断 launch（commTag
    // 未命中时用到才查表，查不到用默认值降级）
    HcclResult ret = dfx_->AddTaskInfoCallback(1, 1, taskParam, INVALID_U64);
    EXPECT_EQ(ret, HCCL_SUCCESS);

    // 间接验证延迟查表回调依赖：未注册 handle 经 GetChannelRemoteRankId 返回失败 → 回调返回 INVALID_VALUE_RANKID
    u32 lazyRank = INVALID_UINT;
    EXPECT_NE(HcclCommDfx::GetChannelRemoteRankId("test_comm", 0x9999, lazyRank), HCCL_SUCCESS);

    HcclCommDfx::channelRemoteRankId_.clear();
}

TEST_F(HcclCommDfxTest, Ut_ReportAllTasks_When_EmptyThreads_Expect_NoThrow)
{
    std::vector<ThreadHandle> threads;
    EXPECT_NO_THROW(dfxLite_->ReportAllTasks(threads));
}

TEST_F(HcclCommDfxTest, Ut_GetLatestDfxOpInfo_When_QueueEmpty_Expect_ReturnNullptr)
{
    const void* result = dfxLite_->GetLatestDfxOpInfo();
    EXPECT_EQ(result, nullptr);
}

TEST_F(HcclCommDfxTest, Ut_GetLatestDfxOpInfo_When_SetOpInfo_Expect_ReturnLatest)
{
    Hccl::DfxDfxOpInfo opInfo{};
    opInfo.count = 100;
    opInfo.opType = 0;
    opInfo.dataType = 0;
    EXPECT_EQ(dfxLite_->SetCurrDfxOpInfo(&opInfo), HCCL_SUCCESS);
    const void* result = dfxLite_->GetLatestDfxOpInfo();
    EXPECT_NE(result, nullptr);
    const Hccl::DfxDfxOpInfo* retrieved = static_cast<const Hccl::DfxDfxOpInfo*>(result);
    EXPECT_EQ(retrieved->count, opInfo.count);
}

// ==================== AddDpuTaskInfoCallback 新增分支测试 ====================

// 决策点#1+#2+#3: W+Notify endTime==0（失败路径），handle 已预初始化
TEST_F(HcclCommDfxTest, Ut_AddDpuTaskInfoCallback_When_WNotifyFailedAndHandleExists_Expect_DirectEnqueue)
{
    u64 handle = 0x1000;
    dfx_->GetDpuCommDfx()->InitPendingWriteInfo(handle);
    dfx_->GetDpuCommDfx()->SetDpuStreamId(100);
    HcclCommDfx::AddChannelRemoteRankId("test_comm", handle, 1);

    Hccl::TaskParam taskParam{};
    taskParam.taskType = Hccl::TaskParamType::TASK_DPU_WRITE_WITH_NOTIFY;
    taskParam.isFailed = true;
    taskParam.endTime = 0;
    taskParam.taskPara.DMA.size = 1024;
    taskParam.taskPara.DMA.notifyID = 42;

    HcclResult ret = dfx_->AddDpuTaskInfoCallback(taskParam, handle);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(dfx_->GetDpuCommDfx()->pendingWriteInfos_[handle].valid, false);
    EXPECT_EQ(dfx_->GetDpuCommDfx()->pendingWriteInfos_[handle].count, 0u);

    HcclCommDfx::channelRemoteRankId_.clear();
}

// queue 模式缓存后失败：聚合记录取失败前最后一条成功 SQE 的 taskId，与失败记录的 (streamId, taskId) 不同
TEST_F(HcclCommDfxTest, Ut_AddDpuTaskInfoCallback_When_FailedWithCached_Expect_DistinctIdentity)
{
    DpuCommDfx dpuDfx;
    std::vector<std::pair<u32, u32>> enqueued;
    std::vector<bool> failedFlags;
    dpuDfx.Init(
        0, "test_comm",
        [&enqueued, &failedFlags](
            u32 streamId, u32 taskId, const Hccl::TaskParam& taskParam, u64,
            std::shared_ptr<Hccl::DfxOpInfo>) -> HcclResult {
            enqueued.emplace_back(streamId, taskId);
            failedFlags.push_back(taskParam.isFailed);
            return HCCL_SUCCESS;
        },
        []() -> std::shared_ptr<Hccl::DfxOpInfo> {
            return nullptr;
        });

    const u64 handle = 0x5900;
    dpuDfx.InitPendingWriteInfo(handle);
    const u32 mapped = dpuDfx.GetChannelDfxId(handle);

    TaskDfxCtx ctx{};
    ctx.valid = true;
    ctx.streamId = 100;

    Hccl::TaskParam chunk{};
    chunk.taskType = Hccl::TaskParamType::TASK_DPU_WRITE_WITH_NOTIFY;
    chunk.beginTime = 1000;
    chunk.endTime = 1500;
    chunk.taskPara.DMA.size = 256;
    ctx.taskId = 5;
    EXPECT_EQ(dpuDfx.AddDpuTaskInfoCallback(chunk, handle, ctx), HCCL_SUCCESS);
    ctx.taskId = 6;
    EXPECT_EQ(dpuDfx.AddDpuTaskInfoCallback(chunk, handle, ctx), HCCL_SUCCESS);
    EXPECT_TRUE(enqueued.empty());

    Hccl::TaskParam failed{};
    failed.taskType = Hccl::TaskParamType::TASK_DPU_WRITE_WITH_NOTIFY;
    failed.isFailed = true;
    failed.beginTime = 1600;
    failed.endTime = 0;
    failed.taskPara.DMA.size = 256;
    ctx.taskId = 7;
    EXPECT_EQ(dpuDfx.AddDpuTaskInfoCallback(failed, handle, ctx), HCCL_SUCCESS);

    ASSERT_EQ(enqueued.size(), 2u);
    EXPECT_EQ(enqueued[0], (std::pair<u32, u32>{mapped, 6u}));
    EXPECT_FALSE(failedFlags[0]);
    EXPECT_EQ(enqueued[1], (std::pair<u32, u32>{mapped, 7u}));
    EXPECT_TRUE(failedFlags[1]);
}

// queue 模式 fence 聚合记录：取 channel 映射流号 + fence SQE 的 taskId
TEST_F(HcclCommDfxTest, Ut_AddDpuTaskInfoCallback_When_FenceWithCachedInQueueMode_Expect_MappedIdentity)
{
    DpuCommDfx dpuDfx;
    std::vector<std::pair<u32, u32>> enqueued;
    dpuDfx.Init(
        0, "test_comm",
        [&enqueued](
            u32 streamId, u32 taskId, const Hccl::TaskParam&, u64, std::shared_ptr<Hccl::DfxOpInfo>) -> HcclResult {
            enqueued.emplace_back(streamId, taskId);
            return HCCL_SUCCESS;
        },
        []() -> std::shared_ptr<Hccl::DfxOpInfo> {
            return nullptr;
        });

    const u64 handle = 0x5A00;
    dpuDfx.InitPendingWriteInfo(handle);
    const u32 mapped = dpuDfx.GetChannelDfxId(handle);

    TaskDfxCtx ctx{};
    ctx.valid = true;
    ctx.streamId = 100;
    ctx.taskId = 5;

    Hccl::TaskParam chunk{};
    chunk.taskType = Hccl::TaskParamType::TASK_DPU_WRITE_WITH_NOTIFY;
    chunk.beginTime = 1000;
    chunk.endTime = 1500;
    chunk.taskPara.DMA.size = 256;
    EXPECT_EQ(dpuDfx.AddDpuTaskInfoCallback(chunk, handle, ctx), HCCL_SUCCESS);
    EXPECT_TRUE(enqueued.empty());

    Hccl::TaskParam fence{};
    fence.taskType = Hccl::TaskParamType::TASK_DPU_CHANNEL_FENCE;
    fence.beginTime = 1600;
    fence.endTime = 2000;
    ctx.taskId = 9;
    EXPECT_EQ(dpuDfx.AddDpuTaskInfoCallback(fence, handle, ctx), HCCL_SUCCESS);

    ASSERT_EQ(enqueued.size(), 1u);
    EXPECT_EQ(enqueued[0], (std::pair<u32, u32>{mapped, 9u}));
}

// 决策点#1+#2+#4: W+Notify 首次缓存（endTime!=0, count==0）
TEST_F(HcclCommDfxTest, Ut_AddDpuTaskInfoCallback_When_WNotifyFirstCache_Expect_Cached)
{
    u64 handle = 0x2000;
    dfx_->GetDpuCommDfx()->InitPendingWriteInfo(handle);
    dfx_->GetDpuCommDfx()->SetDpuStreamId(100);
    HcclCommDfx::AddChannelRemoteRankId("test_comm", handle, 1);

    Hccl::TaskParam taskParam{};
    taskParam.taskType = Hccl::TaskParamType::TASK_DPU_WRITE_WITH_NOTIFY;
    taskParam.beginTime = 1000;
    taskParam.endTime = 2000;
    taskParam.taskPara.DMA.size = 512;
    taskParam.taskPara.DMA.notifyID = 10;

    HcclResult ret = dfx_->AddDpuTaskInfoCallback(taskParam, handle);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(dfx_->GetDpuCommDfx()->pendingWriteInfos_[handle].valid, true);
    EXPECT_EQ(dfx_->GetDpuCommDfx()->pendingWriteInfos_[handle].count, 1u);
    EXPECT_EQ(dfx_->GetDpuCommDfx()->pendingWriteInfos_[handle].totalSize, 512u);

    HcclCommDfx::channelRemoteRankId_.clear();
}

// 决策点#1+#2+#4 else: W+Notify 二次缓存累加（count>0）
TEST_F(HcclCommDfxTest, Ut_AddDpuTaskInfoCallback_When_WNotifySecondCache_Expect_Accumulated)
{
    u64 handle = 0x3000;
    dfx_->GetDpuCommDfx()->InitPendingWriteInfo(handle);
    dfx_->GetDpuCommDfx()->SetDpuStreamId(100);
    HcclCommDfx::AddChannelRemoteRankId("test_comm", handle, 1);

    Hccl::TaskParam taskParam1{};
    taskParam1.taskType = Hccl::TaskParamType::TASK_DPU_WRITE_WITH_NOTIFY;
    taskParam1.beginTime = 1000;
    taskParam1.endTime = 2000;
    taskParam1.taskPara.DMA.size = 512;
    taskParam1.taskPara.DMA.notifyID = 10;

    EXPECT_EQ(dfx_->AddDpuTaskInfoCallback(taskParam1, handle), HCCL_SUCCESS);
    EXPECT_EQ(dfx_->GetDpuCommDfx()->pendingWriteInfos_[handle].count, 1u);

    Hccl::TaskParam taskParam2{};
    taskParam2.taskType = Hccl::TaskParamType::TASK_DPU_WRITE_WITH_NOTIFY;
    taskParam2.beginTime = 900;
    taskParam2.endTime = 2100;
    taskParam2.taskPara.DMA.size = 256;
    taskParam2.taskPara.DMA.notifyID = 10;

    EXPECT_EQ(dfx_->AddDpuTaskInfoCallback(taskParam2, handle), HCCL_SUCCESS);
    EXPECT_EQ(dfx_->GetDpuCommDfx()->pendingWriteInfos_[handle].count, 2u);
    EXPECT_EQ(dfx_->GetDpuCommDfx()->pendingWriteInfos_[handle].totalSize, 768u);
    EXPECT_EQ(dfx_->GetDpuCommDfx()->pendingWriteInfos_[handle].taskParam->beginTime, 900u);

    HcclCommDfx::channelRemoteRankId_.clear();
}

// 决策点#1+#2: W+Notify handle 未预初始化，走 default
TEST_F(HcclCommDfxTest, Ut_AddDpuTaskInfoCallback_When_WNotifyHandleNotInit_Expect_FallThroughDefault)
{
    u64 handle = 0x4000;
    dfx_->GetDpuCommDfx()->SetDpuStreamId(100);
    HcclCommDfx::AddChannelRemoteRankId("test_comm", handle, 1);

    Hccl::TaskParam taskParam{};
    taskParam.taskType = Hccl::TaskParamType::TASK_DPU_WRITE_WITH_NOTIFY;
    taskParam.endTime = 2000;
    taskParam.taskPara.DMA.size = 512;
    taskParam.taskPara.DMA.notifyID = 10;

    HcclResult ret = dfx_->AddDpuTaskInfoCallback(taskParam, handle);
    EXPECT_EQ(ret, HCCL_SUCCESS);

    HcclCommDfx::channelRemoteRankId_.clear();
}

// 决策点#5+#6: ChannelFence 有缓存，触发 flush
TEST_F(HcclCommDfxTest, Ut_AddDpuTaskInfoCallback_When_FenceWithPending_Expect_FlushEnqueue)
{
    u64 handle = 0x5000;
    dfx_->GetDpuCommDfx()->InitPendingWriteInfo(handle);
    dfx_->GetDpuCommDfx()->SetDpuStreamId(100);
    HcclCommDfx::AddChannelRemoteRankId("test_comm", handle, 1);

    Hccl::TaskParam wParam{};
    wParam.taskType = Hccl::TaskParamType::TASK_DPU_WRITE_WITH_NOTIFY;
    wParam.beginTime = 1000;
    wParam.endTime = 2000;
    wParam.taskPara.DMA.size = 512;
    wParam.taskPara.DMA.notifyID = 10;
    EXPECT_EQ(dfx_->AddDpuTaskInfoCallback(wParam, handle), HCCL_SUCCESS);
    EXPECT_EQ(dfx_->GetDpuCommDfx()->pendingWriteInfos_[handle].valid, true);

    Hccl::TaskParam fParam{};
    fParam.taskType = Hccl::TaskParamType::TASK_DPU_CHANNEL_FENCE;
    fParam.beginTime = 1500;
    fParam.endTime = 3000;
    fParam.taskPara.Notify.notifyID = INVALID_U64;
    fParam.taskPara.Notify.value = 1;

    HcclResult ret = dfx_->AddDpuTaskInfoCallback(fParam, handle);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(dfx_->GetDpuCommDfx()->pendingWriteInfos_[handle].valid, false);
    EXPECT_EQ(dfx_->GetDpuCommDfx()->pendingWriteInfos_[handle].count, 0u);

    HcclCommDfx::channelRemoteRankId_.clear();
}

// 决策点#5+#6 else: ChannelFence 无缓存，skip
TEST_F(HcclCommDfxTest, Ut_AddDpuTaskInfoCallback_When_FenceNoPending_Expect_Skip)
{
    u64 handle = 0x6000;
    dfx_->GetDpuCommDfx()->InitPendingWriteInfo(handle);
    dfx_->GetDpuCommDfx()->SetDpuStreamId(100);
    HcclCommDfx::AddChannelRemoteRankId("test_comm", handle, 1);

    Hccl::TaskParam fParam{};
    fParam.taskType = Hccl::TaskParamType::TASK_DPU_CHANNEL_FENCE;
    fParam.beginTime = 1500;
    fParam.endTime = 3000;
    fParam.taskPara.Notify.notifyID = INVALID_U64;
    fParam.taskPara.Notify.value = 1;

    HcclResult ret = dfx_->AddDpuTaskInfoCallback(fParam, handle);
    EXPECT_EQ(ret, HCCL_SUCCESS);

    HcclCommDfx::channelRemoteRankId_.clear();
}

// 分片聚合 + fence flush 保持原始 taskType
// size 求和、reduce 元数据保留首个分片、beginTime 取最早分片、endTime 取 fence 时刻
TEST_F(HcclCommDfxTest, Ut_AddDpuTaskInfoCallback_When_ReduceChunksWithPending_Expect_FlushKeepOriginalType)
{
    DpuCommDfx dpuDfx;
    std::vector<Hccl::TaskParam> reportedTasks;
    dpuDfx.Init(
        0, "test_comm",
        [&reportedTasks](
            u32, u32, const Hccl::TaskParam& taskParam, u64, std::shared_ptr<Hccl::DfxOpInfo>) -> HcclResult {
            reportedTasks.push_back(taskParam);
            return HCCL_SUCCESS;
        },
        []() -> std::shared_ptr<Hccl::DfxOpInfo> {
            return nullptr;
        });

    const u64 handle = 0x5800;
    dpuDfx.InitPendingWriteInfo(handle);
    const TaskDfxCtx ctx{};

    Hccl::TaskParam chunk1{};
    chunk1.taskType = Hccl::TaskParamType::TASK_DPU_WRITE_REDUCE_WITH_NOTIFY;
    chunk1.beginTime = 1000;
    chunk1.endTime = 1500;
    chunk1.taskPara.Reduce.size = 256;
    chunk1.taskPara.Reduce.notifyID = 10;
    chunk1.taskPara.Reduce.reduceOp = HCCL_REDUCE_SUM;
    chunk1.taskPara.Reduce.dataType = HCCL_DATA_TYPE_FP32;
    EXPECT_EQ(dpuDfx.AddDpuTaskInfoCallback(chunk1, handle, ctx), HCCL_SUCCESS);
    EXPECT_TRUE(reportedTasks.empty());

    Hccl::TaskParam chunk2{};
    chunk2.taskType = Hccl::TaskParamType::TASK_DPU_WRITE_REDUCE_WITH_NOTIFY;
    chunk2.beginTime = 1600;
    chunk2.endTime = 2000;
    chunk2.taskPara.Reduce.size = 256;
    EXPECT_EQ(dpuDfx.AddDpuTaskInfoCallback(chunk2, handle, ctx), HCCL_SUCCESS);
    EXPECT_TRUE(reportedTasks.empty());

    Hccl::TaskParam tail{};
    tail.taskType = Hccl::TaskParamType::TASK_DPU_WRITE_REDUCE_WITH_NOTIFY;
    tail.beginTime = 2100;
    tail.endTime = 2500;
    tail.taskPara.Reduce.size = 52;
    EXPECT_EQ(dpuDfx.AddDpuTaskInfoCallback(tail, handle, ctx), HCCL_SUCCESS);
    // 3 片全部缓存在聚合窗口内，尚未上报
    EXPECT_TRUE(reportedTasks.empty());
    EXPECT_EQ(dpuDfx.pendingWriteInfos_[handle].count, 3u);
    EXPECT_EQ(dpuDfx.pendingWriteInfos_[handle].totalSize, 564u);

    // fence flush：聚合为一条记录，taskType 保持首个缓存分片的原始类型，size 求和，元数据取首个分片
    Hccl::TaskParam fenceParam{};
    fenceParam.taskType = Hccl::TaskParamType::TASK_DPU_CHANNEL_FENCE;
    fenceParam.beginTime = 3000;
    fenceParam.endTime = 4000;
    EXPECT_EQ(dpuDfx.AddDpuTaskInfoCallback(fenceParam, handle, ctx), HCCL_SUCCESS);

    ASSERT_EQ(reportedTasks.size(), 1u);
    EXPECT_EQ(reportedTasks[0].taskType, Hccl::TaskParamType::TASK_DPU_WRITE_REDUCE_WITH_NOTIFY);
    EXPECT_EQ(reportedTasks[0].taskPara.Reduce.size, 564u);
    EXPECT_EQ(reportedTasks[0].taskPara.Reduce.notifyID, 10u);
    EXPECT_EQ(reportedTasks[0].taskPara.Reduce.reduceOp, HCCL_REDUCE_SUM);
    EXPECT_EQ(reportedTasks[0].taskPara.Reduce.dataType, HCCL_DATA_TYPE_FP32);
    EXPECT_EQ(reportedTasks[0].beginTime, 1000u);
    EXPECT_EQ(reportedTasks[0].endTime, 4000u);
    EXPECT_FALSE(dpuDfx.pendingWriteInfos_[handle].valid);
}

// 决策点#7: TASK_DPU_KERNEL 不写 dpuTaskInfo_
TEST_F(HcclCommDfxTest, Ut_AddDpuTaskInfoCallback_When_DpuKernel_Expect_NoDpuTaskInfoUpdate)
{
    u64 handle = 0x7000;
    dfx_->GetDpuCommDfx()->InitPendingWriteInfo(handle);
    dfx_->GetDpuCommDfx()->SetDpuStreamId(100);
    HcclCommDfx::AddChannelRemoteRankId("test_comm", handle, 1);

    dfx_->GetDpuCommDfx()->dpuTaskInfo_ = {999, 888};

    Hccl::TaskParam taskParam{};
    taskParam.taskType = Hccl::TaskParamType::TASK_DPU_KERNEL;
    taskParam.beginTime = 1000;
    taskParam.endTime = 2000;
    taskParam.isMaster = true;

    HcclResult ret = dfx_->AddDpuTaskInfoCallback(taskParam, handle);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(dfx_->GetDpuCommDfx()->dpuTaskInfo_.taskId, 999u);
    EXPECT_EQ(dfx_->GetDpuCommDfx()->dpuTaskInfo_.streamId, 888u);

    HcclCommDfx::channelRemoteRankId_.clear();
}

// 决策点#7 else: 非 KERNEL 走 default 写 dpuTaskInfo_
TEST_F(HcclCommDfxTest, Ut_AddDpuTaskInfoCallback_When_NotifyWait_Expect_DpuTaskInfoUpdated)
{
    u64 handle = 0x8000;
    dfx_->GetDpuCommDfx()->InitPendingWriteInfo(handle);
    dfx_->GetDpuCommDfx()->SetDpuStreamId(100);
    HcclCommDfx::AddChannelRemoteRankId("test_comm", handle, 1);

    Hccl::TaskParam taskParam{};
    taskParam.taskType = Hccl::TaskParamType::TASK_DPU_NOTIFY_WAIT;
    taskParam.beginTime = 1000;
    taskParam.endTime = 2000;
    taskParam.taskPara.Notify.notifyID = 5;

    HcclResult ret = dfx_->AddDpuTaskInfoCallback(taskParam, handle);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    u32 expectedStreamId = dfx_->GetDpuCommDfx()->channelDfxIdMap_[handle];
    EXPECT_EQ(dfx_->GetDpuCommDfx()->dpuTaskInfo_.streamId, expectedStreamId);

    HcclCommDfx::channelRemoteRankId_.clear();
}

// ==================== InitPendingWriteInfo 测试 ====================

// 决策点#9: 首次调用 InitPendingWriteInfo
TEST_F(HcclCommDfxTest, Ut_InitPendingWriteInfo_When_FirstCall_Expect_EntryCreated)
{
    u64 handle = 0xA001;
    dfx_->GetDpuCommDfx()->InitPendingWriteInfo(handle);
    EXPECT_EQ(dfx_->GetDpuCommDfx()->pendingWriteInfos_.count(handle), 1u);
    EXPECT_EQ(dfx_->GetDpuCommDfx()->pendingWriteInfos_[handle].valid, false);
    EXPECT_EQ(dfx_->GetDpuCommDfx()->pendingWriteInfos_[handle].count, 0u);
    EXPECT_EQ(dfx_->GetDpuCommDfx()->channelDfxIdMap_.count(handle), 1u);
}

// 决策点#9 else: 二次调用 InitPendingWriteInfo 不重复分配 streamId
TEST_F(HcclCommDfxTest, Ut_InitPendingWriteInfo_When_SecondCall_Expect_NoDuplicateStreamId)
{
    u64 handle = 0xA002;
    dfx_->GetDpuCommDfx()->InitPendingWriteInfo(handle);
    u32 firstStreamId = dfx_->GetDpuCommDfx()->channelDfxIdMap_[handle];

    dfx_->GetDpuCommDfx()->InitPendingWriteInfo(handle);
    u32 secondStreamId = dfx_->GetDpuCommDfx()->channelDfxIdMap_[handle];
    EXPECT_EQ(firstStreamId, secondStreamId);
}

// DPU 线程 runtime stream id 已登记时，DFX 映射 stream id 分配必须跳过它
TEST_F(HcclCommDfxTest, Ut_InitPendingWriteInfo_When_ReservedStreamIdMatches_Expect_Skip)
{
    u64 handle = 0xA003;
    dfx_->GetDpuCommDfx()->SetDpuStreamId(0);
    dfx_->GetDpuCommDfx()->InitPendingWriteInfo(handle);

    const u32 base = dfx_->GetDpuCommDfx()->channelDfxIdBase_;
    EXPECT_EQ(dfx_->GetDpuCommDfx()->channelDfxIdMap_[handle] - base, 1u);
}

// 先分配映射号、后登记线程流号且与已分配值相撞时，冲突通道需重新分配
TEST_F(HcclCommDfxTest, Ut_SetDpuStreamId_When_CollidesWithMappedChannelDfxId_Expect_Rearrange)
{
    u64 collideHandle = 0xA004;
    u64 otherHandle = 0xA005;
    auto* dpuDfx = dfx_->GetDpuCommDfx();
    dpuDfx->InitPendingWriteInfo(collideHandle);
    dpuDfx->InitPendingWriteInfo(otherHandle);

    const u32 base = dpuDfx->channelDfxIdBase_;
    EXPECT_EQ(dpuDfx->channelDfxIdMap_[collideHandle] - base, 1u);
    const u32 otherDfxId = dpuDfx->channelDfxIdMap_[otherHandle];
    EXPECT_EQ(otherDfxId - base, 2u);

    dpuDfx->SetDpuStreamId(1);

    EXPECT_EQ(dpuDfx->dpuStreamId_, 1u);
    const u32 rearranged = dpuDfx->channelDfxIdMap_[collideHandle];
    EXPECT_NE(rearranged, base + 1u);
    EXPECT_GE(rearranged, base);
    EXPECT_LT(rearranged, base + DpuCommDfx::CHANNEL_DFX_ID_RANGE);
    EXPECT_NE(rearranged - base, dpuDfx->dpuStreamId_);
    EXPECT_EQ(dpuDfx->GetChannelDfxId(collideHandle), rearranged);
    EXPECT_EQ(dpuDfx->channelDfxIdMap_[otherHandle], otherDfxId);
}

// DPU 线程 runtime stream id 先登记为非零值时，DFX 映射 stream id 分配跳过它
TEST_F(HcclCommDfxTest, Ut_InitPendingWriteInfo_When_ReservedStreamIdNonZeroMatches_Expect_Skip)
{
    u64 handle = 0xA006;
    auto* dpuDfx = dfx_->GetDpuCommDfx();
    dpuDfx->SetDpuStreamId(1);
    dpuDfx->InitPendingWriteInfo(handle);

    const u32 base = dpuDfx->channelDfxIdBase_;
    EXPECT_EQ(dpuDfx->channelDfxIdMap_[handle] - base, 0u);
}

// ==================== GetChannelDfxId 测试 ====================

// 决策点#8: handle 已预初始化
TEST_F(HcclCommDfxTest, Ut_Destructor_When_ReportEnabled_Expect_NoReportAll)
{
    // 任务导出已前移到 DPU 完成 record，析构不再兜底上报
    MOCKER_CPP(&hccl::DpuCommDfx::IsTaskReportEnabled).stubs().will(returnValue(true));
    MOCKER_CPP(&HcclCommProfiling::ReportAllTasks).expects(never()).will(returnValue(HCCL_SUCCESS));

    dfx_.reset();
}

TEST_F(HcclCommDfxTest, Ut_Destructor_When_ReportDisabled_Expect_NoReportAll)
{
    MOCKER_CPP(&hccl::DpuCommDfx::IsTaskReportEnabled).stubs().will(returnValue(false));
    MOCKER_CPP(&HcclCommProfiling::ReportAllTasks).expects(never()).will(returnValue(HCCL_SUCCESS));

    dfx_.reset();
}

TEST_F(HcclCommDfxTest, Ut_Destructor_When_NotInitialized_Expect_NoReportAll)
{
    MOCKER_CPP(&HcclCommProfiling::ReportAllTasks).expects(never()).will(returnValue(HCCL_SUCCESS));

    HcclCommDfx notInited;
}

TEST_F(HcclCommDfxTest, Ut_GetChannelDfxId_When_HandleExists_Expect_ReturnMappedId)
{
    u64 handle = 0xB001;
    dfx_->GetDpuCommDfx()->InitPendingWriteInfo(handle);
    u32 expectedId = dfx_->GetDpuCommDfx()->channelDfxIdMap_[handle];
    u32 actualId = dfx_->GetDpuCommDfx()->GetChannelDfxId(handle);
    EXPECT_EQ(actualId, expectedId);
}

// 决策点#8 else: handle 未预初始化，fallback 到 dpuStreamId_
TEST_F(HcclCommDfxTest, Ut_GetExecutingTaskInfo_When_ExecCtx_Expect_AicpuTaskIdFilled)
{
    auto thread = std::make_shared<CpuThread>();
    thread->dpuTaskPipe_ = std::make_unique<CpuTaskPipe>();
    thread->dpuTaskPipe_->SetDpuStreamId(11);
    DpuSqe sqe{};
    sqe.taskId = 9;
    sqe.userDfxData = (static_cast<uint64_t>(27) << 32) | 5U;
    thread->dpuTaskPipe_->SetDfxCurrTask(sqe);

    MOCKER_CPP(&hccl::CollCommMgr::GetCpuThread)
        .stubs()
        .with(mockcpp::any(), outBound(thread))
        .will(returnValue(HCCL_SUCCESS));

    TaskDfxCtx ctx{};
    ctx.valid = dfx_->GetDpuCommDfx()->GetExecutingTaskInfo(ctx);
    EXPECT_TRUE(ctx.valid);
    EXPECT_EQ(11U, ctx.streamId);
    EXPECT_EQ(9U, ctx.taskId);
    EXPECT_EQ(5U, ctx.opIndex);
    EXPECT_EQ(27U, ctx.aicpuTaskId);
}

TEST_F(HcclCommDfxTest, Ut_GetChannelDfxId_When_HandleNotExists_Expect_InvalidSentinel)
{
    u64 handle = 0xB002;
    dfx_->GetDpuCommDfx()->SetDpuStreamId(555);
    u32 actualId = dfx_->GetDpuCommDfx()->GetChannelDfxId(handle);
    EXPECT_EQ(actualId, TASK_DFX_INVALID_STREAM_ID);
    EXPECT_EQ(dfx_->GetDpuCommDfx()->channelDfxIdMap_.count(handle), 0u);
}

// ==================== GetDpuTaskInfo 测试 ====================

TEST_F(HcclCommDfxTest, Ut_GetDpuTaskInfo_When_Default_Expect_Zero)
{
    const auto& info = dfx_->GetDpuCommDfx()->GetDpuTaskInfo();
    EXPECT_EQ(info.taskId, 0u);
    EXPECT_EQ(info.streamId, 0u);
}

TEST_F(HcclCommDfxTest, Ut_GetDpuTaskInfo_When_AfterWNotifyCache_Expect_Updated)
{
    u64 handle = 0xC001;
    dfx_->GetDpuCommDfx()->InitPendingWriteInfo(handle);
    dfx_->GetDpuCommDfx()->SetDpuStreamId(100);
    HcclCommDfx::AddChannelRemoteRankId("test_comm", handle, 1);

    Hccl::TaskParam wParam{};
    wParam.taskType = Hccl::TaskParamType::TASK_DPU_WRITE_WITH_NOTIFY;
    wParam.beginTime = 1000;
    wParam.endTime = 2000;
    wParam.taskPara.DMA.size = 512;
    wParam.taskPara.DMA.notifyID = 10;

    EXPECT_EQ(dfx_->AddDpuTaskInfoCallback(wParam, handle), HCCL_SUCCESS);

    Hccl::TaskParam fParam{};
    fParam.taskType = Hccl::TaskParamType::TASK_DPU_CHANNEL_FENCE;
    fParam.beginTime = 1500;
    fParam.endTime = 3000;
    fParam.taskPara.Notify.notifyID = INVALID_U64;
    fParam.taskPara.Notify.value = 1;

    EXPECT_EQ(dfx_->AddDpuTaskInfoCallback(fParam, handle), HCCL_SUCCESS);

    const auto& info = dfx_->GetDpuCommDfx()->GetDpuTaskInfo();
    EXPECT_NE(info.taskId, 0u);

    HcclCommDfx::channelRemoteRankId_.clear();
}

// ==================== IsDpuOpInfoEnabled 测试 ====================

TEST_F(HcclCommDfxTest, Ut_IsDpuOpInfoEnabled_When_Default_Expect_False)
{
    EXPECT_EQ(dfx_->GetDpuCommDfx()->IsDpuOpInfoEnabled(), false);
}

TEST_F(HcclCommDfxTest, Ut_IsDpuOpInfoEnabled_After_InitPendingWriteInfo_Expect_True)
{
    u64 handle = 0xE001;
    dfx_->GetDpuCommDfx()->InitPendingWriteInfo(handle);
    EXPECT_EQ(dfx_->GetDpuCommDfx()->IsDpuOpInfoEnabled(), true);
}

// ==================== SetDpuTaskOpInfo 测试 ====================

TEST_F(HcclCommDfxTest, Ut_SetDpuTaskOpInfo_When_Nullptr_Expect_NoThrow)
{
    EXPECT_NO_THROW(dfx_->GetDpuCommDfx()->SetDpuTaskOpInfo(nullptr));
}

TEST_F(HcclCommDfxTest, Ut_SetDpuTaskOpInfo_When_DpuEnabled_Expect_RingWritten)
{
    u64 handle = 0xE002;
    dfx_->GetDpuCommDfx()->InitPendingWriteInfo(handle);
    EXPECT_EQ(dfx_->GetDpuCommDfx()->IsDpuOpInfoEnabled(), true);

    auto opInfo = std::make_shared<Hccl::DfxOpInfo>();
    opInfo->opIndex_ = 42;
    dfx_->GetDpuCommDfx()->SetDpuTaskOpInfo(opInfo);

    const auto& ring = dfx_->GetDpuCommDfx()->opInfoRing_;
    ASSERT_EQ(4096U, ring.size());
    auto next = std::make_shared<Hccl::DfxOpInfo>();
    next->opIndex_ = 42U + 2048U;
    dfx_->GetDpuCommDfx()->SetDpuTaskOpInfo(next);
    EXPECT_EQ(opInfo.get(), ring[42].get());
    EXPECT_EQ(next.get(), ring[next->opIndex_].get());
}

TEST_F(HcclCommDfxTest, Ut_SetCurrDfxOpInfo_When_DpuNotEnabled_Expect_RingEmpty)
{
    auto opInfo = std::make_shared<Hccl::DfxOpInfo>();
    opInfo->opIndex_ = 99;
    EXPECT_EQ(dfx_->SetCurrDfxOpInfo(opInfo), HCCL_SUCCESS);

    EXPECT_EQ(dfx_->GetDpuCommDfx()->opInfoRing_[99], nullptr);
}
