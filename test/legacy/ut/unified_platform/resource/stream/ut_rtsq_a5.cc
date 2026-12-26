/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <thread>
#include <vector>
#include <memory>
#include <algorithm>
#include <type_traits>
#include <utility>

#include "gtest/gtest.h"
#include <mockcpp/mockcpp.hpp>
#include <unordered_set>
#define private public
#define protected public
#include "rtsq_a5.h"
#include "binary_stream.h"
#include "config_plf_log_v2.h"
#include "env_config_v2.h"
#include "sqe.h"
#include "ascend_hal.h"
#include "drv_api_exception.h"
#include "rtsq_base.h"
#include "internal_exception.h"
#include "aicpu_ts_thread.h"
#include "stream_lite.h"
#include "hcomm_res_entity_defs.h"
#include "sqe_build_a5.h"
#include "adapter_rts_common.h"
#include "device/thread_poll_callback_mgr.h"
#undef protected
#undef private

#include "ub_transport_lite_impl.h"

using namespace Hccl;
using hcomm::ThreadPollCallbackManager;

template <typename T, typename = void>
struct HasGetTail : std::false_type {};
template <typename T>
struct HasGetTail<T, std::void_t<decltype(std::declval<const T&>().GetTail())>> : std::true_type {};

template <typename T, typename = void>
struct HasMutableGetTail : std::false_type {};
template <typename T>
struct HasMutableGetTail<T, std::void_t<decltype(std::declval<T&>().GetTail())>> : std::true_type {};

static_assert(!HasGetTail<RtsqA5>::value, "RtsqA5::GetTail must stay unavailable (use GetSharedTail)");
static_assert(!HasMutableGetTail<RtsqA5>::value, "RtsqA5 must not re-add a non-const GetTail either");
static_assert(HasGetTail<RtsqBase>::value, "RtsqBase::GetTail must stay public for existing callers");

class RtsqA5Test : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "RtsqA5 tests set up." << std::endl; }

    static void TearDownTestCase() { std::cout << "RtsqA5 tests tear down." << std::endl; }

    virtual void SetUp()
    {
        MOCKER_CPP(&RtsqBase::QuerySqBaseAddr)
            .stubs()
            .with(mockcpp::any())
            .will(returnValue(reinterpret_cast<u64>(&mockSq)));
        MOCKER_CPP(&RtsqBase::QuerySqDepth)
            .stubs()
            .with(mockcpp::any())
            .will(returnValue(static_cast<u32>(AC_SQE_MAX_CNT)));
        MOCKER_CPP(&RtsqBase::QuerySqStatusByType).stubs().with(mockcpp::any()).will(returnValue(static_cast<u32>(1)));
        MOCKER_CPP(&RtsqBase::ConfigSqStatusByType).stubs();

        std::cout << "A Test case in RtsqA5 SetUP" << std::endl;
    }

    virtual void TearDown()
    {
        SetPlfDebugConfigValue(0);
        // 重置SQE profiling置位开关，防止用例异常路径(THROW)泄漏状态污染后续用例
        Hccl::SetSqeProfilingEnabled(false);
        GlobalMockObject::verify();
        std::cout << "A Test case in RtsqA5 TearDown" << std::endl;
    }

    u32 fakedevPhyId = 0;
    u32 fakeStreamId = 1;
    u32 fakeSqId = 2;
    u8 mockSq[AC_SQE_SIZE * AC_SQE_MAX_CNT]{0};
    uint32_t mockTailSlot{0};
    HcommThreadSqContext mockTrackingContext{};

    void BindPublicSqTracking(Hccl::RtsqA5& rtsq, uint32_t sqTailTotal = 0)
    {
        mockTrackingContext = HcommThreadSqContext{};
        mockTrackingContext.type = HCOMM_THREAD_SQ_CONTEXT_TYPE_RTSQ;
        auto& context = mockTrackingContext.contextInfo.rtsqContext;
        context.sqTotaltail = sqTailTotal;
        rtsq.SetSqTailTotalShared(&context.sqTotaltail);
    }

    uint32_t& PublicSqTailTotal() { return mockTrackingContext.contextInfo.rtsqContext.sqTotaltail; }
};

TEST_F(RtsqA5Test, CCoreWithoutDfxStillSubmitsSqe)
{
    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId, false);
    rtsq.SetSqTailShared(&mockTailSlot);
    rtsq.taskId_ = 0x80000400U;
    rtsq.taskIdEnd_ = 0x80000800U;
    const auto taskId = rtsq.CurrentTaskId();
    rtsq.CCoreNotifyWait(0x1000, 0x2000, false);
    rtsq.CCoreNotifyRecord(0x3000, 0x2000);
    EXPECT_EQ(rtsq.CurrentTaskId(), taskId + 2);
}

class IsRtsqQueueSpaceSufficientTest : public RtsqA5Test {
protected:
    void SetUp() override
    {
        RtsqA5Test::SetUp();
        // 初始化测试环境
        pendingSqeCnt_ = 5; // 假设pendingSqeCnt_为5
    }
    u32 pendingSqeCnt_; // 模拟pendingSqeCnt_的值
};

TEST_F(IsRtsqQueueSpaceSufficientTest, Ut_IsRtsqQueueSpaceSufficient_When_HeadEqualTail_ExpectFalse)
{
    // 准备测试数据
    RtsqA5 fakeRtsqA5(fakedevPhyId, fakeStreamId, fakeSqId);
    fakeRtsqA5.SetSqTailShared(&mockTailSlot);
    fakeRtsqA5.pendingSqeCnt_ = pendingSqeCnt_;
    fakeRtsqA5.sqDepth_ = pendingSqeCnt_ + 1; // 设置availableSpace为pendingSqeCnt_ + 1
    fakeRtsqA5.sqHead_ = 0;                   // 设置sqHead_与sqTail为0，使GetTailToHeadDist返回sqDepth
    fakeRtsqA5.SetTail(0);                    // 以上四个变量控制GetTailToHeadDist方法的输出

    // 模拟QuerySqHead方法
    MOCKER_CPP(&RtsqA5::QuerySqHead).stubs().will(returnValue(fakeRtsqA5.sqHead_));

    // 执行测试
    bool result = fakeRtsqA5.IsRtsqQueueSpaceSufficient();

    // 验证结果
    EXPECT_FALSE(result);
}

TEST_F(IsRtsqQueueSpaceSufficientTest, Ut_IsRtsqQueueSpaceSufficient_When_HeadEqualTail_ExpectTrue)
{
    // 准备测试数据
    RtsqA5 fakeRtsqA5(fakedevPhyId, fakeStreamId, fakeSqId);
    fakeRtsqA5.SetSqTailShared(&mockTailSlot);
    fakeRtsqA5.pendingSqeCnt_ = pendingSqeCnt_;
    fakeRtsqA5.sqDepth_ = pendingSqeCnt_ + 2; // 设置availableSpace为pendingSqeCnt_ + 2
    fakeRtsqA5.sqHead_ = 0;                   // 设置sqHead_与sqTail为0，使GetTailToHeadDist返回sqDepth
    fakeRtsqA5.SetTail(0);                    // 以上四个变量控制GetTailToHeadDist方法的输出

    // 模拟QuerySqHead方法
    MOCKER_CPP(&RtsqA5::QuerySqHead).stubs().will(returnValue(fakeRtsqA5.sqHead_));

    // 执行测试
    bool result = fakeRtsqA5.IsRtsqQueueSpaceSufficient();

    // 验证结果
    EXPECT_TRUE(result);
}

// 复核分支经RefreshSqHead同步提交解回绕基准, 锚点不更新会滞后整圈
TEST_F(IsRtsqQueueSpaceSufficientTest, Ut_IsRtsqQueueSpaceSufficient_RecheckCommitsBaseSqHead)
{
    RtsqA5 fakeRtsqA5(fakedevPhyId, fakeStreamId, fakeSqId);
    fakeRtsqA5.SetSqTailShared(&mockTailSlot);
    fakeRtsqA5.sqDepth_ = 8;
    fakeRtsqA5.sqHead_ = 3; // 缓存估计: dist(2→3)=1
    fakeRtsqA5.SetTail(2);
    fakeRtsqA5.baseSqHead_ = 3;
    fakeRtsqA5.pendingSqeCnt_ = 1; // 第一级估计1 ≤ 2, 走复核分支

    MOCKER_CPP(&RtsqA5::QuerySqHead).stubs().will(returnValue(7u));

    bool result = fakeRtsqA5.IsRtsqQueueSpaceSufficient();

    EXPECT_TRUE(result);                   // 复核后dist(2→7)=5 > 2
    EXPECT_EQ(7u, fakeRtsqA5.sqHead_);     // head缓存刷新
    EXPECT_EQ(7u, fakeRtsqA5.baseSqHead_); // 解回绕基准同步提交 3 + dist(3→7)=4
}

TEST_F(RtsqA5Test, launch_task_no_loop_back)
{
    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    rtsq.LaunchTask(); // 没有SQE ，直接返回

    u32 oldTail = 0;
    u32 oldHead = 0;
    rtsq.SetTail(oldTail);
    rtsq.sqHead_ = oldHead;
    rtsq.sqDepth_ = AC_SQE_MAX_CNT;

    rtsq.RefreshInfo();
    u32 newTail = (rtsq.GetSharedTail() + rtsq.pendingSqeCnt_) % rtsq.sqDepth_;
    rtsq.LaunchTask();

    EXPECT_EQ(rtsq.GetSharedTail(), newTail);
}

TEST_F(RtsqA5Test, launch_task_with_loop_back)
{
    memset_s(mockSq, sizeof(mockSq), 0, sizeof(mockSq));
    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    u32 oldTail = AC_SQE_MAX_CNT - 1;
    u32 oldHead = AC_SQE_MAX_CNT - 2;
    rtsq.SetTail(oldTail);
    rtsq.sqHead_ = oldHead;
    rtsq.sqDepth_ = AC_SQE_MAX_CNT;

    MOCKER_CPP(&RtsqBase::QuerySqHead).stubs().with(mockcpp::any()).will(returnValue(oldHead));
    rtsq.RefreshInfo();
    rtsq.RefreshInfo();
    u32 newTail = (rtsq.GetSharedTail() + rtsq.pendingSqeCnt_) % rtsq.sqDepth_;
    rtsq.LaunchTask();

    EXPECT_EQ(rtsq.GetSharedTail(), newTail);
}

TEST_F(RtsqA5Test, launch_task_should_dump_generated_sqes_when_task_debug_enabled)
{
    SetPlfDebugConfigValue(PLF_TASK);
    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    MOCKER_CPP(&RtsqA5::QuerySqHead).stubs().will(returnValue(AC_SQE_MAX_CNT - 1));

    rtsq.NotifyWait(0);
    rtsq.SdmaCopy(0x100, 0x200, 0x300, 0x400);
    rtsq.UbDbSend(UbJettyLiteId(18, 18, 18), 0, 0, nullptr);

    EXPECT_NO_THROW(rtsq.LaunchTask());
}

TEST_F(RtsqA5Test, notify_wait)
{
    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    u32 fakeNotifyId = 0;
    rtsq.NotifyWait(fakeNotifyId);
}

TEST_F(RtsqA5Test, notify_wait_with_timeout)
{
    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    u32 fakeNotifyId = 0;
    u32 fakeTimeout = 68;
    rtsq.NotifyWait(fakeNotifyId, fakeTimeout);
}

TEST_F(RtsqA5Test, notify_record_local)
{
    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    u32 fakeNotifyId = 0;
    rtsq.NotifyRecordLoc(fakeNotifyId);
}

TEST_F(RtsqA5Test, cnt_1ton_notify_wait)
{
    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    u32 fakeNotifyId = 0;
    u32 fakeValue = 1;
    rtsq.Cnt1toNNotifyWait(fakeNotifyId, fakeValue);
}

TEST_F(RtsqA5Test, cnt_1ton_notify_record)
{
    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    u32 fakeNotifyId = 0;
    u32 fakeValue = 1;
    rtsq.Cnt1toNNotifyRecord(fakeNotifyId, fakeValue);
}

TEST_F(RtsqA5Test, cnt_nto1_notify_wait)
{
    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    u32 fakeNotifyId = 0;
    u32 fakeValue = 1;
    rtsq.CntNto1NotifyWait(fakeNotifyId, fakeValue);
}

TEST_F(RtsqA5Test, cnt_nto1_notify_record)
{
    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    u32 fakeNotifyId = 0;
    u32 fakeValue = 1;
    rtsq.CntNto1NotifyRecord(fakeNotifyId, fakeValue);
}

TEST_F(RtsqA5Test, sdma_copy)
{
    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    u64 srcAddr = 0x100;
    u64 dstAddr = 0x200;
    u32 size = 0x300;
    u32 partId = 0x400;
    rtsq.SdmaCopy(srcAddr, dstAddr, size, partId);
}

TEST_F(RtsqA5Test, sdma_reduce)
{
    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    u64 srcAddr = 0x100;
    u64 dstAddr = 0x200;
    u32 size = 0x300;
    u32 partId = 0x400;
    ReduceIn reduceIn(DataType::INT8, ReduceOp::MAX);
    rtsq.SdmaReduce(srcAddr, dstAddr, size, partId, reduceIn);
}

TEST_F(RtsqA5Test, sdma_reduce_failed)
{
    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    u64 srcAddr = 0x100;
    u64 dstAddr = 0x200;
    u32 size = 0x300;
    u32 partId = 0x400;
    ReduceIn reduceIn(DataType::UINT8, ReduceOp::MAX);

    EXPECT_THROW(rtsq.SdmaReduce(srcAddr, dstAddr, size, partId, reduceIn), Hccl::InternalException);
}

TEST_F(RtsqA5Test, ub_db_send)
{
    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    u32 dieId = 0;
    u32 funcId = 0;
    UbJettyLiteId jettyId(18, 18, 18);
    u32 piVal = 0;
    rtsq.UbDbSend(jettyId, piVal, 0, nullptr);
}

TEST_F(RtsqA5Test, ub_direct_send)
{
    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    u32 dieId = 0;
    u32 funcId = 0;
    UbJettyLiteId jettyId(18, 18, 18);
    u32 dwqeSize = 128;
    u8 dwqe[128]{0};
    rtsq.UbDirectSend(jettyId, dwqeSize, dwqe);
}

TEST_F(RtsqA5Test, ub_write_value)
{
    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    u64 dbAddr = 0;
    u32 piVal = 0;
    rtsq.UbWriteValue(dbAddr, piVal);
}

TEST_F(RtsqA5Test, query_sq_status_by_type)
{
    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    GlobalMockObject::reset();
    MOCKER(halSqCqQuery).stubs().with(mockcpp::any(), mockcpp::any()).will(returnValue(1));
    EXPECT_THROW(rtsq.QuerySqStatusByType(drvSqCqPropType_t::DRV_SQCQ_PROP_SQ_CQE_STATUS), DrvApiException);
}

TEST_F(RtsqA5Test, query_sq_base_addr)
{
    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    GlobalMockObject::reset();
    MOCKER(halSqCqQuery).stubs().with(mockcpp::any(), mockcpp::any()).will(returnValue(1));
    EXPECT_THROW(rtsq.QuerySqBaseAddr(), DrvApiException);
}

TEST_F(RtsqA5Test, config_sq_status_by_type)
{
    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    GlobalMockObject::reset();
    MOCKER(halSqCqConfig).stubs().with(mockcpp::any(), mockcpp::any()).will(returnValue(1));
    EXPECT_THROW(rtsq.ConfigSqStatusByType(drvSqCqPropType_t::DRV_SQCQ_PROP_SQ_TAIL, 1), DrvApiException);
}

TEST_F(RtsqA5Test, Ut_CopyLocBufToSq_E_INTERNAL)
{
    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    MOCKER_CPP(&RtsqA5::QuerySqHead).stubs().with(mockcpp::any()).will(returnValue(2));
    rtsq.SetTail(6);
    rtsq.sqDepth_ = 16;
    rtsq.pendingSqeCnt_ = 8;
    MOCKER(memcpy_sOptAsm).stubs().with(mockcpp::any()).will(returnValue(1));
    EXPECT_EQ(rtsq.CopySqeBufToSq(rtsq.locBuf), HCCL_E_INTERNAL);

    rtsq.pendingSqeCnt_ = 11;
    MOCKER(memcpy_sOptAsm).stubs().with(mockcpp::any()).will(returnValue(1));
    EXPECT_EQ(rtsq.CopySqeBufToSq(rtsq.locBuf), HCCL_E_INTERNAL);

    MOCKER_CPP(&RtsqA5::QuerySqHead).stubs().with(mockcpp::any()).will(returnValue(10));
    rtsq.SetTail(1);
    rtsq.sqDepth_ = 16;
    rtsq.pendingSqeCnt_ = 8;
    MOCKER(memcpy_sOptAsm).stubs().with(mockcpp::any()).will(returnValue(1));
    EXPECT_EQ(rtsq.CopySqeBufToSq(rtsq.locBuf), HCCL_E_INTERNAL);
}

TEST_F(RtsqA5Test, Ut_CopyLocBufToSq_When_TailNotLessThanSqDepth_Expect_Internal)
{
    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    rtsq.sqDepth_ = 16;
    rtsq.sqHead_ = 0;
    rtsq.pendingSqeCnt_ = 8;
    rtsq.SetTail(rtsq.sqDepth_);
    // 桩返回成功，使返回值只取决于越界守卫；改成失败会让本用例失去区分能力
    MOCKER(memcpy_sOptAsm).stubs().with(mockcpp::any()).will(returnValue(0));
    EXPECT_EQ(rtsq.CopySqeBufToSq(rtsq.locBuf), HCCL_E_INTERNAL);
}

TEST_F(RtsqA5Test, Ut_TryLaunchTask_When_PendingSqeCnt_IsZero_Expect_NoAction)
{
    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    rtsq.pendingSqeCnt_ = 0;

    rtsq.TryLaunchTask();

    EXPECT_EQ(rtsq.pendingSqeCnt_, 0);
}

TEST_F(RtsqA5Test, Ut_TryLaunchTask_When_HasEnoughSpace_Expect_LaunchTask)
{
    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    rtsq.SetTail(0);
    rtsq.sqHead_ = 0;
    rtsq.sqDepth_ = AC_SQE_MAX_CNT;
    rtsq.pendingSqeCnt_ = 5;

    MOCKER_CPP(&RtsqA5::QuerySqHead).stubs().will(returnValue(10));

    rtsq.TryLaunchTask();

    EXPECT_EQ(rtsq.pendingSqeCnt_, 0);
}

TEST_F(RtsqA5Test, UT_CheckLaunchTaskStatus_CallbackReturnSuspending_Expect_PendingSqeCntResetAndNoThrow)
{
    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    rtsq.SetTail(8);
    rtsq.sqHead_ = 16;
    rtsq.sqDepth_ = AC_SQE_MAX_CNT;
    rtsq.pendingSqeCnt_ = 16;
    rtsq.sqFullTimeout_ = 10;

    auto startTime = std::chrono::steady_clock::now();
    auto curTime = startTime + std::chrono::seconds(5);
    rtsq.checkExecStatusCallback_ = [](bool isTimeout) {
        return HCCL_E_SUSPENDING;
    };

    EXPECT_NO_THROW(rtsq.CheckLaunchTaskStatus(startTime, curTime, "Rtsq full"));
    EXPECT_EQ(rtsq.pendingSqeCnt_, 0);
}

TEST_F(RtsqA5Test, UT_CheckLaunchTaskStatus_CallbackReturnSuspendingWithTimeout_Expect_NoThrow)
{
    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    rtsq.SetTail(8);
    rtsq.sqHead_ = 16;
    rtsq.sqDepth_ = AC_SQE_MAX_CNT;
    rtsq.pendingSqeCnt_ = 16;
    rtsq.sqFullTimeout_ = 1;

    auto startTime = std::chrono::steady_clock::now() - std::chrono::seconds(10);
    auto curTime = std::chrono::steady_clock::now();
    rtsq.checkExecStatusCallback_ = [](bool isTimeout) {
        return HCCL_E_SUSPENDING;
    };

    EXPECT_NO_THROW(rtsq.CheckLaunchTaskStatus(startTime, curTime, "Rtsq full"));
    EXPECT_EQ(rtsq.pendingSqeCnt_, 0);
}

TEST_F(RtsqA5Test, UT_CheckLaunchTaskStatus_CallbackReturnSuspendingZeroPending_Expect_NormalReturn)
{
    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    rtsq.pendingSqeCnt_ = 0;
    rtsq.sqFullTimeout_ = 10;

    auto startTime = std::chrono::steady_clock::now();
    auto curTime = startTime + std::chrono::seconds(5);
    rtsq.checkExecStatusCallback_ = [](bool isTimeout) {
        return HCCL_E_SUSPENDING;
    };

    EXPECT_NO_THROW(rtsq.CheckLaunchTaskStatus(startTime, curTime, "Rtsq full"));
    EXPECT_EQ(rtsq.pendingSqeCnt_, 0);
}

TEST_F(RtsqA5Test, UT_CheckLaunchTaskStatus_CallbackReturnErrorWithNoTimeout_Expect_ThrowException)
{
    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    rtsq.pendingSqeCnt_ = 16;
    rtsq.sqFullTimeout_ = 10;

    auto startTime = std::chrono::steady_clock::now();
    auto curTime = startTime + std::chrono::seconds(5);
    rtsq.checkExecStatusCallback_ = [](bool isTimeout) {
        return HCCL_E_INTERNAL;
    };

    EXPECT_THROW(rtsq.CheckLaunchTaskStatus(startTime, curTime, "Rtsq full"), Hccl::InternalException);
}

TEST_F(RtsqA5Test, UT_CheckLaunchTaskStatus_CallbackNullWithTimeout_Expect_ThrowException)
{
    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    rtsq.pendingSqeCnt_ = 16;
    rtsq.sqFullTimeout_ = 1;
    rtsq.checkExecStatusCallback_ = nullptr;

    auto startTime = std::chrono::steady_clock::now() - std::chrono::seconds(10);
    auto curTime = std::chrono::steady_clock::now();

    EXPECT_THROW(rtsq.CheckLaunchTaskStatus(startTime, curTime, "Rtsq full"), Hccl::InternalException);
}

// ===================== RefreshSqeHeaderTaskField Tests =====================

TEST_F(RtsqA5Test, Ut_RefreshSqeHeaderTaskField_SetsTaskFields)
{
    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    rtsq.taskId_ = 0x00010002U;

    std::vector<uint8_t> sqeBuf(AC_SQE_SIZE, 0);
    auto* header = reinterpret_cast<Rt91095StarsSqeHeader*>(sqeBuf.data());
    header->rtStreamId = 0;
    header->taskId = 0;

    rtsq.RefreshSqeHeaderTaskField(header);

    EXPECT_EQ(header->rtStreamId, static_cast<uint16_t>(0x0002));
    EXPECT_EQ(header->taskId, static_cast<uint16_t>(0x0001));
}

TEST_F(RtsqA5Test, Ut_RefreshSqeHeaderTaskField_IncrementsTaskId)
{
    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    u32 initialTaskId = rtsq.taskId_;

    std::vector<uint8_t> sqeBuf(AC_SQE_SIZE, 0);
    auto* header = reinterpret_cast<Rt91095StarsSqeHeader*>(sqeBuf.data());

    rtsq.RefreshSqeHeaderTaskField(header);

    EXPECT_EQ(rtsq.taskId_, initialTaskId + 1);
}

TEST_F(RtsqA5Test, Ut_RefreshSqeHeaderTaskField_MultipleCalls_TaskIdIncrementsEachTime)
{
    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    u32 initialTaskId = rtsq.taskId_;

    std::vector<uint8_t> sqeBuf(AC_SQE_SIZE, 0);
    auto* header = reinterpret_cast<Rt91095StarsSqeHeader*>(sqeBuf.data());

    rtsq.RefreshSqeHeaderTaskField(header);
    u32 taskIdAfterFirst = rtsq.taskId_;

    rtsq.RefreshSqeHeaderTaskField(header);
    u32 taskIdAfterSecond = rtsq.taskId_;

    EXPECT_EQ(taskIdAfterFirst, initialTaskId + 1);
    EXPECT_EQ(taskIdAfterSecond, initialTaskId + 2);
}

TEST_F(RtsqA5Test, Ut_RefreshSqeHeaderTaskField_PreservesOtherHeaderFields)
{
    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    rtsq.taskId_ = 0;

    std::vector<uint8_t> sqeBuf(AC_SQE_SIZE, 0);
    auto* header = reinterpret_cast<Rt91095StarsSqeHeader*>(sqeBuf.data());
    header->type = static_cast<uint8_t>(Rt91095StarsSqeType::RT_91095_SQE_TYPE_NOTIFY_WAIT);
    header->wrCqe = 1;
    header->numBlocks = 0xABCD;

    rtsq.RefreshSqeHeaderTaskField(header);

    EXPECT_EQ(header->type, static_cast<uint8_t>(Rt91095StarsSqeType::RT_91095_SQE_TYPE_NOTIFY_WAIT));
    EXPECT_EQ(header->wrCqe, 1U);
    EXPECT_EQ(header->numBlocks, static_cast<uint16_t>(0xABCD));
}

// ===================== LaunchNewTask Tests =====================

TEST_F(RtsqA5Test, Ut_LaunchNewTask_PendingSqeCntNotZero_Expect_E_Internal)
{
    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    rtsq.pendingSqeCnt_ = 5;
    rtsq.SetTail(0);
    rtsq.sqHead_ = 0;
    rtsq.sqDepth_ = AC_SQE_MAX_CNT;

    std::vector<uint8_t> sqeArray(AC_SQE_SIZE * 2, 0);
    EXPECT_EQ(rtsq.LaunchNewTask(sqeArray.data(), 2), HcclResult::HCCL_E_INTERNAL);
}

TEST_F(RtsqA5Test, Ut_LaunchNewTask_Success_UpdatesTailAndResetsPendingSqeCnt)
{
    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    rtsq.pendingSqeCnt_ = 0;
    rtsq.SetTail(0);
    rtsq.sqHead_ = 0;
    rtsq.sqDepth_ = AC_SQE_MAX_CNT;

    MOCKER_CPP(&RtsqA5::QuerySqHead).stubs().will(returnValue(static_cast<u32>(0)));

    std::vector<uint8_t> sqeArray(AC_SQE_SIZE * 3, 0);
    u32 sqeCount = 3;
    u32 expectedTail = (rtsq.GetSharedTail() + sqeCount) % rtsq.sqDepth_;

    EXPECT_EQ(rtsq.LaunchNewTask(sqeArray.data(), sqeCount), HcclResult::HCCL_SUCCESS);

    EXPECT_EQ(rtsq.GetSharedTail(), expectedTail);
    EXPECT_EQ(rtsq.pendingSqeCnt_, 0U);
}

TEST_F(RtsqA5Test, Ut_LaunchNewTask_Success_CopiesSqeToSqBuffer)
{
    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    rtsq.pendingSqeCnt_ = 0;
    rtsq.SetTail(0);
    rtsq.sqHead_ = 0;
    rtsq.sqDepth_ = AC_SQE_MAX_CNT;

    MOCKER_CPP(&RtsqA5::QuerySqHead).stubs().will(returnValue(static_cast<u32>(0)));

    std::vector<uint8_t> sqeArray(AC_SQE_SIZE * 2, 0);
    auto* header0 = reinterpret_cast<Rt91095StarsSqeHeader*>(sqeArray.data());
    header0->type = static_cast<uint8_t>(Rt91095StarsSqeType::RT_91095_SQE_TYPE_NOTIFY_WAIT);
    auto* header1 = reinterpret_cast<Rt91095StarsSqeHeader*>(sqeArray.data() + AC_SQE_SIZE);
    header1->type = static_cast<uint8_t>(Rt91095StarsSqeType::RT_91095_SQE_TYPE_SDMA);

    EXPECT_EQ(rtsq.LaunchNewTask(sqeArray.data(), 2), HcclResult::HCCL_SUCCESS);

    auto* sqHeader0 = reinterpret_cast<Rt91095StarsSqeHeader*>(mockSq);
    auto* sqHeader1 = reinterpret_cast<Rt91095StarsSqeHeader*>(mockSq + AC_SQE_SIZE);
    EXPECT_EQ(sqHeader0->type, static_cast<uint8_t>(Rt91095StarsSqeType::RT_91095_SQE_TYPE_NOTIFY_WAIT));
    EXPECT_EQ(sqHeader1->type, static_cast<uint8_t>(Rt91095StarsSqeType::RT_91095_SQE_TYPE_SDMA));
}

TEST_F(RtsqA5Test, Ut_LaunchNewTask_WithLoopback_Success)
{
    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    rtsq.pendingSqeCnt_ = 0;
    rtsq.SetTail(AC_SQE_MAX_CNT - 1); // 255
    rtsq.sqHead_ = 4;                 // availableSpace = 256 - (255 - 4) = 5 > 3
    rtsq.sqDepth_ = AC_SQE_MAX_CNT;

    std::vector<uint8_t> sqeArray(AC_SQE_SIZE * 3, 0);
    u32 sqeCount = 3;
    u32 expectedTail = (rtsq.GetSharedTail() + sqeCount) % rtsq.sqDepth_;

    EXPECT_EQ(rtsq.LaunchNewTask(sqeArray.data(), sqeCount), HcclResult::HCCL_SUCCESS);

    EXPECT_EQ(rtsq.GetSharedTail(), expectedTail);
    EXPECT_EQ(rtsq.pendingSqeCnt_, 0U);
}

TEST_F(RtsqA5Test, Ut_LaunchNewTask_SingleSqe_Success)
{
    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    rtsq.pendingSqeCnt_ = 0;
    rtsq.SetTail(0);
    rtsq.sqHead_ = 0;
    rtsq.sqDepth_ = AC_SQE_MAX_CNT;

    MOCKER_CPP(&RtsqA5::QuerySqHead).stubs().will(returnValue(static_cast<u32>(0)));

    std::vector<uint8_t> sqeArray(AC_SQE_SIZE, 0);
    auto* header = reinterpret_cast<Rt91095StarsSqeHeader*>(sqeArray.data());
    header->type = static_cast<uint8_t>(Rt91095StarsSqeType::RT_91095_SQE_TYPE_NOTIFY_RECORD);

    EXPECT_EQ(rtsq.LaunchNewTask(sqeArray.data(), 1), HcclResult::HCCL_SUCCESS);

    EXPECT_EQ(rtsq.GetSharedTail(), 1U);
    EXPECT_EQ(rtsq.pendingSqeCnt_, 0U);

    auto* sqHeader = reinterpret_cast<Rt91095StarsSqeHeader*>(mockSq);
    EXPECT_EQ(sqHeader->type, static_cast<uint8_t>(Rt91095StarsSqeType::RT_91095_SQE_TYPE_NOTIFY_RECORD));
}

TEST_F(RtsqA5Test, Ut_SqeProfilingDisabled_SqeProfStaysZero)
{
    Hccl::SetSqeProfilingEnabled(false);

    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    rtsq.NotifyWait(0);

    auto* header = reinterpret_cast<Rt91095StarsSqeHeader*>(rtsq.locBuf);
    EXPECT_EQ(header->sqeProf, 0U);
}

TEST_F(RtsqA5Test, Ut_SqeProfilingEnabled_SqeProfSetToOne)
{
    Hccl::SetSqeProfilingEnabled(true);

    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    rtsq.NotifyWait(0);

    auto* header = reinterpret_cast<Rt91095StarsSqeHeader*>(rtsq.locBuf);
    EXPECT_EQ(header->sqeProf, 1U);

    Hccl::SetSqeProfilingEnabled(false);
}

TEST_F(RtsqA5Test, Ut_NotifyWait_WithProfiling_SqeProfSetToOne)
{
    Hccl::SetSqeProfilingEnabled(true);

    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    rtsq.NotifyWait(0);

    auto* header = reinterpret_cast<Rt91095StarsSqeHeader*>(rtsq.locBuf);
    EXPECT_EQ(header->sqeProf, 1U);

    Hccl::SetSqeProfilingEnabled(false);
}

TEST_F(RtsqA5Test, Ut_SdmaCopy_WithProfiling_SqeProfSetToOne)
{
    Hccl::SetSqeProfilingEnabled(true);

    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    rtsq.SdmaCopy(0x100, 0x200, 0x300, 0x400);

    auto* header = reinterpret_cast<Rt91095StarsSqeHeader*>(rtsq.locBuf);
    EXPECT_EQ(header->sqeProf, 1U);

    Hccl::SetSqeProfilingEnabled(false);
}

TEST_F(RtsqA5Test, Ut_NotifyWait_WithoutProfiling_SqeProfStaysZero)
{
    Hccl::SetSqeProfilingEnabled(false);

    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    rtsq.NotifyWait(0);

    auto* header = reinterpret_cast<Rt91095StarsSqeHeader*>(rtsq.locBuf);
    EXPECT_EQ(header->sqeProf, 0U);
}

TEST_F(RtsqA5Test, Ut_SqeProfiling_ToggleOffThenBuild_SqeProfStaysZero)
{
    // 开关推送关闭后，后续构建的SQE不再置位
    Hccl::SetSqeProfilingEnabled(true);
    Hccl::SetSqeProfilingEnabled(false);

    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    rtsq.NotifyWait(0);

    auto* header = reinterpret_cast<Rt91095StarsSqeHeader*>(rtsq.locBuf);
    EXPECT_EQ(header->sqeProf, 0U);
}

TEST_F(RtsqA5Test, Ut_NotifyWait_EnabledOnOtherThread_SqeProfStaysZero)
{
    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    // 开关为线程级变量：其他线程置1不影响本线程，本线程未经报到口开启时读初始值0
    std::thread toggleThread([]() {
        Hccl::SetSqeProfilingEnabled(true);
    });
    toggleThread.join();

    std::thread buildThread([&rtsq]() {
        rtsq.NotifyWait(0);
    });
    buildThread.join();

    auto* header = reinterpret_cast<Rt91095StarsSqeHeader*>(rtsq.locBuf);
    EXPECT_EQ(header->sqeProf, 0U);

    // 同线程内开启后构建，置位生效：第二次NotifyWait写入locBuf第二槽位，须取新槽位header断言
    Hccl::SetSqeProfilingEnabled(true);
    rtsq.NotifyWait(0);
    auto* secondHeader = reinterpret_cast<Rt91095StarsSqeHeader*>(rtsq.locBuf + RTSQ_SQE_SIZE);
    EXPECT_EQ(secondHeader->sqeProf, 1U);

    Hccl::SetSqeProfilingEnabled(false);
}

TEST_F(RtsqA5Test, Ut_InlineBuildFunctions_WithProfiling_SqeProfSetToOne)
{
    Hccl::SetSqeProfilingEnabled(true);
    std::vector<uint8_t> sqeBuf(128, 0);
    auto* header = reinterpret_cast<Rt91095StarsSqeHeader*>(sqeBuf.data());
    auto resetAndBuild = [&sqeBuf, header](auto buildFunc) {
        std::fill(sqeBuf.begin(), sqeBuf.end(), 0);
        buildFunc();
        return header->sqeProf;
    };

    // 内联Build函数10个（.h）
    EXPECT_EQ(1U, resetAndBuild([&]() {
                  Hccl::BuildA5SqeNotifyWait(1, 1, 1, sqeBuf.data());
              }));
    EXPECT_EQ(1U, resetAndBuild([&]() {
                  Hccl::BuildA5SqeNotifyWait(1, 1, 1, 68, sqeBuf.data());
              }));
    EXPECT_EQ(1U, resetAndBuild([&]() {
                  Hccl::BuildA5SqeNotifyRecord(1, 1, 1, sqeBuf.data());
              }));
    EXPECT_EQ(1U, resetAndBuild([&]() {
                  Hccl::BuildA5SqeCnt1toNNotifyRecord(1, 1, 1, 8, sqeBuf.data());
              }));
    EXPECT_EQ(1U, resetAndBuild([&]() {
                  Hccl::BuildA5SqeCnt1toNNotifyWait(1, 1, 1, 8, sqeBuf.data());
              }));
    EXPECT_EQ(1U, resetAndBuild([&]() {
                  Hccl::BuildA5SqeCntNto1NotifyRecord(1, 1, 1, 8, sqeBuf.data());
              }));
    EXPECT_EQ(1U, resetAndBuild([&]() {
                  Hccl::BuildA5SqeCntNto1NotifyWait(1, 1, 1, 8, sqeBuf.data());
              }));
    EXPECT_EQ(1U, resetAndBuild([&]() {
                  Hccl::BuildA5SqeSdmaCopy(1, 1, 0x100, 0x200, 0x30, 0, 0, sqeBuf.data());
              }));
    EXPECT_EQ(1U, resetAndBuild([&]() {
                  Hccl::BuildA5SqeUbDbSend(1, 1, Hccl::UbJettyLiteId(0, 1, 2), 3, sqeBuf.data());
              }));
    EXPECT_EQ(1U, resetAndBuild([&]() {
                  Hccl::BuildA5SqeP2pWriteValue(1, 1, 0x1000, 0x5a, sqeBuf.data());
              }));

    Hccl::SetSqeProfilingEnabled(false);
}

TEST_F(RtsqA5Test, Ut_NonInlineBuild_WithProfiling_SqeProfSetToOne)
{
    Hccl::SetSqeProfilingEnabled(true);
    // COND类型SQE约68字节，buffer开128字节覆盖全部SQE类型
    std::vector<uint8_t> sqeBuf(128, 0);
    auto* header1 = reinterpret_cast<Rt91095StarsSqeHeader*>(sqeBuf.data());
    auto resetAndBuild = [&sqeBuf, header1](auto buildFunc) {
        std::fill(sqeBuf.begin(), sqeBuf.end(), 0);
        buildFunc();
        return header1->sqeProf;
    };

    // 非内联Build函数3个（.cc），last=true/false分别覆盖clear与nop分支
    EXPECT_EQ(1U, resetAndBuild([&]() {
                  Hccl::BuildA5SqeCCoreNotifyWait(1, 1, 0x2000, 0x2004, true, sqeBuf.data());
              }));
    EXPECT_EQ(1U, resetAndBuild([&]() {
                  Hccl::BuildA5SqeCCoreNotifyWait(1, 1, 0x2000, 0x2004, false, sqeBuf.data());
              }));
    EXPECT_EQ(1U, resetAndBuild([&]() {
                  Hccl::BuildA5SqeCCoreNotifyRecord(1, 1, 0x3000, 0x3004, sqeBuf.data());
              }));
    EXPECT_EQ(1U, resetAndBuild([&]() {
                  Hccl::BuildA5SqeRdmaDbSend(1, 1, 0x4000, 0x1234, sqeBuf.data());
              }));

    Hccl::SetSqeProfilingEnabled(false);
}

TEST_F(RtsqA5Test, Ut_NonInlineBuild_WithoutProfiling_SqeProfStaysZero)
{
    Hccl::SetSqeProfilingEnabled(false);
    std::vector<uint8_t> sqeBuf(128, 0);
    auto* header = reinterpret_cast<Rt91095StarsSqeHeader*>(sqeBuf.data());

    Hccl::BuildA5SqeCCoreNotifyWait(1, 1, 0x2000, 0x2004, true, sqeBuf.data());
    EXPECT_EQ(header->sqeProf, 0U);

    std::fill(sqeBuf.begin(), sqeBuf.end(), 0);
    Hccl::BuildA5SqeCCoreNotifyRecord(1, 1, 0x3000, 0x3004, sqeBuf.data());
    EXPECT_EQ(header->sqeProf, 0U);

    std::fill(sqeBuf.begin(), sqeBuf.end(), 0);
    Hccl::BuildA5SqeRdmaDbSend(1, 1, 0x4000, 0x1234, sqeBuf.data());
    EXPECT_EQ(header->sqeProf, 0U);
}

/* ---------- RefreshSqHead（解回绕） ---------- */

TEST_F(RtsqA5Test, Ut_RefreshSqHead_NormalAdvance_ExpectBaseUpdated)
{
    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    rtsq.sqDepth_ = 8;
    rtsq.dbSendDepth_ = 16;
    rtsq.baseSqHead_ = 4;

    MOCKER_CPP(&RtsqA5::QuerySqHead).stubs().will(returnValue(7u));

    rtsq.RefreshSqHead();
    EXPECT_EQ(7u, rtsq.sqHead_);
    EXPECT_EQ(7u, rtsq.baseSqHead_);
}

TEST_F(RtsqA5Test, Ut_RefreshSqHead_SqHeadWraparound_ExpectBaseUnwrapped)
{
    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    rtsq.sqDepth_ = 8;
    rtsq.dbSendDepth_ = 16;
    rtsq.baseSqHead_ = 7;

    // 硬件head从7绕回2, 解回绕后base = 7 + 3 = 10(越过回绕点, 不回退)
    MOCKER_CPP(&RtsqA5::QuerySqHead).stubs().will(returnValue(2u));

    rtsq.RefreshSqHead();
    EXPECT_EQ(2u, rtsq.sqHead_);
    EXPECT_EQ(10u, rtsq.baseSqHead_);
}

TEST_F(RtsqA5Test, Ut_RefreshSqHead_ReachMaxSize_ExpectWrapToStart)
{
    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    rtsq.sqDepth_ = 8;
    rtsq.dbSendDepth_ = 16;
    rtsq.baseSqHeadMaxSize_ = 16; // 测试用小上限
    rtsq.baseSqHead_ = 15;        // 15%8=7, 硬件head绕回0, 前进1格越过上限

    MOCKER_CPP(&RtsqA5::QuerySqHead).stubs().will(returnValue(0u));

    rtsq.RefreshSqHead();
    EXPECT_EQ(0u, rtsq.sqHead_);
    EXPECT_EQ(0u, rtsq.baseSqHead_); // 15+1=16 → 回绕 0
}

/* ---------- DeriveUnwrappedSqHead（账本→解回绕 head） ---------- */

// 分支 1：正常推进，lag <= tail
TEST_F(RtsqA5Test, Ut_DeriveUnwrappedSqHead_NormalAdvance_ExpectTailMinusLag)
{
    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.sqDepth_ = 8;
    rtsq.baseSqHeadMaxSize_ = 4294967280U; // = (UINT32_MAX/8)*8-8，与生产取值一致
    rtsq.SetSqTailShared(&mockTailSlot);
    BindPublicSqTracking(rtsq, 20);
    mockTailSlot = 7;
    MOCKER_CPP(&RtsqA5::QuerySqHead).stubs().will(returnValue(5u));
    // lag = (7 + 8 - 5) % 8 = 2 → newHead = 20 - 2 = 18
    EXPECT_EQ(18U, rtsq.DeriveUnwrappedSqHead());
}

// 分支 2：tail < lag，走 baseSqHeadMaxSize_ 回绕分支
TEST_F(RtsqA5Test, Ut_DeriveUnwrappedSqHead_LagExceedsTail_ExpectWrapped)
{
    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.sqDepth_ = 8;
    rtsq.baseSqHeadMaxSize_ = 4294967280U;
    rtsq.SetSqTailShared(&mockTailSlot);
    BindPublicSqTracking(rtsq, 1);
    mockTailSlot = 7;
    MOCKER_CPP(&RtsqA5::QuerySqHead).stubs().will(returnValue(5u));
    // lag = 2 > tail = 1 → newHead = 4294967280 + 1 - 2
    EXPECT_EQ(4294967279U, rtsq.DeriveUnwrappedSqHead());
}

// 分支 3：未绑定共享指针，回退本地 sqTailTotal_ / GetTail()
TEST_F(RtsqA5Test, Ut_DeriveUnwrappedSqHead_UnboundFallbackToLocal)
{
    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.sqDepth_ = 8;
    rtsq.baseSqHeadMaxSize_ = 4294967280U;
    rtsq.sqTailTotal_ = 30;
    rtsq.SetTail(6);
    MOCKER_CPP(&RtsqA5::QuerySqHead).stubs().will(returnValue(6u));
    EXPECT_EQ(30U, rtsq.DeriveUnwrappedSqHead());
}

/* ---------- UbDbSend (seqIdx + DbSendSlotMeta) ---------- */

TEST_F(RtsqA5Test, UbDbSend_ExpectAllRecordedInOrder)
{
    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    UbJettyLiteId jettyId(18, 18, 18);
    UbTransportLiteImpl* fakeKey = reinterpret_cast<UbTransportLiteImpl*>(0x5678);

    rtsq.UbDbSend(jettyId, 7, 0, nullptr);
    rtsq.UbDbSend(jettyId, 8, 1, fakeKey);
    rtsq.UbDbSend(jettyId, 9, 2, nullptr);
    rtsq.UbDbSend(jettyId, 10, 3, fakeKey);

    // null与有效transport均记录, seqIdx/piValue按调用顺序
    EXPECT_EQ(4u, rtsq.dbSendTail_);
    u32 slot0 = 0 % rtsq.dbSendDepth_;
    u32 slot1 = 1 % rtsq.dbSendDepth_;
    u32 slot2 = 2 % rtsq.dbSendDepth_;
    u32 slot3 = 3 % rtsq.dbSendDepth_;
    EXPECT_EQ(nullptr, rtsq.dbSendSlots_[slot0].transport);
    EXPECT_EQ(0u, rtsq.dbSendSlots_[slot0].seqIdx);
    EXPECT_EQ(7u, rtsq.dbSendSlots_[slot0].piValue);
    EXPECT_EQ(fakeKey, rtsq.dbSendSlots_[slot1].transport);
    EXPECT_EQ(1u, rtsq.dbSendSlots_[slot1].seqIdx);
    EXPECT_EQ(8u, rtsq.dbSendSlots_[slot1].piValue);
    EXPECT_EQ(nullptr, rtsq.dbSendSlots_[slot2].transport);
    EXPECT_EQ(2u, rtsq.dbSendSlots_[slot2].seqIdx);
    EXPECT_EQ(9u, rtsq.dbSendSlots_[slot2].piValue);
    EXPECT_EQ(fakeKey, rtsq.dbSendSlots_[slot3].transport);
    EXPECT_EQ(3u, rtsq.dbSendSlots_[slot3].seqIdx);
    EXPECT_EQ(10u, rtsq.dbSendSlots_[slot3].piValue);
}

// 环满: UbDbSend在调用RecordDbSendSlot前提前检查并上抛, 避免进入反压等待dispatch清零pendingSqeCnt_
// 致AddWqeArray已登记的落位错位; 并在构建SQE前中止, 不产生无记录SQE(其CI将永久丢失)
TEST_F(RtsqA5Test, Ut_UbDbSend_DbSendSlotsFull_ExpectThrowAndNoSqeBuilt)
{
    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    rtsq.sqDepth_ = 8;
    rtsq.dbSendDepth_ = 16;
    rtsq.dbSendSlots_.assign(16, DbSendSlotMeta{});
    rtsq.dbSendHead_ = 0;
    rtsq.dbSendTail_ = 15; // nextTail回绕到0 == dbSendHead_, 环满
    u32 taskIdBefore = rtsq.taskId_;

    EXPECT_THROW(rtsq.UbDbSend(UbJettyLiteId(18, 18, 18), 1, 0, nullptr), Hccl::InternalException);
    EXPECT_EQ(15u, rtsq.dbSendTail_);                    // 记录未写入, tail不推进
    EXPECT_EQ(0u, rtsq.pendingSqeCnt_);                  // SQE未构建入批次: 异常在BuildA5SqeUbDbSend前中止
    EXPECT_EQ(taskIdBefore, rtsq.taskId_);               // taskId未消耗
    EXPECT_EQ(nullptr, rtsq.dbSendSlots_[15].transport); // 槽位未被写入
}

TEST_F(RtsqA5Test, Ut_RecordDbSendSlot_RecordsWrapSlotIdxAndAdvancesTail)
{
    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    rtsq.sqDepth_ = 8;
    rtsq.dbSendDepth_ = 16;
    rtsq.dbSendSlots_.assign(16, DbSendSlotMeta{});
    rtsq.SetTail(2);
    BindPublicSqTracking(rtsq, 2); // 绝对tail与环内tail对齐(未回绕)
    rtsq.dbSendHead_ = 0;
    rtsq.dbSendTail_ = 0;
    UbTransportLiteImpl* key = reinterpret_cast<UbTransportLiteImpl*>(0x9999);

    EXPECT_EQ(HCCL_SUCCESS, rtsq.RecordDbSendSlot(key, 3, 5, 100)); // wrapSlotIdx = 绝对tail(2) + 批内偏移(3) = 5

    EXPECT_EQ(1u, rtsq.dbSendTail_);
    EXPECT_EQ(key, rtsq.dbSendSlots_[0].transport);
    EXPECT_EQ(5u, rtsq.dbSendSlots_[0].wrapSlotIdx);
    EXPECT_EQ(5u, rtsq.dbSendSlots_[0].seqIdx);
    EXPECT_EQ(100u, rtsq.dbSendSlots_[0].piValue);
}

// 环满+通信域异常(非SUSPENDING): 等待内CheckLaunchTaskStatus收口为错误码, 不再上抛
TEST_F(RtsqA5Test, Ut_RecordDbSendSlot_DbSendSlotsFull_ExecError_Expect_ReturnErrorCode)
{
    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    rtsq.sqDepth_ = 8;
    rtsq.dbSendDepth_ = 16;
    rtsq.dbSendSlots_.assign(16, DbSendSlotMeta{});
    rtsq.dbSendHead_ = 0;
    rtsq.dbSendTail_ = 15;
    rtsq.sqFullTimeout_ = 10;
    rtsq.checkExecStatusCallback_ = [](bool isTimeout) {
        return HCCL_E_INTERNAL;
    };

    EXPECT_EQ(HCCL_E_INTERNAL, rtsq.RecordDbSendSlot(nullptr, 0, 0, 0)); // 异常收口为错误码
    EXPECT_EQ(15u, rtsq.dbSendTail_);                                    // 记录未写入, tail不推进
}

// 环满+SUSPENDING: 跳过记录视同成功
TEST_F(RtsqA5Test, Ut_RecordDbSendSlot_DbSendSlotsFull_Suspending_ExpectSkipRecord)
{
    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    rtsq.sqDepth_ = 8;
    rtsq.dbSendDepth_ = 16;
    rtsq.dbSendSlots_.assign(16, DbSendSlotMeta{});
    rtsq.dbSendHead_ = 0;
    rtsq.dbSendTail_ = 15;
    rtsq.sqFullTimeout_ = 10;
    rtsq.checkExecStatusCallback_ = [](bool isTimeout) {
        return HCCL_E_SUSPENDING;
    };

    EXPECT_EQ(HCCL_SUCCESS, rtsq.RecordDbSendSlot(nullptr, 0, 0, 0)); // 挂起跳过记录, 视同成功
    EXPECT_EQ(15u, rtsq.dbSendTail_);
    EXPECT_EQ(0u, rtsq.pendingSqeCnt_); // SUSPENDING时清空挂起SQE
}

// 环满等待至后台出队腾出空位: 记录成功写入回绕槽位
TEST_F(RtsqA5Test, Ut_RecordDbSendSlot_DbSendSlotsFull_WaitUntilDrained_ExpectRecordSuccess)
{
    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    rtsq.sqDepth_ = 8;
    rtsq.dbSendDepth_ = 16;
    rtsq.dbSendSlots_.assign(16, DbSendSlotMeta{});
    rtsq.SetTail(2);
    BindPublicSqTracking(rtsq, 2); // 绝对tail与环内tail对齐(未回绕)
    rtsq.dbSendHead_ = 0;
    rtsq.dbSendTail_ = 15;
    rtsq.sqFullTimeout_ = 10;
    UbTransportLiteImpl* key = reinterpret_cast<UbTransportLiteImpl*>(0x9999);
    // 模拟一轮等待后后台线程出队腾出空位
    rtsq.checkOpExecStatusCallback_ = [&rtsq]() {
        rtsq.dbSendHead_ = 5;
    };

    EXPECT_EQ(HCCL_SUCCESS, rtsq.RecordDbSendSlot(key, 3, 5, 100)); // wrapSlotIdx = 2+3 = 5, 等到空位记录成功

    EXPECT_EQ(0u, rtsq.dbSendTail_); // 从15回绕到0
    EXPECT_EQ(key, rtsq.dbSendSlots_[15].transport);
    EXPECT_EQ(5u, rtsq.dbSendSlots_[15].wrapSlotIdx);
    EXPECT_EQ(5u, rtsq.dbSendSlots_[15].seqIdx);
    EXPECT_EQ(100u, rtsq.dbSendSlots_[15].piValue);
}

/* ---------- PollCompletion ---------- */

TEST_F(RtsqA5Test, PollCompletion_ExpectCorrectConsume)
{
    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    rtsq.sqDepth_ = 8;
    rtsq.dbSendDepth_ = 16;
    rtsq.lastHead_ = 4;
    BindPublicSqTracking(rtsq, 4); // 发送侧解回绕基准与出队进度对齐
    rtsq.dbSendSlots_.assign(16, DbSendSlotMeta{});
    UbTransportLiteImpl* key1 = reinterpret_cast<UbTransportLiteImpl*>(0x1111);
    UbTransportLiteImpl* key2 = reinterpret_cast<UbTransportLiteImpl*>(0x2222);

    // 空数组: 无可消费slot, no-op
    MOCKER_CPP(&RtsqA5::DeriveUnwrappedSqHead).stubs().will(returnValue(4u));
    EXPECT_NO_THROW(rtsq.PollCompletion());
    EXPECT_EQ(0u, rtsq.dbSendHead_);
    EXPECT_EQ(4u, rtsq.lastHead_);
    GlobalMockObject::reset();

    // head无变化: 不消费
    rtsq.dbSendTail_ = 1;
    rtsq.dbSendSlots_[0] = {key1, 4, 0, 100};
    MOCKER_CPP(&RtsqA5::DeriveUnwrappedSqHead).stubs().will(returnValue(4u));
    rtsq.PollCompletion();
    EXPECT_EQ(0u, rtsq.dbSendHead_);
    EXPECT_EQ(4u, rtsq.lastHead_);
    GlobalMockObject::reset();

    // 部分消费: newHead只到5, 消费slot0后停止, slot1保留
    rtsq.dbSendTail_ = 2;
    rtsq.dbSendSlots_[1] = {key1, 6, 1, 101};
    MOCKER_CPP(&RtsqA5::DeriveUnwrappedSqHead).stubs().will(returnValue(5u));
    rtsq.PollCompletion();
    EXPECT_EQ(1u, rtsq.dbSendHead_);
    EXPECT_EQ(5u, rtsq.lastHead_);
    GlobalMockObject::reset();

    // 跳过非DbSend slot + 同transport连续累积: 5无记录被跳过, 6匹配slot1(同key1)被消费
    MOCKER_CPP(&RtsqA5::DeriveUnwrappedSqHead).stubs().will(returnValue(7u));
    rtsq.PollCompletion();
    EXPECT_EQ(2u, rtsq.dbSendHead_);
    EXPECT_EQ(7u, rtsq.lastHead_);
    GlobalMockObject::reset();

    // 回绕 + 切换transport: 7匹配slot2(key2), lastHead在双倍深度空间推进到8(越过sqDepth_回绕点)
    rtsq.dbSendTail_ = 3;
    rtsq.dbSendSlots_[2] = {key2, 7, 2, 102};
    MOCKER_CPP(&RtsqA5::DeriveUnwrappedSqHead).stubs().will(returnValue(8u));
    rtsq.PollCompletion();
    EXPECT_EQ(3u, rtsq.dbSendHead_);
    EXPECT_EQ(8u, rtsq.lastHead_);
    GlobalMockObject::reset();
}

// 两轮poll之间head随提交累积多圈(此处2圈), 硬件head数值与lastHead_再次撞值
// 公共baseSqHead解回绕后newHead=base+2圈, 全部出队
TEST_F(RtsqA5Test, PollCompletion_FullLapAdvance_ExpectAllSlotsConsumed)
{
    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    rtsq.sqDepth_ = 8;
    rtsq.dbSendDepth_ = 16;
    rtsq.dbSendSlots_.assign(16, DbSendSlotMeta{});
    UbTransportLiteImpl* key = reinterpret_cast<UbTransportLiteImpl*>(0x3333);

    // 上一轮poll后出队进度lastHead_=4, 发送侧随提交将公共 baseSqHead 累积2圈到20(4+2*8)
    rtsq.lastHead_ = 4;
    BindPublicSqTracking(rtsq, 20);
    // 硬件head当前= 20 % 8 = 4, 数值上与lastHead_相同
    MOCKER_CPP(&RtsqA5::DeriveUnwrappedSqHead).stubs().will(returnValue(20u));

    // 8条记录覆盖绝对序号12~19, 环内槽位依次为4,5,6,7,0,1,2,3, 跨两个回绕点(绝对8/16)
    rtsq.dbSendTail_ = 8;
    rtsq.dbSendSlots_[0] = {key, 12, 0, 200};
    rtsq.dbSendSlots_[1] = {key, 13, 1, 201};
    rtsq.dbSendSlots_[2] = {key, 14, 2, 202};
    rtsq.dbSendSlots_[3] = {key, 15, 3, 203};
    rtsq.dbSendSlots_[4] = {key, 16, 4, 204};
    rtsq.dbSendSlots_[5] = {key, 17, 5, 205};
    rtsq.dbSendSlots_[6] = {key, 18, 6, 206};
    rtsq.dbSendSlots_[7] = {key, 19, 7, 207};

    rtsq.PollCompletion();

    EXPECT_EQ(8u, rtsq.dbSendHead_); // 2圈8条全部出队
    EXPECT_EQ(20u, rtsq.lastHead_);  // head追踪空间内推进2圈(4→20)
    GlobalMockObject::reset();
}

// 追踪空间回绕点: lastHead_行进至baseSqHeadMaxSize_边界, newHead回绕到小值(生产环境baseSqHeadMaxSize_约42.9亿,
// SQE以微秒级速率下发, 长稳运行必然撞上回绕点); 守卫须把跨回绕差值判为前进(回退量为巨大值, 不得误判为锚点滞后),
// walk经(lastHead+1==baseSqHeadMaxSize_)分支回绕推进, 跨回绕点记录正常出队
TEST_F(RtsqA5Test, PollCompletion_TrackingSpaceWraparound_ExpectWrappedAdvanceAndDequeue)
{
    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    rtsq.sqDepth_ = 8;
    rtsq.dbSendDepth_ = 16;
    rtsq.baseSqHeadMaxSize_ = 16; // 测试用小上限, 等价模拟追踪空间回绕点(16即回绕到0)
    rtsq.dbSendSlots_.assign(16, DbSendSlotMeta{});
    UbTransportLiteImpl* key = reinterpret_cast<UbTransportLiteImpl*>(0x8888);

    // 上轮poll进度lastHead_=13(邻近回绕点); 锚点已推进至15, 硬件head环位2:
    // basePos=7, step=3, newHead=15+3=18回绕到2(数值上小于lastHead_, 实为跨回绕点前进)
    rtsq.lastHead_ = 13;
    BindPublicSqTracking(rtsq, 15);
    MOCKER_CPP(&RtsqA5::DeriveUnwrappedSqHead).stubs().will(returnValue(2u));

    // 5条记录跨回绕点: 绝对序号13,14,15 | 0,1(越过baseSqHeadMaxSize_)
    rtsq.dbSendTail_ = 5;
    rtsq.dbSendSlots_[0] = {key, 13, 0, 700};
    rtsq.dbSendSlots_[1] = {key, 14, 1, 701};
    rtsq.dbSendSlots_[2] = {key, 15, 2, 702};
    rtsq.dbSendSlots_[3] = {key, 0, 3, 703};
    rtsq.dbSendSlots_[4] = {key, 1, 4, 704};

    rtsq.PollCompletion();

    EXPECT_EQ(5u, rtsq.dbSendHead_); // 跨回绕点5条全部出队
    EXPECT_EQ(2u, rtsq.lastHead_);   // lastHead_经15回绕到0推进到2(守卫误判回退时将停在13)
    GlobalMockObject::reset();
}

// DbSend SQE已记录但未提交(目标槽位ring 4, 绝对序号12),
// 轮询时head仅完成该槽位上一圈占用者(位置4), 旧取余匹配(4%8==4)会误判完成提前出队;
// 新精确匹配(12!=4)不出队, 待SQE真正完成(位置12)才出队
TEST_F(RtsqA5Test, PollCompletion_PendingSqeNotPrematurelyDequeued)
{
    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    rtsq.sqDepth_ = 8;
    rtsq.dbSendDepth_ = 16;
    rtsq.dbSendSlots_.assign(16, DbSendSlotMeta{});
    UbTransportLiteImpl* key = reinterpret_cast<UbTransportLiteImpl*>(0x4444);

    // 上一轮poll进度lastHead_=4; tail已整圈回绕(绝对序号12, 目标槽位ring 4)
    rtsq.lastHead_ = 4;
    BindPublicSqTracking(rtsq, 12);
    // 已记录未提交的DbSend: 绝对序号12
    rtsq.dbSendTail_ = 1;
    rtsq.dbSendSlots_[0] = {key, 12, 0, 300};

    // head前进到5: 位置4是目标槽位上一圈占用者的完成位置, 不得误匹配未提交的记录
    MOCKER_CPP(&RtsqA5::DeriveUnwrappedSqHead).stubs().will(returnValue(5u));
    rtsq.PollCompletion();
    EXPECT_EQ(0u, rtsq.dbSendHead_); // 未提前出队
    EXPECT_EQ(5u, rtsq.lastHead_);   // 非DbSend位置正常跳过
    GlobalMockObject::reset();

    // 发送侧解回绕基准推进到12, SQE提交并真正完成后head到13: 位置12精确匹配出队
    MOCKER_CPP(&RtsqA5::DeriveUnwrappedSqHead).stubs().will(returnValue(13u));
    rtsq.PollCompletion();
    EXPECT_EQ(1u, rtsq.dbSendHead_); // 真正完成后出队
    EXPECT_EQ(13u, rtsq.lastHead_);
    GlobalMockObject::reset();
}

// head 解回绕由 DeriveUnwrappedSqHead 从共享账本推导; sqHead_ 缓存仅由数据面 RefreshSqHead 刷新
TEST_F(RtsqA5Test, PollCompletion_NotModifySqHeadMember)
{
    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    rtsq.sqDepth_ = 8;
    rtsq.dbSendDepth_ = 16;
    rtsq.dbSendSlots_.assign(16, DbSendSlotMeta{});
    UbTransportLiteImpl* key = reinterpret_cast<UbTransportLiteImpl*>(0x5555);

    rtsq.lastHead_ = 4;
    rtsq.dbSendTail_ = 1;
    rtsq.dbSendSlots_[0] = {key, 4, 0, 400};

    rtsq.sqHead_ = 4; // 成员哨兵: 修复前PollCompletion经RefreshSqHead会将其改写为硬件查询值6
    MOCKER_CPP(&RtsqA5::DeriveUnwrappedSqHead).stubs().will(returnValue(6u));
    rtsq.PollCompletion();

    EXPECT_EQ(4u, rtsq.sqHead_);     // sqHead_未被后台线程触碰
    EXPECT_EQ(1u, rtsq.dbSendHead_); // 正常出队slot0(位置4)
    EXPECT_EQ(6u, rtsq.lastHead_);   // 解回绕head正常推进到6
    GlobalMockObject::reset();
}

// 公共baseSqHead滞后整圈时step回绕使newHead回退到lastHead_之前(回退量<sqDepth),
// 回退守卫命中则跳过本轮出队(记录保留), 避免walk以环空为唯一出口一次性扫荡整环误出队在途DbSend
TEST_F(RtsqA5Test, PollCompletion_AnchorLagRegression_ExpectSkipAndKeepRecords)
{
    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    rtsq.sqDepth_ = 8;
    rtsq.dbSendDepth_ = 16;
    rtsq.dbSendSlots_.assign(16, DbSendSlotMeta{});
    UbTransportLiteImpl* key = reinterpret_cast<UbTransportLiteImpl*>(0x6666);

    // 锚点滞后: 公共baseSqHead=4未随进度提交, 上轮poll进度lastHead_=11(超出锚点窗口[4,12)),
    // 两条记录位于真实空间绝对序号12/13(在途未完成)
    rtsq.lastHead_ = 11;
    BindPublicSqTracking(rtsq, 4);
    rtsq.dbSendTail_ = 2;
    rtsq.dbSendSlots_[0] = {key, 12, 0, 600};
    rtsq.dbSendSlots_[1] = {key, 13, 1, 601};

    // 硬件head越过锚点环位圈边界: step回绕, newHead=4+1=5 < lastHead_=11, 回退量6 < sqDepth
    MOCKER_CPP(&RtsqA5::DeriveUnwrappedSqHead).stubs().will(returnValue(5u));
    rtsq.PollCompletion();
    EXPECT_EQ(0u, rtsq.dbSendHead_); // 守卫生效: 不出队(修复前12/13被提前出队)
    EXPECT_EQ(11u, rtsq.lastHead_);  // 出队进度不动
    EXPECT_EQ(2u, rtsq.dbSendTail_); // 记录保留
    EXPECT_EQ(12u, rtsq.dbSendSlots_[0].wrapSlotIdx);
    EXPECT_EQ(13u, rtsq.dbSendSlots_[1].wrapSlotIdx);
    GlobalMockObject::reset();

    // 锚点重新提交后(公共baseSqHead=14): newHead=14+7=21在lastHead_前方, 回退量为巨值, 守卫不误伤,
    // walk [11,21) 正常出队12/13
    MOCKER_CPP(&RtsqA5::DeriveUnwrappedSqHead).stubs().will(returnValue(21u));
    rtsq.PollCompletion();
    EXPECT_EQ(2u, rtsq.dbSendHead_); // 正常出队
    EXPECT_EQ(21u, rtsq.lastHead_);  // 出队进度推进到newHead
    GlobalMockObject::reset();
}

// 回绕点+锚点滞后叠加: 滞后锚点窗口[12,20)跨baseSqHeadMaxSize_边界, newHead伪回退到lastHead_之前且数值上更大,
// 回退量必须经lastHead_+baseSqHeadMaxSize_-newHead在追踪空间内计算(直接u32相减下溢为巨大值会漏判守卫,
// 误出队在途DbSend并腐化lastHead_), 守卫命中跳过本轮保留记录; 锚点恢复重锚后正常出队
TEST_F(RtsqA5Test, PollCompletion_WraparoundAnchorLag_ExpectGuardSkipThenRecover)
{
    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    rtsq.sqDepth_ = 8;
    rtsq.dbSendDepth_ = 16;
    rtsq.baseSqHeadMaxSize_ = 16; // 测试用小上限, 等价模拟追踪空间回绕点16≡0
    rtsq.dbSendSlots_.assign(16, DbSendSlotMeta{});
    UbTransportLiteImpl* key = reinterpret_cast<UbTransportLiteImpl*>(0x9999);

    // poll进度lastHead_=2(已越过回绕点), 在途记录位于2,3; 锚点滞后至12(窗口跨回绕点),
    // 硬件head环位6被滞后锚点映射为伪newHead=14(数值上>lastHead_, 实为回退4)
    rtsq.lastHead_ = 2;
    BindPublicSqTracking(rtsq, 12);
    rtsq.dbSendTail_ = 2;
    rtsq.dbSendSlots_[0] = {key, 2, 0, 800};
    rtsq.dbSendSlots_[1] = {key, 3, 1, 801};
    MOCKER_CPP(&RtsqA5::DeriveUnwrappedSqHead).stubs().will(returnValue(14u));

    rtsq.PollCompletion();
    EXPECT_EQ(0u, rtsq.dbSendHead_); // 守卫生效: 不出队(直接u32相减漏判时会误出队2/3并腐化lastHead_)
    EXPECT_EQ(2u, rtsq.lastHead_);   // 出队进度不动
    EXPECT_EQ(2u, rtsq.dbSendTail_); // 记录保留
    GlobalMockObject::reset();

    // 锚点恢复重锚到回绕点之后(公共baseSqHead=4): newHead=6在lastHead_前方, 回退量为巨值, 守卫不误伤,
    // walk [2,6) 正常出队2/3
    MOCKER_CPP(&RtsqA5::DeriveUnwrappedSqHead).stubs().will(returnValue(6u));
    rtsq.PollCompletion();
    EXPECT_EQ(2u, rtsq.dbSendHead_); // 正常出队
    EXPECT_EQ(6u, rtsq.lastHead_);   // 出队进度推进到newHead
    GlobalMockObject::reset();
}

/* ---------- UpdateSqTailTotal（写前重锚） ---------- */

// 对齐态: 共享槽值 == 公共sqTailTotal % sqDepth_, 账本已对齐, 重锚不动账本
TEST_F(RtsqA5Test, UpdateSqTailTotal_Aligned_ExpectUnchanged)
{
    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    rtsq.sqDepth_ = 8;
    BindPublicSqTracking(rtsq, 13); // 环位 13%8=5
    mockTailSlot = 5u;              // 共享槽与环位一致

    rtsq.UpdateSqTailTotal();

    EXPECT_EQ(13u, PublicSqTailTotal()); // 无他引擎推进, 不重锚
}

// 前向差重锚: 他引擎推进使共享槽领先环位 delta=3, 账本按 WrapAdd 前向推进
TEST_F(RtsqA5Test, UpdateSqTailTotal_DriftForward_ExpectAdvanceByDelta)
{
    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    rtsq.sqDepth_ = 8;
    BindPublicSqTracking(rtsq, 10); // 环位 2
    mockTailSlot = 5u;              // 他引擎已推进到环位 5, 前向差 delta=3

    rtsq.UpdateSqTailTotal();

    EXPECT_EQ(13u, PublicSqTailTotal()); // 10 + 3, 环位对齐共享槽
}

// 前向差跨回绕边界: 账本环位 6, 共享槽环位 1, delta=(1+8-6)%8=3, 经 WrapAdd 推进
TEST_F(RtsqA5Test, UpdateSqTailTotal_DriftAcrossWrap_ExpectWrapAddAdvance)
{
    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    rtsq.sqDepth_ = 8;
    rtsq.baseSqHeadMaxSize_ = 16;   // 测试用小上限, 等价模拟追踪空间回绕点
    BindPublicSqTracking(rtsq, 14); // 环位 6
    mockTailSlot = 1u;              // 他引擎推进到环位 1(已越过回绕点)

    rtsq.UpdateSqTailTotal();

    EXPECT_EQ(1u, PublicSqTailTotal()); // (14+3)%16=1, 越过追踪空间回绕点
}

// 越界不采信: 共享槽值 >= sqDepth_(未初始化或异常), 维持本引擎账本不重锚
TEST_F(RtsqA5Test, UpdateSqTailTotal_SharedValueOutOfRange_ExpectKeepLocalLedger)
{
    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    rtsq.sqDepth_ = 8;
    BindPublicSqTracking(rtsq, 13);
    mockTailSlot = 100u; // 越界值

    rtsq.UpdateSqTailTotal();

    EXPECT_EQ(13u, PublicSqTailTotal()); // 不采信越界值
}

/* ---------- RTSQ 线程轮询完成回调 ---------- */
class ThreadPollCallbackTest : public RtsqA5Test {
protected:
    static constexpr uint64_t kHandle1 = 0x1111U;
    static constexpr uint64_t kHandle2 = 0x2222U;

    static void Callback(uint64_t threadHandle, uint32_t newHead)
    {
        state.invokes.fetch_add(1, std::memory_order_acq_rel);
        state.lastThreadHandle.store(threadHandle, std::memory_order_release);
        state.lastNewHead.store(newHead, std::memory_order_release);
    }

    static void BlockingCallback(uint64_t threadHandle, uint32_t newHead)
    {
        (void)threadHandle;
        (void)newHead;
        state.invokes.fetch_add(1, std::memory_order_acq_rel);
        state.callbackStarted.store(true, std::memory_order_release);
        while (!state.allowFinish.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        state.callbackFinished.store(true, std::memory_order_release);
    }

    static uint32_t QuerySqHead() { return state.queryHead; }

    void SetUp() override
    {
        RtsqA5Test::SetUp();
        state.invokes.store(0, std::memory_order_relaxed);
        state.lastThreadHandle.store(0, std::memory_order_relaxed);
        state.lastNewHead.store(0, std::memory_order_relaxed);
        state.queryHead = 4U;
        state.callbackStarted.store(false, std::memory_order_release);
        state.allowFinish.store(false, std::memory_order_release);
        state.callbackFinished.store(false, std::memory_order_release);
        EXPECT_EQ(HcommThreadUnregisterPollCompletionCallback(kHandle1), HCCL_SUCCESS);
        EXPECT_EQ(HcommThreadUnregisterPollCompletionCallback(kHandle2), HCCL_SUCCESS);
    }

    void TearDown() override
    {
        EXPECT_EQ(HcommThreadUnregisterPollCompletionCallback(kHandle1), HCCL_SUCCESS);
        EXPECT_EQ(HcommThreadUnregisterPollCompletionCallback(kHandle2), HCCL_SUCCESS);
        RtsqA5Test::TearDown();
    }

    struct CallbackState {
        std::atomic<uint32_t> invokes{0};
        std::atomic<uint64_t> lastThreadHandle{0};
        std::atomic<uint32_t> lastNewHead{0};
        uint32_t queryHead{4};
        std::atomic<bool> callbackStarted{false};
        std::atomic<bool> allowFinish{false};
        std::atomic<bool> callbackFinished{false};
    };
    static CallbackState state;
};

ThreadPollCallbackTest::CallbackState ThreadPollCallbackTest::state;

// 注册后首轮轮询补一次回调: head 未前进(while 不执行)也要建立 anchor, 同一登记只补一次
TEST_F(ThreadPollCallbackTest, PrimeInvokesOnceWithoutNewCompletion)
{
    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    rtsq.threadHandle_ = ThreadPollCallbackTest::kHandle1;
    rtsq.sqDepth_ = 8;
    rtsq.dbSendDepth_ = 16;
    rtsq.dbSendSlots_.assign(rtsq.dbSendDepth_, DbSendSlotMeta{});
    rtsq.lastHead_ = 4;
    BindPublicSqTracking(rtsq, 4);
    rtsq.dbSendTail_ = 0;

    MOCKER_CPP(&RtsqA5::DeriveUnwrappedSqHead).stubs().will(returnValue(4u));
    ASSERT_EQ(
        HcommThreadRegisterPollCompletionCallback(ThreadPollCallbackTest::kHandle1, &ThreadPollCallbackTest::Callback),
        HCCL_SUCCESS);
    state.queryHead = 4U; // head 未前进: notifyThreadCompletionCallback 不成立

    rtsq.PollCompletion(); // 首轮: prime 命中
    EXPECT_EQ(1U, state.invokes.load());
    EXPECT_EQ(ThreadPollCallbackTest::kHandle1, state.lastThreadHandle.load());
    EXPECT_EQ(4U, state.lastNewHead.load());

    rtsq.PollCompletion(); // 次轮: 标记已取走, 不再补
    EXPECT_EQ(1U, state.invokes.load());
    EXPECT_EQ(4U, rtsq.lastHead_);
    GlobalMockObject::reset();
}

// prime 与常规通知同轮命中时合并为一次回调, 避免同一 newHead 重复通知
TEST_F(ThreadPollCallbackTest, PrimeAndNotifyInvokeOnceInSameRound)
{
    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    rtsq.threadHandle_ = ThreadPollCallbackTest::kHandle1;
    rtsq.sqDepth_ = 8;
    rtsq.dbSendDepth_ = 16;
    rtsq.dbSendSlots_.assign(rtsq.dbSendDepth_, DbSendSlotMeta{});
    rtsq.lastHead_ = 4;
    BindPublicSqTracking(rtsq, 4);
    rtsq.dbSendTail_ = 0;

    MOCKER_CPP(&RtsqA5::DeriveUnwrappedSqHead).stubs().will(returnValue(6u));
    ASSERT_EQ(
        HcommThreadRegisterPollCompletionCallback(ThreadPollCallbackTest::kHandle1, &ThreadPollCallbackTest::Callback),
        HCCL_SUCCESS);
    state.queryHead = 6U; // head 前进且 dbSendSlots_ 为空, notifyThreadCompletionCallback 与 prime 同时命中

    rtsq.PollCompletion();

    EXPECT_EQ(1U, state.invokes.load());
    EXPECT_EQ(ThreadPollCallbackTest::kHandle1, state.lastThreadHandle.load());
    EXPECT_EQ(6U, state.lastNewHead.load());
    EXPECT_EQ(6U, rtsq.lastHead_);
    GlobalMockObject::reset();
}

// 时机(a): dbSendSlots_ 为空, 通知一次且携带本轮 newHead
TEST_F(ThreadPollCallbackTest, NotifyOnceWhenDbSendQueueEmpty)
{
    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    rtsq.threadHandle_ = ThreadPollCallbackTest::kHandle1;
    rtsq.sqDepth_ = 8;
    rtsq.dbSendDepth_ = 16;
    rtsq.dbSendSlots_.assign(rtsq.dbSendDepth_, DbSendSlotMeta{});
    rtsq.lastHead_ = 4;
    BindPublicSqTracking(rtsq, 4);
    rtsq.dbSendTail_ = 0;

    MOCKER_CPP(&RtsqA5::DeriveUnwrappedSqHead).stubs().will(returnValue(6u));
    ASSERT_EQ(
        HcommThreadRegisterPollCompletionCallback(ThreadPollCallbackTest::kHandle1, &ThreadPollCallbackTest::Callback),
        HCCL_SUCCESS);
    state.queryHead = 6U;

    rtsq.PollCompletion();

    EXPECT_EQ(1U, state.invokes.load());
    EXPECT_EQ(ThreadPollCallbackTest::kHandle1, state.lastThreadHandle.load());
    EXPECT_EQ(6U, state.lastNewHead.load());
    EXPECT_EQ(6U, rtsq.lastHead_);
    GlobalMockObject::reset();
}

// 时机(b): 当前完成位置不是 hcomm 下发槽位, 每轮至多通知一次, 且不消费该位置
TEST_F(ThreadPollCallbackTest, NotifyAtMostOnceOnForeignSlot)
{
    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    rtsq.threadHandle_ = ThreadPollCallbackTest::kHandle1;
    rtsq.sqDepth_ = 8;
    rtsq.dbSendDepth_ = 16;
    rtsq.dbSendSlots_.assign(rtsq.dbSendDepth_, DbSendSlotMeta{});
    rtsq.lastHead_ = 4;
    BindPublicSqTracking(rtsq, 4);
    rtsq.dbSendTail_ = 1;
    rtsq.dbSendSlots_[0].wrapSlotIdx = 7; // 与本轮任一完成位置都不匹配

    MOCKER_CPP(&RtsqA5::DeriveUnwrappedSqHead).stubs().will(returnValue(6u));
    ASSERT_EQ(
        HcommThreadRegisterPollCompletionCallback(ThreadPollCallbackTest::kHandle1, &ThreadPollCallbackTest::Callback),
        HCCL_SUCCESS);
    state.queryHead = 6U;

    rtsq.PollCompletion();

    EXPECT_EQ(1U, state.invokes.load()); // (b) 命中两次也仅通知一次
    EXPECT_EQ(ThreadPollCallbackTest::kHandle1, state.lastThreadHandle.load());
    EXPECT_EQ(6U, state.lastNewHead.load());
    EXPECT_EQ(6U, rtsq.lastHead_);
    EXPECT_EQ(0U, rtsq.dbSendHead_); // 未消费外来位置
    GlobalMockObject::reset();
}

// 无新完成 (lastHead_ == newHead) 时 while 不执行, 不通知
TEST_F(ThreadPollCallbackTest, NoNotifyWithoutNewCompletion)
{
    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    rtsq.threadHandle_ = ThreadPollCallbackTest::kHandle1;
    rtsq.sqDepth_ = 8;
    rtsq.dbSendDepth_ = 16;
    rtsq.dbSendSlots_.assign(rtsq.dbSendDepth_, DbSendSlotMeta{});
    rtsq.lastHead_ = 4;
    BindPublicSqTracking(rtsq, 4);
    mockTailSlot = 4u; // hwTail == hwHead → lag = 0 → newHead = 4 == lastHead_
    rtsq.dbSendTail_ = 0;

    MOCKER_CPP(&RtsqBase::QuerySqHead).stubs().will(invoke(&ThreadPollCallbackTest::QuerySqHead));
    ASSERT_EQ(
        HcommThreadRegisterPollCompletionCallback(ThreadPollCallbackTest::kHandle1, &ThreadPollCallbackTest::Callback),
        HCCL_SUCCESS);
    state.queryHead = 4U;
    // 先取走注册后的首轮锚点补发标记，本用例只验证无新完成时不触发常规通知。
    ASSERT_TRUE(ThreadPollCallbackManager::GetInstance().TakePrime(ThreadPollCallbackTest::kHandle1));

    rtsq.PollCompletion();

    EXPECT_EQ(0U, state.invokes.load());
    EXPECT_EQ(4U, rtsq.lastHead_);
    GlobalMockObject::reset();
}

// 伪回退守卫命中时 newHead 不可信, 不通知且 lastHead_ 保持不变
TEST_F(ThreadPollCallbackTest, NoNotifyWhenBackwardGuardHits)
{
    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    rtsq.threadHandle_ = ThreadPollCallbackTest::kHandle1;
    rtsq.sqDepth_ = 8;
    rtsq.dbSendDepth_ = 16;
    rtsq.dbSendSlots_.assign(rtsq.dbSendDepth_, DbSendSlotMeta{});
    rtsq.baseSqHeadMaxSize_ = 16;
    rtsq.lastHead_ = 2;
    BindPublicSqTracking(rtsq, 12);
    rtsq.dbSendTail_ = 2;
    rtsq.dbSendSlots_[0] = DbSendSlotMeta{nullptr, 2, 0, 800};
    rtsq.dbSendSlots_[1] = DbSendSlotMeta{nullptr, 3, 1, 801};

    MOCKER_CPP(&RtsqA5::DeriveUnwrappedSqHead).stubs().will(returnValue(14u));
    ASSERT_EQ(
        HcommThreadRegisterPollCompletionCallback(ThreadPollCallbackTest::kHandle1, &ThreadPollCallbackTest::Callback),
        HCCL_SUCCESS);

    rtsq.PollCompletion();

    EXPECT_EQ(0U, state.invokes.load());
    EXPECT_EQ(2U, rtsq.lastHead_);
    EXPECT_EQ(0U, rtsq.dbSendHead_);
    GlobalMockObject::reset();
}

// 仅消费 hcomm 自有槽位、未命中两时机时不通知
TEST_F(ThreadPollCallbackTest, NoNotifyWhenOnlyHcommSlotConsumed)
{
    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    rtsq.threadHandle_ = ThreadPollCallbackTest::kHandle1;
    rtsq.sqDepth_ = 8;
    rtsq.dbSendDepth_ = 16;
    rtsq.dbSendSlots_.assign(rtsq.dbSendDepth_, DbSendSlotMeta{});
    rtsq.lastHead_ = 4;
    BindPublicSqTracking(rtsq, 4);
    rtsq.dbSendTail_ = 1;
    rtsq.dbSendSlots_[0].wrapSlotIdx = 4;

    MOCKER_CPP(&RtsqA5::DeriveUnwrappedSqHead).stubs().will(returnValue(5u));
    ASSERT_EQ(
        HcommThreadRegisterPollCompletionCallback(ThreadPollCallbackTest::kHandle1, &ThreadPollCallbackTest::Callback),
        HCCL_SUCCESS);
    state.queryHead = 5U;
    // 先取走注册后的首轮锚点补发标记，本用例只验证仅消费 HCOMM 自有槽位时不触发常规通知。
    ASSERT_TRUE(ThreadPollCallbackManager::GetInstance().TakePrime(ThreadPollCallbackTest::kHandle1));

    rtsq.PollCompletion();

    EXPECT_EQ(0U, state.invokes.load());
    EXPECT_EQ(5U, rtsq.lastHead_);
    EXPECT_EQ(1U, rtsq.dbSendHead_);
    GlobalMockObject::reset();
}

TEST_F(ThreadPollCallbackTest, UnregisterDoesNotWaitForInflightCallback)
{
    std::atomic<bool> unregisterReturned{false};

    ASSERT_EQ(
        HcommThreadRegisterPollCompletionCallback(
            ThreadPollCallbackTest::kHandle1, &ThreadPollCallbackTest::BlockingCallback),
        HCCL_SUCCESS);
    std::thread pollThread([]() {
        ThreadPollCallbackManager::GetInstance().Invoke(ThreadPollCallbackTest::kHandle1, 0);
    });

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(1000);
    while (!state.callbackStarted.load(std::memory_order_acquire) && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::yield();
    }
    ASSERT_TRUE(state.callbackStarted.load(std::memory_order_acquire));
    std::thread unregisterThread([&unregisterReturned]() {
        HcommThreadUnregisterPollCompletionCallback(ThreadPollCallbackTest::kHandle1);
        unregisterReturned.store(true, std::memory_order_release);
    });

    const auto unregisterDeadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(5000);
    while (!unregisterReturned.load(std::memory_order_acquire)
           && std::chrono::steady_clock::now() < unregisterDeadline) {
        std::this_thread::yield();
    }
    EXPECT_TRUE(unregisterReturned.load(std::memory_order_acquire));
    EXPECT_FALSE(state.callbackFinished.load(std::memory_order_acquire));
    state.allowFinish.store(true, std::memory_order_release);
    pollThread.join();
    unregisterThread.join();
    EXPECT_TRUE(state.callbackFinished.load(std::memory_order_acquire));
    // 注销后不再发起新调用; 不保证等待已经开始执行的在途回调结束
    ThreadPollCallbackManager::GetInstance().Invoke(ThreadPollCallbackTest::kHandle1, 7);
    EXPECT_EQ(1U, state.invokes.load());
}

// 未注册的 handle 即使命中两时机也不通知
TEST_F(ThreadPollCallbackTest, UnregisteredHandleNotNotified)
{
    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    rtsq.threadHandle_ = ThreadPollCallbackTest::kHandle2;
    rtsq.sqDepth_ = 8;
    rtsq.dbSendDepth_ = 16;
    rtsq.dbSendSlots_.assign(rtsq.dbSendDepth_, DbSendSlotMeta{});
    rtsq.lastHead_ = 4;
    BindPublicSqTracking(rtsq, 4);
    rtsq.dbSendTail_ = 0;

    MOCKER_CPP(&RtsqA5::DeriveUnwrappedSqHead).stubs().will(returnValue(6u));
    ASSERT_EQ(
        HcommThreadRegisterPollCompletionCallback(ThreadPollCallbackTest::kHandle1, &ThreadPollCallbackTest::Callback),
        HCCL_SUCCESS);
    state.queryHead = 6U;

    rtsq.PollCompletion();

    EXPECT_EQ(0U, state.invokes.load());
    EXPECT_EQ(6U, rtsq.lastHead_); // hcomm 自有轮询不受影响
    GlobalMockObject::reset();
}

// 多 handle 各自独立: 通知 H2 不会触发 H1 的记录, 反之亦然
TEST_F(ThreadPollCallbackTest, MultipleHandlesAreIndependent)
{
    ASSERT_EQ(
        HcommThreadRegisterPollCompletionCallback(ThreadPollCallbackTest::kHandle1, &ThreadPollCallbackTest::Callback),
        HCCL_SUCCESS);
    ASSERT_EQ(
        HcommThreadRegisterPollCompletionCallback(ThreadPollCallbackTest::kHandle2, &ThreadPollCallbackTest::Callback),
        HCCL_SUCCESS);

    ThreadPollCallbackManager::GetInstance().Invoke(ThreadPollCallbackTest::kHandle2, 100U);
    EXPECT_EQ(1U, state.invokes.load());
    EXPECT_EQ(ThreadPollCallbackTest::kHandle2, state.lastThreadHandle.load());
    EXPECT_EQ(100U, state.lastNewHead.load());

    ThreadPollCallbackManager::GetInstance().Invoke(ThreadPollCallbackTest::kHandle1, 200U);
    EXPECT_EQ(2U, state.invokes.load());
    EXPECT_EQ(ThreadPollCallbackTest::kHandle1, state.lastThreadHandle.load());
    EXPECT_EQ(200U, state.lastNewHead.load());
}

// 参数校验与同 handle 重复注册
TEST_F(ThreadPollCallbackTest, RegisterRejectsInvalidAndDuplicate)
{
    EXPECT_EQ(
        HcommThreadRegisterPollCompletionCallback(0U, &ThreadPollCallbackTest::Callback),
        static_cast<int32_t>(HCCL_E_PARA));
    EXPECT_EQ(
        HcommThreadRegisterPollCompletionCallback(ThreadPollCallbackTest::kHandle1, nullptr),
        static_cast<int32_t>(HCCL_E_PARA));
    ASSERT_EQ(
        HcommThreadRegisterPollCompletionCallback(ThreadPollCallbackTest::kHandle1, &ThreadPollCallbackTest::Callback),
        HCCL_SUCCESS);
    EXPECT_EQ(
        HcommThreadRegisterPollCompletionCallback(
            ThreadPollCallbackTest::kHandle1, &ThreadPollCallbackTest::BlockingCallback),
        static_cast<int32_t>(HCCL_E_INTERNAL));
    // 重复注册被拒绝后旧回调仍在生效
    ThreadPollCallbackManager::GetInstance().Invoke(ThreadPollCallbackTest::kHandle1, 8U);
    EXPECT_EQ(1U, state.invokes.load());
    EXPECT_EQ(ThreadPollCallbackTest::kHandle1, state.lastThreadHandle.load());
}

// 按 handle 注销只影响该 handle
TEST_F(ThreadPollCallbackTest, UnregisterByHandleIsIsolated)
{
    ASSERT_EQ(
        HcommThreadRegisterPollCompletionCallback(ThreadPollCallbackTest::kHandle1, &ThreadPollCallbackTest::Callback),
        HCCL_SUCCESS);
    ASSERT_EQ(
        HcommThreadRegisterPollCompletionCallback(ThreadPollCallbackTest::kHandle2, &ThreadPollCallbackTest::Callback),
        HCCL_SUCCESS);
    ASSERT_EQ(HcommThreadUnregisterPollCompletionCallback(ThreadPollCallbackTest::kHandle1), HCCL_SUCCESS);
    // 重复注销幂等
    EXPECT_EQ(HcommThreadUnregisterPollCompletionCallback(ThreadPollCallbackTest::kHandle1), HCCL_SUCCESS);

    ThreadPollCallbackManager::GetInstance().Invoke(ThreadPollCallbackTest::kHandle1, 9U);
    EXPECT_EQ(0U, state.invokes.load());
    ThreadPollCallbackManager::GetInstance().Invoke(ThreadPollCallbackTest::kHandle2, 10U);
    EXPECT_EQ(1U, state.invokes.load());
    EXPECT_EQ(ThreadPollCallbackTest::kHandle2, state.lastThreadHandle.load());
}

// threadHandle 未绑定(0)时即使命中时机也不通知
TEST_F(ThreadPollCallbackTest, NoNotifyWhenThreadHandleZero)
{
    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    rtsq.threadHandle_ = 0;
    rtsq.sqDepth_ = 8;
    rtsq.dbSendDepth_ = 16;
    rtsq.dbSendSlots_.assign(rtsq.dbSendDepth_, DbSendSlotMeta{});
    rtsq.lastHead_ = 4;
    BindPublicSqTracking(rtsq, 4);
    rtsq.dbSendTail_ = 0;

    MOCKER_CPP(&RtsqA5::DeriveUnwrappedSqHead).stubs().will(returnValue(6u));
    ASSERT_EQ(
        HcommThreadRegisterPollCompletionCallback(ThreadPollCallbackTest::kHandle1, &ThreadPollCallbackTest::Callback),
        HCCL_SUCCESS);
    state.queryHead = 6U;

    rtsq.PollCompletion();

    EXPECT_EQ(0U, state.invokes.load());
    EXPECT_EQ(6U, rtsq.lastHead_);
    GlobalMockObject::reset();
}

/* ---------- Reset ---------- */

TEST_F(RtsqA5Test, Reset_ClearsBackpressureState)
{
    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    BindPublicSqTracking(rtsq, 3);
    rtsq.sqDepth_ = 8;
    rtsq.dbSendDepth_ = 16;
    rtsq.lastHead_ = 5;
    rtsq.dbSendHead_ = 0;
    rtsq.dbSendTail_ = 1;
    rtsq.dbSendSlots_.assign(16, DbSendSlotMeta{});
    rtsq.dbSendSlots_[0] = {reinterpret_cast<UbTransportLiteImpl*>(0x7777), 5, 0, 800};

    MOCKER_CPP(&RtsqBase::QuerySqHead).stubs().will(returnValue(3u));
    MOCKER_CPP(&RtsqBase::QuerySqTail).stubs().will(returnValue(3u));
    MOCKER_CPP(&RtsqBase::QuerySqDepth).stubs().will(returnValue(8u));
    MOCKER_CPP(&RtsqBase::QuerySqBaseAddr).stubs().will(returnValue(0u));
    // 直接共享账本：InitSendTrackingState 读共享槽位(不再读基类镜像)，须以寄存器真值播种
    mockTailSlot = 3u;

    rtsq.Reset(true);

    EXPECT_EQ(0u, rtsq.dbSendHead_);
    EXPECT_EQ(0u, rtsq.dbSendTail_);
    EXPECT_EQ(3u, rtsq.lastHead_);
    // Reset 将共享槽归零后按新槽值重算: base(3) + (0 + depth - head(3)) % depth = depth
    EXPECT_EQ(rtsq.sqDepth_, PublicSqTailTotal());
    // 共享槽同步归零: 消除 Reset 后首 launch 按旧槽值算环位的双源不同步
    EXPECT_EQ(0u, mockTailSlot);
    EXPECT_EQ(0u, rtsq.GetSharedTail());
    // Reset按当前sqDepth_重算8倍深度; 用相对断言, 不依赖QuerySqDepth桩与SetUp桩的抢占顺序
    EXPECT_EQ(rtsq.sqDepth_ << 3, rtsq.dbSendDepth_);
    // 同步重算追踪空间上限: u32内sqDepth_最大整数倍再减一个sqDepth_余量
    EXPECT_EQ((UINT32_MAX / rtsq.sqDepth_) * rtsq.sqDepth_ - rtsq.sqDepth_, rtsq.baseSqHeadMaxSize_);
    GlobalMockObject::reset();
}

// 混跑：公共账本先由他方引擎推进到跨圈绝对位，本引擎按共享槽重锚后继续前向推进。
TEST_F(RtsqA5Test, UpdateSqTailTotal_MixedEngineSharedLedgerAcrossLap)
{
    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    rtsq.sqDepth_ = 8;
    rtsq.baseSqHeadMaxSize_ = 24;
    BindPublicSqTracking(rtsq, 21); // 21 % 8 = 5
    mockTailSlot = 1u;              // 他方引擎推进到槽1，delta=4

    rtsq.UpdateSqTailTotal();

    EXPECT_EQ(1u, PublicSqTailTotal()); // (21 + 4) % 24 = 1，跨追踪空间回绕点
}

// 快恢重绑：公共绝对账本保留，RefreshSqHead 继续在原绝对域解回绕，不从 0 重建。
TEST_F(RtsqA5Test, FastRecoveryRebindKeepsPublicTrackingDomain)
{
    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    rtsq.sqDepth_ = 8;
    rtsq.dbSendDepth_ = 16;
    BindPublicSqTracking(rtsq, 21);
    mockTailSlot = 5u;

    MOCKER_CPP(&RtsqA5::QuerySqHead).stubs().will(returnValue(5u));
    // 反推到公共绝对账本域：tail=21, hwTail=5, hwHead=5 → lag=0 → newHead=21
    EXPECT_EQ(21U, rtsq.DeriveUnwrappedSqHead());
    GlobalMockObject::reset();
}

TEST_F(RtsqA5Test, Reset_SqDepthZero_ExpectThrowBeforeBaseSqHeadMaxSize)
{
    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.baseSqHeadMaxSize_ = 12345U; // 哨兵: 异常须在InitSendTrackingState改写它之前抛出

    // 清SetUp桩后统一压0(head/tail/depth/cqe均查回0, 不影响断言目标), 避免同名桩抢占顺序不确定
    GlobalMockObject::reset();
    MOCKER_CPP(&RtsqBase::QuerySqStatusByType).stubs().with(mockcpp::any()).will(returnValue(0u));

    EXPECT_THROW(rtsq.Reset(false), Hccl::InternalException);
    EXPECT_EQ(12345U, rtsq.baseSqHeadMaxSize_); // InitSendTrackingState未执行, 除零保护在前
    GlobalMockObject::reset();
}

// ===================== SQE Transport Context Propagation Tests =====================
// 目的: 校验 RefreshInfo 快照 pendingSqe* 后立即复位 current*, 同批次内未显式设置上下文的
//       后续 SQE 获得默认值 (DFX_INVALID_U64/LINK_ONCHIP/DFX_TRANSPORT_TYPE_LOCAL),
//       覆盖方案2 修复的同批次内残留窗口.

TEST_F(RtsqA5Test, RefreshInfo_ResetsCurrentTransportContextAfterSnapshot)
{
    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    const u64 nonDefaultHandle = 0x1234ABCDEF5678ULL;
    const u8 nonDefaultLinkType = static_cast<u8>(DfxLinkTypeVal::LINK_ROCE);
    const u8 nonDefaultTransportType = static_cast<u8>(DfxTransportType::DFX_TRANSPORT_TYPE_ROCE);

    rtsq.SetCurrentTransportContext(nonDefaultHandle, nonDefaultLinkType, nonDefaultTransportType);
    rtsq.NotifyWait(0);

    EXPECT_EQ(rtsq.pendingSqeTransports_[0], nonDefaultHandle);
    EXPECT_EQ(rtsq.pendingSqeLinkTypes_[0], nonDefaultLinkType);
    EXPECT_EQ(rtsq.pendingSqeTransportTypes_[0], nonDefaultTransportType);
    EXPECT_EQ(rtsq.currentTransport_, DFX_INVALID_U64);
    EXPECT_EQ(rtsq.currentLinkType_, static_cast<u8>(DfxLinkTypeVal::LINK_ONCHIP));
    EXPECT_EQ(rtsq.currentTransportType_, static_cast<u8>(DfxTransportType::DFX_TRANSPORT_TYPE_LOCAL));
}

TEST_F(RtsqA5Test, RefreshInfo_LocalTaskAfterTransportTaskGetsDefaultContext)
{
    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    const u64 nonDefaultHandle = 0x1234ABCDEF5678ULL;
    const u8 nonDefaultLinkType = static_cast<u8>(DfxLinkTypeVal::LINK_ROCE);
    const u8 nonDefaultTransportType = static_cast<u8>(DfxTransportType::DFX_TRANSPORT_TYPE_ROCE);

    rtsq.SetCurrentTransportContext(nonDefaultHandle, nonDefaultLinkType, nonDefaultTransportType);
    rtsq.NotifyWait(0);
    rtsq.SdmaCopy(0x100, 0x200, 0x300, 0);

    EXPECT_EQ(rtsq.pendingSqeTransports_[0], nonDefaultHandle);
    EXPECT_EQ(rtsq.pendingSqeLinkTypes_[0], nonDefaultLinkType);
    EXPECT_EQ(rtsq.pendingSqeTransportTypes_[0], nonDefaultTransportType);
    EXPECT_EQ(rtsq.pendingSqeTransports_[1], DFX_INVALID_U64);
    EXPECT_EQ(rtsq.pendingSqeLinkTypes_[1], static_cast<u8>(DfxLinkTypeVal::LINK_ONCHIP));
    EXPECT_EQ(rtsq.pendingSqeTransportTypes_[1], static_cast<u8>(DfxTransportType::DFX_TRANSPORT_TYPE_LOCAL));
}

TEST_F(RtsqA5Test, DefaultTransportTypeIsLocal)
{
    RtsqA5 rtsq(fakedevPhyId, fakeStreamId, fakeSqId);
    rtsq.SetSqTailShared(&mockTailSlot);
    EXPECT_EQ(rtsq.currentTransport_, DFX_INVALID_U64);
    EXPECT_EQ(rtsq.currentLinkType_, static_cast<u8>(DfxLinkTypeVal::LINK_ONCHIP));
    EXPECT_EQ(rtsq.currentTransportType_, static_cast<u8>(DfxTransportType::DFX_TRANSPORT_TYPE_LOCAL));
}
