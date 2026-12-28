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
#include <atomic>
#include <stdexcept>
#include <cstring>

#include <mockcpp/mockcpp.hpp>

#include "task_exception/device/exception_callback_mgr.h"
#include "aicpu_daemon_service.h"
#include "daemon_func.h"
#include "task_exception/device/exception_handle.h"
#include "hcomm_exception.h"
#include "task_exception/device/esched_event_dev.h"
#include "task_exception/inc/esched_event_pub.h"
#include "ascend_hal.h"
#include "adapter_hal_pub.h" /* HrtHalDrvQueryProcessHostPid 声明（NotifyHost 直调用例桩目标） */

#define private public
#include "stream_task_monitor.h"
#undef private

using namespace hcomm;

/* ===================== halCqReportRecv stub for CQE tests ================== */
static drvError_t g_halCqReportRecvResult = DRV_ERROR_NONE;
static uint32_t g_reportCqeNum = 0;
static rtLogicCqReport_t g_cqeReport{};

static void ResetCqReportRecvStub()
{
    g_halCqReportRecvResult = DRV_ERROR_NONE;
    g_reportCqeNum = 0;
    g_cqeReport = {};
}

drvError_t halCqReportRecv(uint32_t devId, struct halReportRecvInfo* info)
{
    (void)devId;
    info->report_cqe_num = g_reportCqeNum;
    if (g_reportCqeNum > 0 && info->cqe_addr != nullptr) {
        auto* reports = reinterpret_cast<rtLogicCqReport_t*>(info->cqe_addr);
        reports[0] = g_cqeReport;
    }
    return g_halCqReportRecvResult;
}

/* ===================== FakeThread for CQE tests ============================ */
class FakeThread : public hccl::Thread {
public:
    void SetStreamLite(Hccl::StreamLite* sl) { streamLite_ = sl; }
    void* GetStreamLitePtr() const override { return streamLite_; }
    HcclResult Init() override { return HCCL_SUCCESS; }
    HcclResult DeInit() override { return HCCL_SUCCESS; }
    std::string& GetUniqueId() override { return uniqueId_; }
    uint32_t GetNotifyNum() const override { return 0; }
    size_t GetNotifySize() const override { return 0; }
    hccl::LocalNotify* GetNotify(uint32_t index) const override { return nullptr; }
    HcclResult SupplementNotify(uint32_t notifyNum) override { return HCCL_SUCCESS; }
    bool IsDeviceA5() const override { return false; }
    hccl::Stream* GetStream() const override { return nullptr; }
    s32 GetStreamId() const override { return -1; }
    void LaunchTask() const override {}
    void TryLaunchTask() const override {}
    HcclResult LocalNotifyRecord(uint32_t notifyId) const override { return HCCL_SUCCESS; }
    HcclResult LocalNotifyWait(uint32_t notifyId) const override { return HCCL_SUCCESS; }
    HcclResult LocalNotifyRecord(ThreadHandle dstThread, uint32_t dstNotifyIdx) const override { return HCCL_SUCCESS; }
    HcclResult LocalNotifyWait(uint32_t notifyIdx, uint32_t timeOut) const override { return HCCL_SUCCESS; }
    HcclResult LocalCopy(void* dst, const void* src, uint64_t sizeByte) const override { return HCCL_SUCCESS; }
    HcclResult LocalReduce(
        void* dst, const void* src, uint64_t sizeByte, HcommDataType dataType, HcommReduceOp reduceOp) const override
    {
        return HCCL_SUCCESS;
    }
    bool GetMaster() const override { return false; }
    void SetIsMaster(bool isMaster) override { isMaster_ = isMaster; }

private:
    Hccl::StreamLite* streamLite_ = nullptr;
    std::string uniqueId_;
    bool isMaster_ = false;
};

/* ======================= ExceptionCallbackMgr UT ========================= */

class ExceptionCallbackMgrTest : public testing::Test {
protected:
    void TearDown() override
    {
        ExceptionCallbackMgr::GetInstance().Unregister(cb1_);
        ExceptionCallbackMgr::GetInstance().Unregister(cb2_);
        ExceptionCallbackMgr::GetInstance().Unregister(throwingCb_);
    }

    static void cb1(const HcommExceptionInfo* info, void* userData)
    {
        auto* called = static_cast<std::atomic<int>*>(userData);
        called->fetch_add(1, std::memory_order_relaxed);
        lastInfo = *info;
    }
    static void cb2(const HcommExceptionInfo* info, void* userData)
    {
        auto* called = static_cast<std::atomic<int>*>(userData);
        called->fetch_add(1, std::memory_order_relaxed);
    }
    static void throwingCb(const HcommExceptionInfo* info, void* userData)
    {
        (void)info;
        (void)userData;
        throw std::runtime_error("intentional test exception");
    }

    static inline HcommExceptionInfo lastInfo{};
    static inline HcommExceptionCallback cb1_ = cb1;
    static inline HcommExceptionCallback cb2_ = cb2;
    static inline HcommExceptionCallback throwingCb_ = throwingCb;
};

TEST_F(ExceptionCallbackMgrTest, RegisterNullptrReturnsError)
{
    EXPECT_NE(ExceptionCallbackMgr::GetInstance().Register(nullptr, nullptr), HCCL_SUCCESS);
}

TEST_F(ExceptionCallbackMgrTest, RegisterAndNotifyAll)
{
    std::atomic<int> called{0};
    EXPECT_EQ(ExceptionCallbackMgr::GetInstance().Register(cb1_, &called), HCCL_SUCCESS);

    HcommExceptionInfo info{};
    info.taskId = 42;
    info.channel = 0xDEAD;
    ExceptionCallbackMgr::GetInstance().NotifyAll(info);

    EXPECT_EQ(called.load(), 1);
    EXPECT_EQ(lastInfo.taskId, 42u);
    EXPECT_EQ(lastInfo.channel, 0xDEADu);
}

TEST_F(ExceptionCallbackMgrTest, RegisterMultipleCallbacksAllNotified)
{
    std::atomic<int> called1{0};
    std::atomic<int> called2{0};
    EXPECT_EQ(ExceptionCallbackMgr::GetInstance().Register(cb1_, &called1), HCCL_SUCCESS);
    EXPECT_EQ(ExceptionCallbackMgr::GetInstance().Register(cb2_, &called2), HCCL_SUCCESS);

    HcommExceptionInfo info{};
    ExceptionCallbackMgr::GetInstance().NotifyAll(info);

    EXPECT_EQ(called1.load(), 1);
    EXPECT_EQ(called2.load(), 1);
}

TEST_F(ExceptionCallbackMgrTest, UnregisterRemovesCallback)
{
    std::atomic<int> called{0};
    EXPECT_EQ(ExceptionCallbackMgr::GetInstance().Register(cb1_, &called), HCCL_SUCCESS);
    EXPECT_EQ(ExceptionCallbackMgr::GetInstance().Unregister(cb1_), HCCL_SUCCESS);

    HcommExceptionInfo info{};
    ExceptionCallbackMgr::GetInstance().NotifyAll(info);

    EXPECT_EQ(called.load(), 0);
}

TEST_F(ExceptionCallbackMgrTest, UnregisterNullptrReturnsError)
{
    EXPECT_NE(ExceptionCallbackMgr::GetInstance().Unregister(nullptr), HCCL_SUCCESS);
}

TEST_F(ExceptionCallbackMgrTest, RegisterSameCallbackTwiceUpdatesUserData)
{
    std::atomic<int> called1{0};
    std::atomic<int> called2{0};
    EXPECT_EQ(ExceptionCallbackMgr::GetInstance().Register(cb1_, &called1), HCCL_SUCCESS);
    EXPECT_EQ(ExceptionCallbackMgr::GetInstance().Register(cb1_, &called2), HCCL_SUCCESS);

    HcommExceptionInfo info{};
    ExceptionCallbackMgr::GetInstance().NotifyAll(info);

    EXPECT_EQ(called1.load(), 0);
    EXPECT_EQ(called2.load(), 1);
}

TEST_F(ExceptionCallbackMgrTest, ThrowingCallbackDoesNotBlockOthers)
{
    std::atomic<int> called1{0};
    std::atomic<int> called2{0};
    EXPECT_EQ(ExceptionCallbackMgr::GetInstance().Register(cb1_, &called1), HCCL_SUCCESS);
    EXPECT_EQ(ExceptionCallbackMgr::GetInstance().Register(throwingCb_, nullptr), HCCL_SUCCESS);
    EXPECT_EQ(ExceptionCallbackMgr::GetInstance().Register(cb2_, &called2), HCCL_SUCCESS);

    HcommExceptionInfo info{};
    EXPECT_NO_THROW(ExceptionCallbackMgr::GetInstance().NotifyAll(info));

    EXPECT_EQ(called1.load(), 1);
    EXPECT_EQ(called2.load(), 1);
}

/* ======================= AicpuDaemonService UT =========================== */

class FakeDaemonFunc : public Hccl::DaemonFunc {
public:
    void Call() override { called++; }
    int called = 0;
};

class AicpuDaemonServiceTest : public testing::Test {
protected:
    void TearDown() override
    {
        if (fakeFunc != nullptr) {
            Hccl::AicpuDaemonService::GetInstance().Unregister(fakeFunc);
        }
    }
    FakeDaemonFunc* fakeFunc = nullptr;
};

TEST_F(AicpuDaemonServiceTest, RegisterNullptrDoesNotCrash)
{
    EXPECT_NO_THROW(Hccl::AicpuDaemonService::GetInstance().Register(nullptr));
}

TEST_F(AicpuDaemonServiceTest, UnregisterNullptrDoesNotCrash)
{
    EXPECT_NO_THROW(Hccl::AicpuDaemonService::GetInstance().Unregister(nullptr));
}

TEST_F(AicpuDaemonServiceTest, RegisterAndUnregisterNormal)
{
    fakeFunc = new FakeDaemonFunc();
    EXPECT_NO_THROW(Hccl::AicpuDaemonService::GetInstance().Register(fakeFunc));
    EXPECT_NO_THROW(Hccl::AicpuDaemonService::GetInstance().Unregister(fakeFunc));
    delete fakeFunc;
    fakeFunc = nullptr;
}

TEST_F(AicpuDaemonServiceTest, RegisterSameFuncTwiceIsIdempotent)
{
    fakeFunc = new FakeDaemonFunc();
    Hccl::AicpuDaemonService::GetInstance().Register(fakeFunc);
    Hccl::AicpuDaemonService::GetInstance().Register(fakeFunc);
    Hccl::AicpuDaemonService::GetInstance().Unregister(fakeFunc);
    delete fakeFunc;
    fakeFunc = nullptr;
}

/* ========================= ExceptionHandle UT ============================ */

static DevType g_exceptionHandleDevType = DevType::DEV_TYPE_950;
static HcclResult g_exceptionHandleDevTypeRet = HCCL_SUCCESS;

static HcclResult StubExceptionHandleGetDeviceType(DevType& devType)
{
    devType = g_exceptionHandleDevType;
    return g_exceptionHandleDevTypeRet;
}

class ExceptionHandleTest : public testing::Test {
protected:
    void SetUp() override
    {
        g_exceptionHandleDevType = DevType::DEV_TYPE_950;
        g_exceptionHandleDevTypeRet = HCCL_SUCCESS;
        MOCKER(hrtGetDeviceType).stubs().will(invoke(StubExceptionHandleGetDeviceType));
        auto& eh = ExceptionHandle::GetInstance();
        eh.threadsPrinted_.clear();
        eh.sqCqeErrorSet_.clear();
    }
    void TearDown() override
    {
        auto& eh = ExceptionHandle::GetInstance();
        eh.threadsPrinted_.clear();
        eh.sqCqeErrorSet_.clear();
        g_exceptionHandleDevType = DevType::DEV_TYPE_950;
        g_exceptionHandleDevTypeRet = HCCL_SUCCESS;
        GlobalMockObject::verify();
        GlobalMockObject::reset();
    }
};

TEST_F(ExceptionHandleTest, GetInstanceReturnsSameInstance)
{
    auto& a = ExceptionHandle::GetInstance();
    auto& b = ExceptionHandle::GetInstance();
    EXPECT_EQ(&a, &b);
}

TEST_F(ExceptionHandleTest, GetSqeIdCombinesTaskIdAndStreamId)
{
    uint32_t sqeId = ExceptionHandle::GetSqeId(0x1234, 0x5678);
    EXPECT_EQ(sqeId, 0x12345678u);
}

TEST_F(ExceptionHandleTest, GetSqeIdWithZeroValues)
{
    uint32_t sqeId = ExceptionHandle::GetSqeId(0, 0);
    EXPECT_EQ(sqeId, 0u);
}

TEST_F(ExceptionHandleTest, GetSqeIdMaxValues)
{
    uint32_t sqeId = ExceptionHandle::GetSqeId(0xFFFF, 0xFFFF);
    EXPECT_EQ(sqeId, 0xFFFFFFFFu);
}

TEST_F(ExceptionHandleTest, GetSqeIdTaskIdInHighBits)
{
    uint32_t sqeId = ExceptionHandle::GetSqeId(1, 0);
    EXPECT_EQ(sqeId, 0x00010000u);
}

TEST_F(ExceptionHandleTest, GetSqeIdStreamIdInLowBits)
{
    uint32_t sqeId = ExceptionHandle::GetSqeId(0, 1);
    EXPECT_EQ(sqeId, 0x00000001u);
}

TEST_F(ExceptionHandleTest, SwitchCqeErrCodeToHcclErrCodeUrmaError)
{
    auto& eh = ExceptionHandle::GetInstance();
    EXPECT_EQ(eh.SwitchCqeErrCodeToHcclErrCode(0x5), static_cast<uint32_t>(HCCL_E_INTERNAL));
}

TEST_F(ExceptionHandleTest, SwitchCqeErrCodeToHcclErrCodeDefaultReturnsRoceTransfer)
{
    auto& eh = ExceptionHandle::GetInstance();
    EXPECT_EQ(eh.SwitchCqeErrCodeToHcclErrCode(0x0), static_cast<uint32_t>(HCCL_E_ROCE_TRANSFER));
    EXPECT_EQ(eh.SwitchCqeErrCodeToHcclErrCode(0x1), static_cast<uint32_t>(HCCL_E_ROCE_TRANSFER));
    EXPECT_EQ(eh.SwitchCqeErrCodeToHcclErrCode(0xFF), static_cast<uint32_t>(HCCL_E_ROCE_TRANSFER));
}

TEST_F(ExceptionHandleTest, ClearStreamStateRemovesAllEntries)
{
    auto& eh = ExceptionHandle::GetInstance();
    eh.threadsPrinted_[100] = 0x1234;
    eh.sqCqeErrorSet_.insert(100);

    eh.ClearStreamState(100);

    EXPECT_EQ(eh.threadsPrinted_.count(100), 0u);
    EXPECT_EQ(eh.sqCqeErrorSet_.count(100), 0u);
}

TEST_F(ExceptionHandleTest, ClearStreamStateDoesNotAffectOtherSqIds)
{
    auto& eh = ExceptionHandle::GetInstance();
    eh.threadsPrinted_[100] = 0x1111;
    eh.threadsPrinted_[200] = 0x2222;
    eh.sqCqeErrorSet_.insert(100);
    eh.sqCqeErrorSet_.insert(200);

    eh.ClearStreamState(100);

    EXPECT_EQ(eh.threadsPrinted_.count(100), 0u);
    EXPECT_EQ(eh.threadsPrinted_.count(200), 1u);
    EXPECT_EQ(eh.sqCqeErrorSet_.count(100), 0u);
    EXPECT_EQ(eh.sqCqeErrorSet_.count(200), 1u);
}

TEST_F(ExceptionHandleTest, ClearStreamStateForNonExistentSqIdIsNoop)
{
    auto& eh = ExceptionHandle::GetInstance();
    EXPECT_NO_THROW(eh.ClearStreamState(999));
}

TEST_F(ExceptionHandleTest, FillExceptionInfoWithNullThreadReturns)
{
    auto& eh = ExceptionHandle::GetInstance();
    HcommExceptionInfo info{};
    rtLogicCqReport_t cqe{};
    cqe.errorCode = 0x05;
    cqe.errorType = 0x3F;
    cqe.sqeType = 9;

    EXPECT_EQ(eh.FillExceptionInfo(info, nullptr, 42, cqe), HCCL_E_PTR);
    EXPECT_EQ(info.taskId, 0u);
}

TEST_F(ExceptionHandleTest, FillExceptionInfoPopulatesFields)
{
    auto& eh = ExceptionHandle::GetInstance();
    HcommExceptionInfo info{};
    rtLogicCqReport_t cqe{};
    cqe.errorCode = 0x012345;
    cqe.errorType = 0x3F;
    cqe.sqeType = 9;

    uint64_t fakeThreadAddr = 0xDEADBEEF;
    hccl::Thread* fakeThread = reinterpret_cast<hccl::Thread*>(fakeThreadAddr);

    EXPECT_EQ(eh.FillExceptionInfo(info, fakeThread, 42, cqe), HCCL_SUCCESS);

    EXPECT_EQ(info.thread, fakeThreadAddr);
    EXPECT_EQ(info.channel, 0u);
    EXPECT_EQ(info.taskId, 42u);
    EXPECT_EQ(info.retCode, static_cast<uint32_t>(HCCL_E_ROCE_TRANSFER));
    EXPECT_EQ(info.expandInfo.type, HCOMM_EXCEPTION_STARS);
    EXPECT_EQ(info.expandInfo.detail.starsInfo.starsErrcode, 0x3Fu);
    EXPECT_EQ(info.expandInfo.detail.starsInfo.sqeType, 9u);
    EXPECT_EQ(info.expandInfo.detail.starsInfo.statusMerged, 0x45u);
}

TEST_F(ExceptionHandleTest, FillExceptionInfoUrmaErrorCode)
{
    auto& eh = ExceptionHandle::GetInstance();
    HcommExceptionInfo info{};
    rtLogicCqReport_t cqe{};
    cqe.errorCode = 0x05;
    cqe.errorType = 0x3F;
    cqe.sqeType = 9;

    uint64_t fakeThreadAddr = 0x1000;
    hccl::Thread* fakeThread = reinterpret_cast<hccl::Thread*>(fakeThreadAddr);

    EXPECT_EQ(eh.FillExceptionInfo(info, fakeThread, 1, cqe), HCCL_SUCCESS);

    EXPECT_EQ(info.retCode, static_cast<uint32_t>(HCCL_E_INTERNAL));
}

TEST_F(ExceptionHandleTest, FillExceptionInfoA6UsesJetty0Status)
{
    struct StatusCase {
        uint8_t status;
        HcclResult expectedRetCode;
    };
    const std::vector<StatusCase> cases = {
        {0x5, HCCL_E_INTERNAL},
        {0x3, HCCL_E_ROCE_TRANSFER},
    };
    g_exceptionHandleDevType = DevType::DEV_TYPE_960;
    auto& eh = ExceptionHandle::GetInstance();
    uint64_t fakeThreadAddr = 0x1000;
    hccl::Thread* fakeThread = reinterpret_cast<hccl::Thread*>(fakeThreadAddr);

    for (const auto& testCase : cases) {
        SCOPED_TRACE(static_cast<uint32_t>(testCase.status));
        HcommExceptionInfo info{};
        rtLogicCqReport_t cqe{};
        cqe.errorCode = 0xFF;
        cqe.errorType = 0x3F;
        cqe.sqeType = 9;
        cqe.u1.info[0].status = testCase.status;
        cqe.u1.info[0].subStatus = 4;

        EXPECT_EQ(eh.FillExceptionInfo(info, fakeThread, 42, cqe), HCCL_SUCCESS);
        EXPECT_EQ(info.expandInfo.detail.starsInfo.statusMerged, testCase.status);
        EXPECT_EQ(info.retCode, static_cast<uint32_t>(testCase.expectedRetCode));
    }
}

TEST_F(ExceptionHandleTest, FillExceptionInfoUnknownDeviceContinuesWithInvalid)
{
    g_exceptionHandleDevType = DevType::DEV_TYPE_COUNT;
    auto& eh = ExceptionHandle::GetInstance();
    uint64_t fakeThreadAddr = 0x1000;
    hccl::Thread* fakeThread = reinterpret_cast<hccl::Thread*>(fakeThreadAddr);
    HcommExceptionInfo info{};
    rtLogicCqReport_t cqe{};
    cqe.errorCode = 0x1234;
    cqe.errorType = 0x3F;
    cqe.sqeType = 9;
    cqe.u1.info[0].status = 0x5;

    EXPECT_EQ(eh.FillExceptionInfo(info, fakeThread, 42, cqe), HCCL_SUCCESS);
    EXPECT_EQ(info.expandInfo.detail.starsInfo.statusMerged, 0xFFu);
    EXPECT_EQ(info.retCode, static_cast<uint32_t>(HCCL_E_ROCE_TRANSFER));
}

TEST_F(ExceptionHandleTest, FillExceptionInfoDeviceTypeQueryFailedContinuesWithInvalid)
{
    g_exceptionHandleDevTypeRet = HCCL_E_INTERNAL;
    auto& eh = ExceptionHandle::GetInstance();
    uint64_t fakeThreadAddr = 0x1000;
    hccl::Thread* fakeThread = reinterpret_cast<hccl::Thread*>(fakeThreadAddr);
    HcommExceptionInfo info{};
    rtLogicCqReport_t cqe{};
    cqe.errorCode = 0x1234;
    cqe.errorType = 0x3F;
    cqe.sqeType = 9;
    cqe.u1.info[0].status = 0x5;

    EXPECT_EQ(eh.FillExceptionInfo(info, fakeThread, 42, cqe), HCCL_SUCCESS);
    EXPECT_EQ(info.expandInfo.detail.starsInfo.statusMerged, 0xFFu);
    EXPECT_EQ(info.retCode, static_cast<uint32_t>(HCCL_E_ROCE_TRANSFER));
}

TEST_F(ExceptionHandleTest, CallWithNoThreadsDoesNotCrash)
{
    auto& eh = ExceptionHandle::GetInstance();
    EXPECT_NO_THROW(eh.Call());
}

TEST_F(ExceptionHandleTest, CallWithEmptyCallbacksSkipsCqeQuery)
{
    auto& eh = ExceptionHandle::GetInstance();
    ExceptionCallbackMgr::GetInstance().Unregister(nullptr);
    EXPECT_NO_THROW(eh.Call());
}

TEST_F(ExceptionHandleTest, HandleExceptionCqeWithNoThreadsReturnsSuccess)
{
    auto& eh = ExceptionHandle::GetInstance();
    HcclResult ret = eh.HandleExceptionCqe();
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

TEST_F(ExceptionHandleTest, CheckRepeatBySqeIdWithNullStreamLiteReturnsError)
{
    auto& eh = ExceptionHandle::GetInstance();
    EXPECT_EQ(eh.CheckRepeatBySqeId(nullptr, 0, 1, 2), HCCL_E_PTR);
}

TEST_F(ExceptionHandleTest, CheckExceptionCqeWithNullThreadReturnsError)
{
    auto& eh = ExceptionHandle::GetInstance();
    EXPECT_EQ(eh.CheckExceptionCqe(nullptr, 0, 0), HCCL_E_PTR);
}

TEST_F(ExceptionHandleTest, ClearStreamStateAfterSqeErrorAllowsRecheck)
{
    auto& eh = ExceptionHandle::GetInstance();
    eh.sqCqeErrorSet_.insert(100);
    EXPECT_EQ(eh.sqCqeErrorSet_.count(100), 1u);

    eh.ClearStreamState(100);
    EXPECT_EQ(eh.sqCqeErrorSet_.count(100), 0u);
}

TEST_F(ExceptionHandleTest, FillExceptionInfoWithZeroErrorCode)
{
    auto& eh = ExceptionHandle::GetInstance();
    HcommExceptionInfo info{};
    rtLogicCqReport_t cqe{};
    cqe.errorCode = 0x00;
    cqe.errorType = 0x00;
    cqe.sqeType = 0;

    uint64_t fakeThreadAddr = 0x2000;
    hccl::Thread* fakeThread = reinterpret_cast<hccl::Thread*>(fakeThreadAddr);

    EXPECT_EQ(eh.FillExceptionInfo(info, fakeThread, 10, cqe), HCCL_SUCCESS);

    EXPECT_EQ(info.thread, fakeThreadAddr);
    EXPECT_EQ(info.channel, 0u);
    EXPECT_EQ(info.taskId, 10u);
    EXPECT_EQ(info.retCode, static_cast<uint32_t>(HCCL_E_ROCE_TRANSFER));
    EXPECT_EQ(info.expandInfo.detail.starsInfo.starsErrcode, 0u);
    EXPECT_EQ(info.expandInfo.detail.starsInfo.sqeType, 0u);
    EXPECT_EQ(info.expandInfo.detail.starsInfo.statusMerged, 0u);
}

TEST_F(ExceptionHandleTest, FillExceptionInfoWithMaxErrorCode)
{
    auto& eh = ExceptionHandle::GetInstance();
    HcommExceptionInfo info{};
    rtLogicCqReport_t cqe{};
    cqe.errorCode = 0xFFFFFFFF;
    cqe.errorType = 0xFF;
    cqe.sqeType = 0xFF;

    uint64_t fakeThreadAddr = 0x3000;
    hccl::Thread* fakeThread = reinterpret_cast<hccl::Thread*>(fakeThreadAddr);

    EXPECT_EQ(eh.FillExceptionInfo(info, fakeThread, 0xFFFF, cqe), HCCL_SUCCESS);

    EXPECT_EQ(info.retCode, static_cast<uint32_t>(HCCL_E_ROCE_TRANSFER));
    EXPECT_EQ(info.expandInfo.detail.starsInfo.starsErrcode, 0xFFu);
    EXPECT_EQ(info.expandInfo.detail.starsInfo.statusMerged, 0xFFu);
}

TEST_F(ExceptionHandleTest, GetSqeIdReconstructsFullTaskId)
{
    uint32_t taskId = 0xABCD;
    uint32_t streamId = 0x1234;
    uint32_t sqeId = ExceptionHandle::GetSqeId(taskId, streamId);
    EXPECT_EQ(sqeId, 0xABCD1234u);
    EXPECT_EQ((sqeId >> 16) & 0xFFFF, taskId);
    EXPECT_EQ(sqeId & 0xFFFF, streamId);
}

/* =================== ExceptionHandle CQE coverage UT ====================== */

class ExceptionHandleCqeTest : public testing::Test {
protected:
    static constexpr uint32_t STREAM_ID = 10;
    static constexpr uint32_t SQ_ID = 20;
    static constexpr uint32_t PHY_ID = 0;
    static constexpr uint32_t CQ_ID = 30;

    void SetUp() override
    {
        g_exceptionHandleDevType = DevType::DEV_TYPE_950;
        g_exceptionHandleDevTypeRet = HCCL_SUCCESS;
        MOCKER(hrtGetDeviceType).stubs().will(invoke(StubExceptionHandleGetDeviceType));
        auto& eh = ExceptionHandle::GetInstance();
        eh.threadsPrinted_.clear();
        eh.sqCqeErrorSet_.clear();
        ResetCqReportRecvStub();
        streamLite_ = std::make_unique<Hccl::StreamLite>(STREAM_ID, SQ_ID, PHY_ID, CQ_ID);
        fakeThread_.SetStreamLite(streamLite_.get());
    }
    void TearDown() override
    {
        auto& eh = ExceptionHandle::GetInstance();
        eh.threadsPrinted_.clear();
        eh.sqCqeErrorSet_.clear();
        ResetCqReportRecvStub();
        ExceptionCallbackMgr::GetInstance().Unregister(cqeCb_);
        /* 清理本 fixture 内 MOCKER(HcommEschedNotifyHost) 残留桩，避免泄漏到后续直调用例 */
        GlobalMockObject::verify();
        GlobalMockObject::reset();
    }

    static void cqeCb(const HcommExceptionInfo* info, void* userData)
    {
        auto* called = static_cast<std::atomic<int>*>(userData);
        called->fetch_add(1, std::memory_order_relaxed);
        lastCqeInfo = *info;
    }

    static inline HcommExceptionInfo lastCqeInfo{};
    static inline HcommExceptionCallback cqeCb_ = cqeCb;
    std::unique_ptr<Hccl::StreamLite> streamLite_;
    FakeThread fakeThread_;
};

/* ---------- CheckRepeatBySqeId with non-null streamLite ---------- */

TEST_F(ExceptionHandleCqeTest, CheckRepeatBySqeIdFirstCallReturnsSuccess)
{
    auto& eh = ExceptionHandle::GetInstance();
    EXPECT_EQ(eh.CheckRepeatBySqeId(streamLite_.get(), 0, 1, 2), HCCL_SUCCESS);
}

TEST_F(ExceptionHandleCqeTest, CheckRepeatBySqeIdDuplicateReturnsError)
{
    auto& eh = ExceptionHandle::GetInstance();
    EXPECT_EQ(eh.CheckRepeatBySqeId(streamLite_.get(), 0, 1, 2), HCCL_SUCCESS);
    EXPECT_EQ(eh.CheckRepeatBySqeId(streamLite_.get(), 0, 1, 2), HCCL_E_AGAIN);
}

TEST_F(ExceptionHandleCqeTest, CheckRepeatBySqeIdDifferentSqeIdReturnsSuccess)
{
    auto& eh = ExceptionHandle::GetInstance();
    EXPECT_EQ(eh.CheckRepeatBySqeId(streamLite_.get(), 0, 1, 2), HCCL_SUCCESS);
    EXPECT_EQ(eh.CheckRepeatBySqeId(streamLite_.get(), 0, 3, 4), HCCL_SUCCESS);
}

/* ---------- ReceiveCqeReport ---------- */

TEST_F(ExceptionHandleCqeTest, ReceiveCqeReportReturnsDefaultWhenNoCqe)
{
    auto& eh = ExceptionHandle::GetInstance();
    g_halCqReportRecvResult = DRV_ERROR_NONE;
    g_reportCqeNum = 0;
    rtLogicCqReport_t cqe{};
    EXPECT_EQ(eh.ReceiveCqeReport(0, streamLite_.get(), cqe), dfx::CqeStatus::kDefault);
}

TEST_F(ExceptionHandleCqeTest, ReceiveCqeReportReturnsTimeOut)
{
    auto& eh = ExceptionHandle::GetInstance();
    g_halCqReportRecvResult = DRV_ERROR_WAIT_TIMEOUT;
    g_reportCqeNum = 0;
    rtLogicCqReport_t cqe{};
    EXPECT_EQ(eh.ReceiveCqeReport(0, streamLite_.get(), cqe), dfx::CqeStatus::kCqeTimeOut);
}

TEST_F(ExceptionHandleCqeTest, ReceiveCqeReportReturnsInnerError)
{
    auto& eh = ExceptionHandle::GetInstance();
    g_halCqReportRecvResult = DRV_ERROR_INNER_ERR;
    g_reportCqeNum = 0;
    rtLogicCqReport_t cqe{};
    EXPECT_EQ(eh.ReceiveCqeReport(0, streamLite_.get(), cqe), dfx::CqeStatus::kCqeInnerError);
}

TEST_F(ExceptionHandleCqeTest, ReceiveCqeReportReturnsException)
{
    auto& eh = ExceptionHandle::GetInstance();
    g_halCqReportRecvResult = DRV_ERROR_NONE;
    g_reportCqeNum = 1;
    g_cqeReport = {};
    g_cqeReport.errorType = RT_STARS_EXIST_ERROR;
    g_cqeReport.sqeType = DFX_SQE_TYPE_UDMA;
    g_cqeReport.taskId = 0x1234;
    g_cqeReport.streamId = 0x5678;
    rtLogicCqReport_t cqe{};
    EXPECT_EQ(eh.ReceiveCqeReport(0, streamLite_.get(), cqe), dfx::CqeStatus::kCqeException);
    EXPECT_EQ(cqe.taskId, 0x1234u);
    EXPECT_EQ(cqe.streamId, 0x5678u);
}

/* ---------- CheckExceptionCqe with non-null thread ---------- */

TEST_F(ExceptionHandleCqeTest, CheckExceptionCqeWithSqInErrorSetReturnsSuccess)
{
    auto& eh = ExceptionHandle::GetInstance();
    eh.sqCqeErrorSet_.insert(SQ_ID);
    EXPECT_EQ(eh.CheckExceptionCqe(&fakeThread_, 0, 0), HCCL_SUCCESS);
}

TEST_F(ExceptionHandleCqeTest, CheckExceptionCqeWithNullStreamLiteReturnsError)
{
    auto& eh = ExceptionHandle::GetInstance();
    FakeThread emptyThread;
    emptyThread.SetStreamLite(nullptr);
    EXPECT_EQ(eh.CheckExceptionCqe(&emptyThread, 0, 0), HCCL_E_PTR);
}

TEST_F(ExceptionHandleCqeTest, CheckExceptionCqeDefaultReturnsSuccess)
{
    auto& eh = ExceptionHandle::GetInstance();
    g_halCqReportRecvResult = DRV_ERROR_NONE;
    g_reportCqeNum = 0;
    EXPECT_EQ(eh.CheckExceptionCqe(&fakeThread_, 0, 0), HCCL_SUCCESS);
}

TEST_F(ExceptionHandleCqeTest, CheckExceptionCqeTimeOutReturnsSuccessDueToSqeType)
{
    auto& eh = ExceptionHandle::GetInstance();
    g_halCqReportRecvResult = DRV_ERROR_WAIT_TIMEOUT;
    g_reportCqeNum = 0;
    EXPECT_EQ(eh.CheckExceptionCqe(&fakeThread_, 0, 0), HCCL_SUCCESS);
}

TEST_F(ExceptionHandleCqeTest, CheckExceptionCqeInnerErrorAddsToErrorSet)
{
    auto& eh = ExceptionHandle::GetInstance();
    g_halCqReportRecvResult = DRV_ERROR_INNER_ERR;
    g_reportCqeNum = 0;
    EXPECT_EQ(eh.CheckExceptionCqe(&fakeThread_, 0, 0), HCCL_E_INTERNAL);
    EXPECT_EQ(eh.sqCqeErrorSet_.count(SQ_ID), 1u);
}

TEST_F(ExceptionHandleCqeTest, CheckExceptionCqeExceptionWithNonUdmaSqeTypeReturnsSuccess)
{
    auto& eh = ExceptionHandle::GetInstance();
    g_halCqReportRecvResult = DRV_ERROR_NONE;
    g_reportCqeNum = 1;
    g_cqeReport = {};
    g_cqeReport.errorType = RT_STARS_EXIST_ERROR;
    g_cqeReport.sqeType = 0;
    EXPECT_EQ(eh.CheckExceptionCqe(&fakeThread_, 0, 0), HCCL_SUCCESS);
}

TEST_F(ExceptionHandleCqeTest, CheckExceptionCqeExceptionWithRepeatReturnsSuccess)
{
    auto& eh = ExceptionHandle::GetInstance();
    g_halCqReportRecvResult = DRV_ERROR_NONE;
    g_reportCqeNum = 1;
    g_cqeReport = {};
    g_cqeReport.errorType = RT_STARS_EXIST_ERROR;
    g_cqeReport.sqeType = DFX_SQE_TYPE_UDMA;
    g_cqeReport.taskId = 1;
    g_cqeReport.streamId = 2;
    eh.threadsPrinted_[SQ_ID] = ExceptionHandle::GetSqeId(1, 2);
    EXPECT_EQ(eh.CheckExceptionCqe(&fakeThread_, 0, 0), HCCL_SUCCESS);
}

TEST_F(ExceptionHandleCqeTest, CheckExceptionCqeExceptionNoErrorBitsReturnsSuccess)
{
    auto& eh = ExceptionHandle::GetInstance();
    g_halCqReportRecvResult = DRV_ERROR_NONE;
    g_reportCqeNum = 1;
    g_cqeReport = {};
    g_cqeReport.errorType = 0;
    g_cqeReport.sqeType = DFX_SQE_TYPE_UDMA;
    g_cqeReport.taskId = 1;
    g_cqeReport.streamId = 2;
    EXPECT_EQ(eh.CheckExceptionCqe(&fakeThread_, 0, 0), HCCL_SUCCESS);
}

TEST_F(ExceptionHandleCqeTest, CheckExceptionCqeExceptionDetectedNotifiesCallback)
{
    auto& eh = ExceptionHandle::GetInstance();
    g_halCqReportRecvResult = DRV_ERROR_NONE;
    g_reportCqeNum = 1;
    g_cqeReport = {};
    g_cqeReport.errorType = RT_STARS_EXIST_ERROR;
    g_cqeReport.sqeType = DFX_SQE_TYPE_UDMA;
    g_cqeReport.taskId = 0x1234;
    g_cqeReport.streamId = 0x5678;
    g_cqeReport.errorCode = 0x05;

    std::atomic<int> called{0};
    lastCqeInfo = {};
    EXPECT_EQ(ExceptionCallbackMgr::GetInstance().Register(cqeCb_, &called), HCCL_SUCCESS);

    // esched 上报依赖真实 HAL dlsym 符号（UT 无 libascend_hal 环境），打桩隔离边界函数；
    // 用例聚焦本地回调分发语义，跨设备投递链路由真机验证
    MOCKER(HcommEschedNotifyHost).stubs().will(returnValue(HCCL_SUCCESS));
    HcclResult ret = eh.CheckExceptionCqe(&fakeThread_, 0, 0);
    EXPECT_EQ(ret, HCCL_E_ROCE_TRANSFER);
    EXPECT_EQ(called.load(), 1);
    EXPECT_EQ(lastCqeInfo.taskId, 0x1234u);
    EXPECT_EQ(lastCqeInfo.thread, reinterpret_cast<uint64_t>(&fakeThread_));
    EXPECT_EQ(lastCqeInfo.retCode, static_cast<uint32_t>(HCCL_E_INTERNAL));
    EXPECT_EQ(lastCqeInfo.expandInfo.type, HCOMM_EXCEPTION_STARS);
    EXPECT_EQ(lastCqeInfo.expandInfo.detail.starsInfo.starsErrcode, static_cast<uint32_t>(RT_STARS_EXIST_ERROR));
    EXPECT_EQ(lastCqeInfo.expandInfo.detail.starsInfo.sqeType, static_cast<uint8_t>(DFX_SQE_TYPE_UDMA));
}

/* ================ C API: HcommExceptionRegister/UnregisterCallback UT ===== */

class ExceptionMgrCAdptTest : public testing::Test {
protected:
    void TearDown() override { HcommExceptionUnregisterCallback(testCb); }

    static void testCb(const HcommExceptionInfo* info, void* userData)
    {
        auto* called = static_cast<std::atomic<int>*>(userData);
        if (called != nullptr) {
            called->fetch_add(1, std::memory_order_relaxed);
        }
        if (info != nullptr) {
            lastInfo = *info;
        }
    }

    static inline HcommExceptionInfo lastInfo{};
};

TEST_F(ExceptionMgrCAdptTest, RegisterNullptrCallbackReturnsError)
{
    EXPECT_NE(HcommExceptionRegisterCallback(nullptr, nullptr), 0);
}

TEST_F(ExceptionMgrCAdptTest, UnregisterNullptrCallbackReturnsError)
{
    EXPECT_NE(HcommExceptionUnregisterCallback(nullptr), 0);
}

/* RegisterValidCallbackReturnsSuccess（MOCKER EschedEventListener::Register 验证
 * host C adapter 返回值透传）已拆分至 ut_esched_listener.cc：
 * MOCKER 目标类经 hcomm_exception_host.h 引入，与 device 侧头同名异类型禁止同 TU。 */

TEST_F(ExceptionMgrCAdptTest, RegisterAndNotifyViaCallback)
{
    std::atomic<int> called{0};
    ASSERT_EQ(ExceptionCallbackMgr::GetInstance().Register(testCb, &called), HCCL_SUCCESS);

    HcommExceptionInfo info{};
    info.taskId = 99;
    info.channel = 0xCAFE;
    ExceptionCallbackMgr::GetInstance().NotifyAll(info);

    EXPECT_EQ(called.load(), 1);
    EXPECT_EQ(lastInfo.taskId, 99u);
    EXPECT_EQ(lastInfo.channel, 0xCAFEu);
}

TEST_F(ExceptionMgrCAdptTest, UnregisterStopsCallback)
{
    std::atomic<int> called{0};
    ASSERT_EQ(ExceptionCallbackMgr::GetInstance().Register(testCb, &called), HCCL_SUCCESS);
    ExceptionCallbackMgr::GetInstance().Unregister(testCb);

    HcommExceptionInfo info{};
    ExceptionCallbackMgr::GetInstance().NotifyAll(info);

    EXPECT_EQ(called.load(), 0);
}

TEST_F(ExceptionMgrCAdptTest, RegisterSameCallbackTwiceUpdatesUserData)
{
    std::atomic<int> called1{0};
    std::atomic<int> called2{0};
    ASSERT_EQ(ExceptionCallbackMgr::GetInstance().Register(testCb, &called1), HCCL_SUCCESS);
    ASSERT_EQ(ExceptionCallbackMgr::GetInstance().Register(testCb, &called2), HCCL_SUCCESS);

    HcommExceptionInfo info{};
    ExceptionCallbackMgr::GetInstance().NotifyAll(info);

    EXPECT_EQ(called1.load(), 0);
    EXPECT_EQ(called2.load(), 1);
}

TEST_F(ExceptionMgrCAdptTest, RegisterUnregisterReregisterWorks)
{
    std::atomic<int> called{0};
    ASSERT_EQ(ExceptionCallbackMgr::GetInstance().Register(testCb, &called), HCCL_SUCCESS);
    ExceptionCallbackMgr::GetInstance().Unregister(testCb);

    HcommExceptionInfo info1{};
    ExceptionCallbackMgr::GetInstance().NotifyAll(info1);
    EXPECT_EQ(called.load(), 0);

    ASSERT_EQ(ExceptionCallbackMgr::GetInstance().Register(testCb, &called), HCCL_SUCCESS);
    HcommExceptionInfo info2{};
    ExceptionCallbackMgr::GetInstance().NotifyAll(info2);
    EXPECT_EQ(called.load(), 1);
}

/* ======================= StreamTaskMonitor UT ============================= */
/* 测试理由：
 * StreamTaskMonitor 是本次新增的背景线程监控类，核心逻辑包括：
 * 1. 阈值配置：interval=0 时关闭监控，>0 时使能
 * 2. sqeId 变化时刷新基线，避免日志刷屏
 * 3. 卡内 notify wait 跳过打印
 * 4. GetSqeId 编码逻辑正确性
 * 这些用例直接测试类的内部状态和判定逻辑，不依赖真实硬件 SQ 队列，
 * 通过 #define private public 访问私有成员验证核心判定路径。
 */

class StreamTaskMonitorTest : public testing::Test {
protected:
    void SetUp() override
    {
        auto& mon = StreamTaskMonitor::GetInstance();
        mon.stopCall_ = false;
        mon.devId_ = 0;
        mon.taskMonitorInterval_ = 0;
        mon.streamTaskMonitor_.clear();
    }
    void TearDown() override
    {
        auto& mon = StreamTaskMonitor::GetInstance();
        mon.stopCall_ = false;
        mon.devId_ = INVALID_UINT;
        mon.taskMonitorInterval_ = 0;
        mon.streamTaskMonitor_.clear();
    }
};

TEST_F(StreamTaskMonitorTest, GetInstanceReturnsSameInstance)
{
    auto& a = StreamTaskMonitor::GetInstance();
    auto& b = StreamTaskMonitor::GetInstance();
    EXPECT_EQ(&a, &b);
}

TEST_F(StreamTaskMonitorTest, SetIntervalSavesValue)
{
    auto& mon = StreamTaskMonitor::GetInstance();
    mon.SetInterval(5000);
    EXPECT_EQ(mon.taskMonitorInterval_, 5000u);
}

TEST_F(StreamTaskMonitorTest, SetIntervalZeroDisablesMonitor)
{
    auto& mon = StreamTaskMonitor::GetInstance();
    mon.SetInterval(0);
    EXPECT_TRUE(mon.IsNoNeedMonitor());
}

TEST_F(StreamTaskMonitorTest, SetIntervalNonZeroEnablesMonitor)
{
    auto& mon = StreamTaskMonitor::GetInstance();
    mon.SetInterval(1000);
    EXPECT_FALSE(mon.IsNoNeedMonitor());
}

TEST_F(StreamTaskMonitorTest, SetIntervalSavesDevId)
{
    auto& mon = StreamTaskMonitor::GetInstance();
    mon.SetInterval(1000);
    mon.Init(42);
    EXPECT_EQ(mon.devId_, 42u);
}

TEST_F(StreamTaskMonitorTest, CallSkipsWhenIntervalZero)
{
    auto& mon = StreamTaskMonitor::GetInstance();
    mon.SetInterval(0);
    mon.Call();
    EXPECT_FALSE(mon.stopCall_);
}

TEST_F(StreamTaskMonitorTest, GetSqeIdCombinesTaskIdAndStreamId)
{
    auto& mon = StreamTaskMonitor::GetInstance();
    u32 sqeId = mon.GetSqeId(0x1234, 0x5678);
    EXPECT_EQ(sqeId, 0x12345678u);
}

TEST_F(StreamTaskMonitorTest, GetSqeIdZeroValues)
{
    auto& mon = StreamTaskMonitor::GetInstance();
    u32 sqeId = mon.GetSqeId(0, 0);
    EXPECT_EQ(sqeId, 0u);
}

TEST_F(StreamTaskMonitorTest, GetSqeIdMaxValues)
{
    auto& mon = StreamTaskMonitor::GetInstance();
    u32 sqeId = mon.GetSqeId(0xFFFF, 0xFFFF);
    EXPECT_EQ(sqeId, 0xFFFFFFFFu);
}

TEST_F(StreamTaskMonitorTest, IsIntraCardNotifyWaitTrue)
{
    auto& mon = StreamTaskMonitor::GetInstance();
    constexpr u8 NOTIFY_WAIT_TYPE = static_cast<u8>(Hccl::TaskParamTypeVal::TASK_NOTIFY_WAIT);
    EXPECT_TRUE(mon.IsIntraCardNotifyWait(NOTIFY_WAIT_TYPE, INVALID_UINT));
}

TEST_F(StreamTaskMonitorTest, IsIntraCardNotifyWaitFalseRemoteRankValid)
{
    auto& mon = StreamTaskMonitor::GetInstance();
    constexpr u8 NOTIFY_WAIT_TYPE = static_cast<u8>(Hccl::TaskParamTypeVal::TASK_NOTIFY_WAIT);
    EXPECT_FALSE(mon.IsIntraCardNotifyWait(NOTIFY_WAIT_TYPE, 5));
}

TEST_F(StreamTaskMonitorTest, IsIntraCardNotifyWaitFalseWrongType)
{
    auto& mon = StreamTaskMonitor::GetInstance();
    constexpr u8 WRITE_TYPE = static_cast<u8>(Hccl::TaskParamTypeVal::TASK_WRITE_WITH_NOTIFY);
    EXPECT_FALSE(mon.IsIntraCardNotifyWait(WRITE_TYPE, INVALID_UINT));
}

TEST_F(StreamTaskMonitorTest, IsNeedRefreshMonitorDataTrueWhenSqeIdChanged)
{
    auto& mon = StreamTaskMonitor::GetInstance();
    MonitorTaskInfo info{};
    info.sqeId = 0x1234;
    info.sqHead = 10;
    info.sqeType = 1;
    EXPECT_TRUE(mon.IsNeedRefreshMonitorData(info, 0x5678, 10, 1));
}

TEST_F(StreamTaskMonitorTest, IsNeedRefreshMonitorDataTrueWhenSqHeadChanged)
{
    auto& mon = StreamTaskMonitor::GetInstance();
    MonitorTaskInfo info{};
    info.sqeId = 0x1234;
    info.sqHead = 10;
    info.sqeType = 1;
    EXPECT_TRUE(mon.IsNeedRefreshMonitorData(info, 0x1234, 11, 1));
}

TEST_F(StreamTaskMonitorTest, IsNeedRefreshMonitorDataFalseWhenAllSame)
{
    auto& mon = StreamTaskMonitor::GetInstance();
    MonitorTaskInfo info{};
    info.sqeId = 0x1234;
    info.sqHead = 10;
    info.sqeType = 1;
    EXPECT_FALSE(mon.IsNeedRefreshMonitorData(info, 0x1234, 10, 1));
}

TEST_F(StreamTaskMonitorTest, IsNeedRefreshMonitorDataTrueWhenIntraCardNotifyWait)
{
    // IsNeedRefreshMonitorData 仅比较 sqeId/sqHead/sqeType 字段，不再对 intraCard notify_wait 特殊处理
    // sqeType 从 1 变为 NOTIFY_WAIT(5)，字段不同 → 返回 true（需刷新基线）
    auto& mon = StreamTaskMonitor::GetInstance();
    MonitorTaskInfo info{};
    info.sqeId = 0x1234;
    info.sqHead = 10;
    info.sqeType = 1;
    constexpr u8 NOTIFY_WAIT_TYPE = static_cast<u8>(Hccl::TaskParamTypeVal::TASK_NOTIFY_WAIT);
    EXPECT_TRUE(mon.IsNeedRefreshMonitorData(info, 0x1234, 10, NOTIFY_WAIT_TYPE));
}

/* MonitorStream/MonitorAllComms/Call 依赖驱动 API（QuerySqStatus）与硬件 SQ 队列，
 * 需对 QuerySqStatus、RtsqBase::GetSqeHeaderFieldsBySqIdx 及 StreamLite/CollCommAicpu 打桩方可驱动，
 * 当前 UT 未打桩，故不对 MonitorStream 实际执行路径做端到端覆盖。
 * 上方用例仅验证 StreamTaskMonitor 可直接测试的判定逻辑（阈值开关、编码、字段比较、卡内 notify wait 判定）。
 */

/* ======================= EschedEventListener lifecycle UT =================== */
/* EschedEventListener 生命周期用例已拆分至 ut_esched_listener.cc：
 * host 侧 hcomm_exception_host.h 与 device 侧 hcomm_exception.h 的
 * HcommExceptionInfo 为同名异类型，禁止同编译单元（本文件含 device 侧头）。 */

/* ================ HcommEschedNotifyHost 直调 UT ========================= */
/* 测试理由：载荷组装逻辑（event_summary 字段填充 + 降级分支）在调用点 UT 中全被
 * MOCKER 掩盖，函数体零覆盖；直调验证字段正确性与降级分支。
 * 降级分支共 6 条，本组覆盖其中 4 条：hostPid 查询失败、hostPid 为 0、halGetHostID 调用失败、
 * SubmitEventEx 投递失败。另外 2 条（halEschedSubmitEventEx 符号为空、halGetHostID 符号为空）在 UT 中
 * 不可达：两个弱符号都解析到 llt 桩（llt_hccl_stub.cc）的强定义，地址不为空。
 * halEschedSubmitEventEx 为 exception_handle.cc 自声明弱符号（SDK 不交付），UT 中解析到 llt 桩
 * （llt_hccl_stub.cc）的空实现；此处以 MOCKER + invoke 覆盖该桩，使提交路径可控（成功/失败由
 * g_submitEventExResult 控制），并由 TearDown 的 GlobalMockObject::verify() 回收，不影响其他 fixture。 */

static drvError_t g_submitEventExResult = DRV_ERROR_NONE;
static unsigned int g_submitEventExDevId = 0;
static unsigned int g_submitEventExHostId = 0;
static struct event_summary g_submitEventExEvent {};

/* 与 exception_handle.cc 的自声明弱符号及 llt 桩签名一致，供 MOCKER 取址 */
extern "C" drvError_t halEschedSubmitEventEx(unsigned int devId, unsigned int hostId, struct event_summary* event);

static drvError_t StubSubmitEventEx(unsigned int devId, unsigned int hostId, struct event_summary* event)
{
    g_submitEventExDevId = devId;
    g_submitEventExHostId = hostId;
    if (event != nullptr) {
        g_submitEventExEvent = *event;
    }
    return g_submitEventExResult;
}

static void ResetSubmitEventExStub()
{
    g_submitEventExResult = DRV_ERROR_NONE;
    g_submitEventExDevId = 0;
    g_submitEventExHostId = 0;
    g_submitEventExEvent = {};
}

class HcommNotifyHostTest : public testing::Test {
protected:
    /* outBound 约束面向引用出参，hostPid/halGetHostID 的宿主参数均为指针，改用 invoke 桩解引用写值 */
    static unsigned int g_queryHostPidValue;
    static HcclResult g_queryHostPidRet;
    static uint32_t g_getHostIdValue;
    static drvError_t g_getHostIdRet;

    static HcclResult
    StubQueryHostPid(int pid, unsigned int* chipId, unsigned int* vfid, unsigned int* hostPid, unsigned int* cpType)
    {
        (void)pid;
        (void)chipId;
        (void)vfid;
        (void)cpType;
        if (hostPid != nullptr) {
            *hostPid = g_queryHostPidValue;
        }
        return g_queryHostPidRet;
    }

    static drvError_t StubGetHostID(uint32_t* hostId)
    {
        if (hostId != nullptr) {
            *hostId = g_getHostIdValue;
        }
        return g_getHostIdRet;
    }

    void SetUp() override
    {
        ResetSubmitEventExStub();
        g_queryHostPidValue = 100;
        g_queryHostPidRet = HCCL_SUCCESS;
        g_getHostIdValue = 7;
        g_getHostIdRet = DRV_ERROR_NONE;
        MOCKER(HrtHalDrvQueryProcessHostPid)
            .stubs()
            .with(any(), any(), any(), any(), any())
            .will(invoke(StubQueryHostPid));
        MOCKER(halGetHostID).stubs().with(any()).will(invoke(StubGetHostID));
        MOCKER(halEschedSubmitEventEx).stubs().with(any(), any(), any()).will(invoke(StubSubmitEventEx));
    }

    void TearDown() override
    {
        GlobalMockObject::verify();
        ResetSubmitEventExStub(); /* 不让失败返回值残留到其他用例 */
    }

    static HcommEschedExceptionMsg MakeMsg()
    {
        HcommEschedExceptionMsg msg = {};
        msg.thread = 0x12000000ULL;
        msg.taskId = 7;
        msg.retCode = 3;
        msg.deviceId = 1;
        return msg;
    }
};

unsigned int HcommNotifyHostTest::g_queryHostPidValue = 100;
HcclResult HcommNotifyHostTest::g_queryHostPidRet = HCCL_SUCCESS;
uint32_t HcommNotifyHostTest::g_getHostIdValue = 7;
drvError_t HcommNotifyHostTest::g_getHostIdRet = DRV_ERROR_NONE;

TEST_F(HcommNotifyHostTest, NullMsgReturnsError)
{
    /* msg=nullptr 在任何 HAL 状态下都在首行 CHK_PTR_NULL 拦截 */
    EXPECT_NE(HcommEschedNotifyHost(0, 0, nullptr), HCCL_SUCCESS);
}

TEST_F(HcommNotifyHostTest, QueryPidFailsReturnsDrvError)
{
    /* hostPid 查询失败（对应宿主进程未注册等场景）：返回 HCCL_E_DRV */
    g_queryHostPidRet = HCCL_E_INTERNAL;
    auto msg = MakeMsg();
    EXPECT_EQ(HcommEschedNotifyHost(0, HCOMM_ESCHED_SUB_EVENT_EXCEPTION, &msg), HCCL_E_DRV);
}

TEST_F(HcommNotifyHostTest, HostPidZeroSkipsNotify)
{
    /* hostPid==0（host 侧业务进程不可寻址）：降级跳过，返回 NOT_SUPPORT */
    g_queryHostPidValue = 0;
    auto msg = MakeMsg();
    EXPECT_EQ(HcommEschedNotifyHost(0, HCOMM_ESCHED_SUB_EVENT_EXCEPTION, &msg), HCCL_E_NOT_SUPPORT);
}

TEST_F(HcommNotifyHostTest, GetHostIdFailsReturnsInternal)
{
    /* halGetHostID 失败：返回 HCCL_E_INTERNAL，不触发投递 */
    g_getHostIdRet = DRV_ERROR_INVALID_VALUE;
    auto msg = MakeMsg();
    EXPECT_EQ(HcommEschedNotifyHost(0, HCOMM_ESCHED_SUB_EVENT_EXCEPTION, &msg), HCCL_E_INTERNAL);
}

TEST_F(HcommNotifyHostTest, SubmitFailsReturnsDrvError)
{
    /* SubmitEventEx 投递失败：返回 HCCL_E_DRV */
    g_submitEventExResult = DRV_ERROR_INVALID_VALUE;
    auto msg = MakeMsg();
    EXPECT_EQ(HcommEschedNotifyHost(2, HCOMM_ESCHED_SUB_EVENT_EXCEPTION, &msg), HCCL_E_DRV);
}

TEST_F(HcommNotifyHostTest, SuccessSubmitsEventWithContractFields)
{
    /* 成功路径：event_summary 契约字段（pid/组号/事件号/子事件/载荷）逐项校验 */
    auto msg = MakeMsg();
    EXPECT_EQ(HcommEschedNotifyHost(2, HCOMM_ESCHED_SUB_EVENT_EXCEPTION, &msg), HCCL_SUCCESS);

    EXPECT_EQ(g_submitEventExDevId, 2U);
    EXPECT_EQ(g_submitEventExHostId, 7U);
    EXPECT_EQ(g_submitEventExEvent.pid, 100U);                          /* host 业务进程 pid，事件按此路由 */
    EXPECT_EQ(g_submitEventExEvent.grp_id, HCOMM_ESCHED_HOST_GROUP_ID); /* 与 host CreateGrp 组号一致 */
    EXPECT_EQ(g_submitEventExEvent.event_id, HCOMM_ESCHED_EVENT_ID);
    EXPECT_EQ(g_submitEventExEvent.subevent_id, HCOMM_ESCHED_SUB_EVENT_EXCEPTION);
    EXPECT_EQ(g_submitEventExEvent.msg_len, sizeof(HcommEschedExceptionMsg));
    EXPECT_EQ(g_submitEventExEvent.msg, ReinterpretAs<char_t*>(&msg)); /* 载荷原样透传 */
}
