/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gtest/gtest.h"
#include "mockcpp/mokc.h"
#include <mockcpp/mockcpp.hpp>
#include <vector>

#include "coll_comm_aicpu.h"
#include "coll_comm_aicpu_mgr.h"
#include "rtsq_poll/aicpu/coll_rtsq_poll_completion_daemon.h"
#include "stream_task_monitor.h"
#include "stream_lite.h"
#include "ns_recovery/aicpu/ns_recovery_lite.h"
// Resume 用例构造 device 侧打包数据与反序列化结果用
#include "aicpu_res_package_helper.h"
#include "binary_stream.h"
#include "aicpu/device/aicpu_channel_process.h"
#include "endpoint_pair/channel/ub_unique_id_pub.h"
#include "adapter_hal_pub.h"
// Resume 用例 mock HcommThreadReset
#include "comm_engine/thread/device/device_thread_pub.h"

#define private public
using namespace hccl;

namespace {
// 重置桩记录：非捕获 lambda 只能经文件级变量传递桩参数
std::vector<ThreadHandle> g_resetHandles;

// Resume 快恢句柄表用例的公共构造：挂起态 comm + 两个预分配实体（地址作为快恢句柄登记）+ 空链路 commParam。
// Resume 只遍历快恢句柄表调用 HcommThreadReset，不读 threads_，故不登记线程句柄。
struct ResumeHandleSetup {
    HcommThreadEntity handleStorage[2]{};
    CollCommAicpu coll;
    HcclChannelUrmaRes commParam{};
    ChannelHandle channelList[1] = {0};
    u8 uniqueIdAddr[1] = {0};
    u32 channelSizeAddr[1] = {0};

    ResumeHandleSetup()
    {
        coll.nsRecoveryLitePtr_ = std::make_shared<NsRecoveryLite>();
        coll.commEngineResMgr_ = std::make_unique<CommEngineResAicpuMgr>(coll.dfx_, [](bool) {
            return HCCL_SUCCESS;
        });
        coll.SetCommmStatus(HcclCommStatus::HCCL_COMM_STATUS_SUSPENDING);

        ThreadHandle handleList[]
            = {reinterpret_cast<ThreadHandle>(&handleStorage[0]), reinterpret_cast<ThreadHandle>(&handleStorage[1])};
        coll.commEngineResMgr_->threadMgr_->resumeThreads_.assign(handleList, handleList + 2);

        commParam.channelList = channelList;
        commParam.uniqueIdAddr = uniqueIdAddr;
        commParam.channelSizeAddr = channelSizeAddr;
    }
};
} // namespace

class CollCommAicpuTest : public testing::Test {
protected:
    static void SetUpTestCase() {}
    static void TearDownTestCase() {}
    void SetUp() override {}
    void TearDown() override { GlobalMockObject::verify(); }
};

TEST_F(CollCommAicpuTest, Ut_DefaultStatus_IsInvalid_And_SetGet_Works)
{
    CollCommAicpu coll;
    EXPECT_EQ(coll.GetCommmStatus(), HcclCommStatus::HCCL_COMM_STATUS_INVALID);

    coll.SetCommmStatus(HcclCommStatus::HCCL_COMM_STATUS_READY);
    EXPECT_EQ(coll.GetCommmStatus(), HcclCommStatus::HCCL_COMM_STATUS_READY);
}

TEST_F(CollCommAicpuTest, Ut_GetNsRecoveryLitePtr_DefaultNull_And_Settable)
{
    CollCommAicpu coll;
    EXPECT_EQ(coll.GetNsRecoveryLitePtr(), nullptr);

    auto nsPtr = std::make_shared<NsRecoveryLite>();
    coll.nsRecoveryLitePtr_ = nsPtr;
    EXPECT_NE(coll.GetNsRecoveryLitePtr(), nullptr);
}

TEST_F(CollCommAicpuTest, Ut_Resume_When_EmptyList_Expect_Success_And_ResetsNsRecoveryFlags)
{
    CollCommAicpu coll;

    // 初始化 nsRecovery 使其可调用 Resume，并使能 Resume 中的 OpRetry 状态清理
    coll.nsRecoveryLitePtr_ = std::make_shared<NsRecoveryLite>();
    coll.commRetryEnable_ = true;
    ASSERT_TRUE(coll.opRetryLite_.TryMarkRetrying());
    // 初始化 commEngineResMgr_，避免 GetCommEngineResMgr()->GetAllThreadHandle() 解引用 nullptr
    coll.commEngineResMgr_ = std::make_unique<CommEngineResAicpuMgr>(coll.dfx_, [](bool) {
        return HCCL_SUCCESS;
    });
    coll.SetCommmStatus(HcclCommStatus::HCCL_COMM_STATUS_SUSPENDING);

    // ResumeChannels 首句校验三个指针非空；listNum 保持 0 表示不遍历任何 channel
    ChannelHandle channelList[1] = {0};
    u8 uniqueIdAddr[1] = {0};
    u32 channelSizeAddr[1] = {0};
    HcclChannelUrmaRes commParam{};
    commParam.channelList = channelList;
    commParam.uniqueIdAddr = uniqueIdAddr;
    commParam.channelSizeAddr = channelSizeAddr;

    auto ret = coll.Resume(&commParam);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(coll.GetCommmStatus(), HcclCommStatus::HCCL_COMM_STATUS_READY);
    EXPECT_FALSE(coll.GetNsRecoveryLitePtr()->IsNeedClean());
    EXPECT_EQ(coll.opRetryLite_.GetRetryFlag(), FLAG_NO_RETRY);

    // null 入参由 ResumeChannels 前的 CHK_PTR_NULL 拦截
    EXPECT_NE(coll.Resume(nullptr), HCCL_SUCCESS);
}

// Resume — 快恢句柄重置失败（设备未就绪等）：首个失败即停止并上抛错误，comm 状态保持 SUSPENDING。
// 清账→RTSQ 对齐→Fill 的内部顺序由 base_comm 设备侧用例（test_thread_device_api）覆盖。
TEST_F(CollCommAicpuTest, Ut_Resume_When_HandleResetFail_Expect_ErrorAndStaySuspended)
{
    ResumeHandleSetup fx;
    g_resetHandles.clear();
    MOCKER(HcommThreadReset).stubs().will(invoke(+[](ThreadHandle handle) -> HcommResult {
        g_resetHandles.push_back(handle);
        return HCOMM_E_NOT_FOUND;
    }));

    EXPECT_EQ(fx.coll.Resume(&fx.commParam), static_cast<HcclResult>(HCOMM_E_NOT_FOUND));
    EXPECT_EQ(g_resetHandles, (std::vector<ThreadHandle>{reinterpret_cast<ThreadHandle>(&fx.handleStorage[0])}));
    EXPECT_EQ(fx.coll.GetCommmStatus(), HcclCommStatus::HCCL_COMM_STATUS_SUSPENDING);
}

// Resume — 快恢句柄重置成功：逐个句柄委托 HcommThreadReset，全部成功后 comm 翻 READY
TEST_F(CollCommAicpuTest, Ut_Resume_When_HandleResetSucceeds_Expect_ResumeSuccessAndReady)
{
    ResumeHandleSetup fx;
    g_resetHandles.clear();
    MOCKER(HcommThreadReset).stubs().will(invoke(+[](ThreadHandle handle) -> HcommResult {
        g_resetHandles.push_back(handle);
        return HCOMM_SUCCESS;
    }));

    EXPECT_EQ(fx.coll.Resume(&fx.commParam), HCCL_SUCCESS);
    EXPECT_EQ(
        g_resetHandles, (std::vector<ThreadHandle>{
                            reinterpret_cast<ThreadHandle>(&fx.handleStorage[0]),
                            reinterpret_cast<ThreadHandle>(&fx.handleStorage[1])}));
    EXPECT_EQ(fx.coll.GetCommmStatus(), HcclCommStatus::HCCL_COMM_STATUS_READY);
}

// Resume — channelList 为空句柄时被 ResumeChannels 的空指针校验拦截
TEST_F(CollCommAicpuTest, Ut_Resume_When_ChannelListNull_Return_Error)
{
    CollCommAicpu coll;
    coll.nsRecoveryLitePtr_ = std::make_shared<NsRecoveryLite>();

    HcclChannelUrmaRes commParam{};
    commParam.channelList = nullptr;
    commParam.listNum = 1;

    EXPECT_NE(coll.Resume(&commParam), HCCL_SUCCESS);
}

// Resume — uniqueIdAddr / channelSizeAddr 为空同样在遍历前被拦下
TEST_F(CollCommAicpuTest, Ut_Resume_When_ResAddrNull_Return_Error)
{
    CollCommAicpu coll;
    coll.nsRecoveryLitePtr_ = std::make_shared<NsRecoveryLite>();

    ChannelHandle channelList[1] = {0};
    u8 uniqueIdAddr[1] = {0};
    u32 channelSizeAddr[1] = {0};

    HcclChannelUrmaRes commParam{};
    commParam.channelList = channelList;
    commParam.listNum = 1;

    commParam.uniqueIdAddr = nullptr;
    commParam.channelSizeAddr = channelSizeAddr;
    EXPECT_NE(coll.Resume(&commParam), HCCL_SUCCESS);

    commParam.uniqueIdAddr = uniqueIdAddr;
    commParam.channelSizeAddr = nullptr;
    EXPECT_NE(coll.Resume(&commParam), HCCL_SUCCESS);
}

// Resume — channelList 中的句柄无法解析（0）时明确报错，不静默成功
// 句柄合法性由 UnwrapChannelHandle 判定
TEST_F(CollCommAicpuTest, Ut_Resume_When_ChannelHandleUnresolvable_Return_Error)
{
    CollCommAicpu coll;
    coll.nsRecoveryLitePtr_ = std::make_shared<NsRecoveryLite>();

    // 本 UT 链接里 AicpuResPackageHelper::ParsePackedData 被打桩成空实现
    // （见 test/ut/stub/llt_next_orion_stub.cc），按真实职责注入只含 STREAM 模块的解析结果，
    // 使流程能越过反序列化落到 UnwrapChannelHandle 的句柄校验上
    Hccl::BinaryStream innerStream;
    std::vector<char> transpUniqueId(64, 0);
    innerStream << transpUniqueId;
    const std::string innerBytes = innerStream.GetString();
    std::vector<Hccl::ModuleData> parsed(Hccl::AicpuResMgrType::STREAM + 1);
    parsed[Hccl::AicpuResMgrType::STREAM].data.assign(innerBytes.begin(), innerBytes.end());

    MOCKER_CPP(&Hccl::AicpuResPackageHelper::ParsePackedData).stubs().with(mockcpp::any()).will(returnValue(parsed));

    u32 blobSize = 64;
    u8 blob[64] = {0};
    ChannelHandle channelList[1] = {0};
    HcclChannelUrmaRes commParam{};
    commParam.channelList = channelList;
    commParam.listNum = 1;
    commParam.uniqueIdAddr = blob;
    commParam.channelSizeAddr = &blobSize;

    EXPECT_NE(coll.Resume(&commParam), HCCL_SUCCESS);
}

TEST_F(CollCommAicpuTest, Ut_CheckIndOpExecStatus_Return_HCCL_E_SUSPENDING)
{
    CollCommAicpu coll;
    MOCKER_CPP(&OpRetryLite::OpRetryGetCmd).stubs().will(returnValue(HCCL_SUCCESS));
    coll.SetCommmStatus(HcclCommStatus::HCCL_COMM_STATUS_SUSPENDING);
    auto ret = coll.CheckIndOpExecStatus(0);
    EXPECT_EQ(ret, HCCL_E_SUSPENDING);
}

TEST_F(CollCommAicpuTest, Ut_InitIndopEnv_Expect_Success)
{
    CommAicpuParam param{};
    param.commConfig.taskExceptionEnable = true;
    param.commConfig.notifyWaitTimeout = 1836;
    param.commConfig.plfDebugConfig = 0;
    CollCommAicpuMgr::GetInstance().InitIndopEnv(&param);
}

TEST_F(CollCommAicpuTest, Ut_GetCommEngineResMgr_NotNull_After_Init)
{
    CollCommAicpu coll;
    // 通过 InitAicpuIndOp 初始化后 GetCommEngineResMgr 应非空
    CommAicpuParam param{};
    strncpy(param.hcomId, "test_group", HCOMID_MAX_SIZE - 1);

    // Mock 必要的底层调用
    MOCKER_CPP(hrtSetWorkModeAicpu).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(hrtSetlocalDevice).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(hrtSetlocalDeviceType).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(hrtDrvGetLocalDevIDByHostDevID).stubs().will(returnValue(HCCL_SUCCESS));

    auto ret = coll.InitAicpuIndOp(&param);
    if (ret == HCCL_SUCCESS) {
        EXPECT_NE(coll.GetCommEngineResMgr(), nullptr);
    }
}

TEST_F(CollCommAicpuTest, Ut_GetTopoInfo_DefaultInit)
{
    CollCommAicpu coll;
    const HcclTopoInfo& topo = coll.GetTopoInfo();
    EXPECT_EQ(topo.userRank, 0u);
    EXPECT_EQ(topo.userRankSize, 0u);
}

TEST_F(CollCommAicpuTest, Ut_GetIdentifier_EmptyByDefault)
{
    CollCommAicpu coll;
    EXPECT_EQ(coll.GetIdentifier(), "");
}

TEST_F(CollCommAicpuTest, Ut_IsErrorReported_DefaultFalse_And_SetGet_Works)
{
    CollCommAicpu coll;
    EXPECT_FALSE(coll.IsErrorReported());
    coll.SetErrorReported(true);
    EXPECT_TRUE(coll.IsErrorReported());
}

TEST_F(CollCommAicpuTest, Ut_UpdateIndex_Increments)
{
    CollCommAicpu coll;
    u32 idx1 = coll.UpdateIndex();
    u32 idx2 = coll.UpdateIndex();
    EXPECT_GT(idx2, idx1);
}

TEST_F(CollCommAicpuTest, Ut_GetDevId_DefaultZero)
{
    CollCommAicpu coll;
    EXPECT_EQ(coll.GetDevId(), 0u);
}

TEST_F(CollCommAicpuTest, Ut_CheckIndOpExecStatus_ReturnError_When_InvalidStatus)
{
    CollCommAicpu coll;
    MOCKER_CPP(&OpRetryLite::OpRetryGetCmd).stubs().will(returnValue(HCCL_SUCCESS));
    coll.SetCommmStatus(HcclCommStatus::HCCL_COMM_STATUS_INVALID);
    auto ret = coll.CheckIndOpExecStatus(0);
    EXPECT_NE(ret, HCCL_SUCCESS);
}

// 910B legacy 通信域管理
TEST_F(CollCommAicpuTest, Ut_GetLegacy910CollComm_DefaultNull)
{
    CollCommAicpu coll;
    EXPECT_EQ(coll.GetLegacy910CollComm(), nullptr);
}

TEST_F(CollCommAicpuTest, Ut_IsLegacy910CollCommBusy_DefaultFalse)
{
    CollCommAicpu coll;
    EXPECT_FALSE(coll.IsLegacy910CollCommBusy());
}

TEST_F(CollCommAicpuTest, Ut_SetLegacy910CollCommBusy_Works)
{
    CollCommAicpu coll;
    coll.SetLegacy910CollCommBusy(true);
    EXPECT_TRUE(coll.IsLegacy910CollCommBusy());
    coll.SetLegacy910CollCommBusy(false);
    EXPECT_FALSE(coll.IsLegacy910CollCommBusy());
}

// FindCommByGroupOutStatus：查找与状态拷贝在共享锁内完成，与 DestroyComm 写锁互斥
class CollCommAicpuMgrStatusTest : public testing::Test {
protected:
    void SetUp() override {}
    void TearDown() override
    {
        // 单例注册表跨用例存活，仅清理本组用例注册的条目
        std::unique_lock<std::shared_mutex> lock(CollCommAicpuMgr::GetInstance().GetMutex());
        for (const auto& group : registeredGroups_) {
            CollCommAicpuMgr::GetInstance().commMap_.erase(group);
        }
        GlobalMockObject::verify();
    }

    void RegisterComm(const std::string& group, HcclCommStatus status)
    {
        auto& entry = CollCommAicpuMgr::GetInstance().commMap_[group];
        entry.comm = std::make_unique<CollCommAicpu>();
        entry.comm->SetCommmStatus(status);
        registeredGroups_.push_back(group);
    }

private:
    std::vector<std::string> registeredGroups_;
};

TEST_F(CollCommAicpuMgrStatusTest, Ut_FindCommByGroupOutStatus_When_CommRegistered_Expect_SnapshotStatus)
{
    RegisterComm("ut_status_grp", HcclCommStatus::HCCL_COMM_STATUS_READY);

    HcclCommStatus status = HcclCommStatus::HCCL_COMM_STATUS_INVALID;
    EXPECT_TRUE(CollCommAicpuMgr::GetInstance().FindCommByGroupOutStatus("ut_status_grp", status));
    EXPECT_EQ(status, HcclCommStatus::HCCL_COMM_STATUS_READY);
}

TEST_F(CollCommAicpuMgrStatusTest, Ut_FindCommByGroupOutStatus_When_CommAbsent_Expect_False)
{
    HcclCommStatus status = HcclCommStatus::HCCL_COMM_STATUS_READY;
    EXPECT_FALSE(CollCommAicpuMgr::GetInstance().FindCommByGroupOutStatus("ut_absent_grp", status));
}

TEST_F(CollCommAicpuTest, Ut_Resume_When_PiCiAddrElementNull_Expect_SkipBindingAndSuccess)
{
    Hccl::BinaryStream inner;
    inner << static_cast<u32>(Hccl::TransportType::UB);
    inner << static_cast<u32>(0);
    inner << static_cast<u32>(0);
    inner << static_cast<u32>(0);
    inner << static_cast<u32>(0);
    inner << UB_UNIQUE_ID_EXT_MAGIC_WORD;
    inner << UB_UNIQUE_ID_EXT_VERSION;
    inner << static_cast<u64>(0);
    inner << std::vector<char>();
    inner << std::vector<char>();
    inner << std::vector<char>();
    inner << std::vector<char>();
    inner << std::vector<char>();
    inner << std::vector<char>();
    std::vector<char> transpUniqueId;
    inner.Dump(transpUniqueId);

    Hccl::BinaryStream outer;
    outer << transpUniqueId;
    std::vector<char> blob;
    outer.Dump(blob);

    std::vector<Hccl::ModuleData> modules(Hccl::AicpuResMgrType::STREAM + 1U);
    modules[Hccl::AicpuResMgrType::STREAM].data = blob;
    MOCKER_CPP(&Hccl::AicpuResPackageHelper::ParsePackedData).stubs().with(mockcpp::any()).will(returnValue(modules));

    u32 blobSize = static_cast<u32>(blob.size());
    ChannelHandle handle = 0ULL;
    HcclChannelUrmaRes initParam{};
    initParam.listNum = 1U;
    initParam.channelList = static_cast<void*>(&handle);
    initParam.uniqueIdAddr = static_cast<void*>(blob.data());
    initParam.channelSizeAddr = static_cast<void*>(&blobSize);
    struct ChannelGuard {
        ChannelHandle& h;
        HcclResult ret{HCCL_SUCCESS};
        ~ChannelGuard() { DestroyNow(); }
        void DestroyNow()
        {
            if (h != 0ULL) {
                HcclChannelUrmaRes destroyRes{};
                destroyRes.channelList = static_cast<void*>(&h);
                destroyRes.listNum = 1U;
                ret = AicpuChannelProcess::AicpuChannelDestroy(&destroyRes);
                h = 0ULL;
            }
        }
    } guard{handle};

    ASSERT_EQ(AicpuChannelProcess::InitUrmaChannel(&initParam), HCCL_SUCCESS);
    ASSERT_NE(handle, 0ULL);

    CollCommAicpu coll;
    coll.nsRecoveryLitePtr_ = std::make_shared<NsRecoveryLite>();
    coll.commEngineResMgr_ = std::make_unique<CommEngineResAicpuMgr>(coll.dfx_, [](bool) {
        return HCCL_SUCCESS;
    });
    coll.SetCommmStatus(HcclCommStatus::HCCL_COMM_STATUS_SUSPENDING);

    void* piCiAddrList[1] = {nullptr};
    HcclChannelUrmaRes resumeParam{};
    resumeParam.listNum = 1U;
    resumeParam.channelList = static_cast<void*>(&handle);
    resumeParam.uniqueIdAddr = static_cast<void*>(blob.data());
    resumeParam.channelSizeAddr = static_cast<void*>(&blobSize);
    resumeParam.entityPiCiAddrList = static_cast<void*>(piCiAddrList);

    EXPECT_EQ(coll.Resume(&resumeParam), HCCL_SUCCESS);
    EXPECT_EQ(piCiAddrList[0], nullptr);
    EXPECT_EQ(coll.GetCommmStatus(), HcclCommStatus::HCCL_COMM_STATUS_READY);

    guard.DestroyNow();
    EXPECT_EQ(guard.ret, HCCL_SUCCESS);
}

TEST_F(CollCommAicpuTest, StreamMonitorReleasesReaderWhenResourcesAreMissing)
{
    CollCommAicpu comm;
    comm.commRetryEnable_ = true;
    comm.SetCommmStatus(HCCL_COMM_STATUS_READY);
    auto& retry = comm.GetOpRetryLite();
    auto& monitor = hcomm::StreamTaskMonitor::GetInstance();
    ASSERT_TRUE(retry.TryMarkRetrying());
    EXPECT_EQ(monitor.MonitorComm(&comm), HCCL_SUCCESS);
    EXPECT_EQ(retry.GetRetryFlag(), FLAG_RETRYING);
    ASSERT_TRUE(retry.TryMarkNoNeedRetry());
    EXPECT_EQ(monitor.MonitorComm(&comm), HCCL_E_PTR);
    EXPECT_TRUE(retry.TryMarkRetrying());
}

class BackgroundRetryReaderTest :
    public CollCommAicpuMgrStatusTest,
    public testing::WithParamInterface<BackgroundLiteType> {
protected:
    HcclResult Poll(CollCommAicpu& comm)
    {
        switch (GetParam()) {
            case BACKGROUND_LITE_TYPE_RTSQ_POLL_COMPLETION:
                hcomm::CollRtsqPollCompletionDaemon::GetInstance().Call();
                return HCCL_SUCCESS;
            case BACKGROUND_LITE_TYPE_TASK_EXCEPTION:
                return hcomm::HcclCommTaskExceptionLite::GetInstance().HandleExceptionCqe();
            default:
                return hcomm::StreamTaskMonitor::GetInstance().MonitorComm(&comm);
        }
    }
};

TEST_P(BackgroundRetryReaderTest, DuplicatePollPreservesOwnerAndNextPollClearsError)
{
    RegisterComm("ut_retry_reader", HCCL_COMM_STATUS_READY);
    auto* comm = CollCommAicpuMgr::GetInstance().FindCommByGroup("ut_retry_reader");
    ASSERT_NE(comm, nullptr);
    comm->commRetryEnable_ = true;
    comm->commEngineResMgr_ = std::make_unique<CommEngineResAicpuMgr>(comm->dfx_, [](bool) {
        return HCCL_SUCCESS;
    });
    MOCKER_CPP(&hcomm::HcclCommTaskExceptionLite::HandleDpuTaskexception).stubs().will(returnValue(HCCL_SUCCESS));
    auto& retry = comm->GetOpRetryLite();
    bool acquired = false;
    ASSERT_EQ(retry.AcquireRetryFlag(GetParam(), acquired), HCCL_SUCCESS);
    ASSERT_TRUE(acquired);
    EXPECT_EQ(Poll(*comm), HCCL_SUCCESS);
    EXPECT_EQ(retry.GetRetryFlag(), FLAG_CANNOT_RETRY);
    bool reported = false;
    ASSERT_EQ(retry.IsRetryFlagErrorReported(GetParam(), RETRY_FLAG_OP_TYPE_ACQUIRE, reported), HCCL_SUCCESS);
    EXPECT_TRUE(reported);
    ASSERT_EQ(retry.ReleaseRetryFlag(GetParam()), HCCL_SUCCESS);

    ASSERT_TRUE(retry.TryMarkRetrying());
    EXPECT_EQ(Poll(*comm), HCCL_SUCCESS);
    EXPECT_EQ(retry.GetRetryFlag(), FLAG_RETRYING);
    ASSERT_TRUE(retry.TryMarkNoNeedRetry());
    EXPECT_EQ(Poll(*comm), HCCL_SUCCESS);
    ASSERT_EQ(retry.IsRetryFlagErrorReported(GetParam(), RETRY_FLAG_OP_TYPE_ACQUIRE, reported), HCCL_SUCCESS);
    EXPECT_FALSE(reported);
    EXPECT_TRUE(retry.TryMarkRetrying());
}

TEST_P(BackgroundRetryReaderTest, FailedReleaseIsRecordedForThePollingReader)
{
    RegisterComm("ut_release_error", HCCL_COMM_STATUS_READY);
    auto* comm = CollCommAicpuMgr::GetInstance().FindCommByGroup("ut_release_error");
    ASSERT_NE(comm, nullptr);
    comm->commRetryEnable_ = true;
    comm->commEngineResMgr_ = std::make_unique<CommEngineResAicpuMgr>(comm->dfx_, [](bool) {
        return HCCL_SUCCESS;
    });
    MOCKER_CPP(&hcomm::HcclCommTaskExceptionLite::HandleDpuTaskexception).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&OpRetryLite::ReleaseRetryFlag).expects(once()).will(returnValue(HCCL_E_INTERNAL));
    EXPECT_EQ(Poll(*comm), HCCL_SUCCESS);
    bool reported = false;
    ASSERT_EQ(
        comm->GetOpRetryLite().IsRetryFlagErrorReported(GetParam(), RETRY_FLAG_OP_TYPE_RELEASE, reported),
        HCCL_SUCCESS);
    EXPECT_TRUE(reported);
}

INSTANTIATE_TEST_SUITE_P(
    BackgroundPollers, BackgroundRetryReaderTest,
    testing::Values(
        BACKGROUND_LITE_TYPE_RTSQ_POLL_COMPLETION, BACKGROUND_LITE_TYPE_TASK_EXCEPTION,
        BACKGROUND_LITE_TYPE_STREAM_TASK_MONITOR));

TEST_F(CollCommAicpuTest, RetryCommandStopsSubmissionAndRetainsFlagOnNextCheck)
{
    CollCommAicpu comm;
    comm.commRetryEnable_ = true;
    comm.SetCommmStatus(HCCL_COMM_STATUS_READY);
    comm.GetOpRetryLite().Init(std::make_shared<HDCommunicate>(), std::make_shared<HDCommunicate>());
    MOCKER_CPP(&AicpuOpRetryHdcHandler::GetKfcCommand)
        .stubs()
        .will(invoke(+[](AicpuOpRetryHdcHandler*, hcomm::OpRetryKfcCommand& command) {
            command = hcomm::OpRetryKfcCommand::OPRETRY_STOP_LAUNCH;
            return HCCL_SUCCESS;
        }));
    EXPECT_EQ(comm.CheckIndOpExecStatus(false), HCCL_E_SUSPENDING);
    EXPECT_EQ(comm.GetOpRetryLite().GetRetryFlag(), FLAG_RETRYING);
    EXPECT_EQ(comm.CheckIndOpExecStatus(false), HCCL_E_SUSPENDING);
}

TEST_F(CollCommAicpuTest, UnterminatedDisableCauseIsRejectedBeforeDeviceSetup)
{
    CommAicpuParam param{};
    auto& cause = param.commConfig.commRetryDisableCause;
    ASSERT_EQ(memset_s(cause, sizeof(cause), 'x', sizeof(cause)), EOK);
    CollCommAicpu comm;
    EXPECT_EQ(comm.InitAicpuIndOp(&param), HCCL_E_PARA);
    EXPECT_EQ(comm.GetCommmStatus(), HCCL_COMM_STATUS_INVALID);
}

TEST_F(CollCommAicpuTest, RetryHdcInitializesEachDirectionOnlyOnce)
{
    CommAicpuParam param{};
    param.opRetryControlTransferH2DParams.buffLen = 64;
    param.opRetryStatusTransferD2HParams.buffLen = 128;
    CollCommAicpu comm;
    MOCKER_CPP(&HDCommunicate::InitDevice).expects(exactly(2)).will(returnValue(HCCL_SUCCESS));
    ASSERT_EQ(comm.InitHDCommunicate(&param), HCCL_SUCCESS);
    const auto control = comm.opRetryControlTransferH2D_;
    const auto status = comm.opRetryStatusTransferD2H_;
    ASSERT_NE(control, nullptr);
    ASSERT_NE(status, nullptr);
    EXPECT_NE(control, status);
    ASSERT_EQ(comm.InitHDCommunicate(&param), HCCL_SUCCESS);
    EXPECT_EQ(comm.opRetryControlTransferH2D_, control);
    EXPECT_EQ(comm.opRetryStatusTransferD2H_, status);
}

TEST_F(CollCommAicpuMgrStatusTest, RtsqPollSkipsMissingStreamsAndReleasesRetryReader)
{
    RegisterComm("ut_rtsq_lookup", HCCL_COMM_STATUS_READY);
    auto* comm = CollCommAicpuMgr::GetInstance().FindCommByGroup("ut_rtsq_lookup");
    ASSERT_NE(comm, nullptr);
    comm->commRetryEnable_ = true;
    comm->commEngineResMgr_ = std::make_unique<CommEngineResAicpuMgr>(comm->dfx_, [](bool) {
        return HCCL_SUCCESS;
    });
    auto& threads = comm->commEngineResMgr_->threadMgr_->threads_;
    Hccl::StreamLite validStream(0, 0, 0, 0);
    const auto valid = reinterpret_cast<ThreadHandle>(&validStream);
    threads = {0, 1, 2, valid};
    MOCKER(HcommThreadGetStreamLite)
        .expects(exactly(3))
        .will(invoke(+[](ThreadHandle handle, void** stream) -> HcommResult {
            *stream = handle > 2 ? reinterpret_cast<void*>(handle) : nullptr;
            return handle == 1 ? HCOMM_E_NOT_FOUND : HCOMM_SUCCESS;
        }));
    hcomm::CollRtsqPollCompletionDaemon::GetInstance().Call();
    threads.clear();
    EXPECT_TRUE(comm->GetOpRetryLite().TryMarkRetrying());
}

TEST_F(CollCommAicpuMgrStatusTest, TaskExceptionReaderReleasesFlagAfterCqReadOrProcessingFailure)
{
    RegisterComm("ut_cq_errors", HCCL_COMM_STATUS_READY);
    auto* comm = CollCommAicpuMgr::GetInstance().FindCommByGroup("ut_cq_errors");
    ASSERT_NE(comm, nullptr);
    comm->commRetryEnable_ = true;
    comm->commEngineResMgr_ = std::make_unique<CommEngineResAicpuMgr>(comm->dfx_, [](bool) {
        return HCCL_SUCCESS;
    });
    Hccl::StreamLite stream(0, 0, 0, 0);
    auto& threads = comm->commEngineResMgr_->threadMgr_->threads_;
    threads.push_back(reinterpret_cast<ThreadHandle>(&stream));
    MOCKER(HcommThreadGetStreamLite).stubs().will(invoke(+[](ThreadHandle handle, void** out) -> HcommResult {
        *out = reinterpret_cast<void*>(handle);
        return HCOMM_SUCCESS;
    }));
    using Handler = hcomm::HcclCommTaskExceptionLite;
    MOCKER_CPP(&Handler::HandleDpuTaskexception).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&Handler::GetThreadCqe)
        .expects(exactly(2))
        .will(returnValue(HCCL_E_RUNTIME))
        .then(invoke(+[](Handler*, ThreadHandle, rtLogicCqReport_t& report, dfx::CqeStatus& status) {
            report = {};
            status = dfx::CqeStatus::kCqeException;
            return HCCL_SUCCESS;
        }));
    MOCKER(HcommThreadSetStatus).expects(once()).will(returnValue(static_cast<HcommResult>(HCOMM_E_PARA)));
    MOCKER_CPP(&Handler::ProcessCqe).expects(once()).will(returnValue(HCCL_E_INTERNAL));
    auto& retry = comm->GetOpRetryLite();
    for (auto expected : {HCCL_E_RUNTIME, HCCL_E_INTERNAL}) {
        EXPECT_EQ(Handler::GetInstance().HandleExceptionCqe(), expected);
        EXPECT_TRUE(retry.TryMarkRetrying());
        EXPECT_TRUE(retry.TryMarkNoNeedRetry());
    }
    threads.clear();
}
