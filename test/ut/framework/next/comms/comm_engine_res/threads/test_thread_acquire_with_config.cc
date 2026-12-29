/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../../../hccl_api_base_test.h"
#include "hccl/hccl_res.h"
#include "hcomm_res_defs.h"
#include "comm_engine/aicpu_launch_manager_pub.h"
#include "comm_engine/thread/thread_pub.h"
#include "comm_engine/thread/dfx/thread_dfx_pub.h"
#include "aicpu_thread_launch_mgr.h"
#include "llt_hccl_stub_rank_graph.h"
#include "launch_aicpu.h"
#include "coll_comm_profiling.h"

#define private public
#define protected public
#include "coll_comm.h"
#include "comm_engine_res_manager.h"
#include "cpu_thread.h"
#undef protected
#undef private

class TestHcclThreadAcquireWithConfig : public BaseInit {
public:
    void SetUp() override
    {
        BaseInit::SetUp();
        unsetenv("HCCL_DFS_CONFIG");
    }
    void TearDown() override
    {
        BaseInit::TearDown();
        GlobalMockObject::verify();
    }

    void InitValidConfig(ThreadConfig* config, uint32_t num) { (void)ThreadConfigInit(config, num); }

    std::shared_ptr<hccl::hcclComm> CreateV2Comm()
    {
        void* commV2 = (void*)0x2000;
        RankGraphStub rankGraphStub;
        std::shared_ptr<Hccl::RankGraph> rankGraphV2 = rankGraphStub.Create2PGraph();
        u32 rank = 1;
        HcclMem cclBuffer;
        cclBuffer.size = 1;
        cclBuffer.type = HcclMemType::HCCL_MEM_TYPE_HOST;
        cclBuffer.addr = (void*)0x1000;
        char commName[Hccl::ROOTINFO_IDENTIFIER_MAX_LENGTH] = {};
        auto hcclCommPtr = make_shared<hccl::hcclComm>(1, 1, commName);
        HcclCommConfig config;
        UtInitHcclCommConfig(config);
        config.hcclOpExpansionMode = 1;
        config.hcclRdmaTrafficClass = 0xFFFFFFFF;
        config.hcclRdmaServiceLevel = 0xFFFFFFFF;
        HcclResult ret = hcclCommPtr->InitCollComm(commV2, rankGraphV2.get(), rank, cclBuffer, commName, &config);
        EXPECT_EQ(ret, 0);
        return hcclCommPtr;
    }
};

TEST_F(TestHcclThreadAcquireWithConfig, Ut_When_PtrNull_Expect_HCCL_E_PTR)
{
    ThreadConfig config;
    InitValidConfig(&config, 1);
    ThreadHandle thread;

    HcclResult ret = HcclThreadAcquireWithConfig(nullptr, COMM_ENGINE_CPU, 1, THREAD_TYPE_TS, &config, &thread);
    EXPECT_EQ(ret, HCCL_E_PTR);

    MOCKER(hrtGetDeviceType).stubs().with(outBound(DevType::DEV_TYPE_950)).will(returnValue(HCCL_SUCCESS));
    bool isDeviceSide{false};
    MOCKER(GetRunSideIsDevice).stubs().with(outBound(isDeviceSide)).will(returnValue(HCCL_SUCCESS));
    char commName[Hccl::ROOTINFO_IDENTIFIER_MAX_LENGTH] = {};
    auto hcclCommPtr = make_shared<hccl::hcclComm>(1, 1, commName);
    void* comm = static_cast<HcclComm>(hcclCommPtr.get());

    ret = HcclThreadAcquireWithConfig(comm, COMM_ENGINE_CPU, 1, THREAD_TYPE_TS, &config, nullptr);
    EXPECT_EQ(ret, HCCL_E_PTR);

    ret = HcclThreadAcquireWithConfig(comm, COMM_ENGINE_CPU, 1, THREAD_TYPE_TS, nullptr, &thread);
    EXPECT_EQ(ret, HCCL_E_PTR);
}

TEST_F(TestHcclThreadAcquireWithConfig, Ut_When_TypeInvalid_Expect_HCCL_E_PARA)
{
    MOCKER(hrtGetDeviceType).stubs().with(outBound(DevType::DEV_TYPE_950)).will(returnValue(HCCL_SUCCESS));
    bool isDeviceSide{false};
    MOCKER(GetRunSideIsDevice).stubs().with(outBound(isDeviceSide)).will(returnValue(HCCL_SUCCESS));

    char commName[Hccl::ROOTINFO_IDENTIFIER_MAX_LENGTH] = {};
    auto hcclCommPtr = make_shared<hccl::hcclComm>(1, 1, commName);
    ThreadConfig config;
    InitValidConfig(&config, 1);
    ThreadHandle thread;
    void* comm = static_cast<HcclComm>(hcclCommPtr.get());
    HcclResult ret = HcclThreadAcquireWithConfig(comm, COMM_ENGINE_CPU, 1, THREAD_TYPE_INVALID, &config, &thread);
    EXPECT_EQ(ret, HCCL_E_PARA);
}

TEST_F(TestHcclThreadAcquireWithConfig, Ut_When_ConfigMagicWordMismatch_Expect_HCCL_E_PARA)
{
    MOCKER(hrtGetDeviceType).stubs().with(outBound(DevType::DEV_TYPE_950)).will(returnValue(HCCL_SUCCESS));
    bool isDeviceSide{false};
    MOCKER(GetRunSideIsDevice).stubs().with(outBound(isDeviceSide)).will(returnValue(HCCL_SUCCESS));

    char commName[Hccl::ROOTINFO_IDENTIFIER_MAX_LENGTH] = {};
    auto hcclCommPtr = make_shared<hccl::hcclComm>(1, 1, commName);
    ThreadConfig config;
    (void)memset_s(&config, sizeof(ThreadConfig), 0, sizeof(ThreadConfig));
    config.header.magicWord = 0x0;
    ThreadHandle thread;
    void* comm = static_cast<HcclComm>(hcclCommPtr.get());
    HcclResult ret = HcclThreadAcquireWithConfig(comm, COMM_ENGINE_CPU, 1, THREAD_TYPE_TS, &config, &thread);
    EXPECT_EQ(ret, HCCL_E_PARA);
}

TEST_F(TestHcclThreadAcquireWithConfig, Ut_When_UnsupportedEngine_Expect_HCCL_E_PARA)
{
    MOCKER(hrtGetDeviceType).stubs().with(outBound(DevType::DEV_TYPE_950)).will(returnValue(HCCL_SUCCESS));
    bool isDeviceSide{false};
    MOCKER(GetRunSideIsDevice).stubs().with(outBound(isDeviceSide)).will(returnValue(HCCL_SUCCESS));

    char commName[Hccl::ROOTINFO_IDENTIFIER_MAX_LENGTH] = {};
    auto hcclCommPtr = make_shared<hccl::hcclComm>(1, 1, commName);
    ThreadConfig config;
    InitValidConfig(&config, 1);
    ThreadHandle thread;
    void* comm = static_cast<HcclComm>(hcclCommPtr.get());

    CommEngine unsupportedEngines[] = {COMM_ENGINE_AICPU_TS, COMM_ENGINE_CPU_TS};
    for (auto engine : unsupportedEngines) {
        HcclResult ret = HcclThreadAcquireWithConfig(comm, engine, 1, THREAD_TYPE_TS, &config, &thread);
        EXPECT_EQ(ret, HCCL_E_PARA);
    }
}

TEST_F(TestHcclThreadAcquireWithConfig, Ut_When_CpuEngineWithCpuThreadType_Expect_HCCL_E_PARA)
{
    MOCKER(hrtGetDeviceType).stubs().with(outBound(DevType::DEV_TYPE_950)).will(returnValue(HCCL_SUCCESS));
    bool isDeviceSide{false};
    MOCKER(GetRunSideIsDevice).stubs().with(outBound(isDeviceSide)).will(returnValue(HCCL_SUCCESS));

    char commName[Hccl::ROOTINFO_IDENTIFIER_MAX_LENGTH] = {};
    auto hcclCommPtr = make_shared<hccl::hcclComm>(1, 1, commName);
    ThreadConfig config;
    InitValidConfig(&config, 1);
    ThreadHandle thread;
    void* comm = static_cast<HcclComm>(hcclCommPtr.get());

    HcclResult ret = HcclThreadAcquireWithConfig(comm, COMM_ENGINE_CPU, 1, THREAD_TYPE_CPU, &config, &thread);
    EXPECT_EQ(ret, HCCL_E_PARA);
}

TEST_F(TestHcclThreadAcquireWithConfig, Ut_When_V2_CollCommNullptr_Expect_HCCL_E_PTR)
{
    MOCKER(hrtGetDeviceType).stubs().with(outBound(DevType::DEV_TYPE_950)).will(returnValue(HCCL_SUCCESS));
    bool isDeviceSide{false};
    MOCKER(GetRunSideIsDevice).stubs().with(outBound(isDeviceSide)).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&hcclComm::GetAicpuCommState).stubs().will(returnValue(true));
    MOCKER_CPP(&AicpuThreadLaunchMgr::ThreadKernelLaunchForComm).stubs().will(returnValue(0));
    MOCKER_CPP(&hcclComm::IsCommunicatorV2).stubs().will(returnValue(true));

    char commName[Hccl::ROOTINFO_IDENTIFIER_MAX_LENGTH] = {};
    auto hcclCommPtr = make_shared<hccl::hcclComm>(1, 1, commName);
    ThreadConfig config;
    InitValidConfig(&config, 1);
    ThreadHandle thread;
    void* comm = static_cast<HcclComm>(hcclCommPtr.get());
    HcclResult ret = HcclThreadAcquireWithConfig(comm, COMM_ENGINE_CPU, 1, THREAD_TYPE_TS, &config, &thread);
    EXPECT_EQ(ret, HCCL_E_PTR);
}

TEST_F(TestHcclThreadAcquireWithConfig, Ut_When_V2_EngineResMgrNullptr_Expect_HCCL_E_PTR)
{
    MOCKER(hrtGetDeviceType).stubs().with(outBound(DevType::DEV_TYPE_950)).will(returnValue(HCCL_SUCCESS));
    bool isDeviceSide{false};
    MOCKER(GetRunSideIsDevice).stubs().with(outBound(isDeviceSide)).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&hcclComm::GetAicpuCommState).stubs().will(returnValue(true));
    MOCKER_CPP(&AicpuThreadLaunchMgr::ThreadKernelLaunchForComm).stubs().will(returnValue(0));
    MOCKER_CPP(&CollComm::Init).stubs().will(returnValue(0));
    MOCKER_CPP(&CollComm::GetHDCommunicate).stubs().will(returnValue(0));
    MOCKER_CPP(&CollComm::TakeRankInfoDetectFromCommunicator).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&CollComm::GetHDCommunicateForOpRetry).stubs().will(returnValue(HCCL_SUCCESS));

    auto hcclCommPtr = CreateV2Comm();
    ThreadConfig threadConfig;
    InitValidConfig(&threadConfig, 1);
    ThreadHandle thread;
    void* comm = static_cast<HcclComm>(hcclCommPtr.get());
    HcclResult ret = HcclThreadAcquireWithConfig(comm, COMM_ENGINE_CPU, 1, THREAD_TYPE_TS, &threadConfig, &thread);
    EXPECT_EQ(ret, HCCL_E_PTR);
}

TEST_F(TestHcclThreadAcquireWithConfig, Ut_When_V2_HcclThreadAcquireV2Fail_Expect_Error)
{
    MOCKER(hrtGetDeviceType).stubs().with(outBound(DevType::DEV_TYPE_950)).will(returnValue(HCCL_SUCCESS));
    bool isDeviceSide{false};
    MOCKER(GetRunSideIsDevice).stubs().with(outBound(isDeviceSide)).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&CommEngineResMgr::HcclThreadAcquireV2).stubs().will(returnValue(HCCL_E_UNAVAIL));

    auto hcclCommPtr = CreateV2Comm();
    ThreadConfig threadConfig;
    InitValidConfig(&threadConfig, 1);
    ThreadHandle thread;
    void* comm = static_cast<HcclComm>(hcclCommPtr.get());
    HcclResult ret = HcclThreadAcquireWithConfig(comm, COMM_ENGINE_AICPU, 1, THREAD_TYPE_TS, &threadConfig, &thread);
    EXPECT_EQ(ret, HCCL_E_UNAVAIL);
}

TEST_F(TestHcclThreadAcquireWithConfig, Ut_When_V2_CpuEngine_Expect_HCCL_SUCCESS)
{
    MOCKER(hrtGetDeviceType).stubs().with(outBound(DevType::DEV_TYPE_950)).will(returnValue(HCCL_SUCCESS));
    bool isDeviceSide{false};
    MOCKER(GetRunSideIsDevice).stubs().with(outBound(isDeviceSide)).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&CommEngineResMgr::HcclThreadAcquireV2).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER(HcommThreadRegisterDfx).stubs().will(returnValue(0));

    // A plain CPU TS allocation must not publish or consume MC2 stream relations.
    MOCKER_CPP(&HcclCommDfx::ReportMc2CommInfo).expects(never());

    auto hcclCommPtr = CreateV2Comm();
    ThreadConfig threadConfig;
    InitValidConfig(&threadConfig, 1);
    ThreadHandle thread = 0;
    void* comm = static_cast<HcclComm>(hcclCommPtr.get());
    HcclResult ret = HcclThreadAcquireWithConfig(comm, COMM_ENGINE_CPU, 1, THREAD_TYPE_TS, &threadConfig, &thread);
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

// ===== UINT16_MAX 入口边界（规格放开后新拦截点，HcclThreadAcquire 路径） =====

// notifyNumPerThread = 65536：超出 ThreadConfig uint16 宽度，入口拦截返回 HCCL_E_PARA
TEST_F(TestHcclThreadAcquireWithConfig, Ut_When_NotifyNumPerThread_ExceedsUint16Max_Expect_HCCL_E_PARA)
{
    MOCKER(hrtGetDeviceType).stubs().with(outBound(DevType::DEV_TYPE_950)).will(returnValue(HCCL_SUCCESS));
    bool isDeviceSide{false};
    MOCKER(GetRunSideIsDevice).stubs().with(outBound(isDeviceSide)).will(returnValue(HCCL_SUCCESS));

    auto hcclCommPtr = CreateV2Comm();
    ThreadHandle thread = 0;
    void* comm = static_cast<HcclComm>(hcclCommPtr.get());
    HcclResult ret = HcclThreadAcquire(comm, COMM_ENGINE_AICPU_TS, 1, UINT16_MAX + 1U, &thread);
    EXPECT_EQ(ret, HCCL_E_PARA);
}

// notifyNumPerThread = 65535：uint16 上限值应通过入口校验并由下游正常返回
TEST_F(TestHcclThreadAcquireWithConfig, Ut_When_NotifyNumPerThread_IsUint16Max_Expect_HCCL_SUCCESS)
{
    MOCKER(hrtGetDeviceType).stubs().with(outBound(DevType::DEV_TYPE_950)).will(returnValue(HCCL_SUCCESS));
    bool isDeviceSide{false};
    MOCKER(GetRunSideIsDevice).stubs().with(outBound(isDeviceSide)).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&CommEngineResMgr::HcclThreadAcquireV2).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER(HcommThreadRegisterDfx).stubs().will(returnValue(0));

    auto hcclCommPtr = CreateV2Comm();
    ThreadHandle thread = 0;
    void* comm = static_cast<HcclComm>(hcclCommPtr.get());
    HcclResult ret = HcclThreadAcquire(comm, COMM_ENGINE_CPU_TS, 1, UINT16_MAX, &thread);
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

TEST_F(TestHcclThreadAcquireWithConfig, Ut_When_V2_AicpuEngine_Expect_HCCL_SUCCESS)
{
    MOCKER(hrtGetDeviceType).stubs().with(outBound(DevType::DEV_TYPE_950)).will(returnValue(HCCL_SUCCESS));
    bool isDeviceSide{false};
    MOCKER(GetRunSideIsDevice).stubs().with(outBound(isDeviceSide)).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&CommEngineResMgr::HcclThreadAcquireV2).stubs().will(returnValue(HCCL_SUCCESS));
    // Preserve immediate HCOMM reporting without waiting for an unfold stream query.
    MOCKER_CPP(&HcclCommDfx::ReportMc2CommInfo).expects(once()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HcclCommDfx::ReportKernel).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&CollComm::GetMyRankId).stubs().will(returnValue(0u));

    auto hcclCommPtr = CreateV2Comm();
    ThreadConfig threadConfig;
    InitValidConfig(&threadConfig, 1);
    ThreadHandle thread;
    void* comm = static_cast<HcclComm>(hcclCommPtr.get());
    HcclResult ret = HcclThreadAcquireWithConfig(comm, COMM_ENGINE_AICPU, 1, THREAD_TYPE_TS, &threadConfig, &thread);
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

TEST_F(TestHcclThreadAcquireWithConfig, Ut_When_V1_CpuEngine_Expect_HCCL_SUCCESS)
{
    MOCKER(hrtGetDeviceType).stubs().with(outBound(DevType::DEV_TYPE_910B)).will(returnValue(HCCL_SUCCESS));
    bool isDeviceSide{false};
    MOCKER(GetRunSideIsDevice).stubs().with(outBound(isDeviceSide)).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&hcclComm::GetAicpuCommState).stubs().will(returnValue(true));
    MOCKER_CPP(&AicpuThreadLaunchMgr::ThreadKernelLaunchForComm).stubs().will(returnValue(0));
    MOCKER_CPP(&hcclComm::IsCommunicatorV2).stubs().will(returnValue(false));
    MOCKER_CPP(&CommEngineResMgr::HcclThreadAcquire).stubs().will(returnValue(HCCL_SUCCESS));

    char commName[Hccl::ROOTINFO_IDENTIFIER_MAX_LENGTH] = {};
    auto hcclCommPtr = make_shared<hccl::hcclComm>(1, 1, commName);
    ThreadConfig config;
    InitValidConfig(&config, 1);
    ThreadHandle thread;
    void* comm = static_cast<HcclComm>(hcclCommPtr.get());
    HcclResult ret = HcclThreadAcquireWithConfig(comm, COMM_ENGINE_CPU, 1, THREAD_TYPE_TS, &config, &thread);
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

TEST_F(TestHcclThreadAcquireWithConfig, Ut_When_V1_AicpuEngine_Expect_HCCL_SUCCESS)
{
    MOCKER(hrtGetDeviceType).stubs().with(outBound(DevType::DEV_TYPE_910B)).will(returnValue(HCCL_SUCCESS));
    bool isDeviceSide{false};
    MOCKER(GetRunSideIsDevice).stubs().with(outBound(isDeviceSide)).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&hcclComm::GetAicpuCommState).stubs().will(returnValue(true));
    MOCKER_CPP(&AicpuThreadLaunchMgr::ThreadKernelLaunchForComm).stubs().will(returnValue(0));
    MOCKER_CPP(&hcclComm::IsCommunicatorV2).stubs().will(returnValue(false));
    std::vector<uint32_t> threadIdVal = {0};
    MOCKER_CPP(&CommEngineResMgr::HcclThreadAcquire)
        .stubs()
        .with(mockcpp::any(), mockcpp::any(), mockcpp::any(), mockcpp::any(), mockcpp::any(), outBound(threadIdVal))
        .will(returnValue(HCCL_SUCCESS));
    MOCKER(HcclStreamProfilingReport).stubs().will(returnValue(HCCL_SUCCESS));

    char commName[Hccl::ROOTINFO_IDENTIFIER_MAX_LENGTH] = {};
    auto hcclCommPtr = make_shared<hccl::hcclComm>(1, 1, commName);
    ThreadConfig config;
    InitValidConfig(&config, 1);
    ThreadHandle thread;
    void* comm = static_cast<HcclComm>(hcclCommPtr.get());
    HcclResult ret = HcclThreadAcquireWithConfig(comm, COMM_ENGINE_AICPU, 1, THREAD_TYPE_TS, &config, &thread);
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

TEST_F(TestHcclThreadAcquireWithConfig, Ut_When_V1_AicpuEngineThreadNumMismatch_Expect_HCCL_E_PARA)
{
    MOCKER(hrtGetDeviceType).stubs().with(outBound(DevType::DEV_TYPE_910B)).will(returnValue(HCCL_SUCCESS));
    bool isDeviceSide{false};
    MOCKER(GetRunSideIsDevice).stubs().with(outBound(isDeviceSide)).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&hcclComm::GetAicpuCommState).stubs().will(returnValue(true));
    MOCKER_CPP(&AicpuThreadLaunchMgr::ThreadKernelLaunchForComm).stubs().will(returnValue(0));
    MOCKER_CPP(&hcclComm::IsCommunicatorV2).stubs().will(returnValue(false));
    MOCKER_CPP(&CommEngineResMgr::HcclThreadAcquire).stubs().will(returnValue(HCCL_SUCCESS));

    char commName[Hccl::ROOTINFO_IDENTIFIER_MAX_LENGTH] = {};
    auto hcclCommPtr = make_shared<hccl::hcclComm>(1, 1, commName);

    ThreadConfig config[2];
    InitValidConfig(config, 2);
    ThreadHandle threads[2];
    void* comm = static_cast<HcclComm>(hcclCommPtr.get());
    HcclResult ret = HcclThreadAcquireWithConfig(comm, COMM_ENGINE_AICPU, 2, THREAD_TYPE_TS, config, threads);
    EXPECT_EQ(ret, HCCL_E_PARA);
}

TEST_F(TestHcclThreadAcquireWithConfig, Ut_When_V1_AicpuEngineStreamProfilingFail_Expect_Error)
{
    MOCKER(hrtGetDeviceType).stubs().with(outBound(DevType::DEV_TYPE_910B)).will(returnValue(HCCL_SUCCESS));
    bool isDeviceSide{false};
    MOCKER(GetRunSideIsDevice).stubs().with(outBound(isDeviceSide)).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&hcclComm::GetAicpuCommState).stubs().will(returnValue(true));
    MOCKER_CPP(&AicpuThreadLaunchMgr::ThreadKernelLaunchForComm).stubs().will(returnValue(0));
    MOCKER_CPP(&hcclComm::IsCommunicatorV2).stubs().will(returnValue(false));
    std::vector<uint32_t> threadIdVal = {0};
    MOCKER_CPP(&CommEngineResMgr::HcclThreadAcquire)
        .stubs()
        .with(mockcpp::any(), mockcpp::any(), mockcpp::any(), mockcpp::any(), mockcpp::any(), outBound(threadIdVal))
        .will(returnValue(HCCL_SUCCESS));
    MOCKER(HcclStreamProfilingReport).stubs().will(returnValue(HCCL_E_INTERNAL));

    char commName[Hccl::ROOTINFO_IDENTIFIER_MAX_LENGTH] = {};
    auto hcclCommPtr = make_shared<hccl::hcclComm>(1, 1, commName);
    ThreadConfig config;
    InitValidConfig(&config, 1);
    ThreadHandle thread;
    void* comm = static_cast<HcclComm>(hcclCommPtr.get());
    HcclResult ret = HcclThreadAcquireWithConfig(comm, COMM_ENGINE_AICPU, 1, THREAD_TYPE_TS, &config, &thread);
    EXPECT_EQ(ret, HCCL_E_INTERNAL);
}

TEST_F(TestHcclThreadAcquireWithConfig, Ut_When_V1_HcclThreadAcquireFail_Expect_Error)
{
    MOCKER(hrtGetDeviceType).stubs().with(outBound(DevType::DEV_TYPE_910B)).will(returnValue(HCCL_SUCCESS));
    bool isDeviceSide{false};
    MOCKER(GetRunSideIsDevice).stubs().with(outBound(isDeviceSide)).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&hcclComm::GetAicpuCommState).stubs().will(returnValue(true));
    MOCKER_CPP(&AicpuThreadLaunchMgr::ThreadKernelLaunchForComm).stubs().will(returnValue(0));
    MOCKER_CPP(&hcclComm::IsCommunicatorV2).stubs().will(returnValue(false));
    MOCKER_CPP(&CommEngineResMgr::HcclThreadAcquire).stubs().will(returnValue(HCCL_E_UNAVAIL));

    char commName[Hccl::ROOTINFO_IDENTIFIER_MAX_LENGTH] = {};
    auto hcclCommPtr = make_shared<hccl::hcclComm>(1, 1, commName);
    ThreadConfig config;
    InitValidConfig(&config, 1);
    ThreadHandle thread;
    void* comm = static_cast<HcclComm>(hcclCommPtr.get());
    HcclResult ret = HcclThreadAcquireWithConfig(comm, COMM_ENGINE_CPU, 1, THREAD_TYPE_TS, &config, &thread);
    EXPECT_EQ(ret, HCCL_E_UNAVAIL);
}

TEST_F(TestHcclThreadAcquireWithConfig, Ut_When_V2_DfxFail_Expect_Error)
{
    MOCKER(hrtGetDeviceType).stubs().with(outBound(DevType::DEV_TYPE_950)).will(returnValue(HCCL_SUCCESS));
    bool isDeviceSide{false};
    MOCKER(GetRunSideIsDevice).stubs().with(outBound(isDeviceSide)).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&CommEngineResMgr::HcclThreadAcquireV2).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER(HcommThreadRegisterDfx).stubs().will(returnValue(1));

    auto hcclCommPtr = CreateV2Comm();
    ThreadConfig threadConfig;
    InitValidConfig(&threadConfig, 1);
    ThreadHandle thread;
    void* comm = static_cast<HcclComm>(hcclCommPtr.get());
    HcclResult ret = HcclThreadAcquireWithConfig(comm, COMM_ENGINE_CPU, 1, THREAD_TYPE_TS, &threadConfig, &thread);
    EXPECT_EQ(ret, HCCL_E_INTERNAL);
}

// 参数块尾部的 notify id 表长度由 notifyNum 推出：id 表短时缺的槽位必须填无效值，
// 长时按 notifyNum 截断，否则 kernel 侧按 notifyNum 反序列化会读到未初始化或越界内容
TEST_F(TestHcclThreadAcquireWithConfig, Ut_BuildNotifyIdTable_When_IdTableShorterThanNotifyNum_Expect_PadInvalid)
{
    CpuThread cpuThread;
    cpuThread.notifyNum_ = 3;
    cpuThread.notifyIds_ = {11U, 12U};
    const std::vector<uint32_t> idTable = AicpuThreadLaunchMgr::BuildNotifyIdTable(cpuThread);
    ASSERT_EQ(3U, idTable.size());
    EXPECT_EQ(11U, idTable[0]);
    EXPECT_EQ(12U, idTable[1]);
    EXPECT_EQ(UINT32_MAX, idTable[2]);
}

TEST_F(TestHcclThreadAcquireWithConfig, Ut_BuildNotifyIdTable_When_IdTableLongerThanNotifyNum_Expect_Truncate)
{
    CpuThread cpuThread;
    cpuThread.notifyNum_ = 2;
    cpuThread.notifyIds_ = {11U, 12U, 13U};
    const std::vector<uint32_t> idTable = AicpuThreadLaunchMgr::BuildNotifyIdTable(cpuThread);
    ASSERT_EQ(2U, idTable.size());
    EXPECT_EQ(11U, idTable[0]);
    EXPECT_EQ(12U, idTable[1]);
}
