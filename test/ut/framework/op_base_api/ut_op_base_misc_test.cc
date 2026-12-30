/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "hccl_api_base_test.h"
#include "coll_comm_mgr.h"
#include "hccl/hccl_ex.h"
#include "hccl/hccl_ctrl_plane.h"
#include "hccl/hccl_res_expt.h"

extern thread_local s32 g_hcclDeviceId;

HcclResult HcclSetConfigV2(HcclConfig config, HcclConfigValue configValue)
{
    (void)config;
    (void)configValue;
    return HCCL_SUCCESS;
}

static HcclResult HrtGetHcclV2SupportForUt(bool* isSupport)
{
    *isSupport = true;
    return HCCL_SUCCESS;
}

class OpBaseMiscTest : public BaseInit {
public:
    void SetUp() override
    {
        BaseInit::SetUp();

        UT_USE_1SERVER_1RANK_AS_DEFAULT;
        // 将enableEntryLog默认返回为true
        MOCKER(GetExternalInputHcclEnableEntryLog).stubs().with(mockcpp::any()).will(returnValue(true));
    }

    void TearDown() override
    {
        BaseInit::TearDown();
        GlobalMockObject::verify();
    }
};

TEST_F(OpBaseMiscTest, Ut_HcclConfigGetInfo_When_CollCommIsNotInit_Expect_ReturnIsHCCL_E_PTR)
{
    UT_COMM_CREATE_DEFAULT(comm);
    void* info = nullptr;
    HcclOpExpansionMode opExpansionMode = HcclOpExpansionMode::HCCL_OP_EXPANSION_MODE_INVALID;
    HcclResult ret = HcclConfigGetInfo(
        comm, HcclConfigType::HCCL_CONFIG_TYPE_OP_EXPANSION_MODE, sizeof(HcclOpExpansionMode), &opExpansionMode);
    EXPECT_EQ(ret, HCCL_E_PTR);
    Ut_Comm_Destroy(comm);
}

TEST_F(OpBaseMiscTest, Ut_HcclConfigGetInfo_When_CollCommIsNotInit_And_CfgTypeIsHCCL_ALGO_Expect_ReturnIsHCCL_SUCCESS)
{
    UT_COMM_CREATE_DEFAULT(comm);
    CollComm collComm(nullptr, 0, "ut_comm", ManagerCallbacks{}, CollCommInitMode::simpleMode);
    MOCKER_CPP(&hcclComm::GetCollComm).stubs().will(returnValue(&collComm));
    char algoInfo[HCCL_COMM_ALGO_MAX_LENGTH] = {0};
    HcclResult ret
        = HcclConfigGetInfo(comm, HcclConfigType::HCCL_CONFIG_TYPE_HCCL_ALGO, HCCL_COMM_ALGO_MAX_LENGTH, algoInfo);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    Ut_Comm_Destroy(comm);
}

TEST_F(OpBaseMiscTest, Ut_HcclConfigGetInfo_When_CfgTypeIsUB_MULTI_CHANNEL_NUM_Expect_ReturnIsHCCL_SUCCESS)
{
    UT_COMM_CREATE_DEFAULT(comm);
    CollComm collComm(nullptr, 0, "ut_comm", ManagerCallbacks{}, CollCommInitMode::simpleMode);
    MOCKER_CPP(&hcclComm::GetCollComm).stubs().will(returnValue(&collComm));
    uint32_t multiChannelNum = 0;
    HcclResult ret = HcclConfigGetInfo(
        comm, HcclConfigType::HCCL_CONFIG_TYPE_UB_MULTI_CHANNEL_NUM, sizeof(uint32_t), &multiChannelNum);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_GE(multiChannelNum, 1u);
    EXPECT_LE(multiChannelNum, 16u);
    Ut_Comm_Destroy(comm);
}

TEST_F(OpBaseMiscTest, Ut_HcclConfigGetInfo_When_CfgTypeIsAICPU_ORDER_LAUNCH_ENABLE_Expect_ReturnIsHCCL_SUCCESS)
{
    UT_COMM_CREATE_DEFAULT(comm);
    CollComm collComm(nullptr, 0, "ut_comm", ManagerCallbacks{}, CollCommInitMode::simpleMode);
    MOCKER_CPP(&hcclComm::GetCollComm).stubs().will(returnValue(&collComm));
    uint32_t aicpuOrderLaunchEnable = 0xFFFFFFFFU;
    HcclResult ret = HcclConfigGetInfo(
        comm, HcclConfigType::HCCL_CONFIG_TYPE_AICPU_ORDER_LAUNCH_ENABLE, sizeof(uint32_t), &aicpuOrderLaunchEnable);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    // 初值取合法域外哨兵，防住漏写info仅返回成功的回归；断言容忍UT环境中已显式配置该环境变量的情况
    EXPECT_LE(aicpuOrderLaunchEnable, 1u);
    Ut_Comm_Destroy(comm);
}

TEST_F(OpBaseMiscTest, Ut_HcclConfigGetInfo_When_CfgTypeIsOP_EXPANSION_MODE_Expect_ReturnIsHCCL_SUCCESS)
{
    UT_COMM_CREATE_DEFAULT(comm);
    CollComm collComm(nullptr, 0, "ut_comm", ManagerCallbacks{}, CollCommInitMode::simpleMode);
    MOCKER_CPP(&hcclComm::GetCollComm).stubs().will(returnValue(&collComm));
    MyRank myRank(nullptr, 0, collComm.GetCommConfig(), ManagerCallbacks{}, nullptr, nullptr);
    MOCKER_CPP(&CollComm::GetMyRank).stubs().will(returnValue(&myRank));
    MOCKER_CPP(&MyRank::GetOpExpansionMode).stubs().will(returnValue(0u));
    HcclOpExpansionMode opExpansionMode = HcclOpExpansionMode::HCCL_OP_EXPANSION_MODE_INVALID;
    HcclResult ret = HcclConfigGetInfo(
        comm, HcclConfigType::HCCL_CONFIG_TYPE_OP_EXPANSION_MODE, sizeof(HcclOpExpansionMode), &opExpansionMode);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    Ut_Comm_Destroy(comm);
}

TEST_F(OpBaseMiscTest, Ut_HcclConfigGetInfo_When_TaskCacheConfig_Expect_ForwardToConfigMgr)
{
    UT_COMM_CREATE_DEFAULT(comm);
    CollComm collComm(nullptr, 0, "ut_comm", ManagerCallbacks{}, CollCommInitMode::simpleMode);
    MOCKER_CPP(&hcclComm::GetCollComm).stubs().will(returnValue(&collComm));
    // 解析行为由配置管理器UT覆盖；此处控制getter，独立验证三态转发及失败时输出不变。
    MOCKER_CPP(&hccl::EnvAicpuTaskCacheConfig::GetAicpuTaskCacheEnable)
        .expects(mockcpp::exactly(3))
        .will(returnValue(int32_t{-1}))
        .then(returnValue(int32_t{0}))
        .then(returnValue(int32_t{1}));
    constexpr int32_t OUTPUT_SENTINEL = -2;
    for (const int32_t expected : {-1, 0, 1}) {
        int32_t value = OUTPUT_SENTINEL;
        EXPECT_EQ(
            HcclConfigGetInfo(comm, HCCL_CONFIG_TYPE_AICPU_TASK_CACHE_ENABLE, sizeof(value), &value), HCCL_SUCCESS);
        EXPECT_EQ(value, expected);

        value = OUTPUT_SENTINEL;
        EXPECT_EQ(HcclConfigGetInfo(comm, HCCL_CONFIG_TYPE_AICPU_TASK_CACHE_ENABLE, 1, &value), HCCL_E_PARA);
        EXPECT_EQ(value, OUTPUT_SENTINEL);
        EXPECT_EQ(
            HcclConfigGetInfo(comm, HCCL_CONFIG_TYPE_AICPU_TASK_CACHE_ENABLE, sizeof(value), nullptr), HCCL_E_PTR);
    }
    Ut_Comm_Destroy(comm);
}

// 正向映射: 内部值10(AIV_URMA_MODE)应返回HCCL_OP_EXPANSION_MODE_AIV_URMA, 防查询映射被误改
TEST_F(OpBaseMiscTest, Ut_HcclConfigGetInfo_When_OpExpansionModeIsAivUrmaMode_Expect_ReturnIsAivUrma)
{
    UT_COMM_CREATE_DEFAULT(comm);
    CollComm collComm(nullptr, 0, "ut_comm", ManagerCallbacks{}, CollCommInitMode::simpleMode);
    MOCKER_CPP(&hcclComm::GetCollComm).stubs().will(returnValue(&collComm));
    MyRank myRank(nullptr, 0, collComm.GetCommConfig(), ManagerCallbacks{}, nullptr, nullptr);
    MOCKER_CPP(&CollComm::GetMyRank).stubs().will(returnValue(&myRank));
    MOCKER_CPP(&MyRank::GetOpExpansionMode).stubs().will(returnValue(10u));
    HcclOpExpansionMode opExpansionMode = HcclOpExpansionMode::HCCL_OP_EXPANSION_MODE_INVALID;
    HcclResult ret = HcclConfigGetInfo(
        comm, HcclConfigType::HCCL_CONFIG_TYPE_OP_EXPANSION_MODE, sizeof(HcclOpExpansionMode), &opExpansionMode);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(opExpansionMode, HcclOpExpansionMode::HCCL_OP_EXPANSION_MODE_AIV_URMA);
    Ut_Comm_Destroy(comm);
}

TEST_F(OpBaseMiscTest, Ut_HcclConfigGetInfo_When_DeterministicIsZeroOneTwo_Expect_ReturnConfiguredValue)
{
    UT_COMM_CREATE_DEFAULT(comm);
    CollComm collComm(nullptr, 0, "ut_comm", ManagerCallbacks{}, CollCommInitMode::simpleMode);
    MOCKER_CPP(&hcclComm::GetCollComm).stubs().will(returnValue(&collComm));

    for (uint32_t expected = 0U; expected <= 2U; ++expected) {
        ASSERT_EQ(collComm.GetCommConfig().SetConfigDeterministic(static_cast<u8>(expected)), HCCL_SUCCESS);
        uint32_t deterministic = 3U;
        HcclResult ret = HcclConfigGetInfo(
            comm, HcclConfigType::HCCL_CONFIG_TYPE_DETERMINISTIC, sizeof(deterministic), &deterministic);

        EXPECT_EQ(ret, HCCL_SUCCESS);
        EXPECT_EQ(deterministic, expected);
    }
    Ut_Comm_Destroy(comm);
}

TEST_F(OpBaseMiscTest, Ut_HcclConfigGetInfo_When_DeterministicArgumentsInvalid_Expect_ReturnErrorAndKeepOutput)
{
    UT_COMM_CREATE_DEFAULT(comm);
    CollComm collComm(nullptr, 0, "ut_comm", ManagerCallbacks{}, CollCommInitMode::simpleMode);
    ASSERT_EQ(collComm.GetCommConfig().SetConfigDeterministic(2U), HCCL_SUCCESS);
    MOCKER_CPP(&hcclComm::GetCollComm).stubs().will(returnValue(&collComm));
    uint32_t deterministic = 7U;

    HcclResult ret
        = HcclConfigGetInfo(comm, HcclConfigType::HCCL_CONFIG_TYPE_DETERMINISTIC, sizeof(uint16_t), &deterministic);

    EXPECT_EQ(ret, HCCL_E_PARA);
    EXPECT_EQ(deterministic, 7U);

    EXPECT_EQ(
        HcclConfigGetInfo(
            nullptr, HcclConfigType::HCCL_CONFIG_TYPE_DETERMINISTIC, sizeof(deterministic), &deterministic),
        HCCL_E_PTR);
    EXPECT_EQ(deterministic, 7U);
    EXPECT_EQ(
        HcclConfigGetInfo(comm, HcclConfigType::HCCL_CONFIG_TYPE_DETERMINISTIC, sizeof(deterministic), nullptr),
        HCCL_E_PTR);
    Ut_Comm_Destroy(comm);
}

TEST_F(OpBaseMiscTest, Ut_HcclSetConfig_When_A5CommExists_Expect_UpdateUnlessEnvironmentConfigured)
{
    MOCKER(hrtGetHcclV2Support).stubs().will(invoke(HrtGetHcclV2SupportForUt));

    g_hcclDeviceId = 0;
    auto hcclCommPtr = std::make_shared<hcclComm>();
    hcclCommPtr->collComm_
        = std::make_unique<CollComm>(nullptr, 0, "ut_deterministic", ManagerCallbacks{}, CollCommInitMode::simpleMode);
    HcclOpInfoCtx& opBaseInfo = CollCommMgr::GetInstance().LegacyGetHcclOpInfoCtx();
    opBaseInfo.opGroup2CommMap.clear();
    opBaseInfo.opGroup2CommMap.emplace("ut_deterministic", hcclCommPtr);

    struct TestCase {
        const char* environmentValue;
        u8 expected;
    };
    const TestCase testCases[] = {
        {nullptr, 0U},
        {"strict", 2U},
        {"", 0U},
    };
    for (const auto& testCase : testCases) {
        if (testCase.environmentValue == nullptr) {
            unsetenv("HCCL_DETERMINISTIC");
        } else {
            setenv("HCCL_DETERMINISTIC", testCase.environmentValue, 1);
        }
        EXPECT_EQ(hcclCommPtr->collComm_->GetCommConfig().SetConfigDeterministic(2U), HCCL_SUCCESS);
        HcclConfigValue configValue{};
        configValue.value = 0;

        EXPECT_EQ(HcclSetConfig(HCCL_DETERMINISTIC, configValue), HCCL_SUCCESS);
        EXPECT_EQ(hcclCommPtr->collComm_->GetCommConfig().GetConfigDeterministic(), testCase.expected);
    }

    unsetenv("HCCL_DETERMINISTIC");
    opBaseInfo.opGroup2CommMap.clear();
}

TEST_F(OpBaseMiscTest, Ut_HcclConfigGetInfo_When_CfgTypeIsUDI_Expect_ReturnIsHCCL_SUCCESS)
{
    UT_COMM_CREATE_DEFAULT(comm);
    CollComm collComm(nullptr, 0, "ut_comm", ManagerCallbacks{}, CollCommInitMode::simpleMode);
    MOCKER_CPP(&hcclComm::GetCollComm).stubs().will(returnValue(&collComm));
    (void)collComm.GetCommConfig().SetConfigUdi(std::string("test_udi"));
    char udiInfo[UDI_MAX_LENGTH] = {0};
    HcclResult ret = HcclConfigGetInfo(comm, HcclConfigType::HCCL_CONFIG_TYPE_UDI, UDI_MAX_LENGTH, udiInfo);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_STREQ(udiInfo, "test_udi");
    Ut_Comm_Destroy(comm);
}

TEST_F(OpBaseMiscTest, Ut_HcclConfigGetInfo_When_CfgTypeIsUDI_And_InfoLenTooSmall_Expect_ReturnIsHCCL_E_PARA)
{
    UT_COMM_CREATE_DEFAULT(comm);
    CollComm collComm(nullptr, 0, "ut_comm", ManagerCallbacks{}, CollCommInitMode::simpleMode);
    MOCKER_CPP(&hcclComm::GetCollComm).stubs().will(returnValue(&collComm));
    char udiInfo[UDI_MAX_LENGTH] = {0};
    HcclResult ret = HcclConfigGetInfo(comm, HcclConfigType::HCCL_CONFIG_TYPE_UDI, 1, udiInfo);
    EXPECT_EQ(ret, HCCL_E_PARA);
    Ut_Comm_Destroy(comm);
}

TEST_F(OpBaseMiscTest, Ut_HcclCommSymWinGet_When_GetCommSymWinSucceeds_Expect_ReturnIsHCCL_SUCCESS)
{
    UT_COMM_CREATE_DEFAULT(comm);
    MOCKER_CPP(&hcclComm::IsCommunicatorV2).stubs().will(returnValue(false));
    MOCKER_CPP(&hcclComm::GetCommSymWin)
        .stubs()
        .with(mockcpp::any(), mockcpp::any(), mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));

    u8 buffer = 0;
    HcclCommSymWindow winHandle = nullptr;
    size_t offset = 0;
    HcclResult ret = HcclCommSymWinGet(comm, &buffer, sizeof(buffer), &winHandle, &offset);

    EXPECT_EQ(ret, HCCL_SUCCESS);
    Ut_Comm_Destroy(comm);
}

TEST_F(OpBaseMiscTest, CommRetryEnableRequiresUint32AndReturnsCommunicatorSetting)
{
    UT_COMM_CREATE_DEFAULT(comm);
    CollComm collComm(nullptr, 0, "ut_retry_config", ManagerCallbacks{}, CollCommInitMode::simpleMode);
    MOCKER_CPP(&hcclComm::GetCollComm).stubs().will(returnValue(&collComm));
    constexpr auto config = HcclConfigType::HCCL_CONFIG_TYPE_OP_RETRY_ENABLE_EFFECTIVE;
    uint32_t enabled = UINT32_MAX;
    EXPECT_EQ(HcclConfigGetInfo(comm, config, sizeof(uint8_t), &enabled), HCCL_E_PARA);
    EXPECT_EQ(enabled, UINT32_MAX);
    EXPECT_EQ(HcclConfigGetInfo(comm, config, sizeof(enabled), &enabled), HCCL_SUCCESS);
    EXPECT_EQ(enabled, collComm.GetCommRetryEnable() ? 1U : 0U);
    Ut_Comm_Destroy(comm);
}

extern "C" HcclResult HcclCommResPrepare(HcclComm comm, char* opName, void* opArgs, void** addr);

namespace {
void AssertOpBaseOuterFuncLog(const std::string& output, const char* funcName, const char* fragment)
{
    std::string expected = std::string("[") + funcName + "]" + fragment;
    EXPECT_NE(output.find(expected), std::string::npos) << "output=" << output;
    EXPECT_EQ(output.find("operator()"), std::string::npos) << "output=" << output;
}

HcclResult StubGetDeviceType910B(DevType& devType)
{
    devType = DevType::DEV_TYPE_910B;
    return HCCL_SUCCESS;
}

HcclResult StubHcclDeviceRefreshZero(s32& devId)
{
    devId = 0;
    return HCCL_SUCCESS;
}
} // namespace

TEST_F(OpBaseMiscTest, Ut_OpBaseMc2V2_When_V2Fails_Expect_OuterFuncNameLog)
{
    auto fakeComm = std::make_shared<hccl::hcclComm>(0, 0, "ut_mc2_v2");
    int dummyStream = 1;
    uint32_t dummyTiling = 1U;
    void* commCtx = nullptr;
    int dummyOpArgs = 2;
    void* addr = nullptr;
    uint64_t size = 0U;
    char opName[] = "AllReduce";

    MOCKER(hrtGetHcclV2Support).stubs().will(invoke(HrtGetHcclV2SupportForUt));
    MOCKER(hrtGetDeviceType).stubs().will(invoke(StubGetDeviceType910B));
    MOCKER(HcclAllocComResourceByTilingV2).stubs().will(returnValue(HCCL_E_INTERNAL));
    MOCKER(HcclCommResPrepareV2).stubs().will(returnValue(HCCL_E_INTERNAL));

    testing::internal::CaptureStdout();
    EXPECT_EQ(
        HcclAllocComResourceByTiling(fakeComm.get(), reinterpret_cast<void*>(&dummyStream), &dummyTiling, &commCtx),
        HCCL_E_INTERNAL);
    AssertOpBaseOuterFuncLog(
        testing::internal::GetCapturedStdout(), "HcclAllocComResourceByTiling", "call trace: hcclRet ->");

    testing::internal::CaptureStdout();
    EXPECT_EQ(HcclCommResPrepare(fakeComm.get(), opName, &dummyOpArgs, &addr), HCCL_E_INTERNAL);
    AssertOpBaseOuterFuncLog(testing::internal::GetCapturedStdout(), "HcclCommResPrepare", "call trace: hcclRet ->");

    MOCKER_CPP(&hccl::hcclComm::GetCommunicatorV2).stubs().will(returnValue(static_cast<HcclComm>(nullptr)));
    testing::internal::CaptureStdout();
    EXPECT_EQ(HcclGetRemoteIpcHcclBuf(fakeComm.get(), 1U, &addr, &size), HCCL_E_PTR);
    AssertOpBaseOuterFuncLog(
        testing::internal::GetCapturedStdout(), "HcclGetRemoteIpcHcclBuf", "call trace: hcclRet ->");
}

TEST_F(OpBaseMiscTest, Ut_OpBaseHostV2_When_V2Fails_Expect_OuterFuncNameLog)
{
    auto fakeComm = std::make_shared<hccl::hcclComm>(0, 0, "ut_host_v2");
    int dummyBuf = 1;
    int dummyStream = 2;
    int dummyCommV2 = 3;
    rtStream_t stream = reinterpret_cast<rtStream_t>(&dummyStream);
    HcclComm outComm = nullptr;
    HcclCommConfig cfg{};
    HcclCommConfigInit(&cfg);

    MOCKER(hrtGetHcclV2Support).stubs().will(invoke(HrtGetHcclV2SupportForUt));
    MOCKER(HcclDeviceRefresh).stubs().will(invoke(StubHcclDeviceRefreshZero));
    MOCKER(hrtGetDeviceRefresh).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER(hrtGetStreamId).stubs().will(invoke(+[](HcclRtStream, s32& streamId) -> HcclResult {
        streamId = 1;
        return HCCL_SUCCESS;
    }));
    MOCKER(aclrtGetSocName).stubs().will(returnValue(static_cast<const char*>("Ascend910B")));
    MOCKER_CPP(&hccl::hcclComm::GetCommunicatorV2).stubs().will(returnValue(static_cast<HcclComm>(&dummyCommV2)));
    MOCKER(HcclAllReduceV2).stubs().will(returnValue(HCCL_E_INTERNAL));
    MOCKER(HcclBarrierV2).stubs().will(returnValue(HCCL_E_INTERNAL));
    MOCKER(HcclCommInitClusterInfoV2).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER(HcclCommInitClusterInfoConfigV2).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER(HcclCommInitCollComm).stubs().will(returnValue(HCCL_E_INTERNAL));
    MOCKER(HcclCommDestroyV2).stubs().will(returnValue(HCCL_E_INTERNAL));

    testing::internal::CaptureStdout();
    EXPECT_EQ(
        HcclAllReduceInner(&dummyBuf, &dummyBuf, 1U, HCCL_DATA_TYPE_FP32, HCCL_REDUCE_SUM, fakeComm.get(), stream),
        HCCL_E_INTERNAL);
    AssertOpBaseOuterFuncLog(testing::internal::GetCapturedStdout(), "HcclAllReduceInner", "call trace: hcclRet ->");

    testing::internal::CaptureStdout();
    EXPECT_EQ(HcclBarrier(fakeComm.get(), stream), HCCL_E_INTERNAL);
    AssertOpBaseOuterFuncLog(testing::internal::GetCapturedStdout(), "HcclBarrier", "call trace: hcclRet ->");

    testing::internal::CaptureStdout();
    EXPECT_EQ(HcclCommInitClusterInfo("/tmp/fake_cluster.json", 0U, &outComm), HCCL_E_INTERNAL);
    AssertOpBaseOuterFuncLog(
        testing::internal::GetCapturedStdout(), "HcclCommInitClusterInfo", "call trace: hcclRet ->");

    testing::internal::CaptureStdout();
    EXPECT_EQ(HcclCommInitClusterInfoConfig("/tmp/fake_cluster.json", 0U, &cfg, &outComm), HCCL_E_INTERNAL);
    AssertOpBaseOuterFuncLog(
        testing::internal::GetCapturedStdout(), "HcclCommInitClusterInfoConfig", "call trace: hcclRet ->");

    testing::internal::CaptureStdout();
    EXPECT_EQ(HcclCommDestroy(fakeComm.get()), HCCL_E_PTR);
    AssertOpBaseOuterFuncLog(testing::internal::GetCapturedStdout(), "HcclCommDestroy", "errNo[");
}

TEST_F(OpBaseMiscTest, Ut_OpBaseCollectiveOpsV2_When_CommV2NullOrFail_Expect_OuterFuncNameLog)
{
    auto fakeComm = std::make_shared<hccl::hcclComm>(0, 0, "ut_opbase_ops_v2");
    int dummyBuf = 1;
    int dummyRecvBuf = 11;
    int dummyStream = 2;
    int dummyCommV2 = 3;
    uint64_t counts[2] = {1U, 1U};
    uint64_t displs[2] = {0U, 1U};
    rtStream_t stream = reinterpret_cast<rtStream_t>(&dummyStream);
    rtStream_t opStream = nullptr;
    void* aicpuNotify = nullptr;
    HcclSendRecvItem srItem{};
    srItem.sendRecvType = HCCL_SEND;
    srItem.buf = &dummyBuf;
    srItem.count = 1U;
    srItem.dataType = HCCL_DATA_TYPE_FP32;
    srItem.remoteRank = 0U;
    char commName[128] = {0};
    uint32_t ranks[1] = {0U};
    bool useBackup[1] = {false};
    uint64_t cclBufSize = 0U;

    // Phase 1: commV2 == nullptr -> CHK_PTR_NULL(commV2, func)
    MOCKER(hrtGetHcclV2Support).stubs().will(invoke(HrtGetHcclV2SupportForUt));
    MOCKER(HcclDeviceRefresh).stubs().will(invoke(StubHcclDeviceRefreshZero));
    MOCKER(hrtGetDeviceRefresh).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER(hrtGetStreamId).stubs().will(invoke(+[](HcclRtStream, s32& streamId) -> HcclResult {
        streamId = 1;
        return HCCL_SUCCESS;
    }));
    MOCKER_CPP(&hccl::hcclComm::GetCommunicatorV2).stubs().will(returnValue(static_cast<HcclComm>(nullptr)));

    testing::internal::CaptureStdout();
    EXPECT_EQ(HcclGetCommName(fakeComm.get(), commName), HCCL_E_PTR);
    AssertOpBaseOuterFuncLog(testing::internal::GetCapturedStdout(), "HcclGetCommName", "errNo[");

    testing::internal::CaptureStdout();
    EXPECT_EQ(HcclBroadcastInner(&dummyBuf, 1U, HCCL_DATA_TYPE_FP32, 0U, fakeComm.get(), stream), HCCL_E_PTR);
    AssertOpBaseOuterFuncLog(testing::internal::GetCapturedStdout(), "HcclBroadcastInner", "errNo[");

    testing::internal::CaptureStdout();
    EXPECT_EQ(
        HcclReduceScatterInner(&dummyBuf, &dummyBuf, 1U, HCCL_DATA_TYPE_FP32, HCCL_REDUCE_SUM, fakeComm.get(), stream),
        HCCL_E_PTR);
    AssertOpBaseOuterFuncLog(testing::internal::GetCapturedStdout(), "HcclReduceScatterInner", "errNo[");

    testing::internal::CaptureStdout();
    EXPECT_EQ(
        HcclReduceScatterVInner(
            &dummyBuf, counts, displs, &dummyBuf, 1U, HCCL_DATA_TYPE_FP32, HCCL_REDUCE_SUM, fakeComm.get(), stream),
        HCCL_E_PTR);
    AssertOpBaseOuterFuncLog(testing::internal::GetCapturedStdout(), "HcclReduceScatterVInner", "errNo[");

    testing::internal::CaptureStdout();
    EXPECT_EQ(HcclScatterInner(&dummyBuf, &dummyBuf, 1U, HCCL_DATA_TYPE_FP32, 0U, fakeComm.get(), stream), HCCL_E_PTR);
    AssertOpBaseOuterFuncLog(testing::internal::GetCapturedStdout(), "HcclScatterInner", "errNo[");

    testing::internal::CaptureStdout();
    EXPECT_EQ(HcclAllGatherInner(&dummyBuf, &dummyBuf, 1U, HCCL_DATA_TYPE_FP32, fakeComm.get(), stream), HCCL_E_PTR);
    AssertOpBaseOuterFuncLog(testing::internal::GetCapturedStdout(), "HcclAllGatherInner", "errNo[");

    testing::internal::CaptureStdout();
    EXPECT_EQ(
        HcclAllGatherVInner(&dummyBuf, 1U, &dummyBuf, counts, displs, HCCL_DATA_TYPE_FP32, fakeComm.get(), stream),
        HCCL_E_PTR);
    AssertOpBaseOuterFuncLog(testing::internal::GetCapturedStdout(), "HcclAllGatherVInner", "errNo[");

    testing::internal::CaptureStdout();
    EXPECT_EQ(HcclSendInner(&dummyBuf, 1U, HCCL_DATA_TYPE_FP32, 0U, fakeComm.get(), stream), HCCL_E_PTR);
    AssertOpBaseOuterFuncLog(testing::internal::GetCapturedStdout(), "HcclSendInner", "errNo[");

    testing::internal::CaptureStdout();
    EXPECT_EQ(HcclRecvInner(&dummyBuf, 1U, HCCL_DATA_TYPE_FP32, 0U, fakeComm.get(), stream), HCCL_E_PTR);
    AssertOpBaseOuterFuncLog(testing::internal::GetCapturedStdout(), "HcclRecvInner", "errNo[");

    testing::internal::CaptureStdout();
    EXPECT_EQ(
        HcclAlltoAllInner(
            &dummyBuf, 1U, HCCL_DATA_TYPE_FP32, &dummyRecvBuf, 1U, HCCL_DATA_TYPE_FP32, fakeComm.get(), stream),
        HCCL_E_PTR);
    AssertOpBaseOuterFuncLog(testing::internal::GetCapturedStdout(), "HcclAlltoAllInner", "errNo[");

    testing::internal::CaptureStdout();
    EXPECT_EQ(
        HcclAlltoAllVInner(
            &dummyBuf, counts, displs, HCCL_DATA_TYPE_FP32, &dummyBuf, counts, displs, HCCL_DATA_TYPE_FP32,
            fakeComm.get(), stream),
        HCCL_E_PTR);
    AssertOpBaseOuterFuncLog(testing::internal::GetCapturedStdout(), "HcclAlltoAllVInner", "errNo[");

    testing::internal::CaptureStdout();
    EXPECT_EQ(
        HcclAlltoAllVCInner(
            &dummyBuf, counts, HCCL_DATA_TYPE_FP32, &dummyBuf, HCCL_DATA_TYPE_FP32, fakeComm.get(), stream),
        HCCL_E_PTR);
    AssertOpBaseOuterFuncLog(testing::internal::GetCapturedStdout(), "HcclAlltoAllVCInner", "errNo[");

    testing::internal::CaptureStdout();
    EXPECT_EQ(
        HcclReduceInner(&dummyBuf, &dummyBuf, 1U, HCCL_DATA_TYPE_FP32, HCCL_REDUCE_SUM, 0U, fakeComm.get(), stream),
        HCCL_E_PTR);
    AssertOpBaseOuterFuncLog(testing::internal::GetCapturedStdout(), "HcclReduceInner", "errNo[");

    testing::internal::CaptureStdout();
    EXPECT_EQ(HcclGetAicpuOpStreamAndNotify(fakeComm.get(), &opStream, 1U, &aicpuNotify), HCCL_E_PTR);
    AssertOpBaseOuterFuncLog(testing::internal::GetCapturedStdout(), "HcclGetAicpuOpStreamAndNotify", "errNo[");

    testing::internal::CaptureStdout();
    EXPECT_EQ(HcclBatchSendRecvInner(&srItem, 1U, nullptr, stream), HCCL_E_PTR);
    AssertOpBaseOuterFuncLog(testing::internal::GetCapturedStdout(), "HcclBatchSendRecvInner", "errNo[");

    testing::internal::CaptureStdout();
    EXPECT_EQ(HcclBatchSendRecvInner(&srItem, 1U, fakeComm.get(), stream), HCCL_E_PTR);
    AssertOpBaseOuterFuncLog(testing::internal::GetCapturedStdout(), "HcclBatchSendRecvInner", "errNo[");

    testing::internal::CaptureStdout();
    EXPECT_EQ(HcclCommSuspend(fakeComm.get()), HCCL_E_PTR);
    AssertOpBaseOuterFuncLog(testing::internal::GetCapturedStdout(), "HcclCommSuspend", "errNo[");

    testing::internal::CaptureStdout();
    EXPECT_EQ(HcclCommResume(fakeComm.get()), HCCL_E_PTR);
    AssertOpBaseOuterFuncLog(testing::internal::GetCapturedStdout(), "HcclCommResume", "errNo[");

    testing::internal::CaptureStdout();
    EXPECT_EQ(HcclCommUnsetMemoryRange(fakeComm.get(), &dummyBuf), HCCL_E_PTR);
    AssertOpBaseOuterFuncLog(testing::internal::GetCapturedStdout(), "HcclCommUnsetMemoryRange", "errNo[");

    testing::internal::CaptureStdout();
    EXPECT_EQ(HcclCommActivateCommMemory(fakeComm.get(), &dummyBuf, 64U, 0U, &dummyStream, 0U), HCCL_E_PTR);
    AssertOpBaseOuterFuncLog(testing::internal::GetCapturedStdout(), "HcclCommActivateCommMemory", "errNo[");

    testing::internal::CaptureStdout();
    EXPECT_EQ(HcclCommDeactivateCommMemory(fakeComm.get(), &dummyBuf), HCCL_E_PTR);
    AssertOpBaseOuterFuncLog(testing::internal::GetCapturedStdout(), "HcclCommDeactivateCommMemory", "errNo[");

    testing::internal::CaptureStdout();
    EXPECT_EQ(HcclCommWorkingDevNicSet(fakeComm.get(), ranks, useBackup, 1U), HCCL_E_PTR);
    AssertOpBaseOuterFuncLog(testing::internal::GetCapturedStdout(), "HcclCommWorkingDevNicSet", "errNo[");

    testing::internal::CaptureStdout();
    EXPECT_EQ(CommGetCCLBufSizeCfg(fakeComm.get(), &cclBufSize), HCCL_E_PTR);
    AssertOpBaseOuterFuncLog(testing::internal::GetCapturedStdout(), "CommGetCCLBufSizeCfg", "errNo[");
    GlobalMockObject::verify();

    // Phase 2: commV2 != nullptr -> CHK_RET(*V2(...), func)
    MOCKER(hrtGetHcclV2Support).stubs().will(invoke(HrtGetHcclV2SupportForUt));
    MOCKER(HcclDeviceRefresh).stubs().will(invoke(StubHcclDeviceRefreshZero));
    MOCKER(hrtGetDeviceRefresh).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER(hrtGetStreamId).stubs().will(invoke(+[](HcclRtStream, s32& streamId) -> HcclResult {
        streamId = 1;
        return HCCL_SUCCESS;
    }));
    MOCKER_CPP(&hccl::hcclComm::GetCommunicatorV2).stubs().will(returnValue(static_cast<HcclComm>(&dummyCommV2)));
    MOCKER(HcclGetCommNameV2).stubs().will(returnValue(HCCL_E_INTERNAL));
    MOCKER(HcclBroadcastV2).stubs().will(returnValue(HCCL_E_INTERNAL));
    MOCKER(HcclReduceScatterV2).stubs().will(returnValue(HCCL_E_INTERNAL));
    MOCKER(HcclReduceScatterVV2).stubs().will(returnValue(HCCL_E_INTERNAL));
    MOCKER(HcclScatterV2).stubs().will(returnValue(HCCL_E_INTERNAL));
    MOCKER(HcclAllGatherV2).stubs().will(returnValue(HCCL_E_INTERNAL));
    MOCKER(HcclAllGatherVV2).stubs().will(returnValue(HCCL_E_INTERNAL));
    MOCKER(HcclSendV2).stubs().will(returnValue(HCCL_E_INTERNAL));
    MOCKER(HcclRecvV2).stubs().will(returnValue(HCCL_E_INTERNAL));
    MOCKER(HcclAlltoAllV2).stubs().will(returnValue(HCCL_E_INTERNAL));
    MOCKER(HcclAlltoAllVV2).stubs().will(returnValue(HCCL_E_INTERNAL));
    MOCKER(HcclAlltoAllVCV2).stubs().will(returnValue(HCCL_E_INTERNAL));
    MOCKER(HcclReduceV2).stubs().will(returnValue(HCCL_E_INTERNAL));
    MOCKER(HcclGetAicpuOpStreamAndNotifyV2).stubs().will(returnValue(HCCL_E_INTERNAL));
    MOCKER(HcclBatchSendRecvV2).stubs().will(returnValue(HCCL_E_INTERNAL));
    MOCKER(HcclCommSuspendV2).stubs().will(returnValue(HCCL_E_INTERNAL));
    MOCKER(HcclCommResumeV2).stubs().will(returnValue(HCCL_E_INTERNAL));
    MOCKER(HcclCommUnsetMemoryRangeV2).stubs().will(returnValue(HCCL_E_INTERNAL));
    MOCKER(HcclCommActivateCommMemoryV2).stubs().will(returnValue(HCCL_E_INTERNAL));
    MOCKER(HcclCommDeactivateCommMemoryV2).stubs().will(returnValue(HCCL_E_INTERNAL));
    MOCKER(HcclCommWorkingDevNicSetV2).stubs().will(returnValue(HCCL_E_INTERNAL));
    MOCKER(CommGetCCLBufSizeCfgV2).stubs().will(returnValue(HCCL_E_INTERNAL));

    testing::internal::CaptureStdout();
    EXPECT_EQ(HcclGetCommName(fakeComm.get(), commName), HCCL_E_INTERNAL);
    AssertOpBaseOuterFuncLog(testing::internal::GetCapturedStdout(), "HcclGetCommName", "call trace: hcclRet ->");

    testing::internal::CaptureStdout();
    EXPECT_EQ(HcclBroadcastInner(&dummyBuf, 1U, HCCL_DATA_TYPE_FP32, 0U, fakeComm.get(), stream), HCCL_E_INTERNAL);
    AssertOpBaseOuterFuncLog(testing::internal::GetCapturedStdout(), "HcclBroadcastInner", "call trace: hcclRet ->");

    testing::internal::CaptureStdout();
    EXPECT_EQ(
        HcclReduceScatterInner(&dummyBuf, &dummyBuf, 1U, HCCL_DATA_TYPE_FP32, HCCL_REDUCE_SUM, fakeComm.get(), stream),
        HCCL_E_INTERNAL);
    AssertOpBaseOuterFuncLog(
        testing::internal::GetCapturedStdout(), "HcclReduceScatterInner", "call trace: hcclRet ->");

    testing::internal::CaptureStdout();
    EXPECT_EQ(
        HcclReduceScatterVInner(
            &dummyBuf, counts, displs, &dummyBuf, 1U, HCCL_DATA_TYPE_FP32, HCCL_REDUCE_SUM, fakeComm.get(), stream),
        HCCL_E_INTERNAL);
    AssertOpBaseOuterFuncLog(
        testing::internal::GetCapturedStdout(), "HcclReduceScatterVInner", "call trace: hcclRet ->");

    testing::internal::CaptureStdout();
    EXPECT_EQ(
        HcclScatterInner(&dummyBuf, &dummyBuf, 1U, HCCL_DATA_TYPE_FP32, 0U, fakeComm.get(), stream), HCCL_E_INTERNAL);
    AssertOpBaseOuterFuncLog(testing::internal::GetCapturedStdout(), "HcclScatterInner", "call trace: hcclRet ->");

    testing::internal::CaptureStdout();
    EXPECT_EQ(
        HcclAllGatherInner(&dummyBuf, &dummyBuf, 1U, HCCL_DATA_TYPE_FP32, fakeComm.get(), stream), HCCL_E_INTERNAL);
    AssertOpBaseOuterFuncLog(testing::internal::GetCapturedStdout(), "HcclAllGatherInner", "call trace: hcclRet ->");

    testing::internal::CaptureStdout();
    EXPECT_EQ(
        HcclAllGatherVInner(&dummyBuf, 1U, &dummyBuf, counts, displs, HCCL_DATA_TYPE_FP32, fakeComm.get(), stream),
        HCCL_E_INTERNAL);
    AssertOpBaseOuterFuncLog(testing::internal::GetCapturedStdout(), "HcclAllGatherVInner", "call trace: hcclRet ->");

    testing::internal::CaptureStdout();
    EXPECT_EQ(HcclSendInner(&dummyBuf, 1U, HCCL_DATA_TYPE_FP32, 0U, fakeComm.get(), stream), HCCL_E_INTERNAL);
    AssertOpBaseOuterFuncLog(testing::internal::GetCapturedStdout(), "HcclSendInner", "call trace: hcclRet ->");

    testing::internal::CaptureStdout();
    EXPECT_EQ(HcclRecvInner(&dummyBuf, 1U, HCCL_DATA_TYPE_FP32, 0U, fakeComm.get(), stream), HCCL_E_INTERNAL);
    AssertOpBaseOuterFuncLog(testing::internal::GetCapturedStdout(), "HcclRecvInner", "call trace: hcclRet ->");

    testing::internal::CaptureStdout();
    EXPECT_EQ(
        HcclAlltoAllInner(
            &dummyBuf, 1U, HCCL_DATA_TYPE_FP32, &dummyRecvBuf, 1U, HCCL_DATA_TYPE_FP32, fakeComm.get(), stream),
        HCCL_E_INTERNAL);
    AssertOpBaseOuterFuncLog(testing::internal::GetCapturedStdout(), "HcclAlltoAllInner", "call trace: hcclRet ->");

    testing::internal::CaptureStdout();
    EXPECT_EQ(
        HcclAlltoAllVInner(
            &dummyBuf, counts, displs, HCCL_DATA_TYPE_FP32, &dummyBuf, counts, displs, HCCL_DATA_TYPE_FP32,
            fakeComm.get(), stream),
        HCCL_E_INTERNAL);
    AssertOpBaseOuterFuncLog(testing::internal::GetCapturedStdout(), "HcclAlltoAllVInner", "call trace: hcclRet ->");

    testing::internal::CaptureStdout();
    EXPECT_EQ(
        HcclAlltoAllVCInner(
            &dummyBuf, counts, HCCL_DATA_TYPE_FP32, &dummyBuf, HCCL_DATA_TYPE_FP32, fakeComm.get(), stream),
        HCCL_E_INTERNAL);
    AssertOpBaseOuterFuncLog(testing::internal::GetCapturedStdout(), "HcclAlltoAllVCInner", "call trace: hcclRet ->");

    testing::internal::CaptureStdout();
    EXPECT_EQ(
        HcclReduceInner(&dummyBuf, &dummyBuf, 1U, HCCL_DATA_TYPE_FP32, HCCL_REDUCE_SUM, 0U, fakeComm.get(), stream),
        HCCL_E_INTERNAL);
    AssertOpBaseOuterFuncLog(testing::internal::GetCapturedStdout(), "HcclReduceInner", "call trace: hcclRet ->");

    testing::internal::CaptureStdout();
    EXPECT_EQ(HcclGetAicpuOpStreamAndNotify(fakeComm.get(), &opStream, 1U, &aicpuNotify), HCCL_E_INTERNAL);
    AssertOpBaseOuterFuncLog(
        testing::internal::GetCapturedStdout(), "HcclGetAicpuOpStreamAndNotify", "call trace: hcclRet ->");

    testing::internal::CaptureStdout();
    EXPECT_EQ(HcclBatchSendRecvInner(&srItem, 1U, fakeComm.get(), stream), HCCL_E_INTERNAL);
    AssertOpBaseOuterFuncLog(
        testing::internal::GetCapturedStdout(), "HcclBatchSendRecvInner", "call trace: hcclRet ->");

    testing::internal::CaptureStdout();
    EXPECT_EQ(HcclCommSuspend(fakeComm.get()), HCCL_E_INTERNAL);
    AssertOpBaseOuterFuncLog(testing::internal::GetCapturedStdout(), "HcclCommSuspend", "call trace: hcclRet ->");

    testing::internal::CaptureStdout();
    EXPECT_EQ(HcclCommResume(fakeComm.get()), HCCL_E_INTERNAL);
    AssertOpBaseOuterFuncLog(testing::internal::GetCapturedStdout(), "HcclCommResume", "call trace: hcclRet ->");

    testing::internal::CaptureStdout();
    EXPECT_EQ(HcclCommUnsetMemoryRange(fakeComm.get(), &dummyBuf), HCCL_E_INTERNAL);
    AssertOpBaseOuterFuncLog(
        testing::internal::GetCapturedStdout(), "HcclCommUnsetMemoryRange", "call trace: hcclRet ->");

    testing::internal::CaptureStdout();
    EXPECT_EQ(HcclCommActivateCommMemory(fakeComm.get(), &dummyBuf, 64U, 0U, &dummyStream, 0U), HCCL_E_INTERNAL);
    AssertOpBaseOuterFuncLog(
        testing::internal::GetCapturedStdout(), "HcclCommActivateCommMemory", "call trace: hcclRet ->");

    testing::internal::CaptureStdout();
    EXPECT_EQ(HcclCommDeactivateCommMemory(fakeComm.get(), &dummyBuf), HCCL_E_INTERNAL);
    AssertOpBaseOuterFuncLog(
        testing::internal::GetCapturedStdout(), "HcclCommDeactivateCommMemory", "call trace: hcclRet ->");

    testing::internal::CaptureStdout();
    EXPECT_EQ(HcclCommWorkingDevNicSet(fakeComm.get(), ranks, useBackup, 1U), HCCL_E_INTERNAL);
    AssertOpBaseOuterFuncLog(
        testing::internal::GetCapturedStdout(), "HcclCommWorkingDevNicSet", "call trace: hcclRet ->");

    testing::internal::CaptureStdout();
    EXPECT_EQ(CommGetCCLBufSizeCfg(fakeComm.get(), &cclBufSize), HCCL_E_INTERNAL);
    AssertOpBaseOuterFuncLog(testing::internal::GetCapturedStdout(), "CommGetCCLBufSizeCfg", "call trace: hcclRet ->");
}

TEST_F(OpBaseMiscTest, Ut_OpBaseInitV2_When_V2Fails_Expect_OuterFuncNameLog)
{
    int32_t devices[1] = {0};
    HcclComm comms[1] = {nullptr};
    HcclComm outComm = nullptr;
    HcclCommConfig cfg{};
    HcclCommConfigInit(&cfg);
    HcclRootInfo rootInfo{};
    uint32_t subRanks[1] = {0U};
    auto globalComm = std::make_shared<hccl::hcclComm>(0, 0, "ut_sub_global_v2");
    HcclComm globalHandle = globalComm.get();
    HcclComm subHandle = nullptr;
    int dummyCommV2 = 7;

    MOCKER(hrtGetHcclV2Support).stubs().will(invoke(HrtGetHcclV2SupportForUt));
    MOCKER(HcclDeviceRefresh).stubs().will(invoke(StubHcclDeviceRefreshZero));
    MOCKER(HcclCommInitAllV2).stubs().will(returnValue(HCCL_E_INTERNAL));
    MOCKER(HcclCommInitClusterInfoMemConfigV2).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER(HcclCreateSubCommConfigV2).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER(HcclCommInitRootInfoV2).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER(HcclCommInitRootInfoConfigV2).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER(HcclCommInitRootInfoScalableV2).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER(HcclCommInitCollComm).stubs().will(returnValue(HCCL_E_INTERNAL));
    MOCKER(HcclCommDestroyV2).stubs().will(returnValue(HCCL_E_INTERNAL));
    MOCKER_CPP(&hccl::hcclComm::GetCommunicatorV2).stubs().will(returnValue(static_cast<HcclComm>(&dummyCommV2)));

    testing::internal::CaptureStdout();
    EXPECT_EQ(HcclCommInitAll(1U, devices, comms), HCCL_E_INTERNAL);
    AssertOpBaseOuterFuncLog(testing::internal::GetCapturedStdout(), "HcclCommInitAll", "call trace: hcclRet ->");

    testing::internal::CaptureStdout();
    EXPECT_EQ(HcclCommInitClusterInfoMemConfig("{\"rank_table\":{}}", 0U, &cfg, &outComm), HCCL_E_INTERNAL);
    AssertOpBaseOuterFuncLog(
        testing::internal::GetCapturedStdout(), "HcclCommInitClusterInfoMemConfig", "call trace: hcclRet ->");

    testing::internal::CaptureStdout();
    EXPECT_EQ(HcclCreateSubCommConfig(&globalHandle, 1U, subRanks, 1U, 0U, &cfg, &subHandle), HCCL_E_INTERNAL);
    AssertOpBaseOuterFuncLog(
        testing::internal::GetCapturedStdout(), "HcclCreateSubCommConfig", "call trace: hcclRet ->");

    testing::internal::CaptureStdout();
    EXPECT_EQ(HcclCommInitRootInfo(1U, &rootInfo, 0U, &outComm), HCCL_E_INTERNAL);
    AssertOpBaseOuterFuncLog(
        testing::internal::GetCapturedStdout(), "HcclCommInitRootInfoInner", "call trace: hcclRet ->");

    testing::internal::CaptureStdout();
    EXPECT_EQ(HcclCommInitRootInfoConfig(1U, &rootInfo, 0U, &cfg, &outComm), HCCL_E_INTERNAL);
    AssertOpBaseOuterFuncLog(
        testing::internal::GetCapturedStdout(), "HcclCommInitRootInfoConfigInner", "call trace: hcclRet ->");

    testing::internal::CaptureStdout();
    EXPECT_EQ(HcclCommInitRootInfoScalable(1U, 1U, &rootInfo, 0U, 0U, &cfg, &outComm), HCCL_E_INTERNAL);
    AssertOpBaseOuterFuncLog(
        testing::internal::GetCapturedStdout(), "HcclCommInitRootInfoScalableInner", "call trace: hcclRet ->");
}
