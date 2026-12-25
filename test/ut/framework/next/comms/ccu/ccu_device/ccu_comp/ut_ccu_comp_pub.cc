/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <arpa/inet.h>
#include <cstring>
#include <memory>

#include "gtest/gtest.h"
#include <mockcpp/mockcpp.hpp>

#include "comm_engine/ccu/ccu_device_pub.h"
#include "ccu_device.h"
#include "ccu_comp.h"
#include "hccl_common.h"
#include "buffer.h"
#include "local_ub_rma_buffer.h"
#include "orion_adapter_hccp.h"
#include "rdma_handle_manager.h"
#include "env_config/env_config_v2.h"

#include "unified_platform/ccu/ccu_device/ccu_component/ccu_component.h"

#include "ccu_pfe_cfg_mgr.h"

#define private public
#define protected public
#include "ccu_comp.h"
#undef protected
#undef private

using namespace hcomm;

class CcuCompPubTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        mockcpp::GlobalMockObject::verify();
        mockcpp::GlobalMockObject::reset();
    }
    static void TearDownTestCase()
    {
        mockcpp::GlobalMockObject::verify();
        mockcpp::GlobalMockObject::reset();
    }
    void SetUp() override
    {
        mockcpp::GlobalMockObject::verify();
        mockcpp::GlobalMockObject::reset();
    }
    void TearDown() override
    {
        mockcpp::GlobalMockObject::verify();
        mockcpp::GlobalMockObject::reset();
    }

    // Helpers to stub CcuComponent member functions
    void StubSetTaskKill(const HcclResult ret)
    {
        MOCKER_CPP(&CcuComponent::SetTaskKill).stubs().will(returnValue(ret));
        MOCKER_CPP(&Hccl::CcuComponent::SetTaskKill).stubs().will(returnValue(ret));
    }
    void StubSetTaskKillDone(const HcclResult ret)
    {
        MOCKER_CPP(&CcuComponent::SetTaskKillDone).stubs().will(returnValue(ret));
        MOCKER_CPP(&Hccl::CcuComponent::SetTaskKillDone).stubs().will(returnValue(ret));
    }
    void StubCleanTaskKillState(const HcclResult ret)
    {
        MOCKER_CPP(&CcuComponent::CleanTaskKillState).stubs().will(returnValue(ret));
        MOCKER_CPP(&Hccl::CcuComponent::CleanTaskKillState).stubs().will(returnValue(ret));
    }
    void StubCleanDieCkes(const HcclResult ret)
    {
        MOCKER_CPP(&CcuComponent::CleanDieCkes).stubs().with(mockcpp::any()).will(returnValue(ret));
        MOCKER_CPP(&Hccl::CcuComponent::CleanDieCkes).stubs().with(mockcpp::any()).will(returnValue(ret));
    }
};

// CcuSetTaskKill: invalid deviceLogicId -> HCCL_E_PARA
TEST_F(CcuCompPubTest, Ut_CcuSetTaskKillWhenDeviceIdInvalidExpectHcclEPara)
{
    const int32_t badId = static_cast<int32_t>(MAX_MODULE_DEVICE_NUM); // out of range
    auto ret = CcuSetTaskKill(-1);
    EXPECT_EQ(ret, HcclResult::HCCL_E_PARA);
    ret = CcuSetTaskKill(badId);
    EXPECT_EQ(ret, HcclResult::HCCL_E_PARA);
}

// CcuSetTaskKill: valid deviceLogicId forwards to CcuComponent::SetTaskKill
TEST_F(CcuCompPubTest, Ut_CcuSetTaskKillWhenUnderlyingSucceedsExpectSuccess)
{
    StubSetTaskKill(HcclResult::HCCL_SUCCESS);
    auto ret = CcuSetTaskKill(0);
    EXPECT_EQ(ret, HcclResult::HCCL_SUCCESS);
}

TEST_F(CcuCompPubTest, Ut_CcuSetTaskKillWhenUnderlyingFailsExpectFailure)
{
    StubSetTaskKill(HcclResult::HCCL_E_INTERNAL);
    auto ret = CcuSetTaskKill(0);
    EXPECT_EQ(ret, HcclResult::HCCL_E_INTERNAL);
}

// CcuSetTaskKillDone: invalid deviceLogicId -> HCCL_E_PARA
TEST_F(CcuCompPubTest, Ut_CcuSetTaskKillDoneWhenDeviceIdInvalidExpectHcclEPara)
{
    auto ret = CcuSetTaskKillDone(-2);
    EXPECT_EQ(ret, HcclResult::HCCL_E_PARA);
    ret = CcuSetTaskKillDone(static_cast<int32_t>(MAX_MODULE_DEVICE_NUM));
    EXPECT_EQ(ret, HcclResult::HCCL_E_PARA);
}

// CcuSetTaskKillDone: forwards to CcuComponent::SetTaskKillDone
TEST_F(CcuCompPubTest, Ut_CcuSetTaskKillDoneWhenUnderlyingSucceedsExpectSuccess)
{
    StubSetTaskKillDone(HcclResult::HCCL_SUCCESS);
    auto ret = CcuSetTaskKillDone(0);
    EXPECT_EQ(ret, HcclResult::HCCL_SUCCESS);
}

TEST_F(CcuCompPubTest, Ut_CcuSetTaskKillDoneWhenUnderlyingFailsExpectFailure)
{
    StubSetTaskKillDone(HcclResult::HCCL_E_INTERNAL);
    auto ret = CcuSetTaskKillDone(0);
    EXPECT_EQ(ret, HcclResult::HCCL_E_INTERNAL);
}

// CcuCleanTaskKillState: invalid deviceLogicId -> HCCL_E_PARA
TEST_F(CcuCompPubTest, Ut_CcuCleanTaskKillStateWhenDeviceIdInvalidExpectHcclEPara)
{
    auto ret = CcuCleanTaskKillState(-5);
    EXPECT_EQ(ret, HcclResult::HCCL_E_PARA);
    ret = CcuCleanTaskKillState(static_cast<int32_t>(MAX_MODULE_DEVICE_NUM));
    EXPECT_EQ(ret, HcclResult::HCCL_E_PARA);
}

// CcuCleanTaskKillState: forwards to CcuComponent::CleanTaskKillState
TEST_F(CcuCompPubTest, Ut_CcuCleanTaskKillStateWhenUnderlyingSucceedsExpectSuccess)
{
    StubCleanTaskKillState(HcclResult::HCCL_SUCCESS);
    auto ret = CcuCleanTaskKillState(0);
    EXPECT_EQ(ret, HcclResult::HCCL_SUCCESS);
}

TEST_F(CcuCompPubTest, Ut_CcuCleanTaskKillStateWhenUnderlyingFailsExpectFailure)
{
    StubCleanTaskKillState(HcclResult::HCCL_E_INTERNAL);
    auto ret = CcuCleanTaskKillState(0);
    EXPECT_EQ(ret, HcclResult::HCCL_E_INTERNAL);
}

// CcuCleanDieCkes: invalid deviceLogicId -> HCCL_E_PARA
TEST_F(CcuCompPubTest, Ut_CcuCleanDieCkesWhenDeviceIdInvalidExpectHcclEPara)
{
    auto ret = CcuCleanDieCkes(-1, 0);
    EXPECT_EQ(ret, HcclResult::HCCL_E_PARA);
    ret = CcuCleanDieCkes(static_cast<int32_t>(MAX_MODULE_DEVICE_NUM), 1);
    EXPECT_EQ(ret, HcclResult::HCCL_E_PARA);
}

// CcuCleanDieCkes: forwards to CcuComponent::CleanDieCkes
TEST_F(CcuCompPubTest, Ut_CcuCleanDieCkesWhenUnderlyingSucceedsExpectSuccess)
{
    StubCleanDieCkes(HcclResult::HCCL_SUCCESS);
    auto ret = CcuCleanDieCkes(0, 1);
    EXPECT_EQ(ret, HcclResult::HCCL_SUCCESS);
}

TEST_F(CcuCompPubTest, Ut_CcuCleanDieCkesWhenUnderlyingFailsExpectFailure)
{
    StubCleanDieCkes(HcclResult::HCCL_E_INTERNAL);
    auto ret = CcuCleanDieCkes(0, 1);
    EXPECT_EQ(ret, HcclResult::HCCL_E_INTERNAL);
}

namespace {

uint32_t gCapturedLoopJettyQos = 0U;
GetTpInfoParam gCapturedLoopTpParam{};

HcclResult
StubHccpUbCreateJettyCaptureQos(const CtxHandle, const HrtRaUbCreateJettyParam& req, HrtRaUbJettyCreatedOutParam&)
{
    gCapturedLoopJettyQos = req.qos;
    return HcclResult::HCCL_SUCCESS;
}

HcclResult StubHccpUbTpImportJettyOk(
    const CtxHandle, u8*, const u32, const u32, const JettyImportCfg&, HrtRaUbJettyImportedOutParam&)
{
    return HcclResult::HCCL_SUCCESS;
}

HcclResult StubTpMgrGetLoopTpInfo(TpMgr*, const GetTpInfoParam& param, TpInfo& tpInfo)
{
    gCapturedLoopTpParam = param;
    tpInfo.tpHandle = 0xABCDULL;
    tpInfo.hasMappedJettyPriority = true;
    tpInfo.mappedJettyPriority = 2U;
    return HcclResult::HCCL_SUCCESS;
}

CommAddr MakeLoopCommAddr(const char* dotted)
{
    CommAddr commAddr{};
    commAddr.type = COMM_ADDR_TYPE_IP_V4;
    EXPECT_EQ(inet_pton(AF_INET, dotted, &commAddr.addr), 1);
    return commAddr;
}

void PrepareLoopJettyTestFixture(
    CcuComponent& comp, const uint8_t dieId, const CommAddr& commAddr, const uint32_t mappedJettyPriority)
{
    comp.devPhyId_ = 0U;
    comp.userDevId_ = 0;

    const std::pair<Hccl::TokenIdHandle, uint32_t> fakeTokenInfo
        = std::make_pair(reinterpret_cast<Hccl::TokenIdHandle>(0x88888888ULL), 1U);
    MOCKER_CPP(&Hccl::RdmaHandleManager::GetTokenIdInfo).stubs().will(returnValue(fakeTokenInfo));
    MOCKER(Hccl::HrtRaUbLocalMemReg).stubs().will(returnValue(Hccl::HrtRaUbLocalMemRegOutParam()));

    auto buffer = std::make_shared<Hccl::Buffer>(0x1000ULL, 4096ULL);
    comp.ccuRmaBufferMap_[dieId]
        = std::make_unique<Hccl::LocalUbRmaBuffer>(buffer, reinterpret_cast<RdmaHandle>(0x200));

    CcuComponent::LoopTpInfoCache tpInfoCache{};
    tpInfoCache.tpInfo.tpHandle = 0xABCDULL;
    tpInfoCache.tpInfo.hasMappedJettyPriority = true;
    tpInfoCache.tpInfo.mappedJettyPriority = mappedJettyPriority;
    tpInfoCache.commAddr = commAddr;
    comp.tpInfoMap_[dieId] = tpInfoCache;

    CcuComponent::LoopTpAttrCache tpAttrCache{};
    tpAttrCache.tpAttrInfo.tpAttr.at = 1U;
    comp.tpAttrInfoMap_[dieId] = tpAttrCache;

    MOCKER_CPP(&Hccl::RdmaHandleManager::GetByIp).stubs().will(returnValue(reinterpret_cast<RdmaHandle>(0x300)));
    MOCKER_CPP(&Hccl::RdmaHandleManager::GetJfcHandle)
        .stubs()
        .will(returnValue(static_cast<Hccl::JfcHandle>(0x400ULL)));
    MOCKER(HccpUbCreateJetty).stubs().will(invoke(StubHccpUbCreateJettyCaptureQos));
    MOCKER(HccpUbTpImportJetty).stubs().will(invoke(StubHccpUbTpImportJettyOk));
}

} // namespace

TEST_F(CcuCompPubTest, Ut_CreateAndImportLoopJettys_When_MappedPrioritySet_Expect_QosApplied)
{
    gCapturedLoopJettyQos = 0U;
    CcuComponent comp{};
    const uint8_t dieId = 0U;
    const CommAddr commAddr = MakeLoopCommAddr("127.0.0.1");
    PrepareLoopJettyTestFixture(comp, dieId, commAddr, 5U);

    JettyInfo jettyInfo{};
    jettyInfo.taJettyId = 100U;
    jettyInfo.sqBufVa = 0x2000ULL;
    jettyInfo.sqBufSize = 1024U;
    jettyInfo.sqDepth = 4U;

    EXPECT_EQ(comp.CreateAndImportLoopJettys(dieId, commAddr, {jettyInfo}), HcclResult::HCCL_SUCCESS);
    EXPECT_EQ(gCapturedLoopJettyQos, 5U);
}

TEST_F(CcuCompPubTest, Ut_CreateAndImportLoopJettys_When_NoMappedPriority_Expect_DefaultQos)
{
    gCapturedLoopJettyQos = 0U;
    CcuComponent comp{};
    const uint8_t dieId = 1U;
    const CommAddr commAddr = MakeLoopCommAddr("127.0.0.2");
    PrepareLoopJettyTestFixture(comp, dieId, commAddr, 0U);
    comp.tpInfoMap_[dieId].tpInfo.hasMappedJettyPriority = false;

    JettyInfo jettyInfo{};
    jettyInfo.taJettyId = 101U;
    jettyInfo.sqBufVa = 0x3000ULL;
    jettyInfo.sqBufSize = 512U;
    jettyInfo.sqDepth = 4U;

    EXPECT_EQ(comp.CreateAndImportLoopJettys(dieId, commAddr, {jettyInfo}), HcclResult::HCCL_SUCCESS);
    EXPECT_EQ(gCapturedLoopJettyQos, static_cast<uint32_t>(EnvConfig::UB_QOS_DEFAULT));
}

TEST_F(CcuCompPubTest, Ut_CreateCcuRmaBuffer_When_XnSegQueryFailed_Expect_NoResidualInMaps)
{
    CcuComponent comp{};
    comp.userDevId_ = 0;
    comp.devPhyId_ = 0U;
    comp.dieEnableFlags_ = {true, false};
    comp.loopFeCommAddrMap_[0] = std::make_pair(0U, MakeLoopCommAddr("127.0.0.1"));

    auto& specs = CcuResSpecifications::GetInstance(comp.userDevId_);
    specs.dieEnableFlags_ = {true, false};
    specs.resSpecs_[0].resourceAddr = 0xE7FFBF800000ULL;

    const std::pair<Hccl::TokenIdHandle, uint32_t> fakeTokenInfo
        = std::make_pair(reinterpret_cast<Hccl::TokenIdHandle>(0x88888888ULL), 1U);
    MOCKER_CPP(&Hccl::RdmaHandleManager::GetTokenIdInfo).stubs().will(returnValue(fakeTokenInfo));
    MOCKER_CPP(&Hccl::RdmaHandleManager::GetByIp).stubs().will(returnValue(reinterpret_cast<RdmaHandle>(0x300)));
    MOCKER_CPP(&Hccl::RdmaHandleManager::IsHandleValid).stubs().will(returnValue(true));
    MOCKER(Hccl::HrtRaUbLocalMemReg).stubs().will(returnValue(Hccl::HrtRaUbLocalMemRegOutParam()));
    // XN 取段失败：此时 ccu 段缓冲已构造，必须随局部变量析构而解注册
    MOCKER_CPP(&CcuResSpecifications::GetCcuMemInfoByType).stubs().will(returnValue(HcclResult::HCCL_E_PARA));

    EXPECT_EQ(comp.CreateCcuRmaBuffer(), HcclResult::HCCL_E_PARA);
    EXPECT_TRUE(comp.ccuRmaBufferMap_.empty());
    EXPECT_TRUE(comp.segCcuRmaBufferMap_.empty());
}

namespace {
// 与 XnSegQueryFailed 用例一致的前置：填好 die 使能、资源基址与 XN/CKE 段规格
void PrepareSegSpecs(CcuResSpecifications& specs, const uint64_t resourceAddr)
{
    specs.dieEnableFlags_ = {true, false};
    specs.resSpecs_[0].resourceAddr = resourceAddr;
    specs.resSpecs_[0].memInfoNum = CCU_EXCHANGE_SEG_NUM;
    auto& segList = specs.resSpecs_[0].memInfoList;
    segList[CcuMemTypeToSegIndex(CcuMemType::XN)] = CcuMemSegment{resourceAddr + 0x100000ULL, 256U * 1024U};
    segList[CcuMemTypeToSegIndex(CcuMemType::CKE)] = CcuMemSegment{resourceAddr + 0x140000ULL, 64U * 1024U};
}

// 注册返回非 0 handle：真实 LocalUbRmaBuffer 以 reqReg.handle != 0 作为解注册前提
Hccl::HrtRaUbLocalMemRegOutParam MakeRegOutParamWithHandle(const Hccl::LocMemHandle handle)
{
    Hccl::HrtRaUbLocalMemRegOutParam outParam{};
    outParam.handle = handle;
    return outParam;
}
} // namespace

TEST_F(CcuCompPubTest, Ut_CreateCcuRmaBuffer_When_Normal_Expect_SegMapsFilled)
{
    CcuComponent comp{};
    comp.userDevId_ = 0;
    comp.devPhyId_ = 0U;
    comp.dieEnableFlags_ = {true, false};
    comp.loopFeCommAddrMap_[0] = std::make_pair(0U, MakeLoopCommAddr("127.0.0.1"));

    const uint64_t resourceAddr = 0xE7FFBF800000ULL;
    auto& specs = CcuResSpecifications::GetInstance(comp.userDevId_);
    PrepareSegSpecs(specs, resourceAddr);

    const std::pair<Hccl::TokenIdHandle, uint32_t> fakeTokenInfo
        = std::make_pair(reinterpret_cast<Hccl::TokenIdHandle>(0x88888888ULL), 1U);
    MOCKER_CPP(&Hccl::RdmaHandleManager::GetTokenIdInfo).stubs().will(returnValue(fakeTokenInfo));
    MOCKER_CPP(&Hccl::RdmaHandleManager::GetByIp).stubs().will(returnValue(reinterpret_cast<RdmaHandle>(0x300)));
    MOCKER_CPP(&Hccl::RdmaHandleManager::IsHandleValid).stubs().will(returnValue(true));
    MOCKER(Hccl::HrtRaUbLocalMemReg).stubs().will(returnValue(Hccl::HrtRaUbLocalMemRegOutParam()));

    ASSERT_EQ(comp.CreateCcuRmaBuffer(), HcclResult::HCCL_SUCCESS);
    ASSERT_EQ(comp.ccuRmaBufferMap_.count(0), 1U);
    ASSERT_EQ(comp.segCcuRmaBufferMap_.count(0), 1U);
    const auto& segRow = comp.segCcuRmaBufferMap_[0];
    const auto& xnRmaBuffer = segRow[CcuMemTypeToSegIndex(CcuMemType::XN)];
    const auto& ckeRmaBuffer = segRow[CcuMemTypeToSegIndex(CcuMemType::CKE)];
    // 两段都按规格里的地址/长度注册，且互不串位
    ASSERT_NE(xnRmaBuffer, nullptr);
    ASSERT_NE(ckeRmaBuffer, nullptr);
    EXPECT_EQ(xnRmaBuffer->GetBuf()->GetAddr(), resourceAddr + 0x100000ULL);
    EXPECT_EQ(xnRmaBuffer->GetBuf()->GetSize(), 256ULL * 1024ULL);
    EXPECT_EQ(ckeRmaBuffer->GetBuf()->GetAddr(), resourceAddr + 0x140000ULL);
    EXPECT_EQ(ckeRmaBuffer->GetBuf()->GetSize(), 64ULL * 1024ULL);
}

TEST_F(CcuCompPubTest, Ut_Deinit_After_SegFilled_Expect_MapsCleared)
{
    CcuComponent comp{};
    comp.userDevId_ = 0;
    comp.devPhyId_ = 0U;
    comp.dieEnableFlags_ = {true, false};
    comp.loopFeCommAddrMap_[0] = std::make_pair(0U, MakeLoopCommAddr("127.0.0.1"));

    auto& specs = CcuResSpecifications::GetInstance(comp.userDevId_);
    PrepareSegSpecs(specs, 0xE7FFBF800000ULL);

    const std::pair<Hccl::TokenIdHandle, uint32_t> fakeTokenInfo
        = std::make_pair(reinterpret_cast<Hccl::TokenIdHandle>(0x88888888ULL), 1U);
    MOCKER_CPP(&Hccl::RdmaHandleManager::GetTokenIdInfo).stubs().will(returnValue(fakeTokenInfo));
    MOCKER_CPP(&Hccl::RdmaHandleManager::GetByIp).stubs().will(returnValue(reinterpret_cast<RdmaHandle>(0x300)));
    MOCKER_CPP(&Hccl::RdmaHandleManager::IsHandleValid).stubs().will(returnValue(true));
    MOCKER(Hccl::HrtRaUbLocalMemReg).stubs().will(returnValue(MakeRegOutParamWithHandle(0x1ULL)));

    ASSERT_EQ(comp.CreateCcuRmaBuffer(), HcclResult::HCCL_SUCCESS);
    // 整块 + XN + CKE 三份注册都已入账
    ASSERT_EQ(comp.ccuRmaBufferMap_.count(0), 1U);
    ASSERT_EQ(comp.segCcuRmaBufferMap_.count(0), 1U);

    EXPECT_EQ(comp.Deinit(), HcclResult::HCCL_SUCCESS);
    // Deinit 必须清账：删掉 clear 这两行，map 会只增不减，本用例立刻失败
    EXPECT_TRUE(comp.ccuRmaBufferMap_.empty());
    EXPECT_TRUE(comp.segCcuRmaBufferMap_.empty());
    EXPECT_FALSE(comp.initFlag_);
}

TEST_F(CcuCompPubTest, Ut_CreateCcuRmaBuffer_When_TokenMismatch_Expect_ReturnHCCL_E_INTERNAL)
{
    CcuComponent comp{};
    comp.userDevId_ = 0;
    comp.devPhyId_ = 0U;
    comp.dieEnableFlags_ = {true, false};
    comp.loopFeCommAddrMap_[0] = std::make_pair(0U, MakeLoopCommAddr("127.0.0.1"));

    auto& specs = CcuResSpecifications::GetInstance(comp.userDevId_);
    PrepareSegSpecs(specs, 0xE7FFBF800000ULL);

    const std::pair<Hccl::TokenIdHandle, uint32_t> fakeTokenInfo
        = std::make_pair(reinterpret_cast<Hccl::TokenIdHandle>(0x88888888ULL), 1U);
    MOCKER_CPP(&Hccl::RdmaHandleManager::GetTokenIdInfo).stubs().will(returnValue(fakeTokenInfo));
    MOCKER_CPP(&Hccl::RdmaHandleManager::GetByIp).stubs().will(returnValue(reinterpret_cast<RdmaHandle>(0x300)));
    MOCKER_CPP(&Hccl::RdmaHandleManager::IsHandleValid).stubs().will(returnValue(true));
    MOCKER(Hccl::HrtRaUbLocalMemReg).stubs().will(returnValue(Hccl::HrtRaUbLocalMemRegOutParam()));
    // 连续两次取 tokenId：XN 得 0x1111、CKE 得 0x2222，模拟分段分组异常
    MOCKER_CPP(&Hccl::LocalUbRmaBuffer::GetTokenId).stubs().will(returnValue(0x1111U)).then(returnValue(0x2222U));

    EXPECT_EQ(comp.CreateCcuRmaBuffer(), HcclResult::HCCL_E_INTERNAL);
    EXPECT_TRUE(comp.ccuRmaBufferMap_.empty());
    EXPECT_TRUE(comp.segCcuRmaBufferMap_.empty());
}

TEST_F(CcuCompPubTest, Ut_CreateCcuRmaBuffer_When_CkeSegQueryFailed_Expect_NoResidualInMaps)
{
    CcuComponent comp{};
    comp.userDevId_ = 0;
    comp.devPhyId_ = 0U;
    comp.dieEnableFlags_ = {true, false};
    comp.loopFeCommAddrMap_[0] = std::make_pair(0U, MakeLoopCommAddr("127.0.0.1"));

    auto& specs = CcuResSpecifications::GetInstance(comp.userDevId_);
    PrepareSegSpecs(specs, 0xE7FFBF800000ULL);

    const std::pair<Hccl::TokenIdHandle, uint32_t> fakeTokenInfo
        = std::make_pair(reinterpret_cast<Hccl::TokenIdHandle>(0x88888888ULL), 1U);
    MOCKER_CPP(&Hccl::RdmaHandleManager::GetTokenIdInfo).stubs().will(returnValue(fakeTokenInfo));
    MOCKER_CPP(&Hccl::RdmaHandleManager::GetByIp).stubs().will(returnValue(reinterpret_cast<RdmaHandle>(0x300)));
    MOCKER_CPP(&Hccl::RdmaHandleManager::IsHandleValid).stubs().will(returnValue(true));
    MOCKER(Hccl::HrtRaUbLocalMemReg).stubs().will(returnValue(Hccl::HrtRaUbLocalMemRegOutParam()));
    // 逐类型打桩：CKE 取段失败、XN 正常返回，覆盖 CreateCcuRmaBuffer 的 CKE 失败分支
    MOCKER_CPP(&CcuResSpecifications::GetCcuMemInfoByType)
        .stubs()
        .with(mockcpp::any(), mockcpp::eq(CcuMemType::XN), mockcpp::any())
        .will(returnValue(HcclResult::HCCL_SUCCESS));
    MOCKER_CPP(&CcuResSpecifications::GetCcuMemInfoByType)
        .stubs()
        .with(mockcpp::any(), mockcpp::eq(CcuMemType::CKE), mockcpp::any())
        .will(returnValue(HcclResult::HCCL_E_NOT_FOUND));

    EXPECT_EQ(comp.CreateCcuRmaBuffer(), HcclResult::HCCL_E_NOT_FOUND);
    EXPECT_TRUE(comp.ccuRmaBufferMap_.empty());
    EXPECT_TRUE(comp.segCcuRmaBufferMap_.empty());
}

TEST_F(CcuCompPubTest, Ut_RequestNewLoopTpInfo_When_Called_Expect_LoopGetTpInfoParamFlags)
{
    gCapturedLoopTpParam = GetTpInfoParam{};
    CcuComponent comp{};
    comp.devPhyId_ = 0U;
    comp.userDevId_ = 0;

    MOCKER_CPP(&TpMgr::GetTpInfo).stubs().will(invoke(StubTpMgrGetLoopTpInfo));

    const CommAddr commAddr = MakeLoopCommAddr("10.0.0.8");
    TpInfo tpInfo{};
    EXPECT_EQ(comp.GetLoopTpInfo(1, commAddr, tpInfo), HcclResult::HCCL_SUCCESS);
    EXPECT_TRUE(gCapturedLoopTpParam.loopFirstTpLowestSl);
    EXPECT_TRUE(gCapturedLoopTpParam.ccuLoopbackGetTpInfo);
    EXPECT_EQ(gCapturedLoopTpParam.tpProtocol, TpProtocol::RTP);
    EXPECT_EQ(tpInfo.mappedJettyPriority, 2U);
    ASSERT_EQ(comp.tpInfoMap_.count(1), 1U);
    EXPECT_EQ(comp.tpInfoMap_[1].commAddr.type, commAddr.type);
    EXPECT_EQ(comp.tpInfoMap_[1].commAddr.addr.s_addr, commAddr.addr.s_addr);
}

CtxHandle gCapturedGetTpAttrCtx = nullptr;
TpHandle gCapturedGetTpAttrTpHandle = 0;

HcclResult StubTpMgrGetLoopTpAttr(TpMgr*, const GetTpAttrParam& param, TpAttrInfo& tpAttrInfo, CtxHandle ctxHandle)
{
    (void)tpAttrInfo;
    gCapturedGetTpAttrCtx = ctxHandle;
    gCapturedGetTpAttrTpHandle = param.tpHandle;
    return HcclResult::HCCL_SUCCESS;
}

TEST_F(CcuCompPubTest, Ut_GetLoopTpAttr_When_NotCached_Expect_CacheCtxFromGetByIp)
{
    CcuComponent comp{};
    comp.devPhyId_ = 0U;
    comp.userDevId_ = 0;

    const CommAddr commAddr = MakeLoopCommAddr("10.0.0.10");
    constexpr TpHandle fakeTpHandle = 0xABCDULL;
    CcuComponent::LoopTpInfoCache tpInfoCache{};
    tpInfoCache.tpInfo.tpHandle = fakeTpHandle;
    tpInfoCache.commAddr = commAddr;
    comp.tpInfoMap_[1] = tpInfoCache;

    constexpr uint64_t fakeCtx = 0x1234ULL;
    gCapturedGetTpAttrCtx = nullptr;
    gCapturedGetTpAttrTpHandle = 0;
    MOCKER_CPP(&Hccl::RdmaHandleManager::GetByIp).stubs().will(returnValue(reinterpret_cast<RdmaHandle>(fakeCtx)));
    MOCKER_CPP(&TpMgr::GetTpAttr).stubs().will(invoke(StubTpMgrGetLoopTpAttr));

    TpAttrInfo result{};
    EXPECT_EQ(comp.GetLoopTpAttr(1, commAddr, result), HcclResult::HCCL_SUCCESS);
    EXPECT_EQ(gCapturedGetTpAttrCtx, reinterpret_cast<CtxHandle>(fakeCtx));
    EXPECT_EQ(gCapturedGetTpAttrTpHandle, fakeTpHandle);
    ASSERT_EQ(comp.tpAttrInfoMap_.count(1), 1U);
    EXPECT_EQ(comp.tpAttrInfoMap_[1].ctxHandle, reinterpret_cast<CtxHandle>(fakeCtx));
}

GetTpInfoParam gCapturedReleaseTpInfoParam{};
CtxHandle gCapturedReleaseTpAttrCtx = nullptr;
TpHandle gCapturedReleaseTpAttrTpHandle = 0;
uint32_t gReleaseTpInfoCallCnt = 0;
uint32_t gReleaseTpAttrCallCnt = 0;

HcclResult StubTpMgrReleaseLoopTpInfo(TpMgr*, const GetTpInfoParam& param, const TpInfo& tpInfo)
{
    (void)tpInfo;
    gCapturedReleaseTpInfoParam = param;
    gReleaseTpInfoCallCnt += 1;
    return HcclResult::HCCL_SUCCESS;
}

HcclResult
StubTpMgrReleaseLoopTpAttr(TpMgr*, CtxHandle ctxHandle, const TpHandle tpHandle, const TpAttrInfo& tpAttrInfo)
{
    (void)tpAttrInfo;
    gCapturedReleaseTpAttrCtx = ctxHandle;
    gCapturedReleaseTpAttrTpHandle = tpHandle;
    gReleaseTpAttrCallCnt += 1;
    return HcclResult::HCCL_SUCCESS;
}

TEST_F(CcuCompPubTest, Ut_ReleaseAllTpInfos_When_LoopAddrMapEmpty_Expect_ReleaseWithCachedAddr)
{
    CcuComponent comp{};
    comp.devPhyId_ = 0U;
    comp.userDevId_ = 0;

    const CommAddr commAddr = MakeLoopCommAddr("10.0.0.9");
    constexpr TpHandle fakeTpHandle = 0xABCDULL;
    CtxHandle fakeCtx = reinterpret_cast<CtxHandle>(0x5678);
    CcuComponent::LoopTpInfoCache cache{};
    cache.tpInfo.tpHandle = fakeTpHandle;
    cache.commAddr = commAddr;
    comp.tpInfoMap_[1] = cache;

    CcuComponent::LoopTpAttrCache attrCache{};
    attrCache.ctxHandle = fakeCtx;
    comp.tpAttrInfoMap_[1] = attrCache;

    gCapturedReleaseTpInfoParam = GetTpInfoParam{};
    gCapturedReleaseTpAttrCtx = nullptr;
    gCapturedReleaseTpAttrTpHandle = 0;
    gReleaseTpInfoCallCnt = 0;
    gReleaseTpAttrCallCnt = 0;
    MOCKER_CPP(&TpMgr::ReleaseTpAttr).stubs().will(invoke(StubTpMgrReleaseLoopTpAttr));
    MOCKER_CPP(&TpMgr::ReleaseTpInfo).stubs().will(invoke(StubTpMgrReleaseLoopTpInfo));

    EXPECT_EQ(comp.ReleaseAllTpInfos(), HcclResult::HCCL_SUCCESS);
    EXPECT_EQ(gReleaseTpAttrCallCnt, 1U);
    EXPECT_EQ(gCapturedReleaseTpAttrCtx, fakeCtx);
    EXPECT_EQ(gCapturedReleaseTpAttrTpHandle, fakeTpHandle);
    EXPECT_EQ(gReleaseTpInfoCallCnt, 1U);
    EXPECT_EQ(gCapturedReleaseTpInfoParam.locAddr.type, commAddr.type);
    EXPECT_EQ(gCapturedReleaseTpInfoParam.locAddr.addr.s_addr, commAddr.addr.s_addr);
    EXPECT_EQ(gCapturedReleaseTpInfoParam.rmtAddr.addr.s_addr, commAddr.addr.s_addr);
    EXPECT_TRUE(comp.tpInfoMap_.empty());
    EXPECT_TRUE(comp.tpAttrInfoMap_.empty());
}

namespace {
// 构造一个已注册的 XN/CKE 段 buffer；tokenId 由 GetTokenId 桩注入
// GetTokenIdInfo 返回 std::pair，此处桩值不可靠，仅用于绕过真实 token 管理
std::unique_ptr<Hccl::LocalUbRmaBuffer> MakeCcuRmaBufferWithToken(const uint32_t tokenId)
{
    const std::pair<Hccl::TokenIdHandle, uint32_t> fakeTokenInfo
        = std::make_pair(reinterpret_cast<Hccl::TokenIdHandle>(0x88888888ULL), tokenId);
    MOCKER_CPP(&Hccl::RdmaHandleManager::GetTokenIdInfo).stubs().will(returnValue(fakeTokenInfo));
    MOCKER_CPP(&Hccl::LocalUbRmaBuffer::GetTokenId).stubs().will(returnValue(tokenId));
    MOCKER(Hccl::HrtRaUbLocalMemReg).stubs().will(returnValue(Hccl::HrtRaUbLocalMemRegOutParam()));

    auto buffer = std::make_shared<Hccl::Buffer>(0x1000ULL, 4096ULL);
    return std::make_unique<Hccl::LocalUbRmaBuffer>(buffer, reinterpret_cast<RdmaHandle>(0x200));
}
} // namespace

TEST_F(CcuCompPubTest, Ut_GetCcuResourceSpaceSegTokenInfo_When_MapEmpty_Expect_ReturnHCCL_E_NOT_FOUND)
{
    CcuComponent comp{};
    comp.userDevId_ = 0;
    comp.dieEnableFlags_[0] = true;
    uint64_t tokenId = 0;
    uint64_t tokenValue = 0;
    EXPECT_EQ(
        comp.GetCcuResourceSpaceSegTokenInfo(0, CcuMemType::XN, tokenId, tokenValue), HcclResult::HCCL_E_NOT_FOUND);
}

TEST_F(CcuCompPubTest, Ut_GetCcuResourceSpaceSegTokenInfo_When_DieIdInvalid_Expect_ReturnHCCL_E_PARA)
{
    CcuComponent comp{};
    comp.userDevId_ = 0;
    uint64_t tokenId = 0;
    uint64_t tokenValue = 0;
    EXPECT_EQ(comp.GetCcuResourceSpaceSegTokenInfo(5, CcuMemType::XN, tokenId, tokenValue), HcclResult::HCCL_E_PARA);
}

TEST_F(CcuCompPubTest, Ut_GetCcuResourceSpaceSegTokenInfo_When_Normal_Expect_ReturnRegistToken)
{
    CcuComponent comp{};
    comp.userDevId_ = 0;
    comp.dieEnableFlags_[0] = true;
    comp.segCcuRmaBufferMap_[0][CcuMemTypeToSegIndex(CcuMemType::XN)] = MakeCcuRmaBufferWithToken(0x1234U);

    // tokenId 与 tokenValue 取不同值，任一字段错位都会被断言拦住
    const uint32_t expectTokenId = 0x1234U;
    const uint32_t expectTokenValue = 0xAAAA5678U;
    MOCKER_CPP(&Hccl::LocalUbRmaBuffer::GetTokenValue).stubs().will(returnValue(expectTokenValue));

    uint64_t tokenId = 0;
    uint64_t tokenValue = 0;
    EXPECT_EQ(comp.GetCcuResourceSpaceSegTokenInfo(0, CcuMemType::XN, tokenId, tokenValue), HcclResult::HCCL_SUCCESS);
    EXPECT_EQ(tokenId, expectTokenId);
    EXPECT_EQ(tokenValue, expectTokenValue);
}

TEST_F(CcuCompPubTest, Ut_GetCcuResourceSpaceSegTokenInfo_When_MemTypeNotInBitmap_Expect_ReturnHcclEPara)
{
    CcuComponent comp{};
    comp.userDevId_ = 0;
    comp.dieEnableFlags_[0] = true;
    comp.segCcuRmaBufferMap_[0][CcuMemTypeToSegIndex(CcuMemType::XN)] = MakeCcuRmaBufferWithToken(0x1234U);

    // 段类型不在 bitmap 内：不能因下标推导命中 0 而静默返回 XN 的 token
    uint64_t tokenId = 0;
    uint64_t tokenValue = 0;
    EXPECT_EQ(
        comp.GetCcuResourceSpaceSegTokenInfo(0, static_cast<CcuMemType>(1), tokenId, tokenValue),
        HcclResult::HCCL_E_PARA);
    EXPECT_EQ(tokenId, 0U);
    EXPECT_EQ(tokenValue, 0U);
}

TEST_F(CcuCompPubTest, Ut_GetCcuResourceSpaceSegTokenInfo_When_MemTypeIsCombination_Expect_ReturnHcclEPara)
{
    CcuComponent comp{};
    comp.userDevId_ = 0;
    comp.dieEnableFlags_[0] = true;
    comp.segCcuRmaBufferMap_[0][CcuMemTypeToSegIndex(CcuMemType::XN)] = MakeCcuRmaBufferWithToken(0x1234U);

    // XN|CKE 组合值：下标推导会落到 CKE 段，绝不能静默把其中一段的 token 返回给调用方
    uint64_t tokenId = 0;
    uint64_t tokenValue = 0;
    EXPECT_EQ(
        comp.GetCcuResourceSpaceSegTokenInfo(0, static_cast<CcuMemType>(CCU_MEM_TYPE_BITMAP), tokenId, tokenValue),
        HcclResult::HCCL_E_PARA);
    EXPECT_EQ(tokenId, 0U);
    EXPECT_EQ(tokenValue, 0U);
}

TEST_F(CcuCompPubTest, Ut_GetCcuResourceSpaceSegTokenInfo_When_CkeSegRegistered_Expect_ReturnCkeToken)
{
    CcuComponent comp{};
    comp.userDevId_ = 0;
    comp.dieEnableFlags_[0] = true;
    comp.segCcuRmaBufferMap_[0][CcuMemTypeToSegIndex(CcuMemType::CKE)] = MakeCcuRmaBufferWithToken(0x5678U);

    uint64_t tokenId = 0;
    uint64_t tokenValue = 0;
    EXPECT_EQ(comp.GetCcuResourceSpaceSegTokenInfo(0, CcuMemType::CKE, tokenId, tokenValue), HcclResult::HCCL_SUCCESS);
    EXPECT_EQ(tokenId, 0x5678U);

    // 未注册的段返回 NOT_FOUND，不能静默返回同组其它段
    tokenId = 0;
    tokenValue = 0;
    EXPECT_EQ(
        comp.GetCcuResourceSpaceSegTokenInfo(0, CcuMemType::XN, tokenId, tokenValue), HcclResult::HCCL_E_NOT_FOUND);
    EXPECT_EQ(tokenId, 0U);
    EXPECT_EQ(tokenValue, 0U);
}
