/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include "gtest/gtest.h"
#include <mockcpp/mokc.h>
#include <mockcpp/mockcpp.hpp>
#include "roce_host_loc_connection.h"
#include "roce_host_loc_conn_lite.h"
#include "orion_adapter_rts.h"
#include "socket.h"
#include "orion_adapter_hccp.h"
#include "hccp.h"
#include "hccp_common.h"
#define private public

using namespace hcomm;

static constexpr int TEST_PATH_MTU = 4;
static constexpr uint64_t TEST_VENDOR_PRIV_INFO = 0xFEDCBA987654B215ULL;
static constexpr uint32_t TEST_GID_IDX = 42;
static constexpr uint64_t TEST_DB_VENDOR_SPECIFIED = 0x054C000005000000ULL;

static uint32_t g_capturedQosTc = 0;
static uint32_t g_capturedQosSl = 0;
static uint32_t g_qosCallCount = 0;

static int CaptureRaSetQpAttrQos(void*, struct QosAttr* attr)
{
    g_capturedQosTc = attr->tc;
    g_capturedQosSl = attr->sl;
    ++g_qosCallCount;
    return 0;
}

static int GetTestQpAttr(void*, struct QpAttr* attr)
{
    attr->pathMtu = TEST_PATH_MTU;
    attr->vendorPrivInfo = TEST_VENDOR_PRIV_INFO;
    attr->gidIdx = TEST_GID_IDX;
    return 0;
}

class RoceHostLocConnectionTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "RoceHostLocConnectionTest tests set up." << std::endl; }

    static void TearDownTestCase() { std::cout << "RoceHostLocConnectionTest tests tear down." << std::endl; }

    virtual void SetUp()
    {
        std::cout << "A Test case in RoceHostLocConnectionTest SetUP" << std::endl;

        Hccl::IpAddress localIp("1.0.0.0");
        Hccl::IpAddress remoteIp("2.0.0.0");
        fakeSocket = new Hccl::Socket(
            nullptr, localIp, 60001, remoteIp, "_0_1_", Hccl::SocketRole::SERVER, Hccl::NicType::HOST_NIC_TYPE);

        MOCKER_CPP(&Hccl::Socket::GetAsyncStatus).stubs().will(returnValue((Hccl::SocketStatus)Hccl::SocketStatus::OK));
        MOCKER(Hccl::HrtRaNdaQpCreate)
            .stubs()
            .with(mockcpp::any(), mockcpp::any(), mockcpp::any(), mockcpp::any(), mockcpp::any(), mockcpp::any())
            .will(returnValue(HCCL_SUCCESS));
        MOCKER(Hccl::HrtRaNdaCqCreate)
            .stubs()
            .with(mockcpp::any(), mockcpp::any(), mockcpp::any(), mockcpp::any(), mockcpp::any(), mockcpp::any())
            .will(returnValue(HCCL_SUCCESS));
        MOCKER(Hccl::HrtRaNdaCqDestroy).stubs().with(mockcpp::any(), mockcpp::any()).will(returnValue(HCCL_SUCCESS));
        MOCKER(Hccl::HrtRaQpDestroy).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
        MOCKER(RaGetQpAttr).stubs().will(invoke(GetTestQpAttr));
    }

    void MockRsAttrSuccess()
    {
        MOCKER(RaSetQpAttrQos).stubs().with(mockcpp::any(), mockcpp::any()).will(returnValue(0));
        MOCKER(RaSetQpAttrTimeout).stubs().with(mockcpp::any(), mockcpp::any()).will(returnValue(0));
        MOCKER(RaSetQpAttrRetryCnt).stubs().with(mockcpp::any(), mockcpp::any()).will(returnValue(0));
    }

    virtual void TearDown()
    {
        GlobalMockObject::verify();
        delete fakeSocket;
        std::cout << "A Test case in RoceHostLocConnectionTest TearDown" << std::endl;
    }

    Hccl::Socket* fakeSocket;
};

TEST_F(RoceHostLocConnectionTest, Ut_When_Normal_Call_Expect_Status_Consistent)
{
    std::cout << "Start Ut_When_Normal_Call_Expect_Status_Consistent" << std::endl;

    RdmaHandle rdmaHandle = (void*)0x1000000;
    RoceHostLocConnection connection(fakeSocket, rdmaHandle, 0);

    EXPECT_EQ(connection.rdmaConnStatus_, RoceHostLocConnection::RdmaConnStatus::CLOSED);

    HcclResult ret = connection.Init();
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(connection.rdmaConnStatus_, RoceHostLocConnection::RdmaConnStatus::INIT);

    MockRsAttrSuccess();
    ret = connection.CreateQp();
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(connection.rdmaConnStatus_, RoceHostLocConnection::RdmaConnStatus::QP_CREATED);

    std::unique_ptr<Hccl::Serializable> locDto;
    ret = connection.GetExchangeDto(locDto);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_NE(locDto, nullptr);

    ret = connection.ParseRmtExchangeDto(*locDto);
    EXPECT_EQ(ret, HCCL_SUCCESS);

    MOCKER(RaSetQpLbValue).expects(never());
    ret = connection.ModifyQp();
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(connection.rdmaConnStatus_, RoceHostLocConnection::RdmaConnStatus::QP_MODIFIED);

    std::cout << "End Ut_When_Normal_Call_Expect_Status_Consistent" << std::endl;
}

TEST_F(RoceHostLocConnectionTest, Ut_CreateQp_Expect_RsAttrSetWithUserConfig)
{
    RdmaHandle rdmaHandle = (void*)0x1000000;
    RoceHostLocConnection connection(fakeSocket, rdmaHandle, 0);
    EXPECT_EQ(connection.Init(), HCCL_SUCCESS);
    auto& qpInfo = connection.GetQpInfo();
    qpInfo.trafficClass = 132;
    qpInfo.serviceLevel = 4;
    qpInfo.retryInterval = 20;
    qpInfo.retryCnt = 7;

    g_capturedQosTc = 0;
    g_capturedQosSl = 0;
    g_qosCallCount = 0;
    MOCKER(RaSetQpAttrQos).stubs().will(invoke(CaptureRaSetQpAttrQos));
    MOCKER(RaSetQpAttrTimeout).stubs().with(mockcpp::any(), mockcpp::any()).will(returnValue(0));
    MOCKER(RaSetQpAttrRetryCnt).stubs().with(mockcpp::any(), mockcpp::any()).will(returnValue(0));

    EXPECT_EQ(connection.CreateQp(), HCCL_SUCCESS);
    EXPECT_EQ(g_qosCallCount, 1);
    EXPECT_EQ(g_capturedQosTc, 132);
    EXPECT_EQ(g_capturedQosSl, 4);
}

TEST_F(RoceHostLocConnectionTest, Ut_CreateQp_When_QpCreateFails_Expect_CqDestroyedAndErrorReturned)
{
    // 清除SetUp中的默认桩，本用例需要覆盖QpCreate失败场景
    GlobalMockObject::verify();
    MOCKER_CPP(&Hccl::Socket::GetAsyncStatus).stubs().will(returnValue((Hccl::SocketStatus)Hccl::SocketStatus::OK));
    MOCKER(Hccl::HrtRaNdaCqCreate)
        .stubs()
        .with(mockcpp::any(), mockcpp::any(), mockcpp::any(), mockcpp::any(), mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    MOCKER(Hccl::HrtRaNdaQpCreate)
        .expects(once())
        .with(mockcpp::any(), mockcpp::any(), mockcpp::any(), mockcpp::any(), mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_E_INTERNAL));
    MOCKER(Hccl::HrtRaNdaCqDestroy)
        .expects(once())
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));

    RdmaHandle rdmaHandle = (void*)0x1000000;
    RoceHostLocConnection connection(fakeSocket, rdmaHandle, 0);
    EXPECT_EQ(connection.Init(), HCCL_SUCCESS);
    EXPECT_EQ(connection.CreateQp(), HCCL_E_INTERNAL);
}

TEST_F(RoceHostLocConnectionTest, Ut_CreateQp_When_RaSetQpAttrQosFails_Expect_NetworkError)
{
    RdmaHandle rdmaHandle = (void*)0x1000000;
    RoceHostLocConnection connection(fakeSocket, rdmaHandle, 0);
    EXPECT_EQ(connection.Init(), HCCL_SUCCESS);
    MOCKER(RaSetQpAttrQos).stubs().will(returnValue(-1));
    EXPECT_EQ(connection.CreateQp(), HCCL_E_NETWORK);
}

TEST_F(RoceHostLocConnectionTest, Ut_CreateQp_When_ReenterAfterRsAttrFailure_Expect_OldQpRecycled)
{
    RdmaHandle rdmaHandle = (void*)0x1000000;
    RoceHostLocConnection connection(fakeSocket, rdmaHandle, 0);
    EXPECT_EQ(connection.Init(), HCCL_SUCCESS);
    connection.qpHandle_ = reinterpret_cast<void*>(0x1111);
    connection.cqHandle_ = reinterpret_cast<void*>(0x2222);

    // 第一轮：RS QoS 配置失败，QP/CQ 已创建，状态停留在 QP_CREATED
    MOCKER(RaSetQpAttrQos).stubs().will(returnValue(-1));
    EXPECT_EQ(connection.CreateQp(), HCCL_E_NETWORK);
    EXPECT_EQ(connection.rdmaConnStatus_, RoceHostLocConnection::RdmaConnStatus::QP_CREATED);

    // 第二轮：重入前必须先销毁上一轮 QP/CQ，再重新创建
    GlobalMockObject::verify();
    MOCKER_CPP(&Hccl::Socket::GetAsyncStatus).stubs().will(returnValue((Hccl::SocketStatus)Hccl::SocketStatus::OK));
    MOCKER(Hccl::HrtRaNdaCqCreate)
        .stubs()
        .with(mockcpp::any(), mockcpp::any(), mockcpp::any(), mockcpp::any(), mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    MOCKER(Hccl::HrtRaNdaQpCreate)
        .stubs()
        .with(mockcpp::any(), mockcpp::any(), mockcpp::any(), mockcpp::any(), mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    MOCKER(Hccl::HrtRaQpDestroy).expects(once()).with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER(Hccl::HrtRaNdaCqDestroy)
        .expects(once())
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    MockRsAttrSuccess();

    EXPECT_EQ(connection.CreateQp(), HCCL_SUCCESS);
    EXPECT_EQ(connection.rdmaConnStatus_, RoceHostLocConnection::RdmaConnStatus::QP_CREATED);
}

TEST_F(RoceHostLocConnectionTest, Ut_When_QpAttrDto_IsValid_Expect_Correct)
{
    std::cout << "Start Ut_When_QpAttrDto_IsValid_Expect_Correct" << std::endl;

    RoceHostLocConnection::QpAttrDto validDto;
    validDto.qpn = 123;
    validDto.psn = 456;
    EXPECT_TRUE(validDto.IsValid());

    RoceHostLocConnection::QpAttrDto invalidDto1;
    invalidDto1.qpn = UINT32_MAX;
    invalidDto1.psn = 456;
    EXPECT_FALSE(invalidDto1.IsValid());

    RoceHostLocConnection::QpAttrDto invalidDto2;
    invalidDto2.qpn = 123;
    invalidDto2.psn = UINT32_MAX;
    EXPECT_FALSE(invalidDto2.IsValid());

    RoceHostLocConnection::QpAttrDto invalidDto3;
    invalidDto3.qpn = UINT32_MAX;
    invalidDto3.psn = UINT32_MAX;
    EXPECT_FALSE(invalidDto3.IsValid());

    std::cout << "End Ut_When_QpAttrDto_IsValid_Expect_Correct" << std::endl;
}

TEST_F(RoceHostLocConnectionTest, Ut_When_Describe_Expect_NotEmpty)
{
    std::cout << "Start Ut_When_Describe_Expect_NotEmpty" << std::endl;

    RdmaHandle rdmaHandle = (void*)0x1000000;
    RoceHostLocConnection connection(fakeSocket, rdmaHandle, 0);

    HcclResult ret = connection.Init();
    EXPECT_EQ(ret, HCCL_SUCCESS);

    std::string desc = connection.Describe();
    EXPECT_FALSE(desc.empty());

    std::cout << "End Ut_When_Describe_Expect_NotEmpty" << std::endl;
}

TEST_F(RoceHostLocConnectionTest, Ut_When_BuildSqContext_Expect_Success)
{
    std::cout << "Start Ut_When_BuildSqContext_Expect_Success" << std::endl;

    int directFlag = DIRECT_FLAG_UB;
    MOCKER(RaNdaGetDirectFlag)
        .stubs()
        .with(mockcpp::any(), outBoundP(&directFlag, sizeof(directFlag)))
        .will(returnValue(0));
    RdmaHandle rdmaHandle = (void*)0x1000000;
    RoceHostLocConnection connection(fakeSocket, rdmaHandle, 0);

    HcclResult ret = connection.Init();
    EXPECT_EQ(ret, HCCL_SUCCESS);

    MockRsAttrSuccess();
    ret = connection.CreateQp();
    EXPECT_EQ(ret, HCCL_SUCCESS);

    std::unique_ptr<Hccl::Serializable> locDto;
    ret = connection.GetExchangeDto(locDto);
    EXPECT_EQ(ret, HCCL_SUCCESS);

    ret = connection.ParseRmtExchangeDto(*locDto);
    EXPECT_EQ(ret, HCCL_SUCCESS);

    SqContext sqContext;
    ret = connection.BuildSqContext(&sqContext);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(sqContext.contextInfo.roceSq.dbVendorSpecified, TEST_DB_VENDOR_SPECIFIED);

    std::cout << "End Ut_When_BuildSqContext_Expect_Success" << std::endl;
}

TEST_F(RoceHostLocConnectionTest, Ut_When_BuildCqContext_Expect_Success)
{
    std::cout << "Start Ut_When_BuildCqContext_Expect_Success" << std::endl;

    RdmaHandle rdmaHandle = (void*)0x1000000;
    RoceHostLocConnection connection(fakeSocket, rdmaHandle, 0);

    HcclResult ret = connection.Init();
    EXPECT_EQ(ret, HCCL_SUCCESS);

    MockRsAttrSuccess();
    ret = connection.CreateQp();
    EXPECT_EQ(ret, HCCL_SUCCESS);

    std::unique_ptr<Hccl::Serializable> locDto;
    ret = connection.GetExchangeDto(locDto);
    EXPECT_EQ(ret, HCCL_SUCCESS);

    ret = connection.ParseRmtExchangeDto(*locDto);
    EXPECT_EQ(ret, HCCL_SUCCESS);

    CqContext cqContext;
    ret = connection.BuildCqContext(&cqContext);
    EXPECT_EQ(ret, HCCL_SUCCESS);

    std::cout << "End Ut_When_BuildCqContext_Expect_Success" << std::endl;
}

TEST_F(RoceHostLocConnectionTest, Ut_When_GetUniqueId_Expect_NotEmpty)
{
    std::cout << "Start Ut_When_GetUniqueId_Expect_NotEmpty" << std::endl;

    RdmaHandle rdmaHandle = (void*)0x1000000;
    RoceHostLocConnection connection(fakeSocket, rdmaHandle, 0);

    HcclResult ret = connection.Init();
    EXPECT_EQ(ret, HCCL_SUCCESS);

    MockRsAttrSuccess();
    ret = connection.CreateQp();
    EXPECT_EQ(ret, HCCL_SUCCESS);

    std::unique_ptr<Hccl::Serializable> locDto;
    ret = connection.GetExchangeDto(locDto);
    EXPECT_EQ(ret, HCCL_SUCCESS);

    ret = connection.ParseRmtExchangeDto(*locDto);
    EXPECT_EQ(ret, HCCL_SUCCESS);

    std::vector<char> uniqueId = connection.GetUniqueId();
    ASSERT_FALSE(uniqueId.empty());
    Hccl::RoceHostLocConnLite connLite(uniqueId);
    EXPECT_EQ(connLite.sqContext.dbVendorSpecified, TEST_DB_VENDOR_SPECIFIED);

    std::cout << "End Ut_When_GetUniqueId_Expect_NotEmpty" << std::endl;
}

TEST_F(RoceHostLocConnectionTest, Ut_When_NdaAlloc_Expect_Correct)
{
    std::cout << "Start Ut_When_NdaAlloc_Expect_Correct" << std::endl;

    RdmaHandle rdmaHandle = (void*)0x1000000;
    RoceHostLocConnection connection(fakeSocket, rdmaHandle, 0);
    connection.Init();

    // success
    static void* fakePtr = reinterpret_cast<void*>(0xDEADBEEF);
    MOCKER(aclrtMalloc)
        .stubs()
        .with(outBoundP(&fakePtr, sizeof(fakePtr)), mockcpp::any(), mockcpp::any())
        .will(returnValue(ACL_SUCCESS));
    void* result = connection.ndaOps_.alloc(1024);
    EXPECT_EQ(result, fakePtr);

    // failure
    GlobalMockObject::verify();
    MOCKER(aclrtMalloc)
        .stubs()
        .with(mockcpp::any(), mockcpp::any(), mockcpp::any())
        .will(returnValue(ACL_ERROR_RT_MEMORY_ALLOCATION));
    result = connection.ndaOps_.alloc(1024);
    EXPECT_EQ(result, nullptr);

    std::cout << "End Ut_When_NdaAlloc_Expect_Correct" << std::endl;
}

TEST_F(RoceHostLocConnectionTest, Ut_When_NdaFree_Expect_Correct)
{
    std::cout << "Start Ut_When_NdaFree_Expect_Correct" << std::endl;

    RdmaHandle rdmaHandle = (void*)0x1000000;
    RoceHostLocConnection connection(fakeSocket, rdmaHandle, 0);
    connection.Init();

    // null pointer: should return without calling aclrtFree
    connection.ndaOps_.free(nullptr);

    // success
    MOCKER(aclrtFree).stubs().with(mockcpp::any()).will(returnValue(ACL_SUCCESS));
    void* ptr = reinterpret_cast<void*>(0xDEADBEEF);
    connection.ndaOps_.free(ptr);

    // failure
    GlobalMockObject::verify();
    MOCKER(aclrtFree).stubs().with(mockcpp::any()).will(returnValue(ACL_ERROR_RT_PARAM_INVALID));
    connection.ndaOps_.free(ptr);

    std::cout << "End Ut_When_NdaFree_Expect_Correct" << std::endl;
}

TEST_F(RoceHostLocConnectionTest, Ut_When_NdaMemset_Expect_Correct)
{
    std::cout << "Start Ut_When_NdaMemset_Expect_Correct" << std::endl;

    RdmaHandle rdmaHandle = (void*)0x1000000;
    RoceHostLocConnection connection(fakeSocket, rdmaHandle, 0);
    connection.Init();

    char buffer[64] = {};

    // success
    MOCKER(Hccl::HrtMemsetWithValue)
        .expects(once())
        .with(mockcpp::any(), mockcpp::any(), mockcpp::any(), eq(0x5A))
        .will(returnValue(HCCL_SUCCESS));
    connection.ndaOps_.memset_s(buffer, 0x5A, sizeof(buffer));
    GlobalMockObject::verify();

    // failure
    MOCKER(Hccl::HrtMemsetWithValue)
        .expects(once())
        .with(mockcpp::any(), mockcpp::any(), mockcpp::any(), eq(0x5A))
        .will(returnValue(HCCL_E_RUNTIME));
    connection.ndaOps_.memset_s(buffer, 0x5A, sizeof(buffer));

    std::cout << "End Ut_When_NdaMemset_Expect_Correct" << std::endl;
}

TEST_F(RoceHostLocConnectionTest, Ut_When_NdaMemcpy_Expect_Correct)
{
    std::cout << "Start Ut_When_NdaMemcpy_Expect_Correct" << std::endl;

    RdmaHandle rdmaHandle = (void*)0x1000000;
    RoceHostLocConnection connection(fakeSocket, rdmaHandle, 0);
    connection.Init();

    char src[64] = {};
    char dst[64] = {};

    // success: 四向映射必须分别落到对应的 HrtMemcpyKind
    struct MemcpyKindCase {
        uint32_t direct;
        Hccl::rtMemcpyKind_t kind;
    };
    const MemcpyKindCase kindCases[] = {
        {MEMCPY_DIRECT_HOST_TO_HOST, Hccl::RT_MEMCPY_HOST_TO_HOST},
        {MEMCPY_DIRECT_HOST_TO_DEVICE, Hccl::RT_MEMCPY_HOST_TO_DEVICE},
        {MEMCPY_DIRECT_DEVICE_TO_HOST, Hccl::RT_MEMCPY_DEVICE_TO_HOST},
        {MEMCPY_DIRECT_DEVICE_TO_DEVICE, Hccl::RT_MEMCPY_DEVICE_TO_DEVICE},
    };
    for (const auto& kindCase : kindCases) {
        MOCKER(Hccl::HrtMemcpy)
            .expects(once())
            .with(mockcpp::any(), mockcpp::any(), mockcpp::any(), mockcpp::any(), eq(kindCase.kind))
            .will(returnValue(HCCL_SUCCESS));
        EXPECT_EQ(connection.ndaOps_.memcpy_s(dst, sizeof(dst), src, sizeof(src), kindCase.direct), 0);
        GlobalMockObject::verify();
    }

    // unknown direction: 不应调用 HrtMemcpy
    MOCKER(Hccl::HrtMemcpy).expects(never());
    EXPECT_EQ(connection.ndaOps_.memcpy_s(dst, sizeof(dst), src, sizeof(src), 99), -1);
    GlobalMockObject::verify();

    // HrtMemcpy failure
    MOCKER(Hccl::HrtMemcpy)
        .expects(once())
        .with(mockcpp::any(), mockcpp::any(), mockcpp::any(), mockcpp::any(), eq(Hccl::RT_MEMCPY_HOST_TO_DEVICE))
        .will(returnValue(HCCL_E_RUNTIME));
    EXPECT_EQ(connection.ndaOps_.memcpy_s(dst, sizeof(dst), src, sizeof(src), MEMCPY_DIRECT_HOST_TO_DEVICE), -1);
    GlobalMockObject::verify();

    std::cout << "End Ut_When_NdaMemcpy_Expect_Correct" << std::endl;
}

TEST_F(RoceHostLocConnectionTest, Ut_ModifyQp_RetryThenSetPorts)
{
    MOCKER(RaTypicalQpModify)
        .expects(exactly(2))
        .will(returnValue(-1))
        .then(invoke(+[](void*, TypicalQp* localQp, TypicalQp*) {
            EXPECT_EQ(localQp->lagPort, 2U);
            return 0;
        }))
        .id("modifyQp");
    MOCKER(RaSetQpLbValue).expects(once()).with(mockcpp::any(), eq(3)).after("modifyQp").will(returnValue(0));
    RoceHostLocConnection connection(fakeSocket, (void*)0x1000000, 0);
    ASSERT_EQ(connection.Init(), HCCL_SUCCESS);
    connection.rdmaConnStatus_ = RoceHostLocConnection::RdmaConnStatus::QP_CREATED;
    connection.rmtQpAttr_.qpn = 100;
    connection.rmtQpAttr_.psn = 200;
    connection.SetLagPort(2);
    connection.SetLbValue(3);

    EXPECT_EQ(connection.ModifyQp(), HCCL_E_ROCE_CONNECT);
    EXPECT_EQ(connection.rdmaConnStatus_, RoceHostLocConnection::RdmaConnStatus::QP_CREATED);
    EXPECT_EQ(connection.ModifyQp(), HCCL_SUCCESS);
    EXPECT_EQ(connection.rdmaConnStatus_, RoceHostLocConnection::RdmaConnStatus::QP_MODIFIED);
}
