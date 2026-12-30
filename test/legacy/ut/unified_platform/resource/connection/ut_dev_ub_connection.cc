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
#include <mockcpp/mokc.h>
#include <mockcpp/mockcpp.hpp>
#define private public
#define protected public
#include "dev_ub_connection.h"
#include "rma_conn_manager.h"
#include "socket.h"
#include "orion_adapter_rts.h"
#include "not_support_exception.h"
#include "rma_conn_exception.h"
#include "internal_exception.h"
#include "rdma_handle_manager.h"
#include "tp_manager.h"
#include "hccp_async.h"
#include "env_config/env_config_v2.h"
#undef protected
#undef private
#include "hccp_async_ctx.h"

using namespace Hccl;

class DevUbConnectionTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "DevUbConnection tests set up." << std::endl; }

    static void TearDownTestCase()
    {
        GlobalMockObject::verify();
        std::cout << "DevUbConnection tests tear down." << std::endl;
    }

    virtual void SetUp()
    {
        GlobalMockObject::verify();
        MOCKER_CPP(&TpManager::GetTpInfo)
            .stubs()
            .will(returnValue(HcclResult::HCCL_E_AGAIN))
            .then(returnValue(HcclResult::HCCL_SUCCESS));
        std::cout << "A Test case in DevUbConnection SetUP" << std::endl;
    }

    virtual void TearDown()
    {
        GlobalMockObject::verify();
        std::cout << "A Test case in DevUbConnection TearDown" << std::endl;
    }
    IpAddress localIp;
    IpAddress remoteIp;
    u32 listenPort = 100;
    std::string tag = "test";
};

TEST_F(DevUbConnectionTest, set_wq_and_sq_context_info_success)
{
    RdmaHandle rdmaHandle = reinterpret_cast<void*>(0x1000000);
    BasePortType portType(PortDeploymentType::DEV_NET, ConnectProtoType::UB);
    LinkData linkData(portType, 0, 1, 0, 1);
    DevUbConnection devUbConnection(rdmaHandle, linkData.GetLocalAddr(), linkData.GetRemoteAddr(), OpMode::OPBASE);
    devUbConnection.jettyId = 100U;
    devUbConnection.dbAddr = 0x8000000U;
    devUbConnection.sqBuffVa = 0x9000000U;
    devUbConnection.sqDepth = 32U;
    devUbConnection.tpn = 200U;
    for (size_t idx = 0; idx < sizeof(devUbConnection.rmtReverseEid.raw); ++idx) {
        devUbConnection.rmtReverseEid.raw[idx] = static_cast<uint8_t>(idx + 1U);
    }

    HcclAiRMAWQ wq{};
    SqContext sq{};
    devUbConnection.SetWqInfo(wq);
    devUbConnection.SetSqContextInfo(sq);

    EXPECT_EQ(wq.jettyId, devUbConnection.jettyId);
    EXPECT_EQ(wq.dbAddr, devUbConnection.dbAddr);
    EXPECT_EQ(wq.sqVA, devUbConnection.sqBuffVa);
    EXPECT_EQ(wq.sqDepth, devUbConnection.sqDepth * 4U);
    EXPECT_EQ(wq.tp_id, devUbConnection.tpn);
    EXPECT_EQ(sq.contextInfo.ubJfs.jfsID, devUbConnection.jettyId);
    EXPECT_EQ(sq.contextInfo.ubJfs.dbVa, devUbConnection.dbAddr);
    EXPECT_EQ(sq.contextInfo.ubJfs.sqVa, devUbConnection.sqBuffVa);
    EXPECT_EQ(sq.contextInfo.ubJfs.sqDepth, devUbConnection.sqDepth * 4U);
    EXPECT_EQ(sq.contextInfo.ubJfs.tpID, devUbConnection.tpn);
    for (size_t idx = 0; idx < sizeof(devUbConnection.rmtReverseEid.raw); ++idx) {
        EXPECT_EQ(wq.rmtEid[idx], devUbConnection.rmtReverseEid.raw[idx]);
        EXPECT_EQ(sq.contextInfo.ubJfs.remoteEID[idx], devUbConnection.rmtReverseEid.raw[idx]);
    }
}

TEST_F(DevUbConnectionTest, set_wq_and_sq_context_info_memcpy_fail_throw)
{
    RdmaHandle rdmaHandle = reinterpret_cast<void*>(0x1000000);
    BasePortType portType(PortDeploymentType::DEV_NET, ConnectProtoType::UB);
    LinkData linkData(portType, 0, 1, 0, 1);
    DevUbConnection devUbConnection(rdmaHandle, linkData.GetLocalAddr(), linkData.GetRemoteAddr(), OpMode::OPBASE);
    HcclAiRMAWQ wq{};
    SqContext sq{};
    MOCKER(memcpy_s).stubs().will(returnValue(-1));

    EXPECT_THROW(devUbConnection.SetWqInfo(wq), RmaConnException);
    EXPECT_THROW(devUbConnection.SetSqContextInfo(sq), RmaConnException);
    EXPECT_EQ(devUbConnection.status, RmaConnStatus::CONN_INVALID);
    EXPECT_EQ(devUbConnection.ubConnStatus, DevUbConnection::UbConnStatus::CONN_INVALID);
}

TEST_F(DevUbConnectionTest, rma_ub_connection_get_status_return_exchanging_and_ok)
{
    // Given
    RdmaHandle rdmaHandle = (void*)0x1000000;

    BasePortType portType(PortDeploymentType::DEV_NET, ConnectProtoType::UB);
    LinkData linkData(portType, 0, 1, 0, 1);
    std::string tag = "test";

    // construct DevUbConnection
    DevUbConnection devUbConnection(rdmaHandle, linkData.GetLocalAddr(), linkData.GetRemoteAddr(), OpMode::OPBASE);
    devUbConnection.tpProtocol = TpProtocol::CTP;
    EXPECT_EQ(RmaConnStatus::INIT, devUbConnection.status);

    //  When:
    u32 tokenValue = 1;
    // Then
    RmaConnStatus status = devUbConnection.GetStatus();
    EXPECT_EQ(RmaConnStatus::INIT, status);
    status = devUbConnection.GetStatus();
    EXPECT_EQ(RmaConnStatus::EXCHANGEABLE, status);
    EXPECT_EQ(DevUbConnection::UbConnStatus::JETTY_CREATED, devUbConnection.ubConnStatus);

    auto rmtDto = devUbConnection.GetExchangeDto();
    devUbConnection.ParseRmtExchangeDto(*rmtDto);
    devUbConnection.ImportRmtDto();
    EXPECT_EQ(RmaConnStatus::EXCHANGEABLE, status);
    EXPECT_EQ(DevUbConnection::UbConnStatus::JETTY_IMPORTING, devUbConnection.ubConnStatus);

    status = devUbConnection.GetStatus();
    EXPECT_EQ(RmaConnStatus::READY, status);
    EXPECT_EQ(DevUbConnection::UbConnStatus::READY, devUbConnection.ubConnStatus);

    status = devUbConnection.GetStatus();
    EXPECT_EQ(RmaConnStatus::READY, status);

    string msg = devUbConnection.Describe();
    EXPECT_NE(0, msg.length());
    GlobalMockObject::verify();
}

TEST_F(DevUbConnectionTest, rma_ub_connection_get_rma_conn_lite)
{
    // Given: socket time out
    MOCKER_CPP(&Socket::GetStatus).stubs().will(returnValue((SocketStatus)SocketStatus::TIMEOUT));
    RdmaHandle rdmaHandle = (void*)0x1000000;
    string tag = "SENDRECV";
    QpHandle fakeQpHandle = (void*)0x1000000;

    BasePortType portType(PortDeploymentType::DEV_NET, ConnectProtoType::UB);
    LinkData linkData(portType, 0, 1, 0, 1);

    const char* fakeSocName = "Ascend910B1";
    MOCKER(aclrtGetSocName).stubs().will(returnValue(fakeSocName));

    // When
    DevUbConnection devUbConnection(rdmaHandle, linkData.GetLocalAddr(), linkData.GetRemoteAddr(), OpMode::OPBASE);
    devUbConnection.tpProtocol = TpProtocol::CTP;
    EXPECT_EQ(RmaConnStatus::INIT, devUbConnection.status);

    //  When:
    u32 tokenValue = 1;
    // Then
    RmaConnStatus status = devUbConnection.GetStatus();
    EXPECT_EQ(RmaConnStatus::INIT, status);
    status = devUbConnection.GetStatus();
    EXPECT_EQ(RmaConnStatus::EXCHANGEABLE, status);
    EXPECT_EQ(DevUbConnection::UbConnStatus::JETTY_CREATED, devUbConnection.ubConnStatus);
}

TEST_F(DevUbConnectionTest, rma_ub_connection_getstatus_change_status_ready)
{
    // construct DevUbConnection
    RdmaHandle rdmaHandle = (void*)0x1000000;

    BasePortType portType(PortDeploymentType::DEV_NET, ConnectProtoType::UB);
    LinkData linkData(portType, 0, 1, 0, 1);
    std::string tag = "test";
    DevUbConnection devUbConnection(rdmaHandle, linkData.GetLocalAddr(), linkData.GetRemoteAddr(), OpMode::OPBASE);
    devUbConnection.tpProtocol = TpProtocol::CTP;
    EXPECT_EQ(RmaConnStatus::INIT, devUbConnection.status);
    //  When:

    // Then
    RmaConnStatus status = devUbConnection.GetStatus();
    EXPECT_EQ(RmaConnStatus::INIT, status);
    status = devUbConnection.GetStatus();
    EXPECT_EQ(RmaConnStatus::EXCHANGEABLE, status);
    EXPECT_EQ(DevUbConnection::UbConnStatus::JETTY_CREATED, devUbConnection.ubConnStatus);

    auto rmtDto = devUbConnection.GetExchangeDto();
    devUbConnection.ParseRmtExchangeDto(*rmtDto);
    devUbConnection.ImportRmtDto();
    EXPECT_EQ(RmaConnStatus::EXCHANGEABLE, status);
    EXPECT_EQ(DevUbConnection::UbConnStatus::JETTY_IMPORTING, devUbConnection.ubConnStatus);

    status = devUbConnection.GetStatus();
    EXPECT_EQ(RmaConnStatus::READY, status);
    EXPECT_EQ(DevUbConnection::UbConnStatus::READY, devUbConnection.ubConnStatus);

    status = devUbConnection.GetStatus();
    EXPECT_EQ(RmaConnStatus::READY, status);
    EXPECT_EQ(DevUbConnection::UbConnStatus::READY, devUbConnection.ubConnStatus);

    string msg = devUbConnection.Describe();
    EXPECT_NE(0, msg.length());
    GlobalMockObject::verify();
}

TEST_F(DevUbConnectionTest, rma_ub_connection_getstatus_change_status_invalid)
{
    // construct DevUbConnection
    RdmaHandle rdmaHandle = (void*)0x1000000;

    BasePortType portType(PortDeploymentType::DEV_NET, ConnectProtoType::UB);
    LinkData linkData(portType, 0, 1, 0, 1);
    std::string tag = "test";
    DevUbConnection devUbConnection(rdmaHandle, linkData.GetLocalAddr(), linkData.GetRemoteAddr(), OpMode::OPBASE);
    devUbConnection.tpProtocol = TpProtocol::CTP;

    //  When:
    devUbConnection.ubConnStatus = DevUbConnection::UbConnStatus::INVALID;

    // Then
    EXPECT_THROW(devUbConnection.GetStatus(), RmaConnException);
}

// 该接口主流程已不使用
TEST_F(DevUbConnectionTest, rma_ub_connection_suspend_change_status_suspend)
{
    // construct DevUbConnection
    RdmaHandle rdmaHandle = (void*)0x1000000;

    BasePortType portType(PortDeploymentType::DEV_NET, ConnectProtoType::UB);
    LinkData linkData(portType, 0, 1, 0, 1);
    std::string tag = "test";
    DevUbConnection devUbConnection(rdmaHandle, linkData.GetLocalAddr(), linkData.GetRemoteAddr(), OpMode::OPBASE);

    //  When:
    MOCKER(HrtFree).stubs().with(mockcpp::any()).will(returnValue(HcclResult::HCCL_SUCCESS));
    devUbConnection.jettyHandle = 1;
    devUbConnection.sqBuffVa = 0x1000000;
    devUbConnection.status = RmaConnStatus::READY;
    devUbConnection.ubConnStatus = DevUbConnection::UbConnStatus::READY;

    // Then
    EXPECT_EQ(true, devUbConnection.Suspend());
    EXPECT_EQ(true, devUbConnection.Suspend());
}

TEST_F(DevUbConnectionTest, rma_ub_connection_suspend_change_status_invalid)
{
    // construct DevUbConnection
    RdmaHandle rdmaHandle = (void*)0x1000000;

    BasePortType portType(PortDeploymentType::DEV_NET, ConnectProtoType::UB);
    LinkData linkData(portType, 0, 1, 0, 1);
    std::string tag = "test";
    DevUbConnection devUbConnection(rdmaHandle, linkData.GetLocalAddr(), linkData.GetRemoteAddr(), OpMode::OPBASE);

    //  When:
    MOCKER(HrtFree).stubs().with(mockcpp::any()).will(returnValue(HcclResult::HCCL_SUCCESS));

    // Then
    devUbConnection.status = RmaConnStatus::CLOSE;
    EXPECT_THROW(devUbConnection.Suspend(), RmaConnException);
    EXPECT_EQ(RmaConnStatus::CONN_INVALID, devUbConnection.status);

    string msg = devUbConnection.Describe();
    EXPECT_NE(0, msg.length());
}

TEST_F(DevUbConnectionTest, rma_ub_connection_get_pi_sqDepth_ok)
{
    // Given: socket time out
    MOCKER_CPP(&Socket::GetStatus).stubs().will(returnValue((SocketStatus)SocketStatus::TIMEOUT));
    RdmaHandle rdmaHandle = (void*)0x1000000;
    string tag = "SENDRECV";
    QpHandle fakeQpHandle = (void*)0x1000000;

    BasePortType portType(PortDeploymentType::DEV_NET, ConnectProtoType::UB);
    LinkData linkData(portType, 0, 1, 0, 1);

    // When
    DevUbConnection devUbConnection(rdmaHandle, linkData.GetLocalAddr(), linkData.GetRemoteAddr(), OpMode::OPBASE);

    // Then
    EXPECT_EQ(devUbConnection.piVal, 0);
    EXPECT_EQ(devUbConnection.sqDepth, 8192);
}

TEST_F(DevUbConnectionTest, rma_ub_connection_get_jfcMode_and_jettyHandle_ok)
{
    // Given: socket time out
    MOCKER_CPP(&Socket::GetStatus).stubs().will(returnValue((SocketStatus)SocketStatus::TIMEOUT));
    RdmaHandle rdmaHandle = (void*)0x1000000;
    string tag = "SENDRECV";
    QpHandle fakeQpHandle = (void*)0x1000000;

    BasePortType portType(PortDeploymentType::DEV_NET, ConnectProtoType::UB);
    LinkData linkData(portType, 0, 1, 0, 1);

    // When
    DevUbConnection devUbConnection(rdmaHandle, linkData.GetLocalAddr(), linkData.GetRemoteAddr(), OpMode::OPBASE);
    JettyHandle jettyHandle = 100;
    devUbConnection.jettyHandle = jettyHandle;

    // Then
    EXPECT_EQ(devUbConnection.jfcMode, HrtUbJfcMode::STARS_POLL);
    EXPECT_EQ(devUbConnection.GetJettyHandle(), jettyHandle);
}

TEST_F(DevUbConnectionTest, getExchangeDto_test)
{
    BasePortType portType(PortDeploymentType::DEV_NET, ConnectProtoType::UB);
    LinkData linkData(portType, 0, 1, 0, 1);

    RdmaHandle rdmaHandle = (void*)0x1000000;

    DevUbConnection devUbConnection(rdmaHandle, linkData.GetLocalAddr(), linkData.GetRemoteAddr(), OpMode::OPBASE);
    devUbConnection.status = RmaConnStatus::READY;
    devUbConnection.GetExchangeDto();
    devUbConnection.GetUniqueId();
};

TEST_F(DevUbConnectionTest, rma_ub_connection_ready_import_jetty)
{
    // construct DevUbConnection
    RdmaHandle rdmaHandle = (void*)0x1000000;
    BasePortType portType(PortDeploymentType::DEV_NET, ConnectProtoType::UB);
    LinkData linkData(portType, 0, 1, 0, 1);
    std::string tag = "test";
    DevUbConnection devUbConnection(rdmaHandle, linkData.GetLocalAddr(), linkData.GetRemoteAddr(), OpMode::OPBASE);
    EXPECT_EQ(RmaConnStatus::INIT, devUbConnection.status);

    //  When:
    devUbConnection.ubConnStatus = DevUbConnection::UbConnStatus::READY;

    // Then
    EXPECT_NO_THROW(devUbConnection.ImportRmtDto());
}

TEST_F(DevUbConnectionTest, tp_import_test)
{
    MOCKER(HrtGetDevicePhyIdByUserDevId)
        .defaults()
        .with(mockcpp::any(), outBound(static_cast<DevId>(0)))
        .will(returnValue(HcclResult::HCCL_SUCCESS));
    // construct DevUbConnection
    RdmaHandle rdmaHandle = (void*)0x1000000;

    BasePortType portType(PortDeploymentType::DEV_NET, ConnectProtoType::UB);
    LinkData linkData(portType, 10, 11, 10, 11);
    linkData.localAddr_ = IpAddress("10.0.0.1");
    linkData.remoteAddr_ = IpAddress("10.0.0.2");
    linkData.linkProtocol_ = LinkProtocol::UB_TP;
    std::string tag = "test";
    DevUbTpConnection devUbConnection(rdmaHandle, linkData.GetLocalAddr(), linkData.GetRemoteAddr(), OpMode::OPBASE);
    EXPECT_EQ(devUbConnection.GetStatus(), RmaConnStatus::INIT); // TP_INFO_GETTING
    EXPECT_EQ(devUbConnection.GetStatus(), RmaConnStatus::EXCHANGEABLE);

    // Then
    auto rmtDto = devUbConnection.GetExchangeDto();
    devUbConnection.ParseRmtExchangeDto(*rmtDto);
    devUbConnection.ImportRmtDto();
    EXPECT_EQ(devUbConnection.status, RmaConnStatus::EXCHANGEABLE);
    EXPECT_EQ(DevUbConnection::UbConnStatus::JETTY_IMPORTING, devUbConnection.ubConnStatus);

    EXPECT_EQ(devUbConnection.GetStatus(), RmaConnStatus::READY);
    EXPECT_EQ(DevUbConnection::UbConnStatus::READY, devUbConnection.ubConnStatus);
    GlobalMockObject::verify();
}

TEST_F(DevUbConnectionTest, ctp_import_test)
{
    // construct DevUbConnection
    RdmaHandle rdmaHandle = (void*)0x1000000;

    BasePortType portType(PortDeploymentType::DEV_NET, ConnectProtoType::UB);
    LinkData linkData(portType, 10, 11, 10, 11);
    linkData.localAddr_ = IpAddress("11.0.0.1");
    linkData.remoteAddr_ = IpAddress("11.0.0.2");
    linkData.linkProtocol_ = LinkProtocol::UB_CTP;
    std::string tag = "test";
    DevUbCtpConnection devUbConnection(rdmaHandle, linkData.GetLocalAddr(), linkData.GetRemoteAddr(), OpMode::OPBASE);
    EXPECT_EQ(devUbConnection.GetStatus(), RmaConnStatus::INIT); // TP_INFO_GETTING
    EXPECT_EQ(devUbConnection.GetStatus(), RmaConnStatus::EXCHANGEABLE);

    // Then
    auto rmtDto = devUbConnection.GetExchangeDto();
    devUbConnection.ParseRmtExchangeDto(*rmtDto);
    devUbConnection.ImportRmtDto();
    EXPECT_EQ(devUbConnection.status, RmaConnStatus::EXCHANGEABLE);
    EXPECT_EQ(DevUbConnection::UbConnStatus::JETTY_IMPORTING, devUbConnection.ubConnStatus);

    EXPECT_EQ(devUbConnection.GetStatus(), RmaConnStatus::READY);
    EXPECT_EQ(DevUbConnection::UbConnStatus::READY, devUbConnection.ubConnStatus);

    devUbConnection.tpInfo.tpHandle = 1;                // 控制非0
    EXPECT_NO_THROW(devUbConnection.ReleaseResource()); // 释放tp报错但是不影响流程
    GlobalMockObject::verify();
}

constexpr uint64_t expectSqBuffVa = 10;
constexpr uint32_t expectJettySqDepth = 512U;
uint32_t capturedJettySqDepth = 0U;
uint32_t capturedJettySqBufSize = 0U;
RequestHandle RaUbCreateJettyAsync_stub(
    const RdmaHandle handle, const HrtRaUbCreateJettyParam& in, vector<char_t>& out, void*& jettyHandle)
{
    capturedJettySqDepth = in.sqDepth;
    capturedJettySqBufSize = in.sqBufSize;
    struct QpCreateInfo info;
    info.ub.sqBuffVa = expectSqBuffVa;
    info.ub.id = 1;
    info.key.size = 0;
    info.key.value[0] = 0;
    info.ub.dbAddr = 0;
    out.resize(sizeof(info));
    memcpy(out.data(), &info, sizeof(info));
    jettyHandle = reinterpret_cast<void*>(0x12345678ULL);
    return static_cast<RequestHandle>(0x12345678ULL);
}
TEST_F(DevUbConnectionTest, Ut_CreateJetty_When_CorrectParams_ReturnIsOk)
{
    // construct DevUbConnection
    RdmaHandle rdmaHandle = (void*)0x1000000;
    BasePortType portType(PortDeploymentType::DEV_NET, ConnectProtoType::UB);
    LinkData linkData(portType, 10, 11, 10, 11);
    linkData.remoteAddr_ = IpAddress("11.0.0.2");
    linkData.linkProtocol_ = LinkProtocol::UB_CTP;
    std::string tag = "test";

    // When
    capturedJettySqDepth = 0U;
    capturedJettySqBufSize = 0U;
    MOCKER(RaUbCreateJettyAsync).stubs().will(invoke(RaUbCreateJettyAsync_stub));
    DevUbCtpConnection devUbCtpConn(
        rdmaHandle, linkData.GetLocalAddr(), linkData.GetRemoteAddr(), OpMode::OPBASE, false, HrtUbJfcMode::STARS_POLL,
        IpAddress(), IpAddress(), static_cast<u8>(UB_QOS_DEFAULT), TpManager::TA_TIMEOUT_NOT_SET, COMM_ENGINE_RESERVED,
        expectJettySqDepth);

    // Then
    devUbCtpConn.CreateJetty(false);
    devUbCtpConn.SetJettyInfo();
    EXPECT_EQ(devUbCtpConn.sqBuffVa, expectSqBuffVa);
    // STARS_POLL 模式不折算，sqDepth 原样透传（仅 USER_CTL 模式按 WQEBB 语义 /4 折算）
    EXPECT_EQ(capturedJettySqDepth, expectJettySqDepth);
    EXPECT_EQ(capturedJettySqBufSize, expectJettySqDepth * 64U * 4U);
}

TEST_F(DevUbConnectionTest, Ut_Describe_Tp_Mode)
{
    // construct DevUbConnection
    RdmaHandle rdmaHandle = (void*)0x1000000;

    BasePortType portType(PortDeploymentType::DEV_NET, ConnectProtoType::UB);
    LinkData linkData(portType, 10, 11, 10, 11);
    linkData.localAddr_ = IpAddress("10.0.0.1");
    linkData.remoteAddr_ = IpAddress("10.0.0.2");
    linkData.linkProtocol_ = LinkProtocol::UB_TP;
    std::string tag = "test";

    DevUbTpConnection devUbConnection(rdmaHandle, linkData.GetLocalAddr(), linkData.GetRemoteAddr(), OpMode::OPBASE);

    MOCKER(HrtRaGetTpAttrAsync).stubs().will(returnValue(HcclResult::HCCL_SUCCESS));

    std::string testDfx = "";
    HcclResult ret = devUbConnection.Describe(testDfx);
    EXPECT_EQ(ret, HcclResult::HCCL_SUCCESS);

    GlobalMockObject::verify();
}

TEST_F(DevUbConnectionTest, Ut_ImportRmtDto)
{
    MOCKER_CPP(&DevUbConnection::ThrowAbnormalStatus).stubs();
    // Given
    RdmaHandle rdmaHandle = (void*)0x1000000;

    BasePortType portType(PortDeploymentType::DEV_NET, ConnectProtoType::UB);
    LinkData linkData(portType, 0, 1, 0, 1);
    std::string tag = "test";

    // construct DevUbConnection
    DevUbConnection devUbConnection(rdmaHandle, linkData.GetLocalAddr(), linkData.GetRemoteAddr(), OpMode::OPBASE);
    devUbConnection.ubConnStatus = DevUbConnection::UbConnStatus::JETTY_CREATED;
    devUbConnection.tpProtocol = TpProtocol::UBOE;
    devUbConnection.ImportRmtDto();
    EXPECT_EQ(DevUbConnection::UbConnStatus::JETTY_IMPORTING, devUbConnection.ubConnStatus);
    GlobalMockObject::verify();
}

TEST_F(DevUbConnectionTest, Ut_DetachTpOwnership_WithValidTpHandle_ExpectSuccessAndFieldsSnapshotted)
{
    // 真实实现：tpHandle 有效时移交成功，releaseTpOnDestroy_ 置 false，ownership 五字段为成员快照
    RdmaHandle rdmaHandle = reinterpret_cast<void*>(0x1000000);
    BasePortType portType(PortDeploymentType::DEV_NET, ConnectProtoType::UB);
    LinkData linkData(portType, 0, 1, 0, 1);

    DevUbConnection conn(rdmaHandle, linkData.GetLocalAddr(), linkData.GetRemoteAddr(), OpMode::OPBASE);
    conn.tpProtocol = TpProtocol::UBOE;
    conn.tpInfo.tpHandle = 0x1234U;
    EXPECT_TRUE(conn.releaseTpOnDestroy_);

    DevUbConnection::TpOwnership ownership{};
    EXPECT_EQ(conn.DetachTpOwnership(ownership), HcclResult::HCCL_SUCCESS);
    EXPECT_FALSE(conn.releaseTpOnDestroy_);
    EXPECT_EQ(ownership.devLogicId, conn.devLogicId);
    EXPECT_EQ(ownership.locAddr, conn.locAddr);
    EXPECT_EQ(ownership.rmtAddr, conn.rmtAddr);
    EXPECT_EQ(ownership.tpProtocol, TpProtocol::UBOE);
    EXPECT_EQ(ownership.qos, static_cast<u32>(conn.qos_));
    EXPECT_EQ(ownership.tpInfo.tpHandle, 0x1234U);
}

TEST_F(DevUbConnectionTest, Ut_DetachTpOwnership_WithoutTpHandle_ExpectNotFoundAndFlagKept)
{
    // 真实实现：tpHandle=0（GetTpInfo 未完成/失败）无有效引用可移交，flag 保持 true（析构仍 ReleaseTp）
    RdmaHandle rdmaHandle = reinterpret_cast<void*>(0x1000000);
    BasePortType portType(PortDeploymentType::DEV_NET, ConnectProtoType::UB);
    LinkData linkData(portType, 0, 1, 0, 1);

    DevUbConnection conn(rdmaHandle, linkData.GetLocalAddr(), linkData.GetRemoteAddr(), OpMode::OPBASE);
    conn.tpInfo.tpHandle = 0;

    DevUbConnection::TpOwnership ownership{};
    EXPECT_EQ(conn.DetachTpOwnership(ownership), HcclResult::HCCL_E_NOT_FOUND);
    EXPECT_TRUE(conn.releaseTpOnDestroy_);
}

TEST_F(DevUbConnectionTest, Ut_DetachTpOwnership_Twice_ExpectIdempotent)
{
    // 幂等防御：第二次调用返回 NOT_FOUND，不再产出第二个释放回调（避免 useCnt 重复扣减）
    RdmaHandle rdmaHandle = reinterpret_cast<void*>(0x1000000);
    BasePortType portType(PortDeploymentType::DEV_NET, ConnectProtoType::UB);
    LinkData linkData(portType, 0, 1, 0, 1);

    DevUbConnection conn(rdmaHandle, linkData.GetLocalAddr(), linkData.GetRemoteAddr(), OpMode::OPBASE);
    conn.tpInfo.tpHandle = 0x1234U;

    DevUbConnection::TpOwnership first{};
    EXPECT_EQ(conn.DetachTpOwnership(first), HcclResult::HCCL_SUCCESS);
    DevUbConnection::TpOwnership second{};
    EXPECT_EQ(conn.DetachTpOwnership(second), HcclResult::HCCL_E_NOT_FOUND);
    EXPECT_FALSE(conn.releaseTpOnDestroy_);
}

TEST_F(DevUbConnectionTest, Ut_RestoreTpOwnershipOnDestroy_ExpectFlagRestored)
{
    // DetachTpOwnership 成功翻转标志后、调用方构造释放回调失败（bad_alloc 等）时的回滚：
    // Restore 还原析构释放，避免 TP 引用既不随析构释放也无回调接管（useCnt 永久漏扣）；
    // 重复调用无副作用
    RdmaHandle rdmaHandle = reinterpret_cast<void*>(0x1000000);
    BasePortType portType(PortDeploymentType::DEV_NET, ConnectProtoType::UB);
    LinkData linkData(portType, 0, 1, 0, 1);

    DevUbConnection conn(rdmaHandle, linkData.GetLocalAddr(), linkData.GetRemoteAddr(), OpMode::OPBASE);
    conn.tpInfo.tpHandle = 0x1234U;

    DevUbConnection::TpOwnership ownership{};
    ASSERT_EQ(conn.DetachTpOwnership(ownership), HcclResult::HCCL_SUCCESS);
    EXPECT_FALSE(conn.releaseTpOnDestroy_);

    conn.RestoreTpOwnershipOnDestroy();
    EXPECT_TRUE(conn.releaseTpOnDestroy_);

    conn.RestoreTpOwnershipOnDestroy();
    EXPECT_TRUE(conn.releaseTpOnDestroy_);
}

TEST_F(DevUbConnectionTest, Ut_UbRtpConnection_Constructor_SetsTpProtocolAndQos)
{
    constexpr u32 expectedSqDepth = 512U;
    RdmaHandle rdmaHandle = (void*)0x1000000;
    BasePortType portType(PortDeploymentType::DEV_NET, ConnectProtoType::UB);
    LinkData linkData(portType, 0, 1, 0, 1);
    Hccl::IpAddress locIpv4Addr("10.0.0.1");
    Hccl::IpAddress rmtIpv4Addr("10.0.0.2");
    constexpr u8 qos = 6U;

    DevUbRtpConnection ubRtpConn(
        rdmaHandle, linkData.GetLocalAddr(), linkData.GetRemoteAddr(), OpMode::OPBASE, true, HrtUbJfcMode::STARS_POLL,
        locIpv4Addr, rmtIpv4Addr, qos, TpManager::TA_TIMEOUT_NOT_SET, COMM_ENGINE_RESERVED, expectedSqDepth);

    EXPECT_EQ(ubRtpConn.tpProtocol, TpProtocol::UB_RTP);
    EXPECT_EQ(ubRtpConn.jettyTimeOut, 16);
    EXPECT_EQ(ubRtpConn.qos_, qos);
    // STARS_POLL 模式不折算，sqDepth 原样透传（仅 USER_CTL 模式按 WQEBB 语义 /4 折算）
    EXPECT_EQ(ubRtpConn.sqDepth, expectedSqDepth);
}

/**
 * 场景：USER_CTL 模式（AIV 软件直发）下，显式配置的 sqDepth 按 WQEBB 语义 /4 折算为 WQE 数
 * 预期：512 折算为 512/4 = 128
 */
TEST_F(DevUbConnectionTest, Ut_UserCtlMode_SqDepth_DividedByFour)
{
    constexpr u32 inSqDepth = 512U;
    RdmaHandle rdmaHandle = (void*)0x1000000;
    BasePortType portType(PortDeploymentType::DEV_NET, ConnectProtoType::UB);
    LinkData linkData(portType, 0, 1, 0, 1);

    DevUbRtpConnection ubRtpConn(
        rdmaHandle, linkData.GetLocalAddr(), linkData.GetRemoteAddr(), OpMode::OPBASE, true, HrtUbJfcMode::USER_CTL,
        linkData.GetLocalAddr(), linkData.GetRemoteAddr(), static_cast<u8>(UB_QOS_DEFAULT),
        TpManager::TA_TIMEOUT_NOT_SET, COMM_ENGINE_RESERVED, inSqDepth);

    EXPECT_EQ(ubRtpConn.sqDepth, inSqDepth / 4U);
}

/**
 * 场景：USER_CTL 模式下，小值配置折算后低于 UB_SQ_MIN_DEPTH 时被托底
 * 预期：32 折算为 32/4 = 8，被 max(16, 8) 托底为 16（实际容量 64 WQEBB）
 */
TEST_F(DevUbConnectionTest, Ut_UserCtlMode_SmallSqDepth_ClampedToMin)
{
    constexpr u32 inSqDepth = 32U;
    RdmaHandle rdmaHandle = (void*)0x1000000;
    BasePortType portType(PortDeploymentType::DEV_NET, ConnectProtoType::UB);
    LinkData linkData(portType, 0, 1, 0, 1);

    DevUbRtpConnection ubRtpConn(
        rdmaHandle, linkData.GetLocalAddr(), linkData.GetRemoteAddr(), OpMode::OPBASE, true, HrtUbJfcMode::USER_CTL,
        linkData.GetLocalAddr(), linkData.GetRemoteAddr(), static_cast<u8>(UB_QOS_DEFAULT),
        TpManager::TA_TIMEOUT_NOT_SET, COMM_ENGINE_RESERVED, inSqDepth);

    EXPECT_EQ(ubRtpConn.sqDepth, 16U);
}

/**
 * 场景：USER_CTL 模式下，配置值折算后恰好等于 UB_SQ_MIN_DEPTH（不触发托底）
 * 预期：64 折算为 64/4 = 16，配置值即实际 WQEBB 容量（数据面拿到 64）
 */
TEST_F(DevUbConnectionTest, Ut_UserCtlMode_SqDepthSixtyFour_NoClamp)
{
    constexpr u32 inSqDepth = 64U;
    RdmaHandle rdmaHandle = (void*)0x1000000;
    BasePortType portType(PortDeploymentType::DEV_NET, ConnectProtoType::UB);
    LinkData linkData(portType, 0, 1, 0, 1);

    DevUbRtpConnection ubRtpConn(
        rdmaHandle, linkData.GetLocalAddr(), linkData.GetRemoteAddr(), OpMode::OPBASE, true, HrtUbJfcMode::USER_CTL,
        linkData.GetLocalAddr(), linkData.GetRemoteAddr(), static_cast<u8>(UB_QOS_DEFAULT),
        TpManager::TA_TIMEOUT_NOT_SET, COMM_ENGINE_RESERVED, inSqDepth);

    EXPECT_EQ(ubRtpConn.sqDepth, inSqDepth / 4U);
}

/**
 * 场景：USER_CTL 模式下，sqDepth 未配置（UB_SQ_DEPTH_NOT_SET）时使用默认值
 * 预期：sqDepth 为 OPBASED_UB_SQ_DEPTH_MAX（8192）
 */
TEST_F(DevUbConnectionTest, Ut_UserCtlMode_SqDepthNotSet_UsesDefault)
{
    RdmaHandle rdmaHandle = (void*)0x1000000;
    BasePortType portType(PortDeploymentType::DEV_NET, ConnectProtoType::UB);
    LinkData linkData(portType, 0, 1, 0, 1);

    DevUbRtpConnection ubRtpConn(
        rdmaHandle, linkData.GetLocalAddr(), linkData.GetRemoteAddr(), OpMode::OPBASE, true, HrtUbJfcMode::USER_CTL,
        linkData.GetLocalAddr(), linkData.GetRemoteAddr(), static_cast<u8>(UB_QOS_DEFAULT),
        TpManager::TA_TIMEOUT_NOT_SET, COMM_ENGINE_RESERVED, UB_SQ_DEPTH_NOT_SET);

    EXPECT_EQ(ubRtpConn.sqDepth, 8192U);
}

/**
 * 场景：USER_CTL 模式下，AICPU 引擎 sqDepth 未配置（UB_SQ_DEPTH_NOT_SET）时使用 AICPU 默认值
 * 预期：sqDepth 为 OPBASED_AICPU_UB_SQ_DEPTH_DEFAULT（1024）
 */
TEST_F(DevUbConnectionTest, Ut_UserCtlMode_AicpuSqDepthNotSet_UsesAicpuDefault)
{
    RdmaHandle rdmaHandle = (void*)0x1000000;
    BasePortType portType(PortDeploymentType::DEV_NET, ConnectProtoType::UB);
    LinkData linkData(portType, 0, 1, 0, 1);

    DevUbRtpConnection ubRtpConn(
        rdmaHandle, linkData.GetLocalAddr(), linkData.GetRemoteAddr(), OpMode::OPBASE, true, HrtUbJfcMode::USER_CTL,
        linkData.GetLocalAddr(), linkData.GetRemoteAddr(), static_cast<u8>(UB_QOS_DEFAULT),
        TpManager::TA_TIMEOUT_NOT_SET, COMM_ENGINE_AICPU_TS, UB_SQ_DEPTH_NOT_SET);

    EXPECT_EQ(ubRtpConn.sqDepth, 1024U);
}

static HcclResult StubGetTpInfoWithMappedQos(TpManager*, const RaUbGetTpInfoParam&, TpInfo& tpInfo, bool)
{
    tpInfo.tpHandle = 0x555ULL;
    tpInfo.hasMappedJettyPriority = true;
    tpInfo.mappedJettyPriority = 6U;
    return HCCL_SUCCESS;
}

static u8 gCapturedJettyCreateQos = 0U;
RequestHandle CaptureQosRaUbCreateJettyAsync(
    const RdmaHandle handle, const HrtRaUbCreateJettyParam& in, vector<char_t>& out, void*& jettyHandle)
{
    gCapturedJettyCreateQos = in.qos;
    struct QpCreateInfo info {};
    info.ub.sqBuffVa = expectSqBuffVa;
    info.ub.id = 1;
    info.key.size = 0;
    out.resize(sizeof(info));
    memcpy(out.data(), &info, sizeof(info));
    jettyHandle = reinterpret_cast<void*>(0x12345678ULL);
    return static_cast<RequestHandle>(0x12345678ULL);
}

TEST_F(DevUbConnectionTest, Ut_DevUsed_DeferJettyUntilTpReady_And_MapQos)
{
    GlobalMockObject::verify();
    gCapturedJettyCreateQos = 0U;
    MOCKER(RaUbCreateJettyAsync).stubs().will(invoke(CaptureQosRaUbCreateJettyAsync));
    MOCKER_CPP(&TpManager::GetTpInfo).stubs().will(returnValue(HCCL_E_AGAIN)).then(invoke(StubGetTpInfoWithMappedQos));

    RdmaHandle rdmaHandle = reinterpret_cast<void*>(0x1000000);
    BasePortType portType(PortDeploymentType::DEV_NET, ConnectProtoType::UB);
    LinkData linkData(portType, 20, 21, 20, 21);
    linkData.localAddr_ = IpAddress("12.0.0.1");
    linkData.remoteAddr_ = IpAddress("12.0.0.2");
    linkData.linkProtocol_ = LinkProtocol::UB_CTP;

    const u8 requestQos = 3U;
    DevUbCtpConnection devUbConnection(
        rdmaHandle, linkData.GetLocalAddr(), linkData.GetRemoteAddr(), OpMode::OPBASE, true, HrtUbJfcMode::STARS_POLL,
        IpAddress(), IpAddress(), requestQos);
    devUbConnection.tpProtocol = TpProtocol::CTP;

    EXPECT_EQ(devUbConnection.GetStatus(), RmaConnStatus::INIT);
    EXPECT_EQ(devUbConnection.ubConnStatus, DevUbConnection::UbConnStatus::TP_INFO_GETTING);
    EXPECT_EQ(devUbConnection.GetStatus(), RmaConnStatus::INIT);
    EXPECT_EQ(devUbConnection.ubConnStatus, DevUbConnection::UbConnStatus::JETTY_CREATING);
    EXPECT_EQ(devUbConnection.qos_, requestQos);
    EXPECT_EQ(gCapturedJettyCreateQos, static_cast<u8>(6U));
    EXPECT_EQ(devUbConnection.GetStatus(), RmaConnStatus::EXCHANGEABLE);
    GlobalMockObject::verify();
}

TEST_F(DevUbConnectionTest, Ut_CreateJetty_PassesConfiguredQos)
{
    gCapturedJettyCreateQos = 0U;
    MOCKER(RaUbCreateJettyAsync).stubs().will(invoke(CaptureQosRaUbCreateJettyAsync));

    RdmaHandle rdmaHandle = reinterpret_cast<void*>(0x1000000);
    BasePortType portType(PortDeploymentType::DEV_NET, ConnectProtoType::UB);
    LinkData linkData(portType, 10, 11, 10, 11);
    linkData.linkProtocol_ = LinkProtocol::UB_CTP;

    DevUbCtpConnection devUbCtpConn(
        rdmaHandle, linkData.GetLocalAddr(), linkData.GetRemoteAddr(), OpMode::OPBASE, false, HrtUbJfcMode::STARS_POLL,
        IpAddress(), IpAddress(), 5U);
    devUbCtpConn.tpInfo.tpHandle = 0x100ULL;
    devUbCtpConn.tpInfo.hasMappedJettyPriority = true;
    devUbCtpConn.tpInfo.mappedJettyPriority = 5U;
    devUbCtpConn.CreateJetty(false);
    EXPECT_EQ(gCapturedJettyCreateQos, static_cast<u8>(5U));
    GlobalMockObject::verify();
}

TEST_F(DevUbConnectionTest, Ut_AivEngine_Constructor_CreatesAivUrmaJfc)
{
    RdmaHandle rdmaHandle = (void*)0x1000000;
    BasePortType portType(PortDeploymentType::DEV_NET, ConnectProtoType::UB);
    LinkData linkData(portType, 0, 1, 0, 1);

    DevUbConnection devUbConnection(
        rdmaHandle, linkData.GetLocalAddr(), linkData.GetRemoteAddr(), OpMode::OPBASE, false, HrtUbJfcMode::STARS_POLL,
        IpAddress(), IpAddress(), static_cast<u8>(UB_QOS_DEFAULT), TpManager::TA_TIMEOUT_NOT_SET, COMM_ENGINE_AIV);

    EXPECT_EQ(devUbConnection.engine_, COMM_ENGINE_AIV);
    EXPECT_EQ(devUbConnection.jfcHandle, static_cast<JfcHandle>(0x0));
    GlobalMockObject::verify();
}

TEST_F(DevUbConnectionTest, Ut_AdvanceUbConnFromJettyImportWaiting_TimeoutFollowsLinkTimeoutEnv)
{
    // 回归：等待对端 publish 的上限取建链超时 HCCL_CONNECT_TIMEOUT（对齐 PR#5687 get/set tp attr
    // 等建链期异步等待口径），jettyTimeOut 档位值（hw_value, 0-31）不再被误当作秒数。
    // 边界动态取 env 实际值构造，对任意合法配置（120s~7200s）自洽。
    RdmaHandle rdmaHandle = reinterpret_cast<void*>(0x1000000);
    BasePortType portType(PortDeploymentType::DEV_NET, ConnectProtoType::UB);
    LinkData linkData(portType, 0, 1, 0, 1);

    DevUbConnection conn(rdmaHandle, linkData.GetLocalAddr(), linkData.GetRemoteAddr(), OpMode::OPBASE);
    conn.ubConnStatus = DevUbConnection::UbConnStatus::JETTY_IMPORT_WAITING;
    // 档位 0：旧行为被当作"0 秒"立即判超时；现档位不参与软件等待，不再立即超时
    conn.jettyTimeOut = 0;
    // pollCount 置 1 走退避分支，未超时路径不会触发 AcquireOrWaitSharedRemoteJetty
    conn.importWaitingPollCount_ = 1U;

    const std::chrono::seconds timeoutSec(EnvConfig::GetInstance().GetSocketConfig().GetLinkTimeOut());
    conn.importWaitingStart_ = std::chrono::steady_clock::now();
    EXPECT_NO_THROW(conn.AdvanceUbConnFromJettyImportWaiting());

    // 等待 600ms 远小于 120s 下限，不判超时（覆盖档位 0 曾被当作 0 秒的回归点）
    conn.importWaitingStart_ = std::chrono::steady_clock::now() - std::chrono::milliseconds(600);
    EXPECT_NO_THROW(conn.AdvanceUbConnFromJettyImportWaiting());

    // 等待时长为上限一半仍在时限内，不判超时；不贴近边界构造，
    // 避免赋值与被测函数内部取时之间进程被抢占导致偶发假失败（精确超时边界由下方分支覆盖）
    conn.importWaitingStart_ = std::chrono::steady_clock::now() - timeoutSec / 2;
    EXPECT_NO_THROW(conn.AdvanceUbConnFromJettyImportWaiting());

    // 超过时限判超时抛 InternalException
    conn.importWaitingStart_ = std::chrono::steady_clock::now() - (timeoutSec + std::chrono::seconds(1));
    EXPECT_THROW(conn.AdvanceUbConnFromJettyImportWaiting(), InternalException);
    GlobalMockObject::verify();
}

TEST_F(DevUbConnectionTest, Ut_AdvanceUbConnFromJettyImportWaiting_GearNotAffectWaitLimit)
{
    // 档位 16 旧行为被当作 16 秒；现档位只传给 CreateJetty 的 errTimeout，
    // 等待上限与档位 0 完全一致（同为建链超时口径）
    RdmaHandle rdmaHandle = reinterpret_cast<void*>(0x1000000);
    BasePortType portType(PortDeploymentType::DEV_NET, ConnectProtoType::UB);
    LinkData linkData(portType, 0, 1, 0, 1);

    DevUbConnection conn(rdmaHandle, linkData.GetLocalAddr(), linkData.GetRemoteAddr(), OpMode::OPBASE);
    conn.ubConnStatus = DevUbConnection::UbConnStatus::JETTY_IMPORT_WAITING;
    conn.jettyTimeOut = 16;
    conn.importWaitingPollCount_ = 1U;

    const std::chrono::seconds timeoutSec(EnvConfig::GetInstance().GetSocketConfig().GetLinkTimeOut());
    // 保证 20s 落在判别窗口 (16s, 建链超时) 内
    ASSERT_GT(timeoutSec.count(), 21);

    // 等待 15s：旧口径（档位 16 当 16 秒）下未超时，现口径下更不会，不判超时
    conn.importWaitingStart_ = std::chrono::steady_clock::now() - std::chrono::seconds(15);
    EXPECT_NO_THROW(conn.AdvanceUbConnFromJettyImportWaiting());

    // 等待 20s：唯一判别窗口（16s < elapsed < 建链超时），旧口径下误判超时，现口径下不判超时；
    // 锁定"档位值不参与软件等待上限"语义，防止回退为按档位秒数计时
    conn.importWaitingStart_ = std::chrono::steady_clock::now() - std::chrono::seconds(20);
    EXPECT_NO_THROW(conn.AdvanceUbConnFromJettyImportWaiting());

    // 超过建链超时口径判超时抛 InternalException
    conn.importWaitingStart_ = std::chrono::steady_clock::now() - (timeoutSec + std::chrono::seconds(1));
    EXPECT_THROW(conn.AdvanceUbConnFromJettyImportWaiting(), InternalException);
    GlobalMockObject::verify();
}
