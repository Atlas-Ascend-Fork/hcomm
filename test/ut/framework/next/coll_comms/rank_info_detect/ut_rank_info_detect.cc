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
#include <chrono>
#include <cstdlib>
#include <future>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>

#define private public
#include "rank_info_detect.h"
#include "host_socket_handle_manager.h"
#include "socket.h"
#include "whitelist.h"
#include "hccp_peer_manager.h"
#include "dev_type.h"
#include "orion_adapter_rts.h"
#include "invalid_params_exception.h"
#include "host_ip_not_found_exception.h"
#include "internal_exception.h"
#include "network_api_exception.h"
#include "null_ptr_exception.h"
#include "env_config/env_config_v2.h"
#include "env_func.h"
#include "bootstrap_ip.h"
#include "preempt_port_manager_v2.h"
#include "rank_info_utils.h"
#include "rank_info_detect.h"
#undef private
#include "env_config_stub.h"
#include "env_config/env_config_v2.h"

using namespace std;
using namespace Hccl;

namespace Hccl {
std::vector<IpAddress> GetHostSocketWhitelist();
}

namespace {
std::vector<IpAddress> ReturnLocalHostWhitelist() { return {IpAddress("127.0.0.1")}; }

void FillHostWhiteList(Whitelist* whitelist, std::vector<IpAddress>& whiteList)
{
    (void)whitelist;
    whiteList = ReturnLocalHostWhitelist();
}

HcclResult StubServerInit([[maybe_unused]] RankInfoDetect* self, shared_ptr<Socket>& serverSocket)
{
    serverSocket = make_shared<Socket>(
        nullptr, IpAddress(), 0, IpAddress(), "server", SocketRole::SERVER, Hccl::NicType::HOST_NIC_TYPE);
    return HcclResult::HCCL_SUCCESS;
}

} // namespace

class RankInfoDetectTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "RankInfoDetectTest tests set up." << std::endl; }

    static void TearDownTestCase() { std::cout << "RankInfoDetectTest tests tear down." << std::endl; }

    virtual void SetUp()
    {
        MOCKER(HrtRaSocketInit).stubs().with(mockcpp::any(), mockcpp::any()).will(ignoreReturnValue());
        MOCKER_CPP(&HccpPeerManager::Init).stubs().with(mockcpp::any()).will(ignoreReturnValue());
        MOCKER_CPP(&HccpPeerManager::DeInit).stubs().with(mockcpp::any()).will(ignoreReturnValue());
        SocketHandle hostSocketHandle;
        MOCKER_CPP(&HostSocketHandleManager::Create)
            .stubs()
            .with(mockcpp::any(), mockcpp::any())
            .will(returnValue(hostSocketHandle));
        MOCKER(HrtGetDevice).stubs().with(outBound(s32(0))).will(returnValue(HcclResult::HCCL_SUCCESS));
        MOCKER(HrtGetDevicePhyIdByUserDevId)
            .stubs()
            .with(mockcpp::any(), outBound(static_cast<DevId>(0)))
            .will(returnValue(HcclResult::HCCL_SUCCESS));
        MOCKER(HrtRaInit).stubs().with(mockcpp::any()).will(ignoreReturnValue());
        MOCKER(HrtRaDeInit).stubs().with(mockcpp::any()).will(ignoreReturnValue());
        MOCKER(HrtGetDeviceType)
            .stubs()
            .with(outBound((Hccl::DevType)Hccl::DevType::DEV_TYPE_950))
            .will(returnValue(HcclResult::HCCL_SUCCESS));
        std::vector<std::pair<std::string, IpAddress>> hostIfInfos;
        hostIfInfos.push_back(std::make_pair("lo", IpAddress("127.0.0.1")));
        MOCKER(HrtGetHostIf).stubs().with(mockcpp::any()).will(returnValue(hostIfInfos));
        MOCKER(HrtRaSocketTryListenOneStart).stubs().with(mockcpp::any(), mockcpp::any()).will(returnValue(true));
        MOCKER(HrtGetDeviceCount).stubs().with(outBound(u32(8))).will(returnValue(HcclResult::HCCL_SUCCESS));
        MOCKER(HrtSetDevice).stubs().with(mockcpp::any()).will(returnValue(HcclResult::HCCL_SUCCESS));
        MOCKER(HrtResetDevice).stubs().with(mockcpp::any()).will(returnValue(HcclResult::HCCL_SUCCESS));
        std::cout << "A Test case in RankInfoDetectTest SetUP" << std::endl;
    }

    virtual void TearDown()
    {
        GlobalMockObject::verify();
        std::cout << "A Test case in RankInfoDetectTest TearDown" << std::endl;
    }

    void MockSetupServerWhitelistResult(HcclResult ret)
    {
        MOCKER(GetBootstrapIp).stubs().with(mockcpp::any()).will(returnValue(IpAddress("127.0.0.1")));
        MOCKER_CPP(&RankInfoDetect::ServerInit)
            .stubs()
            .with(mockcpp::any())
            .will(returnValue(HcclResult::HCCL_SUCCESS));
        MOCKER_CPP(&RankInfoDetect::GetRootHandle)
            .stubs()
            .with(mockcpp::any())
            .will(returnValue(HcclResult::HCCL_SUCCESS));
        MOCKER_CPP(&RankInfoDetect::GetHandleAndAddHostSocketWhitelist).stubs().with().will(returnValue(ret));
    }

    void MockFixedPortBasePort(u32 basePort)
    {
        fakeEnvConfig_.hcclIfBasePort = CfgField<u32>{"HCCL_IF_BASE_PORT", basePort, Str2T<u32>};
        fakeEnvConfig_.hcclIfBasePort.isParsed = true;
        fakeEnvConfig_.hcclHostSocketPortRange.isParsed = true;
        MOCKER_CPP(&Hccl::EnvConfig::GetHostNicConfig).stubs().will(returnValue(fakeEnvConfig_));
    }

    std::shared_ptr<RankInfoDetectService> CreatePruneTestService()
    {
        auto serverSocket = std::make_shared<Socket>(
            socketHandle, localIp, 0, remoteIp, tag, SocketRole::SERVER, Hccl::NicType::DEVICE_NIC_TYPE);
        std::shared_ptr<RankInfoDetectService> service
            = std::make_shared<RankInfoDetectService>(0, serverSocket, tag, std::vector<RaSocketWhitelist>{});
        // 避免测试析构时对真实 socket 做 TearDown，仅验证 PruneRankState 的容器裁剪逻辑。
        service->serverSocket_ = nullptr;
        return service;
    }

    IpAddress remoteIp;
    IpAddress localIp;
    SocketHandle socketHandle;
    std::string tag = "test";
    EnvHostNicConfig fakeEnvConfig_;
};

TEST_F(RankInfoDetectTest, Ut_SetupServer_When_Invalid_Ip_Expect_E_INTERNAL)
{
    // when
    MOCKER(GetBootstrapIp).stubs().with(mockcpp::any()).will(returnValue(IpAddress()));
    SocketHandle socketHandle;
    MOCKER_CPP(&RankInfoDetect::GetHostSocketHandle).stubs().with().will(returnValue(socketHandle));
    MOCKER_CPP(&RankInfoDetect::SetupRankInfoDetectService)
        .stubs()
        .with(mockcpp::any())
        .will(returnValue(HcclResult::HCCL_SUCCESS));
    MOCKER_CPP(&RankInfoDetect::GetRootHandle).stubs().with(mockcpp::any()).will(returnValue(HcclResult::HCCL_SUCCESS));

    // check
    shared_ptr<RankInfoDetect> rankInfoDetect = make_shared<RankInfoDetect>();
    HcclRootHandleV2 outRootHandle;
    EXPECT_EQ(rankInfoDetect->SetupServer(outRootHandle), HcclResult::HCCL_E_INTERNAL);
}

TEST_F(RankInfoDetectTest, Ut_SetupServer_When_WhitelistReturnsEPtr_Expect_E_PTR)
{
    MockSetupServerWhitelistResult(HCCL_E_PTR);

    RankInfoDetect rankInfoDetect;
    HcclRootHandleV2 rootHandle{};
    EXPECT_EQ(rankInfoDetect.SetupServer(rootHandle), HcclResult::HCCL_E_PTR);
}

TEST_F(RankInfoDetectTest, Ut_SetupServer_When_WhitelistReturnsENetwork_Expect_E_NETWORK)
{
    MockSetupServerWhitelistResult(HCCL_E_NETWORK);

    RankInfoDetect rankInfoDetect;
    HcclRootHandleV2 rootHandle{};
    EXPECT_EQ(rankInfoDetect.SetupServer(rootHandle), HcclResult::HCCL_E_NETWORK);
}

TEST_F(RankInfoDetectTest, Ut_SetupServer_When_WhitelistReturnsEInternal_Expect_E_INTERNAL)
{
    MockSetupServerWhitelistResult(HCCL_E_INTERNAL);

    RankInfoDetect rankInfoDetect;
    HcclRootHandleV2 rootHandle{};
    EXPECT_EQ(rankInfoDetect.SetupServer(rootHandle), HcclResult::HCCL_E_INTERNAL);
}

TEST_F(RankInfoDetectTest, Ut_GetHostSocketHandle_When_WhitelistEnabled_Expect_DeferTagConfiguration)
{
    // when
    MOCKER(HrtGetDeviceCount).stubs().with(outBound(8u)).will(returnValue(HcclResult::HCCL_SUCCESS));
    MOCKER(HrtRaSocketWhiteListAdd).stubs().with(mockcpp::any(), mockcpp::any()).will(ignoreReturnValue());
    MOCKER(HrtRaSocketSetWhiteListStatus).stubs().with(mockcpp::any()).will(ignoreReturnValue());
    EnvHostNicConfig envConfig;
    EnvHostNicConfig& fakeEnvConfig = envConfig;
    fakeEnvConfig.whitelistDisable = CfgField<bool>{"HCCL_WHITELIST_DISABLE", false, CastBin2Bool};
    fakeEnvConfig.whitelistDisable.isParsed = true;
    fakeEnvConfig.hcclWhiteListFile = CfgField<std::string>{"HCCL_WHITELIST_FILE", "unused", Str2T<std::string>};
    fakeEnvConfig.hcclWhiteListFile.isParsed = true;
    fakeEnvConfig.hcclIfIp.isParsed = true;
    fakeEnvConfig.hcclSocketIfName.isParsed = true;
    MOCKER_CPP(&Hccl::EnvConfig::GetHostNicConfig).stubs().will(returnValue(fakeEnvConfig));
    MOCKER(GetHostSocketWhitelist).stubs().with().will(invoke(ReturnLocalHostWhitelist));
    MOCKER_CPP(&Whitelist::GetHostWhiteList).stubs().with(mockcpp::any()).will(invoke(FillHostWhiteList));

    // check
    EXPECT_NO_THROW(GetBootstrapIp(0));
    shared_ptr<RankInfoDetect> rankInfoDetect = make_shared<RankInfoDetect>();
    HcclRootHandleV2 outRootHandle;
    EXPECT_NO_THROW(rankInfoDetect->GetHostSocketHandle());
    EXPECT_EQ(rankInfoDetect->hostSocketWlist_.size(), 1U);
    EXPECT_TRUE(rankInfoDetect->wlistInfo_.empty());
}

TEST_F(RankInfoDetectTest, Ut_AddHostSocketWhitelist_When_TagInputsReady_Expect_CorrectTag)
{
    RankInfoDetect rankInfoDetect;
    rankInfoDetect.identifier_ = "test_identifier";
    rankInfoDetect.hostPort_ = 60001;
    std::vector<IpAddress> whitelist{IpAddress("127.0.0.1")};

    MOCKER(HrtRaSocketWhiteListAdd).stubs().with(mockcpp::any(), mockcpp::any()).will(ignoreReturnValue());
    EXPECT_EQ(rankInfoDetect.AddHostSocketWhitelist(socketHandle, whitelist), HCCL_SUCCESS);
    ASSERT_EQ(rankInfoDetect.wlistInfo_.size(), 1U);
    EXPECT_EQ(rankInfoDetect.wlistInfo_[0].tag, "rank_info_detect_default_tag_test_identifier_60001");
}

TEST_F(RankInfoDetectTest, Ut_AddHostSocketWhitelist_When_HrtThrowsStdException_Expect_E_INTERNAL)
{
    RankInfoDetect rankInfoDetect;
    rankInfoDetect.identifier_ = "test_identifier";
    rankInfoDetect.hostPort_ = 60001;
    std::vector<IpAddress> whitelist{IpAddress("127.0.0.1")};

    MOCKER(HrtRaSocketWhiteListAdd)
        .expects(once())
        .with(mockcpp::any(), mockcpp::any())
        .will(throws(std::runtime_error("add whitelist failed")));
    EXPECT_EQ(rankInfoDetect.AddHostSocketWhitelist(socketHandle, whitelist), HCCL_E_INTERNAL);
}

TEST_F(RankInfoDetectTest, Ut_GetHandleAndAddHostSocketWhitelist_When_WhitelistEmpty_Expect_ReturnDirectly)
{
    RankInfoDetect rankInfoDetect;
    rankInfoDetect.wlistInfo_.push_back(RaSocketWhitelist{});

    MOCKER_CPP(&HostSocketHandleManager::Get).expects(never());
    MOCKER(HrtRaSocketWhiteListAdd).expects(never());

    EXPECT_EQ(rankInfoDetect.GetHandleAndAddHostSocketWhitelist(), HCCL_SUCCESS);
    EXPECT_TRUE(rankInfoDetect.wlistInfo_.empty());
}

TEST_F(RankInfoDetectTest, Ut_GetHandleAndAddHostSocketWhitelist_When_SocketHandleNull_Expect_E_PTR)
{
    RankInfoDetect rankInfoDetect;
    rankInfoDetect.devPhyId_ = 0;
    rankInfoDetect.hostIp_ = IpAddress("127.0.0.1");
    rankInfoDetect.identifier_ = "test_identifier";
    rankInfoDetect.hostPort_ = 60001;
    rankInfoDetect.hostSocketWlist_ = {IpAddress("127.0.0.1")};
    rankInfoDetect.wlistInfo_.push_back(RaSocketWhitelist{});

    SocketHandle nullHandle = nullptr;
    MOCKER_CPP(&HostSocketHandleManager::Get)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(nullHandle));
    MOCKER(HrtRaSocketWhiteListAdd).expects(never());

    EXPECT_EQ(rankInfoDetect.GetHandleAndAddHostSocketWhitelist(), HCCL_E_PTR);
    EXPECT_TRUE(rankInfoDetect.wlistInfo_.empty());
}

TEST_F(RankInfoDetectTest, Ut_ClientInit_When_Input_Expect_NO_THROW)
{
    // check
    RankInfoDetect rankInfoDetect{};
    HcclRootHandleV2 handle{};
    string ip = "1.1.1.1";
    memcpy_s(handle.ip, ip.size(), ip.c_str(), ip.size());
    EXPECT_NO_THROW(rankInfoDetect.ClientInit(handle));
}

TEST_F(RankInfoDetectTest, Ut_ServerInit_When_Invalid_Port_Expect_ListenPreempt)
{
    // when
    SocketHandle hostSocketHandle = nullptr;
    MOCKER_CPP(&RankInfoDetect::GetHostSocketHandle).stubs().with().will(returnValue(hostSocketHandle));
    MOCKER_CPP(&PreemptPortManager::ListenPreempt)
        .stubs()
        .with(mockcpp::any(), mockcpp::any(), mockcpp::any())
        .will(throws(InternalException("aaa")));

    // check
    shared_ptr<RankInfoDetect> rankInfoDetect = make_shared<RankInfoDetect>();
    rankInfoDetect->hostPort_ = Hccl::HCCL_INVALID_PORT;
    shared_ptr<Socket> serverSocket;
    EXPECT_EQ(rankInfoDetect->ServerInit(serverSocket), HCCL_E_INTERNAL);
}

TEST_F(RankInfoDetectTest, Ut_SetupAgent_When_Input_Expect_NO_THROW)
{
    // when
    MOCKER_CPP(&RankInfoDetectClient::Setup).stubs().with(mockcpp::any()).will(returnValue(HcclResult::HCCL_SUCCESS));
    MOCKER_CPP(&IpAddress::InitBinaryAddr).stubs().with(mockcpp::any()).will(ignoreReturnValue());
    MOCKER_CPP(&RankInfoDetectClient::TearDown).stubs().with(mockcpp::any()).will(ignoreReturnValue());

    // check
    RankInfoDetect rankInfoDetect;
    HcclRootHandleV2 rootHandle;
    EXPECT_EQ(rankInfoDetect.SetupAgent(0, 0, rootHandle), HcclResult::HCCL_SUCCESS);
}

TEST_F(RankInfoDetectTest, Ut_SetupRankInfoDetectService_When_Input_Expect_NO_THROW)
{
    // when
    MOCKER_CPP(&RankInfoDetectService::Setup).stubs().with(mockcpp::any()).will(returnValue(HcclResult::HCCL_SUCCESS));

    // check
    RankInfoDetect rankInfoDetect;
    HcclRootHandleV2 rootHandle;
    std::shared_ptr<Socket> socket = std::make_shared<Socket>(
        socketHandle, localIp, 0, remoteIp, tag, SocketRole::SERVER, Hccl::NicType::DEVICE_NIC_TYPE);
    EXPECT_EQ(
        HcclResult::HCCL_E_INTERNAL,
        rankInfoDetect.SetupRankInfoDetectService(ErrContextPub{}, socket, 0, 0, "test", {}));
}

TEST_F(RankInfoDetectTest, Ut_SetupRankInfoDetectService_When_Setup_Fail_Expect_E_INTERNAL)
{
    // when
    MOCKER_CPP(&RankInfoDetectService::Setup)
        .stubs()
        .with(mockcpp::any())
        .will(returnValue(HcclResult::HCCL_E_INTERNAL));

    // check
    RankInfoDetect rankInfoDetect;
    HcclRootHandleV2 rootHandle;
    u32 listenPort = 50;
    std::shared_ptr<Socket> socket = std::make_shared<Socket>(
        socketHandle, localIp, listenPort, remoteIp, tag, SocketRole::SERVER, Hccl::NicType::DEVICE_NIC_TYPE);

    EXPECT_EQ(
        HcclResult::HCCL_E_INTERNAL,
        rankInfoDetect.SetupRankInfoDetectService(ErrContextPub{}, socket, 0, 0, "test", {}));
    u32 actualStatus = 0;
    EXPECT_TRUE(RankInfoDetectService::TryGetServerStatus(listenPort, actualStatus));
    EXPECT_EQ(actualStatus, RANKINFO_DETECT_SERVER_STATUS_ERROR);
}

TEST_F(RankInfoDetectTest, Ut_DecideListenPort_When_NoConfig_Expect_INVALID_PORT)
{
    // check
    RankInfoDetect rankInfoDetect;
    EXPECT_EQ(RankInfoUtils::DecideListenPort(rankInfoDetect.devPhyId_, 0), Hccl::HCCL_INVALID_PORT);
}

TEST_F(RankInfoDetectTest, Ut_ServerInit_When_AutoPort_Expect_Right)
{
    MOCKER_CPP(&Socket::Listen, bool(Socket::*)(u32 & port))
        .stubs()
        .with(mockcpp::any())
        .will(returnValue(false)) // 第1次调用: 60016 端口失败
        .then(returnValue(true)); // 第2次调用: 60017 端口成功

    // Mock Socket::GetListenPort 返回实际监听端口
    MOCKER_CPP(&Socket::GetListenPort).stubs().will(returnValue(static_cast<u32>(60017)));

    RankInfoDetect rankInfoDetect;
    u32 listenPort = RankInfoUtils::DecideListenPort(rankInfoDetect.devPhyId_, 0);

    EXPECT_EQ(listenPort, Hccl::HCCL_INVALID_PORT);

    rankInfoDetect.hostPort_ = listenPort;
    shared_ptr<Socket> serverSocket;
    EXPECT_EQ(rankInfoDetect.ServerInit(serverSocket), HCCL_SUCCESS);

    EXPECT_TRUE(serverSocket != nullptr);
    EXPECT_EQ(rankInfoDetect.hostPort_, 60017);

    // 释放单例中本用例抢占的端口，避免重复/乱序执行时复用旧状态
    EXPECT_NO_THROW(PreemptPortManager::GetInstance(rankInfoDetect.devLogicId_).Release(serverSocket));
}

TEST_F(RankInfoDetectTest, Ut_ServerInit_When_AllDefaultPortsOccupied_Expect_E_PARA)
{
    MOCKER_CPP(&Socket::Listen, bool(Socket::*)(u32 & port)).stubs().with(mockcpp::any()).will(returnValue(false));

    RankInfoDetect rankInfoDetect;
    u32 listenPort = RankInfoUtils::DecideListenPort(rankInfoDetect.devPhyId_, 0);
    EXPECT_EQ(listenPort, Hccl::HCCL_INVALID_PORT);
    rankInfoDetect.hostPort_ = listenPort;
    shared_ptr<Socket> serverSocket;
    EXPECT_EQ(rankInfoDetect.ServerInit(serverSocket), HCCL_E_PARA);
}

TEST_F(RankInfoDetectTest, Ut_DecideListenPort_When_Config_PORT_RANGE_Expect_Right)
{
    // when
    EnvHostNicConfig envConfig;
    EnvHostNicConfig& fakeEnvConfig = envConfig;
    std::vector<SocketPortRange> range;
    range.push_back(SocketPortRange{50000, 50001});
    fakeEnvConfig.hcclHostSocketPortRange = CfgField<std::vector<SocketPortRange>>{
        "HCCL_HOST_SOCKET_PORT_RANGE", range, [](const std::string& s) -> std::vector<SocketPortRange> {
            return CastSocketPortRange(s, "HCCL_HOST_SOCKET_PORT_RANGE");
        }};
    fakeEnvConfig.hcclHostSocketPortRange.isParsed = true;
    MOCKER_CPP(&Hccl::EnvConfig::GetHostNicConfig).stubs().will(returnValue(fakeEnvConfig));

    // check
    RankInfoDetect rankInfoDetect;
    EXPECT_EQ(RankInfoUtils::DecideListenPort(rankInfoDetect.devPhyId_, 0), Hccl::HCCL_INVALID_PORT);
}

TEST_F(RankInfoDetectTest, Ut_DecideListenPort_When_Config_PORT_BASE_Expect_Right)
{
    // when
    EnvHostNicConfig envConfig;
    EnvHostNicConfig& fakeEnvConfig = envConfig;
    fakeEnvConfig.hcclIfBasePort = CfgField<u32>{"HCCL_IF_BASE_PORT", 40000, Str2T<u32>};
    fakeEnvConfig.hcclIfBasePort.isParsed = true;
    fakeEnvConfig.hcclHostSocketPortRange.isParsed = true;
    MOCKER_CPP(&Hccl::EnvConfig::GetHostNicConfig).stubs().will(returnValue(fakeEnvConfig));

    // check
    RankInfoDetect rankInfoDetect;
    EXPECT_EQ(RankInfoUtils::DecideListenPort(rankInfoDetect.devPhyId_, 0), 40000);
}

// 验证使用HCCL_IF_BASE_PORT指定端口起始分配值时，算出的控制面监听端口为65535可以正常返回
TEST_F(RankInfoDetectTest, Ut_DecideListenPort_When_PortEqualsMaxValid_Expect_ReturnPort)
{
    MockFixedPortBasePort(65504);
    EXPECT_EQ(RankInfoUtils::DecideListenPort(15, HOST_CONTROL_PORT_OFFSET), 65535);
}

// 验证使用HCCL_IF_BASE_PORT指定端口起始分配值时，算出的控制面监听端口超过65535会报参数错误
TEST_F(RankInfoDetectTest, Ut_DecideListenPort_When_PortExceedsMax_Expect_Throw)
{
    MockFixedPortBasePort(65520);
    EXPECT_THROW(RankInfoUtils::DecideListenPort(0, HOST_CONTROL_PORT_OFFSET), Hccl::InvalidParamsException);
    EXPECT_THROW(RankInfoUtils::DecideListenPort(1, HOST_CONTROL_PORT_OFFSET), Hccl::InvalidParamsException);
}

// 验证使用HCCL_IF_BASE_PORT指定端口起始分配值时，控制面监听端口超过65535会导致通信域初始化返回参数错误
TEST_F(RankInfoDetectTest, Ut_SetupServer_When_PortExceedsMax_Expect_EPara)
{
    MockFixedPortBasePort(65520);
    MOCKER(GetBootstrapIp).stubs().with(mockcpp::any()).will(returnValue(IpAddress("127.0.0.1")));

    RankInfoDetect rankInfoDetect;
    HcclRootHandleV2 rootHandle{};
    EXPECT_EQ(rankInfoDetect.SetupServer(rootHandle), HcclResult::HCCL_E_PARA);
}

// 验证释放监听资源时算出的端口非法，不会向外抛出异常
TEST_F(RankInfoDetectTest, Ut_ReleaseListenSocketResources_When_PortExceedsMax_Expect_NoThrow)
{
    MockFixedPortBasePort(65520);
    IpAddress hostIp("127.0.0.1");
    shared_ptr<Socket> listenSocket = make_shared<Socket>(
        nullptr, hostIp, 65536, hostIp, "server", SocketRole::SERVER, Hccl::NicType::HOST_NIC_TYPE);

    EXPECT_NO_THROW(RankInfoUtils::ReleaseListenSocketResources(0, 0, listenSocket, hostIp, HOST_CONTROL_PORT_OFFSET));
}

// 验证使用HCCL_IF_BASE_PORT指定端口起始分配值时，SetupServer分配的控制面端口正确，且后续步骤失败时会释放已创建的监听资源
TEST_F(RankInfoDetectTest, Ut_SetupServer_When_Config_PORT_BASE_Expect_HostPortIsBasePlusControlOffset)
{
    MockFixedPortBasePort(40000);
    MOCKER(GetBootstrapIp).stubs().with(mockcpp::any()).will(returnValue(IpAddress("127.0.0.1")));
    MOCKER_CPP(&RankInfoDetect::ServerInit).stubs().with(mockcpp::any()).will(invoke(StubServerInit));
    MOCKER_CPP(&RankInfoDetect::GetRootHandle).stubs().with(mockcpp::any()).will(returnValue(HcclResult::HCCL_SUCCESS));
    MOCKER_CPP(&RankInfoDetect::GetHandleAndAddHostSocketWhitelist).stubs().with().will(returnValue(HCCL_E_INTERNAL));
    MOCKER_CPP(&RankInfoUtils::ReleaseListenSocketResources)
        .expects(once())
        .with(mockcpp::any(), mockcpp::any(), mockcpp::any(), mockcpp::any(), eq(HOST_CONTROL_PORT_OFFSET));

    RankInfoDetect rankInfoDetect;
    rankInfoDetect.devPhyId_ = 3;
    HcclRootHandleV2 rootHandle{};
    EXPECT_EQ(rankInfoDetect.SetupServer(rootHandle), HcclResult::HCCL_E_INTERNAL);
    EXPECT_EQ(rankInfoDetect.hostPort_, 40019);
}

TEST_F(RankInfoDetectTest, Ut_GetRootHandle_When_Input_Expect_NO_THROW)
{
    // check
    RankInfoDetect rankInfoDetect;
    HcclRootHandleV2 rootHandle;
    EXPECT_EQ(rankInfoDetect.GetRootHandle(rootHandle), HcclResult::HCCL_SUCCESS);
}

TEST_F(RankInfoDetectTest, Ut_WaitComplete_When_Input_Expect_Right)
{
    // when
    RankInfoDetectService::SetServerStatus(5000, RANKINFO_DETECT_SERVER_STATUS_ERROR);
    RankInfoDetectService::SetServerStatus(6000, RANKINFO_DETECT_SERVER_STATUS_IDLE);
    RankInfoDetectService::SetServerStatus(4000, RANKINFO_DETECT_SERVER_STATUS_RUNNING);

    // check
    RankInfoDetect rankInfoDetect;
    HcclRootHandleV2 rootHandle;
    EXPECT_EQ(rankInfoDetect.WaitComplete(5000, RANKINFO_DETECT_SERVER_STATUS_IDLE), HcclResult::HCCL_E_INTERNAL);
    EXPECT_EQ(rankInfoDetect.WaitComplete(6000, RANKINFO_DETECT_SERVER_STATUS_IDLE), HcclResult::HCCL_SUCCESS);

    // when
    EnvSocketConfig envConfig;
    EnvSocketConfig& fakeEnvConfig = envConfig;
    fakeEnvConfig.linkTimeOut = CfgField<s32>{"HCCL_CONNECT_TIMEOUT", s32(0.1), Str2T<s32>};
    fakeEnvConfig.linkTimeOut.isParsed = true;
    MOCKER_CPP(&Hccl::EnvConfig::GetSocketConfig).stubs().will(returnValue(fakeEnvConfig));

    // check
    EXPECT_EQ(rankInfoDetect.WaitComplete(4000, RANKINFO_DETECT_SERVER_STATUS_IDLE), HcclResult::HCCL_E_TIMEOUT);
}

/**
 * 看护 GetDevPhyId() 和 IsRoot() 可正确返回，供 DetectRankTableImpl 判断是否复用 root server 对象。
 * 单进程多卡场景下：root(dev0) 注册 server 对象后，non-root(dev1) 的 Lookup 虽命中该对象，
 * 但 GetDevPhyId() 不匹配，必须新建本地对象，否则并行竞争 + devPhyId 错误导致 RA 层 socket_handle NULL。
 */
TEST_F(RankInfoDetectTest, Ut_GetDevPhyId_Expect_ReturnDeviceId)
{
    auto detect = std::make_shared<RankInfoDetect>();
    detect->devPhyId_ = 5;
    EXPECT_EQ(detect->GetDevPhyId(), 5);
    // 未 SetupServer，rankInfoDetectService_ 为空，IsRoot 为 false
    EXPECT_FALSE(detect->IsRoot());
}

TEST_F(RankInfoDetectTest, Ut_StopPersistentServer_When_FlagFalseButResourcesPresent_Expect_ShutdownAndJoin)
{
    RankInfoDetect rankInfoDetect;
    auto serverSocket = std::make_shared<Socket>(
        socketHandle, localIp, 0, remoteIp, tag, SocketRole::SERVER, Hccl::NicType::DEVICE_NIC_TYPE);
    auto service = std::make_shared<RankInfoDetectService>(0, serverSocket, tag, std::vector<RaSocketWhitelist>{});
    // 避免测试结束时对真实 socket 做 TearDown，仅验证 StopPersistentServer 的资源处理分支。
    service->serverSocket_ = nullptr;

    MOCKER_CPP(&RankInfoDetectService::Shutdown).expects(once()).will(returnValue(HCCL_SUCCESS));
    rankInfoDetect.rankInfoDetectService_ = service;
    rankInfoDetect.persistentStarted_ = false;
    rankInfoDetect.serviceThread_ = std::thread([] {});

    EXPECT_EQ(rankInfoDetect.StopPersistentServer(), HCCL_SUCCESS);
    EXPECT_EQ(rankInfoDetect.rankInfoDetectService_, nullptr);
    EXPECT_FALSE(rankInfoDetect.serviceThread_.joinable());
    EXPECT_FALSE(rankInfoDetect.persistentStarted_);
}

TEST_F(RankInfoDetectTest, Ut_StopPersistentServer_When_ForkedChild_Expect_SkipJoin)
{
    RankInfoDetect rankInfoDetect;
    std::promise<void> release;
    std::future<void> released = release.get_future();
    // 模拟父进程里已拉起的 service 线程：一直等到 release 被通知才退出，join 会卡住
    rankInfoDetect.serviceThread_ = std::thread([released = std::move(released)]() {
        released.wait();
    });

    const bool oldFlag = RankInfoDetect::forkedChild_.load();
    RankInfoDetect::forkedChild_.store(true);

    // 子进程里线程不存在，join 永远等不到，正确行为是立刻返回
    std::promise<HcclResult> result;
    std::future<HcclResult> resultFuture = result.get_future();
    std::thread caller([&]() {
        result.set_value(rankInfoDetect.StopPersistentServer());
    });
    const bool returned = resultFuture.wait_for(std::chrono::seconds(5)) == std::future_status::ready;

    release.set_value(); // 放行模拟线程，回归成 join 时也不会挂死
    caller.join();
    RankInfoDetect::forkedChild_.store(oldFlag);

    EXPECT_TRUE(returned);
    if (returned) {
        EXPECT_EQ(resultFuture.get(), HCCL_SUCCESS);
    }
    EXPECT_FALSE(rankInfoDetect.serviceThread_.joinable());
}

TEST_F(RankInfoDetectTest, Ut_TriggerGrowCollect_When_ForkedChild_Expect_SkipJoin)
{
    RankInfoDetect rankInfoDetect;
    auto serverSocket = std::make_shared<Socket>(
        socketHandle, localIp, 0, remoteIp, tag, SocketRole::SERVER, Hccl::NicType::DEVICE_NIC_TYPE);
    auto service = std::make_shared<RankInfoDetectService>(0, serverSocket, tag, std::vector<RaSocketWhitelist>{});
    // lazy 模式：旧线程已退出；serverSocket 置空，让函数在 join 之后提前返回
    service->serverSocket_ = nullptr;
    service->MarkThreadExited();
    rankInfoDetect.rankInfoDetectService_ = service;
    rankInfoDetect.serviceThread_ = std::thread([] {});
    MOCKER_CPP(&RankInfoDetectService::Shutdown).stubs().will(returnValue(HCCL_SUCCESS));

    const bool oldFlag = RankInfoDetect::forkedChild_.load();
    RankInfoDetect::forkedChild_.store(true);

    RankTableInfo mergedRankTable;
    EXPECT_EQ(rankInfoDetect.TriggerGrowCollect(2U, mergedRankTable), HCCL_E_PTR);
    EXPECT_FALSE(rankInfoDetect.serviceThread_.joinable());

    RankInfoDetect::forkedChild_.store(oldFlag);
}

TEST_F(RankInfoDetectTest, Ut_PruneRankState_When_RankRemoved_Expect_DetectAndServicePruned)
{
    RankInfoDetect rankInfoDetect;
    rankInfoDetect.rankTable_.rankCount = 3;
    for (u32 rankId : {0U, 1U, 2U}) {
        hccl::NewRankInfo rankInfo{};
        rankInfo.rankId = rankId;
        rankInfoDetect.rankTable_.ranks.push_back(rankInfo);
    }

    auto service = CreatePruneTestService();
    service->connSockets_["0000000000000000"] = nullptr;
    service->connSockets_["0000000000000001"] = nullptr;
    service->connSockets_["0000000000000002"] = nullptr;
    service->netLayerCheckInfos_[0] = NetLayerCheckInfo{};
    service->netLayerCheckInfos_[2] = NetLayerCheckInfo{};
    service->rankTable_.rankCount = 3;
    for (u32 rankId : {0U, 1U, 2U}) {
        hccl::NewRankInfo rankInfo{};
        rankInfo.rankId = rankId;
        service->rankTable_.ranks.push_back(rankInfo);
    }

    rankInfoDetect.rankInfoDetectService_ = service;
    rankInfoDetect.shutdownDone_ = true;
    const std::unordered_map<u32, u32> rankIdRemap{{0U, 0U}, {2U, 1U}};
    EXPECT_EQ(rankInfoDetect.PruneRankState(rankIdRemap), HCCL_SUCCESS);

    ASSERT_EQ(rankInfoDetect.rankTable_.ranks.size(), 2U);
    EXPECT_EQ(rankInfoDetect.rankTable_.ranks[0].rankId, 0U);
    EXPECT_EQ(rankInfoDetect.rankTable_.ranks[1].rankId, 1U);
    EXPECT_EQ(rankInfoDetect.rankTable_.rankCount, 2U);

    EXPECT_EQ(service->connSockets_.size(), 2U);
    EXPECT_EQ(service->connSockets_.count("0000000000000000"), 1U);
    EXPECT_EQ(service->connSockets_.count("0000000000000001"), 1U);
    EXPECT_EQ(service->connSockets_.count("0000000000000002"), 0U);
    EXPECT_EQ(service->netLayerCheckInfos_.count(0U), 1U);
    EXPECT_EQ(service->netLayerCheckInfos_.count(1U), 1U);
    EXPECT_EQ(service->netLayerCheckInfos_.count(2U), 0U);
    ASSERT_EQ(service->rankTable_.ranks.size(), 2U);
    EXPECT_EQ(service->rankTable_.ranks[0].rankId, 0U);
    EXPECT_EQ(service->rankTable_.ranks[1].rankId, 1U);
    EXPECT_EQ(service->rankTable_.rankCount, 2U);
}

TEST_F(RankInfoDetectTest, Ut_PruneRankState_When_RemovedSetEmpty_Expect_EarlyReturnWithoutServiceCall)
{
    RankInfoDetect rankInfoDetect;
    rankInfoDetect.rankTable_.rankCount = 2;
    for (u32 rankId : {0U, 1U}) {
        hccl::NewRankInfo rankInfo{};
        rankInfo.rankId = rankId;
        rankInfoDetect.rankTable_.ranks.push_back(rankInfo);
    }

    auto service = CreatePruneTestService();
    service->connSockets_["0000000000000001"] = nullptr;
    service->rankTable_.rankCount = 2;
    for (u32 rankId : {0U, 1U}) {
        hccl::NewRankInfo rankInfo{};
        rankInfo.rankId = rankId;
        service->rankTable_.ranks.push_back(rankInfo);
    }
    rankInfoDetect.rankInfoDetectService_ = service;
    rankInfoDetect.shutdownDone_ = true;

    MOCKER_CPP(&RankInfoDetectService::PruneRankState).expects(never());
    EXPECT_EQ(rankInfoDetect.PruneRankState(std::unordered_map<u32, u32>{}), HCCL_SUCCESS);

    ASSERT_EQ(rankInfoDetect.rankTable_.ranks.size(), 2U);
    EXPECT_EQ(rankInfoDetect.rankTable_.rankCount, 2U);
    EXPECT_EQ(service->connSockets_.size(), 1U);
    EXPECT_EQ(service->connSockets_.count("0000000000000001"), 1U);
    ASSERT_EQ(service->rankTable_.ranks.size(), 2U);
    EXPECT_EQ(service->rankTable_.rankCount, 2U);
}

TEST_F(RankInfoDetectTest, Ut_PruneRankState_When_ServiceNull_Expect_OnlyDetectRankTablePruned)
{
    RankInfoDetect rankInfoDetect;
    rankInfoDetect.shutdownDone_ = true;
    rankInfoDetect.rankTable_.rankCount = 3;
    for (u32 rankId : {0U, 1U, 2U}) {
        hccl::NewRankInfo rankInfo{};
        rankInfo.rankId = rankId;
        rankInfoDetect.rankTable_.ranks.push_back(rankInfo);
    }

    const std::unordered_map<u32, u32> rankIdRemap{{0U, 0U}, {2U, 1U}};
    EXPECT_EQ(rankInfoDetect.PruneRankState(rankIdRemap), HCCL_SUCCESS);

    ASSERT_EQ(rankInfoDetect.rankTable_.ranks.size(), 2U);
    EXPECT_EQ(rankInfoDetect.rankTable_.ranks[0].rankId, 0U);
    EXPECT_EQ(rankInfoDetect.rankTable_.ranks[1].rankId, 1U);
    EXPECT_EQ(rankInfoDetect.rankTable_.rankCount, 2U);
}

// 全局注册表已移除，detect 现通过 bridge move 给通信域，不再有 Register/Lookup/LookupAndTake API。
// Ut_Lookup_DevPhyIdMismatch_Expect_CreateNew_MultiThread 已废弃并删除。
