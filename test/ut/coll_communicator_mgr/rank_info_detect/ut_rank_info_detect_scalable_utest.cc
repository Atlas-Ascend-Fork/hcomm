/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <atomic>
#include <chrono>
#include <mutex>
#include <thread>

#include "gtest/gtest.h"
#include "mockcpp/mokc.h"
#include "types.h"

#define private public
#define protected public
#include "rank_info_detect_scalable.h"
#include "rank_info_detect_service.h"
#undef protected
#undef private

#include "root_handle_v2.h"
#include "whitelist.h"
#include "base_config_legacy.h"
#include "host_socket_handle_manager.h"
#include "hccp_peer_manager.h"
#include "orion_adapter_rts.h"
#include "acl/acl_rt.h"
#include "bootstrap_ip.h"
#include "env_config/env_config_v2.h"
#include "rank_info_utils.h"

using namespace Hccl;

namespace {
// 构造最小 ScalableServerInfo（nRoot/rootIndex/groupSize 供调度与完成判定使用）。
ScalableServerInfo MakeServerInfo(u32 nRoot, u32 rootIndex, u32 groupSize)
{
    ScalableServerInfo info{};
    info.nRoot = nRoot;
    info.rootIndex = rootIndex;
    info.groupSize = groupSize;
    info.meshIdentifier = "test_comm_identifier";
    info.meshInfos.resize(nRoot);
    return info;
}

std::vector<RaSocketWhitelist> capturedMeshWlist;
void CaptureMeshWlist(SocketHandle socketHandle, std::vector<RaSocketWhitelist>& wlists)
{
    (void)socketHandle;
    capturedMeshWlist = wlists;
}

void FillMeshHostWhiteList(Whitelist* whitelist, std::vector<IpAddress>& whiteList)
{
    (void)whitelist;
    whiteList = {IpAddress("127.0.0.1")};
}

void FillScalableRootInfo(HcclRootInfo& rootInfo, const char* identifier, u32 listenPort, u32 meshPort)
{
    HcclScalableRootHandleV2 handle{};
    (void)strncpy_s(handle.rootHandle.identifier, sizeof(handle.rootHandle.identifier), identifier, strlen(identifier));
    (void)strncpy_s(handle.rootHandle.ip, sizeof(handle.rootHandle.ip), "127.0.0.1", strlen("127.0.0.1"));
    handle.rootHandle.listenPort = listenPort;
    handle.meshPort = meshPort;
    (void)memcpy_s(rootInfo.internal, HCCL_ROOT_INFO_BYTES, &handle, sizeof(handle));
}

void MockServerListenCommon()
{
    MOCKER(GetBootstrapIp).stubs().with(mockcpp::any()).will(returnValue(IpAddress("127.0.0.1")));
    MOCKER_CPP(&HostSocketHandleManager::Create).stubs().will(returnValue(reinterpret_cast<SocketHandle>(0x1)));
}

void MockFixedPortBasePort(u32 basePort)
{
    static EnvHostNicConfig fakeEnvConfig;
    fakeEnvConfig.hcclIfBasePort = CfgField<u32>{"HCCL_IF_BASE_PORT", basePort, Str2T<u32>};
    fakeEnvConfig.hcclIfBasePort.isParsed = true;
    fakeEnvConfig.hcclHostSocketPortRange.isParsed = true;
    fakeEnvConfig.whitelistDisable = CfgField<bool>{"HCCL_WHITELIST_DISABLE", true, CastBin2Bool};
    fakeEnvConfig.whitelistDisable.isParsed = true;
    MOCKER_CPP(&Hccl::EnvConfig::GetHostNicConfig).stubs().will(returnValue(fakeEnvConfig));
}

} // namespace

// 注入同步：server 线程阻塞等待，注入后唤醒并读到完整信息
TEST(RankInfoDetectScalableSyncTest, Ut_SetScalableServerInfo_When_InjectedBeforeServerRun_Expect_ThreadWoken)
{
    auto detect = std::make_shared<RankInfoDetectScalable>(0, 0, 0);
    ASSERT_NE(detect, nullptr);
    detect->scalableExchanger_ = std::make_unique<ScalableRankInfoExchanger>(0, 0);

    std::atomic<bool> woken{false};
    std::atomic<HcclResult> waitRet{HCCL_E_INTERNAL};
    std::thread waiter([&]() {
        waitRet.store(detect->WaitScalableInfoReady());
        woken.store(true);
    });

    // 确认等待方已阻塞（短睡眠让线程先进入等待）
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    EXPECT_FALSE(woken.load());

    const ScalableServerInfo info = MakeServerInfo(4, 1, 5);
    EXPECT_EQ(detect->SetScalableServerInfo(info), HCCL_SUCCESS);

    waiter.join();
    EXPECT_TRUE(woken.load());
    EXPECT_EQ(waitRet.load(), HCCL_SUCCESS);
    // 注入信息可完整读回
    EXPECT_EQ(detect->scalableInfo_.nRoot, 4U);
    EXPECT_EQ(detect->scalableInfo_.rootIndex, 1U);
    EXPECT_EQ(detect->scalableInfo_.groupSize, 5U);
    EXPECT_EQ(detect->scalableInfo_.meshInfos.size(), 4U);
}

// 注入后二次等待立即成功（不触发超时分支）
TEST(RankInfoDetectScalableSyncTest, Ut_SetScalableServerInfo_When_SecondWaitAfterInject_Expect_ImmediateSuccess)
{
    auto detect = std::make_shared<RankInfoDetectScalable>(0, 0, 0);
    detect->scalableExchanger_ = std::make_unique<ScalableRankInfoExchanger>(0, 0);
    const ScalableServerInfo info = MakeServerInfo(2, 0, 2);
    EXPECT_EQ(detect->SetScalableServerInfo(info), HCCL_SUCCESS);
    // 已注入状态下的二次等待立即成功（谓词短路，不依赖超时）
    auto start = std::chrono::steady_clock::now();
    EXPECT_EQ(detect->WaitScalableInfoReady(), HCCL_SUCCESS);
    auto elapsed = std::chrono::steady_clock::now() - start;
    EXPECT_LT(std::chrono::duration_cast<std::chrono::milliseconds>(elapsed).count(), 2000);
}

TEST(RankInfoDetectScalableTest, Ut_SetScalableServerInfo_When_DuplicateInjection_Expect_EInternal)
{
    RankInfoDetectScalable detect(0, 0, 0);
    detect.scalableExchanger_ = std::make_unique<ScalableRankInfoExchanger>(0, 0);
    ASSERT_EQ(detect.SetScalableServerInfo(MakeServerInfo(2, 0, 1)), HCCL_SUCCESS);
    EXPECT_EQ(detect.SetScalableServerInfo(MakeServerInfo(2, 1, 1)), HCCL_E_INTERNAL);
}

class RankInfoDetectScalableProviderTest : public testing::Test {
protected:
    void TearDown() override { GlobalMockObject::verify(); }
};

// provider 侧契约：meshIdentifier 必须取 rootInfoList[0]，不能取本 root 自己的 identifier。
TEST_F(
    RankInfoDetectScalableProviderTest,
    Ut_DetectRankTableScalable_When_Root0IdentifierValid_Expect_MeshIdentifierFromRoot0)
{
    const RootInfoDetectBridge* bridge = GetRootInfoDetectBridgeScalable();
    ASSERT_NE(bridge, nullptr);
    MOCKER_CPP(&RankInfoDetectScalable::AddMeshSocketWhiteList).stubs().will(returnValue(HCCL_SUCCESS));

    MOCKER(HrtGetDevice).stubs().with(outBound(0)).will(returnValue(HCCL_SUCCESS));
    int32_t logicDevId = 0;
    MOCKER(aclrtGetLogicDevIdByUserDevId)
        .stubs()
        .with(mockcpp::any(), outBoundP(&logicDevId))
        .will(returnValue(ACL_SUCCESS));
    MOCKER(HrtGetDeviceCount).stubs().with(outBound(u32(8))).will(returnValue(HCCL_SUCCESS));
    int32_t phyDevId = 0;
    MOCKER(aclrtGetPhyDevIdByUserDevId)
        .stubs()
        .with(mockcpp::any(), outBoundP(&phyDevId))
        .will(returnValue(ACL_SUCCESS));
    MOCKER_CPP(&RankInfoDetect::SetupAgent).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&RankInfoDetect::WaitComplete).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HccpPeerManager::DeInit).stubs();

    HcclRootInfo rootInfoList[2]{};
    FillScalableRootInfo(rootInfoList[0], "mesh_domain_root_0", 60000, 60032);
    FillScalableRootInfo(rootInfoList[1], "mesh_domain_root_1", 60001, 60033);

    auto server = std::make_shared<RankInfoDetectScalable>(0, 0, 0);
    server->scalableExchanger_ = std::make_unique<ScalableRankInfoExchanger>(0, 0);
    {
        std::lock_guard<std::mutex> lock(GetScalableDetectRegistryMutex());
        GetScalableDetectRegistry().EmplaceAndUpdate(
            "mesh_domain_root_1", [&server](std::shared_ptr<RankInfoDetectScalable>& slot) {
                slot = server;
            });
    }

    RankTableInfo table{};
    RootInfoDetectBridge::DetectContext context;
    EXPECT_EQ(bridge->detectRankTableScalable(2, 2, rootInfoList, 1, table, context), HCCL_SUCCESS);
    EXPECT_EQ(server->scalableInfo_.meshIdentifier, "mesh_domain_root_0");
    EXPECT_NE(server->scalableInfo_.meshIdentifier, "mesh_domain_root_1");

    std::lock_guard<std::mutex> lock(GetScalableDetectRegistryMutex());
    GetScalableDetectRegistry().Erase("mesh_domain_root_1");
}

// rootInfoList[0] 的 identifier 为空时，provider 必须在注入阶段返回 HCCL_E_PARA。
TEST_F(RankInfoDetectScalableProviderTest, Ut_DetectRankTableScalable_When_Root0IdentifierEmpty_Expect_EPara)
{
    const RootInfoDetectBridge* bridge = GetRootInfoDetectBridgeScalable();
    ASSERT_NE(bridge, nullptr);
    MOCKER_CPP(&RankInfoDetectScalable::AddMeshSocketWhiteList).stubs().will(returnValue(HCCL_SUCCESS));

    MOCKER(HrtGetDevice).stubs().with(outBound(0)).will(returnValue(HCCL_SUCCESS));
    MOCKER(HrtGetDeviceCount).stubs().with(outBound(u32(8))).will(returnValue(HCCL_SUCCESS));
    int32_t phyDevId = 0;
    MOCKER(aclrtGetPhyDevIdByUserDevId)
        .stubs()
        .with(mockcpp::any(), outBoundP(&phyDevId))
        .will(returnValue(ACL_SUCCESS));

    HcclRootInfo rootInfoList[2]{};
    FillScalableRootInfo(rootInfoList[0], "", 60000, 60032);
    FillScalableRootInfo(rootInfoList[1], "mesh_domain_root_1", 60001, 60033);

    auto server = std::make_shared<RankInfoDetectScalable>(0, 0, 0);
    server->scalableExchanger_ = std::make_unique<ScalableRankInfoExchanger>(0, 0);
    {
        std::lock_guard<std::mutex> lock(GetScalableDetectRegistryMutex());
        GetScalableDetectRegistry().EmplaceAndUpdate(
            "mesh_domain_root_1", [&server](std::shared_ptr<RankInfoDetectScalable>& slot) {
                slot = server;
            });
    }

    RankTableInfo table{};
    RootInfoDetectBridge::DetectContext context;
    EXPECT_EQ(bridge->detectRankTableScalable(2, 2, rootInfoList, 1, table, context), HCCL_E_PARA);

    std::lock_guard<std::mutex> lock(GetScalableDetectRegistryMutex());
    GetScalableDetectRegistry().Erase("mesh_domain_root_1");
}

// 验证多root场景使用HCCL_IF_BASE_PORT指定端口起始分配值时，root节点的监听端口为“起始端口 + 设备号 + 16”
TEST_F(
    RankInfoDetectScalableProviderTest,
    Ut_SetupServerListen_When_Config_PORT_BASE_Expect_HostPortIsBasePlusControlOffset)
{
    MockFixedPortBasePort(40000);
    MockServerListenCommon();
    MOCKER_CPP(&RankInfoUtils::ListenOrPreempt).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&Socket::GetListenPort).stubs().will(returnValue(static_cast<u32>(1)));

    RankInfoDetectScalable detect(0, 0, 3);
    IpAddress hostIp;
    u32 hostPort = HCCL_INVALID_PORT;
    EXPECT_EQ(detect.SetupServerListen(hostIp, hostPort), HCCL_SUCCESS);
    EXPECT_EQ(hostPort, 40019);
    EXPECT_TRUE(detect.serverListenSocket_ != nullptr);
}

// 验证多root场景下root节点建立监听失败时，释放已创建的监听资源并返回错误码
TEST_F(RankInfoDetectScalableProviderTest, Ut_SetupServerListen_When_ListenOrPreemptFails_Expect_ReleaseAndReturnCode)
{
    MockFixedPortBasePort(40000);
    MockServerListenCommon();
    MOCKER_CPP(&RankInfoUtils::ListenOrPreempt).stubs().will(returnValue(HCCL_E_PARA));
    MOCKER_CPP(&RankInfoUtils::ReleaseListenSocketResources)
        .expects(once())
        .with(mockcpp::any(), mockcpp::any(), mockcpp::any(), mockcpp::any(), eq(HOST_CONTROL_PORT_OFFSET));

    RankInfoDetectScalable detect(0, 0, 0);
    IpAddress hostIp;
    u32 hostPort = HCCL_INVALID_PORT;
    EXPECT_EQ(detect.SetupServerListen(hostIp, hostPort), HCCL_E_PARA);
    EXPECT_TRUE(detect.serverListenSocket_ == nullptr);
}

// 验证多root场景下root节点监听后得到的端口无效时，释放已创建的监听资源并返回HCCL_E_INTERNAL
TEST_F(RankInfoDetectScalableProviderTest, Ut_SetupServerListen_When_ListenPortIsZero_Expect_EInternal)
{
    MockFixedPortBasePort(40000);
    MockServerListenCommon();
    MOCKER_CPP(&RankInfoUtils::ListenOrPreempt).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&Socket::GetListenPort).stubs().will(returnValue(static_cast<u32>(0)));
    MOCKER_CPP(&RankInfoUtils::ReleaseListenSocketResources)
        .expects(once())
        .with(mockcpp::any(), mockcpp::any(), mockcpp::any(), mockcpp::any(), eq(HOST_CONTROL_PORT_OFFSET));

    RankInfoDetectScalable detect(0, 0, 0);
    IpAddress hostIp;
    u32 hostPort = HCCL_INVALID_PORT;
    EXPECT_EQ(detect.SetupServerListen(hostIp, hostPort), HCCL_E_INTERNAL);
    EXPECT_TRUE(detect.serverListenSocket_ == nullptr);
}

// 验证多root场景下root节点的监听socket处于监听状态时，ReleaseServerResources会释放其监听资源
TEST_F(RankInfoDetectScalableProviderTest, Ut_ReleaseServerResources_When_ServerSocketListening_Expect_ReleaseCalled)
{
    MOCKER_CPP(&RankInfoUtils::ReleaseListenSocketResources)
        .expects(once())
        .with(mockcpp::any(), mockcpp::any(), mockcpp::any(), mockcpp::any(), eq(HOST_CONTROL_PORT_OFFSET));

    RankInfoDetectScalable detect(0, 0, 0);
    detect.serverListenSocket_ = std::make_shared<Socket>(
        nullptr, IpAddress("127.0.0.1"), 40016, IpAddress("127.0.0.1"), "server", SocketRole::SERVER,
        NicType::HOST_NIC_TYPE);
    detect.serverListenSocket_->Listen();
    detect.ReleaseServerResources();
    EXPECT_TRUE(detect.serverListenSocket_ == nullptr);
}

namespace {
HcclResult StubSetupScalableInvokeCallback(
    RankInfoDetectService*, u32 groupSize, const RankInfoDetectService::MeshMergeCallback& cb)
{
    RankTableInfo rankTable{};
    std::string failedList;
    return cb(rankTable, failedList, groupSize, std::chrono::steady_clock::now());
}

void StubScalableServerWorkerThrow(RankInfoDetectScalable*, ErrContextPub)
{
    throw std::runtime_error("ut_scalable_worker_err");
}

HcclResult StubSetupServerListenOk(RankInfoDetectScalable*, IpAddress& hostIp, u32& hostPort)
{
    hostIp = IpAddress("127.0.0.1");
    hostPort = 60123U;
    return HCCL_SUCCESS;
}

HcclResult StubMeshSetupListenOk(ScalableRankInfoExchanger*, const IpAddress&, u32& meshPort, u32)
{
    meshPort = 60124U;
    return HCCL_SUCCESS;
}
std::atomic<bool> g_scalableEraseCalled{false};
void StubEraseFromRegistryNotify(RankInfoDetectScalable*) { g_scalableEraseCalled.store(true); }
} // namespace

TEST_F(RankInfoDetectScalableProviderTest, Ut_ScalableServerWorker_When_ExchangerNull_Expect_OuterFuncNameLog)
{
    auto detect = std::make_shared<RankInfoDetectScalable>(0, 0, 0);
    detect->scalableInfo_ = MakeServerInfo(2U, 0U, 2U);
    detect->scalableInfoReady_ = true;
    detect->scalableExchanger_.reset();
    detect->rootHandle_.listenPort = 60200U;
    detect->serverListenSocket_ = std::make_shared<Socket>(
        nullptr, IpAddress("127.0.0.1"), 60200U, IpAddress("127.0.0.1"), "server", SocketRole::SERVER,
        NicType::HOST_NIC_TYPE, true);

    MOCKER(HrtSetDevice).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&RankInfoDetectService::SetupScalable).stubs().will(invoke(StubSetupScalableInvokeCallback));
    MOCKER_CPP(&RankInfoDetectScalable::EraseFromRegistry).stubs();
    MOCKER_CPP(&RankInfoDetectScalable::ReleaseMeshResources).stubs();
    MOCKER_CPP(&RankInfoDetectScalable::ReleaseServerResources).stubs();
    MOCKER_CPP(&RankInfoDetectScalable::ReleaseListenResources).stubs();

    testing::internal::CaptureStdout();
    detect->ScalableServerWorker(ErrContextPub{});
    std::string output = testing::internal::GetCapturedStdout();

    EXPECT_NE(output.find("[ScalableServerWorker]errNo["), std::string::npos);
    EXPECT_NE(output.find("ptr [scalableExchanger_] is nullptr"), std::string::npos);
    EXPECT_EQ(output.find("operator()"), std::string::npos);
}

TEST_F(RankInfoDetectScalableProviderTest, Ut_SetupScalableRoot_When_WorkerThrows_Expect_OuterFuncNameLog)
{
    auto detect = std::make_shared<RankInfoDetectScalable>(0, 0, 0);
    g_scalableEraseCalled.store(false);

    MOCKER_CPP(&HccpPeerManager::Init).stubs();
    MOCKER_CPP(&RankInfoDetectScalable::SetupServerListen).stubs().will(invoke(StubSetupServerListenOk));
    MOCKER_CPP(&RankInfoDetectScalable::AddServerSocketWhiteList).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&ScalableRankInfoExchanger::SetupListen).stubs().will(invoke(StubMeshSetupListenOk));
    MOCKER_CPP(&RankInfoDetectScalable::ScalableServerWorker).stubs().will(invoke(StubScalableServerWorkerThrow));
    MOCKER_CPP(&RankInfoDetectScalable::CleanupWorkerOnFailure).stubs();
    MOCKER_CPP(&RankInfoDetectScalable::EraseFromRegistry).stubs().will(invoke(StubEraseFromRegistryNotify));

    testing::internal::CaptureStdout();
    HcclScalableRootHandleV2 outHandle{};
    HcclResult ret = detect->SetupScalableRoot(outHandle);
    EXPECT_EQ(ret, HCCL_SUCCESS);

    for (int i = 0; i < 200 && !g_scalableEraseCalled.load(); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    EXPECT_TRUE(g_scalableEraseCalled.load());
    std::string output = testing::internal::GetCapturedStdout();

    EXPECT_NE(output.find("[SetupScalableRoot]Failed, exception caught:ut_scalable_worker_err"), std::string::npos);
    EXPECT_EQ(output.find("operator()"), std::string::npos);
    std::lock_guard<std::mutex> lock(GetScalableDetectRegistryMutex());
    GetScalableDetectRegistry().Erase(outHandle.rootHandle.identifier);
}
