/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gtest/gtest.h"
#include <mockcpp/mockcpp.hpp>

#define private public
#define protected public
#include "aicpu/aicpu_ts_hccs_channel.h"
#include "endpoint.h"
#include "channel_param.h"
#include "hccs_reged_mem_mgr.h"
#undef private
#undef protected

#include "hcomm_c_adpt.h" // HcommEndpointStartListen/HcommEndpointListenConfig（StartListen 收敛基类钉住用例）
#include "hccl_dispatcher_ctx.h" // 钉住 HCCS 通道不触碰 DispatcherCtx 登记接口
#include "notify_pool.h"         // TransportInit 用例需打桩 NotifyPool::Init 截断后续设备依赖
#include "global_net_dev_manager.h"
#include "adapter_rts_common.h"

using namespace hcomm;

namespace {
class StubAicpuTsHccsEndpoint : public AicpuTsHccsEndpoint {
public:
    explicit StubAicpuTsHccsEndpoint(const EndpointDesc& desc) : AicpuTsHccsEndpoint(desc) {}
    HcclResult Init(const HcommEndpointConfigData*) override { return HCCL_SUCCESS; }
};

// transport 只绑定 HcclDispatcherInit 出来的 dispatcher，不应再触碰 DispatcherCtx 登记表；
// 以下桩记录 ctx 接口是否被调用，用于钉住该约束
static HcclResult StubHcclDispatcherInitOk(DispatcherType /*type*/, s32 /*devicePhyId*/, HcclDispatcher* dispatcher)
{
    *dispatcher = reinterpret_cast<HcclDispatcher>(0x1);
    return HCCL_SUCCESS;
}

static bool g_dispatcherCtxTouched = false;

static bool StubFindDispatcherCtxMark(DispatcherCtxPtr* ctx, const char* /*commId*/)
{
    g_dispatcherCtxTouched = true;
    *ctx = nullptr;
    return false;
}

static HcclResult StubCreateDispatcherCtxMark(DispatcherCtxPtr* ctx, u32 /*devPhyId*/, const char* /*commId*/)
{
    g_dispatcherCtxTouched = true;
    *ctx = nullptr;
    return HCCL_SUCCESS;
}

static HcclResult StubDestroyDispatcherCtxMark(DispatcherCtxPtr /*ctx*/, const char* /*commId*/)
{
    g_dispatcherCtxTouched = true;
    return HCCL_SUCCESS;
}
} // namespace

class AicpuTsHccsChannelTest : public testing::Test {
protected:
    void TearDown() override { GlobalMockObject::verify(); }
};

static HcclResult StubGetTransportAttr(hccl::Transport* /*self*/, hccl::TransportAttr& attr)
{
    attr = hccl::TransportAttr{};
    return HCCL_SUCCESS;
}

TEST_F(AicpuTsHccsChannelTest, UT_BuildHcclChannelHccsRes_WhenQosConfigured_ExpectQosPropagated)
{
    EndpointDesc epDesc{};
    epDesc.protocol = COMM_PROTOCOL_HCCS;
    epDesc.loc.locType = ENDPOINT_LOC_TYPE_DEVICE;
    epDesc.loc.device.devPhyId = 3;
    StubAicpuTsHccsEndpoint stubEp(epDesc);
    stubEp.regedMemMgr_ = std::make_shared<HccsRegedMemMgr>(nullptr);

    HcommChannelDesc desc{};
    desc.qos = 42;
    desc.role = HCOMM_SOCKET_ROLE_CLIENT;
    desc.remoteEndpoint.protocol = COMM_PROTOCOL_HCCS;
    desc.remoteEndpoint.loc.locType = ENDPOINT_LOC_TYPE_DEVICE;
    desc.remoteEndpoint.loc.device.devPhyId = 4;

    AicpuTsHccsChannel ch(reinterpret_cast<EndpointHandle>(&stubEp), desc, COMM_ENGINE_RESERVED);
    ch.socketTag_ = "ut_test";
    ch.local_.isSocketServer = false;
    ch.local_.ep.protocol = COMM_PROTOCOL_HCCS;
    ch.local_.ep.loc.locType = ENDPOINT_LOC_TYPE_DEVICE;
    ch.local_.ep.loc.device.devPhyId = 3;
    ch.remote_.ep.protocol = COMM_PROTOCOL_HCCS;
    ch.remote_.ep.loc.locType = ENDPOINT_LOC_TYPE_DEVICE;
    ch.remote_.ep.loc.device.devPhyId = 4;
    ch.local_.epPtr = &stubEp;
    ch.transport_ = std::make_shared<hccl::Transport>();

    MOCKER_CPP(&hccl::Transport::GetNotifyNum).stubs().will(returnValue(8U));
    MOCKER_CPP(&hccl::Transport::GetTransportAttr).stubs().will(invoke(StubGetTransportAttr));
    MOCKER(hrtGetDeviceType).stubs().with(outBound(DevType::DEV_TYPE_950)).will(returnValue(HCCL_SUCCESS));
    MOCKER(hrtGetDeviceIndexByPhyId).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HccsRegedMemMgr::GetRemoteIpcRmaBufferEx).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HccsRegedMemMgr::GetLocalIpcRmaBufferEx).stubs().will(returnValue(HCCL_SUCCESS));

    HcclChannelHccsRes res;
    HcclResult ret = ch.BuildHcclChannelHccsRes(res);

    ASSERT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(res.channelP2p.qos, static_cast<u32>(desc.qos));
}

// ===================== StartListen 钉住用例（hccs 自有实现，不调基类）=====================
// master 语义：HCCS 从不端点监听/自建监听——server 侧由 BuildConnection 的 GlobalNetDevMgr::ServerInit
// 延迟初始化，数据 socket 亦全程走 GlobalNetDevMgr。HCCS 的 ParseInputParam 按 IP 推导角色
// （GetDeviceVnicIP 为静态调用不可安全打桩），故沿用本文件既有模式手工置位成员，
// 分别钉住 server/client 两角色均不触发任何监听。

TEST_F(AicpuTsHccsChannelTest, Ut_StartListen_WhenServerSide_Expect_NoListen)
{
    EndpointDesc epDesc{};
    epDesc.protocol = COMM_PROTOCOL_HCCS;
    epDesc.loc.locType = ENDPOINT_LOC_TYPE_DEVICE;
    epDesc.loc.device.devPhyId = 3;
    StubAicpuTsHccsEndpoint stubEp(epDesc);
    HcommChannelDesc desc{};
    desc.role = HCOMM_SOCKET_ROLE_RESERVED; // 语义来源：RESERVED 经 IP 推导出 server 端
    AicpuTsHccsChannel ch(reinterpret_cast<EndpointHandle>(&stubEp), desc, COMM_ENGINE_RESERVED);
    ch.local_.isSocketServer = true;
    ch.local_.serverPort = 16666; // AICPU HCCS 侧默认监听端口（AICPU_CHANNEL_DEFAULT_PORT）

    MOCKER(HcommEndpointStartListen).expects(never());
    EXPECT_EQ(ch.StartListen(), HCCL_SUCCESS);
    EXPECT_EQ(ch.local_.serverSocket, nullptr); // server 侧不监听：server 由 BuildConnection 的 ServerInit 延迟初始化
}

TEST_F(AicpuTsHccsChannelTest, Ut_StartListen_WhenClientSide_Expect_NoListen)
{
    EndpointDesc epDesc{};
    epDesc.protocol = COMM_PROTOCOL_HCCS;
    epDesc.loc.locType = ENDPOINT_LOC_TYPE_DEVICE;
    epDesc.loc.device.devPhyId = 3;
    StubAicpuTsHccsEndpoint stubEp(epDesc);
    HcommChannelDesc desc{};
    desc.role = HCOMM_SOCKET_ROLE_RESERVED;
    AicpuTsHccsChannel ch(reinterpret_cast<EndpointHandle>(&stubEp), desc, COMM_ENGINE_RESERVED);
    ch.local_.isSocketServer = false;
    ch.local_.serverPort = 16666;

    MOCKER(HcommEndpointStartListen).expects(never());
    EXPECT_EQ(ch.StartListen(), HCCL_SUCCESS);
    EXPECT_EQ(ch.local_.serverSocket, nullptr); // client 侧不监听；亦不自建
}

// ===================== BuildSocket 收敛基类后的钉住用例 =====================
// HCCS 无 BuildSocket 流程：traits_.socketBuildMode 折算为 NONE（原基类 PCIE 监听原型对 HCCS 属误伤，收敛后跳过）

TEST_F(AicpuTsHccsChannelTest, Ut_GetSocketBuildMode_When_Hccs_Expect_None)
{
    EndpointDesc epDesc{};
    epDesc.protocol = COMM_PROTOCOL_HCCS;
    epDesc.loc.locType = ENDPOINT_LOC_TYPE_DEVICE;
    epDesc.loc.device.devPhyId = 3;
    StubAicpuTsHccsEndpoint stubEp(epDesc);
    HcommChannelDesc desc{};
    AicpuTsHccsChannel ch(reinterpret_cast<EndpointHandle>(&stubEp), desc, COMM_ENGINE_RESERVED);
    // HCCS ParseInputParam 依赖 GetDeviceVnicIP（静态不可打桩），此处直测 kind 分派结果
    EXPECT_EQ(ch.GetSocketBuildMode(), SocketBuildMode::NONE);
}

TEST_F(AicpuTsHccsChannelTest, Ut_BuildSocket_WhenModeNone_Expect_NoOpSuccess)
{
    EndpointDesc epDesc{};
    epDesc.protocol = COMM_PROTOCOL_HCCS;
    epDesc.loc.locType = ENDPOINT_LOC_TYPE_DEVICE;
    epDesc.loc.device.devPhyId = 3;
    StubAicpuTsHccsEndpoint stubEp(epDesc);
    HcommChannelDesc desc{};
    AicpuTsHccsChannel ch(reinterpret_cast<EndpointHandle>(&stubEp), desc, COMM_ENGINE_RESERVED);
    ch.traits_.socketBuildMode = SocketBuildMode::NONE; // 模拟 ParseInputParam 对 HCCS 的折算结果（VNIC 查询不可打桩）

    EXPECT_EQ(ch.BuildSocket(), HCCL_SUCCESS);
    EXPECT_EQ(ch.socket_, nullptr);             // 未注入不受影响
    EXPECT_EQ(ch.local_.serverSocket, nullptr); // 不建监听 socket
}

// HCCS 通道全程不查找/创建/销毁 DispatcherCtx：transport 只使用 HcclDispatcherInit 出来的 dispatcher_，
// TS 线程的 dispatcher 由 AicpuTsThread 自持；历史上多通道共享无名 ctx 且无所有权销毁是 UAF 根因，此处钉住不回退
TEST_F(AicpuTsHccsChannelTest, Ut_TransportInitAndDeInit_Expect_NoDispatcherCtxTouched)
{
    EndpointDesc epDesc{};
    epDesc.protocol = COMM_PROTOCOL_HCCS;
    epDesc.loc.locType = ENDPOINT_LOC_TYPE_DEVICE;
    epDesc.loc.device.devPhyId = 3;
    StubAicpuTsHccsEndpoint stubEp(epDesc);
    HcommChannelDesc desc{};
    AicpuTsHccsChannel ch(reinterpret_cast<EndpointHandle>(&stubEp), desc, COMM_ENGINE_RESERVED);
    ch.local_.ep.loc.locType = ENDPOINT_LOC_TYPE_DEVICE;
    ch.local_.ep.loc.device.devPhyId = 3;

    g_dispatcherCtxTouched = false;
    MOCKER_CPP(&AicpuTsHccsChannel::SetMachinePara).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER(HcclDispatcherInit).stubs().will(invoke(StubHcclDispatcherInitOk));
    MOCKER(HcclDispatcherDestroy).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER(FindDispatcherByCommId).stubs().will(invoke(StubFindDispatcherCtxMark));
    MOCKER(CreateDispatcherCtx).stubs().will(invoke(StubCreateDispatcherCtxMark));
    MOCKER(DestroyDispatcherCtx).stubs().will(invoke(StubDestroyDispatcherCtxMark));
    MOCKER_CPP(&hccl::NotifyPool::Init).stubs().will(returnValue(HCCL_E_NOT_SUPPORT)); // 截断后续设备依赖

    EXPECT_EQ(ch.TransportInit(), HCCL_E_NOT_SUPPORT);
    ch.TransportDeInit();

    EXPECT_FALSE(g_dispatcherCtxTouched);
}

// ===================== DisableMemAccess 守卫用例 =====================
// 未成功 Enable 的 Channel 析构时不得 Close 共享 IPC；成功 Enable 的恰好 Close 一次

TEST_F(AicpuTsHccsChannelTest, Ut_DisableMemAccess_WhenNotEnabled_Expect_NoClose)
{
    EndpointDesc epDesc{};
    epDesc.protocol = COMM_PROTOCOL_HCCS;
    epDesc.loc.locType = ENDPOINT_LOC_TYPE_DEVICE;
    epDesc.loc.device.devPhyId = 3;
    StubAicpuTsHccsEndpoint stubEp(epDesc);
    stubEp.regedMemMgr_ = std::make_shared<HccsRegedMemMgr>(nullptr);
    HcommChannelDesc desc{};
    AicpuTsHccsChannel ch(reinterpret_cast<EndpointHandle>(&stubEp), desc, COMM_ENGINE_RESERVED);
    ch.local_.epPtr = &stubEp;
    ch.memAccessEnabled_ = false;

    MOCKER_CPP(&HccsRegedMemMgr::MemoryCloseRemoteIpc).expects(never());
    MOCKER_CPP(&HccsRegedMemMgr::MemoryDisableP2P).stubs().will(returnValue(HCCL_SUCCESS));
    ch.DisableMemAccess();
}

TEST_F(AicpuTsHccsChannelTest, Ut_DisableMemAccess_WhenEnabled_Expect_CloseOnce)
{
    EndpointDesc epDesc{};
    epDesc.protocol = COMM_PROTOCOL_HCCS;
    epDesc.loc.locType = ENDPOINT_LOC_TYPE_DEVICE;
    epDesc.loc.device.devPhyId = 3;
    StubAicpuTsHccsEndpoint stubEp(epDesc);
    stubEp.regedMemMgr_ = std::make_shared<HccsRegedMemMgr>(nullptr);
    HcommChannelDesc desc{};
    AicpuTsHccsChannel ch(reinterpret_cast<EndpointHandle>(&stubEp), desc, COMM_ENGINE_RESERVED);
    ch.local_.epPtr = &stubEp;
    ch.memAccessEnabled_ = true;

    MOCKER_CPP(&HccsRegedMemMgr::MemoryCloseRemoteIpc)
        .expects(exactly(1))
        .with(mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HccsRegedMemMgr::MemoryDisableP2P).stubs().will(returnValue(HCCL_SUCCESS));
    ch.DisableMemAccess();
    EXPECT_FALSE(ch.memAccessEnabled_);
}

// ===================== EnableMemAccess 正常路径用例 =====================
// 客户端路径：Send(grant)/Recv(grant) -> MemoryGrant -> Send(sync)/Recv(sync) -> MemoryOpenRemoteIpc
// 覆盖新增行：MemoryOpenRemoteIpc(remoteIpcOpenedKeys_) 与 memAccessEnabled_ = true

TEST_F(AicpuTsHccsChannelTest, Ut_EnableMemAccess_WhenClientSide_Expect_SuccessAndEnabled)
{
    EndpointDesc epDesc{};
    epDesc.protocol = COMM_PROTOCOL_HCCS;
    epDesc.loc.locType = ENDPOINT_LOC_TYPE_DEVICE;
    epDesc.loc.device.devPhyId = 3;
    StubAicpuTsHccsEndpoint stubEp(epDesc);
    stubEp.regedMemMgr_ = std::make_shared<HccsRegedMemMgr>(nullptr);
    HcommChannelDesc desc{};
    AicpuTsHccsChannel ch(reinterpret_cast<EndpointHandle>(&stubEp), desc, COMM_ENGINE_RESERVED);
    ch.local_.epPtr = &stubEp;
    ch.local_.isSocketServer = false;
    ch.socket_ = std::make_shared<hccl::HcclSocket>(nullptr);

    MOCKER(SalGetBareTgid).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&hccl::HcclSocket::Send, HcclResult(hccl::HcclSocket::*)(const void*, u64))
        .stubs()
        .with(mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&hccl::HcclSocket::Recv, HcclResult(hccl::HcclSocket::*)(void*, u32, u32))
        .stubs()
        .with(mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HccsRegedMemMgr::MemoryGrant).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HccsRegedMemMgr::MemoryOpenRemoteIpc).stubs().will(returnValue(HCCL_SUCCESS));

    EXPECT_EQ(ch.EnableMemAccess(), HCCL_SUCCESS);
    EXPECT_TRUE(ch.memAccessEnabled_);
}

// 角色为 RESERVED 时按控制面 IP 大小推导 socket 角色：本端 IP 更小则作 server
TEST_F(AicpuTsHccsChannelTest, Ut_DecideSocketRole_WhenReserved_LocalCtrlIpSmaller_Expect_Server)
{
    EndpointDesc epDesc{};
    epDesc.protocol = COMM_PROTOCOL_HCCS;
    epDesc.loc.locType = ENDPOINT_LOC_TYPE_DEVICE;
    epDesc.loc.device.devPhyId = 3;
    StubAicpuTsHccsEndpoint stubEp(epDesc);
    stubEp.regedMemMgr_ = std::make_shared<HccsRegedMemMgr>(nullptr);

    HcommChannelDesc desc{};
    desc.role = HCOMM_SOCKET_ROLE_RESERVED;
    desc.remoteEndpoint.protocol = COMM_PROTOCOL_HCCS;
    desc.remoteEndpoint.loc.locType = ENDPOINT_LOC_TYPE_DEVICE;
    desc.remoteEndpoint.loc.device.devPhyId = 4;
    AicpuTsHccsChannel ch(reinterpret_cast<EndpointHandle>(&stubEp), desc, COMM_ENGINE_RESERVED);
    ch.local_.epPtr = &stubEp;
    ch.local_.ctrlPlaneAddr = Hccl::IpAddress("10.1.1.1");
    ch.remote_.ctrlPlaneAddr = Hccl::IpAddress("10.1.1.2");

    EXPECT_EQ(ch.DecideSocketRole(), HCCL_SUCCESS);
    EXPECT_TRUE(ch.local_.isSocketServer);
}

// 角色为 RESERVED 时本端控制面 IP 更大，推导为 client
TEST_F(AicpuTsHccsChannelTest, Ut_DecideSocketRole_WhenReserved_LocalCtrlIpGreater_Expect_Client)
{
    EndpointDesc epDesc{};
    epDesc.protocol = COMM_PROTOCOL_HCCS;
    epDesc.loc.locType = ENDPOINT_LOC_TYPE_DEVICE;
    epDesc.loc.device.devPhyId = 3;
    StubAicpuTsHccsEndpoint stubEp(epDesc);
    stubEp.regedMemMgr_ = std::make_shared<HccsRegedMemMgr>(nullptr);

    HcommChannelDesc desc{};
    desc.role = HCOMM_SOCKET_ROLE_RESERVED;
    desc.remoteEndpoint.protocol = COMM_PROTOCOL_HCCS;
    desc.remoteEndpoint.loc.locType = ENDPOINT_LOC_TYPE_DEVICE;
    desc.remoteEndpoint.loc.device.devPhyId = 4;
    AicpuTsHccsChannel ch(reinterpret_cast<EndpointHandle>(&stubEp), desc, COMM_ENGINE_RESERVED);
    ch.local_.epPtr = &stubEp;
    ch.local_.ctrlPlaneAddr = Hccl::IpAddress("10.1.1.9");
    ch.remote_.ctrlPlaneAddr = Hccl::IpAddress("10.1.1.2");

    EXPECT_EQ(ch.DecideSocketRole(), HCCL_SUCCESS);
    EXPECT_FALSE(ch.local_.isSocketServer);
}

TEST_F(AicpuTsHccsChannelTest, Ut_EndpointInit_WhenConfigHasCtrlPlaneAddr_Returns_NOT_SUPPORT)
{
    EndpointDesc epDesc{};
    epDesc.protocol = COMM_PROTOCOL_HCCS;
    epDesc.loc.locType = ENDPOINT_LOC_TYPE_DEVICE;
    epDesc.loc.device.devPhyId = 3;

    AicpuTsHccsEndpoint ep(epDesc);
    HcommEndpointConfigData cfg{};
    cfg.ctrlPlaneAddr.type = COMM_ADDR_TYPE_IP_V4;
    cfg.ctrlPlaneAddr.addr = Hccl::IpAddress("192.168.10.61").GetBinaryAddress().addr;
    EXPECT_EQ(ep.Init(&cfg), HCCL_E_NOT_SUPPORT);
}

namespace {
HcclResult StubTryGetDeviceIndexByPhyIdFail(u32, u32& deviceLogicId)
{
    deviceLogicId = 0;
    return HCCL_E_NOT_SUPPORT;
}

CommAddress MakeHccsTestCommAddressIpv4(const char* ip)
{
    CommAddr addr{};
    addr.type = COMM_ADDR_TYPE_IP_V4;
    addr.addr = Hccl::IpAddress(ip).GetBinaryAddress().addr;
    return CommAddress(addr);
}

CommAddress MakeHccsTestCommAddressGid()
{
    static const char kGid[] = "mlnx5_1:1";
    CommAddr addr{};
    addr.type = COMM_ADDR_TYPE_GID;
    addr.hcaNameGidIndex = kGid;
    return CommAddress(addr);
}
} // namespace

TEST_F(AicpuTsHccsChannelTest, Ut_BuildConnection_WhenDataPlaneAddrGid_Expect_PARA)
{
    EndpointDesc epDesc{};
    epDesc.protocol = COMM_PROTOCOL_HCCS;
    epDesc.loc.locType = ENDPOINT_LOC_TYPE_DEVICE;
    epDesc.loc.device.devPhyId = 3;
    StubAicpuTsHccsEndpoint stubEp(epDesc);

    HcommChannelDesc desc{};
    desc.role = HCOMM_SOCKET_ROLE_CLIENT;
    desc.channelName = "ut_hccs_gid";
    AicpuTsHccsChannel ch(reinterpret_cast<EndpointHandle>(&stubEp), desc, COMM_ENGINE_RESERVED);
    ch.local_.ep = epDesc;
    ch.remote_.ep = epDesc;
    ch.local_.epPtr = &stubEp;
    ch.local_.isSocketServer = false;
    ch.local_.dataPlaneAddr = MakeHccsTestCommAddressGid();
    ch.remote_.dataPlaneAddr = MakeHccsTestCommAddressIpv4("127.0.0.1");

    MOCKER(hrtTryGetDeviceIndexByPhyId).stubs().will(invoke(StubTryGetDeviceIndexByPhyIdFail));
    MOCKER_CPP(&AicpuTsHccsChannel::EnableP2P).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&hccl::GlobalNetDevMgr::ServerInit).stubs().will(returnValue(HCCL_SUCCESS));

    EXPECT_EQ(ch.BuildConnection(), HCCL_E_PARA);
    ch.serverInited_ = false;
}

TEST_F(AicpuTsHccsChannelTest, Ut_BuildConnection_WhenDataPlaneAddrIp_Expect_SUCCESS)
{
    EndpointDesc epDesc{};
    epDesc.protocol = COMM_PROTOCOL_HCCS;
    epDesc.loc.locType = ENDPOINT_LOC_TYPE_DEVICE;
    epDesc.loc.device.devPhyId = 3;
    StubAicpuTsHccsEndpoint stubEp(epDesc);

    HcommChannelDesc desc{};
    desc.role = HCOMM_SOCKET_ROLE_CLIENT;
    desc.channelName = "ut_hccs_ip";
    AicpuTsHccsChannel ch(reinterpret_cast<EndpointHandle>(&stubEp), desc, COMM_ENGINE_RESERVED);
    ch.local_.ep = epDesc;
    ch.remote_.ep = epDesc;
    ch.local_.epPtr = &stubEp;
    ch.local_.isSocketServer = false;
    ch.local_.dataPlaneAddr = MakeHccsTestCommAddressIpv4("127.0.0.1");
    ch.remote_.dataPlaneAddr = MakeHccsTestCommAddressIpv4("127.0.0.2");

    MOCKER(hrtTryGetDeviceIndexByPhyId).stubs().will(invoke(StubTryGetDeviceIndexByPhyIdFail));
    MOCKER_CPP(&AicpuTsHccsChannel::EnableP2P).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&hccl::GlobalNetDevMgr::ServerInit).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&hccl::GlobalNetDevMgr::ConnectToServer).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&AicpuTsHccsChannel::EnableMemAccess).stubs().will(returnValue(HCCL_SUCCESS));

    EXPECT_EQ(ch.BuildConnection(), HCCL_SUCCESS);
    ch.serverInited_ = false;
}
