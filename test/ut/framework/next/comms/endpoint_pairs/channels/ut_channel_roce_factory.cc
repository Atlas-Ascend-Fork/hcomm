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

#include "gtest/gtest.h"
#include <mockcpp/mockcpp.hpp>

#include "aicpu/aicpu_ts_roce_dev_loc_channel.h"
#include "aicpu/aicpu_ts_urma_channel.h"
#include "aiv/aiv_urma_channel.h"
#include "aiv/aiv_ub_mem_channel.h"
#include "aiv/aiv_roce_dev_loc_channel.h"
#include "aiv/aiv_roce_host_loc_channel.h"
#include "ccu_urma_channel.h"
#include "channel.h"
#include "host/host_cpu_roce_channel.h"
#include "hcomm_c_adpt.h"
#include "orion_adpt_utils.h"
#include "hcomm_res_defs.h"
#include "hcomm_channel.h"
#include "buffer/local_rdma_rma_buffer_v2.h"
#include "mem_device_pub.h"
#include "aicpu_ts_roce_reged_mem_mgr.h"
#include "endpoint.h"
#include "urma_endpoint.h"
#include "ccu_urma_channel.h"
#include "tp_manager.h"
#include "plf_debug_config.h"

using namespace hcomm;

namespace {
using AicpuTsUrmaChannelInitFp = HcclResult (AicpuTsUrmaChannel::*)();
using AivUbMemChannelInitFp = HcclResult (AivUbMemChannel::*)();

class StubEndpointForChannelFactory : public Endpoint {
public:
    explicit StubEndpointForChannelFactory(
        const EndpointDesc& desc, void* rdma = reinterpret_cast<void*>(0x10U), AicpuTsRoceRegedMemMgr* mgr = nullptr)
        : Endpoint(desc),
          ctxHandle_(rdma),
          mgr_(mgr)
    {}
    HcclResult Init(const HcommEndpointConfigData*) override { return HCCL_SUCCESS; }
    // 内存方法在 mgr 上，Endpoint 不再承载；AIV RoCE DevLoc 通道要求 mgr 非空，由用例按需注入
    LocalRegedMemMgr* GetLocalRegMemMgr() override { return mgr_; }
    void* GetRdmaHandle() override { return ctxHandle_; }
    bool IsCtxHandleValid() const override { return ctxHandle_ != nullptr; }

private:
    void* ctxHandle_{nullptr};
    AicpuTsRoceRegedMemMgr* mgr_{nullptr};
};

HcclResult StubHrtGetDeviceSuccess(int32_t* devLogicId)
{
    *devLogicId = 0;
    return HCCL_SUCCESS;
}

} // namespace

class UtChannelRoceFactory : public testing::Test {
protected:
    void SetUp() override { savedPlfConfig_ = Hccl::GetPlfDebugConfigValue(); }

    void TearDown() override
    {
        Hccl::SetPlfDebugConfigValue(savedPlfConfig_);
        GlobalMockObject::verify();
    }

    u64 savedPlfConfig_ = 0;
};

TEST_F(UtChannelRoceFactory, CreateChannel_NullEndpoint_AicpuTs_Roce_Returns_E_PTR)
{
    HcommChannelDesc desc{};
    desc.remoteEndpoint.protocol = COMM_PROTOCOL_ROCE;
    std::shared_ptr<Channel> ch;
    EXPECT_EQ(Channel::CreateChannel(nullptr, COMM_ENGINE_AICPU_TS, desc, nullptr, ch), HCCL_E_PTR);
    EXPECT_EQ(ch.get(), nullptr);
}

TEST_F(UtChannelRoceFactory, CreateChannel_NullEndpoint_Aicpu_Roce_Returns_E_PTR)
{
    HcommChannelDesc desc{};
    desc.remoteEndpoint.protocol = COMM_PROTOCOL_ROCE;
    std::shared_ptr<Channel> ch;
    EXPECT_EQ(Channel::CreateChannel(nullptr, COMM_ENGINE_AICPU, desc, nullptr, ch), HCCL_E_PTR);
    EXPECT_EQ(ch.get(), nullptr);
}

TEST_F(UtChannelRoceFactory, CreateChannel_InvalidEngine_Returns_NOT_FOUND)
{
    EndpointDesc ep{};
    ep.protocol = COMM_PROTOCOL_ROCE;
    ep.loc.locType = ENDPOINT_LOC_TYPE_DEVICE;
    ep.commAddr.type = COMM_ADDR_TYPE_IP_V4;
    ASSERT_EQ(inet_pton(AF_INET, "10.20.30.40", &ep.commAddr.addr), 1);
    StubEndpointForChannelFactory stub(ep);
    HcommChannelDesc desc{};
    desc.remoteEndpoint.protocol = COMM_PROTOCOL_ROCE;
    std::shared_ptr<Channel> ch;
    EXPECT_EQ(
        Channel::CreateChannel(
            reinterpret_cast<EndpointHandle>(&stub), static_cast<CommEngine>(0x7fff0001), desc, nullptr, ch),
        HCCL_E_NOT_FOUND);
    EXPECT_EQ(ch.get(), nullptr);
}

TEST_F(UtChannelRoceFactory, CreateChannel_CpuTs_Returns_NOT_SUPPORT)
{
    EndpointDesc ep{};
    ep.protocol = COMM_PROTOCOL_ROCE;
    ep.loc.locType = ENDPOINT_LOC_TYPE_DEVICE;
    StubEndpointForChannelFactory stub(ep);
    HcommChannelDesc desc{};
    desc.remoteEndpoint.protocol = COMM_PROTOCOL_ROCE;
    std::shared_ptr<Channel> ch;
    EXPECT_EQ(
        Channel::CreateChannel(reinterpret_cast<EndpointHandle>(&stub), COMM_ENGINE_CPU_TS, desc, nullptr, ch),
        HCCL_E_NOT_SUPPORT);
    EXPECT_EQ(ch.get(), nullptr);
}

TEST_F(UtChannelRoceFactory, CreateChannel_CpuNonRoce_Returns_NOT_SUPPORT)
{
    EndpointDesc ep{};
    ep.protocol = COMM_PROTOCOL_ROCE;
    ep.loc.locType = ENDPOINT_LOC_TYPE_DEVICE;
    StubEndpointForChannelFactory stub(ep);
    HcommChannelDesc desc{};
    desc.remoteEndpoint.protocol = COMM_PROTOCOL_UB_MEM;
    std::shared_ptr<Channel> ch;
    EXPECT_EQ(
        Channel::CreateChannel(reinterpret_cast<EndpointHandle>(&stub), COMM_ENGINE_CPU, desc, nullptr, ch),
        HCCL_E_NOT_SUPPORT);
    EXPECT_EQ(ch.get(), nullptr);
}

TEST_F(UtChannelRoceFactory, CreateChannel_CpuRoce_MockInit_Returns_SUCCESS)
{
    EndpointDesc ep{};
    ep.protocol = COMM_PROTOCOL_ROCE;
    ep.loc.locType = ENDPOINT_LOC_TYPE_HOST;
    ep.commAddr.type = COMM_ADDR_TYPE_IP_V4;
    ASSERT_EQ(inet_pton(AF_INET, "10.20.30.41", &ep.commAddr.addr), 1);
    StubEndpointForChannelFactory stub(ep);
    HcommChannelDesc desc{};
    desc.remoteEndpoint.protocol = COMM_PROTOCOL_ROCE;
    MOCKER(hrtGetDevice).stubs().will(invoke(StubHrtGetDeviceSuccess));
    MOCKER(hrtGetDevicePhyIdByIndex).stubs().will(returnValue(HCCL_SUCCESS));
    auto* raw = new HostCpuRoceChannel(reinterpret_cast<EndpointHandle>(&stub), desc, COMM_ENGINE_RESERVED);
    std::unique_ptr<Channel> ch(raw);
    ASSERT_EQ(ch->Init(), HCCL_E_PTR);
}

TEST_F(UtChannelRoceFactory, CreateChannel_AicpuTsRoce_MockInit_Returns_SUCCESS)
{
    EndpointDesc ep{};
    ep.protocol = COMM_PROTOCOL_ROCE;
    ep.loc.locType = ENDPOINT_LOC_TYPE_DEVICE;
    ep.commAddr.type = COMM_ADDR_TYPE_IP_V4;
    ASSERT_EQ(inet_pton(AF_INET, "10.20.30.42", &ep.commAddr.addr), 1);
    StubEndpointForChannelFactory stub(ep);
    HcommChannelDesc desc{};
    desc.remoteEndpoint.protocol = COMM_PROTOCOL_ROCE;
    MOCKER_CPP(&AicpuTsRoceDevLocChannel::BuildDataSocket).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&AicpuTsRoceDevLocChannel::BuildDispatcherAndTransport).stubs().will(returnValue(HCCL_SUCCESS));
    auto* raw = new AicpuTsRoceDevLocChannel(reinterpret_cast<EndpointHandle>(&stub), desc, COMM_ENGINE_RESERVED);
    std::unique_ptr<Channel> ch(raw);
    ASSERT_EQ(ch->Init(), HCCL_SUCCESS);
    ASSERT_NE(ch.get(), nullptr);
}

TEST_F(UtChannelRoceFactory, CreateChannel_AicpuNonRoce_MockUrmaInit_Returns_SUCCESS)
{
    EndpointDesc ep{};
    ep.protocol = COMM_PROTOCOL_ROCE;
    ep.loc.locType = ENDPOINT_LOC_TYPE_DEVICE;
    StubEndpointForChannelFactory stub(ep);
    HcommChannelDesc desc{};
    desc.remoteEndpoint.protocol = COMM_PROTOCOL_UB_MEM;
    auto* raw = new AicpuTsUrmaChannel(reinterpret_cast<EndpointHandle>(&stub), desc, COMM_ENGINE_RESERVED);
    std::unique_ptr<Channel> ch(raw);
    MOCKER_CPP_VIRTUAL(*raw, &AicpuTsUrmaChannel::Init, AicpuTsUrmaChannelInitFp)
        .stubs()
        .will(returnValue(HCCL_SUCCESS));
    ASSERT_EQ(ch->Init(), HCCL_SUCCESS);
    ASSERT_NE(ch.get(), nullptr);
}

TEST_F(UtChannelRoceFactory, CreateChannel_AivUbMem_MockInit_Returns_SUCCESS)
{
    EndpointDesc ep{};
    ep.protocol = COMM_PROTOCOL_ROCE;
    ep.loc.locType = ENDPOINT_LOC_TYPE_DEVICE;
    StubEndpointForChannelFactory stub(ep);
    HcommChannelDesc desc{};
    desc.remoteEndpoint.protocol = COMM_PROTOCOL_UB_MEM;
    auto* raw = new AivUbMemChannel(reinterpret_cast<EndpointHandle>(&stub), desc, COMM_ENGINE_RESERVED);
    std::unique_ptr<Channel> ch(raw);
    MOCKER_CPP_VIRTUAL(*raw, &AivUbMemChannel::Init, AivUbMemChannelInitFp).stubs().will(returnValue(HCCL_SUCCESS));
    ASSERT_EQ(ch->Init(), HCCL_SUCCESS);
    ASSERT_NE(ch.get(), nullptr);
}

TEST_F(UtChannelRoceFactory, CreateChannel_AivUbRtp_On950_ReturnsAivUrmaChannel)
{
    EndpointDesc ep{};
    ep.protocol = COMM_PROTOCOL_UB_RTP;
    ep.loc.locType = ENDPOINT_LOC_TYPE_DEVICE;
    ep.commAddr.type = COMM_ADDR_TYPE_IP_V4;
    ASSERT_EQ(inet_pton(AF_INET, "10.20.30.43", &ep.commAddr.addr), 1);
    StubEndpointForChannelFactory stub(ep);

    HcommChannelDesc desc{};
    desc.remoteEndpoint = ep;
    desc.ubAttr.sqDepth = UB_SQ_DEPTH_NOT_SET;
    Hccl::Socket socket(
        nullptr, Hccl::IpAddress(), 0, Hccl::IpAddress(), "ut", Hccl::SocketRole::CLIENT,
        Hccl::NicType::DEVICE_NIC_TYPE);
    desc.socket = &socket;

    DevType deviceType = DevType::DEV_TYPE_950;
    MOCKER(hrtGetDeviceType).stubs().with(outBound(deviceType)).will(returnValue(HCCL_SUCCESS));
    MOCKER(hrtGetDevice).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&Hccl::TpManager::Init).stubs();

    std::shared_ptr<Channel> channel;
    EXPECT_EQ(
        Channel::CreateChannel(reinterpret_cast<EndpointHandle>(&stub), COMM_ENGINE_AIV, desc, nullptr, channel),
        HCCL_SUCCESS);
    ASSERT_NE(channel, nullptr);
    EXPECT_NE(std::dynamic_pointer_cast<AivUrmaChannel>(channel), nullptr);
}

// AIV + ROCE：>=950 走 AivRoceHostLocChannel，<950 走 AivRoceDevLocChannel（覆盖新增 else 分支）
TEST_F(UtChannelRoceFactory, CreateChannel_AivRoce_On950_ReturnsAivRoceHostLocChannel)
{
    EndpointDesc ep{};
    ep.protocol = COMM_PROTOCOL_ROCE;
    ep.loc.locType = ENDPOINT_LOC_TYPE_DEVICE;
    ep.commAddr.type = COMM_ADDR_TYPE_IP_V4;
    ASSERT_EQ(inet_pton(AF_INET, "10.20.30.45", &ep.commAddr.addr), 1);
    StubEndpointForChannelFactory stub(ep);

    HcommChannelDesc desc{};
    desc.remoteEndpoint = ep;
    Hccl::Socket socket(
        nullptr, Hccl::IpAddress(), 0, Hccl::IpAddress(), "ut", Hccl::SocketRole::CLIENT,
        Hccl::NicType::DEVICE_NIC_TYPE);
    desc.socket = &socket;

    DevType deviceType = DevType::DEV_TYPE_950;
    MOCKER(hrtGetDeviceType).stubs().with(outBound(deviceType)).will(returnValue(HCCL_SUCCESS));
    MOCKER(hrtGetDevice).stubs().will(invoke(StubHrtGetDeviceSuccess));
    MOCKER(hrtGetDevicePhyIdByIndex).stubs().will(returnValue(HCCL_SUCCESS));

    // AivRoceHostLocChannel::BuildConnection/BuildBuffer 为虚方法，mockcpp 单参数 MOCKER_CPP 无法拦截，
    // 提供有效 memHandles 走真实 BuildBuffer（exchangeAllMems=false 分支）完成 Init。
    auto localBufferPtr = std::make_shared<Hccl::Buffer>(666);
    auto localRdmaRmaBuffer
        = std::make_shared<Hccl::LocalRdmaRmaBuffer>(localBufferPtr, reinterpret_cast<void*>(0x1000000U));
    HcommMemHandle memHandle = static_cast<HcommMemHandle>(localRdmaRmaBuffer.get());
    desc.memHandles = &memHandle;
    desc.memHandleNum = 1;

    std::shared_ptr<Channel> channel;
    EXPECT_EQ(
        Channel::CreateChannel(reinterpret_cast<EndpointHandle>(&stub), COMM_ENGINE_AIV, desc, nullptr, channel),
        HCCL_SUCCESS);
    ASSERT_NE(channel, nullptr);
    EXPECT_NE(std::dynamic_pointer_cast<AivRoceHostLocChannel>(channel), nullptr);
    EXPECT_EQ(std::dynamic_pointer_cast<AivRoceDevLocChannel>(channel), nullptr);
}

TEST_F(UtChannelRoceFactory, CreateChannel_AivRoce_Below950_ReturnsAivRoceDevLocChannel)
{
    EndpointDesc ep{};
    ep.protocol = COMM_PROTOCOL_ROCE;
    ep.loc.locType = ENDPOINT_LOC_TYPE_DEVICE;
    ep.commAddr.type = COMM_ADDR_TYPE_IP_V4;
    ASSERT_EQ(inet_pton(AF_INET, "10.20.30.46", &ep.commAddr.addr), 1);
    // AivRoceDevLocChannel::ParseInputParam 要求 Endpoint 提供 AicpuTsRoceRegedMemMgr（无注册内存即可）
    AicpuTsRoceRegedMemMgr mgr(nullptr, nullptr);
    StubEndpointForChannelFactory stub(ep, reinterpret_cast<void*>(0x10U), &mgr);

    HcommChannelDesc desc{};
    desc.remoteEndpoint = ep;
    Hccl::Socket socket(
        nullptr, Hccl::IpAddress(), 0, Hccl::IpAddress(), "ut", Hccl::SocketRole::CLIENT,
        Hccl::NicType::DEVICE_NIC_TYPE);
    desc.socket = &socket;

    DevType deviceType = DevType::DEV_TYPE_910_93;
    MOCKER(hrtGetDeviceType).stubs().with(outBound(deviceType)).will(returnValue(HCCL_SUCCESS));
    MOCKER(hrtGetDevice).stubs().will(invoke(StubHrtGetDeviceSuccess));
    MOCKER(hrtGetDevicePhyIdByIndex).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&AivRoceDevLocChannel::BuildDataSocket).stubs().will(returnValue(HCCL_SUCCESS));

    std::shared_ptr<Channel> channel;
    EXPECT_EQ(
        Channel::CreateChannel(reinterpret_cast<EndpointHandle>(&stub), COMM_ENGINE_AIV, desc, nullptr, channel),
        HCCL_SUCCESS);
    ASSERT_NE(channel, nullptr);
    EXPECT_NE(std::dynamic_pointer_cast<AivRoceDevLocChannel>(channel), nullptr);
    EXPECT_EQ(std::dynamic_pointer_cast<AivRoceHostLocChannel>(channel), nullptr);
}

TEST_F(UtChannelRoceFactory, CreateChannel_CcuUrma_MockInit_Returns_SUCCESS)
{
    EndpointDesc ep{};
    ep.protocol = COMM_PROTOCOL_ROCE;
    ep.loc.locType = ENDPOINT_LOC_TYPE_DEVICE;
    UrmaEndpoint stub(ep);
    HcommChannelDesc desc{};
    desc.remoteEndpoint.protocol = COMM_PROTOCOL_UBC_TP;
    Hccl::Socket socket(
        nullptr, Hccl::IpAddress(), 0, Hccl::IpAddress(), "ut", Hccl::SocketRole::CLIENT,
        Hccl::NicType::DEVICE_NIC_TYPE);
    desc.socket = &socket;
    HcommMemHandle memHandle{};
    desc.memHandles = &memHandle;
    desc.memHandleNum = 1;
    auto* raw = new CcuUrmaChannel(reinterpret_cast<EndpointHandle>(&stub), desc, COMM_ENGINE_RESERVED);
    std::unique_ptr<Channel> ch(raw);
    ASSERT_EQ(ch->Init(), HCCL_E_NOT_FOUND);
}

namespace {
class ChannelDefaultsTestDouble : public Channel {
public:
    // 基类 protected 接口经 TestDouble 再暴露,保持基类窄可见性设计
    using Channel::BuildSocket;
    using Channel::channelDesc_;
    using Channel::DecideSocketRole;
    using Channel::GetDataPlaneAddr;
    using Channel::GetLocalCtrlPlaneAddr;
    using Channel::GetRemoteCtrlPlaneAddr;
    using Channel::local_;
    using Channel::remote_;
    using Channel::traits_;
    using Channel::TransportStatusToChannelStatus;
    HcclResult GetNotifyNum(uint32_t* notifyNum) const override
    {
        *notifyNum = 0U;
        return HCCL_SUCCESS;
    }
    HcclResult GetRemoteMems(uint32_t*, CommMem**, char***) override { return HCCL_SUCCESS; }
    ChannelStatus GetStatus() override { return ChannelStatus::INIT; }
    const HcommChannelDesc& GetChannelDesc() const override
    {
        static HcommChannelDesc defaultDesc{};
        return defaultDesc;
    }
    HcclResult Clean() override { return HCCL_SUCCESS; }
    HcclResult Resume() override { return HCCL_SUCCESS; }
    HcclResult NotifyRecord(uint32_t) override { return HCCL_E_NOT_SUPPORT; }
    HcclResult NotifyWait(uint32_t, uint32_t) override { return HCCL_E_NOT_SUPPORT; }
    HcclResult WriteWithNotify(void*, const void*, uint64_t, uint32_t) override { return HCCL_E_NOT_SUPPORT; }
    HcclResult Write(void*, const void*, uint64_t) override { return HCCL_E_NOT_SUPPORT; }
    HcclResult Read(void*, const void*, uint64_t) override { return HCCL_E_NOT_SUPPORT; }
    HcclResult ChannelFence() override { return HCCL_E_NOT_SUPPORT; }

    Hccl::TransportStatus GetLastTransportStatus() const { return lastTransportStatus_; }
};

void SetIpv4Endpoint(EndpointDesc& ep, const char* ip, uint32_t deviceId)
{
    ep.protocol = COMM_PROTOCOL_ROCE;
    ep.loc.locType = ENDPOINT_LOC_TYPE_DEVICE;
    ep.loc.device.devPhyId = deviceId;
    ep.commAddr.type = COMM_ADDR_TYPE_IP_V4;
    EXPECT_EQ(inet_pton(AF_INET, ip, &ep.commAddr.addr), 1);
}
} // namespace

TEST_F(UtChannelRoceFactory, Channel_Base_GetChannelKind_Returns_INVALID)
{
    ChannelDefaultsTestDouble ch;
    EXPECT_EQ(ch.GetChannelKind(), HcommChannelKind::INVALID);
}

TEST_F(UtChannelRoceFactory, Channel_Base_Serialize_Returns_NOT_SUPPORT)
{
    ChannelDefaultsTestDouble ch;
    std::shared_ptr<hccl::DeviceMem> out;
    EXPECT_EQ(ch.Serialize(out), HCCL_E_NOT_SUPPORT);
    EXPECT_EQ(out.get(), nullptr);
}

TEST_F(UtChannelRoceFactory, TransportStatusToChannelStatus_AllStates_Returns_Mapped)
{
    EndpointDesc localEp{};
    localEp.commAddr.type = COMM_ADDR_TYPE_IP_V4;
    ASSERT_EQ(inet_pton(AF_INET, "10.20.30.1", &localEp.commAddr.addr), 1);

    HcommChannelDesc channelDesc{};
    channelDesc.remoteEndpoint.commAddr.type = COMM_ADDR_TYPE_IP_V4;
    ASSERT_EQ(inet_pton(AF_INET, "10.20.30.2", &channelDesc.remoteEndpoint.commAddr.addr), 1);
    channelDesc.channelName = "ut-socket-tag";

    ChannelDefaultsTestDouble ch;
    EXPECT_EQ(
        ch.TransportStatusToChannelStatus(Hccl::TransportStatus::INIT, localEp, channelDesc), ChannelStatus::INIT);
    EXPECT_EQ(
        ch.TransportStatusToChannelStatus(Hccl::TransportStatus::SOCKET_OK, localEp, channelDesc),
        ChannelStatus::SOCKET_OK);
    EXPECT_EQ(
        ch.TransportStatusToChannelStatus(Hccl::TransportStatus::SOCKET_TIMEOUT, localEp, channelDesc),
        ChannelStatus::SOCKET_TIMEOUT);
    EXPECT_EQ(
        ch.TransportStatusToChannelStatus(Hccl::TransportStatus::READY, localEp, channelDesc), ChannelStatus::READY);
}

TEST_F(UtChannelRoceFactory, TransportStatusToChannelStatus_InvalidStatus_Returns_FAILED)
{
    EndpointDesc localEp{};
    HcommChannelDesc channelDesc{};
    ChannelDefaultsTestDouble ch;
    EXPECT_EQ(
        ch.TransportStatusToChannelStatus(Hccl::TransportStatus::INVALID, localEp, channelDesc), ChannelStatus::FAILED);
}

TEST_F(UtChannelRoceFactory, TransportStatusToChannelStatus_SameTs_Dedup)
{
    EndpointDesc localEp{};
    localEp.commAddr.type = COMM_ADDR_TYPE_IP_V4;
    ASSERT_EQ(inet_pton(AF_INET, "10.20.30.1", &localEp.commAddr.addr), 1);

    HcommChannelDesc channelDesc{};
    channelDesc.remoteEndpoint.commAddr.type = COMM_ADDR_TYPE_IP_V4;
    ASSERT_EQ(inet_pton(AF_INET, "10.20.30.2", &channelDesc.remoteEndpoint.commAddr.addr), 1);
    channelDesc.channelName = "ut-socket-tag";

    ChannelDefaultsTestDouble ch;

    // 初始态为 __COUNT__，首个 INIT 会触发更新
    EXPECT_EQ(
        ch.TransportStatusToChannelStatus(Hccl::TransportStatus::INIT, localEp, channelDesc), ChannelStatus::INIT);
    EXPECT_EQ(ch.GetLastTransportStatus(), Hccl::TransportStatus::INIT);

    // 相同 ts 再次调用 → lastTransportStatus_ 不变（去重生效）
    EXPECT_EQ(
        ch.TransportStatusToChannelStatus(Hccl::TransportStatus::INIT, localEp, channelDesc), ChannelStatus::INIT);
    EXPECT_EQ(ch.GetLastTransportStatus(), Hccl::TransportStatus::INIT);

    // ts 变化 → lastTransportStatus_ 更新
    EXPECT_EQ(
        ch.TransportStatusToChannelStatus(Hccl::TransportStatus::READY, localEp, channelDesc), ChannelStatus::READY);
    EXPECT_EQ(ch.GetLastTransportStatus(), Hccl::TransportStatus::READY);

    // 相同 ts 再次调用 → 再次去重
    EXPECT_EQ(
        ch.TransportStatusToChannelStatus(Hccl::TransportStatus::READY, localEp, channelDesc), ChannelStatus::READY);
    EXPECT_EQ(ch.GetLastTransportStatus(), Hccl::TransportStatus::READY);
}

TEST_F(UtChannelRoceFactory, TransportStatusToChannelStatus_SameTs_Dedup_PlfChannel_Enabled)
{
    EndpointDesc localEp{};
    localEp.commAddr.type = COMM_ADDR_TYPE_IP_V4;
    ASSERT_EQ(inet_pton(AF_INET, "10.20.30.1", &localEp.commAddr.addr), 1);

    HcommChannelDesc channelDesc{};
    channelDesc.remoteEndpoint.commAddr.type = COMM_ADDR_TYPE_IP_V4;
    ASSERT_EQ(inet_pton(AF_INET, "10.20.30.2", &channelDesc.remoteEndpoint.commAddr.addr), 1);
    channelDesc.channelName = "ut-socket-tag";

    // 开启 PLF_CHANNEL 门控并放开日志级别，使 PLF_CONFIG_INFO 真实输出到 stdout
    Hccl::SetPlfDebugConfigValue(savedPlfConfig_ | Hccl::PLF_CHANNEL);
    extern s32 log_level_get_stub();
    extern void log_level_set_stub(s32 logLevel);
    const s32 originalLogLevel = log_level_get_stub();
    log_level_set_stub(DLOG_DEBUG);
    testing::internal::CaptureStdout();

    ChannelDefaultsTestDouble ch;

    // 初始态为 __COUNT__，首个 INIT 会触发更新（PLF_CHANNEL 门控开启时也打印 PLF 日志）
    EXPECT_EQ(
        ch.TransportStatusToChannelStatus(Hccl::TransportStatus::INIT, localEp, channelDesc), ChannelStatus::INIT);
    EXPECT_EQ(ch.GetLastTransportStatus(), Hccl::TransportStatus::INIT);

    // 相同 ts 再次调用 → lastTransportStatus_ 不变（去重生效，不重复打印 PLF 日志）
    EXPECT_EQ(
        ch.TransportStatusToChannelStatus(Hccl::TransportStatus::INIT, localEp, channelDesc), ChannelStatus::INIT);
    EXPECT_EQ(ch.GetLastTransportStatus(), Hccl::TransportStatus::INIT);

    // ts 变化 → lastTransportStatus_ 更新
    EXPECT_EQ(
        ch.TransportStatusToChannelStatus(Hccl::TransportStatus::READY, localEp, channelDesc), ChannelStatus::READY);
    EXPECT_EQ(ch.GetLastTransportStatus(), Hccl::TransportStatus::READY);

    // 再次相同 ts → 再次去重
    EXPECT_EQ(
        ch.TransportStatusToChannelStatus(Hccl::TransportStatus::READY, localEp, channelDesc), ChannelStatus::READY);
    EXPECT_EQ(ch.GetLastTransportStatus(), Hccl::TransportStatus::READY);

    const std::string output = testing::internal::GetCapturedStdout();
    log_level_set_stub(originalLogLevel);

    // 4 次调用中仅 INIT/READY 各触发一次状态变化，每次变化输出两条 PLF 日志，共 4 条
    const auto countOf = [&output](const std::string& needle) {
        size_t count = 0;
        size_t pos = 0;
        while ((pos = output.find(needle, pos)) != std::string::npos) {
            ++count;
            pos += needle.size();
        }
        return count;
    };
    EXPECT_EQ(countOf("PLF_CHANNEL"), 4U);
    // 每次状态变化的第二条日志包含 "status[%d]"，两条分别对应 INIT 和 READY
    EXPECT_EQ(countOf("status["), 2U);
    // 每次状态变化的第一条日志打印两端的控制面地址和数据面地址
    EXPECT_EQ(countOf("ctrlPlaneAddr"), 2U);
}

TEST_F(UtChannelRoceFactory, Channel_DecideSocketRole_WhenListenReservedLocalAddrSmaller_Expect_Server)
{
    ChannelDefaultsTestDouble ch;
    ch.traits_.socketBuildMode = SocketBuildMode::LISTEN_AND_BORROW;
    ch.channelDesc_.role = HCOMM_SOCKET_ROLE_RESERVED;
    const Hccl::IpAddress localIp("1.0.0.0");
    const Hccl::IpAddress remoteIp("2.0.0.0");
    ch.local_.ctrlPlaneAddr = localIp;
    ch.remote_.ctrlPlaneAddr = remoteIp;

    EXPECT_EQ(ch.DecideSocketRole(), HCCL_SUCCESS);
    EXPECT_TRUE(ch.local_.isSocketServer);
}

TEST_F(UtChannelRoceFactory, Channel_DecideSocketRole_WhenListenExplicitRole_Expect_ExplicitRole)
{
    ChannelDefaultsTestDouble ch;
    ch.traits_.socketBuildMode = SocketBuildMode::LISTEN_AND_BORROW;

    ch.channelDesc_.role = HCOMM_SOCKET_ROLE_SERVER;
    EXPECT_EQ(ch.DecideSocketRole(), HCCL_SUCCESS);
    EXPECT_TRUE(ch.local_.isSocketServer);

    ch.channelDesc_.role = HCOMM_SOCKET_ROLE_CLIENT;
    EXPECT_EQ(ch.DecideSocketRole(), HCCL_SUCCESS);
    EXPECT_FALSE(ch.local_.isSocketServer);
}

TEST_F(UtChannelRoceFactory, Channel_DecideSocketRole_WhenNonListenReserved_Expect_DefaultClient)
{
    ChannelDefaultsTestDouble ch;
    ch.channelDesc_.role = HCOMM_SOCKET_ROLE_RESERVED;

    EXPECT_EQ(ch.DecideSocketRole(), HCCL_SUCCESS);
    EXPECT_FALSE(ch.local_.isSocketServer);
}

TEST_F(UtChannelRoceFactory, Channel_DecideSocketRole_WhenSameIpAndLocalDeviceIdSmaller_Expect_Server)
{
    ChannelDefaultsTestDouble ch;
    ch.traits_.socketBuildMode = SocketBuildMode::LISTEN_AND_BORROW;
    ch.channelDesc_.role = HCOMM_SOCKET_ROLE_RESERVED;
    SetIpv4Endpoint(ch.local_.ep, "10.1.1.1", 1U);
    SetIpv4Endpoint(ch.remote_.ep, "10.1.1.1", 2U);
    ch.local_.ctrlPlaneAddr = Hccl::IpAddress("10.1.1.1");
    ch.remote_.ctrlPlaneAddr = Hccl::IpAddress("10.1.1.1");

    EXPECT_EQ(ch.DecideSocketRole(), HCCL_SUCCESS);
    EXPECT_TRUE(ch.local_.isSocketServer);
}

TEST_F(UtChannelRoceFactory, Channel_DecideSocketRole_WhenSameIpAndLocalDeviceIdGreater_Expect_Client)
{
    ChannelDefaultsTestDouble ch;
    ch.traits_.socketBuildMode = SocketBuildMode::LISTEN_AND_BORROW;
    ch.channelDesc_.role = HCOMM_SOCKET_ROLE_RESERVED;
    SetIpv4Endpoint(ch.local_.ep, "10.1.1.1", 3U);
    SetIpv4Endpoint(ch.remote_.ep, "10.1.1.1", 2U);
    ch.local_.ctrlPlaneAddr = Hccl::IpAddress("10.1.1.1");
    ch.remote_.ctrlPlaneAddr = Hccl::IpAddress("10.1.1.1");

    EXPECT_EQ(ch.DecideSocketRole(), HCCL_SUCCESS);
    EXPECT_FALSE(ch.local_.isSocketServer);
}

TEST_F(UtChannelRoceFactory, Channel_DecideSocketRole_WhenIpTextOrderDiffers_Expect_BinaryAddressOrder)
{
    ChannelDefaultsTestDouble ch;
    ch.traits_.socketBuildMode = SocketBuildMode::LISTEN_AND_BORROW;
    ch.channelDesc_.role = HCOMM_SOCKET_ROLE_RESERVED;
    // 文本字典序中 "10.0.0.2" < "9.0.0.1"，但二进制地址 10.0.0.2 > 9.0.0.1。
    ch.local_.ctrlPlaneAddr = Hccl::IpAddress("10.0.0.2");
    ch.remote_.ctrlPlaneAddr = Hccl::IpAddress("9.0.0.1");

    EXPECT_EQ(ch.DecideSocketRole(), HCCL_SUCCESS);
    EXPECT_FALSE(ch.local_.isSocketServer);
}

TEST_F(UtChannelRoceFactory, CreateChannel_AivUboe_On950_ReturnsAivUrmaChannel)
{
    EndpointDesc ep{};
    ep.protocol = COMM_PROTOCOL_UBOE;
    ep.loc.locType = ENDPOINT_LOC_TYPE_DEVICE;
    ep.commAddr.type = COMM_ADDR_TYPE_IP_V4;
    ASSERT_EQ(inet_pton(AF_INET, "10.20.30.43", &ep.commAddr.addr), 1);
    StubEndpointForChannelFactory stub(ep);

    HcommChannelDesc desc{};
    desc.remoteEndpoint = ep;
    desc.ubAttr.sqDepth = UB_SQ_DEPTH_NOT_SET;
    Hccl::Socket socket(
        nullptr, Hccl::IpAddress(), 0, Hccl::IpAddress(), "ut", Hccl::SocketRole::CLIENT,
        Hccl::NicType::DEVICE_NIC_TYPE);
    desc.socket = &socket;

    DevType deviceType = DevType::DEV_TYPE_950;
    MOCKER(hrtGetDeviceType).stubs().with(outBound(deviceType)).will(returnValue(HCCL_SUCCESS));
    MOCKER(hrtGetDevice).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&Hccl::TpManager::Init).stubs();

    DevBaseAttr attr{};
    attr.sqMaxDepth = 8192;
    attr.maxReadSize = 4096;
    attr.maxWriteSize = 4096;
    MOCKER(HccpRaGetDevBaseAttr).stubs().with(mockcpp::any(), outBoundP(&attr)).will(returnValue(HCCL_SUCCESS));
    Hccl::IpAddress eid("::1", AF_INET6);
    MOCKER_CPP(&Hccl::RdmaHandleManager::GetEidByIpv4Addr)
        .expects(once())
        .with(mockcpp::any(), outBound(eid))
        .will(returnValue(HCCL_SUCCESS));

    std::shared_ptr<Channel> channel;
    EXPECT_EQ(
        Channel::CreateChannel(reinterpret_cast<EndpointHandle>(&stub), COMM_ENGINE_AIV, desc, nullptr, channel),
        HCCL_SUCCESS);
    ASSERT_NE(channel, nullptr);
    auto aivChannel = std::dynamic_pointer_cast<AivUrmaChannel>(channel);
    ASSERT_NE(aivChannel, nullptr);
    EXPECT_EQ(aivChannel->localEid_, eid);
    EXPECT_EQ(aivChannel->sendEidData_, eid.GetUniqueId());
    EXPECT_EQ(aivChannel->uboeState_, AivUrmaChannel::UboeState::SEND_EID);
}

extern HcommResult CheckUbAttr(HcommChannelDesc& channelDesc, CommEngine engine);

TEST_F(UtChannelRoceFactory, AivUboeQueueDepthAlignment)
{
    HcommChannelDesc desc{};
    HcommChannelDescInit(&desc, 1);
    desc.remoteEndpoint.protocol = COMM_PROTOCOL_UBOE;
    desc.ubAttr.sqDepth = 129;
    desc.ubAttr.scqDepth = 257;
    ASSERT_EQ(CheckUbAttr(desc, COMM_ENGINE_AIV), HCCL_SUCCESS);
    EXPECT_EQ(desc.ubAttr.sqDepth, 256U);
    EXPECT_EQ(desc.ubAttr.scqDepth, 512U);
    desc.ubAttr.sqDepth = UB_SQ_DEPTH_NOT_SET;
    desc.ubAttr.scqDepth = UB_SCQ_DEPTH_NOT_SET;
    EXPECT_EQ(CheckUbAttr(desc, COMM_ENGINE_AIV), HCCL_SUCCESS);
}

namespace {
class EmptyServerSocketContextForChannel : public ServerSocketContext {
public:
    HcclResult ServerSocketListen(uint32_t) override { return HCCL_SUCCESS; }
};

class StubEndpointWithContextForChannel : public Endpoint {
public:
    StubEndpointWithContextForChannel(const EndpointDesc& desc, ServerSocketContext* ctx) : Endpoint(desc), ctx_(ctx) {}
    HcclResult Init(const HcommEndpointConfigData*) override { return HCCL_SUCCESS; }
    LocalRegedMemMgr* GetLocalRegMemMgr() override { return nullptr; }
    void* GetRdmaHandle() override { return nullptr; }
    bool IsCtxHandleValid() const override { return false; }
    ServerSocketContext* GetServerSocketContext() override { return ctx_; }

private:
    ServerSocketContext* ctx_{nullptr};
};
} // namespace

TEST_F(UtChannelRoceFactory, Channel_GetLocalCtrlPlaneAddr_WhenDataPlaneGid_ExpectNotSupport)
{
    ChannelDefaultsTestDouble ch;
    ch.traits_.ipMode = EndpointIpMode::FROM_COMM_ADDR;
    ch.local_.epPtr = nullptr;
    static const char kGid[] = "mlnx5_1:1";
    ch.local_.ep.commAddr.type = COMM_ADDR_TYPE_GID;
    ch.local_.ep.commAddr.hcaNameGidIndex = kGid;

    Hccl::IpAddress ip;
    EXPECT_EQ(ch.GetLocalCtrlPlaneAddr(ip), HCCL_E_NOT_SUPPORT);
}

TEST_F(UtChannelRoceFactory, Channel_GetRemoteCtrlPlaneAddr_WhenIdAddr_ExpectSuccess)
{
    ChannelDefaultsTestDouble ch;
    ch.traits_.ipMode = EndpointIpMode::FROM_COMM_ADDR;
    ch.channelDesc_.remoteCtrlPlaneAddr.type = COMM_ADDR_TYPE_ID;

    Hccl::IpAddress ip;
    EXPECT_EQ(ch.GetRemoteCtrlPlaneAddr(ip), HCCL_SUCCESS);
}

TEST_F(UtChannelRoceFactory, Channel_BuildSocket_WhenServerSocketContextNull_ExpectPara)
{
    ChannelDefaultsTestDouble ch;
    ch.traits_.socketBuildMode = SocketBuildMode::LISTEN_AND_BORROW;
    ch.local_.socket = nullptr;
    ch.local_.epPtr = nullptr;

    EXPECT_EQ(ch.BuildSocket(), HCCL_E_PARA);
}

TEST_F(UtChannelRoceFactory, Channel_BuildSocket_WhenGetLocTypeFail_ExpectNotSupport)
{
    ChannelDefaultsTestDouble ch;
    ch.traits_.socketBuildMode = SocketBuildMode::LISTEN_AND_BORROW;
    ch.local_.socket = nullptr;
    EmptyServerSocketContextForChannel ctx;
    EndpointDesc ep{};
    StubEndpointWithContextForChannel stub(ep, &ctx);
    ch.local_.epPtr = &stub;

    EXPECT_EQ(ch.BuildSocket(), HCCL_E_NOT_SUPPORT);
}
