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

#define private public
#define protected public
#include "aicpu/aicpu_ts_urma_channel.h"
#include "endpoint.h"
#include "buffer/local_ub_rma_buffer.h"
#include "../sockets/socket_mgr.h"
#undef private
#undef protected
#include "socket_handle_manager.h"
#include "dev_ub_connection.h"
#include "adapter_rts_common.h"
#include "orion_adapter_rts.h" // Hccl::HrtMemcpy：Refresh 拷贝桩所需声明
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <thread>
using namespace hcomm;

namespace {
class StubEndpointForUrmaChannel : public Endpoint {
public:
    StubEndpointForUrmaChannel() : Endpoint(MakeDesc()) { ctxHandle_ = reinterpret_cast<void*>(0x1); }

    HcclResult Init() override { return HCCL_SUCCESS; }
    // 内存方法在 mgr 上，Endpoint 不再承载
    LocalRegedMemMgr* GetLocalRegMemMgr() override { return nullptr; }
    void* GetRdmaHandle() override { return ctxHandle_; }
    bool IsCtxHandleValid() const override { return ctxHandle_ != nullptr; }

private:
    void* ctxHandle_{nullptr};
    static EndpointDesc MakeDesc()
    {
        EndpointDesc desc{};
        Hccl::IpAddress localIp("127.0.0.1");
        desc.protocol = COMM_PROTOCOL_UB_CTP;
        desc.commAddr.type = COMM_ADDR_TYPE_IP_V4;
        desc.commAddr.addr = localIp.GetBinaryAddress().addr;
        desc.loc.locType = ENDPOINT_LOC_TYPE_DEVICE;
        desc.loc.device.devPhyId = 3;
        return desc;
    }
};

std::shared_ptr<Hccl::LocalUbRmaBuffer> MakeUrmaLocalBuffer(uintptr_t addr, u64 size, const char* tag)
{
    auto buffer = std::make_shared<Hccl::Buffer>(addr, size, HCCL_MEM_TYPE_DEVICE, tag);
    return std::make_shared<Hccl::LocalUbRmaBuffer>(buffer);
}

HcommResult StubUrmaGetAllMemHandlesOne(EndpointHandle, void** memHandles, uint32_t* memHandleNum)
{
    static std::shared_ptr<Hccl::Buffer> buffer
        = std::make_shared<Hccl::Buffer>(0x620000U, 0x1000U, HCCL_MEM_TYPE_DEVICE, "urma_all");
    static std::shared_ptr<Hccl::LocalUbRmaBuffer> localBuffer = std::make_shared<Hccl::LocalUbRmaBuffer>(buffer);
    static std::shared_ptr<Hccl::LocalUbRmaBuffer> localBuffers[1] = {localBuffer};
    *memHandles = localBuffers;
    *memHandleNum = 1;
    return HCCL_SUCCESS;
}

HcommResult StubUrmaGetAllMemHandlesWithNullSlot(EndpointHandle, void** memHandles, uint32_t* memHandleNum)
{
    static std::shared_ptr<Hccl::LocalUbRmaBuffer> localBuffers[1] = {nullptr};
    *memHandles = localBuffers;
    *memHandleNum = 1;
    return HCCL_SUCCESS;
}

void AttachFakeUbMemTransport(AicpuTsUrmaChannel& ch)
{
    Hccl::BaseMemTransport::Attribution attr{};
    Hccl::IpAddress locAddrIp{"1.1.1.1"};
    Hccl::IpAddress rmtAddrIp{"2.2.2.2"};
    Hccl::Socket sock{nullptr, locAddrIp, 0, rmtAddrIp, "ut", Hccl::SocketRole::CLIENT, Hccl::NicType::DEVICE_NIC_TYPE};
    Hccl::BaseMemTransport::CommonLocRes commonLocRes{};
    auto conn = std::make_unique<Hccl::DevUbConnection>(nullptr, locAddrIp, rmtAddrIp, Hccl::OpMode::OPBASE);
    commonLocRes.connVec.push_back(conn.get());
    RdmaHandle rdmaHandle = nullptr;
    Hccl::BaseMemTransport::LocCntNotifyRes locCntNotifyRes{};
    Hccl::LinkData linkData(
        Hccl::PortDeploymentType::HOST_NET, Hccl::LinkProtocol::UB_TP, 0, 0, Hccl::IpAddress(), Hccl::IpAddress());

    ch.connections_.push_back(std::move(conn));
    ch.memTransport_ = std::make_unique<Hccl::UbMemTransport>(
        commonLocRes, attr, linkData, sock, rdmaHandle, locCntNotifyRes, false);
}

std::vector<Hccl::LocalRmaBuffer*> g_capturedUpdateBuffers;

HcclResult StubUrmaUpdateMemInfo(Hccl::UbMemTransport*, std::vector<Hccl::LocalRmaBuffer*>& bufferVec)
{
    g_capturedUpdateBuffers = bufferVec;
    return HCCL_SUCCESS;
}
} // namespace

class AicpuTsUrmaChannelTest : public testing::Test {
protected:
    static void SetUpTestCase() {}
    static void TearDownTestCase() {}
    void SetUp() override {}
    void TearDown() override { GlobalMockObject::verify(); }
};

TEST_F(AicpuTsUrmaChannelTest, Ut_Clean_WithoutInit_Returns_SUCCESS)
{
    HcommChannelDesc desc{};
    EndpointHandle ep = reinterpret_cast<EndpointHandle>(0x1);
    AicpuTsUrmaChannel ch(ep, desc, COMM_ENGINE_RESERVED);

    auto ret = ch.Clean();
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

TEST_F(AicpuTsUrmaChannelTest, Ut_Resume_MockedBuilds_Returns_SUCCESS)
{
    HcommChannelDesc desc{};
    EndpointHandle ep = reinterpret_cast<EndpointHandle>(0x1);
    AicpuTsUrmaChannel ch(ep, desc, COMM_ENGINE_RESERVED);

    // Mock 现已虚化的 Init hook（MOCKER_CPP_VIRTUAL 经 ch 的 vtable 取真实函数地址）
    MOCKER_CPP_VIRTUAL(ch, &Channel::BuildSocket, HcclResult(Channel::*)())
        .stubs()
        .with(mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));

    MOCKER_CPP_VIRTUAL(ch, &AicpuTsUrmaChannel::BuildConnection, HcclResult(AicpuTsUrmaChannel::*)())
        .stubs()
        .with(mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));

    MOCKER_CPP(&AicpuTsUrmaChannel::ResetLocalNotifies, HcclResult(AicpuTsUrmaChannel::*)())
        .stubs()
        .with(mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));

    MOCKER_CPP_VIRTUAL(ch, &AicpuTsUrmaChannel::BuildBuffer, HcclResult(AicpuTsUrmaChannel::*)())
        .stubs()
        .with(mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));

    auto ret = ch.Resume();
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

TEST_F(AicpuTsUrmaChannelTest, Ut_ResetLocalNotifies_When_Empty_Expect_SUCCESS)
{
    HcommChannelDesc desc{};
    EndpointHandle ep = reinterpret_cast<EndpointHandle>(0x1);
    AicpuTsUrmaChannel ch(ep, desc, COMM_ENGINE_RESERVED);

    EXPECT_EQ(ch.ResetLocalNotifies(), HCCL_SUCCESS);
}

TEST_F(AicpuTsUrmaChannelTest, Ut_Resume_When_ResetLocalNotifiesFailed_Expect_ReturnFailed)
{
    HcommChannelDesc desc{};
    EndpointHandle ep = reinterpret_cast<EndpointHandle>(0x1);
    AicpuTsUrmaChannel ch(ep, desc, COMM_ENGINE_RESERVED);

    MOCKER_CPP_VIRTUAL(ch, &Channel::BuildSocket, HcclResult(Channel::*)()).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP_VIRTUAL(ch, &AicpuTsUrmaChannel::BuildConnection, HcclResult(AicpuTsUrmaChannel::*)())
        .stubs()
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&AicpuTsUrmaChannel::ResetLocalNotifies, HcclResult(AicpuTsUrmaChannel::*)())
        .stubs()
        .will(returnValue(HCCL_E_INTERNAL));
    MOCKER_CPP_VIRTUAL(ch, &AicpuTsUrmaChannel::BuildBuffer, HcclResult(AicpuTsUrmaChannel::*)()).expects(never());

    EXPECT_EQ(ch.Resume(), HCCL_E_INTERNAL);
}

HcclResult StubAicpuChannelEntityResourcesBuild(
    AicpuChannelEntityResources*, const std::vector<char>&, CommEngine, CommProtocol, ChannelHandle, ChannelHandle& out)
{
    out = static_cast<ChannelHandle>(0x1234U);
    return HCCL_SUCCESS;
}

TEST_F(AicpuTsUrmaChannelTest, Ut_BuildDeviceEntity_When_Concurrent_Expect_BuildOnceAndShareHandle)
{
    HcommChannelDesc desc{};
    EndpointHandle ep = reinterpret_cast<EndpointHandle>(0x1);
    AicpuTsUrmaChannel ch(ep, desc, COMM_ENGINE_RESERVED);

    constexpr ChannelHandle compatHandle = 0x1111U;
    MOCKER_CPP(&AicpuTsUrmaChannel::H2DResPack, HcclResult(AicpuTsUrmaChannel::*)(std::vector<char>&))
        .expects(exactly(1))
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&AicpuChannelEntityResources::Build)
        .expects(exactly(1))
        .will(invoke(StubAicpuChannelEntityResourcesBuild));

    // mockcpp 全局 mock 状态非线程安全，子线程不得触发被 mock 的函数：
    // 先单线程完成首次构建并缓存实体，再并发调用验证缓存命中的一致性。
    ChannelHandle firstHandle = 0;
    ASSERT_EQ(ch.BuildDeviceEntity(compatHandle, firstHandle), HCCL_SUCCESS);

    constexpr uint32_t threadNum = 8U;
    std::array<ChannelHandle, threadNum> handles{};
    std::array<HcclResult, threadNum> results{};
    results.fill(HCCL_E_INTERNAL);
    std::atomic<uint32_t> readyCount{0};
    std::atomic<bool> startFlag{false};
    std::vector<std::thread> threads;
    threads.reserve(threadNum);
    for (uint32_t i = 0; i < threadNum; ++i) {
        threads.emplace_back([&ch, &handles, &results, &readyCount, &startFlag, i]() {
            ++readyCount;
            while (!startFlag.load()) {
                std::this_thread::yield();
            }
            results[i] = ch.BuildDeviceEntity(0x1234U, handles[i]);
        });
    }
    while (readyCount.load() != threadNum) {
        std::this_thread::yield();
    }
    startFlag.store(true);
    for (auto& thread : threads) {
        thread.join();
    }

    for (uint32_t i = 0; i < threadNum; ++i) {
        EXPECT_EQ(results[i], HCCL_SUCCESS);
        EXPECT_EQ(handles[i], handles[0]);
        EXPECT_EQ(handles[i], static_cast<ChannelHandle>(0x1234U));
    }
    EXPECT_EQ(ch.deviceEntityHandle_, firstHandle);
}

TEST_F(AicpuTsUrmaChannelTest, UT_ParseInputParam_When_ExchangeAllMemsFalse_Expect_FillCommonRes)
{
    StubEndpointForUrmaChannel endpoint;
    auto localBuffer = MakeUrmaLocalBuffer(0x610000U, 0x1000U, "urma_desc");
    HcommMemHandle memHandles[1] = {reinterpret_cast<HcommMemHandle>(localBuffer.get())};
    HcommChannelDesc desc{};
    desc.exchangeAllMems = false;
    desc.memHandles = memHandles;
    desc.memHandleNum = 1;
    AicpuTsUrmaChannel ch(reinterpret_cast<EndpointHandle>(&endpoint), desc, COMM_ENGINE_RESERVED);

    MOCKER(hrtGetDevice).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER(hrtGetDevicePhyIdByIndex).stubs().will(returnValue(HCCL_SUCCESS));

    ASSERT_EQ(ch.ParseInputParam(), HCCL_SUCCESS);
    ASSERT_EQ(ch.local_.commonRes.bufferVec.size(), 1U);
    EXPECT_EQ(ch.local_.commonRes.bufferVec[0], localBuffer.get());
}

TEST_F(AicpuTsUrmaChannelTest, UT_ParseInputParam_When_ExchangeAllMemsTrue_Expect_FillCommonRes)
{
    StubEndpointForUrmaChannel endpoint;
    HcommChannelDesc desc{};
    desc.exchangeAllMems = true;
    AicpuTsUrmaChannel ch(reinterpret_cast<EndpointHandle>(&endpoint), desc, COMM_ENGINE_RESERVED);

    MOCKER(HcommMemGetAllMemHandles).stubs().will(invoke(StubUrmaGetAllMemHandlesOne));
    MOCKER(hrtGetDevice).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER(hrtGetDevicePhyIdByIndex).stubs().will(returnValue(HCCL_SUCCESS));

    ASSERT_EQ(ch.ParseInputParam(), HCCL_SUCCESS);
    ASSERT_EQ(ch.local_.commonRes.bufferVec.size(), 1U);
    EXPECT_EQ(ch.local_.commonRes.bufferVec[0]->GetAddr(), 0x620000U);
}

TEST_F(AicpuTsUrmaChannelTest, UT_ParseInputParam_When_ExchangeAllMemsTrueAndNullSlot_Expect_ReturnHCCL_E_PTR)
{
    StubEndpointForUrmaChannel endpoint;
    HcommChannelDesc desc{};
    desc.exchangeAllMems = true;
    AicpuTsUrmaChannel ch(reinterpret_cast<EndpointHandle>(&endpoint), desc, COMM_ENGINE_RESERVED);

    MOCKER(HcommMemGetAllMemHandles).stubs().will(invoke(StubUrmaGetAllMemHandlesWithNullSlot));

    EXPECT_EQ(ch.ParseInputParam(), HCCL_E_PTR);
}

TEST_F(AicpuTsUrmaChannelTest, UT_UpdateMemInfo_When_ValidMemHandles_Expect_UpdateTransportAndCommonRes)
{
    g_capturedUpdateBuffers.clear();
    HcommChannelDesc desc{};
    AicpuTsUrmaChannel ch(reinterpret_cast<EndpointHandle>(0x1), desc, COMM_ENGINE_RESERVED);
    AttachFakeUbMemTransport(ch);
    auto initBuffer = MakeUrmaLocalBuffer(0x620000U, 0x1000U, "urma_init");
    ch.local_.commonRes.bufferVec.push_back(initBuffer.get());
    auto localBuffer = MakeUrmaLocalBuffer(0x630000U, 0x1000U, "urma_update");
    HcommMemHandle memHandles[1] = {reinterpret_cast<HcommMemHandle>(localBuffer.get())};

    MOCKER_CPP(
        &Hccl::UbMemTransport::UpdateMemInfo, HcclResult(Hccl::UbMemTransport::*)(std::vector<Hccl::LocalRmaBuffer*>&))
        .stubs()
        .with(mockcpp::any())
        .will(invoke(StubUrmaUpdateMemInfo));

    EXPECT_EQ(ch.UpdateMemInfo(memHandles, 1), HCCL_SUCCESS);
    ASSERT_EQ(g_capturedUpdateBuffers.size(), 1U);
    EXPECT_EQ(g_capturedUpdateBuffers[0], localBuffer.get());
    ASSERT_EQ(ch.local_.commonRes.bufferVec.size(), 2U);
    EXPECT_EQ(ch.local_.commonRes.bufferVec[0], initBuffer.get());
    EXPECT_EQ(ch.local_.commonRes.bufferVec[1], localBuffer.get());
}

TEST_F(AicpuTsUrmaChannelTest, UT_UpdateMemInfo_When_NullHandle_Expect_ReturnHCCL_E_PTR)
{
    HcommChannelDesc desc{};
    AicpuTsUrmaChannel ch(reinterpret_cast<EndpointHandle>(0x1), desc, COMM_ENGINE_RESERVED);
    AttachFakeUbMemTransport(ch);
    HcommMemHandle memHandles[1] = {nullptr};

    EXPECT_EQ(ch.UpdateMemInfo(memHandles, 1), HCCL_E_PTR);
}

TEST_F(AicpuTsUrmaChannelTest, Ut_GetStatus_DfxInfo_TEST)
{
    HcommChannelDesc desc{};
    EndpointHandle ep = reinterpret_cast<EndpointHandle>(0x1);
    AicpuTsUrmaChannel ch(ep, desc, COMM_ENGINE_RESERVED);

    // 1. 构造依赖
    Hccl::BaseMemTransport::Attribution attr{};
    Hccl::IpAddress locAddrIp{"1.1.1.1"};
    Hccl::IpAddress rmtAddrIp{"2.2.2.2"};
    Hccl::Socket sock{nullptr, locAddrIp, 0, rmtAddrIp, "ut", Hccl::SocketRole::CLIENT, Hccl::NicType::DEVICE_NIC_TYPE};
    Hccl::BaseMemTransport::CommonLocRes commonLocRes{};
    std::vector<Hccl::RmaConnection*> conns;
    auto conn = std::make_unique<Hccl::DevUbConnection>(nullptr, locAddrIp, rmtAddrIp, Hccl::OpMode::OPBASE);
    conns.push_back(conn.get()); // 仅占位，测试不涉及具体连接对象
    commonLocRes.connVec = conns;
    RdmaHandle rdmaHandle = nullptr;
    Hccl::BaseMemTransport::LocCntNotifyRes locCntNotifyRes{};

    Hccl::PortDeploymentType portDeploymentType = Hccl::PortDeploymentType::HOST_NET;
    Hccl::LinkProtocol linkProtocol = Hccl::LinkProtocol::UB_TP;
    Hccl::IpAddress locAddr;
    Hccl::IpAddress rmtAddr;
    uint32_t locDevPhyId = 0;
    uint32_t rmtDevPhyId = 0;
    Hccl::LinkData ld = Hccl::LinkData(portDeploymentType, linkProtocol, locDevPhyId, rmtDevPhyId, locAddr, rmtAddr);

    auto memTransport
        = std::make_unique<Hccl::UbMemTransport>(commonLocRes, attr, ld, sock, rdmaHandle, locCntNotifyRes, false);
    memTransport->connNum = 1;
    memTransport->baseStatus = Hccl::TransportStatus::READY;
    ch.memTransport_ = std::move(memTransport);

    MOCKER_CPP(&Hccl::UbMemTransport::Describe, HcclResult(Hccl::UbMemTransport::*)(std::string&))
        .stubs()
        .with(mockcpp::any())
        .will(returnValue(HCCL_SUCCESS))
        .then(returnValue(HCCL_E_PARA)); // 连续两次调用，第一次成功，第二次失败

    auto ret = ch.GetStatus();
    EXPECT_EQ(ret, ChannelStatus::READY);

    // 再次调用GetStatus，验证isFirstPrintChannelInfo_逻辑分支覆盖
    ch.isFirstPrintChannelInfo_ = true; // 重置为true，模拟第一次打印
    ret = ch.GetStatus();
    EXPECT_EQ(ret, ChannelStatus::FAILED);

    GlobalMockObject::verify();
    GlobalMockObject::reset();
}

TEST_F(AicpuTsUrmaChannelTest, Ut_StartListen_When_RoleNotServer_Expect_SUCCESS)
{
    HcommChannelDesc desc{};
    desc.role = HCOMM_SOCKET_ROLE_CLIENT;
    EndpointHandle ep = reinterpret_cast<EndpointHandle>(0x1);
    AicpuTsUrmaChannel ch(ep, desc, COMM_ENGINE_RESERVED);

    auto ret = ch.StartListen();
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(ch.local_.serverSocket, nullptr); // CLIENT 角色 → BORROW 模式，不自建监听（ctx 路径亦被角色门控跳过）
}

// ==================== GetMemUpdatePack：覆写把取包原样转发给 transport ====================

TEST_F(AicpuTsUrmaChannelTest, Ut_GetMemUpdatePack_When_TransportAnswers_Expect_SameAsTransport)
{
    HcommChannelDesc desc{};
    AicpuTsUrmaChannel ch(reinterpret_cast<EndpointHandle>(0x1), desc, COMM_ENGINE_RESERVED);
    AttachFakeUbMemTransport(ch);
    // LLT 下 UbMemTransport 是桩（llt_next_orion_stub.cc），产不出真实包，这里打桩给出可辨认的包
    const std::vector<char> transportPack{0x02, 0x00, 0x00, 0x00, 0x7A, 0x7B};
    MOCKER_CPP(&Hccl::UbMemTransport::GetMemUpdatePack, std::vector<char>(Hccl::UbMemTransport::*)() const)
        .stubs()
        .will(returnValue(transportPack));

    // 必须走覆写转发给 transport，而不是基类那个恒空的默认实现
    EXPECT_EQ(ch.GetMemUpdatePack(), transportPack);
}

// ===================== BuildConnection 设备属性只取一次 UT =====================

static int g_urmaDevBaseAttrFetchCount = 0;
static HcclResult StubCountUrmaDevBaseAttr(void* ctxHandle, DevBaseAttr* attr)
{
    (void)ctxHandle;
    (void)attr; // 不覆写预置 devBaseAttr_，仅计数
    g_urmaDevBaseAttrFetchCount++;
    return HCCL_SUCCESS;
}

// 首次 BuildConnection 拉取设备属性并置位守卫；重入（Resume 重建链路）不再重复 BuildAttr/HccpRaGetDevBaseAttr
TEST_F(AicpuTsUrmaChannelTest, Ut_BuildConnection_When_Reentry_Expect_DevBaseAttrFetchedOnce)
{
    HcommChannelDesc desc{};
    desc.ubAttr.sqDepth = 512U;
    EndpointHandle ep = reinterpret_cast<EndpointHandle>(0x1);
    AicpuTsUrmaChannel ch(ep, desc, COMM_ENGINE_RESERVED);
    ch.local_.ep.protocol = COMM_PROTOCOL_UBC_TP;
    ch.local_.ep.commAddr.type = COMM_ADDR_TYPE_IP_V4;
    ch.local_.ep.commAddr.addr = Hccl::IpAddress("1.0.0.1").GetBinaryAddress().addr;
    ch.remote_.ep.protocol = COMM_PROTOCOL_UBC_TP;
    ch.remote_.ep.commAddr.type = COMM_ADDR_TYPE_IP_V4;
    ch.remote_.ep.commAddr.addr = Hccl::IpAddress("2.0.0.1").GetBinaryAddress().addr;
    ch.local_.rdmaHandle = reinterpret_cast<RdmaHandle>(0x1);
    ch.devBaseAttr_.sqMaxDepth = 1024U;
    ch.devBaseAttr_.maxReadSize = 64U;
    ch.devBaseAttr_.maxWriteSize = 64U;

    MOCKER(hrtGetDevice).stubs().will(returnValue(HCCL_SUCCESS));
    g_urmaDevBaseAttrFetchCount = 0;
    MOCKER(HccpRaGetDevBaseAttr).stubs().will(invoke(StubCountUrmaDevBaseAttr));

    EXPECT_EQ(ch.BuildConnection(), HCCL_SUCCESS);
    EXPECT_EQ(ch.connections_.size(), 1U);
    EXPECT_EQ(g_urmaDevBaseAttrFetchCount, 1);
    EXPECT_TRUE(ch.devBaseAttrReady_);

    // 模拟 Resume 等重入：再次建链不再重复拉取设备属性
    EXPECT_EQ(ch.BuildConnection(), HCCL_SUCCESS);
    EXPECT_EQ(ch.connections_.size(), 1U);
    EXPECT_EQ(g_urmaDevBaseAttrFetchCount, 1);
}

// ===================== BuildSocket 收敛基类后的钉住用例 =====================

TEST_F(AicpuTsUrmaChannelTest, Ut_ParseInputParam_WhenRoleReserved_Expect_ListenAndBorrowMode)
{
    StubEndpointForUrmaChannel endpoint;
    auto localBuffer = MakeUrmaLocalBuffer(0x610000U, 0x1000U, "urma_mode_rsv");
    HcommMemHandle memHandles[1] = {reinterpret_cast<HcommMemHandle>(localBuffer.get())};
    HcommChannelDesc desc{};
    desc.role = HCOMM_SOCKET_ROLE_RESERVED;
    desc.memHandles = memHandles;
    desc.memHandleNum = 1;
    AicpuTsUrmaChannel ch(reinterpret_cast<EndpointHandle>(&endpoint), desc, COMM_ENGINE_RESERVED);

    MOCKER(hrtGetDevice).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER(hrtGetDevicePhyIdByIndex).stubs().will(returnValue(HCCL_SUCCESS));

    ASSERT_EQ(ch.ParseInputParam(), HCCL_SUCCESS);
    EXPECT_EQ(ch.traits_.socketBuildMode, SocketBuildMode::LISTEN_AND_BORROW);
}

TEST_F(AicpuTsUrmaChannelTest, Ut_ParseInputParam_WhenRoleExplicit_Expect_BorrowMode)
{
    StubEndpointForUrmaChannel endpoint;
    auto localBuffer = MakeUrmaLocalBuffer(0x611000U, 0x1000U, "urma_mode_srv");
    HcommMemHandle memHandles[1] = {reinterpret_cast<HcommMemHandle>(localBuffer.get())};
    HcommChannelDesc desc{};
    desc.role = HCOMM_SOCKET_ROLE_SERVER;
    desc.memHandles = memHandles;
    desc.memHandleNum = 1;
    AicpuTsUrmaChannel ch(reinterpret_cast<EndpointHandle>(&endpoint), desc, COMM_ENGINE_RESERVED);

    MOCKER(hrtGetDevice).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER(hrtGetDevicePhyIdByIndex).stubs().will(returnValue(HCCL_SUCCESS));

    ASSERT_EQ(ch.ParseInputParam(), HCCL_SUCCESS);
    EXPECT_EQ(ch.traits_.socketBuildMode, SocketBuildMode::BORROW);
}

TEST_F(AicpuTsUrmaChannelTest, Ut_StartListenAndBuildSocket_WhenRoleReserved_Expect_ListenSocketAndNoRankIdConfig)
{
    StubEndpointForUrmaChannel endpoint; // commAddr 已配 V4 127.0.0.1，真实 CommAddrToIpAddress 可解析
    auto localBuffer = MakeUrmaLocalBuffer(0x612000U, 0x1000U, "urma_borrow_rsv");
    HcommMemHandle memHandles[1] = {reinterpret_cast<HcommMemHandle>(localBuffer.get())};
    HcommChannelDesc desc{};
    desc.role = HCOMM_SOCKET_ROLE_RESERVED;
    desc.port = 61001;
    desc.memHandles = memHandles;
    desc.memHandleNum = 1;
    AicpuTsUrmaChannel ch(reinterpret_cast<EndpointHandle>(&endpoint), desc, COMM_ENGINE_RESERVED);

    MOCKER(hrtGetDevice).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER(hrtGetDevicePhyIdByIndex).stubs().will(returnValue(HCCL_SUCCESS));
    ASSERT_EQ(ch.ParseInputParam(), HCCL_SUCCESS);
    ASSERT_EQ(ch.local_.socket, nullptr);

    // LISTEN 分支外部依赖打桩：handle 创建 / 借出（Listen() 虚函数由链接级 llt 桩接管；
    // MOCKER_CPP 打虚函数拿到虚表偏移伪指针会段错误）
    MOCKER_CPP(&Hccl::SocketHandleManager::Create).stubs().will(returnValue(static_cast<Hccl::SocketHandle>(nullptr)));
    Hccl::Socket borrowed(
        nullptr, Hccl::IpAddress(), 0, Hccl::IpAddress(), "ut", Hccl::SocketRole::CLIENT,
        Hccl::NicType::DEVICE_NIC_TYPE);
    MOCKER_CPP(&SocketMgr::GetSocket).stubs().with(mockcpp::any(), outBound(&borrowed)).will(returnValue(HCCL_SUCCESS));

    EXPECT_EQ(ch.StartListen(), HCCL_SUCCESS);
    EXPECT_EQ(ch.local_.serverPort, 61001U);
    EXPECT_EQ(ch.local_.serverSocket, nullptr);

    EXPECT_EQ(ch.BuildSocket(), HCCL_SUCCESS); // 监听已就绪，BuildSocket 只做配置保存与数据 socket 借出
    ASSERT_NE(ch.local_.socketConfig, nullptr);
    EXPECT_TRUE(ch.local_.socketConfig->noRankId);               // noRankId 三参形态：rank 不进匹配键
    EXPECT_EQ(ch.local_.socketConfig->listeningPort, desc.port); // 使用显式配置端口
    EXPECT_TRUE(ch.local_.isRecvFirst);                          // client 借出 → 先收后发
    ch.local_.socket = nullptr;                                  // 防止析构归还打到真实 SocketMgr
}

// ===================== BuildNotify 收敛基类后的钉住用例 =====================
// URMA 折算 BUILD_LOCAL：统一流程 + UbLocalNotify 工厂由基类 BuildNotify 承担
// （流程/双注册钉住见 uboe UT 的 UT_BuildNotify_Expect_BuildLocalModeAndUbLocalNotifyRegistered）
TEST_F(AicpuTsUrmaChannelTest, Ut_GetNotifyBuildMode_Expect_BUILD_LOCAL)
{
    HcommChannelDesc desc{};
    EndpointHandle ep = reinterpret_cast<EndpointHandle>(0x1);
    AicpuTsUrmaChannel ch(ep, desc, COMM_ENGINE_RESERVED);
    EXPECT_EQ(ch.GetNotifyBuildMode(), NotifyBuildMode::BUILD_LOCAL);
}

// ============== RefreshDeviceEntity：快恢 ChannelEntity 原位刷新 ==============

namespace {
std::vector<void*> g_refreshFreedPtrs;
uint32_t g_stagedAddrBase = 0x5000U;
ChannelHandle g_stagedOriginHandle = 0;
u64 g_stagedSqContextsSize = 64U;
constexpr ChannelHandle g_publishedCompatHandle = 0xABCDU; // 旧代兼容句柄：device 原始通道句柄

HcclResult StubRecordHrtFree(void* devPtr)
{
    g_refreshFreedPtrs.push_back(devPtr);
    return HCCL_SUCCESS;
}

// Refresh 内部对局部 staged 对象调用 Build：桩直接填充 staged 的 4 张新表与 sqContexts，不分配真实设备内存
HcclResult StubRefreshBuildFillStaged(
    AicpuChannelEntityResources* self, const std::vector<char>&, CommEngine, CommProtocol, ChannelHandle originHandle,
    ChannelHandle& out)
{
    self->entity_.compatChannelHandle = originHandle;
    g_stagedOriginHandle = originHandle;
    self->localNotifies_ = DeviceMem(reinterpret_cast<void*>(g_stagedAddrBase), 16U, true);
    self->remoteNotifies_ = DeviceMem(reinterpret_cast<void*>(g_stagedAddrBase + 1U), 16U, true);
    self->localBuffers_ = DeviceMem(reinterpret_cast<void*>(g_stagedAddrBase + 2U), 16U, true);
    self->remoteBuffers_ = DeviceMem(reinterpret_cast<void*>(g_stagedAddrBase + 3U), 16U, true);
    self->sqContexts_ = DeviceMem(reinterpret_cast<void*>(g_stagedAddrBase + 4U), g_stagedSqContextsSize, false);
    out = static_cast<ChannelHandle>(0x5005U);
    return HCCL_SUCCESS;
}

HcclResult StubHrtMemcpySuccess(void*, uint64_t, const void*, uint64_t, Hccl::tagRtMemcpyKind) { return HCCL_SUCCESS; }

// 计数型 HrtMemcpy 桩：记录拷贝序列调用（失败原子性用例注入失败；未确认拒绝用例断言零新增）
uint32_t g_memSyncCallCount = 0;
uint32_t g_memSyncFailAt = 0; // 1-based，0 表示全部成功
std::vector<std::pair<void*, const void*>> g_memSyncCalls;

HcclResult StubHrtMemcpySequenced(void* dst, uint64_t, const void* src, uint64_t, Hccl::tagRtMemcpyKind)
{
    ++g_memSyncCallCount;
    g_memSyncCalls.emplace_back(dst, src);
    return (g_memSyncFailAt != 0U && g_memSyncCallCount == g_memSyncFailAt) ? HCCL_E_INTERNAL : HCCL_SUCCESS;
}

using HrtMemcpyType = HcclResult (*)(void*, uint64_t, const void*, uint64_t, Hccl::tagRtMemcpyKind);

// 已发布态预置：sqContexts/entityMem 为非 owner 占位，旧代 4 张表 owner=true 以便断言提交期释放
void SetupPublishedEntity(AicpuTsUrmaChannel& ch)
{
    ch.deviceEntityHandle_ = static_cast<ChannelHandle>(0x1234U);
    ch.entityResources_.sqContexts_ = DeviceMem(reinterpret_cast<void*>(0x2000U), 64U, false);
    ch.entityResources_.entityMem_ = DeviceMem(reinterpret_cast<void*>(0x2100U), 64U, false);
    ch.entityResources_.localNotifies_ = DeviceMem(reinterpret_cast<void*>(0x3000U), 16U, true);
    ch.entityResources_.remoteNotifies_ = DeviceMem(reinterpret_cast<void*>(0x3001U), 16U, true);
    ch.entityResources_.localBuffers_ = DeviceMem(reinterpret_cast<void*>(0x3002U), 16U, true);
    ch.entityResources_.remoteBuffers_ = DeviceMem(reinterpret_cast<void*>(0x3003U), 16U, true);
    ch.entityResources_.entity_.compatChannelHandle = g_publishedCompatHandle;
}
} // namespace

TEST_F(AicpuTsUrmaChannelTest, Ut_RefreshDeviceEntity_When_NotPublished_Expect_Skip)
{
    HcommChannelDesc desc{};
    EndpointHandle ep = reinterpret_cast<EndpointHandle>(0x1);
    AicpuTsUrmaChannel ch(ep, desc, COMM_ENGINE_RESERVED);

    MOCKER_CPP(&AicpuTsUrmaChannel::H2DResPack, HcclResult(AicpuTsUrmaChannel::*)(std::vector<char>&)).expects(never());

    EXPECT_EQ(ch.RefreshDeviceEntity(), HCCL_SUCCESS);
}

TEST_F(AicpuTsUrmaChannelTest, Ut_RefreshDeviceEntity_When_PackFail_Expect_PropagateAndNoBuild)
{
    HcommChannelDesc desc{};
    EndpointHandle ep = reinterpret_cast<EndpointHandle>(0x1);
    AicpuTsUrmaChannel ch(ep, desc, COMM_ENGINE_RESERVED);

    MOCKER_CPP(&AicpuTsUrmaChannel::H2DResPack, HcclResult(AicpuTsUrmaChannel::*)(std::vector<char>&))
        .expects(exactly(1))
        .will(returnValue(HCCL_E_INTERNAL));
    MOCKER_CPP(&AicpuChannelEntityResources::Build).expects(never());

    ch.deviceEntityHandle_ = static_cast<ChannelHandle>(0x1234U);
    EXPECT_EQ(ch.RefreshDeviceEntity(), HCCL_E_INTERNAL);
}

// 预分配校验前置于 staged.Build 之前：已发布但实体资源未预分配时快速失败，不触发 Build、无任何设备拷贝
TEST_F(AicpuTsUrmaChannelTest, Ut_RefreshDeviceEntity_When_NotPreallocated_Expect_RejectWithoutBuild)
{
    HcommChannelDesc desc{};
    EndpointHandle ep = reinterpret_cast<EndpointHandle>(0x1);
    AicpuTsUrmaChannel ch(ep, desc, COMM_ENGINE_RESERVED);

    MOCKER_CPP(&AicpuTsUrmaChannel::H2DResPack, HcclResult(AicpuTsUrmaChannel::*)(std::vector<char>&))
        .expects(exactly(1))
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&AicpuChannelEntityResources::Build).expects(never());
    MOCKER((Hccl::HrtMemcpy)).stubs().will(invoke(static_cast<HrtMemcpyType>(StubHrtMemcpySequenced)));

    ch.deviceEntityHandle_ = static_cast<ChannelHandle>(0x1234U);
    g_memSyncCallCount = 0U;
    g_memSyncFailAt = 0U;
    g_memSyncCalls.clear();
    EXPECT_EQ(ch.RefreshDeviceEntity(), HCCL_E_PTR);
    EXPECT_TRUE(g_memSyncCalls.empty());
}

// 提交阶段：旧代数据已失效，提交即释放旧代 4 张表（不保活）；staged 新代表 move 接管，
// 发布地址（entityMem_/sqContexts_）不动。原位拷贝/过户链路依赖真实设备内存，由 device/ST 覆盖。
TEST_F(AicpuTsUrmaChannelTest, Ut_RefreshDeviceEntity_When_Committed_Expect_OldGenReleasedAndStagedPromoted)
{
    HcommChannelDesc desc{};
    EndpointHandle ep = reinterpret_cast<EndpointHandle>(0x1);
    AicpuTsUrmaChannel ch(ep, desc, COMM_ENGINE_RESERVED);

    g_stagedAddrBase = 0x5000U;
    MOCKER_CPP(&AicpuTsUrmaChannel::H2DResPack, HcclResult(AicpuTsUrmaChannel::*)(std::vector<char>&))
        .expects(exactly(1))
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&AicpuChannelEntityResources::Build).expects(exactly(1)).will(invoke(StubRefreshBuildFillStaged));
    MOCKER((Hccl::HrtMemcpy)).stubs().will(invoke(static_cast<HrtMemcpyType>(StubHrtMemcpySuccess)));
    MOCKER(hrtFree).stubs().will(invoke(StubRecordHrtFree));
    SetupPublishedEntity(ch);

    g_refreshFreedPtrs.clear();
    EXPECT_EQ(ch.RefreshDeviceEntity(), HCCL_SUCCESS);

    // 旧代表提交即释放；新代表被持有；发布地址不动
    const void* oldGenPtrs[]
        = {reinterpret_cast<const void*>(0x3000U), reinterpret_cast<const void*>(0x3001U),
           reinterpret_cast<const void*>(0x3002U), reinterpret_cast<const void*>(0x3003U)};
    for (const void* oldPtr : oldGenPtrs) {
        EXPECT_TRUE(
            std::find(g_refreshFreedPtrs.begin(), g_refreshFreedPtrs.end(), oldPtr) != g_refreshFreedPtrs.end());
    }
    EXPECT_EQ(g_refreshFreedPtrs.size(), 4U);
    EXPECT_EQ(ch.entityResources_.localNotifies_.ptr(), reinterpret_cast<void*>(0x5000U));
    EXPECT_EQ(ch.entityResources_.remoteNotifies_.ptr(), reinterpret_cast<void*>(0x5001U));
    EXPECT_EQ(ch.entityResources_.localBuffers_.ptr(), reinterpret_cast<void*>(0x5002U));
    EXPECT_EQ(ch.entityResources_.remoteBuffers_.ptr(), reinterpret_cast<void*>(0x5003U));
    EXPECT_EQ(ch.entityResources_.sqContexts_.ptr(), reinterpret_cast<void*>(0x2000U));
    EXPECT_EQ(ch.entityResources_.entityMem_.ptr(), reinterpret_cast<void*>(0x2100U));

    // 兼容句柄契约：staged.Build 收到的必须是已发布实体的兼容句柄（device 原始通道句柄），提交后保持不变；
    // 覆写为实体地址将破坏 UnwrapChannelHandle 契约（设备侧把实体误当 transport 虚调用）
    EXPECT_EQ(g_stagedOriginHandle, g_publishedCompatHandle);
    EXPECT_EQ(ch.entityResources_.entity_.compatChannelHandle, g_publishedCompatHandle);
}

// 连续刷新：每次提交直接覆写发布态——上一代新表（0x5000系）在第二次提交时释放，
// 第二代新表（0x6000系）接管；发布地址与兼容句柄不动。
TEST_F(AicpuTsUrmaChannelTest, Ut_RefreshDeviceEntity_When_CommittedTwice_Expect_SequentialCommitAndRelease)
{
    HcommChannelDesc desc{};
    EndpointHandle ep = reinterpret_cast<EndpointHandle>(0x1);
    AicpuTsUrmaChannel ch(ep, desc, COMM_ENGINE_RESERVED);

    g_stagedAddrBase = 0x5000U;
    MOCKER_CPP(&AicpuTsUrmaChannel::H2DResPack, HcclResult(AicpuTsUrmaChannel::*)(std::vector<char>&))
        .stubs()
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&AicpuChannelEntityResources::Build).stubs().will(invoke(StubRefreshBuildFillStaged));
    MOCKER((Hccl::HrtMemcpy)).stubs().will(invoke(static_cast<HrtMemcpyType>(StubHrtMemcpySequenced)));
    MOCKER(hrtFree).stubs().will(invoke(StubRecordHrtFree));
    SetupPublishedEntity(ch);

    g_refreshFreedPtrs.clear();
    g_memSyncCallCount = 0U;
    g_memSyncFailAt = 0U;
    g_memSyncCalls.clear();
    ASSERT_EQ(ch.RefreshDeviceEntity(), HCCL_SUCCESS); // 第一次提交：0x3000系释放，0x5000系接管
    EXPECT_EQ(g_refreshFreedPtrs.size(), 4U);

    // 第二次提交直接放行：0x5000系释放，0x6000系接管
    g_stagedAddrBase = 0x6000U;
    EXPECT_EQ(ch.RefreshDeviceEntity(), HCCL_SUCCESS);

    const void* firstGenPtrs[]
        = {reinterpret_cast<const void*>(0x3000U), reinterpret_cast<const void*>(0x3001U),
           reinterpret_cast<const void*>(0x3002U), reinterpret_cast<const void*>(0x3003U)};
    for (const void* oldPtr : firstGenPtrs) {
        EXPECT_TRUE(
            std::find(g_refreshFreedPtrs.begin(), g_refreshFreedPtrs.end(), oldPtr) != g_refreshFreedPtrs.end());
    }
    const void* secondGenPtrs[]
        = {reinterpret_cast<const void*>(0x5000U), reinterpret_cast<const void*>(0x5001U),
           reinterpret_cast<const void*>(0x5002U), reinterpret_cast<const void*>(0x5003U)};
    for (const void* secondPtr : secondGenPtrs) {
        EXPECT_TRUE(
            std::find(g_refreshFreedPtrs.begin(), g_refreshFreedPtrs.end(), secondPtr) != g_refreshFreedPtrs.end());
    }
    EXPECT_EQ(g_refreshFreedPtrs.size(), 8U);
    EXPECT_EQ(ch.entityResources_.localNotifies_.ptr(), reinterpret_cast<void*>(0x6000U));
    EXPECT_EQ(ch.entityResources_.remoteNotifies_.ptr(), reinterpret_cast<void*>(0x6001U));
    EXPECT_EQ(ch.entityResources_.localBuffers_.ptr(), reinterpret_cast<void*>(0x6002U));
    EXPECT_EQ(ch.entityResources_.remoteBuffers_.ptr(), reinterpret_cast<void*>(0x6003U));
    EXPECT_EQ(ch.entityResources_.sqContexts_.ptr(), reinterpret_cast<void*>(0x2000U));
    EXPECT_EQ(ch.entityResources_.entityMem_.ptr(), reinterpret_cast<void*>(0x2100U));
    EXPECT_EQ(ch.entityResources_.entity_.compatChannelHandle, g_publishedCompatHandle);
}

// 失败快速报错：拷贝序列为 sqContexts(D2D)→entity(H2D)，entity 步注入失败后直接返回错误，
// 不缓存旧代数据、不回滚（旧代内容已失效）；host 侧不退役不提交，staged 由 Refresh 栈对象析构兜底。
TEST_F(AicpuTsUrmaChannelTest, Ut_RefreshDeviceEntity_When_EntityCopyFail_Expect_FailFastNoRollback)
{
    HcommChannelDesc desc{};
    EndpointHandle ep = reinterpret_cast<EndpointHandle>(0x1);
    AicpuTsUrmaChannel ch(ep, desc, COMM_ENGINE_RESERVED);

    g_stagedAddrBase = 0x5000U;
    MOCKER_CPP(&AicpuTsUrmaChannel::H2DResPack, HcclResult(AicpuTsUrmaChannel::*)(std::vector<char>&))
        .expects(exactly(1))
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&AicpuChannelEntityResources::Build).expects(exactly(1)).will(invoke(StubRefreshBuildFillStaged));
    MOCKER(hrtFree).stubs().will(invoke(StubRecordHrtFree));
    MOCKER((Hccl::HrtMemcpy)).stubs().will(invoke(static_cast<HrtMemcpyType>(StubHrtMemcpySequenced)));
    SetupPublishedEntity(ch);

    g_refreshFreedPtrs.clear();
    g_memSyncCallCount = 0;
    g_memSyncFailAt = 2U; // 第 2 次调用 = entity H2D，注入失败
    g_memSyncCalls.clear();
    EXPECT_EQ(ch.RefreshDeviceEntity(), HCCL_E_INTERNAL);

    // 无回滚拷贝：序列止于 sqContexts 覆写 + entity(失败)，不再有后续设备拷贝
    ASSERT_EQ(g_memSyncCalls.size(), 2U);
    EXPECT_EQ(g_memSyncCalls[0].first, reinterpret_cast<void*>(0x2000U)); // sqContexts D2D 目标
    EXPECT_EQ(g_memSyncCalls[1].first, reinterpret_cast<void*>(0x2100U)); // entity H2D 目标

    // host 侧未提交：旧代表(0x3000系)仍被持有不释放（staged 自身 0x5000 系表随析构释放）
    const void* keptOldGenPtrs[]
        = {reinterpret_cast<const void*>(0x3000U), reinterpret_cast<const void*>(0x3001U),
           reinterpret_cast<const void*>(0x3002U), reinterpret_cast<const void*>(0x3003U)};
    for (const void* keptPtr : keptOldGenPtrs) {
        EXPECT_TRUE(
            std::find(g_refreshFreedPtrs.begin(), g_refreshFreedPtrs.end(), keptPtr) == g_refreshFreedPtrs.end());
    }
    EXPECT_EQ(ch.entityResources_.localNotifies_.ptr(), reinterpret_cast<void*>(0x3000U));
    EXPECT_EQ(ch.entityResources_.remoteNotifies_.ptr(), reinterpret_cast<void*>(0x3001U));
    EXPECT_EQ(ch.entityResources_.localBuffers_.ptr(), reinterpret_cast<void*>(0x3002U));
    EXPECT_EQ(ch.entityResources_.remoteBuffers_.ptr(), reinterpret_cast<void*>(0x3003U));
    EXPECT_EQ(ch.entityResources_.entity_.compatChannelHandle, g_publishedCompatHandle);
}

// 跨代 sqContexts 大小不一致：提交前拦截，无拷贝无释放，发布态全旧
TEST_F(AicpuTsUrmaChannelTest, Ut_RefreshDeviceEntity_When_StagedSqSizeMismatch_Expect_RejectAndNoCopy)
{
    HcommChannelDesc desc{};
    EndpointHandle ep = reinterpret_cast<EndpointHandle>(0x1);
    AicpuTsUrmaChannel ch(ep, desc, COMM_ENGINE_RESERVED);

    g_stagedAddrBase = 0x5000U;
    g_stagedSqContextsSize = 32U;
    MOCKER_CPP(&AicpuTsUrmaChannel::H2DResPack, HcclResult(AicpuTsUrmaChannel::*)(std::vector<char>&))
        .expects(exactly(1))
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&AicpuChannelEntityResources::Build).expects(exactly(1)).will(invoke(StubRefreshBuildFillStaged));
    MOCKER(hrtFree).stubs().will(invoke(StubRecordHrtFree));
    MOCKER((Hccl::HrtMemcpy)).stubs().will(invoke(static_cast<HrtMemcpyType>(StubHrtMemcpySequenced)));
    SetupPublishedEntity(ch);

    g_refreshFreedPtrs.clear();
    g_memSyncCallCount = 0U;
    g_memSyncFailAt = 0U;
    g_memSyncCalls.clear();
    EXPECT_EQ(ch.RefreshDeviceEntity(), HCCL_E_PARA);
    g_stagedSqContextsSize = 64U;

    // 无任何设备拷贝，不释放旧代/published，发布态全旧；
    // staged 自身 4 张表（owner=true）随析构释放属预期，不计入提交释放
    EXPECT_TRUE(g_memSyncCalls.empty());
    const void* oldGenPtrs[]
        = {reinterpret_cast<const void*>(0x3000U), reinterpret_cast<const void*>(0x3001U),
           reinterpret_cast<const void*>(0x3002U), reinterpret_cast<const void*>(0x3003U)};
    for (const void* oldPtr : oldGenPtrs) {
        EXPECT_TRUE(
            std::find(g_refreshFreedPtrs.begin(), g_refreshFreedPtrs.end(), oldPtr) == g_refreshFreedPtrs.end());
    }
    EXPECT_EQ(ch.entityResources_.sqContexts_.ptr(), reinterpret_cast<void*>(0x2000U));
    EXPECT_EQ(ch.entityResources_.entityMem_.ptr(), reinterpret_cast<void*>(0x2100U));
    EXPECT_EQ(ch.entityResources_.localNotifies_.ptr(), reinterpret_cast<void*>(0x3000U));
    EXPECT_EQ(ch.entityResources_.entity_.compatChannelHandle, g_publishedCompatHandle);
}
