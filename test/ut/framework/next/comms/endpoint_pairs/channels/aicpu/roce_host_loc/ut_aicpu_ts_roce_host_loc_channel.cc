/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "config_mgr/roce_port_binding_config.h"
#include "gtest/gtest.h"
#include "mockcpp/mokc.h"
#include <mockcpp/mockcpp.hpp>
#include <vector>
#include <iostream>
#include <cstring>
#include "aicpu_ts_roce_host_loc_channel.h"
#include "network_api_exception.h"
#include "../sockets/socket_mgr.h"
#include "roce_host_loc_connection.h"
#include "socket.h"
#include "orion_adapter_hccp.h"
#include "hccp.h"
#include "hccp_common.h"
#include "hcomm_c_adpt.h"
#include "adapter_rts_common.h"
#include "buffer/local_rdma_rma_buffer_v2.h"
#include "rdma_handle_manager.h"
#include "cpu_roce_endpoint.h"
#include "binary_stream.h"
#include "mem_device_pub.h"
#include "aicpu_res_package_helper.h"
#include "exchange_rdma_buffer_dto.h"
#include "channels/host/exchange_rdma_conn_dto.h"
#include "user_remote_mem_getter.h"
#include "acl/acl_rt.h"

#define private public

using namespace hcomm;

// HcommEndpointGet 的 void** 指针出参不能用 outBound（mockcpp 的 outBound 仅支持引用出参），
// 须用 invoke 桩函数回写出参
static void* g_roceV2StubEndpoint = nullptr;

static HcommResult StubRoceV2HcommEndpointGet(EndpointHandle /*endpointHandle*/, void** endpoint)
{
    *endpoint = g_roceV2StubEndpoint;
    return static_cast<HcommResult>(HCCL_SUCCESS);
}

class AicpuTsRoceHostLocChannelTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "AicpuTsRoceHostLocChannelTest tests set up." << std::endl; }

    static void TearDownTestCase() { std::cout << "AicpuTsRoceHostLocChannelTest tests tear down." << std::endl; }

    virtual void SetUp()
    {
        std::cout << "A Test case in AicpuTsRoceHostLocChannelTest SetUP" << std::endl;
        Hccl::DevType dev = Hccl::DevType::DEV_TYPE_950;
        MOCKER(Hccl::HrtGetDevice).stubs().will(returnValue(0));
        MOCKER(Hccl::HrtGetDeviceType).stubs().will(returnValue(dev));
        // hrtGetDeviceType（全局符号，CheckDevTypeSupport 调用）mock 为 950
        MOCKER(hrtGetDeviceType).stubs().will(invoke(+[](DevType& t) -> HcclResult {
            t = DevType::DEV_TYPE_950;
            return HCCL_SUCCESS;
        }));
        MOCKER(Hccl::HrtGetDevicePhyIdByUserDevId)
            .stubs()
            .with(mockcpp::any())
            .will(returnValue(static_cast<Hccl::DevId>(0)));
        RdmaHandle rdmaHandle = (void*)0x1000000;
        MOCKER(HcommEndpointStartListen).stubs().will(returnValue(static_cast<HcommResult>(HCCL_SUCCESS)));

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
        MOCKER(RaGetQpAttr).stubs().with(mockcpp::any(), mockcpp::any()).will(returnValue(0));
        MOCKER(RaSetQpAttrQos).stubs().with(mockcpp::any(), mockcpp::any()).will(returnValue(0));
        MOCKER(RaSetQpAttrTimeout).stubs().with(mockcpp::any(), mockcpp::any()).will(returnValue(0));
        MOCKER(RaSetQpAttrRetryCnt).stubs().with(mockcpp::any(), mockcpp::any()).will(returnValue(0));
        MOCKER_CPP(&AicpuTsRoceHostLocChannel::BuildNotifyValueBuffer).stubs().will(returnValue(HCCL_SUCCESS));

        EndpointDesc endpointDesc{};
        endpointDesc.protocol = COMM_PROTOCOL_ROCE;
        endpointDesc.commAddr.type = COMM_ADDR_TYPE_IP_V4;
        endpointDesc.commAddr.addr = localIp.GetBinaryAddress().addr;
        endpointDesc.loc.locType = ENDPOINT_LOC_TYPE_HOST;
        endpoint = std::make_unique<CpuRoceEndpoint>(endpointDesc);
        endpoint->Init(nullptr);
        endpointHandle = static_cast<EndpointHandle>(endpoint.get());

        // 基类 ParseInputParam 依赖：自由函数 hrt + endpoint 注册表查询（endpoint 为未注册的裸对象）。
        // HcommEndpointGet 的 void** 指针出参不能用 outBound（仅引用出参可用），改用 invoke 桩回写。
        g_roceV2StubEndpoint = static_cast<void*>(endpoint.get());
        MOCKER(hrtGetDevice).stubs().will(returnValue(HCCL_SUCCESS));
        MOCKER(hrtGetDevicePhyIdByIndex).stubs().will(returnValue(HCCL_SUCCESS));
        MOCKER(HcommEndpointGet).stubs().will(invoke(StubRoceV2HcommEndpointGet));

        EndpointDesc endpointDesc2;
        endpointDesc2.protocol = COMM_PROTOCOL_ROCE;
        endpointDesc2.commAddr.type = COMM_ADDR_TYPE_IP_V4;
        endpointDesc2.commAddr.addr = remoteIp.GetBinaryAddress().addr;
        endpointDesc2.loc.locType = ENDPOINT_LOC_TYPE_HOST;
        channelDesc.remoteEndpoint = endpointDesc2;
        channelDesc.notifyNum = 3;
        channelDesc.port = 60001;
        void* fsocket = static_cast<void*>(fakeSocket);
        channelDesc.socket = fsocket;

        localBufferPtr = std::make_shared<Hccl::Buffer>(666);
        localRdmaRmaBuffer = std::make_shared<Hccl::LocalRdmaRmaBuffer>(localBufferPtr, rdmaHandle);
        void* memHandle = static_cast<void*>(localRdmaRmaBuffer.get());
        channelDesc.memHandles = &memHandle;
        channelDesc.memHandleNum = 1;
        channelDesc.exchangeAllMems = false;
        MOCKER_CPP(&RocePortBindingConfig::Get).stubs().will(returnValue(HCCL_SUCCESS));
    }

    virtual void TearDown()
    {
        GlobalMockObject::verify();
        std::cout << "A Test case in AicpuTsRoceHostLocChannelTest TearDown" << std::endl;
        delete fakeSocket;
    }

    std::shared_ptr<Hccl::Buffer> localBufferPtr;
    std::shared_ptr<Hccl::LocalRdmaRmaBuffer> localRdmaRmaBuffer;
    std::unique_ptr<CpuRoceEndpoint> endpoint;
    EndpointHandle endpointHandle{};
    HcommChannelDesc channelDesc{};
    Hccl::Socket* fakeSocket;

    HcclResult BuildPortConnections(AicpuTsRoceHostLocChannel& channel, int lbMax, u32 devicePhyId = 3)
    {
        channel.local_.devicePhyId = devicePhyId;
        CHK_RET(channel.ParseInputParam());
        MOCKER(RaGetLbMax).stubs().with(mockcpp::any(), outBoundP(&lbMax)).will(returnValue(0));
        return channel.BuildConnection();
    }
};

TEST_F(AicpuTsRoceHostLocChannelTest, Ut_When_Normal_Init_Expect_HCCL_SUCCESS)
{
    std::cout << "Start Ut_When_Normal_Init_Expect_HCCL_SUCCESS" << std::endl;

    DevType devType = DevType::DEV_TYPE_950;
    MOCKER(hrtGetDeviceType).stubs().with(outBound(devType)).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&Hccl::Socket::GetAsyncStatus).stubs().will(returnValue((Hccl::SocketStatus)Hccl::SocketStatus::OK));
    MOCKER_CPP(&RoceHostLocConnection::CreateQp).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&RoceHostLocConnection::ModifyQp).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&AicpuTsRoceHostLocChannel::NotifyVecPack).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&AicpuTsRoceHostLocChannel::ConnVecPack).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&AicpuTsRoceHostLocChannel::BufferVecPack).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&AicpuTsRoceHostLocChannel::NotifyVecUnpack)
        .stubs()
        .with(mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&AicpuTsRoceHostLocChannel::ConnVecUnpackProc)
        .stubs()
        .with(mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&AicpuTsRoceHostLocChannel::RmtBufferVecUnpackProc)
        .stubs()
        .with(mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    // 本用例只验证状态机流转，数据交换细节由独立用例覆盖，与host侧用例保持一致mock掉ExchangeData
    MOCKER_CPP(&AicpuTsRoceHostLocChannel::ExchangeData).stubs().will(returnValue(HCCL_SUCCESS));

    // construct
    void* memHandle = static_cast<void*>(localRdmaRmaBuffer.get());
    channelDesc.memHandles = &memHandle;
    channelDesc.memHandleNum = 1;
    auto channel
        = std::make_unique<AicpuTsRoceHostLocChannel>(endpointHandle, channelDesc, CommEngine::COMM_ENGINE_AICPU);
    // Init
    EXPECT_EQ(channel->Init(), HCCL_SUCCESS);
    // connect
    hcomm::ChannelStatus status = channel->GetStatus();
    EXPECT_EQ(channel->rdmaStatus_, AicpuTsRoceHostLocChannel::RdmaStatus::SOCKET_OK);
    EXPECT_EQ(status, ChannelStatus::SOCKET_OK);
    status = channel->GetStatus();
    EXPECT_EQ(channel->rdmaStatus_, AicpuTsRoceHostLocChannel::RdmaStatus::QP_CREATED);
    EXPECT_EQ(status, ChannelStatus::SOCKET_OK);
    status = channel->GetStatus();
    EXPECT_EQ(channel->rdmaStatus_, AicpuTsRoceHostLocChannel::RdmaStatus::DATA_EXCHANGE);
    EXPECT_EQ(status, ChannelStatus::SOCKET_OK);
    channel->rmtConnDtos_.resize(channel->connections_.size());
    status = channel->GetStatus();
    EXPECT_EQ(channel->rdmaStatus_, AicpuTsRoceHostLocChannel::RdmaStatus::CONN_OK);
    EXPECT_EQ(status, ChannelStatus::READY);

    std::cout << "End Ut_When_Normal_Init_Expect_HCCL_SUCCESS" << std::endl;
}

TEST_F(AicpuTsRoceHostLocChannelTest, Ut_When_SocketTimeout_Expect_FAILED)
{
    void* memHandle = static_cast<void*>(localRdmaRmaBuffer.get());
    channelDesc.memHandles = &memHandle;
    channelDesc.memHandleNum = 1;
    auto channel
        = std::make_unique<AicpuTsRoceHostLocChannel>(endpointHandle, channelDesc, CommEngine::COMM_ENGINE_AICPU);
    EXPECT_EQ(channel->Init(), HCCL_SUCCESS);

    // 清理 SetUp 阶段的 socket 正常桩后注入超时；GetStatus 应收敛为 FAILED
    GlobalMockObject::verify();
    MOCKER_CPP(&Hccl::Socket::GetAsyncStatus)
        .stubs()
        .will(returnValue(Hccl::SocketStatus(Hccl::SocketStatus::TIMEOUT)))
        .then(returnValue(Hccl::SocketStatus(Hccl::SocketStatus::OK)));
    EXPECT_EQ(channel->GetStatus(), ChannelStatus::FAILED);
    EXPECT_EQ(channel->GetStatus(), ChannelStatus::FAILED);
    EXPECT_EQ(channel->rdmaStatus_, AicpuTsRoceHostLocChannel::RdmaStatus::INIT);
}

TEST_F(AicpuTsRoceHostLocChannelTest, Ut_When_GetNotifyNum_Expect_Correct)
{
    std::cout << "Start Ut_When_GetNotifyNum_Expect_Correct" << std::endl;
    void* memHandle = static_cast<void*>(localRdmaRmaBuffer.get());
    channelDesc.memHandles = &memHandle;
    channelDesc.memHandleNum = 1;
    auto channel
        = std::make_unique<AicpuTsRoceHostLocChannel>(endpointHandle, channelDesc, CommEngine::COMM_ENGINE_AICPU);
    channel->Init();

    uint32_t notifyNum = 0;
    HcclResult ret = channel->GetNotifyNum(&notifyNum);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(notifyNum, channelDesc.notifyNum);

    std::cout << "End Ut_When_GetNotifyNum_Expect_Correct" << std::endl;
}

// BuildNotify 不再要求 notifyNum 必须等于 3，取 0 时 Init 不报错
TEST_F(AicpuTsRoceHostLocChannelTest, Ut_BuildNotify_When_NotifyNumZero_Expect_InitSuccess)
{
    void* memHandle = static_cast<void*>(localRdmaRmaBuffer.get());
    channelDesc.memHandles = &memHandle;
    channelDesc.memHandleNum = 1;
    channelDesc.notifyNum = 0;
    auto channel
        = std::make_unique<AicpuTsRoceHostLocChannel>(endpointHandle, channelDesc, CommEngine::COMM_ENGINE_AICPU);
    EXPECT_EQ(channel->Init(), HCCL_SUCCESS);

    uint32_t notifyNum = 1; // 初值取非期望值，排除未写入即通过的假阳性
    EXPECT_EQ(channel->GetNotifyNum(&notifyNum), HCCL_SUCCESS);
    EXPECT_EQ(notifyNum, 0U);
    EXPECT_TRUE(channel->local_.notifies.empty());
}

// BuildNotify 不再要求 notifyNum 必须等于 3，大于 3 时按传入值创建 notify
TEST_F(AicpuTsRoceHostLocChannelTest, Ut_BuildNotify_When_NotifyNumGreaterThanThree_Expect_InitSuccess)
{
    void* memHandle = static_cast<void*>(localRdmaRmaBuffer.get());
    channelDesc.memHandles = &memHandle;
    channelDesc.memHandleNum = 1;
    channelDesc.notifyNum = 5;
    auto channel
        = std::make_unique<AicpuTsRoceHostLocChannel>(endpointHandle, channelDesc, CommEngine::COMM_ENGINE_AICPU);
    EXPECT_EQ(channel->Init(), HCCL_SUCCESS);

    uint32_t notifyNum = 0;
    EXPECT_EQ(channel->GetNotifyNum(&notifyNum), HCCL_SUCCESS);
    EXPECT_EQ(notifyNum, 5U);
    EXPECT_EQ(channel->local_.notifies.size(), 5U);
}

// notifyNum 非 3 且多 QP 时，物理 notify 数按连接数扩展（4 * 2 = 8），GetNotifyNum 仍返回逻辑数 4
TEST_F(AicpuTsRoceHostLocChannelTest, Ut_BuildNotify_When_NotifyNumFourAndTwoQp_Expect_ExpandedByConnNum)
{
    void* memHandle = static_cast<void*>(localRdmaRmaBuffer.get());
    channelDesc.memHandles = &memHandle;
    channelDesc.memHandleNum = 1;
    channelDesc.notifyNum = 4;
    channelDesc.roceAttr.queueNum = 2;
    auto channel
        = std::make_unique<AicpuTsRoceHostLocChannel>(endpointHandle, channelDesc, CommEngine::COMM_ENGINE_AICPU);
    EXPECT_EQ(channel->Init(), HCCL_SUCCESS);

    uint32_t notifyNum = 0;
    EXPECT_EQ(channel->GetNotifyNum(&notifyNum), HCCL_SUCCESS);
    EXPECT_EQ(notifyNum, 4U);
    EXPECT_EQ(channel->local_.notifies.size(), 8U);
}

TEST_F(AicpuTsRoceHostLocChannelTest, Ut_When_GetBufferNum_Expect_Correct)
{
    std::cout << "Start Ut_When_GetBufferNum_Expect_Correct" << std::endl;
    void* memHandle = static_cast<void*>(localRdmaRmaBuffer.get());
    channelDesc.memHandles = &memHandle;
    channelDesc.memHandleNum = 1;
    auto channel
        = std::make_unique<AicpuTsRoceHostLocChannel>(endpointHandle, channelDesc, CommEngine::COMM_ENGINE_AICPU);
    channel->Init();

    uint32_t bufferNum = 0;
    HcclResult ret = channel->GetBufferNum(&bufferNum);
    EXPECT_EQ(ret, HCCL_SUCCESS);

    std::cout << "End Ut_When_GetBufferNum_Expect_Correct" << std::endl;
}

TEST_F(AicpuTsRoceHostLocChannelTest, Ut_When_Describe_Expect_NotEmpty)
{
    std::cout << "Start Ut_When_Describe_Expect_NotEmpty" << std::endl;
    void* memHandle = static_cast<void*>(localRdmaRmaBuffer.get());
    channelDesc.memHandles = &memHandle;
    channelDesc.memHandleNum = 1;
    auto channel
        = std::make_unique<AicpuTsRoceHostLocChannel>(endpointHandle, channelDesc, CommEngine::COMM_ENGINE_AICPU);
    channel->Init();

    std::string desc = channel->Describe();
    std::cout << desc << std::endl;

    std::cout << "End Ut_When_Describe_Expect_NotEmpty" << std::endl;
}

TEST_F(AicpuTsRoceHostLocChannelTest, Ut_When_GetQpNum_Expect_Success)
{
    std::cout << "Start Ut_When_GetQpNum_Expect_Success" << std::endl;
    void* memHandle = static_cast<void*>(localRdmaRmaBuffer.get());
    channelDesc.memHandles = &memHandle;
    channelDesc.memHandleNum = 1;
    auto channel
        = std::make_unique<AicpuTsRoceHostLocChannel>(endpointHandle, channelDesc, CommEngine::COMM_ENGINE_AICPU);
    channel->Init();

    uint32_t qpNum = 0;
    HcclResult ret = channel->GetQpNum(&qpNum);
    EXPECT_EQ(ret, HCCL_SUCCESS);

    std::cout << "End Ut_When_GetQpNum_Expect_Success" << std::endl;
}

TEST_F(AicpuTsRoceHostLocChannelTest, Ut_When_BuildSocket_NullSocket_Expect_Success)
{
    std::cout << "Start Ut_When_BuildSocket_NullSocket_Expect_Success" << std::endl;
    channelDesc.socket = nullptr;
    channelDesc.port = 0;
    void* memHandle = static_cast<void*>(localRdmaRmaBuffer.get());
    channelDesc.memHandles = &memHandle;
    channelDesc.memHandleNum = 1;
    auto channel
        = std::make_unique<AicpuTsRoceHostLocChannel>(endpointHandle, channelDesc, CommEngine::COMM_ENGINE_AICPU);
    MOCKER_CPP(&hcomm::SocketMgr::GetSocket)
        .stubs()
        .with(mockcpp::any(), outBound(fakeSocket))
        .will(returnValue(HCCL_SUCCESS));
    EXPECT_EQ(channel->Init(), HCCL_SUCCESS);
    std::cout << "End Ut_When_BuildSocket_NullSocket_Expect_Success" << std::endl;
}

TEST_F(AicpuTsRoceHostLocChannelTest, Ut_When_ModifyQp_Expect_Success)
{
    std::cout << "Start Ut_When_ModifyQp_Expect_Success" << std::endl;
    void* memHandle = static_cast<void*>(localRdmaRmaBuffer.get());
    channelDesc.memHandles = &memHandle;
    channelDesc.memHandleNum = 1;
    auto channel
        = std::make_unique<AicpuTsRoceHostLocChannel>(endpointHandle, channelDesc, CommEngine::COMM_ENGINE_AICPU);
    channel->Init();
    MOCKER_CPP(&RoceHostLocConnection::ParseRmtExchangeDto).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&RoceHostLocConnection::ModifyQp).stubs().will(returnValue(HCCL_SUCCESS));
    HcclResult ret = channel->ModifyQp();
    EXPECT_EQ(ret, HCCL_SUCCESS);
    std::cout << "End Ut_When_ModifyQp_Expect_Success" << std::endl;
}

// AICPU host-loc 通道已不构建设备实体：slab 三段式（Build/PreAlloc/Fill）已随本 PR 收归 AIV 专属基类实现，
// IChannelEntity 基类默认实现统一返回 HCCL_E_NOT_SUPPORT（AicpuTsChannelEntity 不覆写），Clean 亦不再
// 释放设备实体。以下两条用例固化该契约，防止 kind 分派或基类拆分回归时静默通过。
TEST_F(AicpuTsRoceHostLocChannelTest, Ut_When_BuildChannelEntityToDevice_Expect_NotSupport)
{
    std::cout << "Start Ut_When_BuildChannelEntityToDevice_Expect_NotSupport" << std::endl;
    void* memHandle = static_cast<void*>(localRdmaRmaBuffer.get());
    channelDesc.memHandles = &memHandle;
    channelDesc.memHandleNum = 1;
    auto channel
        = std::make_unique<AicpuTsRoceHostLocChannel>(endpointHandle, channelDesc, CommEngine::COMM_ENGINE_AICPU);
    channel->Init();

    IChannelEntity* entity = channel->GetChannelEntity();
    ASSERT_NE(entity, nullptr);
    void* devChannelEntityPtr = nullptr;
    EXPECT_EQ(entity->BuildChannelEntityToDevice(&devChannelEntityPtr), HCCL_E_NOT_SUPPORT);
    EXPECT_EQ(entity->PreAllocChannelEntityToDevice(&devChannelEntityPtr), HCCL_E_NOT_SUPPORT);
    EXPECT_EQ(entity->FillChannelEntityToDevice(), HCCL_E_NOT_SUPPORT);
    EXPECT_EQ(devChannelEntityPtr, nullptr);
    EXPECT_FALSE(entity->IsDeviceEntityReady());

    std::cout << "End Ut_When_BuildChannelEntityToDevice_Expect_NotSupport" << std::endl;
}

// 改写自原 Ut_When_Clean_FreesSlab_CanRebuild：Clean 不再释放/重建 slab，改为断言 Clean 成功且
// 实体保持未就绪、可重复调用，覆盖设备实体生命周期断言在新契约下的等价语义。
TEST_F(AicpuTsRoceHostLocChannelTest, Ut_When_Clean_Expect_Success_EntityKeepUnbuilt)
{
    std::cout << "Start Ut_When_Clean_Expect_Success_EntityKeepUnbuilt" << std::endl;
    void* memHandle = static_cast<void*>(localRdmaRmaBuffer.get());
    channelDesc.memHandles = &memHandle;
    channelDesc.memHandleNum = 1;
    auto channel
        = std::make_unique<AicpuTsRoceHostLocChannel>(endpointHandle, channelDesc, CommEngine::COMM_ENGINE_AICPU);
    channel->Init();

    EXPECT_EQ(channel->Clean(), HCCL_SUCCESS);
    IChannelEntity* entity = channel->GetChannelEntity();
    ASSERT_NE(entity, nullptr);
    EXPECT_FALSE(entity->IsDeviceEntityReady());
    // 重复 Clean 依旧成功（对应旧用例 Clean 后可重建/可继续使用的语义）
    EXPECT_EQ(channel->Clean(), HCCL_SUCCESS);
    EXPECT_FALSE(entity->IsDeviceEntityReady());

    std::cout << "End Ut_When_Clean_Expect_Success_EntityKeepUnbuilt" << std::endl;
}

TEST_F(AicpuTsRoceHostLocChannelTest, Ut_When_GetRemoteMem_NonEmpty_Expect_Success)
{
    std::cout << "Start Ut_When_GetRemoteMem_NonEmpty_Expect_Success" << std::endl;
    void* memHandle = static_cast<void*>(localRdmaRmaBuffer.get());
    channelDesc.memHandles = &memHandle;
    channelDesc.memHandleNum = 1;
    auto channel
        = std::make_unique<AicpuTsRoceHostLocChannel>(endpointHandle, channelDesc, CommEngine::COMM_ENGINE_AICPU);
    channel->Init();
    channel->rmtRmaBuffers_.push_back(std::make_unique<Hccl::RemoteRdmaRmaBuffer>((void*)0x1000000));
    CommMem* remoteMem = nullptr;
    uint32_t memNum = 0;
    char** memInfos = nullptr;
    HcclResult ret = channel->GetRemoteMems(&memNum, &remoteMem, &memInfos);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(memNum, 1u);
    std::cout << "End Ut_When_GetRemoteMems_NonEmpty_Expect_Success" << std::endl;
}

TEST_F(AicpuTsRoceHostLocChannelTest, Ut_When_GetRemoteMems_CacheValid_Expect_Success)
{
    std::cout << "Start Ut_When_GetRemoteMems_CacheValid_Expect_Success" << std::endl;
    void* memHandle = static_cast<void*>(localRdmaRmaBuffer.get());
    channelDesc.memHandles = &memHandle;
    channelDesc.memHandleNum = 1;
    auto channel
        = std::make_unique<AicpuTsRoceHostLocChannel>(endpointHandle, channelDesc, CommEngine::COMM_ENGINE_AICPU);
    channel->Init();
    channel->rmtRmaBuffers_.push_back(std::make_unique<Hccl::RemoteRdmaRmaBuffer>((void*)0x1000000));
    channel->rmtRmaBuffers_.push_back(std::make_unique<Hccl::RemoteRdmaRmaBuffer>((void*)0x2000000));
    CommMem* remoteMem = nullptr;
    char** memInfos = nullptr;
    uint32_t memNum = 0;
    HcclResult ret = channel->GetRemoteMems(&memNum, &remoteMem, &memInfos);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    ret = channel->GetRemoteMems(&memNum, &remoteMem, &memInfos);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    std::cout << "End Ut_When_GetRemoteMems_CacheValid_Expect_Success" << std::endl;
}

TEST_F(AicpuTsRoceHostLocChannelTest, Ut_When_GetRemoteMems_NullPtr_Expect_Error)
{
    std::cout << "Start Ut_When_GetRemoteMems_NullPtr_Expect_Error" << std::endl;
    void* memHandle = static_cast<void*>(localRdmaRmaBuffer.get());
    channelDesc.memHandles = &memHandle;
    channelDesc.memHandleNum = 1;
    auto channel
        = std::make_unique<AicpuTsRoceHostLocChannel>(endpointHandle, channelDesc, CommEngine::COMM_ENGINE_AICPU);
    channel->Init();
    char** memInfos = nullptr;
    uint32_t memNum = 0;
    HcclResult ret = channel->GetRemoteMems(&memNum, nullptr, &memInfos);
    EXPECT_NE(ret, HCCL_SUCCESS);
    CommMem* remoteMem = nullptr;
    ret = channel->GetRemoteMems(&memNum, &remoteMem, nullptr);
    EXPECT_NE(ret, HCCL_SUCCESS);
    ret = channel->GetRemoteMems(nullptr, &remoteMem, &memInfos);
    EXPECT_NE(ret, HCCL_SUCCESS);
    std::cout << "End Ut_When_GetRemoteMems_NullPtr_Expect_Error" << std::endl;
}

TEST_F(AicpuTsRoceHostLocChannelTest, Ut_When_GetRemoteMems_Empty_Expect_Success)
{
    std::cout << "Start Ut_When_GetRemoteMems_Empty_Expect_Success" << std::endl;
    void* memHandle = static_cast<void*>(localRdmaRmaBuffer.get());
    channelDesc.memHandles = &memHandle;
    channelDesc.memHandleNum = 1;
    auto channel
        = std::make_unique<AicpuTsRoceHostLocChannel>(endpointHandle, channelDesc, CommEngine::COMM_ENGINE_AICPU);
    channel->Init();
    channel->rmtRmaBuffers_.clear();
    CommMem* remoteMem = nullptr;
    char** memInfos = nullptr;
    uint32_t memNum = 0;
    HcclResult ret = channel->GetRemoteMems(&memNum, &remoteMem, &memInfos);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(memNum, 0U);
    std::cout << "End Ut_When_GetRemoteMems_Empty_Expect_Success" << std::endl;
}

TEST_F(AicpuTsRoceHostLocChannelTest, Ut_When_GetLocalNotifyUniqueIds_Expect_NotEmpty)
{
    std::cout << "Start Ut_When_GetLocalNotifyUniqueIds_Expect_NotEmpty" << std::endl;
    void* memHandle = static_cast<void*>(localRdmaRmaBuffer.get());
    channelDesc.memHandles = &memHandle;
    channelDesc.memHandleNum = 1;
    auto channel
        = std::make_unique<AicpuTsRoceHostLocChannel>(endpointHandle, channelDesc, CommEngine::COMM_ENGINE_AICPU);
    channel->Init();
    auto result = channel->GetLocalNotifyUniqueIds();
    EXPECT_GT(result.size(), 0u);
    std::cout << "End Ut_When_GetLocalNotifyUniqueIds_Expect_NotEmpty" << std::endl;
}

TEST_F(AicpuTsRoceHostLocChannelTest, Ut_When_GetRemoteNotifyUniqueIds_Expect_NotEmpty)
{
    std::cout << "Start Ut_When_GetRemoteNotifyUniqueIds_Expect_NotEmpty" << std::endl;
    void* memHandle = static_cast<void*>(localRdmaRmaBuffer.get());
    channelDesc.memHandles = &memHandle;
    channelDesc.memHandleNum = 1;
    auto channel
        = std::make_unique<AicpuTsRoceHostLocChannel>(endpointHandle, channelDesc, CommEngine::COMM_ENGINE_AICPU);
    channel->Init();
    channel->remoteNotifies_.push_back(std::make_unique<Hccl::RemoteRdmaRmaBuffer>((void*)0x1000000));
    auto result = channel->GetRemoteNotifyUniqueIds();
    EXPECT_GT(result.size(), 0u);
    std::cout << "End Ut_When_GetRemoteNotifyUniqueIds_Expect_NotEmpty" << std::endl;
}

TEST_F(AicpuTsRoceHostLocChannelTest, Ut_When_GetNotifyValueBufferUniqueIds_Expect_NotEmpty)
{
    std::cout << "Start Ut_When_GetNotifyValueBufferUniqueIds_Expect_NotEmpty" << std::endl;
    void* memHandle = static_cast<void*>(localRdmaRmaBuffer.get());
    channelDesc.memHandles = &memHandle;
    channelDesc.memHandleNum = 1;
    auto channel
        = std::make_unique<AicpuTsRoceHostLocChannel>(endpointHandle, channelDesc, CommEngine::COMM_ENGINE_AICPU);
    channel->Init();
    // BuildNotifyValueBuffer is mocked in SetUp, so create notifyValueBuffer_ here
    channel->notifyValueBuffer_ = std::make_unique<Hccl::LocalRdmaRmaBuffer>(localBufferPtr, (void*)0x1000000);
    auto result = channel->GetNotifyValueBufferUniqueIds();
    EXPECT_GT(result.size(), 0u);
    std::cout << "End Ut_When_GetNotifyValueBufferUniqueIds_Expect_NotEmpty" << std::endl;
}

TEST_F(AicpuTsRoceHostLocChannelTest, Ut_When_GetLocBufferUniqueIds_Expect_NotEmpty)
{
    std::cout << "Start Ut_When_GetLocBufferUniqueIds_Expect_NotEmpty" << std::endl;
    void* memHandle = static_cast<void*>(localRdmaRmaBuffer.get());
    channelDesc.memHandles = &memHandle;
    channelDesc.memHandleNum = 1;
    auto channel
        = std::make_unique<AicpuTsRoceHostLocChannel>(endpointHandle, channelDesc, CommEngine::COMM_ENGINE_AICPU);
    channel->Init();
    auto result = channel->GetLocBufferUniqueIds();
    EXPECT_GT(result.size(), 0u);
    std::cout << "End Ut_When_GetLocBufferUniqueIds_Expect_NotEmpty" << std::endl;
}

TEST_F(AicpuTsRoceHostLocChannelTest, Ut_When_GetLocBufferUniqueIds_NullBuffer_Expect_NotEmpty)
{
    std::cout << "Start Ut_When_GetLocBufferUniqueIds_NullBuffer_Expect_NotEmpty" << std::endl;
    void* memHandle = static_cast<void*>(localRdmaRmaBuffer.get());
    channelDesc.memHandles = &memHandle;
    channelDesc.memHandleNum = 1;
    auto channel
        = std::make_unique<AicpuTsRoceHostLocChannel>(endpointHandle, channelDesc, CommEngine::COMM_ENGINE_AICPU);
    channel->Init();
    channel->localRmaBuffers_.push_back(nullptr);
    channel->bufferNum_ = channel->localRmaBuffers_.size();
    auto result = channel->GetLocBufferUniqueIds();
    EXPECT_GT(result.size(), 0u);
    std::cout << "End Ut_When_GetLocBufferUniqueIds_NullBuffer_Expect_NotEmpty" << std::endl;
}

TEST_F(AicpuTsRoceHostLocChannelTest, Ut_When_GetRmtBufferUniqueIds_Expect_NotEmpty)
{
    std::cout << "Start Ut_When_GetRmtBufferUniqueIds_Expect_NotEmpty" << std::endl;
    void* memHandle = static_cast<void*>(localRdmaRmaBuffer.get());
    channelDesc.memHandles = &memHandle;
    channelDesc.memHandleNum = 1;
    auto channel
        = std::make_unique<AicpuTsRoceHostLocChannel>(endpointHandle, channelDesc, CommEngine::COMM_ENGINE_AICPU);
    channel->Init();
    channel->rmtRmaBuffers_.push_back(std::make_unique<Hccl::RemoteRdmaRmaBuffer>((void*)0x1000000));
    auto result = channel->GetRmtBufferUniqueIds();
    EXPECT_GT(result.size(), 0u);
    std::cout << "End Ut_When_GetRmtBufferUniqueIds_Expect_NotEmpty" << std::endl;
}

TEST_F(AicpuTsRoceHostLocChannelTest, Ut_When_GetRmtBufferUniqueIds_NullBuffer_Expect_NotEmpty)
{
    std::cout << "Start Ut_When_GetRmtBufferUniqueIds_NullBuffer_Expect_NotEmpty" << std::endl;
    void* memHandle = static_cast<void*>(localRdmaRmaBuffer.get());
    channelDesc.memHandles = &memHandle;
    channelDesc.memHandleNum = 1;
    auto channel
        = std::make_unique<AicpuTsRoceHostLocChannel>(endpointHandle, channelDesc, CommEngine::COMM_ENGINE_AICPU);
    channel->Init();
    channel->rmtRmaBuffers_.push_back(nullptr);
    auto result = channel->GetRmtBufferUniqueIds();
    EXPECT_GT(result.size(), 0u);
    std::cout << "End Ut_When_GetRmtBufferUniqueIds_NullBuffer_Expect_NotEmpty" << std::endl;
}

TEST_F(AicpuTsRoceHostLocChannelTest, Ut_When_GetConnUniqueIds_Expect_NotEmpty)
{
    std::cout << "Start Ut_When_GetConnUniqueIds_Expect_NotEmpty" << std::endl;
    void* memHandle = static_cast<void*>(localRdmaRmaBuffer.get());
    channelDesc.memHandles = &memHandle;
    channelDesc.memHandleNum = 1;
    auto channel
        = std::make_unique<AicpuTsRoceHostLocChannel>(endpointHandle, channelDesc, CommEngine::COMM_ENGINE_AICPU);
    channel->Init();
    auto result = channel->GetConnUniqueIds();
    EXPECT_GT(result.size(), 0u);
    std::cout << "End Ut_When_GetConnUniqueIds_Expect_NotEmpty" << std::endl;
}

TEST_F(AicpuTsRoceHostLocChannelTest, Ut_When_GetUniqueId_Expect_NotEmpty)
{
    std::cout << "Start Ut_When_GetUniqueId_Expect_NotEmpty" << std::endl;
    void* memHandle = static_cast<void*>(localRdmaRmaBuffer.get());
    channelDesc.memHandles = &memHandle;
    channelDesc.memHandleNum = 1;
    channelDesc.roceAttr.qpThreshold = 0xFFFFFFFF;
    auto channel
        = std::make_unique<AicpuTsRoceHostLocChannel>(endpointHandle, channelDesc, CommEngine::COMM_ENGINE_AICPU);
    channel->Init();
    channel->channelStatus_ = ChannelStatus::READY;
    channel->rmtRmaBuffers_.push_back(std::make_unique<Hccl::RemoteRdmaRmaBuffer>((void*)0x1000000));
    // BuildNotifyValueBuffer is mocked in SetUp, so create notifyValueBuffer_ here
    channel->notifyValueBuffer_ = std::make_unique<Hccl::LocalRdmaRmaBuffer>(localBufferPtr, (void*)0x1000000);
    auto result = channel->GetUniqueId();
    EXPECT_GT(result.size(), 0u);

    Hccl::BinaryStream binaryStream(result);
    u32 type = 0;
    u32 notifyNum = 0;
    u32 bufferNum = 0;
    u32 connNum = 0;
    u32 qpThreshold = 0;
    binaryStream >> type;
    binaryStream >> notifyNum;
    binaryStream >> bufferNum;
    binaryStream >> connNum;
    binaryStream >> qpThreshold;
    EXPECT_EQ(qpThreshold, 0xFFFFFFFF);
    std::cout << "End Ut_When_GetUniqueId_Expect_NotEmpty" << std::endl;
}

TEST_F(AicpuTsRoceHostLocChannelTest, Ut_BuildConnection_SrcPortList_Expect_PerQpDeepCopiedPorts)
{
    uint16_t srcPorts[] = {10001, 10002};
    channelDesc.roceAttr.queueNum = 2;
    channelDesc.roceAttr.srcPortList = srcPorts;
    channelDesc.exchangeAllMems = false;
    auto channel
        = std::make_unique<AicpuTsRoceHostLocChannel>(endpointHandle, channelDesc, CommEngine::COMM_ENGINE_AICPU);
    srcPorts[0] = 20001;
    srcPorts[1] = 20002;
    channel->local_.socket = fakeSocket;
    channel->local_.rdmaHandle = reinterpret_cast<void*>(0x1000000);

    EXPECT_EQ(channel->BuildConnection(), HCCL_SUCCESS);
    ASSERT_EQ(channel->connections_.size(), 2);
    EXPECT_EQ(channel->connections_[0]->GetQpInfo().udpSport, 10001);
    EXPECT_EQ(channel->connections_[1]->GetQpInfo().udpSport, 10002);
}

TEST_F(AicpuTsRoceHostLocChannelTest, Ut_BuildConnection_Expect_PerQpPorts)
{
    const uint16_t expectedNet[] = {1, 33, 1, 33};
    uint16_t srcPorts[] = {10001, 10002, 10003, 10004};
    channelDesc.roceAttr.srcPortList = srcPorts;
    const struct {
        u32 queueNum;
        int lbMax;
        std::vector<uint16_t> busPorts;
        HcclResult result;
        std::vector<int> expectedBus;
        CommEngine engine = COMM_ENGINE_AICPU;
        u32 devicePhyId = 3;
    } cases[] = {
        {4, 5, {2, 0, 3}, HCCL_SUCCESS, {2, 0, 3, 2}},
        {4, 4, {2, 4, 3}, HCCL_E_PARA, {}},
        {3, 2, {}, HCCL_SUCCESS, {0, 1, 0}},
        {1, 0, {1}, HCCL_SUCCESS, {-1}},
        {0, 4, {3, 4}, HCCL_SUCCESS, {3}},
        {0, 4, {4, 3}, HCCL_E_PARA, {}},
        {1, 2, {}, HCCL_SUCCESS, {1}, COMM_ENGINE_AICPU, 9},
        {1, 2, {}, HCCL_SUCCESS, {0}, COMM_ENGINE_AICPU_TS, 8},
        {1, 2, {}, HCCL_SUCCESS, {1}, COMM_ENGINE_AICPU_TS, 9},
        {1, 2, {1}, HCCL_SUCCESS, {1}, COMM_ENGINE_AICPU_TS, 8},
        {1, 2, {1, 2}, HCCL_SUCCESS, {1}, COMM_ENGINE_AICPU_TS, 8},
        {1, 1, {}, HCCL_SUCCESS, {-1}, COMM_ENGINE_AICPU_TS},
        {3, 2, {}, HCCL_SUCCESS, {0, 1, 0}, COMM_ENGINE_AICPU_TS},
        {2, 2, {1, 0}, HCCL_SUCCESS, {1, 0}, COMM_ENGINE_AICPU_TS},
    };
    for (const auto& tc : cases) {
        SCOPED_TRACE(
            testing::Message() << "engine=" << tc.engine << " devicePhyId=" << tc.devicePhyId
                               << " queueNum=" << tc.queueNum << " lbMax=" << tc.lbMax
                               << " busPorts=" << testing::PrintToString(tc.busPorts));
        MOCKER(RaGetLbMax).reset();
        MOCKER_CPP(&RocePortBindingConfig::Get).reset();
        const std::vector<uint16_t> netPorts{0, 32};
        MOCKER_CPP(&RocePortBindingConfig::Get)
            .expects(once())
            .with(mockcpp::any(), outBound(netPorts), outBound(tc.busPorts))
            .will(returnValue(HCCL_SUCCESS));
        channelDesc.roceAttr.queueNum = tc.queueNum;
        AicpuTsRoceHostLocChannel channel(endpointHandle, channelDesc, tc.engine);
        ASSERT_EQ(BuildPortConnections(channel, tc.lbMax, tc.devicePhyId), tc.result);
        ASSERT_EQ(channel.connections_.size(), tc.expectedBus.size());
        for (size_t i = 0; i < tc.expectedBus.size(); ++i) {
            const auto& conn = channel.connections_[i];
            EXPECT_EQ(conn->GetQpInfo().lagPort, expectedNet[i]);
            EXPECT_EQ(conn->GetQpInfo().lbValue, tc.expectedBus[i]);
            EXPECT_EQ(conn->GetQpInfo().udpSport, tc.queueNum == 0 ? 0 : srcPorts[i]);
        }
    }
}

TEST_F(AicpuTsRoceHostLocChannelTest, Ut_BuildConnection_TsAutoBusPort_Expect_SamePolicyAcrossEndpointLocations)
{
    const struct {
        bool exchangeAllMems;
        EndpointLocType localType;
        EndpointLocType remoteType;
        u32 queueNum;
        int expectedLb;
    } cases[] = {
        {false, ENDPOINT_LOC_TYPE_HOST, ENDPOINT_LOC_TYPE_HOST, 1, 1},
        {true, ENDPOINT_LOC_TYPE_HOST, ENDPOINT_LOC_TYPE_HOST, 1, -1},
        {false, ENDPOINT_LOC_TYPE_DEVICE, ENDPOINT_LOC_TYPE_HOST, 1, 1},
        {false, ENDPOINT_LOC_TYPE_HOST, ENDPOINT_LOC_TYPE_DEVICE, 1, 1},
        {false, ENDPOINT_LOC_TYPE_HOST, ENDPOINT_LOC_TYPE_HOST, 0, -1},
        {false, ENDPOINT_LOC_TYPE_HOST, ENDPOINT_LOC_TYPE_HOST, 0xFFFFFFFF, -1},
    };
    int lbMax = 2;
    MOCKER(RaGetLbMax).stubs().with(mockcpp::any(), outBoundP(&lbMax)).will(returnValue(0));
    for (const auto& tc : cases) {
        SCOPED_TRACE(
            testing::Message() << "exchangeAllMems=" << tc.exchangeAllMems << " localType=" << tc.localType
                               << " remoteType=" << tc.remoteType << " queueNum=" << tc.queueNum);
        channelDesc.exchangeAllMems = tc.exchangeAllMems;
        channelDesc.remoteEndpoint.loc.locType = tc.remoteType;
        channelDesc.roceAttr.queueNum = tc.queueNum;
        AicpuTsRoceHostLocChannel channel(endpointHandle, channelDesc, COMM_ENGINE_AICPU_TS);
        channel.local_.devicePhyId = 9;
        ASSERT_EQ(channel.ParseInputParam(), HCCL_SUCCESS);
        channel.local_.ep.loc.locType = tc.localType;
        ASSERT_EQ(channel.BuildConnection(), HCCL_SUCCESS);
        ASSERT_EQ(channel.connections_.size(), 1U);
        EXPECT_EQ(channel.connections_[0]->GetQpInfo().lbValue, tc.expectedLb);
    }
}

TEST_F(AicpuTsRoceHostLocChannelTest, Ut_ParseInputParam_When_PortConfigFails_Expect_PropagateError)
{
    MOCKER_CPP(&RocePortBindingConfig::Get).reset();
    MOCKER_CPP(&RocePortBindingConfig::Get).expects(once()).will(returnValue(HCCL_E_PARA));
    AicpuTsRoceHostLocChannel channel(endpointHandle, channelDesc, COMM_ENGINE_AICPU);
    channel.local_.devicePhyId = 3;
    EXPECT_EQ(channel.ParseInputParam(), HCCL_E_PARA);
}

TEST_F(AicpuTsRoceHostLocChannelTest, Ut_BuildConnection_ExchangeAllMems_Expect_SrcPortsDisabled)
{
    MOCKER_CPP(&RocePortBindingConfig::Get).reset();
    MOCKER_CPP(&RocePortBindingConfig::Get).expects(never());
    uint16_t srcPorts[] = {10001, 10002};
    channelDesc.roceAttr.queueNum = 2;
    channelDesc.roceAttr.srcPortList = srcPorts;
    channelDesc.exchangeAllMems = true;
    auto channel
        = std::make_unique<AicpuTsRoceHostLocChannel>(endpointHandle, channelDesc, CommEngine::COMM_ENGINE_AICPU);
    ASSERT_EQ(BuildPortConnections(*channel, 0), HCCL_SUCCESS);
    ASSERT_EQ(channel->connections_.size(), 2);
    EXPECT_EQ(channel->connections_[0]->GetQpInfo().udpSport, 0);
    EXPECT_EQ(channel->connections_[1]->GetQpInfo().udpSport, 0);
}

TEST_F(AicpuTsRoceHostLocChannelTest, Ut_BuildConnection_InvalidQueueNum_Expect_SingleQpWithoutSrcPort)
{
    int lbMax = 4;
    MOCKER(RaGetLbMax).stubs().with(mockcpp::any(), outBoundP(&lbMax)).will(returnValue(0));
    uint16_t srcPorts[] = {10001};
    channelDesc.roceAttr.srcPortList = srcPorts;
    for (u32 queueNum : {0U, 0xFFFFFFFFU}) {
        SCOPED_TRACE(queueNum);
        channelDesc.roceAttr.queueNum = queueNum;
        AicpuTsRoceHostLocChannel channel(endpointHandle, channelDesc, COMM_ENGINE_AICPU);
        channel.local_.socket = fakeSocket;
        channel.local_.rdmaHandle = reinterpret_cast<void*>(0x1000000);
        ASSERT_EQ(channel.BuildConnection(), HCCL_SUCCESS);
        ASSERT_EQ(channel.connections_.size(), 1U);
        EXPECT_EQ(channel.connections_[0]->GetQpInfo().udpSport, 0);
        EXPECT_EQ(channel.connections_[0]->GetQpInfo().lbValue, -1);
    }
}

TEST_F(AicpuTsRoceHostLocChannelTest, Ut_When_GetChannelKind_Expect_RoceHostLoc)
{
    std::cout << "Start Ut_When_GetChannelKind_Expect_RoceHostLoc" << std::endl;
    auto channel
        = std::make_unique<AicpuTsRoceHostLocChannel>(endpointHandle, channelDesc, CommEngine::COMM_ENGINE_AICPU);
    EXPECT_EQ(channel->GetChannelKind(), HcommChannelKind::AICPU_TS_ROCE_HOST_LOC);
    std::cout << "End Ut_When_GetChannelKind_Expect_RoceHostLoc" << std::endl;
}

TEST_F(AicpuTsRoceHostLocChannelTest, Ut_When_Clean_Expect_Success)
{
    std::cout << "Start Ut_When_Clean_Expect_Success" << std::endl;
    auto channel
        = std::make_unique<AicpuTsRoceHostLocChannel>(endpointHandle, channelDesc, CommEngine::COMM_ENGINE_AICPU);
    EXPECT_EQ(channel->Clean(), HCCL_SUCCESS);
    std::cout << "End Ut_When_Clean_Expect_Success" << std::endl;
}

TEST_F(AicpuTsRoceHostLocChannelTest, Ut_When_Resume_Expect_Success)
{
    std::cout << "Start Ut_When_Resume_Expect_Success" << std::endl;
    auto channel
        = std::make_unique<AicpuTsRoceHostLocChannel>(endpointHandle, channelDesc, CommEngine::COMM_ENGINE_AICPU);
    EXPECT_EQ(channel->Resume(), HCCL_SUCCESS);
    std::cout << "End Ut_When_Resume_Expect_Success" << std::endl;
}

TEST_F(AicpuTsRoceHostLocChannelTest, Ut_When_H2DResPack_Expect_Success)
{
    std::cout << "Start Ut_When_H2DResPack_Expect_Success" << std::endl;
    void* memHandle = static_cast<void*>(localRdmaRmaBuffer.get());
    channelDesc.memHandles = &memHandle;
    channelDesc.memHandleNum = 1;
    auto channel
        = std::make_unique<AicpuTsRoceHostLocChannel>(endpointHandle, channelDesc, CommEngine::COMM_ENGINE_AICPU);
    channel->Init();
    channel->channelStatus_ = ChannelStatus::READY;
    channel->rmtRmaBuffers_.push_back(std::make_unique<Hccl::RemoteRdmaRmaBuffer>((void*)0x1000000));
    // BuildNotifyValueBuffer is mocked in SetUp, so create notifyValueBuffer_ here
    channel->notifyValueBuffer_ = std::make_unique<Hccl::LocalRdmaRmaBuffer>(localBufferPtr, (void*)0x1000000);
    std::vector<char> buffer;
    HcclResult ret = channel->H2DResPack(buffer);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    std::cout << "End Ut_When_H2DResPack_Expect_Success" << std::endl;
}

// ==================== 对端声明长度/数量校验（防超大内存申请） ====================

static bool RecvExchangeSizeZeroStub(Hccl::Socket* socket, void* buf, uint64_t size)
{
    (void)socket;
    if (buf != nullptr && size >= sizeof(uint64_t)) {
        uint64_t sizeZero = 0;
        memcpy_s(buf, size, &sizeZero, sizeof(sizeZero));
    }
    return true;
}

TEST_F(AicpuTsRoceHostLocChannelTest, Ut_ExchangeData_When_RecvSizeZero_Expect_E_PARA)
{
    auto channel
        = std::make_unique<AicpuTsRoceHostLocChannel>(endpointHandle, channelDesc, CommEngine::COMM_ENGINE_AICPU);
    channel->local_.socket = fakeSocket;
    MOCKER_CPP(&AicpuTsRoceHostLocChannel::NotifyVecPack).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&AicpuTsRoceHostLocChannel::BufferVecPack).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&AicpuTsRoceHostLocChannel::ConnVecPack).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&Hccl::Socket::Send).stubs().will(returnValue(true));
    MOCKER_CPP(&Hccl::Socket::Recv).stubs().will(invoke(RecvExchangeSizeZeroStub));

    EXPECT_EQ(channel->ExchangeData(), HCCL_E_PARA);
}

TEST_F(AicpuTsRoceHostLocChannelTest, Ut_RmtBufferVecUnpackProc_When_RmtNumExceedMax_Expect_E_PARA)
{
    auto channel
        = std::make_unique<AicpuTsRoceHostLocChannel>(endpointHandle, channelDesc, CommEngine::COMM_ENGINE_AICPU);

    Hccl::BinaryStream binaryStream;
    u32 rmtNum = MAX_BUFFER_NUM + 1;
    binaryStream << rmtNum;
    std::vector<char> data{};
    binaryStream.Dump(data);
    Hccl::BinaryStream recvStream(data);

    EXPECT_EQ(channel->RmtBufferVecUnpackProc(recvStream), HCCL_E_PARA);
}

TEST_F(AicpuTsRoceHostLocChannelTest, Ut_RmtBufferVecUnpackProc_When_RmtNumNormal_Expect_SUCCESS)
{
    auto channel
        = std::make_unique<AicpuTsRoceHostLocChannel>(endpointHandle, channelDesc, CommEngine::COMM_ENGINE_AICPU);
    channel->bufferNum_ = 1;

    Hccl::BinaryStream binaryStream;
    u32 rmtNum = 1;
    u32 pos = 0;
    binaryStream << rmtNum;
    binaryStream << pos;
    Hccl::ExchangeRdmaBufferDto dto;
    dto.Serialize(binaryStream);
    std::vector<char> data{};
    binaryStream.Dump(data);
    Hccl::BinaryStream recvStream(data);

    EXPECT_EQ(channel->RmtBufferVecUnpackProc(recvStream), HCCL_SUCCESS);
    EXPECT_EQ(channel->rmtRmaBuffers_.size(), 1U);
}

// ===================== StartListen 收敛基类后的钉住用例 =====================
// SetUp 已将 HcommEndpointStartListen stub 为 SUCCESS，此处钉折算结果（local_.isSocketServer）；
// 监听次数的干净断言由 ut_aiv / ut_host_cpu_urma / ut_aicpu_ts_roce(V1) / ut_hccs 承担。

TEST_F(AicpuTsRoceHostLocChannelTest, Ut_StartListen_WhenHcclForm_Expect_NoListen)
{
    // HCCL 形态（exchangeAllMems=false）：即使显式 SERVER 也不经通道监听（由 MyRank 直调承担）
    channelDesc.role = HCOMM_SOCKET_ROLE_SERVER;
    channelDesc.exchangeAllMems = false;

    MOCKER(HcommEndpointStartListen).expects(never()); // 保守加固

    auto channel
        = std::make_unique<AicpuTsRoceHostLocChannel>(endpointHandle, channelDesc, CommEngine::COMM_ENGINE_AICPU);
    EXPECT_EQ(channel->ParseInputParam(), HCCL_SUCCESS);
    EXPECT_FALSE(channel->local_.isSocketServer);
    EXPECT_EQ(channel->StartListen(), HCCL_SUCCESS);
}

TEST_F(AicpuTsRoceHostLocChannelTest, Ut_StartListen_WhenHixlFormAndReserved_Expect_Listen)
{
    // HIXL 形态（exchangeAllMems=true）非 client 角色（含 RESERVED）折算为监听端
    channelDesc.role = HCOMM_SOCKET_ROLE_RESERVED;
    channelDesc.exchangeAllMems = true;

    auto channel
        = std::make_unique<AicpuTsRoceHostLocChannel>(endpointHandle, channelDesc, CommEngine::COMM_ENGINE_AICPU);
    EXPECT_EQ(channel->ParseInputParam(), HCCL_SUCCESS);
    EXPECT_TRUE(channel->local_.isSocketServer);
    EXPECT_EQ(channel->StartListen(), HCCL_SUCCESS);
}

// ===================== BuildSocket 收敛基类后的钉住用例 =====================
// RESERVED 借用形态保持 base：端口进 config，noRankId=false（rank 参与匹配键）
TEST_F(AicpuTsRoceHostLocChannelTest, Ut_When_BuildSocket_RoleReserved_Expect_PortInConfigAndNoRankIdFalse)
{
    channelDesc.socket = nullptr;                  // 不注入，走真实 BuildSocket 借用
    channelDesc.role = HCOMM_SOCKET_ROLE_RESERVED; // 显式 RESERVED（desc{} 默认为 CLIENT=0）
    auto channel
        = std::make_unique<AicpuTsRoceHostLocChannel>(endpointHandle, channelDesc, CommEngine::COMM_ENGINE_AICPU);

    ASSERT_EQ(channel->ParseInputParam(), HCCL_SUCCESS);
    EXPECT_EQ(channel->traits_.socketBuildMode, SocketBuildMode::BORROW);

    MOCKER_CPP(&hcomm::SocketMgr::GetSocket)
        .stubs()
        .with(mockcpp::any(), outBound(fakeSocket))
        .will(returnValue(HCCL_SUCCESS));
    EXPECT_EQ(channel->BuildSocket(), HCCL_SUCCESS);
    ASSERT_NE(channel->local_.socketConfig, nullptr);
    EXPECT_FALSE(channel->local_.socketConfig->noRankId); // base 形态：noRankId=false（rank 进匹配键）
    EXPECT_EQ(channel->local_.socketConfig->listeningPort, 60001U); // SetUp 置 port=60001
    channel->local_.socket = nullptr;                               // 防止析构归还打到真实 SocketMgr
}

namespace {
HcclResult InvokeStepExchangeUnpackStub(
    hcomm::StepTransfer*, const Hccl::Socket*, const std::function<HcclResult(Hccl::BinaryStream&)>&,
    const std::function<HcclResult(Hccl::BinaryStream&)>& unpackFn)
{
    Hccl::BinaryStream recvStream;
    return unpackFn(recvStream);
}
} // namespace

TEST_F(AicpuTsRoceHostLocChannelTest, Ut_ExchangeData_When_UnpackFails_Expect_OuterFuncNameLog)
{
    auto channel
        = std::make_unique<AicpuTsRoceHostLocChannel>(endpointHandle, channelDesc, CommEngine::COMM_ENGINE_AICPU);
    MOCKER_CPP(&hcomm::StepTransfer::StepExchange).stubs().will(invoke(InvokeStepExchangeUnpackStub));
    MOCKER_CPP(&AicpuTsRoceHostLocChannel::NotifyVecUnpack).stubs().will(returnValue(HCCL_E_INTERNAL));

    testing::internal::CaptureStdout();
    EXPECT_EQ(channel->ExchangeData(), HCCL_E_INTERNAL);
    std::string out1 = testing::internal::GetCapturedStdout();
    EXPECT_NE(out1.find("[ExchangeData]call trace: hcclRet ->"), std::string::npos);
    EXPECT_EQ(out1.find("operator()"), std::string::npos);
    GlobalMockObject::verify();

    MOCKER_CPP(&hcomm::StepTransfer::StepExchange).stubs().will(invoke(InvokeStepExchangeUnpackStub));
    MOCKER_CPP(&AicpuTsRoceHostLocChannel::NotifyVecUnpack).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&AicpuTsRoceHostLocChannel::RmtBufferVecUnpackProc).stubs().will(returnValue(HCCL_E_INTERNAL));

    testing::internal::CaptureStdout();
    EXPECT_EQ(channel->ExchangeData(), HCCL_E_INTERNAL);
    std::string out2 = testing::internal::GetCapturedStdout();
    EXPECT_NE(out2.find("[ExchangeData]call trace: hcclRet ->"), std::string::npos);
    EXPECT_EQ(out2.find("operator()"), std::string::npos);
    GlobalMockObject::verify();

    MOCKER_CPP(&hcomm::StepTransfer::StepExchange).stubs().will(invoke(InvokeStepExchangeUnpackStub));
    MOCKER_CPP(&AicpuTsRoceHostLocChannel::NotifyVecUnpack).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&AicpuTsRoceHostLocChannel::RmtBufferVecUnpackProc).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&AicpuTsRoceHostLocChannel::ConnVecUnpackProc).stubs().will(returnValue(HCCL_E_INTERNAL));

    testing::internal::CaptureStdout();
    EXPECT_EQ(channel->ExchangeData(), HCCL_E_INTERNAL);
    std::string out3 = testing::internal::GetCapturedStdout();
    EXPECT_NE(out3.find("[ExchangeData]call trace: hcclRet ->"), std::string::npos);
    EXPECT_EQ(out3.find("operator()"), std::string::npos);
}
