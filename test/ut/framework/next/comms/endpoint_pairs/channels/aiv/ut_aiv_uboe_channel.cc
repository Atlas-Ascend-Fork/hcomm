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
#include <cstdlib>
#include <cstring>
#include "gtest/gtest.h"
#include <mockcpp/mockcpp.hpp>

#define private public
#define protected public
#include "aiv_urma_channel.h"
#undef protected
#undef private
#include "hcomm_c_adpt.h"
#include "endpoint_pair/channel/channel_process_pub.h"
#include "adapter_rts_common.h"
#include "hcomm_adapter_hccp.h"
#include "orion_adpt_utils.h"
#include "shared_jetty_channel_helper.h"
#include "rdma_handle_manager.h"
#include "socket_exception.h"

using namespace hcomm;
using namespace Hccl;

namespace {
LinkData MakeDefaultLinkData()
{
    BasePortType portType(PortDeploymentType::P2P, ConnectProtoType::PCIE);
    return LinkData(portType, 0, 1, 0, 0);
}

aclError StubAclrtMalloc(void** devPtr, size_t size, aclrtMemMallocPolicy /*policy*/, aclrtMallocConfig*)
{
    if (devPtr == nullptr) {
        return ACL_ERROR_RT_PARAM_INVALID;
    }
    *devPtr = std::malloc(size);
    return (*devPtr == nullptr) ? ACL_ERROR_RT_MEMORY_ALLOCATION : ACL_SUCCESS;
}

void* watchedSlab = nullptr;
bool watchedSlabFreed = false;

aclError StubAclrtFree(void* devPtr)
{
    if (devPtr == watchedSlab) {
        watchedSlabFreed = true;
    }
    std::free(devPtr);
    return ACL_SUCCESS;
}

void BuildReadyTransport(AivUrmaChannel& ch, DevUbCtpConnection& conn)
{
    BaseMemTransport::CommonLocRes commonRes{};
    conn.status = RmaConnStatus::READY;
    conn.jettyId = 3;
    conn.dbAddr = 0x1000;
    conn.sqBuffVa = 0x2000;
    conn.sqDepth = 4;
    conn.tpn = 5;
    conn.cqInfo_.id = 6;
    conn.cqInfo_.va = 0x3000;
    conn.cqInfo_.cqeSize = 64;
    conn.cqInfo_.cqDepth = 8;
    conn.cqInfo_.swdbAddr = 0x4000;
    commonRes.connVec.emplace_back(&conn);

    BaseMemTransport::Attribution attr{};
    LinkData linkData = MakeDefaultLinkData();
    static Socket socket(
        nullptr, IpAddress(), 0, IpAddress(), "ut", SocketRole::CLIENT, Hccl::NicType::DEVICE_NIC_TYPE);
    ch.transport_
        = std::make_unique<AivUrmaTransport>(commonRes, attr, linkData, socket, reinterpret_cast<RdmaHandle>(0x1));
    ch.transport_->transportStatus_ = TransportStatus::READY;
}

static HcclResult StubHrtMemcpyReal(void* dst, uint64_t dstMax, const void* src, uint64_t count, Hccl::tagRtMemcpyKind)
{
    if (dst != nullptr && src != nullptr && dstMax >= count) {
        (void)std::memcpy(dst, src, static_cast<size_t>(count));
        return HCCL_SUCCESS;
    }
    return HCCL_E_PARA;
}

} // namespace

class AivUrmaUboeTest : public testing::Test {
protected:
    void TearDown() override
    {
        watchedSlab = nullptr;
        watchedSlabFreed = false;
        GlobalMockObject::verify();
    }
};

namespace {
HcommChannelDesc MakeUboeDesc()
{
    HcommChannelDesc desc{};
    HcommChannelDescInit(&desc, 1);
    desc.remoteEndpoint.protocol = COMM_PROTOCOL_UBOE;
    return desc;
}

} // namespace

TEST_F(AivUrmaUboeTest, UboeEntityFillPreservesInitialHandleAndRebuildsAfterClean)
{
    AivUrmaChannel ch(nullptr, MakeUboeDesc(), COMM_ENGINE_AIV);
    ch.local_.ep.protocol = COMM_PROTOCOL_UBOE;
    MOCKER(aclrtMallocWithCfg).stubs().will(invoke(StubAclrtMalloc));
    MOCKER(aclrtFree).stubs().will(invoke(StubAclrtFree));
    MOCKER(HrtMemcpy).stubs().will(invoke(StubHrtMemcpyReal));
    void* first = nullptr;
    ASSERT_EQ(ch.aivChannelEntity_.PreAllocChannelEntityToDevice(&first), HCCL_SUCCESS);
    DevUbCtpConnection conn(reinterpret_cast<RdmaHandle>(0x1), IpAddress(), IpAddress(), OpMode::OPBASE);
    BuildReadyTransport(ch, conn);
    void* hostChannel = static_cast<hcomm::Channel*>(&ch);
    ChannelHandle handle = reinterpret_cast<ChannelHandle>(hostChannel);
    MOCKER(ChannelProcess::ChannelGet)
        .expects(exactly(2))
        .with(mockcpp::any(), outBoundP(&hostChannel, sizeof(hostChannel)))
        .will(returnValue(HCCL_SUCCESS));
    const auto desc = MakeUboeDesc();
    const std::vector<int32_t> ready{hcomm::HCOMM_CHANNEL_STATUS_READY};
    int32_t status{};
    ASSERT_EQ(AivChannelEntity::HandleStatus(&handle, 1, &desc, ready, &status), HCCL_SUCCESS);
    void* filled = ch.aivChannelEntity_.devChannelEntity_;
    ASSERT_EQ(first, filled);
    auto* entity = static_cast<ChannelEntity*>(filled);
    EXPECT_EQ(entity->protocol, COMM_PROTOCOL_UBOE);
    auto* sqPi = reinterpret_cast<uint32_t*>(entity->sqContextAddr[0].contextInfo.ubJfs.headAddr);
    auto* sqCi = reinterpret_cast<uint32_t*>(entity->sqContextAddr[0].contextInfo.ubJfs.tailAddr);
    auto* cqPi = reinterpret_cast<uint32_t*>(entity->cqContextAddr[0].contextInfo.ubJfc.headAddr);
    auto* cqCi = reinterpret_cast<uint32_t*>(entity->cqContextAddr[0].contextInfo.ubJfc.tailAddr);
    *sqPi = *sqCi = *cqPi = *cqCi = 19;
    ASSERT_EQ(AivChannelEntity::HandleStatus(&handle, 1, &desc, ready, &status), HCCL_SUCCESS);
    EXPECT_EQ(first, ch.aivChannelEntity_.devChannelEntity_);
    EXPECT_EQ(*sqPi, 19U);
    EXPECT_EQ(*cqCi, 19U);
    ASSERT_EQ(ch.Clean(), HCCL_SUCCESS);
    EXPECT_EQ(ch.aivChannelEntity_.devChannelEntitySlab_, nullptr);
    EXPECT_FALSE(ch.aivChannelEntity_.IsDeviceEntityReady());
    BuildReadyTransport(ch, conn);
    ASSERT_EQ(ch.aivChannelEntity_.BuildChannelEntityToDevice(&filled), HCCL_SUCCESS);
    entity = static_cast<ChannelEntity*>(filled);
    EXPECT_EQ(*reinterpret_cast<uint32_t*>(entity->sqContextAddr[0].contextInfo.ubJfs.headAddr), 0U);
    EXPECT_EQ(*reinterpret_cast<uint32_t*>(entity->sqContextAddr[0].contextInfo.ubJfs.tailAddr), 0U);
    EXPECT_EQ(*reinterpret_cast<uint32_t*>(entity->cqContextAddr[0].contextInfo.ubJfc.headAddr), 0U);
    EXPECT_EQ(*reinterpret_cast<uint32_t*>(entity->cqContextAddr[0].contextInfo.ubJfc.tailAddr), 0U);
    EXPECT_TRUE(ch.aivChannelEntity_.IsDeviceEntityReady());
}

TEST_F(AivUrmaUboeTest, UboeResumeWithoutCleanReallocatesEntityOnExplicitBuild)
{
    MOCKER(aclrtMallocWithCfg).stubs().will(invoke(StubAclrtMalloc));
    MOCKER(aclrtFree).stubs().will(invoke(StubAclrtFree));
    MOCKER(HrtMemcpy).stubs().will(invoke(StubHrtMemcpyReal));
    UbConnBuildContext ctx{};
    ctx.protocol = LinkProtocol::UBOE;
    MOCKER(HccpRaGetDevBaseAttr).expects(exactly(2)).will(returnValue(HCCL_SUCCESS));
    MOCKER(PrepareUbConnBuildContext)
        .expects(exactly(2))
        .with(mockcpp::any(), mockcpp::any(), mockcpp::any(), outBound(ctx))
        .will(returnValue(HCCL_SUCCESS));
    IpAddress localEid("::1", AF_INET6);
    MOCKER_CPP(&RdmaHandleManager::GetEidByIpv4Addr)
        .expects(exactly(2))
        .with(mockcpp::any(), outBound(localEid))
        .will(returnValue(HCCL_SUCCESS));
    for (bool shared : {false, true}) {
        AivUrmaChannel ch(nullptr, MakeUboeDesc(), COMM_ENGINE_AIV);
        ch.local_.ep.protocol = COMM_PROTOCOL_UBOE;
        ch.SetSharedQueue(shared);
        ch.devBaseAttr_.maxReadSize = 4096;
        ch.devBaseAttr_.maxWriteSize = 4096;
        uint32_t indices[4] = {11, 12, 13, 14};
        ch.sharedJettyCtx_.sqPiPtr = &indices[0];
        ch.sharedJettyCtx_.sqCiPtr = &indices[1];
        ch.sharedJettyCtx_.cqPiPtr = &indices[2];
        ch.sharedJettyCtx_.cqCiPtr = &indices[3];
        DevUbCtpConnection oldConn(reinterpret_cast<RdmaHandle>(0x1), IpAddress(), IpAddress(), OpMode::OPBASE);
        BuildReadyTransport(ch, oldConn);
        void* first = nullptr;
        ASSERT_EQ(ch.aivChannelEntity_.BuildChannelEntityToDevice(&first), HCCL_SUCCESS);
        ASSERT_TRUE(ch.aivChannelEntity_.IsDeviceEntityReady());
        auto* entity = static_cast<ChannelEntity*>(first);
        EXPECT_EQ(entity->sqContextAddr[0].contextInfo.ubJfs.sqVa, 0x2000U);
        if (!shared) {
            *reinterpret_cast<uint32_t*>(entity->sqContextAddr[0].contextInfo.ubJfs.headAddr) = 19;
        }

        watchedSlab = ch.aivChannelEntity_.devChannelEntitySlab_;
        watchedSlabFreed = false;
        ASSERT_EQ(ch.Resume(), HCCL_SUCCESS);
        EXPECT_FALSE(ch.aivChannelEntity_.IsDeviceEntityReady());
        void* rebuilt = nullptr;
        EXPECT_NE(ch.aivChannelEntity_.BuildChannelEntityToDevice(&rebuilt), HCCL_SUCCESS);
        EXPECT_EQ(ch.aivChannelEntity_.devChannelEntity_, first);
        EXPECT_FALSE(watchedSlabFreed);
        DevUbCtpConnection newConn(reinterpret_cast<RdmaHandle>(0x1), IpAddress(), IpAddress(), OpMode::OPBASE);
        BuildReadyTransport(ch, newConn);
        newConn.sqBuffVa = 0x5000;
        newConn.cqInfo_.va = 0x6000;
        newConn.jettyId = 13;
        newConn.cqInfo_.id = 16;
        ch.transport_->transportStatus_ = TransportStatus::INIT;
        EXPECT_NE(ch.aivChannelEntity_.BuildChannelEntityToDevice(&rebuilt), HCCL_SUCCESS);
        EXPECT_EQ(ch.aivChannelEntity_.devChannelEntity_, first);
        EXPECT_EQ(entity->sqContextAddr[0].contextInfo.ubJfs.sqVa, 0x2000U);
        EXPECT_FALSE(ch.aivChannelEntity_.IsDeviceEntityReady());
        EXPECT_FALSE(watchedSlabFreed);

        ch.transport_->transportStatus_ = TransportStatus::READY;
        ASSERT_EQ(ch.aivChannelEntity_.BuildChannelEntityToDevice(&rebuilt), HCCL_SUCCESS);
        EXPECT_NE(rebuilt, first);
        EXPECT_TRUE(watchedSlabFreed);
        watchedSlab = nullptr;
        entity = static_cast<ChannelEntity*>(rebuilt);
        EXPECT_TRUE(ch.aivChannelEntity_.IsDeviceEntityReady());
        EXPECT_EQ(entity->sqContextAddr[0].contextInfo.ubJfs.sqVa, 0x5000U);
        EXPECT_EQ(entity->cqContextAddr[0].contextInfo.ubJfc.scqVa, 0x6000U);
        EXPECT_EQ(entity->sqContextAddr[0].contextInfo.ubJfs.jfsID, 13U);
        EXPECT_EQ(entity->cqContextAddr[0].contextInfo.ubJfc.jfcID, 16U);
        const uint64_t indexAddrs[] = {
            entity->sqContextAddr[0].contextInfo.ubJfs.headAddr, entity->sqContextAddr[0].contextInfo.ubJfs.tailAddr,
            entity->cqContextAddr[0].contextInfo.ubJfc.headAddr, entity->cqContextAddr[0].contextInfo.ubJfc.tailAddr};
        for (uint32_t i = 0; i < 4; ++i) {
            EXPECT_EQ(*reinterpret_cast<uint32_t*>(indexAddrs[i]), shared ? indices[i] : 0U);
            EXPECT_EQ(indices[i], 11U + i);
            if (shared) {
                EXPECT_EQ(indexAddrs[i], reinterpret_cast<uint64_t>(&indices[i]));
            }
        }
    }
}

TEST_F(AivUrmaUboeTest, UboeFactorySeparatesIpAndEidAndExportsCapabilities)
{
    AivUrmaChannel ch(nullptr, MakeUboeDesc(), COMM_ENGINE_AIV);
    ch.local_.ep.protocol = COMM_PROTOCOL_UBOE;
    ch.localEid_ = IpAddress("::a", AF_INET6);
    ch.remoteEid_ = IpAddress("::b", AF_INET6);
    ch.devBaseAttr_.maxReadSize = 4096;
    ch.devBaseAttr_.maxWriteSize = 8192;
    UbConnBuildContext ctx{};
    ctx.protocol = LinkProtocol::UBOE;
    ctx.locAddr = IpAddress("10.1.0.1");
    ctx.rmtAddr = IpAddress("10.1.0.2");
    ctx.qosPre = 6;
    MOCKER_CPP(&DevUbConnection::SetMaxReadSize).expects(once()).with(eq(4096U));
    MOCKER_CPP(&DevUbConnection::SetMaxWriteSize).expects(once()).with(eq(8192U));
    std::unique_ptr<DevUbConnection> conn;
    ASSERT_EQ(ch.CreateUbConnectionByProtocol(ctx, conn, DevUbConnection::JettyMode::EXTERNAL_INJECT), HCCL_SUCCESS);
    ASSERT_NE(dynamic_cast<DevUbUboeConnection*>(conn.get()), nullptr);
    EXPECT_EQ(conn->locAddr, ch.localEid_);
    EXPECT_EQ(conn->rmtAddr, ch.remoteEid_);
    EXPECT_EQ(conn->locIpv4Addr, ctx.locAddr);
    EXPECT_EQ(conn->rmtIpv4Addr, ctx.rmtAddr);
    EXPECT_EQ(conn->qos_, 6);
    EXPECT_EQ(conn->engine_, COMM_ENGINE_AIV);
    EXPECT_EQ(conn->jfcMode, Hccl::HrtUbJfcMode::USER_CTL);
}

TEST_F(AivUrmaUboeTest, UboeAsyncEidExchangeWaitsForCompletionAndUsesAicpuFormat)
{
    AivUrmaChannel ch(nullptr, MakeUboeDesc(), COMM_ENGINE_AIV);
    ch.local_.ep.protocol = COMM_PROTOCOL_UBOE;
    Socket socket(nullptr, IpAddress(), 0, IpAddress(), "eid", SocketRole::CLIENT, Hccl::NicType::DEVICE_NIC_TYPE);
    ch.local_.socket = &socket;
    ch.devBaseAttr_.maxReadSize = 4096;
    ch.devBaseAttr_.maxWriteSize = 4096;
    UbConnBuildContext ctx{};
    ctx.locAddr = IpAddress("10.1.0.1");
    Hccl::Eid localRaw{};
    localRaw.raw[15] = 1;
    IpAddress localEid(localRaw);
    MOCKER_CPP(&RdmaHandleManager::GetEidByIpv4Addr)
        .expects(once())
        .with(mockcpp::any(), outBound(localEid))
        .will(returnValue(HCCL_SUCCESS));
    ASSERT_EQ(ch.InitUboeEidExchange(ctx), HCCL_SUCCESS);
    EXPECT_EQ(ch.sendEidData_, localEid.GetUniqueId());
    EXPECT_EQ(ch.recvEidData_.size(), ch.sendEidData_.size());

    MOCKER_CPP(&Socket::GetAsyncStatus)
        .expects(exactly(7))
        .will(returnValue(SocketStatus(SocketStatus::CONNECTING)))
        .then(returnValue(SocketStatus(SocketStatus::OK)))
        .then(returnValue(SocketStatus(SocketStatus::SENDING)))
        .then(returnValue(SocketStatus(SocketStatus::OK)))
        .then(returnValue(SocketStatus(SocketStatus::RECVING)))
        .then(returnValue(SocketStatus(SocketStatus::RECVING)))
        .then(returnValue(SocketStatus(SocketStatus::OK)));
    MOCKER_CPP(&Socket::SendAsync)
        .expects(once())
        .with(eq(static_cast<const void*>(ch.sendEidData_.data())), eq(static_cast<u32>(ch.sendEidData_.size())))
        .will(ignoreReturnValue());
    MOCKER_CPP(&Socket::RecvAsync)
        .expects(once())
        .with(eq(static_cast<void*>(ch.recvEidData_.data())), eq(static_cast<u32>(ch.recvEidData_.size())))
        .will(ignoreReturnValue());
    MOCKER(PrepareUbConnBuildContext).expects(once()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&AivUrmaChannel::BuildUbConnection).expects(once()).will(returnValue(HCCL_SUCCESS));

    EXPECT_EQ(ch.GetStatus(), ChannelStatus::INIT); // socket 尚未建连，不提交发送。
    EXPECT_EQ(ch.uboeState_, AivUrmaChannel::UboeState::SEND_EID);
    EXPECT_EQ(ch.GetStatus(), ChannelStatus::SOCKET_OK); // 提交发送。
    EXPECT_EQ(ch.uboeState_, AivUrmaChannel::UboeState::RECV_EID);
    EXPECT_EQ(ch.GetStatus(), ChannelStatus::SOCKET_OK); // 发送未完成，不提交接收。
    EXPECT_EQ(ch.uboeState_, AivUrmaChannel::UboeState::RECV_EID);
    EXPECT_EQ(ch.GetStatus(), ChannelStatus::SOCKET_OK); // 发送完成，提交接收。
    EXPECT_EQ(ch.uboeState_, AivUrmaChannel::UboeState::BUILD_CONNECTION);
    const auto initialRemote = ch.remoteEid_.GetEid();
    for (int i = 0; i < 2; ++i) {
        EXPECT_EQ(ch.GetStatus(), ChannelStatus::SOCKET_OK);
        EXPECT_EQ(ch.uboeState_, AivUrmaChannel::UboeState::BUILD_CONNECTION);
        const auto currentRemote = ch.remoteEid_.GetEid();
        EXPECT_EQ(std::memcmp(currentRemote.raw, initialRemote.raw, sizeof(initialRemote.raw)), 0);
        EXPECT_TRUE(ch.connections_.empty());
        EXPECT_EQ(ch.transport_, nullptr);
    }

    // 模拟异步接收完成，内容采用 AICPU 的 GetUniqueId 序列化格式。
    Hccl::Eid remoteRaw{};
    remoteRaw.raw[15] = 2;
    IpAddress remoteEid(remoteRaw);
    const auto remoteData = remoteEid.GetUniqueId();
    ASSERT_EQ(remoteData.size(), ch.recvEidData_.size());
    ASSERT_EQ(memcpy_s(ch.recvEidData_.data(), ch.recvEidData_.size(), remoteData.data(), remoteData.size()), EOK);
    EXPECT_EQ(ch.GetStatus(), ChannelStatus::SOCKET_OK);
    EXPECT_EQ(ch.uboeState_, AivUrmaChannel::UboeState::WAIT_CONNECTION);
    EXPECT_EQ(ch.remoteEid_, remoteEid);
    const auto parsedEid = ch.remoteEid_.GetEid();
    EXPECT_EQ(std::memcmp(parsedEid.raw, remoteRaw.raw, sizeof(remoteRaw.raw)), 0);
}

TEST_F(AivUrmaUboeTest, UboeRejectsMalformedSerializedEidBeforeBuildingConnection)
{
    Socket socket(nullptr, IpAddress(), 0, IpAddress(), "eid", SocketRole::CLIENT, Hccl::NicType::DEVICE_NIC_TYPE);
    MOCKER_CPP(&Socket::GetAsyncStatus).expects(exactly(2)).will(returnValue(SocketStatus(SocketStatus::OK)));
    MOCKER(PrepareUbConnBuildContext).expects(once()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&AivUrmaChannel::BuildUbConnection).expects(never());
    for (const auto& payload : {std::vector<char>(1, 0), IpAddress(Hccl::Eid{}).GetUniqueId()}) {
        SCOPED_TRACE(payload.size());
        AivUrmaChannel ch(nullptr, MakeUboeDesc(), COMM_ENGINE_AIV);
        ch.local_.ep.protocol = COMM_PROTOCOL_UBOE;
        ch.local_.socket = &socket;
        ch.uboeState_ = AivUrmaChannel::UboeState::BUILD_CONNECTION;
        ch.recvEidData_ = payload;
        if (payload.size() == 1) {
            EXPECT_THROW(ch.GetStatus(), InvalidParamsException);
        } else {
            EXPECT_EQ(ch.GetStatus(), ChannelStatus::FAILED);
            EXPECT_EQ(ch.GetStatus(), ChannelStatus::FAILED);
        }
        EXPECT_TRUE(ch.connections_.empty());
        EXPECT_EQ(ch.transport_, nullptr);
    }
}

TEST_F(AivUrmaUboeTest, UboeRejectsZeroLocalEidBeforeExchange)
{
    AivUrmaChannel ch(nullptr, MakeUboeDesc(), COMM_ENGINE_AIV);
    ch.local_.ep.protocol = COMM_PROTOCOL_UBOE;
    ch.devBaseAttr_.maxReadSize = 4096;
    ch.devBaseAttr_.maxWriteSize = 4096;
    IpAddress zeroEid(Hccl::Eid{});
    MOCKER_CPP(&RdmaHandleManager::GetEidByIpv4Addr)
        .expects(once())
        .with(mockcpp::any(), outBound(zeroEid))
        .will(returnValue(HCCL_SUCCESS));
    UbConnBuildContext ctx{};
    ctx.locAddr = IpAddress("10.1.0.1");
    EXPECT_EQ(ch.InitUboeEidExchange(ctx), HCCL_E_PARA);
    EXPECT_TRUE(ch.sendEidData_.empty());
}

TEST_F(AivUrmaUboeTest, UboeRejectsIdenticalEidsBeforeBuildingConnection)
{
    AivUrmaChannel ch(nullptr, MakeUboeDesc(), COMM_ENGINE_AIV);
    ch.local_.ep.protocol = COMM_PROTOCOL_UBOE;
    Socket socket(nullptr, IpAddress(), 0, IpAddress(), "eid", SocketRole::CLIENT, Hccl::NicType::DEVICE_NIC_TYPE);
    ch.local_.socket = &socket;
    ch.localEid_ = IpAddress("::1", AF_INET6);
    ch.recvEidData_ = ch.localEid_.GetUniqueId();
    ch.uboeState_ = AivUrmaChannel::UboeState::BUILD_CONNECTION;
    MOCKER_CPP(&Socket::GetAsyncStatus).expects(once()).will(returnValue(SocketStatus(SocketStatus::OK)));
    MOCKER(PrepareUbConnBuildContext).expects(once()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&AivUrmaChannel::BuildUbConnection).expects(never());
    EXPECT_EQ(ch.GetStatus(), ChannelStatus::FAILED);
}

TEST_F(AivUrmaUboeTest, UboeAsyncRecvSubmissionFailureIsSticky)
{
    AivUrmaChannel ch(nullptr, MakeUboeDesc(), COMM_ENGINE_AIV);
    ch.local_.ep.protocol = COMM_PROTOCOL_UBOE;
    Socket socket(nullptr, IpAddress(), 0, IpAddress(), "eid", SocketRole::CLIENT, Hccl::NicType::DEVICE_NIC_TYPE);
    ch.local_.socket = &socket;
    ch.uboeState_ = AivUrmaChannel::UboeState::RECV_EID;
    MOCKER_CPP(&Socket::GetAsyncStatus).expects(once()).will(returnValue(SocketStatus(SocketStatus::OK)));
    MOCKER_CPP(&Socket::RecvAsync).expects(once()).will(throws(SocketException("UT receive submission failure")));
    MOCKER_CPP(&AivUrmaChannel::BuildUbConnection).expects(never());
    EXPECT_EQ(ch.GetStatus(), ChannelStatus::FAILED);
    EXPECT_EQ(ch.GetStatus(), ChannelStatus::FAILED);
    EXPECT_EQ(ch.transport_, nullptr);
}

TEST_F(AivUrmaUboeTest, UboeAsyncCompletionExceptionPropagates)
{
    AivUrmaChannel ch(nullptr, MakeUboeDesc(), COMM_ENGINE_AIV);
    ch.local_.ep.protocol = COMM_PROTOCOL_UBOE;
    Socket socket(nullptr, IpAddress(), 0, IpAddress(), "eid", SocketRole::CLIENT, Hccl::NicType::DEVICE_NIC_TYPE);
    ch.local_.socket = &socket;
    ch.uboeState_ = AivUrmaChannel::UboeState::BUILD_CONNECTION;
    MOCKER_CPP(&Socket::GetAsyncStatus)
        .expects(exactly(2))
        .will(throws(SocketException("UT async completion failure")))
        .then(returnValue(SocketStatus(SocketStatus::CONNECTING)));
    MOCKER_CPP(&AivUrmaChannel::BuildUbConnection).expects(never());
    EXPECT_ANY_THROW(ch.GetStatus());
    EXPECT_EQ(ch.GetStatus(), ChannelStatus::INIT);
    EXPECT_EQ(ch.transport_, nullptr);
}

TEST_F(AivUrmaUboeTest, UboeSocketFailureIsStickyAndDoesNotBuildTransport)
{
    AivUrmaChannel ch(nullptr, MakeUboeDesc(), COMM_ENGINE_AIV);
    ch.local_.ep.protocol = COMM_PROTOCOL_UBOE;
    Socket socket(nullptr, IpAddress(), 0, IpAddress(), "eid", SocketRole::CLIENT, Hccl::NicType::DEVICE_NIC_TYPE);
    ch.local_.socket = &socket;
    MOCKER_CPP(&Socket::GetAsyncStatus).stubs().will(returnValue(SocketStatus(SocketStatus::OK)));
    MOCKER_CPP(&Socket::SendAsync).expects(once()).will(throws(SocketException("UT send submission failure")));
    EXPECT_EQ(ch.GetStatus(), ChannelStatus::FAILED);
    EXPECT_EQ(ch.GetStatus(), ChannelStatus::FAILED);
    EXPECT_EQ(ch.transport_, nullptr);
}

TEST_F(AivUrmaUboeTest, UboeSocketTimeoutIsSticky)
{
    AivUrmaChannel ch(nullptr, MakeUboeDesc(), COMM_ENGINE_AIV);
    ch.local_.ep.protocol = COMM_PROTOCOL_UBOE;
    Socket socket(nullptr, IpAddress(), 0, IpAddress(), "eid", SocketRole::CLIENT, Hccl::NicType::DEVICE_NIC_TYPE);
    ch.local_.socket = &socket;
    MOCKER_CPP(&Socket::GetAsyncStatus).expects(once()).will(returnValue(SocketStatus(SocketStatus::TIMEOUT)));
    EXPECT_EQ(ch.GetStatus(), ChannelStatus::SOCKET_TIMEOUT);
    EXPECT_EQ(ch.GetStatus(), ChannelStatus::SOCKET_TIMEOUT);
}

TEST_F(AivUrmaUboeTest, UboeSharedMappedPriorityDoesNotBlockResourceExchange)
{
    AivUrmaChannel ch(nullptr, MakeUboeDesc(), COMM_ENGINE_AIV);
    ch.local_.ep.protocol = COMM_PROTOCOL_UBOE;
    ch.SetSharedQueue(true);
    ch.local_.ep.loc.locType = ENDPOINT_LOC_TYPE_DEVICE;
    ch.local_.ep.commAddr.type = COMM_ADDR_TYPE_IP_V4;
    ASSERT_EQ(inet_pton(AF_INET, "10.1.0.1", &ch.local_.ep.commAddr.addr), 1);
    ch.remote_.ep = ch.local_.ep;
    ASSERT_EQ(inet_pton(AF_INET, "10.1.0.2", &ch.remote_.ep.commAddr.addr), 1);
    ch.uboeState_ = AivUrmaChannel::UboeState::WAIT_CONNECTION;
    Socket socket(nullptr, IpAddress(), 0, IpAddress(), "eid", SocketRole::CLIENT, Hccl::NicType::DEVICE_NIC_TYPE);
    ch.local_.socket = &socket;
    auto conn = std::make_unique<DevUbUboeConnection>(
        nullptr, IpAddress(), IpAddress(), OpMode::OPBASE, true, Hccl::HrtUbJfcMode::USER_CTL, IpAddress(), IpAddress(),
        4, 16, COMM_ENGINE_AIV, Hccl::UB_SQ_DEPTH_NOT_SET, Hccl::UB_SCQ_DEPTH_NOT_SET,
        DevUbConnection::JettyMode::EXTERNAL_INJECT);
    conn->tpInfo.tpHandle = 1;
    conn->tpInfo.hasMappedJettyPriority = true;
    conn->tpInfo.mappedJettyPriority = 5;
    ch.local_.commonRes.connVec.push_back(conn.get());
    ch.connections_.push_back(std::move(conn));
    MOCKER_CPP(&Socket::GetAsyncStatus).stubs().will(returnValue(SocketStatus(SocketStatus::OK)));
    MOCKER_CPP(&DevUbConnection::DetachTpOwnership).expects(never());
    MOCKER(ReleaseUbConnectionTp).stubs().will(returnValue(HCCL_SUCCESS));
    EXPECT_EQ(ch.GetStatus(), ChannelStatus::SOCKET_OK);
    EXPECT_EQ(ch.uboeState_, AivUrmaChannel::UboeState::TRANSPORT);
    ASSERT_NE(ch.transport_, nullptr);
    EXPECT_EQ(ch.connections_[0]->tpInfo.mappedJettyPriority, 5);
    EXPECT_TRUE(ch.connections_[0]->releaseTpOnDestroy_);
}

TEST_F(AivUrmaUboeTest, UboeCleanReleasesPreallocatedEntityAndIsIdempotent)
{
    AivUrmaChannel ch(nullptr, MakeUboeDesc(), COMM_ENGINE_AIV);
    ch.local_.ep.protocol = COMM_PROTOCOL_UBOE;
    Channel& common = ch;
    MOCKER(aclrtMallocWithCfg).stubs().will(invoke(StubAclrtMalloc));
    MOCKER(aclrtFree).stubs().will(invoke(StubAclrtFree));
    MOCKER(HrtMemcpy).stubs().will(invoke(StubHrtMemcpyReal));
    void* first = nullptr;
    ASSERT_EQ(common.GetChannelEntity()->PreAllocChannelEntityToDevice(&first), HCCL_SUCCESS);
    ASSERT_NE(first, nullptr);
    EXPECT_EQ(ch.transport_, nullptr);
    ASSERT_EQ(common.Clean(), HCCL_SUCCESS);
    EXPECT_FALSE(ch.aivChannelEntity_.IsDeviceEntityReady());
    EXPECT_EQ(common.GetStatus(), ChannelStatus::FAILED);
    EXPECT_EQ(ch.aivChannelEntity_.devChannelEntitySlab_, nullptr);
    EXPECT_EQ(ch.aivChannelEntity_.devChannelEntitySlabSize_, 0U);
    EXPECT_EQ(ch.aivChannelEntity_.devChannelEntity_, nullptr);
    EXPECT_EQ(common.Clean(), HCCL_SUCCESS);
}

TEST_F(AivUrmaUboeTest, CommonBuildDispatchesUboeConnectionFactory)
{
    AivUrmaChannel ch(nullptr, MakeUboeDesc(), COMM_ENGINE_AIV);
    ch.local_.ep.protocol = COMM_PROTOCOL_UBOE;
    ch.localEid_ = IpAddress("::a", AF_INET6);
    ch.remoteEid_ = IpAddress("::b", AF_INET6);
    ch.devBaseAttr_.maxReadSize = 4096;
    ch.devBaseAttr_.maxWriteSize = 8192;
    UbConnBuildContext ctx{};
    ctx.protocol = LinkProtocol::UBOE;
    ctx.locAddr = IpAddress("10.1.0.1");
    ctx.rmtAddr = IpAddress("10.1.0.2");
    ctx.qosPre = 6;
    ASSERT_EQ(ch.BuildUbConnection(ctx), HCCL_SUCCESS);
    ASSERT_EQ(ch.connections_.size(), 1U);
    auto* conn = dynamic_cast<DevUbUboeConnection*>(ch.connections_[0].get());
    ASSERT_NE(conn, nullptr);
    EXPECT_EQ(conn->locAddr, ch.localEid_);
    EXPECT_EQ(conn->rmtIpv4Addr, ctx.rmtAddr);
    EXPECT_EQ(conn->qos_, 6);
    ASSERT_EQ(ch.local_.commonRes.connVec.size(), 1U);
    EXPECT_EQ(ch.local_.commonRes.connVec[0], conn);
}

TEST_F(AivUrmaUboeTest, UboeDispatchUsesLocalEndpointProtocol)
{
    AivUrmaChannel ch(nullptr, MakeUboeDesc(), COMM_ENGINE_AIV);
    ch.local_.ep.protocol = COMM_PROTOCOL_UB_CTP;
    EXPECT_FALSE(ch.IsUboeProtocol());
    ch.local_.ep.protocol = COMM_PROTOCOL_UBOE;
    ch.channelDesc_.remoteEndpoint.protocol = COMM_PROTOCOL_UB_RTP;
    EXPECT_TRUE(ch.IsUboeProtocol());
}

TEST_F(AivUrmaUboeTest, CtpAndRtpUseTransportWithoutEidExchange)
{
    MOCKER_CPP(&Socket::SendAsync).expects(never());
    MOCKER_CPP(&Socket::RecvAsync).expects(never());
    for (auto protocol : {COMM_PROTOCOL_UB_CTP, COMM_PROTOCOL_UB_RTP}) {
        HcommChannelDesc desc{};
        HcommChannelDescInit(&desc, 1);
        desc.remoteEndpoint.protocol = protocol;
        DevUbCtpConnection conn(reinterpret_cast<RdmaHandle>(0x1), IpAddress(), IpAddress(), OpMode::OPBASE);
        AivUrmaChannel ch(nullptr, desc, COMM_ENGINE_AIV);
        ch.local_.ep.protocol = protocol;
        BuildReadyTransport(ch, conn);
        // CTP/RTP 继续直接查询 transport，不受 UBoE 的前置状态与错误保持逻辑影响。
        ch.channelStatus_ = ChannelStatus::FAILED;
        EXPECT_EQ(ch.GetStatus(), ChannelStatus::READY);
        EXPECT_EQ(ch.Clean(), HCCL_SUCCESS);
        EXPECT_EQ(ch.transport_, nullptr);
    }
}

TEST_F(AivUrmaUboeTest, UboeTransportTimeoutIsStickyAfterEidExchange)
{
    DevUbCtpConnection conn(reinterpret_cast<RdmaHandle>(0x1), IpAddress(), IpAddress(), OpMode::OPBASE);
    AivUrmaChannel ch(nullptr, MakeUboeDesc(), COMM_ENGINE_AIV);
    ch.local_.ep.protocol = COMM_PROTOCOL_UBOE;
    BuildReadyTransport(ch, conn);
    ch.uboeState_ = AivUrmaChannel::UboeState::TRANSPORT;
    MOCKER_CPP(&AivUrmaTransport::GetStatus)
        .expects(once())
        .will(returnValue(TransportStatus(TransportStatus::SOCKET_TIMEOUT)));
    EXPECT_EQ(ch.GetStatus(), ChannelStatus::SOCKET_TIMEOUT);
    EXPECT_EQ(ch.GetStatus(), ChannelStatus::SOCKET_TIMEOUT);
}

TEST_F(AivUrmaUboeTest, UboeTransportExceptionPropagates)
{
    DevUbCtpConnection conn(reinterpret_cast<RdmaHandle>(0x1), IpAddress(), IpAddress(), OpMode::OPBASE);
    AivUrmaChannel ch(nullptr, MakeUboeDesc(), COMM_ENGINE_AIV);
    ch.local_.ep.protocol = COMM_PROTOCOL_UBOE;
    BuildReadyTransport(ch, conn);
    ch.uboeState_ = AivUrmaChannel::UboeState::TRANSPORT;
    MOCKER_CPP(&AivUrmaTransport::GetStatus)
        .expects(exactly(2))
        .will(throws(SocketException("transport status failed")))
        .then(returnValue(TransportStatus(TransportStatus::READY)));
    EXPECT_ANY_THROW(ch.GetStatus());
    EXPECT_EQ(ch.GetStatus(), ChannelStatus::READY);
}

TEST_F(AivUrmaUboeTest, EntityRebuildAfterCleanAcceptsLargerBufferLayoutForAllUbProtocols)
{
    MOCKER(aclrtMallocWithCfg).stubs().will(invoke(StubAclrtMalloc));
    MOCKER(aclrtFree).stubs().will(invoke(StubAclrtFree));
    MOCKER(HrtMemcpy).stubs().will(invoke(StubHrtMemcpyReal));
    for (auto protocol : {COMM_PROTOCOL_UBOE, COMM_PROTOCOL_UB_CTP, COMM_PROTOCOL_UB_RTP}) {
        auto desc = MakeUboeDesc();
        desc.remoteEndpoint.protocol = protocol;
        AivUrmaChannel ch(nullptr, desc, COMM_ENGINE_AIV);
        ch.local_.ep.protocol = protocol;
        DevUbCtpConnection conn(reinterpret_cast<RdmaHandle>(0x1), IpAddress(), IpAddress(), OpMode::OPBASE);
        BuildReadyTransport(ch, conn);
        void* entityPtr = nullptr;
        ASSERT_EQ(ch.aivChannelEntity_.BuildChannelEntityToDevice(&entityPtr), HCCL_SUCCESS);
        const auto oldSize = ch.aivChannelEntity_.devChannelEntitySlabSize_;
        ASSERT_EQ(ch.Clean(), HCCL_SUCCESS);
        BuildReadyTransport(ch, conn);
        // 空 buffer 槽位是已有的合法描述，也应计入实体布局。
        ch.transport_->commonLocRes_.bufferVec.resize(16, nullptr);
        ASSERT_EQ(ch.aivChannelEntity_.BuildChannelEntityToDevice(&entityPtr), HCCL_SUCCESS);
        EXPECT_GT(ch.aivChannelEntity_.devChannelEntitySlabSize_, oldSize);
        EXPECT_EQ(static_cast<ChannelEntity*>(entityPtr)->localBufferNum, 16U);
        EXPECT_TRUE(ch.aivChannelEntity_.IsDeviceEntityReady());
    }
}

namespace {
HcclResult CaptureSharedFactory(Endpoint*, DevUbConnection*, const TempConnFactory& factory, JettyContext::Ctx& ctx)
{
    auto conn = factory();
    EXPECT_NE(conn, nullptr);
    if (conn == nullptr) {
        return HCCL_E_INTERNAL;
    }
    EXPECT_EQ(conn->scqDepth, Hccl::UB_SCQ_DEPTH_NOT_SET);
    EXPECT_EQ(conn->sqDepth, 128U);
    EXPECT_EQ(conn->qos_, 6U);
    EXPECT_EQ(conn->jettyMode_, DevUbConnection::JettyMode::SELF_CREATE);
    EXPECT_NE(dynamic_cast<DevUbUboeConnection*>(conn.get()), nullptr);
    EXPECT_EQ(conn->locAddr, IpAddress("::a", AF_INET6));
    EXPECT_EQ(conn->rmtAddr, IpAddress("::b", AF_INET6));
    EXPECT_EQ(conn->locIpv4Addr, IpAddress("10.1.0.1"));
    EXPECT_EQ(conn->rmtIpv4Addr, IpAddress("10.1.0.2"));
    EXPECT_EQ(conn->engine_, COMM_ENGINE_AIV);
    EXPECT_EQ(conn->jfcMode, Hccl::HrtUbJfcMode::USER_CTL);
    ctx.sqDepth = 8192;
    ctx.cqInfo.cqDepth = 4096;
    ctx.sqPiPtr = reinterpret_cast<void*>(0x1000);
    ctx.sqCiPtr = reinterpret_cast<void*>(0x2000);
    ctx.cqPiPtr = reinterpret_cast<void*>(0x3000);
    ctx.cqCiPtr = reinterpret_cast<void*>(0x4000);
    return HCCL_SUCCESS;
}
} // namespace

TEST_F(AivUrmaUboeTest, SharedFactoryIgnoresExplicitCqDepthAndAcceptsExistingQueueDepths)
{
    AivUrmaChannel ch(nullptr, MakeUboeDesc(), COMM_ENGINE_AIV);
    ch.local_.ep.protocol = COMM_PROTOCOL_UBOE;
    ch.SetSharedQueue(true);
    ch.localEid_ = IpAddress("::a", AF_INET6);
    ch.remoteEid_ = IpAddress("::b", AF_INET6);
    ch.devBaseAttr_.maxReadSize = 4096;
    ch.devBaseAttr_.maxWriteSize = 8192;
    UbConnBuildContext ctx{};
    ctx.protocol = LinkProtocol::UBOE;
    ctx.locAddr = IpAddress("10.1.0.1");
    ctx.rmtAddr = IpAddress("10.1.0.2");
    ctx.sqDepth = 128;
    ctx.scqDepth = 256;
    ctx.qosPre = 6;
    MOCKER_CPP(&DevUbConnection::SetMaxReadSize).expects(once()).with(eq(4096U));
    MOCKER_CPP(&DevUbConnection::SetMaxWriteSize).expects(once()).with(eq(8192U));
    MOCKER(AcquireSharedJettyForChannel).expects(once()).will(invoke(CaptureSharedFactory));
    EXPECT_EQ(ch.AcquireSharedJettyInBuildConnection(ctx, nullptr), HCCL_SUCCESS);
    EXPECT_EQ(ctx.scqDepth, 256U);
    EXPECT_EQ(ch.sharedJettyCtx_.sqPiPtr, reinterpret_cast<void*>(0x1000));
    EXPECT_EQ(ch.sharedJettyCtx_.sqCiPtr, reinterpret_cast<void*>(0x2000));
    EXPECT_EQ(ch.sharedJettyCtx_.cqPiPtr, reinterpret_cast<void*>(0x3000));
    EXPECT_EQ(ch.sharedJettyCtx_.cqCiPtr, reinterpret_cast<void*>(0x4000));
}

TEST_F(AivUrmaUboeTest, NonSharedFactoryPreservesExplicitCqDepth)
{
    AivUrmaChannel ch(nullptr, MakeUboeDesc(), COMM_ENGINE_AIV);
    ch.local_.ep.protocol = COMM_PROTOCOL_UBOE;
    UbConnBuildContext ctx{};
    ctx.protocol = LinkProtocol::UBOE;
    ctx.sqDepth = 128;
    ctx.scqDepth = 256;
    std::unique_ptr<DevUbConnection> conn;
    ASSERT_EQ(ch.CreateUbConnectionByProtocol(ctx, conn), HCCL_SUCCESS);
    ASSERT_NE(conn, nullptr);
    EXPECT_EQ(conn->scqDepth, 256U);
    EXPECT_EQ(conn->sqDepth, 128U);
}

TEST_F(AivUrmaUboeTest, UboeResumeWithoutCleanReplacesResourcesAfterEidExchange)
{
    AivUrmaChannel ch(nullptr, MakeUboeDesc(), COMM_ENGINE_AIV);
    ch.local_.ep.protocol = COMM_PROTOCOL_UBOE;
    Socket socket(nullptr, IpAddress(), 0, IpAddress(), "resume", SocketRole::CLIENT, Hccl::NicType::DEVICE_NIC_TYPE);
    ch.local_.socket = &socket;
    ch.local_.ep.loc.locType = ENDPOINT_LOC_TYPE_DEVICE;
    ch.local_.ep.commAddr.type = COMM_ADDR_TYPE_IP_V4;
    ASSERT_EQ(inet_pton(AF_INET, "10.1.0.1", &ch.local_.ep.commAddr.addr), 1);
    ch.remote_.ep = ch.local_.ep;
    ASSERT_EQ(inet_pton(AF_INET, "10.1.0.2", &ch.remote_.ep.commAddr.addr), 1);
    ch.devBaseAttr_.maxReadSize = 4096;
    ch.devBaseAttr_.maxWriteSize = 4096;
    ch.localEid_ = IpAddress("::1", AF_INET6);
    ch.remoteEid_ = IpAddress("::2", AF_INET6);
    UbConnBuildContext ctx{};
    ctx.protocol = LinkProtocol::UBOE;
    ctx.locAddr = IpAddress("10.1.0.1");
    ctx.rmtAddr = IpAddress("10.1.0.2");
    ASSERT_EQ(ch.BuildUbConnection(ctx), HCCL_SUCCESS);
    ch.uboeState_ = AivUrmaChannel::UboeState::WAIT_CONNECTION;
    ASSERT_EQ(ch.BuildBuffer(), HCCL_SUCCESS);
    auto* oldConnection = ch.connections_.front().get();
    ch.transport_->transportStatus_ = TransportStatus::READY;
    ch.uboeState_ = AivUrmaChannel::UboeState::TRANSPORT;
    ch.channelStatus_ = ChannelStatus::READY;

    MOCKER(HccpRaGetDevBaseAttr).expects(once()).will(returnValue(HCCL_SUCCESS));
    IpAddress localEid("::3", AF_INET6);
    MOCKER_CPP(&RdmaHandleManager::GetEidByIpv4Addr)
        .expects(once())
        .with(mockcpp::any(), outBound(localEid))
        .will(returnValue(HCCL_SUCCESS));
    MOCKER(PrepareUbConnBuildContext)
        .expects(exactly(2))
        .with(mockcpp::any(), mockcpp::any(), mockcpp::any(), outBound(ctx))
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&Socket::GetAsyncStatus)
        .expects(exactly(7))
        .will(returnValue(SocketStatus(SocketStatus::CONNECTING)))
        .then(returnValue(SocketStatus(SocketStatus::OK)))
        .then(returnValue(SocketStatus(SocketStatus::SENDING)))
        .then(returnValue(SocketStatus(SocketStatus::OK)))
        .then(returnValue(SocketStatus(SocketStatus::RECVING)))
        .then(returnValue(SocketStatus(SocketStatus::OK)))
        .then(returnValue(SocketStatus(SocketStatus::OK)));
    MOCKER_CPP(&Socket::SendAsync).expects(once()).will(ignoreReturnValue());
    MOCKER_CPP(&Socket::RecvAsync).expects(once()).will(ignoreReturnValue());

    // 未 Clean 时，Resume 先释放旧 Transport，再启动本轮 EID 交换。
    ASSERT_EQ(ch.Resume(), HCCL_SUCCESS);
    EXPECT_EQ(ch.uboeState_, AivUrmaChannel::UboeState::SEND_EID);
    EXPECT_EQ(ch.channelStatus_, ChannelStatus::INIT);
    EXPECT_EQ(ch.connections_.front().get(), oldConnection);
    EXPECT_EQ(ch.transport_, nullptr);
    EXPECT_EQ(ch.GetStatus(), ChannelStatus::INIT); // 不返回旧 Transport 的 READY。
    for (int i = 0; i < 4; ++i) {
        EXPECT_EQ(ch.GetStatus(), ChannelStatus::SOCKET_OK);
        EXPECT_EQ(ch.connections_.front().get(), oldConnection);
        EXPECT_EQ(ch.transport_, nullptr);
        // 即使旧 connection 非空，EID 交换阶段也不能提前创建 Transport。
        ASSERT_EQ(ch.BuildBuffer(), HCCL_SUCCESS);
        EXPECT_EQ(ch.transport_, nullptr);
    }
    EXPECT_EQ(ch.uboeState_, AivUrmaChannel::UboeState::BUILD_CONNECTION);
    IpAddress remoteEid("::4", AF_INET6);
    const auto data = remoteEid.GetUniqueId();
    ASSERT_EQ(data.size(), ch.recvEidData_.size());
    ASSERT_EQ(memcpy_s(ch.recvEidData_.data(), ch.recvEidData_.size(), data.data(), data.size()), EOK);
    ASSERT_EQ(ch.GetStatus(), ChannelStatus::SOCKET_OK);
    EXPECT_EQ(ch.uboeState_, AivUrmaChannel::UboeState::WAIT_CONNECTION);
    ASSERT_EQ(ch.connections_.size(), 1U);
    EXPECT_NE(ch.connections_.front().get(), oldConnection);
    EXPECT_EQ(ch.connections_.front()->rmtAddr, remoteEid);
    EXPECT_EQ(ch.local_.commonRes.connVec.front(), ch.connections_.front().get());
    EXPECT_EQ(ch.transport_, nullptr);

    ASSERT_EQ(ch.GetStatus(), ChannelStatus::SOCKET_OK);
    EXPECT_EQ(ch.uboeState_, AivUrmaChannel::UboeState::TRANSPORT);
    ASSERT_NE(ch.transport_, nullptr);
    EXPECT_EQ(ch.transport_->commonLocRes_.connVec.front(), ch.connections_.front().get());
    EXPECT_EQ(ch.transport_->transportStatus_, TransportStatus::INIT);
    auto* currentTransport = ch.transport_.get();
    ch.transport_->transportStatus_ = TransportStatus::READY;
    ASSERT_EQ(ch.BuildBuffer(), HCCL_SUCCESS);
    EXPECT_EQ(ch.transport_.get(), currentTransport);
    EXPECT_EQ(ch.transport_->transportStatus_, TransportStatus::READY);
}

TEST_F(AivUrmaUboeTest, UboeResumeAfterCleanDefersTransportUntilNewConnection)
{
    AivUrmaChannel ch(nullptr, MakeUboeDesc(), COMM_ENGINE_AIV);
    ch.local_.ep.protocol = COMM_PROTOCOL_UBOE;
    DevUbCtpConnection conn(reinterpret_cast<RdmaHandle>(0x1), IpAddress(), IpAddress(), OpMode::OPBASE);
    BuildReadyTransport(ch, conn);
    ASSERT_EQ(ch.Clean(), HCCL_SUCCESS);
    ch.devBaseAttr_.maxReadSize = 4096;
    ch.devBaseAttr_.maxWriteSize = 4096;
    UbConnBuildContext ctx{};
    ctx.protocol = LinkProtocol::UBOE;
    ctx.locAddr = IpAddress("10.1.0.1");
    MOCKER(HccpRaGetDevBaseAttr).expects(once()).will(returnValue(HCCL_SUCCESS));
    MOCKER(PrepareUbConnBuildContext)
        .expects(once())
        .with(mockcpp::any(), mockcpp::any(), mockcpp::any(), outBound(ctx))
        .will(returnValue(HCCL_SUCCESS));
    IpAddress eid("::1", AF_INET6);
    MOCKER_CPP(&RdmaHandleManager::GetEidByIpv4Addr)
        .expects(once())
        .with(mockcpp::any(), outBound(eid))
        .will(returnValue(HCCL_SUCCESS));
    ASSERT_EQ(ch.Resume(), HCCL_SUCCESS);
    EXPECT_EQ(ch.uboeState_, AivUrmaChannel::UboeState::SEND_EID);
    EXPECT_EQ(ch.channelStatus_, ChannelStatus::INIT);
    EXPECT_TRUE(ch.connections_.empty());
    EXPECT_EQ(ch.transport_, nullptr);
}

TEST_F(AivUrmaUboeTest, SharedIndicesSurviveEntityCleanAndRebuild)
{
    AivUrmaChannel ch(nullptr, MakeUboeDesc(), COMM_ENGINE_AIV);
    ch.local_.ep.protocol = COMM_PROTOCOL_UBOE;
    ch.SetSharedQueue(true);
    DevUbCtpConnection conn(reinterpret_cast<RdmaHandle>(0x1), IpAddress(), IpAddress(), OpMode::OPBASE);
    uint32_t sqPi = 11, sqCi = 12, cqPi = 13, cqCi = 14;
    MOCKER(aclrtMallocWithCfg).stubs().will(invoke(StubAclrtMalloc));
    MOCKER(aclrtFree).stubs().will(invoke(StubAclrtFree));
    MOCKER(HrtMemcpy).stubs().will(invoke(StubHrtMemcpyReal));
    for (unsigned int i = 0; i < 2; ++i) {
        BuildReadyTransport(ch, conn);
        ch.sharedJettyCtx_.sqPiPtr = &sqPi;
        ch.sharedJettyCtx_.sqCiPtr = &sqCi;
        ch.sharedJettyCtx_.cqPiPtr = &cqPi;
        ch.sharedJettyCtx_.cqCiPtr = &cqCi;
        void* entityPtr = nullptr;
        ASSERT_EQ(ch.aivChannelEntity_.BuildChannelEntityToDevice(&entityPtr), HCCL_SUCCESS);
        auto* entity = static_cast<ChannelEntity*>(entityPtr);
        EXPECT_EQ(entity->sqContextAddr[0].contextInfo.ubJfs.headAddr, reinterpret_cast<uint64_t>(&sqPi));
        EXPECT_EQ(entity->cqContextAddr[0].contextInfo.ubJfc.tailAddr, reinterpret_cast<uint64_t>(&cqCi));
        ASSERT_EQ(ch.Clean(), HCCL_SUCCESS);
        EXPECT_EQ(sqPi, 11U);
        EXPECT_EQ(sqCi, 12U);
        EXPECT_EQ(cqPi, 13U);
        EXPECT_EQ(cqCi, 14U);
    }
}
