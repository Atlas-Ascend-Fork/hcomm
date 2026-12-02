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
#include "dev_ub_connection.h"
#include "aiv_urma_channel.h"
#include "orion_adpt_utils.h"
#include "orion_adapter_rts.h"
#include "rdma_handle_manager.h"
#undef protected
#undef private

// 此专用目标只验证资源构造/释放。未用到的真实 connection 依赖显式报错，
// 防止测试意外进入 Jetty 异步提交或数据面，而不是静默成功。
namespace Hccl {
RequestHandle RaUbCreateJettyAsync(RdmaHandle, const HrtRaUbCreateJettyParam&, std::vector<char>&, void*&)
{
    ADD_FAILURE() << "Unexpected asynchronous jetty creation";
    return 0;
}

RequestHandle RaUbTpImportJettyAsync(RdmaHandle, const HrtRaUbJettyImportedInParam&, std::vector<char>&, void*&)
{
    ADD_FAILURE() << "Unexpected asynchronous jetty import";
    return 0;
}

HcclResult TpManager::GetOrSetLocalPsn(const RaUbGetTpInfoParam&, const TpInfo&, uint32_t&)
{
    ADD_FAILURE() << "Unexpected UB_RTP PSN path";
    return HCCL_E_INTERNAL;
}

void HrtRaUbPostNops(JettyHandle, JettyHandle, u32) { ADD_FAILURE() << "Unexpected data-plane call"; }
HcclResult HrtUbDbSend(const HrtUbDbInfo&, aclrtStream)
{
    ADD_FAILURE() << "Unexpected data-plane call";
    return HCCL_E_INTERNAL;
}
} // namespace Hccl

// 独立 target 链接真实 dev_ub_connection.cc；仅南向设备接口来自 LLT stub。
class UboeConnectionResourceTest : public testing::Test {
protected:
    void SetUp() override { MOCKER_CPP(&Hccl::RdmaHandleManager::IsHandleValid).stubs().will(returnValue(true)); }
    void TearDown() override { GlobalMockObject::verify(); }
};

TEST_F(UboeConnectionResourceTest, AivFactoryCreatesOneDedicatedJfcPerConnection)
{
    HcommChannelDesc desc{};
    desc.remoteEndpoint.protocol = COMM_PROTOCOL_UBOE;
    hcomm::AivUrmaChannel ch(nullptr, desc, COMM_ENGINE_AIV);
    ch.local_.rdmaHandle = reinterpret_cast<void*>(0x1000);
    hcomm::UbConnBuildContext ctx{};
    ctx.protocol = Hccl::LinkProtocol::UBOE;
    ctx.sqDepth = hcomm::UB_SQ_DEPTH_NOT_SET;
    ctx.scqDepth = hcomm::UB_SCQ_DEPTH_NOT_SET;
    ch.devBaseAttr_.maxReadSize = 4096;
    ch.devBaseAttr_.maxWriteSize = 8192;
    MOCKER(Hccl::HrtRaUbCreateJfcUserCtl)
        .expects(exactly(2))
        .will(returnValue(Hccl::JfcHandle(101)))
        .then(returnValue(Hccl::JfcHandle(102)));
    MOCKER(Hccl::HrtRaUbDestroyJfc).expects(exactly(2));
    std::unique_ptr<Hccl::DevUbConnection> first;
    std::unique_ptr<Hccl::DevUbConnection> second;
    ASSERT_EQ(ch.CreateUbConnectionByProtocol(ctx, first), HCCL_SUCCESS);
    ASSERT_EQ(ch.CreateUbConnectionByProtocol(ctx, second), HCCL_SUCCESS);
    ASSERT_NE(first, nullptr);
    ASSERT_NE(second, nullptr);
    EXPECT_EQ(first->jfcHandle, 101U);
    EXPECT_EQ(second->jfcHandle, 102U);
    EXPECT_EQ(first->jfcMode, Hccl::HrtUbJfcMode::USER_CTL);
    EXPECT_EQ(first->maxReadSize, 4096U);
    EXPECT_EQ(first->maxWriteSize, 8192U);
}

TEST_F(UboeConnectionResourceTest, SharedConnectionsKeepPeerTpAndReleaseIndependently)
{
    auto makeConnection = [](const char* eid, const char* ip) {
        return std::make_unique<Hccl::DevUbUboeConnection>(
            reinterpret_cast<void*>(0x1000), Hccl::IpAddress("::1", AF_INET6), Hccl::IpAddress(eid, AF_INET6),
            Hccl::OpMode::OPBASE, true, Hccl::HrtUbJfcMode::USER_CTL, Hccl::IpAddress("10.1.0.1"), Hccl::IpAddress(ip),
            4, 16, COMM_ENGINE_AIV, Hccl::UB_SQ_DEPTH_NOT_SET, Hccl::UB_SCQ_DEPTH_NOT_SET,
            Hccl::DevUbConnection::JettyMode::EXTERNAL_INJECT);
    };
    MOCKER(Hccl::HrtRaUbCreateJfcUserCtl).expects(never());
    uint32_t released = 0;
    auto first = makeConnection("::2", "10.1.0.2");
    auto second = makeConnection("::3", "10.1.0.3");
    first->tpInfo.tpHandle = 101;
    second->tpInfo.tpHandle = 102;
    auto inject = [&released](Hccl::DevUbConnection& conn) {
        uint8_t key[Hccl::HRT_UB_QP_KEY_MAX_LEN]{};
        Hccl::CqCreateInfo cq{};
        auto acquireRemote = [](const uint8_t*, uint32_t, bool&, Hccl::TargetJettyHandle&, void*&, uint32_t&) {
            ADD_FAILURE() << "Unexpected remote import";
            return HCCL_E_INTERNAL;
        };
        auto publishRemote = [](const uint8_t*, uint32_t, Hccl::TargetJettyHandle, void*, uint32_t) {
            ADD_FAILURE() << "Unexpected remote publish";
            return HCCL_E_INTERNAL;
        };
        return conn.SetSharedJettyFields(
            42, reinterpret_cast<void*>(0x42), 7, 0x1000, 0x2000, key, sizeof(key), 8192, 43, cq, 100, &released,
            [&released](void*) {
                ++released;
            },
            acquireRemote, publishRemote);
    };
    ASSERT_EQ(inject(*first), HCCL_SUCCESS);
    ASSERT_EQ(inject(*second), HCCL_SUCCESS);
    EXPECT_EQ(first->jettyHandle, second->jettyHandle);
    EXPECT_EQ(first->jfcHandle, second->jfcHandle);
    EXPECT_FALSE(first->rmtAddr == second->rmtAddr);
    EXPECT_FALSE(first->rmtIpv4Addr == second->rmtIpv4Addr);
    MOCKER(Hccl::ReleaseUbConnectionTp).expects(exactly(2)).will(returnValue(HCCL_SUCCESS));
    first.reset();
    EXPECT_EQ(released, 1U);
    EXPECT_EQ(second->tpInfo.tpHandle, 102U);
    EXPECT_EQ(second->jfcHandle, 43U);
    second.reset();
    EXPECT_EQ(released, 2U);
}
