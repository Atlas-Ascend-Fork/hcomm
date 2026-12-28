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

#include <cstring>
#include <memory>
#include <vector>

#include "hccl_network.h"
#include "hccl_socket.h"
#include "transport_ipc_mem.h"

namespace hccl {

namespace {
    constexpr u32 TEST_CAPACITY = 256;
    constexpr u32 TEST_OVER_CAPACITY_COUNT = 257;
    constexpr char TEST_SENTINEL_BYTE = 0x5A;

    static u32 g_fakeCount = 0;
    static u32 g_recvCalls = 0;
    static bool g_descRecvCalled = false;
    static u32 g_descRecvLen = 0;

    void ResetRecvStubState()
    {
        g_fakeCount = 0;
        g_recvCalls = 0;
        g_descRecvCalled = false;
        g_descRecvLen = 0;
    }

    HcclResult StubRecv(HcclSocket* that, void* recvBuf, u32 recvBufLen, u32 timeout)
    {
        (void)that;
        (void)timeout;
        g_recvCalls++;
        if (g_recvCalls == 1) {
            if (recvBuf != nullptr && recvBufLen >= sizeof(u32)) {
                *static_cast<u32*>(recvBuf) = g_fakeCount;
            }
            return HCCL_SUCCESS;
        }
        g_descRecvCalled = true;
        g_descRecvLen = recvBufLen;
        if (recvBuf != nullptr) {
            memset_s(recvBuf, recvBufLen, 0, recvBufLen);
        }
        return HCCL_SUCCESS;
    }
} // namespace

class TransportMemTest : public testing::Test {
protected:
    void SetUp() override
    {
        ResetRecvStubState();
        TransportMem::AttrInfo attrInfo{};
        attrInfo.localRankId = 3;
        attrInfo.remoteRankId = 4;
        std::unique_ptr<NotifyPool> notifyPool;
        HcclNetDevCtx netDevCtx = nullptr;
        HcclDispatcher dispatcher = nullptr;
        transportMem_ = std::make_shared<TransportIpcMem>(notifyPool, netDevCtx, dispatcher, attrInfo);
        socket_ = std::make_shared<HcclSocket>(
            "ut_transport_mem", static_cast<HcclNetDevCtx>(&devContext_), ipAddr_, 16666,
            HcclSocketRole::SOCKET_ROLE_CLIENT);
        ASSERT_EQ(transportMem_->SetDataSocket(socket_), HCCL_SUCCESS);
        MOCKER_CPP(&HcclSocket::Recv, HcclResult(HcclSocket::*)(void*, u32, u32))
            .stubs()
            .will(mockcpp::invoke(StubRecv));
    }

    void TearDown() override
    {
        // 校验 mock 调用并清理 mock hook，避免影响同进程后续测试
        GlobalMockObject::verify();
        GlobalMockObject::reset();
        socket_.reset();
        transportMem_.reset();
    }

    std::shared_ptr<TransportMem> transportMem_;
    std::shared_ptr<HcclSocket> socket_;
    NetDevContext devContext_{};
    HcclIpAddress ipAddr_{};
};

TEST_F(TransportMemTest, UT_ReceiveRemoteMemDesc_When_CountExceedsCapacity_expect_return_HCCL_E_INTERNAL)
{
    std::vector<TransportMem::RmaMemDesc> array(TEST_CAPACITY);
    memset_s(
        array.data(), array.size() * sizeof(TransportMem::RmaMemDesc), TEST_SENTINEL_BYTE,
        array.size() * sizeof(TransportMem::RmaMemDesc));
    TransportMem::RmaMemDescs remoteMemDescs = {array.data(), TEST_CAPACITY};
    u32 actualNumOfRemote = 0;
    g_fakeCount = TEST_OVER_CAPACITY_COUNT;

    HcclResult ret = transportMem_->ReceiveRemoteMemDesc(remoteMemDescs, actualNumOfRemote);

    EXPECT_EQ(ret, HCCL_E_INTERNAL);
    EXPECT_EQ(actualNumOfRemote, TEST_OVER_CAPACITY_COUNT);
    EXPECT_FALSE(g_descRecvCalled);
    EXPECT_EQ(remoteMemDescs.arrayLength, TEST_CAPACITY);
    std::vector<char> expected(array.size() * sizeof(TransportMem::RmaMemDesc), TEST_SENTINEL_BYTE);
    EXPECT_EQ(memcmp(array.data(), expected.data(), expected.size()), 0);
}

TEST_F(TransportMemTest, UT_ReceiveRemoteMemDesc_When_CountEqualsCapacity_expect_return_HCCL_SUCCESS)
{
    std::vector<TransportMem::RmaMemDesc> array(TEST_CAPACITY);
    TransportMem::RmaMemDescs remoteMemDescs = {array.data(), TEST_CAPACITY};
    u32 actualNumOfRemote = 0;
    g_fakeCount = TEST_CAPACITY;

    HcclResult ret = transportMem_->ReceiveRemoteMemDesc(remoteMemDescs, actualNumOfRemote);

    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_TRUE(g_descRecvCalled);
    EXPECT_EQ(g_descRecvLen, TEST_CAPACITY * sizeof(TransportMem::RmaMemDesc));
    EXPECT_EQ(actualNumOfRemote, TEST_CAPACITY);
    EXPECT_EQ(remoteMemDescs.arrayLength, TEST_CAPACITY);
}

TEST_F(TransportMemTest, UT_ReceiveRemoteMemDesc_When_CountZero_expect_return_HCCL_SUCCESS)
{
    std::vector<TransportMem::RmaMemDesc> array(TEST_CAPACITY);
    TransportMem::RmaMemDescs remoteMemDescs = {array.data(), TEST_CAPACITY};
    u32 actualNumOfRemote = 0;
    g_fakeCount = 0;

    HcclResult ret = transportMem_->ReceiveRemoteMemDesc(remoteMemDescs, actualNumOfRemote);

    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_FALSE(g_descRecvCalled);
    EXPECT_EQ(actualNumOfRemote, 0);
    EXPECT_EQ(remoteMemDescs.arrayLength, 0);
}
} // namespace hccl
