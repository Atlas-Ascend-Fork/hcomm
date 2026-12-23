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
#include "mockcpp/mokc.h"
#include <mockcpp/mockcpp.hpp>
#include <vector>

#include "hccp.h"
#include "orion_adapter_hccp.h"
#include "socket.h"
#include "network_api_exception.h"

using namespace Hccl;

namespace {
constexpr u64 UT_BLOCK_IO_4G = 4ULL * 1024 * 1024 * 1024;
FdHandle fakeFdHandle = (FdHandle)0x200;
void* fakeData = (void*)0x100;

void MockRaSocketSend(int ret, unsigned long long sentSize)
{
    MOCKER(RaSocketSend)
        .stubs()
        .with(mockcpp::any(), mockcpp::any(), mockcpp::any(), outBoundP(&sentSize, sizeof(sentSize)))
        .will(returnValue(ret));
}

void MockRaSocketRecv(int ret, unsigned long long recvSize)
{
    MOCKER(RaSocketRecv)
        .stubs()
        .with(mockcpp::any(), mockcpp::any(), mockcpp::any(), outBoundP(&recvSize, sizeof(recvSize)))
        .will(returnValue(ret));
}

void MockEnvLinkTimeoutGet(int timeout) { MOCKER(EnvLinkTimeoutGet).stubs().will(returnValue(timeout)); }
} // namespace

class SocketBlockIoTest : public testing::Test {
protected:
    void TearDown() override { GlobalMockObject::verify(); }
};

TEST_F(SocketBlockIoTest, Ut_HrtRaSocketBlockSend_When_SendOnceComplete_Expect_Success)
{
    MockRaSocketSend(0, 100);
    MockEnvLinkTimeoutGet(1);
    EXPECT_NO_THROW(HrtRaSocketBlockSend(fakeFdHandle, fakeData, 100));
}

TEST_F(SocketBlockIoTest, Ut_HrtRaSocketBlockSend_When_SizeIs4G_Expect_Success)
{
    MockRaSocketSend(0, UT_BLOCK_IO_4G);
    MockEnvLinkTimeoutGet(1);
    EXPECT_NO_THROW(HrtRaSocketBlockSend(fakeFdHandle, fakeData, UT_BLOCK_IO_4G));
}

TEST_F(SocketBlockIoTest, Ut_HrtRaSocketBlockSend_When_SentSizeExceeds_Expect_Throw_NetworkApiException)
{
    MockRaSocketSend(0, 150);
    MockEnvLinkTimeoutGet(1);
    EXPECT_THROW(HrtRaSocketBlockSend(fakeFdHandle, fakeData, 100), NetworkApiException);
}

TEST_F(SocketBlockIoTest, Ut_HrtRaSocketBlockSend_When_SendError_Expect_Throw_NetworkApiException)
{
    MockRaSocketSend(1, 0);
    MockEnvLinkTimeoutGet(1);
    EXPECT_THROW(HrtRaSocketBlockSend(fakeFdHandle, fakeData, 100), NetworkApiException);
}

TEST_F(SocketBlockIoTest, Ut_HrtRaSocketBlockSend_When_NoProgressTimeout_Expect_Throw_NetworkApiException)
{
    MockRaSocketSend(0, 0);
    MockEnvLinkTimeoutGet(0);
    EXPECT_THROW(HrtRaSocketBlockSend(fakeFdHandle, fakeData, 100), NetworkApiException);
}

TEST_F(SocketBlockIoTest, Ut_HrtRaSocketBlockSend_When_EagainUntilTimeout_Expect_Throw_NetworkApiException)
{
    MockRaSocketSend(SOCK_EAGAIN, 0);
    MockEnvLinkTimeoutGet(0);
    EXPECT_THROW(HrtRaSocketBlockSend(fakeFdHandle, fakeData, 100), NetworkApiException);
}

TEST_F(SocketBlockIoTest, Ut_HrtRaSocketBlockRecv_When_SizeIs4G_Expect_Success)
{
    MockRaSocketRecv(0, UT_BLOCK_IO_4G);
    MockEnvLinkTimeoutGet(1);
    EXPECT_NO_THROW(HrtRaSocketBlockRecv(fakeFdHandle, fakeData, UT_BLOCK_IO_4G));
}

TEST_F(SocketBlockIoTest, Ut_SocketSendRecv_When_BlockIoMocked_Expect_ReturnTrue)
{
    MOCKER(HrtRaSocketBlockSend).stubs().will(returnValue(true));
    MOCKER(HrtRaSocketBlockRecv).stubs().will(returnValue(true));
    Socket socket(
        nullptr, IpAddress("192.168.1.8"), 60001, IpAddress("10.0.0.10"), "ut_socket_block_io", SocketRole::CLIENT,
        NicType::HOST_NIC_TYPE);
    std::vector<u8> buf(16, 0);
    EXPECT_TRUE(socket.Send(buf.data(), buf.size()));
    EXPECT_TRUE(socket.Send(buf.data(), UT_BLOCK_IO_4G));
    EXPECT_TRUE(socket.Recv(buf.data(), buf.size()));
    EXPECT_TRUE(socket.Recv(buf.data(), UT_BLOCK_IO_4G));
}
