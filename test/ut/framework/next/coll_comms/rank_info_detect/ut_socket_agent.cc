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
#include <mockcpp/mokc.h>
#include <mockcpp/mockcpp.hpp>
#include <chrono>
#include <cstring>
#include <memory>
#include <vector>
#include "socket.h"
#include "socket_agent.h"

using namespace Hccl;

class SocketAgentTest : public testing::Test {
protected:
    void SetUp() override
    {
        socketHandle = new int(0);
        socket_ = std::make_unique<Socket>(
            socketHandle, IpAddress("192.168.1.8"), 60001, IpAddress("10.0.0.10"), "ut_socket_agent",
            SocketRole::CLIENT, NicType::DEVICE_NIC_TYPE);
        agent_ = std::make_unique<SocketAgent>(socket_.get());
        incoming_.clear();
        eagainFirst_ = 0;
        feedCap_ = 0;
        peerClosed_ = false;
        iRecvRet_ = HCCL_SUCCESS;
        bufTotal_ = 0; // 由各用例按接收缓冲区大小设置
        delivered_ = 0;
        iRecvCalls_ = 0;
        MOCKER_CPP(&Socket::IRecv).stubs().will(invoke(&SocketAgentTest::IRecvStub));
    }

    void TearDown() override
    {
        GlobalMockObject::verify();
        socket_.reset();
        delete static_cast<int*>(socketHandle);
        socketHandle = nullptr;
    }

    // IRecv 桩数据源
    static std::vector<u8> incoming_;
    static u32 eagainFirst_;     // 前若干次 IRecv 先返回 E_AGAIN
    static u64 feedCap_;         // 单次 IRecv 最多投递字节数，0 为不限
    static bool peerClosed_;     // IRecv 返回 SUCCESS 且 recvSize==0，触发对端关闭分支
    static HcclResult iRecvRet_; // IRecv 直接返回的错误码
    static u64 bufTotal_;        // 用例设置的接收缓冲区总长
    static u64 delivered_;
    static u32 iRecvCalls_; // IRecv 调用次数，供用例断言轮询行为

    static HcclResult IRecvStub(Socket*, void* data, u64 size, u64& recvSize)
    {
        iRecvCalls_++;
        recvSize = 0;
        if (peerClosed_) {
            return HCCL_SUCCESS; // SUCCESS 且 recvSize==0，触发对端关闭分支
        }
        if (iRecvRet_ != HCCL_SUCCESS) {
            return iRecvRet_; // 非 SUCCESS 非 E_AGAIN 的 IRecv 错误
        }
        if (size > bufTotal_ - delivered_) {
            return HCCL_E_TCP_TRANSFER;
        }
        if (eagainFirst_ > 0) {
            eagainFirst_--;
            return HCCL_E_AGAIN;
        }
        const u64 avail = (incoming_.size() < size) ? incoming_.size() : size;
        if (avail == 0) {
            return HCCL_E_AGAIN;
        }
        const u64 feed = (feedCap_ == 0) ? avail : (avail < feedCap_ ? avail : feedCap_);
        if (memcpy_s(data, feed, incoming_.data(), feed) != EOK) {
            return HCCL_E_TCP_TRANSFER;
        }
        incoming_.erase(incoming_.begin(), incoming_.begin() + feed);
        delivered_ += feed;
        recvSize = feed;
        return HCCL_SUCCESS;
    }

    std::unique_ptr<Socket> socket_{nullptr};
    std::unique_ptr<SocketAgent> agent_{nullptr};
    SocketHandle socketHandle{nullptr};
};

std::vector<u8> SocketAgentTest::incoming_;
u32 SocketAgentTest::eagainFirst_ = 0;
u64 SocketAgentTest::feedCap_ = 0;
bool SocketAgentTest::peerClosed_ = false;
HcclResult SocketAgentTest::iRecvRet_ = HCCL_SUCCESS;
u64 SocketAgentTest::bufTotal_ = 0;
u64 SocketAgentTest::delivered_ = 0;
u32 SocketAgentTest::iRecvCalls_ = 0;

// 分包收满：先 E_AGAIN 一次走轮询等待
TEST_F(SocketAgentTest, Ut_RecvWithDeadline_When_EagainAndTrickleFeed_Expect_Success)
{
    const std::vector<u8> payload = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    incoming_ = payload;
    eagainFirst_ = 1;
    feedCap_ = 3;

    std::vector<u8> recvBuf(payload.size(), 0);
    bufTotal_ = recvBuf.size();
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    EXPECT_TRUE(agent_->RecvWithDeadline(recvBuf.data(), recvBuf.size(), deadline));
    EXPECT_EQ(recvBuf, payload);
}

// 超时：恒 E_AGAIN（对端已连接但停发数据），deadline 留出轮询窗口而非用已过期时间点
TEST_F(SocketAgentTest, Ut_RecvWithDeadline_When_DeadlineReached_Expect_Fail)
{
    eagainFirst_ = 1000000;
    std::vector<u8> recvBuf(8, 0);
    bufTotal_ = recvBuf.size();
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(50);
    EXPECT_FALSE(agent_->RecvWithDeadline(recvBuf.data(), recvBuf.size(), deadline));
    // 多轮轮询后在循环内超时返回，而非首轮 E_AGAIN 即返回
    EXPECT_GT(iRecvCalls_, 1U);
}

// 对端关闭：IRecv 返回 SUCCESS 但 recvSize==0，返回 false
TEST_F(SocketAgentTest, Ut_RecvWithDeadline_When_PeerClosed_Expect_Fail)
{
    peerClosed_ = true;
    std::vector<u8> recvBuf(8, 0);
    bufTotal_ = recvBuf.size();
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    EXPECT_FALSE(agent_->RecvWithDeadline(recvBuf.data(), recvBuf.size(), deadline));
}

// IRecv 错误：非 SUCCESS 非 E_AGAIN 的返回码，直接返回 false
TEST_F(SocketAgentTest, Ut_RecvWithDeadline_When_IRecvError_Expect_Fail)
{
    iRecvRet_ = HCCL_E_TCP_TRANSFER;
    std::vector<u8> recvBuf(8, 0);
    bufTotal_ = recvBuf.size();
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    EXPECT_FALSE(agent_->RecvWithDeadline(recvBuf.data(), recvBuf.size(), deadline));
}

namespace {
std::vector<u64> blkSendSizes;
std::vector<u64> blkRecvSizes;
u64 blkRecvNextLen = 0;
bool blkRecvTruncate = false;

bool BlkSendStub(Socket*, const void*, u64 size)
{
    blkSendSizes.push_back(size);
    return true;
}

bool BlkRecvStub(Socket*, void* data, u64 size)
{
    blkRecvSizes.push_back(size);
    if (blkRecvTruncate) {
        return false;
    }
    if (size == sizeof(u64)) {
        *static_cast<u64*>(data) = blkRecvNextLen;
    }
    return true;
}
} // namespace

TEST_F(SocketAgentTest, Ut_RecvMsgLen_When_ValidLength_Expect_Success)
{
    blkRecvNextLen = 100;
    blkRecvTruncate = false;
    blkRecvSizes.clear();
    MOCKER_CPP(&Socket::Recv).stubs().will(invoke(BlkRecvStub));

    u64 revMsgLen = 0;
    EXPECT_TRUE(agent_->RecvMsgLen(revMsgLen));
    EXPECT_EQ(revMsgLen, 100U);
    EXPECT_EQ(blkRecvSizes, std::vector<u64>({sizeof(u64)}));
}

TEST_F(SocketAgentTest, Ut_RecvMsgLen_When_ZeroOrOverLimit_Expect_Fail)
{
    blkRecvTruncate = false;
    MOCKER_CPP(&Socket::Recv).stubs().will(invoke(BlkRecvStub));

    for (u64 len : {u64{0}, MAX_BUFFER_LEN + 1}) {
        blkRecvNextLen = len;
        u64 revMsgLen = 0;
        EXPECT_FALSE(agent_->RecvMsgLen(revMsgLen));
    }
}

TEST_F(SocketAgentTest, Ut_RecvMsgBody_When_RecvFail_Expect_Fail)
{
    blkRecvTruncate = true;
    blkRecvSizes.clear();
    MOCKER_CPP(&Socket::Recv).stubs().will(invoke(BlkRecvStub));

    std::vector<u8> recvBuf(16, 0);
    EXPECT_FALSE(agent_->RecvMsgBody(recvBuf.data(), recvBuf.size()));
    EXPECT_EQ(blkRecvSizes, std::vector<u64>({16U}));
}

TEST_F(SocketAgentTest, Ut_RecvMsgBody_When_Exactly4G_Expect_SingleFullRecv)
{
    blkRecvTruncate = false;
    blkRecvSizes.clear();
    MOCKER_CPP(&Socket::Recv).stubs().will(invoke(BlkRecvStub));

    std::vector<u8> recvBuf(8, 0);
    EXPECT_TRUE(agent_->RecvMsgBody(recvBuf.data(), MAX_BUFFER_LEN));
    EXPECT_EQ(blkRecvSizes, std::vector<u64>({MAX_BUFFER_LEN}));
}

TEST_F(SocketAgentTest, Ut_SendMsg_When_Exactly4G_Expect_SingleFullSend)
{
    blkSendSizes.clear();
    MOCKER_CPP(&Socket::Send).stubs().will(invoke(BlkSendStub));

    std::vector<u8> sendBuf(8, 0);
    EXPECT_EQ(agent_->SendMsg(sendBuf.data(), MAX_BUFFER_LEN), HCCL_SUCCESS);
    EXPECT_EQ(blkSendSizes, std::vector<u64>({sizeof(u64), MAX_BUFFER_LEN}));
}

TEST_F(SocketAgentTest, Ut_RecvMsg_When_Normal_Expect_Success)
{
    blkRecvNextLen = 16;
    blkRecvTruncate = false;
    blkRecvSizes.clear();
    MOCKER_CPP(&Socket::Recv).stubs().will(invoke(BlkRecvStub));

    std::vector<u8> recvBuf(16, 0);
    u64 revMsgLen = 0;
    EXPECT_TRUE(agent_->RecvMsg(recvBuf.data(), revMsgLen));
    EXPECT_EQ(revMsgLen, 16U);
    EXPECT_EQ(blkRecvSizes, std::vector<u64>({sizeof(u64), 16U}));
}

TEST_F(SocketAgentTest, Ut_RecvMsg_When_ExceedsCallerMaxLen_Expect_FailWithoutBodyRecv)
{
    blkRecvNextLen = 16;
    blkRecvTruncate = false;
    blkRecvSizes.clear();
    MOCKER_CPP(&Socket::Recv).stubs().will(invoke(BlkRecvStub));

    std::vector<u8> recvBuf(16, 0);
    u64 revMsgLen = 0;
    EXPECT_FALSE(agent_->RecvMsg(recvBuf.data(), revMsgLen, 8));
    EXPECT_EQ(blkRecvSizes, std::vector<u64>({sizeof(u64)}));
}
