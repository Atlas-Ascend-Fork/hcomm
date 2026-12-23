/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <mockcpp/mockcpp.hpp>
#include <securec.h>
#include <chrono>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include "op_retry_agent.h"
#include "op_retry_manager.h"
#include "op_retry_server.h"

namespace {
using namespace hcomm;

class OpRetryStateMachineTest : public testing::Test {
protected:
    using Clock = std::chrono::steady_clock;

    static Clock::time_point ReadClock() { return now_; }

    static void AdvanceClock(u32)
    {
        ++sleepCalls_;
        now_ += sleepStep_;
    }

    static HcclResult
    Receive(OpRetryBase*, RetryContext*, std::shared_ptr<Hccl::Socket>, void* data, u64 size, s32, const std::string&)
    {
        ++receiveCalls_;
        if (receiveResult_ != HCCL_SUCCESS) {
            return receiveResult_;
        }
        if (pendingReads_ > 0) {
            --pendingReads_;
            return HCCL_E_AGAIN;
        }
        if (receiveBytes_.empty()) {
            return HCCL_E_AGAIN;
        }
        if (size != receiveBytes_.size() || memcpy_s(data, size, receiveBytes_.data(), size) != EOK) {
            return HCCL_E_INTERNAL;
        }
        receiveBytes_.clear();
        return HCCL_SUCCESS;
    }

    static HcclResult
    Send(OpRetryBase*, RetryContext*, std::shared_ptr<Hccl::Socket>, void* data, u64 size, s32, const std::string&)
    {
        const auto* bytes = static_cast<const u8*>(data);
        sentBytes_.assign(bytes, bytes + size);
        return HCCL_SUCCESS;
    }

    static HcclResult ReadHdc(hccl::HDCommunicate*, u32 offset, u32 size, u8* data)
    {
        if (offset != 0 || size != sizeof(deviceStatus_)) {
            return HCCL_E_PARA;
        }
        return memcpy_s(data, size, &deviceStatus_, sizeof(deviceStatus_)) == EOK ? HCCL_SUCCESS : HCCL_E_INTERNAL;
    }

    static HcclResult WriteHdc(hccl::HDCommunicate*, u32 offset, u32 size, u8* data)
    {
        ++writeCalls_;
        if (writeResult_ != HCCL_SUCCESS) {
            return writeResult_;
        }
        if (offset == sizeof(deviceCommand_) && size == sizeof(deviceChannelParamAddr_)) {
            return memcpy_s(&deviceChannelParamAddr_, sizeof(deviceChannelParamAddr_), data, size) == EOK ?
                       HCCL_SUCCESS :
                       HCCL_E_INTERNAL;
        }
        if (offset != 0 || size != sizeof(deviceCommand_)) {
            return HCCL_E_PARA;
        }
        return memcpy_s(&deviceCommand_, sizeof(deviceCommand_), data, size) == EOK ? HCCL_SUCCESS : HCCL_E_INTERNAL;
    }

    template <typename T>
    static void QueuePacket(const T& packet)
    {
        const auto* bytes = reinterpret_cast<const u8*>(&packet);
        receiveBytes_.assign(bytes, bytes + sizeof(packet));
    }

    template <typename T>
    static T SentPacket()
    {
        T packet{};
        EXPECT_EQ(sentBytes_.size(), sizeof(packet));
        EXPECT_EQ(memcpy_s(&packet, sizeof(packet), sentBytes_.data(), sentBytes_.size()), EOK);
        return packet;
    }

    void SetUp() override
    {
        now_ = Clock::time_point{};
        sleepStep_ = std::chrono::seconds(OP_RETRY_SEND_RECV_TIMEOUT + OP_RETRY_WAIT_AICPU_TIMEOUT + 1);
        sleepCalls_ = receiveCalls_ = pendingReads_ = writeCalls_ = 0;
        receiveResult_ = writeResult_ = HCCL_SUCCESS;
        receiveBytes_.clear();
        sentBytes_.clear();
        deviceCommand_ = hcomm::OpRetryKfcCommand::NONE;
        deviceChannelParamAddr_ = 0;
        deviceStatus_ = hcomm::OpRetryKfcExecStatus{};
        deviceStatus_.kfcStatus = hcomm::OpRetryKfcStatus::OPRETRY_RUNNING;
        deviceStatus_.kfcError = hcomm::OpRetryKfcErrType::NONE;

        param_.group = "op_retry_behavior_ut";
        param_.agentInfo.hostIP = Hccl::IpAddress("127.0.0.1");
        param_.agentInfo.deviceIP = Hccl::IpAddress("127.0.0.2");
        param_.agentInfo.linkTimeout = 1;
        param_.agentInfo.retryMaxCnt = 3;
        param_.h2dPtr = std::make_shared<hccl::HDCommunicate>();
        param_.d2hPtr = std::make_shared<hccl::HDCommunicate>();
        param_.opRetryThreadResPtr = std::make_shared<OpRetryThreadRes>();
        param_.opRetryHostChannelResPtr = std::make_shared<OpRetryChannelRes>();
        param_.opRetryDeviceChannelResPtr = std::make_shared<OpRetryChannelRes>();
        param_.agentConnection = std::make_shared<Hccl::Socket>(
            nullptr, param_.agentInfo.hostIP, 0, param_.agentInfo.deviceIP, param_.group, Hccl::SocketRole::CLIENT,
            Hccl::NicType::HOST_NIC_TYPE);
        agent_ = std::make_unique<RetryContext>(param_, nullptr);
        std::map<u32, std::shared_ptr<Hccl::Socket>> sockets{{0, param_.agentConnection}};
        server_ = std::make_unique<RetryContext>(sockets, nullptr, param_.agentInfo);
        agent_->GetAgentRetryInfo().opInfo = deviceStatus_;
        server_->GetServerSockets().at(0).agentRetryInfo.opInfo = deviceStatus_;
        server_->GetNeedRetryServerRanks().push_back(0);

        MOCKER(Clock::now).stubs().will(mockcpp::invoke(ReadClock));
        MOCKER(SaluSleep).stubs().will(invoke(AdvanceClock));
        // 测试目标与 hccl_llt 均有 Socket 实现，在状态机传输边界打桩以避免命中不同符号
        MOCKER_CPP(&OpRetryBase::Recv).stubs().will(invoke(Receive));
        MOCKER_CPP(&OpRetryBase::Send).stubs().will(invoke(Send));
        MOCKER_CPP(&hccl::HDCommunicate::Get).stubs().will(invoke(ReadHdc));
        MOCKER_CPP(&hccl::HDCommunicate::Put).stubs().will(invoke(WriteHdc));
    }

    void TearDown() override { GlobalMockObject::verify(); }

    OpRetryAgentParam param_{};
    std::unique_ptr<RetryContext> agent_;
    std::unique_ptr<RetryContext> server_;
    inline static Clock::time_point now_{};
    inline static std::chrono::seconds sleepStep_{0};
    inline static u32 sleepCalls_ = 0;
    inline static u32 receiveCalls_ = 0;
    inline static u32 pendingReads_ = 0;
    inline static u32 writeCalls_ = 0;
    inline static HcclResult receiveResult_ = HCCL_SUCCESS;
    inline static HcclResult writeResult_ = HCCL_SUCCESS;
    inline static std::vector<u8> receiveBytes_;
    inline static std::vector<u8> sentBytes_;
    inline static hcomm::OpRetryKfcCommand deviceCommand_{hcomm::OpRetryKfcCommand::NONE};
    inline static uint64_t deviceChannelParamAddr_{0};
    inline static hcomm::OpRetryKfcExecStatus deviceStatus_{};
};

TEST_F(OpRetryStateMachineTest, RunningAgentReportsSdmaFaultOnNextDevicePoll)
{
    param_.isEnableUbSdmaRetry = true;
    agent_ = std::make_unique<RetryContext>(param_, nullptr);
    ASSERT_EQ(CreateOpRetryAgentByState(RETRY_STATE_AGENT_RUNNING, agent_.get()), HCCL_SUCCESS);
    now_ += std::chrono::seconds(OP_RETRY_POLL_AICPU_ERROR_INTERVAL + 1);
    deviceStatus_.kfcError = hcomm::OpRetryKfcErrType::SDMA_UB;
    ASSERT_EQ(agent_->Request(), HCCL_SUCCESS);
    EXPECT_EQ(agent_->GetRetryState(), RETRY_STATE_RESP_AICPU_ERR);
    EXPECT_EQ(receiveCalls_, 0U);
}

TEST_F(OpRetryStateMachineTest, RunningAgentRepliesToKeepaliveWithCurrentOperation)
{
    ASSERT_EQ(CreateOpRetryAgentByState(RETRY_STATE_AGENT_RUNNING, agent_.get()), HCCL_SUCCESS);
    now_ += std::chrono::seconds(OP_RETRY_KEEP_INTERVAL + 1);
    deviceStatus_.kfcRetryInfo.opId.index = 19;
    RetryCommandInfo command{};
    command.command = RETRY_CMD_RUNNING;
    QueuePacket(command);
    ASSERT_EQ(agent_->Request(), HCCL_SUCCESS);
    EXPECT_EQ(agent_->GetRetryState(), RETRY_STATE_AGENT_RUNNING);
    EXPECT_EQ(SentPacket<AgentRetryInfo>().opInfo.kfcRetryInfo.opId.index, 19U);
}

TEST_F(OpRetryStateMachineTest, AgentErrorResponseWaitsForFailureCommandAndExitsDevice)
{
    OpRetryAgentRunning running;
    ASSERT_EQ(running.ProcessError(agent_.get()), HCCL_SUCCESS);
    ASSERT_EQ(agent_->GetRetryState(), RETRY_STATE_RESP_RUNNING_ERR);
    ASSERT_EQ(agent_->Request(), HCCL_SUCCESS);
    EXPECT_EQ(SentPacket<AgentRetryInfo>().retryState, RETRY_STATE_RESP_RUNNING_ERR);
    ASSERT_EQ(agent_->GetRetryState(), RETRY_STATE_WAIT_CMD_RETRY_FAIL);

    RetryCommandInfo command{};
    command.command = RETRY_CMD_RETRY_FAIL;
    QueuePacket(command);
    ASSERT_EQ(agent_->Request(), HCCL_SUCCESS);
    ASSERT_EQ(agent_->GetRetryState(), RETRY_STATE_AGENT_RETRY_FAIL);
    EXPECT_FALSE(agent_->GetAgentRetryInfo().isNeedReportOpRetryErr);
    ASSERT_EQ(agent_->Request(), HCCL_SUCCESS);
    EXPECT_EQ(deviceCommand_, hcomm::OpRetryKfcCommand::OPRETRY_EXIT);
    EXPECT_EQ(agent_->GetRetryState(), RETRY_STATE_AGENT_RUNNING);
}

TEST_F(OpRetryStateMachineTest, ConstraintFailureCommandsDeviceToReportRetryError)
{
    ASSERT_EQ(CreateOpRetryAgentByState(RETRY_STATE_WAIT_CMD_RETRY_FAIL, agent_.get()), HCCL_SUCCESS);
    RetryCommandInfo command{};
    command.command = RETRY_CMD_RETRY_CONSTRAINT_FAIL;
    QueuePacket(command);
    ASSERT_EQ(agent_->Request(), HCCL_SUCCESS);
    ASSERT_EQ(agent_->GetRetryState(), RETRY_STATE_AGENT_RETRY_FAIL);
    EXPECT_TRUE(agent_->GetAgentRetryInfo().isNeedReportOpRetryErr);
    ASSERT_EQ(agent_->Request(), HCCL_SUCCESS);
    EXPECT_EQ(deviceCommand_, hcomm::OpRetryKfcCommand::OPRETRY_REPORT_RETRY_ERR);
}

TEST_F(OpRetryStateMachineTest, CommandHdcFailurePropagatesThroughProcessError)
{
    ASSERT_EQ(CreateOpRetryAgentByState(RETRY_STATE_WAIT_CMD_STOP_AICPU, agent_.get()), HCCL_SUCCESS);
    RetryCommandInfo command{};
    command.command = RETRY_CMD_STOP_AICPU;
    QueuePacket(command);
    writeResult_ = HCCL_E_RUNTIME;
    EXPECT_EQ(agent_->Request(), HCCL_E_RUNTIME);
    EXPECT_EQ(agent_->GetRetryState(), RETRY_STATE_RESP_RUNNING_ERR);
    EXPECT_TRUE(agent_->IsOpRetryQuit());
    EXPECT_EQ(writeCalls_, 1U);
    EXPECT_EQ(sleepCalls_, 0U);
}

TEST_F(OpRetryStateMachineTest, SocketFailurePropagatesWithoutWaitingForTimeout)
{
    ASSERT_EQ(CreateOpRetryAgentByState(RETRY_STATE_WAIT_CMD_STOP_AICPU, agent_.get()), HCCL_SUCCESS);
    receiveResult_ = HCCL_E_NETWORK;
    EXPECT_EQ(agent_->Request(), HCCL_E_NETWORK);
    EXPECT_EQ(agent_->GetRetryState(), RETRY_STATE_RESP_RUNNING_ERR);
    EXPECT_TRUE(agent_->IsOpRetryQuit());
    EXPECT_EQ(sleepCalls_, 0U);
}

TEST_F(OpRetryStateMachineTest, NoDataIsRetriedBeforeAcceptingCommand)
{
    ASSERT_EQ(CreateOpRetryAgentByState(RETRY_STATE_WAIT_CMD_STOP_AICPU, agent_.get()), HCCL_SUCCESS);
    RetryCommandInfo command{};
    command.command = RETRY_CMD_STOP_AICPU;
    QueuePacket(command);
    pendingReads_ = 1;
    sleepStep_ = std::chrono::seconds(1);
    ASSERT_EQ(agent_->Request(), HCCL_SUCCESS);
    EXPECT_EQ(agent_->GetRetryState(), RETRY_STATE_POLL_AICPU_STOPED);
    EXPECT_EQ(deviceCommand_, hcomm::OpRetryKfcCommand::OPRETRY_STOP_LAUNCH);
    EXPECT_EQ(receiveCalls_, 2U);
    EXPECT_EQ(sleepCalls_, 1U);
}

class AgentWaitCommandTimeoutTest : public OpRetryStateMachineTest, public testing::WithParamInterface<RetryState> {};

TEST_P(AgentWaitCommandTimeoutTest, TimeoutPreservesStateAndReturnsTimeout)
{
    const RetryState state = GetParam();
    ASSERT_EQ(CreateOpRetryAgentByState(state, agent_.get()), HCCL_SUCCESS);
    const auto handler = agent_->retryBase_;
    EXPECT_EQ(handler->ProcessEvent(agent_.get()), HCCL_E_TIMEOUT);
    EXPECT_EQ(agent_->GetRetryState(), state);
    EXPECT_GT(receiveCalls_, 0U);
    EXPECT_GT(sleepCalls_, 0U);
}

INSTANTIATE_TEST_SUITE_P(
    AllWaitCommandStates, AgentWaitCommandTimeoutTest,
    testing::Values(
        RETRY_STATE_WAIT_CMD_STOP_AICPU, RETRY_STATE_WAIT_CMD_STOP_STREAM, RETRY_STATE_WAIT_CMD_CLEAR_STREAM,
        RETRY_STATE_WAIT_CMD_STOP_TRANSPORT, RETRY_STATE_WAIT_CMD_RESET_NOTIFY, RETRY_STATE_WAIT_CMD_CHECK_LINK,
        RETRY_STATE_WAIT_CMD_RESUME_TRANSPORT, RETRY_STATE_WAIT_CMD_CHECK, RETRY_STATE_WAIT_CMD_CAN_RETRY,
        RETRY_STATE_WAIT_CMD_RETRY_FAIL));

class ServerWaitResponseTimeoutTest : public OpRetryStateMachineTest, public testing::WithParamInterface<RetryState> {};

TEST_P(ServerWaitResponseTimeoutTest, TimeoutKeepsStateAndMatchingResponseAdvances)
{
    const RetryState state = GetParam();
    ASSERT_EQ(CreateOpRetryServerByState(state, server_.get()), HCCL_SUCCESS);
    const auto handler = server_->retryBase_;
    EXPECT_EQ(handler->ProcessEvent(server_.get()), HCCL_E_TIMEOUT);
    EXPECT_EQ(server_->GetRetryState(), state);
    EXPECT_GT(receiveCalls_, 0U);
    EXPECT_GT(sleepCalls_, 0U);

    AgentRetryInfo response{};
    response.retryState = RETRY_SERVER_WAIT_AGENT_STATE_LABEL.at(state);
    QueuePacket(response);
    ASSERT_EQ(handler->ProcessEvent(server_.get()), HCCL_SUCCESS);
    EXPECT_EQ(server_->GetRetryState(), RETRY_SERVER_STATE_TRANSFER_LABEL.at(state));
}

INSTANTIATE_TEST_SUITE_P(
    AllWaitResponseStates, ServerWaitResponseTimeoutTest,
    testing::Values(
        RETRY_STATE_WAIT_AICPU_STOPED, RETRY_STATE_WAIT_STREAM_STOPED, RETRY_STATE_WAIT_STREAM_CLEARED,
        RETRY_STATE_WAIT_STOP_TRANSPORT, RETRY_STATE_WAIT_NOTIFY_RESETED, RETRY_STATE_WAIT_RESUME_TRANSPORT,
        RETRY_STATE_WAIT_CHECK_INFO, RETRY_STATE_WAIT_CAN_RETRY));

TEST_F(OpRetryStateMachineTest, WaitLinkInfoTimesOutWithoutAdvancingState)
{
    ASSERT_EQ(CreateOpRetryServerByState(RETRY_STATE_WAIT_LINK_CHECKED, server_.get()), HCCL_SUCCESS);
    const auto handler = server_->retryBase_;
    EXPECT_EQ(handler->ProcessEvent(server_.get()), HCCL_E_TIMEOUT);
    EXPECT_EQ(server_->GetRetryState(), RETRY_STATE_WAIT_LINK_CHECKED);

    QueuePacket(LinkPortStatus{});
    ASSERT_EQ(handler->ProcessEvent(server_.get()), HCCL_SUCCESS);
    EXPECT_EQ(server_->GetRetryState(), RETRY_STATE_CHECK_ALL_LINK);
}

TEST_F(OpRetryStateMachineTest, ServerNetworkFailureEntersRetryFailAndMarksQuit)
{
    ASSERT_EQ(CreateOpRetryServerByState(RETRY_STATE_WAIT_AICPU_STOPED, server_.get()), HCCL_SUCCESS);
    receiveResult_ = HCCL_E_TCP_TRANSFER;
    EXPECT_EQ(server_->Request(), HCCL_E_TCP_TRANSFER);
    EXPECT_EQ(server_->GetRetryState(), RETRY_STATE_SERVER_RETRY_FAIL);
    EXPECT_TRUE(server_->IsOpRetryQuit());
    EXPECT_EQ(sleepCalls_, 0U);
}

TEST_F(OpRetryStateMachineTest, ServerForwardsAgentConstraintErrorToFailureCommand)
{
    ASSERT_EQ(CreateOpRetryServerByState(RETRY_STATE_WAIT_AICPU_STOPED, server_.get()), HCCL_SUCCESS);
    AgentRetryInfo response{};
    response.retryState = RETRY_STATE_RESP_RUNNING_ERR;
    response.isNeedReportOpRetryErr = true;
    QueuePacket(response);
    ASSERT_EQ(server_->Request(), HCCL_SUCCESS);
    ASSERT_EQ(server_->GetRetryState(), RETRY_STATE_SERVER_RETRY_FAIL);
    EXPECT_TRUE(server_->IsNeedReportOpRetryErr());
    ASSERT_EQ(server_->Request(), HCCL_SUCCESS);
    EXPECT_EQ(SentPacket<RetryCommandInfo>().command, RETRY_CMD_RETRY_CONSTRAINT_FAIL);
    EXPECT_EQ(server_->GetRetryState(), RETRY_STATE_SERVER_RUNNING);
}

TEST_F(OpRetryStateMachineTest, ServerSelectsMatchingSendRecvPairAfterBothRanksReport)
{
    auto& sockets = server_->GetServerSockets();
    sockets.emplace(1, sockets.at(0));
    hcomm::HcclOpIdentifier opId{};
    opId.isSendRecv = true;
    opId.srcRank = 0;
    opId.dstRank = 1;
    opId.index = 7;
    auto& errors = server_->GetErrorRankList();
    for (auto& entry : sockets) {
        entry.second.agentRetryInfo.opInfo.kfcRetryInfo.opId = opId;
        errors.emplace(entry.first, opId);
    }

    OpRetryServerHandleError handler;
    ASSERT_EQ(handler.ProcessEvent(server_.get()), HCCL_SUCCESS);
    EXPECT_EQ(server_->GetRetryState(), RETRY_STATE_CMD_STOP_AICPU);
    EXPECT_EQ(server_->GetNeedRetryServerRanks(), (std::vector<u32>{0, 1}));
    EXPECT_EQ(server_->GetCurFaultOpId().index, opId.index);
    EXPECT_TRUE(errors.empty());
}

TEST_F(OpRetryStateMachineTest, ServerTimesOutWhenSendRecvPeersReportDifferentIndices)
{
    auto& sockets = server_->GetServerSockets();
    sockets.emplace(1, sockets.at(0));
    for (auto& entry : sockets) {
        auto& opId = entry.second.agentRetryInfo.opInfo.kfcRetryInfo.opId;
        opId.isSendRecv = true;
        opId.srcRank = 0;
        opId.dstRank = 1;
        opId.index = entry.first;
        server_->GetErrorRankList().emplace(entry.first, opId);
    }

    OpRetryServerHandleError handler;
    EXPECT_EQ(handler.ProcessEvent(server_.get()), HCCL_E_TIMEOUT);
    EXPECT_EQ(server_->GetErrorRankList().size(), 2U);
    EXPECT_EQ(sleepCalls_, 1U);
}

TEST_F(OpRetryStateMachineTest, CollectiveIndexMismatchReportsConstraintFailure)
{
    auto& sockets = server_->GetServerSockets();
    auto& peer = sockets.emplace(1, sockets.at(0)).first->second.agentRetryInfo;
    peer.rankId = 1;
    peer.opInfo.kfcRetryInfo.opId.index++;
    server_->GetNeedRetryServerRanks().push_back(1);
    ASSERT_EQ(CreateOpRetryServerByState(RETRY_STATE_CHECK_OP, server_.get()), HCCL_SUCCESS);

    ASSERT_EQ(server_->Request(), HCCL_SUCCESS);
    EXPECT_EQ(server_->GetRetryState(), RETRY_STATE_SERVER_RETRY_FAIL);
    EXPECT_TRUE(server_->IsNeedReportOpRetryErr());
}

class ServerRetryCountTest : public OpRetryStateMachineTest, public testing::WithParamInterface<u32> {};

TEST_P(ServerRetryCountTest, CheckOpRejectsCountsAtOrAboveMaximum)
{
    const u32 count = GetParam();
    ASSERT_EQ(CreateOpRetryServerByState(RETRY_STATE_CHECK_OP, server_.get()), HCCL_SUCCESS);
    auto& info = server_->GetServerSockets().at(0).agentRetryInfo;
    info.opInfo.kfcRetryInfo.retryCount = count;
    OpRetryServerCheckOp checker;
    EXPECT_EQ(checker.CheckMaxRetryCnt(info, 3), count < 3 ? HCCL_SUCCESS : HCCL_E_PARA);
    ASSERT_EQ(server_->Request(), HCCL_SUCCESS);
    EXPECT_EQ(server_->GetRetryState(), count < 3 ? RETRY_STATE_CMD_CHECK_LINK : RETRY_STATE_SERVER_RETRY_FAIL);
    EXPECT_FALSE(server_->IsNeedReportOpRetryErr());
}

INSTANTIATE_TEST_SUITE_P(
    RetryCountBoundaries, ServerRetryCountTest, testing::Values(0U, 2U, 3U, 4U, std::numeric_limits<u32>::max()));

TEST_F(OpRetryStateMachineTest, AgentWaitResumeClearsErrorAndReturnsToRunningAfterResume)
{
    ASSERT_EQ(CreateOpRetryAgentByState(RETRY_STATE_WAIT_CMD_STOP_AICPU, agent_.get()), HCCL_SUCCESS);
    auto& info = agent_->GetAgentRetryInfo();
    info.opInfo.kfcError = hcomm::OpRetryKfcErrType::EXEC;
    info.isNeedReportOpRetryErr = true;
    agent_->SetAgentStateWaitResume(true);
    ASSERT_EQ(agent_->Request(), HCCL_SUCCESS);
    ASSERT_EQ(agent_->GetRetryState(), RETRY_STATE_AGENT_WAIT_RESUME);
    EXPECT_EQ(info.opInfo.kfcError, hcomm::OpRetryKfcErrType::NONE);
    EXPECT_FALSE(info.isNeedReportOpRetryErr);
    EXPECT_EQ(receiveCalls_, 0U);
    ASSERT_EQ(agent_->Request(), HCCL_SUCCESS);
    EXPECT_EQ(agent_->GetRetryState(), RETRY_STATE_AGENT_WAIT_RESUME);
    agent_->SetAgentStateWaitResume(false);
    ASSERT_EQ(agent_->Request(), HCCL_SUCCESS);
    EXPECT_EQ(agent_->GetRetryState(), RETRY_STATE_AGENT_RUNNING);
}

TEST_F(OpRetryStateMachineTest, ServerWaitResumeClearsFaultRanksAndErrorReportFlag)
{
    ASSERT_EQ(CreateOpRetryServerByState(RETRY_STATE_WAIT_AICPU_STOPED, server_.get()), HCCL_SUCCESS);
    server_->GetErrorRankList().emplace(0, hcomm::HcclOpIdentifier{});
    server_->SetNeedReportOpRetryErr(true);
    server_->SetServerStateWaitResume(true);
    ASSERT_EQ(server_->Request(), HCCL_SUCCESS);
    ASSERT_EQ(server_->GetRetryState(), RETRY_STATE_SERVER_WAIT_RESUME);
    EXPECT_TRUE(server_->GetErrorRankList().empty());
    EXPECT_TRUE(server_->GetNeedRetryServerRanks().empty());
    EXPECT_FALSE(server_->IsNeedReportOpRetryErr());
    EXPECT_EQ(server_->GetServerSockets().size(), 1U);
    ASSERT_EQ(server_->Request(), HCCL_SUCCESS);
    EXPECT_EQ(server_->GetRetryState(), RETRY_STATE_SERVER_WAIT_RESUME);
    server_->SetServerStateWaitResume(false);
    ASSERT_EQ(server_->Request(), HCCL_SUCCESS);
    EXPECT_EQ(server_->GetRetryState(), RETRY_STATE_SERVER_RUNNING);
}

TEST_F(OpRetryStateMachineTest, AgentAndServerCompleteCollectiveRetryHandshake)
{
    unsigned int channelStops = 0;
    param_.isEnableUbSdmaRetry = true;
    param_.setChannelStatusCallback = [&channelStops](const std::vector<ChannelHandle>& channels, bool stop) {
        EXPECT_TRUE(channels.empty());
        EXPECT_TRUE(stop);
        ++channelStops;
        return HCCL_SUCCESS;
    };
    agent_ = std::make_unique<RetryContext>(param_, nullptr);
    ASSERT_EQ(CreateOpRetryAgentByState(RETRY_STATE_AGENT_RUNNING, agent_.get()), HCCL_SUCCESS);
    now_ += std::chrono::seconds(OP_RETRY_POLL_AICPU_ERROR_INTERVAL + 1);
    deviceStatus_.kfcError = OpRetryKfcErrType::SDMA_UB;
    deviceStatus_.kfcRetryInfo.opId.index = 17;
    ASSERT_EQ(agent_->Request(), HCCL_SUCCESS);
    ASSERT_EQ(agent_->GetRetryState(), RETRY_STATE_RESP_AICPU_ERR);
    deviceStatus_.kfcError = OpRetryKfcErrType::NONE;

    ASSERT_EQ(CreateOpRetryServerByState(RETRY_STATE_SERVER_RUNNING, server_.get()), HCCL_SUCCESS);
    ASSERT_EQ(agent_->Request(), HCCL_SUCCESS);
    QueuePacket(SentPacket<AgentRetryInfo>());
    ASSERT_EQ(server_->Request(), HCCL_SUCCESS);
    ASSERT_EQ(server_->GetRetryState(), RETRY_STATE_HANDLE_ALL_ERR);
    ASSERT_EQ(server_->GetErrorRankList().count(0), 1U);
    ASSERT_EQ(server_->Request(), HCCL_SUCCESS);
    ASSERT_EQ(server_->GetNeedRetryServerRanks(), (std::vector<u32>{0}));

    struct RetryStep {
        RetryState serverState;
        RetryCommand command;
        RetryState agentResponse;
        OpRetryKfcStatus deviceStatus;
        OpRetryKfcCommand deviceCommand;
    };
    const RetryStep steps[] = {
        {RETRY_STATE_CMD_STOP_AICPU, RETRY_CMD_STOP_AICPU, RETRY_STATE_RESP_AICPU_STOPED,
         OpRetryKfcStatus::OPRETRY_STOP_LAUNCH, OpRetryKfcCommand::OPRETRY_STOP_LAUNCH},
        {RETRY_STATE_CMD_STOP_STREAM, RETRY_CMD_STOP_STREAM, RETRY_STATE_RESP_STREAM_STOPED,
         OpRetryKfcStatus::OPRETRY_STOP_EXEC, OpRetryKfcCommand::OPRETRY_STOP_EXEC},
        {RETRY_STATE_CMD_CLEAR_STREAM, RETRY_CMD_CLEAR_STREAM, RETRY_STATE_RESP_STREAM_CLEARED,
         OpRetryKfcStatus::OPRETRY_STOP_EXEC, OpRetryKfcCommand::NONE},
        {RETRY_STATE_CMD_STOP_TRANSPORT, RETRY_CMD_STOP_TRANSPORT, RETRY_STATE_RESP_STOP_TRANSPORT,
         OpRetryKfcStatus::OPRETRY_STOP_EXEC, OpRetryKfcCommand::NONE},
        {RETRY_STATE_CMD_CHECK, RETRY_CMD_CHECK_OPNAME, RETRY_STATE_RESP_CHECK_INFO,
         OpRetryKfcStatus::OPRETRY_STOP_EXEC, OpRetryKfcCommand::NONE},
        {RETRY_STATE_CMD_CHECK_LINK, RETRY_CMD_CHECK_LINK, RETRY_STATE_RESP_LINK_CHECKED,
         OpRetryKfcStatus::OPRETRY_STOP_EXEC, OpRetryKfcCommand::NONE},
        {RETRY_STATE_CMD_RESUME_TRANSPORT, RETRY_CMD_RESUME_TRANSPORT, RETRY_STATE_RESP_RESUME_TRANSPORT,
         OpRetryKfcStatus::OPRETRY_STOP_EXEC, OpRetryKfcCommand::NONE},
        {RETRY_STATE_CMD_RESET_NOTIFY, RETRY_CMD_RESET_NOTIFY, RETRY_STATE_RESP_NOTIFY_RESETED,
         OpRetryKfcStatus::OPRETRY_STOP_EXEC, OpRetryKfcCommand::NONE},
        {RETRY_STATE_CMD_CAN_RETRY, RETRY_CMD_CAN_RETRY, RETRY_STATE_RESP_AICPU_RETRYEND,
         OpRetryKfcStatus::OPRETRY_RUNNING, OpRetryKfcCommand::OPRETRY_RETRY},
    };
    for (const auto& step : steps) {
        SCOPED_TRACE(GetReadableState(step.serverState));
        ASSERT_EQ(server_->GetRetryState(), step.serverState);
        if (step.command == RETRY_CMD_RESUME_TRANSPORT) {
            // A5 跳过借轨，先切换处理器，下一次 Request 才下发恢复命令。
            ASSERT_EQ(server_->Request(), HCCL_SUCCESS);
            ASSERT_EQ(server_->GetRetryState(), RETRY_STATE_CMD_RESUME_TRANSPORT);
        }
        ASSERT_EQ(server_->Request(), HCCL_SUCCESS);
        auto request = SentPacket<RetryCommandInfo>();
        ASSERT_EQ(request.command, step.command);
        EXPECT_EQ(request.opId.index, 17U);

        QueuePacket(request);
        deviceStatus_.kfcStatus = step.deviceStatus;
        deviceCommand_ = OpRetryKfcCommand::NONE;
        ASSERT_EQ(agent_->Request(), HCCL_SUCCESS);
        EXPECT_EQ(deviceCommand_, step.deviceCommand);
        if (step.deviceCommand != OpRetryKfcCommand::NONE) {
            ASSERT_EQ(agent_->Request(), HCCL_SUCCESS);
        }
        ASSERT_EQ(agent_->GetRetryState(), step.agentResponse);
        ASSERT_EQ(agent_->Request(), HCCL_SUCCESS);
        if (step.command == RETRY_CMD_CHECK_LINK) {
            QueuePacket(SentPacket<LinkPortStatus>());
            ASSERT_EQ(agent_->GetRetryState(), RETRY_STATE_WAIT_CHANGE_LINK_INFO);
            ASSERT_EQ(agent_->Request(), HCCL_SUCCESS);
        } else {
            auto response = SentPacket<AgentRetryInfo>();
            EXPECT_EQ(response.retryState, step.agentResponse);
            QueuePacket(response);
        }
        ASSERT_EQ(server_->Request(), HCCL_SUCCESS);
        if (step.command == RETRY_CMD_CHECK_OPNAME || step.command == RETRY_CMD_CHECK_LINK) {
            ASSERT_EQ(server_->Request(), HCCL_SUCCESS);
        }
    }
    EXPECT_EQ(channelStops, 1U);
    EXPECT_EQ(agent_->GetRetryState(), RETRY_STATE_AGENT_RUNNING);
    EXPECT_EQ(server_->GetRetryState(), RETRY_STATE_SERVER_RUNNING);
}

TEST_F(OpRetryStateMachineTest, AgentFailureRetainsPackedChannelsUntilRetryEnd)
{
    auto packed = std::make_unique<AicpuChannelPackDeviceMem>();
    u32 backingStorage = 0;
    packed->channelParamMem = hccl::DeviceMem::create(&backingStorage, sizeof(backingStorage));
    ASSERT_EQ(agent_->SetChannelsDeviceMemPtr(packed), HCCL_SUCCESS);

    ASSERT_EQ(CreateOpRetryAgentByState(RETRY_STATE_AGENT_RETRY_FAIL, agent_.get()), HCCL_SUCCESS);
    ASSERT_EQ(agent_->Request(), HCCL_SUCCESS);
    ASSERT_NE(agent_->GetChannelsDeviceMemPtrValue(), nullptr);
    EXPECT_EQ(agent_->GetChannelsDeviceMemPtrValue()->channelParamMem.ptr(), &backingStorage);

    ASSERT_EQ(CreateOpRetryAgentByState(RETRY_STATE_RESP_AICPU_RETRYEND, agent_.get()), HCCL_SUCCESS);
    ASSERT_EQ(agent_->Request(), HCCL_SUCCESS);
    EXPECT_EQ(agent_->GetChannelsDeviceMemPtrValue(), nullptr);
}

TEST_F(OpRetryStateMachineTest, ResumeTransportPublishesPackedAddressUntilRetryEnd)
{
    ChannelHandle hostChannel = 11;
    ChannelHandle deviceChannel = 21;
    size_t oldSize = 0;
    size_t newSize = 0;
    param_.opRetryHostChannelResPtr->Insert(&hostChannel, 1, oldSize, newSize);
    param_.opRetryDeviceChannelResPtr->Insert(&deviceChannel, 1, oldSize, newSize);
    param_.setChannelStatusCallback = [](const std::vector<ChannelHandle>& channels, bool stop) {
        EXPECT_EQ(channels, (std::vector<ChannelHandle>{11}));
        EXPECT_FALSE(stop);
        return HCCL_SUCCESS;
    };
    agent_ = std::make_unique<RetryContext>(param_, nullptr);
    MOCKER(ChannelProcess::PackAicpuChannelsToDeviceMem)
        .expects(once())
        .will(invoke(+[](ChannelHandle* device, ChannelHandle* host, uint32_t count, const std::string&,
                         AicpuChannelPackDeviceMem& pack) {
            if (count != 1 || device == nullptr || host == nullptr) {
                return HCCL_E_PARA;
            }
            EXPECT_EQ(*device, 21U);
            EXPECT_EQ(*host, 11U);
            // 借用同一测试夹具的稳定存储作为哨兵，仅验证地址传递，不申请设备内存。
            pack.channelParamMem = hccl::DeviceMem::create(&deviceStatus_, sizeof(deviceStatus_));
            return HCCL_SUCCESS;
        }));

    ASSERT_EQ(CreateOpRetryAgentByState(RETRY_STATE_WAIT_CMD_RESUME_TRANSPORT, agent_.get()), HCCL_SUCCESS);
    RetryCommandInfo request{};
    request.command = RETRY_CMD_RESUME_TRANSPORT;
    QueuePacket(request);
    ASSERT_EQ(agent_->Request(), HCCL_SUCCESS);
    EXPECT_EQ(agent_->GetRetryState(), RETRY_STATE_RESP_RESUME_TRANSPORT);
    ASSERT_NE(agent_->GetChannelsDeviceMemPtrValue(), nullptr);
    EXPECT_EQ(deviceChannelParamAddr_, reinterpret_cast<uint64_t>(&deviceStatus_));

    ASSERT_EQ(CreateOpRetryAgentByState(RETRY_STATE_RESP_AICPU_RETRYEND, agent_.get()), HCCL_SUCCESS);
    ASSERT_EQ(agent_->Request(), HCCL_SUCCESS);
    EXPECT_EQ(agent_->GetChannelsDeviceMemPtrValue(), nullptr);
}

TEST_F(OpRetryStateMachineTest, ManagerTimesOutWhenAgentOrServerDoesNotLeaveItsState)
{
    OpRetryManager manager;
    manager.linkTimeout_ = 1;
    auto agent = std::shared_ptr<RetryContext>(std::move(agent_));
    auto server = std::shared_ptr<RetryContext>(std::move(server_));
    manager.agentOpRetry_[param_.group].retryCtx = agent;
    manager.serverOpRetry_[param_.group].retryCtx = server;

    agent->SetRetryState(RETRY_STATE_AGENT_RUNNING, nullptr);
    EXPECT_EQ(manager.SetRetryStateToWaitResume(param_.group, true), HCCL_E_TIMEOUT);
    EXPECT_TRUE(agent->IsAgentStateWaitResume());
    EXPECT_FALSE(server->IsServerStateWaitResume());

    agent->SetRetryState(RETRY_STATE_AGENT_WAIT_RESUME, nullptr);
    server->SetRetryState(RETRY_STATE_SERVER_RUNNING, nullptr);
    EXPECT_EQ(manager.SetRetryStateToWaitResume(param_.group, true), HCCL_E_TIMEOUT);
    EXPECT_TRUE(server->IsServerStateWaitResume());

    server->SetRetryState(RETRY_STATE_SERVER_WAIT_RESUME, nullptr);
    EXPECT_EQ(manager.ExitWaitResumeState(param_.group, true), HCCL_E_TIMEOUT);
    EXPECT_FALSE(server->IsServerStateWaitResume());
    server->SetRetryState(RETRY_STATE_SERVER_RUNNING, nullptr);
    EXPECT_EQ(manager.ExitWaitResumeState(param_.group, true), HCCL_E_TIMEOUT);
    EXPECT_FALSE(agent->IsAgentStateWaitResume());
}

TEST_F(OpRetryStateMachineTest, ManagerRegistersAndJoinsBothWorkersOnUnregister)
{
    // 返回空 context 使监控线程在入口退出；测试仍覆盖真实的注册、启动与 join。
    MOCKER(hrtCtxGetCurrent).expects(exactly(2)).will(returnValue(HCCL_SUCCESS));
    OpRetryManager manager;
    std::map<u32, std::shared_ptr<Hccl::Socket>> connections{{0, param_.agentConnection}};
    ASSERT_EQ(manager.RegisterOpRetryMachine(param_, true, connections), HCCL_SUCCESS);
    ASSERT_EQ(manager.agentOpRetry_.count(param_.group), 1U);
    ASSERT_EQ(manager.serverOpRetry_.count(param_.group), 1U);
    auto agentCtx = manager.agentOpRetry_.at(param_.group).retryCtx;
    auto serverCtx = manager.serverOpRetry_.at(param_.group).retryCtx;
    EXPECT_EQ(agentCtx->GetRetryState(), RETRY_STATE_AGENT_RUNNING);
    EXPECT_EQ(serverCtx->GetRetryState(), RETRY_STATE_SERVER_RUNNING);
    EXPECT_EQ(manager.RegisterOpRetryMachine(param_, true, connections), HCCL_SUCCESS);
    EXPECT_EQ(manager.agentOpRetry_.at(param_.group).retryCtx, agentCtx);
    EXPECT_EQ(manager.serverOpRetry_.at(param_.group).retryCtx, serverCtx);

    ASSERT_EQ(manager.UnRegisterOpRetryMachine(param_.group), HCCL_SUCCESS);
    EXPECT_TRUE(manager.agentOpRetry_.empty());
    EXPECT_TRUE(manager.serverOpRetry_.empty());
    EXPECT_FALSE(agentCtx->IsEnableSendRecv());
    EXPECT_FALSE(serverCtx->IsEnableSendRecv());
}
} // namespace
