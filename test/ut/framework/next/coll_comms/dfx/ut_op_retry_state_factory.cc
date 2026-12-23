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
#include <algorithm>
#include <map>
#include <memory>
#include <vector>
#include "op_retry_agent.h"
#include "op_retry_server.h"

namespace {
using namespace hcomm;

template <typename T>
bool IsStateType(const OpRetryBase* state)
{
    return dynamic_cast<const T*>(state) != nullptr;
}

struct StateCase {
    RetryState state;
    bool (*matches)(const OpRetryBase*);
};

const std::vector<StateCase> SERVER_STATES{
    {RETRY_STATE_SERVER_RUNNING, IsStateType<OpRetryServerRunning>},
    {RETRY_STATE_HANDLE_ALL_ERR, IsStateType<OpRetryServerHandleError>},
    {RETRY_STATE_SERVER_RETRY_FAIL, IsStateType<OpRetryServerRetryFail>},
    {RETRY_STATE_WAIT_LINK_CHECKED, IsStateType<OpRetryServerWaitLinkInfo>},
    {RETRY_STATE_WAIT_AICPU_STOPED, IsStateType<OpRetryServerWaitResp>},
    {RETRY_STATE_WAIT_STREAM_STOPED, IsStateType<OpRetryServerWaitResp>},
    {RETRY_STATE_WAIT_STREAM_CLEARED, IsStateType<OpRetryServerWaitResp>},
    {RETRY_STATE_WAIT_STOP_TRANSPORT, IsStateType<OpRetryServerWaitResp>},
    {RETRY_STATE_WAIT_NOTIFY_RESETED, IsStateType<OpRetryServerWaitResp>},
    {RETRY_STATE_WAIT_RESUME_TRANSPORT, IsStateType<OpRetryServerWaitResp>},
    {RETRY_STATE_WAIT_CHECK_INFO, IsStateType<OpRetryServerWaitResp>},
    {RETRY_STATE_WAIT_CAN_RETRY, IsStateType<OpRetryServerWaitResp>},
    {RETRY_STATE_CHECK_ALL_LINK, IsStateType<OpRetryServerCheckAllLink>},
    {RETRY_STATE_CMD_RESUME_TRANSPORT, IsStateType<OpRetryServerIssueChangeLinkAndResume>},
    {RETRY_STATE_CMD_STOP_AICPU, IsStateType<OpRetryServerIssueCmd>},
    {RETRY_STATE_CMD_STOP_STREAM, IsStateType<OpRetryServerIssueCmd>},
    {RETRY_STATE_CMD_CLEAR_STREAM, IsStateType<OpRetryServerIssueCmd>},
    {RETRY_STATE_CMD_STOP_TRANSPORT, IsStateType<OpRetryServerIssueCmd>},
    {RETRY_STATE_CMD_CHECK_LINK, IsStateType<OpRetryServerIssueCmd>},
    {RETRY_STATE_CMD_RESET_NOTIFY, IsStateType<OpRetryServerIssueCmd>},
    {RETRY_STATE_CMD_CHECK, IsStateType<OpRetryServerIssueCmd>},
    {RETRY_STATE_CMD_CAN_RETRY, IsStateType<OpRetryServerIssueCmd>},
    {RETRY_STATE_CHECK_OP, IsStateType<OpRetryServerCheckOp>},
};

const std::vector<StateCase> AGENT_STATES{
    {RETRY_STATE_AGENT_RUNNING, IsStateType<OpRetryAgentRunning>},
    {RETRY_STATE_AGENT_RETRY_FAIL, IsStateType<OpRetryAgentRetryFail>},
    {RETRY_STATE_RESP_AICPU_ERR, IsStateType<OpRetryAgentResponse>},
    {RETRY_STATE_RESP_AICPU_STOPED, IsStateType<OpRetryAgentResponse>},
    {RETRY_STATE_RESP_STREAM_STOPED, IsStateType<OpRetryAgentResponse>},
    {RETRY_STATE_RESP_STREAM_CLEARED, IsStateType<OpRetryAgentResponse>},
    {RETRY_STATE_RESP_STOP_TRANSPORT, IsStateType<OpRetryAgentResponse>},
    {RETRY_STATE_RESP_NOTIFY_RESETED, IsStateType<OpRetryAgentResponse>},
    {RETRY_STATE_RESP_RESUME_TRANSPORT, IsStateType<OpRetryAgentResponse>},
    {RETRY_STATE_RESP_CHECK_INFO, IsStateType<OpRetryAgentResponse>},
    {RETRY_STATE_RESP_AICPU_RETRYEND, IsStateType<OpRetryAgentResponse>},
    {RETRY_STATE_RESP_RUNNING_ERR, IsStateType<OpRetryAgentResponse>},
    {RETRY_STATE_RESP_LINK_CHECKED, IsStateType<OpRetryAgentResponseLinkInfo>},
    {RETRY_STATE_WAIT_CHANGE_LINK_INFO, IsStateType<OpRetryAgentWaitChangeLinkInfo>},
    {RETRY_STATE_WAIT_CMD_STOP_AICPU, IsStateType<OpRetryAgentWaitCmd>},
    {RETRY_STATE_WAIT_CMD_STOP_STREAM, IsStateType<OpRetryAgentWaitCmd>},
    {RETRY_STATE_WAIT_CMD_CLEAR_STREAM, IsStateType<OpRetryAgentWaitCmd>},
    {RETRY_STATE_WAIT_CMD_STOP_TRANSPORT, IsStateType<OpRetryAgentWaitCmd>},
    {RETRY_STATE_WAIT_CMD_RESET_NOTIFY, IsStateType<OpRetryAgentWaitCmd>},
    {RETRY_STATE_WAIT_CMD_CHECK_LINK, IsStateType<OpRetryAgentWaitCmd>},
    {RETRY_STATE_WAIT_CMD_RESUME_TRANSPORT, IsStateType<OpRetryAgentWaitCmd>},
    {RETRY_STATE_WAIT_CMD_CHECK, IsStateType<OpRetryAgentWaitCmd>},
    {RETRY_STATE_WAIT_CMD_CAN_RETRY, IsStateType<OpRetryAgentWaitCmd>},
    {RETRY_STATE_WAIT_CMD_RETRY_FAIL, IsStateType<OpRetryAgentWaitCmd>},
    {RETRY_STATE_POLL_AICPU_STOPED, IsStateType<OpRetryAgentPollAicpuStop>},
    {RETRY_STATE_POLL_AICPU_CHANGED, IsStateType<OpRetryAgentPollAicpuStop>},
    {RETRY_STATE_POLL_AICPU_RETRYEND, IsStateType<OpRetryAgentPollAicpuStop>},
    {RETRY_STATE_POLL_STREAM_STOPED, IsStateType<OpRetryAgentPollAicpuStop>},
};

std::unique_ptr<RetryContext> MakeContext(bool isRoot)
{
    OpRetryAgentParam param{};
    param.group = "op_retry_factory_ut";
    param.agentInfo.hostIP = Hccl::IpAddress("127.0.0.1");
    param.agentInfo.deviceIP = Hccl::IpAddress("127.0.0.2");
    param.agentInfo.retryMaxCnt = 3;
    if (isRoot) {
        std::map<u32, std::shared_ptr<Hccl::Socket>> sockets;
        return std::make_unique<RetryContext>(sockets, nullptr, param.agentInfo);
    }
    return std::make_unique<RetryContext>(param, nullptr);
}

using Factory = HcclResult (*)(RetryState, RetryContext*);

void CheckStateMappings(const std::vector<StateCase>& cases, Factory factory, bool isRoot)
{
    auto context = MakeContext(isRoot);
    for (const auto& entry : cases) {
        SCOPED_TRACE(GetReadableState(entry.state));
        ASSERT_EQ(factory(entry.state, context.get()), HCCL_SUCCESS);
        EXPECT_EQ(context->GetRetryState(), entry.state);
        EXPECT_EQ(context->GetAgentRetryInfo().retryState, entry.state);
        ASSERT_NE(context->retryBase_, nullptr);
        EXPECT_TRUE(entry.matches(context->retryBase_.get()));
    }
}

void CheckUnsupportedStates(const std::vector<StateCase>& cases, Factory factory, bool isRoot)
{
    auto context = MakeContext(isRoot);
    ASSERT_EQ(factory(cases.front().state, context.get()), HCCL_SUCCESS);
    const auto previousHandler = context->retryBase_;
    const auto previousState = context->GetRetryState();
    for (int value = 0; value <= static_cast<int>(RETRY_STATE_RESERVED) + 1; ++value) {
        const auto state = static_cast<RetryState>(value);
        if (std::any_of(cases.begin(), cases.end(), [state](const StateCase& entry) {
                return entry.state == state;
            })) {
            continue;
        }
        SCOPED_TRACE(value);
        EXPECT_EQ(factory(state, context.get()), HCCL_E_NOT_SUPPORT);
        EXPECT_EQ(context->GetRetryState(), previousState);
        EXPECT_EQ(context->GetAgentRetryInfo().retryState, previousState);
        EXPECT_EQ(context->retryBase_, previousHandler);
    }
}

TEST(OpRetryStateFactoryTest, ServerStatesCreateExpectedHandlers)
{
    CheckStateMappings(SERVER_STATES, CreateOpRetryServerByState, true);
}

TEST(OpRetryStateFactoryTest, AgentStatesCreateExpectedHandlers)
{
    CheckStateMappings(AGENT_STATES, CreateOpRetryAgentByState, false);
}

TEST(OpRetryStateFactoryTest, UnsupportedServerStatesPreserveCurrentHandler)
{
    CheckUnsupportedStates(SERVER_STATES, CreateOpRetryServerByState, true);
}

TEST(OpRetryStateFactoryTest, UnsupportedAgentStatesPreserveCurrentHandler)
{
    CheckUnsupportedStates(AGENT_STATES, CreateOpRetryAgentByState, false);
}

TEST(OpRetryStateFactoryTest, MachineTypeNameRemainsValidAfterGetterReturns)
{
    auto server = MakeContext(true);
    auto agent = MakeContext(false);
    const char* serverName = server->GetOpRetryMachineType();
    const char* agentName = agent->GetOpRetryMachineType();
    EXPECT_STREQ(serverName, "Server");
    EXPECT_STREQ(agentName, "Agent");
}
} // namespace
