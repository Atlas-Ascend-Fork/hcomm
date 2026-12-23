/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef HCCL_COMM_OP_RETRY_AGENT_H
#define HCCL_COMM_OP_RETRY_AGENT_H

#include <chrono>
#include <map>

#include "op_retry_base.h"

namespace hcomm {

// agent状态机 response状态转移表
// 注意: A5算子重执行暂不支持跨超借轨, 涉及的状态机跳过相关逻辑
inline const std::map<RetryState, RetryState> RETRY_AGENT_RESP_STATE_LABEL{
    {RETRY_STATE_RESP_AICPU_ERR, RETRY_STATE_WAIT_CMD_STOP_AICPU},
    {RETRY_STATE_RESP_AICPU_STOPED, RETRY_STATE_WAIT_CMD_STOP_STREAM},
    {RETRY_STATE_RESP_STREAM_STOPED, RETRY_STATE_WAIT_CMD_CLEAR_STREAM},
    {RETRY_STATE_RESP_STREAM_CLEARED, RETRY_STATE_WAIT_CMD_STOP_TRANSPORT},
    {RETRY_STATE_RESP_STOP_TRANSPORT, RETRY_STATE_WAIT_CMD_CHECK},
    {RETRY_STATE_RESP_CHECK_INFO, RETRY_STATE_WAIT_CMD_CHECK_LINK},
    {RETRY_STATE_RESP_RESUME_TRANSPORT, RETRY_STATE_WAIT_CMD_RESET_NOTIFY},
    {RETRY_STATE_RESP_NOTIFY_RESETED, RETRY_STATE_WAIT_CMD_CAN_RETRY},
    {RETRY_STATE_RESP_AICPU_RETRYEND, RETRY_STATE_AGENT_RUNNING},
    {RETRY_STATE_RESP_RUNNING_ERR, RETRY_STATE_WAIT_CMD_RETRY_FAIL}};

// agent状态机 waitcmd状态转移表
// 注意: A5算子重执行暂不支持跨超借轨, 涉及的状态机跳过相关逻辑
inline const std::map<RetryState, RetryState> RETRY_AGENT_WAITCMD_STATE_LABEL{
    {RETRY_STATE_WAIT_CMD_STOP_AICPU, RETRY_STATE_POLL_AICPU_STOPED},
    {RETRY_STATE_WAIT_CMD_STOP_STREAM, RETRY_STATE_POLL_STREAM_STOPED},
    {RETRY_STATE_WAIT_CMD_CLEAR_STREAM, RETRY_STATE_RESP_STREAM_CLEARED},
    {RETRY_STATE_WAIT_CMD_STOP_TRANSPORT, RETRY_STATE_RESP_STOP_TRANSPORT},
    {RETRY_STATE_WAIT_CMD_CHECK, RETRY_STATE_RESP_CHECK_INFO},
    {RETRY_STATE_WAIT_CMD_CHECK_LINK, RETRY_STATE_RESP_LINK_CHECKED},
    // 注意: A5不存在借轨, RETRY_STATE_WAIT_CMD_RESUME_TRANSPORT后无需RETRY_STATE_POLL_AICPU_CHANGED,
    // 直接进入RETRY_STATE_RESP_RESUME_TRANSPORT
    {RETRY_STATE_WAIT_CMD_RESUME_TRANSPORT, RETRY_STATE_RESP_RESUME_TRANSPORT},
    {RETRY_STATE_WAIT_CMD_RESET_NOTIFY, RETRY_STATE_RESP_NOTIFY_RESETED},
    {RETRY_STATE_WAIT_CMD_CAN_RETRY, RETRY_STATE_POLL_AICPU_RETRYEND},
    {RETRY_STATE_WAIT_CMD_RETRY_FAIL, RETRY_STATE_AGENT_RETRY_FAIL}};

// agent状态机 pollaicpu状态转移表
// 注意: 如果AICPU返回的OpRetryKfcStatus为错误状态, 则统一切换到RETRY_STATE_RESP_RUNNING_ERR
// 注意: A5算子重执行暂不支持跨超借轨, 涉及的状态机跳过相关逻辑
inline const std::map<RetryState, RetryState> RETRY_AGENT_POLLAICPU_STATE_LABEL{
    {RETRY_STATE_POLL_AICPU_STOPED, RETRY_STATE_RESP_AICPU_STOPED},
    {RETRY_STATE_POLL_STREAM_STOPED, RETRY_STATE_RESP_STREAM_STOPED},
    {RETRY_STATE_POLL_AICPU_CHANGED, RETRY_STATE_RESP_RESUME_TRANSPORT},
    {RETRY_STATE_POLL_AICPU_RETRYEND, RETRY_STATE_RESP_AICPU_RETRYEND}};

// 注意: agent状态机 issueresponse状态对应的response始终是当前agent的retryinfo, 无需构造映射表

// 注意: A5算子重执行暂不支持RDMA, 无需定义RDMA_CQE_ERR_STATUS

HcclResult CreateOpRetryAgentByState(RetryState state, RetryContext* retryCtx);

// RETRY_STATE_RESP_RUNNING_ERR 重执行异常状态处理
class OpRetryAgentBase : public OpRetryBase {
public:
    HcclResult ProcessError(RetryContext* retryCtx) override;
};

// RETRY_STATE_AGENT_RUNNING 正常运行状态
class OpRetryAgentRunning : public OpRetryAgentBase {
public:
    OpRetryAgentRunning();
    HcclResult ProcessEvent(RetryContext* retryCtx) override;

protected:
    HcclResult ParseKfcErr(RetryContext* retryCtx, RetryState& nextState);  // 轮询aicpu状态
    HcclResult ParseRdmaErr(RetryContext* retryCtx, RetryState& nextState); // 轮询RDMA状态
    std::chrono::steady_clock::time_point lastRecvCmdTime_;                 // 上一次收到server端命令的时间
    std::chrono::steady_clock::time_point lastPollAicpuTime_;               // 上一次轮询aicpu的时间
    std::chrono::steady_clock::time_point lastKeepTime_;                    // 上一次发保活数据的时间
    std::chrono::seconds pollTimeout_;                                      // 轮询aicpu的超时时间
    std::chrono::seconds keepTimeout_;                                      // 和server端保活通信的超时时间

    std::chrono::steady_clock::time_point lastPollRcTime_; // 上一次轮询Rdma cqe的时间
    std::chrono::seconds pollRcTimeout_;                   // 轮询Rdma Cqe的超时时间
    bool warnReported_{false}; // 接收命令失败告警是否已上报，避免日志刷屏
};

// 公共状态-发送信息
class OpRetryAgentResponse : public OpRetryAgentBase {
public:
    HcclResult ProcessEvent(RetryContext* retryCtx) override;
};

// 公共状态-接收命令
class OpRetryAgentWaitCmd : public OpRetryAgentBase {
public:
    HcclResult ProcessEvent(RetryContext* retryCtx) override;

private:
    HcclResult ParseCommandWithOpId(RetryContext* retryCtx, RetryCommandInfo& commandinfo, RetryState& nextState);
    void ResetBatchSendRecvRdmaErr(RetryContext* retryCtx, u32 dstRank);
};

// 公共状态-轮询AicpuCtx中的Status字段
class OpRetryAgentPollAicpuStop : public OpRetryAgentBase {
public:
    HcclResult ProcessEvent(RetryContext* retryCtx) override;
};

class OpRetryAgentResponseLinkInfo : public OpRetryAgentBase {
public:
    HcclResult ProcessEvent(RetryContext* retryCtx) override;
};

class OpRetryAgentWaitChangeLinkInfo : public OpRetryAgentBase {
public:
    HcclResult ProcessEvent(RetryContext* retryCtx) override;
};

// RETRY_STATE_AGENT_RETRY_FAIL 重执行失败
class OpRetryAgentRetryFail : public OpRetryAgentBase {
public:
    HcclResult ProcessEvent(RetryContext* retryCtx) override;
};

// 强制终止NPU后的状态，等待通信域恢复
class OpRetryAgentWaitResume : public OpRetryAgentRunning {
public:
    HcclResult ProcessEvent(RetryContext* retryCtx) override;
};

} // namespace hcomm

#endif
