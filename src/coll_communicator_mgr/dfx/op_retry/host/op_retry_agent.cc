/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "op_retry_agent.h"

#define UNUSED(x) (void)(x)

namespace hcomm {

HcclResult CreateOpRetryAgentByState(RetryState state, RetryContext* retryCtx)
{
    HCCL_INFO("[Host][OpRetry][Agent][%s] state[%s]", __func__, GetReadableState(state));
    std::shared_ptr<OpRetryBase> retryPtr = nullptr;
    switch (state) {
        case RETRY_STATE_AGENT_RUNNING: {
            EXCEPTION_CATCH(retryPtr = std::make_shared<OpRetryAgentRunning>(), return HCCL_E_PTR);
            break;
        }
        case RETRY_STATE_AGENT_RETRY_FAIL: {
            EXCEPTION_CATCH(retryPtr = std::make_shared<OpRetryAgentRetryFail>(), return HCCL_E_PTR);
            break;
        }
        case RETRY_STATE_RESP_AICPU_ERR:
        case RETRY_STATE_RESP_AICPU_STOPED:
        case RETRY_STATE_RESP_STREAM_STOPED:
        case RETRY_STATE_RESP_STREAM_CLEARED:
        // 注意: A5不存在借轨, ChangeLink+ResumeTransport合并为一次交互;
        // 即RETRY_STATE_WAIT_CHANGE_LINK_INFO无需等待server ChangeLinkInfo命令, 直接进入
        // RETRY_STATE_WAIT_CMD_RESUME_TRANSPORT, 因此无需RETRY_STATE_RESP_LINK_CHANGED单独发送RESP_LINK_CHANGED
        case RETRY_STATE_RESP_STOP_TRANSPORT:
        case RETRY_STATE_RESP_NOTIFY_RESETED:
        case RETRY_STATE_RESP_RESUME_TRANSPORT:
        case RETRY_STATE_RESP_CHECK_INFO:
        case RETRY_STATE_RESP_AICPU_RETRYEND:
        case RETRY_STATE_RESP_RUNNING_ERR: {
            EXCEPTION_CATCH(retryPtr = std::make_shared<OpRetryAgentResponse>(), return HCCL_E_PTR);
            break;
        }
        case RETRY_STATE_RESP_LINK_CHECKED: {
            EXCEPTION_CATCH(retryPtr = std::make_shared<OpRetryAgentResponseLinkInfo>(), return HCCL_E_PTR);
            break;
        }
        case RETRY_STATE_WAIT_CHANGE_LINK_INFO: {
            EXCEPTION_CATCH(retryPtr = std::make_shared<OpRetryAgentWaitChangeLinkInfo>(), return HCCL_E_PTR);
            break;
        }
        case RETRY_STATE_WAIT_CMD_STOP_AICPU:
        case RETRY_STATE_WAIT_CMD_STOP_STREAM:
        case RETRY_STATE_WAIT_CMD_CLEAR_STREAM:
        case RETRY_STATE_WAIT_CMD_STOP_TRANSPORT:
        case RETRY_STATE_WAIT_CMD_RESET_NOTIFY:
        case RETRY_STATE_WAIT_CMD_CHECK_LINK:
        case RETRY_STATE_WAIT_CMD_RESUME_TRANSPORT:
        case RETRY_STATE_WAIT_CMD_CHECK:
        case RETRY_STATE_WAIT_CMD_CAN_RETRY:
        case RETRY_STATE_WAIT_CMD_RETRY_FAIL: {
            EXCEPTION_CATCH(retryPtr = std::make_shared<OpRetryAgentWaitCmd>(), return HCCL_E_PTR);
            break;
        }
        case RETRY_STATE_POLL_AICPU_STOPED:
        case RETRY_STATE_POLL_AICPU_CHANGED:
        case RETRY_STATE_POLL_AICPU_RETRYEND:
        case RETRY_STATE_POLL_STREAM_STOPED: {
            EXCEPTION_CATCH(retryPtr = std::make_shared<OpRetryAgentPollAicpuStop>(), return HCCL_E_PTR);
            break;
        }
        // 注意: A5不支持借轨, 相关状态机暂时移除, 包括
        // (i) SwitchNicAgentSendSwitchInfo发送主动借轨信息;
        // (ii) SwitchNicAgentWaitCmd等待server RetryCommand命令;
        // (iii) ResumeAgentCheckLink Resume过程接受server命令/检查网口和链路状态/检查信息回复server;
        // (iv) ResumeAgentChangeLink Resume过程接受server借轨命令/下发给AICPU背景线程执行借轨/借轨完成回复server.
        default: {
            HCCL_ERROR("[Host][OpRetry][Agent][%s] failed, state[%s] is invalid", __func__, GetReadableState(state));
            return HCCL_E_NOT_SUPPORT;
        }
    }
    retryCtx->SetRetryState(state, retryPtr);
    return HCCL_SUCCESS;
}

HcclResult OpRetryAgentBase::ProcessError(RetryContext* retryCtx)
{
    HCCL_ERROR(
        "[Host][OpRetry][Agent][%s] run fail, rankId[%u], state[%s], IpInfo[%s]", __func__, retryCtx->GetRankId(),
        retryCtx->GetReadableCtxState(), retryCtx->GetDfxIpInfo());
    // 状态切换至RETRY_STATE_RESP_RUNNING_ERR（上报Server）
    CHK_RET(CreateOpRetryAgentByState(RETRY_STATE_RESP_RUNNING_ERR, retryCtx));
    return HCCL_SUCCESS;
}

OpRetryAgentRunning::OpRetryAgentRunning()
{
    lastRecvCmdTime_ = std::chrono::steady_clock::now();
    lastPollAicpuTime_ = lastRecvCmdTime_;
    pollTimeout_ = std::chrono::seconds(OP_RETRY_POLL_AICPU_ERROR_INTERVAL); // 轮询aicpu间隔
    keepTimeout_ = std::chrono::seconds(OP_RETRY_KEEP_INTERVAL);             // 发送保活数据间隔
    lastPollRcTime_ = lastRecvCmdTime_;
    lastKeepTime_ = lastRecvCmdTime_ - keepTimeout_;                          // 首次进入 RUNNING 即发送保活。
    pollRcTimeout_ = std::chrono::seconds(OP_RETRY_POLL_RDMA_ERROR_INTERVAL); // 轮询rdma cqe间隔
}

// RETRY_STATE_AGENT_RUNNING
HcclResult OpRetryAgentRunning::ProcessEvent(RetryContext* retryCtx)
{
    HcclResult ret = HCCL_SUCCESS;
    std::chrono::steady_clock::time_point curTime = std::chrono::steady_clock::now();

    // 定期轮询aicpu状态
    const auto pollTime = std::chrono::duration_cast<std::chrono::seconds>(curTime - lastPollAicpuTime_);
    if (pollTime > pollTimeout_) {
        if (retryCtx->IsEnableUbSdmaRetry()) {
            RetryState nextState = RETRY_STATE_RESERVED;
            CHK_RET(ParseKfcErr(retryCtx, nextState));
            if (nextState != RETRY_STATE_RESERVED) {
                CHK_RET(CreateOpRetryAgentByState(RETRY_STATE_RESP_AICPU_ERR, retryCtx));
                return HCCL_SUCCESS;
            }
        }
        lastPollAicpuTime_ = curTime;
    }

    // 注意: 当前阶段暂不支持RDMA错误触发算子重执行，不轮询ParseRdmaErr
    // 后续如需适配, 参考A3 opretry_agent.cc中的OpRetryAgentRunning::ProcessEvent

    // 注意: 当前阶段暂不考虑跨超借轨, 不处理主动借轨相关的KfcStatus:kPlanSwitch或kSwitchError
    // 后续如需适配，参考A3 opretry_agent.cc中的OpRetryAgentRunning::ProcessEvent

    // 查看是否收到server的command
    RetryCommandInfo commandinfo;
    // 接收server发来的“命令+故障算子ID”
    ret = WaitCommandWithOpId(retryCtx, retryCtx->GetAgentSocket(), commandinfo, retryCtx->GetLinkTimeout());
    if (IsSendRecvSkipped(retryCtx, ret, __func__)) {
        return HCCL_SUCCESS;
    }
    if (ret == HCCL_SUCCESS) {
        if (commandinfo.command == RETRY_CMD_STOP_AICPU) { // 接收到有效command信息
            HCCL_RUN_INFO(
                "[Host][OpRetry][Agent][%s] recv command[%s] success, "
                "tag[%s], index[%u], srcRank[%u], dstRank[%u], isSendRecv[%d], streamId[%u]",
                __func__, GetReadableCmd(commandinfo.command), static_cast<const char*>(commandinfo.opId.tag),
                commandinfo.opId.index, commandinfo.opId.srcRank, commandinfo.opId.dstRank, commandinfo.opId.isSendRecv,
                commandinfo.opId.streamId);

            // 写入device命令（A3 KfcCommand::kStopLaunch -> A5 hcomm::OpRetryKfcCommand::OPRETRY_STOP_LAUNCH）
            CHK_RET(SetOpExecCmdWithOpId(
                retryCtx->GetH2dPtr(), hcomm::OpRetryKfcCommand::OPRETRY_STOP_LAUNCH, commandinfo.opId));

            // 保存故障算子
            retryCtx->GetCurFaultOpId() = commandinfo.opId;

            // 切换状态并返回
            CHK_RET(CreateOpRetryAgentByState(RETRY_STATE_POLL_AICPU_STOPED, retryCtx));
            return HCCL_SUCCESS;
        } else if (commandinfo.command == RETRY_CMD_RUNNING) { // 接收到RUN命令时发送保活数据
            // 注意: 当前AgentWaitCmd-ServerIssueCmd与AgentIssueResp-ServerWaitResp间的send-recv同步已存在超时报错,
            //     不需要Running状态下的额外保活机制; 防止后续业务需要增加保活, 这里与A3 opretry_agent.cc保持一致,
            //     保留agent处理保活命令的处理逻辑, 实际暂不触发.

            // 计算时间间隔, 达到保活间隔, 发送保活数据
            const auto keepTime = std::chrono::duration_cast<std::chrono::seconds>(curTime - lastKeepTime_);
            if (keepTime > keepTimeout_) {
                AgentRetryInfo& localRetryInfo = retryCtx->GetAgentRetryInfo();
                // 获取最新的本地重执行信息
                CHK_RET(GetRetryInfo(retryCtx, localRetryInfo));

                // 基于agent-server socket, 发送保活数据
                ret = IssueResponse(retryCtx, retryCtx->GetAgentSocket(), localRetryInfo, retryCtx->GetLinkTimeout());
                if (IsSendRecvSkipped(retryCtx, ret, __func__)) {
                    return HCCL_SUCCESS;
                }
                if (ret != HCCL_SUCCESS) { // 发送保活数据失败, 打印warning
                    HCCL_WARNING("[Host][OpRetry][Agent][%s] issue response fail, ret[%d]", __func__, ret);
                }
                HCCL_RUN_INFO(
                    "[Host][OpRetry][Agent][%s] upload tag[%s]", __func__,
                    static_cast<const char*>(localRetryInfo.opInfo.kfcRetryInfo.opId.tag));

                // 更新保活时间（上一次尝试发送保活的时间），表示本轮保活逻辑已经执行，下一轮重新从这个时间开始计算
                lastKeepTime_ = curTime;
            }
        }
    } else if (ret == HCCL_E_AGAIN) {
        // 未收到server命令，正常空处理
    } else if (!warnReported_) {
        // 与OpRetryServerRunning的处理方式保持一致
        HCCL_RUN_WARNING(
            "[Host][OpRetry][Agent][%s] WaitCommandWithOpId fail, ret[%u]", __func__, static_cast<u32>(ret));
        warnReported_ = true; // 状态机切换后会重置
    }

    // 轮询间隔，休眠
    SaluSleep(OP_RETRY_RUNNING_POLL_INTERVAL);
    return HCCL_SUCCESS;
}

HcclResult OpRetryAgentRunning::ParseRdmaErr(RetryContext* retryCtx, RetryState& nextState)
{
    // 注意: 当前阶段暂不考虑rdma错误触发的重执行，仅保留可编译逻辑
    // 后续如需适配，参考A3 opretry_agent.cc中的OpRetryAgentRunning::ParseRdmaErr
    UNUSED(retryCtx);
    nextState = RETRY_STATE_RESERVED;
    return HCCL_SUCCESS;
}

HcclResult OpRetryAgentRunning::ParseKfcErr(RetryContext* retryCtx, RetryState& nextState)
{
    nextState = RETRY_STATE_RESERVED;

    // 记录上一次轮询获取的错误码, 避免日志刷屏
    AgentRetryInfo& localRetryInfo = retryCtx->GetAgentRetryInfo(); // 获取localRetryInfo_引用
    hcomm::OpRetryKfcErrType lastError = localRetryInfo.opInfo.kfcError;

    // 从D2H读取AICPU算子执行状态
    CHK_RET(GetRetryInfo(retryCtx, localRetryInfo));

    // 获得最新的错误码及重执行次数
    hcomm::OpRetryKfcErrType kfcError = localRetryInfo.opInfo.kfcError;
    uint32_t retryCnt = localRetryInfo.opInfo.kfcRetryInfo.retryCount;

    // 处理AICPU算子执行错误码
    switch (kfcError) {
        case hcomm::OpRetryKfcErrType::NONE: {
            break;
        }
        case hcomm::OpRetryKfcErrType::SDMA_UB: {
            HCCL_RUN_INFO(
                "[Host][OpRetry][Agent][%s] Get ErrorCode[%s] retryCnt[%u]", __func__,
                GetReadableOpRetryKfcErrType(kfcError), retryCnt);
            nextState = RETRY_STATE_RESP_AICPU_ERR;
            break;
        }
        default: {
            if (lastError != kfcError) { // 校验错误类型, 避免日志刷屏
                HCCL_RUN_INFO(
                    "[Host][OpRetry][Agent][%s] KfcError[%s] is not support, do nothing", __func__,
                    GetReadableOpRetryKfcErrType(kfcError));
            }
            break;
        }
    }
    return HCCL_SUCCESS;
}

// 向server状态机发送信息
HcclResult OpRetryAgentResponse::ProcessEvent(RetryContext* retryCtx)
{
    // 获取预期的下一个状态
    AgentRetryInfo& localRetryInfo = retryCtx->GetAgentRetryInfo();
    RetryState nextState = RETRY_STATE_RESERVED;
    auto it = RETRY_AGENT_RESP_STATE_LABEL.find(localRetryInfo.retryState);
    CHK_PRT_RET(
        it == RETRY_AGENT_RESP_STATE_LABEL.end(),
        HCCL_ERROR(
            "[Host][OpRetry][Agent][%s] fail, state[%s] is not in RETRY_AGENT_RESP_STATE_LABEL", __func__,
            GetReadableState(localRetryInfo.retryState)),
        HCCL_E_INTERNAL);
    nextState = it->second;

    const hcomm::OpRetryKfcExecStatus& opInfo = localRetryInfo.opInfo;
    const HcclOpIdentifier& opId = opInfo.kfcRetryInfo.opId;
    HCCL_RUN_INFO(
        "[Host][OpRetry][Agent][%s] tag[%s], index[%u], srcRank[%u], dstRank[%u], "
        "isSendRecv[%d], kfcStatus[%s], kfcError[%s], retryCount[%u], streamId[%u], isNeedReportOpRetryErr[%d]",
        __func__, static_cast<const char*>(opId.tag), opId.index, opId.srcRank, opId.dstRank, opId.isSendRecv,
        GetReadableOpRetryKfcStatus(opInfo.kfcStatus), GetReadableOpRetryKfcErrType(opInfo.kfcError),
        opInfo.kfcRetryInfo.retryCount, opId.streamId, localRetryInfo.isNeedReportOpRetryErr);

    // AICPU重执行正常结束，host侧释放resume transport阶段创建的AicpuChannelPackDeviceMem
    if (localRetryInfo.retryState == RETRY_STATE_RESP_AICPU_RETRYEND) {
        CHK_RET(ReleaseChannelsDeviceMem(retryCtx));
    }

    // 发送数据
    HcclResult ret = IssueResponse(retryCtx, retryCtx->GetAgentSocket(), localRetryInfo, retryCtx->GetLinkTimeout());
    if (IsSendRecvSkipped(retryCtx, ret, __func__)) {
        return HCCL_SUCCESS;
    }
    CHK_PRT_RET(
        ret != HCCL_SUCCESS,
        HCCL_ERROR("[Host][OpRetry][Agent][%s] IssueResponse fail, ret[%u]", __func__, static_cast<uint32_t>(ret)),
        ret);
    CHK_RET(CreateOpRetryAgentByState(nextState, retryCtx));
    return HCCL_SUCCESS;
}

// 从server状态机接收命令
HcclResult OpRetryAgentWaitCmd::ProcessEvent(RetryContext* retryCtx)
{
    RetryState curState = retryCtx->GetRetryState();
    RetryState nextState = RETRY_STATE_RESERVED;
    RetryCommandInfo commandinfo;
    std::chrono::steady_clock::time_point startTime = std::chrono::steady_clock::now();
    const u32 timeoutValue = std::max(static_cast<u32>(retryCtx->GetLinkTimeout()), OP_RETRY_SEND_RECV_TIMEOUT)
                             + OP_RETRY_WAIT_AICPU_TIMEOUT;
    const std::chrono::seconds timeout = std::chrono::seconds(timeoutValue);

    // 接收到命令和当前状态不匹配时, 不做处理, 等待下一个命令, 直到命令正确或者超时
    while (true) {
        // 校验是否等待超时
        std::chrono::steady_clock::time_point curTime = std::chrono::steady_clock::now();
        const auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(curTime - startTime);
        CHK_PRT_RET(
            elapsed > timeout,
            HCCL_ERROR(
                "[Host][OpRetry][Agent][%s] WaitCommand timeout, group[%s], rank[%u], waitState[%s], timeout[%u s]",
                __func__, retryCtx->GetGroup().c_str(), retryCtx->GetRankId(), GetReadableState(curState),
                timeoutValue),
            HCCL_E_TIMEOUT);

        // 触发ns快恢时, 停止当前OpRetryAgentWaitCmd流程, 进入WaitResume
        CHK_PRT_RET(
            retryCtx->IsAgentStateWaitResume(),
            HCCL_RUN_INFO("[Host][OpRetry][Agent][%s] switched state from wait cmd to wait resume", __func__),
            HCCL_SUCCESS);

        HcclResult ret
            = WaitCommandWithOpId(retryCtx, retryCtx->GetAgentSocket(), commandinfo, retryCtx->GetLinkTimeout());
        if (IsSendRecvSkipped(retryCtx, ret, __func__)) {
            return HCCL_SUCCESS;
        }
        CHK_PRT_RET(
            ret != HCCL_SUCCESS && ret != HCCL_E_AGAIN,
            HCCL_ERROR(
                "[Host][OpRetry][Agent][%s] WaitCommandWithOpId fail, ret[%u]", __func__, static_cast<uint32_t>(ret)),
            ret);
        if (ret == HCCL_SUCCESS) {
            HCCL_RUN_INFO(
                "[Host][OpRetry][Agent][%s] state[%s] command[%s] "
                "tag[%s], index[%u], srcRank[%u], dstRank[%u], isSendRecv[%d], streamid[%u]",
                __func__, GetReadableState(curState), GetReadableCmd(commandinfo.command),
                static_cast<const char*>(commandinfo.opId.tag), commandinfo.opId.index, commandinfo.opId.srcRank,
                commandinfo.opId.dstRank, commandinfo.opId.isSendRecv, commandinfo.opId.streamId);
            // 注意: A3使用CHK_PRT, 这里使用CHK_RET避免吞掉错误
            CHK_RET(ParseCommandWithOpId(retryCtx, commandinfo, nextState));
            if (nextState != RETRY_STATE_RESERVED) { // 接收到的命令有效
                break;
            }
        }
        SaluSleep(OP_RETRY_SEND_RECV_INTERVAL);
    }
    CHK_RET(CreateOpRetryAgentByState(nextState, retryCtx));
    return HCCL_SUCCESS;
}

HcclResult
OpRetryAgentWaitCmd::ParseCommandWithOpId(RetryContext* retryCtx, RetryCommandInfo& commandinfo, RetryState& nextState)
{
    // 注意: A5算子重执行暂不支持跨超借轨, 无需校验isChangeLinkInfoInit_并调用InitChangeLinkInfo
    // 后续如需适配, 参考A3 opretry_agent.cc中OpRetryAgentWaitCmd::ParseCommandWithOpId

    // 校验当前状态是否合法
    RetryState curState = retryCtx->GetRetryState();
    nextState = RETRY_STATE_RESERVED;
    auto it = RETRY_AGENT_WAITCMD_STATE_LABEL.find(curState);
    if (it == RETRY_AGENT_WAITCMD_STATE_LABEL.end()) {
        // 注意: nextState为RETRY_STATE_RESERVED, OpRetryAgentWaitCmd::ProcessEvent会继续等待后续命令
        HCCL_WARNING("[Host][OpRetry][Agent][%s] invalid state %d", __func__, curState);
        return HCCL_SUCCESS;
    }

    // 校验命令是否与状态匹配
    AgentRetryInfo& localRetryInfo = retryCtx->GetAgentRetryInfo();
    switch (commandinfo.command) {
        case RETRY_CMD_STOP_AICPU: // 停卡
            if (curState == RETRY_STATE_WAIT_CMD_STOP_AICPU) {
                CHK_RET(SetOpExecCmdWithOpId(
                    retryCtx->GetH2dPtr(), hcomm::OpRetryKfcCommand::OPRETRY_STOP_LAUNCH, commandinfo.opId));
                retryCtx->GetCurFaultOpId() = commandinfo.opId;
                nextState = it->second;
            }
            break;
        case RETRY_CMD_STOP_STREAM: // 停流
            if (curState == RETRY_STATE_WAIT_CMD_STOP_STREAM) {
                CHK_RET(ClearThreadWithOpId(
                    retryCtx, HcclRtStreamClearStep::HCCL_STREAM_STOP, commandinfo.opId,
                    localRetryInfo.opInfo.kfcRetryInfo.opId));
                CHK_RET(SetOpExecCmdWithOpId(
                    retryCtx->GetH2dPtr(), hcomm::OpRetryKfcCommand::OPRETRY_STOP_EXEC, commandinfo.opId));
                nextState = it->second;
            }
            break;
        case RETRY_CMD_CLEAR_STREAM: // 清流
            if (curState == RETRY_STATE_WAIT_CMD_CLEAR_STREAM) {
                CHK_RET(ClearThreadWithOpId(
                    retryCtx, HcclRtStreamClearStep::HCCL_STREAM_CLEAR, commandinfo.opId,
                    localRetryInfo.opInfo.kfcRetryInfo.opId));
                nextState = it->second;
            }
            break;
        case RETRY_CMD_STOP_TRANSPORT: // 停channel
            if (curState == RETRY_STATE_WAIT_CMD_STOP_TRANSPORT) {
                // 注意: A5暂不支持RDMA跨超借轨, 无需调用SetTransportStatusForStop,
                //     通过setTransportStatusCallback_以及setTransportResumeStatusCallback_停止transport
                // 后续如需适配, 参考A3 opretry_agent.cc中OpRetryAgentWaitCmd::ParseCommandWithOpId

                // StopTransport阶段清理Host Channel
                CHK_RET(SetChannelStatusForStop(retryCtx));
                nextState = it->second;
            }
            break;
        case RETRY_CMD_CHECK_LINK: // 链路检查 (等待链路恢复; A5不包括主备网口检查)
            if (curState == RETRY_STATE_WAIT_CMD_CHECK_LINK) {
                // A5等待UB BGP收敛
                const u32 retryCnt = localRetryInfo.opInfo.kfcRetryInfo.retryCount;
                const u32 waitTime = (retryCnt == 0) ? retryCtx->GetRetryHoldTime() : retryCtx->GetRetryIntervalTime();
                SaluSleep(waitTime * TIME_MS_TO_US);
                HCCL_RUN_INFO("[Host][OpRetry][Agent][%s] wait for [%u]ms until the link recovers", __func__, waitTime);

                // 注意: A5算子重执行暂不支持跨超借轨, 无需通过GetLinkPortStatus获取主备网口的linkPortStatus,
                //     函数内只进行日志打印, 后续直接使用空linkPortStatus进行response发送给server;
                // 后续如需适配, 参考A3 opretry_agent.cc中OpRetryAgentWaitCmd::ParseCommandWithOpId
                CHK_RET(GetLinkPortStatus(retryCtx, retryCtx->GetLinkPortStatus()));

                // 切换下一状态
                nextState = it->second;
            }
            break;
        case RETRY_CMD_RESUME_TRANSPORT: // 链路恢复 (恢复channel; A5不包括跨超借轨)
            if (curState == RETRY_STATE_WAIT_CMD_RESUME_TRANSPORT) {
                CHK_RET(SetChannelStatusForResume(retryCtx));

                // 注意: A5算子重执行暂不支持跨超借轨, 无需通过SetOpChangeLinkInfo给aicpu下发切换链路命令,
                // 因此也不用进入POLL_AICPU_CHANGED等待aicpu回复, 直接进入RESP_RESUME_TRANSPORT状态
                nextState = it->second;
            }
            break;
        case RETRY_CMD_RESET_NOTIFY: // 重置notify
            if (curState == RETRY_STATE_WAIT_CMD_RESET_NOTIFY) {
                CHK_RET(ResetNotify(retryCtx));
                nextState = it->second;
            }
            break;
        case RETRY_CMD_CHECK_OPNAME: // 约束检查
            if (curState == RETRY_STATE_WAIT_CMD_CHECK) {
                CHK_RET(GetRetryInfo(retryCtx, localRetryInfo));
                nextState = it->second;
            }
            break;
        case RETRY_CMD_CAN_RETRY: // 重执行故障算子
            if (curState == RETRY_STATE_WAIT_CMD_CAN_RETRY) {
                // 注意: A5算子重执行暂不支持RDMA, 无需根据send/recv/BSR/其他算子, 清理RDMA error CQE
                // 后续如需适配, 参考A3 opretry_agent.cc中OpRetryAgentWaitCmd::ParseCommandWithOpId,
                //     类似Heartbeat::ClearCqeErr/ClearAllCqeErr在ClusterMonitor中进行适配

                // 更新H2D中的OpRetryKfcCommand, 通知aicpu重执行故障算子
                // 注意: 不覆盖OpRetryKfcCommand之后的deviceMemPtr
                CHK_RET(SetOpExecCmdWithOpId(
                    retryCtx->GetH2dPtr(), hcomm::OpRetryKfcCommand::OPRETRY_RETRY, commandinfo.opId));
                nextState = it->second;
            }
            break;
        case RETRY_CMD_RETRY_CONSTRAINT_FAIL: // 重执行约束失败
            nextState = RETRY_STATE_AGENT_RETRY_FAIL;
            localRetryInfo.isNeedReportOpRetryErr = true;
            HCCL_RUN_INFO(
                "[Host][OpRetry][Agent][%s] Retry is constraint "
                "(OpName is inconsistent or Inplace Error)",
                __func__);
            break;
        case RETRY_CMD_RETRY_FAIL: // 其他重执行失败
            nextState = RETRY_STATE_AGENT_RETRY_FAIL;
            break;
        default: { // 命令非当前状态预期, 不处理
            break;
        }
    }
    return HCCL_SUCCESS;
}

void OpRetryAgentWaitCmd::ResetBatchSendRecvRdmaErr(RetryContext* retryCtx, u32 dstRank)
{
    // 注意: 当前A5算子重执行暂不支持BSR和RDMA;
    // 后续如需适配, 参考A3 opretry_agent.cc中的OpRetryAgentWaitCmd::ResetBatchSendRecvRdmaErr
    UNUSED(retryCtx);
    UNUSED(dstRank);
    return;
}

HcclResult OpRetryAgentPollAicpuStop::ProcessEvent(RetryContext* retryCtx)
{
    CHK_PTR_NULL(retryCtx);

    std::chrono::steady_clock::time_point startTime = std::chrono::steady_clock::now();
    const std::chrono::seconds timeout = std::chrono::seconds(OP_RETRY_WAIT_AICPU_TIMEOUT);
    RetryState curState = retryCtx->GetRetryState();
    RetryState nextState = RETRY_STATE_RESERVED;

    // 获取当前poll状态对应的response状态
    auto stateIt = RETRY_AGENT_POLLAICPU_STATE_LABEL.find(curState);
    if (stateIt == RETRY_AGENT_POLLAICPU_STATE_LABEL.end()) {
        HCCL_ERROR("[Host][OpRetry][Agent][%s] state[%s] is invalid", __func__, GetReadableState(curState));
        return HCCL_E_INTERNAL;
    }

    // 轮询AICPU返回的OpRetryKfcStatus
    while (true) {
        // 触发ns快恢时, 停止当前OpRetryAgentPollAicpuStop流程, 进入WaitResume状态
        CHK_PRT_RET(
            retryCtx->IsAgentStateWaitResume(),
            HCCL_RUN_INFO("[Host][OpRetry][Agent][%s] switched state from poll aicpu to wait resume", __func__),
            HCCL_SUCCESS);

        // 获取agent本地RetryInfo
        AgentRetryInfo& localRetryInfo = retryCtx->GetAgentRetryInfo();

        // 从D2H通道读取AICPU当前执行状态
        hcomm::OpRetryKfcExecStatus& opInfo = localRetryInfo.opInfo;
        CHK_RET(GetOpExecInfo(retryCtx->GetD2hPtr(), opInfo));
        const hcomm::OpRetryKfcStatus& aicpuState = opInfo.kfcStatus;
        const hcomm::OpRetryKfcErrType& errorCode = opInfo.kfcError;
        const HcclOpIdentifier& opId = opInfo.kfcRetryInfo.opId;
        const char* tag = static_cast<const char*>(opId.tag);
        u32 index = opId.index;

        // 获取当前故障算子和D2H上报算子的Tag
        std::string curFaultTag = std::string(static_cast<const char*>(retryCtx->GetCurFaultOpId().tag));
        std::string curD2hTag = std::string(static_cast<const char*>(opId.tag));

        // 根据curState等待对应OpRetryKfcStatus
        // 注意: A5算子重执行暂不支持跨超借轨, 因此不会处于RETRY_STATE_POLL_AICPU_CHANGED状态,
        //     无需轮询等待KfcStatus::kChanged;
        // 后续如需适配, 参考A3 opretry_agent.cc中OpRetryAgentPollAicpuStop::ProcessEvent
        switch (curState) {
            case RETRY_STATE_POLL_AICPU_STOPED: {
                // 等待AICPU进入StopLaunch或更进一步的StopExec状态
                if (aicpuState == hcomm::OpRetryKfcStatus::OPRETRY_STOP_LAUNCH
                    || aicpuState == hcomm::OpRetryKfcStatus::OPRETRY_STOP_EXEC) {
                    // Send/Recv场景需要校验当前故障算子的Tag; 上报的算子非send/recv则无需校验
                    if ((retryCtx->GetCurFaultOpId().isSendRecv && curFaultTag == curD2hTag) || !opId.isSendRecv) {
                        HCCL_RUN_INFO(
                            "[Host][OpRetry][Agent][%s] curFaultTag[%s] curD2hTag[%s], "
                            "isSendRecv[%u]",
                            __func__, curFaultTag.c_str(), curD2hTag.c_str(), retryCtx->GetCurFaultOpId().isSendRecv);
                        nextState = stateIt->second;
                    }
                } else if (
                    aicpuState == hcomm::OpRetryKfcStatus::OPRETRY_ERROR
                    && errorCode == hcomm::OpRetryKfcErrType::EXEC_CONSTRAINT) {
                    // 执行约束导致当前算子不支持重执行
                    localRetryInfo.isNeedReportOpRetryErr = true;
                    HCCL_ERROR("[Host][OpRetry][Agent][%s] can not retry for constraint", __func__);
                    nextState = RETRY_STATE_RESP_RUNNING_ERR;
                }
                break;
            }
            case RETRY_STATE_POLL_STREAM_STOPED: {
                // 等待AICPU通过D2H上报StopExec状态
                if (aicpuState == hcomm::OpRetryKfcStatus::OPRETRY_STOP_EXEC) {
                    nextState = stateIt->second;
                } else if (
                    aicpuState == hcomm::OpRetryKfcStatus::OPRETRY_ERROR
                    && errorCode == hcomm::OpRetryKfcErrType::EXEC_CONSTRAINT) {
                    // 执行约束导致当前算子不支持重执行
                    localRetryInfo.isNeedReportOpRetryErr = true;
                    HCCL_ERROR("[Host][OpRetry][Agent][%s] can not retry for constraint", __func__);
                    nextState = RETRY_STATE_RESP_RUNNING_ERR;
                }
                break;
            }
            case RETRY_STATE_POLL_AICPU_RETRYEND: {
                // 等待AICPU完成本次重执行并进入后续状态
                if (aicpuState == hcomm::OpRetryKfcStatus::OPRETRY_STOP_LAUNCH
                    || aicpuState == hcomm::OpRetryKfcStatus::OPRETRY_RUNNING
                    || aicpuState == hcomm::OpRetryKfcStatus::END) {
                    nextState = stateIt->second;
                }
                break;
            }
            default: {
                HCCL_ERROR("[Host][OpRetry][Agent][%s] state[%s] is invalid", __func__, GetReadableState(curState));
                return HCCL_E_INTERNAL;
            }
        }

        // 获取到下一状态后结束当前轮询
        if (nextState != RETRY_STATE_RESERVED) {
            HCCL_RUN_INFO(
                "[Host][OpRetry][Agent][%s] success, retryState[%s], aicpuState[%s], tag[%s], index[%u]", __func__,
                GetReadableState(curState), GetReadableOpRetryKfcStatus(aicpuState), tag, index);
            HCCL_RUN_INFO(
                "[Host][OpRetry][Agent][%s] tag[%s], index[%u], srcRank[%u], dstRank[%u], "
                "isSendRecv[%d], streamId[%u], retryCnt[%u]",
                __func__, static_cast<const char*>(opId.tag), opId.index, opId.srcRank, opId.dstRank, opId.isSendRecv,
                opId.streamId, opInfo.kfcRetryInfo.retryCount);
            break;
        }

        // 超时检查
        std::chrono::steady_clock::time_point curTime = std::chrono::steady_clock::now();
        const auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(curTime - startTime);
        CHK_PRT_BREAK(
            elapsed >= timeout,
            HCCL_ERROR(
                "[Host][OpRetry][Agent][%s] timeout, retryState[%s], aicpuState[%s], tag[%s], index[%u]", __func__,
                GetReadableState(curState), GetReadableOpRetryKfcStatus(aicpuState), tag, index),
            nextState = RETRY_STATE_RESP_RUNNING_ERR);

        // 避免持续空轮询占用Host CPU
        SaluSleep(OP_RETRY_POLL_AICPU_STATE_INTERVAL);
    }

    CHK_RET(CreateOpRetryAgentByState(nextState, retryCtx));
    return HCCL_SUCCESS;
}

// 向server状态机发送链路信息 (A5只用于告知UB换链等待完成, 不包括主备网口信息)
HcclResult OpRetryAgentResponseLinkInfo::ProcessEvent(RetryContext* retryCtx)
{
    HCCL_INFO("[Host][OpRetry][Agent][%s] begin", __func__);
    // 获取预期的下一个状态
    RetryState nextState = RETRY_STATE_WAIT_CHANGE_LINK_INFO;

    // 发送数据
    HcclResult ret = IssueLinkPortCheckResult(
        retryCtx, retryCtx->GetAgentSocket(), retryCtx->GetLinkPortStatus(), retryCtx->GetLinkTimeout());
    if (IsSendRecvSkipped(retryCtx, ret, __func__)) {
        return HCCL_SUCCESS;
    }
    CHK_PRT_RET(
        ret != HCCL_SUCCESS,
        HCCL_ERROR(
            "[Host][OpRetry][Agent][%s] IssueLinkPortCheckResult failed, ret[%u], group[%s], "
            "rankId[%u], cmd[%u], linkTimeout[%d]",
            __func__, static_cast<u32>(ret), retryCtx->GetGroup().c_str(), retryCtx->GetRankId(),
            retryCtx->GetLinkPortStatus().cmd, retryCtx->GetLinkTimeout()),
        ret);
    CHK_RET(CreateOpRetryAgentByState(nextState, retryCtx));
    HCCL_INFO("[Host][OpRetry][Agent][%s] success", __func__);
    return HCCL_SUCCESS;
}

// 从server状态机接收主备借轨命令 (A5暂不支持跨超借轨, 直接跳转下一状态)
HcclResult OpRetryAgentWaitChangeLinkInfo::ProcessEvent(RetryContext* retryCtx)
{
    HCCL_INFO("[Host][OpRetry][Agent][%s] begin", __func__);

    // 注意: A5算子重执行暂不支持跨超借轨, 因此无需接收server发送的ChangeLinkInfo并更新到localChangeLinkInfo_
    // 后续如需适配, 参考A3 opretry_agent.cc中的OpRetryAgentWaitChangeLinkInfo::ProcessEvent

    RetryState nextState = RETRY_STATE_WAIT_CMD_RESUME_TRANSPORT;
    CHK_RET(CreateOpRetryAgentByState(nextState, retryCtx));

    HCCL_INFO("[Host][OpRetry][Agent][%s] success", __func__);
    return HCCL_SUCCESS;
}

// RETRY_STATE_AGENT_RETRY_FAIL
HcclResult OpRetryAgentRetryFail::ProcessEvent(RetryContext* retryCtx)
{
    CHK_PTR_NULL(retryCtx);

    // FAIL状态不能保证AICPU已停止通过H2D中的channelUrmaResAddr访问ChannelInfo，因此不能在这里调用ReleaseChannelsDeviceMem;
    // 若后续再次重执行，SetChannelStatusForResume会在重新Pack前释放旧资源;
    // 若不再重执行，则由RetryContext析构兜底释放，最终释放前必须确保AICPU已不再访问这些DeviceMem.

    // 切换agent状态机
    AgentRetryInfo& localRetryInfo = retryCtx->GetAgentRetryInfo();
    HCCL_INFO("[Host][OpRetry][Agent][%s] set state to running", __func__);
    if (localRetryInfo.isNeedReportOpRetryErr) {
        CHK_RET(SetOpExecCmd(retryCtx->GetH2dPtr(), hcomm::OpRetryKfcCommand::OPRETRY_REPORT_RETRY_ERR));
        HCCL_RUN_INFO(
            "[Host][OpRetry][Agent][%s] isNeedReportOpRetryErr[%d]", __func__, localRetryInfo.isNeedReportOpRetryErr);
    } else {
        CHK_RET(SetOpExecCmd(retryCtx->GetH2dPtr(), hcomm::OpRetryKfcCommand::OPRETRY_EXIT));
    }
    CHK_RET(CreateOpRetryAgentByState(RETRY_STATE_AGENT_RUNNING, retryCtx));

    // 清理标志，防止后续重执行错误误报
    localRetryInfo.isNeedReportOpRetryErr = false;

    // 注意: A5算子重执行暂不支持RDMA, 因此无需广播HEARTBEAT_CQE_ERR异常给整个集群并清空RDMA error CQE
    // 后续如需适配, 参考A3 opretry_agent.cc中OpRetryAgentRetryFail::ProcessEvent,
    //     类似Heartbeat::BroadcastCqeErr在ClusterMonitor中进行适配

    return HCCL_SUCCESS;
}

HcclResult OpRetryAgentWaitResume::ProcessEvent(RetryContext* retryCtx)
{
    CHK_PTR_NULL(retryCtx);

    // 注意: A5算子重执行暂不支持跨超借轨, 这里不判断!retryCtx->haveCommEnableBackupLink_
    //     后续如需适配, 参考A3 opretry_agent.cc中的OpRetryAgentWaitResume::ProcessEvent
    if (!retryCtx->IsAgentStateWaitResume()) {
        // ns recovery已经结束，退出WaitResume状态，恢复Agent Running状态
        CHK_RET(CreateOpRetryAgentByState(RETRY_STATE_AGENT_RUNNING, retryCtx));
        HCCL_RUN_INFO(
            "[Host][OpRetry][Agent][%s] group[%s] rankId[%u], ns recovery finished, set state to running", __func__,
            retryCtx->GetGroup().c_str(), retryCtx->GetRankId());
        return HCCL_SUCCESS;
    }

    // ns recovery尚未结束，继续保持WaitResume状态
    // 注意: A5算子重执行暂不支持跨超借轨, 这里无需等待server RESUME_CMD_CHECK_LINK/RESUME_CMD_RUNNING命令
    //     后续如需适配, 参考A3 opretry_agent.cc中的OpRetryAgentWaitResume::ProcessEvent
    SaluSleep(OP_RETRY_RUNNING_POLL_INTERVAL);
    return HCCL_SUCCESS;
}

} // namespace hcomm
