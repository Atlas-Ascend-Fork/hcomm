/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "op_retry_server.h"

namespace hcomm {

HcclResult CreateOpRetryServerByState(RetryState state, RetryContext* retryCtx)
{
    HCCL_INFO("[Host][OpRetry][Server][%s] state[%s]", __func__, GetReadableState(state));
    std::shared_ptr<OpRetryBase> retryPtr = nullptr;
    switch (state) {
        case RETRY_STATE_SERVER_RUNNING: {
            EXCEPTION_CATCH((retryPtr = std::make_shared<OpRetryServerRunning>()), return HCCL_E_PTR);
            break;
        }
        case RETRY_STATE_HANDLE_ALL_ERR: {
            EXCEPTION_CATCH((retryPtr = std::make_shared<OpRetryServerHandleError>()), return HCCL_E_PTR);
            break;
        }
        case RETRY_STATE_SERVER_RETRY_FAIL: {
            EXCEPTION_CATCH((retryPtr = std::make_shared<OpRetryServerRetryFail>()), return HCCL_E_PTR);
            break;
        }
        case RETRY_STATE_WAIT_LINK_CHECKED: {
            EXCEPTION_CATCH((retryPtr = std::make_shared<OpRetryServerWaitLinkInfo>()), return HCCL_E_PTR);
            break;
        }
        case RETRY_STATE_WAIT_AICPU_STOPED:
        case RETRY_STATE_WAIT_STREAM_STOPED:
        case RETRY_STATE_WAIT_STREAM_CLEARED:
        case RETRY_STATE_WAIT_STOP_TRANSPORT:
        case RETRY_STATE_WAIT_NOTIFY_RESETED:
        case RETRY_STATE_WAIT_RESUME_TRANSPORT:
        case RETRY_STATE_WAIT_CHECK_INFO:
        case RETRY_STATE_WAIT_CAN_RETRY: {
            EXCEPTION_CATCH((retryPtr = std::make_shared<OpRetryServerWaitResp>()), return HCCL_E_PTR);
            break;
        }
        case RETRY_STATE_CHECK_ALL_LINK: {
            EXCEPTION_CATCH((retryPtr = std::make_shared<OpRetryServerCheckAllLink>()), return HCCL_E_PTR);
            break;
        }
        case RETRY_STATE_CMD_RESUME_TRANSPORT: {
            EXCEPTION_CATCH((retryPtr = std::make_shared<OpRetryServerIssueChangeLinkAndResume>()), return HCCL_E_PTR);
            break;
        }
        case RETRY_STATE_CMD_STOP_AICPU:
        case RETRY_STATE_CMD_STOP_STREAM:
        case RETRY_STATE_CMD_CLEAR_STREAM:
        case RETRY_STATE_CMD_STOP_TRANSPORT:
        case RETRY_STATE_CMD_CHECK_LINK:
        case RETRY_STATE_CMD_RESET_NOTIFY:
        case RETRY_STATE_CMD_CHECK:
        case RETRY_STATE_CMD_CAN_RETRY: {
            EXCEPTION_CATCH((retryPtr = std::make_shared<OpRetryServerIssueCmd>()), return HCCL_E_PTR);
            break;
        }
        case RETRY_STATE_CHECK_OP: {
            EXCEPTION_CATCH((retryPtr = std::make_shared<OpRetryServerCheckOp>()), return HCCL_E_PTR);
            break;
        }
        // 注意: A5不支持借轨, 相关状态机暂时移除, 包括:
        // (i) SwitchNicServerCheckAllSwitchRanks检查各agennt主动接轨信息，并发送cmd命令;
        // (ii) ResumeServerCheckAllLink Resume过程Server下发命令给agent检查链路/接收到agent回复后检查所有链路情况
        // (iii) ResumeServerChangeLink Resume过程Server下发命令给agent进行借轨/接收到借轨成功消息后切换下一状态
        default: {
            HCCL_ERROR("[Host][OpRetry][Server][%s] failed, state[%s] is invalid", __func__, GetReadableState(state));
            return HCCL_E_NOT_SUPPORT;
        }
    }
    retryCtx->SetRetryState(state, retryPtr);
    return HCCL_SUCCESS;
}

HcclResult OpRetryServerBase::ProcessError(RetryContext* retryCtx)
{
    HCCL_ERROR(
        "[Host][OpRetry][Server][%s] run fail, rankId[%u], state[%s]", __func__, retryCtx->GetRankId(),
        retryCtx->GetReadableCtxState());

    // 状态切换至RETRY_STATE_SERVER_RETRY_FAIL
    CHK_RET(CreateOpRetryServerByState(RETRY_STATE_SERVER_RETRY_FAIL, retryCtx));
    return HCCL_SUCCESS;
}

HcclResult OpRetryServerRunning::ProcessEvent(RetryContext* retryCtx)
{
    std::map<u32, HcclOpIdentifier>& errorRankList = retryCtx->GetErrorRankList();
    if (errorRankList.size() > 0) {
        // 若当前errorRankList_中有未处理的errorRank，则先进行处理
        HCCL_RUN_INFO(
            "[Host][OpRetry][Server][%s] deal rank from errorRankList_, size[%zu]", __func__, errorRankList.size());
        CHK_RET(CreateOpRetryServerByState(RETRY_STATE_HANDLE_ALL_ERR, retryCtx));
        return HCCL_SUCCESS;
    }

    const std::chrono::seconds timeout = std::chrono::seconds(OP_RETRY_KEEP_INTERVAL);
    // 遍历所有 serverSockets_，轮询接收agent上报的状态帧
    std::map<u32, HcclAgentInfo>& serverSockets = retryCtx->GetServerSockets();
    for (auto& serverSocket : serverSockets) {
        const u32 agentId = serverSocket.first;
        HcclAgentInfo& agentInfo = serverSocket.second;
        AgentRetryInfo& retryInfo = agentInfo.agentRetryInfo;

        // 已关闭或已确认不可继续接收的 Agent 不再轮询，避免日志刷屏。
        if (disableAgent_.find(agentId) != disableAgent_.end()) {
            continue;
        }

        // 记录时间, 检测和对端上一次通信时间是否超过保活时间
        std::chrono::steady_clock::time_point curTime = std::chrono::steady_clock::now();
        if (lastRecvTimes_.find(agentId) == lastRecvTimes_.end()) {
            lastRecvTimes_.insert(std::make_pair(agentId, curTime));
        }

        // 轮询接收agent状态机信息
        HcclResult ret = WaitResponse(retryCtx, agentInfo.socket, retryInfo, retryCtx->GetLinkTimeout());
        if (IsSendRecvSkipped(retryCtx, ret, __func__)) {
            return HCCL_SUCCESS;
        }
        if (ret == HCCL_SUCCESS) { // 成功接收到数据
            // 注意: A5算子重执行当前暂不支持主动借轨, 因此无需检查是否需要接收 ActiveSwitchInfo，进入主动借轨校验阶段
            // 后续如需适配, 参考A3 opretry_server.cc中的OpRetryServerRunning::ProcessEvent

            // 解析agent上报的状态码, 并根据状态码切换状态
            RetryState nextState = RETRY_STATE_SERVER_RUNNING;
            CHK_RET(ParseErrorCode(retryCtx, agentInfo, nextState));
            if (nextState != RETRY_STATE_SERVER_RUNNING) {
                // 收到第一个报错后加入 errorRankList_ 中，并切换到 RETRY_STATE_HANDLE_ALL_ERR 状态。
                const HcclOpIdentifier& opId = retryInfo.opInfo.kfcRetryInfo.opId;
                const char* tag = static_cast<const char*>(opId.tag);
                HCCL_RUN_INFO(
                    "[Host][OpRetry][Server][%s] agent[%u] tag[%s] index[%u] find error, "
                    "insert to errorRankList_",
                    __func__, agentId, tag, opId.index);
                errorRankList.insert(std::make_pair(agentId, opId));
                CHK_RET(CreateOpRetryServerByState(RETRY_STATE_HANDLE_ALL_ERR, retryCtx));
                return HCCL_SUCCESS;
            }

            lastRecvTimes_[agentId] = curTime;
        } else if (ret == HCCL_E_AGAIN) { // 未收到数据
            // 注意: 当前AgentWaitCmd-ServerIssueCmd与AgentIssueResp-ServerWaitResp间的send-recv同步已存在超时报错,
            //     不需要Running状态下的额外保活机制; 防止后续业务需要增加保活, 这里与A3 opretry_server.cc保持一致,
            //     保留server超时提醒的处理逻辑, 实际不发送RETRY_CMD_RUNNING保活命令.

            // 进行保活超时提示，不切换状态
            // 注意: RUNNING状态当前不发送保活命令, 稳态下不会有帧, 本提示会周期性触发, 仅作信息记录
            const auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(curTime - lastRecvTimes_[agentId]);
            if (elapsed > timeout) {
                HCCL_INFO("[Host][OpRetry][Server][%s] recv Retry Frame from agentId[%u] timeout", __func__, agentId);
                lastRecvTimes_[agentId] = curTime;
            }
        } else {                           // 接收数据失败
            disableAgent_.insert(agentId); // 状态机切换后会重置
            HCCL_RUN_WARNING(
                "[Host][OpRetry][Server][%s] WaitResponse from agentId[%u] fail, ret[%u]", __func__, agentId, ret);
        }
    }

    // 轮询间隔
    SaluSleep(OP_RETRY_RUNNING_POLL_INTERVAL);
    return HCCL_SUCCESS;
}

HcclResult OpRetryServerRunning::ParseErrorCode(RetryContext* retryCtx, HcclAgentInfo& agentInfo, RetryState& nextState)
{
    // 获取接收到的错误码
    const AgentRetryInfo& retryInfo = agentInfo.agentRetryInfo;
    const hcomm::OpRetryKfcErrType& errorCode = retryInfo.opInfo.kfcError;

    // 处理接收到的数据
    switch (errorCode) {
        case hcomm::OpRetryKfcErrType::NONE: {
            // 发送保活数据，携带一个空的opid
            RetryCommandInfo commandInfo{};
            commandInfo.command = RETRY_CMD_RUNNING;
            const HcclResult ret
                = IssueCommandWithOpId(retryCtx, agentInfo.socket, commandInfo, retryCtx->GetLinkTimeout());
            if (IsSendRecvSkipped(retryCtx, ret, __func__)) {
                return HCCL_SUCCESS;
            }
            CHK_RET(ret);
            break;
        }
        // 注意: A5算子重执行暂不支持RDMA, 这里无需处理KfcErrType::RDMA并设置retryCtx->isRdmaError
        // 后续如需适配, 参考A3 opretry_server.cc中的OpRetryServerRunning::ParseErrorCode
        case hcomm::OpRetryKfcErrType::EXEC_CONSTRAINT:
        case hcomm::OpRetryKfcErrType::SDMA_UB: { // 处理ERROR
            // 调整为 RETRY_STATE_CMD_STOP_AICPU 状态，触发停卡
            nextState = RETRY_STATE_CMD_STOP_AICPU;
            HCCL_RUN_INFO(
                "[Host][OpRetry][Server][%s] recv ErrorCode[%s] from rank[%u]", __func__,
                GetReadableOpRetryKfcErrType(errorCode), retryInfo.rankId);
            break;
        }
        default: { // 不支持的ErrorCode, 保持RETRY_STATE_SERVER_RUNNING状态
            HCCL_ERROR(
                "[Host][OpRetry][Server][%s] recv invalid ErrorCode[%s] from rank[%u]", __func__,
                GetReadableOpRetryKfcErrType(errorCode), retryInfo.rankId);
            break;
        }
    }

    return HCCL_SUCCESS;
}

HcclResult OpRetryServerHandleError::ProcessEvent(RetryContext* retryCtx)
{
    const u32 timeoutValue = std::max(static_cast<u32>(retryCtx->GetLinkTimeout()), OP_RETRY_SEND_RECV_TIMEOUT)
                             + OP_RETRY_WAIT_AICPU_TIMEOUT;
    const std::chrono::seconds timeout = std::chrono::seconds(timeoutValue);
    std::chrono::steady_clock::time_point startTime = std::chrono::steady_clock::now();

    // 故障收集循环至少休眠 1 ms，避免 HoldTime 为 0 时忙轮询。
    const u32 waitTime = std::max(retryCtx->GetRetryHoldTime(), 1U);
    while (true) {
        // 触发ns快恢时, 停止当前OpRetryServerHandleError流程, 进入WaitResume
        CHK_PRT_RET(
            retryCtx->IsServerStateWaitResume(),
            HCCL_RUN_INFO("[Host][OpRetry][Server][%s] switched state form wait handle error to wait resume", __func__),
            HCCL_SUCCESS);

        // 判断是否超时
        std::chrono::steady_clock::time_point curTime = std::chrono::steady_clock::now();
        const auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(curTime - startTime);
        if (elapsed > timeout) {
            HCCL_ERROR("[Host][OpRetry][Server][%s] timeout", __func__);
            for (auto& it : retryCtx->GetServerSockets()) {
                std::string tag
                    = std::string(static_cast<const char*>(it.second.agentRetryInfo.opInfo.kfcRetryInfo.opId.tag));
                HCCL_ERROR(
                    "[Host][OpRetry][Server][%s] retryinfo rank[%u] tag[%s] index[%u] IpInfo[%s]", __func__, it.first,
                    tag.c_str(), it.second.agentRetryInfo.opInfo.kfcRetryInfo.opId.index,
                    it.second.agentRetryInfo.dfxIpInfo);
            }
            return HCCL_E_TIMEOUT;
        }

        // 轮询接收agent信息,只期望收上故障信息
        std::map<u32, HcclOpIdentifier>& errorRankList = retryCtx->GetErrorRankList();
        HCCL_RUN_INFO("[Host][OpRetry][Server][%s] errorRankList[%zu] before poll", __func__, errorRankList.size());
        for (auto& it : retryCtx->GetServerSockets()) {
            const u32& agentId = it.first;
            if (errorRankList.find(agentId) != errorRankList.end()) {
                // 若当前rank已在errorRankList_，则不进行轮询
                continue;
            }
            // 轮询接收agent状态机信息
            HcclResult ret
                = WaitResponse(retryCtx, it.second.socket, it.second.agentRetryInfo, retryCtx->GetLinkTimeout());
            if (IsSendRecvSkipped(retryCtx, ret, __func__)) {
                return HCCL_SUCCESS;
            }
            CHK_PRT_RET(
                ret != HCCL_SUCCESS && ret != HCCL_E_AGAIN,
                HCCL_ERROR(
                    "[Host][OpRetry][Server][%s] WaitResponse fail, agent[%u], ret[%u]", __func__, agentId,
                    static_cast<uint32_t>(ret)),
                ret);
            if (ret == HCCL_SUCCESS) { // 成功接收到数据
                RetryState nextState = RETRY_STATE_SERVER_RUNNING;
                CHK_RET(ParseErrorCode(retryCtx, it.second, nextState));
                if (nextState != RETRY_STATE_SERVER_RUNNING) {
                    // 当前rank报错，收集到errorRankList_后统一处理
                    HCCL_RUN_INFO(
                        "[Host][OpRetry][Server][%s] agent[%u] tag[%s] index[%u] find error, "
                        "insert to errorRankList_",
                        __func__, agentId, it.second.agentRetryInfo.opInfo.kfcRetryInfo.opId.tag,
                        it.second.agentRetryInfo.opInfo.kfcRetryInfo.opId.index);
                    errorRankList.insert(std::make_pair(agentId, it.second.agentRetryInfo.opInfo.kfcRetryInfo.opId));
                    continue;
                }
            } else if (ret == HCCL_E_AGAIN) {
                // 未收到数据，则发送一个保活数据给agent
                RetryCommandInfo commandInfo;
                commandInfo.command = RETRY_CMD_RUNNING;
                const HcclResult ret
                    = IssueCommandWithOpId(retryCtx, it.second.socket, commandInfo, retryCtx->GetLinkTimeout());
                if (IsSendRecvSkipped(retryCtx, ret, __func__)) {
                    return HCCL_SUCCESS;
                }
                CHK_RET(ret);
            }
        }
        HCCL_RUN_INFO("[Host][OpRetry][Server][%s] errorRankList[%zu] after poll", __func__, errorRankList.size());

        // 临时按序存放errorRankList_中的agentId
        std::set<u32> errorRanks;
        for (const auto& it : errorRankList) {
            errorRanks.insert(it.first);
        }

        // 对errorRanks中rank进行遍历
        bool isFoundSendRecv = false;
        std::map<u32, HcclAgentInfo>& serverSockets = retryCtx->GetServerSockets();
        std::vector<u32>& needRetryServerRanks = retryCtx->GetNeedRetryServerRanks();
        for (u32 rank : errorRanks) {
            if (errorRankList[rank].isSendRecv) {
                // 当前报错rank中存在send/recv算子，优先处理send/recv算子
                isFoundSendRecv = true;
                HcclOpIdentifier curOpId = errorRankList[rank];
                uint32_t remoteRank = (rank == curOpId.dstRank) ? curOpId.srcRank : curOpId.dstRank;
                auto remoteIt = serverSockets.find(remoteRank);
                CHK_PRT_RET(
                    remoteIt == serverSockets.end() || remoteIt->second.socket == nullptr,
                    HCCL_ERROR("[Host][OpRetry][Server][%s] invalid rank[%u] or null socket", __func__, remoteRank),
                    HCCL_E_PARA);
                HcclOpIdentifier& remoteOpId = remoteIt->second.agentRetryInfo.opInfo.kfcRetryInfo.opId;
                std::string curTag = std::string(static_cast<const char*>(curOpId.tag));
                std::string remoteTag = std::string(static_cast<const char*>(remoteOpId.tag));

                // 注意: A5算子重执行暂不支持Send/Recv/BatchSendRecv，无需获取BSR isTaskStart/tag/index等相关信息并打印
                // 后续如需适配, 参考A3 opretry_server.cc中的OpRetryServerHandleError::ProcessEvent
                HCCL_RUN_INFO(
                    "[Host][OpRetry][Server][%s] curRank[%u], tag[%s], index[%u]"
                    "remoteRank[%u], remotetag[%s], remoteindex[%u]",
                    __func__, rank, curTag.c_str(), curOpId.index, remoteRank, remoteTag.c_str(), remoteOpId.index);

                // 注意: A5算子重执行暂不支持Send/Recv/BatchSendRecv, 无需校验BSR opType/tag/index
                // 后续如需适配, 参考A3 opretry_server.cc中的OpRetryServerHandleError::ProcessEvent
                CHK_PRT_RET(
                    curOpId.opType == HcclCMDType::HCCL_CMD_BATCH_SEND_RECV,
                    HCCL_ERROR("[Host][OpRetry][Server][%s] invalid opType[%u]", __func__, curOpId.opType),
                    HCCL_E_INTERNAL);
                if ((curTag == remoteTag && curOpId.index == remoteOpId.index)) {
                    // 从errorRankList_中清除本端和对端rank
                    errorRankList.erase(rank);
                    if (errorRankList.find(remoteRank) != errorRankList.end()) {
                        // 注意: A5算子重执行暂不支持BSR, 无需重复校验tag/index
                        // 后续如需适配, 参考A3 opretry_server.cc中的OpRetryServerHandleError::ProcessEvent
                        HCCL_RUN_INFO(
                            "[Host][OpRetry][Server][%s] delete remoteRank[%u] from errorRankList_", __func__,
                            remoteRank);
                        errorRankList.erase(remoteRank);
                    }

                    // 触发重执行
                    HCCL_RUN_INFO(
                        "[Host][OpRetry][Server][%s] begin to exec retry of tag[%s] from "
                        "rank[%u] and rank[%u]",
                        __func__, curTag.c_str(), rank, remoteRank);
                    needRetryServerRanks.clear();
                    CHK_RET(SetNeedRetryServerRank(retryCtx, curOpId));
                    CHK_RET(CreateOpRetryServerByState(RETRY_STATE_CMD_STOP_AICPU, retryCtx));
                    return HCCL_SUCCESS;
                }
            }
        }

        // 如果未进行send/recv算子处理，才处理其他算子
        if (!isFoundSendRecv) {
            u32 firstErrorRank = *(errorRanks.begin());
            HcclOpIdentifier curOpId = errorRankList[firstErrorRank];
            std::string curTag = std::string(static_cast<const char*>(curOpId.tag));

            errorRankList.clear(); // 非send/recv的故障都属于整个集合通信的故障，可以一起处理

            // 开始重执行
            HCCL_RUN_INFO(
                "[Host][OpRetry][Server][%s] begin to exec retry of tag[%s] from rank[%u]", __func__, curTag.c_str(),
                firstErrorRank);
            needRetryServerRanks.clear();
            CHK_RET(SetNeedRetryServerRank(retryCtx, curOpId));
            CHK_RET(CreateOpRetryServerByState(RETRY_STATE_CMD_STOP_AICPU, retryCtx));
            return HCCL_SUCCESS;
        }

        errorRanks.clear();
        SaluSleep(waitTime * TIME_MS_TO_US);
        HCCL_INFO(
            "[Host][OpRetry][Server][%s] no rank can retry, wait for [%u]ms for collect all error rank", __func__,
            waitTime);
    }
    return HCCL_SUCCESS;
}

HcclResult OpRetryServerHandleError::SetNeedRetryServerRank(RetryContext* retryCtx, const HcclOpIdentifier& opId)
{
    if (opId.isSendRecv) {
        // 在send/recv场景下，仅需对本端和对端进行重执行即可
        if (retryCtx->GetServerSockets().find(opId.srcRank) == retryCtx->GetServerSockets().end()
            || retryCtx->GetServerSockets().find(opId.dstRank) == retryCtx->GetServerSockets().end()) {
            HCCL_ERROR(
                "[Host][OpRetry][Server][%s] srcRank[%u] or dstRank[%u] isn't in serverSockets_", __func__,
                opId.srcRank, opId.dstRank);
            return HCCL_E_INTERNAL;
        }
        retryCtx->GetNeedRetryServerRanks().push_back(opId.srcRank);
        retryCtx->GetNeedRetryServerRanks().push_back(opId.dstRank);
        retryCtx->GetCurFaultOpId() = opId;
        HCCL_INFO(
            "[Host][OpRetry][Server][%s] set needRetryServerRank[%zu] for send/recv success: "
            "srcRank=[%u], dstRank=[%u], tag=[%s], streamid=[%u]",
            __func__, retryCtx->GetNeedRetryServerRanks().size(), opId.srcRank, opId.dstRank, opId.tag, opId.streamId);
    } else {
        // 其余场景下需要对所有rank进行重执行
        for (auto& it : retryCtx->GetServerSockets()) {
            retryCtx->GetNeedRetryServerRanks().push_back(it.first);
        }
        retryCtx->GetCurFaultOpId() = opId;
        HCCL_DEBUG(
            "[Host][OpRetry][Server][%s] set needRetryServerRank[%zu] success", __func__,
            retryCtx->GetNeedRetryServerRanks().size());
    }
    return HCCL_SUCCESS;
}

HcclResult OpRetryServerIssueCmd::ProcessEvent(RetryContext* retryCtx)
{
    HcclResult ret = HCCL_SUCCESS;
    RetryState curState = retryCtx->GetRetryState();

    // 获取下一个状态
    auto itState = RETRY_SERVER_STATE_TRANSFER_LABEL.find(curState);
    CHK_PRT_RET(
        itState == RETRY_SERVER_STATE_TRANSFER_LABEL.end(),
        HCCL_ERROR(
            "[Host][OpRetry][Server][%s] fail, state[%s] is not in RETRY_SERVER_STATE_TRANSFER_LABEL", __func__,
            GetReadableState(curState)),
        HCCL_E_INTERNAL);
    RetryState nextState = itState->second;

    // 发送命令
    auto itCommand = RETRY_SERVER_STATE_TO_CMD_LABEL.find(curState);
    CHK_PRT_RET(
        itCommand == RETRY_SERVER_STATE_TO_CMD_LABEL.end(),
        HCCL_ERROR(
            "[Host][OpRetry][Server][%s] fail, state[%s] is not in RETRY_SERVER_STATE_TO_CMD_LABEL", __func__,
            GetReadableState(curState)),
        HCCL_E_INTERNAL);
    RetryCommand command = itCommand->second;
    HCCL_INFO(
        "[Host][OpRetry][Server][%s] curState[%s], command[%s]", __func__, GetReadableState(curState),
        GetReadableCmd(command));

    for (u32 rank : retryCtx->GetNeedRetryServerRanks()) {
        RetryCommandInfo commandInfo;
        commandInfo.command = command;
        commandInfo.opId = retryCtx->GetCurFaultOpId();
        HCCL_INFO(
            "[Host][OpRetry][Server][%s] tag[%s], index[%u], srcRank[%u], dstRank[%u], isSendRecv[%d],"
            "streamid[%u]",
            __func__, commandInfo.opId.tag, commandInfo.opId.index, commandInfo.opId.srcRank, commandInfo.opId.dstRank,
            commandInfo.opId.isSendRecv, commandInfo.opId.streamId);
        auto socketIt = retryCtx->GetServerSockets().find(rank);
        CHK_PRT_RET(
            socketIt == retryCtx->GetServerSockets().end() || socketIt->second.socket == nullptr,
            HCCL_ERROR("[Host][OpRetry][Server][%s] invalid rank[%u] or null socket", __func__, rank), HCCL_E_PARA);
        ret = IssueCommandWithOpId(retryCtx, socketIt->second.socket, commandInfo, retryCtx->GetLinkTimeout());
        if (IsSendRecvSkipped(retryCtx, ret, __func__)) {
            return HCCL_SUCCESS;
        }
        CHK_PRT_RET(
            ret != HCCL_SUCCESS,
            HCCL_ERROR(
                "[Host][OpRetry][Server][%s] IssueCommand fail, ret[%u], curState[%s], command[%s]", __func__,
                static_cast<uint32_t>(ret), GetReadableState(curState), GetReadableCmd(command)),
            ret);
    }
    CHK_RET(CreateOpRetryServerByState(nextState, retryCtx));
    return HCCL_SUCCESS;
}

HcclResult OpRetryServerWaitResp::ProcessEvent(RetryContext* retryCtx)
{
    std::chrono::steady_clock::time_point startTime = std::chrono::steady_clock::now();
    const u32 timeoutValue = std::max(static_cast<u32>(retryCtx->GetLinkTimeout()), OP_RETRY_SEND_RECV_TIMEOUT)
                             + OP_RETRY_WAIT_AICPU_TIMEOUT;
    const std::chrono::seconds timeout = std::chrono::seconds(timeoutValue);
    RetryState curState = retryCtx->GetRetryState();

    // 获取预期的下一个server状态
    auto serverTransferIt = RETRY_SERVER_STATE_TRANSFER_LABEL.find(curState);
    CHK_PRT_RET(
        serverTransferIt == RETRY_SERVER_STATE_TRANSFER_LABEL.end(),
        HCCL_ERROR(
            "[Host][OpRetry][Server][%s] fail, state[%s] is not in RETRY_SERVER_STATE_TRANSFER_LABEL", __func__,
            GetReadableState(curState)),
        HCCL_E_INTERNAL);
    RetryState nextState = serverTransferIt->second;

    // 获取预期的对端agent状态
    auto agentStateIt = RETRY_SERVER_WAIT_AGENT_STATE_LABEL.find(curState);
    CHK_PRT_RET(
        agentStateIt == RETRY_SERVER_WAIT_AGENT_STATE_LABEL.end(),
        HCCL_ERROR(
            "[Host][OpRetry][Server][%s] fail, state[%s] is not in RETRY_SERVER_WAIT_AGENT_STATE_LABEL", __func__,
            GetReadableState(curState)),
        HCCL_E_INTERNAL);
    RetryState expectedAgentState = agentStateIt->second;

    HCCL_DEBUG(
        "[Host][OpRetry][Server][%s] state[%s], expect next state[%s], expect peer state[%s]", __func__,
        GetReadableState(curState), GetReadableState(nextState), GetReadableState(expectedAgentState));

    // 轮询等待所有agent的response
    std::set<u32> receivedRanks; // 记录已接收到valid response的agents
    while (receivedRanks.size() < retryCtx->GetNeedRetryServerRanks().size()) {
        // 触发ns快恢时, 停止当前OpRetryServerWaitResp流程, 进入WaitResume
        CHK_PRT_RET(
            retryCtx->IsServerStateWaitResume(),
            HCCL_RUN_INFO("[Host][OpRetry][Server][%s] switched state form wait resp to wait resume", __func__),
            HCCL_SUCCESS);

        // 检查是否超时
        std::chrono::steady_clock::time_point curTime = std::chrono::steady_clock::now();
        const auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(curTime - startTime);
        if (elapsed > timeout) {
            HCCL_ERROR(
                "[Host][OpRetry][Server][%s] WaitResp timeout, group[%s], state[%s], expectedResponse[%s], "
                "receivedRanks[%zu], totalRanks[%zu], timeout[%u s]",
                __func__, retryCtx->GetGroup().c_str(), GetReadableState(retryCtx->GetRetryState()),
                GetReadableState(expectedAgentState), receivedRanks.size(), retryCtx->GetNeedRetryServerRanks().size(),
                timeoutValue);
            for (u32 rank : retryCtx->GetNeedRetryServerRanks()) {
                HCCL_ERROR(
                    "[Host][OpRetry][Server][%s] WaitResp timeout, group[%s], rank[%u], responseReceived[%d]", __func__,
                    retryCtx->GetGroup().c_str(), rank, receivedRanks.find(rank) != receivedRanks.end());
            }
            return HCCL_E_TIMEOUT;
        }

        // 轮询等待剩余agent的response
        for (u32 rank : retryCtx->GetNeedRetryServerRanks()) {
            // 接收过valid response的agent不再轮询
            if (receivedRanks.find(rank) != receivedRanks.end()) {
                continue;
            }

            // 接收agent信息
            auto socketIt = retryCtx->GetServerSockets().find(rank);
            CHK_PRT_RET(
                socketIt == retryCtx->GetServerSockets().end() || socketIt->second.socket == nullptr,
                HCCL_ERROR("[Host][OpRetry][Server][%s] invalid rank[%u] or null socket", __func__, rank), HCCL_E_PARA);
            HcclAgentInfo& agentInfo = socketIt->second;
            HcclResult ret
                = WaitResponse(retryCtx, agentInfo.socket, agentInfo.agentRetryInfo, retryCtx->GetLinkTimeout());
            if (IsSendRecvSkipped(retryCtx, ret, __func__)) {
                return HCCL_SUCCESS;
            }
            CHK_PRT_RET(
                ret != HCCL_SUCCESS && ret != HCCL_E_AGAIN,
                HCCL_ERROR(
                    "[Host][OpRetry][Server][%s] WaitResponse fail, ret[%u]", __func__, static_cast<uint32_t>(ret)),
                ret);

            RetryState agentState = agentInfo.agentRetryInfo.retryState;
            if (ret == HCCL_SUCCESS && agentState == expectedAgentState) { // 接收到对端信息且状态有效
                receivedRanks.insert(rank);
                HCCL_INFO(
                    "[Host][OpRetry][Server][%s] recv success from agent[%u], agentState[%s]", __func__, rank,
                    GetReadableState(agentState));
            } else if (ret == HCCL_SUCCESS && agentState == RETRY_STATE_RESP_RUNNING_ERR) { // 对端重执行失败
                receivedRanks.insert(rank);
                PrintAgentInfoAfterFail(retryCtx->GetServerSockets(), receivedRanks, agentInfo);
                HCCL_ERROR(
                    "[Host][OpRetry][Server][%s] agent[%u] with IpInfo[%s] retry fail, "
                    "command all rank retry fail",
                    __func__, rank, agentInfo.agentRetryInfo.dfxIpInfo);
                retryCtx->SetNeedReportOpRetryErr(agentInfo.agentRetryInfo.isNeedReportOpRetryErr);
                HCCL_RUN_INFO(
                    "[Host][OpRetry][Server][%s] retry fail, isNeedReportOpRetryErr[%d]", __func__,
                    retryCtx->IsNeedReportOpRetryErr());
                CHK_RET(CreateOpRetryServerByState(RETRY_STATE_SERVER_RETRY_FAIL, retryCtx));
                return HCCL_SUCCESS;
            }
            if (receivedRanks.size() < retryCtx->GetNeedRetryServerRanks().size()) {
                SaluSleep(OP_RETRY_SEND_RECV_INTERVAL);
            }
        }
    }
    CHK_RET(CreateOpRetryServerByState(nextState, retryCtx));
    return HCCL_SUCCESS;
}

void OpRetryServerWaitResp::PrintAgentInfoAfterFail(
    std::map<u32, HcclAgentInfo>& serverSockets, std::set<u32>& receivedRanks, HcclAgentInfo& agentInfo)
{
    for (auto it = serverSockets.begin(); it != serverSockets.end(); ++it) {
        if (receivedRanks.find(it->first) == receivedRanks.end()) { // 未接收到有效数据
            continue;
        }
        HcclOpIdentifier& opId = it->second.agentRetryInfo.opInfo.kfcRetryInfo.opId;
        const char* tag = static_cast<const char*>(opId.tag);
        u32 index = opId.index;
        const hcomm::OpRetryKfcStatus& aicpuState = it->second.agentRetryInfo.opInfo.kfcStatus;
        if (aicpuState == hcomm::OpRetryKfcStatus::END) { // 该rank未下发算子，或算子已执行结束
            HCCL_ERROR(
                "[Host][OpRetry][Server][%s] agent[%u] with IpInfo[%s], hccl op not launch or "
                "is complete, hccl aicpu can not retry",
                __func__, it->first, it->second.agentRetryInfo.dfxIpInfo);
            agentInfo.agentRetryInfo.isNeedReportOpRetryErr = true;
        }
        HCCL_RUN_INFO(
            "[Host][OpRetry][Server][%s] agent[%u], tag[%s], index[%u], aicpuStatus[%s]", __func__, it->first, tag,
            index, GetReadableOpRetryKfcStatus(aicpuState));
    }
}

HcclResult OpRetryServerWaitResume::ProcessEvent(RetryContext* retryCtx)
{
    // 注意: A5算子重执行暂不支持跨超借轨, 这里不判断!retryCtx->haveCommEnableBackupLink_
    //     后续如需适配, 参考A3 opretry_server.cc中的OpRetryServerWaitResume::ProcessEvent
    if (!retryCtx->IsServerStateWaitResume()) {
        // ns recovery已经结束，退出WaitResume状态，恢复Server Running状态
        CHK_RET(CreateOpRetryServerByState(RETRY_STATE_SERVER_RUNNING, retryCtx));
        HCCL_RUN_INFO(
            "[Host][OpRetry][Server][%s] group[%s], ns recovery finished, set state to running", __func__,
            retryCtx->GetGroup().c_str());
        return HCCL_SUCCESS;
    }

    // ns recovery尚未结束，继续保持WaitResume状态
    // 注意: A5算子重执行暂不支持跨超借轨, 这里无需发送RESUME_CMD_CHECK_LINK命令
    //     后续如需适配, 参考A3 opretry_server.cc中的OpRetryServerWaitResume::ProcessEvent

    SaluSleep(OP_RETRY_RUNNING_POLL_INTERVAL);

    return HCCL_SUCCESS;
}

HcclResult OpRetryServerCheckOp::ProcessEvent(RetryContext* retryCtx)
{
    HcclResult ret = CheckRetryInfo(*retryCtx);
    RetryState nextState = (ret == HCCL_SUCCESS) ? RETRY_STATE_CMD_CHECK_LINK : RETRY_STATE_SERVER_RETRY_FAIL;

    if (ret == HCCL_E_OPRETRY_FAIL) {
        HCCL_RUN_INFO("[Host][OpRetry][Server][%s] Opname is Inconsistent, RETRY_CONSTRAINT, ret[%u]", __func__, ret);
        retryCtx->SetNeedReportOpRetryErr(true);
    }

    HCCL_RUN_INFO(
        "[Host][OpRetry][Server][%s] check op ret[%d], nextState[%s]", __func__, ret, GetReadableState(nextState));
    CHK_RET(CreateOpRetryServerByState(nextState, retryCtx));
    return HCCL_SUCCESS;
}

HcclResult OpRetryServerWaitLinkInfo::ProcessEvent(RetryContext* retryCtx)
{
    // 正常发送linkportstate，A5只保留cmd
    std::chrono::steady_clock::time_point startTime = std::chrono::steady_clock::now();
    const u32 timeoutValue = std::max(static_cast<u32>(retryCtx->GetLinkTimeout()), OP_RETRY_SEND_RECV_TIMEOUT)
                             + OP_RETRY_WAIT_AICPU_TIMEOUT;
    const std::chrono::seconds timeout = std::chrono::seconds(timeoutValue);

    // 下一个server状态
    RetryState nextState = RETRY_STATE_CHECK_ALL_LINK;

    // 从所有需要重执行的agent接收linkPortStatus (A5算子重执行发送的是空结构体)
    std::set<u32> receivedRanks;
    while (receivedRanks.size() < retryCtx->GetNeedRetryServerRanks().size()) {
        // 触发ns快恢时, 停止当前OpRetryServerWaitLinkInfo流程, 进入WaitResume
        CHK_PRT_RET(
            retryCtx->IsServerStateWaitResume(),
            HCCL_RUN_INFO("[Host][OpRetry][Server][%s] switched state form wait link to wait resume", __func__),
            HCCL_SUCCESS);

        // 超时检查
        std::chrono::steady_clock::time_point curTime = std::chrono::steady_clock::now();
        const auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(curTime - startTime);
        if (elapsed > timeout) {
            HCCL_ERROR(
                "[Host][OpRetry][Server][%s] WaitLinkInfo timeout, group[%s], state[%s], expectedResponse[%s], "
                "receivedRanks[%zu], totalRanks[%zu], timeout[%u s]",
                __func__, retryCtx->GetGroup().c_str(), GetReadableState(retryCtx->GetRetryState()), "LinkPortStatus",
                receivedRanks.size(), retryCtx->GetNeedRetryServerRanks().size(), timeoutValue);
            for (u32 rank : retryCtx->GetNeedRetryServerRanks()) {
                HCCL_ERROR(
                    "[Host][OpRetry][Server][%s] WaitLinkInfo timeout, group[%s], rank[%u], responseReceived[%d]",
                    __func__, retryCtx->GetGroup().c_str(), rank, receivedRanks.find(rank) != receivedRanks.end());
            }
            return HCCL_E_TIMEOUT;
        }

        // 轮询剩余agent, 接收linkPortStatus
        for (u32 rank : retryCtx->GetNeedRetryServerRanks()) {
            if (receivedRanks.find(rank) != receivedRanks.end()) {
                continue;
            }

            // 接收agent信息
            auto socketIt = retryCtx->GetServerSockets().find(rank);
            CHK_PRT_RET(
                socketIt == retryCtx->GetServerSockets().end() || socketIt->second.socket == nullptr,
                HCCL_ERROR("[Host][OpRetry][Server][%s] invalid rank[%u] or null socket", __func__, rank), HCCL_E_PARA);
            HcclAgentInfo& retryInfo = socketIt->second;
            HcclResult ret = WaitLinkPortCheckResult(
                retryCtx, retryInfo.socket, retryInfo.linkPortStatus, retryCtx->GetLinkTimeout());
            if (IsSendRecvSkipped(retryCtx, ret, __func__)) {
                return HCCL_SUCCESS;
            }
            CHK_PRT_RET(
                ret != HCCL_SUCCESS && ret != HCCL_E_AGAIN,
                HCCL_ERROR("[Host][OpRetry][Server][%s] fail, ret[%u]", __func__, static_cast<uint32_t>(ret)), ret);
            if (ret == HCCL_SUCCESS) {
                receivedRanks.insert(rank);
                HCCL_INFO("[Host][OpRetry][Server][%s] recv success from dst[%u], ", __func__, rank);
            }
            if (receivedRanks.size() < retryCtx->GetNeedRetryServerRanks().size()) {
                SaluSleep(OP_RETRY_SEND_RECV_INTERVAL);
            }
        }
    }
    CHK_RET(CreateOpRetryServerByState(nextState, retryCtx));
    HCCL_INFO("[Host][OpRetry][Server][%s] success", __func__);
    return HCCL_SUCCESS;
}

HcclResult OpRetryServerCheckAllLink::ProcessEvent(RetryContext* retryCtx)
{
    // 注意: A5算子重执行不支持跨超借轨, LinkPortStatus仅用于标志HCCS换链等待完成, 不包含主备链路信息,
    // 无需检查主备网口并设置changeLinkInfo 后续如需适配, 参考A3
    // opretry_server.cc中OpRetryServerCheckAllLink::ProcessEvent

    // 所有rank网口确认成功，切换到给agent发借轨命令状态
    CHK_RET(CreateOpRetryServerByState(RETRY_STATE_CMD_RESUME_TRANSPORT, retryCtx));

    return HCCL_SUCCESS;
}

HcclResult OpRetryServerIssueChangeLinkAndResume::ProcessEvent(RetryContext* retryCtx)
{
    // 注意: A5算子重执行暂不支持跨超借轨, 因此此处server不发送ChangeLinkInfo信息
    // 后续如需适配, 参考A3 opretry_server.cc中的OpRetryServerIssueChangeLinkAndResume::ProcessEvent

    // 切换到通用IssueCmd处理对象，下一轮向各Agent下发RETRY_CMD_RESUME_TRANSPORT
    std::shared_ptr<OpRetryBase> retryPtr = nullptr;
    EXCEPTION_CATCH((retryPtr = std::make_shared<OpRetryServerIssueCmd>()), return HCCL_E_PTR);
    RetryState nextState = RETRY_STATE_CMD_RESUME_TRANSPORT;
    retryCtx->SetRetryState(nextState, retryPtr);
    HCCL_INFO("[Host][OpRetry][Server][%s] success", __func__);
    return HCCL_SUCCESS;
}

HcclResult OpRetryServerRetryFail::ProcessEvent(RetryContext* retryCtx)
{
    RetryCommandInfo commandInfo;
    commandInfo.command = RETRY_CMD_RETRY_FAIL;
    if (retryCtx->IsNeedReportOpRetryErr()) {
        commandInfo.command = RETRY_CMD_RETRY_CONSTRAINT_FAIL;
        HCCL_RUN_INFO(
            "[Host][OpRetry][Server][%s] isNeedReportOpRetryErr[%d], command[%s]", __func__,
            retryCtx->IsNeedReportOpRetryErr(), GetReadableCmd(commandInfo.command));
    }
    HCCL_INFO(
        "[Host][OpRetry][Server][%s] could not retry, command all rank %s", __func__,
        GetReadableCmd(commandInfo.command));
    for (u32 rank : retryCtx->GetNeedRetryServerRanks()) {
        auto socketIt = retryCtx->GetServerSockets().find(rank);
        CHK_PRT_RET(
            socketIt == retryCtx->GetServerSockets().end() || socketIt->second.socket == nullptr,
            HCCL_ERROR("[Host][OpRetry][Server][%s] invalid rank[%u] or null socket", __func__, rank), HCCL_E_PARA);
        HcclResult ret
            = IssueCommandWithOpId(retryCtx, socketIt->second.socket, commandInfo, retryCtx->GetLinkTimeout());
        if (IsSendRecvSkipped(retryCtx, ret, __func__)) {
            return HCCL_SUCCESS;
        }
        CHK_PRT_RET(
            ret != HCCL_SUCCESS,
            HCCL_ERROR(
                "[Host][OpRetry][Server][%s] IssueCommandWithOpId AgentId[%u] fail, ret[%u]", __func__, rank,
                static_cast<uint32_t>(ret)),
            ret);
    }

    // 注意: A5算子重执行暂不支持RDMA, 因此无需广播HEARTBEAT_OPRETRY_NOT_SUPPORT异常给整个集群
    // 后续如需适配, 参考A3 opretry_server.cc中OpRetryServerRetryFail::ProcessEvent

    RetryState nextState = RETRY_STATE_SERVER_RUNNING;
    CHK_RET(CreateOpRetryServerByState(nextState, retryCtx));
    retryCtx->SetNeedReportOpRetryErr(false);
    return HCCL_SUCCESS;
}

} // namespace hcomm
