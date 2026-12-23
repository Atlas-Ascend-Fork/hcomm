/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "op_retry_base.h"

#include "acl/acl_rt.h"
#include "adapter_rts_common.h"
#include "common/cast_utils_pub.h"
#include "op_retry_agent.h"
#include "op_retry_server.h"
#include "thread.h"
#include "mem_device_pub.h"
#include "endpoint_pair/channel/channel_process_pub.h"

#include <algorithm>
#include <chrono>
#include <shared_mutex>
#include "env_config/env_config_v2.h"

namespace hcomm {
static HcclResult StreamClear(const std::string& commId, u32 streamId, aclrtStream stream, HcclRtStreamClearStep step)
{
    CHK_PTR_NULL(stream);

    // A5不支持旧的rtStreamClear接口。停流阶段停止正在执行的任务，清流阶段丢弃未执行任务并恢复流状态。
    aclError ret;
    if (step == HcclRtStreamClearStep::HCCL_STREAM_STOP) {
        ret = aclrtStreamStop(stream);
        HCCL_INFO(
            "[Host][OpRetry][Agent][%s] Call aclrtStreamStop, ret[%d], "
            "param: commId[%s], streamId[%u], stream[%p], step[%d]",
            __func__, ret, commId.c_str(), streamId, stream, step);
    } else {
        ret = aclrtStreamAbort(stream);
        HCCL_INFO(
            "[Host][OpRetry][Agent][%s] Call aclrtStreamAbort, ret[%d], "
            "param: commId[%s], streamId[%u], stream[%p], step[%d]",
            __func__, ret, commId.c_str(), streamId, stream, step);
    }
    CHK_PRT_RET(
        ret != ACL_SUCCESS,
        HCCL_ERROR(
            "[Host][OpRetry][Agent][%s] Failed to clear stream, ret[%d], commId[%s], streamId[%u], step[%d]", __func__,
            ret, commId.c_str(), streamId, step),
        HCCL_E_RUNTIME);
    return HCCL_SUCCESS;
}

HcclResult OpRetryBase::Handle(RetryContext* retryCtx)
{
    // 待snapshot上线后, 实现并调用CheckSnapshotStatus(retryCtx)适配重执行
    if (retryCtx->IsPaused()) {
        SaluSleep(OP_RETRY_RUNNING_POLL_INTERVAL);
        return HCCL_SUCCESS;
    }

    // agent按需进入WaitResume状态 (适配A5 ns recovery)
    if (!retryCtx->IsRootRetryCtx() && retryCtx->IsAgentStateWaitResume()
        && retryCtx->GetRetryState() != RETRY_STATE_AGENT_WAIT_RESUME) {
        std::shared_ptr<OpRetryBase> retryPtr = nullptr;
        EXCEPTION_CATCH(retryPtr = std::make_shared<OpRetryAgentWaitResume>(), return HCCL_E_PTR);
        retryCtx->SetRetryState(RETRY_STATE_AGENT_WAIT_RESUME, retryPtr);
        retryCtx->ResetAgentState();
        HCCL_INFO("[Host][OpRetry][Agent][%s] agent switches to wait resume.", __func__);
        return HCCL_SUCCESS;
    }

    // server按需进入WaitResume状态 (适配A5 ns recovery)
    if (retryCtx->IsRootRetryCtx() && retryCtx->IsServerStateWaitResume()
        && retryCtx->GetRetryState() != RETRY_STATE_SERVER_WAIT_RESUME) {
        std::shared_ptr<OpRetryBase> retryPtr = nullptr;
        EXCEPTION_CATCH(retryPtr = std::make_shared<OpRetryServerWaitResume>(), return HCCL_E_PTR);
        retryCtx->SetRetryState(RETRY_STATE_SERVER_WAIT_RESUME, retryPtr);
        retryCtx->ResetServerState();
        HCCL_INFO("[Host][OpRetry][Server][%s] server switches to wait resume.", __func__);
        return HCCL_SUCCESS;
    }

    // 注意: 如果发生未被重执行状态机内部消化的错误 (aicpu上报的错误, 内部超时, server进约束等),
    // op_retry_manager.cc中的RetryStateMonitor会打印error日志后直接return, 退出重执行状态机
    HcclResult ret = ProcessEvent(retryCtx);
    if (ret != HCCL_SUCCESS) {
        // 打印error日志, 但不要直接返回, 继续执行标记isOpretryQuit为true
        HcclResult processErrRet = ProcessError(retryCtx);
        CHK_PRT_CONT(
            processErrRet != HCCL_SUCCESS,
            HCCL_ERROR(
                "[Host][OpRetry][%s][%s] ProcessError failed, processErrRet[%d]",
                retryCtx->IsRootRetryCtx() ? "Server" : "Agent", __func__, processErrRet));

        // 重执行状态机内部操作完全结束, 标记isOpretryQuit为true
        retryCtx->SetOpRetryQuit(true);
    }
    return ret;
}

/* root-host 交互 */
HcclResult OpRetryBase::IssueResponse(
    RetryContext* retryCtx, std::shared_ptr<Hccl::Socket> socket, AgentRetryInfo& retryInfo, s32 linkTimeout)
{
    HcclResult ret = Send(retryCtx, socket, &retryInfo, sizeof(AgentRetryInfo), linkTimeout, "Agent");
    if (ret == HCCL_SUCCESS) {
        HCCL_DEBUG(
            "[Host][OpRetry][Agent][%s] success, cmd[%u], state[%s], linkTimeout[%d]", __func__, retryInfo.cmd,
            GetReadableState(retryInfo.retryState), linkTimeout);
    }
    return ret;
}

// 非阻塞接收, 若已经收到部分数据, 则变为阻塞接收, 直到收到完整数据或超时
HcclResult OpRetryBase::WaitResponse(
    RetryContext* retryCtx, std::shared_ptr<Hccl::Socket> socket, AgentRetryInfo& retryInfo, s32 linkTimeout)
{
    HcclResult ret = Recv(retryCtx, socket, &retryInfo, sizeof(AgentRetryInfo), linkTimeout, "Server");
    if (ret == HCCL_SUCCESS) {
        HCCL_DEBUG(
            "[Host][OpRetry][Server][%s] success, cmd[%u], state[%s], linkTimeout[%d]", __func__, retryInfo.cmd,
            GetReadableState(retryInfo.retryState), linkTimeout);
    }
    return ret;
}

HcclResult OpRetryBase::IssueCommand(
    RetryContext* retryCtx, std::shared_ptr<Hccl::Socket> socket, RetryCommand command, s32 linkTimeout)
{
    HcclResult ret = Send(retryCtx, socket, &command, sizeof(RetryCommand), linkTimeout, "Server");
    if (ret == HCCL_SUCCESS) {
        HCCL_DEBUG(
            "[Host][OpRetry][Server][%s] success, command[%s], linkTimeout[%d]", __func__, GetReadableCmd(command),
            linkTimeout);
    }
    return ret;
}

HcclResult OpRetryBase::WaitCommand(
    RetryContext* retryCtx, std::shared_ptr<Hccl::Socket> socket, RetryCommand& command, s32 linkTimeout)
{
    HcclResult ret = Recv(retryCtx, socket, &command, sizeof(RetryCommand), linkTimeout, "Agent");
    if (ret == HCCL_SUCCESS) {
        HCCL_DEBUG(
            "[Host][OpRetry][Agent][%s] success, command[%s], linkTimeout[%d]", __func__, GetReadableCmd(command),
            linkTimeout);
    }
    return ret;
}

HcclResult OpRetryBase::IssueCommandWithOpId(
    RetryContext* retryCtx, std::shared_ptr<Hccl::Socket> socket, RetryCommandInfo& commandInfo, s32 linkTimeout)
{
    HcclResult ret = Send(retryCtx, socket, &commandInfo, sizeof(RetryCommandInfo), linkTimeout, "Server");
    if (ret == HCCL_SUCCESS) {
        HCCL_DEBUG(
            "[Host][OpRetry][Server][%s] success, command[%s], cmd[%u], opIndex[%u], opTag[%s], "
            "linkTimeout[%d]",
            __func__, GetReadableCmd(commandInfo.command), commandInfo.cmd, commandInfo.opId.index,
            ReinterpretAs<const char*>(commandInfo.opId.tag), linkTimeout);
    }
    return ret;
}

HcclResult OpRetryBase::WaitCommandWithOpId(
    RetryContext* retryCtx, std::shared_ptr<Hccl::Socket> socket, RetryCommandInfo& commandInfo, s32 linkTimeout)
{
    HcclResult ret = Recv(retryCtx, socket, &commandInfo, sizeof(RetryCommandInfo), linkTimeout, "Agent");
    if (ret == HCCL_SUCCESS) {
        HCCL_DEBUG(
            "[Host][OpRetry][Agent][%s] success, command[%s], cmd[%u], opIndex[%u], opTag[%s], linkTimeout[%d]",
            __func__, GetReadableCmd(commandInfo.command), commandInfo.cmd, commandInfo.opId.index,
            ReinterpretAs<const char*>(commandInfo.opId.tag), linkTimeout);
    }
    return ret;
}

HcclResult OpRetryBase::IssueLinkPortCheckResult( // 仿照此类其他函数，增加参数 linkTimeout
    RetryContext* retryCtx, std::shared_ptr<Hccl::Socket> socket, LinkPortStatus& linkPortStatus, s32 linkTimeout)
{
    HcclResult ret = Send(retryCtx, socket, &linkPortStatus, sizeof(LinkPortStatus), linkTimeout, "Agent");
    if (ret == HCCL_SUCCESS) {
        HCCL_DEBUG("[Host][OpRetry][Agent][%s] success, linkTimeout[%d]", __func__, linkTimeout);
    }
    return ret;
}

HcclResult OpRetryBase::WaitLinkPortCheckResult(
    RetryContext* retryCtx, std::shared_ptr<Hccl::Socket> socket, LinkPortStatus& linkPortStatus, s32 linkTimeout)
{
    HcclResult ret = Recv(retryCtx, socket, &linkPortStatus, sizeof(LinkPortStatus), linkTimeout, "Server");
    if (ret == HCCL_SUCCESS) {
        HCCL_DEBUG("[Host][OpRetry][Server][%s] success, cmd[%u]", __func__, linkPortStatus.cmd);
    }
    return ret;
}

/* 校验 */
HcclResult OpRetryBase::CheckRetryInfo(RetryContext& retryCtx)
{
    // getter 获取 "本轮需要重执行的Rank列表" 和 "Server 保存的各个 Agent 数据"
    std::vector<u32>& needRetryServerRanks = retryCtx.GetNeedRetryServerRanks();
    std::map<u32, HcclAgentInfo>& serverSockets = retryCtx.GetServerSockets();

    CHK_PRT_RET(
        needRetryServerRanks.empty(), HCCL_ERROR("[Host][OpRetry][Server][%s] needRetryServerRanks is empty", __func__),
        HCCL_E_INTERNAL);
    const u32 standRank = needRetryServerRanks.front();
    auto standIt = serverSockets.find(standRank);
    CHK_PRT_RET(
        standIt == serverSockets.end(),
        HCCL_ERROR("[Host][OpRetry][Server][%s] standRank[%u] not found in serverSockets", __func__, standRank),
        HCCL_E_INTERNAL);
    const AgentRetryInfo& retryInfoStand = standIt->second.agentRetryInfo;

    for (u32 rank : needRetryServerRanks) {
        auto it = serverSockets.find(rank);
        CHK_PRT_RET(
            it == serverSockets.end(),
            HCCL_ERROR("[Host][OpRetry][Server][%s] rank[%u] not found in serverSockets", __func__, rank),
            HCCL_E_INTERNAL);
        const AgentRetryInfo& retryInfo = it->second.agentRetryInfo;

        const hcomm::OpRetryKfcExecStatus& opInfo = retryInfo.opInfo;
        const HcclOpIdentifier& opId = opInfo.kfcRetryInfo.opId;
        const u32 retryCnt = opInfo.kfcRetryInfo.retryCount;

        HCCL_RUN_INFO(
            "[Host][OpRetry][Server][%s] rankId[%u], opName[%s], index[%u], retryCnt[%u], linkState[%d]", __func__,
            retryInfo.rankId, ReinterpretAs<const char*>(opId.tag), opId.index, retryCnt, retryInfo.linkState);

        // 校验opName一致性
        CHK_RET(CheckOpName(retryInfo, retryInfoStand));

        // 校验重传次数
        CHK_RET(CheckMaxRetryCnt(retryInfo, retryCtx.GetRetryMaxCnt()));

        // 校验链路状态
        CHK_RET(CheckLinkStates(retryInfo));
    }
    return HCCL_SUCCESS;
}

HcclResult OpRetryBase::CheckOpName(const AgentRetryInfo& retryInfo1, const AgentRetryInfo& retryInfo2)
{
    const hcomm::OpRetryKfcExecStatus& opInfo1 = retryInfo1.opInfo;
    const hcomm::OpRetryKfcExecStatus& opInfo2 = retryInfo2.opInfo;

    const HcclOpIdentifier& opId1 = opInfo1.kfcRetryInfo.opId;
    const HcclOpIdentifier& opId2 = opInfo2.kfcRetryInfo.opId;

    // 注意: A5暂不支持P2P算子重执行, 这里不考虑isSendRecv分支
    // 后续如需适配, 参考A3 opretry_base.cc中的OpRetryBase::CheckOpName

    const char* tag1 = ReinterpretAs<const char*>(opId1.tag);
    const char* tag2 = ReinterpretAs<const char*>(opId2.tag);
    const u32 index1 = opId1.index;
    const u32 index2 = opId2.index;
    const bool isEqual = (strcmp(tag1, tag2) == 0) && (index1 == index2);
    CHK_PRT_RET(
        !isEqual,
        HCCL_ERROR(
            "[Host][OpRetry][Server][%s] hccl aicpu can not retry, opName is inconsistent: "
            "rank[%u], tag1[%s] index1[%u] IpInfo1[%s], rank[%u], tag2[%s] index2[%u] IpInfo2[%s]",
            __func__, retryInfo1.rankId, tag1, index1, retryInfo1.dfxIpInfo, retryInfo2.rankId, tag2, index2,
            retryInfo2.dfxIpInfo),
        HCCL_E_OPRETRY_FAIL);

    return HCCL_SUCCESS;
}

HcclResult OpRetryBase::CheckMaxRetryCnt(const AgentRetryInfo& retryInfo, u32 retryMaxCnt)
{
    const u32 retryCount = retryInfo.opInfo.kfcRetryInfo.retryCount;
    if (retryCount >= retryMaxCnt) {
        HCCL_ERROR(
            "[Host][OpRetry][Server][%s] hccl aicpu can not retry, "
            "the retryCnt[%u] of rank[%u] with IpInfo[%s] exceeds the MaxCnt[%u]",
            __func__, retryCount, retryInfo.rankId, retryInfo.dfxIpInfo, retryMaxCnt);
        return HCCL_E_PARA;
    }

    return HCCL_SUCCESS;
}

HcclResult OpRetryBase::CheckLinkStates(const AgentRetryInfo& retryInfo)
{
    if (!retryInfo.linkState) {
        HCCL_ERROR(
            "[Host][OpRetry][Server][%s] hccl aicpu can not retry, "
            "the linkState[%u] of rank[%u] with IpInfo[%s] should be %u",
            __func__, static_cast<u32>(retryInfo.linkState), retryInfo.rankId, retryInfo.dfxIpInfo,
            static_cast<u32>(true));
        return HCCL_E_PARA;
    }
    return HCCL_SUCCESS;
}

/* host-device 交互 */
HcclResult OpRetryBase::GetRetryInfo(RetryContext* retryCtx, AgentRetryInfo& retryInfo)
{
    CHK_PTR_NULL(retryCtx);

    retryInfo.rankId = retryCtx->GetRankId();
    retryInfo.retryState = retryCtx->GetRetryState();
    CHK_RET(GetOpExecInfo(retryCtx->GetD2hPtr(), retryInfo.opInfo));

    // 打印debug日志
    const hcomm::OpRetryKfcExecStatus& opInfo = retryInfo.opInfo;
    const HcclOpIdentifier& opId = opInfo.kfcRetryInfo.opId;
    HCCL_DEBUG(
        "[Host][OpRetry][Agent][%s] rankId[%u], retryState[%d], linkState[%d], tag[%s], index[%u], "
        "srcRank[%u], dstRank[%u], isSendRecv[%d], kfcStatus[%s], "
        "kfcError[%s], retryCount[%u], streamId[%u]",
        __func__, retryInfo.rankId, retryInfo.retryState, retryInfo.linkState, ReinterpretAs<const char*>(opId.tag),
        opId.index, opId.srcRank, opId.dstRank, opId.isSendRecv, GetReadableOpRetryKfcStatus(opInfo.kfcStatus),
        GetReadableOpRetryKfcErrType(opInfo.kfcError), opInfo.kfcRetryInfo.retryCount, opId.streamId);

    return HCCL_SUCCESS;
}

HcclResult OpRetryBase::GetOpExecInfo(std::shared_ptr<hccl::HDCommunicate> hdcPtr, hcomm::OpRetryKfcExecStatus& opInfo)
{
    CHK_SMART_PTR_NULL(hdcPtr);
    CHK_RET(hdcPtr->Get(0, sizeof(hcomm::OpRetryKfcExecStatus), ReinterpretAs<uint8_t*>(&opInfo)));

    const HcclOpIdentifier& opId = opInfo.kfcRetryInfo.opId;
    HCCL_DEBUG(
        "[Host][OpRetry][Agent][%s] tag[%s], index[%u], srcRank[%u], dstRank[%u], isSendRecv[%d], "
        "kfcStatus[%s], kfcError[%s], retryCount[%u]",
        __func__, ReinterpretAs<const char*>(opId.tag), opId.index, opId.srcRank, opId.dstRank, opId.isSendRecv,
        GetReadableOpRetryKfcStatus(opInfo.kfcStatus), GetReadableOpRetryKfcErrType(opInfo.kfcError),
        opInfo.kfcRetryInfo.retryCount);

    return HCCL_SUCCESS;
}

// 用于重执行失败或者主动借轨
HcclResult OpRetryBase::SetOpExecCmd(std::shared_ptr<hccl::HDCommunicate> hdcPtr, hcomm::OpRetryKfcCommand opCmd)
{
    HCCL_RUN_INFO(
        "[Host][OpRetry][Agent][%s] set OpRetryKfcCommand[%s]", __func__, GetReadableOpRetryKfcCommand(opCmd));
    CHK_SMART_PTR_NULL(hdcPtr);
    CHK_RET(hdcPtr->Put(0, sizeof(hcomm::OpRetryKfcCommand), ReinterpretAs<uint8_t*>(&opCmd)));
    return HCCL_SUCCESS;
}

// Resume阶段将aicpu host channels序列化后的HcclChannelUrmaRes地址写入重执行H2D通道对应位置
HcclResult OpRetryBase::SetChannelUrmaResAddr(std::shared_ptr<hccl::HDCommunicate> hdcPtr, void* channelUrmaResAddr)
{
    HCCL_RUN_INFO(
        "[Host][OpRetry][Agent][%s] set channelUrmaResAddr[0x%016llx]", __func__,
        ReinterpretAs<uint64_t>(channelUrmaResAddr));
    CHK_SMART_PTR_NULL(hdcPtr);
    CHK_PTR_NULL(channelUrmaResAddr);

    // 注意: HDCommunicate::Put 按 length 字节原样转发 value 指向的内存内容,
    //       因此必须把 channelUrmaResAddr 这个 64 位 HBM 地址值本身作为缓冲区内容写入,
    //       取出地址值到 uint64_t 局部变量再取地址, 避免依赖入参类型/size 隐式合约
    // 注意: 序列化过程中的ReinterpretAs无法避免
    uint64_t channelUrmaResAddrVal = ReinterpretAs<uint64_t>(channelUrmaResAddr);
    CHK_RET(hdcPtr->Put(
        sizeof(hcomm::OpRetryKfcCommand), sizeof(uint64_t), ReinterpretAs<uint8_t*>(&channelUrmaResAddrVal)));
    return HCCL_SUCCESS;
}

// Host侧统一释放resume transport阶段创建的AicpuChannelPackDeviceMem (即aicpu channels resume相关的DeviceMem)
HcclResult OpRetryBase::ReleaseChannelsDeviceMem(RetryContext* retryCtx)
{
    CHK_PTR_NULL(retryCtx);
    AicpuChannelPackDeviceMem* channelDeviceMem = retryCtx->GetChannelsDeviceMemPtrValue();
    if (channelDeviceMem != nullptr) {
        HCCL_RUN_INFO(
            "[Host][OpRetry][Agent][%s] release AicpuChannelPackDeviceMem[0x%016llx] "
            "channelParamMem[0x%016llx] channelListMem[0x%016llx] channelSizeMem[0x%016llx] packDataMem[0x%016llx] "
            "piCiAddrListDev[0x%016llx]",
            __func__, ReinterpretAs<uint64_t>(channelDeviceMem),
            ReinterpretAs<uint64_t>(channelDeviceMem->channelParamMem.ptr()),
            ReinterpretAs<uint64_t>(channelDeviceMem->channelListMem.ptr()),
            ReinterpretAs<uint64_t>(channelDeviceMem->channelSizeMem.ptr()),
            ReinterpretAs<uint64_t>(channelDeviceMem->packDataMem.ptr()),
            ReinterpretAs<uint64_t>(channelDeviceMem->piCiAddrListDev.ptr()));
        retryCtx->ResetChannelsDeviceMemPtr();
    }
    return HCCL_SUCCESS;
}

// 用于重执行正常流程
HcclResult OpRetryBase::SetOpExecCmdWithOpId(
    std::shared_ptr<hccl::HDCommunicate> hdcPtr, hcomm::OpRetryKfcCommand opCmd, HcclOpIdentifier& opId)
{
    HCCL_RUN_INFO(
        "[Host][OpRetry][Agent][%s] set OpRetryKfcCommand[%s]", __func__, GetReadableOpRetryKfcCommand(opCmd));
    CHK_SMART_PTR_NULL(hdcPtr);

    HCCL_RUN_INFO(
        "[Host][OpRetry][Agent][%s] tag[%s], index[%u], "
        "srcRank[%u], dstRank[%u], isSendRecv[%d], streamId[%u]",
        __func__, ReinterpretAs<const char*>(opId.tag), opId.index, opId.srcRank, opId.dstRank, opId.isSendRecv,
        opId.streamId);

    // 发送OpRetryKfcCommand命令到hdc buffer中
    CHK_RET(hdcPtr->Put(0, sizeof(hcomm::OpRetryKfcCommand), ReinterpretAs<uint8_t*>(&opCmd)));

    // 注意: A5算子重执行暂不支持BSR, 因此重执行HDC通道只存放OpRetryKfcCommand, 不包含KfcExecControl中其他字段
    // (例如HcclOpIdentifier) 因此这里无需计算targetOp偏移并发送HcclOpIdentifier;
    // -> 后续如需适配, 参考A3 opretry_base.cc中的OpRetryBase::SetOpExecCmdWithOpId

    return HCCL_SUCCESS;
}

HcclResult OpRetryBase::ClearThreadWithOpId(
    RetryContext* retryCtx, HcclRtStreamClearStep clearStep, HcclOpIdentifier& opId, HcclOpIdentifier& curOpId)
{
    HCCL_INFO("[Host][OpRetry][Agent][%s] start", __func__);
    auto opThreadPtr = retryCtx->GetOpRetryThreadResPtr();
    CHK_SMART_PTR_NULL(opThreadPtr);
    std::vector<std::shared_ptr<hccl::Thread>> threads;
    EXCEPTION_CATCH((opThreadPtr->GetSnapshot(threads)), return HCCL_E_PTR);
    if (threads.empty()) {
        // CPU thread已在UpdateThreadRes过滤；通信域可能全部由HostDPU CPU threads组成，此时没有AICPU流需要清理。
        HCCL_WARNING(
            "[Host][OpRetry][Agent][%s] no AICPU threads to clear, communication domain may consist entirely "
            "of CPU threads, skip stream stop/clear",
            __func__);
        return HCCL_SUCCESS;
    }

    // 记录本次清流阶段和需要遍历的Thread数量
    HCCL_RUN_INFO(
        "[Host][OpRetry][Agent][%s] clearStep:%u, threadCnt:%zu, curOpId.isSendRecv:%d, curOpId.streamId:%u", __func__,
        static_cast<u32>(clearStep), threads.size(), curOpId.isSendRecv, curOpId.streamId);

    // 注意: 虽然当前暂不支持send/recv算子重执行, 但这里的清理逻辑不变, 因此保留send/recv的对应实现
    // 注意: 由于A5 hccl/hcomm解耦, 更新OpRetryThreadRes时无法获取算子tag信息,
    //     因此这里直接遍历通信域初始化时传入的所有threads即可;
    //     后续如需适配, 参考A3 opretry_base.cc中的OpRetryBase::ClearStreamWithOpId
    if (curOpId.isSendRecv && curOpId.streamId != ~0u) { // Send/Recv只清理与当前算子streamId匹配的Thread
        // 校验send/recv tag/index
        if (std::string(ReinterpretAs<const char*>(curOpId.tag)) != std::string(ReinterpretAs<const char*>(opId.tag))
            || curOpId.index != opId.index) {
            HCCL_ERROR(
                "[Host][OpRetry][Agent][%s] clearStep tag is inconsistent, "
                "curtag[%s],cmdtag[%s], curindex[%u], cmdindex[%u]",
                __func__, curOpId.tag, opId.tag, curOpId.index, opId.index);
            return HCCL_E_PARA;
        }

        for (const auto& thread : threads) {
            // 获取hccl::Stream
            CHK_SMART_PTR_NULL(thread);
            hccl::Stream* stream = thread->GetStream();
            CHK_PTR_NULL(stream);

            // 当前Thread不属于目标Stream，继续检查下一个Thread
            if (static_cast<u32>(stream->id()) != curOpId.streamId) {
                continue;
            }

            // 记录最终匹配的 Stream ID
            HCCL_RUN_INFO("[Host][OpRetry][Agent][%s] streamId:%u for send/recv", __func__, curOpId.streamId);

            // 获取HcclRtStream = aclrtStream = void*
            void* streamPtr = stream->ptr();
            CHK_PTR_NULL(streamPtr);

            // 根据 clearStep 执行 RT_STREAM_STOP 或 RT_STREAM_CLEAR
            HcclResult ret = StreamClear(retryCtx->GetGroup(), static_cast<u32>(stream->id()), streamPtr, clearStep);
            CHK_PRT_RET(
                ret != HCCL_SUCCESS,
                HCCL_ERROR(
                    "[Host][OpRetry][Agent][%s] rtStream clear failed, stm:%p, step:%u, ret[%d].", __func__, streamPtr,
                    static_cast<u32>(clearStep), ret),
                HCCL_E_RUNTIME);
        }
    } else { // 集合通信无需按streamId筛选，遍历所有Thread
        for (const auto& thread : threads) {
            CHK_SMART_PTR_NULL(thread);

            // 获取HcclRtStream = aclrtStream = void*
            hccl::Stream* stream = thread->GetStream();
            CHK_PTR_NULL(stream);
            void* streamPtr = stream->ptr();
            CHK_PTR_NULL(streamPtr);

            // 集合通信无需按streamId筛选，记录Thread和Stream信息
            HCCL_RUN_INFO("[Host][OpRetry][Agent][%s] streamId[%d]", __func__, stream->id());

            // 根据 clearStep 执行 RT_STREAM_STOP 或 RT_STREAM_CLEAR
            HcclResult ret = StreamClear(retryCtx->GetGroup(), static_cast<u32>(stream->id()), streamPtr, clearStep);
            CHK_PRT_RET(
                ret != HCCL_SUCCESS,
                HCCL_ERROR(
                    "[Host][OpRetry][Agent][%s] rtStream clear failed, stm:%p, step:%u, ret[%d].", __func__, streamPtr,
                    static_cast<u32>(clearStep), ret),
                HCCL_E_RUNTIME);
        }
    }

    return HCCL_SUCCESS;
}

// 重置notify
HcclResult OpRetryBase::ResetNotify(RetryContext* retryCtx)
{
    // 注意: A5 notify资源当前分为三个部分
    // (1) 通过NotifyManager提供的HcclNotifyAlloc接口申请独立notify资源 (暂未使用, 不考虑)
    // (2) 跟随thread创建时, 通过Thread::SupplementNotify接口申请绑定流的notify资源 (遍历通信域aicpu main/slave threads)
    // (3) 跟随channel创建时, 通过各channel内类似BuildNotify接口申请绑定channel的notify资源
    // (应该由Channel::Clean/Resume负责)

    // 注意: 这里只清理绑定流的notify资源, 可以直接遍历当前通信域的aicpu main/slave streams即可, 无需传入callback

    // 注意: 绑定aicpu main/slave streams的notify资源只会在算子展开/ns快恢/通信域销毁时, 与重执行并行访问
    // (1) 算子展开对应的aicpu kfc kernel已经被停止, 只有当收到CAN_RETRY重执行命令才会清流, 当前重置notify为前序阶段,
    // 无冲突; (2) ns快恢开始前, 会确保host agent/server重执行状态机进入WaitResume状态, 不会冲突; (3)
    // 通信域销毁暂无与重执行的交互, 但框架侧正常会等待通信域算子都执行完毕后再销毁通信域, 因此理论上也不会冲突;

    CHK_PTR_NULL(retryCtx);
    std::shared_ptr<OpRetryThreadRes> opThreadPtr = retryCtx->GetOpRetryThreadResPtr();
    CHK_SMART_PTR_NULL(opThreadPtr);
    std::vector<std::shared_ptr<hccl::Thread>> threads;
    EXCEPTION_CATCH((opThreadPtr->GetSnapshot(threads)), return HCCL_E_PTR);
    if (threads.empty()) {
        // 全CPU thread通信域没有可重置的AICPU thread notify，禁止对HostDPU CPU thread执行notify reset。
        HCCL_WARNING(
            "[Host][OpRetry][Agent][%s] no AICPU threads to reset notify, communication domain may consist "
            "entirely of CPU threads",
            __func__);
        return HCCL_SUCCESS;
    }

    u32 resetNotifyNum = 0;
    for (const auto& thread : threads) {
        CHK_SMART_PTR_NULL(thread);

        // 每个Thread内部维护自己的Notify集合
        const u32 notifyNum = thread->GetNotifyNum();
        for (u32 notifyIndex = 0; notifyIndex < notifyNum; ++notifyIndex) {
            // 获取notify指针
            hccl::LocalNotify* notify = thread->GetNotify(notifyIndex);
            CHK_PTR_NULL(notify);

            // ptr()取得runtime Notify句柄 (HcclRtNotify = aclrtNotify = void*)
            CHK_RET(hrtNotifyReset(notify->ptr()));
            ++resetNotifyNum;
        }
    }
    HCCL_RUN_INFO(
        "[Host][OpRetry][Agent][%s] success, threadCnt[%zu], notifyCnt[%u]", __func__, threads.size(), resetNotifyNum);
    return HCCL_SUCCESS;
}

// StopTransport阶段清理aicpu host channels
HcclResult OpRetryBase::SetChannelStatusForStop(RetryContext* retryCtx)
{
    // retryCtx保存当前Agent所属通信域的重执行资源和回调
    CHK_PTR_NULL(retryCtx);

    // 取得当前通信域的Host ChannelHandle列表
    std::shared_ptr<OpRetryChannelRes> hostChannelResPtr = retryCtx->GetOpRetryHostChannelResPtr();
    CHK_SMART_PTR_NULL(hostChannelResPtr);
    std::vector<ChannelHandle> hostChannels;
    EXCEPTION_CATCH((hostChannelResPtr->GetSnapshot(hostChannels)), return HCCL_E_PTR);

    // 取得进入CollComm::SetChannelStatus()的回调
    const auto& setChannelStatusCallback = retryCtx->GetSetChannelStatusCallback();
    CHK_PTR_NULL(setChannelStatusCallback);

    // 将全部Host ChannelHandle交给CollComm
    // 最终由ChannelProcess::ChannelClean()逐个调用Channel::Clean()
    CHK_RET(setChannelStatusCallback(hostChannels, true));
    HCCL_RUN_INFO("[Host][OpRetry][Agent][%s] success, channelCnt[%zu]", __func__, hostChannels.size());
    return HCCL_SUCCESS;
}

// ResumeTransport阶段恢复aicpu host channels，并将channel参数序列化到DeviceMem;
// AICPU WaitRetry阶段收到CAN_RETRY命令时会反序列化DeviceMem恢复aicpu device channels
HcclResult OpRetryBase::SetChannelStatusForResume(RetryContext* retryCtx)
{
    // retryCtx保存当前Agent所属通信域的重执行资源和回调
    CHK_PTR_NULL(retryCtx);

    // 取得当前通信域的Host ChannelHandle列表
    std::shared_ptr<OpRetryChannelRes> hostChannelResPtr = retryCtx->GetOpRetryHostChannelResPtr();
    CHK_SMART_PTR_NULL(hostChannelResPtr);
    std::vector<ChannelHandle> hostChannels;
    EXCEPTION_CATCH((hostChannelResPtr->GetSnapshot(hostChannels)), return HCCL_E_PTR);

    // 取得当前通信域的Device ChannelHandle列表, 用于aicpu定位对应device channels进行反序列化恢复
    std::shared_ptr<OpRetryChannelRes> deviceChannelResPtr = retryCtx->GetOpRetryDeviceChannelResPtr();
    CHK_SMART_PTR_NULL(deviceChannelResPtr);
    std::vector<ChannelHandle> deviceChannels;
    EXCEPTION_CATCH((deviceChannelResPtr->GetSnapshot(deviceChannels)), return HCCL_E_PTR);

    // 注意: 只有AICPU对应的channels才会保存到ChannelRes中, 因此host和device channels数量一定相同
    CHK_PRT_RET(
        hostChannels.size() != deviceChannels.size(),
        HCCL_ERROR(
            "[Host][OpRetry][Agent][%s] channel counts mismatch, hostCnt[%zu], deviceCnt[%zu]", __func__,
            hostChannels.size(), deviceChannels.size()),
        HCCL_E_PARA);

    // 当前通信域没有保存Channel时，无需恢复和同步Channel参数
    if (hostChannels.empty()) {
        CHK_RET(ReleaseChannelsDeviceMem(retryCtx));
        HCCL_INFO("[Host][OpRetry][Agent][%s] host channel list is empty, no need to resume", __func__);
        return HCCL_SUCCESS;
    }

    // 通过回调, 逐个恢复aicpu host channels
    // 具体调用CollComm::SetChannelStatus -> ChannelProcess::ChannelResume -> Channel::Resume
    const auto& setChannelStatusCallback = retryCtx->GetSetChannelStatusCallback();
    CHK_PTR_NULL(setChannelStatusCallback);
    CHK_RET(setChannelStatusCallback(hostChannels, false));

    // 清理上一次Resume遗留的AicpuChannelPackDeviceMem (if any)，避免重复Resume时泄漏
    CHK_RET(ReleaseChannelsDeviceMem(retryCtx));

    // 创建新的AicpuChannelPackDeviceMem
    std::unique_ptr<AicpuChannelPackDeviceMem> channelDeviceMem;
    EXCEPTION_CATCH((channelDeviceMem = std::make_unique<AicpuChannelPackDeviceMem>()), return HCCL_E_PTR);
    CHK_SMART_PTR_NULL(channelDeviceMem);

    // 存储恢复后的aicpu host channels序列化结果
    // 注意: 调用时已确保AicpuChannelPackDeviceMem中的DeviceMem为null ptr, 等待ChannelProcess内部分配;
    //     如果分配失败, 局部对象channelDeviceMem销毁时会释放DeviceMem;
    //     如果分配成功, 正常重执行到达RetryEnd时调用ReleaseChannelsDeviceMem释放;
    //     FAIL状态不立即释放, 而是保留到下一次ResumeTransport重新Pack前, 由本函数统一释放;
    //     不再重执行时, 也会在RetryContext析构时兜底释放DeviceMem, 但析构前须确保AICPU已停止访问.
    // 注意: 调用时已确保hostChannels.size == deviceChannels.size != 0.
    HcclResult ret = hcomm::ChannelProcess::PackAicpuChannelsToDeviceMem(
        deviceChannels.data(), hostChannels.data(), static_cast<uint32_t>(hostChannels.size()), retryCtx->GetGroup(),
        *channelDeviceMem);
    if (UNLIKELY(ret != HCCL_SUCCESS)) {
        HCCL_ERROR("[Host][OpRetry][Agent][%s] fail to pack aicpu host channels, ret[%u]", __func__, ret);
        return ret;
    }

    // 更新retryCtx中维护的AicpuChannelPackDeviceMem
    // 注意: SetChannelsDeviceMemPtr中AicpuChannelPackDeviceMem使用右值拷贝, 保证DeviceMem的owner正确转移
    CHK_RET(retryCtx->SetChannelsDeviceMemPtr(channelDeviceMem));

    // 校验retryCtx中维护的AicpuChannelPackDeviceMem非空
    AicpuChannelPackDeviceMem* savedChannelDeviceMemPtr = retryCtx->GetChannelsDeviceMemPtrValue();
    CHK_PTR_NULL(savedChannelDeviceMemPtr);

    // H2D只写入HcclChannelUrmaRes所在DeviceMem的地址,
    //     AICPU WaitRetry状态收到CAN_RETRY命令后会使用该地址反序列化恢复device channels
    // 注意: HcclChannelUrmaRes中存在二级指针指向其他相关的DeviceMem
    ret = SetChannelUrmaResAddr(retryCtx->GetH2dPtr(), savedChannelDeviceMemPtr->channelParamMem.ptr());
    if (ret != HCCL_SUCCESS) {
        HCCL_ERROR("[Host][OpRetry][Agent][%s] fail to write ChannelUrmaResAddr to H2D, ret[%u]", __func__, ret);
        CHK_RET(ReleaseChannelsDeviceMem(retryCtx));
        return ret;
    }

    HCCL_RUN_INFO(
        "[Host][OpRetry][Agent][%s] success, channelCnt[%zu], AicpuChannelPackDeviceMem[0x%016llx] "
        "channelParamMem[0x%016llx] channelListMem[0x%016llx] channelSizeMem[0x%016llx] packDataMem[0x%016llx] "
        "piCiAddrListDev[0x%016llx]",
        __func__, hostChannels.size(), ReinterpretAs<uint64_t>(savedChannelDeviceMemPtr),
        ReinterpretAs<uint64_t>(savedChannelDeviceMemPtr->channelParamMem.ptr()),
        ReinterpretAs<uint64_t>(savedChannelDeviceMemPtr->channelListMem.ptr()),
        ReinterpretAs<uint64_t>(savedChannelDeviceMemPtr->channelSizeMem.ptr()),
        ReinterpretAs<uint64_t>(savedChannelDeviceMemPtr->packDataMem.ptr()),
        ReinterpretAs<uint64_t>(savedChannelDeviceMemPtr->piCiAddrListDev.ptr()));
    return HCCL_SUCCESS;
}

HcclResult
OpRetryBase::GetLinkPortStatus(RetryContext* retryCtx, LinkPortStatus& linkPortStatus, bool isGetGroupAllRemoteRank)
{
    // 注意: A5算子重执行暂不支持跨超借轨, 因此无需获取主备网口的LinkPortStatus, 这里只保留部分日志打印
    // 后续如需适配, 参考A3 opretry_base.cc OpRetryBase::GetLinkPortStatus,
    //     以及opretry_agent.cc中对GetLinkPortStatus的函数调用
    //     (isGetGroupAllRemoteRank在WaitResume状态主动借轨时设为true)

    HCCL_RUN_INFO(
        "[Host][OpRetry][Agent][%s] skip link port status retrieval, "
        "rankId[%u], group[%s], cmd[%u], isGetGroupAllRemoteRank[%d]",
        __func__, retryCtx->GetRankId(), retryCtx->GetGroup().c_str(), linkPortStatus.cmd, isGetGroupAllRemoteRank);

    return HCCL_SUCCESS;
}

HcclResult OpRetryBase::Send(
    RetryContext* retryCtx, std::shared_ptr<Hccl::Socket> socket, void* data, u64 size, s32 linkTimeout,
    const std::string& role)
{
    HCCL_DEBUG("[Host][OpRetry][%s][%s]start, para: data[%p], size[%llu Byte]", role.c_str(), __func__, data, size);
    const std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();

    // 超时配置
    const u32 timeoutValue
        = std::max(static_cast<u32>(linkTimeout), OP_RETRY_SEND_RECV_TIMEOUT) + OP_RETRY_WAIT_AICPU_TIMEOUT;
    const std::chrono::seconds timeout = std::chrono::seconds(timeoutValue);

    u64 restSize = size; // 待发送数据长度
    while (restSize > 0) {
        // 如果禁用send/recv (即销毁通信域时注销重执行状态机), 直接跳过Send避免阻塞
        CHK_PRT_RET(
            !retryCtx->IsEnableSendRecv(),
            HCCL_DEBUG(
                "[Host][OpRetry][%s][%s] Exit send, EnableSendRecv[%d].", role.c_str(), __func__,
                retryCtx->IsEnableSendRecv()),
            HCCL_SUCCESS);

        u64 sendDis = size - restSize;
        void* dataPtr = ReinterpretAs<void*>(ReinterpretAs<uintptr_t>(data) + sendDis);
        /* 获取当前时间，如果耗时超过timeout，则返回错误 */
        const auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now() - start);
        CHK_PRT_RET(
            elapsed > timeout,
            HCCL_ERROR(
                "[Host][OpRetry][%s][%s] Send fail, Wait timeout for sockets send, dataPtr[%p], restSize[%llu Byte]",
                role.c_str(), __func__, dataPtr, restSize),
            HCCL_E_TIMEOUT);

        u64 compSize = 0; // 本次发送数据长度

        HcclResult ret = socket->ISend(dataPtr, restSize, compSize);
        CHK_PRT_RET(
            ret != HCCL_SUCCESS && ret != HCCL_E_AGAIN,
            HCCL_ERROR(
                "[Host][OpRetry][%s][%s] Send fail, dataPtr[%p], restSize[%llu Byte], compSize[%llu]", role.c_str(),
                __func__, dataPtr, restSize, compSize),
            ret);

        if (restSize == compSize) { // 数据发送完成
            HCCL_DEBUG("[Host][OpRetry][%s] send end", __func__);
            return HCCL_SUCCESS;
        } else if (restSize < compSize) {
            HCCL_ERROR(
                "[Host][OpRetry][%s][%s] Send fail, restSize[%llu Byte], compSize[%llu Byte]", role.c_str(), __func__,
                restSize, compSize);
            return HCCL_E_TCP_TRANSFER; // 数据长度异常
        } else if (compSize == 0) {     // restSize > compSize, 且对端未读
            HCCL_DEBUG(
                "[Host][OpRetry][%s][%s] send nothing, restSize[%llu Byte], totalSize[%llu Byte]", role.c_str(),
                __func__, restSize, size);
            SaluSleep(OP_RETRY_SEND_RECV_INTERVAL); // 唤醒后继续发送
        }

        // 注意: 如果restSize > compSize但compSize > 0, 说明对端仍存活, 继续发送
        restSize -= compSize;
    }
    return HCCL_SUCCESS;
}

HcclResult OpRetryBase::Recv(
    RetryContext* retryCtx, std::shared_ptr<Hccl::Socket> socket, void* data, u64 totalSize, s32 linkTimeout,
    const std::string& role)
{
    const std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
    const u32 timeoutValue
        = std::max(static_cast<u32>(linkTimeout), OP_RETRY_SEND_RECV_TIMEOUT) + OP_RETRY_WAIT_AICPU_TIMEOUT;
    const std::chrono::seconds timeout = std::chrono::seconds(timeoutValue);

    u64 recvSize = 0;
    while (true) {
        // 如果禁用send/recv (即销毁通信域时注销重执行状态机), 直接跳过Recv避免阻塞
        CHK_PRT_RET(
            !retryCtx->IsEnableSendRecv(),
            HCCL_DEBUG(
                "[Host][OpRetry][%s][%s] Exit recv, EnableSendRecv[%d].", role.c_str(), __func__,
                retryCtx->IsEnableSendRecv()),
            HCCL_SUCCESS);

        // 超时判断
        const auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now() - start);
        CHK_PRT_RET(
            elapsed >= timeout,
            HCCL_ERROR(
                "[Host][OpRetry][%s][%s] timeout, data[%p], recvSize[%llu Byte], totalSize[%llu Byte], timeout[%u s]",
                role.c_str(), __func__, data, recvSize, totalSize, timeoutValue),
            HCCL_E_TIMEOUT);

        const u64 restSize = totalSize - recvSize; // 待接收长度
        void* recvPtr = ReinterpretAs<u8*>(data) + recvSize;
        u64 compSize = 0; // 本次接收到的长度

        // 暂时没有数据会返回HCCL_E_AGAIN,这里放过，留给recvSize来判断
        HcclResult ret = socket->IRecv(recvPtr, restSize, compSize);
        CHK_PRT_RET(
            ret != HCCL_SUCCESS && ret != HCCL_E_AGAIN,
            HCCL_ERROR("[Host][OpRetry][%s][%s] IRecv fail, ret[%d]", role.c_str(), __func__, ret), ret);

        if (compSize > restSize) {
            HCCL_ERROR(
                "[Host][OpRetry][%s][%s] Recv fail, restSize[%llu Byte], compSize[%llu Byte]", role.c_str(), __func__,
                restSize, compSize);
            return HCCL_E_TCP_TRANSFER; // 数据长度异常
        }

        recvSize += compSize;
        if (recvSize == 0) {               // 未收到数据
            return HCCL_E_AGAIN;           // 依赖外部调用方 (agent/server状态机轮询/重试)
        } else if (recvSize < totalSize) { // 数据未接收完, 继续等待该对端
            HCCL_DEBUG(
                "[Host][OpRetry][%s][%s] frame incomplete, recvSize[%llu Byte], totalSize[%llu Byte]", role.c_str(),
                __func__, recvSize, totalSize);
            SaluSleep(OP_RETRY_SEND_RECV_INTERVAL);
            continue;
        } else { // 数据接收完成
            return HCCL_SUCCESS;
        }
    }

    return HCCL_SUCCESS;
}

bool OpRetryBase::IsSendRecvSkipped(RetryContext* retryCtx, HcclResult ret, const char* func) const
{
    // ret非HCCL_SUCCESS时交回调用方原有的错误/HCCL_E_AGAIN分支, 不吞错误码
    if (UNLIKELY(ret == HCCL_SUCCESS && !retryCtx->IsEnableSendRecv())) {
        // 注意: 仅UnRegisterOpRetryMachine/DeInit会把enableSendRecv置false, 且置位前已先置
        //      startExec_/initialized_为false; 外部调用点获取返回值true并返回HCCL_SUCCESS后,
        //      RetryStateMonitor的while(initialized_ && startExec)会退出循环并结束线程, 不会卡住join
        HCCL_RUN_INFO(
            "[Host][OpRetry][%s][%s] send/recv disabled, skip current state process, state[%s]",
            retryCtx->GetOpRetryMachineType(), func, retryCtx->GetReadableCtxState());
        return true;
    }
    return false;
}

} // namespace hcomm
