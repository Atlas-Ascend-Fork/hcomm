/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "op_retry_manager.h"

#include "op_retry_agent.h"
#include "op_retry_server.h"
#include "adapter_rts_common.h"

namespace hcomm {
HcclResult OpRetryManager::Init()
{
    CHK_PRT_RET(
        initialized_.load(),
        HCCL_WARNING("[Host][OpRetry][Manager][%s] OpRetryManager has already initialized", __func__), HCCL_SUCCESS);
    initialized_.store(true);
    HCCL_INFO("[Host][OpRetry][Manager][%s] Init success", __func__);
    return HCCL_SUCCESS;
}

HcclResult OpRetryManager::RegisterOpRetryMachine(
    OpRetryAgentParam& agentParam, bool isRoot, std::map<u32, std::shared_ptr<Hccl::Socket>>& serverConnections)
{
    // 校验入参
    CHK_SMART_PTR_NULL(agentParam.h2dPtr);
    CHK_SMART_PTR_NULL(agentParam.d2hPtr);
    CHK_SMART_PTR_NULL(agentParam.opRetryThreadResPtr);
    CHK_SMART_PTR_NULL(agentParam.opRetryHostChannelResPtr);
    CHK_SMART_PTR_NULL(agentParam.opRetryDeviceChannelResPtr);
    CHK_PRT_RET(
        agentParam.group.empty(), HCCL_ERROR("[Host][OpRetry][Manager][%s] params invalid, group is empty", __func__),
        HCCL_E_PARA);

    // 注意: rankTable场景下缺少rootInfo, 无法创建host-agent sockets, 因此暂不支持A5算子重执行,
    // 也无需ServerInfo用于socket建链 后续如需适配，参考A3 opretry_manager.cc中的OpRetryManager::RegisterOpRetryMachine
    // + OpRetryConnectionPub
    if (UNLIKELY(agentParam.agentConnection == nullptr || (isRoot && serverConnections.empty()))) {
        HCCL_ERROR(
            "[Host][OpRetry][Manager][%s] agentParam.agentConnection=null[%d] or "
            "serverConnections.empty[%d] -> fail to register op retry machine",
            __func__, agentParam.agentConnection == nullptr, serverConnections.empty());
        return HCCL_E_PARA;
    }

    // 初始化
    if (!initialized_.load()) {
        CHK_RET(Init());
        linkTimeout_ = agentParam.agentInfo.linkTimeout;
    }

    // 注册agent状态机
    CHK_RET(RegisterAgentRetryMachine(agentParam));

    // 注册server状态机, 失败需回滚agent状态机
    if (isRoot) {
        HcclResult ret = RegisterServerRetryMachine(agentParam.group, serverConnections, agentParam.agentInfo);
        if (ret != HCCL_SUCCESS) {
            // 注意: server状态机尚未注册, 不存在agent-server交互, 无需禁用send/recv
            auto agentIt = agentOpRetry_.find(agentParam.group);
            if (agentIt != agentOpRetry_.end()) {
                agentIt->second.startExec.store(false);
                if (agentIt->second.thread != nullptr && agentIt->second.thread->joinable()) {
                    agentIt->second.thread->join();
                }
                agentOpRetry_.erase(agentIt);
            }
            return ret;
        }
    }
    HCCL_RUN_INFO("[Host][OpRetry][Manager][%s] group[%s] register success", __func__, agentParam.group.c_str());
    return HCCL_SUCCESS;
}

HcclResult OpRetryManager::RegisterAgentRetryMachine(OpRetryAgentParam& agentParam)
{
    std::string& group = agentParam.group;
    if (agentOpRetry_.find(group) != agentOpRetry_.end()) {
        HCCL_RUN_INFO(
            "[Host][OpRetry][Manager][%s] group[%s] has Registered to agentOpRetry, skip", __func__, group.c_str());
        return HCCL_SUCCESS;
    }

    // 构建RetryCtrl
    RetryCtrl retryCtrl;
    std::shared_ptr<OpRetryBase> retryPtr;
    EXCEPTION_CATCH((retryPtr = std::make_shared<OpRetryAgentRunning>()), return HCCL_E_PTR);
    EXCEPTION_CATCH((retryCtrl.retryCtx = std::make_shared<RetryContext>(agentParam, retryPtr)), return HCCL_E_PTR);
    retryCtrl.retryCtx->SetRetryState(RETRY_STATE_AGENT_RUNNING, retryPtr);

    // 获取aclrtContext
    aclrtContext ctx = nullptr;
    CHK_RET(hrtCtxGetCurrent(&ctx));

    // 尝试插入当前通信域对应的RetryCtrl, 并设置startExec标记
    EXCEPTION_CATCH((agentOpRetry_.try_emplace(group)), return HCCL_E_PTR);
    auto& agentRetry = agentOpRetry_[group];
    agentRetry.retryCtx = std::move(retryCtrl.retryCtx);
    agentRetry.startExec.store(true);

    // 尝试启动线程运行RetryStateMonitor, 任意失败需要回滚startExec状态, 并移除当前通信域的RetryCtrl
    EXCEPTION_CATCH(
        (agentRetry.thread.reset(new (std::nothrow) std::thread(
            &OpRetryManager::RetryStateMonitor, this, group, agentRetry.retryCtx, std::ref(agentRetry.startExec),
            ctx))),
        {
            agentRetry.startExec.store(false);
            agentOpRetry_.erase(group);
            return HCCL_E_INTERNAL;
        });
    if (UNLIKELY(agentRetry.thread == nullptr)) {
        agentRetry.startExec.store(false);
        agentOpRetry_.erase(group);
        HCCL_ERROR("[Host][OpRetry][Manager][%s] thread is null.", __func__);
        return HCCL_E_PTR;
    }

    // 注册成功打印日志
    HCCL_RUN_INFO(
        "[Host][OpRetry][Manager][%s] group[%s] rank[%u], register to agentOpRetry success", __func__, group.c_str(),
        agentParam.agentInfo.userRank);
    return HCCL_SUCCESS;
}

HcclResult OpRetryManager::RegisterServerRetryMachine(
    const std::string& group, std::map<u32, std::shared_ptr<Hccl::Socket>>& serverConnections,
    const OpRetryAgentInfo& agentInfo)
{
    if (serverOpRetry_.find(group) != serverOpRetry_.end()) {
        HCCL_RUN_INFO(
            "[Host][OpRetry][Manager][%s] group[%s] has Registered to serverOpRetry_, skip", __func__, group.c_str());
        return HCCL_SUCCESS;
    }
    for (auto it = serverConnections.begin(); it != serverConnections.end(); ++it) {
        CHK_SMART_PTR_NULL(it->second);
    }

    // 构建RetryCtrl
    RetryCtrl retryCtrl;
    std::shared_ptr<OpRetryBase> retryPtr = nullptr;
    EXCEPTION_CATCH((retryPtr = std::make_shared<OpRetryServerRunning>()), return HCCL_E_PTR);
    EXCEPTION_CATCH(
        (retryCtrl.retryCtx = std::make_shared<RetryContext>(serverConnections, retryPtr, agentInfo)),
        return HCCL_E_PTR);
    retryCtrl.retryCtx->SetRetryState(RETRY_STATE_SERVER_RUNNING, retryPtr);

    // 获取aclrtContext
    aclrtContext ctx = nullptr;
    CHK_RET(hrtCtxGetCurrent(&ctx));

    // 尝试插入当前通信域对应的RetryCtrl, 并设置startExec标记
    EXCEPTION_CATCH((serverOpRetry_.try_emplace(group)), return HCCL_E_PTR);
    auto& serverRetry = serverOpRetry_[group];
    serverRetry.retryCtx = std::move(retryCtrl.retryCtx);
    serverRetry.startExec.store(true);

    // 尝试启动线程运行RetryStateMonitor, 任意失败需要回滚startExec状态, 并移除当前通信域的RetryCtrl
    EXCEPTION_CATCH(
        (serverRetry.thread.reset(new (std::nothrow) std::thread(
            &OpRetryManager::RetryStateMonitor, this, group, serverRetry.retryCtx, std::ref(serverRetry.startExec),
            ctx))),
        {
            serverRetry.startExec.store(false);
            serverOpRetry_.erase(group);
            return HCCL_E_PTR;
        });
    if (UNLIKELY(serverRetry.thread == nullptr)) {
        serverRetry.startExec.store(false);
        serverOpRetry_.erase(group);
        HCCL_ERROR("[Host][OpRetry][Manager][%s] thread is null.", __func__);
        return HCCL_E_PTR;
    }

    // 注册成功打印日志
    HCCL_RUN_INFO(
        "[Host][OpRetry][Manager][%s] group[%s] rank[%u], register to serverOpRetry_ success", __func__, group.c_str(),
        agentInfo.userRank);
    return HCCL_SUCCESS;
}

HcclResult OpRetryManager::UnRegisterOpRetryMachine(const std::string& group)
{
    CHK_PRT_RET(
        group.empty(), HCCL_ERROR("[Host][OpRetry][Manager][%s] params invalid, group is empty", __func__),
        HCCL_E_PARA);
    HCCL_RUN_INFO("[Host][OpRetry][Manager][%s] group[%s] unregister start", __func__, group.c_str());
    CHK_PRT_RET(
        !initialized_.load(), HCCL_WARNING("[Host][OpRetry][Manager][%s] OpRetryManager has been destroyed", __func__),
        HCCL_SUCCESS);

    if (agentOpRetry_.find(group) != agentOpRetry_.end()) {
        agentOpRetry_[group].startExec.store(false);
        agentOpRetry_[group].retryCtx->SetEnableSendRecv(false);
        if (agentOpRetry_[group].thread != nullptr && agentOpRetry_[group].thread->joinable()) {
            // 等待agent线程退出, 并打印等待时长
            const auto startTime = std::chrono::steady_clock::now();
            agentOpRetry_[group].thread->join();
            const auto elapsed
                = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - startTime);
            HCCL_RUN_INFO(
                "[Host][OpRetry][Manager][%s] group[%s] agent join elapsed[%lld ms]", __func__, group.c_str(),
                static_cast<long long>(elapsed.count()));
        }
        agentOpRetry_.erase(group);
        HCCL_RUN_INFO(
            "[Host][OpRetry][Manager][%s] group[%s] unregister agentOpRetry success", __func__, group.c_str());
    }

    if (serverOpRetry_.find(group) != serverOpRetry_.end()) {
        serverOpRetry_[group].startExec.store(false);
        serverOpRetry_[group].retryCtx->SetEnableSendRecv(false);
        if (serverOpRetry_[group].thread != nullptr && serverOpRetry_[group].thread->joinable()) {
            // 等待server线程退出, 并打印等待时长
            const auto startTime = std::chrono::steady_clock::now();
            serverOpRetry_[group].thread->join();
            const auto elapsed
                = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - startTime);
            HCCL_RUN_INFO(
                "[Host][OpRetry][Manager][%s] group[%s] server join elapsed[%lld ms]", __func__, group.c_str(),
                static_cast<long long>(elapsed.count()));
        }
        serverOpRetry_.erase(group);
        HCCL_RUN_INFO(
            "[Host][OpRetry][Manager][%s] group[%s] unregister serverOpRetry_ success", __func__, group.c_str());
    }
    HCCL_RUN_INFO("[Host][OpRetry][Manager][%s] group[%s] unregister success", __func__, group.c_str());

    // 注意: rankTable场景下缺少rootInfo, 无法创建host-agent sockets, 因此暂不支持A5算子重执行,
    // 也无需ServerInfo用于socket建链 后续如需适配，参考A3 opretry_manager.cc中的OpRetryConnectionPub::DeInit

    return HCCL_SUCCESS;
}

void OpRetryManager::RetryStateMonitor(
    const std::string& group, std::shared_ptr<RetryContext> retryCtx, const std::atomic<bool>& startExec,
    HcclRtContext rtCtx)
{
    CHK_SMART_PTR_RET_NULL(retryCtx);
    CHK_SMART_PTR_RET_NULL(rtCtx);
    CHK_RET_NULL(hrtCtxSetCurrent(rtCtx));

    // 给当前线程添加名字
    SetThreadName("Hccl_OpRetry");

    HCCL_RUN_INFO(
        "[Host][OpRetry][Manager][%s] %s start, group[%s], rankId[%u], IpInfo[%s]", __func__,
        retryCtx->GetOpRetryMachineType(), group.c_str(), retryCtx->GetRankId(), retryCtx->GetDfxIpInfo());

    HcclResult ret = HCCL_SUCCESS;
    while (initialized_.load() && startExec.load()) {
        // 注意: 如果发生未被重执行状态机内部消化的错误 (aicpu上报的错误, 内部超时, server进约束等),
        // 打印error日志后直接return, 退出重执行状态机
        ret = retryCtx->Request();
        CHK_PRT_RET(
            ret != HCCL_SUCCESS,
            HCCL_ERROR(
                "[Host][OpRetry][Manager][%s] %s exec fail, group[%s]", __func__, retryCtx->GetOpRetryMachineType(),
                group.c_str()), );
    }
    HCCL_RUN_INFO(
        "[Host][OpRetry][Manager][%s] group[%s] %s exit, ret[%d], initialized_[%d], startExec[%d]", __func__,
        retryCtx->GetOpRetryMachineType(), group.c_str(), ret, initialized_.load(), startExec.load());
}

HcclResult OpRetryManager::SetRetryStateToWaitResume(const std::string& group, bool isRoot)
{
    CHK_PRT_RET(linkTimeout_ == 0, HCCL_ERROR("[Host][OpRetry][Manager][%s] linkTimeout_ is 0", __func__), HCCL_E_PARA);
    std::chrono::seconds setTimeout = std::chrono::seconds(linkTimeout_); // 默认120s (见base_config_legacy.h)

    std::chrono::steady_clock::time_point startTime = std::chrono::steady_clock::now();
    if (agentOpRetry_.find(group) != agentOpRetry_.end()) {
        agentOpRetry_[group].retryCtx->SetAgentStateWaitResume(true);
        while (agentOpRetry_[group].retryCtx->GetRetryState() != RETRY_STATE_AGENT_WAIT_RESUME) {
            std::chrono::steady_clock::time_point curTime = std::chrono::steady_clock::now();
            const auto setTime = std::chrono::duration_cast<std::chrono::seconds>(curTime - startTime);
            if (setTime > setTimeout) {
                HCCL_ERROR(
                    "[Host][OpRetry][Manager][%s] group[%s], set agent state to wait resume timeout.", __func__,
                    group.c_str());
                return HCCL_E_TIMEOUT;
            }
            if (agentOpRetry_[group].retryCtx->IsOpRetryQuit()) { // 重执行状态机发生无法内部消化的错误, agent已退出
                break;
            }
            SaluSleep(TIME_MS_TO_US); // 休眠1ms避免忙等占满CPU; 状态机侧轮询间隔为100ms量级, 增加的时延可忽略
        }
    }

    if (isRoot && serverOpRetry_.find(group) != serverOpRetry_.end()) {
        serverOpRetry_[group].retryCtx->SetServerStateWaitResume(true);
        while (serverOpRetry_[group].retryCtx->GetRetryState() != RETRY_STATE_SERVER_WAIT_RESUME) {
            std::chrono::steady_clock::time_point curTime = std::chrono::steady_clock::now();
            const auto setTime = std::chrono::duration_cast<std::chrono::seconds>(curTime - startTime);
            if (setTime > setTimeout) {
                HCCL_ERROR(
                    "[Host][OpRetry][Manager][%s] group[%s], set server state to wait resume timeout.", __func__,
                    group.c_str());
                return HCCL_E_TIMEOUT;
            }
            if (serverOpRetry_[group].retryCtx->IsOpRetryQuit()) { // 重执行状态机发生无法内部消化的错误, server已退出
                break;
            }
            SaluSleep(TIME_MS_TO_US); // 休眠1ms避免忙等占满CPU; 状态机侧轮询间隔为100ms量级, 增加的时延可忽略
        }
    }
    HCCL_RUN_INFO("[Host][OpRetry][Manager][%s] group[%s], set state to wait resume success", __func__, group.c_str());

    return HCCL_SUCCESS;
}

HcclResult OpRetryManager::ExitWaitResumeState(const std::string& group, bool isRoot)
{
    HCCL_RUN_INFO("[Host][OpRetry][Manager][%s] group[%s],  exit wait resume state start", __func__, group.c_str());

    CHK_PRT_RET(linkTimeout_ == 0, HCCL_ERROR("[Host][OpRetry][Manager][%s] linkTimeout_ is 0", __func__), HCCL_E_PARA);
    std::chrono::seconds exitTimeout = std::chrono::seconds(linkTimeout_); // 默认120s (见base_config_legacy.h)

    std::chrono::steady_clock::time_point startTime = std::chrono::steady_clock::now();
    if (isRoot && serverOpRetry_.find(group) != serverOpRetry_.end()) {
        serverOpRetry_[group].retryCtx->SetServerStateWaitResume(false);
    }
    if (agentOpRetry_.find(group) != agentOpRetry_.end()) {
        agentOpRetry_[group].retryCtx->SetAgentStateWaitResume(false);
    }

    while (isRoot && serverOpRetry_.find(group) != serverOpRetry_.end()
           && serverOpRetry_[group].retryCtx->GetRetryState() != RETRY_STATE_SERVER_RUNNING) {
        std::chrono::steady_clock::time_point curTime = std::chrono::steady_clock::now();
        const auto exitTime = std::chrono::duration_cast<std::chrono::seconds>(curTime - startTime);
        if (exitTime > exitTimeout) {
            HCCL_ERROR(
                "[Host][OpRetry][Manager][%s] group[%s], state[%d], server exit wait resume state timeout", __func__,
                group.c_str(), serverOpRetry_[group].retryCtx->GetRetryState());
            return HCCL_E_TIMEOUT;
        }
        if (serverOpRetry_[group].retryCtx->IsOpRetryQuit()) { // 重执行状态机发生无法内部消化的错误, server已退出
            break;
        }
        SaluSleep(TIME_MS_TO_US); // 休眠1ms避免忙等占满CPU; 状态机侧轮询间隔为100ms量级, 增加的时延可忽略
    }

    while (agentOpRetry_.find(group) != agentOpRetry_.end()
           && agentOpRetry_[group].retryCtx->GetRetryState() != RETRY_STATE_AGENT_RUNNING) {
        std::chrono::steady_clock::time_point curTime = std::chrono::steady_clock::now();
        const auto exitTime = std::chrono::duration_cast<std::chrono::seconds>(curTime - startTime);
        if (exitTime > exitTimeout) {
            HCCL_ERROR(
                "[Host][OpRetry][Manager][%s] group[%s], state[%d], agent exit wait resume state timeout", __func__,
                group.c_str(), agentOpRetry_[group].retryCtx->GetRetryState());
            return HCCL_E_TIMEOUT;
        }
        if (agentOpRetry_[group].retryCtx->IsOpRetryQuit()) { // 重执行状态机发生无法内部消化的错误, agent已退出
            break;
        }
        SaluSleep(TIME_MS_TO_US); // 休眠1ms避免忙等占满CPU; 状态机侧轮询间隔为100ms量级, 增加的时延可忽略
    }

    HCCL_RUN_INFO("[Host][OpRetry][Manager][%s] group[%s], exit wait resume state success, ", __func__, group.c_str());

    return HCCL_SUCCESS;
}

bool OpRetryManager::IsPaused(const std::string& group)
{
    return (serverOpRetry_.find(group) == serverOpRetry_.end() || serverOpRetry_[group].retryCtx == nullptr
            || serverOpRetry_[group].retryCtx->IsPaused())
           && (agentOpRetry_.find(group) == agentOpRetry_.end() || agentOpRetry_[group].retryCtx == nullptr
               || agentOpRetry_[group].retryCtx->IsPaused());
}

bool OpRetryManager::IsResumed(const std::string& group)
{
    return (serverOpRetry_.find(group) == serverOpRetry_.end() || serverOpRetry_[group].retryCtx == nullptr
            || !serverOpRetry_[group].retryCtx->IsPaused())
           && (agentOpRetry_.find(group) == agentOpRetry_.end() || agentOpRetry_[group].retryCtx == nullptr
               || !agentOpRetry_[group].retryCtx->IsPaused());
}

} // namespace hcomm
