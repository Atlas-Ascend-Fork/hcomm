/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef HCCL_COMM_OP_RETRY_MANAGER_H
#define HCCL_COMM_OP_RETRY_MANAGER_H

#include <atomic>
#include <chrono>
#include <thread>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "log.h"
#include "socket.h"
#include "op_retry_base.h"

namespace hcomm {
struct RetryCtrl {
    std::unique_ptr<std::thread> thread;
    std::shared_ptr<RetryContext> retryCtx = nullptr;
    std::atomic<bool> startExec{false};
};

class OpRetryManager {
public:
    OpRetryManager() = default;
    ~OpRetryManager()
    {
        HCCL_DEBUG("Destroy OpRetryManager");
        (void)DeInit();
    }

    HcclResult RegisterOpRetryMachine(
        OpRetryAgentParam& agentParam, bool isRoot, std::map<u32, std::shared_ptr<Hccl::Socket>>& serverConnections);
    HcclResult UnRegisterOpRetryMachine(const std::string& group);

    // 注意: A5算子重执行暂不支持跨超借轨, 因此无需查找主备RDMA网口的linkPortStatus, 注释以下函数
    // 后续如需适配, 参考A3 opretry_manager.cc中的相应函数实现, 以及hccl_communicator_host.cc中的相应函数调用
    // static HcclResult AddLinkInfoByIdentifier(
    //     s32 deviceLogicID, const std::string& identifier, const std::string& newTag, std::vector<u32>&
    //     remoteRankList, bool incre = false);
    // static HcclResult GetLinkInfoByIdentifier(
    //     s32 deviceLogicID, const std::string& identifier, const std::string& newTag, std::vector<u32>&
    //     remoteRankList, bool isGetGroupAllRemoteRank = false);
    // static HcclResult DeleteLinkInfoByIdentifier(s32 deviceLogicID, const std::string& identifier);

    HcclResult SetRetryStateToWaitResume(const std::string& group, bool isRoot);
    HcclResult ExitWaitResumeState(const std::string& group, bool isRoot);
    bool IsPaused(const std::string& group);
    bool IsResumed(const std::string& group);

private:
    HcclResult Init();
    HcclResult DeInit()
    {
        if (initialized_.load()) {
            initialized_.store(false);
            for (auto it = agentOpRetry_.begin(); it != agentOpRetry_.end(); ++it) {
                it->second.retryCtx->SetEnableSendRecv(false);
                if (it->second.thread != nullptr && it->second.thread->joinable()) {
                    const auto startTime = std::chrono::steady_clock::now();
                    it->second.thread->join();
                    const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - startTime);
                    HCCL_INFO(
                        "[Host][OpRetry][Manager][%s] group[%s] agent join elapsed[%lld ms]", __func__,
                        it->first.c_str(), static_cast<long long>(elapsed.count()));
                }
            }
            agentOpRetry_.clear();

            for (auto it = serverOpRetry_.begin(); it != serverOpRetry_.end(); ++it) {
                it->second.retryCtx->SetEnableSendRecv(false);
                if (it->second.thread != nullptr && it->second.thread->joinable()) {
                    const auto startTime = std::chrono::steady_clock::now();
                    it->second.thread->join();
                    const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - startTime);
                    HCCL_INFO(
                        "[Host][OpRetry][Manager][%s] group[%s] server join elapsed[%lld ms]", __func__,
                        it->first.c_str(), static_cast<long long>(elapsed.count()));
                }
            }
            serverOpRetry_.clear();
            HCCL_INFO("OpRetryManager DeInit success");
        }
        return HCCL_SUCCESS;
    }
    HcclResult RegisterAgentRetryMachine(OpRetryAgentParam& agentParam);
    HcclResult RegisterServerRetryMachine(
        const std::string& group, std::map<u32, std::shared_ptr<Hccl::Socket>>& serverConnections,
        const OpRetryAgentInfo& agentInfo);
    void RetryStateMonitor(
        const std::string& group, std::shared_ptr<RetryContext> retryCtx, const std::atomic<bool>& startExec,
        HcclRtContext rtCtx);

private:
    // 注意: A3原设计是单例模式, 多通信域共享全局OpRetryManager, 因此计划维护commName到server/agent
    // RetryCtl的映射及原子锁;
    //     但后续改为通信域粒度, 每个通信域维护一个OpRetryManager, 因此理论上无需维护上述映射以及ProcessLock_;
    //     A5延续A3数据结构设计, 保留映射表, 但移除ProcessLock_.
    // 注意: 下列变量在host线程ns快恢PRE阶段调用SetRetryStateToWaitResume/ExitWaitResumeState时被读取,
    //     在host线程创建/释放通信域调用RegisterOpRetryMachine/UnRegisterOpRetryMachine时被写入,
    //     上述过程在同一个通信域内一定串行, 无需维护原子锁.
    std::map<std::string, RetryCtrl> serverOpRetry_;
    std::map<std::string, RetryCtrl> agentOpRetry_;
    std::atomic<bool> initialized_{false};
    s32 linkTimeout_ = 0;
};
} // namespace hcomm

#endif
