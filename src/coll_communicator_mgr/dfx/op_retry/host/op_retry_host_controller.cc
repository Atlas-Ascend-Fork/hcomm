/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "op_retry_host_controller.h"

#include <new>
#include <string.h>

#include "adapter_rts_common.h"
#include "endpoint_pair/channel/channel_process_pub.h"
#include "include/hccl_communicator.h"
#include "rank_graph.h"
#include "securec.h"
#include "thread.h"

namespace hcomm {
HcclResult OpRetryHostController::InitHDCommunicateForOpRetry(s32 deviceLogicId, const std::string& commId)
{
    commId_ = commId;

    // H2D包含重执行命令及序列化后的Channel资源，D2H包含Device状态上报。
    EXCEPTION_CATCH(
        (opRetryControlTransferH2D_
         = std::make_shared<hccl::HDCommunicate>(deviceLogicId, HCCL_HDC_TYPE_H2D, sizeof(OpRetryKfcCommandInfo))),
        return HCCL_E_PTR);
    CHK_RET(opRetryControlTransferH2D_->InitHost());

    EXCEPTION_CATCH(
        (opRetryStatusTransferD2H_
         = std::make_shared<hccl::HDCommunicate>(deviceLogicId, HCCL_HDC_TYPE_D2H, sizeof(OpRetryKfcExecStatus))),
        return HCCL_E_PTR);
    CHK_RET(opRetryStatusTransferD2H_->InitHost());
    return HCCL_SUCCESS;
}

HcclResult OpRetryHostController::InitOpRetry(const OpRetryHostInitParam& param)
{
    Hccl::HcclCommunicator* commV2 = static_cast<Hccl::HcclCommunicator*>(param.comm);
    CHK_PTR_NULL(commV2);

    comm_ = param.comm;
    commId_ = param.commId;
    rankGraph_ = param.rankGraph;
    opExpansionMode_ = param.opExpansionMode;
    config_ = param.opRetryConfig;

    if (param.isNonRetryableComm) {
        config_.commRetryEnable = false;
        // 不可重执行通信域（扩缩容派生域/scalable域/无父域的扩容域）
        CHK_RET(config_.UpdateCommRetryDisableCause(std::string("non-retryable comm")));
        HCCL_RUN_INFO(
            "[OpRetryHostController][InitOpRetry] non-retryable comm does not support OpRetry, commId[%s]",
            commId_.c_str());
        return HCCL_SUCCESS;
    }

    CollCommConnections commConnections;
    CHK_RET(commV2->GetCommConnections(commConnections));

    Hccl::IpAddress hostIp;
    Hccl::IpAddress devIp;
    CHK_RET(UpdateCommRetryEnable(commConnections, hostIp, devIp));
    if (!config_.commRetryEnable) {
        return HCCL_SUCCESS;
    }

    EXCEPTION_CATCH((opRetryThreadResPtr_ = std::make_shared<OpRetryThreadRes>()), return HCCL_E_PTR);
    EXCEPTION_CATCH((opRetryHostChannelResPtr_ = std::make_shared<OpRetryChannelRes>()), return HCCL_E_PTR);
    EXCEPTION_CATCH((opRetryDeviceChannelResPtr_ = std::make_shared<OpRetryChannelRes>()), return HCCL_E_PTR);

    opRetryManager_.reset(new (std::nothrow) OpRetryManager());
    CHK_SMART_PTR_NULL(opRetryManager_);

    OpRetryAgentInfo agentInfo
        = {config_.retryMaxCnt,
           config_.retryIntervalTime,
           config_.retryHoldTime,
           param.linkTimeout,
           param.rankId,
           param.deviceLogicId,
           hostIp,
           devIp};
    OpRetryAgentParam agentParam;
    agentParam.group = commId_;
    agentParam.agentConnection = commConnections.agentConnection;
    agentParam.h2dPtr = opRetryControlTransferH2D_;
    agentParam.d2hPtr = opRetryStatusTransferD2H_;
    agentParam.opRetryThreadResPtr = opRetryThreadResPtr_;
    agentParam.opRetryHostChannelResPtr = opRetryHostChannelResPtr_;
    agentParam.opRetryDeviceChannelResPtr = opRetryDeviceChannelResPtr_;
    agentParam.setChannelStatusCallback
        = [this](const std::vector<ChannelHandle>& hostChannelHandles, bool statusStop) {
              return SetChannelStatus(hostChannelHandles, statusStop);
          };
    agentParam.isEnableUbSdmaRetry = config_.perLevelRetryEnables[OP_RETRY_ENABLE_LEVEL_0]
                                     || config_.perLevelRetryEnables[OP_RETRY_ENABLE_LEVEL_1]; // L0 || L1
    agentParam.agentInfo = agentInfo;

    HcclResult ret = opRetryManager_->RegisterOpRetryMachine(
        agentParam, commConnections.isRoot, commConnections.serverConnections);
    if (ret != HCCL_SUCCESS) {
        HCCL_RUN_WARNING(
            "[OpRetryHostController][InitOpRetry] commId[%s] register op retry machine failed, ret[%d], disable "
            "OpRetry",
            commId_.c_str(), ret);
        config_.commRetryEnable = false;
        // 注册host重执行状态机失败
        HcclResult updateCauseRet = config_.UpdateCommRetryDisableCause(std::string("register retry machine failed"));
        opRetryManager_.reset();
        opRetryThreadResPtr_.reset();
        opRetryHostChannelResPtr_.reset();
        opRetryDeviceChannelResPtr_.reset();
        CHK_RET(updateCauseRet);
        return HCCL_SUCCESS;
    }

    CHK_RET(config_.UpdateCommRetryDisableCause(COMM_RETRY_DISABLE_CAUSE_NONE));
    HCCL_RUN_INFO("[OpRetryHostController][InitOpRetry] commId[%s]", commId_.c_str());
    return HCCL_SUCCESS;
}

void OpRetryHostController::DeInitOpRetry()
{
    std::lock_guard<std::mutex> lock(opRetryMutex_);
    if (!config_.commRetryEnable) {
        return;
    }

    // 先关闭门控，再注销状态机并释放资源，阻止后续资源更新继续访问重执行上下文。
    config_.commRetryEnable = false;
    // 重执行状态机已注销
    (void)config_.UpdateCommRetryDisableCause(std::string("controller deinitialized"));
    if (opRetryManager_ != nullptr) {
        (void)opRetryManager_->UnRegisterOpRetryMachine(commId_);
        opRetryManager_.reset();
    }
    opRetryThreadResPtr_.reset();
    opRetryHostChannelResPtr_.reset();
    opRetryDeviceChannelResPtr_.reset();
}

bool OpRetryHostController::IsCommRetryEnabled() const
{
    std::lock_guard<std::mutex> lock(opRetryMutex_);
    return config_.commRetryEnable;
}

HcclResult OpRetryHostController::GetCommRetryDisableCause(char* cause, u32 causeLen) const
{
    CHK_PTR_NULL(cause);
    if (causeLen < COMM_RETRY_DISABLE_CAUSE_LEN) {
        HCCL_ERROR(
            "[OpRetryHostController][GetCommRetryDisableCause] causeLen[%u] is less than %u.", causeLen,
            COMM_RETRY_DISABLE_CAUSE_LEN);
        return HCCL_E_PARA;
    }

    // 调用方缓冲区是定长ABI字段，可能整体下发给Device；先清零避免残留历史原因。
    CHK_SAFETY_FUNC_RET(memset_s(cause, causeLen, 0, causeLen));

    std::lock_guard<std::mutex> lock(opRetryMutex_);
    const size_t causeStrLen = strnlen(config_.commRetryDisableCause, COMM_RETRY_DISABLE_CAUSE_LEN);
    if (causeStrLen >= COMM_RETRY_DISABLE_CAUSE_LEN) {
        HCCL_ERROR("[OpRetryHostController][GetCommRetryDisableCause] stored cause is not null-terminated.");
        return HCCL_E_PARA;
    }
    CHK_SAFETY_FUNC_RET(memcpy_s(cause, causeLen, config_.commRetryDisableCause, causeStrLen + 1));
    return HCCL_SUCCESS;
}

bool OpRetryHostController::IsDeInited() const
{
    std::lock_guard<std::mutex> lock(opRetryMutex_);
    return opRetryManager_ == nullptr;
}

HcclResult OpRetryHostController::GetHDCommunicateForOpRetry(
    hccl::HDCommunicateParams& controlTransferH2DParams, hccl::HDCommunicateParams& statusTransferD2HParams) const
{
    CHK_SMART_PTR_NULL(opRetryControlTransferH2D_);
    CHK_SMART_PTR_NULL(opRetryStatusTransferD2H_);
    controlTransferH2DParams = opRetryControlTransferH2D_->GetCommunicateParams();
    statusTransferD2HParams = opRetryStatusTransferD2H_->GetCommunicateParams();
    HCCL_INFO("[OpRetryHostController][GetHDCommunicateForOpRetry] success, group[%s]", commId_.c_str());
    return HCCL_SUCCESS;
}

HcclResult OpRetryHostController::UpdateThreadRes(std::vector<std::shared_ptr<hccl::Thread>>& newThreads)
{
    std::lock_guard<std::mutex> lock(opRetryMutex_);
    if (config_.commRetryEnable) {
        CHK_PTR_NULL(opRetryThreadResPtr_);
        std::vector<std::shared_ptr<hccl::Thread>> aicpuThreads;
        aicpuThreads.reserve(newThreads.size());
        size_t cpuThreadNum = 0;
        for (const auto& thread : newThreads) {
            if (thread == nullptr) {
                continue;
            }
            // CPU thread用于HostDPU kernel，不具备AICPU重执行所需的TS stream/notify，禁止进入停流/清流/notify reset
            if (thread->GetThreadType() == THREAD_TYPE_CPU) {
                ++cpuThreadNum;
                continue;
            }
            aicpuThreads.push_back(thread);
        }
        size_t oldSize = 0;
        size_t newSize = 0;
        opRetryThreadResPtr_->Insert(aicpuThreads, oldSize, newSize);
        HCCL_INFO(
            "[OpRetryHostController][UpdateThreadRes] newThreadNum[%zu], cpuThreadNum[%zu], "
            "aicpuThreadNum[%zu], oldSize[%zu], newSize[%zu]",
            newThreads.size(), cpuThreadNum, aicpuThreads.size(), oldSize, newSize);
    }
    return HCCL_SUCCESS;
}

HcclResult OpRetryHostController::UpdateChannelRes(
    ChannelHandle* newDeviceChannelHandleList, ChannelHandle* newHostChannelHandleList, uint32_t channelNum)
{
    std::lock_guard<std::mutex> lock(opRetryMutex_);
    if (config_.commRetryEnable) {
        CHK_PTR_NULL(opRetryHostChannelResPtr_);
        size_t oldHostSize = 0;
        size_t newHostSize = 0;
        opRetryHostChannelResPtr_->Insert(newHostChannelHandleList, channelNum, oldHostSize, newHostSize);
        HCCL_INFO(
            "[OpRetryHostController][UpdateChannelRes] oldHostSize[%zu] newHostSize[%zu]", oldHostSize, newHostSize);

        CHK_PTR_NULL(opRetryDeviceChannelResPtr_);
        size_t oldDeviceSize = 0;
        size_t newDeviceSize = 0;
        opRetryDeviceChannelResPtr_->Insert(newDeviceChannelHandleList, channelNum, oldDeviceSize, newDeviceSize);
        HCCL_INFO(
            "[OpRetryHostController][UpdateChannelRes] oldDeviceSize[%zu] newDeviceSize[%zu]", oldDeviceSize,
            newDeviceSize);
    }
    return HCCL_SUCCESS;
}

HcclResult
OpRetryHostController::SetChannelStatus(const std::vector<ChannelHandle>& hostChannelHandles, bool statusStop) const
{
    if (hostChannelHandles.empty()) {
        HCCL_RUN_INFO(
            "[OpRetryHostController][SetChannelStatus] host channel list is empty, no need to %s",
            statusStop ? "clean" : "resume");
        return HCCL_SUCCESS;
    }
    const ChannelHandle* channelList = hostChannelHandles.data();
    const uint32_t channelNum = static_cast<uint32_t>(hostChannelHandles.size());
    if (statusStop) {
        CHK_RET(ChannelProcess::ChannelClean(channelList, channelNum));
    } else {
        CHK_RET(ChannelProcess::ChannelResume(channelList, channelNum));
    }
    return HCCL_SUCCESS;
}

HcclResult OpRetryHostController::CheckSetRetryStateToWaitResume()
{
    {
        // 快速检查是否使能重执行
        std::lock_guard<std::mutex> lock(opRetryMutex_);
        if (!config_.commRetryEnable || opRetryManager_ == nullptr) {
            return HCCL_SUCCESS;
        }
    }

    // 本函数发生在ns快恢PRE阶段, 本通信域一定不会并发销毁, commV2仍然合法
    Hccl::HcclCommunicator* commV2 = static_cast<Hccl::HcclCommunicator*>(comm_);
    CHK_PTR_NULL(commV2);
    CollCommConnections commConnections;
    CHK_RET(commV2->GetCommConnections(commConnections));

    // 再次检查是否使能重执行
    std::lock_guard<std::mutex> lock(opRetryMutex_);
    if (!config_.commRetryEnable || opRetryManager_ == nullptr) {
        return HCCL_SUCCESS;
    }
    HCCL_RUN_INFO(
        "[OpRetryHostController][CheckSetRetryStateToWaitResume] commId[%s] wait server/agent to WaitResume",
        commId_.c_str());
    CHK_RET(opRetryManager_->SetRetryStateToWaitResume(commId_, commConnections.isRoot));
    return HCCL_SUCCESS;
}

HcclResult OpRetryHostController::CheckExitWaitResumeState()
{
    {
        // 快速检查是否使能重执行
        std::lock_guard<std::mutex> lock(opRetryMutex_);
        if (!config_.commRetryEnable || opRetryManager_ == nullptr) {
            return HCCL_SUCCESS;
        }
    }

    // 本函数发生在ns快恢POST阶段, 本通信域一定不会并发销毁, commV2仍然合法
    Hccl::HcclCommunicator* commV2 = static_cast<Hccl::HcclCommunicator*>(comm_);
    CHK_PTR_NULL(commV2);
    CollCommConnections commConnections;
    CHK_RET(commV2->GetCommConnections(commConnections));

    // 再次检查是否使能重执行
    std::lock_guard<std::mutex> lock(opRetryMutex_);
    if (!config_.commRetryEnable || opRetryManager_ == nullptr) {
        return HCCL_SUCCESS;
    }
    CHK_RET(opRetryManager_->ExitWaitResumeState(commId_, commConnections.isRoot));
    return HCCL_SUCCESS;
}

HcclResult OpRetryHostController::UpdateCommRetryEnable(
    CollCommConnections& commConnections, Hccl::IpAddress& hostIp, Hccl::IpAddress& devIp)
{
    config_.commRetryEnable = false;
    CHK_RET(config_.UpdateCommRetryDisableCause(COMM_RETRY_DISABLE_CAUSE_NONE));
    const bool isIntraServerRetry = config_.perLevelRetryEnables[OP_RETRY_ENABLE_LEVEL_0];
    const bool isInterServerRetry = config_.perLevelRetryEnables[OP_RETRY_ENABLE_LEVEL_1];
    const bool isInterSuperPodRetry = config_.perLevelRetryEnables[OP_RETRY_ENABLE_LEVEL_2];
    const bool isAnyLevelRetry = isIntraServerRetry || isInterServerRetry || isInterSuperPodRetry;

    // 约束1: 只支持A5。
    DevType deviceType = DevType::DEV_TYPE_COUNT;
    CHK_RET(hrtGetDeviceType(deviceType));
    if (deviceType != DevType::DEV_TYPE_950) {
        // 设备类型不是A5
        CHK_RET(config_.UpdateCommRetryDisableCause(std::string("device is not A5")));
        HCCL_RUN_WARNING(
            "[OpRetryHostController][UpdateCommRetryEnable] commId[%s], deviceType[%d] is not A5, disable OpRetry",
            commId_.c_str(), deviceType);
        return HCCL_SUCCESS;
    }

    // 约束2: 拓扑及L0/L1/L2使能约束。
    if (rankGraph_ != nullptr && isAnyLevelRetry) {
        uint32_t netLayerNum = 0;
        uint32_t* netLayers = nullptr;
        HcclResult topoRet = rankGraph_->GetNetLayers(&netLayers, &netLayerNum);
        if (topoRet != HCCL_SUCCESS || netLayerNum == 0 || netLayers == nullptr) {
            // 获取网络层信息失败或返回为空
            CHK_RET(config_.UpdateCommRetryDisableCause(std::string("get net layers failed")));
            HCCL_RUN_WARNING(
                "[OpRetryHostController][UpdateCommRetryEnable] commId[%s], GetNetLayers failed: topoRet[%u], "
                "netLayerNum[%u], netLayers[%p]; disable OpRetry",
                commId_.c_str(), static_cast<u32>(topoRet), netLayerNum, static_cast<void*>(netLayers));
            return HCCL_SUCCESS;
        }

        bool hasL2Layer = false;
        for (uint32_t i = 0; i < netLayerNum; i++) {
            if (netLayers[i] == static_cast<uint32_t>(hccl::HcclNetLayerLevel::HCCL_NET_LAYER_L2)) {
                hasL2Layer = true;
                break;
            }
        }

        uint32_t* instSizeList = nullptr;
        uint32_t listSize = 0;
        HcclResult serverRet = rankGraph_->GetInstSizeListByNetLayer(
            static_cast<uint32_t>(hccl::HcclNetLayerLevel::HCCL_NET_LAYER_L0), &instSizeList, &listSize);
        uint32_t serverNum = (serverRet == HCCL_SUCCESS) ? listSize : 0;
        const bool isInterLogicSuperPod = rankGraph_->IsInterLogicSuperPod();
        if (hasL2Layer || isInterLogicSuperPod) { // 物理跨超或逻辑跨超
            config_.commRetryEnable = false;
            // 拓扑包含L2层（跨超暂不支持跨超节点重执行）
            CHK_RET(config_.UpdateCommRetryDisableCause(
                hasL2Layer ? "L2 topology unsupported" : "cross logical superpods"));
            HCCL_RUN_WARNING(
                "[OpRetryHostController][UpdateCommRetryEnable] commId[%s], hasL2Layer[%d], isInterLogicSuperPod[%d], "
                "L2[%d] does not take effect -> disable opretry!",
                commId_.c_str(), isInterLogicSuperPod, isInterSuperPodRetry);
        } else if (serverNum > 1) {
            config_.commRetryEnable = isInterServerRetry;
            if (!config_.commRetryEnable) {
                // 多server场景未使能server间重执行
                CHK_RET(config_.UpdateCommRetryDisableCause(std::string("inter-server retry disabled")));
            }
        } else if (serverNum == 1) {
            config_.commRetryEnable = isIntraServerRetry;
            if (!config_.commRetryEnable) {
                // 单server场景未使能server内重执行
                CHK_RET(config_.UpdateCommRetryDisableCause(std::string("intra-server retry disabled")));
            }
        } else {
            config_.commRetryEnable = false;
            // server数量为0或获取失败
            CHK_RET(config_.UpdateCommRetryDisableCause(std::string("server number is zero")));
        }

        HCCL_INFO(
            "[OpRetryHostController][UpdateCommRetryEnable] commId[%s], serverNum[%u], hasL2Layer[%d], "
            "isIntraServerRetry[%d], isInterServerRetry[%d], isInterSuperPodRetry[%d], isInterLogicSuperPod[%d], "
            "commRetryEnable[%d], commRetryDisableCause[%s].",
            commId_.c_str(), serverNum, hasL2Layer, isIntraServerRetry, isInterServerRetry, isInterSuperPodRetry,
            isInterLogicSuperPod, config_.commRetryEnable, config_.commRetryDisableCause);
    } else {
        if (!isAnyLevelRetry) {
            // 各级重执行开关均未使能（即L0/L1/L2全为0）
            CHK_RET(config_.UpdateCommRetryDisableCause(std::string("retry disabled by config")));
        } else {
            // 已使能某级重执行，但rankGraph为空
            CHK_RET(config_.UpdateCommRetryDisableCause(std::string("rank graph is null")));
        }
    }

    // 约束3: 仅支持AICPU展开。
    if (config_.commRetryEnable) {
        const bool isAicpuExpansionMode = opExpansionMode_ == static_cast<uint32_t>(Hccl::HcclAccelerator::AICPU_TS)
                                          || opExpansionMode_ == static_cast<uint32_t>(Hccl::HcclAccelerator::AICPU);
        if (!isAicpuExpansionMode) {
            config_.commRetryEnable = false;
            // 算子展开模式不是AICPU_TS或AICPU
            CHK_RET(config_.UpdateCommRetryDisableCause(std::string("op expansion mode unsupported")));
            HCCL_RUN_WARNING(
                "[OpRetryHostController][UpdateCommRetryEnable] commId[%s], opExpansionMode[%u] is not AICPU_TS or "
                "AICPU, disable OpRetry",
                commId_.c_str(), opExpansionMode_);
        }
    }

    // 约束4: 仅支持rootinfo模式，agentConnection对所有节点必需，serverConnections仅对root节点必需。
    if (config_.commRetryEnable) {
        if (commConnections.agentConnection == nullptr) {
            config_.commRetryEnable = false;
            // agent连接为空
            CHK_RET(config_.UpdateCommRetryDisableCause(std::string("agent connection is null")));
            HCCL_RUN_WARNING(
                "[OpRetryHostController][UpdateCommRetryEnable] commId[%s], agentConnection is null, disable OpRetry",
                commId_.c_str());
        }
        if (commConnections.isRoot && commConnections.serverConnections.empty()) {
            config_.commRetryEnable = false;
            // root节点的server连接集合为空
            CHK_RET(config_.UpdateCommRetryDisableCause(std::string("root connections empty")));
            HCCL_RUN_WARNING(
                "[OpRetryHostController][UpdateCommRetryEnable] commId[%s], isRoot but serverConnections is empty, "
                "disable OpRetry",
                commId_.c_str());
        }
    }

    // 约束5: hostIp与devIp至少一个有效，二者仅用于DFX。
    if (config_.commRetryEnable) {
        CHK_RET(GetLocalHostAndDeviceIp(commConnections, hostIp, devIp));
        HCCL_RUN_INFO(
            "[OpRetryHostController][UpdateCommRetryEnable] commId[%s], hostIp=%s devIp=%s", commId_.c_str(),
            hostIp.GetIpStr().c_str(), devIp.GetIpStr().c_str());
        if (hostIp.IsInvalid() && devIp.IsInvalid()) {
            config_.commRetryEnable = false;
            // host IP和device IP均无效
            CHK_RET(config_.UpdateCommRetryDisableCause(std::string("host and device IP invalid")));
            HCCL_RUN_WARNING(
                "[OpRetryHostController][UpdateCommRetryEnable] commId[%s], hostIp and devIp is invalid, disable "
                "OpRetry",
                commId_.c_str());
        }
    }

    if (config_.commRetryEnable) {
        CHK_RET(config_.UpdateCommRetryDisableCause(COMM_RETRY_DISABLE_CAUSE_NONE));
    }
    HCCL_INFO(
        "[OpRetryHostController][UpdateCommRetryEnable] commId[%s], deviceType[%d], commRetryEnable[%d], "
        "commRetryDisableCause[%s], isRoot[%d], agentConnection[%d], serverConnections.size[%zu].",
        commId_.c_str(), deviceType, config_.commRetryEnable, config_.commRetryDisableCause, commConnections.isRoot,
        commConnections.agentConnection != nullptr, commConnections.serverConnections.size());
    return HCCL_SUCCESS;
}

HcclResult OpRetryHostController::GetLocalHostAndDeviceIp(
    CollCommConnections& commConnections, Hccl::IpAddress& hostIp, Hccl::IpAddress& devIp) const
{
    bool hostFound = false;
    if (commConnections.agentConnection != nullptr) {
        hostIp = commConnections.agentConnection->GetLocalIp();
        hostFound = !hostIp.IsInvalid();
    } else {
        HCCL_RUN_WARNING(
            "[OpRetryHostController][GetLocalHostAndDeviceIp] agentConnection is null, leave hostIp invalid");
    }

    bool devFound = false;
    if (rankGraph_ == nullptr) {
        HCCL_RUN_WARNING("[OpRetryHostController][GetLocalHostAndDeviceIp] rankGraph is null, leave devIp invalid");
        return HCCL_SUCCESS;
    }

    uint32_t netLayerNum = 0;
    uint32_t* netLayers = nullptr;
    HcclResult ret = rankGraph_->GetNetLayers(&netLayers, &netLayerNum);
    if (ret != HCCL_SUCCESS || netLayerNum == 0 || netLayers == nullptr) {
        HCCL_RUN_WARNING(
            "[OpRetryHostController][GetLocalHostAndDeviceIp] GetNetLayers ret=%d, num=%u, leave devIp invalid", ret,
            netLayerNum);
        return HCCL_SUCCESS;
    }

    for (uint32_t i = 0; i < netLayerNum && !devFound; ++i) {
        const uint32_t netLayer = netLayers[i];
        uint32_t topoInstNum = 0;
        uint32_t* topoInsts = nullptr;
        ret = rankGraph_->GetTopoInstsByLayer(netLayer, &topoInsts, &topoInstNum);
        if (ret != HCCL_SUCCESS || topoInstNum == 0 || topoInsts == nullptr) {
            continue;
        }

        for (uint32_t j = 0; j < topoInstNum && !devFound; ++j) {
            const uint32_t topoInstId = topoInsts[j];
            uint32_t descNum = 0;
            ret = rankGraph_->GetEndpointNum(netLayer, topoInstId, &descNum);
            if (ret != HCCL_SUCCESS || descNum == 0) {
                continue;
            }

            std::vector<EndpointDesc> endpoints(descNum);
            ret = rankGraph_->GetEndpointDesc(netLayer, topoInstId, &descNum, endpoints.data());
            if (ret != HCCL_SUCCESS) {
                continue;
            }
            for (const auto& ep : endpoints) {
                if (ep.commAddr.type != COMM_ADDR_TYPE_IP_V4) {
                    continue;
                }
                if (ep.loc.locType == ENDPOINT_LOC_TYPE_DEVICE) {
                    Hccl::IpAddress tmpDevIp(ep.commAddr.addr.s_addr);
                    if (!tmpDevIp.IsInvalid()) {
                        devIp = tmpDevIp;
                        devFound = true;
                        break;
                    }
                }
            }
        }
    }
    if (UNLIKELY(!hostFound && !devFound)) {
        HCCL_RUN_WARNING("[OpRetryHostController][GetLocalHostAndDeviceIp] no host/device IPv4 endpoint found");
    }
    return HCCL_SUCCESS;
}
} // namespace hcomm
