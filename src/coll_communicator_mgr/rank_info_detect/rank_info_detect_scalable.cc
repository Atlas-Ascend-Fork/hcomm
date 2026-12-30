/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "rank_info_detect_scalable.h"

#include <chrono>
#include <cstring>

#include "bootstrap_ip.h"
#include "common/hccl_log_keywords_pub.h"
#include "env_config/env_config_v2.h"
#include "hccp_peer_manager.h"
#include "host_socket_handle_manager.h"
#include "internal_exception.h"
#include "log.h"
#include "orion_adapter_rts.h"
#include "sal.h"
#include "scalable_rank_info_exchanger.h"
#include "rank_info_utils.h"
#include "securec.h"
#include "whitelist.h"

namespace Hccl {

namespace {
    // 注册表外层串行锁：内层 UniversalConcurrentMap 锁只保护单次操作。
    std::mutex g_scalableDetectRegistryMutex;
} // namespace

std::mutex& GetScalableDetectRegistryMutex() { return g_scalableDetectRegistryMutex; }

void RankInfoDetectScalable::EraseFromRegistry()
{
    std::lock_guard<std::mutex> lock(GetScalableDetectRegistryMutex());
    GetScalableDetectRegistry().Erase(rootHandle_.identifier);
}

UniversalConcurrentMap<std::string, std::shared_ptr<RankInfoDetectScalable>>& GetScalableDetectRegistry()
{
    static UniversalConcurrentMap<std::string, std::shared_ptr<RankInfoDetectScalable>> registry;
    return registry;
}

RankInfoDetectScalable::RankInfoDetectScalable(s32 devLogicId, s32 userDevId, u32 devPhyId)
    : devLogicId_(devLogicId),
      userDevId_(userDevId),
      devPhyId_(devPhyId)
{
    u32 deviceCount = 0;
    CHK_RET_THROW(
        InternalException, "[RankInfoDetectScalable] HrtGetDeviceCount failed", HrtGetDeviceCount(deviceCount));
    s32 deviceNum = static_cast<s32>(deviceCount);
    CHK_PRT_THROW(
        userDevId_ >= deviceNum,
        HCCL_ERROR(
            "[RankInfoDetectScalable::%s] userDevId[%d] is invalid, deviceNum[%d].", __func__, userDevId_, deviceNum),
        InternalException, "userDevId is invalid");
    // 临时处理，当前拓扑探测阶段本质上都是使用的userDevId_，当前获取到devLogicId_是为了后续整改
    // 如果使用devLogicId_会在多进程各自设置了RT_VISIBLE_DEVICES环境变量时，可能会因为当前进行无法访问某些devLogicId_代表的rank而报错
    devLogicId_ = userDevId_;
}

HcclResult RankInfoDetectScalable::SetupServerListen(IpAddress& hostIp, u32& hostPort)
{
    // 获取hostIP
    TRY_CATCH_RETURN(hostIp = GetBootstrapIp(devPhyId_););
    CHK_PRT_RET(
        hostIp.IsInvalid(), HCCL_ERROR("[RankInfoDetectScalable::%s] get hostIp fail.", __func__), HCCL_E_INTERNAL);

    // 获取端口号
    TRY_CATCH_RETURN(hostPort = RankInfoUtils::DecideListenPort(devPhyId_, HOST_CONTROL_PORT_OFFSET););

    // 创建socket，启动监听
    bool whiteListDisable = EnvConfig::GetInstance().GetHostNicConfig().GetWhitelistDisable();
    SocketHandle hostSocketHandle = nullptr;
    TRY_CATCH_RETURN(hostSocketHandle = HostSocketHandleManager::GetInstance().Create(devPhyId_, hostIp););
    CHK_PRT_RET(
        hostSocketHandle == nullptr,
        HCCL_ERROR("[RankInfoDetectScalable::%s] create host socket handle failed, devPhyId[%u].", __func__, devPhyId_),
        HCCL_E_PTR);

    std::shared_ptr<Socket> listenSocket = nullptr;
    bool createSocketFailed = false;
    EXCEPTION_CATCH(
        (listenSocket = std::make_shared<Socket>(
             hostSocketHandle, hostIp, hostPort, hostIp, "server", SocketRole::SERVER, NicType::HOST_NIC_TYPE,
             whiteListDisable)),
        createSocketFailed = true);
    if (createSocketFailed) {
        TRY_CATCH_PRINT_ERROR(HostSocketHandleManager::GetInstance().Destroy(devPhyId_, hostIp););
        HCCL_ERROR("[RankInfoDetectScalable::%s] create server listen socket failed.", __func__);
        return HCCL_E_MEMORY;
    }

    HcclResult listenRet = RankInfoUtils::ListenOrPreempt(devLogicId_, listenSocket, hostPort);
    if (listenRet != HCCL_SUCCESS) {
        RankInfoUtils::ReleaseListenSocketResources(
            devLogicId_, devPhyId_, listenSocket, hostIp, HOST_CONTROL_PORT_OFFSET);
        return listenRet;
    }

    if (listenSocket->GetListenPort() == 0 || hostPort == HCCL_INVALID_PORT) {
        HCCL_ERROR("[RankInfoDetectScalable::%s] server listen port setup failed, port[%u].", __func__, hostPort);
        RankInfoUtils::ReleaseListenSocketResources(
            devLogicId_, devPhyId_, listenSocket, hostIp, HOST_CONTROL_PORT_OFFSET);
        return HCCL_E_INTERNAL;
    }
    serverListenSocket_ = listenSocket;
    HCCL_INFO("[RankInfoDetectScalable::%s] server socket listen ready, port[%u].", __func__, hostPort);
    return HCCL_SUCCESS;
}

// rootHandle_ 的 identifier 生成与填充
HcclResult RankInfoDetectScalable::BuildRootHandle(const IpAddress& hostIp, u32 hostPort)
{
    u64 timestamp = 0;
    CHK_PRT_RET(
        SalGetCurrentTimestamp(timestamp) != HCCL_SUCCESS,
        HCCL_ERROR("[RankInfoDetectScalable::%s] get timestamp failed.", __func__), HCCL_E_INTERNAL);
    std::string identifier = "scalable_" + hostIp.GetIpStr() + "_" + std::to_string(hostPort) + "_"
                             + std::to_string(devPhyId_) + "_" + std::to_string(timestamp);
    CHK_PRT_RET(
        identifier.length() >= ROOTINFO_IDENTIFIER_MAX_LENGTH,
        HCCL_ERROR("[RankInfoDetectScalable::%s] identifier len[%zu] is invalid.", __func__, identifier.length()),
        HCCL_E_INTERNAL);
    s32 sRet = strncpy_s(
        rootHandle_.ip, sizeof(rootHandle_.ip), hostIp.GetIpStr().c_str(), strlen(hostIp.GetIpStr().c_str()));
    CHK_PRT_RET(
        sRet != EOK, HCCL_ERROR("[RankInfoDetectScalable::%s] strncpy ip failed [%d].", __func__, sRet),
        HCCL_E_INTERNAL);
    sRet = memcpy_s(
        &rootHandle_.identifier[0], sizeof(rootHandle_.identifier), identifier.c_str(), identifier.length() + 1);
    CHK_PRT_RET(
        sRet != EOK, HCCL_ERROR("[RankInfoDetectScalable::%s] memcpy identifier failed [%d].", __func__, sRet),
        HCCL_E_INTERNAL);
    rootHandle_.listenPort = hostPort;
    rootHandle_.netMode = HrtNetworkMode::HDC;
    HCCL_INFO(
        "[RankInfoDetectScalable::%s] rootInfo: ip[%s] port[%u] identifier[%s]", __func__, rootHandle_.ip,
        rootHandle_.listenPort, identifier.c_str());
    return HCCL_SUCCESS;
}

// server 服务白名单下发（tag = RANK_INFO_DETECT_TAG_{identifier}_{port}）
HcclResult RankInfoDetectScalable::AddServerSocketWhiteList()
{
    serverWlistInfo_.clear();
    if (EnvConfig::GetInstance().GetHostNicConfig().GetWhitelistDisable()) {
        return HCCL_SUCCESS;
    }
    if (serverListenSocket_ == nullptr) {
        HCCL_ERROR(
            "[RankInfoDetectScalable::%s] server listen socket is null before adding whitelist, "
            "devPhyId[%u], identifier[%s], listenPort[%u].",
            __func__, devPhyId_, rootHandle_.identifier, rootHandle_.listenPort);
        return HCCL_E_PTR;
    }
    SocketHandle hostSocketHandle
        = HostSocketHandleManager::GetInstance().Get(devPhyId_, serverListenSocket_->GetLocalIp());
    if (hostSocketHandle == nullptr) {
        HCCL_ERROR(
            "[RankInfoDetectScalable::%s] host socket handle is null before adding whitelist, "
            "devPhyId[%u], identifier[%s], listenPort[%u].",
            __func__, devPhyId_, rootHandle_.identifier, rootHandle_.listenPort);
        return HCCL_E_PTR;
    }
    std::vector<IpAddress> hostSocketWlist;
    Whitelist::GetInstance().GetHostWhiteList(hostSocketWlist);
    if (hostSocketWlist.empty()) {
        HCCL_ERROR("[%s] whitelist file have no valid host ip.", __func__);
        return HCCL_E_INTERNAL;
    }

    const std::string tag = RANK_INFO_DETECT_TAG + "_" + std::string(rootHandle_.identifier) + "_"
                            + std::to_string(rootHandle_.listenPort);
    for (auto& ipAddress : hostSocketWlist) {
        RaSocketWhitelist info{};
        info.remoteIp = ipAddress;
        info.connLimit = HOST_SOCKET_CONN_LIMIT;
        info.tag = tag;
        serverWlistInfo_.push_back(info);
    }

    TRY_CATCH_RETURN(HrtRaSocketWhiteListAdd(hostSocketHandle, serverWlistInfo_));
    HCCL_DEBUG("[RankInfoDetectScalable::%s] end, add wlistInfo size[%zu] success.", __func__, serverWlistInfo_.size());
    return HCCL_SUCCESS;
}

HcclResult RankInfoDetectScalable::SetupScalableRoot(HcclScalableRootHandleV2& outHandle)
{
    HCCL_DEBUG("[RankInfoDetectScalable::%s] start.", __func__);
    // host网卡使能
    TRY_CATCH_RETURN(HccpPeerManager::GetInstance().Init(devLogicId_););
    IpAddress hostIp{};
    u32 hostPort = HCCL_INVALID_PORT;
    // 1. server 监听
    HcclResult ret = SetupServerListen(hostIp, hostPort);
    if (ret != HCCL_SUCCESS) {
        HCCL_ERROR("[RankInfoDetectScalable::%s] SetupServerListen failed, ret[%d].", __func__, static_cast<int>(ret));
        CleanupOnSetupFailure();
        return ret;
    }
    // 2. 组rootHandle
    ret = BuildRootHandle(hostIp, hostPort);
    if (ret != HCCL_SUCCESS) {
        HCCL_ERROR("[RankInfoDetectScalable::%s] BuildRootHandle failed, ret[%d].", __func__, static_cast<int>(ret));
        CleanupOnSetupFailure();
        return ret;
    }
    bool createExchangerFailed = false;
    EXCEPTION_CATCH(
        (scalableExchanger_ = std::make_unique<ScalableRankInfoExchanger>(devLogicId_, devPhyId_)),
        createExchangerFailed = true);
    if (createExchangerFailed) {
        HCCL_ERROR("[RankInfoDetectScalable::%s] create scalable exchanger failed.", __func__);
        CleanupOnSetupFailure();
        return HCCL_E_MEMORY;
    }

    // 3. 白名单下发
    ret = AddServerSocketWhiteList();
    if (ret != HCCL_SUCCESS) {
        HCCL_ERROR("[RankInfoDetectScalable::%s] add whitelist failed, ret[%d].", __func__, static_cast<int>(ret));
        CleanupOnSetupFailure();
        return ret;
    }

    // 4. mesh 监听
    u32 meshPort = HCCL_INVALID_PORT;
    ret = scalableExchanger_->SetupListen(IpAddress(std::string(rootHandle_.ip)), meshPort, hostPort);
    if (ret != HCCL_SUCCESS) {
        HCCL_ERROR("[RankInfoDetectScalable::%s] mesh SetupListen failed, ret[%d].", __func__, static_cast<int>(ret));
        CleanupOnSetupFailure();
        return ret;
    }

    outHandle.rootHandle = rootHandle_;
    outHandle.meshPort = meshPort;

    // 5. 注册表保活：server 线程等待注入期间依赖对象成员，对象须跨越 Get→Init 空窗存活。注册表访问统一持外层锁
    std::shared_ptr<RankInfoDetectScalable> self = shared_from_this();
    {
        std::lock_guard<std::mutex> lock(GetScalableDetectRegistryMutex());
        GetScalableDetectRegistry().EmplaceAndUpdate(
            rootHandle_.identifier, [self](std::shared_ptr<RankInfoDetectScalable>& slot) {
                slot = self;
            });
    }

    // 6. 拉起 scalable server 线程
    bool isThreadsReady = true;
    EXCEPTION_CATCH(
        {
            std::thread threadHandle([self, errorContext = hrtErrMGetErrorContextPub(), func = __func__] {
                const u32 serverPort = self->rootHandle_.listenPort;
                bool workerFailed = false;
                EXCEPTION_CATCH(self->ScalableServerWorker(errorContext), workerFailed = true, func);
                if (workerFailed) {
                    self->CleanupWorkerOnFailure(serverPort);
                }
                self->EraseFromRegistry();
            });
            threadHandle.detach();
        },
        isThreadsReady = false);

    if (!isThreadsReady) {
        HCCL_ERROR("[RankInfoDetectScalable::%s] create server thread failed.", __func__);
        EraseFromRegistry();
        CleanupOnSetupFailure();
        return HCCL_E_MEMORY;
    }
    HCCL_INFO(
        "[RankInfoDetectScalable::%s] end, serverPort[%u], meshPort[%u], identifier[%s].", __func__, hostPort, meshPort,
        rootHandle_.identifier);
    return HCCL_SUCCESS;
}

void RankInfoDetectScalable::ScalableServerWorker(ErrContextPub errorContext)
{
    hrtErrMSetErrorContextPub(errorContext);
    SetThreadName("Hccl_ScaleServ");
    HCCL_INFO(
        "[RankInfoDetectScalable::%s] start, identifier[%s], deviceLogicId[%d].", __func__, rootHandle_.identifier,
        devLogicId_);
    const u32 serverPort = rootHandle_.listenPort;
    RankInfoDetectService::SetServerStatus(serverPort, RANKINFO_DETECT_SERVER_STATUS_RUNNING);

    bool deviceSetFailed = HrtSetDevice(devLogicId_) != HCCL_SUCCESS;
    if (deviceSetFailed) {
        HCCL_ERROR("[RankInfoDetectScalable::%s] set device failed, deviceLogicId[%d].", __func__, devLogicId_);
        CleanupWorkerOnFailure(serverPort);
        return;
    }
    deviceSet_ = true;

    // 1. 阻塞等待
    HcclResult ret = WaitScalableInfoReady();
    if (ret != HCCL_SUCCESS) {
        HCCL_ERROR("[RankInfoDetectScalable::%s] wait scalable info failed, ret[%d].", __func__, static_cast<int>(ret));
        CleanupWorkerOnFailure(serverPort);
        return;
    }
    const u32 groupSize = scalableInfo_.groupSize;

    // 2. server 监听 socket
    HcclResult runRet = HCCL_E_INTERNAL;
    auto service = std::make_shared<RankInfoDetectService>(
        devPhyId_, serverListenSocket_, scalableInfo_.identifier, serverWlistInfo_, scalableInfo_.groupFirstRank);
    EXCEPTION_CATCH(
        (runRet = service->SetupScalable(
             groupSize,
             [this, func = __func__](
                 RankTableInfo& rankTable, std::string& failedList, u32 totalRankNum,
                 std::chrono::steady_clock::time_point acceptStartTime) {
                 CHK_SMART_PTR_NULL(scalableExchanger_, func);
                 HcclResult exchangeRet
                     = scalableExchanger_->MeshExchangeRankInfo(rankTable, failedList, totalRankNum, acceptStartTime);
                 CHK_PRT_RET(
                     exchangeRet != HCCL_SUCCESS,
                     HCCL_ERROR(
                         "[RankInfoDetectScalable] mesh exchange failed, ret[%d]", static_cast<int>(exchangeRet)),
                     exchangeRet);
                 return scalableExchanger_->MergePartials(rankTable, failedList);
             })),
        runRet = HCCL_E_INTERNAL);

    (void)SetDetectServerFinalStatus(serverPort, runRet != HCCL_SUCCESS);
    EraseFromRegistry();
    ReleaseMeshResources();
    service.reset(); // 析构service：释放server白名单与监听的socket handle引用
    ReleaseServerResources();
    ReleaseListenResources();

    HCCL_INFO("[RankInfoDetectScalable::ScalableServerWorker] end.");
}

void RankInfoDetectScalable::ReleaseServerResources()
{
    if (serverListenSocket_ == nullptr) {
        return;
    }
    if (serverListenSocket_->IsListen()) {
        if (!EnvConfig::GetInstance().GetHostNicConfig().GetWhitelistDisable() && !serverWlistInfo_.empty()) {
            SocketHandle socketHandle
                = HostSocketHandleManager::GetInstance().Get(devPhyId_, serverListenSocket_->GetLocalIp());
            if (socketHandle != nullptr) {
                TRY_CATCH_PRINT_ERROR(HrtRaSocketWhiteListDel(socketHandle, serverWlistInfo_););
            }
        }
        RankInfoUtils::ReleaseListenSocketResources(
            devLogicId_, devPhyId_, serverListenSocket_, serverListenSocket_->GetLocalIp(), HOST_CONTROL_PORT_OFFSET);
    }
    serverListenSocket_.reset();
}

void RankInfoDetectScalable::ReleaseMeshResources()
{
    if (scalableExchanger_ != nullptr) {
        scalableExchanger_->Release();
    }
}

void RankInfoDetectScalable::CleanupOnSetupFailure()
{
    ReleaseMeshResources();
    ReleaseServerResources();
    TRY_CATCH_PRINT_ERROR(HccpPeerManager::GetInstance().DeInit(devLogicId_););
}

void RankInfoDetectScalable::CleanupWorkerOnFailure(u32 serverPort)
{
    TRY_CATCH_PRINT_ERROR((void)SetDetectServerFinalStatus(serverPort, true););
    EraseFromRegistry();
    ReleaseMeshResources();
    ReleaseServerResources();
    ReleaseListenResources();
}

// 线程出口统一收尾。调用顺序约束：mesh 与 server 资源须已释放
void RankInfoDetectScalable::ReleaseListenResources() const
{
    TRY_CATCH_PRINT_ERROR(HccpPeerManager::GetInstance().DeInit(devLogicId_););
    if (deviceSet_) {
        HcclResult resetRet = HrtResetDevice(devLogicId_);
        if (resetRet != HCCL_SUCCESS) {
            HCCL_ERROR("[RankInfoDetectScalable::%s] HrtResetDevice failed, ret[%d].", __func__, resetRet);
        }
    }
}

HcclResult RankInfoDetectScalable::SetDetectServerFinalStatus(u32 serverPort, bool failed) const
{
    const u32 finalStatus = failed ? RANKINFO_DETECT_SERVER_STATUS_ERROR : RANKINFO_DETECT_SERVER_STATUS_IDLE;
    RankInfoDetectService::SetServerStatus(serverPort, finalStatus);
    if (failed) {
        HCCL_ERROR("[RankInfoDetectScalable::%s] end, status error.", __func__);
    } else {
        HCCL_INFO("[RankInfoDetectScalable::%s] end, status idle.", __func__);
    }
    return HCCL_SUCCESS;
}

HcclResult RankInfoDetectScalable::AddMeshSocketWhiteList(const ScalableServerInfo& info)
{
    CHK_SMART_PTR_NULL(scalableExchanger_);
    return scalableExchanger_->AddWhiteList(info);
}

HcclResult RankInfoDetectScalable::SetScalableServerInfo(const ScalableServerInfo& info)
{
    CHK_SMART_PTR_NULL(scalableExchanger_);
    {
        std::unique_lock<std::mutex> lock(scalableInfoMutex_);
        // 重复注入拦截：同一对象只允许注入一次
        if (scalableInfoReady_.load()) {
            HCCL_ERROR(
                "[RankInfoDetectScalable::%s] scalable info already injected, reject duplicate, nRoot[%u], "
                "rootIndex[%u].",
                __func__, info.nRoot, info.rootIndex);
            return HCCL_E_INTERNAL;
        }
        scalableExchanger_->SetInfo(info);
        scalableInfo_ = info;
        scalableInfoReady_.store(true);
    }
    scalableInfoReadyCv_.notify_all();
    HCCL_INFO(
        "[RankInfoDetectScalable::%s] scalable info injected, nRoot[%u], rootIndex[%u], groupSize[%u].", __func__,
        info.nRoot, info.rootIndex, info.groupSize);
    return HCCL_SUCCESS;
}

HcclResult RankInfoDetectScalable::WaitScalableInfoReady()
{
    std::unique_lock<std::mutex> lock(scalableInfoMutex_);
    if (scalableInfoReadyCv_.wait_for(
            lock, std::chrono::seconds(EnvConfig::GetInstance().GetSocketConfig().GetLinkTimeOut()), [this] {
                return scalableInfoReady_.load();
            })) {
        return HCCL_SUCCESS;
    }
    HCCL_ERROR(
        "[%s][%s] errNo[0x%016llx] wait scalable info timeout, identifier[%s]", LOG_KEYWORDS_INIT_GROUP.c_str(),
        LOG_KEYWORDS_RANKTABLE_DETECT.c_str(), HCOM_ERROR_CODE(HcclResult::HCCL_E_TIMEOUT), rootHandle_.identifier);
    return HCCL_E_TIMEOUT;
}

} // namespace Hccl
