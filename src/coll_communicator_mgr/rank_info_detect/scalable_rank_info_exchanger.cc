/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "scalable_rank_info_exchanger.h"

#include <algorithm>
#include <chrono>
#include <thread>

#include "adapter_error_manager_pub.h"
#include "binary_stream.h"
#include "env_config/env_config_v2.h"
#include "exception_util.h"
#include "host_socket_handle_manager.h"
#include "log.h"
#include "orion_adapter_rts.h"
#include "rank_info_utils.h"
#include "root_group_strategy.h"
#include "sal.h"
#include "socket_agent.h"
#include "whitelist.h"

namespace Hccl {

namespace {
    const std::string MESH_TAG_PREFIX = "rank_info_detect_scalable_mesh_tag";
    constexpr u32 MESH_SOCKET_CONN_LIMIT = 1; // 每对 root 仅一条 mesh 连接

    // 配置了HCCL_IF_BASE_PORT时，mesh监听端口相对server监听端口的偏移
    constexpr u32 MESH_PORT_OFFSET = 32;

    bool IsInvalidMeshIp(const char* ip)
    {
        if (ip == nullptr || ip[0] == '\0') {
            return true;
        }
        try {
            return IpAddress(std::string(ip)).IsInvalid();
        } catch (...) {
            return true;
        }
    }

    // mesh tag 构造：meshIdentifier 是 rootInfoList[0] 的 identifier，用于区分不同通信域
    std::string BuildMeshTag(u32 rootIndexA, u32 rootIndexB, u32 serverMeshPort, const std::string& meshIdentifier)
    {
        return MESH_TAG_PREFIX + "_" + meshIdentifier + "_" + std::to_string(std::min(rootIndexA, rootIndexB)) + "_"
               + std::to_string(std::max(rootIndexA, rootIndexB)) + "_" + std::to_string(serverMeshPort);
    }

    // 小编号 root 主动连接大编号 root，accept 侧只接收较小编号
    std::vector<u32> MeshAcceptPeers(const ScalableServerInfo& info)
    {
        std::vector<u32> acceptPeers;
        for (u32 peer = 0; peer < info.rootIndex; ++peer) {
            acceptPeers.push_back(peer);
        }
        return acceptPeers;
    }

    std::vector<RaSocketWhitelist>
    BuildMeshWlistEntries(const ScalableServerInfo& info, u32 listenPort, const std::vector<IpAddress>& hostSocketWlist)
    {
        std::vector<RaSocketWhitelist> wlistInfo;
        for (u32 peer : MeshAcceptPeers(info)) {
            const std::string tag = BuildMeshTag(peer, info.rootIndex, listenPort, info.meshIdentifier);
            for (auto& ipAddress : hostSocketWlist) {
                RaSocketWhitelist wl{};
                wl.remoteIp = ipAddress;
                wl.connLimit = MESH_SOCKET_CONN_LIMIT;
                wl.tag = tag;
                wlistInfo.push_back(wl);
            }
        }
        return wlistInfo;
    }

    // mesh 交换总预算内的剩余等待秒数：不足 1s 按 1s 计
    u32 RemainingMeshWaitSeconds(const std::chrono::steady_clock::time_point& startTime, u32 timeoutSec)
    {
        const auto elapsedSec = static_cast<u64>(
            std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now() - startTime).count());
        if (elapsedSec >= timeoutSec) {
            return 0;
        }
        return std::max<u32>(static_cast<u32>(timeoutSec - elapsedSec), 1);
    }

    u32 SliceMeshWaitSeconds(u32 remainTimeSec, u32 remainPeers)
    {
        if (remainPeers <= 1) {
            return remainTimeSec;
        }
        return std::max(remainTimeSec / remainPeers, 1U);
    }

    // connect socket 作用域守卫：正常/异常路径统一 Close 并归还句柄引用
    class MeshConnectSocketGuard {
    public:
        MeshConnectSocketGuard(std::shared_ptr<Socket> socket, u32 devPhyId)
            : socket_(std::move(socket)),
              devPhyId_(devPhyId)
        {}
        ~MeshConnectSocketGuard()
        {
            if (socket_ == nullptr) {
                return;
            }
            const IpAddress localIp = socket_->GetLocalIp();
            TRY_CATCH_PRINT_ERROR(socket_->Close(););
            TRY_CATCH_PRINT_ERROR(HostSocketHandleManager::GetInstance().Destroy(devPhyId_, localIp););
        }
        MeshConnectSocketGuard(const MeshConnectSocketGuard&) = delete;
        MeshConnectSocketGuard& operator=(const MeshConnectSocketGuard&) = delete;
        MeshConnectSocketGuard(MeshConnectSocketGuard&&) = delete;
        MeshConnectSocketGuard& operator=(MeshConnectSocketGuard&&) = delete;

    private:
        std::shared_ptr<Socket> socket_{nullptr};
        u32 devPhyId_{0};
    };

    // accept socket 作用域守卫：正常/异常路径统一 Close
    class MeshAcceptSocketGuard {
    public:
        explicit MeshAcceptSocketGuard(std::shared_ptr<Socket> socket) : socket_(std::move(socket)) {}
        ~MeshAcceptSocketGuard()
        {
            if (socket_ != nullptr) {
                TRY_CATCH_PRINT_ERROR(socket_->Close(););
            }
        }
        MeshAcceptSocketGuard(const MeshAcceptSocketGuard&) = delete;
        MeshAcceptSocketGuard& operator=(const MeshAcceptSocketGuard&) = delete;
        MeshAcceptSocketGuard(MeshAcceptSocketGuard&&) = delete;
        MeshAcceptSocketGuard& operator=(MeshAcceptSocketGuard&&) = delete;

    private:
        std::shared_ptr<Socket> socket_{nullptr};
    };

    HcclResult RecvMeshFailedListSegment(Socket& socket, u32 peer, std::string& failedList)
    {
        u64 failedLen = 0;
        bool recvOk = false;
        EXCEPTION_CATCH(recvOk = socket.Recv(&failedLen, sizeof(failedLen)), recvOk = false);
        if (recvOk) {
            CHK_PRT_RET(
                failedLen > MAX_MESH_FAILED_LIST_LEN,
                HCCL_ERROR(
                    "[%s] invalid failed list length[%llu] from root[%u]", __func__,
                    static_cast<unsigned long long>(failedLen), peer),
                HCCL_E_PARA);
            failedList.assign(static_cast<size_t>(failedLen), '\0');
            recvOk = (failedLen == 0);
            if (!recvOk) {
                EXCEPTION_CATCH(recvOk = socket.Recv(failedList.data(), static_cast<u32>(failedLen)), recvOk = false);
            }
        }
        if (recvOk) {
            return HCCL_SUCCESS;
        }
        HCCL_WARNING(
            "[%s] recv failed list from root[%u] failed (peer may run older frame format or link broken), "
            "degrade to empty failed list and keep partial.",
            __func__, peer);
        failedList.clear();
        return HCCL_SUCCESS;
    }
} // namespace

ScalableRankInfoExchanger::ScalableRankInfoExchanger(s32 devLogicId, u32 devPhyId)
    : devLogicId_(devLogicId),
      devPhyId_(devPhyId)
{}

ScalableRankInfoExchanger::~ScalableRankInfoExchanger() { Release(); }

HcclResult ScalableRankInfoExchanger::SetupListen(const IpAddress& localIp, u32& meshPort, u32 serverPort)
{
    localIp_ = localIp;

    // 获取端口号
    TRY_CATCH_RETURN(meshPort = RankInfoUtils::DecideListenPort(devPhyId_, MESH_PORT_OFFSET););

    // 创建socket，启动监听
    bool whiteListDisable = EnvConfig::GetInstance().GetHostNicConfig().GetWhitelistDisable();
    SocketHandle hostSocketHandle = nullptr;
    TRY_CATCH_RETURN(hostSocketHandle = HostSocketHandleManager::GetInstance().Create(devPhyId_, localIp););
    CHK_PRT_RET(
        hostSocketHandle == nullptr,
        HCCL_ERROR(
            "[ScalableRankInfoExchanger::%s] create host socket handle failed, devPhyId[%u].", __func__, devPhyId_),
        HCCL_E_PTR);

    std::shared_ptr<Socket> listenSocket = nullptr;
    bool createSocketFailed = false;
    EXCEPTION_CATCH(
        (listenSocket = std::make_shared<Socket>(
             hostSocketHandle, localIp, meshPort, localIp, MESH_TAG_PREFIX + "_" + std::to_string(devPhyId_),
             SocketRole::SERVER, NicType::HOST_NIC_TYPE, whiteListDisable)),
        createSocketFailed = true);
    if (createSocketFailed) {
        TRY_CATCH_PRINT_ERROR(HostSocketHandleManager::GetInstance().Destroy(devPhyId_, localIp););
        HCCL_ERROR("[ScalableRankInfoExchanger::%s] create mesh listen socket failed.", __func__);
        return HCCL_E_MEMORY;
    }

    HcclResult listenRet = RankInfoUtils::ListenOrPreempt(devLogicId_, listenSocket, meshPort, serverPort);
    if (listenRet != HCCL_SUCCESS) {
        RankInfoUtils::ReleaseListenSocketResources(devLogicId_, devPhyId_, listenSocket, localIp, MESH_PORT_OFFSET);
        return listenRet;
    }

    if (listenSocket->GetListenPort() == 0 || meshPort == HCCL_INVALID_PORT) {
        HCCL_ERROR("[ScalableRankInfoExchanger::%s] mesh listen port setup failed, port[%u].", __func__, meshPort);
        RankInfoUtils::ReleaseListenSocketResources(devLogicId_, devPhyId_, listenSocket, localIp, MESH_PORT_OFFSET);
        return HCCL_E_INTERNAL;
    }
    meshListenSocket_ = listenSocket;
    HCCL_INFO(
        "[ScalableRankInfoExchanger::%s] mesh listen ready, port[%u], devPhyId[%u].", __func__, meshPort, devPhyId_);
    return HCCL_SUCCESS;
}

void ScalableRankInfoExchanger::SetInfo(const ScalableServerInfo& info) { info_ = info; }

HcclResult ScalableRankInfoExchanger::AddWhiteList(const ScalableServerInfo& info)
{
    if (meshListenSocket_ == nullptr || info.nRoot <= 1) {
        return HCCL_SUCCESS; // nRoot<=1 无 mesh 链路
    }
    std::vector<IpAddress> hostSocketWlist;
    if (!EnvConfig::GetInstance().GetHostNicConfig().GetWhitelistDisable()) {
        Whitelist::GetInstance().GetHostWhiteList(hostSocketWlist);
    }
    if (hostSocketWlist.empty()) {
        return HCCL_SUCCESS;
    }
    std::vector<RaSocketWhitelist> wlistInfo
        = BuildMeshWlistEntries(info, meshListenSocket_->GetListenPort(), hostSocketWlist);
    if (wlistInfo.empty()) {
        return HCCL_SUCCESS;
    }
    SocketHandle socketHandle = HostSocketHandleManager::GetInstance().Get(devPhyId_, localIp_);
    CHK_PRT_RET(
        socketHandle == nullptr,
        HCCL_ERROR("[ScalableRankInfoExchanger::%s] get host socket handle failed, devPhyId[%u].", __func__, devPhyId_),
        HCCL_E_PTR);
    TRY_CATCH_RETURN(HrtRaSocketWhiteListAdd(socketHandle, wlistInfo));
    HCCL_INFO(
        "[ScalableRankInfoExchanger::%s] mesh whitelist added, entries[%zu], rootIndex[%u], nRoot[%u].", __func__,
        wlistInfo.size(), info.rootIndex, info.nRoot);
    return HCCL_SUCCESS;
}

HcclResult ScalableRankInfoExchanger::DeleteWhiteList(const ScalableServerInfo& info) const
{
    if (meshListenSocket_ == nullptr || info.nRoot <= 1) {
        return HCCL_SUCCESS;
    }
    std::vector<IpAddress> hostSocketWlist;
    if (!EnvConfig::GetInstance().GetHostNicConfig().GetWhitelistDisable()) {
        Whitelist::GetInstance().GetHostWhiteList(hostSocketWlist);
    }
    if (hostSocketWlist.empty()) {
        return HCCL_SUCCESS;
    }
    std::vector<RaSocketWhitelist> wlistInfo
        = BuildMeshWlistEntries(info, meshListenSocket_->GetListenPort(), hostSocketWlist);
    if (wlistInfo.empty()) {
        return HCCL_SUCCESS;
    }
    SocketHandle socketHandle = HostSocketHandleManager::GetInstance().Get(devPhyId_, localIp_);
    if (socketHandle == nullptr) {
        return HCCL_SUCCESS;
    }
    TRY_CATCH_RETURN(HrtRaSocketWhiteListDel(socketHandle, wlistInfo));
    return HCCL_SUCCESS;
}

HcclResult ScalableRankInfoExchanger::MeshExchangeRankInfo(
    const RankTableInfo& localRankTable, const std::string& localFailedList, u32 totalRankNum,
    std::chrono::steady_clock::time_point acceptStartTime)
{
    HCCL_INFO(
        "[ScalableRankInfoExchanger::%s] start, nRoot[%u], rootIndex[%u].", __func__, info_.nRoot, info_.rootIndex);
    const u32 nRoot = info_.nRoot;
    CHK_PRT_RET(
        nRoot == 0 || info_.rootIndex >= nRoot,
        HCCL_ERROR(
            "[ScalableRankInfoExchanger::%s] invalid root count/index, nRoot[%u], rootIndex[%u]", __func__, nRoot,
            info_.rootIndex),
        HCCL_E_PARA);
    if (nRoot == 1) {
        HCCL_INFO("[ScalableRankInfoExchanger::%s] nRoot is 1, skip mesh exchange, local table is global.", __func__);
        return HCCL_SUCCESS;
    }
    CHK_PRT_RET(
        info_.meshInfos.size() != nRoot,
        HCCL_ERROR(
            "[ScalableRankInfoExchanger::%s] incomplete mesh endpoint list, size[%zu], nRoot[%u]", __func__,
            info_.meshInfos.size(), nRoot),
        HCCL_E_PARA);
    CHK_SMART_PTR_NULL(meshListenSocket_);
    for (const auto& meshInfo : info_.meshInfos) {
        CHK_PRT_RET(
            meshInfo.meshPort == 0 || meshInfo.meshPort == HCCL_INVALID_PORT || IsInvalidMeshIp(meshInfo.ip),
            HCCL_ERROR("[ScalableRankInfoExchanger::%s] invalid mesh info", __func__), HCCL_E_PARA);
    }
    BinaryStream stream;
    // 零连接（本组全失联）时，默认构造的空localRankTable也序列化
    CHK_RET(localRankTable.SerializeAllowEmpty(stream));
    localFailedList_ = localFailedList;
    totalRankNum_ = totalRankNum;
    partials_.assign(nRoot, std::vector<char>{});
    peerFailedLists_.assign(nRoot, std::string{});
    peerMeshStates_.assign(nRoot, MeshPeerState::PENDING);
    stream.Dump(partials_[info_.rootIndex]);
    peerFailedLists_[info_.rootIndex] = localFailedList_;
    meshRecvCount_.store(0);

    const s32 linkTimeOutSec = EnvConfig::GetInstance().GetSocketConfig().GetLinkTimeOut();
    const auto elapsedSinceAccept = std::chrono::steady_clock::now() - acceptStartTime;
    const s32 elapsedSec
        = static_cast<s32>(std::chrono::duration_cast<std::chrono::seconds>(elapsedSinceAccept).count());
    // mesh 截止 = acceptStart + linkTimeOut + MESH_LATE_ROOT_WAIT：所有 root 同一时刻截止，
    // 晚进 mesh 的 root（组内缺 rank 拖满建链超时）仍能与其他 root 交换
    const u32 timeoutSec = (linkTimeOutSec + static_cast<s32>(MESH_LATE_ROOT_WAIT) > elapsedSec) ?
                               static_cast<u32>(linkTimeOutSec + static_cast<s32>(MESH_LATE_ROOT_WAIT) - elapsedSec) :
                               MESH_LATE_ROOT_WAIT;
    return RunPeerExchange(timeoutSec);
}

HcclResult ScalableRankInfoExchanger::RunPeerExchange(u32 timeoutSec)
{
    HcclResult acceptRet = HCCL_SUCCESS;
    std::thread acceptThread;
    if (info_.rootIndex > 0) {
        ErrContextPub errorContext = hrtErrMGetErrorContextPub();
        EXCEPTION_CATCH(
            acceptThread = std::thread([this, &acceptRet, errorContext, timeoutSec] {
                hrtErrMSetErrorContextPub(errorContext);
                SetThreadName("Hccl_ScaleAcc");
                acceptRet = AcceptSmallerRoots(timeoutSec);
            }),
            return HCCL_E_MEMORY);
    }
    HcclResult connectRet = HCCL_E_INTERNAL;
    TRY_CATCH_PRINT_ERROR(connectRet = ConnectToLargerRoots(timeoutSec););
    if (acceptThread.joinable()) {
        acceptThread.join();
    }
    // 收发失败不退出，后续整合成失败列表，广播给每个rank
    if (acceptRet != HCCL_SUCCESS || connectRet != HCCL_SUCCESS || meshRecvCount_.load() != info_.nRoot - 1) {
        HCCL_WARNING(
            "[ScalableRankInfoExchanger::%s] mesh exchange incomplete, acceptRet[%d], connectRet[%d], received[%u], "
            "expected[%u], continue with received partials.",
            __func__, static_cast<int>(acceptRet), static_cast<int>(connectRet), meshRecvCount_.load(),
            info_.nRoot - 1);
    }
    HCCL_INFO(
        "[ScalableRankInfoExchanger::%s] end, nRoot[%u], rootIndex[%u], received[%u], expected[%u].", __func__,
        info_.nRoot, info_.rootIndex, meshRecvCount_.load(), info_.nRoot - 1);
    return HCCL_SUCCESS;
}

// 创建 socket 连接更大编号的 root
std::shared_ptr<Socket> ScalableRankInfoExchanger::MakeSocket(u32 peer)
{
    const u32 self = info_.rootIndex;
    const u32 serverPort = info_.meshInfos[peer].meshPort;
    const IpAddress peerIp(info_.meshInfos[peer].ip);
    auto handle = HostSocketHandleManager::GetInstance().Create(devPhyId_, localIp_);
    const bool disable = EnvConfig::GetInstance().GetHostNicConfig().GetWhitelistDisable();
    return std::make_shared<Socket>(
        handle, localIp_, serverPort, peerIp, BuildMeshTag(self, peer, serverPort, info_.meshIdentifier),
        SocketRole::CLIENT, NicType::HOST_NIC_TYPE, disable);
}

HcclResult ScalableRankInfoExchanger::ConnectToLargerRoots(u32 timeoutSec)
{
    const auto startTime = std::chrono::steady_clock::now();
    HcclResult failRet = HCCL_SUCCESS;
    TRY_CATCH_RETURN(for (u32 peer = info_.rootIndex + 1; peer < info_.nRoot; ++peer) {
        const u32 remainTimeSec = RemainingMeshWaitSeconds(startTime, timeoutSec);
        if (remainTimeSec == 0) {
            HCCL_ERROR(
                "[ScalableRankInfoExchanger::%s] mesh connect budget exhausted, peer[%u], my rootIndex[%u], nRoot[%u], "
                "timeout[%u s]",
                __func__, peer, info_.rootIndex, info_.nRoot, timeoutSec);
            if (failRet == HCCL_SUCCESS) {
                failRet = HCCL_E_TIMEOUT; // 剩余时间耗尽，后续对端必然同样失败，跳出
            }
            break;
        }
        const u32 perPeerSec = SliceMeshWaitSeconds(remainTimeSec, info_.nRoot - peer);
        HcclResult ret = HCCL_SUCCESS;
        std::shared_ptr<Socket> socket;
        EXCEPTION_CATCH(socket = MakeSocket(peer), socket = nullptr; ret = HCCL_E_INTERNAL);
        if (ret == HCCL_SUCCESS) {
            CHK_SMART_PTR_NULL(socket);
            MeshConnectSocketGuard socketGuard(socket, devPhyId_);
            SocketStatus status = SocketStatus::INVALID;
            EXCEPTION_CATCH(socket->Connect(); status = socket->GetStatus(perPeerSec), status = SocketStatus::INVALID);
            if (status == SocketStatus::OK) {
                EXCEPTION_CATCH(ret = ExchangePartial(*socket, peer, true), ret = HCCL_E_INTERNAL);
                if (ret != HCCL_SUCCESS) {
                    peerMeshStates_[peer] = MeshPeerState::EXCHANGE_FAILED;
                }
            } else if (
                status == SocketStatus::TIMEOUT || status == SocketStatus::CONNECTING
                || status == SocketStatus::INVALID) {
                peerMeshStates_[peer] = MeshPeerState::CONNECT_TIMEOUT;
                ret = HCCL_E_TIMEOUT;
            } else {
                peerMeshStates_[peer] = MeshPeerState::UNREACHABLE;
                ret = HCCL_E_TCP_CONNECT;
            }
        } else {
            peerMeshStates_[peer] = MeshPeerState::CONNECT_TIMEOUT;
        }
        if (ret != HCCL_SUCCESS) {
            HCCL_ERROR(
                "[ScalableRankInfoExchanger::%s] connect/exchange root[%u] failed, ret[%d], continue with next peer",
                __func__, peer, static_cast<int>(ret));
            if (failRet == HCCL_SUCCESS) {
                failRet = ret;
            }
        }
    });
    return failRet;
}

HcclResult ScalableRankInfoExchanger::AcceptSmallerRoots(u32 timeoutSec)
{
    HcclResult setRet = HrtSetDevice(devLogicId_);
    if (setRet != HCCL_SUCCESS) {
        HCCL_ERROR("[ScalableRankInfoExchanger::%s] HrtSetDevice failed, ret[%d].", __func__, static_cast<int>(setRet));
        return setRet;
    }
    HcclResult ret = AcceptSmallerRootsCore(timeoutSec);
    HcclResult resetRet = HrtResetDevice(devLogicId_);
    if (resetRet != HCCL_SUCCESS) {
        HCCL_ERROR(
            "[ScalableRankInfoExchanger::%s] HrtResetDevice failed, ret[%d].", __func__, static_cast<int>(resetRet));
    }
    return ret;
}

// 接受所有更小编号 root 的连接：单个对端失败记录后不退出，继续尝试后续对端
HcclResult ScalableRankInfoExchanger::AcceptSmallerRootsCore(u32 timeoutSec)
{
    const auto startTime = std::chrono::steady_clock::now();
    HcclResult failRet = HCCL_SUCCESS;
    TRY_CATCH_RETURN(for (u32 peer = 0; peer < info_.rootIndex; ++peer) {
        const u32 remainTimeSec = RemainingMeshWaitSeconds(startTime, timeoutSec);
        if (remainTimeSec == 0) {
            HCCL_ERROR(
                "[ScalableRankInfoExchanger::%s] mesh accept budget exhausted, peer[%u], my rootIndex[%u], "
                "timeout[%u s]",
                __func__, peer, info_.rootIndex, timeoutSec);
            if (failRet == HCCL_SUCCESS) {
                failRet = HCCL_E_TIMEOUT; // 剩余时间耗尽，后续对端必然同样失败，跳出
            }
            break;
        }
        const u32 perPeerSec = remainTimeSec;
        const auto tag = BuildMeshTag(peer, info_.rootIndex, meshListenSocket_->GetListenPort(), info_.meshIdentifier);
        std::shared_ptr<Socket> socket;
        HcclResult ret = HCCL_SUCCESS;
        EXCEPTION_CATCH(ret = meshListenSocket_->Accept(tag, socket, perPeerSec), ret = HCCL_E_INTERNAL);
        if (ret == HCCL_SUCCESS) {
            CHK_SMART_PTR_NULL(socket);
            MeshAcceptSocketGuard socketGuard(socket);
            EXCEPTION_CATCH(ret = ExchangePartial(*socket, peer, false), ret = HCCL_E_INTERNAL);
            if (ret != HCCL_SUCCESS) {
                peerMeshStates_[peer] = MeshPeerState::EXCHANGE_FAILED;
            }
        } else {
            peerMeshStates_[peer] = MeshPeerState::CONNECT_TIMEOUT;
        }
        if (ret != HCCL_SUCCESS) {
            HCCL_ERROR(
                "[ScalableRankInfoExchanger::%s] accept/exchange root[%u] failed, ret[%d], continue with next peer",
                __func__, peer, static_cast<int>(ret));
            if (failRet == HCCL_SUCCESS) {
                failRet = ret;
            }
        }
    });
    return failRet;
}

HcclResult ScalableRankInfoExchanger::ExchangePartial(Socket& socket, u32 peer, bool sendFirst)
{
    // 连接方先发后收，接受方先收后发
    if (sendFirst) {
        CHK_RET(SendPartial(socket));
        CHK_RET(RecvPartial(socket, peer));
    } else {
        CHK_RET(RecvPartial(socket, peer));
        CHK_RET(SendPartial(socket));
    }
    meshRecvCount_.fetch_add(1);
    return HCCL_SUCCESS;
}

HcclResult ScalableRankInfoExchanger::SendPartial(Socket& socket) const
{
    const u32 self = info_.rootIndex;
    const auto& data = partials_[self];
    CHK_PRT_RET(
        data.size() > MAX_BUFFER_LEN,
        HCCL_ERROR("[ScalableRankInfoExchanger::%s] invalid local partial size[%zu]", __func__, data.size()),
        HCCL_E_PARA);
    CHK_PRT_RET(
        localFailedList_.size() > MAX_MESH_FAILED_LIST_LEN,
        HCCL_ERROR(
            "[ScalableRankInfoExchanger::%s] invalid local failed list size[%zu]", __func__, localFailedList_.size()),
        HCCL_E_PARA);
    CHK_PRT_RET(
        !socket.Send(&self, sizeof(self)),
        HCCL_ERROR("[ScalableRankInfoExchanger::%s] send root index failed", __func__), HCCL_E_NETWORK);
    SocketAgent agent(&socket);
    CHK_RET(agent.SendMsg(data.data(), data.size()));

    const u64 failedLen = localFailedList_.size();
    CHK_PRT_RET(
        !socket.Send(&failedLen, sizeof(failedLen)),
        HCCL_ERROR("[ScalableRankInfoExchanger::%s] send failed list length failed", __func__), HCCL_E_NETWORK);
    if (failedLen == 0) {
        return HCCL_SUCCESS; // 空的失败列表只发长度0，不发内容
    }
    CHK_PRT_RET(
        !socket.Send(localFailedList_.data(), static_cast<u32>(failedLen)),
        HCCL_ERROR("[ScalableRankInfoExchanger::%s] send failed list failed", __func__), HCCL_E_NETWORK);
    return HCCL_SUCCESS;
}

HcclResult ScalableRankInfoExchanger::RecvPartial(Socket& socket, u32 peer)
{
    u32 source = SCALABLE_INVALID_INDEX;
    u64 size = 0;
    CHK_PRT_RET(
        !socket.Recv(&source, sizeof(source)),
        HCCL_ERROR("[ScalableRankInfoExchanger::%s] recv root index failed", __func__), HCCL_E_NETWORK);
    CHK_PRT_RET(
        peer >= partials_.size() || source != peer || peer == info_.rootIndex || !partials_[peer].empty(),
        HCCL_ERROR(
            "[ScalableRankInfoExchanger::%s] unexpected/duplicate root index[%u], expected[%u]", __func__, source,
            peer),
        HCCL_E_PARA);
    CHK_PRT_RET(
        !socket.Recv(&size, sizeof(size)), HCCL_ERROR("[ScalableRankInfoExchanger::%s] recv length failed", __func__),
        HCCL_E_NETWORK);
    CHK_PRT_RET(
        size == 0 || size > MAX_BUFFER_LEN,
        HCCL_ERROR(
            "[ScalableRankInfoExchanger::%s] invalid partial length[%llu]", __func__,
            static_cast<unsigned long long>(size)),
        HCCL_E_PARA);
    std::vector<char> data(static_cast<size_t>(size));
    CHK_PRT_RET(
        !socket.Recv(data.data(), static_cast<u32>(size)),
        HCCL_ERROR("[ScalableRankInfoExchanger::%s] recv partial failed", __func__), HCCL_E_NETWORK);
    std::string failedList;
    CHK_RET(RecvMeshFailedListSegment(socket, peer, failedList));
    partials_[peer] = std::move(data);
    peerFailedLists_[peer] = std::move(failedList);
    return HCCL_SUCCESS;
}

// 合并各root子表为全局表，聚合各组失败列表，有root失联则反推失联组的rankid区间
HcclResult ScalableRankInfoExchanger::MergePartials(RankTableInfo& rankTable, std::string& failedList)
{
    HCCL_INFO(
        "[ScalableRankInfoExchanger::%s] start, nRoot[%u], rootIndex[%u].", __func__, info_.nRoot, info_.rootIndex);
    const u32 nRoot = info_.nRoot;
    CHK_PRT_RET(
        nRoot == 0 || info_.rootIndex >= nRoot,
        HCCL_ERROR(
            "[ScalableRankInfoExchanger::%s] invalid root count/index, nRoot[%u], rootIndex[%u]", __func__, nRoot,
            info_.rootIndex),
        HCCL_E_PARA);
    if (nRoot == 1) {
        HCCL_INFO("[ScalableRankInfoExchanger::%s] nRoot is 1, keep local table.", __func__);
        return HCCL_SUCCESS;
    }
    CHK_PRT_RET(
        partials_.size() < nRoot || peerFailedLists_.size() < nRoot || peerMeshStates_.size() < nRoot,
        HCCL_ERROR(
            "[ScalableRankInfoExchanger::%s] exchange state not ready, partials[%zu], failedLists[%zu], states[%zu], "
            "nRoot[%u]",
            __func__, partials_.size(), peerFailedLists_.size(), peerMeshStates_.size(), nRoot),
        HCCL_E_INTERNAL);
    std::string globalFailedList;
    CHK_RET(BuildGlobalFailedList(globalFailedList));
    RankTableInfo merged{};
    CHK_RET(BuildMergedRankTable(merged));
    rankTable = std::move(merged);
    failedList = std::move(globalFailedList);
    HCCL_INFO(
        "[ScalableRankInfoExchanger::%s] end, nRoot[%u], rankCount[%u], failedListSize[%zu].", __func__, nRoot,
        rankTable.rankCount, failedList.size());
    return HCCL_SUCCESS;
}

// 拼接所有在场子表，按 rankId 排序
HcclResult ScalableRankInfoExchanger::BuildMergedRankTable(RankTableInfo& merged) const
{
    const u32 nRoot = info_.nRoot;
    bool hasMerged = false;
    for (u32 i = 0; i < nRoot; ++i) {
        if (partials_[i].empty()) {
            continue;
        }
        BinaryStream stream(partials_[i]);
        RankTableInfo peerTable(stream);
        CHK_PRT_RET(
            peerTable.rankCount != peerTable.ranks.size(),
            HCCL_ERROR("[ScalableRankInfoExchanger::%s] rank count mismatch from root[%u]", __func__, i),
            HCCL_E_INTERNAL);
        if (!hasMerged) {
            merged = peerTable;
            hasMerged = true;
        } else {
            merged.ranks.insert(merged.ranks.end(), peerTable.ranks.begin(), peerTable.ranks.end());
            merged.rankCount += peerTable.rankCount;
        }
    }
    std::sort(merged.ranks.begin(), merged.ranks.end(), [](const hccl::NewRankInfo& lhs, const hccl::NewRankInfo& rhs) {
        return lhs.rankId < rhs.rankId;
    });
    return HCCL_SUCCESS;
}

HcclResult ScalableRankInfoExchanger::BuildGlobalFailedList(std::string& globalFailedList) const
{
    const u32 nRoot = info_.nRoot;
    std::vector<u32> absentRoots;
    std::string unknownRoots;
    globalFailedList.clear();
    for (u32 i = 0; i < nRoot; ++i) {
        if (partials_[i].empty()) { // 存在失联的root
            if (i != info_.rootIndex) {
                if (peerMeshStates_[i] == MeshPeerState::UNREACHABLE) {
                    absentRoots.push_back(i);
                } else {
                    AppendFailedIdSegment(unknownRoots, i, i);
                }
            }
            continue;
        }
        if (!peerFailedLists_[i].empty()) { // root组里存在失联的rank
            if (!globalFailedList.empty()) {
                globalFailedList += ',';
            }
            globalFailedList += peerFailedLists_[i];
        }
    }
    if (!unknownRoots.empty()) {
        HCCL_WARNING(
            "[ScalableRankInfoExchanger::%s] exchange incomplete with roots[%s], their group status is unknown, skip "
            "whole-group inference to avoid false failed list.",
            __func__, unknownRoots.c_str());
    }
    FillAbsentRootRankIds(absentRoots, globalFailedList);
    return HCCL_SUCCESS;
}

// 失联root按分组策略反推其组内rankId区间，加入全局失败列表
void ScalableRankInfoExchanger::FillAbsentRootRankIds(
    const std::vector<u32>& absentRoots, std::string& globalFailedList) const
{
    if (absentRoots.empty()) {
        return;
    }
    const RootGroupStrategy* strategy = GetRootGroupStrategy();
    if (strategy == nullptr || totalRankNum_ == 0 || totalRankNum_ < info_.nRoot
        || strategy->firstRankFromRoot(totalRankNum_, info_.nRoot, info_.rootIndex) != info_.groupFirstRank
        || strategy->nRankFromRoot(totalRankNum_, info_.nRoot, info_.rootIndex) != info_.groupSize) {
        HCCL_WARNING(
            "[ScalableRankInfoExchanger::%s] cannot infer absent rank ids, absentRootNum[%zu], nRoot[%u], "
            "totalRankNum[%u], localGroupFirstRank[%u], localGroupSize[%u].",
            __func__, absentRoots.size(), info_.nRoot, totalRankNum_, info_.groupFirstRank, info_.groupSize);
        return;
    }
    std::string absentRootList;
    std::string inferredRanges;
    for (u32 rootIndex : absentRoots) {
        const u32 first = strategy->firstRankFromRoot(totalRankNum_, info_.nRoot, rootIndex);
        const u32 nRank = strategy->nRankFromRoot(totalRankNum_, info_.nRoot, rootIndex);
        if (nRank == 0) {
            continue;
        }
        const u32 last = first + nRank - 1;
        if (last < first) {
            HCCL_WARNING(
                "[ScalableRankInfoExchanger::%s] inferred range wraps around, rootIndex[%u], first[%u], nRank[%u], "
                "skip it.",
                __func__, rootIndex, first, nRank);
            continue;
        }
        AppendFailedIdSegment(globalFailedList, first, last);
        AppendFailedIdSegment(absentRootList, rootIndex, rootIndex);
        AppendFailedIdSegment(inferredRanges, first, last);
    }
    // 全局失败列表可能超长，此处不打印
    HCCL_WARNING(
        "[ScalableRankInfoExchanger::%s] absent roots[%s], inferred group rank id ranges[%s], appended to global "
        "failed list.",
        __func__, absentRootList.c_str(), inferredRanges.c_str());
}

void ScalableRankInfoExchanger::Release()
{
    TRY_CATCH_PRINT_ERROR((void)DeleteWhiteList(info_););

    if (meshListenSocket_ != nullptr) {
        TRY_CATCH_PRINT_ERROR(RankInfoUtils::ReleaseListenSocketResources(
                                  devLogicId_, devPhyId_, meshListenSocket_, localIp_, MESH_PORT_OFFSET););
        meshListenSocket_.reset();
    }
    partials_.clear();
    peerFailedLists_.clear();
    peerMeshStates_.clear();
    localFailedList_.clear();
    totalRankNum_ = 0;
}

} // namespace Hccl
