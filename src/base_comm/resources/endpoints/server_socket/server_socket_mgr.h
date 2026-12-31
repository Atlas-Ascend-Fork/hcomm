/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SERVER_SOCKET_MGR_H
#define SERVER_SOCKET_MGR_H
#include <mutex>
#include <unordered_map>
#include <vector>
#include "hccl/hccl_res.h"
// Orion
#include "socket/socket.h"
#include "virtual_topo.h"
#include "socket_config.h"
#include "socket_manager.h"
#include "orion_adapter_rts.h"
#include "socket_handle_manager.h"
#include "host_socket_handle_manager.h"

namespace hcomm {

class ServerSocketMgr {
public:
    ServerSocketMgr()
    {
        // Ensure that (Host)SocketHandleManager destruct after the destruction of device/host ServerSocketMap_.
        (void)Hccl::SocketHandleManager::GetInstance();
        (void)Hccl::HostSocketHandleManager::GetInstance();
    };
    ServerSocketMgr(const ServerSocketMgr&) = delete;
    ServerSocketMgr& operator=(const ServerSocketMgr&) = delete;
    ServerSocketMgr(ServerSocketMgr&&) = delete;
    ServerSocketMgr& operator=(ServerSocketMgr&&) = delete;

    ~ServerSocketMgr() {};

    // 间接调用 legacy SocketManager::ServerInitAll（设备侧监听预创建）
    HcclResult ServerInitAll(hccl::NewRankInfo& rankInfo) const;

    HcclResult ServerSocketStartListen(
        const Hccl::PortData& localPort, const Hccl::NicType nicType, const uint32_t devPhyId, uint32_t* port);
    HcclResult
    ServerSocketStopListen(const Hccl::PortData& localPort, const Hccl::NicType nicType, const uint32_t port);
    void DeInit(u32 devPhyId);

    HcclResult GetServerSocket(
        const Hccl::PortData& localPort, const Hccl::NicType nicType, const uint32_t port,
        std::shared_ptr<Hccl::Socket>& serverSocket);
    HcclResult AddWhiteList(
        const Hccl::PortData& localPort, const Hccl::NicType nicType, const uint32_t devPhyId, const std::string& tag,
        uint32_t connLimit);
    HcclResult DeleteWhiteList(
        const Hccl::PortData& localPort, const Hccl::NicType nicType, const uint32_t devPhyId, const std::string& tag,
        uint32_t connLimit);
    // 登记 host 抢占监听（ListenPreempt 自建 socket）供跨实例共享：同 (PortData, 端口) 已登记则复用
    bool RegisterHostListen(
        const Hccl::PortData& portData, std::shared_ptr<Hccl::Socket>& listenSocket, uint32_t& registeredPort);

private:
    HcclResult DeviceSocketListen(const Hccl::PortData& localPort, const uint32_t devPhyId, uint32_t* port);
    HcclResult HostSocketListen(const Hccl::PortData& localPort, const uint32_t devPhyId, uint32_t* port);
    HcclResult DeviceSocketStopListen(const Hccl::PortData& localPort, const uint32_t port);
    HcclResult HostSocketStopListen(const Hccl::PortData& localPort, const uint32_t port);
    HcclResult
    ListenSocketIfNeeded(Hccl::Socket* serverSocket, bool isListen, uint32_t& actualPort, uint32_t* outPort) const;
    HcclResult DeInitCompatServerIfListening(const Hccl::PortData& localPort, const uint32_t port);
    void DeInitDeviceSockets(u32 devPhyId);
    void DeInitHostSockets(u32 devPhyId);
    HcclResult GetSocketHandle(
        const Hccl::PortData& localPort, const Hccl::NicType nicType, const uint32_t devPhyId,
        Hccl::SocketHandle& socketHandle) const;
    std::vector<Hccl::RaSocketWhitelist> BuildWhiteList(const std::string& tag, uint32_t connLimit);

    // PortData : {ListenPort : {Socket, Count}}
    std::unordered_map<Hccl::PortData, std::unordered_map<uint32_t, std::pair<std::shared_ptr<Hccl::Socket>, uint32_t>>>
        deviceServerSocketMap_{};
    std::unordered_map<Hccl::PortData, std::unordered_map<uint32_t, std::pair<std::shared_ptr<Hccl::Socket>, uint32_t>>>
        hostServerSocketMap_{};
    std::unique_ptr<Hccl::SocketManager> socketMgrCompat_;
    std::mutex hostMutex_{};
    std::mutex deviceMutex_{};
};

// 进程级唯一实例（EndpointProcMgr 值成员）访问器；定义在 server_socket_mgr.cc
ServerSocketMgr& GetServerSocketMgr();

} // namespace hcomm

#endif // SERVER_SOCKET_MGR_H
