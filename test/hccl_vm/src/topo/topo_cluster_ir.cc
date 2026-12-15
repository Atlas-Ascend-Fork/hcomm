/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>

#include "topo_cluster_ir.h"

// HOST层链路(及servers_info host EID)的源地址: 按"每模拟server一个回环IPv4"派生,
// 规则 127.(1+superPodId).(serverId/256).(serverId%256), 同一server的所有rank取同一值.
//
// 为什么不能用真实宿主IP(旧实现 GetLocalHostIp): hcomm RsConnectBindClient(rs_socket.c:1332)
// 对每条client腿做 bind(本端addr, port=0), 内核临时口池按源IP独立且容量约 ip_local_port_range
// (本机32768-60999≈28232). 真机一server只8卡, 单IP最多承担8xchannel条腿(实测256x8=2048,
// 余量13.8倍)故永不打穿; 而共置仿真把一个进程伪装成N台机器却共用一个宿主IP, 512卡时
// 512x256=131072条腿挤同一池, 第28219条起 bind 返回 EADDRINUSE(98)——rs_epoll.c:662 bind
// 失败即置 RS_CONN_STATE_ERR 不重试, 建链直接失败.
// 改为按server分源IP后, 每池负载与真机同构, 从根上消除该问题(实测12500个假IP x2048条
// 并发bind零失败, 支持10w卡). 段2编码superPodId(0-255), 段3-4编码superpod内server序号(0-65535),
// 二维取值域255 x 65536 ≈ 1670万个server身份: 现有配置上限 super_node_num=80 且
// server_id 为 superpod 内序号(见 server_list 的 super_pod_id/id_range), 取值远小于该值域,
// 不同 superpod 的同序号 server 靠段2天然区分, 无需引入全局 server 计数器.
//
// 无需 ip addr add: 127.0.0.0/8 整体已在内核 local 路由表, 任意该段地址皆可bind;
// 段2从1起避开 lo 默认地址 127.0.0.1; 地址数值>=0x7F000000 不进 hcomm vnic 表
// (RsSocketNodeid2vnic 仅改写 nodeId<128), 不会误命中 vnic 改写路径;
// HOST数据面腿只 bind+connect 不 listen(Socket::Connect 对SERVER角色直接return),
// 故同server多rank共用一个假IP不存在监听口互撞.
std::string SimServerHostIp(uint32_t superPodId, uint32_t serverId)
{
    return "127." + std::to_string(1 + (superPodId % 256)) + "." + std::to_string((serverId / 256) % 256) + "."
           + std::to_string(serverId % 256);
}

LinkType ParseLinkType(const std::string& str)
{
    if (str == "PEER2PEER") {
        return LinkType::PEER2PEER;
    }
    if (str == "PEER2NET") {
        return LinkType::PEER2NET;
    }
    return LinkType::UNKNOWN;
}

std::string LinkTypeToString(LinkType type)
{
    switch (type) {
        case LinkType::PEER2PEER:
            return "PEER2PEER";
        case LinkType::PEER2NET:
            return "PEER2NET";
        default:
            return "UNKNOWN";
    }
}

TopoType ParseTopoType(const std::string& str)
{
    if (str == "1DMESH") {
        return TopoType::MESH_1D;
    }
    if (str == "2DMESH") {
        return TopoType::MESH_2D;
    }
    if (str == "CLOS") {
        return TopoType::CLOS;
    }
    if (str == "RING") {
        return TopoType::RING;
    }
    return TopoType::UNKNOWN;
}

std::string TopoTypeToString(TopoType type)
{
    switch (type) {
        case TopoType::MESH_1D:
            return "1DMESH";
        case TopoType::MESH_2D:
            return "2DMESH";
        case TopoType::CLOS:
            return "CLOS";
        case TopoType::RING:
            return "RING";
        default:
            return "UNKNOWN";
    }
}

Protocol ParseProtocol(const std::string& str)
{
    if (str == "UB_CTP") {
        return Protocol::UB_CTP;
    }
    if (str == "UB_MEM") {
        return Protocol::UB_MEM;
    }
    if (str == "UB_TP") {
        return Protocol::UB_TP;
    }
    if (str == "UBG") {
        return Protocol::UBG;
    }
    if (str == "UBOE") {
        return Protocol::UBOE;
    }
    if (str == "ROCE") {
        return Protocol::ROCE;
    }
    return Protocol::UNKNOWN;
}

std::string ProtocolToString(Protocol proto)
{
    switch (proto) {
        case Protocol::UB_CTP:
            return "UB_CTP";
        case Protocol::UB_MEM:
            return "UB_MEM";
        case Protocol::UB_TP:
            return "UB_TP";
        case Protocol::UBG:
            return "UBG";
        case Protocol::UBOE:
            return "UBOE";
        case Protocol::ROCE:
            return "ROCE";
        default:
            return "UNKNOWN";
    }
}

Position ParsePosition(const std::string& str)
{
    if (str == "DEVICE") {
        return Position::DEVICE;
    }
    if (str == "HOST") {
        return Position::HOST;
    }
    return Position::UNKNOWN;
}

std::string PositionToString(Position pos)
{
    switch (pos) {
        case Position::DEVICE:
            return "DEVICE";
        case Position::HOST:
            return "HOST";
        default:
            return "UNKNOWN";
    }
}

SimDevType ParseDevType(const std::string& str)
{
    if (str == "ascend950" || str == "ASCEND950" || str == "950") {
        return SimDevType::DEV_TYPE_950;
    }
    if (str == "ascend910B" || str == "ASCEND910B" || str == "910B") {
        return SimDevType::DEV_TYPE_910B;
    }
    if (str == "ascend910C" || str == "ASCEND910C" || str == "910C") {
        return SimDevType::DEV_TYPE_910C;
    }
    if (str == "ascend910D" || str == "ASCEND910D" || str == "910D") {
        return SimDevType::DEV_TYPE_910D;
    }
    return SimDevType::UNKNOWN;
}

std::string DevTypeToString(SimDevType type)
{
    switch (type) {
        case SimDevType::DEV_TYPE_950:
            return "ASCEND950";
        case SimDevType::DEV_TYPE_910B:
            return "ASCEND910B";
        case SimDevType::DEV_TYPE_910C:
            return "ASCEND910C";
        case SimDevType::DEV_TYPE_910D:
            return "ASCEND910D";
        default:
            return "UNKNOWN";
    }
}

std::vector<const Port*> Device::GetPortsByLayer(int layer) const
{
    std::vector<const Port*> result;
    for (const auto& p : ports) {
        if (p.layer == layer) {
            result.push_back(&p);
        }
    }
    return result;
}

std::vector<const Port*> Device::GetPortsByLinkType(LinkType type) const
{
    std::vector<const Port*> result;
    for (const auto& p : ports) {
        if (p.linkType == type) {
            result.push_back(&p);
        }
    }
    return result;
}

std::vector<const Port*> Device::GetPortsByPlane(const std::string& pid) const
{
    std::vector<const Port*> result;
    for (const auto& p : ports) {
        if (p.planeId == pid) {
            result.push_back(&p);
        }
    }
    return result;
}

const Port* Device::GetPort(const std::string& pid) const
{
    for (const auto& p : ports) {
        if (p.portId == pid) {
            return &p;
        }
    }
    return nullptr;
}

const Device* Board::GetDevice(int localId) const
{
    for (const auto& d : devices) {
        if (d.localId == localId) {
            return &d;
        }
    }
    return nullptr;
}

const Link* Board::GetLink(const std::string& lid) const
{
    for (const auto& l : links) {
        if (l.linkId == lid) {
            return &l;
        }
    }
    return nullptr;
}

std::vector<const Link*> Board::GetLinksByLayer(int layer) const
{
    std::vector<const Link*> result;
    for (const auto& l : links) {
        if (l.netLayer == layer) {
            result.push_back(&l);
        }
    }
    return result;
}

std::vector<const Link*> Board::GetLinksByType(LinkType type) const
{
    std::vector<const Link*> result;
    for (const auto& l : links) {
        if (l.linkType == type) {
            result.push_back(&l);
        }
    }
    return result;
}

std::vector<const Link*> Board::GetDeviceLinks(int localId) const
{
    std::vector<const Link*> result;
    for (const auto& l : links) {
        if (l.sideA.localId == localId || l.sideB.localId == localId) {
            result.push_back(&l);
        }
    }
    return result;
}

const Board* Server::GetBoard(int boardId) const
{
    for (const auto& b : boards) {
        if (b.boardId == boardId) {
            return &b;
        }
    }
    return nullptr;
}

Board* Server::GetMutableBoard(int boardId)
{
    for (auto& b : boards) {
        if (b.boardId == boardId) {
            return &b;
        }
    }
    return nullptr;
}

int Server::GetDeviceCount() const
{
    int count = 0;
    for (const auto& b : boards) {
        count += b.GetDeviceCount();
    }
    return count;
}

int Server::GetLinkCount() const
{
    int count = 0;
    for (const auto& b : boards) {
        count += b.GetLinkCount();
    }
    return count;
}

const Server* SuperPod::GetServer(int serverId) const
{
    for (const auto& s : servers) {
        if (s.serverId == serverId) {
            return &s;
        }
    }
    return nullptr;
}

int SuperPod::GetTotalDeviceCount() const
{
    int count = 0;
    for (const auto& s : servers) {
        count += s.GetDeviceCount();
    }
    return count;
}

int SuperPod::GetTotalBoardCount() const
{
    int count = 0;
    for (const auto& s : servers) {
        count += s.GetBoardCount();
    }
    return count;
}

const SuperPod* Network::GetSuperPod(int superPodId) const
{
    for (const auto& sp : superPods) {
        if (sp.superPodId == superPodId) {
            return &sp;
        }
    }
    return nullptr;
}

const Server* Network::GetServer(int superPodId, int serverId) const
{
    const SuperPod* sp = GetSuperPod(superPodId);
    if (sp) {
        return sp->GetServer(serverId);
    }
    return nullptr;
}

const Board* Network::GetBoard(int superPodId, int serverId, int boardId) const
{
    const Server* srv = GetServer(superPodId, serverId);
    if (srv) {
        return srv->GetBoard(boardId);
    }
    return nullptr;
}

std::vector<const Device*> Network::GetAllDevices() const
{
    std::vector<const Device*> result;
    for (const auto& sp : superPods) {
        for (const auto& srv : sp.servers) {
            for (const auto& board : srv.boards) {
                for (const auto& dev : board.devices) {
                    result.push_back(&dev);
                }
            }
        }
    }
    return result;
}

std::vector<const Port*> Network::GetAllPortsByLayer(int layer) const
{
    std::vector<const Port*> result;
    for (const auto& sp : superPods) {
        for (const auto& srv : sp.servers) {
            for (const auto& board : srv.boards) {
                for (const auto& dev : board.devices) {
                    auto ports = dev.GetPortsByLayer(layer);
                    result.insert(result.end(), ports.begin(), ports.end());
                }
            }
        }
    }
    return result;
}

std::vector<const Port*> Network::GetAllPortsByLinkType(LinkType type) const
{
    std::vector<const Port*> result;
    for (const auto& sp : superPods) {
        for (const auto& srv : sp.servers) {
            for (const auto& board : srv.boards) {
                for (const auto& dev : board.devices) {
                    auto ports = dev.GetPortsByLinkType(type);
                    result.insert(result.end(), ports.begin(), ports.end());
                }
            }
        }
    }
    return result;
}

std::vector<const Link*> Network::GetAllLinksByType(LinkType type) const
{
    std::vector<const Link*> result;
    for (const auto& sp : superPods) {
        for (const auto& srv : sp.servers) {
            for (const auto& board : srv.boards) {
                auto links = board.GetLinksByType(type);
                result.insert(result.end(), links.begin(), links.end());
            }
        }
    }
    return result;
}

int Network::GetTotalDeviceCount() const
{
    int count = 0;
    for (const auto& sp : superPods) {
        count += sp.GetTotalDeviceCount();
    }
    return count;
}

int Network::GetTotalLinkCount() const
{
    int count = 0;
    for (const auto& sp : superPods) {
        for (const auto& srv : sp.servers) {
            count += srv.GetLinkCount();
        }
    }
    return count;
}

int Network::GetTotalBoardCount() const
{
    int count = 0;
    for (const auto& sp : superPods) {
        count += sp.GetTotalBoardCount();
    }
    return count;
}

ParseStatus Network::BuildIndexes()
{
    deviceIndex.clear();
    eidIndex.clear();
    for (const auto& sp : superPods) {
        for (const auto& srv : sp.servers) {
            for (const auto& board : srv.boards) {
                for (const auto& dev : board.devices) {
                    deviceIndex[dev.deviceId].push_back(std::make_tuple(sp.superPodId, srv.serverId, board.boardId));
                    for (const auto& port : dev.ports) {
                        if (!port.eid.empty()) {
                            eidIndex[port.eid].push_back(
                                std::make_tuple(sp.superPodId, srv.serverId, board.boardId, dev.localId));
                        }
                    }
                }
            }
        }
    }
    return ParseStatus::OK;
}
