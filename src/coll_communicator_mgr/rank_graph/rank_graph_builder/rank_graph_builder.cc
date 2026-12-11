/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <array>
#include <chrono>
#include <string_view>
#include "rank_graph_builder.h"
#include "detour_service.h"
#include "json/json_api.h"
#include "phy_topo_builder.h"
#include "net_layer_config.h"

namespace Hccl {

using namespace std;

// peer 与 fabric 之间的 hop 数（peer 经 fabric 一跳到达 = 2 hop）
constexpr u32 PEER2NET_LINK_HOP = 2;
constexpr std::string_view PCIE_PLANE_PREFIX = "pcie:";

namespace {
    // 带缓存的vnic查询：底层 HrtRaSocketGetVnicIpInfos 已按 targetDeviceId 做进程级缓存，但每次进入仍需持锁
    // 并打印INFO日志；本层按 (localDeviceId,targetDeviceId) 再缓存一层以消除该开销。
    // vnicIpCache为空时保持原直查行为；查询失败沿原异常路径抛出且不写缓存（两层缓存键不同，勿互相删除）
    IpAddress QueryVnicIp(u32 localDeviceId, u32 targetDeviceId, std::map<std::uint64_t, IpAddress>* vnicIpCache)
    {
        const std::uint64_t cacheKey = (static_cast<std::uint64_t>(localDeviceId) << 32) | targetDeviceId;
        if (vnicIpCache != nullptr) {
            auto it = vnicIpCache->find(cacheKey);
            if (it != vnicIpCache->end()) {
                return it->second;
            }
        }
        IpAddress vnicIp;
        HrtRaSocketGetVnicIpInfos(localDeviceId, DeviceIdType::DEVICE_ID_TYPE_PHY_ID, targetDeviceId, vnicIp);
        if (vnicIpCache != nullptr) {
            vnicIpCache->emplace(cacheKey, vnicIp);
        }
        return vnicIp;
    }
} // namespace

unique_ptr<RankGraph> RankGraphBuilder::Build(const string& ranktableM, const string& topoPath, RankId myRank)
{
    // 计时范围：Build 入口的 topo 构建 + ranktable JSON 解析；不含文件读取/CRC 与 BuildRankGraph。
    const auto topoAndParseStart = std::chrono::steady_clock::now();
    CHK_RET_THROW(
        InternalException, StringFormat("[RankGraphBuilder][%s] hccl::PhyTopoBuilder Build failed", __func__),
        hccl::PhyTopoBuilder::GetInstance().Build(topoPath));
    topoInfo_ = hccl::PhyTopoBuilder::GetInstance().GetTopoInfo();

    RankTableInfo rankTableInfo;
    CHK_RET_THROW(
        InvalidParamsException, StringFormat("[RankGraphBuilder][%s] ranktable parse failed", __func__),
        hccl::ParseRankTableInfoJson(ranktableM, rankTableInfo));
    const double topoAndParseCostMs
        = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - topoAndParseStart).count();
    const double jsonSizeMb = static_cast<double>(ranktableM.size()) / (1024.0 * 1024.0);
    HCCL_RUN_INFO(
        "[%s] ranktable prepared, size[%.3fMB], rankSize[%zu], topoAndParseCost[%.3f]ms", __func__, jsonSizeMb,
        rankTableInfo.ranks.size(), topoAndParseCostMs);
    rankTable_ = make_unique<RankTableInfo>(std::move(rankTableInfo));

    this->myRank_ = myRank;
    HcclResult graphRet = BuildRankGraph(false);
    CHK_PRT_THROW(
        graphRet == HcclResult::HCCL_E_PARA, HCCL_ERROR("[RankGraphBuilder] BuildRankGraph failed, ret[%d]", graphRet),
        InvalidParamsException, "BuildRankGraph failed with param error");
    CHK_PRT_THROW(
        graphRet != HcclResult::HCCL_SUCCESS, HCCL_ERROR("[RankGraphBuilder] BuildRankGraph failed, ret[%d]", graphRet),
        InternalException, "BuildRankGraph failed with internal error");

    HCCL_INFO("[RankGraphBuilder] Build VirtualTopo success!");
    // 优化：超大图全量Dump构造Describe大字符串，日志级别不满足时直接跳过
    if (UNLIKELY(HcclCheckLogLevel(DLOG_DEBUG))) {
        rankGraph_->Dump();
    }
    return std::move(rankGraph_);
}

unique_ptr<RankGraph> RankGraphBuilder::Build(const RankTableInfo& ranktable, const string& topoPath, RankId myRank)
{
    CHK_RET_THROW(
        InternalException, StringFormat("[RankGraphBuilder][%s] hccl::PhyTopoBuilder Build failed", __func__),
        hccl::PhyTopoBuilder::GetInstance().Build(topoPath));
    topoInfo_ = hccl::PhyTopoBuilder::GetInstance().GetTopoInfo();
    rankTable_ = make_unique<RankTableInfo>(ranktable);

    myRank_ = myRank;
    HcclResult graphRet = BuildRankGraph(true);
    CHK_PRT_THROW(
        graphRet == HcclResult::HCCL_E_PARA, HCCL_ERROR("[RankGraphBuilder] BuildRankGraph failed, ret[%d]", graphRet),
        InvalidParamsException, "BuildRankGraph failed with param error");
    CHK_PRT_THROW(
        graphRet != HcclResult::HCCL_SUCCESS, HCCL_ERROR("[RankGraphBuilder] BuildRankGraph failed, ret[%d]", graphRet),
        InternalException, "BuildRankGraph failed with internal error");

    HCCL_INFO("[RankGraphBuilder] Build VirtualTopo success!");
    // 优化：超大图全量Dump构造Describe大字符串，日志级别不满足时直接跳过
    if (UNLIKELY(HcclCheckLogLevel(DLOG_DEBUG))) {
        rankGraph_->Dump();
    }
    return std::move(rankGraph_);
}

const hccl::RankLevelInfo&
RankGraphBuilder::GetRankLevelInfoByNetLayer(const hccl::NewRankInfo& rankInfo, u32 netLayer) const
{
    auto it = std::find_if(
        rankInfo.rankLevelInfos.begin(), rankInfo.rankLevelInfos.end(),
        [netLayer](const hccl::RankLevelInfo& levelInfo) {
            return levelInfo.netLayer == netLayer;
        });
    CHK_PRT_THROW(
        it == rankInfo.rankLevelInfos.end(),
        HCCL_ERROR(
            "[RankGraphBuilder][GetRankLevelInfoByNetLayer] rankId[%u] netLayer[%u] does not exist in ranktable.",
            rankInfo.rankId, netLayer),
        InvalidParamsException,
        StringFormat("rankLevelInfo rankId[%u] netLayer[%u] does not exist in ranktable", rankInfo.rankId, netLayer));
    return *it;
}

std::vector<shared_ptr<hccl::PhyTopo::Link>> GetPeer2NetPhyLinks(u32 netLayer, LocalId localId)
{
    const shared_ptr<hccl::Graph<hccl::PhyTopo::Node, hccl::PhyTopo::Link>> phyGraph
        = hccl::PhyTopo::GetInstance()->GetTopoGraph(netLayer);
    CHK_PRT_THROW(
        phyGraph == nullptr,
        HCCL_ERROR(
            "[RankGraphBuilder][GetPhyLink] localId[%d] is not level[%u] in topo.json, not match rankTable.", localId,
            netLayer),
        InvalidParamsException, "phyGraph is nullptr, localId not in topo");
    std::vector<shared_ptr<hccl::PhyTopo::Link>> links;
    phyGraph->TraverseEdge(hccl::PhyTopo::Peer::GetId(localId), [&links](shared_ptr<hccl::PhyTopo::Link> link) {
        if (link != nullptr) {
            links.push_back(link);
        }
    });

    CHK_PRT_THROW(
        links.empty(),
        HCCL_ERROR("[RankGraphBuilder][GetPhyLink] SourceNode localId[%d] edge does not exist.", localId),
        InvalidParamsException, "peer2net phyLink edge does not exist");
    return links;
}

void RankGraphBuilder::AddPeer2NetLink(
    const u32 netLayer, const string& netInstId, RankId rankId, const hccl::AddressInfo& addrInfo,
    const shared_ptr<NetInstance::Fabric>& fabNode, const vector<shared_ptr<hccl::PhyTopo::Link>>& links)
{
    for (shared_ptr<hccl::PhyTopo::Link> link : links) {
        if (link->GetSourceIFace() == nullptr) {
            continue;
        }
        std::set<std::string> ports = link->GetSourceIFace()->GetPorts();
        std::set<std::string> rankGraphPorts;
        std::set_intersection(
            ports.begin(), ports.end(), addrInfo.ports.begin(), addrInfo.ports.end(),
            std::inserter(rankGraphPorts, rankGraphPorts.begin()));

        if (rankGraphPorts.empty()) {
            // 该地址在topo里没有对应边
            continue;
        }
        // 获取topoInstId topoType
        u32 topoInstId = link->GetTopoInstId();
        auto topoType = link->GetTopoType();

        // 构造 RankGraph 的 PeerIface
        shared_ptr<NetInstance::ConnInterface> peerIface = make_shared<NetInstance::ConnInterface>(
            addrInfo.addr, rankGraphPorts, link->GetSourceIFace()->GetPos(), LinkType::PEER2NET,
            link->GetLinkProtocols(), topoType, topoInstId);
        // 获取 rankId 对应 PeerNode
        shared_ptr<NetInstance::Peer> peerNode = peers_.at(rankId);
        peerNode->AddConnInterface(netLayer, peerIface);

        // 构造 peer2netLink 和 net2peerLink 两条link
        shared_ptr<NetInstance::Link> peer2netLink = make_shared<NetInstance::Link>(
            peerNode, fabNode, peerIface, nullptr, LinkType::PEER2NET, link->GetLinkProtocols(), LinkDirection::BOTH,
            PEER2NET_LINK_HOP);
        shared_ptr<NetInstance::Link> net2peerLink = make_shared<NetInstance::Link>(
            fabNode, peerNode, nullptr, peerIface, LinkType::PEER2NET, link->GetLinkProtocols(), LinkDirection::BOTH,
            PEER2NET_LINK_HOP);

        // 插入 link
        tempNetInsts_[netLayer][netInstId]->AddLink(peer2netLink);
        tempNetInsts_[netLayer][netInstId]->AddLink(net2peerLink);

        // 将rank插入到当前netInstance对应的topoInstance中
        tempNetInsts_[netLayer][netInstId]->UpdateTopoInst(topoInstId, topoType, rankId);

        // 只打印当前卡的rank_id和eid对应关系
        if (rankId == myRank_) {
            HCCL_RUN_INFO(
                "[RankGraphBuilder][AddPeer2NetLink] Add Peer2NetLink Net2PeerLink success. level[%u] "
                "netInstId[%s] rankId[%u] planeId[%s] AddrStr[%s],topoInstId[%u],topoType[%u]",
                netLayer, netInstId.c_str(), rankId, fabNode->GetPlaneId().c_str(), addrInfo.addr.Describe().c_str(),
                topoInstId, topoType);
        }
    }
}

HcclResult RankGraphBuilder::AddFabricInfo(u32 netLayer)
{
    NetInstance* netInst = nullptr;
    TRY_CATCH_RETURN(netInst = rankGraph_->GetNetInstanceByRankId(netLayer, myRank_););
    if (netInst == nullptr) {
        HCCL_ERROR("[RankGraphBuilder][%s] rankGraph->GetNetInstanceByRankId is nullptr", __func__);
        return HCCL_E_PTR;
    }

    if (netInst->GetNetType() != NetType::CLOS) {
        HCCL_ERROR("[RankGraphBuilder][%s] NetInstance is not CLOS, not support add fabric.", __func__);
        return HCCL_E_NOT_SUPPORT;
    }
    set<RankId> inRanks = netInst->GetRankIds();
    string netInstId = netInst->GetNetInstId();
    const hccl::RankLevelInfo* myLevelInfoPtr = nullptr;
    TRY_CATCH_RETURN(myLevelInfoPtr = &GetRankLevelInfoByNetLayer(rankTable_->ranks[myRank_], netLayer););
    // 根据planeId确认Fabric个数，每个fabricId对应一个planeId
    std::map<PlaneId, FabricId> planeId2Node = GetFabricsFromAddrInfo(myLevelInfoPtr->rankAddrs);

    if (planeId2Node.size() == 0) {
        HCCL_WARNING(
            "[RankGraphBuilder][AddFabricInfo] current rankId[%d] netLayer[%u] group no net plane", myRank_, netLayer);
        return HCCL_SUCCESS;
    }
    vector<shared_ptr<NetInstance::Fabric>> fabNodes(planeId2Node.size(), nullptr);

    // 遍历每一个rankId，每个rankId都增加 peer2net 和 net2peer 两条链路
    for (RankId srcRankId : inRanks) {
        const hccl::RankLevelInfo* srcLevelInfoPtr = nullptr;
        TRY_CATCH_RETURN(srcLevelInfoPtr = &GetRankLevelInfoByNetLayer(rankTable_->ranks[srcRankId], netLayer););
        const vector<hccl::AddressInfo>& addrs = srcLevelInfoPtr->rankAddrs;
        // rankId对应的物理逻辑localId
        LocalId localId;
        TRY_CATCH_RETURN(localId = rankGraph_->GetLocalId(srcRankId););
        // 从物理拓扑图中找出 localId在 netLayer 中所有的peer2Net的边。
        std::vector<shared_ptr<hccl::PhyTopo::Link>> links;
        TRY_CATCH_RETURN(links = GetPeer2NetPhyLinks(netLayer, localId););
        // 遍历ranktable中的addr，有几个addr就有几条peer2net的边
        for (hccl::AddressInfo addrInfo : addrs) {
            if (addrInfo.addr == IpAddress()) {
                continue;
            }

            if (planeId2Node.count(addrInfo.planeId) == 0) {
                continue;
            }
            FabricId fabId = planeId2Node[addrInfo.planeId];
            // 若 fabNodes[fabId] 不存在则创建 如果存在则获取fabNode
            shared_ptr<NetInstance::Fabric> fabNode;
            if (fabNodes[fabId] == nullptr) {
                fabNode = make_shared<NetInstance::Fabric>(fabId, addrInfo.planeId);
                CHK_RET(tempNetInsts_[netLayer][netInstId]->AddNode(fabNode));
                fabNodes[fabId] = fabNode;
            } else {
                fabNode = fabNodes[fabId];
            }
            // 插入peer和fabric的peer2net和net2peer两条link
            AddPeer2NetLink(netLayer, netInstId, srcRankId, addrInfo, fabNode, links);
        }
    }

    HCCL_DEBUG(
        "[RankGraphBuilder][AddFabricInfo] netLayer [%u] netInstId[%s] Add Fabric Info success!", netLayer,
        netInstId.c_str());
    return HCCL_SUCCESS;
}

HcclResult RankGraphBuilder::AddTopoDescFabricInfo()
{
    // 1. 获取物理拓扑图
    auto phyTopoGraph = hccl::PhyTopo::GetInstance()->GetTopoGraph(0);
    if (phyTopoGraph == nullptr) {
        HCCL_ERROR("[RankGraphBuilder][%s] phyTopoGraph is nullptr", __func__);
        return HCCL_E_PTR;
    }
    HCCL_INFO("[RankGraphBuilder][AddTopoDescFabricInfo] Successfully retrieved phyTopoGraph");

    // 2. 获取当前 NetInstance
    NetInstance* innerNetInstance = nullptr;
    TRY_CATCH_RETURN(innerNetInstance = rankGraph_->GetNetInstanceByRankId(0, myRank_););
    if (innerNetInstance == nullptr) {
        HCCL_ERROR("[RankGraphBuilder][%s] rankGraph->GetNetInstanceByRankId is nullptr", __func__);
        return HCCL_E_PTR;
    }
    std::string netInstId = innerNetInstance->GetNetInstId();
    std::set<RankId> rankIds = innerNetInstance->GetRankIds();

    // 普通链路使用 RankTable planeId，PCIe 使用保留的 pcie:<topoInstId> 平面。
    const hccl::RankLevelInfo* myLevelInfo = nullptr;
    TRY_CATCH_RETURN(myLevelInfo = &GetRankLevelInfoByNetLayer(rankTable_->ranks[myRank_], 0););
    std::map<PlaneId, FabricId> planeId2Node = GetFabricsFromAddrInfo(myLevelInfo->rankAddrs);
    vector<shared_ptr<NetInstance::Fabric>> fabNodes(planeId2Node.size(), nullptr);
    const u32 localDeviceId = peers_.at(myRank_)->GetDeviceId();

    // 3. 遍历所有 rank 节点，根据端口匹配到的 planeId 创建 Fabric。
    for (RankId rankId : rankIds) {
        LocalId localId;
        TRY_CATCH_RETURN(localId = rankGraph_->GetLocalId(rankId););
        const hccl::RankLevelInfo* levelInfo = nullptr;
        TRY_CATCH_RETURN(levelInfo = &GetRankLevelInfoByNetLayer(rankTable_->ranks[rankId], 0););
        for (const auto& addrInfo : levelInfo->rankAddrs) {
            CHK_PRT_RET(
                addrInfo.planeId.compare(0, PCIE_PLANE_PREFIX.size(), PCIE_PLANE_PREFIX) == 0,
                HCCL_ERROR("[AddTopoDescFabricInfo] planeId[%s] uses reserved PCIe prefix", addrInfo.planeId.c_str()),
                HCCL_E_PARA);
        }
        auto peer2netEdges = phyTopoGraph->GetEdges(localId, hccl::PhyTopo::Fabric::GetId());

        HCCL_RUN_INFO(
            "[RankGraphBuilder][AddTopoDescFabricInfo] Processing rank %d (localId: %u), found %zu peer2net edges",
            rankId, localId, peer2netEdges.size());

        for (const auto& link : peer2netEdges) {
            if (link == nullptr || link->GetType() != LinkType::PEER2NET || link->GetSourceIFace() == nullptr) {
                continue;
            }
            auto topoType = link->GetTopoType();
            // 350L非对称拆层形态: graph(0)中的UB CLOS边(与mesh边同存, 见hccl::PhyTopoBuilder复制逻辑)
            // 不能混入layer0的mesh实例, 否则破坏已验证的"level0纯mesh"视图; 对称形态已还原单层,
            // clos边正常参与建fabric链路(与基线一致)。Fabric节点无需在此创建:
            // 下方按planeId->fabId匹配addrInfo时已惰性创建(与基线一致)
            if (filterClosInLevel0_ && topoType == TopoType::CLOS) {
                continue;
            }
            vector<hccl::AddressInfo> addrs = levelInfo->rankAddrs;
            if (link->GetLinkProtocols() == std::set<LinkProtocol>{LinkProtocol::PCIE}) {
                const PlaneId planeId = std::string(PCIE_PLANE_PREFIX) + std::to_string(link->GetTopoInstId());
                auto peerNode = peers_.at(rankId);
                vector<shared_ptr<NetInstance::ConnInterface>> peerIfaces;
                const ConnIfaceBuildCtx ctx{localDeviceId, LinkType::PEER2NET, peerNode->GetDeviceId(), &vnicIpCache_};
                TRY_CATCH_RETURN(peerIfaces = ConstructConnIFromPhyTopoConnIAndPortMap(
                                     link->GetSourceIFace(), peerNode->GetPortAddrMapLayer0(), link->GetTopoType(),
                                     link->GetTopoInstId(), ctx););
                if (peerIfaces.empty()) {
                    continue;
                }
                if (planeId2Node.count(planeId) == 0) {
                    const FabricId fabId = planeId2Node.size();
                    planeId2Node.emplace(planeId, fabId);
                    fabNodes.push_back(nullptr);
                }
                // 临时转换为公共建边参数，不向 RankTable 写入 PCIe 地址。
                addrs.clear();
                for (const auto& iface : peerIfaces) {
                    hccl::AddressInfo addrInfo{};
                    addrInfo.addr = iface->GetAddr();
                    addrInfo.ports = iface->GetPorts();
                    addrInfo.planeId = planeId;
                    addrs.push_back(addrInfo);
                }
            }
            for (const auto& addrInfo : addrs) {
                auto planeIter = planeId2Node.find(addrInfo.planeId);
                const auto& ports = link->GetSourceIFace()->GetPorts();
                const bool matched = std::any_of(ports.begin(), ports.end(), [&addrInfo](const std::string& port) {
                    return addrInfo.ports.count(port) != 0;
                });
                if (addrInfo.addr == IpAddress() || planeIter == planeId2Node.end() || !matched) {
                    continue;
                }

                FabricId fabId = planeIter->second;
                shared_ptr<NetInstance::Fabric> fabNode = fabNodes[fabId];
                if (fabNode == nullptr) {
                    fabNode = make_shared<NetInstance::Fabric>(fabId, addrInfo.planeId);
                    CHK_RET(innerNetInstance->AddNode(fabNode));
                    fabNodes[fabId] = fabNode;
                    HCCL_INFO(
                        "[RankGraphBuilder][AddTopoDescFabricInfo] create Fabric for planeId[%s], "
                        "fabricId[%u]",
                        addrInfo.planeId.c_str(), fabId);
                }

                const vector<shared_ptr<hccl::PhyTopo::Link>> matchedLinks = {link};
                AddPeer2NetLink(0, netInstId, rankId, addrInfo, fabNode, matchedLinks);
            }
        }
    }
    HCCL_INFO("[RankGraphBuilder][AddTopoDescFabricInfo] Successfully completed fabric link construction");
    return HCCL_SUCCESS;
}

std::map<PlaneId, FabricId> GetFabricsFromAddrInfo(const std::vector<hccl::AddressInfo>& rankAddrs)
{
    std::map<PlaneId, FabricId> planeId2FabricId;
    for (const auto& addrInfo : rankAddrs) {
        if (planeId2FabricId.count(addrInfo.planeId) == 0) {
            FabricId fabId = planeId2FabricId.size();
            planeId2FabricId[addrInfo.planeId] = fabId;
        }
    }
    return planeId2FabricId;
}

HcclResult RankGraphBuilder::CheckNetLayerFromPhyTopo(const u32 netLayer) const
{
    // 校验待构建层的物理拓扑；选层过滤不改变该层原有的构图要求。
    if (!hccl::PhyTopo::GetInstance()->IsNetLayerExisted(netLayer)) {
        HCCL_ERROR("[RankGraphBuilder][%s] netLayer[%u] not exist in topo.", __func__, netLayer);
        return HCCL_E_PARA;
    }
    return HCCL_SUCCESS;
}

bool RankGraphBuilder::IsLayerSelected(u32 netLayer) const
{
    if (netLayer >= MAX_NET_LAYER || (commonLayers_ & (1U << netLayer)) == 0) {
        return false;
    }
    // 用户选过层就只构建选中的层，没选过就构建全部公共层；层号不要求连续。
    return !selectedLayers_.has_value() || (selectedLayers_.value() & (1U << netLayer)) != 0;
}

HcclResult RankGraphBuilder::ResolveCommonLayers()
{
    // 只有所有 rank 都上报的层才能进图，保证各 rank 构图一致。
    // 须在 RestoreSymmetricLevel0View 之后调用：还原会删除被合并的 level1 条目，
    // 先求交集会把它们误算进公共层。
    if (rankTable_ == nullptr || rankTable_->ranks.empty()) {
        HCCL_ERROR("[RankGraphBuilder][%s] rankTable is empty", __func__);
        return HCCL_E_PARA;
    }
    u32 commonLayers = (1U << MAX_NET_LAYER) - 1; // 从全部层起步，与第一个 rank 相交后正好是它自己的层
    u32 allLayers = 0;
    u32 rankTotal = 0;
    u32 myRankLayers = 0; // 本 rank 的层集合，报错和告警时用来定位
    for (const auto& rankInfo : rankTable_->ranks) {
        u32 rankLayers = 0;
        for (const auto& levelInfo : rankInfo.rankLevelInfos) {
            if (levelInfo.netLayer < MAX_NET_LAYER) {
                rankLayers |= 1U << levelInfo.netLayer;
            }
        }
        commonLayers &= rankLayers;
        allLayers |= rankLayers;
        ++rankTotal;
        if (rankInfo.rankId == static_cast<u32>(myRank_)) {
            myRankLayers = rankLayers;
        }
    }
    // 各 rank 的层集合互不相交，rank table 本身有问题。
    // 放在层 0 检查前面，避免空交集被误报成缺层 0。
    if (commonLayers == 0) {
        HCCL_ERROR(
            "[RankGraphBuilder][%s] common layers are empty across ranks, rank[%d], myLayers[%s], allLayers[%s], "
            "rankTotal[%u]",
            __func__, myRank_, hccl::NetLayerSelection::FormatLayers(myRankLayers).c_str(),
            hccl::NetLayerSelection::FormatLayers(allLayers).c_str(), rankTotal);
        return HCCL_E_PARA;
    }
    // 层 0 是 rank 身份和内层分组的基础，必须每个 rank 都有，缺失直接报错而不静默裁剪。
    if ((commonLayers & 1U) == 0) {
        HCCL_ERROR(
            "[RankGraphBuilder][%s] layer 0 is missing on some ranks, rank[%d], myLayers[%s], commonLayers[%s], "
            "allLayers[%s], rankTotal[%u]",
            __func__, myRank_, hccl::NetLayerSelection::FormatLayers(myRankLayers).c_str(),
            hccl::NetLayerSelection::FormatLayers(commonLayers).c_str(),
            hccl::NetLayerSelection::FormatLayers(allLayers).c_str(), rankTotal);
        return HCCL_E_PARA;
    }
    commonLayers_ = commonLayers;
    if (commonLayers != allLayers) {
        // 组网不对称：每个 rank 只打印自己被裁的层和公共层，汇总各 rank 日志可见全貌。
        const u32 myDroppedLayers = myRankLayers & ~commonLayers_;
        HCCL_RUN_WARNING(
            "[RankGraphBuilder][%s] asymmetric netLayers, rank[%d], commonLayers[%s], droppedLayers[%s]", __func__,
            myRank_, hccl::NetLayerSelection::FormatLayers(commonLayers_).c_str(),
            hccl::NetLayerSelection::FormatLayers(myDroppedLayers).c_str());
    } else {
        HCCL_INFO(
            "[RankGraphBuilder][%s] symmetric netLayers, commonLayers[%s]", __func__,
            hccl::NetLayerSelection::FormatLayers(commonLayers_).c_str());
    }
    return HCCL_SUCCESS;
}

HcclResult RankGraphBuilder::CheckSelectedLayers()
{
    if (!layerSelector_) {
        return HCCL_SUCCESS;
    }
    // 可选的层限定在公共层内，避免某 rank 选中只有自己才有的层，导致构图不一致。
    u32 available = commonLayers_;
    u32 mask = 0;
    const auto ret = layerSelector_(available, mask);
    CHK_PRT_RET(
        ret != HCCL_SUCCESS,
        HCCL_ERROR(
            "[RankGraphBuilder][%s] resolve selected layers failed, rank[%d], commonLayers[%s], ret[%d]", __func__,
            myRank_, hccl::NetLayerSelection::FormatLayers(available).c_str(), ret),
        HCCL_E_PARA);
    CHK_PRT_RET(
        mask == 0 || (mask & ~available) != 0,
        HCCL_ERROR(
            "[RankGraphBuilder][%s] invalid selection, rank[%d], selectedLayers[%s], commonLayers[%s]", __func__,
            myRank_, hccl::NetLayerSelection::FormatLayers(mask).c_str(),
            hccl::NetLayerSelection::FormatLayers(available).c_str()),
        HCCL_E_PARA);
    availableLayers_ = available;
    selectedLayers_ = mask;
    return HCCL_SUCCESS;
}

HcclResult RankGraphBuilder::InitInnerRanksFromLocalGroups()
{
    // 复用构图时保存的设备归属，不重扫 RankTable，也不补回 layer 0 通信边。
    const auto& layer0InstIds = rankGraph_->layer0NetInstIds_;
    const auto myInstance = layer0InstIds.find(myRank_);
    CHK_PRT_RET(
        myInstance == layer0InstIds.end(), HCCL_ERROR("[RankGraphBuilder] rank[%d] has no layer 0 identity", myRank_),
        HCCL_E_PARA);
    std::set<RankId> innerRanks;
    for (const auto& rankInstance : layer0InstIds) {
        if (rankInstance.second == myInstance->second) {
            innerRanks.insert(rankInstance.first);
        }
    }
    return rankGraph_->SetInnerRanks(innerRanks);
}

// 根据ranktable构造添加peers和NetInstances, NetInstance添加nodes和links(peer2net)
// 1. 创建NetInstance ( 每个NetInstance 添加 Rank， Node， Link)；
// 2. RankGraph中添加NetInstance， Peer， Fabric，
// UBX(350L)拆层形态下的对称还原: rootinfo已按mesh组拆层(level0=mesh直连, level1=clos),
// 当通信域内各mesh组对level0的占用对称(各组rank数相等)时, 把clos的rankAddrs合并回level0,
// 恢复拆层前的单层视图——rank graph/算法选择/建链与基线完全一致; 非对称时保持拆层,
// 并置过滤标记防止graph(0)中的clos副本边混入layer0的mesh实例(见AddTopoDescFabricInfo)。
void RankGraphBuilder::RestoreSymmetricLevel0View()
{
    // 机型门禁: 仅350L(UBX)拆层形态(topo.json未分层但rootinfo已拆层, hccl::PhyTopoBuilder复制过clos边)。
    // 原生多层机型(如8PMESH)的level0+level1是真实多层拓扑, 必须保持原状
    if (!hccl::PhyTopoBuilder::IsUbxClosSplit()) {
        return;
    }
    // 识别拆层形态: 每个rank都有level0(TOPO_FILE_DESC)与level1(CLOS)条目
    bool layered = true;
    for (const auto& rankInfo : rankTable_->ranks) {
        const hccl::RankLevelInfo* l0 = nullptr;
        const hccl::RankLevelInfo* l1 = nullptr;
        for (const auto& levelInfo : rankInfo.rankLevelInfos) {
            if (levelInfo.netLayer == 0) {
                l0 = &levelInfo;
            } else if (levelInfo.netLayer == 1 && levelInfo.netType == NetType::CLOS) {
                l1 = &levelInfo;
            }
        }
        if (l0 == nullptr || l1 == nullptr || l0->netType != NetType::TOPO_FILE_DESC) {
            layered = false; // 非拆层形态(基线机型/pcie兜底), 不处理
            break;
        }
    }
    if (!layered || rankTable_->ranks.empty()) {
        return;
    }

    // 对称判定: 统计每个level0实例的rank数, 全部相等即对称
    std::map<std::string, u32> instRankCnt;
    for (const auto& rankInfo : rankTable_->ranks) {
        for (const auto& levelInfo : rankInfo.rankLevelInfos) {
            if (levelInfo.netLayer == 0) {
                instRankCnt[levelInfo.netInstId]++;
            }
        }
    }
    bool symmetric = true;
    u32 firstCnt = instRankCnt.begin()->second;
    for (const auto& item : instRankCnt) {
        if (item.second != firstCnt) {
            symmetric = false;
            break;
        }
    }
    if (!symmetric) {
        // 非对称: 保持拆层, AddTopoDescFabricInfo过滤graph(0)中的clos边, 维持"level0纯mesh"形态
        filterClosInLevel0_ = true;
        HCCL_INFO(
            "[RankGraphBuilder][RestoreSymmetricLevel0View] asymmetric mesh groups detected "
            "(instNum[%zu]), keep layered view and filter CLOS edges in level0.",
            instRankCnt.size());
        return;
    }

    // 对称: 把level1的clos rankAddrs并入level0, 删除level1条目, 恢复基线单层形态
    for (auto& rankInfo : rankTable_->ranks) {
        hccl::RankLevelInfo* l0 = nullptr;
        hccl::RankLevelInfo* l1 = nullptr;
        for (auto& levelInfo : rankInfo.rankLevelInfos) {
            if (levelInfo.netLayer == 0) {
                l0 = &levelInfo;
            } else if (levelInfo.netLayer == 1 && levelInfo.netType == NetType::CLOS) {
                l1 = &levelInfo;
            }
        }
        if (l0 == nullptr || l1 == nullptr) {
            continue; // 前面已校验过, 防御
        }
        // netInstId统一为level1的serverId: 拆层把level0实例改成了mesh组粒度(srv_mesh<n>),
        // 不统一的话仍会每组各建一个layer0实例; 基线(拆层前)level0就是服务器粒度单实例
        l0->netInstId = l1->netInstId;
        for (const auto& addr : l1->rankAddrs) {
            l0->rankAddrs.emplace_back(addr);
        }
        for (const auto& portMap : l1->portAddrMap) {
            if (l0->portAddrMap.count(portMap.first) == 0) {
                l0->portAddrMap[portMap.first] = portMap.second;
            }
        }
        auto& infos = rankInfo.rankLevelInfos;
        infos.erase(
            std::remove_if(
                infos.begin(), infos.end(),
                [](const hccl::RankLevelInfo& info) {
                    return info.netLayer == 1 && info.netType == NetType::CLOS;
                }),
            infos.end());
    }
    HCCL_INFO(
        "[RankGraphBuilder][RestoreSymmetricLevel0View] symmetric mesh groups detected "
        "(instNum[%zu], rankPerInst[%u]), restore single-level view by merging CLOS addrs into level0.",
        instRankCnt.size(), firstCnt);
}

HcclResult RankGraphBuilder::BuildFromRankTable()
{
    // 保存NetInstance指针以便后续执行Add操作
    tempNetInsts_.resize(MAX_NET_LAYER); // 为了方便修改RankGraph的NetInstance，共享指针。

    // 遍历rankTable每一个rank, virtualTopo添加Peers
    for (const auto& rankInfo : rankTable_->ranks) {
        CHK_RET(updaterFor64Plus1_.SaveReplaceInfo(rankInfo)); // 暂存备份替换信息
        RankId rankId = rankInfo.rankId;
        shared_ptr<NetInstance::Peer> peer = make_shared<NetInstance::Peer>(
            rankId, rankInfo.localId, rankInfo.replacedLocalId, rankInfo.deviceId, rankInfo.devicePort,
            rankInfo.hostPort);
        CHK_RET(rankGraph_->AddPeer(peer));
        peers_.emplace(rankId, peer); // rankid2peer

        // 构造当前rank的每个LevelInfo所在NetInstance, 添加 RankId 和 Peer
        for (const auto& levelInfo : rankInfo.rankLevelInfos) {
            CHK_PRT_RET(
                levelInfo.netLayer >= MAX_NET_LAYER,
                HCCL_ERROR("[%s] rank[%d] invalid netLayer[%u]", __func__, rankId, levelInfo.netLayer), HCCL_E_PARA);
            if (levelInfo.netLayer == 0) {
                // 在裁剪前保留各 rank 的设备归属，供监控和异常定位使用。
                rankGraph_->layer0NetInstIds_.emplace(rankId, levelInfo.netInstId);
            }
            if (levelInfo.netLayer == 0 && rankId == myRank_) {
                // 硬件兜底属性与允许通信的层无关，仍保留给引擎能力检查。
                level0PcieFallback_ = levelInfo.pcieFallback;
            }
            if (!IsLayerSelected(levelInfo.netLayer)) {
                continue;
            }
            // 校验netLayer是否在topo中
            CHK_RET(CheckNetLayerFromPhyTopo(levelInfo.netLayer));
            // rankLevelInfo.level、id对应NetInstance，若不存在则创建
            auto curNetInstance = GetOrCreateNetInstance(
                levelInfo.netLayer, levelInfo.netInstId, levelInfo.netType, tempNetInsts_, rankGraph_.get());
            if (curNetInstance == nullptr) {
                continue;
            }
            // NetInstance add Peer
            curNetInstance->AddRankId(rankId);
            CHK_RET(curNetInstance->AddNode(peer));
            // Peer add NetInstance
            CHK_RET(peer->AddNetInstance(curNetInstance));
            if (levelInfo.netLayer == 0) {
                peer->SetPortPortAddrMapLayer0(levelInfo.portAddrMap);
            }
            HCCL_DEBUG(
                "[RankGraphBuilder][BuildFromRankTable] rankLevelInfo : rankId[%d] level[%u] "
                "netInstId[%s] fabricType[%s].",
                rankId, levelInfo.netLayer, levelInfo.netInstId.c_str(), levelInfo.netType.Describe().c_str());
        }
    }

    // 对 myrank 所在每个level的NetInstance 添加 Fabrics 和 links(peer2net)
    set<u32> myLevels = rankGraph_->GetLevels(myRank_);
    HCCL_DEBUG("myRank netType: level size %u", myLevels.size());
    for (u32 level : myLevels) {
        if (level == 0) {
            CHK_RET(AddTopoDescFabricInfo());
        } else {
            CHK_RET(AddFabricInfo(level));
        }
    }

    // 初始化innerRanks
    CHK_RET(IsLayerSelected(0) ? rankGraph_->InitInnerRanks() : InitInnerRanksFromLocalGroups());

    // 将本rank level0 pcie兜底标记持久化进RankGraph，供MyRank经hccl::RankGraph接口读取（CCU无UB拦截等）
    rankGraph_->SetLevel0PcieFallback(level0PcieFallback_);

    HCCL_DEBUG("[RankGraphBuilder][BuildFromRankTable] Build VirtualTopo from RankTable success!");
    return HCCL_SUCCESS;
}

HcclResult RankGraphBuilder::SetEndpointDesc()
{
    std::shared_ptr<NetInstance::Peer> peer = peers_[myRank_];
    CHK_PRT_RET(peer == nullptr, HCCL_ERROR("[%s] peer is null", __func__), HCCL_E_PTR);
    // 获取 peer 的 Iface
    std::set<u32> layers = peer->GetLevels();
    for (const auto& layer : layers) {
        auto ifacesVec = peer->GetIfacesByLayer(layer);
        for (const auto& iface : ifacesVec) {
            const auto& protocols = iface->GetLinkProtocols();
            for (const auto& protocol : protocols) {
                EndpointDesc desc{};

                HcclResult ret = GetCommAddr(desc.commAddr, iface->GetAddr());
                CHK_PRT_RET(ret != HCCL_SUCCESS, HCCL_ERROR("[%s] GetCommAddr fail", __func__), ret);

                desc.protocol = LinkProtocolToCommProtocol(protocol);
                desc.loc.locType = AddrPositionToEndpointLoc(iface->GetPos());

                HCCL_INFO(
                    "[RankGraphBuilder::SetEndpointDesc] local type[%d] protocol[%d]", desc.loc.locType, desc.protocol);

                peer->SetEndpointToIface(desc.commAddr, desc.protocol, iface);
            }
        }
    }
    return HCCL_SUCCESS;
}

// 从phytopo和ranktable中读取数据共同构建peer2peer的边。
HcclResult RankGraphBuilder::BuildPeer2PeerLinks()
{
    auto phyTopoGraph = hccl::PhyTopo::GetInstance()->GetTopoGraph(0);
    if (phyTopoGraph == nullptr) {
        HCCL_ERROR("[RankGraphBuilder][%s] phyTopoGraph is nullptr", __func__);
        return HCCL_E_PTR;
    }
    // 遍历innerNetInstance中的每两个rankId之间是否存在边，存在则添加peer2peerlink
    NetInstance* innerNetInstance = nullptr;
    TRY_CATCH_RETURN(innerNetInstance = rankGraph_->GetNetInstanceByRankId(0, myRank_););
    if (innerNetInstance == nullptr) {
        HCCL_ERROR("[RankGraphBuilder][%s] innerNetInstance is nullptr", __func__);
        return HCCL_E_PTR;
    }
    set<RankId> rankIds = innerNetInstance->GetRankIds();

    auto peer = rankGraph_->GetPeer(rankGraph_->GetMyRank());
    auto localDeviceId = peer->GetDeviceId();
    for (const auto srcRankId : rankIds) {
        for (const auto dstRankId : rankIds) {
            if (srcRankId == dstRankId) {
                continue;
            }

            // 得到phyTopoGraph中对应的localId
            LocalId srcLocalId;
            TRY_CATCH_RETURN(srcLocalId = rankGraph_->GetLocalId(srcRankId););
            LocalId dstLocalId;
            TRY_CATCH_RETURN(dstLocalId = rankGraph_->GetLocalId(dstRankId););
            if (srcLocalId == BACKUP_LOCAL_ID || dstLocalId == BACKUP_LOCAL_ID) {
                continue;
            }

            std::vector<shared_ptr<hccl::PhyTopo::Link>> phyLinks
                = GetPeer2PeerPhyLinks(phyTopoGraph, srcLocalId, dstLocalId);
            // 根据ports在ranktable找对对应的地址，几个地址就有几条link。

            shared_ptr<NetInstance::Peer> srcPeer = peers_.at(srcRankId);
            shared_ptr<NetInstance::Peer> dstPeer = peers_.at(dstRankId);

            for (shared_ptr<hccl::PhyTopo::Link> phyLink : phyLinks) {
                const ConnIfaceBuildCtx ctx{localDeviceId, std::nullopt, std::nullopt, &vnicIpCache_};
                auto sourceIfaces = ConstructConnIFromPhyTopoConnIAndPortMap(
                    phyLink->GetSourceIFace(), srcPeer->GetPortAddrMapLayer0(), phyLink->GetTopoType(),
                    phyLink->GetTopoInstId(), ctx);
                auto targetIfaces = ConstructConnIFromPhyTopoConnIAndPortMap(
                    phyLink->GetTargetIFace(), dstPeer->GetPortAddrMapLayer0(), phyLink->GetTopoType(),
                    phyLink->GetTopoInstId(), ctx);
                if (sourceIfaces.empty() || targetIfaces.empty()) {
                    // 没有可用的接口。
                    HCCL_WARNING(
                        "[RankGraphBuilder][BuildPeer2PeerLinks] no available interface, "
                        "srcRankId[%u] dstRankId[%u].",
                        srcRankId, dstRankId);
                    continue;
                }
                srcPeer->AddConnInterfaces(0, sourceIfaces);
                dstPeer->AddConnInterfaces(0, targetIfaces);
                std::vector<shared_ptr<NetInstance::Link>> links
                    = ConstructLinks(srcPeer, dstPeer, sourceIfaces, targetIfaces, phyLink);
                for (auto link : links) {
                    innerNetInstance->AddLink(link);
                }
            }
        }
    }

    // 无UB场景兜底：ranktable携带兜底level0（pcie_fallback标记，按server划分）时，
    // topo文件中的UB边因无地址无法建链，此处为inner域（同server）内rank两两合成PCIE链路（vnic地址），
    // 使数据面走PCIe P2P传输；跨server流量由上层网络（RoCE等）承载

    if (level0PcieFallback_) {
        CHK_RET(BuildPcieFallbackLinks(innerNetInstance));
    }
    return HCCL_SUCCESS;
}

// 无UB场景兜底：inner域内rank两两合成PCIE链路，地址取各卡vnic IP，端口固定d2h
HcclResult RankGraphBuilder::BuildPcieFallbackLinks(NetInstance* innerNetInstance)
{
    set<RankId> rankIds = innerNetInstance->GetRankIds();
    auto peer = rankGraph_->GetPeer(rankGraph_->GetMyRank());
    auto localDeviceId = peer->GetDeviceId();

    for (const auto srcRankId : rankIds) {
        for (const auto dstRankId : rankIds) {
            if (srcRankId == dstRankId) {
                continue;
            }
            shared_ptr<NetInstance::Peer> srcPeer = peers_.at(srcRankId);
            shared_ptr<NetInstance::Peer> dstPeer = peers_.at(dstRankId);

            LocalId srcLocalId;
            TRY_CATCH_RETURN(srcLocalId = rankGraph_->GetLocalId(srcRankId););
            LocalId dstLocalId;
            TRY_CATCH_RETURN(dstLocalId = rankGraph_->GetLocalId(dstRankId););
            if (srcLocalId == BACKUP_LOCAL_ID || dstLocalId == BACKUP_LOCAL_ID) {
                continue;
            }

            // 从本卡视角查询对端卡的vnic IP，查询失败说明PCIe不可达，跳过该对rank
            IpAddress srcIp;
            IpAddress dstIp;
            bool vnicQueryOk = false;
            try {
                srcIp = GetVnicIp(localDeviceId, srcPeer->GetDeviceId());
                dstIp = GetVnicIp(localDeviceId, dstPeer->GetDeviceId());
                vnicQueryOk = true;
            } catch (const HcclException& e) {
                HCCL_ERROR(
                    "[RankGraphBuilder][BuildPcieFallbackLinks] get vnic ip failed, skip pcie fallback link, "
                    "srcRankId[%u] dstRankId[%u], reason[%s].",
                    srcRankId, dstRankId, e.what());
            }
            if (!vnicQueryOk) {
                continue;
            }

            std::set<string> pciePorts = {"d2h"};
            std::set<LinkProtocol> pcieProtocol = {LinkProtocol::PCIE};
            auto srcIface = make_shared<NetInstance::ConnInterface>(
                srcIp, pciePorts, AddrPosition::DEVICE, LinkType::PEER2NET, pcieProtocol, TopoType::MESH_1D, 0);
            auto dstIface = make_shared<NetInstance::ConnInterface>(
                dstIp, pciePorts, AddrPosition::DEVICE, LinkType::PEER2NET, pcieProtocol, TopoType::MESH_1D, 0);

            srcPeer->AddConnInterfaces(0, {srcIface});
            dstPeer->AddConnInterfaces(0, {dstIface});
            auto link = make_shared<NetInstance::Link>(
                srcPeer, dstPeer, srcIface, dstIface, LinkType::PEER2PEER, pcieProtocol);
            innerNetInstance->AddLink(link);
            // 兜底链路统一注册为单个MESH_1D topoInst，供selector层CalcLevel0TopoShape计算level0形状
            innerNetInstance->UpdateTopoInst(0, TopoType::MESH_1D, srcRankId);
            innerNetInstance->UpdateTopoInst(0, TopoType::MESH_1D, dstRankId);
            HCCL_INFO(
                "[RankGraphBuilder][BuildPcieFallbackLinks] add pcie fallback link, srcRankId[%u] dstRankId[%u], "
                "srcIp[%s] dstIp[%s].",
                srcRankId, dstRankId, srcIp.Describe().c_str(), dstIp.Describe().c_str());
        }
    }
    return HCCL_SUCCESS;
}

HcclResult RankGraphBuilder::UpdateTopoInstForMyRankOnly()
{
    NetInstance* innerNetInstance = nullptr;
    TRY_CATCH_RETURN(innerNetInstance = rankGraph_->GetNetInstanceByRankId(0, myRank_););
    if (innerNetInstance == nullptr) {
        HCCL_ERROR("[RankGraphBuilder][%s] innerNetInstance is nullptr", __func__);
        return HCCL_E_PTR;
    }

    auto netInstId = innerNetInstance->GetNetInstId();
    set<RankId> rankIds = innerNetInstance->GetRankIds();
    auto phyTopoGraph = hccl::PhyTopo::GetInstance()->GetTopoGraph(0);
    if (phyTopoGraph == nullptr) {
        HCCL_ERROR("[RankGraphBuilder][%s] phyTopoGraph is nullptr", __func__);
        return HCCL_E_PTR;
    }

    // 无UB场景兜底：topo文件中的UB边不生效，topoInst已由BuildPcieFallbackLinks按PCIE全互连注册为
    // 单个MESH_1D实例；此处若继续按phytopo的UB边注册，会得到与兜底level0规模不一致的topoInst，
    // 导致selector层CalcLevel0TopoShape校验失败
    if (level0PcieFallback_) {
        return HCCL_SUCCESS;
    }

    if (rankIds.size() == 1) {
        // 单卡场景直接返回1DMESH
        RankId singleId = *rankIds.begin();
        tempNetInsts_[0][netInstId]->UpdateTopoInst(0, TopoType::MESH_1D, singleId);
        return HCCL_SUCCESS;
    }

    for (const auto srcRankId : rankIds) {
        for (const auto dstRankId : rankIds) {
            // 只处理涉及 myRank_ 的边
            if (srcRankId != myRank_ && dstRankId != myRank_) {
                continue;
            }

            LocalId srcLocalId;
            TRY_CATCH_RETURN(srcLocalId = rankGraph_->GetLocalId(srcRankId););
            LocalId dstLocalId;
            TRY_CATCH_RETURN(dstLocalId = rankGraph_->GetLocalId(dstRankId););

            std::vector<shared_ptr<hccl::PhyTopo::Link>> phyLinks
                = GetPeer2PeerPhyLinks(phyTopoGraph, srcLocalId, dstLocalId);

            for (shared_ptr<hccl::PhyTopo::Link> phyLink : phyLinks) {
                u32 topoInstId = phyLink->GetTopoInstId();
                auto topoType = phyLink->GetTopoType();
                tempNetInsts_[0][netInstId]->UpdateTopoInst(topoInstId, topoType, dstRankId);
            }
        }
    }
    return HCCL_SUCCESS;
}

std::vector<std::shared_ptr<NetInstance::ConnInterface>> ConstructConnIFromPhyTopoConnIAndPortMap(
    std::shared_ptr<hccl::PhyTopo::ConnInterface> phyConnIFace,
    const std::map<std::string, std::vector<IpAddress>>& portAddrMap, const TopoType topoType, const u32 topoInstId,
    const ConnIfaceBuildCtx& ctx)
{
    std::vector<std::shared_ptr<NetInstance::ConnInterface>> netConnIFaces;
    std::set<string> phyPorts = phyConnIFace->GetPorts();
    std::map<IpAddress, std::set<string>> addr2Ports;
    // vnic查询结果只依赖targetDeviceId，与端口无关，提到端口循环外整条物理边仅查询一次
    // 不变量：进入 rank graph 的链路协议集非空（下游直接解引用 begin()）；空协议集无法推导链路语义，入口跳过建链
    const std::set<LinkProtocol>& linkProtocols = phyConnIFace->GetLinkProtocols();
    if (linkProtocols.empty()) {
        HCCL_WARNING(
            "[RankGraphBuilder][%s] physical link has empty protocols, skip building conn interface", __func__);
        return netConnIFaces;
    }
    const bool isPcieLink = *linkProtocols.begin() == LinkProtocol::PCIE;
    IpAddress pcieVnicIp;
    if (isPcieLink && !phyPorts.empty()) {
        pcieVnicIp = QueryVnicIp(ctx.localDeviceId, ctx.targetDeviceId.value_or(ctx.localDeviceId), ctx.vnicIpCache);
    }
    for (auto port : phyPorts) {
        if (isPcieLink) {
            auto it = addr2Ports.find(pcieVnicIp);
            if (it == addr2Ports.end()) {
                std::set<std::string> newPorts;
                newPorts.insert("d2h");
                addr2Ports[pcieVnicIp] = newPorts;
            } else {
                it->second.insert("d2h");
            }
        } else {
            auto itPort = portAddrMap.find(port);
            if (itPort == portAddrMap.end()) {
                HCCL_WARNING(
                    "[RankGraphBuilder][ConstructConnIFromPhyTopoConnIAndPortMap] topo uses port [%s] but cannot find "
                    "addrs in "
                    "ranktable.",
                    port.c_str());
                continue;
            }
            for (auto addr : itPort->second) {
                auto it = addr2Ports.find(addr);
                if (it == addr2Ports.end()) {
                    std::set<std::string> newPorts;
                    newPorts.insert(port);
                    addr2Ports[addr] = newPorts;
                } else {
                    it->second.insert(port);
                }
            }
        }
    }

    for (auto it = addr2Ports.begin(); it != addr2Ports.end(); ++it) {
        // fabric路径(peer-fabric边)必须显式指定为PEER2NET; 未指定时按P2P语义推导, 兼容BuildPeer2PeerLinks调用方
        auto linkType = ctx.linkTypeOverride.value_or(isPcieLink ? LinkType::PEER2NET : LinkType::PEER2PEER);
        shared_ptr<NetInstance::ConnInterface> netConnIFace = make_shared<NetInstance::ConnInterface>(
            it->first, it->second, phyConnIFace->GetPos(), linkType, phyConnIFace->GetLinkProtocols(), topoType,
            topoInstId);
        netConnIFaces.push_back(netConnIFace);
    }
    return netConnIFaces;
}

std::vector<shared_ptr<NetInstance::Link>> ConstructLinks(
    shared_ptr<NetInstance::Peer> srcPeer, shared_ptr<NetInstance::Peer> dstPeer,
    std::vector<std::shared_ptr<NetInstance::ConnInterface>> sourceIfaces,
    std::vector<std::shared_ptr<NetInstance::ConnInterface>> targetIfaces, shared_ptr<hccl::PhyTopo::Link> phyLink)
{
    std::vector<shared_ptr<NetInstance::Link>> links;
    for (auto sourceIFace : sourceIfaces) {
        for (auto targetIFace : targetIfaces) {
            shared_ptr<NetInstance::Link> link = make_shared<NetInstance::Link>(
                srcPeer, dstPeer, sourceIFace, targetIFace, LinkType::PEER2PEER, phyLink->GetLinkProtocols());
            links.push_back(link);
        }
    }
    return links;
}

std::vector<std::shared_ptr<hccl::PhyTopo::Link>> GetPeer2PeerPhyLinks(
    std::shared_ptr<hccl::Graph<hccl::PhyTopo::Node, hccl::PhyTopo::Link>> phyTopoGraph, LocalId srcLocalId,
    LocalId dstLocalId)
{
    std::vector<shared_ptr<hccl::PhyTopo::Link>> links;
    if (!phyTopoGraph->HasNode(srcLocalId) || !phyTopoGraph->HasNode(dstLocalId)) {
        HCCL_WARNING(
            "[RankGraphBuilder][BuildFromPhytopo] srcLocalId[%u] dstLocalId[%u] not exist in phyTopoGraph.", srcLocalId,
            dstLocalId);
        return links;
    }
    // 得到phyTopoGraph对应的NodeId
    NodeId srcNodeId = hccl::PhyTopo::Peer::GetId(srcLocalId);
    NodeId dstNodeId = hccl::PhyTopo::Peer::GetId(dstLocalId);

    phyTopoGraph->TraverseEdge(srcNodeId, dstNodeId, [&links](shared_ptr<hccl::PhyTopo::Link> link) {
        if (link != nullptr) {
            links.push_back(link);
        }
    });
    if (links.empty()) {
        HCCL_WARNING(
            "[RankGraphBuilder][GetPeer2PeerPhyLinks] srcLocalId[%u] dstLocalId[%u] edge does not exist.", srcLocalId,
            dstLocalId);
    }
    return links;
}

IpAddress RankGraphBuilder::GetVnicIp(u32 localDeviceId, u32 targetDeviceId)
{
    return QueryVnicIp(localDeviceId, targetDeviceId, &vnicIpCache_);
}

HcclResult RankGraphBuilder::CheckMyRankInRankTable() const
{
    if (myRank_ >= static_cast<s32>(rankTable_->rankCount)) {
        HCCL_ERROR(
            "[RankGraphBuilder][%s] myRank[%d] is not in rankTable rankCount[%u].", __func__, myRank_,
            rankTable_->rankCount);
        return HCCL_E_PARA;
    }
    return HCCL_SUCCESS;
}

HcclResult RankGraphBuilder::BuildRankGraph(bool enableVirtualGroups)
{
    // 每次构建重置vnic查询缓存，避免builder实例复用时残留上次结果
    vnicIpCache_.clear();
    // 校验myRank在rankTable中
    CHK_RET(CheckMyRankInRankTable());
    // 先完成主线拓扑还原，再解析选层，避免选中的 layer 1 随后被合入 layer 0。
    RestoreSymmetricLevel0View();
    CHK_RET(ResolveCommonLayers());
    CHK_RET(CheckSelectedLayers());
    // 创建VirtualTopo
    rankGraph_ = make_unique<RankGraph>(myRank_, enableVirtualGroups);

    // 根据ranktable构造添加peers和NetInstances, 每个NetInstance添加nodes和links(peer2net)
    CHK_RET(BuildFromRankTable());

    // layer 0 禁用时，直连、PCIe兜底、备份替换及绕路均不得补回该层。
    if (IsLayerSelected(0)) {
        // 根据phytopo构造添加InnerGroup中的links(peer2peer), 不包括备份节点
        CHK_RET(BuildPeer2PeerLinks());

        // 使用备份D时需要修改虚拟拓扑
        CHK_RET(updaterFor64Plus1_.UpdateRankGraph(rankGraph_.get(), rankTable_.get()));

        // 为myrank的peer2peer更新topoInst
        CHK_RET(UpdateTopoInstForMyRankOnly());

        // 添加绕路 绕路获取
        CHK_RET(DetourService::GetInstance().InsertDetourLinks(rankGraph_.get(), rankTable_.get()));
    }

    // 打平所有 netLayer 的 rankAddrs，按 rank 去重排序，构建 ipIndex 映射表
    CHK_RET(BuildIpIndexMap());

    // 设置endpoint
    CHK_RET(SetEndpointDesc());

    // 与图一同发布本次构图的候选层和生效层，避免查询方对 not(...) 重复选层。
    if (selectedLayers_.has_value()) {
        rankGraph_->buildLayerSelection_ = RankGraph::BuildLayerSelection{availableLayers_, selectedLayers_.value()};
    }
    // 建域不要求全域连通，Send/Recv 可以只使用同组成员间的链路。
    // 构造完成；物理超节点层每次 BuildRankGraph 判定一次；子图不重算、直接继承父图上界；恢复路径经 RecoverBuild
    // 重建图时重新判定。
    if (enableVirtualGroups) {
        u32 physicalSuperPodLayer = MAX_NET_LAYER;
        // topoInfo_ 为空时与无已注册层同样告警后跳过，不静默回落全域切段旧行为。
        HcclResult superPodRet = HCCL_SUCCESS;
        if (topoInfo_ == nullptr) {
            superPodRet = HcclResult::HCCL_E_PTR;
        } else {
            superPodRet = FindSuperPodLayer(*rankTable_, *topoInfo_, physicalSuperPodLayer);
        }
        if (superPodRet == HCCL_E_NOT_SUPPORT) {
            // 首个跨超协议层是最低层、其下没有网络层：告警后不建虚拟分组视图
            HCCL_WARNING(
                "[RankGraphBuilder][%s] inter layer is the lowest layer, skip building virtual groups", __func__);
            rankGraph_->physicalSuperPodLayer_ = SUPER_POD_LAYER_FORBIDDEN; // 禁止切段；子图继承后同样不建视图
        } else if (superPodRet == HCCL_E_NOT_FOUND) {
            // 全表无已注册层：单独告警跳过，坏表由后续建图以各自错误报出
            HCCL_WARNING(
                "[RankGraphBuilder][%s] no net layer registered in table, skip building virtual groups", __func__);
            rankGraph_->physicalSuperPodLayer_ = SUPER_POD_LAYER_FORBIDDEN;
        } else if (superPodRet == HCCL_E_PTR) {
            // topo 解析缺失（如 PhyTopo 已初始化但 topoInfo 未发布）：告警后不建虚拟分组视图
            HCCL_WARNING("[RankGraphBuilder][%s] topoInfo is nullptr, skip building virtual groups", __func__);
            rankGraph_->physicalSuperPodLayer_ = SUPER_POD_LAYER_FORBIDDEN;
        } else {
            CHK_RET(superPodRet);
            // 上界随图保存供子图继承，写入方式与 buildLayerSelection_ 一致。
            rankGraph_->physicalSuperPodLayer_ = static_cast<s32>(physicalSuperPodLayer);
            CHK_RET(rankGraph_->BuildVirtualGroups());
        }
    }
    rankGraph_->InitFinish();
    if (selectedLayers_.has_value()) {
        std::string layers;
        for (u32 layer : rankGraph_->GetLevels(myRank_)) {
            if (!layers.empty()) {
                layers += ',';
            }
            layers += std::to_string(layer);
        }
        HCCL_RUN_INFO(
            "[RankGraphBuilder][%s] build success, rank[%d], rankSize[%u], builtNetLayers[%s], commonLayers[%s], "
            "selectedLayers[%s], availableLayers[%s]",
            __func__, myRank_, rankGraph_->GetRankSize(), layers.c_str(),
            hccl::NetLayerSelection::FormatLayers(commonLayers_).c_str(),
            hccl::NetLayerSelection::FormatLayers(selectedLayers_.value()).c_str(),
            hccl::NetLayerSelection::FormatLayers(availableLayers_).c_str());
    }
    return HCCL_SUCCESS;
}

HcclResult RankGraphBuilder::BuildIpIndexMap()
{
    // ipIndex 是原始地址的稳定编号；选层仅限制接口和边，不重排硬件地址索引。
    // 打平所有 netLayer 的 rankAddrs，按 rank 去重排序，用排序后的下标作为 ipIndex
    std::unordered_map<RankId, RankIpIndexList> ipIndexMap;
    for (const auto& rankInfo : rankTable_->ranks) {
        std::vector<IpAddress> sortedAddrs;
        for (const auto& levelInfo : rankInfo.rankLevelInfos) {
            for (const auto& addrInfo : levelInfo.rankAddrs) {
                if (addrInfo.addr == IpAddress()) {
                    continue;
                }
                sortedAddrs.push_back(addrInfo.addr);
            }
        }
        std::sort(sortedAddrs.begin(), sortedAddrs.end());
        sortedAddrs.erase(std::unique(sortedAddrs.begin(), sortedAddrs.end()), sortedAddrs.end());
        if (sortedAddrs.empty()) {
            continue;
        }
        RankIpIndexList entries;
        entries.reserve(sortedAddrs.size());
        for (uint32_t idx = 0; idx < static_cast<uint32_t>(sortedAddrs.size()); ++idx) {
            entries.emplace_back(sortedAddrs[idx], idx);
        }
        ipIndexMap[rankInfo.rankId] = std::move(entries);
    }
    return rankGraph_->SetIpIndexMap(std::move(ipIndexMap));
}

std::unique_ptr<RankTableInfo> RankGraphBuilder::GetRankTableInfo() { return move(rankTable_); }

std::shared_ptr<hccl::TopoInfo> RankGraphBuilder::GetTopoInfo() { return topoInfo_; }

unique_ptr<RankGraph> RankGraphBuilder::RecoverBuild(
    RankTableInfo rankTableInfo, const hccl::TopoInfo& topoInfo, RankId myRank, bool enableVirtualGroups)
{
    topoInfo_ = std::make_shared<hccl::TopoInfo>(topoInfo);
    if (hccl::PhyTopoBuilder::GetInstance().RecoverBuild(*topoInfo_) != HCCL_SUCCESS) {
        return nullptr;
    }

    // 日志前移：先打印后移动，避免打印moved-from对象
    HCCL_INFO("[%s] RankTableInfo[%s]", __func__, rankTableInfo.Describe().c_str());
    rankTable_ = make_unique<RankTableInfo>(std::move(rankTableInfo));

    this->myRank_ = myRank;
    HcclResult graphRet = BuildRankGraph(enableVirtualGroups);
    CHK_PRT_THROW(
        graphRet == HcclResult::HCCL_E_PARA, HCCL_ERROR("[RankGraphBuilder] BuildRankGraph failed, ret[%d]", graphRet),
        InvalidParamsException, "BuildRankGraph failed with param error");
    CHK_PRT_THROW(
        graphRet != HcclResult::HCCL_SUCCESS, HCCL_ERROR("[RankGraphBuilder] BuildRankGraph failed, ret[%d]", graphRet),
        InternalException, "BuildRankGraph failed with internal error");

    HCCL_INFO("[RankGraphBuilder] Build VirtualTopo success!");
    // 优化：超大图全量Dump构造Describe大字符串，日志级别不满足时直接跳过
    if (UNLIKELY(HcclCheckLogLevel(DLOG_DEBUG))) {
        rankGraph_->Dump();
    }
    return std::move(rankGraph_);
}

} // namespace Hccl
