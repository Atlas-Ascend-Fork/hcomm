/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef HCCL_VM_TOPO_ASCEND_CLUSTER_PARSER_H
#define HCCL_VM_TOPO_ASCEND_CLUSTER_PARSER_H

#include <cstdint>
#include <cstring>
#include <json.hpp>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#include "topo_cluster_parser.h"
#include "cmd_cluster_model_utils.h"
#include "sim_common_defs.h"

namespace HcclSim {
namespace Storage {
    class Transaction;
} // namespace Storage
} // namespace HcclSim

using namespace HcclSim;
using namespace std;
using json = nlohmann::json;

enum class HvmClusterStatus { COMM_DOMAIN_UNINIT, COMM_DOMAIN_INIT_DONE };

// ranktable中一个rank的定位: (超节点, server/POD, board)三元组 + board内物理设备id。
// 三元组与serverIdx2Key_的键同口径, 同时用于net_instance_id渲染、local_id计算与错误日志
struct RankDevPos {
    uint32_t superPodId{0};
    uint32_t serverId{0};
    uint32_t boardId{0};
    int devPhyId{0};
};

// ranktable输出的net_layer裁剪策略(由CreateRankTableFile按通信域规模与层数算出):
//   skipLayerAbove2  : 单叶子节点通信域时不输出net_layer>=3的条目
//   allowedNetLayers : net_layer>3(超出layer0~3保留范围)时保留的0~3层集合(空集表示不裁剪)
struct RanktablePrunePolicy {
    bool skipLayerAbove2{false};
    std::set<int> allowedNetLayers;
};

// 单例类，用于解析Ascend集群拓扑, 并初始化动态模型数据
class AscendClusterTopoParser {
public:
    // 单例模式
    static AscendClusterTopoParser& GetInstance()
    {
        static AscendClusterTopoParser instance;
        return instance;
    }

    // 禁用拷贝、移动、赋值运算符
    AscendClusterTopoParser(const AscendClusterTopoParser&) = delete;
    AscendClusterTopoParser& operator=(const AscendClusterTopoParser&) = delete;
    AscendClusterTopoParser(AscendClusterTopoParser&&) = delete;
    AscendClusterTopoParser& operator=(AscendClusterTopoParser&&) = delete;

    // 初始化集群拓扑
    HcclVmResult InitClusterTopo(const std::string& clusterDir);
    // 解析ranktable文件，并初始化通信域表项
    HcclVmResult ParseRanktableAndInitCommDomain(const std::string& ranktablePath);
    // 初始化通信域表项。leafOrder 为空时 rank_id 按 topoMeta map 升序分配(现状行为);
    // hostfile 模式下注入按行序排列的叶子列表(设计文档 §4.4, S4 起由 mock-comm 传入)。
    // rankPlan 非空(hlt模式)时逐 rank 显式指定 rankId/logicDevId, 优先级高于 leafOrder+策略(设计文档 §5.4)。
    HcclVmResult InitCommunicationDomain(
        const TopoMeta& topoMeta, bool withRanktable = false, const LeafOrder* leafOrder = nullptr,
        const RankPlan* rankPlan = nullptr);
    // 获取集群状态
    HvmClusterStatus GetClusterStatus() const { return status_; }
    // 设置集群状态
    void SetClusterStatus(HvmClusterStatus status) { status_ = status; }

private:
    // 私有构造、析构
    AscendClusterTopoParser() = default;
    ~AscendClusterTopoParser() = default;

private:
    HcclVmResult InitClusterStaticTopoData();
    HcclVmResult InitDynamicModelData(const TopoMeta& topoMeta);
    HcclVmResult BuildLevelList(
        const Board& board, const RankDevPos& pos, const std::set<int>& commDomainLocalIds,
        const RanktablePrunePolicy& prunePolicy, json& levelList);
    json BuildRankEntry(
        const Board& board, const RankDevPos& pos, const std::set<int>& commDomainLocalIds,
        const RanktablePrunePolicy& prunePolicy, uint32_t rankId);
    // 每个叶子节点(server形态=server; POD形态=board)一行Server + 一行Host
    uint64_t
    InitServer(uint32_t superPodId, const Server& server, const Board& board, HcclSim::Storage::Transaction& txn);
    // 按IP查EndPoint id: 优先查内存索引ipToEndpointId_(静态拓扑初始化时构建),
    // 未命中回退DB全表查询。返回0表示未找到
    uint64_t FindEndPointIdByIp(const std::string& ip);
    HcclVmResult AddLinkInfo(
        const LinkPortRef* srcPort, const LinkPortRef* dstPort, uint32_t netLayer,
        const std::vector<Protocol>& protocols);
    // 生成 data/ranktable.json。leafOrder 为空时按 topoMeta map 升序遍历叶子(现状行为);
    // hostfile 模式下注入按行序排列的叶子列表, rank_id 依其顺序连续分块(设计文档 §4.4)。
    // rankPlan 非空(hlt模式)时逐 rank 显式指定 rankId/logicDevId, 覆盖 leafOrder+策略路径(设计文档 §5.4)。
    HcclVmResult CreateRankTableFile(
        const TopoMeta& topoMeta, const LeafOrder* leafOrder = nullptr, const RankPlan* rankPlan = nullptr);
    HcclVmResult ParseRanktable(const std::string& ranktablePath, TopoMeta& topoMeta);

private:
    std::string outputFile_{"cluster_topo_data_output.txt"};
    std::string clusterDir_;
    Network network_;
    // (superPodId, serverId, boardId) → Server表主键(一行Server = 一个叶子节点/host节点)
    std::map<uint32_t, std::map<uint32_t, std::map<uint32_t, uint64_t>>> serverIdx2Key_;
    HvmClusterStatus status_{HvmClusterStatus::COMM_DOMAIN_UNINIT};
    // ip -> EndPoint id内存索引: InitPort写入EndPoint时同步构建,
    // 同一IP(portGroup多物理端口共享EID)保留最先插入的id, 与全表查询按rowid序
    // 首个命中(GetOneByPred)的语义一致; 供AddLinkInfo等高频查询使用, 避免全表扫描
    std::unordered_map<std::string, uint64_t> ipToEndpointId_;
};

#endif // HCCL_VM_TOPO_ASCEND_CLUSTER_PARSER_H
