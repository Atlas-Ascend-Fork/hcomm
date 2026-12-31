/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include <algorithm>
#include <arpa/inet.h>
#include <chrono>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits.h>
#include <map>
#include <mutex>
#include <set>
#include <iostream>
#include <string>
#include <thread>
#include <vector>
#include "runtime_state/db_sim_runner_common.h"

#include "sim_log.h"
#include "storage/table_access.h"
#include "runtime_state/db_sim_runner_ops.h"
#include "runtime_state/sim_models.h"
#include "store/store_sim_run_mode.h"
#include "sim_common_api.h"
#include "device_spec/device_spec_registry.h"
#include "device_spec/rank_address_space.h"
#include <json.hpp>

uint64_t g_cur_server_key = 0;

namespace sim::runtime {
thread_local uint64_t g_cur_device_key = 0;
thread_local uint64_t g_cur_comm_key = 0;
thread_local uint32_t g_dpuThreadSlot = 0;

namespace {
    constexpr uint32_t kCommunicatorWaitIntervalMs = 100;
    // 销毁同步(MarkAndSyncCommunicatorDestroy)的"无进展"预算: 自上次观察到已销毁成员数增长起算,
    // 成员持续到达则顺延, 只有连续 300s 无任何新成员到达才判超时(固定总时长在大规模下会把
    // "成员仍在陆续到达"误判为超时)。可经环境变量 HCCL_VM_DESTROY_SYNC_NO_PROGRESS_TIMEOUT_MS
    // 覆盖(主要供测试缩短等待), 不随 HCCL_VM_COMMUNICATOR_WAIT_TIMEOUT_MS 覆盖。
    constexpr uint32_t kCommDestroyNoProgressTimeoutMs = 300000;
    constexpr uint32_t kCommDestroyNoProgressMinTimeoutMs = 100;
    constexpr uint32_t kCommDestroyNoProgressMaxTimeoutMs = 86400000;
    // 超时摘要里最多列出的未到齐 rank 数(按 rank_id 升序取前若干个, 防超长日志)。
    constexpr uint32_t kDestroySyncLaggingSampleLimit = 16;
    // 默认等待预算保持既有行为(60s); 超时预算可经环境变量整体覆盖, 见 GetCommunicatorWaitBudgetMs。
    constexpr uint32_t kCommunicatorWaitDefaultTimeoutMs = 60000;
    constexpr uint32_t kCommunicatorWaitMinTimeoutMs = 1000;
    constexpr uint32_t kCommunicatorWaitMaxTimeoutMs = 86400000;

    /// 通信域等待预算(毫秒): 初始化(WaitCommunicatorReady)与销毁(WaitCommunicatorDestroyReady)
    /// 共用同一解析, 各调用点不单独改常量。环境变量 HCCL_VM_COMMUNICATOR_WAIT_TIMEOUT_MS
    /// 单位毫秒, 合法范围 [1000, 86400000] (1s ~ 24h); 未设置用默认 60000,
    /// 非法/越界告警一次并回退默认。首次解析时输出实际生效值(仅此一次)。
    uint32_t GetCommunicatorWaitBudgetMs()
    {
        static const uint32_t budgetMs = []() -> uint32_t {
            const char* envValue = std::getenv("HCCL_VM_COMMUNICATOR_WAIT_TIMEOUT_MS");
            if (envValue != nullptr && envValue[0] != '\0') {
                char* endptr = nullptr;
                const long value = std::strtol(envValue, &endptr, 10);
                if (endptr != envValue && (*endptr == '\0' || *endptr == '\n')
                    && value >= static_cast<long>(kCommunicatorWaitMinTimeoutMs)
                    && value <= static_cast<long>(kCommunicatorWaitMaxTimeoutMs)) {
                    HCCL_VM_INFO(
                        "communicator wait budget: {} ms (source: HCCL_VM_COMMUNICATOR_WAIT_TIMEOUT_MS)", value);
                    return static_cast<uint32_t>(value);
                }
                HCCL_VM_WARN(
                    "invalid HCCL_VM_COMMUNICATOR_WAIT_TIMEOUT_MS value '{}' (expect integer ms in "
                    "[{}, {}]), fallback to default {} ms",
                    envValue, kCommunicatorWaitMinTimeoutMs, kCommunicatorWaitMaxTimeoutMs,
                    kCommunicatorWaitDefaultTimeoutMs);
            }
            return kCommunicatorWaitDefaultTimeoutMs;
        }();
        return budgetMs;
    }

    /// 销毁同步"无进展"预算(毫秒): 环境变量 HCCL_VM_DESTROY_SYNC_NO_PROGRESS_TIMEOUT_MS,
    /// 合法范围 [100, 86400000]; 未设置或非法时用默认值(首次解析输出实际生效值或告警一次)。
    uint32_t GetDestroySyncNoProgressBudgetMs()
    {
        static const uint32_t budgetMs = []() -> uint32_t {
            const char* envValue = std::getenv("HCCL_VM_DESTROY_SYNC_NO_PROGRESS_TIMEOUT_MS");
            if (envValue != nullptr && envValue[0] != '\0') {
                char* endptr = nullptr;
                const long value = std::strtol(envValue, &endptr, 10);
                if (endptr != envValue && (*endptr == '\0' || *endptr == '\n')
                    && value >= static_cast<long>(kCommDestroyNoProgressMinTimeoutMs)
                    && value <= static_cast<long>(kCommDestroyNoProgressMaxTimeoutMs)) {
                    HCCL_VM_INFO(
                        "communicator destroy sync no-progress budget: {} ms "
                        "(source: HCCL_VM_DESTROY_SYNC_NO_PROGRESS_TIMEOUT_MS)",
                        value);
                    return static_cast<uint32_t>(value);
                }
                HCCL_VM_WARN(
                    "invalid HCCL_VM_DESTROY_SYNC_NO_PROGRESS_TIMEOUT_MS value '{}' (expect integer ms in "
                    "[{}, {}]), fallback to default {} ms",
                    envValue, kCommDestroyNoProgressMinTimeoutMs, kCommDestroyNoProgressMaxTimeoutMs,
                    kCommDestroyNoProgressTimeoutMs);
            }
            return kCommDestroyNoProgressTimeoutMs;
        }();
        return budgetMs;
    }

    /// 失败摘要用: 末次可见性快照中缺失 rank 的数量与前若干个 id。
    std::string SummarizeMissingRanks(const std::vector<bool>& rankSeen)
    {
        uint32_t missing = 0;
        std::string firstIds;
        for (uint32_t rank = 0; rank < rankSeen.size(); ++rank) {
            if (!rankSeen[rank]) {
                ++missing;
                if (firstIds.size() < 48U) { // 只承载前若干个 id, 防超长日志
                    if (!firstIds.empty()) {
                        firstIds += ",";
                    }
                    firstIds += std::to_string(rank);
                }
            }
        }
        return "count=" + std::to_string(missing) + " firstIds=[" + firstIds + "]";
    }

    bool IsValidCommunicatorName(const char* commName)
    {
        // 通信域名称存储在定长数组中，必须在边界内以 '\0' 结束。
        return commName != nullptr
               && ::strnlen(commName, sizeof(sim::runtime::Communicator::comm_id))
                      < sizeof(sim::runtime::Communicator::comm_id);
    }

    const char* SafeCommunicatorName(const char* commName)
    {
        // 日志不能将未终止的定长数组直接按 C 字符串输出。
        return IsValidCommunicatorName(commName) ? commName : "<invalid>";
    }

    std::string CommunicatorNameOf(const char* commId)
    {
        // 定长数组转字符串：只承载边界内的有效字节，避免未终止数组越界读。
        return std::string(commId, ::strnlen(commId, sizeof(sim::runtime::Communicator::comm_id)));
    }

    bool IsSameCommunicator(const sim::runtime::Communicator& record, const char* commName, uint64_t commHash)
    {
        return std::strncmp(record.comm_id, commName, sizeof(record.comm_id)) == 0 && record.comm_hash == commHash;
    }

    HcclSim::Storage::Condition<Communicator> CommunicatorIdentityCondition(const char* commName, uint64_t commHash)
    {
        return HcclSim::Storage::And(
            HcclSim::Storage::Eq(&Communicator::comm_id, CommunicatorNameOf(commName)),
            HcclSim::Storage::Eq(&Communicator::comm_hash, commHash));
    }

    /// 销毁同步超时摘要用: 未到齐成员数量与前若干个 rank_id(按升序)。
    std::string SummarizeUndestroyedRanks(const char* commName, uint64_t commHash)
    {
        const auto undestroyed = HcclSim::Storage::CountMatches<Communicator>(
            CommunicatorIdentityCondition(commName, commHash),
            HcclSim::Storage::Ne(&Communicator::status, static_cast<uint8_t>(COMM_STATUS_DESTROYED)));
        const auto lagging = HcclSim::Storage::Select<Communicator>(
            HcclSim::Storage::And(
                CommunicatorIdentityCondition(commName, commHash),
                HcclSim::Storage::Ne(&Communicator::status, static_cast<uint8_t>(COMM_STATUS_DESTROYED))),
            HcclSim::Storage::OrderBy(&Communicator::rank_id, HcclSim::Storage::SortDirection::ASC),
            HcclSim::Storage::Fields(&Communicator::rank_id),
            HcclSim::Storage::Limit(kDestroySyncLaggingSampleLimit + 1U));
        std::string undestroyedCount = "unknown";
        if (undestroyed.ok() && undestroyed.value.has_value()) {
            undestroyedCount = std::to_string(undestroyed.value->matched);
        }
        std::string firstRanks;
        std::string truncated = "unknown";
        if (lagging.ok() && lagging.value.has_value()) {
            for (std::size_t i = 0; i < lagging.value->size(); ++i) {
                if (i >= kDestroySyncLaggingSampleLimit) {
                    break;
                }
                if (!firstRanks.empty()) {
                    firstRanks += ",";
                }
                firstRanks += std::to_string((*lagging.value)[i].rank_id);
            }
            truncated = lagging.value->size() > kDestroySyncLaggingSampleLimit ? "true" : "false";
        }
        return "undestroyedCount=" + undestroyedCount + " undestroyedFirstRanks=[" + firstRanks
               + "] undestroyedTruncated=" + truncated;
    }

    using json = nlohmann::json;

    // 配置缓存惰性化(函数局部 static): 加载期探测可能早于本 DSO 全局构造, 命名空间级对象未构造即访问会崩溃。
    CommConfigData& GetCommConfigData()
    {
        static CommConfigData* const data = new CommConfigData();
        return *data;
    }
    std::mutex g_comm_config_mutex;
    bool g_comm_config_loaded = false;

    // ranktable条目的显式rank信息(按文件内rank_list顺序): 供BuildCommConfigFromTopoMeta
    // 构建per-rank显式映射(RankEntry)。hasRankId=false表示旧格式无rank_id字段。
    struct RankTableRankInfo {
        uint32_t rankId{0};
        bool hasRankId{false};
        uint32_t spIdx{0};
        uint32_t srvIdx{0};
        uint32_t boardIdx{0};
        uint32_t phyDevId{0};
    };

    // ranktable模式下(proxy进程)解析data/ranktable.json重建topoMeta:
    // 仅支持net_instance_id中携带sp/srv(/board)信息的ranktable(与宿主侧ParseRanktable主路径一致),
    // 旧格式依赖宿主侧network_索引回退的场景不支持, 无法定位的rank直接跳过。
    // rankInfos非空时同步收集每条目的显式rank_id(设计文档§4.4: ranktable为运行侧唯一事实源,
    // 修复旧实现丢弃rank_id导致hostfile乱序/hlt映射被map序重建覆盖的缺陷)
    bool ParseTopoMetaFromRankTableFile(TopoMeta& topoMeta, std::vector<RankTableRankInfo>* rankInfos = nullptr)
    {
        std::string ranktablePath = InstallPath::ResolveToInstallRoot("data/ranktable.json");
        std::ifstream ifs(ranktablePath);
        if (!ifs.is_open()) {
            HCCL_VM_ERROR("failed to open ranktable file: {}", ranktablePath);
            return false;
        }
        json rankTable;
        try {
            rankTable = json::parse(ifs);
        } catch (const json::exception& e) {
            HCCL_VM_ERROR("failed to parse ranktable json: {}", e.what());
            return false;
        }
        if (!rankTable.contains("rank_list") || !rankTable["rank_list"].is_array()) {
            HCCL_VM_ERROR("rank_list not found or not array in ranktable");
            return false;
        }
        for (const auto& rank : rankTable["rank_list"]) {
            uint32_t localId = rank.value("local_id", 0);
            // 入库topoMeta的是**board内物理id**(DB的Device.physical_id口径): 取device_id字段;
            // POD形态下local_id为POD全局id(= board_id * 每board卡数 + board内物理id), 不能直接使用。
            // 兼容无device_id字段的旧ranktable(当时local_id与device_id同值)
            uint32_t devPhyId = rank.contains("device_id") ? rank.value("device_id", 0U) : localId;
            uint32_t spIdx = 0;
            uint32_t srvIdx = 0;
            // boardIdx: POD形态(4层拓扑)下layer0的net_instance_id携带board_{b}段;
            // server形态(3层拓扑)无board段, 归属隐式board0
            uint32_t boardIdx = 0;
            bool found = false;
            const auto& levelList = rank.value("level_list", json::array());
            for (const auto& level : levelList) {
                if (level.value("net_layer", -1) != 0) {
                    continue;
                }
                std::string netInstanceId = level.value("net_instance_id", "");
                // POD形态: sp_{sp}_srv_{srv}_board_{b}_idx_{k}
                unsigned int spTmp = 0;
                unsigned int srvTmp = 0;
                unsigned int boardTmp = 0;
                unsigned int idxTmp = 0;
                if (sscanf(netInstanceId.c_str(), "sp_%u_srv_%u_board_%u_idx_%u", &spTmp, &srvTmp, &boardTmp, &idxTmp)
                    == 4) {
                    spIdx = spTmp;
                    srvIdx = srvTmp;
                    boardIdx = boardTmp;
                    found = true;
                    break;
                }
                // server形态/POD作用域: sp_{sp}_srv_{srv}_idx_{k}; 旧格式: superPod{sp}_rack{srv}
                if (sscanf(netInstanceId.c_str(), "sp_%u_srv_%u", &spIdx, &srvIdx) == 2
                    || sscanf(netInstanceId.c_str(), "superPod%u_rack%u", &spIdx, &srvIdx) == 2) {
                    boardIdx = 0;
                    found = true;
                    break;
                }
            }
            if (!found) {
                HCCL_VM_WARN("rank local_id={} cannot determine superpod/server/board, skip", localId);
                continue;
            }
            topoMeta[spIdx][srvIdx][boardIdx].push_back(devPhyId);
            if (rankInfos != nullptr) {
                RankTableRankInfo info;
                info.spIdx = spIdx;
                info.srvIdx = srvIdx;
                info.boardIdx = boardIdx;
                info.phyDevId = devPhyId;
                if (rank.contains("rank_id") && rank["rank_id"].is_number_unsigned()) {
                    info.rankId = rank["rank_id"].get<uint32_t>();
                    info.hasRankId = true;
                }
                rankInfos->push_back(info);
            }
        }
        return !topoMeta.empty();
    }

    // topoMeta → 通信域叶子节点有序表: map迭代序(podId、serverId、boardId升序)即rankId分配顺序;
    // 一次批量读取Server表建立(pod_id, server_id, board_id)→serverKey索引, 避免逐节点查询。
    // rankInfos非空(ranktable来源)时按其显式rank_id构建data.ranks[]; 为空(topoMeta直建,
    // mock-comm生成侧进程缓存)时按当前策略公式填充(default: logicDevId=rankId%D; pytorch: deviceIdx)。
    bool BuildCommConfigFromTopoMeta(
        const TopoMeta& topoMeta, CommConfigData& data, const std::vector<RankTableRankInfo>* rankInfos = nullptr)
    {
        auto allServersResult = Db::GetByPred<Server>(HcclSim::Storage::All<Server>());
        if (!allServersResult.ok() || !allServersResult.value.has_value()) {
            HCCL_VM_ERROR("cannot read servers for comm config");
            return false;
        }
        std::map<std::tuple<uint32_t, uint32_t, uint32_t>, uint64_t> serverKeyIndex;
        for (const auto& srv : *allServersResult.value) {
            serverKeyIndex[std::make_tuple(static_cast<uint32_t>(srv.pod_id), srv.server_id, srv.board_id)] = srv.id;
        }

        data.servers.clear();
        data.ranks.clear();
        const bool pytorchMode = [] {
            const char* enable = std::getenv("HCCL_VM_ENABLE_PYTORCH");
            return enable != nullptr && std::strcmp(enable, "1") == 0;
        }();
        uint32_t rankOffset = 0;
        for (const auto& [podId, superPod] : topoMeta) {
            for (const auto& [serverId, serverMeta] : superPod) {
                for (const auto& [boardId, nodeMeta] : serverMeta) {
                    auto it = serverKeyIndex.find(std::make_tuple(podId, serverId, boardId));
                    if (it == serverKeyIndex.end()) {
                        HCCL_VM_ERROR(
                            "leaf node not found in static topo: podId={:d}, serverId={:d}, boardId={:d}", podId,
                            serverId, boardId);
                        return false;
                    }
                    const uint64_t serverKey = it->second;
                    const uint32_t devNum = static_cast<uint32_t>(nodeMeta.size());
                    CommConfigServer entry;
                    entry.serverKey = serverKey;
                    entry.podId = podId;
                    entry.serverId = serverId;
                    entry.boardId = boardId;
                    entry.devNum = devNum;
                    entry.rankOffset = rankOffset;
                    entry.phyIds = nodeMeta;
                    data.servers.push_back(std::move(entry));
                    // 生成侧直建路径: 按当前策略公式填充ranks[](与CreateRankTableFile的
                    // logicDevId公式一致, 保证host进程缓存与即将生成的ranktable同源);
                    // ranktable来源路径在下方按显式rank_id统一构建。
                    if (rankInfos == nullptr) {
                        for (uint32_t deviceIdx = 0; deviceIdx < devNum; ++deviceIdx) {
                            RankEntry re;
                            re.rankId = rankOffset + deviceIdx;
                            re.mpiRank = re.rankId;
                            re.serverKey = serverKey;
                            re.logicDevId = pytorchMode ? deviceIdx : re.rankId % devNum;
                            re.phyDevId = nodeMeta[re.logicDevId];
                            data.ranks.push_back(re);
                        }
                    }
                    rankOffset += devNum;
                }
            }
        }
        if (data.servers.empty()) {
            HCCL_VM_ERROR("no valid leaf node in comm config");
            return false;
        }

        if (rankInfos != nullptr) {
            // ranktable来源: rankId取文件显式值; logicDevId以Device表为权威口径
            // (mock-comm侧UpdateDeviceLogicId按yaml ranks序写入, 不能用rank_list出现序推导——
            // 非等卡拓扑下取余选卡会使rank_list的device_id出现序 != yaml序)
            std::map<std::pair<uint64_t, uint32_t>, uint32_t> logicIdByServerPhy;
            auto allDevices = Db::GetByPred<Device>(HcclSim::Storage::All<Device>());
            if (allDevices.ok() && allDevices.value.has_value()) {
                for (const auto& dev : *allDevices.value) {
                    logicIdByServerPhy[{static_cast<uint64_t>(dev.server_id), dev.physical_id}] = dev.logic_id;
                }
            }
            const bool allExplicit
                = !rankInfos->empty()
                  && std::all_of(rankInfos->begin(), rankInfos->end(), [](const RankTableRankInfo& info) {
                         return info.hasRankId;
                     });
            if (!rankInfos->empty() && !allExplicit) {
                HCCL_VM_WARN("ranktable has entries without explicit rank_id, fallback to file-order rank ids "
                             "(please regenerate cluster topo / ranktable)");
            }
            uint32_t seqRankId = 0;
            for (const auto& info : *rankInfos) {
                auto it = serverKeyIndex.find(std::make_tuple(info.spIdx, info.srvIdx, info.boardIdx));
                if (it == serverKeyIndex.end()) {
                    HCCL_VM_WARN(
                        "rank entry leaf not in static topo: sp={:d} srv={:d} board={:d}, skip", info.spIdx,
                        info.srvIdx, info.boardIdx);
                    ++seqRankId;
                    continue;
                }
                RankEntry re;
                re.rankId = allExplicit ? info.rankId : seqRankId;
                re.mpiRank = re.rankId;
                re.serverKey = it->second;
                re.phyDevId = info.phyDevId;
                auto logicIt = logicIdByServerPhy.find({re.serverKey, info.phyDevId});
                if (logicIt != logicIdByServerPhy.end()) {
                    re.logicDevId = logicIt->second;
                } else {
                    HCCL_VM_WARN(
                        "device logic_id not found: serverKey={:d}, phyId={:d}, fallback to phyId", re.serverKey,
                        info.phyDevId);
                    re.logicDevId = info.phyDevId;
                }
                data.ranks.push_back(re);
                ++seqRankId;
            }
            // 按rankId排序并校验[0,N)排列; 非法排列(重复/越界/缺失)时清空ranks[],
            // 消费方回退rankOffset连续块推导(保持旧行为, 不阻断运行)
            std::sort(data.ranks.begin(), data.ranks.end(), [](const RankEntry& a, const RankEntry& b) {
                return a.rankId < b.rankId;
            });
            for (size_t i = 0; i < data.ranks.size(); ++i) {
                if (data.ranks[i].rankId != static_cast<uint32_t>(i)) {
                    HCCL_VM_ERROR(
                        "ranktable rank_id is not a permutation of [0,{:d}): got rank_id={:d} at index {:d} "
                        "(duplicate/out-of-range/missing), fallback to rankOffset-based lookup",
                        data.ranks.size(), data.ranks[i].rankId, i);
                    data.ranks.clear();
                    break;
                }
            }
        }
        return true;
    }

    // 从TopoMetaConfig表项加载通信域配置并缓存(每进程仅一次)
    bool LoadCommConfigData()
    {
        std::lock_guard<std::mutex> lock(g_comm_config_mutex);
        CommConfigData& g_comm_config_data = GetCommConfigData();
        if (g_comm_config_loaded) {
            return true;
        }
        auto ret = Db::GetOneByPred<TopoMetaConfig>(HcclSim::Storage::All<TopoMetaConfig>());
        if (!ret.ok()) {
            HCCL_VM_ERROR("topo meta config not found, please run mock-comm first");
            return false;
        }
        std::string fileName(ret->file_name, ::strnlen(ret->file_name, sizeof(ret->file_name)));
        CommConfigData data;
        if (!ParseCommConfigData(fileName, nullptr, data)) {
            return false;
        }
        g_comm_config_data = std::move(data);
        g_comm_config_loaded = true;
        return true;
    }
} // namespace

bool EnsureEstimateSingleCommDomain(const char* commName, uint64_t commHash, uint32_t rankId)
{
    if (!sim::IsEstimateMode()) {
        return true;
    }
    if (!IsValidCommunicatorName(commName) || commName[0] == '\0') {
        HCCL_VM_ERROR("estimate single-domain guard: invalid communicator name");
        return false;
    }
    // estimate 为单进程评估, 表内只会有本 rank 的行; 扫描本 rank 已注册的通信域,
    // 拒绝第二个不同身份(commName/commHash)的通信域注册。查询失败不拦截,
    // 交由后续插入路径统一报错。
    auto membersResult = Db::GetByPred<Communicator>(HcclSim::Storage::Eq(&Communicator::rank_id, rankId));
    if (!membersResult.ok() || !membersResult.value.has_value()) {
        return true;
    }
    for (const auto& member : *membersResult.value) {
        if (IsSameCommunicator(member, commName, commHash)) {
            continue; // 同一通信域重复初始化(幂等), 放行
        }
        HCCL_VM_ERROR(
            "estimate mode only supports a single communicator domain: rank={} already registered domain "
            "[{}](commHash={}), registering domain [{}](commHash={}) is rejected. "
            "Please run multi-communicator scenarios in normal mode (without --estimate).",
            rankId, CommunicatorNameOf(member.comm_id), member.comm_hash, std::string(commName), commHash);
        return false;
    }
    return true;
}

bool GetOrInsertCommunicator(
    const char* commName, uint32_t rankSize, uint32_t rankId, uint64_t deviceId, uint64_t commHash, uint64_t& commId)
{
    if (!IsValidCommunicatorName(commName) || commName[0] == '\0' || rankSize == 0 || rankId >= rankSize
        || deviceId == 0) {
        HCCL_VM_ERROR(
            "invalid communicator parameters: name={}, rankSize={}, rankId={}, deviceId={}",
            SafeCommunicatorName(commName), rankSize, rankId, deviceId);
        return false;
    }

    if (!EnsureEstimateSingleCommDomain(commName, commHash, rankId)) {
        return false;
    }

    auto membersResult = Db::GetByPred<Communicator>(CommunicatorIdentityCondition(commName, commHash));
    if (membersResult.ok() && membersResult.value.has_value()) {
        for (const auto& member : *membersResult.value) {
            if (member.rank_size != rankSize) {
                HCCL_VM_ERROR("communicator domain conflict: name={}, rankSize={}", commName, rankSize);
                return false;
            }
            if (member.rank_id == rankId) {
                if (member.device_id != deviceId) {
                    HCCL_VM_ERROR(
                        "communicator rank mapping conflict: name={}, rankId={}, "
                        "oldDeviceId={}, newDeviceId={}",
                        commName, rankId, member.device_id, deviceId);
                    return false;
                }
                commId = member.id;
                // 复用表行时清残留销毁状态, 避免旧状态误放行.
                (void)Db::Update<Communicator>(
                    HcclSim::Storage::Eq(&Communicator::id, commId),
                    HcclSim::Storage::Set(&Communicator::status, static_cast<uint8_t>(COMM_STATUS_ACTIVE)));
                return true;
            }
            if (member.device_id == deviceId) {
                HCCL_VM_ERROR(
                    "communicator device mapping conflict: name={}, deviceId={}, "
                    "oldRankId={}, newRankId={}",
                    commName, deviceId, member.rank_id, rankId);
                return false;
            }
        }
    }

    sim::runtime::Communicator record{};
    std::strncpy(record.comm_id, commName, sizeof(record.comm_id) - 1);
    record.comm_hash = commHash;
    record.rank_size = rankSize;
    record.rank_id = rankId;
    record.device_id = deviceId;
    auto inserted = Db::Add<Communicator>(record);
    if (!inserted.ok() || record.id == 0) {
        HCCL_VM_ERROR("insert communicator member failed: name={}, rankId={}, deviceId={}", commName, rankId, deviceId);
        return false;
    }
    commId = record.id;
    HCCL_VM_DEBUG(
        "Insert Communicator member, id={}, commName={}, commHash={}, rankSize={}, rankId={}, deviceId={}", commId,
        std::string(commName), record.comm_hash, record.rank_size, record.rank_id, record.device_id);
    return true;
}

bool WaitCommunicatorReady(const char* commName, uint64_t commHash, uint32_t rankSize)
{
    if (sim::IsEstimateMode()) {
        // estimate 模式为单进程评估: 无跨 rank 成员就绪可等, 直接放行
        HCCL_VM_DEBUG("estimate mode: skip communicator readiness barrier, name={}", SafeCommunicatorName(commName));
        return true;
    }
    if (!IsValidCommunicatorName(commName) || commName[0] == '\0' || rankSize == 0) {
        HCCL_VM_ERROR(
            "invalid communicator readiness parameters: name={}, rankSize={}", SafeCommunicatorName(commName),
            rankSize);
        return false;
    }

    const uint32_t budgetMs = GetCommunicatorWaitBudgetMs();
    const auto startTs = std::chrono::steady_clock::now();
    const auto deadline = startTs + std::chrono::milliseconds(budgetMs);
    // 查询失败与成员未到齐分开计数; 失败时一次性输出实际预算/总耗时/查询统计/
    // 末次数据库返回码/最大已见唯一 rank 数/末次缺失摘要, 轮询期间不打日志。
    uint64_t queryCount = 0;
    uint64_t queryErrorCount = 0;
    int lastDbCode = 0;
    std::string lastDbDiagnostic;
    uint32_t maxUniqueRanks = 0;
    std::vector<bool> lastRankSeen(rankSize, false);
    while (std::chrono::steady_clock::now() < deadline) {
        ++queryCount;
        std::vector<bool> rankSeen(rankSize, false);
        // 就绪轮询只消费 id/rank_id：按需投影收窄读取（不回传通信域名称等
        // 无用字段）；条件与 id 升序保持 GetByPred 既有语义（判据不变）。
        auto recordsResult = HcclSim::Storage::Select<Communicator>(
            CommunicatorIdentityCondition(commName, commHash),
            HcclSim::Storage::OrderBy(&Communicator::id, HcclSim::Storage::SortDirection::ASC),
            HcclSim::Storage::Fields(&Communicator::id, &Communicator::rank_id));
        if (!recordsResult.ok() || !recordsResult.value.has_value()) {
            ++queryErrorCount;
            lastDbCode = static_cast<int>(recordsResult.code);
            lastDbDiagnostic = recordsResult.diagnostic;
            std::this_thread::sleep_for(std::chrono::milliseconds(kCommunicatorWaitIntervalMs));
            continue;
        }
        uint32_t uniqueRanks = 0;
        for (const auto& record : *recordsResult.value) {
            if (record.rank_id < rankSize && !rankSeen[record.rank_id]) {
                rankSeen[record.rank_id] = true;
                ++uniqueRanks;
            }
        }
        if (uniqueRanks > maxUniqueRanks) {
            maxUniqueRanks = uniqueRanks;
        }
        lastRankSeen = std::move(rankSeen);
        if (uniqueRanks == rankSize) {
            return true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(kCommunicatorWaitIntervalMs));
    }
    const auto elapsedMs
        = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - startTs).count();
    HCCL_VM_ERROR(
        "wait communicator ready timeout: name={}, commHash={}, rankSize={}, budgetMs={}, "
        "elapsedMs={}, queries={}, queryErrors={}, lastDbCode={}, lastDbDiagnostic={}, "
        "maxUniqueRanks={}, lastMissing={}",
        SafeCommunicatorName(commName), commHash, rankSize, budgetMs, elapsedMs, queryCount, queryErrorCount,
        lastDbCode, lastDbDiagnostic, maxUniqueRanks, SummarizeMissingRanks(lastRankSeen));
    return false;
}

bool WaitCommunicatorDestroyReady(uint64_t commId)
{
    const auto self = Db::GetById<Communicator>(commId);
    if (!self.ok() || !IsValidCommunicatorName(self->comm_id) || self->comm_id[0] == '\0' || self->rank_size == 0
        || self->rank_id >= self->rank_size) {
        HCCL_VM_ERROR("invalid communicator destroy barrier member id={}", commId);
        return false;
    }

    CommunicatorDestroySync record{};
    std::strncpy(record.comm_id, self->comm_id, sizeof(record.comm_id) - 1);
    record.comm_hash = self->comm_hash;
    record.rank_size = self->rank_size;
    record.rank_id = self->rank_id;
    auto inserted = Db::Add<CommunicatorDestroySync>(record);
    if (!inserted.ok() || record.id == 0) {
        HCCL_VM_ERROR("failed to mark communicator destroy ready: id={}", commId);
        return false;
    }

    const uint32_t budgetMs = GetCommunicatorWaitBudgetMs();
    const auto startTs = std::chrono::steady_clock::now();
    const auto deadline = startTs + std::chrono::milliseconds(budgetMs);
    // 与就绪等待同一预算与同一诊断口径: 查询失败与成员未到齐分开计数。
    uint64_t queryCount = 0;
    uint64_t queryErrorCount = 0;
    int lastDbCode = 0;
    std::string lastDbDiagnostic;
    size_t maxMembersSeen = 0;
    while (std::chrono::steady_clock::now() < deadline) {
        ++queryCount;
        // 数量判据改用数据库端 COUNT 聚合：不再生成成员行集；判据保持
        // 记录数 >= self.rank_size（不改为 COUNT DISTINCT，不添加新判据），
        // maxMembersSeen 统计含义不变（已见记录数）。
        const auto countResult = Db::Count<CommunicatorDestroySync>(HcclSim::Storage::And(
            HcclSim::Storage::Eq(&CommunicatorDestroySync::comm_id, CommunicatorNameOf(self->comm_id)),
            HcclSim::Storage::Eq(&CommunicatorDestroySync::comm_hash, self->comm_hash)));
        if (!countResult.ok() || !countResult.value.has_value()) {
            ++queryErrorCount;
            lastDbCode = static_cast<int>(countResult.code);
            lastDbDiagnostic = countResult.diagnostic;
            std::this_thread::sleep_for(std::chrono::milliseconds(kCommunicatorWaitIntervalMs));
            continue;
        }
        if (*countResult.value > maxMembersSeen) {
            maxMembersSeen = *countResult.value;
        }
        if (*countResult.value >= self->rank_size) {
            return true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(kCommunicatorWaitIntervalMs));
    }
    const auto elapsedMs
        = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - startTs).count();
    HCCL_VM_ERROR(
        "wait communicator destroy barrier timeout: name={}, commHash={}, rankSize={}, "
        "budgetMs={}, elapsedMs={}, queries={}, queryErrors={}, lastDbCode={}, lastDbDiagnostic={}, "
        "maxMembersSeen={}",
        SafeCommunicatorName(self->comm_id), self->comm_hash, self->rank_size, budgetMs, elapsedMs, queryCount,
        queryErrorCount, lastDbCode, lastDbDiagnostic, maxMembersSeen);
    return false;
}

// level 0 专用: 避免快卡提前销毁, 标记本 rank 已调用销毁接口并等待同通信域全部成员到达后再返回
bool MarkAndSyncCommunicatorDestroy(uint64_t commId)
{
    // self 读取、状态标记、轮询查询与成员未到齐分别诊断。
    const auto self = Db::GetById<Communicator>(commId);
    if (!self.ok() || !IsValidCommunicatorName(self->comm_id) || self->comm_id[0] == '\0' || self->rank_size == 0
        || self->rank_id >= self->rank_size) {
        HCCL_VM_ERROR(
            "communicator destroy sync self-read FAILED: id={}, code={}, diagnostic={}", commId,
            static_cast<int>(self.code), self.diagnostic);
        return false;
    }

    // 先标记本 rank 已销毁, 供同通信域其他 rank 感知.
    auto marked = Db::Update<Communicator>(
        HcclSim::Storage::Eq(&Communicator::id, commId),
        HcclSim::Storage::Set(&Communicator::status, static_cast<uint8_t>(COMM_STATUS_DESTROYED)));
    if (!marked.ok()) {
        HCCL_VM_ERROR(
            "communicator destroy status update FAILED: id={}, code={}, diagnostic={}", commId,
            static_cast<int>(marked.code), marked.diagnostic);
        return false;
    }

    // 无进展预算: 自上次观察到"已销毁成员数增长"起算。成员持续到达则不断顺延, 只有连续
    // budgetMs 内没有任何新成员到达才判超时, 避免大规模下把"成员仍在陆续到达"误判为超时。
    const uint32_t budgetMs = GetDestroySyncNoProgressBudgetMs();
    const auto startTs = std::chrono::steady_clock::now();
    auto deadline = startTs + std::chrono::milliseconds(budgetMs);
    uint64_t probeCount = 0;
    uint64_t confirmCount = 0;
    uint64_t queryErrorCount = 0;
    int firstDbCode = 0;
    std::string firstDbDiagnostic;
    int lastDbCode = 0;
    uint64_t destroyedSeen = 0;
    uint32_t backoffMs = 100;
    const auto waitNextPoll = [&]() {
        const auto remainingMs
            = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now())
                  .count();
        const auto sleepMs = std::min<int64_t>(remainingMs, backoffMs + self->rank_id % 10U);
        if (sleepMs > 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(sleepMs));
        }
        backoffMs = std::min(backoffMs * 2U, 200U);
    };
    while (std::chrono::steady_clock::now() < deadline) {
        ++probeCount;
        const auto undestroyedResult = HcclSim::Storage::Select<Communicator>(
            HcclSim::Storage::And(
                CommunicatorIdentityCondition(self->comm_id, self->comm_hash),
                HcclSim::Storage::Ne(&Communicator::status, static_cast<uint8_t>(COMM_STATUS_DESTROYED))),
            HcclSim::Storage::Fields(&Communicator::id), HcclSim::Storage::Limit(1U));
        if (!undestroyedResult.ok() || !undestroyedResult.value.has_value()) {
            ++queryErrorCount;
            lastDbCode = static_cast<int>(undestroyedResult.code);
            if (queryErrorCount == 1) {
                firstDbCode = lastDbCode;
                firstDbDiagnostic = undestroyedResult.diagnostic;
            }
            waitNextPoll();
            continue;
        }
        lastDbCode = 0;
        if (!undestroyedResult.value->empty()) {
            // 仍有成员未到: 以"已销毁成员数"为进展信号, 有增长就刷新无进展计时。
            const auto progressResult = HcclSim::Storage::CountMatches<Communicator>(
                CommunicatorIdentityCondition(self->comm_id, self->comm_hash),
                HcclSim::Storage::Eq(&Communicator::status, static_cast<uint8_t>(COMM_STATUS_DESTROYED)));
            if (!progressResult.ok() || !progressResult.value.has_value()) {
                ++queryErrorCount;
                lastDbCode = static_cast<int>(progressResult.code);
                if (queryErrorCount == 1) {
                    firstDbCode = lastDbCode;
                    firstDbDiagnostic = progressResult.diagnostic;
                }
            } else if (progressResult.value->matched > destroyedSeen) {
                destroyedSeen = progressResult.value->matched;
                deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(budgetMs);
            }
            waitNextPoll();
            continue;
        }

        // 空探测不是成功：在预算内用一次聚合确认非空且全员已销毁。
        if (std::chrono::steady_clock::now() >= deadline) {
            break;
        }
        ++confirmCount;
        const auto countsResult = HcclSim::Storage::CountMatches<Communicator>(
            CommunicatorIdentityCondition(self->comm_id, self->comm_hash),
            HcclSim::Storage::Eq(&Communicator::status, static_cast<uint8_t>(COMM_STATUS_DESTROYED)));
        if (!countsResult.ok() || !countsResult.value.has_value()) {
            ++queryErrorCount;
            lastDbCode = static_cast<int>(countsResult.code);
            if (queryErrorCount == 1) {
                firstDbCode = lastDbCode;
                firstDbDiagnostic = countsResult.diagnostic;
            }
        } else {
            lastDbCode = 0;
            if (countsResult.value->total > 0ULL && countsResult.value->matched == countsResult.value->total) {
                return true;
            }
        }
        waitNextPoll();
    }
    const auto elapsedMs
        = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - startTs).count();
    // 超时摘要: 列出未到齐成员数量与前若干个 rank, 便于直接定位到达偏慢的进程。
    HCCL_VM_ERROR(
        "wait communicator destroy sync timeout: name={}, commHash={}, rankSize={}, "
        "budgetMs={}, elapsedMs={}, probes={}, confirms={}, queryErrors={}, firstDbCode={}, "
        "firstDbDiagnostic={}, lastDbCode={}, destroyedCount={}, {}",
        SafeCommunicatorName(self->comm_id), self->comm_hash, self->rank_size, budgetMs, elapsedMs, probeCount,
        confirmCount, queryErrorCount, firstDbCode, firstDbDiagnostic, lastDbCode, destroyedSeen,
        SummarizeUndestroyedRanks(self->comm_id, self->comm_hash));
    return false;
}

bool GetCommunicatorMembers(uint64_t commId, std::vector<CommunicatorMemberInfo>& members)
{
    members.clear();
    if (commId == 0) {
        HCCL_VM_ERROR("communicator id is not set");
        return false;
    }

    const auto selfMember = Db::GetById<Communicator>(commId);
    if (!selfMember.ok()) {
        HCCL_VM_ERROR("communicator member not found by id:{}", commId);
        return false;
    }

    const auto communicatorMembers
        = Db::GetByPred<Communicator>(CommunicatorIdentityCondition(selfMember->comm_id, selfMember->comm_hash));
    if (!communicatorMembers.ok() || !communicatorMembers.value.has_value() || communicatorMembers.value->empty()) {
        HCCL_VM_ERROR("communicator has no members: commName={}", selfMember->comm_id);
        return false;
    }
    members.reserve(communicatorMembers.value->size());
    for (const sim::runtime::Communicator& member : *communicatorMembers.value) {
        members.push_back({member.id, member.device_id, member.rank_id});
    }
    return true;
}

bool GetCommunicatorName(uint64_t commId, std::string& commName)
{
    commName.clear();
    if (commId == 0) {
        HCCL_VM_ERROR("communicator id is not set");
        return false;
    }

    const auto selfMember = Db::GetById<Communicator>(commId);
    if (!selfMember.ok()) {
        HCCL_VM_ERROR("communicator member not found by id:{}", commId);
        return false;
    }

    if (!IsValidCommunicatorName(selfMember->comm_id) || selfMember->comm_id[0] == '\0') {
        HCCL_VM_ERROR("invalid communicator name for member id:{}", commId);
        return false;
    }
    commName = selfMember->comm_id;
    return true;
}

bool GetCommunicatorIdentity(uint64_t commId, std::string& commName, uint64_t& commHash)
{
    commName.clear();
    commHash = 0;
    if (commId == 0) {
        HCCL_VM_ERROR("communicator id is not set");
        return false;
    }
    const auto selfMember = Db::GetById<Communicator>(commId);
    if (!selfMember.ok() || !IsValidCommunicatorName(selfMember->comm_id) || selfMember->comm_id[0] == '\0') {
        HCCL_VM_ERROR("invalid communicator identity for member id:{}", commId);
        return false;
    }
    commName = selfMember->comm_id;
    commHash = selfMember->comm_hash;
    return true;
}

aclError GetDeviceByLogicId(uint32_t deviceId, sim::runtime::Device& device)
{
    auto ret = Db::GetOneByPred<Device>(HcclSim::Storage::And(
        HcclSim::Storage::Eq(&Device::server_id, g_cur_server_key), HcclSim::Storage::Eq(&Device::logic_id, deviceId)));
    if (!ret.ok()) {
        HCCL_VM_ERROR("cannot find device by logical id {:d}", deviceId);
        return ACL_ERROR_INVALID_PARAM;
    }

    device = *ret;
    return ACL_SUCCESS;
}

aclError GetDeviceByCommRank(uint64_t commId, uint32_t rankId, sim::runtime::Device& device)
{
    if (commId == 0) {
        HCCL_VM_ERROR("communicator id is not set");
        return ACL_ERROR_INVALID_PARAM;
    }
    auto selfMember = Db::GetById<Communicator>(commId);
    if (!selfMember.ok()) {
        HCCL_VM_ERROR("communicator member not found by id:{}", commId);
        return ACL_ERROR_INVALID_PARAM;
    }
    auto rankRet = Db::GetOneByPred<Communicator>(HcclSim::Storage::And(
        CommunicatorIdentityCondition(selfMember->comm_id, selfMember->comm_hash),
        HcclSim::Storage::Eq(&Communicator::rank_id, rankId)));
    if (!rankRet.ok()) {
        HCCL_VM_ERROR("cannot find communicator member: commName={}, rankId={}", selfMember->comm_id, rankId);
        return ACL_ERROR_INVALID_PARAM;
    }
    auto deviceKey = rankRet->device_id;

    auto deviceRet = Db::GetById<Device>(deviceKey);
    if (!deviceRet.ok()) {
        // not find
        HCCL_VM_ERROR(
            "cannot find device for communicator member: commName={}, rankId={}", selfMember->comm_id, rankId);
        return ACL_ERROR_INVALID_PARAM;
    }
    device = *deviceRet;

    return ACL_SUCCESS;
}

aclError GetDeviceIdByCommRank(uint64_t commId, uint32_t rankId, uint32_t& deviceId)
{
    Device device{};
    aclError ret = GetDeviceByCommRank(commId, rankId, device);
    if (ret != ACL_SUCCESS) {
        return ret;
    }
    deviceId = static_cast<uint32_t>(device.id);
    return ACL_SUCCESS;
}

aclError GetDeviceByPhysicalId(uint32_t deviceId, sim::runtime::Device& device)
{
    auto ret = Db::GetOneByPred<Device>(HcclSim::Storage::And(
        HcclSim::Storage::Eq(&Device::server_id, g_cur_server_key),
        HcclSim::Storage::Eq(&Device::physical_id, deviceId)));
    if (!ret.ok()) {
        HCCL_VM_ERROR("cannot find device by physical id {:d}, server_key {:d}", deviceId, g_cur_server_key);
        return ACL_ERROR_INVALID_PARAM;
    }
    HCCL_VM_DEBUG("device.physical_id = {:d}, serverkey = {:d}", ret->physical_id, g_cur_server_key);

    device = *ret;
    return ACL_SUCCESS;
}

aclError GetServerByKey(uint64_t serverKey, sim::runtime::Server& server)
{
    auto ret = Db::GetById<Server>(serverKey);
    if (!ret.ok()) {
        HCCL_VM_ERROR("cannot find server by key {:d}", serverKey);
        return ACL_ERROR_INVALID_PARAM;
    }

    server = *ret;
    return ACL_SUCCESS;
}

static aclError GetDeviceByServerKeyAndPhysicalId(uint64_t serverKey, uint32_t deviceId, sim::runtime::Device& device)
{
    auto ret = Db::GetOneByPred<Device>(HcclSim::Storage::And(
        HcclSim::Storage::Eq(&Device::server_id, serverKey), HcclSim::Storage::Eq(&Device::physical_id, deviceId)));
    if (!ret.ok()) {
        HCCL_VM_ERROR("cannot find device by server key {:d}, physical id {:d}", serverKey, deviceId);
        return ACL_ERROR_INVALID_PARAM;
    }

    device = *ret;
    return ACL_SUCCESS;
}

aclError UpdateDeviceLogicId(uint64_t serverKey, uint32_t phyDevId, uint32_t logicDevId, uint32_t userId)
{
    sim::runtime::Device device{};
    auto ret = GetDeviceByServerKeyAndPhysicalId(serverKey, phyDevId, device);
    if (ret != ACL_SUCCESS) {
        return ACL_ERROR_INVALID_PARAM;
    }

    auto deviceKey = device.id;
    Db::Update<Device>(
        HcclSim::Storage::Eq(&Device::id, deviceKey), HcclSim::Storage::Set(&Device::logic_id, logicDevId),
        HcclSim::Storage::Set(&Device::user_id, userId),
        // 标记设备已编入通信域（在线）：runner listener 按 status=1 计数在线设备，
        // drvGetDevNum 按 (server_id, status=1) 计数本 server 在域设备数
        HcclSim::Storage::Set(&Device::status, (uint32_t)1));

    return ACL_SUCCESS;
}

bool ResetAllDeviceLogicId()
{
    auto allDevices = Db::GetByPred<Device>(HcclSim::Storage::All<Device>());
    if (!allDevices.ok() || !allDevices.value.has_value() || allDevices.value->empty()) {
        HCCL_VM_ERROR("cannot find any device");
        return false;
    }

    for (auto& device : *allDevices.value) {
        auto deviceKey = device.id;
        Db::Update<Device>(
            HcclSim::Storage::Eq(&Device::id, deviceKey), HcclSim::Storage::Set(&Device::logic_id, (uint32_t)0xFFFF),
            // 重置设备状态，防止残留 status=1 干扰后续 aclrtGetDeviceCount
            HcclSim::Storage::Set(&Device::status, (uint32_t)0),
            HcclSim::Storage::Set(&Device::user_id, (uint32_t)0xFFFF));
    }

    return true;
}

aclError UpdateSuperDeviceId(uint32_t logicDevId, uint32_t superDeviceId)
{
    sim::runtime::Device device{};
    auto ret = GetDeviceByLogicId(logicDevId, device);
    if (ret != ACL_SUCCESS) {
        return ACL_ERROR_INVALID_PARAM;
    }

    auto deviceKey = device.id;
    Db::Update<Device>(
        HcclSim::Storage::Eq(&Device::id, deviceKey), HcclSim::Storage::Set(&Device::super_device_id, superDeviceId));

    return ACL_SUCCESS;
}

aclError GetCcuFromDeviceByDieId(uint64_t deviceKey, uint8_t dieId, sim::runtime::Ccu& ccu)
{
    auto ret = Db::GetOneByPred<Ccu>(HcclSim::Storage::And(
        HcclSim::Storage::Eq(&Ccu::device_id, deviceKey), HcclSim::Storage::Eq(&Ccu::die_id, dieId)));
    if (!ret.ok()) {
        HCCL_VM_ERROR("cannot find ccu from device {:d} by die {:d}", deviceKey, static_cast<uint32_t>(dieId));
        return ACL_ERROR_INVALID_PARAM;
    }

    ccu = *ret;
    return ACL_SUCCESS;
}

/*==================== device 规格查询（设计文档 §4.8.3）====================*/

namespace {
    /**
     * @brief device 规格解析缓存（进程级）。
     *
     * 缓存前提：`Device.soc_version` 与 `Ccu.resource_addr` 都是 Scope::Static 列，
     * 由 InitClusterStaticTopoData 在 start 阶段一次性写入，运行期不变；而 `Db::` 薄层
     * 按合同不缓存（每次调用一条 SQL：SQLite 一次 prepare+step，MariaDB 一次往返），
     * 且全部进程共享同一个 data/hccl_sim.db（WAL + busy_timeout），逐卡逐次解析会随
     * 卡数线性放大数据库压力。
     *
     * 只缓存"已成功解析"的结果：失败路径保持原样每次读库并重打 ERROR，
     * 以免把一次瞬时失败固化成永久错误。
     * 失效入口：ResetDeviceSpecCache()。
     */
    struct DeviceSpecCache {
        std::mutex mutex;
        /// deviceKey → Device.soc_version（仅缓存非空值，见 LoadSocVersion）
        std::map<uint64_t, std::string> socVersion;
        /// (deviceKey, dieId) → CCU 资源基址（仅缓存非 0）
        std::map<std::pair<uint64_t, uint32_t>, uint64_t> ccuBase;
    };

    DeviceSpecCache& SpecCache()
    {
        static DeviceSpecCache cache;
        return cache;
    }

    /// 取缓存的 soc_version；未命中返回 false（不读库）。
    bool LookupCachedSocVersion(uint64_t deviceKey, std::string& socVer)
    {
        auto& cache = SpecCache();
        std::lock_guard<std::mutex> lock(cache.mutex);
        const auto it = cache.socVersion.find(deviceKey);
        if (it == cache.socVersion.end()) {
            return false;
        }
        socVer = it->second;
        return true;
    }

    /// 读 Device 行取 soc_version 并写缓存；行不存在返回 false。
    /// ★ 只缓存非空 soc_version：空值意味着该行还没被拓扑初始化填好（或配置缺失），
    ///   缓存下来会让后续填好的值永远读不到，故空值保持每次读库（与改造前一致）。
    bool LoadSocVersion(uint64_t deviceKey, std::string& socVer, const char* who)
    {
        if (LookupCachedSocVersion(deviceKey, socVer)) {
            return true;
        }
        auto dev = Db::GetById<Device>(deviceKey);
        if (!dev.ok()) {
            HCCL_VM_ERROR("{}: cannot find device {:d}", who, deviceKey);
            return false;
        }
        socVer.assign(dev->soc_version);
        if (socVer.empty()) {
            return true;
        }
        auto& cache = SpecCache();
        std::lock_guard<std::mutex> lock(cache.mutex);
        cache.socVersion[deviceKey] = socVer;
        return true;
    }

    bool LookupCachedCcuBase(uint64_t deviceKey, uint32_t dieId, uint64_t& baseAddr)
    {
        auto& cache = SpecCache();
        std::lock_guard<std::mutex> lock(cache.mutex);
        const auto it = cache.ccuBase.find({deviceKey, dieId});
        if (it == cache.ccuBase.end()) {
            return false;
        }
        baseAddr = it->second;
        return true;
    }

    void CacheCcuBase(uint64_t deviceKey, uint32_t dieId, uint64_t baseAddr)
    {
        if (baseAddr == 0) {
            return;
        }
        auto& cache = SpecCache();
        std::lock_guard<std::mutex> lock(cache.mutex);
        cache.ccuBase[{deviceKey, dieId}] = baseAddr;
    }

    /// 由 soc_version 走 DeviceSpecRegistry（纯内存）取规格；必要时先加载 yaml。
    const devspec::DeviceSpec* FindSpecBySocVersion(const std::string& socVer)
    {
        auto& reg = devspec::DeviceSpecRegistry::GetInstance();
        if (reg.Size() == 0) {
            (void)reg.LoadAll(); // 只读 config/device/*.yaml，不依赖 DB
        }
        return socVer.empty() ? nullptr : reg.FindBySocVersion(socVer);
    }
} // namespace

void ResetDeviceSpecCache()
{
    auto& cache = SpecCache();
    std::lock_guard<std::mutex> lock(cache.mutex);
    cache.socVersion.clear();
    cache.ccuBase.clear();
}

aclError GetDeviceSpecByName(const std::string& name, sim::runtime::DeviceSpec& out)
{
    auto ret = Db::GetOneByPred<DeviceSpec>(HcclSim::Storage::Eq(&DeviceSpec::name, name));
    if (!ret.ok()) {
        HCCL_VM_ERROR("cannot find device spec by name {:s}", name);
        return ACL_ERROR_INVALID_PARAM;
    }
    out = *ret;
    return ACL_SUCCESS;
}

aclError GetDeviceSpecByDeviceKey(uint64_t deviceKey, sim::runtime::DeviceSpec& out)
{
    // 经 DeviceSpecBinding 关联（§4.8.4 / D13）：不给 Device 加 FK 列，
    // 以规避 Table(Version(n)) 变更语义不明（O10）。
    auto binding = Db::GetOneByPred<DeviceSpecBinding>(HcclSim::Storage::Eq(&DeviceSpecBinding::device_id, deviceKey));
    if (!binding.ok()) {
        HCCL_VM_ERROR("cannot find device spec binding for device {:d}", deviceKey);
        return ACL_ERROR_INVALID_PARAM;
    }
    auto spec = Db::GetById<DeviceSpec>(binding->spec_id);
    if (!spec.ok()) {
        HCCL_VM_ERROR("cannot find device spec id {:d} bound to device {:d}", binding->spec_id, deviceKey);
        return ACL_ERROR_INVALID_PARAM;
    }
    out = *spec;
    return ACL_SUCCESS;
}

bool GetDeviceSpecRegions(uint64_t specId, std::vector<sim::runtime::DeviceSpecRegion>& out)
{
    out.clear();
    auto ret = Db::GetByPred<DeviceSpecRegion>(HcclSim::Storage::Eq(&DeviceSpecRegion::spec_id, specId));
    if (!ret.ok() || !ret.value.has_value()) {
        HCCL_VM_ERROR("cannot read device spec regions for spec {:d}", specId);
        return false;
    }
    out = *ret.value;
    std::sort(out.begin(), out.end(), [](const DeviceSpecRegion& a, const DeviceSpecRegion& b) {
        return a.offset < b.offset;
    });
    return true;
}

bool GetDeviceSpecMsWindows(uint64_t specId, std::vector<sim::runtime::DeviceSpecMsWindow>& out)
{
    out.clear();
    auto ret = Db::GetByPred<DeviceSpecMsWindow>(HcclSim::Storage::Eq(&DeviceSpecMsWindow::spec_id, specId));
    if (!ret.ok() || !ret.value.has_value()) {
        HCCL_VM_ERROR("cannot read device spec ms windows for spec {:d}", specId);
        return false;
    }
    out = *ret.value;
    std::sort(out.begin(), out.end(), [](const DeviceSpecMsWindow& a, const DeviceSpecMsWindow& b) {
        return a.ccua_index < b.ccua_index;
    });
    return true;
}

bool GetDeviceSpecDies(uint64_t specId, std::vector<sim::runtime::DeviceSpecDie>& out)
{
    out.clear();
    auto ret = Db::GetByPred<DeviceSpecDie>(HcclSim::Storage::Eq(&DeviceSpecDie::spec_id, specId));
    if (!ret.ok() || !ret.value.has_value()) {
        HCCL_VM_ERROR("cannot read device spec dies for spec {:d}", specId);
        return false;
    }
    out = *ret.value;
    std::sort(out.begin(), out.end(), [](const DeviceSpecDie& a, const DeviceSpecDie& b) {
        return a.die_id < b.die_id;
    });
    return true;
}

bool GetDeviceSpecPartitions(uint64_t specId, std::vector<sim::runtime::DeviceSpecPartition>& out)
{
    out.clear();
    auto ret = Db::GetByPred<DeviceSpecPartition>(HcclSim::Storage::Eq(&DeviceSpecPartition::spec_id, specId));
    if (!ret.ok() || !ret.value.has_value()) {
        HCCL_VM_ERROR("cannot read device spec partitions for spec {:d}", specId);
        return false;
    }
    out = *ret.value;
    std::sort(out.begin(), out.end(), [](const DeviceSpecPartition& a, const DeviceSpecPartition& b) {
        return a.offset < b.offset;
    });
    return true;
}

bool GetAllDeviceSpecs(std::vector<sim::runtime::DeviceSpec>& out)
{
    out.clear();
    auto ret = Db::GetByPred<DeviceSpec>(HcclSim::Storage::All<DeviceSpec>());
    if (!ret.ok() || !ret.value.has_value()) {
        HCCL_VM_ERROR("cannot read device spec table");
        return false;
    }
    out = *ret.value;
    std::sort(out.begin(), out.end(), [](const DeviceSpec& a, const DeviceSpec& b) {
        return std::string(a.name) < std::string(b.name);
    });
    return true;
}

bool GetCcuResourceBaseAddr(uint64_t deviceKey, uint32_t dieId, uint64_t& baseAddr)
{
    baseAddr = 0;

    // ⓪ 缓存命中：基址是静态数据，同一 (device, die) 只解析一次
    if (LookupCachedCcuBase(deviceKey, dieId, baseAddr)) {
        return true;
    }

    // ① DB 优先：Ccu.resource_addr 由 InitClusterStaticTopoData → FillCcu 写入
    Ccu ccu{};
    if (GetCcuFromDeviceByDieId(deviceKey, static_cast<uint8_t>(dieId), ccu) == ACL_SUCCESS && ccu.resource_addr != 0) {
        baseAddr = ccu.resource_addr;
        CacheCcuBase(deviceKey, dieId, baseAddr);
        return true;
    }

    // ② 回退：按 device 的 soc_version 读 yaml 规格推导（mock-comm 等不落库路径，§4.8.7 / O9）
    std::string socVer;
    if (!LoadSocVersion(deviceKey, socVer, "GetCcuResourceBaseAddr")) {
        return false;
    }
    const devspec::DeviceSpec* spec = FindSpecBySocVersion(socVer);
    if (spec == nullptr) {
        HCCL_VM_ERROR(
            "device {:d} soc_version \"{}\" matched no device spec, "
            "and Ccu.resource_addr is empty in DB -- refusing to fall back to hard-coded constants "
            "(design doc section 2.2)",
            deviceKey, socVer);
        return false;
    }
    uint32_t rankIdx = 0;
    if (!devspec::RankAddressSpace::RankIdxOfDeviceKey(deviceKey, rankIdx)) {
        HCCL_VM_ERROR("invalid deviceKey {:d} (see O14 id space inconsistency)", deviceKey);
        return false;
    }
    const devspec::RankAddressSpace ras(spec->addr);
    baseAddr = ras.CcuDieBase(rankIdx, dieId);
    if (baseAddr == 0) {
        HCCL_VM_ERROR("dieId {} out of range (spec {} die_num={})", dieId, spec->name, spec->dieNum);
        return false;
    }
    CacheCcuBase(deviceKey, dieId, baseAddr);
    HCCL_VM_INFO("dev={:d} die={} -> {:#x} (yaml fallback path, spec={})", deviceKey, dieId, baseAddr, spec->name);
    return true;
}

const devspec::DeviceSpec* GetDeviceSpec(uint64_t deviceKey)
{
    std::string socVer;
    if (!LoadSocVersion(deviceKey, socVer, "GetDeviceSpec")) {
        return nullptr;
    }
    const devspec::DeviceSpec* spec = FindSpecBySocVersion(socVer);
    if (spec == nullptr) {
        HCCL_VM_ERROR(
            "device {:d} soc_version \"{}\" matched no device spec ({}) -- "
            "refusing to fall back to hard-coded constants (design doc section 2.2)",
            deviceKey, socVer, devspec::DeviceSpecRegistry::GetInstance().LastError());
        return nullptr;
    }
    return spec;
}

// 只读获取指定 Device 的硬件默认核数，不回写 g_aivCoreNum/g_cubeCoreNum
bool GetHardwareCoreCounts(uint64_t deviceKey, uint32_t& vectorCoreNum, uint32_t& cubeCoreNum)
{
    std::string socVer;
    if (!LoadSocVersion(deviceKey, socVer, "GetHardwareCoreCounts")) {
        return false;
    }
    const sim::devspec::DeviceSpec* spec = FindSpecBySocVersion(socVer);
    if (spec == nullptr) {
        HCCL_VM_ERROR("hardware spec not found, deviceKey={}, socVersion={}", deviceKey, socVer);
        return false;
    }
    vectorCoreNum = spec->vectorCoreNum;
    cubeCoreNum = spec->cubeCoreNum;
    return true;
}

aclError GetContextByDevId(uint32_t deviceId, sim::runtime::Context& context)
{
    auto ret = Db::GetOneByPred<Context>(HcclSim::Storage::And(
        HcclSim::Storage::Eq(&Context::device_id, (uint64_t)deviceId),
        HcclSim::Storage::Eq(&Context::is_default, (uint8_t)1)));
    if (!ret.ok()) {
        HCCL_VM_ERROR("cannot find context by logical device id {:d}", deviceId);
        return ACL_ERROR_INVALID_PARAM;
    }

    context = *ret;
    return ACL_SUCCESS;
}

aclError GetPortByName(uint64_t serverKey, uint32_t phyDevId, const std::string& name, sim::runtime::Port& port)
{
    sim::runtime::Device device{};
    auto ret1 = GetDeviceByServerKeyAndPhysicalId(serverKey, phyDevId, device);
    if (ret1 != ACL_SUCCESS) {
        HCCL_VM_ERROR("get device by physical device id({:d}) failed", phyDevId);
        return ret1;
    }

    auto deviceKey = device.id;
    auto ret2 = Db::GetOneByPred<Port>(HcclSim::Storage::And(
        HcclSim::Storage::Eq(&Port::device_id, deviceKey), HcclSim::Storage::Eq(&Port::name, name)));
    if (!ret2.ok()) {
        HCCL_VM_ERROR("cannot find port by device:{:d} name:{}", deviceKey, name.c_str());
        return ACL_ERROR_INVALID_PARAM;
    }

    port = *ret2;
    return ACL_SUCCESS;
}

aclError GetEndPointByIpAddr(const std::string& ip, sim::runtime::EndPoint& endPoint)
{
    auto ret = Db::GetOneByPred<EndPoint>(HcclSim::Storage::Eq(&EndPoint::ip_addr, ip));
    if (!ret.ok()) {
        HCCL_VM_ERROR("cannot find EndPoint by ip addr:{}", ip.c_str());
        return ACL_ERROR_INVALID_PARAM;
    }
    endPoint = *ret;
    return ACL_SUCCESS;
}

// 可转化为IPv4的EID有两种格式:
//   IPv4兼容: ::1.1.0.1       高12字节全0
//   IPv4映射: ::ffff:1.1.0.1  高10字节全0, 紧跟0xffff
static bool IsEidConvertibleToIpv4(const Eid& eid)
{
    constexpr uint32_t ipv4Len = sizeof(struct in_addr);   // 低4字节: IPv4地址
    constexpr uint32_t prefixLen = URMA_EID_LEN - ipv4Len; // 高12字节: 格式前缀
    // IPv4兼容 ::1.1.0.1
    static constexpr uint8_t ipv4CompatiblePrefix[prefixLen] = {};
    // IPv4映射 ::ffff:1.1.0.1
    static constexpr uint8_t ipv4MappedPrefix[prefixLen] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff};

    bool isIpv4Compatible = true; // IPv4兼容 ::1.1.0.1
    bool isIpv4Mapped = true;     // IPv4映射 ::ffff:1.1.0.1
    for (uint32_t i = 0; i < prefixLen; i++) {
        isIpv4Compatible = isIpv4Compatible && (eid.raw[i] == ipv4CompatiblePrefix[i]);
        isIpv4Mapped = isIpv4Mapped && (eid.raw[i] == ipv4MappedPrefix[i]);
    }
    return isIpv4Compatible || isIpv4Mapped;
}

aclError GetEndPointByEid(const IpAddress& addr, sim::runtime::EndPoint& endPoint)
{
    const auto addrEid = addr.GetEid();
    std::vector<uint8_t> eidBytes(addrEid.raw, addrEid.raw + URMA_EID_LEN);
    auto ret = Db::GetOneByPred<EndPoint>(HcclSim::Storage::Eq(&EndPoint::eid, eidBytes));
    if (ret.ok()) {
        endPoint = *ret;
        return ACL_SUCCESS;
    }
    // 可转化为IPv4的EID(IPv4兼容::1.1.0.1 / IPv4映射::ffff:1.1.0.1)回退: 按低4字节IPv4串查ip_addr
    struct in_addr v4 {};
    memcpy(&v4, addrEid.raw + URMA_EID_LEN - sizeof(v4), sizeof(v4));
    const bool isConvertibleToIpv4 = (IsEidConvertibleToIpv4(addrEid) && v4.s_addr != 0);
    if (isConvertibleToIpv4) {
        char ipStr[INET_ADDRSTRLEN] = {0};
        if (inet_ntop(AF_INET, &v4, ipStr, sizeof(ipStr)) != nullptr
            && GetEndPointByIpAddr(std::string(ipStr), endPoint) == ACL_SUCCESS) {
            return ACL_SUCCESS;
        }
    }
    HCCL_VM_ERROR("cannot find EndPoint by eid:{}", addr.EidToHexString().c_str());
    return ACL_ERROR_INVALID_PARAM;
}

aclError GetEndPointByEidOrIpV4(const IpAddress& addr, sim::runtime::EndPoint& endPoint)
{
    const Eid eid = addr.GetEid();
    const bool isConvertibleToIpv4 = (IsEidConvertibleToIpv4(eid) && eid.in4.addr != 0);
    if (isConvertibleToIpv4) {
        // 可转化为IPv4的EID(IPv4兼容/IPv4映射)高位与真实EID字节不匹配, 直接按IPv4串查ip_addr
        struct in_addr v4 {};
        memcpy(&v4, eid.raw + URMA_EID_LEN - sizeof(v4), sizeof(v4));
        char ipStr[INET_ADDRSTRLEN] = {0};
        if (inet_ntop(AF_INET, &v4, ipStr, sizeof(ipStr)) == nullptr) {
            HCCL_VM_ERROR("inet_ntop failed");
            return ACL_ERROR_INVALID_PARAM;
        }
        return GetEndPointByIpAddr(std::string(ipStr), endPoint);
    }
    return GetEndPointByEid(addr, endPoint);
}

bool GetRankIdByEid(const IpAddress& addr, uint32_t& rankId)
{
    // 按EID查ranktable.json记录的rankId(RankEidMap表); estimate模式Communicator表无对端行, 对端rank以此为准
    const auto addrEid = addr.GetEid();
    std::vector<uint8_t> eidBytes(addrEid.raw, addrEid.raw + URMA_EID_LEN);
    auto ret = Db::GetOneByPred<RankEidMap>(HcclSim::Storage::Eq(&RankEidMap::eid, eidBytes));
    if (!ret.ok()) {
        HCCL_VM_ERROR("failed to find rank by eid={}", addr.EidToHexString().c_str());
        return false;
    }
    rankId = ret->rank_id;
    return true;
}

aclError GetPortById(uint64_t portId, sim::runtime::Port& port)
{
    auto ret = Db::GetById<Port>(portId);
    if (!ret.ok()) {
        HCCL_VM_ERROR("cannot find port by id: {:d}", portId);
        return ACL_ERROR_INVALID_PARAM;
    }

    port = *ret;
    return ACL_SUCCESS;
}

bool GetCommRankByDeviceId(uint64_t commId, uint64_t deviceId, uint32_t& rankId)
{
    // 建域并发窗口（2026-09-17 修复）：256 宿主并发建域时，rank 启动参差
    // 导致部分宿主的成员行尚未插入，而其他 rank 的设备进程已经开始解析
    // 引用这些行的 SQE（FR1/R3K4/R5K1 取证 391,680 次 NOT_FOUND）。
    // 修复：短暂退避重试等待写入方完成——上限 60s（可通过环境变量
    // HCCL_VM_DB_WAIT_TIMEOUT_MS 调整），覆盖实测最大初始化参差 16.7s。
    // 超时后返回 false（与旧行为一致），但日志明确标识等待超时。
    if (commId == 0) {
        HCCL_VM_ERROR("communicator id is not set");
        return false;
    }

    static const auto waitTimeout = [] {
        const char* env = std::getenv("HCCL_VM_DB_WAIT_TIMEOUT_MS");
        return env != nullptr ? std::chrono::milliseconds(std::atoi(env)) : std::chrono::milliseconds(60000);
    }();
    const auto deadline = std::chrono::steady_clock::now() + waitTimeout;
    constexpr auto kRetryInterval = std::chrono::milliseconds(100);
    bool firstRetryLogged = false;

    auto selfMember = Db::GetById<Communicator>(commId);
    auto member = decltype(selfMember.ok(), Db::GetOneByPred<Communicator>(
        HcclSim::Storage::And(
            CommunicatorIdentityCondition(selfMember->comm_id, selfMember->comm_hash),
            HcclSim::Storage::Eq(&Communicator::device_id, deviceId)))){};

    while (true) {
        if (selfMember.ok()) {
            member = Db::GetOneByPred<Communicator>(HcclSim::Storage::And(
                CommunicatorIdentityCondition(selfMember->comm_id, selfMember->comm_hash),
                HcclSim::Storage::Eq(&Communicator::device_id, deviceId)));
            if (member.ok()) {
                break; // 全链命中
            }
        }
        if (std::chrono::steady_clock::now() >= deadline) {
            HCCL_VM_ERROR(
                "communicator member not found by id:{} after {}ms wait "
                "(peer host may not have completed init)",
                commId, waitTimeout.count());
            return false;
        }
        if (!firstRetryLogged) {
            HCCL_VM_WARN(
                "communicator {} member not yet available, waiting up to {}ms...", commId, waitTimeout.count());
            firstRetryLogged = true;
        }
        std::this_thread::sleep_for(kRetryInterval);
        // 重试时重新读自身行（自身行不太可能消失，但保持一致性）
        selfMember = Db::GetById<Communicator>(commId);
    }

    rankId = member->rank_id;
    return true;
}

uint32_t GetAICpuCount(uint64_t deviceId)
{
    // ACL_DEV_ATTR_AICPU_CORE_NUM AI CPU数量。
    auto ret = Db::GetOneByPred<Device>(HcclSim::Storage::Eq(&Device::logic_id, deviceId));
    if (!ret.ok()) {
        HCCL_VM_ERROR("cannot find device by physical id {:d}", deviceId);
        return 0; // 设备不存在：维持返回 0
    }

    // TaskSchedulerDevice 尚无生产落库方（二期落表），当前固定返回默认值。
    constexpr uint32_t kDefaultAICpuCount = 6;
    return kDefaultAICpuCount;
}

uint32_t GetAICoreCount(uint64_t deviceId)
{
    // ACL_DEV_ATTR_AICORE_CORE_NUM AI Core数量。
    auto ret = Db::GetOneByPred<Device>(HcclSim::Storage::Eq(&Device::logic_id, deviceId));
    if (!ret.ok()) {
        HCCL_VM_ERROR("cannot find device by physical id {:d}", deviceId);
        return 0;
    }

    auto deviceIdx = ret->id;

    // 数据库端 COUNT 聚合：只取 Scalar scheduler 数量，不加载行集。
    return static_cast<uint32_t>(Db::Count<TaskSchedulerDevice>(
                                     HcclSim::Storage::And(
                                         HcclSim::Storage::Eq(&TaskSchedulerDevice::device_id, deviceIdx),
                                         HcclSim::Storage::Eq(&TaskSchedulerDevice::type, (uint8_t)TS_DEV_TYPE_SCALAR)))
                                     .value_or(0U));
}

// 查询物理规格不能改写 aclrtSetDeviceResLimit 设置的进程限核值。
// 不同服务器可以复用相同的逻辑设备号，先在当前服务器内定位设备。
uint32_t GetVectorCoreCount(uint64_t deviceId)
{
    Device device{};
    if (GetDeviceByLogicId(deviceId, device) != ACL_SUCCESS) {
        return 0;
    }
    const auto* spec = GetDeviceSpec(device.id);
    return spec ? spec->vectorCoreNum : 0;
}

std::string GetHardwareTypeByDevice(uint64_t deviceId)
{
    auto device = Db::GetOneByPred<Device>(HcclSim::Storage::Eq(&Device::logic_id, deviceId));
    if (!device.ok()) {
        HCCL_VM_ERROR("cannot find device by physical id {:d}", deviceId);
        return "";
    }

    auto server = Db::GetById<Server>(device->server_id);
    if (!server.ok()) {
        HCCL_VM_ERROR("cannot find server by id {:d}", device->server_id);
        return "";
    }

    return std::string(server->hardware_type);
}

uint32_t GetCubeCoreCount(uint64_t deviceId)
{
    Device device{};
    if (GetDeviceByLogicId(deviceId, device) != ACL_SUCCESS) {
        return 0;
    }
    const auto* spec = GetDeviceSpec(device.id);
    return spec ? spec->cubeCoreNum : 0;
}

std::set<uint64_t> GetUsedServerNum()
{
    try {
        auto allDevicesResult = Db::GetByPred<Device>(HcclSim::Storage::Eq(&Device::status, (uint32_t)1));
        if (!allDevicesResult.ok() || !allDevicesResult.value.has_value()) {
            return {};
        }
        std::set<uint64_t> usedServerIds;
        for (const auto& device : *allDevicesResult.value) {
            usedServerIds.insert(device.server_id);
        }
        return usedServerIds;
    } catch (const std::exception& e) {
        HCCL_VM_ERROR("exception: {}", e.what());
        return {};
    }
}

namespace {
    // hltRankInfo 进程级缓存: 业务进程生命周期内文件不变, 仅首次调用解析;
    // 路径变化(理论上不应发生)时重新解析并告警。
    // 缓存惰性化(函数局部 static): cann 后端构造期 dlopen 真 dlog 会经假 HAL drvGetDevNum
    // 提前回调本函数, 早于本 DSO 全局构造; 命名空间级 std::string/vector 未构造即访问会段错误。
    struct HltRankInfoCache {
        std::mutex mutex;
        bool loaded = false;
        std::string path;
        std::vector<HltRankLine> lines;
    };
    HltRankInfoCache& GetHltRankInfoCache()
    {
        static HltRankInfoCache* const cache = new HltRankInfoCache();
        return *cache;
    }

    bool LoadHltRankInfoCached(const std::string& path, std::vector<HltRankLine>& lines)
    {
        HltRankInfoCache& cache = GetHltRankInfoCache();
        std::lock_guard<std::mutex> lock(cache.mutex);
        if (cache.loaded && cache.path != path) {
            HCCL_VM_WARN("hltRankInfo path changed ({} -> {}), reload", cache.path, path);
            cache.loaded = false;
        }
        if (!cache.loaded) {
            uint32_t rankSize = 0;
            std::vector<HltRankLine> parsed;
            std::string err;
            if (!ParseHltRankInfo(path, rankSize, parsed, err)) {
                HCCL_VM_ERROR("parse hltRankInfo failed: {}", err);
                return false;
            }
            if (parsed.size() != rankSize) {
                HCCL_VM_ERROR(
                    "hltRankInfo entry count {} != header rankSize {} (file: {})", parsed.size(), rankSize, path);
                return false;
            }
            cache.lines = std::move(parsed);
            cache.path = path;
            cache.loaded = true;
            // R4: 业务进程首次解析时显式打印模式与绝对路径(与 mock-comm 侧打印对照, 防cwd错边)
            char absPath[PATH_MAX] = {0};
            const char* resolved = ::realpath(path.c_str(), absPath);
            HCCL_VM_INFO(
                "rank mapping mode = hlt (hltRankInfo: {}), {} entries", resolved != nullptr ? resolved : path.c_str(),
                cache.lines.size());
        }
        lines = cache.lines;
        return true;
    }
} // namespace

RankMapMode DetectRankMapMode(std::string& hltFilePath)
{
    hltFilePath.clear();
    const char* enablePytorch = std::getenv("HCCL_VM_ENABLE_PYTORCH");
    const bool pytorch = (enablePytorch != nullptr && std::strcmp(enablePytorch, "1") == 0);

    // hltRankInfo 发现: 仅消费 HLT_RANK_INFO 环境变量(推荐绝对路径)。
    // 不探测业务 cwd 的 ./hltRankInfo: 接口用例(platform_test 等)自身不使用该文件,
    // cwd 残留文件曾按"存在即 hlt 模式"误判导致接口用例报错; 需 hlt 模式时必须显式 export。
    std::string candidate;
    const char* envPath = std::getenv("HLT_RANK_INFO");
    if (envPath != nullptr && envPath[0] != '\0') {
        std::ifstream probe(envPath);
        if (probe.is_open()) {
            candidate = envPath;
        } else {
            HCCL_VM_WARN("HLT_RANK_INFO='{}' specified but file not found, fallback to default modulo mode", envPath);
        }
    }

    RankMapMode mode = RankMapMode::Default;
    if (pytorch && !candidate.empty()) {
        // §5.7 互斥: pytorch 无 MPI rank 概念, 与 hltRankInfo(行序=MPI rank)语义冲突
        mode = RankMapMode::Conflict;
        HCCL_VM_ERROR(
            "rank mapping mode conflict: HCCL_VM_ENABLE_PYTORCH=1 and hltRankInfo file '{}' both present "
            "(pytorch and hlt modes are mutually exclusive); remove the file/env and retry",
            candidate);
    } else if (pytorch) {
        mode = RankMapMode::Pytorch;
    } else if (!candidate.empty()) {
        mode = RankMapMode::Hlt;
        hltFilePath = candidate;
    }
    HCCL_VM_DEBUG("rank mapping mode detected: {}", static_cast<int>(mode));
    return mode;
}

bool ParseHltRankInfo(const std::string& path, uint32_t& rankSize, std::vector<HltRankLine>& lines, std::string& err)
{
    rankSize = 0;
    lines.clear();
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        err = "cannot open hltRankInfo file: " + path;
        return false;
    }
    // 与 hlt gethltRankInfo(hlt_procs_test_main.cpp:412-462)逐语义对齐:
    // 首行 rankSize; 其后每行 "devId,rankId"(devId 为叶子内**物理id**, hlt 用例经
    // phy→logic 换算后调 aclrtSetDevice); 空行跳过; 无逗号行跳过(hlt静默跳过,
    // 此处WARN并由W1行数校验兜底); stoi 异常报错。行序==MPI rank序由调用方契约保证。
    std::string str;
    bool isFirstLine = true;
    uint32_t lineNo = 0;
    int parsedRankSize = 0;
    while (std::getline(ifs, str)) {
        ++lineNo;
        if (!str.empty() && str.back() == '\r') {
            str.pop_back(); // 容忍 CRLF
        }
        if (str.empty()) {
            continue;
        }
        if (isFirstLine) {
            try {
                parsedRankSize = std::stoi(str);
            } catch (const std::exception& e) {
                err = "hltRankInfo line " + std::to_string(lineNo) + ": invalid rankSize '" + str + "': " + e.what();
                return false;
            }
            if (parsedRankSize <= 0) {
                err = "hltRankInfo line 1: rankSize must be positive, got " + std::to_string(parsedRankSize);
                return false;
            }
            isFirstLine = false;
            continue;
        }
        const size_t pos = str.find(',');
        if (pos == std::string::npos) {
            HCCL_VM_WARN("hltRankInfo line {}: no comma, skipped (aligned with hlt gethltRankInfo)", lineNo);
            continue;
        }
        HltRankLine line;
        int devId = 0;
        int rankId = 0;
        try {
            devId = std::stoi(str.substr(0, pos));
            rankId = std::stoi(str.substr(pos + 1));
        } catch (const std::exception& e) {
            err = "hltRankInfo line " + std::to_string(lineNo) + ": invalid number in '" + str + "': " + e.what();
            return false;
        }
        if (devId < 0 || rankId < 0) {
            err = "hltRankInfo line " + std::to_string(lineNo) + ": negative devId/rankId in '" + str + "'";
            return false;
        }
        line.phyDevId = static_cast<uint32_t>(devId);
        line.rankId = static_cast<uint32_t>(rankId);
        lines.push_back(line);
    }
    if (isFirstLine) {
        err = "hltRankInfo is empty (no rankSize header): " + path;
        return false;
    }
    rankSize = static_cast<uint32_t>(parsedRankSize);
    return true;
}

bool GetRankIdByMPI(uint32_t& rankId, uint64_t& serverId)
{
    // 模式判定前置(设计文档§5.1): pytorch env 与 hltRankInfo 同时存在时立即报互斥错误,
    // 避免 pytorch 分支提前 return 而漏检。Default/Pytorch 模式下判定结果不改变既有行为。
    std::string hltFilePath;
    const RankMapMode rankMapMode = DetectRankMapMode(hltFilePath);
    if (rankMapMode == RankMapMode::Conflict) {
        return false; // DetectRankMapMode 已报错
    }

    // 仅显式启用 PyTorch 时使用 server 索引定位；其余场景沿用下方 MPI/单 server 逻辑。
    // 注意: HCCL_VM_SERVER_INDEX 与 g_comm_config_data.servers 的下标语义均为**叶子节点(host节点)序号**
    // —— server形态(3层拓扑)下叶子节点即server; POD形态(4层拓扑)下叶子节点为board,
    // 故POD形态需按board计数与编号(如1个POD×8board的通信域, 索引取0~7)
    const char* enablePytorch = std::getenv("HCCL_VM_ENABLE_PYTORCH");
    const char* serverIndexStr = std::getenv("HCCL_VM_SERVER_INDEX");
    if (enablePytorch != nullptr && std::strcmp(enablePytorch, "1") == 0 && serverIndexStr != nullptr) {
        char* endPtr = nullptr;
        const long serverIndex = std::strtol(serverIndexStr, &endPtr, 10);
        if (serverIndexStr[0] == '\0' || endPtr == serverIndexStr || *endPtr != '\0' || serverIndex < 0) {
            HCCL_VM_ERROR("invalid HCCL_VM_SERVER_INDEX: {}", serverIndexStr);
            return false;
        }
        if (!LoadCommConfigData()) {
            return false;
        }

        std::lock_guard<std::mutex> lock(g_comm_config_mutex);
        CommConfigData& g_comm_config_data = GetCommConfigData();
        if (static_cast<size_t>(serverIndex) >= g_comm_config_data.servers.size()) {
            HCCL_VM_ERROR(
                "HCCL_VM_SERVER_INDEX {} exceeds server count {}", serverIndex, g_comm_config_data.servers.size());
            return false;
        }
        // serverIndex 是当前通信域配置中从 0 开始的服务器序号，不是 Server 表主键。
        const auto& server = g_comm_config_data.servers[static_cast<size_t>(serverIndex)];
        serverId = server.serverKey;
        // GetCurServerId calls this function before aclrtSetDevice and uses 0xFFFF
        // as the marker that no local device has been selected yet.
        if (rankId != 0xFFFF) {
            if (rankId >= server.devNum) {
                HCCL_VM_ERROR(
                    "local device {} exceeds device count {} for server index {}", rankId, server.devNum, serverIndex);
                return false;
            }
            // 解析链归一(设计文档§6/S7): 优先在 ranks[] 显式查 (serverKey, logicDevId)→rankId。
            // 连续等卡场景与旧的 rankOffset 加法逐位等价; hostfile乱序/非等卡场景更通用。
            // 注意: 本分支已持有 g_comm_config_mutex, 必须直接遍历缓存而不能调 GetRankEntry(会重复加锁)。
            uint32_t resolvedRankId = UINT32_MAX;
            for (const auto& entry : g_comm_config_data.ranks) {
                if (entry.serverKey == server.serverKey && entry.logicDevId == rankId) {
                    resolvedRankId = entry.rankId;
                    break;
                }
            }
            if (resolvedRankId != UINT32_MAX) {
                rankId = resolvedRankId;
            } else {
                // ranks[] 未构建(旧 ranktable 回退路径): 沿用旧逻辑——
                // 输入为 server 内逻辑设备号，加上前序 server 的设备总数得到全局 rank。
                rankId += server.rankOffset;
            }
        }
        return true;
    }

    // ===== hlt 模式(设计文档 §5.5): mpiRank → 全局 hltRankInfo → 真 rankId =====
    // 打破"mpiRankid==hcclRankid"隐含假设(A2): rankId 与文件首列 phyDevId 均遵从文件,
    // 文件行序==MPI rank序(仿真单机同hostname → hlt local_rank==proc_rank, 见§5.3)。
    // 注意: 文件首列为叶子内**物理id**, 业务(hlt 用例)经 drvDeviceGetIndexByPhyId 把它换算为
    // 逻辑id后才调 aclrtSetDevice, 故本分支的 devId 校验均为"换算后逻辑id"口径。
    if (rankMapMode == RankMapMode::Hlt) {
        // 1. 取 mpiRank
        const char* hltOmpiRankStr = std::getenv("OMPI_COMM_WORLD_RANK");
        const char* hltMpichRankStr = std::getenv("PMI_RANK");
        uint32_t mpiRank = 0;
        if (hltOmpiRankStr != nullptr) {
            mpiRank = static_cast<uint32_t>(atoi(hltOmpiRankStr));
        } else if (hltMpichRankStr != nullptr) {
            mpiRank = static_cast<uint32_t>(atoi(hltMpichRankStr));
        } else if (sim::IsEstimateMode()) {
            // §5.6 直跑边界: estimate 仅构造 rank0 执行路径, 无 MPI env 时按文件第 0 行解析
            HCCL_VM_WARN("hlt mode without MPI env (OMPI_COMM_WORLD_RANK/PMI_RANK) in estimate mode, "
                         "fallback to mpiRank=0 (first line of hltRankInfo)");
        } else {
            HCCL_VM_ERROR("hlt mode requires MPI env (OMPI_COMM_WORLD_RANK/PMI_RANK) to locate the hltRankInfo line; "
                          "please launch the case via mpirun");
            return false;
        }
        // 2. 加载全局 hltRankInfo(进程级缓存)
        std::vector<HltRankLine> hltLines;
        if (!LoadHltRankInfoCached(hltFilePath, hltLines)) {
            return false;
        }
        if (mpiRank >= hltLines.size()) {
            HCCL_VM_ERROR("mpiRank {:d} exceeds hltRankInfo entry count {:d}", mpiRank, hltLines.size());
            return false;
        }
        const HltRankLine& hltLine = hltLines[mpiRank];
        // 3. 与 ranktable 派生映射交叉验证(§5.1 兜底: 防 mock-comm 后文件被改/两侧读到不同文件):
        //    文件首列为物理id, 与 ranktable 的 device_id(物理id口径)直接比对。
        RankEntry planEntry;
        const bool hasPlanEntry = GetRankEntry(hltLine.rankId, planEntry);
        if (hasPlanEntry && planEntry.phyDevId != hltLine.phyDevId) {
            HCCL_VM_ERROR(
                "hltRankInfo (mpiRank {:d} → rankId {:d}, phyDevId {:d}) mismatches ranktable-derived mapping "
                "(phyDevId {:d}); the file may have changed after mock-comm, please re-run mock-comm",
                mpiRank, hltLine.rankId, hltLine.phyDevId, planEntry.phyDevId);
            return false;
        }
        // 4. aclrtSetDevice 入参(逻辑id)交叉校验, 不一致 fail-fast(Q7 决策):
        //    期望值为 ranktable 派生 logicDevId; ranks[] 未构建时按通信域缓存 phyIds 反查兜底,
        //    均不可得时跳过并 WARN(不与文件首列物理id直比)。
        if (rankId != 0xFFFF) {
            uint32_t expectLogicId = UINT32_MAX;
            if (hasPlanEntry) {
                expectLogicId = planEntry.logicDevId;
            } else if (
                g_cur_server_key != 0
                && GetDevIndexByPhyId(g_cur_server_key, hltLine.phyDevId, expectLogicId) != ACL_SUCCESS) {
                expectLogicId = UINT32_MAX;
            }
            if (expectLogicId == UINT32_MAX) {
                HCCL_VM_WARN(
                    "cannot derive logicDevId from hltRankInfo phyDevId {:d} (mpiRank {:d}), "
                    "aclrtSetDevice cross-check skipped",
                    hltLine.phyDevId, mpiRank);
            } else if (rankId != expectLogicId) {
                HCCL_VM_ERROR(
                    "aclrtSetDevice logicDevId {:d} mismatches expected {:d} (converted from hltRankInfo phyDevId "
                    "{:d} for mpiRank {:d}); check for a stale HLT_RANK_INFO (env var)",
                    rankId, expectLogicId, hltLine.phyDevId, mpiRank);
                return false;
            }
        }
        if (!hasPlanEntry) {
            HCCL_VM_WARN(
                "rankId {:d} from hltRankInfo not found in ranktable-derived mapping, cross-check skipped",
                hltLine.rankId);
        }
        // 5. 输出真 rankId; serverId 保持 0, 由 GetCurServerId→GetServerKeyByRankId(ranks[]) 定位
        rankId = hltLine.rankId;
        return true;
    }

    const char* ompiRankStr = std::getenv("OMPI_COMM_WORLD_RANK");
    const char* mpichRankStr = std::getenv("PMI_RANK");
    if (ompiRankStr == nullptr && mpichRankStr == nullptr) {
        // 单server用例，默认serverId为1
        auto usedServerIds = GetUsedServerNum();
        if (usedServerIds.size() == 1) {
            if (*usedServerIds.begin() != 1) {
                HCCL_VM_ERROR("env OMPI_COMM_WORLD_RANK or PMI_RANK are not found, serverId is not 1.");
                return false;
            }
            serverId = 1;
            return true;
        }
        HCCL_VM_ERROR("env OMPI_COMM_WORLD_RANK or PMI_RANK are not found, usedServerIds size is not 1.");
        return false;
    } else if (ompiRankStr != nullptr) {
        rankId = static_cast<uint32_t>(atoi(ompiRankStr));
    } else {
        rankId = static_cast<uint32_t>(atoi(mpichRankStr));
    }
    return true;
}

bool ParseCommConfigData(const std::string& fileName, const TopoMeta* topoMeta, CommConfigData& data)
{
    TopoMeta parsedMeta;
    const TopoMeta* meta = topoMeta;
    // ranktable来源时收集显式rank_id用于构建per-rank映射(设计文档§4.4/§5.2);
    // yaml/直传topoMeta来源为生成侧路径, ranks[]按策略公式填充(rankInfos=nullptr)
    std::vector<RankTableRankInfo> rankInfos;
    const bool fromRankTable = (meta == nullptr && fileName == "ranktable");
    if (meta == nullptr) {
        if (fileName == "ranktable") {
            if (!ParseTopoMetaFromRankTableFile(parsedMeta, &rankInfos)) {
                HCCL_VM_ERROR("parse ranktable failed");
                return false;
            }
        } else if (!ParseTopoMetaYaml(fileName, parsedMeta)) {
            HCCL_VM_ERROR("parse topo meta yaml failed: {}", fileName);
            return false;
        }
        meta = &parsedMeta;
    }
    data.fileName = fileName;
    return BuildCommConfigFromTopoMeta(*meta, data, fromRankTable ? &rankInfos : nullptr);
}

bool RefreshTopoMetaConfig(const std::string& fileName, const TopoMeta* topoMeta)
{
    if (fileName.empty() || fileName.size() >= sizeof(TopoMetaConfig::file_name)) {
        HCCL_VM_ERROR(
            "invalid topo meta file name (len={:d}, max={:d}): {}", fileName.size(),
            sizeof(TopoMetaConfig::file_name) - 1, fileName);
        return false;
    }
    // 每次mock-comm执行覆盖表项: TopoMetaConfig仅记录当前通信域配置。
    // 映射来源切换(设计文档§4.4.1): 无论yaml还是ranktable模式, 表项统一记"ranktable"——
    // 两种模式最终都以data/ranktable.json为运行侧唯一事实源(yaml模式在InitCommunicationDomain
    // 内必然生成该文件), 运行侧进程(proxy/checker)恒经ParseTopoMetaFromRankTableFile按
    // 显式rank_id重建servers[]/ranks[], 避免"按yaml map序重解析"丢失hostfile顺序与hlt映射。
    // 注意: 本函数在yaml模式下先于ranktable生成被调用, 若后续生成失败, 表项指向旧文件——
    // mock-comm失败后必须重跑(重跑入口ClearDbTables会清理本表), 与既有失败语义一致。
    constexpr const char* kRecordedSourceName = "ranktable";
    TopoMetaConfig cfg{};
    std::strncpy(cfg.file_name, kRecordedSourceName, sizeof(cfg.file_name) - 1);
    (void)Db::DeleteAll<TopoMetaConfig>(HcclSim::Storage::ClearMode::RESET_SEQUENCE);
    auto inserted = Db::Add<TopoMetaConfig>(cfg);
    if (!inserted.ok() || cfg.id == 0) {
        HCCL_VM_ERROR("insert topo meta config failed: {}", fileName);
        return false;
    }
    // 同步刷新本进程缓存(其余进程为新进程, 首次使用时按表项自行加载)。
    // 生成侧缓存直接由调用方传入的topoMeta构建(ranks[]按当前策略公式填充, 与即将
    // 生成的ranktable同源); 原始配置名仅日志追溯。
    CommConfigData data;
    if (!ParseCommConfigData(fileName, topoMeta, data)) {
        HCCL_VM_ERROR("parse topo meta yaml failed: {}", fileName);
        return false;
    }
    std::lock_guard<std::mutex> lock(g_comm_config_mutex);
    CommConfigData& g_comm_config_data = GetCommConfigData();
    g_comm_config_data = std::move(data);
    g_comm_config_loaded = true;
    // servers为叶子节点表(board粒度), 直接打印其size易与物理server数混淆;
    // serNum按(podId, serverId)去重统计, boardNum为叶子节点数, 与yaml meta口径一致
    // (server形态每server仅隐式board0, 二者相等)
    std::set<std::pair<uint32_t, uint32_t>> serverIdSet;
    for (const auto& srv : g_comm_config_data.servers) {
        serverIdSet.emplace(srv.podId, srv.serverId);
    }
    HCCL_VM_INFO(
        "refresh comm config: file={}, serNum={}, boardNum={}", fileName, serverIdSet.size(),
        g_comm_config_data.servers.size());
    return true;
}

void ResetCommConfigData()
{
    std::lock_guard<std::mutex> lock(g_comm_config_mutex);
    CommConfigData& g_comm_config_data = GetCommConfigData();
    g_comm_config_data = CommConfigData{};
    g_comm_config_loaded = false;
}

uint32_t GetCommConfigTotalRankNum()
{
    if (!LoadCommConfigData()) {
        return 0;
    }
    std::lock_guard<std::mutex> lock(g_comm_config_mutex);
    CommConfigData& g_comm_config_data = GetCommConfigData();
    uint32_t total = 0;
    for (const auto& server : g_comm_config_data.servers) {
        total += server.devNum;
    }
    return total;
}

bool GetServerKeyByRankId(uint32_t rankId, uint64_t& serverKey)
{
    if (!LoadCommConfigData()) {
        return false;
    }
    std::lock_guard<std::mutex> lock(g_comm_config_mutex);
    CommConfigData& g_comm_config_data = GetCommConfigData();
    // 优先显式per-rank映射(ranktable显式rank_id构建, 支持hostfile乱序块/hlt非连续rankId);
    // ranks[]为空(旧ranktable回退/非法排列)时沿用rankOffset连续块推导
    if (rankId < g_comm_config_data.ranks.size() && g_comm_config_data.ranks[rankId].rankId == rankId) {
        serverKey = g_comm_config_data.ranks[rankId].serverKey;
        return true;
    }
    for (const auto& srv : g_comm_config_data.servers) {
        if (rankId >= srv.rankOffset && rankId < srv.rankOffset + srv.devNum) {
            serverKey = srv.serverKey;
            return true;
        }
    }
    HCCL_VM_ERROR("server not found by rankId:{:d}", rankId);
    return false;
}

bool GetRankEntry(uint32_t rankId, RankEntry& entry)
{
    if (!LoadCommConfigData()) {
        return false;
    }
    std::lock_guard<std::mutex> lock(g_comm_config_mutex);
    CommConfigData& g_comm_config_data = GetCommConfigData();
    if (rankId >= g_comm_config_data.ranks.size() || g_comm_config_data.ranks[rankId].rankId != rankId) {
        HCCL_VM_ERROR("rank entry not found by rankId:{:d}", rankId);
        return false;
    }
    entry = g_comm_config_data.ranks[rankId];
    return true;
}

aclError GetDevIndexByPhyId(uint64_t serverKey, uint32_t phyId, uint32_t& devIndex)
{
    // 两套流程入参口径不同(设计文档§5.1/层1):
    //  - hlt 模式: 入参是 hltRankInfo 首列的**真实物理id**, 须换算为 Device.logic_id
    //    (由 mock-comm 按叶子固有 nodeMeta(yaml ranks)序赋值, 与 ranktable 的 rank 出现序无关;
    //    不能按运行期 srv.phyIds(rank序)反查下标, 非升序选卡/非恒等拓扑{3,1}下会误报)。
    //  - default/pytorch 模式: 取余/local-order 选卡, 用例入参 dev_id=local_rank%dev_count
    //    本身就是**逻辑序号**(0..D-1), 通信域设备 logic_id 即该序号, 故恒等返回;
    //    如此非恒等物理id拓扑(如 yaml ranks[1,3])在 default 模式也能按序号选中通信域设备。
    std::string hltFilePath;
    const RankMapMode mode = DetectRankMapMode(hltFilePath);
    if (mode == RankMapMode::Conflict) {
        return ACL_ERROR_INVALID_PARAM;
    }
    if (mode != RankMapMode::Hlt) {
        devIndex = phyId;
        return ACL_SUCCESS;
    }
    Device device{};
    if (GetDeviceByServerKeyAndPhysicalId(serverKey, phyId, device) != ACL_SUCCESS) {
        return ACL_ERROR_INVALID_PARAM;
    }
    devIndex = device.logic_id;
    return ACL_SUCCESS;
}

uint64_t GetCurServerId()
{
    if (g_cur_server_key != 0) {
        return g_cur_server_key;
    }

    // 3. 获取当前rankId
    uint32_t rankId = 0xFFFF;
    uint64_t serverKey = 0;
    if (!sim::runtime::GetRankIdByMPI(rankId, serverKey)) {
        HCCL_VM_ERROR("get rankId by MPI fail serverKey:{:d}", serverKey);
        return 0;
    }

    if (serverKey == 0 && rankId != 0xFFFF) {
        // 4. 根据rankId获取serverId: 按TopoMetaConfig指向的配置推导rankId→server映射
        if (!sim::runtime::GetServerKeyByRankId(rankId, serverKey)) {
            HCCL_VM_ERROR("get serverKey by rankId:{:d} failed", rankId);
            return 0;
        }
    }
    HCCL_VM_INFO("Get current serverKey:{:d}", serverKey);

    g_cur_server_key = serverKey;
    return serverKey;
}
} // namespace sim::runtime
