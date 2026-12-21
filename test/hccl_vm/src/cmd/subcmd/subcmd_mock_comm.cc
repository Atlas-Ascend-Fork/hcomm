/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include <map>
#include <set>
#include <tuple>
#include <vector>

#include "topo_ascend_cluster_parser.h"
#include "cmd_base_utils.h"
#include "runtime_state/db_sim_runner_common.h"
#include "runtime_state/db_sim_runner_ops.h"
#include "sim_common_api.h"
#include "sim_common_defs.h"
#include "sim_log.h"
#include "subcmd_mock_comm.h"

namespace HcclSim {
namespace {
    // 校验 hostfile 与静态拓扑(Host/Server表)及通信域配置(topoMeta)的一致性, 并构建有序叶子列表
    // (hostfile行序, POD行按board升序展开)。V1~V6 fail-fast(设计文档§4.3)。
    // 成员边界由 topoMeta(yaml)决定, hostfile 仅决定 rankid 块顺序; 故 V4/V5 要求严格相等/完全一致。
    bool BuildLeafOrderFromHostfile(
        const std::vector<HostfileEntry>& entries, const TopoMeta& topoMeta, LeafOrder& leafOrder, std::string& err)
    {
        leafOrder.clear();

        // 预统计 topoMeta 的叶子集合与每叶子卡数(V2/V4/V5/V6 依据)
        using LeafKey = std::tuple<uint32_t, uint32_t, uint32_t>;
        std::set<LeafKey> topoLeaves;
        std::map<LeafKey, uint32_t> leafCards;
        uint32_t topoTotalCards = 0;
        for (const auto& [podId, superPod] : topoMeta) {
            for (const auto& [srvId, serverMeta] : superPod) {
                for (const auto& [boardId, nodeMeta] : serverMeta) {
                    auto key = std::make_tuple(podId, srvId, boardId);
                    topoLeaves.insert(key);
                    leafCards[key] = static_cast<uint32_t>(nodeMeta.size());
                    topoTotalCards += static_cast<uint32_t>(nodeMeta.size());
                }
            }
        }

        std::set<std::string> seenIps;
        std::set<LeafKey> coveredLeaves;
        uint32_t totalRankNum = 0;

        for (const auto& entry : entries) {
            // V3: ip 不得重复
            if (!seenIps.insert(entry.ip).second) {
                err = "hostfile ip duplicated: " + entry.ip + " (V3)";
                return false;
            }
            // V1: ip 必须命中 Host 表(属于已 start 的静态拓扑)
            auto hl = sim::runtime::GetHostByIp(entry.ip);
            if (!hl.found) {
                err = "hostfile ip " + entry.ip + " not found in cluster topology (Host table); "
                      + "run 'hccl-vm start' first or check the ip (V1)";
                return false;
            }

            if (hl.level == 1) {
                // POD级行: 展开为该POD在通信域内的全部board(board升序, map迭代序)
                auto podIt = topoMeta.find(static_cast<uint32_t>(hl.podId));
                bool inDomain = podIt != topoMeta.end() && podIt->second.count(hl.srvId) > 0
                                && !podIt->second.at(hl.srvId).empty();
                if (!inDomain) {
                    err = "hostfile ip " + entry.ip + " maps to superpod" + std::to_string(hl.podId) + "/server"
                          + std::to_string(hl.srvId) + " not declared in comm-domain config (V2)";
                    return false;
                }
                const auto& boardMap = podIt->second.at(hl.srvId);
                uint32_t podCards = 0;
                for (const auto& [boardId, nodeMeta] : boardMap) {
                    podCards += static_cast<uint32_t>(nodeMeta.size());
                }
                // V4: rankNum 严格等于 POD 总卡数
                if (entry.rankNum != podCards) {
                    err = "hostfile ip " + entry.ip + " rankNum=" + std::to_string(entry.rankNum)
                          + " != POD total cards " + std::to_string(podCards)
                          + " (V4: strictly equal; this tool uses yaml as membership boundary, "
                            "to use partial cards please trim the yaml ranks first)";
                    return false;
                }
                for (const auto& [boardId, nodeMeta] : boardMap) {
                    auto key = std::make_tuple(static_cast<uint32_t>(hl.podId), hl.srvId, boardId);
                    leafOrder.push_back(key);
                    coveredLeaves.insert(key);
                }
            } else {
                // 叶子级行(level 0): server形态=单叶子; POD形态board级IP → 报错(行粒度必须统一)
                sim::runtime::Server srv{};
                if (sim::runtime::GetServerByKey(hl.serverKey, srv) != ACL_SUCCESS) {
                    err = "hostfile ip " + entry.ip + " serverKey " + std::to_string(hl.serverKey)
                          + " has no Server row (V1)";
                    return false;
                }
                if (std::string(srv.form_type) == "pod") {
                    err = "hostfile ip " + entry.ip + " is a board-level IP of a POD-form node; "
                          + "POD form must use the pod-level host ip (one line per POD, e.g. ip:64)";
                    return false;
                }
                auto key = std::make_tuple(static_cast<uint32_t>(srv.pod_id), srv.server_id, srv.board_id);
                // V2: 该叶子必须在 topoMeta(通信域配置)中声明
                if (topoLeaves.find(key) == topoLeaves.end()) {
                    err = "hostfile ip " + entry.ip + " maps to superpod" + std::to_string(srv.pod_id) + "/server"
                          + std::to_string(srv.server_id) + " not declared in comm-domain config (V2)";
                    return false;
                }
                // V4: rankNum 严格等于该 server yaml 卡数
                if (entry.rankNum != leafCards[key]) {
                    err = "hostfile ip " + entry.ip + " rankNum=" + std::to_string(entry.rankNum) + " != yaml cards "
                          + std::to_string(leafCards[key])
                          + " (V4: strictly equal; this tool uses yaml as membership boundary, "
                            "to use partial cards please trim the yaml ranks first)";
                    return false;
                }
                leafOrder.push_back(key);
                coveredLeaves.insert(key);
            }
            totalRankNum += entry.rankNum;
        }

        // V5: 叶子集合完全一致(不多不少)
        if (coveredLeaves != topoLeaves) {
            std::string missing, extra;
            for (const auto& leaf : topoLeaves) {
                if (coveredLeaves.find(leaf) == coveredLeaves.end()) {
                    missing += " sp" + std::to_string(std::get<0>(leaf)) + "/srv" + std::to_string(std::get<1>(leaf))
                               + "/b" + std::to_string(std::get<2>(leaf));
                }
            }
            for (const auto& leaf : coveredLeaves) {
                if (topoLeaves.find(leaf) == topoLeaves.end()) {
                    extra += " sp" + std::to_string(std::get<0>(leaf)) + "/srv" + std::to_string(std::get<1>(leaf))
                             + "/b" + std::to_string(std::get<2>(leaf));
                }
            }
            err = "hostfile leaf set != yaml leaf set (V5: exact match required; hostfile is the rank-order source, "
                  "yaml is the membership boundary)."
                  + (missing.empty() ? "" : " In yaml but missing from hostfile:" + missing)
                  + (extra.empty() ? "" : " In hostfile but not in yaml:" + extra);
            return false;
        }

        // V6: Σ rankNum == yaml 总卡数
        if (totalRankNum != topoTotalCards) {
            err = "hostfile total rankNum " + std::to_string(totalRankNum) + " != yaml total cards "
                  + std::to_string(topoTotalCards) + " (V6)";
            return false;
        }

        return true;
    }

    // topoMeta 按 map 升序展平为叶子列表(无 hostfile 时的缺省叶子序, 与 BuildLeafOrderFromTopoMeta 一致)
    LeafOrder FlattenTopoMetaLeaves(const TopoMeta& topoMeta)
    {
        LeafOrder order;
        for (const auto& [podId, superPod] : topoMeta) {
            for (const auto& [srvId, serverMeta] : superPod) {
                for (const auto& [boardId, nodeMeta] : serverMeta) {
                    order.emplace_back(podId, srvId, boardId);
                }
            }
        }
        return order;
    }

    // hlt 模式(设计文档 §5.4): W1~W4 校验 + 按 MPI rank 序构建 RankPlan。
    // 契约: 全局 hltRankInfo 行序 == MPI rank 序, 行段与叶子块划分(leaves)对齐(拼接契约 §5.3)。
    // 文件首列为叶子内**物理id**(device physic id): W3/W4 按物理id口径校验,
    // logicDevId 由物理id在叶子 nodeMeta 中反查下标得到(hlt 用例运行期同样经
    // drvDeviceGetIndexByPhyId 完成该换算后调 aclrtSetDevice)。
    bool BuildRankPlanFromHlt(
        uint32_t hltRankSize, const std::vector<sim::runtime::HltRankLine>& lines, const LeafOrder& leaves,
        const TopoMeta& topoMeta, RankPlan& plan, std::string& err)
    {
        plan.clear();
        const uint32_t totalCards = ShmGetPhyDeviceTotalCount(topoMeta);

        // W1: 行数 == 首行 rankSize == Σ叶子卡数
        if (lines.size() != static_cast<size_t>(hltRankSize)) {
            err = "W1: hltRankInfo entry count " + std::to_string(lines.size()) + " != header rankSize "
                  + std::to_string(hltRankSize);
            return false;
        }
        if (lines.size() != static_cast<size_t>(totalCards)) {
            err = "W1: hltRankInfo entry count " + std::to_string(lines.size()) + " != comm-domain total cards "
                  + std::to_string(totalCards) + " (check topo_meta / hostfile consistency)";
            return false;
        }

        std::vector<bool> rankIdSeen(totalCards, false); // W2
        plan.reserve(lines.size());
        uint32_t mpiRank = 0;
        for (size_t leafIdx = 0; leafIdx < leaves.size(); ++leafIdx) {
            const auto podId = std::get<0>(leaves[leafIdx]);
            const auto srvId = std::get<1>(leaves[leafIdx]);
            const auto boardId = std::get<2>(leaves[leafIdx]);
            const NodeMeta& nodeMeta = topoMeta.at(podId).at(srvId).at(boardId);
            const uint32_t devNum = static_cast<uint32_t>(nodeMeta.size());
            std::set<uint32_t> usedPhyIds; // W4: 叶子块内物理id互不重复
            for (uint32_t k = 0; k < devNum; ++k, ++mpiRank) {
                const auto& line = lines[mpiRank];
                // W3: phyDevId 必须存在于该叶子的物理id集合(nodeMeta) —— 行段与叶子块对齐(拼接契约)
                uint32_t logicIdx = devNum;
                for (uint32_t j = 0; j < devNum; ++j) {
                    if (nodeMeta[j] == line.phyDevId) {
                        logicIdx = j;
                        break;
                    }
                }
                if (logicIdx == devNum) {
                    err = "W3: hltRankInfo line " + std::to_string(mpiRank + 2)
                          + " phyDevId=" + std::to_string(line.phyDevId) + " not in leaf physical id set of superpod"
                          + std::to_string(podId) + "/server" + std::to_string(srvId) + "/board"
                          + std::to_string(boardId) + " (first column must be the device physical id within the "
                          + "leaf). Row segment misaligned with leaf block; POD form note: real-host file uses "
                          + "POD-global devId 0..63 and must be converted per board (devId%8) first, "
                          + "see design doc §5.3";
                    return false;
                }
                // W2: rankId ∈ [0,N) 且全局不重复
                if (line.rankId >= totalCards) {
                    err = "W2: hltRankInfo line " + std::to_string(mpiRank + 2) + " rankId="
                          + std::to_string(line.rankId) + " out of range [0," + std::to_string(totalCards) + ")";
                    return false;
                }
                if (rankIdSeen[line.rankId]) {
                    err = "W2: hltRankInfo duplicate rankId=" + std::to_string(line.rankId)
                          + " (must be a permutation of " + "[0," + std::to_string(totalCards) + "))";
                    return false;
                }
                rankIdSeen[line.rankId] = true;
                // W4: 同叶子块内物理id不重复(否则两个 rank 绑定同一张卡)
                if (!usedPhyIds.insert(line.phyDevId).second) {
                    err = "W4: hltRankInfo duplicate phyDevId=" + std::to_string(line.phyDevId)
                          + " within leaf block superpod" + std::to_string(podId) + "/server" + std::to_string(srvId)
                          + "/board" + std::to_string(boardId);
                    return false;
                }
                RankPlanEntry entry;
                entry.rankId = line.rankId;
                entry.podId = podId;
                entry.serverId = srvId;
                entry.boardId = boardId;
                entry.phyDevId = line.phyDevId;
                entry.logicDevId = logicIdx;
                plan.push_back(entry);
            }
        }
        // W2 完整性: 无缺失 rankId
        for (uint32_t r = 0; r < totalCards; ++r) {
            if (!rankIdSeen[r]) {
                err = "W2: hltRankInfo missing rankId=" + std::to_string(r) + " (must be a permutation of [0,"
                      + std::to_string(totalCards) + "))";
                return false;
            }
        }
        return true;
    }
    // mock-comm 内置一致性自检(设计文档§10 测试9): ranktable 生成并重置缓存后,
    // 从 data/ranktable.json 重建的 per-rank 映射必须与生成侧入参(leafOrder/rankPlan)逐项一致,
    // 即"路径A(应用选卡)/路径B(ranktable声称)"一致性要求在生成期闭环。
    bool SelfCheckRankMapping(const LeafOrder* leafOrder, const RankPlan* rankPlan, const TopoMeta& topoMeta)
    {
        if (rankPlan != nullptr) {
            // hlt 模式: 逐 plan 条目按 rankId 校验 serverKey/logicDevId/phyDevId(物理id↔逻辑id换算闭环)
            for (const auto& e : *rankPlan) {
                sim::runtime::RankEntry entry;
                if (!sim::runtime::GetRankEntry(e.rankId, entry)) {
                    HCCL_VM_ERROR("self-check: rank entry {} not rebuilt from ranktable", e.rankId);
                    return false;
                }
                const uint64_t expectKey = sim::runtime::GetServerKeyById(e.podId, e.serverId, e.boardId);
                if (entry.serverKey != expectKey || entry.logicDevId != e.logicDevId || entry.phyDevId != e.phyDevId) {
                    HCCL_VM_ERROR(
                        "self-check: rankId {} mapping mismatch (serverKey {:d} vs {:d}, logicDevId {:d} vs {:d}, "
                        "phyDevId {:d} vs {:d})",
                        e.rankId, entry.serverKey, expectKey, entry.logicDevId, e.logicDevId, entry.phyDevId,
                        e.phyDevId);
                    return false;
                }
            }
            return true;
        }
        // hostfile 模式: 按叶子序复算期望(rankId 连续, logicDevId 按当前策略)并逐项校验
        const char* enablePytorch = std::getenv("HCCL_VM_ENABLE_PYTORCH");
        const bool localOrder = (enablePytorch != nullptr && std::strcmp(enablePytorch, "1") == 0);
        uint32_t rankId = 0;
        for (const auto& [podId, srvId, boardId] : *leafOrder) {
            const NodeMeta& nodeMeta = topoMeta.at(podId).at(srvId).at(boardId);
            const uint64_t expectKey = sim::runtime::GetServerKeyById(podId, srvId, boardId);
            const uint32_t devNum = static_cast<uint32_t>(nodeMeta.size());
            for (uint32_t deviceIdx = 0; deviceIdx < devNum; ++deviceIdx, ++rankId) {
                const uint32_t expectLogic = localOrder ? deviceIdx : (devNum == 0 ? 0 : rankId % devNum);
                sim::runtime::RankEntry entry;
                if (!sim::runtime::GetRankEntry(rankId, entry)) {
                    HCCL_VM_ERROR("self-check: rank entry {} not rebuilt from ranktable", rankId);
                    return false;
                }
                if (entry.serverKey != expectKey || entry.logicDevId != expectLogic
                    || entry.phyDevId != nodeMeta[expectLogic]) {
                    HCCL_VM_ERROR(
                        "self-check: rankId {} mapping mismatch (serverKey {:d} vs {:d}, logicDevId {:d} vs {:d})",
                        rankId, entry.serverKey, expectKey, entry.logicDevId, expectLogic);
                    return false;
                }
            }
        }
        return true;
    }
} // namespace

static uint32_t ResolveTotalRankNum(const TopoMeta& topoMeta)
{
    uint32_t total = ShmGetPhyDeviceTotalCount(topoMeta);
    if (total != 0) {
        return total;
    }
    return sim::runtime::GetCommConfigTotalRankNum();
}

void MockCommCommand::Setup(CLI::App& app)
{
    auto sub_run = app.add_subcommand("mock-comm", "mock-comm: 启动一个算子的通信域");

    sub_run->add_option("configFile", configFileName, "加载昇腾集群组网配置目录")->required()->check(FileInModelDir);
    sub_run->add_option("--level", g_hcclVmLevel, kSimLevelOptDesc);
    // hostfile(可选, 仅yaml模式): 每行 ip:num, 决定rankid块顺序(行序); ip为server/pod的host ip。
    // 不提供时按topoMeta map升序分配rankid(现状行为, 零变化)。见设计文档§4.1。
    sub_run->add_option(
        "--hostfile", hostfileName,
        "hostfile path (lines of ip:num); determines rankid block order by line order (yaml mode only). "
        "ip = server host ip (server form) or pod host ip (POD form). Omit to use yaml map order.");

    sub_run->callback([this]() {
        Execute();
    });
}

void MockCommCommand::Execute()
{
    // level1 裁剪构建仅支持 --level 1, 其余取值 fail-fast(先于任何环境副作用)
    if (!CheckSimLevelSupported()) {
        return;
    }
    HCCL_VM_INFO("Initializing mock communication domain: Config={}, Level={}", configFileName, g_hcclVmLevel);

    // 首先清理动态数据库表项
    auto ret = ClearDbTables();
    if (ret != HcclVmResult::HCCL_SIM_HOST_SUCCESS_CMD) {
        HCCL_VM_ERROR("Failed to clear database tables.");
        return;
    }

    // 在data/目录下建立指向集群topo.json的软链接(运行时数据统一收敛到data/)
    ret = LinkTopoFile(g_configClusterDir);
    if (ret != HcclVmResult::HCCL_SIM_SUCCESS) {
        HCCL_VM_ERROR("link topo.json file failed");
        return;
    }

    // 重置通信域
    ret = HcclVmResetCommDomain();
    if (ret != HcclVmResult::HCCL_SIM_HOST_SUCCESS_CMD) {
        HCCL_VM_ERROR("Failed to reset mock communication domain.");
        return;
    }

    LeafOrder leafOrder;
    const LeafOrder* leafOrderPtr = nullptr;
    RankPlan rankPlan;
    const RankPlan* rankPlanPtr = nullptr;
    if (configFileName != "ranktable") {
        // mock-comm入口对配置文件做strict校验(meta计数一致性/podId/serId/local_id不重复),
        // 提前fail-fast, 避免非法拓扑进入通信域初始化后才在运行时报"server not found by rankId"
        if (!ParseYamlTopo(configFileName, topoMeta, true)) {
            HCCL_VM_ERROR("validate/parse topo meta yaml failed: {}.yaml", configFileName);
            return;
        }
        // hostfile(可选): 解析+V1~V6校验, 构建有序叶子列表决定rankid块顺序(设计文档§4)
        if (!hostfileName.empty()) {
            std::vector<HostfileEntry> entries;
            std::string parseErr;
            if (!ParseHostfile(hostfileName, entries, parseErr)) {
                HCCL_VM_ERROR("parse hostfile failed: {}", parseErr);
                return;
            }
            std::string validErr;
            if (!BuildLeafOrderFromHostfile(entries, topoMeta, leafOrder, validErr)) {
                HCCL_VM_ERROR("hostfile validation failed: {}", validErr);
                return;
            }
            leafOrderPtr = &leafOrder;
            HCCL_VM_INFO(
                "hostfile loaded: {} host entries → {} ordered leaves (rankid blocks follow hostfile line order)",
                entries.size(), leafOrder.size());
        }
        // hlt 模式判定(与运行侧共用 DetectRankMapMode): HLT_RANK_INFO 环境变量指定
        // 全局 hltRankInfo 时 rankId/phyDevId 逐行遵从文件(首列为叶子内物理id, 合成时换算
        // logicDevId; W1~W4 校验后合成 RankPlan 交给 CreateRankTableFile)
        std::string hltFilePath;
        const auto rankMapMode = sim::runtime::DetectRankMapMode(hltFilePath);
        if (rankMapMode == sim::runtime::RankMapMode::Conflict) {
            HCCL_VM_ERROR("rank mapping mode conflict (pytorch env vs hltRankInfo), abort mock-comm");
            return;
        }
        if (rankMapMode == sim::runtime::RankMapMode::Hlt) {
            uint32_t hltRankSize = 0;
            std::vector<sim::runtime::HltRankLine> hltLines;
            std::string parseErr;
            if (!sim::runtime::ParseHltRankInfo(hltFilePath, hltRankSize, hltLines, parseErr)) {
                HCCL_VM_ERROR("parse hltRankInfo failed: {}", parseErr);
                return;
            }
            // 叶子块划分: hostfile 行序优先, 否则 map 升序(与缺省 rankid 分配序一致)
            const LeafOrder effLeaves = (leafOrderPtr != nullptr) ? *leafOrderPtr : FlattenTopoMetaLeaves(topoMeta);
            std::string validErr;
            if (!BuildRankPlanFromHlt(hltRankSize, hltLines, effLeaves, topoMeta, rankPlan, validErr)) {
                HCCL_VM_ERROR("hltRankInfo validation failed: {}", validErr);
                return;
            }
            rankPlanPtr = &rankPlan;
            // R4: 启动期显式打印模式与解析后的文件路径(与业务进程侧打印对照, 防cwd错边)
            HCCL_VM_INFO(
                "rank mapping mode = hlt (hltRankInfo: {}), {} entries loaded, ranktable rank_id will follow the file",
                hltFilePath, hltLines.size());
        }
        // 每次mock-comm执行: 刷新TopoMetaConfig表项与进程通信域配置缓存
        // (ranktable模式在ParseRanktableAndInitCommDomain内刷新)
        if (!sim::runtime::RefreshTopoMetaConfig(configFileName, &topoMeta)) {
            HCCL_VM_ERROR("refresh topo meta config failed: {}", configFileName);
            return;
        }
    } else if (!hostfileName.empty()) {
        HCCL_VM_ERROR("--hostfile is only supported in yaml mode (not with 'ranktable' mode)");
        return;
    }

    ret = InitHvmCommEnv(topoMeta, configFileName, g_hcclVmLevel, leafOrderPtr, rankPlanPtr);
    if (ret != HcclVmResult::HCCL_SIM_HOST_SUCCESS_CMD) {
        HCCL_VM_ERROR("Failed to initialize mock communication environment. Cleaning up environment.");
        return;
    }
    if (leafOrderPtr != nullptr || rankPlanPtr != nullptr) {
        // hostfile/hlt 模式: ranktable 已按行序/文件生成, 重置本进程缓存,
        // 使宿主侧后续查询与业务进程一致地从 ranktable 重建(§4.4.1 单一事实源)
        sim::runtime::ResetCommConfigData();
        // 生成期一致性自检(§10 测试9): 重建映射与生成入参逐项比对, 不一致即失败
        if (!SelfCheckRankMapping(leafOrderPtr, rankPlanPtr, topoMeta)) {
            HCCL_VM_ERROR("rank mapping self-check failed after ranktable generation");
            return;
        }
    }
    // 进程监控临时方案：本轮要拉起的 rank 数 = yaml 第三层 device 数之和（即 device 数量），
    // 声明给轮询线程并清空槽位文件。算例进程在 deviceKey 确定后以它作为字节偏移登记、
    // 退出时往该字节写 1；Host 侧数够 N 才打 [HCCL_VM_ROUND_PROCESSES_EXITED]，
    // 少了不发标志让框架超时。
    RoundSlotArm(ResolveTotalRankNum(topoMeta));

    // 流程结束打屏标志(参考 EmitRoundFlag)：返回前直写 stdout，与日志后端解耦
    printf(
        "[HCCL_VM_MOCK_COMM_FINISHED] config=%s level=%u\n", configFileName.c_str(),
        static_cast<unsigned>(g_hcclVmLevel));
    fflush(stdout);
    return;
}

static inline CommandAutoRegister<MockCommCommand> g_mock_comm_cmd_reg{};
} // namespace HcclSim
