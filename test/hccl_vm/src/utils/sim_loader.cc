/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "sim_loader.h"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <set>
#include <string>
#include <unistd.h>
#include <vector>

#include "sim_common_defs.h"
#include "sim_log.h"
#include "sim_common_api.h"
#include "sim_yaml_config.h"
#include "operation_data/operation_data_ops.h"
#include "runtime_state/db_sim_runner_common.h"
#include "storage/table_access.h"

namespace loader {
namespace {
    bool IsSendRecv(uint16_t opType) { return opType == HCCL_CMD_SEND || opType == HCCL_CMD_RECEIVE; }
} // namespace

Loader::Loader() {}

Loader::~Loader() {}

HcclResult Loader::LoadOpTaskFile(const std::string dbPath)
{
    sim::operation::DBConfig config;
    std::string targetPath;

    if (!dbPath.empty()) {
        if (!std::filesystem::exists(dbPath)) {
            HCCL_VM_ERROR("Backup database file not found: {}", dbPath);
            return HcclResult::HCCL_E_PARA;
        }
        targetPath = dbPath;
        HCCL_VM_INFO("Loading from specific backup path: {}", targetPath);
    } else {
        targetPath = InstallPath::ResolveToInstallRoot("data/hccl_vm_data.db");
        std::string absPath = std::filesystem::absolute(targetPath).string();
        HCCL_VM_INFO("Loading using default configuration path: {}", absPath);
    }

    config.dbPath = targetPath;
    sim::operation::SetDbConfig(config);
    opExecutionEntriesByKey_.clear();
    HCCL_VM_INFO("Loading using default configuration path:{}.", config.dbPath);
    return HcclResult::HCCL_SUCCESS;
}

HcclResult Loader::LoadOpExecutionKeys(std::vector<sim::operation::OpExecutionKey>& keys, bool pairSendRecv)
{
    using sim::operation::OpExecutionIndexEntry;
    using CommIdentity = std::pair<std::string, uint64_t>;
    keys.clear();
    opExecutionEntriesByKey_.clear();
    std::vector<OpExecutionIndexEntry> entries;
    if (sim::operation::QueryOpExecutionIndexEntries(entries) != 0) {
        HCCL_VM_ERROR("QueryOpExecutionIndexEntries failed");
        return HcclResult::HCCL_E_PARA;
    }

    decltype(opExecutionEntriesByKey_) entriesByKey;
    std::vector<sim::operation::OpExecutionKey> loadedKeys;
    std::map<uint64_t, CommIdentity> commIdentities;
    std::map<CommIdentity, std::vector<const OpExecutionIndexEntry*>> sendRecvDomains;
    uint32_t lastOpIter = 0;
    for (const auto& entry : entries) {
        auto commIdentityIt = commIdentities.find(entry.commId);
        if (commIdentityIt == commIdentities.end()) {
            std::string commName;
            uint64_t commHash = 0;
            if (!sim::runtime::GetCommunicatorIdentity(entry.commId, commName, commHash)) {
                HCCL_VM_ERROR("Failed to resolve communicator identity, commId={}", entry.commId);
                return HcclResult::HCCL_E_PARA;
            }
            commIdentityIt = commIdentities.emplace(entry.commId, std::make_pair(std::move(commName), commHash)).first;
        }
        if (pairSendRecv && IsSendRecv(entry.opType)) {
            sendRecvDomains.try_emplace(commIdentityIt->second);
        }
        lastOpIter = std::max(lastOpIter, entry.opIter);
    }

    const auto addEntry = [&](const CommIdentity& comm, uint32_t groupIter, const OpExecutionIndexEntry& entry) {
        sim::operation::OpExecutionKey key{comm.first, comm.second, groupIter};
        const OpExecutionIdentity identity{key.commName, key.commHash, key.opIter};
        auto [groupIt, inserted] = entriesByKey.try_emplace(identity);
        if (inserted) {
            loadedKeys.push_back(std::move(key));
        }
        groupIt->second.push_back(entry);
    };
    for (const auto& entry : entries) {
        const auto& comm = commIdentities.at(entry.commId);
        auto domain = sendRecvDomains.find(comm);
        if (domain == sendRecvDomains.end()) {
            addEntry(comm, entry.opIter, entry);
        } else {
            domain->second.push_back(&entry);
        }
    }

    for (auto& [comm, calls] : sendRecvDomains) {
        std::sort(calls.begin(), calls.end(), [](const auto* lhs, const auto* rhs) {
            return std::tie(lhs->opIter, lhs->rankId, lhs->opDetailId)
                   < std::tie(rhs->opIter, rhs->rankId, rhs->opDetailId);
        });
        struct Direction {
            std::vector<const OpExecutionIndexEntry*> sends;
            std::vector<const OpExecutionIndexEntry*> recvs;
        };
        std::map<std::pair<uint32_t, uint32_t>, Direction> directions;
        std::map<uint32_t, uint32_t> nextCollectiveByRank;
        std::map<uint32_t, uint16_t> collectiveTypes;
        std::set<std::pair<uint32_t, uint32_t>> seenRankIters;
        for (const auto* call : calls) {
            if (call->rankId >= call->rankSize || call->opType == UINT16_MAX
                || !seenRankIters.emplace(call->rankId, call->opIter).second) {
                HCCL_VM_ERROR("Invalid operator record in Send/Recv communicator, opDetailId={}", call->opDetailId);
                return HCCL_E_PARA;
            }
            if (!IsSendRecv(call->opType)) {
                // 普通收发可仅在部分 rank 出现，集合调用的序号因此单独计算。
                const uint32_t ordinal = nextCollectiveByRank[call->rankId]++;
                const auto [type, inserted] = collectiveTypes.emplace(ordinal, call->opType);
                if (!inserted && type->second != call->opType) {
                    HCCL_VM_ERROR("Collective type mismatch, commName={}, ordinal={}", comm.first, ordinal);
                    return HCCL_E_PARA;
                }
                addEntry(comm, ordinal, *call);
                continue;
            }
            const bool isSend = call->opType == HCCL_CMD_SEND;
            if (call->srcRank == call->dstRank || call->srcRank >= call->rankSize || call->dstRank >= call->rankSize
                || call->rankId != (isSend ? call->srcRank : call->dstRank)) {
                HCCL_VM_ERROR("Invalid Send/Recv endpoints, opDetailId={}", call->opDetailId);
                return HCCL_E_PARA;
            }
            auto& direction = directions[{call->srcRank, call->dstRank}];
            (isSend ? direction.sends : direction.recvs).push_back(call);
        }
        for (const auto& [ranks, direction] : directions) {
            if (direction.sends.size() != direction.recvs.size()) {
                HCCL_VM_ERROR(
                    "Unpaired Send/Recv calls, commName={}, srcRank={}, dstRank={}, sends={}, recvs={}", comm.first,
                    ranks.first, ranks.second, direction.sends.size(), direction.recvs.size());
                return HCCL_E_PARA;
            }
            for (size_t i = 0; i < direction.sends.size(); ++i) {
                const auto& send = *direction.sends[i];
                const auto& recv = *direction.recvs[i];
                if (send.rankSize != recv.rankSize || send.dataCount != recv.dataCount
                    || send.dataType != recv.dataType) {
                    HCCL_VM_ERROR(
                        "Send/Recv parameters differ at pair {}, sendOpDetailId={}, recvOpDetailId={}, "
                        "sendRankSize={}, recvRankSize={}, sendCount={}, recvCount={}, sendType={}, recvType={}",
                        i, send.opDetailId, recv.opDetailId, send.rankSize, recv.rankSize, send.dataCount,
                        recv.dataCount, send.dataType, recv.dataType);
                    return HCCL_E_PARA;
                }
                if (lastOpIter == UINT32_MAX) {
                    HCCL_VM_ERROR("No operator group ID available for Send/Recv, commName={}", comm.first);
                    return HCCL_E_PARA;
                }
                // 分组 ID 仅供 Checker 使用，两个调用分别按原始明细 ID 读取。
                addEntry(comm, ++lastOpIter, send);
                addEntry(comm, lastOpIter, recv);
            }
        }
    }

    // 按算子完成(出栈)序重排 keys：opIter 是入栈/开始序，嵌套调用场景（算子执行期
    // LaunchWarmupVOperator 再入同类算子）外层先开始、后完成，opIter 序与真实执行序相反。
    // endSeq 在算子桩退栈时按进程内单调序号打标；collective 各 rank 锁步推进，同一算子
    // 各 rank 的 endSeq 一致，这里仍按组内最小值聚合以容忍个别 rank 缺标。
    // stable_sort 保证 endSeq 全部未打标(0 → UINT32_MAX)时退回原 id 升序(= opIter 升序)，
    // 与历史行为一致（顺序调用场景两种序本来就相同，重排是 no-op）。
    std::map<sim::operation::OpExecutionKey, uint32_t> minEndSeqByKey;
    for (const auto& group : entriesByKey) {
        uint32_t minEndSeq = UINT32_MAX;
        for (const sim::operation::OpExecutionIndexEntry& entry : group.second) {
            if (entry.endSeq != 0) {
                minEndSeq = std::min(minEndSeq, entry.endSeq);
            }
        }
        minEndSeqByKey.emplace(
            sim::operation::OpExecutionKey{
                std::get<0>(group.first), std::get<1>(group.first), std::get<2>(group.first)},
            minEndSeq);
    }
    std::stable_sort(
        loadedKeys.begin(), loadedKeys.end(),
        [&minEndSeqByKey](const sim::operation::OpExecutionKey& lhs, const sim::operation::OpExecutionKey& rhs) {
            return minEndSeqByKey.at(lhs) < minEndSeqByKey.at(rhs);
        });

    keys = std::move(loadedKeys);
    opExecutionEntriesByKey_ = std::move(entriesByKey);
    pairSendRecv_ = pairSendRecv;
    HCCL_VM_INFO("Loaded operator execution keys, recordCount={}, opCount={}", entries.size(), keys.size());
    return HcclResult::HCCL_SUCCESS;
}

HcclResult
Loader::LoadOpExecutionByKey(const sim::operation::OpExecutionKey& key, sim::operation::OpExecution& opExecution)
{
    opExecution = sim::operation::OpExecution{};
    opExecution.key = key;
    const OpExecutionIdentity identity{key.commName, key.commHash, key.opIter};
    const auto indexIt = opExecutionEntriesByKey_.find(identity);
    if (indexIt == opExecutionEntriesByKey_.end()) {
        HCCL_VM_ERROR("Operator execution key was not found, commName={}, opIter={}", key.commName, key.opIter);
        return HcclResult::HCCL_E_PARA;
    }

    uint32_t rankSize = 0;
    std::set<uint32_t> devices;
    std::map<uint32_t, const sim::operation::OpExecutionIndexEntry*> entriesByRank;
    std::set<uint32_t> detailIds;
    for (const sim::operation::OpExecutionIndexEntry& entry : indexIt->second) {
        if (entry.rankSize == 0 || entry.rankId >= entry.rankSize) {
            HCCL_VM_ERROR(
                "Invalid rank in operator execution, commName={}, opIter={}, rankId={}, rankSize={}", key.commName,
                key.opIter, entry.rankId, entry.rankSize);
            return HcclResult::HCCL_E_PARA;
        }
        if (rankSize == 0) {
            rankSize = entry.rankSize;
        } else if (rankSize != entry.rankSize) {
            HCCL_VM_ERROR(
                "Inconsistent rankSize in operator execution, commName={}, opIter={}", key.commName, key.opIter);
            return HcclResult::HCCL_E_PARA;
        }
        if (!devices.insert(entry.deviceId).second) {
            HCCL_VM_ERROR(
                "Duplicate device in operator execution, commName={}, opIter={}, deviceId={}", key.commName, key.opIter,
                entry.deviceId);
            return HcclResult::HCCL_E_PARA;
        }
        if (!entriesByRank.emplace(entry.rankId, &entry).second) {
            HCCL_VM_ERROR(
                "Duplicate rank in operator execution, commName={}, opIter={}, rankId={}", key.commName, key.opIter,
                entry.rankId);
            return HcclResult::HCCL_E_PARA;
        }
        if (!detailIds.insert(entry.opDetailId).second) {
            HCCL_VM_ERROR(
                "Duplicate operator detail ID in execution, commName={}, opIter={}, opDetailId={}", key.commName,
                key.opIter, entry.opDetailId);
            return HcclResult::HCCL_E_PARA;
        }
    }

    const bool isSendRecv = pairSendRecv_ && !indexIt->second.empty() && IsSendRecv(indexIt->second.front().opType);
    const size_t expectedRankCount = isSendRecv ? 2 : rankSize;
    if (rankSize == 0 || entriesByRank.size() != expectedRankCount) {
        HCCL_VM_ERROR(
            "Incomplete operator execution, commName={}, opIter={}, expectedRankCount={}, actualRankCount={}",
            key.commName, key.opIter, expectedRankCount, indexIt->second.size());
        return HcclResult::HCCL_E_PARA;
    }
    std::vector<sim::operation::DeviceOpExecutionRecord> records;
    records.reserve(entriesByRank.size());
    for (const auto& [rankId, expected] : entriesByRank) {
        sim::operation::CompositeOpDetail detail{};
        if (sim::operation::QueryCompositeOpDetailById(expected->opDetailId, detail) != 0) {
            return HcclResult::HCCL_E_PARA;
        }
        sim::operation::DeviceOpExecutionRecord record;
        record.deviceId = detail.deviceId;
        record.rankId = detail.rankId;
        record.detail = std::move(detail.detail);
        record.memInfo = detail.memInfo;
        record.tasks = std::move(detail.tasks);
        if (record.detail.id != expected->opDetailId || record.deviceId != expected->deviceId
            || record.detail.commId != expected->commId || record.rankId != rankId
            || record.detail.opIter != expected->opIter || record.detail.rankSize != rankSize) {
            HCCL_VM_ERROR(
                "Loaded operator record does not match its index, commName={}, opIter={}, rankId={}", key.commName,
                key.opIter, rankId);
            return HcclResult::HCCL_E_PARA;
        }
        if (record.detail.id != record.memInfo.opDetailId && record.memInfo.opDetailId != 0) {
            HCCL_VM_ERROR(
                "Operator memory record does not match its detail, commName={}, opIter={}, rankId={}", key.commName,
                key.opIter, rankId);
            return HcclResult::HCCL_E_PARA;
        }
        for (const sim::operation::OpTaskTab& task : record.tasks) {
            if (task.opDetailId != record.detail.id) {
                HCCL_VM_ERROR(
                    "Operator task does not match its detail, commName={}, opIter={}, rankId={}, taskId={}",
                    key.commName, key.opIter, rankId, task.id);
                return HcclResult::HCCL_E_PARA;
            }
        }
        records.push_back(std::move(record));
    }
    opExecution.deviceRecords = std::move(records);
    return HcclResult::HCCL_SUCCESS;
}

HcclResult Loader::LoadAllOpExecutions(std::vector<sim::operation::OpExecution>& opExecutions)
{
    std::vector<sim::operation::OpExecutionKey> keys;
    HcclResult ret = LoadOpExecutionKeys(keys, true);
    if (ret != HcclResult::HCCL_SUCCESS) {
        opExecutions.clear();
        return ret;
    }

    opExecutions.clear();
    opExecutions.reserve(keys.size());
    for (const sim::operation::OpExecutionKey& key : keys) {
        sim::operation::OpExecution opExecution;
        ret = LoadOpExecutionByKey(key, opExecution);
        if (ret != HcclResult::HCCL_SUCCESS) {
            opExecutions.clear();
            return ret;
        }
        opExecutions.push_back(std::move(opExecution));
    }

    // tasks 已由 LoadOpExecutionByKey 按 opDetailId 读入
    // record.tasks；此处不再对 opTask 表做第二次整表读取与覆盖（省一次全表读 + 一份全量任务拷贝，
    // 见 docs/checker_load_translate_optimization.md §2.1「任务表被完整读取两遍」）。
    size_t taskCount = 0;
    for (const sim::operation::OpExecution& execution : opExecutions) {
        for (const sim::operation::DeviceOpExecutionRecord& record : execution.deviceRecords) {
            taskCount += record.tasks.size();
        }
    }
    HCCL_VM_INFO("Loaded all operator executions, operatorCount={}, taskCount={}", opExecutions.size(), taskCount);
    return HcclResult::HCCL_SUCCESS;
}

// 返回内部已组装好的完整 Pipeline 缓存
const OpPipeline& Loader::GetOpTasks() const { return opTaskCache_; }

// Runner: 每 sync 一次调用一次，只加载下一条 pending(status=0) 记录，根据业务传入的 syncIter，从 pending(status=0)
// 记录中查找并加载对应算子数据
HcclResult Loader::LoadRunnerSingleSync(
    const uint32_t& outSyncIter, std::map<uint32_t, std::vector<sim::operation::CompositeOpDetail>>& compositeDataMap)
{
    if (sim::operation::QueryCompositeOpDetailBySyncIter(outSyncIter, compositeDataMap) != 0) {
        HCCL_VM_ERROR("QueryCompositeOpDetailBySyncIter failed for syncIter: {}", outSyncIter);
        return HcclResult::HCCL_E_PARA;
    }
    HCCL_VM_INFO("syncIter={} loaded. Rank Count: {}", outSyncIter, compositeDataMap.size());
    return HcclResult::HCCL_SUCCESS;
}

HcclResult Loader::GetCcuChannelInfo(std::vector<sim::operation::CcuChannelTab>& channels)
{
    if (sim::operation::QueryCcuChannelAll(channels) != 0) {
        HCCL_VM_ERROR("QueryCcuChannelAll failed");
        return HcclResult::HCCL_E_PARA;
    }
    HCCL_VM_INFO("Get {} channels", channels.size());
    return HcclResult::HCCL_SUCCESS;
}

HcclResult Loader::GetHalfRTTInfo(std::vector<sim::operation::HalfRTTTab>& halfRTT)
{
    if (sim::operation::QueryHalfRTTAll(halfRTT) != 0) {
        HCCL_VM_ERROR("QueryHalfRTTAll failed");
        return HcclResult::HCCL_E_PARA;
    }
    HCCL_VM_INFO("Get {} half RTT records", halfRTT.size());
    return HcclResult::HCCL_SUCCESS;
}

HcclResult Loader::GetJettyMapInfo(std::vector<sim::operation::JettyMapTab>& jettyMaps)
{
    if (sim::operation::QueryJettyMapAll(jettyMaps) != 0) {
        HCCL_VM_ERROR("QueryJettyMapAll failed");
        return HcclResult::HCCL_E_PARA;
    }
    HCCL_VM_INFO("Get {} jetty maps", jettyMaps.size());
    return HcclResult::HCCL_SUCCESS;
}

HcclResult Loader::GetInstrResInfo(std::vector<sim::operation::CcuInstrResTab>& instrRes)
{
    if (sim::operation::QueryCcuInstrResAll(instrRes) != 0) {
        HCCL_VM_ERROR("QueryCcuInstrResAll failed");
        return HcclResult::HCCL_E_PARA;
    }
    HCCL_VM_INFO("Get {} instr res records", instrRes.size());
    return HcclResult::HCCL_SUCCESS;
}

HcclResult Loader::GetSyncInfo(std::vector<sim::operation::SyncRecordTab>& syncRecords)
{
    if (sim::operation::QuerySyncRecordAll(syncRecords) != 0) {
        HCCL_VM_ERROR("QuerySyncRecordAll failed");
        return HcclResult::HCCL_E_PARA;
    }
    HCCL_VM_INFO("Get {} sync records", syncRecords.size());
    return HcclResult::HCCL_SUCCESS;
}

HcclResult Loader::GetSyncRecordsByStatus(uint8_t status, std::vector<sim::operation::SyncRecordTab>& syncRecords)
{
    if (sim::operation::QuerySyncRecordByStatus(status, syncRecords) != 0) {
        HCCL_VM_ERROR("QuerySyncRecordByStatus failed for status: {}", status);
        return HcclResult::HCCL_E_PARA;
    }
    HCCL_VM_INFO("Get {} sync records for status: {}", syncRecords.size(), status);
    return HcclResult::HCCL_SUCCESS;
}

HcclResult Loader::LoadCompositeOpDetailBySyncIter(
    uint32_t syncIter, std::map<uint32_t, std::vector<sim::operation::CompositeOpDetail>>& compositeDataMap)
{
    if (sim::operation::QueryCompositeOpDetailBySyncIter(syncIter, compositeDataMap) != 0) {
        HCCL_VM_ERROR("QueryCompositeOpDetailsBySyncIter failed for syncIter: {}", syncIter);
        return HcclResult::HCCL_E_PARA;
    }
    HCCL_VM_INFO("syncIter={}, Rank Count: {}", syncIter, compositeDataMap.size());
    return HcclResult::HCCL_SUCCESS;
}

HcclResult Loader::LoadAllOpTasks(std::vector<sim::operation::OpTaskTab>& tasks, bool filterDone)
{
    // 上游语义：枚举全部动态 opTask 表（可选过滤未完成记录），经 opdb 域接口执行。
    if (sim::operation::QueryAllOpTasks(tasks, filterDone) != 0) {
        HCCL_VM_ERROR("QueryAllOpTasks failed");
        return HcclResult::HCCL_E_PARA;
    }
    return HcclResult::HCCL_SUCCESS;
}

HcclResult Loader::LoadCompositeOpDetailByOpIter(
    const std::string& commName, uint64_t commHash, uint32_t opIter,
    std::vector<sim::operation::CompositeOpDetail>& details)
{
    if (sim::operation::QueryCompositeOpDetailByOpIter(commName, commHash, opIter, details) != 0) {
        HCCL_VM_ERROR("QueryCompositeOpDetailByOpIter failed");
        return HcclResult::HCCL_E_PARA;
    }
    return HcclResult::HCCL_SUCCESS;
}

HcclResult Loader::FinishOpTask(const sim::operation::OpTaskTab& task, uint8_t status)
{
    if (sim::operation::FinishOpTask(task, status) != 0) {
        HCCL_VM_ERROR("FinishOpTask failed");
        return HcclResult::HCCL_E_PARA;
    }
    return HcclResult::HCCL_SUCCESS;
}

} // namespace loader
