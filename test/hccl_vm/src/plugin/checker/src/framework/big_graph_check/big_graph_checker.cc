/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "big_graph_checker.h"

#include <cstring>
#include <algorithm>
#include <set>
#include <limits>
#include <utility>

#include "operation_data/operation_data_ops.h"
#include "sim_log.h"
#include "stage_timer.h"
#include "task_graph_generator_v3/task_graph_single_task_check_v3.h"
#include "task_graph_generator_v3/task_graph_sync_conflict_v3.h"
#include "task_graph_generator_v3/task_meta_translator_v3.h"
#include "utils/error_codes.h"

namespace HcclSim {
namespace BigGraphCheckV3 {

    namespace {
        using V3Graph = TaskGraphGeneratorV3::TaskGraphGeneratorV3;
        using V3Node = TaskGraphGeneratorV3::TaskNode;
        using V3NodeId = TaskGraphGeneratorV3::NodeId;
        using V3RankNodeQueues = TaskGraphGeneratorV3::RankNodeQueues;

        StageTimer MakeBigGraphStageTimer(const char* stage, const char* parent)
        {
            StageTimerOptions options;
            options.logPrefix = "Big graph stage finished";
            options.defaultStatus = "failed";
            options.parent = parent;
            return StageTimer(stage, options);
        }

        HcclResult DecodeOpDetails(const sim::operation::OpDetailTab& detailTab, OpDetails& details)
        {
            if (detailTab.opDetail.size() < sizeof(OpDetails)) {
                HCCL_VM_ERROR(
                    "Operator detail payload is too small, rankId={}, actualSize={}, expectedSize={}", detailTab.rankId,
                    detailTab.opDetail.size(), sizeof(OpDetails));
                return HCCL_E_PARA;
            }
            std::memcpy(&details, detailTab.opDetail.data(), sizeof(OpDetails));
            return HCCL_SUCCESS;
        }

        HcclResult AppendTranslatedOperator(
            TaskGraphGeneratorV3::TaskMetaTranslatorV3& translator, std::vector<std::unique_ptr<V3Node>>& nodes,
            TaskGraphGeneratorV3::AllRankNodeQueues& queues)
        {
            std::vector<std::unique_ptr<V3Node>> localNodes = translator.TakeNodes();
            TaskGraphGeneratorV3::AllRankNodeQueues localQueues = translator.TakeTaskQueues();
            const size_t nodeOffset = nodes.size();
            if (nodeOffset > static_cast<size_t>(std::numeric_limits<V3NodeId>::max())
                || localNodes.size() > static_cast<size_t>(std::numeric_limits<V3NodeId>::max()) - nodeOffset) {
                return HCCL_E_MEMORY;
            }
            for (const auto& node : localNodes) {
                if (node == nullptr) {
                    return HCCL_E_PTR;
                }
            }

            for (auto& node : localNodes) {
                node->SetNodeId(static_cast<V3NodeId>(nodeOffset + static_cast<size_t>(node->GetNodeId())));
                nodes.emplace_back(std::move(node));
            }

            for (const auto& rankEntry : localQueues) {
                V3RankNodeQueues& target = queues[rankEntry.first];
                if (target.size() < rankEntry.second.size()) {
                    target.resize(rankEntry.second.size());
                }
                for (size_t streamIndex = 0; streamIndex < rankEntry.second.size(); ++streamIndex) {
                    auto& targetStream = target[streamIndex];
                    for (V3NodeId nodeId : rankEntry.second[streamIndex]) {
                        if (nodeId < 0 || static_cast<size_t>(nodeId) >= localNodes.size()) {
                            return HCCL_E_PARA;
                        }
                        targetStream.push_back(static_cast<V3NodeId>(nodeOffset + static_cast<size_t>(nodeId)));
                    }
                }
            }
            return HCCL_SUCCESS;
        }

        // Runtime 同步没有通信域和算子内存布局，直接保留设备、流与资源身份。
        std::unique_ptr<V3Node> MakeRuntimeSyncNode(const HcclTaskMetaData& meta, uint32_t pid)
        {
            namespace tg = HcclSim::TaskGraphGeneratorV3;
            const auto type = meta.taskType;
            if (type == HccLTaskMetaType::MODEL_EXEC) {
                const auto& start = meta.taskData.modelExec;
                if (start.role != ModelExecTask::START && start.role != ModelExecTask::START_SUB) {
                    return nullptr;
                }
                const auto role = start.role == ModelExecTask::START ? tg::TaskType::MODEL_EXEC_START :
                                                                       tg::TaskType::MODEL_EXEC_START_SUB;
                return std::make_unique<tg::TaskModelExec>(role, start.execSeq, start.peerStreamId, start.modelId);
            }
            if (type == HccLTaskMetaType::EVENT_RECORD || type == HccLTaskMetaType::EVENT_WAIT) {
                // 原始任务表保留 Event 类型。翻译后由 TaskEvent 标识资源，TaskType 只表示动作。
                const auto role = type == HccLTaskMetaType::EVENT_RECORD ? tg::TaskType::RECORD : tg::TaskType::WAIT;
                const auto& event = meta.taskData.event;
                return std::make_unique<tg::TaskEvent>(role, pid, event.eventId, event.recordSeq);
            }
            if (type == HccLTaskMetaType::NOTIFY_RECORD || type == HccLTaskMetaType::NOTIFY_WAIT) {
                const auto& n = meta.taskData.notify;
                if (n.srcDeviceId != meta.deviceId || n.dstDeviceId != meta.deviceId) {
                    return nullptr;
                }
                const tg::AicpuNotify notify{n.srcDeviceId, n.dstDeviceId, n.notifyId};
                if (type == HccLTaskMetaType::NOTIFY_RECORD) {
                    return std::make_unique<tg::TaskRecordAICPU>(notify);
                }
                return std::make_unique<tg::TaskWaitAICPU>(notify);
            }
            return nullptr;
        }
    } // namespace

    HcclResult BigGraphCheckerV3::LoadOpData(loader::Loader& loader)
    {
        data_.Clear();
        HcclResult ret = loader.GetCcuChannelInfo(data_.channels);
        if (ret != HCCL_SUCCESS) {
            return ret;
        }
        ret = loader.GetInstrResInfo(data_.instrRes);
        if (ret != HCCL_SUCCESS) {
            data_.Clear();
            return ret;
        }
        ret = loader.GetHalfRTTInfo(data_.halfRTT);
        if (ret != HCCL_SUCCESS) {
            data_.Clear();
            return ret;
        }
        std::vector<sim::operation::OpExecution> executions;
        ret = loader.LoadAllOpExecutions(executions);
        if (ret != HCCL_SUCCESS) {
            data_.Clear();
            return ret;
        }
        if (executions.size() > static_cast<size_t>(TaskGraphGeneratorV3::INVALID_OPERATOR_ID)) {
            HCCL_VM_ERROR(
                "Too many operators in big graph, operatorCount={} exceeds max {}", executions.size(),
                static_cast<size_t>(TaskGraphGeneratorV3::INVALID_OPERATOR_ID));
            data_.Clear();
            return HCCL_E_PARA;
        }

        data_.operators.reserve(executions.size());
        for (size_t operatorIndex = 0; operatorIndex < executions.size(); ++operatorIndex) {
            const sim::operation::OpExecution& execution = executions[operatorIndex];
            OpParam opParam;
            opParam.operatorId = static_cast<TaskGraphGeneratorV3::OperatorId>(operatorIndex);
            opParam.key = execution.key;
            opParam.ranks.reserve(execution.deviceRecords.size());
            for (const sim::operation::DeviceOpExecutionRecord& record : execution.deviceRecords) {
                OperatorRankData rankData;
                rankData.deviceId = record.deviceId;
                rankData.rankId = record.rankId;
                rankData.op.deviceId = record.deviceId;
                rankData.op.rankId = record.rankId;
                rankData.op.commId = record.detail.commId;
                rankData.op.detail = record.detail;
                rankData.op.memInfo = record.memInfo;
                rankData.op.tasks = record.tasks;
                rankData.taskMetas.reserve(record.tasks.size());
                rankData.taskMetaSubmissions.reserve(record.tasks.size());
                for (const sim::operation::OpTaskTab& task : record.tasks) {
                    if (task.optaskMeta.size() < sizeof(HcclTaskMetaData)) {
                        HCCL_VM_ERROR(
                            "Cannot load operator task metadata because the payload is too small, "
                            "actualSize={}, expectedSize={}",
                            task.optaskMeta.size(), sizeof(HcclTaskMetaData));
                        data_.Clear();
                        return HCCL_E_PARA;
                    }
                    // WRITE_WITH_NOTIFY 组合任务在解码边界展开, 后续图生成/检查逻辑零改动
                    DecodeAndExpandTaskMeta(task.optaskMeta, rankData.taskMetas);
                    // 展开的子任务共享原始 task 的 (pid, id)
                    rankData.taskMetaSubmissions.resize(rankData.taskMetas.size(), std::make_pair(task.pid, task.id));
                }
                opParam.ranks.push_back(std::move(rankData));
            }
            data_.operators.push_back(std::move(opParam));
        }
        HCCL_VM_INFO("Loaded all operator data for big graph, operatorCount={}", data_.operators.size());
        return HCCL_SUCCESS;
    }

    // 仅大图补入不属于任何通信算子的同步任务。设备必须参与本次建图，
    // 任务必须满足 opDetailId == 0、commId == 0。只接收以下三组：
    //   MODEL_EXEC 的 START / START_SUB：触发流启动模型执行流；
    //   EVENT_RECORD / EVENT_WAIT：框架和图内的流间依赖，允许只有 Record 供 Host 查询；
    //   本设备的 NOTIFY_RECORD / NOTIFY_WAIT：包括模型结束时执行流通知触发流。
    // 已归属算子的任务沿用原翻译路径，避免重复。无归属的框架拷贝和 SYNC_STREAM 不在这里补入。
    // 每新增一个节点，同步追加其 (pid, taskId)，调用方按节点 ID 查表恢复各流的提交顺序。
    HcclResult BigGraphCheckerV3::AppendRuntimeSyncTasks(
        std::vector<std::pair<uint32_t, uint32_t>>& submissionOrder, std::set<uint32_t>& reorderDevices)
    {
        namespace tg = HcclSim::TaskGraphGeneratorV3;
        std::map<uint32_t, std::map<uint64_t, uint32_t>> ranks;
        for (const auto& op : data_.operators) {
            for (const auto& rank : op.ranks) {
                ranks[rank.op.detail.pid].emplace(rank.deviceId, rank.rankId);
            }
        }
        const auto before = translatedNodes_.size();
        for (const auto& [pid, devices] : ranks) {
            std::vector<sim::operation::OpTaskTab> rows;
            if (sim::operation::QueryModelExecEventNotifyTasksWithoutOp(pid, rows) != 0) {
                HCCL_VM_ERROR("Cannot load runtime sync tasks, pid={}", pid);
                return HCCL_E_INTERNAL;
            }
            // 按设备识别 GE / ACLGraph。eager 流间的 Event 不依赖模型启动。
            std::set<uint64_t> modelDevices;
            for (const auto& row : rows) {
                if (row.taskType == static_cast<uint32_t>(HccLTaskMetaType::MODEL_EXEC)) {
                    modelDevices.insert(row.deviceId);
                }
            }
            for (const auto& row : rows) {
                const auto rank = devices.find(row.deviceId);
                const bool isEvent = row.taskType == static_cast<uint32_t>(HccLTaskMetaType::EVENT_RECORD)
                                     || row.taskType == static_cast<uint32_t>(HccLTaskMetaType::EVENT_WAIT);
                if (rank == devices.end() || (!isEvent && !modelDevices.count(row.deviceId))) {
                    continue;
                }
                HcclTaskMetaData meta;
                if (row.optaskMeta.size() != sizeof(meta) || row.streamId >= tg::INVALID_STREAM_ID
                    || translatedNodes_.size() >= tg::MAX_NODE_COUNT) {
                    HCCL_VM_ERROR(
                        "Invalid runtime sync task, pid={}, taskId={}, bytes={}", pid, row.id, row.optaskMeta.size());
                    return HCCL_E_PARA;
                }
                std::memcpy(&meta, row.optaskMeta.data(), sizeof(meta));
                if (meta.commId != 0) {
                    continue;
                }
                auto node = MakeRuntimeSyncNode(meta, pid);
                if (!node || meta.deviceId != row.deviceId || meta.streamId != row.streamId
                    || static_cast<uint32_t>(meta.taskType) != row.taskType) {
                    HCCL_VM_ERROR("Inconsistent runtime sync task, pid={}, taskId={}", pid, row.id);
                    return HCCL_E_PARA;
                }
                tg::TaskPosition pos;
                pos.deviceId = row.deviceId;
                pos.rankId = rank->second;
                pos.streamId = row.streamId;
                const auto id = static_cast<V3NodeId>(translatedNodes_.size());
                auto& queues = translatedTaskQueues_[pos.deviceId];
                if (queues.size() <= pos.streamId) {
                    queues.resize(static_cast<size_t>(pos.streamId) + 1);
                }
                node->SetNodeId(id);
                node->SetPosition(pos);
                queues[pos.streamId].push_back(id);
                translatedNodes_.emplace_back(std::move(node));
                submissionOrder.emplace_back(pid, row.id);
                reorderDevices.insert(pos.deviceId);
            }
        }
        HCCL_VM_INFO("Appended runtime sync nodes, count={}", translatedNodes_.size() - before);
        return HCCL_SUCCESS;
    }

    HcclResult BigGraphCheckerV3::TranslateTask()
    {
        if (data_.operators.empty()) {
            return HCCL_E_PARA;
        }

        storage_.Reset(false);
        translatedNodes_.clear();
        translatedTaskQueues_.clear();
        graph_.reset();

        // 模型执行和重新配对的收发可能改变分组顺序，需恢复每条流原始的提交顺序。
        std::set<uint32_t> reorderDevices;
        for (const auto& op : data_.operators) {
            for (const auto& rank : op.ranks) {
                for (const auto& meta : rank.taskMetas) {
                    if (meta.taskType == HccLTaskMetaType::MODEL_EXEC) {
                        reorderDevices.insert(rank.deviceId);
                    }
                }
            }
        }
        // task ID 仅在 opTask_P_<pid> 表内有序，绝不跨进程比较。
        std::vector<std::pair<uint32_t, uint32_t>> nodeSubmissionOrder;

        for (const OpParam& opParam : data_.operators) {
            for (const OperatorRankData& rankData : opParam.ranks) {
                HcclResult ret = storage_.LoadHcclVmSynthesisData(
                    rankData.deviceId, rankData.op.detail.commId, opParam.key.commName, opParam.key.commHash,
                    opParam.key.opIter, rankData.rankId, rankData.op.memInfo, data_.channels, data_.halfRTT);
                if (ret != HCCL_SUCCESS) {
                    return ret;
                }
            }
        }
        HcclResult ret = storage_.LoadHcclVmInstrData(data_.instrRes);
        if (ret != HCCL_SUCCESS) {
            return ret;
        }
        // 原始指令资源表（每行固定 ~1MB）已解码进 storage，解码后不再使用，立即释放避免全程驻留。
        data_.instrRes.clear();
        data_.instrRes.shrink_to_fit();

        for (OpParam& opParam : data_.operators) {
            storage_.BeginOpGroup(opParam.key.commName, opParam.key.commHash, opParam.key.opIter);
            for (const OperatorRankData& rankData : opParam.ranks) {
                OpDetails details{};
                ret = DecodeOpDetails(rankData.op.detail, details);
                if (ret != HCCL_SUCCESS) {
                    return ret;
                }
                if (details.opType == HCCL_CMD_SEND || details.opType == HCCL_CMD_RECEIVE) {
                    reorderDevices.insert(rankData.deviceId);
                }
                const sim::operation::OpDetailTab& detailTab = rankData.op.detail;
                ret = storage_.Trans2CheckerParam(detailTab, details);
                if (ret != HCCL_SUCCESS) {
                    return ret;
                }
            }
            ret = storage_.FinalizeOpGroup();
            if (ret != HCCL_SUCCESS) {
                return ret;
            }
            storage_.MergeAll2AllVSendCountMatrix();
            storage_.SaveCheckerParam(opParam.operatorId);

            std::vector<std::pair<uint32_t, uint32_t>> sourceOrder;
            std::vector<std::vector<HcclTaskMetaData>> allTaskMetas;
            allTaskMetas.reserve(opParam.ranks.size());
            for (OperatorRankData& rankData : opParam.ranks) {
                // taskMetas 后续不再使用，move 进 allTaskMetas，避免一次全量深拷贝。
                allTaskMetas.push_back(std::move(rankData.taskMetas));
                // sourceOrder 按展开后的 metas 构建
                sourceOrder.insert(
                    sourceOrder.end(), rankData.taskMetaSubmissions.begin(), rankData.taskMetaSubmissions.end());
                rankData.taskMetaSubmissions.clear();
            }
            ret = storage_.LoadDecodedHcclVmTaskMetaData(allTaskMetas);
            if (ret != HCCL_SUCCESS) {
                return ret;
            }

            TaskGraphGeneratorV3::TaskMetaTranslatorV3 translator;
            // sourceOrder 与 storage 内的 meta 序一一对应，first 即提交进程号；传给翻译器用于
            // Runtime Event 节点的资源身份，保证与 AppendRuntimeSyncTasks 造出的节点同键可配对。
            std::vector<uint32_t> taskPids;
            taskPids.reserve(sourceOrder.size());
            for (const auto& submission : sourceOrder) {
                taskPids.push_back(submission.first);
            }
            ret = translator.Translate(
                storage_, opParam.operatorId, opParam.key.commName, opParam.key.commHash, opParam.key.opIter,
                &taskPids);
            if (ret != HCCL_SUCCESS) {
                return ret;
            }
            for (uint32_t sourceIndex : translator.GetNodeSourceIndices()) {
                if (sourceIndex >= sourceOrder.size()) {
                    HCCL_VM_ERROR(
                        "{} Task source index out of range, sourceIndex={}, sourceOrderSize={}, operatorId={}",
                        MakeErrorCodeText(ErrorCode::GRAPH_TRANSLATE_FAILED), sourceIndex, sourceOrder.size(),
                        static_cast<uint32_t>(opParam.operatorId));
                    return HCCL_E_PARA;
                }
                nodeSubmissionOrder.push_back(sourceOrder[sourceIndex]);
            }
            ret = AppendTranslatedOperator(translator, translatedNodes_, translatedTaskQueues_);
            if (ret != HCCL_SUCCESS) {
                return ret;
            }
        }

        // [A1] 全部 operator 翻译完成后 task_meta 不再被读取，立即释放底层存储降低
        // 常驻内存；StorageManager 其余成员供后续检查阶段继续使用。
        storage_.ReleaseTaskMetaData();

        // 仅大图补入 opDetailId 为 0 的同步任务，再按各进程原始提交顺序归并到对应流。
        auto syncRet = AppendRuntimeSyncTasks(nodeSubmissionOrder, reorderDevices);
        if (syncRet != HCCL_SUCCESS) {
            return syncRet;
        }
        for (auto& rank : translatedTaskQueues_) {
            if (reorderDevices.count(rank.first) == 0) {
                continue;
            }
            for (auto& stream : rank.second) {
                // 不同进程保持原有槽位，只在同一表内恢复顺序。
                std::map<uint32_t, std::vector<V3NodeId>> byProcess;
                for (auto id : stream) {
                    byProcess[nodeSubmissionOrder.at(id).first].push_back(id);
                }
                for (auto& entry : byProcess) {
                    std::stable_sort(entry.second.begin(), entry.second.end(), [&](V3NodeId lhs, V3NodeId rhs) {
                        return nodeSubmissionOrder[lhs].second < nodeSubmissionOrder[rhs].second;
                    });
                }
                std::map<uint32_t, size_t> offsets;
                for (auto& id : stream) {
                    const uint32_t pid = nodeSubmissionOrder[id].first;
                    id = byProcess[pid][offsets[pid]++];
                }
            }
        }

        HCCL_VM_INFO(
            "Translated big graph tasks, operatorCount={}, nodeCount={}, rankCount={}", data_.operators.size(),
            translatedNodes_.size(), translatedTaskQueues_.size());
        return HCCL_SUCCESS;
    }

    HcclResult BigGraphCheckerV3::GenerateBigGraph()
    {
        if (translatedNodes_.empty() || translatedTaskQueues_.empty()) {
            HCCL_VM_ERROR(
                "{} Checker get empty task queue, please check if the HCCL_VM end normally, operatorCount={}, "
                "nodeCount={}, rankCount={}",
                MakeErrorCodeText(ErrorCode::CHECKER_RUNTIME_ERROR), data_.operators.size(), translatedNodes_.size(),
                translatedTaskQueues_.size());
            return HCCL_E_PARA;
        }

        HcclResult ret = HCCL_SUCCESS;
        {
            auto stageTimer = MakeBigGraphStageTimer("CheckSlaveTaskQueue", "GenerateBigGraph");
            ret = TaskGraphGeneratorV3::CheckSlaveTaskQueue(translatedNodes_, translatedTaskQueues_);
            if (ret != HCCL_SUCCESS) {
                return ret;
            }
            stageTimer.SetStatus("success");
        }

        auto graph = std::make_unique<V3Graph>();
        {
            auto stageTimer = MakeBigGraphStageTimer("BuildGraph", "GenerateBigGraph");
            graph->SetStorageManager(&storage_);
            ret = graph->GenGraph(std::move(translatedNodes_), std::move(translatedTaskQueues_));
            if (ret != HCCL_SUCCESS) {
                return ret;
            }
            stageTimer.SetStatus("success");
        }
        {
            auto stageTimer = MakeBigGraphStageTimer("CompactSyncNodes", "GenerateBigGraph");
            ret = graph->CompactSyncNodes();
            if (ret != HCCL_SUCCESS) {
                HCCL_VM_ERROR(
                    "{} Failed to compact big-graph sync-stream nodes, ret={}",
                    MakeErrorCodeText(ErrorCode::GRAPH_STRUCTURE_INVALID), static_cast<uint32_t>(ret));
                return ret;
            }
            stageTimer.SetStatus("success");
        }
        graph_ = std::move(graph);
        HCCL_VM_INFO(
            "Generated big graph, nodeCount={}, rankCount={}", graph_->GetNodes().size(),
            graph_->GetTaskQueues().size());
        return HCCL_SUCCESS;
    }

    HcclResult BigGraphCheckerV3::SingleTaskCheck() { return HCCL_E_NOT_SUPPORT; }

    HcclResult BigGraphCheckerV3::SyncCheck()
    {
        if (graph_ == nullptr || graph_->GetMainStartNode() == nullptr) {
            HCCL_VM_ERROR(
                "{} Cannot run big graph sync-conflict check before the graph is generated",
                MakeErrorCodeText(ErrorCode::CHECKER_RUNTIME_ERROR));
            return HCCL_E_PARA;
        }

        TaskGraphGeneratorV3::SyncConflictCheckStats stats;
        const HcclResult ret
            = TaskGraphGeneratorV3::CheckSyncResourceConflict(graph_->GetMainStartNode(), &stats, "SyncCheck");
        HCCL_VM_INFO(
            "Big graph sync-conflict check finished, status={}, originalNodeCount={}, copiedNodeCount={}, "
            "copiedEdgeCount={}, resourceBucketCount={}, pairCount={}, checkedBucketCount={}, conflictCount={}",
            ret == HCCL_SUCCESS ? "success" : "failed", stats.originalNodeCount, stats.copiedNodeCount,
            stats.copiedEdgeCount, stats.resourceBucketCount, stats.pairCount, stats.checkedBucketCount,
            stats.conflictCount);
        return ret;
    }

    HcclResult BigGraphCheckerV3::MemConflictCheck() { return HCCL_E_NOT_SUPPORT; }

    HcclResult BigGraphCheckerV3::SemanticCheck() { return HCCL_E_NOT_SUPPORT; }

} // namespace BigGraphCheckV3
} // namespace HcclSim
