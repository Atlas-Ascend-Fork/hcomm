/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aiv_task_snapshot_loader.h"
#include "sim_common_api.h"

#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <nlohmann_json/json.hpp>

using json = nlohmann::json;
namespace fs = std::filesystem;

constexpr char AIV_RANK_TASK_FILE_PREFIX[] = "hcclvm_aiv_device";
constexpr char AIV_RANK_TASK_FILE_SUFFIX[] = "_task.json";
constexpr char AIV_RANK_TASK_FILE_LAUNCH_MARKER[] = "_launch";

static void SetCommonError(std::string* errorMessage, const std::string& message)
{
    if (errorMessage != nullptr) {
        *errorMessage = message;
    }
}

static bool ResolveAivSnapshotDirectory(fs::path& snapshotDir, std::string* errorMessage)
{
    snapshotDir = fs::path(InstallPath::ResolveToInstallRoot("data"));
    std::error_code ec;
    if (!fs::exists(snapshotDir, ec) || ec || !fs::is_directory(snapshotDir, ec)) {
        SetCommonError(errorMessage, "AIV data directory does not exist: " + snapshotDir.string());
        return false;
    }

    return true;
}

static bool
ResolveRankTaskFilePath(uint64_t deviceId, uint64_t launchIndex, std::string& filePath, std::string* errorMessage)
{
    fs::path snapshotDir;
    if (!ResolveAivSnapshotDirectory(snapshotDir, errorMessage)) {
        return false;
    }

    std::error_code ec;
    filePath = (snapshotDir
                / (std::string(AIV_RANK_TASK_FILE_PREFIX) + std::to_string(deviceId)
                   + std::string(AIV_RANK_TASK_FILE_LAUNCH_MARKER) + std::to_string(launchIndex)
                   + std::string(AIV_RANK_TASK_FILE_SUFFIX)))
                   .string();
    if (!fs::exists(filePath, ec) || ec) {
        SetCommonError(errorMessage, "AIV task json file does not exist: " + filePath);
        return false;
    }

    return true;
}

static std::vector<uint32_t> LoadTaskIdsFromPayload(const json& payload, const char* fieldName)
{
    std::vector<uint32_t> taskIds;
    if (!payload.is_object() || !payload.contains(fieldName) || !payload[fieldName].is_array()) {
        return taskIds;
    }
    for (const auto& taskIdJson : payload[fieldName]) {
        taskIds.push_back(taskIdJson.get<uint32_t>());
    }
    return taskIds;
}

static bool
ParseDataSlice(const json& payload, const char* pipeName, AivSim::AivDataSlice& slice, std::string* errorMessage)
{
    if (!payload.is_object() || !payload.contains(pipeName) || !payload[pipeName].is_object()) {
        SetCommonError(errorMessage, std::string("task payload missing data slice pipe: ") + pipeName);
        return false;
    }

    const auto& sliceJson = payload[pipeName];
    slice = AivSim::AivDataSlice(
        static_cast<AivSim::AivBufferType>(sliceJson.value("bufferType", 0U)), sliceJson.value("deviceId", UINT32_MAX),
        sliceJson.value("offset", 0ULL), sliceJson.value("virtualAddr", 0ULL), sliceJson.value("size", 0ULL));
    return true;
}

// 真机内联区只承载 sizeof(T) 字节原始数据，没有 dtype；反序列化按 valueSize 还原宽度。
template <typename T>
static std::shared_ptr<AivSim::AivTask>
MakeTypedTransValue(const AivSim::AivDataSlice& dst, const uint8_t* rawBytes, uint64_t channelHandle)
{
    T value{};
    std::memcpy(&value, rawBytes, sizeof(T));
    return std::make_shared<AivSim::AivTaskTransValue<T>>(dst, value, channelHandle);
}

static std::shared_ptr<AivSim::AivTask>
MakeTransValueTask(const AivSim::AivDataSlice& dst, const uint8_t* rawBytes, uint32_t valueSize, uint64_t channelHandle)
{
    switch (valueSize) {
        case 1U:
            return MakeTypedTransValue<uint8_t>(dst, rawBytes, channelHandle);
        case 2U:
            return MakeTypedTransValue<uint16_t>(dst, rawBytes, channelHandle);
        case 3U:
            return MakeTypedTransValue<AivSim::AivInlineValue<3U>>(dst, rawBytes, channelHandle);
        case 4U:
            return MakeTypedTransValue<uint32_t>(dst, rawBytes, channelHandle);
        case 5U:
            return MakeTypedTransValue<AivSim::AivInlineValue<5U>>(dst, rawBytes, channelHandle);
        case 6U:
            return MakeTypedTransValue<AivSim::AivInlineValue<6U>>(dst, rawBytes, channelHandle);
        case 7U:
            return MakeTypedTransValue<AivSim::AivInlineValue<7U>>(dst, rawBytes, channelHandle);
        case 8U:
            return MakeTypedTransValue<uint64_t>(dst, rawBytes, channelHandle);
        default:
            return nullptr;
    }
}

static bool ParseRuntimeTaskArray(
    const json& taskArray, std::vector<std::shared_ptr<AivSim::AivTask>>& tasks,
    std::map<uint32_t, std::shared_ptr<AivSim::AivTaskPipeBarrier>>* barrierTaskMap,
    std::vector<std::pair<std::shared_ptr<AivSim::AivTaskPipeBarrier>, std::vector<uint32_t>>>* pendingBarrierGroups,
    std::string* errorMessage)
{
    tasks.clear();
    if (!taskArray.is_array()) {
        SetCommonError(errorMessage, "runtime task array is not array");
        return false;
    }

    for (const auto& taskJson : taskArray) {
        const auto taskType = static_cast<AivSim::AivTaskType>(
            taskJson.value("taskType", static_cast<uint32_t>(AivSim::AivTaskType::INVALID_TYPE)));
        const json payload = taskJson.value("payload", json::object());

        std::shared_ptr<AivSim::AivTask> task;
        switch (taskType) {
            case AivSim::AivTaskType::MEM_COPY: {
                AivSim::AivDataSlice src;
                AivSim::AivDataSlice dst;
                if (!ParseDataSlice(payload, "src", src, errorMessage)
                    || !ParseDataSlice(payload, "dst", dst, errorMessage)) {
                    return false;
                }
                task = std::make_shared<AivSim::AivTaskMemCopy>(src, dst);
                break;
            }
            case AivSim::AivTaskType::REDUCE: {
                AivSim::AivDataSlice src;
                AivSim::AivDataSlice dst;
                if (!ParseDataSlice(payload, "src", src, errorMessage)
                    || !ParseDataSlice(payload, "dst", dst, errorMessage)) {
                    return false;
                }
                task = std::make_shared<AivSim::AivTaskReduce>(
                    src, dst, payload.value("dataType", 0U), payload.value("reduceOp", 0U));
                break;
            }
            case AivSim::AivTaskType::COMPUTE: {
                AivSim::AivDataSlice src0;
                AivSim::AivDataSlice src1;
                AivSim::AivDataSlice dst;
                if (!ParseDataSlice(payload, "src0", src0, errorMessage)
                    || !ParseDataSlice(payload, "src1", src1, errorMessage)
                    || !ParseDataSlice(payload, "dst", dst, errorMessage)) {
                    return false;
                }
                task = std::make_shared<AivSim::AivTaskCompute>(
                    src0, src1, dst, payload.value("dataType", 0U), payload.value("reduceOp", 0U));
                break;
            }
            case AivSim::AivTaskType::SET_FLAG:
                task = std::make_shared<AivSim::AivTaskSetFlag>(
                    static_cast<AscendC::pipe_t>(payload.value("srcPipe", static_cast<uint32_t>(AscendC::PIPE_ALL))),
                    static_cast<AscendC::pipe_t>(payload.value("dstPipe", static_cast<uint32_t>(AscendC::PIPE_ALL))),
                    payload.value("eventId", 0));
                break;
            case AivSim::AivTaskType::WAIT_FLAG:
                task = std::make_shared<AivSim::AivTaskWaitFlag>(
                    static_cast<AscendC::pipe_t>(payload.value("srcPipe", static_cast<uint32_t>(AscendC::PIPE_ALL))),
                    static_cast<AscendC::pipe_t>(payload.value("dstPipe", static_cast<uint32_t>(AscendC::PIPE_ALL))),
                    payload.value("eventId", 0));
                break;
            case AivSim::AivTaskType::PIPE_BARRIER:
                task = std::make_shared<AivSim::AivTaskPipeBarrier>(
                    static_cast<AscendC::pipe_t>(payload.value("pipeType", static_cast<uint32_t>(AscendC::PIPE_ALL))));
                break;
            case AivSim::AivTaskType::SYNC_ALL:
                task = std::make_shared<AivSim::AivTaskSyncAll>(payload.value("syncRound", UINT32_MAX));
                break;
            case AivSim::AivTaskType::SEND_FLAG: {
                AivSim::AivDataSlice flagBuffer;
                if (!ParseDataSlice(payload, "flagBuffer", flagBuffer, errorMessage)) {
                    return false;
                }
                task = std::make_shared<AivSim::AivTaskSendFlag>(
                    payload.value("targetRank", UINT32_MAX), flagBuffer, payload.value("flagValue", 0));
                break;
            }
            case AivSim::AivTaskType::RECV_FLAG: {
                AivSim::AivDataSlice flagBuffer;
                if (!ParseDataSlice(payload, "flagBuffer", flagBuffer, errorMessage)) {
                    return false;
                }
                task = std::make_shared<AivSim::AivTaskRecvFlag>(
                    payload.value("targetRank", UINT32_MAX), flagBuffer, payload.value("flagValue", 0),
                    payload.value("clearAfter", false));
                break;
            }
            case AivSim::AivTaskType::TRANS_VALUE: {
                AivSim::AivDataSlice dst;
                if (!ParseDataSlice(payload, "dst", dst, errorMessage)) {
                    return false;
                }

                // 内联区上限 8B：valueSize 必填且只能是 1~8，value 承载全部原始字节。
                if (!payload.contains("valueSize")) {
                    SetCommonError(
                        errorMessage,
                        "TransValue valueSize missing, taskId=" + std::to_string(taskJson.value("taskId", 0U)));
                    return false;
                }
                // 快照是外部输入：不能依赖写端 static_assert，类型/符号和范围都要在入口独立校验。
                // 类型检查拒绝负值、浮点、字符串，避免 get<uint32_t> 窄化或抛异常。
                const auto& valueSizeJson = payload.at("valueSize");
                if (!valueSizeJson.is_number_unsigned()) {
                    SetCommonError(
                        errorMessage, "TransValue valueSize is not an unsigned integer, taskId="
                                          + std::to_string(taskJson.value("taskId", 0U)));
                    return false;
                }
                // is_number_unsigned 只保证非负，不保证 <= 8；0、9、16、超大值在这里拒绝。
                const uint64_t valueSize64 = valueSizeJson.get<uint64_t>();
                if (valueSize64 == 0U || valueSize64 > AivSim::AIV_WQE_INLINE_MAX_BYTES) {
                    SetCommonError(
                        errorMessage,
                        "TransValue valueSize out of range, taskId=" + std::to_string(taskJson.value("taskId", 0U))
                            + ", valueSize=" + std::to_string(valueSize64));
                    return false;
                }
                const uint32_t valueSize = static_cast<uint32_t>(valueSize64);

                if (!payload.contains("value") || !payload.at("value").is_number_unsigned()) {
                    SetCommonError(
                        errorMessage, "TransValue value missing or not an unsigned integer, taskId="
                                          + std::to_string(taskJson.value("taskId", 0U)));
                    return false;
                }
                const uint64_t rawValue = payload.at("value").get<uint64_t>();
                std::array<uint8_t, AivSim::AIV_WQE_INLINE_MAX_BYTES> rawBytes{};
                std::memcpy(rawBytes.data(), &rawValue, valueSize);

                if (dst.GetSize() < valueSize) {
                    SetCommonError(
                        errorMessage, "TransValue dst too small, taskId=" + std::to_string(taskJson.value("taskId", 0U))
                                          + ", valueSize=" + std::to_string(valueSize)
                                          + ", dstSize=" + std::to_string(dst.GetSize()));
                    return false;
                }

                task = MakeTransValueTask(
                    dst, rawBytes.data(), valueSize,
                    payload.value("channelHandle", static_cast<uint64_t>(AivSim::INVALID_CHANNEL_HANDLE)));
                if (task == nullptr) {
                    SetCommonError(
                        errorMessage,
                        "TransValue width unsupported, taskId=" + std::to_string(taskJson.value("taskId", 0U))
                            + ", valueSize=" + std::to_string(valueSize));
                    return false;
                }
                break;
            }
            // 成对边界只需还原对端任务号（pairTaskId），执行期靠它做跨队列门控。
            case AivSim::AivTaskType::COMMIT_START: {
                auto commitStart = std::make_shared<AivSim::AivTaskCommitStart>();
                commitStart->SetPairTaskId(payload.value("pairTaskId", UINT32_MAX));
                task = commitStart;
                break;
            }
            case AivSim::AivTaskType::COMMIT_END: {
                auto commitEnd = std::make_shared<AivSim::AivTaskCommitEnd>();
                commitEnd->SetPairTaskId(payload.value("pairTaskId", UINT32_MAX));
                commitEnd->SetChannelHandle(
                    payload.value("channelHandle", static_cast<uint64_t>(AivSim::INVALID_CHANNEL_HANDLE)));
                task = commitEnd;
                break;
            }
            case AivSim::AivTaskType::DRAIN_START: {
                auto drainStart = std::make_shared<AivSim::AivTaskDrainStart>();
                drainStart->SetPairTaskId(payload.value("pairTaskId", UINT32_MAX));
                drainStart->SetChannelHandle(
                    payload.value("channelHandle", static_cast<uint64_t>(AivSim::INVALID_CHANNEL_HANDLE)));
                task = drainStart;
                break;
            }
            case AivSim::AivTaskType::DRAIN_END: {
                auto drainEnd = std::make_shared<AivSim::AivTaskDrainEnd>();
                drainEnd->SetPairTaskId(payload.value("pairTaskId", UINT32_MAX));
                task = drainEnd;
                break;
            }
            default:
                SetCommonError(
                    errorMessage,
                    "unsupported AIV runtime task type: " + std::to_string(static_cast<uint32_t>(taskType)));
                return false;
        }

        task->SetTaskId(taskJson.value("taskId", 0U));
        task->SetRankId(taskJson.value("rankId", 0U));
        task->SetDeviceId(taskJson.value("deviceId", UINT32_MAX));
        task->SetCommId(taskJson.value("commId", 0ULL));
        task->SetBlockId(taskJson.value("blockId", 0U));
        task->SetCurPipe(
            static_cast<AscendC::pipe_t>(taskJson.value("curPipe", static_cast<uint32_t>(AscendC::PIPE_ALL))));
        tasks.push_back(task);

        if (taskType == AivSim::AivTaskType::PIPE_BARRIER && barrierTaskMap != nullptr
            && pendingBarrierGroups != nullptr) {
            auto barrierTask = std::dynamic_pointer_cast<AivSim::AivTaskPipeBarrier>(task);
            (*barrierTaskMap)[barrierTask->GetTaskId()] = barrierTask;
            pendingBarrierGroups->push_back({barrierTask, LoadTaskIdsFromPayload(payload, "barrierGroupTaskIds")});
        }
    }

    return true;
}

static bool ParseUrmaChannels(const json& channelsJson, AivRuntimeTaskSnapshot& taskSnapshot, std::string* errorMessage)
{
    if (!channelsJson.is_array()) {
        SetCommonError(errorMessage, "urmaChannels is not an array");
        return false;
    }

    taskSnapshot.urmaChannels.clear();
    for (const auto& channelJson : channelsJson) {
        if (!channelJson.is_object()) {
            SetCommonError(errorMessage, "urmaChannels entry is not an object");
            return false;
        }

        AivRuntimeUrmaChannelTaskSnapshot channel;
        channel.channelHandle = channelJson.value("channelHandle", 0ULL);

        // channel 队列只有 CommitEnd / DrainStart / 效果任务，不存在 PipeBarrier，
        // 因此不收集屏障组（那是 block 队列才需要的）。
        if (!ParseRuntimeTaskArray(
                channelJson.value("tasks", json::array()), channel.tasks, nullptr, nullptr, errorMessage)) {
            return false;
        }

        taskSnapshot.urmaChannels.push_back(std::move(channel));
    }
    return true;
}

static bool ResolveBarrierGroups(
    const std::map<uint32_t, std::shared_ptr<AivSim::AivTaskPipeBarrier>>& barrierTaskMap,
    const std::vector<std::pair<std::shared_ptr<AivSim::AivTaskPipeBarrier>, std::vector<uint32_t>>>&
        pendingBarrierGroups,
    std::string* errorMessage)
{
    for (const auto& pendingBarrierGroup : pendingBarrierGroups) {
        const auto& barrierTask = pendingBarrierGroup.first;
        for (const auto barrierTaskId : pendingBarrierGroup.second) {
            auto barrierIt = barrierTaskMap.find(barrierTaskId);
            if (barrierIt == barrierTaskMap.end()) {
                SetCommonError(errorMessage, "failed to resolve barrier group taskId " + std::to_string(barrierTaskId));
                return false;
            }
            // 只登记任务号：屏障组只需要 id，Checker/Runner 各自用自己的映射解析。
            (void)barrierIt;
            barrierTask->AddBarrierGroupTaskId(barrierTaskId);
        }
    }
    return true;
}

static bool ParseRuntimeRank(const json& rankJson, AivRuntimeTaskSnapshot& taskSnapshot, std::string* errorMessage)
{
    if (!rankJson.contains("aivCores") || !rankJson["aivCores"].is_array()) {
        SetCommonError(errorMessage, "runtime snapshot missing aivCores array");
        return false;
    }

    taskSnapshot.blocks.clear();
    taskSnapshot.urmaChannels.clear();
    std::map<uint32_t, std::shared_ptr<AivSim::AivTaskPipeBarrier>> barrierTaskMap;
    std::vector<std::pair<std::shared_ptr<AivSim::AivTaskPipeBarrier>, std::vector<uint32_t>>> pendingBarrierGroups;
    for (const auto& blockJson : rankJson["aivCores"]) {
        AivRuntimeBlockTaskSnapshot block;
        block.blockIdx = blockJson.value("blockIdx", 0U);

        if (!ParseRuntimeTaskArray(
                blockJson.value("scalarTasks", json::array()), block.scalarTasks, &barrierTaskMap,
                &pendingBarrierGroups, errorMessage)) {
            return false;
        }
        if (!ParseRuntimeTaskArray(
                blockJson.value("mte2Tasks", json::array()), block.mte2Tasks, &barrierTaskMap, &pendingBarrierGroups,
                errorMessage)) {
            return false;
        }
        if (!ParseRuntimeTaskArray(
                blockJson.value("mte3Tasks", json::array()), block.mte3Tasks, &barrierTaskMap, &pendingBarrierGroups,
                errorMessage)) {
            return false;
        }

        taskSnapshot.blocks.push_back(std::move(block));
    }

    if (!ResolveBarrierGroups(barrierTaskMap, pendingBarrierGroups, errorMessage)) {
        return false;
    }

    if (rankJson.contains("urmaChannels")) {
        if (!ParseUrmaChannels(rankJson["urmaChannels"], taskSnapshot, errorMessage)) {
            return false;
        }
    }
    return true;
}

void AivTaskSnapshotLoader::SetError(std::string* errorMessage, const std::string& message)
{
    if (errorMessage != nullptr) {
        *errorMessage = message;
    }
}

bool AivTaskSnapshotLoader::LoadRuntimeTasks(
    uint64_t deviceId, uint64_t launchIndex, AivRuntimeTaskSnapshot& taskSnapshot, std::string* errorMessage)
{
    std::string filePath;
    if (!ResolveRankTaskFilePath(deviceId, launchIndex, filePath, errorMessage)) {
        return false;
    }

    taskSnapshot.filePath = filePath;
    taskSnapshot.blocks.clear();

    std::ifstream ifs(filePath);
    if (!ifs.is_open()) {
        SetError(errorMessage, "failed to open file: " + filePath);
        return false;
    }

    const json rankJson = json::parse(ifs, nullptr, false);
    if (rankJson.is_discarded()) {
        SetError(errorMessage, "failed to parse file: " + filePath);
        return false;
    }

    if (!ParseRuntimeRank(rankJson, taskSnapshot, errorMessage)) {
        return false;
    }

    return true;
}
