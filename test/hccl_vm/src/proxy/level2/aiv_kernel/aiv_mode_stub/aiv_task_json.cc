/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aiv_task_json.h"
#include "aiv_snapshot_binary_format_v3.h"
#include "sim_common_api.h"

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace AivSim {
namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {
    std::string MakeTaskFileName(uint32_t deviceId, uint64_t launchIndex)
    {
        return "hcclvm_aiv_device" + std::to_string(deviceId) + "_launch" + std::to_string(launchIndex) + "_task.json";
    }
} // namespace

uint64_t ResolveSerializedDataSliceOffset(const AivKernelExecutor& executor, const AivDataSlice& slice)
{
    // globalOffsetBase 描述的是"本 rank 这一级的视图相对 op 基址的偏移"。只有本 rank 拥有的
    // 切片才能叠加它：对端 OUTPUT 切片的 offset 是对端 buffer 内的偏移，叠加本 rank 的视图
    // 偏移会凭空多出一段（多级算法里各级偏移不同，尤其明显）。对端切片一律按原始偏移落盘，
    // 绝对地址看 virtualAddr。
    const bool ownedByCurrentRank = slice.GetDeviceId() == executor.GetDeviceId(executor.GetRankId());
    if (slice.GetType() == AivBufferType::INPUT) {
        return ownedByCurrentRank ? slice.GetOffset() + executor.GetInputGlobalOffsetBase() : slice.GetOffset();
    }
    if (slice.GetType() == AivBufferType::OUTPUT) {
        return ownedByCurrentRank ? slice.GetOffset() + executor.GetOutputGlobalOffsetBase() : slice.GetOffset();
    }
    return slice.GetOffset();
}

json SerializeDataSlice(const AivKernelExecutor& executor, const AivDataSlice& slice)
{
    return json{
        {"bufferType", static_cast<uint32_t>(slice.GetType())},
        {"bufferTypeName", GetAivBufferTypeName(slice.GetType())},
        {"deviceId", slice.GetDeviceId()},
        {"offset", ResolveSerializedDataSliceOffset(executor, slice)},
        {"virtualAddr", slice.GetVirtualAddr()},
        {"size", slice.GetSize()},
    };
}

std::string SerializeKernelName(const AivOpParam& opParam)
{
    uint32_t kernelNameLen = 0;
    while (kernelNameLen < AIV_OP_KERNEL_NAME_MAX_LEN && opParam.kernelName[kernelNameLen] != '\0') {
        ++kernelNameLen;
    }
    return std::string(opParam.kernelName, kernelNameLen);
}

json SerializeOpParam(const AivOpParam& opParam)
{
    return json{
        {"dataType", opParam.dataType},
        {"len", opParam.len},
        {"reduceOp", opParam.reduceOp},
        {"root", opParam.root},
        {"sliceId", opParam.sliceId},
        {"inputStride", opParam.inputStride},
        {"outputStride", opParam.outputStride},
        {"kernelName", SerializeKernelName(opParam)},
        {"subCommRankLevel", opParam.subCommRankLevel},
        {"level0ChannelNumPerRank", opParam.level0ChannelNumPerRank},
    };
}

template <class TaskT>
std::vector<uint32_t> SerializeTaskIds(const std::vector<std::shared_ptr<TaskT>>& tasks)
{
    std::vector<uint32_t> taskIds;
    taskIds.reserve(tasks.size());
    for (const auto& task : tasks) {
        if (task != nullptr) {
            taskIds.push_back(task->GetTaskId());
        }
    }
    return taskIds;
}

json SerializeTaskBase(const AivTask& task)
{
    return json{
        {"taskType", static_cast<uint32_t>(task.GetTaskType())},
        {"taskTypeName", GetTypeName(task.GetTaskType())},
        {"taskId", task.GetTaskId()},
        {"rankId", task.GetRankId()},
        {"deviceId", task.GetDeviceId()},
        {"commId", task.GetCommId()},
        {"blockId", task.GetBlockId()},
        {"curPipe", static_cast<uint32_t>(task.GetCurPipe())},
        {"curPipeName", AscendC::GetPipeName(task.GetCurPipe())},
    };
}

json SerializeTaskByDynamicType(const AivKernelExecutor& executor, const std::shared_ptr<AivTask>& task)
{
    if (task == nullptr) {
        return json{};
    }

    json taskJson = SerializeTaskBase(*task);
    json payload = json::object();

    if (const auto* memCopyTask = dynamic_cast<const AivTaskMemCopy*>(task.get()); memCopyTask != nullptr) {
        payload["src"] = SerializeDataSlice(executor, memCopyTask->GetSrc());
        payload["dst"] = SerializeDataSlice(executor, memCopyTask->GetDst());
    } else if (const auto* reduceTask = dynamic_cast<const AivTaskReduce*>(task.get()); reduceTask != nullptr) {
        payload["src"] = SerializeDataSlice(executor, reduceTask->GetSrc());
        payload["dst"] = SerializeDataSlice(executor, reduceTask->GetDst());
        payload["dataType"] = reduceTask->GetDataType();
        payload["reduceOp"] = reduceTask->GetReduceOp();
        payload["reduceOpName"] = GetReduceOpName(static_cast<ReduceOp>(reduceTask->GetReduceOp()));
    } else if (const auto* computeTask = dynamic_cast<const AivTaskCompute*>(task.get()); computeTask != nullptr) {
        payload["src0"] = SerializeDataSlice(executor, computeTask->GetSrc0());
        payload["src1"] = SerializeDataSlice(executor, computeTask->GetSrc1());
        payload["dst"] = SerializeDataSlice(executor, computeTask->GetDst());
        payload["dataType"] = computeTask->GetDataType();
        payload["reduceOp"] = computeTask->GetReduceOp();
        payload["reduceOpName"] = GetReduceOpName(static_cast<ReduceOp>(computeTask->GetReduceOp()));
    } else if (const auto* setFlagTask = dynamic_cast<const AivTaskSetFlag*>(task.get()); setFlagTask != nullptr) {
        payload["srcPipe"] = static_cast<uint32_t>(setFlagTask->GetSrcPipe());
        payload["srcPipeName"] = AscendC::GetPipeName(setFlagTask->GetSrcPipe());
        payload["dstPipe"] = static_cast<uint32_t>(setFlagTask->GetDstPipe());
        payload["dstPipeName"] = AscendC::GetPipeName(setFlagTask->GetDstPipe());
        payload["eventId"] = setFlagTask->GetEventId();
    } else if (const auto* waitFlagTask = dynamic_cast<const AivTaskWaitFlag*>(task.get()); waitFlagTask != nullptr) {
        payload["srcPipe"] = static_cast<uint32_t>(waitFlagTask->GetSrcPipe());
        payload["srcPipeName"] = AscendC::GetPipeName(waitFlagTask->GetSrcPipe());
        payload["dstPipe"] = static_cast<uint32_t>(waitFlagTask->GetDstPipe());
        payload["dstPipeName"] = AscendC::GetPipeName(waitFlagTask->GetDstPipe());
        payload["eventId"] = waitFlagTask->GetEventId();
    } else if (const auto* pipeBarrierTask = dynamic_cast<const AivTaskPipeBarrier*>(task.get());
               pipeBarrierTask != nullptr) {
        payload["pipeType"] = static_cast<uint32_t>(pipeBarrierTask->GetPipeType());
        payload["pipeTypeName"] = AscendC::GetPipeName(pipeBarrierTask->GetPipeType());
        payload["barrierGroupTaskIds"] = pipeBarrierTask->GetBarrierGroupTaskIds();
    } else if (const auto* syncAllTask = dynamic_cast<const AivTaskSyncAll*>(task.get()); syncAllTask != nullptr) {
        payload["syncRound"] = syncAllTask->GetSyncRound();
    } else if (const auto* sendFlagTask = dynamic_cast<const AivTaskSendFlag*>(task.get()); sendFlagTask != nullptr) {
        payload["targetRank"] = sendFlagTask->GetTargetRank();
        payload["flagBuffer"] = SerializeDataSlice(executor, sendFlagTask->GetFlagBuffer());
        payload["flagValue"] = sendFlagTask->GetFlagValue();
    } else if (const auto* recvFlagTask = dynamic_cast<const AivTaskRecvFlag*>(task.get()); recvFlagTask != nullptr) {
        payload["targetRank"] = recvFlagTask->GetTargetRank();
        payload["flagBuffer"] = SerializeDataSlice(executor, recvFlagTask->GetFlagBuffer());
        payload["flagValue"] = recvFlagTask->GetFlagValue();
        payload["clearAfter"] = recvFlagTask->GetClearAfter();
    } else if (task->GetTaskType() == AivTaskType::TRANS_VALUE) {
        // 目的切片是 TransValue 的效果载体（写 notify 槽或 output 地址槽），必须落盘；
        // 用基类虚接口取，避免按模板 T 做 downcast。
        if (const AivDataSlice* dst = task->GetInlineValueDst(); dst != nullptr) {
            payload["dst"] = SerializeDataSlice(executor, *dst);
        }
        // 真机 WQE 内联区只承载 sizeof(T) 字节原始数据，没有 dtype。
        // 当前内联区上限设置为 8B。
        uint8_t rawValue[AIV_WQE_INLINE_MAX_BYTES] = {};
        const uint32_t valueSize = task->ExportInlineValue(rawValue, sizeof(rawValue));
        uint64_t inlineValue = 0;
        std::memcpy(&inlineValue, rawValue, std::min<uint32_t>(valueSize, sizeof(uint64_t)));
        payload["value"] = inlineValue;
        payload["valueSize"] = valueSize;
    } else if (const auto* commitStartTask = dynamic_cast<const AivTaskCommitStart*>(task.get());
               commitStartTask != nullptr) {
        payload["pairTaskId"] = commitStartTask->GetPairTaskId();
    } else if (const auto* commitEndTask = dynamic_cast<const AivTaskCommitEnd*>(task.get());
               commitEndTask != nullptr) {
        payload["channelHandle"] = commitEndTask->GetChannelHandle();
        payload["pairTaskId"] = commitEndTask->GetPairTaskId();
    } else if (const auto* drainStartTask = dynamic_cast<const AivTaskDrainStart*>(task.get());
               drainStartTask != nullptr) {
        payload["channelHandle"] = drainStartTask->GetChannelHandle();
        payload["pairTaskId"] = drainStartTask->GetPairTaskId();
    } else if (const auto* drainEndTask = dynamic_cast<const AivTaskDrainEnd*>(task.get()); drainEndTask != nullptr) {
        payload["pairTaskId"] = drainEndTask->GetPairTaskId();
    }

    taskJson["payload"] = std::move(payload);
    return taskJson;
}

json SerializeTaskArray(const AivKernelExecutor& executor, const std::vector<std::shared_ptr<AivTask>>& tasks)
{
    json taskArray = json::array();
    for (const auto& task : tasks) {
        taskArray.push_back(SerializeTaskByDynamicType(executor, task));
    }
    return taskArray;
}

json SerializeCore(const AivKernelExecutor& executor, const AivCore& core)
{
    return json{
        {"blockIdx", core.GetBlockIdx()},
        {"scalarTasks", SerializeTaskArray(executor, core.GetScalarPipe())},
        {"mte2Tasks", SerializeTaskArray(executor, core.GetMTE2Pipe())},
        {"mte3Tasks", SerializeTaskArray(executor, core.GetMTE3Pipe())},
    };
}

uint64_t ResolveBufferSize(const AivKernelExecutor& executor, bool useCclBuffer)
{
    for (uint32_t rank = 0; rank < executor.GetRankSize(); ++rank) {
        const Mem buffer = useCclBuffer ? executor.GetCclBuffer(rank) : executor.GetAivCommInfoBuffer(rank);
        if (buffer.size != 0) {
            return buffer.size;
        }
    }
    return 0;
}

bool WriteBytesAtomically(const char* data, size_t size, const std::string& filePath)
{
    const fs::path outputPath(filePath);
    const fs::path tempPath = outputPath.string() + ".tmp";

    std::error_code ec;
    fs::create_directories(outputPath.parent_path(), ec);
    if (ec) {
        return false;
    }

    std::ofstream ofs(tempPath, std::ios::out | std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) {
        return false;
    }
    ofs.write(data, static_cast<std::streamsize>(size));
    ofs.close();
    if (!ofs) {
        return false;
    }

    fs::rename(tempPath, outputPath, ec);
    if (!ec) {
        return true;
    }

    fs::remove(outputPath, ec);
    ec.clear();
    fs::rename(tempPath, outputPath, ec);
    return !ec;
}

bool WriteJsonAtomically(const json& content, const std::string& filePath)
{
    const std::string serialized = content.dump(2) + '\n';
    return WriteBytesAtomically(serialized.data(), serialized.size(), filePath);
}

bool WriteSnapshotBinaryAtomically(const json& content, const std::string& jsonPath, const std::string& binaryPath)
{
    uint64_t sourceJsonSize = 0;
    uint64_t sourceJsonMtimeNs = 0;
    if (!AivSnapshotBinaryV3::GetJsonSourceSignature(jsonPath, sourceJsonSize, sourceJsonMtimeNs)) {
        return false;
    }
    std::vector<uint8_t> serialized;
    if (!AivSnapshotBinaryV3::Encode(content, serialized, sourceJsonSize, sourceJsonMtimeNs)) {
        return false;
    }
    return WriteBytesAtomically(reinterpret_cast<const char*>(serialized.data()), serialized.size(), binaryPath);
}

bool ResolveExecutorJsonFilePath(const AivKernelExecutor& executor, uint32_t launchIndex, std::string& filePath)
{
    const std::string dataRelPath = "data/" + MakeTaskFileName(executor.GetDeviceId(executor.GetRankId()), launchIndex);
    filePath = InstallPath::ResolveToInstallRoot(dataRelPath);
    return true;
}

json SerializeExecutor(const AivKernelExecutor& executor, uint32_t launchIndex)
{
    json rankJson = json::object();
    rankJson["mode"] = "aiv";
    rankJson["commId"] = executor.GetCommId();
    rankJson["commName"] = executor.GetCommName();
    rankJson["rank"] = executor.GetRankId();
    rankJson["deviceId"] = executor.GetDeviceId(executor.GetRankId());
    rankJson["launchIndex"] = launchIndex;
    rankJson["rankSize"] = executor.GetRankSize();
    rankJson["inputGlobalOffsetBase"] = executor.GetInputGlobalOffsetBase();
    rankJson["outputGlobalOffsetBase"] = executor.GetOutputGlobalOffsetBase();
    // 视图（本级 kernel 入参）与 op 级基址同时落盘：base = 视图 - globalOffsetBase，
    // totalSize = 视图可用长度 + 偏移。这样单看快照就能还原"本 rank 本次算子申请的 output"，
    const uint64_t inBaseOff = executor.GetInputGlobalOffsetBase();
    const uint64_t outBaseOff = executor.GetOutputGlobalOffsetBase();
    const uint64_t inViewAddr = executor.GetInBuffer().addr;
    const uint64_t outViewAddr = executor.GetOutBuffer().addr;
    rankJson["inBufferBase"] = (inViewAddr >= inBaseOff) ? inViewAddr - inBaseOff : 0;
    rankJson["outBufferBase"] = (outViewAddr >= outBaseOff) ? outViewAddr - outBaseOff : 0;
    rankJson["inBufferSize"] = executor.GetInBuffer().size;
    rankJson["outBufferSize"] = executor.GetOutBuffer().size;
    rankJson["inBufferTotalSize"] = (inViewAddr >= inBaseOff) ? executor.GetInBuffer().size + inBaseOff : 0;
    rankJson["outBufferTotalSize"] = (outViewAddr >= outBaseOff) ? executor.GetOutBuffer().size + outBaseOff : 0;
    rankJson["cclBufferSize"] = ResolveBufferSize(executor, true);
    rankJson["aivCommInfoSize"] = ResolveBufferSize(executor, false);
    rankJson["ubBufferSize"] = executor.GetUbBufferSize();
    json ubBuffers = json::array();
    const auto& ubBufferInfos = executor.GetUbBufferInfos();
    for (size_t blockId = 0; blockId < ubBufferInfos.size(); ++blockId) {
        const auto& buffer = ubBufferInfos[blockId];
        ubBuffers.push_back(json{
            {"blockId", blockId},
            {"deviceId", executor.GetDeviceId(executor.GetRankId())},
            {"Addr", buffer.addr},
            {"size", buffer.size},
        });
    }
    rankJson["ubBuffers"] = std::move(ubBuffers);
    json aivCommInfoBuffers = json::array();
    for (RankId rankId = 0; rankId < executor.GetRankSize(); ++rankId) {
        const Mem buffer = executor.GetAivCommInfoBuffer(rankId);
        if (buffer.addr == 0 || buffer.size == 0 || executor.GetDeviceId(rankId) == UINT32_MAX) {
            continue;
        }
        aivCommInfoBuffers.push_back(json{
            {"rank", rankId},
            {"deviceId", executor.GetDeviceId(rankId)},
            {"Addr", buffer.addr},
            {"size", buffer.size},
        });
    }
    rankJson["aivCommInfoBuffers"] = std::move(aivCommInfoBuffers);
    rankJson["curOp"] = SerializeOpParam(executor.GetCurOp());

    json coreArray = json::array();
    for (const auto& core : executor.GetAivCores()) {
        if (core != nullptr) {
            coreArray.push_back(SerializeCore(executor, *core));
        }
    }
    rankJson["aivCores"] = std::move(coreArray);

    // ---- AIV URMA：channel 虚拟流 + 下发注册元数据 ----
    // 效果任务不在 aivCores 里出现，只按所属 channel 队列落在这里；
    // 两个消费方（runner/checker）用同一个 queueId 作为队列身份，不能各自重新编号。
    json urmaChannelArray = json::array();
    for (const auto& channel : executor.GetUrmaChannels()) {
        urmaChannelArray.push_back(json{
            {"queueId", channel.queueId},
            {"channelHandle", channel.meta.channelHandle},
            {"peerRank", channel.meta.peerRank},
            {"channelIndex", channel.meta.channelIndex},
            {"portNum", channel.meta.portNum},
            {"submittedSeq", channel.submittedSeq},
            // 尚未 BatchCommit 的效果任务数。tasks 里只有已提交组和边界标记，
            // 未提交任务都在 pendingTasks；正常情况下落盘前已空（aiv_dump_tasks 会拒绝非空）。
            {"pendingEffectCount", channel.pendingTasks.size()},
            {"tasks", SerializeTaskArray(executor, channel.tasks)},
        });
    }
    rankJson["urmaChannels"] = std::move(urmaChannelArray);

    // 记录期各 owner 的 output 地址（本 rank 视角，已含偏移），来自 host 预填的输出槽。
    // 完整的注册信息（deviceId/viewSize/peerOffsets）由 proxy 侧持有，快照不再重复落盘。
    json preRegisteredOutputs = json::array();
    const auto& outputAddrs = executor.GetUrmaPeerOutputAddrs();
    for (size_t rank = 0; rank < outputAddrs.size(); ++rank) {
        preRegisteredOutputs.push_back(json{{"rank", rank}, {"outputVirtualAddr", outputAddrs[rank]}});
    }
    rankJson["preRegisteredOutputs"] = std::move(preRegisteredOutputs);
    return rankJson;
}

bool DumpExecutorToJsonFile(const AivKernelExecutor& executor, uint32_t launchIndex)
{
    std::string filePath;
    if (!ResolveExecutorJsonFilePath(executor, launchIndex, filePath)) {
        return false;
    }
    const json content = SerializeExecutor(executor, launchIndex);
    if (!WriteJsonAtomically(content, filePath)) {
        return false;
    }

    // BIN 是加速缓存；写入失败不影响原有 JSON 路径。
    const std::string binaryPath = filePath.substr(0, filePath.size() - 5U) + ".bin";
    (void)WriteSnapshotBinaryAtomically(content, filePath, binaryPath);
    return true;
}
} // namespace AivSim
