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
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fstream>
#include <functional>
#include <gtest/gtest.h>
#include <map>
#include <memory>
#include <nlohmann_json/json.hpp>
#include <queue>
#include <set>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>
#include <vector>

#include "framework/task_graph_generator_v3/aiv_graph_generator_v3/aiv_snapshot_json_loader_v3.h"
#include "framework/task_graph_generator_v3/task_graph_generator_v3.h"
#include "framework/task_graph_generator_v3/task_graph_mem_conflict_v3.h"
#include "framework/task_graph_generator_v3/task_graph_single_task_check_v3.h"
#include "framework/task_graph_generator_v3/aiv_graph_generator_v3/aiv_snapshot_json_loader_v3.h"
#include "aiv_snapshot_binary_format_v3.h"
// sim_common_defs.h and checker-internal sim_common.h both define these global
// types. This test only needs AivCommInfoLayout from sim_common_defs.h.
#define BufferType AivStLayoutBufferType
#define DataSlice AivStLayoutDataSlice
#define INPUT AivStLayoutInput
#define OUTPUT AivStLayoutOutput
#define CCL AivStLayoutCcl
#define SCRATCH AivStLayoutScratch
#define RESERVED AivStLayoutReserved
#include "sim_common_defs.h"
#undef RESERVED
#undef SCRATCH
#undef CCL
#undef OUTPUT
#undef INPUT
#undef DataSlice
#undef BufferType
#include "storage_manager.h"

extern std::map<RankId, std::map<u32, HcclSim::ChannelsPerDie>> g_allRankChannelInfo;

namespace {
using Json = nlohmann::json;
namespace V3 = HcclSim::TaskGraphGeneratorV3;

constexpr uint32_t TASK_MEM_COPY = 0;
constexpr uint32_t TASK_REDUCE = 1;
constexpr uint32_t TASK_SET_FLAG = 2;
constexpr uint32_t TASK_WAIT_FLAG = 3;
constexpr uint32_t TASK_PIPE_BARRIER = 4;
constexpr uint32_t TASK_SYNC_ALL = 5;
constexpr uint32_t TASK_SEND_FLAG = 6;
constexpr uint32_t TASK_RECV_FLAG = 7;
constexpr uint32_t TASK_TRANS_VALUE = static_cast<uint32_t>(V3::AivRuntimeTaskTypeV3::TRANS_VALUE);
constexpr uint32_t TASK_COMMIT_START = static_cast<uint32_t>(V3::AivRuntimeTaskTypeV3::COMMIT_START);
constexpr uint32_t TASK_COMMIT_END = static_cast<uint32_t>(V3::AivRuntimeTaskTypeV3::COMMIT_END);
constexpr uint32_t TASK_DRAIN_START = static_cast<uint32_t>(V3::AivRuntimeTaskTypeV3::DRAIN_START);
constexpr uint32_t TASK_DRAIN_END = static_cast<uint32_t>(V3::AivRuntimeTaskTypeV3::DRAIN_END);
constexpr uint32_t BUFFER_OUTPUT = 1;
constexpr uint32_t BUFFER_INPUT = 0;
constexpr uint32_t BUFFER_CCL = 2;
constexpr uint32_t BUFFER_UB = 3;
constexpr uint32_t BUFFER_AIV_COMM_INFO = 4;
constexpr uint32_t PIPE_MTE2 = 1;
constexpr uint32_t PIPE_MTE3 = 2;
constexpr uint32_t PIPE_ALL = 3;
constexpr uint64_t DEFAULT_BUFFER_SIZE = 1ULL << 20;
constexpr uint64_t AIV_COMM_INFO_SIZE = AivCommInfoLayout::SIZE_BYTES;
constexpr uint64_t AIV_COMM_INFO_FLAG1_OFFSET = AivCommInfoLayout::FLAG1_OFFSET;
constexpr uint64_t AIV_COMM_INFO_SYNC_CELL_BYTES = AivCommInfoLayout::SYNC_CELL_BYTES;

uint64_t AivCommInfoFlagOffset(uint64_t cellIndex)
{
    return AIV_COMM_INFO_FLAG1_OFFSET + cellIndex * AIV_COMM_INFO_SYNC_CELL_BYTES;
}

void EnsureDir(const std::string& path)
{
    if (mkdir(path.c_str(), 0700) != 0 && errno != EEXIST) {
        throw std::runtime_error("failed to create dir: " + path);
    }
}

void RemoveTree(const std::string& path)
{
    DIR* dir = opendir(path.c_str());
    if (dir == nullptr) {
        unlink(path.c_str());
        return;
    }
    while (dirent* entry = readdir(dir)) {
        const std::string name = entry->d_name;
        if (name == "." || name == "..") {
            continue;
        }
        const std::string child = path + "/" + name;
        struct stat st {};
        if (lstat(child.c_str(), &st) != 0) {
            continue;
        }
        if (S_ISDIR(st.st_mode)) {
            RemoveTree(child);
        } else {
            unlink(child.c_str());
        }
    }
    closedir(dir);
    rmdir(path.c_str());
}

class TempAivInstallDir {
public:
    explicit TempAivInstallDir(const std::string& caseName)
    {
        char tmpl[] = "/tmp/checkerl2_aiv_st_XXXXXX";
        char* created = mkdtemp(tmpl);
        if (created == nullptr) {
            throw std::runtime_error("mkdtemp failed");
        }
        root_ = std::string(created) + "_" + caseName;
        if (rename(created, root_.c_str()) != 0) {
            RemoveTree(created);
            throw std::runtime_error("failed to rename temp dir: " + root_);
        }
        dataDir_ = root_ + "/data";
        EnsureDir(dataDir_);

        const char* oldEnv = std::getenv("HCCL_VM_INSTALL_ROOT");
        if (oldEnv != nullptr) {
            hadOldEnv_ = true;
            oldEnv_ = oldEnv;
        }
        if (setenv("HCCL_VM_INSTALL_ROOT", root_.c_str(), 1) != 0) {
            throw std::runtime_error("failed to set HCCL_VM_INSTALL_ROOT");
        }
    }

    ~TempAivInstallDir()
    {
        if (hadOldEnv_) {
            setenv("HCCL_VM_INSTALL_ROOT", oldEnv_.c_str(), 1);
        } else {
            unsetenv("HCCL_VM_INSTALL_ROOT");
        }
        if (!root_.empty()) {
            RemoveTree(root_);
        }
    }

    std::string TaskJsonPath(uint32_t rank, uint64_t launch) const
    {
        return dataDir_ + "/hcclvm_aiv_device" + std::to_string(rank) + "_launch" + std::to_string(launch)
               + "_task.json";
    }

    void ClearData()
    {
        RemoveTree(dataDir_);
        EnsureDir(dataDir_);
    }

private:
    std::string root_;
    std::string dataDir_;
    bool hadOldEnv_{false};
    std::string oldEnv_;
};

TempAivInstallDir& SharedAivInstallDir()
{
    static TempAivInstallDir install("all_cases");
    return install;
}

Json Slice(uint32_t bufferType, uint32_t deviceId, uint64_t offset, uint64_t size)
{
    return Json{
        {"bufferType", bufferType},
        {"deviceId", deviceId},
        {"offset", offset},
        {"virtualAddr", 0x100000ULL * (deviceId + 1ULL) + offset},
        {"size", size}};
}

Json RuntimeTask(
    uint32_t taskType, const std::string& name, uint32_t taskId, uint32_t rank, uint32_t block, uint32_t pipe,
    Json payload)
{
    return Json{{"taskType", taskType},
                {"taskTypeName", name},
                {"taskId", taskId},
                {"rankId", rank},
                {"blockId", block},
                {"curPipe", pipe},
                {"payload", std::move(payload)}};
}

Json MemCopy(
    uint32_t taskId, uint32_t rank, uint32_t block, uint32_t pipe, uint32_t srcRank, uint32_t dstRank, uint32_t srcType,
    uint64_t srcOffset, uint32_t dstType, uint64_t dstOffset, uint64_t size = 64)
{
    return RuntimeTask(
        TASK_MEM_COPY, "MemCopy", taskId, rank, block, pipe,
        Json{{"src", Slice(srcType, srcRank, srcOffset, size)}, {"dst", Slice(dstType, dstRank, dstOffset, size)}});
}

Json Reduce(
    uint32_t taskId, uint32_t rank, uint32_t block, uint32_t pipe, uint32_t srcRank, uint32_t dstRank, uint32_t srcType,
    uint64_t srcOffset, uint32_t dstType, uint64_t dstOffset, uint64_t size = 64, uint32_t dataType = 0,
    uint32_t reduceOp = 0)
{
    return RuntimeTask(
        TASK_REDUCE, "Reduce", taskId, rank, block, pipe,
        Json{
            {"src", Slice(srcType, srcRank, srcOffset, size)},
            {"dst", Slice(dstType, dstRank, dstOffset, size)},
            {"dataType", dataType},
            {"reduceOp", reduceOp}});
}

Json SetFlag(
    uint32_t taskId, uint32_t rank, uint32_t block, uint32_t pipe, uint32_t srcPipe, uint32_t dstPipe, int32_t eventId)
{
    return RuntimeTask(
        TASK_SET_FLAG, "SetFlag", taskId, rank, block, pipe,
        Json{{"srcPipe", srcPipe}, {"dstPipe", dstPipe}, {"eventId", eventId}});
}

Json WaitFlag(
    uint32_t taskId, uint32_t rank, uint32_t block, uint32_t pipe, uint32_t srcPipe, uint32_t dstPipe, int32_t eventId)
{
    return RuntimeTask(
        TASK_WAIT_FLAG, "WaitFlag", taskId, rank, block, pipe,
        Json{{"srcPipe", srcPipe}, {"dstPipe", dstPipe}, {"eventId", eventId}});
}

Json NormalTask(uint32_t taskId, uint32_t rank, uint32_t block, uint32_t pipe)
{
    const uint64_t base = 0x20000ULL + static_cast<uint64_t>(rank) * 0x4000ULL + static_cast<uint64_t>(block) * 0x400ULL
                          + static_cast<uint64_t>(pipe) * 0x80ULL;
    return MemCopy(taskId, rank, block, pipe, rank, rank, BUFFER_UB, base + 0x2000ULL, BUFFER_UB, base, 32);
}

Json PipeBarrier(uint32_t taskId, uint32_t rank, uint32_t block, uint32_t pipe, const std::vector<uint32_t>& members)
{
    return RuntimeTask(
        TASK_PIPE_BARRIER, "PipeBarrier", taskId, rank, block, pipe,
        Json{{"pipeType", PIPE_ALL}, {"barrierGroupTaskIds", members}});
}

Json SyncAll(uint32_t taskId, uint32_t rank, uint32_t block, uint32_t pipe, uint32_t round)
{
    return RuntimeTask(TASK_SYNC_ALL, "SyncAll", taskId, rank, block, pipe, Json{{"syncRound", round}});
}

Json SendFlag(
    uint32_t taskId, uint32_t rank, uint32_t block, uint32_t pipe, uint32_t ownerRank, uint64_t offset, int32_t value)
{
    return RuntimeTask(
        TASK_SEND_FLAG, "SendFlag", taskId, rank, block, pipe,
        Json{
            {"targetRank", ownerRank},
            {"flagBuffer", Slice(BUFFER_AIV_COMM_INFO, ownerRank, offset, sizeof(int32_t))},
            {"flagValue", value}});
}

Json RecvFlag(
    uint32_t taskId, uint32_t rank, uint32_t block, uint32_t pipe, uint32_t ownerRank, uint64_t offset, int32_t value)
{
    return RuntimeTask(
        TASK_RECV_FLAG, "RecvFlag", taskId, rank, block, pipe,
        Json{
            {"targetRank", ownerRank},
            {"flagBuffer", Slice(BUFFER_AIV_COMM_INFO, ownerRank, offset, sizeof(int32_t))},
            {"flagValue", value}});
}

Json WithUrmaQueue(Json task, uint64_t queueId)
{
    task["urmaChannelQueueId"] = queueId;
    return task;
}

// 成对任务的快照形态：pairTaskId 指向对端任务号。
Json UrmaBoundary(
    uint32_t taskType, const std::string& name, uint32_t taskId, uint32_t rank, uint64_t queueId,
    uint32_t pairTaskId = 0)
{
    Json payload{{"channelHandle", 100}};
    if (pairTaskId != 0U) {
        payload["pairTaskId"] = pairTaskId;
    }
    return WithUrmaQueue(RuntimeTask(taskType, name, taskId, rank, 0, 0, std::move(payload)), queueId);
}

Json UrmaTransValue(uint32_t taskId, uint32_t rank, uint64_t queueId, uint64_t notifyOffset, uint64_t value)
{
    return WithUrmaQueue(
        RuntimeTask(
            TASK_TRANS_VALUE, "TransValue", taskId, rank, 0, 0,
            Json{
                {"dst", Slice(BUFFER_AIV_COMM_INFO, rank, notifyOffset, 8)},
                {"value", value},
                {"valueSize", 8},
                {"targetRank", rank}}),
        queueId);
}

Json UrmaRecvFlag(uint32_t taskId, uint32_t rank, uint64_t notifyOffset, int32_t value)
{
    Json task = RecvFlag(taskId, rank, 0, 0, rank, notifyOffset, value);
    task["payload"]["flagBuffer"]["size"] = AivCommInfoLayout::URMA_NOTIFY_BYTES;
    task["payload"]["clearAfter"] = true;
    return task;
}

Json Block(uint32_t blockIdx, std::vector<Json> pipe0, std::vector<Json> pipe1, std::vector<Json> pipe2)
{
    return Json{
        {"blockIdx", blockIdx},
        {"scalarTasks", std::move(pipe0)},
        {"mte2Tasks", std::move(pipe1)},
        {"mte3Tasks", std::move(pipe2)}};
}

Json Snapshot(uint32_t rank, uint32_t rankSize, uint64_t launch, std::vector<Json> blocks)
{
    return Json{
        {"rank", rank},
        {"deviceId", rank},
        {"rankSize", rankSize},
        {"launchIndex", launch},
        {"inBufferSize", DEFAULT_BUFFER_SIZE},
        {"outBufferSize", DEFAULT_BUFFER_SIZE},
        {"cclBufferSize", DEFAULT_BUFFER_SIZE},
        {"aivCommInfoSize", AIV_COMM_INFO_SIZE},
        {"ubBufferSize", DEFAULT_BUFFER_SIZE},
        {"aivCores", std::move(blocks)}};
}

Json UrmaSnapshot(uint32_t rank, uint32_t rankSize, uint64_t launch, bool withDrainEnd = true)
{
    constexpr uint64_t queueId = 1;
    const uint64_t notifyOffset = AIV_COMM_INFO_FLAG1_OFFSET;
    const uint64_t dataOffset = notifyOffset + AivCommInfoLayout::URMA_MAX_RANK_SIZE * sizeof(uint64_t);
    // 模拟 AllGather 零数据通道。地址、地址就绪和数据完成分别提交，只在末尾 Drain。
    Json snapshot = Snapshot(
        rank, rankSize, launch,
        {Block(
            0,
            {UrmaBoundary(TASK_COMMIT_START, "CommitStart", 100, rank, queueId, 200),
             UrmaBoundary(TASK_COMMIT_START, "CommitStart", 101, rank, queueId, 202),
             UrmaRecvFlag(102, rank, notifyOffset, 1),
             UrmaBoundary(TASK_COMMIT_START, "CommitStart", 103, rank, queueId, 204),
             UrmaRecvFlag(104, rank, dataOffset, 2)},
            {}, {})});
    if (withDrainEnd) {
        snapshot["aivCores"][0]["scalarTasks"].push_back(
            UrmaBoundary(TASK_DRAIN_END, "DrainEnd", 105, rank, queueId, 206));
    }
    snapshot["urmaChannels"] = {Json{
        {"queueId", queueId},
        {"channelHandle", 100},
        {"peerRank", rank},
        {"channelIndex", 0},
        {"portNum", 1},
        {"submittedSeq", 3},
        {"pendingEffectCount", 0},
        {"tasks",
         {UrmaBoundary(TASK_COMMIT_END, "CommitEnd", 200, rank, queueId, 100),
          UrmaTransValue(201, rank, queueId, AivCommInfoLayout::URMA_OUTPUT_ADDR_SLOT_OFFSET, 0x200000),
          UrmaBoundary(TASK_COMMIT_END, "CommitEnd", 202, rank, queueId, 101),
          UrmaTransValue(203, rank, queueId, notifyOffset, 1),
          UrmaBoundary(TASK_COMMIT_END, "CommitEnd", 204, rank, queueId, 103),
          UrmaTransValue(205, rank, queueId, dataOffset, 2),
          UrmaBoundary(TASK_DRAIN_START, "DrainStart", 206, rank, queueId, 105)}}}};
    return snapshot;
}

std::string SnapshotBinaryPath(const std::string& jsonPath)
{
    return jsonPath.substr(0, jsonPath.size() - 5U) + ".bin";
}

void WriteBinaryBytes(const std::string& jsonPath, const std::vector<uint8_t>& serialized)
{
    const std::string binaryPath = SnapshotBinaryPath(jsonPath);
    std::ofstream binaryOfs(binaryPath, std::ios::binary | std::ios::trunc);
    if (!binaryOfs.is_open()) {
        throw std::runtime_error("failed to open " + binaryPath);
    }
    binaryOfs.write(reinterpret_cast<const char*>(serialized.data()), static_cast<std::streamsize>(serialized.size()));
}

void WriteJson(const std::string& path, const Json& json, bool writeBinary = true)
{
    std::ofstream ofs(path);
    if (!ofs.is_open()) {
        throw std::runtime_error("failed to open " + path);
    }
    ofs << json.dump(2);
    ofs.close();
    if (!writeBinary) {
        return;
    }

    uint64_t sourceJsonSize = 0;
    uint64_t sourceJsonMtimeNs = 0;
    if (!AivSnapshotBinaryV3::GetJsonSourceSignature(path, sourceJsonSize, sourceJsonMtimeNs)) {
        throw std::runtime_error("failed to stat " + path);
    }
    std::vector<uint8_t> serialized;
    if (!AivSnapshotBinaryV3::Encode(json, serialized, sourceJsonSize, sourceJsonMtimeNs)) {
        // 无效快照保留 JSON-only，继续由 SAX 执行原有负向校验。
        return;
    }
    WriteBinaryBytes(path, serialized);
}

Json BinaryEquivalenceSnapshot()
{
    constexpr uint32_t rank = 3;
    constexpr uint32_t block = 9;
    constexpr uint64_t channelHandle = 555;
    auto makeTask = [=](V3::AivRuntimeTaskTypeV3 type, uint32_t taskId, uint32_t pipe, Json payload) {
        Json task = RuntimeTask(
            static_cast<uint32_t>(type), "BinaryEquivalence", taskId, rank, block, pipe, std::move(payload));
        task["deviceId"] = rank;
        task["commId"] = 0x100000ULL + taskId;
        return task;
    };

    Json memCopy = makeTask(
        V3::AivRuntimeTaskTypeV3::MEM_COPY, 1, 0,
        Json{{"src", Slice(BUFFER_INPUT, 1, 0x101, 64)}, {"dst", Slice(BUFFER_OUTPUT, 2, 0x202, 128)}});
    Json reduce = makeTask(
        V3::AivRuntimeTaskTypeV3::REDUCE, 2, 1,
        Json{
            {"src", Slice(BUFFER_CCL, 3, 0x303, 96)},
            {"dst", Slice(BUFFER_OUTPUT, 4, 0x404, 192)},
            {"dataType", 7},
            {"reduceOp", 3}});
    reduce["urmaChannelQueueId"] = 0x777ULL;
    Json compute = makeTask(
        V3::AivRuntimeTaskTypeV3::COMPUTE, 3, 0,
        Json{
            {"src0", Slice(BUFFER_INPUT, 5, 0x505, 32)},
            {"src1", Slice(BUFFER_CCL, 6, 0x606, 48)},
            {"dst", Slice(BUFFER_UB, 7, 0x707, 64)},
            {"dataType", 11},
            {"reduceOp", 4}});
    Json setFlag
        = makeTask(V3::AivRuntimeTaskTypeV3::SET_FLAG, 4, 0, Json{{"srcPipe", 2}, {"dstPipe", 3}, {"eventId", -7}});
    Json waitFlagWithDefaults = makeTask(V3::AivRuntimeTaskTypeV3::WAIT_FLAG, 5, 0, Json::object());
    Json barrier = makeTask(
        V3::AivRuntimeTaskTypeV3::PIPE_BARRIER, 6, 0,
        Json{{"pipeType", 3}, {"barrierGroupTaskIds", {1, 2, 0xFFFFFFFFULL, 8}}});
    Json syncAll = makeTask(V3::AivRuntimeTaskTypeV3::SYNC_ALL, 7, 0, Json{{"syncRound", 0xF1234567U}});
    Json sendFlag = makeTask(
        V3::AivRuntimeTaskTypeV3::SEND_FLAG, 8, 0,
        Json{{"targetRank", 12}, {"flagBuffer", Slice(BUFFER_AIV_COMM_INFO, 8, 0x808, 4)}, {"flagValue", -1234567}});
    Json recvFlag = makeTask(
        V3::AivRuntimeTaskTypeV3::RECV_FLAG, 9, 0,
        Json{
            {"targetRank", 13},
            {"flagBuffer", Slice(BUFFER_AIV_COMM_INFO, 9, 0x909, 8)},
            {"flagValue", 0x71234567},
            {"clearAfter", true}});
    Json commitStart = makeTask(
        V3::AivRuntimeTaskTypeV3::COMMIT_START, 10, 0, Json{{"channelHandle", channelHandle}, {"pairTaskId", 20}});
    Json drainEnd = makeTask(
        V3::AivRuntimeTaskTypeV3::DRAIN_END, 11, 0, Json{{"channelHandle", channelHandle}, {"pairTaskId", 21}});
    Json transValue = makeTask(
        V3::AivRuntimeTaskTypeV3::TRANS_VALUE, 12, 0,
        Json{
            {"dst", Slice(BUFFER_AIV_COMM_INFO, 10, 0xA0A, 8)},
            {"value", 0xFEDCBA9876543210ULL},
            {"valueSize", 8},
            {"channelHandle", channelHandle},
            {"pairTaskId", 22}});
    Json commitEnd = makeTask(
        V3::AivRuntimeTaskTypeV3::COMMIT_END, 20, 0, Json{{"channelHandle", channelHandle}, {"pairTaskId", 10}});
    Json drainStart = makeTask(
        V3::AivRuntimeTaskTypeV3::DRAIN_START, 21, 0, Json{{"channelHandle", channelHandle}, {"pairTaskId", 11}});

    Json snapshot = Snapshot(
        rank, 16, 0x123456789ULL,
        {Block(
            block,
            {memCopy, compute, setFlag, waitFlagWithDefaults, barrier, syncAll, sendFlag, recvFlag, commitStart,
             drainEnd},
            {reduce}, {})});
    snapshot["commId"] = 0xABCDEF0123456789ULL;
    snapshot["urmaChannels"] = {Json{
        {"queueId", 0x123456789ABCDEF0ULL},
        {"channelHandle", channelHandle},
        {"peerRank", 14},
        {"channelIndex", 0xF1234567U},
        {"portNum", 9},
        {"submittedSeq", 0x8877665544332211ULL},
        {"tasks", {transValue, commitEnd, drainStart}}}};
    return snapshot;
}

void ExpectSliceEquals(const V3::AivDataSliceV3& lhs, const V3::AivDataSliceV3& rhs, const std::string& field)
{
    SCOPED_TRACE(field);
    EXPECT_EQ(static_cast<uint32_t>(lhs.type), static_cast<uint32_t>(rhs.type));
    EXPECT_EQ(lhs.deviceId, rhs.deviceId);
    EXPECT_EQ(lhs.offset, rhs.offset);
    EXPECT_EQ(lhs.virtualAddr, rhs.virtualAddr);
    EXPECT_EQ(lhs.size, rhs.size);
}

void ExpectTaskEquals(const V3::AivRuntimeTaskV3& lhs, const V3::AivRuntimeTaskV3& rhs)
{
    SCOPED_TRACE(::testing::Message() << "taskId=" << lhs.taskId);
    EXPECT_EQ(static_cast<uint32_t>(lhs.taskType), static_cast<uint32_t>(rhs.taskType));
    EXPECT_EQ(lhs.taskId, rhs.taskId);
    EXPECT_EQ(lhs.rankId, rhs.rankId);
    EXPECT_EQ(lhs.blockId, rhs.blockId);
    EXPECT_EQ(lhs.curPipe, rhs.curPipe);
    EXPECT_EQ(lhs.deviceId, rhs.deviceId);
    EXPECT_EQ(lhs.commId, rhs.commId);
    ExpectSliceEquals(lhs.src, rhs.src, "src");
    ExpectSliceEquals(lhs.src1, rhs.src1, "src1");
    ExpectSliceEquals(lhs.dst, rhs.dst, "dst");
    EXPECT_EQ(lhs.dataType, rhs.dataType);
    EXPECT_EQ(lhs.reduceOp, rhs.reduceOp);
    EXPECT_EQ(lhs.srcPipe, rhs.srcPipe);
    EXPECT_EQ(lhs.dstPipe, rhs.dstPipe);
    EXPECT_EQ(lhs.eventId, rhs.eventId);
    EXPECT_EQ(lhs.pipeType, rhs.pipeType);
    EXPECT_EQ(lhs.barrierGroupTaskIds, rhs.barrierGroupTaskIds);
    EXPECT_EQ(lhs.syncRound, rhs.syncRound);
    EXPECT_EQ(lhs.targetRank, rhs.targetRank);
    ExpectSliceEquals(lhs.flagBuffer, rhs.flagBuffer, "flagBuffer");
    EXPECT_EQ(lhs.flagValue, rhs.flagValue);
    EXPECT_EQ(lhs.clearAfter, rhs.clearAfter);
    EXPECT_EQ(lhs.urmaChannelQueueId, rhs.urmaChannelQueueId);
    ExpectSliceEquals(lhs.urmaDst, rhs.urmaDst, "urmaDst");
    EXPECT_EQ(lhs.urmaValue, rhs.urmaValue);
    EXPECT_EQ(lhs.urmaValueSize, rhs.urmaValueSize);
    EXPECT_EQ(lhs.channelHandle, rhs.channelHandle);
    EXPECT_EQ(lhs.pairTaskId, rhs.pairTaskId);
}

void ExpectTaskVectorEquals(const std::vector<V3::AivRuntimeTaskV3>& lhs, const std::vector<V3::AivRuntimeTaskV3>& rhs)
{
    ASSERT_EQ(lhs.size(), rhs.size());
    for (size_t index = 0; index < lhs.size(); ++index) {
        ExpectTaskEquals(lhs[index], rhs[index]);
    }
}

void ExpectSnapshotEquals(const V3::AivRuntimeTaskSnapshotV3& lhs, const V3::AivRuntimeTaskSnapshotV3& rhs)
{
    EXPECT_EQ(lhs.rankId, rhs.rankId);
    EXPECT_EQ(lhs.deviceId, rhs.deviceId);
    EXPECT_EQ(lhs.commId, rhs.commId);
    EXPECT_EQ(lhs.launchIndex, rhs.launchIndex);
    EXPECT_EQ(lhs.rankSize, rhs.rankSize);
    EXPECT_EQ(lhs.inBufferSize, rhs.inBufferSize);
    EXPECT_EQ(lhs.outBufferSize, rhs.outBufferSize);
    EXPECT_EQ(lhs.cclBufferSize, rhs.cclBufferSize);
    EXPECT_EQ(lhs.aivCommInfoSize, rhs.aivCommInfoSize);
    EXPECT_EQ(lhs.ubBufferSize, rhs.ubBufferSize);
    ASSERT_EQ(lhs.blocks.size(), rhs.blocks.size());
    ASSERT_EQ(lhs.urmaChannels.size(), rhs.urmaChannels.size());
    for (size_t index = 0; index < lhs.blocks.size(); ++index) {
        SCOPED_TRACE(::testing::Message() << "blockIndex=" << index);
        const auto& lhsBlock = lhs.blocks[index];
        const auto& rhsBlock = rhs.blocks[index];
        EXPECT_EQ(lhsBlock.blockIdx, rhsBlock.blockIdx);
        ExpectTaskVectorEquals(lhsBlock.scalarTasks, rhsBlock.scalarTasks);
        ExpectTaskVectorEquals(lhsBlock.mte2Tasks, rhsBlock.mte2Tasks);
        ExpectTaskVectorEquals(lhsBlock.mte3Tasks, rhsBlock.mte3Tasks);
    }
    for (size_t index = 0; index < lhs.urmaChannels.size(); ++index) {
        SCOPED_TRACE(::testing::Message() << "channelIndex=" << index);
        const auto& lhsChannel = lhs.urmaChannels[index];
        const auto& rhsChannel = rhs.urmaChannels[index];
        EXPECT_EQ(lhsChannel.queueId, rhsChannel.queueId);
        EXPECT_EQ(lhsChannel.channelHandle, rhsChannel.channelHandle);
        EXPECT_EQ(lhsChannel.peerRank, rhsChannel.peerRank);
        EXPECT_EQ(lhsChannel.channelIndex, rhsChannel.channelIndex);
        EXPECT_EQ(lhsChannel.portNum, rhsChannel.portNum);
        EXPECT_EQ(lhsChannel.submittedSeq, rhsChannel.submittedSeq);
        ExpectTaskVectorEquals(lhsChannel.tasks, rhsChannel.tasks);
    }
}

Json NormalSnapshot(uint32_t rank, uint32_t rankSize, uint64_t launch, uint32_t blockCount = 1)
{
    std::vector<Json> blocks;
    for (uint32_t block = 0; block < blockCount; ++block) {
        const uint32_t base = 1000U + block * 10U;
        blocks.push_back(Block(
            block, {NormalTask(base + 0U, rank, block, 0)}, {NormalTask(base + 1U, rank, block, 1)},
            {NormalTask(base + 2U, rank, block, 2)}));
    }
    return Snapshot(rank, rankSize, launch, std::move(blocks));
}

Json PipeBarrierSnapshot(uint32_t rank, uint32_t rankSize, uint64_t launch, uint32_t rounds = 1)
{
    std::vector<Json> pipe0;
    std::vector<Json> pipe1;
    std::vector<Json> pipe2;
    for (uint32_t round = 0; round < rounds; ++round) {
        const uint32_t base = 100U + round * 100U;
        pipe0.push_back(PipeBarrier(base + 0U, rank, 0, 0, {base + 1U, base + 2U}));
        pipe1.push_back(PipeBarrier(base + 1U, rank, 0, 1, {base + 0U, base + 2U}));
        pipe2.push_back(PipeBarrier(base + 2U, rank, 0, 2, {base + 0U, base + 1U}));
    }
    return Snapshot(rank, rankSize, launch, {Block(0, std::move(pipe0), std::move(pipe1), std::move(pipe2))});
}

Json PipeBarrierMissingMemberSnapshot(uint32_t rank, uint32_t rankSize, uint64_t launch)
{
    std::vector<Json> pipe0{PipeBarrier(100, rank, 0, 0, {101})};
    std::vector<Json> pipe1{PipeBarrier(101, rank, 0, 1, {100})};
    std::vector<Json> pipe2{NormalTask(102, rank, 0, 2)};
    return Snapshot(rank, rankSize, launch, {Block(0, std::move(pipe0), std::move(pipe1), std::move(pipe2))});
}

Json SyncAllSnapshot(uint32_t rank, uint32_t rankSize, uint64_t launch, uint32_t rounds = 1)
{
    std::vector<Json> blocks;
    for (uint32_t block = 0; block < 2; ++block) {
        std::vector<Json> pipe0;
        std::vector<Json> pipe1;
        std::vector<Json> pipe2;
        for (uint32_t round = 0; round < rounds; ++round) {
            const uint32_t base = 200U + round * 100U + block * 10U;
            pipe0.push_back(SyncAll(base + 0U, rank, block, 0, round));
            pipe1.push_back(SyncAll(base + 1U, rank, block, 1, round));
            pipe2.push_back(SyncAll(base + 2U, rank, block, 2, round));
        }
        blocks.push_back(Block(block, std::move(pipe0), std::move(pipe1), std::move(pipe2)));
    }
    return Snapshot(rank, rankSize, launch, std::move(blocks));
}

Json SyncAllMissingMemberSnapshot(uint32_t rank, uint32_t rankSize, uint64_t launch)
{
    std::vector<Json> blocks;
    blocks.push_back(
        Block(0, {SyncAll(200, rank, 0, 0, 0)}, {SyncAll(201, rank, 0, 1, 0)}, {NormalTask(202, rank, 0, 2)}));
    blocks.push_back(
        Block(1, {SyncAll(210, rank, 1, 0, 0)}, {SyncAll(211, rank, 1, 1, 0)}, {SyncAll(212, rank, 1, 2, 0)}));
    return Snapshot(rank, rankSize, launch, std::move(blocks));
}

Json CombinationSnapshot(uint32_t rank, uint32_t rankSize, uint64_t launch)
{
    std::vector<Json> blocks;
    blocks.push_back(Block(
        0, {PipeBarrier(100, rank, 0, 0, {101, 102}), SyncAll(200, rank, 0, 0, 0), NormalTask(300, rank, 0, 0)},
        {PipeBarrier(101, rank, 0, 1, {100, 102}), SyncAll(201, rank, 0, 1, 0), NormalTask(301, rank, 0, 1)},
        {PipeBarrier(102, rank, 0, 2, {100, 101}), SyncAll(202, rank, 0, 2, 0), NormalTask(302, rank, 0, 2)}));
    blocks.push_back(Block(
        1, {SyncAll(210, rank, 1, 0, 0), NormalTask(310, rank, 1, 0)},
        {SyncAll(211, rank, 1, 1, 0), NormalTask(311, rank, 1, 1)},
        {SyncAll(212, rank, 1, 2, 0), NormalTask(312, rank, 1, 2)}));
    return Snapshot(rank, rankSize, launch, std::move(blocks));
}

enum class UbMode {
    NORMAL,
    PARALLEL_CONFLICT,
    PARALLEL_NO_CONFLICT,
    ORDERED_OVERLAP,
};

Json UbSnapshot(uint32_t rank, uint32_t rankSize, uint64_t launch, UbMode mode)
{
    if (mode == UbMode::PARALLEL_CONFLICT) {
        return Snapshot(
            rank, rankSize, launch,
            {Block(
                0, {NormalTask(10, rank, 0, 0)},
                {MemCopy(20, rank, 0, 1, rank, rank, BUFFER_UB, 0x4000, BUFFER_UB, 0x1000)},
                {MemCopy(21, rank, 0, 2, rank, rank, BUFFER_UB, 0x5000, BUFFER_UB, 0x1000)})});
    }
    if (mode == UbMode::PARALLEL_NO_CONFLICT) {
        return Snapshot(
            rank, rankSize, launch,
            {Block(
                0, {NormalTask(10, rank, 0, 0)},
                {MemCopy(20, rank, 0, 1, rank, rank, BUFFER_UB, 0x4000, BUFFER_UB, 0x1000)},
                {MemCopy(21, rank, 0, 2, rank, rank, BUFFER_UB, 0x5000, BUFFER_UB, 0x1080)})});
    }
    if (mode == UbMode::ORDERED_OVERLAP) {
        return Snapshot(
            rank, rankSize, launch,
            {Block(
                0, {NormalTask(10, rank, 0, 0)},
                {MemCopy(20, rank, 0, 1, rank, rank, BUFFER_UB, 0x4000, BUFFER_UB, 0x1000),
                 MemCopy(21, rank, 0, 1, rank, rank, BUFFER_UB, 0x5000, BUFFER_UB, 0x1000)},
                {NormalTask(12, rank, 0, 2)})});
    }
    return NormalSnapshot(rank, rankSize, launch);
}

enum class CclMode {
    NORMAL,
    WRITER_LOW,
    WRITER_SAME_RANGE,
    WRITER_DISJOINT,
};

Json CclSnapshot(uint32_t rank, uint32_t rankSize, uint64_t launch, CclMode mode)
{
    if (mode == CclMode::WRITER_LOW) {
        return Snapshot(
            rank, rankSize, launch,
            {Block(
                0, {NormalTask(10, rank, 0, 0)},
                {MemCopy(20, rank, 0, 1, rank, 0, BUFFER_UB, 0x4000, BUFFER_CCL, 0x1000)},
                {NormalTask(12, rank, 0, 2)})});
    }
    if (mode == CclMode::WRITER_SAME_RANGE) {
        return Snapshot(
            rank, rankSize, launch,
            {Block(
                0, {NormalTask(10, rank, 0, 0)},
                {MemCopy(20, rank, 0, 1, rank, 0, BUFFER_UB, 0x5000, BUFFER_CCL, 0x1000)},
                {NormalTask(12, rank, 0, 2)})});
    }
    if (mode == CclMode::WRITER_DISJOINT) {
        return Snapshot(
            rank, rankSize, launch,
            {Block(
                0, {NormalTask(10, rank, 0, 0)},
                {MemCopy(20, rank, 0, 1, rank, 0, BUFFER_UB, 0x5000, BUFFER_CCL, 0x1080)},
                {NormalTask(12, rank, 0, 2)})});
    }
    return NormalSnapshot(rank, rankSize, launch);
}

Json SendRecvSnapshot(uint32_t rank, uint32_t rankSize, uint64_t launch)
{
    if (rank == 0) {
        return Snapshot(
            rank, rankSize, launch,
            {Block(
                0,
                {SendFlag(50, rank, 0, 0, 1, AivCommInfoFlagOffset(1), 1),
                 SendFlag(51, rank, 0, 0, 2, AivCommInfoFlagOffset(2), 1),
                 SendFlag(52, rank, 0, 0, 3, AivCommInfoFlagOffset(3), 1)},
                {NormalTask(11, rank, 0, 1)}, {NormalTask(12, rank, 0, 2)})});
    }
    return Snapshot(
        rank, rankSize, launch,
        {Block(
            0, {RecvFlag(50 + rank, rank, 0, 0, rank, AivCommInfoFlagOffset(rank), 1)}, {NormalTask(11, rank, 0, 1)},
            {NormalTask(12, rank, 0, 2)})});
}

Json SendRecvSnapshotWithUnalignedFlagVirtualAddr(uint32_t rank, uint32_t rankSize, uint64_t launch)
{
    Json snapshot = SendRecvSnapshot(rank, rankSize, launch);
    for (Json& block : snapshot["aivCores"]) {
        for (const char* pipeName : {"scalarTasks", "mte2Tasks", "mte3Tasks"}) {
            for (Json& task : block[pipeName]) {
                Json& payload = task["payload"];
                if (payload.contains("flagBuffer")) {
                    Json& flagBuffer = payload["flagBuffer"];
                    flagBuffer["virtualAddr"] = 0x1000001ULL + flagBuffer["offset"].get<uint64_t>();
                }
            }
        }
    }
    return snapshot;
}

Json CpGm2GMSnapshot(
    uint32_t rank, uint32_t rankSize, uint64_t launch, uint32_t iterationCount, bool reduceOut, bool flagMem = false,
    bool externalGap = false)
{
    std::vector<Json> mte2;
    std::vector<Json> mte3;
    const uint64_t sliceSize = 64;
    const uint32_t extSrcType = flagMem ? BUFFER_AIV_COMM_INFO : BUFFER_INPUT;
    const uint32_t extDstType = flagMem ? BUFFER_AIV_COMM_INFO : BUFFER_OUTPUT;
    const uint64_t externalOffsetBase = flagMem ? AIV_COMM_INFO_FLAG1_OFFSET : 0;
    for (uint32_t index = 0; index < iterationCount; ++index) {
        const uint32_t base = 100 + index * 6;
        const uint64_t offset
            = externalOffsetBase + static_cast<uint64_t>(index) * (sliceSize + (externalGap ? sliceSize : 0));
        mte2.push_back(MemCopy(base + 0, rank, 0, PIPE_MTE2, rank, rank, extSrcType, offset, BUFFER_UB, 0, sliceSize));
        mte2.push_back(SetFlag(base + 1, rank, 0, PIPE_MTE2, PIPE_MTE2, PIPE_MTE3, 0));
        mte2.push_back(WaitFlag(base + 5, rank, 0, PIPE_MTE2, PIPE_MTE3, PIPE_MTE2, 1));

        mte3.push_back(WaitFlag(base + 2, rank, 0, PIPE_MTE3, PIPE_MTE2, PIPE_MTE3, 0));
        if (reduceOut) {
            mte3.push_back(
                Reduce(base + 3, rank, 0, PIPE_MTE3, rank, rank, BUFFER_UB, 0, extDstType, offset, sliceSize));
        } else {
            mte3.push_back(
                MemCopy(base + 3, rank, 0, PIPE_MTE3, rank, rank, BUFFER_UB, 0, extDstType, offset, sliceSize));
        }
        mte3.push_back(SetFlag(base + 4, rank, 0, PIPE_MTE3, PIPE_MTE3, PIPE_MTE2, 1));
    }
    return Snapshot(rank, rankSize, launch, {Block(0, {}, std::move(mte2), std::move(mte3))});
}

Json CpGm2GMCrossDeviceSnapshot(uint32_t rank, uint32_t rankSize, uint64_t launch)
{
    Json snapshot = CpGm2GMSnapshot(rank, rankSize, launch, 2, false);
    Json& mte2Copy = snapshot["aivCores"][0]["mte2Tasks"][3]["payload"]["src"];
    Json& mte3Copy = snapshot["aivCores"][0]["mte3Tasks"][4]["payload"]["dst"];

    // Device virtual address spaces can overlap. Keep the address unchanged while
    // changing ownership to prove CpGM merging keys memory by device as well.
    mte2Copy["deviceId"] = rank + 100U;
    mte3Copy["deviceId"] = rank + 100U;
    return snapshot;
}

Json CpGm2GMVirtualAddrGapSnapshot(uint32_t rank, uint32_t rankSize, uint64_t launch)
{
    Json snapshot = CpGm2GMSnapshot(rank, rankSize, launch, 2, false);
    Json& mte2Copy = snapshot["aivCores"][0]["mte2Tasks"][3]["payload"]["src"];
    Json& mte3Copy = snapshot["aivCores"][0]["mte3Tasks"][4]["payload"]["dst"];

    // The logical ranges are adjacent, but they do not form one physical
    // virtual-address interval and therefore cannot become one batch copy.
    mte2Copy["virtualAddr"] = mte2Copy["virtualAddr"].get<uint64_t>() + 0x1000ULL;
    mte3Copy["virtualAddr"] = mte3Copy["virtualAddr"].get<uint64_t>() + 0x1000ULL;
    return snapshot;
}

Json CpGm2GMPipeBoundarySnapshot(uint32_t rank, uint32_t rankSize, uint64_t launch)
{
    std::vector<Json> mte2{NormalTask(90, rank, 0, PIPE_MTE2)};
    std::vector<Json> mte3{NormalTask(91, rank, 0, PIPE_MTE3)};
    const uint64_t sliceSize = 64;
    for (uint32_t index = 0; index < 2; ++index) {
        const uint32_t base = 100 + index * 6;
        const uint64_t offset = static_cast<uint64_t>(index) * sliceSize;
        mte2.push_back(
            MemCopy(base + 0, rank, 0, PIPE_MTE2, rank, rank, BUFFER_INPUT, offset, BUFFER_UB, 0, sliceSize));
        mte2.push_back(SetFlag(base + 1, rank, 0, PIPE_MTE2, PIPE_MTE2, PIPE_MTE3, 0));
        mte2.push_back(WaitFlag(base + 5, rank, 0, PIPE_MTE2, PIPE_MTE3, PIPE_MTE2, 1));

        mte3.push_back(WaitFlag(base + 2, rank, 0, PIPE_MTE3, PIPE_MTE2, PIPE_MTE3, 0));
        mte3.push_back(
            MemCopy(base + 3, rank, 0, PIPE_MTE3, rank, rank, BUFFER_UB, 0, BUFFER_OUTPUT, offset, sliceSize));
        mte3.push_back(SetFlag(base + 4, rank, 0, PIPE_MTE3, PIPE_MTE3, PIPE_MTE2, 1));
    }
    mte2.push_back(NormalTask(1000, rank, 0, PIPE_MTE2));
    mte3.push_back(NormalTask(1001, rank, 0, PIPE_MTE3));
    return Snapshot(rank, rankSize, launch, {Block(0, {}, std::move(mte2), std::move(mte3))});
}

struct CaseConfig {
    std::string name;
    uint32_t rankSize{2};
    std::vector<uint64_t> launches{0};
    std::function<Json(uint32_t, uint64_t)> snapshotFactory;
    std::set<std::pair<uint32_t, uint64_t>> missingSnapshots;
    bool jsonOnly{false};
};

struct RunResult {
    HcclResult genRet{HCCL_SUCCESS};
    std::unique_ptr<V3::TaskGraphGeneratorV3> graph;
    HcclResult memRet{HCCL_SUCCESS};
    V3::MemConflictCheckStats memStats;
};

RunResult RunAivCase(const CaseConfig& config, bool runMemConflict = false)
{
    HcclSim::StorageManager::GetInstance().Reset();
    auto* install = &SharedAivInstallDir();
    install->ClearData();
    for (uint32_t rank = 0; rank < config.rankSize; ++rank) {
        for (uint64_t launch : config.launches) {
            if (config.missingSnapshots.count({rank, launch}) != 0) {
                continue;
            }
            WriteJson(install->TaskJsonPath(rank, launch), config.snapshotFactory(rank, launch), !config.jsonOnly);
        }
    }

    std::vector<std::unique_ptr<V3::TaskNode>> nodes;
    V3::AllRankNodeQueues queues;
    for (uint32_t rank = 0; rank < config.rankSize; ++rank) {
        auto& rankQueues = queues[rank];
        rankQueues.resize(1);
        for (uint64_t launch : config.launches) {
            auto node = std::make_unique<V3::TaskAivGraph>(rank, launch, 0);
            V3::TaskPosition pos;
            pos.rankId = rank;
            pos.streamId = 0;
            pos.launchIdx = launch;
            node->SetPosition(pos);
            const V3::NodeId nodeId = static_cast<V3::NodeId>(nodes.size());
            node->SetNodeId(nodeId);
            rankQueues[0].push_back(nodeId);
            nodes.push_back(std::move(node));
        }
    }

    RunResult result;
    const HcclResult queueRet = V3::CheckSlaveTaskQueue(nodes, queues);
    if (queueRet != HCCL_SUCCESS) {
        result.genRet = queueRet;
        HcclSim::StorageManager::GetInstance().Reset();
        return result;
    }

    result.graph = std::make_unique<V3::TaskGraphGeneratorV3>();
    result.genRet = result.graph->GenGraph(std::move(nodes), std::move(queues));
    if (result.genRet == HCCL_SUCCESS && runMemConflict) {
        result.memRet = V3::CheckDataMoveTaskMemConflict(result.graph->GetMainStartNode(), nullptr, &result.memStats);
    }
    HcclSim::StorageManager::GetInstance().Reset();
    return result;
}

size_t CountNodes(const V3::TaskGraphGeneratorV3& graph, V3::TaskType type)
{
    size_t count = 0;
    for (const auto& node : graph.GetNodes()) {
        if (node != nullptr && node->GetType() == type) {
            ++count;
        }
    }
    return count;
}

size_t CountMergedPipeBarrier(const V3::TaskGraphGeneratorV3& graph)
{
    size_t count = 0;
    for (const auto& node : graph.GetNodes()) {
        if (node == nullptr || node->GetType() != V3::TaskType::AIV_PIPE_BARRIER) {
            continue;
        }
        const auto* barrier = dynamic_cast<const V3::TaskAivPipeBarrier*>(node.get());
        if (barrier != nullptr && barrier->GetInfo().merged) {
            EXPECT_EQ(barrier->GetInfo().memberPipes.size(), 3U);
            ++count;
        }
    }
    return count;
}

size_t CountMergedSyncAll(const V3::TaskGraphGeneratorV3& graph, size_t expectedMembers)
{
    size_t count = 0;
    for (const auto& node : graph.GetNodes()) {
        if (node == nullptr || node->GetType() != V3::TaskType::AIV_SYNC_ALL) {
            continue;
        }
        const auto* syncAll = dynamic_cast<const V3::TaskAivSyncAll*>(node.get());
        if (syncAll != nullptr && syncAll->GetInfo().merged) {
            EXPECT_EQ(syncAll->GetInfo().memberNodeIds.size(), expectedMembers);
            ++count;
        }
    }
    return count;
}

size_t CountDirectEdges(const V3::TaskGraphGeneratorV3& graph, V3::TaskType parentType, V3::TaskType childType)
{
    size_t count = 0;
    for (const auto& node : graph.GetNodes()) {
        if (node == nullptr || node->GetType() != parentType) {
            continue;
        }
        for (const V3::TaskNode* child : node->GetChildren()) {
            if (child != nullptr && child->GetType() == childType) {
                ++count;
            }
        }
    }
    return count;
}

std::vector<const V3::TaskNode*> CollectNodesByType(const V3::TaskGraphGeneratorV3& graph, V3::TaskType type)
{
    std::vector<const V3::TaskNode*> result;
    for (const auto& node : graph.GetNodes()) {
        if (node != nullptr && node->GetType() == type) {
            result.push_back(node.get());
        }
    }
    return result;
}

const V3::TaskNode*
FindNodeByTaskId(const V3::TaskGraphGeneratorV3& graph, uint32_t rank, uint32_t pipe, uint32_t taskId)
{
    for (const auto& node : graph.GetNodes()) {
        if (node == nullptr) {
            continue;
        }
        const V3::TaskPosition& position = node->GetPosition();
        if (position.rankId == rank && position.launchIdx == 0 && position.blockId == 0 && position.pipe == pipe
            && position.taskId == taskId) {
            return node.get();
        }
    }
    return nullptr;
}

size_t CountLinkedNodesByTypeAndPipe(
    const std::vector<V3::TaskNode*>& nodes, V3::TaskType type, uint32_t pipe, uint32_t minTaskId)
{
    size_t count = 0;
    for (const V3::TaskNode* node : nodes) {
        if (node == nullptr) {
            continue;
        }
        const V3::TaskPosition& position = node->GetPosition();
        if (node->GetType() == type && position.pipe == pipe && position.taskId > minTaskId) {
            ++count;
        }
    }
    return count;
}

class AivStTest : public testing::Test {
protected:
    void SetUp() override
    {
        HcclSim::StorageManager::GetInstance().Reset();
        g_allRankChannelInfo.clear();
    }

    void TearDown() override
    {
        HcclSim::StorageManager::GetInstance().Reset();
        g_allRankChannelInfo.clear();
    }
};
} // namespace

TEST_F(AivStTest, AIV_ST_2P_000_JsonFallbackPositive)
{
    RunResult result = RunAivCase(
        {"AIV_ST_2P_000",
         2,
         {0},
         [](uint32_t rank, uint64_t launch) {
             return NormalSnapshot(rank, 2, launch);
         },
         {},
         true});
    ASSERT_EQ(result.genRet, HCCL_SUCCESS);
}

TEST_F(AivStTest, AIV_ST_BinaryFullFieldEquivalence)
{
    auto& install = SharedAivInstallDir();
    install.ClearData();
    const std::string jsonPath = install.TaskJsonPath(3, 0x123456789ULL);
    const Json content = BinaryEquivalenceSnapshot();
    WriteJson(jsonPath, content, false);

    V3::AivSnapshotJsonLoaderV3 loader;
    V3::AivRuntimeTaskSnapshotV3 jsonSnapshot;
    V3::AivRuntimeTaskSnapshotV3 binarySnapshot;
    std::string error;
    ASSERT_EQ(loader.LoadByDeviceAndLaunch(3, 0x123456789ULL, jsonSnapshot, error), HCCL_SUCCESS) << error;

    WriteJson(jsonPath, content);
    error.clear();
    ASSERT_EQ(loader.LoadByDeviceAndLaunch(3, 0x123456789ULL, binarySnapshot, error), HCCL_SUCCESS) << error;
    ExpectSnapshotEquals(jsonSnapshot, binarySnapshot);
    EXPECT_EQ(jsonSnapshot.filePath, jsonPath);
    EXPECT_EQ(binarySnapshot.filePath, jsonPath.substr(0, jsonPath.size() - 5U) + ".bin");
}

TEST_F(AivStTest, AIV_ST_BinaryCorruptionDoesNotReadJson)
{
    auto& install = SharedAivInstallDir();
    install.ClearData();
    const std::string jsonPath = install.TaskJsonPath(0, 0);
    const Json content = PipeBarrierSnapshot(0, 2, 0, 1);
    WriteJson(jsonPath, content);

    uint64_t sourceJsonSize = 0;
    uint64_t sourceJsonMtimeNs = 0;
    ASSERT_TRUE(AivSnapshotBinaryV3::GetJsonSourceSignature(jsonPath, sourceJsonSize, sourceJsonMtimeNs));
    std::vector<uint8_t> bytes;
    ASSERT_TRUE(AivSnapshotBinaryV3::Encode(content, bytes, sourceJsonSize, sourceJsonMtimeNs));
    std::vector<uint8_t> corruptHeader = bytes;
    corruptHeader[0] ^= 0xFFU;
    WriteBinaryBytes(jsonPath, corruptHeader);

    V3::AivSnapshotJsonLoaderV3 loader;
    V3::AivRuntimeTaskSnapshotV3 snapshot;
    std::string error;
    EXPECT_EQ(loader.LoadByDeviceAndLaunch(0, 0, snapshot, error), HCCL_E_PARA);
    EXPECT_TRUE(snapshot.blocks.empty());
    EXPECT_NE(error.find("invalid AIV task binary header"), std::string::npos);

    AivSnapshotBinaryV3::Header header;
    std::memcpy(&header, bytes.data(), sizeof(header));
    AivSnapshotBinaryV3::TaskRecord firstTask;
    std::memcpy(&firstTask, bytes.data() + header.taskOffset, sizeof(firstTask));
    firstTask.barrierOffset += sizeof(uint32_t);
    std::memcpy(bytes.data() + header.taskOffset, &firstTask, sizeof(firstTask));
    WriteBinaryBytes(jsonPath, bytes);

    error.clear();
    EXPECT_EQ(loader.LoadByDeviceAndLaunch(0, 0, snapshot, error), HCCL_E_PARA);
    EXPECT_TRUE(snapshot.blocks.empty());
    EXPECT_FALSE(error.empty());
}

TEST_F(AivStTest, AIV_ST_JsonChangesDoNotInvalidateBinary)
{
    auto& install = SharedAivInstallDir();
    install.ClearData();
    const std::string jsonPath = install.TaskJsonPath(0, 0);
    WriteJson(jsonPath, NormalSnapshot(0, 2, 0, 1));
    WriteJson(jsonPath, NormalSnapshot(0, 2, 0, 2), false);

    V3::AivSnapshotJsonLoaderV3 loader;
    V3::AivRuntimeTaskSnapshotV3 snapshot;
    std::string error;
    ASSERT_EQ(loader.LoadByDeviceAndLaunch(0, 0, snapshot, error), HCCL_SUCCESS) << error;
    EXPECT_EQ(snapshot.blocks.size(), 1U);
}

TEST_F(AivStTest, AIV_ST_BinaryLoadsWithoutJson)
{
    auto& install = SharedAivInstallDir();
    install.ClearData();
    const std::string jsonPath = install.TaskJsonPath(0, 0);
    WriteJson(jsonPath, NormalSnapshot(0, 2, 0, 1));
    ASSERT_EQ(unlink(jsonPath.c_str()), 0) << std::strerror(errno);

    V3::AivSnapshotJsonLoaderV3 loader;
    V3::AivRuntimeTaskSnapshotV3 snapshot;
    std::string error;
    ASSERT_EQ(loader.LoadByDeviceAndLaunch(0, 0, snapshot, error), HCCL_SUCCESS) << error;
    EXPECT_EQ(snapshot.blocks.size(), 1U);
    EXPECT_EQ(snapshot.filePath, jsonPath.substr(0, jsonPath.size() - 5U) + ".bin");
}

TEST_F(AivStTest, AIV_ST_StageWallTimeForBinaryAndJson)
{
    CaseConfig config{
        "AIV_ST_StageWallTimeForBinaryAndJson",
        2,
        {0, 1},
        [](uint32_t rank, uint64_t launch) {
            return NormalSnapshot(rank, 2, launch, 2);
        },
        {}};
    auto expectStageWallTimes = [](const V3::AivExpandStats& stats) {
        EXPECT_GT(stats.loadSnapshotWallNs, 0U);
        EXPECT_LE(stats.loadSnapshotWallNs, stats.totalExpandNs);
        for (const char* stage :
             {"LoadSnapshot", "BuildPipeSkeleton", "BuildUrmaChannel", "AddSetWaitFlagEdges", "MergeCpGMLoops",
              "MergePipeBarrierGroups", "MergeSyncAllGroups", "FinalizeSubGraph"}) {
            SCOPED_TRACE(stage);
            const auto iter = stats.stageWallNs.find(stage);
            ASSERT_NE(iter, stats.stageWallNs.end());
            EXPECT_LE(iter->second, stats.totalExpandNs);
        }
        EXPECT_EQ(stats.stageWallNs.at("LoadSnapshot"), stats.loadSnapshotWallNs);
    };

    RunResult binaryResult = RunAivCase(config);
    ASSERT_EQ(binaryResult.genRet, HCCL_SUCCESS);
    expectStageWallTimes(binaryResult.graph->GetAivExpandStats());

    config.jsonOnly = true;
    RunResult jsonResult = RunAivCase(config);
    ASSERT_EQ(jsonResult.genRet, HCCL_SUCCESS);
    expectStageWallTimes(jsonResult.graph->GetAivExpandStats());
}

TEST_F(AivStTest, AIV_ST_BuildGraphStageWallTime)
{
    RunResult result = RunAivCase({"AIV_ST_BuildGraphStageWallTime", 2, {0, 1}, [](uint32_t rank, uint64_t launch) {
                                       return NormalSnapshot(rank, 2, launch, 2);
                                   }});
    ASSERT_EQ(result.genRet, HCCL_SUCCESS);
    const auto& stats = result.graph->GetBuildGraphStageWallNs();
    auto expectStage = [&stats](const char* stage) {
        SCOPED_TRACE(stage);
        ASSERT_NE(stats.find(stage), stats.end());
    };
    for (const char* stage :
         {"GenGraph",
          "AdoptTranslatedGraph",
          "ScanNodeTypes",
          "CreateMainStartNode",
          "BuildDagEdges",
          "BuildDagEdges.PerRankEdges",
          "BuildDagEdges.PerRankEdges.FindMainStreams",
          "BuildDagEdges.PerRankEdges.MainStartEdges",
          "BuildDagEdges.PerRankEdges.StreamEdges",
          "BuildDagEdges.RuntimeSync",
          "BuildDagEdges.LocalNotify",
          "BuildDagEdges.LocalNotify.BuildStreamIndex",
          "BuildDagEdges.LocalNotify.FindMainStreams",
          "BuildDagEdges.LocalNotify.SeedQueue",
          "BuildDagEdges.LocalNotify.MatchAndTraverse",
          "BuildDagEdges.LocalNotify.CheckUnconsumed",
          "BuildDagEdges.InterRankNotify",
          "BuildDagEdges.InterRankNotify.Init",
          "BuildDagEdges.InterRankNotify.MatchAndTraverse",
          "BuildDagEdges.InterRankNotify.CheckUnconsumed",
          "BuildDagEdges.ExpandAiv",
          "BuildDagEdges.ExpandCcu",
          "BuildDagEdges.CountEdges"}) {
        expectStage(stage);
    }
    EXPECT_GT(stats.at("GenGraph"), 0U);
    EXPECT_LE(stats.at("BuildDagEdges"), stats.at("GenGraph"));
    for (const char* stage :
         {"BuildDagEdges.PerRankEdges", "BuildDagEdges.RuntimeSync", "BuildDagEdges.LocalNotify",
          "BuildDagEdges.InterRankNotify", "BuildDagEdges.ExpandAiv", "BuildDagEdges.ExpandCcu",
          "BuildDagEdges.CountEdges"}) {
        SCOPED_TRACE(stage);
        EXPECT_LE(stats.at(stage), stats.at("BuildDagEdges"));
    }
    for (const char* stage : {"FindMainStreams", "MainStartEdges", "StreamEdges"}) {
        SCOPED_TRACE(stage);
        EXPECT_LE(stats.at(std::string("BuildDagEdges.PerRankEdges.") + stage), stats.at("BuildDagEdges.PerRankEdges"));
    }
    for (const char* stage :
         {"BuildStreamIndex", "FindMainStreams", "SeedQueue", "MatchAndTraverse", "CheckUnconsumed"}) {
        SCOPED_TRACE(stage);
        EXPECT_LE(stats.at(std::string("BuildDagEdges.LocalNotify.") + stage), stats.at("BuildDagEdges.LocalNotify"));
    }
    for (const char* stage : {"Init", "MatchAndTraverse", "CheckUnconsumed"}) {
        SCOPED_TRACE(stage);
        EXPECT_LE(
            stats.at(std::string("BuildDagEdges.InterRankNotify.") + stage), stats.at("BuildDagEdges.InterRankNotify"));
    }
}

TEST_F(AivStTest, AIV_ST_2P_001_PipeBarrierMergePositive)
{
    RunResult result = RunAivCase({"AIV_ST_2P_001", 2, {0}, [](uint32_t rank, uint64_t launch) {
                                       return PipeBarrierSnapshot(rank, 2, launch);
                                   }});
    ASSERT_EQ(result.genRet, HCCL_SUCCESS);
    EXPECT_EQ(result.graph->GetAivExpandStats().pipeBarrierMergeCount, 2U);
    EXPECT_EQ(CountMergedPipeBarrier(*result.graph), 2U);
}

TEST_F(AivStTest, AIV_ST_2P_002_PipeBarrierMissingMemberNegative)
{
    RunResult result = RunAivCase({"AIV_ST_2P_002", 2, {0}, [](uint32_t rank, uint64_t launch) {
                                       return rank == 0 ? PipeBarrierMissingMemberSnapshot(rank, 2, launch) :
                                                          PipeBarrierSnapshot(rank, 2, launch);
                                   }});
    EXPECT_NE(result.genRet, HCCL_SUCCESS);
}

TEST_F(AivStTest, AIV_ST_2P_003_SyncAllMergePositive)
{
    RunResult result = RunAivCase({"AIV_ST_2P_003", 2, {0}, [](uint32_t rank, uint64_t launch) {
                                       return SyncAllSnapshot(rank, 2, launch);
                                   }});
    ASSERT_EQ(result.genRet, HCCL_SUCCESS);
    EXPECT_EQ(result.graph->GetAivExpandStats().syncAllMergeCount, 2U);
    EXPECT_EQ(CountMergedSyncAll(*result.graph, 6U), 2U);
}

TEST_F(AivStTest, AIV_ST_2P_004_SyncAllMissingMemberNegative)
{
    RunResult result = RunAivCase({"AIV_ST_2P_004", 2, {0}, [](uint32_t rank, uint64_t launch) {
                                       return rank == 0 ? SyncAllMissingMemberSnapshot(rank, 2, launch) :
                                                          SyncAllSnapshot(rank, 2, launch);
                                   }});
    EXPECT_NE(result.genRet, HCCL_SUCCESS);
}

TEST_F(AivStTest, AIV_ST_2P_005_PipeBarrierTwoRoundMergePositive)
{
    RunResult result = RunAivCase({"AIV_ST_2P_005", 2, {0}, [](uint32_t rank, uint64_t launch) {
                                       return PipeBarrierSnapshot(rank, 2, launch, 2);
                                   }});
    ASSERT_EQ(result.genRet, HCCL_SUCCESS);
    EXPECT_EQ(result.graph->GetAivExpandStats().pipeBarrierMergeCount, 4U);
    EXPECT_EQ(CountMergedPipeBarrier(*result.graph), 4U);
}

TEST_F(AivStTest, AIV_ST_2P_006_SyncAllTwoRoundMergePositive)
{
    RunResult result = RunAivCase({"AIV_ST_2P_006", 2, {0}, [](uint32_t rank, uint64_t launch) {
                                       return SyncAllSnapshot(rank, 2, launch, 2);
                                   }});
    ASSERT_EQ(result.genRet, HCCL_SUCCESS);
    EXPECT_EQ(result.graph->GetAivExpandStats().syncAllMergeCount, 4U);
    EXPECT_EQ(CountMergedSyncAll(*result.graph, 6U), 4U);
}

TEST_F(AivStTest, AIV_ST_2P_007_MultiLaunchPositive)
{
    RunResult result = RunAivCase({"AIV_ST_2P_007", 2, {0, 1}, [](uint32_t rank, uint64_t launch) {
                                       return NormalSnapshot(rank, 2, launch);
                                   }});
    ASSERT_EQ(result.genRet, HCCL_SUCCESS);
    EXPECT_EQ(result.graph->GetAivExpandStats().graphCount, 4U);
}

TEST_F(AivStTest, AIV_ST_2P_008_MultiLaunchMissingFileNegative)
{
    CaseConfig config{
        "AIV_ST_2P_008",
        2,
        {0, 1},
        [](uint32_t rank, uint64_t launch) {
            return NormalSnapshot(rank, 2, launch);
        },
        {{1, 1}}};
    RunResult result = RunAivCase(config);
    EXPECT_NE(result.genRet, HCCL_SUCCESS);
}

TEST_F(AivStTest, AIV_ST_2P_009_UbParallelWriteConflict)
{
    RunResult result = RunAivCase(
        {"AIV_ST_2P_009",
         2,
         {0},
         [](uint32_t rank, uint64_t launch) {
             return UbSnapshot(rank, 2, launch, rank == 0 ? UbMode::PARALLEL_CONFLICT : UbMode::NORMAL);
         }},
        true);
    ASSERT_EQ(result.genRet, HCCL_SUCCESS);
    EXPECT_EQ(result.memRet, HCCL_E_MEMORY);
    EXPECT_GT(result.memStats.parallelCandidatePairCount, 0U);
}

TEST_F(AivStTest, AIV_ST_2P_010_UbParallelWriteNoConflict)
{
    RunResult result = RunAivCase(
        {"AIV_ST_2P_010",
         2,
         {0},
         [](uint32_t rank, uint64_t launch) {
             return UbSnapshot(rank, 2, launch, rank == 0 ? UbMode::PARALLEL_NO_CONFLICT : UbMode::NORMAL);
         }},
        true);
    ASSERT_EQ(result.genRet, HCCL_SUCCESS);
    EXPECT_EQ(result.memRet, HCCL_SUCCESS);
}

TEST_F(AivStTest, AIV_ST_2P_011_UbOrderedOverlapNoConflict)
{
    RunResult result = RunAivCase(
        {"AIV_ST_2P_011",
         2,
         {0},
         [](uint32_t rank, uint64_t launch) {
             return UbSnapshot(rank, 2, launch, rank == 0 ? UbMode::ORDERED_OVERLAP : UbMode::NORMAL);
         }},
        true);
    ASSERT_EQ(result.genRet, HCCL_SUCCESS);
    EXPECT_EQ(result.memRet, HCCL_SUCCESS);
    // 有序重叠对或被可达闭包判定为有序(orderedCandidatePairCount),或被 AIV FIFO
    // 同队列剪枝直接放过(aivFifoPrunedPairCount),两者都证明"有序不报冲突"。
    EXPECT_GT(result.memStats.orderedCandidatePairCount + result.memStats.aivFifoPrunedPairCount, 0U);
}

TEST_F(AivStTest, AIV_ST_4P_001_PipeBarrierMergePositive)
{
    RunResult result = RunAivCase({"AIV_ST_4P_001", 4, {0}, [](uint32_t rank, uint64_t launch) {
                                       return PipeBarrierSnapshot(rank, 4, launch);
                                   }});
    ASSERT_EQ(result.genRet, HCCL_SUCCESS);
    EXPECT_EQ(result.graph->GetAivExpandStats().pipeBarrierMergeCount, 4U);
    EXPECT_EQ(CountMergedPipeBarrier(*result.graph), 4U);
}

TEST_F(AivStTest, AIV_ST_4P_002_MultiLaunchPositive)
{
    RunResult result = RunAivCase({"AIV_ST_4P_002", 4, {0, 1}, [](uint32_t rank, uint64_t launch) {
                                       return NormalSnapshot(rank, 4, launch);
                                   }});
    ASSERT_EQ(result.genRet, HCCL_SUCCESS);
    EXPECT_EQ(result.graph->GetAivExpandStats().graphCount, 8U);
}

TEST_F(AivStTest, AIV_ST_4P_003_SendRecvFlagCrossRankPositive)
{
    RunResult result = RunAivCase({"AIV_ST_4P_003", 4, {0}, [](uint32_t rank, uint64_t launch) {
                                       return SendRecvSnapshot(rank, 4, launch);
                                   }});
    ASSERT_EQ(result.genRet, HCCL_SUCCESS);
    EXPECT_EQ(result.graph->GetAivExpandStats().sendRecvEdgeCount, 3U);
    EXPECT_EQ(CountDirectEdges(*result.graph, V3::TaskType::AIV_SEND_FLAG, V3::TaskType::AIV_RECV_FLAG), 3U);
}

TEST_F(AivStTest, AIV_ST_4P_003A_SendRecvFlagUsesBufferOffsetNotVirtualAddress)
{
    RunResult result = RunAivCase({"AIV_ST_4P_003A", 4, {0}, [](uint32_t rank, uint64_t launch) {
                                       return SendRecvSnapshotWithUnalignedFlagVirtualAddr(rank, 4, launch);
                                   }});
    ASSERT_EQ(result.genRet, HCCL_SUCCESS);

    V3::SingleTaskCheckStats stats;
    EXPECT_EQ(V3::CheckTaskMem(result.graph->GetMainStartNode(), &stats), HCCL_SUCCESS);
    EXPECT_EQ(result.graph->GetAivExpandStats().sendRecvEdgeCount, 3U);

    const auto sendFlags = CollectNodesByType(*result.graph, V3::TaskType::AIV_SEND_FLAG);
    ASSERT_EQ(sendFlags.size(), 3U);
    for (const V3::TaskNode* node : sendFlags) {
        const auto* sendFlag = dynamic_cast<const V3::TaskAivSendFlag*>(node);
        ASSERT_NE(sendFlag, nullptr);
        EXPECT_EQ(sendFlag->GetFlag().commInfoOffset % AIV_COMM_INFO_SYNC_CELL_BYTES, 0U);
        EXPECT_LT(sendFlag->GetFlag().commInfoOffset, AIV_COMM_INFO_SIZE);
    }
}

TEST_F(AivStTest, AIV_ST_4P_004_UbParallelWriteConflict)
{
    RunResult result = RunAivCase(
        {"AIV_ST_4P_004",
         4,
         {0},
         [](uint32_t rank, uint64_t launch) {
             return UbSnapshot(rank, 4, launch, rank == 0 ? UbMode::PARALLEL_CONFLICT : UbMode::NORMAL);
         }},
        true);
    ASSERT_EQ(result.genRet, HCCL_SUCCESS);
    EXPECT_EQ(result.memRet, HCCL_E_MEMORY);
    EXPECT_GT(result.memStats.parallelCandidatePairCount, 0U);
}

TEST_F(AivStTest, AIV_ST_4P_005_UbParallelWriteNoConflict)
{
    RunResult result = RunAivCase(
        {"AIV_ST_4P_005",
         4,
         {0},
         [](uint32_t rank, uint64_t launch) {
             return UbSnapshot(rank, 4, launch, rank == 0 ? UbMode::PARALLEL_NO_CONFLICT : UbMode::NORMAL);
         }},
        true);
    ASSERT_EQ(result.genRet, HCCL_SUCCESS);
    EXPECT_EQ(result.memRet, HCCL_SUCCESS);
}

TEST_F(AivStTest, AIV_ST_4P_006_UbOrderedOverlapNoConflict)
{
    RunResult result = RunAivCase(
        {"AIV_ST_4P_006",
         4,
         {0},
         [](uint32_t rank, uint64_t launch) {
             return UbSnapshot(rank, 4, launch, rank == 0 ? UbMode::ORDERED_OVERLAP : UbMode::NORMAL);
         }},
        true);
    ASSERT_EQ(result.genRet, HCCL_SUCCESS);
    EXPECT_EQ(result.memRet, HCCL_SUCCESS);
    // 有序重叠对或被可达闭包判定为有序(orderedCandidatePairCount),或被 AIV FIFO
    // 同队列剪枝直接放过(aivFifoPrunedPairCount),两者都证明"有序不报冲突"。
    EXPECT_GT(result.memStats.orderedCandidatePairCount + result.memStats.aivFifoPrunedPairCount, 0U);
}

TEST_F(AivStTest, AIV_ST_4P_007_CombinationPositive)
{
    RunResult result = RunAivCase(
        {"AIV_ST_4P_007",
         4,
         {0, 1},
         [](uint32_t rank, uint64_t launch) {
             return CombinationSnapshot(rank, 4, launch);
         }},
        true);
    ASSERT_EQ(result.genRet, HCCL_SUCCESS);
    EXPECT_EQ(result.memRet, HCCL_SUCCESS);
    EXPECT_EQ(result.graph->GetAivExpandStats().graphCount, 8U);
    EXPECT_EQ(result.graph->GetAivExpandStats().pipeBarrierMergeCount, 8U);
    EXPECT_EQ(result.graph->GetAivExpandStats().syncAllMergeCount, 8U);
}

TEST_F(AivStTest, AIV_ST_2P_012_CclCrossRankParallelWriteConflict)
{
    RunResult result = RunAivCase(
        {"AIV_ST_2P_012",
         2,
         {0},
         [](uint32_t rank, uint64_t launch) {
             return CclSnapshot(rank, 2, launch, rank == 0 ? CclMode::WRITER_LOW : CclMode::WRITER_SAME_RANGE);
         }},
        true);
    ASSERT_EQ(result.genRet, HCCL_SUCCESS);
    EXPECT_EQ(result.memRet, HCCL_E_MEMORY);
    EXPECT_GT(result.memStats.parallelCandidatePairCount, 0U);
}

TEST_F(AivStTest, AIV_ST_2P_013_CclCrossRankParallelWriteNoConflict)
{
    RunResult result = RunAivCase(
        {"AIV_ST_2P_013",
         2,
         {0},
         [](uint32_t rank, uint64_t launch) {
             return CclSnapshot(rank, 2, launch, rank == 0 ? CclMode::WRITER_LOW : CclMode::WRITER_DISJOINT);
         }},
        true);
    ASSERT_EQ(result.genRet, HCCL_SUCCESS);
    EXPECT_EQ(result.memRet, HCCL_SUCCESS);
}

TEST_F(AivStTest, AIV_ST_4P_008_CclCrossRankParallelWriteConflict)
{
    RunResult result = RunAivCase(
        {"AIV_ST_4P_008",
         4,
         {0},
         [](uint32_t rank, uint64_t launch) {
             if (rank == 0) {
                 return CclSnapshot(rank, 4, launch, CclMode::WRITER_LOW);
             }
             if (rank == 1) {
                 return CclSnapshot(rank, 4, launch, CclMode::WRITER_SAME_RANGE);
             }
             return CclSnapshot(rank, 4, launch, CclMode::NORMAL);
         }},
        true);
    ASSERT_EQ(result.genRet, HCCL_SUCCESS);
    EXPECT_EQ(result.memRet, HCCL_E_MEMORY);
    EXPECT_GT(result.memStats.parallelCandidatePairCount, 0U);
}

TEST_F(AivStTest, AIV_ST_4P_009_CclCrossRankParallelWriteNoConflict)
{
    RunResult result = RunAivCase(
        {"AIV_ST_4P_009",
         4,
         {0},
         [](uint32_t rank, uint64_t launch) {
             if (rank == 0) {
                 return CclSnapshot(rank, 4, launch, CclMode::WRITER_LOW);
             }
             if (rank == 1) {
                 return CclSnapshot(rank, 4, launch, CclMode::WRITER_DISJOINT);
             }
             return CclSnapshot(rank, 4, launch, CclMode::NORMAL);
         }},
        true);
    ASSERT_EQ(result.genRet, HCCL_SUCCESS);
    EXPECT_EQ(result.memRet, HCCL_SUCCESS);
}

TEST_F(AivStTest, AIV_ST_2P_014_CpGm2GMMemCopyLoopMergePositive)
{
    RunResult result = RunAivCase(
        {"AIV_ST_2P_014",
         2,
         {0},
         [](uint32_t rank, uint64_t launch) {
             return CpGm2GMSnapshot(rank, 2, launch, 3, false);
         }},
        true);
    ASSERT_EQ(result.genRet, HCCL_SUCCESS);
    EXPECT_EQ(result.memRet, HCCL_SUCCESS);
    EXPECT_EQ(result.graph->GetAivExpandStats().cpGmLoopMergeCount, 2U);
    EXPECT_EQ(result.graph->GetAivExpandStats().cpGmMergedIterationCount, 6U);
    EXPECT_EQ(result.graph->GetAivExpandStats().cpGmMergedOriginalNodeCount, 36U);
    EXPECT_EQ(result.graph->GetAivExpandStats().cpGmGeneratedNodeCount, 12U);
    EXPECT_LT(
        result.graph->GetAivExpandStats().dagNodeCountAfterCpGmMerge,
        result.graph->GetAivExpandStats().dagNodeCountBeforeCpGmMerge);
    EXPECT_EQ(CollectNodesByType(*result.graph, V3::TaskType::BATCH_TRANS_MEM).size(), 4U);
}

TEST_F(AivStTest, AIV_ST_2P_015_CpGm2GMReduceLoopMergePositive)
{
    RunResult result = RunAivCase(
        {"AIV_ST_2P_015",
         2,
         {0},
         [](uint32_t rank, uint64_t launch) {
             return CpGm2GMSnapshot(rank, 2, launch, 2, true);
         }},
        true);
    ASSERT_EQ(result.genRet, HCCL_SUCCESS);
    EXPECT_EQ(result.memRet, HCCL_SUCCESS);
    EXPECT_EQ(result.graph->GetAivExpandStats().cpGmLoopMergeCount, 2U);
    EXPECT_EQ(result.graph->GetAivExpandStats().cpGmMergedIterationCount, 4U);
    EXPECT_EQ(CollectNodesByType(*result.graph, V3::TaskType::BATCH_TRANS_MEM).size(), 2U);
    EXPECT_EQ(CollectNodesByType(*result.graph, V3::TaskType::BATCH_REDUCE).size(), 2U);
}

TEST_F(AivStTest, AIV_ST_2P_016_CpGm2GMSingleIterationNoMerge)
{
    RunResult result = RunAivCase({"AIV_ST_2P_016", 2, {0}, [](uint32_t rank, uint64_t launch) {
                                       return CpGm2GMSnapshot(rank, 2, launch, 1, false);
                                   }});
    ASSERT_EQ(result.genRet, HCCL_SUCCESS);
    EXPECT_EQ(result.graph->GetAivExpandStats().cpGmLoopMergeCount, 0U);
    EXPECT_EQ(CollectNodesByType(*result.graph, V3::TaskType::BATCH_TRANS_MEM).size(), 0U);
}

TEST_F(AivStTest, AIV_ST_2P_017_CpGm2GMFlagMemLoopMergePositive)
{
    RunResult result = RunAivCase({"AIV_ST_2P_017", 2, {0}, [](uint32_t rank, uint64_t launch) {
                                       return CpGm2GMSnapshot(rank, 2, launch, 3, false, true);
                                   }});
    ASSERT_EQ(result.genRet, HCCL_SUCCESS);
    EXPECT_EQ(result.graph->GetAivExpandStats().cpGmLoopMergeCount, 2U);
    EXPECT_EQ(result.graph->GetAivExpandStats().cpGmMergedIterationCount, 6U);
    EXPECT_EQ(CollectNodesByType(*result.graph, V3::TaskType::BATCH_TRANS_MEM).size(), 4U);
}

TEST_F(AivStTest, AIV_ST_2P_018_CpGm2GMExternalGapNoMerge)
{
    RunResult result = RunAivCase({"AIV_ST_2P_018", 2, {0}, [](uint32_t rank, uint64_t launch) {
                                       return CpGm2GMSnapshot(rank, 2, launch, 2, false, false, true);
                                   }});
    ASSERT_EQ(result.genRet, HCCL_SUCCESS);
    EXPECT_EQ(result.graph->GetAivExpandStats().cpGmLoopMergeCount, 0U);
    EXPECT_EQ(CollectNodesByType(*result.graph, V3::TaskType::BATCH_TRANS_MEM).size(), 0U);
}

TEST_F(AivStTest, AIV_ST_2P_020_CpGm2GMCrossDeviceNoMerge)
{
    RunResult result = RunAivCase({"AIV_ST_2P_020", 2, {0}, [](uint32_t rank, uint64_t launch) {
                                       return CpGm2GMCrossDeviceSnapshot(rank, 2, launch);
                                   }});
    ASSERT_EQ(result.genRet, HCCL_SUCCESS);
    EXPECT_EQ(result.graph->GetAivExpandStats().cpGmLoopMergeCount, 0U);
    EXPECT_EQ(CollectNodesByType(*result.graph, V3::TaskType::BATCH_TRANS_MEM).size(), 0U);
}

TEST_F(AivStTest, AIV_ST_2P_021_CpGm2GMVirtualAddrGapNoMerge)
{
    RunResult result = RunAivCase({"AIV_ST_2P_021", 2, {0}, [](uint32_t rank, uint64_t launch) {
                                       return CpGm2GMVirtualAddrGapSnapshot(rank, 2, launch);
                                   }});
    ASSERT_EQ(result.genRet, HCCL_SUCCESS);
    EXPECT_EQ(result.graph->GetAivExpandStats().cpGmLoopMergeCount, 0U);
    EXPECT_EQ(CollectNodesByType(*result.graph, V3::TaskType::BATCH_TRANS_MEM).size(), 0U);
}

TEST_F(AivStTest, AIV_ST_2P_019_CpGm2GMMte3BoundaryKeepPipe)
{
    RunResult result = RunAivCase({"AIV_ST_2P_019", 2, {0}, [](uint32_t rank, uint64_t launch) {
                                       return CpGm2GMPipeBoundarySnapshot(rank, 2, launch);
                                   }});
    ASSERT_EQ(result.genRet, HCCL_SUCCESS);
    EXPECT_EQ(result.graph->GetAivExpandStats().cpGmLoopMergeCount, 2U);

    constexpr uint32_t minSyntheticTaskId = 1001;
    for (uint32_t rank = 0; rank < 2; ++rank) {
        const V3::TaskNode* mte3Before = FindNodeByTaskId(*result.graph, rank, PIPE_MTE3, 91);
        const V3::TaskNode* mte3After = FindNodeByTaskId(*result.graph, rank, PIPE_MTE3, 1001);
        ASSERT_NE(mte3Before, nullptr);
        ASSERT_NE(mte3After, nullptr);
        EXPECT_EQ(
            CountLinkedNodesByTypeAndPipe(
                mte3Before->GetChildren(), V3::TaskType::AIV_WAIT_FLAG, PIPE_MTE3, minSyntheticTaskId),
            1U);
        EXPECT_EQ(
            CountLinkedNodesByTypeAndPipe(
                mte3Before->GetChildren(), V3::TaskType::BATCH_TRANS_MEM, PIPE_MTE2, minSyntheticTaskId),
            0U);
        EXPECT_EQ(
            CountLinkedNodesByTypeAndPipe(
                mte3After->GetParents(), V3::TaskType::AIV_SET_FLAG, PIPE_MTE3, minSyntheticTaskId),
            1U);
        EXPECT_EQ(
            CountLinkedNodesByTypeAndPipe(
                mte3After->GetParents(), V3::TaskType::AIV_WAIT_FLAG, PIPE_MTE2, minSyntheticTaskId),
            0U);
    }
}

TEST_F(AivStTest, AIV_ST_URMA_001_CommitDrainAndInlineNotifyPositive)
{
    RunResult result = RunAivCase({"AIV_ST_URMA_001", 1, {0}, [](uint32_t rank, uint64_t launch) {
                                       return UrmaSnapshot(rank, 1, launch);
                                   }});
    ASSERT_EQ(result.genRet, HCCL_SUCCESS);
    // AIV 下发：CommitStart -> 组头 CommitEnd
    EXPECT_EQ(
        CountDirectEdges(*result.graph, V3::TaskType::AIV_URMA_COMMIT_START, V3::TaskType::AIV_URMA_COMMIT_END), 3U);
    // channel 完成：组尾 DrainStart -> AIV DrainEnd
    EXPECT_EQ(
        CountDirectEdges(*result.graph, V3::TaskType::AIV_URMA_DRAIN_START, V3::TaskType::AIV_URMA_DRAIN_END), 1U);
    // 组内 FIFO：CommitEnd -> TransValue
    EXPECT_EQ(
        CountDirectEdges(*result.graph, V3::TaskType::AIV_URMA_COMMIT_END, V3::TaskType::AIV_URMA_TRANS_VALUE), 3U);
    EXPECT_EQ(
        CountDirectEdges(*result.graph, V3::TaskType::AIV_URMA_TRANS_VALUE, V3::TaskType::AIV_URMA_COMMIT_END), 2U);
    EXPECT_EQ(CountDirectEdges(*result.graph, V3::TaskType::AIV_URMA_TRANS_VALUE, V3::TaskType::AIV_RECV_FLAG), 2U);
    EXPECT_EQ(CollectNodesByType(*result.graph, V3::TaskType::AIV_URMA_DRAIN_END).size(), 1U);
}

TEST_F(AivStTest, AIV_ST_URMA_002_MissingDrainEndRejected)
{
    RunResult result = RunAivCase({"AIV_ST_URMA_002", 1, {0}, [](uint32_t rank, uint64_t launch) {
                                       return UrmaSnapshot(rank, 1, launch, false);
                                   }});
    EXPECT_EQ(result.genRet, HCCL_E_PARA);
}

// curPipe 与所在 pipe 数组不一致的快照必须被拒绝:queueId 从实际 FIFO 链派生,
// 两者错位会破坏内存冲突同队列剪枝的“同 queueId 必然同链”前提。
TEST_F(AivStTest, AIV_ST_2P_022_CurPipeArrayMismatchRejected)
{
    RunResult result = RunAivCase(
        {"AIV_ST_2P_022", 2, {0}, [](uint32_t rank, uint64_t launch) {
             return Snapshot(
                 rank, 2, launch,
                 {Block(
                     0, {NormalTask(100, rank, 0, 1)}, {NormalTask(101, rank, 0, 1)}, {NormalTask(102, rank, 0, 2)})});
         }});
    EXPECT_EQ(result.genRet, HCCL_E_PARA);
}

// 快照缺失 curPipe 的任务按所在 FIFO 链回填 pipe:queueId 与链归属一致。
TEST_F(AivStTest, AIV_ST_2P_023_MissingCurPipeAdoptsArrayPipe)
{
    RunResult result = RunAivCase(
        {"AIV_ST_2P_023", 2, {0}, [](uint32_t rank, uint64_t launch) {
             Json task = NormalTask(100, rank, 0, PIPE_MTE2);
             task.erase("curPipe");
             return Snapshot(
                 rank, 2, launch, {Block(0, {NormalTask(101, rank, 0, 0)}, {task}, {NormalTask(102, rank, 0, 2)})});
         }});
    ASSERT_EQ(result.genRet, HCCL_SUCCESS);
    const auto memCopyNodes = CollectNodesByType(*result.graph, V3::TaskType::TRANS_MEM);
    ASSERT_EQ(memCopyNodes.size(), 6U); // 2 个 rank,每个 rank 3 条 pipe 各 1 个 MemCopy
    size_t adoptedCount = 0U;
    for (const V3::TaskNode* node : memCopyNodes) {
        if (node->GetPosition().taskId == 100U) {
            // 缺失 curPipe 的 mte2 数组任务:pipe 回填为 1,queueId=block0*3+1=1。
            EXPECT_EQ(node->GetPosition().pipe, PIPE_MTE2);
            EXPECT_EQ(node->GetPosition().queueId, static_cast<V3::QueueId>(PIPE_MTE2));
            ++adoptedCount;
        }
    }
    EXPECT_EQ(adoptedCount, 2U); // 两个 rank 各一个缺失 curPipe 的任务
}
