/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef HCCL_VM_AIV_SNAPSHOT_BINARY_FORMAT_V3_H
#define HCCL_VM_AIV_SNAPSHOT_BINARY_FORMAT_V3_H

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <nlohmann_json/json.hpp>
#include <string>
#include <sys/stat.h>
#include <type_traits>
#include <vector>

namespace AivSnapshotBinaryV3 {

constexpr uint64_t kMagic = 0x3350414E53564941ULL; // "AIVSNAP3" in little-endian byte order.
constexpr uint32_t kVersion = 1;
constexpr uint32_t kEndianTag = 0x01020304U;
constexpr uint32_t kInvalidBufferType = 5;
constexpr uint32_t kInvalidTaskType = 14;

struct alignas(8) SliceRecord {
    uint64_t offset{0};
    uint64_t virtualAddr{0};
    uint64_t size{0};
    uint32_t bufferType{kInvalidBufferType};
    uint32_t deviceId{std::numeric_limits<uint32_t>::max()};
};

struct alignas(8) TaskRecord {
    SliceRecord src;
    SliceRecord src1;
    SliceRecord dst;
    SliceRecord flagBuffer;
    SliceRecord urmaDst;
    uint64_t commId{0};
    uint64_t urmaChannelQueueId{std::numeric_limits<uint64_t>::max()};
    uint64_t urmaValue{0};
    uint64_t channelHandle{0};
    uint64_t barrierOffset{0};
    uint64_t barrierCount{0};
    uint32_t taskType{kInvalidTaskType};
    uint32_t taskId{std::numeric_limits<uint32_t>::max()};
    uint32_t rankId{std::numeric_limits<uint32_t>::max()};
    uint32_t blockId{std::numeric_limits<uint32_t>::max()};
    uint32_t curPipe{std::numeric_limits<uint32_t>::max()};
    uint32_t deviceId{std::numeric_limits<uint32_t>::max()};
    uint32_t dataType{0};
    uint32_t reduceOp{0};
    uint32_t srcPipe{0};
    uint32_t dstPipe{0};
    uint32_t pipeType{0};
    uint32_t syncRound{0};
    uint32_t targetRank{std::numeric_limits<uint32_t>::max()};
    uint32_t urmaValueSize{0};
    uint32_t pairTaskId{0};
    uint32_t clearAfter{0};
    int32_t eventId{0};
    int32_t flagValue{0};
};

struct alignas(8) BlockRecord {
    uint64_t scalarFirstTask{0};
    uint64_t scalarTaskCount{0};
    uint64_t mte2FirstTask{0};
    uint64_t mte2TaskCount{0};
    uint64_t mte3FirstTask{0};
    uint64_t mte3TaskCount{0};
    uint32_t blockIdx{std::numeric_limits<uint32_t>::max()};
    uint32_t reserved{0};
};

struct alignas(8) ChannelRecord {
    uint64_t queueId{0};
    uint64_t channelHandle{0};
    uint64_t submittedSeq{0};
    uint64_t firstTask{0};
    uint64_t taskCount{0};
    uint32_t peerRank{std::numeric_limits<uint32_t>::max()};
    uint32_t channelIndex{0};
    uint32_t portNum{1};
    uint32_t reserved{0};
};

struct alignas(8) Header {
    uint64_t magic{kMagic};
    uint32_t version{kVersion};
    uint32_t headerSize{sizeof(Header)};
    uint32_t endianTag{kEndianTag};
    uint32_t blockRecordSize{sizeof(BlockRecord)};
    uint32_t channelRecordSize{sizeof(ChannelRecord)};
    uint32_t taskRecordSize{sizeof(TaskRecord)};
    uint64_t fileSize{0};
    uint64_t blockOffset{0};
    uint64_t blockCount{0};
    uint64_t channelOffset{0};
    uint64_t channelCount{0};
    uint64_t taskOffset{0};
    uint64_t taskCount{0};
    uint64_t barrierOffset{0};
    uint64_t barrierCount{0};
    uint64_t commId{0};
    uint64_t launchIndex{0};
    uint64_t inBufferSize{0};
    uint64_t outBufferSize{0};
    uint64_t cclBufferSize{0};
    uint64_t aivCommInfoSize{0};
    uint64_t ubBufferSize{0};
    uint64_t sourceJsonSize{0};
    uint64_t sourceJsonMtimeNs{0};
    uint32_t rankId{std::numeric_limits<uint32_t>::max()};
    uint32_t deviceId{std::numeric_limits<uint32_t>::max()};
    uint32_t rankSize{0};
    uint32_t reserved{0};
};

static_assert(
    std::is_standard_layout<SliceRecord>::value && std::is_trivially_copyable<SliceRecord>::value,
    "SliceRecord must be a POD record");
static_assert(
    std::is_standard_layout<TaskRecord>::value && std::is_trivially_copyable<TaskRecord>::value,
    "TaskRecord must be a POD record");
static_assert(
    std::is_standard_layout<BlockRecord>::value && std::is_trivially_copyable<BlockRecord>::value,
    "BlockRecord must be a POD record");
static_assert(
    std::is_standard_layout<ChannelRecord>::value && std::is_trivially_copyable<ChannelRecord>::value,
    "ChannelRecord must be a POD record");
static_assert(
    std::is_standard_layout<Header>::value && std::is_trivially_copyable<Header>::value, "Header must be a POD record");
static_assert(
    sizeof(SliceRecord) % 8U == 0 && sizeof(TaskRecord) % 8U == 0 && sizeof(BlockRecord) % 8U == 0
        && sizeof(ChannelRecord) % 8U == 0 && sizeof(Header) % 8U == 0,
    "All binary records must preserve 8-byte table alignment");

inline bool GetJsonSourceSignature(const std::string& filePath, uint64_t& fileSize, uint64_t& mtimeNs)
{
    struct stat st {};
    if (stat(filePath.c_str(), &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0 || st.st_mtim.tv_sec < 0) {
        return false;
    }
    fileSize = static_cast<uint64_t>(st.st_size);
    mtimeNs = static_cast<uint64_t>(st.st_mtim.tv_sec) * 1000000000ULL + static_cast<uint64_t>(st.st_mtim.tv_nsec);
    return true;
}

namespace detail {

    using Json = nlohmann::json;

    template <typename T>
    inline T NumberOr(const Json& object, const char* key, T defaultValue)
    {
        const auto iter = object.find(key);
        return iter == object.end() ? defaultValue : iter->get<T>();
    }

    inline bool HasNumber(const Json& object, const char* key)
    {
        const auto iter = object.find(key);
        return iter != object.end() && iter->is_number();
    }

    inline bool
    EncodeSlice(const Json& payload, const char* key, SliceRecord& record, bool required, bool requireVirtualAddr)
    {
        const auto iter = payload.find(key);
        if (iter == payload.end() || !iter->is_object()) {
            return !required;
        }

        const Json& slice = *iter;
        const auto offset = slice.find("offset");
        const bool hasUnsignedOffset = offset != slice.end() && offset->is_number_unsigned();
        if (required && !hasUnsignedOffset) {
            return false;
        }
        if (hasUnsignedOffset) {
            record.offset = offset->get<uint64_t>();
        }
        record.bufferType = NumberOr<uint32_t>(slice, "bufferType", kInvalidBufferType);
        record.deviceId = NumberOr<uint32_t>(slice, "deviceId", std::numeric_limits<uint32_t>::max());
        record.virtualAddr = NumberOr<uint64_t>(slice, "virtualAddr", 0);
        record.size = NumberOr<uint64_t>(slice, "size", 0);
        return !requireVirtualAddr || record.virtualAddr != 0;
    }

    struct BinaryEncodeOutput {
        std::vector<uint8_t>& bytes;
        size_t taskOffset;
        size_t barrierOffset;
        size_t taskCount{0};
        size_t barrierCount{0};
    };

    inline void EncodeBarrierIds(const Json& payload, TaskRecord& record, BinaryEncodeOutput& output)
    {
        record.barrierOffset = output.barrierCount * sizeof(uint32_t);
        const auto iter = payload.find("barrierGroupTaskIds");
        if (iter == payload.end() || !iter->is_array()) {
            return;
        }
        for (const auto& taskId : *iter) {
            uint32_t value = 0;
            if (taskId.is_number_unsigned()) {
                value = taskId.get<uint32_t>();
            } else if (taskId.is_number_integer()) {
                const int64_t signedValue = taskId.get<int64_t>();
                if (signedValue < 0) {
                    continue;
                }
                value = static_cast<uint32_t>(signedValue);
            } else {
                continue;
            }
            const size_t offset = output.barrierOffset + output.barrierCount * sizeof(uint32_t);
            std::memcpy(output.bytes.data() + offset, &value, sizeof(value));
            ++output.barrierCount;
        }
        record.barrierCount = output.barrierCount - record.barrierOffset / sizeof(uint32_t);
    }

    inline bool EncodeTask(const Json& taskJson, BinaryEncodeOutput& output)
    {
        if (!taskJson.is_object()) {
            return false;
        }

        TaskRecord record;
        record.taskType = NumberOr<uint32_t>(taskJson, "taskType", kInvalidTaskType);
        if (record.taskType > 13U) {
            return false;
        }
        record.taskId = NumberOr<uint32_t>(taskJson, "taskId", std::numeric_limits<uint32_t>::max());
        record.rankId = NumberOr<uint32_t>(taskJson, "rankId", std::numeric_limits<uint32_t>::max());
        record.blockId = NumberOr<uint32_t>(taskJson, "blockId", std::numeric_limits<uint32_t>::max());
        record.curPipe = NumberOr<uint32_t>(taskJson, "curPipe", std::numeric_limits<uint32_t>::max());
        record.deviceId = NumberOr<uint32_t>(taskJson, "deviceId", std::numeric_limits<uint32_t>::max());
        record.commId = NumberOr<uint64_t>(taskJson, "commId", 0);
        record.urmaChannelQueueId
            = NumberOr<uint64_t>(taskJson, "urmaChannelQueueId", std::numeric_limits<uint64_t>::max());

        static const Json kEmptyPayload = Json::object();
        const Json* payload = &kEmptyPayload;
        const auto payloadIter = taskJson.find("payload");
        if (payloadIter != taskJson.end()) {
            if (!payloadIter->is_object()) {
                return false;
            }
            payload = &*payloadIter;
        }

        record.dataType = NumberOr<uint32_t>(*payload, "dataType", 0);
        record.reduceOp = NumberOr<uint32_t>(*payload, "reduceOp", 0);
        record.srcPipe = NumberOr<uint32_t>(*payload, "srcPipe", 0);
        record.dstPipe = NumberOr<uint32_t>(*payload, "dstPipe", 0);
        record.eventId = NumberOr<int32_t>(*payload, "eventId", 0);
        record.pipeType = NumberOr<uint32_t>(*payload, "pipeType", 0);
        record.syncRound = NumberOr<uint32_t>(*payload, "syncRound", 0);
        record.targetRank = NumberOr<uint32_t>(*payload, "targetRank", std::numeric_limits<uint32_t>::max());
        record.flagValue = NumberOr<int32_t>(*payload, "flagValue", 0);
        record.urmaValue = NumberOr<uint64_t>(*payload, "value", 0);
        record.urmaValueSize = NumberOr<uint32_t>(*payload, "valueSize", 0);
        record.channelHandle = NumberOr<uint64_t>(*payload, "channelHandle", 0);
        record.pairTaskId = NumberOr<uint32_t>(*payload, "pairTaskId", 0);
        const auto clearAfter = payload->find("clearAfter");
        record.clearAfter
            = clearAfter != payload->end() && clearAfter->is_boolean() && clearAfter->get<bool>() ? 1U : 0U;

        const bool needsSrc = record.taskType == 0U || record.taskType == 1U;
        const bool needsComputeSlices = record.taskType == 8U;
        const bool needsDst = needsSrc || needsComputeSlices;
        const bool needsFlagBuffer = record.taskType == 6U || record.taskType == 7U;
        const bool needsUrmaDst = record.taskType == 9U;
        if (!EncodeSlice(*payload, "src", record.src, needsSrc, needsSrc)
            || !EncodeSlice(*payload, "src1", record.src1, needsComputeSlices, needsComputeSlices)
            || (needsDst && !EncodeSlice(*payload, "dst", record.dst, true, true))
            || !EncodeSlice(*payload, "flagBuffer", record.flagBuffer, needsFlagBuffer, false)) {
            return false;
        }
        EncodeBarrierIds(*payload, record, output);
        if (needsComputeSlices && !EncodeSlice(*payload, "src0", record.src, true, true)) {
            return false;
        }
        if (needsUrmaDst && !EncodeSlice(*payload, "dst", record.urmaDst, true, true)) {
            return false;
        }

        if (record.taskType == 2U || record.taskType == 3U) {
            if (!HasNumber(*payload, "srcPipe")) {
                record.srcPipe = std::numeric_limits<uint32_t>::max();
            }
            if (!HasNumber(*payload, "dstPipe")) {
                record.dstPipe = std::numeric_limits<uint32_t>::max();
            }
        } else if (record.taskType == 4U && !HasNumber(*payload, "pipeType")) {
            record.pipeType = std::numeric_limits<uint32_t>::max();
        } else if (record.taskType == 5U && !HasNumber(*payload, "syncRound")) {
            record.syncRound = std::numeric_limits<uint32_t>::max();
        }

        const size_t offset = output.taskOffset + output.taskCount * sizeof(TaskRecord);
        std::memcpy(output.bytes.data() + offset, &record, sizeof(record));
        ++output.taskCount;
        return true;
    }

    inline bool EncodeTaskArray(
        const Json& parent, const char* key, uint64_t& firstTask, uint64_t& taskCount, BinaryEncodeOutput& output)
    {
        firstTask = output.taskCount;
        const auto iter = parent.find(key);
        if (iter == parent.end()) {
            taskCount = 0;
            return true;
        }
        if (!iter->is_array()) {
            return false;
        }
        for (const auto& task : *iter) {
            if (!EncodeTask(task, output)) {
                return false;
            }
        }
        taskCount = output.taskCount - firstTask;
        return true;
    }

    inline size_t AlignUp(size_t value) { return (value + 7U) & ~size_t{7U}; }

    inline bool CountTaskArray(const Json& parent, const char* key, size_t& taskCount, size_t& maxBarrierCount)
    {
        const auto iter = parent.find(key);
        if (iter == parent.end()) {
            return true;
        }
        if (!iter->is_array()) {
            return false;
        }
        taskCount += iter->size();
        for (const auto& task : *iter) {
            if (!task.is_object()) {
                return false;
            }
            const auto payload = task.find("payload");
            if (payload == task.end()) {
                continue;
            }
            if (!payload->is_object()) {
                return false;
            }
            const auto barriers = payload->find("barrierGroupTaskIds");
            if (barriers != payload->end() && barriers->is_array()) {
                maxBarrierCount += barriers->size();
            }
        }
        return true;
    }

    inline bool EncodeUnchecked(
        const Json& content, std::vector<uint8_t>& bytes, uint64_t sourceJsonSize, uint64_t sourceJsonMtimeNs)
    {
        bytes.clear();
        if (!content.is_object()) {
            return false;
        }
        const auto cores = content.find("aivCores");
        if (cores == content.end() || !cores->is_array()) {
            return false;
        }

        Header header;
        header.rankId = NumberOr<uint32_t>(content, "rank", std::numeric_limits<uint32_t>::max());
        header.deviceId = NumberOr<uint32_t>(content, "deviceId", std::numeric_limits<uint32_t>::max());
        header.commId = NumberOr<uint64_t>(content, "commId", 0);
        header.launchIndex = NumberOr<uint64_t>(content, "launchIndex", 0);
        header.rankSize = NumberOr<uint32_t>(content, "rankSize", 0);
        header.inBufferSize = NumberOr<uint64_t>(content, "inBufferSize", 0);
        header.outBufferSize = NumberOr<uint64_t>(content, "outBufferSize", 0);
        header.cclBufferSize = NumberOr<uint64_t>(content, "cclBufferSize", 0);
        header.aivCommInfoSize = NumberOr<uint64_t>(content, "aivCommInfoSize", 0);
        header.ubBufferSize = NumberOr<uint64_t>(content, "ubBufferSize", 0);
        header.sourceJsonSize = sourceJsonSize;
        header.sourceJsonMtimeNs = sourceJsonMtimeNs;

        // 先确定最终布局，随后直接写入 bytes，避免临时任务数组的反复扩容和整块复制。
        size_t taskCount = 0;
        size_t maxBarrierCount = 0;
        for (const auto& core : *cores) {
            if (!core.is_object() || !CountTaskArray(core, "scalarTasks", taskCount, maxBarrierCount)
                || !CountTaskArray(core, "mte2Tasks", taskCount, maxBarrierCount)
                || !CountTaskArray(core, "mte3Tasks", taskCount, maxBarrierCount)) {
                return false;
            }
        }
        const auto channelArray = content.find("urmaChannels");
        size_t channelCount = 0;
        if (channelArray != content.end()) {
            if (!channelArray->is_array()) {
                return false;
            }
            channelCount = channelArray->size();
            for (const auto& channelJson : *channelArray) {
                if (!channelJson.is_object() || !CountTaskArray(channelJson, "tasks", taskCount, maxBarrierCount)) {
                    return false;
                }
            }
        }

        header.blockOffset = sizeof(Header);
        header.blockCount = cores->size();
        header.channelOffset = AlignUp(header.blockOffset + header.blockCount * sizeof(BlockRecord));
        header.channelCount = channelCount;
        header.taskOffset = AlignUp(header.channelOffset + header.channelCount * sizeof(ChannelRecord));
        header.taskCount = taskCount;
        header.barrierOffset = AlignUp(header.taskOffset + taskCount * sizeof(TaskRecord));
        header.fileSize = header.barrierOffset + maxBarrierCount * sizeof(uint32_t);
        bytes.resize(static_cast<size_t>(header.fileSize), 0);
        BinaryEncodeOutput output{
            bytes, static_cast<size_t>(header.taskOffset), static_cast<size_t>(header.barrierOffset)};

        for (size_t blockIndex = 0; blockIndex < cores->size(); ++blockIndex) {
            const auto& core = (*cores)[blockIndex];
            BlockRecord block;
            block.blockIdx = NumberOr<uint32_t>(core, "blockIdx", std::numeric_limits<uint32_t>::max());
            if (!EncodeTaskArray(core, "scalarTasks", block.scalarFirstTask, block.scalarTaskCount, output)
                || !EncodeTaskArray(core, "mte2Tasks", block.mte2FirstTask, block.mte2TaskCount, output)
                || !EncodeTaskArray(core, "mte3Tasks", block.mte3FirstTask, block.mte3TaskCount, output)) {
                return false;
            }
            const size_t offset = static_cast<size_t>(header.blockOffset) + blockIndex * sizeof(BlockRecord);
            std::memcpy(bytes.data() + offset, &block, sizeof(block));
        }

        if (channelArray != content.end()) {
            for (size_t channelIndex = 0; channelIndex < channelArray->size(); ++channelIndex) {
                const auto& channelJson = (*channelArray)[channelIndex];
                ChannelRecord channel;
                channel.queueId = NumberOr<uint64_t>(channelJson, "queueId", 0);
                if (channel.queueId == 0) {
                    return false;
                }
                channel.channelHandle = NumberOr<uint64_t>(channelJson, "channelHandle", 0);
                channel.peerRank = NumberOr<uint32_t>(channelJson, "peerRank", std::numeric_limits<uint32_t>::max());
                channel.channelIndex = NumberOr<uint32_t>(channelJson, "channelIndex", 0);
                channel.portNum = NumberOr<uint32_t>(channelJson, "portNum", 1);
                channel.submittedSeq = NumberOr<uint64_t>(channelJson, "submittedSeq", 0);
                if (!EncodeTaskArray(channelJson, "tasks", channel.firstTask, channel.taskCount, output)) {
                    return false;
                }
                const size_t offset = static_cast<size_t>(header.channelOffset) + channelIndex * sizeof(ChannelRecord);
                std::memcpy(bytes.data() + offset, &channel, sizeof(channel));
            }
        }

        header.barrierCount = output.barrierCount;
        header.fileSize = header.barrierOffset + output.barrierCount * sizeof(uint32_t);
        bytes.resize(static_cast<size_t>(header.fileSize));
        std::memcpy(bytes.data(), &header, sizeof(Header));
        return bytes.size() == header.fileSize;
    }

} // namespace detail

inline bool Encode(
    const nlohmann::json& content, std::vector<uint8_t>& bytes, uint64_t sourceJsonSize = 0,
    uint64_t sourceJsonMtimeNs = 0) noexcept
{
    try {
        return detail::EncodeUnchecked(content, bytes, sourceJsonSize, sourceJsonMtimeNs);
    } catch (...) {
        bytes.clear();
        return false;
    }
}

} // namespace AivSnapshotBinaryV3

#endif // HCCL_VM_AIV_SNAPSHOT_BINARY_FORMAT_V3_H
