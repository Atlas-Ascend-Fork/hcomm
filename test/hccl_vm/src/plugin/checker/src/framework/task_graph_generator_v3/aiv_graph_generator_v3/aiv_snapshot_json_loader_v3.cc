/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aiv_snapshot_json_loader_v3.h"

#include <array>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <nlohmann_json/json.hpp>
#include <sstream>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "aiv_snapshot_binary_format_v3.h"
#include "sim_common_api.h"
#include "sim_log.h"

namespace HcclSim {
namespace TaskGraphGeneratorV3 {
    namespace {
        using Json = nlohmann::json;

        constexpr const char* AIV_TASK_FILE_PREFIX = "hcclvm_aiv_device";
        constexpr const char* AIV_TASK_FILE_LAUNCH_MARKER = "_launch";
        constexpr const char* AIV_TASK_FILE_SUFFIX = "_task.json";

        bool FileExists(const std::string& path)
        {
            struct stat st {};
            return stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);
        }

        void SetError(std::string& errorMessage, const std::string& message) { errorMessage = message; }

        void NormalizeSnapshotUrmaQueueIds(AivRuntimeTaskSnapshotV3& snapshot);

        std::string ResolveAivTaskFilePath(DeviceId deviceId, uint64_t launchIndex)
        {
            namespace fs = std::filesystem;
            const fs::path dataDir = InstallPath::ResolveToInstallRoot("data");

            return (dataDir
                    / (std::string(AIV_TASK_FILE_PREFIX) + std::to_string(deviceId) + AIV_TASK_FILE_LAUNCH_MARKER
                       + std::to_string(launchIndex) + AIV_TASK_FILE_SUFFIX))
                .string();
        }

        std::string ResolveAivTaskBinaryFilePath(DeviceId deviceId, uint64_t launchIndex)
        {
            std::string filePath = ResolveAivTaskFilePath(deviceId, launchIndex);
            filePath.replace(filePath.size() - 5U, 5U, ".bin");
            return filePath;
        }

        class MappedFile {
        public:
            MappedFile() = default;
            ~MappedFile()
            {
                if (data_ != MAP_FAILED) {
                    munmap(data_, size_);
                }
            }
            MappedFile(const MappedFile&) = delete;
            MappedFile& operator=(const MappedFile&) = delete;

            bool Open(const std::string& filePath)
            {
                const int fd = open(filePath.c_str(), O_RDONLY);
                if (fd < 0) {
                    return false;
                }
                struct stat st {};
                if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) {
                    close(fd);
                    return false;
                }
                size_ = static_cast<size_t>(st.st_size);
                data_ = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
                close(fd);
                return data_ != MAP_FAILED;
            }

            const char* Data() const { return static_cast<const char*>(data_); }
            size_t Size() const { return size_; }

        private:
            void* data_{MAP_FAILED};
            size_t size_{0};
        };

        class AivSnapshotSaxHandler final : public nlohmann::json_sax<Json> {
        public:
            explicit AivSnapshotSaxHandler(AivRuntimeTaskSnapshotV3& snapshot) : snapshot_(snapshot)
            {
                frames_.reserve(16);
            }

            bool null() override { return Primitive(); }
            bool boolean(bool value) override { return Primitive(true, value); }
            bool number_integer(number_integer_t value) override { return Number(value, NumberKind::INTEGER); }
            bool number_unsigned(number_unsigned_t value) override { return Number(value, NumberKind::UNSIGNED); }
            bool number_float(number_float_t value, const string_t&) override
            {
                return Number(value, NumberKind::FLOAT);
            }
            bool string(string_t&) override { return Primitive(); }
            bool binary(binary_t&) override { return Primitive(); }
            bool start_object(std::size_t) override;
            bool key(string_t& value) override;
            bool end_object() override;
            bool start_array(std::size_t) override;
            bool end_array() override;
            template <typename T>
            bool Reserve(std::vector<T>& values, size_t count)
            {
                if (count == static_cast<size_t>(-1)) {
                    return true;
                }
                values.reserve(count);
                return true;
            }
            bool parse_error(std::size_t, const std::string&, const nlohmann::detail::exception&) override
            {
                return false;
            }

            const std::string& Error() const { return errorMessage_; }

        private:
            enum class FrameKind {
                ROOT,
                CORE_ARRAY,
                BLOCK,
                TASK_ARRAY,
                TASK,
                PAYLOAD,
                SLICE,
                TASK_ID_ARRAY,
                CHANNEL_ARRAY,
                CHANNEL,
                IGNORED,
            };
            enum class NumberKind { INTEGER, UNSIGNED, FLOAT };
            enum class SliceKind { SRC, SRC0, SRC1, DST, FLAG_BUFFER, COUNT };
            enum TaskField : uint32_t {
                SRC_PIPE = 1U << 0U,
                DST_PIPE = 1U << 1U,
                PIPE_TYPE = 1U << 2U,
                SYNC_ROUND = 1U << 3U,
            };
            struct SliceState {
                bool isObject{false};
                bool hasUnsignedOffset{false};
            };
            struct Frame {
                FrameKind kind{FrameKind::IGNORED};
                std::string key;
                SliceKind sliceKind{SliceKind::COUNT};
                AivDataSliceV3* slice{nullptr};
                size_t ignoredDepth{0};
            };

            bool Primitive(bool isBoolean = false, bool value = false);
            template <typename T>
            bool Number(T value, NumberKind kind);
            template <typename T, typename U>
            static void Assign(T value, U& target)
            {
                target = static_cast<U>(value);
            }
            bool StartTask(const std::string& pipeName);
            bool StartSlice(const std::string& fieldName);
            bool FinishTask();
            bool CheckSlice(SliceKind kind, const char* fieldName, bool requireVirtualAddr);
            void PushIgnored();
            bool PopIgnored();
            bool Fail(const std::string& message);

            AivRuntimeTaskSnapshotV3& snapshot_;
            std::vector<Frame> frames_;
            AivRuntimeBlockSnapshotV3* currentBlock_{nullptr};
            AivRuntimeUrmaChannelV3* currentChannel_{nullptr};
            AivRuntimeTaskV3* currentTask_{nullptr};
            std::array<SliceState, static_cast<size_t>(SliceKind::COUNT)> sliceStates_{};
            AivDataSliceV3 src0Scratch_{};
            AivDataSliceV3 dstScratch_{};
            uint32_t presentTaskFields_{0};
            bool hasAivCores_{false};
            bool valid_{true};
            std::string errorMessage_;
        };

        bool AivSnapshotSaxHandler::Fail(const std::string& message)
        {
            if (errorMessage_.empty()) {
                errorMessage_ = message;
            }
            valid_ = false;
            return false;
        }

        void AivSnapshotSaxHandler::PushIgnored()
        {
            Frame frame;
            frame.kind = FrameKind::IGNORED;
            frame.ignoredDepth = 1;
            frames_.push_back(std::move(frame));
        }

        bool AivSnapshotSaxHandler::PopIgnored()
        {
            Frame& frame = frames_.back();
            if (--frame.ignoredDepth == 0) {
                frames_.pop_back();
            }
            return valid_;
        }

        bool AivSnapshotSaxHandler::StartTask(const std::string& pipeName)
        {
            std::vector<AivRuntimeTaskV3>* tasks = nullptr;
            if (currentChannel_ != nullptr && pipeName == "tasks") {
                tasks = &currentChannel_->tasks;
            } else if (currentBlock_ != nullptr && pipeName == "scalarTasks") {
                tasks = &currentBlock_->scalarTasks;
            } else if (currentBlock_ != nullptr && pipeName == "mte2Tasks") {
                tasks = &currentBlock_->mte2Tasks;
            } else if (currentBlock_ != nullptr && pipeName == "mte3Tasks") {
                tasks = &currentBlock_->mte3Tasks;
            }
            if (tasks == nullptr) {
                return Fail("runtime task is not object");
            }

            tasks->emplace_back();
            currentTask_ = &tasks->back();
            currentTask_->taskId = std::numeric_limits<uint32_t>::max();
            currentTask_->blockId = std::numeric_limits<uint32_t>::max();
            currentTask_->curPipe = std::numeric_limits<uint32_t>::max();
            sliceStates_ = {};
            src0Scratch_ = AivDataSliceV3{};
            dstScratch_ = AivDataSliceV3{};
            presentTaskFields_ = 0;
            Frame frame;
            frame.kind = FrameKind::TASK;
            frames_.push_back(std::move(frame));
            return valid_;
        }

        bool AivSnapshotSaxHandler::StartSlice(const std::string& fieldName)
        {
            SliceKind kind = SliceKind::COUNT;
            AivDataSliceV3* slice = nullptr;
            if (fieldName == "src") {
                kind = SliceKind::SRC;
                slice = &currentTask_->src;
            } else if (fieldName == "src0") {
                kind = SliceKind::SRC0;
                slice = &src0Scratch_;
            } else if (fieldName == "src1") {
                kind = SliceKind::SRC1;
                slice = &currentTask_->src1;
            } else if (fieldName == "dst") {
                kind = SliceKind::DST;
                slice = &dstScratch_;
            } else if (fieldName == "flagBuffer") {
                kind = SliceKind::FLAG_BUFFER;
                slice = &currentTask_->flagBuffer;
            } else {
                return false;
            }

            *slice = AivDataSliceV3{};
            SliceState& state = sliceStates_[static_cast<size_t>(kind)];
            state = SliceState{};
            state.isObject = true;
            Frame frame;
            frame.kind = FrameKind::SLICE;
            frame.key = fieldName;
            frame.sliceKind = kind;
            frame.slice = slice;
            frames_.push_back(std::move(frame));
            return true;
        }

        bool AivSnapshotSaxHandler::start_object(std::size_t)
        {
            if (frames_.empty()) {
                Frame frame;
                frame.kind = FrameKind::ROOT;
                frames_.push_back(std::move(frame));
                return valid_;
            }

            Frame& parent = frames_.back();
            if (parent.kind == FrameKind::IGNORED) {
                ++parent.ignoredDepth;
                return valid_;
            }
            const FrameKind parentKind = parent.kind;
            const std::string parentKey = parent.key;
            switch (parentKind) {
                case FrameKind::ROOT:
                    if (parentKey == "aivCores") {
                        return Fail("missing array field: aivCores");
                    }
                    if (parentKey == "urmaChannels") {
                        return Fail("urmaChannels is not an array");
                    }
                    PushIgnored();
                    return valid_;
                case FrameKind::CORE_ARRAY:
                    snapshot_.blocks.emplace_back();
                    currentBlock_ = &snapshot_.blocks.back();
                    currentBlock_->blockIdx = std::numeric_limits<uint32_t>::max();
                    {
                        Frame frame;
                        frame.kind = FrameKind::BLOCK;
                        frames_.push_back(std::move(frame));
                    }
                    return valid_;
                case FrameKind::TASK_ARRAY:
                    return StartTask(parentKey);
                case FrameKind::CHANNEL_ARRAY:
                    snapshot_.urmaChannels.emplace_back();
                    currentChannel_ = &snapshot_.urmaChannels.back();
                    {
                        Frame frame;
                        frame.kind = FrameKind::CHANNEL;
                        frames_.push_back(std::move(frame));
                    }
                    return valid_;
                case FrameKind::TASK:
                    if (parentKey == "payload") {
                        Frame frame;
                        frame.kind = FrameKind::PAYLOAD;
                        frames_.push_back(std::move(frame));
                    } else {
                        PushIgnored();
                    }
                    return valid_;
                case FrameKind::PAYLOAD:
                    if (!StartSlice(parentKey)) {
                        PushIgnored();
                    }
                    return valid_;
                case FrameKind::BLOCK:
                    if (parentKey == "scalarTasks" || parentKey == "mte2Tasks" || parentKey == "mte3Tasks") {
                        return Fail("runtime task array is not array");
                    }
                    PushIgnored();
                    return valid_;
                case FrameKind::CHANNEL:
                    if (parentKey == "tasks") {
                        return Fail("runtime task array is not array");
                    }
                    PushIgnored();
                    return valid_;
                default:
                    PushIgnored();
                    return valid_;
            }
        }

        bool AivSnapshotSaxHandler::key(string_t& value)
        {
            if (!frames_.empty() && frames_.back().kind != FrameKind::IGNORED) {
                frames_.back().key = value;
            }
            return valid_;
        }

        bool AivSnapshotSaxHandler::end_object()
        {
            if (frames_.empty()) {
                return Fail("AIV snapshot root is not object");
            }
            const FrameKind kind = frames_.back().kind;
            if (kind == FrameKind::IGNORED) {
                return PopIgnored();
            }
            switch (kind) {
                case FrameKind::ROOT:
                    if (!hasAivCores_) {
                        return Fail("missing array field: aivCores");
                    }
                    NormalizeSnapshotUrmaQueueIds(snapshot_);
                    frames_.pop_back();
                    return valid_;
                case FrameKind::BLOCK:
                    currentBlock_ = nullptr;
                    frames_.pop_back();
                    return valid_;
                case FrameKind::TASK:
                    if (!FinishTask()) {
                        return false;
                    }
                    currentTask_ = nullptr;
                    frames_.pop_back();
                    return valid_;
                case FrameKind::CHANNEL:
                    if (currentChannel_->queueId == 0) {
                        return Fail("urmaChannels entry has an invalid queueId (0)");
                    }
                    currentChannel_ = nullptr;
                    frames_.pop_back();
                    return valid_;
                case FrameKind::PAYLOAD:
                case FrameKind::SLICE:
                    frames_.pop_back();
                    return valid_;
                default:
                    return Fail("unexpected object in AIV snapshot");
            }
        }

        bool AivSnapshotSaxHandler::start_array(std::size_t elements)
        {
            if (frames_.empty()) {
                return Fail("AIV snapshot root is not object");
            }
            Frame& parent = frames_.back();
            if (parent.kind == FrameKind::IGNORED) {
                ++parent.ignoredDepth;
                return valid_;
            }
            const FrameKind parentKind = parent.kind;
            const std::string parentKey = parent.key;
            Frame frame;
            switch (parentKind) {
                case FrameKind::ROOT:
                    if (parentKey == "aivCores") {
                        if (!Reserve(snapshot_.blocks, elements)) {
                            return false;
                        }
                        hasAivCores_ = true;
                        frame.kind = FrameKind::CORE_ARRAY;
                    } else if (parentKey == "urmaChannels") {
                        if (!Reserve(snapshot_.urmaChannels, elements)) {
                            return false;
                        }
                        frame.kind = FrameKind::CHANNEL_ARRAY;
                    } else {
                        PushIgnored();
                        return valid_;
                    }
                    break;
                case FrameKind::BLOCK:
                    if (parentKey == "scalarTasks") {
                        if (!Reserve(currentBlock_->scalarTasks, elements)) {
                            return false;
                        }
                    } else if (parentKey == "mte2Tasks") {
                        if (!Reserve(currentBlock_->mte2Tasks, elements)) {
                            return false;
                        }
                    } else if (parentKey == "mte3Tasks") {
                        if (!Reserve(currentBlock_->mte3Tasks, elements)) {
                            return false;
                        }
                    } else {
                        PushIgnored();
                        return valid_;
                    }
                    frame.kind = FrameKind::TASK_ARRAY;
                    frame.key = parentKey;
                    break;
                case FrameKind::CHANNEL:
                    if (parentKey != "tasks") {
                        PushIgnored();
                        return valid_;
                    }
                    if (!Reserve(currentChannel_->tasks, elements)) {
                        return false;
                    }
                    frame.kind = FrameKind::TASK_ARRAY;
                    frame.key = parentKey;
                    break;
                case FrameKind::PAYLOAD:
                    if (parentKey != "barrierGroupTaskIds") {
                        PushIgnored();
                        return valid_;
                    }
                    if (!Reserve(currentTask_->barrierGroupTaskIds, elements)) {
                        return false;
                    }
                    frame.kind = FrameKind::TASK_ID_ARRAY;
                    break;
                case FrameKind::CORE_ARRAY:
                    return Fail("AIV core entry is not object");
                case FrameKind::TASK_ARRAY:
                    return Fail("runtime task is not object");
                case FrameKind::CHANNEL_ARRAY:
                    return Fail("urmaChannels entry is not an object");
                case FrameKind::TASK:
                    if (parentKey == "payload") {
                        return Fail("payload is not object");
                    }
                    PushIgnored();
                    return valid_;
                default:
                    PushIgnored();
                    return valid_;
            }
            frames_.push_back(std::move(frame));
            return valid_;
        }

        bool AivSnapshotSaxHandler::end_array()
        {
            if (frames_.empty()) {
                return Fail("unexpected array end in AIV snapshot");
            }
            if (frames_.back().kind == FrameKind::IGNORED) {
                return PopIgnored();
            }
            const FrameKind kind = frames_.back().kind;
            if (kind != FrameKind::CORE_ARRAY && kind != FrameKind::TASK_ARRAY && kind != FrameKind::TASK_ID_ARRAY
                && kind != FrameKind::CHANNEL_ARRAY) {
                return Fail("unexpected array in AIV snapshot");
            }
            frames_.pop_back();
            return valid_;
        }

        bool AivSnapshotSaxHandler::Primitive(bool isBoolean, bool value)
        {
            if (frames_.empty()) {
                return Fail("AIV snapshot root is not object");
            }
            Frame& frame = frames_.back();
            if (frame.kind == FrameKind::IGNORED) {
                return valid_;
            }
            const std::string& key = frame.key;
            switch (frame.kind) {
                case FrameKind::ROOT:
                    if (key == "aivCores") {
                        return Fail("missing array field: aivCores");
                    }
                    if (key == "urmaChannels") {
                        return Fail("urmaChannels is not an array");
                    }
                    return valid_;
                case FrameKind::CORE_ARRAY:
                    return Fail("AIV core entry is not object");
                case FrameKind::TASK_ARRAY:
                    return Fail("runtime task is not object");
                case FrameKind::CHANNEL_ARRAY:
                    return Fail("urmaChannels entry is not an object");
                case FrameKind::BLOCK:
                    if (key == "scalarTasks" || key == "mte2Tasks" || key == "mte3Tasks") {
                        return Fail("runtime task array is not array");
                    }
                    return valid_;
                case FrameKind::CHANNEL:
                    if (key == "tasks") {
                        return Fail("runtime task array is not array");
                    }
                    return valid_;
                case FrameKind::TASK:
                    return key == "payload" ? Fail("payload is not object") : valid_;
                case FrameKind::PAYLOAD:
                    if (key == "clearAfter" && isBoolean) {
                        currentTask_->clearAfter = value;
                    } else if (key == "src" || key == "src0" || key == "src1" || key == "dst" || key == "flagBuffer") {
                        SliceKind kind = key == "src"  ? SliceKind::SRC :
                                         key == "src0" ? SliceKind::SRC0 :
                                         key == "src1" ? SliceKind::SRC1 :
                                         key == "dst"  ? SliceKind::DST :
                                                         SliceKind::FLAG_BUFFER;
                        sliceStates_[static_cast<size_t>(kind)] = SliceState{};
                    }
                    return valid_;
                case FrameKind::SLICE:
                    if (key == "offset") {
                        sliceStates_[static_cast<size_t>(frame.sliceKind)].hasUnsignedOffset = false;
                    }
                    return valid_;
                default:
                    return valid_;
            }
        }

        template <typename T>
        bool AivSnapshotSaxHandler::Number(T value, NumberKind kind)
        {
            if (frames_.empty()) {
                return Fail("AIV snapshot root is not object");
            }
            Frame& frame = frames_.back();
            if (frame.kind == FrameKind::IGNORED) {
                return valid_;
            }
            const std::string& key = frame.key;
            switch (frame.kind) {
                case FrameKind::ROOT:
                    if (key == "aivCores") {
                        return Fail("missing array field: aivCores");
                    }
                    if (key == "urmaChannels") {
                        return Fail("urmaChannels is not an array");
                    }
                    if (key == "rank") {
                        Assign(value, snapshot_.rankId);
                    } else if (key == "deviceId") {
                        Assign(value, snapshot_.deviceId);
                    } else if (key == "commId") {
                        Assign(value, snapshot_.commId);
                    } else if (key == "launchIndex") {
                        Assign(value, snapshot_.launchIndex);
                    } else if (key == "rankSize") {
                        Assign(value, snapshot_.rankSize);
                    } else if (key == "inBufferSize") {
                        Assign(value, snapshot_.inBufferSize);
                    } else if (key == "outBufferSize") {
                        Assign(value, snapshot_.outBufferSize);
                    } else if (key == "cclBufferSize") {
                        Assign(value, snapshot_.cclBufferSize);
                    } else if (key == "aivCommInfoSize") {
                        Assign(value, snapshot_.aivCommInfoSize);
                    } else if (key == "ubBufferSize") {
                        Assign(value, snapshot_.ubBufferSize);
                    }
                    return valid_;
                case FrameKind::CORE_ARRAY:
                    return Fail("AIV core entry is not object");
                case FrameKind::TASK_ARRAY:
                    return Fail("runtime task is not object");
                case FrameKind::CHANNEL_ARRAY:
                    return Fail("urmaChannels entry is not an object");
                case FrameKind::BLOCK:
                    if (key == "scalarTasks" || key == "mte2Tasks" || key == "mte3Tasks") {
                        return Fail("runtime task array is not array");
                    }
                    if (key == "blockIdx") {
                        Assign(value, currentBlock_->blockIdx);
                    }
                    return valid_;
                case FrameKind::CHANNEL:
                    if (key == "tasks") {
                        return Fail("runtime task array is not array");
                    }
                    if (key == "queueId") {
                        Assign(value, currentChannel_->queueId);
                    } else if (key == "channelHandle") {
                        Assign(value, currentChannel_->channelHandle);
                    } else if (key == "peerRank") {
                        Assign(value, currentChannel_->peerRank);
                    } else if (key == "channelIndex") {
                        Assign(value, currentChannel_->channelIndex);
                    } else if (key == "portNum") {
                        Assign(value, currentChannel_->portNum);
                    } else if (key == "submittedSeq") {
                        Assign(value, currentChannel_->submittedSeq);
                    }
                    return valid_;
                case FrameKind::TASK:
                    if (key == "payload") {
                        return Fail("payload is not object");
                    }
                    if (key == "taskType") {
                        Assign(value, currentTask_->taskType);
                    } else if (key == "taskId") {
                        Assign(value, currentTask_->taskId);
                    } else if (key == "rankId") {
                        Assign(value, currentTask_->rankId);
                    } else if (key == "blockId") {
                        Assign(value, currentTask_->blockId);
                    } else if (key == "curPipe") {
                        Assign(value, currentTask_->curPipe);
                    } else if (key == "deviceId") {
                        Assign(value, currentTask_->deviceId);
                    } else if (key == "commId") {
                        Assign(value, currentTask_->commId);
                    } else if (key == "urmaChannelQueueId") {
                        Assign(value, currentTask_->urmaChannelQueueId);
                    }
                    return valid_;
                default:
                    break;
            }

            if (frame.kind == FrameKind::TASK_ID_ARRAY) {
                if (kind == NumberKind::UNSIGNED) {
                    currentTask_->barrierGroupTaskIds.push_back(static_cast<uint32_t>(value));
                }
                return valid_;
            }
            if (frame.kind == FrameKind::SLICE) {
                if (key == "offset") {
                    SliceState& state = sliceStates_[static_cast<size_t>(frame.sliceKind)];
                    state.hasUnsignedOffset = kind == NumberKind::UNSIGNED;
                    if (state.hasUnsignedOffset) {
                        Assign(value, frame.slice->offset);
                    }
                } else if (key == "bufferType") {
                    Assign(value, frame.slice->type);
                } else if (key == "deviceId") {
                    Assign(value, frame.slice->deviceId);
                } else if (key == "virtualAddr") {
                    Assign(value, frame.slice->virtualAddr);
                } else if (key == "size") {
                    Assign(value, frame.slice->size);
                }
                return valid_;
            }
            if (frame.kind != FrameKind::PAYLOAD) {
                return valid_;
            }

            if (key == "pairTaskId") {
                Assign(value, currentTask_->pairTaskId);
            } else if (key == "dataType") {
                Assign(value, currentTask_->dataType);
            } else if (key == "reduceOp") {
                Assign(value, currentTask_->reduceOp);
            } else if (key == "srcPipe") {
                Assign(value, currentTask_->srcPipe);
                presentTaskFields_ |= TaskField::SRC_PIPE;
            } else if (key == "dstPipe") {
                Assign(value, currentTask_->dstPipe);
                presentTaskFields_ |= TaskField::DST_PIPE;
            } else if (key == "eventId") {
                Assign(value, currentTask_->eventId);
            } else if (key == "pipeType") {
                Assign(value, currentTask_->pipeType);
                presentTaskFields_ |= TaskField::PIPE_TYPE;
            } else if (key == "syncRound") {
                Assign(value, currentTask_->syncRound);
                presentTaskFields_ |= TaskField::SYNC_ROUND;
            } else if (key == "targetRank") {
                Assign(value, currentTask_->targetRank);
            } else if (key == "flagValue") {
                Assign(value, currentTask_->flagValue);
            } else if (key == "value") {
                Assign(value, currentTask_->urmaValue);
            } else if (key == "valueSize") {
                Assign(value, currentTask_->urmaValueSize);
            } else if (key == "channelHandle") {
                Assign(value, currentTask_->channelHandle);
            } else if (key == "src" || key == "src0" || key == "src1" || key == "dst" || key == "flagBuffer") {
                SliceKind sliceKind = key == "src"  ? SliceKind::SRC :
                                      key == "src0" ? SliceKind::SRC0 :
                                      key == "src1" ? SliceKind::SRC1 :
                                      key == "dst"  ? SliceKind::DST :
                                                      SliceKind::FLAG_BUFFER;
                sliceStates_[static_cast<size_t>(sliceKind)] = SliceState{};
            }
            return valid_;
        }

        bool AivSnapshotSaxHandler::CheckSlice(SliceKind kind, const char* fieldName, bool requireVirtualAddr)
        {
            const SliceState& state = sliceStates_[static_cast<size_t>(kind)];
            if (!state.isObject) {
                return Fail(std::string("missing object field: ") + fieldName);
            }
            if (!state.hasUnsignedOffset) {
                return Fail(std::string("missing logical offset field: ") + fieldName);
            }
            const AivDataSliceV3* slice = nullptr;
            switch (kind) {
                case SliceKind::SRC:
                    slice = &currentTask_->src;
                    break;
                case SliceKind::SRC0:
                    slice = &src0Scratch_;
                    break;
                case SliceKind::SRC1:
                    slice = &currentTask_->src1;
                    break;
                case SliceKind::DST:
                    slice = &dstScratch_;
                    break;
                case SliceKind::FLAG_BUFFER:
                    slice = &currentTask_->flagBuffer;
                    break;
                default:
                    return Fail(std::string("missing object field: ") + fieldName);
            }
            if (requireVirtualAddr && slice->virtualAddr == 0) {
                return Fail(std::string("missing or zero virtualAddr field: ") + fieldName);
            }
            return true;
        }

        bool AivSnapshotSaxHandler::FinishTask()
        {
            switch (currentTask_->taskType) {
                case AivRuntimeTaskTypeV3::MEM_COPY:
                    if (!CheckSlice(SliceKind::SRC, "src", true) || !CheckSlice(SliceKind::DST, "dst", true)) {
                        return false;
                    }
                    currentTask_->dst = dstScratch_;
                    return true;
                case AivRuntimeTaskTypeV3::REDUCE:
                    if (!CheckSlice(SliceKind::SRC, "src", true) || !CheckSlice(SliceKind::DST, "dst", true)) {
                        return false;
                    }
                    currentTask_->dst = dstScratch_;
                    return true;
                case AivRuntimeTaskTypeV3::COMPUTE:
                    if (!CheckSlice(SliceKind::SRC0, "src0", true) || !CheckSlice(SliceKind::SRC1, "src1", true)
                        || !CheckSlice(SliceKind::DST, "dst", true)) {
                        return false;
                    }
                    currentTask_->src = src0Scratch_;
                    currentTask_->dst = dstScratch_;
                    return true;
                case AivRuntimeTaskTypeV3::SET_FLAG:
                case AivRuntimeTaskTypeV3::WAIT_FLAG:
                    if ((presentTaskFields_ & TaskField::SRC_PIPE) == 0) {
                        currentTask_->srcPipe = std::numeric_limits<uint32_t>::max();
                    }
                    if ((presentTaskFields_ & TaskField::DST_PIPE) == 0) {
                        currentTask_->dstPipe = std::numeric_limits<uint32_t>::max();
                    }
                    return true;
                case AivRuntimeTaskTypeV3::PIPE_BARRIER:
                    if ((presentTaskFields_ & TaskField::PIPE_TYPE) == 0) {
                        currentTask_->pipeType = std::numeric_limits<uint32_t>::max();
                    }
                    return true;
                case AivRuntimeTaskTypeV3::SYNC_ALL:
                    if ((presentTaskFields_ & TaskField::SYNC_ROUND) == 0) {
                        currentTask_->syncRound = std::numeric_limits<uint32_t>::max();
                    }
                    return true;
                case AivRuntimeTaskTypeV3::SEND_FLAG:
                case AivRuntimeTaskTypeV3::RECV_FLAG:
                    return CheckSlice(SliceKind::FLAG_BUFFER, "flagBuffer", false);
                case AivRuntimeTaskTypeV3::TRANS_VALUE:
                    if (!CheckSlice(SliceKind::DST, "dst", true)) {
                        return false;
                    }
                    currentTask_->urmaDst = dstScratch_;
                    return true;
                case AivRuntimeTaskTypeV3::COMMIT_START:
                case AivRuntimeTaskTypeV3::COMMIT_END:
                case AivRuntimeTaskTypeV3::DRAIN_START:
                case AivRuntimeTaskTypeV3::DRAIN_END:
                    return true;
                default:
                    return Fail(
                        "unsupported AIV runtime task type: "
                        + std::to_string(static_cast<uint32_t>(currentTask_->taskType)));
            }
        }

        void NormalizeSnapshotUrmaQueueIds(AivRuntimeTaskSnapshotV3& snapshot)
        {
            if (snapshot.urmaChannels.empty()) {
                return;
            }
            std::map<uint64_t, uint64_t> queueIdByHandle;
            for (const auto& channel : snapshot.urmaChannels) {
                queueIdByHandle[channel.channelHandle] = channel.queueId;
            }
            auto stampQueueId = [&queueIdByHandle](AivRuntimeTaskV3& task) {
                if (task.channelHandle == 0) {
                    return;
                }
                const auto iter = queueIdByHandle.find(task.channelHandle);
                if (iter != queueIdByHandle.end()) {
                    task.urmaChannelQueueId = iter->second;
                }
            };
            for (auto& block : snapshot.blocks) {
                for (auto& task : block.scalarTasks) {
                    stampQueueId(task);
                }
            }
            for (auto& channel : snapshot.urmaChannels) {
                for (auto& task : channel.tasks) {
                    stampQueueId(task);
                    if (task.urmaChannelQueueId == std::numeric_limits<uint64_t>::max()) {
                        task.urmaChannelQueueId = channel.queueId;
                    }
                }
            }
        }

        bool ConsumeBinaryTable(
            uint64_t offset, uint64_t count, uint64_t recordSize, uint64_t fileSize, uint64_t& expectedOffset)
        {
            if (expectedOffset > std::numeric_limits<uint64_t>::max() - 7U) {
                return false;
            }
            const uint64_t alignedOffset = (expectedOffset + 7U) & ~uint64_t{7U};
            if (offset != alignedOffset || offset > fileSize) {
                return false;
            }
            if (count > (fileSize - offset) / recordSize) {
                return false;
            }
            expectedOffset = offset + count * recordSize;
            return true;
        }

        AivDataSliceV3 RestoreSlice(const AivSnapshotBinaryV3::SliceRecord& record)
        {
            AivDataSliceV3 slice;
            slice.type = static_cast<AivBufferTypeV3>(record.bufferType);
            slice.deviceId = record.deviceId;
            slice.offset = record.offset;
            slice.virtualAddr = record.virtualAddr;
            slice.size = record.size;
            return slice;
        }

        bool ValidateBinaryTask(const AivSnapshotBinaryV3::TaskRecord& record)
        {
            if (record.clearAfter > 1U) {
                return false;
            }
            switch (static_cast<AivRuntimeTaskTypeV3>(record.taskType)) {
                case AivRuntimeTaskTypeV3::MEM_COPY:
                case AivRuntimeTaskTypeV3::REDUCE:
                    return record.src.virtualAddr != 0 && record.dst.virtualAddr != 0;
                case AivRuntimeTaskTypeV3::COMPUTE:
                    return record.src.virtualAddr != 0 && record.src1.virtualAddr != 0 && record.dst.virtualAddr != 0;
                case AivRuntimeTaskTypeV3::TRANS_VALUE:
                    return record.urmaDst.virtualAddr != 0;
                case AivRuntimeTaskTypeV3::SET_FLAG:
                case AivRuntimeTaskTypeV3::WAIT_FLAG:
                case AivRuntimeTaskTypeV3::PIPE_BARRIER:
                case AivRuntimeTaskTypeV3::SYNC_ALL:
                case AivRuntimeTaskTypeV3::SEND_FLAG:
                case AivRuntimeTaskTypeV3::RECV_FLAG:
                case AivRuntimeTaskTypeV3::COMMIT_START:
                case AivRuntimeTaskTypeV3::COMMIT_END:
                case AivRuntimeTaskTypeV3::DRAIN_START:
                case AivRuntimeTaskTypeV3::DRAIN_END:
                    return true;
                default:
                    return false;
            }
        }

        struct BinaryRestoreContext {
            const char* tasks{nullptr};
            uint64_t taskCount{0};
            const char* barrierIds{nullptr};
            uint64_t barrierBytes{0};
            uint64_t nextTask{0};
            uint64_t nextBarrierOffset{0};
        };

        bool RestoreBinaryTaskRange(
            uint64_t firstTask, uint64_t taskCount, BinaryRestoreContext& context,
            std::vector<AivRuntimeTaskV3>& output)
        {
            if (firstTask != context.nextTask || firstTask > context.taskCount
                || taskCount > context.taskCount - firstTask) {
                return false;
            }
            output.reserve(static_cast<size_t>(taskCount));
            for (uint64_t index = 0; index < taskCount; ++index) {
                AivSnapshotBinaryV3::TaskRecord record;
                std::memcpy(&record, context.tasks + (firstTask + index) * sizeof(record), sizeof(record));
                if (!ValidateBinaryTask(record) || record.barrierOffset != context.nextBarrierOffset
                    || record.barrierOffset > context.barrierBytes
                    || record.barrierCount > (context.barrierBytes - record.barrierOffset) / sizeof(uint32_t)) {
                    return false;
                }

                output.emplace_back();
                AivRuntimeTaskV3& task = output.back();
                task.taskType = static_cast<AivRuntimeTaskTypeV3>(record.taskType);
                task.taskId = record.taskId;
                task.rankId = record.rankId;
                task.blockId = record.blockId;
                task.curPipe = record.curPipe;
                task.deviceId = record.deviceId;
                task.commId = record.commId;
                task.src = RestoreSlice(record.src);
                task.src1 = RestoreSlice(record.src1);
                task.dst = RestoreSlice(record.dst);
                task.dataType = record.dataType;
                task.reduceOp = record.reduceOp;
                task.srcPipe = record.srcPipe;
                task.dstPipe = record.dstPipe;
                task.eventId = record.eventId;
                task.pipeType = record.pipeType;
                task.syncRound = record.syncRound;
                task.targetRank = record.targetRank;
                task.flagBuffer = RestoreSlice(record.flagBuffer);
                task.flagValue = record.flagValue;
                task.clearAfter = record.clearAfter != 0;
                task.urmaChannelQueueId = record.urmaChannelQueueId;
                task.urmaDst = RestoreSlice(record.urmaDst);
                task.urmaValue = record.urmaValue;
                task.urmaValueSize = record.urmaValueSize;
                task.channelHandle = record.channelHandle;
                task.pairTaskId = record.pairTaskId;
                task.barrierGroupTaskIds.reserve(static_cast<size_t>(record.barrierCount));
                for (uint64_t barrierIndex = 0; barrierIndex < record.barrierCount; ++barrierIndex) {
                    uint32_t taskId = 0;
                    std::memcpy(
                        &taskId, context.barrierIds + record.barrierOffset + barrierIndex * sizeof(uint32_t),
                        sizeof(taskId));
                    task.barrierGroupTaskIds.push_back(taskId);
                }
                context.nextBarrierOffset += record.barrierCount * sizeof(uint32_t);
            }
            context.nextTask += taskCount;
            return true;
        }

        HcclResult RestoreBinarySnapshot(
            const MappedFile& mappedFile, const std::string& binaryPath, DeviceId deviceId, uint64_t launchIndex,
            AivRuntimeTaskSnapshotV3& snapshot, std::string& errorMessage)
        {
            try {
                if (mappedFile.Size() < sizeof(AivSnapshotBinaryV3::Header)) {
                    SetError(errorMessage, "AIV task binary file is shorter than its header: " + binaryPath);
                    return HCCL_E_PARA;
                }
                AivSnapshotBinaryV3::Header header;
                std::memcpy(&header, mappedFile.Data(), sizeof(header));
                if (header.magic != AivSnapshotBinaryV3::kMagic || header.version != AivSnapshotBinaryV3::kVersion
                    || header.headerSize != sizeof(AivSnapshotBinaryV3::Header)
                    || header.endianTag != AivSnapshotBinaryV3::kEndianTag
                    || header.blockRecordSize != sizeof(AivSnapshotBinaryV3::BlockRecord)
                    || header.channelRecordSize != sizeof(AivSnapshotBinaryV3::ChannelRecord)
                    || header.taskRecordSize != sizeof(AivSnapshotBinaryV3::TaskRecord)
                    || header.fileSize != mappedFile.Size()) {
                    SetError(errorMessage, "invalid AIV task binary header: " + binaryPath);
                    return HCCL_E_PARA;
                }
                if (header.launchIndex != launchIndex || header.deviceId != deviceId) {
                    SetError(errorMessage, "AIV task binary identity mismatch: " + binaryPath);
                    return HCCL_E_PARA;
                }

                uint64_t expectedOffset = sizeof(AivSnapshotBinaryV3::Header);
                if (!ConsumeBinaryTable(
                        header.blockOffset, header.blockCount, sizeof(AivSnapshotBinaryV3::BlockRecord),
                        header.fileSize, expectedOffset)
                    || !ConsumeBinaryTable(
                        header.channelOffset, header.channelCount, sizeof(AivSnapshotBinaryV3::ChannelRecord),
                        header.fileSize, expectedOffset)
                    || !ConsumeBinaryTable(
                        header.taskOffset, header.taskCount, sizeof(AivSnapshotBinaryV3::TaskRecord), header.fileSize,
                        expectedOffset)
                    || !ConsumeBinaryTable(
                        header.barrierOffset, header.barrierCount, sizeof(uint32_t), header.fileSize, expectedOffset)
                    || expectedOffset != header.fileSize) {
                    SetError(errorMessage, "invalid AIV task binary table layout: " + binaryPath);
                    return HCCL_E_PARA;
                }

                BinaryRestoreContext context;
                context.tasks = mappedFile.Data() + header.taskOffset;
                context.taskCount = header.taskCount;
                context.barrierIds = mappedFile.Data() + header.barrierOffset;
                context.barrierBytes = header.barrierCount * sizeof(uint32_t);

                AivRuntimeTaskSnapshotV3 restored;
                restored.rankId = header.rankId;
                restored.deviceId = header.deviceId;
                restored.commId = header.commId;
                restored.launchIndex = header.launchIndex;
                restored.rankSize = header.rankSize;
                restored.inBufferSize = header.inBufferSize;
                restored.outBufferSize = header.outBufferSize;
                restored.cclBufferSize = header.cclBufferSize;
                restored.aivCommInfoSize = header.aivCommInfoSize;
                restored.ubBufferSize = header.ubBufferSize;
                restored.blocks.reserve(static_cast<size_t>(header.blockCount));
                restored.urmaChannels.reserve(static_cast<size_t>(header.channelCount));

                for (uint64_t index = 0; index < header.blockCount; ++index) {
                    AivSnapshotBinaryV3::BlockRecord record;
                    std::memcpy(
                        &record, mappedFile.Data() + header.blockOffset + index * sizeof(record), sizeof(record));
                    restored.blocks.emplace_back();
                    AivRuntimeBlockSnapshotV3& block = restored.blocks.back();
                    block.blockIdx = record.blockIdx;
                    if (!RestoreBinaryTaskRange(
                            record.scalarFirstTask, record.scalarTaskCount, context, block.scalarTasks)
                        || !RestoreBinaryTaskRange(record.mte2FirstTask, record.mte2TaskCount, context, block.mte2Tasks)
                        || !RestoreBinaryTaskRange(
                            record.mte3FirstTask, record.mte3TaskCount, context, block.mte3Tasks)) {
                        SetError(errorMessage, "invalid AIV task binary block range: " + binaryPath);
                        return HCCL_E_PARA;
                    }
                }
                for (uint64_t index = 0; index < header.channelCount; ++index) {
                    AivSnapshotBinaryV3::ChannelRecord record;
                    std::memcpy(
                        &record, mappedFile.Data() + header.channelOffset + index * sizeof(record), sizeof(record));
                    if (record.queueId == 0) {
                        SetError(errorMessage, "invalid AIV task binary channel queueId: " + binaryPath);
                        return HCCL_E_PARA;
                    }
                    restored.urmaChannels.emplace_back();
                    AivRuntimeUrmaChannelV3& channel = restored.urmaChannels.back();
                    channel.queueId = record.queueId;
                    channel.channelHandle = record.channelHandle;
                    channel.peerRank = record.peerRank;
                    channel.channelIndex = record.channelIndex;
                    channel.portNum = record.portNum;
                    channel.submittedSeq = record.submittedSeq;
                    if (!RestoreBinaryTaskRange(record.firstTask, record.taskCount, context, channel.tasks)) {
                        SetError(errorMessage, "invalid AIV task binary channel range: " + binaryPath);
                        return HCCL_E_PARA;
                    }
                }
                if (context.nextTask != context.taskCount || context.nextBarrierOffset != context.barrierBytes) {
                    SetError(errorMessage, "AIV task binary contains unreferenced records: " + binaryPath);
                    return HCCL_E_PARA;
                }
                NormalizeSnapshotUrmaQueueIds(restored);
                snapshot = std::move(restored);
                HCCL_VM_INFO(
                    "AIV BIN restore success, deviceId={}, launchIndex={}, blockCount={}, channelCount={}, "
                    "taskCount={}, file={}",
                    deviceId, launchIndex, header.blockCount, header.channelCount, header.taskCount, binaryPath);
                return HCCL_SUCCESS;
            } catch (...) {
                SetError(errorMessage, "failed to restore AIV task binary file: " + binaryPath);
                return HCCL_E_PARA;
            }
        }

    } // namespace

    HcclResult AivSnapshotJsonLoaderV3::LoadByDeviceAndLaunch(
        DeviceId deviceId, uint64_t launchIndex, AivRuntimeTaskSnapshotV3& snapshot, std::string& errorMessage) const
    {
        snapshot = AivRuntimeTaskSnapshotV3{};
        const std::string jsonPath = ResolveAivTaskFilePath(deviceId, launchIndex);
        const std::string binaryPath = ResolveAivTaskBinaryFilePath(deviceId, launchIndex);
        const bool hasBinary = FileExists(binaryPath);
        HCCL_VM_INFO(
            "AIV BIN load enter, deviceId={}, launchIndex={}, binaryExists={}, binaryFile={}", deviceId, launchIndex,
            hasBinary, binaryPath);

        auto parseJson = [&]() {
            std::ifstream ifs(jsonPath.c_str());
            if (!ifs.is_open()) {
                SetError(errorMessage, "failed to open AIV task json file: " + jsonPath);
                return HCCL_E_INTERNAL;
            }
            AivRuntimeTaskSnapshotV3 parsed;
            AivSnapshotSaxHandler handler(parsed);
            if (!Json::sax_parse(ifs, &handler)) {
                if (!handler.Error().empty()) {
                    SetError(errorMessage, handler.Error() + ", file=" + jsonPath);
                } else {
                    SetError(errorMessage, "failed to parse AIV task json file: " + jsonPath);
                }
                return HCCL_E_PARA;
            }
            snapshot = std::move(parsed);
            return HCCL_SUCCESS;
        };
        auto parseBinary = [&](std::string& parseError) {
            HCCL_VM_INFO(
                "AIV BIN parse enter, deviceId={}, launchIndex={}, file={}", deviceId, launchIndex, binaryPath);
            MappedFile mappedFile;
            if (!mappedFile.Open(binaryPath)) {
                SetError(parseError, "failed to mmap AIV task binary file: " + binaryPath);
                return HCCL_E_INTERNAL;
            }
            return RestoreBinarySnapshot(mappedFile, binaryPath, deviceId, launchIndex, snapshot, parseError);
        };

        HcclResult loadResult = HCCL_E_INTERNAL;
        std::string binaryError;
        bool loadedFromBinary = false;
        if (hasBinary) {
            loadResult = parseBinary(binaryError);
            loadedFromBinary = loadResult == HCCL_SUCCESS;
            if (!loadedFromBinary) {
                // BIN 存在时它是唯一数据源：损坏或校验失败直接报错，任何情况下都不探测或读取 JSON。
                HCCL_VM_WARN(
                    "Failed to load AIV task binary snapshot, JSON will not be read, deviceId={}, launchIndex={}, "
                    "binaryFile={}, ret={}, reason={}",
                    deviceId, launchIndex, binaryPath, static_cast<uint32_t>(loadResult), binaryError);
                SetError(errorMessage, binaryError);
                return loadResult;
            }
        }
        if (!loadedFromBinary) {
            // 只有 BIN 不存在时才进入 JSON 兼容路径。
            const bool hasJson = FileExists(jsonPath);
            if (!hasJson) {
                SetError(errorMessage, "AIV task json file does not exist: " + jsonPath);
                return HCCL_E_NOT_FOUND;
            }
            HCCL_VM_WARN(
                "AIV task binary snapshot does not exist, falling back to JSON, deviceId={}, launchIndex={}, "
                "binaryFile={}, jsonFile={}",
                deviceId, launchIndex, binaryPath, jsonPath);
            loadResult = parseJson();
            if (loadResult != HCCL_SUCCESS) {
                return loadResult;
            }
        }

        const std::string& sourcePath = loadedFromBinary ? binaryPath : jsonPath;
        snapshot.filePath = sourcePath;
        if (snapshot.launchIndex != launchIndex) {
            SetError(
                errorMessage, "launchIndex mismatch in AIV task snapshot, file=" + sourcePath + ", expected="
                                  + std::to_string(launchIndex) + ", actual=" + std::to_string(snapshot.launchIndex));
            return HCCL_E_PARA;
        }
        if (snapshot.deviceId != deviceId) {
            SetError(
                errorMessage, "device id mismatch in AIV task snapshot, file=" + sourcePath + ", expected="
                                  + std::to_string(deviceId) + ", actual=" + std::to_string(snapshot.deviceId));
            return HCCL_E_PARA;
        }

        HCCL_VM_INFO(
            "Loaded AIV snapshot, deviceId={}, logicalRankId={}, launchIndex={}, blockCount={}, file={}", deviceId,
            snapshot.rankId, launchIndex, snapshot.blocks.size(), sourcePath);
        return HCCL_SUCCESS;
    }

} // namespace TaskGraphGeneratorV3
} // namespace HcclSim
