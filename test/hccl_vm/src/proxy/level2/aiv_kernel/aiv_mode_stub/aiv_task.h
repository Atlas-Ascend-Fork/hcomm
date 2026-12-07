/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AIV_AIV_TASK_H
#define AIV_AIV_TASK_H

#include <cstdint>
#include <iomanip>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "aiv_mode_stub_base.h"
#include "ascendc_base_stub.h"

namespace AivSim {
using flag_t = int32_t;

// 已有序值不可变：快照按数值落盘，改动会让旧快照被误读。新增类型只能追加。
enum class AivTaskType : uint16_t {
    MEM_COPY = 0,
    REDUCE,
    SET_FLAG,
    WAIT_FLAG,
    PIPE_BARRIER,
    SYNC_ALL,
    SEND_FLAG,
    RECV_FLAG,
    COMPUTE,
    // ---- AIV URMA（Hcomm 层打桩）新增 ----
    TRANS_VALUE,  // WriteValueNbi 的内联写值，挂在 channel 虚拟流
    COMMIT_START, // 提交组激活边界，挂 AIV scalar
    COMMIT_END,   // 提交组完成边界，挂 channel 虚拟流组尾
    DRAIN_START,  // Drain 等待边界，挂 AIV scalar
    DRAIN_END,    // Drain 等待结束，挂 AIV scalar
    INVALID_TYPE,
};

// 当前按仿真桩/接口口径取 8B；若真机确认 16B，只需调整这一处并同步 WriteValueNbi 校验。
constexpr uint32_t AIV_WQE_INLINE_MAX_BYTES = 8U;

// 任意 1~AIV_WQE_INLINE_MAX_BYTES 字节内联值的载体：真机只按字节搬运，不关心具体类型。
template <uint32_t N>
struct AivInlineValue {
    static_assert(N > 0U && N <= AIV_WQE_INLINE_MAX_BYTES, "AivInlineValue width exceeds WQE inline area");
    uint8_t bytes[N]{};
};

// 未挂载到任何 URMA channel 时 curChannelHandle 取该值。
// channel 的唯一标识就是硬件 channel handle（真实下发时本来就是由它定位队列），
// 不再额外维护一个虚拟 queueId。
constexpr uint64_t INVALID_CHANNEL_HANDLE = std::numeric_limits<uint64_t>::max();

std::string GetTypeName(AivTaskType taskType);

class AivTask {
public:
    explicit AivTask(AivTaskType type) : type_(type) {}
    AivTask(
        AivTaskType type, TaskId taskId, RankId rankId, BlockId blockId, AscendC::pipe_t curPipe, uint64_t commId = 0,
        DeviceId deviceId = UINT32_MAX)
        : type_(type),
          taskId_(taskId),
          rankId_(rankId),
          blockId_(blockId),
          curPipe_(curPipe),
          commId_(commId),
          deviceId_(deviceId)
    {}
    virtual ~AivTask() {}
    AivTask(const AivTask&) = delete;
    AivTask& operator=(const AivTask&) = delete;

    virtual uint64_t GetUUID() const { return (static_cast<uint64_t>(rankId_) << 32) | taskId_; }

    // 成对边界的对端任务号（CommitStart<->CommitEnd、DrainStart<->DrainEnd）；非成对任务返回 UINT32_MAX。
    virtual TaskId GetPairTaskId() const { return UINT32_MAX; }

    // 内联值的类型擦除导出：只有 TransValue 会覆写。
    virtual const AivDataSlice* GetInlineValueDst() const { return nullptr; }

    virtual uint32_t ExportInlineValue(uint8_t* out, uint32_t capacity) const
    {
        (void)out;
        (void)capacity;
        return 0U;
    }

    virtual std::string Describe() const
    {
        std::stringstream ss;
        ss << "[" << GetTypeName(type_) << "] "
           << "TaskId=" << taskId_ << ", CommId=" << commId_ << ", RankId=" << rankId_ << ", DeviceId=" << deviceId_
           << ", BlockId=";
        if (blockId_ != UINT32_MAX) {
            ss << blockId_;
        } else {
            ss << "-";
        }
        ss << ", OnPipe=" << AscendC::GetPipeName(curPipe_);
        return ss.str();
    }

    AivTaskType GetTaskType() const { return type_; }
    void SetTaskType(AivTaskType type) { type_ = type; }
    TaskId GetTaskId() const { return taskId_; }
    void SetTaskId(TaskId taskId) { taskId_ = taskId; }
    RankId GetRankId() const { return rankId_; }
    void SetRankId(RankId rankId) { rankId_ = rankId; }
    BlockId GetBlockId() const { return blockId_; }
    void SetBlockId(BlockId blockId) { blockId_ = blockId; }
    AscendC::pipe_t GetCurPipe() const { return curPipe_; }
    void SetCurPipe(AscendC::pipe_t curPipe) { curPipe_ = curPipe; }
    uint64_t GetCommId() const { return commId_; }
    void SetCommId(uint64_t commId) { commId_ = commId; }
    DeviceId GetDeviceId() const { return deviceId_; }
    void SetDeviceId(DeviceId deviceId) { deviceId_ = deviceId; }

private:
    AivTaskType type_{AivTaskType::INVALID_TYPE};

    TaskId taskId_{UINT32_MAX};
    RankId rankId_{UINT32_MAX};
    DeviceId deviceId_{UINT32_MAX};
    uint64_t commId_{0};
    BlockId blockId_{UINT32_MAX};
    AscendC::pipe_t curPipe_{AscendC::pipe_t::PIPE_NONE};
};

class AivTaskMemCopy : public AivTask {
public:
    AivTaskMemCopy(const AivDataSlice& src, const AivDataSlice& dst)
        : AivTask(AivTaskType::MEM_COPY),
          src_(src),
          dst_(dst)
    {}
    ~AivTaskMemCopy() override {}
    AivTaskMemCopy(const AivTaskMemCopy&) = delete;
    AivTaskMemCopy& operator=(const AivTaskMemCopy&) = delete;

    std::string Describe() const override
    {
        std::stringstream ss;
        ss << AivTask::Describe() << ", Src=" << src_.Describe() << ", Dst=" << dst_.Describe();
        return ss.str();
    }

    const AivDataSlice& GetSrc() const { return src_; }
    void SetSrc(const AivDataSlice& src) { src_ = src; }
    const AivDataSlice& GetDst() const { return dst_; }
    void SetDst(const AivDataSlice& dst) { dst_ = dst; }

private:
    AivDataSlice src_{};
    AivDataSlice dst_{};
};

class AivTaskReduce : public AivTask {
public:
    AivTaskReduce(const AivDataSlice& src, const AivDataSlice& dst, uint32_t dataType, uint32_t reduceOp)
        : AivTask(AivTaskType::REDUCE),
          src_(src),
          dst_(dst),
          dataType_(dataType),
          reduceOp_(reduceOp)
    {}
    ~AivTaskReduce() override {}
    AivTaskReduce(const AivTaskReduce&) = delete;
    AivTaskReduce& operator=(const AivTaskReduce&) = delete;

    std::string Describe() const override
    {
        std::stringstream ss;
        ss << AivTask::Describe() << ", Src=" << src_.Describe() << ", Dst=" << dst_.Describe()
           << ", DataType=" << dataType_ << ", ReduceOp=" << GetReduceOpName(static_cast<ReduceOp>(reduceOp_));
        return ss.str();
    }

    const AivDataSlice& GetSrc() const { return src_; }
    void SetSrc(const AivDataSlice& src) { src_ = src; }
    const AivDataSlice& GetDst() const { return dst_; }
    void SetDst(const AivDataSlice& dst) { dst_ = dst; }
    uint32_t GetDataType() const { return dataType_; }
    void SetDataType(uint32_t dataType) { dataType_ = dataType; }
    uint32_t GetReduceOp() const { return reduceOp_; }
    void SetReduceOp(uint32_t reduceOp) { reduceOp_ = reduceOp; }

private:
    AivDataSlice src_{};
    AivDataSlice dst_{};

    uint32_t dataType_{0};
    uint32_t reduceOp_{0};
};

class AivTaskCompute : public AivTask {
public:
    AivTaskCompute(
        const AivDataSlice& src0, const AivDataSlice& src1, const AivDataSlice& dst, uint32_t dataType,
        uint32_t reduceOp)
        : AivTask(AivTaskType::COMPUTE),
          src0_(src0),
          src1_(src1),
          dst_(dst),
          dataType_(dataType),
          reduceOp_(reduceOp)
    {}
    ~AivTaskCompute() override {}
    AivTaskCompute(const AivTaskCompute&) = delete;
    AivTaskCompute& operator=(const AivTaskCompute&) = delete;

    std::string Describe() const override
    {
        std::stringstream ss;
        ss << AivTask::Describe() << ", Src0=" << src0_.Describe() << ", Src1=" << src1_.Describe()
           << ", Dst=" << dst_.Describe() << ", DataType=" << dataType_
           << ", ReduceOp=" << GetReduceOpName(static_cast<ReduceOp>(reduceOp_));
        return ss.str();
    }

    const AivDataSlice& GetSrc0() const { return src0_; }
    void SetSrc0(const AivDataSlice& src0) { src0_ = src0; }
    const AivDataSlice& GetSrc1() const { return src1_; }
    void SetSrc1(const AivDataSlice& src1) { src1_ = src1; }
    const AivDataSlice& GetDst() const { return dst_; }
    void SetDst(const AivDataSlice& dst) { dst_ = dst; }
    uint32_t GetDataType() const { return dataType_; }
    void SetDataType(uint32_t dataType) { dataType_ = dataType; }
    uint32_t GetReduceOp() const { return reduceOp_; }
    void SetReduceOp(uint32_t reduceOp) { reduceOp_ = reduceOp; }

private:
    AivDataSlice src0_{};
    AivDataSlice src1_{};
    AivDataSlice dst_{};

    uint32_t dataType_{0};
    uint32_t reduceOp_{0};
};

class AivTaskSetFlag : public AivTask {
public:
    AivTaskSetFlag(AscendC::pipe_t srcPipe, AscendC::pipe_t dstPipe, int32_t eventId)
        : AivTask(AivTaskType::SET_FLAG),
          srcPipe_(srcPipe),
          dstPipe_(dstPipe),
          eventId_(eventId)
    {}
    ~AivTaskSetFlag() override {}
    AivTaskSetFlag(const AivTaskSetFlag&) = delete;
    AivTaskSetFlag& operator=(const AivTaskSetFlag&) = delete;

    std::string Describe() const override
    {
        std::stringstream ss;
        ss << AivTask::Describe() << ", SrcPipe=" << AscendC::GetPipeName(srcPipe_)
           << ", DstPipe=" << AscendC::GetPipeName(dstPipe_) << ", EventId=" << eventId_;
        return ss.str();
    }

    AscendC::pipe_t GetSrcPipe() const { return srcPipe_; }
    void SetSrcPipe(AscendC::pipe_t srcPipe) { srcPipe_ = srcPipe; }
    AscendC::pipe_t GetDstPipe() const { return dstPipe_; }
    void SetDstPipe(AscendC::pipe_t dstPipe) { dstPipe_ = dstPipe; }
    int32_t GetEventId() const { return eventId_; }
    void SetEventId(int32_t eventId) { eventId_ = eventId; }

private:
    AscendC::pipe_t srcPipe_{AscendC::pipe_t::PIPE_ALL};
    AscendC::pipe_t dstPipe_{AscendC::pipe_t::PIPE_ALL};
    int32_t eventId_{0};
};

class AivTaskWaitFlag : public AivTask {
public:
    AivTaskWaitFlag(AscendC::pipe_t srcPipe, AscendC::pipe_t dstPipe, int32_t eventId)
        : AivTask(AivTaskType::WAIT_FLAG),
          srcPipe_(srcPipe),
          dstPipe_(dstPipe),
          eventId_(eventId)
    {}
    ~AivTaskWaitFlag() override {}
    AivTaskWaitFlag(const AivTaskWaitFlag&) = delete;
    AivTaskWaitFlag& operator=(const AivTaskWaitFlag&) = delete;

    std::string Describe() const override
    {
        std::stringstream ss;
        ss << AivTask::Describe() << ", SrcPipe=" << AscendC::GetPipeName(srcPipe_)
           << ", DstPipe=" << AscendC::GetPipeName(dstPipe_) << ", EventId=" << eventId_;
        return ss.str();
    }

    AscendC::pipe_t GetSrcPipe() const { return srcPipe_; }
    void SetSrcPipe(AscendC::pipe_t srcPipe) { srcPipe_ = srcPipe; }
    AscendC::pipe_t GetDstPipe() const { return dstPipe_; }
    void SetDstPipe(AscendC::pipe_t dstPipe) { dstPipe_ = dstPipe; }
    int32_t GetEventId() const { return eventId_; }
    void SetEventId(int32_t eventId) { eventId_ = eventId; }

private:
    AscendC::pipe_t srcPipe_{AscendC::pipe_t::PIPE_ALL};
    AscendC::pipe_t dstPipe_{AscendC::pipe_t::PIPE_ALL};
    int32_t eventId_{0};
};

class AivTaskPipeBarrier : public AivTask {
public:
    explicit AivTaskPipeBarrier(AscendC::pipe_t pipeType) : AivTask(AivTaskType::PIPE_BARRIER), pipeType_(pipeType) {}
    ~AivTaskPipeBarrier() override {}
    AivTaskPipeBarrier(const AivTaskPipeBarrier&) = delete;
    AivTaskPipeBarrier& operator=(const AivTaskPipeBarrier&) = delete;

    std::string Describe() const override
    {
        std::stringstream ss;
        ss << AivTask::Describe() << ", PipeType=" << AscendC::GetPipeName(pipeType_) << ", BarrierGroup=";
        ss << "[";
        const std::vector<TaskId> groupIds = GetBarrierGroupTaskIds();
        for (size_t i = 0; i < groupIds.size(); ++i) {
            if (i != 0) {
                ss << ",";
            }
            ss << groupIds[i];
        }
        ss << "]";
        return ss.str();
    }

    AscendC::pipe_t GetPipeType() const { return pipeType_; }
    void SetPipeType(AscendC::pipe_t pipeType) { pipeType_ = pipeType; }
    // 组成员只按任务号记录：屏障只是"这三个任务同组"的标记，没有人需要解引用对端对象，
    // 存 id 既没有所有权问题，也没有 lock() 的原子开销。
    const std::vector<TaskId>& GetBarrierGroupTaskIds() const { return barrierGroupTaskIds_; }
    void AddBarrierGroupTaskId(TaskId taskId) { barrierGroupTaskIds_.push_back(taskId); }

private:
    AscendC::pipe_t pipeType_{AscendC::pipe_t::PIPE_ALL};
    std::vector<TaskId> barrierGroupTaskIds_{};
};

class AivTaskSyncAll : public AivTask {
public:
    explicit AivTaskSyncAll(uint32_t round) : AivTask(AivTaskType::SYNC_ALL), syncRound_(round) {}
    ~AivTaskSyncAll() override {}
    AivTaskSyncAll(const AivTaskSyncAll&) = delete;
    AivTaskSyncAll& operator=(const AivTaskSyncAll&) = delete;

    uint32_t GetSyncRound() const { return syncRound_; }

    std::string Describe() const override
    {
        std::stringstream ss;
        ss << AivTask::Describe() << ", SyncRound=" << syncRound_;
        return ss.str();
    }

private:
    uint32_t syncRound_{UINT32_MAX};
};

class AivTaskSendFlag : public AivTask {
public:
    AivTaskSendFlag(RankId targetRank, const AivDataSlice& flagBuffer, flag_t flagValue)
        : AivTask(AivTaskType::SEND_FLAG),
          targetRank_(targetRank),
          flagBuffer_(flagBuffer),
          flagValue_(flagValue)
    {}
    ~AivTaskSendFlag() override {}
    AivTaskSendFlag(const AivTaskSendFlag&) = delete;
    AivTaskSendFlag& operator=(const AivTaskSendFlag&) = delete;

    std::string Describe() const override
    {
        std::stringstream ss;
        ss << AivTask::Describe() << ", TargetRank=" << targetRank_ << ", FlagBuffer=" << flagBuffer_.Describe()
           << ", Value=" << flagValue_;
        return ss.str();
    }

    RankId GetTargetRank() const { return targetRank_; }
    void SetTargetRank(RankId targetRank) { targetRank_ = targetRank; }
    const AivDataSlice& GetFlagBuffer() const { return flagBuffer_; }
    void SetFlagBuffer(const AivDataSlice& flagBuffer) { flagBuffer_ = flagBuffer; }
    flag_t GetFlagValue() const { return flagValue_; }
    void SetFlagValue(flag_t flagValue) { flagValue_ = flagValue; }
    // 通知槽宽度：旧 AIV 为 4 字节，URMA 的 notify 槽是 8 字节。
    // 宽度由 flagBuffer 的切片大小表达（旧 AIV 4B / URMA 8B），不单独存。
    uint32_t GetFlagWidth() const { return static_cast<uint32_t>(flagBuffer_.GetSize()); }

private:
    RankId targetRank_{UINT32_MAX};
    AivDataSlice flagBuffer_{};
    flag_t flagValue_{0};
};

class AivTaskRecvFlag : public AivTask {
public:
    // clearAfter：等到 expectedValue 后把该槽写回 0（消费通知）。真机 WaitNotify(clearAfter=true)
    // 就是"轮询到值 → 清零"，这里保留在等待任务上，不再额外生成一条 SendFlag。
    AivTaskRecvFlag(RankId targetRank, const AivDataSlice& flagBuffer, flag_t flagValue, bool clearAfter = false)
        : AivTask(AivTaskType::RECV_FLAG),
          targetRank_(targetRank),
          flagBuffer_(flagBuffer),
          flagValue_(flagValue),
          clearAfter_(clearAfter)
    {}
    ~AivTaskRecvFlag() override {}
    AivTaskRecvFlag(const AivTaskRecvFlag&) = delete;
    AivTaskRecvFlag& operator=(const AivTaskRecvFlag&) = delete;

    std::string Describe() const override
    {
        std::stringstream ss;
        ss << AivTask::Describe() << ", TargetRank=" << targetRank_ << ", FlagBuffer=" << flagBuffer_.Describe()
           << ", Value=" << flagValue_ << ", ClearAfter=" << (clearAfter_ ? 1 : 0);
        return ss.str();
    }

    RankId GetTargetRank() const { return targetRank_; }
    void SetTargetRank(RankId targetRank) { targetRank_ = targetRank; }
    const AivDataSlice& GetFlagBuffer() const { return flagBuffer_; }
    void SetFlagBuffer(const AivDataSlice& flagBuffer) { flagBuffer_ = flagBuffer; }
    flag_t GetFlagValue() const { return flagValue_; }
    void SetFlagValue(flag_t flagValue) { flagValue_ = flagValue; }
    // 宽度直接取 flagBuffer 的切片大小（旧 AIV 4B / URMA 8B），不再单独存一份。
    // flagValue 仍是 32 位：当前有效值（1/2/0）只占低 32 位，高位是语义上的对齐填充。
    uint32_t GetFlagWidth() const { return static_cast<uint32_t>(flagBuffer_.GetSize()); }
    bool GetClearAfter() const { return clearAfter_; }
    void SetClearAfter(bool clearAfter) { clearAfter_ = clearAfter; }

private:
    RankId targetRank_{UINT32_MAX};
    AivDataSlice flagBuffer_{};
    flag_t flagValue_{0};
    bool clearAfter_{false};
};

// ---------------------------------------------------------------------------
// AIV 直驱 URMA（Hcomm 层打桩）新增任务
//
// 语义约定（与落地方案一致）：
//   * 效果任务（TransValue/MemCopy/SendFlag/Reduce）与 CommitEnd 挂在 channel 虚拟流；
//   * CommitStart/DrainStart/DrainEnd/RecvFlag 挂在 AIV scalar；
//   * 效果任务不携带 commitSeq —— 执行资格由 channel 的 activated/completed 序号决定；
//     只有边界任务携带序号，用于和 AIV 侧配对。
// ---------------------------------------------------------------------------

// WriteValueNbi 的内联写值：只描述“把 value 写进 dst”，不做 memcpy、不做 reduce。
// 与真机 WriteValueNbi<T> 对齐：value 的类型就是模板参数。
// value 的类型擦除导出由 AivTask::ExportInlineValue 承担（只有本类覆写）。
template <typename T>
class AivTaskTransValue : public AivTask {
public:
    // 与真机 WriteValueNbi<T> 一致：WQE 内联区只承载 sizeof(T) 字节原始数据，不携带 dtype。
    // 当前桩按 8B 内联区约束 sizeof(T)。
    static_assert(sizeof(T) <= AIV_WQE_INLINE_MAX_BYTES, "WriteValueNbi inline value must fit the WQE inline area");

    AivTaskTransValue(const AivDataSlice& dst, T value, uint64_t channelHandle)
        : AivTask(AivTaskType::TRANS_VALUE),
          dst_(dst),
          value_(value),
          channelHandle_(channelHandle)
    {}
    ~AivTaskTransValue() override {}
    AivTaskTransValue(const AivTaskTransValue&) = delete;
    AivTaskTransValue& operator=(const AivTaskTransValue&) = delete;

    std::string Describe() const override
    {
        std::stringstream ss;
        ss << AivTask::Describe() << ", Dst=" << dst_.Describe() << ", Value=0x";
        const auto* bytes = reinterpret_cast<const uint8_t*>(&value_);
        for (uint32_t i = 0; i < sizeof(T); ++i) {
            ss << std::uppercase << std::hex << std::setw(2) << std::setfill('0')
               << static_cast<uint32_t>(bytes[sizeof(T) - 1U - i]);
        }
        ss << std::dec << ", ValueSize=" << sizeof(T) << ", ChannelHandle=0x" << std::uppercase << std::hex
           << channelHandle_ << std::dec;
        return ss.str();
    }

    const AivDataSlice& GetDst() const { return dst_; }
    const AivDataSlice* GetInlineValueDst() const override { return &dst_; }
    T GetValue() const { return value_; }
    static constexpr uint32_t ValueSize() { return static_cast<uint32_t>(sizeof(T)); }
    uint64_t GetChannelHandle() const { return channelHandle_; }
    void SetChannelHandle(uint64_t channelHandle) { channelHandle_ = channelHandle; }

    uint32_t ExportInlineValue(uint8_t* out, uint32_t capacity) const override
    {
        if (out == nullptr || capacity < sizeof(T)) {
            return 0U;
        }
        std::memcpy(out, &value_, sizeof(T));
        return static_cast<uint32_t>(sizeof(T));
    }

private:
    AivDataSlice dst_{};
    T value_{};
    uint64_t channelHandle_{INVALID_CHANNEL_HANDLE};
};

// 一次 Commit（BatchCommit/Commit/单条 commit=true 写）的激活边界，挂在 AIV scalar。
// 与 CommitEnd 成对：只记录对端任务号，Checker 用自己的 taskId->node 映射连线。
class AivTaskCommitStart : public AivTask {
public:
    AivTaskCommitStart() : AivTask(AivTaskType::COMMIT_START) {}
    ~AivTaskCommitStart() override {}
    AivTaskCommitStart(const AivTaskCommitStart&) = delete;
    AivTaskCommitStart& operator=(const AivTaskCommitStart&) = delete;

    std::string Describe() const override
    {
        std::stringstream ss;
        ss << AivTask::Describe() << ", pair=";
        ss << ((pairTaskId_ == UINT32_MAX) ? std::string("-") : std::to_string(pairTaskId_));
        return ss.str();
    }

    void SetPairTaskId(TaskId pairTaskId) { pairTaskId_ = pairTaskId; }
    TaskId GetPairTaskId() const override { return pairTaskId_; }

private:
    TaskId pairTaskId_{UINT32_MAX};
};

// 同一提交组全部效果任务之后的完成边界，挂在 channel 虚拟流组尾。
class AivTaskCommitEnd : public AivTask {
public:
    AivTaskCommitEnd() : AivTask(AivTaskType::COMMIT_END) {}
    ~AivTaskCommitEnd() override {}
    AivTaskCommitEnd(const AivTaskCommitEnd&) = delete;
    AivTaskCommitEnd& operator=(const AivTaskCommitEnd&) = delete;

    std::string Describe() const override
    {
        std::stringstream ss;
        ss << AivTask::Describe() << ", pair=";
        ss << ((pairTaskId_ == UINT32_MAX) ? std::string("-") : std::to_string(pairTaskId_));
        ss << ", ChannelHandle=0x" << std::uppercase << std::hex << channelHandle_ << std::dec;
        return ss.str();
    }

    void SetPairTaskId(TaskId pairTaskId) { pairTaskId_ = pairTaskId; }
    TaskId GetPairTaskId() const override { return pairTaskId_; }
    uint64_t GetChannelHandle() const { return channelHandle_; }
    void SetChannelHandle(uint64_t channelHandle) { channelHandle_ = channelHandle; }

private:
    TaskId pairTaskId_{UINT32_MAX};
    uint64_t channelHandle_{INVALID_CHANNEL_HANDLE};
};

// Drain 等待边界：插在 channel 队列里"目标组之后"的位置。
// 等待集合完全由它在队列中的位置表达（排在它前面的组就是要等的组），不需要额外的等待指针。
class AivTaskDrainStart : public AivTask {
public:
    AivTaskDrainStart() : AivTask(AivTaskType::DRAIN_START) {}
    ~AivTaskDrainStart() override {}
    AivTaskDrainStart(const AivTaskDrainStart&) = delete;
    AivTaskDrainStart& operator=(const AivTaskDrainStart&) = delete;

    std::string Describe() const override
    {
        std::stringstream ss;
        ss << AivTask::Describe() << ", pair=";
        ss << ((pairTaskId_ == UINT32_MAX) ? std::string("-") : std::to_string(pairTaskId_));
        ss << ", ChannelHandle=0x" << std::uppercase << std::hex << channelHandle_ << std::dec;
        return ss.str();
    }

    void SetPairTaskId(TaskId pairTaskId) { pairTaskId_ = pairTaskId; }
    TaskId GetPairTaskId() const override { return pairTaskId_; }
    uint64_t GetChannelHandle() const { return channelHandle_; }
    void SetChannelHandle(uint64_t channelHandle) { channelHandle_ = channelHandle; }

private:
    TaskId pairTaskId_{UINT32_MAX};
    uint64_t channelHandle_{INVALID_CHANNEL_HANDLE};
};

// Drain 等待结束，挂在 AIV scalar。
class AivTaskDrainEnd : public AivTask {
public:
    AivTaskDrainEnd() : AivTask(AivTaskType::DRAIN_END) {}
    ~AivTaskDrainEnd() override {}
    AivTaskDrainEnd(const AivTaskDrainEnd&) = delete;
    AivTaskDrainEnd& operator=(const AivTaskDrainEnd&) = delete;

    std::string Describe() const override
    {
        std::stringstream ss;
        ss << AivTask::Describe() << ", pair=";
        ss << ((pairTaskId_ == UINT32_MAX) ? std::string("-") : std::to_string(pairTaskId_));
        return ss.str();
    }

    void SetPairTaskId(TaskId pairTaskId) { pairTaskId_ = pairTaskId; }
    TaskId GetPairTaskId() const override { return pairTaskId_; }

private:
    TaskId pairTaskId_{UINT32_MAX};
};

} // namespace AivSim

#endif // AIV_AIV_TASK_H
