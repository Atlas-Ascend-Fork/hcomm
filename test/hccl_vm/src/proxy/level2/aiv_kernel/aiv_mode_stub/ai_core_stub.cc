/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "ai_core_stub.h"

#include <algorithm>
#include <cstdint>

#include "sim_log.h"

namespace AivSim {
AivKernelExecutor::AivKernelExecutor() {}

void AivKernelExecutor::ReportRecordError(const std::string& message) const
{
    if (!recordError_.empty()) {
        // 只保留首错：后续多为连锁反应，覆盖会丢失根因；但仍打日志便于看清全貌。
        HCCL_VM_DEBUG("AIV record error (suppressed, first error kept): {}", message);
        return;
    }
    recordError_ = message;
    HCCL_VM_ERROR("AIV record failed: {}", message);
}

/**
 * @brief 获取当前线程私有的 AIV kernel 执行器实例。
 *
 * allreduce 等用例在一个进程内为每个 rank 各起一个线程并发下发 AIV kernel，
 * 执行器若用进程级单例会被各 rank 线程并发 Init/读写（aiv_env_init -> Init ->
 * kernelFunc 全链共享 rankId_/buffer/任务状态），导致 rank 校验错乱与任务数据竞争；
 * 下发、虚拟执行与 dump（aiv_dump_tasks）均在同一线程内完成，thread_local 不影响
 * 单线程内的跨 launch 状态复用（comm 身份、UB buffer 等按线程持久保留）。
 *
 * @return AivKernelExecutor& 当前线程的执行器单例引用。
 */
AivKernelExecutor& AivKernelExecutor::GetInstance()
{
    static thread_local AivKernelExecutor instance;
    return instance;
}

void AivKernelExecutor::Init(RankId rankId, size_t blockNum, uint32_t rankSize)
{
    Reset();
    // ★ 不对 rankSize 设上界：容器按通信域实际 rank 数动态扩容（原 GetMaxRanks 检查已删除）。
    cclBuffer_.resize(rankSize);
    aivCommInfoBuffer_.resize(rankSize);
    rankDeviceIds_.resize(rankSize, UINT32_MAX);
    rankId_ = rankId;
    rankSize_ = rankSize;
    for (uint32_t i = 0; i < blockNum; ++i) {
        aivCores_.emplace_back(std::make_shared<AivCore>(i));
    }
}

void AivKernelExecutor::Reset()
{
    aivCores_.clear();
    taskIdGen_.store(0);
    rankId_ = UINT32_MAX;
    rankSize_ = 0;
    curOp_ = {};
    inBuffer_ = {};
    outBuffer_ = {};
    inputGlobalOffsetBase_ = 0;
    outputGlobalOffsetBase_ = 0;
    std::fill(cclBuffer_.begin(), cclBuffer_.end(), Mem{});
    std::fill(aivCommInfoBuffer_.begin(), aivCommInfoBuffer_.end(), Mem{});
    // URMA：每 launch 的任务流与提交序号必须清零，channel 元数据与 output 注册保留。
    // 不清空会让上一趟 launch 的效果任务串进本次快照。
    ClearUrmaLaunchState();
    urmaChannelsPerRank_.clear();
    urmaChannelHandles_.clear();
    urmaPortNums_.clear();
    urmaSubCommRanks_.clear();
    urmaChannelInfoCache_ = {};

    urmaChannelInfoRankSize_ = 0;
    recordError_.clear();
}

void AivKernelExecutor::ClearUrmaLaunchState() { urmaChannels_.clear(); }

uint64_t
AivKernelExecutor::RegisterUrmaChannel(uint64_t channelHandle, RankId peerRank, uint32_t channelIndex, uint32_t portNum)
{
    SimUrmaChannelMeta meta{};
    meta.channelHandle = channelHandle;
    meta.peerRank = peerRank;
    meta.channelIndex = channelIndex;
    meta.portNum = portNum;
    // 元数据按 handle 缓存：同一 handle 在跨 launch 复用，peer/channelIndex 不允许漂移。
    const auto iter = urmaChannelMeta_.find(channelHandle);
    if (iter == urmaChannelMeta_.end()) {
        urmaChannelMeta_.emplace(channelHandle, meta);
    } else if (iter->second.peerRank != peerRank || iter->second.channelIndex != channelIndex) {
        HCCL_VM_ERROR(
            "URMA channel metadata mismatch, handle=0x{:x}, cachedPeer={}, newPeer={}, cachedCh={}, newCh={}",
            channelHandle, iter->second.peerRank, peerRank, iter->second.channelIndex, channelIndex);
        return 0;
    }

    for (const auto& channel : urmaChannels_) {
        if (channel.meta.channelHandle == channelHandle) {
            return channel.queueId;
        }
    }

    SimUrmaChannelState state{};
    state.meta = urmaChannelMeta_[channelHandle];
    state.meta.portNum = portNum;
    state.queueId = static_cast<uint64_t>(urmaChannels_.size()) + 1U; // 每 launch 从 1 开始
    urmaChannels_.push_back(std::move(state));
    return urmaChannels_.back().queueId;
}

SimUrmaChannelState* AivKernelExecutor::FindUrmaChannel(uint64_t channelHandle)
{
    for (auto& channel : urmaChannels_) {
        if (channel.meta.channelHandle == channelHandle) {
            return &channel;
        }
    }
    return nullptr;
}

uint64_t AivKernelExecutor::NextUrmaCommitSeq(SimUrmaChannelState& channel)
{
    ++channel.submittedSeq;
    return channel.submittedSeq;
}

bool AivKernelExecutor::PrepareUrmaChannelTask(uint64_t channelHandle, const std::shared_ptr<AivTask>& task)
{
    if (task == nullptr) {
        HCCL_VM_ERROR("cannot prepare a null URMA task");
        return false;
    }
    SimUrmaChannelState* channel = FindUrmaChannel(channelHandle);
    if (channel == nullptr) {
        HCCL_VM_ERROR("prepare URMA task for unknown channel, handle=0x{:x}, task={}", channelHandle, task->Describe());
        return false;
    }
    task->SetRankId(rankId_);
    task->SetDeviceId(GetDeviceId(rankId_));
    task->SetCommId(commId_);
    task->SetTaskId(NextTaskId());
    // TransValue 的 handle 在构造时已由调用方传入；
    switch (task->GetTaskType()) {
        case AivTaskType::COMMIT_END:
            std::static_pointer_cast<AivTaskCommitEnd>(task)->SetChannelHandle(channel->meta.channelHandle);
            break;
        case AivTaskType::DRAIN_START:
            std::static_pointer_cast<AivTaskDrainStart>(task)->SetChannelHandle(channel->meta.channelHandle);
            break;
        default:
            break;
    }
    return true;
}

bool AivKernelExecutor::SetUrmaChannelInfo(
    const uint32_t* channelsPerRank, const uint64_t* channelHandles, const uint32_t* portNums, uint32_t rankSize)
{
    if (channelsPerRank == nullptr || channelHandles == nullptr || portNums == nullptr) {
        return false;
    }
    urmaChannelInfoRankSize_ = rankSize;
    urmaChannelsPerRank_.assign(channelsPerRank, channelsPerRank + rankSize);
    urmaChannelHandles_.assign(
        channelHandles, channelHandles + static_cast<size_t>(rankSize) * AIV_URMA_MAX_CHANNELS_PER_RANK);
    urmaPortNums_.assign(portNums, portNums + static_cast<size_t>(rankSize) * AIV_URMA_MAX_CHANNELS_PER_RANK);

    urmaChannelInfoCache_ = {};
    urmaChannelInfoCache_.rankSize = rankSize;
    for (uint32_t i = 0; i < rankSize; ++i) {
        urmaChannelInfoCache_.channelsPerRank[i] = urmaChannelsPerRank_[i];
    }
    for (size_t i = 0; i < urmaChannelHandles_.size(); ++i) {
        urmaChannelInfoCache_.channelHandle[i] = urmaChannelHandles_[i];
    }
    for (size_t i = 0; i < urmaPortNums_.size(); ++i) {
        urmaChannelInfoCache_.portNum[i] = urmaPortNums_[i];
    }
    return true;
}

bool AivKernelExecutor::SetUrmaSubCommRanks(const std::vector<RankId>& ranks)
{
    urmaSubCommRanks_ = ranks;
    return true;
}

RankId AivKernelExecutor::GetUrmaSubCommRank(uint32_t idx) const
{
    return idx < urmaSubCommRanks_.size() ? urmaSubCommRanks_[idx] : UINT32_MAX;
}

uint32_t AivKernelExecutor::GetUrmaChannelsPerRank(RankId peerRank) const
{
    return peerRank < urmaChannelsPerRank_.size() ? urmaChannelsPerRank_[peerRank] : 0U;
}

uint64_t AivKernelExecutor::GetUrmaChannelHandle(RankId peerRank, uint32_t channelIndex) const
{
    if (peerRank >= urmaChannelInfoRankSize_ || channelIndex >= AIV_URMA_MAX_CHANNELS_PER_RANK) {
        return 0;
    }
    const size_t slot = static_cast<size_t>(peerRank) * AIV_URMA_MAX_CHANNELS_PER_RANK + channelIndex;
    return slot < urmaChannelHandles_.size() ? urmaChannelHandles_[slot] : 0;
}

uint32_t AivKernelExecutor::GetUrmaPortNum(RankId peerRank, uint32_t channelIndex) const
{
    if (peerRank >= urmaChannelInfoRankSize_ || channelIndex >= AIV_URMA_MAX_CHANNELS_PER_RANK) {
        return 0;
    }
    const size_t slot = static_cast<size_t>(peerRank) * AIV_URMA_MAX_CHANNELS_PER_RANK + channelIndex;
    return slot < urmaPortNums_.size() ? urmaPortNums_[slot] : 0;
}

bool AivKernelExecutor::SetCommIdentity(uint64_t commId, const std::string& commName)
{
    if (commId == 0 || commName.empty()) {
        HCCL_VM_ERROR("invalid AIV communicator identity, commId={}, commName={}", commId, commName);
        return false;
    }
    if (commId_ == commId) {
        return commName_ == commName;
    }
    commId_ = commId;
    commName_ = commName;
    std::fill(rankDeviceIds_.begin(), rankDeviceIds_.end(), UINT32_MAX);
    // 换了通信域，旧的 channel 元数据与 output 地址表都不能命中新资源。
    urmaChannelMeta_.clear();
    urmaChannels_.clear();
    urmaPeerOutputAddrs_.clear();
    urmaOutputViews_.clear();
    return true;
}

bool AivKernelExecutor::SetDeviceId(RankId rankId, DeviceId deviceId)
{
    if (rankId >= rankSize_ || deviceId == UINT32_MAX) {
        HCCL_VM_ERROR("SetDeviceId invalid mapping, rankId={}, deviceId={}, rankSize={}", rankId, deviceId, rankSize_);
        return false;
    }
    rankDeviceIds_[rankId] = deviceId;
    return true;
}

Mem AivKernelExecutor::GetUbBuffer(BlockId blockId) const
{
    return blockId < ubBufferInfos_.size() ? ubBufferInfos_[blockId] : Mem{};
}

bool AivKernelExecutor::AddUbBuffer(const Mem& buffer, void* hostAddr)
{
    if (buffer.addr == 0 || buffer.size == 0) {
        return false;
    }
    ubBufferInfos_.push_back(buffer);
    ubHostAddrs_.push_back(hostAddr);
    return true;
}

void* AivKernelExecutor::GetUbHostPtr(BlockId blockId, uint64_t virtualAddr) const
{
    // 四个前提逐个收紧且各自给出可定位的原因：block 已登记 -> 区间非空 -> 地址落在区间内 ->
    // 宿主映射存在。任何一步不满足都返回 nullptr 并上报首错：UB 虚拟地址在本进程里不可解引用，
    // 调用方若“退回”解引用它，只会把这里能说清的越界变成段错误，还会盖掉已经上报的根因。
    if (blockId >= ubBufferInfos_.size() || blockId >= ubHostAddrs_.size()) {
        HCCL_VM_ERROR(
            "GetUbHostPtr for an unallocated AIV UB block, blockId={}, ubBufferCount={}, ubHostAddrCount={}, "
            "virtualAddr=0x{:x}",
            blockId, ubBufferInfos_.size(), ubHostAddrs_.size(), virtualAddr);
        ReportRecordError("AIV UB is not allocated for the current block");
        return nullptr;
    }

    const auto& ubBuffer = ubBufferInfos_[blockId];
    if (ubBuffer.addr == 0 || ubBuffer.size == 0) {
        HCCL_VM_ERROR("GetUbHostPtr on an empty AIV UB range, blockId={}, virtualAddr=0x{:x}", blockId, virtualAddr);
        ReportRecordError("AIV UB range is empty");
        return nullptr;
    }

    // 用减法判界而不是 addr + size：后者在 addr 接近 64 位上限时会回绕，把越界误判成命中。
    const bool belowRange = virtualAddr < ubBuffer.addr;
    const bool aboveRange = !belowRange && (virtualAddr - ubBuffer.addr) >= ubBuffer.size;
    if (belowRange || aboveRange) {
        HCCL_VM_ERROR(
            "GetUbHostPtr outside the AIV UB range, blockId={}, virtualAddr=0x{:x}, ubRange=[0x{:x}, 0x{:x}), "
            "ubSize={}, side={}",
            blockId, virtualAddr, ubBuffer.addr, ubBuffer.addr + ubBuffer.size, ubBuffer.size,
            belowRange ? "below-base" : "past-end");
        ReportRecordError("AIV UB access is outside the block range");
        return nullptr;
    }

    void* hostAddr = ubHostAddrs_[blockId];
    if (hostAddr == nullptr) {
        HCCL_VM_ERROR("GetUbHostPtr without host mapping, blockId={}, virtualAddr=0x{:x}", blockId, virtualAddr);
        ReportRecordError("AIV UB has no host memory mapping");
        return nullptr;
    }
    return static_cast<uint8_t*>(hostAddr) + (virtualAddr - ubBuffer.addr);
}

std::shared_ptr<AivCore> AivKernelExecutor::GetAivCore(int64_t blockIdx)
{
    if (blockIdx >= 0 && static_cast<size_t>(blockIdx) < aivCores_.size()) {
        return aivCores_[blockIdx];
    }
    HCCL_VM_ERROR("invalid AIV blockIdx={}", blockIdx);
    return nullptr;
}

void AivKernelExecutor::SetIoBuffer(
    uint64_t inBuffer, uint64_t inBufferSize, uint64_t outBuffer, uint64_t outBufferSize,
    uint64_t inputGlobalOffsetBase, uint64_t outputGlobalOffsetBase)
{
    inBuffer_ = {inBuffer, inBufferSize};
    outBuffer_ = {outBuffer, outBufferSize};
    inputGlobalOffsetBase_ = inputGlobalOffsetBase;
    outputGlobalOffsetBase_ = outputGlobalOffsetBase;
}

void AivKernelExecutor::SetCommBuffer(
    RankId rankId, uint64_t cclBuffer, uint64_t cclBufferSize, uint64_t aivCommInfoBuffer,
    uint64_t aivCommInfoBufferSize)
{
    if (rankId >= cclBuffer_.size()) {
        HCCL_VM_WARN("SetCommBuffer rankId={} out of range", rankId);
        return;
    }
    cclBuffer_[rankId] = {cclBuffer, cclBufferSize};
    aivCommInfoBuffer_[rankId] = {aivCommInfoBuffer, aivCommInfoBufferSize};
}

bool AivBufferContains(const Mem& buffer, uint64_t addr, uint64_t size)
{
    if (buffer.addr == 0 || buffer.size == 0 || addr < buffer.addr) {
        return false;
    }

    const uint64_t offset = addr - buffer.addr;
    if (offset >= buffer.size) {
        return false;
    }

    return size <= (buffer.size - offset);
}

bool AivBufferMatch(
    uint64_t addr, uint64_t size, const Mem& buffer, AivBufferType type, RankId rank, AivDataSlice& slice,
    RankId* matchedRank)
{
    if (!AivBufferContains(buffer, addr, size)) {
        return false;
    }

    slice = AivDataSlice(type, addr - buffer.addr, size);
    if (matchedRank != nullptr) {
        *matchedRank = rank;
    }
    return true;
}

AivDataSlice
AivKernelExecutor::ResolveGlobalDataSlice(uint64_t addr, uint64_t size, RankId* rankId, BlockId ubBlockId) const
{
    if (rankId != nullptr) {
        *rankId = UINT32_MAX;
    }

    AivDataSlice matchedSlice{};
    if (ubBlockId != UINT32_MAX
        && AivBufferMatch(addr, size, GetUbBuffer(ubBlockId), AivBufferType::UB, rankId_, matchedSlice, rankId)) {
        matchedSlice.SetDeviceId(GetDeviceId(rankId_));
        matchedSlice.SetVirtualAddr(addr);
        return matchedSlice;
    }
    if (AivBufferMatch(addr, size, inBuffer_, AivBufferType::INPUT, rankId_, matchedSlice, rankId)) {
        matchedSlice.SetDeviceId(GetDeviceId(rankId_));
        matchedSlice.SetVirtualAddr(addr);
        return matchedSlice;
    }
    if (AivBufferMatch(addr, size, outBuffer_, AivBufferType::OUTPUT, rankId_, matchedSlice, rankId)) {
        matchedSlice.SetDeviceId(GetDeviceId(rankId_));
        matchedSlice.SetVirtualAddr(addr);
        return matchedSlice;
    }
    // AIV URMA：output 视图覆盖通信域内所有 rank，而不是只识别本 rank output。
    // 视图表来自 buffIn（host 预填），记录期把"写到对端 output"的搬运解析成 OUTPUT 切片。
    for (size_t ownerRank = 0; ownerRank < urmaOutputViews_.size(); ++ownerRank) {
        const auto& view = urmaOutputViews_[ownerRank];
        if (view.viewAddr == 0 || view.viewSize == 0) {
            continue;
        }
        if (AivBufferMatch(
                addr, size, Mem{view.viewAddr, view.viewSize}, AivBufferType::OUTPUT, static_cast<RankId>(ownerRank),
                matchedSlice, rankId)) {
            matchedSlice.SetDeviceId(view.deviceId);
            matchedSlice.SetVirtualAddr(addr);
            return matchedSlice;
        }
    }
    for (RankId i = 0; i < rankSize_; ++i) {
        if (AivBufferMatch(addr, size, cclBuffer_[i], AivBufferType::CCL, i, matchedSlice, rankId)) {
            matchedSlice.SetDeviceId(GetDeviceId(i));
            matchedSlice.SetVirtualAddr(addr);
            return matchedSlice;
        }
        if (AivBufferMatch(addr, size, aivCommInfoBuffer_[i], AivBufferType::AIV_COMM, i, matchedSlice, rankId)) {
            matchedSlice.SetDeviceId(GetDeviceId(i));
            matchedSlice.SetVirtualAddr(addr);
            return matchedSlice;
        }
    }

    // 地址既不属于本 block 的 UB，也不属于 INPUT/OUTPUT/CCL/AIV_COMM：录制出来的任务切片会缺一半
    HCCL_VM_ERROR("unresolved AIV address={}, size={}", addr, size);
    ReportRecordError("AIV data slice cannot be resolved to any registered buffer");
    return {};
}

void AivKernelExecutor::DumpAllTasks() const
{
    HCCL_VM_DEBUG("");
    HCCL_VM_DEBUG("[rankId={}]", GetRankId());

    for (const auto& core : aivCores_) {
        core->DumpAllTasks();
    }

    // 本 rank 的所有 AIV block 打印完后，紧跟着按同一格式打印本次 launch 的所有 URMA channel。
    if (urmaChannels_.empty()) {
        return;
    }
    HCCL_VM_DEBUG("[URMA CHANNEL]");

    // 顺序：按 queueId（= channel 注册顺序 = peer 顺序）打印，不做重排。
    // 注意 queueId 与 block 序号没有固定对应关系——block 只负责其 subComm 分片内的 peer，
    // 所以连续读到的 ownerBlock 可能是 1,2,0 这类顺序，这是 peer→block 映射的结果.
    for (const auto& channel : urmaChannels_) {
        HCCL_VM_DEBUG(
            "[queue={}] handle=0x{:x}, peerRank={}, ch={}", channel.queueId, channel.meta.channelHandle,
            channel.meta.peerRank, channel.meta.channelIndex);
        for (const auto& task : channel.tasks) {
            HCCL_VM_DEBUG("    {:s}", task->Describe());
        }
    }
}

void AivCore::AppendScalar(const std::shared_ptr<AivTask>& task)
{
    auto& executor = AivKernelExecutor::GetInstance();
    task->SetRankId(executor.GetRankId());
    task->SetDeviceId(executor.GetDeviceId(executor.GetRankId()));
    task->SetCommId(executor.GetCommId());
    task->SetBlockId(blockIdx_);
    task->SetTaskId(executor.NextTaskId());
    task->SetCurPipe(AscendC::pipe_t::PIPE_S);
    pipeScalar_.push_back(task);
}

void AivCore::AppendMTE2(const std::shared_ptr<AivTask>& task)
{
    auto& executor = AivKernelExecutor::GetInstance();
    task->SetRankId(executor.GetRankId());
    task->SetDeviceId(executor.GetDeviceId(executor.GetRankId()));
    task->SetCommId(executor.GetCommId());
    task->SetBlockId(blockIdx_);
    task->SetTaskId(executor.NextTaskId());
    task->SetCurPipe(AscendC::pipe_t::PIPE_MTE2);
    pipeMTE2_.push_back(task);
}

void AivCore::AppendMTE3(const std::shared_ptr<AivTask>& task)
{
    auto& executor = AivKernelExecutor::GetInstance();
    task->SetRankId(executor.GetRankId());
    task->SetDeviceId(executor.GetDeviceId(executor.GetRankId()));
    task->SetCommId(executor.GetCommId());
    task->SetBlockId(blockIdx_);
    task->SetTaskId(executor.NextTaskId());
    task->SetCurPipe(AscendC::pipe_t::PIPE_MTE3);
    pipeMTE3_.push_back(task);
}

void AivCore::DumpAllTasks() const
{
    HCCL_VM_DEBUG("[blockIdx={:d}]", blockIdx_);

    const auto dumpPipe = [](const char* name, const std::vector<std::shared_ptr<AivTask>>& tasks) {
        HCCL_VM_DEBUG("[{:s}] ", name);
        for (const auto& task : tasks) {
            HCCL_VM_DEBUG("    {:s}", task->Describe());
        }
    };

    dumpPipe("SCALAR", pipeScalar_);
    dumpPipe("MTE2", pipeMTE2_);
    dumpPipe("MTE3", pipeMTE3_);
}
} // namespace AivSim
