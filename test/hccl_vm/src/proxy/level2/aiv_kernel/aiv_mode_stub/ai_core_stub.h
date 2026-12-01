/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AIV_AI_CORE_STUB_H
#define AIV_AI_CORE_STUB_H

#include <atomic>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "aiv_mode_stub_base.h"
#include "aiv_task.h"
#include "sim_capacity_limits.h"

namespace AivSim {
// 每个 AIV core 的 UB 大小（按真机容量申请，但不参与分配校验）。
//
// 取值依据——覆盖 HCCL AIV kernel 在 TPipe 里的静态分配：
//   hcommBuf_      HCOMM_INIT_SIZE      =   512 B
//   dataBuf_       DATA_BUF_SIZE        =   512 B
//   hcommBatchBuf_ BATCH_BUFFER_BYTES   =  8192 B
//   inOutQue_      2 × UB_DB_DATA_BATCH_SIZE = 2 × 95KB = 190KB
//   合计 ≈ 199KB
// 因此 190KB（= 内核侧 UB_MAX_DATA_SIZE，只是“单次数据搬运预算”）不足，
// 会与 hcommBuf/dataBuf/batch 的额外占用冲突。真实硬件 UB ≥ 上述合计，
// 这里取 256KB（真机 Ascend950DT 为 253952、910B1 为 196608）。
//
// 它只是 InitAivUB 为每个 block 申请的区间大小，不是 AllocUbRange 的容量上界：
// 真机运行期不校验 UB 容量（静态分配由编译器规划，未使用的 TQue/TBuf 会被优化掉），
// 仿真同样不做上限判断，因此超出本区间的地址不会被这里拒绝。
constexpr uint64_t AIV_UB_SIZE = 256 * 1024;

// AIV URMA 布局常量：必须与 hccl 侧 aiv_defines.h / hccl_aiv_utils.h 保持一致。
// 这里单独定义一份，避免 aiv_mode_stub 反向依赖 kernel 头（device 侧头文件）。
constexpr uint32_t AIV_URMA_MAX_RANK_SIZE = 1024;
constexpr uint32_t AIV_URMA_MAX_CHANNELS_PER_RANK = 8;
constexpr uint64_t AIV_URMA_FLAG1_OFFSET = 1ULL * 1024 * 1024;
constexpr uint64_t AIV_URMA_OUTPUT_ADDR_SLOT_OFFSET = 50ULL * 1024 * 1024;
constexpr uint64_t AIV_URMA_OUTPUT_ADDR_SLOT_BYTES = AIV_URMA_MAX_RANK_SIZE * sizeof(uint64_t);

// ---------------------------------------------------------------------------
// AIV 直驱 URMA（Hcomm 层打桩）宿主侧状态
//
// 与底层 SQ/CQ 无关：这里只保留“提交驱动的 channel 执行流”需要的最小状态 ——
// 一条 channel 一个 FIFO 任务流 + 提交序号 + 自上次 CommitEnd 以来的效果任务计数。
// ---------------------------------------------------------------------------

// channel 元数据：来自 host 写入 buffIn 的 AivUrmaChannelInfo，跨 launch 复用。
struct SimUrmaChannelMeta {
    uint64_t channelHandle{0};
    RankId peerRank{UINT32_MAX};
    uint32_t channelIndex{0};
    uint32_t portNum{1};
};

// 每 launch 的 channel 任务状态。
struct SimUrmaChannelState {
    SimUrmaChannelMeta meta{};
    // 稳定的虚拟流编号，快照/Checker 用它做队列身份；每次 launch 从 1 重新分配。
    uint64_t queueId{0};
    // 记录期：已形成的提交组数。
    uint64_t submittedSeq{0};
    // 已写进 batch 工作区但尚未 BatchCommit 的 WQEBB 数（真机 batchHandle.cursor.preSqCnt）。
    uint32_t pendingWqeBb{0};
    // 已写入、尚未Commit/BatchCommit任务。单通道写和 batch 写都暂存到这里；提交时连同 CommitEnd 一起插入
    // tasks。
    std::vector<std::shared_ptr<AivTask>> pendingTasks{};
    std::vector<std::shared_ptr<AivTask>> tasks{};
};

// AivUrmaChannelInfo 的宿主侧缓存：布局与 hccl 侧结构体一致，
// kernel 侧 channelInfoPtr_ 指向它，GetChannel* 走与真机相同的指针语义。
struct SimUrmaChannelInfo {
    uint32_t rankSize{0};
    uint32_t channelsPerRank[AIV_URMA_MAX_RANK_SIZE]{};
    uint64_t channelHandle[AIV_URMA_MAX_RANK_SIZE * AIV_URMA_MAX_CHANNELS_PER_RANK]{};
    uint32_t portNum[AIV_URMA_MAX_RANK_SIZE * AIV_URMA_MAX_CHANNELS_PER_RANK]{};
};
// 布局一致性改由运行期检查（aiv_model_init.cc 的 CheckUrmaChannelInfoLayout）：
// 漂移时给出"实际尺寸 vs 期望尺寸"的可读报错，而不是一行编译错误。

// 一条 owner 的 output 视图：来自 buffIn 的 output 视图表，用于把对端 output 地址解析成 OUTPUT 切片。
struct SimUrmaOutputView {
    uint32_t deviceId{UINT32_MAX};
    uint64_t viewAddr{0};
    uint64_t viewSize{0};
};

class AivCore {
public:
    explicit AivCore(int64_t blockIdx) : blockIdx_(blockIdx) {};
    ~AivCore() = default;
    AivCore(const AivCore&) = delete;
    AivCore& operator=(const AivCore&) = delete;

    static size_t GetPipeNum() { return 3; }
    int64_t GetBlockIdx() const { return blockIdx_; }
    ReduceOp GetAtomicOp() const { return atomicOp_; }
    void SetAtomicOp(const ReduceOp atomicOp = ReduceOp::REDUCE_RESERVED) { atomicOp_ = atomicOp; }
    uint32_t GetSyncRound() { return syncRound_++; }

    void AppendScalar(const std::shared_ptr<AivTask>& task);
    void AppendMTE2(const std::shared_ptr<AivTask>& task);
    void AppendMTE3(const std::shared_ptr<AivTask>& task);
    const std::vector<std::shared_ptr<AivTask>>& GetScalarPipe() const { return pipeScalar_; }
    const std::vector<std::shared_ptr<AivTask>>& GetMTE2Pipe() const { return pipeMTE2_; }
    const std::vector<std::shared_ptr<AivTask>>& GetMTE3Pipe() const { return pipeMTE3_; }

    void DumpAllTasks() const;

private:
    int64_t blockIdx_{0};
    uint32_t syncRound_{0};
    ReduceOp atomicOp_{ReduceOp::REDUCE_RESERVED};

    std::vector<std::shared_ptr<AivTask>> pipeScalar_{};
    std::vector<std::shared_ptr<AivTask>> pipeMTE2_{};
    std::vector<std::shared_ptr<AivTask>> pipeMTE3_{};
};

class AivKernelExecutor {
public:
    ~AivKernelExecutor() = default;
    AivKernelExecutor(const AivKernelExecutor&) = delete;
    AivKernelExecutor& operator=(const AivKernelExecutor&) = delete;

    static AivKernelExecutor& GetInstance();

    void Init(RankId rankId, size_t blockNum, uint32_t rankSize = 0);
    void Reset();

    // ---- 记录期首错 ----
    // kernel 在 host CPU 上“假装执行”，出错时无法像真机那样 Trap；这里把第一个错误
    // 记在 executor 上，由 launch 侧在每个 block 之后 / 落盘快照之前检查并中止。
    // 只保留首错：后续错误往往是首错的连锁反应，覆盖掉反而丢失根因。
    void ReportRecordError(const std::string& message) const;
    bool HasRecordError() const { return !recordError_.empty(); }
    const std::string& GetRecordError() const { return recordError_; }

    TaskId NextTaskId() { return taskIdGen_.fetch_add(1); }
    uint64_t GetCommId() const { return commId_; }
    const std::string& GetCommName() const { return commName_; }
    bool SetCommIdentity(uint64_t commId, const std::string& commName);
    RankId GetRankId() const { return rankId_; }
    uint32_t GetRankSize() const { return rankSize_; }
    DeviceId GetDeviceId(RankId rankId) const
    {
        return rankId < rankDeviceIds_.size() ? rankDeviceIds_[rankId] : UINT32_MAX;
    }
    bool SetDeviceId(RankId rankId, DeviceId deviceId);
    int64_t GetBlockNum() const { return aivCores_.size(); }
    std::shared_ptr<AivCore> GetAivCore(int64_t blockIdx);
    const std::vector<std::shared_ptr<AivCore>>& GetAivCores() const { return aivCores_; }
    std::vector<std::shared_ptr<AivCore>>& GetAivCores() { return aivCores_; }
    const AivOpParam& GetCurOp() const { return curOp_; }
    const Mem& GetInBuffer() const { return inBuffer_; }
    const Mem& GetOutBuffer() const { return outBuffer_; }
    uint64_t GetInputGlobalOffsetBase() const { return inputGlobalOffsetBase_; }
    uint64_t GetOutputGlobalOffsetBase() const { return outputGlobalOffsetBase_; }
    Mem GetCclBuffer(RankId rankId) const { return rankId < cclBuffer_.size() ? cclBuffer_[rankId] : Mem{}; }
    Mem GetAivCommInfoBuffer(RankId rankId) const
    {
        return rankId < aivCommInfoBuffer_.size() ? aivCommInfoBuffer_[rankId] : Mem{};
    }
    uint64_t GetUbBufferSize() const { return AIV_UB_SIZE; }
    const std::vector<Mem>& GetUbBufferInfos() const { return ubBufferInfos_; }
    Mem GetUbBuffer(BlockId blockId) const;
    bool AddUbBuffer(const Mem& buffer, void* hostAddr = nullptr);
    // UB 的 LocalTensor 持有虚拟地址（任务切片用），Get/SetValue 需要映射回宿主地址。
    // 严格校验 block 登记、区间非空、地址落界、宿主映射四件事；任一不满足返回 nullptr
    // 并上报首错，调用方不得把 nullptr 换成“退回虚拟地址”——那个地址不可解引用。
    void* GetUbHostPtr(BlockId blockId, uint64_t virtualAddr) const;
    // Test isolation only. Production code must retain hardware UB information
    // for the complete simulator lifecycle.
    void ClearUbBufferInfosForTest()
    {
        ubBufferInfos_.clear();
        ubHostAddrs_.clear();
    }
    void SetCurOp(const AivOpParam& opParam) { curOp_ = opParam; }
    void SetIoBuffer(
        uint64_t inBuffer, uint64_t inBufferSize, uint64_t outBuffer, uint64_t outBufferSize,
        uint64_t inputGlobalOffsetBase, uint64_t outputGlobalOffsetBase);
    void SetCommBuffer(
        RankId rankId, uint64_t cclBuffer, uint64_t cclBufferSize, uint64_t aivCommInfoBuffer,
        uint64_t aivCommInfoBufferSize);
    AivDataSlice ResolveGlobalDataSlice(
        uint64_t addr, uint64_t size, RankId* rankId = nullptr, BlockId ubBlockId = UINT32_MAX) const;

    // ---- AIV 直驱 URMA（Hcomm 层打桩）----
    // channel 元数据缓存：跨 launch 生命周期，按 (commId, handle) 复用；
    // 每 launch 的 channel 任务流与提交序号由 ClearUrmaLaunchState() 清理。
    uint64_t RegisterUrmaChannel(uint64_t channelHandle, RankId peerRank, uint32_t channelIndex, uint32_t portNum);
    SimUrmaChannelState* FindUrmaChannel(uint64_t channelHandle);
    const std::vector<SimUrmaChannelState>& GetUrmaChannels() const { return urmaChannels_; }
    // 追加效果任务/CommitEnd 到 channel 虚拟流，并统一打点 position。
    // 只补齐任务的归属字段（taskId/rank/device/block/queueId），不插入 channel。
    // 所有写接口都先 Prepare 到 pendingTasks，Commit/BatchCommit 时再统一插入。
    bool PrepareUrmaChannelTask(uint64_t channelHandle, const std::shared_ptr<AivTask>& task);
    // 推进提交序号，返回新的 commitSeq（从 1 开始）。
    uint64_t NextUrmaCommitSeq(SimUrmaChannelState& channel);
    void ClearUrmaLaunchState();

    // 子通信域 rank 表与 ChannelInfo 由 host 侧写入 buffIn，aiv_env_init 时抄到宿主侧缓存，
    // 记录期直接查表（不依赖尚未执行的 DataCopy 任务）。
    bool SetUrmaChannelInfo(
        const uint32_t* channelsPerRank, const uint64_t* channelHandles, const uint32_t* portNums, uint32_t rankSize);
    bool SetUrmaSubCommRanks(const std::vector<RankId>& ranks);
    RankId GetUrmaSubCommRank(uint32_t idx) const;
    uint32_t GetUrmaSubCommRankSize() const { return static_cast<uint32_t>(urmaSubCommRanks_.size()); }
    // 记录期查询本次 launch 的通道表（来自 host 写入 buffIn 的 AivUrmaChannelInfo）。
    uint32_t GetUrmaChannelsPerRank(RankId peerRank) const;
    uint64_t GetUrmaChannelHandle(RankId peerRank, uint32_t channelIndex) const;
    uint32_t GetUrmaPortNum(RankId peerRank, uint32_t channelIndex) const;
    // 供 kernel 侧 channelInfoPtr_ / subCommRanksPtr_ 指向的宿主缓存。
    // 注意：peer commInfo 基址就是 aivCommInfoBuffer_[rank].addr，不再单独维护一张表。
    const void* GetUrmaChannelInfoCache() const { return &urmaChannelInfoCache_; }
    const uint32_t* GetUrmaSubCommRanksData() const { return urmaSubCommRanks_.data(); }

    //   地址槽：本 rank 视角下各 owner 的 output 地址（已含请求方偏移），ReadPeerOutputAddr 用；
    //   视图表：各 owner 的 {deviceId, viewAddr, viewSize}，把"写到对端 output"的搬运解析成 OUTPUT 切片。
    void SetUrmaPeerOutputAddrs(std::vector<uint64_t> addrs) { urmaPeerOutputAddrs_ = std::move(addrs); }
    uint64_t GetUrmaPeerOutputAddr(RankId ownerRank) const
    {
        return ownerRank < urmaPeerOutputAddrs_.size() ? urmaPeerOutputAddrs_[ownerRank] : 0;
    }
    const std::vector<uint64_t>& GetUrmaPeerOutputAddrs() const { return urmaPeerOutputAddrs_; }

    void SetUrmaOutputViews(std::vector<SimUrmaOutputView> views) { urmaOutputViews_ = std::move(views); }
    const std::vector<SimUrmaOutputView>& GetUrmaOutputViews() const { return urmaOutputViews_; }

    void DumpAllTasks() const;

private:
    AivKernelExecutor();

private:
    std::atomic<TaskId> taskIdGen_{0}; // TaskId Generator
    // Communication-domain state persists across launches. SetCommIdentity()
    // clears rankDeviceIds_ only when the communicator primary key changes.
    uint64_t commId_{0};
    std::string commName_{};
    RankId rankId_{UINT32_MAX};
    uint32_t rankSize_{0};
    std::vector<std::shared_ptr<AivCore>> aivCores_{};
    AivOpParam curOp_{};

    Mem inBuffer_{};
    Mem outBuffer_{};
    uint64_t inputGlobalOffsetBase_{0};
    uint64_t outputGlobalOffsetBase_{0};
    std::vector<Mem> cclBuffer_{};
    std::vector<Mem> aivCommInfoBuffer_{};
    std::vector<DeviceId> rankDeviceIds_{};
    std::vector<Mem> ubBufferInfos_{};
    std::vector<void*> ubHostAddrs_{};

    // ---- AIV 直驱 URMA ----
    // 每 launch 的 channel 任务流；meta 段跨 launch 复用，tasks/submittedSeq 每次 launch 清零。
    std::vector<SimUrmaChannelState> urmaChannels_{};
    // channel 元数据缓存（handle -> peerRank/channelIndex/portNum），按通信域复用。
    std::map<uint64_t, SimUrmaChannelMeta> urmaChannelMeta_{};
    // 本次 launch 的通道表（来自 host 写入 buffIn 的 AivUrmaChannelInfo）。
    uint32_t urmaChannelInfoRankSize_{0};
    std::vector<uint32_t> urmaChannelsPerRank_{};
    std::vector<uint64_t> urmaChannelHandles_{};
    std::vector<uint32_t> urmaPortNums_{};
    // 本次 launch 的子通信域 rank 表（按 subCommRankLevel 选中的那一级）。
    std::vector<RankId> urmaSubCommRanks_{};
    // 供 kernel 侧指针语义使用的宿主缓存。
    SimUrmaChannelInfo urmaChannelInfoCache_{};
    // output 地址槽 + 视图表：每次 launch 由 env_init 从 buffIn 重新解析。
    std::vector<uint64_t> urmaPeerOutputAddrs_{};
    std::vector<SimUrmaOutputView> urmaOutputViews_{};
    // 记录期首错；空串表示本次 launch 尚未出错。Reset() 清空。
    mutable std::string recordError_{};
};
} // namespace AivSim

#endif // AIV_AI_CORE_STUB_H
