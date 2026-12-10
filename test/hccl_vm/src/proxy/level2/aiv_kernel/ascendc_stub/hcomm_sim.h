/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AIV_HCOMM_SIM_H
#define AIV_HCOMM_SIM_H

// 仿真桩：对应 devkit 的 adv_api/hcomm/hcomm.h（AscendC::Hcomm）。
//
// 设计要点（与 AIV URMA 落地方案一致）：
//   1. 所有写接口（单通道 commit=true/false、batch）的效果任务都先暂存到
//      channel.pendingTasks；在 Commit / BatchCommit 之前不进入 channel；
//   2. Commit / BatchCommit 时，把 CommitEnd 插到组头（AIV 把这一组下发给 channel），
//      随后统一插入本组效果任务；AIV 侧只放 CommitStart；
//   3. Drain 在记录期不阻塞：DrainStart 插到目标组尾部（channel 完成点），
//      DrainEnd 留在 AIV scalar（等待返回）；
//   4. 本模型不建模 WQE 位域、SQ/CQ 环绕、门铃、CQE owner/entryIdx。
//
// 未实现的组合（AtomicFAA/AtomicCAS、多通道、scatter/gather）一律返回失败，
// 不允许“空实现返回成功”，否则会得到虚假的正确结果。

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <type_traits>
#include <vector>

#include "aiv_task.h"
#include "ai_core_stub.h"
#include "hcomm_sim_types.h"
#include "hccl_types.h"
#include "sim_log.h"

namespace AscendC {
namespace HcommSim {
    constexpr int32_t HCOMM_SIM_SUCCESS = 0;
    constexpr int32_t HCOMM_SIM_FAILED = -1;
    constexpr uint32_t HCOMM_SIM_BATCH_SLOT_BYTES = 64U;
    constexpr uint32_t HCOMM_SIM_URMA_NOTIFY_BYTES = 8U;

    __aicore__ inline AivSim::AivKernelExecutor& Executor() { return AivSim::AivKernelExecutor::GetInstance(); }

    // 单条 WQE 占用的 WQEBB 数，与真机 PostSend/BatchPostSend 的口径一致：
    //   普通写      SQE 48 + SGE 16        = 64  → 1 WQEBB
    //   带 notify   SQE 48 + Notify 32 + SGE 16 = 96 → 2 WQEBB
    //   inline 写   SQE 48 + 内联值 8      = 56  → 1 WQEBB
    __aicore__ inline uint32_t WqeBbCount(bool withNotify) { return withNotify ? 2U : 1U; }

    // batch 容量校验。真机在 BatchPostSend 里以
    //   preSqCnt > bufferCapacity || wqeBbCount > bufferCapacity - preSqCnt
    // 做 TRAP；这里改成可诊断的失败，并记录首错。
    // 注意：真机 batchCount_ 按 WQE 条数封顶 128，因此“128 条里含 notify”会得到
    // 129~256 WQEBB，必然触发容量检查——这正是本次要让它可触发的那条矛盾。
    __aicore__ inline bool ReserveBatchSlots(UbcBatchHandle& handle, uint32_t need, const char* who)
    {
        const uint32_t capacity = handle.bufferCapacity;
        if (handle.pendingWqeBb > capacity || need > capacity - handle.pendingWqeBb) {
            HCCL_VM_ERROR(
                "[Hcomm] batch buffer capacity exceeded, who={}, handle=0x{:x}, capacity={}WQEBB, "
                "used={}WQEBB, need={}WQEBB",
                who, handle.channelHandle, capacity, handle.pendingWqeBb, need);
            Executor().ReportRecordError("Hcomm batch buffer capacity exceeded");
            return false;
        }
        handle.pendingWqeBb += need;
        return true;
    }

    // 地址 -> 数据切片；失败返回 false（调用方必须报错，不能静默生成空任务）。
    __aicore__ inline bool ResolveSlice(uint64_t addr, uint64_t size, AivSim::AivDataSlice& slice)
    {
        if (addr == 0 || size == 0) {
            return false;
        }
        slice = Executor().ResolveGlobalDataSlice(addr, size);
        return slice.GetDeviceId() != UINT32_MAX;
    }

    __aicore__ inline AivSim::SimUrmaChannelState* LookupChannel(uint64_t channelHandle, const char* who)
    {
        AivSim::SimUrmaChannelState* channel = Executor().FindUrmaChannel(channelHandle);
        if (channel == nullptr) {
            HCCL_VM_ERROR("[Hcomm] {} refers to an unregistered URMA channel, handle=0x{:x}", who, channelHandle);
            Executor().ReportRecordError(std::string("Hcomm channel is not registered: ") + who);
        }
        return channel;
    }

    // 归约数据类型：真机 WriteReduceNbi<T> 把 T 映射成硬件 reduce 操作码（HCOMM_URMA_REDUCE_DATA_TYPE），
    // 仿真里落到 HcclDataType。只支持真机模板允许的 7 种类型。
    template <typename T>
    __aicore__ inline uint32_t ReduceDataTypeOf()
    {
        if constexpr (std::is_same_v<T, int8_t>) {
            return static_cast<uint32_t>(HCCL_DATA_TYPE_INT8);
        } else if constexpr (std::is_same_v<T, int16_t>) {
            return static_cast<uint32_t>(HCCL_DATA_TYPE_INT16);
        } else if constexpr (std::is_same_v<T, int32_t>) {
            return static_cast<uint32_t>(HCCL_DATA_TYPE_INT32);
        } else if constexpr (std::is_same_v<T, uint32_t>) {
            return static_cast<uint32_t>(HCCL_DATA_TYPE_UINT32);
        } else if constexpr (std::is_same_v<T, float>) {
            return static_cast<uint32_t>(HCCL_DATA_TYPE_FP32);
        } else {
            static_assert(
                !std::is_same_v<T, T>,
                "WriteReduceNbi only supports int8_t/int16_t/int32_t/uint32_t/half/float/bfloat16_t "
                "(half/bfloat16_t share the int16_t alias in this stub)");
            return static_cast<uint32_t>(HCCL_DATA_TYPE_RESERVED);
        }
    }

    // 所有效果任务都先暂存在 pendingTasks；commit 时把 CommitEnd 插到组头，
    // 随后统一插入本组效果任务。scalar 侧只放 CommitStart（AIV 的 commit 动作）。
    // 空提交不伪造有效提交组。
    __aicore__ inline int32_t SubmitCommitGroup(AivSim::SimUrmaChannelState& channel)
    {
        if (channel.pendingTasks.empty()) {
            return HCOMM_SIM_SUCCESS;
        }
        auto core = Executor().GetAivCore(GetBlockIdx());
        if (core == nullptr) {
            HCCL_VM_ERROR("[Hcomm] get AIV core failed, blockIdx={}", GetBlockIdx());
            return HCOMM_SIM_FAILED;
        }
        const uint64_t channelHandle = channel.meta.channelHandle;
        // 提交序只用于对账（快照里的 submittedSeq 与 checker 侧 CommitEnd 计数一致）。
        (void)Executor().NextUrmaCommitSeq(channel);
        const uint32_t operationCount = static_cast<uint32_t>(channel.pendingTasks.size());

        // AIV 侧 commit 动作：先登记 CommitStart，再准备 channel 侧的 CommitEnd。
        auto commitStart = std::make_shared<AivSim::AivTaskCommitStart>();
        core->AppendScalar(commitStart);

        auto commitEnd = std::make_shared<AivSim::AivTaskCommitEnd>();
        if (!Executor().PrepareUrmaChannelTask(channelHandle, commitEnd)) {
            return HCOMM_SIM_FAILED;
        }
        // 任务号在入队时才分配，这里再互相登记任务号（Checker 用自己的 taskId->node 映射连线）。
        commitStart->SetPairTaskId(commitEnd->GetTaskId());
        commitEnd->SetPairTaskId(commitStart->GetTaskId());

        // 组头 CommitEnd + 本组效果任务一次性插入；效果任务此刻才进入 channel。
        std::vector<std::shared_ptr<AivSim::AivTask>> groupTasks;
        groupTasks.reserve(1U + static_cast<size_t>(operationCount));
        groupTasks.push_back(commitEnd);
        groupTasks.insert(groupTasks.end(), channel.pendingTasks.begin(), channel.pendingTasks.end());
        channel.tasks.insert(channel.tasks.end(), groupTasks.begin(), groupTasks.end());

        channel.pendingTasks.clear();
        return HCOMM_SIM_SUCCESS;
    }

    // 所有写接口（单通道 / batch）都先暂存；Commit/BatchCommit 时统一插入 channel。
    __aicore__ inline int32_t
    AppendEffectTask(AivSim::SimUrmaChannelState& channel, const std::shared_ptr<AivSim::AivTask>& task)
    {
        if (!Executor().PrepareUrmaChannelTask(channel.meta.channelHandle, task)) {
            return HCOMM_SIM_FAILED;
        }
        channel.pendingTasks.push_back(task);
        return HCOMM_SIM_SUCCESS;
    }
} // namespace HcommSim

template <CommProtocol commProtocol = COMM_PROTOCOL_UB_CTP>
class Hcomm {
public:
    using Self = Hcomm<commProtocol>;

    /*!
     * @brief Initialize Hcomm workspace（保留对齐/长度校验，只记录不做硬件语义）
     */
    __aicore__ inline int32_t Init(__ubuf__ uint8_t* buff, uint32_t len)
    {
        return CheckWorkspace(reinterpret_cast<uint64_t>(buff), len);
    }

    template <typename T>
    __aicore__ inline int32_t Init(const LocalTensor<T>& buff, uint32_t len)
    {
        return CheckWorkspace(buff.GetPhyAddr(), len);
    }

    /*!
     * @brief 创建 batch 句柄：只记录 channel 与 UB 工作区，不创建任务、不碰任何环。
     */
    template <typename T, typename U>
    __aicore__ inline BatchHandle<T> MakeBatchHandle(
        T channel, const LocalTensor<U>& buff, uint32_t buffLen, GM_ADDR remoteAddr = nullptr,
        GM_ADDR localAddr = nullptr)
    {
        (void)remoteAddr; // 只表示“选择远端注册内存”，不代替本次 dst/src
        (void)localAddr;  // devkit 当前版本未使用
        BatchHandle<T> handle{};
        const uint64_t channelHandle = static_cast<uint64_t>(channel);
        AivSim::SimUrmaChannelState* state = HcommSim::LookupChannel(channelHandle, "MakeBatchHandle");
        if (state == nullptr) {
            return handle;
        }
        // 新 batch 必须在上一批已 BatchCommit 之后创建；否则暂存任务会跨批混在一起。
        if (!state->pendingTasks.empty() || state->pendingWqeBb != 0U) {
            HCCL_VM_ERROR(
                "[Hcomm] MakeBatchHandle while the previous batch is still uncommitted, handle=0x{:x}, "
                "pendingTasks={}, pendingWqeBb={}",
                channelHandle, state->pendingTasks.size(), state->pendingWqeBb);
            HcommSim::Executor().ReportRecordError("Hcomm previous batch is still uncommitted");
            return handle;
        }
        if (buffLen < HcommSim::HCOMM_SIM_BATCH_SLOT_BYTES) {
            HCCL_VM_ERROR("[Hcomm] batch workspace too small, handle=0x{:x}, buffLen={}", channelHandle, buffLen);
            HcommSim::Executor().ReportRecordError("Hcomm batch workspace is too small");
            return handle;
        }
        handle.channelHandle = channelHandle;
        handle.buffer
            = LocalTensor<uint8_t>{TPosition::LCM, const_cast<void*>(static_cast<const void*>(buff.GetPtr())), buffLen};
        handle.bufferCapacity = buffLen / HcommSim::HCOMM_SIM_BATCH_SLOT_BYTES;
        handle.pending = 0;
        handle.valid = true;
        return handle;
    }

    /*!
     * @brief 单 ChannelHandle 的 batch 句柄即其本身；多通道（shared-Jetty 通道组）未建模，显式拒绝。
     *
     * MultiChannelHandle 由 host 侧 MakeMultiChannelHandle(comm, sharedQueueTag, channelDescs, num, ...)
     * 创建，代表一组共享同一 jetty/队列的通道。kernel 用 GetHandleRef(channelIndex) 选逻辑通道，
     * 再用返回的 batch 句柄提交，使同一条任务流按需落到不同通道/远端 MR。
     * 当前 hccl 的 AIV URMA 算法（AllGather/AllToAllV）不使用它：AivUrmaChannelInfo 里每个
     * (peerRank, ch) 存的是独立 ChannelHandle，kernel 直接按 channel 逐个提交。
     * 因此这里不建模；一旦有算法使用，会在录制期显式失败，而不是产出错误的任务图。
     */
    template <typename T, typename HandleTraits<T>::ChannelType* = nullptr>
    __aicore__ inline BatchHandle<T>& GetHandleRef(T& batchHandle, uint32_t channelIndex, GM_ADDR remoteAddr = nullptr)
    {
        (void)remoteAddr;
        if constexpr (std::is_same_v<T, UbcBatchHandle>) {
            (void)channelIndex;
            return batchHandle;
        } else {
            // MultiChannelHandle 的逻辑通道选择尚未建模，先报首错；返回内层句柄仅满足类型契约。
            HCCL_VM_ERROR("[Hcomm] multi-channel GetHandleRef is not supported in simulation");
            HcommSim::Executor().ReportRecordError("multi-channel GetHandleRef is not supported");
            return batchHandle.handle;
        }
    }

    // ---- 写类接口 ----
    //
    // 与 devkit 一致的三族重载，靠模板参数区分：
    //   1) <commit, commitPipe, reqPipe, config>(ChannelHandle, …)  单通道立即提交：PostSend + 可选门铃；
    //   2) <config, T, HandleTraits<T>::ChannelType*>(T& batch, …)  批量攒 WQE：BatchPostSend，只占容量不提交；
    //   3) 同上但带 const BufDesc*：scatter/gather 批量，当前显式失败。
    // config 是编译期 NTTP（kernel 传的是 static constexpr UrmaWqeEntry），odr/fence/cqe/inlineEn
    // 必须编译期确定；T 决定 batch 句柄类型；最后一个模板参数是 SFINAE 约束（只接受有 ChannelType 的句柄）。

    template <
        bool commit = true, pipe_t commitPipe = PIPE_S, pipe_t reqPipe = PIPE_MTE3,
        auto const& config = URMA_DEFAULT_CFG>
    __aicore__ inline int32_t WriteNbi(ChannelHandle channel, GM_ADDR dst, GM_ADDR src, uint64_t len)
    {
        (void)commitPipe;
        (void)reqPipe;
        AivSim::SimUrmaChannelState* state = HcommSim::LookupChannel(channel, "WriteNbi");
        if (state == nullptr) {
            return HcommSim::HCOMM_SIM_FAILED;
        }
        const int32_t ret = AppendMemCopy(*state, dst, src, len);
        if (ret != HcommSim::HCOMM_SIM_SUCCESS) {
            return ret;
        }
        return commit ? HcommSim::SubmitCommitGroup(*state) : HcommSim::HCOMM_SIM_SUCCESS;
    }

    template <auto const& config = URMA_DEFAULT_CFG, typename T, typename HandleTraits<T>::ChannelType* = nullptr>
    __aicore__ inline int32_t WriteNbi(T& batchHandle, GM_ADDR dst, GM_ADDR src, uint32_t len)
    {
        AivSim::SimUrmaChannelState* state = ResolveBatchChannel(batchHandle, "WriteNbi");
        if (state == nullptr) {
            return HcommSim::HCOMM_SIM_FAILED;
        }
        if (!HcommSim::ReserveBatchSlots(batchHandle, HcommSim::WqeBbCount(false), "WriteNbi")) {
            return HcommSim::HCOMM_SIM_FAILED;
        }
        batchHandle.pending++;
        // 真机 BatchPostSend 同时推进 preSqCnt（未提交 WQEBB 数）与 cqHead（cqe != 0 时）。
        state->pendingWqeBb += HcommSim::WqeBbCount(false);
        const int32_t ret = AppendMemCopy(*state, dst, src, len);
        if (ret != HcommSim::HCOMM_SIM_SUCCESS) {
            return ret;
        }
        return HcommSim::HCOMM_SIM_SUCCESS;
    }

    template <auto const& config = URMA_DEFAULT_CFG, typename T, typename HandleTraits<T>::ChannelType* = nullptr>
    __aicore__ inline int32_t WriteNbi(T& batchHandle, GM_ADDR dst, const BufDesc* srcDescs, uint32_t srcNum)
    {
        (void)batchHandle;
        (void)dst;
        (void)srcDescs;
        (void)srcNum;
        (void)config;
        HCCL_VM_ERROR("[Hcomm] scatter/gather WriteNbi is not supported in simulation");
        HcommSim::Executor().ReportRecordError("scatter/gather WriteNbi is not supported");
        return HcommSim::HCOMM_SIM_FAILED;
    }

    template <
        typename T, bool commit = true, pipe_t commitPipe = PIPE_S, pipe_t reqPipe = PIPE_MTE3,
        auto const& config = URMA_INLINE_CFG>
    __aicore__ inline int32_t WriteValueNbi(ChannelHandle channel, GM_ADDR dst, T value)
    {
        (void)commitPipe;
        (void)reqPipe;
        static_assert(
            sizeof(T) <= AivSim::AIV_WQE_INLINE_MAX_BYTES, "WriteValueNbi inline value must fit the WQE inline area");
        AivSim::SimUrmaChannelState* state = HcommSim::LookupChannel(channel, "WriteValueNbi");
        if (state == nullptr) {
            return HcommSim::HCOMM_SIM_FAILED;
        }
        AivSim::AivDataSlice dstSlice{};
        if (!HcommSim::ResolveSlice(reinterpret_cast<uint64_t>(dst), sizeof(T), dstSlice)) {
            HCCL_VM_ERROR(
                "[Hcomm] WriteValueNbi destination is not a valid device address, dst=0x{:x}",
                static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dst)));
            return HcommSim::HCOMM_SIM_FAILED;
        }

        auto task = std::make_shared<AivSim::AivTaskTransValue<T>>(dstSlice, value, state->meta.channelHandle);
        const int32_t ret = HcommSim::AppendEffectTask(*state, task);
        if (ret != HcommSim::HCOMM_SIM_SUCCESS) {
            return ret;
        }
        return commit ? HcommSim::SubmitCommitGroup(*state) : HcommSim::HCOMM_SIM_SUCCESS;
    }

    template <
        typename T, HcommUrmaReduceOp reduceOp, bool commit = true, pipe_t commitPipe = PIPE_S,
        pipe_t reqPipe = PIPE_MTE3, auto const& config = URMA_DEFAULT_CFG>
    __aicore__ inline int32_t WriteReduceNbi(ChannelHandle channel, GM_ADDR dst, GM_ADDR src, uint64_t count)
    {
        (void)commitPipe;
        (void)reqPipe;
        AivSim::SimUrmaChannelState* state = HcommSim::LookupChannel(channel, "WriteReduceNbi");
        if (state == nullptr) {
            return HcommSim::HCOMM_SIM_FAILED;
        }
        const uint64_t len = count * sizeof(T);
        AivSim::AivDataSlice srcSlice{};
        AivSim::AivDataSlice dstSlice{};
        if (!HcommSim::ResolveSlice(reinterpret_cast<uint64_t>(src), len, srcSlice)
            || !HcommSim::ResolveSlice(reinterpret_cast<uint64_t>(dst), len, dstSlice)) {
            HCCL_VM_ERROR(
                "[Hcomm] WriteReduceNbi address invalid, src=0x{:x}, dst=0x{:x}, len={}",
                static_cast<uint64_t>(reinterpret_cast<uintptr_t>(src)),
                static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dst)), len);
            return HcommSim::HCOMM_SIM_FAILED;
        }

        const uint32_t dataType = HcommSim::ReduceDataTypeOf<T>();
        uint32_t simReduceOp = static_cast<uint32_t>(AivSim::ReduceOp::REDUCE_RESERVED);
        switch (reduceOp) {
            case HcommUrmaReduceOp::MAX:
                simReduceOp = static_cast<uint32_t>(AivSim::ReduceOp::REDUCE_MAX);
                break;
            case HcommUrmaReduceOp::MIN:
                simReduceOp = static_cast<uint32_t>(AivSim::ReduceOp::REDUCE_MIN);
                break;
            case HcommUrmaReduceOp::SUM:
                simReduceOp = static_cast<uint32_t>(AivSim::ReduceOp::REDUCE_SUM);
                break;
            default:
                // 与真机的 static_assert 口径一致：未覆盖的归约操作必须显式失败
                HCCL_VM_ERROR("[Hcomm] WriteReduceNbi does not support reduceOp={}", static_cast<uint32_t>(reduceOp));
                HcommSim::Executor().ReportRecordError("Hcomm WriteReduceNbi reduceOp is not supported");
                return HcommSim::HCOMM_SIM_FAILED;
        }
        auto task = std::make_shared<AivSim::AivTaskReduce>(srcSlice, dstSlice, dataType, simReduceOp);
        const int32_t ret = HcommSim::AppendEffectTask(*state, task);
        if (ret != HcommSim::HCOMM_SIM_SUCCESS) {
            return ret;
        }
        return commit ? HcommSim::SubmitCommitGroup(*state) : HcommSim::HCOMM_SIM_SUCCESS;
    }

    template <
        bool commit = true, pipe_t commitPipe = PIPE_S, pipe_t reqPipe = PIPE_MTE3,
        auto const& config = URMA_DEFAULT_CFG>
    __aicore__ inline int32_t WriteWithNotifyNbi(
        ChannelHandle channel, GM_ADDR dst, GM_ADDR src, uint64_t len, GM_ADDR notifyAddr, uint64_t notifyVal)
    {
        (void)commitPipe;
        (void)reqPipe;
        AivSim::SimUrmaChannelState* state = HcommSim::LookupChannel(channel, "WriteWithNotifyNbi");
        if (state == nullptr) {
            return HcommSim::HCOMM_SIM_FAILED;
        }
        int32_t ret = AppendMemCopy(*state, dst, src, len);
        if (ret != HcommSim::HCOMM_SIM_SUCCESS) {
            return ret;
        }
        ret = AppendSendFlag(*state, notifyAddr, notifyVal);
        if (ret != HcommSim::HCOMM_SIM_SUCCESS) {
            return ret;
        }
        return commit ? HcommSim::SubmitCommitGroup(*state) : HcommSim::HCOMM_SIM_SUCCESS;
    }

    template <auto const& config = URMA_DEFAULT_CFG, typename T, typename HandleTraits<T>::ChannelType* = nullptr>
    __aicore__ inline int32_t
    WriteWithNotifyNbi(T& batchHandle, GM_ADDR dst, GM_ADDR src, uint32_t len, GM_ADDR notifyAddr, uint64_t notifyVal)
    {
        AivSim::SimUrmaChannelState* state = ResolveBatchChannel(batchHandle, "WriteWithNotifyNbi");
        if (state == nullptr) {
            return HcommSim::HCOMM_SIM_FAILED;
        }
        if (!HcommSim::ReserveBatchSlots(batchHandle, HcommSim::WqeBbCount(true), "WriteWithNotifyNbi")) {
            return HcommSim::HCOMM_SIM_FAILED;
        }
        int32_t ret = AppendMemCopy(*state, dst, src, len);
        if (ret != HcommSim::HCOMM_SIM_SUCCESS) {
            return ret;
        }
        batchHandle.pending++;
        ret = AppendSendFlag(*state, notifyAddr, notifyVal);
        if (ret == HcommSim::HCOMM_SIM_SUCCESS) {
            batchHandle.pending++;
            state->pendingWqeBb += HcommSim::WqeBbCount(true);
        }
        return ret;
    }

    // ---- 读类接口 ----

    template <
        bool commit = true, pipe_t commitPipe = PIPE_S, pipe_t reqPipe = PIPE_MTE3,
        auto const& config = URMA_DEFAULT_CFG>
    __aicore__ inline int32_t ReadNbi(ChannelHandle channel, GM_ADDR dst, GM_ADDR src, uint64_t len)
    {
        (void)commitPipe;
        (void)reqPipe;
        AivSim::SimUrmaChannelState* state = HcommSim::LookupChannel(channel, "ReadNbi");
        if (state == nullptr) {
            return HcommSim::HCOMM_SIM_FAILED;
        }
        const int32_t ret = AppendMemCopy(*state, dst, src, len);
        if (ret != HcommSim::HCOMM_SIM_SUCCESS) {
            return ret;
        }
        return commit ? HcommSim::SubmitCommitGroup(*state) : HcommSim::HCOMM_SIM_SUCCESS;
    }

    template <auto const& config = URMA_DEFAULT_CFG, typename T, typename HandleTraits<T>::ChannelType* = nullptr>
    __aicore__ inline int32_t ReadNbi(T& batchHandle, GM_ADDR dst, GM_ADDR src, uint32_t len)
    {
        AivSim::SimUrmaChannelState* state = ResolveBatchChannel(batchHandle, "ReadNbi");
        if (state == nullptr) {
            return HcommSim::HCOMM_SIM_FAILED;
        }
        if (!HcommSim::ReserveBatchSlots(batchHandle, HcommSim::WqeBbCount(false), "ReadNbi")) {
            return HcommSim::HCOMM_SIM_FAILED;
        }
        batchHandle.pending++;
        state->pendingWqeBb += HcommSim::WqeBbCount(false);
        const int32_t ret = AppendMemCopy(*state, dst, src, len);
        if (ret != HcommSim::HCOMM_SIM_SUCCESS) {
            return ret;
        }
        return HcommSim::HCOMM_SIM_SUCCESS;
    }

    template <auto const& config = URMA_DEFAULT_CFG, typename T, typename HandleTraits<T>::ChannelType* = nullptr>
    __aicore__ inline int32_t ReadNbi(T& batchHandle, const BufDesc* dstDescs, uint32_t dstNum, GM_ADDR src)
    {
        (void)batchHandle;
        (void)dstDescs;
        (void)dstNum;
        (void)src;
        (void)config;
        HCCL_VM_ERROR("[Hcomm] scatter/gather ReadNbi is not supported in simulation");
        HcommSim::Executor().ReportRecordError("scatter/gather ReadNbi is not supported");
        return HcommSim::HCOMM_SIM_FAILED;
    }

    // ---- 原子操作与锁 ----

    template <
        typename T, bool commit = true, pipe_t commitPipe = PIPE_S, pipe_t reqPipe = PIPE_MTE3,
        auto const& config = URMA_DEFAULT_CFG>
    __aicore__ inline int32_t AtomicFAA(ChannelHandle channel, GM_ADDR dst, GM_ADDR fetchAddr, T addVal)
    {
        (void)channel;
        (void)dst;
        (void)fetchAddr;
        (void)addVal;
        (void)commit;
        (void)commitPipe;
        (void)reqPipe;
        (void)config;
        // 当前算法不用；未实现 fetchAddr 语义前必须显式失败，不能空实现成功。
        HCCL_VM_ERROR("[Hcomm] AtomicFAA is not supported in simulation");
        HcommSim::Executor().ReportRecordError("AtomicFAA is not supported");
        return HcommSim::HCOMM_SIM_FAILED;
    }

    template <
        typename T, bool commit = true, pipe_t commitPipe = PIPE_S, pipe_t reqPipe = PIPE_MTE3,
        auto const& config = URMA_DEFAULT_CFG>
    __aicore__ inline int32_t AtomicCAS(ChannelHandle channel, GM_ADDR dst, GM_ADDR fetchAddr, T compareVal, T swapVal)
    {
        (void)channel;
        (void)dst;
        (void)fetchAddr;
        (void)compareVal;
        (void)swapVal;
        (void)commit;
        (void)commitPipe;
        (void)reqPipe;
        (void)config;
        HCCL_VM_ERROR("[Hcomm] AtomicCAS is not supported in simulation");
        HcommSim::Executor().ReportRecordError("AtomicCAS is not supported");
        return HcommSim::HCOMM_SIM_FAILED;
    }

    /*!
     * @brief 当前算法前提是“一个 block 独占它负责的 channel”，因此锁直接成功。
     *        若将来出现跨 block 共享 channel，这里必须改成真实仲裁，不能继续无条件成功。
     */
    __aicore__ inline int32_t Lock(ChannelHandle channel)
    {
        if (HcommSim::LookupChannel(channel, "Lock") == nullptr) {
            return HcommSim::HCOMM_SIM_FAILED;
        }
        return HcommSim::HCOMM_SIM_SUCCESS;
    }

    __aicore__ inline int32_t Unlock(ChannelHandle channel)
    {
        if (HcommSim::LookupChannel(channel, "Unlock") == nullptr) {
            return HcommSim::HCOMM_SIM_FAILED;
        }
        return HcommSim::HCOMM_SIM_SUCCESS;
    }

    // ---- 提交与等待 ----

    template <pipe_t pipe = PIPE_S>
    __aicore__ inline int32_t Commit(ChannelHandle channel)
    {
        AivSim::SimUrmaChannelState* state = HcommSim::LookupChannel(channel, "Commit");
        if (state == nullptr) {
            return HcommSim::HCOMM_SIM_FAILED;
        }
        return HcommSim::SubmitCommitGroup(*state);
    }

    template <typename T, typename HandleTraits<T>::ChannelType* = nullptr>
    __aicore__ inline int32_t BatchCommit(T& batchHandle)
    {
        AivSim::SimUrmaChannelState* state = ResolveBatchChannel(batchHandle, "BatchCommit");
        if (state == nullptr) {
            return HcommSim::HCOMM_SIM_FAILED;
        }
        // 真机 BatchCommit 对 preSqCnt==0 直接 TRAP（不存在“空批提交”）；
        // 这里同样报错，避免把无任务的提交当成一次有效提交组。
        if (batchHandle.pendingWqeBb == 0U) {
            HCCL_VM_ERROR("[Hcomm] BatchCommit without any batched WQE, handle=0x{:x}", batchHandle.channelHandle);
            HcommSim::Executor().ReportRecordError("Hcomm BatchCommit without batched WQE");
            return HcommSim::HCOMM_SIM_FAILED;
        }
        const int32_t ret = HcommSim::SubmitCommitGroup(*state);
        if (ret == HcommSim::HCOMM_SIM_SUCCESS) {
            batchHandle.pending = 0;
            batchHandle.pendingWqeBb = 0;
            // 本批 WQE 已经通过门铃进入 SQ，channel 上不再有"未提交"的 WQEBB。
            state->pendingWqeBb = 0;
        }
        return ret;
    }

    /*!
     * @brief 记录期 Drain 不阻塞：DrainStart 追加到 channel 队尾，DrainEnd 留 AIV scalar。
     *
     * 真机 Drain(channel) 等的是 cqHead（已请求的 CQE 数）。记录期不建模 CQE，
     * 这里只表达"到此为止的完成边界"：DrainStart 直接追加在当前 channel 队列末尾，
     * 排在它前面的组就是本次等待的对象，不再用 CQE 数反推目标组。
     *
     * 如果还有已填但未提交的 WQE（batch 的 preSqCnt != 0，或单通道
     * commit=false 还没 Commit），真机 Drain 会一直自旋；记录期不能自旋，这里直接报错。
     */
    template <pipe_t pipe = PIPE_MTE3>
    __aicore__ inline int32_t Drain(ChannelHandle channel)
    {
        AivSim::SimUrmaChannelState* state = HcommSim::LookupChannel(channel, "Drain");
        if (state == nullptr) {
            return HcommSim::HCOMM_SIM_FAILED;
        }
        if (state->pendingWqeBb != 0U || !state->pendingTasks.empty()) {
            HCCL_VM_ERROR(
                "[Hcomm] Drain on a channel with uncommitted WQE would block forever on real hardware, "
                "channel=0x{:x}, uncommittedWqeBb={}, pendingTasks={}",
                channel, state->pendingWqeBb, state->pendingTasks.size());
            HcommSim::Executor().ReportRecordError("Hcomm Drain with uncommitted WQE");
            return HcommSim::HCOMM_SIM_FAILED;
        }
        auto core = HcommSim::Executor().GetAivCore(GetBlockIdx());
        if (core == nullptr) {
            HCCL_VM_ERROR("[Hcomm] get AIV core failed, blockIdx={}", GetBlockIdx());
            return HcommSim::HCOMM_SIM_FAILED;
        }

        // DrainStart：channel 侧的完成点，直接追加到队尾。
        auto drainStart = std::make_shared<AivSim::AivTaskDrainStart>();
        if (!HcommSim::Executor().PrepareUrmaChannelTask(channel, drainStart)) {
            return HcommSim::HCOMM_SIM_FAILED;
        }
        state->tasks.push_back(drainStart);

        // DrainEnd 是 AIV 侧的等待返回：DrainStart 完成后才轮到它。
        auto drainEnd = std::make_shared<AivSim::AivTaskDrainEnd>();
        // 任务号在入队时才分配：必须先 Append 拿到 drainEnd 的 taskId，再互相登记。
        core->AppendScalar(drainEnd);
        // 只登记成对关系：DrainStart 在队尾，前后位置本身就表达了"等哪些组"。
        drainStart->SetPairTaskId(drainEnd->GetTaskId());
        drainEnd->SetPairTaskId(drainStart->GetTaskId());
        return HcommSim::HCOMM_SIM_SUCCESS;
    }

    template <pipe_t pipe = PIPE_S, typename T, typename HandleTraits<T>::ChannelType* = nullptr>
    __aicore__ inline int32_t Drain(T& batchHandle)
    {
        // 真机 batch Drain 要求 preSqCnt == 0（未提交就 Drain 直接 Trap）；
        // 这里保留同样的约束，避免把"忘了 BatchCommit"当成一次有效等待。
        if (batchHandle.pendingWqeBb != 0U) {
            HCCL_VM_ERROR(
                "[Hcomm] batch Drain without BatchCommit, handle=0x{:x}, pendingWqeBb={}",
                static_cast<uint64_t>(batchHandle.channelHandle), batchHandle.pendingWqeBb);
            HcommSim::Executor().ReportRecordError("Hcomm Drain with uncommitted batched WQE");
            return HcommSim::HCOMM_SIM_FAILED;
        }
        return Drain<pipe>(static_cast<ChannelHandle>(batchHandle.channelHandle));
    }

private:
    __aicore__ inline int32_t CheckWorkspace(uint64_t addr, uint32_t len) const
    {
        constexpr uint32_t alignment = 32U;
        if (len < 512U) {
            HCCL_VM_ERROR("[Hcomm] Init workspace is too small, len={}", len);
            HcommSim::Executor().ReportRecordError("Hcomm workspace is too small");
            return HcommSim::HCOMM_SIM_FAILED;
        }
        // addr==0 表示调用方（仿真里的 TBuf）没有真实 UB 后端：只记录不解释，
        // 因为本方案不复刻 workspace 内部布局。非零地址仍按 32B 对齐校验。
        if (addr != 0 && (addr % alignment) != 0) {
            HCCL_VM_ERROR("[Hcomm] Init workspace must be 32-byte aligned, addr=0x{:x}", addr);
            HcommSim::Executor().ReportRecordError("Hcomm workspace is not 32-byte aligned");
            return HcommSim::HCOMM_SIM_FAILED;
        }
        return HcommSim::HCOMM_SIM_SUCCESS;
    }

    template <typename T>
    __aicore__ inline AivSim::SimUrmaChannelState* ResolveBatchChannel(T& batchHandle, const char* who)
    {
        if (!batchHandle.valid) {
            HCCL_VM_ERROR("[Hcomm] {} uses an uninitialized batch handle", who);
            HcommSim::Executor().ReportRecordError("Hcomm batch handle is uninitialized");
            return nullptr;
        }
        return HcommSim::LookupChannel(static_cast<uint64_t>(batchHandle.channelHandle), who);
    }

    __aicore__ inline int32_t
    AppendMemCopy(AivSim::SimUrmaChannelState& channel, GM_ADDR dst, GM_ADDR src, uint64_t len)
    {
        AivSim::AivDataSlice srcSlice{};
        AivSim::AivDataSlice dstSlice{};
        if (!HcommSim::ResolveSlice(reinterpret_cast<uint64_t>(src), len, srcSlice)
            || !HcommSim::ResolveSlice(reinterpret_cast<uint64_t>(dst), len, dstSlice)) {
            HCCL_VM_ERROR(
                "[Hcomm] write address is not resolvable, src=0x{:x}, dst=0x{:x}, len={}",
                static_cast<uint64_t>(reinterpret_cast<uintptr_t>(src)),
                static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dst)), len);
            return HcommSim::HCOMM_SIM_FAILED;
        }
        auto task = std::make_shared<AivSim::AivTaskMemCopy>(srcSlice, dstSlice);
        return HcommSim::AppendEffectTask(channel, task);
    }

    __aicore__ inline int32_t
    AppendSendFlag(AivSim::SimUrmaChannelState& channel, GM_ADDR notifyAddr, uint64_t notifyVal)
    {
        AivSim::AivDataSlice notifySlice{};
        if (!HcommSim::ResolveSlice(
                reinterpret_cast<uint64_t>(notifyAddr), HcommSim::HCOMM_SIM_URMA_NOTIFY_BYTES, notifySlice)) {
            HCCL_VM_ERROR(
                "[Hcomm] notify address is not resolvable, addr=0x{:x}",
                static_cast<uint64_t>(reinterpret_cast<uintptr_t>(notifyAddr)));
            return HcommSim::HCOMM_SIM_FAILED;
        }
        if (notifyVal > static_cast<uint64_t>(std::numeric_limits<AivSim::flag_t>::max())) {
            HCCL_VM_ERROR(
                "[Hcomm] notify value exceeds flag width, value={}, max={}", notifyVal,
                static_cast<uint64_t>(std::numeric_limits<AivSim::flag_t>::max()));
            HcommSim::Executor().ReportRecordError("Hcomm notify value exceeds flag width");
            return HcommSim::HCOMM_SIM_FAILED;
        }
        auto task = std::make_shared<AivSim::AivTaskSendFlag>(
            channel.meta.peerRank, notifySlice, static_cast<AivSim::flag_t>(notifyVal));
        return HcommSim::AppendEffectTask(channel, task);
    }
};
} // namespace AscendC

#endif // AIV_HCOMM_SIM_H
