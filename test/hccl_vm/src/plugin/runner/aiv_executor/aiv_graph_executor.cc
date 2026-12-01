/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aiv_graph_executor.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>

#include "ai_core_stub.h"
#include "aiv_task_snapshot_loader.h"
#include "hccl_types.h"
#include "sim_log.h"
#include "sim_common_defs.h"
#include "store_sim_store_pub.h"

using HcclSim::HcclVmResult;

namespace {
// AIV runner 的 REDUCE 只接受 C++ 原生算术类型：8/16/32/64 位整型（有符号与无符号）与 FP32。
// FP16/BF16/HIF8/FP8 在仿真侧没有可用的原生表示——桩里 half/bfloat16_t 只是 int16_t、
// fp8_*/hifloat8_t 只是 int8_t 的别名（ascendc_stub/ascendc_base_stub.h）
// 故这些 dtype 一律显式判为不支持
constexpr HcclDataType kSupportedReduceDataTypes[]
    = {HcclDataType::HCCL_DATA_TYPE_INT8,   HcclDataType::HCCL_DATA_TYPE_UINT8,  HcclDataType::HCCL_DATA_TYPE_INT16,
       HcclDataType::HCCL_DATA_TYPE_UINT16, HcclDataType::HCCL_DATA_TYPE_INT32,  HcclDataType::HCCL_DATA_TYPE_UINT32,
       HcclDataType::HCCL_DATA_TYPE_INT64,  HcclDataType::HCCL_DATA_TYPE_UINT64, HcclDataType::HCCL_DATA_TYPE_FP32};

bool IsReduceDataTypeSupported(HcclDataType dataType)
{
    for (const auto& supported : kSupportedReduceDataTypes) {
        if (supported == dataType) {
            return true;
        }
    }
    return false;
}
} // namespace

static void AppendPipeTasksToQueue(
    const std::vector<std::shared_ptr<AivSim::AivTask>>& pipeTasks,
    std::queue<std::shared_ptr<AivSim::AivTask>>& taskQueue, uint32_t& maxTaskId, uint32_t& maxEventId,
    uint32_t& maxSyncRound)
{
    for (const auto& task : pipeTasks) {
        maxTaskId = std::max(maxTaskId, task->GetTaskId());
        if (task->GetTaskType() == AivSim::AivTaskType::SET_FLAG) {
            auto setFlagTask = std::dynamic_pointer_cast<AivSim::AivTaskSetFlag>(task);
            maxEventId = std::max(maxEventId, static_cast<uint32_t>(setFlagTask->GetEventId()));
        }
        if (task->GetTaskType() == AivSim::AivTaskType::WAIT_FLAG) {
            auto waitFlagTask = std::dynamic_pointer_cast<AivSim::AivTaskWaitFlag>(task);
            maxEventId = std::max(maxEventId, static_cast<uint32_t>(waitFlagTask->GetEventId()));
        }
        if (task->GetTaskType() == AivSim::AivTaskType::SYNC_ALL) {
            auto syncAllTask = std::dynamic_pointer_cast<AivSim::AivTaskSyncAll>(task);
            maxSyncRound = std::max(maxSyncRound, syncAllTask->GetSyncRound());
        }
        taskQueue.push(task);
    }
}

AivBlock::AivBlock(uint32_t blockIdx, size_t maxEventId) : blockIdx_(blockIdx)
{
    for (size_t i = 0; i <= maxEventId; ++i) {
        events_.push_back(false);
    }
}

bool AivGraphExecutor::Init()
{
    if (isInitialized_) {
        return true;
    }

    AivRuntimeTaskSnapshot taskSnapshot;
    std::string errorMessage;
    if (!AivTaskSnapshotLoader::LoadRuntimeTasks(deviceId_, launchIdx_, taskSnapshot, &errorMessage)) {
        HCCL_VM_ERROR(
            "failed to load aiv task snapshot, deviceId={}, launchIdx={}, reason={}", deviceId_, launchIdx_,
            errorMessage);
        return false;
    }

    aivBlocks_.clear();
    pipeBarrierRegisters_.clear();
    syncAllRegisters_.clear();
    aivTaskQueues_.clear();
    urmaCommitStarted_.clear();
    urmaDrainStarted_.clear();
    isInitialized_ = false;

    uint32_t maxTaskId = 0;
    uint32_t maxSyncRound = 0;
    for (const auto& block : taskSnapshot.blocks) {
        uint32_t maxEventId = 0;

        aivTaskQueues_.emplace_back();
        AppendPipeTasksToQueue(block.scalarTasks, aivTaskQueues_.back(), maxTaskId, maxEventId, maxSyncRound);

        aivTaskQueues_.emplace_back();
        AppendPipeTasksToQueue(block.mte2Tasks, aivTaskQueues_.back(), maxTaskId, maxEventId, maxSyncRound);

        aivTaskQueues_.emplace_back();
        AppendPipeTasksToQueue(block.mte3Tasks, aivTaskQueues_.back(), maxTaskId, maxEventId, maxSyncRound);

        HCCL_VM_TRACE(
            "blockIdx={}, scalarTaskCount={}, mte2TaskCount={}, mte3TaskCount={}, maxEventId={}", block.blockIdx,
            block.scalarTasks.size(), block.mte2Tasks.size(), block.mte3Tasks.size(), maxEventId);
        aivBlocks_.emplace_back(std::make_unique<AivBlock>(block.blockIdx, maxEventId));
    }

    // AIV URMA：每条 channel 一条 FIFO 队列，按快照顺序原样入队。
    // 队列内顺序天然表达"谁在谁之前"，跨队列只靠成对任务号（pairTaskId）做门控。
    for (const auto& channel : taskSnapshot.urmaChannels) {
        aivTaskQueues_.emplace_back();
        for (const auto& task : channel.tasks) {
            maxTaskId = std::max(maxTaskId, task->GetTaskId());
            aivTaskQueues_.back().push(task);
        }
        HCCL_VM_TRACE(
            "URMA channel queue appended, channelHandle=0x{:x}, taskCount={}", channel.channelHandle,
            channel.tasks.size());
    }

    for (uint32_t i = 0; i <= maxTaskId; ++i) {
        pipeBarrierRegisters_.push_back(false);
    }
    size_t pipeSize = aivBlocks_.size() * AivSim::AivCore::GetPipeNum();
    for (uint32_t i = 0; i <= maxSyncRound; ++i) {
        syncAllRegisters_.emplace_back(pipeSize, false);
    }

    HCCL_VM_DEBUG(
        "AivGraphExecutor init success: deviceId={}, launchIdx={}, blockNum={}, taskQueNum={}, pipeBarrierRegNum={}, "
        "syncAllRegNum={}",
        deviceId_, launchIdx_, aivBlocks_.size(), aivTaskQueues_.size(), pipeBarrierRegisters_.size(),
        syncAllRegisters_.size());

    isInitialized_ = true;
    return true;
}

bool AivGraphExecutor::HasTask() const
{
    for (const auto& queue : aivTaskQueues_) {
        if (!queue.empty()) {
            return true;
        }
    }
    return false;
}

HcclVmResult AivGraphExecutor::Execute()
{
    while (HasTask()) {
        // 每轮从头到尾遍历全部TaskQueue
        bool progressed = false; // 记录本轮是否有任务执行完毕
        for (auto& queue : aivTaskQueues_) {
            if (queue.empty()) {
                continue;
            }

            std::shared_ptr<AivSim::AivTask> task = queue.front();
            auto ret = ExecuteTaskDispatch(task);

            if (ret == HcclVmResult::HCCL_SIM_SUCCESS) {
                // Task执行完毕，从Queue中移除
                queue.pop();
                progressed = true;
            } else if (ret == HcclVmResult::HCCL_SIM_VRT_CONTINUE_CMD) {
                // Task暂时无法完成，需要先执行此AivGraph中的其他AivTask
                HCCL_VM_TRACE("AivTask not finish, taskId={}", task->GetTaskId());
            } else if (ret == HcclVmResult::HCCL_SIM_VRT_HOLD_CMD) {
                // Task暂时无法完成，可能需要其他AivGraph配合，但此AivGraph中的其他AivTask可能还可以完成，先执行其他AivTask
                HCCL_VM_TRACE("AivTask hold, taskId={}", task->GetTaskId());
            } else {
                // Task执行错误，返回错误码
                HCCL_VM_ERROR(
                    "AivTask execute failed, taskId={} ret={}", task->GetTaskId(), static_cast<uint32_t>(ret));
                return ret;
            }
        }

        if (!progressed) {
            // 此AivGraph每个TaskQueue都无法往下执行，需要让出Executor，让其他AivGraph先执行
            HCCL_VM_DEBUG("AivGraph Hold, deviceId={} launchIdx={}", deviceId_, launchIdx_);
            return HcclVmResult::HCCL_SIM_VRT_HOLD_CMD;
        }
    }
    // AivGraph的所有Task执行完毕
    return HcclVmResult::HCCL_SIM_SUCCESS;
}

HcclVmResult AivGraphExecutor::ExecuteTaskDispatch(std::shared_ptr<AivSim::AivTask> task)
{
    HCCL_VM_TRACE("Executing Task, taskId={}", task->GetTaskId());
    switch (task->GetTaskType()) {
        case AivSim::AivTaskType::MEM_COPY:
            return ExecuteTask(std::dynamic_pointer_cast<AivSim::AivTaskMemCopy>(task));
        case AivSim::AivTaskType::REDUCE:
            return ExecuteTask(std::dynamic_pointer_cast<AivSim::AivTaskReduce>(task));
        case AivSim::AivTaskType::COMPUTE:
            return ExecuteTask(std::dynamic_pointer_cast<AivSim::AivTaskCompute>(task));
        case AivSim::AivTaskType::WAIT_FLAG:
            return ExecuteTask(std::dynamic_pointer_cast<AivSim::AivTaskWaitFlag>(task));
        case AivSim::AivTaskType::SET_FLAG:
            return ExecuteTask(std::dynamic_pointer_cast<AivSim::AivTaskSetFlag>(task));
        case AivSim::AivTaskType::PIPE_BARRIER:
            return ExecuteTask(std::dynamic_pointer_cast<AivSim::AivTaskPipeBarrier>(task));
        case AivSim::AivTaskType::SYNC_ALL:
            return ExecuteTask(std::dynamic_pointer_cast<AivSim::AivTaskSyncAll>(task));
        case AivSim::AivTaskType::SEND_FLAG:
            return ExecuteTask(std::dynamic_pointer_cast<AivSim::AivTaskSendFlag>(task));
        case AivSim::AivTaskType::RECV_FLAG:
            return ExecuteTask(std::dynamic_pointer_cast<AivSim::AivTaskRecvFlag>(task));
        case AivSim::AivTaskType::TRANS_VALUE:
            return ExecuteTask(task);
        case AivSim::AivTaskType::COMMIT_START:
            return ExecuteTask(std::dynamic_pointer_cast<AivSim::AivTaskCommitStart>(task));
        case AivSim::AivTaskType::COMMIT_END:
            return ExecuteTask(std::dynamic_pointer_cast<AivSim::AivTaskCommitEnd>(task));
        case AivSim::AivTaskType::DRAIN_START:
            return ExecuteTask(std::dynamic_pointer_cast<AivSim::AivTaskDrainStart>(task));
        case AivSim::AivTaskType::DRAIN_END:
            return ExecuteTask(std::dynamic_pointer_cast<AivSim::AivTaskDrainEnd>(task));
        default:
            HCCL_VM_ERROR("Execute failed, unsupported taskType={:d}", static_cast<uint16_t>(task->GetTaskType()));
            return HcclVmResult::HCCL_SIM_VRT_ERROR_CMD;
    }
}

HcclVmResult AivGraphExecutor::ExecuteTask(std::shared_ptr<AivSim::AivTaskMemCopy> task)
{
    HCCL_VM_DEBUG("{}", task->Describe());

    if (task->GetSrc().GetSize() != task->GetDst().GetSize()) {
        HCCL_VM_ERROR("task invalid, len not match, taskId={:d}", task->GetTaskId());
        return HcclVmResult::HCCL_SIM_VRT_ERROR_CMD;
    }
    const size_t len = task->GetSrc().GetSize();

    VmUniquePtr src;
    if (GetAddrByOffset(task->GetSrc().GetVirtualAddr(), src) != HcclVmResult::HCCL_SIM_SUCCESS) {
        HCCL_VM_ERROR(
            "Transfer virtual-addr to addr failed, AivTaskId={} VirtualAddr={:#x}", task->GetTaskId(),
            task->GetSrc().GetVirtualAddr());
        return HcclVmResult::HCCL_SIM_E_INTERNAL;
    }

    VmUniquePtr dst;
    if (GetAddrByOffset(task->GetDst().GetVirtualAddr(), dst) != HcclVmResult::HCCL_SIM_SUCCESS) {
        HCCL_VM_ERROR(
            "Transfer virtual-addr to addr failed, AivTaskId={} VirtualAddr={:#x}", task->GetTaskId(),
            task->GetDst().GetVirtualAddr());
        return HcclVmResult::HCCL_SIM_E_INTERNAL;
    }

    std::memcpy(dst.get(), src.get(), len);
    return HcclVmResult::HCCL_SIM_SUCCESS;
}

HcclVmResult AivGraphExecutor::ExecuteTask(std::shared_ptr<AivSim::AivTaskReduce> task)
{
    HCCL_VM_DEBUG("{}", task->Describe());

    // dtype 是任务的静态属性，先按白名单拦截，不必等到地址解析完再判失败。
    const HcclDataType dataType = static_cast<HcclDataType>(task->GetDataType());
    if (!IsReduceDataTypeSupported(dataType)) {
        HCCL_VM_ERROR(
            "Reduce DataType not supported by AIV runner, taskId={:d} dataType={:d}, supported: "
            "INT8/UINT8/INT16/UINT16/INT32/UINT32/INT64/UINT64/FP32",
            task->GetTaskId(), task->GetDataType());
        return HcclVmResult::HCCL_SIM_VRT_ERROR_CMD;
    }

    if (task->GetSrc().GetSize() != task->GetDst().GetSize()) {
        HCCL_VM_ERROR("task invalid, len not match, taskId={:d}", task->GetTaskId());
        return HcclVmResult::HCCL_SIM_VRT_ERROR_CMD;
    }
    const size_t len = task->GetSrc().GetSize();

    VmUniquePtr src;
    if (GetAddrByOffset(task->GetSrc().GetVirtualAddr(), src) != HcclVmResult::HCCL_SIM_SUCCESS) {
        HCCL_VM_ERROR(
            "Transfer virtual-addr to addr failed, AivTaskId={} VirtualAddr={:#x}", task->GetTaskId(),
            task->GetSrc().GetVirtualAddr());
        return HcclVmResult::HCCL_SIM_E_INTERNAL;
    }

    VmUniquePtr dst;
    if (GetAddrByOffset(task->GetDst().GetVirtualAddr(), dst) != HcclVmResult::HCCL_SIM_SUCCESS) {
        HCCL_VM_ERROR(
            "Transfer virtual-addr to addr failed, AivTaskId={} VirtualAddr={:#x}", task->GetTaskId(),
            task->GetDst().GetVirtualAddr());
        return HcclVmResult::HCCL_SIM_E_INTERNAL;
    }

    // dtype 白名单已在入口校验，此处只做类型派发；default 仅作两侧同步失效时的兜底。
    switch (dataType) {
        case HcclDataType::HCCL_DATA_TYPE_INT8:
            return Reduce<int8_t>(src.get(), dst.get(), len, task->GetReduceOp());
        case HcclDataType::HCCL_DATA_TYPE_UINT8:
            return Reduce<uint8_t>(src.get(), dst.get(), len, task->GetReduceOp());
        case HcclDataType::HCCL_DATA_TYPE_INT16:
            return Reduce<int16_t>(src.get(), dst.get(), len, task->GetReduceOp());
        case HcclDataType::HCCL_DATA_TYPE_UINT16:
            return Reduce<uint16_t>(src.get(), dst.get(), len, task->GetReduceOp());
        case HcclDataType::HCCL_DATA_TYPE_INT32:
            return Reduce<int32_t>(src.get(), dst.get(), len, task->GetReduceOp());
        case HcclDataType::HCCL_DATA_TYPE_UINT32:
            return Reduce<uint32_t>(src.get(), dst.get(), len, task->GetReduceOp());
        case HcclDataType::HCCL_DATA_TYPE_INT64:
            return Reduce<int64_t>(src.get(), dst.get(), len, task->GetReduceOp());
        case HcclDataType::HCCL_DATA_TYPE_UINT64:
            return Reduce<uint64_t>(src.get(), dst.get(), len, task->GetReduceOp());
        case HcclDataType::HCCL_DATA_TYPE_FP32:
            return Reduce<float>(src.get(), dst.get(), len, task->GetReduceOp());
        default:
            HCCL_VM_ERROR(
                "Reduce DataType {:d} passed the dtype whitelist but has no dispatch branch, taskId={:d}",
                task->GetDataType(), task->GetTaskId());
            return HcclVmResult::HCCL_SIM_VRT_ERROR_CMD;
    }
}

template <typename T>
HcclVmResult AivGraphExecutor::Reduce(void* src, void* dst, size_t len, uint32_t reduceOp)
{
    if (len % sizeof(T) != 0) {
        HCCL_VM_ERROR("reduce length invalid, len={:d}", len);
        return HcclVmResult::HCCL_SIM_VRT_ERROR_CMD;
    }
    const size_t count = len / sizeof(T);

    T* srcArr = static_cast<T*>(src);
    T* dstArr = static_cast<T*>(dst);

    if (reduceOp == static_cast<uint32_t>(AivSim::ReduceOp::REDUCE_SUM)) {
        for (size_t i = 0; i < count; ++i) {
            dstArr[i] += srcArr[i];
        }
        return HcclVmResult::HCCL_SIM_SUCCESS;
    }

    if (reduceOp == static_cast<uint32_t>(AivSim::ReduceOp::REDUCE_MAX)) {
        for (size_t i = 0; i < count; ++i) {
            dstArr[i] = std::max(srcArr[i], dstArr[i]);
        }
        return HcclVmResult::HCCL_SIM_SUCCESS;
    }

    if (reduceOp == static_cast<uint32_t>(AivSim::ReduceOp::REDUCE_MIN)) {
        for (size_t i = 0; i < count; ++i) {
            dstArr[i] = std::min(srcArr[i], dstArr[i]);
        }
        return HcclVmResult::HCCL_SIM_SUCCESS;
    }

    HCCL_VM_ERROR("ReduceOp not supported, reduceOp={:d}", reduceOp);
    return HcclVmResult::HCCL_SIM_VRT_ERROR_CMD;
}

HcclVmResult AivGraphExecutor::ExecuteTask(std::shared_ptr<AivSim::AivTaskCompute> task)
{
    HCCL_VM_DEBUG("{}", task->Describe());

    if (task->GetSrc0().GetSize() != task->GetSrc1().GetSize()
        || task->GetSrc0().GetSize() != task->GetDst().GetSize()) {
        HCCL_VM_ERROR("task invalid, len not match, taskId={:d}", task->GetTaskId());
        return HcclVmResult::HCCL_SIM_VRT_ERROR_CMD;
    }
    const size_t len = task->GetSrc0().GetSize();

    VmUniquePtr src0;
    if (GetAddrByOffset(task->GetSrc0().GetVirtualAddr(), src0) != HcclVmResult::HCCL_SIM_SUCCESS) {
        HCCL_VM_ERROR(
            "Transfer virtual-addr to addr failed, AivTaskId={} VirtualAddr={:#x}", task->GetTaskId(),
            task->GetSrc0().GetVirtualAddr());
        return HcclVmResult::HCCL_SIM_E_INTERNAL;
    }

    VmUniquePtr src1;
    if (GetAddrByOffset(task->GetSrc1().GetVirtualAddr(), src1) != HcclVmResult::HCCL_SIM_SUCCESS) {
        HCCL_VM_ERROR(
            "Transfer virtual-addr to addr failed, AivTaskId={} VirtualAddr={:#x}", task->GetTaskId(),
            task->GetSrc1().GetVirtualAddr());
        return HcclVmResult::HCCL_SIM_E_INTERNAL;
    }

    VmUniquePtr dst;
    if (GetAddrByOffset(task->GetDst().GetVirtualAddr(), dst) != HcclVmResult::HCCL_SIM_SUCCESS) {
        HCCL_VM_ERROR(
            "Transfer virtual-addr to addr failed, AivTaskId={} VirtualAddr={:#x}", task->GetTaskId(),
            task->GetDst().GetVirtualAddr());
        return HcclVmResult::HCCL_SIM_E_INTERNAL;
    }

    switch (static_cast<HcclDataType>(task->GetDataType())) {
        case HcclDataType::HCCL_DATA_TYPE_INT16:
            return Compute<int16_t>(src0.get(), src1.get(), dst.get(), len, task->GetReduceOp());
        case HcclDataType::HCCL_DATA_TYPE_UINT16:
            return Compute<uint16_t>(src0.get(), src1.get(), dst.get(), len, task->GetReduceOp());
        case HcclDataType::HCCL_DATA_TYPE_FP32:
            return Compute<float>(src0.get(), src1.get(), dst.get(), len, task->GetReduceOp());
        case HcclDataType::HCCL_DATA_TYPE_INT32:
            return Compute<int32_t>(src0.get(), src1.get(), dst.get(), len, task->GetReduceOp());
        case HcclDataType::HCCL_DATA_TYPE_UINT32:
            return Compute<uint32_t>(src0.get(), src1.get(), dst.get(), len, task->GetReduceOp());
        case HcclDataType::HCCL_DATA_TYPE_INT8:
            return Compute<int8_t>(src0.get(), src1.get(), dst.get(), len, task->GetReduceOp());
        case HcclDataType::HCCL_DATA_TYPE_UINT8:
            return Compute<uint8_t>(src0.get(), src1.get(), dst.get(), len, task->GetReduceOp());
        case HcclDataType::HCCL_DATA_TYPE_INT64:
            return Compute<int64_t>(src0.get(), src1.get(), dst.get(), len, task->GetReduceOp());
        case HcclDataType::HCCL_DATA_TYPE_UINT64:
            return Compute<uint64_t>(src0.get(), src1.get(), dst.get(), len, task->GetReduceOp());
        default:
            HCCL_VM_ERROR(
                "Compute DataType not supported, taskId={:d} dataType={:d}", task->GetTaskId(), task->GetDataType());
            return HcclVmResult::HCCL_SIM_VRT_ERROR_CMD;
    }
}

template <typename T>
HcclVmResult AivGraphExecutor::Compute(void* src0, void* src1, void* dst, size_t len, uint32_t reduceOp)
{
    if (len % sizeof(T) != 0) {
        HCCL_VM_ERROR("compute length invalid, len={:d}", len);
        return HcclVmResult::HCCL_SIM_VRT_ERROR_CMD;
    }
    const size_t count = len / sizeof(T);

    T* src0Arr = static_cast<T*>(src0);
    T* src1Arr = static_cast<T*>(src1);
    T* dstArr = static_cast<T*>(dst);

    if (reduceOp == static_cast<uint32_t>(AivSim::ReduceOp::REDUCE_SUM)) {
        for (size_t i = 0; i < count; ++i) {
            dstArr[i] = src0Arr[i] + src1Arr[i];
        }
        return HcclVmResult::HCCL_SIM_SUCCESS;
    }

    if (reduceOp == static_cast<uint32_t>(AivSim::ReduceOp::REDUCE_MAX)) {
        for (size_t i = 0; i < count; ++i) {
            dstArr[i] = std::max(src0Arr[i], src1Arr[i]);
        }
        return HcclVmResult::HCCL_SIM_SUCCESS;
    }

    if (reduceOp == static_cast<uint32_t>(AivSim::ReduceOp::REDUCE_MIN)) {
        for (size_t i = 0; i < count; ++i) {
            dstArr[i] = std::min(src0Arr[i], src1Arr[i]);
        }
        return HcclVmResult::HCCL_SIM_SUCCESS;
    }

    HCCL_VM_ERROR("ReduceOp not supported, reduceOp={:d}", reduceOp);
    return HcclVmResult::HCCL_SIM_VRT_ERROR_CMD;
}

HcclVmResult AivGraphExecutor::ExecuteTask(std::shared_ptr<AivSim::AivTaskSetFlag> task)
{
    if (task->GetBlockId() >= aivBlocks_.size()) {
        HCCL_VM_ERROR(
            "SetFlag task blockIdx out of range, taskId={}, blockIdx={}, aivBlocksSize={}", task->GetTaskId(),
            task->GetBlockId(), aivBlocks_.size());
        return HcclVmResult::HCCL_SIM_E_INTERNAL;
    }
    auto& events = aivBlocks_[task->GetBlockId()]->GetEvents();
    events[task->GetEventId()] = true;
    return HcclVmResult::HCCL_SIM_SUCCESS;
}

HcclVmResult AivGraphExecutor::ExecuteTask(std::shared_ptr<AivSim::AivTaskWaitFlag> task)
{
    if (task->GetBlockId() >= aivBlocks_.size()) {
        HCCL_VM_ERROR(
            "WaitFlag task blockIdx out of range, taskId={}, blockIdx={}, aivBlocksSize={}", task->GetTaskId(),
            task->GetBlockId(), aivBlocks_.size());
        return HcclVmResult::HCCL_SIM_E_INTERNAL;
    }
    auto& events = aivBlocks_[task->GetBlockId()]->GetEvents();
    if (events[task->GetEventId()]) {
        events[task->GetEventId()] = false;
        return HcclVmResult::HCCL_SIM_SUCCESS;
    }
    return HcclVmResult::HCCL_SIM_VRT_CONTINUE_CMD;
}

HcclVmResult AivGraphExecutor::ExecuteTask(std::shared_ptr<AivSim::AivTaskPipeBarrier> task)
{
    pipeBarrierRegisters_[task->GetTaskId()] = true;
    bool pass = true;
    for (const auto groupTaskId : task->GetBarrierGroupTaskIds()) {
        if (!pipeBarrierRegisters_[groupTaskId]) {
            pass = false;
            break;
        }
    }
    return pass ? HcclVmResult::HCCL_SIM_SUCCESS : HcclVmResult::HCCL_SIM_VRT_CONTINUE_CMD;
}

HcclVmResult AivGraphExecutor::ExecuteTask(std::shared_ptr<AivSim::AivTaskSyncAll> task)
{
    if (task->GetBlockId() >= aivBlocks_.size()) {
        HCCL_VM_ERROR(
            "SyncAll task blockIdx out of range, taskId={}, blockIdx={}, aivBlocksSize={}", task->GetTaskId(),
            task->GetBlockId(), aivBlocks_.size());
        return HcclVmResult::HCCL_SIM_E_INTERNAL;
    }
    size_t curRound = task->GetSyncRound();
    size_t registerIdx = task->GetBlockId() * AivSim::AivCore::GetPipeNum() + static_cast<size_t>(task->GetCurPipe());
    syncAllRegisters_[curRound][registerIdx] = true;
    HCCL_VM_TRACE(
        "Executing SyncAll, taskId={}, syncRound={}, registerIdx={}", task->GetTaskId(), curRound, registerIdx);

    bool pass = true;
    for (bool val : syncAllRegisters_[curRound]) {
        if (!val) {
            pass = false;
            break;
        }
    }
    return pass ? HcclVmResult::HCCL_SIM_SUCCESS : HcclVmResult::HCCL_SIM_VRT_CONTINUE_CMD;
}

HcclVmResult AivGraphExecutor::ExecuteTask(std::shared_ptr<AivSim::AivTaskSendFlag> task)
{
    HCCL_VM_DEBUG("{}", task->Describe());

    VmUniquePtr flagBuffer;
    if (GetAddrByOffset(task->GetFlagBuffer().GetVirtualAddr(), flagBuffer) != HcclVmResult::HCCL_SIM_SUCCESS) {
        HCCL_VM_ERROR(
            "Transfer virtual-addr to addr failed, AivTaskId={} VirtualAddr={:#x}", task->GetTaskId(),
            task->GetFlagBuffer().GetVirtualAddr());
        return HcclVmResult::HCCL_SIM_E_INTERNAL;
    }

    // 旧 AIV 的 flag 是 4B，URMA 的 notify 槽是 8B；按 producer 记录的宽度写，
    // 高字节补 0，避免读到槽位里的残留值。
    const uint32_t width = task->GetFlagWidth();
    if (width == 0U || width > sizeof(uint64_t)
        || (task->GetFlagBuffer().GetSize() != 0U && width > task->GetFlagBuffer().GetSize())) {
        HCCL_VM_ERROR(
            "SendFlag width invalid, taskId={}, width={}, bufferSize={}", task->GetTaskId(), width,
            task->GetFlagBuffer().GetSize());
        return HcclVmResult::HCCL_SIM_VRT_ERROR_CMD;
    }
    uint64_t flagValue = static_cast<uint64_t>(static_cast<uint32_t>(task->GetFlagValue()));
    std::memcpy(flagBuffer.get(), &flagValue, width);
    return HcclVmResult::HCCL_SIM_SUCCESS;
}

HcclVmResult AivGraphExecutor::ExecuteTask(std::shared_ptr<AivSim::AivTaskRecvFlag> task)
{
    HCCL_VM_DEBUG("{}", task->Describe());

    VmUniquePtr flagBuffer;
    if (GetAddrByOffset(task->GetFlagBuffer().GetVirtualAddr(), flagBuffer) != HcclVmResult::HCCL_SIM_SUCCESS) {
        HCCL_VM_ERROR(
            "Transfer virtual-addr to addr failed, AivTaskId={} VirtualAddr={:#x}", task->GetTaskId(),
            task->GetFlagBuffer().GetVirtualAddr());
        return HcclVmResult::HCCL_SIM_E_INTERNAL;
    }

    const uint32_t width = task->GetFlagWidth();
    if (width == 0U || width > sizeof(uint64_t)
        || (task->GetFlagBuffer().GetSize() != 0U && width > task->GetFlagBuffer().GetSize())) {
        HCCL_VM_ERROR(
            "RecvFlag width invalid, taskId={}, width={}, bufferSize={}", task->GetTaskId(), width,
            task->GetFlagBuffer().GetSize());
        return HcclVmResult::HCCL_SIM_VRT_ERROR_CMD;
    }
    uint64_t curFlagValue = 0;
    std::memcpy(&curFlagValue, flagBuffer.get(), width);

    if ((curFlagValue & 0xFFFFFFFFULL) != static_cast<uint32_t>(task->GetFlagValue())) {
        return HcclVmResult::HCCL_SIM_VRT_HOLD_CMD;
    }

    if (task->GetClearAfter()) {
        // 与真机 WaitNotify(clearAfter=true) 一致：消费后把槽位写回 0，
        // 否则下一轮同值通知会被上一轮的残留值“假唤醒”。
        uint64_t zero = 0;
        std::memcpy(flagBuffer.get(), &zero, width);
    }
    return HcclVmResult::HCCL_SIM_SUCCESS;
}

HcclVmResult AivGraphExecutor::ExecuteTask(std::shared_ptr<AivSim::AivTask> task)
{
    HCCL_VM_DEBUG("{}", task->Describe());

    // 真机内联区只承载 sizeof(T) 字节原始数据；这里按字节导出后原样写入 dst。
    uint8_t rawValue[AivSim::AIV_WQE_INLINE_MAX_BYTES] = {};
    const uint32_t valueSize = task->ExportInlineValue(rawValue, sizeof(rawValue));
    if (valueSize == 0U || valueSize > AivSim::AIV_WQE_INLINE_MAX_BYTES) {
        HCCL_VM_ERROR("TransValue size invalid, taskId={}, valueSize={}", task->GetTaskId(), valueSize);
        return HcclVmResult::HCCL_SIM_VRT_ERROR_CMD;
    }

    const AivSim::AivDataSlice* dstSlicePtr = task->GetInlineValueDst();
    if (dstSlicePtr == nullptr) {
        HCCL_VM_ERROR("TransValue task has no dst slice, taskId={}", task->GetTaskId());
        return HcclVmResult::HCCL_SIM_E_INTERNAL;
    }
    const AivSim::AivDataSlice& dstSlice = *dstSlicePtr;
    if (dstSlice.GetSize() != 0U && valueSize > dstSlice.GetSize()) {
        HCCL_VM_ERROR(
            "TransValue dst too small, taskId={}, valueSize={}, dstSize={}", task->GetTaskId(), valueSize,
            dstSlice.GetSize());
        return HcclVmResult::HCCL_SIM_VRT_ERROR_CMD;
    }

    VmUniquePtr dst;
    if (GetAddrByOffset(dstSlice.GetVirtualAddr(), dst) != HcclVmResult::HCCL_SIM_SUCCESS) {
        HCCL_VM_ERROR(
            "Transfer virtual-addr to addr failed, AivTaskId={} VirtualAddr={:#x}", task->GetTaskId(),
            dstSlice.GetVirtualAddr());
        return HcclVmResult::HCCL_SIM_E_INTERNAL;
    }
    std::memcpy(dst.get(), rawValue, valueSize);
    return HcclVmResult::HCCL_SIM_SUCCESS;
}

HcclVmResult AivGraphExecutor::ExecuteTask(std::shared_ptr<AivSim::AivTaskCommitStart> task)
{
    // 自己执行完即“本组已激活”：CommitEnd 用它自己的任务号来等。
    urmaCommitStarted_.insert(task->GetTaskId());
    HCCL_VM_TRACE("URMA CommitStart executed, taskId={}", task->GetTaskId());
    return HcclVmResult::HCCL_SIM_SUCCESS;
}

HcclVmResult AivGraphExecutor::ExecuteTask(std::shared_ptr<AivSim::AivTaskCommitEnd> task)
{
    // 跨队列依赖：本组 CommitStart 还在 AIV scalar 队列里没执行时，本任务不消费队首。
    if (urmaCommitStarted_.count(task->GetPairTaskId()) == 0U) {
        HCCL_VM_TRACE(
            "URMA CommitEnd held by CommitStart, taskId={}, pair={}", task->GetTaskId(), task->GetPairTaskId());
        return HcclVmResult::HCCL_SIM_VRT_CONTINUE_CMD;
    }
    HCCL_VM_TRACE(
        "URMA CommitEnd executed, taskId={}, channelHandle=0x{:x}", task->GetTaskId(), task->GetChannelHandle());
    return HcclVmResult::HCCL_SIM_SUCCESS;
}

HcclVmResult AivGraphExecutor::ExecuteTask(std::shared_ptr<AivSim::AivTaskDrainStart> task)
{
    // 自己执行完即“排空点已到达”：DrainEnd 用它自己的任务号来等。
    urmaDrainStarted_.insert(task->GetTaskId());
    HCCL_VM_TRACE(
        "URMA DrainStart executed, taskId={}, channelHandle=0x{:x}", task->GetTaskId(), task->GetChannelHandle());
    return HcclVmResult::HCCL_SIM_SUCCESS;
}

HcclVmResult AivGraphExecutor::ExecuteTask(std::shared_ptr<AivSim::AivTaskDrainEnd> task)
{
    // 跨队列依赖：channel 队列里的 DrainStart 执行前，本任务不消费队首。
    if (urmaDrainStarted_.count(task->GetPairTaskId()) == 0U) {
        HCCL_VM_TRACE("URMA DrainEnd held by DrainStart, taskId={}, pair={}", task->GetTaskId(), task->GetPairTaskId());
        return HcclVmResult::HCCL_SIM_VRT_CONTINUE_CMD;
    }
    HCCL_VM_TRACE("URMA DrainEnd executed, taskId={}", task->GetTaskId());
    return HcclVmResult::HCCL_SIM_SUCCESS;
}
