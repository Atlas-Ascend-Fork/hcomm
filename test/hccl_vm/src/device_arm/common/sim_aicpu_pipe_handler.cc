/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "sim_aicpu_pipe_handler.h"
#include "sim_aicpu_pipe_msg.h"
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <thread>
#include <unistd.h>
#include <string>
#include <utility>
#include <vector>
#include <map>
#include <dlfcn.h>
#include "sim_log.h"
#include "sim_common_api.h"
#include "sim_capacity_limits.h"
#include "barrier_real_wait.h"
#include "operation_data/operation_data_ops.h"
#include "hccl_device_pub.h"
#include "store_sim_memory_manager.h"
#include "store_sim_shm_ops.h"
#include "store_sim_comm_pool_policy.h"
#include "sim_kernel_lib_mgr.h"
#include "sim_task_identity.h"
#include "sim_hixl_capture.h"
#include "hcomm_inner/dpu_sync_layout.h"

namespace sim {

namespace {
    // 通信域池映射：memName → {映射基址, 池大小}
    std::map<std::string, std::pair<void*, size_t>> g_commPoolMappings;

    // HostDPU 排空屏障：等待 aicpu kernel 返回前等 DPU 侧 ci==pi 排空
    // pi/ci 取自 namecard kernel 的 sqDesc，生命周期随通信域池映射（释放时按区间清除）
    std::vector<std::pair<uint64_t, uint64_t>> g_dpuSqCursors; // {piAddr, ciAddr}

    void CaptureDpuSqNamecard(const void* argsPtr)
    {
        if (argsPtr == nullptr) {
            return;
        }
        const auto* param = reinterpret_cast<const hccl::DpuQueueNamecardParam*>(argsPtr);
        if (param->sqDesc.piAddr == 0 || param->sqDesc.ciAddr == 0) {
            return;
        }
        for (const auto& cur : g_dpuSqCursors) {
            if (cur.first == param->sqDesc.piAddr) {
                return;
            }
        }
        g_dpuSqCursors.emplace_back(param->sqDesc.piAddr, param->sqDesc.ciAddr);
    }

    void DrainDpuSq()
    {
        constexpr auto logInterval = std::chrono::seconds(10);
        const auto drainTimeout = std::chrono::seconds(GetHcclExecTimeoutSeconds());
        for (const auto& cur : g_dpuSqCursors) {
            const auto* pi = reinterpret_cast<const uint32_t*>(cur.first);
            const auto* ci = reinterpret_cast<const uint32_t*>(cur.second);
            const auto deadline = std::chrono::steady_clock::now() + drainTimeout;
            auto nextLogTime = std::chrono::steady_clock::time_point::min();
            while (__atomic_load_n(ci, __ATOMIC_ACQUIRE) != __atomic_load_n(pi, __ATOMIC_ACQUIRE)) {
                const auto now = std::chrono::steady_clock::now();
                if (now >= nextLogTime) {
                    HCCL_VM_INFO(
                        "Draining DPU SQ piAddr={:#x} pi={} ci={}", cur.first, __atomic_load_n(pi, __ATOMIC_ACQUIRE),
                        __atomic_load_n(ci, __ATOMIC_ACQUIRE));
                    nextLogTime = now + logInterval;
                }
                if (now >= deadline) {
                    HCCL_VM_ERROR(
                        "DPU SQ drain timeout after {}s, piAddr={:#x} pi={} ci={}", drainTimeout.count(), cur.first,
                        __atomic_load_n(pi, __ATOMIC_ACQUIRE), __atomic_load_n(ci, __ATOMIC_ACQUIRE));
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
        }
    }

    // 映射释放时按区间清除其内 SQ 游标，防 DrainDpuSq 轮询悬空/被复用地址
    void PurgeDpuSqCursorsInRange(const void* base, size_t size)
    {
        const char* lo = static_cast<const char*>(base);
        const char* hi = lo + size;
        g_dpuSqCursors.erase(
            std::remove_if(
                g_dpuSqCursors.begin(), g_dpuSqCursors.end(),
                [&](const auto& cur) {
                    const char* pi = reinterpret_cast<const char*>(cur.first);
                    return pi >= lo && pi < hi;
                }),
            g_dpuSqCursors.end());
    }
} // namespace

void CleanupCommPoolMappings()
{
    for (const auto& entry : g_commPoolMappings) {
        ShmClose(entry.second.first);
    }
    g_commPoolMappings.clear();
    g_dpuSqCursors.clear(); // 游标与映射同生命周期，进程收尾一并清空
}

int HandlePipeCmdSetDevId(uint8_t* payload, uint32_t payloadLen)
{
    SetDevIdPayload* req = reinterpret_cast<SetDevIdPayload*>(payload);
    uint32_t curRankId = static_cast<uint32_t>(req->rankId);
    uint64_t curDeviceKey = req->deviceKey;
    SetCurRankId(curRankId);
    SetCurDeviceKey(curDeviceKey);
    // 设备侧实际收到的身份参数（host aclrtSetDevice 下发）：commRank=通信 rank、
    // deviceKey=Device 表主键（与逻辑设备号不同口径，不按名称混用）
    HCCL_VM_INFO(
        "Process[{}] PIPE_RSP_SET_DEV_ID, set commRank = [{}], deviceKey(DeviceIdPrimaryKey) = [{}]", getpid(),
        curRankId, curDeviceKey);
    uint64_t donePayload = 0;
    DeviceSendMsg(PIPE_RSP_SET_DEV_ID, &donePayload, sizeof(donePayload));
    return 0;
}

int HandlePipeCmdGetDevPtr(uint8_t* payload, uint32_t payloadLen)
{
    if (payloadLen != sizeof(DevMemOpPayload)) {
        RspGetDevPtrPayload donePayload{};
        DeviceSendMsg(PIPE_RSP_GET_DEV_PTR, &donePayload, sizeof(donePayload));
        return -1;
    }
    DevMemOpPayload* req = reinterpret_cast<DevMemOpPayload*>(payload);
    RspGetDevPtrPayload donePayload{};
    void* shmptr = nullptr;
    if (req->fixedVa != 0) {
        size_t mappedSize = 0;
        const char* backingName = req->useCommPool ? sim::CommPoolPolicy::kPoolName : req->memName;
        shmptr = ShmOpen(backingName, &mappedSize, reinterpret_cast<void*>(req->fixedVa), req->size);
    } else if (req->useCommPool) {
        const auto it = g_commPoolMappings.find(req->memName);
        if (it != g_commPoolMappings.end()) {
            shmptr = it->second.first;
        } else {
            size_t poolSize = 0;
            // 不使用按池名缓存的 AcquireMemByName：每次 ShmOpen 都建立独立 MAP_SHARED 映射。
            shmptr = ShmOpen(sim::CommPoolPolicy::kPoolName, &poolSize);
            if (shmptr != nullptr && (req->size == 0 || req->size > poolSize)) {
                HCCL_VM_ERROR("pool mapping size invalid: requested {}, pool {}", req->size, poolSize);
                ShmClose(shmptr);
                shmptr = nullptr;
            }
            if (shmptr != nullptr) {
                g_commPoolMappings.emplace(req->memName, std::make_pair(shmptr, poolSize));
            }
        }
    } else {
        shmptr = sim::MemoryManager::GetInstance().AcquireMemByName(req->memName);
    }
    if (shmptr == nullptr) {
        donePayload.ptr = 0;
        HCCL_VM_ERROR("acquire {} shm failed.", req->memName);
    } else {
        donePayload.ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(shmptr));
    }
    HCCL_VM_DEBUG("[device] acquire {} shm ptr:{:p}", req->memName, shmptr);
    DeviceSendMsg(PIPE_RSP_GET_DEV_PTR, &donePayload, sizeof(donePayload));
    return 0;
}

static int ExecuteAicpuKernel(uint32_t rankId, ExecKernelPayload* kernelReq, void* argsPtr, uint32_t argsLen)
{
    std::string kernelSo = kernelReq->soName;
    std::string kernelName = kernelReq->kernelName;

    HCCL_VM_DEBUG("rankId[{}] kernel[{}] started", rankId, kernelName);
    std::string libDir = InstallPath::ResolveToInstallRoot("lib/" + GetArchStr()) + "/" + kernelSo;
    KernelFn fn = sim::KernelLibManager::GetInstance().GetOrLoadFunc(libDir, kernelName);
    if (!fn) {
        HCCL_VM_ERROR("rankId[{}] kernel[{}] failed to resolve function in {}", rankId, kernelName, libDir);
        return -1;
    }

    if (argsPtr == nullptr) {
        HCCL_VM_ERROR("[device] rankId[{}] init func handle failed null ptr.", rankId);
        return -1;
    }

    if (!PrepareHixlCapture(kernelName, argsPtr, argsLen)) {
        HCCL_VM_ERROR("invalid HiXL payload capture input, kernel={}", kernelName);
        return -1;
    }
    uint32_t kernelRet = fn(argsPtr);
    if (kernelRet != 0) {
        HCCL_VM_ERROR("rankId[{}] kernel[{}] returned error: {}", rankId, kernelName, kernelRet);
        return static_cast<int>(kernelRet);
    }
    HCCL_VM_DEBUG("rankId[{}] kernel[{}] finished", rankId, kernelName);
    return 0;
}

int HandlePipeCmdExecKernel(uint8_t* payload, uint32_t payloadLen)
{
    if (payloadLen < sizeof(ExecKernelPayload)) {
        HCCL_VM_ERROR("[device] EXEC_KERNEL payload too small: {} < {}", payloadLen, sizeof(ExecKernelPayload));
        RspExecKernelPayload donePayload{};
        donePayload.status = -1;
        DeviceSendMsg(PIPE_RSP_EXEC_KERNEL, &donePayload, sizeof(donePayload));
        return -1;
    }

    ExecKernelPayload* kernelReq = reinterpret_cast<ExecKernelPayload*>(payload);
    uint32_t rankId = 0;
    GetCurRankId(&rankId);
    std::string kernelName(kernelReq->kernelName);
    uint32_t argsLen = payloadLen - sizeof(ExecKernelPayload);
    void* argsPtr = payload + sizeof(ExecKernelPayload);
    HCCL_VM_DEBUG("[device] rankId[{}] executing kernel:{}, argsLen:{}", rankId, kernelName, argsLen);

    // namecard kernel 携带 SQ 游标地址（device 视角），捕获供算子 kernel 后排空使用。
    if (kernelName == "RunDpuQueueNamecardRestore") {
        CaptureDpuSqNamecard(argsPtr);
    }

    uint64_t commId = 0;
    uint32_t opRankId = 0;
    uint32_t opDeviceId = 0;
    if (kernelReq->opDetailId != 0) {
        // 只使用 host 随本次 kernel 显式传入的算子记录，不按时间或 pid 猜测。
        if (sim::operation::QueryOpDetailIdentity(kernelReq->opDetailId, commId, opRankId, opDeviceId) != 0
            || commId == 0) {
            HCCL_VM_ERROR("[device] invalid task identity for opDetailId={}, commId={}", kernelReq->opDetailId, commId);
            RspExecKernelPayload donePayload{-1};
            DeviceSendMsg(PIPE_RSP_EXEC_KERNEL, &donePayload, sizeof(donePayload));
            return -1;
        }
        // InsertOpTask 仍通过该值把 device 任务写入本次 opDetail 的任务表；
        // 它不参与任务 metadata 的身份生成。
        sim::operation::CurrOpDetailId() = kernelReq->opDetailId;
        sim::SetBarrierGateContext(kernelReq->opDetailId);
    } else {
        // 普通 kernel 不产生带通信域身份的 SQE，执行前必须清掉上一次算子的上下文。
        sim::operation::CurrOpDetailId() = 0;
        sim::SetBarrierGateContext(0);
    }

    HcclSim::g_hcommLevel2Context = {};
    if (kernelReq->validationPhase != 0U) {
        if (kernelReq->opDetailId != 0U || kernelReq->validationPhase > 2U || kernelReq->validationRankId != rankId
            || kernelReq->validationDeviceId != GetCurDeviceKey()) {
            RspExecKernelPayload failed{-1};
            DeviceSendMsg(PIPE_RSP_EXEC_KERNEL, &failed, sizeof(failed));
            return -1;
        }
        HcclSim::g_hcommLevel2Context
            = {rankId, kernelReq->validationDeviceId, kernelReq->validationPhase, true, false};
    }
    int execRet = ExecuteAicpuKernel(rankId, kernelReq, argsPtr, argsLen);
    if (HcclSim::g_hcommLevel2Context.failed) {
        execRet = -1;
    }
    HcclSim::g_hcommLevel2Context = {};
    // Preserve mainline DPU draining after HiXL capture has been finalised.
    if (kernelReq->opDetailId != 0) {
        DrainDpuSq();
    }
    sim::operation::CurrOpDetailId() = 0;
    sim::SetBarrierGateContext(0);
    RspExecKernelPayload donePayload{};
    donePayload.status = static_cast<int32_t>(execRet);
    DeviceSendMsg(PIPE_RSP_EXEC_KERNEL, &donePayload, sizeof(donePayload));
    return execRet;
}

int HandlePipeCmdFreeDevPtr(uint8_t* payload, uint32_t payloadLen)
{
    if (payloadLen != sizeof(DevMemOpPayload)) {
        RspFreeDevPtrPayload donePayload{};
        donePayload.status = -1;
        DeviceSendMsg(PIPE_RSP_FREE_DEV_PTR, &donePayload, sizeof(donePayload));
        return -1;
    }
    DevMemOpPayload* req = reinterpret_cast<DevMemOpPayload*>(payload);
    const auto it = g_commPoolMappings.find(req->memName);
    if (it != g_commPoolMappings.end()) {
        PurgeDpuSqCursorsInRange(it->second.first, it->second.second);
        ShmClose(it->second.first);
        g_commPoolMappings.erase(it);
    } else {
        sim::MemoryManager::GetInstance().ReleaseMemByName(req->memName);
    }
    HCCL_VM_DEBUG("[device] release memName:{} shm", req->memName);
    RspFreeDevPtrPayload donePayload{};
    donePayload.status = 0;
    DeviceSendMsg(PIPE_RSP_FREE_DEV_PTR, &donePayload, sizeof(donePayload));
    return 0;
}

int HandlePipeCmdGetWqePtr(uint8_t* payload, uint32_t payloadLen)
{
    RspGetDevPtrPayload donePayload{};
    // host 按 WQEBB 环深请求字节数；旧 host 无 payload 时回落默认 2MB。
    uint64_t size = HcclSim::HCCL_VM_UB_SQ_BUF_BYTES_DEFAULT;
    if (payloadLen >= sizeof(ReqGetWqePtrPayload)) {
        size = reinterpret_cast<ReqGetWqePtrPayload*>(payload)->size;
    }
    // 环深合同：64B 整数倍、2 的幂、不超过 u16 pi 空间（pi % 环深 跨 65536 回绕一致）。
    const uint64_t maxSize = static_cast<uint64_t>(HcclSim::HCCL_VM_UB_PI_MOD) * HcclSim::HCCL_VM_UB_WQEBB_BYTES;
    if (size == 0 || size > maxSize || (size & (size - 1)) != 0 || size % HcclSim::HCCL_VM_UB_WQEBB_BYTES != 0) {
        HCCL_VM_ERROR("[device] invalid wqe buffer size requested: {}", size);
        donePayload.ptr = 0;
        DeviceSendMsg(PIPE_RSP_GET_WQE_PTR, &donePayload, sizeof(donePayload));
        return -1;
    }
    // 清零分配：WQE 环解析依赖"全零槽=从未写过"判定新环边界，malloc 复用脏内存会误判。
    void* ptr = calloc(1, static_cast<size_t>(size));
    if (ptr == nullptr) {
        HCCL_VM_ERROR("[device] calloc wqe buffer failed, size:{}", size);
        donePayload.ptr = 0;
    } else {
        donePayload.ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr));
    }
    HCCL_VM_INFO("[device] alloc wqe buffer :{:p}, size:{:d}", ptr, size);

    DeviceSendMsg(PIPE_RSP_GET_WQE_PTR, &donePayload, sizeof(donePayload));
    return 0;
}

int HandlePipeCmdFreeWqePtr(uint8_t* payload, uint32_t payloadLen)
{
    ReqDevPtrPayload* req = reinterpret_cast<ReqDevPtrPayload*>(payload);
    void* ptr = (void*)(req->ptr);
    free(ptr);
    RspFreeDevPtrPayload donePayload{};
    donePayload.status = 0;
    HCCL_VM_INFO("[device] free wqe buffer :{:p}", ptr);

    DeviceSendMsg(PIPE_RSP_FREE_WQE_PTR, &donePayload, sizeof(donePayload));
    return 0;
}

int HandlePipeCmdRegisterHalHost(uint8_t* payload, uint32_t payloadLen)
{
    if (payloadLen < sizeof(RegisterHalHostPayload)) {
        HCCL_VM_ERROR(
            "[device] REGISTER_HAL_HOST payload too small: {} < {}", payloadLen, sizeof(RegisterHalHostPayload));
        RspRegisterHalHostPayload donePayload{};
        donePayload.status = -1;
        DeviceSendMsg(PIPE_RSP_REGISTER_HAL_HOST, &donePayload, sizeof(donePayload));
        return -1;
    }

    RegisterHalHostPayload* req = reinterpret_cast<RegisterHalHostPayload*>(payload);
    HCCL_VM_INFO(
        "[device] RegisterHalHost: srcPtr={:#x}, size={:d}, index={:d}, deviceId={:d}", req->srcPtr, req->size,
        req->index, req->deviceId);
    RegisterHalHostRegion(req->srcPtr, req->size, req->index);

    RspRegisterHalHostPayload donePayload{};
    donePayload.status = 0;
    DeviceSendMsg(PIPE_RSP_REGISTER_HAL_HOST, &donePayload, sizeof(donePayload));
    return 0;
}

int HandlePipeCmdUnregisterHalHost(uint8_t* payload, uint32_t payloadLen)
{
    if (payloadLen < sizeof(UnregisterHalHostPayload)) {
        HCCL_VM_ERROR(
            "[device] UNREGISTER_HAL_HOST payload too small: {} < {}", payloadLen, sizeof(UnregisterHalHostPayload));
        RspUnregisterHalHostPayload donePayload{};
        donePayload.status = -1;
        DeviceSendMsg(PIPE_RSP_UNREGISTER_HAL_HOST, &donePayload, sizeof(donePayload));
        return -1;
    }

    UnregisterHalHostPayload* req = reinterpret_cast<UnregisterHalHostPayload*>(payload);
    const uint32_t removed = UnregisterHalHostRegion(req->srcPtr);
    HCCL_VM_INFO("[device] UnregisterHalHost: srcPtr={:#x}, removed={:d}", req->srcPtr, removed);

    RspUnregisterHalHostPayload donePayload{};
    donePayload.status = 0;
    DeviceSendMsg(PIPE_RSP_UNREGISTER_HAL_HOST, &donePayload, sizeof(donePayload));
    return 0;
}

} // namespace sim
