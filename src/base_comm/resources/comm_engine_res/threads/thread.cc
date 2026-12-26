/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <mutex>
#include <shared_mutex>
#include <sstream>
#include <unordered_set>
#include "thread.h"
#include "common/cast_utils_pub.h"
#include "common/process_exit_flag.h"
#include "dfx/res_pub.h"
#include "cpu_ts_thread.h"
#include "aicpu_ts_thread.h"
#include "hccl_types.h"
#ifndef CCL_KERNEL_AICPU
#include "cpu_thread.h"
#endif
#include "comm_engine/thread/device/device_thread_pub.h"
#include "hcomm_res_defs.h"
#include "exception_handler.h"
#include <mutex>
#include <unordered_map>
#include "sal_pub.h"
#include "stream_lite.h"
#include "task_info.h"
#include "common/comm_engine_utils_pub.h"
#include "common/dev_type_utils_pub.h"
#include "comm_engine/aicpu_launch_manager_pub.h"
#include "aicpu_thread_launch_mgr.h"
#include "dfx/device/dfx_profiling_handler_lite_pub.h"
#include "dfx/prof_utils_pub.h"
#ifdef CCL_KERNEL_AICPU
#include "common/device/aicpu_indop_env_pub.h"
#include "device/thread_entity_utils.h"
#include "common/cast_utils_pub.h"
#include "rtsq_a5.h"
#include "aicpu_task_cache_manager.h"
#endif
#include "adapter_rts_common.h"
#ifndef CCL_KERNEL_AICPU
#include "base_comm_node_accessors.h"
#include "handle_registry_procs.h"
#include "comm_engine/thread/order_ctrl_thread_pub.h"
#endif

using namespace std;

namespace hccl {

HcclResult CreateThread(
    CommEngine engine, ThreadType threadType, StreamType streamType, uint32_t notifyNum, NotifyLoadType loadType,
    shared_ptr<Thread>& out_thread)
{
    hcomm::ProcessExitFlag::RegisterExitHook();
    out_thread = nullptr; // 初始化出参

    // HostDpu CPU 线程（1 thread 1 kernel）：不参与 TS 的 stream/notify 机制，只持有 dpu 流与整段
    // XPU 切换序列，故独立于 CpuTsThread 单独分派。按线程类型而非引擎判别：挂 (CPU,CPU) 或
    // (AICPU,CPU)，两条路都产同一个 CpuThread 宿主薄壳
#ifndef CCL_KERNEL_AICPU
    if (threadType == THREAD_TYPE_CPU) {
        EXCEPTION_CATCH(out_thread = make_shared<CpuThread>(notifyNum), return HCCL_E_PTR);
    } else if (
        engine == COMM_ENGINE_CPU_TS || engine == COMM_ENGINE_CPU || engine == COMM_ENGINE_CCU
        || engine == COMM_ENGINE_AIV) {
        EXCEPTION_CATCH(out_thread = make_shared<CpuTsThread>(streamType, notifyNum, loadType), return HCCL_E_PTR);
    } else
#endif
        if (engine == COMM_ENGINE_AICPU_TS || engine == COMM_ENGINE_AICPU) {
        EXCEPTION_CATCH(out_thread = make_shared<AicpuTsThread>(streamType, notifyNum, loadType), return HCCL_E_PTR);
    } else {
        return HCCL_E_NOT_SUPPORT;
    }

    out_thread->SetCommEngine(engine);
    out_thread->SetThreadType(threadType);
    return HCCL_SUCCESS;
}

HcclResult CommHostEngineToNotifyLoadType(CommEngine engine, NotifyLoadType& type)
{
    switch (engine) {
        case COMM_ENGINE_CPU:
        case COMM_ENGINE_CPU_TS:
        case COMM_ENGINE_CCU:
            type = NotifyLoadType::HOST_NOTIFY;
            break;
        default:
            HCCL_ERROR(
                "[ThreadMgr] Unsupported comm engine type: %s",
                GetEnumToString(GetCommEngineStatusStrMap(), engine).c_str());
            return HCCL_E_PARA;
    }
    return HCCL_SUCCESS;
}

HcclResult CommEngineToNotifyLoadType(CommEngine engine, NotifyLoadType& type)
{
    switch (engine) {
        case COMM_ENGINE_CPU:
        case COMM_ENGINE_CPU_TS:
        case COMM_ENGINE_CCU:
            type = NotifyLoadType::HOST_NOTIFY;
            break;
        case COMM_ENGINE_AICPU:
        case COMM_ENGINE_AICPU_TS:
            type = NotifyLoadType::HOST_NOTIFY;
            break;
        default:
            HCCL_ERROR(
                "[ThreadMgr] Unknown comm engine type: %s",
                GetEnumToString(GetCommEngineStatusStrMap(), engine).c_str());
            return HCCL_E_PARA;
    }
    return HCCL_SUCCESS;
}

HcclResult CommEngineToStreamType(CommEngine engine, StreamType& type)
{
    switch (engine) {
        case COMM_ENGINE_CPU:
        case COMM_ENGINE_CPU_TS:
        case COMM_ENGINE_CCU:
            type = StreamType::STREAM_TYPE_ONLINE; // 单算子使用online，图模式使用offline
            break;
        case COMM_ENGINE_AICPU:
        case COMM_ENGINE_AICPU_TS:
            type = StreamType::STREAM_TYPE_DEVICE;
            break;
        // 暂不支持AIV
        case COMM_ENGINE_AIV:
        default:
            HCCL_ERROR(
                "[ThreadMgr] Unknown comm engine type: %s",
                GetEnumToString(GetCommEngineStatusStrMap(), engine).c_str());
            return HCCL_E_PARA;
    }
    return HCCL_SUCCESS;
}

struct EnumPairHash {
    template <class T1, class T2>
    std::size_t operator()(const std::pair<T1, T2>& p) const
    {
        const std::size_t h1 = std::hash<T1>{}(p.first);
        const std::size_t h2 = std::hash<T2>{}(p.second);
        return h1 ^ (h2 << 1);
    }
};

const std::unordered_map<std::pair<CommEngine, ThreadType>, NotifyLoadType, EnumPairHash> NOTIFY_TYPE_CONVERT = {
    {{COMM_ENGINE_CPU, THREAD_TYPE_TS}, NotifyLoadType::HOST_NOTIFY},
    {{COMM_ENGINE_CPU, THREAD_TYPE_CPU}, NotifyLoadType::HOST_NOTIFY},
    {{COMM_ENGINE_CCU, THREAD_TYPE_TS}, NotifyLoadType::HOST_NOTIFY},
    {{COMM_ENGINE_AIV, THREAD_TYPE_TS}, NotifyLoadType::HOST_NOTIFY},
    {{COMM_ENGINE_AICPU, THREAD_TYPE_TS}, NotifyLoadType::HOST_NOTIFY},
    // DPU 线程挂 AICPU 引擎但无 TS 真流，取值与 (CPU,CPU) 同口径：取 DEVICE 会被读方误判为有 device 流
    {{COMM_ENGINE_AICPU, THREAD_TYPE_CPU}, NotifyLoadType::HOST_NOTIFY},
};

const std::unordered_map<std::pair<CommEngine, ThreadType>, StreamType, EnumPairHash> STREAM_TYPE_CONVERT = {
    {{COMM_ENGINE_CPU, THREAD_TYPE_TS}, StreamType::STREAM_TYPE_ONLINE},
    {{COMM_ENGINE_CPU, THREAD_TYPE_CPU}, StreamType::STREAM_TYPE_ONLINE},
    {{COMM_ENGINE_CCU, THREAD_TYPE_TS}, StreamType::STREAM_TYPE_ONLINE},
    {{COMM_ENGINE_AIV, THREAD_TYPE_TS}, StreamType::STREAM_TYPE_ONLINE},
    {{COMM_ENGINE_AICPU, THREAD_TYPE_TS}, StreamType::STREAM_TYPE_DEVICE},
    // 同上条：DPU 线程无 TS 真流，与 (CPU,CPU) 同为 ONLINE
    {{COMM_ENGINE_AICPU, THREAD_TYPE_CPU}, StreamType::STREAM_TYPE_ONLINE},
};

HcclResult GetNotifyLoadType(CommEngine engine, ThreadType threadType, NotifyLoadType& type)
{
    auto iter = NOTIFY_TYPE_CONVERT.find(std::make_pair(engine, threadType));
    if (iter == NOTIFY_TYPE_CONVERT.end()) {
        HCCL_ERROR(
            "[GetNotifyLoadType] not support comm engine type[%s], thread type[%s]",
            GetEnumToString(GetCommEngineStatusStrMap(), engine).c_str(), GetThreadTypeStr(threadType));
        return HCCL_E_PARA;
    }
    type = iter->second;
    return HCCL_SUCCESS;
}

HcclResult GetStreamType(CommEngine engine, ThreadType threadType, StreamType& type)
{
    auto iter = STREAM_TYPE_CONVERT.find(std::make_pair(engine, threadType));
    if (iter == STREAM_TYPE_CONVERT.end()) {
        HCCL_ERROR(
            "[GetStreamType] not support comm engine type[%s], thread type[%s]",
            GetEnumToString(GetCommEngineStatusStrMap(), engine).c_str(), GetThreadTypeStr(threadType));
        return HCCL_E_PARA;
    }
    type = iter->second;
    return HCCL_SUCCESS;
}

#ifndef CCL_KERNEL_AICPU
using hcomm::DeviceThreadKey;

static hcomm::ThreadHandleRegistryProc& ThreadRegistry() { return hcomm::GetThreadHandleRegistryProc(); }

ThreadEntityResources* GetThreadEntityResources(const Thread& thread, CommEngine targetEngine)
{
    if (auto* cpuThread = dynamic_cast<const CpuTsThread*>(&thread)) {
        return cpuThread->GetThreadEntityResources(targetEngine);
    }
    if (auto* aicpuThread = dynamic_cast<const AicpuTsThread*>(&thread)) {
        return aicpuThread->GetThreadEntityResources(targetEngine);
    }
    return nullptr;
}
HcclResult SaveThreads(const vector<shared_ptr<Thread>>& newThreads)
{
    int32_t deviceId = 0;
    CHK_RET(hrtGetDevice(&deviceId));

    lock_guard<shared_mutex> lock(ThreadRegistry().EngineThreadMapMtx());
    for (const auto& threadPtr : newThreads) {
        ThreadHandle handle = reinterpret_cast<ThreadHandle>(threadPtr.get());

        if (ThreadRegistry().EngineThreadMap().find(handle) != ThreadRegistry().EngineThreadMap().end()) {
            HCCL_ERROR("[%s] thread handle already exists [0x%llx] in ThreadMap", __func__, handle);
            return HCCL_E_INTERNAL;
        }
        DeviceThreadKey key{deviceId, handle};
        if (ThreadRegistry().EngineThreadD2HMap().find(key) != ThreadRegistry().EngineThreadD2HMap().end()) {
            HCCL_ERROR(
                "[%s] thread handle already exists [0x%llx] in EngineThreadD2HMap, deviceId[%d]", __func__, handle,
                deviceId);
            return HCCL_E_INTERNAL;
        }

        ThreadRegistry().EngineThreadMap().emplace(handle, threadPtr);
        ThreadRegistry().EngineThreadD2HMap().emplace(key, handle);
    }
    return HCCL_SUCCESS;
}

HcclResult
FillThreadD2HMap(const ThreadHandle* deviceThreadHandles, const ThreadHandle* hostThreadHandles, uint32_t listNum)
{
    int32_t deviceId = 0;
    CHK_RET(hrtGetDevice(&deviceId));

    lock_guard<shared_mutex> lock(ThreadRegistry().EngineThreadMapMtx());
    for (uint32_t idx = 0; idx < listNum; idx++) {
        auto deviceThreadHandle = deviceThreadHandles[idx];
        auto hostThreadHandle = hostThreadHandles[idx];
        HCCL_INFO(
            "%s deviceId[%d], deviceThreadHandle[0x%llx], hostThreadHandle[0x%llx]", __func__, deviceId,
            deviceThreadHandle, hostThreadHandle);
        DeviceThreadKey key{deviceId, deviceThreadHandle};
        auto exist = ThreadRegistry().EngineThreadD2HMap().find(key);
        if (exist != ThreadRegistry().EngineThreadD2HMap().end()) {
            if (exist->second == hostThreadHandle) {
                continue; // 幂等登记：同device句柄同host映射，跳过
            }
            CommEngine existEngine = COMM_ENGINE_RESERVED;
            auto existThread = ThreadRegistry().EngineThreadMap().find(exist->second);
            if (existThread != ThreadRegistry().EngineThreadMap().end()) {
                existEngine = existThread->second->GetCommEngine();
            }
            HCCL_RUN_WARNING(
                "[FillThreadD2HMap][COLLISION] device handle[0x%llx] on deviceId[%d] reused: "
                "host[0x%llx](engine[%s]) -> host[0x%llx]",
                deviceThreadHandle, deviceId, exist->second,
                GetEnumToString(GetCommEngineStatusStrMap(), existEngine).c_str(), hostThreadHandle);
            exist->second = hostThreadHandle; // 覆盖残留条目：新device对象已占用该地址，新映射为权威映射
            continue;
        }
        ThreadRegistry().EngineThreadD2HMap().emplace(key, hostThreadHandle);
    }

    return HCCL_SUCCESS;
}

HcclResult StoreThreadHandles(
    vector<shared_ptr<Thread>>& newThreads, const std::string& commId, ThreadHandle* threads, CommEngine engine,
    aclrtBinHandle binHandle)
{
    CHK_PTR_NULL(threads);
    if (engine == COMM_ENGINE_AICPU || engine == COMM_ENGINE_AICPU_TS) {
        // AICPU引擎处理逻辑
        unique_ptr<ThreadHandle[]> aicpuHandle;
        EXCEPTION_CATCH(aicpuHandle = make_unique<ThreadHandle[]>(newThreads.size()), return HCCL_E_PTR);
        CHK_PTR_NULL(binHandle);
        for (size_t i = 0; i < newThreads.size(); ++i) {
            CHK_RET(PreAllocThreadEntity(*newThreads[i], aicpuHandle[i], engine));
        }
        HcclResult ret;
        if (commId == "") {
            ret = AicpuThreadLaunchMgr::ThreadKernelLaunchForBase(newThreads, aicpuHandle, binHandle);
        } else {
            ret = AicpuThreadLaunchMgr::ThreadKernelLaunchForComm(newThreads, commId, aicpuHandle, binHandle);
        }

        CHK_PRT_RET(
            ret != HCCL_SUCCESS,
            HCCL_ERROR(
                "[StoreThreadHandles] AiCpuKernelLaunch failed, engine[%s], return[%d].",
                GetEnumToString(GetCommEngineStatusStrMap(), engine).c_str(), ret),
            ret);

        // 保存并映射AICPU线程句柄
        for (size_t i = 0; i < newThreads.size(); ++i) {
            threads[i] = aicpuHandle[i];
            CHK_RET(newThreads[i]->AddThreadHandleToMap(engine, aicpuHandle[i]));
            ThreadHandle hostHandle = reinterpret_cast<ThreadHandle>(newThreads[i].get());
            CHK_RET(FillThreadD2HMap(&aicpuHandle[i], &hostHandle, 1));
            HCCL_INFO(
                "[StoreThreadHandles] AICPU engine[%s] threadArray[%zu] = [%lu]",
                GetEnumToString(GetCommEngineStatusStrMap(), engine).c_str(), i, threads[i]);
        }
        // 队列线程的 SQ/CQ 描述随句柄落到 device 侧实体上：申请入口返回即可直接下发任务
        CHK_RET(AicpuThreadLaunchMgr::CpuQueueNamecardLaunch(newThreads, threads, commId, binHandle));
    } else {
        for (size_t i = 0; i < newThreads.size(); ++i) {
            threads[i] = reinterpret_cast<ThreadHandle>(newThreads[i].get());
            HCCL_INFO(
                "[StoreThreadHandles] Host engine[%s] threadArray[%zu] = [%lu]",
                GetEnumToString(GetCommEngineStatusStrMap(), engine).c_str(), i, threads[i]);
        }
    }
    return HCCL_SUCCESS;
}

HcclResult StoreThreadHandles(
    vector<shared_ptr<Thread>>& newThreads, ThreadHandle* threads, CommEngine engine, aclrtBinHandle binHandle)
{
    return StoreThreadHandles(newThreads, "", threads, engine, binHandle);
}

static HcclResult FreeThreadHandlesLocked(
    const ThreadHandle* threads, uint32_t threadNum, vector<ThreadHandle>& deviceHandles,
    vector<shared_ptr<Thread>>& hostThreadsToRelease)
{
    int32_t deviceId = 0;
    CHK_RET(hrtGetDevice(&deviceId));

    lock_guard<shared_mutex> lock(ThreadRegistry().EngineThreadMapMtx());
    for (uint32_t i = 0; i < threadNum; ++i) {
        const ThreadHandle inHandle = threads[i];

        DeviceThreadKey key{deviceId, inHandle};
        auto itH = ThreadRegistry().EngineThreadD2HMap().find(key);
        if (itH == ThreadRegistry().EngineThreadD2HMap().end()) {
            HCCL_ERROR(
                "[%s] failed to find handle mapping in EngineThreadD2HMap, deviceId[%d], inHandle[0x%llx].", __func__,
                deviceId, inHandle);
            return HcclResult::HCCL_E_NOT_FOUND;
        }
        const ThreadHandle mappedHandle = itH->second;

        auto itC = ThreadRegistry().EngineThreadMap().find(mappedHandle);
        if (itC == ThreadRegistry().EngineThreadMap().end()) {
            HCCL_ERROR(
                "[%s] failed to find thread in EngineThreadMap, deviceId[%d], inHandle[0x%llx], mappedHandle[0x%llx].",
                __func__, deviceId, inHandle, mappedHandle);
            return HcclResult::HCCL_E_NOT_FOUND;
        }
        if (inHandle != mappedHandle) {
            deviceHandles.push_back(inHandle);
        }

        // order 控制流线程释放时只传 host 句柄，常规路径拿不到它导出的 device 实体；
        // 这里按引擎补查导出句柄，加进 deviceHandles 交给销毁 kernel 一起删。
        // 按序下发关闭时没有这种线程，直接跳过，后续跟随流资源管理整改。
        if (HcommGetOrderLaunchSwitch() && IsOrderCtrlThread(mappedHandle)) {
            for (CommEngine engine : {COMM_ENGINE_AICPU_TS, COMM_ENGINE_AICPU}) {
                ThreadHandle exportedHandle = itC->second->FindThreadHandleByCommEngine(engine);
                bool exported = exportedHandle != 0; // 该引擎是否导出过 device 实体
                bool alreadyInDestroyList
                    = exportedHandle == inHandle || exportedHandle == mappedHandle
                      || std::find(deviceHandles.begin(), deviceHandles.end(), exportedHandle) != deviceHandles.end();
                if (!exported || alreadyInDestroyList) {
                    continue; // 未导出或已在销毁清单（入参带入/本批已收集），保持幂等
                }
                HCCL_INFO(
                    "[%s] order ctrl thread[0x%llx] cascade destroy exported entity[0x%llx]", __func__, mappedHandle,
                    exportedHandle);
                deviceHandles.push_back(exportedHandle);
            }
        }

        // 暂缓析构 host 侧线程，待 device 侧线程销毁（停止守护线程轮询）后再释放其 SQ/CQ 资源
        hostThreadsToRelease.emplace_back(itC->second);

        HCCL_INFO(
            "[%s] erase thread: deviceId[%d], inHandle[0x%llx], mappedHandle[0x%llx], ptr[%p]", __func__, deviceId,
            inHandle, mappedHandle, itC->second.get());
        ThreadRegistry().EngineThreadMap().erase(itC);
        // 同步摘除order控制流标记：防线程释放后句柄地址被新线程复用时误判为order
        {
            lock_guard<mutex> orderLock(ThreadRegistry().OrderCtrlMtx());
            ThreadRegistry().OrderCtrlThreads().erase(mappedHandle);
        }

        for (auto it = ThreadRegistry().EngineThreadD2HMap().begin();
             it != ThreadRegistry().EngineThreadD2HMap().end();) {
            if (it->second == mappedHandle && it->first.deviceId == deviceId) {
                it = ThreadRegistry().EngineThreadD2HMap().erase(it);
            } else {
                ++it;
            }
        }
    }
    return HCCL_SUCCESS;
}

HcclResult FreeThreads(const ThreadHandle* threads, uint32_t threadNum, aclrtBinHandle binHandle)
{
    CHK_PRT_RET(threads == nullptr, HCCL_ERROR("[HcommThreadfree] threads is null."), HCCL_E_PARA);
    if (threadNum == 0) {
        HCCL_ERROR("[%s] Validate thread params failed. ThreadNum %u, range (0, +inf)", __func__, threadNum);
        return HCCL_E_PARA;
    }
    HCCL_INFO("[%s] begin to free %u threads", __func__, threadNum);

    vector<ThreadHandle> deviceHandles; // 存放device侧的handle
    vector<shared_ptr<Thread>> hostThreadsToRelease; // 暂缓析构的 host 侧线程，避免 CQ 先于 device 侧线程销毁被释放

    CHK_RET(FreeThreadHandlesLocked(threads, threadNum, deviceHandles, hostThreadsToRelease));

    // 先销毁 device 侧线程（将其从守护线程轮询列表 threads_ 移除），再释放 host 侧 SQ/CQ 资源，
    // 避免守护线程在 CQ 已释放后仍对其发起查询导致「参数无效」报错。
    if (!deviceHandles.empty()) {
        auto launchThreadDestroy = [binHandle, &deviceHandles]() {
            return AicpuThreadLaunchMgr::ThreadKernelLaunchDestroy(
                deviceHandles.data(), deviceHandles.size(), binHandle);
        };
        HcclResult launchRet = hcomm::LaunchTeardownKernel(launchThreadDestroy);
        CHK_PRT_RET(
            launchRet != HCCL_SUCCESS,
            HCCL_ERROR("[%s] thread destroy kernel launch failed, ret[0x%llx].", __func__, HCCL_ERROR_CODE(launchRet)),
            launchRet);
    }
    HCCL_INFO("[%s] %u threads freed successfully.", __func__, threadNum);
    return HCCL_SUCCESS;
}

HcclResult SupplementThreadNotify(ThreadHandle handle, uint32_t notifyNum)
{
    shared_lock<shared_mutex> lock(ThreadRegistry().EngineThreadMapMtx());
    auto it = ThreadRegistry().EngineThreadMap().find(handle);
    CHK_PRT_RET(
        it == ThreadRegistry().EngineThreadMap().end(),
        HCCL_ERROR("[%s] thread handle[0x%llx] not found in EngineThreadMap.", __func__, handle), HCCL_E_NOT_FOUND);
    if (it->second->GetNotifyNum() >= notifyNum) {
        return HCCL_SUCCESS;
    }
    u32 supplementNum = notifyNum - it->second->GetNotifyNum();
    HCCL_INFO(
        "[%s] supplement notify num:[%u], current notify num:[%u], target notify num:[%u]", __func__, supplementNum,
        it->second->GetNotifyNum(), notifyNum);
    return it->second->SupplementNotify(supplementNum);
}

HcclResult LookupThreadByHandle(ThreadHandle handle, std::shared_ptr<Thread>& outThread)
{
    shared_lock<shared_mutex> lock(ThreadRegistry().EngineThreadMapMtx());
    auto it = ThreadRegistry().EngineThreadMap().find(handle);
    if (it == ThreadRegistry().EngineThreadMap().end()) {
        // try find device handle
        int32_t deviceId = 0;
        CHK_RET(hrtGetDevice(&deviceId));
        DeviceThreadKey key{deviceId, handle};
        auto device_it = ThreadRegistry().EngineThreadD2HMap().find(key);
        CHK_PRT_RET(
            device_it == ThreadRegistry().EngineThreadD2HMap().end(),
            HCCL_ERROR(
                "[%s] device handle[0x%llx] not found in EngineThreadD2HMap, deviceId[%d].", __func__, handle,
                deviceId),
            HCCL_E_NOT_FOUND);
        it = ThreadRegistry().EngineThreadMap().find(device_it->second);
        CHK_PRT_RET(
            it == ThreadRegistry().EngineThreadMap().end(),
            HCCL_ERROR("[%s] thread handle[0x%llx] not found in EngineThreadMap.", __func__, handle), HCCL_E_NOT_FOUND);
    }

    outThread = it->second;
    return HCCL_SUCCESS;
}

HcclResult LookupD2HHandle(ThreadHandle deviceHandle, ThreadHandle& outHostHandle)
{
    int32_t deviceId = 0;
    CHK_RET(hrtGetDevice(&deviceId));
    shared_lock<shared_mutex> lock(ThreadRegistry().EngineThreadMapMtx());
    DeviceThreadKey key{deviceId, deviceHandle};
    auto it = ThreadRegistry().EngineThreadD2HMap().find(key);
    CHK_PRT_RET(
        it == ThreadRegistry().EngineThreadD2HMap().end(),
        HCCL_ERROR(
            "[%s] device handle[0x%llx] not found in EngineThreadD2HMap, deviceId[%d].", __func__, deviceHandle,
            deviceId),
        HCCL_E_NOT_FOUND);
    outHostHandle = it->second;
    return HCCL_SUCCESS;
}

static std::atomic<bool> g_orderLaunchSwitch{AICPU_ORDER_LAUNCH_ENABLE_DEFAULT};

void HcommSetOrderLaunchSwitch(bool enable) { g_orderLaunchSwitch.store(enable, std::memory_order_release); }

bool HcommGetOrderLaunchSwitch() { return g_orderLaunchSwitch.load(std::memory_order_acquire); }

void MarkOrderCtrlThread(ThreadHandle hostHandle)
{
    lock_guard<mutex> lock(ThreadRegistry().OrderCtrlMtx());
    ThreadRegistry().OrderCtrlThreads().insert(hostHandle);
}

bool IsOrderCtrlThread(ThreadHandle hostHandle)
{
    lock_guard<mutex> lock(ThreadRegistry().OrderCtrlMtx());
    return ThreadRegistry().OrderCtrlThreads().find(hostHandle) != ThreadRegistry().OrderCtrlThreads().end();
}
#endif

HcclResult Thread::AddThreadHandleToMap(CommEngine commEngine, ThreadHandle threadHandle)
{
    auto iter = threadHandleMap_.find(commEngine);
    if (iter != threadHandleMap_.end() && iter->second.handle != 0 && iter->second.handle != threadHandle) {
        HCCL_ERROR(
            "[Thread][%s]Mapping already exists:commEngine[%s], threadHandle[%lu], new threadHandle[%lu]", __func__,
            GetEnumToString(GetCommEngineStatusStrMap(), commEngine).c_str(), iter->second.handle, threadHandle);
        return HCCL_E_PARA;
    }

    EXCEPTION_CATCH(threadHandleMap_[commEngine].handle = threadHandle, return HCCL_E_MEMORY);
    return HCCL_SUCCESS;
}

ThreadHandle Thread::FindThreadHandleByCommEngine(CommEngine commEngine) const
{
    auto iter = threadHandleMap_.find(commEngine);
    if (iter != threadHandleMap_.end()) {
        return iter->second.handle;
    }

    return 0;
}

HcclResult Thread::ReportAicpuNotifyWaitTask(u64 notifyId, u64 beginTime, u32 taskId, u32 sqId) const
{
    if (!IsReportTask()) {
        return HCCL_SUCCESS;
    }
    Hccl::TaskParam taskParam{};
    taskParam.taskType = Hccl::TaskParamType::TASK_NOTIFY_WAIT;
    taskParam.beginTime = beginTime;
    taskParam.taskPara.Notify.notifyID = notifyId;
    taskParam.taskPara.Notify.value = 1;
    taskParam.endTime = ProfGetCurCpuTimestamp();
    CHK_PTR_NULL(callback_);
    CHK_RET(callback_(sqId, taskId, taskParam, DFX_INVALID_U64));
    HCCL_INFO(
        "[Thread][%s] sqId[%u], taskId[%u], notifyId[%llu], %s", __func__, sqId, taskId, notifyId,
        taskParam.Describe().c_str());
    return HCCL_SUCCESS;
}

HcclResult Thread::ReportHostNotifyWaitTask(
    [[maybe_unused]] u64 notifyId, [[maybe_unused]] u64 beginTime, [[maybe_unused]] bool isMaster) const
{
#ifndef CCL_KERNEL_AICPU
    Hccl::TaskParam taskParam{};
    taskParam.taskType = Hccl::TaskParamType::TASK_NOTIFY_WAIT;
    taskParam.beginTime = beginTime;
    taskParam.taskPara.Notify.notifyID = notifyId;
    taskParam.taskPara.Notify.value = 1;
    taskParam.isMaster = isMaster;
    u32 taskId = 0;
    u32 streamId = 0;
    hrtGetTaskIdAndStreamID(taskId, streamId);
    taskParam.endTime = hcomm::GetProfCycleTime();
    HCCL_INFO("[ReportHostNotifyWaitTask] time is %llu", taskParam.endTime);
    CHK_PTR_NULL(callback_);
    CHK_RET(callback_(streamId, taskId, taskParam, DFX_INVALID_U64));
    HCCL_INFO(
        "[Thread][%s] streamId[%u], taskId[%u], notifyId[%llu], %s", __func__, streamId, taskId, notifyId,
        taskParam.Describe().c_str());
#endif
    return HCCL_SUCCESS;
}

HcclResult Thread::ReportAicpuNotifyRecordTask(u64 notifyId, u64 beginTime, u32 taskId, u32 sqId) const
{
    if (!IsReportTask()) {
        return HCCL_SUCCESS;
    }
    Hccl::TaskParam taskParam{};
    taskParam.taskType = Hccl::TaskParamType::TASK_NOTIFY_RECORD;
    taskParam.beginTime = beginTime;
    taskParam.taskPara.Notify.notifyID = notifyId;
    taskParam.taskPara.Notify.value = 1;
    taskParam.endTime = ProfGetCurCpuTimestamp();
    CHK_PTR_NULL(callback_);
    CHK_RET(callback_(sqId, taskId, taskParam, DFX_INVALID_U64));
    HCCL_INFO(
        "[Thread][%s] sqId[%u], taskId[%u], notifyId[%llu], %s", __func__, sqId, taskId, notifyId,
        taskParam.Describe().c_str());
    return HCCL_SUCCESS;
}

HcclResult Thread::ReportHostNotifyRecordTask(
    [[maybe_unused]] u64 notifyId, [[maybe_unused]] u64 beginTime, [[maybe_unused]] bool isMaster) const
{
#ifndef CCL_KERNEL_AICPU
    Hccl::TaskParam taskParam{};
    taskParam.taskType = Hccl::TaskParamType::TASK_NOTIFY_RECORD;
    taskParam.beginTime = beginTime;
    taskParam.taskPara.Notify.notifyID = notifyId;
    taskParam.taskPara.Notify.value = 1;
    taskParam.isMaster = isMaster;
    u32 taskId = 0;
    u32 streamId = 0;
    hrtGetTaskIdAndStreamID(taskId, streamId);
    taskParam.endTime = hcomm::GetProfCycleTime();
    HCCL_INFO("[ReportHostNotifyRecordTask] time is %llu", taskParam.endTime);
    CHK_PTR_NULL(callback_);
    CHK_RET(callback_(streamId, taskId, taskParam, DFX_INVALID_U64));
    HCCL_INFO(
        "[Thread][%s] streamId[%u], taskId[%u], notifyId[%llu], %s", __func__, streamId, taskId, notifyId,
        taskParam.Describe().c_str());
#endif
    return HCCL_SUCCESS;
}

HcclResult Thread::ReportHostLocalCopyTask(
    [[maybe_unused]] void* dst, [[maybe_unused]] const void* src, [[maybe_unused]] uint64_t sizeByte,
    [[maybe_unused]] u64 beginTime, [[maybe_unused]] bool isMaster) const
{
#ifndef CCL_KERNEL_AICPU
    Hccl::TaskParam taskParam{};
    taskParam.taskType = Hccl::TaskParamType::TASK_SDMA;
    taskParam.beginTime = beginTime;
    taskParam.taskPara.DMA.src = src;
    taskParam.taskPara.DMA.dst = dst;
    taskParam.taskPara.DMA.size = sizeByte;
    taskParam.taskPara.DMA.notifyID = DFX_INVALID_U64;
    taskParam.taskPara.DMA.linkType = Hccl::DfxLinkType::ONCHIP;
    taskParam.taskPara.DMA.dmaOp = Hccl::DmaOp::HCCL_DMA_READ;
    taskParam.isMaster = isMaster;

    u32 taskId = 0;
    u32 streamId = 0;
    hrtGetTaskIdAndStreamID(taskId, streamId);
    taskParam.endTime = hcomm::GetProfCycleTime();
    CHK_PTR_NULL(callback_);
    CHK_RET(callback_(streamId, taskId, taskParam, DFX_INVALID_U64));
    HCCL_INFO(
        "[Thread][%s] streamId[%u], taskId[%u], src[%p], dst[%p], len[%llu] %s", __func__, streamId, taskId, src, dst,
        sizeByte, taskParam.Describe().c_str());
#endif
    return HCCL_SUCCESS;
}

HcclResult Thread::ReportAicpuLocalCopyTask(
    void* dst, const void* src, uint64_t sizeByte, u64 beginTime, u32 taskId, u32 sqId) const
{
    if (!IsReportTask()) {
        return HCCL_SUCCESS;
    }
    Hccl::TaskParam taskParam{};
    taskParam.taskType = Hccl::TaskParamType::TASK_SDMA;
    taskParam.beginTime = beginTime;
    taskParam.taskPara.DMA.src = src;
    taskParam.taskPara.DMA.dst = dst;
    taskParam.taskPara.DMA.size = sizeByte;
    taskParam.taskPara.DMA.notifyID = DFX_INVALID_U64;
    taskParam.taskPara.DMA.linkType = Hccl::DfxLinkType::ONCHIP;
    taskParam.taskPara.DMA.dmaOp = Hccl::DmaOp::HCCL_DMA_READ;
    taskParam.endTime = ProfGetCurCpuTimestamp();
    CHK_PTR_NULL(callback_);
    CHK_RET(callback_(sqId, taskId, taskParam, DFX_INVALID_U64));
    HCCL_INFO(
        "[Thread][%s] sqId[%u], taskId[%u], src[%p], dst[%p], len[%llu] %s", __func__, sqId, taskId, src, dst, sizeByte,
        taskParam.Describe().c_str());
    return HCCL_SUCCESS;
}

HcclResult Thread::ReportAicpuLocalReduceTask(
    void* dst, const void* src, uint64_t sizeByte, HcommDataType dataType, HcommReduceOp reduceOp, u64 beginTime,
    u32 taskId, u32 sqId) const
{
    if (!IsReportTask()) {
        return HCCL_SUCCESS;
    }
    Hccl::TaskParam taskParam{};
    taskParam.taskType = Hccl::TaskParamType::TASK_REDUCE_INLINE;
    taskParam.beginTime = beginTime;
    taskParam.taskPara.Reduce.src = src;
    taskParam.taskPara.Reduce.dst = dst;
    taskParam.taskPara.Reduce.size = sizeByte;
    taskParam.taskPara.Reduce.notifyID = DFX_INVALID_U64;
    taskParam.taskPara.Reduce.linkType = Hccl::DfxLinkType::ONCHIP;
    taskParam.taskPara.Reduce.dataType = static_cast<HcclDataType>(dataType);
    taskParam.taskPara.Reduce.reduceOp = static_cast<HcclReduceOp>(reduceOp);
    CHK_PTR_NULL(callback_);
    CHK_RET(callback_(sqId, taskId, taskParam, DFX_INVALID_U64));
    HCCL_INFO(
        "[Thread][%s] sqId[%u], taskId[%u], src[%p], dst[%p], len[%llu], dataType[%d], reduceOp[%d], %s", __func__,
        sqId, taskId, src, dst, sizeByte, dataType, reduceOp, taskParam.Describe().c_str());
    return HCCL_SUCCESS;
}

HcclResult Thread::ReportHostLocalReduceTask(
    [[maybe_unused]] void* dst, [[maybe_unused]] const void* src, [[maybe_unused]] uint64_t sizeByte,
    [[maybe_unused]] HcommDataType dataType, [[maybe_unused]] HcommReduceOp reduceOp, [[maybe_unused]] u64 beginTime,
    [[maybe_unused]] bool isMaster) const
{
#ifndef CCL_KERNEL_AICPU
    Hccl::TaskParam taskParam{};
    taskParam.taskType = Hccl::TaskParamType::TASK_REDUCE_INLINE;
    taskParam.beginTime = beginTime;
    taskParam.taskPara.Reduce.src = src;
    taskParam.taskPara.Reduce.dst = dst;
    taskParam.taskPara.Reduce.size = sizeByte;
    taskParam.taskPara.Reduce.notifyID = DFX_INVALID_U64;
    taskParam.taskPara.Reduce.linkType = Hccl::DfxLinkType::ONCHIP;
    taskParam.taskPara.Reduce.dataType = static_cast<HcclDataType>(dataType);
    taskParam.taskPara.Reduce.reduceOp = static_cast<HcclReduceOp>(reduceOp);
    taskParam.isMaster = isMaster;
    u32 taskId = 0;
    u32 streamId = 0;
    hrtGetTaskIdAndStreamID(taskId, streamId);
    taskParam.endTime = hcomm::GetProfCycleTime();

    CHK_PTR_NULL(callback_);
    CHK_RET(callback_(streamId, taskId, taskParam, DFX_INVALID_U64));
    HCCL_INFO(
        "[Thread][%s] streamId[%u], taskId[%u], src[%p], dst[%p], len[%llu], dataType[%d], reduceOp[%d] %s", __func__,
        streamId, taskId, src, dst, sizeByte, dataType, reduceOp, taskParam.Describe().c_str());
#endif
    return HCCL_SUCCESS;
}

bool Thread::IsReportTask() const
{
#ifdef CCL_KERNEL_AICPU
    return hcomm::GetTaskExceptionEnable() || Hccl::DfxProfilingHandlerLite::GetInstance().GetProfL1State();
#endif
    return true;
}

std::string Thread::FormatThreadInfo() const
{
    s32 streamId = GetStreamId();
    std::ostringstream oss;
    oss << "threadHandle[0x" << std::hex << ReinterpretAs<uintptr_t>(this) << std::dec << "], ";
    oss << "streamId[" << streamId << "], ";
    oss << "notifyNum[" << GetNotifySize() << "]";
    return oss.str();
}

// notifyId 全量日志行集合
static std::vector<std::string> FormatNotifyIdsLines(const Thread& thread)
{
    std::vector<std::string> lines;
    const size_t notifySize = thread.GetNotifySize();
    if (notifySize == 0) {
        return lines; // 概要行已含 notifyNum[0]，无明细可打
    }
    std::ostringstream handle;
    handle << "threadHandle[0x" << std::hex << ReinterpretAs<uintptr_t>(&thread) << std::dec << "] ";
    // 单行notifyId打印限制长度
    constexpr size_t notifyIdsPerLine = 64;
    for (size_t begin = 0; begin < notifySize; begin += notifyIdsPerLine) {
        const size_t end = std::min(begin + notifyIdsPerLine, notifySize);
        std::ostringstream oss;
        oss << handle.str() << "notifyIds[" << begin << "-" << (end - 1) << "]: ";
        for (size_t idx = begin; idx < end; ++idx) {
            if (idx != begin) {
                oss << ",";
            }
            LocalNotify* notify = thread.GetNotify(static_cast<uint32_t>(idx));
            if (notify != nullptr) {
                oss << notify->notifyId_;
            } else {
                oss << "null";
            }
        }
        lines.push_back(oss.str());
    }
    return lines;
}

void LogThreadNotifyInfo(const Thread* thread, const std::string& className, const std::string& func)
{
    if (LIKELY(HcclCheckLogLevel(HCCL_LOG_INFO) == 0)) {
        return;
    }
    if (thread == nullptr) {
        HCCL_ERROR("[%s::%s] thread is nullptr, skip notify info print", className.c_str(), func.c_str());
        return;
    }
    for (const auto& line : FormatNotifyIdsLines(*thread)) {
        HCCL_INFO("[%s::%s] %s", className.c_str(), func.c_str(), line.c_str());
    }
}

HcclResult Thread::GetIsGreaterThan950()
{
    auto isGe950 = hcomm::EqualToOrGreaterThan950();
    CHK_PRT_RET(!isGe950.has_value(), HCCL_ERROR("[%s] get device type failed.", __func__), HCCL_E_RUNTIME);
    isGe950_ = *isGe950;
    return HCCL_SUCCESS;
}
} // namespace hccl

#ifdef CCL_KERNEL_AICPU
namespace {
std::unordered_map<ThreadHandle, std::shared_ptr<hccl::Thread>> g_collCommThreadMap;
std::mutex g_collCommThreadMapMtx;
// 进程级销毁回调：HcommThreadDestroy 移除句柄后触发，供上层擦除缓存的裸句柄（防地址复用误判）
HcommThreadDestroyCallback g_threadDestroyCallback = nullptr;

// 统一 handle→Thread 解析：校验非空、加锁查 g_collCommThreadMap、持 shared_ptr 引用防析构。
// 调用方按需自行 dynamic_cast 到派生类或直接用基类接口。
static HcommResult GetThreadByHandle(ThreadHandle handle, std::shared_ptr<hccl::Thread>& thread)
{
    CHK_PRT_RET(handle == 0, HCCL_ERROR("[%s] thread handle is 0", __func__), HCOMM_E_PARA);
    {
        std::lock_guard<std::mutex> lock(g_collCommThreadMapMtx);
        auto it = g_collCommThreadMap.find(handle);
        CHK_PRT_RET(
            it == g_collCommThreadMap.end(),
            HCCL_ERROR(
                "[%s] thread handle[0x%llx] not found in registry", __func__, static_cast<unsigned long long>(handle)),
            HCOMM_E_NOT_FOUND);
        thread = it->second; // 持引用期间对象不会被析构
    }
    CHK_PRT_RET(thread == nullptr, HCCL_ERROR("[%s] thread is null", __func__), HCOMM_E_PTR);
    return HCOMM_SUCCESS;
}
} // namespace
#endif

HcommResult HcommThreadCreateAicpu(const char* uniqueId, size_t uniqueIdLen, ThreadHandle* handle)
{
#ifndef CCL_KERNEL_AICPU
    (void)uniqueId;
    (void)uniqueIdLen;
    (void)handle;
    return static_cast<HcommResult>(HCOMM_E_NOT_SUPPORT);
#else
    CHK_PTR_NULL(uniqueId);
    CHK_PTR_NULL(handle);
    std::shared_ptr<hccl::AicpuTsThread> thread;
    EXCEPTION_CATCH(
        thread = std::make_shared<hccl::AicpuTsThread>(std::string(uniqueId, uniqueIdLen)), return HCOMM_E_PTR);
    HcclResult ret = thread->Init();
    CHK_PRT_RET(
        ret != HCCL_SUCCESS, HCCL_ERROR("[%s] init aicpu thread failed, ret[%d]", __func__, ret),
        static_cast<HcommResult>(ret));
    ThreadHandle newHandle = reinterpret_cast<ThreadHandle>(thread.get());
    {
        std::lock_guard<std::mutex> lock(g_collCommThreadMapMtx);
        g_collCommThreadMap[newHandle] = thread;
    }
    *handle = newHandle;
    HCCL_INFO("[%s] created aicpu thread[0x%llx]", __func__, static_cast<unsigned long long>(newHandle));
    return HCOMM_SUCCESS;
#endif
}

HcommResult HcommThreadFillEntityRtsq(ThreadHandle handle, HcommThreadEntity* entity)
{
#ifndef CCL_KERNEL_AICPU
    (void)handle;
    (void)entity;
    return static_cast<HcommResult>(HCOMM_E_NOT_SUPPORT);
#else
    CHK_PTR_NULL(entity);
    std::shared_ptr<hccl::Thread> thread;
    HcommResult ret = GetThreadByHandle(handle, thread);
    CHK_PRT_RET(
        ret != HCOMM_SUCCESS,
        HCCL_ERROR(
            "[%s] GetThreadByHandle fail, thread[0x%llx], ret[%d]", __func__, static_cast<unsigned long long>(handle),
            static_cast<int>(ret)),
        ret);
    auto* threadPtr = dynamic_cast<hccl::AicpuTsThread*>(thread.get());
    CHK_PTR_NULL(threadPtr);
    return static_cast<HcommResult>(threadPtr->FillThreadEntityRtsq(*entity));
#endif
}

HcommResult HcommThreadReset(ThreadHandle handle)
{
#ifndef CCL_KERNEL_AICPU
    (void)handle;
    return static_cast<HcommResult>(HCOMM_E_NOT_SUPPORT);
#else
    CHK_PRT_RET(handle == 0, HCCL_ERROR("[%s] thread handle is 0", __func__), HCOMM_E_PARA);
    auto* entity = ReinterpretAs<HcommThreadEntity*>(handle);
    auto isGe950 = hcomm::EqualToOrGreaterThan950();
    CHK_PRT_RET(!isGe950.has_value(), HCCL_ERROR("[%s] get device type failed.", __func__), HCOMM_E_INTERNAL);
    CHK_PRT_RET(
        !*isGe950, HCCL_ERROR("[%s] thread reset is not supported on non-950 platform.", __func__),
        HCOMM_E_NOT_SUPPORT);
    CHK_PRT_RET(
        entity->sqContextAddr == nullptr,
        HCCL_ERROR(
            "[%s] invalid thread sq context, thread[0x%llx]", __func__,
            static_cast<unsigned long long>(entity->compatThreadHandle)),
        HCOMM_E_PTR);
    // 快恢后先丢弃旧账本，再按硬件现场重新发布
    HcommThreadSqContext& sqContext = *entity->sqContextAddr;
    sqContext.contextInfo.rtsqContext.pendingSqeCnt = 0U;
    sqContext.contextInfo.rtsqContext.taskId = 0U;
    sqContext.contextInfo.rtsqContext.taskIdEnd = 0U;
    std::shared_ptr<hccl::Thread> thread;
    HcommResult ret = GetThreadByHandle(entity->compatThreadHandle, thread);
    CHK_PRT_RET(
        ret != HCOMM_SUCCESS,
        HCCL_ERROR(
            "[%s] GetThreadByHandle fail, thread[0x%llx], ret[%d]", __func__,
            static_cast<unsigned long long>(entity->compatThreadHandle), static_cast<int>(ret)),
        ret);
    auto* threadPtr = dynamic_cast<hccl::AicpuTsThread*>(thread.get());
    CHK_PTR_NULL(threadPtr);
    // 原位恢复 RTSQ，保留 head/tail 现场
    auto* streamLite = static_cast<Hccl::StreamLite*>(threadPtr->GetStreamLitePtr());
    CHK_PTR_NULL(streamLite);
    auto* rtsq = streamLite->GetRtsq();
    CHK_PTR_NULL(rtsq);
    rtsq->Reset(true);
    CHK_RET(threadPtr->FillThreadEntityRtsq(*entity));
    return HcommThreadSetNsStatus(handle, HCOMM_THREAD_STATUS_READY);
#endif
}

HcommResult HcommThreadSetNsStatus(ThreadHandle handle, HcommThreadStatus status)
{
    CHK_PRT_RET(handle == 0, HCCL_ERROR("[%s] thread handle is 0", __func__), HCOMM_E_PARA);
    auto* entity = ReinterpretAs<HcommThreadEntity*>(handle);
    auto isGe950 = hcomm::EqualToOrGreaterThan950();
    CHK_PRT_RET(!isGe950.has_value(), HCCL_ERROR("[%s] get device type failed.", __func__), HCOMM_E_INTERNAL);
    CHK_PRT_RET(
        !*isGe950, HCCL_ERROR("[%s] set ns status is not supported on non-950 platform.", __func__),
        HCOMM_E_NOT_SUPPORT);
#if defined(__aarch64__) || defined(__arm__)
    asm volatile("dmb sy" ::: "memory");
#else
    asm volatile("" ::: "memory");
#endif
    auto* statusAddr = ReinterpretAs<volatile HcommThreadStatus*>(&entity->status);
    *statusAddr = status;
    return HCOMM_SUCCESS;
}

HcommResult HcommThreadUnwrapHandle(ThreadHandle* handle)
{
#ifndef CCL_KERNEL_AICPU
    (void)handle;
    return static_cast<HcommResult>(HCOMM_E_NOT_SUPPORT);
#else
    CHK_PTR_NULL(handle);
    return static_cast<HcommResult>(hccl::UnwrapThreadHandle(*handle));
#endif
}

HcommResult HcommThreadGetStreamLite(ThreadHandle handle, void** streamLite)
{
#ifndef CCL_KERNEL_AICPU
    (void)handle;
    (void)streamLite;
    return static_cast<HcommResult>(HCOMM_E_NOT_SUPPORT);
#else
    CHK_PTR_NULL(streamLite);
    std::shared_ptr<hccl::Thread> thread;
    HcommResult ret = GetThreadByHandle(handle, thread);
    CHK_PRT_RET(
        ret != HCOMM_SUCCESS,
        HCCL_ERROR(
            "[%s] GetThreadByHandle fail, thread[0x%llx], ret[%d]", __func__, static_cast<unsigned long long>(handle),
            static_cast<int>(ret)),
        ret);
    *streamLite = thread->GetStreamLitePtr();
    CHK_PRT_RET(
        *streamLite == nullptr,
        HCCL_ERROR("[%s] streamLite is null, thread[0x%llx]", __func__, static_cast<unsigned long long>(handle)),
        HCOMM_E_PTR);
    return HCOMM_SUCCESS;
#endif
}

HcommResult HcommThreadIsFakeDeviceRes(ThreadHandle handle, bool* isFake)
{
#ifndef CCL_KERNEL_AICPU
    (void)handle;
    (void)isFake;
    return static_cast<HcommResult>(HCOMM_E_NOT_SUPPORT);
#else
    CHK_PTR_NULL(isFake);
    std::shared_ptr<hccl::Thread> thread;
    HcommResult ret = GetThreadByHandle(handle, thread);
    CHK_PRT_RET(
        ret != HCOMM_SUCCESS,
        HCCL_ERROR(
            "[%s] GetThreadByHandle fail, thread[0x%llx], ret[%d]", __func__, static_cast<unsigned long long>(handle),
            static_cast<int>(ret)),
        ret);
    *isFake = thread->IsFakeDeviceRes();
    return HCOMM_SUCCESS;
#endif
}

HcommResult HcommThreadSetStatus(ThreadHandle handle, ThreadStatus status)
{
#ifndef CCL_KERNEL_AICPU
    (void)handle;
    (void)status;
    return static_cast<HcommResult>(HCOMM_E_NOT_SUPPORT);
#else
    std::shared_ptr<hccl::Thread> thread;
    HcommResult ret = GetThreadByHandle(handle, thread);
    CHK_PRT_RET(
        ret != HCOMM_SUCCESS,
        HCCL_ERROR(
            "[%s] GetThreadByHandle fail, thread[0x%llx], ret[%d]", __func__, static_cast<unsigned long long>(handle),
            static_cast<int>(ret)),
        ret);
    auto* aicpuTsThread = dynamic_cast<hccl::AicpuTsThread*>(thread.get());
    CHK_PRT_RET(
        aicpuTsThread == nullptr,
        HCCL_ERROR("[%s] thread handle type mismatch[0x%llx]", __func__, static_cast<unsigned long long>(handle)),
        HCOMM_E_PTR);
    aicpuTsThread->SetStatus(status);
    HCCL_INFO(
        "[%s] set thread[0x%llx] status[%u].", __func__, static_cast<unsigned long long>(handle),
        static_cast<uint8_t>(status));
    return HCOMM_SUCCESS;
#endif
}

HcommResult HcommThreadRegisterCacheCallback(ThreadHandle handle)
{
#ifndef CCL_KERNEL_AICPU
    (void)handle;
    return static_cast<HcommResult>(HCOMM_E_NOT_SUPPORT);
#else
    std::shared_ptr<hccl::Thread> thread;
    HcommResult ret = GetThreadByHandle(handle, thread);
    CHK_PRT_RET(
        ret != HCOMM_SUCCESS,
        HCCL_ERROR(
            "[%s] GetThreadByHandle fail, thread[0x%llx], ret[%d]", __func__, static_cast<unsigned long long>(handle),
            static_cast<int>(ret)),
        ret);
    auto* threadPtr = dynamic_cast<hccl::AicpuTsThread*>(thread.get());
    CHK_PRT_RET(
        threadPtr == nullptr,
        HCCL_ERROR("[%s] thread handle type mismatch[0x%llx]", __func__, static_cast<unsigned long long>(handle)),
        HCOMM_E_PTR);
    auto* streamLite = static_cast<Hccl::StreamLite*>(threadPtr->GetStreamLitePtr());
    CHK_PTR_NULL(streamLite);
    auto* rtsqA5 = dynamic_cast<Hccl::RtsqA5*>(streamLite->GetRtsq());
    CHK_PTR_NULL(rtsqA5);
    CHK_RET(rtsqA5->SetAicpuTsThreadPtr(threadPtr));
    CHK_RET(rtsqA5->SetNeedCacheTaskCallback(hcomm::AicpuTaskCacheManager::NeedCacheTask));
    CHK_RET(rtsqA5->SetAddSqeArrayCallback(
        hcomm::AicpuTaskCacheManager::MakeAddSqeArrayCallback(std::static_pointer_cast<hccl::AicpuTsThread>(thread))));
    return HCOMM_SUCCESS;
#endif
}

HcommResult HcommThreadDestroy(ThreadHandle handle)
{
#ifndef CCL_KERNEL_AICPU
    (void)handle;
    return static_cast<HcommResult>(HCOMM_E_NOT_SUPPORT);
#else
    CHK_PRT_RET(handle == 0, HCCL_ERROR("[%s] thread handle is 0", __func__), HCOMM_E_PARA);
    HcommThreadDestroyCallback callback = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_collCommThreadMapMtx);
        size_t erased = g_collCommThreadMap.erase(handle);
        CHK_PRT_RET(
            erased == 0,
            HCCL_WARNING(
                "[%s] thread handle[0x%llx] not found in registry", __func__, static_cast<unsigned long long>(handle)),
            HCOMM_E_NOT_FOUND);
        callback = g_threadDestroyCallback;
    }
    // 在锁外回调：销毁回调（如 order 控制流 Registry 反注册）持各自互斥，避免锁序嵌套
    if (callback != nullptr) {
        callback(handle);
    }
    return HCOMM_SUCCESS;
#endif
}

HcommResult HcommThreadRegisterDestroyCallback(HcommThreadDestroyCallback callback)
{
#ifndef CCL_KERNEL_AICPU
    (void)callback;
    return static_cast<HcommResult>(HCOMM_E_NOT_SUPPORT);
#else
    std::lock_guard<std::mutex> lock(g_collCommThreadMapMtx);
    g_threadDestroyCallback = callback;
    return HCOMM_SUCCESS;
#endif
}
