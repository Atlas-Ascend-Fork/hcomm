/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aicpu_thread_process.h"
#include "common/dev_type_utils_pub.h"
#include "task_exception/device/exception_handle.h"
#include "comm_engine/thread/device/device_thread_pub.h"
#include "stream_lite.h"
#include "aicpu_rtsq_poll_daemon.h"
#include "cpu_device_thread.h"
#include "cpu_device_thread_registry.h"
#include "ascend_hal.h"
#include "task_exception/device/esched_event_dev.h"
#include "adapter/adapter_hal.h"
#include "adapter_hal_pub.h"

using namespace hccl;

std::shared_mutex AicpuThreadProcess::mutex_;
std::vector<std::shared_ptr<hccl::Thread>> AicpuThreadProcess::threads_;
std::unordered_map<ThreadHandle, hccl::Thread*> AicpuThreadProcess::handleThreadMap_;
std::mutex AicpuThreadProcess::bgThreadMutex_;
bool AicpuThreadProcess::daemonFuncRegistered_ = false;
int32_t AicpuThreadProcess::bgUserDevId_ = -1;
uint32_t AicpuThreadProcess::bgEschedDevId_ = 0;
bool AicpuThreadProcess::bgEschedAttached_ = false;
Hccl::CommandToBackGroud AicpuThreadProcess::commandToBackGroud_ = Hccl::CommandToBackGroud::Default;
std::function<HcclResult(u32, u32, const Hccl::TaskParam&, u64)> AicpuThreadProcess::defaultDfxCallback_;

HcclResult AicpuThreadProcess::InitThreads(ThreadMgrAicpuParam* param)
{
    CHK_PTR_NULL(param);
    u32 threadNum = param->threadNum;
    auto** deviceHandle = static_cast<HcommThreadEntity**>(param->deviceHandle);
    CHK_PTR_NULL(deviceHandle);
    for (u32 i = 0; i < threadNum; ++i) {
        CHK_PTR_NULL(deviceHandle[i]);
    }
    std::vector<std::shared_ptr<Thread>> outThreads;
    outThreads.reserve(threadNum);
    std::string hcomId(param->hcomId);
    CHK_RET(AicpuThreadProcess::ResumeThread(param, outThreads, false));

    // 由调用方 AicpuThreadInit 持有 mutex_ 写锁保护，此处 check-then-set 无并发风险
    if (!defaultDfxCallback_) { // HcommThreadAlloc接口暂未适配profiling和上报task的能力
        defaultDfxCallback_ = [](u32 streamId, u32 taskId, [[maybe_unused]] const Hccl::TaskParam& taskParam,
                                 [[maybe_unused]] u64 handle) {
            HCCL_DEBUG("[AicpuThreadProcess] order launch dfx callback, streamId[%u], taskId[%u]", streamId, taskId);
            return HCCL_SUCCESS;
        };
    }

    for (size_t i = 0; i < threadNum; ++i) {
        ThreadHandle rawHandle = reinterpret_cast<ThreadHandle>(outThreads[i].get());
        deviceHandle[i]->compatThreadHandle = rawHandle;
        HCCL_INFO("[AicpuThreadProcess][%s] threadHandle[%zu] = [%lu]", __func__, i, rawHandle);
        // DPU 线程不持有设备流资源，DFX 注册按 fakeDeviceRes_ 拦截（与 L2 ThreadAicpuMgr 同口径）
        if (outThreads[i]->IsFakeDeviceRes()) {
            continue;
        }
        int32_t ret = HcommThreadRegisterDfx(rawHandle, defaultDfxCallback_);
        if (ret != 0) {
            HCCL_WARNING(
                "[AicpuThreadProcess][%s] HcommThreadRegisterDfx is unsuccessful, ret[%d], deviceHandle[%zu]", __func__,
                ret, i);
        }
    }
    for (u32 i = 0; i < threadNum; ++i) {
        handleThreadMap_[reinterpret_cast<ThreadHandle>(deviceHandle[i])] = outThreads[i].get();
    }
    threads_.insert(
        threads_.end(), std::make_move_iterator(outThreads.begin()), std::make_move_iterator(outThreads.end()));
    HCCL_INFO(
        "[AicpuThreadProcess][%s] comm identifier[%s], init threads num[%u] success", __func__, hcomId.c_str(),
        threadNum);
    return HCCL_SUCCESS;
}

const std::vector<std::shared_ptr<hccl::Thread>>& AicpuThreadProcess::GetThreads() { return threads_; }

const std::unordered_map<ThreadHandle, hccl::Thread*>& AicpuThreadProcess::GetHandleThreadMap()
{
    return handleThreadMap_;
}

std::shared_mutex& AicpuThreadProcess::GetMutex() { return mutex_; }

HcclResult AicpuThreadProcess::AicpuThreadInit(ThreadMgrAicpuParam* param)
{
    CHK_RET(hrtSetWorkModeAicpu(true));
    CHK_RET(hrtSetlocalDevice(param->deviceLogicId));
    CHK_RET(hrtSetlocalDeviceType(static_cast<DevType>(param->deviceType)));

    {
        std::unique_lock<std::shared_mutex> rwlock(mutex_);
        HcclResult ret = InitThreads(param);
        CHK_PRT_RET(
            ret != HCCL_SUCCESS,
            HCCL_ERROR(
                "[AicpuThreadProcess][AicpuThreadInit]errNo[0x%016llx] Failed to init threads", HCCL_ERROR_CODE(ret)),
            ret);
    }

    // 谓词经 hrtSetlocalDeviceType 取数；原站点忽略失败，按 value_or(false) 兜底不启后台线程
    if (hcomm::EqualToOrGreaterThan950().value_or(false)) {
        InitBackGroundThread(param->deviceLogicId);
    }
    return HCCL_SUCCESS;
}

HcclResult AicpuThreadProcess::AicpuThreadDestroy(ThreadMgrAicpuParam* param)
{
    CHK_PTR_NULL(param);
    HCCL_INFO("[AicpuThreadProcess][%s] threadNum[%u]", __func__, param->threadNum);

    bool needStopBgThread = false;
    std::vector<ThreadHandle> indOpThreadHandles;
    {
        std::unique_lock<std::shared_mutex> rwlock(mutex_);
        auto** deviceHandle = static_cast<HcommThreadEntity**>(param->deviceHandle);
        if (deviceHandle == nullptr) {
            HCCL_ERROR("[AicpuThreadProcess][%s] deviceHandle is nullptr", __func__);
            return HCCL_E_PTR;
        }

        for (u32 i = 0; i < param->threadNum; ++i) {
            if (deviceHandle[i] == nullptr) {
                HCCL_WARNING("[AicpuThreadProcess][%s] skip null device entity[%u]", __func__, i);
                continue;
            }
            const ThreadHandle handle = deviceHandle[i]->compatThreadHandle;
            if (handle == 0) {
                HCCL_WARNING("[AicpuThreadProcess][%s] skip empty thread handle[%u]", __func__, i);
                continue;
            }
            // 登记句柄即映射表 key，销毁同步摘除
            handleThreadMap_.erase(reinterpret_cast<ThreadHandle>(deviceHandle[i]));
            // DPU 线程由 L2 建实体并在 device 侧登记，销毁恒走这里：无论本容器里有没有该句柄，
            // 都先按句柄摘一次登记（幂等），避免留下指向已析构实体的悬垂映射
            bool isCpuDeviceThread = EraseCpuDeviceThread(handle);
            auto it = std::find_if(threads_.begin(), threads_.end(), [handle](const std::shared_ptr<Thread>& ptr) {
                return reinterpret_cast<ThreadHandle>(ptr.get()) == handle;
            });
            if (it == threads_.end()) {
                if (isCpuDeviceThread) {
                    HCCL_DEBUG("[AicpuThreadProcess][%s] destroyed cpu device thread handle[0x%llx]", __func__, handle);
                    continue;
                }
                // 该句柄是 indop/导出通道线程，登记在设备全局注册表、不在本模块的 threads_ 里：
                // 先收集，出锁后再用 HcommThreadDestroy 逐个销毁
                HCCL_DEBUG("[AicpuThreadProcess][%s] thread handle[0x%llx] not found in threads_", __func__, handle);
                indOpThreadHandles.push_back(handle);
                continue;
            }
            Hccl::StreamLite* streamLite = static_cast<Hccl::StreamLite*>((*it)->GetStreamLitePtr());
            if (streamLite != nullptr) {
                hcomm::ExceptionHandle::GetInstance().ClearStreamState(streamLite->GetSqId());
            }
            threads_.erase(it);
            HCCL_DEBUG("[AicpuThreadProcess][%s] destroyed thread handle[0x%llx]", __func__, handle);
        }

        if (threads_.empty()) {
            needStopBgThread = true;
        }
    }

    for (ThreadHandle handle : indOpThreadHandles) {
        HcommResult ret = HcommThreadDestroy(handle);
        if (ret != HCOMM_SUCCESS) {
            HCCL_WARNING(
                "[AicpuThreadProcess][%s] skip thread handle[0x%llx], HcommThreadDestroy ret[0x%016llx]", __func__,
                handle, HCOM_ERROR_CODE(ret));
        }
    }

    if (needStopBgThread) {
        StopBackGroundThread();
    }

    HCCL_INFO("[AicpuThreadProcess][%s] success", __func__);
    return HCCL_SUCCESS;
}

void AicpuThreadProcess::InitBackGroundThread(int32_t userDevId)
{
    std::lock_guard<std::mutex> lock(bgThreadMutex_);

    /* 记录host能识别的设备ID（userDevId），上报给host的event需要用 */
    bgUserDevId_ = userDevId;
    hcomm::ExceptionHandle::GetInstance().SetUserDevId(userDevId);
    if (daemonFuncRegistered_) {
        HCCL_INFO("[AicpuThreadProcess][%s] background thread already started, skip.", __func__);
        return;
    }
    uint32_t eschedDevId = 0;
    bool devIdFound = false;
    {
        std::shared_lock<std::shared_mutex> rlock(mutex_);
        for (const auto& t : threads_) {
            auto* streamLite = static_cast<Hccl::StreamLite*>(t != nullptr ? t->GetStreamLitePtr() : nullptr);
            if (streamLite == nullptr) {
                continue; /* fake 流/DPU 线程无 StreamLite，取下一个 */
            }
            uint32_t phyId = streamLite->GetDevPhyId();
            drvError_t idRet = drvGetLocalDevIDByHostDevID(phyId, &eschedDevId);
            if (idRet != DRV_ERROR_NONE) {
                HCCL_WARNING(
                    "[AicpuThreadProcess][%s] get local devid fail, ret[%d], phyId[%u]", __func__, idRet, phyId);
                continue;
            }
            devIdFound = true;
            break;
        }
    }
    if (!devIdFound) {
        eschedDevId = static_cast<uint32_t>(bgUserDevId_);
        HCCL_RUN_WARNING(
            "[AicpuThreadProcess][%s] no usable stream, fallback to userDevId[%u] for esched attach", __func__,
            eschedDevId);
    }
    HcclResult attachRet = hrtHalEschedAttachDevice(eschedDevId);
    HCCL_INFO("[AicpuThreadProcess][%s] esched attach localDevId[%u] ret[%d]", __func__, eschedDevId, attachRet);
    if (attachRet != HCCL_SUCCESS) {
        HCCL_RUN_WARNING(
            "[AicpuThreadProcess][%s] esched attach fail, ret[%d], localDevId[%u]", __func__, attachRet, eschedDevId);
    } else {
        bgEschedDevId_ = eschedDevId;
        bgEschedAttached_ = true;
    }
    // 注册守护进程函数
    Hccl::AicpuDaemonService::GetInstance().Register(&hcomm::ExceptionHandle::GetInstance());
    Hccl::AicpuDaemonService::GetInstance().Register(&hcomm::RtsqPollCompletionDaemon::GetInstance());
    daemonFuncRegistered_ = true;

    static auto daemonServiceRun = [](void* info) {
        Hccl::AicpuDaemonService::GetInstance().ServiceRun(info);
    };
    static auto daemonServiceStop = [](void* info) {
        Hccl::AicpuDaemonService::GetInstance().ServiceStop(info);
    };

    commandToBackGroud_ = Hccl::CommandToBackGroud::Default;

    // 启动背景线程，背景线程在runtime实现有保护，背景线程已经启动后会直接返回。
    if (Hccl::StartMC2MaintenanceThread != nullptr) {
        Hccl::StartMC2MaintenanceThread(
            daemonServiceRun, &commandToBackGroud_, daemonServiceStop, &commandToBackGroud_);
        HCCL_INFO("[%s]start BackGround thread success.", __func__);
    } else {
        HCCL_WARNING("[%s]StartMC2MaintenanceThread func is nullptr", __func__);
    }
}

void AicpuThreadProcess::StopBackGroundThread()
{
    std::lock_guard<std::mutex> lock(bgThreadMutex_);
    // 背景线程是同集合通信共用，这里不停止背景线程，只是将守护函数注销
    Hccl::AicpuDaemonService::GetInstance().Unregister(&hcomm::ExceptionHandle::GetInstance());
    Hccl::AicpuDaemonService::GetInstance().Unregister(&hcomm::RtsqPollCompletionDaemon::GetInstance());
    daemonFuncRegistered_ = false;
    // device 本地监听已结束：上报 teardown 给 host，再 detach 自己；
    HcommEschedExceptionMsg teardownMsg = {};
    teardownMsg.deviceId = static_cast<uint32_t>(bgUserDevId_); /* payload 保持 userDevId 口径 */

    if (bgEschedAttached_) {
        (void)HcommEschedNotifyHost(bgEschedDevId_, HCOMM_ESCHED_SUB_EVENT_TEARDOWN, &teardownMsg);
        (void)hrtHalEschedDettachDevice(bgEschedDevId_);
        bgEschedAttached_ = false;
        bgEschedDevId_ = 0;
    }
    bgUserDevId_ = -1;
    HCCL_INFO("[AicpuThreadProcess][%s] success", __func__);
}

HcclResult AicpuThreadProcess::ResumeThread(
    ThreadMgrAicpuParam* param, std::vector<std::shared_ptr<Thread>>& outThreads, bool isSupplementNotify)
{
    CHK_PTR_NULL(param);
    u32 threadNum = param->threadNum;
    std::string hcomId(param->hcomId);
    auto** deviceHandle = static_cast<HcommThreadEntity**>(param->deviceHandle);
    if (isSupplementNotify) {
        CHK_PTR_NULL(deviceHandle);
        for (u32 i = 0; i < threadNum; ++i) {
            CHK_PTR_NULL(deviceHandle[i]);
        }
    }
    for (u32 i = 0; i < threadNum; ++i) {
        // CPU 线程建专属实体：无 notify 序列化描述，也不下发 uid，须先于 uid 解析分派
        bool isCpuDeviceThread = false;
        std::shared_ptr<Thread> cpuDeviceThread;
        HcclResult makeRet = MakeCpuDeviceThread(
            param->threadType, param->hcomId, param->deviceLogicId, param->deviceType, isCpuDeviceThread,
            cpuDeviceThread);
        if (makeRet != HCCL_SUCCESS) {
            // 实体已在 MakeCpuDeviceThread 内登记进 registry，失败须先摘除本批已登记句柄，
            // 否则 outThreads 随本函数返回析构后，registry 成为唯一强引用、实体永久泄漏
            for (const auto& created : outThreads) {
                (void)EraseCpuDeviceThread(reinterpret_cast<ThreadHandle>(created.get()));
            }
            return makeRet;
        }
        if (isCpuDeviceThread) {
            outThreads.emplace_back(std::move(cpuDeviceThread));
            continue;
        }
        uint32_t uidLen = 0;
        const char* uidData = GetThreadUid(param, i, uidLen);
        CHK_PRT_RET(
            uidData == nullptr,
            HCCL_ERROR("[AicpuThreadProcess][%s] thread[%u] uid invalid, uidLen[%u]", __func__, i, uidLen),
            HCCL_E_PARA);
        std::string thdUniqueId(uidData, uidLen);
        std::shared_ptr<AicpuTsThread> thread;
        EXCEPTION_CATCH((thread = std::make_shared<AicpuTsThread>(thdUniqueId)), return HCCL_E_PTR);
        thread->SetCommEngine(param->engine);
        u32 notifyNum = 0;
        std::string notifyDesc;
        CHK_RET(thread->GetNotifyByUniqueId(notifyNum, notifyDesc));
        if (isSupplementNotify) {
            const ThreadHandle handle = deviceHandle[i]->compatThreadHandle;
            AicpuTsThread* threadPtr = reinterpret_cast<AicpuTsThread*>(handle);
            CHK_PTR_NULL(threadPtr);
            HCCL_INFO(
                "[%s]threadIdx[%u], threadHandle[%llu], notifyNum[%u], newNotifyNum[%u]", __func__, i, handle,
                threadPtr->GetNotifyNum(), notifyNum);
            CHK_RET(threadPtr->SupplementNotify(notifyNum, notifyDesc));
        } else {
            HcclResult ret = thread->Init();
            if (ret != HCCL_SUCCESS) {
                HCCL_ERROR(
                    "[AicpuThreadProcess][%s] comm identifier[%s], init threads num[%u] failed at index %u", __func__,
                    hcomId.c_str(), param->threadNum, i);
                return ret;
            }
            CHK_PTR_NULL(deviceHandle);
            CHK_PTR_NULL(deviceHandle[i]);
            CHK_RET(thread->FillThreadEntityRtsq(*deviceHandle[i]));
            outThreads.emplace_back(thread);
        }
    }
    return HCCL_SUCCESS;
}

HcclResult AicpuThreadProcess::AicpuThreadSupplementNotify(ThreadMgrAicpuParam* param)
{
    CHK_PTR_NULL(param);
    u32 threadNum = param->threadNum;
    std::string hcomId(param->hcomId);
    std::vector<std::shared_ptr<Thread>> outThreads;
    std::unique_lock<std::shared_mutex> rwlock(mutex_);
    CHK_RET(AicpuThreadProcess::ResumeThread(param, outThreads, true));

    HCCL_INFO(
        "[AicpuThreadProcess][%s] comm identifier[%s], init threads num[%u] success", __func__, hcomId.c_str(),
        threadNum);
    return HCCL_SUCCESS;
}
