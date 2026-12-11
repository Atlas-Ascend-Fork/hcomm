/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "esched_listener.h"

#include <algorithm>
#include <cstring>
#include <exception>
#include <sys/prctl.h>
#include "ascend_hal.h"
#include "adapter/adapter_hal.h"
#include "device_thread_registry.h"
#include "log.h"
#include "securec.h"
#include "esched_event_pub.h"

#ifdef __cplusplus
extern "C" {
#endif
__attribute__((weak)) drvError_t halGetHostID(uint32_t* host_id);
__attribute__((weak)) drvError_t
halEschedSubscribeEvent(unsigned int devId, unsigned int grpId, unsigned int threadId, unsigned long long eventBitmap);
__attribute__((weak)) drvError_t halEschedWaitEvent(
    unsigned int devId, unsigned int grpId, unsigned int threadId, int timeout, struct event_info* event);
#ifdef __cplusplus
}
#endif

namespace hcomm {

EschedEventListener& EschedEventListener::GetInstance()
{
    static EschedEventListener instance;
    return instance;
}

EschedEventListener::~EschedEventListener() { (void)Deinit(); }

HcclResult EschedEventListener::Register(HcommExceptionCallback cb, void* userData)
{
    CHK_PTR_NULL(cb);
    /* 检测几个依赖的弱符号是否加载成功，若未成功则不继续注册，向上返回不支持 */
    if (halEschedSubscribeEvent == nullptr || halEschedWaitEvent == nullptr || halGetHostID == nullptr) {
        eschedFatal_ = true;
        HCCL_RUN_WARNING("[EschedEventListener][%s] esched symbols unavailable, register not supported", __func__);
        return HCCL_E_NOT_SUPPORT;
    }
    // eschedFatal_ 置位后注册失败返回 NOT_SUPPORT
    CHK_PRT_RET(
        eschedFatal_,
        HCCL_RUN_WARNING(
            "[EschedEventListener][%s] esched channel unavailable or fatal, register not supported", __func__),
        HCCL_E_NOT_SUPPORT);
    std::lock_guard<std::mutex> lock(mutex_);
    if (deiniting_) {
        return HCCL_SUCCESS;
    }
    for (auto& entry : callbacks_) {
        if (entry.cb == cb) {
            entry.userData = userData;
            HCCL_INFO("[EschedEventListener][%s] update existing cb[%p], total[%zu]", __func__, cb, callbacks_.size());
            return HCCL_SUCCESS;
        }
    }
    callbacks_.push_back({cb, userData});
    HCCL_INFO("[EschedEventListener][%s] success, cb[%p], total[%zu]", __func__, cb, callbacks_.size());
    return HCCL_SUCCESS;
}

HcclResult EschedEventListener::Unregister(HcommExceptionCallback cb)
{
    CHK_PTR_NULL(cb);
    std::lock_guard<std::mutex> lock(mutex_);
    if (deiniting_) {
        return HCCL_SUCCESS;
    }
    size_t beforeSize = callbacks_.size();
    callbacks_.erase(
        std::remove_if(
            callbacks_.begin(), callbacks_.end(),
            [cb](const CallbackEntry& entry) {
                return entry.cb == cb;
            }),
        callbacks_.end());
    size_t removed = (beforeSize > callbacks_.size()) ? (beforeSize - callbacks_.size()) : 0;
    HCCL_INFO(
        "[EschedEventListener][%s] cb[%p], removed[%zu], remaining[%zu]", __func__, cb, removed, callbacks_.size());
    return HCCL_SUCCESS;
}

void EschedEventListener::OnHostThreadAlloc(int32_t userDevId, uint32_t threadNum, const ThreadHandle* threads)
{
    std::lock_guard<std::mutex> lock(mutex_);
    if (deiniting_) {
        return;
    }
    if (!eschedFatal_) {
        StopAndReclaimLocked();
        if (!listenerStarted_) {
            HcclResult startRet = StartListenerLocked();
            if (startRet != HCCL_SUCCESS) {
                eschedFatal_ = true;
                HCCL_ERROR(
                    "[EschedEventListener][%s] start failed, ret[%d], esched channel fatal, no restart", __func__,
                    startRet);
                return;
            }
        }
    }
    DeviceThreadRegistry* registry = DeviceThreadRegistry::Get(userDevId);
    if (registry == nullptr) {
        HCCL_ERROR("[EschedEventListener][%s] invalid userDevId[%d], skip handle register", __func__, userDevId);
        return;
    }
    registry->RegisterHandles(threads, threadNum);
    HCCL_INFO(
        "[EschedEventListener][%s] deviceId[%d], threadNum[%u], totalHandles[%u]", __func__, userDevId, threadNum,
        registry->GetCount());
}

void EschedEventListener::OnHostThreadFree(int32_t userDevId, const ThreadHandle* threads, uint32_t threadNum) const
{
    if (threads == nullptr || threadNum == 0) {
        return;
    }
    /* 句柄归属设备由调用方设备上下文确定，仅释放该设备登记表 */
    DeviceThreadRegistry* registry = DeviceThreadRegistry::Get(userDevId);
    if (registry == nullptr) {
        /* 对齐 OnHostThreadAlloc 对非法设备号的处理：报错并跳过 */
        HCCL_ERROR("[EschedEventListener][%s] invalid userDevId[%d], skip handle free", __func__, userDevId);
        return;
    }
    registry->UnregisterHandles(threads, threadNum);
}

HcclResult EschedEventListener::StartListenerLocked()
{
    if (halEschedSubscribeEvent == nullptr || halEschedWaitEvent == nullptr || halGetHostID == nullptr) {
        HCCL_ERROR("[EschedEventListener][%s] esched symbols unavailable", __func__);
        return HCCL_E_NOT_SUPPORT;
    }
    uint32_t hostId = 0;
    drvError_t hostIdRet = halGetHostID(&hostId);
    CHK_PRT_RET(
        hostIdRet != DRV_ERROR_NONE,
        HCCL_ERROR("[EschedEventListener][%s] halGetHostID failed, ret[%d]", __func__, hostIdRet), HCCL_E_DRV);
    hostId_ = hostId;
    HcclResult ret = hrtHalEschedAttachDevice(hostId_);
    CHK_PRT_RET(
        ret != HCCL_SUCCESS,
        HCCL_ERROR("[EschedEventListener][%s] attach hostId[%u] failed, ret[%d]", __func__, hostId_, ret), HCCL_E_DRV);

    ret = hrtHalEschedCreateGrp(hostId_, HCOMM_ESCHED_HOST_GROUP_ID, GRP_TYPE_BIND_CP_CPU);
    if (ret != HCCL_SUCCESS && ret != static_cast<HcclResult>(DRV_ERROR_GROUP_EXIST)) {
        HCCL_ERROR(
            "[EschedEventListener][%s] create grp[%u] failed, ret[%d]", __func__, HCOMM_ESCHED_HOST_GROUP_ID, ret);
        (void)hrtHalEschedDettachDevice(hostId_);
        return HCCL_E_DRV;
    }

    drvError_t subRet
        = halEschedSubscribeEvent(hostId_, HCOMM_ESCHED_HOST_GROUP_ID, EVENT_THREAD_ID, 1ULL << HCOMM_ESCHED_EVENT_ID);
    if (subRet != DRV_ERROR_NONE) {
        HCCL_ERROR("[EschedEventListener][%s] subscribe failed, ret[%d]", __func__, subRet);
        (void)hrtHalEschedDettachDevice(hostId_);
        return HCCL_E_DRV;
    }

    running_ = true;
    try {
        listenerThread_ = std::thread(&EschedEventListener::ListenerLoopWrapper);
    } catch (const std::exception& e) {
        running_ = false;
        (void)hrtHalEschedDettachDevice(hostId_);
        HCCL_ERROR("[EschedEventListener][%s] create listener thread failed: %s", __func__, e.what());
        return HCCL_E_INTERNAL;
    }
    listenerStarted_ = true;
    HCCL_INFO(
        "[EschedEventListener][%s] listener started, hostId[%u], grpId[%u]", __func__, hostId_,
        HCOMM_ESCHED_HOST_GROUP_ID);
    return HCCL_SUCCESS;
}

void EschedEventListener::StopAndReclaimLocked()
{
    if (listenerStarted_ && !running_.load(std::memory_order_acquire) && listenerThread_.joinable()) {
        listenerThread_.join();
        listenerStarted_ = false;
        HCCL_INFO("[EschedEventListener][%s] listener thread reclaimed", __func__);
    }
}

void EschedEventListener::HandleTearDownEvent(int32_t userDevId)
{
    std::lock_guard<std::mutex> lock(mutex_);
    DeviceThreadRegistry* registry = DeviceThreadRegistry::Get(userDevId);
    if (registry == nullptr) {
        HCCL_RUN_WARNING("[EschedEventListener][%s] unknown teardown, deviceId[%d]", __func__, userDevId);
        return;
    }
    if (registry->GetCount() > 0) {
        HCCL_RUN_WARNING(
            "[EschedEventListener][%s] stale teardown ignored, deviceId[%d], activeHandles[%u]", __func__, userDevId,
            registry->GetCount());
        return;
    }
    if (!AllDevicesIdleLocked()) {
        HCCL_INFO("[EschedEventListener][%s] deviceId[%d] torn down, other devices still active", __func__, userDevId);
        return;
    }
    running_ = false;
    HCCL_INFO("[EschedEventListener][%s] all devices idle, stop listener", __func__);
}

bool EschedEventListener::AllDevicesIdleLocked() const
{
    for (int32_t dev = 0; dev < DeviceThreadRegistry::MAX_DEVICE_NUM; ++dev) {
        DeviceThreadRegistry* registry = DeviceThreadRegistry::Get(dev);
        if (registry != nullptr && registry->GetCount() > 0) {
            return false;
        }
    }
    return true;
}

void EschedEventListener::HandleExceptionEvent(const HcommEschedExceptionMsg& msg)
{
    HcommExceptionInfo info = {};
    (void)HcommExceptionInfoInit(&info);
    info.thread = msg.thread;
    info.taskId = msg.taskId;
    info.retCode = msg.retCode;
    info.deviceId = msg.deviceId;

    /* 快照后解锁回调，避免回调内 Register/Unregister 与锁死锁；
     * 悬垂窗口契约：Unregister 后快照中仍有该条目，在途回调会继续执行，
     * userData 须由调用方保证存活至回调完成 */
    std::vector<CallbackEntry> snapshot;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        snapshot = callbacks_;
    }

    HCCL_INFO(
        "[EschedEventListener][%s] dispatch exception, deviceId[%u], taskId[%u], cbNum[%zu]", __func__, msg.deviceId,
        msg.taskId, snapshot.size());
    for (auto& entry : snapshot) {
        if (entry.cb == nullptr) {
            continue;
        }
        try {
            entry.cb(&info, entry.userData);
        } catch (const std::exception& e) {
            HCCL_ERROR("[EschedEventListener][%s] callback threw exception:%s", __func__, e.what());
        } catch (...) {
            HCCL_ERROR("[EschedEventListener][%s] callback threw unknown exception", __func__);
        }
    }
}

void EschedEventListener::ListenerLoopWrapper() { GetInstance().ListenerLoop(); }

void EschedEventListener::ListenerLoop()
{
    const char threadName[] = "Hccl_Esched_Listener";
    (void)prctl(PR_SET_NAME, threadName, 0, 0, 0);
    HCCL_RUN_INFO("[EschedEventListener][%s] listener loop start, hostId[%u]", __func__, hostId_);

    if (halEschedWaitEvent == nullptr) {
        HCCL_ERROR("[EschedEventListener][%s] esched symbols unavailable, exit loop", __func__);
        eschedFatal_ = true;
        running_ = false;
        return;
    }

    bool dropLogged = false;
    while (running_.load(std::memory_order_acquire)) {
        struct event_info event = {};
        drvError_t ret
            = halEschedWaitEvent(hostId_, HCOMM_ESCHED_HOST_GROUP_ID, EVENT_THREAD_ID, WAIT_TIMEOUT_MS, &event);
        if (ret == DRV_ERROR_NONE) {
            if (event.priv.msg_len != sizeof(HcommEschedExceptionMsg)) {
                if (!dropLogged) {
                    HCCL_ERROR(
                        "[EschedEventListener][%s] invalid event, msgLen[%u], expect[%zu]", __func__,
                        event.priv.msg_len, sizeof(HcommEschedExceptionMsg));
                    dropLogged = true;
                }
                continue;
            }
            HcommEschedExceptionMsg msg = {};
            errno_t memRet = memcpy_s(&msg, sizeof(msg), event.priv.msg, sizeof(msg));
            if (memRet != EOK) {
                if (!dropLogged) {
                    HCCL_ERROR("[EschedEventListener][%s] memcpy_s event msg failed, ret[%d]", __func__, memRet);
                    dropLogged = true;
                }
                continue;
            }

            HCCL_INFO(
                "[EschedEventListener][%s] event received, subEvent[%u], deviceId[%u], taskId[%u], retCode[%u]",
                __func__, event.comm.subevent_id, msg.deviceId, msg.taskId, msg.retCode);

            if (event.comm.subevent_id == HCOMM_ESCHED_SUB_EVENT_TEARDOWN) {
                HandleTearDownEvent(static_cast<int32_t>(msg.deviceId));
            } else {
                HandleExceptionEvent(msg);
            }
        } else if (ret == DRV_ERROR_SCHED_WAIT_TIMEOUT || ret == DRV_ERROR_NO_EVENT) {
            continue; /* 正常无事件超时，继续等 */
        } else {
            HCCL_ERROR("[EschedEventListener][%s] waitEvent error, ret[%d], exit loop", __func__, ret);
            eschedFatal_ = true;
            break;
        }
    }

    running_ = false;
    (void)hrtHalEschedDettachDevice(hostId_);
    HCCL_RUN_INFO("[EschedEventListener][%s] listener loop exit", __func__);
}

HcclResult EschedEventListener::Deinit()
{
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!listenerStarted_) {
            return HCCL_SUCCESS;
        }
        deiniting_ = true;
        running_ = false;
    }

    if (listenerThread_.joinable()) {
        listenerThread_.join();
    }
    std::lock_guard<std::mutex> lock(mutex_);
    listenerStarted_ = false;
    deiniting_ = false;
    HCCL_INFO("[EschedEventListener][%s] deinit success", __func__);
    return HCCL_SUCCESS;
}

} // namespace hcomm
