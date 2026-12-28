/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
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
#include "task_exception/inc/esched_event_pub.h"
#include "common/dev_type_utils_pub.h"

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
    /* 仅 950 及后续代际支持 host 侧回调注册 */
    if (!hcomm::EqualToOrGreaterThan950().value_or(false)) {
        HCCL_RUN_WARNING("[EschedEventListener][%s] device generation not supported, register not supported", __func__);
        return HCCL_E_NOT_SUPPORT;
    }
    /* 检测几个依赖的弱符号是否加载成功，未成功则迁移 CLOSED 终态并向上返回不支持 */
    bool symbolsUnavailable
        = halEschedSubscribeEvent == nullptr || halEschedWaitEvent == nullptr || halGetHostID == nullptr;
    std::lock_guard<std::mutex> lock(mutex_);
    if (symbolsUnavailable) {
        SetState(ListenerState::CLOSED);
        HCCL_RUN_WARNING("[EschedEventListener][%s] esched symbols unavailable, register not supported", __func__);
        return HCCL_E_NOT_SUPPORT;
    }
    /* CLOSED 终态下注册失败返回 NOT_SUPPORT（通道此前已故障或监听器已关闭） */
    if (GetState() == ListenerState::CLOSED) {
        HCCL_RUN_WARNING(
            "[EschedEventListener][%s] esched channel unavailable or closed, register not supported", __func__);
        return HCCL_E_NOT_SUPPORT;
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
    /* 仅 950 及后续代际启用 host 监听，其他版本直接跳过 */
    if (!hcomm::EqualToOrGreaterThan950().value_or(false)) {
        return;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    /* CLOSED 终态不回收不重启（残留线程由 Deinit 兜底 join），其余状态先回收再按需重启 */
    if (GetState() != ListenerState::CLOSED) {
        StopAndReclaimLocked();
        if (GetState() == ListenerState::IDLE) {
            HcclResult startRet = StartListenerLocked();
            if (startRet != HCCL_SUCCESS) {
                SetState(ListenerState::CLOSED);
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

    SetState(ListenerState::RUNNING);
    try {
        listenerThread_ = std::thread(&EschedEventListener::ListenerLoopWrapper);
    } catch (const std::exception& e) {
        /* 仅回滚预置状态，CLOSED 由调用方 startRet 失败分支迁移 */
        SetState(ListenerState::IDLE);
        (void)hrtHalEschedDettachDevice(hostId_);
        HCCL_ERROR("[EschedEventListener][%s] create listener thread failed: %s", __func__, e.what());
        return HCCL_E_INTERNAL;
    }
    HCCL_INFO(
        "[EschedEventListener][%s] listener started, hostId[%u], grpId[%u]", __func__, hostId_,
        HCOMM_ESCHED_HOST_GROUP_ID);
    return HCCL_SUCCESS;
}

void EschedEventListener::StopAndReclaimLocked()
{
    if (GetState() == ListenerState::STOPPED && listenerThread_.joinable()) {
        listenerThread_.join();
        SetState(ListenerState::IDLE);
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
    /* 全部设备归零：请求监听线程停机 */
    if (GetState() == ListenerState::RUNNING) {
        SetState(ListenerState::STOPPED);
    }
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
        /* 仅当仍为 RUNNING 才迁移 CLOSED：Deinit 已置 CLOSED 时不覆盖 */
        (void)CasState(ListenerState::RUNNING, ListenerState::CLOSED);
        return;
    }

    bool dropLogged = false;
    while (GetState() == ListenerState::RUNNING) {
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
            /* 以 CAS 迁移 CLOSED，避免无锁的先读后写覆盖 Deinit 写入的状态：
             * Deinit 已置 CLOSED 时本迁移不生效，状态保持 CLOSED */
            (void)CasState(ListenerState::RUNNING, ListenerState::CLOSED);
            break;
        }
    }

    (void)hrtHalEschedDettachDevice(hostId_);
    HCCL_RUN_INFO("[EschedEventListener][%s] listener loop exit", __func__);
}

HcclResult EschedEventListener::Deinit()
{
    {
        std::lock_guard<std::mutex> lock(mutex_);
        ListenerState cur = GetState();
        if (cur == ListenerState::IDLE) {
            return HCCL_SUCCESS;
        }
        /* 置 CLOSED 兼作停机请求，监听线程见非 RUNNING 自行退出；已是 CLOSED 则无需迁移。
         * 监听线程的 CasState(RUNNING→CLOSED) 不取锁，若此处直接 store 会与它交错，
         * 故 RUNNING 入口以 CAS 迁移；迁移失败说明监听线程刚置 CLOSED，结果相同 */
        if (cur == ListenerState::RUNNING) {
            (void)CasState(ListenerState::RUNNING, ListenerState::CLOSED);
        } else if (cur == ListenerState::STOPPED) {
            SetState(ListenerState::CLOSED);
        }
    }

    if (listenerThread_.joinable()) {
        listenerThread_.join();
    }
    HCCL_INFO("[EschedEventListener][%s] deinit success", __func__);
    return HCCL_SUCCESS;
}

} // namespace hcomm
