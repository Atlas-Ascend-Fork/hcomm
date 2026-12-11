/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ESCHED_LISTENER_H
#define ESCHED_LISTENER_H

#include <atomic>
#include <cstdint>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>
#include "hccl_types.h"
#include "hcomm_exception.h"
#include "esched_event_pub.h"

namespace hcomm {

/**
 * @brief esched 事件监听单例
 * @note 单线程监听 WaitEvent 接收所有 device 跨设备投递的事件。
 *       生命周期：首次 HcommThreadAlloc 拉起，全部 device teardown 后立即停止
 */
class EschedEventListener {
public:
    static EschedEventListener& GetInstance();

    /**
     * @brief 注册回调
     */
    HcclResult Register(HcommExceptionCallback cb, void* userData);

    /**
     * @brief 注销回调
     */
    HcclResult Unregister(HcommExceptionCallback cb);

    /**
     * @brief HcommThreadAlloc 成功后调用：线程未运行则拉起监听 + 登记句柄并累加设备线程计数
     * @param[in] userDevId 当前设备ID（host上下文）
     * @param[in] threadNum     本次分配的 AICPU 线程数
     * @param[in] threads       本次分配返回给调用方的句柄数组
     */
    void OnHostThreadAlloc(int32_t userDevId, uint32_t threadNum, const ThreadHandle* threads);

    /**
     * @brief HcommThreadFree 下发销毁 kernel 前调用：按句柄归属设备精确路由扣减线程计数
     * @param[in] userDevId 句柄所属设备ID（取自调用线程当前设备上下文）
     * @param[in] threadNum     本次销毁的 AICPU 线程数
     * @param[in] threads       本次销毁的句柄数组
     */
    void OnHostThreadFree(int32_t userDevId, const ThreadHandle* threads, uint32_t threadNum) const;

    /**
     * @brief 进程退出路径：停监听线程。注意不可在监听线程自身调用
     */
    HcclResult Deinit();

private:
    EschedEventListener() = default;
    ~EschedEventListener();
    EschedEventListener(const EschedEventListener&) = delete;
    EschedEventListener& operator=(const EschedEventListener&) = delete;

    struct CallbackEntry {
        HcommExceptionCallback cb{nullptr};
        void* userData{nullptr};
    };

    static void ListenerLoopWrapper(); /* 线程入口 */
    void ListenerLoop();
    void HandleExceptionEvent(const HcommEschedExceptionMsg& msg); /* subevent=1：触发异常回调 */
    void HandleTearDownEvent(int32_t userDevId);                   /* subevent=0：device停止背景线程 */
    HcclResult StartListenerLocked();                              /* attach(hostId)+CreateGrp+Subscribe+起线程 */
    void StopAndReclaimLocked();       /* join 已退出的监听线程并复位状态，允许重启 */
    bool AllDevicesIdleLocked() const; /* 所有已登记设备的线程句柄数均为 0 */

    std::mutex mutex_;
    std::vector<CallbackEntry> callbacks_;     /* 回调列表 */
    std::atomic<bool> listenerStarted_{false}; /* 表示线程启动过且没被回收 */
    std::atomic<bool> deiniting_{false};       /* 表示单例对象已经进入析构状态 */
    std::atomic<bool> running_{false};         /* 表示线程是否运行中 */
    std::atomic<bool> eschedFatal_{false}; /* esched 通道故障标记：置位后不再拉起监听线程，Register 返回 NOT_SUPPORT */

    uint32_t hostId_{0};
    std::thread listenerThread_;

    static constexpr uint32_t EVENT_THREAD_ID = 0;
    static constexpr int32_t WAIT_TIMEOUT_MS = 10;
};

} // namespace hcomm

#endif // ESCHED_LISTENER_H
