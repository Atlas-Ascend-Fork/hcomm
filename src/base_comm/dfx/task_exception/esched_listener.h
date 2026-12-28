/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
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
#include "task_exception/inc/esched_event_pub.h"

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
    /**
     * @brief 监听线程生命周期状态机（IDLE/RUNNING/STOPPED/CLOSED）。
     * 状态迁移一览：
     * - IDLE → RUNNING：StartListenerLocked 成功（首次 alloc）
     * - RUNNING → IDLE：StartListenerLocked 创建线程失败，回滚预置的 RUNNING
     *   （瞬态，随后由调用方迁移 CLOSED）
     * - RUNNING → STOPPED：teardown 全设备归零，请求停机（线程见非 RUNNING 退出）
     * - STOPPED → IDLE：StopAndReclaimLocked 回收线程后复位（下次 alloc 可重启）
     * - IDLE → CLOSED：Register 前置弱符号缺失，或 StartListenerLocked 失败（调用方迁移）
     * - RUNNING → CLOSED：waitEvent 通道级错误，或 ListenerLoop 入口符号缺失
     *   （监听线程内以 CAS 原子迁移，不覆盖 Deinit 并发写入的状态）
     * - RUNNING/STOPPED → CLOSED：Deinit 关闭监听器（CLOSED 兼作停机请求，
     *   监听线程见非 RUNNING 自行退出）
     *
     * CLOSED 为终态，表示监听器不再拉起，成因有两种（esched 通道故障、Deinit 关闭），
     * 可通过日志区分。进入 CLOSED 后，本进程内不再拉起：Register 返回 NOT_SUPPORT，
     * alloc 不回收不重启（残留线程由 Deinit 兜底 join）。Deinit 遇 CLOSED 直接 join。
     */
    enum class ListenerState : int32_t {
        IDLE = 0, /* 监听未启动（初始态或回收后），可拉起 */
        RUNNING,  /* 监听线程运行中 */
        STOPPED,  /* 监听线程已退出/待回收（teardown 停机），下次 alloc 回收后重启 */
        CLOSED    /* 终态：监听器不再拉起（通道故障或 Deinit 关闭） */
    };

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
    void StopAndReclaimLocked(); /* join 已退出的监听线程并复位 IDLE，允许重启（STOPPED 且线程 joinable） */
    bool AllDevicesIdleLocked() const; /* 所有已登记设备的线程句柄数均为 0 */
    ListenerState GetState() const { return state_.load(std::memory_order_acquire); }
    void SetState(ListenerState newState) { state_.store(newState, std::memory_order_release); }
    /* 原子条件迁移（CAS）：仅当当前状态等于 expected 时迁移为 desired，否则不写——
     * 供监听线程与 Deinit 做条件迁移，避免无锁的先读后写与对方写入交错覆盖 */
    bool CasState(ListenerState expected, ListenerState desired)
    {
        return state_.compare_exchange_strong(expected, desired, std::memory_order_acq_rel, std::memory_order_acquire);
    }

    std::mutex mutex_;
    std::vector<CallbackEntry> callbacks_;                  /* 回调列表 */
    std::atomic<ListenerState> state_{ListenerState::IDLE}; /* 监听生命周期状态机 */

    uint32_t hostId_{0};
    std::thread listenerThread_;

    static constexpr uint32_t EVENT_THREAD_ID = 0;
    static constexpr int32_t WAIT_TIMEOUT_MS = 10;
};

} // namespace hcomm

#endif // ESCHED_LISTENER_H
