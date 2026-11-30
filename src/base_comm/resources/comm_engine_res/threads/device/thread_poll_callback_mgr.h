/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef HCOMM_THREAD_POLL_CALLBACK_MGR_H
#define HCOMM_THREAD_POLL_CALLBACK_MGR_H

#include <cstdint>
#include <mutex>
#include <unordered_map>
#include <unordered_set>

#include "hcomm_res_defs.h"
#include "hcomm/hcomm_thread_expt.h"

namespace hcomm {

// 线程轮询完成回调管理器（进程级单例）：按线程句柄登记完成回调，
// 由设备侧 RTSQ 轮询路径在检测到新完成时定向通知。
class ThreadPollCallbackManager {
public:
    static ThreadPollCallbackManager& GetInstance();

    // 为指定线程登记完成回调。thread 为 0 或 callback 为空返回 HCCL_E_PARA；
    // 同一 thread 重复登记返回 HCCL_E_INTERNAL，且不覆盖旧回调。
    int32_t Register(ThreadHandle thread, HcommThreadPollCompletionCallback callback);

    // 注销指定线程的回调。幂等，不影响其他线程句柄。注销只保证后续 Invoke 不再发起新调用，
    // 不等待已经开始执行的在途回调结束；调用方须自行保证回调访问的资源在其结束前有效。
    int32_t Unregister(ThreadHandle thread);

    // 若该线程已登记回调，则用展开（解回绕）后的绝对 head 通知它；通知后原有 hcomm 轮询流程继续。
    void Invoke(ThreadHandle thread, uint32_t newHead);

    // 取走该线程"注册后首轮补一次回调"的待办标记，返回 true 表示本次调用抢到了补回调机会。
    // 与 Register/Unregister/Invoke 共用 mtx_，保证同一登记只补一次；未登记或已补过返回 false。
    bool TakePrime(ThreadHandle thread);

private:
    ThreadPollCallbackManager() = default;
    ~ThreadPollCallbackManager() = default;
    ThreadPollCallbackManager(const ThreadPollCallbackManager&) = delete;
    ThreadPollCallbackManager& operator=(const ThreadPollCallbackManager&) = delete;

    // mtx_ 只保护 callbacks_ 的查找与修改；Invoke 在锁内复制回调指针，锁外执行用户回调，
    // 避免用户回调阻塞全局注册、注销和其他线程的通知。
    mutable std::mutex mtx_;
    std::unordered_map<ThreadHandle, HcommThreadPollCompletionCallback> callbacks_;
    // Register 置位、TakePrime 清除：注册后首轮轮询必补一次回调，用于建立上层 head 域锚点。
    std::unordered_set<ThreadHandle> pendingPrime_;
};

} // namespace hcomm

#endif /* HCOMM_THREAD_POLL_CALLBACK_MGR_H */
