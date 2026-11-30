/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "device/thread_poll_callback_mgr.h"

#include "hccl/base.h"
#include "log.h"

namespace hcomm {

ThreadPollCallbackManager& ThreadPollCallbackManager::GetInstance()
{
    static ThreadPollCallbackManager instance;
    return instance;
}

int32_t ThreadPollCallbackManager::Register(ThreadHandle thread, HcommThreadPollCompletionCallback callback)
{
    if (thread == 0 || callback == nullptr) {
        HCCL_ERROR(
            "[ThreadPollCallback] register rejected: thread[0x%llx], callback is null[%d].",
            static_cast<unsigned long long>(thread), static_cast<int32_t>(callback == nullptr));
        return HCCL_E_PARA;
    }
    std::lock_guard<std::mutex> lock(mtx_);
    if (callbacks_.find(thread) != callbacks_.end()) {
        HCCL_ERROR(
            "[ThreadPollCallback] register rejected: thread[0x%llx] already registered.",
            static_cast<unsigned long long>(thread));
        return HCCL_E_INTERNAL;
    }
    callbacks_.emplace(thread, callback);
    pendingPrime_.insert(thread); // 注册后首轮轮询补一次回调，供上层建立 head 域锚点
    HCCL_INFO("[ThreadPollCallback] thread[0x%llx] callback registered.", static_cast<unsigned long long>(thread));
    return HCCL_SUCCESS;
}

int32_t ThreadPollCallbackManager::Unregister(ThreadHandle thread)
{
    std::lock_guard<std::mutex> lock(mtx_);
    pendingPrime_.erase(thread); // 注销后不再补回调，避免把已释放的上层账本当成锚点
    if (callbacks_.erase(thread) != 0) {
        HCCL_INFO(
            "[ThreadPollCallback] thread[0x%llx] callback unregistered; in-flight callback may still be running.",
            static_cast<unsigned long long>(thread));
    }
    return HCCL_SUCCESS;
}

void ThreadPollCallbackManager::Invoke(ThreadHandle thread, uint32_t newHead)
{
    HcommThreadPollCompletionCallback callback = nullptr;
    {
        std::lock_guard<std::mutex> lock(mtx_);
        auto iter = callbacks_.find(thread);
        if (iter == callbacks_.end()) {
            return;
        }
        callback = iter->second;
    }

    callback(thread, newHead);
}

bool ThreadPollCallbackManager::TakePrime(ThreadHandle thread)
{
    std::lock_guard<std::mutex> lock(mtx_);
    return pendingPrime_.erase(thread) != 0;
}

} // namespace hcomm

extern "C" int32_t
HcommThreadRegisterPollCompletionCallback(uint64_t thread, HcommThreadPollCompletionCallback callback)
{
    return hcomm::ThreadPollCallbackManager::GetInstance().Register(thread, callback);
}

extern "C" int32_t HcommThreadUnregisterPollCompletionCallback(uint64_t thread)
{
    return hcomm::ThreadPollCallbackManager::GetInstance().Unregister(thread);
}
