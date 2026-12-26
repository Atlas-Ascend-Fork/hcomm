/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aicpu_daemon_service.h"
#include <algorithm>
#include <chrono>
#include "log.h"

namespace Hccl {

constexpr u32 TEN_MILLISECOND_OF_USLEEP = 10000;
std::mutex AicpuDaemonService::mutexForFuncs_;

AicpuDaemonService& AicpuDaemonService::GetInstance()
{
    static AicpuDaemonService daemonService;
    return daemonService;
}

void AicpuDaemonService::ServiceRun(void* info)
{
    HCCL_RUN_INFO("Start background thread");
    auto commandToBackGroud = static_cast<CommandToBackGroud*>(info);
    while (true) {
        if (*commandToBackGroud == CommandToBackGroud::Stop) {
            HCCL_RUN_INFO("Background thread returned");
            break;
        }

        const auto now = std::chrono::steady_clock::now();
        const bool fullRound = (now - lastFullRoundTime_ >= std::chrono::microseconds(TEN_MILLISECOND_OF_USLEEP));

        std::unique_lock<std::mutex> lock(mutexForFuncs_);
        for (auto& func : daemonFuncs) {
            // 距上次全量执行不足10ms,仅执行DAEMON_FUNC_TYPE_TIME_SENSITIVE任务
            if (!fullRound && func->GetFuncType() != DaemonFuncType::DAEMON_FUNC_TYPE_TIME_SENSITIVE) {
                continue;
            }
            func->Call();
            if (needBreak) {
                break;
            }
        }
        lock.unlock();
        if (needBreak) {
            HCCL_RUN_INFO("Background thread needBreak");
            break;
        }
        if (fullRound) {
            lastFullRoundTime_ = now;
        }

        auto waitDuration = lastFullRoundTime_ + std::chrono::microseconds(TEN_MILLISECOND_OF_USLEEP)
                            - std::chrono::steady_clock::now();
        if (waitDuration < std::chrono::steady_clock::duration::zero()) {
            waitDuration = std::chrono::steady_clock::duration::zero();
        }

        std::unique_lock<std::mutex> wakeLock(wakeMutex_);
        wakeCv_.wait_for(wakeLock, waitDuration, [this]() {
            return wakePending_;
        });
        wakePending_ = false;
    }
    HCCL_RUN_INFO("Exit background thread");
}

void AicpuDaemonService::Wake()
{
    {
        std::lock_guard<std::mutex> lock(wakeMutex_);
        if (wakePending_) {
            return;
        }
        wakePending_ = true;
    }
    wakeCv_.notify_one();
}

void AicpuDaemonService::ServiceStop(void* info) const
{
    auto commandToBackGroud = static_cast<CommandToBackGroud*>(info);
    *commandToBackGroud = CommandToBackGroud::Stop;
    HCCL_INFO("Stop background thread");
}

void AicpuDaemonService::Register(DaemonFunc* daemonFunc)
{
    if (daemonFunc == nullptr) {
        HCCL_ERROR("[AicpuDaemonService][Register] daemonFunc is nullptr");
        return;
    }
    std::unique_lock<std::mutex> lock(mutexForFuncs_);
    if (std::find(daemonFuncs.begin(), daemonFuncs.end(), daemonFunc) != daemonFuncs.end()) {
        HCCL_INFO("Background thread daemonFunc already registered, daemonFunc[%p]", daemonFunc);
        return;
    }
    daemonFuncs.push_back(daemonFunc);
    HCCL_INFO("Background thread register daemonFunc, daemonFunc[%p]", daemonFunc);
}

void AicpuDaemonService::Unregister(DaemonFunc* daemonFunc)
{
    if (daemonFunc == nullptr) {
        HCCL_ERROR("[AicpuDaemonService][Unregister] daemonFunc is nullptr");
        return;
    }
    std::unique_lock<std::mutex> lock(mutexForFuncs_);
    auto it = std::remove(daemonFuncs.begin(), daemonFuncs.end(), daemonFunc);
    if (it != daemonFuncs.end()) {
        daemonFuncs.erase(it, daemonFuncs.end());
        HCCL_INFO("Background thread unregister daemonFunc, daemonFunc[%p]", daemonFunc);
    }
}

void AicpuDaemonService::Break()
{
    needBreak = true;
    HCCL_INFO("Background thread received break");
}

} // namespace Hccl
