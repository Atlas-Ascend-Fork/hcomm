/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aicpu_background_threads.h"

#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

#include "sim_log.h"

namespace sim {

namespace {

    struct BackgroundThread {
        std::thread worker;
        void (*stopFunc)(void*) = nullptr;
        void* stopArg = nullptr;
        std::mutex mutex;
        std::condition_variable exitedCv;
        bool exited = false;
    };

    std::mutex g_backgroundThreadsMutex;
    std::vector<std::shared_ptr<BackgroundThread>> g_backgroundThreads;

} // namespace

void RegisterAicpuBackgroundThread(void (*runFunc)(void*), void* runArg, void (*stopFunc)(void*), void* stopArg)
{
    if (runFunc == nullptr) {
        HCCL_VM_WARN("[device] background thread spawn skipped: runFunc is null.");
        return;
    }
    auto record = std::make_shared<BackgroundThread>();
    record->stopFunc = stopFunc;
    record->stopArg = stopArg;
    // 线程函数持有 record 的 shared_ptr（record 拥有 worker，构成引用环）：正常退出后
    // lambda 随线程结束销毁、环解除；超时 detach 兜底时记录存活到进程退出，_exit 统一回收。
    record->worker = std::thread([record, runFunc, runArg]() {
        runFunc(runArg);
        {
            std::lock_guard<std::mutex> lock(record->mutex);
            record->exited = true;
        }
        record->exitedCv.notify_all();
    });
    {
        std::lock_guard<std::mutex> lock(g_backgroundThreadsMutex);
        g_backgroundThreads.push_back(std::move(record));
    }
    HCCL_VM_INFO("[device] background thread spawned, runFunc={}.", reinterpret_cast<void*>(runFunc));
}

void StopAicpuBackgroundThreads()
{
    std::vector<std::shared_ptr<BackgroundThread>> records;
    {
        std::lock_guard<std::mutex> lock(g_backgroundThreadsMutex);
        records.swap(g_backgroundThreads);
    }
    if (records.empty()) {
        return;
    }
    // 先全部置停（ServiceStop 写 Stop 标志），再逐线程限时等待，避免串行信号浪费等待窗口。
    for (const auto& record : records) {
        if (record->stopFunc != nullptr) {
            record->stopFunc(record->stopArg);
        }
    }
    // host SubProcessManager::DestroyProcess 默认 3000ms 后 SIGKILL；此处总上限 2000ms，
    // 给后续 SO/shm/存储会话清理留余量。健康 ServiceRun 每 10ms 检查一次 Stop，毫秒级退出。
    constexpr int64_t STOP_WAIT_MS = 2000;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(STOP_WAIT_MS);
    for (const auto& record : records) {
        bool exited = false;
        {
            std::unique_lock<std::mutex> lock(record->mutex);
            exited = record->exitedCv.wait_until(lock, deadline, [&record]() {
                return record->exited;
            });
        }
        if (exited) {
            record->worker.join();
            HCCL_VM_INFO("[device] background thread stopped gracefully.");
        } else {
            HCCL_VM_WARN(
                "[device] background thread did not exit within {} ms after stop signal; detaching (process exiting).",
                STOP_WAIT_MS);
            record->worker.detach();
        }
    }
}

} // namespace sim
