/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef __AICPU_THREAD_PROCESS_H__
#define __AICPU_THREAD_PROCESS_H__

#include <shared_mutex>
#include <mutex>
#include <unordered_map>
#include "common.h"
#include "comm_engine/aicpu_launch_manager_pub.h"
#include "aicpu_ts_thread.h"
#include "aicpu_daemon_service.h"
#include "comm_engine/thread/dfx/thread_dfx_pub.h"

class AicpuThreadProcess {
public:
    ~AicpuThreadProcess() = default;
    static HcclResult InitThreads(ThreadMgrAicpuParam* param);
    static HcclResult AicpuThreadInit(ThreadMgrAicpuParam* param);
    static HcclResult AicpuThreadDestroy(ThreadMgrAicpuParam* param);
    static HcclResult AicpuThreadSupplementNotify(ThreadMgrAicpuParam* param);
    static const std::vector<std::shared_ptr<hccl::Thread>>& GetThreads();
    static const std::unordered_map<ThreadHandle, hccl::Thread*>& GetHandleThreadMap();
    static std::shared_mutex& GetMutex();

private:
    static HcclResult ResumeThread(
        ThreadMgrAicpuParam* param, std::vector<std::shared_ptr<hccl::Thread>>& outThreads, bool isSupplementNotify);
    static void InitBackGroundThread(int32_t userDevId);
    static void StopBackGroundThread();
    static std::shared_mutex mutex_;
    static std::vector<std::shared_ptr<hccl::Thread>> threads_;
    /* esched 异常上报以线程句柄标识线程：HcommThreadAlloc 返回的句柄值 -> 线程对象的非拥有索引；
     * threads_ 为唯一持有者，本表插入/摘除与其同临界区，指针不跨写锁生命周期使用 */
    static std::unordered_map<ThreadHandle, hccl::Thread*> handleThreadMap_;
    static std::mutex bgThreadMutex_;
    static bool daemonFuncRegistered_;
    static int32_t bgUserDevId_;    /* host上下文设备ID（userDevId），teardown载荷与esched兜底用 */
    static uint32_t bgEschedDevId_; /* 驱动路由 esched 事件的时候用的 device id */
    static bool bgEschedAttached_; /* init 时 attach 真正成功才置 true，stop 据此决定是否 detach（1:1 对称） */
    static Hccl::CommandToBackGroud commandToBackGroud_;
    static std::function<HcclResult(u32, u32, const Hccl::TaskParam&, u64)> defaultDfxCallback_;
};
#endif // __AICPU_THREAD_PROCESS_H__
