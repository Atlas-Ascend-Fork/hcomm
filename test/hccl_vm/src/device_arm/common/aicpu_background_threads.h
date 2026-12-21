/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AICPU_BACKGROUND_THREADS_H
#define AICPU_BACKGROUND_THREADS_H

namespace sim {

/// 登记并拉起 AICPU 背景守护线程（level2 StartMC2MaintenanceThread / AicpuCreateCtrlThread
/// 桩调用）。保留线程句柄与 stop 回调（f2/p2，即 AicpuDaemonService::ServiceStop），
/// 替代旧 detach 硬杀。实现编入 bin/device 并经 --export-dynamic 供代理库解析
/// （与 BarrierRealWait 同模式：状态 owner 唯一，代理库只引用不实例化第二份）。
void RegisterAicpuBackgroundThread(void (*runFunc)(void*), void* runArg, void (*stopFunc)(void*), void* stopArg);

/// SHUTDOWN 收尾：先调各线程 stop 回调（ServiceStop 置 Stop 标志，ServiceRun 每轮循环
/// 顶部检查），再限时等待并 join；到期未退出的线程告警后 detach 兜底（进程即将退出，
/// 行为回退旧基线）。必须在 kernel SO 清理与 shm 映射释放之前调用——守护线程会调进
/// kernel SO 并读写 shm 映射。幂等：登记表取空后二次调用直接返回。
void StopAicpuBackgroundThreads();

} // namespace sim

#endif // AICPU_BACKGROUND_THREADS_H
