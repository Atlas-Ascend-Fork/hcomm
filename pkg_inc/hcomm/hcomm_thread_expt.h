/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef HCOMM_THREAD_EXPT_H
#define HCOMM_THREAD_EXPT_H

#include <stdint.h>

#include "hcomm_res_defs.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief 线程轮询完成回调原型：线程轮询到新的完成位置时触发。
 * @note   回调运行在RTSQ轮询守护线程上同步执行，须保持短小、不得阻塞、不得调用线程创建/销毁等生命周期接口。
 * @param[in] threadHandle 线程句柄
 * @param[in] curHead 轮询到的当前 RTSQ head
 */
typedef void (*HcommThreadPollCompletionCallback)(ThreadHandle threadHandle, uint32_t curHead);

/**
 * @brief 注销返回后不再有新的 Invoke
 * 进入回调；已通过登记查找、尚未开始执行的在途调用仍可能随后执行。不得在回调内触发线程创建/销毁。
 * @param[in] thread 线程句柄，不能为 0
 * @param[in] callback 回调函数指针，不能为空
 *        注册成功后的首轮轮询会无条件补发一次回调（curHead 为当前 head，用于建立锚点），
 *        此后仅轮询到新的完成位置时触发。
 * @return 0 表示成功；thread 为 0 或 callback 为空返回 HCCL_E_PARA；
 *         该线程已注册过回调返回 HCCL_E_INTERNAL，且不会覆盖旧回调
 */
int32_t HcommThreadRegisterPollCompletionCallback(ThreadHandle thread, HcommThreadPollCompletionCallback callback);

/**
 * @brief 注销线程轮询完成回调。
 *        注销返回后，hcomm 不会再发起新的回调调用；其他线程句柄不受影响。
 *        注销不等待已经开始执行的回调结束；调用方须自行保证回调访问的资源在回调结束前有效。
 * @param[in] thread 线程句柄
 * @return 0 表示成功
 */
int32_t HcommThreadUnregisterPollCompletionCallback(ThreadHandle thread);

#ifdef __cplusplus
}
#endif

#endif /* HCOMM_THREAD_EXPT_H */
