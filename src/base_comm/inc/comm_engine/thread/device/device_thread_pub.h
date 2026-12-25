/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Device-side (AICPU) thread interfaces for coll_comm internal use only (C++ linkage, NOT exported).
// They are implemented on the AICPU (device) side; on the host they return HCOMM_E_NOT_SUPPORT.
// Host-side thread interfaces are declared in comm_engine/thread/thread_pub.h.
#ifndef HCOMM_DEVICE_THREAD_PUB_H
#define HCOMM_DEVICE_THREAD_PUB_H

#include <stddef.h>
#include <stdint.h>
#include "hcomm_res_defs.h"
#include "hcomm_res_entity_defs.h"

// AICPU TS Thread状态枚举。taskexception 背景线程检测到 error CQE 时置 THREAD_EXCEPTION，
// 使dpu算法中调用的 HcommThreadSynchronize 能退出 sqHead != sqTail 死循环。单向置位，无复位路径（dpu 无快恢）。
enum class ThreadStatus : uint8_t {
    THREAD_NORMAL = 0,
    THREAD_EXCEPTION = 1,
};

/**
 * @brief Create and init an AICPU thread described by uniqueId; register its ownership and return the handle.
 * @param[in] uniqueId thread unique id string (not required to be null-terminated)
 * @param[in] uniqueIdLen length of uniqueId in bytes
 * @param[out] handle output thread handle
 * @return HcommResult HCOMM_SUCCESS on success, error code otherwise
 */
HcommResult HcommThreadCreateAicpu(const char* uniqueId, size_t uniqueIdLen, ThreadHandle* handle);

/**
 * @brief Refresh the RTSQ runtime snapshot in a preallocated ThreadEntity after restoring an AICPU thread.
 * @param[in] handle raw AICPU thread handle created by HcommThreadCreateAicpu.
 * @param[in,out] entity control-plane preallocated ThreadEntity to update.
 * @return HcommResult HCOMM_SUCCESS on success, error code otherwise.
 */
HcommResult HcommThreadFillEntityRtsq(ThreadHandle handle, HcommThreadEntity* entity);

/**
 * @brief Reset a preallocated ThreadEntity after AICPU thread recovery: clear the old RTSQ ledger, reset the
 *        RTSQ in place, re-fill the entity from hardware, then mark it READY. Supported on 950 series and later only
 *        (not A2/A3); on other platforms nothing is modified and HCOMM_E_NOT_SUPPORT is returned.
 * @param[in] handle fast-recovery ThreadHandle (address of an initialized ThreadEntity to reset).
 * @return HcommResult HCOMM_SUCCESS on success, HCOMM_E_PARA if handle is 0, HCOMM_E_NOT_SUPPORT on non-950
 *         platforms, error code otherwise.
 * @note 在此函数中进行 1、rtsq->reset，2、根据 rtsq 更新 threadEntity，3、重置 threadEntity status。
 */
HcommResult HcommThreadReset(ThreadHandle handle);

/**
 * @brief Set the suspend status in a preallocated ThreadEntity.
 *        Barrier + volatile store make the write visible to asc-comm; usable on both host and device.
 *        Supported on 950 series and later only (not A2/A3); on other platforms nothing is written and
 *        HCOMM_E_NOT_SUPPORT is returned.
 * @param[in] handle fast-recovery ThreadHandle (address of an initialized ThreadEntity to update).
 * @param[in] status target status to set.
 * @return HcommResult HCOMM_SUCCESS on success, HCOMM_E_PARA if handle is 0, HCOMM_E_NOT_SUPPORT on non-950
 *         platforms.
 * @note 在此函数中进行 threadEntity status 状态位的设置。
 */
HcommResult HcommThreadSetNsStatus(ThreadHandle handle, HcommThreadStatus status);

/**
 * @brief Replace a device HcommThreadEntity handle with its underlying Thread handle.
 * @param[in,out] handle must refer to a live HcommThreadEntity on input. The caller must check for zero on output.
 * @return HcommResult HCOMM_SUCCESS on success, error code otherwise
 */
HcommResult HcommThreadUnwrapHandle(ThreadHandle* handle);

/**
 * @brief Query the StreamLite pointer associated with a thread (opaque, for stream/task-queue access).
 * @param[in] handle thread handle
 * @param[out] streamLite output StreamLite pointer (void*)
 * @return HcommResult HCOMM_SUCCESS on success, error code otherwise
 * @note 返回的是线程对象内部的裸指针：随线程销毁（HcommThreadDestroy）而失效。使用期间调用方须保证
 *       该句柄仍注册于 base_comm 注册表（如持有上层 ThreadMgr 读锁遍历、析构走写锁），否则可能悬垂。
 */
HcommResult HcommThreadGetStreamLite(ThreadHandle handle, void** streamLite);

/**
 * @brief Query whether a thread is a GE-exported CPU_TS stub thread (Thread::IsFakeDeviceRes), i.e. it holds no
 *        device stream resources (no StreamLite/pImpl_/Rtsq). Used to split real/stub threads by an explicit flag
 *        instead of probing StreamLite (which is null for non-950 real threads too).
 * @param[in] handle thread handle
 * @param[out] isFake true if it is a stub thread
 * @return HcommResult HCOMM_SUCCESS on success, error code otherwise
 */
HcommResult HcommThreadIsFakeDeviceRes(ThreadHandle handle, bool* isFake);

/**
 * @brief Set the status of an AICPU TS thread. Called by the taskexception background thread (set THREAD_EXCEPTION
 *        when an error CQE is detected, so that HcommThreadSynchronize can break out of its sqHead != sqTail polling
 *        loop). THREAD_EXCEPTION is one-way (no reset path; dpu has no fast recovery).
 *        Idempotent (safe to call repeatedly).
 * @param[in] handle thread handle, must be an AicpuTsThread handle
 * @param[in] status target status to set
 * @return HcommResult HCOMM_SUCCESS on success, error code otherwise.
 *         @note Only supports AicpuTsThread handles; non-AicpuTsThread handles return HCOMM_E_PTR.
 */
HcommResult HcommThreadSetStatus(ThreadHandle handle, ThreadStatus status);

/**
 * @brief Register the rtsq task cache callbacks for a thread (used by the AICPU task cache).
 * @param[in] handle thread handle
 * @return HcommResult HCOMM_SUCCESS on success, error code otherwise
 */
HcommResult HcommThreadRegisterCacheCallback(ThreadHandle handle);

/**
 * @brief Destroy a thread created by HcommThreadCreateAicpu and release its ownership.
 * @param[in] handle thread handle
 * @return HcommResult HCOMM_SUCCESS on success, error code otherwise
 */
HcommResult HcommThreadDestroy(ThreadHandle handle);

/**
 * @brief Callback invoked after a thread created by HcommThreadCreateAicpu is destroyed.
 * @param[in] handle the destroyed thread handle
 */
typedef void (*HcommThreadDestroyCallback)(ThreadHandle handle);

/**
 * @brief Register a process-level callback fired after every HcommThreadDestroy, so upper layers holding a cached
 *        raw handle (e.g. the order-control thread Registry) can drop stale entries and avoid address-reuse
 *        misjudgment. Single slot per process; a later registration overwrites the previous one.
 * @param[in] callback callback to register (nullptr clears it)
 * @return HcommResult HCOMM_SUCCESS on success, error code otherwise
 */
HcommResult HcommThreadRegisterDestroyCallback(HcommThreadDestroyCallback callback);

#endif // HCOMM_DEVICE_THREAD_PUB_H
