/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "common/cast_utils_pub.h"
#include "aicpu_ts_sync_data_c_adpt.h"

#include <chrono>
#include <thread>
#include <atomic>
#include <cstring>

#include "log.h"
#include "thread.h"
#include "device/thread_entity_utils.h"
#include "aicpu_ts_thread.h"

constexpr size_t MSG_TAG_SIZE_BYTE = 256;
constexpr uint32_t TIMEOUT_SIZE_BYTE = 4;      // timeout字段长度为4字节，表示超时时间，单位为秒
constexpr uint32_t CTRL_HDR_DATA_SIZE_LEN = 8; // size_t 在不同平台上长度不同，取最大值

// 空闲轮询退避：前 100 次 1us，之后 10/100/1000us 分级，封顶 1ms
constexpr uint32_t POLL_BACKOFF_FAST_RETRIES = 100;
constexpr uint32_t POLL_BACKOFF_MID_RETRIES = 1000;
constexpr uint32_t POLL_BACKOFF_SLOW_RETRIES = 10000;
constexpr uint32_t POLL_BACKOFF_FAST_US = 1;
constexpr uint32_t POLL_BACKOFF_MID_US = 10;
constexpr uint32_t POLL_BACKOFF_SLOW_US = 100;
constexpr uint32_t POLL_BACKOFF_MAX_US = 1000;

// Msg 数据格式如下（单位：字节）：
// +----------+--------------+-----------+-------------+---------------+-----------------+
// | flag [1] | msgTag [256] | msgId [4] | timeout [4] | data size [8] | data [sizeByte] |
// +----------+--------------+-----------+-------------+---------------+-----------------+
// ^
// handle

static HcclResult WaitFlagReady(uint8_t* srcFlagPtr, uint8_t* srcTimeoutPtr)
{
    HCCL_INFO("[%s] Polling flag START.", __func__);
    const auto timeStart = std::chrono::steady_clock::now();
    uint32_t timeoutVal = 0;
    errno_t ret = memcpy_s(&timeoutVal, sizeof(timeoutVal), srcTimeoutPtr, sizeof(timeoutVal));
    CHK_PRT_RET(ret != EOK, HCCL_ERROR("[%s][memcpy_s] Read timeout ERROR[%d].", __func__, ret), HCCL_E_INTERNAL);
    HCCL_INFO("[%s] Using timeout = %u seconds.", __func__, timeoutVal);
    auto timeoutSec = std::chrono::seconds(timeoutVal);
    uint8_t flagReadValue{0};
    uint32_t idlePollCount = 0;
    while (true) {
        ret = memcpy_s(&flagReadValue, sizeof(flagReadValue), srcFlagPtr, sizeof(flagReadValue));
        CHK_PRT_RET(ret != EOK, HCCL_ERROR("[%s][memcpy_s] Polling flag ERROR[%d].", __func__, ret), HCCL_E_INTERNAL);
        if (flagReadValue == 1) {
            break;
        }
        if (flagReadValue == 2) { /* 2: DPU2NPU_FLAG_ABORT */
            HCCL_ERROR(
                "[%s] Polling flag got ABORT value[%u], peer exited abnormally, exit waiting", __func__, flagReadValue);
            return HCCL_E_INTERNAL;
        }
        const auto elapsed
            = std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now() - timeStart);
        if (timeoutVal != 0 && elapsed > timeoutSec) {
            HCCL_ERROR("[%s] Polling flag TIMEOUT, timeout[%u]s.", __func__, timeoutVal);
            return HCCL_E_TIMEOUT;
        }
        uint32_t sleepUs = POLL_BACKOFF_FAST_US;
        if (idlePollCount >= POLL_BACKOFF_FAST_RETRIES) {
            sleepUs = POLL_BACKOFF_MID_US;
        }
        if (idlePollCount >= POLL_BACKOFF_MID_RETRIES) {
            sleepUs = POLL_BACKOFF_SLOW_US;
        }
        if (idlePollCount >= POLL_BACKOFF_SLOW_RETRIES) {
            sleepUs = POLL_BACKOFF_MAX_US;
        }
        ++idlePollCount;
        std::this_thread::sleep_for(std::chrono::microseconds(sleepUs));
    }
    HCCL_INFO("[%s] Polling flag SUCCESS.", __func__);
    return HCCL_SUCCESS;
}

#ifdef __cplusplus
extern "C" {
#endif // __cplusplus

int32_t HcommSendRequest(MsgHandle handle, const char* msgTag, const void* src, size_t sizeByte, uint32_t* msgId)
{
    uint8_t* const dstOnDevShmem = ReinterpretAs<uint8_t*>(handle);
    CHK_PTR_NULL(dstOnDevShmem);
    CHK_PTR_NULL(msgTag);
    CHK_PTR_NULL(src);
    CHK_PTR_NULL(msgId);

    const size_t msgTagLen = strnlen(msgTag, MSG_TAG_SIZE_BYTE);
    CHK_PRT_RET(
        msgTagLen >= MSG_TAG_SIZE_BYTE,
        HCCL_ERROR(
            "[%s] msgTag length[%zu] exceeds limit[%zu], msgTag must be a C string shorter than the limit.", __func__,
            msgTagLen, MSG_TAG_SIZE_BYTE),
        HCCL_E_PARA);

    HCCL_INFO(
        "[%s] START. msgHandle[0x%llx], msgTagLen[%zu], src[0x%llx], sizeByte[%zu].", __func__, handle, msgTagLen, src,
        sizeByte);

    static std::atomic<uint32_t> s_msgId{0};
    *msgId = s_msgId.fetch_add(1, std::memory_order_relaxed); // msgId 达 UINT32_MAX 后回绕到 0，仅保证唯一性

    const uint8_t flagWriteValue{1};
    uint8_t* const dstFlagPtr = dstOnDevShmem;
    uint8_t* const dstMsgTagPtr = dstFlagPtr + sizeof(flagWriteValue);
    uint8_t* const dstMsgIdPtr = dstMsgTagPtr + MSG_TAG_SIZE_BYTE;
    uint8_t* const dstDataPtr = dstMsgIdPtr + sizeof(*msgId) + TIMEOUT_SIZE_BYTE;
    errno_t ret = EOK;

    ret = memcpy_s(dstDataPtr, sizeof(sizeByte), &sizeByte, sizeof(sizeByte));
    CHK_PRT_RET(ret != EOK, HCCL_ERROR("[%s][memcpy_s] Writing data ERROR[%d].", __func__, ret), HCCL_E_INTERNAL);
    ret = memcpy_s(dstDataPtr + CTRL_HDR_DATA_SIZE_LEN, sizeByte, src, sizeByte);
    CHK_PRT_RET(ret != EOK, HCCL_ERROR("[%s][memcpy_s] Writing data ERROR[%d].", __func__, ret), HCCL_E_INTERNAL);

    ret = memcpy_s(dstMsgIdPtr, sizeof(*msgId), msgId, sizeof(*msgId));
    CHK_PRT_RET(ret != EOK, HCCL_ERROR("[%s][memcpy_s] Writing msgId ERROR[%d].", __func__, ret), HCCL_E_INTERNAL);

    ret = memcpy_s(dstMsgTagPtr, MSG_TAG_SIZE_BYTE, msgTag, msgTagLen + 1);
    CHK_PRT_RET(ret != EOK, HCCL_ERROR("[%s][memcpy_s] Writing msgTag ERROR[%d].", __func__, ret), HCCL_E_INTERNAL);

#if defined(__aarch64__) || defined(__arm__)
    asm volatile("dmb sy" ::: "memory"); // 确保之前的内存写入对其他线程可见
#else
    asm volatile("" ::: "memory"); // 非 ARM 架构(x86)仅用编译屏障防止重排
#endif

    ret = memcpy_s(dstFlagPtr, sizeof(flagWriteValue), &flagWriteValue, sizeof(flagWriteValue));
    CHK_PRT_RET(ret != EOK, HCCL_ERROR("[%s][memcpy_s] Setting flag ERROR[%d].", __func__, ret), HCCL_E_INTERNAL);

    HCCL_INFO("[%s] SUCCESS. msgId[%u], sizeByte[%zu].", __func__, *msgId, sizeByte);
    return HCCL_SUCCESS;
}

int32_t HcommWaitResponse(MsgHandle handle, void* dst, size_t sizeByte, uint32_t* msgId)
{
    uint8_t* const srcOnDevShmem = ReinterpretAs<uint8_t*>(handle);
    CHK_PTR_NULL(srcOnDevShmem);
    if (sizeByte > 0) {
        CHK_PTR_NULL(dst);
    }
    CHK_PTR_NULL(msgId);

    HCCL_INFO("[%s] START. msgHandle[0x%llx], dst[0x%llx], sizeByte[%zu].", __func__, handle, dst, sizeByte);

    constexpr size_t sizeByteMsgId = sizeof(uint32_t);
    uint8_t flagReadValue{0};
    uint8_t* const srcFlagPtr = srcOnDevShmem;
    uint8_t* const srcMsgIdPtr = srcFlagPtr + sizeof(flagReadValue) + MSG_TAG_SIZE_BYTE;
    uint8_t* const srcTimeoutPtr = srcMsgIdPtr + sizeByteMsgId;
    uint8_t* const srcDataPtr = srcTimeoutPtr + TIMEOUT_SIZE_BYTE;
    errno_t ret = EOK;

    CHK_RET(WaitFlagReady(srcFlagPtr, srcTimeoutPtr));

    if (sizeByte > 0) {
        ret = memcpy_s(dst, sizeByte, srcDataPtr, sizeByte);
        CHK_PRT_RET(ret != EOK, HCCL_ERROR("[%s][memcpy_s] Reading data ERROR[%d]", __func__, ret), HCCL_E_INTERNAL);
    }

    ret = memcpy_s(msgId, sizeByteMsgId, srcMsgIdPtr, sizeByteMsgId);
    CHK_PRT_RET(ret != EOK, HCCL_ERROR("[%s][memcpy_s] Reading msgId ERROR[%d].", __func__, ret), HCCL_E_INTERNAL);

    ret = memset_s(srcFlagPtr, sizeof(flagReadValue), 0, sizeof(flagReadValue));
    CHK_PRT_RET(ret != EOK, HCCL_ERROR("[%s][memset_s] Resetting flag ERROR[%d]", __func__, ret), HCCL_E_INTERNAL);

    HCCL_INFO("[%s] SUCCESS. msgId[%u], sizeByte[%zu].", __func__, *msgId, sizeByte);
    return HCCL_SUCCESS;
}

int32_t HcommThreadSynchronize(ThreadHandle thread)
{
    CHK_PTR_NULL(ReinterpretAs<void*>(thread));
    thread = *ReinterpretAs<ThreadHandle*>(thread + hccl::COMPAT_THREAD_OFFSET);
    hccl::Thread* threadPtr = ReinterpretAs<hccl::Thread*>(thread);

    HCCL_INFO("[%s] START. thread[0x%llx].", __func__, thread);

    if (threadPtr->EqualToOrGreaterThan950()) {
        HCCL_INFO("[%s] Running on A5.", __func__);
        hccl::AicpuTsThread* aicpuTsThreadPtr = dynamic_cast<hccl::AicpuTsThread*>(threadPtr);
        CHK_PTR_NULL(aicpuTsThreadPtr);
        uint32_t sqHead{0};
        uint32_t sqTail{0};
        HCCL_INFO("[%s] Start waiting for RTSQ's head == tail.", __func__);
        do {
            if (aicpuTsThreadPtr->IsExceptionState()) {
                HCCL_ERROR("[%s] thread is in exception state, exit sync loop.", __func__);
                return HCCL_E_INTERNAL;
            }
            CHK_RET(aicpuTsThreadPtr->GetSqHeadAndTail(sqHead, sqTail));
        } while (sqHead != sqTail);
        HCCL_INFO("[%s] SUCCESS. RTSQ's head == tail.", __func__);
        return HCCL_SUCCESS;
    }

    HCCL_INFO("[%s] NOT Running on A5. No implementation, return SUCCESS.", __func__);
    return HCCL_SUCCESS;
}
#ifdef __cplusplus
}
#endif // __cplusplus
