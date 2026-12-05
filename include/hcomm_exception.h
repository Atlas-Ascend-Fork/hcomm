/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef HCOMM_EXCEPTION_H
#define HCOMM_EXCEPTION_H

#include <stdint.h>
#include "hcomm_res_defs.h"
#include "securec.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief 异常扩展信息来源枚举
 */
typedef enum tagHcommExceptionExpandType {
    HCOMM_EXCEPTION_INVALID = -1,
    HCOMM_EXCEPTION_STARS,
    HCOMM_EXCEPTION_ROCE,
    HCOMM_EXCEPTION_URMA,
} HcommExceptionExpandType;

/**
 * @brief STARS异常详情信息
 *        当异常类型为HCOMM_EXCEPTION_STARS时使用
 */
typedef struct tagStarsExDetailInfo {
    uint32_t starsErrcode;
    uint8_t sqeType;
    uint8_t statusMerged;
    uint8_t rsvd[122]; // 结构体对齐128
} StarsExDetailInfo;

/**
 * @brief 异常扩展信息
 */
typedef struct tagHcommExceptionExpandInfo {
    HcommExceptionExpandType type;
    union {
        StarsExDetailInfo starsInfo;
    } detail;
} HcommExceptionExpandInfo;

static const uint32_t HCOMM_EXCEPTION_MAGIC_WORD = 0x0f0f0f4fU;
/** ABI v1：初始版本 */
/** ABI v2：相对 v1 新增 deviceId 字段 */
static const uint32_t HCOMM_EXCEPTION_VERSION = 2U;

/**
 * @brief 异常信息结构体
 * @note 结构体末尾扩展需要自增版本号，并补充兼容处理逻辑
 */
typedef struct tagHcommExceptionInfo {
    CommAbiHeader header;                ///< ABI头部，包含版本等信息
    uint64_t thread;                     ///< 线程
    uint64_t channel;                    ///< 预留通道字段
    uint32_t taskId;                     ///< 出错任务ID
    uint32_t retCode;                    ///< 错误码
    uint32_t deviceId;                   ///< 设备ID
    uint8_t rsvd[36];                    ///< 预留
    HcommExceptionExpandInfo expandInfo; ///< 设备侧错误详情
} HcommExceptionInfo;

/**
 * @brief 初始化HcommExceptionInfo结构体
 *
 * @param[inout] exceptionInfo 待初始化的异常信息结构体指针
 * @return HcommResult 执行结果状态码
 */
static inline HcommResult HcommExceptionInfoInit(HcommExceptionInfo* exceptionInfo)
{
    const HcommResult hcommEPointer = (HcommResult)2; // 对齐HCCL_E_PTR
    if (exceptionInfo == NULL) {
        return hcommEPointer;
    }
    (void)memset_s(exceptionInfo, sizeof(HcommExceptionInfo), 0, sizeof(HcommExceptionInfo));
    exceptionInfo->header.version = HCOMM_EXCEPTION_VERSION;
    exceptionInfo->header.magicWord = HCOMM_EXCEPTION_MAGIC_WORD;
    exceptionInfo->header.size = sizeof(HcommExceptionInfo);
    exceptionInfo->expandInfo.type = HCOMM_EXCEPTION_INVALID;
    return 0;
}

/**
 * @brief 异常回调函数原型
 * @param[in] exceptionInfo 异常信息
 * @param[in] userData 用户自定义数据指针
 */
typedef void (*HcommExceptionCallback)(const HcommExceptionInfo* exceptionInfo, void* userData);

/**
 * @brief 注册异常回调
 * @param[in] cb 回调函数指针
 * @param[in] userData 用户自定义数据指针，回调时透传
 * @return 0表示成功，非0表示失败；
 */
HcommResult HcommExceptionRegisterCallback(HcommExceptionCallback cb, void* userData);

/**
 * @brief 注销异常回调
 * @param[in] cb 需要注销的回调函数指针
 * @return 0表示成功，非0表示失败；
 */
HcommResult HcommExceptionUnregisterCallback(HcommExceptionCallback cb);

#ifdef __cplusplus
}
#endif

#endif
