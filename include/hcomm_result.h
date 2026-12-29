/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef HCOMM_RESULT_H
#define HCOMM_RESULT_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif // __cplusplus

/**
 * @brief HCOMM functions return value definition
 */
typedef int32_t HcommResult;

/**
 * @brief HCOMM error code definition
 */
typedef enum {
    HCOMM_SUCCESS = 0,       /**< success */
    HCOMM_E_PARA = 1,        /**< parameter error */
    HCOMM_E_PTR = 2,         /**< empty pointer */
    HCOMM_E_MEMORY = 3,      /**< memory error */
    HCOMM_E_INTERNAL = 4,    /**< internal error */
    HCOMM_E_NOT_SUPPORT = 5, /**< not support feature */
    HCOMM_E_NOT_FOUND = 6    /**< not found specific resource */
} HcommResultDef;

/**
 * @brief 将HcommResult错误码转换为对应的字符串描述
 * @param[in] code 需要解析的错误码
 * @return const char* 指向错误码对应字符串描述的指针；未识别的错误码返回"unknown error"
 */
extern const char* HcommGetErrorString(HcommResult code);

#ifdef __cplusplus
}
#endif // __cplusplus
#endif // HCOMM_RESULT_H
