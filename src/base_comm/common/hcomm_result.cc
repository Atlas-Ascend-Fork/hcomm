/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "hcomm_result.h"

/*
 * HcommResult 错误码定义见 HcommResultDef（hcomm_result.h，0~6）；
 * 表外错误码统一返回 "unknown error"。
 */
const char* HcommGetErrorString(HcommResult code)
{
    switch (code) {
        case HCOMM_SUCCESS: // 0
            return "no error";
        case HCOMM_E_PARA: // 1
            return "parameter error";
        case HCOMM_E_PTR: // 2
            return "empty pointer";
        case HCOMM_E_MEMORY: // 3
            return "memory error";
        case HCOMM_E_INTERNAL: // 4
            return "internal error";
        case HCOMM_E_NOT_SUPPORT: // 5
            return "not support feature";
        case HCOMM_E_NOT_FOUND: // 6
            return "not found specific resource";
        default:
            return "unknown error";
    }
}
