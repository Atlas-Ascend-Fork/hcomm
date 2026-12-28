/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "hcomm_exception.h"
#include "task_exception/esched_listener.h"
#include "log.h"

HcommResult HcommExceptionRegisterCallback(HcommExceptionCallback cb, void* userData)
{
    HcclResult ret = hcomm::EschedEventListener::GetInstance().Register(cb, userData);
    if (ret == HCCL_SUCCESS) {
        HCCL_INFO("[%s] register success, cb[%p], userData[%p]", __func__, cb, userData);
    } else if (ret == HCCL_E_NOT_SUPPORT) {
        HCCL_WARNING("[%s] esched not supported, caller should fall back to device side, ret[%d]", __func__, ret);
    } else {
        HCCL_ERROR("[%s] register host exception callback fail, ret[%d]", __func__, ret);
    }
    return static_cast<HcommResult>(ret);
}

HcommResult HcommExceptionUnregisterCallback(HcommExceptionCallback cb)
{
    HcclResult ret = hcomm::EschedEventListener::GetInstance().Unregister(cb);
    if (ret != HCCL_SUCCESS) {
        HCCL_ERROR("[%s] unregister host exception callback fail, ret[%d]", __func__, ret);
    } else {
        HCCL_INFO("[%s] unregister success, cb[%p]", __func__, cb);
    }
    return static_cast<HcommResult>(ret);
}
