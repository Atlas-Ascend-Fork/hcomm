/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef HCOMM_ESCHED_EVENT_DEV_H
#define HCOMM_ESCHED_EVENT_DEV_H

#include <stdint.h>
#include "hccl_types.h"
#include "task_exception/inc/esched_event_pub.h"

#ifdef __cplusplus
extern "C" {
#endif // __cplusplus

/*
 * device 侧经 halEschedSubmitEventEx 跨设备投递事件给 EschedEventListener 监听（device 专属接口）
 * param[in] devId       当前 device local id
 * param[in] subEventId  HCOMM_ESCHED_SUB_EVENT_EXCEPTION / HCOMM_ESCHED_SUB_EVENT_TEARDOWN
 * param[in] msg         事件载荷
 * return HCCL_SUCCESS 成功；HAL 扩展符号缺失或投递失败时返回错误码
 */
HcclResult HcommEschedNotifyHost(uint32_t devId, uint32_t subEventId, HcommEschedExceptionMsg* msg);

#ifdef __cplusplus
}
#endif // __cplusplus

#endif // HCOMM_ESCHED_EVENT_DEV_H
