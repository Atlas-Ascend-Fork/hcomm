/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef HCOMM_ESCHED_EVENT_PUB_H
#define HCOMM_ESCHED_EVENT_PUB_H

#include <stdint.h>
#include "hccl_types.h"

#ifdef __cplusplus
extern "C" {
#endif // __cplusplus

/* esched 事件子事件约定：host 监听按此区分 */
#define HCOMM_ESCHED_SUB_EVENT_TEARDOWN 0U  /* device 本地监听结束，通知 host 删除活跃设备 */
#define HCOMM_ESCHED_SUB_EVENT_EXCEPTION 1U /* CQE 异常上报 */

/* host 侧监听组号：host CreateGrp 与 device SubmitEventEx 的 event.grp_id 统一取值 */
#define HCOMM_ESCHED_HOST_GROUP_ID 1U

/* esched 事件号 */
#define HCOMM_ESCHED_EVENT_ID 49U

/**
 * @brief esched 事件载荷
 */
typedef struct tagHcommEschedExceptionMsg {
    uint64_t thread;       /* device 侧线程句柄值 */
    uint32_t taskId;       /* CQE taskId */
    uint32_t retCode;      /* 错误码 */
    uint32_t deviceId;     /* 发送方 deviceLogicId */
    uint8_t reserved[108]; /* 预留 */
} HcommEschedExceptionMsg; /* 固定 128B，对齐 esched event msg 上限 */

/* 载荷尺寸契约在定义处编译期强制：esched 事件通道单帧上限 128B，防止字段演进静默越限 */
#ifdef __cplusplus
static_assert(sizeof(HcommEschedExceptionMsg) == 128, "esched event msg must be 128B aligned");
#endif

/*
 * device 侧经 halEschedSubmitEventEx 跨设备投递事件给 EschedEventListener 监听
 * param[in] devId       当前 device local id
 * param[in] subEventId  HCOMM_ESCHED_SUB_EVENT_EXCEPTION / HCOMM_ESCHED_SUB_EVENT_TEARDOWN
 * param[in] msg         事件载荷
 * return HCCL_SUCCESS 成功；HAL 扩展符号缺失或投递失败时返回错误码
 */
HcclResult HcommEschedNotifyHost(uint32_t devId, uint32_t subEventId, const HcommEschedExceptionMsg* msg);

#ifdef __cplusplus
}
#endif // __cplusplus

#endif // HCOMM_ESCHED_EVENT_PUB_H
