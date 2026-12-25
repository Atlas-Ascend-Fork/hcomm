/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef HCCL_RANK_INFO_UTILS_H
#define HCCL_RANK_INFO_UTILS_H

#include <memory>
#include <vector>

#include "env_func.h"
#include "ip_address.h"
#include "socket.h"
#include "types.h"

namespace Hccl {

constexpr u32 HOST_DATA_BASE_PORT = 60000;
constexpr u32 HOST_CONTROL_BASE_PORT = 60016; // 控制面起始port，当前专用于拓扑探测使用
constexpr u32 HOST_CONTROL_PORT_COUNT
    = 15; // 拓扑探测使用的端口范围在[60016, 60016 + 15]闭区间，共 HOST_CONTROL_PORT_COUNT + 1 个端口
constexpr u32 HOST_CONTROL_PORT_OFFSET = HOST_CONTROL_BASE_PORT - HOST_DATA_BASE_PORT;

namespace RankInfoUtils {

    u32 DecideListenPort(u32 devPhyId, u32 portOffset);

    // portRange无配置时给默认区间，有配置时取后半段
    void PrepareControlPortRange(std::vector<SocketPortRange>& portRange);

    // 从portRange中剔除excludePort
    void ExcludePortFromRange(std::vector<SocketPortRange>& portRange, u32 excludePort);

    // 固定端口直接Listen，否则走端口抢占
    HcclResult ListenOrPreempt(
        s32 devLogicId, const std::shared_ptr<Socket>& listenSocket, u32& port, u32 excludePort = HCCL_INVALID_PORT);

    // 销毁Socket并归还监听端口与socket handle
    void ReleaseListenSocketResources(
        s32 devLogicId, u32 devPhyId, const std::shared_ptr<Socket>& listenSocket, const IpAddress& hostIp,
        u32 portOffset);

} // namespace RankInfoUtils
} // namespace Hccl

#endif // HCCL_RANK_INFO_UTILS_H
