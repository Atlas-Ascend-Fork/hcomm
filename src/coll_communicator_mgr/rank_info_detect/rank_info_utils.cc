/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "rank_info_utils.h"

#include "env_config/env_config_v2.h"
#include "exception_util.h"
#include "host_socket_handle_manager.h"
#include "log.h"
#include "preempt_port_manager_v2.h"

namespace Hccl {
namespace RankInfoUtils {

    u32 DecideListenPort(u32 devPhyId, u32 portOffset)
    {
        auto portRange = EnvConfig::GetInstance().GetHostNicConfig().GetHostSocketPortRange();
        if (portRange.size() > 0) {
            HCCL_INFO("[%s] SocketPortRange is configured.", __func__);
            return HCCL_INVALID_PORT;
        }
        u32 basePort = EnvConfig::GetInstance().GetHostNicConfig().GetIfBasePort();
        if (basePort != HCCL_INVALID_PORT) {
            u32 listenPort = basePort + devPhyId + portOffset;
            CHK_PRT_THROW(
                listenPort >= HCCL_INVALID_PORT,
                HCCL_ERROR(
                    "[%s] listenPort[%u] computed from HCCL_IF_BASE_PORT[%u], devPhyId[%u] and portOffset[%u] "
                    "exceeds the maximum port[%u].",
                    __func__, listenPort, basePort, devPhyId, portOffset, HCCL_INVALID_PORT - 1),
                InvalidParamsException, "listenPort computed from HCCL_IF_BASE_PORT exceeds the maximum port");
            HCCL_INFO("[%s] BasePort is configured, listenPort[%u].", __func__, listenPort);
            return listenPort;
        }
        HCCL_INFO(
            "[%s] No port configuration, using default port range[%u, %u]", __func__, HOST_CONTROL_BASE_PORT,
            HOST_CONTROL_BASE_PORT + HOST_CONTROL_PORT_COUNT);
        return HCCL_INVALID_PORT;
    }

    void PrepareControlPortRange(std::vector<SocketPortRange>& portRange)
    {
        if (portRange.empty()) {
            SocketPortRange defaultRange = {HOST_CONTROL_BASE_PORT, HOST_CONTROL_BASE_PORT + HOST_CONTROL_PORT_COUNT};
            portRange.push_back(defaultRange);
            return;
        }
        std::vector<SocketPortRange> frontHalf;
        std::vector<SocketPortRange> backHalf;
        SplitPortRange(portRange, frontHalf, backHalf);
        portRange = backHalf;
    }

    void ExcludePortFromRange(std::vector<SocketPortRange>& portRange, u32 excludePort)
    {
        if (excludePort == HCCL_INVALID_PORT) {
            return;
        }
        std::vector<SocketPortRange> adjusted;
        for (const auto& range : portRange) {
            if (excludePort < range.min || excludePort > range.max) {
                adjusted.emplace_back(range);
                continue;
            }
            if (excludePort > range.min) {
                adjusted.emplace_back(SocketPortRange{range.min, excludePort - 1});
            }
            if (excludePort < range.max) {
                adjusted.emplace_back(SocketPortRange{excludePort + 1, range.max});
            }
        }
        portRange = std::move(adjusted);
    }

    HcclResult ListenOrPreempt(s32 devLogicId, const std::shared_ptr<Socket>& listenSocket, u32& port, u32 excludePort)
    {
        if (port != HCCL_INVALID_PORT) {
            HCCL_INFO("[%s] socket listen on port[%u]", __func__, port);
            TRY_CATCH_RETURN(listenSocket->Listen(););
            return HCCL_SUCCESS;
        }
        auto portRange = EnvConfig::GetInstance().GetHostNicConfig().GetHostSocketPortRange();
        PrepareControlPortRange(portRange);
        ExcludePortFromRange(portRange, excludePort);
        TRY_CATCH_RETURN(PreemptPortManager::GetInstance(devLogicId).ListenPreempt(listenSocket, portRange, port););
        return HCCL_SUCCESS;
    }

    void ReleaseListenSocketResources(
        s32 devLogicId, u32 devPhyId, const std::shared_ptr<Socket>& listenSocket, const IpAddress& hostIp,
        u32 portOffset)
    {
        if (listenSocket != nullptr) {
            u32 listenPort = HCCL_INVALID_PORT;
            TRY_CATCH_PRINT_ERROR(listenPort = DecideListenPort(devPhyId, portOffset););
            if (listenPort == HCCL_INVALID_PORT) {
                TRY_CATCH_PRINT_ERROR(PreemptPortManager::GetInstance(devLogicId).Release(listenSocket););
            } else {
                TRY_CATCH_PRINT_ERROR(listenSocket->StopListen(););
            }
            TRY_CATCH_PRINT_ERROR(listenSocket->Destroy(););
        }
        TRY_CATCH_PRINT_ERROR(HostSocketHandleManager::GetInstance().Destroy(devPhyId, hostIp););
    }

} // namespace RankInfoUtils
} // namespace Hccl
