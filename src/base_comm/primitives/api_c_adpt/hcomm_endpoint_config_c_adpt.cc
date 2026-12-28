/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "endpoint_config.h"
#include "hcomm_res.h"
#include "log.h"
#include "orion_adpt_utils.h"

using namespace hcomm;

HcommResult HcommEndpointConfigCreate(HcommEndpointConfig* config)
{
    CHK_PTR_NULL(config);
    NEW_NOTHROW(*config, HcommEndpointConfigData(), return HCCL_E_PTR);
    return HCCL_SUCCESS;
}

HcommResult HcommEndpointConfigDestroy(HcommEndpointConfig config)
{
    CHK_PTR_NULL(config);
    auto* cfg = static_cast<HcommEndpointConfigData*>(config);
    delete cfg;
    return HCCL_SUCCESS;
}

namespace {
HcommResult SetCtrlPlaneAddr(HcommEndpointConfigData* cfg, uint32_t infoLen, const void* info)
{
    if (infoLen < sizeof(CommAddr)) {
        HCCL_ERROR(
            "[EndpointConfig::%s] infoLen[%u] is smaller than sizeof(CommAddr)[%zu].", __func__, infoLen,
            sizeof(CommAddr));
        return HCCL_E_PARA;
    }
    const CommAddr* ctrlPlaneAddr = static_cast<const CommAddr*>(info);
    if (ctrlPlaneAddr->type != COMM_ADDR_TYPE_IP_V4 && ctrlPlaneAddr->type != COMM_ADDR_TYPE_IP_V6) {
        HCCL_ERROR(
            "[EndpointConfig::%s] ctrl plane addr type[%s] must be IPv4 or IPv6.", __func__,
            CommAddrTypeToStr(ctrlPlaneAddr->type));
        return HCCL_E_NOT_SUPPORT;
    }
    cfg->ctrlPlaneAddr = CommAddr{};
    cfg->ctrlPlaneAddr.type = ctrlPlaneAddr->type;
    if (ctrlPlaneAddr->type == COMM_ADDR_TYPE_IP_V4) {
        cfg->ctrlPlaneAddr.addr = ctrlPlaneAddr->addr;
    } else {
        cfg->ctrlPlaneAddr.addr6 = ctrlPlaneAddr->addr6;
    }
    HCCL_INFO("[EndpointConfig::%s] set CTRL_PLANE_IP, type[%s].", __func__, CommAddrTypeToStr(ctrlPlaneAddr->type));
    return HCCL_SUCCESS;
}
} // namespace

HcommResult
HcommEndpointConfigSet(HcommEndpointConfig config, HcommEndpointConfigType type, uint32_t infoLen, const void* info)
{
    CHK_PTR_NULL(config);
    CHK_PTR_NULL(info);
    auto* cfg = static_cast<HcommEndpointConfigData*>(config);
    HcommResult ret = HCCL_SUCCESS;
    switch (type) {
        case HCOMM_ENDPOINT_CONFIG_TYPE_CTRL_PLANE_IP: {
            ret = SetCtrlPlaneAddr(cfg, infoLen, info);
            break;
        }
        default:
            HCCL_ERROR("[EndpointConfig::%s] invalid config type[%d].", __func__, static_cast<int>(type));
            return HCCL_E_PARA;
    }
    return ret;
}
