/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SERVER_SOCKET_CONTEXT_H
#define SERVER_SOCKET_CONTEXT_H

#include <cstdint>
#include "port.h"
#include "hcomm_res_defs.h"

namespace hcomm {

/**
 * @note 职责：封装 ServerSocketListen/ServerSocketStopListen/ServerSocketGetListenPort 的纯虚接口，
 *       以及控制面地址/locType/protoType 查询接口（基类默认返回 NOT_SUPPORT）。
 *       需要按地址监听的子类（Host/Device）自行持有 commAddr/locType/protoType，
 *       构造时赋值、构造后只读，方法内经 CommAddrToIpAddress 转换为 IpAddress 使用。
 */
class ServerSocketContext {
public:
    virtual ~ServerSocketContext() = default;

    virtual HcclResult ServerSocketListen(uint32_t port) = 0;
    virtual HcclResult ServerSocketStopListen([[maybe_unused]] uint32_t port) { return HCCL_E_NOT_SUPPORT; }
    virtual HcclResult ServerSocketGetListenPort([[maybe_unused]] uint32_t* port) { return HCCL_E_NOT_SUPPORT; }

    virtual HcclResult GetCommAddr([[maybe_unused]] CommAddr& commAddr) const { return HCCL_E_NOT_SUPPORT; }
    virtual HcclResult GetLocType([[maybe_unused]] EndpointLocType& locType) const { return HCCL_E_NOT_SUPPORT; }
    virtual HcclResult GetProtoType([[maybe_unused]] Hccl::ConnectProtoType& protoType) const
    {
        return HCCL_E_NOT_SUPPORT;
    }
};

} // namespace hcomm

#endif // SERVER_SOCKET_CONTEXT_H
