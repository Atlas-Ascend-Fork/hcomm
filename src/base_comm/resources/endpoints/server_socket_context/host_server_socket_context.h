/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef HOST_SERVER_SOCKET_CONTEXT_H
#define HOST_SERVER_SOCKET_CONTEXT_H

#include <cstdint>
#include <mutex>
#include "externalinput_pub.h"
#include "server_socket_context.h"

namespace hcomm {

// HOST 侧 Endpoint 使用：devPhyId 经 hrtGetDevice + hrtGetDevicePhyIdByIndex 获取，NicType=HOST_NIC_TYPE
class HostServerSocketContext : public ServerSocketContext {
public:
    HostServerSocketContext(Hccl::ConnectProtoType protoType, const CommAddr& commAddr);
    ~HostServerSocketContext() override; // 析构期内虚表仍指向本类，显式调非虚停止监听实现
    HcclResult ServerSocketListen(const uint32_t port) override;
    HcclResult ServerSocketStopListen(const uint32_t port) override;
    HcclResult ServerSocketGetListenPort(uint32_t* port) override;
    HcclResult GetCommAddr(CommAddr& commAddr) const override
    {
        commAddr = commAddr_;
        return HCCL_SUCCESS;
    }
    HcclResult GetLocType(EndpointLocType& locType) const override
    {
        locType = locType_;
        return HCCL_SUCCESS;
    }
    HcclResult GetProtoType(Hccl::ConnectProtoType& protoType) const override
    {
        protoType = protoType_;
        return HCCL_SUCCESS;
    }

private:
    HcclResult ServerSocketStopListenImpl(const uint32_t port);
    Hccl::ConnectProtoType protoType_;
    EndpointLocType locType_;
    CommAddr commAddr_;
    mutable std::mutex portMutex_;
    uint32_t dynamicPort_{HCCL_INVALID_PORT};
};

} // namespace hcomm

#endif // HOST_SERVER_SOCKET_CONTEXT_H
