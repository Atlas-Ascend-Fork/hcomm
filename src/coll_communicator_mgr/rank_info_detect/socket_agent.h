/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef HCCLV2_SOCKET_AGENT_H
#define HCCLV2_SOCKET_AGENT_H

#include <chrono>

#include "hccl/base.h"
#include "socket.h"
#include "root_handle_v2.h"

namespace Hccl {

class SocketAgent {
public:
    explicit SocketAgent(Socket* socket) : socket_(socket) {}

    HcclResult SendMsg(const void* data, u64 dataLen) const;
    bool RecvMsgLen(u64& revMsgLen) const;
    bool RecvMsgBody(void* msg, u64 revMsgLen) const;
    bool RecvMsg(void* msg, u64& revMsgLen, u64 maxLen = MAX_BUFFER_LEN) const;
    // 读满 dataLen 字节，deadline 为绝对截止时间点。
    bool RecvWithDeadline(void* data, u64 dataLen, const std::chrono::steady_clock::time_point& deadline) const;

private:
    Socket* socket_{nullptr};
};

} // namespace Hccl
#endif // HCCLV2_SOCKET_AGENT_H
