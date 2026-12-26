/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef HCCL_DAEMON_FUNC_H
#define HCCL_DAEMON_FUNC_H

#include <cstdint>

namespace Hccl {

enum class DaemonFuncType : uint8_t {
    DAEMON_FUNC_TYPE_DEFAULT = 0,        // 常规任务: 按10ms全量节奏执行
    DAEMON_FUNC_TYPE_TIME_SENSITIVE = 1, // 时间敏感类
};

class DaemonFunc {
public:
    virtual ~DaemonFunc() = default;
    virtual void Call() = 0;

    virtual DaemonFuncType GetFuncType() const { return DaemonFuncType::DAEMON_FUNC_TYPE_DEFAULT; }
};
} // namespace Hccl
#endif // HCCL_DAEMON_FUNC_H
