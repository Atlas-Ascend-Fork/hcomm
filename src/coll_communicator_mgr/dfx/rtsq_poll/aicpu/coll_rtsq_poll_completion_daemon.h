/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef HCOMM_COLL_RTSQ_POLL_COMPLETION_DAEMON_H
#define HCOMM_COLL_RTSQ_POLL_COMPLETION_DAEMON_H

#include "daemon_func.h"
#include "coll_comm_aicpu_mgr.h"

namespace hcomm {

class CollRtsqPollCompletionDaemon : public Hccl::DaemonFunc {
public:
    static CollRtsqPollCompletionDaemon& GetInstance();
    void Call() override;
    Hccl::DaemonFuncType GetFuncType() const override
    {
        // 时间敏感回调返回TIME_SENSITIVE
        return Hccl::DaemonFuncType::DAEMON_FUNC_TYPE_TIME_SENSITIVE;
    }

private:
    CollRtsqPollCompletionDaemon() = default;
    ~CollRtsqPollCompletionDaemon() override = default;
    CollRtsqPollCompletionDaemon(const CollRtsqPollCompletionDaemon&) = delete;
    CollRtsqPollCompletionDaemon& operator=(const CollRtsqPollCompletionDaemon&) = delete;
};

} // namespace hcomm

#endif // HCOMM_COLL_RTSQ_POLL_COMPLETION_DAEMON_H
