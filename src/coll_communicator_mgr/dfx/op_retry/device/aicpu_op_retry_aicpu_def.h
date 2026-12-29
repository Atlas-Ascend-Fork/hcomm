/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef HCCL_COMM_OP_RETRY_AICPU_DEF_H
#define HCCL_COMM_OP_RETRY_AICPU_DEF_H

#include "op_retry_common_def.h"

namespace hcomm {

// 重执行状态
enum class HcclOpExecFSM {
    HCCL_OP_EXEC_FSM_INIT = 0,
    HCCL_OP_EXEC_FSM_LAUNCH,
    HCCL_OP_EXEC_FSM_WAIT_END,
    HCCL_OP_EXEC_FSM_STOPPING,
    HCCL_OP_EXEC_FSM_STOPPED,
    HCCL_OP_EXEC_FSM_CHANGE_LINK,
    HCCL_OP_EXEC_FSM_WAIT_RETRY,
    HCCL_OP_EXEC_FSM_RETRY,
    HCCL_OP_EXEC_FSM_END,
    HCCL_OP_EXEC_FSM_ERROR,
    HCCL_OP_EXEC_FSM_STOP_LAUNCH,
};

} // namespace hcomm

#endif
