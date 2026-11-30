/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// 异常回调分发边界接口
#ifndef HCOMM_EXCEPTION_EXECUTE_CALLBACK_PUB_H
#define HCOMM_EXCEPTION_EXECUTE_CALLBACK_PUB_H

#include "hcomm/hcomm_exception.h"

namespace hcomm {

/**
 * @brief 分发异常事件给已注册回调（ExceptionCallbackMgr）。
 *        载荷约定：taskId 为 32 位拼合全量，retCode 装原始 CQE errorCode。
 */
void HcommExceptionExecuteCallback(const HcommExceptionInfo& event);

} // namespace hcomm

#endif // HCOMM_EXCEPTION_EXECUTE_CALLBACK_PUB_H
