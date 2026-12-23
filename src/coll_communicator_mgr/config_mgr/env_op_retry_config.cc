/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "env_op_retry_config.h"

#include "log.h"

namespace hccl {

std::string EnvOpRetryConfig::ParseConfigString(const std::string& value, bool& parseOk)
{
    parseOk = true;
    return value == "EmptyString" ? std::string{} : value;
}

HcclResult EnvOpRetryConfig::Parse()
{
    std::lock_guard<std::mutex> lock(parseMutex_);
    if (parsed_) {
        return HCCL_SUCCESS;
    }

    CHK_RET(retryEnableConfigStr_.Parse());
    HCCL_RUN_INFO(
        "[HCCL_ENV] HCCL_OP_RETRY_ENABLE set by %s to [%s]", retryEnableConfigStr_.GetSource(),
        GetRetryEnableConfigStr().c_str());
    CHK_RET(retryParamsConfigStr_.Parse());
    HCCL_RUN_INFO(
        "[HCCL_ENV] HCCL_OP_RETRY_PARAMS set by %s to [%s]", retryParamsConfigStr_.GetSource(),
        GetRetryParamsConfigStr().c_str());

    hcomm::OpRetryConfig parsedConfig{};
    CHK_RET(hcomm::OpRetryConfigParser::ParseRetryEnableConfigStr(
        GetRetryEnableConfigStr(), parsedConfig, "EnvOpRetryConfig"));
    CHK_RET(hcomm::OpRetryConfigParser::ParseRetryParamsConfigStr(
        GetRetryParamsConfigStr(), parsedConfig, "EnvOpRetryConfig"));

    opRetryConfig_ = parsedConfig;
    parsed_ = true;
    return HCCL_SUCCESS;
}

} // namespace hccl
