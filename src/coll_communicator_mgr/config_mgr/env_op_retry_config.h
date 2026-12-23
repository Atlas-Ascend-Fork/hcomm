/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ENV_OP_RETRY_CONFIG_H
#define ENV_OP_RETRY_CONFIG_H

#include <mutex>
#include <string>

#include "config/base_config_pub.h"
#include "op_retry_config_parser.h"

namespace hccl {

// A5算子重执行环境变量，缓存原始字符串及解析结果
class EnvOpRetryConfig {
public:
    HcclResult Parse();
    const std::string& GetRetryEnableConfigStr() const { return retryEnableConfigStr_.Get(); }
    const std::string& GetRetryParamsConfigStr() const { return retryParamsConfigStr_.Get(); }
    const hcomm::OpRetryConfig& GetOpRetryConfig() const { return opRetryConfig_; }

private:
    static std::string ParseConfigString(const std::string& value, bool& parseOk);

    hcomm::EnvField<std::string> retryEnableConfigStr_{"HCCL_OP_RETRY_ENABLE", "", ParseConfigString};
    hcomm::EnvField<std::string> retryParamsConfigStr_{"HCCL_OP_RETRY_PARAMS", "", ParseConfigString};
    hcomm::OpRetryConfig opRetryConfig_{};
    std::mutex parseMutex_;
    bool parsed_{false};
};

} // namespace hccl

#endif // ENV_OP_RETRY_CONFIG_H
