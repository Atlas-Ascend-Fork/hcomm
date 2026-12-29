/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef HCCL_COMM_OP_RETRY_CONFIG_PARSER_H
#define HCCL_COMM_OP_RETRY_CONFIG_PARSER_H

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "hccl/hccl_diag.h"
#include "hccl/hccl_types.h"
#include "op_retry_common_def.h"

namespace hcomm {
constexpr uint32_t OP_RETRY_ENABLE_LEVEL_0 = 0;
constexpr uint32_t OP_RETRY_ENABLE_LEVEL_1 = 1;
constexpr uint32_t OP_RETRY_ENABLE_LEVEL_2 = 2;
constexpr uint32_t OP_RETRY_ENABLE_LEVEL_NUM = 3;

// 参考A3 externalinput.h
constexpr uint32_t OP_RETRY_MAX_CNT_MIN = 1;
constexpr uint32_t OP_RETRY_MAX_CNT_MAX = 10;
constexpr uint32_t OP_RETRY_HOLD_TIME_MAX = 60000;
constexpr uint32_t OP_RETRY_INTERVAL_MAX = 60000;
constexpr uint32_t OP_RETRY_PARAM_NUM = 3;

struct OpRetryConfig {
    HcclResult UpdateCommRetryDisableCause(const std::string& cause);

    bool commRetryEnable{false};
    char commRetryDisableCause[HCCL_OP_RETRY_DISABLE_CAUSE_LEN]{}; // 与opRetryDisableCause共享常量避免引入hccd依赖
    std::array<bool, OP_RETRY_ENABLE_LEVEL_NUM> perLevelRetryEnables{};
    uint32_t retryMaxCnt{1};
    uint32_t retryIntervalTime{1000};
    uint32_t retryHoldTime{5000};
};

class OpRetryConfigParser {
public:
    static HcclResult
    ParseRetryEnableConfigStr(const std::string& retryEnableConfigStr, OpRetryConfig& config, const std::string& logId);
    static HcclResult
    ParseRetryParamsConfigStr(const std::string& retryParamsConfigStr, OpRetryConfig& config, const std::string& logId);

private:
    static HcclResult SplitRetryEnableConfigStr(
        const std::string& retryEnableConfigStr, std::vector<std::string>& retryEnableConfigSubstrs);
    static HcclResult CollectPerLevelRetryEnables(
        const std::string& retryEnableConfigStr, const std::vector<std::string>& retryEnableConfigSubstrs,
        OpRetryConfig& config);
};
} // namespace hcomm

#endif // HCCL_COMM_OP_RETRY_CONFIG_PARSER_H
