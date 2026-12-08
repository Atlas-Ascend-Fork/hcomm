/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "env_aicpu_task_cache_config.h"

#include <algorithm>
#include <cctype>

#include "log.h"

namespace hccl {

HcclResult EnvAicpuTaskCacheConfig::Parse()
{
    std::lock_guard<std::mutex> lock(parseMutex_);
    if (parsed_) {
        return HCCL_SUCCESS;
    }
    HcclResult ret = aicpuTaskCacheEnable_.Parse();
    if (ret != HCCL_SUCCESS) {
        HCCL_ERROR("[HCCL_ENV] HCCL_AICPU_TASK_CACHE_ENABLE parse failed, ret[%d].", ret);
        return ret;
    }
    const int32_t value = GetAicpuTaskCacheEnable();
    if (value == AICPU_TASK_CACHE_UNSET) {
        HCCL_RUN_INFO("[HCCL_ENV] HCCL_AICPU_TASK_CACHE_ENABLE is not configured, "
                      "use the cache setting from HCCL_OP_EXPANSION_MODE "
                      "(AICPU_CacheDisable: disabled; otherwise: enabled by default).");
    } else {
        HCCL_RUN_INFO(
            "[HCCL_ENV] HCCL_AICPU_TASK_CACHE_ENABLE set by %s to [%d]", aicpuTaskCacheEnable_.GetSource(), value);
    }
    parsed_ = true;
    return HCCL_SUCCESS;
}

int32_t EnvAicpuTaskCacheConfig::ParseAicpuTaskCacheEnable(const std::string& input, bool& parseOk)
{
    parseOk = true;
    std::string value(input);
    const auto first = value.find_first_not_of(" \t\n\r\f\v");
    if (first == std::string::npos) {
        return AICPU_TASK_CACHE_UNSET;
    }
    const auto last = value.find_last_not_of(" \t\n\r\f\v");
    value = value.substr(first, last - first + 1);
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char ch) {
        return static_cast<char>(std::tolower(ch));
    });
    if (value == "true" || value == "1") {
        return AICPU_TASK_CACHE_ENABLED;
    } else if (value == "false" || value == "0") {
        return AICPU_TASK_CACHE_DISABLED;
    }
    parseOk = false;
    return AICPU_TASK_CACHE_UNSET;
}

} // namespace hccl
