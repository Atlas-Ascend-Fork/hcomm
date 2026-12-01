/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ENV_AICPU_TASK_CACHE_CONFIG_H
#define ENV_AICPU_TASK_CACHE_CONFIG_H

#include <mutex>
#include <string>

#include "config/base_config_pub.h"

namespace hccl {

/**
 * @brief AI CPU任务缓存开关配置，通信域初始化时解析，成功后缓存，失败后允许重试。
 *
 * 三态取值：-1未配置，0关闭，1开启；支持true/false/1/0、大小写及首尾空白。
 */
class EnvAicpuTaskCacheConfig {
public:
    HcclResult Parse();
    int32_t GetAicpuTaskCacheEnable() const { return aicpuTaskCacheEnable_.Get(); }

private:
    static constexpr int32_t AICPU_TASK_CACHE_UNSET = -1;   // 未配置
    static constexpr int32_t AICPU_TASK_CACHE_DISABLED = 0; // 关闭
    static constexpr int32_t AICPU_TASK_CACHE_ENABLED = 1;  // 开启

    static int32_t ParseAicpuTaskCacheEnable(const std::string& input, bool& parseOk);

    hcomm::EnvField<int32_t> aicpuTaskCacheEnable_{
        "HCCL_AICPU_TASK_CACHE_ENABLE", AICPU_TASK_CACHE_UNSET, ParseAicpuTaskCacheEnable,
        hcomm::MakeRangeValidator(AICPU_TASK_CACHE_UNSET, AICPU_TASK_CACHE_ENABLED)};
    std::mutex parseMutex_;
    bool parsed_{false};
};

} // namespace hccl

#endif // ENV_AICPU_TASK_CACHE_CONFIG_H
