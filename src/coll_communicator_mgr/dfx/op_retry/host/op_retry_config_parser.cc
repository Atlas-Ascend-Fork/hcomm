/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "op_retry_config_parser.h"

#include <algorithm>
#include <map>

#include "exception_util.h"
#include "hccl/hccl_diag.h"
#include "log.h"
#include "securec.h"

namespace hcomm {
HcclResult OpRetryConfig::UpdateCommRetryDisableCause(const std::string& cause)
{
    size_t causeLen = cause.size();
    if (causeLen >= HCCL_OP_RETRY_DISABLE_CAUSE_LEN) {
        HCCL_RUN_WARNING(
            "[OpRetryConfig] commRetryDisableCause length[%zu] exceeds limit, truncate to %u chars.", causeLen,
            HCCL_OP_RETRY_DISABLE_CAUSE_LEN - 1);
        // 预留末尾'\0'，最多保留HCCL_OP_RETRY_DISABLE_CAUSE_LEN - 1个有效字符。
        causeLen = HCCL_OP_RETRY_DISABLE_CAUSE_LEN - 1;
    }

    const errno_t ret = memcpy_s(commRetryDisableCause, sizeof(commRetryDisableCause), cause.c_str(), causeLen);
    if (ret != EOK) {
        HCCL_ERROR("[OpRetryConfig] copy commRetryDisableCause failed, ret[%d].", static_cast<int>(ret));
        return HCCL_E_INTERNAL;
    }
    commRetryDisableCause[causeLen] = '\0';
    return HCCL_SUCCESS;
}

HcclResult OpRetryConfigParser::SplitRetryEnableConfigStr(
    const std::string& retryEnableConfigStr, std::vector<std::string>& retryEnableConfigSubstrs)
{
    std::string remainRetryConfig;
    const std::size_t found = retryEnableConfigStr.find(',');
    if ((found == 0) || (found == (retryEnableConfigStr.length() - 1))) {
        HCCL_ERROR(
            "[OpRetryConfigParser][SplitRetryEnableConfigStr] invalid retryEnableConfigStr[%s].",
            retryEnableConfigStr.c_str());
        return HCCL_E_PARA;
    }
    if (found != std::string::npos) {
        remainRetryConfig = retryEnableConfigStr.substr(found + 1);
    }

    retryEnableConfigSubstrs.push_back(retryEnableConfigStr.substr(0, found));
    if (retryEnableConfigSubstrs.size() > OP_RETRY_ENABLE_LEVEL_NUM) {
        HCCL_ERROR(
            "[OpRetryConfigParser][SplitRetryEnableConfigStr] retryEnableConfigSubstrs.size[%zu] exceeds %u levels.",
            retryEnableConfigSubstrs.size(), OP_RETRY_ENABLE_LEVEL_NUM);
        for (uint32_t i = 0; i < retryEnableConfigSubstrs.size(); ++i) {
            HCCL_ERROR(
                "[OpRetryConfigParser][SplitRetryEnableConfigStr] retryEnableConfigSubstrs[%u]: %s", i,
                retryEnableConfigSubstrs[i].c_str());
        }
        return HCCL_E_PARA;
    }
    if (!remainRetryConfig.empty()) {
        CHK_RET(SplitRetryEnableConfigStr(remainRetryConfig, retryEnableConfigSubstrs));
    }
    return HCCL_SUCCESS;
}

HcclResult OpRetryConfigParser::CollectPerLevelRetryEnables(
    const std::string& retryEnableConfigStr, const std::vector<std::string>& retryEnableConfigSubstrs,
    OpRetryConfig& config)
{
    const std::map<std::string, uint32_t> retryLevelMap
        = {{"L0", OP_RETRY_ENABLE_LEVEL_0}, {"L1", OP_RETRY_ENABLE_LEVEL_1}, {"L2", OP_RETRY_ENABLE_LEVEL_2}};
    std::map<std::string, uint32_t> retryLevelCount = {{"L0", 0}, {"L1", 0}, {"L2", 0}};
    const std::map<std::string, bool> retryEnableMap = {{"0", false}, {"1", true}};

    // 全部配置校验成功后再提交，避免前一项已写入、后一项报错造成部分更新。
    std::array<bool, OP_RETRY_ENABLE_LEVEL_NUM> parsedRetryEnables{};
    for (size_t i = 0; i < retryEnableConfigSubstrs.size(); ++i) {
        const std::string& retryEnableLevel = retryEnableConfigSubstrs[i];
        const std::size_t found = retryEnableLevel.find(':');
        if ((found == std::string::npos) || (found == 0) || (found == (retryEnableLevel.length() - 1))) {
            HCCL_ERROR(
                "[OpRetryConfigParser][CollectPerLevelRetryEnables] retryEnableConfigStr[%s]; "
                "invalid format of retryEnableConfigSubstrs[%zu]: %s.",
                retryEnableConfigStr.c_str(), i, retryEnableLevel.c_str());
            return HCCL_E_PARA;
        }

        const std::string levelName = retryEnableLevel.substr(0, found);
        const std::string enableValue = retryEnableLevel.substr(found + 1);

        const auto levelIter = retryLevelMap.find(levelName);
        if (levelIter == retryLevelMap.end()) {
            HCCL_ERROR(
                "[OpRetryConfigParser][CollectPerLevelRetryEnables] retryEnableConfigStr[%s]; "
                "invalid levelName[%s] of retryEnableConfigSubstrs[%zu]: %s.",
                retryEnableConfigStr.c_str(), levelName.c_str(), i, retryEnableLevel.c_str());
            return HCCL_E_PARA;
        }

        if (retryLevelCount[levelName] == 1) {
            HCCL_ERROR(
                "[OpRetryConfigParser][CollectPerLevelRetryEnables] retryEnableConfigStr[%s]; "
                "repeated levelName[%s] of retryEnableConfigSubstrs[%zu]: %s.",
                retryEnableConfigStr.c_str(), levelName.c_str(), i, retryEnableLevel.c_str());
            return HCCL_E_PARA;
        }
        ++retryLevelCount[levelName];

        const auto enableIter = retryEnableMap.find(enableValue);
        if (enableIter == retryEnableMap.end()) {
            HCCL_ERROR(
                "[OpRetryConfigParser][CollectPerLevelRetryEnables] retryEnableConfigStr[%s]; "
                "invalid enableValue[%s] of levelName[%s] in retryEnableConfigSubstrs[%zu]: %s.",
                retryEnableConfigStr.c_str(), enableValue.c_str(), levelName.c_str(), i, retryEnableLevel.c_str());
            return HCCL_E_PARA;
        }
        parsedRetryEnables[levelIter->second] = enableIter->second;
    }

    config.perLevelRetryEnables = parsedRetryEnables;
    return HCCL_SUCCESS;
}

HcclResult OpRetryConfigParser::ParseRetryEnableConfigStr(
    const std::string& retryEnableConfigStr, OpRetryConfig& config, const std::string& logId)
{
    std::string retryConfig = retryEnableConfigStr;
    retryConfig.erase(std::remove(retryConfig.begin(), retryConfig.end(), ' '), retryConfig.end());
    if (retryConfig.empty()) {
        config.perLevelRetryEnables.fill(false);
        HCCL_RUN_INFO(
            "[OpRetryConfigParser][ParseRetryEnableConfigStr] retryEnableConfigStr is empty, "
            "retryEnable of all levels is set to false, logId[%s].",
            logId.c_str());
        return HCCL_SUCCESS;
    }

    std::vector<std::string> retryEnableConfigSubstrs;
    HcclResult ret = SplitRetryEnableConfigStr(retryConfig, retryEnableConfigSubstrs);
    CHK_PRT_RET(
        ret != HCCL_SUCCESS,
        HCCL_ERROR(
            "[OpRetryConfigParser][ParseRetryEnableConfigStr] SplitRetryEnableConfigStr failed; "
            "ret[%u], retryConfig[%s], logId[%s], expect format like L0:1,L1:1,L2:0 "
            "(level: L0/L1/L2, enable: 0/1).",
            static_cast<uint32_t>(ret), retryConfig.c_str(), logId.c_str()),
        ret);

    ret = CollectPerLevelRetryEnables(retryConfig, retryEnableConfigSubstrs, config);
    CHK_PRT_RET(
        ret != HCCL_SUCCESS,
        HCCL_ERROR(
            "[OpRetryConfigParser][ParseRetryEnableConfigStr] CollectPerLevelRetryEnables failed; "
            "ret[%u], retryConfig[%s], logId[%s], expect format like L0:1,L1:1,L2:0 "
            "(level: L0/L1/L2, enable: 0/1).",
            static_cast<uint32_t>(ret), retryConfig.c_str(), logId.c_str()),
        ret);

    HCCL_RUN_INFO(
        "[OpRetryConfigParser][ParseRetryEnableConfigStr] parse retryConfig[%s] successfully, logId[%s].",
        retryConfig.c_str(), logId.c_str());
    return HCCL_SUCCESS;
}

HcclResult OpRetryConfigParser::ParseRetryParamsConfigStr(
    const std::string& retryParamsConfigStr, OpRetryConfig& config, const std::string& logId)
{
    std::string retryConfig = retryParamsConfigStr;
    retryConfig.erase(std::remove(retryConfig.begin(), retryConfig.end(), ' '), retryConfig.end());
    if (retryConfig.empty()) {
        HCCL_RUN_INFO(
            "[OpRetryConfigParser][ParseRetryParamsConfigStr] Retry params config is empty, use default values: "
            "MaxCnt[%u], HoldTime[%u]ms, IntervalTime[%u]ms, logId[%s].",
            config.retryMaxCnt, config.retryHoldTime, config.retryIntervalTime, logId.c_str());
        return HCCL_SUCCESS;
    }

    uint32_t maxCnt = 0;
    uint32_t holdTime = 0;
    uint32_t intervalTime = 0;
    int consumed = 0;
    const int parsedCount = sscanf_s(
        retryConfig.c_str(), "MaxCnt:%u,HoldTime:%u,IntervalTime:%u%n", &maxCnt, &holdTime, &intervalTime, &consumed);
    if ((parsedCount != OP_RETRY_PARAM_NUM) || (static_cast<std::size_t>(consumed) != retryConfig.size())
        || (maxCnt > OP_RETRY_MAX_CNT_MAX) || (maxCnt < OP_RETRY_MAX_CNT_MIN) || (holdTime == 0)
        || (holdTime > OP_RETRY_HOLD_TIME_MAX) || (intervalTime == 0) || (intervalTime > OP_RETRY_INTERVAL_MAX)) {
        HCCL_ERROR(
            "[OpRetryConfigParser][ParseRetryParamsConfigStr] Retry params config[%s] is invalid for logId[%s], "
            "format must be \"MaxCnt:cnt,HoldTime:time,IntervalTime:time\", cnt range is [%u, %u], "
            "time range is [1, %u]ms.",
            retryParamsConfigStr.c_str(), logId.c_str(), OP_RETRY_MAX_CNT_MIN, OP_RETRY_MAX_CNT_MAX,
            OP_RETRY_HOLD_TIME_MAX);
        return HCCL_E_PARA;
    }

    config.retryMaxCnt = maxCnt;
    config.retryHoldTime = holdTime;
    config.retryIntervalTime = intervalTime;
    HCCL_RUN_INFO(
        "[OpRetryConfigParser][ParseRetryParamsConfigStr] Retry params config is set for logId[%s]: "
        "MaxCnt[%u], HoldTime[%u]ms, IntervalTime[%u]ms.",
        logId.c_str(), config.retryMaxCnt, config.retryHoldTime, config.retryIntervalTime);
    return HCCL_SUCCESS;
}
} // namespace hcomm
