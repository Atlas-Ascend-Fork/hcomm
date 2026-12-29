/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <string>
#include <vector>
#include "hccl/hccl_diag.h"
#include "op_retry_config_parser.h"

namespace {
class OpRetryConfigTest : public testing::Test {
protected:
    hcomm::OpRetryConfigParser parser;
    hcomm::OpRetryConfig config;
    const std::string commId{"op_retry_config_ut"};
};

TEST_F(OpRetryConfigTest, UpdateRetryDisableCauseTruncatesTooLongCause)
{
    ASSERT_EQ(config.UpdateCommRetryDisableCause(std::string("valid cause")), HCCL_SUCCESS);
    EXPECT_STREQ(config.commRetryDisableCause, "valid cause");

    const std::string tooLongCause(HCCL_OP_RETRY_DISABLE_CAUSE_LEN, 'x');
    const std::string expectedCause(HCCL_OP_RETRY_DISABLE_CAUSE_LEN - 1, 'x');
    ASSERT_EQ(config.UpdateCommRetryDisableCause(tooLongCause), HCCL_SUCCESS);
    EXPECT_STREQ(config.commRetryDisableCause, expectedCause.c_str());
}

TEST_F(OpRetryConfigTest, SplitPreservesOrderAndAcceptsMaximumNumberOfLevels)
{
    std::vector<std::string> levels;
    ASSERT_EQ(parser.SplitRetryEnableConfigStr("L2:1,L0:0,L1:1", levels), HCCL_SUCCESS);
    EXPECT_EQ(levels, (std::vector<std::string>{"L2:1", "L0:0", "L1:1"}));
}

TEST_F(OpRetryConfigTest, SplitRejectsEmptySegmentsAndTooManyLevels)
{
    for (const std::string configStr : {"", ",L1:1", "L1:1,", "L1:1,,L2:0", "L0:0,L1:1,L2:1,L0:0"}) {
        SCOPED_TRACE(configStr);
        std::vector<std::string> levels;
        EXPECT_EQ(parser.SplitRetryEnableConfigStr(configStr, levels), HCCL_E_PARA);
    }
}

TEST_F(OpRetryConfigTest, EnableParserAcceptsSpacesAndInitializesOmittedLevels)
{
    ASSERT_EQ(parser.ParseRetryEnableConfigStr(" L2:1, L0:0, L1:1 ", config, commId), HCCL_SUCCESS);
    EXPECT_FALSE(config.perLevelRetryEnables[hcomm::OP_RETRY_ENABLE_LEVEL_0]);
    EXPECT_TRUE(config.perLevelRetryEnables[hcomm::OP_RETRY_ENABLE_LEVEL_1]);
    EXPECT_TRUE(config.perLevelRetryEnables[hcomm::OP_RETRY_ENABLE_LEVEL_2]);
    ASSERT_EQ(parser.ParseRetryEnableConfigStr("L1:1", config, commId), HCCL_SUCCESS);
    EXPECT_TRUE(config.perLevelRetryEnables[hcomm::OP_RETRY_ENABLE_LEVEL_1]);
    EXPECT_FALSE(config.perLevelRetryEnables[hcomm::OP_RETRY_ENABLE_LEVEL_2]);
}

TEST_F(OpRetryConfigTest, EmptyEnableConfigClearsPreviousLevels)
{
    ASSERT_EQ(parser.ParseRetryEnableConfigStr("L1:1,L2:1", config, commId), HCCL_SUCCESS);
    ASSERT_EQ(parser.ParseRetryEnableConfigStr("   ", config, commId), HCCL_SUCCESS);
    for (bool enabled : config.perLevelRetryEnables) {
        EXPECT_FALSE(enabled);
    }
}

TEST_F(OpRetryConfigTest, InvalidEnableConfigRejectsAndLeavesPreviousValuesUnchanged)
{
    const std::vector<std::string> invalidConfigs{"L3:1",  "L1:1,L1:0", "L1:1,L2:2",  "L1:1,L2:bad",
                                                  "L1",    "L1:",       ":1",         "L1:1:0",
                                                  ",L1:1", "L1:1,",     "L1:1,,L2:0", "L0:0,L1:1,L2:1,L0:0"};
    for (const auto& configStr : invalidConfigs) {
        SCOPED_TRACE(configStr);
        ASSERT_EQ(parser.ParseRetryEnableConfigStr("L1:1,L2:1", config, commId), HCCL_SUCCESS);
        EXPECT_EQ(parser.ParseRetryEnableConfigStr(configStr, config, commId), HCCL_E_PARA);
        EXPECT_FALSE(config.perLevelRetryEnables[hcomm::OP_RETRY_ENABLE_LEVEL_0]);
        EXPECT_TRUE(config.perLevelRetryEnables[hcomm::OP_RETRY_ENABLE_LEVEL_1]);
        EXPECT_TRUE(config.perLevelRetryEnables[hcomm::OP_RETRY_ENABLE_LEVEL_2]);
    }
}

TEST_F(OpRetryConfigTest, EmptyRetryParamsKeepInitialDefaults)
{
    ASSERT_EQ(parser.ParseRetryParamsConfigStr("", config, commId), HCCL_SUCCESS);
    EXPECT_EQ(config.retryMaxCnt, 1U);
    EXPECT_EQ(config.retryHoldTime, 5000U);
    EXPECT_EQ(config.retryIntervalTime, 1000U);
}

TEST_F(OpRetryConfigTest, RetryParamsAcceptSpaces)
{
    for (const std::string configStr :
         {"MaxCnt:3, HoldTime:5000, IntervalTime:1000", " MaxCnt : 3 , HoldTime : 5000 , IntervalTime : 1000 "}) {
        SCOPED_TRACE(configStr);
        config.commRetryEnable = true;
        ASSERT_EQ(parser.ParseRetryParamsConfigStr(configStr, config, commId), HCCL_SUCCESS);
        EXPECT_TRUE(config.commRetryEnable);
        EXPECT_EQ(config.retryMaxCnt, 3U);
        EXPECT_EQ(config.retryHoldTime, 5000U);
        EXPECT_EQ(config.retryIntervalTime, 1000U);
    }
}

TEST_F(OpRetryConfigTest, RetryParamsAcceptLowerAndUpperBounds)
{
    ASSERT_EQ(parser.ParseRetryParamsConfigStr("MaxCnt:1,HoldTime:1,IntervalTime:1", config, commId), HCCL_SUCCESS);
    EXPECT_EQ(config.retryMaxCnt, hcomm::OP_RETRY_MAX_CNT_MIN);
    EXPECT_EQ(config.retryHoldTime, 1U);
    EXPECT_EQ(config.retryIntervalTime, 1U);
    ASSERT_EQ(
        parser.ParseRetryParamsConfigStr("MaxCnt:10,HoldTime:60000,IntervalTime:60000", config, commId), HCCL_SUCCESS);
    EXPECT_EQ(config.retryMaxCnt, hcomm::OP_RETRY_MAX_CNT_MAX);
    EXPECT_EQ(config.retryHoldTime, hcomm::OP_RETRY_HOLD_TIME_MAX);
    EXPECT_EQ(config.retryIntervalTime, hcomm::OP_RETRY_INTERVAL_MAX);
}

TEST_F(OpRetryConfigTest, InvalidRetryParamsRejectsAndLeavesPreviousConfigUnchanged)
{
    const std::vector<std::string> invalidConfigs{
        "MaxCnt:0,HoldTime:1,IntervalTime:1",
        "MaxCnt:11,HoldTime:1,IntervalTime:1",
        "MaxCnt:1,HoldTime:0,IntervalTime:1",
        "MaxCnt:1,HoldTime:1,IntervalTime:0",
        "MaxCnt:1,HoldTime:60001,IntervalTime:1",
        "MaxCnt:1,HoldTime:1,IntervalTime:60001",
        "MaxCnt:-1,HoldTime:1,IntervalTime:1",
        "MaxCnt:1,HoldTime:-1,IntervalTime:1",
        "MaxCnt:1,HoldTime:1,IntervalTime:-1",
        "MaxCnt:bad,HoldTime:1,IntervalTime:1",
        "MaxCnt:1,HoldTime:1",
        "HoldTime:1,MaxCnt:1,IntervalTime:1"};
    ASSERT_EQ(parser.ParseRetryParamsConfigStr("MaxCnt:2,HoldTime:3,IntervalTime:4", config, commId), HCCL_SUCCESS);
    for (const auto& configStr : invalidConfigs) {
        SCOPED_TRACE(configStr);
        config.commRetryEnable = true;
        EXPECT_EQ(parser.ParseRetryParamsConfigStr(configStr, config, commId), HCCL_E_PARA);
        EXPECT_TRUE(config.commRetryEnable);
        EXPECT_EQ(config.retryMaxCnt, 2U);
        EXPECT_EQ(config.retryHoldTime, 3U);
        EXPECT_EQ(config.retryIntervalTime, 4U);
    }
}
} // namespace
