/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdlib>
#include <string>
#include <utility>
#include <thread>
#include <vector>

#include "gtest/gtest.h"
#include "mockcpp/mockcpp.hpp"
#include "config/base_config_pub.h"
#include "coll_comm_config_mgr.h"
#include "env_logic_superpod_config.h"
#include "base_comm_node_accessors.h"
#include "env_aicpu_order_launch_config.h"
#include "env_op_retry_config.h"
#include "env_aicpu_task_cache_config.h"
#include "env_ub_config.h"
#include "comm_engine/thread/order_ctrl_thread_pub.h"

using namespace hcomm;

namespace {

/// 保存/恢复单个环境变量，RAII 保证用例间隔离
class EnvGuard {
public:
    explicit EnvGuard(const char* name) : name_(name)
    {
        const char* val = std::getenv(name);
        if (val != nullptr) {
            savedValue_ = val;
            hadValue_ = true;
        }
    }
    ~EnvGuard()
    {
        if (hadValue_) {
            (void)setenv(name_, savedValue_.c_str(), 1);
        } else {
            (void)unsetenv(name_);
        }
    }
    void Set(const char* value) { (void)setenv(name_, value, 1); }
    void Unset() { (void)unsetenv(name_); }

private:
    const char* name_;
    std::string savedValue_;
    bool hadValue_{false};
};

/// 恢复 base_comm 进程级按序下发开关为默认值，RAII 保证用例间隔离
class OrderLaunchSwitchGuard {
public:
    ~OrderLaunchSwitchGuard() { hccl::HcommSetOrderLaunchSwitch(hccl::AICPU_ORDER_LAUNCH_ENABLE_DEFAULT); }
};

} // namespace

// ==================== HCOMM_TA_CTP_UB_TIMEOUT ====================

TEST(ConfigMgrTest, Ut_TaCtpUbTimeOut_NotSet_Expect_Default8)
{
    EnvGuard guard("HCOMM_TA_CTP_UB_TIMEOUT");
    guard.Unset();
    GetConfigMgr().GetRdmaConfig().ResetParsed();
    uint32_t value = 0;
    EXPECT_EQ(GetConfigMgr().GetRdmaConfig().GetTaCtpUbTimeOut(value), HCCL_SUCCESS);
    EXPECT_EQ(value, 8U);
}

TEST(ConfigMgrTest, Ut_TaCtpUbTimeOut_ValidValue0_Expect_0)
{
    EnvGuard guard("HCOMM_TA_CTP_UB_TIMEOUT");
    guard.Set("0");
    GetConfigMgr().GetRdmaConfig().ResetParsed();
    uint32_t value = 0;
    EXPECT_EQ(GetConfigMgr().GetRdmaConfig().GetTaCtpUbTimeOut(value), HCCL_SUCCESS);
    EXPECT_EQ(value, 0U);
}

TEST(ConfigMgrTest, Ut_TaCtpUbTimeOut_ValidValue31_Expect_31)
{
    EnvGuard guard("HCOMM_TA_CTP_UB_TIMEOUT");
    guard.Set("31");
    GetConfigMgr().GetRdmaConfig().ResetParsed();
    uint32_t value = 0;
    EXPECT_EQ(GetConfigMgr().GetRdmaConfig().GetTaCtpUbTimeOut(value), HCCL_SUCCESS);
    EXPECT_EQ(value, 31U);
}

TEST(ConfigMgrTest, Ut_TaCtpUbTimeOut_InvalidValue32_Expect_Error)
{
    EnvGuard guard("HCOMM_TA_CTP_UB_TIMEOUT");
    guard.Set("32"); // 超过 UB_TIMEOUT_MAX=31，校验失败返回错误码
    GetConfigMgr().GetRdmaConfig().ResetParsed();
    uint32_t value = 0;
    EXPECT_NE(GetConfigMgr().GetRdmaConfig().GetTaCtpUbTimeOut(value), HCCL_SUCCESS);
}

TEST(ConfigMgrTest, Ut_TaCtpUbTimeOut_InvalidString_Expect_Error)
{
    EnvGuard guard("HCOMM_TA_CTP_UB_TIMEOUT");
    guard.Set("abc"); // 非数字，解析失败返回错误码
    GetConfigMgr().GetRdmaConfig().ResetParsed();
    uint32_t value = 0;
    EXPECT_NE(GetConfigMgr().GetRdmaConfig().GetTaCtpUbTimeOut(value), HCCL_SUCCESS);
}

TEST(ConfigMgrTest, Ut_TaCtpUbTimeOut_NegativeValue_Expect_Error)
{
    EnvGuard guard("HCOMM_TA_CTP_UB_TIMEOUT");
    guard.Set("-1"); // StrToNum 检查全数字，负号被拒绝，解析失败返回错误码
    GetConfigMgr().GetRdmaConfig().ResetParsed();
    uint32_t value = 0;
    EXPECT_NE(GetConfigMgr().GetRdmaConfig().GetTaCtpUbTimeOut(value), HCCL_SUCCESS);
}

TEST(ConfigMgrTest, Ut_TaCtpUbTimeOut_EmptyString_Expect_Default8)
{
    EnvGuard guard("HCOMM_TA_CTP_UB_TIMEOUT");
    guard.Set(""); // 空字符串视为未设置
    GetConfigMgr().GetRdmaConfig().ResetParsed();
    uint32_t value = 0;
    EXPECT_EQ(GetConfigMgr().GetRdmaConfig().GetTaCtpUbTimeOut(value), HCCL_SUCCESS);
    EXPECT_EQ(value, 8U);
}

// ==================== HCOMM_TA_RTP_UB_TIMEOUT ====================

TEST(ConfigMgrTest, Ut_TaRtpUbTimeOut_NotSet_Expect_Default16)
{
    EnvGuard guard("HCOMM_TA_RTP_UB_TIMEOUT");
    guard.Unset();
    GetConfigMgr().GetRdmaConfig().ResetParsed();
    uint32_t value = 0;
    EXPECT_EQ(GetConfigMgr().GetRdmaConfig().GetTaRtpUbTimeOut(value), HCCL_SUCCESS);
    EXPECT_EQ(value, 16U);
}

TEST(ConfigMgrTest, Ut_TaRtpUbTimeOut_ValidValue0_Expect_0)
{
    EnvGuard guard("HCOMM_TA_RTP_UB_TIMEOUT");
    guard.Set("0");
    GetConfigMgr().GetRdmaConfig().ResetParsed();
    uint32_t value = 0;
    EXPECT_EQ(GetConfigMgr().GetRdmaConfig().GetTaRtpUbTimeOut(value), HCCL_SUCCESS);
    EXPECT_EQ(value, 0U);
}

TEST(ConfigMgrTest, Ut_TaRtpUbTimeOut_ValidValue31_Expect_31)
{
    EnvGuard guard("HCOMM_TA_RTP_UB_TIMEOUT");
    guard.Set("31");
    GetConfigMgr().GetRdmaConfig().ResetParsed();
    uint32_t value = 0;
    EXPECT_EQ(GetConfigMgr().GetRdmaConfig().GetTaRtpUbTimeOut(value), HCCL_SUCCESS);
    EXPECT_EQ(value, 31U);
}

TEST(ConfigMgrTest, Ut_TaRtpUbTimeOut_InvalidValue32_Expect_Error)
{
    EnvGuard guard("HCOMM_TA_RTP_UB_TIMEOUT");
    guard.Set("32"); // 超过 UB_TIMEOUT_MAX=31，校验失败返回错误码
    GetConfigMgr().GetRdmaConfig().ResetParsed();
    uint32_t value = 0;
    EXPECT_NE(GetConfigMgr().GetRdmaConfig().GetTaRtpUbTimeOut(value), HCCL_SUCCESS);
}

TEST(ConfigMgrTest, Ut_TaRtpUbTimeOut_NegativeValue_Expect_Error)
{
    EnvGuard guard("HCOMM_TA_RTP_UB_TIMEOUT");
    guard.Set("-1"); // StrToNum 检查全数字，负号被拒绝，解析失败返回错误码
    GetConfigMgr().GetRdmaConfig().ResetParsed();
    uint32_t value = 0;
    EXPECT_NE(GetConfigMgr().GetRdmaConfig().GetTaRtpUbTimeOut(value), HCCL_SUCCESS);
}

// ==================== HCOMM_TA_RTP_UBOE_TIMEOUT ====================

TEST(ConfigMgrTest, Ut_TaRtpUboeTimeOut_NotSet_Expect_Default16)
{
    EnvGuard guard("HCOMM_TA_RTP_UBOE_TIMEOUT");
    guard.Unset();
    GetConfigMgr().GetRdmaConfig().ResetParsed();
    uint32_t value = 0;
    EXPECT_EQ(GetConfigMgr().GetRdmaConfig().GetTaRtpUboeTimeOut(value), HCCL_SUCCESS);
    EXPECT_EQ(value, 16U);
}

TEST(ConfigMgrTest, Ut_TaRtpUboeTimeOut_ValidValue0_Expect_0)
{
    EnvGuard guard("HCOMM_TA_RTP_UBOE_TIMEOUT");
    guard.Set("0");
    GetConfigMgr().GetRdmaConfig().ResetParsed();
    uint32_t value = 0;
    EXPECT_EQ(GetConfigMgr().GetRdmaConfig().GetTaRtpUboeTimeOut(value), HCCL_SUCCESS);
    EXPECT_EQ(value, 0U);
}

TEST(ConfigMgrTest, Ut_TaRtpUboeTimeOut_ValidValue31_Expect_31)
{
    EnvGuard guard("HCOMM_TA_RTP_UBOE_TIMEOUT");
    guard.Set("31");
    GetConfigMgr().GetRdmaConfig().ResetParsed();
    uint32_t value = 0;
    EXPECT_EQ(GetConfigMgr().GetRdmaConfig().GetTaRtpUboeTimeOut(value), HCCL_SUCCESS);
    EXPECT_EQ(value, 31U);
}

TEST(ConfigMgrTest, Ut_TaRtpUboeTimeOut_InvalidValue100_Expect_Error)
{
    EnvGuard guard("HCOMM_TA_RTP_UBOE_TIMEOUT");
    guard.Set("100"); // 超过 UB_TIMEOUT_MAX=31，校验失败返回错误码
    GetConfigMgr().GetRdmaConfig().ResetParsed();
    uint32_t value = 0;
    EXPECT_NE(GetConfigMgr().GetRdmaConfig().GetTaRtpUboeTimeOut(value), HCCL_SUCCESS);
}

TEST(ConfigMgrTest, Ut_TaRtpUboeTimeOut_InvalidString_Expect_Error)
{
    EnvGuard guard("HCOMM_TA_RTP_UBOE_TIMEOUT");
    guard.Set("xyz"); // 非数字，解析失败返回错误码
    GetConfigMgr().GetRdmaConfig().ResetParsed();
    uint32_t value = 0;
    EXPECT_NE(GetConfigMgr().GetRdmaConfig().GetTaRtpUboeTimeOut(value), HCCL_SUCCESS);
}

TEST(ConfigMgrTest, Ut_TaRtpUboeTimeOut_NegativeValue_Expect_Error)
{
    EnvGuard guard("HCOMM_TA_RTP_UBOE_TIMEOUT");
    guard.Set("-1"); // StrToNum 检查全数字，负号被拒绝，解析失败返回错误码
    GetConfigMgr().GetRdmaConfig().ResetParsed();
    uint32_t value = 0;
    EXPECT_NE(GetConfigMgr().GetRdmaConfig().GetTaRtpUboeTimeOut(value), HCCL_SUCCESS);
}

// ==================== HCCL_UB_MULTI_CHANNEL_NUM ====================

TEST(ConfigMgrTest, Ut_UbMultiChannelNum_NotSet_Expect_Default1)
{
    EnvGuard guard("HCCL_UB_MULTI_CHANNEL_NUM");
    guard.Unset();
    hccl::EnvUbConfig ubCfg;
    ubCfg.ResetParsed();
    EXPECT_EQ(ubCfg.Parse(), HCCL_SUCCESS);
    EXPECT_EQ(ubCfg.GetUbMultiChannelNum(), 1U);
}

TEST(ConfigMgrTest, Ut_UbMultiChannelNum_ValidValue16_Expect_16)
{
    EnvGuard guard("HCCL_UB_MULTI_CHANNEL_NUM");
    guard.Set("16");
    hccl::EnvUbConfig ubCfg;
    ubCfg.ResetParsed();
    EXPECT_EQ(ubCfg.Parse(), HCCL_SUCCESS);
    EXPECT_EQ(ubCfg.GetUbMultiChannelNum(), 16U);
}

TEST(ConfigMgrTest, Ut_UbMultiChannelNum_InvalidString_Expect_Error)
{
    EnvGuard guard("HCCL_UB_MULTI_CHANNEL_NUM");
    guard.Set("abc"); // 非数字，解析失败返回错误码
    hccl::EnvUbConfig ubCfg;
    ubCfg.ResetParsed();
    EXPECT_NE(ubCfg.Parse(), HCCL_SUCCESS);
}

TEST(ConfigMgrTest, Ut_UbMultiChannelNum_NegativeValue_Expect_Error)
{
    EnvGuard guard("HCCL_UB_MULTI_CHANNEL_NUM");
    guard.Set("-1"); // StrToNum 检查全数字，负号被拒绝，解析失败返回错误码
    hccl::EnvUbConfig ubCfg;
    ubCfg.ResetParsed();
    EXPECT_NE(ubCfg.Parse(), HCCL_SUCCESS);
}

TEST(ConfigMgrTest, Ut_UbMultiChannelNum_InvalidValue0_Expect_Error)
{
    EnvGuard guard("HCCL_UB_MULTI_CHANNEL_NUM");
    guard.Set("0"); // 低于最小值1，范围校验失败返回错误码
    hccl::EnvUbConfig ubCfg;
    ubCfg.ResetParsed();
    EXPECT_NE(ubCfg.Parse(), HCCL_SUCCESS);
}

TEST(ConfigMgrTest, Ut_UbMultiChannelNum_InvalidValue17_Expect_Error)
{
    EnvGuard guard("HCCL_UB_MULTI_CHANNEL_NUM");
    guard.Set("17"); // 超过最大值16，范围校验失败返回错误码
    hccl::EnvUbConfig ubCfg;
    ubCfg.ResetParsed();
    EXPECT_NE(ubCfg.Parse(), HCCL_SUCCESS);
}

TEST(ConfigMgrTest, Ut_UbMultiChannelNum_ParseOnceIdempotent_Expect_SameResult)
{
    EnvGuard guard("HCCL_UB_MULTI_CHANNEL_NUM");
    hccl::EnvUbConfig ubCfg;

    // 合法值：首次解析成功后缓存，重复 Parse() 结果一致
    guard.Set("16");
    ubCfg.ResetParsed();
    EXPECT_EQ(ubCfg.Parse(), HCCL_SUCCESS);
    EXPECT_EQ(ubCfg.Parse(), HCCL_SUCCESS);
    EXPECT_EQ(ubCfg.GetUbMultiChannelNum(), 16U);

    // 非法值：失败不缓存，重复 Parse() 均返回错误
    guard.Set("abc");
    ubCfg.ResetParsed();
    EXPECT_NE(ubCfg.Parse(), HCCL_SUCCESS);
    EXPECT_NE(ubCfg.Parse(), HCCL_SUCCESS);
}

// ==================== HCCL_OP_RETRY_ENABLE / HCCL_OP_RETRY_PARAMS ====================

TEST(ConfigMgrTest, Ut_OpRetryConfig_When_Unconfigured_Expect_EmptyString)
{
    EnvGuard enableGuard("HCCL_OP_RETRY_ENABLE");
    EnvGuard paramsGuard("HCCL_OP_RETRY_PARAMS");
    for (const char* value : {static_cast<const char*>(nullptr), "", "EmptyString"}) {
        SCOPED_TRACE(value == nullptr ? "<unset>" : value);
        if (value == nullptr) {
            enableGuard.Unset();
            paramsGuard.Unset();
        } else {
            enableGuard.Set(value);
            paramsGuard.Set(value);
        }
        hccl::EnvOpRetryConfig config;
        ASSERT_EQ(config.Parse(), HCCL_SUCCESS);
        EXPECT_TRUE(config.GetRetryEnableConfigStr().empty());
        EXPECT_TRUE(config.GetRetryParamsConfigStr().empty());
        for (bool enabled : config.GetOpRetryConfig().perLevelRetryEnables) {
            EXPECT_FALSE(enabled);
        }
        EXPECT_EQ(config.GetOpRetryConfig().retryMaxCnt, 1U);
        EXPECT_EQ(config.GetOpRetryConfig().retryHoldTime, 5000U);
        EXPECT_EQ(config.GetOpRetryConfig().retryIntervalTime, 1000U);
    }
}

TEST(ConfigMgrTest, Ut_OpRetryConfig_When_EnvChanged_Expect_RawValueCached)
{
    EnvGuard enableGuard("HCCL_OP_RETRY_ENABLE");
    EnvGuard paramsGuard("HCCL_OP_RETRY_PARAMS");
    const std::string enable = " L1:1, L2:0 ";
    const std::string params = " MaxCnt:3, HoldTime:5000, IntervalTime:1000 ";
    enableGuard.Set(enable.c_str());
    paramsGuard.Set(params.c_str());
    hccl::EnvOpRetryConfig config;

    ASSERT_EQ(config.Parse(), HCCL_SUCCESS);
    EXPECT_EQ(config.GetRetryEnableConfigStr(), enable);
    EXPECT_EQ(config.GetRetryParamsConfigStr(), params);
    EXPECT_FALSE(config.GetOpRetryConfig().perLevelRetryEnables[hcomm::OP_RETRY_ENABLE_LEVEL_0]);
    EXPECT_TRUE(config.GetOpRetryConfig().perLevelRetryEnables[hcomm::OP_RETRY_ENABLE_LEVEL_1]);
    EXPECT_FALSE(config.GetOpRetryConfig().perLevelRetryEnables[hcomm::OP_RETRY_ENABLE_LEVEL_2]);
    EXPECT_EQ(config.GetOpRetryConfig().retryMaxCnt, 3U);
    EXPECT_EQ(config.GetOpRetryConfig().retryHoldTime, 5000U);
    EXPECT_EQ(config.GetOpRetryConfig().retryIntervalTime, 1000U);

    enableGuard.Set("L1:0,L2:0");
    paramsGuard.Set("MaxCnt:1,HoldTime:100,IntervalTime:100");
    ASSERT_EQ(config.Parse(), HCCL_SUCCESS);
    EXPECT_EQ(config.GetRetryEnableConfigStr(), enable);
    EXPECT_EQ(config.GetRetryParamsConfigStr(), params);
    EXPECT_TRUE(config.GetOpRetryConfig().perLevelRetryEnables[hcomm::OP_RETRY_ENABLE_LEVEL_1]);
    EXPECT_EQ(config.GetOpRetryConfig().retryMaxCnt, 3U);
}

TEST(ConfigMgrTest, Ut_OpRetryConfig_When_InvalidEnable_Expect_ParaWithoutCommittingConfig)
{
    EnvGuard enableGuard("HCCL_OP_RETRY_ENABLE");
    EnvGuard paramsGuard("HCCL_OP_RETRY_PARAMS");
    enableGuard.Set("invalid");
    paramsGuard.Unset();
    hccl::EnvOpRetryConfig config;

    EXPECT_EQ(config.Parse(), HCCL_E_PARA);
    EXPECT_EQ(config.GetRetryEnableConfigStr(), "invalid");
    for (bool enabled : config.GetOpRetryConfig().perLevelRetryEnables) {
        EXPECT_FALSE(enabled);
    }
}

TEST(ConfigMgrTest, Ut_OpRetryConfig_When_InvalidParams_Expect_ParaWithoutPartialEnable)
{
    EnvGuard enableGuard("HCCL_OP_RETRY_ENABLE");
    EnvGuard paramsGuard("HCCL_OP_RETRY_PARAMS");
    enableGuard.Set("L1:1");
    paramsGuard.Set("MaxCnt:invalid");
    hccl::EnvOpRetryConfig config;

    EXPECT_EQ(config.Parse(), HCCL_E_PARA);
    for (bool enabled : config.GetOpRetryConfig().perLevelRetryEnables) {
        EXPECT_FALSE(enabled);
    }
    EXPECT_EQ(config.GetOpRetryConfig().retryMaxCnt, 1U);
    EXPECT_EQ(config.GetOpRetryConfig().retryHoldTime, 5000U);
    EXPECT_EQ(config.GetOpRetryConfig().retryIntervalTime, 1000U);
}

TEST(ConfigMgrTest, Ut_OpRetryConfig_When_InvalidThenCorrected_Expect_ReparseAndSuccess)
{
    EnvGuard enableGuard("HCCL_OP_RETRY_ENABLE");
    EnvGuard paramsGuard("HCCL_OP_RETRY_PARAMS");
    enableGuard.Set("invalid");
    paramsGuard.Set("invalid");
    hccl::EnvOpRetryConfig config;
    ASSERT_EQ(config.Parse(), HCCL_E_PARA);

    enableGuard.Set("L2:1");
    EXPECT_EQ(config.Parse(), HCCL_E_PARA);
    paramsGuard.Set("MaxCnt:4,HoldTime:200,IntervalTime:300");
    ASSERT_EQ(config.Parse(), HCCL_SUCCESS);
    EXPECT_TRUE(config.GetOpRetryConfig().perLevelRetryEnables[hcomm::OP_RETRY_ENABLE_LEVEL_2]);
    EXPECT_EQ(config.GetOpRetryConfig().retryMaxCnt, 4U);
    EXPECT_EQ(config.GetOpRetryConfig().retryHoldTime, 200U);
    EXPECT_EQ(config.GetOpRetryConfig().retryIntervalTime, 300U);
}

// ==================== HCCL_AICPU_ORDER_LAUNCH_ENABLE ====================

TEST(ConfigMgrTest, Ut_AicpuOrderLaunchEnable_NotSet_Expect_DefaultTrue)
{
    EnvGuard guard("HCCL_AICPU_ORDER_LAUNCH_ENABLE");
    guard.Unset();
    hccl::EnvAicpuOrderLaunchConfig cfg;
    EXPECT_EQ(cfg.Parse(), HCCL_SUCCESS);
    EXPECT_TRUE(cfg.GetAicpuOrderLaunchEnable());
    EXPECT_TRUE(hccl::HcommGetOrderLaunchSwitch());
}

TEST(ConfigMgrTest, Ut_AicpuOrderLaunchEnable_ValidValue1_Expect_True)
{
    EnvGuard guard("HCCL_AICPU_ORDER_LAUNCH_ENABLE");
    guard.Set("1");
    hccl::EnvAicpuOrderLaunchConfig cfg;
    EXPECT_EQ(cfg.Parse(), HCCL_SUCCESS);
    EXPECT_TRUE(cfg.GetAicpuOrderLaunchEnable());
    EXPECT_TRUE(hccl::HcommGetOrderLaunchSwitch());
}

TEST(ConfigMgrTest, Ut_AicpuOrderLaunchEnable_ValidValue0_Expect_False)
{
    EnvGuard guard("HCCL_AICPU_ORDER_LAUNCH_ENABLE");
    OrderLaunchSwitchGuard switchGuard;
    guard.Set("0");
    hccl::EnvAicpuOrderLaunchConfig cfg;
    EXPECT_EQ(cfg.Parse(), HCCL_SUCCESS);
    EXPECT_FALSE(cfg.GetAicpuOrderLaunchEnable());
    EXPECT_FALSE(hccl::HcommGetOrderLaunchSwitch());
}

TEST(ConfigMgrTest, Ut_AicpuOrderLaunchEnable_InvalidValue_Expect_Error)
{
    EnvGuard guard("HCCL_AICPU_ORDER_LAUNCH_ENABLE");
    for (const char* value : {"abc", "2", "-1", "01", "TRUE", "true", "FALSE", "false"}) {
        SCOPED_TRACE(value);
        guard.Set(value);
        hccl::EnvAicpuOrderLaunchConfig cfg;
        EXPECT_NE(cfg.Parse(), HCCL_SUCCESS);
    }
}

TEST(ConfigMgrTest, Ut_AicpuOrderLaunchEnable_ParseOnceIdempotent_Expect_SameResult)
{
    EnvGuard guard("HCCL_AICPU_ORDER_LAUNCH_ENABLE");
    OrderLaunchSwitchGuard switchGuard;
    hccl::EnvAicpuOrderLaunchConfig cfg;

    // 合法值：首次解析成功后缓存，环境变量再改不生效
    guard.Set("0");
    EXPECT_EQ(cfg.Parse(), HCCL_SUCCESS);
    guard.Set("1");
    EXPECT_EQ(cfg.Parse(), HCCL_SUCCESS);
    EXPECT_FALSE(cfg.GetAicpuOrderLaunchEnable());
    EXPECT_FALSE(hccl::HcommGetOrderLaunchSwitch());

    // 非法值：失败不缓存，重复 Parse() 均返回错误
    guard.Set("abc");
    hccl::EnvAicpuOrderLaunchConfig invalidCfg;
    EXPECT_NE(invalidCfg.Parse(), HCCL_SUCCESS);
    EXPECT_NE(invalidCfg.Parse(), HCCL_SUCCESS);
}

// ==================== CollCommConfigMgr ====================

class CollCommConfigMgrTest : public testing::Test {
protected:
    void TearDown() override
    {
        // EnvAicpuOrderLaunchConfig::Parse 会把开关下发到 base_comm 进程级状态，用例结束后恢复默认值避免串扰
        hccl::HcommSetOrderLaunchSwitch(hccl::AICPU_ORDER_LAUNCH_ENABLE_DEFAULT);
        mockcpp::GlobalMockObject::verify();
    }
};

TEST_F(CollCommConfigMgrTest, Ut_Init_When_AllConfigsValid_Expect_ParseOnce)
{
    MOCKER_CPP(&hccl::EnvUbConfig::Parse).expects(mockcpp::once()).will(mockcpp::returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&hccl::HostMultiQpConfig::Parse).expects(mockcpp::once()).will(mockcpp::returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&hccl::EnvAicpuOrderLaunchConfig::Parse)
        .expects(mockcpp::once())
        .will(mockcpp::returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&hccl::EnvOpRetryConfig::Parse).expects(mockcpp::once()).will(mockcpp::returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&hccl::EnvAicpuTaskCacheConfig::Parse).expects(mockcpp::once()).will(mockcpp::returnValue(HCCL_SUCCESS));
    hccl::CollCommConfigMgr configMgr;

    EXPECT_EQ(configMgr.Init(), HCCL_SUCCESS);
    EXPECT_EQ(configMgr.Init(), HCCL_SUCCESS);
    EXPECT_EQ(configMgr.GetEnvAicpuTaskCacheConfig().GetAicpuTaskCacheEnable(), -1);
}

TEST_F(CollCommConfigMgrTest, Ut_Init_When_UbConfigInvalid_Expect_SkipHostMultiQpConfig)
{
    MOCKER_CPP(&hccl::EnvUbConfig::Parse).expects(mockcpp::once()).will(mockcpp::returnValue(HCCL_E_PARA));
    MOCKER_CPP(&hccl::HostMultiQpConfig::Parse).expects(mockcpp::never());
    MOCKER_CPP(&hccl::EnvAicpuOrderLaunchConfig::Parse).expects(mockcpp::never());
    MOCKER_CPP(&hccl::EnvOpRetryConfig::Parse).expects(mockcpp::never());
    MOCKER_CPP(&hccl::EnvAicpuTaskCacheConfig::Parse).expects(mockcpp::never());
    hccl::CollCommConfigMgr configMgr;

    EXPECT_EQ(configMgr.Init(), HCCL_E_PARA);
}

TEST(ConfigMgrTest, Ut_TaskCacheConfig_When_ValidValues_Expect_TriState)
{
    EnvGuard guard("HCCL_AICPU_TASK_CACHE_ENABLE");
    const std::pair<const char*, int32_t> cases[]
        = {{nullptr, -1}, {"", -1}, {" \t\n", -1}, {"1", 1}, {" TrUe ", 1}, {"0", 0}, {" FALSE\t", 0}};
    for (const auto& item : cases) {
        SCOPED_TRACE(item.first == nullptr ? "<unset>" : item.first);
        if (item.first == nullptr) {
            guard.Unset();
        } else {
            guard.Set(item.first);
        }
        hccl::EnvAicpuTaskCacheConfig cfg;
        ASSERT_EQ(cfg.Parse(), HCCL_SUCCESS);
        EXPECT_EQ(cfg.GetAicpuTaskCacheEnable(), item.second);
        guard.Set("invalid");
        EXPECT_EQ(cfg.Parse(), HCCL_SUCCESS);
        EXPECT_EQ(cfg.GetAicpuTaskCacheEnable(), item.second);
    }
}

TEST(ConfigMgrTest, Ut_TaskCacheConfig_When_InvalidValue_Expect_RetryAfterCorrection)
{
    EnvGuard guard("HCCL_AICPU_TASK_CACHE_ENABLE");
    hccl::EnvAicpuTaskCacheConfig cfg;
    for (const char* value : {"yes", "2", "-1", "true false", "trueX"}) {
        guard.Set(value);
        EXPECT_EQ(cfg.Parse(), HCCL_E_PARA);
        EXPECT_EQ(cfg.GetAicpuTaskCacheEnable(), -1);
    }
    guard.Set("0");
    EXPECT_EQ(cfg.Parse(), HCCL_SUCCESS);
    EXPECT_EQ(cfg.GetAicpuTaskCacheEnable(), 0);
}

TEST_F(CollCommConfigMgrTest, Ut_AicpuConfigs_When_InitRetried_Expect_IndependentCachedValues)
{
    EnvGuard orderGuard("HCCL_AICPU_ORDER_LAUNCH_ENABLE");
    EnvGuard cacheGuard("HCCL_AICPU_TASK_CACHE_ENABLE");
    MOCKER_CPP(&hccl::EnvUbConfig::Parse).stubs().will(mockcpp::returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&hccl::HostMultiQpConfig::Parse).stubs().will(mockcpp::returnValue(HCCL_SUCCESS));
    hccl::CollCommConfigMgr configMgr;

    orderGuard.Set("invalid");
    cacheGuard.Set("1");
    EXPECT_EQ(configMgr.Init(), HCCL_E_PARA);
    EXPECT_EQ(configMgr.GetEnvAicpuTaskCacheConfig().GetAicpuTaskCacheEnable(), -1);

    orderGuard.Set("0");
    cacheGuard.Set("invalid");
    EXPECT_EQ(configMgr.Init(), HCCL_E_PARA);
    EXPECT_FALSE(configMgr.GetEnvAicpuOrderLaunchConfig().GetAicpuOrderLaunchEnable());
    EXPECT_EQ(configMgr.GetEnvAicpuTaskCacheConfig().GetAicpuTaskCacheEnable(), -1);

    cacheGuard.Set("1");
    ASSERT_EQ(configMgr.Init(), HCCL_SUCCESS);
    EXPECT_FALSE(configMgr.GetEnvAicpuOrderLaunchConfig().GetAicpuOrderLaunchEnable());
    EXPECT_EQ(configMgr.GetEnvAicpuTaskCacheConfig().GetAicpuTaskCacheEnable(), 1);

    orderGuard.Set("1");
    cacheGuard.Set("0");
    EXPECT_EQ(configMgr.Init(), HCCL_SUCCESS);
    EXPECT_FALSE(configMgr.GetEnvAicpuOrderLaunchConfig().GetAicpuOrderLaunchEnable());
    EXPECT_EQ(configMgr.GetEnvAicpuTaskCacheConfig().GetAicpuTaskCacheEnable(), 1);
}

// ==================== HCCL_LOGIC_SUPERPOD_ID ====================

TEST(ConfigMgrTest, Ut_LogicSuperPodId_When_ParseSucceeds_Expect_LogEffectiveValueOnce)
{
    EnvGuard guard("HCCL_LOGIC_SUPERPOD_ID");
    for (const char* value : {"group_A", static_cast<const char*>(nullptr), "", "EmptyString"}) {
        SCOPED_TRACE(value == nullptr ? "<unset>" : value);
        if (value == nullptr) {
            guard.Unset();
        } else {
            guard.Set(value);
        }
        hccl::EnvLogicSuperPodConfig config;
        extern s32 log_level_get_stub();
        extern void log_level_set_stub(s32 logLevel);
        const s32 originalLogLevel = log_level_get_stub();
        log_level_set_stub(DLOG_INFO);
        testing::internal::CaptureStdout();
        const HcclResult firstRet = config.Parse();
        guard.Set("group_B");
        const HcclResult cachedRet = config.Parse();
        const std::string output = testing::internal::GetCapturedStdout();
        log_level_set_stub(originalLogLevel);

        EXPECT_EQ(firstRet, HCCL_SUCCESS);
        EXPECT_EQ(cachedRet, HCCL_SUCCESS);
        const std::string expectedId = value != nullptr && std::string(value) != "EmptyString" ? value : "";
        EXPECT_EQ(config.GetLogicSuperPodId(), expectedId);
        const std::string prefix = "[HCCL_ENV] HCCL_LOGIC_SUPERPOD_ID ";
        const std::string message = expectedId.empty() ? prefix + "is not set, default value[]" :
                                                         prefix + "set by environment to [" + expectedId + "]";
        EXPECT_NE(output.find(message), std::string::npos);
        const size_t first = output.find(prefix);
        if (first != std::string::npos) {
            EXPECT_EQ(output.find(prefix, first + prefix.size()), std::string::npos);
        }
    }
}

TEST(ConfigMgrTest, Ut_LogicSuperPodId_When_Unconfigured_Expect_SuccessAndEmptyId)
{
    EnvGuard guard("HCCL_LOGIC_SUPERPOD_ID");
    for (const char* value : {static_cast<const char*>(nullptr), "", "EmptyString"}) {
        hccl::EnvLogicSuperPodConfig config;
        if (value == nullptr) {
            guard.Unset();
        } else {
            guard.Set(value);
        }
        ASSERT_EQ(config.Parse(), HCCL_SUCCESS);
        EXPECT_TRUE(config.GetLogicSuperPodId().empty());
    }
}

// 字节边界：127、128字节有效，129字节返回HCCL_E_PARA
TEST(ConfigMgrTest, Ut_LogicSuperPodId_When_LengthBoundary_Expect_128Ok129Para)
{
    EnvGuard guard("HCCL_LOGIC_SUPERPOD_ID");
    for (size_t length : {127U, 128U, 129U}) {
        SCOPED_TRACE(length);
        hccl::EnvLogicSuperPodConfig config;
        const std::string value(length, 'a');
        guard.Set(value.c_str());
        EXPECT_EQ(config.Parse(), length <= 128 ? HCCL_SUCCESS : HCCL_E_PARA);
        EXPECT_EQ(config.GetLogicSuperPodId(), length <= 128 ? value : std::string{});
    }
}

TEST(ConfigMgrTest, Ut_LogicSuperPodId_When_EnvChanged_Expect_ParseKeepsFirstSuccessfulValue)
{
    EnvGuard guard("HCCL_LOGIC_SUPERPOD_ID");
    hccl::EnvLogicSuperPodConfig config;
    const std::string logicId = " group_A ";

    guard.Set(logicId.c_str());
    ASSERT_EQ(config.Parse(), HCCL_SUCCESS);
    EXPECT_EQ(config.GetLogicSuperPodId(), logicId);

    guard.Set("group_B");
    ASSERT_EQ(config.Parse(), HCCL_SUCCESS);
    EXPECT_EQ(config.GetLogicSuperPodId(), logicId);

    guard.Set(std::string(129, 'a').c_str());
    EXPECT_EQ(config.Parse(), HCCL_SUCCESS);
    EXPECT_EQ(config.GetLogicSuperPodId(), logicId);
}

TEST(ConfigMgrTest, Ut_LogicSuperPodId_When_InitiallyEmpty_Expect_EmptyValueCached)
{
    EnvGuard guard("HCCL_LOGIC_SUPERPOD_ID");
    for (const char* value : {static_cast<const char*>(nullptr), "", "EmptyString"}) {
        hccl::EnvLogicSuperPodConfig config;
        if (value == nullptr) {
            guard.Unset();
        } else {
            guard.Set(value);
        }
        ASSERT_EQ(config.Parse(), HCCL_SUCCESS);
        guard.Set("group_A");
        EXPECT_EQ(config.Parse(), HCCL_SUCCESS);
        EXPECT_TRUE(config.GetLogicSuperPodId().empty());
    }
}

TEST(ConfigMgrTest, Ut_LogicSuperPodId_When_FirstParseFailed_Expect_CorrectedValueCanRetry)
{
    EnvGuard guard("HCCL_LOGIC_SUPERPOD_ID");
    guard.Set(std::string(129, 'a').c_str());
    hccl::EnvLogicSuperPodConfig config;
    extern s32 log_level_get_stub();
    extern void log_level_set_stub(s32 logLevel);
    const s32 originalLogLevel = log_level_get_stub();
    log_level_set_stub(DLOG_INFO);
    testing::internal::CaptureStdout();
    const HcclResult ret = config.Parse();
    const std::string output = testing::internal::GetCapturedStdout();
    log_level_set_stub(originalLogLevel);

    ASSERT_EQ(ret, HCCL_E_PARA);
    EXPECT_NE(
        output.find("[Parse][LogicSuperPodId]Invalid HCCL_LOGIC_SUPERPOD_ID env len, len is bigger than [128]."),
        std::string::npos);
    EXPECT_EQ(output.find("[HCCL_ENV] HCCL_LOGIC_SUPERPOD_ID "), std::string::npos);
    guard.Set("group_A");
    EXPECT_EQ(config.Parse(), HCCL_SUCCESS);
    EXPECT_EQ(config.GetLogicSuperPodId(), "group_A");
}

TEST(ConfigMgrTest, Ut_LogicSuperPodId_When_ConcurrentParse_Expect_SameCachedValue)
{
    EnvGuard guard("HCCL_LOGIC_SUPERPOD_ID");
    guard.Set("group_A");
    hccl::EnvLogicSuperPodConfig config;
    std::vector<HcclResult> results(8, HCCL_E_INTERNAL);
    std::vector<std::thread> threads;
    for (size_t i = 0; i < results.size(); ++i) {
        threads.emplace_back([&config, &results, i]() {
            results[i] = config.Parse();
        });
    }
    for (auto& thread : threads) {
        thread.join();
    }
    for (HcclResult result : results) {
        EXPECT_EQ(result, HCCL_SUCCESS);
    }
    EXPECT_EQ(config.GetLogicSuperPodId(), "group_A");
    guard.Set("group_B");
    EXPECT_EQ(config.Parse(), HCCL_SUCCESS);
    EXPECT_EQ(config.GetLogicSuperPodId(), "group_A");
}

// ==================== EnvField 无 parser 函数 ====================

TEST(ConfigMgrTest, Ut_EnvField_NoParser_Expect_Error)
{
    EnvGuard guard("HCOMM_TEST_NO_PARSER");
    guard.Set("123");
    EnvField<uint32_t> field("HCOMM_TEST_NO_PARSER", 0U, nullptr);
    EXPECT_NE(field.Parse(), HCCL_SUCCESS);
}

class RocePortBindingConfigTest : public testing::Test {
protected:
    void TearDown() override { GlobalMockObject::verify(); }
};

static void StubRocePortConfig(uint32_t phyId, HccnCfgKey key, std::string value, unsigned int callCount = 1)
{
    RaInfo info{NETWORK_PEER_ONLINE, phyId};
    unsigned int length = value.empty() ? 0U : static_cast<unsigned int>(value.size() + 1);
    MOCKER(RaGetHccnCfg)
        .expects(exactly(callCount))
        .with(mirror(&info, sizeof(info)), eq(key), outBoundP(value.data(), value.size() + 1), outBoundP(&length))
        .will(returnValue(0));
}

TEST_F(RocePortBindingConfigTest, ConcurrentAccessCachesPerDeviceAndReturnsCopies)
{
    RocePortBindingConfig config;
    const struct {
        const char* netPorts;
        const char* busPorts;
        std::vector<uint16_t> expectedNetPorts;
        std::vector<uint16_t> expectedBusPorts;
    } cases[] = {
        {"32,65534", "", {32, 65534}, {}},
        {"", "33,65535", {}, {33, 65535}},
        {"", "", {}, {}},
    };
    for (size_t i = 0; i < 3; ++i) {
        const uint32_t phyId = static_cast<uint32_t>(i + 1);
        StubRocePortConfig(phyId, HCCN_CFG_QP_NET_PORT_INDEX, cases[i].netPorts);
        StubRocePortConfig(phyId, HCCN_CFG_QP_BUS_PORT_INDEX, cases[i].busPorts);
    }
    for (size_t i = 0; i < 3; ++i) {
        const uint32_t phyId = static_cast<uint32_t>(i + 1);
        std::atomic<size_t> ready{0};
        auto readConfig = [&]() {
            SCOPED_TRACE(i);
            ready.fetch_add(1);
            while (ready.load() != 2) {
                std::this_thread::yield();
            }
            std::vector<uint16_t> netPorts;
            std::vector<uint16_t> busPorts;
            for (size_t pass = 0; pass < 2; ++pass) {
                ASSERT_EQ(config.Get(phyId, netPorts, busPorts), HCCL_SUCCESS);
                EXPECT_EQ(netPorts, cases[i].expectedNetPorts);
                EXPECT_EQ(busPorts, cases[i].expectedBusPorts);
                netPorts = {9};
                busPorts = {3};
            }
        };
        std::thread reader(readConfig);
        readConfig();
        reader.join();
    }
}

TEST_F(RocePortBindingConfigTest, ParsesPortListsAndLimits)
{
    std::string maxPorts = "0";
    for (unsigned int i = 1; i < 32U; ++i) {
        maxPorts += ",0";
    }
    const struct {
        std::string value;
        std::vector<uint16_t> expected;
    } cases[] = {
        {"0,1,2 \t\r\n", {0, 1, 2}},
        {" 0,+1,0x1f\r", {0, 1, 31}},
        {"010,0x10", {8, 16}},
        {maxPorts, std::vector<uint16_t>(32U, 0)},
    };
    for (const auto& tc : cases) {
        SCOPED_TRACE(tc.value);
        RocePortBindingConfig config;
        StubRocePortConfig(0, HCCN_CFG_QP_NET_PORT_INDEX, tc.value);
        StubRocePortConfig(0, HCCN_CFG_QP_BUS_PORT_INDEX, tc.value);
        std::vector<uint16_t> netPorts;
        std::vector<uint16_t> busPorts;
        ASSERT_EQ(config.Get(0, netPorts, busPorts), HCCL_SUCCESS);
        EXPECT_EQ(netPorts, tc.expected);
        EXPECT_EQ(busPorts, tc.expected);
        GlobalMockObject::verify();
    }
}

TEST_F(RocePortBindingConfigTest, PortListLimitsAndInvalidValues)
{
    std::string maxPorts = "0";
    for (unsigned int i = 1; i < 32U; ++i) {
        maxPorts += ",0";
    }
    const struct {
        HccnCfgKey key;
        std::string value;
    } cases[] = {
        {HCCN_CFG_QP_NET_PORT_INDEX, "65535"},
        {HCCN_CFG_QP_BUS_PORT_INDEX, "65536"},
        {HCCN_CFG_QP_NET_PORT_INDEX, "0,,1"},
        {HCCN_CFG_QP_NET_PORT_INDEX, "0abc,1"},
        {HCCN_CFG_QP_BUS_PORT_INDEX, "0,1abc\r"},
        {HCCN_CFG_QP_NET_PORT_INDEX, "0, \r\n"},
        {HCCN_CFG_QP_NET_PORT_INDEX, " \t\r\n"},
        {HCCN_CFG_QP_NET_PORT_INDEX, "0 ,1"},
        {HCCN_CFG_QP_NET_PORT_INDEX, "-1\r"},
        {HCCN_CFG_QP_NET_PORT_INDEX, "999999999999999999999999999999999999"},
        {HCCN_CFG_QP_NET_PORT_INDEX, maxPorts + ",0\r"},
    };
    for (const auto& tc : cases) {
        SCOPED_TRACE(tc.value);
        RocePortBindingConfig config;
        if (tc.key == HCCN_CFG_QP_BUS_PORT_INDEX) {
            StubRocePortConfig(0, HCCN_CFG_QP_NET_PORT_INDEX, "7");
        }
        StubRocePortConfig(0, tc.key, tc.value);
        std::vector<uint16_t> netPorts{1};
        std::vector<uint16_t> busPorts{2};
        EXPECT_EQ(config.Get(0, netPorts, busPorts), HCCL_E_PARA);
        EXPECT_EQ(netPorts, (std::vector<uint16_t>{1}));
        EXPECT_EQ(busPorts, (std::vector<uint16_t>{2}));
        GlobalMockObject::verify();
    }
}

TEST_F(RocePortBindingConfigTest, RejectsInvalidDeviceWithoutReading)
{
    MOCKER(RaGetHccnCfg).expects(never());
    RocePortBindingConfig config;
    std::vector<uint16_t> netPorts;
    std::vector<uint16_t> busPorts;
    EXPECT_EQ(config.Get(MAX_MODULE_DEVICE_NUM, netPorts, busPorts), HCCL_E_PARA);
    EXPECT_EQ(config.Get(UINT32_MAX, netPorts, busPorts), HCCL_E_PARA);
}

TEST_F(RocePortBindingConfigTest, FailedLoadPreservesOutputAndCanRetry)
{
    RocePortBindingConfig config;
    StubRocePortConfig(2, HCCN_CFG_QP_NET_PORT_INDEX, "7", 2);
    RaInfo info{NETWORK_PEER_ONLINE, 2};
    std::string value = "1";
    unsigned int length = static_cast<unsigned int>(value.size() + 1);
    MOCKER(RaGetHccnCfg)
        .expects(exactly(2))
        .with(
            mirror(&info, sizeof(info)), eq(HCCN_CFG_QP_BUS_PORT_INDEX), outBoundP(value.data(), value.size() + 1),
            outBoundP(&length))
        .will(returnValue(-1))
        .then(returnValue(0));

    std::vector<uint16_t> netPorts{9};
    std::vector<uint16_t> busPorts{3};
    EXPECT_EQ(config.Get(2, netPorts, busPorts), HCCL_E_PARA);
    EXPECT_EQ(netPorts, (std::vector<uint16_t>{9}));
    EXPECT_EQ(busPorts, (std::vector<uint16_t>{3}));
    ASSERT_EQ(config.Get(2, netPorts, busPorts), HCCL_SUCCESS);
    EXPECT_EQ(netPorts, (std::vector<uint16_t>{7}));
    EXPECT_EQ(busPorts, (std::vector<uint16_t>{1}));
}
