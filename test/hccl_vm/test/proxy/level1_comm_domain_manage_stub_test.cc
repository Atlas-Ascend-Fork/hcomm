/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * Description: level1 通信域管理桩 HcclConfigGetInfo 单测。
 *
 * 重点覆盖 hccl 保序下发（order_launch.cc IsAicpuOrderLaunchEnabled）、AI CPU 任务缓存
 * （op_common.cc GetAicpuTaskCacheEnable）与算子重执行（op_common.cc CanSupportOpRetry）
 * 新增的三个查询项：
 *  - HCCL_CONFIG_TYPE_AICPU_ORDER_LAUNCH_ENABLE：口径与 hcomm EnvAicpuOrderLaunchConfig
 *    一致（env HCCL_AICPU_ORDER_LAUNCH_ENABLE，仅接受 1/0，未设置默认开启；
 *    infoLen 必须等于 sizeof(uint32_t)）；
 *  - HCCL_CONFIG_TYPE_AICPU_TASK_CACHE_ENABLE：口径与 hcomm EnvAicpuTaskCacheConfig
 *    一致（env HCCL_AICPU_TASK_CACHE_ENABLE，三态 1/0/-1，接受 true/false/1/0、
 *    大小写与首尾空白不敏感，未设置或非法为 -1；infoLen 必须等于 sizeof(int32_t)）；
 *  - HCCL_CONFIG_TYPE_OP_RETRY_ENABLE_EFFECTIVE：模拟器不支持算子重执行，固定返回 0
 *    （不使能）；infoLen 必须等于 sizeof(uint32_t)。
 */

#include <cstdint>
#include <cstdlib>
#include <gtest/gtest.h>

#include "hccl/hccl_comm.h"

namespace {
constexpr const char* kAicpuOrderLaunchEnv = "HCCL_AICPU_ORDER_LAUNCH_ENABLE";
constexpr const char* kAicpuTaskCacheEnv = "HCCL_AICPU_TASK_CACHE_ENABLE";

// 哑通信域句柄：桩实现不使用 comm，仅需非空以通过入参校验
constexpr uintptr_t kDummyCommHandle = 0x8;

// HCCL_CONFIG_TYPE_OP_RETRY_ENABLE_EFFECTIVE 为算子重执行特性新增，枚举名在部分配套
// CANN/hcomm 包的 hccl_comm.h 中尚未收录，ABI 约定数值 7（与桩实现文件头常量一致）。
// 此处用常量保证本单测在新旧外部头文件下均可编译；待配套包收录枚举名后改用枚举名并删除本常量。
constexpr HcclConfigType kCfgTypeOpRetryEnableEffective = static_cast<HcclConfigType>(7);

/**
 * @brief 查询保序下发开关的便捷封装：以 hccl 侧真实调用口径（uint32_t 缓冲区）发起查询。
 *
 * @param infoLen 输入：传给桩的缓冲区长度（字节），用于构造长度非法场景。
 * @param out 输出：查询结果写入的 uint32_t 变量。
 * @return HcclResult 桩的返回值。
 */
HcclResult QueryAicpuOrderLaunchEnable(uint32_t infoLen, uint32_t& out)
{
    // 桩实现不校验 comm 句柄，给非空哑值即可
    HcclComm comm = reinterpret_cast<HcclComm>(kDummyCommHandle);
    return HcclConfigGetInfo(comm, HCCL_CONFIG_TYPE_AICPU_ORDER_LAUNCH_ENABLE, infoLen, &out);
}

/**
 * @brief 查询 AI CPU 任务缓存开关的便捷封装：以 hccl 侧真实调用口径（int32_t 缓冲区）发起查询。
 *
 * @param infoLen 输入：传给桩的缓冲区长度（字节），用于构造长度非法场景。
 * @param out 输出：查询结果写入的 int32_t 变量。
 * @return HcclResult 桩的返回值。
 */
HcclResult QueryAicpuTaskCacheEnable(uint32_t infoLen, int32_t& out)
{
    HcclComm comm = reinterpret_cast<HcclComm>(kDummyCommHandle);
    return HcclConfigGetInfo(comm, HCCL_CONFIG_TYPE_AICPU_TASK_CACHE_ENABLE, infoLen, &out);
}

/**
 * @brief 查询算子重执行最终生效使能状态的便捷封装：以 hccl 侧真实调用口径（uint32_t 缓冲区）发起查询。
 *
 * @param infoLen 输入：传给桩的缓冲区长度（字节），用于构造长度非法场景。
 * @param out 输出：查询结果写入的 uint32_t 变量。
 * @return HcclResult 桩的返回值。
 */
HcclResult QueryOpRetryEnableEffective(uint32_t infoLen, uint32_t& out)
{
    HcclComm comm = reinterpret_cast<HcclComm>(kDummyCommHandle);
    return HcclConfigGetInfo(comm, kCfgTypeOpRetryEnableEffective, infoLen, &out);
}
} // namespace

class CommDomainManageStubTest : public testing::Test {
protected:
    /** @brief 用例前清掉两个开关环境变量，保证各用例互不污染。 */
    void SetUp() override
    {
        unsetenv(kAicpuOrderLaunchEnv);
        unsetenv(kAicpuTaskCacheEnv);
    }
    /** @brief 用例后恢复环境，避免影响同进程后续用例。 */
    void TearDown() override
    {
        unsetenv(kAicpuOrderLaunchEnv);
        unsetenv(kAicpuTaskCacheEnv);
    }
};

/** @brief 未设置环境变量：按 hcomm 默认值返回开启（1）。 */
TEST_F(CommDomainManageStubTest, AicpuOrderLaunchEnable_EnvNotSet_ReturnsDefaultEnable)
{
    uint32_t enable = 0;
    EXPECT_EQ(QueryAicpuOrderLaunchEnable(sizeof(uint32_t), enable), HCCL_SUCCESS);
    EXPECT_EQ(enable, 1U);
}

/** @brief 环境变量为 "1"：返回开启（1）。 */
TEST_F(CommDomainManageStubTest, AicpuOrderLaunchEnable_EnvSetOne_ReturnsEnable)
{
    ASSERT_EQ(setenv(kAicpuOrderLaunchEnv, "1", 1), 0);
    uint32_t enable = 0;
    EXPECT_EQ(QueryAicpuOrderLaunchEnable(sizeof(uint32_t), enable), HCCL_SUCCESS);
    EXPECT_EQ(enable, 1U);
}

/** @brief 环境变量为 "0"：返回关闭（0）。 */
TEST_F(CommDomainManageStubTest, AicpuOrderLaunchEnable_EnvSetZero_ReturnsDisable)
{
    ASSERT_EQ(setenv(kAicpuOrderLaunchEnv, "0", 1), 0);
    uint32_t enable = 1;
    EXPECT_EQ(QueryAicpuOrderLaunchEnable(sizeof(uint32_t), enable), HCCL_SUCCESS);
    EXPECT_EQ(enable, 0U);
}

/** @brief 非法取值（非 1/0）：打 WARNING 并回落默认开启，与既有 env 查询项口径一致。 */
TEST_F(CommDomainManageStubTest, AicpuOrderLaunchEnable_EnvInvalid_FallsBackToDefaultEnable)
{
    // hcomm StrToBool 仅接受 1/0；桩按既有 env 查询项口径对非法值打 WARNING 并回落默认开启
    for (const char* value : {"2", "true", "false", ""}) {
        ASSERT_EQ(setenv(kAicpuOrderLaunchEnv, value, 1), 0);
        uint32_t enable = 0;
        EXPECT_EQ(QueryAicpuOrderLaunchEnable(sizeof(uint32_t), enable), HCCL_SUCCESS) << "value=" << value;
        EXPECT_EQ(enable, 1U) << "value=" << value;
    }
}

/** @brief infoLen 与 sizeof(uint32_t) 不符：返回 HCCL_E_PARA（同 hcomm 真实实现的严格等长校验）。 */
TEST_F(CommDomainManageStubTest, AicpuOrderLaunchEnable_InfoLenMismatch_ReturnsPara)
{
    uint32_t enable = 0;
    EXPECT_EQ(QueryAicpuOrderLaunchEnable(sizeof(uint32_t) - 1, enable), HCCL_E_PARA);
    EXPECT_EQ(QueryAicpuOrderLaunchEnable(sizeof(uint32_t) + 1, enable), HCCL_E_PARA);
}

/** @brief info 为空指针：返回 HCCL_E_PTR。 */
TEST_F(CommDomainManageStubTest, AicpuOrderLaunchEnable_NullInfo_ReturnsPtr)
{
    HcclComm comm = reinterpret_cast<HcclComm>(kDummyCommHandle);
    EXPECT_EQ(
        HcclConfigGetInfo(comm, HCCL_CONFIG_TYPE_AICPU_ORDER_LAUNCH_ENABLE, sizeof(uint32_t), nullptr), HCCL_E_PTR);
}

/**
 * @brief AI CPU 任务缓存三态开关未配置（env 未设置）：返回 -1，
 *        即由 hccl 侧沿用 HCCL_OP_EXPANSION_MODE 推出的缓存开关。
 */
TEST_F(CommDomainManageStubTest, AicpuTaskCacheEnable_EnvNotSet_ReturnsUnset)
{
    int32_t enable = 0;
    EXPECT_EQ(QueryAicpuTaskCacheEnable(sizeof(int32_t), enable), HCCL_SUCCESS);
    EXPECT_EQ(enable, -1);
}

/** @brief 取值为 1/true（含大小写与首尾空白）：返回开启（1），同 hcomm ParseAicpuTaskCacheEnable。 */
TEST_F(CommDomainManageStubTest, AicpuTaskCacheEnable_EnvEnabledVariants_ReturnsOne)
{
    for (const char* value : {"1", "true", "TRUE", "True", " 1 ", "\ttrue\n"}) {
        ASSERT_EQ(setenv(kAicpuTaskCacheEnv, value, 1), 0);
        int32_t enable = -1;
        EXPECT_EQ(QueryAicpuTaskCacheEnable(sizeof(int32_t), enable), HCCL_SUCCESS) << "value=[" << value << "]";
        EXPECT_EQ(enable, 1) << "value=[" << value << "]";
    }
}

/** @brief 取值为 0/false（含大小写与首尾空白）：返回关闭（0）。 */
TEST_F(CommDomainManageStubTest, AicpuTaskCacheEnable_EnvDisabledVariants_ReturnsZero)
{
    for (const char* value : {"0", "false", "FALSE", "False", " 0 "}) {
        ASSERT_EQ(setenv(kAicpuTaskCacheEnv, value, 1), 0);
        int32_t enable = 1;
        EXPECT_EQ(QueryAicpuTaskCacheEnable(sizeof(int32_t), enable), HCCL_SUCCESS) << "value=[" << value << "]";
        EXPECT_EQ(enable, 0) << "value=[" << value << "]";
    }
}

/**
 * @brief 非法取值或纯空白：打 WARNING 并按未配置（-1）处理，
 *        与 hcomm 的 RangeValidator 拒绝非法值后保持未配置状态一致。
 */
TEST_F(CommDomainManageStubTest, AicpuTaskCacheEnable_EnvInvalid_ReturnsUnset)
{
    for (const char* value : {"2", "-1", "yes", "", "   "}) {
        ASSERT_EQ(setenv(kAicpuTaskCacheEnv, value, 1), 0);
        int32_t enable = 1;
        EXPECT_EQ(QueryAicpuTaskCacheEnable(sizeof(int32_t), enable), HCCL_SUCCESS) << "value=[" << value << "]";
        EXPECT_EQ(enable, -1) << "value=[" << value << "]";
    }
}

/** @brief infoLen 与 sizeof(int32_t) 不符：返回 HCCL_E_PARA（同 hcomm 真实实现的严格等长校验）。 */
TEST_F(CommDomainManageStubTest, AicpuTaskCacheEnable_InfoLenMismatch_ReturnsPara)
{
    int32_t enable = 0;
    EXPECT_EQ(QueryAicpuTaskCacheEnable(sizeof(int32_t) - 1, enable), HCCL_E_PARA);
    EXPECT_EQ(QueryAicpuTaskCacheEnable(sizeof(int32_t) + 1, enable), HCCL_E_PARA);
}

/** @brief info 为空指针：返回 HCCL_E_PTR。 */
TEST_F(CommDomainManageStubTest, AicpuTaskCacheEnable_NullInfo_ReturnsPtr)
{
    HcclComm comm = reinterpret_cast<HcclComm>(kDummyCommHandle);
    EXPECT_EQ(HcclConfigGetInfo(comm, HCCL_CONFIG_TYPE_AICPU_TASK_CACHE_ENABLE, sizeof(int32_t), nullptr), HCCL_E_PTR);
}

/**
 * @brief 算子重执行最终生效使能状态：模拟器不支持重执行，固定返回 0（不使能），
 *        hccl 侧 CanSupportOpRetry 据此走 COMM_RETRY_DISABLED 分支回退原始下发流程。
 */
TEST_F(CommDomainManageStubTest, OpRetryEnableEffective_ReturnsDisabled)
{
    uint32_t enable = 1;
    EXPECT_EQ(QueryOpRetryEnableEffective(sizeof(uint32_t), enable), HCCL_SUCCESS);
    EXPECT_EQ(enable, 0U);
}

/** @brief infoLen 与 sizeof(uint32_t) 不符：返回 HCCL_E_PARA（同 hcomm 真实实现的严格等长校验）。 */
TEST_F(CommDomainManageStubTest, OpRetryEnableEffective_InfoLenMismatch_ReturnsPara)
{
    uint32_t enable = 0;
    EXPECT_EQ(QueryOpRetryEnableEffective(sizeof(uint32_t) - 1, enable), HCCL_E_PARA);
    EXPECT_EQ(QueryOpRetryEnableEffective(sizeof(uint32_t) + 1, enable), HCCL_E_PARA);
}

/** @brief info 为空指针：返回 HCCL_E_PTR。 */
TEST_F(CommDomainManageStubTest, OpRetryEnableEffective_NullInfo_ReturnsPtr)
{
    HcclComm comm = reinterpret_cast<HcclComm>(kDummyCommHandle);
    EXPECT_EQ(HcclConfigGetInfo(comm, kCfgTypeOpRetryEnableEffective, sizeof(uint32_t), nullptr), HCCL_E_PTR);
}
