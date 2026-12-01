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
 * 重点覆盖 hccl 保序下发（order_launch.cc IsAicpuOrderLaunchEnabled）新增的
 * HCCL_CONFIG_TYPE_AICPU_ORDER_LAUNCH_ENABLE 查询项：口径与 hcomm
 * EnvAicpuOrderLaunchConfig 一致（env HCCL_AICPU_ORDER_LAUNCH_ENABLE，
 * 仅接受 1/0，未设置默认开启；infoLen 必须等于 sizeof(uint32_t)）。
 */

#include <cstdint>
#include <cstdlib>
#include <gtest/gtest.h>

#include "hccl/hccl_comm.h"

namespace {
constexpr const char* kAicpuOrderLaunchEnv = "HCCL_AICPU_ORDER_LAUNCH_ENABLE";

// 旧版 CANN/hcomm 的 hccl/hccl_comm.h 中 HcclConfigType 仅到 HCCL_CONFIG_TYPE_UDI(=4)，
// 尚无 HCCL_CONFIG_TYPE_AICPU_ORDER_LAUNCH_ENABLE。该查询项数值为 ABI 约定 5
// （与 level1_proxy_common.h 的 fallback 枚举及桩实现 switch 分支一致），
// 此处用常量保证本单测在新旧外部头文件下均可编译（生产桩代码经
// level1_proxy_common.h 的 #ifndef HCCL_COMM_H_ fallback 兼容，本测试
// 直接 include 真实头文件，fallback 被抑制，需自行兼容）。
constexpr HcclConfigType kCfgTypeAicpuOrderLaunchEnable = static_cast<HcclConfigType>(5);

/**
 * @brief 查询开关的便捷封装：以 hccl 侧真实调用口径（uint32_t 缓冲区）发起查询。
 *
 * @param infoLen 输入：传给桩的缓冲区长度（字节），用于构造长度非法场景。
 * @param out 输出：查询结果写入的 uint32_t 变量。
 * @return HcclResult 桩的返回值。
 */
HcclResult QueryAicpuOrderLaunchEnable(uint32_t infoLen, uint32_t& out)
{
    // 桩实现不校验 comm 句柄，给非空哑值即可
    HcclComm comm = reinterpret_cast<HcclComm>(static_cast<uintptr_t>(0x8));
    return HcclConfigGetInfo(comm, kCfgTypeAicpuOrderLaunchEnable, infoLen, &out);
}
} // namespace

class CommDomainManageStubTest : public testing::Test {
protected:
    /** @brief 用例前清掉开关环境变量，保证各用例互不污染。 */
    void SetUp() override { unsetenv(kAicpuOrderLaunchEnv); }
    /** @brief 用例后恢复环境，避免影响同进程后续用例。 */
    void TearDown() override { unsetenv(kAicpuOrderLaunchEnv); }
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
    HcclComm comm = reinterpret_cast<HcclComm>(static_cast<uintptr_t>(0x8));
    EXPECT_EQ(HcclConfigGetInfo(comm, kCfgTypeAicpuOrderLaunchEnable, sizeof(uint32_t), nullptr), HCCL_E_PTR);
}
