/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include <cstdlib>
#include <string>
#include <gtest/gtest.h>

#include "hccl/hccl.h"
#include "acl/acl_base.h"
#include "acl/acl_rt.h"

extern "C" {
HcclResult HcclGetRootInfo(HcclRootInfo* rootInfo);
HcclResult HcclCommInitRootInfo(uint32_t nRanks, const HcclRootInfo* rootInfo, uint32_t rank, HcclComm* comm);
HcclResult HcclCommInitRootInfoConfig(
    uint32_t nRanks, const HcclRootInfo* rootInfo, uint32_t rank, const HcclCommConfig* config, HcclComm* comm);
HcclResult HcclCommInitClusterInfo(const char* clusterInfo, uint32_t rank, HcclComm* comm);
HcclResult
HcclCommInitClusterInfoConfig(const char* clusterInfo, uint32_t rank, HcclCommConfig* config, HcclComm* comm);
HcclResult HcclCommDestroy(HcclComm comm);
aclError aclrtSetDevice(int32_t deviceId);
aclError aclrtResetDevice(int32_t deviceId);
}

/* 以下 fake 用于顶掉 level0 桩对真实建域/设备接口的依赖（-Wl,--unresolved-symbols
 * 场景下这些符号由测试自身提供，桩只验证路由分支，不校验建域结果）。 */

/** @brief 建域 fake：恒返回成功，用于隔离 level1 路由分支对真实 hcomm 的依赖。 */
HcclResult HcclCommInitClusterInfo(const char* clusterInfo, uint32_t rank, HcclComm* comm) { return HCCL_SUCCESS; }

/** @brief 带配置建域 fake：恒返回成功。 */
HcclResult HcclCommInitClusterInfoConfig(const char* clusterInfo, uint32_t rank, HcclCommConfig* config, HcclComm* comm)
{
    return HCCL_SUCCESS;
}

/** @brief 销毁通信域 fake：恒返回成功，避免用例残留 DB 句柄。 */
HcclResult HcclCommDestroy(HcclComm comm) { return HCCL_SUCCESS; }

/** @brief 设备选择 fake：恒返回 ACL_SUCCESS，桩不依赖真实设备。 */
aclError aclrtSetDevice(int32_t deviceId) { return ACL_SUCCESS; }

/** @brief 设备复位 fake：恒返回 ACL_SUCCESS。 */
aclError aclrtResetDevice(int32_t deviceId) { return ACL_SUCCESS; }

class HcclCommStubTest : public testing::Test {
protected:
    /**
     * @brief 置 HCCL_VM_LEVEL=1，使 HcclGetRootInfo 走 level1 合成分支。
     *
     * 本测试 target 未链接 RunnerDB 存储后端，进程内无设备上下文
     * （GetCurrDeviceId()==0），level1 分支据此确定性地返回 HCCL_E_INTERNAL。
     * 放行真身 libhccl 的分支依赖完整 CANN 库链，无法在本 target 中构造。
     */
    void SetUp() override { setenv("HCCL_VM_LEVEL", "1", 1); }
    /** @brief 清理 HCCL_VM_LEVEL 与 RANK_TABLE_FILE，避免泄漏到其它测试类。 */
    void TearDown() override
    {
        unsetenv("HCCL_VM_LEVEL");
        unsetenv("RANK_TABLE_FILE");
    }
};

/** @brief level1 无设备上下文时 HcclGetRootInfo 应返回 HCCL_E_INTERNAL（合成前置校验）。 */
TEST_F(HcclCommStubTest, HcclGetRootInfo_Level1NoDevice_ReturnsInternal)
{
    HcclRootInfo rootInfo = {0};
    HcclResult result = HcclGetRootInfo(&rootInfo);
    EXPECT_EQ(result, HCCL_E_INTERNAL);
}

/** @brief level1 无设备时重复调用 HcclGetRootInfo：错误码稳定、无状态残留。 */
TEST_F(HcclCommStubTest, HcclGetRootInfo_Level1NoDevice_MultipleCalls)
{
    HcclRootInfo rootInfo1 = {0};
    HcclRootInfo rootInfo2 = {0};

    EXPECT_EQ(HcclGetRootInfo(&rootInfo1), HCCL_E_INTERNAL);
    EXPECT_EQ(HcclGetRootInfo(&rootInfo2), HCCL_E_INTERNAL);
}

/** @brief HcclGetRootInfo 传空指针不应崩溃。 */
TEST_F(HcclCommStubTest, HcclGetRootInfo_NullPointer)
{
    // level1 分支先校验设备上下文再解引用 rootInfo：无设备时提前返回错误码，
    // 空指针不会被触碰。仅验证不崩溃（返回值本身由上面两个用例断言）。
    EXPECT_NO_THROW(HcclGetRootInfo(nullptr));
}

/** @brief 未设 RANK_TABLE_FILE 时调用 HcclCommInitRootInfo：仅验证不抛异常。 */
TEST_F(HcclCommStubTest, HcclCommInitRootInfo_NoEnvVar)
{
    unsetenv("RANK_TABLE_FILE");
    HcclRootInfo rootInfo = {0};
    HcclComm comm = nullptr;
    // Without RANK_TABLE_FILE set, this may fail or behave differently
    // Just test that the function can be called
    EXPECT_NO_THROW(HcclCommInitRootInfo(2, &rootInfo, 0, &comm));
}

/** @brief 设 RANK_TABLE_FILE（文件不存在）时调用 HcclCommInitRootInfo：仅验证不抛异常。 */
TEST_F(HcclCommStubTest, HcclCommInitRootInfo_WithEnvVar)
{
    setenv("RANK_TABLE_FILE", "/tmp/test_rank_table.json", 1);
    HcclRootInfo rootInfo = {0};
    HcclComm comm = nullptr;
    EXPECT_NO_THROW(HcclCommInitRootInfo(2, &rootInfo, 0, &comm));
}

/** @brief nRanks 1-8 遍历调用 HcclCommInitRootInfo：均不应抛异常。 */
TEST_F(HcclCommStubTest, HcclCommInitRootInfo_DifferentNRanks)
{
    HcclRootInfo rootInfo = {0};
    HcclComm comm = nullptr;

    for (uint32_t nRanks = 1; nRanks <= 8; nRanks++) {
        EXPECT_NO_THROW(HcclCommInitRootInfo(nRanks, &rootInfo, 0, &comm));
    }
}

/** @brief rank 0-7 遍历调用 HcclCommInitRootInfo：均不应抛异常。 */
TEST_F(HcclCommStubTest, HcclCommInitRootInfo_DifferentRanks)
{
    HcclRootInfo rootInfo = {0};
    HcclComm comm = nullptr;

    for (uint32_t rank = 0; rank < 8; rank++) {
        EXPECT_NO_THROW(HcclCommInitRootInfo(8, &rootInfo, rank, &comm));
    }
}

/** @brief 未设 RANK_TABLE_FILE 时调用 HcclCommInitRootInfoConfig：仅验证不抛异常。 */
TEST_F(HcclCommStubTest, HcclCommInitRootInfoConfig_NoEnvVar)
{
    unsetenv("RANK_TABLE_FILE");
    HcclRootInfo rootInfo = {0};
    HcclCommConfig config = {0};
    HcclComm comm = nullptr;
    EXPECT_NO_THROW(HcclCommInitRootInfoConfig(2, &rootInfo, 0, &config, &comm));
}

/** @brief 设 RANK_TABLE_FILE（文件不存在）时调用 HcclCommInitRootInfoConfig：仅验证不抛异常。 */
TEST_F(HcclCommStubTest, HcclCommInitRootInfoConfig_WithEnvVar)
{
    setenv("RANK_TABLE_FILE", "/tmp/test_rank_table.json", 1);
    HcclRootInfo rootInfo = {0};
    HcclCommConfig config = {0};
    HcclComm comm = nullptr;
    EXPECT_NO_THROW(HcclCommInitRootInfoConfig(2, &rootInfo, 0, &config, &comm));
}

/** @brief nRanks 1-8 遍历调用 HcclCommInitRootInfoConfig：均不应抛异常。 */
TEST_F(HcclCommStubTest, HcclCommInitRootInfoConfig_DifferentNRanks)
{
    HcclRootInfo rootInfo = {0};
    HcclCommConfig config = {0};
    HcclComm comm = nullptr;

    for (uint32_t nRanks = 1; nRanks <= 8; nRanks++) {
        EXPECT_NO_THROW(HcclCommInitRootInfoConfig(nRanks, &rootInfo, 0, &config, &comm));
    }
}

/** @brief rank 0-7 遍历调用 HcclCommInitRootInfoConfig：均不应抛异常。 */
TEST_F(HcclCommStubTest, HcclCommInitRootInfoConfig_DifferentRanks)
{
    HcclRootInfo rootInfo = {0};
    HcclCommConfig config = {0};
    HcclComm comm = nullptr;

    for (uint32_t rank = 0; rank < 8; rank++) {
        EXPECT_NO_THROW(HcclCommInitRootInfoConfig(8, &rootInfo, rank, &config, &comm));
    }
}

/** @brief nRanks 边界值（1 与 1024）调用 HcclCommInitRootInfo：不应抛异常。 */
TEST_F(HcclCommStubTest, HcclCommInitRootInfo_BoundaryValues)
{
    HcclRootInfo rootInfo = {0};
    HcclComm comm = nullptr;

    // Test with nRanks = 1
    EXPECT_NO_THROW(HcclCommInitRootInfo(1, &rootInfo, 0, &comm));

    // Test with larger nRanks
    EXPECT_NO_THROW(HcclCommInitRootInfo(1024, &rootInfo, 0, &comm));
}

// level1 路由回归: 拓扑探测放行改造后, HcclCommInitRootInfo[Config] 仅 estimate 模式
// 走 RANK_TABLE_FILE 静态建域, level1 漏配分支会误入真实 hcomm 探测(合成 rootinfo
// 127.0.1.1 导致 connect 拒绝/超时)。本组用例验证 level1 必须回到静态建域路径。
// 清空 LD_LIBRARY_PATH 使放行分支的 dlopen("libhccl.so") 兜底确定性失败,
// 修复前放行分支返回 HCCL_E_NOT_SUPPORT, 与静态分支错误码可区分。
class Level1RootInfoRoutingTest : public testing::Test {
protected:
    /** @brief 备份并清空 LD_LIBRARY_PATH, 置 HCCL_VM_LEVEL=1, 清 RANK_TABLE_FILE。 */
    void SetUp() override
    {
        const char* oldLdPath = std::getenv("LD_LIBRARY_PATH");
        if (oldLdPath != nullptr) {
            m_savedLdPath = oldLdPath;
            m_hadLdPath = true;
        }
        unsetenv("LD_LIBRARY_PATH");
        setenv("HCCL_VM_LEVEL", "1", 1);
        unsetenv("RANK_TABLE_FILE");
    }

    /** @brief 恢复 LD_LIBRARY_PATH, 清理 HCCL_VM_LEVEL 与 RANK_TABLE_FILE。 */
    void TearDown() override
    {
        if (m_hadLdPath) {
            setenv("LD_LIBRARY_PATH", m_savedLdPath.c_str(), 1);
        } else {
            unsetenv("LD_LIBRARY_PATH");
        }
        unsetenv("HCCL_VM_LEVEL");
        unsetenv("RANK_TABLE_FILE");
    }

    std::string m_savedLdPath;
    bool m_hadLdPath = false;
};

/** @brief level1 未设 RANK_TABLE_FILE: 应走静态建域分支报 HCCL_E_INTERNAL, 而非放行真实 hcomm。 */
TEST_F(Level1RootInfoRoutingTest, RootInfo_NoRankTableFile_ReturnsInternal)
{
    HcclRootInfo rootInfo = {0};
    HcclComm comm = nullptr;
    EXPECT_EQ(HcclCommInitRootInfo(2, &rootInfo, 0, &comm), HCCL_E_INTERNAL);
}

/** @brief level1 未设 RANK_TABLE_FILE(Config 版): 应走静态建域分支报 HCCL_E_INTERNAL。 */
TEST_F(Level1RootInfoRoutingTest, RootInfoConfig_NoRankTableFile_ReturnsInternal)
{
    HcclRootInfo rootInfo = {0};
    HcclCommConfig config = {0};
    HcclComm comm = nullptr;
    EXPECT_EQ(HcclCommInitRootInfoConfig(2, &rootInfo, 0, &config, &comm), HCCL_E_INTERNAL);
}

/** @brief level1 ranktable 文件不存在: 应进入 CreateLevel1Communicator 的加载失败路径(HCCL_E_OPEN_FILE_FAILURE)。 */
TEST_F(Level1RootInfoRoutingTest, RootInfo_InvalidRankTableFile_ReturnsOpenFileFailure)
{
    setenv("RANK_TABLE_FILE", "/tmp/opencode/nonexistent_ranktable_level1.json", 1);
    HcclRootInfo rootInfo = {0};
    HcclComm comm = nullptr;
    EXPECT_EQ(HcclCommInitRootInfo(2, &rootInfo, 0, &comm), HCCL_E_OPEN_FILE_FAILURE);
}

/** @brief level1 ranktable 文件不存在(Config 版): 应进入 CreateLevel1Communicator 的加载失败路径。 */
TEST_F(Level1RootInfoRoutingTest, RootInfoConfig_InvalidRankTableFile_ReturnsOpenFileFailure)
{
    setenv("RANK_TABLE_FILE", "/tmp/opencode/nonexistent_ranktable_level1.json", 1);
    HcclRootInfo rootInfo = {0};
    HcclCommConfig config = {0};
    HcclComm comm = nullptr;
    EXPECT_EQ(HcclCommInitRootInfoConfig(2, &rootInfo, 0, &config, &comm), HCCL_E_OPEN_FILE_FAILURE);
}
