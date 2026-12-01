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

HcclResult HcclCommInitClusterInfo(const char* clusterInfo, uint32_t rank, HcclComm* comm) { return HCCL_SUCCESS; }

HcclResult HcclCommInitClusterInfoConfig(const char* clusterInfo, uint32_t rank, HcclCommConfig* config, HcclComm* comm)
{
    return HCCL_SUCCESS;
}

HcclResult HcclCommDestroy(HcclComm comm) { return HCCL_SUCCESS; }

aclError aclrtSetDevice(int32_t deviceId) { return ACL_SUCCESS; }

aclError aclrtResetDevice(int32_t deviceId) { return ACL_SUCCESS; }

class HcclCommStubTest : public testing::Test {
protected:
    void SetUp() override {}
    void TearDown() override { unsetenv("RANK_TABLE_FILE"); }
};

TEST_F(HcclCommStubTest, HcclGetRootInfo_BasicCall)
{
    HcclRootInfo rootInfo = {0};
    HcclResult result = HcclGetRootInfo(&rootInfo);
    EXPECT_EQ(result, HCCL_SUCCESS);
}

TEST_F(HcclCommStubTest, HcclGetRootInfo_MultipleCalls)
{
    HcclRootInfo rootInfo1 = {0};
    HcclRootInfo rootInfo2 = {0};

    EXPECT_EQ(HcclGetRootInfo(&rootInfo1), HCCL_SUCCESS);
    EXPECT_EQ(HcclGetRootInfo(&rootInfo2), HCCL_SUCCESS);
}

TEST_F(HcclCommStubTest, HcclGetRootInfo_NullPointer)
{
    // This should not crash, but behavior is undefined
    // We just test that it doesn't throw
    EXPECT_NO_THROW(HcclGetRootInfo(nullptr));
}

TEST_F(HcclCommStubTest, HcclCommInitRootInfo_NoEnvVar)
{
    unsetenv("RANK_TABLE_FILE");
    HcclRootInfo rootInfo = {0};
    HcclComm comm = nullptr;
    // Without RANK_TABLE_FILE set, this may fail or behave differently
    // Just test that the function can be called
    EXPECT_NO_THROW(HcclCommInitRootInfo(2, &rootInfo, 0, &comm));
}

TEST_F(HcclCommStubTest, HcclCommInitRootInfo_WithEnvVar)
{
    setenv("RANK_TABLE_FILE", "/tmp/test_rank_table.json", 1);
    HcclRootInfo rootInfo = {0};
    HcclComm comm = nullptr;
    EXPECT_NO_THROW(HcclCommInitRootInfo(2, &rootInfo, 0, &comm));
}

TEST_F(HcclCommStubTest, HcclCommInitRootInfo_DifferentNRanks)
{
    HcclRootInfo rootInfo = {0};
    HcclComm comm = nullptr;

    for (uint32_t nRanks = 1; nRanks <= 8; nRanks++) {
        EXPECT_NO_THROW(HcclCommInitRootInfo(nRanks, &rootInfo, 0, &comm));
    }
}

TEST_F(HcclCommStubTest, HcclCommInitRootInfo_DifferentRanks)
{
    HcclRootInfo rootInfo = {0};
    HcclComm comm = nullptr;

    for (uint32_t rank = 0; rank < 8; rank++) {
        EXPECT_NO_THROW(HcclCommInitRootInfo(8, &rootInfo, rank, &comm));
    }
}

TEST_F(HcclCommStubTest, HcclCommInitRootInfoConfig_NoEnvVar)
{
    unsetenv("RANK_TABLE_FILE");
    HcclRootInfo rootInfo = {0};
    HcclCommConfig config = {0};
    HcclComm comm = nullptr;
    EXPECT_NO_THROW(HcclCommInitRootInfoConfig(2, &rootInfo, 0, &config, &comm));
}

TEST_F(HcclCommStubTest, HcclCommInitRootInfoConfig_WithEnvVar)
{
    setenv("RANK_TABLE_FILE", "/tmp/test_rank_table.json", 1);
    HcclRootInfo rootInfo = {0};
    HcclCommConfig config = {0};
    HcclComm comm = nullptr;
    EXPECT_NO_THROW(HcclCommInitRootInfoConfig(2, &rootInfo, 0, &config, &comm));
}

TEST_F(HcclCommStubTest, HcclCommInitRootInfoConfig_DifferentNRanks)
{
    HcclRootInfo rootInfo = {0};
    HcclCommConfig config = {0};
    HcclComm comm = nullptr;

    for (uint32_t nRanks = 1; nRanks <= 8; nRanks++) {
        EXPECT_NO_THROW(HcclCommInitRootInfoConfig(nRanks, &rootInfo, 0, &config, &comm));
    }
}

TEST_F(HcclCommStubTest, HcclCommInitRootInfoConfig_DifferentRanks)
{
    HcclRootInfo rootInfo = {0};
    HcclCommConfig config = {0};
    HcclComm comm = nullptr;

    for (uint32_t rank = 0; rank < 8; rank++) {
        EXPECT_NO_THROW(HcclCommInitRootInfoConfig(8, &rootInfo, rank, &config, &comm));
    }
}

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
