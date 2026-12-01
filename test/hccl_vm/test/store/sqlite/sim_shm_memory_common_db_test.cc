/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// 文件职责：AcquireDevPtrInNoHostProcess 在"DB 行残留但共享内存已被 unlink"时的
// 失败路径回归（依赖 sqlite fixture，故归入 test/store/sqlite/）。
// 背景：runner 加载上一轮 dump 的任务时，属主进程已退出、shm 被 ShmClose 删除；
// 此时 AcquireMemByName 返回 NULL，解析函数必须返回 nullptr，而不能返回
// NULL+offset 的非空野指针（会骗过调用方判空，memcpy 时段错误）。

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <gtest/gtest.h>
#include <unistd.h>

#include "runtime_state/db_sim_runner_ops.h"
#include "sqlite/simulation_storage_test_helper.h"
#include "store_sim_memory_manager.h"
#include "store_sim_resource_root.h"
#include "store_sim_shm_memory_common.h"

namespace {
constexpr const char* kTestRoot = "/tmp/sim_shm_memory_common_db_test";
constexpr const char* kAliveMemName = "/ShmMemCommonDbUtAlive";
constexpr const char* kGoneMemName = "/ShmMemCommonDbUtGone";
constexpr uint64_t kDevBase = 0x10000000;
constexpr uint64_t kDevOffset = 128;
constexpr size_t kMemSize = 4096;

// 登记一条指向指定 shm 名的 DEV 型虚存块（只写 DB 行，不创建 shm 本身）。
// 返回虚存块主键；任一行插入失败返回 0。
uint64_t InsertDevMemRows(const char* memName)
{
    sim::runtime::PhyMemBlock phyMem{};
    phyMem.device_id = 0;
    std::strncpy(phyMem.name, memName, sizeof(phyMem.name) - 1);
    phyMem.size = kMemSize;
    phyMem.type = 0;
    phyMem.ref_count = 1;
    uint64_t phyMemId = runnerdb_test::InsertRecord(phyMem);
    if (phyMemId == 0) {
        return 0;
    }
    sim::runtime::VirtualMemBlock virMem{};
    virMem.start_ptr = kDevBase;
    virMem.size = kMemSize;
    virMem.phy_mem_id = phyMemId;
    virMem.owner_pid = static_cast<uint64_t>(getpid());
    virMem.src_type = static_cast<uint8_t>(sim::runtime::VIR_MEM_TYPE_DEV);
    return runnerdb_test::InsertRecord(virMem);
}
} // namespace

class ShmMemoryCommonDbTest : public testing::Test {
protected:
    // 重建干净 DB 会话与隔离的 shm 根目录，避免用例间/与真实进程目录串扰。
    void SetUp() override
    {
        setenv("HCCL_VM_RESOURCE_ROOT", kTestRoot, 1);
        (void)runnerdb_test::ResetTestSession(
            "/tmp/test_sim_shm_memory_common.db", "/tmp/test_sim_shm_memory_common_op.db");
        ASSERT_TRUE(sim::SimResourceRoot::GetInstance().Init());
    }

    // 释放本夹具创建的 shm、重建会话并清理根目录。
    void TearDown() override
    {
        sim::MemoryManager::GetInstance().FreeMemByName(kAliveMemName);
        (void)runnerdb_test::ResetTestSession(
            "/tmp/test_sim_shm_memory_common.db", "/tmp/test_sim_shm_memory_common_op.db");
        std::error_code ec;
        std::filesystem::remove_all(kTestRoot, ec);
    }
};

// 正向对照：shm 存在时应返回 base+offset 映射地址且可读回写入内容。
// 用于证明夹具确实走到 AcquireMemByName 一步（而非 DB 行缺失提前返回）。
TEST_F(ShmMemoryCommonDbTest, AcquireDevPtrInNoHostProcess_ShmAlive_ReturnsMappedAddr)
{
    void* shm = sim::MemoryManager::GetInstance().AllocMemByName(kAliveMemName, kMemSize);
    ASSERT_NE(shm, nullptr);
    static_cast<uint8_t*>(shm)[kDevOffset] = 0x5a;
    ASSERT_NE(InsertDevMemRows(kAliveMemName), 0U);

    sim::runtime::PhyMemBlock phyMem{};
    void* addr = sim::AcquireDevPtrInNoHostProcess(
        reinterpret_cast<void*>(static_cast<uintptr_t>(kDevBase + kDevOffset)), phyMem);
    ASSERT_NE(addr, nullptr);
    EXPECT_EQ(static_cast<uint8_t*>(addr)[0], 0x5a);
    sim::ReleaseInNoHostProcess(phyMem);
}

// 崩溃场景回归：DB 行残留但 shm 已附属主进程退出被 unlink（此处从未创建）。
// 必须返回 nullptr；修复前返回 NULL+offset 的非空野指针（如 0x80）。
TEST_F(ShmMemoryCommonDbTest, AcquireDevPtrInNoHostProcess_ShmGone_ReturnsNull)
{
    ASSERT_NE(InsertDevMemRows(kGoneMemName), 0U);

    sim::runtime::PhyMemBlock phyMem{};
    void* addr = sim::AcquireDevPtrInNoHostProcess(
        reinterpret_cast<void*>(static_cast<uintptr_t>(kDevBase + kDevOffset)), phyMem);
    EXPECT_EQ(addr, nullptr);
}
