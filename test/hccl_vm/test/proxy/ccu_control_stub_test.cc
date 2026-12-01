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
#include <cstring>
#include <string>

#include <gtest/gtest.h>

#include "ccu/ccu_res.h"
#include "ccu_level1_res.h"
#include "hccl/hccl_ccu_res.h"
#include "hccl/hccl_comm.h"
#include "runtime_state/db_sim_runner_ops.h"
#include "runtime_state/sim_models.h"
#include "simulation_storage_test_helper.h"

namespace HcclSim {
namespace DpuSim {
    /** @brief 测试用 DPU 清理空实现，隔离与 CCU 销域无关的资源。 */
    void DpuCleanupByCommId(uint64_t commId) { (void)commId; }
} // namespace DpuSim
} // namespace HcclSim

namespace {

/** @brief 保存并恢复算子展开模式环境变量，避免测试间相互污染。 */
class OpExpansionModeGuard {
public:
    /**
     * @brief 设置本次测试的展开模式。
     * @param value 输入：HCCL_OP_EXPANSION_MODE 的目标值。
     */
    explicit OpExpansionModeGuard(const char* value)
    {
        const char* current = std::getenv("HCCL_OP_EXPANSION_MODE");
        hadPrevious_ = (current != nullptr);
        if (hadPrevious_) {
            previous_ = current;
        }
        EXPECT_EQ(setenv("HCCL_OP_EXPANSION_MODE", value, 1), 0);
    }

    /** @brief 恢复进入测试前的展开模式环境变量。 */
    ~OpExpansionModeGuard()
    {
        if (hadPrevious_) {
            (void)setenv("HCCL_OP_EXPANSION_MODE", previous_.c_str(), 1);
        } else {
            (void)unsetenv("HCCL_OP_EXPANSION_MODE");
        }
    }

private:
    std::string previous_;
    bool hadPrevious_;
};

/** @brief 在测试期间启用 level1，并在析构时恢复原有环境变量。 */
class Level1ModeGuard {
public:
    /** @brief 保存 HCCL_VM_LEVEL 原值并设置为 level1。 */
    Level1ModeGuard()
    {
        const char* current = std::getenv("HCCL_VM_LEVEL");
        hadPrevious_ = (current != nullptr);
        if (hadPrevious_) {
            previous_ = current;
        }
        EXPECT_EQ(setenv("HCCL_VM_LEVEL", "1", 1), 0);
    }

    /** @brief 恢复进入测试前的 HCCL_VM_LEVEL。 */
    ~Level1ModeGuard()
    {
        if (hadPrevious_) {
            (void)setenv("HCCL_VM_LEVEL", previous_.c_str(), 1);
        } else {
            (void)unsetenv("HCCL_VM_LEVEL");
        }
    }

private:
    std::string previous_;
    bool hadPrevious_;
};

/** @brief 构造仅供桩索引使用、不会被解引用的通信域哑句柄。 */
HcclComm DummyComm(uint64_t id) { return reinterpret_cast<HcclComm>(static_cast<uintptr_t>(id)); }

/** @brief 为需要通信域配置的测试准备独立 SQLite 会话，并在析构时清理。 */
class TestStorageGuard {
public:
    /**
     * @brief 建立以测试标签区分的临时存储会话。
     * @param tag 输入：测试场景标签，用于避免数据库文件冲突。
     */
    explicit TestStorageGuard(const std::string& tag)
        : runnerPath_("/tmp/opencode/ccu_control_" + tag + "_runner.db"),
          opDataPath_("/tmp/opencode/ccu_control_" + tag + "_op.db")
    {}

    /** @brief 初始化存储会话；成功返回 true。 */
    bool Open() { return runnerdb_test::ResetTestSession(runnerPath_, opDataPath_); }

    /** @brief 关闭会话并删除临时数据库文件。 */
    ~TestStorageGuard() { runnerdb_test::CleanUpDatabases(runnerPath_, opDataPath_); }

private:
    std::string runnerPath_;
    std::string opDataPath_;
};

/**
 * @brief 插入单 rank 通信域配置记录。
 * @param mode 输入：建域时冻结的算子展开模式。
 * @return 成功返回通信域 ID，失败返回 0。
 */
uint64_t InsertCommunicator(HcclOpExpansionMode mode)
{
    sim::runtime::Communicator record{};
    record.id = 0;
    record.rank_size = 1;
    record.rank_id = 0;
    record.op_expansion_mode = static_cast<uint8_t>(mode);
    std::strncpy(record.comm_id, "ccu_control_test", sizeof(record.comm_id) - 1);
    const auto inserted = sim::runtime::Db::Add<sim::runtime::Communicator>(record);
    return inserted.ok() && inserted.value.has_value() ? inserted.value->value : 0;
}

} // namespace

/** @brief 验证未绑定通信域在 CCU_SCHED 下首次查询会创建自有实例。 */
TEST(CcuControlStubTest, FirstQueryCreatesOwnInstance)
{
    OpExpansionModeGuard mode("CCU_SCHED");
    CcuInsHandle insHandle = 0;
    uint32_t insNum = 0;

    ASSERT_EQ(HcclCommQueryCcuIns(DummyComm(0x1001), &insHandle, &insNum), HCCL_SUCCESS);
    EXPECT_NE(insHandle, 0U);
    EXPECT_EQ(insNum, 1U);
}

/** @brief 验证同一通信域的重复查询不会重复创建自有实例。 */
TEST(CcuControlStubTest, RepeatedQueryReturnsSameOwnInstance)
{
    OpExpansionModeGuard mode("CCU_MS");
    const HcclComm comm = DummyComm(0x1002);
    CcuInsHandle firstHandle = 0;
    CcuInsHandle secondHandle = 0;
    uint32_t insNum = 0;

    ASSERT_EQ(HcclCommQueryCcuIns(comm, &firstHandle, &insNum), HCCL_SUCCESS);
    ASSERT_EQ(HcclCommQueryCcuIns(comm, &secondHandle, &insNum), HCCL_SUCCESS);
    EXPECT_EQ(secondHandle, firstHandle);
    EXPECT_EQ(insNum, 1U);
}

/** @brief 验证非 CCU 展开模式不会创建自有实例，并保持 hcomm 的 UNAVAIL 语义。 */
TEST(CcuControlStubTest, NonCcuModeReturnsUnavail)
{
    OpExpansionModeGuard mode("AI_CPU");
    CcuInsHandle insHandle = 0;
    uint32_t insNum = 0;

    EXPECT_EQ(HcclCommQueryCcuIns(DummyComm(0x1003), &insHandle, &insNum), HCCL_E_UNAVAIL);
    EXPECT_EQ(insHandle, 0U);
    EXPECT_EQ(insNum, 0U);
}

/** @brief 验证自动创建的自有实例不会误入 Assigned 查询结果。 */
TEST(CcuControlStubTest, OwnInstanceIsNotReportedAsAssigned)
{
    OpExpansionModeGuard mode("CCU_SCHED");
    const HcclComm comm = DummyComm(0x1004);
    CcuInsHandle ownHandle = 0;
    CcuInsHandle assignedHandle = 0;
    uint32_t insNum = 0;

    ASSERT_EQ(HcclCommQueryCcuIns(comm, &ownHandle, &insNum), HCCL_SUCCESS);
    EXPECT_EQ(HcclCommQueryAssignedCcuIns(comm, &assignedHandle, &insNum), HCCL_E_UNAVAIL);
    EXPECT_EQ(assignedHandle, 0U);
    EXPECT_EQ(insNum, 0U);
}

/** @brief 验证显式 Assign 后，两类查询分别返回各自实例且互不覆盖。 */
TEST(CcuControlStubTest, OwnAndAssignedInstancesAreIndependent)
{
    OpExpansionModeGuard mode("CCU_SCHED");
    const HcclComm comm = DummyComm(0x1005);
    CcuInsHandle ownHandle = 0;
    CcuInsHandle assignedHandle = 0;
    CcuInsHandle queriedHandle = 0;
    uint32_t insNum = 0;

    ASSERT_EQ(HcommCcuInsCreateDefault(nullptr, 0, &assignedHandle), CCU_SUCCESS);
    ASSERT_EQ(HcclCommAssignCcuIns(comm, assignedHandle), HCCL_SUCCESS);
    ASSERT_EQ(HcclCommQueryCcuIns(comm, &ownHandle, &insNum), HCCL_SUCCESS);
    EXPECT_NE(ownHandle, assignedHandle);

    ASSERT_EQ(HcclCommQueryAssignedCcuIns(comm, &queriedHandle, &insNum), HCCL_SUCCESS);
    EXPECT_EQ(queriedHandle, assignedHandle);
    EXPECT_EQ(insNum, 1U);
}

/** @brief 验证建域配置为 CCU 时，不受查询时 AI_CPU 环境变量影响。 */
TEST(CcuControlStubTest, ConfiguredCcuModeOverridesNonCcuEnvironment)
{
    TestStorageGuard storage("configured_ccu");
    OpExpansionModeGuard mode("AI_CPU");
    ASSERT_TRUE(storage.Open());
    const uint64_t commId = InsertCommunicator(HCCL_OP_EXPANSION_MODE_CCU_SCHED);
    ASSERT_NE(commId, 0U);
    CcuInsHandle insHandle = 0;
    uint32_t insNum = 0;

    EXPECT_EQ(HcclCommQueryCcuIns(DummyComm(commId), &insHandle, &insNum), HCCL_SUCCESS);
    EXPECT_NE(insHandle, 0U);
    EXPECT_EQ(insNum, 1U);
}

/** @brief 验证建域配置为非默认非 CCU 模式时，查询时 CCU 环境变量不得触发实例创建。 */
TEST(CcuControlStubTest, ConfiguredNonCcuModeOverridesCcuEnvironment)
{
    TestStorageGuard storage("configured_aiv");
    OpExpansionModeGuard mode("CCU_SCHED");
    ASSERT_TRUE(storage.Open());
    const uint64_t commId = InsertCommunicator(HCCL_OP_EXPANSION_MODE_AIV);
    ASSERT_NE(commId, 0U);
    CcuInsHandle insHandle = 0;
    uint32_t insNum = 0;

    EXPECT_EQ(HcclCommQueryCcuIns(DummyComm(commId), &insHandle, &insNum), HCCL_E_UNAVAIL);
    EXPECT_EQ(insHandle, 0U);
    EXPECT_EQ(insNum, 0U);
}

/** @brief 验证销域销毁自有实例，后续同 ID 通信域重建时获得新实例。 */
TEST(CcuControlStubTest, DestroyCommunicatorReleasesOwnInstance)
{
    TestStorageGuard storage("destroy_comm");
    OpExpansionModeGuard mode("CCU_SCHED");
    Level1ModeGuard level1;
    ASSERT_TRUE(storage.Open());
    const uint64_t commId = InsertCommunicator(HCCL_OP_EXPANSION_MODE_CCU_SCHED);
    ASSERT_NE(commId, 0U);
    const HcclComm comm = DummyComm(commId);
    CcuInsHandle firstHandle = 0;
    CcuInsHandle secondHandle = 0;
    uint32_t insNum = 0;

    ASSERT_EQ(HcclCommQueryCcuIns(comm, &firstHandle, &insNum), HCCL_SUCCESS);
    ASSERT_EQ(HcclCommDestroy(comm), HCCL_SUCCESS);
    EXPECT_FALSE(HcclSim::CcuSim::CcuResMgr::Instance().IsValidIns(firstHandle));
    ASSERT_EQ(HcclCommQueryCcuIns(comm, &secondHandle, &insNum), HCCL_SUCCESS);
    EXPECT_NE(secondHandle, firstHandle);
    EXPECT_EQ(HcclCommDestroy(comm), HCCL_SUCCESS);
}
