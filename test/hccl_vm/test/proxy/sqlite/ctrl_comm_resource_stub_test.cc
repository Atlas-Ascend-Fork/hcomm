/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// 文件职责：HcclThreadAcquire / HcclThreadAcquireWithConfig 线程池复用语义回归，
// 以及 HcclDedicatedThreadAcquire 专用线程缓存复用/GE 未命中语义守卫。
// 对齐 hcomm ThreadMgr：同 (commId, engine) 池复用已有线程 → 按需补 Notify → 只建缺口；
// acquire 路径无通信域级累计线程/Notify 预算（hcomm 已去掉 40 上限）。
// 背景：hostdpu 128 场景 17 连跑 alltoall 走 3 种算法，旧桩每次 acquire 都新建记录并按
// 累计总数对 40 触顶，第 3 种算法 acquire 被拒 → 算子无任务 → checker 报错。

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include <gtest/gtest.h>

#include "hccl/hccl_res.h"
#include "hccl/hccl_types.h"
#include "hcomm/hcomm_res_defs.h"
#include "runtime_state/db_sim_runner_ops.h"
#include "runtime_state/sim_models.h"
#include "storage/internal/process_storage_context.h"
#include "storage/storage_session.h"
#include "sqlite/simulation_storage_test_helper.h"

extern uint64_t g_cur_server_key;

namespace {

const char* const TEST_DB_PATH = "/tmp/test_ctrl_comm_resource_stub.db";
const char* const TEST_OPDATA_DB_PATH = "/tmp/test_ctrl_comm_resource_stub_op.db";

class CtrlCommResourceStubTest : public testing::Test {
protected:
    /// 套件级初始化：干净文件重建存储会话，登记 Server/Host 并绑定当前 runner。
    static void SetUpTestSuite()
    {
        ASSERT_TRUE(runnerdb_test::ResetTestSession(TEST_DB_PATH, TEST_OPDATA_DB_PATH));

        sim::runtime::Server server{};
        uint64_t serverId = runnerdb_test::InsertRecord<sim::runtime::Server>(server);
        ASSERT_GT(serverId, 0u);

        sim::runtime::Host host{};
        host.server_id = serverId;
        uint64_t hostId = runnerdb_test::InsertRecord<sim::runtime::Host>(host);
        ASSERT_GT(hostId, 0u);

        g_cur_server_key = serverId;
        sim::runtime::Runner runner{};
        ASSERT_TRUE(sim::runtime::GetCurrRunnerTls(serverId, runner));
        ASSERT_GT(runner.id, 0u);
    }

    /// 套件级清理：关闭会话并删除测试数据库文件。
    static void TearDownTestSuite() { runnerdb_test::CleanUpDatabases(TEST_DB_PATH, TEST_OPDATA_DB_PATH); }

    /// 用例级初始化：清空线程/Notify/通信域/设备/上下文/流记录，装配 Device+Context
    /// （aclrtCreateStream 依赖 runner 当前 ctx 与设备规格），插入 16 rank 通信域作为 acquire 锚点。
    void SetUp() override
    {
        ASSERT_TRUE(runnerdb_test::ClearRecords<sim::runtime::HcclThread>());
        ASSERT_TRUE(runnerdb_test::ClearRecords<sim::runtime::Notify>());
        ASSERT_TRUE(runnerdb_test::ClearRecords<sim::runtime::Communicator>());
        ASSERT_TRUE(runnerdb_test::ClearRecords<sim::runtime::Stream>());
        ASSERT_TRUE(runnerdb_test::ClearRecords<sim::runtime::Context>());
        ASSERT_TRUE(runnerdb_test::ClearRecords<sim::runtime::Device>());

        sim::runtime::Device device{};
        device.server_id = static_cast<uint32_t>(g_cur_server_key);
        device.logic_id = 0;
        device.physical_id = 0;
        // 前缀命中 config/device 的 ascend950 规格（stream_num=2016），供流配额校验取规格
        std::snprintf(device.soc_version, sizeof(device.soc_version), "Ascend950DT_95A1");
        uint64_t deviceId = runnerdb_test::InsertRecord<sim::runtime::Device>(device);
        ASSERT_GT(deviceId, 0u);

        sim::runtime::Context context{};
        context.device_id = deviceId;
        context.is_default = 1;
        context.ref_cnt = 1;
        uint64_t ctxId = runnerdb_test::InsertRecord<sim::runtime::Context>(context);
        ASSERT_GT(ctxId, 0u);
        ASSERT_TRUE(sim::runtime::SetCurrCtxTls(ctxId));

        sim::runtime::Communicator comm{};
        std::snprintf(comm.comm_id, sizeof(comm.comm_id), "hccl_world_group");
        comm.rank_size = 16u;
        commId_ = runnerdb_test::InsertRecord<sim::runtime::Communicator>(comm);
        ASSERT_GT(commId_, 0u);
    }

    /// 返回本用例通信域的 HcclComm 句柄（桩以指针值作为 DB 主键）。
    HcclComm Comm() const { return reinterpret_cast<HcclComm>(commId_); }

    /// 查询本通信域指定引擎池内的全部线程记录（按主键升序，与入池顺序一致）。
    std::vector<sim::runtime::HcclThread> PoolThreads(CommEngine engine) const
    {
        return runnerdb_test::SelectRecords<sim::runtime::HcclThread>(
            HcclSim::Storage::And(
                HcclSim::Storage::Eq(&sim::runtime::HcclThread::commId, commId_),
                HcclSim::Storage::Eq(&sim::runtime::HcclThread::engine, static_cast<uint8_t>(engine))),
            HcclSim::Storage::OrderBy(&sim::runtime::HcclThread::id, HcclSim::Storage::SortDirection::ASC));
    }

    uint64_t commId_ = 0;
};

// 回归主用例：同引擎连续 acquire 8→16→16（三种算法变体），池只扩到 16 条，
// 已有句柄必须复用而非新建（旧桩每次新建记录，池虚增到 40）。
TEST_F(CtrlCommResourceStubTest, AcquireReusesPoolAcrossAlgorithmVariants)
{
    ThreadHandle first[8] = {};
    ThreadHandle second[16] = {};
    ThreadHandle third[16] = {};

    ASSERT_EQ(HcclThreadAcquire(Comm(), COMM_ENGINE_AICPU_TS, 8u, 4u, first), HCCL_SUCCESS);
    ASSERT_EQ(HcclThreadAcquire(Comm(), COMM_ENGINE_AICPU_TS, 16u, 4u, second), HCCL_SUCCESS);

    auto pool = PoolThreads(COMM_ENGINE_AICPU_TS);
    EXPECT_EQ(pool.size(), 16u);
    for (uint32_t i = 0; i < 8u; ++i) {
        EXPECT_EQ(second[i], first[i]) << "thread index " << i << " should be reused";
    }

    ASSERT_EQ(HcclThreadAcquire(Comm(), COMM_ENGINE_AICPU_TS, 16u, 4u, third), HCCL_SUCCESS);
    pool = PoolThreads(COMM_ENGINE_AICPU_TS);
    EXPECT_EQ(pool.size(), 16u);
    for (uint32_t i = 0; i < 16u; ++i) {
        EXPECT_EQ(third[i], second[i]) << "thread index " << i << " should be reused";
    }
}

// 复用时按需补 Notify：请求数大于线程已持有数时补足差额（max 语义，只增不减），
// 句柄不变、池不扩张、Notify 记录总量等于 线程数×目标数。
TEST_F(CtrlCommResourceStubTest, AcquireSupplementsNotifyOnReuse)
{
    ThreadHandle first[4] = {};
    ThreadHandle second[4] = {};

    ASSERT_EQ(HcclThreadAcquire(Comm(), COMM_ENGINE_AICPU_TS, 4u, 2u, first), HCCL_SUCCESS);
    ASSERT_EQ(HcclThreadAcquire(Comm(), COMM_ENGINE_AICPU_TS, 4u, 5u, second), HCCL_SUCCESS);

    auto pool = PoolThreads(COMM_ENGINE_AICPU_TS);
    ASSERT_EQ(pool.size(), 4u);
    for (uint32_t i = 0; i < 4u; ++i) {
        EXPECT_EQ(second[i], first[i]);
        auto record = runnerdb_test::SelectRecord<sim::runtime::HcclThread>(static_cast<uint64_t>(first[i]));
        ASSERT_TRUE(record.has_value());
        EXPECT_EQ(record->notifyNum, 5u);
    }
    auto notifies = runnerdb_test::SelectAllRecords<sim::runtime::Notify>();
    EXPECT_EQ(notifies.size(), 20u);

    // 请求数回落时不回收 Notify（hcomm max 语义）
    ThreadHandle third[4] = {};
    ASSERT_EQ(HcclThreadAcquire(Comm(), COMM_ENGINE_AICPU_TS, 4u, 3u, third), HCCL_SUCCESS);
    for (uint32_t i = 0; i < 4u; ++i) {
        EXPECT_EQ(third[i], first[i]);
        auto record = runnerdb_test::SelectRecord<sim::runtime::HcclThread>(static_cast<uint64_t>(first[i]));
        ASSERT_TRUE(record.has_value());
        EXPECT_EQ(record->notifyNum, 5u);
    }
}

// 生产故障场景复现：engine0 1 条 + AICPU 8→16→16，累计申请 41 条。
// hcomm acquire 路径无累计预算，第 3 次 acquire 必须成功且物理池仅 17 条。
TEST_F(CtrlCommResourceStubTest, AcquireSucceedsBeyondLegacyCumulativeBudget)
{
    ThreadHandle base[1] = {};
    ThreadHandle aicpu8[8] = {};
    ThreadHandle aicpu16[16] = {};
    ThreadHandle aicpu16Again[16] = {};

    ASSERT_EQ(HcclThreadAcquire(Comm(), COMM_ENGINE_CPU, 1u, 1u, base), HCCL_SUCCESS);
    ASSERT_EQ(HcclThreadAcquire(Comm(), COMM_ENGINE_AICPU_TS, 8u, 4u, aicpu8), HCCL_SUCCESS);
    ASSERT_EQ(HcclThreadAcquire(Comm(), COMM_ENGINE_AICPU_TS, 16u, 4u, aicpu16), HCCL_SUCCESS);
    EXPECT_EQ(HcclThreadAcquire(Comm(), COMM_ENGINE_AICPU_TS, 16u, 4u, aicpu16Again), HCCL_SUCCESS);

    EXPECT_EQ(PoolThreads(COMM_ENGINE_AICPU_TS).size(), 16u);
    EXPECT_EQ(PoolThreads(COMM_ENGINE_CPU).size(), 1u);
    auto all = runnerdb_test::SelectRecords<sim::runtime::HcclThread>(
        HcclSim::Storage::Eq(&sim::runtime::HcclThread::commId, commId_));
    EXPECT_EQ(all.size(), 17u);
}

// 请求数收缩时返回池内前 N 条句柄，池不缩小（hcomm 物理线程只增不减）。
TEST_F(CtrlCommResourceStubTest, AcquireShrinkReturnsPoolPrefix)
{
    ThreadHandle eight[8] = {};
    ThreadHandle four[4] = {};

    ASSERT_EQ(HcclThreadAcquire(Comm(), COMM_ENGINE_AICPU_TS, 8u, 2u, eight), HCCL_SUCCESS);
    ASSERT_EQ(HcclThreadAcquire(Comm(), COMM_ENGINE_AICPU_TS, 4u, 2u, four), HCCL_SUCCESS);

    EXPECT_EQ(PoolThreads(COMM_ENGINE_AICPU_TS).size(), 8u);
    for (uint32_t i = 0; i < 4u; ++i) {
        EXPECT_EQ(four[i], eight[i]);
    }
}

// WithConfig 变体同样按池复用：8→16 时前 8 条句柄复用，池仅 16 条。
TEST_F(CtrlCommResourceStubTest, AcquireWithConfigReusesPool)
{
    ThreadConfig cfg8[8];
    ThreadConfig cfg16[16];
    ASSERT_EQ(ThreadConfigInit(cfg8, 8u), HCCL_SUCCESS);
    ASSERT_EQ(ThreadConfigInit(cfg16, 16u), HCCL_SUCCESS);
    for (auto& cfg : cfg8) {
        cfg.notifyNumPerThread = 3u;
    }
    for (auto& cfg : cfg16) {
        cfg.notifyNumPerThread = 3u;
    }

    ThreadHandle first[8] = {};
    ThreadHandle second[16] = {};
    ASSERT_EQ(HcclThreadAcquireWithConfig(Comm(), COMM_ENGINE_AICPU_TS, 8u, THREAD_TYPE_TS, cfg8, first), HCCL_SUCCESS);
    ASSERT_EQ(
        HcclThreadAcquireWithConfig(Comm(), COMM_ENGINE_AICPU_TS, 16u, THREAD_TYPE_TS, cfg16, second), HCCL_SUCCESS);

    auto pool = PoolThreads(COMM_ENGINE_AICPU_TS);
    EXPECT_EQ(pool.size(), 16u);
    for (uint32_t i = 0; i < 8u; ++i) {
        EXPECT_EQ(second[i], first[i]) << "thread index " << i << " should be reused";
    }
}

// 不同引擎的池互相独立：句柄不共享，各自计数。
TEST_F(CtrlCommResourceStubTest, DistinctEnginesDoNotSharePool)
{
    ThreadHandle aicpu[4] = {};
    ThreadHandle cpu[4] = {};

    ASSERT_EQ(HcclThreadAcquire(Comm(), COMM_ENGINE_AICPU_TS, 4u, 2u, aicpu), HCCL_SUCCESS);
    ASSERT_EQ(HcclThreadAcquire(Comm(), COMM_ENGINE_CPU, 4u, 2u, cpu), HCCL_SUCCESS);

    EXPECT_EQ(PoolThreads(COMM_ENGINE_AICPU_TS).size(), 4u);
    EXPECT_EQ(PoolThreads(COMM_ENGINE_CPU).size(), 4u);
    for (uint32_t i = 0; i < 4u; ++i) {
        EXPECT_NE(aicpu[i], cpu[i]);
    }
}

// 单线程 Notify 受理上限对齐 hcomm（thread_c_adpt.cc：notifyNumPerThread > UINT16_MAX 拒绝）：
// 65536 超限返回 HCCL_E_PARA，且不产生任何线程记录。
TEST_F(CtrlCommResourceStubTest, AcquireKeepsPerThreadNotifyCap)
{
    ThreadHandle one[1] = {};
    const uint32_t overCap = static_cast<uint32_t>(UINT16_MAX) + 1u;
    EXPECT_EQ(HcclThreadAcquire(Comm(), COMM_ENGINE_AICPU_TS, 1u, overCap, one), HCCL_E_PARA);
    EXPECT_TRUE(PoolThreads(COMM_ENGINE_AICPU_TS).empty());
}

// 受理上限不再受旧仿真容量 256 约束：1000（>256 且 ≤65535）必须成功建满 Notify。
TEST_F(CtrlCommResourceStubTest, AcquireAcceptsNotifyBeyondLegacyCap)
{
    ThreadHandle one[1] = {};
    ASSERT_EQ(HcclThreadAcquire(Comm(), COMM_ENGINE_AICPU_TS, 1u, 1000u, one), HCCL_SUCCESS);

    auto record = runnerdb_test::SelectRecord<sim::runtime::HcclThread>(static_cast<uint64_t>(one[0]));
    ASSERT_TRUE(record.has_value());
    EXPECT_EQ(record->notifyNum, 1000u);
    auto notifies = runnerdb_test::SelectAllRecords<sim::runtime::Notify>();
    EXPECT_EQ(notifies.size(), 1000u);
}

// 专用线程：同 (commId, useType) 复用同一条记录，Notify 按 max 语义补足（4→8），
// 记录 engine=COMM_ENGINE_CPU，全程只有 1 条线程、8 条 Notify。
TEST_F(CtrlCommResourceStubTest, DedicatedAcquireReusesAndSupplementsNotify)
{
    ThreadHandle first = 0;
    ASSERT_EQ(HcclDedicatedThreadAcquire(Comm(), HCCL_DED_THREAD_TYPE_AICPU_LAUNCH, 4u, &first), HCCL_SUCCESS);
    ASSERT_NE(first, 0u);

    ThreadHandle again = 0;
    ASSERT_EQ(HcclDedicatedThreadAcquire(Comm(), HCCL_DED_THREAD_TYPE_AICPU_LAUNCH, 8u, &again), HCCL_SUCCESS);
    EXPECT_EQ(again, first);

    auto record = runnerdb_test::SelectRecord<sim::runtime::HcclThread>(static_cast<uint64_t>(first));
    ASSERT_TRUE(record.has_value());
    EXPECT_EQ(record->notifyNum, 8u);
    EXPECT_EQ(record->engine, static_cast<uint8_t>(COMM_ENGINE_CPU));
    EXPECT_EQ(runnerdb_test::SelectAllRecords<sim::runtime::HcclThread>().size(), 1u);
    EXPECT_EQ(runnerdb_test::SelectAllRecords<sim::runtime::Notify>().size(), 8u);
}

// 专用线程：AICPU_LAUNCH_GE 未命中时不创建，直接返回 thread=0（hcomm 图模式行为）。
TEST_F(CtrlCommResourceStubTest, DedicatedGeMissReturnsZeroThread)
{
    ThreadHandle ge = 123u; // 非零初值，验证未命中时被清零
    ASSERT_EQ(HcclDedicatedThreadAcquire(Comm(), HCCL_DED_THREAD_TYPE_AICPU_LAUNCH_GE, 4u, &ge), HCCL_SUCCESS);
    EXPECT_EQ(ge, 0u);
    EXPECT_TRUE(runnerdb_test::SelectAllRecords<sim::runtime::HcclThread>().empty());
}

// 专用线程：不同 useType 不共享缓存，各自独立建记录。
TEST_F(CtrlCommResourceStubTest, DedicatedDistinctUseTypesDoNotShare)
{
    ThreadHandle launch = 0;
    ThreadHandle order = 0;
    ASSERT_EQ(HcclDedicatedThreadAcquire(Comm(), HCCL_DED_THREAD_TYPE_AICPU_LAUNCH, 2u, &launch), HCCL_SUCCESS);
    ASSERT_EQ(
        HcclDedicatedThreadAcquire(Comm(), HCCL_DED_THREAD_TYPE_AICPU_ORDER_LAUNCH_OPBASE, 2u, &order), HCCL_SUCCESS);
    EXPECT_NE(launch, 0u);
    EXPECT_NE(order, 0u);
    EXPECT_NE(launch, order);
    EXPECT_EQ(runnerdb_test::SelectAllRecords<sim::runtime::HcclThread>().size(), 2u);
}

} // namespace
