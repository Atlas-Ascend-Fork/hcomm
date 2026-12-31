/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <future>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#include <gtest/gtest.h>

#include "runtime_state/db_sim_runner_common.h"
#include "storage/internal/process_storage_context.h"
#include "runtime_state/db_sim_runner_ops.h"
#include "storage/storage_session.h"
#include "sqlite/simulation_storage_test_helper.h"
#include "sim_log.h"
#include <spdlog/sinks/ostream_sink.h>

extern uint64_t g_cur_server_key;

namespace {
const std::string kTestDbPath = "/tmp/test_sim_runner_common.db";
const std::string kTestOpDataDbPath = "/tmp/test_sim_runner_common.db.opdata";

void CleanUpDb() { runnerdb_test::CleanUpDatabases(kTestDbPath, kTestOpDataDbPath); }

void SetupTestData()
{
    CleanUpDb();
    sim::runtime::g_cur_comm_key = 0;
    (void)runnerdb_test::ResetTestSession(kTestDbPath, kTestOpDataDbPath);

    sim::runtime::Server server{};
    server.pod_id = 100;
    snprintf(server.version, sizeof(server.version), "v1.0");
    runnerdb_test::InsertRecord<sim::runtime::Server>(server);

    sim::runtime::Host host{};
    host.server_id = 1;
    snprintf(host.ip_addr, sizeof(host.ip_addr), "192.168.1.100");
    host.arch = 1;
    runnerdb_test::InsertRecord<sim::runtime::Host>(host);

    sim::runtime::Device device{};
    device.server_id = 1;
    device.logic_id = 0;
    device.physical_id = 0;
    device.super_device_id = 0;
    snprintf(device.soc_version, sizeof(device.soc_version), "Ascend950DT_95A1");
    runnerdb_test::InsertRecord<sim::runtime::Device>(device);

    device.logic_id = 1;
    device.physical_id = 1;
    runnerdb_test::InsertRecord<sim::runtime::Device>(device);

    g_cur_server_key = 1;
}
} // namespace

// 测试内直接取设备（等价迁移前 GetDeviceByLogicId/GetDeviceByPhysicalId 的查询语义）。
sim::runtime::Device FindDeviceForTest(uint32_t logicId, uint32_t physicalId)
{
    auto table = HcclSim::Storage::AcquireTable<sim::runtime::Device>();
    if (!table.ok()) {
        return {};
    }
    auto device = table->Select(
        HcclSim::Storage::And(
            HcclSim::Storage::Eq(&sim::runtime::Device::server_id, g_cur_server_key),
            HcclSim::Storage::Eq(&sim::runtime::Device::logic_id, logicId),
            HcclSim::Storage::Eq(&sim::runtime::Device::physical_id, physicalId)),
        HcclSim::Storage::OrderBy(&sim::runtime::Device::id, HcclSim::Storage::SortDirection::ASC),
        HcclSim::Storage::Limit(1U));
    return device.ok() && !device->empty() ? device->front() : sim::runtime::Device{};
}

class SimRunnerCommonTest : public testing::Test {
protected:
    void SetUp() override { SetupTestData(); }

    void TearDown() override { CleanUpDb(); }
};

TEST_F(SimRunnerCommonTest, GetDeviceByLogicId_WhenDeviceExists_ReturnSuccess)
{
    sim::runtime::Device device{};
    auto ret = sim::runtime::GetDeviceByLogicId(0, device);

    EXPECT_EQ(ret, ACL_SUCCESS);
    EXPECT_EQ(device.logic_id, 0);
    EXPECT_EQ(device.physical_id, 0);
    EXPECT_EQ(device.server_id, 1);
}

TEST_F(SimRunnerCommonTest, GetDeviceByLogicId_WhenDeviceNotExists_ReturnError)
{
    sim::runtime::Device device{};
    auto ret = sim::runtime::GetDeviceByLogicId(999, device);

    EXPECT_EQ(ret, ACL_ERROR_INVALID_PARAM);
}

TEST_F(SimRunnerCommonTest, GetDeviceByPhysicalId_WhenDeviceExists_ReturnSuccess)
{
    sim::runtime::Device device{};
    auto ret = sim::runtime::GetDeviceByPhysicalId(0, device);

    EXPECT_EQ(ret, ACL_SUCCESS);
    EXPECT_EQ(device.physical_id, 0);
    EXPECT_EQ(device.logic_id, 0);
}

TEST_F(SimRunnerCommonTest, GetDeviceByPhysicalId_WhenDeviceNotExists_ReturnError)
{
    sim::runtime::Device device{};
    auto ret = sim::runtime::GetDeviceByPhysicalId(999, device);

    EXPECT_EQ(ret, ACL_ERROR_INVALID_PARAM);
}

TEST_F(SimRunnerCommonTest, UpdateDeviceLogicId_WhenValidParams_UpdateSuccessfully)
{
    auto ret = sim::runtime::UpdateDeviceLogicId(1, 0, 100, 0);

    EXPECT_EQ(ret, ACL_SUCCESS);

    sim::runtime::Device device{};
    auto getRet = sim::runtime::GetDeviceByPhysicalId(0, device);
    EXPECT_EQ(getRet, ACL_SUCCESS);
    EXPECT_EQ(device.logic_id, 100);
    EXPECT_EQ(device.status, 1);
}

TEST_F(SimRunnerCommonTest, UpdateDeviceLogicId_WhenServerKeyInvalid_ReturnError)
{
    auto ret = sim::runtime::UpdateDeviceLogicId(999, 0, 100, 0);

    EXPECT_EQ(ret, ACL_ERROR_INVALID_PARAM);
}

TEST_F(SimRunnerCommonTest, UpdateDeviceLogicId_WhenPhyDevIdInvalid_ReturnError)
{
    auto ret = sim::runtime::UpdateDeviceLogicId(1, 999, 100, 0);

    EXPECT_EQ(ret, ACL_ERROR_INVALID_PARAM);
}

TEST_F(SimRunnerCommonTest, UpdateSuperDeviceId_WhenValidParams_UpdateSuccessfully)
{
    auto ret = sim::runtime::UpdateSuperDeviceId(0, 200);

    EXPECT_EQ(ret, ACL_SUCCESS);

    sim::runtime::Device device{};
    auto getRet = sim::runtime::GetDeviceByLogicId(0, device);
    EXPECT_EQ(getRet, ACL_SUCCESS);
    EXPECT_EQ(device.super_device_id, 200);
}

TEST_F(SimRunnerCommonTest, UpdateSuperDeviceId_WhenLogicIdInvalid_ReturnError)
{
    auto ret = sim::runtime::UpdateSuperDeviceId(999, 200);

    EXPECT_EQ(ret, ACL_ERROR_INVALID_PARAM);
}

TEST_F(SimRunnerCommonTest, GetServerByKey_WhenServerExists_ReturnSuccess)
{
    sim::runtime::Server server{};
    auto ret = runnerdb_test::SelectFirstRecord<sim::runtime::Server>(
        HcclSim::Storage::Eq(&sim::runtime::Server::id, uint64_t{1}));

    EXPECT_TRUE(ret.second);
    EXPECT_EQ(ret.first.pod_id, 100);
}

TEST_F(SimRunnerCommonTest, GetServerByKey_WhenServerNotExists_ReturnError)
{
    auto ret = runnerdb_test::SelectFirstRecord<sim::runtime::Server>(
        HcclSim::Storage::Eq(&sim::runtime::Server::id, uint64_t{999}));

    EXPECT_FALSE(ret.second);
}

TEST_F(SimRunnerCommonTest, GetDeviceByServerKeyAndPhysicalId_WhenValid_ReturnSuccess)
{
    auto ret = runnerdb_test::SelectFirstRecord<sim::runtime::Device>(HcclSim::Storage::And(
        HcclSim::Storage::Eq(&sim::runtime::Device::server_id, uint64_t{1}),
        HcclSim::Storage::Eq(&sim::runtime::Device::physical_id, uint64_t{0})));

    EXPECT_TRUE(ret.second);
    EXPECT_EQ(ret.first.physical_id, 0);
    EXPECT_EQ(ret.first.server_id, 1);
}

TEST_F(SimRunnerCommonTest, GetDeviceByServerKeyAndPhysicalId_WhenInvalidServerKey_ReturnError)
{
    auto ret = runnerdb_test::SelectFirstRecord<sim::runtime::Device>(HcclSim::Storage::And(
        HcclSim::Storage::Eq(&sim::runtime::Device::server_id, uint64_t{999}),
        HcclSim::Storage::Eq(&sim::runtime::Device::physical_id, uint64_t{0})));

    EXPECT_FALSE(ret.second);
}

TEST_F(SimRunnerCommonTest, GetDeviceByServerKeyAndPhysicalId_WhenInvalidPhysicalId_ReturnError)
{
    auto ret = runnerdb_test::SelectFirstRecord<sim::runtime::Device>(HcclSim::Storage::And(
        HcclSim::Storage::Eq(&sim::runtime::Device::server_id, uint64_t{1}),
        HcclSim::Storage::Eq(&sim::runtime::Device::physical_id, uint64_t{999})));

    EXPECT_FALSE(ret.second);
}

TEST_F(SimRunnerCommonTest, GetServerByKey_Found_ReturnSuccess)
{
    sim::runtime::Server server{};
    auto ret = sim::runtime::GetServerByKey(1, server);
    EXPECT_EQ(ret, ACL_SUCCESS);
    EXPECT_EQ(server.pod_id, 100);
}

TEST_F(SimRunnerCommonTest, GetServerByKey_NotFound_ReturnError)
{
    sim::runtime::Server server{};
    auto ret = sim::runtime::GetServerByKey(999, server);
    EXPECT_EQ(ret, ACL_ERROR_INVALID_PARAM);
}

class SimRunnerCommonCcuTest : public testing::Test {
protected:
    void SetUp() override
    {
        SetupTestData();

        const sim::runtime::Device device = FindDeviceForTest(0U, 0U);
        ASSERT_NE(device.id, 0U);

        sim::runtime::Ccu ccu{};
        ccu.device_id = device.id;
        ccu.die_id = 0;
        ccu.status = 1;
        runnerdb_test::InsertRecord<sim::runtime::Ccu>(ccu);
    }

    void TearDown() override { CleanUpDb(); }
};

TEST_F(SimRunnerCommonCcuTest, GetCcuFromDeviceByDieId_WhenValid_ReturnSuccess)
{
    sim::runtime::Ccu ccu{};
    auto ret = sim::runtime::GetCcuFromDeviceByDieId(1, 0, ccu);

    EXPECT_EQ(ret, ACL_SUCCESS);
    EXPECT_EQ(ccu.die_id, 0);
    EXPECT_EQ(ccu.device_id, 1);
}

TEST_F(SimRunnerCommonCcuTest, GetCcuFromDeviceByDieId_WhenNotFound_ReturnError)
{
    sim::runtime::Ccu ccu{};
    auto ret = sim::runtime::GetCcuFromDeviceByDieId(1, 99, ccu);

    EXPECT_EQ(ret, ACL_ERROR_INVALID_PARAM);
}

class SimRunnerCommonContextTest : public testing::Test {
protected:
    void SetUp() override
    {
        SetupTestData();

        const sim::runtime::Device device = FindDeviceForTest(0U, 0U);
        ASSERT_NE(device.id, 0U);

        sim::runtime::Context ctx{};
        ctx.device_id = device.id;
        ctx.is_default = 1;
        ctx.run_id = 1;
        runnerdb_test::InsertRecord<sim::runtime::Context>(ctx);
    }

    void TearDown() override { CleanUpDb(); }
};

TEST_F(SimRunnerCommonContextTest, GetContextByDevId_WhenValid_ReturnSuccess)
{
    sim::runtime::Device device{};
    auto ret = sim::runtime::GetDeviceByPhysicalId(0, device);
    ASSERT_EQ(ret, ACL_SUCCESS);

    sim::runtime::Context ctx{};
    auto getRet = sim::runtime::GetContextByDevId(static_cast<uint32_t>(device.id), ctx);

    EXPECT_EQ(getRet, ACL_SUCCESS);
    EXPECT_EQ(ctx.device_id, device.id);
    EXPECT_EQ(ctx.is_default, 1);
}

TEST_F(SimRunnerCommonContextTest, GetContextByDevId_WhenNotFound_ReturnError)
{
    sim::runtime::Context ctx{};
    auto ret = sim::runtime::GetContextByDevId(999, ctx);

    EXPECT_EQ(ret, ACL_ERROR_INVALID_PARAM);
}

class SimRunnerCommonPortTest : public testing::Test {
protected:
    void SetUp() override
    {
        SetupTestData();

        const sim::runtime::Device device = FindDeviceForTest(0U, 0U);
        ASSERT_NE(device.id, 0U);

        sim::runtime::Port port{};
        port.device_id = device.id;
        snprintf(port.name, sizeof(port.name), "eth0");
        port.status = 1;
        runnerdb_test::InsertRecord<sim::runtime::Port>(port);

        sim::runtime::Port port2{};
        port2.device_id = device.id;
        snprintf(port2.name, sizeof(port2.name), "eth1");
        port2.status = 1;
        runnerdb_test::InsertRecord<sim::runtime::Port>(port2);
    }

    void TearDown() override { CleanUpDb(); }
};

TEST_F(SimRunnerCommonPortTest, GetPortByName_WhenValid_ReturnSuccess)
{
    sim::runtime::Port port{};
    auto ret = sim::runtime::GetPortByName(1, 0, "eth0", port);

    EXPECT_EQ(ret, ACL_SUCCESS);
    EXPECT_STREQ(port.name, "eth0");
}

TEST_F(SimRunnerCommonPortTest, GetPortByName_WhenNotFound_ReturnError)
{
    sim::runtime::Port port{};
    auto ret = sim::runtime::GetPortByName(1, 0, "nonexistent", port);

    EXPECT_EQ(ret, ACL_ERROR_INVALID_PARAM);
}

class SimRunnerCommonCountTest : public testing::Test {
protected:
    void SetUp() override
    {
        SetupTestData();

        const sim::runtime::Device device = FindDeviceForTest(0U, 0U);
        ASSERT_NE(device.id, 0U);

        sim::runtime::TaskSchedulerDevice tsDev{};
        tsDev.device_id = device.id;
        tsDev.type = static_cast<uint8_t>(sim::runtime::TS_DEV_TYPE_CPU);
        runnerdb_test::InsertRecord<sim::runtime::TaskSchedulerDevice>(tsDev);

        tsDev.type = static_cast<uint8_t>(sim::runtime::TS_DEV_TYPE_SCALAR);
        runnerdb_test::InsertRecord<sim::runtime::TaskSchedulerDevice>(tsDev);
    }

    void TearDown() override { CleanUpDb(); }
};

// 一行业务函数（设备存在即返回默认值，不消费 TaskSchedulerDevice 落库数据）。
TEST_F(SimRunnerCommonCountTest, GetAICpuCount_WhenDeviceExists_ReturnDefaultCount)
{
    auto count = sim::runtime::GetAICpuCount(0);

    EXPECT_EQ(count, 6);
}

TEST_F(SimRunnerCommonCountTest, GetAICpuCount_WhenDeviceNotExists_ReturnZero)
{
    auto count = sim::runtime::GetAICpuCount(999);

    EXPECT_EQ(count, 0);
}

TEST_F(SimRunnerCommonCountTest, GetAICoreCount_WhenDeviceExists_ReturnCorrectCount)
{
    auto count = sim::runtime::GetAICoreCount(0);

    EXPECT_GE(count, 1);
}

TEST_F(SimRunnerCommonCountTest, GetAICoreCount_WhenDeviceNotExists_ReturnZero)
{
    auto count = sim::runtime::GetAICoreCount(999);

    EXPECT_EQ(count, 0);
}

// 使用设备 YAML 的物理核数，不依赖模拟任务调度器下的 ComputeDie 行数。
class SimRunnerCommonVectorCubeTest : public SimRunnerCommonTest {};

TEST_F(SimRunnerCommonVectorCubeTest, GetVectorCoreCount_WhenDeviceExists_ReturnCorrectCount)
{
    auto count = sim::runtime::GetVectorCoreCount(0);

    EXPECT_EQ(count, 64U);
}

TEST_F(SimRunnerCommonVectorCubeTest, GetVectorCoreCount_WhenDeviceNotExists_ReturnZero)
{
    auto count = sim::runtime::GetVectorCoreCount(999);

    EXPECT_EQ(count, 0);
}

TEST_F(SimRunnerCommonVectorCubeTest, GetCubeCoreCount_WhenDeviceExists_ReturnCorrectCount)
{
    auto count = sim::runtime::GetCubeCoreCount(0);
    EXPECT_EQ(count, 32U);
}

TEST_F(SimRunnerCommonVectorCubeTest, GetCubeCoreCount_WhenDeviceNotExists_ReturnZero)
{
    auto count = sim::runtime::GetCubeCoreCount(999);
    EXPECT_EQ(count, 0);
}

class SimRunnerCommonRankEndpointTest : public testing::Test {
protected:
    void SetUp() override
    {
        // GetCommRankByDeviceId 未命中时按 DB 退避重试等待(默认 60s, 生产并发建域用)。
        // UT 为单进程无并发写入方, 等待无意义; 且静态超时在首次调用时缓存,
        // 须在本夹具首个用例(WhenExists)调用前置小值, 使 WhenNotExists 免等满默认时长。
        // (合并 upstream 60s 退避机制后, 负向用例与 run_ut.sh 的 60s 二进制超时冲突)
        setenv("HCCL_VM_DB_WAIT_TIMEOUT_MS", "200", 1);
        SetupTestData();

        const sim::runtime::Device device = FindDeviceForTest(0U, 0U);
        ASSERT_NE(device.id, 0U);

        sim::runtime::Communicator comm{};
        std::strncpy(comm.comm_id, "test_comm", sizeof(comm.comm_id) - 1);
        comm.rank_size = 8;
        comm.rank_id = 5;
        comm.device_id = device.id;
        sim::runtime::g_cur_comm_key = runnerdb_test::InsertRecord<sim::runtime::Communicator>(comm);
        ASSERT_NE(sim::runtime::g_cur_comm_key, 0U);
    }

    void TearDown() override { CleanUpDb(); }
};

TEST_F(SimRunnerCommonRankEndpointTest, GetCommRankByDeviceId_WhenExists_ReturnsRankId)
{
    const auto comm = runnerdb_test::SelectRecord<sim::runtime::Communicator>(sim::runtime::g_cur_comm_key);
    ASSERT_TRUE(comm.has_value());

    uint32_t rankId = UINT32_MAX;
    ASSERT_TRUE(sim::runtime::GetCommRankByDeviceId(sim::runtime::g_cur_comm_key, comm->device_id, rankId));
    EXPECT_EQ(rankId, 5);
}

TEST_F(SimRunnerCommonRankEndpointTest, GetCommRankByDeviceId_WhenNotExists_ReturnsFalse)
{
    uint32_t rankId = UINT32_MAX;
    EXPECT_FALSE(sim::runtime::GetCommRankByDeviceId(sim::runtime::g_cur_comm_key, 999, rankId));
    EXPECT_EQ(rankId, UINT32_MAX);
}

// 复合索引验证（2026-09-17）：512 成员通信域（256p×2die 生产规模）上全量
// rank 反查。GetCommRankByDeviceId 的谓词为 (comm_id, comm_hash, device_id)
// 三等值——复合索引 Index(comm_id, comm_hash, device_id) 使候选集为单行
// （旧索引 (comm_id, comm_hash) 下为全成员 512 行候选逐行过滤）。
TEST_F(SimRunnerCommonRankEndpointTest, GetCommRankByDeviceId_FullMemberSet_CompositeIndexCorrectness)
{
    constexpr uint32_t kMembers = 512U;
    constexpr uint64_t kCommHash = 987654321ULL;

    // 建 512 成员：device_id = 基准设备 id + i，rank_id = i
    const auto seed = runnerdb_test::SelectRecord<sim::runtime::Communicator>(sim::runtime::g_cur_comm_key);
    ASSERT_TRUE(seed.has_value());
    const uint64_t baseDeviceId = seed->device_id;

    for (uint32_t i = 1U; i < kMembers; ++i) {
        sim::runtime::Communicator member{};
        std::strncpy(member.comm_id, "test_comm", sizeof(member.comm_id) - 1);
        member.rank_size = kMembers;
        member.rank_id = i;
        member.device_id = baseDeviceId + i;
        member.comm_hash = kCommHash;
        ASSERT_NE(runnerdb_test::InsertRecord<sim::runtime::Communicator>(member), 0U);
    }
    // 种子成员补 hash（原行 comm_hash=0）
    ASSERT_TRUE(sim::runtime::Db::Update<sim::runtime::Communicator>(
                    HcclSim::Storage::Eq(&sim::runtime::Communicator::id, sim::runtime::g_cur_comm_key),
                    HcclSim::Storage::Set(&sim::runtime::Communicator::comm_hash, kCommHash))
                    .ok());

    // 全量反查：每个成员的 (device_id → rank_id) 必须精确命中
    // （i=0 是 fixture 种子成员，其 rank_id=5 是 SetUp 的既定值）
    for (uint32_t i = 0U; i < kMembers; ++i) {
        uint32_t rankId = UINT32_MAX;
        ASSERT_TRUE(sim::runtime::GetCommRankByDeviceId(sim::runtime::g_cur_comm_key, baseDeviceId + i, rankId));
        const uint32_t expectedRank = (i == 0U) ? seed->rank_id : i;
        EXPECT_EQ(rankId, expectedRank) << "device_id=" << (baseDeviceId + i);
    }
    // 不存在成员：越界 device_id 必须返回 false
    uint32_t rankId = UINT32_MAX;
    EXPECT_FALSE(sim::runtime::GetCommRankByDeviceId(sim::runtime::g_cur_comm_key, baseDeviceId + kMembers, rankId));
}

TEST_F(SimRunnerCommonTest, CommunicatorMemberIdResolvesPeersInSameDomain)
{
    uint64_t firstCommId = 0;
    uint64_t secondCommId = 0;
    ASSERT_TRUE(sim::runtime::GetOrInsertCommunicator("shared_domain", 2, 0, 1, 0, firstCommId));
    ASSERT_TRUE(sim::runtime::GetOrInsertCommunicator("shared_domain", 2, 1, 2, 0, secondCommId));
    EXPECT_NE(firstCommId, 0);
    EXPECT_NE(firstCommId, secondCommId);

    sim::runtime::Device device{};
    ASSERT_EQ(sim::runtime::GetDeviceByCommRank(firstCommId, 1, device), ACL_SUCCESS);
    EXPECT_EQ(device.id, 2);
    ASSERT_EQ(sim::runtime::GetDeviceByCommRank(secondCommId, 0, device), ACL_SUCCESS);
    EXPECT_EQ(device.id, 1);

    std::vector<sim::runtime::CommunicatorMemberInfo> members;
    ASSERT_TRUE(sim::runtime::GetCommunicatorMembers(secondCommId, members));
    ASSERT_EQ(members.size(), 2U);
    EXPECT_TRUE(
        std::any_of(members.begin(), members.end(), [&firstCommId](const sim::runtime::CommunicatorMemberInfo& member) {
            return member.memberId == firstCommId && member.rankId == 0 && member.deviceId == 1;
        }));
    EXPECT_TRUE(std::any_of(
        members.begin(), members.end(), [&secondCommId](const sim::runtime::CommunicatorMemberInfo& member) {
            return member.memberId == secondCommId && member.rankId == 1 && member.deviceId == 2;
        }));

    std::string commName;
    ASSERT_TRUE(sim::runtime::GetCommunicatorName(secondCommId, commName));
    EXPECT_EQ(commName, "shared_domain");
}

TEST_F(SimRunnerCommonTest, CommunicatorDestroyBarrierWaitsForEveryRank)
{
    uint64_t firstCommId = 0;
    uint64_t secondCommId = 0;
    ASSERT_TRUE(sim::runtime::GetOrInsertCommunicator("destroy_barrier", 2, 0, 1, 0, firstCommId));
    ASSERT_TRUE(sim::runtime::GetOrInsertCommunicator("destroy_barrier", 2, 1, 2, 0, secondCommId));

    auto firstWait = std::async(std::launch::async, [firstCommId] {
        return sim::runtime::WaitCommunicatorDestroyReady(firstCommId);
    });
    EXPECT_EQ(firstWait.wait_for(std::chrono::milliseconds(200)), std::future_status::timeout);

    EXPECT_TRUE(sim::runtime::WaitCommunicatorDestroyReady(secondCommId));
    EXPECT_EQ(firstWait.wait_for(std::chrono::seconds(2)), std::future_status::ready);
    EXPECT_TRUE(firstWait.get());
}

TEST_F(SimRunnerCommonTest, CommunicatorMemberIdSeparatesSameNameDomainsByHash)
{
    uint64_t firstDomainMemberId = 0;
    uint64_t secondDomainMemberId = 0;
    uint64_t unusedMemberId = 0;
    ASSERT_TRUE(sim::runtime::GetOrInsertCommunicator("shared_sub_domain", 2, 0, 1, 100, firstDomainMemberId));
    ASSERT_TRUE(sim::runtime::GetOrInsertCommunicator("shared_sub_domain", 2, 1, 2, 100, unusedMemberId));
    ASSERT_TRUE(sim::runtime::GetOrInsertCommunicator("shared_sub_domain", 2, 0, 2, 200, unusedMemberId));
    ASSERT_TRUE(sim::runtime::GetOrInsertCommunicator("shared_sub_domain", 2, 1, 1, 200, secondDomainMemberId));

    sim::runtime::Device device{};
    ASSERT_EQ(sim::runtime::GetDeviceByCommRank(firstDomainMemberId, 1, device), ACL_SUCCESS);
    EXPECT_EQ(device.id, 2U);
    ASSERT_EQ(sim::runtime::GetDeviceByCommRank(secondDomainMemberId, 1, device), ACL_SUCCESS);
    EXPECT_EQ(device.id, 1U);

    std::vector<sim::runtime::CommunicatorMemberInfo> members;
    ASSERT_TRUE(sim::runtime::GetCommunicatorMembers(firstDomainMemberId, members));
    ASSERT_EQ(members.size(), 2U);
    ASSERT_TRUE(sim::runtime::GetCommunicatorMembers(secondDomainMemberId, members));
    ASSERT_EQ(members.size(), 2U);
}

TEST_F(SimRunnerCommonTest, CommunicatorNameLengthIsValidatedWithoutChangingSameNameDomainSemantics)
{
    const std::string validName(127, 'a');
    uint64_t commId = 0;
    ASSERT_TRUE(sim::runtime::GetOrInsertCommunicator(validName.c_str(), 1, 0, 1, 0, commId));
    EXPECT_NE(commId, 0U);

    const std::string tooLongName(128, 'b');
    EXPECT_FALSE(sim::runtime::GetOrInsertCommunicator(tooLongName.c_str(), 1, 0, 1, 0, commId));
    EXPECT_FALSE(sim::runtime::WaitCommunicatorReady(tooLongName.c_str(), 0, 1));
}

TEST_F(SimRunnerCommonRankEndpointTest, GetEndPointByIpAddr_WhenNotExists_ReturnError)
{
    sim::runtime::EndPoint ep{};
    auto ret = sim::runtime::GetEndPointByIpAddr("192.168.99.99", ep);
    EXPECT_EQ(ret, ACL_ERROR_INVALID_PARAM);
}

// 上游仅有错误路径用例；此处补充正常路径，保持"正常路径 + 错误路径"覆盖。
TEST_F(SimRunnerCommonRankEndpointTest, GetEndPointByIpAddr_WhenExists_ReturnSuccess)
{
    sim::runtime::EndPoint ep{};
    snprintf(ep.ip_addr, sizeof(ep.ip_addr), "192.168.99.99");
    runnerdb_test::InsertRecord<sim::runtime::EndPoint>(ep);

    sim::runtime::EndPoint result{};
    auto ret = sim::runtime::GetEndPointByIpAddr("192.168.99.99", result);
    EXPECT_EQ(ret, ACL_SUCCESS);
    EXPECT_STREQ(result.ip_addr, "192.168.99.99");
}

class SimRunnerCommonFullPortTest : public testing::Test {
protected:
    void SetUp() override
    {
        SetupTestData();

        const sim::runtime::Device device = FindDeviceForTest(0U, 0U);
        ASSERT_NE(device.id, 0U);

        sim::runtime::Port port{};
        port.device_id = device.id;
        port.die_id = 0;
        snprintf(port.name, sizeof(port.name), "eth0");
        port.status = 1;
        portId_ = runnerdb_test::InsertRecord<sim::runtime::Port>(port);

        sim::runtime::Ccu ccu{};
        ccu.device_id = device.id;
        ccu.die_id = 0;
        ccu.status = 1;
        ccuId_ = runnerdb_test::InsertRecord<sim::runtime::Ccu>(ccu);

        snprintf(port.name, sizeof(port.name), "ccu_eth0");
        runnerdb_test::InsertRecord<sim::runtime::Port>(port);
    }

    void TearDown() override { CleanUpDb(); }

    uint64_t portId_{0};
    uint64_t ccuId_{0};
};

TEST_F(SimRunnerCommonFullPortTest, GetPortById_WhenValid_ReturnSuccess)
{
    sim::runtime::Port port{};
    auto ret = sim::runtime::GetPortById(portId_, port);

    EXPECT_EQ(ret, ACL_SUCCESS);
    EXPECT_EQ(port.id, portId_);
}

TEST_F(SimRunnerCommonFullPortTest, GetPortById_WhenNotFound_ReturnError)
{
    sim::runtime::Port port{};
    auto ret = sim::runtime::GetPortById(999, port);

    EXPECT_EQ(ret, ACL_ERROR_INVALID_PARAM);
}

TEST_F(SimRunnerCommonFullPortTest, GetPortByName_DeviceNotFound_ReturnError)
{
    sim::runtime::Port port{};
    auto ret = sim::runtime::GetPortByName(999, 0, "eth0", port);

    EXPECT_EQ(ret, ACL_ERROR_INVALID_PARAM);
}

// ---- MarkAndSyncCommunicatorDestroy 首错诊断（快路径）----
// 此处覆盖两类快速失败出口的返回合同与日志字段（self 读取失败 / 无效成员）；
// 轮询等待与超时汇总路径见文末 SimRunnerCommonDestroySyncTest（预算经环境变量缩短后实测）。
TEST_F(SimRunnerCommonTest, MarkAndSyncDestroy_SelfReadNotFound_ReturnFalseFast)
{
    // 不存在的 commId：self 读取 NOT_FOUND → 立即 false（不进入 300s 轮询）
    const auto startedAt = std::chrono::steady_clock::now();
    const bool ok = sim::runtime::MarkAndSyncCommunicatorDestroy(999999U);
    const auto elapsedMs
        = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - startedAt).count();
    EXPECT_FALSE(ok);
    EXPECT_LT(elapsedMs, 5000) << "self 读取失败必须立即返回，不得进入销毁轮询";
}

TEST_F(SimRunnerCommonTest, MarkAndSyncDestroy_ZeroCommId_ReturnFalseFast)
{
    const auto startedAt = std::chrono::steady_clock::now();
    const bool ok = sim::runtime::MarkAndSyncCommunicatorDestroy(0U);
    const auto elapsedMs
        = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - startedAt).count();
    EXPECT_FALSE(ok);
    EXPECT_LT(elapsedMs, 5000);
}

// ---- MarkAndSyncCommunicatorDestroy 销毁同步：无进展超时 + 未到齐成员摘要 ----
// 无进展预算经环境变量在进程内首次调用时解析并缓存(函数内 static)，同一进程只能生效一个值；
// 因此在静态初始化期(main 之前、任何用例调用该函数之前)一次性置为缩短后的预算，本节用例共用。
namespace {
constexpr const char* kDestroySyncBudgetEnvName = "HCCL_VM_DESTROY_SYNC_NO_PROGRESS_TIMEOUT_MS";
// 取合法范围 [100, 86400000] 内的 600ms：需明显大于轮询退避间隔(100ms 起、200ms 封顶)，
// 保证每次成员到达都能在当前预算周期内被至少一次轮询观察到。
constexpr uint32_t kDestroySyncBudgetMs = 600U;
// 成员到达间隔：小于预算，每次到达都应刷新无进展截止时间。
constexpr uint32_t kDestroySyncArrivalGapMs = 150U;

class DestroySyncBudgetEnvInstaller {
public:
    DestroySyncBudgetEnvInstaller()
    {
        setenv(kDestroySyncBudgetEnvName, std::to_string(kDestroySyncBudgetMs).c_str(), 1);
    }
};

const DestroySyncBudgetEnvInstaller kDestroySyncBudgetEnvInstaller;

// 后台线程的 RAII 收尾：断言提前退出的路径也必须先 join，之后 TearDown 才能关闭存储会话。
class ThreadJoinGuard {
public:
    explicit ThreadJoinGuard(std::thread& thread) : thread_(thread) {}

    ~ThreadJoinGuard()
    {
        if (thread_.joinable()) {
            thread_.join();
        }
    }

private:
    // 拷贝禁用采用私有且不提供实现的声明形式(C++03 惯用写法), 规避检视规则对删除函数声明的误报。
    ThreadJoinGuard(const ThreadJoinGuard&);
    ThreadJoinGuard& operator=(const ThreadJoinGuard&);
    std::thread& thread_;
};
} // namespace

class SimRunnerCommonDestroySyncTest : public testing::Test {
protected:
    void SetUp() override
    {
        (void)kDestroySyncBudgetEnvInstaller;
        ASSERT_STREQ(std::getenv(kDestroySyncBudgetEnvName), std::to_string(kDestroySyncBudgetMs).c_str());

        SetupTestData();

        // 超时摘要只经日志输出：临时替换全局 logger 捕获日志文本(同 reduce_order_check_v3_test 的做法)。
        previousLogger_ = g_logger;
        auto sink = std::make_shared<spdlog::sinks::ostream_sink_mt>(logStream_);
        logger_ = std::make_shared<spdlog::logger>("destroy-sync-test", sink);
        logger_->set_pattern("%v");
        logger_->set_level(spdlog::level::info);
        g_logger = logger_.get();
    }

    void TearDown() override
    {
        g_logger = previousLogger_;
        CleanUpDb();
    }

    // 建一个通信域(rank_size 个成员行，comm_id + comm_hash 相同)，成员 status 统一初始化；
    // 返回按 rank_id 升序排列的成员行 id。
    std::vector<uint64_t>
    InsertDestroySyncDomain(const char* commName, uint64_t commHash, uint32_t rankSize, uint8_t status)
    {
        std::vector<uint64_t> memberIds;
        for (uint32_t rankId = 0; rankId < rankSize; ++rankId) {
            sim::runtime::Communicator member{};
            std::strncpy(member.comm_id, commName, sizeof(member.comm_id) - 1);
            member.rank_size = rankSize;
            member.rank_id = rankId;
            member.device_id = 1000U + rankId;
            member.comm_hash = commHash;
            member.status = status;
            memberIds.push_back(runnerdb_test::InsertRecord<sim::runtime::Communicator>(member));
        }
        return memberIds;
    }

    // 模拟其他 rank 调用销毁接口：把成员行 status 标为已销毁(sim::runtime::COMM_STATUS_DESTROYED)。
    static bool MarkMemberDestroyed(uint64_t memberId)
    {
        return sim::runtime::Db::Update<sim::runtime::Communicator>(
                   HcclSim::Storage::Eq(&sim::runtime::Communicator::id, memberId),
                   HcclSim::Storage::Set(
                       &sim::runtime::Communicator::status, static_cast<uint8_t>(sim::runtime::COMM_STATUS_DESTROYED)))
            .ok();
    }

    // 成员行 status；行不存在时返回 UINT32_MAX。
    static uint32_t MemberStatus(uint64_t memberId)
    {
        const auto member = runnerdb_test::SelectRecord<sim::runtime::Communicator>(memberId);
        return member.has_value() ? static_cast<uint32_t>(member->status) : UINT32_MAX;
    }

    static int64_t ElapsedMsSince(std::chrono::steady_clock::time_point startedAt)
    {
        return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - startedAt)
            .count();
    }

    std::string LogText() const { return logStream_.str(); }

private:
    std::ostringstream logStream_;
    std::shared_ptr<spdlog::logger> logger_;
    spdlog::logger* previousLogger_{nullptr};
};

// 全员已销毁 → 立即返回 true；同名不同 hash、异名的其他通信域即使有未销毁成员也不参与判定。
TEST_F(SimRunnerCommonDestroySyncTest, MarkAndSyncDestroy_AllMembersDestroyed_ReturnsTrueImmediately)
{
    constexpr uint64_t kCommHash = 9001ULL;
    const auto domain
        = InsertDestroySyncDomain("destroy_sync_done", kCommHash, 4U, sim::runtime::COMM_STATUS_DESTROYED);
    const auto sameNameOtherHash
        = InsertDestroySyncDomain("destroy_sync_done", kCommHash + 1U, 3U, sim::runtime::COMM_STATUS_ACTIVE);
    const auto otherName
        = InsertDestroySyncDomain("destroy_sync_other", kCommHash, 3U, sim::runtime::COMM_STATUS_ACTIVE);
    for (uint64_t memberId : domain) {
        ASSERT_NE(memberId, 0U);
    }

    const auto startedAt = std::chrono::steady_clock::now();
    EXPECT_TRUE(sim::runtime::MarkAndSyncCommunicatorDestroy(domain[1]));
    const int64_t elapsedMs = ElapsedMsSince(startedAt);

    EXPECT_LT(elapsedMs, static_cast<int64_t>(kDestroySyncBudgetMs)) << "全员已销毁时不得等待预算";
    for (uint64_t memberId : domain) {
        EXPECT_EQ(MemberStatus(memberId), static_cast<uint32_t>(sim::runtime::COMM_STATUS_DESTROYED));
    }
    for (uint64_t memberId : sameNameOtherHash) {
        EXPECT_EQ(MemberStatus(memberId), static_cast<uint32_t>(sim::runtime::COMM_STATUS_ACTIVE))
            << "其他通信域成员不得被改动";
    }
    for (uint64_t memberId : otherName) {
        EXPECT_EQ(MemberStatus(memberId), static_cast<uint32_t>(sim::runtime::COMM_STATUS_ACTIVE))
            << "其他通信域成员不得被改动";
    }
}

// 核心行为：成员在超过一个预算的总时长内陆续到达(相邻间隔均小于预算) → 截止时间随每次到达顺延，
// 最终仍返回 true。固定总时长的实现会在约一个预算处返回 false，本用例据此区分。
TEST_F(SimRunnerCommonDestroySyncTest, MarkAndSyncDestroy_MembersKeepArriving_ReturnsTrueBeyondInitialBudget)
{
    constexpr uint32_t kRankSize = 6U;
    const auto domain
        = InsertDestroySyncDomain("destroy_sync_progress", 9002ULL, kRankSize, sim::runtime::COMM_STATUS_ACTIVE);
    for (uint64_t memberId : domain) {
        ASSERT_NE(memberId, 0U);
    }

    const auto startedAt = std::chrono::steady_clock::now();
    // 其余 5 个成员(rank 1..5)自调用起每 150ms 到达一个，最后一个在 750ms 到达(已超过 600ms 初始预算)。
    std::vector<uint64_t> failedMemberIds;
    std::thread arrivals([&domain, &failedMemberIds, startedAt]() {
        for (uint32_t rankId = 1U; rankId < kRankSize; ++rankId) {
            const auto arriveAt = startedAt
                                  + std::chrono::milliseconds(
                                      static_cast<int64_t>(kDestroySyncArrivalGapMs) * static_cast<int64_t>(rankId));
            std::this_thread::sleep_until(arriveAt);
            if (!MarkMemberDestroyed(domain[rankId])) {
                failedMemberIds.push_back(domain[rankId]);
            }
        }
    });
    ThreadJoinGuard joinGuard(arrivals);

    EXPECT_TRUE(sim::runtime::MarkAndSyncCommunicatorDestroy(domain[0]));
    const int64_t elapsedMs = ElapsedMsSince(startedAt);
    arrivals.join();

    EXPECT_TRUE(failedMemberIds.empty()) << "模拟成员到达的数据库更新必须全部成功";

    constexpr int64_t kLastArrivalMs = 750;
    EXPECT_GE(elapsedMs, kLastArrivalMs) << "最后一个成员在初始预算到期后才到达，等待必须跨越初始预算";
    EXPECT_GE(elapsedMs, static_cast<int64_t>(kDestroySyncBudgetMs));
    EXPECT_LT(elapsedMs, static_cast<int64_t>(kDestroySyncBudgetMs) * 4) << "全员到齐后应很快返回";
    for (uint64_t memberId : domain) {
        EXPECT_EQ(MemberStatus(memberId), static_cast<uint32_t>(sim::runtime::COMM_STATUS_DESTROYED));
    }
}

// 有成员始终未销毁且无任何进展 → 连续一个预算后返回 false(不是固定 300s)；
// 本 rank 的销毁标记保留；超时日志给出未到齐成员数量与升序 rank 列表(未超 16 个，不截断)。
TEST_F(SimRunnerCommonDestroySyncTest, MarkAndSyncDestroy_NoMemberArrives_ReturnsFalseAfterBudgetWithUndestroyedSummary)
{
    constexpr uint32_t kRankSize = 4U;
    const auto domain
        = InsertDestroySyncDomain("destroy_sync_stuck", 9003ULL, kRankSize, sim::runtime::COMM_STATUS_ACTIVE);
    for (uint64_t memberId : domain) {
        ASSERT_NE(memberId, 0U);
    }

    const auto startedAt = std::chrono::steady_clock::now();
    EXPECT_FALSE(sim::runtime::MarkAndSyncCommunicatorDestroy(domain[0]));
    const int64_t elapsedMs = ElapsedMsSince(startedAt);

    const int64_t budgetMs = static_cast<int64_t>(kDestroySyncBudgetMs);
    EXPECT_GE(elapsedMs, budgetMs) << "预算耗尽前不得放弃等待";
    EXPECT_LT(elapsedMs, budgetMs * 3) << "连续一个预算无进展即应超时，不再等待固定 300s";
    EXPECT_EQ(MemberStatus(domain[0]), static_cast<uint32_t>(sim::runtime::COMM_STATUS_DESTROYED))
        << "超时不回滚本 rank 的销毁标记";
    for (uint32_t rankId = 1U; rankId < kRankSize; ++rankId) {
        EXPECT_EQ(MemberStatus(domain[rankId]), static_cast<uint32_t>(sim::runtime::COMM_STATUS_ACTIVE));
    }

    const std::string logText = LogText();
    EXPECT_NE(logText.find("wait communicator destroy sync timeout"), std::string::npos) << logText;
    EXPECT_NE(logText.find("budgetMs=" + std::to_string(kDestroySyncBudgetMs) + ","), std::string::npos)
        << "预算应来自环境变量，日志: " << logText;
    EXPECT_NE(
        logText.find("destroyedCount=1, undestroyedCount=3 undestroyedFirstRanks=[1,2,3] undestroyedTruncated=false"),
        std::string::npos)
        << logText;
}

// 预算自"最后一次观察到已销毁成员数增长"重新起算：rank 1 在 150ms 到达后其余成员不再到达，
// 超时发生在最后一次进展之后约一个预算，而不是自调用起算一个预算；摘要只列仍未到齐的成员。
TEST_F(SimRunnerCommonDestroySyncTest, MarkAndSyncDestroy_ProgressThenStall_TimesOutBudgetAfterLastProgress)
{
    constexpr uint32_t kRankSize = 4U;
    const auto domain
        = InsertDestroySyncDomain("destroy_sync_stall", 9004ULL, kRankSize, sim::runtime::COMM_STATUS_ACTIVE);
    for (uint64_t memberId : domain) {
        ASSERT_NE(memberId, 0U);
    }

    const auto startedAt = std::chrono::steady_clock::now();
    bool arrivalMarked = false;
    std::thread arrival([&domain, &arrivalMarked, startedAt]() {
        std::this_thread::sleep_until(
            startedAt + std::chrono::milliseconds(static_cast<int64_t>(kDestroySyncArrivalGapMs)));
        arrivalMarked = MarkMemberDestroyed(domain[1]);
    });
    ThreadJoinGuard joinGuard(arrival);

    EXPECT_FALSE(sim::runtime::MarkAndSyncCommunicatorDestroy(domain[0]));
    const int64_t elapsedMs = ElapsedMsSince(startedAt);
    arrival.join();

    EXPECT_TRUE(arrivalMarked) << "模拟成员到达的数据库更新必须成功";

    // 最后进展时刻 >= 150ms，其后的预算为 600ms：超时不得早于 750ms。
    constexpr int64_t kProgressAtMs = 150;
    const int64_t budgetMs = static_cast<int64_t>(kDestroySyncBudgetMs);
    EXPECT_GE(elapsedMs, kProgressAtMs + budgetMs) << "预算必须从最后一次进展重新起算";
    EXPECT_LT(elapsedMs, budgetMs * 3) << "最后一次进展之后仍应在一个预算左右超时";
    EXPECT_EQ(MemberStatus(domain[1]), static_cast<uint32_t>(sim::runtime::COMM_STATUS_DESTROYED));
    EXPECT_EQ(MemberStatus(domain[2]), static_cast<uint32_t>(sim::runtime::COMM_STATUS_ACTIVE));
    EXPECT_EQ(MemberStatus(domain[3]), static_cast<uint32_t>(sim::runtime::COMM_STATUS_ACTIVE));

    const std::string logText = LogText();
    EXPECT_NE(
        logText.find("destroyedCount=2, undestroyedCount=2 undestroyedFirstRanks=[2,3] undestroyedTruncated=false"),
        std::string::npos)
        << logText;
}

// 未到齐成员恰好 16 个：全部列出且不标记截断(截断判定的边界)。
TEST_F(SimRunnerCommonDestroySyncTest, MarkAndSyncDestroy_Exactly16Undestroyed_ListsAllWithoutTruncation)
{
    constexpr uint32_t kRankSize = 17U;
    const auto domain
        = InsertDestroySyncDomain("destroy_sync_16", 9005ULL, kRankSize, sim::runtime::COMM_STATUS_ACTIVE);
    for (uint64_t memberId : domain) {
        ASSERT_NE(memberId, 0U);
    }

    EXPECT_FALSE(sim::runtime::MarkAndSyncCommunicatorDestroy(domain[0]));

    const std::string logText = LogText();
    EXPECT_NE(
        logText.find("undestroyedCount=16 undestroyedFirstRanks=[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16] "
                     "undestroyedTruncated=false"),
        std::string::npos)
        << logText;
}

// 未到齐成员超过 16 个：按 rank_id 升序只列前 16 个并标记截断；本 rank(此处为 rank 5)已销毁，不在列表中。
TEST_F(SimRunnerCommonDestroySyncTest, MarkAndSyncDestroy_MoreThan16Undestroyed_TruncatesSummaryToFirst16Ascending)
{
    constexpr uint32_t kRankSize = 20U;
    constexpr uint32_t kSelfRank = 5U;
    const auto domain
        = InsertDestroySyncDomain("destroy_sync_truncate", 9006ULL, kRankSize, sim::runtime::COMM_STATUS_ACTIVE);
    for (uint64_t memberId : domain) {
        ASSERT_NE(memberId, 0U);
    }

    EXPECT_FALSE(sim::runtime::MarkAndSyncCommunicatorDestroy(domain[kSelfRank]));

    const std::string logText = LogText();
    EXPECT_NE(
        logText.find("destroyedCount=1, undestroyedCount=19 "
                     "undestroyedFirstRanks=[0,1,2,3,4,6,7,8,9,10,11,12,13,14,15,16] undestroyedTruncated=true"),
        std::string::npos)
        << logText;
}
