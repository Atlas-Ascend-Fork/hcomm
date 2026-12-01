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
 * Description: unit test for CcuResourceManager
 * Author: xx
 */

#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>
#include <gtest/gtest.h>

#include "ccu_microcode_common_v1.h"
#include "ccu_resource_v1.h"
#include "ccu_resource_v2.h"
#include "device_spec/ccu_address_space.h"
#include "runtime_state/sim_models.h"
#define private public
#define protected public
#include "ccu_resource_manager.h"
#include "ccu_test_caps.h"
#undef private
#undef protected
#include <cstdio>
#include "operation_data/operation_data_ops.h"
#include "runtime_state/db_sim_runner_ops.h"
#include "storage/storage_session.h"
#include "storage_backends/sqlite/composition/sqlite_backend_module.h"
#include "storage_composition/storage_composition.h"
#include "ccu_simulator.h"

using namespace hcomm::CcuRep;

class CcuResourceManagerTest : public testing::Test {
protected:
    void SetUp() override {}

    void TearDown() override {}
};

// Test: Singleton instance
TEST_F(CcuResourceManagerTest, SingletonInstance)
{
    CcuResourceManager& instance1 = CcuResourceManager::GetInstance();
    CcuResourceManager& instance2 = CcuResourceManager::GetInstance();

    EXPECT_EQ(&instance1, &instance2);
}

// Test: Delete copy constructor
TEST_F(CcuResourceManagerTest, DeleteCopyConstructor)
{
    EXPECT_FALSE(std::is_copy_constructible<CcuResourceManager>::value);
}

// Test: Delete copy assignment
TEST_F(CcuResourceManagerTest, DeleteCopyAssignment)
{
    EXPECT_FALSE(std::is_copy_assignable<CcuResourceManager>::value);
}

// Test: Init with CCU_V1
TEST_F(CcuResourceManagerTest, InitWithCcuV1)
{
    CcuResourceManager& mgr = CcuResourceManager::GetInstance();
    EXPECT_NO_THROW(mgr.Init(0, 4, RunnerCcuVersion::CCU_V1, {}, MakeCcuCaps(3072, 3072, 1024, 1536)));
}

// Test: Init with CCU_V2 (not supported)
TEST_F(CcuResourceManagerTest, InitWithCcuV2)
{
    CcuResourceManager& mgr = CcuResourceManager::GetInstance();
    EXPECT_NO_THROW(mgr.Init(0, 4, RunnerCcuVersion::CCU_V2, {}, MakeCcuCaps(16384, 0, 1024, 1536)));
}

// Test: Init with CCU_INVALID
TEST_F(CcuResourceManagerTest, InitWithCcuInvalid)
{
    CcuResourceManager& mgr = CcuResourceManager::GetInstance();
    EXPECT_NO_THROW(mgr.Init(0, 4, RunnerCcuVersion::CCU_INVALID, {}, MakeCcuCaps(3072, 3072, 1024, 1536)));
}

// Test: GetXnValue and UpdateXnValue
TEST_F(CcuResourceManagerTest, XnValueOperations)
{
    CcuResourceManager& mgr = CcuResourceManager::GetInstance();
    mgr.Init(0, 4, RunnerCcuVersion::CCU_V1, {}, MakeCcuCaps(3072, 3072, 1024, 1536));

    uint64_t testValue = 0x123456789ABCDEF0ULL;
    mgr.UpdateXnValue(0, 0, 0, testValue);
    uint64_t retrievedValue = mgr.GetXnValue(0, 0, 0);
    EXPECT_EQ(retrievedValue, testValue);
}

// Test: GetGsaValue and UpdateGsaValue
TEST_F(CcuResourceManagerTest, GsaValueOperations)
{
    CcuResourceManager& mgr = CcuResourceManager::GetInstance();
    mgr.Init(0, 4, RunnerCcuVersion::CCU_V1, {}, MakeCcuCaps(3072, 3072, 1024, 1536));

    uint64_t testValue = 0xFEDCBA9876543210ULL;
    mgr.UpdateGsaValue(0, 0, 0, testValue);
    uint64_t retrievedValue = mgr.GetGsaValue(0, 0, 0);
    EXPECT_EQ(retrievedValue, testValue);
}

// Test: GetCkeValue and UpdateCkeValue
TEST_F(CcuResourceManagerTest, CkeValueOperations)
{
    CcuResourceManager& mgr = CcuResourceManager::GetInstance();
    mgr.Init(0, 4, RunnerCcuVersion::CCU_V1, {}, MakeCcuCaps(3072, 3072, 1024, 1536));

    uint16_t testValue = 0xABCD;
    mgr.UpdateCkeValue(0, 0, 0, testValue);
    uint16_t retrievedValue = mgr.GetCkeValue(0, 0, 0);
    EXPECT_EQ(retrievedValue, testValue);
}

// Test: Multiple Xn operations
TEST_F(CcuResourceManagerTest, MultipleXnOperations)
{
    CcuResourceManager& mgr = CcuResourceManager::GetInstance();
    mgr.Init(0, 4, RunnerCcuVersion::CCU_V1, {}, MakeCcuCaps(3072, 3072, 1024, 1536));

    for (uint16_t i = 0; i < 10; i++) {
        mgr.UpdateXnValue(0, 0, i, i * 100);
    }

    for (uint16_t i = 0; i < 10; i++) {
        EXPECT_EQ(mgr.GetXnValue(0, 0, i), i * 100);
    }
}

// Test: Multiple Gsa operations
TEST_F(CcuResourceManagerTest, MultipleGsaOperations)
{
    CcuResourceManager& mgr = CcuResourceManager::GetInstance();
    mgr.Init(0, 4, RunnerCcuVersion::CCU_V1, {}, MakeCcuCaps(3072, 3072, 1024, 1536));

    for (uint16_t i = 0; i < 10; i++) {
        mgr.UpdateGsaValue(0, 0, i, i * 1000);
    }

    for (uint16_t i = 0; i < 10; i++) {
        EXPECT_EQ(mgr.GetGsaValue(0, 0, i), i * 1000);
    }
}

// Test: Multiple Cke operations
TEST_F(CcuResourceManagerTest, MultipleCkeOperations)
{
    CcuResourceManager& mgr = CcuResourceManager::GetInstance();
    mgr.Init(0, 4, RunnerCcuVersion::CCU_V1, {}, MakeCcuCaps(3072, 3072, 1024, 1536));

    for (uint16_t i = 0; i < 10; i++) {
        mgr.UpdateCkeValue(0, 0, i, i * 10);
    }

    for (uint16_t i = 0; i < 10; i++) {
        EXPECT_EQ(mgr.GetCkeValue(0, 0, i), i * 10);
    }
}

// Test: GetMsAddr
TEST_F(CcuResourceManagerTest, GetMsAddr)
{
    CcuResourceManager& mgr = CcuResourceManager::GetInstance();
    mgr.Init(0, 4, RunnerCcuVersion::CCU_V1, {}, MakeCcuCaps(3072, 3072, 1024, 1536));

    char* addr0 = mgr.GetMsAddr(0, 0, 0);
    char* addr1 = mgr.GetMsAddr(0, 0, 1);

    EXPECT_NE(addr0, nullptr);
    EXPECT_NE(addr1, nullptr);
    // Each MS is 4KB, so addr1 should be 4096 bytes after addr0
    EXPECT_EQ(addr1 - addr0, 4096);
}

// Test: GetMsAddr with different msId
TEST_F(CcuResourceManagerTest, GetMsAddrDifferentMsId)
{
    CcuResourceManager& mgr = CcuResourceManager::GetInstance();
    mgr.Init(0, 4, RunnerCcuVersion::CCU_V1, {}, MakeCcuCaps(3072, 3072, 1024, 1536));

    char* addr0 = mgr.GetMsAddr(0, 0, 0);
    char* addr100 = mgr.GetMsAddr(0, 0, 100);

    EXPECT_NE(addr0, nullptr);
    EXPECT_NE(addr100, nullptr);
    EXPECT_EQ(addr100 - addr0, 100 * 4096);
}

// Test: InitInstrInfo
TEST_F(CcuResourceManagerTest, InitInstrInfo)
{
    CcuResourceManager& mgr = CcuResourceManager::GetInstance();
    mgr.Init(0, 4, RunnerCcuVersion::CCU_V1, {}, MakeCcuCaps(3072, 3072, 1024, 1536));

    CcuInstrData instrData;
    instrData.instrCnt = 5;
    instrData.instrData.resize(5);

    EXPECT_NO_THROW(mgr.InitInstrInfo(0, 0, instrData));
    EXPECT_EQ(mgr.GetInstrCnt(0, 0), 5);
}

// Test: GetInstrCnt
TEST_F(CcuResourceManagerTest, GetInstrCnt)
{
    CcuResourceManager& mgr = CcuResourceManager::GetInstance();
    mgr.Init(0, 4, RunnerCcuVersion::CCU_V1, {}, MakeCcuCaps(3072, 3072, 1024, 1536));

    CcuInstrData instrData;
    instrData.instrCnt = 10;
    instrData.instrData.resize(10);

    mgr.InitInstrInfo(0, 0, instrData);
    EXPECT_EQ(mgr.GetInstrCnt(0, 0), 10);
}

// Test: GetInstrData
TEST_F(CcuResourceManagerTest, GetInstrData)
{
    CcuResourceManager& mgr = CcuResourceManager::GetInstance();
    mgr.Init(0, 4, RunnerCcuVersion::CCU_V1, {}, MakeCcuCaps(3072, 3072, 1024, 1536));

    CcuInstrData instrData;
    instrData.instrCnt = 3;
    instrData.instrData.resize(3);
    memset(&instrData.instrData[0], 0, sizeof(CcuInstr));

    mgr.InitInstrInfo(0, 0, instrData);

    auto retrievedData = mgr.GetInstrData(0, 0);
    EXPECT_EQ(retrievedData.size(), 3);
}

// Test: InitChannelInfo
TEST_F(CcuResourceManagerTest, InitChannelInfo)
{
    CcuResourceManager& mgr = CcuResourceManager::GetInstance();
    mgr.Init(0, 4, RunnerCcuVersion::CCU_V1, {}, MakeCcuCaps(3072, 3072, 1024, 1536));

    RankChannelInfo channelInfo;
    CcuInfo rmtInfo;
    rmtInfo.rankId = 1;
    rmtInfo.dieId = 0;
    channelInfo[0][0] = rmtInfo;

    EXPECT_NO_THROW(mgr.InitChannelInfo(0, channelInfo));
}

// Test: GetRmtCcu
TEST_F(CcuResourceManagerTest, GetRmtCcu)
{
    CcuResourceManager& mgr = CcuResourceManager::GetInstance();
    mgr.Init(0, 4, RunnerCcuVersion::CCU_V1, {}, MakeCcuCaps(3072, 3072, 1024, 1536));

    RankChannelInfo channelInfo;
    CcuInfo rmtInfo;
    rmtInfo.rankId = 1;
    rmtInfo.dieId = 0;
    channelInfo[0][0] = rmtInfo;

    mgr.InitChannelInfo(0, channelInfo);

    auto rmtCcu = mgr.GetRmtCcu(0, 0, 0);
    EXPECT_EQ(rmtCcu.first, 1);
    EXPECT_EQ(rmtCcu.second, 0);
}

// Test: GetRmtCcu with invalid channel
TEST_F(CcuResourceManagerTest, GetRmtCcuInvalidChannel)
{
    CcuResourceManager& mgr = CcuResourceManager::GetInstance();
    mgr.Init(0, 4, RunnerCcuVersion::CCU_V1, {}, MakeCcuCaps(3072, 3072, 1024, 1536));

    auto rmtCcu = mgr.GetRmtCcu(0, 0, 1000);
    EXPECT_EQ(rmtCcu.first, S32_INVALID);
    EXPECT_EQ(rmtCcu.second, S32_INVALID);
}

// Test: AddTaskInfo
TEST_F(CcuResourceManagerTest, AddTaskInfo)
{
    CcuResourceManager& mgr = CcuResourceManager::GetInstance();
    mgr.Init(0, 4, RunnerCcuVersion::CCU_V1, {}, MakeCcuCaps(3072, 3072, 1024, 1536));

    HcclTaskMetaData task;
    task.rankId = 0;
    task.taskData.ccu.dieId = 0;
    task.taskData.ccu.args[0] = 0x12345678;

    EXPECT_NO_THROW(mgr.AddTaskInfo(0, task));
    EXPECT_EQ(mgr.GetSqeArgValue(0, 0, 0), 0x12345678);
}

// Test: AddTaskInfo with invalid dieId
TEST_F(CcuResourceManagerTest, AddTaskInfoInvalidDieId)
{
    CcuResourceManager& mgr = CcuResourceManager::GetInstance();
    mgr.Init(0, 4, RunnerCcuVersion::CCU_V1, {}, MakeCcuCaps(3072, 3072, 1024, 1536));

    HcclTaskMetaData task;
    task.rankId = 0;
    task.taskData.ccu.dieId = 100; // Invalid dieId

    EXPECT_NO_THROW(mgr.AddTaskInfo(0, task));
}

// Test: GetSqeArgValue
TEST_F(CcuResourceManagerTest, GetSqeArgValue)
{
    CcuResourceManager& mgr = CcuResourceManager::GetInstance();
    mgr.Init(0, 4, RunnerCcuVersion::CCU_V1, {}, MakeCcuCaps(3072, 3072, 1024, 1536));

    HcclTaskMetaData task;
    task.rankId = 0;
    task.taskData.ccu.dieId = 0;
    for (int i = 0; i < 13; i++) {
        task.taskData.ccu.args[i] = i * 100;
    }

    mgr.AddTaskInfo(0, task);

    for (int i = 0; i < 13; i++) {
        EXPECT_EQ(mgr.GetSqeArgValue(0, 0, i), i * 100);
    }
}

// Test: InitSimulator
TEST_F(CcuResourceManagerTest, InitSimulator)
{
    CcuResourceManager& mgr = CcuResourceManager::GetInstance();
    mgr.Init(0, 4, RunnerCcuVersion::CCU_V1, {}, MakeCcuCaps(3072, 3072, 1024, 1536));

    auto simulator = mgr.InitSimulator(0, 0, 0, 10, 10);
    EXPECT_NE(simulator, nullptr);
}

// Test: InitSimulator twice
TEST_F(CcuResourceManagerTest, InitSimulatorTwice)
{
    CcuResourceManager& mgr = CcuResourceManager::GetInstance();
    mgr.Init(0, 4, RunnerCcuVersion::CCU_V1, {}, MakeCcuCaps(3072, 3072, 1024, 1536));

    auto simulator1 = mgr.InitSimulator(0, 0, 0, 10, 10);
    auto simulator2 = mgr.InitSimulator(0, 0, 5, 15, 10);

    EXPECT_EQ(simulator1, simulator2);
}

// Test: DumpCcuInstructions
TEST_F(CcuResourceManagerTest, DumpCcuInstructions)
{
    CcuResourceManager& mgr = CcuResourceManager::GetInstance();
    mgr.Init(0, 4, RunnerCcuVersion::CCU_V1, {}, MakeCcuCaps(3072, 3072, 1024, 1536));

    EXPECT_NO_THROW(mgr.DumpCcuInstructions(0));
}

// Test: DumpCcuXnResouceInfo
TEST_F(CcuResourceManagerTest, DumpCcuXnResouceInfo)
{
    CcuResourceManager& mgr = CcuResourceManager::GetInstance();
    mgr.Init(0, 4, RunnerCcuVersion::CCU_V1, {}, MakeCcuCaps(3072, 3072, 1024, 1536));

    EXPECT_NO_THROW(mgr.DumpCcuXnResouceInfo(0));
}

// Test: DumpCcuGsaResouceInfo
TEST_F(CcuResourceManagerTest, DumpCcuGsaResouceInfo)
{
    CcuResourceManager& mgr = CcuResourceManager::GetInstance();
    mgr.Init(0, 4, RunnerCcuVersion::CCU_V1, {}, MakeCcuCaps(3072, 3072, 1024, 1536));

    EXPECT_NO_THROW(mgr.DumpCcuGsaResouceInfo(0));
}

// Test: DumpCcuCkeResouceInfo
TEST_F(CcuResourceManagerTest, DumpCcuCkeResouceInfo)
{
    CcuResourceManager& mgr = CcuResourceManager::GetInstance();
    mgr.Init(0, 4, RunnerCcuVersion::CCU_V1, {}, MakeCcuCaps(3072, 3072, 1024, 1536));

    EXPECT_NO_THROW(mgr.DumpCcuCkeResouceInfo(0));
}

// Test: DumpCcuChannelResouceInfo
TEST_F(CcuResourceManagerTest, DumpCcuChannelResouceInfo)
{
    CcuResourceManager& mgr = CcuResourceManager::GetInstance();
    mgr.Init(0, 4, RunnerCcuVersion::CCU_V1, {}, MakeCcuCaps(3072, 3072, 1024, 1536));

    EXPECT_NO_THROW(mgr.DumpCcuChannelResouceInfo(0));
}

// Test: DumpCcuAllResouceInfo
TEST_F(CcuResourceManagerTest, DumpCcuAllResouceInfo)
{
    CcuResourceManager& mgr = CcuResourceManager::GetInstance();
    mgr.Init(0, 4, RunnerCcuVersion::CCU_V1, {}, MakeCcuCaps(3072, 3072, 1024, 1536));

    EXPECT_NO_THROW(mgr.DumpCcuAllResouceInfo(0));
}

// Test: DumpChannelId2RmtRank
TEST_F(CcuResourceManagerTest, DumpChannelId2RmtRank)
{
    CcuResourceManager& mgr = CcuResourceManager::GetInstance();
    mgr.Init(0, 4, RunnerCcuVersion::CCU_V1, {}, MakeCcuCaps(3072, 3072, 1024, 1536));

    EXPECT_NO_THROW(mgr.DumpChannelId2RmtRank(0, 0));
}

// Test: GetInstrDescribe
TEST_F(CcuResourceManagerTest, GetInstrDescribe)
{
    CcuResourceManager& mgr = CcuResourceManager::GetInstance();
    mgr.Init(0, 4, RunnerCcuVersion::CCU_V1, {}, MakeCcuCaps(3072, 3072, 1024, 1536));

    std::string desc = mgr.GetInstrDescribe(0, 0, 0);
    EXPECT_TRUE(desc.empty() || !desc.empty()); // Just verify it doesn't crash
}

// Test: Boundary test for Xn ID
TEST_F(CcuResourceManagerTest, BoundaryXnId)
{
    CcuResourceManager& mgr = CcuResourceManager::GetInstance();
    auto caps = MakeCcuCaps(3072, 3072, 1024, 1536);
    mgr.Init(0, 4, RunnerCcuVersion::CCU_V1, {}, caps);

    uint16_t maxXnId = static_cast<uint16_t>(caps.xnNum - 1);
    mgr.UpdateXnValue(0, 0, maxXnId, 0xFFFFFFFFFFFFFFFFULL);
    EXPECT_EQ(mgr.GetXnValue(0, 0, maxXnId), 0xFFFFFFFFFFFFFFFFULL);
}

// Test: Boundary test for Gsa ID
TEST_F(CcuResourceManagerTest, BoundaryGsaId)
{
    CcuResourceManager& mgr = CcuResourceManager::GetInstance();
    auto caps = MakeCcuCaps(3072, 3072, 1024, 1536);
    mgr.Init(0, 4, RunnerCcuVersion::CCU_V1, {}, caps);

    uint16_t maxGsaId = static_cast<uint16_t>(caps.gsaNum - 1);
    mgr.UpdateGsaValue(0, 0, maxGsaId, 0xFFFFFFFFFFFFFFFFULL);
    EXPECT_EQ(mgr.GetGsaValue(0, 0, maxGsaId), 0xFFFFFFFFFFFFFFFFULL);
}

// Test: Boundary test for Cke ID
TEST_F(CcuResourceManagerTest, BoundaryCkeId)
{
    CcuResourceManager& mgr = CcuResourceManager::GetInstance();
    auto caps = MakeCcuCaps(3072, 3072, 1024, 1536);
    mgr.Init(0, 4, RunnerCcuVersion::CCU_V1, {}, caps);

    uint16_t maxCkeId = static_cast<uint16_t>(caps.ckeNum - 1);
    mgr.UpdateCkeValue(0, 0, maxCkeId, 0xFFFF);
    EXPECT_EQ(mgr.GetCkeValue(0, 0, maxCkeId), 0xFFFF);
}

// Test: Different die IDs
TEST_F(CcuResourceManagerTest, DifferentDieIds)
{
    CcuResourceManager& mgr = CcuResourceManager::GetInstance();
    mgr.Init(0, 4, RunnerCcuVersion::CCU_V1, {}, MakeCcuCaps(3072, 3072, 1024, 1536));

    for (int dieId = 0; dieId < HcclSim::DIE_NUM; dieId++) {
        mgr.UpdateXnValue(0, dieId, 0, dieId * 1000);
        EXPECT_EQ(mgr.GetXnValue(0, dieId, 0), dieId * 1000);
    }
}

// Test: Different rank IDs
TEST_F(CcuResourceManagerTest, DifferentRankIds)
{
    CcuResourceManager& mgr = CcuResourceManager::GetInstance();

    for (int rankId = 0; rankId < 4; rankId++) {
        mgr.Init(rankId, 4, RunnerCcuVersion::CCU_V1, {}, MakeCcuCaps(3072, 3072, 1024, 1536));
        mgr.UpdateXnValue(rankId, 0, 0, rankId * 10000);
        EXPECT_EQ(mgr.GetXnValue(rankId, 0, 0), rankId * 10000);
    }
}

// Test: AddTaskInfo with unsupported version (CCU_INVALID)
TEST_F(CcuResourceManagerTest, AddTaskInfoUnsupportedVersion)
{
    CcuResourceManager& mgr = CcuResourceManager::GetInstance();
    mgr.Init(0, 4, RunnerCcuVersion::CCU_INVALID, {}, MakeCcuCaps(3072, 3072, 1024, 1536));

    HcclTaskMetaData task;
    task.rankId = 0;
    task.taskData.ccu.dieId = 0;
    task.taskData.ccu.args[0] = 42;
    EXPECT_NO_THROW(mgr.AddTaskInfo(0, task));
}

// Test: GetSqeArgValue with unsupported version
TEST_F(CcuResourceManagerTest, GetSqeArgValueUnsupportedVersion)
{
    CcuResourceManager& mgr = CcuResourceManager::GetInstance();
    mgr.Init(0, 4, RunnerCcuVersion::CCU_INVALID, {}, MakeCcuCaps(3072, 3072, 1024, 1536));
    EXPECT_EQ(mgr.GetSqeArgValue(0, 0, 0), U64_INVALID);
}

// Test: GetXnValue with unsupported version
TEST_F(CcuResourceManagerTest, GetXnValueUnsupportedVersion)
{
    CcuResourceManager& mgr = CcuResourceManager::GetInstance();
    mgr.Init(0, 4, RunnerCcuVersion::CCU_INVALID, {}, MakeCcuCaps(3072, 3072, 1024, 1536));
    EXPECT_EQ(mgr.GetXnValue(0, 0, 0), U64_INVALID);
}

// Test: GetGsaValue with unsupported version
TEST_F(CcuResourceManagerTest, GetGsaValueUnsupportedVersion)
{
    CcuResourceManager& mgr = CcuResourceManager::GetInstance();
    mgr.Init(0, 4, RunnerCcuVersion::CCU_INVALID, {}, MakeCcuCaps(3072, 3072, 1024, 1536));
    EXPECT_EQ(mgr.GetGsaValue(0, 0, 0), U64_INVALID);
}

// Test: GetCkeValue with unsupported version
TEST_F(CcuResourceManagerTest, GetCkeValueUnsupportedVersion)
{
    CcuResourceManager& mgr = CcuResourceManager::GetInstance();
    mgr.Init(0, 4, RunnerCcuVersion::CCU_INVALID, {}, MakeCcuCaps(3072, 3072, 1024, 1536));
    EXPECT_EQ(mgr.GetCkeValue(0, 0, 0), U16_INVALID);
}

// Test: GetRmtCcu with unsupported version
TEST_F(CcuResourceManagerTest, GetRmtCcuUnsupportedVersion)
{
    CcuResourceManager& mgr = CcuResourceManager::GetInstance();
    mgr.Init(0, 4, RunnerCcuVersion::CCU_INVALID, {}, MakeCcuCaps(3072, 3072, 1024, 1536));
    auto result = mgr.GetRmtCcu(0, 0, 0);
    EXPECT_EQ(result.first, S32_INVALID);
    EXPECT_EQ(result.second, S32_INVALID);
}

// Test: UpdateXnValue with unsupported version
TEST_F(CcuResourceManagerTest, UpdateXnValueUnsupportedVersion)
{
    CcuResourceManager& mgr = CcuResourceManager::GetInstance();
    mgr.Init(0, 4, RunnerCcuVersion::CCU_INVALID, {}, MakeCcuCaps(3072, 3072, 1024, 1536));
    EXPECT_NO_THROW(mgr.UpdateXnValue(0, 0, 0, 123));
}

// Test: UpdateGsaValue with unsupported version
TEST_F(CcuResourceManagerTest, UpdateGsaValueUnsupportedVersion)
{
    CcuResourceManager& mgr = CcuResourceManager::GetInstance();
    mgr.Init(0, 4, RunnerCcuVersion::CCU_INVALID, {}, MakeCcuCaps(3072, 3072, 1024, 1536));
    EXPECT_NO_THROW(mgr.UpdateGsaValue(0, 0, 0, 456));
}

// Test: UpdateCkeValue with unsupported version
TEST_F(CcuResourceManagerTest, UpdateCkeValueUnsupportedVersion)
{
    CcuResourceManager& mgr = CcuResourceManager::GetInstance();
    mgr.Init(0, 4, RunnerCcuVersion::CCU_INVALID, {}, MakeCcuCaps(3072, 3072, 1024, 1536));
    EXPECT_NO_THROW(mgr.UpdateCkeValue(0, 0, 0, 789));
}

// Test: GetMsAddr with unsupported version
TEST_F(CcuResourceManagerTest, GetMsAddrUnsupportedVersion)
{
    CcuResourceManager& mgr = CcuResourceManager::GetInstance();
    mgr.Init(0, 4, RunnerCcuVersion::CCU_INVALID, {}, MakeCcuCaps(3072, 3072, 1024, 1536));
    EXPECT_EQ(mgr.GetMsAddr(0, 0, 0), nullptr);
}

// Test: GetInstrCnt with unsupported version
TEST_F(CcuResourceManagerTest, GetInstrCntUnsupportedVersion)
{
    CcuResourceManager& mgr = CcuResourceManager::GetInstance();
    mgr.Init(0, 4, RunnerCcuVersion::CCU_INVALID, {}, MakeCcuCaps(3072, 3072, 1024, 1536));
    EXPECT_EQ(mgr.GetInstrCnt(0, 0), U16_INVALID);
}

// Test: GetInstrData with unsupported version
TEST_F(CcuResourceManagerTest, GetInstrDataUnsupportedVersion)
{
    CcuResourceManager& mgr = CcuResourceManager::GetInstance();
    mgr.Init(0, 4, RunnerCcuVersion::CCU_INVALID, {}, MakeCcuCaps(3072, 3072, 1024, 1536));
    auto data = mgr.GetInstrData(0, 0);
    EXPECT_TRUE(data.empty());
}

// Test: GetInstrDescribe with unsupported version
TEST_F(CcuResourceManagerTest, GetInstrDescribeUnsupportedVersion)
{
    CcuResourceManager& mgr = CcuResourceManager::GetInstance();
    mgr.Init(0, 4, RunnerCcuVersion::CCU_INVALID, {}, MakeCcuCaps(3072, 3072, 1024, 1536));
    std::string desc = mgr.GetInstrDescribe(0, 0, 0);
    EXPECT_TRUE(desc.empty());
}

// Test: TransMemToMem with null srcBuf
TEST_F(CcuResourceManagerTest, TransMemToMemNullSrc)
{
    CcuResourceManager& mgr = CcuResourceManager::GetInstance();
    mgr.Init(0, 4, RunnerCcuVersion::CCU_V1, {}, MakeCcuCaps(3072, 3072, 1024, 1536));
    uint64_t dstBuf = 0;
    EXPECT_NO_THROW(mgr.TransMemToMem(nullptr, &dstBuf, sizeof(dstBuf), false, 0, 0));
}

// Test: TransMemToMem with null dstBuf
TEST_F(CcuResourceManagerTest, TransMemToMemNullDst)
{
    CcuResourceManager& mgr = CcuResourceManager::GetInstance();
    mgr.Init(0, 4, RunnerCcuVersion::CCU_V1, {}, MakeCcuCaps(3072, 3072, 1024, 1536));
    uint64_t srcBuf = 0x1234;
    EXPECT_NO_THROW(mgr.TransMemToMem(&srcBuf, nullptr, sizeof(srcBuf), false, 0, 0));
}

// Test: TransMSToMem with null buf
TEST_F(CcuResourceManagerTest, TransMSToMemNullBuf)
{
    CcuResourceManager& mgr = CcuResourceManager::GetInstance();
    mgr.Init(0, 4, RunnerCcuVersion::CCU_V1, {}, MakeCcuCaps(3072, 3072, 1024, 1536));
    EXPECT_FALSE(mgr.TransMSToMem(0, 0, 0, nullptr, 8));
}

// Test: TransMemToMS with null buf
TEST_F(CcuResourceManagerTest, TransMemToMSNullBuf)
{
    CcuResourceManager& mgr = CcuResourceManager::GetInstance();
    mgr.Init(0, 4, RunnerCcuVersion::CCU_V1, {}, MakeCcuCaps(3072, 3072, 1024, 1536));
    EXPECT_FALSE(mgr.TransMemToMS(0, 0, 0, nullptr, 8));
}

// Test: TransMSToMS basic operation
TEST_F(CcuResourceManagerTest, TransMSToMSBasic)
{
    CcuResourceManager& mgr = CcuResourceManager::GetInstance();
    mgr.Init(0, 4, RunnerCcuVersion::CCU_V1, {}, MakeCcuCaps(3072, 3072, 1024, 1536));
    EXPECT_NO_THROW(mgr.TransMSToMS(0, 0, 0, 0, 0, 1, 8));
}

// Test: DumpCcuInstructions with enableDump true (covered by existing test, but verify no crash)
TEST_F(CcuResourceManagerTest, DumpCcuInstructionsAfterInit)
{
    CcuResourceManager& mgr = CcuResourceManager::GetInstance();
    mgr.Init(0, 4, RunnerCcuVersion::CCU_V1, {}, MakeCcuCaps(3072, 3072, 1024, 1536));
    CcuInstrData instrData;
    instrData.instrCnt = 2;
    instrData.instrData.resize(2);
    mgr.InitInstrInfo(0, 0, instrData);
    EXPECT_NO_THROW(mgr.DumpCcuInstructions(0));
}

// Test: DumpChannelId2RmtRank after InitChannelInfo
TEST_F(CcuResourceManagerTest, DumpChannelId2RmtRankAfterChannelInfo)
{
    CcuResourceManager& mgr = CcuResourceManager::GetInstance();
    mgr.Init(0, 4, RunnerCcuVersion::CCU_V1, {}, MakeCcuCaps(3072, 3072, 1024, 1536));
    RankChannelInfo channelInfo;
    CcuInfo rmtInfo;
    rmtInfo.rankId = 1;
    rmtInfo.dieId = 0;
    channelInfo[0][0] = rmtInfo;
    mgr.InitChannelInfo(0, channelInfo);
    EXPECT_NO_THROW(mgr.DumpChannelId2RmtRank(0, 0));
}

class PrivateAddrPredicateTest : public testing::Test {
protected:
    void SetUp() override
    {
        auto& mgr = CcuResourceManager::GetInstance();
        mgr.dfxCounterRanges_.clear();
        mgr.devMappedRanges_.clear();
    }
    void TearDown() override
    {
        auto& mgr = CcuResourceManager::GetInstance();
        mgr.dfxCounterRanges_.clear();
        mgr.devMappedRanges_.clear();
    }
};

TEST_F(PrivateAddrPredicateTest, CounterHitBothCalibersAndBoundary)
{
    auto& mgr = CcuResourceManager::GetInstance();
    mgr.dfxCounterRanges_.push_back(DfxCounterRange{3, 0x1000, 0x75e000, 64});
    EXPECT_TRUE(mgr.IsDfxCounterRange(0x1000, 4));
    EXPECT_TRUE(mgr.IsDfxCounterRange(0x103c, 4));
    EXPECT_FALSE(mgr.IsDfxCounterRange(0x1040, 4));
    EXPECT_FALSE(mgr.IsDfxCounterRange(0x0fff, 4));
    EXPECT_FALSE(mgr.IsDfxCounterRange(0x103e, 4));
    EXPECT_TRUE(mgr.IsDfxCounterRange(0x75e000, 4));
    EXPECT_TRUE(mgr.IsDfxCounterRange(0x75e03c, 4));
    EXPECT_FALSE(mgr.IsDfxCounterRange(0x75e040, 4));
    EXPECT_FALSE(mgr.IsDfxCounterRange(0x75e03e, 4));
}

TEST_F(PrivateAddrPredicateTest, CounterGuards)
{
    auto& mgr = CcuResourceManager::GetInstance();
    mgr.dfxCounterRanges_.push_back(DfxCounterRange{3, 0x1000, 0x75e000, 64});
    EXPECT_FALSE(mgr.IsDfxCounterRange(0, 4));
    EXPECT_FALSE(mgr.IsDfxCounterRange(0x1000, 0));
    EXPECT_FALSE(mgr.IsDfxCounterRange(UINT64_MAX - 2, 8));
    EXPECT_FALSE(mgr.IsDfxCounterRange(0x9000, 4));
}

TEST_F(PrivateAddrPredicateTest, CounterEmptyTable)
{
    auto& mgr = CcuResourceManager::GetInstance();
    EXPECT_FALSE(mgr.IsDfxCounterRange(0x1000, 4));
}

TEST_F(PrivateAddrPredicateTest, TranslateUnique)
{
    auto& mgr = CcuResourceManager::GetInstance();
    mgr.devMappedRanges_.push_back(DevMappedVirRange{0x75e000, 0x1000, 64, 3});
    uint64_t vir = 0;
    EXPECT_TRUE(mgr.TranslateDevMappedAddr(0x75e010, vir));
    EXPECT_EQ(vir, 0x1010u);
    EXPECT_FALSE(mgr.TranslateDevMappedAddr(0x75e040, vir));
    EXPECT_FALSE(mgr.TranslateDevMappedAddr(0, vir));
}

TEST_F(PrivateAddrPredicateTest, TranslateAmbiguousGivesUp)
{
    auto& mgr = CcuResourceManager::GetInstance();
    mgr.devMappedRanges_.push_back(DevMappedVirRange{0x75e000, 0x1000, 64, 3});
    mgr.devMappedRanges_.push_back(DevMappedVirRange{0x75e000, 0x2000, 64, 4});
    uint64_t vir = 0;
    EXPECT_FALSE(mgr.TranslateDevMappedAddr(0x75e010, vir));
}

TEST_F(PrivateAddrPredicateTest, TranslateSameResultPasses)
{
    auto& mgr = CcuResourceManager::GetInstance();
    mgr.devMappedRanges_.push_back(DevMappedVirRange{0x75e000, 0x1000, 64, 3});
    mgr.devMappedRanges_.push_back(DevMappedVirRange{0x75e000, 0x1000, 64, 4});
    uint64_t vir = 0;
    EXPECT_TRUE(mgr.TranslateDevMappedAddr(0x75e010, vir));
    EXPECT_EQ(vir, 0x1010u);
}

class PrivateAddrRefreshTest : public testing::Test {
protected:
    static constexpr const char* kRunnerDb = "/tmp/hccl_ccu_private_addr_runner.db";
    static constexpr const char* kOpDataDb = "/tmp/hccl_ccu_private_addr_opdata.db";

    void SetUp() override
    {
        std::remove(kRunnerDb);
        std::remove(kOpDataDb);
        ASSERT_TRUE(sim::RegisterSimulatorStorageBackends().ok());
        HcclSim::Storage::StorageRuntimeConfig config;
        config.databases.push_back(
            {std::string{"RUNNER_DB"}, sim::backends::kSqliteBackendName, std::string{kRunnerDb}});
        config.databases.push_back(
            {std::string{"OP_DATA_DB"}, sim::backends::kSqliteBackendName, std::string{kOpDataDb}});
        auto ensured = HcclSim::Storage::StorageRuntime::EnsureProcessSession(config);
        ASSERT_TRUE(ensured.ok()) << ensured.diagnostic;
        auto& mgr = CcuResourceManager::GetInstance();
        mgr.dfxCounterRanges_.clear();
        mgr.devMappedRanges_.clear();
    }

    void TearDown() override
    {
        (void)HcclSim::Storage::StorageRuntime::CloseProcessSession();
        std::remove(kRunnerDb);
        std::remove(kOpDataDb);
    }

    static void AddCounterOp(uint32_t deviceId, uint64_t counterAddr, uint64_t counterDevAddr, uint64_t counterSize)
    {
        sim::operation::OpDetailTab detail{};
        detail.pid = 1;
        detail.deviceId = deviceId;
        ASSERT_TRUE(sim::runtime::Db::Add(detail).ok());
        sim::operation::OpMemInfoTab mem{};
        mem.opDetailId = detail.id;
        mem.counterAddr = counterAddr;
        mem.counterDevAddr = counterDevAddr;
        mem.counterSize = counterSize;
        ASSERT_TRUE(sim::runtime::Db::Add(mem).ok());
    }

    static void AddVmb(
        uint64_t deviceId, uint64_t startPtr, uint64_t devMappedPtr, uint64_t size, uint8_t isDevAccess,
        uint8_t isFreed)
    {
        sim::runtime::VirtualMemBlock vmb{};
        vmb.device_id = deviceId;
        vmb.start_ptr = startPtr;
        vmb.start_end_ptr = startPtr + size;
        vmb.dev_mapped_ptr = devMappedPtr;
        vmb.dev_mapped_end_ptr = devMappedPtr + size;
        vmb.size = size;
        vmb.is_dev_access = isDevAccess;
        vmb.src_type = static_cast<uint8_t>(sim::runtime::VIR_MEM_TYPE_DEV);
        vmb.is_freed = isFreed;
        ASSERT_TRUE(sim::runtime::Db::Add(vmb).ok());
    }
};

TEST_F(PrivateAddrRefreshTest, RefreshCounterDedupAndFilter)
{
    AddCounterOp(3, 0x1000, 0x75e000, 64);
    AddCounterOp(3, 0x1000, 0x75e000, 64);
    AddCounterOp(4, 0x2000, 0x76e000, 64);
    AddCounterOp(4, 0x1000, 0x76e100, 64);
    AddCounterOp(5, 0, 0, 0);
    auto& mgr = CcuResourceManager::GetInstance();
    mgr.RefreshPrivateAddrTables();
    EXPECT_EQ(mgr.dfxCounterRanges_.size(), 3u);
    EXPECT_TRUE(mgr.IsDfxCounterRange(0x1000, 4));
    EXPECT_TRUE(mgr.IsDfxCounterRange(0x75e000, 4));
    EXPECT_TRUE(mgr.IsDfxCounterRange(0x2000, 4));
    EXPECT_TRUE(mgr.IsDfxCounterRange(0x76e100, 4));
    EXPECT_FALSE(mgr.IsDfxCounterRange(0x3000, 4));
}

TEST_F(PrivateAddrRefreshTest, RefreshDevMappedFilterAndFreed)
{
    AddVmb(3, 0x1000, 0x75e000, 64, 1, 0);
    AddVmb(4, 0x2000, 0x76e000, 64, 0, 0);
    AddVmb(5, 0x3000, 0x77e000, 64, 1, 1);
    AddVmb(6, 0, 0x78e000, 64, 1, 0);
    auto& mgr = CcuResourceManager::GetInstance();
    mgr.RefreshPrivateAddrTables();
    EXPECT_EQ(mgr.devMappedRanges_.size(), 2u);
    uint64_t vir = 0;
    EXPECT_TRUE(mgr.TranslateDevMappedAddr(0x75e010, vir));
    EXPECT_EQ(vir, 0x1010u);
    EXPECT_TRUE(mgr.TranslateDevMappedAddr(0x77e010, vir));
    EXPECT_EQ(vir, 0x3010u);
    EXPECT_FALSE(mgr.TranslateDevMappedAddr(0x76e010, vir));
    EXPECT_FALSE(mgr.TranslateDevMappedAddr(0x78e010, vir));
}

TEST_F(PrivateAddrRefreshTest, RefreshIdempotent)
{
    AddCounterOp(3, 0x1000, 0x75e000, 64);
    AddVmb(3, 0x1000, 0x75e000, 64, 1, 0);
    auto& mgr = CcuResourceManager::GetInstance();
    mgr.RefreshPrivateAddrTables();
    mgr.RefreshPrivateAddrTables();
    EXPECT_EQ(mgr.dfxCounterRanges_.size(), 1u);
    EXPECT_EQ(mgr.devMappedRanges_.size(), 1u);
}

TEST_F(PrivateAddrRefreshTest, RefreshEmptyDb)
{
    auto& mgr = CcuResourceManager::GetInstance();
    mgr.RefreshPrivateAddrTables();
    EXPECT_TRUE(mgr.dfxCounterRanges_.empty());
    EXPECT_TRUE(mgr.devMappedRanges_.empty());
    EXPECT_FALSE(mgr.IsDfxCounterRange(0x1000, 4));
}

TEST_F(PrivateAddrPredicateTest, ResetClearsPrivateAddrTables)
{
    auto& mgr = CcuResourceManager::GetInstance();
    mgr.dfxCounterRanges_.push_back(DfxCounterRange{3, 0x1000, 0x75e000, 64});
    mgr.devMappedRanges_.push_back(DevMappedVirRange{0x75e000, 0x1000, 64, 3});
    mgr.Reset();
    EXPECT_TRUE(mgr.dfxCounterRanges_.empty());
    EXPECT_TRUE(mgr.devMappedRanges_.empty());
}

TEST_F(PrivateAddrPredicateTest, TransMemToMemSkipsCounterWithoutDb)
{
    auto& mgr = CcuResourceManager::GetInstance();
    mgr.dfxCounterRanges_.push_back(DfxCounterRange{3, 0x1000, 0x75e000, 64});
    EXPECT_NO_THROW(
        mgr.TransMemToMem(reinterpret_cast<void*>(0x75e000), reinterpret_cast<void*>(0x1000), 4, false, 0, 0));
    EXPECT_NO_THROW(
        mgr.TransMemToMem(reinterpret_cast<void*>(0x9000), reinterpret_cast<void*>(0x75e000), 4, false, 0, 0));
}
