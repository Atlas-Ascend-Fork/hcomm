/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// SQE 任务构造的地址解析回归（任务书 v3 §A/回归清单5）：三条数据面路径
// （SDMA memcpy/reduce、UDMA WRITE/READ/reduce、WriteWithNotify 数据段）改用
// ResolveTaskAddress 一次定位后，任务字段必须与输入语义一致；inline notify
// 分支不做地址解析；任一地址解析失败不插入伪造任务（无零偏移/零属主任务）。
// 完整身份链：OpDetailTab（CurrOpDetailId()）→ TaskIdentity；远端 EID →
// EndPoint → rmtDeviceId；通信域双成员 → GetCommRankByDeviceId。
#include <cstdint>
#include <cstring>
#include <gtest/gtest.h>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

#include "device_sqe_parse_stub.h"
#include "runtime_state/sim_tp_protocol.h"
#include "sim_transfer_coverage.h"
#include "hccl_device_pub.h"
#include "sim_capacity_limits.h"
#include "sim_ip_address.h"
#include "sqe_v82_stub.h"
#include "udma_data_struct_stub.h"
#include "operation_data/operation_data_ops.h"
#include "runtime_state/db_sim_runner_common.h"
#include "runtime_state/db_sim_runner_ops.h"
#include "runtime_state/sim_models.h"
#include "storage/internal/process_storage_context.h"
#include "storage/storage_runtime.h"
#include "storage/storage_session.h"
#include "sqlite/simulation_storage_test_helper.h"
#include "store/store_sim_run_mode.h"

namespace {
const std::string kRunnerDbPath = "/tmp/test_sqe_task_resolution_runner.db";
const std::string kOpDbPath = "/tmp/test_sqe_task_resolution_op.db";

// 固定映射布局（覆盖：本地设备普通块 / 远端设备块 / 本地映射但物理属主=远端）
constexpr uint64_t kLocalMapped = 0xA00000000ULL;
constexpr uint64_t kLocalStart = 0x10000000ULL;
constexpr uint64_t kRmtMapped = 0xB00000000ULL;
constexpr uint64_t kRmtStart = 0x30000000ULL;
constexpr uint64_t kCrossMapped = 0xC00000000ULL; // 本地设备映射、物理属主=远端设备
constexpr uint64_t kCrossStart = 0x50000000ULL;
constexpr uint64_t kBlockSize = 0x10000ULL;
constexpr uint64_t kUnmappedAddr = 0xDEAD0000000ULL; // 无任何 VMB 覆盖

uint64_t InsertPhyOwnedBy(uint64_t deviceId, const char* name)
{
    sim::runtime::PhyMemBlock phyMem{};
    phyMem.device_id = deviceId;
    snprintf(phyMem.name, sizeof(phyMem.name), "%s", name);
    phyMem.size = kBlockSize;
    phyMem.ref_count = 1;
    return runnerdb_test::InsertRecord<sim::runtime::PhyMemBlock>(phyMem);
}

uint64_t InsertDevVmb(uint64_t deviceId, uint64_t startPtr, uint64_t mappedPtr, uint64_t phyMemId)
{
    sim::runtime::VirtualMemBlock virMem{};
    virMem.start_ptr = startPtr;
    virMem.dev_mapped_ptr = mappedPtr;
    virMem.size = kBlockSize;
    virMem.ctx_id = 1;
    virMem.device_id = deviceId;
    virMem.phy_mem_id = phyMemId;
    virMem.owner_pid = 0;
    virMem.src_type = (uint8_t)sim::runtime::VIR_MEM_TYPE_DEV;
    return runnerdb_test::InsertRecord<sim::runtime::VirtualMemBlock>(virMem);
}

uint64_t InsertDevice(uint64_t physicalId)
{
    sim::runtime::Device device{};
    device.server_id = 1;
    device.logic_id = physicalId;
    device.physical_id = physicalId;
    return runnerdb_test::InsertRecord<sim::runtime::Device>(device);
}

/// 把 64 位地址拆进 SQE 的低/高 32 位字段
void SplitAddr(uint64_t addr, uint32_t& low, uint32_t& high)
{
    low = static_cast<uint32_t>(addr & 0xFFFFFFFFULL);
    high = static_cast<uint32_t>(addr >> 32);
}
} // namespace

class DeviceSqeTaskResolutionTest : public testing::Test {
protected:
    uint64_t localDevId{0};
    uint64_t rmtDevId{0};
    uint64_t selfCommId{0};
    uint32_t localRank{3};
    uint32_t rmtRank{7};
    uint8_t sqeEidBytes[HcclSim::URMA_EID_LEN]{};
    uint8_t remoteEidBytes[HcclSim::URMA_EID_LEN]{};

    void SetUp() override
    {
        ASSERT_TRUE(runnerdb_test::ResetTestSession(kRunnerDbPath, kOpDbPath));

        // 设备与物理块
        localDevId = InsertDevice(0);
        rmtDevId = InsertDevice(1);
        ASSERT_NE(localDevId, 0U);
        ASSERT_NE(rmtDevId, 0U);
        const uint64_t phyLocal = InsertPhyOwnedBy(localDevId, "sqe_phy_local");
        const uint64_t phyRmt = InsertPhyOwnedBy(rmtDevId, "sqe_phy_rmt");
        const uint64_t phyCross = InsertPhyOwnedBy(rmtDevId, "sqe_phy_cross");
        ASSERT_NE(phyLocal, 0U);
        ASSERT_NE(phyRmt, 0U);
        ASSERT_NE(phyCross, 0U);

        // VMB：本地块 / 远端块 / 本地映射但物理属主=远端（MapMem 允许的关联模型）
        ASSERT_NE(InsertDevVmb(localDevId, kLocalStart, kLocalMapped, phyLocal), 0U);
        ASSERT_NE(InsertDevVmb(rmtDevId, kRmtStart, kRmtMapped, phyRmt), 0U);
        ASSERT_NE(InsertDevVmb(localDevId, kCrossStart, kCrossMapped, phyCross), 0U);

        // 通信域：self 成员（主键=identity.commId）+ 远端成员（同名/同 hash）
        sim::runtime::Communicator selfComm{};
        std::strncpy(selfComm.comm_id, "sqe_res_comm", sizeof(selfComm.comm_id) - 1);
        selfComm.comm_hash = 0x5678;
        selfComm.rank_size = 8;
        selfComm.rank_id = localRank;
        selfComm.device_id = localDevId;
        selfCommId = runnerdb_test::InsertRecord<sim::runtime::Communicator>(selfComm);
        ASSERT_NE(selfCommId, 0U);
        sim::runtime::Communicator peerComm{};
        std::strncpy(peerComm.comm_id, "sqe_res_comm", sizeof(peerComm.comm_id) - 1);
        peerComm.comm_hash = 0x5678;
        peerComm.rank_size = 8;
        peerComm.rank_id = rmtRank;
        peerComm.device_id = rmtDevId;
        ASSERT_NE(runnerdb_test::InsertRecord<sim::runtime::Communicator>(peerComm), 0U);

        // 任务身份（OP_DATA_DB.OpDetailTab + CurrOpDetailId()）
        sim::operation::OpDetailTab detail{};
        detail.pid = static_cast<uint32_t>(getpid());
        detail.deviceId = static_cast<uint32_t>(localDevId);
        detail.rankId = localRank;
        detail.commId = selfCommId;
        detail.streamId = 9;
        const uint64_t detailId = runnerdb_test::InsertRecord<sim::operation::OpDetailTab>(detail);
        ASSERT_NE(detailId, 0U);
        sim::operation::CurrOpDetailId() = static_cast<uint32_t>(detailId);

        // 远端 EID：SQE 字节序与 GetRmtDeviceIdByEid 的翻转+IpAddress 编码保持一致，
        // EndPoint.eid 按产品相同变换写入（不依赖 EID 内部格式假设）
        sqeEidBytes[0] = 0x07;
        sqeEidBytes[1] = 0x01;
        sqeEidBytes[2] = 0xA8;
        sqeEidBytes[3] = 0xC0;
        HcclSim::Eid remoteEid{};
        for (uint32_t i = 0; i < sizeof(remoteEid.raw); ++i) {
            remoteEid.raw[i] = sqeEidBytes[sizeof(remoteEid.raw) - i - 1];
        }
        HcclSim::IpAddress address(remoteEid);
        const HcclSim::Eid addrEid = address.GetEid();
        sim::runtime::EndPoint endPoint{};
        endPoint.device_id = static_cast<uint32_t>(rmtDevId);
        std::memcpy(endPoint.eid, addrEid.raw, sizeof(endPoint.eid));
        std::memcpy(remoteEidBytes, addrEid.raw, sizeof(remoteEidBytes));
        ASSERT_NE(runnerdb_test::InsertRecord<sim::runtime::EndPoint>(endPoint), 0U);

        SetCurDeviceKey(static_cast<uint32_t>(localDevId));
    }

    void TearDown() override
    {
        sim::operation::CurrOpDetailId() = 0;
        SetCurDeviceKey(0);
        (void)runnerdb_test::ClearRecords<sim::runtime::RunModeConfig>();
        sim::ResetRunModeCache();
        runnerdb_test::CleanUpDatabases(kRunnerDbPath, kOpDbPath);
    }

    void SetRunMode(uint8_t mode)
    {
        ASSERT_TRUE(runnerdb_test::ClearRecords<sim::runtime::RunModeConfig>());
        sim::runtime::RunModeConfig config{};
        config.mode = mode;
        ASSERT_NE(runnerdb_test::InsertRecord(config), 0U);
        sim::ResetRunModeCache();
    }

    uint64_t InsertMappedVmb(uint64_t mappedPtr, uint64_t size, uint64_t startPtr, uint64_t phyMemId)
    {
        sim::runtime::VirtualMemBlock virMem{};
        virMem.start_ptr = startPtr;
        virMem.dev_mapped_ptr = mappedPtr;
        virMem.size = size;
        virMem.ctx_id = 1;
        virMem.device_id = localDevId;
        virMem.phy_mem_id = phyMemId;
        virMem.owner_pid = 0;
        virMem.src_type = (uint8_t)sim::runtime::VIR_MEM_TYPE_DEV;
        return runnerdb_test::InsertRecord<sim::runtime::VirtualMemBlock>(virMem);
    }

    /// 采集本进程已插入的全部任务（解码 optaskMeta blob）
    std::vector<HcclTaskMetaData> CollectTasks()
    {
        std::vector<HcclTaskMetaData> tasks;
        std::vector<sim::operation::OpTaskTab> rows;
        if (sim::operation::QueryAllOpTasks(rows) != 0) {
            return tasks;
        }
        for (const auto& row : rows) {
            if (row.optaskMeta.size() != sizeof(HcclTaskMetaData)) {
                continue;
            }
            HcclTaskMetaData meta;
            std::memcpy(&meta, row.optaskMeta.data(), sizeof(meta));
            tasks.push_back(meta);
        }
        return tasks;
    }

    /// 身份字段断言（三条路径共用）：commId/rankId/deviceId 来自 OpDetail 身份
    void ExpectIdentity(const HcclTaskMetaData& task)
    {
        EXPECT_EQ(task.commId, selfCommId);
        EXPECT_EQ(task.rankId, localRank);
        EXPECT_EQ(task.deviceId, localDevId);
    }

    /// 插入 UDMA 路径所需的 RaJetty（AICPU 硬件编号 + 本进程父 pid 属主合同）；
    /// sqDepth 为 WQEBB 单位环深，默认 4 与既有用例的 4 槽测试缓冲一致
    /// （模运算取址不越出小缓冲；0=旧行语义，解析侧回落默认 32768）
    void InsertAicpuJetty(uint64_t sqBuffer, uint32_t sqDepth = 4)
    {
        sim::runtime::RaJetty jetty{};
        jetty.jetty_id = HcclSim::HCCL_VM_AICPU_USER_CTL_JETTY_ID_BEGIN;
        jetty.mode = HcclSim::HCCL_VM_JETTY_MODE_USER_CTL_NORMAL;
        jetty.pid = static_cast<uint64_t>(getppid());
        jetty.sqBuffer = sqBuffer;
        jetty.sqDepth = sqDepth;
        ASSERT_NE(runnerdb_test::InsertRecord<sim::runtime::RaJetty>(jetty), 0U);
    }

    void FillRmtEid(uint32_t* rmtEidField) { std::memcpy(rmtEidField, sqeEidBytes, HcclSim::URMA_EID_LEN); }

    /// rmEid 合同：WQE 内小端字存储整体翻转后落任务（CopyRmtEidFromWqe，
    /// 与 EndPoint.eid/ranktable.json 字节序一致）
    void ExpectRmEidFlipped(const uint8_t* rmEid)
    {
        uint8_t expected[HcclSim::URMA_EID_LEN];
        for (uint32_t i = 0; i < HcclSim::URMA_EID_LEN; ++i) {
            expected[i] = sqeEidBytes[HcclSim::URMA_EID_LEN - i - 1];
        }
        EXPECT_EQ(0, std::memcmp(rmEid, expected, HcclSim::URMA_EID_LEN));
    }

    /// 门铃批 UDMA 解析入口：原 ParseDavidUDMASqe 公共包装删除后，UT 经身份解析直连主链
    void ParseUdmaDoorbellSqe(uint32_t streamId, void* sqeBuf)
    {
        TaskIdentity identity{};
        ASSERT_TRUE(ResolveCurrentTaskIdentity(identity));
        ParseDavidUDMASqeWithIdentity(streamId, sqeBuf, identity);
    }
};

// ==================== SDMA 路径 ====================

TEST_F(DeviceSqeTaskResolutionTest, SdmaMemcpyTaskFieldsMatchInputSemantics)
{
    // src=本地普通块、dst=本地映射但物理属主=远端（跨属主关联）
    Rt91095StarsMemcpySqe sqe;
    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = 0; // memcpy
    sqe.u.strideMode0.lengthMove = 1024;
    SplitAddr(kLocalMapped + 0x100, sqe.u.strideMode0.srcAddrLow, sqe.u.strideMode0.srcAddrHigh);
    SplitAddr(kCrossMapped + 0x200, sqe.u.strideMode0.dstAddrLow, sqe.u.strideMode0.dstAddrHigh);

    // 旧翻译口径：srcOffset/dstOffset 必须与 TransLocalAddrToVirtual 一致（回归1 的 SQE 级对照）
    SetCurDeviceKey(static_cast<uint32_t>(localDevId));
    const uint64_t legacySrc = TransLocalAddrToVirtual(kLocalMapped + 0x100);
    const uint64_t legacyDst = TransLocalAddrToVirtual(kCrossMapped + 0x200);

    ParseDavidSDMASqe(5, &sqe);

    const auto tasks = CollectTasks();
    ASSERT_EQ(tasks.size(), 1U);
    const auto& task = tasks[0];
    ExpectIdentity(task);
    EXPECT_EQ(task.taskType, HccLTaskMetaType::MEM_CPY);
    EXPECT_EQ(task.streamId, 5U);
    EXPECT_EQ(task.jettyId, UINT32_MAX);
    EXPECT_EQ(task.taskData.transMem.srcOffset, kLocalStart + 0x100);
    EXPECT_EQ(task.taskData.transMem.dstOffset, kCrossStart + 0x200);
    EXPECT_EQ(task.taskData.transMem.srcDeviceId, static_cast<uint32_t>(localDevId));
    EXPECT_EQ(task.taskData.transMem.dstDeviceId, static_cast<uint32_t>(rmtDevId));
    EXPECT_EQ(task.taskData.transMem.len, 1024U);
    // 与旧翻译输出一致
    EXPECT_EQ(task.taskData.transMem.srcOffset, legacySrc);
    EXPECT_EQ(task.taskData.transMem.dstOffset, legacyDst);
}

TEST_F(DeviceSqeTaskResolutionTest, SdmaReduceTaskFieldsMatchInputSemantics)
{
    Rt91095StarsMemcpySqe sqe;
    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = 0x21; // SUM + INT32
    sqe.u.strideMode0.lengthMove = 512;
    SplitAddr(kLocalMapped + 0x10, sqe.u.strideMode0.srcAddrLow, sqe.u.strideMode0.srcAddrHigh);
    SplitAddr(kLocalMapped + 0x2000, sqe.u.strideMode0.dstAddrLow, sqe.u.strideMode0.dstAddrHigh);

    ParseDavidSDMASqe(6, &sqe);

    const auto tasks = CollectTasks();
    ASSERT_EQ(tasks.size(), 1U);
    const auto& task = tasks[0];
    ExpectIdentity(task);
    EXPECT_EQ(task.taskType, HccLTaskMetaType::REDUCE);
    EXPECT_EQ(task.taskData.reduce.reduceOp, HcclReduceOp::HCCL_REDUCE_SUM);
    EXPECT_EQ(task.taskData.reduce.dataType, HcclDataType::HCCL_DATA_TYPE_INT32);
    EXPECT_EQ(task.taskData.reduce.srcOffset, kLocalStart + 0x10);
    EXPECT_EQ(task.taskData.reduce.dstOffset, kLocalStart + 0x2000);
    EXPECT_EQ(task.taskData.reduce.srcDeviceId, static_cast<uint32_t>(localDevId));
    EXPECT_EQ(task.taskData.reduce.dstDeviceId, static_cast<uint32_t>(localDevId));
    EXPECT_EQ(task.taskData.reduce.dataCount, 512U);
    EXPECT_EQ(task.streamId, 6U);
}

TEST_F(DeviceSqeTaskResolutionTest, SdmaCheckOnlyStagingCopyDoesNotAccessMemory)
{
    SetRunMode(sim::RUN_MODE_CHECK_ONLY);
    uint8_t source[64], destination[64]{}, unchanged[64]{};
    std::memset(source, 0x5A, sizeof(source));
    const uint64_t phyId = InsertPhyOwnedBy(localDevId, "sqe_phy_check_only_dst");
    ASSERT_NE(phyId, 0U);
    ASSERT_NE(InsertMappedVmb(reinterpret_cast<uint64_t>(destination), sizeof(destination), 0x20000000ULL, phyId), 0U);
    Rt91095StarsMemcpySqe sqe{};
    sqe.u.strideMode0.lengthMove = sizeof(source);
    SplitAddr(reinterpret_cast<uint64_t>(source), sqe.u.strideMode0.srcAddrLow, sqe.u.strideMode0.srcAddrHigh);
    SplitAddr(reinterpret_cast<uint64_t>(destination), sqe.u.strideMode0.dstAddrLow, sqe.u.strideMode0.dstAddrHigh);
    ParseDavidSDMASqe(7, &sqe);
    EXPECT_EQ(std::memcmp(destination, unchanged, sizeof(destination)), 0);
    EXPECT_TRUE(CollectTasks().empty());
}

TEST_F(DeviceSqeTaskResolutionTest, SdmaUnmappedDstInsertsNoTask)
{
    Rt91095StarsMemcpySqe sqe;
    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = 0;
    sqe.u.strideMode0.lengthMove = 64;
    SplitAddr(kLocalMapped + 0x100, sqe.u.strideMode0.srcAddrLow, sqe.u.strideMode0.srcAddrHigh);
    SplitAddr(kUnmappedAddr, sqe.u.strideMode0.dstAddrLow, sqe.u.strideMode0.dstAddrHigh);

    ParseDavidSDMASqe(7, &sqe);

    EXPECT_TRUE(CollectTasks().empty());
}

TEST_F(DeviceSqeTaskResolutionTest, SdmaStagingMemcpyDirectExecCopiesWithoutTask)
{
    constexpr size_t kRegionSize = 0x10000;
    void* dstRegion = mmap(nullptr, kRegionSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    ASSERT_NE(dstRegion, MAP_FAILED);
    void* srcRegion = mmap(nullptr, kRegionSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    ASSERT_NE(srcRegion, MAP_FAILED);
    memset(dstRegion, 0, kRegionSize);
    memset(srcRegion, 0x5A, kRegionSize);

    const uint64_t phyId = InsertPhyOwnedBy(localDevId, "sqe_phy_staging_dst");
    ASSERT_NE(phyId, 0U);
    ASSERT_NE(InsertMappedVmb(reinterpret_cast<uint64_t>(dstRegion), kRegionSize, 0x20000000ULL, phyId), 0U);

    Rt91095StarsMemcpySqe sqe;
    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = 0;
    sqe.u.strideMode0.lengthMove = 256;
    SplitAddr(
        reinterpret_cast<uint64_t>(srcRegion) + 0x40, sqe.u.strideMode0.srcAddrLow, sqe.u.strideMode0.srcAddrHigh);
    SplitAddr(
        reinterpret_cast<uint64_t>(dstRegion) + 0x80, sqe.u.strideMode0.dstAddrLow, sqe.u.strideMode0.dstAddrHigh);

    ParseDavidSDMASqe(8, &sqe);

    EXPECT_TRUE(CollectTasks().empty());
    EXPECT_EQ(memcmp(static_cast<uint8_t*>(dstRegion) + 0x80, static_cast<uint8_t*>(srcRegion) + 0x40, 256), 0);
    EXPECT_EQ(static_cast<uint8_t*>(dstRegion)[0x7F], 0U);
    EXPECT_EQ(static_cast<uint8_t*>(dstRegion)[0x180], 0U);

    munmap(dstRegion, kRegionSize);
    munmap(srcRegion, kRegionSize);
}

TEST_F(DeviceSqeTaskResolutionTest, SdmaStagingMemcpy4GiBWrapExceedsDstRangeSkipped)
{
    Rt91095StarsMemcpySqe sqe;
    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = 0;
    sqe.u.strideMode0.lengthMove = 0;
    SplitAddr(kUnmappedAddr, sqe.u.strideMode0.srcAddrLow, sqe.u.strideMode0.srcAddrHigh);
    SplitAddr(kLocalMapped + 0x100, sqe.u.strideMode0.dstAddrLow, sqe.u.strideMode0.dstAddrHigh);

    ParseDavidSDMASqe(9, &sqe);

    EXPECT_TRUE(CollectTasks().empty());
}

TEST_F(DeviceSqeTaskResolutionTest, SdmaStagingMemcpyLengthOverDstRangeSkipped)
{
    Rt91095StarsMemcpySqe sqe;
    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = 0;
    sqe.u.strideMode0.lengthMove = 0x200;
    SplitAddr(kUnmappedAddr, sqe.u.strideMode0.srcAddrLow, sqe.u.strideMode0.srcAddrHigh);
    SplitAddr(kLocalMapped + 0xFF00, sqe.u.strideMode0.dstAddrLow, sqe.u.strideMode0.dstAddrHigh);

    ParseDavidSDMASqe(10, &sqe);

    EXPECT_TRUE(CollectTasks().empty());
}

TEST_F(DeviceSqeTaskResolutionTest, SdmaEstimateStagingMemcpy4GiBWrapExceedsDstRangeSkipped)
{
    SetRunMode(sim::RUN_MODE_ESTIMATE);
    Rt91095StarsMemcpySqe sqe;
    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = 0;
    sqe.u.strideMode0.lengthMove = 0;
    SplitAddr(kUnmappedAddr, sqe.u.strideMode0.srcAddrLow, sqe.u.strideMode0.srcAddrHigh);
    SplitAddr(kLocalMapped + 0x100, sqe.u.strideMode0.dstAddrLow, sqe.u.strideMode0.dstAddrHigh);

    ParseDavidSDMASqe(11, &sqe);

    EXPECT_TRUE(CollectTasks().empty());
}

TEST_F(DeviceSqeTaskResolutionTest, SdmaEstimateStagingMemcpyUnregisteredDstSkipped)
{
    SetRunMode(sim::RUN_MODE_ESTIMATE);
    Rt91095StarsMemcpySqe sqe;
    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = 0;
    sqe.u.strideMode0.lengthMove = 64;
    SplitAddr(kUnmappedAddr, sqe.u.strideMode0.srcAddrLow, sqe.u.strideMode0.srcAddrHigh);
    SplitAddr(kUnmappedAddr + 0x1000, sqe.u.strideMode0.dstAddrLow, sqe.u.strideMode0.dstAddrHigh);

    ParseDavidSDMASqe(12, &sqe);

    EXPECT_TRUE(CollectTasks().empty());
}

TEST_F(DeviceSqeTaskResolutionTest, SdmaEstimateStagingMemcpyLengthOverDstRangeSkipped)
{
    SetRunMode(sim::RUN_MODE_ESTIMATE);
    Rt91095StarsMemcpySqe sqe;
    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = 0;
    sqe.u.strideMode0.lengthMove = 0x200;
    SplitAddr(kUnmappedAddr, sqe.u.strideMode0.srcAddrLow, sqe.u.strideMode0.srcAddrHigh);
    SplitAddr(kLocalMapped + 0xFF00, sqe.u.strideMode0.dstAddrLow, sqe.u.strideMode0.dstAddrHigh);

    ParseDavidSDMASqe(13, &sqe);

    EXPECT_TRUE(CollectTasks().empty());
}

TEST_F(DeviceSqeTaskResolutionTest, SdmaEstimateStagingMemcpyDirectExecCopiesWithoutTask)
{
    SetRunMode(sim::RUN_MODE_ESTIMATE);
    constexpr size_t kRegionSize = 0x10000;
    void* dstRegion = mmap(nullptr, kRegionSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    ASSERT_NE(dstRegion, MAP_FAILED);
    void* srcRegion = mmap(nullptr, kRegionSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    ASSERT_NE(srcRegion, MAP_FAILED);
    memset(dstRegion, 0, kRegionSize);
    memset(srcRegion, 0xA5, kRegionSize);

    const uint64_t phyId = InsertPhyOwnedBy(localDevId, "sqe_phy_staging_dst_est");
    ASSERT_NE(phyId, 0U);
    ASSERT_NE(InsertMappedVmb(reinterpret_cast<uint64_t>(dstRegion), kRegionSize, 0x20000000ULL, phyId), 0U);

    Rt91095StarsMemcpySqe sqe;
    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = 0;
    sqe.u.strideMode0.lengthMove = 128;
    SplitAddr(
        reinterpret_cast<uint64_t>(srcRegion) + 0x20, sqe.u.strideMode0.srcAddrLow, sqe.u.strideMode0.srcAddrHigh);
    SplitAddr(
        reinterpret_cast<uint64_t>(dstRegion) + 0x40, sqe.u.strideMode0.dstAddrLow, sqe.u.strideMode0.dstAddrHigh);

    ParseDavidSDMASqe(14, &sqe);

    EXPECT_TRUE(CollectTasks().empty());
    EXPECT_EQ(memcmp(static_cast<uint8_t*>(dstRegion) + 0x40, static_cast<uint8_t*>(srcRegion) + 0x20, 128), 0);
    EXPECT_EQ(static_cast<uint8_t*>(dstRegion)[0x3F], 0U);
    EXPECT_EQ(static_cast<uint8_t*>(dstRegion)[0xC0], 0U);

    munmap(dstRegion, kRegionSize);
    munmap(srcRegion, kRegionSize);
}

// ==================== UDMA WRITE / READ / reduce 路径 ====================

TEST_F(DeviceSqeTaskResolutionTest, UdmaWriteTaskSrcLocalDstRemote)
{
    alignas(64) uint8_t wqeBuffer[HCCL_WQE_SIZE * 4] = {};
    InsertAicpuJetty(reinterpret_cast<uint64_t>(wqeBuffer));

    auto* wqe = reinterpret_cast<UdmaSqeWrite*>(wqeBuffer);
    wqe->comm.opcode = static_cast<int>(UdmaSqOpcode::UDMA_OPC_WRITE);
    wqe->comm.inlineEn = 0;
    wqe->comm.udfFlag = 0;
    FillRmtEid(wqe->comm.rmtEid);
    SplitAddr(kRmtMapped + 0x300, wqe->comm.rmtAddrLow, wqe->comm.rmtAddrHigh);
    SplitAddr(kLocalMapped + 0x40, wqe->u.sge.dataAddrLow, wqe->u.sge.dataAddrHigh);
    wqe->u.sge.length = 128;

    Rt91095StarsUbdmaDBmodeSqe ubSqe;
    memset(&ubSqe, 0, sizeof(ubSqe));
    ubSqe.jettyId1 = HcclSim::HCCL_VM_AICPU_USER_CTL_JETTY_ID_BEGIN;
    ubSqe.piValue1 = 1;

    ParseUdmaDoorbellSqe(11, &ubSqe);

    const auto tasks = CollectTasks();
    ASSERT_EQ(tasks.size(), 1U);
    const auto& task = tasks[0];
    ExpectIdentity(task);
    EXPECT_EQ(task.taskType, HccLTaskMetaType::MEM_CPY);
    EXPECT_EQ(task.streamId, 11U);
    EXPECT_EQ(task.jettyId, HcclSim::HCCL_VM_AICPU_USER_CTL_JETTY_ID_BEGIN);
    ExpectRmEidFlipped(task.rmEid);
    // WRITE 正向：src=本地结果、dst=远端结果
    EXPECT_EQ(task.taskData.transMem.srcOffset, kLocalStart + 0x40);
    EXPECT_EQ(task.taskData.transMem.srcDeviceId, static_cast<uint32_t>(localDevId));
    EXPECT_EQ(task.taskData.transMem.dstOffset, kRmtStart + 0x300);
    EXPECT_EQ(task.taskData.transMem.dstDeviceId, static_cast<uint32_t>(rmtDevId));
    EXPECT_EQ(task.taskData.transMem.len, 128U);
}

TEST_F(DeviceSqeTaskResolutionTest, UdmaReadTaskSrcRemoteDstLocal)
{
    alignas(64) uint8_t wqeBuffer[HCCL_WQE_SIZE * 4] = {};
    InsertAicpuJetty(reinterpret_cast<uint64_t>(wqeBuffer));

    auto* wqe = reinterpret_cast<UdmaSqeWrite*>(wqeBuffer);
    wqe->comm.opcode = static_cast<int>(UdmaSqOpcode::UDMA_OPC_READ);
    wqe->comm.inlineEn = 0;
    wqe->comm.udfFlag = 0;
    FillRmtEid(wqe->comm.rmtEid);
    SplitAddr(kRmtMapped + 0x400, wqe->comm.rmtAddrLow, wqe->comm.rmtAddrHigh);
    SplitAddr(kLocalMapped + 0x50, wqe->u.sge.dataAddrLow, wqe->u.sge.dataAddrHigh);
    wqe->u.sge.length = 256;

    Rt91095StarsUbdmaDBmodeSqe ubSqe;
    memset(&ubSqe, 0, sizeof(ubSqe));
    ubSqe.jettyId1 = HcclSim::HCCL_VM_AICPU_USER_CTL_JETTY_ID_BEGIN;
    ubSqe.piValue1 = 1;

    constexpr uint32_t streamId = 0x10001U;
    ParseUdmaDoorbellSqe(streamId, &ubSqe);

    const auto tasks = CollectTasks();
    ASSERT_EQ(tasks.size(), 1U);
    const auto& task = tasks[0];
    ExpectIdentity(task);
    EXPECT_EQ(task.taskType, HccLTaskMetaType::MEM_CPY);
    EXPECT_EQ(task.streamId, streamId);
    // READ 反向：src=远端结果、dst=本地结果
    EXPECT_EQ(task.taskData.transMem.srcOffset, kRmtStart + 0x400);
    EXPECT_EQ(task.taskData.transMem.srcDeviceId, static_cast<uint32_t>(rmtDevId));
    EXPECT_EQ(task.taskData.transMem.dstOffset, kLocalStart + 0x50);
    EXPECT_EQ(task.taskData.transMem.dstDeviceId, static_cast<uint32_t>(localDevId));
    EXPECT_EQ(task.taskData.transMem.len, 256U);
}

TEST_F(DeviceSqeTaskResolutionTest, UdmaDrainReadRecordsLocalNotify)
{
    alignas(64) uint8_t wqeBuffer[HCCL_WQE_SIZE * 4] = {};
    InsertAicpuJetty(reinterpret_cast<uint64_t>(wqeBuffer));
    constexpr uint64_t notifyId = 0x12345;
    auto* wqe = reinterpret_cast<UdmaSqeWrite*>(wqeBuffer);
    wqe->comm.opcode = static_cast<int>(UdmaSqOpcode::UDMA_OPC_READ);
    FillRmtEid(wqe->comm.rmtEid);
    SplitAddr(kRmtMapped, wqe->comm.rmtAddrLow, wqe->comm.rmtAddrHigh);
    SplitAddr(notifyId, wqe->u.sge.dataAddrLow, wqe->u.sge.dataAddrHigh);
    wqe->u.sge.length = sizeof(uint32_t);
    Rt91095StarsUbdmaDBmodeSqe ubSqe{};
    ubSqe.jettyId1 = HcclSim::HCCL_VM_AICPU_USER_CTL_JETTY_ID_BEGIN;
    ubSqe.piValue1 = 1;

    ParseUdmaDoorbellSqe(11, &ubSqe);

    const auto tasks = CollectTasks();
    ASSERT_EQ(tasks.size(), 1U);
    ExpectIdentity(tasks[0]);
    EXPECT_EQ(tasks[0].taskType, HccLTaskMetaType::NOTIFY_RECORD);
    EXPECT_EQ(tasks[0].streamId, 11U);
    EXPECT_EQ(tasks[0].taskData.notify.notifyId, HcclSim::MakeNotifyTaskId(localDevId, notifyId));
    EXPECT_EQ(tasks[0].taskData.notify.srcDeviceId, static_cast<uint32_t>(localDevId));
}

TEST_F(DeviceSqeTaskResolutionTest, UdmaWriteReduceTaskFields)
{
    alignas(64) uint8_t wqeBuffer[HCCL_WQE_SIZE * 4] = {};
    InsertAicpuJetty(reinterpret_cast<uint64_t>(wqeBuffer));

    auto* wqe = reinterpret_cast<UdmaSqeWrite*>(wqeBuffer);
    wqe->comm.opcode = static_cast<int>(UdmaSqOpcode::UDMA_OPC_WRITE);
    wqe->comm.inlineEn = 0;
    wqe->comm.udfFlag = 1;
    wqe->comm.inlinedata.udfData.reduceOp = 0xA;   // SUM
    wqe->comm.inlinedata.udfData.reduceType = 0x7; // FP32
    FillRmtEid(wqe->comm.rmtEid);
    SplitAddr(kRmtMapped + 0x500, wqe->comm.rmtAddrLow, wqe->comm.rmtAddrHigh);
    SplitAddr(kLocalMapped + 0x60, wqe->u.sge.dataAddrLow, wqe->u.sge.dataAddrHigh);
    wqe->u.sge.length = 512;

    Rt91095StarsUbdmaDBmodeSqe ubSqe;
    memset(&ubSqe, 0, sizeof(ubSqe));
    ubSqe.jettyId1 = HcclSim::HCCL_VM_AICPU_USER_CTL_JETTY_ID_BEGIN;
    ubSqe.piValue1 = 1;

    ParseUdmaDoorbellSqe(13, &ubSqe);

    const auto tasks = CollectTasks();
    ASSERT_EQ(tasks.size(), 1U);
    const auto& task = tasks[0];
    ExpectIdentity(task);
    EXPECT_EQ(task.taskType, HccLTaskMetaType::REDUCE);
    EXPECT_EQ(task.taskData.reduce.reduceOp, HcclReduceOp::HCCL_REDUCE_SUM);
    EXPECT_EQ(task.taskData.reduce.dataType, HcclDataType::HCCL_DATA_TYPE_FP32);
    EXPECT_EQ(task.taskData.reduce.srcOffset, kLocalStart + 0x60);
    EXPECT_EQ(task.taskData.reduce.dstOffset, kRmtStart + 0x500);
    EXPECT_EQ(task.taskData.reduce.srcDeviceId, static_cast<uint32_t>(localDevId));
    EXPECT_EQ(task.taskData.reduce.dstDeviceId, static_cast<uint32_t>(rmtDevId));
    EXPECT_EQ(task.taskData.reduce.dataCount, 512U);
}

TEST_F(DeviceSqeTaskResolutionTest, UdmaWriteRemoteUnmappedInsertsNoTask)
{
    // 远端地址无映射（EID/rank 解析成功）：不插入数据任务
    alignas(64) uint8_t wqeBuffer[HCCL_WQE_SIZE * 4] = {};
    InsertAicpuJetty(reinterpret_cast<uint64_t>(wqeBuffer));

    auto* wqe = reinterpret_cast<UdmaSqeWrite*>(wqeBuffer);
    wqe->comm.opcode = static_cast<int>(UdmaSqOpcode::UDMA_OPC_WRITE);
    wqe->comm.inlineEn = 0;
    wqe->comm.udfFlag = 0;
    FillRmtEid(wqe->comm.rmtEid);
    SplitAddr(kUnmappedAddr, wqe->comm.rmtAddrLow, wqe->comm.rmtAddrHigh);
    SplitAddr(kLocalMapped + 0x40, wqe->u.sge.dataAddrLow, wqe->u.sge.dataAddrHigh);
    wqe->u.sge.length = 128;

    Rt91095StarsUbdmaDBmodeSqe ubSqe;
    memset(&ubSqe, 0, sizeof(ubSqe));
    ubSqe.jettyId1 = HcclSim::HCCL_VM_AICPU_USER_CTL_JETTY_ID_BEGIN;
    ubSqe.piValue1 = 1;

    ParseUdmaDoorbellSqe(14, &ubSqe);

    EXPECT_TRUE(CollectTasks().empty());
}

TEST_F(DeviceSqeTaskResolutionTest, UdmaInlineNotifySkipsAddressResolution)
{
    // inline notify 原分支不做地址解析：sge/rmt 地址均未映射，仍产出 NOTIFY_RECORD，
    // notify/rank 逻辑与身份字段不动
    alignas(64) uint8_t wqeBuffer[HCCL_WQE_SIZE * 4] = {};
    InsertAicpuJetty(reinterpret_cast<uint64_t>(wqeBuffer));

    constexpr uint64_t kNotifyAddr = 0x12345;
    auto* wqe = reinterpret_cast<UdmaSqeWrite*>(wqeBuffer);
    wqe->comm.opcode = static_cast<int>(UdmaSqOpcode::UDMA_OPC_WRITE);
    wqe->comm.inlineEn = 1;
    FillRmtEid(wqe->comm.rmtEid);
    SplitAddr(kNotifyAddr, wqe->comm.rmtAddrLow, wqe->comm.rmtAddrHigh);
    SplitAddr(kUnmappedAddr, wqe->u.sge.dataAddrLow, wqe->u.sge.dataAddrHigh);
    wqe->u.sge.length = 8;

    Rt91095StarsUbdmaDBmodeSqe ubSqe;
    memset(&ubSqe, 0, sizeof(ubSqe));
    ubSqe.jettyId1 = HcclSim::HCCL_VM_AICPU_USER_CTL_JETTY_ID_BEGIN;
    ubSqe.piValue1 = 1;

    ParseUdmaDoorbellSqe(15, &ubSqe);

    const auto tasks = CollectTasks();
    ASSERT_EQ(tasks.size(), 1U);
    const auto& task = tasks[0];
    ExpectIdentity(task);
    EXPECT_EQ(task.taskType, HccLTaskMetaType::NOTIFY_RECORD);
    EXPECT_EQ(
        task.taskData.notify.notifyId,
        HcclSim::MakeNotifyTaskId(static_cast<uint32_t>(rmtDevId), static_cast<uint32_t>(kNotifyAddr)));
    EXPECT_EQ(task.taskData.notify.srcDeviceId, static_cast<uint32_t>(localDevId));
    EXPECT_EQ(task.taskData.notify.dstDeviceId, static_cast<uint32_t>(rmtDevId));
}

// ==================== WriteWithNotify 路径 ====================

TEST_F(DeviceSqeTaskResolutionTest, WriteWithNotifyEmitsCombinedTask)
{
    // 现行产品语义：写+notify 组合为单条 WRITE_WITH_NOTIFY 任务（不再是数据+notify 两条）
    alignas(64) uint8_t wqeBuffer[HCCL_WQE_SIZE * 4] = {};
    InsertAicpuJetty(reinterpret_cast<uint64_t>(wqeBuffer));

    constexpr uint64_t kNotifyAddr = 0x777;
    auto* wqe = reinterpret_cast<UdmaSqeWriteWithNotify*>(wqeBuffer);
    wqe->comm.opcode = static_cast<int>(UdmaSqOpcode::UDMA_OPC_WRITE_WITH_NOTIFY);
    wqe->comm.udfFlag = 0;
    FillRmtEid(wqe->comm.rmtEid);
    SplitAddr(kRmtMapped + 0x600, wqe->comm.rmtAddrLow, wqe->comm.rmtAddrHigh);
    SplitAddr(kNotifyAddr, wqe->notify.notifyAddrLow, wqe->notify.notifyAddrHigh);
    SplitAddr(kLocalMapped + 0x70, wqe->localU.sge.dataAddrLow, wqe->localU.sge.dataAddrHigh);
    wqe->localU.sge.length = 256;

    Rt91095StarsUbdmaDBmodeSqe ubSqe;
    memset(&ubSqe, 0, sizeof(ubSqe));
    ubSqe.jettyId1 = HcclSim::HCCL_VM_AICPU_USER_CTL_JETTY_ID_BEGIN;
    ubSqe.piValue1 = 2; // notify 占两槽（hcomm pi += 2 合同）

    ParseUdmaDoorbellSqe(16, &ubSqe);

    const auto tasks = CollectTasks();
    ASSERT_EQ(tasks.size(), 1U);
    const auto& task = tasks[0];
    ExpectIdentity(task);
    EXPECT_EQ(task.taskType, HccLTaskMetaType::WRITE_WITH_NOTIFY);
    EXPECT_EQ(task.streamId, 16U);
    EXPECT_EQ(task.jettyId, HcclSim::HCCL_VM_AICPU_USER_CTL_JETTY_ID_BEGIN);
    const auto& wn = task.taskData.writeWithNotify;
    EXPECT_EQ(wn.srcOffset, kLocalStart + 0x70);
    EXPECT_EQ(wn.srcDeviceId, static_cast<uint32_t>(localDevId));
    EXPECT_EQ(wn.dstOffset, kRmtStart + 0x600);
    EXPECT_EQ(wn.dstDeviceId, static_cast<uint32_t>(rmtDevId));
    EXPECT_EQ(wn.len, 256U);
    EXPECT_EQ(
        wn.notifyId, HcclSim::MakeNotifyTaskId(static_cast<uint32_t>(rmtDevId), static_cast<uint32_t>(kNotifyAddr)));
    EXPECT_EQ(wn.isReduce, 0U);
    ExpectRmEidFlipped(task.rmEid);
}

TEST_F(DeviceSqeTaskResolutionTest, WriteWithNotifyReduceCombinedTaskFields)
{
    alignas(64) uint8_t wqeBuffer[HCCL_WQE_SIZE * 4] = {};
    InsertAicpuJetty(reinterpret_cast<uint64_t>(wqeBuffer));

    auto* wqe = reinterpret_cast<UdmaSqeWriteWithNotify*>(wqeBuffer);
    wqe->comm.opcode = static_cast<int>(UdmaSqOpcode::UDMA_OPC_WRITE_WITH_NOTIFY);
    wqe->comm.udfFlag = 1;
    wqe->comm.inlinedata.udfData.reduceOp = 0x8;   // MAX
    wqe->comm.inlinedata.udfData.reduceType = 0x0; // INT8
    FillRmtEid(wqe->comm.rmtEid);
    SplitAddr(kRmtMapped + 0x700, wqe->comm.rmtAddrLow, wqe->comm.rmtAddrHigh);
    SplitAddr(0x888, wqe->notify.notifyAddrLow, wqe->notify.notifyAddrHigh);
    SplitAddr(kLocalMapped + 0x80, wqe->localU.sge.dataAddrLow, wqe->localU.sge.dataAddrHigh);
    wqe->localU.sge.length = 64;

    Rt91095StarsUbdmaDBmodeSqe ubSqe;
    memset(&ubSqe, 0, sizeof(ubSqe));
    ubSqe.jettyId1 = HcclSim::HCCL_VM_AICPU_USER_CTL_JETTY_ID_BEGIN;
    ubSqe.piValue1 = 2; // notify 占两槽

    ParseUdmaDoorbellSqe(17, &ubSqe);

    const auto tasks = CollectTasks();
    ASSERT_EQ(tasks.size(), 1U);
    const auto& task = tasks[0];
    EXPECT_EQ(task.taskType, HccLTaskMetaType::WRITE_WITH_NOTIFY);
    const auto& wn = task.taskData.writeWithNotify;
    EXPECT_EQ(wn.isReduce, 1U);
    EXPECT_EQ(wn.reduceOp, HcclReduceOp::HCCL_REDUCE_MAX);
    EXPECT_EQ(wn.dataType, HcclDataType::HCCL_DATA_TYPE_INT8);
    EXPECT_EQ(wn.srcOffset, kLocalStart + 0x80);
    EXPECT_EQ(wn.dstOffset, kRmtStart + 0x700);
    EXPECT_EQ(wn.srcDeviceId, static_cast<uint32_t>(localDevId));
    EXPECT_EQ(wn.dstDeviceId, static_cast<uint32_t>(rmtDevId));
    EXPECT_EQ(wn.len, 64U);
    EXPECT_EQ(wn.notifyId, HcclSim::MakeNotifyTaskId(static_cast<uint32_t>(rmtDevId), static_cast<uint32_t>(0x888)));
}

TEST_F(DeviceSqeTaskResolutionTest, WriteWithNotifyLocalUnmappedInsertsNoTaskAtAll)
{
    // 数据段本地地址解析失败：数据任务与 notify 任务都不得插入（返回在两者之前）
    alignas(64) uint8_t wqeBuffer[HCCL_WQE_SIZE * 4] = {};
    InsertAicpuJetty(reinterpret_cast<uint64_t>(wqeBuffer));

    auto* wqe = reinterpret_cast<UdmaSqeWriteWithNotify*>(wqeBuffer);
    wqe->comm.opcode = static_cast<int>(UdmaSqOpcode::UDMA_OPC_WRITE_WITH_NOTIFY);
    wqe->comm.udfFlag = 0;
    FillRmtEid(wqe->comm.rmtEid);
    SplitAddr(kRmtMapped + 0x800, wqe->comm.rmtAddrLow, wqe->comm.rmtAddrHigh);
    SplitAddr(0x999, wqe->notify.notifyAddrLow, wqe->notify.notifyAddrHigh);
    SplitAddr(kUnmappedAddr, wqe->localU.sge.dataAddrLow, wqe->localU.sge.dataAddrHigh);
    wqe->localU.sge.length = 32;

    Rt91095StarsUbdmaDBmodeSqe ubSqe;
    memset(&ubSqe, 0, sizeof(ubSqe));
    ubSqe.jettyId1 = HcclSim::HCCL_VM_AICPU_USER_CTL_JETTY_ID_BEGIN;
    ubSqe.piValue1 = 1;

    ParseUdmaDoorbellSqe(18, &ubSqe);

    EXPECT_TRUE(CollectTasks().empty());
}

// ==================== 后端错误注入 ====================

TEST_F(DeviceSqeTaskResolutionTest, BackendErrorDuringParseInsertsNoZeroValueTask)
{
    // 注入后端错误（会话关闭）：解析失败关闭，不插入伪造任务、不崩溃。
    // memcpy 直执分支用真实进程内存（假地址在直拷下会段错误）。
    const auto closed = HcclSim::Storage::StorageRuntime::CloseProcessSession();
    ASSERT_TRUE(closed.ok()) << closed.diagnostic;

    alignas(64) uint8_t srcBuf[64] = {};
    alignas(64) uint8_t dstBuf[64] = {};
    Rt91095StarsMemcpySqe sqe;
    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = 0;
    sqe.u.strideMode0.lengthMove = 64;
    SplitAddr(reinterpret_cast<uint64_t>(srcBuf), sqe.u.strideMode0.srcAddrLow, sqe.u.strideMode0.srcAddrHigh);
    SplitAddr(reinterpret_cast<uint64_t>(dstBuf), sqe.u.strideMode0.dstAddrLow, sqe.u.strideMode0.dstAddrHigh);
    ParseDavidSDMASqe(19, &sqe);

    // 恢复会话后确认无任务写入（TearDown 也需要活会话）
    ASSERT_TRUE(runnerdb_test::ResetTestSession(kRunnerDbPath, kOpDbPath));
    EXPECT_TRUE(CollectTasks().empty());
}

// ==================== WQE 环回绕（pi 模 65536 / 槽位模环深）====================
// 合同见 sim_capacity_limits.h：pi 为 u16 自由递增 WQEBB 计数，槽位 = pos % 环深；
// 每门铃批恰一个 cqe=1（批末）；notify 占两槽且起始槽=环深-1 时跨环尾拆分。
// 用小环深（8）构造回绕形状，断言"只解析本批、字段与生产者布局一致"。

TEST_F(DeviceSqeTaskResolutionTest, UdmaWriteRingWrapParsesOnlyNewBatch)
{
    constexpr uint32_t kDepth = 8;
    alignas(64) uint8_t wqeBuffer[HCCL_WQE_SIZE * kDepth] = {};
    InsertAicpuJetty(reinterpret_cast<uint64_t>(wqeBuffer), kDepth);

    auto fillWrite = [&](uint32_t slot, uint64_t localOff, uint32_t cqe) {
        auto* wqe = reinterpret_cast<UdmaSqeWrite*>(wqeBuffer + slot * HCCL_WQE_SIZE);
        memset(wqe, 0, sizeof(UdmaSqeWrite));
        wqe->comm.opcode = static_cast<int>(UdmaSqOpcode::UDMA_OPC_WRITE);
        wqe->comm.se = 1;
        wqe->comm.cqe = cqe;
        FillRmtEid(wqe->comm.rmtEid);
        SplitAddr(kRmtMapped + 0x300, wqe->comm.rmtAddrLow, wqe->comm.rmtAddrHigh);
        SplitAddr(kLocalMapped + localOff, wqe->u.sge.dataAddrLow, wqe->u.sge.dataAddrHigh);
        wqe->u.sge.length = 128;
    };
    // 历史批 1..4 各占 2 槽（pi=2,4,6,8，cqe 在奇数槽），批 5 回绕覆写槽 0/1（pi=10）
    for (uint32_t slot = 0; slot < kDepth; ++slot) {
        fillWrite(slot, 0x40, (slot % 2 == 1) ? 1 : 0);
    }
    fillWrite(0, 0x100, 0);
    fillWrite(1, 0x110, 1);

    Rt91095StarsUbdmaDBmodeSqe ubSqe;
    memset(&ubSqe, 0, sizeof(ubSqe));
    ubSqe.jettyId1 = HcclSim::HCCL_VM_AICPU_USER_CTL_JETTY_ID_BEGIN;
    ubSqe.piValue1 = 10;
    ParseUdmaDoorbellSqe(21, &ubSqe);

    // ci=8（上一门铃 pi），只解析批 5 的两条，不重解析历史批
    const auto tasks = CollectTasks();
    ASSERT_EQ(tasks.size(), 2U);
    EXPECT_EQ(tasks[0].taskType, HccLTaskMetaType::MEM_CPY);
    EXPECT_EQ(tasks[0].taskData.transMem.srcOffset, kLocalStart + 0x100);
    EXPECT_EQ(tasks[0].taskData.transMem.dstOffset, kRmtStart + 0x300);
    EXPECT_EQ(tasks[1].taskType, HccLTaskMetaType::MEM_CPY);
    EXPECT_EQ(tasks[1].taskData.transMem.srcOffset, kLocalStart + 0x110);
    ExpectIdentity(tasks[0]);
    ExpectIdentity(tasks[1]);
}

TEST_F(DeviceSqeTaskResolutionTest, UdmaWriteWithNotifyStraddleRingTailTaskFields)
{
    constexpr uint32_t kDepth = 8;
    alignas(64) uint8_t wqeBuffer[HCCL_WQE_SIZE * kDepth] = {};
    InsertAicpuJetty(reinterpret_cast<uint64_t>(wqeBuffer), kDepth);

    auto fillWrite = [&](uint32_t slot, uint64_t localOff, uint64_t rmtOff, uint32_t cqe) {
        auto* wqe = reinterpret_cast<UdmaSqeWrite*>(wqeBuffer + slot * HCCL_WQE_SIZE);
        memset(wqe, 0, sizeof(UdmaSqeWrite));
        wqe->comm.opcode = static_cast<int>(UdmaSqOpcode::UDMA_OPC_WRITE);
        wqe->comm.se = 1;
        wqe->comm.cqe = cqe;
        FillRmtEid(wqe->comm.rmtEid);
        SplitAddr(kRmtMapped + rmtOff, wqe->comm.rmtAddrLow, wqe->comm.rmtAddrHigh);
        SplitAddr(kLocalMapped + localOff, wqe->u.sge.dataAddrLow, wqe->u.sge.dataAddrHigh);
        wqe->u.sge.length = 256;
    };
    // 历史批 1：槽 0..5（cqe 槽 5，pi=6）
    for (uint32_t slot = 0; slot < 6; ++slot) {
        fillWrite(slot, 0x40, 0x500, (slot == 5) ? 1 : 0);
    }
    // 批 2：槽 6 WRITE + notify 起始槽 7 跨环尾（槽 7 前 64B + 槽 0 后 32B，pi=9）
    fillWrite(6, 0x70, 0x600, 0);
    UdmaSqeWriteWithNotify notifyWqe{};
    notifyWqe.comm.opcode = static_cast<int>(UdmaSqOpcode::UDMA_OPC_WRITE_WITH_NOTIFY);
    notifyWqe.comm.se = 1;
    notifyWqe.comm.cqe = 1;
    FillRmtEid(notifyWqe.comm.rmtEid);
    SplitAddr(kRmtMapped + 0x700, notifyWqe.comm.rmtAddrLow, notifyWqe.comm.rmtAddrHigh);
    SplitAddr(0x777, notifyWqe.notify.notifyAddrLow, notifyWqe.notify.notifyAddrHigh);
    SplitAddr(kLocalMapped + 0x80, notifyWqe.localU.sge.dataAddrLow, notifyWqe.localU.sge.dataAddrHigh);
    notifyWqe.localU.sge.length = 256;
    memcpy(wqeBuffer + 7 * HCCL_WQE_SIZE, &notifyWqe, HCCL_WQE_SIZE);
    memset(wqeBuffer, 0, HCCL_WQE_SIZE);
    memcpy(wqeBuffer, reinterpret_cast<const uint8_t*>(&notifyWqe) + HCCL_WQE_SIZE, sizeof(notifyWqe) - HCCL_WQE_SIZE);

    Rt91095StarsUbdmaDBmodeSqe ubSqe;
    memset(&ubSqe, 0, sizeof(ubSqe));
    ubSqe.jettyId1 = HcclSim::HCCL_VM_AICPU_USER_CTL_JETTY_ID_BEGIN;
    ubSqe.piValue1 = 9;
    ParseUdmaDoorbellSqe(22, &ubSqe);

    // ci=6：槽 6 数据任务 + 跨尾 notify 的组合任务（notify/localU 在槽 0 续段，拼装后解析）
    const auto tasks = CollectTasks();
    ASSERT_EQ(tasks.size(), 2U);
    EXPECT_EQ(tasks[0].taskType, HccLTaskMetaType::MEM_CPY);
    EXPECT_EQ(tasks[0].taskData.transMem.srcOffset, kLocalStart + 0x70);
    EXPECT_EQ(tasks[0].taskData.transMem.dstOffset, kRmtStart + 0x600);
    EXPECT_EQ(tasks[1].taskType, HccLTaskMetaType::WRITE_WITH_NOTIFY);
    const auto& wn = tasks[1].taskData.writeWithNotify;
    EXPECT_EQ(wn.srcOffset, kLocalStart + 0x80);
    EXPECT_EQ(wn.dstOffset, kRmtStart + 0x700);
    EXPECT_EQ(wn.len, 256U);
    EXPECT_EQ(wn.notifyId, HcclSim::MakeNotifyTaskId(static_cast<uint32_t>(rmtDevId), static_cast<uint32_t>(0x777)));
}

TEST_F(DeviceSqeTaskResolutionTest, UdmaU16PiWrapParsesBatch)
{
    constexpr uint32_t kDepth = 8;
    alignas(64) uint8_t wqeBuffer[HCCL_WQE_SIZE * kDepth] = {};
    InsertAicpuJetty(reinterpret_cast<uint64_t>(wqeBuffer), kDepth);

    auto fillWrite = [&](uint32_t slot, uint64_t localOff, uint32_t cqe) {
        auto* wqe = reinterpret_cast<UdmaSqeWrite*>(wqeBuffer + slot * HCCL_WQE_SIZE);
        memset(wqe, 0, sizeof(UdmaSqeWrite));
        wqe->comm.opcode = static_cast<int>(UdmaSqOpcode::UDMA_OPC_WRITE);
        wqe->comm.se = 1;
        wqe->comm.cqe = cqe;
        FillRmtEid(wqe->comm.rmtEid);
        SplitAddr(kRmtMapped + 0x300, wqe->comm.rmtAddrLow, wqe->comm.rmtAddrHigh);
        SplitAddr(kLocalMapped + localOff, wqe->u.sge.dataAddrLow, wqe->u.sge.dataAddrHigh);
        wqe->u.sge.length = 128;
    };
    // 位置 65532..65533 → 槽 4/5（批末 cqe 槽 5）；65534..65535 → 槽 6/7（批末 cqe 槽 7）
    fillWrite(4, 0x40, 0);
    fillWrite(5, 0x40, 1);
    fillWrite(6, 0x140, 0);
    fillWrite(7, 0x150, 1);

    Rt91095StarsUbdmaDBmodeSqe ubSqe;
    memset(&ubSqe, 0, sizeof(ubSqe));
    ubSqe.jettyId1 = HcclSim::HCCL_VM_AICPU_USER_CTL_JETTY_ID_BEGIN;
    ubSqe.piValue1 = 0; // 65536 自然回绕
    ParseUdmaDoorbellSqe(23, &ubSqe);

    // ci=65534，模差 count=2：只解析槽 6/7
    const auto tasks = CollectTasks();
    ASSERT_EQ(tasks.size(), 2U);
    EXPECT_EQ(tasks[0].taskData.transMem.srcOffset, kLocalStart + 0x140);
    EXPECT_EQ(tasks[1].taskData.transMem.srcOffset, kLocalStart + 0x150);
}

// ==================== 用例形态镜像（解析侧，免端到端慢速执行）====================
// 以下用例镜像 hlt JettySQOverflow 各 case 在 device 解析侧产生的 WQE 形态，
// 验证回绕修复对这些形态解析正确。case13(race)/case14(desc 复用) 的探测目标在
// hcomm 库内部（非模拟器解析侧），其解析形态即批 WRITE（见 EightWriteDescs），
// race/overflow 计数由 test_ascend_hal_stub 覆盖，故不另设解析镜像。

// case16 BatchNotifyDesc：批 = (n-1) WRITE + 1 WRITE_WITH_NOTIFY（末 desc），
// WQEBB 计数 = n+1（WN 占两槽）；WN 起始槽 = 环深-1 时跨环尾拆分。
TEST_F(DeviceSqeTaskResolutionTest, BatchNotifyDesc_NplusOneWithStraddle)
{
    constexpr uint32_t kDepth = 8;
    alignas(64) uint8_t wqeBuffer[HCCL_WQE_SIZE * kDepth] = {};
    InsertAicpuJetty(reinterpret_cast<uint64_t>(wqeBuffer), kDepth);

    auto fillWrite = [&](uint32_t slot, uint64_t localOff, uint64_t rmtOff, uint32_t cqe) {
        auto* wqe = reinterpret_cast<UdmaSqeWrite*>(wqeBuffer + slot * HCCL_WQE_SIZE);
        memset(wqe, 0, sizeof(UdmaSqeWrite));
        wqe->comm.opcode = static_cast<int>(UdmaSqOpcode::UDMA_OPC_WRITE);
        wqe->comm.se = 1;
        wqe->comm.cqe = cqe;
        FillRmtEid(wqe->comm.rmtEid);
        SplitAddr(kRmtMapped + rmtOff, wqe->comm.rmtAddrLow, wqe->comm.rmtAddrHigh);
        SplitAddr(kLocalMapped + localOff, wqe->u.sge.dataAddrLow, wqe->u.sge.dataAddrHigh);
        wqe->u.sge.length = 256;
    };
    // 历史批：槽 0..3 WRITE（cqe 槽 3，pi=4）
    for (uint32_t slot = 0; slot < 4; ++slot) {
        fillWrite(slot, 0x40, 0x500, (slot == 3) ? 1 : 0);
    }
    // case16 批：n=4 desc = 3 WRITE(槽 4,5,6) + 1 WN(槽 7 跨尾→槽 0)，WQEBB=3+2=5=n+1，pi=9
    fillWrite(4, 0x100, 0x600, 0);
    fillWrite(5, 0x110, 0x610, 0);
    fillWrite(6, 0x120, 0x620, 0);
    UdmaSqeWriteWithNotify notifyWqe{};
    notifyWqe.comm.opcode = static_cast<int>(UdmaSqOpcode::UDMA_OPC_WRITE_WITH_NOTIFY);
    notifyWqe.comm.se = 1;
    notifyWqe.comm.cqe = 1;
    FillRmtEid(notifyWqe.comm.rmtEid);
    SplitAddr(kRmtMapped + 0x700, notifyWqe.comm.rmtAddrLow, notifyWqe.comm.rmtAddrHigh);
    SplitAddr(0x777, notifyWqe.notify.notifyAddrLow, notifyWqe.notify.notifyAddrHigh);
    SplitAddr(kLocalMapped + 0x130, notifyWqe.localU.sge.dataAddrLow, notifyWqe.localU.sge.dataAddrHigh);
    notifyWqe.localU.sge.length = 256;
    memcpy(wqeBuffer + 7 * HCCL_WQE_SIZE, &notifyWqe, HCCL_WQE_SIZE);
    memset(wqeBuffer, 0, HCCL_WQE_SIZE);
    memcpy(wqeBuffer, reinterpret_cast<const uint8_t*>(&notifyWqe) + HCCL_WQE_SIZE, sizeof(notifyWqe) - HCCL_WQE_SIZE);

    Rt91095StarsUbdmaDBmodeSqe ubSqe;
    memset(&ubSqe, 0, sizeof(ubSqe));
    ubSqe.jettyId1 = HcclSim::HCCL_VM_AICPU_USER_CTL_JETTY_ID_BEGIN;
    ubSqe.piValue1 = 9;
    ParseUdmaDoorbellSqe(30, &ubSqe);

    // ci=4：3 个数据任务 + 1 个跨尾 WN 组合任务（n+1=5 槽）
    const auto tasks = CollectTasks();
    ASSERT_EQ(tasks.size(), 4U);
    for (uint32_t i = 0; i < 3; ++i) {
        EXPECT_EQ(tasks[i].taskType, HccLTaskMetaType::MEM_CPY);
        ExpectIdentity(tasks[i]);
    }
    EXPECT_EQ(tasks[0].taskData.transMem.srcOffset, kLocalStart + 0x100);
    EXPECT_EQ(tasks[2].taskData.transMem.dstOffset, kRmtStart + 0x620);
    EXPECT_EQ(tasks[3].taskType, HccLTaskMetaType::WRITE_WITH_NOTIFY);
    const auto& wn = tasks[3].taskData.writeWithNotify;
    EXPECT_EQ(wn.srcOffset, kLocalStart + 0x130);
    EXPECT_EQ(wn.dstOffset, kRmtStart + 0x700);
    EXPECT_EQ(wn.len, 256U);
    EXPECT_EQ(wn.notifyId, HcclSim::MakeNotifyTaskId(static_cast<uint32_t>(rmtDevId), static_cast<uint32_t>(0x777)));
}

// case7 BatchTransfer / case14 BatchDescReuse：单门铃 8 个 WRITE desc（一批 8 WQE）。
// desc 复用与否不改变下发 WQE 形态，解析侧等价。
TEST_F(DeviceSqeTaskResolutionTest, BatchTransfer_EightWriteDescsOneDoorbell)
{
    constexpr uint32_t kDepth = 16;
    alignas(64) uint8_t wqeBuffer[HCCL_WQE_SIZE * kDepth] = {};
    InsertAicpuJetty(reinterpret_cast<uint64_t>(wqeBuffer), kDepth);

    for (uint32_t i = 0; i < 8; ++i) {
        auto* wqe = reinterpret_cast<UdmaSqeWrite*>(wqeBuffer + i * HCCL_WQE_SIZE);
        memset(wqe, 0, sizeof(UdmaSqeWrite));
        wqe->comm.opcode = static_cast<int>(UdmaSqOpcode::UDMA_OPC_WRITE);
        wqe->comm.se = 1;
        wqe->comm.cqe = (i == 7) ? 1 : 0;
        FillRmtEid(wqe->comm.rmtEid);
        SplitAddr(kRmtMapped + 0x300 + i * 0x10, wqe->comm.rmtAddrLow, wqe->comm.rmtAddrHigh);
        SplitAddr(kLocalMapped + 0x100 + i * 0x10, wqe->u.sge.dataAddrLow, wqe->u.sge.dataAddrHigh);
        wqe->u.sge.length = 128;
    }

    Rt91095StarsUbdmaDBmodeSqe ubSqe;
    memset(&ubSqe, 0, sizeof(ubSqe));
    ubSqe.jettyId1 = HcclSim::HCCL_VM_AICPU_USER_CTL_JETTY_ID_BEGIN;
    ubSqe.piValue1 = 8;
    ParseUdmaDoorbellSqe(31, &ubSqe);

    // 新环 ci=0，一批 8 条全解析
    const auto tasks = CollectTasks();
    ASSERT_EQ(tasks.size(), 8U);
    for (uint32_t i = 0; i < 8; ++i) {
        EXPECT_EQ(tasks[i].taskType, HccLTaskMetaType::MEM_CPY);
        EXPECT_EQ(tasks[i].taskData.transMem.srcOffset, kLocalStart + 0x100 + i * 0x10);
        EXPECT_EQ(tasks[i].taskData.transMem.dstOffset, kRmtStart + 0x300 + i * 0x10);
        ExpectIdentity(tasks[i]);
    }
}

// case3 Read：READ 批跨环尾（槽 6,7,0,1），src=远端 / dst=本地 反向解析在回绕下正确。
TEST_F(DeviceSqeTaskResolutionTest, ReadBatchAcrossRingWrap)
{
    constexpr uint32_t kDepth = 8;
    alignas(64) uint8_t wqeBuffer[HCCL_WQE_SIZE * kDepth] = {};
    InsertAicpuJetty(reinterpret_cast<uint64_t>(wqeBuffer), kDepth);

    auto fillRead = [&](uint32_t slot, uint64_t localOff, uint64_t rmtOff, uint32_t cqe) {
        auto* wqe = reinterpret_cast<UdmaSqeWrite*>(wqeBuffer + slot * HCCL_WQE_SIZE);
        memset(wqe, 0, sizeof(UdmaSqeWrite));
        wqe->comm.opcode = static_cast<int>(UdmaSqOpcode::UDMA_OPC_READ);
        wqe->comm.se = 1;
        wqe->comm.cqe = cqe;
        wqe->comm.inlineEn = 0;
        wqe->comm.udfFlag = 0;
        FillRmtEid(wqe->comm.rmtEid);
        SplitAddr(kRmtMapped + rmtOff, wqe->comm.rmtAddrLow, wqe->comm.rmtAddrHigh);
        SplitAddr(kLocalMapped + localOff, wqe->u.sge.dataAddrLow, wqe->u.sge.dataAddrHigh);
        wqe->u.sge.length = 256;
    };
    // 历史批：槽 0..5 READ（cqe 槽 5，pi=6）
    for (uint32_t slot = 0; slot < 6; ++slot) {
        fillRead(slot, 0x40, 0x400, (slot == 5) ? 1 : 0);
    }
    // 新批：槽 6,7,0,1 READ（cqe 槽 1，pi=10），跨环尾
    fillRead(6, 0x100, 0x500, 0);
    fillRead(7, 0x110, 0x510, 0);
    fillRead(0, 0x120, 0x520, 0);
    fillRead(1, 0x130, 0x530, 1);

    Rt91095StarsUbdmaDBmodeSqe ubSqe;
    memset(&ubSqe, 0, sizeof(ubSqe));
    ubSqe.jettyId1 = HcclSim::HCCL_VM_AICPU_USER_CTL_JETTY_ID_BEGIN;
    ubSqe.piValue1 = 10;
    ParseUdmaDoorbellSqe(32, &ubSqe);

    // ci=6：只解析新批 4 条 READ（src 远端 / dst 本地）
    const auto tasks = CollectTasks();
    ASSERT_EQ(tasks.size(), 4U);
    const uint64_t expectLocal[4] = {0x100, 0x110, 0x120, 0x130};
    const uint64_t expectRmt[4] = {0x500, 0x510, 0x520, 0x530};
    for (uint32_t i = 0; i < 4; ++i) {
        EXPECT_EQ(tasks[i].taskType, HccLTaskMetaType::MEM_CPY);
        EXPECT_EQ(tasks[i].taskData.transMem.srcOffset, kRmtStart + expectRmt[i]);
        EXPECT_EQ(tasks[i].taskData.transMem.srcDeviceId, static_cast<uint32_t>(rmtDevId));
        EXPECT_EQ(tasks[i].taskData.transMem.dstOffset, kLocalStart + expectLocal[i]);
        EXPECT_EQ(tasks[i].taskData.transMem.dstDeviceId, static_cast<uint32_t>(localDevId));
        ExpectIdentity(tasks[i]);
    }
}

// case9 Drain：flood 堆积（多批回绕）→ 排空 → 恢复下发批。drain 本身是 hal/通道 API
// （test_ascend_hal_stub 覆盖），解析侧验证排空后新批 ci 链连续、只解析新批。
TEST_F(DeviceSqeTaskResolutionTest, DrainPostFloodWriteBatchContinuity)
{
    constexpr uint32_t kDepth = 8;
    alignas(64) uint8_t wqeBuffer[HCCL_WQE_SIZE * kDepth] = {};
    InsertAicpuJetty(reinterpret_cast<uint64_t>(wqeBuffer), kDepth);

    auto fillWrite = [&](uint32_t slot, uint64_t localOff, uint32_t cqe) {
        auto* wqe = reinterpret_cast<UdmaSqeWrite*>(wqeBuffer + slot * HCCL_WQE_SIZE);
        memset(wqe, 0, sizeof(UdmaSqeWrite));
        wqe->comm.opcode = static_cast<int>(UdmaSqOpcode::UDMA_OPC_WRITE);
        wqe->comm.se = 1;
        wqe->comm.cqe = cqe;
        FillRmtEid(wqe->comm.rmtEid);
        SplitAddr(kRmtMapped + 0x300, wqe->comm.rmtAddrLow, wqe->comm.rmtAddrHigh);
        SplitAddr(kLocalMapped + localOff, wqe->u.sge.dataAddrLow, wqe->u.sge.dataAddrHigh);
        wqe->u.sge.length = 128;
    };
    // flood 历史：批 1..5 各 2 槽（pi=10，批 5 覆写槽 0/1，cqe 槽 1）
    for (uint32_t slot = 0; slot < kDepth; ++slot) {
        fillWrite(slot, 0x40, (slot % 2 == 1) ? 1 : 0);
    }
    fillWrite(0, 0x40, 0);
    fillWrite(1, 0x40, 1);
    // Drain 后恢复下发批：槽 2/3（pi=12），标记偏移区分
    fillWrite(2, 0x900, 0);
    fillWrite(3, 0x910, 1);

    Rt91095StarsUbdmaDBmodeSqe ubSqe;
    memset(&ubSqe, 0, sizeof(ubSqe));
    ubSqe.jettyId1 = HcclSim::HCCL_VM_AICPU_USER_CTL_JETTY_ID_BEGIN;
    ubSqe.piValue1 = 12;
    ParseUdmaDoorbellSqe(33, &ubSqe);

    // ci=10：仅解析 Drain 后新批 2 条
    const auto tasks = CollectTasks();
    ASSERT_EQ(tasks.size(), 2U);
    EXPECT_EQ(tasks[0].taskData.transMem.srcOffset, kLocalStart + 0x900);
    EXPECT_EQ(tasks[1].taskData.transMem.srcOffset, kLocalStart + 0x910);
    ExpectIdentity(tasks[0]);
    ExpectIdentity(tasks[1]);
}

namespace {
struct HixlCaptureScope {
    HixlCaptureScope(uint32_t rank, uint32_t device)
    {
        sim::operation::CurrOpDetailId() = 0;
        HcclSim::g_hcommLevel2Context = {rank, device, 1U, true, false};
    }
    ~HixlCaptureScope() { HcclSim::g_hcommLevel2Context = {}; }
};
} // namespace

TEST_F(DeviceSqeTaskResolutionTest, HixlCaptureIdentityOverridesDefaultCommunicator)
{
    HixlCaptureScope scope(localRank, localDevId);
    TaskIdentity identity{};
    ASSERT_TRUE(ResolveCurrentTaskIdentity(identity));
    EXPECT_EQ(identity.commId, HcclSim::HCOMM_LEVEL2_CAPTURE_ID);
    EXPECT_EQ(identity.rankId, localRank);
    EXPECT_EQ(identity.deviceId, localDevId);
}

TEST_F(DeviceSqeTaskResolutionTest, HixlCaptureRejectsCopyBeyondDeviceAllocation)
{
    HixlCaptureScope scope(localRank, localDevId);
    EXPECT_FALSE(ResolveTaskAddress(kLocalMapped + kBlockSize - 8, localDevId, 16).ok());
    EXPECT_TRUE(HcclSim::g_hcommLevel2Context.failed);
}

TEST_F(DeviceSqeTaskResolutionTest, HixlCtpBindingValidatesActualPeerProtocol)
{
    using namespace sim::runtime;
    EndPoint local{}, peer{};
    local.device_id = localDevId;
    peer.device_id = rmtDevId;
    const auto localId = runnerdb_test::InsertRecord(local);
    const auto peerId = runnerdb_test::InsertRecord(peer);
    RaContext localCtx{}, peerCtx{};
    localCtx.endpoint_id = localId;
    peerCtx.endpoint_id = peerId;
    const auto localCtxId = runnerdb_test::InsertRecord(localCtx);
    const auto peerCtxId = runnerdb_test::InsertRecord(peerCtx);
    RaTp tp{};
    tp.ctx_handle = localCtxId;
    tp.local_endpoint_id = localId;
    tp.remote_endpoint_id = peerId;
    tp.protocol = HcclSim::HIXL_CTP_PROTOCOL;
    tp.status = 1;
    RaJetty jetty{};
    jetty.ctx_handle = localCtxId;
    jetty.peer_endpoint_id = peerId;
    jetty.tp_import_ctx = peerCtxId;
    jetty.local_tp_handle = runnerdb_test::InsertRecord(tp);
    tp.ctx_handle = peerCtxId;
    tp.local_endpoint_id = peerId;
    tp.remote_endpoint_id = localId;
    jetty.peer_tp_handle = runnerdb_test::InsertRecord(tp);
    uint8_t protocol = 0;
    ASSERT_TRUE(ResolveJettyTpProtocol(jetty, protocol));
    EXPECT_EQ(protocol, HcclSim::HIXL_CTP_PROTOCOL);
    ASSERT_TRUE(
        Db::Update<RaTp>(
            HcclSim::Storage::Eq(&RaTp::id, jetty.peer_tp_handle), HcclSim::Storage::Set(&RaTp::protocol, uint8_t{9}))
            .ok());
    EXPECT_FALSE(ResolveJettyTpProtocol(jetty, protocol));
}

TEST(HixlCtpCoverageTest, RejectsGapsAndDuplicateBytes)
{
    HcclSim::TransferCoverage coverage;
    ASSERT_TRUE(coverage.Add(100, 200, 4, 100, 200, 8));
    EXPECT_FALSE(coverage.Complete());
    EXPECT_FALSE(coverage.Add(102, 202, 4, 100, 200, 8));
    ASSERT_TRUE(coverage.Add(104, 204, 4, 100, 200, 8));
    EXPECT_TRUE(coverage.Complete());
}
