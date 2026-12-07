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
 * See the License for details.
 * See the License in the root of the software repository for the full text of the License.
 */

// 主机侧代理 drvMemcpy（src/proxy/level3/ascend_hal_stub.cc）的地址分类与错误
// 传播回归。IsDeviceAddress 三态合同（命中 OK+true / 确定未命中 OK+false /
// 查询无法完成原样传播错误码）与 drvMemcpy 的对应行为一并锁定：
//   - 分类失败不得冒充 host 分类进入底层拷贝（128p 拆卸期 HOST_TO_HOST 裸
//     memcpy 设备地址崩溃链的边界修复）；
//   - aclrtMemcpy 失败不得返回驱动成功；
//   - 正常 host-to-host 分类与拷贝行为保持不变。
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <fcntl.h>
#include <sys/mman.h>
#include <gtest/gtest.h>

#include "ascend_hal.h"
#include "hccl_proxy_common.h"
#include "runtime_state/db_sim_runner_ops.h"
#include "runtime_state/db_sim_runner_common.h"
#include "runtime_state/sim_models.h"
#include "store_sim_shm_ops.h"
#include "store_sim_device_memory_manager.h"
#include "store_sim_resource_root.h"
#include "sqlite/simulation_storage_test_helper.h"
#include "storage/storage_runtime.h"

namespace {
const std::string kTestDbPath = "/tmp/test_ascend_hal_proxy_stub.db";
const std::string kUbDbPath = "/tmp/test_hal_ub_shmem.db";
} // namespace
extern uint64_t g_cur_server_key;
extern bool TryResolveHostShmIdx(uint64_t addr, uint32_t& outShmIdx);

class AscendHalProxyStubTest : public testing::Test {
protected:
    void SetUp() override
    {
        // 每用例关闭会话并删除库文件后重建（等价既有 runnerdb 测试隔离语义）
        ASSERT_TRUE(runnerdb_test::ResetTestSession(kTestDbPath, kTestDbPath));
    }

    void TearDown() override { runnerdb_test::CleanUpDatabases(kTestDbPath, kTestDbPath); }

    /// 插入一行 DEV 设备映射块，返回行 id（0 = 失败）
    static uint64_t InsertDevBlock(uint64_t ptr, uint64_t size)
    {
        sim::runtime::VirtualMemBlock block{};
        block.start_ptr = ptr;
        block.dev_mapped_ptr = ptr;
        block.size = size;
        block.device_id = 1U;
        block.rank_id = 1U;
        block.src_type = static_cast<uint8_t>(sim::runtime::VIR_MEM_TYPE_DEV);
        return runnerdb_test::InsertRecord(block);
    }
};

// ---- IsDeviceAddress 三态合同 ----

// 查询完成且命中：DEV 块覆盖的地址 → OK+true
TEST_F(AscendHalProxyStubTest, IsDeviceAddress_HitReturnsOkTrue)
{
    constexpr uint64_t kBase = 0x100000000ULL;
    ASSERT_NE(InsertDevBlock(kBase, 0x1000ULL), 0U);
    const auto hit = sim::IsDeviceAddress(reinterpret_cast<void*>(kBase + 0x800ULL));
    ASSERT_TRUE(hit.ok());
    ASSERT_TRUE(hit.value.has_value());
    EXPECT_TRUE(*hit.value);
}

// 查询完成且确定未命中（NOT_FOUND 是业务结果不是错误）→ OK+false
TEST_F(AscendHalProxyStubTest, IsDeviceAddress_MissReturnsOkFalse)
{
    ASSERT_NE(InsertDevBlock(0x100000000ULL, 0x1000ULL), 0U);
    const auto miss = sim::IsDeviceAddress(reinterpret_cast<void*>(0x200000000ULL));
    ASSERT_TRUE(miss.ok());
    ASSERT_TRUE(miss.value.has_value());
    EXPECT_FALSE(*miss.value);
}

// 查询无法完成（会话已关闭）→ 原错误码与诊断传播，不得转成 false 冒充未命中
TEST_F(AscendHalProxyStubTest, IsDeviceAddress_QueryFailurePropagatesErrorCode)
{
    const auto closed = HcclSim::Storage::StorageRuntime::CloseProcessSession();
    ASSERT_TRUE(closed.ok()) << closed.diagnostic;
    const auto failed = sim::IsDeviceAddress(reinterpret_cast<void*>(0x100000000ULL));
    EXPECT_FALSE(failed.ok());
    EXPECT_FALSE(failed.value.has_value()) << "失败结果不得携带值载荷";
    EXPECT_NE(failed.diagnostic.find("session"), std::string::npos) << failed.diagnostic;
}

// ---- drvMemcpy 分类与拷贝错误传播 ----

// 分类失败（src 查询无法完成）→ 不进入底层拷贝，返回驱动内部错误而非成功
TEST_F(AscendHalProxyStubTest, DrvMemcpy_ClassificationFailureSkipsCopyAndReturnsDriverError)
{
    const auto closed = HcclSim::Storage::StorageRuntime::CloseProcessSession();
    ASSERT_TRUE(closed.ok()) << closed.diagnostic;
    uint64_t src = 0x1111U;
    uint64_t dst = 0x2222U;
    const DVresult result = drvMemcpy((DVdeviceptr)&dst, sizeof(dst), (DVdeviceptr)&src, sizeof(src));
    EXPECT_EQ(result, DRV_ERROR_INNER_ERR);
    EXPECT_EQ(dst, 0x2222U); // 未进入底层拷贝，目的缓冲未被写
}

// 分类成功（双 host → HOST_TO_HOST）但 aclrtMemcpy 上界报错 → 不得返回驱动成功
TEST_F(AscendHalProxyStubTest, DrvMemcpy_CopyFailurePropagatesDriverError)
{
    uint64_t src = 0x1111U;
    uint64_t dst = 0x2222U;
    const DVresult result = drvMemcpy((DVdeviceptr)&dst, sizeof(dst), (DVdeviceptr)&src, sizeof(src) + 1U);
    EXPECT_EQ(result, DRV_ERROR_INNER_ERR);
    EXPECT_EQ(dst, 0x2222U); // 拷贝未发生
}

// 正常路径保持：双 host 分类 → HOST_TO_HOST 实拷贝 → 驱动成功
TEST_F(AscendHalProxyStubTest, DrvMemcpy_HostToHostCopiesAndSucceeds)
{
    uint64_t src = 0x1111U;
    uint64_t dst = 0x2222U;
    const DVresult result = drvMemcpy((DVdeviceptr)&dst, sizeof(dst), (DVdeviceptr)&src, sizeof(src));
    EXPECT_EQ(result, DRV_ERROR_NONE);
    EXPECT_EQ(dst, 0x1111U);
}

// 分类成功且目的为已登记设备地址 → H2D 路径按原 kind 选择（不因错误处理改动
// 而改变分类结果）：dst 命中 DEV 块时 isDstHost=false 的分支保持可达；src 为
// host 栈地址（OK+false）。未登记 PhyMemBlock 的虚拟设备地址在 aclrtMemcpy 的
// H2D 翻译失败（ACL_ERROR_INTERNAL_ERROR）→ 驱动错误传播，不再走 H2H 裸 memcpy。
TEST_F(AscendHalProxyStubTest, DrvMemcpy_DeviceDstClassificationStillSelectsHostToDevice)
{
    constexpr uint64_t kDevBase = 0x100000000ULL;
    ASSERT_NE(InsertDevBlock(kDevBase, 0x1000ULL), 0U);
    uint64_t src = 0x1111U;
    const DVresult result = drvMemcpy((DVdeviceptr)(kDevBase + 0x800ULL), 8U, (DVdeviceptr)&src, sizeof(src));
    EXPECT_EQ(result, DRV_ERROR_INNER_ERR);
}

// ---- drvGetDevNum：数当前 server 已编入通信域(status=1)的在线设备 ----
// 语义对齐 aclrtGetDeviceCount（Server.used_dev_num）与真实驱动"本机可见设备数"：
// 只计当前 server 的 status=1 设备，其他 server 不计入。启动早期 trace 可能在
// server/runner/ctx 尚未就绪时探测，此时返回 DRV_ERROR_NOT_SUPPORT 且不写出参；
// 运行时就绪后的空集与查询失败仍返回 DRV_ERROR_NO_DEVICE。

extern uint64_t g_cur_server_key;

class DrvGetDevNumTest : public testing::Test {
protected:
    uint64_t serverId{0};
    uint64_t firstDeviceId{0};

    void SetUp() override
    {
        ASSERT_TRUE(runnerdb_test::ResetTestSession(kTestDbPath, kTestDbPath));
        sim::runtime::Server server{};
        server.pod_id = 100;
        serverId = runnerdb_test::InsertRecord<sim::runtime::Server>(server);
        ASSERT_NE(serverId, 0U);
        sim::runtime::Host host{};
        host.server_id = serverId;
        host.arch = 1;
        ASSERT_NE(runnerdb_test::InsertRecord<sim::runtime::Host>(host), 0U);
        firstDeviceId = InsertDeviceWithStatus(0, 0);
        ASSERT_NE(firstDeviceId, 0U);

        g_cur_server_key = serverId;
        sim::runtime::Runner runner{};
        ASSERT_TRUE(sim::runtime::GetCurrRunnerTls(serverId, runner));
        sim::runtime::Context context{};
        context.device_id = firstDeviceId;
        context.is_default = 1;
        context.ref_cnt = 1;
        const uint64_t ctxId = runnerdb_test::InsertRecord<sim::runtime::Context>(context);
        ASSERT_NE(ctxId, 0U);
        ASSERT_TRUE(sim::runtime::SetCurrCtxTls(ctxId));
    }

    void TearDown() override
    {
        g_cur_server_key = 0;
        runnerdb_test::CleanUpDatabases(kTestDbPath, kTestDbPath);
    }

    static uint64_t InsertDeviceWithStatus(uint32_t physicalId, uint32_t status, uint32_t serverId = 1)
    {
        sim::runtime::Device device{};
        device.server_id = serverId;
        device.logic_id = physicalId;
        device.physical_id = physicalId;
        device.status = status;
        return runnerdb_test::InsertRecord<sim::runtime::Device>(device);
    }
};

TEST_F(DrvGetDevNumTest, MixedStatusCountsOnlyInDomainDevicesOnCurrentServer)
{
    // SetUp 已有 1 台 status=0；当前 server 再加 2 台 status=0 与 2 台 status=1，
    // 另一台 server 上加 1 台 status=1（不计入）
    ASSERT_NE(InsertDeviceWithStatus(1, 0), 0U);
    ASSERT_NE(InsertDeviceWithStatus(2, 0), 0U);
    ASSERT_NE(InsertDeviceWithStatus(3, 1), 0U);
    ASSERT_NE(InsertDeviceWithStatus(4, 1), 0U);
    ASSERT_NE(InsertDeviceWithStatus(5, 1, 2), 0U);

    uint32_t numDev = 0;
    EXPECT_EQ(drvGetDevNum(&numDev), DRV_ERROR_NONE);
    EXPECT_EQ(numDev, 2U);
}

TEST_F(DrvGetDevNumTest, EmptySetReturnsNoDeviceWithoutWritingOut)
{
    // 当前 server 无在域设备（只有 status=0；其他 server 的在域设备不计入）：
    // 查询成功但空集 → NO_DEVICE，不写出参，不当作后端失败路径
    ASSERT_TRUE(runnerdb_test::ClearRecords<sim::runtime::Device>());
    ASSERT_NE(InsertDeviceWithStatus(1, 0), 0U);
    ASSERT_NE(InsertDeviceWithStatus(2, 1, 2), 0U);

    uint32_t numDev = 12345;
    EXPECT_EQ(drvGetDevNum(&numDev), DRV_ERROR_NO_DEVICE);
    EXPECT_EQ(numDev, 12345U);
}

TEST_F(DrvGetDevNumTest, BackendFailureReturnsNoDevice)
{
    // 后端错误注入（会话关闭）：与旧实现相同返回 NO_DEVICE，不写出参
    const auto closed = HcclSim::Storage::StorageRuntime::CloseProcessSession();
    ASSERT_TRUE(closed.ok()) << closed.diagnostic;

    uint32_t numDev = 7;
    EXPECT_EQ(drvGetDevNum(&numDev), DRV_ERROR_NO_DEVICE);
    EXPECT_EQ(numDev, 7U);

    // 恢复会话供 TearDown 清理
    ASSERT_TRUE(runnerdb_test::ResetTestSession(kTestDbPath, kTestDbPath));
}

TEST_F(DrvGetDevNumTest, MissingServerReturnsNotSupportWithoutWritingOut)
{
    // 启动早期尚不能确定 server：trace 探测按 NOT_SUPPORT 静默兜底，不触库。
    g_cur_server_key = 0;
    uint32_t numDev = 3;
    EXPECT_EQ(drvGetDevNum(&numDev), DRV_ERROR_NOT_SUPPORT);
    EXPECT_EQ(numDev, 3U);
}

TEST_F(DrvGetDevNumTest, MissingCurrentContextReturnsNotSupportWithoutWritingOut)
{
    // 图模式可能已通过 MPI 确定 server，但尚未执行 aclrtSetDevice。
    ASSERT_TRUE(sim::runtime::SetCurrCtxTls(0));
    uint32_t numDev = 3;
    EXPECT_EQ(drvGetDevNum(&numDev), DRV_ERROR_NOT_SUPPORT);
    EXPECT_EQ(numDev, 3U);
}

// ---- C1 HD 连接类型上报 ----
TEST_F(AscendHalProxyStubTest, HdConnectType_DefaultPcie)
{
    ::unsetenv("HCCL_VM_HD_CONNECT_TYPE");
    int64_t v = -1;
    EXPECT_EQ(halGetDeviceInfo(0, MODULE_TYPE_SYSTEM, INFO_TYPE_HD_CONNECT_TYPE, &v), DRV_ERROR_NONE);
    EXPECT_EQ(v, 0);
}

TEST_F(AscendHalProxyStubTest, HdConnectType_Ub)
{
    ::setenv("HCCL_VM_HD_CONNECT_TYPE", "ub", 1);
    int64_t v = -1;
    EXPECT_EQ(halGetDeviceInfo(0, MODULE_TYPE_SYSTEM, INFO_TYPE_HD_CONNECT_TYPE, &v), DRV_ERROR_NONE);
    EXPECT_EQ(v, 2);
    ::unsetenv("HCCL_VM_HD_CONNECT_TYPE");
}

TEST_F(AscendHalProxyStubTest, HdConnectType_InvalidFallsBackPcie)
{
    ::setenv("HCCL_VM_HD_CONNECT_TYPE", "bogus", 1);
    EXPECT_EQ(sim::GetHdConnectType(), 0);
    ::unsetenv("HCCL_VM_HD_CONNECT_TYPE");
}

// ---- C2/C3 UB host→device 注册（无 device 进程：IsAlive=false，accessVA 走 AllocVirMem 兜底） ----
class HalUbShmemTest : public testing::Test {
protected:
    void SetUp() override
    {
        ASSERT_TRUE(runnerdb_test::ResetTestSession(kUbDbPath, kUbDbPath));
        ASSERT_TRUE(sim::SimResourceRoot::GetInstance().Init());
        // 身份上下文与 aclrt_memory_stub_test 同口径：Device + Runner TLS + Context
        sim::runtime::Device device{};
        device.server_id = 1;
        device.logic_id = 0;
        device.physical_id = 0;
        deviceId_ = runnerdb_test::InsertRecord<sim::runtime::Device>(device);
        ASSERT_NE(deviceId_, 0U);
        g_cur_server_key = 1;
        sim::runtime::Runner runner{};
        ASSERT_TRUE(sim::runtime::GetCurrRunnerTls(1, runner));
        sim::runtime::Context context{};
        context.device_id = deviceId_;
        context.is_default = 1;
        context.ref_cnt = 1;
        const uint64_t ctxId = runnerdb_test::InsertRecord<sim::runtime::Context>(context);
        ASSERT_NE(ctxId, 0U);
        ASSERT_TRUE(sim::runtime::SetCurrCtxTls(ctxId));
        sim::runtime::g_cur_device_key = deviceId_;
    }
    void TearDown() override
    {
        g_cur_server_key = 0;
        sim::runtime::g_cur_device_key = 0;
        runnerdb_test::CleanUpDatabases(kUbDbPath, kUbDbPath);
    }

    // 复刻 hcomm UB 分支：malloc(size+4K) + std::align(4K, 0, ...)
    static void* AllocAligned(uint64_t size, void** originOut)
    {
        void* origin = malloc(size + 4096);
        if (origin == nullptr) {
            return nullptr;
        }
        void* va = origin;
        size_t space = size + 4096;
        va = std::align(static_cast<size_t>(4096), static_cast<size_t>(0), va, space);
        *originOut = origin;
        return va;
    }

    uint64_t deviceId_ = 0;
};

// 非 4K 对齐：明确拒绝，不得静默 overlay
TEST_F(HalUbShmemTest, UbRegister_UnalignedRejected)
{
    void* p = malloc(8192 + 4096);
    ASSERT_NE(p, nullptr);
    void* access = nullptr;
    EXPECT_EQ(
        halHostRegister(static_cast<char*>(p) + 1, 4096, HOST_MEM_MAP_DEV_PCIE_TH, 0, &access),
        DRV_ERROR_INVALID_VALUE);
    free(p);
}

// 注册成功：overlay 真共享（host 写 va_ → 独立 ShmOpen 读回一致）+ 表登记
TEST_F(HalUbShmemTest, UbRegister_OverlayCoherentAndRegistered)
{
    constexpr uint64_t kSize = 8192;
    void* origin = nullptr;
    void* va = AllocAligned(kSize, &origin);
    ASSERT_NE(va, nullptr);
    void* access = nullptr;
    ASSERT_EQ(halHostRegister(va, kSize, HOST_MEM_MAP_DEV_PCIE_TH, 0, &access), DRV_ERROR_NONE);
    ASSERT_NE(access, nullptr);

    // host 写 va_，经独立 shm 映射读回一致 → 证明 va_ 已 shm backing
    static_cast<uint8_t*>(va)[0] = 0xAB;
    // UB 不入 PhyMemBlock：扫资源根目录取 backing shm 名
    std::string shmName;
    for (const auto& ent : std::filesystem::directory_iterator(sim::SimResourceRoot::GetInstance().GetRoot())) {
        const std::string fn = ent.path().filename().string();
        if (fn.rfind("HcclSimUb_", 0) == 0) {
            shmName = fn;
            break;
        }
    }
    ASSERT_FALSE(shmName.empty());
    size_t shmSize = 0;
    void* peer = ShmOpen(shmName.c_str(), &shmSize);
    ASSERT_NE(peer, nullptr);
    EXPECT_EQ(static_cast<uint8_t*>(peer)[0], 0xAB);
    ShmClose(peer);

    // UB 为 host 共享 ring 队列内存，不入 VirtualMemBlock（设备虚拟内存表）
    auto virRes = sim::runtime::Db::GetOneByPred<sim::runtime::VirtualMemBlock>(HcclSim::Storage::Eq(
        &sim::runtime::VirtualMemBlock::start_ptr, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(va))));
    EXPECT_FALSE(virRes.ok());

    // 表：host/dev 双向区间命中同一 idx
    uint32_t idxHost = 0;
    uint32_t idxDev = 0;
    EXPECT_TRUE(TryResolveHostShmIdx(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(va)), idxHost));
    EXPECT_TRUE(TryResolveHostShmIdx(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(access)), idxDev));
    EXPECT_EQ(idxHost, idxDev);

    EXPECT_EQ(halHostUnregister(va, 0), DRV_ERROR_NONE);
    free(origin);
}

// 同 host 区间重复注册：拒绝（防二次 overlay）
TEST_F(HalUbShmemTest, UbRegister_DuplicateHostRangeRejected)
{
    constexpr uint64_t kSize = 8192;
    void* origin = nullptr;
    void* va = AllocAligned(kSize, &origin);
    ASSERT_NE(va, nullptr);
    void* access = nullptr;
    ASSERT_EQ(halHostRegister(va, kSize, HOST_MEM_MAP_DEV_PCIE_TH, 0, &access), DRV_ERROR_NONE);
    void* access2 = nullptr;
    EXPECT_EQ(halHostRegister(va, kSize, HOST_MEM_MAP_DEV_PCIE_TH, 0, &access2), DRV_ERROR_INVALID_VALUE);
    EXPECT_EQ(halHostUnregister(va, 0), DRV_ERROR_NONE);
    free(origin);
}

// C3：hcomm UB 全时序 malloc→align→register→unregister(传 host va_)→free 安全
TEST_F(HalUbShmemTest, UbUnregister_ByHostVaRestoresAndFrees)
{
    constexpr uint64_t kSize = 8192;
    void* origin = nullptr;
    void* va = AllocAligned(kSize, &origin);
    ASSERT_NE(va, nullptr);
    void* access = nullptr;
    ASSERT_EQ(halHostRegister(va, kSize, HOST_MEM_MAP_DEV_PCIE_TH, 0, &access), DRV_ERROR_NONE);

    // unregister 传 host va_（hcomm UB 口径，非设备 VA）
    EXPECT_EQ(halHostUnregister(va, 0), DRV_ERROR_NONE);

    // 表已清：双向 miss
    uint32_t idx = 0;
    EXPECT_FALSE(TryResolveHostShmIdx(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(va)), idx));
    EXPECT_FALSE(TryResolveHostShmIdx(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(access)), idx));

    // backing shm 已按名 unlink（UB 不入 VMB/PhyMemBlock，生命周期由 MemoryManager 承载）
    bool shmGone = true;
    for (const auto& ent : std::filesystem::directory_iterator(sim::SimResourceRoot::GetInstance().GetRoot())) {
        if (ent.path().filename().string().rfind("HcclSimUb_", 0) == 0) {
            shmGone = false;
            break;
        }
    }
    EXPECT_TRUE(shmGone);

    // 恢复私有页后 payload 可写；free 安全（glibc tcache 写落普通堆页，不段错误）
    memset(va, 0x5A, kSize);
    EXPECT_EQ(static_cast<uint8_t*>(va)[0], 0x5A);
    free(origin);

    // 幂等：再注销不崩溃、返回成功
    EXPECT_EQ(halHostUnregister(va, 0), DRV_ERROR_NONE);
}
