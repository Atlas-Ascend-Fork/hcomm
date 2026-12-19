/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <new>
#include <thread>

#include "gtest/gtest.h"

#include "aicpu/device/dev_ep_mem_table.h"

namespace {

LocUbBufLite MakeEntry(uint64_t addr, uint64_t size, uint32_t tokenId, uint32_t tokenValue)
{
    return LocUbBufLite{addr, size, tokenId, tokenValue};
}

} // namespace

TEST(DevEpMemTableTest, Ut_Update_When_NewKey_Expect_InsertedWithRefOne)
{
    Hccl::DevEpMemTable table;
    ASSERT_EQ(table.Update(MakeEntry(0x1000, 0x50, 1, 0x11)), HCCL_SUCCESS);
    EXPECT_EQ(table.abi.entryNum, 1U);

    LocUbBufLite hit{};
    ASSERT_EQ(table.Find(0x1000, 0x50, hit), HCCL_SUCCESS);
    EXPECT_EQ(hit.tokenId, 1U);
    EXPECT_EQ(hit.tokenValue, 0x11U);
}

TEST(DevEpMemTableTest, Ut_Update_When_InvalidEntry_Expect_ParaError)
{
    Hccl::DevEpMemTable table;
    EXPECT_EQ(table.Update(MakeEntry(0, 0x50, 1, 0x11)), HCCL_E_PARA);
    EXPECT_EQ(table.Update(MakeEntry(0x1000, 0, 1, 0x11)), HCCL_E_PARA);
    EXPECT_EQ(table.abi.entryNum, 0U);
}

TEST(DevEpMemTableTest, Ut_Update_When_SameKeyTwice_Expect_RefAggregated)
{
    Hccl::DevEpMemTable table;
    ASSERT_EQ(table.Update(MakeEntry(0x1000, 0x50, 1, 0x11)), HCCL_SUCCESS);
    ASSERT_EQ(table.Update(MakeEntry(0x1000, 0x50, 1, 0x11)), HCCL_SUCCESS);
    // 同 (addr,size) 重复注册聚合为单条目（ref=2），非覆盖
    EXPECT_EQ(table.abi.entryNum, 1U);

    // 第一次注销：ref 2->1，条目保留，查找仍命中
    EXPECT_EQ(table.Remove(0x1000, 0x50), HCCL_SUCCESS);
    EXPECT_EQ(table.abi.entryNum, 1U);
    LocUbBufLite hit{};
    ASSERT_EQ(table.Find(0x1000, 0x50, hit), HCCL_SUCCESS);
    EXPECT_EQ(hit.tokenId, 1U);

    // 第二次注销：ref 1->0，条目删除，表空报 INTERNAL
    EXPECT_EQ(table.Remove(0x1000, 0x50), HCCL_SUCCESS);
    EXPECT_EQ(table.abi.entryNum, 0U);
    EXPECT_EQ(table.Find(0x1000, 0x50, hit), HCCL_E_INTERNAL);

    // 条目已删后再注销：键不存在 NOT_FOUND（幂等注销良性）
    EXPECT_EQ(table.Remove(0x1000, 0x50), HCCL_E_NOT_FOUND);
}

TEST(DevEpMemTableTest, Ut_Find_When_NestedSameBase_Expect_CoexistNoShadow)
{
    Hccl::DevEpMemTable table;
    // 同基址嵌套注册：各占一键共存（原按裸基址单键实现后者覆盖前者）
    ASSERT_EQ(table.Update(MakeEntry(0x1000, 0x50, 1, 0x11)), HCCL_SUCCESS);
    ASSERT_EQ(table.Update(MakeEntry(0x1000, 0x100, 2, 0x22)), HCCL_SUCCESS);
    EXPECT_EQ(table.abi.entryNum, 2U);

    // 仅被大区间包含的查询命中大区间条目
    LocUbBufLite hit{};
    ASSERT_EQ(table.Find(0x10A0, 0x10, hit), HCCL_SUCCESS);
    EXPECT_EQ(hit.tokenId, 2U);

    // 注销小区间后大区间条目不受影响（原基址覆盖实现此查询将落空回退）
    EXPECT_EQ(table.Remove(0x1000, 0x50), HCCL_SUCCESS);
    EXPECT_EQ(table.abi.entryNum, 1U);
    ASSERT_EQ(table.Find(0x10A0, 0x10, hit), HCCL_SUCCESS);
    EXPECT_EQ(hit.tokenId, 2U);
}

TEST(DevEpMemTableTest, Ut_Find_When_NearestBaseNotContaining_Expect_FallbackToFartherEntry)
{
    Hccl::DevEpMemTable table;
    ASSERT_EQ(table.Update(MakeEntry(0x1000, 0x100, 2, 0x22)), HCCL_SUCCESS);
    ASSERT_EQ(table.Update(MakeEntry(0x1080, 0x10, 3, 0x33)), HCCL_SUCCESS);

    LocUbBufLite hit{};
    // 最近低位基址 (0x1080,0x10) 不包含该查询，全量回退命中更远的 (0x1000,0x100)
    ASSERT_EQ(table.Find(0x1090, 0x8, hit), HCCL_SUCCESS);
    EXPECT_EQ(hit.tokenId, 2U);
}

TEST(DevEpMemTableTest, Ut_Find_When_QueryNotContained_Expect_FallbackToFirst)
{
    Hccl::DevEpMemTable table;
    // 先插入基址较大的条目：回退目标为首条（键序最小），与插入顺序无关
    ASSERT_EQ(table.Update(MakeEntry(0x2000, 0x20, 4, 0x44)), HCCL_SUCCESS);
    ASSERT_EQ(table.Update(MakeEntry(0x1000, 0x50, 1, 0x11)), HCCL_SUCCESS);
    ASSERT_EQ(table.Update(MakeEntry(0x1020, 0x10, 3, 0x33)), HCCL_SUCCESS);

    LocUbBufLite hit{};
    // 部分相交（越界尾）：任何条目均不完全包含，回退首条
    EXPECT_EQ(table.Find(0x1030, 0x40, hit), HCCL_SUCCESS);
    EXPECT_EQ(hit.tokenId, 1U);
    // 部分相交（越界头）
    EXPECT_EQ(table.Find(0xF00, 0x200, hit), HCCL_SUCCESS);
    EXPECT_EQ(hit.tokenId, 1U);
    // 完全在表外
    EXPECT_EQ(table.Find(0x4000, 0x10, hit), HCCL_SUCCESS);
    EXPECT_EQ(hit.addr, 0x1000U);
    EXPECT_EQ(hit.tokenId, 1U);
}

TEST(DevEpMemTableTest, Ut_Remove_When_KeyAbsentOrMismatch_Expect_NotFound)
{
    Hccl::DevEpMemTable table;
    LocUbBufLite hit{};
    // 空表：Remove 报 NOT_FOUND，Find 报 INTERNAL
    EXPECT_EQ(table.Remove(0x1000, 0x50), HCCL_E_NOT_FOUND);
    EXPECT_EQ(table.Find(0x1000, 0x50, hit), HCCL_E_INTERNAL);

    ASSERT_EQ(table.Update(MakeEntry(0x1000, 0x50, 1, 0x11)), HCCL_SUCCESS);
    // 同基址不同 size 的键不匹配（(addr,size) 精确键）
    EXPECT_EQ(table.Remove(0x1000, 0x60), HCCL_E_NOT_FOUND);
    EXPECT_EQ(table.abi.entryNum, 1U);
}

TEST(DevEpMemTableTest, Ut_Find_When_EmptyTable_Expect_Internal)
{
    Hccl::DevEpMemTable table;
    LocUbBufLite out{};
    EXPECT_EQ(table.Find(0x1000, 0x50, out), HCCL_E_INTERNAL);
}

TEST(DevEpMemTableTest, Ut_CheckAbi_When_VersionMismatch_Expect_False)
{
    Hccl::DevEpMemTable table;
    EXPECT_TRUE(table.CheckAbi());

    // 哨兵字段为 public ABI 头，可观测篡改：版本不符快速失败
    const uint32_t savedVersion = table.abi.version;
    table.abi.version = savedVersion + 1U;
    EXPECT_FALSE(table.CheckAbi());
    table.abi.version = savedVersion;
    EXPECT_TRUE(table.CheckAbi());
}

// ===================== 快照并发读写与异常回滚 UT（检视整改） =====================
// Update/Remove 已改为拷贝-发布、Find 已改为 atomic_load 快照，
// 以下用例兜底发布代切换并发、ref 聚合跨拷贝与拷贝异常回滚三处新机制。

// Update/Remove 的 try 块内为纯 stdlib 调用（make_shared/map 拷贝/atomic_store），无 mockcpp
// 可打桩符号；依据 C++ [replacement.functions] 以程序级 operator new 替换实现确定性 bad_alloc
// 注入：武装后的首次分配经 exchange 原子自解并抛出，其余时间等价 malloc 转发，对同二进制
// 其他用例零影响。须为全局作用域外部链接（生产 TU 的分配经符号替换路由至此），不得 static。
static std::atomic<bool> g_snapshotBadAllocArmed{false};

void* operator new(std::size_t size)
{
    if (g_snapshotBadAllocArmed.exchange(false)) {
        throw std::bad_alloc();
    }
    if (size == 0) {
        size = 1;
    }
    if (void* ptr = std::malloc(size)) {
        return ptr;
    }
    throw std::bad_alloc();
}

// RAII 守卫：异常断言中途失败也不让武装标志泄漏到后续用例
class BadAllocArmedGuard {
public:
    BadAllocArmedGuard() { g_snapshotBadAllocArmed.store(true); }
    ~BadAllocArmedGuard() { g_snapshotBadAllocArmed.store(false); }
};

// 快照隔离下并发 Find ↔ Update/Remove 为契约内安全场景（对齐 CpuRoce 侧
// ut_host_roce_local_mem_refresh.cc 并发用例）：读者每次只可能看到某个完整发布过的代——
// 稳定条目必命中且 info 不变，变更条目要么命中要么回退首条（半截代不可见）；
// 写者 Update×2+Remove×2 驱动 ref 聚合跨拷贝与删除/重插的代切换
TEST(DevEpMemTableTest, Ut_Find_When_UpdateRemoveConcurrently_Expect_ConsistentSnapshotLookup)
{
    Hccl::DevEpMemTable table;
    const LocUbBufLite stable = MakeEntry(0x1000, 0x100, 1, 0x11);
    const LocUbBufLite changing = MakeEntry(0x3000, 0x100, 2, 0x22);
    // 变更条目由写者循环从 absent 态全周期驱动（insert ref=1 起拍），稳定条目全程在表
    ASSERT_EQ(table.Update(stable), HCCL_SUCCESS);

    std::atomic<bool> failed{false};
    std::thread reader([&] {
        for (size_t i = 0; i < 1000; ++i) {
            LocUbBufLite hit{};
            if (table.Find(stable.addr, stable.size, hit) != HCCL_SUCCESS || hit.tokenId != stable.tokenId
                || hit.tokenValue != stable.tokenValue) {
                failed = true;
            }
            // 变更条目在表则命中，不在表则回退首条（稳定条目）
            if (table.Find(changing.addr, changing.size, hit) != HCCL_SUCCESS
                || (hit.tokenId != changing.tokenId && hit.tokenId != stable.tokenId)) {
                failed = true;
            }
            // 键序最小者恒为稳定条目：表外查询回退首条，不受变更条目增删影响
            if (table.Find(0x5000, 0x10, hit) != HCCL_SUCCESS || hit.tokenId != stable.tokenId) {
                failed = true;
            }
        }
    });
    for (size_t i = 0; i < 1000; ++i) {
        // 稳态节奏：插入 ref=1 -> 聚合至 2 -> 回落 1（条目保留）-> 归零删除；下轮重新插入。
        // 全删后重插条目 ref=1，故每轮恰需两次 Remove 删净（3 拍节奏会使第二次 Remove 落空）
        if (table.Update(changing) != HCCL_SUCCESS || table.Update(changing) != HCCL_SUCCESS
            || table.Remove(changing.addr, changing.size) != HCCL_SUCCESS
            || table.Remove(changing.addr, changing.size) != HCCL_SUCCESS) {
            failed = true;
        }
    }
    reader.join();
    EXPECT_FALSE(failed);

    // 终态：变更条目已删净（查询回退稳定条目），稳定条目不受影响
    LocUbBufLite hit{};
    EXPECT_EQ(table.Find(changing.addr, changing.size, hit), HCCL_SUCCESS);
    EXPECT_EQ(hit.tokenId, stable.tokenId);
    ASSERT_EQ(table.Find(stable.addr, stable.size, hit), HCCL_SUCCESS);
    EXPECT_EQ(hit.tokenId, stable.tokenId);
    EXPECT_EQ(table.abi.entryNum, 1U);
}

// Update 快照拷贝抛 bad_alloc：就地转 HCCL_E_MEMORY，published_ 保持旧代
// （entryNum 不变、旧条目仍可查、新键未插入），且异常后表仍可用
TEST(DevEpMemTableTest, Ut_Update_When_SnapshotCopyThrows_Expect_OldGenerationKept)
{
    Hccl::DevEpMemTable table;
    ASSERT_EQ(table.Update(MakeEntry(0x1000, 0x100, 1, 0x11)), HCCL_SUCCESS);

    {
        BadAllocArmedGuard guard;
        EXPECT_EQ(table.Update(MakeEntry(0x3000, 0x100, 2, 0x22)), HCCL_E_MEMORY);
    }
    EXPECT_EQ(table.abi.entryNum, 1U);

    LocUbBufLite hit{};
    ASSERT_EQ(table.Find(0x1000, 0x100, hit), HCCL_SUCCESS);
    EXPECT_EQ(hit.tokenId, 1U);
    // 新键未插入：查询回退到旧条目
    EXPECT_EQ(table.Find(0x3000, 0x100, hit), HCCL_SUCCESS);
    EXPECT_EQ(hit.tokenId, 1U);

    // 异常后表仍可用：正常 Update 恢复
    EXPECT_EQ(table.Update(MakeEntry(0x3000, 0x100, 2, 0x22)), HCCL_SUCCESS);
    EXPECT_EQ(table.abi.entryNum, 2U);
}

// Remove 快照拷贝抛 bad_alloc：旧代保持且失败路径未改动旧代 ref——
// 解除武装后仍需恰两次 Remove 才删净（若失败时已扣减 ref，一次 Remove 即会删条目）
TEST(DevEpMemTableTest, Ut_Remove_When_SnapshotCopyThrows_Expect_OldGenerationAndRefKept)
{
    Hccl::DevEpMemTable table;
    ASSERT_EQ(table.Update(MakeEntry(0x1000, 0x100, 1, 0x11)), HCCL_SUCCESS);
    ASSERT_EQ(table.Update(MakeEntry(0x1000, 0x100, 1, 0x11)), HCCL_SUCCESS); // ref=2

    {
        BadAllocArmedGuard guard;
        EXPECT_EQ(table.Remove(0x1000, 0x100), HCCL_E_MEMORY);
    }
    EXPECT_EQ(table.abi.entryNum, 1U);
    LocUbBufLite hit{};
    ASSERT_EQ(table.Find(0x1000, 0x100, hit), HCCL_SUCCESS);

    // ref 未被失败路径改动：需两次 Remove 删净
    EXPECT_EQ(table.Remove(0x1000, 0x100), HCCL_SUCCESS);
    EXPECT_EQ(table.abi.entryNum, 1U);
    EXPECT_EQ(table.Remove(0x1000, 0x100), HCCL_SUCCESS);
    EXPECT_EQ(table.abi.entryNum, 0U);
    EXPECT_EQ(table.Find(0x1000, 0x100, hit), HCCL_E_INTERNAL);
}

// ===================== 线程本地缓存语义 UT =====================
// 线程本地缓存在线程内所有表实例之间共用一份，靠与当前表的提示指针比较来决定是否重载。
// 以下用例固定跨表切换、同线程发布后即时可见、其他线程发布后重新加载三处语义。

// 两张表登记相同的地址范围但 tokenId 不同：读到另一张表的快照会直接得到错误的 tokenId
TEST(DevEpMemTableTest, Ut_Find_When_TwoTablesAccessedAlternately_Expect_EachTableReturnsOwnEntry)
{
    Hccl::DevEpMemTable tableA;
    Hccl::DevEpMemTable tableB;
    const LocUbBufLite entryOfA = MakeEntry(0x1000, 0x100, 1, 0x11);
    const LocUbBufLite entryOfB = MakeEntry(0x1000, 0x100, 2, 0x22);
    ASSERT_EQ(tableA.Update(entryOfA), HCCL_SUCCESS);
    ASSERT_EQ(tableB.Update(entryOfB), HCCL_SUCCESS);

    LocUbBufLite hit{};
    // 循环保证两个方向的表切换都发生
    for (size_t i = 0; i < 3; ++i) {
        ASSERT_EQ(tableA.Find(entryOfA.addr, entryOfA.size, hit), HCCL_SUCCESS);
        EXPECT_EQ(hit.tokenId, entryOfA.tokenId);
        EXPECT_EQ(hit.tokenValue, entryOfA.tokenValue);
        ASSERT_EQ(tableB.Find(entryOfB.addr, entryOfB.size, hit), HCCL_SUCCESS);
        EXPECT_EQ(hit.tokenId, entryOfB.tokenId);
        EXPECT_EQ(hit.tokenValue, entryOfB.tokenValue);
    }
}

// 发布新快照后，上一次 Find 留在线程本地缓存里的旧快照不能被再次返回
TEST(DevEpMemTableTest, Ut_Find_When_TablePublishedOnSameThread_Expect_NewSnapshotVisibleImmediately)
{
    Hccl::DevEpMemTable table;
    const LocUbBufLite first = MakeEntry(0x1000, 0x100, 1, 0x11);
    const LocUbBufLite second = MakeEntry(0x3000, 0x100, 2, 0x22);
    LocUbBufLite hit{};

    // 空表先查一次，使线程本地缓存持有空快照
    EXPECT_EQ(table.Find(first.addr, first.size, hit), HCCL_E_INTERNAL);
    ASSERT_EQ(table.Update(first), HCCL_SUCCESS);
    ASSERT_EQ(table.Find(first.addr, first.size, hit), HCCL_SUCCESS);
    EXPECT_EQ(hit.tokenId, first.tokenId);

    // 线程本地缓存此时持有只含 first 的快照：second 命中说明读到的是本次 Update 之后的快照
    ASSERT_EQ(table.Update(second), HCCL_SUCCESS);
    ASSERT_EQ(table.Find(second.addr, second.size, hit), HCCL_SUCCESS);
    EXPECT_EQ(hit.tokenId, second.tokenId);

    // 线程本地缓存此时持有含 second 的快照：second 落空说明读到的是本次 Remove 之后的快照
    EXPECT_EQ(table.Remove(second.addr, second.size), HCCL_SUCCESS);
    ASSERT_EQ(table.Find(second.addr, second.size, hit), HCCL_SUCCESS);
    EXPECT_EQ(hit.tokenId, first.tokenId);

    // 全部注销后表为空
    EXPECT_EQ(table.Remove(first.addr, first.size), HCCL_SUCCESS);
    EXPECT_EQ(table.Find(first.addr, first.size, hit), HCCL_E_INTERNAL);
}

// 读者线程的线程本地缓存靠其他线程发布新快照来失效。既有并发用例的断言对停留在旧代的快照同样成立，
// 这里用握手固定先后顺序：读者线程先读入当前快照，主线程发布之后，读者线程必须查到新快照的结果
TEST(DevEpMemTableTest, Ut_Find_When_OtherThreadPublishes_Expect_ReaderThreadSeesNewSnapshot)
{
    Hccl::DevEpMemTable table;
    const LocUbBufLite first = MakeEntry(0x1000, 0x100, 1, 0x11);
    const LocUbBufLite second = MakeEntry(0x3000, 0x100, 2, 0x22);

    // readerStage 记录读者线程完成到了第几步，mainStage 记录主线程发布了几次
    std::atomic<uint32_t> readerStage{0};
    std::atomic<uint32_t> mainStage{0};
    std::atomic<bool> failed{false};
    // 对方线程没有按预期推进时，等待必须在超时后结束，避免用例一直挂住
    auto waitFor = [](const std::atomic<uint32_t>& stage, uint32_t target) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (stage.load(std::memory_order_acquire) < target) {
            if (std::chrono::steady_clock::now() >= deadline) {
                return false;
            }
            std::this_thread::yield();
        }
        return true;
    };
    // 只记录失败而不中断，保证读者线程一定能运行到结束
    auto check = [&table, &failed](const LocUbBufLite& entry, HcclResult ret, uint32_t tokenId) {
        LocUbBufLite hit{};
        if (table.Find(entry.addr, entry.size, hit) != ret || hit.tokenId != tokenId) {
            failed = true;
        }
    };
    std::thread reader([&first, &second, &readerStage, &mainStage, &failed, &waitFor, &check] {
        // 空表的快照是各表共用的静态空快照，它被缓存后同样要能被其他线程的发布失效
        check(first, HCCL_E_INTERNAL, 0);
        readerStage.store(1, std::memory_order_release);
        if (!waitFor(mainStage, 1)) {
            failed = true;
        }
        // 主线程 Update first 之后 first 命中
        check(first, HCCL_SUCCESS, first.tokenId);
        readerStage.store(2, std::memory_order_release);
        if (!waitFor(mainStage, 2)) {
            failed = true;
        }
        // 主线程 Update second 之后 second 命中
        check(second, HCCL_SUCCESS, second.tokenId);
        readerStage.store(3, std::memory_order_release);
        if (!waitFor(mainStage, 3)) {
            failed = true;
        }
        // 主线程 Remove second 之后 second 查不到，回退到 first
        check(second, HCCL_SUCCESS, first.tokenId);
    });
    // 主线程在读者线程读过当前快照之后才发布，先后顺序由握手保证
    bool mainTimedOut = false;
    if (!waitFor(readerStage, 1)) {
        mainTimedOut = true;
    }
    EXPECT_EQ(table.Update(first), HCCL_SUCCESS);
    mainStage.store(1, std::memory_order_release);
    if (!waitFor(readerStage, 2)) {
        mainTimedOut = true;
    }
    EXPECT_EQ(table.Update(second), HCCL_SUCCESS);
    mainStage.store(2, std::memory_order_release);
    if (!waitFor(readerStage, 3)) {
        mainTimedOut = true;
    }
    EXPECT_EQ(table.Remove(second.addr, second.size), HCCL_SUCCESS);
    mainStage.store(3, std::memory_order_release);
    reader.join();

    EXPECT_FALSE(mainTimedOut);
    EXPECT_FALSE(failed);
    EXPECT_EQ(table.abi.entryNum, 1U);
}
