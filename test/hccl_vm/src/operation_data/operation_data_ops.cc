/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// 实现分区与 operation_data_ops.h 保持相同顺序：已有业务接口 → Op Detail/Memory →
// Sync Record → CCU/Jetty → Dynamic Task → Lifecycle/Maintenance。DDL 与 codec 在头文件。
#include "operation_data/operation_data_ops.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <optional>
#include <string>
#include <tuple>
#include <string_view>
#include <unistd.h>
#include <utility>
#include <vector>

#include "sim_common_macro.h"
#include "sim_common_defs.h"
#include "sim_log.h"
#include "sim_capacity_limits.h"
#include "runtime_state/db_sim_runner_common.h"
#include "runtime_state/db_sim_runner_ops.h"
#include "runtime_state/db_sim_communicator.h"
#include "runtime_state/sim_models.h"
#include "storage/storage_runtime.h"
#include "storage/table_access.h"
#include "storage_composition/storage_composition.h"

namespace sim::operation {
uint32_t g_syncIterCounter = 0;
namespace {
    // 每 deviceKey 一份“进程当前 OpDetail 序号”槽位（见头文件 doc）：
    // - examples 单进程多线程：每 rank 线程独立槽位；
    // - hccl_test 多进程：同 rank 的主线程与工作线程共享同一槽位。
    // std::map 节点引用稳定，跨线程插入新槽位不会使已返回的引用失效。
    struct OpDetailIdSlots {
        std::mutex lock;
        std::map<uint64_t, uint32_t> slots;
    };

    /**
     * @brief 取 OpDetail 序号槽位表（函数内静态，避免静态初始化顺序问题）。
     * @return 槽位表单例引用。
     */
    OpDetailIdSlots& GetOpDetailIdSlots()
    {
        static OpDetailIdSlots store;
        return store;
    }
} // namespace

/**
 * @brief 取当前 deviceKey 的 OpDetail 序号槽位（每 deviceKey 一份，跨线程共享）。
 * @return 槽位引用（初始 0，注册表生命周期内稳定）。
 */
uint32_t& CurrOpDetailId()
{
    const uint64_t deviceKey = sim::runtime::g_cur_device_key;
    if (deviceKey != 0) {
        // 已登记 deviceKey 的线程：TLS 缓存槽位指针（std::map 节点引用稳定）
        static thread_local uint64_t cachedKey = 0;
        static thread_local uint32_t* cachedSlot = nullptr;
        if (cachedSlot != nullptr && cachedKey == deviceKey) {
            return *cachedSlot;
        }
        OpDetailIdSlots& store = GetOpDetailIdSlots();
        std::lock_guard<std::mutex> lock(store.lock);
        uint32_t& slot = store.slots[deviceKey];
        cachedKey = deviceKey;
        cachedSlot = &slot;
        return slot;
    }

    // 未登记 deviceKey 的线程（部分 hcomm 内部线程）：每次现算、不做 TLS 缓存，
    // 避免“首个非零槽位建立前”把回退结果固化成 0。全进程仅一个非零槽位时复用之，
    // 保持历史“进程级全局”可见性；多 rank 并存时无法判定归属，落到 key=0 空槽。
    OpDetailIdSlots& store = GetOpDetailIdSlots();
    std::lock_guard<std::mutex> lock(store.lock);
    uint64_t onlyNonZeroKey = 0;
    size_t nonZeroCount = 0;
    for (const auto& item : store.slots) {
        if (item.first != 0) {
            onlyNonZeroKey = item.first;
            ++nonZeroCount;
        }
    }
    if (nonZeroCount == 1) {
        return store.slots[onlyNonZeroKey];
    }
    return store.slots[0];
}
namespace {
    // 通用"每 deviceKey 一份"原子槽位表：同 rank 多线程共享、异 rank 隔离（与 CurrOpDetailId
    // 语义一致）。deviceKey=0（未登记线程）落到独立空槽；std::map 节点引用稳定。
    struct AtomicSlotStore {
        std::mutex lock;
        std::map<uint64_t, std::atomic<uint32_t>> slots;
    };

    /**
     * @brief 取当前 deviceKey 的原子槽位（每 deviceKey 一份，注册表生命周期内稳定）。
     * @param store 目标槽位表（每类状态各持一份，互不串扰）。
     * @return 原子槽位引用（初始 0）。
     */
    std::atomic<uint32_t>& AtomicSlotByDeviceKey(AtomicSlotStore& store)
    {
        const uint64_t deviceKey = sim::runtime::g_cur_device_key;
        std::lock_guard<std::mutex> lock(store.lock);
        return store.slots[deviceKey];
    }
} // namespace

// P1 槽位化：三个原本"进程级最后写入获胜"的标量改为每 deviceKey 一份。
// - examples 单进程多 rank：各 rank 独占槽位 → opIter/identity 对齐（checker 修复点）；
// - hccl_test 多进程：deviceKey 各自唯一，等效原进程级语义，行为不变。
namespace {
    AtomicSlotStore g_currOpMemIdSlots; // 最近 OpMem 序号槽位（本文件读写）
    AtomicSlotStore g_curOpIterSlots;   // 当前 op 迭代槽位（CCU 交换表身份）
} // namespace

// opIter 按 (commName, commHash, deviceKey) 三维自增（P1 槽位化）：
// - examples 单进程多 rank：各 rank 独占序列 → 同一 opIter 聚合满 8 rank（checker 修复点）；
// - hccl_test 多进程：deviceKey 各自唯一，等效原 (commName,commHash) 每进程一份，语义不变。
// 维度 (commName,commHash) 保留，保证同一 rank 内多个通信域的算子序列互不干扰。
std::mutex g_opIterCounterMutex{};
std::map<std::tuple<std::string, uint64_t, uint64_t>, std::atomic<uint32_t>> g_opIterCounters{};

/**
 * @brief 当前 rank 的"最近 OpMem 序号"槽位（每 deviceKey 一份）。
 * @return 原子槽位引用，可读写；外部头文件不再导出裸变量。
 */
std::atomic<uint32_t>& CurrOpMemIdRef() { return AtomicSlotByDeviceKey(g_currOpMemIdSlots); }

/**
 * @brief 当前 rank 的"当前 op 迭代"槽位（每 deviceKey 一份）。
 * @return 原子槽位引用，可读写。
 */
std::atomic<uint32_t>& CurrOpIterRef() { return AtomicSlotByDeviceKey(g_curOpIterSlots); }

namespace {
    using HcclSim::Storage::Compare;
    using HcclSim::Storage::DbResult;
    using HcclSim::Storage::PrimaryKey;
    using HcclSim::Storage::StorageRuntime;
    using HcclSim::Storage::TableScope;

    /// 生命周期/维护入口专用的 ready 会话 ensure（等价迁移前 OpDbOps 单例的首次建连时机）。
    /// 普通 CRUD 不调用本函数：Storage 原子 API 已统一经 ProcessStorageContext::
    /// AcquireReady() 惰性建立会话（唯一 simulator bootstrap 已注册为进程级来源）。
    /// 装配委托唯一 simulator bootstrap（后端注册/目录登记/默认路由），本文件不拼
    /// 具体 manager/engine；普通 Insert/Select/Update 只走 Storage 原子 API。
    bool EnsureStorageSession()
    {
        auto ensured = sim::EnsureSimulatorStorageSession();
        if (!ensured.ok()) {
            HCCL_VM_ERROR(
                "[OpDbOps] open storage session failed: {} ({})", ensured.diagnostic, static_cast<int>(ensured.code));
            return false;
        }
        return true;
    }

    /// 会话失败时统一转迁移前 int 返回码并输出关键错误日志。
    int FailWith(const char* operation, const std::string& diagnostic)
    {
        HCCL_VM_ERROR("[OpDbOps] {} failed: {}", operation, diagnostic);
        return -1;
    }

    /// 各流独立的 sync 迭代计数（进程内状态，不落库；迁移前 g_syncStreamIterMap 语义）。
    std::map<uint64_t, std::atomic<uint64_t>> g_syncStreamIterMap{};

    /// 业务显式事务的 CONFLICT 重建重试上限（对齐 B2 即时路径的有界重试惯例）。
    /// Redis 后端的 Commit 契约：WATCH 冲突（EXEC nil）返回 DbCode::CONFLICT 且
    /// 引擎不内部重试（provisional ID 已对调用方可见），由调用方重建整个事务
    /// 重试；SQLite 后端无此并发冲突码，迁移前语义不感知。
    constexpr int kTxConflictRetryLimit = 8;

    /// 分配下一个 opIter 并记录"当前 op"迭代（CCU 交换表 op 隔离身份）。
    /// P1 槽位化：计数器按 (commName, commHash, deviceKey) 三维隔离——
    /// 同一 rank 内多通信域仍各有序列，异 rank 间互不发号（修复 examples 单进程
    /// 8 线程串号）；hccl_test 多进程每 rank 独立进程，等效原进程级语义不变。
    /// 失败时返回 false 且不改动 opIter。
    bool AssignOpIter(uint64_t commId, uint32_t& opIter)
    {
        std::string commName;
        uint64_t commHash = 0;
        if (!sim::runtime::GetCommunicatorIdentity(commId, commName, commHash)) {
            HCCL_VM_ERROR("Failed to resolve communicator identity before assigning opIter, commId={}", commId);
            return false;
        }
        const uint64_t deviceKey = sim::runtime::g_cur_device_key;
        {
            std::lock_guard<std::mutex> lock(g_opIterCounterMutex);
            auto iter = g_opIterCounters.try_emplace(std::make_tuple(commName, commHash, deviceKey), 0u).first;
            opIter = iter->second.fetch_add(1, std::memory_order_relaxed);
        }
        // 记录"当前 op"：本 op 的 CCU launch 随后会在同 rank 发生，交换表据此打 op 身份。
        CurrOpIterRef().store(opIter, std::memory_order_relaxed);
        return true;
    }
} // namespace

// ==== Stream Sync 迭代分区（纯进程内状态，不落库） ====

void AddSyncStreamIter(uint64_t streamId) { g_syncStreamIterMap.try_emplace(streamId, 0u); }

void RemoveSyncStreamIter(uint64_t streamId) { g_syncStreamIterMap.erase(streamId); }

bool NextStreamSyncIdx(uint64_t streamId, uint64_t& syncIdx)
{
    auto it = g_syncStreamIterMap.find(streamId);
    if (it == g_syncStreamIterMap.end()) {
        return false;
    }
    syncIdx = it->second.fetch_add(1);
    return true;
}

// ==== Op Detail / Memory 分区 ====

// 当前 rank 的"最近 op 迭代"（= 最近一次 InsertOpDetail 分配的 opIter；槽位化后每 rank 独立）。
uint32_t GetCurOpIter() { return CurrOpIterRef().load(std::memory_order_relaxed); }

// ==== 嵌套算子上下文 save/restore（栈式进出）====
// CurrOpDetailId/opIter/opMem 都是“每 deviceKey 单槽、后写覆盖”，隐含算子顺序执行假设。
// 嵌套调用（算子内部再入算子，如 alltoallv 执行期的 warmup alltoallv）会覆盖且不还原，
// 使外层算子后续任务错误归属。这里提供压栈/弹栈原语，由算子桩 ScopedOpContext 使用。

OpContextSnapshot SaveOpContext()
{
    OpContextSnapshot snapshot;
    snapshot.opDetailId = CurrOpDetailId();
    snapshot.opIter = CurrOpIterRef().load(std::memory_order_relaxed);
    snapshot.opMemId = CurrOpMemIdRef().load(std::memory_order_relaxed);
    return snapshot;
}

void RestoreOpContext(const OpContextSnapshot& snapshot)
{
    CurrOpDetailId() = snapshot.opDetailId;
    CurrOpIterRef().store(snapshot.opIter, std::memory_order_relaxed);
    CurrOpMemIdRef().store(snapshot.opMemId, std::memory_order_relaxed);
}

// 进程内单调递增的“完成(出栈)序号”发号器（0 保留为“未打标”，故从 1 起）。
// 每 rank 独立进程各自计数；collective 锁步保证同一算子在各 rank 得到相同 endSeq。
int AssignOpEndSeq(uint32_t opDetailId)
{
    if (opDetailId == 0) {
        return 0;
    }
    static std::atomic<uint32_t> endSeqCounter{0};
    const uint32_t endSeq = endSeqCounter.fetch_add(1, std::memory_order_relaxed) + 1;
    auto updated = HcclSim::Storage::Update<OpDetailTab>(
        HcclSim::Storage::Eq(&OpDetailTab::id, opDetailId), HcclSim::Storage::Set(&OpDetailTab::endSeq, endSeq));
    if (!updated.ok()) {
        HCCL_VM_ERROR("Failed to update opDetail endSeq, id={}, endSeq={}", opDetailId, endSeq);
        return -1;
    }
    return 0;
}

int InsertOpDetail(OpDetailTab& rec)
{
    if (!AssignOpIter(rec.commId, rec.opIter)) {
        return -1;
    }
    rec.syncIter = g_syncIterCounter;

    rec.id = 0;
    auto inserted = HcclSim::Storage::Insert<OpDetailTab>(rec);
    if (!inserted.ok()) {
        return FailWith("insert opDetails", inserted.diagnostic);
    }
    CurrOpDetailId() = rec.id;
    return 0;
}

// 写入一次算子的内存信息（绑定到本 rank 当前 OpDetail），成功后更新 OpMem 槽位。
// @param rec 待写入的 opMemInfo 记录（id 字段由引擎重新分配）。
// @return 0 成功；非 0 失败（诊断信息已由 FailWith 打出）。
int InsertOpMem(OpMemInfoTab& rec)
{
    rec.opDetailId = CurrOpDetailId();

    rec.id = 0;
    auto inserted = HcclSim::Storage::Insert<OpMemInfoTab>(rec);
    if (!inserted.ok()) {
        return FailWith("insert opMemInfo", inserted.diagnostic);
    }
    CurrOpMemIdRef().store(rec.id, std::memory_order_relaxed);
    return 0;
}

int ActivateCapturedOps(const std::vector<uint32_t>& opDetailIds)
{
    if (opDetailIds.empty()) {
        return 0;
    }
    using namespace HcclSim::Storage;
    auto updated = Update<OpDetailTab>(
        And(In(&OpDetailTab::id, opDetailIds), Eq(&OpDetailTab::captureOnly, 1U)), Set(&OpDetailTab::captureOnly, 0U));
    if (!updated.ok() || updated.affectedRows != opDetailIds.size()) {
        HCCL_VM_ERROR(
            "Failed to activate captured operators, expected={}, updated={}", opDetailIds.size(), updated.affectedRows);
        return -1;
    }
    return 0;
}

// 同一事务内原子写入 OpDetail 与 OpMem（多表流程；CONFLICT 时按引擎契约整个事务重建重试）。
// @param detail 待写入的 opDetail 记录；@param mem 待写入的 opMemInfo 记录。
// @return 0 成功；非 0 失败（重试耗尽或底层错误）。
int InsertOpDetailAndMem(OpDetailTab& detail, OpMemInfoTab& mem)
{
    // 迁移前语义：OpDetail 与 OpMem 在同一事务内原子提交。
    if (!AssignOpIter(detail.commId, detail.opIter)) {
        return -1;
    }
    detail.syncIter = g_syncIterCounter;

    // CONFLICT（如 Redis 后端多 rank 并发写同表触发 WATCH 冲突）时按引擎
    // 契约重建整个事务重试：失败事务零提交，detail.id/mem.id 在循环内重新
    // 清零由引擎重新分配，opIter 为内存计数器不受失败影响。
    for (int attempt = 0; attempt < kTxConflictRetryLimit; ++attempt) {
        auto transaction = HcclSim::Storage::BeginTransaction();
        if (!transaction.ok()) {
            return FailWith("insert opDetails with opMemInfo", transaction.diagnostic);
        }
        auto detailTable = HcclSim::Storage::AcquireTable<OpDetailTab>();
        if (!detailTable.ok()) {
            (void)transaction->Rollback();
            return FailWith("insert opDetails with opMemInfo", detailTable.diagnostic);
        }
        auto memTable = HcclSim::Storage::AcquireTable<OpMemInfoTab>();
        if (!memTable.ok()) {
            (void)transaction->Rollback();
            return FailWith("insert opDetails with opMemInfo", memTable.diagnostic);
        }
        detail.id = 0;
        auto stagedDetail = detailTable->Insert(detail, *transaction);
        if (!stagedDetail.ok()) {
            (void)transaction->Rollback();
            return FailWith("insert opDetails with opMemInfo", stagedDetail.diagnostic);
        }
        mem.opDetailId = detail.id;
        mem.id = 0;
        auto stagedMem = memTable->Insert(mem, *transaction);
        if (!stagedMem.ok()) {
            (void)transaction->Rollback();
            return FailWith("insert opDetails with opMemInfo", stagedMem.diagnostic);
        }
        auto committed = transaction->Commit();
        if (committed.ok()) {
            CurrOpDetailId() = detail.id;
            CurrOpMemIdRef().store(mem.id, std::memory_order_relaxed);
            return 0;
        }
        if (committed.code != HcclSim::Storage::DbCode::CONFLICT) {
            return FailWith("insert opDetails with opMemInfo", committed.diagnostic);
        }
    }
    return FailWith("insert opDetails with opMemInfo", "transaction conflict retries exhausted");
}

// 注册本 rank 本轮算子的 output 信息（汇合表写入端）。
// 同一 (commHash, opIter, rankId) 先删后插，因此重复下发同一轮不会堆积旧行。
int RegisterAivUrmaOutput(AivUrmaOutputTab& rec)
{
    const auto key = HcclSim::Storage::And(
        HcclSim::Storage::Eq(&AivUrmaOutputTab::commHash, rec.commHash),
        HcclSim::Storage::Eq(&AivUrmaOutputTab::opIter, rec.opIter),
        HcclSim::Storage::Eq(&AivUrmaOutputTab::subCommRankLevel, rec.subCommRankLevel),
        HcclSim::Storage::Eq(&AivUrmaOutputTab::rankId, rec.rankId));
    auto existing = HcclSim::Storage::Select<AivUrmaOutputTab>(key);
    if (!existing.ok()) {
        HCCL_VM_ERROR("query AIV URMA output registration failed, opIter={}, rank={}", rec.opIter, rec.rankId);
        return -1;
    }
    if (!existing.value->empty()) {
        auto removed = HcclSim::Storage::Delete<AivUrmaOutputTab>(key);
        if (!removed.ok()) {
            HCCL_VM_ERROR("replace AIV URMA output registration failed, opIter={}, rank={}", rec.opIter, rec.rankId);
            return -1;
        }
    }
    rec.id = 0;
    auto inserted = HcclSim::Storage::Insert<AivUrmaOutputTab>(rec);
    if (!inserted.ok()) {
        HCCL_VM_ERROR(
            "insert AIV URMA output registration failed, opIter={}, rank={}, reason={}", rec.opIter, rec.rankId,
            inserted.diagnostic);
        return -1;
    }
    return 0;
}

int QueryAivUrmaOutputs(
    uint64_t commHash, uint32_t opIter, uint32_t subCommRankLevel, std::vector<AivUrmaOutputTab>& out)
{
    // 按级过滤：同一轮算子的各级视图不同，跨级的行不能混用。
    auto result = HcclSim::Storage::Select<AivUrmaOutputTab>(
        HcclSim::Storage::And(
            HcclSim::Storage::Eq(&AivUrmaOutputTab::commHash, commHash),
            HcclSim::Storage::Eq(&AivUrmaOutputTab::opIter, opIter),
            HcclSim::Storage::Eq(&AivUrmaOutputTab::subCommRankLevel, subCommRankLevel)),
        HcclSim::Storage::OrderBy(&AivUrmaOutputTab::rankId, HcclSim::Storage::SortDirection::ASC));
    if (!result.ok()) {
        HCCL_VM_ERROR("query AIV URMA outputs failed, opIter={}, level={}", opIter, subCommRankLevel);
        return -1;
    }
    out = *result.value;
    return 0;
}

// 更新本 rank 当前 OpMem出血的 ccl 缓冲区地址与大小（按 OpMem 槽位键）。
// @param cclAddr 目标 ccl 地址；@param cclSize 目标 ccl 尺寸。
// @return 0 成功；非 0 失败。
int UpdateOpMemCclBuffer(uint64_t cclAddr, uint64_t cclSize)
{
    auto updated = HcclSim::Storage::Update<OpMemInfoTab>(
        HcclSim::Storage::Eq(&OpMemInfoTab::id, CurrOpMemIdRef().load(std::memory_order_relaxed)),
        HcclSim::Storage::Set(&OpMemInfoTab::cclAddr, cclAddr), HcclSim::Storage::Set(&OpMemInfoTab::cclSize, cclSize));
    if (!updated.ok()) {
        return FailWith("update opMemInfo ccl buffer", updated.diagnostic);
    }
    return 0;
}

// 更新本 rank 当前 OpMem 槽位的卡死检测计数区间（按 OpMem 槽位键）。
// @param counterAddr 计数槽起始地址（仿真设备虚拟地址）；@param counterSize 计数槽大小；
// @param counterDevAddr 计数槽起始地址（业务侧 device 进程映射址，CCU 指令立即数用它）。
// @return 0 成功；非 0 失败。
int UpdateOpMemCounterBuffer(uint64_t counterAddr, uint64_t counterSize, uint64_t counterDevAddr)
{
    auto updated = HcclSim::Storage::Update<OpMemInfoTab>(
        HcclSim::Storage::Eq(&OpMemInfoTab::id, CurrOpMemIdRef().load(std::memory_order_relaxed)),
        HcclSim::Storage::Set(&OpMemInfoTab::counterAddr, counterAddr),
        HcclSim::Storage::Set(&OpMemInfoTab::counterSize, counterSize),
        HcclSim::Storage::Set(&OpMemInfoTab::counterDevAddr, counterDevAddr));
    if (!updated.ok()) {
        return FailWith("update opMemInfo counter buffer", updated.diagnostic);
    }
    return 0;
}

int QueryCurrentOpMemInfoByRank(uint32_t rankId, OpMemInfoTab& out)
{
    // 数据库原子操作三步分解，等价迁移前 JOIN 语义：
    // 1. 按主键取当前 OpDetail，定位其 syncIter；
    // 2. 取同一 syncIter 下目标 rank 的最新 OpDetail（id 降序取首条）；
    // 3. 取该目标 detail 的 OpMemInfo（目标 detail id，而非当前 detail id）。
    // 同一流程两次查询同一张 detail 表：只获取一次句柄并复用。
    // detail 两查均为标量消费（首查 syncIter，次查 id），Fields 投影剥离
    // opDetail/opExtInfo 大 BLOB（1024p 单行 extInfo ≈ 8MiB，点查拖全行是
    // 纯无效传输）；投影覆盖谓词与排序字段，语义与全行读取一致。
    auto detailTable = HcclSim::Storage::AcquireTable<OpDetailTab>();
    if (!detailTable.ok()) {
        HCCL_VM_ERROR("query failed, currentOpDetailId={}, rankId={}", CurrOpDetailId(), rankId);
        return -1;
    }
    const auto currentDetail = detailTable->Select(
        HcclSim::Storage::Eq(&OpDetailTab::id, CurrOpDetailId()), HcclSim::Storage::Limit(1),
        HcclSim::Storage::Fields(&OpDetailTab::id, &OpDetailTab::syncIter));
    if (!currentDetail.ok() || currentDetail.value->empty()) {
        HCCL_VM_ERROR("query failed, currentOpDetailId={}, rankId={}", CurrOpDetailId(), rankId);
        return -1;
    }
    const auto targetDetail = detailTable->Select(
        HcclSim::Storage::And(
            HcclSim::Storage::Eq(&OpDetailTab::syncIter, currentDetail.value->front().syncIter),
            HcclSim::Storage::Eq(&OpDetailTab::rankId, rankId)),
        HcclSim::Storage::OrderBy(&OpDetailTab::id, HcclSim::Storage::SortDirection::DESC), HcclSim::Storage::Limit(1),
        HcclSim::Storage::Fields(&OpDetailTab::id, &OpDetailTab::syncIter, &OpDetailTab::rankId));
    if (!targetDetail.ok() || targetDetail.value->empty()) {
        HCCL_VM_ERROR("query failed, currentOpDetailId={}, rankId={}", CurrOpDetailId(), rankId);
        return -1;
    }
    const auto mem = HcclSim::Storage::SelectOne<OpMemInfoTab>(
        HcclSim::Storage::Eq(&OpMemInfoTab::opDetailId, targetDetail.value->front().id));
    if (!mem.ok()) {
        HCCL_VM_ERROR("query failed, currentOpDetailId={}, rankId={}", CurrOpDetailId(), rankId);
        return -1;
    }
    out = *mem.value;
    return 0;
}

int QueryCurrentOpMemInfo(uint64_t commId, uint32_t deviceId, OpMemInfoTab& out)
{
    // 迁移前语义：JOIN opDetails d + opMemInfo m ON m.opDetailId = d.id，
    // WHERE d.commId=? AND d.deviceId=? ORDER BY d.id DESC LIMIT 1。
    // 数据库原子操作两步分解等价该 JOIN：
    // 1. 按 commId+deviceId 取最新 OpDetail（id 降序取首条）；
    // 2. 取该 detail 的 OpMemInfo。
    if (commId == 0 || deviceId == 0) {
        HCCL_VM_ERROR("invalid current opMemInfo query, commId={}, deviceId={}", commId, deviceId);
        return -1;
    }

    // 标量消费（id），Fields 投影剥离 opDetail/opExtInfo 大 BLOB；投影覆盖
    // 谓词（commId/deviceId）与排序字段（id），首条语义不变；SelectOne 直接
    // 物化单对象（不经 vector 中转）。整体仍是两步读取（不新增 JOIN），
    // 最新 detail 没有 mem 即失败，不回退较旧 detail。
    auto targetDetail = HcclSim::Storage::SelectOne<OpDetailTab>(
        HcclSim::Storage::And(
            HcclSim::Storage::Eq(&OpDetailTab::commId, commId), HcclSim::Storage::Eq(&OpDetailTab::deviceId, deviceId)),
        HcclSim::Storage::Fields(&OpDetailTab::id, &OpDetailTab::commId, &OpDetailTab::deviceId),
        HcclSim::Storage::OrderBy(&OpDetailTab::id, HcclSim::Storage::SortDirection::DESC));
    if (!targetDetail.ok() || !targetDetail.value.has_value()) {
        HCCL_VM_ERROR("query current opMemInfo failed, commId={}, deviceId={}", commId, deviceId);
        return -1;
    }

    auto mem = HcclSim::Storage::SelectOne<OpMemInfoTab>(
        HcclSim::Storage::Eq(&OpMemInfoTab::opDetailId, targetDetail.value->id));
    if (!mem.ok()) {
        HCCL_VM_ERROR("query current opMemInfo failed, commId={}, deviceId={}", commId, deviceId);
        return -1;
    }
    out = *mem.value;
    return 0;
}

int QueryOpMemInfoByOpDetailId(uint32_t opDetailId, OpMemInfoTab& out)
{
    // 迁移前语义：SELECT ... FROM opMemInfo WHERE opDetailId = ?（首行）。
    auto found = HcclSim::Storage::Select<OpMemInfoTab>(
        HcclSim::Storage::Eq(&OpMemInfoTab::opDetailId, opDetailId),
        HcclSim::Storage::OrderBy(&OpMemInfoTab::id, HcclSim::Storage::SortDirection::ASC), HcclSim::Storage::Limit(1));
    if (!found.ok() || found.value->empty()) {
        HCCL_VM_ERROR("query opMemInfo by opDetailId failed, opDetailId={}", opDetailId);
        return -1;
    }
    out = found.value->front();
    return 0;
}

int QueryAllCounterOpMemInfos(std::vector<OpMemInfoTab>& out)
{
    auto found = HcclSim::Storage::Select<OpMemInfoTab>(
        HcclSim::Storage::And(
            HcclSim::Storage::Gt(&OpMemInfoTab::counterAddr, uint64_t{0}),
            HcclSim::Storage::Gt(&OpMemInfoTab::counterSize, uint64_t{0})),
        HcclSim::Storage::OrderBy(&OpMemInfoTab::id, HcclSim::Storage::SortDirection::ASC));
    if (!found.ok()) {
        HCCL_VM_ERROR("query counter opMemInfos failed");
        return -1;
    }
    out = *found.value;
    return 0;
}

int UpdateOpDetailAlgNameAndExpansionMode(const std::string& algName, uint8_t expansionMode)
{
    // 算法名与展开模式来自同一份 DFX 载荷，合并成一次 UPDATE 回填同一行。
    // 入参合法性（algName 非空、expansionMode 非 RESERVED）由调用方校验.
    auto updated = HcclSim::Storage::Update<OpDetailTab>(
        HcclSim::Storage::Eq(&OpDetailTab::id, CurrOpDetailId()),
        HcclSim::Storage::Set(&OpDetailTab::algorithmName, algName),
        HcclSim::Storage::Set(&OpDetailTab::opExpansionMode, expansionMode));
    if (!updated.ok()) {
        HCCL_VM_ERROR(
            "Failed to update opDetail algName={}, expansionMode={}, id={}", algName, expansionMode, CurrOpDetailId());
        return -1;
    }
    return 0;
}

int UpdateOpDetailMainStream(uint32_t opDetailId, uint64_t streamId)
{
    // 迁移前语义：UPDATE opDetails SET streamId = ? WHERE id = ?。
    auto updated = HcclSim::Storage::Update<OpDetailTab>(
        HcclSim::Storage::Eq(&OpDetailTab::id, opDetailId), HcclSim::Storage::Set(&OpDetailTab::streamId, streamId));
    if (!updated.ok()) {
        HCCL_VM_ERROR("Failed to update opDetail main stream, id={}, streamId={}", opDetailId, streamId);
        return -1;
    }
    return 0;
}

int QueryLatestOpExpansionMode()
{
    // 标量查询：只取 opExpansionMode，Fields 投影剥离 opDetail/opExtInfo 大 BLOB；
    // SelectOne 直接物化单对象（不经 vector 中转）。
    auto found = HcclSim::Storage::SelectOne<OpDetailTab>(
        HcclSim::Storage::Eq(&OpDetailTab::id, CurrOpDetailId()),
        HcclSim::Storage::Fields(&OpDetailTab::id, &OpDetailTab::opExpansionMode));
    if (!found.ok() || !found.value.has_value()) {
        HCCL_VM_WARN("Failed to query, id={}", CurrOpDetailId());
        return static_cast<int>(sim::runtime::SimOpExpansionMode::SIM_OP_EXPANSION_MODE_RESERVED);
    }
    return static_cast<int>(found.value->opExpansionMode);
}

int QueryCompositeOpDetailBySyncIter(uint32_t syncIter, std::map<uint32_t, std::vector<CompositeOpDetail>>& detail)
{
    detail.clear();

    // 1. 取本 sync 周期的全部算子明细（迁移前无排序，按查询返回顺序消费）。
    auto details = HcclSim::Storage::Select<OpDetailTab>(HcclSim::Storage::And(
        HcclSim::Storage::Eq(&OpDetailTab::syncIter, syncIter), HcclSim::Storage::Eq(&OpDetailTab::captureOnly, 0U)));
    if (!details.ok()) {
        HCCL_VM_ERROR("Query opDetails failed for syncIter: {}", syncIter);
        return -1;
    }

    auto memTable = HcclSim::Storage::AcquireTable<OpMemInfoTab>();
    if (!memTable.ok()) {
        return FailWith("query composite opDetail", memTable.diagnostic);
    }

    for (auto& detailRow : *details.value) {
        CompositeOpDetail comp = {};
        comp.deviceId = detailRow.deviceId;
        comp.rankId = detailRow.rankId;
        comp.commId = detailRow.commId;
        comp.detail = detailRow;

        const uint32_t opDetailId = detailRow.id;
        const uint32_t pid = detailRow.pid;

        // 2. 取该算子的内存信息（迁移前取查询结果首行）。
        auto mems = memTable->Select(HcclSim::Storage::Eq(&OpMemInfoTab::opDetailId, opDetailId));
        if (!mems.ok()) {
            return FailWith("query composite opDetail", mems.diagnostic);
        }
        if (!mems.value->empty()) {
            comp.memInfo = mems.value->front();
        }

        // 3. 取该算子的任务列表（动态 opTask_P_<pid> 表；迁移前无排序，按查询返回顺序消费）。
        auto taskTable = HcclSim::Storage::AcquireTable<OpTaskTab>(TableScope::Process(pid));
        if (taskTable.ok()) {
            auto tasks = taskTable->Select(HcclSim::Storage::Eq(&OpTaskTab::opDetailId, opDetailId));
            if (tasks.ok()) {
                comp.tasks = std::move(*tasks);
            }
        }

        detail[comp.rankId].push_back(std::move(comp));
    }

    return 0;
}

int QueryNewestOpDeatailIdByPid(uint64_t pid, uint32_t& OpDetailId)
{
    // 标量查询：只取最新 id，Fields 投影剥离 opDetail/opExtInfo 大 BLOB。
    auto rows = HcclSim::Storage::Select<OpDetailTab>(
        HcclSim::Storage::Eq(&OpDetailTab::pid, pid),
        HcclSim::Storage::OrderBy(&OpDetailTab::id, HcclSim::Storage::SortDirection::DESC), HcclSim::Storage::Limit(1),
        HcclSim::Storage::Fields(&OpDetailTab::id, &OpDetailTab::pid));
    if (!rows.ok() || rows.value->empty()) {
        return -1;
    }
    OpDetailId = rows.value->front().id;
    return 0;
}

int QueryOpExecutionIndexEntries(std::vector<OpExecutionIndexEntry>& out)
{
    // 收发配对需要定长 opDetail 头和两端 rank。变长 opExtInfo 仍按算子读取。
    auto rows = HcclSim::Storage::Select<OpDetailTab>(
        HcclSim::Storage::Eq(&OpDetailTab::captureOnly, 0U),
        HcclSim::Storage::OrderBy(&OpDetailTab::id, HcclSim::Storage::SortDirection::ASC),
        HcclSim::Storage::Fields(
            &OpDetailTab::id, &OpDetailTab::deviceId, &OpDetailTab::rankId, &OpDetailTab::commId, &OpDetailTab::opIter,
            &OpDetailTab::rankSize, &OpDetailTab::endSeq, &OpDetailTab::srcRank, &OpDetailTab::dstRank,
            &OpDetailTab::opDetail));
    if (!rows.ok()) {
        HCCL_VM_ERROR("Failed to query operator execution index");
        return -1;
    }

    out.clear();
    out.reserve(rows.value->size());
    for (const auto& rec : *rows.value) {
        OpExecutionIndexEntry entry;
        entry.opDetailId = rec.id;
        entry.deviceId = rec.deviceId;
        entry.rankId = rec.rankId;
        entry.commId = rec.commId;
        entry.opIter = rec.opIter;
        entry.rankSize = rec.rankSize;
        entry.endSeq = rec.endSeq;
        entry.srcRank = rec.srcRank;
        entry.dstRank = rec.dstRank;
        if (rec.opDetail.size() >= sizeof(OpDetails)) {
            OpDetails params{};
            std::memcpy(&params, rec.opDetail.data(), sizeof(params));
            entry.opType = params.opType;
            entry.dataType = params.dataType;
            entry.dataCount = params.opV1.count;
        }
        out.push_back(entry);
    }
    return 0;
}

int QueryOpDetailIdentity(uint32_t opDetailId, uint64_t& commId, uint32_t& rankId, uint32_t& deviceId)
{
    // 迁移前语义：SELECT commId, rankId, deviceId FROM opDetails WHERE id = ?。
    // Fields 投影对齐迁移前列清单，剥离 opDetail/opExtInfo 大 BLOB；SelectOne
    // 直接物化单对象（不经 vector 中转）。
    auto found = HcclSim::Storage::SelectOne<OpDetailTab>(
        HcclSim::Storage::Eq(&OpDetailTab::id, opDetailId),
        HcclSim::Storage::Fields(&OpDetailTab::id, &OpDetailTab::commId, &OpDetailTab::rankId, &OpDetailTab::deviceId));
    if (!found.ok() || !found.value.has_value()) {
        if (!found.ok()) {
            HCCL_VM_ERROR(
                "storage error, opDetailId={}, code={}, diagnostic={}", opDetailId, static_cast<int>(found.code),
                found.diagnostic);
        } else {
            HCCL_VM_ERROR("not found, opDetailId={}", opDetailId);
        }
        return -1;
    }
    commId = found.value->commId;
    rankId = found.value->rankId;
    deviceId = found.value->deviceId;
    return 0;
}

int QueryOpDetailById(uint32_t opDetailId, OpDetailTab& out)
{
    // 迁移前语义：SELECT 全部 16 列 FROM opDetails WHERE id = ?——调用方（图模式
    // 录制复制）需要 opDetail/opExtInfo 完整 BLOB，不做投影。
    auto found = HcclSim::Storage::Select<OpDetailTab>(
        HcclSim::Storage::Eq(&OpDetailTab::id, opDetailId), HcclSim::Storage::Limit(1));
    if (!found.ok() || found.value->empty()) {
        HCCL_VM_ERROR("Query opDetails by id failed, opDetailId={}", opDetailId);
        return -1;
    }
    out = found.value->front();
    return 0;
}

int QueryLatestOpDetailByDeviceId(uint32_t deviceId, OpDetailTab& out)
{
    // 迁移前语义：SELECT 全部 16 列 FROM opDetails WHERE deviceId = ?
    // ORDER BY id DESC LIMIT 1。空表是合法业务状态（主流发现早于首个算子落库），
    // 失败按主线 43eff8fc 的裁定降级为 WARN。
    auto found = HcclSim::Storage::Select<OpDetailTab>(
        HcclSim::Storage::Eq(&OpDetailTab::deviceId, deviceId),
        HcclSim::Storage::OrderBy(&OpDetailTab::id, HcclSim::Storage::SortDirection::DESC), HcclSim::Storage::Limit(1));
    if (!found.ok() || found.value->empty()) {
        HCCL_VM_WARN("Failed to query latest opDetail by deviceId={}, OpDetail is empty", deviceId);
        return -1;
    }
    out = found.value->front();
    return 0;
}

int QueryLatestOpDetailStreamByDeviceId(uint32_t deviceId, uint32_t& opDetailId, uint64_t& streamId)
{
    // 主流发现摘要：SelectOne + Fields 只取 id/streamId 两列（不读 opDetail/
    // opExtInfo 大 BLOB——此前完整 latestOpDetail 每次轮询拖两个 BLOB）。
    // 条件/排序与完整行接口一致（deviceId 相等、id 降序取首条）；空表是合法
    // 业务状态，保持同款 WARN + -1，不升格为业务失败。
    auto found = HcclSim::Storage::SelectOne<OpDetailTab>(
        HcclSim::Storage::Eq(&OpDetailTab::deviceId, deviceId),
        HcclSim::Storage::Fields(&OpDetailTab::id, &OpDetailTab::streamId),
        HcclSim::Storage::OrderBy(&OpDetailTab::id, HcclSim::Storage::SortDirection::DESC));
    if (!found.ok() || !found.value.has_value()) {
        HCCL_VM_WARN("Failed to query latest opDetail by deviceId={}, OpDetail is empty", deviceId);
        return -1;
    }
    opDetailId = found.value->id;
    streamId = found.value->streamId;
    return 0;
}

int QueryLatestOpDetailBlobByDeviceId(uint32_t deviceId, uint32_t& opDetailId, std::vector<uint8_t>& opDetail)
{
    // 属性摘要：SelectOne + Fields 只取 id/opDetail 两列（不读 opExtInfo 大 BLOB，
    // alltoallv 类算子该列可达 MB 级）。调用方（device 屏障真等自动门控）只消费
    // OpDetails 定长头（opType/dataType/reduceType）；条件/排序与完整行接口一致
    // （deviceId 相等、id 降序取首条）。空表是高频合法状态（门控在算子落库前的每次
    // SQ_HEAD 查询都会走到），返回 0 且不打日志，避免 WARN 刷屏；仅后端错误 WARN + -1。
    auto found = HcclSim::Storage::SelectOne<OpDetailTab>(
        HcclSim::Storage::Eq(&OpDetailTab::deviceId, deviceId),
        HcclSim::Storage::Fields(&OpDetailTab::id, &OpDetailTab::opDetail),
        HcclSim::Storage::OrderBy(&OpDetailTab::id, HcclSim::Storage::SortDirection::DESC));
    if (!found.ok()) {
        HCCL_VM_WARN("Failed to query latest opDetail by deviceId={}", deviceId);
        return -1;
    }
    if (!found.value.has_value()) {
        return 0;
    }
    opDetailId = found.value->id;
    opDetail = std::move(found.value->opDetail);
    return 1;
}

int QueryOpDetailBlobById(uint32_t opDetailId, std::vector<uint8_t>& opDetail)
{
    // 属性摘要（按确切 id）：SelectOne + Fields 只取 id/opDetail 两列（不读 opExtInfo
    // 大 BLOB）。调用方（device 屏障真等门控）在 kernel 上下文首次判定时按
    // HandlePipeCmdExecKernel 校验过的显式 opDetailId 读取，不按时间/设备猜"最新行"。
    // 空结果（行被移除/清库窗口）与后端错误均静默返回 0/-1（fail-open 由调用方处理，
    // 不在此打日志——上下文入口已做过身份校验，正常路径必命中）。
    auto found = HcclSim::Storage::SelectOne<OpDetailTab>(
        HcclSim::Storage::Eq(&OpDetailTab::id, opDetailId),
        HcclSim::Storage::Fields(&OpDetailTab::id, &OpDetailTab::opDetail));
    if (!found.ok()) {
        return -1;
    }
    if (!found.value.has_value()) {
        return 0;
    }
    opDetail = std::move(found.value->opDetail);
    return 1;
}

namespace {
    // 工具自设计任务类型（SYNC_STREAM=流同步桩、MODEL_EXEC=图重放边界桩）仅由工具的运行时接口桩插入，
    // 不反映算子数据面工作；判断"算子是否产生任务"时须排除，防止算子失败但框架收尾同步导致误判已执行。
    bool IsToolDesignedTaskType(uint32_t taskType)
    {
        return taskType == static_cast<uint32_t>(HccLTaskMetaType::SYNC_STREAM)
               || taskType == static_cast<uint32_t>(HccLTaskMetaType::MODEL_EXEC);
    }

    int LoadCompositeOpDetail(OpDetailTab detail, CompositeOpDetail& out)
    {
        const uint32_t opDetailId = detail.id;
        if (QueryOpMemInfoByOpDetailId(opDetailId, out.memInfo) != 0) {
            return -1;
        }
        auto taskTable = HcclSim::Storage::AcquireTable<OpTaskTab>(TableScope::Process(detail.pid));
        if (!taskTable.ok()) {
            HCCL_VM_ERROR("Query opDetails tasks failed, pid={}, opDetailId={}", detail.pid, opDetailId);
            return -1;
        }
        auto tasks = taskTable->Select(HcclSim::Storage::Eq(&OpTaskTab::opDetailId, opDetailId));
        const bool allowNoTask = detail.rankSize == 1
                                 || (detail.rankSize > 1 && out.memInfo.inputSize == 0 && out.memInfo.outputSize == 0);
        const bool hasRealTask
            = tasks.ok() && std::any_of(tasks.value->begin(), tasks.value->end(), [](const OpTaskTab& task) {
                  return !IsToolDesignedTaskType(task.taskType);
              });
        if (tasks.ok() && !hasRealTask && !tasks.value->empty()) {
            HCCL_VM_WARN(
                "Only tool-designed tasks (SYNC_STREAM/MODEL_EXEC) exist, treated as no task, pid={}, opDetailId={}, "
                "taskCount={}",
                detail.pid, opDetailId, tasks.value->size());
        }
        if (!tasks.ok() || (!hasRealTask && !allowNoTask)) {
            HCCL_VM_ERROR("Query opDetails tasks failed, pid={}, opDetailId={}", detail.pid, opDetailId);
            return -1;
        }
        out.deviceId = detail.deviceId;
        out.rankId = detail.rankId;
        out.commId = detail.commId;
        out.detail = std::move(detail);
        out.tasks = std::move(*tasks);
        return 0;
    }
} // namespace

int QueryCompositeOpDetailById(uint32_t opDetailId, CompositeOpDetail& out)
{
    OpDetailTab detail{};
    if (QueryOpDetailById(opDetailId, detail) != 0) {
        return -1;
    }
    return LoadCompositeOpDetail(std::move(detail), out);
}

int QueryCompositeOpDetailByOpIter(
    const std::string& commName, uint64_t commHash, uint32_t opIter, std::vector<CompositeOpDetail>& details)
{
    // 迁移前语义：RunnerDB::GetByPred<Communicator> 按 (comm_id, comm_hash) 过滤通信域成员；
    // 再逐成员取指定 opIter 的 opDetail（首行）、其 opMemInfo（首行）与动态 opTask 表任务。
    // Communicator 表属 sim::runtime 域（RUNNER_DB），经 HcclSim::Storage 原子接口跨库查询。
    details.clear();

    auto commMembers = HcclSim::Storage::Select<sim::runtime::Communicator>(HcclSim::Storage::And(
        HcclSim::Storage::Eq(&sim::runtime::Communicator::comm_id, commName),
        HcclSim::Storage::Eq(&sim::runtime::Communicator::comm_hash, commHash)));
    if (!commMembers.ok()) {
        HCCL_VM_ERROR("Query communicator members failed, commName={}, commHash={}", commName, commHash);
        return -1;
    }

    for (const auto& comm : *commMembers.value) {
        auto opDetail = HcclSim::Storage::SelectOne<OpDetailTab>(
            HcclSim::Storage::And(
                HcclSim::Storage::Eq(&OpDetailTab::commId, comm.id), HcclSim::Storage::Eq(&OpDetailTab::opIter, opIter),
                HcclSim::Storage::Eq(&OpDetailTab::captureOnly, 0U)),
            HcclSim::Storage::OrderBy(&OpDetailTab::id, HcclSim::Storage::SortDirection::ASC));
        if (!opDetail.ok() || !opDetail.value.has_value()) {
            HCCL_VM_ERROR("Query opDetails failed, commId={}, opIter={}", comm.id, opIter);
            return -1;
        }

        CompositeOpDetail comp{};
        if (LoadCompositeOpDetail(std::move(*opDetail), comp) != 0) {
            return -1;
        }
        details.push_back(std::move(comp));
    }

    return 0;
}

// ==== Sync Record 分区 ====

int InsertSyncRecord(SyncRecordTab& rec)
{
    rec.syncIter = g_syncIterCounter++;

    rec.id = 0;
    auto inserted = HcclSim::Storage::Insert<SyncRecordTab>(rec);
    if (!inserted.ok()) {
        return FailWith("insert syncRecords", inserted.diagnostic);
    }
    return 0;
}

int QuerySyncRecordByStatus(uint8_t status, std::vector<SyncRecordTab>& out)
{
    auto rows = HcclSim::Storage::Select<SyncRecordTab>(HcclSim::Storage::Eq(&SyncRecordTab::status, status));
    if (!rows.ok()) {
        return FailWith("query syncRecords by status", rows.diagnostic);
    }
    out = std::move(*rows.value);
    return 0;
}

int UpdateSyncRecordStatus(std::vector<SyncRecordTab>& syncRecord)
{
    // 迁移前语义：全部状态更新在同一事务内提交，任一失败整体回滚。
    // CONFLICT 时按引擎契约重建整个事务重试（同 InsertOpDetailAndMem）。
    for (int attempt = 0; attempt < kTxConflictRetryLimit; ++attempt) {
        auto transaction = HcclSim::Storage::BeginTransaction();
        if (!transaction.ok()) {
            return FailWith("update syncRecords status", transaction.diagnostic);
        }
        auto table = HcclSim::Storage::AcquireTable<SyncRecordTab>();
        if (!table.ok()) {
            (void)transaction->Rollback();
            return FailWith("update syncRecords status", table.diagnostic);
        }
        for (const auto& rec : syncRecord) {
            auto staged = table->Update(
                HcclSim::Storage::Eq(&SyncRecordTab::id, rec.id),
                HcclSim::Storage::Set(&SyncRecordTab::status, rec.status), *transaction);
            if (!staged.ok()) {
                (void)transaction->Rollback();
                return FailWith("update syncRecords status", staged.diagnostic);
            }
        }
        auto committed = transaction->Commit();
        if (committed.ok()) {
            return 0;
        }
        if (committed.code != HcclSim::Storage::DbCode::CONFLICT) {
            return FailWith("update syncRecords status", committed.diagnostic);
        }
    }
    return FailWith("update syncRecords status", "transaction conflict retries exhausted");
}

int QuerySyncRecordAll(std::vector<SyncRecordTab>& out)
{
    auto rows = HcclSim::Storage::Select<SyncRecordTab>(HcclSim::Storage::All<SyncRecordTab>());
    if (!rows.ok()) {
        return FailWith("query syncRecords", rows.diagnostic);
    }
    out = std::move(*rows.value);
    return 0;
}

// ==== CCU / Jetty 分区 ====

int InsertCcuChannel(CcuChannelTab& rec)
{
    if (rec.jettyNum > HcclSim::HCCL_VM_MAX_CHANNEL_JETTIES) {
        HCCL_VM_ERROR(
            "ccu channel jettyNum {} exceeds capacity {}", rec.jettyNum, HcclSim::HCCL_VM_MAX_CHANNEL_JETTIES);
        return -1;
    }
    rec.id = 0;
    auto inserted = HcclSim::Storage::Insert<CcuChannelTab>(rec);
    if (!inserted.ok()) {
        return FailWith("insert ccuChannels", inserted.diagnostic);
    }
    return 0;
}

int InsertJettyMap(JettyMapTab& rec)
{
    rec.opDetailId = CurrOpDetailId();

    rec.id = 0;
    auto inserted = HcclSim::Storage::Insert<JettyMapTab>(rec);
    if (!inserted.ok()) {
        return FailWith("insert JettyMaps", inserted.diagnostic);
    }
    return 0;
}

int UpdateAndInsertByCcuId(
    uint64_t& ccuId, uint32_t deviceId, uint32_t dieId, uint32_t startId, uint32_t instrCount, uint32_t instrOffset,
    uint32_t instrInfoSize, const void* instrInfo, std::vector<uint8_t>* mergedInstrSpace, uint32_t* totalInstrCount)
{
    constexpr size_t kInstrSpaceSize = sizeof(CcuInstrResTab::instrSpace);

    if (instrCount > HcclSim::CCU_INSTRUCTION_NUM || instrInfo == nullptr || instrOffset > kInstrSpaceSize
        || instrInfoSize > kInstrSpaceSize - instrOffset) {
        HCCL_VM_ERROR(
            "invalid instruction range: instrCount={}, offset={}, size={}, space={}, instrInfo={}", instrCount,
            instrOffset, instrInfoSize, kInstrSpaceSize, instrInfo == nullptr ? "null" : "valid");
        return -1;
    }

    auto table = HcclSim::Storage::AcquireTable<CcuInstrResTab>();
    if (!table.ok()) {
        return FailWith("update ccuInstrRes", table.diagnostic);
    }

    // 迁移前语义：按 device+die 查现有记录，命中则读改写整块指令空间，否则插入新记录。
    auto rows = table->Select(HcclSim::Storage::And(
        HcclSim::Storage::Eq(&CcuInstrResTab::deviceId, deviceId),
        HcclSim::Storage::Eq(&CcuInstrResTab::dieId, dieId)));
    if (!rows.ok()) {
        return FailWith("update ccuInstrRes", rows.diagnostic);
    }

    if (!rows.value->empty()) {
        const auto& existing = rows.value->front();
        const uint32_t existId = existing.id;
        const uint8_t* const spaceBase = reinterpret_cast<const uint8_t*>(existing.instrSpace);
        std::vector<uint8_t> space(spaceBase, spaceBase + kInstrSpaceSize);
        std::memcpy(space.data() + instrOffset, instrInfo, instrInfoSize);

        if (startId > HcclSim::CCU_INSTRUCTION_NUM || instrCount > HcclSim::CCU_INSTRUCTION_NUM - startId) {
            HCCL_VM_ERROR(
                "ccu instruction count overflow, startId={}, appendCount={}, capacity={}", startId, instrCount,
                HcclSim::CCU_INSTRUCTION_NUM);
            return -1;
        }
        // 支持空隙，startId 为指令起始地址，instrCount 为指令数量（bubble 指令计数修正）：
        // 多批下发时总指令数取已存指令数与本次末尾地址的较大者，避免回退。
        const uint32_t newCount = std::max(existing.instrCount, startId + instrCount);

        auto updated = table->Update(
            HcclSim::Storage::Eq(&CcuInstrResTab::id, existId),
            HcclSim::Storage::Set(&CcuInstrResTab::instrSpace, space),
            HcclSim::Storage::Set(&CcuInstrResTab::instrCount, newCount));
        if (!updated.ok()) {
            return FailWith("update ccuInstrRes", updated.diagnostic);
        }
        if (mergedInstrSpace != nullptr) {
            *mergedInstrSpace = std::move(space);
        }
        if (totalInstrCount != nullptr) {
            *totalInstrCount = newCount;
        }
        ccuId = existId;
        return 0;
    }

    CcuInstrResTab rec{};
    rec.deviceId = deviceId;
    rec.dieId = dieId;
    // 支持空隙：新记录的总指令数同样按本次末尾地址记录。
    const uint32_t newCount = startId + instrCount;
    rec.instrCount = newCount;
    // 字节偏移：等价于对一维 uint8_t 缓冲的偏移，不得对二维数组做行指针偏移。
    uint8_t* const dstBase = reinterpret_cast<uint8_t*>(rec.instrSpace);
    std::memcpy(dstBase + instrOffset, instrInfo, instrInfoSize);
    rec.id = 0;
    auto inserted = table->Insert(rec);
    if (!inserted.ok()) {
        return FailWith("insert ccuInstrRes", inserted.diagnostic);
    }
    if (mergedInstrSpace != nullptr) {
        *mergedInstrSpace = std::vector<uint8_t>(dstBase, dstBase + kInstrSpaceSize);
    }
    if (totalInstrCount != nullptr) {
        *totalInstrCount = newCount;
    }
    ccuId = rec.id;
    return 0;
}

int QueryCcuChannelAll(std::vector<CcuChannelTab>& out)
{
    auto rows = HcclSim::Storage::Select<CcuChannelTab>(HcclSim::Storage::All<CcuChannelTab>());
    if (!rows.ok()) {
        return FailWith("query ccuChannels", rows.diagnostic);
    }
    for (const auto& ch : *rows.value) {
        if (ch.jettyNum > HcclSim::HCCL_VM_MAX_CHANNEL_JETTIES) {
            HCCL_VM_ERROR(
                "persisted ccu channel jettyNum {} exceeds capacity {}", ch.jettyNum,
                HcclSim::HCCL_VM_MAX_CHANNEL_JETTIES);
            return -1;
        }
    }
    out = std::move(*rows.value);
    return 0;
}

int QueryJettyMapAll(std::vector<JettyMapTab>& out)
{
    auto rows = HcclSim::Storage::Select<JettyMapTab>(HcclSim::Storage::All<JettyMapTab>());
    if (!rows.ok()) {
        return FailWith("query JettyMaps", rows.diagnostic);
    }
    out = std::move(*rows.value);
    return 0;
}

int InsertCcuInstrRes(CcuInstrResTab& rec)
{
    if (rec.instrCount > HcclSim::CCU_INSTRUCTION_NUM) {
        HCCL_VM_ERROR("ccu instruction count {} exceeds capacity {}", rec.instrCount, HcclSim::CCU_INSTRUCTION_NUM);
        return -1;
    }
    rec.id = 0;
    auto inserted = HcclSim::Storage::Insert<CcuInstrResTab>(rec);
    if (!inserted.ok()) {
        return FailWith("insert ccuInstrRes", inserted.diagnostic);
    }
    return 0;
}

int InsertCcuInstr(CcuInstrTab& rec)
{
    rec.id = 0;
    auto inserted = HcclSim::Storage::Insert<CcuInstrTab>(rec);
    if (!inserted.ok()) {
        return FailWith("insert ccuInstr", inserted.diagnostic);
    }
    return 0;
}

int QueryCcuInstrResAll(std::vector<CcuInstrResTab>& out)
{
    auto rows = HcclSim::Storage::Select<CcuInstrResTab>(HcclSim::Storage::All<CcuInstrResTab>());
    if (!rows.ok()) {
        return FailWith("query ccuInstrRes", rows.diagnostic);
    }
    for (const auto& res : *rows.value) {
        if (res.instrCount > HcclSim::CCU_INSTRUCTION_NUM) {
            HCCL_VM_ERROR(
                "persisted ccu instruction count {} exceeds capacity {}", res.instrCount, HcclSim::CCU_INSTRUCTION_NUM);
            return -1;
        }
    }
    out = std::move(*rows.value);
    return 0;
}

int QueryCcuResourceMetaCount(uint32_t& instrLoadCnt, uint32_t& channelCnt)
{
    // 迁移前语义：ccuInstr 表记录每次微码下发，ccuInstrRes 表记录已创建的资源行；
    // 两者行数之和可同时感知微码下发和资源行补齐，避免轮询时漏掉中间状态。
    instrLoadCnt = 0;
    channelCnt = 0;

    auto instrCnt = HcclSim::Storage::Count<CcuInstrTab>(HcclSim::Storage::All<CcuInstrTab>());
    if (!instrCnt.ok()) {
        HCCL_VM_ERROR("Query ccu resource meta count failed");
        return -1;
    }
    auto instrResCnt = HcclSim::Storage::Count<CcuInstrResTab>(HcclSim::Storage::All<CcuInstrResTab>());
    if (!instrResCnt.ok()) {
        HCCL_VM_ERROR("Query ccu resource meta count failed");
        return -1;
    }
    auto chCnt = HcclSim::Storage::Count<CcuChannelTab>(HcclSim::Storage::All<CcuChannelTab>());
    if (!chCnt.ok()) {
        HCCL_VM_ERROR("Query ccu resource meta count failed");
        return -1;
    }

    instrLoadCnt = static_cast<uint32_t>(*instrCnt + *instrResCnt);
    channelCnt = static_cast<uint32_t>(*chCnt);
    return 0;
}

int InsertHalfRTT(HalfRTTTab& rec)
{
    rec.id = 0;
    auto inserted = HcclSim::Storage::Insert<HalfRTTTab>(rec);
    if (!inserted.ok()) {
        return FailWith("insert halfRTT", inserted.diagnostic);
    }
    return 0;
}

int QueryHalfRTTAll(std::vector<HalfRTTTab>& out)
{
    auto rows = HcclSim::Storage::Select<HalfRTTTab>(HcclSim::Storage::All<HalfRTTTab>());
    if (!rows.ok()) {
        return FailWith("query halfRTT", rows.diagnostic);
    }
    out = std::move(*rows.value);
    return 0;
}

// ==== Dynamic Task 分区 ====

int InsertModelExecStart(uint64_t device, uint64_t trigger, uint64_t model, uint64_t endStream)
{
    // QQTest 每个设备由一个进程提交。不同设备可以使用相同序号，配对时还要核对设备、模型和两端的流。
    static std::atomic<uint32_t> nextExecSeq{1};
    const auto seq = nextExecSeq.fetch_add(1, std::memory_order_relaxed);
    const auto submit = [&](uint64_t stream, uint64_t peer, uint8_t role) {
        HcclTaskMetaData meta;
        meta.taskType = HccLTaskMetaType::MODEL_EXEC;
        meta.deviceId = device;
        meta.streamId = stream;
        meta.taskData.modelExec = {seq, role, model, peer};

        OpTaskTab row{};
        row.deviceId = device;
        row.streamId = stream;
        row.taskType = static_cast<uint32_t>(meta.taskType);
        row.optaskMeta.resize(sizeof(meta));
        std::memcpy(row.optaskMeta.data(), &meta, sizeof(meta));
        return InsertOpTask(row, false, OpBinding::None);
    };
    const int ret = submit(trigger, endStream, ModelExecTask::START);
    return ret == 0 ? submit(endStream, trigger, ModelExecTask::START_SUB) : ret;
}

int QueryModelExecEventNotifyTasksWithoutOp(uint32_t pid, std::vector<OpTaskTab>& tasks)
{
    // 同一 PID 表内的行 ID 反映下发顺序。已归属算子的任务由 OpDetail 路径加载，避免重复。
    // 这里只取 MODEL_EXEC、Event Record/Wait 和 Notify Record/Wait，不要求任务已经执行完成。
    // 排除框架搬运和 Host 同步，前者由 Runner 执行，后者沿用单独的 SYNC_STREAM 归属规则。
    // 设备是否有模型启动记录、commId 是否为 0，由大图 AppendRuntimeSyncTasks 进一步筛选。
    static const std::vector<uint32_t> types{
        static_cast<uint32_t>(HccLTaskMetaType::MODEL_EXEC), static_cast<uint32_t>(HccLTaskMetaType::EVENT_RECORD),
        static_cast<uint32_t>(HccLTaskMetaType::EVENT_WAIT), static_cast<uint32_t>(HccLTaskMetaType::NOTIFY_RECORD),
        static_cast<uint32_t>(HccLTaskMetaType::NOTIFY_WAIT)};
    auto rows = HcclSim::Storage::Select<OpTaskTab>(
        TableScope::Process(pid),
        HcclSim::Storage::And(
            HcclSim::Storage::Eq(&OpTaskTab::opDetailId, uint32_t{0}),
            HcclSim::Storage::In(&OpTaskTab::taskType, types)),
        HcclSim::Storage::OrderBy(&OpTaskTab::id, HcclSim::Storage::SortDirection::ASC));
    if (!rows.ok()) {
        return FailWith("query MODEL_EXEC, Event and Notify tasks without opDetailId", rows.diagnostic);
    }
    tasks = std::move(*rows.value);
    return 0;
}

int InsertOpTask(OpTaskTab& rec, bool isDevice, OpBinding binding)
{
    rec.opDetailId = binding == OpBinding::Current ? CurrOpDetailId() : 0;
    // host进程使用pid，AICPU模式的device进程使用ppid(即host进程的pid)
    const uint64_t tabPid = isDevice ? static_cast<uint64_t>(getppid()) : static_cast<uint64_t>(getpid());
    // 迁移前语义：pid 随任务行持久化，runner 完成任务时按 task.pid 解析进程 scope 表刷新 isDone。
    rec.pid = static_cast<uint32_t>(tabPid);

    if (rec.taskType == static_cast<uint32_t>(HccLTaskMetaType::SYNC_STREAM)) {
        // 同一流的最近完成算子可覆盖旧任务归属（包括无 task 算子）。
        // 嵌套调用按 endSeq 而不是创建 id 定位；未打标的旧记录按 id 回退。
        auto latest = HcclSim::Storage::SelectOne<OpDetailTab>(
            HcclSim::Storage::And(
                HcclSim::Storage::Eq(&OpDetailTab::deviceId, rec.deviceId),
                HcclSim::Storage::Eq(&OpDetailTab::pid, rec.pid),
                HcclSim::Storage::Eq(&OpDetailTab::streamId, rec.streamId),
                HcclSim::Storage::Eq(&OpDetailTab::captureOnly, 0U)),
            HcclSim::Storage::Fields(&OpDetailTab::id, &OpDetailTab::endSeq),
            HcclSim::Storage::OrderBy(&OpDetailTab::endSeq, HcclSim::Storage::SortDirection::DESC),
            HcclSim::Storage::OrderBy(&OpDetailTab::id, HcclSim::Storage::SortDirection::DESC));
        if (!latest.ok() && latest.code != HcclSim::Storage::DbCode::NOT_FOUND) {
            return FailWith("query syncStream operator", latest.diagnostic);
        }
        // 从流也可能复用旧主流；必须同时检查最近任务，不能只在主流未命中时回退。
        // 两次定位均走覆盖索引，只取标量列，不加载历史任务或算子 BLOB。
        auto previous = HcclSim::Storage::SelectOne<OpTaskTab>(
            TableScope::Process(tabPid),
            HcclSim::Storage::And(
                HcclSim::Storage::Eq(&OpTaskTab::deviceId, rec.deviceId),
                HcclSim::Storage::Eq(&OpTaskTab::streamId, rec.streamId),
                HcclSim::Storage::Gt(&OpTaskTab::opDetailId, uint32_t{0})),
            HcclSim::Storage::Fields(&OpTaskTab::opDetailId),
            HcclSim::Storage::OrderBy(&OpTaskTab::id, HcclSim::Storage::SortDirection::DESC));
        if (!previous.ok() && previous.code != HcclSim::Storage::DbCode::NOT_FOUND) {
            return FailWith("query syncStream preceding task", previous.diagnostic);
        }
        rec.opDetailId = latest.value.has_value() ? latest.value->id : 0;
        if (previous.value.has_value() && previous.value->opDetailId != rec.opDetailId) {
            auto owner = HcclSim::Storage::SelectOne<OpDetailTab>(
                HcclSim::Storage::Eq(&OpDetailTab::id, previous.value->opDetailId),
                HcclSim::Storage::Fields(
                    &OpDetailTab::id, &OpDetailTab::pid, &OpDetailTab::deviceId, &OpDetailTab::endSeq));
            if (!owner.ok()) {
                return FailWith("query syncStream preceding operator", owner.diagnostic);
            }
            if (owner->pid != rec.pid || owner->deviceId != rec.deviceId) {
                HCCL_VM_ERROR(
                    "SyncStream preceding operator has inconsistent process/device, opDetailId={}", owner->id);
                return -1;
            }
            // 外层恢复后新提交的任务可属于尚未完成的外层（endSeq=0）。
            // 两者均未打标时保留按 id 的兼容行为，否则比较完成序。
            if (!latest.value.has_value() || (owner->endSeq == 0 && (latest->endSeq != 0 || owner->id > latest->id))
                || owner->endSeq > latest->endSeq) {
                rec.opDetailId = owner->id;
            }
        }
    }

    // DPU 虚拟流归属自愈：DPU 线程消费滞后跨过算子边界时 CurrOpDetailId 槽位失真
    // （归 0 成孤儿或被下一算子覆盖错域），以 blob 内 commId 为权威身份修正归属。
    if (rec.streamId >= DPU_VIRTUAL_STREAM_BASE && rec.optaskMeta.size() >= sizeof(uint64_t) + 4) {
        const uint64_t blobCommId
            = *reinterpret_cast<const uint64_t*>(rec.optaskMeta.data() + 4); // taskType(1)+profInfo(3)
        uint32_t resolvedOpId = rec.opDetailId;
        if (blobCommId != 0) {
            bool needFix = rec.opDetailId == 0;
            if (!needFix && resolvedOpId != 0) {
                auto slotOp = HcclSim::Storage::SelectOne<OpDetailTab>(
                    HcclSim::Storage::Eq(&OpDetailTab::id, resolvedOpId),
                    HcclSim::Storage::Fields(&OpDetailTab::id, &OpDetailTab::commId));
                needFix = slotOp.ok() && slotOp.value.has_value() && slotOp.value->commId != blobCommId;
            }
            if (needFix) {
                auto match = HcclSim::Storage::SelectOne<OpDetailTab>(
                    HcclSim::Storage::And(
                        HcclSim::Storage::Eq(&OpDetailTab::commId, blobCommId),
                        HcclSim::Storage::Eq(&OpDetailTab::captureOnly, 0U),
                        HcclSim::Storage::Eq(&OpDetailTab::deviceId, rec.deviceId)),
                    HcclSim::Storage::Fields(&OpDetailTab::id),
                    HcclSim::Storage::OrderBy(&OpDetailTab::id, HcclSim::Storage::SortDirection::DESC));
                if (match.ok() && match.value.has_value()) {
                    resolvedOpId = match.value->id;
                }
            }
        }
        rec.opDetailId = resolvedOpId;
    }

    // 动态 scope 表：按进程身份解析物理表（opTask_P_<pid>），首次访问时惰性建表。
    rec.id = 0;
    auto inserted = HcclSim::Storage::Insert<OpTaskTab>(TableScope::Process(tabPid), rec);
    if (!inserted.ok()) {
        return FailWith("insert opTask", inserted.diagnostic);
    }
    return 0;
}

int QueryOpTasksByStreamId(uint64_t streamId, std::vector<OpTaskTab>& tasks)
{
    // 迁移前语义：按当前进程 pid 解析物理表 opTask_P_<pid> 并过滤 streamId。
    const uint64_t tabPid = static_cast<uint64_t>(getpid());
    auto rows = HcclSim::Storage::Select<OpTaskTab>(
        TableScope::Process(tabPid), HcclSim::Storage::Eq(&OpTaskTab::streamId, streamId));
    if (!rows.ok()) {
        HCCL_VM_ERROR("Query OpTasks by streamId failed, streamId={}", streamId);
        return -1;
    }
    tasks = std::move(*rows.value);
    return 0;
}

int QueryOpTaskCompletionByStreamId(uint64_t streamId, uint64_t& total, uint64_t& done)
{
    // 单条聚合语句同时返回 stream 任务总数与已完成数：统计在数据库端完成，
    // 不加载任务行（optaskMeta BLOB 不回传，无需构造 vector<OpTaskTab>）；
    // match 判据与原"遍历统计 task.isDone"一致。scope 沿用当前 pid 动态表。
    const uint64_t tabPid = static_cast<uint64_t>(getpid());
    auto counted = HcclSim::Storage::CountMatches<OpTaskTab>(
        TableScope::Process(tabPid), HcclSim::Storage::Eq(&OpTaskTab::streamId, streamId),
        HcclSim::Storage::Ne(&OpTaskTab::isDone, static_cast<uint8_t>(OpTaskStatus::PENDING)));
    if (!counted.ok() || !counted.value.has_value()) {
        HCCL_VM_ERROR("Query OpTask completion by streamId failed, streamId={}", streamId);
        return -1;
    }
    total = counted.value->total;
    done = counted.value->matched;
    return 0;
}

int QueryPendingOpTaskCountDev(uint64_t& total, uint64_t& pending)
{
    // device 屏障真等（方案二穿刺）：device 进程内任务行按 InsertOpTask(isDevice=true)
    // 的约定落在 ppid（host 进程 pid）作用域表；此处必须同样按 ppid 解析，否则会误查
    // device 自身 pid 的空表导致 pending 恒为 0（屏障假通过）。聚合在数据库端完成，
    // 仅 PENDING 仍需回放；SUCCESS/FAILED 都是终态，不加载 optaskMeta BLOB。
    const uint64_t tabPid = static_cast<uint64_t>(getppid());
    auto counted = HcclSim::Storage::CountMatches<OpTaskTab>(
        TableScope::Process(tabPid), HcclSim::Storage::All<OpTaskTab>(),
        HcclSim::Storage::Eq(&OpTaskTab::isDone, static_cast<uint8_t>(OpTaskStatus::PENDING)));
    if (!counted.ok() || !counted.value.has_value()) {
        HCCL_VM_ERROR("Query pending OpTask count (dev scope) failed, tabPid={}", tabPid);
        return -1;
    }
    total = counted.value->total;
    pending = counted.value->matched;
    return 0;
}

int QueryPendingOpTaskCountByStreamDev(uint64_t streamId, uint64_t& total, uint64_t& pending)
{
    // 与 QueryPendingOpTaskCountDev 同一 ppid 选表约定，叠加 streamId 过滤（per-SQ 粒度）：
    // level2 的 halSqCqQuery(SQ_HEAD) 真等按"该 SQ 流上的任务全部回放完成"放行，
    // 对齐真机 head 的 per-SQ 语义（streamId 即 device SQ id，见 ParseA5SqeFromSqBuffer）。
    const uint64_t tabPid = static_cast<uint64_t>(getppid());
    auto counted = HcclSim::Storage::CountMatches<OpTaskTab>(
        TableScope::Process(tabPid), HcclSim::Storage::Eq(&OpTaskTab::streamId, streamId),
        HcclSim::Storage::Eq(&OpTaskTab::isDone, static_cast<uint8_t>(OpTaskStatus::PENDING)));
    if (!counted.ok() || !counted.value.has_value()) {
        HCCL_VM_ERROR(
            "Query pending OpTask count by stream (dev scope) failed, tabPid={}, streamId={}", tabPid, streamId);
        return -1;
    }
    total = counted.value->total;
    pending = counted.value->matched;
    return 0;
}

int FinishOpTask(const OpTaskTab& task, uint8_t status)
{
    // 迁移前语义：UPDATE opTask_P_<task.pid> SET isDone = 1 WHERE id = task.id。
    auto updated = HcclSim::Storage::Update<OpTaskTab>(
        TableScope::Process(task.pid), HcclSim::Storage::Eq(&OpTaskTab::id, task.id),
        HcclSim::Storage::Set(&OpTaskTab::isDone, status));
    if (!updated.ok()) {
        HCCL_VM_ERROR("Update OpTask isDone failed, taskId={}, pid={}", task.id, task.pid);
        return -1;
    }
    return 0;
}

int QueryOpTaskTabNames(std::vector<std::string>& names)
{
    // 迁移前语义：SELECT name FROM sqlite_master WHERE type='table' AND name LIKE 'OpTaskTab_P_%'。
    // 动态 PID scope 表物理名 = <canonical 逻辑表名>_P_<pid>（见 InsertOpTask 约定）。
    // 经进程存储会话对 OP_DATA_DB 执行 ListTables（以 OpDetailTab 的库归属解析到
    // OP_DATA_DB 引擎，在库连接上枚举全部用户表，不受锚点表影响），再按前缀过滤。
    auto lease = HcclSim::Storage::ProcessStorageContext::AcquireReady();
    if (!lease.ok()) {
        HCCL_VM_ERROR("Query all opTask table names failed: {}", lease.diagnostic);
        return -1;
    }
    auto tables = lease.value->Get().ListTables(HcclSim::Storage::RecordSchema<OpDetailTab>::DatabaseId());
    if (!tables.ok()) {
        HCCL_VM_ERROR("Query all opTask table names failed: {}", tables.diagnostic);
        return -1;
    }
    constexpr std::string_view kOpTaskPrefix = "OpTaskTab_P_";
    names.clear();
    for (const auto& table : *tables.value) {
        if (table.compare(0, kOpTaskPrefix.size(), kOpTaskPrefix) == 0) {
            names.push_back(table);
        }
    }
    return 0;
}

int QueryAllOpTasks(std::vector<OpTaskTab>& tasks, bool filterDone)
{
    // 迁移前语义：枚举全部动态 opTask_P_<pid> 表，逐表取行（filterDone 时仅未完成）
    // 并按 id 升序汇总。取数方式改为同表多作用域批量（每 64 个作用域一窗，
    // 消除同 endpoint 内逐表两阶段等待）；枚举/表名合法性/PID 解析/每表
    // id ASC/返回码与原逐表路径一致。
    std::vector<std::string> taskTabNames;
    auto ret = QueryOpTaskTabNames(taskTabNames);
    if (ret != 0) {
        HCCL_VM_ERROR("failed!");
        return ret;
    }
    tasks.clear();
    constexpr std::string_view kOpTaskPrefix = "OpTaskTab_P_";
    // 先解析全部 PID（顺序与原枚举一致；任一非法表名仍返回原错误）
    std::vector<HcclSim::Storage::TableScope> scopes;
    scopes.reserve(taskTabNames.size());
    for (const std::string& tableName : taskTabNames) {
        // 表名 "OpTaskTab_P_<pid>" → 解析进程 pid，保证记录经正确的进程 scope 读取。
        const std::string pidStr = tableName.substr(kOpTaskPrefix.size());
        char* end = nullptr;
        const unsigned long long parsedPid = std::strtoull(pidStr.c_str(), &end, 10);
        if (end == pidStr.c_str() || *end != '\0') {
            HCCL_VM_ERROR("failed, invalid task table name={}", tableName);
            return -1;
        }
        scopes.emplace_back(HcclSim::Storage::TableScope::Process(static_cast<uint64_t>(parsedPid)));
    }
    // 一轮只构造一次条件（各窗口共用同一 const 引用）
    const HcclSim::Storage::Condition<OpTaskTab> where
        = filterDone ? HcclSim::Storage::Eq(&OpTaskTab::isDone, static_cast<uint8_t>(OpTaskStatus::PENDING)) :
                       HcclSim::Storage::All<OpTaskTab>();
    constexpr std::size_t kScopeWindow = 64; // 批量窗口（同表多作用域）
    for (std::size_t first = 0; first < scopes.size(); first += kScopeWindow) {
        const std::size_t count = std::min(kScopeWindow, scopes.size() - first);
        const std::vector<HcclSim::Storage::TableScope> window(scopes.begin() + first, scopes.begin() + first + count);
        auto rows = HcclSim::Storage::SelectMany<OpTaskTab>(
            window, where, HcclSim::Storage::OrderBy(&OpTaskTab::id, HcclSim::Storage::SortDirection::ASC));
        if (!rows.ok()) {
            // 主线语义（逐表查询失败 continue 而非整体失败）：批量窗口失败时退回
            // 逐作用域查询，仅跳过真正失败的作用域（枚举后表被并发销毁等瞬态），
            // 其余作用域照常汇总。
            for (std::size_t i = 0; i < count; ++i) {
                auto single = HcclSim::Storage::Select<OpTaskTab>(
                    window[i], where, HcclSim::Storage::OrderBy(&OpTaskTab::id, HcclSim::Storage::SortDirection::ASC));
                if (!single.ok()) {
                    HCCL_VM_WARN("Query OpTasks failed, skip scope, firstScopeIndex={}, offset={}", first, i);
                    continue;
                }
                for (OpTaskTab& record : *single.value) {
                    tasks.push_back(std::move(record));
                }
            }
            continue;
        }
        // 按原表顺序、每表原排序把返回记录 move 进 tasks（不做跨表全局排序）
        for (std::vector<OpTaskTab>& tableRows : *rows.value) {
            for (OpTaskTab& record : tableRows) {
                tasks.push_back(std::move(record));
            }
        }
    }
    return 0;
}

// ==== Lifecycle / Maintenance 分区 ====

int EnsureProcessStorageSession()
{
    // 迁移前语义：建立数据库连接并完成全部表结构初始化（幂等）。
    return EnsureStorageSession() ? 0 : -1;
}

int SetDbConfig(DBConfig& config)
{
    // 迁移前语义：关闭当前连接并按新路径重连（加载备份文件）。
    // Runner/Checker 插件共享库持有自己的冷 storage runtime 状态：先建立默认进程会话
    // （等价迁移前 OpDbOps::Instance() 首次构造默认连接），再把 OP_DATA_DB 对齐到
    // 任务文件记录的数据位置；会话已安装时 Ensure 幂等成功，不改变其他逻辑库路由。
    // 维护入口豁免：对齐不是普通 CRUD——冷共享库状态需先经同一 bootstrap
    // 建立 ready 会话；普通 CRUD 不保留逐函数 Ensure（由 AcquireReady 统一惰性建立）。
    // 业务只表达维护意图（对齐到记录的数据位置）；部署形态差异（SQLite 路径
    // 重配 / Redis 部署保持路由）由装配层裁定，业务不感知具体后端类型。
    if (!EnsureStorageSession()) {
        return -1;
    }
    auto reconfigured = sim::ReconfigureDatabaseToRecordedLocation("OP_DATA_DB", config.dbPath);
    if (!reconfigured.ok()) {
        HCCL_VM_ERROR("[operation_data] reconnect database {} failed: {}", config.dbPath, reconfigured.diagnostic);
        return -1;
    }
    return 0;
}

int BackupOperationData(const std::string& destinationPath)
{
    // 迁移前语义：OpDbOps::Backup 在线快照整库复制到目标文件。
    // 专用备份连接经唯一 simulator bootstrap 执行（sqlite3_backup 在线快照语义）。
    EnsureStorageSession();
    auto backedUp = sim::BackupSimulatorDatabase(
        "OP_DATA_DB", HcclSim::Storage::BackupRequest{destinationPath, HcclSim::Storage::BackupPurpose::OnlineReset});
    if (!backedUp.ok()) {
        return FailWith("BackupOperationData", backedUp.diagnostic);
    }
    return 0;
}

int ClearStaticData()
{
    // 迁移前语义：reset 命令逐表 DELETE FROM（保留自增序列）清空全部静态操作数据表。
    auto cleared = StorageRuntime::ClearStaticData("OP_DATA_DB");
    if (!cleared.ok()) {
        return FailWith("ClearStaticData", cleared.diagnostic);
    }
    return 0;
}

int DropDynamicData()
{
    // 迁移前语义：reset 命令枚举物理表并逐 PID 销毁全部动态任务表。
    EnsureStorageSession();
    auto dropped = StorageRuntime::DropDynamicData("OP_DATA_DB");
    if (!dropped.ok()) {
        return FailWith("DropDynamicData", dropped.diagnostic);
    }
    return 0;
}
} // namespace sim::operation
