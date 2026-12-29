/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "hccl_device_pub.h"
#include "sim_task_identity.h"

#include <cerrno>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <execinfo.h>
#include <fcntl.h>
#include <link.h>
#include <algorithm>
#include <map>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include "sim_log.h"
#include "sim_ip_address.h"
#include "sim_capacity_limits.h"
#include "store_sim_memory_manager.h"
#include "store_sim_run_mode.h"
#include "storage/table_access.h"
#include "runtime_state/db_sim_runner_ops.h"
#include "sim_pipe_io.h"

#ifdef __cplusplus
extern "C" {
#endif // __cplusplus

uint32_t g_rankId = 0;
uint32_t g_deviceKey = 0;

char g_crash_file_name[64] = "crash_default.log";

HcclVmResult SetCurRankId(uint32_t rankId)
{
    HCCL_VM_DEBUG("old rankId: {}, new rankId: {}", g_rankId, rankId);
    g_rankId = rankId;
    return HcclVmResult::HCCL_SIM_SUCCESS;
}

HcclVmResult GetCurRankId(uint32_t* rankId)
{
    *rankId = g_rankId;
    return HcclVmResult::HCCL_SIM_SUCCESS;
}

void SetCurDeviceKey(uint32_t deviceKey)
{
    HCCL_VM_DEBUG("old deviceKey: {}, new deviceKey: {}", g_deviceKey, deviceKey);
    g_deviceKey = deviceKey;
}

uint32_t GetCurDeviceKey() { return g_deviceKey; }

uint8_t sqBuffer[HCCL_SQE_SIZE * HCCL_SQE_MAX_CNT];
HcclVmResult GetSqBufferAddr(uint8_t** sqBuff)
{
    *sqBuff = sqBuffer;
    return HcclVmResult::HCCL_SIM_SUCCESS;
}

std::map<uint32_t, uint32_t> jettyId2PiValMap;
HcclVmResult GetPiValByJettyId(uint32_t jettyId, uint32_t* piValue)
{
    *piValue = jettyId2PiValMap[jettyId];
    return HcclVmResult::HCCL_SIM_SUCCESS;
}

HcclVmResult UpdatePiValByJettyId(uint32_t jettyId, uint32_t piValue)
{
    jettyId2PiValMap[jettyId] = piValue;
    return HcclVmResult::HCCL_SIM_SUCCESS;
}

std::map<uint32_t, uint32_t> sqTailMap;
uint32_t GetSqTail(uint32_t sqId) { return sqTailMap[sqId]; }

void UpdateSqTail(uint32_t sqId, uint32_t newTail) { sqTailMap[sqId] = newTail; }

namespace {
    struct CachedVirMemBlock {
        uint64_t devMappedPtr;
        uint64_t devMappedEndPtr;
        uint64_t startPtr;
        uint64_t phyMemId;
    };
    std::mutex g_vmbCacheMtx;
    std::unordered_map<uint64_t, std::vector<CachedVirMemBlock>> g_vmbCache; // deviceId → 按 devMappedPtr 升序区间
    std::unordered_map<uint64_t, uint64_t> g_phyMemOwnerCache;               // phyMemId → 物理属主 device_id

    // 调用方须持有 g_vmbCacheMtx。整设备重载 VMB 活动区间；查询失败时保留旧缓存。
    // 只装 is_freed=0 行（P1 取消运行内 purge 后历史行常驻库中，不再进缓存）：
    // 缓存规模随并发映射数而非历史行数增长，查询身份恒为活动行；活动 DEV 映射
    // 互不重叠（设备进程 mmap/复用区游标均不交叠发放），upper_bound 前驱查找的
    // 不相交区间前提保持成立。
    void RefreshVmbCacheLocked(uint64_t deviceId)
    {
        auto rows = sim::runtime::Db::GetByPred<sim::runtime::VirtualMemBlock>(HcclSim::Storage::And(
            HcclSim::Storage::Eq(&sim::runtime::VirtualMemBlock::device_id, deviceId),
            HcclSim::Storage::Eq(&sim::runtime::VirtualMemBlock::src_type, (uint8_t)sim::runtime::VIR_MEM_TYPE_DEV),
            HcclSim::Storage::Eq(&sim::runtime::VirtualMemBlock::is_freed, uint64_t{0})));
        if (!rows.ok()) {
            return;
        }
        std::vector<CachedVirMemBlock> blocks;
        blocks.reserve(rows->size());
        for (const auto& r : *rows) {
            blocks.push_back({r.dev_mapped_ptr, r.dev_mapped_end_ptr, r.start_ptr, r.phy_mem_id});
        }
        std::sort(blocks.begin(), blocks.end(), [](const CachedVirMemBlock& a, const CachedVirMemBlock& b) {
            return a.devMappedPtr < b.devMappedPtr;
        });
        g_vmbCache[deviceId] = std::move(blocks);
    }
} // namespace

// normal/check-only：按设备和单个地址查所属区间，不访问估算缓存或锁。
// 同址复用时优先返回活动映射；未命中才按原 id 顺序查历史行，供迟到解析使用。
// 数据库错误直接返回，不回退。
static HcclSim::Storage::DbResult<sim::runtime::VirtualMemBlock>
FindDevMappedVirMemByDeviceNormalAndCheckOnly(uint64_t mappedAddress, uint64_t deviceId)
{
    // 活动区间不重叠，按起点倒序查唯一命中项；历史回退保留 id 升序。
    const HcclSim::Storage::Condition<sim::runtime::VirtualMemBlock> activeWhere = HcclSim::Storage::And(
        HcclSim::Storage::Le(&sim::runtime::VirtualMemBlock::dev_mapped_ptr, mappedAddress),
        HcclSim::Storage::Gt(&sim::runtime::VirtualMemBlock::dev_mapped_end_ptr, mappedAddress),
        HcclSim::Storage::Eq(&sim::runtime::VirtualMemBlock::src_type, (uint8_t)sim::runtime::VIR_MEM_TYPE_DEV),
        HcclSim::Storage::Eq(&sim::runtime::VirtualMemBlock::device_id, deviceId),
        HcclSim::Storage::Eq(&sim::runtime::VirtualMemBlock::is_freed, uint64_t{0}));
    auto activeRes = HcclSim::Storage::SelectOne<sim::runtime::VirtualMemBlock>(
        activeWhere, HcclSim::Storage::OrderBy(
                         &sim::runtime::VirtualMemBlock::dev_mapped_ptr, HcclSim::Storage::SortDirection::DESC));
    if (activeRes.ok() || activeRes.code != HcclSim::Storage::DbCode::NOT_FOUND) {
        return activeRes;
    }
    return sim::runtime::Db::GetOneByPred<sim::runtime::VirtualMemBlock>(HcclSim::Storage::And(
        HcclSim::Storage::Le(&sim::runtime::VirtualMemBlock::dev_mapped_ptr, mappedAddress),
        HcclSim::Storage::Gt(&sim::runtime::VirtualMemBlock::dev_mapped_end_ptr, mappedAddress),
        HcclSim::Storage::Eq(&sim::runtime::VirtualMemBlock::src_type, (uint8_t)sim::runtime::VIR_MEM_TYPE_DEV),
        HcclSim::Storage::Eq(&sim::runtime::VirtualMemBlock::device_id, deviceId)));
}

// 只返回原始查询结果：NOT_FOUND/后端错误由调用方按各自业务语义处置
// （翻译函数记日志返回 0；ResolveTaskAddress 原样传播错误码），helper 不吞错、不打日志。
// 性能：VMB 活动区间按 deviceId 进程内缓存（SQE 解析期高频点查，选择规则与
// normal 路径一致，见 FindDevMappedVirMemByDeviceNormalAndCheckOnly 注释）；
// 缓存内未命中地址时回源点查，活动命中则刷新该设备缓存，覆盖运行期新增映射。
static HcclSim::Storage::DbResult<sim::runtime::VirtualMemBlock>
FindDevMappedVirMemByDeviceEstimate(uint64_t mappedAddress, uint64_t deviceId)
{
    {
        std::lock_guard<std::mutex> lock(g_vmbCacheMtx);
        auto it = g_vmbCache.find(deviceId);
        if (it == g_vmbCache.end()) {
            RefreshVmbCacheLocked(deviceId);
            it = g_vmbCache.find(deviceId);
        }
        if (it != g_vmbCache.end()) {
            const auto& blocks = it->second;
            auto ub = std::upper_bound(
                blocks.begin(), blocks.end(), mappedAddress, [](uint64_t addr, const CachedVirMemBlock& b) {
                    return addr < b.devMappedPtr;
                });
            if (ub != blocks.begin()) {
                const auto& blk = *std::prev(ub);
                if (mappedAddress < blk.devMappedEndPtr) {
                    sim::runtime::VirtualMemBlock rec{};
                    rec.dev_mapped_ptr = blk.devMappedPtr;
                    rec.dev_mapped_end_ptr = blk.devMappedEndPtr;
                    rec.start_ptr = blk.startPtr;
                    rec.phy_mem_id = blk.phyMemId;
                    rec.device_id = deviceId;
                    rec.src_type = (uint8_t)sim::runtime::VIR_MEM_TYPE_DEV;
                    return {HcclSim::Storage::DbCode::OK, rec, 1, ""};
                }
            }
        }
    }
    // 缓存未命中：回源点查（运行期新增映射场景），选择规则与 normal/check-only
    // 一致（活动行优先，仅历史行时回退迟到解析）；活动命中才刷新该设备缓存——
    // 缓存只装活动行，历史命中（迟到解析冷路径）不触发整设备重载，重复迟到
    // 查询每次回源，换取缓存身份恒为活动行。缓存条目在本进程不因 Free 失效
    // （无失效通知，仅失配重载；该限制取消 purge 前已存在，见本文件注释）。
    auto res = FindDevMappedVirMemByDeviceNormalAndCheckOnly(mappedAddress, deviceId);
    if (res.ok() && res.value.has_value() && res.value->is_freed == 0) {
        std::lock_guard<std::mutex> lock(g_vmbCacheMtx);
        RefreshVmbCacheLocked(deviceId);
    }
    return res;
}

// estimate 保留原有缓存流程；normal/check-only 直接查询当前地址所属映射。
static HcclSim::Storage::DbResult<sim::runtime::VirtualMemBlock>
FindDevMappedVirMemByDevice(uint64_t mappedAddress, uint64_t deviceId)
{
    if (sim::IsEstimateMode()) {
        return FindDevMappedVirMemByDeviceEstimate(mappedAddress, deviceId);
    }
    return FindDevMappedVirMemByDeviceNormalAndCheckOnly(mappedAddress, deviceId);
}

// AICPU构造Task时任务转换，将本端设备地址(本rank对应host进程申请的)转换为虚拟地址
uint64_t TransLocalAddrToVirtual(uint64_t devAddr)
{
    uint64_t deviceKey = GetCurDeviceKey();
    auto virMemRes = FindDevMappedVirMemByDevice(devAddr, deviceKey);
    if (!virMemRes.ok()) {
        // 地址/实际 deviceKey/commRank/错误码/诊断齐全：现场首错（NOT_FOUND 与
        // 后端错误可区分）；stage=VMB 标明查的是 VirtualMemBlock 阶段
        uint32_t commRank = 0;
        (void)GetCurRankId(&commRank);
        HCCL_VM_ERROR(
            "cannot find virMemRes by devAddr[0x{:x}], stage=VMB, deviceKey[{}], commRank[{}], "
            "code:{:d}, diagnostic:{}",
            devAddr, deviceKey, commRank, static_cast<uint32_t>(virMemRes.code), virMemRes.diagnostic);
        return 0;
    }

    const auto& record = *virMemRes;
    uint64_t diff = devAddr - record.dev_mapped_ptr;
    return record.start_ptr + diff;
}

// AICPU构造Task时任务转换，将对端设备地址转换为虚拟地址。
uint64_t TransRemoteAddrToVirtualByDeviceId(uint64_t devAddr, uint32_t deviceId)
{
    auto virMemRes = FindDevMappedVirMemByDevice(devAddr, deviceId);
    if (!virMemRes.ok()) {
        // deviceId 形参即谓词里的 VirtualMemBlock.device_id（deviceKey 口径），如实记录
        uint32_t commRank = 0;
        (void)GetCurRankId(&commRank);
        HCCL_VM_ERROR(
            "cannot find virMemRes by devAddr[0x{:x}], stage=VMB(remote), vmbDeviceId[{}], "
            "commRank[{}], code:{:d}, diagnostic:{}",
            devAddr, deviceId, commRank, static_cast<uint32_t>(virMemRes.code), virMemRes.diagnostic);
        return 0;
    }

    const auto& record = *virMemRes;
    uint64_t diff = devAddr - record.dev_mapped_ptr;
    return record.start_ptr + diff;
}

uint64_t GetDevMapperAddrByDevAddrImpl(uint64_t devAddr, const char* file, int line)
{
    uint64_t deviceKey = GetCurDeviceKey();
    auto virMemRes = FindDevMappedVirMemByDevice(devAddr, deviceKey);
    if (!virMemRes.ok()) {
        uint32_t commRank = 0;
        (void)GetCurRankId(&commRank);
        HCCL_VM_ERROR(
            "cannot find virMemRes by devAddr[0x{:x}], stage=VMB, deviceKey[{}], commRank[{}], "
            "code:{:d}, diagnostic:{}, called from {}:{}",
            devAddr, deviceKey, commRank, static_cast<uint32_t>(virMemRes.code), virMemRes.diagnostic, file, line);
        return 0;
    }

    // 已经映射过的这里直接取值
    const auto& virtualRecord = *virMemRes;
    if (virtualRecord.is_dev_access == 1) {
        HCCL_VM_INFO("devAddr[0x{:x}] is accessible by CANN on this device, called from {}:{}", devAddr, file, line);
        return devAddr;
    }

    auto phyMemId = virtualRecord.phy_mem_id;
    auto phyMemRes = sim::runtime::Db::GetById<sim::runtime::PhyMemBlock>(phyMemId);
    if (!phyMemRes.ok()) {
        // stage=PhyMem：VMB 已命中、第二段物理块主键读取失败（与 VMB 阶段区分）
        uint32_t commRank = 0;
        (void)GetCurRankId(&commRank);
        HCCL_VM_ERROR(
            "cannot find phyMemRes by phyMemId[{}], stage=PhyMem, deviceKey[{}], commRank[{}], "
            "code:{:d}, diagnostic:{}, called from {}:{}",
            phyMemId, deviceKey, commRank, static_cast<uint32_t>(phyMemRes.code), phyMemRes.diagnostic, file, line);
        return 0;
    }

    std::string memName(phyMemRes.value->name);
    void* devMappedPtr = sim::MemoryManager::GetInstance().AcquireMemByName(memName.c_str());
    if (devMappedPtr == nullptr) {
        HCCL_VM_ERROR("acquire device shm for memName[{}] failed, called from {}:{}", memName, file, line);
        return 0;
    }

    uint64_t offset = devAddr - virtualRecord.dev_mapped_ptr;
    uint64_t result = reinterpret_cast<uint64_t>(devMappedPtr) + offset;
    HCCL_VM_INFO(
        "devAddr[0x{:x}] offset[{}] devMappedPtr[0x{:x}] memName[{}]", devAddr, offset,
        reinterpret_cast<uint64_t>(devMappedPtr), memName);
    return result;
}

HcclSim::Storage::DbResult<TaskAddressResolution>
ResolveTaskAddress(uint64_t mappedAddress, uint64_t mappingDeviceId, uint64_t requiredSize)
{
    using HcclSim::Storage::DbCode;
    // 步骤0：入参防御。Device 主键自增从 1 起，0 是"无当前设备"哨兵
    // （GetCurDeviceKey 失败/未设置时的返回值），不得当作合法映射设备。
    if (mappingDeviceId == 0) {
        return {DbCode::INVALID_ARGUMENT, std::nullopt, 0, "ResolveTaskAddress: mapping device id is not set"};
    }

    // 步骤1：按 (device_id, 区间) 定位 VMB——与本地/远端翻译共用同一谓词，
    // 天然具备单分片条件（启用 PartitionBy(device_id) 后由 S2 定向）。
    auto virMemRes = FindDevMappedVirMemByDevice(mappedAddress, mappingDeviceId);
    if (!virMemRes.ok()) {
        if (HcclSim::g_hcommLevel2Context.active) {
            HcclSim::g_hcommLevel2Context.failed = true;
        }
        return {
            virMemRes.code, std::nullopt, virMemRes.affectedRows,
            virMemRes.diagnostic.empty() ? "ResolveTaskAddress: no device-mapped VirtualMemBlock contains the address" :
                                           virMemRes.diagnostic};
    }

    // 步骤2：由本次命中行计算虚拟地址；不再按虚拟地址二次查询 VMB。
    // 区间语义已保证 dev_mapped_ptr <= mappedAddress < dev_mapped_end_ptr，
    // diff 不会下溢；start_ptr + diff 显式防上溢。
    const auto& record = *virMemRes;
    const uint64_t diff = mappedAddress - record.dev_mapped_ptr;
    if (requiredSize == 0U || requiredSize > record.size - diff) {
        if (HcclSim::g_hcommLevel2Context.active) {
            HcclSim::g_hcommLevel2Context.failed = true;
        }
        return {DbCode::INVALID_ARGUMENT, std::nullopt, 0, "ResolveTaskAddress: range exceeds allocation"};
    }
    if (record.start_ptr > UINT64_MAX - diff) {
        return {DbCode::INVALID_ARGUMENT, std::nullopt, 0, "ResolveTaskAddress: virtual address computation overflows"};
    }

    // 步骤3：用同一行的 phy_mem_id 做 PhyMemBlock 主键读取（S2 主键路由单 shard），
    // 取物理属主设备。映射设备与物理属主可以不同（aclrtMapMem 允许把其他属主的
    // 物理块映射到当前设备的虚拟块），此读取固定保留、不可用 mappingDeviceId
    // 或 VMB.device_id 替换。
    if (record.phy_mem_id == 0) {
        return {
            DbCode::NOT_FOUND, std::nullopt, 0, "ResolveTaskAddress: virtual mem block has no physical association"};
    }
    uint64_t physicalDeviceId = 0;
    if (sim::IsEstimateMode()) {
        // estimate 保留原有物理属主缓存；缓存身份仍来自真实 PhyMemBlock。
        {
            std::lock_guard<std::mutex> lock(g_vmbCacheMtx);
            auto it = g_phyMemOwnerCache.find(record.phy_mem_id);
            if (it != g_phyMemOwnerCache.end()) {
                physicalDeviceId = it->second;
            }
        }
        if (physicalDeviceId == 0) {
            auto phyMemRes = sim::runtime::Db::GetById<sim::runtime::PhyMemBlock>(record.phy_mem_id);
            if (!phyMemRes.ok()) {
                return {phyMemRes.code, std::nullopt, phyMemRes.affectedRows, phyMemRes.diagnostic};
            }
            physicalDeviceId = phyMemRes->device_id;
            std::lock_guard<std::mutex> lock(g_vmbCacheMtx);
            g_phyMemOwnerCache.emplace(record.phy_mem_id, physicalDeviceId);
        }
    } else {
        // normal/check-only 不访问属主缓存或对应锁。
        auto phyMemRes = sim::runtime::Db::GetById<sim::runtime::PhyMemBlock>(record.phy_mem_id);
        if (!phyMemRes.ok()) {
            return {phyMemRes.code, std::nullopt, phyMemRes.affectedRows, phyMemRes.diagnostic};
        }
        physicalDeviceId = phyMemRes->device_id;
    }
    // 目标字段为 uint32：窄化前检查范围；0 属主是未初始化行，不作为有效任务身份。
    if (physicalDeviceId == 0 || physicalDeviceId > UINT32_MAX) {
        return {
            DbCode::INVALID_ARGUMENT, std::nullopt, 0, "ResolveTaskAddress: physical device id is out of uint32 range"};
    }

    // 步骤4：全部成功才返回结果。
    TaskAddressResolution resolution{};
    resolution.virtualAddress = record.start_ptr + diff;
    resolution.physicalDeviceId = static_cast<uint32_t>(physicalDeviceId);
    resolution.mappedEndAddress = record.dev_mapped_ptr + record.size;
    resolution.memoryType = static_cast<uint8_t>(HcclSim::HcommMemoryType::DEVICE);
    return {DbCode::OK, resolution, 0, {}};
}

HcclSim::Storage::DbResult<TaskAddressResolution>
ResolveImportedTaskAddress(uint64_t mappedAddress, uint64_t importerDeviceId)
{
    using HcclSim::Storage::DbCode;
    // 步骤0：入参防御，与 ResolveTaskAddress 同口径（Device 主键自增从 1 起，0 是"无当前设备"哨兵）
    if (importerDeviceId == 0) {
        return {DbCode::INVALID_ARGUMENT, std::nullopt, 0, "ResolveImportedTaskAddress: importer device id is not set"};
    }

    // 步骤1：按 (导入方设备, 地址区间) 命中 IPC 导入映射。
    // 该地址是 aclrtIpcMemImportByKey 返回给 hcomm 的值（= 属主 VMB.dev_mapped_ptr + offset），
    // hcomm 的 P2P(PCIe) 传输把它原样写进 SDMA SQE 的 srcAddr/dstAddr；SDMA SQE 内既无 rmtEid
    // 也无 deviceId，对端身份只能来自这条导入记录。
    auto importRes = sim::runtime::Db::GetOneByPred<sim::runtime::IpcMemImport>(HcclSim::Storage::And(
        HcclSim::Storage::Eq(&sim::runtime::IpcMemImport::importer_device_id, importerDeviceId),
        HcclSim::Storage::Le(&sim::runtime::IpcMemImport::addr_base, mappedAddress),
        HcclSim::Storage::Gt(&sim::runtime::IpcMemImport::addr_end, mappedAddress)));
    if (!importRes.ok()) {
        return {
            importRes.code, std::nullopt, importRes.affectedRows,
            importRes.diagnostic.empty() ? "ResolveImportedTaskAddress: no IPC import mapping contains the address" :
                                           importRes.diagnostic};
    }
    const auto& record = *importRes;

    // 步骤2：换算属主的按卡虚拟编址地址，口径与 ResolveTaskAddress 步骤2 完全一致
    // （virtualAddress = 属主基址 + 区间内偏移），显式防上溢。
    const uint64_t diff = mappedAddress - record.addr_base;
    if (record.start_base > UINT64_MAX - diff) {
        return {
            DbCode::INVALID_ARGUMENT, std::nullopt, 0,
            "ResolveImportedTaskAddress: virtual address computation overflows"};
    }

    // 步骤3：物理属主用导入时的快照（owner_phy_device_id，来源 PhyMemBlock.device_id），
    // 与任务字段 srcDeviceId/dstDeviceId 口径一致；0 属主是未初始化行，不作为有效任务身份。
    if (record.owner_phy_device_id == 0 || record.owner_phy_device_id > UINT32_MAX) {
        return {
            DbCode::INVALID_ARGUMENT, std::nullopt, 0,
            "ResolveImportedTaskAddress: owner physical device id is out of uint32 range"};
    }

    // 步骤4：全部成功才返回结果，不产生零地址/零属主的"有效"结果。
    TaskAddressResolution resolution{};
    resolution.virtualAddress = record.start_base + diff;
    resolution.physicalDeviceId = static_cast<uint32_t>(record.owner_phy_device_id);
    resolution.mappedEndAddress = record.addr_end;
    return {DbCode::OK, resolution, 0, {}};
}

HcclSim::Storage::DbResult<TaskAddressResolution>
ResolveTaskAddressLocalOrImported(uint64_t mappedAddress, uint64_t localDeviceId)
{
    // 先走本设备映射口径：片内/本地搬运与 host 暂存块的地址都落在本设备 VMB 分片内，
    // 命中即返回，保持原有单次查询开销（跨设备只是少数分支）。
    auto localRes = ResolveTaskAddress(mappedAddress, localDeviceId);
    if (localRes.ok()) {
        return localRes;
    }
    // 本设备未命中 → 该地址可能是 P2P(PCIe) 通道导入的对端内存（A5 跨 PCIe switch 组场景）：
    // 改按导入映射解析。返回口径与本地解析一致（virtualAddress + physicalDeviceId），
    // 调用方无需区分来源，srcDeviceId != dstDeviceId 时链路/传输类型自然判为 PCIE+SDMA。
    return ResolveImportedTaskAddress(mappedAddress, localDeviceId);
}

bool GetDeviceIdByIpAddr(const std::string& ipAddr, uint32_t& deviceId)
{
    auto ret = sim::runtime::Db::GetOneByPred<sim::runtime::EndPoint>(
        HcclSim::Storage::Eq(&sim::runtime::EndPoint::ip_addr, std::string(ipAddr.c_str())));
    if (!ret.ok()) {
        HCCL_VM_ERROR("cannot find endpoint by ipAddr[{}]", ipAddr);
        return false;
    }

    deviceId = ret->device_id;
    return true;
}

void UpdateKfcStatus(uint64_t d2hAddr)
{
    if (d2hAddr == 0) {
        HCCL_VM_ERROR("d2hAddr is 0, cannot update kfc status.");
        return;
    }

    uint8_t devDoneStatus = 3;
    constexpr uint32_t headTailCnt = 66;
    constexpr uint32_t headCntOffset = 4088;
    constexpr uint32_t tailCntOffset = 4092;
    *reinterpret_cast<uint8_t*>(d2hAddr) = devDoneStatus;                // 更新设备状态
    *reinterpret_cast<uint32_t*>(d2hAddr + headCntOffset) = headTailCnt; // 更新headCnt
    *reinterpret_cast<uint32_t*>(d2hAddr + tailCntOffset) = headTailCnt; // 更新tailCnt
    HCCL_VM_INFO("update kfc status success.");
}

static int DumpModuleMap(struct dl_phdr_info* info, size_t size, void* data)
{
    int fd = *(int*)data;
    char buf[512];
    const char* name = info->dlpi_name[0] ? info->dlpi_name : "[main]";

    uint64_t vaddr_min = (uint64_t)-1;
    uint64_t vaddr_max = 0;
    for (int i = 0; i < info->dlpi_phnum; i++) {
        if (info->dlpi_phdr[i].p_type != PT_LOAD) {
            continue;
        }
        uint64_t seg_start = info->dlpi_addr + info->dlpi_phdr[i].p_vaddr;
        uint64_t seg_end = seg_start + info->dlpi_phdr[i].p_memsz;
        if (seg_start < vaddr_min) {
            vaddr_min = seg_start;
        }
        if (seg_end > vaddr_max) {
            vaddr_max = seg_end;
        }
    }

    int len = snprintf(
        buf, sizeof(buf), "  0x%016lx-0x%016lx  base=0x%016lx  %s\n", vaddr_min, vaddr_max, (uint64_t)info->dlpi_addr,
        name);
    if (len > 0) {
        write(fd, buf, len);
    }
    return 0;
}

static void DumpCallSites(int fd, void* const* stack_pointers, int nptrs)
{
    char buf[768];
    int len;

    len = snprintf(
        buf, sizeof(buf),
        "\n---- [Call Sites] (call_site = ret_addr - 4, aarch64 instruction size) ----\n"
        "     (addr2line -e <binary> -f -C -p <file_offset>)\n");
    if (len > 0) {
        write(fd, buf, len);
    }

    for (int i = 2; i < nptrs; i++) {
        uint64_t ret_addr = (uint64_t)stack_pointers[i];
        uint64_t call_addr = ret_addr - 4;

        Dl_info info;
        uint64_t base = 0;
        const char* module = "??";
        if (dladdr((void*)call_addr, &info) && info.dli_fname) {
            base = (uint64_t)info.dli_fbase;
            module = info.dli_fname;
        }

        uint64_t call_offset = call_addr - base;

        len = snprintf(
            buf, sizeof(buf), "  #%02d  call_site=0x%016lx  file_offset=0x%lx  base=0x%016lx  %s\n", i, call_addr,
            call_offset, base, module);
        if (len > 0) {
            write(fd, buf, len);
        }
    }
}

// 信号处理函数
void SignalHandler(int signum)
{
    const int MAX_STACK_FRAMES = 64;
    void* stack_pointers[MAX_STACK_FRAMES];

    int fd = open(g_crash_file_name, O_WRONLY | O_CREAT | O_APPEND, 0644);
    if (fd < 0) {
        _exit(1);
    }
    char msg[512] = {0};
    int len = snprintf(msg, sizeof(msg), "\n---- [Crash] Received signal:%d ----\n", signum);
    if (len > 0) {
        write(fd, msg, len);
    }

    int nptrs = backtrace(stack_pointers, MAX_STACK_FRAMES);
    backtrace_symbols_fd(stack_pointers, nptrs, fd);

    DumpCallSites(fd, stack_pointers, nptrs);

    len = snprintf(msg, sizeof(msg), "\n---- [Module Map] (file_offset = runtime_addr - base) ----\n");
    if (len > 0) {
        write(fd, msg, len);
    }
    dl_iterate_phdr(DumpModuleMap, &fd);

    close(fd);
    signal(signum, SIG_DFL);
    _exit(signum);
}

// 注册所有崩溃相关的信号
void RegisterSignalHandler()
{
    pid_t pid = getpid();
    sprintf(g_crash_file_name, "crash_%d.log", pid);
    signal(SIGSEGV, SignalHandler); // 段错误
    signal(SIGABRT, SignalHandler); // Abort (如 assert 失败)
    signal(SIGFPE, SignalHandler);  // 算术溢出/除零
    signal(SIGBUS, SignalHandler);  // 总线错误
    signal(SIGILL, SignalHandler);  // 非法指令
}

bool GetWqebufferByJettyId(uint64_t jettyId, uint64_t& wqeBuffer)
{
    // SQE 携带的 jettyId 是 16 位硬件编号，仅 USER_CTL_NORMAL(AICPU) 模式合法（[5312,9407]，
    // 各模式编号空间按硬件合同不相交，见 sim_capacity_limits.h）。入参在窄化转换前校验，
    // 超出命名空间直接失败。行按（编号, 创建者 pid, 模式）复合定位：设备进程的父进程即
    // 创建该 jetty 的 rank 进程（生命周期合同），owner 失效时查库自然失败、不自动改查其他
    // owner；mode 限定 AICPU，不允许命中同 owner 的 CCU/URMA 行。查询复用 RaJetty 既有
    // Index(jetty_id, pid, dieId) 的 (jetty_id, pid) 前缀，mode 为残余过滤条件。
    if (!HcclSim::IsAicpuJettyHwIdInRange(jettyId)) {
        HCCL_VM_ERROR(
            "jettyId[{}] outside USER_CTL_NORMAL range [{},{}]", jettyId,
            HcclSim::HCCL_VM_AICPU_USER_CTL_JETTY_ID_BEGIN, HcclSim::HCCL_VM_AICPU_USER_CTL_JETTY_ID_END);
        return false;
    }
    auto raJetty = sim::runtime::Db::GetOneByPred<sim::runtime::RaJetty>(HcclSim::Storage::And(
        HcclSim::Storage::Eq(&sim::runtime::RaJetty::jetty_id, static_cast<uint32_t>(jettyId)),
        HcclSim::Storage::Eq(&sim::runtime::RaJetty::pid, static_cast<uint64_t>(getppid())),
        HcclSim::Storage::Eq(&sim::runtime::RaJetty::mode, HcclSim::HCCL_VM_JETTY_MODE_USER_CTL_NORMAL)));
    if (!raJetty.ok()) {
        HCCL_VM_ERROR(
            "RaJetty jettyId:{:d} owner pid:{:d} mode:{:d} not found", jettyId, getppid(),
            HcclSim::HCCL_VM_JETTY_MODE_USER_CTL_NORMAL);
        return false;
    }

    wqeBuffer = raJetty.value->sqBuffer;
    return true;
}

bool GetWqeBufferAndLocalEidByJettyId(
    uint64_t jettyId, uint64_t& wqeBuffer, uint32_t& ringDepth, uint8_t* lcEid, bool& eidResolved)
{
    // 同次解析只读一次 RaJetty，供 WQE、环深和 EID 共用，不跨调用缓存。
    // 返回 false 表示 RaJetty 定位失败；EID 链失败仅令 eidResolved=false。
    eidResolved = false;
    ringDepth = HcclSim::HCCL_VM_UB_SQ_DEPTH_WQEBB_DEFAULT;
    if (!HcclSim::IsAicpuJettyHwIdInRange(jettyId)) {
        HCCL_VM_ERROR(
            "jettyId[{}] outside USER_CTL_NORMAL range [{},{}]", jettyId,
            HcclSim::HCCL_VM_AICPU_USER_CTL_JETTY_ID_BEGIN, HcclSim::HCCL_VM_AICPU_USER_CTL_JETTY_ID_END);
        return false;
    }
    auto raJetty = sim::runtime::Db::GetOneByPred<sim::runtime::RaJetty>(HcclSim::Storage::And(
        HcclSim::Storage::Eq(&sim::runtime::RaJetty::jetty_id, static_cast<uint32_t>(jettyId)),
        HcclSim::Storage::Eq(&sim::runtime::RaJetty::pid, static_cast<uint64_t>(getppid())),
        HcclSim::Storage::Eq(&sim::runtime::RaJetty::mode, HcclSim::HCCL_VM_JETTY_MODE_USER_CTL_NORMAL)));
    if (!raJetty.ok()) {
        HCCL_VM_ERROR(
            "RaJetty jettyId:{:d} owner pid:{:d} mode:{:d} not found", jettyId, getppid(),
            HcclSim::HCCL_VM_JETTY_MODE_USER_CTL_NORMAL);
        return false;
    }

    wqeBuffer = raJetty.value->sqBuffer;
    // 环深合同见 sim_capacity_limits.h：WQEBB 单位、2 的幂、≤ u16 pi 空间；
    // 旧行 sqDepth=0 或非法值回落默认 32768（与桩默认 2MB 缓冲一致）。
    const uint32_t depth = raJetty.value->sqDepth;
    if (depth != 0 && depth <= HcclSim::HCCL_VM_UB_PI_MOD && (depth & (depth - 1)) == 0) {
        ringDepth = depth;
    } else if (depth != 0) {
        HCCL_VM_WARN(
            "RaJetty jettyId:{:d} invalid sqDepth:{:d}, fallback to default {:d}", jettyId, depth,
            HcclSim::HCCL_VM_UB_SQ_DEPTH_WQEBB_DEFAULT);
    }

    auto raCtx = sim::runtime::Db::GetById<sim::runtime::RaContext>(raJetty->ctx_handle);
    if (!raCtx.ok()) {
        HCCL_VM_ERROR("RaContext id:{:d} not found", raJetty->ctx_handle);
        return true;
    }

    auto endPoint = sim::runtime::Db::GetById<sim::runtime::EndPoint>(raCtx->endpoint_id);
    if (!endPoint.ok()) {
        HCCL_VM_ERROR("EndPoint id:{:d} not found", raCtx->endpoint_id);
        return true;
    }

    // EndPoint.eid 按十六进制串字节序入库, 与 ranktable.json 显示序一致;
    // lcEid 保持该序, 与 rmEid(已翻转为同序)直接可比
    (void)memcpy(lcEid, endPoint->eid, HcclSim::URMA_EID_LEN);

    // 打印lcEid字节序, 便于与 EndPoint.eid/rmEid 核对
    HcclSim::Eid localEid{};
    (void)memcpy(localEid.raw, lcEid, HcclSim::URMA_EID_LEN);
    HCCL_VM_INFO("lcEid(ranktable order):{}, jettyId:{:d}", HcclSim::IpAddress(localEid).EidToHexString(), jettyId);
    eidResolved = true;
    return true;
}

static int g_h2dReadFd = -1;
static int g_d2hWriteFd = -1;

void InitPipeFds(int h2dReadFd, int d2hWriteFd)
{
    g_h2dReadFd = h2dReadFd;
    g_d2hWriteFd = d2hWriteFd;
}

int DeviceSendMsg(uint8_t cmd, const void* data, uint32_t dataLen)
{
    if (g_d2hWriteFd < 0) {
        HCCL_VM_ERROR("pipe d2h write fd not initialized.");
        return -1;
    }

    return sim::PipeSendMsg(g_d2hWriteFd, cmd, data, dataLen);
}

int DeviceRecvMsg(uint8_t& outCmd, void* outData, uint32_t maxLen, uint32_t& outLen)
{
    if (g_h2dReadFd < 0) {
        HCCL_VM_ERROR("pipe h2d read fd not initialized.");
        return -1;
    }

    return sim::PipeRecvMsg(g_h2dReadFd, outCmd, outData, maxLen, outLen);
}

static thread_local uint32_t g_lastQuerySqId = 0;

void SetLastQuerySqId(uint32_t sqId) { g_lastQuerySqId = sqId; }

uint32_t GetLastQuerySqId() { return g_lastQuerySqId; }

void SetDpuStreamId(uint32_t deviceId, uint64_t streamId)
{
    auto dpuRet = sim::runtime::Db::GetOneByPred<sim::runtime::DpuDeviceInfo>(
        HcclSim::Storage::Eq(&sim::runtime::DpuDeviceInfo::device_id, deviceId));

    if (dpuRet.ok()) {
        sim::runtime::Db::Update<sim::runtime::DpuDeviceInfo>(
            HcclSim::Storage::Eq(&sim::runtime::DpuDeviceInfo::id, dpuRet->id),
            HcclSim::Storage::Set(&sim::runtime::DpuDeviceInfo::stream_id, streamId));
    } else {
        sim::runtime::DpuDeviceInfo dpuInfo{};
        dpuInfo.device_id = deviceId;
        dpuInfo.stream_id = streamId;
        sim::runtime::Db::Add<sim::runtime::DpuDeviceInfo>(dpuInfo);
    }
}

namespace {
    // host 侧 halHostRegister 经管道登记的 shm 区域(与 host 侧 g_halHostRegTable 对称),
    // 写为管道命令线程, 读为 SQE 解析路径, 线程身份无合同保证, 互斥保护。
    struct HalHostRegion {
        uint64_t srcPtr;
        uint64_t size;
        uint32_t index;
    };
    std::mutex g_halHostRegionsMtx;
    std::vector<HalHostRegion> g_halHostRegions;
} // namespace

void RegisterHalHostRegion(uint64_t srcPtr, uint64_t size, uint32_t index)
{
    std::lock_guard<std::mutex> lock(g_halHostRegionsMtx);
    // 幂等注册: 先清同 srcPtr 旧条目, 防止陈旧条目先命中返回过期 shmIdx
    auto it = std::remove_if(g_halHostRegions.begin(), g_halHostRegions.end(), [srcPtr](const HalHostRegion& r) {
        return r.srcPtr == srcPtr;
    });
    g_halHostRegions.erase(it, g_halHostRegions.end());
    g_halHostRegions.push_back({srcPtr, size, index});
}

uint32_t UnregisterHalHostRegion(uint64_t srcPtr)
{
    std::lock_guard<std::mutex> lock(g_halHostRegionsMtx);
    auto it = std::remove_if(g_halHostRegions.begin(), g_halHostRegions.end(), [srcPtr](const HalHostRegion& r) {
        return r.srcPtr == srcPtr;
    });
    const uint32_t removed = static_cast<uint32_t>(std::distance(it, g_halHostRegions.end()));
    g_halHostRegions.erase(it, g_halHostRegions.end());
    return removed;
}

bool TryResolveShmNotifyAddr(uint64_t addr, uint32_t& outShmIdx, uint64_t& outOffset)
{
    std::lock_guard<std::mutex> lock(g_halHostRegionsMtx);
    for (const auto& region : g_halHostRegions) {
        if (addr >= region.srcPtr && addr < region.srcPtr + region.size) {
            outShmIdx = region.index;
            outOffset = addr - region.srcPtr;
            return true;
        }
    }
    return false;
}

#ifdef __cplusplus
}
#endif
