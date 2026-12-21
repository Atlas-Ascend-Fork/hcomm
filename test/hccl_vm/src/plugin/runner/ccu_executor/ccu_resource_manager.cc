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
 * Description: ccu executor resource manager
 * Author: caiyifan
 */

#include "ccu_resource_manager.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>

#include "ccu_microcode_v1.h"
#include "sim_log.h"
#include "ccu_reduce_operator.h"
#include "operation_data/operation_data_ops.h"
#include "runtime_state/sim_models.h"
#include "runtime_state/db_sim_runner_common.h"
#include "runtime_state/db_sim_runner_ops.h"
#include "storage/table_access.h"
#include "store_sim_shm_memory_common.h"

using namespace std;
using namespace hcomm::CcuRep;

void CcuResourceManager::Reset()
{
    HCCL_VM_DEBUG("Clearing all CCU resource state (KE/XN/MS/simulators)");
    for (size_t rankId = 0; rankId < ccuResData_.v1Res.size(); rankId++) {
        if (ccuResData_.v1Res[rankId] != nullptr) {
            ccuResData_.v1Res[rankId]->Reset();
        }
    }
    for (size_t rankId = 0; rankId < ccuResData_.v2Res.size(); rankId++) {
        if (ccuResData_.v2Res[rankId] != nullptr) {
            ccuResData_.v2Res[rankId]->Reset();
        }
    }
    // 两表清空后待下次 EnsureCcuResource 签名变化重建；Reset 若接入常驻执行循环需另行触发刷新
    {
        std::lock_guard<std::mutex> lock(privateAddrMutex_);
        dfxCounterRanges_.clear();
        devMappedRanges_.clear();
    }
}

void CcuResourceManager::Init(
    int rankId, int rankSize, RunnerCcuVersion version, const std::vector<uint64_t>& ccuResourceBaseAddr,
    const sim::devspec::CcuCaps& caps)
{
    ccuResData_.version = version;
    if (ccuResData_.version == RunnerCcuVersion::CCU_V1) {
        if (static_cast<int>(ccuResData_.v1Res.size()) < rankSize) {
            ccuResData_.v1Res.resize(rankSize);
        }
        ccuResData_.v1Res[rankId] = std::make_unique<CcuResourceV1>(rankId, rankSize, caps);
    } else if (ccuResData_.version == RunnerCcuVersion::CCU_V2) {
        if (static_cast<int>(ccuResData_.v2Res.size()) < rankSize) {
            ccuResData_.v2Res.resize(rankSize);
        }
        ccuResData_.v2Res[rankId] = std::make_unique<CcuResourceV2>(rankId, rankSize, caps);
    } else {
        HCCL_VM_ERROR("ccu version {} not supported", static_cast<int>(ccuResData_.version));
    }
    // ★ per-(rank, die) 存储：原实现 `ccuResourceBaseAddr_ = ccuResourceBaseAddr` 是
    //   last-writer-wins——真实基址 per-rank 唯一，多 device 初始化后只剩最后一个 device 的
    //   基址，其余 rank 的地址反查全部错位（设计文档 §4.5.4 P3）。
    ccuResourceBaseAddr_[rankId] = ccuResourceBaseAddr;
}

void CcuResourceManager::InitInstrInfo(int rankId, int dieId, const CcuInstrData& ccuInstrInfo)
{
    auto version = ccuResData_.version;
    if (version == RunnerCcuVersion::CCU_V1) {
        ccuResData_.v1Res[rankId]->instrSpace_[dieId] = ccuInstrInfo;
    } else if (ccuResData_.version == RunnerCcuVersion::CCU_V2) {
        ccuResData_.v2Res[rankId]->instrSpace_[dieId] = ccuInstrInfo;
    } else {
        HCCL_VM_ERROR("ccu version {} not supported", static_cast<int>(version));
    }
}

bool CcuResourceManager::HasResource(int index) const
{
    if (index < 0) {
        return false;
    }
    auto version = ccuResData_.version;
    if (version == RunnerCcuVersion::CCU_V1) {
        return static_cast<size_t>(index) < ccuResData_.v1Res.size() && ccuResData_.v1Res[index] != nullptr;
    }
    if (version == RunnerCcuVersion::CCU_V2) {
        return static_cast<size_t>(index) < ccuResData_.v2Res.size() && ccuResData_.v2Res[index] != nullptr;
    }
    return false;
}

void CcuResourceManager::InitChannelInfo(int rankId, const RankChannelInfo& channelInfo)
{
    auto version = ccuResData_.version;
    if (version == RunnerCcuVersion::CCU_V1) {
        ccuResData_.v1Res[rankId]->channelId2RmtRankMap_ = channelInfo;
    } else if (ccuResData_.version == RunnerCcuVersion::CCU_V2) {
        ccuResData_.v2Res[rankId]->channelId2RmtRankMap_ = channelInfo;
    } else {
        HCCL_VM_ERROR("ccu version {} not supported", static_cast<int>(version));
    }
}

void CcuResourceManager::AddTaskInfo(int rankId, const HcclTaskMetaData& task)
{
    auto dieId = task.taskData.ccu.dieId;
    if (dieId >= HcclSim::DIE_NUM) {
        HCCL_VM_ERROR("invalid dieId[{}].", dieId);
        return;
    }
    auto version = ccuResData_.version;
    if (version == RunnerCcuVersion::CCU_V1) {
        ccuResData_.v1Res[rankId]->ccuTaskInfos_[dieId] = task.taskData.ccu;
    } else if (ccuResData_.version == RunnerCcuVersion::CCU_V2) {
        ccuResData_.v2Res[rankId]->ccuTaskInfos_[dieId] = task.taskData.ccu;
    } else {
        HCCL_VM_ERROR("ccu version {} not supported", static_cast<int>(version));
    }
}

uint64_t CcuResourceManager::GetSqeArgValue(int rankId, int dieId, uint16_t argId) const
{
    auto version = ccuResData_.version;
    if (version == RunnerCcuVersion::CCU_V1) {
        return ccuResData_.v1Res[rankId]->ccuTaskInfos_[dieId].args[argId];
    } else if (ccuResData_.version == RunnerCcuVersion::CCU_V2) {
        return ccuResData_.v2Res[rankId]->ccuTaskInfos_[dieId].args[argId];
    } else {
        HCCL_VM_ERROR("ccu version {} not supported", static_cast<int>(version));
        return U64_INVALID;
    }
}

uint64_t CcuResourceManager::GetXnValue(int rankId, int dieId, uint16_t xnId) const
{
    // 三层下标自防：rankId 界内且资源非空（HasResource），dieId 界内；
    // 不查则越界 rankId/dieId 会先于 xnId 守卫崩溃（守卫自身的 size() 链同样踩这两层）
    if (rankId < 0 || dieId < 0 || dieId >= HcclSim::DIE_NUM || !HasResource(rankId)) {
        HCCL_VM_ERROR("GetXnValue invalid rankId[{}] or dieId[{}]", rankId, dieId);
        return U64_INVALID;
    }
    auto version = ccuResData_.version;
    if (version == RunnerCcuVersion::CCU_V1) {
        const auto& xn = ccuResData_.v1Res[rankId]->xn_[dieId];
        if (xnId >= xn.size()) {
            HCCL_VM_ERROR("GetXnValue xnId {} out of range (max {})", xnId, xn.size());
            return U64_INVALID;
        }
        return xn[xnId];
    } else if (ccuResData_.version == RunnerCcuVersion::CCU_V2) {
        const auto& xn = ccuResData_.v2Res[rankId]->xn_[dieId];
        if (xnId >= xn.size()) {
            HCCL_VM_ERROR("GetXnValue xnId {} out of range (max {})", xnId, xn.size());
            return U64_INVALID;
        }
        return xn[xnId];
    } else {
        HCCL_VM_ERROR("ccu version {} not supported", static_cast<int>(version));
        return U64_INVALID;
    }
}

uint64_t CcuResourceManager::GetGsaValue(int rankId, int dieId, uint16_t gsaId) const
{
    auto version = ccuResData_.version;
    if (version == RunnerCcuVersion::CCU_V1) {
        if (gsaId >= ccuResData_.v1Res[rankId]->gsa_[dieId].size()) {
            HCCL_VM_ERROR(
                "GetGsaValue gsaId {} out of range (max {})", gsaId, ccuResData_.v1Res[rankId]->gsa_[dieId].size());
            return U64_INVALID;
        }
        return ccuResData_.v1Res[rankId]->gsa_[dieId][gsaId];
    } else if (ccuResData_.version == RunnerCcuVersion::CCU_V2) {
        if (gsaId >= ccuResData_.v2Res[rankId]->gsa_[dieId].size()) {
            HCCL_VM_ERROR(
                "GetGsaValue gsaId {} out of range (max {})", gsaId, ccuResData_.v2Res[rankId]->gsa_[dieId].size());
            return U64_INVALID;
        }
        return ccuResData_.v2Res[rankId]->gsa_[dieId][gsaId];
    } else {
        HCCL_VM_ERROR("ccu version {} not supported", static_cast<int>(version));
        return U64_INVALID;
    }
}

uint16_t CcuResourceManager::GetCkeValue(int rankId, int dieId, uint16_t ckeId) const
{
    auto version = ccuResData_.version;
    if (version == RunnerCcuVersion::CCU_V1) {
        if (ckeId >= ccuResData_.v1Res[rankId]->cke_[dieId].size()) {
            HCCL_VM_ERROR(
                "GetCkeValue ckeId {} out of range (max {})", ckeId, ccuResData_.v1Res[rankId]->cke_[dieId].size());
            return U16_INVALID;
        }
        return ccuResData_.v1Res[rankId]->cke_[dieId][ckeId];
    } else if (ccuResData_.version == RunnerCcuVersion::CCU_V2) {
        if (ckeId >= ccuResData_.v2Res[rankId]->cke_[dieId].size()) {
            HCCL_VM_ERROR(
                "GetCkeValue ckeId {} out of range (max {})", ckeId, ccuResData_.v2Res[rankId]->cke_[dieId].size());
            return U16_INVALID;
        }
        return ccuResData_.v2Res[rankId]->cke_[dieId][ckeId];
    } else {
        HCCL_VM_ERROR("ccu version {} not supported", static_cast<int>(version));
        return U16_INVALID;
    }
}

std::pair<int, int> CcuResourceManager::GetRmtCcu(int rankId, int dieId, uint16_t channelId) const
{
    int rmtRank = S32_INVALID;
    int rmtDie = S32_INVALID;

    if (channelId >= SimCcuV1::MAX_CCU_CHANNEL_NUM) {
        HCCL_VM_ERROR("invalid channelId[{}], max={}", channelId, SimCcuV1::MAX_CCU_CHANNEL_NUM);
        return std::make_pair(S32_INVALID, S32_INVALID);
    }

    auto version = ccuResData_.version;
    if (version == RunnerCcuVersion::CCU_V1) {
        rmtRank = ccuResData_.v1Res[rankId]->channelId2RmtRankMap_[dieId][channelId].rankId;
        rmtDie = ccuResData_.v1Res[rankId]->channelId2RmtRankMap_[dieId][channelId].dieId;
    } else if (ccuResData_.version == RunnerCcuVersion::CCU_V2) {
        rmtRank = ccuResData_.v2Res[rankId]->channelId2RmtRankMap_[dieId][channelId].rankId;
        rmtDie = ccuResData_.v2Res[rankId]->channelId2RmtRankMap_[dieId][channelId].dieId;
    } else {
        HCCL_VM_ERROR("ccu version {} not supported", static_cast<int>(version));
        return std::make_pair(S32_INVALID, S32_INVALID);
    }

    if (dieId >= HcclSim::DIE_NUM || rmtRank == S32_INVALID || rmtDie == S32_INVALID) {
        HCCL_VM_ERROR("get invalid value, dieId{}, rmtRank{}, rmtDie{}", dieId, rmtRank, rmtDie);
        return std::make_pair(S32_INVALID, S32_INVALID);
    }

    return std::make_pair(rmtRank, rmtDie);
}

void CcuResourceManager::UpdateXnValue(int rankId, int dieId, uint16_t xnId, uint64_t value)
{
    auto version = ccuResData_.version;
    if (version == RunnerCcuVersion::CCU_V1) {
        if (xnId >= ccuResData_.v1Res[rankId]->xn_[dieId].size()) {
            HCCL_VM_ERROR(
                "UpdateXnValue xnId {} out of range (max {})", xnId, ccuResData_.v1Res[rankId]->xn_[dieId].size());
            return;
        }
        ccuResData_.v1Res[rankId]->xn_[dieId][xnId] = value;
    } else if (ccuResData_.version == RunnerCcuVersion::CCU_V2) {
        if (xnId >= ccuResData_.v2Res[rankId]->xn_[dieId].size()) {
            HCCL_VM_ERROR(
                "UpdateXnValue xnId {} out of range (max {})", xnId, ccuResData_.v2Res[rankId]->xn_[dieId].size());
            return;
        }
        ccuResData_.v2Res[rankId]->xn_[dieId][xnId] = value;
    } else {
        HCCL_VM_ERROR("ccu version {} not supported", static_cast<int>(version));
    }
}

void CcuResourceManager::UpdateGsaValue(int rankId, int dieId, uint16_t gsaId, uint64_t value)
{
    auto version = ccuResData_.version;
    if (version == RunnerCcuVersion::CCU_V1) {
        if (gsaId >= ccuResData_.v1Res[rankId]->gsa_[dieId].size()) {
            HCCL_VM_ERROR(
                "UpdateGsaValue gsaId {} out of range (max {})", gsaId, ccuResData_.v1Res[rankId]->gsa_[dieId].size());
            return;
        }
        ccuResData_.v1Res[rankId]->gsa_[dieId][gsaId] = value;
    } else if (ccuResData_.version == RunnerCcuVersion::CCU_V2) {
        if (gsaId >= ccuResData_.v2Res[rankId]->gsa_[dieId].size()) {
            HCCL_VM_ERROR(
                "UpdateGsaValue gsaId {} out of range (max {})", gsaId, ccuResData_.v2Res[rankId]->gsa_[dieId].size());
            return;
        }
        ccuResData_.v2Res[rankId]->gsa_[dieId][gsaId] = value;
    } else {
        HCCL_VM_ERROR("ccu version {} not supported", static_cast<int>(version));
    }
}

void CcuResourceManager::UpdateCkeValue(int rankId, int dieId, uint16_t ckeId, uint16_t value)
{
    auto version = ccuResData_.version;
    if (version == RunnerCcuVersion::CCU_V1) {
        if (ckeId >= ccuResData_.v1Res[rankId]->cke_[dieId].size()) {
            HCCL_VM_ERROR(
                "UpdateCkeValue ckeId {} out of range (max {})", ckeId, ccuResData_.v1Res[rankId]->cke_[dieId].size());
            return;
        }
        ccuResData_.v1Res[rankId]->cke_[dieId][ckeId] = value;
    } else if (ccuResData_.version == RunnerCcuVersion::CCU_V2) {
        if (ckeId >= ccuResData_.v2Res[rankId]->cke_[dieId].size()) {
            HCCL_VM_ERROR(
                "UpdateCkeValue ckeId {} out of range (max {})", ckeId, ccuResData_.v2Res[rankId]->cke_[dieId].size());
            return;
        }
        ccuResData_.v2Res[rankId]->cke_[dieId][ckeId] = value;
    } else {
        HCCL_VM_ERROR("ccu version {} not supported", static_cast<int>(version));
    }
}

bool CcuResourceManager::IsDfxCounterRange(uint64_t addr, uint64_t len) const
{
    if (addr == 0 || len == 0 || len > std::numeric_limits<uint64_t>::max() - addr) {
        return false;
    }
    const uint64_t end = addr + len;
    std::lock_guard<std::mutex> lock(privateAddrMutex_);
    for (const auto& range : dfxCounterRanges_) {
        const bool hitDevMapped
            = range.devMappedAddr != 0 && addr >= range.devMappedAddr && end <= range.devMappedAddr + range.size;
        const bool hitVir = range.virAddr != 0 && addr >= range.virAddr && end <= range.virAddr + range.size;
        if (hitDevMapped || hitVir) {
            return true;
        }
    }
    return false;
}

bool CcuResourceManager::TranslateDevMappedAddr(uint64_t addr, uint64_t& virAddr) const
{
    if (addr == 0) {
        return false;
    }
    std::lock_guard<std::mutex> lock(privateAddrMutex_);
    bool found = false;
    for (const auto& range : devMappedRanges_) {
        if (addr < range.devMappedAddr || addr >= range.devMappedAddr + range.size) {
            continue;
        }
        const uint64_t candidate = range.virAddr + (addr - range.devMappedAddr);
        if (found && candidate != virAddr) {
            return false; // 跨 device 映射址重复且结果不同：归属不唯一，放弃（对齐 checker）
        }
        virAddr = candidate;
        found = true;
    }
    return found;
}

void CcuResourceManager::RefreshPrivateAddrTables()
{
    std::vector<DfxCounterRange> counters;
    std::vector<sim::operation::OpMemInfoTab> mems;
    if (sim::operation::QueryAllCounterOpMemInfos(mems) != 0) {
        HCCL_VM_WARN("QueryAllCounterOpMemInfos failed, dfx counter table stays empty");
    }
    for (const auto& mem : mems) {
        uint64_t commId = 0;
        uint32_t rankId = 0;
        uint32_t deviceId = 0;
        if (sim::operation::QueryOpDetailIdentity(mem.opDetailId, commId, rankId, deviceId) != 0) {
            HCCL_VM_WARN("QueryOpDetailIdentity failed, opDetailId={}, skip counter range", mem.opDetailId);
            continue;
        }
        const bool known = std::any_of(counters.begin(), counters.end(), [&](const DfxCounterRange& range) {
            return range.deviceId == deviceId && range.virAddr == mem.counterAddr;
        });
        if (!known) {
            counters.push_back(DfxCounterRange{deviceId, mem.counterAddr, mem.counterDevAddr, mem.counterSize});
        }
    }

    std::vector<DevMappedVirRange> mapped;
    const auto rows = sim::runtime::Db::GetByPred<sim::runtime::VirtualMemBlock>(
        HcclSim::Storage::All<sim::runtime::VirtualMemBlock>());
    if (!rows.ok() || !rows.value.has_value()) {
        HCCL_VM_WARN("RefreshPrivateAddrTables: cannot read VirtualMemBlock, dev-mapped translation disabled");
    } else {
        for (const auto& row : *rows.value) {
            if (row.src_type != static_cast<uint8_t>(sim::runtime::VIR_MEM_TYPE_DEV) || row.is_dev_access == 0
                || row.dev_mapped_ptr == 0 || row.start_ptr == 0 || row.size == 0) {
                continue;
            }
            // is_freed 行保留：销毁只打标不删行，迟到解析仍需命中（对齐 checker ResolveAllDevMappedRanges）
            mapped.push_back(DevMappedVirRange{row.dev_mapped_ptr, row.start_ptr, row.size, row.device_id});
        }
    }

    std::lock_guard<std::mutex> lock(privateAddrMutex_);
    dfxCounterRanges_ = std::move(counters);
    devMappedRanges_ = std::move(mapped);
    HCCL_VM_INFO(
        "Private addr tables refreshed: counterRanges={}, devMappedRanges={}", dfxCounterRanges_.size(),
        devMappedRanges_.size());
}

void* CcuResourceManager::ResolveGmBuf(void* buf, sim::runtime::PhyMemBlock& phyMem)
{
    void* ptr = sim::AcquireDevPtrInNoHostProcess(buf, phyMem);
    if (ptr != nullptr) {
        return ptr;
    }
    uint64_t virAddr = 0;
    if (TranslateDevMappedAddr(reinterpret_cast<uint64_t>(buf), virAddr)) {
        ptr = sim::AcquireDevPtrInNoHostProcess(reinterpret_cast<void*>(virAddr), phyMem);
        if (ptr != nullptr) {
            HCCL_VM_INFO(
                "GM addr translated from dev-mapped to vir, devAddr=0x{:x}, virAddr=0x{:x}",
                reinterpret_cast<uint64_t>(buf), virAddr);
        }
    }
    return ptr;
}

bool CcuResourceManager::TransGmMemToMem(
    void* srcBuf, void* dstBuf, uint64_t length, bool reduceEn, uint16_t reduceOp, uint16_t dataType)
{
    sim::runtime::PhyMemBlock srcPhyMem{};
    auto srcPtr = ResolveGmBuf(srcBuf, srcPhyMem);
    if (srcPtr == nullptr) {
        HCCL_VM_ERROR("Failed to get device address of srcBuf (addr={:x})!", reinterpret_cast<uint64_t>(srcBuf));
        return false;
    }

    sim::runtime::PhyMemBlock dstPhyMem{};
    auto dstPtr = ResolveGmBuf(dstBuf, dstPhyMem);
    if (dstPtr == nullptr) {
        HCCL_VM_ERROR("Failed to get device address of dstBuf (addr={:x})!", reinterpret_cast<uint64_t>(dstBuf));
        sim::ReleaseInNoHostProcess(srcPhyMem);
        return false;
    }

    if (reduceEn) {
        ReduceProcess(srcPtr, dstPtr, length, dataType, reduceOp, ccuResData_.version);
    } else {
        memcpy(dstPtr, srcPtr, length);
    }

    sim::ReleaseInNoHostProcess(srcPhyMem);
    sim::ReleaseInNoHostProcess(dstPhyMem);
    return true;
}

void CcuResourceManager::TransMemToMem(
    void* srcBuf, void* dstBuf, uint64_t length, bool reduceEn, uint16_t reduceOp, uint16_t dataType)
{
    HCCL_VM_DEBUG("srcBuf={}, dstBuf={}, length={}", srcBuf, dstBuf, length);
    if (srcBuf == nullptr) {
        HCCL_VM_ERROR("srcBuf invalid...");
        return;
    }
    if (dstBuf == nullptr) {
        HCCL_VM_ERROR("dstBuf invalid...");
        return;
    }

    const uint64_t srcAddr = reinterpret_cast<uint64_t>(srcBuf);
    const uint64_t dstAddr = reinterpret_cast<uint64_t>(dstBuf);
    // 计数预计先于任何 Acquire：命中按 DFX 语义跳过，CKE 仍由上层 executor 设置
    if (IsDfxCounterRange(srcAddr, length) || IsDfxCounterRange(dstAddr, length)) {
        HCCL_VM_INFO("Skip DFX counter transfer, srcBuf=0x{:x}, dstBuf=0x{:x}, length={}", srcAddr, dstAddr, length);
        return;
    }

    // 保持既有静默语义：失败只留 ERROR 日志，不影响指令执行状态
    (void)TransGmMemToMem(srcBuf, dstBuf, length, reduceEn, reduceOp, dataType);
}

bool CcuResourceManager::IsAddrInCcuResSpace(int rankId, uint32_t dieId, uint64_t addr)
{
    const uint64_t base = BaseAddr(rankId, dieId);
    const auto* space = AddrSpace(rankId);
    if (base == 0 || space == nullptr) {
        return false;
    }
    return space->IsInResourceSpace(base, addr);
}

bool CcuResourceManager::DecodeCcuResSpan(
    int rankId, uint32_t dieId, uint64_t addr, uint64_t length, sim::devspec::CcuResType& type, uint64_t& startId,
    uint64_t& entryCount)
{
    type = sim::devspec::CcuResType::UNKNOWN;
    startId = 0;
    entryCount = 0;
    if (rankId < 0 || dieId >= HcclSim::DIE_NUM || !HasResource(rankId) || length == 0) {
        return false;
    }
    const uint64_t base = BaseAddr(rankId, dieId);
    const auto* space = AddrSpace(rankId);
    if (base == 0 || space == nullptr) {
        return false;
    }
    sim::devspec::CcuResType resType = sim::devspec::CcuResType::UNKNOWN;
    uint64_t id = 0;
    // AddrToResId 内置条目对齐与 id < count 校验，失败已有明细日志
    if (!space->AddrToResId(base, addr, resType, id)) {
        return false;
    }
    // 仅支持 8B 条目的寄存器堆（XN/GSA）：MS 走专用 executor，其余区域不可作为 DMA 端点
    if (resType != sim::devspec::CcuResType::XN && resType != sim::devspec::CcuResType::GSA) {
        HCCL_VM_ERROR(
            "ccu res type [{}] is not a transferable register file, locCcu[{}:{}] addr=[0x{:x}]",
            sim::devspec::CcuResTypeToString(resType), rankId, dieId, addr);
        return false;
    }
    const auto* region = space->Spec().FindRegion(resType);
    if (region == nullptr || region->entrySize != sizeof(uint64_t)) {
        HCCL_VM_ERROR(
            "ccu res type [{}] entry size mismatch, locCcu[{}:{}] addr=[0x{:x}]",
            sim::devspec::CcuResTypeToString(resType), rankId, dieId, addr);
        return false;
    }
    if (length % region->entrySize != 0) {
        HCCL_VM_ERROR(
            "span length [{}] not aligned to entry size [{}], locCcu[{}:{}] addr=[0x{:x}]", length, region->entrySize,
            rankId, dieId, addr);
        return false;
    }
    const uint64_t cnt = length / region->entrySize;
    // AddrToResId 只校验了起始 id，此处补整段跨度上界（对应 Store(varArr, num) 的连续多条目）
    if (id + cnt > region->count) {
        HCCL_VM_ERROR(
            "span exceed region capacity, locCcu[{}:{}] addr=[0x{:x}] id=[{}] cnt=[{}] count=[{}]", rankId, dieId, addr,
            id, cnt, region->count);
        return false;
    }
    type = resType;
    startId = id;
    entryCount = cnt;
    return true;
}

uint64_t CcuResourceManager::ReadCcuResEntry(int rankId, int dieId, sim::devspec::CcuResType type, uint64_t id) const
{
    if (type == sim::devspec::CcuResType::GSA) {
        return GetGsaValue(rankId, dieId, static_cast<uint16_t>(id));
    }
    return GetXnValue(rankId, dieId, static_cast<uint16_t>(id));
}

bool CcuResourceManager::WriteCcuResEntry(
    int rankId, int dieId, sim::devspec::CcuResType type, uint64_t id, uint64_t value)
{
    if (type == sim::devspec::CcuResType::GSA) {
        UpdateGsaValue(rankId, dieId, static_cast<uint16_t>(id), value);
        return true;
    }
    if (type == sim::devspec::CcuResType::XN) {
        UpdateXnValue(rankId, dieId, static_cast<uint16_t>(id), value);
        return true;
    }
    HCCL_VM_ERROR("unsupported ccu res type [{}] to write", sim::devspec::CcuResTypeToString(type));
    return false;
}

bool CcuResourceManager::TransMemToMem(
    int rankId, int dieId, void* srcBuf, void* dstBuf, uint64_t length, bool reduceEn, uint16_t reduceOp,
    uint16_t dataType)
{
    if (srcBuf == nullptr || dstBuf == nullptr) {
        HCCL_VM_ERROR("TransMemToMem invalid param, srcBuf={}, dstBuf={}", srcBuf, dstBuf);
        return false;
    }
    const uint64_t srcAddr = reinterpret_cast<uint64_t>(srcBuf);
    const uint64_t dstAddr = reinterpret_cast<uint64_t>(dstBuf);
    if (IsDfxCounterRange(srcAddr, length) || IsDfxCounterRange(dstAddr, length)) {
        HCCL_VM_INFO("Skip DFX counter transfer, srcBuf=0x{:x}, dstBuf=0x{:x}, length={}", srcAddr, dstAddr, length);
        return true;
    }

    const bool srcIsCcu = IsAddrInCcuResSpace(rankId, dieId, srcAddr);
    const bool dstIsCcu = IsAddrInCcuResSpace(rankId, dieId, dstAddr);
    if (!srcIsCcu && !dstIsCcu) {
        return TransGmMemToMem(srcBuf, dstBuf, length, reduceEn, reduceOp, dataType);
    }
    if (reduceEn) {
        HCCL_VM_ERROR(
            "reduce with ccu res space endpoint is not supported, srcAddr=[0x{:x}] dstAddr=[0x{:x}]", srcAddr, dstAddr);
        return false;
    }
    if (length == 0) {
        return true;
    }

    // 源端取数：CCU 资源段 → 暂存区（按条目读寄存器堆）；GM 端 → 注册表解析
    std::vector<uint64_t> staging{};
    sim::runtime::PhyMemBlock srcPhyMem{};
    void* srcPtr = nullptr;
    sim::devspec::CcuResType srcType = sim::devspec::CcuResType::UNKNOWN;
    uint64_t srcId = 0;
    uint64_t srcCnt = 0;
    if (srcIsCcu) {
        if (!DecodeCcuResSpan(rankId, dieId, srcAddr, length, srcType, srcId, srcCnt)) {
            HCCL_VM_ERROR(
                "src span decode failed, locCcu[{}:{}] addr=[0x{:x}] length=[{}]", rankId, dieId, srcAddr, length);
            return false;
        }
        staging.resize(srcCnt);
        for (uint64_t i = 0; i < srcCnt; i++) {
            staging[i] = ReadCcuResEntry(rankId, dieId, srcType, srcId + i);
        }
        srcPtr = staging.data();
    } else {
        srcPtr = ResolveGmBuf(srcBuf, srcPhyMem);
        if (srcPtr == nullptr) {
            HCCL_VM_ERROR("Failed to get device address of srcBuf (addr={:x})!", srcAddr);
            return false;
        }
    }

    if (dstIsCcu) {
        sim::devspec::CcuResType dstType = sim::devspec::CcuResType::UNKNOWN;
        uint64_t dstId = 0;
        uint64_t dstCnt = 0;
        if (!DecodeCcuResSpan(rankId, dieId, dstAddr, length, dstType, dstId, dstCnt)) {
            HCCL_VM_ERROR(
                "dst span decode failed, locCcu[{}:{}] addr=[0x{:x}] length=[{}]", rankId, dieId, dstAddr, length);
            if (!srcIsCcu) {
                sim::ReleaseInNoHostProcess(srcPhyMem);
            }
            return false;
        }
        // 两端同为 8B 条目区域时条目数必然一致；GM 源端按 length/8 折算后校验
        const uint64_t expectCnt = srcIsCcu ? staging.size() : length / sizeof(uint64_t);
        if (dstCnt != expectCnt) {
            HCCL_VM_ERROR(
                "entry count mismatch, srcCnt=[{}] dstCnt=[{}], locCcu[{}:{}] srcAddr=[0x{:x}] dstAddr=[0x{:x}]",
                expectCnt, dstCnt, rankId, dieId, srcAddr, dstAddr);
            if (!srcIsCcu) {
                sim::ReleaseInNoHostProcess(srcPhyMem);
            }
            return false;
        }
        if (!srcIsCcu) {
            staging.resize(expectCnt);
            memcpy(staging.data(), srcPtr, length);
            sim::ReleaseInNoHostProcess(srcPhyMem);
        }
        for (uint64_t i = 0; i < dstCnt; i++) {
            if (!WriteCcuResEntry(rankId, dieId, dstType, dstId + i, staging[i])) {
                return false;
            }
        }
        return true;
    }

    sim::runtime::PhyMemBlock dstPhyMem{};
    auto dstPtr = ResolveGmBuf(dstBuf, dstPhyMem);
    if (dstPtr == nullptr) {
        HCCL_VM_ERROR("Failed to get device address of dstBuf (addr={:x})!", dstAddr);
        if (!srcIsCcu) {
            sim::ReleaseInNoHostProcess(srcPhyMem);
        }
        return false;
    }
    memcpy(dstPtr, srcPtr, length);
    sim::ReleaseInNoHostProcess(dstPhyMem);
    if (!srcIsCcu) {
        sim::ReleaseInNoHostProcess(srcPhyMem);
    }
    return true;
}

void CcuResourceManager::TransMSToMS(
    int srcRank, int srcDie, int dstRank, int dstDie, uint16_t srcMsId, uint16_t dstMsId, uint16_t length)
{
    memcpy(GetMsAddr(dstRank, dstDie, dstMsId), GetMsAddr(srcRank, srcDie, srcMsId), length);
}

bool CcuResourceManager::TransMSToMem(int rankId, int dieId, uint16_t msId, void* buf, uint16_t length)
{
    if (buf == nullptr) {
        HCCL_VM_ERROR("param invalid...");
        return false;
    }

    sim::runtime::PhyMemBlock dstPhyMem{};
    auto dstAddr = sim::AcquireDevPtrInNoHostProcess((void*)buf, dstPhyMem);
    if (dstAddr == nullptr) {
        HCCL_VM_ERROR("Failed to get device address of buf (addr={:x})!", reinterpret_cast<uintptr_t>(buf));
        return false;
    }

    memcpy(dstAddr, GetMsAddr(rankId, dieId, msId), length);

    sim::ReleaseInNoHostProcess(dstPhyMem);
    return true;
}

bool CcuResourceManager::TransMemToXn(int rankId, int dieId, uint16_t xnId, uint64_t buf, uint16_t length)
{
    sim::runtime::PhyMemBlock srcPhyMem{};
    auto srcAddr = sim::AcquireDevPtrInNoHostProcess((void*)buf, srcPhyMem);
    if (srcAddr == nullptr) {
        HCCL_VM_ERROR("Failed to get device address of buf (addr={:x})!", buf);
        return false;
    }
    auto dstAddr = GetXnAddr(rankId, dieId, xnId);
    if (dstAddr == nullptr) {
        sim::ReleaseInNoHostProcess(srcPhyMem);
        return false;
    }
    memcpy(dstAddr, srcAddr, length);

    sim::ReleaseInNoHostProcess(srcPhyMem);
    return true;
}

bool CcuResourceManager::TransXnToMem(int rankId, int dieId, uint16_t xnId, uint64_t buf, uint16_t length)
{
    sim::runtime::PhyMemBlock dstPhyMem{};
    auto dstAddr = sim::AcquireDevPtrInNoHostProcess((void*)buf, dstPhyMem);
    if (dstAddr == nullptr) {
        HCCL_VM_ERROR("Failed to get device address of buf (addr={:x})!", buf);
        return false;
    }
    auto srcAddr = GetXnAddr(rankId, dieId, xnId);
    if (srcAddr == nullptr) {
        sim::ReleaseInNoHostProcess(dstPhyMem);
        return false;
    }
    memcpy(dstAddr, srcAddr, length);

    sim::ReleaseInNoHostProcess(dstPhyMem);
    return true;
}

bool CcuResourceManager::TransMemToMS(int rankId, int dieId, uint16_t msId, void* buf, uint16_t length)
{
    if (buf == nullptr) {
        HCCL_VM_ERROR("param invalid...");
        return false;
    }

    sim::runtime::PhyMemBlock srcPhyMem{};
    auto srcAddr = sim::AcquireDevPtrInNoHostProcess((void*)buf, srcPhyMem);
    if (srcAddr == nullptr) {
        HCCL_VM_ERROR("Failed to get device address of buf (addr={:x})!", reinterpret_cast<uintptr_t>(buf));
        return false;
    }
    memcpy(GetMsAddr(rankId, dieId, msId), srcAddr, length);

    sim::ReleaseInNoHostProcess(srcPhyMem);
    return true;
}

char* CcuResourceManager::GetMsAddr(int rankId, int dieId, uint16_t msId) const
{
    auto version = ccuResData_.version;
    uint32_t offset = static_cast<uint32_t>(msId) * HcclSim::BYTE_NUM_4K; // 一个MS容量为4KB
    if (version == RunnerCcuVersion::CCU_V1) {
        return (ccuResData_.v1Res[rankId]->ms_[dieId].data() + offset);
    } else if (ccuResData_.version == RunnerCcuVersion::CCU_V2) {
        return (ccuResData_.v2Res[rankId]->ms_[dieId].data() + offset);
    } else {
        HCCL_VM_ERROR("ccu version {} not supported", static_cast<int>(version));
        return nullptr;
    }
}

uint64_t* CcuResourceManager::GetXnAddr(int rankId, int dieId, uint16_t xnId) const
{
    // 三层下标自防：rankId 界内且资源非空（HasResource），dieId 界内，xnId 界内；
    // xn_ 为 vector<uint64_t>（entry_size=8），指针算术已按 8 字节缩放，直接以 xnId 为元素下标
    if (rankId < 0 || dieId < 0 || dieId >= HcclSim::DIE_NUM || !HasResource(rankId)) {
        HCCL_VM_ERROR("GetXnAddr invalid rankId[{}] or dieId[{}]", rankId, dieId);
        return nullptr;
    }
    auto version = ccuResData_.version;
    if (version == RunnerCcuVersion::CCU_V1) {
        auto& xn = ccuResData_.v1Res[rankId]->xn_[dieId];
        if (xnId >= xn.size()) {
            HCCL_VM_ERROR("GetXnAddr xnId {} out of range (max {})", xnId, xn.size());
            return nullptr;
        }
        return xn.data() + xnId;
    } else if (ccuResData_.version == RunnerCcuVersion::CCU_V2) {
        auto& xn = ccuResData_.v2Res[rankId]->xn_[dieId];
        if (xnId >= xn.size()) {
            HCCL_VM_ERROR("GetXnAddr xnId {} out of range (max {})", xnId, xn.size());
            return nullptr;
        }
        return xn.data() + xnId;
    } else {
        HCCL_VM_ERROR("ccu version {} not supported", static_cast<int>(version));
        return nullptr;
    }
}

namespace {
/**
 * CcuComponerntType（runner/checker 对外枚举）⟷ devspec::CcuResType（device 规格区域类型）。
 *
 * ★ 地址↔id 的区偏移/步长/容量/MS 几何全部由 CcuAddressSpace 按 device 规格提供，
 *   此处仅做类型标签映射——取代原 XN_*_ADDR_A6 / CCU_MS_START_ADDR / MS_INTERLEAVE_NUM
 *   等字面量常量块与 findBaseAddr/findTypeByAddr/findBaseSize 三份手写转换
 *   （设计文档 §2.3/§2.4/§2.5、§4.5.4：改为持有 CcuAddressSpace）。
 */
sim::devspec::CcuResType ToResType(CcuComponerntType type)
{
    switch (type) {
        case CcuComponerntType::XN_A6:
            return sim::devspec::CcuResType::XN;
        case CcuComponerntType::CKE_A6:
            return sim::devspec::CcuResType::CKE;
        case CcuComponerntType::PFE_A6:
            return sim::devspec::CcuResType::PFE;
        case CcuComponerntType::CHANNEL_A6:
            return sim::devspec::CcuResType::CHANNEL;
        case CcuComponerntType::JETTY_A6:
            return sim::devspec::CcuResType::JETTY;
        case CcuComponerntType::MISSION_A6:
            return sim::devspec::CcuResType::MISSION;
        case CcuComponerntType::LOOP_A6:
            return sim::devspec::CcuResType::LOOP;
        default:
            return sim::devspec::CcuResType::UNKNOWN;
    }
}

CcuComponerntType ToComponentType(sim::devspec::CcuResType type)
{
    switch (type) {
        case sim::devspec::CcuResType::XN:
            return CcuComponerntType::XN_A6;
        case sim::devspec::CcuResType::CKE:
            return CcuComponerntType::CKE_A6;
        case sim::devspec::CcuResType::PFE:
            return CcuComponerntType::PFE_A6;
        case sim::devspec::CcuResType::CHANNEL:
            return CcuComponerntType::CHANNEL_A6;
        case sim::devspec::CcuResType::JETTY:
            return CcuComponerntType::JETTY_A6;
        case sim::devspec::CcuResType::MISSION:
            return CcuComponerntType::MISSION_A6;
        case sim::devspec::CcuResType::LOOP:
            return CcuComponerntType::LOOP_A6;
        default:
            return CcuComponerntType::UNKNOWN;
    }
}
} // namespace

uint64_t CcuResourceManager::BaseAddr(int rankId, uint32_t dieId) const
{
    const auto it = ccuResourceBaseAddr_.find(rankId);
    if (it == ccuResourceBaseAddr_.end() || dieId >= it->second.size()) {
        HCCL_VM_ERROR("ccu base addr not initialized, rankId=[{}] dieId=[{}]", rankId, dieId);
        return 0;
    }
    return it->second[dieId];
}

const sim::devspec::CcuAddressSpace* CcuResourceManager::AddrSpace(int rankId)
{
    const auto cached = addrSpaces_.find(rankId);
    if (cached != addrSpaces_.end()) {
        return cached->second.get();
    }
    const auto* spec = sim::runtime::GetDeviceSpec(static_cast<uint64_t>(rankId));
    if (spec == nullptr) {
        HCCL_VM_ERROR("resolve device spec failed, rankId=[{}]", rankId);
        return nullptr;
    }
    auto space = std::make_unique<sim::devspec::CcuAddressSpace>(*spec);
    const auto* raw = space.get();
    addrSpaces_.emplace(rankId, std::move(space));
    return raw;
}

bool CcuResourceManager::GetMSIdByAddr(int rankId, uint32_t dieId, uint64_t addr, uint16_t& msId)
{
    const uint64_t base = BaseAddr(rankId, dieId);
    const auto* space = AddrSpace(rankId);
    if (base == 0 || space == nullptr) {
        return false;
    }
    uint32_t id = 0;
    if (!space->MsAddrToId(base, addr, id) || id > UINT16_MAX) {
        HCCL_VM_ERROR("ms addr decode failed, rankId=[{}] dieId=[{}] addr=[0x{:x}]", rankId, dieId, addr);
        return false;
    }
    msId = static_cast<uint16_t>(id);
    return true;
}

bool CcuResourceManager::GetXnAndTypeIdByAddr(
    int rankId, uint32_t dieId, uint64_t xnAddr, CcuComponerntType& type, uint16_t& xnId)
{
    type = CcuComponerntType::UNKNOWN;
    const uint64_t base = BaseAddr(rankId, dieId);
    const auto* space = AddrSpace(rankId);
    if (base == 0 || space == nullptr) {
        return false;
    }
    sim::devspec::CcuResType resType = sim::devspec::CcuResType::UNKNOWN;
    uint64_t id = 0;
    if (!space->AddrToResId(base, xnAddr, resType, id)) {
        HCCL_VM_ERROR("unknown type, rankId=[{}] dieId=[{}] addr=[0x{:x}] base=[0x{:x}]", rankId, dieId, xnAddr, base);
        return false;
    }
    if (id > UINT16_MAX) {
        HCCL_VM_ERROR("res id out of range, addr=[0x{:x}] id=[{}], max=[{}]", xnAddr, id, UINT16_MAX);
        return false;
    }
    type = ToComponentType(resType);
    xnId = static_cast<uint16_t>(id);
    return true;
}

bool CcuResourceManager::GetXnIdByAddr(
    int rankId, uint32_t dieId, CcuComponerntType type, uint64_t xnAddr, uint16_t& xnId)
{
    const uint64_t base = BaseAddr(rankId, dieId);
    const auto* space = AddrSpace(rankId);
    if (base == 0 || space == nullptr) {
        return false;
    }
    uint64_t id = 0;
    // ★ 带上界校验（AddrToIdOfType 内置 id < count），修掉原 "需要判断界限 todo"（P10）。
    if (!space->AddrToIdOfType(base, ToResType(type), xnAddr, id) || id > UINT16_MAX) {
        HCCL_VM_ERROR(
            "addr not in region, rankId=[{}] dieId=[{}] type=[{}] addr=[0x{:x}]", rankId, dieId, static_cast<int>(type),
            xnAddr);
        return false;
    }
    xnId = static_cast<uint16_t>(id);
    return true;
}

bool CcuResourceManager::GetAddrByXnId(
    int rankId, uint32_t dieId, CcuComponerntType type, uint16_t xnId, uint64_t& xnAddr)
{
    const uint64_t base = BaseAddr(rankId, dieId);
    const auto* space = AddrSpace(rankId);
    if (base == 0 || space == nullptr) {
        return false;
    }
    if (!space->ResIdToAddr(base, ToResType(type), xnId, xnAddr)) {
        HCCL_VM_ERROR(
            "id out of region, rankId=[{}] dieId=[{}] type=[{}] id=[{}]", rankId, dieId, static_cast<int>(type), xnId);
        return false;
    }
    return true;
}

uint16_t CcuResourceManager::GetInstrCnt(int rankId, int dieId) const
{
    auto version = ccuResData_.version;
    if (version == RunnerCcuVersion::CCU_V1) {
        return ccuResData_.v1Res[rankId]->instrSpace_[dieId].instrCnt;
    } else if (ccuResData_.version == RunnerCcuVersion::CCU_V2) {
        return ccuResData_.v2Res[rankId]->instrSpace_[dieId].instrCnt;
    } else {
        HCCL_VM_ERROR("ccu version {} not supported", static_cast<int>(version));
        return U16_INVALID;
    }
}

std::vector<hcomm::CcuRep::CcuInstr> CcuResourceManager::GetInstrData(int rankId, int dieId) const
{
    auto version = ccuResData_.version;
    if (version == RunnerCcuVersion::CCU_V1) {
        return ccuResData_.v1Res[rankId]->instrSpace_[dieId].instrData;
    } else if (ccuResData_.version == RunnerCcuVersion::CCU_V2) {
        return ccuResData_.v2Res[rankId]->instrSpace_[dieId].instrData;
    } else {
        HCCL_VM_ERROR("ccu version {} not supported", static_cast<int>(version));
        return {};
    }
}

std::string CcuResourceManager::GetInstrDescribe(int rankId, int dieId, int instrId) const
{
#ifndef DEVICE_STUB
    auto version = ccuResData_.version;
    if (version == RunnerCcuVersion::CCU_V1) {
        // return hcomm::CcuRep::ParseInstr(&(ccuResData_.v1Res[rankId]->instrSpace_[dieId].instrData[instrId]));
    } else if (ccuResData_.version == RunnerCcuVersion::CCU_V2) {
        // return hcomm::CcuRep::ParseInstr(&(ccuResData_.v2Res[rankId]->instrSpace_[dieId].instrData[instrId]));
    } else {
        HCCL_VM_ERROR("ccu version {} not supported", static_cast<int>(version));
        return "";
    }
#endif
    return "";
}

std::shared_ptr<CcuSimulator>
CcuResourceManager::InitSimulator(int rankId, int dieId, uint16_t instrStartId, uint16_t endInstrId, uint16_t instCnt)
{
    if (dieId < 0 || dieId >= HcclSim::DIE_NUM || !HasResource(rankId)) {
        HCCL_VM_ERROR("invalid CCU simulator resource: rankId={}, dieId={}", rankId, dieId);
        return nullptr;
    }
    auto version = ccuResData_.version;
    if (version == RunnerCcuVersion::CCU_V1) {
        if (ccuResData_.v1Res[rankId]->simulators_[dieId] == nullptr) {
            ccuResData_.v1Res[rankId]->simulators_[dieId]
                = std::make_shared<CcuSimulator>(rankId, dieId, instrStartId, endInstrId, instCnt, version);
            return ccuResData_.v1Res[rankId]->simulators_[dieId];
        } else {
            ccuResData_.v1Res[rankId]->simulators_[dieId]->Init(instrStartId, endInstrId, instCnt, version);
            return ccuResData_.v1Res[rankId]->simulators_[dieId];
        }
    } else if (version == RunnerCcuVersion::CCU_V2) {
        if (ccuResData_.v2Res[rankId]->simulators_[dieId] == nullptr) {
            ccuResData_.v2Res[rankId]->simulators_[dieId]
                = std::make_shared<CcuSimulator>(rankId, dieId, instrStartId, endInstrId, instCnt, version);
            return ccuResData_.v2Res[rankId]->simulators_[dieId];
        } else {
            ccuResData_.v2Res[rankId]->simulators_[dieId]->Init(instrStartId, endInstrId, instCnt, version);
            return ccuResData_.v2Res[rankId]->simulators_[dieId];
        }
    } else {
        HCCL_VM_ERROR("ccu version {} not supported", static_cast<int>(version));
        return nullptr;
    }
}

void CcuResourceManager::DumpCcuInstructions(int rankId) const
{
    if (!enableDump_) {
        return;
    }
#ifndef DEVICE_STUB
    for (uint32_t dieId = 0; dieId < HcclSim::DIE_NUM; dieId++) {
        HCCL_VM_DEBUG("print ccu instructions start: rank[{}], dieId[{}]", rankId, dieId);
        auto instrInfoCnt = GetInstrCnt(rankId, dieId);
        HCCL_VM_DEBUG("rankId=[{}], dieId=[{}], instrCnt=[{}]", rankId, dieId, instrInfoCnt);

        for (uint32_t i = 0; i < instrInfoCnt; i++) {
            HCCL_VM_TRACE("ccu instruction info: {}: {}", i, GetInstrDescribe(rankId, dieId, i));
        }
        HCCL_VM_DEBUG("print ccu instructions end: rank[{}], dieId[{}]", rankId, dieId);
    }
#endif
}

void CcuResourceManager::DumpCcuXnResouceInfo(int rankId) const
{
    for (uint32_t dieId = 0; dieId < HcclSim::DIE_NUM; dieId++) {
        HCCL_VM_DEBUG("All CCU XN Resouce Info Start: rank[{}], dieId[{}]", rankId, dieId);
        HCCL_VM_DEBUG("DieId[{}] XN Resouce Info Start", dieId);
        size_t xnCount = 0;
        if (ccuResData_.version == RunnerCcuVersion::CCU_V1) {
            xnCount = ccuResData_.v1Res[rankId]->xn_[dieId].size();
        } else if (ccuResData_.version == RunnerCcuVersion::CCU_V2) {
            xnCount = ccuResData_.v2Res[rankId]->xn_[dieId].size();
        }
        for (uint32_t xnId = 0; xnId < xnCount; xnId++) {
            auto xnValue = GetXnValue(rankId, dieId, xnId);
            if (xnValue != 0) {
                HCCL_VM_TRACE("[XN: Id = {}, Value = {:x}]", xnId, xnValue);
            }
        }
        HCCL_VM_DEBUG("DieId[{}] XN Resouce Info End", dieId);
        HCCL_VM_DEBUG("All CCU XN Resouce Info End: rank[{}], dieId[{}]", rankId, dieId);
    }
}

void CcuResourceManager::DumpCcuGsaResouceInfo(int rankId) const
{
    for (uint32_t dieId = 0; dieId < HcclSim::DIE_NUM; dieId++) {
        HCCL_VM_DEBUG("All CCU GSA Resouce Info Start: rank[{}], dieId[{}]", rankId, dieId);
        HCCL_VM_DEBUG("DieId[{}] GSA Resouce Info Start", dieId);
        size_t gsaCount = 0;
        if (ccuResData_.version == RunnerCcuVersion::CCU_V1) {
            gsaCount = ccuResData_.v1Res[rankId]->gsa_[dieId].size();
        } else if (ccuResData_.version == RunnerCcuVersion::CCU_V2) {
            gsaCount = ccuResData_.v2Res[rankId]->gsa_[dieId].size();
        }
        for (uint32_t gsaId = 0; gsaId < gsaCount; gsaId++) {
            auto gsaValue = GetGsaValue(rankId, dieId, gsaId);
            if (gsaValue != 0) {
                HCCL_VM_TRACE("[GSA: Id = {}, Value = {:x}]", gsaId, gsaValue);
            }
        }
        HCCL_VM_DEBUG("DieId[{}] GSA Resouce Info End", dieId);
        HCCL_VM_DEBUG("All CCU GSA Resouce Info End: rank[{}], dieId[{}]", rankId, dieId);
    }
}

void CcuResourceManager::DumpCcuCkeResouceInfo(int rankId) const
{
    for (uint32_t dieId = 0; dieId < HcclSim::DIE_NUM; dieId++) {
        HCCL_VM_DEBUG("All CCU CKE Resouce Info Start: rank[{}], dieId[{}]", rankId, dieId);
        HCCL_VM_DEBUG("DieId[{}] CKE Resouce Info Start", dieId);
        size_t ckeCount = 0;
        if (ccuResData_.version == RunnerCcuVersion::CCU_V1) {
            ckeCount = ccuResData_.v1Res[rankId]->cke_[dieId].size();
        } else if (ccuResData_.version == RunnerCcuVersion::CCU_V2) {
            ckeCount = ccuResData_.v2Res[rankId]->cke_[dieId].size();
        }
        for (uint32_t ckeId = 0; ckeId < ckeCount; ckeId++) {
            auto ckeValue = GetCkeValue(rankId, dieId, ckeId);
            if (ckeValue != 0) {
                HCCL_VM_TRACE("[CKE: Id = {}, Value = {:x}]", ckeId, ckeValue);
            }
        }
        HCCL_VM_DEBUG("DieId[{}] CKE Resouce Info End", dieId);
        HCCL_VM_DEBUG("All CCU CKE Resouce Info End: rank[{}], dieId[{}]", rankId, dieId);
    }
}

void CcuResourceManager::DumpCcuChannelResouceInfo(int rankId) const
{
    for (int dieId = 0; dieId < HcclSim::DIE_NUM; dieId++) {
        HCCL_VM_DEBUG(
            "All CCU CHANNEL Resouce Info Start: rank[{}], "
            "dieId[{}]",
            rankId, dieId);
        HCCL_VM_DEBUG("DieId[{}] CHANNEL Resouce Info Start", dieId);
        for (uint32_t chId = 0; chId < SimCcuV1::MAX_CCU_CHANNEL_NUM; chId++) {
            auto rmtCcu = GetRmtCcu(rankId, dieId, chId);
            if (rmtCcu.first != S32_INVALID && rmtCcu.second != S32_INVALID) {
                HCCL_VM_TRACE(
                    "[CHANNEL: Id = {}, Local[{}:{}] -> Remote[{}:{}]]", chId, rankId, dieId, rmtCcu.first,
                    rmtCcu.second);
            }
        }
        HCCL_VM_DEBUG("DieId[{}] CHANNEL Resouce Info End", dieId);
        HCCL_VM_DEBUG(
            "All CCU CHANNEL Resouce Info End: rank[{}], "
            "dieId[{}]",
            rankId, dieId);
    }
}

void CcuResourceManager::DumpChannelId2RmtRank(int rankId, int dieId) const
{
    if (!enableDump_) {
        return;
    }

    auto version = ccuResData_.version;
    for (uint32_t i = 0; i < SimCcuV1::MAX_CCU_CHANNEL_NUM; i++) {
        auto rmtCcu = GetRmtCcu(rankId, dieId, i);
        if (rmtCcu.first == INT32_MAX || rmtCcu.second == INT32_MAX) {
            continue;
        }
        HCCL_VM_DEBUG("channelId[{}], ccu[{}:{} --> {}:{}]", i, rankId, dieId, rmtCcu.first, rmtCcu.second);
    }
}

void CcuResourceManager::DumpCcuAllResouceInfo(int rankId) const
{
    DumpCcuXnResouceInfo(rankId);
    DumpCcuGsaResouceInfo(rankId);
    DumpCcuCkeResouceInfo(rankId);
    DumpCcuChannelResouceInfo(rankId);
}
