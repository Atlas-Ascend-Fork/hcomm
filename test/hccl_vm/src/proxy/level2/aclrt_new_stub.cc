/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// 日志染色: 模块 tag (须在 include sim_log.h 之前)
#define HCCL_VM_MODULE "NEW_STUB"

#include <atomic>
#include <cstdint>
#include <iostream>
#include <map>
#include <unistd.h>
#include <vector>

#include "acl/acl_base.h"
#include "acl/acl_rt.h"
#include "ascend_hal.h"
#include "atrace_types.h"
#include "dtype_common.h"
#include <cstring>
#include "sim_log.h"
#include "rts_device.h"
#include "sim_capacity_limits.h"
#include "device_spec/ccu_address_space.h"
#include "runtime_state/sim_models.h"
#include "runtime_state/db_sim_runner_common.h"
#include "runtime_state/db_sim_runner_ops.h"
#include "storage/table_access.h"
#include "store_sim_memory_manager.h"
#include <cstdlib>
#include <mutex>
#include <string>

namespace {
bool EnsureNotifyRegister(uint64_t address, uint32_t size)
{
    // Runtime exposes an MMIO address, not ordinary process memory. Give that
    // register shared backing so a real southbound READ is executed by Runner.
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);
    const auto device = sim::runtime::GetCurrDeviceKey();
    if (device == 0U) {
        return false;
    }
    auto existing = sim::runtime::Db::GetOneByPred<sim::runtime::VirtualMemBlock>(HcclSim::Storage::And(
        HcclSim::Storage::Eq(&sim::runtime::VirtualMemBlock::device_id, device),
        HcclSim::Storage::Eq(&sim::runtime::VirtualMemBlock::dev_mapped_ptr, address)));
    if (existing.ok()) {
        return existing->size == size;
    }
    if (existing.code != HcclSim::Storage::DbCode::NOT_FOUND) {
        return false;
    }
    const std::string name
        = "NOTIFY_REG_" + std::to_string(getpid()) + "_" + std::to_string(device) + "_" + std::to_string(address);
    void* backing = sim::MemoryManager::GetInstance().AllocMemByName(name.c_str(), size);
    if (backing == nullptr) {
        return false;
    }
    std::memset(backing, 0, size);
    sim::runtime::PhyMemBlock physical{};
    physical.device_id = device;
    physical.size = size;
    physical.ref_count = 1U;
    if (name.size() >= sizeof(physical.name)) {
        sim::MemoryManager::GetInstance().FreeMemByName(name.c_str());
        return false;
    }
    std::memcpy(physical.name, name.c_str(), name.size() + 1U);
    auto inserted = sim::runtime::Db::Add<sim::runtime::PhyMemBlock>(physical);
    if (!inserted.ok() || !inserted.value.has_value()) {
        sim::MemoryManager::GetInstance().FreeMemByName(name.c_str());
        return false;
    }
    sim::runtime::VirtualMemBlock memory{};
    memory.start_ptr = address;
    memory.dev_mapped_ptr = address;
    memory.host_ptr = reinterpret_cast<uint64_t>(backing);
    memory.size = size;
    memory.device_id = device;
    memory.phy_mem_id = inserted.value->value;
    memory.owner_pid = static_cast<uint64_t>(getpid());
    memory.src_type = static_cast<uint8_t>(sim::runtime::VIR_MEM_TYPE_DEV);
    auto mapped = sim::runtime::Db::Add<sim::runtime::VirtualMemBlock>(memory);
    if (!mapped.ok()) {
        (void)sim::runtime::Db::Delete<sim::runtime::PhyMemBlock>(
            HcclSim::Storage::Eq(&sim::runtime::PhyMemBlock::id, memory.phy_mem_id));
        sim::MemoryManager::GetInstance().FreeMemByName(name.c_str());
        return false;
    }
    return true;
}
} // namespace

#ifdef __cplusplus
extern "C" {
#endif // __cplusplus

HcclResult hrtGetDeviceType(DevType& devType)
{
    // 设备类型按 SoC 版本判定（与真机 hrtGetSocVer -> aclrtGetSocName 对齐），不依赖 aclrtSetDevice
    // 建立的当前 context；首次查询时取数据库中第一条 Device 记录（主键 id 升序）并缓存到静态变量，
    // 后续查询直接返回缓存值（设备类型在进程生命周期内不会变化）。
    // 仅缓存查询成功的结果，Device 表尚为空时下次调用仍会重试。
    static DevType cachedDevType = DevType::DEV_TYPE_COUNT;
    if (cachedDevType != DevType::DEV_TYPE_COUNT) {
        devType = cachedDevType;
        return HCCL_SUCCESS;
    }

    auto device = sim::runtime::Db::GetOneByPred<sim::runtime::Device>(HcclSim::Storage::All<sim::runtime::Device>());
    if (!device.ok()) {
        HCCL_VM_ERROR("no Device record found in db");
        return HCCL_E_NOT_FOUND;
    }

    DevType queriedDevType = DevType::DEV_TYPE_COUNT;
    if (strncmp(device.value->soc_version, "Ascend950", strlen("Ascend950")) == 0) {
        queriedDevType = DevType::DEV_TYPE_950;
    } else if (strncmp(device.value->soc_version, "Ascend960", strlen("Ascend960")) == 0) {
        queriedDevType = DevType::DEV_TYPE_960;
    } else {
        HCCL_VM_ERROR("not support device soc version: {:s}", device.value->soc_version);
        return HCCL_E_NOT_SUPPORT;
    }

    cachedDevType = queriedDevType;
    devType = queriedDevType;
    HCCL_VM_TRACE("Get current device type: {}", static_cast<int>(devType));
    return HCCL_SUCCESS;
}

rtError_t rtOpenNetService(const rtNetServiceOpenArgs* args)
{
    (void)args;
    // hccpThreadStatus = 1;
    return ACL_SUCCESS;
}

rtError_t rtGetDeviceInfo(uint32_t deviceId, int32_t moduleType, int32_t infoType, int64_t* value)
{
    (void)deviceId;
    (void)moduleType;
    (void)infoType;
    (void)value;
    return RT_ERROR_NONE;
}

rtError_t rtUbDevQueryInfo(rtUbDevQueryCmd cmd, void* devInfo)
{
    (void)cmd;
    (void)devInfo;
    return RT_ERROR_NONE;
}

rtError_t rtCntNotifyCreateServer(rtCntNotify_t* const cntNotify, uint64_t flags)
{
    (void)cntNotify;
    (void)flags;
    return 0;
}

rtError_t rtsCntNotifyGetId(rtCntNotify_t cntNotify, uint32_t* notifyId)
{
    (void)cntNotify;
    (void)notifyId;
    return ACL_SUCCESS;
}

static const std::map<rtDevResType_t, sim::devspec::CcuResType> kRtCcuResTypeMap = {
    {rtDevResType_t::RT_RES_TYPE_CCU_XN, sim::devspec::CcuResType::XN},
    {rtDevResType_t::RT_RES_TYPE_CCU_CKE, sim::devspec::CcuResType::CKE},
};

static rtError_t GetCcuResAddress(rtDevResInfo* const resInfo, rtDevResAddrInfo* const addrInfo)
{
    const auto it = kRtCcuResTypeMap.find(resInfo->resType);
    if (it == kRtCcuResTypeMap.end()) {
        HCCL_VM_ERROR(
            "rtGetDevResAddress: unsupported ccu res type, resType={}", static_cast<int32_t>(resInfo->resType));
        return ACL_ERROR_INVALID_PARAM;
    }
    const sim::devspec::CcuResType resType = it->second;
    const uint64_t deviceKey = sim::runtime::GetCurrDeviceId();
    if (deviceKey == 0) {
        HCCL_VM_ERROR(
            "rtGetDevResAddress: no current device, dieId={}, resType={}, resId={}", resInfo->dieId,
            static_cast<int32_t>(resInfo->resType), resInfo->resId);
        return ACL_ERROR_INVALID_PARAM;
    }
    uint64_t dieBase = 0;
    if (!sim::runtime::GetCcuResourceBaseAddr(deviceKey, resInfo->dieId, dieBase) || dieBase == 0) {
        HCCL_VM_ERROR("rtGetDevResAddress: get ccu die base failed, deviceKey={}, dieId={}", deviceKey, resInfo->dieId);
        return ACL_ERROR_INVALID_PARAM;
    }
    const sim::devspec::DeviceSpec* spec = sim::runtime::GetDeviceSpec(deviceKey);
    if (spec == nullptr) {
        HCCL_VM_ERROR("rtGetDevResAddress: device spec not found, deviceKey={}", deviceKey);
        return ACL_ERROR_INVALID_PARAM;
    }
    const sim::devspec::CcuAddressSpace cas(*spec);
    uint64_t addr = 0;
    if (!cas.ResIdToAddr(dieBase, resType, resInfo->resId, addr)) {
        HCCL_VM_ERROR(
            "rtGetDevResAddress: res id to addr failed, dieBase={:#x}, resType={}, resId={}", dieBase,
            static_cast<int32_t>(resInfo->resType), resInfo->resId);
        return ACL_ERROR_INVALID_PARAM;
    }
    bool entryOk = false;
    const uint32_t entrySize = cas.EntrySize(resType, entryOk);
    if (!entryOk || entrySize == 0) {
        HCCL_VM_ERROR("rtGetDevResAddress: entry size not found, resType={}", static_cast<int32_t>(resInfo->resType));
        return ACL_ERROR_INVALID_PARAM;
    }
    *(addrInfo->resAddress) = addr;
    *(addrInfo->len) = entrySize;
    HCCL_VM_INFO(
        "rtGetDevResAddress: ccu res mapped, deviceKey={}, dieId={}, resType={}, resId={}, addr={:#x}, len={}",
        deviceKey, resInfo->dieId, static_cast<int32_t>(resInfo->resType), resInfo->resId, addr, entrySize);
    return RT_ERROR_NONE;
}

rtError_t rtGetDevResAddress(rtDevResInfo* const resInfo, rtDevResAddrInfo* const addrInfo)
{
    if (resInfo == nullptr || addrInfo == nullptr || addrInfo->resAddress == nullptr || addrInfo->len == nullptr) {
        return ACL_ERROR_INVALID_PARAM;
    }

    // CCU资源地址
    if (resInfo->resType == rtDevResType_t::RT_RES_TYPE_CCU_XN
        || resInfo->resType == rtDevResType_t::RT_RES_TYPE_CCU_CKE) {
        return GetCcuResAddress(resInfo, addrInfo);
    }

    // Notify资源地址
    if (resInfo->resType == rtDevResType_t::RT_RES_TYPE_STARS_NOTIFY_RECORD
        || resInfo->resType == rtDevResType_t::RT_RES_TYPE_STARS_CNT_NOTIFY_BIT_WR) {
        constexpr uint32_t NOTIFY_RECORD_SIZE = 8U;
        *(addrInfo->resAddress) = resInfo->resId;
        *(addrInfo->len) = NOTIFY_RECORD_SIZE;
        const char* phase = std::getenv("HCCL_VM_HIXL_OPERATION");
        const bool hixlTransfer = HcclSim::IsHixlCtpEnabled() && phase != nullptr
                                  && (std::strcmp(phase, "write") == 0 || std::strcmp(phase, "read") == 0);
        if (hixlTransfer) {
            constexpr uint64_t NOTIFY_DEVICE_ADDR_BASE = 0x700000000000ULL;
            *(addrInfo->resAddress)
                = NOTIFY_DEVICE_ADDR_BASE + static_cast<uint64_t>(resInfo->resId) * NOTIFY_RECORD_SIZE;
            if (!EnsureNotifyRegister(*(addrInfo->resAddress), NOTIFY_RECORD_SIZE)) {
                return ACL_ERROR_INTERNAL_ERROR;
            }
        }
        return RT_ERROR_NONE;
    }
    // 其他场景暂不处理
    return RT_ERROR_NONE;
}

HcclResult HcclSymWinGetPeerDevicePointer(HcclCommSymWindow winHandle, size_t offset, uint32_t peerMemberId, void** ptr)
{
    HCCL_VM_INFO(
        "winHandle={:p}, offset={:d}, peerMemberId={:d}, ptr={:p}", winHandle, offset, peerMemberId,
        static_cast<void*>(ptr));
    (void)winHandle;
    (void)offset;
    (void)peerMemberId;
    // 仿真环境无 UB 对称窗口：按契约置空输出并返回 NOT_SUPPORT，让调用方回退 legacy 远端地址查询
    if (ptr != nullptr) {
        *ptr = nullptr;
    }
    return HCCL_E_NOT_SUPPORT;
}

rtError_t rtGetP2PStatus(uint32_t devIdDes, uint32_t phyIdSrc, uint32_t* status)
{
    *status = DRV_P2P_STATUS_ENABLE;
    return ACL_SUCCESS;
}

#ifdef __cplusplus
}
#endif // __cplusplus
