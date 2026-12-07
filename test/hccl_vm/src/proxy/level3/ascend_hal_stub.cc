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
#define HCCL_VM_MODULE "HAL_STUB"

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <iostream>
#include <mutex>
#include <unordered_map>
#include <unistd.h>
#include <vector>
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>

#include "acl/acl_base.h"
#include "acl/acl_rt.h"
#include "ascend_hal.h"
#include "hccl_proxy_common.h"
#include "sim_log.h"
#include "sim_common_defs.h"
#include "sim_capacity_limits.h"
#include "store_sim_store_pub.h"
#include "store_sim_run_mode.h"
#include "store_sim_device_memory_manager.h"
#include "store_sim_memory_manager.h"
#include "store_sim_resource_root.h"
#include "store_sim_shm_ops.h"
#include "runtime_state/db_sim_runner_common.h"
#include "sim_aicpu_pipe_msg.h"
#include "sim_sub_process_manager.h"

extern uint64_t g_cur_server_key;
#include "runtime_state/db_sim_runner_ops.h"
#include "storage/table_access.h"
#ifdef __cplusplus
extern "C" {
#endif // __cplusplus

extern bool GetPhyMemBlockByVirPtr(const void* virPtr, uint64_t& offset, sim::runtime::PhyMemBlock& phyMem);

drvError_t halDeviceOpen(uint32_t devid, halDevOpenIn* in, halDevOpenOut* out)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halDeviceClose(uint32_t devid, halDevCloseIn* in)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halProcessResBackup(halProcResBackupInfo* info)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halProcessResRestore(halProcResRestoreInfo* info)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t drvDeviceStateNotifierRegister(drvDeviceStateNotify state_callback)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t drvDeviceStartupRegister(drvDeviceStartupNotify startup_callback)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halGetChipCapability(uint32_t devId, struct halCapabilityInfo* info)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halGetCapabilityGroupInfo(
    int device_id, int ts_id, int group_id, struct capability_group_info* group_info, int group_count)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halGetAPIVersion(int* halAPIVersion)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

void halSetRuntimeApiVer(int Version)
{
    HCCL_VM_DEBUG("is empty.");
    return;
}

drvError_t drvDeviceStatus(uint32_t devId, drvStatus_t* status)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t drvDeviceOpen(void** devInfo, uint32_t devId)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t drvDeviceClose(uint32_t devId)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t drvDeviceGetTransWay(void* src, void* dest, uint8_t* trans_type)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t drvGetPlatformInfo(uint32_t* info)
{
    *info = 1;
    HCCL_VM_INFO("info:{}", *info);
    return DRV_ERROR_NONE;
}

drvError_t drvGetDevNum(uint32_t* num_dev)
{
    auto serverId = sim::runtime::GetCurServerId();
    if (serverId == 0) {
        return DRV_ERROR_NOT_SUPPORT;
    }

    sim::runtime::Runner runner;
    if (!sim::runtime::GetCurrRunnerTls(serverId, runner) || runner.current_ctx_id == 0) {
        // trace/atrace 可能在 aclInit/aclrtSetDevice 前探测设备数。此时返回
        // NOT_SUPPORT，让 trace 按 pure-CPU 场景静默兜底，避免误报 NO_DEVICE。
        return DRV_ERROR_NOT_SUPPORT;
    }

    // 数"当前 server 上已编入通信域的在线设备"（status=1）：与 aclrtGetDeviceCount
    // 返回 Server.used_dev_num 的口径一致，也与真实驱动"本机可见设备数"语义一致。
    auto result = sim::runtime::Db::Count<sim::runtime::Device>(HcclSim::Storage::And(
        HcclSim::Storage::Eq(&sim::runtime::Device::server_id, serverId),
        HcclSim::Storage::Eq(&sim::runtime::Device::status, uint64_t{1})));
    if (!result.ok() || !result.value.has_value()) {
        return DRV_ERROR_NO_DEVICE;
    }
    const uint64_t devCount = *result.value;

    if (devCount == 0) {
        HCCL_VM_WARN("no available device found");
        return DRV_ERROR_NO_DEVICE;
    }
    *num_dev = static_cast<uint32_t>(devCount);
    HCCL_VM_INFO("num_dev:{}", *num_dev);
    return DRV_ERROR_NONE;
}

drvError_t drvGetDevIDByLocalDevID(uint32_t localDevId, uint32_t* devId)
{
    *devId = localDevId;
    HCCL_VM_INFO("devId:{} localDevId:{}", localDevId, *devId);
    return DRV_ERROR_NONE;
}

drvError_t halGetDevProbeList(uint32_t* devices, uint32_t len)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t drvGetDevIDs(uint32_t* devices, uint32_t len)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t drvGetDeviceLocalIDs(uint32_t* devices, uint32_t len)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t drvGetLocalDevIDByHostDevID(uint32_t host_dev_id, uint32_t* local_dev_id)
{
    local_dev_id = &host_dev_id;
    HCCL_VM_INFO("host_dev_id:{} local_dev_id:{}", host_dev_id, *local_dev_id);
    return DRV_ERROR_NONE;
}

drvError_t halSensorNodeRegister(uint32_t devId, struct halSensorNodeCfg* cfg, uint64_t* handle)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halSensorNodeUnregister(uint32_t devId, uint64_t handle)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halSensorNodeUpdateState(uint32_t devId, uint64_t handle, int val, halGeneralEventType_t assertion)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halGetDeviceInfo(uint32_t devId, int32_t moduleType, int32_t infoType, int64_t* value)
{
    if (moduleType == (int32_t)MODULE_TYPE_SYSTEM && infoType == (int32_t)INFO_TYPE_VERSION) {
        int64_t hardwareVersion = 0xf00;
        // torch_npu 需要赋值
        // *value = hardwareVersion;
    } else if ((moduleType == (int32_t)MODULE_TYPE_SYSTEM) && (infoType == (int32_t)INFO_TYPE_CORE_NUM)) {
        *value = 1;
    } else if ((moduleType == (int32_t)MODULE_TYPE_AICORE) && (infoType == (int32_t)INFO_TYPE_CORE_NUM)) {
        // 模拟昇腾 AI CORE 数量
        *value = AI_CORE_NUM;
    } else if ((moduleType == (int32_t)MODULE_TYPE_VECTOR_CORE) && (infoType == (int32_t)INFO_TYPE_CORE_NUM)) {
        // 模拟昇腾 VECTOR CORE
        *value = g_aivCoreNum;
    } else if ((moduleType == (int32_t)MODULE_TYPE_SYSTEM) && (infoType == (int32_t)INFO_TYPE_HD_CONNECT_TYPE)) {
        *value = sim::GetHdConnectType();
    } else {
        *value = 0;
    }
    return DRV_ERROR_NONE;
}

drvError_t halGetSocVersion(uint32_t devId, char* soc_version, uint32_t len)
{
    auto locDevice = sim::runtime::Db::GetOneByPred<sim::runtime::Device>(HcclSim::Storage::And(
        HcclSim::Storage::Eq(&sim::runtime::Device::server_id, g_cur_server_key),
        HcclSim::Storage::Eq(&sim::runtime::Device::physical_id, devId)));
    if (!locDevice.ok()) {
        HCCL_VM_ERROR("get device by physic id {} failed.", devId);
        return DRV_ERROR_NO_DEVICE;
    }
    if (len > 0) {
        strncpy((char*)soc_version, locDevice->soc_version, len - 1);
        soc_version[len - 1] = '\0';
    }
    HCCL_VM_INFO("get soc version {}", soc_version);
    return DRV_ERROR_NONE;
}

drvError_t halGetDeviceInfoByBuff(uint32_t devId, int32_t moduleType, int32_t infoType, void* buf, int32_t* size)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halSetDeviceInfoByBuff(uint32_t devId, int32_t moduleType, int32_t infoType, void* buf, int32_t size)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halGetPhyDeviceInfo(uint32_t phyId, int32_t moduleType, int32_t infoType, int64_t* value)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halGetPairDevicesInfo(uint32_t devId, uint32_t otherDevId, int32_t infoType, int64_t* value)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halGetPairPhyDevicesInfo(uint32_t devId, uint32_t otherDevId, int32_t infoType, int64_t* value)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t drvCustomCall(uint32_t devId, uint32_t cmd, void* para)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t drvDeviceExceptionHookRegister(drvDeviceExceptionReporFunc exception_callback_func)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

void drvFlushCache(uint64_t base, uint32_t len)
{
    HCCL_VM_DEBUG("is empty.");
    return;
}

drvError_t drvDeviceGetPhyIdByIndex(uint32_t devIndex, uint32_t* phyId)
{
    if (g_cur_server_key == 0) {
        uint64_t serverKey = sim::runtime::GetCurServerId();
        if (serverKey == 0) {
            HCCL_VM_ERROR("GetCurServerId failed");
            return DRV_ERROR_NO_DEVICE;
        }
    }

    // logic_id仅为server内通信域序号, 跨server重复; GetOneByPred按id升序取首条,
    // 不带server_id过滤时多server场景会命中其他server的设备行(如server1进程串到server0)
    auto ret = sim::runtime::Db::GetOneByPred<sim::runtime::Device>(HcclSim::Storage::And(
        HcclSim::Storage::Eq(&sim::runtime::Device::server_id, g_cur_server_key),
        HcclSim::Storage::Eq(&sim::runtime::Device::logic_id, devIndex)));
    if (!ret.ok()) {
        HCCL_VM_ERROR("cannot find device by devIndex id {}, serverKey: {}.", devIndex, g_cur_server_key);
        return DRV_ERROR_NO_DEVICE;
    }
    *phyId = (uint32_t)ret->physical_id;
    HCCL_VM_INFO("index:{}, phyId:{}", devIndex, *phyId);
    return DRV_ERROR_NONE;
}

drvError_t drvDeviceGetIndexByPhyId(uint32_t phyId, uint32_t* devIndex)
{
    if (g_cur_server_key == 0) {
        uint64_t serverKey = sim::runtime::GetCurServerId();
        if (serverKey == 0) {
            HCCL_VM_ERROR("GetCurServerId failed");
            return DRV_ERROR_NO_DEVICE;
        }
    }

    // 从进程通信域配置缓存推导phyId→device序号(与Device.logic_id一致)
    uint32_t logicDevId = 0;
    if (sim::runtime::GetDevIndexByPhyId(g_cur_server_key, phyId, logicDevId) != ACL_SUCCESS) {
        HCCL_VM_ERROR("cannot find devIndex by phyId:{}, serverKey:{}", phyId, g_cur_server_key);
        return DRV_ERROR_NO_DEVICE;
    }
    *devIndex = logicDevId;
    HCCL_VM_INFO("phyId:{}, devIndex:{}", phyId, *devIndex);
    return DRV_ERROR_NONE;
}

drvError_t drvGetProcessSign(struct process_sign* sign)
{
    memset(sign, 0, sizeof(struct process_sign));
    return DRV_ERROR_NONE;
}

drvError_t halQueryDevpid(struct halQueryDevpidInfo info, pid_t* dev_pid)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t drvBindHostPid(struct drvBindHostpidInfo info)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t drvUnbindHostPid(struct drvBindHostpidInfo info)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t drvQueryProcessHostPid(
    int pid, unsigned int* chip_id, unsigned int* vfid, unsigned int* host_pid, unsigned int* cp_type)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halResAddrMap(unsigned int devId, struct res_addr_info* res_info, unsigned long* va, unsigned int* len)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halResAddrUnmap(unsigned int devId, struct res_addr_info* res_info)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halBindCgroup(BIND_CGROUP_TYPE bindType)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

pid_t drvDeviceGetBareTgid(void)
{
    pid_t pid = getpid();
    HCCL_VM_INFO("pid:[{}]", pid);
    return pid;
}

drvError_t drvMemRead(uint32_t devId, MEM_CTRL_TYPE memType, uint32_t offset, uint8_t* value, uint32_t len)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t drvMemWrite(uint32_t devId, MEM_CTRL_TYPE memType, uint32_t offset, uint8_t* value, uint32_t len)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halDeviceEnableP2P(uint32_t dev, uint32_t peer_dev, uint32_t flag)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halDeviceDisableP2P(uint32_t dev, uint32_t peer_dev, uint32_t flag)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t drvGetP2PStatus(uint32_t dev, uint32_t peer_dev, uint32_t* status)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halDeviceCanAccessPeer(int* can_access_peer, uint32_t dev, uint32_t peer_dev)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t drvGetDeviceBootStatus(int phy_id, uint32_t* boot_status)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t drvNotifyIdAddrOffset(uint32_t devId, struct drvNotifyInfo* info)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t drvCreateIpcNotify(struct drvIpcNotifyInfo* info, char* name, unsigned int len)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t drvDestroyIpcNotify(const char* name, struct drvIpcNotifyInfo* info)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t drvOpenIpcNotify(const char* name, struct drvIpcNotifyInfo* info)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t drvCloseIpcNotify(const char* name, struct drvIpcNotifyInfo* info)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t drvSetIpcNotifyPid(const char* name, pid_t pid[], int num)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t drvRecordIpcNotify(const char* name)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halShrIdCreate(struct drvShrIdInfo* info, char* name, uint32_t name_len)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halShrIdDestroy(const char* name)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halShrIdOpen(const char* name, struct drvShrIdInfo* info)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halShrIdClose(const char* name)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halShrIdSetAttribute(const char* name, enum shrIdAttrType type, struct shrIdAttr attr)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halShrIdGetAttribute(const char* name, enum shrIdAttrType type, struct shrIdAttr* attr)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halShrIdInfoGet(const char* name, struct shrIdGetInfo* info)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halShrIdSetPid(const char* name, pid_t pid[], uint32_t pid_num)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halShrIdSetPodPid(const char* name, uint32_t sdid, pid_t pid)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halShrIdRecord(const char* name)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

void drvDfxShowReport(uint32_t devId) {}

drvError_t halSafeIslandTimeSyncMsgSend(uint32_t devId, void* msg, size_t msgSize)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

DVresult drvMbindHbm(DVdeviceptr devPtr, size_t len, uint32_t type, uint32_t dev_id)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

DVresult drvLoadProgram(DVdevice device_id, void* program, unsigned int offset, size_t byte_count, void** v_ptr)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

DVresult drvMemAddressTranslate(DVdeviceptr vptr, UINT64* pptr)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

DVresult drvMemSmmuQuery(DVdevice device, UINT32* SSID)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

DVresult drvMemAllocL2buffAddr(DVdevice device, void** l2buff, UINT64* pte)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

DVresult drvMemReleaseL2buffAddr(DVdevice device, void* l2buff)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

DVresult drvMemsetD8(DVdeviceptr dst, size_t destMax, UINT8 value, size_t num)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

DVresult drvMemcpy(DVdeviceptr dst, size_t dest_max, DVdeviceptr src, size_t byte_count)
{
    bool isSrcHost = true;
    bool isDstHost = true;
    sim::runtime::PhyMemBlock phyMem{};
    uint64_t offset = 0;
    // 地址分类：src/dst 各做一次数据库包含查询。分类失败（CONFLICT/
    // RESOURCE_EXHAUSTED/断连等）不得冒充 host 分类——HOST_TO_HOST 裸 memcpy
    // 设备虚拟地址会 SIGSEGV（128p 拆卸期实际崩溃链），先失败即返回驱动错误，
    // 不进入底层拷贝。
    const auto srcClass = sim::IsDeviceAddress((void*)src);
    if (!srcClass.ok()) {
        HCCL_VM_ERROR(
            "drvMemcpy src address classification failed: code={} diagnostic={} src={:p}",
            static_cast<int>(srcClass.code), srcClass.diagnostic, (void*)src);
        return DRV_ERROR_INNER_ERR;
    }
    if (srcClass.value.value()) {
        isSrcHost = false;
    }

    const auto dstClass = sim::IsDeviceAddress((void*)dst);
    if (!dstClass.ok()) {
        HCCL_VM_ERROR(
            "drvMemcpy dst address classification failed: code={} diagnostic={} dst={:p}",
            static_cast<int>(dstClass.code), dstClass.diagnostic, (void*)dst);
        return DRV_ERROR_INNER_ERR;
    }
    if (dstClass.value.value()) {
        isDstHost = false;
    }

    aclrtMemcpyKind kind = aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE;
    if (isSrcHost && !isDstHost) {
        kind = aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE;
    } else if (!isSrcHost && isDstHost) {
        kind = aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST;
    } else if (isSrcHost && isDstHost) {
        kind = aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_HOST;
    } else {
        HCCL_VM_ERROR("drvMemcpy stub not support ACL_MEMCPY_DEVICE_TO_DEVICE");
        return DRV_ERROR_NONE;
    }

    const aclError copied = aclrtMemcpy((void*)dst, dest_max, (void*)src, byte_count, kind);
    if (copied != ACL_SUCCESS) {
        HCCL_VM_ERROR(
            "drvMemcpy aclrtMemcpy failed: aclError={} kind={} count={} destMax={} dst={:p} src={:p}",
            static_cast<int>(copied), static_cast<int>(kind), byte_count, dest_max, (void*)dst, (void*)src);
        return DRV_ERROR_INNER_ERR;
    }
    return DRV_ERROR_NONE;
}

drvError_t halMemcpy(void* dst, size_t dst_size, void* src, size_t count, struct memcpy_info* info)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

DVresult halMemCpyAsync(DVdeviceptr dst, size_t dest_max, DVdeviceptr src, size_t byte_count, uint64_t* copy_fd)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

DVresult halMemCpyAsyncWaitFinish(uint64_t copy_fd)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halMemcpy2D(struct MEMCPY2D* p_copy)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

DVresult halMemcpyBatch(uint64_t dst[], uint64_t src[], size_t size[], size_t count)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halSdmaCopy(DVdeviceptr dst, size_t dst_size, DVdeviceptr src, size_t len)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halSdmaBatchCopy(void* dst[], void* src[], size_t size[], int count)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

DVresult drvMemConvertAddr(DVdeviceptr p_src, DVdeviceptr p_dst, UINT32 len, struct DMA_ADDR* dma_addr)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

DVresult drvMemDestroyAddr(struct DMA_ADDR* ptr)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

DVresult halMemDestroyAddrBatch(struct DMA_ADDR* ptr[], uint32_t num)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

DVresult halMemcpySumbit(struct DMA_ADDR* dma_addr, int flag)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

DVresult halMemcpyWait(struct DMA_ADDR* dma_addr)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

DVresult drvMemPrefetchToDevice(DVdeviceptr dev_ptr, size_t len, DVdevice device)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

DVresult halShmemCreateHandle(DVdeviceptr vptr, size_t byte_count, char* name, uint32_t name_len)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

DVresult halShmemDestroyHandle(const char* name)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

DVresult halShmemSetPidHandle(const char* name, int pid[], int num)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

DVresult halShmemSetPodPid(const char* name, uint32_t sdid, int pid[], int num)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

DVresult halShmemOpenHandle(const char* name, DVdeviceptr* vptr)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

DVresult halShmemOpenHandleByDevId(DVdevice dev_id, const char* name, DVdeviceptr* vptr)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

DVresult halShmemCloseHandle(DVdeviceptr vptr)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

DVresult halShmemSetAttribute(const char* name, uint32_t type, uint64_t attr)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

DVresult halShmemGetAttribute(const char* name, enum ShmemAttrType type, uint64_t* attr)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

DVresult halShmemInfoGet(const char* name, struct ShmemGetInfo* info)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

DVresult drvMemGetAttribute(DVdeviceptr vptr, struct DVattribute* attr)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

int devmm_daemon_setup(void)
{
    HCCL_VM_DEBUG("is empty.");
    return 0;
}

drvError_t halMemAgentOpen(uint32_t devid, uint32_t flag)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halMemAgentClose(uint32_t devid, uint32_t flag)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

int drvMemDeviceOpen(uint32_t devid, int devfd)
{
    HCCL_VM_DEBUG("is empty.");
    return 0;
}

int drvMemDeviceClose(uint32_t devid)
{
    HCCL_VM_DEBUG("is empty.");
    return 0;
}

DVresult drvMemAllocProgram(void** pp, size_t bytesize)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

struct HalHostRegEntry {
    uint64_t srcPtr;     // 设备虚拟地址
    uint64_t hostPtr;    // host 侧映射地址（同一 shm 的 host 视图，halHostRegister 时 *dst_ptr）
    uint64_t size;       // 内存大小
    uint32_t index;      // 全局序号（addrIdx）
    uint8_t isUb;        // 1=UB host→device 注册块（注销按 hostPtr 区间命中，走专属清理）
    std::string shmName; // UB 块 backing shm 名（UB 为 host 共享内存，不入 VMB/PhyMemBlock，C3 按名释放）
};

static std::mutex g_halRegMtx;
static std::vector<HalHostRegEntry> g_halHostRegTable;

// 分配最小空闲 shmIdx（容量合同 5bit）: 顺序递增在 erase 后会复用存活区域
// 已持有的 idx, 导致不同 shm 区域编码出相同 notifyTaskId。表满返回 false。
// shmIdx=0 为三段式 notifyTaskId 的"非 shm notify"判别值，保留不分配，从 1 起分配。
static bool AllocShmIdxLocked(uint32_t& outIdx)
{
    std::array<bool, HcclSim::HCCL_VM_SHM_IDX_MASK + 1> used{};
    for (const auto& entry : g_halHostRegTable) {
        if (entry.index < used.size()) {
            used[entry.index] = true;
        }
    }
    for (uint32_t i = 1; i < used.size(); ++i) {
        if (!used[i]) {
            outIdx = i;
            return true;
        }
    }
    HCCL_VM_WARN(
        "shm idx exhausted (usable={}, idx0 reserved), registered regions={}", HcclSim::HCCL_VM_SHM_IDX_MASK,
        g_halHostRegTable.size());
    return false;
}

namespace {
    constexpr uint64_t kUbAlign = 4096;
    constexpr const char* kUbShmPrefix = "HcclSimUb_";
    std::atomic<uint32_t> g_ubShmSeq{0};

    inline uint64_t RoundUpUb(uint64_t n) { return (n + kUbAlign - 1) / kUbAlign * kUbAlign; }

    // 恢复私有匿名页：unregister/回滚后 hcomm free(originVa_) 的 tcache 写必须落普通堆页
    bool RestorePrivatePages(void* addr, uint64_t len)
    {
        return mmap(addr, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0) != MAP_FAILED;
    }
} // namespace

// 表 + device REGISTER_HAL_HOST 登记公共逻辑（须持 g_halRegMtx 调用）：分配 shmIdx → 追加表项 →
// 发管道；管道失败摘表返回 false，调用方自行回滚（UB rollback / PCIE ReleasePhyMem）。
// allowNoDevice=true（UB）：无 device 进程（UT）仅登记表不发管道；false（PCIE）：必须 device ack。
static bool RegisterHalHostEntryLocked(HalHostRegEntry& entry, uint64_t deviceKey, bool allowNoDevice)
{
    uint32_t idx = 0;
    if (!AllocShmIdxLocked(idx)) {
        return false;
    }
    entry.index = idx;
    g_halHostRegTable.push_back(entry);
    if (allowNoDevice && !sim::GetAicpuProcMgr(deviceKey).IsAlive()) {
        return true;
    }
    RegisterHalHostPayload rp{entry.srcPtr, entry.size, idx, static_cast<uint32_t>(deviceKey)};
    uint8_t rspCmd = 0;
    uint32_t rspLen = 0;
    RspRegisterHalHostPayload rr{};
    if (sim::GetAicpuProcMgr(deviceKey).Request(
            PIPE_CMD_REGISTER_HAL_HOST, &rp, sizeof(rp), rspCmd, &rr, sizeof(rr), rspLen)
            != 0
        || rspCmd != PIPE_RSP_REGISTER_HAL_HOST || rr.status != 0) {
        HCCL_VM_ERROR(
            "RegisterHalHost: pipe failed, srcPtr={:#x}, idx={}, rspCmd={:#x}, status={}", entry.srcPtr, idx, rspCmd,
            rr.status);
        g_halHostRegTable.pop_back();
        return false;
    }
    return true;
}

// 按名幂等释放 device 侧 GET_DEV_PTR 映射（失败 log-only，不阻断 host 清理）
static void FreeDevPtrByName(uint64_t deviceKey, const std::string& name)
{
    if (name.empty() || !sim::GetAicpuProcMgr(deviceKey).IsAlive()) {
        return;
    }
    DevMemOpPayload fp{};
    strncpy(fp.memName, name.c_str(), sizeof(fp.memName) - 1);
    fp.size = 0;
    fp.useCommPool = 0;
    uint8_t rspCmd = 0;
    uint32_t rspLen = 0;
    RspFreeDevPtrPayload fr{};
    if (sim::GetAicpuProcMgr(deviceKey).Request(PIPE_CMD_FREE_DEV_PTR, &fp, sizeof(fp), rspCmd, &fr, sizeof(fr), rspLen)
            != 0
        || rspCmd != PIPE_RSP_FREE_DEV_PTR || fr.status != 0) {
        HCCL_VM_ERROR("FREE_DEV_PTR failed, name={}", name);
    }
}

// UB host→device 注册：把 host malloc 区域 overlay 到独立命名 shm（指针值不变），
// device 经 GET_DEV_PTR 映射同一 shm 得真实 accessVA；与 PCIE 的 GetDevMappedMemPtr 同构。
static drvError_t RegisterHostMemToDev(void* src_ptr, UINT64 size, UINT32 devid, void** dst_ptr)
{
    (void)devid;
    const uint64_t va = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(src_ptr));
    if (va % kUbAlign != 0) {
        HCCL_VM_ERROR("halHostRegister UB: src_ptr={:p} not 4K aligned, reject", src_ptr);
        return DRV_ERROR_INVALID_VALUE;
    }
    const uint64_t deviceKey = sim::runtime::GetCurrDeviceKey();
    const uint64_t mapLen = RoundUpUb(size);

    { // 重复注册防护：同 host 区间已在表 → 拒绝（防二次 overlay）
        std::lock_guard<std::mutex> lock(g_halRegMtx);
        for (const auto& e : g_halHostRegTable) {
            if (e.isUb == 1 && va >= e.hostPtr && va < e.hostPtr + e.size) {
                HCCL_VM_ERROR("halHostRegister UB: host range already registered, va={:#x}", va);
                return DRV_ERROR_INVALID_VALUE;
            }
        }
    }

    // 身份校验（rank 上下文存在性），与 aclrtMalloc 同口径
    const uint64_t serverId = sim::runtime::GetCurServerId();
    sim::runtime::Runner runner{};
    if (serverId == 0 || !sim::runtime::GetCurrRunnerTls(serverId, runner)) {
        HCCL_VM_ERROR("halHostRegister UB: no runner context, serverId={}", serverId);
        return DRV_ERROR_INNER_ERR;
    }

    // 独立命名 shm：UB 为 host 共享内存，MemoryManager 按名直管（不经 DeviceMemoryManager）
    const std::string name
        = std::string(kUbShmPrefix) + std::to_string(deviceKey) + "_" + std::to_string(g_ubShmSeq.fetch_add(1));
    void* shmBase = sim::MemoryManager::GetInstance().AllocMemByName(name.c_str(), mapLen);
    if (shmBase == nullptr) {
        HCCL_VM_ERROR("halHostRegister UB: AllocMemByName failed, name={}", name);
        return DRV_ERROR_INNER_ERR;
    }

    bool overlaid = false;
    auto rollback = [&]() {
        // GET_DEV_PTR 可能已让 device 建立映射（响应丢失或后续登记失败）；按名幂等释放
        FreeDevPtrByName(deviceKey, name);
        if (overlaid) {
            (void)RestorePrivatePages(src_ptr, mapLen);
        }
        sim::MemoryManager::GetInstance().FreeMemByName(name.c_str());
    };

    // 保内容 + overlay：mmap offset=SHM_HEAD_SIZE（Task 1 后页对齐）MAP_FIXED 落在 va_
    memcpy(shmBase, src_ptr, size);
    const std::string full = sim::SimResourceRoot::BuildName(name);
    const int fd = open(full.c_str(), O_RDWR);
    if (fd < 0) {
        HCCL_VM_ERROR("halHostRegister UB: open {} failed, errno={}", full, errno);
        rollback();
        return DRV_ERROR_INNER_ERR;
    }
    void* ov = mmap(src_ptr, mapLen, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, fd, SHM_HEAD_SIZE);
    close(fd);
    if (ov == MAP_FAILED) {
        HCCL_VM_ERROR("halHostRegister UB: mmap overlay failed, errno={}", errno);
        rollback();
        return DRV_ERROR_INNER_ERR;
    }
    overlaid = true;

    // device 真实映射（GET_DEV_PTR，useCommPool=0 独立块）；无 device 进程（UT）时
    // accessVA 即 host va_ 本身（共享内存 host 直访，不发设备 VA）
    void* accessVA = src_ptr;
    if (sim::GetAicpuProcMgr(deviceKey).IsAlive()) {
        DevMemOpPayload gp{};
        strncpy(gp.memName, name.c_str(), sizeof(gp.memName) - 1);
        gp.size = mapLen;
        gp.useCommPool = 0;
        uint8_t rspCmd = 0;
        uint32_t rspLen = 0;
        RspGetDevPtrPayload grsp{};
        if (sim::GetAicpuProcMgr(deviceKey).Request(
                PIPE_CMD_GET_DEV_PTR, &gp, sizeof(gp), rspCmd, &grsp, sizeof(grsp), rspLen)
                != 0
            || rspCmd != PIPE_RSP_GET_DEV_PTR || grsp.ptr == 0) {
            HCCL_VM_ERROR("halHostRegister UB: GET_DEV_PTR failed, name={}", name);
            rollback();
            return DRV_ERROR_INNER_ERR;
        }
        accessVA = reinterpret_cast<void*>(static_cast<uintptr_t>(grsp.ptr));
    }

    // 表 + 管道登记（同临界区，对称 DEV_SVM_MAP_HOST 分支；失败 inline 摘表避免回滚再锁死锁）
    const uint64_t accessVAVal = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(accessVA));
    bool regOk = false;
    {
        std::lock_guard<std::mutex> lock(g_halRegMtx);
        // 复核重复注册（早期防护与本次登记之间存在窗口）
        bool dup = false;
        for (const auto& e : g_halHostRegTable) {
            if (e.isUb == 1 && va >= e.hostPtr && va < e.hostPtr + e.size) {
                dup = true;
                break;
            }
        }
        HalHostRegEntry entry{accessVAVal, va, size, 0, 1, name};
        regOk = !dup && RegisterHalHostEntryLocked(entry, deviceKey, /*allowNoDevice=*/true);
    }
    if (!regOk) {
        HCCL_VM_ERROR("halHostRegister UB: shm idx exhausted or pipe register failed, va={:#x}", va);
        rollback();
        return DRV_ERROR_INNER_ERR;
    }

    *dst_ptr = accessVA;
    HCCL_VM_INFO("halHostRegister UB: va={:#x} -> accessVA={:p}, name={}, size={}", va, accessVA, name, size);
    return DRV_ERROR_NONE;
}

bool TryResolveHostShmIdx(uint64_t addr, uint32_t& outShmIdx)
{
    std::lock_guard<std::mutex> lock(g_halRegMtx);
    for (const auto& entry : g_halHostRegTable) {
        // 同一 shm 的两个视图：srcPtr 为 device 侧映射（dev 编址，如 0x4000...），
        // hostPtr 为 host 侧映射（host 编址，如 0x7839...）。DPU 线程侧 notify 传入的是
        // host 指针（CpuThread::notifyAddr_ = HostPtr(DPU_NOTIFY_TAG)），必须在 host 区间
        // 命中才能解出 shmIdx，与 device 侧 WRITE_VALUE SQE 的 writeAddr（dev 指针）解析同源。
        const bool inDevRange = addr >= entry.srcPtr && addr < entry.srcPtr + entry.size;
        const bool inHostRange = addr >= entry.hostPtr && addr < entry.hostPtr + entry.size;
        if (inDevRange || inHostRange) {
            outShmIdx = entry.index;
            return true;
        }
    }
    return false;
}

drvError_t halHostRegister(void* src_ptr, UINT64 size, UINT32 flag, UINT32 devid, void** dst_ptr)
{
    if (src_ptr == nullptr || dst_ptr == nullptr) {
        HCCL_VM_ERROR("halHostRegister: invalid params, src_ptr={:p}, dst_ptr={:p}", (void*)src_ptr, (void*)dst_ptr);
        return DRV_ERROR_INVALID_VALUE;
    }

    // UB host→device 注册（hcomm DpuShmemMgr UB 分支）：src_ptr 是 host malloc 指针，不走 dev 域查询
    if (flag == HOST_MEM_MAP_DEV_PCIE_TH) {
        return RegisterHostMemToDev(src_ptr, size, devid, dst_ptr);
    }

    // host侧根据虚拟地址查询时需要根据device_id匹配；地址包含查询经派生端点列下推。
    uint64_t devPtr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(src_ptr));
    uint64_t deviceKey = sim::runtime::GetCurrDeviceKey();
    auto virMemRes = sim::runtime::Db::GetOneByPred<sim::runtime::VirtualMemBlock>(HcclSim::Storage::And(
        HcclSim::Storage::Le(&sim::runtime::VirtualMemBlock::dev_mapped_ptr, devPtr),
        HcclSim::Storage::Gt(&sim::runtime::VirtualMemBlock::dev_mapped_end_ptr, devPtr),
        HcclSim::Storage::Eq(&sim::runtime::VirtualMemBlock::src_type, (uint8_t)sim::runtime::VIR_MEM_TYPE_DEV),
        HcclSim::Storage::Eq(&sim::runtime::VirtualMemBlock::device_id, deviceKey),
        HcclSim::Storage::Eq(&sim::runtime::VirtualMemBlock::is_freed, uint64_t{0})));
    if (!virMemRes.ok()) {
        HCCL_VM_ERROR("can not find VirtualMemBlock by virPtr:{:p}", src_ptr);
        return DRV_ERROR_INVALID_VALUE;
    }

    auto phyMemId = virMemRes->phy_mem_id;
    auto phyMemRes = sim::runtime::Db::GetById<sim::runtime::PhyMemBlock>(phyMemId);
    if (!phyMemRes.ok()) {
        HCCL_VM_ERROR("can not find PhyMemBlock by phyMemId:{:d}", phyMemId);
        return DRV_ERROR_INVALID_VALUE;
    }

    uint64_t offset = devPtr - virMemRes->dev_mapped_ptr;
    sim::runtime::PhyMemBlock phyMem = *phyMemRes.value;

    char* hostPtr
        = (char*)sim::DeviceMemoryManager::GetInstance().AcquirePhyMem(phyMem.name, phyMem.device_id, phyMem.size);
    if (hostPtr == nullptr) {
        HCCL_VM_ERROR("halHostRegister: AcquirePhyMem failed for name={}, size={:d}", phyMem.name, size);
        return DRV_ERROR_INNER_ERR;
    }

    *dst_ptr = hostPtr + offset;
    HCCL_VM_INFO(
        "halHostRegister stub: src_ptr={:p} -> hostPtr={:p}, name={}, size={:d}", (void*)src_ptr, *dst_ptr, phyMem.name,
        size);

    // 仅 DEV_SVM_MAP_HOST（DPU 共享内存 device→host 映射）需要记录到 g_halHostRegTable，
    if (flag == DEV_SVM_MAP_HOST) {
        uint64_t hostPtrVal = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(*dst_ptr));
        // 表更新与 device 登记同临界区完成(与 halHostUnregister 对称), 防止多线程下
        // REGISTER/UNREGISTER 消息倒挂产生陈旧条目; 失败即回滚, 两表不发散。
        HalHostRegEntry entry{devPtr, hostPtrVal, size, 0};
        {
            std::lock_guard<std::mutex> lock(g_halRegMtx);
            if (!RegisterHalHostEntryLocked(entry, deviceKey, /*allowNoDevice=*/false)) {
                HCCL_VM_ERROR("halHostRegister: register failed (idx exhausted or pipe), srcPtr={:#x}", devPtr);
                sim::DeviceMemoryManager::GetInstance().ReleasePhyMem(phyMem.name, phyMem.device_id);
                return DRV_ERROR_INNER_ERR;
            }
        }
        HCCL_VM_INFO(
            "halHostRegister: registered index={:d}, srcPtr={:#x}, hostPtr={:#x}, size={:d}", entry.index, devPtr,
            hostPtrVal, size);
    }

    // 记录host侧映射过的hostPtr到VirtualMemBlock表
    void* finalHostAddr = *dst_ptr;
    (void)sim::runtime::Db::Update<sim::runtime::VirtualMemBlock>(
        HcclSim::Storage::Eq(&sim::runtime::VirtualMemBlock::id, virMemRes->id),
        HcclSim::Storage::Set(
            &sim::runtime::VirtualMemBlock::host_ptr,
            static_cast<uint64_t>(reinterpret_cast<uintptr_t>(finalHostAddr))));

    return DRV_ERROR_NONE;
}

// UB 块专属注销：hcomm 传 host va_，按 hostPtr 区间命中；恢复私有页必须先于释放 shm，
// hcomm 随后 munmap(originVa_)（UT 夹具 free(origin)）安全落普通页。
// 返回 true=已处理 UB 块；false=非 UB，交回现有 dev 域路径。
static bool UnregisterUbHostMem(void* src_ptr)
{
    const uint64_t hostVa = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(src_ptr));
    uint64_t accessVA = 0;
    uint64_t regSize = 0;
    uint64_t baseVa = 0;
    std::string shmName;
    {
        std::lock_guard<std::mutex> lock(g_halRegMtx);
        auto it = std::find_if(g_halHostRegTable.begin(), g_halHostRegTable.end(), [hostVa](const HalHostRegEntry& e) {
            return e.isUb == 1 && hostVa >= e.hostPtr && hostVa < e.hostPtr + e.size;
        });
        if (it == g_halHostRegTable.end()) {
            return false;
        }
        accessVA = it->srcPtr;
        regSize = it->size;
        baseVa = it->hostPtr;
        shmName = it->shmName;
        g_halHostRegTable.erase(it);
    }

    const uint64_t deviceKey = sim::runtime::GetCurrDeviceKey();

    // device 侧：清 notify 区域表 + 释放 GET_DEV_PTR 映射（失败 log-only，不阻断 host 清理）
    if (sim::GetAicpuProcMgr(deviceKey).IsAlive()) {
        uint8_t rspCmd = 0;
        uint32_t rspLen = 0;
        UnregisterHalHostPayload up{accessVA};
        RspUnregisterHalHostPayload ur{};
        if (sim::GetAicpuProcMgr(deviceKey).Request(
                PIPE_CMD_UNREGISTER_HAL_HOST, &up, sizeof(up), rspCmd, &ur, sizeof(ur), rspLen)
                != 0
            || rspCmd != PIPE_RSP_UNREGISTER_HAL_HOST || ur.status != 0) {
            HCCL_VM_ERROR("halHostUnregister UB: UNREGISTER_HAL_HOST failed, accessVA={:#x}", accessVA);
        }
        FreeDevPtrByName(deviceKey, shmName);
    }

    // 恢复私有页（按表项基址整块恢复，先于释放 shm；hcomm 随后 munmap(originVa_)）
    if (!RestorePrivatePages(reinterpret_cast<void*>(baseVa), RoundUpUb(regSize))) {
        HCCL_VM_ERROR(
            "halHostUnregister UB: restore private pages failed, va={:#x}; shm retained, do NOT free", hostVa);
        return true; // 极端兜底：不释放 shm，避免悬空映射；hcomm munmap/free 落 shm（无害但泄漏，已 ERROR）
    }
    if (!shmName.empty()) {
        sim::MemoryManager::GetInstance().FreeMemByName(shmName.c_str());
    }
    HCCL_VM_INFO("halHostUnregister UB: va={:#x}, accessVA={:#x}, name={}", hostVa, accessVA, shmName);
    return true;
}

drvError_t halHostUnregister(void* src_ptr, UINT32 devid)
{
    if (src_ptr == nullptr) {
        HCCL_VM_WARN("halHostUnregister: src_ptr is null");
        return DRV_ERROR_INVALID_VALUE;
    }

    // UB 块按 host va_ 命中专属清理；非 UB 交回现有 dev 域路径
    if (UnregisterUbHostMem(src_ptr)) {
        return DRV_ERROR_NONE;
    }

    {
        std::lock_guard<std::mutex> lock(g_halRegMtx);
        uint64_t devPtr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(src_ptr));
        auto it = std::remove_if(
            g_halHostRegTable.begin(), g_halHostRegTable.end(), [devPtr](const HalHostRegEntry& entry) {
                return entry.isUb == 0 && entry.srcPtr == devPtr;
            });
        if (it != g_halHostRegTable.end()) {
            g_halHostRegTable.erase(it, g_halHostRegTable.end());
            HCCL_VM_INFO("halHostUnregister: removed registration for srcPtr={:#x}", devPtr);

            // 与注册对称: 通知 device 侧清除对应表项(错误处理 log-only, 不影响释放流程)
            UnregisterHalHostPayload payload{devPtr};
            uint8_t rspCmd = 0;
            RspUnregisterHalHostPayload rspPayload{};
            uint32_t rspLen = 0;
            uint64_t deviceKey = sim::runtime::GetCurrDeviceKey();
            if (sim::GetAicpuProcMgr(deviceKey).Request(
                    PIPE_CMD_UNREGISTER_HAL_HOST, &payload, sizeof(payload), rspCmd, &rspPayload, sizeof(rspPayload),
                    rspLen)
                != 0) {
                HCCL_VM_ERROR("halHostUnregister: Request PIPE_CMD_UNREGISTER_HAL_HOST failed, srcPtr={:#x}", devPtr);
            } else if (rspCmd != PIPE_RSP_UNREGISTER_HAL_HOST) {
                HCCL_VM_WARN("halHostUnregister: unexpected response cmd: 0x{:02x}, srcPtr={:#x}", rspCmd, devPtr);
            } else if (rspPayload.status != 0) {
                HCCL_VM_ERROR(
                    "halHostUnregister: device returned error status: {}, srcPtr={:#x}", rspPayload.status, devPtr);
            } else {
                HCCL_VM_INFO("halHostUnregister: device acknowledged unregistration, srcPtr={:#x}", devPtr);
            }
        }
    }

    sim::runtime::PhyMemBlock phyMem{};
    uint64_t offset = 0;
    if (!GetPhyMemBlockByVirPtr(src_ptr, offset, phyMem)) {
        HCCL_VM_INFO("halHostUnregister: src_ptr={:p} not a dev mem, skip", (void*)src_ptr);
        return DRV_ERROR_NONE;
    }

    sim::DeviceMemoryManager::GetInstance().ReleasePhyMem(phyMem.name, phyMem.device_id);

    // 清空 VirtualMemBlock.host_ptr，避免 unregister 后 GetDevMapperAddrByHostPtr 命中已失效映射
    uint64_t devPtr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(src_ptr));
    uint64_t deviceKey = sim::runtime::GetCurrDeviceKey();
    auto virMemRes = sim::runtime::Db::GetOneByPred<sim::runtime::VirtualMemBlock>(HcclSim::Storage::And(
        HcclSim::Storage::Le(&sim::runtime::VirtualMemBlock::dev_mapped_ptr, devPtr),
        HcclSim::Storage::Gt(&sim::runtime::VirtualMemBlock::dev_mapped_end_ptr, devPtr),
        HcclSim::Storage::Eq(&sim::runtime::VirtualMemBlock::src_type, (uint8_t)sim::runtime::VIR_MEM_TYPE_DEV),
        HcclSim::Storage::Eq(&sim::runtime::VirtualMemBlock::device_id, deviceKey),
        HcclSim::Storage::Eq(&sim::runtime::VirtualMemBlock::is_freed, uint64_t{0})));
    if (virMemRes.ok()) {
        (void)sim::runtime::Db::Update<sim::runtime::VirtualMemBlock>(
            HcclSim::Storage::Eq(&sim::runtime::VirtualMemBlock::id, virMemRes->id),
            HcclSim::Storage::Set(&sim::runtime::VirtualMemBlock::host_ptr, uint64_t{0}));
    }

    HCCL_VM_INFO("halHostUnregister: src_ptr={:p}, name={}", (void*)src_ptr, phyMem.name);
    return DRV_ERROR_NONE;
}

drvError_t halHostUnregisterEx(void* src_ptr, UINT32 devid, UINT32 flag) { return halHostUnregister(src_ptr, devid); }

drvError_t halMemAlloc(void** pp, unsigned long long size, unsigned long long flag)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halMemFree(void* pp)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halMemAdvise(DVdeviceptr ptr, size_t count, unsigned int type, DVdevice device)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halCheckProcessStatus(DVdevice device, processType_t process_type, processStatus_t status, bool* is_matched)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halCheckProcessStatusEx(
    DVdevice device, processType_t process_type, processStatus_t status, struct drv_process_status_output* out)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halMemGetAddressReserveRange(void** ptr, size_t* size, drv_mem_addr_reserve_type type, uint64_t flag)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halMemAddressReserve(void** ptr, size_t size, size_t alignment, void* addr, uint64_t flag)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halMemAddressFree(void* ptr)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halMemCreate(drv_mem_handle_t** handle, size_t size, const struct drv_mem_prop* prop, uint64_t flag)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halMemRelease(drv_mem_handle_t* handle)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halMemMap(void* ptr, size_t size, size_t offset, drv_mem_handle_t* handle, uint64_t flag)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halMemUnmap(void* ptr)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halMemSetAccess(void* ptr, size_t size, struct drv_mem_access_desc* desc, size_t count)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halMemGetAccess(void* ptr, struct drv_mem_location* location, uint64_t* flags)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halMemExportToShareableHandle(
    drv_mem_handle_t* handle, drv_mem_handle_type handle_type, uint64_t flags, uint64_t* shareable_handle)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halMemExportToShareableHandleV2(
    drv_mem_handle_t* handle, drv_mem_handle_type handle_type, uint64_t flags, struct MemShareHandle* share_handle)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halMemImportFromShareableHandle(uint64_t shareable_handle, uint32_t devid, drv_mem_handle_t** handle)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halMemImportFromShareableHandleV2(
    drv_mem_handle_type handle_type, struct MemShareHandle* share_handle, uint32_t devid, drv_mem_handle_t** handle)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halMemTransShareableHandle(
    drv_mem_handle_type handle_type, struct MemShareHandle* share_handle, uint32_t* server_id,
    uint64_t* shareable_handle)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halMemSetPidToShareableHandle(uint64_t shareable_handle, int pid[], uint32_t pid_num)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t
halMemShareHandleSetAttribute(uint64_t shareable_handle, enum ShareHandleAttrType type, struct ShareHandleAttr attr)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t
halMemShareHandleGetAttribute(uint64_t shareable_handle, enum ShareHandleAttrType type, struct ShareHandleAttr* attr)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halMemShareHandleInfoGet(uint64_t shareable_handle, struct ShareHandleGetInfo* info)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t
halMemGetAllocationGranularity(const struct drv_mem_prop* prop, drv_mem_granularity_options option, size_t* granularity)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

DVresult halMemGetInfoEx(DVdevice device, unsigned int type, struct MemInfo* info)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

DVresult halMemGetInfo(DVdevice device, unsigned int type, struct MemInfo* info)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halMemCtl(int type, void* param_value, size_t param_value_size, void* out_value, size_t* out_size_ret)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

// ================================================================================
// HDC 桩自洽化: 真实库 HDC 接口被 hcomm 经 dlopen(libascend_hal.so)+dlsym 解析到本桩,
// 原空壳返回成功但不回填 client/session/msg, 导致 RaHdcInit→RaHdcSendPid 因 session==NULL 失败(-22).
// 这里回填非空假句柄 + 伪造成功应答, 让 device 侧 HDC init 空转通过(HDC 腿不真传业务数据).
// ================================================================================

// 与 hcomm ra_hdc.h 布局一致的最小 MsgHead(仅取本桩用到的前几项, 到 msgDataLen 为止),
// 供 offsetof(struct MsgHead, msgDataLen)/字段强转使用
namespace {
    struct MsgHead {
        unsigned int opcode;
        int ret;
        union {
            unsigned int rsvd;
            unsigned int asyncReqId;
        };
        unsigned int msgDataLen;
    };
} // namespace

// 文件级静态伪造应答缓冲: halHdcSend 写入, drvHdcGetMsgBuffer 读回, 同一对象保证连通
static thread_local char g_hdcFakeReply[4096];

drvError_t drvHdcGetCapacity(struct drvHdcCapacity* capacity)
{
    // 与真实 ascend_hal_base.h 一致: 仅 chanType + maxSegment 两字段, 填合法值避免上层误判 0
    if (capacity != nullptr) {
        capacity->chanType = HDC_CHAN_TYPE_SOCKET;
        capacity->maxSegment = 64;
    }
    return DRV_ERROR_NONE;
}

// 用固定 magic 地址作非空假 client/session, 让上层 NULL 校验通过且可区分于野指针
static void* const HDC_FAKE_CLIENT = reinterpret_cast<void*>(0x1DC11E4Fu);
static void* const HDC_FAKE_SESSION = reinterpret_cast<void*>(0x1DC55E55u);

drvError_t drvHdcClientCreate(HDC_CLIENT* client, int maxSessionNum, int serviceType, int flag)
{
    if (client != nullptr) {
        *client = HDC_FAKE_CLIENT;
    }
    return DRV_ERROR_NONE;
}

drvError_t drvHdcClientDestroy(HDC_CLIENT client)
{
    (void)client;
    return DRV_ERROR_NONE;
}

drvError_t drvHdcSessionConnect(int peer_node, int peer_devid, HDC_CLIENT client, HDC_SESSION* session)
{
    (void)peer_node;
    (void)peer_devid;
    (void)client;
    if (session != nullptr) {
        *session = HDC_FAKE_SESSION;
    }
    return DRV_ERROR_NONE;
}

hdcError_t halHdcSessionConnectEx(int peer_node, int peer_devid, int peer_pid, HDC_CLIENT client, HDC_SESSION* pSession)
{
    (void)peer_node;
    (void)peer_devid;
    (void)peer_pid;
    (void)client;
    if (pSession != nullptr) {
        *pSession = HDC_FAKE_SESSION;
    }
    return DRV_ERROR_NONE;
}

drvError_t drvHdcServerCreate(int devid, int serviceType, HDC_SERVER* pServer)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t drvHdcServerDestroy(HDC_SERVER server)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t drvHdcSessionAccept(HDC_SERVER server, HDC_SESSION* session)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t drvHdcSessionClose(HDC_SESSION session)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t drvHdcAllocMsg(HDC_SESSION session, struct drvHdcMsg** ppMsg, int count)
{
    (void)session;
    // 按真实 drvHdcMsg{int count; drvHdcMsgBuf bufList[count]} 布局分配,
    // 使后续 drvHdcAddMsgBuffer 能把请求 buf 挂进 bufList[0], halHdcSend 据此伪造应答
    if (ppMsg != nullptr) {
        int n = (count > 0) ? count : 1;
        struct drvHdcMsg* m = reinterpret_cast<struct drvHdcMsg*>(
            calloc(1, sizeof(struct drvHdcMsg) + static_cast<size_t>(n) * sizeof(struct drvHdcMsgBuf)));
        if (m != nullptr) {
            m->count = n;
        }
        *ppMsg = m;
    }
    return DRV_ERROR_NONE;
}

drvError_t drvHdcFreeMsg(struct drvHdcMsg* msg)
{
    // 与本桩 drvHdcAllocMsg 的 calloc 配对释放
    free(msg);
    return DRV_ERROR_NONE;
}

drvError_t drvHdcReuseMsg(struct drvHdcMsg* msg)
{
    (void)msg;
    return DRV_ERROR_NONE;
}

drvError_t drvHdcAddMsgBuffer(struct drvHdcMsg* msg, char* pBuf, int len)
{
    // 真实布局: msg->bufList[0] 记录请求数据地址/长度, halHdcSend 从这里读请求头
    if (msg != nullptr && msg->count > 0) {
        msg->bufList[0].pBuf = pBuf;
        msg->bufList[0].len = len;
    }
    return DRV_ERROR_NONE;
}

drvError_t drvHdcGetMsgBuffer(struct drvHdcMsg* msg, int index, char** pBuf, int* pLen)
{
    (void)index;
    if (msg == nullptr || pBuf == nullptr || pLen == nullptr) {
        return DRV_ERROR_NONE;
    }
    // 返回文件级静态伪造应答缓冲: halHdcSend 已按请求 opcode 写入合法 MsgHead(见下),
    // 长度 = sizeof(MsgHead) + 请求 dataSize, 使上层 MsgHeadCheck(ret=0/opcode/len 匹配)通过
    *pBuf = g_hdcFakeReply;
    *pLen = *reinterpret_cast<int*>(g_hdcFakeReply + offsetof(struct MsgHead, msgDataLen))
            + static_cast<int>(sizeof(struct MsgHead));
    return DRV_ERROR_NONE;
}

drvError_t drvHdcRecvPeek(HDC_SESSION session, int* msgLen, int flag)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t drvHdcRecvBuf(HDC_SESSION session, char* pBuf, int bufLen, int* msgLen)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t drvHdcSetSessionReference(HDC_SESSION session)
{
    (void)session;
    return DRV_ERROR_NONE;
}

drvError_t drvHdcGetTrustedBasePath(int peer_node, int peer_devid, char* base_path, unsigned int path_len)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t drvHdcSendFile(
    int peer_node, int peer_devid, const char* file, const char* dst_path,
    void (*progress_notifier)(struct drvHdcProgInfo*))
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

void* drvHdcMallocEx(
    enum drvHdcMemType mem_type, void* addr, unsigned int align, unsigned int len, int devid, unsigned int flag)
{
    return nullptr;
}

drvError_t drvHdcFreeEx(enum drvHdcMemType mem_type, void* buf)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t drvHdcDmaMap(enum drvHdcMemType mem_type, void* buf, int devid)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t drvHdcDmaUnMap(enum drvHdcMemType mem_type, void* buf)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t drvHdcDmaReMap(enum drvHdcMemType mem_type, void* buf, int devid)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

/* hdc epoll func */
drvError_t drvHdcEpollCreate(int size, HDC_EPOLL* epoll)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t drvHdcEpollClose(HDC_EPOLL epoll)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t drvHdcEpollCtl(HDC_EPOLL epoll, int op, void* target, struct drvHdcEvent* event)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t drvHdcEpollWait(HDC_EPOLL epoll, struct drvHdcEvent* events, int maxevents, int timeout, int* eventnum)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halHdcGetSessionInfo(HDC_SESSION session, struct drvHdcSessionInfo* info)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

hdcError_t halHdcSend(HDC_SESSION session, struct drvHdcMsg* pMsg, UINT64 flag, UINT32 timeout)
{
    (void)session;
    (void)flag;
    (void)timeout;
    // 解析请求头, 按请求 opcode/dataSize 写一个 ret=0 的成功应答头到文件级伪造应答缓冲 g_hdcFakeReply,
    // 使后续 drvHdcGetMsgBuffer 返回的缓冲能通过上层 MsgHeadCheck(ret=0/opcode/len 匹配)。
    // 请求数据由 drvHdcAddMsgBuffer 挂进 bufList[0].pBuf, 其起始即上层组装的 MsgHead。
    if (pMsg != nullptr && pMsg->count > 0 && pMsg->bufList[0].pBuf != nullptr
        && pMsg->bufList[0].len >= static_cast<int>(sizeof(struct MsgHead))) {
        struct MsgHead* req = reinterpret_cast<struct MsgHead*>(pMsg->bufList[0].pBuf);
        struct MsgHead* rsp = reinterpret_cast<struct MsgHead*>(g_hdcFakeReply);
        rsp->opcode = req->opcode;
        rsp->ret = 0;
        rsp->msgDataLen = req->msgDataLen;
    }
    return DRV_ERROR_NONE;
}

hdcError_t halHdcFastSend(HDC_SESSION session, struct drvHdcFastSendMsg msg, UINT64 flag, UINT32 timeout)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

hdcError_t
halHdcRecv(HDC_SESSION session, struct drvHdcMsg* pMsg, int bufLen, UINT64 flag, int* recvBufCount, UINT32 timeout)
{
    (void)session;
    (void)pMsg;
    (void)bufLen;
    (void)flag;
    (void)timeout;
    // halHdcSend 已把伪造成功应答头写入 g_hdcFakeReply, 这里回填"收到 1 段"让上层走 getMsgBuffer 读应答
    if (recvBufCount != nullptr) {
        *recvBufCount = 1;
    }
    return DRV_ERROR_NONE;
}

hdcError_t halHdcRecvEx(
    HDC_SESSION session, struct drvHdcMsg* pMsg, int bufLen, int* recvBufCount, struct drvHdcRecvConfig* userConfig)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

hdcError_t halHdcFastRecv(HDC_SESSION session, struct drvHdcFastRecvMsg* msg, UINT64 flag, UINT32 timeout)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halHdcGetSessionAttr(HDC_SESSION session, int attr, int* value)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

hdcError_t halHdcGetServerAttr(HDC_SERVER server, int attr, int* value)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

hdcError_t halHdcNotifyRegister(int service_type, struct HdcSessionNotify* notify)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

void halHdcNotifyUnregister(int service_type) {}

hdcError_t halHdcSessionCloseEx(HDC_SESSION session, int type)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

int dsmi_cmd_get_network_device_info(
    int device_id, const char* inbuf, unsigned int size_in, char* outbuf, unsigned int* size_out)
{
    HCCL_VM_DEBUG("is empty.");
    return 0;
}

int log_read_by_type(int device_id, char* buf, unsigned int* size, int timeout, enum log_channel_type channel_type)
{
    HCCL_VM_DEBUG("is empty.");
    return 0;
}

int log_set_level(int device_id, int channel_type, unsigned int log_level)
{
    HCCL_VM_DEBUG("is empty.");
    return 0;
}

int log_get_channel_type(int device_id, int* channel_type_set, int* channel_type_num, int set_size)
{
    HCCL_VM_DEBUG("is empty.");
    return 0;
}

int log_read(int device_id, char* buf, unsigned int* size, int timeout)
{
    HCCL_VM_DEBUG("is empty.");
    return 0;
}

void* log_type_alloc_mem(uint32_t device_id, uint32_t type, uint32_t* size) { return nullptr; }
int prof_drv_get_channels(unsigned int device_id, channel_list_t* channels)
{
    HCCL_VM_DEBUG("is empty.");
    return 0;
}

int prof_drv_start(unsigned int device_id, unsigned int channel_id, struct prof_start_para* start_para)
{
    HCCL_VM_DEBUG("is empty.");
    return 0;
}

int prof_stop(unsigned int device_id, unsigned int channel_id)
{
    HCCL_VM_DEBUG("is empty.");
    return 0;
}

int prof_channel_read(unsigned int device_id, unsigned int channel_id, char* out_buf, unsigned int buf_size)
{
    HCCL_VM_DEBUG("is empty.");
    return 0;
}

int prof_channel_poll(struct prof_poll_info* out_buf, int num, int timeout)
{
    HCCL_VM_DEBUG("is empty.");
    return 0;
}

int halProfDataFlush(unsigned int device_id, unsigned int channel_id, unsigned int* data_len)
{
    HCCL_VM_DEBUG("is empty.");
    return 0;
}

int halBuffAlloc(uint64_t size, void** buff)
{
    HCCL_VM_DEBUG("is empty.");
    return 0;
}

drvError_t halBuffGet(Mbuf* mbuf, void* buf, unsigned long size)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

void halBuffPut(Mbuf* mbuf, void* buf) {}
int halBuffPoolGet(void* poolStart)
{
    HCCL_VM_DEBUG("is empty.");
    return 0;
}

int halBuffPoolPut(void* poolStart)
{
    HCCL_VM_DEBUG("is empty.");
    return 0;
}

int halMbufAllocEx(uint64_t size, unsigned int align, unsigned long flag, int grp_id, Mbuf** mbuf)
{
    HCCL_VM_DEBUG("is empty.");
    return 0;
}

int halMbufVerify(Mbuf* mbuf, unsigned int type)
{
    HCCL_VM_DEBUG("is empty.");
    return 0;
}

int halMbufBuild(void* buff, uint64_t len, Mbuf** mbuf)
{
    HCCL_VM_DEBUG("is empty.");
    return 0;
}

int halMbufUnBuild(Mbuf* mbuf, void** buff, uint64_t* len)
{
    HCCL_VM_DEBUG("is empty.");
    return 0;
}

drvError_t
halBufEventSubscribe(const char* grpName, unsigned int threadGrpId, unsigned int event_id, unsigned int devid)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halBufEventReport(const char* grpName)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halGrpCacheAlloc(const char* name, unsigned int devId, GrpCacheAllocPara* para)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halGrpCacheFree(const char* name, unsigned int devId)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

int halGrpQuery(GroupQueryCmdType cmd, void* inBuff, unsigned int inLen, void* outBuff, unsigned int* outLen)
{
    HCCL_VM_DEBUG("is empty.");
    return 0;
}

drvError_t halBuffProcCacheFree(unsigned long flag)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halBuffGetDQSPooInfo(struct mempool_t* mp, DqsPoolInfo* poolInfo)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halBuffGetDQSPooInfoById(unsigned int poolId, DqsPoolInfo* poolInfo)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halBuffCreateInterGrp(unsigned int grpId, const char* name, unsigned int len)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halBuffDestoryInterGrp(unsigned int grpId)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halGetMbufhandleforEnque(Mbuf* mbuf, uint64_t* handle)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halResourceIdAlloc(uint32_t devId, struct halResourceIdInputInfo* in, struct halResourceIdOutputInfo* out)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halResourceIdFree(uint32_t devId, struct halResourceIdInputInfo* in)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halResourceEnable(uint32_t devId, struct halResourceIdInputInfo* in)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halResourceDisable(uint32_t devId, struct halResourceIdInputInfo* in)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

namespace {
    // DPU→NPU 完成信号任务化：CpuTaskPipe 消费 THREAD_NOTIFY_RECORD_TO_NPU SQE 后，经halResourceConfig(DRV_NOTIFY_ID,
    // DRV_ID_RECORD) 通知 NPU 侧（业务 cpu_task_pipe.cc
    // ExecuteThreadNotifyRecordToNpu）。原空桩静默吞掉该信号，导致设备流/主流上等待本槽的 NOTIFY_WAIT（如 rank0 的
    // notifyId=8）位图永缺、runner 永久 HOLD。此处补齐任务化： 生成 NOTIFY_RECORD 落库（挂本进程 DPU 虚拟流，与 DpuSqe
    // 任务同流），供 runner 位图供血。 notifyId 沿用业务传入槽号（in->resourceId），与 device_sqe_parse 侧 WAIT
    // 任务的槽号同源。
    drvError_t HandleNotifyResourceRecord(uint32_t devId, const struct halResourceIdInputInfo* in)
    {
        const uint32_t notifySlot = in->resourceId;
        const uint64_t deviceKey = sim::runtime::g_cur_device_key;

        // DPU 线程上的 g_cur_comm_key 由 launch
        // 快照传递（sim_dpu_kernel_lib_mgr.cc），每线程终身等于其归属通信域（主域/协商子域各自的 CpuThread 各自
        // launch）——非 0 时为权威值， 直接取用并在该域内按 deviceKey 解 rank；为 0（快照缺失）时回退按 deviceKey
        // 反查Communicator 首行（一 device 多通信域时 front() 有歧义，仅作兜底，行为不劣于原实现）。
        uint64_t commId = 0;
        uint32_t rankId = 0;
        if (sim::runtime::g_cur_comm_key != 0) {
            commId = sim::runtime::g_cur_comm_key;
            if (!sim::runtime::GetCommRankByDeviceId(commId, deviceKey, rankId)) {
                HCCL_VM_WARN(
                    "{}: rankId not resolved, commId={:d}, deviceKey={:d}, fallback 0", __func__, commId, deviceKey);
            }
        } else {
            const auto members = sim::runtime::Db::GetByPred<sim::runtime::Communicator>(
                HcclSim::Storage::Eq(&sim::runtime::Communicator::device_id, deviceKey));
            if (members.ok() && members.value.has_value() && !members.value->empty()) {
                commId = members.value->front().id;
                rankId = members.value->front().rank_id;
            } else {
                HCCL_VM_WARN("{}: no communicator for deviceKey={:d}, commId/rankId fallback 0", __func__, deviceKey);
            }
        }

        // 归属流：deviceKey 纯公式，slot 取调用线程 launch 快照 TLS（wait 与数据任务共流保程序序）
        const uint64_t streamId = HcclSim::MakeDpuVirtualStreamId(deviceKey, sim::runtime::g_dpuThreadSlot);

        HcclTaskMetaData taskMetaData{};
        taskMetaData.taskType = HccLTaskMetaType::NOTIFY_RECORD;
        taskMetaData.profInfo = HcclTaskProfInfo(
            ProfTaskParamType::TASK_NOTIFY_RECORD, ProfLinkType::LINK_ONCHIP, ProfTransportType::TRANSPORT_LOCAL);
        taskMetaData.deviceId = deviceKey;
        taskMetaData.commId = commId;
        taskMetaData.rankId = rankId;
        taskMetaData.streamId = streamId;
        taskMetaData.taskSrc = TASK_SRC_DPU;
        taskMetaData.taskData.notify.notifyId = HcclSim::MakeNotifyTaskId(static_cast<uint32_t>(deviceKey), notifySlot);
        taskMetaData.taskData.notify.notifyCount = 0;
        if (sim::IsEstimateMode()) {
            taskMetaData.taskData.notify.srcDeviceId = rankId;
            taskMetaData.taskData.notify.dstDeviceId = rankId;
        } else {
            taskMetaData.taskData.notify.srcDeviceId = static_cast<uint32_t>(deviceKey);
            taskMetaData.taskData.notify.dstDeviceId = static_cast<uint32_t>(deviceKey);
        }

        uint32_t taskIndex = 0u;
        const auto insertRet = InsertTaskToCollection(&taskMetaData, &taskIndex);
        if (insertRet != HcclSim::HcclVmResult::HCCL_SIM_SUCCESS) {
            HCCL_VM_ERROR(
                "{}: InsertTaskToCollection failed, ret={:d}, notifySlot={:d}", __func__, static_cast<int>(insertRet),
                notifySlot);
            return DRV_ERROR_INNER_ERR;
        }

        HCCL_VM_INFO(
            "{}: notify record task inserted, devId={:d}, deviceKey={:d}, notifySlot={:d}, notifyTaskId={:#x}, "
            "commId={:d}, rankId={:d}, streamId={:d}, taskIndex={:d}",
            __func__, devId, deviceKey, notifySlot, taskMetaData.taskData.notify.notifyId, commId, rankId, streamId,
            taskIndex);
        return DRV_ERROR_NONE;
    }
} // namespace

drvError_t halResourceConfig(uint32_t devId, struct halResourceIdInputInfo* in, struct halResourceConfigInfo* para)
{
    if (in != nullptr && in->type == DRV_NOTIFY_ID && para != nullptr && para->prop == DRV_ID_RECORD) {
        return HandleNotifyResourceRecord(devId, in);
    }
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halResourceDetailQuery(uint32_t devId, struct halResourceIdInputInfo* in, struct halResourceDetailInfo* info)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halResourceIdCheck(struct drvResIdKey* info)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halResourceIdInfoGet(struct drvResIdKey* key, drvResIdProcType type, uint64_t* value)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halResourceIdRestore(struct drvResIdKey* info)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halTsdrvCtl(uint32_t devId, int cmd, void* param, size_t paramSize, void* out, size_t* outSize)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halSqCqAllocate(uint32_t devId, struct halSqCqInputInfo* in, struct halSqCqOutputInfo* out)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halSqCqFree(uint32_t devId, struct halSqCqFreeInfo* info)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halSqCqQuery(uint32_t devId, struct halSqCqQueryInfo* info)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halSqCqConfig(uint32_t devId, struct halSqCqConfigInfo* info)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halSqMemGet(uint32_t devId, struct halSqMemGetInput* in, struct halSqMemGetOutput* out)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halSqMsgSend(uint32_t devId, struct halSqMsgInfo* info)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halCqReportIrqWait(uint32_t devId, struct halReportInfoInput* in, struct halReportInfoOutput* out)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halCqReportGet(uint32_t devId, struct halReportGetInput* in, struct halReportGetOutput* out)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halReportRelease(uint32_t devId, struct halReportReleaseInfo* info)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halSqTaskSend(uint32_t devId, struct halTaskSendInfo* info)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halCqReportRecv(uint32_t devId, struct halReportRecvInfo* info)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halSqTaskArgsAsyncCopy(uint32_t devId, struct halSqTaskArgsInfo* info)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halAsyncDmaWqeCreate(uint32_t devId, struct halAsyncDmaInputPara* in, struct halAsyncDmaOutputPara* out)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halAsyncDmaWqeDestory(uint32_t devId, struct halAsyncDmaDestoryPara* para)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halAsyncDmaCreate(uint32_t devId, struct halAsyncDmaInputPara* in, struct halAsyncDmaOutputPara* out)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halAsyncDmaDestory(uint32_t devId, struct halAsyncDmaDestoryPara* para)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halCtl(int cmd, void* param_value, size_t param_value_size, void* out_value, size_t* out_size_ret)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halCdqCreate(unsigned int devId, unsigned int tsId, struct halCdqPara* cdqPara, unsigned int* queId)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halCdqDestroy(unsigned int devId, unsigned int tsId, unsigned int queId)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t
halCdqAllocBatch(unsigned int devId, unsigned int tsId, unsigned int queId, unsigned int timeout, unsigned int* batchId)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halCdqGetReadyBatch(const char* queName, DVdeviceptr* batchAddr, unsigned int* batchSize)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halCdqFreeBatch(const char* queName, DVdeviceptr batchAddr)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halCdqSetAbnormal(const char* queName)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halCdqGetInstance(const char* queName, unsigned int* instance)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halEschedDettachDevice(unsigned int devId)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halEschedCreateGrpEx(uint32_t devId, struct esched_grp_para* grpPara, unsigned int* grpId)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halEschedQueryInfo(
    unsigned int devId, ESCHED_QUERY_TYPE type, struct esched_input_info* inPut, struct esched_output_info* outPut)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t
halEschedSetGrpEventQos(unsigned int devId, unsigned int grpId, EVENT_ID eventId, struct event_sched_grp_qos* qos)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halEschedSetEventPriority(unsigned int devId, EVENT_ID eventId, SCHEDULE_PRIORITY priority)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halEschedRegisterFinishFunc(
    unsigned int grpId, unsigned int event_id,
    void (*finishFunc)(unsigned int devId, unsigned int grpId, unsigned int event_id, unsigned int subevent_id))
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halEschedDumpEventTrace(unsigned int devId, char* buff, unsigned int buffLen, unsigned int* dataLen)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halEschedTraceRecord(unsigned int devId, const char* recordReason, const char* key)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halEschedSubmitEvent(unsigned int devId, struct event_summary* event)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halEschedSubmitEventToThread(uint32_t devId, struct event_summary* event)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halEschedSubmitEventBatch(
    unsigned int devId, SUBMIT_FLAG flag, struct event_summary* events, unsigned int event_num,
    unsigned int* succ_event_num)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t
halEschedSubmitEventSync(unsigned int devId, struct event_summary* event, int timeout, struct event_reply* reply)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halEschedThreadSwapout(unsigned int devId, unsigned int grpId, unsigned int threadId)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halEschedThreadGiveup(unsigned int devId, unsigned int grpId, unsigned int threadId)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halEschedGetEvent(
    unsigned int devId, unsigned int grpId, unsigned int threadId, EVENT_ID eventId, struct event_info* event)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t
halEschedAckEvent(unsigned int devId, EVENT_ID eventId, unsigned int subeventId, char* msg, unsigned int msgLen)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halEschedRegisterAckFunc(
    unsigned int grpId, EVENT_ID eventId,
    void (*ackFunc)(unsigned int devId, unsigned int subevent_id, char* msg, unsigned int msgLen))
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halEschedTableAddEntry(
    unsigned int devId, unsigned int tableId, struct esched_table_key* key, struct esched_table_entry* entry)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halEschedTableDelEntry(unsigned int devId, unsigned int tableId, struct esched_table_key* key)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halEschedTableQueryEntryStat(
    unsigned int devId, unsigned int tableId, struct esched_table_key* key, struct esched_table_key_entry_stat* stat)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halQueueSubEvent(struct QueueSubPara* subPara)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halQueueUnsubEvent(struct QueueUnsubPara* unsubPara)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halQueueCreate(unsigned int devId, const QueueAttr* queAttr, unsigned int* qid)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halQueueGrant(unsigned int devId, int qid, int pid, QueueShareAttr attr)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halQueueAttach(unsigned int devId, unsigned int qid, int timeOut)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halQueueEnQueue(unsigned int devId, unsigned int qid, void* mbuf)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halQueueDeQueue(unsigned int devId, unsigned int qid, void** mbuf)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halQueueSubscribe(unsigned int devId, unsigned int qid, unsigned int groupId, int type)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halQueueUnsubscribe(unsigned int devId, unsigned int qid)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halQueueSubF2NFEvent(unsigned int devId, unsigned int qid, unsigned int groupId)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halQueueUnsubF2NFEvent(unsigned int devId, unsigned int qid)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halQueueGetQidbyName(unsigned int devId, const char* name, unsigned int* qid)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halQueueCtrlEvent(struct QueueSubscriber* subscriber, QUE_EVENT_CMD cmdType)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halQueuePeek(unsigned int devId, unsigned int qid, uint64_t* buf_len, int timeout)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t
halQueuePeekData(unsigned int devId, unsigned int qid, unsigned int flag, QueuePeekDataType type, void** mbuf)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halQueueEnQueueBuff(unsigned int devId, unsigned int qid, struct buff_iovec* vector, int timeout)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halQueueDeQueueBuff(unsigned int devId, unsigned int qid, struct buff_iovec* vector, int timeout)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halEventProc(unsigned int devId, struct event_info* event)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halDrvEventThreadInit(unsigned int devId)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halDrvEventThreadUninit(unsigned int devId)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t
halQueueQuery(unsigned int devId, QueueQueryCmdType cmd, QueueQueryInputPara* inPut, QueueQueryOutputPara* outPut)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halQueueSet(unsigned int devId, QueueSetCmdType cmd, QueueSetInputPara* input)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halBufferModeNotify(PSM_STATUS status, void* rsv)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halQueueModeNotify(PSM_STATUS status, void* rsv)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halQueueExport(unsigned int devId, unsigned int qid, struct shareQueInfo* queInfo)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halQueueUnexport(unsigned int devId, unsigned int qid, struct shareQueInfo* queInfo)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halQueueImport(unsigned int devId, struct shareQueInfo* queInfo, unsigned int* qid)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halQueueUnimport(unsigned int devId, unsigned int qid, struct shareQueInfo* queInfo)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halQueueGetDqsQueInfo(unsigned int devId, unsigned int qid, DqsQueueInfo* info)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halNotifyGetInfo(uint32_t devId, uint32_t tsId, uint32_t type, uint32_t* val)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halGetChipCount(int* chip_count)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halGetChipList(int chip_list[], int count)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halGetDeviceCountFromChip(int chip_id, int* device_count)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halGetDeviceFromChip(int chip_id, int device_list[], int count)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halGetChipFromDevice(int device_id, int* chip_id)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halGetChipInfo(unsigned int devId, halChipInfo* chipInfo)
{
    if (chipInfo == nullptr) {
        HCCL_VM_ERROR("invalid param, chipInfo is nullptr, devId={}", devId);
        return DRV_ERROR_INVALID_VALUE;
    }

    sim::runtime::Device locDevice{};
    if (sim::runtime::GetDeviceByPhysicalId(devId, locDevice) != ACL_SUCCESS) {
        HCCL_VM_ERROR("get device by physic id {} failed.", devId);
        return DRV_ERROR_NO_DEVICE;
    }

    strncpy(reinterpret_cast<char*>(chipInfo->type), locDevice.soc_version, MAX_CHIP_NAME - 1);
    chipInfo->type[MAX_CHIP_NAME - 1] = '\0';

    HCCL_VM_INFO("get chipInfo success, devId={}, chipInfo->type={}", devId, reinterpret_cast<char*>(chipInfo->type));

    return DRV_ERROR_NONE;
}

int32_t halMapErrorCode(drvError_t code)
{
    HCCL_VM_DEBUG("is empty.");
    return 0;
}

drvError_t halGetVdevNum(uint32_t* num_dev)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halGetDevNumEx(uint32_t hw_type, uint32_t* devNum)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halGetVdevIDs(uint32_t* devices, uint32_t len)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halGetDevIDsEx(uint32_t hw_type, uint32_t* devices, uint32_t len)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halGetFaultEvent(
    uint32_t devId, struct halEventFilter* filter, struct halFaultEventInfo* eventInfo, uint32_t len,
    uint32_t* eventCount)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t
halReadFaultEvent(int32_t devId, int timeout, struct halEventFilter* filter, struct halFaultEventInfo* eventInfo)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halParseSDID(uint32_t sdid, struct halSDIDParseInfo* sdid_parse)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

int uadk_crypto_update(void* ctx_, size_t src_len, size_t* dst_len)
{
    HCCL_VM_DEBUG("is empty.");
    return 0;
}

void uadk_crypto_free(void* ctx_) {}

void uadk_crypto_ctx_deinit(void* ctx)
{
    HCCL_VM_DEBUG("is empty.");
    return;
}

bool halSupportFeature(uint32_t devId, drvFeature_t type)
{
    HCCL_VM_DEBUG("is empty.");
    return true;
}

drvError_t halGetHostID(uint32_t* host_id)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

int halGetUserConfig(unsigned int devId, const char* name, unsigned char* buf, unsigned int* bufSize)
{
    HCCL_VM_DEBUG("is empty.");
    return 0;
}

int halSetUserConfig(unsigned int devId, const char* name, unsigned char* buf, unsigned int bufSize)
{
    HCCL_VM_DEBUG("is empty.");
    return 0;
}

int halClearUserConfig(unsigned int devId, const char* name)
{
    HCCL_VM_DEBUG("is empty.");
    return 0;
}

int halGetDeviceVfMax(unsigned int devId, unsigned int* vf_max_num)
{
    HCCL_VM_DEBUG("is empty.");
    return 0;
}

int halGetDeviceVfList(unsigned int devId, unsigned int* vf_list, unsigned int list_len, unsigned int* vf_num)
{
    HCCL_VM_DEBUG("is empty.");
    return 0;
}

int halTsDevRecord(unsigned int devId, unsigned int tsId, unsigned int record_type, unsigned int record_Id)
{
    HCCL_VM_DEBUG("is empty.");
    return 0;
}

DVresult halMemInitSvmDevice(int hostpid, unsigned int vfid, unsigned int dev_id)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

DVresult halMemBindSibling(int hostPid, int aicpuPid, unsigned int vfid, unsigned int dev_id, unsigned int flag)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halResMap(unsigned int devId, struct res_map_info* res_info, unsigned long* va, unsigned int* len)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halResUnmap(unsigned int devId, struct res_map_info* res_info)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halResRead(unsigned int dev_id, struct res_map_info* res_info, void* data, unsigned int len)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halResWrite(unsigned int dev_id, struct res_map_info* res_info, void* data, unsigned int len)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halStreamBackup(uint32_t dev_id, struct stream_backup_info* in)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halStreamRestore(uint32_t dev_id, struct stream_backup_info* in)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

int halBuffAllocAlignEx(uint64_t size, unsigned int align, unsigned long flag, int grp_id, void** buff)
{
    HCCL_VM_DEBUG("is empty.");
    return 0;
}

int halBuffFree(void* buff)
{
    HCCL_VM_DEBUG("is empty.");
    return 0;
}

drvError_t halEschedAttachDevice(unsigned int devId)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halEschedCreateGrp(unsigned int devId, unsigned int grpId, GROUP_TYPE type)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t
halEschedSubscribeEvent(unsigned int devId, unsigned int grpId, unsigned int threadId, unsigned long long eventBitmap)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t
halEschedWaitEvent(unsigned int devId, unsigned int grpId, unsigned int threadId, int timeout, struct event_info* event)
{
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

// ================================================================================
// 方案①假库符号覆盖补齐: 以下 5 个符号由 hcomm DlHalApi* 经 dlsym 无空指针检查地直接装载,
// 缺失会使函数指针为 NULL(静默失效, 仅在实际调用时崩), 违背假库"缺符号即响亮报错"的原则,
// 故显式提供空桩。当前 host 直通拓扑探测链路未用到这些接口, 一律返回 NOT_SUPPORT 静默兜底。

// hcomm dl_hal_function.c:51 转型为 int(unsigned int udevId, unsigned int* phyDevId)
// (pkg_inc 头文件未公开此符号, 签名以 hcomm 消费侧函数指针转型为准)
int halGetPhyDevIdByUdevId(unsigned int udevId, unsigned int* phyDevId)
{
    HCCL_VM_WARN("halGetPhyDevIdByUdevId not supported in sim (udevId={})", udevId);
    return DRV_ERROR_NOT_SUPPORT;
}

drvError_t halMemRegUbSegment(uint32_t devid, uint64_t va, uint64_t size)
{
    HCCL_VM_WARN("halMemRegUbSegment not supported in sim (devid={}, va={:#x}, size={})", devid, va, size);
    return DRV_ERROR_NOT_SUPPORT;
}

drvError_t halMemUnRegUbSegment(uint32_t devid, uint64_t va, uint64_t size)
{
    HCCL_VM_WARN("halMemUnRegUbSegment not supported in sim (devid={}, va={:#x})", devid, va);
    return DRV_ERROR_NOT_SUPPORT;
}

drvError_t halResAddrMapV2(unsigned int devId, struct res_map_info_in* resInfoIn, struct res_map_info_out* resInfoOut)
{
    HCCL_VM_WARN("halResAddrMapV2 not supported in sim (devId={})", devId);
    return DRV_ERROR_NOT_SUPPORT;
}

drvError_t halResAddrUnmapV2(unsigned int devId, struct res_map_info_in* resInfoIn)
{
    HCCL_VM_WARN("halResAddrUnmapV2 not supported in sim (devId={})", devId);
    return DRV_ERROR_NOT_SUPPORT;
}

#ifdef __cplusplus
}
#endif // __cplusplus
