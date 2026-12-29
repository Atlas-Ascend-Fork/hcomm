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
#define HCCL_VM_MODULE "NOTIFY_STUB"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <thread>
#include <mutex>
#include <unistd.h>
#include <utility>
#include <vector>

#include "acl/acl_base.h"
#include "acl/acl_rt.h"
#include "operation_data/operation_data_ops.h"
#include "store_sim_store_pub.h"
#include "resource_limit_manager.h"
#include "sim_log.h"
#include "stat/res_stat.h"
#include "runtime/base.h"
#include "runtime/event.h"
#include "runtime_state/db_sim_runner_ops.h"
#include "runtime_state/db_sim_runner_common.h"
#include "device_spec/device_spec_types.h"
#include "storage/table_access.h"
#include "sim_capacity_limits.h"
#include "store_sim_run_mode.h"
#include "sim_task_identity.h"
#include "runtime_model_stub.h"
#include "sim_common_defs.h"

namespace {

class DeviceNotifyIdAllocator {
public:
    bool Allocate(uint32_t& deviceNotifyId)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (nextId_ >= HCCL_VM_DEVICE_NOTIFY_ID_CAPACITY) {
            if (!freeList_.empty()) {
                deviceNotifyId = freeList_.back();
                freeList_.pop_back();
                return true;
            }
            return false;
        }
        deviceNotifyId = nextId_++;
        return true;
    }

    void Release(uint32_t deviceNotifyId)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        freeList_.push_back(deviceNotifyId);
    }

private:
    std::mutex mutex_;
    uint32_t nextId_ = 0;
    std::vector<uint32_t> freeList_;
};

DeviceNotifyIdAllocator g_deviceNotifyIds;

constexpr uint32_t STANDALONE_TASK_WAIT_TIMEOUT_MS = 30000U;
constexpr uint32_t STANDALONE_TASK_WAIT_INTERVAL_MS = 1U;

aclError WaitStandaloneTasks()
{
    const uint32_t pid = static_cast<uint32_t>(getpid());
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(STANDALONE_TASK_WAIT_TIMEOUT_MS);
    while (true) {
        auto tasks = HcclSim::Storage::Select<sim::operation::OpTaskTab>(
            HcclSim::Storage::TableScope::Process(pid), HcclSim::Storage::All<sim::operation::OpTaskTab>());
        if (!tasks.ok()) {
            HCCL_VM_ERROR("query standalone tasks failed, pid={:d}", pid);
            return ACL_ERROR_INTERNAL_ERROR;
        }

        bool hasPendingTask = false;
        for (const auto& task : *tasks.value) {
            if (sim::operation::IsOpTaskFailed(task.isDone)) {
                HCCL_VM_ERROR("standalone task failed, pid={:d}, taskId={:d}", pid, task.id);
                return ACL_ERROR_INTERNAL_ERROR;
            }
            hasPendingTask = hasPendingTask || sim::operation::IsOpTaskPending(task.isDone);
        }
        if (!hasPendingTask) {
            return ACL_SUCCESS;
        }
        if (std::chrono::steady_clock::now() >= deadline) {
            HCCL_VM_ERROR("wait standalone tasks timeout, pid={:d}", pid);
            return ACL_ERROR_INTERNAL_ERROR;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(STANDALONE_TASK_WAIT_INTERVAL_MS));
    }
}

bool GetNotifyTaskId(aclrtNotify notify, uint64_t& notifyTaskId)
{
    uint64_t storageId = (uint32_t)(uintptr_t)notify;
    auto record = sim::runtime::Db::GetById<sim::runtime::Notify>(storageId);
    if (!record.ok()) {
        HCCL_VM_ERROR("notify not found:{:d}", storageId);
        return false;
    }
    notifyTaskId = record->device_notify_seq;
    return true;
}

// 解析 notify 任务的通信域身份（commId 兼入参/出参，为 0 时回退默认通信域）
static bool ResolveNotifyCommIdentity(uint64_t& commId, uint32_t deviceId, uint32_t& rankId)
{
    if (commId != 0) {
        return sim::runtime::GetCommRankByDeviceId(commId, deviceId, rankId);
    }

    // 未经过算子入口劫持（如 HcclBarrier）时 commId 为 0：
    // 按 deviceId 查 Communicator 表取首行作默认身份，commId 回写供任务标注
    auto members = sim::runtime::Db::GetByPred<sim::runtime::Communicator>(
        HcclSim::Storage::Eq(&sim::runtime::Communicator::device_id, deviceId));
    if (!members.ok() || !members.value.has_value() || members->empty()) {
        HCCL_VM_ERROR("notify fallback found no communicator, deviceId={}", deviceId);
        return false;
    }
    commId = members->front().id;
    rankId = members->front().rank_id;
    HCCL_VM_WARN(
        "notify task falls back to default communicator, commId={}, rankId={}, deviceId={}", commId, rankId, deviceId);
    return true;
}

} // namespace

#ifdef __cplusplus
extern "C" {
#endif // __cplusplus

void PrintTaskMetaData(const HcclTaskMetaData& taskMeta)
{
    pid_t pid = getpid();
    HcclSim::Eid rmEidTmp{};
    HcclSim::Eid lcEidTmp{};
    (void)memcpy(rmEidTmp.raw, taskMeta.rmEid, HcclSim::URMA_EID_LEN);
    (void)memcpy(lcEidTmp.raw, taskMeta.lcEid, HcclSim::URMA_EID_LEN);
    const std::string eidInfo = ", rmEid[" + HcclSim::IpAddress(rmEidTmp).EidToHexString() + "], lcEid["
                                + HcclSim::IpAddress(lcEidTmp).EidToHexString() + "]";
    switch (taskMeta.taskType) {
        case HccLTaskMetaType::MEM_CPY:
            HCCL_VM_INFO(
                "pid[{}]: deviceId[{}], commId[{}], rankId[{}], streamId[{}], taskType[MEM_CPY], jettyId[{}], "
                "srcOffset[{}], dstOffset[{}], len[{}], srcDeviceId[{}], dstDeviceId[{}]{}",
                pid, taskMeta.deviceId, taskMeta.commId, taskMeta.rankId, taskMeta.streamId, taskMeta.jettyId,
                taskMeta.taskData.transMem.srcOffset, taskMeta.taskData.transMem.dstOffset,
                taskMeta.taskData.transMem.len, taskMeta.taskData.transMem.srcDeviceId,
                taskMeta.taskData.transMem.dstDeviceId, eidInfo);
            break;
        case HccLTaskMetaType::REDUCE:
            HCCL_VM_INFO(
                "pid[{}]: deviceId[{}], commId[{}], rankId[{}], streamId[{}], taskType[REDUCE], jettyId[{}], "
                "srcOffset[{}], dstOffset[{}], len[{}], srcDeviceId[{}], dstDeviceId[{}], reduceOp[{}], dataType[{}]{}",
                pid, taskMeta.deviceId, taskMeta.commId, taskMeta.rankId, taskMeta.streamId, taskMeta.jettyId,
                taskMeta.taskData.reduce.srcOffset, taskMeta.taskData.reduce.dstOffset,
                taskMeta.taskData.reduce.dataCount, taskMeta.taskData.reduce.srcDeviceId,
                taskMeta.taskData.reduce.dstDeviceId, taskMeta.taskData.reduce.reduceOp,
                taskMeta.taskData.reduce.dataType, eidInfo);
            break;
        case HccLTaskMetaType::NOTIFY_WAIT:
            HCCL_VM_INFO(
                "pid[{}]: deviceId[{}], commId[{}], rankId[{}], streamId[{}], taskType[NOTIFY_WAIT], jettyId[{}], "
                "notifyId[{}], recordDeviceId[{}], waitDeviceId[{}]{}",
                pid, taskMeta.deviceId, taskMeta.commId, taskMeta.rankId, taskMeta.streamId, taskMeta.jettyId,
                taskMeta.taskData.notify.notifyId, taskMeta.taskData.notify.srcDeviceId,
                taskMeta.taskData.notify.dstDeviceId, eidInfo);
            break;
        case HccLTaskMetaType::NOTIFY_RECORD:
            HCCL_VM_INFO(
                "pid[{}]: deviceId[{}], commId[{}], rankId[{}], streamId[{}], taskType[NOTIFY_RECORD], jettyId[{}], "
                "notifyId[{}], recordDeviceId[{}], waitDeviceId[{}]{}",
                pid, taskMeta.deviceId, taskMeta.commId, taskMeta.rankId, taskMeta.streamId, taskMeta.jettyId,
                taskMeta.taskData.notify.notifyId, taskMeta.taskData.notify.srcDeviceId,
                taskMeta.taskData.notify.dstDeviceId, eidInfo);
            break;
        default:
            break;
    }
}

aclError aclrtCreateNotify(aclrtNotify* notify, uint64_t flag)
{
    (void)flag;
    auto serverId = sim::runtime::GetCurServerId();
    if (serverId == 0) {
        return ACL_ERROR_INVALID_PARAM;
    }
    sim::runtime::Runner runner;
    if (!sim::runtime::GetCurrRunnerTls(serverId, runner)) {
        return ACL_ERROR_INVALID_PARAM;
    }
    if (runner.current_ctx_id == 0) {
        HCCL_VM_ERROR("invalid param");
        return ACL_ERROR_INVALID_PARAM;
    }
    auto currCtx = sim::runtime::Db::GetById<sim::runtime::Context>(runner.current_ctx_id);
    if (!currCtx.ok()) {
        HCCL_VM_ERROR("CurrContext not found:{:d}", runner.current_ctx_id);
        return ACL_ERROR_INVALID_PARAM;
    }

    auto& currCtxId = currCtx.value->id;

    // 复用当前 Context 的设备主键；读取 Device 后按逻辑设备号确定 Notify 所属 rank。
    const auto currentDevice = sim::runtime::Db::GetById<sim::runtime::Device>(currCtx.value->device_id);
    if (!currentDevice.ok()) {
        HCCL_VM_ERROR("current device not found for notify");
        return ACL_ERROR_INVALID_PARAM;
    }

    uint32_t deviceNotifyId = 0;
    if (!g_deviceNotifyIds.Allocate(deviceNotifyId)) {
        // 真机 Notify 硬件 ID 资源耗尽时 runtime 返回 ACL_ERROR_RT_NO_NOTIFY_RESOURCE(207009)
        HCCL_VM_ERROR("device notify id exhausted, capacity {}", HCCL_VM_DEVICE_NOTIFY_ID_CAPACITY);
        return ACL_ERROR_RT_NO_NOTIFY_RESOURCE;
    }

    if (!HCCL_VM_ACQUIRE_NOTIFY(currCtx.value->device_id)) {
        // 每卡 Notify 容量门禁超限，与真机资源耗尽错误码保持一致(207009)
        g_deviceNotifyIds.Release(deviceNotifyId);
        return ACL_ERROR_RT_NO_NOTIFY_RESOURCE;
    }

    sim::runtime::Notify tmp{};
    tmp.create_ctx_id = currCtxId;
    tmp.device_id = currCtx.value->device_id;
    tmp.device_notify_seq = HcclSim::MakeNotifyTaskId(currentDevice.value->id, deviceNotifyId);
    tmp.value = 0;
    tmp.id = 0;
    auto inserted = sim::runtime::Db::Add<sim::runtime::Notify>(tmp);
    if (!inserted.ok() || !inserted.value.has_value()) {
        HCCL_VM_RELEASE_NOTIFY(currCtx.value->device_id);
        g_deviceNotifyIds.Release(deviceNotifyId);
        HCCL_VM_ERROR("failed to record notify for context:{:d}", currCtxId);
        return ACL_ERROR_INTERNAL_ERROR;
    }
    auto res = inserted.value->value;

    *notify = (aclrtNotify)res;
    HCCL_VM_STAT_NOTIFY_ALLOC(tmp.device_id);
    HCCL_VM_DEBUG("id:{:d}", res);
    return ACL_SUCCESS;
}

aclError aclrtDestroyNotify(aclrtNotify notify)
{
    const uint64_t storageId = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(notify));
    HCCL_VM_DEBUG("notify: {:d}", storageId);
    const auto record = sim::runtime::Db::GetById<sim::runtime::Notify>(storageId);
    auto deleted
        = sim::runtime::Db::Delete<sim::runtime::Notify>(HcclSim::Storage::Eq(&sim::runtime::Notify::id, storageId));
    if (!deleted.ok() || !deleted.value.has_value() || *deleted.value == 0) {
        HCCL_VM_ERROR("failed to destroy notify:{:d}", storageId);
        return ACL_ERROR_INTERNAL_ERROR;
    }
    HCCL_VM_RELEASE_NOTIFY(record->device_id);
    if (record.ok()) {
        g_deviceNotifyIds.Release(HcclSim::GetDeviceNotifyId(record->device_notify_seq));
    }

    HCCL_VM_STAT_NOTIFY_FREE(record->device_id);
    return ACL_SUCCESS;
}

aclError aclrtGetNotifyId(aclrtNotify notify, uint32_t* notifyId)
{
    if (notifyId == nullptr) {
        return ACL_ERROR_INVALID_PARAM;
    }
    uint64_t notifyTaskId = 0;
    if (!GetNotifyTaskId(notify, notifyTaskId)) {
        return ACL_ERROR_INVALID_PARAM;
    }
    *notifyId = HcclSim::GetDeviceNotifyId(notifyTaskId);
    HCCL_VM_DEBUG("notifyId: {:d}", *notifyId);
    return ACL_SUCCESS;
}

static aclError InsertNotifyTask(HcclTaskMetaData task, uint64_t storageId = 0)
{
    if (task.taskType == HccLTaskMetaType::NOTIFY_WAIT) {
        // 按存储主键复位。MariaDB 和 SQLite 均按命中行计数，原值为 0 时仍计为命中。
        auto res = sim::runtime::Db::Update<sim::runtime::Notify>(
            HcclSim::Storage::Eq(&sim::runtime::Notify::id, storageId),
            HcclSim::Storage::Set(&sim::runtime::Notify::value, 0));
        if (!res.ok()) {
            HCCL_VM_ERROR("Failed to reset notify, storageId={}", storageId);
            return ACL_ERROR_INVALID_PARAM;
        }
    }
    uint32_t index = 0;
    return InsertTaskToCollection(&task, &index) == HcclSim::HcclVmResult::HCCL_SIM_SUCCESS ? ACL_SUCCESS :
                                                                                              ACL_ERROR_INTERNAL_ERROR;
}

aclError aclrtRecordNotify(aclrtNotify notify, aclrtStream stream)
{
    uint64_t streamId = reinterpret_cast<uint64_t>(stream);
    uint64_t notifyId = 0;
    if (!GetNotifyTaskId(notify, notifyId)) {
        return ACL_ERROR_INVALID_PARAM;
    }

    uint32_t deviceId = (uint32_t)sim::runtime::GetCurrDeviceId();

    HcclTaskMetaData taskMetaData;
    taskMetaData.taskType = HccLTaskMetaType::NOTIFY_RECORD;
    taskMetaData.profInfo = HcclTaskProfInfo(
        ProfTaskParamType::TASK_NOTIFY_RECORD, ProfLinkType::LINK_ONCHIP,
        ProfTransportType::TRANSPORT_LOCAL); // hcomm 本地 NotifyRecord
    taskMetaData.deviceId = deviceId;
    taskMetaData.commId = sim::runtime::g_cur_comm_key;
    if (!ResolveNotifyCommIdentity(taskMetaData.commId, deviceId, taskMetaData.rankId)) {
        HCCL_VM_ERROR("notify record task has no valid communicator, deviceId={}", deviceId);
        return ACL_ERROR_INVALID_PARAM;
    }
    taskMetaData.streamId = streamId;
    taskMetaData.taskData.notify.notifyId = notifyId;
    taskMetaData.taskData.notify.notifyCount = 0; // notify value
    // 评估模式: deviceId字段承载通信域rankId; 主线保持真实deviceId供checker/runner消费
    if (sim::IsEstimateMode()) {
        taskMetaData.taskData.notify.srcDeviceId = taskMetaData.rankId;
        taskMetaData.taskData.notify.dstDeviceId = taskMetaData.rankId;
    } else {
        taskMetaData.taskData.notify.srcDeviceId = deviceId;
        taskMetaData.taskData.notify.dstDeviceId = deviceId;
    }
    PrintTaskMetaData(taskMetaData);

    if (graph::ShouldDeferTaskToModel(streamId)) {
        return graph::AddTaskToModel(
                   streamId,
                   [taskMetaData] {
                       return InsertNotifyTask(taskMetaData) == ACL_SUCCESS;
                   }) ?
                   ACL_SUCCESS :
                   ACL_ERROR_INTERNAL_ERROR;
    }
    return InsertNotifyTask(taskMetaData);
}

aclError aclrtWaitAndResetNotify(aclrtNotify notify, aclrtStream stream, uint32_t timeout)
{
    (void)timeout;
    uint64_t streamId = reinterpret_cast<uint64_t>(stream);
    const uint64_t storageId = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(notify));
    uint64_t notifyId = 0;
    if (!GetNotifyTaskId(notify, notifyId)) {
        return ACL_ERROR_INVALID_PARAM;
    }

    uint32_t deviceId = (uint32_t)sim::runtime::GetCurrDeviceId();

    // Only standalone HiXL uses this path. Ordinary HCCL must retain its communicator
    // identity and normal Runtime Notify task flow, even before a communicator is active.
    const char* phase = std::getenv("HCCL_VM_HIXL_OPERATION");
    if (sim::runtime::g_cur_comm_key == 0 && HcclSim::IsHixlCtpEnabled() && phase != nullptr
        && (std::strcmp(phase, "write") == 0 || std::strcmp(phase, "read") == 0)) {
        HcclTaskMetaData wait{};
        wait.taskType = HccLTaskMetaType::NOTIFY_WAIT;
        wait.commId = HcclSim::HCOMM_LEVEL2_CAPTURE_ID;
        wait.deviceId = sim::runtime::GetCurrDeviceKey();
        uint64_t serverId = 0U;
        if (!sim::runtime::GetRankIdByMPI(wait.rankId, serverId)) {
            return ACL_ERROR_INVALID_PARAM;
        }
        wait.streamId = streamId;
        wait.captureLevel = 2U;
        wait.validationPhase = std::strcmp(phase, "write") == 0 ? 1U : 2U;
        wait.captureKind = 2U;
        wait.taskData.notify.notifyId = notifyId;
        wait.taskData.notify.srcDeviceId = static_cast<uint32_t>(wait.deviceId);
        wait.taskData.notify.dstDeviceId = static_cast<uint32_t>(wait.deviceId);
        uint32_t index = 0U;
        if (InsertTaskToCollection(&wait, &index) != HcclSim::HCCL_SIM_SUCCESS) {
            return ACL_ERROR_INTERNAL_ERROR;
        }
        const aclError waitResult = WaitStandaloneTasks();
        if (waitResult != ACL_SUCCESS) {
            return waitResult;
        }
        auto resetResult = sim::runtime::Db::Update<sim::runtime::Notify>(
            HcclSim::Storage::Eq(&sim::runtime::Notify::id, storageId),
            HcclSim::Storage::Set(&sim::runtime::Notify::value, 0));
        if (!resetResult.ok()) {
            HCCL_VM_ERROR("notify not found:{:d}", storageId);
            return ACL_ERROR_INVALID_PARAM;
        }
        HCCL_VM_DEBUG("reset standalone notify, id={:d}, streamId={:d}", storageId, streamId);
        return ACL_SUCCESS;
    }

    HcclTaskMetaData taskMetaData;
    taskMetaData.taskType = HccLTaskMetaType::NOTIFY_WAIT;
    taskMetaData.profInfo = HcclTaskProfInfo(
        ProfTaskParamType::TASK_NOTIFY_WAIT, ProfLinkType::LINK_ONCHIP,
        ProfTransportType::TRANSPORT_LOCAL); // hcomm 本地 NotifyWait
    taskMetaData.deviceId = deviceId;
    taskMetaData.commId = sim::runtime::g_cur_comm_key;
    if (!ResolveNotifyCommIdentity(taskMetaData.commId, deviceId, taskMetaData.rankId)) {
        HCCL_VM_ERROR("notify wait task has no valid communicator, deviceId={}", deviceId);
        return ACL_ERROR_INVALID_PARAM;
    }
    taskMetaData.streamId = streamId;
    taskMetaData.taskData.notify.notifyId = notifyId;
    taskMetaData.taskData.notify.notifyCount = 0; // notify value
    // 评估模式: deviceId字段承载通信域rankId; 主线保持真实deviceId供checker/runner消费
    if (sim::IsEstimateMode()) {
        taskMetaData.taskData.notify.srcDeviceId = taskMetaData.rankId;
        taskMetaData.taskData.notify.dstDeviceId = taskMetaData.rankId;
    } else {
        taskMetaData.taskData.notify.srcDeviceId = deviceId;
        taskMetaData.taskData.notify.dstDeviceId = deviceId;
    }
    PrintTaskMetaData(taskMetaData);

    if (graph::ShouldDeferTaskToModel(streamId)) {
        return graph::AddTaskToModel(
                   streamId,
                   [taskMetaData, storageId] {
                       return InsertNotifyTask(taskMetaData, storageId) == ACL_SUCCESS;
                   }) ?
                   ACL_SUCCESS :
                   ACL_ERROR_INTERNAL_ERROR;
    }
    return InsertNotifyTask(taskMetaData, storageId);
}

aclError aclrtNotifyBatchReset(aclrtNotify* notifies, size_t num)
{
    for (int i = 0; i < num; i++) {
        uint64_t notifyId = (uint32_t)(uintptr_t)notifies[i];

        // reset notify
        auto res = sim::runtime::Db::Update<sim::runtime::Notify>(
            HcclSim::Storage::Eq(&sim::runtime::Notify::id, notifyId),
            HcclSim::Storage::Set(&sim::runtime::Notify::value, 0));
        if (!res.ok() || !res.value.has_value() || *res.value == 0) {
            HCCL_VM_ERROR("notify not found:{:d}", notifyId);
            return ACL_ERROR_INVALID_PARAM;
        }
    }
    return ACL_SUCCESS;
}

aclError aclrtNotifyGetExportKey(aclrtNotify notify, char* key, size_t len, uint64_t flags)
{
    (void)flags;
    uint64_t notifyId = (uint32_t)(uintptr_t)notify;

    std::string notifyKeyStr = std::to_string(notifyId);

    sim::runtime::IpcNotify tmp{};
    tmp.notify_id = notifyId;
    // tmp.flag = (uint8_t)flags;
    memcpy(tmp.name_or_key, notifyKeyStr.data(), notifyKeyStr.length());
    if (len > 0) {
        size_t copyLen = std::min(len - 1, notifyKeyStr.length());
        memcpy(key, notifyKeyStr.data(), copyLen);
        key[copyLen] = '\0';
    }
    tmp.create_pid = getpid();
    tmp.id = 0;
    auto res = sim::runtime::Db::Add<sim::runtime::IpcNotify>(tmp);
    if (!res.ok()) {
        return ACL_ERROR_INVALID_PARAM;
    }
    HCCL_VM_DEBUG("id:{:d}", notifyId);
    return ACL_SUCCESS;
}

aclError aclrtNotifySetImportPid(aclrtNotify notify, int32_t* pid, size_t num)
{
    uint64_t notifyId = (uint32_t)(uintptr_t)notify;
    HCCL_VM_DEBUG("id:{:d}", notifyId);

    auto ipcNotify = sim::runtime::Db::GetOneByPred<sim::runtime::IpcNotify>(
        HcclSim::Storage::Eq(&sim::runtime::IpcNotify::notify_id, notifyId));
    if (!ipcNotify.ok()) {
        HCCL_VM_ERROR("notify in ipc notify not found:{:d}", notifyId);
        return ACL_ERROR_INVALID_PARAM;
    }

    for (int i = 0; i < num; i++) {
        sim::runtime::IpcNotifyVistorList vistor;
        vistor.ipc_id = ipcNotify->id;
        vistor.visitor_pid = pid[i];
        vistor.id = 0;
        auto inserted = sim::runtime::Db::Add<sim::runtime::IpcNotifyVistorList>(vistor);
        if (!inserted.ok()) {
            return ACL_ERROR_INVALID_PARAM;
        }
    }

    return ACL_SUCCESS;
}

aclError aclrtNotifyImportByKey(aclrtNotify* notify, const char* key, uint64_t flags)
{
    (void)flags;
    // 名字前缀查找:memcmp(名字, strlen(key)) 的迁移前语义等价于 TEXT 列 PREFIX 比较。
    auto ipcNotify = sim::runtime::Db::GetOneByPred<sim::runtime::IpcNotify>(
        HcclSim::Storage::StartsWith(&sim::runtime::IpcNotify::name_or_key, std::string(key)));
    if (!ipcNotify.ok()) {
        HCCL_VM_ERROR("notify in ipc notify key not found:{}", key);
        return ACL_ERROR_INVALID_PARAM;
    }
    *notify = (aclrtNotify)ipcNotify->notify_id;
    HCCL_VM_DEBUG("id:{:d}", ipcNotify->notify_id);
    return ACL_SUCCESS;
}

////////////////////////////rt 接口/////////////////////////////////
rtError_t rtsNotifyCreate(rtNotify_t* notify, uint64_t flag) { return aclrtCreateNotify(notify, flag); }

rtError_t rtNotifyWait(rtNotify_t notify, rtStream_t stm) { return aclrtWaitAndResetNotify(notify, stm, 0); }

rtError_t rtGetNotifyAddress(rtNotify_t notify, uint64_t* const notifyAddres)
{
    uint64_t notifyTaskId = 0;
    if (!GetNotifyTaskId(notify, notifyTaskId)) {
        return ACL_ERROR_INVALID_PARAM;
    }
    // 返回device作用域的notify标识([deviceKey<<22]|[shmIdx<<17]|deviceNotifyId)充当"对端写地址":
    // 该值经hcomm IpcRemoteNotify.addr → P2PTransportLiteImpl::Post → WRITE_VALUE SQE的writeAddr下发到
    // device侧, 而device级notifyId由各进程从0顺序分配、跨rank必然重号, 只有带上owner的deviceKey
    // (Device表主键, 全局唯一, 多通信域不重复)才能被还原(真实环境此处为全局唯一VA, 语义等价)。
    // 仅IPC/P2P远端notify走本接口, UB notify地址由rtGetDevResAddress提供, 不受影响。
    *notifyAddres = notifyTaskId;
    return RT_ERROR_NONE;
}

rtError_t rtNotifyGetPhyInfo(rtNotify_t notify, uint32_t* phyDevId, uint32_t* tsId)
{
    uint64_t notifyId = (uint32_t)(uintptr_t)notify;
    // reset notify
    auto res = sim::runtime::Db::GetById<sim::runtime::Notify>(notifyId);
    if (!res.ok()) {
        HCCL_VM_ERROR("notify not found:{:d}", notifyId);
        return ACL_ERROR_INVALID_PARAM;
    }

    auto createCtx = sim::runtime::Db::GetById<sim::runtime::Context>(res.value->create_ctx_id);
    if (!createCtx.ok()) {
        HCCL_VM_ERROR("create ctx not found:{:d}", res.value->create_ctx_id);
        return ACL_ERROR_INVALID_PARAM;
    }

    auto devRes = sim::runtime::Db::GetById<sim::runtime::Device>(createCtx.value->device_id);
    if (!devRes.ok()) {
        HCCL_VM_ERROR("device id not found:{:d}", createCtx.value->device_id);
        return ACL_ERROR_INVALID_PARAM;
    }
    *phyDevId = devRes.value->physical_id;
    *tsId = 0;
    return RT_ERROR_NONE;
}

rtError_t rtNotifyGetPhyInfoExt(rtNotify_t notify, rtNotifyPhyInfo* notifyInfo)
{
    uint64_t notifyId = (uint32_t)(uintptr_t)notify;
    // reset notify
    auto res = sim::runtime::Db::GetById<sim::runtime::Notify>(notifyId);
    if (!res.ok()) {
        HCCL_VM_ERROR("notify not found:{:d}", notifyId);
        return ACL_ERROR_INVALID_PARAM;
    }

    auto createCtx = sim::runtime::Db::GetById<sim::runtime::Context>(res.value->create_ctx_id);
    if (!createCtx.ok()) {
        HCCL_VM_ERROR("create ctx not found:{:d}", res.value->create_ctx_id);
        return ACL_ERROR_INVALID_PARAM;
    }

    auto devRes = sim::runtime::Db::GetById<sim::runtime::Device>(createCtx.value->device_id);
    if (!devRes.ok()) {
        HCCL_VM_ERROR("device id not found:{:d}", createCtx.value->device_id);
        return ACL_ERROR_INVALID_PARAM;
    }
    notifyInfo->phyId = devRes.value->physical_id;
    notifyInfo->tsId = 0;
    notifyInfo->idType = 0;
    notifyInfo->shrId = (uint32_t)notifyId;
    notifyInfo->flag = 0;
    return RT_ERROR_NONE;
}

rtError_t rtNotifyGetAddrOffset(rtNotify_t notify, uint64_t* devAddrOffset)
{
    (void)notify;
    (void)devAddrOffset;
    return RT_ERROR_NONE;
}

#ifdef __cplusplus
}
#endif // __cplusplus

// 复用普通 Notify 的申请、计费和销毁。封装 Runtime 任务下发，跳过通信域解析，
// 让模型在原 EndTask 流 Record，在每轮传入的触发流 Wait，闭包共享同一份资源。
aclError graph::CreateEndGraphNotify(EndGraphNotify& submit)
{
    aclrtNotify notify = nullptr;
    const auto ret = aclrtCreateNotify(&notify, ACL_NOTIFY_DEFAULT);
    if (ret != ACL_SUCCESS) {
        return ret;
    }
    // 使用与通信 Notify 相同的设备 ID 和配额。模型销毁或上下文关闭时归还资源。
    std::shared_ptr<void> owner(notify, aclrtDestroyNotify);
    const auto storageId = reinterpret_cast<uint64_t>(notify);
    const auto row = sim::runtime::Db::GetById<sim::runtime::Notify>(storageId);
    if (!row.ok()) {
        return ACL_ERROR_INTERNAL_ERROR;
    }
    const uint32_t deviceId = row->device_id;
    const uint64_t notifyId = row->device_notify_seq;
    submit = [owner, deviceId, notifyId](uint64_t stream, bool record) {
        // EndGraph 属于 Runtime，无需查询或借用 HCCL 通信域。
        HcclTaskMetaData task;
        task.taskType = record ? HccLTaskMetaType::NOTIFY_RECORD : HccLTaskMetaType::NOTIFY_WAIT;
        task.profInfo = HcclTaskProfInfo(
            record ? ProfTaskParamType::TASK_NOTIFY_RECORD : ProfTaskParamType::TASK_NOTIFY_WAIT,
            ProfLinkType::LINK_ONCHIP, ProfTransportType::TRANSPORT_LOCAL);
        task.deviceId = deviceId;
        task.streamId = stream;
        task.taskData.notify.notifyId = notifyId;
        task.taskData.notify.srcDeviceId = deviceId;
        task.taskData.notify.dstDeviceId = deviceId;
        const auto result = InsertNotifyTask(task, reinterpret_cast<uint64_t>(owner.get()));
        HCCL_VM_DEBUG(
            "EndGraph {} device={} stream={} notifyId={} ret={}", record ? "Record" : "Wait", deviceId, stream,
            notifyId, result);
        return result == ACL_SUCCESS;
    };
    return ACL_SUCCESS;
}
