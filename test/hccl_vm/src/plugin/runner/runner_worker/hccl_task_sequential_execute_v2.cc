/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "hccl_task_sequential_execute_v2.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <execinfo.h>
#include <limits>
#include <set>
#include <tuple>
#include <unistd.h>
#include <unordered_set>

#include "acl/acl_rt.h"
#include "sim_common_defs.h"
#include "sim_log.h"
#include "hccl_task_thread.h"
#include "device_resource_manager.h"
#include "ccu_resource_manager.h"
#include "storage_manager.h"
#include "operation_data/operation_data_ops.h"
#include "runtime_state/db_sim_runner_ops.h"
#include "runtime_state/db_sim_runner_common.h"
#include "runtime_state/sim_models.h"
#include "storage/table_access.h"

using namespace HcclSim;

namespace VirtualRunTime {

namespace {

    using EventRecordKey = std::tuple<uint64_t, uint64_t, uint64_t>; // deviceId, eventId, recordSeq

    EventRecordKey MakeEventRecordKey(const HcclTaskMetaData& task)
    {
        return {task.deviceId, task.taskData.event.eventId, task.taskData.event.recordSeq};
    }

} // namespace

// Destroy 只使公开句柄失效。已入队的 Record 和 Wait 仍持有执行权，按设备和 Event ID
// 找到原记录并更新完成进度。Runner 不判断句柄是否有效，也不负责删除 Event 行。
HcclVmResult SequentialExecutorV2::TaskEventRecord(const HcclTaskMetaData& task)
{
    const auto& eventTask = task.taskData.event;
    const auto event = sim::runtime::Db::GetById<sim::runtime::Event>(eventTask.eventId);
    if (!event.ok() || event->device_id != task.deviceId) {
        HCCL_VM_ERROR(
            "Event not found or device mismatch, event={}, eventDevice={}, taskDevice={}", eventTask.eventId,
            event.ok() ? event->device_id : UINT64_MAX, task.deviceId);
        return HcclVmResult::HCCL_SIM_E_INTERNAL;
    }
    const auto completedSeq = std::max(event->latest_completed_record_seq, eventTask.recordSeq);
    const auto status = eventTask.recordSeq == event->latest_record_seq ? ACL_EVENT_RECORDED_STATUS_COMPLETE :
                                                                          ACL_EVENT_RECORDED_STATUS_NOT_READY;
    const auto updated = sim::runtime::Db::Update<sim::runtime::Event>(
        HcclSim::Storage::Eq(&sim::runtime::Event::id, eventTask.eventId),
        HcclSim::Storage::Set(&sim::runtime::Event::latest_completed_record_seq, completedSeq),
        HcclSim::Storage::Set(&sim::runtime::Event::status, status));
    if (!updated.ok()) {
        HCCL_VM_ERROR(
            "Failed to update Event completion, event={}, recordSeq={}", eventTask.eventId, eventTask.recordSeq);
        return HcclVmResult::HCCL_SIM_E_INTERNAL;
    }
    // mock-comm 会从头分配 ID，Runner 可能仍持有上轮未被 Wait 消费的信号。
    // 新 Event 第一次完成 Record 时，先丢弃同一 ID 的所有旧代次。Reset 不会清零完成序号。
    if (event->latest_completed_record_seq == 0) {
        const auto first = readyEvents_.lower_bound({task.deviceId, eventTask.eventId, 0});
        const auto last = readyEvents_.upper_bound({task.deviceId, eventTask.eventId, UINT64_MAX});
        readyEvents_.erase(first, last);
    }
    // 只有校验和 DB 更新都成功后，才向 Wait 发布 Record-ready 状态。
    readyEvents_.insert(MakeEventRecordKey(task));
    return HcclVmResult::HCCL_SIM_SUCCESS;
}

HcclVmResult SequentialExecutorV2::TaskEventWait(const HcclTaskMetaData& task)
{
    // 只消费精确匹配的一代。HOLD 和数据库更新失败均不能消耗信号。
    const auto it = readyEvents_.find(MakeEventRecordKey(task));
    if (it == readyEvents_.end()) {
        return HcclVmResult::HCCL_SIM_VRT_HOLD_CMD;
    }

    // 只在 Record 已满足、本次 Wait 真正放行时更新完成数；HOLD 重试不得重复计数。
    const auto event = sim::runtime::Db::GetById<sim::runtime::Event>(task.taskData.event.eventId);
    if (!event.ok() || event->device_id != task.deviceId) {
        return HcclVmResult::HCCL_SIM_E_INTERNAL;
    }
    // 新一轮的 Wait 可能先于第一条 Record 到达，不能消费上一轮同名信号。
    if (event->latest_completed_record_seq == 0) {
        return HcclVmResult::HCCL_SIM_VRT_HOLD_CMD;
    }
    const auto updated = sim::runtime::Db::Update<sim::runtime::Event>(
        HcclSim::Storage::Eq(&sim::runtime::Event::id, task.taskData.event.eventId),
        HcclSim::Storage::Set(&sim::runtime::Event::completed_wait_count, event->completed_wait_count + 1));
    if (!updated.ok()) {
        return HcclVmResult::HCCL_SIM_E_INTERNAL;
    }
    readyEvents_.erase(it);
    return HcclVmResult::HCCL_SIM_SUCCESS;
}

// 按DB变更签名增量刷新CCU资源：
// 1. ccuInstr表每次微码加载插入一行、ccuChannels表每次通道配置插入一行，行数作为轻量变更签名；
// 2. 参与CCU的设备集合 = 微码设备 ∪ 通道两端设备，资源按deviceId(Device表主键)索引，
//    多通信域下同一设备的rankId随通信域变化，硬件资源归属物理设备；
// 3. 仅为新设备创建资源(保留已有设备的XN/GSA/CKE/模拟器状态)，通道映射与微码空间整体刷新(幂等)；
HcclVmResult SequentialExecutorV2::EnsureCcuResource()
{
    uint32_t instrLoadCnt = 0;
    uint32_t channelCnt = 0;
    if (sim::operation::QueryCcuResourceMetaCount(instrLoadCnt, channelCnt) != 0) {
        HCCL_VM_ERROR("QueryCcuResourceMetaCount failed");
        return HcclVmResult::HCCL_SIM_E_INTERNAL;
    }
    if (instrLoadCnt == 0) {
        // 尚无CCU微码下发，无需初始化
        return HcclVmResult::HCCL_SIM_SUCCESS;
    }
    if (ccuResourceInited_ && instrLoadCnt == lastInstrLoadCnt_ && channelCnt == lastChannelCnt_) {
        return HcclVmResult::HCCL_SIM_SUCCESS;
    }

    std::vector<sim::operation::CcuInstrResTab> instrRes{};
    std::vector<sim::operation::CcuChannelTab> channels{};
    if (loader_.GetInstrResInfo(instrRes) != HcclResult::HCCL_SUCCESS) {
        HCCL_VM_ERROR("GetInstrResInfo failed");
        return HcclVmResult::HCCL_SIM_E_INTERNAL;
    }
    if (loader_.GetCcuChannelInfo(channels) != HcclResult::HCCL_SUCCESS) {
        HCCL_VM_ERROR("GetCcuChannelInfo failed");
        return HcclVmResult::HCCL_SIM_E_INTERNAL;
    }

    std::set<uint32_t> deviceIds{};
    uint32_t maxDeviceId = 0;
    for (const auto& instr : instrRes) {
        deviceIds.insert(instr.deviceId);
        maxDeviceId = std::max(maxDeviceId, instr.deviceId);
    }
    for (const auto& channel : channels) {
        deviceIds.insert(channel.srcDeviceId);
        deviceIds.insert(channel.dstDeviceId);
        maxDeviceId = std::max(maxDeviceId, std::max(channel.srcDeviceId, channel.dstDeviceId));
    }
    if (deviceIds.empty()) {
        HCCL_VM_WARN("No CCU device found, skip resource init");
        return HcclVmResult::HCCL_SIM_SUCCESS;
    }
    if (maxDeviceId > static_cast<uint32_t>(std::numeric_limits<int>::max())) {
        HCCL_VM_ERROR(
            "CCU device id {} exceeds resource manager index range (max {})", maxDeviceId,
            std::numeric_limits<int>::max());
        return HcclVmResult::HCCL_SIM_E_INTERNAL;
    }

    // 根据设备soc版本确定CCU指令集版本(950:V1, 960:V2)
    RunnerCcuVersion ccuVersion{RunnerCcuVersion::CCU_INVALID};
    for (uint32_t deviceId : deviceIds) {
        auto device = sim::runtime::Db::GetById<sim::runtime::Device>(deviceId);
        if (!device.ok()) {
            HCCL_VM_ERROR("Device {:d} not found in runner db", deviceId);
            return HcclVmResult::HCCL_SIM_E_INTERNAL;
        }
        RunnerCcuVersion ver{RunnerCcuVersion::CCU_INVALID};
        if (strncmp(device->soc_version, "Ascend950", strlen("Ascend950")) == 0) {
            ver = RunnerCcuVersion::CCU_V1;
        } else if (strncmp(device->soc_version, "Ascend960", strlen("Ascend960")) == 0) {
            ver = RunnerCcuVersion::CCU_V2;
        } else {
            HCCL_VM_ERROR("Unknown soc version: {} for device {:d}", device->soc_version, deviceId);
            return HcclVmResult::HCCL_SIM_E_INTERNAL;
        }
        if (ccuVersion == RunnerCcuVersion::CCU_INVALID) {
            ccuVersion = ver;
        } else if (ccuVersion != ver) {
            HCCL_VM_ERROR(
                "Mixed ccu version: {} and {:s}", RunnerCcuVersionToString(ccuVersion), RunnerCcuVersionToString(ver));
            return HcclVmResult::HCCL_SIM_E_INTERNAL;
        }
    }

    auto& ccuResMgr = CcuResourceManager::GetInstance();
    const uint32_t capacity = maxDeviceId + 1;

    // 仅为新设备创建资源；Init内部按需扩容到capacity并以deviceId为索引
    for (uint32_t deviceId : deviceIds) {
        if (ccuResMgr.HasResource(static_cast<int>(deviceId))) {
            continue;
        }
        // CCU 资源基址按 (device, die) 从 device 规格解析：DB Ccu.resource_addr 优先，
        // 未落库时回退读 config/device/*.yaml（统一入口 sim::runtime::GetCcuResourceBaseAddr）。
        // ★ 取代原先的 const std::vector<uint64_t> CCU_RESOURCE_BASE_ADDR = {0x123123123, 0x456456456}
        //   —— 该硬编码对所有 rank 相同、不对应任何真实内存，且靠注释"与 proxy 侧保持一致"
        //   维持一致性（设计文档 §2.2 / P2 / P3）。
        std::vector<uint64_t> ccuResourceBaseAddr;
        ccuResourceBaseAddr.reserve(HcclSim::DIE_NUM);
        bool addrResolved = true;
        for (uint32_t dieId = 0; dieId < HcclSim::DIE_NUM; ++dieId) {
            uint64_t baseAddr = 0;
            if (!sim::runtime::GetCcuResourceBaseAddr(deviceId, dieId, baseAddr) || baseAddr == 0) {
                HCCL_VM_ERROR("resolve ccu resource base addr failed: deviceId={} dieId={}", deviceId, dieId);
                addrResolved = false;
                break;
            }
            ccuResourceBaseAddr.push_back(baseAddr);
        }
        if (!addrResolved) {
            // 不注入错误基址；HasResource 仍为 false，TaskCcuGraph 会返回 HOLD 等待重试
            continue;
        }
        const auto* spec = sim::runtime::GetDeviceSpec(deviceId);
        if (spec == nullptr) {
            HCCL_VM_ERROR("resolve device spec failed: deviceId={}", deviceId);
            continue;
        }
        ccuResMgr.Init(static_cast<int>(deviceId), capacity, ccuVersion, ccuResourceBaseAddr, spec->GetCaps());
    }

    // 通道映射刷新: channelId → 远端CcuInfo(远端deviceId, dieId)，按源设备分组
    std::map<uint32_t, RankChannelInfo> channelMapByDevice{};
    for (const auto& channel : channels) {
        if (channel.srcDieId >= HcclSim::DIE_NUM || channel.dstDieId >= HcclSim::DIE_NUM
            || channel.channelId >= SimCcuV1::MAX_CCU_CHANNEL_NUM) {
            HCCL_VM_ERROR(
                "Invalid channel info: srcDevice={:d}, srcDie={:d}, dstDevice={:d}, dstDie={:d}, channelId={:d}",
                channel.srcDeviceId, channel.srcDieId, channel.dstDeviceId, channel.dstDieId, channel.channelId);
            return HcclVmResult::HCCL_SIM_E_INTERNAL;
        }
        CcuInfo rmtInfo;
        rmtInfo.rankId = static_cast<int>(channel.dstDeviceId);
        rmtInfo.dieId = static_cast<int>(channel.dstDieId);
        channelMapByDevice[channel.srcDeviceId][channel.srcDieId][channel.channelId] = rmtInfo;
    }
    for (auto& entry : channelMapByDevice) {
        ccuResMgr.InitChannelInfo(static_cast<int>(entry.first), entry.second);
    }

    // 微码指令空间刷新: ccuInstrRes按(deviceId, dieId)一行，整体覆盖该die的指令空间
    for (const auto& instr : instrRes) {
        if (instr.dieId >= HcclSim::DIE_NUM) {
            HCCL_VM_ERROR("Invalid instr res dieId: device={:d}, die={:d}", instr.deviceId, instr.dieId);
            return HcclVmResult::HCCL_SIM_E_INTERNAL;
        }
        if (instr.instrCount > HcclSim::CCU_INSTRUCTION_NUM) {
            HCCL_VM_ERROR(
                "Invalid instr count: device={:d}, die={:d}, count={:d}, capacity={:d}", instr.deviceId, instr.dieId,
                instr.instrCount, HcclSim::CCU_INSTRUCTION_NUM);
            return HcclVmResult::HCCL_SIM_E_INTERNAL;
        }
        CcuInstrData ccuInstr;
        ccuInstr.instrCnt = static_cast<uint16_t>(instr.instrCount);
        ccuInstr.instrData.reserve(instr.instrCount);
        for (uint32_t i = 0; i < instr.instrCount; ++i) {
            hcomm::CcuRep::CcuInstr tmp{};
            std::memcpy(&tmp, instr.instrSpace[i], sizeof(hcomm::CcuRep::CcuInstr));
            ccuInstr.instrData.push_back(tmp);
        }
        ccuResMgr.InitInstrInfo(static_cast<int>(instr.deviceId), instr.dieId, ccuInstr);
    }

    ccuResMgr.RefreshPrivateAddrTables();
    lastInstrLoadCnt_ = instrLoadCnt;
    lastChannelCnt_ = channelCnt;
    ccuResourceInited_ = true;
    HCCL_VM_INFO(
        "CCU resources refreshed: version={}, devices={}, channels={}, instrRes={}",
        RunnerCcuVersionToString(ccuVersion), deviceIds.size(), channels.size(), instrRes.size());
    return HcclVmResult::HCCL_SIM_SUCCESS;
}

/**
 * @brief dump 开关（HCCLVM_ENABLE_DUMP_DATA）使能时，任一任务成功后按 opDetailId 反查算子明细与
 *        内存信息，登记（只记 buffer 地址/大小，不读内容）到 StorageManager 按 op 聚合暂存；
 *        未使能时廉价 no-op。
 * @param task 刚执行成功的任务行（提供 opDetailId 定位算子）
 * 副作用：使能时查询 runner 库并向 StorageManager 登记；查询失败仅告警不影响主流程。
 * 注意：聚合键使用通信域级 commHash（按 detail.commId 反查 Communicator 得到，跨 rank 一致）；
 *       detail.commId 是每 rank 各自的 Communicator 行 id，不能直接作聚合键。
 *       buffer 内容不在此处读取：proxy 懒插入任务，"任务数到齐"不可作为完成判定，故改为
 *       全部设备同步就绪（宿主 aclrtSynchronizeStream 返回，proxy 置 synchronize_strategy=1）
 *       后由 FlushReadyOpDumps 统一读出，保证终态数据。
 */
void SequentialExecutorV2::DumpTaskInputOutput(const sim::operation::OpTaskTab& task)
{
    const char* enableDumpData = std::getenv("HCCLVM_ENABLE_DUMP_DATA");
    if (enableDumpData == nullptr || std::string(enableDumpData).empty() || std::string(enableDumpData) == "0") {
        return;
    }
    sim::operation::OpDetailTab detail{};
    if (sim::operation::QueryOpDetailById(task.opDetailId, detail) != 0) {
        HCCL_VM_WARN("QueryOpDetailById failed, opDetailId={}, skip input/output dump", task.opDetailId);
        return;
    }
    sim::operation::OpMemInfoTab memInfo{};
    if (sim::operation::QueryOpMemInfoByOpDetailId(task.opDetailId, memInfo) != 0) {
        HCCL_VM_WARN("QueryOpMemInfoByOpDetailId failed, opDetailId={}, skip input/output dump", task.opDetailId);
        return;
    }
    // commId 是每 rank 各自的 Communicator 行 id，需反查通信域级 commHash 作为跨 rank 聚合键。
    auto comm = sim::runtime::Db::GetById<sim::runtime::Communicator>(detail.commId);
    if (!comm.ok()) {
        HCCL_VM_WARN("query Communicator failed, commId={}, skip input/output dump", detail.commId);
        return;
    }
    HcclSim::StorageManager::GetInstance().CollectOpRankDump(comm->comm_hash, detail, memInfo);
}

/**
 * @brief 存在未落盘 dump 组时，轮询"全部设备同步就绪"信号；就绪后由 StorageManager 把所有 pending
 *        组读出写出 all_rank_input_output.txt（详见头文件注释）。
 */
void SequentialExecutorV2::FlushReadyOpDumps()
{
    auto& storage = HcclSim::StorageManager::GetInstance();
    if (!storage.HasPendingOpDumps()) {
        return;
    }
    auto readyStatusResult = sim::runtime::Db::Count<sim::runtime::DeviceStatus>(
        HcclSim::Storage::Eq(&sim::runtime::DeviceStatus::synchronize_strategy, uint64_t{1}));
    if (!readyStatusResult.ok() || !readyStatusResult.value.has_value()) {
        HCCL_VM_WARN("query DeviceStatus ready count failed, skip op dump flush");
        return;
    }
    if (*readyStatusResult.value == 0) {
        return; // 尚无设备就绪，等待下一轮
    }
    auto onlineDevicesResult = sim::runtime::Db::Count<sim::runtime::Device>(
        HcclSim::Storage::Eq(&sim::runtime::Device::status, uint64_t{1}));
    if (!onlineDevicesResult.ok() || !onlineDevicesResult.value.has_value()) {
        HCCL_VM_WARN("query online Device count failed, skip op dump flush");
        return;
    }
    if (*onlineDevicesResult.value != *readyStatusResult.value) {
        return; // 未全部就绪，下一轮 Execute 再判
    }
    storage.FlushPendingOpDumps();
}

HcclVmResult SequentialExecutorV2::Execute()
{
    HcclVmResult ccuRet = EnsureCcuResource(); // todo 放在构造函数?
    if (ccuRet != HcclVmResult::HCCL_SIM_SUCCESS) {
        return ccuRet;
    }

    std::vector<sim::operation::OpTaskTab> tasks{};
    if (loader_.LoadAllOpTasks(tasks, true) != HcclResult::HCCL_SUCCESS) {
        HCCL_VM_ERROR("LoadAllOpTasks failed");
        return HcclVmResult::HCCL_SIM_E_INTERNAL;
    }

    std::vector<sim::operation::OpTaskTab> streamHeadTasks;
    std::unordered_set<uint64_t> seenStreams;
    for (const auto& task : tasks) {
        if (seenStreams.insert(task.streamId).second) {
            streamHeadTasks.emplace_back(task);
        }
    }
    HCCL_VM_DEBUG("current task num {}, head task num {}", tasks.size(), streamHeadTasks.size());

    for (const auto& task : streamHeadTasks) {
        HcclTaskMetaData taskMeta;
        std::memcpy(&taskMeta, task.optaskMeta.data(), sizeof(HcclTaskMetaData));
        HCCL_VM_DEBUG(
            "Executing Task: id={}, pid={}, opDetailId={}, taskMeta=[{:s}]", task.id, task.pid, task.opDetailId,
            taskMeta.Describe());
        auto ret = ExecuteOneTask(taskMeta);

        if (ret == HcclVmResult::HCCL_SIM_VRT_HOLD_CMD) {
            // 无法完整执行当前Task，让出Executor，继续执行其他Task（可恢复，保留未完成态）
            HCCL_VM_DEBUG("Hold Task: id={}, pid={}", task.id, task.pid);
            continue;
        }

        // 与宿主侧的契约：任务必须到达终态（isDone），宿主侧 aclrtSynchronizeStream 才可能
        // 等到全部完成。硬失败时若把任务留在"未完成"态返回，则剩余任务永不变 isDone，
        // 宿主会无限打印 "Waiting for stream... N/M" 死等。故此处对硬失败也刷新 isDone（终态），
        // 并继续处理其它任务；失败本身由 ERROR 日志与最终数据校验体现。
        if (ret != HcclVmResult::HCCL_SIM_SUCCESS) {
            HCCL_VM_ERROR(
                "Task Execute failed, ret={}, mark done to unblock waiters, taskMeta=[{:s}]", static_cast<int>(ret),
                taskMeta.Describe());
        }
        const uint8_t taskStatus = static_cast<uint8_t>(
            ret == HcclVmResult::HCCL_SIM_SUCCESS ? sim::operation::OpTaskStatus::SUCCESS :
                                                    sim::operation::OpTaskStatus::FAILED);
        if (loader_.FinishOpTask(task, taskStatus) != HcclResult::HCCL_SUCCESS) {
            // 保护：写失败先区分"表被清掉"与"真写故障"。reset/mock-comm 的 ClearDbTables
            // 会 DROP 全部 opTask_P_* 表，若发生在本轮"读表→执行→写回"窗口内，写回必然失败；
            // 此时任务已不存在、也无宿主等待（等待方按自己 pid 的新表统计），属正常用例翻篇，
            // 跳过即可，不得作为硬失败退出 runner 主循环（否则宿主侧死等 0/N）。
            std::vector<std::string> tabNames;
            const std::string expectTab = "OpTaskTab_P_" + std::to_string(task.pid);
            const bool tableGone = sim::operation::QueryOpTaskTabNames(tabNames) == 0
                                   && std::find(tabNames.begin(), tabNames.end(), expectTab) == tabNames.end();
            if (tableGone) {
                HCCL_VM_WARN(
                    "FinishOpTask: table {} dropped by reset/mock-comm, skip task id={}, pid={}", expectTab, task.id,
                    task.pid);
                continue;
            }
            HCCL_VM_ERROR("FinishOpTask failed");
            return HcclVmResult::HCCL_SIM_E_INTERNAL;
        }
        if (ret == HcclVmResult::HCCL_SIM_SUCCESS) {
            HCCL_VM_INFO("Task Finished: id={}, pid={}", task.id, task.pid);
            DumpTaskInputOutput(task);
        }
    }

    // 每轮末尾轮询"全部设备同步就绪"信号，就绪后统一落盘本周期登记的 op dump（读终态 buffer）。
    FlushReadyOpDumps();

    return HcclVmResult::HCCL_SIM_SUCCESS;
}

HcclVmResult SequentialExecutorV2::ExecuteOneTask(HcclTaskMetaData& task)
{
    switch (task.taskType) {
        case HccLTaskMetaType::NOTIFY_WAIT:
            return TaskNotifyWait(task);
        case HccLTaskMetaType::NOTIFY_RECORD:
            return TaskNotifyRecord(task);
        case HccLTaskMetaType::REDUCE:
            return TaskReduce(task);
        case HccLTaskMetaType::MEM_CPY:
            return TaskMemcpy(task);
        case HccLTaskMetaType::CCU_GRAPH:
            return TaskCcuGraph(task);
        case HccLTaskMetaType::AIV_GRAPH:
            return TaskAivGraph(task);
        case HccLTaskMetaType::SYNC_STREAM:
            return HcclVmResult::HCCL_SIM_SUCCESS;
        case HccLTaskMetaType::MODEL_EXEC:
            return TaskModelStart(task, modelStarts_);
        case HccLTaskMetaType::EVENT_RECORD:
            return TaskEventRecord(task);
        case HccLTaskMetaType::EVENT_WAIT:
            return TaskEventWait(task);
        case HccLTaskMetaType::WRITE_WITH_NOTIFY: {
            // 组合任务: 先执行写部分(MEM_CPY/REDUCE), 再执行NOTIFY_RECORD
            HcclTaskMetaData writeTask;
            HcclTaskMetaData notifyTask;
            SplitWriteWithNotify(task, writeTask, notifyTask);
            const HcclVmResult writeRet = ExecuteOneTask(writeTask);
            if (writeRet != HcclVmResult::HCCL_SIM_SUCCESS) {
                return writeRet;
            }
            return ExecuteOneTask(notifyTask);
        }
        default:
            HCCL_VM_ERROR("Unsupported taskType: {:s}", task.TaskTypeName());
            return HcclVmResult::HCCL_SIM_E_NOT_SUPPORT;
    }
    return HcclVmResult::HCCL_SIM_SUCCESS;
}

HcclVmResult SequentialExecutorV2::TaskAivGraph(const HcclTaskMetaData& task)
{
    const uint64_t deviceId = task.deviceId;
    const uint64_t streamId = task.streamId;
    const uint64_t launchIndex = task.taskData.aiv.launchIdx;
    auto aivGraphExecutor = GetAivGraphExecutor(deviceId, launchIndex);
    if (!aivGraphExecutor->Init()) {
        HCCL_VM_ERROR(
            "Failed to init AivGraphExecutor, deviceId={}, streamId={}, launchIndex={}", deviceId, streamId,
            launchIndex);
        return HcclVmResult::HCCL_SIM_E_INTERNAL;
    }

    auto ret = aivGraphExecutor->Execute();
    if (ret != HcclVmResult::HCCL_SIM_SUCCESS && ret != HcclVmResult::HCCL_SIM_VRT_HOLD_CMD) {
        HCCL_VM_ERROR(
            "AivGraphExecutor failed, deviceId={}, streamId={}, launchIndex={}, ret={}", deviceId, streamId,
            launchIndex, static_cast<int>(ret));
    }
    if (ret == HcclVmResult::HCCL_SIM_SUCCESS) {
        RemoveAivGraphExecutor(deviceId, launchIndex);
    }
    return ret;
}

std::shared_ptr<AivGraphExecutor> SequentialExecutorV2::GetAivGraphExecutor(uint64_t deviceId, uint64_t launchIdx)
{
    const auto key = std::make_pair(deviceId, launchIdx);
    auto iter = aivExecutorMap_.find(key);
    if (iter == aivExecutorMap_.end()) {
        iter = aivExecutorMap_.emplace(key, std::make_shared<AivGraphExecutor>(deviceId, launchIdx)).first;
    }
    return iter->second;
}

void SequentialExecutorV2::RemoveAivGraphExecutor(uint64_t deviceId, uint64_t launchIdx)
{
    const auto key = std::make_pair(deviceId, launchIdx);
    auto iter = aivExecutorMap_.find(key);
    if (iter != aivExecutorMap_.end()) {
        aivExecutorMap_.erase(iter);
    }
}

} // namespace VirtualRunTime
