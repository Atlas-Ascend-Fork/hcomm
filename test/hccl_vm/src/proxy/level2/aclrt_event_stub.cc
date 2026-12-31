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
#define HCCL_VM_MODULE "EVENT_STUB"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <thread>

#include "acl/acl_base.h"
#include "acl/acl_rt.h"
#include "sim_log.h"
#include "runtime/base.h"
#include "operation_data/operation_data_ops.h"
#include "runtime_state/db_sim_runner_ops.h"
#include "runtime_state/db_sim_runner_common.h"
#include "storage/table_access.h"
#include "store_sim_store_pub.h"
#include "runtime_model_stub.h"
#include "device_spec/device_spec_types.h"

namespace {

// 公开接口只能使用仍有效的句柄。数据库还保留已销毁的 Event，供 Runner 完成旧任务。
auto ActiveEventById(uint64_t id)
{
    using Event = sim::runtime::Event;
    return HcclSim::Storage::And(
        HcclSim::Storage::Eq(&Event::id, id), HcclSim::Storage::Eq(&Event::lifecycle, sim::runtime::EVENT_ACTIVE));
}

auto GetActiveEvent(uint64_t id) { return sim::runtime::Db::GetOneByPred<sim::runtime::Event>(ActiveEventById(id)); }

HcclTaskMetaData
MakeEventTask(HccLTaskMetaType taskType, uint64_t eventId, uint64_t recordSeq, uint64_t deviceId, uint64_t streamId)
{
    HcclTaskMetaData task;
    task.taskType = taskType;
    task.profInfo = HcclTaskProfInfo(ProfTaskParamType::UNKNOWN, ProfLinkType::UNKNOWN, ProfTransportType::UNKNOWN);
    task.commId = 0;
    task.rankId = UINT32_MAX;
    task.deviceId = deviceId;
    task.streamId = streamId;
    task.taskData.event.eventId = eventId;
    task.taskData.event.recordSeq = recordSeq;
    return task;
}

// 每轮回放为每条依赖创建独立事件，因为原事件可能已重置、销毁或被其他图重新记录。
bool SubmitReplayEvent(uint64_t stream, bool record, std::shared_ptr<void>& owner)
{
    if (record) {
        aclrtEvent event = nullptr;
        if (aclrtCreateEvent(&event) != ACL_SUCCESS) {
            return false;
        }
        owner.reset(event, [](void* e) {
            aclrtDestroyEvent(e);
        });
        // 私有事件只记录和等待各一次，不经过公开事件接口，必须在任务可执行前更新计数。
        using Event = sim::runtime::Event;
        const auto updated = sim::runtime::Db::Update<Event>(
            HcclSim::Storage::Eq(&Event::id, reinterpret_cast<uintptr_t>(event)),
            HcclSim::Storage::Set(&Event::latest_record_seq, uint64_t{1}),
            HcclSim::Storage::Set(&Event::wait_count, uint64_t{1}),
            HcclSim::Storage::Set(&Event::status, ACL_EVENT_RECORDED_STATUS_NOT_READY));
        if (!updated.ok()) {
            return false;
        }
    }
    if (!owner) {
        return false;
    }
    // 直接提交回放任务，避免再次录入该流正在捕获的其他图。
    auto type = record ? HccLTaskMetaType::EVENT_RECORD : HccLTaskMetaType::EVENT_WAIT;
    auto task
        = MakeEventTask(type, reinterpret_cast<uintptr_t>(owner.get()), 1, sim::runtime::GetCurrDeviceId(), stream);
    uint32_t index = 0;
    return InsertTaskToCollection(&task, &index) == HcclSim::HcclVmResult::HCCL_SIM_SUCCESS;
}

uint64_t GetEventSyncTimeoutMs()
{
    constexpr uint64_t defaultTimeoutSec = 3600;
    const char* value = std::getenv("HCCL_EXEC_TIMEOUT");
    if (value == nullptr) {
        return defaultTimeoutSec * 1000;
    }
    char* end = nullptr;
    const auto seconds = std::strtoull(value, &end, 10);
    if (end == value || *end != '\0' || seconds == 0) {
        return defaultTimeoutSec * 1000;
    }
    return seconds * 1000;
}

aclError WaitEventRecord(uint64_t eventId, int32_t timeoutMs)
{
    auto event = GetActiveEvent(eventId);
    if (!event.ok()) {
        return ACL_ERROR_INVALID_PARAM;
    }
    // 与流同步保持一致。没有 Runner 时只收集任务，不等待或改写事件完成序号。
    if (event->latest_completed_record_seq < event->latest_record_seq) {
        const auto plugins = sim::runtime::Db::GetByPred<sim::runtime::Plugin>(
            HcclSim::Storage::Eq(&sim::runtime::Plugin::tag, "runner"));
        if (!plugins.ok()) {
            return ACL_ERROR_INTERNAL_ERROR;
        }
        if (!plugins.value || plugins.value->empty()) {
            return ACL_SUCCESS;
        }
    }
    // 同步只等调用时已提交的最后一代。等待期间若句柄被销毁，不能把销毁误报为完成。
    const auto targetRecordSeq = event->latest_record_seq;
    const auto timeout
        = timeoutMs >= 0 ? std::chrono::milliseconds(timeoutMs) : std::chrono::milliseconds(GetEventSyncTimeoutMs());
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    constexpr auto initialPollInterval = std::chrono::milliseconds(1);
    constexpr auto maxPollInterval = std::chrono::milliseconds(512);
    auto pollInterval = initialPollInterval;
    while (event->latest_completed_record_seq < targetRecordSeq) {
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) {
            HCCL_VM_ERROR(
                "Event synchronize timeout, event={}, targetRecordSeq={}, timeoutMs={}", eventId, targetRecordSeq,
                timeoutMs);
            return ACL_ERROR_RT_EVENT_SYNC_TIMEOUT;
        }
        // 完成序号推进时缩短轮询间隔，事件同步的总超时时间不变。
        const auto completedSeq = event->latest_completed_record_seq;
        std::this_thread::sleep_until(std::min(deadline, now + pollInterval));
        event = GetActiveEvent(eventId);
        if (!event.ok()) {
            return ACL_ERROR_INVALID_PARAM;
        }
        if (event->latest_completed_record_seq > completedSeq) {
            pollInterval = initialPollInterval;
        } else {
            pollInterval = std::min(pollInterval * 2, maxPollInterval);
        }
    }
    return ACL_SUCCESS;
}

// 仅 aclrtCreateEventWithFlag 创建的纯 ACL_EVENT_SYNC 事件预分配同步资源。
// 显式模型回放时流仍有绑定，不能只判断是否在建图。
bool IsEagerSyncEvent(const sim::runtime::Event& event, uint64_t stream)
{
    void* model = nullptr;
    return event.min_wait_record_seq != 0 && graph::GetBoundModel(stream, &model) && !model
           && !QueryCapturingModel(stream, nullptr);
}

aclError CreateEvent(aclrtEvent* event, uint32_t flag, bool isEx)
{
    auto serverId = sim::runtime::GetCurServerId();
    if (!event || serverId == 0) {
        return ACL_ERROR_INVALID_PARAM;
    }
    sim::runtime::Runner runner;
    if (!sim::runtime::GetCurrRunnerTls(serverId, runner)) {
        return ACL_ERROR_INVALID_PARAM;
    }
    auto currCtx = sim::runtime::Db::GetById<sim::runtime::Context>(runner.current_ctx_id);
    if (!currCtx.ok()) {
        // not find
        HCCL_VM_ERROR("ctx not found:{:d}", runner.current_ctx_id);
        return ACL_ERROR_INVALID_PARAM;
    }
    auto& crrCtxId = currCtx.value->id;

    auto now = std::chrono::system_clock::now();
    std::time_t timeNow = std::chrono::system_clock::to_time_t(now);

    sim::runtime::Event tmp{};
    tmp.create_ctx_id = crrCtxId;
    tmp.device_id = currCtx.value->device_id;
    tmp.event_flag = flag;
    // 允许提前提交对第 1 次 Record 的 Wait，不推进 Record 提交或完成进度。
    tmp.min_wait_record_seq = !isEx && flag == ACL_EVENT_SYNC ? 1 : 0;
    tmp.status = ACL_EVENT_RECORDED_STATUS_COMPLETE;
    tmp.created_time = static_cast<uint64_t>(timeNow);
    tmp.latest_record_seq = 0;
    tmp.latest_completed_record_seq = 0;
    tmp.wait_count = 0;
    tmp.completed_wait_count = 0;
    tmp.lifecycle = sim::runtime::EVENT_ACTIVE;
    tmp.id = 0;
    auto inserted = sim::runtime::Db::Add<sim::runtime::Event>(tmp);
    if (!inserted.ok() || !inserted.value.has_value()) {
        return ACL_ERROR_INVALID_PARAM;
    }
    auto res = inserted.value->value;

    *event = (aclrtEvent)res;
    HCCL_VM_INFO("id:{:d}", res);
    return ACL_SUCCESS;
}

} // namespace

#ifdef __cplusplus
extern "C" {
#endif // __cplusplus

aclError aclrtCreateEventWithFlag(aclrtEvent* event, uint32_t flag) { return CreateEvent(event, flag, false); }

aclError aclrtCreateEventExWithFlag(aclrtEvent* event, uint32_t flag) { return CreateEvent(event, flag, true); }

aclError aclrtCreateEvent(aclrtEvent* event) { return aclrtCreateEventWithFlag(event, 0); }

aclError aclrtDestroyEvent(aclrtEvent event)
{
    const auto eventId = reinterpret_cast<uintptr_t>(event);
    // 一次条件更新使句柄失效，重复销毁不会再次成功。此时 Record/Wait 可能尚未执行，
    // 不能删除底层行，也不能把销毁当作任务完成。历史行由 mock-comm/reset 和会话退出统一清理。
    const auto updated = sim::runtime::Db::Update<sim::runtime::Event>(
        ActiveEventById(eventId),
        HcclSim::Storage::Set(&sim::runtime::Event::lifecycle, sim::runtime::EVENT_DESTROYED));
    if (!updated.ok()) {
        return ACL_ERROR_INTERNAL_ERROR;
    }
    if (updated.value.value_or(0) == 0) {
        return ACL_ERROR_INVALID_PARAM;
    }
    graph::ClearEventCaptureSource(eventId);
    HCCL_VM_INFO("Destroyed Event handle, event={}", eventId);
    return ACL_SUCCESS;
}

aclError aclrtRecordEvent(aclrtEvent event, aclrtStream stream)
{
    const uint64_t streamId = (uint64_t)(uintptr_t)stream;
    const uint64_t eventId = reinterpret_cast<uintptr_t>(event);
    const auto currEvent = GetActiveEvent(eventId);
    if (!currEvent.ok()) {
        HCCL_VM_ERROR("event not found:{:d}", eventId);
        return ACL_ERROR_INVALID_PARAM;
    }
    // 当前只支持 QQTest 的同设备 Event。直接使用当前设备，
    // 不模拟通用的非当前流归属解析或跨设备 Event Wait。
    const uint64_t deviceId = sim::runtime::GetCurrDeviceId();
    if (deviceId != currEvent->device_id) {
        HCCL_VM_ERROR(
            "Event device mismatch, event={}, eventDevice={}, streamDevice={}", eventId, currEvent->device_id,
            deviceId);
        return ACL_ERROR_INVALID_PARAM;
    }

    const bool isExternal = (currEvent->event_flag & ACL_EVENT_EXTERNAL) != 0;
    if (isExternal) {
        (void)sim::runtime::Db::Update<sim::runtime::Event>(
            HcclSim::Storage::Eq(&sim::runtime::Event::id, eventId),
            HcclSim::Storage::Set(&sim::runtime::Event::status, ACL_EVENT_RECORDED_STATUS_NOT_READY));
        return ACL_SUCCESS;
    }

    // GE 的 Event 属于模型同步任务。Record、Reset、Wait 都显式传 None，避免继承当前通信算子。
    if (graph::ShouldDeferEventToExplicitModel(streamId)) {
        return graph::AddTaskToModel(
                   streamId,
                   [=] {
                       return aclrtRecordEvent(event, stream) == ACL_SUCCESS;
                   },
                   sim::operation::OpBinding::None) ?
                   ACL_SUCCESS :
                   ACL_ERROR_INTERNAL_ERROR;
    }

    // Eager 与 ACLGraph 原始事件都立即入队。捕获时还在模型中预留 Record 动作供回放。
    const uint64_t recordSeq = currEvent->latest_record_seq + 1;
    HcclTaskMetaData task = MakeEventTask(HccLTaskMetaType::EVENT_RECORD, eventId, recordSeq, deviceId, streamId);
    uint32_t unusedIndex = 0;
    if (InsertTaskToCollection(&task, &unusedIndex) != HcclSim::HcclVmResult::HCCL_SIM_SUCCESS) {
        return ACL_ERROR_INTERNAL_ERROR;
    }
    const auto updated = sim::runtime::Db::Update<sim::runtime::Event>(
        HcclSim::Storage::Eq(&sim::runtime::Event::id, eventId),
        HcclSim::Storage::Set(&sim::runtime::Event::latest_record_seq, recordSeq),
        HcclSim::Storage::Set(&sim::runtime::Event::status, ACL_EVENT_RECORDED_STATUS_NOT_READY));
    if (updated.ok()) {
        graph::TrackAclGraphEventRecord(streamId, eventId, SubmitReplayEvent);
    }
    return updated.ok() ? ACL_SUCCESS : ACL_ERROR_INTERNAL_ERROR;
}

aclError aclrtResetEvent(aclrtEvent event, aclrtStream stream)
{
    const auto streamId = reinterpret_cast<uint64_t>(stream);
    uint64_t eventIdx = reinterpret_cast<uintptr_t>(event);
    const auto currEvent = GetActiveEvent(eventIdx);
    if (!currEvent.ok()) {
        HCCL_VM_ERROR("event not found:{:d}", eventIdx);
        return ACL_ERROR_INVALID_PARAM;
    }
    if (!(currEvent->event_flag & ACL_EVENT_EXTERNAL) && graph::ShouldDeferEventToExplicitModel(streamId)) {
        return graph::AddTaskToModel(
                   streamId,
                   [=] {
                       return aclrtResetEvent(event, stream) == ACL_SUCCESS;
                   },
                   sim::operation::OpBinding::None) ?
                   ACL_SUCCESS :
                   ACL_ERROR_INTERNAL_ERROR;
    }
    // 不改变已提交的 Wait 和 Record。hccl_test 每轮一次 Wait、一次 Record，Reset 可在 Record 前提交。
    graph::ClearEventCaptureSource(eventIdx);
    if (IsEagerSyncEvent(*currEvent.value, streamId)) {
        using Event = sim::runtime::Event;
        const auto next = std::max(currEvent->latest_record_seq, currEvent->wait_count) + 1;
        const auto updated = sim::runtime::Db::Update<Event>(
            HcclSim::Storage::Eq(&Event::id, eventIdx), HcclSim::Storage::Set(&Event::min_wait_record_seq, next),
            HcclSim::Storage::Set(&Event::status, ACL_EVENT_RECORDED_STATUS_COMPLETE));
        return updated.ok() ? ACL_SUCCESS : ACL_ERROR_INTERNAL_ERROR;
    }
    (void)sim::runtime::Db::Update<sim::runtime::Event>(
        HcclSim::Storage::Eq(&sim::runtime::Event::id, eventIdx),
        HcclSim::Storage::Set(&sim::runtime::Event::status, ACL_EVENT_RECORDED_STATUS_COMPLETE));
    return ACL_SUCCESS;
}

aclError aclrtQueryEventStatus(aclrtEvent event, aclrtEventRecordedStatus* status)
{
    if (status == nullptr) {
        return ACL_ERROR_INVALID_PARAM;
    }
    const uint64_t eventId = reinterpret_cast<uintptr_t>(event);
    const auto currEvent = GetActiveEvent(eventId);
    if (!currEvent.ok()) {
        HCCL_VM_ERROR("event not found:{:d}", eventId);
        return ACL_ERROR_INVALID_PARAM;
    }
    if (currEvent->latest_record_seq == 0) {
        *status = static_cast<aclrtEventRecordedStatus>(currEvent->status);
        return ACL_SUCCESS;
    }
    *status = currEvent->latest_completed_record_seq >= currEvent->latest_record_seq ?
                  ACL_EVENT_RECORDED_STATUS_COMPLETE :
                  ACL_EVENT_RECORDED_STATUS_NOT_READY;
    return ACL_SUCCESS;
}

aclError aclrtQueryEventWaitStatus(aclrtEvent event, aclrtEventWaitStatus* status)
{
    if (status == nullptr) {
        return ACL_ERROR_INVALID_PARAM;
    }
    const uint64_t eventId = reinterpret_cast<uintptr_t>(event);
    const auto currEvent = GetActiveEvent(eventId);
    if (!currEvent.ok()) {
        return ACL_ERROR_INVALID_PARAM;
    }
    // wait_count 由 Proxy 提交时增加，completed_wait_count 由 Runner 完成时增加。
    *status = currEvent->completed_wait_count >= currEvent->wait_count ? ACL_EVENT_WAIT_STATUS_COMPLETE :
                                                                         ACL_EVENT_WAIT_STATUS_NOT_READY;
    return ACL_SUCCESS;
}

aclError aclrtSynchronizeEvent(aclrtEvent event) { return WaitEventRecord(reinterpret_cast<uintptr_t>(event), -1); }

aclError aclrtSynchronizeEventWithTimeout(aclrtEvent event, int32_t timeout)
{
    return WaitEventRecord(reinterpret_cast<uintptr_t>(event), timeout);
}

aclError aclrtEventElapsedTime(float* ms, aclrtEvent startEvent, aclrtEvent endEvent)
{
    if (!ms || !GetActiveEvent(reinterpret_cast<uintptr_t>(startEvent)).ok()
        || !GetActiveEvent(reinterpret_cast<uintptr_t>(endEvent)).ok()) {
        return ACL_ERROR_INVALID_PARAM;
    }
    *ms = 1;
    return ACL_SUCCESS;
}

aclError aclrtStreamWaitEvent(aclrtStream stream, aclrtEvent event)
{
    const uint64_t streamId = (uint64_t)(uintptr_t)stream;
    const uint64_t eventId = reinterpret_cast<uintptr_t>(event);
    const auto currEvent = GetActiveEvent(eventId);
    if (!currEvent.ok()) {
        HCCL_VM_ERROR("Invalid Event handle for WaitEvent, event={}", eventId);
        return ACL_ERROR_INVALID_PARAM;
    }

    const auto currStream = sim::runtime::Db::GetById<sim::runtime::Stream>(streamId);
    const bool isExternal = (currEvent->event_flag & ACL_EVENT_EXTERNAL) != 0;
    const uint64_t contextId = currStream.ok() ? currStream->ctx_id : 0;
    if (isExternal) {
        return ACL_SUCCESS;
    }
    if (graph::ShouldDeferEventToExplicitModel(streamId)) {
        return graph::AddTaskToModel(
                   streamId,
                   [=] {
                       return aclrtStreamWaitEvent(stream, event) == ACL_SUCCESS;
                   },
                   sim::operation::OpBinding::None) ?
                   ACL_SUCCESS :
                   ACL_ERROR_INTERNAL_ERROR;
    }
    auto recordSeq = currEvent->latest_record_seq;
    if (IsEagerSyncEvent(*currEvent.value, streamId)) {
        recordSeq = std::max(recordSeq, currEvent->min_wait_record_seq);
    }
    if (recordSeq == 0) {
        HCCL_VM_ERROR("Cannot wait an Event before Record, event={}", eventId);
        return ACL_ERROR_INVALID_PARAM;
    }

    // 当前只支持 QQTest 的同设备 Event。直接使用当前设备，
    // 不模拟通用的非当前流归属解析或跨设备 Event Wait。
    const uint64_t deviceId = sim::runtime::GetCurrDeviceId();
    if (deviceId != currEvent->device_id) {
        HCCL_VM_ERROR(
            "Event device mismatch, event={}, eventDevice={}, streamDevice={}", eventId, currEvent->device_id,
            deviceId);
        return ACL_ERROR_INVALID_PARAM;
    }
    if (!graph::JoinAclGraphOnEventWait(streamId, eventId, contextId)) {
        return ACL_ERROR_INVALID_PARAM;
    }
    // Wait 固定绑定提交时的 recordSeq，后续新 Record 不改变这次等待。
    HcclTaskMetaData task = MakeEventTask(HccLTaskMetaType::EVENT_WAIT, eventId, recordSeq, deviceId, streamId);
    uint32_t unusedIndex = 0;
    if (InsertTaskToCollection(&task, &unusedIndex) != HcclSim::HcclVmResult::HCCL_SIM_SUCCESS) {
        return ACL_ERROR_INTERNAL_ERROR;
    }
    const auto updated = sim::runtime::Db::Update<sim::runtime::Event>(
        HcclSim::Storage::Eq(&sim::runtime::Event::id, eventId),
        HcclSim::Storage::Set(&sim::runtime::Event::wait_count, currEvent->wait_count + 1));
    return updated.ok() ? ACL_SUCCESS : ACL_ERROR_INTERNAL_ERROR;
}

aclError aclrtStreamWaitEventWithTimeout(aclrtStream stream, aclrtEvent event, int32_t timeout)
{
    if (timeout == 0) {
        return aclrtStreamWaitEvent(stream, event);
    }
    return GetActiveEvent(reinterpret_cast<uintptr_t>(event)).ok() ? ACL_ERROR_RT_FEATURE_NOT_SUPPORT :
                                                                     ACL_ERROR_INVALID_PARAM;
}

aclError aclrtSetOpWaitTimeout(uint32_t timeout)
{
    (void)timeout;
    return ACL_SUCCESS;
}

aclError aclrtEventGetTimestamp(aclrtEvent event, uint64_t* timestamp)
{
    if (!timestamp || !GetActiveEvent(reinterpret_cast<uintptr_t>(event)).ok()) {
        return ACL_ERROR_INVALID_PARAM;
    }
    *timestamp = 0; // 模拟器未采集设备时间戳。
    return ACL_SUCCESS;
}

aclError aclrtGetEventId(aclrtEvent event, uint32_t* eventId)
{
    if (!eventId || !GetActiveEvent(reinterpret_cast<uintptr_t>(event)).ok()) {
        return ACL_ERROR_INVALID_PARAM;
    }
    *eventId = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(event));
    return ACL_SUCCESS;
}

aclError aclrtGetEventAvailNum(uint32_t* eventCount)
{
    auto serverId = sim::runtime::GetCurServerId();
    if (!eventCount || serverId == 0) {
        return ACL_ERROR_INVALID_PARAM;
    }
    sim::runtime::Runner runner;
    if (!sim::runtime::GetCurrRunnerTls(serverId, runner)) {
        return ACL_ERROR_INVALID_PARAM;
    }
    if (runner.current_ctx_id == 0) {
        return ACL_ERROR_INVALID_PARAM;
    }
    auto currCtx = sim::runtime::Db::GetById<sim::runtime::Context>(runner.current_ctx_id);
    if (!currCtx.ok()) {
        // not find
        HCCL_VM_ERROR("ctx not found:{:d}", runner.current_ctx_id);
        return ACL_ERROR_INVALID_PARAM;
    }
    auto& devId = currCtx.value->device_id;

    const auto* spec = sim::runtime::GetDeviceSpec(devId);
    if (!spec) {
        return ACL_ERROR_INVALID_PARAM;
    }

    // 可用数按有效句柄统计，已销毁的历史行不占用下一次申请的额度。
    using Event = sim::runtime::Event;
    const auto used = sim::runtime::Db::Count<Event>(HcclSim::Storage::And(
        HcclSim::Storage::Eq(&Event::device_id, devId),
        HcclSim::Storage::Eq(&Event::lifecycle, sim::runtime::EVENT_ACTIVE)));
    if (!used.ok()) {
        return ACL_ERROR_INTERNAL_ERROR;
    }
    const uint32_t capacity = spec->deviceRes.eventNum;
    *eventCount = *used < capacity ? capacity - static_cast<uint32_t>(*used) : 0;
    return ACL_SUCCESS;
}

#ifdef __cplusplus
}
#endif // __cplusplus
