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
#define HCCL_VM_MODULE "RUNTIME_MODEL_STUB"

#include "runtime_model_stub.h"
#include "runtime_state/db_sim_runner_common.h"
#include "runtime_state/db_sim_runner_ops.h"
#include "runtime_state/sim_models.h"
#include "sim_log.h"

#include <algorithm>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <utility>

extern "C" aclError WaitStreamTasksDone(uint64_t streamId);

namespace {
using graph::Model;
using graph::ModelState;

// 一个线程按流查模型、准备追加动作时，另一个线程可能正结束捕获或销毁模型。
// 读写模型表、流到模型的对应关系、Event 的捕获来源，以及切换模型状态时都用这把锁。
// Execute 先将模型改为 EXECUTING，再放开锁去下发任务或等待流。下发时可能再次进入这里查模型。
std::mutex modelMutex;
uint64_t nextModelId = 1;

using ModelTable = std::unordered_map<uint64_t, std::shared_ptr<Model>>;

// 第一次查表时才创建，后续调用都返回同一张表。进程退出时先释放模型持有的 Notify，
// 再销毁文件级的 Notify 分配器，兼容调用方没有显式执行 aclFinalize 的情况。
ModelTable& ModelsById()
{
    static ModelTable models;
    return models;
}
std::unordered_map<uint64_t, uint64_t> boundModelIdByStream;
struct EventCaptureSource {
    uint64_t model;
    uint64_t stream;
    // Record 动作先入队。首次跨流 Wait 为两端分配同一槽，未配对的 Record 不创建私有事件。
    std::shared_ptr<size_t> slot;
    graph::ReplayEvent submit;
    bool waited = false;
};
std::unordered_map<uint64_t, EventCaptureSource> captureSourceByEvent;

// 调用方已持有 modelMutex。返回的 shared_ptr 让模型在放开锁后仍然存活。
std::shared_ptr<Model> Find(uint64_t id)
{
    const auto it = ModelsById().find(id);
    return it == ModelsById().end() ? nullptr : it->second;
}

// 任务桩用它决定新任务交给哪个模型。调用方已持有 modelMutex。
// 先查这条流绑定了谁，再看模型是否还接受新动作。GE 在 BindStream 后开始收任务，
// BuildEnd 后流仍然绑定，但模型已经 READY。回放时模型为 EXECUTING，重新进入任务桩会直接下发。
uint64_t FindModelIdForNewTask(uint64_t stream)
{
    const auto it = boundModelIdByStream.find(stream);
    if (it == boundModelIdByStream.end()) {
        return 0;
    }
    const auto& model = ModelsById().at(it->second);
    return model->state == ModelState::BUILDING ? it->second : 0;
}

// CaptureGetInfo 和跨流 Event 只关心 ACLGraph。调用方已持有 modelMutex。
// CaptureBegin 的头流、显式加入的流、通过 Event Wait 加入的流，在 CaptureEnd 前返回图 ID。
// GE 即使正在收任务，也没有调用 CaptureBegin，因此这里返回 0，CaptureGetInfo 对外报告 NONE。
uint64_t FindAclGraphCaptureId(uint64_t stream)
{
    const auto id = FindModelIdForNewTask(stream);
    return id && ModelsById().at(id)->IsAclGraph() ? id : 0;
}

// 仅解除本模型拥有的流绑定及原始 Event 关联，已保存的动作和私有槽号仍可回放。
void Detach(uint64_t id, const Model& model)
{
    for (auto stream : model.streams) {
        auto it = boundModelIdByStream.find(stream);
        if (it != boundModelIdByStream.end() && it->second == id) {
            boundModelIdByStream.erase(it);
        }
    }
    for (auto it = captureSourceByEvent.begin(); it != captureSourceByEvent.end();) {
        if (it->second.model == id) {
            it = captureSourceByEvent.erase(it);
        } else {
            ++it;
        }
    }
}

// 读取当前线程在本服务器上的 Runtime 上下文，查询失败返回无效 ID 0。
uint64_t CurrentContextId()
{
    sim::runtime::Runner runner{};
    const auto serverId = sim::runtime::GetCurServerId();
    if (!sim::runtime::GetCurrRunnerTls(serverId, runner)) {
        return 0;
    }
    return runner.current_ctx_id;
}

// 按存储主键确认流仍存活且属于指定上下文。同一设备可以有多个上下文。
bool ValidStream(uint64_t stream, uint64_t context)
{
    const auto row = sim::runtime::Db::GetById<sim::runtime::Stream>(stream);
    if (!row.ok()) {
        return false;
    }
    return row->ctx_id == context;
}

// 校验当前线程与目标流的上下文一致，供绑定、注册和 EndTask 共用。
uint64_t CurrentContextForStream(uint64_t stream)
{
    if (!stream) {
        return 0;
    }
    const auto context = CurrentContextId();
    if (!context) {
        return 0;
    }
    if (!ValidStream(stream, context)) {
        return 0;
    }
    return context;
}

} // namespace

// 直接绑定当前线程保存的非零 Context ID，不再查 Context 表。未绑定首流的模型也随该 Context 回收。
uint64_t CreateModelRecord(RtModelType type)
{
    const auto contextId = CurrentContextId();
    if (!contextId) {
        return 0;
    }
    std::lock_guard<std::mutex> lock(modelMutex);
    const auto id = nextModelId++;
    auto model = std::make_shared<Model>();
    model->type = type;
    model->context = contextId;
    ModelsById().emplace(id, std::move(model));
    return id;
}

// 供 CaptureGetInfo 和 CaptureEnd 查询 ACLGraph。未捕获时清空可选的输出句柄。
bool QueryCapturingModel(uint64_t stream, void** result)
{
    std::lock_guard<std::mutex> lock(modelMutex);
    auto id = FindAclGraphCaptureId(stream);
    if (result) {
        *result = reinterpret_cast<void*>(id);
    }
    return id != 0;
}

// 检查模型存在且类型匹配，供显式建图 API 排除捕获模型。
bool IsModelOfType(uint64_t id, RtModelType type)
{
    std::lock_guard<std::mutex> lock(modelMutex);
    auto model = Find(id);
    return model && model->type == type;
}

namespace graph {
// 验证公开模型句柄是否仍在本进程的模型表中。
bool Exists(uint64_t id)
{
    std::lock_guard<std::mutex> lock(modelMutex);
    return ModelsById().count(id) != 0;
}

// 复制用户提供的模型名，模型无需持有调用方的字符缓冲区。
bool SetName(uint64_t id, const char* name)
{
    std::lock_guard<std::mutex> lock(modelMutex);
    auto model = Find(id);
    if (!model || !name) {
        return false;
    }
    model->name = name;
    return true;
}

// 复制模型名及末尾空字符，缓冲区不足时拒绝截断。
bool GetName(uint64_t id, uint32_t capacity, char* name)
{
    std::lock_guard<std::mutex> lock(modelMutex);
    const auto model = Find(id);
    if (!model || !name || capacity <= model->name.size()) {
        return false;
    }
    std::memcpy(name, model->name.c_str(), model->name.size() + 1);
    return true;
}

// 将已就绪模型置为失败，禁止后续执行。当前不支持中断正在下发的模型。
bool Abort(uint64_t id)
{
    std::lock_guard<std::mutex> lock(modelMutex);
    auto model = Find(id);
    if (!model || model->state != ModelState::READY) {
        return false;
    }
    model->state = ModelState::FAILED;
    return true;
}

// 查询显式模型的持久流绑定。有效流未绑定或只参与 ACLGraph 时返回空模型。
bool GetBoundModel(uint64_t stream, void** result)
{
    if (!result || !stream) {
        return false;
    }
    const auto row = sim::runtime::Db::GetById<sim::runtime::Stream>(stream);
    if (!row.ok()) {
        return false;
    }
    std::lock_guard<std::mutex> lock(modelMutex);
    const auto binding = boundModelIdByStream.find(stream);
    *result = nullptr;
    if (binding == boundModelIdByStream.end()) {
        return true;
    }
    if (!ModelsById().at(binding->second)->IsAclGraph()) {
        *result = reinterpret_cast<void*>(binding->second);
    }
    return true;
}

// 登记 HCCL 使用的流。捕获模型同时接管该流，显式模型仅登记，绑定由 GE 单独完成。
bool RegisterHcclStream(uint64_t id, uint64_t stream)
{
    const auto context = CurrentContextForStream(stream);
    if (!context) {
        return false;
    }
    std::lock_guard<std::mutex> lock(modelMutex);
    auto model = Find(id);
    if (!model || model->context != context) {
        return false;
    }
    if (model->IsAclGraph()) {
        if (model->state != ModelState::BUILDING) {
            return false;
        }
        auto binding = boundModelIdByStream.emplace(stream, id);
        if (!binding.second && binding.first->second != id) {
            return false;
        }
        model->streams.insert(stream);
    }
    model->registeredHcclStreams.insert(stream);
    return true;
}

// streams 为空时查询数量，否则按输入容量复制 HCCL 流句柄并回填实际数量。
aclError GetHcclStreams(uint64_t id, void** streams, uint32_t* count)
{
    std::lock_guard<std::mutex> lock(modelMutex);
    const auto model = Find(id);
    if (!model || !count) {
        return ACL_ERROR_INVALID_PARAM;
    }
    if (streams) {
        if (*count < model->registeredHcclStreams.size()) {
            return ACL_ERROR_RT_INSUFFICIENT_INPUT_ARRAY;
        }
        for (const auto stream : model->registeredHcclStreams) {
            *streams++ = reinterpret_cast<void*>(stream);
        }
    }
    *count = static_cast<uint32_t>(model->registeredHcclStreams.size());
    return ACL_SUCCESS;
}

// 建立流到模型的唯一映射。ACLGraph 先绑定头流再加入其他流，GE 可绑定多个 HEAD。
bool Bind(uint64_t id, uint64_t stream, uint32_t flag, bool added)
{
    const auto context = CurrentContextForStream(stream);
    if (!context) {
        return false;
    }
    std::lock_guard<std::mutex> lock(modelMutex);
    auto model = Find(id);
    if (!model || model->state != ModelState::BUILDING || model->context != context) {
        return false;
    }
    if (model->IsAclGraph()) {
        const bool hasHead = model->executionStream != 0;
        if (added != hasHead || (!added && flag != 0)) {
            return false;
        }
    }
    auto binding = boundModelIdByStream.emplace(stream, id);
    if (!binding.second && binding.first->second != id) {
        return false;
    }
    model->streams.insert(stream);
    if (!flag && !model->executionStream && !model->completionNotify) {
        model->executionStream = stream;
    }
    return true;
}

// 解除显式模型的一条绑定。入口流被解绑后拒绝再次执行，捕获流由 Seal 统一解除。
bool Unbind(uint64_t id, uint64_t stream)
{
    std::lock_guard<std::mutex> lock(modelMutex);
    auto model = Find(id);
    if (!model || model->IsAclGraph() || model->state == ModelState::EXECUTING) {
        return false;
    }
    if (!model->streams.erase(stream)) {
        return false;
    }
    boundModelIdByStream.erase(stream);
    if (model->executionStream == stream) {
        model->executionStream = 0;
    }
    return true;
}

// 资源由模型持有。Record 在建图时就排入动作序列，Wait 的触发流到执行时才知道。
static aclError AppendCompletion(Model& model, uint64_t stream, NotifyFactory create)
{
    EndGraphNotify notify;
    const auto ret = create(notify);
    if (ret != ACL_SUCCESS) {
        return ret;
    }
    model.executionStream = stream;
    model.completionNotify = notify;
    model.AppendAction({stream, 0, {}, [stream, notify](ReplayContext& ctx) {
                            return !ctx.trigger || notify(stream, true);
                        }});
    return ACL_SUCCESS;
}

// GE 的 EndTask 是一条流内任务。之后还可以在其他流追加动作，直到 BuildEnd。
aclError AddModelEndTask(uint64_t id, uint64_t stream, NotifyFactory create)
{
    const auto context = CurrentContextForStream(stream);
    std::lock_guard<std::mutex> lock(modelMutex);
    auto model = Find(id);
    if (!model || model->IsAclGraph() || model->context != context || FindModelIdForNewTask(stream) != id
        || model->completionNotify) {
        return ACL_ERROR_INVALID_PARAM;
    }
    return AppendCompletion(*model, stream, create);
}

// ACLGraph 由 CaptureEnd 自动补结束任务，解除原始流和用户事件的捕获关系。
aclError Seal(uint64_t id, uint64_t stream, NotifyFactory create)
{
    std::lock_guard<std::mutex> lock(modelMutex);
    auto model = Find(id);
    if (!model || model->state != ModelState::BUILDING || !model->streams.count(stream)) {
        return ACL_ERROR_INVALID_PARAM;
    }
    if (model->IsAclGraph()) {
        if (stream != model->executionStream) {
            return ACL_ERROR_RT_STREAM_CAPTURE_UNMATCHED;
        }
        const auto ret = AppendCompletion(*model, stream, create);
        if (ret != ACL_SUCCESS) {
            return ret;
        }
        Detach(id, *model);
        model->streams.clear();
    }
    model->state = ModelState::SEALED;
    return ACL_SUCCESS;
}

// GE BuildEnd 可直接将模型设为 READY。兼容旧 HLT 没有显式 EndTask 的构建路径。
bool Load(uint64_t id)
{
    std::lock_guard<std::mutex> lock(modelMutex);
    auto model = Find(id);
    if (!model || !model->executionStream
        || (model->state != ModelState::SEALED && (model->IsAclGraph() || model->state != ModelState::BUILDING))) {
        return false;
    }
    model->state = ModelState::READY;
    return true;
}

// 立即追加 Record 动作，等跨流 Wait 出现再回填槽号。原 Event 在回放前可销毁。
void TrackAclGraphEventRecord(uint64_t stream, uint64_t event, ReplayEvent submit)
{
    std::lock_guard<std::mutex> lock(modelMutex);
    const auto id = FindAclGraphCaptureId(stream);
    if (!id) {
        captureSourceByEvent.erase(event);
        return;
    }
    auto slot = std::make_shared<size_t>(SIZE_MAX);
    captureSourceByEvent[event] = {id, stream, slot, submit};
    ModelsById().at(id)->AppendAction({stream, 0, {}, [stream, slot, submit](ReplayContext& ctx) {
                                           return *slot == SIZE_MAX || submit(stream, true, ctx.events[*slot]);
                                       }});
}

// Wait 使目标流加入同一捕获模型。同流顺序由队列保证，跨流依赖每轮新建一个私有事件。
bool JoinAclGraphOnEventWait(uint64_t stream, uint64_t event, uint64_t context)
{
    std::lock_guard<std::mutex> lock(modelMutex);
    auto it = captureSourceByEvent.find(event);
    if (it == captureSourceByEvent.end()) {
        return true;
    }
    auto& record = it->second;
    auto& model = *ModelsById().at(record.model);
    if (context != model.context || record.waited) {
        return false;
    }
    const auto binding = boundModelIdByStream.emplace(stream, record.model);
    if (!binding.second && binding.first->second != record.model) {
        return false;
    }
    record.waited = true; // 每代只允许一次 Wait，包括同流 Wait。
    if (record.stream != stream) {
        const auto slot = model.eventSlotCount++;
        *record.slot = slot;
        model.AppendAction({stream, 0, {}, [stream, slot, submit = record.submit](ReplayContext& ctx) {
                                return submit(stream, false, ctx.events[slot]);
                            }});
    }
    model.streams.insert(stream);
    return true;
}

// 删除用户事件的捕获来源，防止 Reset 或 Destroy 后的 Wait 再把流加入旧图。
void ClearEventCaptureSource(uint64_t event)
{
    std::lock_guard<std::mutex> lock(modelMutex);
    captureSourceByEvent.erase(event);
}

// 供 D2D、Kernel、Notify 桩判断是否把下发动作追加到模型，涵盖两种建图方式。
bool ShouldDeferTaskToModel(uint64_t stream)
{
    std::lock_guard<std::mutex> lock(modelMutex);
    return FindModelIdForNewTask(stream) != 0;
}

// GE 建图时保存原 Event 的 Record、Wait 和 Reset 调用。ACLGraph 需要立即判断 Wait 流是否加入捕获。
bool ShouldDeferEventToExplicitModel(uint64_t stream)
{
    std::lock_guard<std::mutex> lock(modelMutex);
    const auto id = FindModelIdForNewTask(stream);
    return id && !ModelsById().at(id)->IsAclGraph();
}

// 仅标记正在捕获的 ACLGraph 算子，按原流程分配 opIter。登记和 CaptureEnd 互斥。
int RecordOp(sim::operation::OpDetailTab& detail, sim::operation::OpMemInfoTab& mem)
{
    std::unique_lock<std::mutex> lock(modelMutex);
    const auto id = FindAclGraphCaptureId(detail.streamId);
    if (!id) {
        lock.unlock();
        return sim::operation::InsertOpDetailAndMem(detail, mem);
    }
    detail.captureOnly = 1;
    if (sim::operation::InsertOpDetailAndMem(detail, mem) != 0) {
        return -1;
    }
    ModelsById().at(id)->capturedOpIds.push_back(detail.id);
    HCCL_VM_INFO("ACLGraph captured opDetailId={} model_id={}", detail.id, id);
    return 0;
}

// 按下发顺序保存闭包、通信域和可选算子身份。间接拷贝额外标记回放时需要 Host 读槽。
bool AddTaskToModel(
    uint64_t stream, std::function<bool()> launch, sim::operation::OpBinding binding, bool readsDeviceSlots)
{
    std::lock_guard<std::mutex> lock(modelMutex);
    const auto id = FindModelIdForNewTask(stream);
    if (!id) {
        return false;
    }
    const auto op = binding == sim::operation::OpBinding::Current ? sim::operation::SaveOpContext() :
                                                                    sim::operation::OpContextSnapshot{};
    auto& model = *ModelsById().at(id);
    model.readsDeviceSlots |= readsDeviceSlots;
    model.AppendAction({stream, sim::runtime::g_cur_comm_key, op, [launch = std::move(launch)](ReplayContext&) {
                            return launch();
                        }});
    return true;
}

// Execute 可能与建图分属不同线程。让下发桩看到本轮算子身份，退出时还原调用方。
struct ReplayScope {
    uint64_t comm = sim::runtime::g_cur_comm_key;
    sim::operation::OpContextSnapshot op = sim::operation::SaveOpContext();

    ~ReplayScope()
    {
        sim::runtime::g_cur_comm_key = comm;
        sim::operation::RestoreOpContext(op);
    }
};

// 复制建图时的参数和内存描述，重新分配明细、内存行、opIter 和 endSeq，返回本轮身份。
static bool CloneOp(uint32_t original, sim::operation::OpContextSnapshot& copy)
{
    sim::operation::OpDetailTab detail{};
    sim::operation::OpMemInfoTab mem{};
    if (sim::operation::QueryOpDetailById(original, detail) != 0) {
        return false;
    }
    if (sim::operation::QueryOpMemInfoByOpDetailId(original, mem) != 0) {
        return false;
    }
    detail.endSeq = 0;
    if (sim::operation::InsertOpDetailAndMem(detail, mem) != 0) {
        return false;
    }
    if (sim::operation::AssignOpEndSeq(detail.id) != 0) {
        return false;
    }
    copy = sim::operation::SaveOpContext();
    return true;
}

// 首轮使用建图时身份。从第二轮起，每轮第一次遇到某个原始 opDetailId 才克隆一次。
// 同一算子的多个动作共享这次克隆，其他算子和下一轮不会复用。
static bool LaunchAction(const Action& action, ReplayContext& ctx)
{
    sim::runtime::g_cur_comm_key = action.comm;
    auto op = action.op;
    if (ctx.round > 1 && op.opDetailId) {
        const auto originalId = op.opDetailId;
        const auto it = ctx.replayOpByOriginalId.find(originalId);
        if (it != ctx.replayOpByOriginalId.end()) {
            op = it->second;
        } else {
            if (!CloneOp(originalId, op)) {
                HCCL_VM_ERROR("Cannot clone model opDetail {}", originalId);
                return false;
            }
            // 键始终是建图时的 ID。只在克隆成功后保存本轮的新身份，供该算子的后续动作复用。
            ctx.replayOpByOriginalId.emplace(originalId, op);
        }
    }
    sim::operation::RestoreOpContext(op);
    return action.launch(ctx);
}

// 将启动、模型动作、完成等待依次提交。没有触发流或没有结束通知时，在此逐流等待。
static bool ReplayActions(uint64_t id, const Model& model, uint64_t trigger)
{
    ReplayScope scope;
    ReplayContext ctx{trigger, model.rounds + 1, {}, {}};
    ctx.events.resize(model.eventSlotCount);
    // 首轮按模型清除标记，即使没有生成动作或回放中途失败，也要校验已录制的算子。
    if (ctx.round == 1 && sim::operation::ActivateCapturedOps(model.capturedOpIds) != 0) {
        return false;
    }
    const bool useTriggerStreamSync = model.UsesTriggerStreamSync(trigger);
    if (useTriggerStreamSync
        && sim::operation::InsertModelExecStart(sim::runtime::GetCurrDeviceId(), trigger, id, model.executionStream)
               != 0) {
        return false;
    }
    bool launched = true;
    for (const auto& action : model.actions) {
        if (!LaunchAction(action, ctx)) {
            HCCL_VM_ERROR("Graph launch failed, stream={}, originalOp={}", action.stream, action.op.opDetailId);
            launched = false;
            break;
        }
    }
    // 后续轮次仍按首次动作克隆。无动作或因中途失败未到达的算子也需留下缺任务记录。
    if (ctx.round > 1) {
        for (auto originalId : model.capturedOpIds) {
            sim::operation::OpContextSnapshot unused{};
            if (!ctx.replayOpByOriginalId.count(originalId) && !CloneOp(originalId, unused)) {
                return false;
            }
        }
    }
    if (!launched) {
        return false;
    }
    if (useTriggerStreamSync) {
        sim::runtime::g_cur_comm_key = 0;
        sim::operation::RestoreOpContext({});
        return model.completionNotify(trigger, false);
    }
    for (auto stream : model.actionStreams) {
        if (WaitStreamTasksDone(stream) != ACL_SUCCESS) {
            return false;
        }
    }
    return model.actionStreams.count(model.executionStream)
           || WaitStreamTasksDone(model.executionStream) == ACL_SUCCESS;
}

// 下发前校验流归属。捕获已解绑原始流，显式模型则要求动作流仍绑定在本模型上。
static bool ExecuteInCurrentContext(uint64_t id, const Model& model, uint64_t trigger)
{
    if (CurrentContextId() != model.context || (trigger && !ValidStream(trigger, model.context))
        || !ValidStream(model.executionStream, model.context)) {
        return false;
    }
    for (auto stream : model.actionStreams) {
        if ((!model.IsAclGraph() && !model.streams.count(stream))
            || (stream != model.executionStream && stream != trigger && !ValidStream(stream, model.context))) {
            return false;
        }
    }
    // 不同触发流之间没有 FIFO。前轮 Wait 消费后才能复用同一个完成 Notify。
    if (model.lastTrigger && model.lastTrigger != trigger && WaitStreamTasksDone(model.lastTrigger) != ACL_SUCCESS) {
        return false;
    }
    // GE 的 rtGeneralCtrl 拷贝动作在 Host 上调用 ResolveCopyAddress 读取本轮源、目的地址。
    // 必须先等触发流上的地址更新完成。START_SUB 只能约束 Runner，无法阻止 Host 提前读槽。
    // 没有 EndTask 的旧模型也缺少 START → START_SUB，跨流启动前仍需等待。
    const bool legacyCrossStream = !model.completionNotify && trigger != model.executionStream;
    if (trigger && (model.readsDeviceSlots || legacyCrossStream) && WaitStreamTasksDone(trigger) != ACL_SUCCESS) {
        return false;
    }
    return ReplayActions(id, model, trigger);
}

// 锁内占用 READY 模型，锁外提交本轮任务。成功才增加轮次，部分下发失败禁止自动重试。
bool Execute(uint64_t id, uint64_t trigger, bool synchronous)
{
    std::unique_lock<std::mutex> lock(modelMutex);
    auto model = Find(id);
    if (!model || model->state != ModelState::READY || !model->executionStream) {
        return false;
    }
    model->state = ModelState::EXECUTING;
    lock.unlock();
    const bool useTriggerStreamSync = model->UsesTriggerStreamSync(trigger);
    const bool submitted = ExecuteInCurrentContext(id, *model, trigger);
    bool ok = submitted;
    // 同步接口等触发流完成。没有使用触发流时，ReplayActions 已经逐流等待。
    if (submitted && synchronous && useTriggerStreamSync) {
        ok = WaitStreamTasksDone(trigger) == ACL_SUCCESS;
    }
    lock.lock();
    model->state = ok ? ModelState::READY : ModelState::FAILED; // 部分动作可能已下发，失败后禁止重试。
    // 同步执行超时时同样要记住已提交的触发流，销毁时才能等它消费完 Notify。
    if (submitted) {
        model->lastTrigger = useTriggerStreamSync && (!synchronous || !ok) ? trigger : 0;
    }
    if (ok) {
        ++model->rounds;
    }
    // 记录执行结果与模型实例。相同的首流可能先后绑定多张图，不能用流号代替模型标识。
    HCCL_VM_INFO(
        "{} execute={} head stream={} actions={} model_id={} success={}", model->IsAclGraph() ? "ACLGraph" : "HCOM",
        model->rounds, model->executionStream, model->actions.size(), id, ok ? 1 : 0);
    return ok;
}

// 拒绝销毁正在下发的模型。清除引用后由模型释放闭包、私有槽描述及完成通知。
bool Destroy(uint64_t id)
{
    std::unique_lock<std::mutex> lock(modelMutex);
    auto model = Find(id);
    if (!model || model->state == ModelState::EXECUTING) {
        return false;
    }
    // 还给设备的 Notify ID 可能立即分配给其他模型，先保证最后一次提交已消费它。
    if (model->lastTrigger) {
        // 独占此模型，但不能在等流期间阻塞其他模型下发。
        model->state = ModelState::EXECUTING;
        lock.unlock();
        const auto result = WaitStreamTasksDone(model->lastTrigger);
        lock.lock();
        if (result != ACL_SUCCESS) {
            model->state = ModelState::FAILED;
            return false;
        }
    }
    Detach(id, *model);
    ModelsById().erase(id);
    return true;
}

// Context 关闭时按创建归属批量移除模型，包括尚未绑定和已经解除捕获绑定的模型。
void CloseContext(uint64_t context)
{
    std::lock_guard<std::mutex> lock(modelMutex);
    for (auto it = ModelsById().begin(); it != ModelsById().end();) {
        if (it->second->context == context) {
            Detach(it->first, *it->second);
            it = ModelsById().erase(it);
        } else {
            ++it;
        }
    }
}

// aclFinalize 期间释放未显式销毁的模型。此时 Notify 分配器、统计表和数据库都还可用。
void ResetSession()
{
    std::lock_guard<std::mutex> lock(modelMutex);
    ModelsById().clear();
    boundModelIdByStream.clear();
    captureSourceByEvent.clear();
}
} // namespace graph
