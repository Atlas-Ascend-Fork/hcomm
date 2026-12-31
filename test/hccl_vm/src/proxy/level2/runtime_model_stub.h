/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#include "acl/acl_rt.h"
#include "operation_data/operation_data_ops.h"

enum class RtModelType : uint8_t {
    RT_MODEL_NORMAL,
    RT_MODEL_CAPTURE_MODEL,
};

namespace graph {
enum class ModelState { BUILDING, SEALED, READY, EXECUTING, FAILED };

// 每次 Execute 独占。跨轮不保留算子映射或私有事件。
struct ReplayContext {
    uint64_t trigger;
    uint64_t round;
    std::vector<std::shared_ptr<void>> events;
    std::unordered_map<uint32_t, sim::operation::OpContextSnapshot> replayOpByOriginalId;
};

struct Action {
    uint64_t stream;
    uint64_t comm;
    sim::operation::OpContextSnapshot op;
    std::function<bool(ReplayContext&)> launch;
};

using ReplayEvent = bool (*)(uint64_t stream, bool record, std::shared_ptr<void>& event);
using EndGraphNotify = std::function<bool(uint64_t stream, bool record)>;
using NotifyFactory = aclError (*)(EndGraphNotify&);

struct Model {
    RtModelType type;
    ModelState state = ModelState::BUILDING;
    std::string name;
    uint64_t context = 0;
    uint64_t executionStream = 0;         // ACLGraph 捕获头流，GE 取 EndTask 所在流
    std::unordered_set<uint64_t> streams; // 当前绑定，CaptureEnd 后解除
    // HCCL 通过 rtModelAddHcclStream 登记的通信流。GE 取回清单后用 Event 同步这些流。
    // GE 可以只登记而不绑定，所以不能从 streams 推算这份清单。
    std::unordered_set<uint64_t> registeredHcclStreams;
    std::unordered_set<uint64_t> actionStreams; // 添加动作时去重，执行前逐流校验
    std::vector<Action> actions;                // 包括图内 Event 和 EndGraph Record，按下发顺序保存
    // 在 HCCL 入口登记，不能从 actions 反推。没有生成任何动作的算子在回放时也要校验。
    std::vector<uint32_t> capturedOpIds;
    size_t eventSlotCount = 0;
    EndGraphNotify completionNotify; // 模型持有资源，每轮在当次 trigger 上消费
    uint64_t rounds = 0;
    uint64_t lastTrigger = 0; // 同流由 FIFO 串行，切换触发流前须保证旧 Wait 已消费模型的 Notify
    bool readsDeviceSlots = false; // rtGeneralCtrl 在 Host 回放阶段先读取间接地址

    bool IsAclGraph() const { return type == RtModelType::RT_MODEL_CAPTURE_MODEL; }

    // 同时有触发流和模型结束通知，才可以让触发流发出 START 并等待模型结束。
    // 没有触发流（例如 aclmdlRIExecute）或旧模型没有结束通知时，由 Host 直接等执行流。
    bool UsesTriggerStreamSync(uint64_t trigger) const { return trigger != 0 && static_cast<bool>(completionNotify); }

    // 保留每个动作的下发顺序。同一条流只需在执行前检查一次。
    void AppendAction(Action action)
    {
        actionStreams.insert(action.stream);
        actions.emplace_back(std::move(action));
    }
};

bool Exists(uint64_t model);
bool SetName(uint64_t model, const char* name);
bool GetName(uint64_t model, uint32_t capacity, char* name);
bool Abort(uint64_t model);
bool GetBoundModel(uint64_t stream, void** model);
bool RegisterHcclStream(uint64_t model, uint64_t stream);
aclError GetHcclStreams(uint64_t model, void** streams, uint32_t* count);
bool Bind(uint64_t model, uint64_t stream, uint32_t flag, bool added);
bool Unbind(uint64_t model, uint64_t stream);
aclError CreateEndGraphNotify(EndGraphNotify& submit);
aclError AddModelEndTask(uint64_t model, uint64_t stream, NotifyFactory create);
aclError Seal(uint64_t model, uint64_t stream, NotifyFactory create);
bool Load(uint64_t model);
// GE 建图和 ACLGraph 捕获期间都先保存任务，等 Execute 再下发。
bool ShouldDeferTaskToModel(uint64_t stream);
int RecordOp(sim::operation::OpDetailTab& detail, sim::operation::OpMemInfoTab& mem);
// GE 保存 Event API 调用。ACLGraph 用 Event 找到跨流依赖，另走下面的捕获接口。
bool ShouldDeferEventToExplicitModel(uint64_t stream);
bool AddTaskToModel(
    uint64_t stream, std::function<bool()> launch,
    sim::operation::OpBinding binding = sim::operation::OpBinding::Current, bool readsDeviceSlots = false);
bool Execute(uint64_t model, uint64_t trigger, bool synchronous = false);
bool Destroy(uint64_t model);
void CloseContext(uint64_t context);

void TrackAclGraphEventRecord(uint64_t stream, uint64_t event, ReplayEvent submit);
bool JoinAclGraphOnEventWait(uint64_t stream, uint64_t event, uint64_t context);
void ClearEventCaptureSource(uint64_t event);
void ResetSession();
} // namespace graph

extern "C" {
uint64_t CreateModelRecord(RtModelType type);
bool QueryCapturingModel(uint64_t stream, void** model);
bool IsModelOfType(uint64_t model, RtModelType type);
}
