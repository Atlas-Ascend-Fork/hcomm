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
#define HCCL_VM_MODULE "MODEL_STUB"

#include <cstdint>

#include "acl/acl_base.h"
#include "acl/acl_base_rt.h"
#include "acl/acl_mdl.h"
#include "acl/acl_rt.h"
#include "runtime_model_stub.h"
#include "super_kernel/super_kernel.h"
#include "runtime/base.h"
#include "sim_log.h"

// rt_external_base.h 只导出 RT_ERROR_NONE(=0)；真实 RT_ERROR_INVALID_VALUE 在 runtime 内部头,
// 这里用非 0 值表示失败即可, hlt 只判 rtError_t != RT_ERROR_NONE
static constexpr rtError_t kRtErrorInvalidValue = 1;

#ifdef __cplusplus
extern "C" {
#endif // __cplusplus

// torch_npu 在 CaptureEnd 后请求 SK 优化。模拟句柄是本进程的 modelId，不能传给真实 SK 库。
// 保留捕获时的原始动作，交给 Execute 逐轮下发。这里不执行融合，也不额外提交通信任务。
aclError aclskOptimize(aclmdlRI model, aclskOptions* options)
{
    (void)options;
    const auto id = reinterpret_cast<uint64_t>(model);
    if (!graph::Exists(id)) {
        return ACL_ERROR_INVALID_PARAM;
    }
    HCCL_VM_INFO("aclskOptimize model={}, replay original actions", id);
    return ACL_SUCCESS;
}

// GE 在下发后附加任务标签。仿真任务已经通过算子上下文关联，不消费这个诊断标签。
aclError aclrtCacheLastTaskExtendInfo(const char* tag, size_t tagLen)
{
    (void)tag;
    (void)tagLen;
    return ACL_SUCCESS;
}

// Runtime 模型接口。句柄是进程内分配的模型 ID。
// GE 用 rtModelCreate 建显式模型，ACLGraph 在 CaptureBegin 内部创建捕获模型。
// 两者共用动作列表和执行流程，只有后者向 CaptureGetInfo 报告 ACTIVE。
rtError_t rtModelCreate(rtModel_t* mdl, uint32_t flag)
{
    // 对齐 runtime：rtsModelCreate 校验 flag==0；rtModelCreate 的 flag 在 ApiImpl 中亦未参与建型
    if (mdl == nullptr || flag != 0U) {
        return kRtErrorInvalidValue;
    }
    const uint64_t modelId = CreateModelRecord(RtModelType::RT_MODEL_NORMAL);
    if (modelId == 0) {
        return kRtErrorInvalidValue;
    }
    *mdl = (rtModel_t)(uintptr_t)modelId;
    HCCL_VM_INFO("model={}", modelId);
    return RT_ERROR_NONE;
}

rtError_t rtModelGetId(rtModel_t mdl, uint32_t* modelId)
{
    const auto id = reinterpret_cast<uint64_t>(mdl);
    if (!modelId || !graph::Exists(id)) {
        return kRtErrorInvalidValue;
    }
    *modelId = static_cast<uint32_t>(id);
    return RT_ERROR_NONE;
}

rtError_t rtGetModelByStream(rtStream_t stream, rtModel_t* mdl)
{
    return graph::GetBoundModel(reinterpret_cast<uint64_t>(stream), mdl) ? RT_ERROR_NONE : kRtErrorInvalidValue;
}

rtError_t rtModelAddHcclStream(rtStream_t stream, rtModel_t mdl)
{
    return graph::RegisterHcclStream(reinterpret_cast<uint64_t>(mdl), reinterpret_cast<uint64_t>(stream)) ?
               RT_ERROR_NONE :
               kRtErrorInvalidValue;
}

rtError_t rtModelGetHcclStream(rtModel_t mdl, rtStream_t* streams, uint32_t* count)
{
    return graph::GetHcclStreams(reinterpret_cast<uint64_t>(mdl), streams, count);
}

rtError_t rtModelBindStream(rtModel_t mdl, rtStream_t stm, uint32_t flag)
{
    return graph::Bind(reinterpret_cast<uint64_t>(mdl), reinterpret_cast<uint64_t>(stm), flag, false) ?
               RT_ERROR_NONE :
               kRtErrorInvalidValue;
}

rtError_t rtStreamAddToModel(rtStream_t stm, rtModel_t captureMdl)
{
    return graph::Bind(reinterpret_cast<uint64_t>(captureMdl), reinterpret_cast<uint64_t>(stm), 1, true) ?
               RT_ERROR_NONE :
               kRtErrorInvalidValue;
}

rtError_t rtEndGraph(rtModel_t mdl, rtStream_t stm)
{
    return graph::Seal(reinterpret_cast<uint64_t>(mdl), reinterpret_cast<uint64_t>(stm), graph::CreateEndGraphNotify);
}

rtError_t rtEndGraphEx(rtModel_t mdl, rtStream_t stm, uint32_t flags)
{
    (void)flags;
    return rtEndGraph(mdl, stm);
}

rtError_t rtModelLoadComplete(rtModel_t mdl)
{
    return graph::Load(reinterpret_cast<uint64_t>(mdl)) ? RT_ERROR_NONE : kRtErrorInvalidValue;
}

rtError_t rtModelExecute(rtModel_t mdl, rtStream_t stm, uint32_t flag)
{
    (void)flag;
    return graph::Execute(reinterpret_cast<uint64_t>(mdl), reinterpret_cast<uint64_t>(stm)) ? RT_ERROR_NONE :
                                                                                              kRtErrorInvalidValue;
}

rtError_t rtModelExecuteSync(rtModel_t mdl, rtStream_t stm, uint32_t flag, int32_t timeout)
{
    (void)timeout;
    (void)flag;
    return graph::Execute(reinterpret_cast<uint64_t>(mdl), reinterpret_cast<uint64_t>(stm), true) ?
               RT_ERROR_NONE :
               kRtErrorInvalidValue;
}

rtError_t rtModelUnbindStream(rtModel_t mdl, rtStream_t stm)
{
    return graph::Unbind(reinterpret_cast<uint64_t>(mdl), reinterpret_cast<uint64_t>(stm)) ? RT_ERROR_NONE :
                                                                                             kRtErrorInvalidValue;
}

rtError_t rtModelDestroy(rtModel_t mdl)
{
    return graph::Destroy(reinterpret_cast<uint64_t>(mdl)) ? RT_ERROR_NONE : kRtErrorInvalidValue;
}

// GE 显式建图。BindStream 指定任务归属，EndTask 指定结束通知的位置，BuildEnd 停止添加动作。
aclError aclmdlRIBuildBegin(aclmdlRI* model, uint32_t flag)
{
    return rtModelCreate(model, flag) == RT_ERROR_NONE ? ACL_SUCCESS : ACL_ERROR_INVALID_PARAM;
}

aclError aclmdlRIBindStream(aclmdlRI model, aclrtStream stream, uint32_t flag)
{
    if (flag != ACL_MODEL_STREAM_FLAG_HEAD && flag != ACL_MODEL_STREAM_FLAG_DEFAULT) {
        return ACL_ERROR_INVALID_PARAM;
    }
    if (!IsModelOfType(reinterpret_cast<uint64_t>(model), RtModelType::RT_MODEL_NORMAL)) {
        return ACL_ERROR_INVALID_PARAM;
    }
    return rtModelBindStream(model, stream, flag) == RT_ERROR_NONE ? ACL_SUCCESS : ACL_ERROR_INVALID_PARAM;
}

aclError aclmdlRIEndTask(aclmdlRI model, aclrtStream stream)
{
    return graph::AddModelEndTask(
        reinterpret_cast<uint64_t>(model), reinterpret_cast<uint64_t>(stream), graph::CreateEndGraphNotify);
}

aclError aclmdlRIBuildEnd(aclmdlRI model, void* reserve)
{
    if (reserve || !IsModelOfType(reinterpret_cast<uint64_t>(model), RtModelType::RT_MODEL_NORMAL)) {
        return ACL_ERROR_INVALID_PARAM;
    }
    return rtModelLoadComplete(model) == RT_ERROR_NONE ? ACL_SUCCESS : ACL_ERROR_INVALID_PARAM;
}

aclError aclmdlRIUnbindStream(aclmdlRI model, aclrtStream stream)
{
    return rtModelUnbindStream(model, stream) == RT_ERROR_NONE ? ACL_SUCCESS : ACL_ERROR_INVALID_PARAM;
}

// ACLGraph 捕获。创建模型后先绑定头流，后续可通过显式加流或跨流 Event Wait 加入。
aclError aclmdlRICaptureBegin(aclrtStream stream, aclmdlRICaptureMode mode)
{
    if (stream == nullptr) {
        HCCL_VM_ERROR("with null stream");
        return ACL_ERROR_INVALID_PARAM;
    }
    const uint64_t streamId = (uint64_t)(uintptr_t)stream;
    const uint64_t modelId = CreateModelRecord(RtModelType::RT_MODEL_CAPTURE_MODEL);
    if (modelId == 0) {
        return ACL_ERROR_INTERNAL_ERROR;
    }
    // flag=0 对应 RT_HEAD_STREAM，只有该流可以结束捕获
    const rtError_t ret = rtModelBindStream((rtModel_t)(uintptr_t)modelId, stream, 0U);
    if (ret != RT_ERROR_NONE) {
        // 流已被其他会话绑定（重复 capture 同一流），回滚会话
        HCCL_VM_ERROR("bind stream[{}] failed, ret={}, rollback model={}", streamId, static_cast<int>(ret), modelId);
        (void)rtModelDestroy((rtModel_t)(uintptr_t)modelId);
        return ACL_ERROR_INVALID_PARAM;
    }
    HCCL_VM_INFO("stream[{}] mode[{}] model[{}], capture session started", streamId, static_cast<int>(mode), modelId);
    return ACL_SUCCESS;
}

// GE 的 BindStream 只指定任务归属。CaptureGetInfo 对 GE 始终返回 NONE，
// 对 ACLGraph 则从该流加入捕获起返回 ACTIVE，直到头流 CaptureEnd。
aclError aclmdlRICaptureGetInfo(aclrtStream stream, aclmdlRICaptureStatus* status, aclmdlRI* modelRI)
{
    // GLOBAL 是捕获模式，不意味着所有流自动属于同一个图。
    void* ri = nullptr;
    const bool active = QueryCapturingModel(reinterpret_cast<uint64_t>(stream), &ri);
    if (status != nullptr) {
        *status = active ? ACL_MODEL_RI_CAPTURE_STATUS_ACTIVE : ACL_MODEL_RI_CAPTURE_STATUS_NONE;
    }
    if (modelRI != nullptr) {
        *modelRI = active ? static_cast<aclmdlRI>(ri) : nullptr;
    }
    return ACL_SUCCESS;
}

// 结束捕获：收口 CAPTURE 会话（等价 rtEndGraph + rtModelLoadComplete），
// 经 modelRI 归还句柄，后续 ExecuteAsync/GetId/Destroy 均基于该句柄。
aclError aclmdlRICaptureEnd(aclrtStream stream, aclmdlRI* modelRI)
{
    if (modelRI) {
        *modelRI = nullptr;
    }
    if (stream == nullptr || modelRI == nullptr) {
        HCCL_VM_ERROR("with null input");
        return ACL_ERROR_INVALID_PARAM;
    }
    const uint64_t streamId = (uint64_t)(uintptr_t)stream;
    void* ri = nullptr;
    if (!QueryCapturingModel(streamId, &ri)) {
        // 对齐真实语义 RT_ERROR_STREAM_NOT_CAPTURED（107029）
        HCCL_VM_WARN("on stream[{}] without active capture", streamId);
        return ACL_ERROR_RT_STREAM_NOT_CAPTURED;
    }
    const uint64_t modelId = (uint64_t)(uintptr_t)ri;
    const auto result = rtEndGraph(ri, stream);
    if (result != RT_ERROR_NONE) {
        return static_cast<aclError>(result);
    }
    if (rtModelLoadComplete(ri) != RT_ERROR_NONE) {
        (void)rtModelDestroy(ri);
        HCCL_VM_ERROR("failed, stream={}, model={}", streamId, modelId);
        return ACL_ERROR_INTERNAL_ERROR;
    }
    *modelRI = static_cast<aclmdlRI>(ri);
    HCCL_VM_INFO("stream[{}] model[{}], session sealed", streamId, modelId);
    return ACL_SUCCESS;
}

// HCCL 在捕获期间用此接口临时切换模式。当前桩不模拟各模式对线程调用的限制。
aclError aclmdlRICaptureThreadExchangeMode(aclmdlRICaptureMode* mode)
{
    (void)mode;
    return ACL_SUCCESS;
}

// 两类模型共用的 ACL 接口。

aclError aclmdlRISetName(aclmdlRI model, const char* name)
{
    return graph::SetName(reinterpret_cast<uint64_t>(model), name) ? ACL_SUCCESS : ACL_ERROR_INVALID_PARAM;
}

aclError aclmdlRIGetName(aclmdlRI model, uint32_t maxLen, char* name)
{
    return graph::GetName(reinterpret_cast<uint64_t>(model), maxLen, name) ? ACL_SUCCESS : ACL_ERROR_INVALID_PARAM;
}

aclError aclmdlRIExecute(aclmdlRI model, int32_t timeout)
{
    return rtModelExecuteSync(model, nullptr, 0, timeout) == RT_ERROR_NONE ? ACL_SUCCESS : ACL_ERROR_INVALID_PARAM;
}

aclError aclmdlRIExecuteAsync(aclmdlRI modelRI, aclrtStream stream)
{
    if (modelRI == nullptr) {
        HCCL_VM_ERROR("with null modelRI");
        return ACL_ERROR_INVALID_PARAM;
    }
    const uint64_t modelId = (uint64_t)(uintptr_t)modelRI;
    if (!graph::Exists(modelId)) {
        return ACL_ERROR_INVALID_PARAM;
    }
    const rtError_t ret = rtModelExecute(modelRI, stream, 0U);
    if (ret != RT_ERROR_NONE) {
        HCCL_VM_ERROR("model[{}] replay failed, rtRet={}", modelId, static_cast<int>(ret));
        return ACL_ERROR_INTERNAL_ERROR;
    }
    return ACL_SUCCESS;
}

aclError aclmdlRIAbort(aclmdlRI model)
{
    return graph::Abort(reinterpret_cast<uint64_t>(model)) ? ACL_SUCCESS : ACL_ERROR_INVALID_PARAM;
}

aclError aclmdlRIGetId(aclmdlRI modelRI, uint32_t* modelRIId)
{
    return rtModelGetId(modelRI, modelRIId) == RT_ERROR_NONE ? ACL_SUCCESS : ACL_ERROR_INVALID_PARAM;
}

aclError aclmdlRIDestroy(aclmdlRI modelRI)
{
    if (modelRI == nullptr) {
        HCCL_VM_ERROR("with null modelRI");
        return ACL_ERROR_INVALID_PARAM;
    }
    const uint64_t modelId = (uint64_t)(uintptr_t)modelRI;
    if (!graph::Exists(modelId)) {
        return ACL_ERROR_INVALID_PARAM;
    }
    const rtError_t ret = rtModelDestroy(modelRI);
    if (ret != RT_ERROR_NONE) {
        HCCL_VM_ERROR("model[{}] failed, rtRet={}", modelId, static_cast<int>(ret));
        return ACL_ERROR_INTERNAL_ERROR;
    }
    HCCL_VM_INFO("model[{}]", modelId);
    return ACL_SUCCESS;
}

// ── rtEvent* 空桩 ──────────────────────────────────────────────
// hlt 图模式 hcomRunTest 在 rtModelLoadComplete 之后、rtModelExecute 重放之前,
// 直接调用 rtEventSynchronize(end_event) 同步 (hlt_hccl_base_test.cc:1449)。

rtError_t rtEventSynchronize(rtEvent_t evt)
{
    (void)evt;
    return RT_ERROR_NONE;
}

rtError_t rtEventSynchronizeWithTimeout(rtEvent_t evt, const int32_t timeout)
{
    (void)evt;
    (void)timeout;
    return RT_ERROR_NONE;
}

rtError_t rtEventElapsedTime(float32_t* timeInterval, rtEvent_t startEvent, rtEvent_t endEvent)
{
    (void)startEvent;
    (void)endEvent;
    if (timeInterval != nullptr) {
        *timeInterval = 0.0f;
    }
    return RT_ERROR_NONE;
}

// rts* 别名(新命名) 与 rt* 一一对应, 内部直接转发
rtError_t rtsModelCreate(rtModel_t* mdl, uint32_t flag) { return rtModelCreate(mdl, flag); }

rtError_t rtsModelBindStream(rtModel_t mdl, rtStream_t stm, uint32_t flag) { return rtModelBindStream(mdl, stm, flag); }

rtError_t rtsEndGraph(rtModel_t mdl, rtStream_t stm) { return rtEndGraph(mdl, stm); }

rtError_t rtsModelLoadComplete(rtModel_t mdl, void* reserve)
{
    (void)reserve;
    return rtModelLoadComplete(mdl);
}

rtError_t rtsModelExecute(rtModel_t mdl, int32_t timeout)
{
    (void)timeout;
    return rtModelExecute(mdl, nullptr, 0U);
}

rtError_t rtsModelUnbindStream(rtModel_t mdl, rtStream_t stm) { return rtModelUnbindStream(mdl, stm); }

rtError_t rtsModelDestroy(rtModel_t mdl) { return rtModelDestroy(mdl); }

#ifdef __cplusplus
}
#endif // __cplusplus
