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
#define HCCL_VM_MODULE "CONFIG_STUB"

#include <atomic>
#include <cstdint>
#include <iostream>
#include <mutex>
#include <unordered_map>
#include <unistd.h>
#include <vector>

#include "acl/acl_base.h"
#include "acl/acl_rt.h"
#include "sim_log.h"
#include "runtime/base.h"
#include "runtime/event.h"
#include "runtime_state/db_sim_runner_common.h"
#include "runtime_state/db_sim_runner_ops.h"
#include "runtime_state/sim_models.h"
#include "sim_common_defs.h"
#include "device_spec/device_spec_types.h"
#include "resource_limit_manager.h"
#include "ascend_hal.h"
#include "storage/table_access.h"

// 将 aclrt 设备资源限制类型映射到 halGetDeviceInfo 的 moduleType, 对齐真实 runtime 数据源:
// RawDevice::InitResource 用 halGetDeviceInfo(AICORE/VECTOR_CORE, CORE_NUM) 初始化 resLimitArray_,
// 之后 aclrtGetStreamResLimit / aclrtGetResInCurrentThread 读取该缓存值(dev->GetResValue)。
static int32_t MapResLimitTypeToModule(aclrtDevResLimitType type)
{
    switch (type) {
        case ACL_RT_DEV_RES_CUBE_CORE:
            return static_cast<int32_t>(MODULE_TYPE_AICORE);
        case ACL_RT_DEV_RES_VECTOR_CORE:
            return static_cast<int32_t>(MODULE_TYPE_VECTOR_CORE);
        default:
            return -1;
    }
}

namespace {
// map 中存在 key 即表示已设置；value=0 也是合法覆盖值。
std::mutex g_streamAivMutex;
std::unordered_map<uint64_t, uint32_t> g_streamAivCoreNums; // key = stream, value = aivcorenum
thread_local uint64_t g_aivResLimitStreamId = 0;            // 线程 Thread 通过 Use 选中的 streamId

// 校验stream是否存在，将 aclrtStream 解析成 DB streamId 及其所属 deviceKey
// streamId：输出 DB Stream 主键（Stream.id）
// deviceKey：输出 DB Device 主键（Device.id）
aclError ResolveStreamAndDevice(aclrtStream stream, uint64_t& streamId, uint64_t& deviceKey)
{
    if (stream == nullptr) {
        HCCL_VM_ERROR("stream is null");
        return ACL_ERROR_INVALID_PARAM;
    }

    streamId = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(stream));
    auto result = sim::runtime::Db::GetById<sim::runtime::Stream>(streamId);
    if (!result.ok()) {
        HCCL_VM_ERROR("stream not found, streamId={}", streamId);
        return ACL_ERROR_INVALID_PARAM;
    }
    sim::runtime::Stream streamRecord = *result;

    streamId = streamRecord.id;
    auto context = sim::runtime::Db::GetById<sim::runtime::Context>(streamRecord.ctx_id);
    if (!context.ok()) {
        HCCL_VM_ERROR("context not found, streamId={}, ctxId={}", streamId, streamRecord.ctx_id);
        return ACL_ERROR_INVALID_PARAM;
    }
    deviceKey = context->device_id;
    return ACL_SUCCESS;
}
// 查询 Device 当前有效核数，不访问 Stream map
// type：Cube/Vector 资源类型；value：输出核数
aclError GetDeviceResValue(aclrtDevResLimitType type, uint32_t* value)
{
    if (value == nullptr) {
        return ACL_ERROR_INVALID_PARAM;
    }
    const int32_t moduleType = MapResLimitTypeToModule(type);
    if (moduleType < 0) {
        HCCL_VM_ERROR("unsupported res limit type[{}]", static_cast<int32_t>(type));
        return ACL_ERROR_INVALID_PARAM;
    }
    int64_t coreNum = 0;
    const drvError_t drvRet = halGetDeviceInfo(
        static_cast<uint32_t>(sim::runtime::GetCurrDeviceId()), moduleType, static_cast<int32_t>(INFO_TYPE_CORE_NUM),
        &coreNum);
    if (drvRet != DRV_ERROR_NONE) {
        HCCL_VM_ERROR("halGetDeviceInfo fail, moduleType[{}], drvRet[{}]", moduleType, static_cast<int32_t>(drvRet));
        return ACL_ERROR_RT_FAILURE;
    }
    *value = static_cast<uint32_t>(coreNum);
    return ACL_SUCCESS;
}

// 查询指定 Stream 是否在 map 中设置了 AIV 覆盖值。
// 返回 true 时通过 value 输出覆盖核数；返回 false 表示未设置，调用方应回退为 Device AIV核数
bool GetStreamAivCoreNum(uint64_t streamId, uint32_t& value)
{
    std::lock_guard<std::mutex> lock(g_streamAivMutex);
    const auto it = g_streamAivCoreNums.find(streamId);
    if (it == g_streamAivCoreNums.end()) {
        return false;
    }
    value = it->second;
    return true;
}
} // namespace
// 在删除 Stream 行前调用: aclrt_stream_stub.cc
// 清理已被销毁 Stream 的 Runtime 配置，避免 streamId 残留
void HcclVmClearStreamResLimit(uint64_t streamId)
{
    {
        std::lock_guard<std::mutex> lock(g_streamAivMutex);
        (void)g_streamAivCoreNums.erase(streamId);
    }
    if (g_aivResLimitStreamId == streamId) {
        g_aivResLimitStreamId = 0;
    }
}

#ifdef __cplusplus
extern "C" {
#endif // __cplusplus

aclError aclrtSetSysParamOpt(aclSysParamOpt opt, int64_t value)
{
    (void)opt;
    (void)value;
    HCCL_VM_WARN("not support");
    return ACL_SUCCESS;
}

aclError aclrtGetSysParamOpt(aclSysParamOpt opt, int64_t* value)
{
    (void)opt;
    (void)value;
    HCCL_VM_WARN("not support");
    return ACL_SUCCESS;
}

aclError aclrtGetDeviceResLimit(int32_t deviceId, aclrtDevResLimitType type, uint32_t* value)
{
    (void)deviceId;
    return GetDeviceResValue(type, value);
}

aclError aclrtSetDeviceResLimit(int32_t deviceId, aclrtDevResLimitType type, uint32_t value)
{
    if (type != ACL_RT_DEV_RES_VECTOR_CORE) {
        HCCL_VM_WARN("only VECTOR supported now, type[{}] ignored", static_cast<int32_t>(type));
        return ACL_SUCCESS;
    }
    if (!HCCL_VM_CHECK_AIV_RES_LIMIT(value)) {
        return ACL_ERROR_RT_PARAM_INVALID;
    }
    // 硬件上限 AIV_CORE_NUM：超过则 clamp (替换为默认值)
    if (value > AIV_CORE_NUM) {
        HCCL_VM_WARN("value {} exceeds AIV_CORE_NUM {}, clamp", value, AIV_CORE_NUM);
        value = AIV_CORE_NUM;
    }
    g_aivCoreNum = value; // 进程级：只记在本进程
    HCCL_VM_INFO("deviceId[{}] VECTOR_CORE={} (process-level)", deviceId, value);
    return ACL_SUCCESS;
}

aclError aclrtResetDeviceResLimit(int32_t deviceId)
{
    (void)deviceId;
    g_aivCoreNum = AIV_CORE_NUM;
    HCCL_VM_INFO("AIV core num reset to {}", AIV_CORE_NUM);
    return ACL_SUCCESS;
}

// 查询指定 Stream 的核数：stream 可传 nullptr 表示当前默认流。
// 优先返回 Stream map 中的 Vector 覆盖值；未设置则回退 Device 当前值
aclError aclrtGetStreamResLimit(aclrtStream stream, aclrtDevResLimitType type, uint32_t* value)
{
    if (value == nullptr) {
        return ACL_ERROR_INVALID_PARAM;
    }
    uint64_t streamId = 0;  // DB Stream 主键
    uint64_t deviceKey = 0; // DB Device 主键
    const aclError resolveRet = ResolveStreamAndDevice(stream, streamId, deviceKey);
    if (resolveRet != ACL_SUCCESS) {
        return resolveRet;
    }

    // 只有 Vector 有 Stream 覆盖表；map 命中时才返回 Stream 值。
    if (type == ACL_RT_DEV_RES_VECTOR_CORE && GetStreamAivCoreNum(streamId, *value)) {
        HCCL_VM_INFO("streamId={}, VECTOR_CORE={} (stream-level)", streamId, *value);
        return ACL_SUCCESS;
    }
    // 未设置覆盖值（或查询 Cube）时，动态回退 Device 当前有效值。
    return GetDeviceResValue(type, value);
}

aclError aclrtSetStreamResLimit(aclrtStream stream, aclrtDevResLimitType type, uint32_t value)
{
    if (type != ACL_RT_DEV_RES_VECTOR_CORE) { // 只让 AIV/Vector 生效
        HCCL_VM_WARN("only VECTOR supported now, type[{}] ignored", static_cast<int32_t>(type));
        return ACL_SUCCESS;
    }

    // 解析 Stream 主键及其所属 Device
    uint64_t streamId = 0;
    uint64_t deviceKey = 0;
    const aclError resolveRet = ResolveStreamAndDevice(stream, streamId, deviceKey);
    if (resolveRet != ACL_SUCCESS) {
        return resolveRet;
    }

    // 从该 Device 的 YAML spec 只读获取硬件默认核数，不修改 Device 当前有效值。
    uint32_t hardwareVectorCoreNum = 0;
    uint32_t hardwareCubeCoreNum = 0; // 不使用，仅作为入参
    if (!sim::runtime::GetHardwareCoreCounts(deviceKey, hardwareVectorCoreNum, hardwareCubeCoreNum)) {
        HCCL_VM_ERROR("get hardware core counts failed, streamId={}, deviceKey={}", streamId, deviceKey);
        return ACL_ERROR_RT_FAILURE;
    }

    if (value > hardwareVectorCoreNum) { // Stream 覆盖值不能超过硬件总核数
        HCCL_VM_ERROR("VECTOR_CORE {} exceeds hardware limit {}, streamId={}", value, hardwareVectorCoreNum, streamId);
        return ACL_ERROR_RT_PARAM_INVALID;
    }

    {
        std::lock_guard<std::mutex> lock(g_streamAivMutex);
        g_streamAivCoreNums[streamId] = value; // 写进程级 map
    }
    HCCL_VM_INFO("streamId={}, VECTOR_CORE={} (stream-level)", streamId, value);
    return ACL_SUCCESS;
}

aclError aclrtResetStreamResLimit(aclrtStream stream)
{
    // 解析流并校验其存在；deviceKey 此处只用于辅助解析
    uint64_t streamId = 0;
    uint64_t deviceKey = 0;
    const aclError resolveRet = ResolveStreamAndDevice(stream, streamId, deviceKey);
    if (resolveRet != ACL_SUCCESS) {
        return resolveRet;
    }
    {
        std::lock_guard<std::mutex> lock(g_streamAivMutex);
        (void)g_streamAivCoreNums.erase(streamId); // 删除该 Stream 的覆盖项
    }
    // 只清配置，不解绑；后续 GetRes 因 map 无值而回退 Device。
    HCCL_VM_INFO("streamId={} stream-level VECTOR_CORE reset", streamId);
    return ACL_SUCCESS;
}

aclError aclrtUseStreamResInCurrentThread(aclrtStream stream)
{
    // 解析并校验 Stream 存在，得到 streamId。
    uint64_t streamId = 0;
    uint64_t deviceKey = 0;
    const aclError resolveRet = ResolveStreamAndDevice(stream, streamId, deviceKey);
    if (resolveRet != ACL_SUCCESS) {
        return resolveRet;
    }
    // TLS 写入当前线程可见的 Stream 主键；只影响调用线程
    g_aivResLimitStreamId = streamId;
    HCCL_VM_DEBUG("bind streamId={} to current thread", streamId);
    return ACL_SUCCESS;
}

aclError aclrtUnuseStreamResInCurrentThread(aclrtStream stream)
{
    // 解析并校验参数 Stream，得到 streamId
    uint64_t streamId = 0;
    uint64_t deviceKey = 0;
    const aclError resolveRet = ResolveStreamAndDevice(stream, streamId, deviceKey);
    if (resolveRet != ACL_SUCCESS) {
        return resolveRet;
    }
    if (g_aivResLimitStreamId == streamId) { // 只有解绑当前线程实际绑定的 Stream 才清除
        g_aivResLimitStreamId = 0;
        HCCL_VM_INFO("unbind streamId={} from current thread", streamId);
    } else {
        HCCL_VM_WARN("streamId={} is not bound in current thread, keep existing binding", streamId);
    }
    return ACL_SUCCESS;
}

// 优先级：当前线程绑定的 Stream 覆盖值 > Device 当前有效值 > 硬件默认
aclError aclrtGetResInCurrentThread(aclrtDevResLimitType type, uint32_t* value)
{
    if (value == nullptr) {
        return ACL_ERROR_INVALID_PARAM;
    }
    if (type == ACL_RT_DEV_RES_VECTOR_CORE && g_aivResLimitStreamId != 0
        && GetStreamAivCoreNum(g_aivResLimitStreamId, *value)) {
        HCCL_VM_DEBUG("streamId={}, VECTOR_CORE={} (current-thread stream override)", g_aivResLimitStreamId, *value);
        return ACL_SUCCESS;
    }
    // 未绑定、Stream 未设置 type，或查询 Cube：统一回退 Device查询。
    return GetDeviceResValue(type, value);
}

aclError aclrtGetOpTimeOutInterval(uint64_t* interval)
{
    if (interval == nullptr) {
        return ACL_ERROR_INVALID_PARAM;
    }
    *interval = 5ULL * 1000ULL * 1000ULL;
    return ACL_SUCCESS;
}

#ifdef __cplusplus
}
#endif // __cplusplus
