/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "independent_op_context_manager.h"
#include "log.h"
#include "adapter_rts_common.h"
#include "common/comm_engine_utils_pub.h"
#include "comm_engine/engine_ctx/engine_ctx_pub.h"

namespace hccl {
ContextManager::ContextManager() {}

ContextManager::~ContextManager() {}

HcclResult ContextManager::CreateCommEngineCtx(const std::string& tag, CommEngine engine, uint64_t size, void** ctx)
{
    std::lock_guard<std::mutex> lock(mutex_);
    // 阻止重复创建
    if (contextMap_.find(tag) != contextMap_.end()) {
        auto engineCtxMap = contextMap_[tag];
        CHK_PRT_RET(
            engineCtxMap.find(engine) != engineCtxMap.end(),
            HCCL_ERROR(
                "[%s] already exist a context with same key, tag[%s], engine[%s]", __func__, tag.c_str(),
                GetEnumToString(GetCommEngineStatusStrMap(), engine).c_str()),
            HCCL_E_PARA);
    }

    void* ctxData = nullptr;
    // 区分设备类型
    HcclMemType type;
    if (engine == COMM_ENGINE_CPU || engine == COMM_ENGINE_CPU_TS || engine == COMM_ENGINE_CCU) {
        type = HCCL_MEM_TYPE_HOST;
        ctxData = malloc(size);
        CHK_PTR_NULL(ctxData);
        s32 sRet = memset_s(ctxData, size, 0, size);
        if (sRet != EOK) {
            HCCL_ERROR("[%s] memset_s failed, ret[%d]", __func__, sRet);
            free(ctxData);
            ctxData = nullptr;
            return HCCL_E_INTERNAL;
        }
    } else if (engine == COMM_ENGINE_AICPU || engine == COMM_ENGINE_AICPU_TS || engine == COMM_ENGINE_AIV) {
        type = HCCL_MEM_TYPE_DEVICE;
        CHK_RET(hrtMalloc(&ctxData, size));
    } else {
        HCCL_ERROR(
            "[%s] not support engine type[%s]", __func__, GetEnumToString(GetCommEngineStatusStrMap(), engine).c_str());
        return HCCL_E_PARA;
    }

    contextMap_[tag][engine] = {type, ctxData, size};
    *ctx = contextMap_[tag][engine].addr;
    HCCL_INFO(
        "[%s]create context success, tag[%s], engine[%s]", __func__, tag.c_str(),
        GetEnumToString(GetCommEngineStatusStrMap(), engine).c_str());

    return HCCL_SUCCESS;
}

HcclResult ContextManager::GetCommEngineCtxNoLock(const std::string& tag, CommEngine engine, void** ctx, uint64_t* size)
{
    // Ctx未创建返回
    if (contextMap_.find(tag) == contextMap_.end()) {
        HCCL_INFO("[%s] not exist a context with tag[%s]", __func__, tag.c_str());
        return HCCL_E_PARA;
    } else {
        auto engineCtxMap = contextMap_[tag];
        if (engineCtxMap.find(engine) == engineCtxMap.end()) {
            HCCL_INFO(
                "[%s] not exist a context with tag[%s], engine[%s]", __func__, tag.c_str(),
                GetEnumToString(GetCommEngineStatusStrMap(), engine).c_str());
            return HCCL_E_PARA;
        }
    }

    *ctx = contextMap_[tag][engine].addr;
    *size = contextMap_[tag][engine].size;
    HCCL_INFO(
        "[%s]get context success, tag[%s], engine[%s]", __func__, tag.c_str(),
        GetEnumToString(GetCommEngineStatusStrMap(), engine).c_str());
    return HCCL_SUCCESS;
}

HcclResult ContextManager::GetCommEngineCtx(const std::string& tag, CommEngine engine, void** ctx, uint64_t* size)
{
    std::lock_guard<std::mutex> lock(mutex_);
    return GetCommEngineCtxNoLock(tag, engine, ctx, size);
}

HcclResult ContextManager::CopyCommEngineCtx(
    const std::string& tag, CommEngine engine, const void* srcCtx, uint64_t size, uint64_t dstCtxOffset)
{
    CHK_PTR_NULL(srcCtx);
    // 持锁完成“查 ctx 信息 + 边界校验 + 拷贝”：避免并发 DestroyCommEngineCtx 释放 dstCtx 后仍被写入
    std::lock_guard<std::mutex> lock(mutex_);
    void* dstCtx = nullptr;
    uint64_t dstSize = 0;
    CHK_RET(GetCommEngineCtxNoLock(tag, engine, &dstCtx, &dstSize));
    // 写区间必须落在 ctx 实际长度内：先比偏移、再比剩余空间，避免 dstCtxOffset + size 回绕
    CHK_PRT_RET(
        dstCtxOffset > dstSize || size > dstSize - dstCtxOffset,
        HCCL_ERROR(
            "[%s]copy engine ctx failed: dst range out of buffer. tag[%s], engine[%s], dstSize[%llu], "
            "dstCtxOffset[%llu], copySize[%llu]",
            __func__, tag.c_str(), GetEnumToString(GetCommEngineStatusStrMap(), engine).c_str(),
            static_cast<unsigned long long>(dstSize), static_cast<unsigned long long>(dstCtxOffset),
            static_cast<unsigned long long>(size)),
        HCCL_E_PARA);
    // 与 V2 路径 EngineCtxs::CopyCommEngineCtx 复用同一个拷贝原语，避免两侧语义漂移
    CHK_RET(static_cast<HcclResult>(
        HcommEngineCtxCopy(engine, static_cast<uint8_t*>(dstCtx) + dstCtxOffset, srcCtx, size)));
    HCCL_INFO(
        "[%s]copy engine ctx success, tag[%s], engine[%s]", __func__, tag.c_str(),
        GetEnumToString(GetCommEngineStatusStrMap(), engine).c_str());
    return HCCL_SUCCESS;
}

HcclResult ContextManager::DestroyCommEngineCtx(const std::string& tag, CommEngine engine)
{
    std::lock_guard<std::mutex> lock(mutex_);
    // Ctx不存在返回错误
    if (contextMap_.find(tag) == contextMap_.end()) {
        HCCL_ERROR("[%s] not exist a context with tag[%s]", __func__, tag.c_str());
        return HCCL_E_PARA;
    }
    auto& engineCtxMap = contextMap_[tag];
    if (engineCtxMap.find(engine) == engineCtxMap.end()) {
        HCCL_ERROR(
            "[%s] not exist a context with tag[%s], engine[%s]", __func__, tag.c_str(),
            GetEnumToString(GetCommEngineStatusStrMap(), engine).c_str());
        return HCCL_E_PARA;
    }
    // 获取内存信息
    HcclMem& memInfo = engineCtxMap[engine];
    // 释放内存
    if (memInfo.type == HCCL_MEM_TYPE_HOST) {
        free(memInfo.addr);
    } else if (memInfo.type == HCCL_MEM_TYPE_DEVICE) {
        CHK_RET(hrtFree(memInfo.addr));
    } else {
        HCCL_ERROR("[%s] invalid memory type[%d]", __func__, memInfo.type);
        return HCCL_E_PARA;
    }
    // 从映射中移除
    engineCtxMap.erase(engine);
    if (engineCtxMap.empty()) {
        contextMap_.erase(tag);
    }

    HCCL_INFO(
        "[%s]destroy context success, tag[%s], engine[%s]", __func__, tag.c_str(),
        GetEnumToString(GetCommEngineStatusStrMap(), engine).c_str());
    return HCCL_SUCCESS;
}
} // namespace hccl
