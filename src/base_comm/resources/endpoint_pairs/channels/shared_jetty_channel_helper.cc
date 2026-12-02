/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "shared_jetty_channel_helper.h"
#include "log.h"
#include "env_config/env_config_v2.h"
#include "adapter_rts_common.h"
#include <chrono>
#include <thread>

namespace hcomm {

// 轮询临时 connection 状态机到 EXCHANGEABLE（jetty 已创建），或超时失败
static HcclResult WaitForJettyCreated(Hccl::DevUbConnection& conn, uint32_t timeoutS)
{
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(timeoutS);
    while (true) {
        Hccl::RmaConnStatus st = conn.GetStatus();
        if (st == Hccl::RmaConnStatus::EXCHANGEABLE || st == Hccl::RmaConnStatus::READY) {
            return HCCL_SUCCESS;
        }
        if (st == Hccl::RmaConnStatus::CONN_INVALID) {
            HCCL_ERROR("[SharedJettyChannelHelper::%s] temp connection became CONN_INVALID.", __func__);
            return HCCL_E_INTERNAL;
        }
        if (st == Hccl::RmaConnStatus::CLOSE) {
            HCCL_ERROR("[SharedJettyChannelHelper::%s] temp connection CLOSED.", __func__);
            return HCCL_E_INTERNAL;
        }
        if (std::chrono::steady_clock::now() >= deadline) {
            HCCL_ERROR(
                "[SharedJettyChannelHelper::%s] wait jetty create timeout[%us], conn[%s].", __func__, timeoutS,
                conn.Describe().c_str());
            return HCCL_E_TIMEOUT;
        }
        constexpr uint32_t kRetrySleepMs = 2;
        std::this_thread::sleep_for(std::chrono::milliseconds(kRetrySleepMs));
    }
}

// 分配 device 内存并清零：PI/CI 必须初值为 0，否则生产者索引非 0 会导致首条 WQE 越界
static HcclResult AllocAndZeroQueueIndex(void** ptr, uint64_t size, const char* name)
{
    HcclResult allocRet = hrtMalloc(ptr, size);
    if (allocRet != HCCL_SUCCESS || *ptr == nullptr) {
        HCCL_ERROR("[SharedJettyChannelHelper::%s] hrtMalloc %s failed, ret[%d].", __func__, name, allocRet);
        return HCCL_E_MEMORY;
    }
    aclError memsetRet = aclrtMemset(*ptr, size, 0, size);
    if (memsetRet != ACL_SUCCESS) {
        HCCL_ERROR("[SharedJettyChannelHelper::%s] aclrtMemset %s failed, ret[%d].", __func__, name, memsetRet);
        (void)hrtFree(*ptr);
        *ptr = nullptr;
        return HCCL_E_MEMORY;
    }
    return HCCL_SUCCESS;
}

// 首次创建共享 jetty：用临时 connection 走完整 jetty 创建流程，分配共享 PI/CI device 内存
static HcclResult ProvideSharedJettyCtx(
    const TempConnFactory& tempConnFactory, uint64_t sharedQueueIndexMemSize, JettyContext::Ctx& ctx,
    JettyContext::TpReleaseCb& outTpReleaseCb)
{
    std::unique_ptr<Hccl::DevUbConnection> tempConn = tempConnFactory();
    CHK_SMART_PTR_NULL(tempConn);
    // 使用 HCCL_CONNECT_TIMEOUT
    const auto timeoutS = static_cast<uint32_t>(Hccl::EnvConfig::GetInstance().GetSocketConfig().GetLinkTimeOut());
    CHK_RET(WaitForJettyCreated(*tempConn, timeoutS));

    // 通过适配层提取 jetty 字段（含 sqDepth），不直接调 legacy GetJettyInfo
    CHK_RET(ExtractJettyInfoFromConn(tempConn.get(), ctx));

    // 分配共享 PI/CI device 内存并清零，供同 endpoint 下后续 channel 复用。
    // 失败时释放已分配的指针，避免 device 内存泄漏。
    auto cleanup = [&ctx]() {
        if (ctx.sqPiPtr != nullptr) {
            (void)hrtFree(ctx.sqPiPtr);
            ctx.sqPiPtr = nullptr;
        }
        if (ctx.sqCiPtr != nullptr) {
            (void)hrtFree(ctx.sqCiPtr);
            ctx.sqCiPtr = nullptr;
        }
        if (ctx.cqPiPtr != nullptr) {
            (void)hrtFree(ctx.cqPiPtr);
            ctx.cqPiPtr = nullptr;
        }
        if (ctx.cqCiPtr != nullptr) {
            (void)hrtFree(ctx.cqCiPtr);
            ctx.cqCiPtr = nullptr;
        }
    };
    struct QueueIndexEntry {
        void** ptr;
        const char* name;
    };
    QueueIndexEntry entries[] = {
        {&ctx.sqPiPtr, "sqPiPtr"},
        {&ctx.sqCiPtr, "sqCiPtr"},
        {&ctx.cqPiPtr, "cqPiPtr"},
        {&ctx.cqCiPtr, "cqCiPtr"},
    };
    for (const auto& entry : entries) {
        HcclResult allocRet = AllocAndZeroQueueIndex(entry.ptr, sharedQueueIndexMemSize, entry.name);
        if (allocRet != HCCL_SUCCESS) {
            cleanup();
            return allocRet;
        }
    }
    ctx.queueIndexMemSize = sharedQueueIndexMemSize;
    // 所有可能失败的操作完成后，再分离 jetty 所有权，阻止临时 connection 析构销毁 jetty。
    // 若提前 DetachJetty，后续 PI/CI 分配失败时 jetty 会因所有权已分离而泄漏。
    // DetachJetty 自身失败时也需调用 cleanup() 释放已分配的 PI/CI device 内存，避免泄漏。
    HcclResult transferRet = DetachConnJetty(tempConn.get());
    if (transferRet != HCCL_SUCCESS) {
        cleanup();
        return transferRet;
    }
    // 移交 TP 引用所有权给 JettyContext：临时 connection 析构不再 ReleaseTp。
    // 背景：临时 connection"申请即析构释放"会使 TpManager 缓存 useCnt 归零被 erase，
    // 同（地址对 + qos）的后续申请逐个击穿缓存重复发起 get TP list 内核查询，高频建链下
    // 内核 URMA 内存耗尽。移交后缓存条目随共享 jetty 生命周期保活。
    // 无有效 TP 引用（tpHandle=0）或已移交过时回调置空，析构路径本就跳过释放，行为不变；
    // jetty 所有权移交不回滚：即使 TP 移交真实失败，jetty 仍由 JettyContext 保管，
    // TP 引用未移交，退化为临时 connection 析构释放的旧行为，仅丢失缓存保活优化，不影响正确性。
    // 顺序不变量：本移交必须是 provideCtx 的最后一步，其后不得再插入可失败步骤——回调一旦填充，
    // TP 引用的释放责任随之移交（connection 已置 releaseTpOnDestroy_=false）；若未来违反该顺序，
    // 由 JettyContext::Acquire 第二段失败路径的回调兜底执行保护（见 jetty_context.cc 契约防御）。
    HcclResult tpDetachRet = DetachConnTpOwnership(tempConn.get(), outTpReleaseCb);
    if (tpDetachRet != HCCL_SUCCESS) {
        HCCL_WARNING(
            "[%s] DetachConnTpOwnership ret[%d], tp ownership not transferred, tp ref falls back to release by "
            "temp conn destroy.",
            __func__, tpDetachRet);
        outTpReleaseCb = nullptr;
    }
    // 临时 connection 析构：jetty/JFC 与 TP 引用所有权均已移交，ReleaseResource 均跳过销毁/释放
    return HCCL_SUCCESS;
}

HcclResult AcquireSharedJettyForChannel(
    Endpoint* endpoint, Hccl::DevUbConnection* connection, const TempConnFactory& tempConnFactory,
    JettyContext::Ctx& outCtx)
{
    if (endpoint == nullptr || connection == nullptr) {
        return HCCL_E_PARA;
    }

    // 共享 jetty 下每个 channel 单 conn，PI/CI 每段大小 = connNum(1) * sizeof(void*)。
    // 同 endpoint 下多 channel 共用这块 PI/CI device 内存，避免各 channel 各自分配指向同一 SQ
    // 导致生产者索引无法协调前进、WQE 互相覆盖、doorbell 不前进、notify 超时。
    constexpr uint64_t sharedQueueIndexMemSize = sizeof(void*);
    auto provideCtx = [&tempConnFactory, sharedQueueIndexMemSize](
                          JettyContext::Ctx& ctx, JettyContext::TpReleaseCb& tpReleaseCb) -> HcclResult {
        return ProvideSharedJettyCtx(tempConnFactory, sharedQueueIndexMemSize, ctx, tpReleaseCb);
    };

    JettyContext::Ctx ctx{};
    JettyContext* jettyCtx = dynamic_cast<JettyContext*>(endpoint->GetCommQueueContext());
    CHK_PTR_NULL(jettyCtx);
    HcclResult ret = jettyCtx->Acquire(provideCtx, ctx);
    CHK_PRT_RET(
        ret != HCCL_SUCCESS,
        HCCL_ERROR("[SharedJettyChannelHelper::%s] Acquire shared jetty failed, ret[%d].", __func__, ret), ret);

    // 命中复用或首次创建完成：通过适配层填充 jetty 字段到主 connection
    // releaseCb: connection 销毁时通知 Endpoint 减引用计数
    auto releaseCb = [](void* tag) {
        Endpoint* ep = static_cast<Endpoint*>(tag);
        if (ep != nullptr) {
            JettyContext* jc = dynamic_cast<JettyContext*>(ep->GetCommQueueContext());
            if (jc != nullptr) {
                (void)jc->Release();
            }
        }
    };
    HcclResult injectRet = SetSharedJettyFieldsToConn(connection, ctx, endpoint, std::move(releaseCb));
    if (injectRet != HCCL_SUCCESS) {
        HCCL_ERROR(
            "[SharedJettyChannelHelper::%s] SetSharedJettyFields failed, ret[%d], rollback refCount.", __func__,
            injectRet);
        (void)jettyCtx->Release();
        return injectRet;
    }
    outCtx = ctx;
    HCCL_INFO(
        "[SharedJettyChannelHelper::%s] shared jetty acquired and fields set, handle[0x%llx], sqPi[%p] sqCi[%p] "
        "cqPi[%p] cqCi[%p].",
        __func__, static_cast<unsigned long long>(ctx.handle), ctx.sqPiPtr, ctx.sqCiPtr, ctx.cqPiPtr, ctx.cqCiPtr);
    return HCCL_SUCCESS;
}

} // namespace hcomm
