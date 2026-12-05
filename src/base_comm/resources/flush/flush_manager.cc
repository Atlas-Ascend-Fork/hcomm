/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "flush_manager.h"
#include "cpu_thread/cpu_abort_flag.h"
#include "env_config/env_config_v2.h"
#include "orion_adapter_hccp.h"
#include <limits>

namespace Hccl {
FlushManager::FlushManager() {}

FlushManager& FlushManager::GetInstance()
{
    static FlushManager flushManager;
    return flushManager;
}

FlushManager::~FlushManager() { DestroyAll(); }

HcclResult FlushManager::initFlushHandle(IpAddress ip, u32 devPhyId)
{
    HCCL_INFO("[initFlushHandle]FlushHandle init start.");
    // 仅首次注册时探测网口状态：已命中场景零开销返回，避免重复 RaRdevInit/DeInit 开销。
    {
        // flushHandleMap_ 的结构性访问统一由 mutex_ 保护，与 Flush()/DestroyAll() 互斥
        std::lock_guard<std::mutex> lock(mutex_);
        if (flushHandleMap_.find(ip) != flushHandleMap_.end()) {
            HCCL_INFO("[initFlushHandle]FlushHandle already exists");
            return HCCL_SUCCESS;
        }
    }

    // 网口 down（HCCP_ELINKDOWN）时无需建立 Flush 资源，
    // 打印 WARNING 并返回成功，避免网口故障阻断上层通信域初始化。
    RaInterface raInterface{devPhyId, ip};
    RdmaHandle probeRdmaHandle = nullptr;
    const s32 probeRet = HrtRaRdmaInit(HrtNetworkMode::PEER, raInterface, probeRdmaHandle);
    if (probeRet == HCCP_ELINKDOWN) {
        HCCL_WARNING(
            "[initFlushHandle]Network port is down, skip flush handle init, ip[%s], devPhyId[%u].",
            ip.GetIpStr().c_str(), devPhyId);
        return HCCL_SUCCESS;
    }
    if (probeRdmaHandle != nullptr) {
        // 仅用于探测网口可用性，探测完成后立即释放，避免句柄泄漏
        HrtRaRdmaDeInit(probeRdmaHandle, HrtNetworkMode::PEER);
    }
    if (probeRet != 0) {
        HCCL_WARNING(
            "[initFlushHandle]Probe network port state unsuccessfully, ip[%s], devPhyId[%u], ret[%d].",
            ip.GetIpStr().c_str(), devPhyId, probeRet);
    }

    // 建 QP/MR 耗时，放锁外，不把通信域初始化串进 Flush 关键路径
    auto flushHandlePtr = std::make_shared<FlushHandle>();
    HcclResult ret = flushHandlePtr->Init(ip, devPhyId);
    if (ret != HCCL_SUCCESS) {
        HCCL_ERROR("[initFlushHandle]FlushHandle init unsuccessfully, ip[%s], ret[%d].", ip.GetIpStr().c_str(), ret);
        return ret;
    }

    std::lock_guard<std::mutex> lock(mutex_);
    // 二次确认：期间可能已被并发调用插入，命中即丢弃本次实例（自有 QP/MR 由析构回收，不泄漏）
    if (flushHandleMap_.find(ip) != flushHandleMap_.end()) {
        HCCL_INFO("[initFlushHandle]FlushHandle inserted by concurrent call, drop this one");
        return HCCL_SUCCESS;
    }

    flushHandleMap_.insert({ip, flushHandlePtr});
    HCCL_INFO("[initFlushHandle]FlushHandle init success.");
    return HCCL_SUCCESS;
}

HcclResult FlushManager::DestroyAll()
{
    // 与 initFlushHandle/Flush 共用同一把锁，避免与并发插入竞争 map
    std::lock_guard<std::mutex> lock(mutex_);
    if (flushHandleMap_.empty()) {
        HCCL_DEBUG("flushHandleMap_ is empty");
        return HCCL_SUCCESS;
    }
    for (auto item : flushHandleMap_) {
        auto flushHandlePtr = item.second;
        HcclResult ret = flushHandlePtr->Destroy();
        if (ret != HCCL_SUCCESS) {
            HCCL_ERROR("[DestroyAll]Failed to destroy flush resources. Error: %d", ret);
            return ret;
        }
    }
    flushHandleMap_.clear();
    HCCL_INFO("[DestroyAll]FlushHandle destroy success.");
    return HCCL_SUCCESS;
}

HcclResult FlushManager::Flush()
{
    std::lock_guard<std::mutex> lock(mutex_);
    HCCL_INFO("[Flush] Start: Entering Flush function.");
    if (flushHandleMap_.empty()) {
        HCCL_INFO("[Flush] No FLUSH is needed to be executed.");
        return HCCL_SUCCESS;
    }

    for (auto item : flushHandleMap_) {
        auto flushHandlePtr = item.second;

        ibv_qp* loopbackqp0 = static_cast<ibv_qp*>(flushHandlePtr->loopBackQpParam.ibvQp0);
        CHK_PTR_NULL(loopbackqp0);
        ibv_cq* cq = loopbackqp0->send_cq;
        CHK_PTR_NULL(cq);
        HCCL_DEBUG("[Flush] Successfully retrieved QP and CQ handles: qp=%p, cq=%p", loopbackqp0, cq);

        // 接口数据设置
        ibv_send_wr swr{};
        ibv_sge sg_list{};
        swr.sg_list = &sg_list;
        HcclResult paramsRet = FlushParamPrepare(flushHandlePtr, &swr);
        if (paramsRet != HCCL_SUCCESS) {
            HCCL_INFO("[Flush] Set work request unsuccessfully.");
            return paramsRet;
        }
        if (nextWrId_ == std::numeric_limits<uint64_t>::max()) {
            HCCL_ERROR("[Flush] Work request ID exhausted.");
            return HCCL_E_INTERNAL;
        }
        swr.wr_id = nextWrId_++;
        HCCL_DEBUG("[FlushParamPrepare] Posting RDMA_READ operation... ");

        // 执行读和轮训操作
        // timeout 减 5 秒，防止上层误报超时导致 DPU 错误报不上来
        uint32_t execTimeout = Hccl::EnvConfig::GetInstance().GetRtsConfig().GetExecTimeOut();
        uint32_t actualTimeout = (execTimeout > 5) ? (execTimeout - 5) : execTimeout;
        HcclResult loopQpRet = ExecuteRdmaRead(loopbackqp0, cq, swr, actualTimeout);
        if (loopQpRet != HCCL_SUCCESS) {
            HCCL_INFO("[Flush] RDMA_READ operation is unsuccessful.");
            return loopQpRet;
        }
    }
    HCCL_INFO("[Flush] Successfully completed: RDMA_READ operation finished.");
    return HCCL_SUCCESS;
}

HcclResult FlushManager::FlushParamPrepare(std::shared_ptr<FlushHandle> flushHandlePtr, ibv_send_wr* swr) const
{
    CHK_PTR_NULL(swr);
    CHK_PTR_NULL(swr->sg_list);
    swr->sg_list->addr = reinterpret_cast<uint64_t>(flushHandlePtr->loopBackQpMrLocalInfo.addr);
    swr->sg_list->length = flushHandlePtr->loopBackQpMrLocalInfo.size;
    swr->sg_list->lkey = flushHandlePtr->loopBackQpMrLocalInfo.lkey;
    swr->next = nullptr;
    swr->num_sge = 1;
    swr->opcode = (flushHandlePtr->GetFlushOpcodeSupport()) ? ROCE_WR_FLUSH : IBV_WR_RDMA_READ;
    swr->send_flags = IBV_SEND_SIGNALED;
    swr->wr.rdma.remote_addr = reinterpret_cast<uint64_t>(flushHandlePtr->loopBackQpMrRemoteInfo.addr);
    swr->wr.rdma.rkey = flushHandlePtr->loopBackQpMrRemoteInfo.rkey;
    return HCCL_SUCCESS;
}

HcclResult FlushManager::ExecuteRdmaRead(ibv_qp* loopbackqp0, ibv_cq* cq, ibv_send_wr& swr, int timeoutSec) const
{
    ibv_send_wr* send_wr = nullptr;
    int ret = FlushPostSend(loopbackqp0, &swr, &send_wr);
    if (ret != 0) {
        HCCL_ERROR("[%s] ibv_post_send failed: %s", __func__, strerror(errno));
        return HCCL_E_NETWORK;
    }

    HCCL_DEBUG("[%s] RDMA_READ posted successfully. Starting polling for completion...", __func__);
    ibv_wc wc{};
    struct timespec start;
    struct timespec current;
    clock_gettime(CLOCK_MONOTONIC, &start);
    while (true) {
        // 计算已流逝时间（秒）
        clock_gettime(CLOCK_MONOTONIC, &current);
        int elapsedSec = (current.tv_sec - start.tv_sec) + (current.tv_nsec - start.tv_nsec) / 1000000000;

        // 超时判断
        if (elapsedSec >= timeoutSec) {
            HCCL_ERROR(
                "[%s] Failed: Wait for completion queue timeout (elapsed=%d s, max=%d s)", __func__, elapsedSec,
                timeoutSec);
            return HCCL_E_TIMEOUT;
        }

        if (hccl::IsCpuAbortFlagSet()) {
            HCCL_RUN_INFO(
                "[%s] recv abort request during flush, wr_id[%llu], qp_num[%u]", __func__, wc.wr_id,
                loopbackqp0->qp_num);
            return HCCL_E_SUSPENDING;
        }

        // 轮询 CQ
        int numCqes = FlushPollCq(cq, 1, &wc);
        if (numCqes < 0) {
            HCCL_ERROR("[%s] ibv_poll_cq returned error: %s", __func__, strerror(errno));
            return HCCL_E_NETWORK;
        }
        // 成功收到完成事件
        if (numCqes > 0) {
            if (wc.status == IBV_WC_SUCCESS) {
                if (wc.wr_id != swr.wr_id) {
                    continue;
                }
                HCCL_DEBUG(
                    "[%s] RDMA_READ completed successfully. wr_id=%llu, status=%d", __func__, wc.wr_id, wc.status);
                return HCCL_SUCCESS;
            } else {
                HCCL_ERROR("[%s] RDMA_READ operation failed: status=%d, wr_id=%llu", __func__, wc.status, wc.wr_id);
                return HCCL_E_NETWORK;
            }
        }
    }
}

} // namespace Hccl
