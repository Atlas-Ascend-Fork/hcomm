/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef HCOMM_ENDPOINT_CTX_MGR_H
#define HCOMM_ENDPOINT_CTX_MGR_H

#include <memory>
#include <mutex>
#include <unordered_map>
#include "port.h"
#include "hcomm_res_defs.h"
#include "comm_address.h"
#include "rdma_handle_manager.h"

namespace hcomm {

/**
 * @note 职责：EndpointCtx 去重 key
 */
struct EndpointCtxKey {
    u32 devPhyId{0};
    CommProtocol protocol{COMM_PROTOCOL_RESERVED};
    EndpointLocType locType{ENDPOINT_LOC_TYPE_RESERVED};
    CommAddress addr{};
    bool operator==(const EndpointCtxKey& o) const
    {
        return devPhyId == o.devPhyId && protocol == o.protocol && locType == o.locType && addr == o.addr;
    }
};

struct EndpointCtxKeyHash {
    size_t operator()(const EndpointCtxKey& k) const
    {
        return Hccl::HashCombine({
            std::hash<u32>{}(k.devPhyId),
            std::hash<int>{}(static_cast<int>(k.protocol)),
            std::hash<int>{}(static_cast<int>(k.locType)),
            CommAddressHash{}(k.addr),
        });
    }
};

/**
 * @note 职责：保存 ctxHandle（RdmaHandle），以 EndpointCtxKey 为去重 key。
 *       无 refCount（由 shared_ptr 自动管理）。多个 endpoint 实例可共享同一 EndpointCtx。
 */
struct EndpointCtx {
    void* ctxHandle{nullptr};
    EndpointCtxKey key;
};

/**
 * @note 职责：EndpointCtx 去重缓存（key→ctxHandle_），BaseCommResPerDev 值成员（per-device，
 *       同 devPhyId 的 ctx 天然隔离）；句柄表由同目录 EndpointHandleMgr 管理，两者各持一把锁。
 *       进程销毁兜底：BaseCommMgr::DeInit() 逐设备调 DeInit()，遍历 endpointCtxMap_ 强制释放残留。
 */
class EndpointCtxMgr {
public:
    EndpointCtxMgr() = default;
    ~EndpointCtxMgr() = default; // 兜底由资源树 DeInit 链承担

    EndpointCtxMgr(const EndpointCtxMgr&) = delete;
    EndpointCtxMgr& operator=(const EndpointCtxMgr&) = delete;

    // 获取EndpointCtx，内部去重
    HcclResult Acquire(const EndpointCtxKey& key, bool isUboeIp, std::shared_ptr<EndpointCtx>& endpointCtx);

    // 调用方须先释放（reset）自身持有的 EndpointCtx 引用再调用——use_count 判定依赖此前提；
    // 仅剩 map 引用时移除条目，条目析构在锁外执行
    void Release(const EndpointCtxKey& key);

    // 进程销毁兜底：遍历 endpointCtxMap_ 强制释放残留
    void DeInit();

private:
    // 缓存命中校验，调用方须持有 mtx_
    bool FindValidCachedLocked(
        Hccl::RdmaHandleManager& rdmaHandleMgr, const EndpointCtxKey& key, std::shared_ptr<EndpointCtx>& endpointCtx);
    // 按 locType 分发底层句柄查询，调用方须持有 mtx_
    HcclResult
    AcquireHandleLocked(Hccl::RdmaHandleManager& rdmaHandleMgr, const EndpointCtxKey& key, void*& ctxHandle) const;

    std::mutex mtx_; // 仅护 endpointCtxMap_；与 EndpointHandleMgr::mtx_ 无嵌套（锁外析构纪律保证无反向持锁）
    std::unordered_map<EndpointCtxKey, std::shared_ptr<EndpointCtx>, EndpointCtxKeyHash> endpointCtxMap_;
};

} // namespace hcomm

#endif // HCOMM_ENDPOINT_CTX_MGR_H
