/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "cpu_urma_endpoint.h"
#include "log.h"
#include "ub_reged_mem_mgr.h"
#include "endpoint_remote_reged_mem_mgr.h"
#include "proc_reged_mem_mgr_cache.h"
#include "base_comm_node_accessors.h"
#include "adapter_rts_common.h"
#include "common/dev_type_utils_pub.h"
#include "server_socket_mgr.h"
#include "rdma_handle_manager.h"
#include "hccp_peer_manager.h"
#include "mgr/endpoint_ctx_mgr.h"
#include "common/orion_adpt_utils_pub.h"
#include "common/comm_address_utils_pub.h"
#include "common/comm_address.h"

namespace hcomm {
CpuUrmaEndpoint::CpuUrmaEndpoint(const EndpointDesc& endpointDesc) : Endpoint(endpointDesc) {}

CpuUrmaEndpoint::~CpuUrmaEndpoint() noexcept
{
    (void)ReleaseCache();
    (void)ReleaseEndpointCtx();
}

bool CpuUrmaEndpoint::IsCtxHandleValid() const
{
    if (ctxHandle_ == nullptr) {
        return false;
    }
    return Hccl::RdmaHandleManager::GetInstance().IsHandleValid(static_cast<Hccl::RdmaHandle>(ctxHandle_));
}

CommQueueContext* CpuUrmaEndpoint::GetCommQueueContext()
{
    std::call_once(jettyContextOnce_, [this] {
        jettyContext_ = std::make_unique<JettyContext>();
    });
    return jettyContext_.get();
}

HcclResult CpuUrmaEndpoint::ReleaseEndpointCtx()
{
    if (endpointCtx_ == nullptr) {
        HCCL_WARNING("[CpuUrmaEndpoint][%s] endpointCtx_ is null, nothing to release", __func__);
        return HCCL_E_PTR;
    }
    // 先放掉自身引用，当use_count 只剩 map 持有的 1 份时再触发 EndpointCtxMgr 移除
    EndpointCtxKey key = endpointCtx_->key;
    endpointCtx_.reset();
    GetEndpointCtxMgr(key.devPhyId).Release(key);
    return HCCL_SUCCESS;
}

HcclResult CpuUrmaEndpoint::AttachCache(
    const MemMgrCacheKey& key, const std::function<std::shared_ptr<LocalRegedMemMgr>()>& creator)
{
    cacheKey_ = key;
    cacheAlias_ = GetProcRegedMemMgrCacheHolder();
    // 进程级 mgr 只承担硬件注册与 alias 去重（跨 endpoint 复用）；本实例归属记录见 RecordLocalMemHandle
    localMemMgr_ = cacheAlias_->GetOrCreate(cacheKey_, creator);
    if (localMemMgr_ == nullptr) {
        HCCL_ERROR("[CpuUrmaEndpoint][%s] localMemMgr_ is null", __func__);
        CHK_RET(ReleaseCache());
        return HCCL_E_INTERNAL;
    }
    remoteMemMgr_ = std::make_shared<EndpointRemoteRegedMemMgr>(ctxHandle_, ParseUbMemDesc, CreateUbRemoteBuffer);
    return HCCL_SUCCESS;
}

HcclResult CpuUrmaEndpoint::RecordLocalMemHandle(void* memHandle)
{
    return RecordLocalMemHandleImpl<UbRegedMemMgr, Hccl::LocalUbRmaBuffer>(
        memHandle, localMemMgr_, localMemMtx_, localMemRecords_);
}

HcclResult CpuUrmaEndpoint::RemoveLocalMemHandle(void* memHandle)
{
    return RemoveLocalMemHandleImpl<Hccl::LocalUbRmaBuffer>(memHandle, localMemMtx_, localMemRecords_);
}

HcclResult CpuUrmaEndpoint::GetAllLocalMemHandles(void** memHandles, uint32_t* memHandleNum)
{
    return GetAllLocalMemHandlesImpl<Hccl::LocalUbRmaBuffer>(localMemMtx_, localMemRecords_, memHandles, memHandleNum);
}

HcclResult CpuUrmaEndpoint::ReleaseCache()
{
    if (cacheAlias_ == nullptr) {
        HCCL_WARNING("[CpuUrmaEndpoint][%s] cacheAlias_ is null, nothing to release", __func__);
        return HCCL_E_PTR;
    }
    cacheAlias_->Release(cacheKey_);
    cacheAlias_.reset();
    return HCCL_SUCCESS;
}

HcclResult CpuUrmaEndpoint::Init(const HcommEndpointConfigData* cfg)
{
    HCCL_INFO("[%s] localEndpoint protocol[%d]", __func__, endpointDesc_.protocol);

    CHK_RET(CheckDevTypeSupport(
        {DevType::DEV_TYPE_950, DevType::DEV_TYPE_960}, endpointDesc_.protocol, endpointDesc_.loc.locType));

    CommAddress addrKey{};
    CHK_RET(CommAddrToCommAddress(endpointDesc_.commAddr, addrKey));
    u32 devPhyId;
    s32 deviceLogicId;
    HcclResult ret = hrtGetDevice(&deviceLogicId);
    if (ret != HCCL_SUCCESS) {
        HCCL_ERROR("call hrtGetDevice failed, deviceLogicId[%d]", deviceLogicId);
        return ret;
    }
    Hccl::HccpPeerManager::GetInstance().Init(deviceLogicId);
    ret = hrtGetDevicePhyIdByIndex(static_cast<uint32_t>(deviceLogicId), devPhyId);
    if (ret != HCCL_SUCCESS) {
        HCCL_ERROR("call hrtGetDevicePhyIdByIndex failed, deviceLogicId[%d], devPhyId[%u]", deviceLogicId, devPhyId);
        return ret;
    }
    EndpointCtxKey ctxKey{devPhyId, COMM_PROTOCOL_UB_CTP, endpointDesc_.loc.locType, addrKey};
    CHK_RET(GetEndpointCtxMgr(ctxKey.devPhyId).Acquire(ctxKey, false, endpointCtx_));
    CHK_PTR_NULL(endpointCtx_);
    ctxHandle_ = endpointCtx_->ctxHandle;
    HCCL_INFO(
        "CpuUrmaEndpoint::%s success, devPhyId[%u], addrKey[%s], ctxHandle[%p]", __func__, devPhyId,
        addrKey.Describe().c_str(), ctxHandle_);

    MemMgrCacheKey key{devPhyId, COMM_PROTOCOL_UB_CTP, addrKey, LocTypeToPortType(endpointDesc_.loc.locType)};
    auto createMgr = [this]() {
        return std::make_shared<UbRegedMemMgr>(ctxHandle_);
    };
    ret = AttachCache(key, createMgr);
    if (ret != HCCL_SUCCESS) {
        HCCL_ERROR("[CpuUrmaEndpoint][%s] AttachCache failed, ret[%d]", __func__, ret);
        CHK_RET(ReleaseEndpointCtx());
        return ret;
    }

    // ServerSocketContext：优先使用配置的控制面地址，否则沿用数据面地址
    CommAddr serverSocketAddr = endpointDesc_.commAddr;
    Hccl::ConnectProtoType protoType = Hccl::ConnectProtoType::UB;
    if (cfg != nullptr && cfg->ctrlPlaneAddr.type != COMM_ADDR_TYPE_RESERVED) {
        serverSocketAddr = cfg->ctrlPlaneAddr;
        protoType = Hccl::ConnectProtoType::TCP;
    }
    serverSocketContext_.emplace(protoType, serverSocketAddr);
    return HCCL_SUCCESS;
}

} // namespace hcomm
