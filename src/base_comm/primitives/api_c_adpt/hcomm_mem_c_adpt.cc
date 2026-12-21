/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstring>
#include "hcomm_c_adpt.h"
#include "hcomm_c_adpt_common.h"
#include "base_comm_node_accessors.h"
#include "log.h"
#include "endpoint.h"
#include "param_check_pub.h"
#include "exception_handler.h"
#include "hcomm_res_defs.h"
#include "hcomm_res.h"
#include "hcomm_mem_alloc.h"
#include "hccs_reged_mem_mgr.h"

using namespace hcomm;

namespace {
EndpointHandleMgr& GetEndpointHandleMgrWithInit()
{
    (void)HcommResMgrInit();
    return GetEndpointHandleMgr();
}
} // namespace

HcommResult
HcommMemReg(EndpointHandle endpointHandle, const char* memTag, const CommMem* mem, HcommMemHandle* memHandle)
{
    if (memTag != nullptr && mem != nullptr && memHandle != nullptr) {
        size_t memTagLen = strnlen(memTag, HCOMM_RES_TAG_MAX_LEN + 1);
        CHK_PRT_RET(
            memTagLen > HCOMM_RES_TAG_MAX_LEN,
            HCCL_ERROR("[%s] memTag too long, len[%zu], max[%u].", __func__, memTagLen, HCOMM_RES_TAG_MAX_LEN),
            HCCL_E_PARA);
    }
    auto endpoint = GetEndpointHandleMgrWithInit().Get(endpointHandle);
    CHK_PRT_RET(
        endpoint == nullptr, HCCL_ERROR("[%s] endpoint not found, endpointHandle[%p]", __func__, endpointHandle),
        HCCL_E_NOT_FOUND);
    auto mgr = endpoint->GetLocalRegMemMgr();
    CHK_PTR_NULL(mgr);
    CHK_RET(RefreshEndpointContext(endpoint->GetEndpointDesc()));
    CHK_RET(static_cast<HcclResult>(mgr->RegisterMemory(mem, memTag, static_cast<void**>(memHandle))));
    // 注册成功后记入本 endpoint 归属，供 GetAllLocalMemHandles 按实例枚举；记账失败回滚注册，避免泄漏与串数据
    HcclResult recordRet = endpoint->RecordLocalMemHandle(*memHandle);
    if (recordRet != HCCL_SUCCESS) {
        HCCL_ERROR(
            "[%s] RecordLocalMemHandle failed, ret[%d], rollback register", __func__, static_cast<int>(recordRet));
        (void)mgr->UnregisterMemory(*memHandle);
        return static_cast<HcommResult>(recordRet);
    }
    HcclResult tableRet = endpoint->OnLocalMemRegistered(*memHandle);
    if (tableRet != HCCL_SUCCESS) {
        HCCL_ERROR(
            "[%s] OnLocalMemRegistered failed, ret[%d], rollback register", __func__, static_cast<int>(tableRet));
        (void)endpoint->RemoveLocalMemHandle(*memHandle);
        (void)mgr->UnregisterMemory(*memHandle);
        return static_cast<HcommResult>(tableRet);
    }
    return HCCL_SUCCESS;
}

HcommResult HcommMemUnreg(EndpointHandle endpointHandle, HcommMemHandle memHandle)
{
    // 退出期单例已析构时，endpointMgr 等树成员已失效，跳过后续流程避免访问悬垂对象
    if (hcomm::IsResourceTreeTeardownFinished()) {
        HCCL_INFO(
            "[%s] resource tree teardown finished, skip unreg, endpointHandle[%p] memHandle[%p].", __func__,
            endpointHandle, memHandle);
        return HCCL_SUCCESS;
    }
    auto endpoint = GetEndpointHandleMgrWithInit().Get(endpointHandle);
    CHK_PRT_RET(
        endpoint == nullptr, HCCL_ERROR("[%s] endpoint not found, endpointHandle[%p]", __func__, endpointHandle),
        HCCL_E_NOT_FOUND);
    auto mgr = endpoint->GetLocalRegMemMgr();
    CHK_PTR_NULL(mgr);
    CHK_RET(RefreshEndpointContext(endpoint->GetEndpointDesc()));
    // 先摘本实例归属账：handle 空指针/非本实例注册时在此拒绝（硬件未动），避免跨实例注销导致
    // 两份账本静默发散——摘账只比对指针身份不解引用，前置提取仅作用于摘账命中的在册句柄
    CHK_RET(endpoint->RemoveLocalMemHandle(memHandle));
    uint64_t memAddr = 0;
    uint64_t memSize = 0;
    uint32_t memTokenId = 0;
    uint32_t memTokenValue = 0;
    // 需在UnregisterMemory前提取memAddr/size等信息，否则memHandle失效后返回均为0
    (void)mgr->GetMemRange(memHandle, memAddr, memSize, memTokenId, memTokenValue);
    CHK_RET(static_cast<HcclResult>(mgr->UnregisterMemory(memHandle)));
    // 此处device表下kernel注销内存条目失败时，不再重复下kernel来注销整个device内存表，防止产生其他问题
    HcclResult tableRet = endpoint->OnLocalMemUnregistered(memAddr, memSize);
    if (tableRet != HCCL_SUCCESS) {
        HCCL_ERROR(
            "[%s] OnLocalMemUnregistered failed, ret[%d], residual table entry "
            "addr[0x%llx] size[0x%llx] may be stale",
            __func__, static_cast<int>(tableRet), memAddr, memSize);
        return static_cast<HcommResult>(tableRet);
    }
    return HCCL_SUCCESS;
}

HcommResult
HcommMemExport(EndpointHandle endpointHandle, HcommMemHandle memHandle, void** memDesc, uint32_t* memDescLen)
{
    auto endpoint = GetEndpointHandleMgrWithInit().Get(endpointHandle);
    CHK_PRT_RET(
        endpoint == nullptr, HCCL_ERROR("[%s] endpoint not found, endpointHandle[%p]", __func__, endpointHandle),
        HCCL_E_NOT_FOUND);
    auto mgr = endpoint->GetLocalRegMemMgr();
    CHK_PTR_NULL(mgr);
    CHK_RET(RefreshEndpointContext(endpoint->GetEndpointDesc()));
    return static_cast<HcclResult>(mgr->MemoryExport(endpoint->GetEndpointDesc(), memHandle, memDesc, memDescLen));
}

HcommResult HcommMemImport(EndpointHandle endpointHandle, const void* memDesc, uint32_t descLen, CommMem* outMem)
{
    auto endpoint = GetEndpointHandleMgrWithInit().Get(endpointHandle);
    CHK_PRT_RET(
        endpoint == nullptr, HCCL_ERROR("[%s] endpoint not found, endpointHandle[%p]", __func__, endpointHandle),
        HCCL_E_NOT_FOUND);
    auto remoteMgr = endpoint->GetRemoteRegMemMgr();
    CHK_PTR_NULL(remoteMgr);
    CHK_RET(RefreshEndpointContext(endpoint->GetEndpointDesc()));
    return static_cast<HcclResult>(remoteMgr->MemoryImport(memDesc, descLen, outMem));
}

HcommResult HcommMemUnimport(EndpointHandle endpointHandle, const void* memDesc, uint32_t descLen)
{
    // 退出期单例已析构时，endpointMgr 等树成员已失效，跳过后续流程避免访问悬垂对象
    if (hcomm::IsResourceTreeTeardownFinished()) {
        HCCL_INFO(
            "[%s] resource tree teardown finished, skip unimport, endpointHandle[%p] memDesc[%p] descLen[%u].",
            __func__, endpointHandle, memDesc, descLen);
        return HCCL_SUCCESS;
    }
    auto endpoint = GetEndpointHandleMgrWithInit().Get(endpointHandle);
    CHK_PRT_RET(
        endpoint == nullptr, HCCL_ERROR("[%s] endpoint not found, endpointHandle[%p]", __func__, endpointHandle),
        HCCL_E_NOT_FOUND);
    auto remoteMgr = endpoint->GetRemoteRegMemMgr();
    CHK_PTR_NULL(remoteMgr);
    CHK_RET(RefreshEndpointContext(endpoint->GetEndpointDesc()));
    return static_cast<HcclResult>(remoteMgr->MemoryUnimport(memDesc, descLen));
}

HcommResult HcommMemGrant(EndpointHandle endpointHandle, const HcommMemGrantInfo* remoteGrantInfo)
{
    CHK_PTR_NULL(remoteGrantInfo);
    HCCL_INFO("[%s] START. endpointHandle[0x%llx].", __func__, endpointHandle);

    auto endpoint = GetEndpointHandleMgr().Get(endpointHandle);
    CHK_PRT_RET(
        endpoint == nullptr, HCCL_ERROR("[%s] endpoint not found, endpointHandle[0x%llx]", __func__, endpointHandle),
        HCCL_E_NOT_FOUND);
    auto mgr = endpoint->GetLocalRegMemMgr();
    CHK_PTR_NULL(mgr);
    // MemoryGrant 由 HccsRegedMemMgr 承载；非 HCCS 类 mgr 无此能力，跳过（与下移前基类默认 SUCCESS 行为一致）
    auto* hccsMgr = dynamic_cast<HccsRegedMemMgr*>(mgr);
    if (hccsMgr == nullptr) {
        return HCCL_SUCCESS;
    }
    return hccsMgr->MemoryGrant(remoteGrantInfo);
}

/* 暂未实现 */
HcommResult HcommMemRemap(
    [[maybe_unused]] const EndpointHandle endpointHandle, [[maybe_unused]] const CommMem* memArray,
    [[maybe_unused]] uint64_t arraySize)
{
    return HCCL_E_NOT_SUPPORT;
}

HcommResult HcommMemGetAllMemHandles(EndpointHandle endpointHandle, void** memHandles, uint32_t* memHandleNum)
{
    CHK_PTR_NULL(memHandles);
    CHK_PTR_NULL(memHandleNum);

    auto endpoint = GetEndpointHandleMgr().Get(endpointHandle);
    CHK_PRT_RET(
        endpoint == nullptr, HCCL_ERROR("[%s] endpoint not found, endpointHandle[0x%llx]", __func__, endpointHandle),
        HCCL_E_NOT_FOUND);
    CHK_RET(endpoint->GetAllLocalMemHandles(memHandles, memHandleNum));
    return HCCL_SUCCESS;
}

HcommResult HcommMemAlloc(void** ptr, size_t size) { return hcomm::MemAlloc(ptr, size); }

HcommResult HcommMemFree(void* ptr) { return hcomm::MemFree(ptr); }

HcommResult HcommMemHostMap2Dev(const CommMem* hostMem, CommMem* devMem, HcommMemMapType mapType)
{
    return hcomm::MemHostMap2Dev(hostMem, devMem, mapType);
}

HcommResult HcommMemHostUnmapFromDev(const CommMem* hostMem) { return hcomm::MemHostUnmapFromDev(hostMem); }
