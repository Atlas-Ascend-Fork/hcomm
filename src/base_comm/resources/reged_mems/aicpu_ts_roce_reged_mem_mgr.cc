/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "common/cast_utils_pub.h"
#include "aicpu_ts_roce_reged_mem_mgr.h"
#include <algorithm>
#include <mutex>
#include <unordered_map>
#include "securec.h"
#include "adapter_hccp.h"
#include "hccl_network.h"
#include "log.h"
#include "rma_buffer.h"

namespace hcomm {
using LocalRdmaRmaBufferMgr = hccl::NetDevContext::LocalRdmaRmaBufferMgr;
namespace {
    // 进程级注册表常驻、不随静态析构销毁：退出期仍存活的 mgr 析构会加锁，静态对象先销毁即 UB。
    // R1 例外：资源树暂无「共享引用树」节点可挂，按 phyId 的跨实例互斥必须进程级唯一；
    // 采用不析构堆单例 + 窄访问器（仅本文件可见），例外登记待评审确认。
    std::mutex& PhyLocalRdmaBundleMapMu()
    {
        static std::mutex* mutex = new std::mutex();
        return *mutex;
    }

    std::unordered_map<s32, std::shared_ptr<AicpuTsRoceSharedTreeCtx>>& PhyIdToLocalBufferMgrCtxMap()
    {
        static std::unordered_map<s32, std::shared_ptr<AicpuTsRoceSharedTreeCtx>>* map
            = new std::unordered_map<s32, std::shared_ptr<AicpuTsRoceSharedTreeCtx>>();
        return *map;
    }

    std::shared_ptr<AicpuTsRoceSharedTreeCtx> GetOrCreateLocalBufferMgr(s32 devicePhyId)
    {
        std::lock_guard<std::mutex> mapLock(PhyLocalRdmaBundleMapMu());
        std::shared_ptr<AicpuTsRoceSharedTreeCtx>& slot = PhyIdToLocalBufferMgrCtxMap()[devicePhyId];
        if (slot == nullptr) {
            std::shared_ptr<LocalRdmaRmaBufferMgr> mgr;
            EXCEPTION_CATCH((mgr = std::make_shared<LocalRdmaRmaBufferMgr>()), return nullptr);
            slot = std::make_shared<AicpuTsRoceSharedTreeCtx>();
            slot->mu = std::make_shared<std::mutex>();
            slot->mgr = std::move(mgr);
        }
        return slot;
    }

    void RegisterMgrToCtx(const std::shared_ptr<AicpuTsRoceSharedTreeCtx>& ctx, AicpuTsRoceRegedMemMgr* mgr)
    {
        std::lock_guard<std::mutex> mapLock(PhyLocalRdmaBundleMapMu());
        ctx->mgrs.push_back(mgr);
    }

    void UnregisterMgrFromCtx(const std::shared_ptr<AicpuTsRoceSharedTreeCtx>& ctx, AicpuTsRoceRegedMemMgr* mgr)
    {
        // 调用方须已持 ctx->mu（与注销/回收路径同锁序），本函数只取注册表锁
        std::lock_guard<std::mutex> mapLock(PhyLocalRdmaBundleMapMu());
        auto& peers = ctx->mgrs;
        peers.erase(std::remove(peers.begin(), peers.end(), mgr), peers.end());
    }

    std::vector<AicpuTsRoceRegedMemMgr*> SnapshotCtxMgrs(const std::shared_ptr<AicpuTsRoceSharedTreeCtx>& ctx)
    {
        // 调用方须已持 ctx->mu，保证快照期间实例列表内实例存活
        std::lock_guard<std::mutex> mapLock(PhyLocalRdmaBundleMapMu());
        return ctx->mgrs;
    }
} // namespace

AicpuTsRoceRegedMemMgr::AicpuTsRoceRegedMemMgr(HcclNetDev netDev, RdmaHandle rdmaHandle)
    : netDev_(netDev),
      rdmaHandle_(rdmaHandle)
{
    if (netDev_ != nullptr) {
        auto* netDevCtx = static_cast<hccl::NetDevContext*>(netDev_);
        const s32 phyId = netDevCtx->GetPhyId();
        ctx_ = GetOrCreateLocalBufferMgr(phyId);
        HCCL_INFO(
            "[AicpuTsRoceRegedMemMgr] ctor netDev[%p] phyId[%d] process-local localRdmaRmaBufferMgr[%p] (not "
            "NetDev "
            "embed)",
            static_cast<void*>(netDev_), static_cast<int>(phyId),
            static_cast<void*>(ctx_ == nullptr ? nullptr : ctx_->mgr.get()));
        if (ctx_ != nullptr) {
            localRdmaRmaBufferMgr_ = ctx_->mgr;
            // 注册表发布必须是 ctor 最后一步：此前抛异常未发布无残留，其后无语句无悬垂窗口
            RegisterMgrToCtx(ctx_, this);
        }
    } else {
        HCCL_INFO("[AicpuTsRoceRegedMemMgr] ctor netDev is null, local mgr unset");
    }
}

AicpuTsRoceRegedMemMgr::~AicpuTsRoceRegedMemMgr()
{
    if (ctx_ == nullptr) {
        return;
    }
    // 先持 phy 级锁再摘除实例列表：与注销/回收路径同锁序，防止跨实例遍历期间 UAF
    std::lock_guard<std::mutex> phyLocalLock(*ctx_->mu);
    UnregisterMgrFromCtx(ctx_, this);
}

void AicpuTsRoceRegedMemMgr::TrackRegisteredBuffer(const std::shared_ptr<hccl::LocalRdmaRmaBuffer>& localBuffer)
{
    void* const handlePtr = static_cast<void*>(localBuffer.get());
    const bool alreadyListed
        = std::any_of(allRegisteredBuffers_.begin(), allRegisteredBuffers_.end(), [handlePtr](const auto& entry) {
              return static_cast<void*>(entry.first.get()) == handlePtr;
          });
    if (alreadyListed) {
        return;
    }
    allRegisteredBuffers_.emplace_back(localBuffer, false);
    HcclBuf rec{};
    rec.addr = localBuffer->GetAddr();
    rec.len = localBuffer->GetSize();
    auto* rma = dynamic_cast<hccl::RmaBuffer*>(localBuffer.get());
    if (rma == nullptr) {
        HCCL_ERROR("[AicpuTsRoceRegedMemMgr][TrackRegisteredBuffer] rma is nullptr");
        return;
    }
    rec.handle = static_cast<void*>(rma);
    hcclBufRecords_.push_back(rec);
}

HcclResult AicpuTsRoceRegedMemMgr::RegisterMemory(const HcommMem* mem, const char* memTag, void** memHandle)
{
    (void)memTag;
    HCCL_INFO("[%s] Begin", __FUNCTION__);
    CHK_PTR_NULL(mem);
    CHK_PTR_NULL(memHandle);
    CHK_PTR_NULL(netDev_);
    CHK_PTR_NULL(localRdmaRmaBufferMgr_);

    auto* netDevCtx = static_cast<hccl::NetDevContext*>(netDev_);
    std::shared_ptr<AicpuTsRoceSharedTreeCtx> ctx = GetOrCreateLocalBufferMgr(netDevCtx->GetPhyId());
    CHK_PTR_NULL(ctx);

    hccl::RmaMemType memType = static_cast<hccl::RmaMemType>(mem->type);
    hccl::BufferKey<uintptr_t, u64> tempKey(ReinterpretAs<uintptr_t>(mem->addr), static_cast<u64>(mem->size));

    // 1) 锁内 Find：命中则按别名提交（别名构造只做字段拷贝，无驱动调用）。
    std::shared_ptr<hccl::LocalRdmaRmaBuffer> localRdmaRmaBuffer;
    {
        std::lock_guard<std::mutex> phyLocalLock(*ctx->mu);
        auto findPair = localRdmaRmaBufferMgr_->Find(tempKey);
        if (findPair.first) {
            EXCEPTION_CATCH(
                (localRdmaRmaBuffer = std::make_shared<hccl::LocalRdmaRmaBuffer>(
                     netDevCtx, mem->addr, static_cast<u64>(mem->size), memType, *findPair.second)),
                return HCCL_E_PTR);
            CHK_RET(AddBuffer(localRdmaRmaBufferMgr_, findPair.second));
            *memHandle = static_cast<void*>(localRdmaRmaBuffer.get());
            TrackRegisteredBuffer(localRdmaRmaBuffer);
            HCCL_INFO("[AicpuTsRoceRegedMemMgr][RegisterMemory] alias created, key {%p, %llu}", mem->addr, mem->size);
            return HCCL_SUCCESS;
        }
    }

    // 2) 未命中：构造与 Init 含 ms 级驱动调用，放到锁外执行，避免阻塞同 phy 其他端点。
    EXCEPTION_CATCH(
        (localRdmaRmaBuffer
         = std::make_shared<hccl::LocalRdmaRmaBuffer>(netDevCtx, mem->addr, static_cast<u64>(mem->size), memType)),
        return HCCL_E_PTR);

    // 3) 锁内复核：Init 期间同区间可能已被其他端点注册
    std::shared_ptr<hccl::LocalRdmaRmaBuffer> peerParent;
    HcclResult initRet = localRdmaRmaBuffer->Init();
    {
        std::lock_guard<std::mutex> phyLocalLock(*ctx->mu);
        auto recheck = localRdmaRmaBufferMgr_->Find(tempKey);
        if (initRet == HCCL_SUCCESS && !recheck.first) {
            CHK_RET(AddBuffer(localRdmaRmaBufferMgr_, localRdmaRmaBuffer));
            *memHandle = static_cast<void*>(localRdmaRmaBuffer.get());
            TrackRegisteredBuffer(localRdmaRmaBuffer);
            HCCL_INFO("[AicpuTsRoceRegedMemMgr][RegisterMemory] success, key {%p, %llu}", mem->addr, mem->size);
            return HCCL_SUCCESS;
        }
        if (!recheck.first) {
            HCCL_ERROR("[AicpuTsRoceRegedMemMgr][RegisterMemory] Init failed, ret[%d]", initRet);
            return initRet;
        }
        peerParent = recheck.second;
        if (initRet != HCCL_SUCCESS) {
            // 并发注册同区间时第二次 Init 可能因「已注册」失败：回落为别名注册，保持原语义
            HCCL_WARNING(
                "[AicpuTsRoceRegedMemMgr][RegisterMemory]init failed[%d] but range registered by peer, fallback to "
                "alias",
                initRet);
        }
    }

    // 4) 同区间已被注册（或 Init 因并发失败）：锁外丢弃自建对象，改按别名注册；peerParent 保活到提交完成。
    //    依据：MR 按 devAddrID 去重且 Acquire/Release 成对（local_rdma_rma_buffer_impl.cc），
    //    DevVA 映射同样成对计数（mem_mapping_manager*.cc），丢弃只减自身引用，不影响 peer。
    HCCL_INFO(
        "[AicpuTsRoceRegedMemMgr][RegisterMemory]range registered during init, register as alias, key {%p, %llu}",
        mem->addr, mem->size);
    localRdmaRmaBuffer = nullptr;
    {
        std::lock_guard<std::mutex> phyLocalLock(*ctx->mu);
        EXCEPTION_CATCH(
            (localRdmaRmaBuffer = std::make_shared<hccl::LocalRdmaRmaBuffer>(
                 netDevCtx, mem->addr, static_cast<u64>(mem->size), memType, *peerParent)),
            return HCCL_E_PTR);
        CHK_RET(AddBuffer(localRdmaRmaBufferMgr_, peerParent));
        *memHandle = static_cast<void*>(localRdmaRmaBuffer.get());
        TrackRegisteredBuffer(localRdmaRmaBuffer);
    }

    HCCL_INFO("[AicpuTsRoceRegedMemMgr][RegisterMemory] success, key {%p, %llu}", mem->addr, mem->size);
    return HCCL_SUCCESS;
}

HcclResult AicpuTsRoceRegedMemMgr::UnregisterMemory(void* memHandle)
{
    HCCL_INFO("[%s] Begin", __FUNCTION__);
    CHK_PTR_NULL(netDev_);
    CHK_PTR_NULL(memHandle);
    CHK_PTR_NULL(localRdmaRmaBufferMgr_);

    auto* netDevCtx = static_cast<hccl::NetDevContext*>(netDev_);
    std::shared_ptr<AicpuTsRoceSharedTreeCtx> ctx = GetOrCreateLocalBufferMgr(netDevCtx->GetPhyId());
    CHK_PTR_NULL(ctx);
    std::lock_guard<std::mutex> phyLocalLock(*ctx->mu);

    auto* buffer = static_cast<hccl::LocalRdmaRmaBuffer*>(memHandle);

    // 先按指针确认记录有效，再解引用 memHandle：
    // 重复注销（含软删除记录）与从未注册的句柄一律 NOT_FOUND，避免 UAF 与二次减引用。
    auto it = FindActiveBufferEntry(memHandle, allRegisteredBuffers_);
    if (it == allRegisteredBuffers_.end()) {
        HCCL_ERROR(
            "[AicpuTsRoceRegedMemMgr][UnregisterMemory] memHandle[%p] not registered or already unregistered",
            memHandle);
        return HCCL_E_NOT_FOUND;
    }

    // IsAlias() 直接区分父子buffer：
    //   - 父buffer (IsAlias()=false): 自己的key在tree中 → Del(ownKey)
    //   - 子buffer (IsAlias()=true):  自己的key不在tree中 → 通过GetKey找父key做Del
    hccl::BufferKey<uintptr_t, u64> ownKey(ReinterpretAs<uintptr_t>(buffer->GetAddr()), buffer->GetSize());
    hccl::LocalRdmaRmaBuffer* refBuffer = buffer;
    std::shared_ptr<hccl::LocalRdmaRmaBuffer> treeParentKeepAlive;
    if (buffer->IsAlias()) {
        auto treeFind = localRdmaRmaBufferMgr_->Find(ownKey);
        if (treeFind.first) {
            // 接住树中 key 自身的引用：若父记录所属实例已析构（dtor 只清记录、不 Del 树），
            // 下面的 Del 会释放最后一个 shared_ptr；保持到本次注销结束，避免 refBuffer 悬垂。
            treeParentKeepAlive = treeFind.second;
        }
        refBuffer = ResolveAliasParent(
            localRdmaRmaBufferMgr_, ownKey, buffer, allRegisteredBuffers_,
            [](auto* b) {
                return b->GetKey();
            },
            [](auto a, auto b) {
                return a == b;
            });
        if (refBuffer == nullptr) {
            HCCL_ERROR("[AicpuTsRoceRegedMemMgr][UnregisterMemory] alias parent not found");
            return HCCL_E_NOT_FOUND;
        }
    }

    hccl::BufferKey<uintptr_t, u64> tempKey(ReinterpretAs<uintptr_t>(refBuffer->GetAddr()), refBuffer->GetSize());
    const bool isAlias = buffer->IsAlias();
    // 记录清理可能析构 buffer，日志字段先取出
    const void* logAddr = buffer->GetAddr();
    const u64 logSize = buffer->GetSize();

    bool delOk = false;
    EXCEPTION_CATCH(delOk = localRdmaRmaBufferMgr_->Del(tempKey), return HCCL_E_NOT_FOUND);
    if (!delOk) {
        HCCL_INFO("[AicpuTsRoceRegedMemMgr][UnregisterMemory] ref count > 0");
    }

    exportDescByBuffer_.erase(buffer);
    CleanupSelfBufferEntry(allRegisteredBuffers_, it, isAlias, localRdmaRmaBufferMgr_->IsInTree(ownKey));
    // 父记录可能在本实例，也可能落在同 phyId 的其他实例。
    // 先回收其他实例并接住命中的 shared_ptr，保证回收期间 refBuffer 有效，再回收本实例。
    if (isAlias && !localRdmaRmaBufferMgr_->IsInTree(tempKey)) {
        (void)ReclaimSoftDeletedParentEntriesOfPeers(refBuffer);
        (void)ReclaimSoftDeletedParentEntry(allRegisteredBuffers_, refBuffer);
    }

    hcclBufRecords_.erase(
        std::remove_if(
            hcclBufRecords_.begin(), hcclBufRecords_.end(),
            [memHandle](const HcclBuf& b) {
                return b.handle == memHandle;
            }),
        hcclBufRecords_.end());

    HCCL_INFO(
        "[AicpuTsRoceRegedMemMgr][UnregisterMemory] success, memHandle[%p] key {%p, %llu}", memHandle, logAddr,
        static_cast<unsigned long long>(logSize));
    return HCCL_SUCCESS;
}

// 与 hccs_reged_mem_mgr.cc 同名函数同构（仅元素类型与 ctx 键不同），改动需两处同步。
std::shared_ptr<hccl::LocalRdmaRmaBuffer>
AicpuTsRoceRegedMemMgr::ReclaimSoftDeletedParentEntriesOfPeers(const hccl::LocalRdmaRmaBuffer* refBuffer) const
{
    std::shared_ptr<hccl::LocalRdmaRmaBuffer> keepAlive;
    if (ctx_ == nullptr) {
        return keepAlive;
    }
    auto peers = SnapshotCtxMgrs(ctx_);
    for (auto* peer : peers) {
        if (peer == nullptr || peer == this) {
            continue; // 本实例记录已由 ReclaimSoftDeletedParentEntry 处理
        }
        auto parentIt = std::find_if(
            peer->allRegisteredBuffers_.begin(), peer->allRegisteredBuffers_.end(),
            [refBuffer](const RegedBufferEntry<hccl::LocalRdmaRmaBuffer>& entry) {
                return entry.second && entry.first.get() == refBuffer;
            });
        if (parentIt != peer->allRegisteredBuffers_.end()) {
            if (keepAlive == nullptr) {
                keepAlive = parentIt->first;
            }
            peer->allRegisteredBuffers_.erase(parentIt);
        }
    }
    return keepAlive;
}

HcclResult AicpuTsRoceRegedMemMgr::MemoryExport(
    const EndpointDesc& endpointDesc, void* memHandle, void** memDesc, uint32_t* memDescLen)
{
    HCCL_INFO("[%s] Begin", __FUNCTION__);
    CHK_PTR_NULL(memHandle);
    CHK_PTR_NULL(memDesc);
    CHK_PTR_NULL(memDescLen);
    CHK_PTR_NULL(netDev_);
    CHK_PTR_NULL(localRdmaRmaBufferMgr_);

    auto* netDevCtx = static_cast<hccl::NetDevContext*>(netDev_);
    std::shared_ptr<AicpuTsRoceSharedTreeCtx> ctx = GetOrCreateLocalBufferMgr(netDevCtx->GetPhyId());
    CHK_PTR_NULL(ctx);
    std::lock_guard<std::mutex> phyLocalLock(*ctx->mu);

    hccl::LocalRdmaRmaBuffer* buf = nullptr;
    CHK_RET(ValidateMemExportHandle(memHandle, allRegisteredBuffers_, buf));
    std::string& ser = buf->Serialize();
    if (ser.empty()) {
        HCCL_ERROR("[AicpuTsRoceRegedMemMgr][MemoryExport] Serialize empty");
        return HCCL_E_INTERNAL;
    }

    std::vector<char>& blob = exportDescByBuffer_[buf];
    blob.clear();
    blob.reserve(ser.size() + sizeof(EndpointDesc));
    blob.insert(blob.end(), ser.begin(), ser.end());

    std::vector<char> ep(sizeof(EndpointDesc));
    if (memcpy_s(ep.data(), sizeof(EndpointDesc), &endpointDesc, sizeof(EndpointDesc)) != EOK) {
        HCCL_ERROR("[AicpuTsRoceRegedMemMgr][MemoryExport] endpointDesc memcpy_s failed");
        return HCCL_E_INTERNAL;
    }
    blob.insert(blob.end(), ep.begin(), ep.end());

    *memDesc = static_cast<void*>(blob.data());
    *memDescLen = static_cast<uint32_t>(blob.size());
    HCCL_INFO(
        "[AicpuTsRoceRegedMemMgr][MemoryExport] success memHandle[%p] memDescLen[%u] rdmaSerLen[%zu]", memHandle,
        *memDescLen, ser.size());
    return HCCL_SUCCESS;
}

HcclResult AicpuTsRoceRegedMemMgr::GetParamsFromMemDesc(
    const void* memDesc, uint32_t descLen, EndpointDesc& endpointDesc, std::string& rdmaBlob) const
{
    CHK_PTR_NULL(memDesc);
    if (descLen < sizeof(EndpointDesc)) {
        HCCL_ERROR("[AicpuTsRoceRegedMemMgr][GetParamsFromMemDesc] descLen[%u] too small", descLen);
        return HCCL_E_PARA;
    }
    if (descLen > MAX_MEM_DESC_LEN) {
        HCCL_ERROR(
            "[AicpuTsRoceRegedMemMgr][GetParamsFromMemDesc] descLen[%u] exceeds limit[%u]", descLen, MAX_MEM_DESC_LEN);
        return HCCL_E_PARA;
    }
    const auto* base = static_cast<const char*>(memDesc);
    if (memcpy_s(&endpointDesc, sizeof(EndpointDesc), base + descLen - sizeof(EndpointDesc), sizeof(EndpointDesc))
        != EOK) {
        HCCL_ERROR("[AicpuTsRoceRegedMemMgr][GetParamsFromMemDesc] endpointDesc copy failed");
        return HCCL_E_INTERNAL;
    }
    rdmaBlob.assign(base, base + descLen - sizeof(EndpointDesc));
    return HCCL_SUCCESS;
}

HcclResult AicpuTsRoceRegedMemMgr::MemoryImport(const void* memDesc, uint32_t descLen, HcommMem* outMem)
{
    HCCL_INFO("[%s] Begin", __FUNCTION__);
    CHK_PTR_NULL(memDesc);
    CHK_PTR_NULL(outMem);

    EndpointDesc endpointDesc{};
    std::string rdmaBlob;
    CHK_RET(GetParamsFromMemDesc(memDesc, descLen, endpointDesc, rdmaBlob));

    std::shared_ptr<hccl::RemoteRdmaRmaBuffer> remoteBuf;
    EXCEPTION_CATCH(remoteBuf = std::make_shared<hccl::RemoteRdmaRmaBuffer>(), return HCCL_E_PTR);
    CHK_RET(remoteBuf->Deserialize(rdmaBlob));

    if (remoteRdmaRmaBufferMgrs_.find(endpointDesc) == remoteRdmaRmaBufferMgrs_.end()) {
        std::unique_ptr<RemoteRdmaRmaBufferMgr> mgr;
        EXCEPTION_CATCH(mgr = std::make_unique<RemoteRdmaRmaBufferMgr>(), return HCCL_E_PTR);
        CHK_SMART_PTR_NULL(mgr);
        remoteRdmaRmaBufferMgrs_[endpointDesc] = std::move(mgr);
        HCCL_INFO(
            "[AicpuTsRoceRegedMemMgr][MemoryImport] created RemoteRdmaRmaBufferMgr for new endpoint, mgrCnt[%zu]",
            remoteRdmaRmaBufferMgrs_.size());
    }

    hccl::BufferKey<uintptr_t, u64> tempKey(ReinterpretAs<uintptr_t>(remoteBuf->GetAddr()), remoteBuf->GetSize());
    auto resultPair = remoteRdmaRmaBufferMgrs_[endpointDesc]->Add(tempKey, remoteBuf);
    if (!resultPair.second) {
        HCCL_ERROR("[AicpuTsRoceRegedMemMgr][MemoryImport] memDesc already imported");
        return HCCL_E_AGAIN;
    }

    outMem->addr = remoteBuf->GetAddr();
    outMem->size = remoteBuf->GetSize();
    outMem->type = COMM_MEM_TYPE_DEVICE;
    HCCL_INFO(
        "[AicpuTsRoceRegedMemMgr][MemoryImport] success descLen[%u] outMem addr[%p] size[%llu], mgrCnt[%zu]", descLen,
        outMem->addr, static_cast<unsigned long long>(outMem->size), remoteRdmaRmaBufferMgrs_.size());
    return HCCL_SUCCESS;
}

HcclResult AicpuTsRoceRegedMemMgr::MemoryUnimport(const void* memDesc, uint32_t descLen)
{
    HCCL_INFO("[%s] Begin", __FUNCTION__);
    CHK_PTR_NULL(memDesc);

    EndpointDesc endpointDesc{};
    std::string rdmaBlob;
    CHK_RET(GetParamsFromMemDesc(memDesc, descLen, endpointDesc, rdmaBlob));

    auto mgrIt = remoteRdmaRmaBufferMgrs_.find(endpointDesc);
    if (mgrIt == remoteRdmaRmaBufferMgrs_.end()) {
        HCCL_ERROR("[AicpuTsRoceRegedMemMgr][MemoryUnimport] remote mgr not found");
        return HCCL_E_NOT_FOUND;
    }

    std::shared_ptr<hccl::RemoteRdmaRmaBuffer> probe;
    EXCEPTION_CATCH(probe = std::make_shared<hccl::RemoteRdmaRmaBuffer>(), return HCCL_E_PTR);
    CHK_RET(probe->Deserialize(rdmaBlob));

    hccl::BufferKey<uintptr_t, u64> tempKey(ReinterpretAs<uintptr_t>(probe->GetAddr()), probe->GetSize());
    bool delOk = false;
    EXCEPTION_CATCH(delOk = mgrIt->second->Del(tempKey), return HCCL_E_NOT_FOUND);
    if (!delOk) {
        HCCL_INFO("[AicpuTsRoceRegedMemMgr][MemoryUnimport] ref count > 0");
        return HCCL_E_AGAIN;
    }
    if (mgrIt->second->size() == 0) {
        remoteRdmaRmaBufferMgrs_.erase(mgrIt);
        HCCL_INFO(
            "[AicpuTsRoceRegedMemMgr][MemoryUnimport] erased empty remote mgr, descLen[%u] remainingMgrCnt[%zu]",
            descLen, remoteRdmaRmaBufferMgrs_.size());
    }
    HCCL_INFO(
        "[AicpuTsRoceRegedMemMgr][MemoryUnimport] success descLen[%u] key {%p, %llu}", descLen, probe->GetAddr(),
        static_cast<unsigned long long>(probe->GetSize()));
    return HCCL_SUCCESS;
}

HcclResult AicpuTsRoceRegedMemMgr::GetAllMemHandles(void** memHandles, uint32_t* memHandleNum)
{
    HCCL_INFO("[%s] Begin", __FUNCTION__);
    CHK_PTR_NULL(memHandles);
    CHK_PTR_NULL(memHandleNum);

    // hcclBufRecords_ 的写入点（TrackRegisteredBuffer/UnregisterMemory）均持 *ctx->mu，
    // 读取 size()/data() 须持同一把锁，避免并发注册/注销时 vector 重分配与读取竞争。
    std::unique_lock<std::mutex> phyLocalLock;
    if (ctx_ != nullptr) {
        phyLocalLock = std::unique_lock<std::mutex>(*ctx_->mu);
    }

    *memHandleNum = static_cast<uint32_t>(hcclBufRecords_.size());
    if (*memHandleNum == 0U) {
        *memHandles = nullptr;
        HCCL_INFO("[AicpuTsRoceRegedMemMgr][GetAllMemHandles] no records, memHandleNum[0]");
        return HCCL_SUCCESS;
    }
    *memHandles = static_cast<void*>(hcclBufRecords_.data());
    HCCL_INFO(
        "[AicpuTsRoceRegedMemMgr][GetAllMemHandles] memHandleNum[%u] hcclBufRecords[%p]", *memHandleNum,
        static_cast<void*>(hcclBufRecords_.data()));
    return HCCL_SUCCESS;
}

HcclResult AicpuTsRoceRegedMemMgr::GatherLocalMemDetails(std::vector<RoceMemDetails>& localOut) const
{
    // 跨实例回收会擦除其他实例的记录，本函数遍历时须持同一把 phy 级锁
    std::unique_lock<std::mutex> phyLocalLock;
    if (ctx_ != nullptr) {
        phyLocalLock = std::unique_lock<std::mutex>(*ctx_->mu);
    }
    localOut.reserve(allRegisteredBuffers_.size());
    for (const auto& entry : allRegisteredBuffers_) {
        if (entry.second) {
            continue;
        }
        const auto& buf = entry.first;
        if (buf == nullptr) {
            continue;
        }
        auto* rma = static_cast<hccl::RmaBuffer*>(buf.get());
        CHK_PTR_NULL(rma->GetDevAddr());
        RoceMemDetails r{};
        r.addr = static_cast<u64>(ReinterpretAs<uintptr_t>(rma->GetAddr()));
        r.devAddr = static_cast<u64>(ReinterpretAs<uintptr_t>(rma->GetDevAddr()));
        r.size = buf->GetSize();
        r.key = buf->GetKey();
        localOut.push_back(r);
        HCCL_INFO(
            "[AicpuTsRoceRegedMemMgr][GetAllMemDetails][local][%zu] addr[0x%llx] devAddr[0x%llx] size[%llu] "
            "key[%u]",
            localOut.size() - 1U, static_cast<unsigned long long>(r.addr), static_cast<unsigned long long>(r.devAddr),
            static_cast<unsigned long long>(r.size), r.key);
    }
    return HCCL_SUCCESS;
}

HcclResult AicpuTsRoceRegedMemMgr::AppendLocalNotifyMemDetails(std::vector<RoceMemDetails>& localOut) const
{
    CHK_PTR_NULL(rdmaHandle_);
    CHK_PTR_NULL(netDev_);
    auto* netCtx = static_cast<hccl::NetDevContext*>(netDev_);
    struct MrInfoT mrInfo {};
    CHK_RET(HrtRaGetNotifyMrInfo(static_cast<u32>(netCtx->GetPhyId()), rdmaHandle_, &mrInfo));
    CHK_PTR_NULL(mrInfo.addr);
    RoceMemDetails notifyMd{};
    notifyMd.addr = static_cast<u64>(ReinterpretAs<uintptr_t>(mrInfo.addr));
    notifyMd.devAddr = notifyMd.addr;
    notifyMd.size = static_cast<u64>(mrInfo.size);
    notifyMd.key = mrInfo.lkey;
    localOut.push_back(notifyMd);
    HCCL_INFO(
        "[AicpuTsRoceRegedMemMgr][GetAllMemDetails][local][notify] addr[0x%llx] devAddr[0x%llx] size[%llu] key[%u]",
        static_cast<unsigned long long>(notifyMd.addr), static_cast<unsigned long long>(notifyMd.devAddr),
        static_cast<unsigned long long>(notifyMd.size), notifyMd.key);
    return HCCL_SUCCESS;
}

void AicpuTsRoceRegedMemMgr::GatherRemoteMemDetails(std::vector<RoceMemDetails>& remoteOut) const
{
    for (const auto& epMgr : remoteRdmaRmaBufferMgrs_) {
        const auto& mgr = epMgr.second;
        if (mgr == nullptr) {
            continue;
        }
        mgr->ForEach(
            [&remoteOut](const hccl::BufferKey<uintptr_t, u64>&, const std::shared_ptr<hccl::RemoteRdmaRmaBuffer>& rb) {
                if (rb == nullptr) {
                    return;
                }
                auto* rma = static_cast<hccl::RmaBuffer*>(rb.get());
                if (rma->GetDevAddr() == nullptr) {
                    return;
                }
                RoceMemDetails r{};
                r.addr = static_cast<u64>(ReinterpretAs<uintptr_t>(rma->GetAddr()));
                r.devAddr = static_cast<u64>(ReinterpretAs<uintptr_t>(rma->GetDevAddr()));
                r.size = rb->GetSize();
                r.key = rb->GetKey();
                remoteOut.push_back(r);
                HCCL_INFO(
                    "[AicpuTsRoceRegedMemMgr][GetAllMemDetails][remote][%zu] addr[0x%llx] devAddr[0x%llx] size[%llu] "
                    "key[%u]",
                    remoteOut.size() - 1U, static_cast<unsigned long long>(r.addr),
                    static_cast<unsigned long long>(r.devAddr), static_cast<unsigned long long>(r.size), r.key);
            });
    }
}

HcclResult AicpuTsRoceRegedMemMgr::GetAllMemDetails(
    std::vector<RoceMemDetails>& localOut, std::vector<RoceMemDetails>& remoteOut) const
{
    localOut.clear();
    remoteOut.clear();
    CHK_RET(GatherLocalMemDetails(localOut));
    CHK_RET(AppendLocalNotifyMemDetails(localOut));
    GatherRemoteMemDetails(remoteOut);
    HCCL_INFO(
        "[AicpuTsRoceRegedMemMgr][GetAllMemDetails] summary localCnt[%zu] remoteCnt[%zu] remoteMgrCnt[%zu]",
        localOut.size(), remoteOut.size(), remoteRdmaRmaBufferMgrs_.size());
    return HCCL_SUCCESS;
}

HcclResult AicpuTsRoceRegedMemMgr::GetAivMemDetails(
    std::vector<RoceMemDetails>& localOut, std::vector<RoceMemDetails>& remoteOut) const
{
    localOut.clear();
    remoteOut.clear();
    CHK_RET(GatherLocalMemDetails(localOut));
    GatherRemoteMemDetails(remoteOut);
    HCCL_INFO(
        "[AicpuTsRoceRegedMemMgr][GetAivMemDetails] summary localCnt[%zu] remoteCnt[%zu]", localOut.size(),
        remoteOut.size());
    return HCCL_SUCCESS;
}

} // namespace hcomm
