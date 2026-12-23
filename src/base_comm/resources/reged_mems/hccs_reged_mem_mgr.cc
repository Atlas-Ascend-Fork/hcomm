/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "common/cast_utils_pub.h"
#include "log.h"
#include "hccs_reged_mem_mgr.h"
// for hccl_network.h
#include "hccl_network.h"
#include "adapter_rts.h"
#include <algorithm>
#include <mutex>
#include <unordered_map>
#include <vector>

using namespace hccl;
namespace hcomm {
namespace {
    // 以共享树实例地址为键，另存 weak_ptr 校验生命周期：
    // - 树仍存活：复用同一把锁与实例列表，跨实例互斥成立；
    // - 树已销毁、地址被新树复用：丢弃旧 ctx，为新树建立独立上下文，避免把两棵树当成一棵。
    // 历史条目在下一次新建 ctx 时顺带清理，避免进程内长期积累；即使某实例仍持有旧 ctx，
    // 也只会因树已销毁而不再有新实例加入，不影响其自身串行化。
    struct HccsCtxEntry {
        std::weak_ptr<HccsRegedMemMgr::LocalIpcRmaBufferMgr> tree;
        std::shared_ptr<HccsSharedTreeCtx> ctx;
    };

    // 进程级注册表常驻、不随静态析构销毁：退出期仍存活的 mgr 析构会加锁，静态对象先销毁即 UB。
    // R1 例外：资源树暂无「共享引用树」节点可挂，跨实例互斥必须进程级唯一；
    // 采用不析构堆单例 + 窄访问器（仅本文件可见）并做幂等/过期清理，例外登记待评审确认。
    std::mutex& HccsCtxMapMutex()
    {
        static std::mutex* mutex = new std::mutex();
        return *mutex;
    }

    std::unordered_map<const void*, HccsCtxEntry>& HccsCtxMap()
    {
        static std::unordered_map<const void*, HccsCtxEntry>* map = new std::unordered_map<const void*, HccsCtxEntry>();
        return *map;
    }

    std::shared_ptr<HccsSharedTreeCtx>
    GetOrCreateHccsCtx(const std::shared_ptr<HccsRegedMemMgr::LocalIpcRmaBufferMgr>& tree)
    {
        if (tree == nullptr) {
            return nullptr;
        }
        const void* key = tree.get();
        std::lock_guard<std::mutex> mapLock(HccsCtxMapMutex());
        auto& ctxMap = HccsCtxMap();
        auto it = ctxMap.find(key);
        if (it != ctxMap.end() && !it->second.tree.expired()) {
            return it->second.ctx;
        }
        if (it != ctxMap.end()) {
            // 旧树已销毁，地址被复用：为新的树建立独立的锁与实例列表
            ctxMap.erase(it);
        }
        // 顺带清理所有树已销毁的历史条目（ctx 若仍被存活实例持有，会由该实例的 shared_ptr 保活）
        for (auto staleIt = ctxMap.begin(); staleIt != ctxMap.end();) {
            if (staleIt->second.tree.expired()) {
                staleIt = ctxMap.erase(staleIt);
            } else {
                ++staleIt;
            }
        }
        HccsCtxEntry entry;
        entry.tree = tree;
        entry.ctx = std::make_shared<HccsSharedTreeCtx>();
        return ctxMap.emplace(key, std::move(entry)).first->second.ctx;
    }

    void RegisterHccsMgr(const std::shared_ptr<HccsSharedTreeCtx>& ctx, HccsRegedMemMgr* mgr)
    {
        std::lock_guard<std::mutex> mapLock(HccsCtxMapMutex());
        auto& mgrs = ctx->mgrs;
        // 实例列表内重复登记会让同一实例被扫描多次（改绑与并发首建都可能重入），登记前先去重
        if (std::find(mgrs.begin(), mgrs.end(), mgr) == mgrs.end()) {
            mgrs.push_back(mgr);
        }
    }

    void UnregisterHccsMgr(const std::shared_ptr<HccsSharedTreeCtx>& ctx, HccsRegedMemMgr* mgr)
    {
        // 调用方须已持 ctx->mu（与注销/回收路径同锁序），本函数只取注册表锁
        std::lock_guard<std::mutex> mapLock(HccsCtxMapMutex());
        ctx->mgrs.erase(std::remove(ctx->mgrs.begin(), ctx->mgrs.end(), mgr), ctx->mgrs.end());
    }

    std::vector<HccsRegedMemMgr*> SnapshotHccsMgrs(const std::shared_ptr<HccsSharedTreeCtx>& ctx)
    {
        // 调用方须已持 ctx->mu，保证快照期间实例列表内实例存活
        std::lock_guard<std::mutex> mapLock(HccsCtxMapMutex());
        return ctx->mgrs;
    }
} // namespace

HccsRegedMemMgr::HccsRegedMemMgr(HcclNetDevCtx netDevCtx) : netDevCtx_(netDevCtx)
{
    if (netDevCtx_ == nullptr) {
        return;
    }
    auto* netDevContext = static_cast<NetDevContext*>(netDevCtx_);
    std::shared_ptr<LocalIpcRmaBufferMgr> localIpcRmaBufferMgr = netDevContext->GetlocalIpcRmaBufferMgr();
    if (localIpcRmaBufferMgr == nullptr) {
        return;
    }
    // 以共享树实例为键：同一棵树可能被不同 NetDevContext 包装，锁与实例列表必须按树唯一
    EnsureSharedCtx(localIpcRmaBufferMgr);
}

HccsRegedMemMgr::~HccsRegedMemMgr()
{
    std::shared_ptr<HccsSharedTreeCtx> sharedCtx;
    {
        std::lock_guard<std::mutex> ctxLock(sharedCtxMu_);
        sharedCtx = sharedCtx_;
    }
    if (sharedCtx != nullptr) {
        // 先持锁再摘除实例列表：与注销/回收同锁序，防止跨实例遍历期间 UAF
        std::lock_guard<std::mutex> lock(sharedCtx->mu);
        UnregisterHccsMgr(sharedCtx, this);
    }
    allRegisteredBuffers_.clear();
}

std::shared_ptr<HccsSharedTreeCtx> HccsRegedMemMgr::EnsureSharedCtx(const std::shared_ptr<LocalIpcRmaBufferMgr>& tree)
{
    if (tree == nullptr) {
        return nullptr;
    }
    // 按实际树地址取上下文（幂等）：并发首建替换树时拿到新树的上下文。
    std::shared_ptr<HccsSharedTreeCtx> ctx = GetOrCreateHccsCtx(tree);
    if (ctx == nullptr) {
        return nullptr;
    }
    std::shared_ptr<HccsSharedTreeCtx> oldCtx;
    {
        std::lock_guard<std::mutex> ctxLock(sharedCtxMu_);
        if (sharedCtx_ == ctx) {
            return ctx;
        }
        oldCtx = sharedCtx_;
    }
    if (oldCtx != nullptr) {
        // 改绑前先从旧上下文摘除本实例，避免旧 ctx 的 peer 用旧锁访问本实例记录（数据竞争/悬垂）
        std::lock_guard<std::mutex> oldLock(oldCtx->mu);
        UnregisterHccsMgr(oldCtx, this);
    }
    {
        std::lock_guard<std::mutex> ctxLock(sharedCtxMu_);
        sharedCtx_ = ctx;
    }
    // 树被并发首建替换时重新登记，避免持死树的锁或不在实例列表内
    RegisterHccsMgr(ctx, this);
    return ctx;
}

HcclResult HccsRegedMemMgr::RegisterMemory(const HcommMem* mem, [[maybe_unused]] const char* memTag, void** memHandle)
{
    HCCL_INFO("[%s] Begin", __FUNCTION__);
    CHK_PTR_NULL(mem);
    CHK_RET(ValidateMemParams(*mem, memHandle));
    HCCL_INFO("[%s] addr[%p] size[%u] start", __FUNCTION__, mem->addr, mem->size);

    NetDevContext* netDevCtx = static_cast<NetDevContext*>(netDevCtx_);
    std::shared_ptr<LocalIpcRmaBufferMgr> localIpcRmaBufferMgr = netDevCtx->GetlocalIpcRmaBufferMgr();
    CHK_PTR_NULL(localIpcRmaBufferMgr);
    // 共享树与各实例记录统一串行化，避免与跨实例回收、其他实例注册/注销并发
    std::shared_ptr<HccsSharedTreeCtx> sharedCtx = EnsureSharedCtx(localIpcRmaBufferMgr);
    auto lockTree = [&sharedCtx]() {
        if (sharedCtx == nullptr) {
            return std::unique_lock<std::mutex>();
        }
        return std::unique_lock<std::mutex>(sharedCtx->mu);
    };
    auto commitBuffer = [this, memHandle](const std::shared_ptr<hccl::LocalIpcRmaBuffer>& buffer) {
        *memHandle = static_cast<void*>(buffer.get());
        allRegisteredBuffers_.emplace_back(buffer, false);
        handlesRecords_.push_back(buffer);
    };

    hccl::BufferKey<uintptr_t, u64> memKey(ReinterpretAs<uintptr_t>(mem->addr), mem->size);
    std::shared_ptr<hccl::LocalIpcRmaBuffer> buffer = nullptr;

    // 1) 锁内 Find：命中则按别名提交（别名构造只做字段拷贝，无驱动调用）。
    {
        auto treeLock = lockTree();
        auto findPair = localIpcRmaBufferMgr->Find(memKey);
        if (findPair.first) {
            EXCEPTION_CATCH(
                (buffer = std::make_shared<hccl::LocalIpcRmaBuffer>(
                     netDevCtx_, mem->addr, mem->size, static_cast<RmaMemType>(mem->type), *findPair.second)),
                return HCCL_E_PTR);
            CHK_RET(AddBuffer(localIpcRmaBufferMgr, findPair.second));
            commitBuffer(buffer);
            HCCL_INFO(
                "[%s] alias addr[%p] size[%u] memHandle[%p] done", __FUNCTION__, mem->addr, mem->size, *memHandle);
            return HCCL_SUCCESS;
        }
    }

    // 2) 未命中：构造与 Init 含 ms 级驱动调用，放到锁外执行，避免阻塞其他 endpoint。
    EXCEPTION_CATCH(
        (buffer = std::make_shared<hccl::LocalIpcRmaBuffer>(
             netDevCtx_, mem->addr, mem->size, static_cast<RmaMemType>(mem->type))),
        return HCCL_E_PTR);

    // 3) 锁内复核：Init 期间同区间可能已被其他 endpoint 注册
    std::shared_ptr<hccl::LocalIpcRmaBuffer> peerParent = nullptr;
    HcclResult initRet = buffer->Init();
    {
        auto treeLock = lockTree();
        auto recheck = localIpcRmaBufferMgr->Find(memKey);
        if (initRet == HCCL_SUCCESS && !recheck.first) {
            CHK_RET(AddBuffer(localIpcRmaBufferMgr, buffer));
            commitBuffer(buffer);
            HCCL_INFO("[%s] addr[%p] size[%u] memHandle[%p] done", __FUNCTION__, mem->addr, mem->size, *memHandle);
            return HCCL_SUCCESS;
        }
        if (!recheck.first) {
            HCCL_ERROR("[HccsRegedMemMgr][RegisterMemory]localbuffer init failed %d.", initRet);
            return initRet;
        }
        peerParent = recheck.second;
        if (initRet != HCCL_SUCCESS) {
            // 并发注册同区间时第二次 Init 可能因「已注册」失败：回落为别名注册，保持原语义
            HCCL_WARNING(
                "[HccsRegedMemMgr][RegisterMemory]init failed[%d] but range registered by peer, fallback to alias",
                initRet);
        }
    }

    // 4) 同区间已被注册（或 Init 因并发失败）：锁外丢弃自建对象，改按别名注册；peerParent 保活到提交完成。
    //    依据：IPC mem name 按 (ptr,size) 去重且 Ref/Unref 成对（mem_name_repository.cc），
    //    DevVA 映射同样成对计数（mem_mapping_manager*.cc），丢弃只减自身引用，不影响 peer。
    HCCL_INFO(
        "[HccsRegedMemMgr][RegisterMemory]range registered during init, register as alias, key {%p, %llu}", mem->addr,
        mem->size);
    buffer = nullptr;
    {
        auto treeLock = lockTree();
        EXCEPTION_CATCH(
            (buffer = std::make_shared<hccl::LocalIpcRmaBuffer>(
                 netDevCtx_, mem->addr, mem->size, static_cast<RmaMemType>(mem->type), *peerParent)),
            return HCCL_E_PTR);
        CHK_RET(AddBuffer(localIpcRmaBufferMgr, peerParent));
        commitBuffer(buffer);
    }

    HCCL_INFO("[%s] addr[%p] size[%u] memHandle[%p] done", __FUNCTION__, mem->addr, mem->size, *memHandle);
    return HCCL_SUCCESS;
}

HcclResult HccsRegedMemMgr::UnregisterMemory(void* memHandle)
{
    HCCL_INFO("[%s] Begin", __FUNCTION__);
    CHK_PTR_NULL(memHandle);

    NetDevContext* netDevCtx = static_cast<NetDevContext*>(netDevCtx_);
    std::shared_ptr<LocalIpcRmaBufferMgr> localIpcRmaBufferMgr = netDevCtx->GetlocalIpcRmaBufferMgr();
    CHK_PTR_NULL(localIpcRmaBufferMgr);
    std::shared_ptr<HccsSharedTreeCtx> sharedCtx = EnsureSharedCtx(localIpcRmaBufferMgr);
    std::unique_lock<std::mutex> treeLock;
    if (sharedCtx != nullptr) {
        treeLock = std::unique_lock<std::mutex>(sharedCtx->mu);
    }

    auto* buffer = static_cast<hccl::LocalIpcRmaBuffer*>(memHandle);

    // 先按指针确认记录有效，再解引用 memHandle：
    // 重复注销（含软删除记录）与从未注册的句柄一律 NOT_FOUND，避免 UAF 与二次减引用。
    auto it = FindActiveBufferEntry(memHandle, allRegisteredBuffers_);
    if (it == allRegisteredBuffers_.end()) {
        HCCL_ERROR(
            "[HccsRegedMemMgr][UnregisterMemory] memHandle[%p] not registered or already unregistered", memHandle);
        return HCCL_E_NOT_FOUND;
    }

    void* addr = buffer->GetAddr();
    uint64_t size = buffer->GetSize();
    HCCL_INFO("[%s] addr[%p] size[%u] memHandle[%p] start", __FUNCTION__, addr, size, memHandle);

    // IsAlias() 直接区分父子buffer：
    //   - 父buffer (IsAlias()=false): 自己的key在tree中 → Del(ownKey)
    //   - 子buffer (IsAlias()=true):  自己的key不在tree中 → 通过Find找父key做Del
    hccl::BufferKey<uintptr_t, u64> ownKey(ReinterpretAs<uintptr_t>(addr), size);
    hccl::LocalIpcRmaBuffer* refBuffer = buffer;
    std::shared_ptr<hccl::LocalIpcRmaBuffer> treeParentKeepAlive;
    if (buffer->IsAlias()) {
        auto findResult = localIpcRmaBufferMgr->Find(ownKey);
        if (findResult.first) {
            // 接住树中 key 自身的引用：若父记录所属实例已析构（dtor 只清记录、不 Del 树），
            // 下面的 Del 会释放最后一个 shared_ptr；保持到本次注销结束，避免 refBuffer 悬垂。
            treeParentKeepAlive = findResult.second;
            refBuffer = treeParentKeepAlive.get();
        } else {
            HCCL_ERROR("[HccsRegedMemMgr][UnregisterMemory] alias parent not found");
            return HCCL_E_NOT_FOUND;
        }
    }

    auto refBufferInfo = std::make_pair(refBuffer->GetAddr(), refBuffer->GetSize());
    hccl::BufferKey<uintptr_t, u64> memKey(ReinterpretAs<uintptr_t>(refBufferInfo.first), refBufferInfo.second);
    bool resultPair = false;
    EXCEPTION_CATCH(resultPair = localIpcRmaBufferMgr->Del(memKey), return HCCL_E_NOT_FOUND);
    if (!resultPair) {
        HCCL_INFO(
            "[HccsRegedMemMgr][UnregisterMemory]Memory reference count is larger than 0, do not deregister memory.");
    }

    const bool isAlias = buffer->IsAlias();
    // 当前 handle 注销即失效：先摘句柄记录，再按 owner/别名清理注册记录
    auto bufferPtr = it->first;
    handlesRecords_.erase(
        std::remove(handlesRecords_.begin(), handlesRecords_.end(), bufferPtr), handlesRecords_.end());
    CleanupSelfBufferEntry(allRegisteredBuffers_, it, isAlias, localIpcRmaBufferMgr->IsInTree(ownKey));
    // 父记录可能在本实例，也可能落在同 NetDevContext 的其他实例。
    // 先回收其他实例并接住命中的 shared_ptr，保证回收期间 refBuffer 有效，再回收本实例。
    if (isAlias && !localIpcRmaBufferMgr->IsInTree(memKey)) {
        (void)ReclaimSoftDeletedParentEntriesOfPeers(sharedCtx, refBuffer);
        (void)ReclaimSoftDeletedParentEntry(allRegisteredBuffers_, refBuffer);
    }
    return HCCL_SUCCESS;
}

// 与 aicpu_ts_roce_reged_mem_mgr.cc 同名函数同构（仅元素类型与 ctx 键不同），改动需两处同步。
std::shared_ptr<hccl::LocalIpcRmaBuffer> HccsRegedMemMgr::ReclaimSoftDeletedParentEntriesOfPeers(
    const std::shared_ptr<HccsSharedTreeCtx>& sharedCtx, const hccl::LocalIpcRmaBuffer* refBuffer) const
{
    std::shared_ptr<hccl::LocalIpcRmaBuffer> keepAlive;
    if (sharedCtx == nullptr) {
        return keepAlive;
    }
    // 调用方已持 ctx 锁：实例列表快照与 peer 记录擦除都在该锁内完成
    auto peers = SnapshotHccsMgrs(sharedCtx);
    for (auto* peer : peers) {
        if (peer == nullptr || peer == this) {
            continue; // 本实例记录已由 ReclaimSoftDeletedParentEntry 处理
        }
        auto parentIt = std::find_if(
            peer->allRegisteredBuffers_.begin(), peer->allRegisteredBuffers_.end(),
            [refBuffer](const RegedBufferEntry<hccl::LocalIpcRmaBuffer>& entry) {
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

HcclResult HccsRegedMemMgr::SerializeToMemDesc(
    const EndpointDesc& endpointDesc, hccl::LocalIpcRmaBuffer* localIpcRmaBuffer, void** memDesc,
    uint32_t* descLen) const
{
    HCCL_INFO("[%s] Begin", __FUNCTION__);
    CHK_PTR_NULL(memDesc);
    CHK_PTR_NULL(descLen);

    std::string& ipcRmaBufferDesc = localIpcRmaBuffer->Serialize();
    HCCL_INFO("[%s] ipcRmaBufferDesc.len[%u]", __FUNCTION__, ipcRmaBufferDesc.length());

    ipcRmaBufferDesc.resize(ipcRmaBufferDesc.length() + sizeof(EndpointDesc));
    // put the EndpointDesc at the end of the Serialize-ed buf
    if (memcpy_s(
            &ipcRmaBufferDesc[0] + (ipcRmaBufferDesc.length() - sizeof(EndpointDesc)), sizeof(EndpointDesc),
            &endpointDesc, sizeof(EndpointDesc))
        != EOK) {
        HCCL_ERROR("[HccsRegedMemMgr][%s] endpointDesc memcpy_s failed.", __FUNCTION__);
        return HCCL_E_INTERNAL;
    }

    *descLen = static_cast<uint32_t>(ipcRmaBufferDesc.length());
    *memDesc = &ipcRmaBufferDesc[0];
    return HCCL_SUCCESS;
}

HcclResult HccsRegedMemMgr::MakeRemoteIpcRmaBuffer(
    std::string& ipcRmaBufferDesc, std::shared_ptr<hccl::RemoteIpcRmaBuffer>& remoteIpcRmaBuffer)
{
    HCCL_INFO("[HccsRegedMemMgr][%s] start", __FUNCTION__);
    EXCEPTION_CATCH(remoteIpcRmaBuffer = std::make_shared<hccl::RemoteIpcRmaBuffer>(netDevCtx_), return HCCL_E_PTR;);
    CHK_PTR_NULL(remoteIpcRmaBuffer);

    HcclResult ret = remoteIpcRmaBuffer->Deserialize(ipcRmaBufferDesc);
    if (ret != HCCL_SUCCESS) {
        HCCL_ERROR("[HccsRegedMemMgr][MemoryImport]RemoteIpcRmaBuffer Deserialize failed.");
        return ret;
    }

    HCCL_INFO(
        "[%s] addr[%p] size[%lu] done", __FUNCTION__, remoteIpcRmaBuffer->GetAddr(), remoteIpcRmaBuffer->GetSize());

    return HCCL_SUCCESS;
}

HcclResult HccsRegedMemMgr::DeSerializeFromMemDesc(
    const void* memDesc, uint32_t descLen, EndpointDesc& endpointDesc,
    std::shared_ptr<hccl::RemoteIpcRmaBuffer>& remoteIpcRmaBuffer)
{
    HCCL_INFO("[%s] Begin", __FUNCTION__);
    CHK_PTR_NULL(memDesc);

    const char* description = static_cast<const char*>(memDesc);

    if (descLen <= sizeof(EndpointDesc)) {
        HCCL_ERROR(
            "[HccsRegedMemMgr][DeSerializeFromMemDesc] [%s] descLen :%u too small error. need more than size:[%llu]",
            __func__, descLen, sizeof(EndpointDesc));
        return HCCL_E_INTERNAL;
    }
    // descLen 来自对端进程，解析前拦截异常大的长度，防恶意输入触发大额内存分配
    if (descLen > MAX_MEM_DESC_LEN) {
        HCCL_ERROR(
            "[HccsRegedMemMgr][DeSerializeFromMemDesc] descLen[%u] exceeds limit[%u]", descLen, MAX_MEM_DESC_LEN);
        return HCCL_E_INTERNAL;
    }

    uint32_t ipcRmaBufferDescLen = descLen - sizeof(EndpointDesc);
    if (memcpy_s(&endpointDesc, sizeof(EndpointDesc), description + ipcRmaBufferDescLen, sizeof(EndpointDesc)) != EOK) {
        HCCL_ERROR(
            "[HccsRegedMemMgr][DeSerializeFromMemDesc] [%s] endpointDesc copy error. aim size:[%llu]", __func__,
            sizeof(EndpointDesc));
        return HCCL_E_INTERNAL;
    }

    std::string ipcRmaBufferDesc;
    ipcRmaBufferDesc.resize(ipcRmaBufferDescLen);
    if (memcpy_s(&ipcRmaBufferDesc[0], ipcRmaBufferDescLen, description, ipcRmaBufferDescLen) != EOK) {
        HCCL_ERROR(
            "[HccsRegedMemMgr][DeSerializeFromMemDesc] [%s] ipcRmaBufferDesc copy error. aim size:[%llu]", __func__,
            ipcRmaBufferDescLen);
        return HCCL_E_INTERNAL;
    }

    CHK_RET(MakeRemoteIpcRmaBuffer(ipcRmaBufferDesc, remoteIpcRmaBuffer));
    return HCCL_SUCCESS;
}

HcclResult
HccsRegedMemMgr::MemoryExport(const EndpointDesc& endpointDesc, void* memHandle, void** memDesc, uint32_t* memDescLen)
{
    HCCL_INFO("[%s] Begin", __FUNCTION__);
    CHK_PTR_NULL(memHandle);
    CHK_PTR_NULL(memDesc);
    CHK_PTR_NULL(memDescLen);
    // 记录可能被同 NetDevContext 其他实例的回收路径擦除，校验/序列化期间持同一把锁
    NetDevContext* netDevCtx = (netDevCtx_ == nullptr) ? nullptr : static_cast<NetDevContext*>(netDevCtx_);
    std::shared_ptr<LocalIpcRmaBufferMgr> localIpcRmaBufferMgr
        = (netDevCtx == nullptr) ? nullptr : netDevCtx->GetlocalIpcRmaBufferMgr();
    std::shared_ptr<HccsSharedTreeCtx> sharedCtx = EnsureSharedCtx(localIpcRmaBufferMgr);
    std::unique_lock<std::mutex> treeLock;
    if (sharedCtx != nullptr) {
        treeLock = std::unique_lock<std::mutex>(sharedCtx->mu);
    }

    hccl::LocalIpcRmaBuffer* localIpcRmaBuffer = nullptr;
    CHK_RET(ValidateMemExportHandle(memHandle, allRegisteredBuffers_, localIpcRmaBuffer));
    CHK_RET(SerializeToMemDesc(endpointDesc, localIpcRmaBuffer, memDesc, memDescLen));
    HCCL_INFO("[%s] memDesc[%p] descLen[%u]", __FUNCTION__, *memDesc, *memDescLen);
    return HCCL_SUCCESS;
}

HcclResult HccsRegedMemMgr::AddMem(
    hccl::BufferKey<uintptr_t, u64>& memKey, std::shared_ptr<hccl::RemoteIpcRmaBuffer>& remoteIpcRmaBuffer)
{
    CHK_PTR_NULL(remoteIpcRmaBuffer);
    HCCL_INFO(
        "[HccsRegedMemMgr][%s] addr[%p], size[%lu] start", __FUNCTION__, ReinterpretAs<void*>(memKey.Addr()),
        memKey.Size());

    auto resultPair = remoteIpcRmaBufferMgr_.Add(memKey, remoteIpcRmaBuffer);
    if (!resultPair.second) {
        HCCL_ERROR(
            "[HccsRegedMemMgr][%s] addr[%p], size[%lu] has already been imported!", __FUNCTION__,
            ReinterpretAs<void*>(memKey.Addr()), memKey.Size());
        return HCCL_E_AGAIN;
    }

    HCCL_INFO(
        "[HccsRegedMemMgr][%s] addr[%p], size[%lu] done", __FUNCTION__, ReinterpretAs<void*>(memKey.Addr()),
        memKey.Size());
    return HCCL_SUCCESS;
}

HcclResult HccsRegedMemMgr::DeleteMem(hccl::BufferKey<uintptr_t, u64>& memKey)
{
    HCCL_INFO(
        "[HccsRegedMemMgr][%s] addr[%p], size[%lu] start", __FUNCTION__, ReinterpretAs<void*>(memKey.Addr()),
        memKey.Size());

    bool delResultPair = false;
    EXCEPTION_CATCH(delResultPair = remoteIpcRmaBufferMgr_.Del(memKey), return HCCL_E_NOT_FOUND);
    // 计数器大于1时，返回false，说明框架层有其它设备在使用这段endpointDesc，返回HCCL_SUCCESS
    if (!delResultPair) {
        HCCL_INFO(
            "[HccsRegedMemMgr][%s] addr[%p], size[%lu] reference count is larger than 0", __FUNCTION__,
            ReinterpretAs<void*>(memKey.Addr()), memKey.Size());
        return HCCL_SUCCESS;
    }

    HCCL_INFO(
        "[HccsRegedMemMgr][%s] addr[%p], size[%lu] done", __FUNCTION__, ReinterpretAs<void*>(memKey.Addr()),
        memKey.Size());

    return HCCL_SUCCESS;
}

HcclResult HccsRegedMemMgr::MemoryImport(const void* memDesc, uint32_t descLen, HcommMem* outMem)
{
    CHK_PTR_NULL(memDesc);
    CHK_PTR_NULL(outMem);
    HCCL_INFO("[%s] memDesc[%p] descLen[%u] start", __FUNCTION__, memDesc, descLen);
    std::lock_guard<std::mutex> opsLock(remoteIpcOpsMutex_);

    EndpointDesc endpointDesc;
    std::shared_ptr<hccl::RemoteIpcRmaBuffer> remoteIpcRmaBuffer = nullptr;
    CHK_RET(DeSerializeFromMemDesc(memDesc, descLen, endpointDesc, remoteIpcRmaBuffer));
    hccl::BufferKey<uintptr_t, u64> memKey(
        ReinterpretAs<uintptr_t>(remoteIpcRmaBuffer->GetAddr()), remoteIpcRmaBuffer->GetSize());

    auto resultPair = remoteIpcRmaBufferMgr_.Find(memKey);
    if (resultPair.first) {
        CHK_PRT_RET(
            resultPair.second == nullptr, HCCL_ERROR("[HccsRegedMemMgr][%s] imported buffer is null.", __FUNCTION__),
            HCCL_E_PTR);
        hccl::BufferKey<uintptr_t, u64> importedKey(
            ReinterpretAs<uintptr_t>(resultPair.second->GetAddr()), resultPair.second->GetSize());
        auto refPair = remoteIpcRmaBufferMgr_.FindAndRef(importedKey);
        CHK_PRT_RET(
            !refPair.first || refPair.second == nullptr,
            HCCL_ERROR(
                "[HccsRegedMemMgr][%s] addr[%p], size[%lu] reference failed!", __FUNCTION__, memKey.Addr(),
                memKey.Size()),
            HCCL_E_NOT_FOUND);
        HCCL_INFO(
            "[HccsRegedMemMgr][%s] addr[%p], size[%lu] reference count increased", __FUNCTION__, memKey.Addr(),
            memKey.Size());
    } else {
        CHK_RET(AddMem(memKey, remoteIpcRmaBuffer));
    }

    outMem->addr = ReinterpretAs<void*>(remoteIpcRmaBuffer->GetAddr());
    outMem->size = remoteIpcRmaBuffer->GetSize();
    outMem->type = static_cast<CommMemType>(remoteIpcRmaBuffer->GetMemType());

    HCCL_INFO(
        "[%s]memDesc[%p] descLen[%u] addr[%p] size[%lu], type[%u] done", __FUNCTION__, memDesc, descLen, outMem->addr,
        outMem->size, outMem->type);

    return HCCL_SUCCESS;
}

HcclResult HccsRegedMemMgr::MemoryUnimport(const void* memDesc, uint32_t descLen)
{
    CHK_PTR_NULL(memDesc);
    HCCL_INFO("[%s] memDesc[%p] descLen[%u] start", __FUNCTION__, memDesc, descLen);
    std::lock_guard<std::mutex> opsLock(remoteIpcOpsMutex_);

    EndpointDesc endpointDesc;
    std::shared_ptr<hccl::RemoteIpcRmaBuffer> remoteIpcRmaBufferTmp = nullptr;
    CHK_RET(DeSerializeFromMemDesc(memDesc, descLen, endpointDesc, remoteIpcRmaBufferTmp));
    hccl::BufferKey<uintptr_t, u64> memKey(
        ReinterpretAs<uintptr_t>(remoteIpcRmaBufferTmp->GetAddr()), remoteIpcRmaBufferTmp->GetSize());

    std::shared_ptr<hccl::RemoteIpcRmaBuffer> remoteIpcRmaBuffer = nullptr;
    CHK_RET(FindRemoteIpcBuffer(memKey, remoteIpcRmaBuffer));
    hccl::BufferKey<uintptr_t, u64> importedKey(
        ReinterpretAs<uintptr_t>(remoteIpcRmaBuffer->GetAddr()), remoteIpcRmaBuffer->GetSize());
    CHK_RET(DeleteMem(importedKey));

    HCCL_INFO(
        "[%s] memDesc[%p] descLen[%u] addr[%p] size[%lu] done", __FUNCTION__, memDesc, descLen,
        ReinterpretAs<void*>(memKey.Addr()), memKey.Size());

    return HCCL_SUCCESS;
}

HcclResult HccsRegedMemMgr::MemoryGrant(const HcommMemGrantInfo* remoteGrantInfo)
{
    HCCL_INFO("[%s] Begin", __FUNCTION__);
    CHK_PTR_NULL(remoteGrantInfo);

    // 锁内只做快照：拷贝未软删除条目的 shared_ptr 保证对象存活，释放树级锁后再逐个调用
    // 硬件 Grant，避免慢驱动操作阻塞同设备其他 endpoint 的注册/注销/导出/建链。
    NetDevContext* netDevCtx = (netDevCtx_ == nullptr) ? nullptr : static_cast<NetDevContext*>(netDevCtx_);
    std::shared_ptr<LocalIpcRmaBufferMgr> localIpcRmaBufferMgr
        = (netDevCtx == nullptr) ? nullptr : netDevCtx->GetlocalIpcRmaBufferMgr();
    std::shared_ptr<HccsSharedTreeCtx> sharedCtx = EnsureSharedCtx(localIpcRmaBufferMgr);
    std::vector<std::shared_ptr<hccl::LocalIpcRmaBuffer>> grantBuffers;
    {
        std::unique_lock<std::mutex> treeLock;
        if (sharedCtx != nullptr) {
            treeLock = std::unique_lock<std::mutex>(sharedCtx->mu);
        }
        grantBuffers.reserve(allRegisteredBuffers_.size());
        for (const auto& entry : allRegisteredBuffers_) {
            if (entry.second || entry.first == nullptr) {
                continue;
            }
            grantBuffers.push_back(entry.first);
        }
    }

    HCCL_INFO(
        "[HccsRegedMemMgr][MemoryGrant]Grant remotePid:%d, remoteSdid:%u, bufferCnt[%zu]", remoteGrantInfo->pid,
        remoteGrantInfo->sdid, grantBuffers.size());
    for (const auto& localIpcRmaBuffer : grantBuffers) {
        HcclResult ret = localIpcRmaBuffer->Grant(remoteGrantInfo->pid, remoteGrantInfo->sdid);
        CHK_PRT_RET(
            (ret != HCCL_SUCCESS),
            HCCL_ERROR(
                "[HccsRegedMemMgr][MemoryGrant]Grant remotePid:%d, remoteSdid:%u error", remoteGrantInfo->pid,
                remoteGrantInfo->sdid),
            ret);
        HCCL_INFO(
            "[HccsRegedMemMgr][MemoryGrant]Grant remotePid:%d, remoteSdid:%u addr [%p] done", remoteGrantInfo->pid,
            remoteGrantInfo->sdid, localIpcRmaBuffer->GetAddr());
    }

    HCCL_INFO(
        "[HccsRegedMemMgr][MemoryGrant]Grant remotePid:%d, remoteSdid:%u done", remoteGrantInfo->pid,
        remoteGrantInfo->sdid);
    return HCCL_SUCCESS;
}

HcclResult
HccsRegedMemMgr::MemoryEnableP2P(const EndpointDesc& localEndpointDesc, const EndpointDesc& remoteEndpointDesc) const
{
    HCCL_INFO("[%s] Begin", __FUNCTION__);
    if (localEndpointDesc.loc.device.serverIdx == remoteEndpointDesc.loc.device.serverIdx) {
        u32 deviceLogicId;
        CHK_RET(hrtGetDeviceIndexByPhyId(localEndpointDesc.loc.device.devPhyId, deviceLogicId));
        HCCL_INFO(
            "Need do hrtEnableP2P for device[%u] with deviceLogicId[%u]", remoteEndpointDesc.loc.device.devPhyId,
            deviceLogicId);
        CHK_RET(hrtEnableP2P(deviceLogicId, remoteEndpointDesc.loc.device.devPhyId));
    }
    return HCCL_SUCCESS;
}

HcclResult
HccsRegedMemMgr::MemoryDisableP2P(const EndpointDesc& localEndpointDesc, const EndpointDesc& remoteEndpointDesc) const
{
    HCCL_INFO("[%s] Begin", __FUNCTION__);
    if (localEndpointDesc.loc.device.serverIdx == remoteEndpointDesc.loc.device.serverIdx) {
        u32 deviceLogicId;
        CHK_RET(hrtGetDeviceIndexByPhyId(localEndpointDesc.loc.device.devPhyId, deviceLogicId));
        HCCL_INFO(
            "Need do hrtDisableP2P for device[%u] with deviceLogicId[%u]", remoteEndpointDesc.loc.device.devPhyId,
            deviceLogicId);
        CHK_RET(hrtDisableP2P(deviceLogicId, remoteEndpointDesc.loc.device.devPhyId));
    }
    return HCCL_SUCCESS;
}

HcclResult HccsRegedMemMgr::FindRemoteIpcBuffer(
    const hccl::BufferKey<uintptr_t, u64>& memKey, std::shared_ptr<hccl::RemoteIpcRmaBuffer>& remoteIpcRmaBuffer)
{
    auto resultPair = remoteIpcRmaBufferMgr_.Find(memKey);
    if (!resultPair.first || resultPair.second == nullptr) {
        HCCL_ERROR(
            "[HccsRegedMemMgr][%s] addr[%p], size[%lu] has Not Found!", __FUNCTION__, memKey.Addr(), memKey.Size());
        return HCCL_E_NOT_FOUND;
    }
    remoteIpcRmaBuffer = resultPair.second;
    return HCCL_SUCCESS;
}

bool HccsRegedMemMgr::IsRemoteIpcBufferMatched(
    const hccl::BufferKey<uintptr_t, u64>& memKey,
    const std::shared_ptr<hccl::RemoteIpcRmaBuffer>& remoteIpcRmaBuffer) const
{
    auto resultPair = remoteIpcRmaBufferMgr_.Find(memKey);
    return resultPair.first && resultPair.second != nullptr && resultPair.second == remoteIpcRmaBuffer;
}

void HccsRegedMemMgr::ReleaseRemoteIpcReference(const hccl::BufferKey<uintptr_t, u64>& memKey, bool logClosed)
{
    std::shared_ptr<hccl::RemoteIpcRmaBuffer> remoteIpcRmaBuffer = nullptr;
    bool last = false;
    {
        std::lock_guard<std::mutex> lock(remoteIpcOpenRefsMutex_);
        auto it = remoteIpcOpenRefs_.find(memKey);
        if (it == remoteIpcOpenRefs_.end()) {
            return;
        }
        remoteIpcRmaBuffer = it->second.buffer;
        --it->second.openRef;
        last = (it->second.openRef == 0U);
        if (last) {
            remoteIpcOpenRefs_.erase(it);
        }
    }
    if (IsRemoteIpcBufferMatched(memKey, remoteIpcRmaBuffer)) {
        bool delOk = true;
        EXCEPTION_CATCH((void)remoteIpcRmaBufferMgr_.Del(memKey), delOk = false);
        if (!delOk) {
            HCCL_WARNING(
                "[HccsRegedMemMgr][%s] addr[%p], size[%lu] delete reference failed.", __FUNCTION__, memKey.Addr(),
                memKey.Size());
        }
    } else {
        HCCL_WARNING(
            "[HccsRegedMemMgr][%s] addr[%p], size[%lu] has been rebound, skip delete reference.", __FUNCTION__,
            memKey.Addr(), memKey.Size());
    }
    if (last && remoteIpcRmaBuffer != nullptr && remoteIpcRmaBuffer->IsOpened()) {
        (void)remoteIpcRmaBuffer->Close();
        if (logClosed) {
            HCCL_INFO("[HccsRegedMemMgr][%s] addr[%p], size[%lu] closed.", __FUNCTION__, memKey.Addr(), memKey.Size());
        }
    }
}

void HccsRegedMemMgr::RollbackRemoteIpcOpened(std::vector<hccl::BufferKey<uintptr_t, u64>>& openedKeys)
{
    for (const auto& memKey : openedKeys) {
        ReleaseRemoteIpcReference(memKey, false);
    }
}

HcclResult HccsRegedMemMgr::MemoryOpenRemoteIpc(std::vector<hccl::BufferKey<uintptr_t, u64>>& openedKeys)
{
    HCCL_INFO("[%s] Begin", __FUNCTION__);
    openedKeys.clear();
    std::lock_guard<std::mutex> opsLock(remoteIpcOpsMutex_);
    std::vector<hccl::BufferKey<uintptr_t, u64>> memKeys;
    for (auto it = remoteIpcRmaBufferMgr_.Begin(); it != remoteIpcRmaBufferMgr_.End();
         it = remoteIpcRmaBufferMgr_.Next(it)) {
        memKeys.push_back(it->first);
    }

    std::vector<hccl::BufferKey<uintptr_t, u64>> openedKeyList;
    for (const auto& memKey : memKeys) {
        auto refPair = remoteIpcRmaBufferMgr_.FindAndRef(memKey);
        if (!refPair.first || refPair.second == nullptr) {
            HCCL_ERROR(
                "[HccsRegedMemMgr][%s] addr[%p], size[%lu] reference failed!", __FUNCTION__, memKey.Addr(),
                memKey.Size());
            RollbackRemoteIpcOpened(openedKeyList);
            return HCCL_E_NOT_FOUND;
        }

        HcclResult openRet = HCCL_SUCCESS;
        {
            std::lock_guard<std::mutex> lock(remoteIpcOpenRefsMutex_);
            RemoteIpcOpenRecord& record = remoteIpcOpenRefs_[memKey];
            record.buffer = refPair.second;
            ++record.openRef;
            if (!refPair.second->IsOpened()) {
                openRet = refPair.second->Open();
                if (openRet != HCCL_SUCCESS && --record.openRef == 0U) {
                    remoteIpcOpenRefs_.erase(memKey);
                }
            }
        }
        if (openRet != HCCL_SUCCESS) {
            HCCL_ERROR(
                "[HccsRegedMemMgr][%s] addr[%p], size[%lu] open failed, ret[%d].", __FUNCTION__, memKey.Addr(),
                memKey.Size(), openRet);
            bool delOk = true;
            EXCEPTION_CATCH((void)remoteIpcRmaBufferMgr_.Del(memKey), delOk = false);
            if (!delOk) {
                HCCL_ERROR("[HccsRegedMemMgr][%s] rollback reference failed.", __FUNCTION__);
            }
            RollbackRemoteIpcOpened(openedKeyList);
            return openRet;
        }
        openedKeyList.push_back(memKey);
    }

    openedKeys = openedKeyList;
    return HCCL_SUCCESS;
}

HcclResult HccsRegedMemMgr::MemoryCloseRemoteIpc(const std::vector<hccl::BufferKey<uintptr_t, u64>>& openedKeys)
{
    HCCL_INFO("[%s] Begin", __FUNCTION__);
    std::lock_guard<std::mutex> opsLock(remoteIpcOpsMutex_);

    for (const auto& memKey : openedKeys) {
        ReleaseRemoteIpcReference(memKey, true);
    }

    return HCCL_SUCCESS;
}

HcclResult HccsRegedMemMgr::GetAllMemHandles(void** memHandles, uint32_t* memHandleNum)
{
    HCCL_INFO("[%s] Begin", __FUNCTION__);
    CHK_PTR_NULL(memHandles);
    CHK_PTR_NULL(memHandleNum);
    // 记录表在注册/注销路径下由 sharedCtx->mu 保护，读取前需持同一把锁，
    // 否则会与 push_back/erase 竞争（vector 重分配导致 data() 悬垂）。
    // 返回 mgr 内部存储裸指针，仅可同步立即消费，不得保存或跨越后续注册/注销使用。
    NetDevContext* netDevCtx = (netDevCtx_ == nullptr) ? nullptr : static_cast<NetDevContext*>(netDevCtx_);
    std::shared_ptr<LocalIpcRmaBufferMgr> localIpcRmaBufferMgr
        = (netDevCtx == nullptr) ? nullptr : netDevCtx->GetlocalIpcRmaBufferMgr();
    std::shared_ptr<HccsSharedTreeCtx> sharedCtx = EnsureSharedCtx(localIpcRmaBufferMgr);
    std::unique_lock<std::mutex> treeLock;
    if (sharedCtx != nullptr) {
        treeLock = std::unique_lock<std::mutex>(sharedCtx->mu);
    }
    *memHandleNum = static_cast<uint32_t>(handlesRecords_.size());
    *memHandles = handlesRecords_.empty() ? nullptr : static_cast<void*>(handlesRecords_.data());
    HCCL_INFO("[HccsRegedMemMgr][GetAllMemHandles] memHandleNum[%u]", *memHandleNum);
    return HCCL_SUCCESS;
}

HcclResult HccsRegedMemMgr::GetRemoteIpcRmaBuffer(std::vector<CommMem>& remoteIpcRmaBufferVec)
{
    std::lock_guard<std::mutex> opsLock(remoteIpcOpsMutex_);
    CommMem mem;
    for (auto it = remoteIpcRmaBufferMgr_.Begin(); it != remoteIpcRmaBufferMgr_.End();) {
        const std::shared_ptr<hccl::RemoteIpcRmaBuffer>& remoteIpcRmaBuffer = it->second.buffer;
        mem.addr = remoteIpcRmaBuffer->GetAddr();
        mem.size = remoteIpcRmaBuffer->GetSize();
        mem.type = remoteIpcRmaBuffer->GetMemType() == RmaMemType::DEVICE ? CommMemType::COMM_MEM_TYPE_DEVICE :
                                                                            CommMemType::COMM_MEM_TYPE_HOST;
        remoteIpcRmaBufferVec.emplace_back(mem);
        HCCL_INFO(
            "[HccsRegedMemMgr][GetRemoteIpcRmaBuffer]remote addr:%p, size[%lu], type[%u]", mem.addr, mem.size,
            static_cast<u32>(mem.type));
        it = remoteIpcRmaBufferMgr_.Next(it);
    }
    return HCCL_SUCCESS;
}

HcclResult HccsRegedMemMgr::GetRemoteIpcRmaBufferEx(std::vector<HcclMemEx>& remoteIpcRmaBufferVecEx)
{
    std::lock_guard<std::mutex> opsLock(remoteIpcOpsMutex_);
    HcclMemEx mem;
    for (auto it = remoteIpcRmaBufferMgr_.Begin(); it != remoteIpcRmaBufferMgr_.End();) {
        const std::shared_ptr<hccl::RemoteIpcRmaBuffer>& remoteIpcRmaBuffer = it->second.buffer;
        mem.addr = remoteIpcRmaBuffer->GetAddr();
        mem.size = remoteIpcRmaBuffer->GetSize();
        mem.type = remoteIpcRmaBuffer->GetMemType() == RmaMemType::DEVICE ? HcclMemType::HCCL_MEM_TYPE_DEVICE :
                                                                            HcclMemType::HCCL_MEM_TYPE_HOST;
        mem.devAddr = remoteIpcRmaBuffer->GetDevAddr();
        remoteIpcRmaBufferVecEx.emplace_back(mem);
        HCCL_INFO(
            "[HccsRegedMemMgr][GetRemoteIpcRmaBufferEx]remote addr:%p, size[%lu], type[%u], devAddr[%p]", mem.addr,
            mem.size, static_cast<u32>(mem.type), mem.devAddr);
        it = remoteIpcRmaBufferMgr_.Next(it);
    }
    return HCCL_SUCCESS;
}

HcclResult HccsRegedMemMgr::GetLocalIpcRmaBufferEx(std::vector<HcclMemEx>& localIpcRmaBufferVecEx)
{
    // 共享树可能被其他实例的注销路径修改，遍历期间持同一把锁
    NetDevContext* netDevCtx = static_cast<NetDevContext*>(netDevCtx_);
    const std::shared_ptr<LocalIpcRmaBufferMgr>& localIpcRmaBufferMgr = netDevCtx->GetlocalIpcRmaBufferMgr();
    CHK_PTR_NULL(localIpcRmaBufferMgr);

    std::shared_ptr<HccsSharedTreeCtx> sharedCtx = EnsureSharedCtx(localIpcRmaBufferMgr);
    std::unique_lock<std::mutex> treeLock;
    if (sharedCtx != nullptr) {
        treeLock = std::unique_lock<std::mutex>(sharedCtx->mu);
    }

    // 该树还会被 legacy 单边接口（hccl_mem.cc / transport_ipc_mem.cc）直接 Add/Del，它们不持 sharedCtx->mu；
    // 仅靠上述实例锁不能防迭代器失效，故在树自身的读锁内（ForEach）取 shared_ptr 快照再遍历。
    std::vector<std::shared_ptr<hccl::LocalIpcRmaBuffer>> localIpcRmaBuffers;
    localIpcRmaBufferMgr->ForEach([&localIpcRmaBuffers](const auto&, const auto& localIpcRmaBuffer) {
        localIpcRmaBuffers.emplace_back(localIpcRmaBuffer);
    });

    HcclMemEx mem;
    for (const auto& localIpcRmaBuffer : localIpcRmaBuffers) {
        mem.addr = localIpcRmaBuffer->GetAddr();
        mem.size = localIpcRmaBuffer->GetSize();
        mem.type = localIpcRmaBuffer->GetMemType() == RmaMemType::DEVICE ? HcclMemType::HCCL_MEM_TYPE_DEVICE :
                                                                           HcclMemType::HCCL_MEM_TYPE_HOST;
        mem.devAddr = localIpcRmaBuffer->GetDevAddr();
        localIpcRmaBufferVecEx.emplace_back(mem);
        HCCL_INFO(
            "[HccsRegedMemMgr][GetLocalIpcRmaBufferEx]local addr:%p, size[%lu], type[%u], devAddr[%p]", mem.addr,
            mem.size, static_cast<u32>(mem.type), mem.devAddr);
    }
    return HCCL_SUCCESS;
}
} // namespace hcomm
