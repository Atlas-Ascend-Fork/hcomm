/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef HCCS_REGED_MEM_MGR_H
#define HCCS_REGED_MEM_MGR_H

#include <map>
#include <memory>
#include <mutex>
#include <vector>
#include <string>
#include "reged_mem_mgr.h"
#include "common/rma_buffer_mgr_pub.h"
#include "buffer_key.h"
#include "hccl_mem_defs.h"
#include "inner/remote_ipc_rma_buffer.h"
#include "inner/local_ipc_rma_buffer.h"

namespace hcomm {
class HccsRegedMemMgr;

// 同一共享引用树可能被多个实例持有：锁与实例列表必须与树同生命周期。
// 列表存裸指针，其存活由「析构或改绑时持 ctx->mu 摘除」保证，见 EnsureSharedCtx/~HccsRegedMemMgr。
struct HccsSharedTreeCtx {
    std::mutex mu; // 保护共享树与各实例的注册/注销/回收
    std::vector<HccsRegedMemMgr*>
        mgrs; // 同树活实例列表：容器由注册表互斥量保护，遍历期间实例存活由调用方持 ctx->mu 保证
};
/**
 * @note 职责：用于通信设备EndPoint的注册内存信息管理，支持基于RmaBufferMgr类的重叠内存的检测报错等。
 *       本端+远端一体的组合型 mgr：只继承 LocalRegedMemMgr（避免多继承），远端接口经
 *       RemoteRegedMemMgrForwarder 包装后对外暴露（见 Endpoint 的 GetRemoteRegMemMgr）。
 */
class HccsRegedMemMgr : public LocalRegedMemMgr {
public:
    using LocalIpcRmaBufferMgr
        = hcomm::RmaBufferMgr<hccl::BufferKey<uintptr_t, u64>, std::shared_ptr<hccl::LocalIpcRmaBuffer>>;
    using RemoteIpcRmaBufferMgr
        = hcomm::RmaBufferMgr<hccl::BufferKey<uintptr_t, u64>, std::shared_ptr<hccl::RemoteIpcRmaBuffer>>;

    HccsRegedMemMgr(HcclNetDevCtx netDevCtx);
    ~HccsRegedMemMgr() override;

    HcclResult RegisterMemory(const HcommMem* mem, const char* memTag, void** memHandle) override;
    HcclResult UnregisterMemory(void* memHandle) override;
    HcclResult
    MemoryExport(const EndpointDesc& endpointDesc, void* memHandle, void** memDesc, uint32_t* memDescLen) override;
    // 远端接口：非 RemoteRegedMemMgr 派生（组合 mgr 单继承 Local），保持 virtual 以便 Forwarder 经本类指针转发时虚派发
    virtual HcclResult MemoryImport(const void* memDesc, uint32_t descLen, HcommMem* outMem);
    virtual HcclResult MemoryUnimport(const void* memDesc, uint32_t descLen);
    HcclResult GetAllMemHandles(void** memHandles, uint32_t* memHandleNum) override;

    HcclResult MemoryGrant(const HcommMemGrantInfo* remoteGrantInfo);
    HcclResult MemoryEnableP2P(const EndpointDesc& localEndpointDesc, const EndpointDesc& remoteEndpointDesc) const;
    HcclResult MemoryDisableP2P(const EndpointDesc& localEndpointDesc, const EndpointDesc& remoteEndpointDesc) const;
    HcclResult MemoryOpenRemoteIpc(std::vector<hccl::BufferKey<uintptr_t, u64>>& openedKeys);
    HcclResult MemoryCloseRemoteIpc(const std::vector<hccl::BufferKey<uintptr_t, u64>>& openedKeys);
    HcclResult GetRemoteIpcRmaBuffer(std::vector<CommMem>& remoteIpcRmaBufferVec);
    HcclResult GetRemoteIpcRmaBufferEx(std::vector<HcclMemEx>& remoteIpcRmaBufferVecEx);
    HcclResult GetLocalIpcRmaBufferEx(std::vector<HcclMemEx>& localIpcRmaBufferVecEx) const;

private:
    HcclResult SerializeToMemDesc(
        const EndpointDesc& endpointDesc, hccl::LocalIpcRmaBuffer* localIpcRmaBuffer, void** memDesc,
        uint32_t* descLen) const;
    HcclResult MakeRemoteIpcRmaBuffer(
        std::string& ipcRmaBufferDesc, std::shared_ptr<hccl::RemoteIpcRmaBuffer>& remoteIpcRmaBuffer);
    HcclResult DeSerializeFromMemDesc(
        const void* memDesc, uint32_t descLen, EndpointDesc& endpointDesc,
        std::shared_ptr<hccl::RemoteIpcRmaBuffer>& remoteIpcRmaBuffer);

    HcclResult
    AddMem(hccl::BufferKey<uintptr_t, u64>& memKey, std::shared_ptr<hccl::RemoteIpcRmaBuffer>& remoteIpcRmaBuffer);
    HcclResult DeleteMem(hccl::BufferKey<uintptr_t, u64>& memKey);
    // 从同 NetDevContext 其他实例回收此前软删除的父记录（父子可能分属不同实例）；
    // 传入调用方已加锁的上下文，避免重读成员拿到不同的锁
    std::shared_ptr<hccl::LocalIpcRmaBuffer> ReclaimSoftDeletedParentEntriesOfPeers(
        const std::shared_ptr<HccsSharedTreeCtx>& ctx, hccl::LocalIpcRmaBuffer* refBuffer);
    // 按实际共享树地址取上下文：并发首建可能替换树，此处同步改绑并登记本实例，避免持死树的锁
    std::shared_ptr<HccsSharedTreeCtx> EnsureSharedCtx(const std::shared_ptr<LocalIpcRmaBufferMgr>& tree) const;

    void RollbackRemoteIpcOpened(std::vector<hccl::BufferKey<uintptr_t, u64>>& openedKeys);
    HcclResult FindRemoteIpcBuffer(
        const hccl::BufferKey<uintptr_t, u64>& memKey, std::shared_ptr<hccl::RemoteIpcRmaBuffer>& remoteIpcRmaBuffer);
    bool IsRemoteIpcBufferMatched(
        const hccl::BufferKey<uintptr_t, u64>& memKey,
        const std::shared_ptr<hccl::RemoteIpcRmaBuffer>& remoteIpcRmaBuffer) const;
    void ReleaseRemoteIpcReference(const hccl::BufferKey<uintptr_t, u64>& memKey, bool logClosed);

    struct RemoteIpcOpenRecord {
        uint32_t openRef{0};
        std::shared_ptr<hccl::RemoteIpcRmaBuffer> buffer;
    };

    HcclNetDevCtx netDevCtx_{};
    // 共享树上下文（按共享树实例进程级复用）：串行锁 + 同树活实例列表
    mutable std::mutex sharedCtxMu_; // 保护 sharedCtx_ 的改绑（const 方法也可能触发改绑）
    mutable std::shared_ptr<HccsSharedTreeCtx> sharedCtx_{};
    std::mutex remoteIpcOpsMutex_;
    std::map<hccl::BufferKey<uintptr_t, u64>, RemoteIpcOpenRecord> remoteIpcOpenRefs_;
    std::mutex remoteIpcOpenRefsMutex_;
    std::vector<RegedBufferEntry<hccl::LocalIpcRmaBuffer>> allRegisteredBuffers_;
    std::vector<std::shared_ptr<hccl::LocalIpcRmaBuffer>> handlesRecords_;
    // for read/write with origin addr and len
    RemoteIpcRmaBufferMgr remoteIpcRmaBufferMgr_;
};
} // namespace hcomm

#endif // HCCS_REGED_MEM_MGR_H
