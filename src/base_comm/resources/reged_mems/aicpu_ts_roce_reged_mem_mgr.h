/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AICPU_TS_ROCE_REGED_MEM_MGR_H
#define AICPU_TS_ROCE_REGED_MEM_MGR_H

#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>
#include "reged_mem_mgr.h"
#include "hccl_mem_defs.h"
#include "hccl_network.h"
#include "transport_pub.h"
#include "local_rdma_rma_buffer.h"
#include "remote_rdma_rma_buffer.h"

namespace hcomm {
class AicpuTsRoceRegedMemMgr;

// 按 phyId 进程级共享的上下文：引用树 + 串行锁 + 同 phyId 活实例列表。
// 树跨实例共享，而注册记录（allRegisteredBuffers_）由各实例私有，父记录回收必须跨实例；
// 列表存裸指针，其存活由「析构时持 ctx->mu 摘除」保证（见 ~AicpuTsRoceRegedMemMgr）。
struct AicpuTsRoceSharedTreeCtx {
    std::shared_ptr<std::mutex> mu; // phyId 级串行锁，注册/注销/回收共用
    std::shared_ptr<hccl::NetDevContext::LocalRdmaRmaBufferMgr> mgr;
    std::vector<AicpuTsRoceRegedMemMgr*>
        mgrs; // 活实例列表：容器由注册表互斥量保护，遍历期间实例存活由调用方持 ctx->mu 保证
};
// 本端+远端一体的组合型 mgr：只继承 LocalRegedMemMgr（避免多继承），远端接口经
// RemoteRegedMemMgrForwarder 包装后对外暴露（见 Endpoint 的 GetRemoteRegMemMgr）。
class AicpuTsRoceRegedMemMgr : public LocalRegedMemMgr {
public:
    AicpuTsRoceRegedMemMgr(HcclNetDev netDev, RdmaHandle rdmaHandle);
    ~AicpuTsRoceRegedMemMgr() override;

    HcclResult RegisterMemory(const HcommMem* mem, const char* memTag, void** memHandle) override;
    HcclResult UnregisterMemory(void* memHandle) override;
    HcclResult
    MemoryExport(const EndpointDesc& endpointDesc, void* memHandle, void** memDesc, uint32_t* memDescLen) override;
    // 远端接口：非 RemoteRegedMemMgr 派生（组合 mgr 单继承 Local），保持 virtual 以便 Forwarder 经本类指针转发时虚派发
    virtual HcclResult MemoryImport(const void* memDesc, uint32_t descLen, HcommMem* outMem);
    virtual HcclResult MemoryUnimport(const void* memDesc, uint32_t descLen);
    HcclResult GetAllMemHandles(void** memHandles, uint32_t* memHandleNum) override;

    HcclResult GetAllMemDetails(std::vector<RoceMemDetails>& localOut, std::vector<RoceMemDetails>& remoteOut) const;
    // AIV 模式：仅导出注册 buffer 的 MR 信息，不含 notify MR。
    HcclResult GetAivMemDetails(std::vector<RoceMemDetails>& localOut, std::vector<RoceMemDetails>& remoteOut) const;

private:
    using RemoteRdmaRmaBufferMgr
        = hcomm::RmaBufferMgr<hccl::BufferKey<uintptr_t, u64>, std::shared_ptr<hccl::RemoteRdmaRmaBuffer>>;

    struct EndpointDescLess {
        bool operator()(const EndpointDesc& a, const EndpointDesc& b) const noexcept
        {
            return std::memcmp(&a, &b, sizeof(EndpointDesc)) < 0;
        }
    };

    HcclResult GetParamsFromMemDesc(
        const void* memDesc, uint32_t descLen, EndpointDesc& endpointDesc, std::string& rdmaBlob) const;
    void TrackRegisteredBuffer(const std::shared_ptr<hccl::LocalRdmaRmaBuffer>& localBuffer);
    // 从同 phyId 其他实例回收此前软删除的父记录（父子可能分属不同实例）
    std::shared_ptr<hccl::LocalRdmaRmaBuffer>
    ReclaimSoftDeletedParentEntriesOfPeers(const hccl::LocalRdmaRmaBuffer* refBuffer) const;

    HcclResult GatherLocalMemDetails(std::vector<RoceMemDetails>& localOut) const;
    HcclResult AppendLocalNotifyMemDetails(std::vector<RoceMemDetails>& localOut) const;
    void GatherRemoteMemDetails(std::vector<RoceMemDetails>& remoteOut) const;

    HcclNetDev netDev_{nullptr};
    RdmaHandle rdmaHandle_{nullptr};
    // 共享树上下文（按 phyId 进程级复用）：引用树 + 串行锁 + 同 phyId 活实例列表
    std::shared_ptr<AicpuTsRoceSharedTreeCtx> ctx_{};
    std::shared_ptr<hccl::NetDevContext::LocalRdmaRmaBufferMgr> localRdmaRmaBufferMgr_{nullptr};
    std::vector<RegedBufferEntry<hccl::LocalRdmaRmaBuffer>> allRegisteredBuffers_;
    std::vector<HcclBuf> hcclBufRecords_;
    std::unordered_map<hccl::LocalRdmaRmaBuffer*, std::vector<char>> exportDescByBuffer_;
    std::map<EndpointDesc, std::unique_ptr<RemoteRdmaRmaBufferMgr>, EndpointDescLess> remoteRdmaRmaBufferMgrs_;
};

} // namespace hcomm
#endif // AICPU_TS_ROCE_REGED_MEM_MGR_H
