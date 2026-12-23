/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gtest/gtest.h"
#include <mockcpp/mockcpp.hpp>
#include <algorithm>
#include <atomic>
#include <sstream>
#include <string>
#include <memory>
#include <thread>
#include <vector>

#include "hccl_network.h"
#include "local_ipc_rma_buffer.h"

#define private public
#define protected public
#include "hccs_reged_mem_mgr.h"
#undef protected
#undef private

using namespace hcomm;

namespace {
// 模拟并发注册方：在被测对象的 Init() 执行期间把同区间父区写入共享树，
// 用于覆盖 RegisterMemory 中“构造/Init 期间同区间已被注册”的复核分支。
HccsRegedMemMgr::LocalIpcRmaBufferMgr* g_seedTree = nullptr;
HcclNetDevCtx g_seedNetDevCtx = nullptr;
void* g_seedAddr = nullptr;
u64 g_seedSize = 0;
std::shared_ptr<hccl::LocalIpcRmaBuffer> g_seededParent;

HcclResult SeedConcurrentRegistration([[maybe_unused]] hccl::LocalIpcRmaBuffer* self)
{
    if (g_seedTree == nullptr) {
        return HCCL_SUCCESS;
    }
    auto parent
        = std::make_shared<hccl::LocalIpcRmaBuffer>(g_seedNetDevCtx, g_seedAddr, g_seedSize, hccl::RmaMemType::DEVICE);
    hccl::BufferKey<uintptr_t, u64> key(reinterpret_cast<uintptr_t>(g_seedAddr), g_seedSize);
    g_seedTree->AddWithoutCheck(key, parent);
    g_seededParent = parent;
    g_seedTree = nullptr;
    return HCCL_SUCCESS;
}

void ResetSeedState()
{
    g_seedTree = nullptr;
    g_seedNetDevCtx = nullptr;
    g_seedAddr = nullptr;
    g_seedSize = 0;
    g_seededParent.reset();
}
} // namespace

class HccsRegedMemMgrTest : public testing::Test {
protected:
    void TearDown() override
    {
        GlobalMockObject::verify();
        ResetSeedState();
    }
};

template <typename Mgr, typename Key>
static uint64_t GetRef(Mgr& mgr, const Key& key)
{
    for (auto it = mgr.Begin(); it != mgr.End(); ++it) {
        if (it->first == key) {
            return it->second.ref;
        }
    }
    return 0;
}

TEST_F(HccsRegedMemMgrTest, ut_HccsRegedMemMgr_When_LocalIpcInitFails_Expect_ReturnError)
{
    MOCKER_CPP(&hccl::LocalIpcRmaBuffer::Init).stubs().will(returnValue(HCCL_E_INTERNAL));

    hccl::HcclIpAddress localIp;
    ASSERT_EQ(localIp.SetReadableAddress("127.0.0.1"), HCCL_SUCCESS);
    hccl::NetDevContext netCtx;
    ASSERT_EQ(netCtx.Init(NicType::DEVICE_NIC_TYPE, 0, 0, localIp), HCCL_SUCCESS);

    HccsRegedMemMgr mgr(reinterpret_cast<HcclNetDevCtx>(&netCtx));
    HcommMem mem{};
    mem.type = CommMemType::COMM_MEM_TYPE_DEVICE;
    mem.addr = reinterpret_cast<void*>(0xA0000ULL);
    mem.size = 4096U;
    void* handle = nullptr;
    EXPECT_EQ(mgr.RegisterMemory(&mem, "init_fail", &handle), HCCL_E_INTERNAL);
    EXPECT_EQ(handle, nullptr);
}

TEST_F(HccsRegedMemMgrTest, ut_HccsRegedMemMgr_When_AliasParentMissing_Expect_UnregisterChildNotFound)
{
    MOCKER_CPP(&hccl::LocalIpcRmaBuffer::Init).stubs().will(returnValue(HCCL_SUCCESS));

    hccl::HcclIpAddress localIp;
    ASSERT_EQ(localIp.SetReadableAddress("127.0.0.1"), HCCL_SUCCESS);
    hccl::NetDevContext netCtx;
    ASSERT_EQ(netCtx.Init(NicType::DEVICE_NIC_TYPE, 0, 0, localIp), HCCL_SUCCESS);

    HccsRegedMemMgr mgr(reinterpret_cast<HcclNetDevCtx>(&netCtx));
    auto localIpcRmaBufferMgr = netCtx.GetlocalIpcRmaBufferMgr();

    HcommMem mem{};
    mem.type = CommMemType::COMM_MEM_TYPE_DEVICE;
    mem.addr = reinterpret_cast<void*>(0xB0000ULL);
    mem.size = 4096U;
    void* parentHandle = nullptr;
    ASSERT_EQ(mgr.RegisterMemory(&mem, "parent", &parentHandle), HCCL_SUCCESS);
    ASSERT_NE(parentHandle, nullptr);

    void* childHandle = nullptr;
    ASSERT_EQ(mgr.RegisterMemory(&mem, "child", &childHandle), HCCL_SUCCESS);
    ASSERT_NE(childHandle, nullptr);
    EXPECT_NE(childHandle, parentHandle);
    auto* childBuffer = static_cast<hccl::LocalIpcRmaBuffer*>(childHandle);
    EXPECT_TRUE(childBuffer->IsAlias());

    auto* parentBuffer = static_cast<hccl::LocalIpcRmaBuffer*>(parentHandle);
    hccl::BufferKey<uintptr_t, u64> parentKey(
        reinterpret_cast<uintptr_t>(parentBuffer->GetAddr()), static_cast<u64>(parentBuffer->GetSize()));
    ASSERT_EQ(mgr.UnregisterMemory(parentHandle), HCCL_SUCCESS);
    (void)localIpcRmaBufferMgr->Del(parentKey);

    EXPECT_EQ(mgr.UnregisterMemory(childHandle), HCCL_E_NOT_FOUND);
}

// 父+子集注册 → 先解注册子(alias) → 再解注册父
TEST_F(HccsRegedMemMgrTest, ut_HccsRegedMemMgr_When_ParentChild_Expect_UnregisterChildFirst)
{
    MOCKER_CPP(&hccl::LocalIpcRmaBuffer::Init).stubs().will(returnValue(HCCL_SUCCESS));

    hccl::HcclIpAddress localIp;
    ASSERT_EQ(localIp.SetReadableAddress("127.0.0.1"), HCCL_SUCCESS);
    hccl::NetDevContext netCtx;
    ASSERT_EQ(netCtx.Init(NicType::DEVICE_NIC_TYPE, 0, 0, localIp), HCCL_SUCCESS);

    HccsRegedMemMgr mgr(reinterpret_cast<HcclNetDevCtx>(&netCtx));
    auto localIpcRmaBufferMgr = netCtx.GetlocalIpcRmaBufferMgr();

    HcommMem mem0;
    mem0.type = CommMemType::COMM_MEM_TYPE_DEVICE;
    mem0.addr = (void*)0x3000;
    mem0.size = 8192;
    void* h0 = nullptr;
    ASSERT_EQ(mgr.RegisterMemory(&mem0, "parent", &h0), HCCL_SUCCESS);
    ASSERT_NE(h0, nullptr);

    auto* parentBuf = static_cast<hccl::LocalIpcRmaBuffer*>(h0);
    hccl::BufferKey<uintptr_t, u64> parentKey(
        reinterpret_cast<uintptr_t>(parentBuf->GetAddr()), static_cast<u64>(parentBuf->GetSize()));
    EXPECT_TRUE(localIpcRmaBufferMgr->Find(parentKey).first);
    EXPECT_EQ(GetRef(*localIpcRmaBufferMgr, parentKey), 1u);

    // 子集注册（应创建alias buffer）
    HcommMem mem1;
    mem1.type = CommMemType::COMM_MEM_TYPE_DEVICE;
    mem1.addr = (void*)0x3000;
    mem1.size = 1024;
    void* h1 = nullptr;
    EXPECT_EQ(mgr.RegisterMemory(&mem1, "child", &h1), HCCL_SUCCESS);
    EXPECT_NE(h1, h0);
    EXPECT_EQ(GetRef(*localIpcRmaBufferMgr, parentKey), 2u);

    // 解注册子（ref 2→1）
    EXPECT_EQ(mgr.UnregisterMemory(h1), HCCL_SUCCESS);
    EXPECT_TRUE(localIpcRmaBufferMgr->Find(parentKey).first);
    EXPECT_EQ(GetRef(*localIpcRmaBufferMgr, parentKey), 1u);

    // 解注册父（ref 1→0）
    EXPECT_EQ(mgr.UnregisterMemory(h0), HCCL_SUCCESS);
    EXPECT_FALSE(localIpcRmaBufferMgr->Find(parentKey).first);
    EXPECT_EQ(GetRef(*localIpcRmaBufferMgr, parentKey), 0u);
}

// 多次注册同一范围，各自解注册
TEST_F(HccsRegedMemMgrTest, ut_HccsRegedMemMgr_When_MultipleSameRange_Expect_AllSuccess)
{
    MOCKER_CPP(&hccl::LocalIpcRmaBuffer::Init).stubs().will(returnValue(HCCL_SUCCESS));

    hccl::HcclIpAddress localIp;
    ASSERT_EQ(localIp.SetReadableAddress("127.0.0.1"), HCCL_SUCCESS);
    hccl::NetDevContext netCtx;
    ASSERT_EQ(netCtx.Init(NicType::DEVICE_NIC_TYPE, 0, 0, localIp), HCCL_SUCCESS);

    HccsRegedMemMgr mgr(reinterpret_cast<HcclNetDevCtx>(&netCtx));
    auto localIpcRmaBufferMgr = netCtx.GetlocalIpcRmaBufferMgr();

    HcommMem mem;
    mem.type = CommMemType::COMM_MEM_TYPE_DEVICE;
    mem.addr = (void*)0x8000;
    mem.size = 4096;

    void *h1 = nullptr, *h2 = nullptr, *h3 = nullptr;
    EXPECT_EQ(mgr.RegisterMemory(&mem, "t1", &h1), HCCL_SUCCESS);
    auto* parentBuf = static_cast<hccl::LocalIpcRmaBuffer*>(h1);
    hccl::BufferKey<uintptr_t, u64> parentKey(
        reinterpret_cast<uintptr_t>(parentBuf->GetAddr()), static_cast<u64>(parentBuf->GetSize()));
    EXPECT_EQ(GetRef(*localIpcRmaBufferMgr, parentKey), 1u);

    EXPECT_EQ(mgr.RegisterMemory(&mem, "t2", &h2), HCCL_SUCCESS);
    EXPECT_NE(h2, h1);
    EXPECT_EQ(GetRef(*localIpcRmaBufferMgr, parentKey), 2u);

    EXPECT_EQ(mgr.RegisterMemory(&mem, "t3", &h3), HCCL_SUCCESS);
    EXPECT_NE(h3, h1);
    EXPECT_EQ(GetRef(*localIpcRmaBufferMgr, parentKey), 3u);

    EXPECT_EQ(mgr.UnregisterMemory(h3), HCCL_SUCCESS);
    EXPECT_EQ(GetRef(*localIpcRmaBufferMgr, parentKey), 2u);
    EXPECT_EQ(mgr.UnregisterMemory(h2), HCCL_SUCCESS);
    EXPECT_EQ(GetRef(*localIpcRmaBufferMgr, parentKey), 1u);
    EXPECT_EQ(mgr.UnregisterMemory(h1), HCCL_SUCCESS);
    EXPECT_EQ(GetRef(*localIpcRmaBufferMgr, parentKey), 0u);
}

TEST_F(HccsRegedMemMgrTest, Ut_MemoryExport_When_MemHandleUnregistered_Expect_NotFound)
{
    hccl::HcclIpAddress localIp;
    ASSERT_EQ(localIp.SetReadableAddress("127.0.0.1"), HCCL_SUCCESS);
    hccl::NetDevContext netCtx;
    ASSERT_EQ(netCtx.Init(NicType::DEVICE_NIC_TYPE, 0, 0, localIp), HCCL_SUCCESS);

    HccsRegedMemMgr mgr(reinterpret_cast<HcclNetDevCtx>(&netCtx));
    EndpointDesc endpointDesc{};
    auto localIpcRmaBuffer = std::make_shared<hccl::LocalIpcRmaBuffer>(
        reinterpret_cast<HcclNetDevCtx>(&netCtx), reinterpret_cast<void*>(0xD1000ULL), 4096U, hccl::RmaMemType::DEVICE);
    void* memHandle = localIpcRmaBuffer.get();

    mgr.allRegisteredBuffers_.emplace_back(localIpcRmaBuffer, false);
    mgr.allRegisteredBuffers_.clear();

    void* memDesc = nullptr;
    uint32_t memDescLen = 0;
    EXPECT_EQ(mgr.MemoryExport(endpointDesc, memHandle, &memDesc, &memDescLen), HCCL_E_NOT_FOUND);
    EXPECT_EQ(memDesc, nullptr);
    EXPECT_EQ(memDescLen, 0U);
}

// 父注销后（软删除、对象被别名保活）：MemoryExport 拒绝父句柄，别名句柄仍通过活跃条目校验
TEST_F(HccsRegedMemMgrTest, ut_HccsRegedMemMgr_When_ExportSoftDeletedParent_Expect_NotFound)
{
    MOCKER_CPP(&hccl::LocalIpcRmaBuffer::Init).stubs().will(returnValue(HCCL_SUCCESS));

    hccl::HcclIpAddress localIp;
    ASSERT_EQ(localIp.SetReadableAddress("127.0.0.1"), HCCL_SUCCESS);
    hccl::NetDevContext netCtx;
    ASSERT_EQ(netCtx.Init(NicType::DEVICE_NIC_TYPE, 0, 0, localIp), HCCL_SUCCESS);

    HccsRegedMemMgr mgr(reinterpret_cast<HcclNetDevCtx>(&netCtx));

    HcommMem mem0;
    mem0.type = CommMemType::COMM_MEM_TYPE_DEVICE;
    mem0.addr = (void*)0x1A000;
    mem0.size = 4096;
    void* parentHandle = nullptr;
    ASSERT_EQ(mgr.RegisterMemory(&mem0, "parent", &parentHandle), HCCL_SUCCESS);
    auto* parentBuf = static_cast<hccl::LocalIpcRmaBuffer*>(parentHandle);

    HcommMem mem1;
    mem1.type = CommMemType::COMM_MEM_TYPE_DEVICE;
    mem1.addr = (void*)0x1A000;
    mem1.size = 512;
    void* childHandle = nullptr;
    ASSERT_EQ(mgr.RegisterMemory(&mem1, "child", &childHandle), HCCL_SUCCESS);

    // 父先注销：记录软删除，父对象由别名保活
    ASSERT_EQ(mgr.UnregisterMemory(parentHandle), HCCL_SUCCESS);
    auto itParent
        = std::find_if(mgr.allRegisteredBuffers_.begin(), mgr.allRegisteredBuffers_.end(), [parentBuf](const auto& e) {
              return e.first.get() == parentBuf;
          });
    ASSERT_NE(itParent, mgr.allRegisteredBuffers_.end());
    EXPECT_TRUE(itParent->second);

    // 软删除的父句柄不得再导出
    EndpointDesc endpointDesc{};
    void* memDesc = nullptr;
    uint32_t memDescLen = 0;
    EXPECT_EQ(mgr.MemoryExport(endpointDesc, parentHandle, &memDesc, &memDescLen), HCCL_E_NOT_FOUND);
    EXPECT_EQ(memDesc, nullptr);
    EXPECT_EQ(memDescLen, 0U);

    // 别名条目仍活跃，可通过导出入口的活跃条目校验（UT 的 DTO 桩返回空，导出本身以其它错误码结束）
    hccl::LocalIpcRmaBuffer* outBuffer = nullptr;
    EXPECT_EQ(mgr.ValidateMemExportHandle(childHandle, mgr.allRegisteredBuffers_, outBuffer), HCCL_SUCCESS);
    EXPECT_EQ(outBuffer, static_cast<hccl::LocalIpcRmaBuffer*>(childHandle));

    // 收尾：别名注销后父 key 归零，父条目一并回收
    EXPECT_EQ(mgr.UnregisterMemory(childHandle), HCCL_SUCCESS);
    EXPECT_TRUE(mgr.allRegisteredBuffers_.empty());
}

// 父+子集注册 → 先解注册父(soft-delete) → 验证handlesRecords_和allRegisteredBuffers_状态 → 再解注册子
TEST_F(HccsRegedMemMgrTest, ut_HccsRegedMemMgr_When_UnregisterParentFirst_Expect_ParentSoftDeleted)
{
    MOCKER_CPP(&hccl::LocalIpcRmaBuffer::Init).stubs().will(returnValue(HCCL_SUCCESS));

    hccl::HcclIpAddress localIp;
    ASSERT_EQ(localIp.SetReadableAddress("127.0.0.1"), HCCL_SUCCESS);
    hccl::NetDevContext netCtx;
    ASSERT_EQ(netCtx.Init(NicType::DEVICE_NIC_TYPE, 0, 0, localIp), HCCL_SUCCESS);

    HccsRegedMemMgr mgr(reinterpret_cast<HcclNetDevCtx>(&netCtx));
    auto localIpcRmaBufferMgr = netCtx.GetlocalIpcRmaBufferMgr();

    HcommMem mem0;
    mem0.type = CommMemType::COMM_MEM_TYPE_DEVICE;
    mem0.addr = (void*)0x7000;
    mem0.size = 4096;
    void* parentHandle = nullptr;
    ASSERT_EQ(mgr.RegisterMemory(&mem0, "parent", &parentHandle), HCCL_SUCCESS);
    auto* parentBuf = static_cast<hccl::LocalIpcRmaBuffer*>(parentHandle);
    hccl::BufferKey<uintptr_t, u64> parentKey(
        reinterpret_cast<uintptr_t>(parentBuf->GetAddr()), static_cast<u64>(parentBuf->GetSize()));
    EXPECT_EQ(GetRef(*localIpcRmaBufferMgr, parentKey), 1u);
    EXPECT_EQ(mgr.handlesRecords_.size(), 1u);

    // 子集注册（alias）
    HcommMem mem1;
    mem1.type = CommMemType::COMM_MEM_TYPE_DEVICE;
    mem1.addr = (void*)0x7000;
    mem1.size = 512;
    void* childHandle = nullptr;
    EXPECT_EQ(mgr.RegisterMemory(&mem1, "child", &childHandle), HCCL_SUCCESS);
    EXPECT_NE(childHandle, parentHandle);
    EXPECT_EQ(GetRef(*localIpcRmaBufferMgr, parentKey), 2u);
    EXPECT_EQ(mgr.handlesRecords_.size(), 2u);
    EXPECT_EQ(mgr.allRegisteredBuffers_.size(), 2u);

    // 先解注册父（ref 2→1，IsInTree=true，父标记为soft-deleted）
    EXPECT_EQ(mgr.UnregisterMemory(parentHandle), HCCL_SUCCESS);
    EXPECT_TRUE(localIpcRmaBufferMgr->Find(parentKey).first);
    EXPECT_EQ(GetRef(*localIpcRmaBufferMgr, parentKey), 1u);

    // 验证：handlesRecords_中已移除父，但allRegisteredBuffers_中父标记为soft-deleted
    EXPECT_EQ(mgr.handlesRecords_.size(), 1u);
    EXPECT_EQ(mgr.allRegisteredBuffers_.size(), 2u);

    auto itParent
        = std::find_if(mgr.allRegisteredBuffers_.begin(), mgr.allRegisteredBuffers_.end(), [parentBuf](const auto& e) {
              return e.first.get() == parentBuf;
          });
    ASSERT_NE(itParent, mgr.allRegisteredBuffers_.end());
    EXPECT_TRUE(itParent->second);
    std::weak_ptr<hccl::LocalIpcRmaBuffer> parentWeak = itParent->first;

    auto itChild = std::find_if(
        mgr.allRegisteredBuffers_.begin(), mgr.allRegisteredBuffers_.end(), [childHandle](const auto& e) {
            return e.first.get() == childHandle;
        });
    ASSERT_NE(itChild, mgr.allRegisteredBuffers_.end());
    EXPECT_FALSE(itChild->second);

    // 再解注册子（ref 1→0，tree entry removed，子从allRegisteredBuffers_擦除）
    EXPECT_EQ(mgr.UnregisterMemory(childHandle), HCCL_SUCCESS);
    EXPECT_FALSE(localIpcRmaBufferMgr->Find(parentKey).first);
    EXPECT_EQ(GetRef(*localIpcRmaBufferMgr, parentKey), 0u);
    EXPECT_EQ(mgr.handlesRecords_.size(), 0u);

    // 验证：子已从allRegisteredBuffers_中移除
    itChild = std::find_if(
        mgr.allRegisteredBuffers_.begin(), mgr.allRegisteredBuffers_.end(), [childHandle](const auto& e) {
            return e.first.get() == childHandle;
        });
    EXPECT_EQ(itChild, mgr.allRegisteredBuffers_.end());

    // 最后一个引用注销时父条目一并回收，父对象析构
    EXPECT_TRUE(mgr.allRegisteredBuffers_.empty());
    EXPECT_TRUE(parentWeak.expired());
    // 重复注销已回收的父/子：活跃条目守卫按指针比对直接 NOT_FOUND，不解引用悬垂句柄
    EXPECT_EQ(mgr.UnregisterMemory(parentHandle), HCCL_E_NOT_FOUND);
    EXPECT_EQ(mgr.UnregisterMemory(childHandle), HCCL_E_NOT_FOUND);
}

// 父与别名分属同 NetDevContext 的两个实例：父先注销、别名在另一实例最后注销，父条目仍应被回收
TEST_F(HccsRegedMemMgrTest, ut_HccsRegedMemMgr_When_ParentFirstAcrossInstances_Expect_ParentReclaimed)
{
    MOCKER_CPP(&hccl::LocalIpcRmaBuffer::Init).stubs().will(returnValue(HCCL_SUCCESS));

    hccl::HcclIpAddress localIp;
    ASSERT_EQ(localIp.SetReadableAddress("127.0.0.1"), HCCL_SUCCESS);
    hccl::NetDevContext netCtx;
    ASSERT_EQ(netCtx.Init(NicType::DEVICE_NIC_TYPE, 0, 0, localIp), HCCL_SUCCESS);

    HccsRegedMemMgr mgrA(reinterpret_cast<HcclNetDevCtx>(&netCtx));
    HccsRegedMemMgr mgrB(reinterpret_cast<HcclNetDevCtx>(&netCtx));
    auto localIpcRmaBufferMgr = netCtx.GetlocalIpcRmaBufferMgr();

    HcommMem mem0;
    mem0.type = CommMemType::COMM_MEM_TYPE_DEVICE;
    mem0.addr = (void*)0x9000;
    mem0.size = 4096;
    void* parentHandle = nullptr;
    ASSERT_EQ(mgrA.RegisterMemory(&mem0, "parent", &parentHandle), HCCL_SUCCESS);
    auto* parentBuf = static_cast<hccl::LocalIpcRmaBuffer*>(parentHandle);
    hccl::BufferKey<uintptr_t, u64> parentKey(
        reinterpret_cast<uintptr_t>(parentBuf->GetAddr()), static_cast<u64>(parentBuf->GetSize()));
    ASSERT_EQ(mgrA.allRegisteredBuffers_.size(), 1u);
    std::weak_ptr<hccl::LocalIpcRmaBuffer> parentWeak = mgrA.allRegisteredBuffers_.front().first;

    // 另一实例注册 P 内子区 → 命中共享树形成 alias
    HcommMem mem1;
    mem1.type = CommMemType::COMM_MEM_TYPE_DEVICE;
    mem1.addr = (void*)0x9000;
    mem1.size = 512;
    void* childHandle = nullptr;
    ASSERT_EQ(mgrB.RegisterMemory(&mem1, "child", &childHandle), HCCL_SUCCESS);
    EXPECT_EQ(GetRef(*localIpcRmaBufferMgr, parentKey), 2u);
    ASSERT_EQ(mgrB.allRegisteredBuffers_.size(), 1u);

    // A 先注销父：A 的记录软删除，对象保活
    ASSERT_EQ(mgrA.UnregisterMemory(parentHandle), HCCL_SUCCESS);
    EXPECT_EQ(GetRef(*localIpcRmaBufferMgr, parentKey), 1u);
    ASSERT_EQ(mgrA.allRegisteredBuffers_.size(), 1u);
    EXPECT_TRUE(mgrA.allRegisteredBuffers_.front().second);
    EXPECT_FALSE(parentWeak.expired());

    // B 注销最后一个别名：应跨实例回收 A 中的软删除父记录
    ASSERT_EQ(mgrB.UnregisterMemory(childHandle), HCCL_SUCCESS);
    EXPECT_FALSE(localIpcRmaBufferMgr->Find(parentKey).first);
    EXPECT_TRUE(mgrB.allRegisteredBuffers_.empty());
    EXPECT_TRUE(mgrA.allRegisteredBuffers_.empty());
    EXPECT_TRUE(parentWeak.expired());
}

// GetAllMemHandles: 空记录 → 注册 → 解注册 → null入参 → 验证句柄数
TEST_F(HccsRegedMemMgrTest, ut_HccsRegedMemMgr_When_GetAllMemHandles_Expect_CorrectCount)
{
    MOCKER_CPP(&hccl::LocalIpcRmaBuffer::Init).stubs().will(returnValue(HCCL_SUCCESS));

    hccl::HcclIpAddress localIp;
    ASSERT_EQ(localIp.SetReadableAddress("127.0.0.1"), HCCL_SUCCESS);
    hccl::NetDevContext netCtx;
    ASSERT_EQ(netCtx.Init(NicType::DEVICE_NIC_TYPE, 0, 0, localIp), HCCL_SUCCESS);

    HccsRegedMemMgr mgr(reinterpret_cast<HcclNetDevCtx>(&netCtx));

    void* handles = nullptr;
    uint32_t count = 99U;
    EXPECT_EQ(mgr.GetAllMemHandles(&handles, &count), HCCL_SUCCESS);
    EXPECT_EQ(count, 0U);
    EXPECT_EQ(handles, nullptr);

    HcommMem mem;
    mem.type = CommMemType::COMM_MEM_TYPE_DEVICE;
    mem.addr = (void*)0x8000;
    mem.size = 4096;
    void* h1 = nullptr;
    ASSERT_EQ(mgr.RegisterMemory(&mem, "t1", &h1), HCCL_SUCCESS);

    EXPECT_EQ(mgr.GetAllMemHandles(&handles, &count), HCCL_SUCCESS);
    EXPECT_EQ(count, 1U);
    EXPECT_NE(handles, nullptr);

    void* h2 = nullptr;
    ASSERT_EQ(mgr.RegisterMemory(&mem, "t2", &h2), HCCL_SUCCESS);

    EXPECT_EQ(mgr.GetAllMemHandles(&handles, &count), HCCL_SUCCESS);
    EXPECT_EQ(count, 2U);

    EXPECT_EQ(mgr.UnregisterMemory(h1), HCCL_SUCCESS);
    EXPECT_EQ(mgr.GetAllMemHandles(&handles, &count), HCCL_SUCCESS);
    EXPECT_EQ(count, 1U);

    EXPECT_EQ(mgr.UnregisterMemory(h2), HCCL_SUCCESS);
    EXPECT_EQ(mgr.GetAllMemHandles(&handles, &count), HCCL_SUCCESS);
    EXPECT_EQ(count, 0U);

    // null 入参
    EXPECT_EQ(mgr.GetAllMemHandles(nullptr, &count), HCCL_E_PTR);
    EXPECT_EQ(mgr.GetAllMemHandles(&handles, nullptr), HCCL_E_PTR);
}

// Init() 期间同区间被其他 endpoint 注册：RegisterMemory 复核后丢弃自建对象，改按别名注册
TEST_F(HccsRegedMemMgrTest, ut_HccsRegedMemMgr_When_RangeRegisteredDuringInit_Expect_AliasFallback)
{
    hccl::HcclIpAddress localIp;
    ASSERT_EQ(localIp.SetReadableAddress("127.0.0.1"), HCCL_SUCCESS);
    hccl::NetDevContext netCtx;
    ASSERT_EQ(netCtx.Init(NicType::DEVICE_NIC_TYPE, 0, 0, localIp), HCCL_SUCCESS);

    HccsRegedMemMgr mgr(reinterpret_cast<HcclNetDevCtx>(&netCtx));
    auto localIpcRmaBufferMgr = netCtx.GetlocalIpcRmaBufferMgr();

    g_seedNetDevCtx = reinterpret_cast<HcclNetDevCtx>(&netCtx);
    g_seedAddr = reinterpret_cast<void*>(0x2B000ULL);
    g_seedSize = 4096U;
    g_seedTree = localIpcRmaBufferMgr.get();
    MOCKER_CPP(&hccl::LocalIpcRmaBuffer::Init).stubs().will(invoke(SeedConcurrentRegistration));

    HcommMem mem{};
    mem.type = CommMemType::COMM_MEM_TYPE_DEVICE;
    mem.addr = g_seedAddr;
    mem.size = 4096U;
    void* handle = nullptr;
    ASSERT_EQ(mgr.RegisterMemory(&mem, "race", &handle), HCCL_SUCCESS);
    ASSERT_NE(handle, nullptr);
    ASSERT_NE(g_seededParent.get(), nullptr);

    // 走别名分支：句柄为新建 alias，共享树中父区 key 保留并发注册方的引用 + 本实例别名各一份
    auto* aliasBuffer = static_cast<hccl::LocalIpcRmaBuffer*>(handle);
    EXPECT_TRUE(aliasBuffer->IsAlias());
    EXPECT_NE(static_cast<void*>(aliasBuffer), static_cast<void*>(g_seededParent.get()));
    hccl::BufferKey<uintptr_t, u64> key(reinterpret_cast<uintptr_t>(g_seedAddr), 4096U);
    EXPECT_TRUE(localIpcRmaBufferMgr->Find(key).first);
    EXPECT_EQ(GetRef(*localIpcRmaBufferMgr, key), 2U);
    EXPECT_EQ(mgr.allRegisteredBuffers_.size(), 1U);

    // 别名注销只减自己的引用，本实例记录清空
    EXPECT_EQ(mgr.UnregisterMemory(handle), HCCL_SUCCESS);
    EXPECT_TRUE(localIpcRmaBufferMgr->Find(key).first);
    EXPECT_EQ(GetRef(*localIpcRmaBufferMgr, key), 1U);
    EXPECT_TRUE(mgr.allRegisteredBuffers_.empty());

    // 收尾：释放并发注册方的引用
    (void)localIpcRmaBufferMgr->Del(key);
    EXPECT_FALSE(localIpcRmaBufferMgr->Find(key).first);
}

namespace {
HcclResult StubRemoteIpcOpenSuccess(hccl::RemoteIpcRmaBuffer* self)
{
    self->isOpened_ = true;
    return HCCL_SUCCESS;
}

HcclResult StubRemoteIpcCloseSuccess(hccl::RemoteIpcRmaBuffer* self)
{
    self->isOpened_ = false;
    return HCCL_SUCCESS;
}

// LocalIpcRmaBuffer::Init 被 mock 后 devAddr 不会被置位，这里按真实序列化格式解析并补齐 devAddr
HcclResult StubRemoteIpcDeserialize(hccl::RemoteIpcRmaBuffer* self, const std::string& msg)
{
    std::istringstream iss(msg);
    iss.seekg(static_cast<std::streamoff>(sizeof(uint8_t)), std::ios::cur);
    iss.read(reinterpret_cast<char*>(&self->addr), sizeof(self->addr));
    iss.read(reinterpret_cast<char*>(&self->size), sizeof(self->size));
    iss.read(reinterpret_cast<char*>(&self->devAddr), sizeof(self->devAddr));
    iss.read(reinterpret_cast<char*>(&self->memType), sizeof(self->memType));
    if (self->devAddr == nullptr) {
        self->devAddr = self->addr;
    }
    return HCCL_SUCCESS;
}

uint32_t gRemoteIpcOpenCallCount = 0;
HcclResult StubRemoteIpcOpenFailSecond(hccl::RemoteIpcRmaBuffer* self)
{
    if (gRemoteIpcOpenCallCount++ == 0U) {
        self->isOpened_ = true;
        return HCCL_SUCCESS;
    }
    return HCCL_E_INTERNAL;
}
} // namespace

TEST_F(HccsRegedMemMgrTest, ut_HccsRegedMemMgr_When_TwoChannelsShareRemoteIpc_Expect_CloseOnlyOnLastRelease)
{
    hccl::HcclIpAddress localIp;
    ASSERT_EQ(localIp.SetReadableAddress("127.0.0.1"), HCCL_SUCCESS);
    hccl::NetDevContext netCtx;
    ASSERT_EQ(netCtx.Init(NicType::DEVICE_NIC_TYPE, 0, 0, localIp), HCCL_SUCCESS);

    HccsRegedMemMgr mgr(reinterpret_cast<HcclNetDevCtx>(&netCtx));
    auto remoteBuf = std::make_shared<hccl::RemoteIpcRmaBuffer>(reinterpret_cast<HcclNetDevCtx>(&netCtx));
    hccl::BufferKey<uintptr_t, u64> key(0x100000ULL, 4096ULL);
    ASSERT_TRUE(mgr.remoteIpcRmaBufferMgr_.Add(key, remoteBuf).second);

    MOCKER_CPP(&hccl::RemoteIpcRmaBuffer::Open).expects(exactly(1)).will(invoke(StubRemoteIpcOpenSuccess));
    MOCKER_CPP(&hccl::RemoteIpcRmaBuffer::Close).expects(exactly(1)).will(invoke(StubRemoteIpcCloseSuccess));

    std::vector<hccl::BufferKey<uintptr_t, u64>> openedKeysA;
    std::vector<hccl::BufferKey<uintptr_t, u64>> openedKeysB;
    ASSERT_EQ(mgr.MemoryOpenRemoteIpc(openedKeysA), HCCL_SUCCESS);
    EXPECT_EQ(GetRef(mgr.remoteIpcRmaBufferMgr_, key), 2u);
    ASSERT_EQ(mgr.MemoryOpenRemoteIpc(openedKeysB), HCCL_SUCCESS);
    EXPECT_EQ(GetRef(mgr.remoteIpcRmaBufferMgr_, key), 3u);

    ASSERT_EQ(mgr.MemoryCloseRemoteIpc(openedKeysA), HCCL_SUCCESS);
    EXPECT_EQ(GetRef(mgr.remoteIpcRmaBufferMgr_, key), 2u);
    EXPECT_EQ(mgr.remoteIpcOpenRefs_.size(), 1u);

    ASSERT_EQ(mgr.MemoryCloseRemoteIpc(openedKeysB), HCCL_SUCCESS);
    EXPECT_EQ(GetRef(mgr.remoteIpcRmaBufferMgr_, key), 1u);
    EXPECT_TRUE(mgr.remoteIpcOpenRefs_.empty());
}

// 共享上下文缓存失效时按实际树改绑；上下文缺失时跨实例回收直接返回，无记录时导出枚举为空
TEST_F(HccsRegedMemMgrTest, ut_HccsRegedMemMgr_When_SharedCtxStale_Expect_RebindOnDemand)
{
    hccl::HcclIpAddress localIp;
    ASSERT_EQ(localIp.SetReadableAddress("127.0.0.1"), HCCL_SUCCESS);
    hccl::NetDevContext netCtx;
    ASSERT_EQ(netCtx.Init(NicType::DEVICE_NIC_TYPE, 0, 0, localIp), HCCL_SUCCESS);

    HccsRegedMemMgr mgr(reinterpret_cast<HcclNetDevCtx>(&netCtx));
    ASSERT_NE(mgr.sharedCtx_.get(), nullptr);

    // 模拟缓存指向已被并发首建替换掉的旧树：置空后任意入口都应改绑到当前树并重新登记
    mgr.sharedCtx_ = nullptr;
    HcommMemGrantInfo grantInfo{};
    grantInfo.sdid = 0U;
    grantInfo.pid = 0;
    EXPECT_EQ(mgr.MemoryGrant(&grantInfo), HCCL_SUCCESS);
    EXPECT_NE(mgr.sharedCtx_.get(), nullptr);

    // 上下文缺失时跨实例回收不遍历实例列表，直接返回空保活引用
    mgr.sharedCtx_ = nullptr;
    auto keepAlive = mgr.ReclaimSoftDeletedParentEntriesOfPeers(nullptr, nullptr);
    EXPECT_EQ(keepAlive.get(), nullptr);

    // 无注册记录时导出枚举为空
    std::vector<HcclMemEx> localVec;
    EXPECT_EQ(mgr.GetLocalIpcRmaBufferEx(localVec), HCCL_SUCCESS);
    EXPECT_TRUE(localVec.empty());
    EXPECT_NE(mgr.sharedCtx_.get(), nullptr);
}

// 共享上下文改绑：缓存指向另一棵树的旧 ctx 时，应先从旧 ctx 实例列表摘除本实例再登记到当前树
TEST_F(HccsRegedMemMgrTest, ut_HccsRegedMemMgr_When_SharedCtxSwitched_Expect_UnregisterFromOldCtx)
{
    MOCKER_CPP(&hccl::LocalIpcRmaBuffer::Init).stubs().will(returnValue(HCCL_SUCCESS));

    hccl::HcclIpAddress localIp;
    ASSERT_EQ(localIp.SetReadableAddress("127.0.0.1"), HCCL_SUCCESS);
    hccl::NetDevContext netCtxA;
    hccl::NetDevContext netCtxB;
    ASSERT_EQ(netCtxA.Init(NicType::DEVICE_NIC_TYPE, 0, 0, localIp), HCCL_SUCCESS);
    ASSERT_EQ(netCtxB.Init(NicType::DEVICE_NIC_TYPE, 0, 0, localIp), HCCL_SUCCESS);

    HccsRegedMemMgr mgrA(reinterpret_cast<HcclNetDevCtx>(&netCtxA));
    HccsRegedMemMgr mgrB(reinterpret_cast<HcclNetDevCtx>(&netCtxB));
    auto ctxA = mgrA.sharedCtx_;
    auto ctxB = mgrB.sharedCtx_;
    ASSERT_NE(ctxA.get(), nullptr);
    ASSERT_NE(ctxB.get(), nullptr);
    ASSERT_NE(ctxA.get(), ctxB.get());

    auto ContainsMgr = [](const std::shared_ptr<HccsSharedTreeCtx>& ctx, HccsRegedMemMgr* mgr) {
        return std::find(ctx->mgrs.begin(), ctx->mgrs.end(), mgr) != ctx->mgrs.end();
    };

    // 模拟改绑前状态：本实例仍登记在旧上下文实例列表中
    ctxB->mgrs.push_back(&mgrA);
    EXPECT_TRUE(ContainsMgr(ctxB, &mgrA));

    // 伪造“本实例缓存指向另一棵树的旧上下文”
    mgrA.sharedCtx_ = ctxB;
    HcommMem mem{};
    mem.type = CommMemType::COMM_MEM_TYPE_DEVICE;
    mem.addr = reinterpret_cast<void*>(0x2C000ULL);
    mem.size = 4096U;
    void* handle = nullptr;
    ASSERT_EQ(mgrA.RegisterMemory(&mem, "rebind", &handle), HCCL_SUCCESS);

    // 改绑后：旧 ctx 实例列表不再包含本实例，新 ctx 恰好一条（登记前去重）
    EXPECT_FALSE(ContainsMgr(ctxB, &mgrA));
    EXPECT_TRUE(ContainsMgr(ctxA, &mgrA));
    EXPECT_EQ(std::count(ctxA->mgrs.begin(), ctxA->mgrs.end(), &mgrA), 1);

    // 仍绑定旧 ctx 的实例执行一次跨实例回收，不应遍历/解引用已改绑的 mgrA
    HcommMem memParent{};
    memParent.type = CommMemType::COMM_MEM_TYPE_DEVICE;
    memParent.addr = reinterpret_cast<void*>(0x2D000ULL);
    memParent.size = 4096U;
    void* parentB = nullptr;
    ASSERT_EQ(mgrB.RegisterMemory(&memParent, "parentB", &parentB), HCCL_SUCCESS);

    HcommMem memAlias{};
    memAlias.type = CommMemType::COMM_MEM_TYPE_DEVICE;
    memAlias.addr = reinterpret_cast<void*>(0x2D000ULL);
    memAlias.size = 512U;
    void* aliasB = nullptr;
    ASSERT_EQ(mgrB.RegisterMemory(&memAlias, "aliasB", &aliasB), HCCL_SUCCESS);

    ASSERT_EQ(mgrB.UnregisterMemory(parentB), HCCL_SUCCESS);
    ASSERT_EQ(mgrB.UnregisterMemory(aliasB), HCCL_SUCCESS);
    EXPECT_TRUE(mgrB.allRegisteredBuffers_.empty());

    EXPECT_EQ(mgrA.UnregisterMemory(handle), HCCL_SUCCESS);
}

TEST_F(HccsRegedMemMgrTest, ut_HccsRegedMemMgr_When_ChannelAImportedBeforeB_Expect_ACloseNotReleaseBMem)
{
    hccl::HcclIpAddress localIp;
    ASSERT_EQ(localIp.SetReadableAddress("127.0.0.1"), HCCL_SUCCESS);
    hccl::NetDevContext netCtx;
    ASSERT_EQ(netCtx.Init(NicType::DEVICE_NIC_TYPE, 0, 0, localIp), HCCL_SUCCESS);

    HccsRegedMemMgr mgr(reinterpret_cast<HcclNetDevCtx>(&netCtx));
    auto remoteBufX = std::make_shared<hccl::RemoteIpcRmaBuffer>(reinterpret_cast<HcclNetDevCtx>(&netCtx));
    auto remoteBufY = std::make_shared<hccl::RemoteIpcRmaBuffer>(reinterpret_cast<HcclNetDevCtx>(&netCtx));
    hccl::BufferKey<uintptr_t, u64> keyX(0x100000ULL, 4096ULL);
    hccl::BufferKey<uintptr_t, u64> keyY(0x200000ULL, 4096ULL);
    ASSERT_TRUE(mgr.remoteIpcRmaBufferMgr_.Add(keyX, remoteBufX).second);

    MOCKER_CPP(&hccl::RemoteIpcRmaBuffer::Open).expects(exactly(2)).will(invoke(StubRemoteIpcOpenSuccess));
    MOCKER_CPP(&hccl::RemoteIpcRmaBuffer::Close).expects(exactly(2)).will(invoke(StubRemoteIpcCloseSuccess));

    std::vector<hccl::BufferKey<uintptr_t, u64>> openedKeysA;
    std::vector<hccl::BufferKey<uintptr_t, u64>> openedKeysB;
    ASSERT_EQ(mgr.MemoryOpenRemoteIpc(openedKeysA), HCCL_SUCCESS);
    ASSERT_EQ(openedKeysA.size(), 1u);

    ASSERT_TRUE(mgr.remoteIpcRmaBufferMgr_.Add(keyY, remoteBufY).second);
    ASSERT_EQ(mgr.MemoryOpenRemoteIpc(openedKeysB), HCCL_SUCCESS);
    ASSERT_EQ(openedKeysB.size(), 2u);
    EXPECT_EQ(GetRef(mgr.remoteIpcRmaBufferMgr_, keyY), 2u);

    ASSERT_EQ(mgr.MemoryCloseRemoteIpc(openedKeysA), HCCL_SUCCESS);
    EXPECT_EQ(GetRef(mgr.remoteIpcRmaBufferMgr_, keyX), 2u);
    EXPECT_EQ(GetRef(mgr.remoteIpcRmaBufferMgr_, keyY), 2u);
    EXPECT_EQ(mgr.remoteIpcOpenRefs_.size(), 2u);

    ASSERT_EQ(mgr.MemoryCloseRemoteIpc(openedKeysB), HCCL_SUCCESS);
    EXPECT_EQ(GetRef(mgr.remoteIpcRmaBufferMgr_, keyX), 1u);
    EXPECT_EQ(GetRef(mgr.remoteIpcRmaBufferMgr_, keyY), 1u);
    EXPECT_TRUE(mgr.remoteIpcOpenRefs_.empty());
}

TEST_F(HccsRegedMemMgrTest, ut_HccsRegedMemMgr_When_RemoteIpcOpenFails_Expect_RollbackReference)
{
    hccl::HcclIpAddress localIp;
    ASSERT_EQ(localIp.SetReadableAddress("127.0.0.1"), HCCL_SUCCESS);
    hccl::NetDevContext netCtx;
    ASSERT_EQ(netCtx.Init(NicType::DEVICE_NIC_TYPE, 0, 0, localIp), HCCL_SUCCESS);

    HccsRegedMemMgr mgr(reinterpret_cast<HcclNetDevCtx>(&netCtx));
    auto remoteBuf = std::make_shared<hccl::RemoteIpcRmaBuffer>(reinterpret_cast<HcclNetDevCtx>(&netCtx));
    hccl::BufferKey<uintptr_t, u64> key(0x200000ULL, 4096ULL);
    std::vector<hccl::BufferKey<uintptr_t, u64>> openedKeys;
    ASSERT_TRUE(mgr.remoteIpcRmaBufferMgr_.Add(key, remoteBuf).second);

    MOCKER_CPP(&hccl::RemoteIpcRmaBuffer::Open).stubs().will(returnValue(HCCL_E_INTERNAL));
    MOCKER_CPP(&hccl::RemoteIpcRmaBuffer::Close).expects(exactly(0));

    EXPECT_EQ(mgr.MemoryOpenRemoteIpc(openedKeys), HCCL_E_INTERNAL);
    EXPECT_EQ(GetRef(mgr.remoteIpcRmaBufferMgr_, key), 1u);
    EXPECT_TRUE(mgr.remoteIpcOpenRefs_.empty());
}

TEST_F(HccsRegedMemMgrTest, ut_HccsRegedMemMgr_When_SecondOpenFails_Expect_RollbackFirstOpened)
{
    hccl::HcclIpAddress localIp;
    ASSERT_EQ(localIp.SetReadableAddress("127.0.0.1"), HCCL_SUCCESS);
    hccl::NetDevContext netCtx;
    ASSERT_EQ(netCtx.Init(NicType::DEVICE_NIC_TYPE, 0, 0, localIp), HCCL_SUCCESS);

    HccsRegedMemMgr mgr(reinterpret_cast<HcclNetDevCtx>(&netCtx));
    hccl::BufferKey<uintptr_t, u64> key1(0x300000ULL, 4096ULL);
    hccl::BufferKey<uintptr_t, u64> key2(0x400000ULL, 4096ULL);
    std::vector<hccl::BufferKey<uintptr_t, u64>> openedKeys;
    ASSERT_TRUE(mgr.remoteIpcRmaBufferMgr_
                    .Add(key1, std::make_shared<hccl::RemoteIpcRmaBuffer>(reinterpret_cast<HcclNetDevCtx>(&netCtx)))
                    .second);
    ASSERT_TRUE(mgr.remoteIpcRmaBufferMgr_
                    .Add(key2, std::make_shared<hccl::RemoteIpcRmaBuffer>(reinterpret_cast<HcclNetDevCtx>(&netCtx)))
                    .second);

    gRemoteIpcOpenCallCount = 0;
    MOCKER_CPP(&hccl::RemoteIpcRmaBuffer::Open).stubs().will(invoke(StubRemoteIpcOpenFailSecond));
    MOCKER_CPP(&hccl::RemoteIpcRmaBuffer::Close).expects(exactly(1)).will(invoke(StubRemoteIpcCloseSuccess));

    EXPECT_EQ(mgr.MemoryOpenRemoteIpc(openedKeys), HCCL_E_INTERNAL);
    EXPECT_EQ(GetRef(mgr.remoteIpcRmaBufferMgr_, key1), 1u);
    EXPECT_EQ(GetRef(mgr.remoteIpcRmaBufferMgr_, key2), 1u);
    EXPECT_TRUE(mgr.remoteIpcOpenRefs_.empty());
}

TEST_F(HccsRegedMemMgrTest, ut_HccsRegedMemMgr_When_ImportSameRangeTwice_Expect_ReferenceIncreased)
{
    MOCKER_CPP(&hccl::LocalIpcRmaBuffer::Init).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&hccl::RemoteIpcRmaBuffer::Deserialize).stubs().will(invoke(StubRemoteIpcDeserialize));

    hccl::HcclIpAddress localIp;
    ASSERT_EQ(localIp.SetReadableAddress("127.0.0.1"), HCCL_SUCCESS);
    hccl::NetDevContext netCtx;
    ASSERT_EQ(netCtx.Init(NicType::DEVICE_NIC_TYPE, 0, 0, localIp), HCCL_SUCCESS);

    HccsRegedMemMgr mgr(reinterpret_cast<HcclNetDevCtx>(&netCtx));
    HcommMem mem{};
    mem.type = CommMemType::COMM_MEM_TYPE_DEVICE;
    mem.addr = reinterpret_cast<void*>(0x500000ULL);
    mem.size = 4096U;
    void* handle = nullptr;
    ASSERT_EQ(mgr.RegisterMemory(&mem, "imp", &handle), HCCL_SUCCESS);

    EndpointDesc endpointDesc{};
    void* memDesc = nullptr;
    uint32_t descLen = 0;
    ASSERT_EQ(mgr.MemoryExport(endpointDesc, handle, &memDesc, &descLen), HCCL_SUCCESS);
    ASSERT_NE(memDesc, nullptr);

    HcommMem outMem1{};
    ASSERT_EQ(mgr.MemoryImport(memDesc, descLen, &outMem1), HCCL_SUCCESS);
    hccl::BufferKey<uintptr_t, u64> key(reinterpret_cast<uintptr_t>(outMem1.addr), static_cast<u64>(outMem1.size));
    EXPECT_EQ(GetRef(mgr.remoteIpcRmaBufferMgr_, key), 1u);

    HcommMem outMem2{};
    ASSERT_EQ(mgr.MemoryImport(memDesc, descLen, &outMem2), HCCL_SUCCESS);
    EXPECT_EQ(GetRef(mgr.remoteIpcRmaBufferMgr_, key), 2u);
    EXPECT_EQ(outMem2.addr, outMem1.addr);
    EXPECT_EQ(outMem2.size, outMem1.size);

    ASSERT_EQ(mgr.MemoryUnimport(memDesc, descLen), HCCL_SUCCESS);
    EXPECT_EQ(GetRef(mgr.remoteIpcRmaBufferMgr_, key), 1u);
    ASSERT_EQ(mgr.MemoryUnimport(memDesc, descLen), HCCL_SUCCESS);
    EXPECT_EQ(GetRef(mgr.remoteIpcRmaBufferMgr_, key), 0u);
    EXPECT_EQ(mgr.MemoryUnimport(memDesc, descLen), HCCL_E_NOT_FOUND);
}

TEST_F(HccsRegedMemMgrTest, ut_HccsRegedMemMgr_When_UnimportBeforeLastClose_Expect_CloseOnLastRelease)
{
    MOCKER_CPP(&hccl::LocalIpcRmaBuffer::Init).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&hccl::RemoteIpcRmaBuffer::Deserialize).stubs().will(invoke(StubRemoteIpcDeserialize));

    hccl::HcclIpAddress localIp;
    ASSERT_EQ(localIp.SetReadableAddress("127.0.0.1"), HCCL_SUCCESS);
    hccl::NetDevContext netCtx;
    ASSERT_EQ(netCtx.Init(NicType::DEVICE_NIC_TYPE, 0, 0, localIp), HCCL_SUCCESS);

    HccsRegedMemMgr mgr(reinterpret_cast<HcclNetDevCtx>(&netCtx));
    HcommMem mem{};
    mem.type = CommMemType::COMM_MEM_TYPE_DEVICE;
    mem.addr = reinterpret_cast<void*>(0x600000ULL);
    mem.size = 4096U;
    void* handle = nullptr;
    ASSERT_EQ(mgr.RegisterMemory(&mem, "unimp", &handle), HCCL_SUCCESS);

    EndpointDesc endpointDesc{};
    void* memDesc = nullptr;
    uint32_t descLen = 0;
    ASSERT_EQ(mgr.MemoryExport(endpointDesc, handle, &memDesc, &descLen), HCCL_SUCCESS);

    HcommMem outMem{};
    ASSERT_EQ(mgr.MemoryImport(memDesc, descLen, &outMem), HCCL_SUCCESS);
    hccl::BufferKey<uintptr_t, u64> key(reinterpret_cast<uintptr_t>(outMem.addr), static_cast<u64>(outMem.size));

    MOCKER_CPP(&hccl::RemoteIpcRmaBuffer::Open).expects(exactly(1)).will(invoke(StubRemoteIpcOpenSuccess));
    MOCKER_CPP(&hccl::RemoteIpcRmaBuffer::Close).expects(exactly(1)).will(invoke(StubRemoteIpcCloseSuccess));

    std::vector<hccl::BufferKey<uintptr_t, u64>> openedKeys;
    ASSERT_EQ(mgr.MemoryOpenRemoteIpc(openedKeys), HCCL_SUCCESS);
    ASSERT_EQ(mgr.MemoryOpenRemoteIpc(openedKeys), HCCL_SUCCESS);
    EXPECT_EQ(GetRef(mgr.remoteIpcRmaBufferMgr_, key), 3u);

    ASSERT_EQ(mgr.MemoryUnimport(memDesc, descLen), HCCL_SUCCESS);
    EXPECT_EQ(GetRef(mgr.remoteIpcRmaBufferMgr_, key), 2u);

    ASSERT_EQ(mgr.MemoryCloseRemoteIpc(openedKeys), HCCL_SUCCESS);
    EXPECT_EQ(GetRef(mgr.remoteIpcRmaBufferMgr_, key), 1u);
    EXPECT_EQ(mgr.remoteIpcOpenRefs_.size(), 1u);

    ASSERT_EQ(mgr.MemoryCloseRemoteIpc(openedKeys), HCCL_SUCCESS);
    EXPECT_EQ(GetRef(mgr.remoteIpcRmaBufferMgr_, key), 0u);
    EXPECT_TRUE(mgr.remoteIpcOpenRefs_.empty());
}

TEST_F(HccsRegedMemMgrTest, ut_HccsRegedMemMgr_When_OverUnimportThenReimport_Expect_CloseNotCorruptNewImport)
{
    MOCKER_CPP(&hccl::LocalIpcRmaBuffer::Init).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&hccl::RemoteIpcRmaBuffer::Deserialize).stubs().will(invoke(StubRemoteIpcDeserialize));

    hccl::HcclIpAddress localIp;
    ASSERT_EQ(localIp.SetReadableAddress("127.0.0.1"), HCCL_SUCCESS);
    hccl::NetDevContext netCtx;
    ASSERT_EQ(netCtx.Init(NicType::DEVICE_NIC_TYPE, 0, 0, localIp), HCCL_SUCCESS);

    HccsRegedMemMgr mgr(reinterpret_cast<HcclNetDevCtx>(&netCtx));
    HcommMem mem{};
    mem.type = CommMemType::COMM_MEM_TYPE_DEVICE;
    mem.addr = reinterpret_cast<void*>(0x700000ULL);
    mem.size = 4096U;
    void* handle = nullptr;
    ASSERT_EQ(mgr.RegisterMemory(&mem, "rebind", &handle), HCCL_SUCCESS);

    EndpointDesc endpointDesc{};
    void* memDesc = nullptr;
    uint32_t descLen = 0;
    ASSERT_EQ(mgr.MemoryExport(endpointDesc, handle, &memDesc, &descLen), HCCL_SUCCESS);

    HcommMem outMem{};
    ASSERT_EQ(mgr.MemoryImport(memDesc, descLen, &outMem), HCCL_SUCCESS);
    ASSERT_EQ(mgr.MemoryImport(memDesc, descLen, &outMem), HCCL_SUCCESS);
    hccl::BufferKey<uintptr_t, u64> key(reinterpret_cast<uintptr_t>(outMem.addr), static_cast<u64>(outMem.size));

    MOCKER_CPP(&hccl::RemoteIpcRmaBuffer::Open).expects(exactly(1)).will(invoke(StubRemoteIpcOpenSuccess));
    MOCKER_CPP(&hccl::RemoteIpcRmaBuffer::Close).expects(exactly(1)).will(invoke(StubRemoteIpcCloseSuccess));

    std::vector<hccl::BufferKey<uintptr_t, u64>> openedKeys;
    ASSERT_EQ(mgr.MemoryOpenRemoteIpc(openedKeys), HCCL_SUCCESS);
    ASSERT_EQ(mgr.MemoryOpenRemoteIpc(openedKeys), HCCL_SUCCESS);
    EXPECT_EQ(GetRef(mgr.remoteIpcRmaBufferMgr_, key), 4u);

    for (uint32_t i = 0; i < 4U; ++i) {
        ASSERT_EQ(mgr.MemoryUnimport(memDesc, descLen), HCCL_SUCCESS);
    }
    EXPECT_EQ(GetRef(mgr.remoteIpcRmaBufferMgr_, key), 0u);
    EXPECT_EQ(mgr.MemoryUnimport(memDesc, descLen), HCCL_E_NOT_FOUND);
    EXPECT_EQ(mgr.remoteIpcOpenRefs_.size(), 1u);

    HcommMem reimported{};
    ASSERT_EQ(mgr.MemoryImport(memDesc, descLen, &reimported), HCCL_SUCCESS);
    EXPECT_EQ(GetRef(mgr.remoteIpcRmaBufferMgr_, key), 1u);

    ASSERT_EQ(mgr.MemoryCloseRemoteIpc(openedKeys), HCCL_SUCCESS);
    EXPECT_EQ(GetRef(mgr.remoteIpcRmaBufferMgr_, key), 1u);
    ASSERT_EQ(mgr.MemoryCloseRemoteIpc(openedKeys), HCCL_SUCCESS);
    EXPECT_EQ(GetRef(mgr.remoteIpcRmaBufferMgr_, key), 1u);
    EXPECT_TRUE(mgr.remoteIpcOpenRefs_.empty());

    ASSERT_EQ(mgr.MemoryUnimport(memDesc, descLen), HCCL_SUCCESS);
    EXPECT_EQ(GetRef(mgr.remoteIpcRmaBufferMgr_, key), 0u);
    EXPECT_EQ(mgr.MemoryUnimport(memDesc, descLen), HCCL_E_NOT_FOUND);
}

// netDevCtx_ 为空时 GetAllMemHandles 不得访问空指针，返回空列表
TEST_F(HccsRegedMemMgrTest, ut_HccsRegedMemMgr_When_NetDevCtxNull_Expect_GetAllMemHandlesSafe)
{
    HccsRegedMemMgr mgr(nullptr);

    void* handles = reinterpret_cast<void*>(0x1);
    uint32_t count = 99U;
    EXPECT_EQ(mgr.GetAllMemHandles(&handles, &count), HCCL_SUCCESS);
    EXPECT_EQ(count, 0U);
    EXPECT_EQ(handles, nullptr);
}

// 并发探针：三路并发——mgr 注册/注销（持 sharedCtx->mu）与 legacy 直写共享树（不经
// sharedCtx->mu，模拟 hccl_mem.cc / transport_ipc_mem.cc）同时对 GetLocalIpcRmaBufferEx
// 与 GetAllMemHandles 发起枚举；在 ASAN 下校验快照遍历与锁内读取不出现悬垂/迭代器失效。
TEST_F(HccsRegedMemMgrTest, ut_HccsRegedMemMgr_When_ConcurrentRegisterAndEnumerate_Expect_NoCrash)
{
    MOCKER_CPP(&hccl::LocalIpcRmaBuffer::Init).stubs().will(returnValue(HCCL_SUCCESS));

    hccl::HcclIpAddress localIp;
    ASSERT_EQ(localIp.SetReadableAddress("127.0.0.1"), HCCL_SUCCESS);
    hccl::NetDevContext netCtx;
    ASSERT_EQ(netCtx.Init(NicType::DEVICE_NIC_TYPE, 0, 0, localIp), HCCL_SUCCESS);

    auto legacyTree = netCtx.GetlocalIpcRmaBufferMgr();
    ASSERT_NE(legacyTree, nullptr);

    HccsRegedMemMgr mgr(reinterpret_cast<HcclNetDevCtx>(&netCtx));

    constexpr int kIterations = 200;
    std::atomic<bool> start{false};
    std::atomic<int> failures{0};

    // 1) mgr 路径写者：RegisterMemory / UnregisterMemory（持 sharedCtx->mu）
    std::thread writer([&]() {
        while (!start.load()) {
        }
        for (int i = 0; i < kIterations; ++i) {
            HcommMem mem{};
            mem.type = CommMemType::COMM_MEM_TYPE_DEVICE;
            mem.addr
                = reinterpret_cast<void*>(static_cast<uintptr_t>(0x100000UL + static_cast<uintptr_t>(i) * 0x1000UL));
            mem.size = 0x1000;
            void* handle = nullptr;
            if (mgr.RegisterMemory(&mem, "concurrent", &handle) != HCCL_SUCCESS) {
                failures.fetch_add(1);
                continue;
            }
            if (mgr.UnregisterMemory(handle) != HCCL_SUCCESS) {
                failures.fetch_add(1);
            }
        }
    });

    // 2) legacy 路径写者：直接对共享树 Add/Del，不持 sharedCtx->mu（GetLocalIpcRmaBufferEx
    //    的 ForEach 快照必须能扛住这类并发写，否则裸迭代会迭代器失效）
    std::thread legacyWriter([&]() {
        while (!start.load()) {
        }
        for (int i = 0; i < kIterations; ++i) {
            const uintptr_t addr = 0x80000000UL + static_cast<uintptr_t>(i) * 0x2000UL;
            constexpr u64 kLegacySize = 0x1000;
            hccl::BufferKey<uintptr_t, u64> key(addr, kLegacySize);
            std::shared_ptr<hccl::LocalIpcRmaBuffer> buf;
            try {
                buf = std::make_shared<hccl::LocalIpcRmaBuffer>(
                    reinterpret_cast<HcclNetDevCtx>(&netCtx), reinterpret_cast<void*>(addr), kLegacySize,
                    hccl::RmaMemType::DEVICE);
            } catch (...) {
                failures.fetch_add(1);
                continue;
            }
            if (!legacyTree->AddWithoutCheck(key, buf).second) {
                failures.fetch_add(1);
                continue;
            }
            try {
                (void)legacyTree->Del(key);
            } catch (...) {
                failures.fetch_add(1);
            }
        }
    });

    // 3) 读者：GetAllMemHandles 校验 count 与 handles 的一致性，并并发遍历共享树
    std::thread reader([&]() {
        while (!start.load()) {
        }
        for (int i = 0; i < kIterations; ++i) {
            void* handles = nullptr;
            uint32_t count = 0U;
            if (mgr.GetAllMemHandles(&handles, &count) != HCCL_SUCCESS) {
                failures.fetch_add(1);
                continue;
            }
            if ((count == 0U) != (handles == nullptr)) {
                failures.fetch_add(1);
            }
            std::vector<HcclMemEx> localVec;
            if (mgr.GetLocalIpcRmaBufferEx(localVec) != HCCL_SUCCESS) {
                failures.fetch_add(1);
            }
        }
    });

    start.store(true);
    writer.join();
    legacyWriter.join();
    reader.join();
    EXPECT_EQ(failures.load(), 0);
}
