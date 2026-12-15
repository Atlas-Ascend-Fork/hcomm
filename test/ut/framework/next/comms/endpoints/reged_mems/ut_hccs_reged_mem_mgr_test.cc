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
#include <sstream>
#include <string>

#include "hccl_network.h"
#include "local_ipc_rma_buffer.h"

#define private public
#include "hccs_reged_mem_mgr.h"
#undef private

using namespace hcomm;

class HccsRegedMemMgrTest : public testing::Test {
protected:
    void TearDown() override { GlobalMockObject::verify(); }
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
