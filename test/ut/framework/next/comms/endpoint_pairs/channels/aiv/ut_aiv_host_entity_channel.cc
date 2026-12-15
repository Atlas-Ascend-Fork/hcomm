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
#include "mockcpp/mockcpp.hpp"
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <vector>
#include "aiv_channel_entity.h"
#include "hccl/hccl_channel.h"
#include "adapter_rts_common.h"
#include "orion_adapter_rts.h"
#include "acl/acl_rt.h"

using namespace hcomm;

namespace {
uint32_t g_mallocCount = 0;

aclError StubAclrtMallocWithCfg(void** devPtr, size_t size, aclrtMemMallocPolicy, aclrtMallocConfig*)
{
    if (devPtr == nullptr) {
        return ACL_ERROR_RT_PARAM_INVALID;
    }
    *devPtr = std::malloc(size);
    if (*devPtr == nullptr) {
        return ACL_ERROR_RT_MEMORY_ALLOCATION;
    }
    ++g_mallocCount;
    return ACL_SUCCESS;
}

aclError StubAclrtFree(void* devPtr)
{
    std::free(devPtr);
    return ACL_SUCCESS;
}

HcclResult StubHrtMemcpyReal(void* dst, uint64_t dstMax, const void* src, uint64_t count, Hccl::tagRtMemcpyKind)
{
    if (dst != nullptr && src != nullptr && dstMax >= count) {
        (void)std::memcpy(dst, src, static_cast<size_t>(count));
    }
    return HCCL_SUCCESS;
}

// AIV 实体数据源桩：由用例控制就绪状态、容量与实体内容。
class FakeAivHostEntitySource : public IAivHostEntitySource {
public:
    bool ready{true};
    uint32_t localNum{2};
    uint32_t remoteNum{1};
    uint32_t sqNum{1};
    uint32_t cqNum{0};

    bool IsChannelReady() override { return ready; }

    HcclResult
    GetHostEntityCapacity(uint32_t& localBufferNum, uint32_t& remoteBufferNum, uint32_t& sq, uint32_t& cq) override
    {
        localBufferNum = localNum;
        remoteBufferNum = remoteNum;
        sq = sqNum;
        cq = cqNum;
        return HCCL_SUCCESS;
    }

    HcclResult BuildHostEntity(
        ChannelEntity& hostEntity, std::vector<RegedBufferEntity>& locBufList,
        std::vector<RegedBufferEntity>& rmtBufList, std::vector<SqContext>& sqList,
        std::vector<CqContext>& cqList) override
    {
        hostEntity = ChannelEntity{};
        hostEntity.abiHeader.version = HCCL_CHANNEL_VERSION;
        hostEntity.abiHeader.magicWord = HCCL_CHANNEL_MAGIC_WORD;
        hostEntity.abiHeader.size = static_cast<uint32_t>(sizeof(ChannelEntity));
        hostEntity.engine = COMM_ENGINE_AIV;
        hostEntity.protocol = COMM_PROTOCOL_ROCE;
        // AIV 模式不使用 notify
        hostEntity.localNotifyNum = 0;
        hostEntity.remoteNotifyNum = 0;

        locBufList.assign(localNum, RegedBufferEntity{});
        for (uint32_t i = 0; i < localNum; ++i) {
            locBufList[i].type = REGED_BUFFER_RMA;
            locBufList[i].bufferInfo.rma.addr = 0x1000ULL + i;
            locBufList[i].bufferInfo.rma.size = 0x100ULL;
            locBufList[i].bufferInfo.rma.protectionInfo.type = PROTECTION_TYPE_ROCE;
            locBufList[i].bufferInfo.rma.protectionInfo.memInfo.roce.lkey = 0xAA00U + i;
        }

        rmtBufList.assign(remoteNum, RegedBufferEntity{});
        for (uint32_t i = 0; i < remoteNum; ++i) {
            rmtBufList[i].type = REGED_BUFFER_RMA;
            rmtBufList[i].bufferInfo.rma.addr = 0x2000ULL + i;
            rmtBufList[i].bufferInfo.rma.size = 0x100ULL;
            rmtBufList[i].bufferInfo.rma.protectionInfo.type = PROTECTION_TYPE_ROCE;
            rmtBufList[i].bufferInfo.rma.protectionInfo.memInfo.roce.rkey = 0xBB00U + i;
        }

        sqList.assign(sqNum, SqContext{});
        for (uint32_t i = 0; i < sqNum; ++i) {
            sqList[i].type = SQ_CONTEXT_TYPE_ROCE;
            sqList[i].contextInfo.roceSq.sqVa = 0x3000ULL + i;
            sqList[i].contextInfo.roceSq.headAddr = 0x3100ULL + i;
            sqList[i].contextInfo.roceSq.tailAddr = 0x3200ULL + i;
            sqList[i].contextInfo.roceSq.dbHwVa = 0x3300ULL + i;
            sqList[i].contextInfo.roceSq.qpn = 0x10U + i;
            sqList[i].contextInfo.roceSq.wqeSize = 64U;
            sqList[i].contextInfo.roceSq.depth = 512U;
            sqList[i].contextInfo.roceSq.sl = 3U;
        }

        cqList.assign(cqNum, CqContext{});

        hostEntity.localBufferNum = localNum;
        hostEntity.remoteBufferNum = remoteNum;
        hostEntity.sqNum = sqNum;
        hostEntity.cqNum = cqNum;
        hostEntity.localBufferAddr = locBufList.empty() ? nullptr : locBufList.data();
        hostEntity.remoteBufferAddr = rmtBufList.empty() ? nullptr : rmtBufList.data();
        hostEntity.sqContextAddr = sqList.empty() ? nullptr : sqList.data();
        hostEntity.cqContextAddr = cqList.empty() ? nullptr : cqList.data();
        return HCCL_SUCCESS;
    }
};
} // namespace

class AivHostEntityChannelTest : public testing::Test {
protected:
    void SetUp() override
    {
        g_mallocCount = 0;
        MOCKER(hrtGetDeviceType).stubs().will(invoke(+[](DevType& t) -> HcclResult {
            t = DevType::DEV_TYPE_910B;
            return HCCL_SUCCESS;
        }));
        MOCKER(hrtGetDevice).stubs().will(returnValue(HCCL_SUCCESS));
        MOCKER(aclrtMallocWithCfg).stubs().will(invoke(StubAclrtMallocWithCfg));
        MOCKER(aclrtFree).stubs().will(invoke(StubAclrtFree));
        using HrtMemcpyType = HcclResult (*)(void*, uint64_t, const void*, uint64_t, Hccl::tagRtMemcpyKind);
        MOCKER((Hccl::HrtMemcpy)).stubs().will(invoke(static_cast<HrtMemcpyType>(StubHrtMemcpyReal)));
    }

    void TearDown() override { GlobalMockObject::verify(); }
};

TEST_F(AivHostEntityChannelTest, Ut_PreAlloc_When_NullPtr_Returns_E_PTR)
{
    FakeAivHostEntitySource source;
    AivHostEntityChannelEntity entity(source);
    EXPECT_EQ(entity.PreAllocChannelEntityToDevice(nullptr, 0U), HCCL_E_PTR);
}

TEST_F(AivHostEntityChannelTest, Ut_PreAlloc_When_Normal_Returns_DevicePtr_And_Cached)
{
    FakeAivHostEntitySource source;
    AivHostEntityChannelEntity entity(source);

    void* firstPtr = nullptr;
    EXPECT_EQ(entity.PreAllocChannelEntityToDevice(&firstPtr, 0U), HCCL_SUCCESS);
    EXPECT_NE(firstPtr, nullptr);
    EXPECT_EQ(g_mallocCount, 1U);

    // 重复预分配应复用已有 slab，不重新申请设备内存
    void* secondPtr = nullptr;
    EXPECT_EQ(entity.PreAllocChannelEntityToDevice(&secondPtr, 0U), HCCL_SUCCESS);
    EXPECT_EQ(secondPtr, firstPtr);
    EXPECT_EQ(g_mallocCount, 1U);

    entity.ReleaseDeviceEntitySlab();
}

TEST_F(AivHostEntityChannelTest, Ut_Fill_When_NotPreAllocated_Returns_E_INTERNAL)
{
    FakeAivHostEntitySource source;
    AivHostEntityChannelEntity entity(source);
    EXPECT_EQ(entity.FillChannelEntityToDevice(), HCCL_E_INTERNAL);
}

TEST_F(AivHostEntityChannelTest, Ut_Fill_When_ChannelNotReady_Returns_E_INTERNAL)
{
    FakeAivHostEntitySource source;
    source.ready = false;
    AivHostEntityChannelEntity entity(source);

    void* devPtr = nullptr;
    ASSERT_EQ(entity.PreAllocChannelEntityToDevice(&devPtr, 0U), HCCL_SUCCESS);
    EXPECT_EQ(entity.FillChannelEntityToDevice(), HCCL_E_INTERNAL);

    entity.ReleaseDeviceEntitySlab();
}

TEST_F(AivHostEntityChannelTest, Ut_Fill_When_Ready_FillsEntityAndArrays)
{
    FakeAivHostEntitySource source;
    AivHostEntityChannelEntity entity(source);

    void* devPtr = nullptr;
    ASSERT_EQ(entity.PreAllocChannelEntityToDevice(&devPtr, 0U), HCCL_SUCCESS);
    ASSERT_EQ(entity.FillChannelEntityToDevice(), HCCL_SUCCESS);

    auto* devEntity = reinterpret_cast<ChannelEntity*>(devPtr);
    ASSERT_NE(devEntity, nullptr);
    EXPECT_EQ(devEntity->abiHeader.magicWord, HCCL_CHANNEL_MAGIC_WORD);
    EXPECT_EQ(devEntity->abiHeader.version, HCCL_CHANNEL_VERSION);
    EXPECT_EQ(devEntity->abiHeader.size, static_cast<uint32_t>(sizeof(ChannelEntity)));
    EXPECT_EQ(devEntity->engine, COMM_ENGINE_AIV);
    EXPECT_EQ(devEntity->protocol, COMM_PROTOCOL_ROCE);
    // AIV 模式不需要 notify
    EXPECT_EQ(devEntity->localNotifyNum, 0U);
    EXPECT_EQ(devEntity->remoteNotifyNum, 0U);
    EXPECT_EQ(devEntity->localNotifyAddr, nullptr);
    EXPECT_EQ(devEntity->remoteNotifyAddr, nullptr);

    ASSERT_EQ(devEntity->localBufferNum, 2U);
    ASSERT_NE(devEntity->localBufferAddr, nullptr);
    EXPECT_EQ(devEntity->localBufferAddr[1].type, REGED_BUFFER_RMA);
    EXPECT_EQ(devEntity->localBufferAddr[1].bufferInfo.rma.addr, 0x1001ULL);
    EXPECT_EQ(devEntity->localBufferAddr[1].bufferInfo.rma.size, 0x100ULL);
    EXPECT_EQ(devEntity->localBufferAddr[1].bufferInfo.rma.protectionInfo.memInfo.roce.lkey, 0xAA01U);

    ASSERT_EQ(devEntity->remoteBufferNum, 1U);
    ASSERT_NE(devEntity->remoteBufferAddr, nullptr);
    EXPECT_EQ(devEntity->remoteBufferAddr[0].bufferInfo.rma.addr, 0x2000ULL);
    EXPECT_EQ(devEntity->remoteBufferAddr[0].bufferInfo.rma.protectionInfo.memInfo.roce.rkey, 0xBB00U);

    ASSERT_EQ(devEntity->sqNum, 1U);
    ASSERT_NE(devEntity->sqContextAddr, nullptr);
    EXPECT_EQ(devEntity->sqContextAddr[0].type, SQ_CONTEXT_TYPE_ROCE);
    EXPECT_EQ(devEntity->sqContextAddr[0].contextInfo.roceSq.sqVa, 0x3000ULL);
    EXPECT_EQ(devEntity->sqContextAddr[0].contextInfo.roceSq.qpn, 0x10U);
    EXPECT_EQ(devEntity->sqContextAddr[0].contextInfo.roceSq.depth, 512U);
    EXPECT_EQ(devEntity->sqContextAddr[0].contextInfo.roceSq.sl, 3U);

    EXPECT_EQ(devEntity->cqNum, 0U);
    EXPECT_EQ(devEntity->cqContextAddr, nullptr);

    entity.ReleaseDeviceEntitySlab();
}

TEST_F(AivHostEntityChannelTest, Ut_Fill_When_NoBuffers_Returns_Success_WithNullArrays)
{
    FakeAivHostEntitySource source;
    source.localNum = 0;
    source.remoteNum = 0;
    source.sqNum = 0;
    source.cqNum = 0;
    AivHostEntityChannelEntity entity(source);

    void* devPtr = nullptr;
    ASSERT_EQ(entity.PreAllocChannelEntityToDevice(&devPtr, 0U), HCCL_SUCCESS);
    ASSERT_EQ(entity.FillChannelEntityToDevice(), HCCL_SUCCESS);

    auto* devEntity = reinterpret_cast<ChannelEntity*>(devPtr);
    EXPECT_EQ(devEntity->localBufferNum, 0U);
    EXPECT_EQ(devEntity->localBufferAddr, nullptr);
    EXPECT_EQ(devEntity->remoteBufferAddr, nullptr);
    EXPECT_EQ(devEntity->sqContextAddr, nullptr);
    EXPECT_EQ(devEntity->cqContextAddr, nullptr);

    entity.ReleaseDeviceEntitySlab();
}

// 预分配后容量增长（如 UpdateMemInfo 追加内存）时，Fill 应拒绝写入不足的 slab
TEST_F(AivHostEntityChannelTest, Ut_Fill_When_CapacityGrownAfterPreAlloc_Returns_E_INTERNAL)
{
    FakeAivHostEntitySource source;
    source.localNum = 1;
    AivHostEntityChannelEntity entity(source);

    void* devPtr = nullptr;
    ASSERT_EQ(entity.PreAllocChannelEntityToDevice(&devPtr, 0U), HCCL_SUCCESS);

    source.localNum = 3;
    EXPECT_EQ(entity.FillChannelEntityToDevice(), HCCL_E_INTERNAL);

    entity.ReleaseDeviceEntitySlab();
}

TEST_F(AivHostEntityChannelTest, Ut_Build_When_Ready_Returns_DevicePtr_And_Reuses)
{
    FakeAivHostEntitySource source;
    AivHostEntityChannelEntity entity(source);

    void* firstPtr = nullptr;
    ASSERT_EQ(entity.BuildChannelEntityToDevice(&firstPtr), HCCL_SUCCESS);
    EXPECT_NE(firstPtr, nullptr);
    EXPECT_EQ(g_mallocCount, 1U);

    auto* devEntity = reinterpret_cast<ChannelEntity*>(firstPtr);
    EXPECT_EQ(devEntity->engine, COMM_ENGINE_AIV);
    EXPECT_EQ(devEntity->sqNum, 1U);

    // 预分配 + Fill 成功后调用方会置就绪；此后 Build 应复用实体，不重新分配 slab
    entity.ReleaseDeviceEntitySlab();
    g_mallocCount = 0;
    void* preAllocPtr = nullptr;
    ASSERT_EQ(entity.PreAllocChannelEntityToDevice(&preAllocPtr, 0U), HCCL_SUCCESS);
    ASSERT_EQ(entity.FillChannelEntityToDevice(), HCCL_SUCCESS);
    entity.SetDeviceEntityReady();

    void* reusedPtr = nullptr;
    ASSERT_EQ(entity.BuildChannelEntityToDevice(&reusedPtr), HCCL_SUCCESS);
    EXPECT_EQ(reusedPtr, preAllocPtr);
    EXPECT_EQ(g_mallocCount, 1U);

    entity.ReleaseDeviceEntitySlab();
}
