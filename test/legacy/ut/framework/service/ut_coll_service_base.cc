/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gtest/gtest.h"
#include <mockcpp/mokc.h>
#include <mockcpp/mockcpp.hpp>

#define private public
#define protected public

#include "coll_service_ai_cpu_impl.h"
#include "communicator_impl.h"
#include "mem_transport_manager.h"
#include "base_config_legacy.h"
#include "ub_mem_transport.h"
#include "internal_exception.h"
#include "null_ptr_exception.h"

#undef protected
#undef private

#include "orion_adapter_rts.h"

#include <cstring>
#include <memory>
#include <vector>

using namespace Hccl;

namespace {
struct HrtMemcpyCall {
    void* dst{nullptr};
    uint64_t destMax{0};
    uint64_t count{0};
    Hccl::rtMemcpyKind_t kind{};
    float value{0.0f};
};

std::vector<HrtMemcpyCall> g_hrtMemcpyCalls;
u32 g_hrtMemcpyCallCount = 0;
u32 g_hrtMemcpyFailAtCall = 0;
u32 g_hrtFreeCallCount = 0;

HcclResult CaptureHrtMemcpy(void* dst, uint64_t destMax, const void* src, uint64_t count, Hccl::rtMemcpyKind_t kind)
{
    ++g_hrtMemcpyCallCount;
    HrtMemcpyCall call;
    call.dst = dst;
    call.destMax = destMax;
    call.count = count;
    call.kind = kind;
    // 仅 H2D 拷贝的源地址是 host 内存；D2H 拷贝的源地址是假设备地址，不能解引用
    if (kind == Hccl::rtMemcpyKind_t::RT_MEMCPY_HOST_TO_DEVICE && src != nullptr && count >= sizeof(float)) {
        std::memcpy(&call.value, src, sizeof(float));
    }
    g_hrtMemcpyCalls.push_back(call);
    if (g_hrtMemcpyFailAtCall != 0 && g_hrtMemcpyCallCount == g_hrtMemcpyFailAtCall) {
        return HcclResult::HCCL_E_RUNTIME;
    }
    return HcclResult::HCCL_SUCCESS;
}

HcclResult CaptureHrtFree(void* /* devPtr */)
{
    ++g_hrtFreeCallCount;
    return HcclResult::HCCL_SUCCESS;
}
} // namespace

class CollServiceBaseTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "CollServiceBaseTest SetUP" << std::endl; }

    static void TearDownTestCase() { std::cout << "CollServiceBaseTest TearDown" << std::endl; }

    virtual void SetUp()
    {
        std::cout << "A Test case in CollServiceBaseTest SetUp" << std::endl;
        g_hrtMemcpyCalls.clear();
        g_hrtMemcpyCallCount = 0;
        g_hrtMemcpyFailAtCall = 0;
        g_hrtFreeCallCount = 0;
        // 初始化memTransportManager
        comm.InitMemTransportManager();
        // 向transport map添加transport
        unique_ptr<UbMemTransport> transportOpbase
            = make_unique<UbMemTransport>(locRes, attr, linkData, fakeSocket, rdmaHandle, locCntRes, isRecvFirst);
        comm.memTransportManager->opTagOpbasedMap[linkData] = std::move(transportOpbase);
        comm.memTransportManager->newOpbasedTransports[linkData] = 0;
        unique_ptr<UbMemTransport> transportOffload
            = make_unique<UbMemTransport>(locRes, attr, linkData, fakeSocket, rdmaHandle, locCntRes, isRecvFirst);
        comm.memTransportManager->opTagOffloadMap[opTag][linkData] = std::move(transportOffload);
        comm.memTransportManager->newOffloadTransports[opTag][linkData] = 0;

        // 打桩环境变量超时时间
        EnvSocketConfig envSocketConfig;
        EnvSocketConfig& fakeEnvSocketConfig = envSocketConfig;
        fakeEnvSocketConfig.linkTimeOut = CfgField<s32>{"HCCL_CONNECT_TIMEOUT", s32(1), Str2T<s32>};
        fakeEnvSocketConfig.linkTimeOut.isParsed = true;
        MOCKER_CPP(&EnvConfig::GetSocketConfig).stubs().will(returnValue(fakeEnvSocketConfig));
    }

    virtual void TearDown()
    {
        std::cout << "A Test case in CollServiceBaseTest TearDown" << std::endl;
        GlobalMockObject::verify();
    }

    CommunicatorImpl comm;
    std::string opTag = "test_tag";
    BasePortType portType{PortDeploymentType::DEV_NET, ConnectProtoType::UB};
    LinkData linkData{portType, 0, 1, 0, 1};
    BaseMemTransport::CommonLocRes locRes;
    BaseMemTransport::Attribution attr;
    BaseMemTransport::LocCntNotifyRes locCntRes;
    IpAddress ipAddress{"1.0.0.0"};
    Socket fakeSocket{nullptr, ipAddress, 100, ipAddress, "tag", SocketRole::SERVER, NicType::DEVICE_NIC_TYPE};
    RdmaHandle rdmaHandle = (void*)0x100;
    bool isRecvFirst = false;
};

TEST_F(CollServiceBaseTest, Ut_WaitOpbasedTransportReady_When_TransportReady_Expect_NoException)
{
    CollServiceAiCpuImpl collService(&comm);
    MOCKER_CPP(&MemTransportManager::IsAllOpbasedTransportReady).stubs().will(returnValue(true));

    EXPECT_NO_THROW(collService.WaitOpbasedTransportReady());
}

TEST_F(CollServiceBaseTest, Ut_WaitOpbasedTransportReady_When_Timeout_Expect_Exception)
{
    CollServiceAiCpuImpl collService(&comm);
    MOCKER_CPP(&MemTransportManager::IsAllOpbasedTransportReady).stubs().will(returnValue(false));

    EXPECT_THROW(collService.WaitOpbasedTransportReady(), InternalException);
}

TEST_F(CollServiceBaseTest, Ut_WaitOffloadTransportReady_When_TransportReady_Expect_NoException)
{
    CollServiceAiCpuImpl collService(&comm);
    MOCKER_CPP(&MemTransportManager::IsAllOffloadTransportReady).stubs().with(mockcpp::any()).will(returnValue(true));

    EXPECT_NO_THROW(collService.WaitOffloadTransportReady(opTag));
}

TEST_F(CollServiceBaseTest, Ut_WaitOffloadTransportReady_When_Timeout_Expect_Exception)
{
    CollServiceAiCpuImpl collService(&comm);
    MOCKER_CPP(&MemTransportManager::IsAllOffloadTransportReady).stubs().with(mockcpp::any()).will(returnValue(false));

    EXPECT_THROW(collService.WaitOffloadTransportReady(opTag), InternalException);
}

// 覆盖 RegisterCclLocRmaBuffer中comm 为空的空指针分支
TEST_F(CollServiceBaseTest, Ut_RegisterCclLocRmaBuffer_When_CommNull_Expect_NullPtrException)
{
    CollServiceAiCpuImpl collService(nullptr);

    EXPECT_THROW(collService.RegisterCclLocRmaBuffer(), NullPtrException);
}

// 覆盖 RegisterCclLocRmaBuffer中comm->GetRankGraph() 为空的空指针分支
TEST_F(CollServiceBaseTest, Ut_RegisterCclLocRmaBuffer_When_RankGraphNull_Expect_NullPtrException)
{
    comm.rankGraph = nullptr;
    comm.rankSize = 2; // 避免 rankSize==1 提前返回，确保走到 GetRankGraph 判空分支
    CollServiceAiCpuImpl collService(&comm);

    EXPECT_THROW(collService.RegisterCclLocRmaBuffer(), NullPtrException);
}

// 覆盖 RegisterCclLocRmaBuffer中comm->GetRankGraph()->GetPeer(myRank) 返回空的空指针分支
TEST_F(CollServiceBaseTest, Ut_RegisterCclLocRmaBuffer_When_MyselfNull_Expect_NullPtrException)
{
    // 构造 rankGraph 但不登记myRank对应的 peer，使 GetPeer 返回 nullptr
    comm.myRank = 0;
    comm.rankGraph = std::make_shared<RankGraph>(comm.GetMyRank());
    comm.rankSize = 2; // 避免 rankSize==1 提前返回

    CollServiceAiCpuImpl collService(&comm);

    EXPECT_THROW(collService.RegisterCclLocRmaBuffer(), NullPtrException);
}

// 覆盖 SaveMirrorDfxOpInfo 中 counterBuf 为空时重新申请计数内存的分支
TEST_F(CollServiceBaseTest, Ut_SaveMirrorDfxOpInfo_When_CounterBufNull_Expect_Alloc)
{
    CollServiceAiCpuImpl collService(&comm);
    comm.InitMirrorTaskManager();
    comm.currentCollOperator = std::make_unique<CollOperator>();
    comm.currentCollOperator->opTag = "test_tag";

    void* fakeDevAddr = reinterpret_cast<void*>(0x1000);
    constexpr uintptr_t fakeAddrValue = 0x1000;
    g_hrtMemcpyCalls.clear();
    MOCKER(HrtMalloc)
        .expects(once())
        .with(mockcpp::eq(static_cast<u64>(12)), mockcpp::any(), outBound(fakeDevAddr))
        .will(returnValue(HcclResult::HCCL_SUCCESS));
    MOCKER(HrtMemcpy).stubs().will(invoke(CaptureHrtMemcpy));
    MOCKER(HrtFree).expects(once()).with(mockcpp::any()).will(returnValue(HcclResult::HCCL_SUCCESS));

    collService.counterBuf = nullptr;
    EXPECT_NO_THROW(collService.SaveMirrorDfxOpInfo());
    ASSERT_NE(collService.counterBuf, nullptr);
    EXPECT_EQ(collService.counterBuf->GetAddr(), fakeAddrValue);

    // 校验三段计数器初始化拷贝的地址、长度、方向和初始值
    ASSERT_EQ(g_hrtMemcpyCalls.size(), 3U);
    EXPECT_EQ(g_hrtMemcpyCalls[0].dst, reinterpret_cast<void*>(fakeAddrValue));
    EXPECT_EQ(g_hrtMemcpyCalls[1].dst, reinterpret_cast<void*>(fakeAddrValue + 4));
    EXPECT_EQ(g_hrtMemcpyCalls[2].dst, reinterpret_cast<void*>(fakeAddrValue + 8));
    for (const auto& call : g_hrtMemcpyCalls) {
        EXPECT_EQ(call.destMax, 4U);
        EXPECT_EQ(call.count, 4U);
        EXPECT_EQ(call.kind, Hccl::rtMemcpyKind_t::RT_MEMCPY_HOST_TO_DEVICE);
    }
    EXPECT_FLOAT_EQ(g_hrtMemcpyCalls[0].value, 1.0F);
    EXPECT_FLOAT_EQ(g_hrtMemcpyCalls[1].value, 0.0F);
    EXPECT_FLOAT_EQ(g_hrtMemcpyCalls[2].value, 0.0F);

    // 校验写入 dfxOpInfo 的 head/tail 计数器地址偏移
    auto dfxOpInfo = comm.GetMirrorTaskManager().GetCurrDfxOpInfo();
    ASSERT_NE(dfxOpInfo, nullptr);
    EXPECT_EQ(dfxOpInfo->headOpCounterAddr_, fakeAddrValue + 4);
    EXPECT_EQ(dfxOpInfo->tailOpCounterAddr_, fakeAddrValue + 8);
}

// 覆盖计数器内存初始化中 HrtMemcpy 失败的回滚与恢复后重试路径
TEST_F(CollServiceBaseTest, Ut_SaveMirrorDfxOpInfo_When_HrtMemcpyFail_Expect_InternalAndRetry)
{
    comm.InitMirrorTaskManager();
    comm.currentCollOperator = std::make_unique<CollOperator>();
    comm.currentCollOperator->opTag = "test_tag";

    void* fakeDevAddr = reinterpret_cast<void*>(0x1000);
    constexpr uintptr_t fakeAddrValue = 0x1000;
    MOCKER(HrtMalloc)
        .stubs()
        .with(mockcpp::eq(static_cast<u64>(12)), mockcpp::any(), outBound(fakeDevAddr))
        .will(returnValue(HcclResult::HCCL_SUCCESS));
    MOCKER(HrtMemcpy).stubs().will(invoke(CaptureHrtMemcpy));
    MOCKER(HrtFree).stubs().with(mockcpp::any()).will(invoke(CaptureHrtFree));

    const u32 failAtCalls[] = {2U, 3U};
    for (u32 failAtCall : failAtCalls) {
        CollServiceAiCpuImpl collService(&comm);
        collService.counterBuf = nullptr;

        g_hrtMemcpyCallCount = 0;
        g_hrtMemcpyFailAtCall = failAtCall;
        g_hrtFreeCallCount = 0;
        EXPECT_THROW(collService.SaveMirrorDfxOpInfo(), InternalException);
        EXPECT_EQ(collService.counterBuf, nullptr);
        EXPECT_EQ(g_hrtMemcpyCallCount, failAtCall);
        EXPECT_EQ(g_hrtFreeCallCount, 1U);

        // HrtMemcpy 恢复成功后，再次调用应重新分配计数器内存
        g_hrtMemcpyCallCount = 0;
        g_hrtMemcpyFailAtCall = 0;
        EXPECT_NO_THROW(collService.SaveMirrorDfxOpInfo());
        ASSERT_NE(collService.counterBuf, nullptr);
        EXPECT_EQ(collService.counterBuf->GetAddr(), fakeAddrValue);
        EXPECT_EQ(g_hrtMemcpyCallCount, 3U);
        EXPECT_EQ(g_hrtFreeCallCount, 1U);
    }
}
