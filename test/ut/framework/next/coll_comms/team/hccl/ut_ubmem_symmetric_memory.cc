/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "mockcpp/mockcpp.hpp"
#include "coll_comm.h"

#define private public
#include "ubmem_symmetric_memory.h"
#include "ubmem_symmetric_memory_agent.h"
#undef private
#include "hcomm_team.h"
#include "hcomm_team_mgr.h"

namespace hccl {
namespace {

    constexpr size_t TEST_GRANULARITY = 0x1000U;
    constexpr uint64_t TEST_STRIDE = 0x4000U;
    constexpr uintptr_t TEST_WINDOW_BASE = 0x100000U;
    constexpr uintptr_t TEST_DEVICE_WINDOW = 0x200000U;

    std::vector<std::vector<uint8_t>> g_recvFrames;
    size_t g_recvFrameIndex = 0U;
    uint32_t g_mapMemCallCount = 0U;
    std::vector<void*> g_boundBaseVas;
    std::vector<size_t> g_boundUserSizes;
    std::vector<CommMem> g_boundFirstMemberMems;

    struct SymmetricVaInitMockData {
        size_t freeHbmSize{std::numeric_limits<size_t>::max()};
        size_t totalHbmSize{std::numeric_limits<size_t>::max()};
        int32_t deviceId{0};
        size_t granularity{TEST_GRANULARITY};
        void* heapBase{reinterpret_cast<void*>(TEST_WINDOW_BASE + 2U * TEST_STRIDE)};
    };

    void MockSymmetricVaInit(SymmetricVaInitMockData& data)
    {
        MOCKER_CPP(aclrtGetMemInfo)
            .expects(once())
            .with(
                ACL_HBM_MEM_HUGE, outBoundP(&data.freeHbmSize, sizeof(data.freeHbmSize)),
                outBoundP(&data.totalHbmSize, sizeof(data.totalHbmSize)))
            .will(returnValue(ACL_SUCCESS));
        MOCKER_CPP(aclrtGetDevice)
            .expects(once())
            .with(outBoundP(&data.deviceId, sizeof(data.deviceId)))
            .will(returnValue(ACL_SUCCESS));
        MOCKER_CPP(aclrtMemGetAllocationGranularity)
            .expects(once())
            .with(
                mockcpp::any(), ACL_RT_MEM_ALLOC_GRANULARITY_RECOMMENDED,
                outBoundP(&data.granularity, sizeof(data.granularity)))
            .will(returnValue(ACL_SUCCESS));
        // 多通信域修复要求以 nullptr 作为 expectPtr，由 Runtime 自动选择地址；
        // 固定 expectPtr 会失去该回归保护。
        MOCKER_CPP(aclrtReserveMemAddress)
            .expects(once())
            .with(
                outBoundP(&data.heapBase, sizeof(data.heapBase)), mockcpp::any(), eq(static_cast<size_t>(0)),
                eq(static_cast<void*>(nullptr)), eq(static_cast<uint64_t>(0)))
            .will(returnValue(ACL_SUCCESS));
    }

    HcommResult StubBindUbSymmetricWindow(
        HcclCommSymWindow handle, HcommTeamHandle lsaTeam, uint32_t netLayer, const CommMem* memberMems,
        uint32_t memberNum, void* baseVa, size_t stride, size_t userSize)
    {
        (void)handle;
        (void)lsaTeam;
        (void)netLayer;
        (void)stride;
        if (memberMems == nullptr || memberNum == 0U) {
            return HCOMM_E_PTR;
        }
        g_boundBaseVas.emplace_back(baseVa);
        g_boundUserSizes.emplace_back(userSize);
        g_boundFirstMemberMems.emplace_back(memberMems[0]);
        return HCOMM_SUCCESS;
    }

    aclError StubMapMemFailOnSecondCall(
        void* virtualAddress, size_t size, size_t offset, aclrtDrvMemHandle handle, uint64_t flags)
    {
        (void)virtualAddress;
        (void)size;
        (void)offset;
        (void)handle;
        (void)flags;
        ++g_mapMemCallCount;
        return g_mapMemCallCount == 1U ? ACL_SUCCESS : ACL_ERROR_RT_PARAM_INVALID;
    }

    HcclResult StubSocketSend(SocketHandler socketHandle, void* sendBuffer, uint64_t sendSize, uint64_t* sentSize)
    {
        (void)socketHandle;
        (void)sendBuffer;
        *sentSize = sendSize;
        return HCCL_SUCCESS;
    }

    HcclResult StubSocketRecv(SocketHandler socketHandle, void* recvBuffer, uint64_t recvSize, uint64_t* receivedSize)
    {
        (void)socketHandle;
        if (g_recvFrameIndex >= g_recvFrames.size() || g_recvFrames[g_recvFrameIndex].size() != recvSize) {
            return HCCL_E_INTERNAL;
        }
        const auto& frame = g_recvFrames[g_recvFrameIndex++];
        if (memcpy_s(recvBuffer, recvSize, frame.data(), frame.size()) != EOK) {
            return HCCL_E_MEMORY;
        }
        *receivedSize = recvSize;
        return HCCL_SUCCESS;
    }

    std::unique_ptr<UbMemSymmetricMemory> MakeSymmetricMemory(const std::vector<uint32_t>& worldRankIds = {0U, 2U})
    {
        return std::make_unique<UbMemSymmetricMemory>(nullptr, nullptr, 0U, worldRankIds);
    }

    class TestUbMemSymmetricMemoryWithMock : public testing::Test {
    protected:
        // 隔离网络初始化，保留真实Retain、PA记录管理和回滚路径。
        void MockRegistration(UbMemSymmetricMemory& memory, bool exhaustVa = false)
        {
            MockSymmetricVaInit(vaInitData_);
            ASSERT_EQ(memory.InitSymmetricVa(), HCCL_SUCCESS);
            if (exhaustVa) {
                baseVaSize_ = memory.stride_ + TEST_GRANULARITY;
            }
            MOCKER_CPP(&UbMemSymmetricMemory::EnsureInit).stubs().will(returnValue(HCCL_SUCCESS));
            MOCKER_CPP(aclrtMemGetAddressRange)
                .expects(once())
                .with(
                    mockcpp::any(), outBoundP(&baseUserVa_, sizeof(baseUserVa_)),
                    outBoundP(&baseVaSize_, sizeof(baseVaSize_)))
                .will(returnValue(ACL_SUCCESS));
            MOCKER_CPP(aclrtMemRetainAllocationHandle)
                .expects(once())
                .with(baseUserVa_, outBoundP(&localHandle_, sizeof(localHandle_)))
                .will(returnValue(ACL_SUCCESS));
            MOCKER_CPP(aclrtReleaseMemAddress).expects(once()).will(returnValue(ACL_SUCCESS));
        }

        void CheckPaMappingReuseRejected(bool releasing, uint32_t refCount)
        {
            CollComm owner(nullptr, 0U, "ut_reuse_guard", ManagerCallbacks{}, CollCommInitMode::simpleMode);
            UbMemSymmetricMemory memory(&owner, nullptr, 0U, {0U, 2U});
            MockRegistration(memory);
            auto paMapping = std::make_shared<UbMemSymmetricMemory::PaMappingInfo>();
            paMapping->baseUserVa = baseUserVa_;
            paMapping->baseVaSize = baseVaSize_;
            paMapping->paHandle = localHandle_;
            paMapping->refCount = refCount;
            paMapping->releasing = releasing;
            paMapping->peerMappings = {{baseUserVa_, localHandle_, false, false}};
            memory.paMappingMap_.emplace(localHandle_, paMapping);
            // 不设置cleanupFailedWindow_，确保实际经过Retain后命中PA映射复用保护分支。
            EXPECT_EQ(memory.cleanupFailedWindow_, nullptr);
            MOCKER_CPP(aclrtFreePhysical).expects(once()).with(localHandle_).will(returnValue(ACL_SUCCESS));
            MOCKER_CPP(&UbMemSymmetricMemory::RegisterInternal).expects(never());
            MOCKER_CPP(&UbMemSymmetricMemory::PublishWindow).expects(never());
            MOCKER_CPP(&UbMemSymmetricMemory::AddWindowRecord).expects(never());
            MOCKER_CPP(aclrtUnmapMem).expects(never());
            EXPECT_EQ(
                memory.RegisterWindow(
                    baseUserVa_, baseVaSize_, reinterpret_cast<void*>(TEST_DEVICE_WINDOW),
                    reinterpret_cast<HcclComm>(&owner)),
                HCCL_E_UNAVAIL);
            EXPECT_EQ(paMapping->refCount, refCount);
            EXPECT_EQ(paMapping->releasing, releasing);
            EXPECT_EQ(paMapping->paHandle, localHandle_);
            ASSERT_EQ(memory.paMappingMap_.size(), 1U);
            EXPECT_EQ(memory.paMappingMap_.begin()->second, paMapping);
            ASSERT_EQ(paMapping->peerMappings.size(), 1U);
            EXPECT_EQ(paMapping->peerMappings[0].address, baseUserVa_);
            EXPECT_EQ(paMapping->peerMappings[0].handle, localHandle_);
            EXPECT_FALSE(paMapping->peerMappings[0].mapped);
            EXPECT_FALSE(paMapping->peerMappings[0].ownsHandle);
            EXPECT_TRUE(memory.windowsByAddress_.empty());
            EXPECT_TRUE(memory.windowsByHandle_.empty());
            EXPECT_EQ(memory.cleanupFailedWindow_, nullptr);
            // 原PA记录是注入的保护状态，未实际Retain/Map；移除它，避免析构清理虚构资源。
            memory.paMappingMap_.clear();
        }

        void CheckFinalizeContinuesAfterRollbackCleanupFailure(bool hasPaMapping)
        {
            CollComm owner(nullptr, 0U, "ut_finalize_continue", ManagerCallbacks{}, CollCommInitMode::simpleMode);
            UbMemSymmetricMemory memory(&owner, nullptr, 0U, {0U, 2U});
            MockSymmetricVaInit(vaInitData_);
            ASSERT_EQ(memory.InitSymmetricVa(), HCCL_SUCCESS);
            memory.cleanupFailedWindow_ = std::make_unique<UbMemSymmetricMemory::WindowRecord>();
            memory.cleanupFailedWindow_->paHandle = localHandle_;
            if (hasPaMapping) {
                auto failedMapping = std::make_shared<UbMemSymmetricMemory::PaMappingInfo>();
                failedMapping->paHandle = localHandle_;
                failedMapping->refCount = 1U;
                memory.cleanupFailedWindow_->paMapInfo = failedMapping;
                memory.paMappingMap_.emplace(localHandle_, failedMapping);
            }

            // 独立正常窗口必须继续清理，不能被另一份回滚记录的Free失败阻塞。
            auto healthyHandle = reinterpret_cast<aclrtDrvMemHandle>(TEST_WINDOW_BASE + 2U * TEST_GRANULARITY);
            auto healthyMapping = std::make_shared<UbMemSymmetricMemory::PaMappingInfo>();
            healthyMapping->paHandle = healthyHandle;
            healthyMapping->refCount = 1U;
            healthyMapping->peerMappings = {{memory.heapBase_, healthyHandle, true, false}};
            memory.paMappingMap_.emplace(healthyHandle, healthyMapping);
            memory.activeMappingCount_ = 1U;
            auto window = std::make_unique<UbMemSymmetricMemory::WindowRecord>();
            window->userVa = baseUserVa_;
            window->devWin = reinterpret_cast<void*>(TEST_DEVICE_WINDOW);
            window->paHandle = healthyHandle;
            window->paMapInfo = healthyMapping;
            memory.windowsByHandle_.emplace(window->devWin, window.get());
            memory.windowsByAddress_.emplace(TEST_WINDOW_BASE, std::move(window));

            MOCKER_CPP(aclrtFreePhysical)
                .expects(exactly(2))
                .with(localHandle_)
                .will(returnValue(ACL_ERROR_RT_PARAM_INVALID))
                .then(returnValue(ACL_SUCCESS));
            MOCKER_CPP(aclrtFreePhysical).expects(once()).with(healthyHandle).will(returnValue(ACL_SUCCESS));
            MOCKER_CPP(aclrtUnmapMem).expects(once()).with(memory.heapBase_).will(returnValue(ACL_SUCCESS));
            MOCKER_CPP(aclrtReleaseMemAddress).expects(once()).will(returnValue(ACL_SUCCESS));

            memory.Finalize();
            EXPECT_FALSE(memory.finalized_);
            ASSERT_NE(memory.cleanupFailedWindow_, nullptr);
            EXPECT_EQ(memory.cleanupFailedWindow_->paHandle, localHandle_);
            EXPECT_TRUE(memory.windowsByAddress_.empty());
            EXPECT_TRUE(memory.windowsByHandle_.empty());
            EXPECT_EQ(healthyMapping->refCount, 0U);
            EXPECT_TRUE(healthyMapping->peerMappings.empty());
            EXPECT_EQ(memory.activeMappingCount_, 0U);
            EXPECT_EQ(memory.paMappingMap_.size(), hasPaMapping ? 1U : 0U);
            EXPECT_EQ(memory.heapBase_, vaInitData_.heapBase);

            // 即使失败记录尚未加入PA表，也必须等待其引用归还后才完成Finalize。
            memory.Finalize();
            EXPECT_TRUE(memory.finalized_);
            EXPECT_EQ(memory.cleanupFailedWindow_, nullptr);
            EXPECT_TRUE(memory.paMappingMap_.empty());
            EXPECT_EQ(memory.heapBase_, nullptr);
            memory.Finalize();
        }

        SymmetricVaInitMockData vaInitData_;
        void* baseUserVa_{reinterpret_cast<void*>(TEST_WINDOW_BASE)};
        size_t baseVaSize_{TEST_GRANULARITY};
        aclrtDrvMemHandle localHandle_{reinterpret_cast<aclrtDrvMemHandle>(TEST_WINDOW_BASE + TEST_GRANULARITY)};

        void TearDown() override
        {
            GlobalMockObject::verify();
            g_recvFrames.clear();
            g_recvFrameIndex = 0U;
            g_mapMemCallCount = 0U;
            g_boundBaseVas.clear();
            g_boundUserSizes.clear();
            g_boundFirstMemberMems.clear();
        }
    };

    TEST(TestUbMemSymmetricMemory, Ut_ValidateRegisterRange_When_RangeVaries_Expect_CorrectResult)
    {
        auto memory = MakeSymmetricMemory();

        EXPECT_EQ(memory->ValidateRegisterRange(nullptr, TEST_GRANULARITY), HCCL_E_PTR);
        EXPECT_EQ(memory->ValidateRegisterRange(reinterpret_cast<void*>(TEST_WINDOW_BASE), 0U), HCCL_E_PARA);
        EXPECT_EQ(
            memory->ValidateRegisterRange(reinterpret_cast<void*>(std::numeric_limits<uintptr_t>::max() - 1U), 4U),
            HCCL_E_PARA);
        EXPECT_EQ(
            memory->ValidateRegisterRange(reinterpret_cast<void*>(TEST_WINDOW_BASE), TEST_GRANULARITY), HCCL_SUCCESS);
    }

    TEST_F(TestUbMemSymmetricMemoryWithMock, Ut_InitSymmetricVa_When_StrideExceedsHbm_Expect_ParaError)
    {
        CollComm collComm(nullptr, 0U, "ut_stride_hbm", ManagerCallbacks{}, CollCommInitMode::simpleMode);
        const std::vector<uint32_t> ranks{0U};
        UbMemSymmetricMemory memory(&collComm, reinterpret_cast<HcommTeamHandle>(TEST_WINDOW_BASE), 0U, ranks);
        size_t freeHbmSize = 0U;
        size_t totalHbmSize = 1U;
        MOCKER_CPP(aclrtGetMemInfo)
            .expects(once())
            .with(
                ACL_HBM_MEM_HUGE, outBoundP(&freeHbmSize, sizeof(freeHbmSize)),
                outBoundP(&totalHbmSize, sizeof(totalHbmSize)))
            .will(returnValue(ACL_SUCCESS));

        EXPECT_EQ(memory.InitSymmetricVa(), HCCL_E_PARA);
        EXPECT_EQ(memory.heapBase_, nullptr);
    }

    TEST_F(TestUbMemSymmetricMemoryWithMock, Ut_InitSymmetricVa_TwoInstances_ExpectBothReserveWithNullHint)
    {
        // 同一进程两个通信域先后初始化对称VA，锁定 expectPtr=nullptr 的多通信域行为。
        CollComm firstComm(nullptr, 0U, "ut_va_first", ManagerCallbacks{}, CollCommInitMode::simpleMode);
        CollComm secondComm(nullptr, 0U, "ut_va_second", ManagerCallbacks{}, CollCommInitMode::simpleMode);
        const std::vector<uint32_t> ranks{0U, 2U};
        UbMemSymmetricMemory first(&firstComm, reinterpret_cast<HcommTeamHandle>(TEST_WINDOW_BASE), 0U, ranks);
        UbMemSymmetricMemory second(&secondComm, reinterpret_cast<HcommTeamHandle>(TEST_WINDOW_BASE), 0U, ranks);

        SymmetricVaInitMockData firstData;
        MockSymmetricVaInit(firstData);
        ASSERT_EQ(first.InitSymmetricVa(), HCCL_SUCCESS);
        GlobalMockObject::verify();

        SymmetricVaInitMockData secondData;
        secondData.heapBase = reinterpret_cast<void*>(TEST_WINDOW_BASE + 4U * TEST_STRIDE);
        MockSymmetricVaInit(secondData);
        ASSERT_EQ(second.InitSymmetricVa(), HCCL_SUCCESS);
        GlobalMockObject::verify();
    }

    TEST(TestUbMemSymmetricMemory, Ut_ValidateMappingRange_When_RangeVaries_Expect_CorrectResult)
    {
        auto memory = MakeSymmetricMemory();
        memory->heapBase_ = reinterpret_cast<void*>(TEST_WINDOW_BASE);
        memory->stride_ = TEST_STRIDE;
        memory->granularity_ = TEST_GRANULARITY;

        EXPECT_EQ(memory->ValidateMappingRange(TEST_GRANULARITY, 2U * TEST_GRANULARITY), HCCL_SUCCESS);
        EXPECT_EQ(memory->ValidateMappingRange(1U, TEST_GRANULARITY), HCCL_E_PARA);
        EXPECT_EQ(memory->ValidateMappingRange(TEST_GRANULARITY, TEST_GRANULARITY - 1U), HCCL_E_PARA);
        EXPECT_EQ(memory->ValidateMappingRange(TEST_STRIDE, TEST_GRANULARITY), HCCL_E_PARA);

        memory->heapBase_ = nullptr;
    }

    TEST(TestUbMemSymmetricMemory, Ut_ImportLocalHandle_When_SelfMember_Expect_BorrowedHandle)
    {
        auto memory = MakeSymmetricMemory();
        memory->selfMember_ = 1U;
        UbMemSymmetricMemory::PaMappingInfo mapping;
        mapping.paHandle = reinterpret_cast<aclrtDrvMemHandle>(TEST_WINDOW_BASE);
        aclrtDrvMemHandle importedHandle = nullptr;
        bool ownsHandle = true;

        EXPECT_EQ(memory->ImportMemberHandle(1U, {}, mapping, importedHandle, ownsHandle), HCCL_SUCCESS);
        EXPECT_EQ(importedHandle, mapping.paHandle);
        EXPECT_FALSE(ownsHandle);
    }

    TEST_F(TestUbMemSymmetricMemoryWithMock, Ut_ImportMemberHandle_When_RemoteMember_Expect_OwnedImportedHandle)
    {
        auto memory = MakeSymmetricMemory();
        memory->selfMember_ = 0U;
        UbMemSymmetricMemory::PaMappingInfo mapping;
        std::vector<uint8_t> shareableDesc(sizeof(aclrtMemFabricHandle), 1U);
        aclrtDrvMemHandle expectedHandle = reinterpret_cast<aclrtDrvMemHandle>(TEST_WINDOW_BASE);
        aclrtDrvMemHandle importedHandle = nullptr;
        bool ownsHandle = false;

        MOCKER_CPP(aclrtMemImportFromShareableHandleV2)
            .expects(once())
            .with(
                mockcpp::any(), ACL_MEM_SHARE_HANDLE_TYPE_FABRIC, 0U,
                outBoundP(&expectedHandle, sizeof(expectedHandle)))
            .will(returnValue(ACL_SUCCESS));

        EXPECT_EQ(memory->ImportMemberHandle(1U, shareableDesc, mapping, importedHandle, ownsHandle), HCCL_SUCCESS);
        EXPECT_EQ(importedHandle, expectedHandle);
        EXPECT_TRUE(ownsHandle);
    }

    TEST_F(TestUbMemSymmetricMemoryWithMock, Ut_MapAllMembers_When_PartialMapFails_Expect_ImmediateCleanup)
    {
        auto memory = MakeSymmetricMemory();
        memory->heapBase_ = reinterpret_cast<void*>(TEST_WINDOW_BASE + TEST_STRIDE);
        memory->stride_ = TEST_STRIDE;
        memory->granularity_ = TEST_GRANULARITY;
        memory->selfMember_ = 0U;
        memory->lsaTeamSize_ = 2U;
        UbMemSymmetricMemory::PaMappingInfo mapping;
        mapping.baseVaSize = TEST_GRANULARITY;
        mapping.paHandle = reinterpret_cast<aclrtDrvMemHandle>(TEST_WINDOW_BASE);
        std::vector<std::vector<uint8_t>> shareableDescs(2U, std::vector<uint8_t>(sizeof(aclrtMemFabricHandle), 1U));
        aclrtDrvMemHandle remoteHandle = reinterpret_cast<aclrtDrvMemHandle>(TEST_WINDOW_BASE + TEST_GRANULARITY);
        std::vector<CommMem> memberMems;

        MOCKER_CPP(aclrtMemImportFromShareableHandleV2)
            .expects(once())
            .with(mockcpp::any(), ACL_MEM_SHARE_HANDLE_TYPE_FABRIC, 0U, outBoundP(&remoteHandle, sizeof(remoteHandle)))
            .will(returnValue(ACL_SUCCESS));
        MOCKER_CPP(aclrtMapMem).stubs().will(invoke(StubMapMemFailOnSecondCall));
        MOCKER_CPP(aclrtUnmapMem).expects(once()).will(returnValue(ACL_SUCCESS));
        MOCKER_CPP(aclrtFreePhysical).expects(once()).with(remoteHandle).will(returnValue(ACL_SUCCESS));

        EXPECT_EQ(memory->MapAllMembers(0U, shareableDescs, mapping, memberMems), HCCL_E_RUNTIME);
        EXPECT_EQ(g_mapMemCallCount, 2U);
        EXPECT_EQ(memory->activeMappingCount_, 0U);
        EXPECT_TRUE(mapping.peerMappings.empty());
        EXPECT_EQ(mapping.paHandle, reinterpret_cast<aclrtDrvMemHandle>(TEST_WINDOW_BASE));

        memory->heapBase_ = nullptr;
    }

    TEST(TestUbMemSymmetricMemoryAgent, Ut_Init_When_SingleMember_Expect_ParaError)
    {
        const std::vector<uint32_t> ranks{3U};
        UbMemSymmetricMemoryAgent agent(nullptr, 0, 3U, ranks, 0U, "ut_single");

        EXPECT_EQ(agent.Init(), HCCL_E_PARA);
    }

    TEST_F(TestUbMemSymmetricMemoryWithMock, Ut_ExchangeInfo_When_TwoMembers_Expect_MemberOrderedData)
    {
        const std::vector<uint32_t> ranks{0U, 2U};
        UbMemSymmetricMemoryAgent agent(nullptr, 0, 0U, ranks, 0U, "ut_multi");
        agent.neighborLinksChecked_ = true;
        agent.isExchangeInfo_ = true;
        agent.leftSocket_ = reinterpret_cast<SocketHandler>(TEST_WINDOW_BASE);
        agent.rightSocket_ = agent.leftSocket_;
        uint32_t localValue = 3U;
        uint32_t remoteValue = 5U;
        UbmemPacket remotePacket{};
        remotePacket.type = UbmemPacketType::DATA;
        remotePacket.memberId = 1U;
        ASSERT_EQ(memcpy_s(remotePacket.data, sizeof(remotePacket.data), &remoteValue, sizeof(remoteValue)), EOK);
        const auto* packetBegin = reinterpret_cast<const uint8_t*>(&remotePacket);
        g_recvFrames = {std::vector<uint8_t>(packetBegin, packetBegin + sizeof(remotePacket))};
        MOCKER(SocketSendNb).stubs().will(invoke(StubSocketSend));
        MOCKER(SocketRecvNb).stubs().will(invoke(StubSocketRecv));
        MOCKER(hrtSetDevice).stubs().will(returnValue(HCCL_SUCCESS));
        MOCKER(hrtResetDevice).stubs().will(returnValue(HCCL_SUCCESS));
        ASSERT_EQ(agent.InitRecvThread(), HCCL_SUCCESS);

        std::vector<uint32_t> output(ranks.size(), 0U);
        EXPECT_EQ(agent.ExchangeInfo(&localValue, output.data(), sizeof(localValue)), HCCL_SUCCESS);
        EXPECT_EQ(output[0], localValue);
        EXPECT_EQ(output[1], remoteValue);
        EXPECT_EQ(g_recvFrameIndex, g_recvFrames.size());

        agent.leftSocket_ = nullptr;
        agent.rightSocket_ = nullptr;
    }

    TEST_F(TestUbMemSymmetricMemoryWithMock, Ut_RegisterWindow_When_PostExchangeMapFails_Expect_Cleanup)
    {
        CollComm owner(nullptr, 0U, "ut_cleanup", ManagerCallbacks{}, CollCommInitMode::simpleMode);
        const std::vector<uint32_t> ranks{0U, 2U};
        UbMemSymmetricMemory memory(&owner, reinterpret_cast<HcommTeamHandle>(TEST_WINDOW_BASE), 0U, ranks);
        memory.agent_ = std::make_unique<UbMemSymmetricMemoryAgent>(nullptr, 0, 0U, ranks, 0U, "ut_cleanup");
        memory.agent_->neighborLinksChecked_ = true;
        memory.agent_->isExchangeInfo_ = true;
        memory.agent_->leftSocket_ = reinterpret_cast<SocketHandler>(TEST_WINDOW_BASE);
        memory.agent_->rightSocket_ = memory.agent_->leftSocket_;
        SymmetricVaInitMockData vaInitData;
        MockSymmetricVaInit(vaInitData);
        ASSERT_EQ(memory.InitSymmetricVa(), HCCL_SUCCESS);

        void* baseUserVa = reinterpret_cast<void*>(TEST_WINDOW_BASE);
        size_t baseVaSize = TEST_GRANULARITY;
        aclrtDrvMemHandle localHandle = reinterpret_cast<aclrtDrvMemHandle>(TEST_WINDOW_BASE + TEST_GRANULARITY);
        int32_t localPid = 1;
        int32_t remotePid = 2;

        UbmemPacket remotePidPacket{};
        remotePidPacket.type = UbmemPacketType::DATA;
        remotePidPacket.memberId = 1U;
        ASSERT_EQ(memcpy_s(remotePidPacket.data, sizeof(remotePidPacket.data), &remotePid, sizeof(remotePid)), EOK);
        UbmemShareableInfo remoteInfo{};
        remoteInfo.size = baseVaSize;
        UbmemPacket remoteInfoPacket{};
        remoteInfoPacket.type = UbmemPacketType::DATA;
        remoteInfoPacket.memberId = 1U;
        ASSERT_EQ(memcpy_s(remoteInfoPacket.data, sizeof(remoteInfoPacket.data), &remoteInfo, sizeof(remoteInfo)), EOK);
        const auto* pidPacketBegin = reinterpret_cast<const uint8_t*>(&remotePidPacket);
        const auto* infoPacketBegin = reinterpret_cast<const uint8_t*>(&remoteInfoPacket);
        g_recvFrames
            = {std::vector<uint8_t>(pidPacketBegin, pidPacketBegin + sizeof(remotePidPacket)),
               std::vector<uint8_t>(infoPacketBegin, infoPacketBegin + sizeof(remoteInfoPacket))};

        MOCKER(SocketSendNb).expects(exactly(2)).will(invoke(StubSocketSend));
        MOCKER(SocketRecvNb).expects(exactly(2)).will(invoke(StubSocketRecv));
        MOCKER(hrtSetDevice).stubs().will(returnValue(HCCL_SUCCESS));
        MOCKER(hrtResetDevice).stubs().will(returnValue(HCCL_SUCCESS));
        ASSERT_EQ(memory.agent_->InitRecvThread(), HCCL_SUCCESS);
        MOCKER_CPP(aclrtMemGetAddressRange)
            .expects(once())
            .with(baseUserVa, outBoundP(&baseUserVa, sizeof(baseUserVa)), outBoundP(&baseVaSize, sizeof(baseVaSize)))
            .will(returnValue(ACL_SUCCESS));
        MOCKER_CPP(aclrtMemRetainAllocationHandle)
            .expects(once())
            .with(baseUserVa, outBoundP(&localHandle, sizeof(localHandle)))
            .will(returnValue(ACL_SUCCESS));
        MOCKER_CPP(aclrtMemExportToShareableHandleV2).expects(once()).will(returnValue(ACL_SUCCESS));
        MOCKER_CPP(aclrtDeviceGetBareTgid)
            .stubs()
            .with(outBoundP(&localPid, sizeof(localPid)))
            .will(returnValue(ACL_SUCCESS));
        MOCKER_CPP(aclrtMemSetPidToShareableHandleV2).expects(once()).will(returnValue(ACL_SUCCESS));
        MOCKER_CPP(aclrtMapMem).expects(once()).will(returnValue(ACL_ERROR_RT_PARAM_INVALID));
        MOCKER_CPP(aclrtFreePhysical).expects(once()).with(localHandle).will(returnValue(ACL_SUCCESS));
        MOCKER_CPP(aclrtReleaseMemAddress).expects(once()).will(returnValue(ACL_SUCCESS));

        HcclCommSymWindow window = reinterpret_cast<void*>(TEST_DEVICE_WINDOW);
        HcclComm comm = reinterpret_cast<HcclComm>(TEST_WINDOW_BASE + 3U * TEST_STRIDE);
        EXPECT_EQ(memory.RegisterWindow(baseUserVa, baseVaSize, window, comm), HCCL_E_RUNTIME);
        EXPECT_TRUE(memory.windowsByHandle_.empty());
        EXPECT_TRUE(memory.paMappingMap_.empty());
        EXPECT_EQ(g_recvFrameIndex, g_recvFrames.size());
        memory.agent_->leftSocket_ = nullptr;
        memory.agent_->rightSocket_ = nullptr;
    }

    TEST_F(TestUbMemSymmetricMemoryWithMock, Ut_RegisterAndFinalize_When_TwoMembers_Expect_LifecycleComplete)
    {
        CollComm collComm(nullptr, 0U, "ut_multi_lifecycle", ManagerCallbacks{}, CollCommInitMode::simpleMode);
        const std::vector<uint32_t> ranks{0U, 2U};
        UbMemSymmetricMemory memory(&collComm, reinterpret_cast<HcommTeamHandle>(TEST_WINDOW_BASE), 0U, ranks);
        memory.agent_ = std::make_unique<UbMemSymmetricMemoryAgent>(nullptr, 0, 0U, ranks, 0U, "ut_multi_lifecycle");
        memory.agent_->neighborLinksChecked_ = true;
        memory.agent_->isExchangeInfo_ = true;
        memory.agent_->leftSocket_ = reinterpret_cast<SocketHandler>(TEST_WINDOW_BASE);
        memory.agent_->rightSocket_ = memory.agent_->leftSocket_;
        SymmetricVaInitMockData vaInitData;
        MockSymmetricVaInit(vaInitData);
        ASSERT_EQ(memory.InitSymmetricVa(), HCCL_SUCCESS);

        void* baseUserVa = reinterpret_cast<void*>(TEST_WINDOW_BASE);
        size_t baseVaSize = TEST_GRANULARITY;
        aclrtDrvMemHandle localHandle = reinterpret_cast<aclrtDrvMemHandle>(TEST_WINDOW_BASE + TEST_GRANULARITY);
        aclrtDrvMemHandle remoteHandle = reinterpret_cast<aclrtDrvMemHandle>(TEST_WINDOW_BASE + 2U * TEST_GRANULARITY);
        int32_t localPid = 1;
        int32_t remotePid = 2;

        UbmemPacket remotePidPacket{};
        remotePidPacket.type = UbmemPacketType::DATA;
        remotePidPacket.memberId = 1U;
        ASSERT_EQ(memcpy_s(remotePidPacket.data, sizeof(remotePidPacket.data), &remotePid, sizeof(remotePid)), EOK);
        UbmemShareableInfo remoteInfo{};
        remoteInfo.offset = 0U;
        remoteInfo.size = baseVaSize;
        UbmemPacket remoteInfoPacket{};
        remoteInfoPacket.type = UbmemPacketType::DATA;
        remoteInfoPacket.memberId = 1U;
        ASSERT_EQ(memcpy_s(remoteInfoPacket.data, sizeof(remoteInfoPacket.data), &remoteInfo, sizeof(remoteInfo)), EOK);
        const auto* pidPacketBegin = reinterpret_cast<const uint8_t*>(&remotePidPacket);
        const auto* infoPacketBegin = reinterpret_cast<const uint8_t*>(&remoteInfoPacket);
        g_recvFrames
            = {std::vector<uint8_t>(pidPacketBegin, pidPacketBegin + sizeof(remotePidPacket)),
               std::vector<uint8_t>(infoPacketBegin, infoPacketBegin + sizeof(remoteInfoPacket))};

        MOCKER(SocketSendNb).expects(exactly(2)).will(invoke(StubSocketSend));
        MOCKER(SocketRecvNb).expects(exactly(2)).will(invoke(StubSocketRecv));
        MOCKER(hrtSetDevice).stubs().will(returnValue(HCCL_SUCCESS));
        MOCKER(hrtResetDevice).stubs().will(returnValue(HCCL_SUCCESS));
        ASSERT_EQ(memory.agent_->InitRecvThread(), HCCL_SUCCESS);
        MOCKER_CPP(aclrtMemGetAddressRange)
            .expects(once())
            .with(baseUserVa, outBoundP(&baseUserVa, sizeof(baseUserVa)), outBoundP(&baseVaSize, sizeof(baseVaSize)))
            .will(returnValue(ACL_SUCCESS));
        MOCKER_CPP(aclrtMemRetainAllocationHandle)
            .expects(once())
            .with(baseUserVa, outBoundP(&localHandle, sizeof(localHandle)))
            .will(returnValue(ACL_SUCCESS));
        MOCKER_CPP(aclrtMemExportToShareableHandleV2).expects(once()).will(returnValue(ACL_SUCCESS));
        MOCKER_CPP(aclrtDeviceGetBareTgid)
            .expects(once())
            .with(outBoundP(&localPid, sizeof(localPid)))
            .will(returnValue(ACL_SUCCESS));
        MOCKER_CPP(aclrtMemSetPidToShareableHandleV2).expects(once()).will(returnValue(ACL_SUCCESS));
        MOCKER_CPP(aclrtMemImportFromShareableHandleV2)
            .expects(once())
            .with(mockcpp::any(), ACL_MEM_SHARE_HANDLE_TYPE_FABRIC, 0U, outBoundP(&remoteHandle, sizeof(remoteHandle)))
            .will(returnValue(ACL_SUCCESS));
        MOCKER_CPP(aclrtMapMem).expects(exactly(2)).will(returnValue(ACL_SUCCESS));
        MOCKER(HcommTeamBindUbSymmetricWindow)
            .expects(once())
            .will(returnValue(static_cast<HcommResult>(HCOMM_SUCCESS)));
        MOCKER_CPP(aclrtUnmapMem).expects(exactly(2)).will(returnValue(ACL_SUCCESS));
        MOCKER_CPP(aclrtFreePhysical).expects(once()).with(remoteHandle).will(returnValue(ACL_SUCCESS));
        MOCKER_CPP(aclrtFreePhysical).expects(once()).with(localHandle).will(returnValue(ACL_SUCCESS));
        MOCKER_CPP(aclrtReleaseMemAddress).expects(once()).will(returnValue(ACL_SUCCESS));

        HcclCommSymWindow window = reinterpret_cast<void*>(TEST_DEVICE_WINDOW);
        HcclComm comm = reinterpret_cast<HcclComm>(TEST_WINDOW_BASE + 3U * TEST_STRIDE);
        ASSERT_EQ(memory.RegisterWindow(baseUserVa, baseVaSize, window, comm), HCCL_SUCCESS);
        ASSERT_EQ(memory.paMappingMap_.size(), 1U);
        const auto& paMapping = memory.paMappingMap_.begin()->second;
        ASSERT_NE(paMapping, nullptr);
        ASSERT_EQ(paMapping->memberMems.size(), ranks.size());
        ASSERT_EQ(paMapping->peerMappings.size(), ranks.size());
        EXPECT_FALSE(paMapping->peerMappings[0].ownsHandle);
        EXPECT_TRUE(paMapping->peerMappings[1].ownsHandle);
        EXPECT_EQ(paMapping->memberMems[0].addr, memory.heapBase_);
        EXPECT_EQ(
            paMapping->memberMems[1].addr,
            static_cast<void*>(static_cast<uint8_t*>(memory.heapBase_) + memory.stride_));
        EXPECT_EQ(paMapping->memberMems[0].size, baseVaSize);
        EXPECT_EQ(paMapping->memberMems[1].size, baseVaSize);
        EXPECT_EQ(memory.activeMappingCount_, ranks.size());

        memory.agent_->leftSocket_ = nullptr;
        memory.agent_->rightSocket_ = nullptr;
        memory.Finalize();
        EXPECT_TRUE(memory.finalized_);
        EXPECT_TRUE(memory.windowsByAddress_.empty());
        EXPECT_TRUE(memory.windowsByHandle_.empty());
        EXPECT_TRUE(memory.paMappingMap_.empty());
        EXPECT_EQ(memory.activeMappingCount_, 0U);
        EXPECT_EQ(memory.heapBase_, nullptr);
        EXPECT_EQ(g_recvFrameIndex, g_recvFrames.size());
        HcclComm ownerComm = nullptr;
        EXPECT_EQ(GetHcommWindowComm(window, ownerComm), HCCL_E_NOT_FOUND);
    }

    // 底层Export和授权接口模拟为成功，验证窗口映射记录的释放与重建。
    // 当前A3、A5均不支持同一buffer的全部窗口注销后再次注册。
    TEST_F(TestUbMemSymmetricMemoryWithMock, Ut_RegisterOverlapAndReregister_When_SameAllocation_Expect_ReusePaMapping)
    {
        CollComm owner(nullptr, 0U, "ut_overlap", ManagerCallbacks{}, CollCommInitMode::simpleMode);
        const std::vector<uint32_t> ranks{0U, 2U};
        UbMemSymmetricMemory memory(&owner, reinterpret_cast<HcommTeamHandle>(TEST_WINDOW_BASE), 0U, ranks);
        memory.agent_ = std::make_unique<UbMemSymmetricMemoryAgent>(nullptr, 0, 0U, ranks, 0U, "ut_overlap");
        memory.agent_->neighborLinksChecked_ = true;
        memory.agent_->isExchangeInfo_ = true;
        memory.agent_->leftSocket_ = reinterpret_cast<SocketHandler>(TEST_WINDOW_BASE);
        memory.agent_->rightSocket_ = memory.agent_->leftSocket_;
        SymmetricVaInitMockData vaInitData;
        MockSymmetricVaInit(vaInitData);
        ASSERT_EQ(memory.InitSymmetricVa(), HCCL_SUCCESS);

        void* baseUserVa = reinterpret_cast<void*>(TEST_WINDOW_BASE);
        size_t baseVaSize = TEST_GRANULARITY;
        aclrtDrvMemHandle localHandle = reinterpret_cast<aclrtDrvMemHandle>(TEST_WINDOW_BASE + TEST_GRANULARITY);
        aclrtDrvMemHandle remoteHandle = reinterpret_cast<aclrtDrvMemHandle>(TEST_WINDOW_BASE + 2U * TEST_GRANULARITY);
        int32_t localPid = 1;
        int32_t remotePid = 2;
        UbmemPacket remotePidPacket{};
        remotePidPacket.type = UbmemPacketType::DATA;
        remotePidPacket.memberId = 1U;
        ASSERT_EQ(memcpy_s(remotePidPacket.data, sizeof(remotePidPacket.data), &remotePid, sizeof(remotePid)), EOK);
        UbmemShareableInfo remoteInfo{};
        remoteInfo.size = baseVaSize;
        UbmemPacket remoteInfoPacket{};
        remoteInfoPacket.type = UbmemPacketType::DATA;
        remoteInfoPacket.memberId = 1U;
        ASSERT_EQ(memcpy_s(remoteInfoPacket.data, sizeof(remoteInfoPacket.data), &remoteInfo, sizeof(remoteInfo)), EOK);
        const auto* pidPacketBegin = reinterpret_cast<const uint8_t*>(&remotePidPacket);
        const auto* infoPacketBegin = reinterpret_cast<const uint8_t*>(&remoteInfoPacket);
        g_recvFrames
            = {std::vector<uint8_t>(pidPacketBegin, pidPacketBegin + sizeof(remotePidPacket)),
               std::vector<uint8_t>(infoPacketBegin, infoPacketBegin + sizeof(remoteInfoPacket)),
               std::vector<uint8_t>(infoPacketBegin, infoPacketBegin + sizeof(remoteInfoPacket)),
               std::vector<uint8_t>(infoPacketBegin, infoPacketBegin + sizeof(remoteInfoPacket)),
               std::vector<uint8_t>(infoPacketBegin, infoPacketBegin + sizeof(remoteInfoPacket))};
        MOCKER(SocketSendNb).expects(exactly(5)).will(invoke(StubSocketSend));
        MOCKER(SocketRecvNb).expects(exactly(5)).will(invoke(StubSocketRecv));
        MOCKER(hrtSetDevice).stubs().will(returnValue(HCCL_SUCCESS));
        MOCKER(hrtResetDevice).stubs().will(returnValue(HCCL_SUCCESS));
        ASSERT_EQ(memory.agent_->InitRecvThread(), HCCL_SUCCESS);
        MOCKER_CPP(aclrtMemGetAddressRange)
            .expects(exactly(4))
            .with(
                mockcpp::any(), outBoundP(&baseUserVa, sizeof(baseUserVa)), outBoundP(&baseVaSize, sizeof(baseVaSize)))
            .will(returnValue(ACL_SUCCESS));
        MOCKER_CPP(aclrtMemRetainAllocationHandle)
            .expects(exactly(4))
            .with(baseUserVa, outBoundP(&localHandle, sizeof(localHandle)))
            .will(returnValue(ACL_SUCCESS));
        MOCKER_CPP(aclrtMemExportToShareableHandleV2).expects(exactly(2)).will(returnValue(ACL_SUCCESS));
        MOCKER_CPP(aclrtDeviceGetBareTgid)
            .stubs()
            .with(outBoundP(&localPid, sizeof(localPid)))
            .will(returnValue(ACL_SUCCESS));
        MOCKER_CPP(aclrtMemSetPidToShareableHandleV2).expects(exactly(2)).will(returnValue(ACL_SUCCESS));
        MOCKER_CPP(aclrtMemImportFromShareableHandleV2)
            .expects(exactly(2))
            .with(mockcpp::any(), ACL_MEM_SHARE_HANDLE_TYPE_FABRIC, 0U, outBoundP(&remoteHandle, sizeof(remoteHandle)))
            .will(returnValue(ACL_SUCCESS));
        MOCKER_CPP(aclrtMapMem).expects(exactly(4)).will(returnValue(ACL_SUCCESS));
        MOCKER(HcommTeamBindUbSymmetricWindow).expects(exactly(4)).will(invoke(StubBindUbSymmetricWindow));
        MOCKER_CPP(aclrtUnmapMem).expects(exactly(4)).will(returnValue(ACL_SUCCESS));
        MOCKER_CPP(aclrtFreePhysical).expects(exactly(2)).with(remoteHandle).will(returnValue(ACL_SUCCESS));
        MOCKER_CPP(aclrtFreePhysical).expects(exactly(4)).with(localHandle).will(returnValue(ACL_SUCCESS));
        MOCKER_CPP(aclrtReleaseMemAddress).expects(once()).will(returnValue(ACL_SUCCESS));

        HcclComm comm = reinterpret_cast<HcclComm>(TEST_WINDOW_BASE + 3U * TEST_STRIDE);
        HcclCommSymWindow firstWindow = reinterpret_cast<void*>(TEST_DEVICE_WINDOW);
        HcclCommSymWindow overlapWindow = reinterpret_cast<void*>(TEST_DEVICE_WINDOW + TEST_GRANULARITY);
        HcclCommSymWindow duplicateWindow = reinterpret_cast<void*>(TEST_DEVICE_WINDOW + 2U * TEST_GRANULARITY);
        HcclCommSymWindow reregisteredWindow = reinterpret_cast<void*>(TEST_DEVICE_WINDOW + 3U * TEST_GRANULARITY);
        ASSERT_EQ(memory.RegisterWindow(baseUserVa, baseVaSize, firstWindow, comm), HCCL_SUCCESS);
        ASSERT_EQ(
            memory.RegisterWindow(
                reinterpret_cast<void*>(TEST_WINDOW_BASE + 0x80U), baseVaSize - 0x80U, overlapWindow, comm),
            HCCL_SUCCESS);
        ASSERT_EQ(memory.RegisterWindow(baseUserVa, baseVaSize, duplicateWindow, comm), HCCL_SUCCESS);
        ASSERT_EQ(memory.paMappingMap_.size(), 1U);
        EXPECT_EQ(memory.paMappingMap_.begin()->second->refCount, 3U);
        auto overlapRecordIter = memory.windowsByHandle_.find(overlapWindow);
        ASSERT_NE(overlapRecordIter, memory.windowsByHandle_.end());
        ASSERT_NE(overlapRecordIter->second, nullptr);
        EXPECT_EQ(overlapRecordIter->second->userVa, reinterpret_cast<void*>(TEST_WINDOW_BASE + 0x80U));
        EXPECT_EQ(overlapRecordIter->second->userSize, baseVaSize - 0x80U);
        EXPECT_EQ(overlapRecordIter->second->offsetInBaseVa, 0x80U);
        ASSERT_EQ(g_boundBaseVas.size(), 3U);
        ASSERT_EQ(g_boundUserSizes.size(), 3U);
        ASSERT_EQ(g_boundFirstMemberMems.size(), 3U);
        void* mappedBase = memory.heapBase_;
        EXPECT_EQ(g_boundBaseVas[0], mappedBase);
        EXPECT_EQ(g_boundBaseVas[1], static_cast<void*>(static_cast<uint8_t*>(mappedBase) + 0x80U));
        EXPECT_EQ(g_boundBaseVas[2], mappedBase);
        EXPECT_EQ(g_boundUserSizes[0], baseVaSize);
        EXPECT_EQ(g_boundUserSizes[1], baseVaSize - 0x80U);
        EXPECT_EQ(g_boundUserSizes[2], baseVaSize);
        EXPECT_EQ(g_boundFirstMemberMems[1].addr, g_boundBaseVas[1]);
        EXPECT_EQ(g_boundFirstMemberMems[1].size, baseVaSize - 0x80U);

        EXPECT_EQ(memory.DeregisterWindow(duplicateWindow), HCCL_SUCCESS);
        ASSERT_EQ(memory.paMappingMap_.size(), 1U);
        EXPECT_EQ(memory.paMappingMap_.begin()->second->refCount, 2U);
        EXPECT_EQ(memory.activeMappingCount_, ranks.size());
        EXPECT_EQ(memory.DeregisterWindow(overlapWindow), HCCL_SUCCESS);
        ASSERT_EQ(memory.paMappingMap_.size(), 1U);
        EXPECT_EQ(memory.paMappingMap_.begin()->second->refCount, 1U);
        EXPECT_EQ(memory.activeMappingCount_, ranks.size());
        EXPECT_EQ(memory.DeregisterWindow(firstWindow), HCCL_SUCCESS);
        EXPECT_TRUE(memory.paMappingMap_.empty());
        EXPECT_EQ(memory.activeMappingCount_, 0U);

        ASSERT_EQ(memory.RegisterWindow(baseUserVa, baseVaSize, reregisteredWindow, comm), HCCL_SUCCESS);
        ASSERT_EQ(memory.paMappingMap_.size(), 1U);
        EXPECT_EQ(memory.paMappingMap_.begin()->second->refCount, 1U);
        EXPECT_TRUE(memory.paMappingMap_.begin()->second->vaOffsetReserved);
        EXPECT_EQ(memory.activeMappingCount_, ranks.size());
        EXPECT_EQ(memory.DeregisterWindow(reregisteredWindow), HCCL_SUCCESS);
        EXPECT_TRUE(memory.paMappingMap_.empty());
        EXPECT_EQ(memory.activeMappingCount_, 0U);
        EraseHcommWindowOwner(firstWindow);
        EraseHcommWindowOwner(overlapWindow);
        EraseHcommWindowOwner(duplicateWindow);
        EraseHcommWindowOwner(reregisteredWindow);
        EXPECT_EQ(g_recvFrameIndex, g_recvFrames.size());
        memory.agent_->leftSocket_ = nullptr;
        memory.agent_->rightSocket_ = nullptr;
    }

    TEST_F(TestUbMemSymmetricMemoryWithMock, Ut_RegisterWindow_When_ExportFails_Expect_RetainReleased)
    {
        CollComm owner(nullptr, 0U, "ut_export_fail", ManagerCallbacks{}, CollCommInitMode::simpleMode);
        UbMemSymmetricMemory memory(&owner, nullptr, 0U, {0U, 2U});
        MockRegistration(memory);
        MOCKER_CPP(aclrtMemExportToShareableHandleV2).expects(once()).will(returnValue(ACL_ERROR_RT_PARAM_INVALID));
        MOCKER_CPP(aclrtFreePhysical).expects(once()).with(localHandle_).will(returnValue(ACL_SUCCESS));
        EXPECT_EQ(
            memory.RegisterWindow(
                baseUserVa_, baseVaSize_, reinterpret_cast<void*>(TEST_DEVICE_WINDOW),
                reinterpret_cast<HcclComm>(&owner)),
            HCCL_E_RUNTIME);
        EXPECT_TRUE(memory.paMappingMap_.empty());
        EXPECT_TRUE(memory.windowsByHandle_.empty());
        EXPECT_EQ(memory.cleanupFailedWindow_, nullptr);
    }

    TEST_F(TestUbMemSymmetricMemoryWithMock, Ut_RegisterWindow_When_VaReserveFails_Expect_RetainReleased)
    {
        CollComm owner(nullptr, 0U, "ut_reserve_fail", ManagerCallbacks{}, CollCommInitMode::simpleMode);
        UbMemSymmetricMemory memory(&owner, nullptr, 0U, {0U, 2U});
        MockRegistration(memory, true);
        MOCKER_CPP(aclrtFreePhysical).expects(once()).with(localHandle_).will(returnValue(ACL_SUCCESS));
        EXPECT_EQ(
            memory.RegisterWindow(
                baseUserVa_, baseVaSize_, reinterpret_cast<void*>(TEST_DEVICE_WINDOW),
                reinterpret_cast<HcclComm>(&owner)),
            HCCL_E_MEMORY);
        EXPECT_TRUE(memory.paMappingMap_.empty());
        EXPECT_EQ(memory.cleanupFailedWindow_, nullptr);
    }

    TEST_F(TestUbMemSymmetricMemoryWithMock, Ut_RegisterWindow_When_PublishFails_Expect_RetainReleased)
    {
        CollComm owner(nullptr, 0U, "ut_publish_fail", ManagerCallbacks{}, CollCommInitMode::simpleMode);
        UbMemSymmetricMemory memory(&owner, nullptr, 0U, {0U, 2U});
        MockRegistration(memory);
        MOCKER_CPP(&UbMemSymmetricMemory::RegisterInternal).expects(once()).will(returnValue(HCCL_SUCCESS));
        MOCKER_CPP(&UbMemSymmetricMemory::PublishWindow).expects(once()).will(returnValue(HCCL_E_MEMORY));
        MOCKER_CPP(aclrtFreePhysical).expects(once()).with(localHandle_).will(returnValue(ACL_SUCCESS));
        EXPECT_EQ(
            memory.RegisterWindow(
                baseUserVa_, baseVaSize_, reinterpret_cast<void*>(TEST_DEVICE_WINDOW),
                reinterpret_cast<HcclComm>(&owner)),
            HCCL_E_MEMORY);
        EXPECT_TRUE(memory.paMappingMap_.empty());
        EXPECT_TRUE(memory.windowsByHandle_.empty());
    }

    TEST_F(TestUbMemSymmetricMemoryWithMock, Ut_RegisterWindow_When_RollbackFreeFails_Expect_FinalizeRetries)
    {
        CollComm owner(nullptr, 0U, "ut_rollback_retry", ManagerCallbacks{}, CollCommInitMode::simpleMode);
        UbMemSymmetricMemory memory(&owner, nullptr, 0U, {0U, 2U});
        MockRegistration(memory);
        MOCKER_CPP(&UbMemSymmetricMemory::RegisterInternal).expects(once()).will(returnValue(HCCL_E_PARA));
        MOCKER_CPP(aclrtFreePhysical)
            .expects(exactly(2))
            .with(localHandle_)
            .will(returnValue(ACL_ERROR_RT_PARAM_INVALID))
            .then(returnValue(ACL_SUCCESS));
        auto window = reinterpret_cast<void*>(TEST_DEVICE_WINDOW);
        auto comm = reinterpret_cast<HcclComm>(&owner);
        EXPECT_EQ(memory.RegisterWindow(baseUserVa_, baseVaSize_, window, comm), HCCL_E_PARA);
        ASSERT_NE(memory.cleanupFailedWindow_, nullptr);
        EXPECT_EQ(memory.cleanupFailedWindow_->paHandle, localHandle_);
        EXPECT_TRUE(memory.cleanupFailedWindow_->paMapInfo->releasing);
        EXPECT_FALSE(memory.cleanupFailedWindow_->paMapInfo->vaOffsetReserved);
        // 未完成回滚时禁止取得新的Retain引用，也不能继续复用部分释放的映射。
        EXPECT_EQ(memory.RegisterWindow(baseUserVa_, baseVaSize_, window, comm), HCCL_E_UNAVAIL);
        memory.Finalize();
        EXPECT_TRUE(memory.finalized_);
        EXPECT_EQ(memory.cleanupFailedWindow_, nullptr);
        EXPECT_TRUE(memory.paMappingMap_.empty());
        memory.Finalize();
    }

    TEST_F(TestUbMemSymmetricMemoryWithMock, Ut_ReleasePaMapping_When_SharedFreeFails_Expect_ReferenceUnchanged)
    {
        auto memory = MakeSymmetricMemory();
        auto paMapping = std::make_shared<UbMemSymmetricMemory::PaMappingInfo>();
        paMapping->paHandle = localHandle_;
        paMapping->refCount = 2U;
        memory->paMappingMap_.emplace(localHandle_, paMapping);
        UbMemSymmetricMemory::WindowRecord first;
        first.paHandle = localHandle_;
        first.paMapInfo = paMapping;
        UbMemSymmetricMemory::WindowRecord second = first;
        MOCKER_CPP(aclrtFreePhysical)
            .expects(exactly(3))
            .with(localHandle_)
            .will(returnValue(ACL_ERROR_RT_PARAM_INVALID))
            .then(returnValue(ACL_SUCCESS));
        EXPECT_EQ(memory->ReleasePaMapping(first), HCCL_E_RUNTIME);
        EXPECT_EQ(paMapping->refCount, 2U);
        EXPECT_EQ(first.paHandle, localHandle_);
        EXPECT_EQ(memory->ReleasePaMapping(first), HCCL_SUCCESS);
        EXPECT_EQ(paMapping->refCount, 1U);
        EXPECT_EQ(first.paHandle, nullptr);
        EXPECT_EQ(memory->ReleasePaMapping(first), HCCL_SUCCESS);
        EXPECT_EQ(memory->ReleasePaMapping(second), HCCL_SUCCESS);
        EXPECT_TRUE(memory->paMappingMap_.empty());
    }

    TEST_F(TestUbMemSymmetricMemoryWithMock, Ut_ReleasePaMapping_When_RemoteFreeFails_Expect_NoDoubleRelease)
    {
        auto memory = MakeSymmetricMemory();
        auto paMapping = std::make_shared<UbMemSymmetricMemory::PaMappingInfo>();
        paMapping->paHandle = localHandle_;
        paMapping->refCount = 1U;
        aclrtDrvMemHandle remoteHandle = reinterpret_cast<aclrtDrvMemHandle>(TEST_WINDOW_BASE + 2U * TEST_GRANULARITY);
        paMapping->peerMappings
            = {{baseUserVa_, localHandle_, true, false},
               {reinterpret_cast<void*>(TEST_WINDOW_BASE + TEST_STRIDE), remoteHandle, true, true}};
        memory->activeMappingCount_ = 2U;
        memory->paMappingMap_.emplace(localHandle_, paMapping);
        UbMemSymmetricMemory::WindowRecord record;
        record.paHandle = localHandle_;
        record.paMapInfo = paMapping;
        MOCKER_CPP(aclrtUnmapMem).expects(exactly(2)).will(returnValue(ACL_SUCCESS));
        MOCKER_CPP(aclrtFreePhysical)
            .expects(exactly(2))
            .with(remoteHandle)
            .will(returnValue(ACL_ERROR_RT_PARAM_INVALID))
            .then(returnValue(ACL_SUCCESS));
        MOCKER_CPP(aclrtFreePhysical).expects(once()).with(localHandle_).will(returnValue(ACL_SUCCESS));
        EXPECT_EQ(memory->ReleasePaMapping(record), HCCL_E_RUNTIME);
        EXPECT_EQ(memory->activeMappingCount_, 0U);
        EXPECT_EQ(record.paHandle, localHandle_);
        EXPECT_TRUE(paMapping->releasing);
        EXPECT_EQ(memory->ReleasePaMapping(record), HCCL_SUCCESS);
        EXPECT_EQ(memory->ReleasePaMapping(record), HCCL_SUCCESS);
        EXPECT_TRUE(memory->paMappingMap_.empty());
    }

    TEST_F(TestUbMemSymmetricMemoryWithMock, Ut_RegisterWindow_When_AddRecordFails_Expect_RetainReleased)
    {
        CollComm owner(nullptr, 0U, "ut_record_fail", ManagerCallbacks{}, CollCommInitMode::simpleMode);
        UbMemSymmetricMemory memory(&owner, nullptr, 0U, {0U, 2U});
        MockRegistration(memory);
        MOCKER_CPP(&UbMemSymmetricMemory::RegisterInternal).expects(once()).will(returnValue(HCCL_SUCCESS));
        MOCKER_CPP(&UbMemSymmetricMemory::PublishWindow).expects(once()).will(returnValue(HCCL_SUCCESS));
        MOCKER_CPP(&UbMemSymmetricMemory::AddWindowRecord).expects(once()).will(returnValue(HCCL_E_MEMORY));
        MOCKER_CPP(aclrtFreePhysical).expects(once()).with(localHandle_).will(returnValue(ACL_SUCCESS));
        EXPECT_EQ(
            memory.RegisterWindow(
                baseUserVa_, baseVaSize_, reinterpret_cast<void*>(TEST_DEVICE_WINDOW),
                reinterpret_cast<HcclComm>(&owner)),
            HCCL_E_MEMORY);
        EXPECT_TRUE(memory.paMappingMap_.empty());
        EXPECT_TRUE(memory.windowsByHandle_.empty());
    }

    TEST_F(TestUbMemSymmetricMemoryWithMock, Ut_RegisterWindow_When_PaMappingReleasing_Expect_ReuseRejected)
    {
        CheckPaMappingReuseRejected(true, 1U);
    }

    TEST_F(TestUbMemSymmetricMemoryWithMock, Ut_RegisterWindow_When_PaRefCountZero_Expect_ReuseRejected)
    {
        CheckPaMappingReuseRejected(false, 0U);
    }

    TEST_F(TestUbMemSymmetricMemoryWithMock, Ut_RegisterWindow_When_PaRefCountExhausted_Expect_ReuseRejected)
    {
        CheckPaMappingReuseRejected(false, std::numeric_limits<uint32_t>::max());
    }

    TEST_F(TestUbMemSymmetricMemoryWithMock, Ut_RegisterWindow_When_PaRangeDiffers_Expect_OnlyNewRetainReleased)
    {
        CollComm owner(nullptr, 0U, "ut_range_fail", ManagerCallbacks{}, CollCommInitMode::simpleMode);
        UbMemSymmetricMemory memory(&owner, nullptr, 0U, {0U, 2U});
        MockRegistration(memory);
        auto paMapping = std::make_shared<UbMemSymmetricMemory::PaMappingInfo>();
        paMapping->paHandle = localHandle_;
        paMapping->baseUserVa = baseUserVa_;
        paMapping->baseVaSize = baseVaSize_ * 2U;
        paMapping->refCount = 1U;
        memory.paMappingMap_.emplace(localHandle_, paMapping);
        MOCKER_CPP(aclrtFreePhysical).expects(exactly(2)).with(localHandle_).will(returnValue(ACL_SUCCESS));
        EXPECT_EQ(
            memory.RegisterWindow(
                baseUserVa_, baseVaSize_, reinterpret_cast<void*>(TEST_DEVICE_WINDOW),
                reinterpret_cast<HcclComm>(&owner)),
            HCCL_E_INTERNAL);
        EXPECT_EQ(paMapping->refCount, 1U);
        EXPECT_EQ(memory.paMappingMap_.size(), 1U);
        UbMemSymmetricMemory::WindowRecord original;
        original.paHandle = localHandle_;
        original.paMapInfo = paMapping;
        EXPECT_EQ(memory.ReleasePaMapping(original), HCCL_SUCCESS);
        EXPECT_TRUE(memory.paMappingMap_.empty());
    }

    TEST_F(TestUbMemSymmetricMemoryWithMock, Ut_ReleasePaMapping_When_UnmapFails_Expect_RetainKeptUntilUnmapped)
    {
        auto memory = MakeSymmetricMemory();
        auto paMapping = std::make_shared<UbMemSymmetricMemory::PaMappingInfo>();
        paMapping->paHandle = localHandle_;
        paMapping->refCount = 1U;
        paMapping->peerMappings = {{baseUserVa_, localHandle_, true, false}};
        memory->activeMappingCount_ = 1U;
        memory->paMappingMap_.emplace(localHandle_, paMapping);
        UbMemSymmetricMemory::WindowRecord record;
        record.paHandle = localHandle_;
        record.paMapInfo = paMapping;
        MOCKER_CPP(aclrtUnmapMem)
            .expects(exactly(2))
            .will(returnValue(ACL_ERROR_RT_PARAM_INVALID))
            .then(returnValue(ACL_SUCCESS));
        MOCKER_CPP(aclrtFreePhysical).expects(once()).with(localHandle_).will(returnValue(ACL_SUCCESS));
        EXPECT_EQ(memory->ReleasePaMapping(record), HCCL_E_RUNTIME);
        EXPECT_EQ(memory->activeMappingCount_, 1U);
        EXPECT_EQ(record.paHandle, localHandle_);
        EXPECT_EQ(memory->ReleasePaMapping(record), HCCL_SUCCESS);
        EXPECT_EQ(memory->activeMappingCount_, 0U);
        EXPECT_TRUE(memory->paMappingMap_.empty());
    }

    TEST_F(TestUbMemSymmetricMemoryWithMock, Ut_Finalize_When_RollbackCleanupFails_Expect_OtherWindowsReleased)
    {
        CheckFinalizeContinuesAfterRollbackCleanupFailure(true);
    }

    TEST_F(TestUbMemSymmetricMemoryWithMock, Ut_Finalize_When_UntrackedRetainCleanupFails_Expect_RemainUnfinalized)
    {
        CheckFinalizeContinuesAfterRollbackCleanupFailure(false);
    }

    TEST_F(TestUbMemSymmetricMemoryWithMock, Ut_Finalize_When_SharedWindowsRemain_Expect_AllRetainsReleased)
    {
        auto memory = MakeSymmetricMemory();
        auto paMapping = std::make_shared<UbMemSymmetricMemory::PaMappingInfo>();
        paMapping->paHandle = localHandle_;
        paMapping->refCount = 3U;
        paMapping->peerMappings = {{baseUserVa_, localHandle_, true, false}};
        memory->activeMappingCount_ = 1U;
        memory->paMappingMap_.emplace(localHandle_, paMapping);
        for (uint32_t i = 0; i < paMapping->refCount; ++i) {
            auto record = std::make_unique<UbMemSymmetricMemory::WindowRecord>();
            record->userVa = baseUserVa_;
            record->devWin = reinterpret_cast<void*>(TEST_DEVICE_WINDOW + i * TEST_GRANULARITY);
            record->paHandle = localHandle_;
            record->paMapInfo = paMapping;
            memory->windowsByHandle_.emplace(record->devWin, record.get());
            memory->windowsByAddress_.emplace(TEST_WINDOW_BASE, std::move(record));
        }
        MOCKER_CPP(aclrtUnmapMem).expects(once()).will(returnValue(ACL_SUCCESS));
        MOCKER_CPP(aclrtFreePhysical).expects(exactly(3)).with(localHandle_).will(returnValue(ACL_SUCCESS));
        memory->Finalize();
        EXPECT_TRUE(memory->finalized_);
        EXPECT_TRUE(memory->windowsByAddress_.empty());
        EXPECT_TRUE(memory->windowsByHandle_.empty());
        EXPECT_TRUE(memory->paMappingMap_.empty());
        EXPECT_EQ(memory->activeMappingCount_, 0U);
        memory->Finalize();
    }

    TEST_F(TestUbMemSymmetricMemoryWithMock, Ut_EnsureInit_When_InitSymmetricVaFails_Expect_ReturnError)
    {
        CollComm collComm(nullptr, 0U, "ut_ensure_init_va_fail", ManagerCallbacks{}, CollCommInitMode::simpleMode);
        const std::vector<uint32_t> ranks{0U, 2U};
        UbMemSymmetricMemory memory(&collComm, reinterpret_cast<HcommTeamHandle>(TEST_WINDOW_BASE), 0U, ranks);
        memory.agent_ = std::make_unique<UbMemSymmetricMemoryAgent>(nullptr, 0, 0U, ranks, 0U, "ut_ensure_init_va");

        MOCKER_CPP(&UbMemSymmetricMemory::InitSymmetricVa).stubs().will(returnValue(HCCL_E_INTERNAL));
        MOCKER_CPP(&UbMemSymmetricMemory::FinalizeSymmetricVa).stubs();

        EXPECT_EQ(memory.EnsureInit(), HCCL_E_INTERNAL);
    }

    TEST_F(TestUbMemSymmetricMemoryWithMock, Ut_EnsureInit_When_AgentInitFails_Expect_ReturnError)
    {
        CollComm collComm(nullptr, 0U, "ut_ensure_init_agent_fail", ManagerCallbacks{}, CollCommInitMode::simpleMode);
        const std::vector<uint32_t> ranks{0U, 2U};
        UbMemSymmetricMemory memory(&collComm, reinterpret_cast<HcommTeamHandle>(TEST_WINDOW_BASE), 0U, ranks);
        memory.agent_ = std::make_unique<UbMemSymmetricMemoryAgent>(nullptr, 0, 0U, ranks, 0U, "ut_ensure_init_agent");

        MOCKER_CPP(&UbMemSymmetricMemory::InitSymmetricVa).stubs().will(returnValue(HCCL_SUCCESS));
        MOCKER_CPP(&UbMemSymmetricMemoryAgent::Init).stubs().will(returnValue(HCCL_E_INTERNAL));
        MOCKER_CPP(&UbMemSymmetricMemory::FinalizeSymmetricVa).stubs();

        EXPECT_EQ(memory.EnsureInit(), HCCL_E_INTERNAL);
    }

    TEST_F(TestUbMemSymmetricMemoryWithMock, Ut_EnsureInit_When_GetAllMemberPidsFails_Expect_ReturnError)
    {
        CollComm collComm(nullptr, 0U, "ut_ensure_init_pids_fail", ManagerCallbacks{}, CollCommInitMode::simpleMode);
        const std::vector<uint32_t> ranks{0U, 2U};
        UbMemSymmetricMemory memory(&collComm, reinterpret_cast<HcommTeamHandle>(TEST_WINDOW_BASE), 0U, ranks);
        memory.agent_ = std::make_unique<UbMemSymmetricMemoryAgent>(nullptr, 0, 0U, ranks, 0U, "ut_ensure_init_pids");

        MOCKER_CPP(&UbMemSymmetricMemory::InitSymmetricVa).stubs().will(returnValue(HCCL_SUCCESS));
        MOCKER_CPP(&UbMemSymmetricMemoryAgent::Init).stubs().will(returnValue(HCCL_SUCCESS));
        MOCKER_CPP(&UbMemSymmetricMemory::GetAllMemberPids).stubs().will(returnValue(HCCL_E_INTERNAL));
        MOCKER_CPP(&UbMemSymmetricMemoryAgent::Finalize).stubs();
        MOCKER_CPP(&UbMemSymmetricMemory::FinalizeSymmetricVa).stubs();

        EXPECT_EQ(memory.EnsureInit(), HCCL_E_INTERNAL);
    }

} // namespace
} // namespace hccl
