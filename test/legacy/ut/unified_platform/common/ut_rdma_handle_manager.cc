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
#define protected public
#define private public
#include "socket_manager.h"
#include "rma_conn_manager.h"
#include "rma_connection.h"
#include "p2p_connection.h"
#include "types.h"
#include "socket.h"
#include "communicator_impl.h"
#include "virtual_topo.h"
#include "op_mode.h"
#include "coll_operator.h"
#include "json_parser.h"
#include "rdma_handle_manager.h"
#include "orion_adapter_rts.h"
#include "dev_rdma_connection.h"
#include "rank_table.h"
#include "timeout_exception.h"
#include "ccu_context_mgr_imp.h"
#include "ccu_res_batch_allocator_legacy.h"
#include "ccu_component.h"
#undef protected
#undef private

using namespace Hccl;

class RdmaHandleManagerTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "RdmaHandleManagerTest SetUP" << std::endl; }

    static void TearDownTestCase() { std::cout << "RdmaHandleManagerTest TearDown" << std::endl; }

    virtual void SetUp()
    {
        std::cout << "A Test case in RdmaHandleManagerTest SetUP" << std::endl;

        rdmaHandle = new int(0);
        MOCKER(HrtRaRdmaInit, RdmaHandle(HrtNetworkMode, RaInterface&))
            .stubs()
            .with(mockcpp::any(), mockcpp::any())
            .will(returnValue(rdmaHandle));

        BasePortType basePortType(PortDeploymentType::DEV_NET, ConnectProtoType::RDMA);
    }

    virtual void TearDown()
    {
        GlobalMockObject::verify();
        delete rdmaHandle;
        std::cout << "A Test case in RdmaHandleManagerTest TearDown" << std::endl;
    }

    IpAddress GetAnIpAddress()
    {
        IpAddress ipAddress("1.0.0.0");
        return ipAddress;
    }

    void* rdmaHandle;
};

TEST_F(RdmaHandleManagerTest, rdma_handle_manager_get_and_create)
{
    // Given
    u32 devicePhyId = 0;
    BasePortType basePortType(PortDeploymentType::DEV_NET, ConnectProtoType::RDMA);
    PortData localPortData(0, basePortType, 0, IpAddress());

    // when
    auto res = RdmaHandleManager::GetInstance().Get(devicePhyId, localPortData, LinkProtocol::UB_CTP);

    // then
    EXPECT_EQ(rdmaHandle, res);
}

TEST_F(RdmaHandleManagerTest, rdma_handle_manager_get_twice)
{
    // Given
    u32 devicePhyId = 0;
    BasePortType basePortType(PortDeploymentType::DEV_NET, ConnectProtoType::RDMA);
    PortData localPortData(0, basePortType, 0, IpAddress());

    // when
    auto res1 = RdmaHandleManager::GetInstance().Get(devicePhyId, localPortData, LinkProtocol::UB_CTP);
    auto res2 = RdmaHandleManager::GetInstance().Get(devicePhyId, localPortData, LinkProtocol::UB_CTP);

    // then
    EXPECT_EQ(res1, res2);
}

TEST_F(RdmaHandleManagerTest, rdma_handle_manager_get_jfc)
{
    RdmaHandle rdmaHandle = nullptr;
    HrtUbJfcMode mode;
    struct Hccl::CqCreateInfo cqInfo;
    EXPECT_THROW(RdmaHandleManager::GetInstance().GetJfcHandle(rdmaHandle, cqInfo, mode), InvalidParamsException);
    rdmaHandle = new RdmaHandle();
    EXPECT_THROW(RdmaHandleManager::GetInstance().GetJfcHandle(rdmaHandle, cqInfo, mode), InvalidParamsException);

    RdmaHandle rdmaHandle2 = nullptr;
    EXPECT_THROW(RdmaHandleManager::GetInstance().GetDieAndFuncId(rdmaHandle2), InvalidParamsException);
    delete rdmaHandle;
}

TEST_F(RdmaHandleManagerTest, rdma_handle_manager_get_token_id_handle)
{
    RdmaHandle rdmaHandle = nullptr;
    TokenIdHandle tokenIdHandle;
    EXPECT_THROW(
        RdmaHandleManager::GetInstance().GetTokenIdInfo(rdmaHandle, BufferKey<uintptr_t, u64>{0, 0}),
        InvalidParamsException);

    RdmaHandle rdmaHandle1 = (void*)0x12;
    RdmaHandleManager::GetInstance().tokenInfoMap[rdmaHandle1] = make_unique<TokenInfoManager>(0, rdmaHandle1);
    RdmaHandle rdmaHandle2 = (void*)0x1365;
    EXPECT_THROW(
        RdmaHandleManager::GetInstance().GetTokenIdInfo(rdmaHandle2, BufferKey<uintptr_t, u64>{0, 0}),
        InvalidParamsException);

    std::pair<TokenIdHandle, uint32_t> expectResult(0, 0);
    EXPECT_EQ(
        RdmaHandleManager::GetInstance().GetTokenIdInfo(rdmaHandle1, BufferKey<uintptr_t, u64>{0, 0}), expectResult);
}

// ===================== FindCachedJfcHandle / GetJfcHandle / GetJfcHandleAndCqInfo / cqInfoMap cleanup
// =====================

static void ClearJfcCqCache(RdmaHandleManager& mgr)
{
    mgr.jfcHandleMap.clear();
    mgr.cqInfoMap.clear();
}

TEST_F(RdmaHandleManagerTest, find_cached_jfc_handle_return_false_when_rdma_handle_not_exist)
{
    auto& mgr = RdmaHandleManager::GetInstance();
    ClearJfcCqCache(mgr);

    RdmaHandle handle = (void*)0x9999;
    JfcHandle outHandle = 0;
    Hccl::CqCreateInfo outCqInfo{};
    EXPECT_FALSE(mgr.FindCachedJfcHandle(handle, HrtUbJfcMode::NORMAL, outHandle, outCqInfo));

    ClearJfcCqCache(mgr);
}

TEST_F(RdmaHandleManagerTest, find_cached_jfc_handle_return_false_when_jfc_mode_not_exist)
{
    auto& mgr = RdmaHandleManager::GetInstance();
    ClearJfcCqCache(mgr);

    RdmaHandle handle = (void*)0x9999;
    mgr.jfcHandleMap[handle][HrtUbJfcMode::STARS_POLL] = 100;

    JfcHandle outHandle = 0;
    Hccl::CqCreateInfo outCqInfo{};
    EXPECT_FALSE(mgr.FindCachedJfcHandle(handle, HrtUbJfcMode::NORMAL, outHandle, outCqInfo));

    ClearJfcCqCache(mgr);
}

TEST_F(RdmaHandleManagerTest, find_cached_jfc_handle_return_true_and_fill_outputs_when_hit)
{
    auto& mgr = RdmaHandleManager::GetInstance();
    ClearJfcCqCache(mgr);

    RdmaHandle handle = (void*)0x9999;
    JfcHandle cachedJfc = 0x1234;
    Hccl::CqCreateInfo cachedCqInfo{1, 2, 3, 4, 5, 6};

    mgr.jfcHandleMap[handle][HrtUbJfcMode::NORMAL] = cachedJfc;
    mgr.cqInfoMap[cachedJfc] = cachedCqInfo;

    JfcHandle outHandle = 0;
    Hccl::CqCreateInfo outCqInfo{};
    EXPECT_TRUE(mgr.FindCachedJfcHandle(handle, HrtUbJfcMode::NORMAL, outHandle, outCqInfo));

    EXPECT_EQ(outHandle, cachedJfc);
    EXPECT_EQ(outCqInfo.va, cachedCqInfo.va);
    EXPECT_EQ(outCqInfo.id, cachedCqInfo.id);
    EXPECT_EQ(outCqInfo.cqeSize, cachedCqInfo.cqeSize);
    EXPECT_EQ(outCqInfo.cqDepth, cachedCqInfo.cqDepth);
    EXPECT_EQ(outCqInfo.swdbAddr, cachedCqInfo.swdbAddr);

    ClearJfcCqCache(mgr);
}

TEST_F(RdmaHandleManagerTest, get_jfc_handle_return_cached_and_fill_cq_info_on_hit)
{
    auto& mgr = RdmaHandleManager::GetInstance();
    ClearJfcCqCache(mgr);

    RdmaHandle handle = (void*)0x9999;
    JfcHandle cachedJfc = 0x4321;
    Hccl::CqCreateInfo cachedCqInfo{10, 20, 30, 40, 50, 60};

    mgr.jfcHandleMap[handle][HrtUbJfcMode::NORMAL] = cachedJfc;
    mgr.cqInfoMap[cachedJfc] = cachedCqInfo;

    Hccl::CqCreateInfo outCqInfo{};
    JfcHandle ret = mgr.GetJfcHandle(handle, outCqInfo, HrtUbJfcMode::NORMAL);

    EXPECT_EQ(ret, cachedJfc);
    EXPECT_EQ(outCqInfo.va, cachedCqInfo.va);
    EXPECT_EQ(outCqInfo.id, cachedCqInfo.id);
    EXPECT_EQ(outCqInfo.cqDepth, cachedCqInfo.cqDepth);

    ClearJfcCqCache(mgr);
}

TEST_F(RdmaHandleManagerTest, get_jfc_handle_create_and_cache_on_miss)
{
    auto& mgr = RdmaHandleManager::GetInstance();
    ClearJfcCqCache(mgr);

    RdmaHandle handle = (void*)0x9999;
    JfcHandle newJfc = 0x5555;
    MOCKER(HrtRaUbCreateJfc).stubs().will(returnValue(newJfc));

    Hccl::CqCreateInfo inCqInfo{100, 200, 300, 400, 500, 600};
    Hccl::CqCreateInfo outCqInfo = inCqInfo;

    JfcHandle ret = mgr.GetJfcHandle(handle, outCqInfo, HrtUbJfcMode::STARS_POLL);

    EXPECT_EQ(ret, newJfc);
    EXPECT_EQ(mgr.jfcHandleMap[handle][HrtUbJfcMode::STARS_POLL], newJfc);
    EXPECT_EQ(mgr.cqInfoMap[newJfc].va, inCqInfo.va);
    EXPECT_EQ(mgr.cqInfoMap[newJfc].id, inCqInfo.id);
    EXPECT_EQ(mgr.cqInfoMap[newJfc].cqeSize, inCqInfo.cqeSize);

    ClearJfcCqCache(mgr);
}

namespace {
constexpr u32 UBOE_TEST_DEV_FEATURE = 1U << 19;

u32 g_uboeStubDevPhyId = 0;

HrtDevEidInfo MakeUboeEidInfo()
{
    HrtDevEidInfo eidInfo{};
    eidInfo.ipAddress = IpAddress("192.168.200.1");
    eidInfo.devFeature = UBOE_TEST_DEV_FEATURE;
    return eidInfo;
}

std::vector<HrtDevEidInfo> StubUboeEidInfoList(const HRaInfo&) { return {MakeUboeEidInfo()}; }

HcclResult StubGetEidByIpOk(RdmaHandle, const std::vector<IpAddress>&, std::vector<IpAddress>& eidAddrList)
{
    eidAddrList.push_back(IpAddress("192.168.200.2"));
    return HCCL_SUCCESS;
}

HcclResult StubHrtGetDevice(s32& userDevId)
{
    userDevId = 1;
    return HCCL_SUCCESS;
}

HcclResult StubHrtGetPhyIdByUserDevId(s32, DevId& devicePhyIdOut)
{
    devicePhyIdOut = static_cast<DevId>(g_uboeStubDevPhyId);
    return HCCL_SUCCESS;
}
} // namespace

static void ClearUboeQueryCache(RdmaHandleManager& mgr, u32 devPhyId, RdmaHandle handle)
{
    mgr.rdmaHandleMap[devPhyId][LinkProtoType::UB].clear();
    mgr.uboeIpv4EidMap.clear();
    mgr.tokenInfoMap.erase(handle);
    mgr.activeHandles_.erase(handle);
}

TEST_F(RdmaHandleManagerTest, uboe_query_ctx_created_once_and_reused_across_ips)
{
    const u32 devPhyId = 21;
    auto& mgr = RdmaHandleManager::GetInstance();
    RdmaHandle fakeHandle = reinterpret_cast<void*>(0xABCD0001);
    g_uboeStubDevPhyId = devPhyId;

    MOCKER(HrtGetUboeFlagEnable).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER(HrtGetDevice).stubs().will(invoke(StubHrtGetDevice));
    MOCKER(HrtGetDevicePhyIdByUserDevId).stubs().will(invoke(StubHrtGetPhyIdByUserDevId));
    MOCKER(HrtRaGetDevEidInfoList).stubs().will(invoke(StubUboeEidInfoList));
    MOCKER(HrtRaUbCtxInit).expects(exactly(1)).will(returnValue(fakeHandle));
    MOCKER(HrtRaGetEidByIp).stubs().will(invoke(StubGetEidByIpOk));

    IpAddress eidAddr1;
    mgr.UboeIpv4ToEid(IpAddress("10.10.1.1"), eidAddr1, devPhyId);
    IpAddress eidAddr2;
    mgr.UboeIpv4ToEid(IpAddress("10.10.1.2"), eidAddr2, devPhyId);

    EXPECT_EQ(eidAddr1, IpAddress("192.168.200.2"));
    EXPECT_EQ(eidAddr2, IpAddress("192.168.200.2"));
    EXPECT_EQ(mgr.rdmaHandleMap[devPhyId][LinkProtoType::UB].size(), 1U);

    ClearUboeQueryCache(mgr, devPhyId, fakeHandle);
}

TEST_F(RdmaHandleManagerTest, uboe_query_ctx_destroyed_on_deinit)
{
    const u32 devPhyId = 22;
    auto& mgr = RdmaHandleManager::GetInstance();
    RdmaHandle fakeHandle = reinterpret_cast<void*>(0xABCD0002);
    g_uboeStubDevPhyId = devPhyId;

    MOCKER(HrtGetUboeFlagEnable).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER(HrtGetDevice).stubs().will(invoke(StubHrtGetDevice));
    MOCKER(HrtGetDevicePhyIdByUserDevId).stubs().will(invoke(StubHrtGetPhyIdByUserDevId));
    MOCKER(HrtRaGetDevEidInfoList).stubs().will(invoke(StubUboeEidInfoList));
    MOCKER(HrtRaUbCtxInit).stubs().will(returnValue(fakeHandle));
    MOCKER(HrtRaGetEidByIp).stubs().will(invoke(StubGetEidByIpOk));
    MOCKER(HrtRaUbCtxDestroy).expects(exactly(1));

    IpAddress eidAddr;
    mgr.UboeIpv4ToEid(IpAddress("10.10.2.1"), eidAddr, devPhyId);
    EXPECT_EQ(mgr.rdmaHandleMap[devPhyId][LinkProtoType::UB].size(), 1U);

    mgr.DeInit(devPhyId);

    EXPECT_EQ(mgr.rdmaHandleMap[devPhyId][LinkProtoType::UB].size(), 0U);
    EXPECT_EQ(mgr.activeHandles_.count(fakeHandle), 0U);
    mgr.uboeIpv4EidMap.clear();
}

TEST_F(RdmaHandleManagerTest, uboe_query_failure_keeps_ctx_for_reuse)
{
    const u32 devPhyId = 23;
    auto& mgr = RdmaHandleManager::GetInstance();
    RdmaHandle fakeHandle = reinterpret_cast<void*>(0xABCD0003);
    g_uboeStubDevPhyId = devPhyId;

    MOCKER(HrtGetUboeFlagEnable).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER(HrtGetDevice).stubs().will(invoke(StubHrtGetDevice));
    MOCKER(HrtGetDevicePhyIdByUserDevId).stubs().will(invoke(StubHrtGetPhyIdByUserDevId));
    MOCKER(HrtRaGetDevEidInfoList).stubs().will(invoke(StubUboeEidInfoList));
    MOCKER(HrtRaUbCtxInit).expects(exactly(1)).will(returnValue(fakeHandle));
    MOCKER(HrtRaGetEidByIp).stubs().will(returnValue(HCCL_E_INTERNAL));

    IpAddress eidAddr;
    IpAddress defaultAddr;
    mgr.UboeIpv4ToEid(IpAddress("10.10.3.1"), eidAddr, devPhyId);
    EXPECT_EQ(eidAddr, defaultAddr);

    mgr.UboeIpv4ToEid(IpAddress("10.10.3.2"), eidAddr, devPhyId);

    EXPECT_EQ(mgr.rdmaHandleMap[devPhyId][LinkProtoType::UB].size(), 1U);
    ClearUboeQueryCache(mgr, devPhyId, fakeHandle);
}

TEST_F(RdmaHandleManagerTest, get_uboe_branch_converts_before_lock)
{
    const u32 devPhyId = 24;
    auto& mgr = RdmaHandleManager::GetInstance();
    RdmaHandle fakeCtxHandle = reinterpret_cast<void*>(0xABCD0004);
    g_uboeStubDevPhyId = devPhyId;

    MOCKER(HrtGetUboeFlagEnable).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER(HrtGetDevice).stubs().will(invoke(StubHrtGetDevice));
    MOCKER(HrtGetDevicePhyIdByUserDevId).stubs().will(invoke(StubHrtGetPhyIdByUserDevId));
    MOCKER(HrtRaGetDevEidInfoList).stubs().will(invoke(StubUboeEidInfoList));
    MOCKER(HrtRaUbCtxInit).expects(exactly(2)).will(returnValue(fakeCtxHandle));
    MOCKER(HrtRaGetEidByIp).stubs().will(invoke(StubGetEidByIpOk));

    BasePortType basePortType(PortDeploymentType::DEV_NET, ConnectProtoType::UB);
    PortData localPortData(0, basePortType, 0, IpAddress("10.10.4.1"));
    RdmaHandle res = mgr.Get(devPhyId, localPortData, LinkProtocol::UBOE);

    EXPECT_EQ(res, fakeCtxHandle);
    EXPECT_EQ(mgr.uboeIpv4EidMap.count(IpAddress("10.10.4.1")), 1U);
    EXPECT_EQ(mgr.rdmaHandleMap[devPhyId][LinkProtoType::UB].size(), 2U);

    ClearUboeQueryCache(mgr, devPhyId, fakeCtxHandle);
}

TEST_F(RdmaHandleManagerTest, uboe_query_rejects_invalid_dev_phy_id)
{
    auto& mgr = RdmaHandleManager::GetInstance();
    const u32 invalidDevPhyId = static_cast<u32>(mgr.rdmaHandleMap.size()) + 1U;
    g_uboeStubDevPhyId = invalidDevPhyId;

    MOCKER(HrtGetUboeFlagEnable).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER(HrtGetDevice).stubs().will(invoke(StubHrtGetDevice));
    MOCKER(HrtGetDevicePhyIdByUserDevId).stubs().will(invoke(StubHrtGetPhyIdByUserDevId));
    MOCKER(HrtRaGetDevEidInfoList).stubs().will(invoke(StubUboeEidInfoList));
    MOCKER(HrtRaUbCtxInit).expects(never());

    IpAddress eidAddr;
    IpAddress defaultAddr;
    mgr.UboeIpv4ToEid(IpAddress("10.10.5.1"), eidAddr, invalidDevPhyId);

    EXPECT_EQ(eidAddr, defaultAddr);
    EXPECT_TRUE(mgr.uboeIpv4EidMap.empty());
}

TEST_F(RdmaHandleManagerTest, uboe_query_rejects_null_ctx_handle)
{
    const u32 devPhyId = 25;
    auto& mgr = RdmaHandleManager::GetInstance();
    g_uboeStubDevPhyId = devPhyId;

    MOCKER(HrtGetUboeFlagEnable).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER(HrtGetDevice).stubs().will(invoke(StubHrtGetDevice));
    MOCKER(HrtGetDevicePhyIdByUserDevId).stubs().will(invoke(StubHrtGetPhyIdByUserDevId));
    MOCKER(HrtRaGetDevEidInfoList).stubs().will(invoke(StubUboeEidInfoList));
    MOCKER(HrtRaUbCtxInit).stubs().will(returnValue(static_cast<RdmaHandle>(nullptr)));
    MOCKER(HrtRaGetEidByIp).expects(never());

    IpAddress eidAddr;
    IpAddress defaultAddr;
    mgr.UboeIpv4ToEid(IpAddress("10.10.6.1"), eidAddr, devPhyId);

    EXPECT_EQ(eidAddr, defaultAddr);
    EXPECT_TRUE(mgr.rdmaHandleMap[devPhyId][LinkProtoType::UB].empty());
    EXPECT_EQ(mgr.tokenInfoMap.count(nullptr), 0U);
    EXPECT_EQ(mgr.activeHandles_.count(nullptr), 0U);
    EXPECT_TRUE(mgr.uboeIpv4EidMap.empty());
}

// ===================== GetByGidInfo / CreateByGidInfo（GID 独立键空间） =====================

namespace {
constexpr const char* GID_TEST_DESC = "hca0:3";

HcclResult StubHrtRaRdmaInitByGidOk(HrtNetworkMode, u32, const std::string&, RdmaHandle& handle)
{
    handle = reinterpret_cast<void*>(0x6D000001);
    return HCCL_SUCCESS;
}

HcclResult StubHrtRaRdmaInitByGidFail(HrtNetworkMode, u32, const std::string&, RdmaHandle& handle)
{
    handle = nullptr;
    return HCCL_E_INTERNAL;
}

HcclResult StubHrtRaRdmaInitByGidNullHandle(HrtNetworkMode, u32, const std::string&, RdmaHandle& handle)
{
    handle = nullptr;
    return HCCL_SUCCESS;
}

void ClearGidCache(RdmaHandleManager& mgr, u32 devPhyId)
{
    if (devPhyId < mgr.rdmaGidInfoHandleMap.size()) {
        for (auto& protoMap : mgr.rdmaGidInfoHandleMap[devPhyId]) {
            protoMap.clear();
        }
    }
    mgr.netWorkModeMap.clear();
    mgr.tokenInfoMap.clear();
    mgr.activeHandles_.clear();
}
} // namespace

TEST_F(RdmaHandleManagerTest, get_by_gid_creates_handle_on_miss_and_reuses_on_hit)
{
    const u32 devPhyId = 31;
    auto& mgr = RdmaHandleManager::GetInstance();
    ClearGidCache(mgr, devPhyId);

    MOCKER(HrtRaRdmaInitByGidInfo, HcclResult(HrtNetworkMode, u32, const std::string&, RdmaHandle&))
        .expects(exactly(1))
        .will(invoke(StubHrtRaRdmaInitByGidOk));

    RdmaHandle handle = nullptr;
    EXPECT_EQ(
        mgr.GetByGidInfo(devPhyId, LinkProtoType::RDMA, GID_TEST_DESC, PortDeploymentType::HOST_NET, handle),
        HCCL_SUCCESS);
    EXPECT_NE(handle, nullptr);
    EXPECT_EQ(mgr.rdmaGidInfoHandleMap[devPhyId][LinkProtoType::RDMA].count(GID_TEST_DESC), 1U);

    RdmaHandle handle2 = nullptr;
    EXPECT_EQ(
        mgr.GetByGidInfo(devPhyId, LinkProtoType::RDMA, GID_TEST_DESC, PortDeploymentType::HOST_NET, handle2),
        HCCL_SUCCESS);
    EXPECT_EQ(handle, handle2);

    ClearGidCache(mgr, devPhyId);
}

TEST_F(RdmaHandleManagerTest, get_by_gid_passes_raw_gid_desc_to_adapter)
{
    const u32 devPhyId = 32;
    auto& mgr = RdmaHandleManager::GetInstance();
    ClearGidCache(mgr, devPhyId);

    MOCKER(HrtRaRdmaInitByGidInfo, HcclResult(HrtNetworkMode, u32, const std::string&, RdmaHandle&))
        .expects(exactly(1))
        .will(invoke(StubHrtRaRdmaInitByGidFail));

    RdmaHandle handle = reinterpret_cast<void*>(0x1);
    EXPECT_EQ(
        mgr.GetByGidInfo(devPhyId, LinkProtoType::RDMA, "hca0", PortDeploymentType::HOST_NET, handle), HCCL_E_INTERNAL);
    EXPECT_EQ(handle, nullptr);
    EXPECT_TRUE(mgr.rdmaGidInfoHandleMap[devPhyId][LinkProtoType::RDMA].empty());

    ClearGidCache(mgr, devPhyId);
}

TEST_F(RdmaHandleManagerTest, get_by_gid_rejects_non_rdma_protocol)
{
    const u32 devPhyId = 33;
    auto& mgr = RdmaHandleManager::GetInstance();
    ClearGidCache(mgr, devPhyId);

    MOCKER(HrtRaRdmaInitByGidInfo, HcclResult(HrtNetworkMode, u32, const std::string&, RdmaHandle&)).expects(never());

    RdmaHandle handle = nullptr;
    EXPECT_EQ(
        mgr.GetByGidInfo(devPhyId, LinkProtoType::HCCS_PCIE, GID_TEST_DESC, PortDeploymentType::HOST_NET, handle),
        HCCL_E_NOT_SUPPORT);

    ClearGidCache(mgr, devPhyId);
}

TEST_F(RdmaHandleManagerTest, get_by_gid_rejects_invalid_dev_phy_id)
{
    auto& mgr = RdmaHandleManager::GetInstance();
    const u32 invalidDevPhyId = static_cast<u32>(mgr.rdmaGidInfoHandleMap.size()) + 1U;

    MOCKER(HrtRaRdmaInitByGidInfo, HcclResult(HrtNetworkMode, u32, const std::string&, RdmaHandle&)).expects(never());

    RdmaHandle handle = nullptr;
    EXPECT_EQ(
        mgr.GetByGidInfo(invalidDevPhyId, LinkProtoType::RDMA, GID_TEST_DESC, PortDeploymentType::HOST_NET, handle),
        HCCL_E_PARA);
    EXPECT_EQ(handle, nullptr);
}

TEST_F(RdmaHandleManagerTest, get_by_gid_propagates_init_failure)
{
    const u32 devPhyId = 34;
    auto& mgr = RdmaHandleManager::GetInstance();
    ClearGidCache(mgr, devPhyId);

    MOCKER(HrtRaRdmaInitByGidInfo, HcclResult(HrtNetworkMode, u32, const std::string&, RdmaHandle&))
        .expects(exactly(1))
        .will(invoke(StubHrtRaRdmaInitByGidFail));

    RdmaHandle handle = reinterpret_cast<void*>(0x2);
    EXPECT_EQ(
        mgr.GetByGidInfo(devPhyId, LinkProtoType::RDMA, GID_TEST_DESC, PortDeploymentType::HOST_NET, handle),
        HCCL_E_INTERNAL);
    EXPECT_EQ(handle, nullptr); // CreateByGidInfo 入口先置空出参，失败路径不再回填
    EXPECT_TRUE(mgr.rdmaGidInfoHandleMap[devPhyId][LinkProtoType::RDMA].empty());

    ClearGidCache(mgr, devPhyId);
}

TEST_F(RdmaHandleManagerTest, get_by_gid_rejects_non_host_net_deploy_type)
{
    const u32 devPhyId = 35;
    auto& mgr = RdmaHandleManager::GetInstance();
    ClearGidCache(mgr, devPhyId);

    MOCKER(HrtRaRdmaInitByGidInfo, HcclResult(HrtNetworkMode, u32, const std::string&, RdmaHandle&)).expects(never());

    RdmaHandle handle = nullptr;
    EXPECT_EQ(
        mgr.GetByGidInfo(devPhyId, LinkProtoType::RDMA, GID_TEST_DESC, PortDeploymentType::DEV_NET, handle),
        HCCL_E_NOT_SUPPORT);

    ClearGidCache(mgr, devPhyId);
}

TEST_F(RdmaHandleManagerTest, get_by_gid_rejects_null_handle_on_success)
{
    const u32 devPhyId = 36;
    auto& mgr = RdmaHandleManager::GetInstance();
    ClearGidCache(mgr, devPhyId);

    MOCKER(HrtRaRdmaInitByGidInfo, HcclResult(HrtNetworkMode, u32, const std::string&, RdmaHandle&))
        .expects(exactly(1))
        .will(invoke(StubHrtRaRdmaInitByGidNullHandle));

    RdmaHandle handle = reinterpret_cast<void*>(0x3);
    EXPECT_EQ(
        mgr.GetByGidInfo(devPhyId, LinkProtoType::RDMA, GID_TEST_DESC, PortDeploymentType::HOST_NET, handle),
        HCCL_E_PTR);
    EXPECT_EQ(handle, nullptr);
    EXPECT_TRUE(mgr.rdmaGidInfoHandleMap[devPhyId][LinkProtoType::RDMA].empty());

    ClearGidCache(mgr, devPhyId);
}

// DestroyGidHandles：清理 GID 独立键空间，对 RDMA 句柄执行反初始化与 token 销毁
TEST_F(RdmaHandleManagerTest, destroy_gid_handles_clears_gid_handle_map)
{
    const u32 devPhyId = 37;
    auto& mgr = RdmaHandleManager::GetInstance();
    ClearGidCache(mgr, devPhyId);

    MOCKER(HrtRaRdmaInitByGidInfo, HcclResult(HrtNetworkMode, u32, const std::string&, RdmaHandle&))
        .stubs()
        .will(invoke(StubHrtRaRdmaInitByGidOk));
    MOCKER(HrtRaRdmaDeInit, void(RdmaHandle, HrtNetworkMode)).stubs();

    RdmaHandle handle = nullptr;
    ASSERT_EQ(
        mgr.GetByGidInfo(devPhyId, LinkProtoType::RDMA, GID_TEST_DESC, PortDeploymentType::HOST_NET, handle),
        HCCL_SUCCESS);
    ASSERT_NE(handle, nullptr);
    ASSERT_EQ(mgr.rdmaGidInfoHandleMap[devPhyId][LinkProtoType::RDMA].count(GID_TEST_DESC), 1U);

    mgr.DestroyGidHandles();
    EXPECT_TRUE(mgr.rdmaGidInfoHandleMap.empty());

    ClearGidCache(mgr, devPhyId);
}
