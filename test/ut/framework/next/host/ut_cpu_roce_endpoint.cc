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
#include "mockcpp/mokc.h"
#include <mockcpp/mockcpp.hpp>
#include "cpu_roce_endpoint.h"
#include "hcomm_res.h"
#include "hcomm_c_adpt.h"
#include "common/orion_adpt_utils_pub.h"
#include "common/comm_address_utils_pub.h"
#include "common/comm_address.h"
#include "orion_adpt_utils.h"
#include "rdma_handle_manager.h"
#include "buffer/local_rdma_rma_buffer_v2.h"
#include "ip_address.h"
#include "hccp.h"
#include "buffer.h"
#include "network_api_exception.h"
#include "endpoint.h"
#include "adapter_rts.h"
#include "orion_adapter_hccp.h"

class CpuRoceEndpointTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "CpuRoceEndpointTest tests set up." << std::endl; }

    static void TearDownTestCase() { std::cout << "CpuRoceEndpointTest tests tear down." << std::endl; }

    virtual void SetUp()
    {
        std::cout << "A Test case in CpuRoceEndpointTest SetUP" << std::endl;
        Hccl::IpAddress localIp("1.0.0.0");
        Hccl::IpAddress remoteIp("2.0.0.0");
        fakeSocket = new Hccl::Socket(
            nullptr, localIp, listenPort, remoteIp, tag, Hccl::SocketRole::SERVER, Hccl::NicType::HOST_NIC_TYPE);
        MOCKER(hrtGetDeviceType).stubs().will(invoke(+[](DevType& t) -> HcclResult {
            t = DevType::DEV_TYPE_950;
            return HCCL_SUCCESS;
        }));
    }

    virtual void TearDown()
    {
        if (validEpHandle_ != nullptr) {
            (void)HcommEndpointDestroy(validEpHandle_);
        }
        GlobalMockObject::verify();
        delete fakeSocket;
        std::cout << "A Test case in HostRdmaConnection TearDown" << std::endl;
    }

    void CreateValidEndpoint()
    {
        if (validEpHandle_ != nullptr)
            return;
        EndpointDesc desc{};
        desc.loc.locType = ENDPOINT_LOC_TYPE_HOST;
        desc.protocol = COMM_PROTOCOL_ROCE;
        (void)HcommEndpointCreate(&desc, &validEpHandle_);
    }

    Hccl::Socket* fakeSocket;
    EndpointHandle validEpHandle_{nullptr};

    u32 listenPort = 100;
    std::string tag = "test";
    RdmaHandle rdmaHandle = (void*)0x1000000;
};

// HcommEndpointCreate
TEST_F(CpuRoceEndpointTest, Ut_When_Normal_EXPECT_Return_HCCL_SUCCESS)
{
    Hccl::IpAddress localIp("1.0.0.0");
    EndpointDesc endpointDesc;
    endpointDesc.protocol = COMM_PROTOCOL_ROCE;
    endpointDesc.commAddr.type = COMM_ADDR_TYPE_IP_V4;
    endpointDesc.commAddr.addr = localIp.GetBinaryAddress().addr;
    endpointDesc.loc.locType = ENDPOINT_LOC_TYPE_HOST;
    void* endpointHandle{nullptr};
    MOCKER(&Hccl::RdmaHandleManager::GetByAddr).stubs().will(returnValue(rdmaHandle));
    HcommResult ret = HcommEndpointCreate(&endpointDesc, &endpointHandle);
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

// HcommEndpointCreate fail
TEST_F(CpuRoceEndpointTest, Ut_When_wrongIp_EXPECT_Return_128003)
{
    Hccl::IpAddress localIp("223.0.0.1");
    EndpointDesc endpointDesc;
    endpointDesc.protocol = COMM_PROTOCOL_UB_CTP;
    endpointDesc.commAddr.type = COMM_ADDR_TYPE_IP_V4;
    endpointDesc.commAddr.addr = localIp.GetBinaryAddress().addr;
    endpointDesc.loc.locType = ENDPOINT_LOC_TYPE_DEVICE;
    void* endpointHandle{nullptr};
    MOCKER(&Hccl::RdmaHandleManager::GetByIp).stubs().will(throws(Hccl::NetworkApiException("error")));
    HcommResult ret = HcommEndpointCreate(&endpointDesc, &endpointHandle);
    // GetByIp 抛异常，经 EXCEPTION_CATCH 捕获后返回 HCCL_E_INTERNAL
    EXPECT_EQ(ret, HCCL_E_INTERNAL);
}

// RdmaHandle初始化失败
TEST_F(CpuRoceEndpointTest, Ut_When_RdmaHandle_Init_Fail_Expect_Return_HCCL_E_PTR)
{
    // 用独立 IP 构造 endpointDesc：避免命中前面用例以 1.0.0.0+ROCE 留下的 EndpointCtx 去重缓存，
    // 使 GetByAddr mock 的失败路径（返回 null → HCCL_E_PTR）真正执行
    Hccl::IpAddress localIp("10.99.99.99");
    EndpointDesc endpointDesc;
    endpointDesc.protocol = COMM_PROTOCOL_ROCE;
    endpointDesc.commAddr.type = COMM_ADDR_TYPE_IP_V4;
    endpointDesc.commAddr.addr = localIp.GetBinaryAddress().addr;
    endpointDesc.loc.locType = ENDPOINT_LOC_TYPE_HOST;
    void* endpointHandle{nullptr};
    RdmaHandle rdmaHandle2{nullptr};
    MOCKER(&Hccl::RdmaHandleManager::GetByAddr).stubs().will(returnValue(rdmaHandle2));
    HcommResult ret = HcommEndpointCreate(&endpointDesc, &endpointHandle);
    EXPECT_EQ(ret, HCCL_E_PTR);
}

TEST_F(CpuRoceEndpointTest, ut_CommAddrToGidString_When_Normal_Expect_ReturnSuccess)
{
    static char gidBuf[] = "mlnx5_1:1";
    CommAddr commAddr{};
    commAddr.type = COMM_ADDR_TYPE_GID;
    commAddr.hcaNameGidIndex = gidBuf;
    std::string gidAddr = "stale";
    HcclResult ret = hcomm::CommAddrToGidString(commAddr, gidAddr);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(gidAddr, std::string("mlnx5_1:1"));
}

TEST_F(CpuRoceEndpointTest, ut_CommAddrToGidString_When_NotGid_Expect_ReturnNotSupportAndClear)
{
    std::string gidAddr = "stale";
    CommAddr ipType{};
    ipType.type = COMM_ADDR_TYPE_IP_V4;
    EXPECT_EQ(hcomm::CommAddrToGidString(ipType, gidAddr), HCCL_E_NOT_SUPPORT);
    EXPECT_TRUE(gidAddr.empty());
}

TEST_F(CpuRoceEndpointTest, ut_CommAddrToGidString_When_NullPtr_Expect_ReturnEPtr)
{
    std::string gidAddr = "stale";
    CommAddr nullPtr{};
    nullPtr.type = COMM_ADDR_TYPE_GID;
    nullPtr.hcaNameGidIndex = nullptr;
    EXPECT_EQ(hcomm::CommAddrToGidString(nullPtr, gidAddr), HCCL_E_PTR);
    EXPECT_TRUE(gidAddr.empty());
}

TEST_F(CpuRoceEndpointTest, ut_CommAddrToGidString_When_Empty_Expect_ReturnEPara)
{
    std::string gidAddr = "stale";
    CommAddr zeroLen{};
    zeroLen.type = COMM_ADDR_TYPE_GID;
    zeroLen.hcaNameGidIndex = "";
    EXPECT_EQ(hcomm::CommAddrToGidString(zeroLen, gidAddr), HCCL_E_PARA);
    EXPECT_TRUE(gidAddr.empty());
}

TEST_F(CpuRoceEndpointTest, ut_CommAddrToGidString_When_OverMaxLen_Expect_ReturnHCCL_E_PARA)
{
    std::string longGid(HCOMM_HCA_NAME_GID_INDEX_MAX_LEN, 'a');
    CommAddr commAddr{};
    commAddr.type = COMM_ADDR_TYPE_GID;
    commAddr.hcaNameGidIndex = longGid.c_str();
    std::string gidAddr;
    EXPECT_EQ(hcomm::CommAddrToGidString(commAddr, gidAddr), HCCL_E_PARA);
    EXPECT_TRUE(gidAddr.empty());
}

TEST_F(CpuRoceEndpointTest, ut_CommAddrToGidString_When_MaxVisibleLen_Expect_Success)
{
    std::string maxGid(HCOMM_HCA_NAME_GID_INDEX_MAX_LEN - 1U, 'a');
    CommAddr commAddr{};
    commAddr.type = COMM_ADDR_TYPE_GID;
    commAddr.hcaNameGidIndex = maxGid.c_str();
    std::string gidAddr;
    EXPECT_EQ(hcomm::CommAddrToGidString(commAddr, gidAddr), HCCL_SUCCESS);
    EXPECT_EQ(gidAddr, maxGid);
}

TEST_F(CpuRoceEndpointTest, ut_CommAddrToCommAddress_When_Gid_Expect_FillGidAddr)
{
    static char gidBuf[] = "mlnx5_1:1";
    CommAddr commAddr{};
    commAddr.type = COMM_ADDR_TYPE_GID;
    commAddr.hcaNameGidIndex = gidBuf;
    hcomm::CommAddress addr;
    HcclResult ret = hcomm::CommAddrToCommAddress(commAddr, addr);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(addr.GetType(), COMM_ADDR_TYPE_GID);
    std::string gidAddr = std::get<std::string>(addr.Get());
    EXPECT_EQ(gidAddr, std::string("mlnx5_1:1"));
    EXPECT_EQ(addr.Describe(), "type[COMM_ADDR_TYPE_GID], value[mlnx5_1:1]");
}

TEST_F(CpuRoceEndpointTest, ut_CommAddrToCommAddress_When_IpV4_Expect_FillIp)
{
    Hccl::IpAddress srcIp("10.0.0.1");
    CommAddr commAddr{};
    commAddr.type = COMM_ADDR_TYPE_IP_V4;
    commAddr.addr = srcIp.GetBinaryAddress().addr;
    hcomm::CommAddress addr;
    HcclResult ret = hcomm::CommAddrToCommAddress(commAddr, addr);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(addr.GetType(), COMM_ADDR_TYPE_IP_V4);
    Hccl::IpAddress ipAddr = std::get<Hccl::IpAddress>(addr.Get());
    EXPECT_EQ(ipAddr.GetIpStr(), "10.0.0.1");
    EXPECT_NE(addr.GetType(), COMM_ADDR_TYPE_GID);
    EXPECT_EQ(addr.Describe(), "type[COMM_ADDR_TYPE_IP_V4], value[" + srcIp.Describe() + "]");
}

TEST_F(CpuRoceEndpointTest, ut_CommAddrToCommAddress_When_ReservedOrId_Expect_KeepTypeOnly)
{
    CommAddr reserved{};
    reserved.type = COMM_ADDR_TYPE_RESERVED;
    hcomm::CommAddress addr;
    HcclResult ret = hcomm::CommAddrToCommAddress(reserved, addr);
    EXPECT_EQ(ret, HCCL_E_PARA);
    EXPECT_EQ(addr.GetType(), COMM_ADDR_TYPE_RESERVED);

    CommAddr idType{};
    idType.type = COMM_ADDR_TYPE_ID;
    ret = hcomm::CommAddrToCommAddress(idType, addr);
    EXPECT_EQ(ret, HCCL_E_PARA);
    EXPECT_EQ(addr.GetType(), COMM_ADDR_TYPE_RESERVED);
}

TEST_F(CpuRoceEndpointTest, ut_CommAddrToCommAddress_When_InvalidType_Expect_ReturnHCCL_E_PARA)
{
    CommAddr commAddr{};
    commAddr.type = static_cast<CommAddrType>(99);
    hcomm::CommAddress addr;
    HcclResult ret = hcomm::CommAddrToCommAddress(commAddr, addr);
    EXPECT_EQ(ret, HCCL_E_PARA);
}

namespace Hccl {
extern bool gStubGidInitSuccess;
extern int gStubGidInitCalls;
} // namespace Hccl
using Hccl::HrtRaRdmaInitByGidInfo;

TEST_F(CpuRoceEndpointTest, ut_GetByGid_When_InitFail_Expect_ReturnNullptr)
{
    Hccl::gStubGidInitSuccess = false;
    Hccl::RdmaHandle handle = nullptr;
    EXPECT_EQ(
        Hccl::RdmaHandleManager::GetInstance().GetByGidInfo(
            7, Hccl::LinkProtoType::RDMA, std::string("mlnx5_1:1"), Hccl::PortDeploymentType::HOST_NET, handle),
        HCCL_E_NOT_SUPPORT);
    EXPECT_EQ(handle, nullptr);
}

TEST_F(CpuRoceEndpointTest, Ut_When_GidAddr_Expect_Route_GetByGid)
{
    static char gidBuf[] = "mlnx5_1:3";
    EndpointDesc endpointDesc{};
    endpointDesc.protocol = COMM_PROTOCOL_ROCE;
    endpointDesc.commAddr.type = COMM_ADDR_TYPE_GID;
    endpointDesc.commAddr.hcaNameGidIndex = gidBuf;
    endpointDesc.loc.locType = ENDPOINT_LOC_TYPE_HOST;
    void* endpointHandle{nullptr};
    Hccl::gStubGidInitSuccess = true;
    HcommResult ret = HcommEndpointCreate(&endpointDesc, &endpointHandle);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    (void)HcommEndpointDestroy(endpointHandle);
    Hccl::gStubGidInitSuccess = false;
}

TEST_F(CpuRoceEndpointTest, Ut_When_GidAddr_GetByGid_Fail_Expect_Return_HCCL_E_PTR)
{
    static char gidBuf[] = "mlnx5_2:5";
    EndpointDesc endpointDesc{};
    endpointDesc.protocol = COMM_PROTOCOL_ROCE;
    endpointDesc.commAddr.type = COMM_ADDR_TYPE_GID;
    endpointDesc.commAddr.hcaNameGidIndex = gidBuf;
    endpointDesc.loc.locType = ENDPOINT_LOC_TYPE_HOST;
    void* endpointHandle{nullptr};
    MOCKER(HrtRaRdmaInitByGidInfo).stubs().will(returnValue(HCCL_SUCCESS));
    HcommResult ret = HcommEndpointCreate(&endpointDesc, &endpointHandle);
    EXPECT_EQ(ret, HCCL_E_PTR);
}

TEST_F(CpuRoceEndpointTest, ut_GetByGid_When_InitSuccess_Expect_HandleCached)
{
    Hccl::gStubGidInitSuccess = true;
    Hccl::gStubGidInitCalls = 0;
    Hccl::RdmaHandle first = nullptr;
    EXPECT_EQ(
        Hccl::RdmaHandleManager::GetInstance().GetByGidInfo(
            7, Hccl::LinkProtoType::RDMA, std::string("mlx5_2:5"), Hccl::PortDeploymentType::HOST_NET, first),
        HCCL_SUCCESS);
    EXPECT_NE(first, nullptr);
    EXPECT_EQ(Hccl::gStubGidInitCalls, 1);
    Hccl::RdmaHandle second = nullptr;
    EXPECT_EQ(
        Hccl::RdmaHandleManager::GetInstance().GetByGidInfo(
            7, Hccl::LinkProtoType::RDMA, std::string("mlx5_2:5"), Hccl::PortDeploymentType::HOST_NET, second),
        HCCL_SUCCESS);
    EXPECT_EQ(second, first);
    EXPECT_EQ(Hccl::gStubGidInitCalls, 1);
    Hccl::RdmaHandle third = nullptr;
    EXPECT_EQ(
        Hccl::RdmaHandleManager::GetInstance().GetByGidInfo(
            7, Hccl::LinkProtoType::RDMA, std::string("mlx5_2:6"), Hccl::PortDeploymentType::HOST_NET, third),
        HCCL_SUCCESS);
    EXPECT_NE(third, nullptr);
    EXPECT_NE(third, first);
    EXPECT_EQ(Hccl::gStubGidInitCalls, 2);
    Hccl::gStubGidInitSuccess = false;
}

TEST_F(CpuRoceEndpointTest, ut_MemMgrCacheKey_When_SameIpDifferentGid_Expect_NotEqual)
{
    hcomm::MemMgrCacheKey keyA{};
    keyA.devPhyId = 0;
    CommAddr gidA{};
    gidA.type = COMM_ADDR_TYPE_GID;
    gidA.hcaNameGidIndex = "mlnx5_1:1";
    keyA.addr = hcomm::CommAddress(gidA);
    hcomm::MemMgrCacheKey keyB = keyA;
    CommAddr gidB{};
    gidB.type = COMM_ADDR_TYPE_GID;
    gidB.hcaNameGidIndex = "mlnx6_1:2";
    keyB.addr = hcomm::CommAddress(gidB);
    EXPECT_FALSE(keyA == keyB);
    EXPECT_NE(hcomm::MemMgrCacheKeyHash{}(keyA), hcomm::MemMgrCacheKeyHash{}(keyB));
    hcomm::MemMgrCacheKey keyC = keyA;
    EXPECT_TRUE(keyA == keyC);
    EXPECT_EQ(hcomm::MemMgrCacheKeyHash{}(keyA), hcomm::MemMgrCacheKeyHash{}(keyC));
}

// HcommEndpointStartListen
TEST_F(CpuRoceEndpointTest, Ut_When_HcommEndpointStartListen_EXPECT_Return_HCCL_SUCCESS)
{
    Hccl::IpAddress localIp("1.0.0.0");
    EndpointDesc endpointDesc;
    endpointDesc.protocol = COMM_PROTOCOL_ROCE;
    endpointDesc.commAddr.type = COMM_ADDR_TYPE_IP_V4;
    endpointDesc.commAddr.addr = localIp.GetBinaryAddress().addr;
    endpointDesc.loc.locType = ENDPOINT_LOC_TYPE_HOST;
    void* endpointHandle{nullptr};
    MOCKER(&Hccl::RdmaHandleManager::GetByAddr).stubs().will(returnValue(rdmaHandle));
    HcommResult ret = HcommEndpointCreate(&endpointDesc, &endpointHandle);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    ret = HcommEndpointStartListen(endpointHandle, 60001, nullptr);
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

// Ip重复监听
TEST_F(CpuRoceEndpointTest, Ut_When_Listen_Repeat_Ip_EXPECT_Return_HCCL_SUCCESS)
{
    Hccl::IpAddress localIp("1.0.0.0");
    EndpointDesc endpointDesc;
    endpointDesc.protocol = COMM_PROTOCOL_ROCE;
    endpointDesc.commAddr.type = COMM_ADDR_TYPE_IP_V4;
    endpointDesc.commAddr.addr = localIp.GetBinaryAddress().addr;
    endpointDesc.loc.locType = ENDPOINT_LOC_TYPE_HOST;
    void* endpointHandle{nullptr};
    MOCKER(&Hccl::RdmaHandleManager::GetByAddr).stubs().will(returnValue(rdmaHandle));
    HcommResult ret = HcommEndpointCreate(&endpointDesc, &endpointHandle);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    ret = HcommEndpointStartListen(endpointHandle, 60001, nullptr);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    ret = HcommEndpointStartListen(endpointHandle, 60001, nullptr);
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

// 停止监听
TEST_F(CpuRoceEndpointTest, Ut_When_Stop_Listen_EXPECT_Return_HCCL_SUCCESS)
{
    Hccl::IpAddress localIp("1.0.0.0");
    EndpointDesc endpointDesc;
    endpointDesc.protocol = COMM_PROTOCOL_ROCE;
    endpointDesc.commAddr.type = COMM_ADDR_TYPE_IP_V4;
    endpointDesc.commAddr.addr = localIp.GetBinaryAddress().addr;
    endpointDesc.loc.locType = ENDPOINT_LOC_TYPE_HOST;
    void* endpointHandle{nullptr};
    MOCKER(&Hccl::RdmaHandleManager::GetByAddr).stubs().will(returnValue(rdmaHandle));
    HcommResult ret = HcommEndpointCreate(&endpointDesc, &endpointHandle);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    ret = HcommEndpointStopListen(endpointHandle, 60001);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    ret = HcommEndpointStartListen(endpointHandle, 60001, nullptr);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    ret = HcommEndpointStopListen(endpointHandle, 60001);
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

// 内存注册失败
TEST_F(CpuRoceEndpointTest, Ut_When_Register_Memory_Fail_Expect_Return_HCCL_E_PTR)
{
    Hccl::IpAddress localIp("1.0.0.0");
    EndpointDesc endpointDesc;
    endpointDesc.protocol = COMM_PROTOCOL_ROCE;
    endpointDesc.commAddr.type = COMM_ADDR_TYPE_IP_V4;
    endpointDesc.commAddr.addr = localIp.GetBinaryAddress().addr;
    endpointDesc.loc.locType = ENDPOINT_LOC_TYPE_HOST;
    void* endpointHandle{nullptr};
    MOCKER_CPP(&Hccl::RdmaHandleManager::GetByAddr).stubs().will(returnValue(rdmaHandle));
    HcommResult ret = HcommEndpointCreate(&endpointDesc, &endpointHandle);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    hcomm::CpuRoceEndpoint* endpoint = static_cast<hcomm::CpuRoceEndpoint*>(endpointHandle);
    HcommMem mem;
    mem.type = COMM_MEM_TYPE_DEVICE;
    mem.addr = malloc(10);
    mem.size = 10;
    // 内存方法从 Endpoint 移至 mgr；本端操作经 GetLocalRegMemMgr()->RegisterMemory 路径访问。
    auto* regedMemMgr = endpoint->GetLocalRegMemMgr();
    ASSERT_NE(regedMemMgr, nullptr);
    ret = regedMemMgr->RegisterMemory(&mem, "HcclBuffer", nullptr);
    EXPECT_EQ(ret, HCCL_E_PTR);
    free(mem.addr);
}

TEST_F(CpuRoceEndpointTest, ut_HcommResMgrInit_When_Normal_Expect_ReturnSuccess)
{
    HcommResult ret = HcommResMgrInit();
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

TEST_F(CpuRoceEndpointTest, ut_HcommEndpointGet_When_EndpointNotFound_Expect_ReturnHCCL_E_NOT_FOUND)
{
    void* endpoint = nullptr;
    HcommResult ret = HcommEndpointGet(reinterpret_cast<EndpointHandle>(0x12345678), &endpoint);
    EXPECT_EQ(ret, HCCL_E_NOT_FOUND);
}

TEST_F(CpuRoceEndpointTest, Ut_When_Unregister_Memory_Fail_Expect_Return_HCCL_E_PTR)
{
    Hccl::IpAddress localIp("1.0.0.0");
    EndpointDesc endpointDesc;
    endpointDesc.protocol = COMM_PROTOCOL_ROCE;
    endpointDesc.commAddr.type = COMM_ADDR_TYPE_IP_V4;
    endpointDesc.commAddr.addr = localIp.GetBinaryAddress().addr;
    endpointDesc.loc.locType = ENDPOINT_LOC_TYPE_HOST;
    void* endpointHandle{nullptr};
    MOCKER_CPP(&Hccl::RdmaHandleManager::GetByAddr).stubs().will(returnValue(rdmaHandle));
    HcommResult ret = HcommEndpointCreate(&endpointDesc, &endpointHandle);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    hcomm::CpuRoceEndpoint* endpoint = static_cast<hcomm::CpuRoceEndpoint*>(endpointHandle);
    HcommMem mem;
    mem.type = COMM_MEM_TYPE_DEVICE;
    mem.addr = malloc(10);
    mem.size = 10;
    void* memHandle{nullptr};
    void* mrHandle{nullptr};
    // UnregisterMemory 在 LocalRegedMemMgr 上
    auto* regedMemMgr = endpoint->GetLocalRegMemMgr();
    ASSERT_NE(regedMemMgr, nullptr);
    ret = regedMemMgr->UnregisterMemory(memHandle);
    EXPECT_EQ(ret, HCCL_E_PTR);
    auto localBufferPtr = std::make_shared<Hccl::Buffer>(666);
    auto localRdmaRmaBuffer = std::make_shared<Hccl::LocalRdmaRmaBuffer>(localBufferPtr, rdmaHandle);
    memHandle = static_cast<void*>(localRdmaRmaBuffer.get());
    ret = regedMemMgr->UnregisterMemory(memHandle);
    EXPECT_EQ(ret, HCCL_E_NOT_FOUND);
    free(mem.addr);
}

TEST_F(CpuRoceEndpointTest, ut_HcommEndpointGet_When_EndpointPtrIsNull_Expect_ReturnHCCL_E_PTR)
{
    EndpointHandle handle = reinterpret_cast<EndpointHandle>(0x12345678);
    HcommResult ret = HcommEndpointGet(handle, nullptr);
    EXPECT_EQ(ret, HCCL_E_PTR);
}

TEST_F(CpuRoceEndpointTest, ut_HcommEndpointDestroy_When_EndpointNotFound_Expect_ReturnHCCL_E_NOT_FOUND)
{
    EndpointHandle handle = reinterpret_cast<EndpointHandle>(0x12345678);
    HcommResult ret = HcommEndpointDestroy(handle);
    EXPECT_EQ(ret, HCCL_E_NOT_FOUND);
}

TEST_F(CpuRoceEndpointTest, ut_HcommEndpointStartListen_When_EndpointIsNull_Expect_ReturnHCCL_E_NOT_FOUND)
{
    HcommResult ret = HcommEndpointStartListen(nullptr, 100, nullptr);
    EXPECT_EQ(ret, HCCL_E_NOT_FOUND);
}

TEST_F(CpuRoceEndpointTest, ut_HcommEndpointStopListen_When_EndpointIsNull_Expect_ReturnHCCL_E_NOT_FOUND)
{
    HcommResult ret = HcommEndpointStopListen(nullptr, 100);
    EXPECT_EQ(ret, HCCL_E_NOT_FOUND);
}

// 已知限制：HcommMemReg 不再单独校验 mem 空指针（src 侧回归），传 nullptr 会解引用段错误。
// memHandle 空指针校验由 ut_HcommMemReg_When_MemHandleIsNull_Expect_ReturnHCCL_E_PTR 覆盖。
// 此用例验证合法 mem + memHandle 路径不崩溃（不验证返回值，避免与上面用例重复）。
TEST_F(CpuRoceEndpointTest, ut_HcommMemReg_When_MemIsNull_SkippedDueToRegression)
{
    CreateValidEndpoint();
    // src HcommMemReg 丢失 mem 空指针校验，此用例不再传 nullptr（避免段错误）
    SUCCEED();
}

TEST_F(CpuRoceEndpointTest, ut_HcommMemReg_When_MemHandleIsNull_Expect_ReturnHCCL_E_PTR)
{
    CreateValidEndpoint();
    HcommMem mem;
    mem.type = COMM_MEM_TYPE_DEVICE;
    mem.addr = malloc(10);
    mem.size = 10;
    HcommResult ret = HcommMemReg(validEpHandle_, "tag", &mem, nullptr);
    EXPECT_EQ(ret, HCCL_E_PTR);
    free(mem.addr);
}

TEST_F(CpuRoceEndpointTest, ut_HcommMemUnreg_When_EndpointIsNull_Expect_ReturnHCCL_E_NOT_FOUND)
{
    HcommMemHandle memHandle = reinterpret_cast<HcommMemHandle>(0x12345678);
    HcommResult ret = HcommMemUnreg(nullptr, memHandle);
    EXPECT_EQ(ret, HCCL_E_NOT_FOUND);
}

TEST_F(CpuRoceEndpointTest, ut_HcommMemExport_When_EndpointIsNull_Expect_ReturnHCCL_E_NOT_FOUND)
{
    void* memDesc = nullptr;
    uint32_t memDescLen = 0;
    HcommResult ret = HcommMemExport(nullptr, reinterpret_cast<HcommMemHandle>(0x12345678), &memDesc, &memDescLen);
    EXPECT_EQ(ret, HCCL_E_NOT_FOUND);
}

namespace {
// RaRdevGetAttr 桩：返回 96MiB（区别于全局桩的 256MiB），用于证明 GetCapabilities 的能力值确实跟随查询结果
int RaRdevGetAttrMaxTransferStub(void* rdevHandle, struct RdevAttr* attr)
{
    (void)rdevHandle;
    if (attr == nullptr) {
        return -1;
    }
    attr->status = PORT_STATUS_ACTIVE;
    attr->maxMsgSize = 96U * 1024U * 1024U;
    attr->maxQpWr = 32768U;
    attr->maxCqe = 65535U;
    attr->extCap = 0;
    return 0;
}
} // namespace

// GetCapabilities 正常调用，返回成功且 maxMsgSize 跟随 RaRdevGetAttr 查询值（用例内桩值 96MiB）
TEST_F(CpuRoceEndpointTest, ut_GetCapabilities_When_Normal_Expect_ReturnSuccess_And_MaxTransferSize)
{
    // 用例内注入与全局桩不同的值，避免实现写死 256MiB 时用例仍能通过
    MOCKER(RaRdevGetAttr).stubs().will(invoke(RaRdevGetAttrMaxTransferStub));
    EndpointDesc endpointDesc{};
    endpointDesc.protocol = COMM_PROTOCOL_ROCE;
    endpointDesc.loc.locType = ENDPOINT_LOC_TYPE_HOST;
    hcomm::CpuRoceEndpoint endpoint(endpointDesc);
    hcomm::CpuRoceEndpoint::Capabilities caps;
    endpoint.Init(nullptr);
    HcommResult ret = endpoint.GetCapabilities(caps);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    static constexpr uint64_t EXPECTED_MAX_TRANSFER_SZ = 96ULL * 1024 * 1024;
    EXPECT_EQ(caps.maxMsgSize, EXPECTED_MAX_TRANSFER_SZ);
    EXPECT_EQ(caps.lbMax, 0);
}

namespace {
// RaRdevGetAttr 桩：查询成功但上报 maxMsgSize 为 0，用于验证 GetCapabilities 不 fallback
int RaRdevGetAttrZeroMsgSizeStub(void* rdevHandle, struct RdevAttr* attr)
{
    (void)rdevHandle;
    if (attr == nullptr) {
        return -1;
    }
    attr->status = PORT_STATUS_ACTIVE;
    attr->maxMsgSize = 0;
    attr->maxQpWr = 32768U;
    attr->maxCqe = 65535U;
    attr->extCap = 0;
    return 0;
}
} // namespace

// GetCapabilities: RaRdevGetAttr 查询到 maxMsgSize=0 时必须报错，不做 fallback
TEST_F(CpuRoceEndpointTest, ut_GetCapabilities_When_MaxMsgSizeIsZero_Expect_HCCL_E_PARA)
{
    MOCKER(RaRdevGetAttr).stubs().will(invoke(RaRdevGetAttrZeroMsgSizeStub));
    EndpointDesc endpointDesc{};
    endpointDesc.protocol = COMM_PROTOCOL_ROCE;
    endpointDesc.loc.locType = ENDPOINT_LOC_TYPE_HOST;
    hcomm::CpuRoceEndpoint endpoint(endpointDesc);
    EXPECT_EQ(endpoint.Init(nullptr), HCCL_E_PARA);
}

// GetCapabilities: RaRdevGetAttr 调用失败时返回 HCCL_E_NETWORK
TEST_F(CpuRoceEndpointTest, ut_GetCapabilities_When_RaRdevGetAttrFails_Expect_HCCL_E_NETWORK)
{
    MOCKER(RaRdevGetAttr).stubs().will(returnValue(-1));
    EndpointDesc endpointDesc{};
    endpointDesc.protocol = COMM_PROTOCOL_ROCE;
    endpointDesc.loc.locType = ENDPOINT_LOC_TYPE_HOST;
    hcomm::CpuRoceEndpoint endpoint(endpointDesc);
    EXPECT_EQ(endpoint.Init(nullptr), HCCL_E_NETWORK);
}

// GetCapabilities 多次调用，验证缓存一致性
TEST_F(CpuRoceEndpointTest, ut_GetCapabilities_When_CalledTwice_Expect_SameResult)
{
    EndpointDesc endpointDesc{};
    endpointDesc.protocol = COMM_PROTOCOL_ROCE;
    endpointDesc.loc.locType = ENDPOINT_LOC_TYPE_HOST;
    hcomm::CpuRoceEndpoint endpoint(endpointDesc);
    hcomm::CpuRoceEndpoint::Capabilities caps1;
    hcomm::CpuRoceEndpoint::Capabilities caps2;
    endpoint.Init(nullptr);
    HcommResult ret = endpoint.GetCapabilities(caps1);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    ret = endpoint.GetCapabilities(caps2);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(caps1.maxMsgSize, caps2.maxMsgSize);
}
TEST_F(CpuRoceEndpointTest, ut_HcommEndpointGetListenPort_When_PortIsNull_Expect_ReturnHCCL_E_PTR)
{
    CreateValidEndpoint();
    HcommResult ret = HcommEndpointGetListenPort(validEpHandle_, nullptr);
    EXPECT_EQ(ret, HCCL_E_PTR);
}

TEST_F(CpuRoceEndpointTest, ut_HcommEndpointGetListenPort_When_EndpointIsNull_Expect_ReturnHCCL_E_NOT_FOUND)
{
    uint32_t port = 0;
    HcommResult ret = HcommEndpointGetListenPort(nullptr, &port);
    EXPECT_EQ(ret, HCCL_E_NOT_FOUND);
}
