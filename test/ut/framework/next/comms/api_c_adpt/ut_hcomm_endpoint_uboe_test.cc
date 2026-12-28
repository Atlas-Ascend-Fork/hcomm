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
#include "ub_mem_endpoint.h"
#include "hcomm_res.h"
#include "hcomm_c_adpt.h"
#include "ip_address.h"
#include "hccp.h"
#include "buffer.h"
#include "network_api_exception.h"
#include "endpoint.h"
#include "adapter_rts.h"
#include "ep_mem_table_launch.h"
#include "server_socket_mgr.h"
#include "endpoint_pair/endpoint_c_adpt_pub.h"
#include "eid_info_mgr.h"
#include "hcomm_adapter_hccp.h"
#include "rdma_handle_manager.h"

namespace Hccl {
extern bool gStubGidInitSuccess;
} // namespace Hccl

class AicpuUboeEndpointTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "AicpuUboeEndpointTest tests set up." << std::endl; }

    static void TearDownTestCase() { std::cout << "AicpuUboeEndpointTest tests tear down." << std::endl; }

    virtual void SetUp()
    {
        std::cout << "A Test case in AicpuUboeEndpointTest SetUP" << std::endl;
        MOCKER(hrtGetDeviceType).stubs().will(invoke(+[](DevType& t) -> HcclResult {
            t = DevType::DEV_TYPE_950;
            return HCCL_SUCCESS;
        }));
        // PR 新增 DevEpMemTable 下发链（InitDevEpMemTable）UT 桩：UT 无真实 AICPU——
        // init 置 0（"无表"哨兵：下游 ptr!=0 守卫全跳过、uniqueIdV2 携 0，无野指针风险）；
        // 表同步空转 SUCCESS（Reg/Unreg 钩子不因无表回滚主流程）
        MOCKER(hcomm::LaunchEpMemTableInit).stubs().will(invoke(+[](uint64_t& outTablePtr) -> HcclResult {
            outTablePtr = 0;
            return HCCL_SUCCESS;
        }));
        MOCKER(hcomm::SyncUbLocMemToEpTable).stubs().will(returnValue(HCCL_SUCCESS));
    }

    virtual void TearDown()
    {
        GlobalMockObject::verify();
        std::cout << "A Test case in AicpuUboeEndpointTest TearDown" << std::endl;
    }

    void CreateEndpointDesc(EndpointDesc& endpointDesc, const std::string& ip = "1.0.0.0")
    {
        Hccl::IpAddress localIp(ip);
        endpointDesc.protocol = COMM_PROTOCOL_UBOE;
        endpointDesc.commAddr.type = COMM_ADDR_TYPE_IP_V4;
        endpointDesc.commAddr.addr = localIp.GetBinaryAddress().addr;
        endpointDesc.loc.locType = ENDPOINT_LOC_TYPE_DEVICE;
    }

    HcommResult CreateEndpoint(EndpointHandle& endpointHandle, const std::string& ip = "1.0.0.0")
    {
        EndpointDesc endpointDesc;
        CreateEndpointDesc(endpointDesc, ip);
        return HcommEndpointCreate(&endpointDesc, &endpointHandle);
    }

    CommMem CreateCommMem(void* addr, size_t size, CommMemType type)
    {
        CommMem mem;
        mem.type = type;
        mem.size = size;
        mem.addr = addr;
        return mem;
    }
};

TEST_F(AicpuUboeEndpointTest, Ut_HcommEndpointCreate_When_Uboe_Device_Expect_Return_SUCCESS)
{
    EndpointDesc endpointDesc;
    CreateEndpointDesc(endpointDesc);
    EndpointHandle endpointHandle;

    HcommResult ret = HcommEndpointCreate(&endpointDesc, &endpointHandle);
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

TEST_F(AicpuUboeEndpointTest, CreateNotifiesSnapshotForResolvedEidAndDeviceDie)
{
    Hccl::IpAddress eid("::42", AF_INET6);
    MOCKER_CPP(&Hccl::RdmaHandleManager::GetEidByIpv4Addr)
        .expects(once())
        .with(any(), outBound(eid))
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&hcomm::EidInfoMgr::GetEidInfoByAddr)
        .expects(once())
        .will(invoke(+[](hcomm::EidInfoMgr*, const CommAddr& addr, hcomm::DevEidInfo& info) {
            const auto expected = Hccl::IpAddress("::42", AF_INET6).GetEid();
            EXPECT_EQ(addr.type, COMM_ADDR_TYPE_EID);
            EXPECT_EQ(std::memcmp(addr.eid, expected.raw, sizeof(expected.raw)), 0);
            info.dieId = 1;
            return HCCL_SUCCESS;
        }));
    uint32_t phyId = 3;
    MOCKER(hrtGetDevicePhyIdByIndex).stubs().with(any(), outBound(phyId)).will(returnValue(HCCL_SUCCESS));
    static void* notifiedHandle;
    notifiedHandle = nullptr;
    MOCKER(hcomm::HccpNotifyDfxSnapshot)
        .expects(once())
        .with(any(), eq(phyId), eq(1U), eq(true))
        .will(invoke(+[](void* ctx, u32, u32, bool) {
            notifiedHandle = ctx;
            return HCCL_SUCCESS;
        }));
    EndpointHandle handle{};
    ASSERT_EQ(CreateEndpoint(handle), HCCL_SUCCESS);
    EXPECT_NE(notifiedHandle, nullptr);
    EXPECT_EQ(notifiedHandle, static_cast<hcomm::Endpoint*>(handle)->GetRdmaHandle());
    EXPECT_EQ(HcommEndpointDestroy(handle), HCCL_SUCCESS);
}

TEST_F(AicpuUboeEndpointTest, CreateSkipsSnapshotWhenDieLookupFails)
{
    Hccl::IpAddress eid("::42", AF_INET6);
    MOCKER_CPP(&Hccl::RdmaHandleManager::GetEidByIpv4Addr)
        .expects(once())
        .with(any(), outBound(eid))
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&hcomm::EidInfoMgr::GetEidInfoByAddr).expects(once()).will(returnValue(HCCL_E_NOT_FOUND));
    MOCKER(hcomm::HccpNotifyDfxSnapshot).expects(never());
    EndpointHandle handle{};
    ASSERT_EQ(CreateEndpoint(handle), HCCL_SUCCESS);
    EXPECT_EQ(HcommEndpointDestroy(handle), HCCL_SUCCESS);
}

TEST_F(AicpuUboeEndpointTest, Ut_StartListen_When_Uboe_Expect_DeviceListenOnRequestedPorts)
{
    EndpointHandle endpointHandle{};
    ASSERT_EQ(CreateEndpoint(endpointHandle), HCCL_SUCCESS);
    MOCKER_CPP(&hcomm::ServerSocketMgr::ServerSocketStartListen)
        .expects(once())
        .with(any(), any(), any(), checkWith(+[](uint32_t* port) {
                  return port != nullptr && *port == 25003;
              }))
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&hcomm::ServerSocketMgr::ServerSocketStartListen)
        .expects(once())
        .with(any(), any(), any(), checkWith(+[](uint32_t* port) {
                  return port != nullptr && *port == 25004;
              }))
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&hcomm::ServerSocketMgr::ServerSocketStopListen).expects(exactly(2)).will(returnValue(HCCL_SUCCESS));

    EXPECT_EQ(HcommEndpointStartListen(endpointHandle, 25003, nullptr), HCCL_SUCCESS);
    EXPECT_EQ(HcommEndpointStartListen(endpointHandle, 25004, nullptr), HCCL_SUCCESS);
    EXPECT_EQ(HcommEndpointStopListen(endpointHandle, 25003), HCCL_SUCCESS);
    EXPECT_EQ(HcommEndpointStopListen(endpointHandle, 25004), HCCL_SUCCESS);
    EXPECT_EQ(HcommEndpointDestroy(endpointHandle), HCCL_SUCCESS);
}

TEST_F(AicpuUboeEndpointTest, Ut_StartListen_When_DeviceListenFails_Expect_Error)
{
    EndpointHandle endpointHandle{};
    ASSERT_EQ(CreateEndpoint(endpointHandle), HCCL_SUCCESS);
    MOCKER_CPP(&hcomm::ServerSocketMgr::ServerSocketStartListen).expects(once()).will(returnValue(HCCL_E_NETWORK));

    EXPECT_EQ(HcommEndpointStartListen(endpointHandle, 25003, nullptr), HCCL_E_NETWORK);
    EXPECT_EQ(HcommEndpointDestroy(endpointHandle), HCCL_SUCCESS);
}

TEST_F(AicpuUboeEndpointTest, Ut_HcommEndpointCreate_When_Uboe_Host_Expect_Return_ERROR)
{
    EndpointDesc endpointDesc;
    CreateEndpointDesc(endpointDesc);
    endpointDesc.loc.locType = ENDPOINT_LOC_TYPE_HOST; // 配置成错误的Host
    EndpointHandle endpointHandle;

    HcommResult ret = HcommEndpointCreate(&endpointDesc, &endpointHandle);
    EXPECT_EQ(ret, HCCL_E_PARA);
}

TEST_F(AicpuUboeEndpointTest, Ut_HcommEndpointCreate_When_ID_TYPE_CommAddr_Expect_Return_E_PARA)
{
    EndpointDesc endpointDesc;
    CreateEndpointDesc(endpointDesc);
    CommAddr commAddr;
    endpointDesc.commAddr.type = COMM_ADDR_TYPE_ID; // 配置ID地址类型
    EndpointHandle endpointHandle;

    HcommResult ret = HcommEndpointCreate(&endpointDesc, &endpointHandle);
    EXPECT_EQ(ret, HCCL_E_PARA);
}

TEST_F(AicpuUboeEndpointTest, Ut_HcommEndpointCreate_When_Invalid_CommAddr_Expect_Return_E_PARA)
{
    EndpointDesc endpointDesc;
    CreateEndpointDesc(endpointDesc);
    CommAddr commAddr;
    endpointDesc.commAddr.type = static_cast<CommAddrType>(5); // 配置成无效类型
    EndpointHandle endpointHandle;

    HcommResult ret = HcommEndpointCreate(&endpointDesc, &endpointHandle);
    EXPECT_EQ(ret, HCCL_E_PARA);
}

// 内存注册和解注册成功
TEST_F(AicpuUboeEndpointTest, Ut_When_Register_Memory_NORMAL_Expect_Return_SUCCESS)
{
    EndpointHandle endpointHandle;
    HcommResult ret = CreateEndpoint(endpointHandle);
    EXPECT_EQ(ret, HCCL_SUCCESS);

    CommMem mem = CreateCommMem((void*)0x01, 10, COMM_MEM_TYPE_DEVICE);
    void* memHandle;

    ret = HcommMemReg(endpointHandle, "memTag", &mem, &memHandle);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    ret = HcommMemUnreg(endpointHandle, memHandle);
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

// 解注册空MemHandle
TEST_F(AicpuUboeEndpointTest, Ut_When_Unregister_Without_Register_Expect_Return_Error)
{
    EndpointHandle endpointHandle;
    HcommResult ret = CreateEndpoint(endpointHandle);
    EXPECT_EQ(ret, HCCL_SUCCESS);

    void* invalidMemHandle = nullptr;
    ret = HcommMemUnreg(endpointHandle, invalidMemHandle);
    EXPECT_EQ(ret, HCCL_E_PTR);
}

// 一次reg多次unreg
TEST_F(AicpuUboeEndpointTest, Ut_When_Double_Unregister_After_Register_Expect_Return_Error)
{
    EndpointHandle endpointHandle;
    HcommResult ret = CreateEndpoint(endpointHandle);
    EXPECT_EQ(ret, HCCL_SUCCESS);

    CommMem mem = CreateCommMem((void*)0x01, 10, COMM_MEM_TYPE_DEVICE);
    void* memHandle;

    // 正常注册
    ret = HcommMemReg(endpointHandle, "memTag", &mem, &memHandle);
    EXPECT_EQ(ret, HCCL_SUCCESS);

    // 第一次注销，应该成功
    ret = HcommMemUnreg(endpointHandle, memHandle);
    EXPECT_EQ(ret, HCCL_SUCCESS);

    // 第二次注销同一个memHandle，应该失败
    ret = HcommMemUnreg(endpointHandle, memHandle);
    EXPECT_EQ(ret, HCCL_E_NOT_FOUND);
}

// 注册空指针内存
TEST_F(AicpuUboeEndpointTest, Ut_When_Register_Null_Memory_Expect_Return_Error)
{
    EndpointHandle endpointHandle;
    HcommResult ret = CreateEndpoint(endpointHandle);
    EXPECT_EQ(ret, HCCL_SUCCESS);

    CommMem mem = CreateCommMem(nullptr, 10, COMM_MEM_TYPE_DEVICE);
    void* memHandle;

    ret = HcommMemReg(endpointHandle, "memTag", &mem, &memHandle);
    EXPECT_EQ(ret, HCCL_E_PTR);
}

// 注册大小为0的内存
TEST_F(AicpuUboeEndpointTest, Ut_When_Register_Zero_Size_Memory_Expect_Return_Error)
{
    EndpointHandle endpointHandle;
    HcommResult ret = CreateEndpoint(endpointHandle);
    EXPECT_EQ(ret, HCCL_SUCCESS);

    CommMem mem = CreateCommMem((void*)0x01, 0, COMM_MEM_TYPE_DEVICE);
    void* memHandle;

    ret = HcommMemReg(endpointHandle, "memTag", &mem, &memHandle);
    EXPECT_EQ(ret, HCCL_E_PARA);
}

// 注册无效内存类型
TEST_F(AicpuUboeEndpointTest, Ut_When_Register_Invalid_MemType_Expect_Return_Error)
{
    EndpointHandle endpointHandle;
    HcommResult ret = CreateEndpoint(endpointHandle);
    EXPECT_EQ(ret, HCCL_SUCCESS);

    CommMem mem = CreateCommMem((void*)0x01, 10, COMM_MEM_TYPE_INVALID);
    void* memHandle;

    ret = HcommMemReg(endpointHandle, "memTag", &mem, &memHandle);
    EXPECT_EQ(ret, HCCL_E_PARA);
}

// 注销空指针
TEST_F(AicpuUboeEndpointTest, Ut_When_Unregister_Null_Handle_Expect_Return_Error)
{
    EndpointHandle endpointHandle;
    HcommResult ret = CreateEndpoint(endpointHandle);
    EXPECT_EQ(ret, HCCL_SUCCESS);

    // 使用nullptr注销
    ret = HcommMemUnreg(endpointHandle, nullptr);
    EXPECT_EQ(ret, HCCL_E_PTR);
}

TEST_F(AicpuUboeEndpointTest, Ut_When_Unregister_Wrong_Handle_Expect_Return_Error)
{
    EndpointHandle endpointHandle1;
    HcommResult ret = CreateEndpoint(endpointHandle1, "1.0.0.0");
    EXPECT_EQ(ret, HCCL_SUCCESS);

    EndpointHandle endpointHandle2;
    ret = CreateEndpoint(endpointHandle2, "2.0.0.0");
    EXPECT_EQ(ret, HCCL_SUCCESS);

    CommMem mem1 = CreateCommMem((void*)0x01, 10, COMM_MEM_TYPE_DEVICE);
    CommMem mem2 = CreateCommMem((void*)0x02, 20, COMM_MEM_TYPE_DEVICE);
    void *memHandle1, *memHandle2;

    // 在第一个endpoint上注册内存
    ret = HcommMemReg(endpointHandle1, "memTag1", &mem1, &memHandle1);
    EXPECT_EQ(ret, HCCL_SUCCESS);

    // 在第二个endpoint上注册内存
    ret = HcommMemReg(endpointHandle2, "memTag2", &mem2, &memHandle2);
    EXPECT_EQ(ret, HCCL_SUCCESS);

    // 使用第二个endpoint的memHandle2去第一个endpoint注销失败
    ret = HcommMemUnreg(endpointHandle1, memHandle2);
    EXPECT_EQ(ret, HCCL_E_NOT_FOUND);

    // 使用第一个endpoint的memHandle1去第二个endpoint注销失败
    ret = HcommMemUnreg(endpointHandle2, memHandle1);
    EXPECT_EQ(ret, HCCL_E_NOT_FOUND);

    // 正确注销：各自在自己的endpoint上注销自己的内存
    ret = HcommMemUnreg(endpointHandle1, memHandle1);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    ret = HcommMemUnreg(endpointHandle2, memHandle2);
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

// 重复内存注册重复销毁
TEST_F(AicpuUboeEndpointTest, Ut_When_Double_Register_Unregister_Memory_Expect_Return_SUCCESS)
{
    EndpointHandle endpointHandle;
    HcommResult ret = CreateEndpoint(endpointHandle);
    EXPECT_EQ(ret, HCCL_SUCCESS);

    CommMem mem = CreateCommMem((void*)0x01, 10, COMM_MEM_TYPE_DEVICE);
    void* memHandle1 = nullptr;
    void* memHandle2 = nullptr;

    // 同内存双注册产生两个独立 handle（后者为别名），分别注销一次
    ret = HcommMemReg(endpointHandle, "memTag", &mem, &memHandle1);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    ret = HcommMemReg(endpointHandle, "memTag", &mem, &memHandle2);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_NE(memHandle1, memHandle2);

    ret = HcommMemUnreg(endpointHandle, memHandle1);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    ret = HcommMemUnreg(endpointHandle, memHandle2);
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

// GID 地址仅支持 ROCE & HOST，创建 UBOE endpoint 返回 HCCL_E_NOT_SUPPORT
TEST_F(AicpuUboeEndpointTest, Ut_HcommEndpointCreate_When_Uboe_GidCommAddr_Expect_Return_NOT_SUPPORT)
{
    static char gidBuf[] = "mlnx5_1:1";
    EndpointDesc endpointDesc;
    CreateEndpointDesc(endpointDesc);
    endpointDesc.commAddr.type = COMM_ADDR_TYPE_GID;
    endpointDesc.commAddr.hcaNameGidIndex = gidBuf;
    Hccl::gStubGidInitSuccess = true;

    EndpointHandle endpointHandle = nullptr;
    HcommResult ret = HcommEndpointCreate(&endpointDesc, &endpointHandle);
    EXPECT_EQ(ret, HCCL_E_NOT_SUPPORT);

    Hccl::gStubGidInitSuccess = false;
}
