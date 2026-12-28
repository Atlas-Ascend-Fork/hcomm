/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../../ut_hcomm_base.h"
#include <arpa/inet.h>
#include <cstring>
#include <string>
#include "cpu_roce_endpoint.h"
#include "endpoint.h"
#include "endpoint_config.h"
#include "hcomm_res.h"
#include "server_socket_context/host_server_socket_context.h"
#include "server_socket_context/server_socket_context.h"

using namespace hcomm;

namespace Hccl {
extern bool gStubGidInitSuccess;
}

namespace {

CommAddr MakeIpv4Addr(const char* ip)
{
    CommAddr addr{};
    addr.type = COMM_ADDR_TYPE_IP_V4;
    EXPECT_EQ(inet_pton(AF_INET, ip, &addr.addr), 1);
    return addr;
}

CommAddr MakeIpv6Addr(const char* ip)
{
    CommAddr addr{};
    addr.type = COMM_ADDR_TYPE_IP_V6;
    EXPECT_EQ(inet_pton(AF_INET6, ip, &addr.addr6), 1);
    return addr;
}

EndpointDesc MakeHostRoceDesc(const char* dataIp)
{
    EndpointDesc desc{};
    desc.protocol = COMM_PROTOCOL_ROCE;
    desc.loc.locType = ENDPOINT_LOC_TYPE_HOST;
    desc.commAddr = MakeIpv4Addr(dataIp);
    return desc;
}

HcommEndpointConfig MakeConfigWithCtrlAddr(const CommAddr& ctrlAddr)
{
    HcommEndpointConfig config = nullptr;
    EXPECT_EQ(HcommEndpointConfigCreate(&config), HCCL_SUCCESS);
    if (config != nullptr) {
        EXPECT_EQ(
            HcommEndpointConfigSet(
                config, HCOMM_ENDPOINT_CONFIG_TYPE_CTRL_PLANE_IP, static_cast<uint32_t>(sizeof(CommAddr)), &ctrlAddr),
            HCCL_SUCCESS);
    }
    return config;
}

void ExpectCommAddrEqual(const CommAddr& actual, const CommAddr& expected)
{
    EXPECT_EQ(actual.type, expected.type);
    const auto* actualBytes = reinterpret_cast<const uint8_t*>(&actual);
    const auto* expectedBytes = reinterpret_cast<const uint8_t*>(&expected);
    for (size_t i = 0; i < sizeof(CommAddr); ++i) {
        EXPECT_EQ(actualBytes[i], expectedBytes[i]) << "offset " << i;
    }
}

void ExpectCommAddrTailZero(const CommAddr& addr, size_t tailOffset)
{
    const auto* bytes = reinterpret_cast<const uint8_t*>(&addr);
    for (size_t i = tailOffset; i < sizeof(CommAddr); ++i) {
        EXPECT_EQ(bytes[i], 0U) << "offset " << i;
    }
}

class ScopedStubGidInitSuccess {
public:
    ScopedStubGidInitSuccess() { Hccl::gStubGidInitSuccess = true; }
    ~ScopedStubGidInitSuccess() { Hccl::gStubGidInitSuccess = false; }
};

// ---- CreateWithConfig 错误分支测试替身 ----
// aarch64 上 mockcpp 无法对无实例的虚函数做 MOCKER_CPP hook（PMF 首字段为 vtable 偏移），
// 故用真实子类替身重写虚函数注入行为，再由 mock Endpoint::CreateEndpoint 返回替身。

// Endpoint 替身：控制 Init / GetRdmaHandle / 内存 mgr
class StubEndpoint : public Endpoint {
public:
    explicit StubEndpoint(const EndpointDesc& endpointDesc) : Endpoint(endpointDesc) {}

    void SetInitRet(HcclResult ret) { initRet_ = ret; }
    void SetRdmaHandle(void* handle) { rdmaHandle_ = handle; }

    HcclResult Init(const HcommEndpointConfigData*) override { return initRet_; }
    LocalRegedMemMgr* GetLocalRegMemMgr() override { return nullptr; }
    void* GetRdmaHandle() override { return rdmaHandle_; }
    bool IsCtxHandleValid() const override { return rdmaHandle_ != nullptr; }

private:
    HcclResult initRet_{HCCL_SUCCESS};
    void* rdmaHandle_{nullptr};
};

using EndpointCreateMockType
    = HcclResult (*)(const EndpointDesc&, const HcommEndpointConfigData*, std::unique_ptr<Endpoint>&);

} // namespace

class TestHcommEndpointConfig : public TestHcommCAdptBase {
public:
    void SetUp() override { TestHcommCAdptBase::SetUp(); }
    void TearDown() override { TestHcommCAdptBase::TearDown(); }
};

// ==================== EndpointConfig API ====================

TEST_F(TestHcommEndpointConfig, Ut_EndpointConfigCreate_When_ConfigNullptr_Expect_E_PTR)
{
    EXPECT_EQ(HcommEndpointConfigCreate(nullptr), HCCL_E_PTR);
}

TEST_F(TestHcommEndpointConfig, Ut_EndpointConfigCreate_When_Normal_Expect_SuccessAndDefaultReserved)
{
    HcommEndpointConfig config = nullptr;
    ASSERT_EQ(HcommEndpointConfigCreate(&config), HCCL_SUCCESS);
    ASSERT_NE(config, nullptr);

    auto* data = static_cast<HcommEndpointConfigData*>(config);
    EXPECT_EQ(data->ctrlPlaneAddr.type, COMM_ADDR_TYPE_RESERVED);

    EXPECT_EQ(HcommEndpointConfigDestroy(config), HCCL_SUCCESS);
}

TEST_F(TestHcommEndpointConfig, Ut_EndpointConfigDestroy_When_ConfigNullptr_Expect_E_PTR)
{
    EXPECT_EQ(HcommEndpointConfigDestroy(nullptr), HCCL_E_PTR);
}

TEST_F(TestHcommEndpointConfig, Ut_EndpointConfigDestroy_When_Normal_Expect_Success)
{
    HcommEndpointConfig config = nullptr;
    ASSERT_EQ(HcommEndpointConfigCreate(&config), HCCL_SUCCESS);
    ASSERT_NE(config, nullptr);

    EXPECT_EQ(HcommEndpointConfigDestroy(config), HCCL_SUCCESS);
}

TEST_F(TestHcommEndpointConfig, Ut_EndpointConfigSet_When_ConfigNullptr_Expect_E_PTR)
{
    CommAddr ctrlAddr = MakeIpv4Addr("192.168.56.1");
    EXPECT_EQ(
        HcommEndpointConfigSet(
            nullptr, HCOMM_ENDPOINT_CONFIG_TYPE_CTRL_PLANE_IP, static_cast<uint32_t>(sizeof(CommAddr)), &ctrlAddr),
        HCCL_E_PTR);
}

TEST_F(TestHcommEndpointConfig, Ut_EndpointConfigSet_When_InfoNullptr_Expect_E_PTR)
{
    HcommEndpointConfig config = nullptr;
    ASSERT_EQ(HcommEndpointConfigCreate(&config), HCCL_SUCCESS);
    EXPECT_EQ(
        HcommEndpointConfigSet(
            config, HCOMM_ENDPOINT_CONFIG_TYPE_CTRL_PLANE_IP, static_cast<uint32_t>(sizeof(CommAddr)), nullptr),
        HCCL_E_PTR);
    EXPECT_EQ(HcommEndpointConfigDestroy(config), HCCL_SUCCESS);
}

TEST_F(TestHcommEndpointConfig, Ut_EndpointConfigSet_When_InvalidType_Expect_E_PARA)
{
    HcommEndpointConfig config = nullptr;
    ASSERT_EQ(HcommEndpointConfigCreate(&config), HCCL_SUCCESS);
    CommAddr ctrlAddr = MakeIpv4Addr("192.168.56.2");

    EXPECT_EQ(
        HcommEndpointConfigSet(
            config, HCOMM_ENDPOINT_CONFIG_TYPE_INVALID, static_cast<uint32_t>(sizeof(CommAddr)), &ctrlAddr),
        HCCL_E_PARA);
    EXPECT_EQ(
        HcommEndpointConfigSet(
            config, static_cast<HcommEndpointConfigType>(99), static_cast<uint32_t>(sizeof(CommAddr)), &ctrlAddr),
        HCCL_E_PARA);
    EXPECT_EQ(HcommEndpointConfigDestroy(config), HCCL_SUCCESS);
}

TEST_F(TestHcommEndpointConfig, Ut_EndpointConfigSet_When_InfoLenTooSmall_Expect_E_PARA)
{
    HcommEndpointConfig config = nullptr;
    ASSERT_EQ(HcommEndpointConfigCreate(&config), HCCL_SUCCESS);
    CommAddr ctrlAddr = MakeIpv4Addr("192.168.56.3");

    EXPECT_EQ(HcommEndpointConfigSet(config, HCOMM_ENDPOINT_CONFIG_TYPE_CTRL_PLANE_IP, 0U, &ctrlAddr), HCCL_E_PARA);
    EXPECT_EQ(
        HcommEndpointConfigSet(
            config, HCOMM_ENDPOINT_CONFIG_TYPE_CTRL_PLANE_IP, static_cast<uint32_t>(sizeof(CommAddr) - 1U), &ctrlAddr),
        HCCL_E_PARA);
    EXPECT_EQ(HcommEndpointConfigDestroy(config), HCCL_SUCCESS);
}

TEST_F(TestHcommEndpointConfig, Ut_EndpointConfigSet_When_AddrTypeNotIp_Expect_E_NOT_SUPPORT)
{
    HcommEndpointConfig config = nullptr;
    ASSERT_EQ(HcommEndpointConfigCreate(&config), HCCL_SUCCESS);
    auto* data = static_cast<HcommEndpointConfigData*>(config);
    const CommAddr initialAddr = MakeIpv4Addr("192.168.56.4");
    ASSERT_EQ(
        HcommEndpointConfigSet(
            config, HCOMM_ENDPOINT_CONFIG_TYPE_CTRL_PLANE_IP, static_cast<uint32_t>(sizeof(CommAddr)),
            const_cast<CommAddr*>(&initialAddr)),
        HCCL_SUCCESS);
    const CommAddr beforeAddr = data->ctrlPlaneAddr;

    const CommAddrType invalidTypes[]
        = {COMM_ADDR_TYPE_RESERVED, COMM_ADDR_TYPE_ID, COMM_ADDR_TYPE_EID, COMM_ADDR_TYPE_GID};
    for (const auto type : invalidTypes) {
        CommAddr invalidAddr{};
        invalidAddr.type = type;
        EXPECT_EQ(
            HcommEndpointConfigSet(
                config, HCOMM_ENDPOINT_CONFIG_TYPE_CTRL_PLANE_IP, static_cast<uint32_t>(sizeof(CommAddr)),
                &invalidAddr),
            HCCL_E_NOT_SUPPORT)
            << "addr type " << static_cast<int>(type);
    }
    ExpectCommAddrEqual(data->ctrlPlaneAddr, beforeAddr);
    EXPECT_EQ(HcommEndpointConfigDestroy(config), HCCL_SUCCESS);
}

TEST_F(TestHcommEndpointConfig, Ut_EndpointConfigSet_When_Ipv4Addr_Expect_StoredAndTailZeroed)
{
    HcommEndpointConfig config = nullptr;
    ASSERT_EQ(HcommEndpointConfigCreate(&config), HCCL_SUCCESS);
    auto* data = static_cast<HcommEndpointConfigData*>(config);
    // 预置 union 哨兵字节，验证 Set 内部先清零再拷贝，不保留无关 union 脏数据
    std::memset(data->ctrlPlaneAddr.raws, 0xA5, sizeof(data->ctrlPlaneAddr.raws));

    const CommAddr ctrlAddr = MakeIpv4Addr("192.168.56.10");
    EXPECT_EQ(
        HcommEndpointConfigSet(
            config, HCOMM_ENDPOINT_CONFIG_TYPE_CTRL_PLANE_IP, static_cast<uint32_t>(sizeof(CommAddr) + 8U),
            const_cast<CommAddr*>(&ctrlAddr)),
        HCCL_SUCCESS);

    CommAddr expected{};
    expected.type = COMM_ADDR_TYPE_IP_V4;
    expected.addr = ctrlAddr.addr;
    ExpectCommAddrEqual(data->ctrlPlaneAddr, expected);
    ExpectCommAddrTailZero(data->ctrlPlaneAddr, 4U + sizeof(struct in_addr));
    EXPECT_EQ(HcommEndpointConfigDestroy(config), HCCL_SUCCESS);
}

TEST_F(TestHcommEndpointConfig, Ut_EndpointConfigSet_When_Ipv6Addr_Expect_StoredAndTailZeroed)
{
    HcommEndpointConfig config = nullptr;
    ASSERT_EQ(HcommEndpointConfigCreate(&config), HCCL_SUCCESS);
    auto* data = static_cast<HcommEndpointConfigData*>(config);
    std::memset(data->ctrlPlaneAddr.raws, 0x5A, sizeof(data->ctrlPlaneAddr.raws));

    const CommAddr ctrlAddr = MakeIpv6Addr("2001:db8::101");
    EXPECT_EQ(
        HcommEndpointConfigSet(
            config, HCOMM_ENDPOINT_CONFIG_TYPE_CTRL_PLANE_IP, static_cast<uint32_t>(sizeof(CommAddr)),
            const_cast<CommAddr*>(&ctrlAddr)),
        HCCL_SUCCESS);

    CommAddr expected{};
    expected.type = COMM_ADDR_TYPE_IP_V6;
    expected.addr6 = ctrlAddr.addr6;
    ExpectCommAddrEqual(data->ctrlPlaneAddr, expected);
    ExpectCommAddrTailZero(data->ctrlPlaneAddr, 4U + sizeof(struct in6_addr));
    EXPECT_EQ(HcommEndpointConfigDestroy(config), HCCL_SUCCESS);
}

// ==================== HcommEndpointCreateWithConfig ====================

TEST_F(TestHcommEndpointConfig, Ut_CreateWithConfig_When_EndpointNullptr_Expect_E_PTR)
{
    const CommAddr ctrlAddr = MakeIpv4Addr("192.168.56.20");
    HcommEndpointConfig config = MakeConfigWithCtrlAddr(ctrlAddr);
    ASSERT_NE(config, nullptr);
    EndpointHandle handle = nullptr;

    EXPECT_EQ(HcommEndpointCreateWithConfig(nullptr, config, &handle), HCCL_E_PTR);
    EXPECT_EQ(handle, nullptr);
    EXPECT_EQ(HcommEndpointConfigDestroy(config), HCCL_SUCCESS);
}

TEST_F(TestHcommEndpointConfig, Ut_CreateWithConfig_When_EndpointHandleNullptr_Expect_E_PTR)
{
    const CommAddr ctrlAddr = MakeIpv4Addr("192.168.56.21");
    HcommEndpointConfig config = MakeConfigWithCtrlAddr(ctrlAddr);
    ASSERT_NE(config, nullptr);
    EndpointDesc endpointDesc = MakeHostRoceDesc("10.10.0.1");

    EXPECT_EQ(HcommEndpointCreateWithConfig(&endpointDesc, config, nullptr), HCCL_E_PTR);
    EXPECT_EQ(HcommEndpointConfigDestroy(config), HCCL_SUCCESS);
}

TEST_F(TestHcommEndpointConfig, Ut_CreateWithConfig_When_CtrlPlaneNotConfigured_Expect_E_PARA)
{
    HcommEndpointConfig config = nullptr;
    ASSERT_EQ(HcommEndpointConfigCreate(&config), HCCL_SUCCESS);
    EndpointDesc endpointDesc = MakeHostRoceDesc("10.10.0.3");
    EndpointHandle handle = nullptr;

    EXPECT_EQ(HcommEndpointCreateWithConfig(&endpointDesc, config, &handle), HCCL_E_PARA);
    EXPECT_EQ(handle, nullptr);
    EXPECT_EQ(HcommEndpointConfigDestroy(config), HCCL_SUCCESS);
}

TEST_F(TestHcommEndpointConfig, Ut_CreateWithConfig_When_ConfigNull_Expect_FallbackToCreateSuccess)
{
    EndpointDesc endpointDesc = MakeHostRoceDesc("10.10.0.4");
    EndpointHandle createHandle = nullptr;
    EndpointHandle configHandle = nullptr;

    ASSERT_EQ(HcommEndpointCreate(&endpointDesc, &createHandle), HCCL_SUCCESS);
    ASSERT_EQ(HcommEndpointCreateWithConfig(&endpointDesc, nullptr, &configHandle), HCCL_SUCCESS);
    ASSERT_NE(createHandle, nullptr);
    ASSERT_NE(configHandle, nullptr);

    Endpoint* createEndpoint = nullptr;
    Endpoint* configEndpoint = nullptr;
    ASSERT_EQ(HcommEndpointGet(createHandle, reinterpret_cast<void**>(&createEndpoint)), HCCL_SUCCESS);
    ASSERT_EQ(HcommEndpointGet(configHandle, reinterpret_cast<void**>(&configEndpoint)), HCCL_SUCCESS);
    ASSERT_NE(createEndpoint, nullptr);
    ASSERT_NE(configEndpoint, nullptr);
    const EndpointDesc createDesc = createEndpoint->GetEndpointDesc();
    const EndpointDesc configDesc = configEndpoint->GetEndpointDesc();
    EXPECT_EQ(configDesc.protocol, createDesc.protocol);
    EXPECT_EQ(configDesc.loc.locType, createDesc.loc.locType);
    EXPECT_EQ(configDesc.commAddr.type, createDesc.commAddr.type);
    EXPECT_EQ(configDesc.commAddr.addr.s_addr, createDesc.commAddr.addr.s_addr);

    EXPECT_EQ(HcommEndpointDestroy(createHandle), HCCL_SUCCESS);
    EXPECT_EQ(HcommEndpointDestroy(configHandle), HCCL_SUCCESS);
}

TEST_F(TestHcommEndpointConfig, Ut_CreateWithConfig_When_HostRoceIpv4CtrlPlane_Expect_ContextUpdated)
{
    const CommAddr ctrlAddr = MakeIpv4Addr("192.168.56.30");
    HcommEndpointConfig config = MakeConfigWithCtrlAddr(ctrlAddr);
    ASSERT_NE(config, nullptr);
    EndpointDesc endpointDesc = MakeHostRoceDesc("10.10.0.5");
    EndpointHandle handle = nullptr;

    ASSERT_EQ(HcommEndpointCreateWithConfig(&endpointDesc, config, &handle), HCCL_SUCCESS);
    ASSERT_NE(handle, nullptr);
    // 配置对象在创建完成后即可释放，Endpoint 不持有配置对象指针
    EXPECT_EQ(HcommEndpointConfigDestroy(config), HCCL_SUCCESS);

    Endpoint* endpoint = nullptr;
    ASSERT_EQ(HcommEndpointGet(handle, reinterpret_cast<void**>(&endpoint)), HCCL_SUCCESS);
    ASSERT_NE(endpoint, nullptr);
    ServerSocketContext* context = endpoint->GetServerSocketContext();
    ASSERT_NE(context, nullptr);

    CommAddr contextAddr{};
    ASSERT_EQ(context->GetCommAddr(contextAddr), HCCL_SUCCESS);
    EXPECT_EQ(contextAddr.type, COMM_ADDR_TYPE_IP_V4);
    EXPECT_EQ(contextAddr.addr.s_addr, ctrlAddr.addr.s_addr);
    EXPECT_NE(contextAddr.addr.s_addr, endpointDesc.commAddr.addr.s_addr);

    EndpointLocType locType = ENDPOINT_LOC_TYPE_RESERVED;
    EXPECT_EQ(context->GetLocType(locType), HCCL_SUCCESS);
    EXPECT_EQ(locType, ENDPOINT_LOC_TYPE_HOST);

    Hccl::ConnectProtoType protoType = Hccl::ConnectProtoType::INVALID;
    EXPECT_EQ(context->GetProtoType(protoType), HCCL_SUCCESS);
    EXPECT_EQ(protoType, Hccl::ConnectProtoType::TCP);

    EXPECT_EQ(HcommEndpointDestroy(handle), HCCL_SUCCESS);
}

TEST_F(TestHcommEndpointConfig, Ut_CreateWithConfig_When_HostRoceIpv6CtrlPlane_Expect_ContextUpdated)
{
    const CommAddr ctrlAddr = MakeIpv6Addr("2001:db8::130");
    HcommEndpointConfig config = MakeConfigWithCtrlAddr(ctrlAddr);
    ASSERT_NE(config, nullptr);
    EndpointDesc endpointDesc = MakeHostRoceDesc("10.10.0.6");
    EndpointHandle handle = nullptr;

    ASSERT_EQ(HcommEndpointCreateWithConfig(&endpointDesc, config, &handle), HCCL_SUCCESS);
    ASSERT_NE(handle, nullptr);
    EXPECT_EQ(HcommEndpointConfigDestroy(config), HCCL_SUCCESS);

    Endpoint* endpoint = nullptr;
    ASSERT_EQ(HcommEndpointGet(handle, reinterpret_cast<void**>(&endpoint)), HCCL_SUCCESS);
    ASSERT_NE(endpoint, nullptr);
    ServerSocketContext* context = endpoint->GetServerSocketContext();
    ASSERT_NE(context, nullptr);

    CommAddr contextAddr{};
    ASSERT_EQ(context->GetCommAddr(contextAddr), HCCL_SUCCESS);
    EXPECT_EQ(contextAddr.type, COMM_ADDR_TYPE_IP_V6);
    EXPECT_EQ(std::memcmp(&contextAddr.addr6, &ctrlAddr.addr6, sizeof(ctrlAddr.addr6)), 0);
    ExpectCommAddrTailZero(contextAddr, 4U + sizeof(struct in6_addr));

    EndpointLocType locType = ENDPOINT_LOC_TYPE_RESERVED;
    EXPECT_EQ(context->GetLocType(locType), HCCL_SUCCESS);
    EXPECT_EQ(locType, ENDPOINT_LOC_TYPE_HOST);

    Hccl::ConnectProtoType protoType = Hccl::ConnectProtoType::INVALID;
    EXPECT_EQ(context->GetProtoType(protoType), HCCL_SUCCESS);
    EXPECT_EQ(protoType, Hccl::ConnectProtoType::TCP);

    EXPECT_EQ(HcommEndpointDestroy(handle), HCCL_SUCCESS);
}

TEST_F(TestHcommEndpointConfig, Ut_CreateWithConfig_When_DeviceEndpoint_Expect_E_NOT_SUPPORT)
{
    EndpointDesc endpointDesc{};
    endpointDesc.protocol = COMM_PROTOCOL_UB_MEM;
    endpointDesc.loc.locType = ENDPOINT_LOC_TYPE_DEVICE;
    endpointDesc.loc.device.devPhyId = 0U;
    endpointDesc.commAddr = MakeIpv4Addr("10.10.0.11");
    const CommAddr ctrlAddr = MakeIpv4Addr("192.168.56.45");
    HcommEndpointConfig config = MakeConfigWithCtrlAddr(ctrlAddr);
    ASSERT_NE(config, nullptr);
    EndpointHandle handle = nullptr;

    EXPECT_EQ(HcommEndpointCreateWithConfig(&endpointDesc, config, &handle), HCCL_E_NOT_SUPPORT);
    EXPECT_EQ(handle, nullptr);
    EXPECT_EQ(HcommEndpointConfigDestroy(config), HCCL_SUCCESS);
}

TEST_F(TestHcommEndpointConfig, Ut_CreateWithConfig_When_DataPlaneGid_Expect_SeparatedAndGidCopied)
{
    ScopedStubGidInitSuccess gidInitGuard;
    std::string gidText = "mlnx5_1:21";
    const std::string originalGidText = gidText;

    EndpointDesc endpointDesc{};
    endpointDesc.protocol = COMM_PROTOCOL_ROCE;
    endpointDesc.loc.locType = ENDPOINT_LOC_TYPE_HOST;
    endpointDesc.commAddr.type = COMM_ADDR_TYPE_GID;
    endpointDesc.commAddr.hcaNameGidIndex = gidText.c_str();

    const CommAddr ctrlAddr = MakeIpv4Addr("192.168.56.40");
    HcommEndpointConfig config = MakeConfigWithCtrlAddr(ctrlAddr);
    ASSERT_NE(config, nullptr);
    EndpointHandle handle = nullptr;

    ASSERT_EQ(HcommEndpointCreateWithConfig(&endpointDesc, config, &handle), HCCL_SUCCESS);
    ASSERT_NE(handle, nullptr);
    EXPECT_EQ(HcommEndpointConfigDestroy(config), HCCL_SUCCESS);

    // 调用方释放/修改源 GID 字符串后，Endpoint 仍持有创建时拷贝的 GID 文本
    gidText = std::string(256U, 'x');

    Endpoint* endpoint = nullptr;
    ASSERT_EQ(HcommEndpointGet(handle, reinterpret_cast<void**>(&endpoint)), HCCL_SUCCESS);
    ASSERT_NE(endpoint, nullptr);
    const EndpointDesc retainedDesc = endpoint->GetEndpointDesc();
    EXPECT_EQ(retainedDesc.commAddr.type, COMM_ADDR_TYPE_GID);
    ASSERT_NE(retainedDesc.commAddr.hcaNameGidIndex, nullptr);
    EXPECT_EQ(std::string(retainedDesc.commAddr.hcaNameGidIndex), originalGidText);

    ServerSocketContext* context = endpoint->GetServerSocketContext();
    ASSERT_NE(context, nullptr);
    CommAddr contextAddr{};
    ASSERT_EQ(context->GetCommAddr(contextAddr), HCCL_SUCCESS);
    EXPECT_EQ(contextAddr.type, COMM_ADDR_TYPE_IP_V4);
    EXPECT_EQ(contextAddr.addr.s_addr, ctrlAddr.addr.s_addr);

    EXPECT_EQ(HcommEndpointDestroy(handle), HCCL_SUCCESS);
}

TEST_F(TestHcommEndpointConfig, Ut_CreateWithConfig_When_BuiltinCreateFails_Expect_PropagateError)
{
    EndpointDesc endpointDesc = MakeHostRoceDesc("10.10.0.7");
    endpointDesc.protocol = static_cast<CommProtocol>(0x7F);
    const CommAddr ctrlAddr = MakeIpv4Addr("192.168.56.41");
    HcommEndpointConfig config = MakeConfigWithCtrlAddr(ctrlAddr);
    ASSERT_NE(config, nullptr);
    EndpointHandle handle = nullptr;

    EXPECT_EQ(HcommEndpointCreateWithConfig(&endpointDesc, config, &handle), HCCL_E_PARA);
    EXPECT_EQ(handle, nullptr);
    EXPECT_EQ(HcommEndpointConfigDestroy(config), HCCL_SUCCESS);
}

TEST_F(TestHcommEndpointConfig, Ut_CreateWithConfig_When_BuiltinInitFails_Expect_PropagateError)
{
    EndpointDesc endpointDesc = MakeHostRoceDesc("10.10.0.8");
    const CommAddr ctrlAddr = MakeIpv4Addr("192.168.56.42");
    HcommEndpointConfig config = MakeConfigWithCtrlAddr(ctrlAddr);
    ASSERT_NE(config, nullptr);
    EndpointHandle handle = nullptr;
    MOCKER(&Endpoint::CreateEndpoint, EndpointCreateMockType)
        .stubs()
        .with(mockcpp::any(), mockcpp::any(), mockcpp::any())
        .will(invoke(
            +[](const EndpointDesc&, const HcommEndpointConfigData*,
                std::unique_ptr<Endpoint>& endpointPtr) -> HcclResult {
                auto endpoint = std::make_unique<StubEndpoint>(EndpointDesc{});
                endpoint->SetInitRet(HCCL_E_INTERNAL);
                endpointPtr = std::move(endpoint);
                return HCCL_SUCCESS;
            }));

    EXPECT_EQ(HcommEndpointCreateWithConfig(&endpointDesc, config, &handle), HCCL_E_INTERNAL);
    EXPECT_EQ(handle, nullptr);
    EXPECT_EQ(HcommEndpointConfigDestroy(config), HCCL_SUCCESS);
}
