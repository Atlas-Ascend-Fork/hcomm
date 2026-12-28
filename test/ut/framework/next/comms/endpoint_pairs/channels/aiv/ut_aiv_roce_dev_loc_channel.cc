/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <arpa/inet.h>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <future>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "gtest/gtest.h"
#include <mockcpp/mockcpp.hpp>

#include "acl/acl_rt.h"
#include "endpoint.h"
#include "adapter_rts_common.h"
#include "hcomm_c_adpt.h"
#include "channel_param.h"
#include "hcomm_res_defs.h"
#include "hcomm_channel.h"
#include "workflow_pub.h"
#include "transport_pub.h"
#include "mem_device_pub.h"
#include "hccl_socket.h"
#include "aicpu_ts_roce_reged_mem_mgr.h"
#include "aicpu_ts_roce_endpoint.h"
#include "externalinput_pub.h"
#include "dispatcher_ctx.h"
#include "notify_pool.h"

#define private public
#include "aiv_roce_dev_loc_channel.h"
#undef private

using namespace hcomm;

namespace {
// 持 rdmaHandle 的桩 Endpoint：基类 ParseInputParam 需要 GetRdmaHandle 提供句柄
class StubEndpointForAivRoceDevLocChannel : public Endpoint {
public:
    explicit StubEndpointForAivRoceDevLocChannel(const EndpointDesc& desc, void* rdmaHandle) : Endpoint(desc)
    {
        ctxHandle_ = rdmaHandle;
    }

    HcclResult Init(const HcommEndpointConfigData*) override { return HCCL_SUCCESS; }
    void* GetRdmaHandle() override { return ctxHandle_; }
    bool IsCtxHandleValid() const override { return ctxHandle_ != nullptr; }
    LocalRegedMemMgr* GetLocalRegMemMgr() override { return nullptr; }

private:
    void* ctxHandle_{nullptr};
};

HcclResult StubHrtGetDeviceWriteZero(s32* deviceLogicId)
{
    if (deviceLogicId != nullptr) {
        *deviceLogicId = 0;
    }
    return HCCL_SUCCESS;
}

// HcommEndpointGet 的 void** 指针出参不能用 outBound（mockcpp 的 outBound 仅支持引用出参），
// 须用 invoke 桩函数回写出参（先例：ut_socket_process.cc 的 StubSocketMgrHrtGetDevice 系列）
static void* g_aivStubEndpointForParseDeps = nullptr;

static HcommResult StubAivHcommEndpointGet(EndpointHandle /*endpointHandle*/, void** endpoint)
{
    *endpoint = g_aivStubEndpointForParseDeps;
    return static_cast<HcommResult>(HCCL_SUCCESS);
}

// 基类 ParseInputParam 依赖统一 mock：自由函数 hrt + endpoint 注册表查询（HcommEndpointGet）
void StubChannelBaseParseDeps(void* endpointPtr)
{
    g_aivStubEndpointForParseDeps = endpointPtr;
    MOCKER(hrtGetDevice).stubs().with(mockcpp::any()).will(invoke(StubHrtGetDeviceWriteZero));
    MOCKER(hrtGetDevicePhyIdByIndex).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER(HcommEndpointGet).stubs().will(invoke(StubAivHcommEndpointGet));
}

// 假 dataSocket：避免真实 HcclSocket 构造/资源，仅验证状态机流转与 Close/GetStatus 调用
std::shared_ptr<hccl::HcclSocket> FakeDataSocket()
{
    return std::shared_ptr<hccl::HcclSocket>(reinterpret_cast<hccl::HcclSocket*>(0x1), [](hccl::HcclSocket*) {});
}

// 自旋轮询直到 pred 为真或超时：非阻塞轮询接口（PollTransport/GetStatus 状态机）单次调用可能仍处于 INIT，
// 须等待终态再断言（mockcpp detour 跨线程生效，async 线程内的桩可用）
template <typename Pred>
bool SpinUntil(Pred&& pred, std::chrono::milliseconds timeout = std::chrono::milliseconds(5000))
{
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (!pred()) {
        if (std::chrono::steady_clock::now() >= deadline) {
            return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return true;
}

// 构造合法本地/远端 IPv4 + CLIENT 角色参数，供 ParseInputParam / 角色相关用例复用
void PrepareClientRoleParams(
    EndpointDesc& local, HcommChannelDesc& desc, void* rdmaHandle = reinterpret_cast<void*>(0x9U))
{
    local.protocol = COMM_PROTOCOL_ROCE;
    local.loc.locType = ENDPOINT_LOC_TYPE_DEVICE;
    local.loc.device.devPhyId = 0U;
    local.commAddr.type = COMM_ADDR_TYPE_IP_V4;
    ASSERT_EQ(inet_pton(AF_INET, "192.168.10.1", &local.commAddr.addr), 1);
    desc.role = HCOMM_SOCKET_ROLE_CLIENT;
    desc.remoteEndpoint.protocol = COMM_PROTOCOL_ROCE;
    desc.remoteEndpoint.commAddr.type = COMM_ADDR_TYPE_IP_V4;
    ASSERT_EQ(inet_pton(AF_INET, "192.168.10.2", &desc.remoteEndpoint.commAddr.addr), 1);
}

void MockSocketStatus(hccl::HcclSocketStatus status)
{
    MOCKER_CPP(&hccl::HcclSocket::GetStatus).stubs().will(returnValue(status));
    MOCKER_CPP(&hccl::HcclSocket::Close).stubs();
}

// 持 RoCE mem mgr 的桩 Endpoint：GetLocalRegMemMgr 返回传入的 mgr，供 GetRoceRegedMemMgr 依赖注入
class StubEndpointWithRoceMemMgrForAiv : public Endpoint {
public:
    StubEndpointWithRoceMemMgrForAiv(const EndpointDesc& desc, void* rdmaHandle, AicpuTsRoceRegedMemMgr* mgr)
        : Endpoint(desc),
          ctxHandle_(rdmaHandle),
          mgr_(mgr)
    {}

    HcclResult Init(const HcommEndpointConfigData*) override { return HCCL_SUCCESS; }
    LocalRegedMemMgr* GetLocalRegMemMgr() override { return mgr_; }
    void* GetRdmaHandle() override { return ctxHandle_; }
    bool IsCtxHandleValid() const override { return ctxHandle_ != nullptr; }

private:
    void* ctxHandle_{nullptr};
    AicpuTsRoceRegedMemMgr* mgr_{nullptr};
};

// FindDispatcherByCommId 的 invoke 桩：命中时回写出参并返回 true
bool StubFindDispatcherFound(DispatcherCtxPtr* ctx, const char*)
{
    if (ctx != nullptr) {
        *ctx = reinterpret_cast<DispatcherCtxPtr>(0x2);
    }
    return true;
}

// FindDispatcherByCommId 的 invoke 桩：未命中
bool StubFindDispatcherNotFound(DispatcherCtxPtr* /*ctx*/, const char*) { return false; }

// CreateDispatcherCtx 的 invoke 桩：创建成功并回写出参
HcclResult StubCreateDispatcherCtxOk(DispatcherCtxPtr* ctx, u32, const char*)
{
    if (ctx != nullptr) {
        *ctx = reinterpret_cast<DispatcherCtxPtr>(0x2);
    }
    return HCCL_SUCCESS;
}

// CreateDispatcherCtx 的 invoke 桩：创建失败
HcclResult StubCreateDispatcherCtxFail(DispatcherCtxPtr* /*ctx*/, u32, const char*) { return HCCL_E_INTERNAL; }

// CreateDispatcherCtx 的 invoke 桩：返回成功但出参仍为 null
HcclResult StubCreateDispatcherCtxNull(DispatcherCtxPtr* /*ctx*/, u32, const char*) { return HCCL_SUCCESS; }

// GetAllMemHandles 桩 mgr：直接子类覆写回填预设的 HcclBuf 数组。
// 不用 MOCKER_CPP：GetAllMemHandles 是 override 虚函数（基类纯虚），对虚 override 做 detour
// 在本仓无先例且 CI 上曾引发段错误；子类覆写与 StubEndpoint 系列同为仓内成熟桩模式。
class StubAivRoceMemMgr : public AicpuTsRoceRegedMemMgr {
public:
    StubAivRoceMemMgr(void* records, uint32_t count)
        : AicpuTsRoceRegedMemMgr(nullptr, nullptr),
          records_(records),
          count_(count)
    {}

    HcclResult GetAllMemHandles(void** memHandles, uint32_t* memHandleNum) override
    {
        if (memHandles != nullptr) {
            *memHandles = records_;
        }
        if (memHandleNum != nullptr) {
            *memHandleNum = count_;
        }
        return HCCL_SUCCESS;
    }

private:
    void* records_{nullptr};
    uint32_t count_{0};
};

// 对端 MR 交换 payload 的线格式（与源码 MrExchange 一致，6152 字节）
struct UtWireMr {
    uint64_t addr;
    uint64_t size;
    uint32_t key;
    uint32_t reserved;
};

struct UtMrExchange {
    uint32_t count;
    uint32_t reserved;
    UtWireMr records[256];
};

static_assert(sizeof(UtMrExchange) == 6152U, "peer MrExchange wire layout mismatch");

// 构造对端 MR exchange payload：前 fillNum 段按 (addr + i*size, size, key) 填充，其余为零
std::vector<u8> MakeMrExchangePayload(uint32_t count, uint64_t addr, uint64_t size, uint32_t key)
{
    UtMrExchange ex{};
    ex.count = count;
    const uint32_t fillNum = (count < 256U) ? count : 256U;
    for (uint32_t i = 0; i < fillNum; ++i) {
        ex.records[i] = {addr + static_cast<uint64_t>(i) * size, size, key, 0U};
    }
    const auto* bytes = reinterpret_cast<const u8*>(&ex);
    return std::vector<u8>(bytes, bytes + sizeof(ex));
}

std::vector<u8> g_aivPeerExchangePayload;

// Transport::GetExchangeInfo 的 invoke 桩：返回预设的对端 MR exchange payload
std::vector<u8> StubTransportGetExchangeInfo(hccl::Transport* /*self*/) { return g_aivPeerExchangePayload; }

void StubTransportExchangeInfo(std::vector<u8> payload)
{
    g_aivPeerExchangePayload = std::move(payload);
    MOCKER_CPP(&hccl::Transport::GetExchangeInfo).stubs().will(invoke(StubTransportGetExchangeInfo));
}

DBMode g_aivStubSqDbMode = DBMode::HW_DB;
bool g_aivStubSqScqMissing = false;

// Transport::GetAiRMAQueueInfo 的 invoke 桩：返回 1 组 SQ/SCQ 资源（scq 可缺失以触发 E_INTERNAL）
HcclResult StubGetAiRMAQueueInfoOneQueue(hccl::Transport* /*self*/, std::vector<HcclAiRMAQueueInfo>& queues)
{
    HcclAiRMAQueueInfo queueInfo{};
    queueInfo.sq.wqn = 7U;
    queueInfo.sq.bufAddr = 0x100000ULL;
    queueInfo.sq.wqeSize = 64U;
    queueInfo.sq.depth = 2048U;
    queueInfo.sq.headAddr = 0x200000ULL;
    queueInfo.sq.tailAddr = 0x200100ULL;
    queueInfo.sq.dbMode = g_aivStubSqDbMode;
    queueInfo.sq.dbAddr = 0x300000ULL;
    queueInfo.sq.sl = 1U;
    if (!g_aivStubSqScqMissing) {
        queueInfo.scq.cqn = 11U;
        queueInfo.scq.bufAddr = 0x400000ULL;
        queueInfo.scq.cqeSize = 64U;
        queueInfo.scq.depth = 2048U;
        queueInfo.scq.headAddr = 0x500000ULL;
        queueInfo.scq.tailAddr = 0x500100ULL;
        queueInfo.scq.dbAddr = 0x600000ULL;
        // BuildHostEntity 的 send CQ 校验要求 scq.dbMode 为 HW_DB（默认 INVALID_DB 会被拒）
        queueInfo.scq.dbMode = DBMode::HW_DB;
    }
    queues.push_back(queueInfo);
    return HCCL_SUCCESS;
}

void StubTransportAiRMAQueueInfo(DBMode dbMode, bool scqMissing = false)
{
    g_aivStubSqDbMode = dbMode;
    g_aivStubSqScqMissing = scqMissing;
    MOCKER_CPP(&hccl::Transport::GetAiRMAQueueInfo).stubs().will(invoke(StubGetAiRMAQueueInfoOneQueue));
}
} // namespace

class AivRoceDevLocChannelTest : public testing::Test {
protected:
    static void SetUpTestCase() {}
    static void TearDownTestCase() {}
    void SetUp() override {}
    void TearDown() override { GlobalMockObject::verify(); }
};

// ---------- 基础查询/生命周期 ----------

TEST_F(AivRoceDevLocChannelTest, Ut_Clean_WithoutInit_Returns_NOT_SUPPORT)
{
    HcommChannelDesc desc{};
    AivRoceDevLocChannel ch(reinterpret_cast<EndpointHandle>(0x1), desc, COMM_ENGINE_RESERVED);
    EXPECT_EQ(ch.Clean(), HCCL_E_NOT_SUPPORT);
}

TEST_F(AivRoceDevLocChannelTest, Ut_Resume_WithoutInit_Returns_NOT_SUPPORT)
{
    HcommChannelDesc desc{};
    AivRoceDevLocChannel ch(reinterpret_cast<EndpointHandle>(0x1), desc, COMM_ENGINE_RESERVED);
    EXPECT_EQ(ch.Resume(), HCCL_E_NOT_SUPPORT);
}

TEST_F(AivRoceDevLocChannelTest, Ut_GetChannelKind_Returns_AIV_ROCE)
{
    HcommChannelDesc desc{};
    AivRoceDevLocChannel ch(reinterpret_cast<EndpointHandle>(0x1), desc, COMM_ENGINE_RESERVED);
    EXPECT_EQ(ch.GetChannelKind(), HcommChannelKind::AIV_ROCE);
}

TEST_F(AivRoceDevLocChannelTest, Ut_GetStatus_WithoutInit_Returns_INIT)
{
    HcommChannelDesc desc{};
    AivRoceDevLocChannel ch(reinterpret_cast<EndpointHandle>(0x1), desc, COMM_ENGINE_RESERVED);
    EXPECT_EQ(ch.GetStatus(), ChannelStatus::INIT);
}

TEST_F(AivRoceDevLocChannelTest, Ut_GetNotifyNum_WhenNullOut_Returns_E_PTR)
{
    HcommChannelDesc desc{};
    AivRoceDevLocChannel ch(reinterpret_cast<EndpointHandle>(0x1), desc, COMM_ENGINE_RESERVED);
    EXPECT_EQ(ch.GetNotifyNum(nullptr), HCCL_E_PTR);
}

TEST_F(AivRoceDevLocChannelTest, Ut_GetNotifyNum_AlwaysZero_RegardlessOfLocalNotify)
{
    HcommChannelDesc desc{};
    AivRoceDevLocChannel ch(reinterpret_cast<EndpointHandle>(0x1), desc, COMM_ENGINE_RESERVED);
    ch.local_.notifyNum = 9U;
    uint32_t n = 0U;
    EXPECT_EQ(ch.GetNotifyNum(&n), HCCL_SUCCESS);
    // AIV 模式无 notify，GetNotifyNum 恒回填 0
    EXPECT_EQ(n, 0U);
}

TEST_F(AivRoceDevLocChannelTest, Ut_GetRemoteMems_Returns_E_NOT_SUPPORT)
{
    HcommChannelDesc desc{};
    AivRoceDevLocChannel ch(reinterpret_cast<EndpointHandle>(0x1), desc, COMM_ENGINE_RESERVED);
    uint32_t n = 0U;
    EXPECT_EQ(ch.GetRemoteMems(&n, nullptr, nullptr), HCCL_E_NOT_SUPPORT);
}

TEST_F(AivRoceDevLocChannelTest, Ut_GetChannelEntity_Returns_NonNull)
{
    HcommChannelDesc desc{};
    AivRoceDevLocChannel ch(reinterpret_cast<EndpointHandle>(0x1), desc, COMM_ENGINE_RESERVED);
    EXPECT_NE(ch.GetChannelEntity(), nullptr);
}

TEST_F(AivRoceDevLocChannelTest, Ut_IsChannelReady_WithoutInit_Returns_False)
{
    HcommChannelDesc desc{};
    AivRoceDevLocChannel ch(reinterpret_cast<EndpointHandle>(0x1), desc, COMM_ENGINE_RESERVED);
    EXPECT_FALSE(ch.IsChannelReady());
}

TEST_F(AivRoceDevLocChannelTest, Ut_Init_When_EndpointHandleNull_Returns_E_PTR)
{
    HcommChannelDesc desc{};
    AivRoceDevLocChannel ch(static_cast<EndpointHandle>(nullptr), desc, COMM_ENGINE_RESERVED);
    EXPECT_EQ(ch.Init(), HCCL_E_PTR);
}

// ---------- ParseInputParam ----------

TEST_F(AivRoceDevLocChannelTest, Ut_ParseInputParam_WhenRdmaHandleNull_Returns_E_PTR)
{
    EndpointDesc local{};
    HcommChannelDesc desc{};
    PrepareClientRoleParams(local, desc, nullptr);
    StubEndpointForAivRoceDevLocChannel stub(local, nullptr);
    AivRoceDevLocChannel ch(reinterpret_cast<EndpointHandle>(&stub), desc, COMM_ENGINE_RESERVED);
    StubChannelBaseParseDeps(&stub);
    EXPECT_EQ(ch.ParseInputParam(), HCCL_E_PTR);
}

TEST_F(AivRoceDevLocChannelTest, Ut_ParseInputParam_WhenClientRole_Returns_SUCCESS_AndNotifyZero)
{
    EndpointDesc local{};
    HcommChannelDesc desc{};
    PrepareClientRoleParams(local, desc);
    desc.notifyNum = 5U;
    auto mgr = std::make_shared<StubAivRoceMemMgr>(nullptr, 0U);
    StubEndpointWithRoceMemMgrForAiv stub(local, reinterpret_cast<void*>(0x9U), mgr.get());
    AivRoceDevLocChannel ch(reinterpret_cast<EndpointHandle>(&stub), desc, COMM_ENGINE_RESERVED);
    StubChannelBaseParseDeps(&stub);
    EXPECT_EQ(ch.ParseInputParam(), HCCL_SUCCESS);
    // AIV 模式不需要 notify，强制清零
    EXPECT_EQ(ch.local_.notifyNum, 0U);
}

TEST_F(AivRoceDevLocChannelTest, Ut_ParseInputParam_WhenServerRole_Returns_SUCCESS)
{
    EndpointDesc local{};
    local.protocol = COMM_PROTOCOL_ROCE;
    local.loc.locType = ENDPOINT_LOC_TYPE_DEVICE;
    local.commAddr.type = COMM_ADDR_TYPE_IP_V4;
    ASSERT_EQ(inet_pton(AF_INET, "192.168.10.1", &local.commAddr.addr), 1);
    HcommChannelDesc desc{};
    desc.role = HCOMM_SOCKET_ROLE_SERVER;
    desc.remoteEndpoint.protocol = COMM_PROTOCOL_ROCE;
    desc.remoteEndpoint.commAddr.type = COMM_ADDR_TYPE_IP_V4;
    ASSERT_EQ(inet_pton(AF_INET, "192.168.10.2", &desc.remoteEndpoint.commAddr.addr), 1);
    auto mgr = std::make_shared<StubAivRoceMemMgr>(nullptr, 0U);
    StubEndpointWithRoceMemMgrForAiv stub(local, reinterpret_cast<void*>(0x9U), mgr.get());
    AivRoceDevLocChannel ch(reinterpret_cast<EndpointHandle>(&stub), desc, COMM_ENGINE_RESERVED);
    StubChannelBaseParseDeps(&stub);
    EXPECT_EQ(ch.ParseInputParam(), HCCL_SUCCESS);
}

TEST_F(AivRoceDevLocChannelTest, Ut_ParseInputParam_WhenRoleReserved_Returns_SUCCESS)
{
    EndpointDesc local{};
    HcommChannelDesc desc{};
    PrepareClientRoleParams(local, desc);
    desc.role = HCOMM_SOCKET_ROLE_RESERVED;
    auto mgr = std::make_shared<StubAivRoceMemMgr>(nullptr, 0U);
    StubEndpointWithRoceMemMgrForAiv stub(local, reinterpret_cast<void*>(0x9U), mgr.get());
    AivRoceDevLocChannel ch(reinterpret_cast<EndpointHandle>(&stub), desc, COMM_ENGINE_RESERVED);
    StubChannelBaseParseDeps(&stub);
    EXPECT_EQ(ch.ParseInputParam(), HCCL_SUCCESS);
    // 无显式角色时按 IP 比较定角色：local .1 < remote .2，按 (localStr > remoteStr) 判定为 client
    EXPECT_FALSE(ch.local_.isSocketServer);
}

TEST_F(AivRoceDevLocChannelTest, Ut_ParseInputParam_WhenSameIp_Returns_E_PARA)
{
    EndpointDesc local{};
    local.protocol = COMM_PROTOCOL_ROCE;
    local.loc.locType = ENDPOINT_LOC_TYPE_DEVICE;
    local.commAddr.type = COMM_ADDR_TYPE_IP_V4;
    ASSERT_EQ(inet_pton(AF_INET, "192.168.10.1", &local.commAddr.addr), 1);
    HcommChannelDesc desc{};
    desc.role = HCOMM_SOCKET_ROLE_RESERVED;
    desc.remoteEndpoint.protocol = COMM_PROTOCOL_ROCE;
    desc.remoteEndpoint.commAddr.type = COMM_ADDR_TYPE_IP_V4;
    ASSERT_EQ(inet_pton(AF_INET, "192.168.10.1", &desc.remoteEndpoint.commAddr.addr), 1);
    StubEndpointForAivRoceDevLocChannel stub(local, reinterpret_cast<void*>(0x9U));
    AivRoceDevLocChannel ch(reinterpret_cast<EndpointHandle>(&stub), desc, COMM_ENGINE_RESERVED);
    StubChannelBaseParseDeps(&stub);
    EXPECT_EQ(ch.ParseInputParam(), HCCL_E_PARA);
}

TEST_F(AivRoceDevLocChannelTest, Ut_ParseInputParam_WhenCommAddrTypeInvalid_Returns_E_PARA)
{
    EndpointDesc local{};
    local.protocol = COMM_PROTOCOL_ROCE;
    local.loc.locType = ENDPOINT_LOC_TYPE_DEVICE;
    local.commAddr.type = static_cast<CommAddrType>(255);
    HcommChannelDesc desc{};
    desc.role = HCOMM_SOCKET_ROLE_CLIENT;
    desc.remoteEndpoint.protocol = COMM_PROTOCOL_ROCE;
    desc.remoteEndpoint.commAddr.type = COMM_ADDR_TYPE_IP_V4;
    ASSERT_EQ(inet_pton(AF_INET, "192.168.20.1", &desc.remoteEndpoint.commAddr.addr), 1);
    StubEndpointForAivRoceDevLocChannel stub(local, reinterpret_cast<void*>(0x9U));
    AivRoceDevLocChannel ch(reinterpret_cast<EndpointHandle>(&stub), desc, COMM_ENGINE_RESERVED);
    StubChannelBaseParseDeps(&stub);
    EXPECT_EQ(ch.ParseInputParam(), HCCL_E_PARA);
}

// ---------- ParseInputParam MR 校验 ----------

TEST_F(AivRoceDevLocChannelTest, Ut_ParseInputParam_WhenMrsExceedMax_Returns_E_PARA)
{
    EndpointDesc local{};
    HcommChannelDesc desc{};
    PrepareClientRoleParams(local, desc);
    desc.exchangeAllMems = true;
    auto mgr = std::make_shared<StubAivRoceMemMgr>(nullptr, 257U);
    StubEndpointWithRoceMemMgrForAiv stub(local, reinterpret_cast<void*>(0x9U), mgr.get());
    AivRoceDevLocChannel ch(reinterpret_cast<EndpointHandle>(&stub), desc, COMM_ENGINE_RESERVED);
    StubChannelBaseParseDeps(&stub);
    EXPECT_EQ(ch.ParseInputParam(), HCCL_E_PARA);
}

TEST_F(AivRoceDevLocChannelTest, Ut_ParseInputParam_WhenMemHandleUnregistered_Returns_E_PARA)
{
    EndpointDesc local{};
    HcommChannelDesc desc{};
    PrepareClientRoleParams(local, desc);
    hccl::LocalRdmaRmaBuffer parent(nullptr, nullptr, 0U, hccl::RmaMemType::DEVICE);
    hccl::LocalRdmaRmaBuffer bufA(
        nullptr, reinterpret_cast<void*>(0x100000ULL), 4096U, hccl::RmaMemType::DEVICE, parent);
    HcclBuf reged[1] = {{nullptr, 0U, &bufA}};
    auto mgr = std::make_shared<StubAivRoceMemMgr>(reged, 1U);
    // memHandles/memHandleNum 须在 ch 构造前设置：Channel 构造即拷贝 channelDesc_
    HcommMemHandle handles[1] = {reinterpret_cast<HcommMemHandle>(0xDEAD1000ULL)};
    desc.memHandles = handles;
    desc.memHandleNum = 1U;
    StubEndpointWithRoceMemMgrForAiv stub(local, reinterpret_cast<void*>(0x9U), mgr.get());
    AivRoceDevLocChannel ch(reinterpret_cast<EndpointHandle>(&stub), desc, COMM_ENGINE_RESERVED);
    StubChannelBaseParseDeps(&stub);
    EXPECT_EQ(ch.ParseInputParam(), HCCL_E_PARA);
}

TEST_F(AivRoceDevLocChannelTest, Ut_ParseInputParam_WhenRegisteredMems_FillsLocalMds)
{
    EndpointDesc local{};
    HcommChannelDesc desc{};
    PrepareClientRoleParams(local, desc);
    // 别名构造绕过真实 RDMA 注册：DEVICE 类型下 GetDevAddr 直回构造地址，GetDevAddr/GetSize 为内联不可 mock
    hccl::LocalRdmaRmaBuffer parent(nullptr, nullptr, 0U, hccl::RmaMemType::DEVICE);
    hccl::LocalRdmaRmaBuffer bufA(
        nullptr, reinterpret_cast<void*>(0x100000ULL), 4096U, hccl::RmaMemType::DEVICE, parent);
    hccl::LocalRdmaRmaBuffer bufB(
        nullptr, reinterpret_cast<void*>(0x200000ULL), 8192U, hccl::RmaMemType::DEVICE, parent);
    MOCKER_CPP(&hccl::LocalRdmaRmaBuffer::GetKey).stubs().will(returnValue(0x5A5A5A5AU));
    HcclBuf reged[2] = {{nullptr, 0U, &bufA}, {nullptr, 0U, &bufB}};
    auto mgr = std::make_shared<StubAivRoceMemMgr>(reged, 2U);
    // memHandles/memHandleNum 须在 ch 构造前设置：Channel 构造即拷贝 channelDesc_
    HcommMemHandle handles[2] = {&bufA, &bufB};
    desc.memHandles = handles;
    desc.memHandleNum = 2U;
    StubEndpointWithRoceMemMgrForAiv stub(local, reinterpret_cast<void*>(0x9U), mgr.get());
    AivRoceDevLocChannel ch(reinterpret_cast<EndpointHandle>(&stub), desc, COMM_ENGINE_RESERVED);
    StubChannelBaseParseDeps(&stub);
    ASSERT_EQ(ch.ParseInputParam(), HCCL_SUCCESS);
    ASSERT_EQ(ch.localMds_.size(), 2U);
    EXPECT_EQ(ch.localMds_[0].devAddr, 0x100000ULL);
    EXPECT_EQ(ch.localMds_[0].size, 4096U);
    EXPECT_EQ(ch.localMds_[0].key, 0x5A5A5A5AU);
    EXPECT_EQ(ch.localMds_[1].devAddr, 0x200000ULL);
    EXPECT_EQ(ch.localMds_[1].size, 8192U);
}

TEST_F(AivRoceDevLocChannelTest, Ut_ParseInputParam_WhenExchangeAllMems_UsesMgrRegistered)
{
    EndpointDesc local{};
    HcommChannelDesc desc{};
    PrepareClientRoleParams(local, desc);
    desc.exchangeAllMems = true;
    hccl::LocalRdmaRmaBuffer parent(nullptr, nullptr, 0U, hccl::RmaMemType::DEVICE);
    hccl::LocalRdmaRmaBuffer bufA(
        nullptr, reinterpret_cast<void*>(0x100000ULL), 4096U, hccl::RmaMemType::DEVICE, parent);
    hccl::LocalRdmaRmaBuffer bufB(
        nullptr, reinterpret_cast<void*>(0x200000ULL), 8192U, hccl::RmaMemType::DEVICE, parent);
    MOCKER_CPP(&hccl::LocalRdmaRmaBuffer::GetKey).stubs().will(returnValue(0x5A5A5A5AU));
    HcclBuf reged[2] = {{nullptr, 0U, &bufA}, {nullptr, 0U, &bufB}};
    auto mgr = std::make_shared<StubAivRoceMemMgr>(reged, 2U);
    StubEndpointWithRoceMemMgrForAiv stub(local, reinterpret_cast<void*>(0x9U), mgr.get());
    AivRoceDevLocChannel ch(reinterpret_cast<EndpointHandle>(&stub), desc, COMM_ENGINE_RESERVED);
    StubChannelBaseParseDeps(&stub);
    ASSERT_EQ(ch.ParseInputParam(), HCCL_SUCCESS);
    ASSERT_EQ(ch.localMds_.size(), 2U);
    EXPECT_EQ(ch.localMds_[0].devAddr, 0x100000ULL);
    EXPECT_EQ(ch.localMds_[1].devAddr, 0x200000ULL);
}

// ---------- BuildSocketTagName ----------

TEST_F(AivRoceDevLocChannelTest, Ut_BuildSocketTagName_WhenChannelNameSet_Returns_SUCCESS)
{
    HcommChannelDesc desc{};
    char name[] = "aiv_test_channel";
    desc.channelName = name;
    AivRoceDevLocChannel ch(reinterpret_cast<EndpointHandle>(0x1), desc, COMM_ENGINE_RESERVED);
    std::string tag;
    EXPECT_EQ(ch.BuildSocketTagName(tag), HCCL_SUCCESS);
    EXPECT_EQ(tag, "aiv_test_channel");
}

TEST_F(AivRoceDevLocChannelTest, Ut_BuildSocketTagName_WhenChannelNameTooLong_Returns_E_PARA)
{
    HcommChannelDesc desc{};
    char longName[SOCK_CONN_TAG_SIZE + 16] = {0};
    memset(longName, 'a', sizeof(longName) - 1U);
    desc.channelName = longName;
    AivRoceDevLocChannel ch(reinterpret_cast<EndpointHandle>(0x1), desc, COMM_ENGINE_RESERVED);
    std::string tag;
    EXPECT_EQ(ch.BuildSocketTagName(tag), HCCL_E_PARA);
}

TEST_F(AivRoceDevLocChannelTest, Ut_BuildSocketTagName_WhenValidIpv4_Returns_SUCCESS)
{
    HcommChannelDesc desc{};
    AivRoceDevLocChannel ch(reinterpret_cast<EndpointHandle>(0x1), desc, COMM_ENGINE_RESERVED);
    ch.local_.ep.commAddr.type = COMM_ADDR_TYPE_IP_V4;
    ASSERT_EQ(inet_pton(AF_INET, "192.168.10.1", &ch.local_.ep.commAddr.addr), 1);
    ch.remote_.ep.commAddr.type = COMM_ADDR_TYPE_IP_V4;
    ASSERT_EQ(inet_pton(AF_INET, "192.168.10.2", &ch.remote_.ep.commAddr.addr), 1);
    ch.local_.isSocketServer = false;
    ch.channelDesc_.port = 16666U;
    std::string tag;
    EXPECT_EQ(ch.BuildSocketTagName(tag), HCCL_SUCCESS);
    EXPECT_FALSE(tag.empty());
    EXPECT_NE(tag.find('_'), std::string::npos);
}

TEST_F(AivRoceDevLocChannelTest, Ut_BuildSocketTagName_WhenValidIpv6_Returns_SUCCESS)
{
    HcommChannelDesc desc{};
    AivRoceDevLocChannel ch(reinterpret_cast<EndpointHandle>(0x1), desc, COMM_ENGINE_RESERVED);
    ch.local_.ep.commAddr.type = COMM_ADDR_TYPE_IP_V6;
    ASSERT_EQ(inet_pton(AF_INET6, "fe80::1", &ch.local_.ep.commAddr.addr6), 1);
    ch.remote_.ep.commAddr.type = COMM_ADDR_TYPE_IP_V6;
    ASSERT_EQ(inet_pton(AF_INET6, "fe80::2", &ch.remote_.ep.commAddr.addr6), 1);
    ch.local_.isSocketServer = true;
    std::string tag;
    EXPECT_EQ(ch.BuildSocketTagName(tag), HCCL_SUCCESS);
    EXPECT_FALSE(tag.empty());
}

TEST_F(AivRoceDevLocChannelTest, Ut_BuildSocketTagName_WhenCommAddrTypeInvalid_Returns_NOT_SUPPORT)
{
    HcommChannelDesc desc{};
    AivRoceDevLocChannel ch(reinterpret_cast<EndpointHandle>(0x1), desc, COMM_ENGINE_RESERVED);
    ch.local_.ep.commAddr.type = static_cast<CommAddrType>(255);
    ch.remote_.ep.commAddr.type = COMM_ADDR_TYPE_IP_V4;
    ASSERT_EQ(inet_pton(AF_INET, "192.168.10.2", &ch.remote_.ep.commAddr.addr), 1);
    std::string tag;
    EXPECT_EQ(ch.BuildSocketTagName(tag), HCCL_E_NOT_SUPPORT);
}

// ---------- StartListen / BuildSocket / AssignDispatcherCommId / ConfigureTransportParaForRoce ----------

TEST_F(AivRoceDevLocChannelTest, Ut_StartListen_Returns_SUCCESS)
{
    HcommChannelDesc desc{};
    AivRoceDevLocChannel ch(reinterpret_cast<EndpointHandle>(0x1), desc, COMM_ENGINE_RESERVED);
    EXPECT_EQ(ch.StartListen(), HCCL_SUCCESS);
}

TEST_F(AivRoceDevLocChannelTest, Ut_BuildSocket_WhenBuildDataSocketOk_Returns_SUCCESS_AndSocketConnecting)
{
    HcommChannelDesc desc{};
    AivRoceDevLocChannel ch(reinterpret_cast<EndpointHandle>(0x1), desc, COMM_ENGINE_RESERVED);
    MOCKER_CPP(&AivRoceDevLocChannel::BuildDataSocket).stubs().will(returnValue(HCCL_SUCCESS));
    EXPECT_EQ(ch.BuildSocket(), HCCL_SUCCESS);
    EXPECT_EQ(ch.roceStatus_, AivRoceDevLocChannel::RoceStatus::SOCKET_CONNECTING);
}

TEST_F(AivRoceDevLocChannelTest, Ut_AssignDispatcherCommId_Returns_SUCCESS_AndNonEmpty)
{
    HcommChannelDesc desc{};
    AivRoceDevLocChannel ch(reinterpret_cast<EndpointHandle>(0x1), desc, COMM_ENGINE_RESERVED);
    EXPECT_EQ(ch.AssignDispatcherCommId(), HCCL_SUCCESS);
    EXPECT_FALSE(ch.dispatcherCommId_.empty());
}

TEST_F(AivRoceDevLocChannelTest, Ut_ConfigureTransportParaForRoce_SetsTimeoutAndNicDeploy)
{
    HcommChannelDesc desc{};
    AivRoceDevLocChannel ch(reinterpret_cast<EndpointHandle>(0x1), desc, COMM_ENGINE_RESERVED);
    ch.ConfigureTransportParaForRoce();
    EXPECT_EQ(ch.transportPara_.timeout, std::chrono::milliseconds(120000));
    EXPECT_EQ(ch.transportPara_.nicDeploy, NICDeployment::NIC_DEPLOYMENT_DEVICE);
}

// ---------- GetStatus / GetRoceStatus 状态机 ----------

TEST_F(AivRoceDevLocChannelTest, Ut_GetStatus_WhenSocketConnectingAndSocketOk_Returns_READY)
{
    HcommChannelDesc desc{};
    AivRoceDevLocChannel ch(reinterpret_cast<EndpointHandle>(0x1), desc, COMM_ENGINE_RESERVED);
    ch.dataSocket_ = FakeDataSocket();
    ch.roceStatus_ = AivRoceDevLocChannel::RoceStatus::SOCKET_CONNECTING;
    MockSocketStatus(hccl::HcclSocketStatus::SOCKET_OK);
    // 预置已完成的 transport 初始化 future：避免异步线程回调 mock 桩与主线程 socket 桩并发
    std::promise<HcclResult> initResult;
    ch.transportInit_ = initResult.get_future();
    initResult.set_value(HCCL_SUCCESS);
    EXPECT_EQ(ch.GetStatus(), ChannelStatus::READY);
    EXPECT_EQ(ch.roceStatus_, AivRoceDevLocChannel::RoceStatus::READY);
}

TEST_F(AivRoceDevLocChannelTest, Ut_GetStatus_WhenSocketConnectingAndSocketTimeout_Returns_SOCKET_TIMEOUT)
{
    HcommChannelDesc desc{};
    AivRoceDevLocChannel ch(reinterpret_cast<EndpointHandle>(0x1), desc, COMM_ENGINE_RESERVED);
    ch.dataSocket_ = FakeDataSocket();
    ch.roceStatus_ = AivRoceDevLocChannel::RoceStatus::SOCKET_CONNECTING;
    MockSocketStatus(hccl::HcclSocketStatus::SOCKET_TIMEOUT);
    EXPECT_EQ(ch.GetStatus(), ChannelStatus::SOCKET_TIMEOUT);
    EXPECT_EQ(ch.roceStatus_, AivRoceDevLocChannel::RoceStatus::FAILED);
}

TEST_F(AivRoceDevLocChannelTest, Ut_GetStatus_WhenSocketConnectingAndSocketError_Returns_FAILED)
{
    HcommChannelDesc desc{};
    AivRoceDevLocChannel ch(reinterpret_cast<EndpointHandle>(0x1), desc, COMM_ENGINE_RESERVED);
    ch.dataSocket_ = FakeDataSocket();
    ch.roceStatus_ = AivRoceDevLocChannel::RoceStatus::SOCKET_CONNECTING;
    MockSocketStatus(hccl::HcclSocketStatus::SOCKET_ERROR);
    EXPECT_EQ(ch.GetStatus(), ChannelStatus::FAILED);
    EXPECT_EQ(ch.roceStatus_, AivRoceDevLocChannel::RoceStatus::FAILED);
}

TEST_F(AivRoceDevLocChannelTest, Ut_GetStatus_WhenSocketConnectingAndSocketInit_Returns_INIT)
{
    HcommChannelDesc desc{};
    AivRoceDevLocChannel ch(reinterpret_cast<EndpointHandle>(0x1), desc, COMM_ENGINE_RESERVED);
    ch.dataSocket_ = FakeDataSocket();
    ch.roceStatus_ = AivRoceDevLocChannel::RoceStatus::SOCKET_CONNECTING;
    MockSocketStatus(hccl::HcclSocketStatus::SOCKET_INIT);
    EXPECT_EQ(ch.GetStatus(), ChannelStatus::INIT);
}

TEST_F(AivRoceDevLocChannelTest, Ut_GetStatus_WhenSocketOkAndBuildDispatcherOk_Returns_READY)
{
    HcommChannelDesc desc{};
    AivRoceDevLocChannel ch(reinterpret_cast<EndpointHandle>(0x1), desc, COMM_ENGINE_RESERVED);
    ch.dataSocket_ = FakeDataSocket();
    ch.roceStatus_ = AivRoceDevLocChannel::RoceStatus::SOCKET_OK;
    // 预置已完成的 transport 初始化 future：避免异步线程回调 mock 桩与主线程调用并发
    std::promise<HcclResult> initResult;
    ch.transportInit_ = initResult.get_future();
    initResult.set_value(HCCL_SUCCESS);
    EXPECT_EQ(ch.GetStatus(), ChannelStatus::READY);
    EXPECT_EQ(ch.roceStatus_, AivRoceDevLocChannel::RoceStatus::READY);
}

TEST_F(AivRoceDevLocChannelTest, Ut_GetStatus_WhenSocketOkAndBuildDispatcherFail_Returns_FAILED)
{
    HcommChannelDesc desc{};
    AivRoceDevLocChannel ch(reinterpret_cast<EndpointHandle>(0x1), desc, COMM_ENGINE_RESERVED);
    ch.dataSocket_ = FakeDataSocket();
    ch.roceStatus_ = AivRoceDevLocChannel::RoceStatus::SOCKET_OK;
    MockSocketStatus(hccl::HcclSocketStatus::SOCKET_INIT);
    std::promise<HcclResult> initResult;
    ch.transportInit_ = initResult.get_future();
    initResult.set_value(HCCL_E_INTERNAL);
    EXPECT_EQ(ch.GetStatus(), ChannelStatus::FAILED);
    EXPECT_EQ(ch.roceStatus_, AivRoceDevLocChannel::RoceStatus::FAILED);
}

TEST_F(AivRoceDevLocChannelTest, Ut_GetStatus_WhenReady_Returns_READY)
{
    HcommChannelDesc desc{};
    AivRoceDevLocChannel ch(reinterpret_cast<EndpointHandle>(0x1), desc, COMM_ENGINE_RESERVED);
    ch.dataSocket_ = FakeDataSocket();
    ch.roceStatus_ = AivRoceDevLocChannel::RoceStatus::READY;
    MockSocketStatus(hccl::HcclSocketStatus::SOCKET_INIT);
    EXPECT_EQ(ch.GetStatus(), ChannelStatus::READY);
}

TEST_F(AivRoceDevLocChannelTest, Ut_GetStatus_WhenFailed_Returns_FAILED)
{
    HcommChannelDesc desc{};
    AivRoceDevLocChannel ch(reinterpret_cast<EndpointHandle>(0x1), desc, COMM_ENGINE_RESERVED);
    ch.dataSocket_ = FakeDataSocket();
    ch.roceStatus_ = AivRoceDevLocChannel::RoceStatus::FAILED;
    MockSocketStatus(hccl::HcclSocketStatus::SOCKET_INIT);
    EXPECT_EQ(ch.GetStatus(), ChannelStatus::FAILED);
}

// ---------- PollTransport（非阻塞异步初始化） ----------

TEST_F(AivRoceDevLocChannelTest, Ut_PollTransport_WhenAclrtGetCurrentContextFails_Returns_FAILED)
{
    HcommChannelDesc desc{};
    AivRoceDevLocChannel ch(reinterpret_cast<EndpointHandle>(0x1), desc, COMM_ENGINE_RESERVED);
    MOCKER(aclrtGetCurrentContext).stubs().will(returnValue(ACL_ERROR_RT_CONTEXT_NULL));
    EXPECT_EQ(ch.PollTransport(), ChannelStatus::FAILED);
    // 未启动异步初始化任务
    EXPECT_FALSE(ch.transportInit_.valid());
}

TEST_F(AivRoceDevLocChannelTest, Ut_PollTransport_WhenAsyncPending_Returns_INIT)
{
    HcommChannelDesc desc{};
    // promise 须在 ch 之后声明：析构时 promise 先析构触发 broken_promise，ch 的 wait() 不阻塞
    AivRoceDevLocChannel ch(reinterpret_cast<EndpointHandle>(0x1), desc, COMM_ENGINE_RESERVED);
    std::promise<HcclResult> pending;
    ch.transportInit_ = pending.get_future();
    EXPECT_EQ(ch.PollTransport(), ChannelStatus::INIT);
    EXPECT_TRUE(ch.transportInit_.valid());
}

TEST_F(AivRoceDevLocChannelTest, Ut_PollTransport_WhenInitSuccess_Returns_READY)
{
    HcommChannelDesc desc{};
    AivRoceDevLocChannel ch(reinterpret_cast<EndpointHandle>(0x1), desc, COMM_ENGINE_RESERVED);
    std::promise<HcclResult> pending;
    ch.transportInit_ = pending.get_future();
    pending.set_value(HCCL_SUCCESS);
    EXPECT_EQ(ch.PollTransport(), ChannelStatus::READY);
    // get() 已消费结果，后续轮询会重新发起初始化
    EXPECT_FALSE(ch.transportInit_.valid());
}

TEST_F(AivRoceDevLocChannelTest, Ut_PollTransport_WhenInitFailed_Returns_FAILED)
{
    HcommChannelDesc desc{};
    AivRoceDevLocChannel ch(reinterpret_cast<EndpointHandle>(0x1), desc, COMM_ENGINE_RESERVED);
    std::promise<HcclResult> pending;
    ch.transportInit_ = pending.get_future();
    pending.set_value(HCCL_E_INTERNAL);
    EXPECT_EQ(ch.PollTransport(), ChannelStatus::FAILED);
}

TEST_F(AivRoceDevLocChannelTest, Ut_PollTransport_WhenRealAsyncBuildOk_EventuallyReady)
{
    HcommChannelDesc desc{};
    AivRoceDevLocChannel ch(reinterpret_cast<EndpointHandle>(0x1), desc, COMM_ENGINE_RESERVED);
    MOCKER_CPP(&AivRoceDevLocChannel::BuildDispatcherAndTransport).stubs().will(returnValue(HCCL_SUCCESS));
    ChannelStatus status = ChannelStatus::INIT;
    const bool settled = SpinUntil([&ch, &status]() {
        status = ch.PollTransport();
        return status != ChannelStatus::INIT;
    });
    EXPECT_TRUE(settled);
    EXPECT_EQ(status, ChannelStatus::READY);
}

TEST_F(AivRoceDevLocChannelTest, Ut_PollTransport_WhenRealAsyncBuildFail_EventuallyFailed)
{
    HcommChannelDesc desc{};
    AivRoceDevLocChannel ch(reinterpret_cast<EndpointHandle>(0x1), desc, COMM_ENGINE_RESERVED);
    MOCKER_CPP(&AivRoceDevLocChannel::BuildDispatcherAndTransport).stubs().will(returnValue(HCCL_E_INTERNAL));
    ChannelStatus status = ChannelStatus::INIT;
    const bool settled = SpinUntil([&ch, &status]() {
        status = ch.PollTransport();
        return status != ChannelStatus::INIT;
    });
    EXPECT_TRUE(settled);
    EXPECT_EQ(status, ChannelStatus::FAILED);
}

// ---------- 析构：ownsDispatcherCtx 时销毁 dispatcher ctx ----------

TEST_F(AivRoceDevLocChannelTest, Ut_Dtor_WhenOwnsDispatcherCtx_DestroysCtx)
{
    HcommChannelDesc desc{};
    MOCKER(DestroyDispatcherCtx).expects(exactly(1)).will(returnValue(HCCL_SUCCESS));
    {
        AivRoceDevLocChannel ch(reinterpret_cast<EndpointHandle>(0x1), desc, COMM_ENGINE_RESERVED);
        ch.dispatcherCtx_ = reinterpret_cast<DispatcherCtxPtr>(0x1);
        ch.ownsDispatcherCtx_ = true;
    }
}

// ---------- BuildDataSocket ----------

TEST_F(AivRoceDevLocChannelTest, Ut_BuildDataSocket_WhenDynamicCastFails_Returns_E_PTR)
{
    // endpoint 非 AicpuTsRoceEndpoint：dynamic_cast 失败
    EndpointDesc local{};
    StubEndpointForAivRoceDevLocChannel stub(local, reinterpret_cast<void*>(0x9U));
    HcommChannelDesc desc{};
    AivRoceDevLocChannel ch(reinterpret_cast<EndpointHandle>(&stub), desc, COMM_ENGINE_RESERVED);
    EXPECT_EQ(ch.BuildDataSocket(), HCCL_E_PTR);
}

TEST_F(AivRoceDevLocChannelTest, Ut_BuildDataSocket_WhenNetDevNull_Returns_E_PTR)
{
    // 真实 AicpuTsRoceEndpoint：ctor 空体、GetNetDev 返回 null
    EndpointDesc local{};
    AicpuTsRoceEndpoint ep(local);
    HcommChannelDesc desc{};
    AivRoceDevLocChannel ch(reinterpret_cast<EndpointHandle>(&ep), desc, COMM_ENGINE_RESERVED);
    EXPECT_EQ(ch.BuildDataSocket(), HCCL_E_PTR);
}

// ---------- BuildDispatcherAndTransport ----------

TEST_F(AivRoceDevLocChannelTest, Ut_BuildDispatcherAndTransport_WhenDispatcherNull_Returns_E_PTR)
{
    HcommChannelDesc desc{};
    AivRoceDevLocChannel ch(reinterpret_cast<EndpointHandle>(0x1), desc, COMM_ENGINE_RESERVED);
    // 真实 DispatcherCtx 栈对象：GetDispatcher 返回 null
    hccl::DispatcherCtx dctx(0U);
    ch.dispatcherCtx_ = reinterpret_cast<DispatcherCtxPtr>(&dctx);
    MOCKER_CPP(&AivRoceDevLocChannel::AssignDispatcherCommId).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&AivRoceDevLocChannel::EnsureDispatcherCtx).stubs().will(returnValue(HCCL_SUCCESS));
    EXPECT_EQ(ch.BuildDispatcherAndTransport(), HCCL_E_PTR);
}

// ---------- EnsureDispatcherCtx ----------

TEST_F(AivRoceDevLocChannelTest, Ut_EnsureDispatcherCtx_WhenFound_Returns_SUCCESS_AndNotOwns)
{
    HcommChannelDesc desc{};
    AivRoceDevLocChannel ch(reinterpret_cast<EndpointHandle>(0x1), desc, COMM_ENGINE_RESERVED);
    ch.dispatcherCommId_ = "hcomm_roce_ch_test";
    MOCKER(FindDispatcherByCommId).stubs().will(invoke(StubFindDispatcherFound));
    EXPECT_EQ(ch.EnsureDispatcherCtx(0U), HCCL_SUCCESS);
    EXPECT_FALSE(ch.ownsDispatcherCtx_);
    EXPECT_NE(ch.dispatcherCtx_, nullptr);
}

TEST_F(AivRoceDevLocChannelTest, Ut_EnsureDispatcherCtx_WhenCreateOk_Returns_SUCCESS_AndOwns)
{
    HcommChannelDesc desc{};
    AivRoceDevLocChannel ch(reinterpret_cast<EndpointHandle>(0x1), desc, COMM_ENGINE_RESERVED);
    ch.dispatcherCommId_ = "hcomm_roce_ch_test";
    MOCKER(FindDispatcherByCommId).stubs().will(invoke(StubFindDispatcherNotFound));
    MOCKER(CreateDispatcherCtx).stubs().will(invoke(StubCreateDispatcherCtxOk));
    // 析构时 owns=true 且 ctx 非空会调用 DestroyDispatcherCtx
    MOCKER(DestroyDispatcherCtx).stubs().will(returnValue(HCCL_SUCCESS));
    EXPECT_EQ(ch.EnsureDispatcherCtx(0U), HCCL_SUCCESS);
    EXPECT_TRUE(ch.ownsDispatcherCtx_);
    EXPECT_NE(ch.dispatcherCtx_, nullptr);
}

TEST_F(AivRoceDevLocChannelTest, Ut_EnsureDispatcherCtx_WhenCreateFails_Returns_Error)
{
    HcommChannelDesc desc{};
    AivRoceDevLocChannel ch(reinterpret_cast<EndpointHandle>(0x1), desc, COMM_ENGINE_RESERVED);
    ch.dispatcherCommId_ = "hcomm_roce_ch_test";
    MOCKER(FindDispatcherByCommId).stubs().will(invoke(StubFindDispatcherNotFound));
    MOCKER(CreateDispatcherCtx).stubs().will(invoke(StubCreateDispatcherCtxFail));
    EXPECT_EQ(ch.EnsureDispatcherCtx(0U), HCCL_E_INTERNAL);
}

TEST_F(AivRoceDevLocChannelTest, Ut_EnsureDispatcherCtx_WhenCreateReturnsNullCtx_Returns_E_PTR)
{
    HcommChannelDesc desc{};
    AivRoceDevLocChannel ch(reinterpret_cast<EndpointHandle>(0x1), desc, COMM_ENGINE_RESERVED);
    ch.dispatcherCommId_ = "hcomm_roce_ch_test";
    MOCKER(FindDispatcherByCommId).stubs().will(invoke(StubFindDispatcherNotFound));
    MOCKER(CreateDispatcherCtx).stubs().will(invoke(StubCreateDispatcherCtxNull));
    EXPECT_EQ(ch.EnsureDispatcherCtx(0U), HCCL_E_PTR);
}

// ---------- ConfigureMachineParaForTransport ----------

TEST_F(AivRoceDevLocChannelTest, Ut_ConfigureMachineParaForTransport_WhenAivEngine_SetsQpOffloadAndCqCstm)
{
    DevType devType = DevType::DEV_TYPE_910B;
    MOCKER(hrtGetDevice).stubs().with(mockcpp::any()).will(invoke(StubHrtGetDeviceWriteZero));
    MOCKER(hrtGetDeviceType).stubs().with(outBound(devType)).will(returnValue(HCCL_SUCCESS));

    HcommChannelDesc desc{};
    AivRoceDevLocChannel ch(reinterpret_cast<EndpointHandle>(0x1), desc, COMM_ENGINE_AIV);
    ch.local_.isSocketServer = false;
    ch.local_.ep.loc.device.devPhyId = 2U;
    ch.channelDesc_.roceAttr.tc = 0xffU;
    ch.channelDesc_.roceAttr.sl = 0xffU;

    ASSERT_EQ(ch.ConfigureMachineParaForTransport(), HCCL_SUCCESS);
    EXPECT_EQ(ch.machinePara_.qpMode, QPMode::OFFLOAD);
    EXPECT_TRUE(ch.machinePara_.aivCqCstm);
    // AIV 直通模式：drain/userMem/notify 均关闭
    EXPECT_EQ(ch.machinePara_.drainEnable, false);
    EXPECT_EQ(ch.machinePara_.userMemEnable, false);
    EXPECT_EQ(ch.machinePara_.notifyNum, 0U);
}

TEST_F(AivRoceDevLocChannelTest, Ut_ConfigureMachineParaForTransport_WhenUserTcSlRetry_PassedThrough)
{
    DevType devType = DevType::DEV_TYPE_910B;
    MOCKER(hrtGetDevice).stubs().with(mockcpp::any()).will(invoke(StubHrtGetDeviceWriteZero));
    MOCKER(hrtGetDeviceType).stubs().with(outBound(devType)).will(returnValue(HCCL_SUCCESS));

    HcommChannelDesc desc{};
    AivRoceDevLocChannel ch(reinterpret_cast<EndpointHandle>(0x1), desc, COMM_ENGINE_RESERVED);
    ch.local_.isSocketServer = false;
    ch.channelDesc_.roceAttr.tc = 3U;
    ch.channelDesc_.roceAttr.sl = 4U;
    ch.channelDesc_.roceAttr.retryCnt = 5U;
    ch.channelDesc_.roceAttr.retryInterval = 6U;

    ASSERT_EQ(ch.ConfigureMachineParaForTransport(), HCCL_SUCCESS);
    EXPECT_EQ(ch.machinePara_.tc, 3U);
    EXPECT_EQ(ch.machinePara_.sl, 4U);
    EXPECT_EQ(ch.machinePara_.retryCnt, 5U);
    EXPECT_EQ(ch.machinePara_.retryInterval, 6U);
}

TEST_F(AivRoceDevLocChannelTest, Ut_ConfigureMachineParaForTransport_WhenHrtGetDeviceFails_Returns_Error)
{
    MOCKER(hrtGetDevice).stubs().with(mockcpp::any()).will(returnValue(HCCL_E_INTERNAL));

    HcommChannelDesc desc{};
    AivRoceDevLocChannel ch(reinterpret_cast<EndpointHandle>(0x1), desc, COMM_ENGINE_RESERVED);
    ch.local_.isSocketServer = false;
    EXPECT_EQ(ch.ConfigureMachineParaForTransport(), HCCL_E_INTERNAL);
}

TEST_F(AivRoceDevLocChannelTest, Ut_ConfigureMachineParaForTransport_WhenDepthsDefault_Expect_DefaultValues)
{
    DevType devType = DevType::DEV_TYPE_910B;
    MOCKER(hrtGetDevice).stubs().with(mockcpp::any()).will(invoke(StubHrtGetDeviceWriteZero));
    MOCKER(hrtGetDeviceType).stubs().with(outBound(devType)).will(returnValue(HCCL_SUCCESS));

    HcommChannelDesc desc{};
    AivRoceDevLocChannel ch(reinterpret_cast<EndpointHandle>(0x1), desc, COMM_ENGINE_RESERVED);
    ch.local_.isSocketServer = false;
    ch.local_.ep.loc.device.devPhyId = 2U;
    ch.channelDesc_.roceAttr.tc = 0xffU;
    ch.channelDesc_.roceAttr.sl = 0xffU;
    ch.channelDesc_.roceAttr.sqDepth = 0U;
    ch.channelDesc_.roceAttr.scqDepth = 0xFFFFFFFFU;

    ASSERT_EQ(ch.ConfigureMachineParaForTransport(), HCCL_SUCCESS);
    EXPECT_EQ(ch.machinePara_.queueDepthAttr.sqDepth, 2048U);
    EXPECT_EQ(ch.machinePara_.queueDepthAttr.sendCqDepth, 2048U);
}

TEST_F(AivRoceDevLocChannelTest, Ut_ConfigureMachineParaForTransport_WhenDepthsUserConfigured_Expect_PassedThrough)
{
    DevType devType = DevType::DEV_TYPE_910B;
    MOCKER(hrtGetDevice).stubs().with(mockcpp::any()).will(invoke(StubHrtGetDeviceWriteZero));
    MOCKER(hrtGetDeviceType).stubs().with(outBound(devType)).will(returnValue(HCCL_SUCCESS));

    HcommChannelDesc desc{};
    AivRoceDevLocChannel ch(reinterpret_cast<EndpointHandle>(0x1), desc, COMM_ENGINE_RESERVED);
    ch.local_.isSocketServer = false;
    ch.local_.ep.loc.device.devPhyId = 2U;
    ch.channelDesc_.roceAttr.tc = 0xffU;
    ch.channelDesc_.roceAttr.sl = 0xffU;
    ch.channelDesc_.roceAttr.sqDepth = 256U;
    ch.channelDesc_.roceAttr.scqDepth = 1024U;

    ASSERT_EQ(ch.ConfigureMachineParaForTransport(), HCCL_SUCCESS);
    EXPECT_EQ(ch.machinePara_.queueDepthAttr.sqDepth, 256U);
    EXPECT_EQ(ch.machinePara_.queueDepthAttr.sendCqDepth, 1024U);
}

TEST_F(AivRoceDevLocChannelTest, Ut_ConfigureMachineParaForTransport_WhenMixedDepths_Expect_RespectivelyResolved)
{
    DevType devType = DevType::DEV_TYPE_910B;
    MOCKER(hrtGetDevice).stubs().with(mockcpp::any()).will(invoke(StubHrtGetDeviceWriteZero));
    MOCKER(hrtGetDeviceType).stubs().with(outBound(devType)).will(returnValue(HCCL_SUCCESS));

    HcommChannelDesc desc{};
    AivRoceDevLocChannel ch(reinterpret_cast<EndpointHandle>(0x1), desc, COMM_ENGINE_RESERVED);
    ch.local_.isSocketServer = false;
    ch.local_.ep.loc.device.devPhyId = 2U;
    ch.channelDesc_.roceAttr.tc = 0xffU;
    ch.channelDesc_.roceAttr.sl = 0xffU;
    ch.channelDesc_.roceAttr.sqDepth = 256U;
    ch.channelDesc_.roceAttr.scqDepth = 0xFFFFFFFFU;

    ASSERT_EQ(ch.ConfigureMachineParaForTransport(), HCCL_SUCCESS);
    EXPECT_EQ(ch.machinePara_.queueDepthAttr.sqDepth, 256U);
    EXPECT_EQ(ch.machinePara_.queueDepthAttr.sendCqDepth, 2048U);
}

// ---------- CreateAndInitTransport（NotifyPool 失败分支；成功路径会真实构造 Transport，跳过） ----------

// CreateAndInitTransport 不做 NotifyPool 生命周期管理（notifyPool_ 仅作为 Transport 构造参数），
// 覆盖两个失败路径：Transport 构造抛异常转 E_PTR；Transport::Init 失败时清理并转发错误码
TEST_F(AivRoceDevLocChannelTest, Ut_CreateAndInitTransport_WhenTransportCtorThrows_Returns_E_PTR)
{
    HcommChannelDesc desc{};
    AivRoceDevLocChannel ch(reinterpret_cast<EndpointHandle>(0x1), desc, COMM_ENGINE_RESERVED);
    // drainEnable=true 且 notifyPool_ 未初始化时 Transport 构造抛异常，EXCEPTION_CATCH 转 E_PTR
    ch.machinePara_.drainEnable = true;
    EXPECT_EQ(ch.CreateAndInitTransport(nullptr), HCCL_E_PTR);
}

TEST_F(AivRoceDevLocChannelTest, Ut_CreateAndInitTransport_WhenTransportInitFails_Returns_Error)
{
    HcommChannelDesc desc{};
    AivRoceDevLocChannel ch(reinterpret_cast<EndpointHandle>(0x1), desc, COMM_ENGINE_RESERVED);
    // drain 默认 false 时 Transport 构造成功，mock Init 失败验证转发与清理
    MOCKER_CPP(&hccl::Transport::Init).stubs().will(returnValue(HCCL_E_INTERNAL));
    EXPECT_EQ(ch.CreateAndInitTransport(nullptr), HCCL_E_INTERNAL);
}

// ---------- GetHostEntityCapacity ----------

TEST_F(AivRoceDevLocChannelTest, Ut_GetHostEntityCapacity_WhenOk_Returns_Counts)
{
    HcommChannelDesc desc{};
    AivRoceDevLocChannel ch(reinterpret_cast<EndpointHandle>(0x1), desc, COMM_ENGINE_RESERVED);
    ch.localMds_.emplace_back();
    ch.localMds_.emplace_back();
    MOCKER(GetExternalInputQpsPerConnection).stubs().will(returnValue(1024U));

    uint32_t lb = 0U;
    uint32_t rb = 0U;
    uint32_t sq = 0U;
    uint32_t cq = 0U;
    EXPECT_EQ(ch.GetHostEntityCapacity(lb, rb, sq, cq), HCCL_SUCCESS);
    EXPECT_EQ(lb, 2U);    // localMds_.size()
    EXPECT_EQ(rb, 256U);  // MAX_CHANNEL_MRS 上限
    EXPECT_EQ(sq, 1024U); // max(ROCE_DEFAULT_QUEUE_NUM=1, QpsPerConnection=1024)
    EXPECT_EQ(cq, sq);
}

TEST_F(AivRoceDevLocChannelTest, Ut_GetHostEntityCapacity_WhenQpsZero_SqFallsBackToDefault)
{
    HcommChannelDesc desc{};
    AivRoceDevLocChannel ch(reinterpret_cast<EndpointHandle>(0x1), desc, COMM_ENGINE_RESERVED);
    MOCKER(GetExternalInputQpsPerConnection).stubs().will(returnValue(0U));

    uint32_t lb = 0U;
    uint32_t rb = 0U;
    uint32_t sq = 0U;
    uint32_t cq = 0U;
    EXPECT_EQ(ch.GetHostEntityCapacity(lb, rb, sq, cq), HCCL_SUCCESS);
    EXPECT_EQ(lb, 0U);
    EXPECT_EQ(rb, 256U);
    EXPECT_EQ(sq, 1U); // 回退到 ROCE_DEFAULT_QUEUE_NUM
    EXPECT_EQ(cq, sq);
}

// ---------- ConfigureChannelTransport ----------

TEST_F(AivRoceDevLocChannelTest, Ut_ConfigureChannelTransport_FillsNeedNotifyFalseAndMrPayload)
{
    HcommChannelDesc desc{};
    AivRoceDevLocChannel ch(reinterpret_cast<EndpointHandle>(0x1), desc, COMM_ENGINE_RESERVED);
    RoceMemDetails mr1{};
    mr1.devAddr = 0x100000ULL;
    mr1.size = 4096U;
    mr1.key = 0x5A5A5A5AU;
    RoceMemDetails mr2{};
    mr2.devAddr = 0x200000ULL;
    mr2.size = 8192U;
    mr2.key = 0x6A6A6A6AU;
    ch.localMds_ = {mr1, mr2};

    hccl::MachinePara params{};
    ASSERT_EQ(ch.ConfigureChannelTransport(params), HCCL_SUCCESS);
    EXPECT_FALSE(params.needNotify);
    ASSERT_EQ(params.exchangeInfo.size(), sizeof(UtMrExchange));
    UtMrExchange ex{};
    std::memcpy(&ex, params.exchangeInfo.data(), sizeof(ex));
    EXPECT_EQ(ex.count, 2U);
    EXPECT_EQ(ex.reserved, 0U);
    EXPECT_EQ(ex.records[0].addr, 0x100000ULL);
    EXPECT_EQ(ex.records[0].size, 4096U);
    EXPECT_EQ(ex.records[0].key, 0x5A5A5A5AU);
    EXPECT_EQ(ex.records[1].addr, 0x200000ULL);
    EXPECT_EQ(ex.records[1].size, 8192U);
    EXPECT_EQ(ex.records[1].key, 0x6A6A6A6AU);
}

// ---------- BuildHostEntity ----------

TEST_F(AivRoceDevLocChannelTest, Ut_BuildHostEntity_WhenTransportNull_Returns_E_PTR)
{
    HcommChannelDesc desc{};
    AivRoceDevLocChannel ch(reinterpret_cast<EndpointHandle>(0x1), desc, COMM_ENGINE_RESERVED);
    ChannelEntity hostEntity{};
    std::vector<RegedBufferEntity> locBufList;
    std::vector<RegedBufferEntity> rmtBufList;
    std::vector<SqContext> sqList;
    std::vector<CqContext> cqList;
    EXPECT_EQ(ch.BuildHostEntity(hostEntity, locBufList, rmtBufList, sqList, cqList), HCCL_E_PTR);
}

TEST_F(AivRoceDevLocChannelTest, Ut_BuildHostEntity_WhenExchangeSizeMismatch_Returns_E_PARA)
{
    HcommChannelDesc desc{};
    AivRoceDevLocChannel ch(reinterpret_cast<EndpointHandle>(0x1), desc, COMM_ENGINE_RESERVED);
    ch.transport_ = std::make_unique<hccl::Transport>();
    StubTransportExchangeInfo(std::vector<u8>(32U, 0U));
    ChannelEntity hostEntity{};
    std::vector<RegedBufferEntity> locBufList;
    std::vector<RegedBufferEntity> rmtBufList;
    std::vector<SqContext> sqList;
    std::vector<CqContext> cqList;
    EXPECT_EQ(ch.BuildHostEntity(hostEntity, locBufList, rmtBufList, sqList, cqList), HCCL_E_PARA);
}

TEST_F(AivRoceDevLocChannelTest, Ut_BuildHostEntity_WhenPeerCountExceedsMax_Returns_E_PARA)
{
    HcommChannelDesc desc{};
    AivRoceDevLocChannel ch(reinterpret_cast<EndpointHandle>(0x1), desc, COMM_ENGINE_RESERVED);
    ch.transport_ = std::make_unique<hccl::Transport>();
    StubTransportExchangeInfo(MakeMrExchangePayload(257U, 0x900000ULL, 8192U, 0x1234U));
    ChannelEntity hostEntity{};
    std::vector<RegedBufferEntity> locBufList;
    std::vector<RegedBufferEntity> rmtBufList;
    std::vector<SqContext> sqList;
    std::vector<CqContext> cqList;
    EXPECT_EQ(ch.BuildHostEntity(hostEntity, locBufList, rmtBufList, sqList, cqList), HCCL_E_PARA);
}

TEST_F(AivRoceDevLocChannelTest, Ut_BuildHostEntity_WhenOk_HwDb_FillsSqCqBuffersAndEntity)
{
    HcommChannelDesc desc{};
    AivRoceDevLocChannel ch(reinterpret_cast<EndpointHandle>(0x1), desc, COMM_ENGINE_AIV);
    RoceMemDetails localMr{};
    localMr.devAddr = 0x100000ULL;
    localMr.size = 4096U;
    localMr.key = 0x5A5A5A5AU;
    ch.localMds_ = {localMr};
    ch.local_.devicePhyId = 3U;
    ch.transport_ = std::make_unique<hccl::Transport>();
    StubTransportExchangeInfo(MakeMrExchangePayload(2U, 0x900000ULL, 8192U, 0x1234U));
    StubTransportAiRMAQueueInfo(DBMode::HW_DB);

    ChannelEntity hostEntity{};
    std::vector<RegedBufferEntity> locBufList;
    std::vector<RegedBufferEntity> rmtBufList;
    std::vector<SqContext> sqList;
    std::vector<CqContext> cqList;
    ASSERT_EQ(ch.BuildHostEntity(hostEntity, locBufList, rmtBufList, sqList, cqList), HCCL_SUCCESS);
    // 本地 buffer：RMA 类型 + lkey
    ASSERT_EQ(locBufList.size(), 1U);
    EXPECT_EQ(locBufList[0].type, REGED_BUFFER_RMA);
    EXPECT_EQ(locBufList[0].bufferInfo.rma.addr, 0x100000ULL);
    EXPECT_EQ(locBufList[0].bufferInfo.rma.size, 4096U);
    EXPECT_EQ(locBufList[0].bufferInfo.rma.protectionInfo.type, PROTECTION_TYPE_ROCE);
    EXPECT_EQ(locBufList[0].bufferInfo.rma.protectionInfo.memInfo.roce.lkey, 0x5A5A5A5AU);
    // 远端 buffer：rkey，按对端 records 逐段展开
    ASSERT_EQ(rmtBufList.size(), 2U);
    EXPECT_EQ(rmtBufList[0].bufferInfo.rma.addr, 0x900000ULL);
    EXPECT_EQ(rmtBufList[0].bufferInfo.rma.size, 8192U);
    EXPECT_EQ(rmtBufList[0].bufferInfo.rma.protectionInfo.memInfo.roce.rkey, 0x1234U);
    EXPECT_EQ(rmtBufList[1].bufferInfo.rma.addr, 0x902000ULL);
    EXPECT_EQ(rmtBufList[1].bufferInfo.rma.size, 8192U);
    EXPECT_EQ(rmtBufList[1].bufferInfo.rma.protectionInfo.memInfo.roce.rkey, 0x1234U);
    // SQ context：HW_DB 模式仅回填 dbHwVa
    ASSERT_EQ(sqList.size(), 1U);
    EXPECT_EQ(sqList[0].type, SQ_CONTEXT_TYPE_ROCE);
    EXPECT_EQ(sqList[0].contextInfo.roceSq.sqVa, 0x100000ULL);
    EXPECT_EQ(sqList[0].contextInfo.roceSq.headAddr, 0x200000ULL);
    EXPECT_EQ(sqList[0].contextInfo.roceSq.tailAddr, 0x200100ULL);
    EXPECT_EQ(sqList[0].contextInfo.roceSq.dbHwVa, 0x300000ULL);
    EXPECT_EQ(sqList[0].contextInfo.roceSq.dbSwVa, 0U);
    EXPECT_EQ(sqList[0].contextInfo.roceSq.qpn, 7U);
    EXPECT_EQ(sqList[0].contextInfo.roceSq.wqeSize, 64U);
    EXPECT_EQ(sqList[0].contextInfo.roceSq.depth, 2048U);
    EXPECT_EQ(sqList[0].contextInfo.roceSq.sl, 1U);
    // CQ context：直接取 transport 上报的 scq
    ASSERT_EQ(cqList.size(), 1U);
    EXPECT_EQ(cqList[0].type, CQ_CONTEXT_TYPE_ROCE);
    EXPECT_EQ(cqList[0].contextInfo.roceCq.cqVa, 0x400000ULL);
    EXPECT_EQ(cqList[0].contextInfo.roceCq.headAddr, 0x500000ULL);
    EXPECT_EQ(cqList[0].contextInfo.roceCq.tailAddr, 0x500100ULL);
    EXPECT_EQ(cqList[0].contextInfo.roceCq.dbHwVa, 0x600000ULL);
    EXPECT_EQ(cqList[0].contextInfo.roceCq.cqn, 11U);
    EXPECT_EQ(cqList[0].contextInfo.roceCq.cqeSize, 64U);
    EXPECT_EQ(cqList[0].contextInfo.roceCq.cqDepth, 2048U);
    // entity 字段
    EXPECT_EQ(hostEntity.engine, COMM_ENGINE_AIV);
    EXPECT_EQ(hostEntity.protocol, COMM_PROTOCOL_ROCE);
    EXPECT_EQ(hostEntity.devInfo.devPhyId, 3U);
    EXPECT_EQ(hostEntity.localNotifyNum, 0U);
    EXPECT_EQ(hostEntity.remoteNotifyNum, 0U);
    ASSERT_EQ(hostEntity.localBufferNum, 1U);
    EXPECT_EQ(hostEntity.localBufferAddr, locBufList.data());
    ASSERT_EQ(hostEntity.remoteBufferNum, 2U);
    EXPECT_EQ(hostEntity.remoteBufferAddr, rmtBufList.data());
    ASSERT_EQ(hostEntity.sqNum, 1U);
    EXPECT_EQ(hostEntity.sqContextAddr, sqList.data());
    ASSERT_EQ(hostEntity.cqNum, 1U);
    EXPECT_EQ(hostEntity.cqContextAddr, cqList.data());
}

TEST_F(AivRoceDevLocChannelTest, Ut_BuildHostEntity_WhenSwDb_FillsDbSwVa)
{
    HcommChannelDesc desc{};
    AivRoceDevLocChannel ch(reinterpret_cast<EndpointHandle>(0x1), desc, COMM_ENGINE_RESERVED);
    ch.transport_ = std::make_unique<hccl::Transport>();
    StubTransportExchangeInfo(MakeMrExchangePayload(0U, 0x900000ULL, 8192U, 0x1234U));
    StubTransportAiRMAQueueInfo(DBMode::SW_DB);

    ChannelEntity hostEntity{};
    std::vector<RegedBufferEntity> locBufList;
    std::vector<RegedBufferEntity> rmtBufList;
    std::vector<SqContext> sqList;
    std::vector<CqContext> cqList;
    ASSERT_EQ(ch.BuildHostEntity(hostEntity, locBufList, rmtBufList, sqList, cqList), HCCL_SUCCESS);
    // SW_DB 模式仅回填 dbSwVa
    ASSERT_EQ(sqList.size(), 1U);
    EXPECT_EQ(sqList[0].contextInfo.roceSq.dbSwVa, 0x300000ULL);
    EXPECT_EQ(sqList[0].contextInfo.roceSq.dbHwVa, 0U);
    // 对端 MR 数为 0 且本端 localMds_ 为空：buffer 列表为空，Addr 回填 nullptr
    EXPECT_EQ(hostEntity.localBufferNum, 0U);
    EXPECT_EQ(hostEntity.localBufferAddr, nullptr);
    EXPECT_EQ(hostEntity.remoteBufferNum, 0U);
    EXPECT_EQ(hostEntity.remoteBufferAddr, nullptr);
}

TEST_F(AivRoceDevLocChannelTest, Ut_BuildHostEntity_WhenScqMissing_Returns_E_INTERNAL)
{
    HcommChannelDesc desc{};
    AivRoceDevLocChannel ch(reinterpret_cast<EndpointHandle>(0x1), desc, COMM_ENGINE_RESERVED);
    ch.transport_ = std::make_unique<hccl::Transport>();
    StubTransportExchangeInfo(MakeMrExchangePayload(0U, 0x900000ULL, 8192U, 0x1234U));
    StubTransportAiRMAQueueInfo(DBMode::HW_DB, true);

    ChannelEntity hostEntity{};
    std::vector<RegedBufferEntity> locBufList;
    std::vector<RegedBufferEntity> rmtBufList;
    std::vector<SqContext> sqList;
    std::vector<CqContext> cqList;
    EXPECT_EQ(ch.BuildHostEntity(hostEntity, locBufList, rmtBufList, sqList, cqList), HCCL_E_INTERNAL);
    // sq 已先入列，scq 缺失在后续校验失败
    EXPECT_EQ(sqList.size(), 1U);
    EXPECT_EQ(cqList.size(), 0U);
}
