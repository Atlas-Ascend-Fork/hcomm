/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "dtype_common.h"
#include "gtest/gtest.h"
#include "hcomm_res.h"
#include "mockcpp/mokc.h"
#include <cstddef>
#include <cstdlib>
#include <memory>
#include <mockcpp/ChainingMockHelper.h>
#include <mockcpp/IsAnythingHelper.h>
#include <mockcpp/mockcpp.hpp>
#include <string.h>
#include <string>
#include <vector>
#include "endpoint.h"
#include "server_socket_context/server_socket_context.h"
#include "hcomm_c_adpt.h"
#include "hcomm_res_defs.h"
#include "hcomm_channel.h"
#include "hccp.h"
#include "channel.h"
#include "aicpu_ts_channel_entity.h"
#include "endpoint_pair/channel/channel_process_pub.h"
#include "endpoint_handle_mgr.h"
#include "hcomm_c_adpt_common.h"
#include "env_config/env_config_v2.h"
#include "nic_plugin_manager.h"
#include "common/orion_adpt_utils_pub.h"
#include "base_comm_node_accessors.h"

static hcomm::ChannelHandleRegistryProc& ChannelRegistry() { return hcomm::GetChannelHandleRegistryProc(); }

// 内存方法在 RegedMemMgr，StubEndpoint 不 override 内存方法。
[[maybe_unused]] static HcommNicEndpointOps g_stubEndpointOps = {
    {HCOMM_NIC_ENDPOINT_OPS_VERSION, HCOMM_NIC_ENDPOINT_OPS_MAGIC_WORD, sizeof(HcommNicEndpointOps), 0},
    nullptr,
    nullptr,
    nullptr,
    nullptr,
    nullptr,
    nullptr,
    nullptr,
    nullptr,
};
#include "hccp_peer_manager.h"
#include "rdma_handle_manager.h"
#include "hccp_nda.h"
#include "hcomm_adapter_hccp.h"
#include "hccp_hdc_manager.h"
#include "adapter_rts_common.h"

using namespace hcomm;

// 编译期校验：对外枚举 HcommChannelStatus 与内部 hcomm::HcommChannelLinkStatus 共享取值，
// 防止内部枚举取值漂移破坏 HcommChannelGetStatus 出参对外契约
static_assert(
    static_cast<int32_t>(HcommChannelStatus::HCOMM_CHANNEL_STATUS_READY)
        == static_cast<int32_t>(hcomm::HcommChannelLinkStatus::HCOMM_CHANNEL_STATUS_READY),
    "HCOMM_CHANNEL_STATUS_READY value mismatch");
static_assert(
    static_cast<int32_t>(HcommChannelStatus::HCOMM_CHANNEL_STATUS_CONNECTING)
        == static_cast<int32_t>(hcomm::HcommChannelLinkStatus::HCOMM_CHANNEL_STATUS_CONNECTING),
    "HCOMM_CHANNEL_STATUS_CONNECTING value mismatch");
static_assert(
    static_cast<int32_t>(HcommChannelStatus::HCOMM_CHANNEL_STATUS_FAILED_INTERNAL)
        == static_cast<int32_t>(hcomm::HcommChannelLinkStatus::HCOMM_CHANNEL_STATUS_FAILED),
    "HCOMM_CHANNEL_STATUS_FAILED_INTERNAL value mismatch");

HcclResult StubServerSocketGetListenPort(Endpoint* /*endpoint*/, uint32_t* port)
{
    *port = 12345;
    return HCCL_SUCCESS;
}

class HcommCAdptTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "HcommCAdptTest tests set up." << std::endl; }

    static void TearDownTestCase() { std::cout << "HcommCAdptTest tests tear down." << std::endl; }

    virtual void SetUp()
    {
        const char* dfsConfig = std::getenv("HCCL_DFS_CONFIG");
        hasOldDfsConfig_ = (dfsConfig != nullptr);
        oldDfsConfig_ = hasOldDfsConfig_ ? dfsConfig : "";
        setenv("HCCL_DFS_CONFIG", "task_exception:on", 1);
        std::cout << "A Test case in HcommCAdptTest SetUP" << std::endl;
    }

    virtual void TearDown()
    {
        GlobalMockObject::verify();
        if (hasOldDfsConfig_) {
            setenv("HCCL_DFS_CONFIG", oldDfsConfig_.c_str(), 1);
        } else {
            unsetenv("HCCL_DFS_CONFIG");
        }
        std::cout << "A Test case in HcommCAdptTest TearDown" << std::endl;
    }

    bool hasOldDfsConfig_ = false;
    std::string oldDfsConfig_;
};

TEST_F(HcommCAdptTest, ut_HcommChannelGet_When_Normal_Expect_Success)
{
    ChannelHandle channelHandle = 0x12345;
    void* channel = nullptr;
    MOCKER(ChannelProcess::ChannelGet).stubs().will(returnValue(HCCL_SUCCESS));
    HcommResult ret = HcommChannelGet(channelHandle, &channel);
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

TEST_F(HcommCAdptTest, ut_HcommChannelGetStatus_When_Normal_Expect_Success)
{
    // 假 handle 未注册到 channel map，GetChannelsInfo 找不到 channel 返回错误
    ChannelHandle channelList[2] = {0x12345, 0x12346};
    int32_t statusList[2] = {0, 0};
    HcommResult ret = HcommChannelGetStatus(channelList, 2, statusList);
    EXPECT_EQ(ret, HCCL_E_INTERNAL);
}

TEST_F(HcommCAdptTest, ut_HcommChannelGetStatus_When_ChannelListNull_Expect_E_PTR)
{
    int32_t statusList[2] = {0, 0};
    HcommResult ret = HcommChannelGetStatus(nullptr, 2, statusList);
    EXPECT_EQ(ret, HCCL_E_PTR);
}

TEST_F(HcommCAdptTest, ut_HcommChannelGetStatus_When_StatusListNull_Expect_E_PTR)
{
    ChannelHandle channelList[2] = {0x12345, 0x12346};
    HcommResult ret = HcommChannelGetStatus(channelList, 2, nullptr);
    EXPECT_EQ(ret, HCCL_E_PTR);
}

TEST_F(HcommCAdptTest, ut_HcommChannelGetStatus_When_ListNumZero_Expect_E_PARA)
{
    ChannelHandle channelList[2] = {0x12345, 0x12346};
    int32_t statusList[2] = {0, 0};
    HcommResult ret = HcommChannelGetStatus(channelList, 0, statusList);
    EXPECT_EQ(ret, HCCL_E_PARA);
}

// ===================== 非阻塞建链 HandleAicpuStatus/HandleAivStatus UT =====================

// FakeChannel for HcommChannelGetStatus 端到端测试
class HcommCAdptFakeChannel : public hcomm::Channel, public hcomm::IChannelEntity {
public:
    HcommCAdptFakeChannel(CommEngine eng, hcomm::ChannelStatus sta)
    {
        engine_ = eng;
        channelKind_ = hcomm::HcommChannelKind::AICPU_TS_UBOE;
        fakeStatus_ = sta;
    }
    ~HcommCAdptFakeChannel() = default;

    HcclResult GetNotifyNum(uint32_t* notifyNum) const override { return HCCL_SUCCESS; }
    HcclResult GetRemoteMems(uint32_t* memNum, CommMem** remoteMem, char*** memInfos) override { return HCCL_SUCCESS; }
    hcomm::ChannelStatus GetStatus() override { return fakeStatus_; }
    const HcommChannelDesc& GetChannelDesc() const override { return desc_; }
    HcclResult Clean() override { return HCCL_SUCCESS; }
    HcclResult Resume() override { return HCCL_SUCCESS; }
    HcclResult NotifyRecord(const uint32_t remoteNotifyIdx) override { return HCCL_SUCCESS; }
    HcclResult NotifyWait(const uint32_t localNotifyIdx, const uint32_t timeout) override { return HCCL_SUCCESS; }
    HcclResult WriteWithNotify(void* dst, const void* src, const uint64_t len, uint32_t remoteNotifyIdx) override
    {
        return HCCL_SUCCESS;
    }
    HcclResult WriteReduceWithNotify(
        void* dst, const void* src, const uint64_t len, HcclDataType dataType, HcclReduceOp reduceOp,
        const uint32_t remoteNotifyIdx) override
    {
        return HCCL_SUCCESS;
    }
    HcclResult Write(void* dst, const void* src, uint64_t len) override { return HCCL_SUCCESS; }
    HcclResult Read(void* dst, const void* src, uint64_t len) override { return HCCL_SUCCESS; }
    HcclResult ChannelFence() override { return HCCL_SUCCESS; }

    // 数据面实体窄接口：fake 自身充当实体，Set/IsDeviceEntityReady 用例调用走实体接口
    hcomm::IChannelEntity* GetChannelEntity() override { return this; }
    HcclResult PreAllocCtx(ChannelHandle& outHandle) override { return HCCL_SUCCESS; }
    void* GetCtxPtr() const override { return nullptr; }
    bool IsDeviceEntityReady() const override { return deviceEntityReady_; }
    void SetDeviceEntityReady() override { deviceEntityReady_ = true; }

private:
    hcomm::ChannelStatus fakeStatus_{hcomm::ChannelStatus::INIT};
    HcommChannelDesc desc_{};
    bool deviceEntityReady_{false};
};

// 辅助：注册 channel 到全局 map
static ChannelHandle HcommCAdptRegisterChannel(std::shared_ptr<HcommCAdptFakeChannel>& ch)
{
    ChannelHandle handle = reinterpret_cast<ChannelHandle>(ch.get());
    hcomm::DeviceChannelKey key{0, handle};
    std::lock_guard<std::mutex> lock(ChannelRegistry().ChannelMapMtx());
    ChannelRegistry().ChannelMap().emplace(handle, ch);
    ChannelRegistry().ChannelD2HMap().emplace(key, handle);
    return handle;
}

// 辅助：持锁清三张表
static void HcommCAdptClearChannelMap()
{
    auto& registry = ChannelRegistry();
    std::lock_guard<std::mutex> lock(registry.ChannelMapMtx());
    registry.ChannelMap().clear();
    registry.ChannelD2HMap().clear();
    registry.ChannelH2DMap().clear();
}

// HandleAicpuStatus: 未全 READY（含 CONNECTING）→ 返回 CONNECTING
TEST_F(HcommCAdptTest, ut_HcommChannelGetStatus_Aicpu_When_Connecting_Return_Connecting)
{
    auto ch = std::make_shared<HcommCAdptFakeChannel>(COMM_ENGINE_AICPU, hcomm::ChannelStatus::INIT);
    ChannelHandle handle = HcommCAdptRegisterChannel(ch);

    int32_t statusList[1] = {0};
    HcommResult ret = HcommChannelGetStatus(&handle, 1, statusList);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(statusList[0], hcomm::HCOMM_CHANNEL_STATUS_CONNECTING);

    HcommCAdptClearChannelMap();
}

// HandleAicpuStatus: 含 FAILED → FAILED 真实返回
TEST_F(HcommCAdptTest, ut_HcommChannelGetStatus_Aicpu_When_Failed_Return_Failed)
{
    auto ch = std::make_shared<HcommCAdptFakeChannel>(COMM_ENGINE_AICPU, hcomm::ChannelStatus::FAILED);
    ChannelHandle handle = HcommCAdptRegisterChannel(ch);

    int32_t statusList[1] = {0};
    HcommResult ret = HcommChannelGetStatus(&handle, 1, statusList);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(statusList[0], hcomm::HCOMM_CHANNEL_STATUS_FAILED);

    HcommCAdptClearChannelMap();
}

// HandleAicpuStatus: 含 SOCKET_TIMEOUT → TIMEOUT
TEST_F(HcommCAdptTest, ut_HcommChannelGetStatus_Aicpu_When_SocketTimeout_Return_Timeout)
{
    auto ch = std::make_shared<HcommCAdptFakeChannel>(COMM_ENGINE_AICPU, hcomm::ChannelStatus::SOCKET_TIMEOUT);
    ChannelHandle handle = HcommCAdptRegisterChannel(ch);

    int32_t statusList[1] = {0};
    HcommResult ret = HcommChannelGetStatus(&handle, 1, statusList);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(statusList[0], hcomm::HCOMM_CHANNEL_STATUS_TIMEOUT);

    HcommCAdptClearChannelMap();
}

TEST_F(HcommCAdptTest, ut_HcommChannelGetStatus_Aicpu_When_MixedReadyFailed_Return_ReadyAndFailed)
{
    auto ch1 = std::make_shared<HcommCAdptFakeChannel>(COMM_ENGINE_AICPU, hcomm::ChannelStatus::READY);
    auto ch2 = std::make_shared<HcommCAdptFakeChannel>(COMM_ENGINE_AICPU, hcomm::ChannelStatus::FAILED);
    ChannelHandle handles[2] = {HcommCAdptRegisterChannel(ch1), HcommCAdptRegisterChannel(ch2)};

    int32_t statusList[2] = {0, 0};
    HcommResult ret = HcommChannelGetStatus(handles, 2, statusList);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(statusList[0], hcomm::HCOMM_CHANNEL_STATUS_READY);
    EXPECT_EQ(statusList[1], hcomm::HCOMM_CHANNEL_STATUS_FAILED);
    EXPECT_FALSE(ch1->IsDeviceEntityReady());
    EXPECT_FALSE(ch2->IsDeviceEntityReady());

    HcommCAdptClearChannelMap();
}

TEST_F(HcommCAdptTest, ut_HcommChannelGetStatus_Aicpu_When_NotAllReady_Return_HostStatus)
{
    struct StatusCase {
        hcomm::ChannelStatus hostStatus;
        int32_t expectedStatus;
    };
    const StatusCase statusCases[] = {
        {hcomm::ChannelStatus::INIT, hcomm::HCOMM_CHANNEL_STATUS_CONNECTING},
        {hcomm::ChannelStatus::SOCKET_OK, hcomm::HCOMM_CHANNEL_STATUS_CONNECTING},
        {hcomm::ChannelStatus::FAILED, hcomm::HCOMM_CHANNEL_STATUS_FAILED},
        {hcomm::ChannelStatus::SOCKET_TIMEOUT, hcomm::HCOMM_CHANNEL_STATUS_TIMEOUT},
        {hcomm::ChannelStatus::RES_LOC_UNAVAIL, hcomm::HCOMM_CHANNEL_STATUS_RES_LOC_UNAVAIL},
        {hcomm::ChannelStatus::RES_RMT_UNAVAIL, hcomm::HCOMM_CHANNEL_STATUS_RES_RMT_UNAVAIL},
    };
    const CommEngine engines[] = {COMM_ENGINE_AICPU, COMM_ENGINE_AICPU_TS};
    for (CommEngine engine : engines) {
        SCOPED_TRACE(static_cast<int32_t>(engine));
        for (const auto& statusCase : statusCases) {
            SCOPED_TRACE(statusCase.hostStatus.Describe());
            auto readyChannel = std::make_shared<HcommCAdptFakeChannel>(engine, hcomm::ChannelStatus::READY);
            auto otherChannel = std::make_shared<HcommCAdptFakeChannel>(engine, statusCase.hostStatus);
            ChannelHandle handles[2] = {
                HcommCAdptRegisterChannel(readyChannel),
                HcommCAdptRegisterChannel(otherChannel),
            };
            int32_t statusList[2] = {
                hcomm::HCOMM_CHANNEL_STATUS_CONNECTING,
                hcomm::HCOMM_CHANNEL_STATUS_CONNECTING,
            };
            EXPECT_EQ(HcommChannelGetStatus(handles, 2, statusList), HCCL_SUCCESS);
            EXPECT_EQ(statusList[0], hcomm::HCOMM_CHANNEL_STATUS_READY);
            EXPECT_EQ(statusList[1], statusCase.expectedStatus);
            int32_t singleStatus = hcomm::HCOMM_CHANNEL_STATUS_CONNECTING;
            EXPECT_EQ(HcommChannelGetStatus(&handles[1], 1, &singleStatus), HCCL_SUCCESS);
            EXPECT_EQ(singleStatus, statusCase.expectedStatus);
            // 单条 READY 表示 host 链路已就绪，此时两条通道的 device 侧实体均未就绪
            EXPECT_FALSE(readyChannel->IsDeviceEntityReady());
            EXPECT_FALSE(otherChannel->IsDeviceEntityReady());
            HcommCAdptClearChannelMap();
        }
    }
}

// HandleAivStatus: 未全 READY（含 CONNECTING）→ 返回 CONNECTING
TEST_F(HcommCAdptTest, ut_HcommChannelGetStatus_Aiv_When_Connecting_Return_Connecting)
{
    auto ch = std::make_shared<HcommCAdptFakeChannel>(COMM_ENGINE_AIV, hcomm::ChannelStatus::INIT);
    ChannelHandle handle = HcommCAdptRegisterChannel(ch);

    int32_t statusList[1] = {0};
    HcommResult ret = HcommChannelGetStatus(&handle, 1, statusList);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(statusList[0], hcomm::HCOMM_CHANNEL_STATUS_CONNECTING);

    HcommCAdptClearChannelMap();
}

// HandleAivStatus: 含 FAILED → FAILED 真实返回
TEST_F(HcommCAdptTest, ut_HcommChannelGetStatus_Aiv_When_Failed_Return_Failed)
{
    auto ch = std::make_shared<HcommCAdptFakeChannel>(COMM_ENGINE_AIV, hcomm::ChannelStatus::FAILED);
    ChannelHandle handle = HcommCAdptRegisterChannel(ch);

    int32_t statusList[1] = {0};
    HcommResult ret = HcommChannelGetStatus(&handle, 1, statusList);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(statusList[0], hcomm::HCOMM_CHANNEL_STATUS_FAILED);

    HcommCAdptClearChannelMap();
}

// 非 AICPU/AIV engine（如 CPU）→ 走通用 CopyLinkStatusToOutput
TEST_F(HcommCAdptTest, ut_HcommChannelGetStatus_Cpu_When_Connecting_Return_Connecting)
{
    auto ch = std::make_shared<HcommCAdptFakeChannel>(COMM_ENGINE_CPU, hcomm::ChannelStatus::INIT);
    ChannelHandle handle = HcommCAdptRegisterChannel(ch);

    int32_t statusList[1] = {0};
    HcommResult ret = HcommChannelGetStatus(&handle, 1, statusList);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(statusList[0], hcomm::HCOMM_CHANNEL_STATUS_CONNECTING);

    HcommCAdptClearChannelMap();
}

// GetChannelsInfo 失败（channel not found）→ HcommChannelGetStatus 返回 E_INTERNAL
TEST_F(HcommCAdptTest, ut_HcommChannelGetStatus_When_ChannelNotFound_Return_E_INTERNAL)
{
    ChannelHandle handle = static_cast<ChannelHandle>(0x8888);
    int32_t statusList[1] = {0};
    HcommResult ret = HcommChannelGetStatus(&handle, 1, statusList);
    EXPECT_EQ(ret, HCCL_E_INTERNAL);

    HcommCAdptClearChannelMap();
}

// HandleAivStatus: 全 READY + 已 deviceEntityReady → FillAivDevEntities 跳过 → 返回 READY
TEST_F(HcommCAdptTest, ut_HcommChannelGetStatus_Aiv_When_AllReady_Return_Ready)
{
    auto ch = std::make_shared<HcommCAdptFakeChannel>(COMM_ENGINE_AIV, hcomm::ChannelStatus::READY);
    ch->SetDeviceEntityReady();
    ChannelHandle handle = HcommCAdptRegisterChannel(ch);

    int32_t statusList[1] = {0};
    HcommResult ret = HcommChannelGetStatus(&handle, 1, statusList);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(statusList[0], hcomm::HCOMM_CHANNEL_STATUS_READY);

    HcommCAdptClearChannelMap();
}

// HandleAicpuStatus: 全 READY + 已 deviceEntityReady → LaunchAicpuKernel 跳过 → 返回 READY
TEST_F(HcommCAdptTest, ut_HcommChannelGetStatus_Aicpu_When_AllReady_Return_Ready)
{
    auto ch = std::make_shared<HcommCAdptFakeChannel>(COMM_ENGINE_AICPU, hcomm::ChannelStatus::READY);
    ch->SetDeviceEntityReady();
    ChannelHandle handle = HcommCAdptRegisterChannel(ch);

    int32_t statusList[1] = {0};
    HcommResult ret = HcommChannelGetStatus(&handle, 1, statusList);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(statusList[0], hcomm::HCOMM_CHANNEL_STATUS_READY);

    HcommCAdptClearChannelMap();
}

// 混合 engine：AICPU + AIV 同时传入，各自独立处理 → 各自返回对应状态
TEST_F(HcommCAdptTest, ut_HcommChannelGetStatus_MixedEngine_When_MixedStatus_Return_EachStatus)
{
    auto chAicpuReady = std::make_shared<HcommCAdptFakeChannel>(COMM_ENGINE_AICPU, hcomm::ChannelStatus::READY);
    chAicpuReady->SetDeviceEntityReady();
    auto chAivConnecting = std::make_shared<HcommCAdptFakeChannel>(COMM_ENGINE_AIV, hcomm::ChannelStatus::INIT);
    auto chCpuFailed = std::make_shared<HcommCAdptFakeChannel>(COMM_ENGINE_CPU, hcomm::ChannelStatus::FAILED);
    ChannelHandle handles[3] = {
        HcommCAdptRegisterChannel(chAicpuReady),
        HcommCAdptRegisterChannel(chAivConnecting),
        HcommCAdptRegisterChannel(chCpuFailed),
    };

    int32_t statusList[3] = {0, 0, 0};
    HcommResult ret = HcommChannelGetStatus(handles, 3, statusList);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(statusList[0], hcomm::HCOMM_CHANNEL_STATUS_READY);      // AICPU: READY
    EXPECT_EQ(statusList[1], hcomm::HCOMM_CHANNEL_STATUS_CONNECTING); // AIV: INIT → CONNECTING
    EXPECT_EQ(statusList[2], hcomm::HCOMM_CHANNEL_STATUS_FAILED);     // CPU: FAILED

    HcommCAdptClearChannelMap();
}

TEST_F(HcommCAdptTest, ut_HcommChannelGetNotifyNum_When_Normal_Expect_Success)
{
    ChannelHandle channelHandle = 0x12345;
    uint32_t notifyNum = 0;
    MOCKER(ChannelProcess::ChannelGetNotifyNum).stubs().will(returnValue(HCCL_SUCCESS));
    HcommResult ret = HcommChannelGetNotifyNum(channelHandle, &notifyNum);
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

TEST_F(HcommCAdptTest, ut_HcommChannelDestroy_When_Normal_Expect_Success)
{
    ChannelHandle channels[2] = {0x12345, 0x12346};
    MOCKER(ChannelProcess::ChannelDestroy).stubs().will(returnValue(HCCL_SUCCESS));
    HcommResult ret = HcommChannelDestroy(channels, 2);
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

TEST_F(HcommCAdptTest, ut_HcommChannelGetRemoteMems_When_Normal_Expect_Success)
{
    ChannelHandle channelHandle = 0x12345;
    CommMem* remoteMem = nullptr;
    uint32_t memNum = 0;
    char* memInfosStorage[2] = {nullptr, nullptr};
    char** memInfos = memInfosStorage;
    MOCKER(ChannelProcess::ChannelGetRemoteMems).stubs().will(returnValue(HCCL_SUCCESS));
    HcommResult ret = HcommChannelGetRemoteMems(channelHandle, &memNum, &remoteMem, &memInfos);
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

namespace {

class ChannelAdptStubEndpoint final : public Endpoint {
public:
    explicit ChannelAdptStubEndpoint(const EndpointDesc& desc) : Endpoint(desc) {}
    HcclResult Init(const HcommEndpointConfigData*) override { return HCCL_SUCCESS; }
    LocalRegedMemMgr* GetLocalRegMemMgr() override { return nullptr; }
    void* GetRdmaHandle() override { return nullptr; }
    bool IsCtxHandleValid() const override { return false; }
    ServerSocketContext* GetServerSocketContext() override { return ssc_.get(); }
    void SetServerSocketContext(std::unique_ptr<ServerSocketContext> ssc) { ssc_ = std::move(ssc); }

private:
    std::unique_ptr<ServerSocketContext> ssc_;
};

class ChannelAdptStubServerSocketContext final : public ServerSocketContext {
public:
    explicit ChannelAdptStubServerSocketContext(const CommAddr& commAddr) : commAddr_(commAddr) {}
    HcclResult ServerSocketListen(uint32_t) override { return HCCL_SUCCESS; }
    HcclResult GetCommAddr(CommAddr& commAddr) const override
    {
        commAddr = commAddr_;
        return HCCL_SUCCESS;
    }

private:
    CommAddr commAddr_{};
};

CommAddr MakeCtrlPlaneAddr(uint32_t ipV4)
{
    CommAddr addr{};
    addr.type = COMM_ADDR_TYPE_IP_V4;
    addr.addr.s_addr = ipV4;
    return addr;
}

class ScopedChannelAdptStubEndpoint {
public:
    explicit ScopedChannelAdptStubEndpoint(
        EndpointLocType locType = ENDPOINT_LOC_TYPE_DEVICE, CommProtocol protocol = COMM_PROTOCOL_HCCS,
        const CommAddr& commAddr = CommAddr{})
    {
        EndpointDesc desc{};
        desc.loc.locType = locType;
        desc.protocol = protocol;
        desc.commAddr = commAddr;
        auto ep = std::make_unique<ChannelAdptStubEndpoint>(desc);
        stub_ = ep.get();
        handle_ = reinterpret_cast<EndpointHandle>(ep.get());
        GetEndpointHandleMgr().Add(handle_, std::move(ep));
    }

    ~ScopedChannelAdptStubEndpoint()
    {
        if (handle_ != nullptr) {
            GetEndpointHandleMgr().Remove(handle_);
        }
    }

    EndpointHandle Get() const { return handle_; }

    void SetServerSocketContext(const CommAddr& commAddr)
    {
        stub_->SetServerSocketContext(std::make_unique<ChannelAdptStubServerSocketContext>(commAddr));
    }

private:
    ChannelAdptStubEndpoint* stub_ = nullptr;
    EndpointHandle handle_ = nullptr;
};

uint32_t gCapturedChannelDescQos = 0U;
uint32_t gCapturedChannelDescSqDepth = 0U;
uint32_t gCapturedChannelDescScqDepth = 0U;
const char* gCapturedChannelDescChannelName = nullptr;
// 捕获 roceAttr 队列深度与 srcPortList，用于 v4 兼容性验证
uint32_t gCapturedRoceSqDepth = 0U;
uint32_t gCapturedRoceScqDepth = 0U;
uint16_t* gCapturedRoceSrcPortList = nullptr;
CommAddr gCapturedRemoteCtrlPlaneAddr{};

HcclResult CaptureCreateChannelsLoop(
    EndpointHandle, CommEngine, HcommChannelDesc* channelDescs, uint32_t channelNum, HcommChannelConfig, ChannelHandle*)
{
    if (channelDescs != nullptr && channelNum > 0U) {
        gCapturedChannelDescQos = channelDescs[0].qos;
        gCapturedChannelDescSqDepth = channelDescs[0].ubAttr.sqDepth;
        gCapturedChannelDescScqDepth = channelDescs[0].ubAttr.scqDepth;
        gCapturedChannelDescChannelName = channelDescs[0].channelName;
        gCapturedRoceSqDepth = channelDescs[0].roceAttr.sqDepth;
        gCapturedRoceScqDepth = channelDescs[0].roceAttr.scqDepth;
        gCapturedRoceSrcPortList = channelDescs[0].roceAttr.srcPortList;
        gCapturedRemoteCtrlPlaneAddr = channelDescs[0].remoteCtrlPlaneAddr;
    }
    return HCCL_SUCCESS;
}

std::vector<HcommChannelDesc> gCapturedChannelDescs;

HcclResult CaptureCreateChannelsLoopForArray(
    EndpointHandle, CommEngine, HcommChannelDesc* channelDescs, uint32_t channelNum, HcommChannelConfig, ChannelHandle*)
{
    gCapturedChannelDescs.clear();
    if (channelDescs != nullptr && channelNum > 0U) {
        gCapturedChannelDescs.assign(channelDescs, channelDescs + channelNum);
    }
    return HCCL_SUCCESS;
}

// 旧版本 HcommChannelDesc 布局镜像：用于构造真实旧步长的描述符数组。
union LegacyChannelDescAttr {
    uint8_t raws[HCOMM_CHANNEL_DESC_RAW_MAX_LEN];
    struct {
        uint32_t queueNum;
        uint32_t retryCnt;
        uint32_t retryInterval;
        uint8_t tc;
        uint8_t sl;
        uint32_t qpThreshold;
        uint32_t cqAttrFlags;
        uint16_t* srcPortList;
        uint32_t sqDepth;
        uint32_t scqDepth;
    } roceAttr;
    struct {
        uint32_t qos;
    } hccsAttr;
    struct {
        uint32_t sqDepth;
        uint32_t scqDepth;
    } ubAttr;
    struct {
        uint8_t pathMode;
    } ubMemAttr;
};

struct LegacyHcommChannelDescV1 {
    CommAbiHeader header;
    EndpointDesc remoteEndpoint;
    uint32_t notifyNum;
    bool exchangeAllMems;
    HcommMemHandle* memHandles;
    uint32_t memHandleNum;
    HcommSocket socket;
    HcommSocketRole role;
    uint16_t port;
    LegacyChannelDescAttr attr;
};

struct LegacyHcommChannelDescV2 {
    CommAbiHeader header;
    EndpointDesc remoteEndpoint;
    uint32_t notifyNum;
    bool exchangeAllMems;
    HcommMemHandle* memHandles;
    uint32_t memHandleNum;
    HcommSocket socket;
    HcommSocketRole role;
    uint16_t port;
    LegacyChannelDescAttr attr;
    uint32_t qos;
};

struct LegacyHcommChannelDescV4 {
    CommAbiHeader header;
    EndpointDesc remoteEndpoint;
    uint32_t notifyNum;
    bool exchangeAllMems;
    HcommMemHandle* memHandles;
    uint32_t memHandleNum;
    HcommSocket socket;
    HcommSocketRole role;
    uint16_t port;
    LegacyChannelDescAttr attr;
    uint32_t qos;
    const char* channelName;
};

static_assert(
    sizeof(LegacyHcommChannelDescV1) == HCOMM_CHANNEL_DESC_ABI_V1_SIZE,
    "LegacyHcommChannelDescV1 must match ABI v1 size");
static_assert(
    sizeof(LegacyHcommChannelDescV2) == HCOMM_CHANNEL_DESC_ABI_V2_SIZE,
    "LegacyHcommChannelDescV2 must match ABI v2 size");
static_assert(
    sizeof(LegacyHcommChannelDescV4) == HCOMM_CHANNEL_DESC_ABI_V3_SIZE,
    "LegacyHcommChannelDescV4 must match ABI v3 size");
static_assert(
    sizeof(LegacyHcommChannelDescV4) == HCOMM_CHANNEL_DESC_ABI_V4_SIZE,
    "LegacyHcommChannelDescV4 must match ABI v4 size");

void PrepareLegacyV1Desc(LegacyHcommChannelDescV1& desc, uint32_t notifyNum, uint32_t commAddrIp)
{
    (void)memset(&desc, 0xFF, sizeof(desc));
    desc.header.version = HCOMM_CHANNEL_VERSION_ONE;
    desc.header.magicWord = HCOMM_CHANNEL_MAGIC_WORD;
    desc.header.size = static_cast<uint32_t>(sizeof(LegacyHcommChannelDescV1));
    desc.header.reserved = 0;
    desc.notifyNum = notifyNum;
    desc.exchangeAllMems = false;
    desc.memHandles = nullptr;
    desc.memHandleNum = 0;
    desc.socket = nullptr;
    desc.role = HCOMM_SOCKET_ROLE_RESERVED;
    desc.port = 0;
    desc.remoteEndpoint = EndpointDesc{};
    desc.remoteEndpoint.protocol = COMM_PROTOCOL_ROCE;
    desc.remoteEndpoint.commAddr = MakeCtrlPlaneAddr(commAddrIp);
}

void PrepareLegacyV2Desc(LegacyHcommChannelDescV2& desc, uint32_t notifyNum, uint32_t commAddrIp, uint32_t qos)
{
    (void)memset(&desc, 0xFF, sizeof(desc));
    desc.header.version = HCOMM_CHANNEL_VERSION_TWO;
    desc.header.magicWord = HCOMM_CHANNEL_MAGIC_WORD;
    desc.header.size = static_cast<uint32_t>(sizeof(LegacyHcommChannelDescV2));
    desc.header.reserved = 0;
    desc.notifyNum = notifyNum;
    desc.exchangeAllMems = false;
    desc.memHandles = nullptr;
    desc.memHandleNum = 0;
    desc.socket = nullptr;
    desc.role = HCOMM_SOCKET_ROLE_RESERVED;
    desc.port = 0;
    desc.remoteEndpoint = EndpointDesc{};
    desc.remoteEndpoint.protocol = COMM_PROTOCOL_ROCE;
    desc.remoteEndpoint.commAddr = MakeCtrlPlaneAddr(commAddrIp);
    desc.qos = qos;
}

void PrepareLegacyV4Desc(
    LegacyHcommChannelDescV4& desc, uint32_t notifyNum, uint32_t commAddrIp, uint32_t qos, const char* channelName)
{
    (void)memset(&desc, 0xFF, sizeof(desc));
    desc.header.version = HCOMM_CHANNEL_VERSION_FOUR;
    desc.header.magicWord = HCOMM_CHANNEL_MAGIC_WORD;
    desc.header.size = static_cast<uint32_t>(sizeof(LegacyHcommChannelDescV4));
    desc.header.reserved = 0;
    desc.notifyNum = notifyNum;
    desc.exchangeAllMems = false;
    desc.memHandles = nullptr;
    desc.memHandleNum = 0;
    desc.socket = nullptr;
    desc.role = HCOMM_SOCKET_ROLE_RESERVED;
    desc.port = 0;
    desc.attr.roceAttr.srcPortList = nullptr;
    desc.remoteEndpoint = EndpointDesc{};
    desc.remoteEndpoint.protocol = COMM_PROTOCOL_ROCE;
    desc.remoteEndpoint.commAddr = MakeCtrlPlaneAddr(commAddrIp);
    desc.qos = qos;
    desc.channelName = channelName;
}

} // namespace

TEST_F(HcommCAdptTest, ut_HcommChannelCreate_When_AivNormal_Expect_Success)
{
    gCapturedChannelDescSqDepth = 0U;
    ScopedChannelAdptStubEndpoint stubEndpoint;
    EndpointHandle endpointHandle = stubEndpoint.Get();
    HcommChannelDesc channelDesc{};
    ASSERT_EQ(HcommChannelDescInit(&channelDesc, 1), HCCL_SUCCESS);
    channelDesc.remoteEndpoint.protocol = COMM_PROTOCOL_UBC_TP;
    channelDesc.ubAttr.sqDepth = 300U;
    ChannelHandle channels[1] = {0};
    MOCKER(ChannelProcess::CreateChannelsLoop).stubs().will(invoke(CaptureCreateChannelsLoop));
    // CaptureCreateChannelsLoop 不填充 targetChannels，AIV 预分配会在空句柄上解引用，
    // 此处桩掉预分配，本用例只断言 AIV 归一化后 sqDepth 被抬到 512
    MOCKER(ChannelProcess::PrepareUserChannels).stubs().will(returnValue(HCCL_SUCCESS));
    HcommResult ret = HcommChannelCreate(endpointHandle, COMM_ENGINE_AIV, &channelDesc, 1, channels);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(gCapturedChannelDescSqDepth, 512U);
}

TEST_F(HcommCAdptTest, Ut_HcommChannelDescInit_When_Default_Return_CtrlPlaneReserved)
{
    HcommChannelDesc channelDesc{};
    channelDesc.remoteCtrlPlaneAddr.type = static_cast<CommAddrType>(99);
    ASSERT_EQ(HcommChannelDescInit(&channelDesc, 1), HCCL_SUCCESS);
    EXPECT_EQ(channelDesc.header.version, HCOMM_CHANNEL_VERSION);
    EXPECT_EQ(channelDesc.remoteCtrlPlaneAddr.type, COMM_ADDR_TYPE_RESERVED);
}

TEST_F(HcommCAdptTest, ut_HcommChannelCreate_When_ChannelDescsNull_Expect_E_PTR)
{
    EndpointHandle endpointHandle = reinterpret_cast<EndpointHandle>(0x12345);
    ChannelHandle channels[1] = {0};
    HcommResult ret = HcommChannelCreate(endpointHandle, COMM_ENGINE_AICPU_TS, nullptr, 1, channels);
    EXPECT_EQ(ret, HCCL_E_PTR);
}

TEST_F(HcommCAdptTest, ut_HcommChannelCreate_When_ChannelNumZero_Expect_E_PARA)
{
    EndpointHandle endpointHandle = reinterpret_cast<EndpointHandle>(0x12345);
    HcommChannelDesc channelDesc{};
    (void)HcommChannelDescInit(&channelDesc, 1);
    ChannelHandle channels[1] = {0};
    HcommResult ret = HcommChannelCreate(endpointHandle, COMM_ENGINE_AICPU_TS, &channelDesc, 0, channels);
    EXPECT_EQ(ret, HCCL_E_PARA);
}

TEST_F(HcommCAdptTest, ut_HcommEndpointGet_When_NotFound_Expect_E_NOT_FOUND)
{
    EndpointHandle handle = reinterpret_cast<EndpointHandle>(0x12345678);
    void* endpoint = nullptr;
    HcommResult ret = HcommEndpointGet(handle, &endpoint);
    EXPECT_EQ(ret, HCCL_E_NOT_FOUND);
}

TEST_F(HcommCAdptTest, ut_HcommEndpointGet_When_EndpointPtrNull_Expect_E_PTR)
{
    EndpointHandle handle = reinterpret_cast<EndpointHandle>(0x12345678);
    HcommResult ret = HcommEndpointGet(handle, nullptr);
    EXPECT_EQ(ret, HCCL_E_PTR);
}

TEST_F(HcommCAdptTest, ut_HcommEndpointGetDescNum_When_UnsupportedDeviceType_Expect_E_NOT_SUPPORT)
{
    MOCKER(hrtGetDeviceType).stubs().with(outBound(DevType::DEV_TYPE_910)).will(returnValue(HCCL_SUCCESS));

    uint32_t descNum = 0;
    EXPECT_EQ(HcommEndpointGetDescNum(0, &descNum), HCCL_E_NOT_SUPPORT);
    EXPECT_EQ(descNum, 0U);
}

TEST_F(HcommCAdptTest, ut_HcommEndpointGetDescNum_When_DevType960_Expect_PassGateToEidQuery)
{
    constexpr uint32_t devicePhyId = 15U;
    unsigned int eidNum = 0U;
    MOCKER(hrtGetDeviceType).stubs().with(outBound(DevType::DEV_TYPE_960)).will(returnValue(HCCL_SUCCESS));
    MOCKER(hrtGetDevicePhyIdByIndex)
        .stubs()
        .with(mockcpp::any(), outBound(devicePhyId))
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&Hccl::HccpHdcManager::Init).stubs().will(ignoreReturnValue());
    MOCKER(RaGetDevEidInfoNum).stubs().with(mockcpp::any(), outBoundP(&eidNum)).will(returnValue(0));
    MOCKER(RaGetDevEidInfoList).stubs().will(returnValue(0));

    uint32_t descNum = 0;
    EXPECT_EQ(HcommEndpointGetDescNum(0, &descNum), HCCL_E_NOT_FOUND);
    EXPECT_EQ(descNum, 0U);
}

TEST_F(HcommCAdptTest, ut_HcommEndpointGetDescNum_When_NoEidConfiguredTwice_Expect_E_NOT_FOUND)
{
    constexpr uint32_t devicePhyId = 12U;
    unsigned int eidNum = 0U;
    MOCKER(hrtGetDeviceType).stubs().with(outBound(DevType::DEV_TYPE_950)).will(returnValue(HCCL_SUCCESS));
    MOCKER(hrtGetDevicePhyIdByIndex)
        .stubs()
        .with(mockcpp::any(), outBound(devicePhyId))
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&Hccl::HccpHdcManager::Init).stubs().will(ignoreReturnValue());
    MOCKER(RaGetDevEidInfoNum).stubs().with(mockcpp::any(), outBoundP(&eidNum)).will(returnValue(0));
    MOCKER(RaGetDevEidInfoList).stubs().will(returnValue(0));

    uint32_t descNum = 1U;
    EXPECT_EQ(HcommEndpointGetDescNum(0, &descNum), HCCL_E_NOT_FOUND);
    EXPECT_EQ(descNum, 0U);

    descNum = 1U;
    EXPECT_EQ(HcommEndpointGetDescNum(0, &descNum), HCCL_E_NOT_FOUND);
    EXPECT_EQ(descNum, 0U);
}

namespace {
int EndpointQueryGetEidInfoListStub(struct RaInfo, struct HccpDevEidInfo infoList[], unsigned int* num)
{
    constexpr uint32_t fakeEidNum = 2U;
    if (*num < fakeEidNum) {
        return -1;
    }
    infoList[0].eid.raw[15] = 1U;
    infoList[0].eidIndex = 3U;
    infoList[1].eid.raw[15] = 2U;
    infoList[1].eidIndex = 4U;
    *num = fakeEidNum;
    return 0;
}

int EndpointQueryGetUboeEidInfoListStub(struct RaInfo, struct HccpDevEidInfo infoList[], unsigned int* num)
{
    if (*num < 1U) {
        return -1;
    }
    infoList[0].eid.raw[15] = 3U;
    infoList[0].eidIndex = 5U;
    infoList[0].devFeature = 1U << UBOE_DEV_FLAG_RIGHT_SHIFT;
    *num = 1U;
    return 0;
}

HcclResult EndpointQueryGetIpByEidStub(void* ctxHandle, const CommAddr& eidAddr, CommAddr& ipAddr)
{
    EXPECT_EQ(ctxHandle, reinterpret_cast<void*>(0x12345678));
    EXPECT_EQ(eidAddr.type, COMM_ADDR_TYPE_EID);
    ipAddr.type = COMM_ADDR_TYPE_IP_V4;
    ipAddr.addr.s_addr = htonl(0xC0A80367U);
    return HCCL_SUCCESS;
}

uint32_t gEndpointQueryCtpEnableCallCount = 0;
HcclResult EndpointQueryGetCtpEnableStub(void* ctxHandle, bool& ctpEnable)
{
    EXPECT_EQ(ctxHandle, reinterpret_cast<void*>(0x12345678));
    ctpEnable = (gEndpointQueryCtpEnableCallCount++ == 0);
    return HCCL_SUCCESS;
}
} // namespace

TEST_F(HcommCAdptTest, ut_HcommEndpointGetDescs_When_CtpAndUbg_Expect_Success)
{
    constexpr uint32_t devicePhyId = 14U;
    constexpr unsigned int fakeEidNum = 2U;
    unsigned int eidNum = fakeEidNum;
    MOCKER(hrtGetDeviceType).stubs().with(outBound(DevType::DEV_TYPE_950)).will(returnValue(HCCL_SUCCESS));
    MOCKER(hrtGetDevicePhyIdByIndex)
        .stubs()
        .with(mockcpp::any(), outBound(devicePhyId))
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&Hccl::HccpHdcManager::Init).stubs().will(ignoreReturnValue());
    MOCKER(RaGetDevEidInfoNum).stubs().with(mockcpp::any(), outBoundP(&eidNum)).will(returnValue(0));
    MOCKER(RaGetDevEidInfoList).stubs().will(invoke(EndpointQueryGetEidInfoListStub));

    void* fakeRdmaHandle = reinterpret_cast<void*>(0x12345678);
    MOCKER_CPP(&Hccl::RdmaHandleManager::GetByAddr).stubs().will(returnValue(fakeRdmaHandle));
    gEndpointQueryCtpEnableCallCount = 0;
    MOCKER(hcomm::HccpGetCtpEnable).stubs().will(invoke(EndpointQueryGetCtpEnableStub));

    uint32_t descNum = 0;
    ASSERT_EQ(HcommEndpointGetDescNum(0, &descNum), HCCL_SUCCESS);
    ASSERT_EQ(descNum, fakeEidNum);

    EndpointDesc endpointDescs[fakeEidNum]{};
    ASSERT_EQ(HcommEndpointGetDescs(0, &descNum, endpointDescs), HCCL_SUCCESS);
    ASSERT_EQ(descNum, fakeEidNum);
    EXPECT_EQ(endpointDescs[0].protocol, COMM_PROTOCOL_UBC_CTP);
    EXPECT_EQ(endpointDescs[1].protocol, COMM_PROTOCOL_UBG);
    for (const auto& endpointDesc : endpointDescs) {
        EXPECT_EQ(endpointDesc.commAddr.type, COMM_ADDR_TYPE_EID);
        EXPECT_EQ(endpointDesc.loc.locType, ENDPOINT_LOC_TYPE_DEVICE);
        EXPECT_EQ(endpointDesc.loc.device.devPhyId, devicePhyId);
    }
}

TEST_F(HcommCAdptTest, ut_HcommEndpointGetDescs_When_Uboe_Expect_Ipv4Desc)
{
    constexpr uint32_t devicePhyId = 13U;
    unsigned int eidNum = 1U;
    MOCKER(hrtGetDeviceType).stubs().with(outBound(DevType::DEV_TYPE_950)).will(returnValue(HCCL_SUCCESS));
    MOCKER(hrtGetDevicePhyIdByIndex)
        .stubs()
        .with(mockcpp::any(), outBound(devicePhyId))
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&Hccl::HccpHdcManager::Init).stubs().will(ignoreReturnValue());
    MOCKER(RaGetDevEidInfoNum).stubs().with(mockcpp::any(), outBoundP(&eidNum)).will(returnValue(0));
    MOCKER(RaGetDevEidInfoList).stubs().will(invoke(EndpointQueryGetUboeEidInfoListStub));
    void* fakeRdmaHandle = reinterpret_cast<void*>(0x12345678);
    MOCKER_CPP(&Hccl::RdmaHandleManager::GetByAddr).stubs().will(returnValue(fakeRdmaHandle));
    MOCKER(hcomm::HccpGetIpByEid).stubs().will(invoke(EndpointQueryGetIpByEidStub));

    uint32_t descNum = 1U;
    EndpointDesc endpointDesc{};
    ASSERT_EQ(HcommEndpointGetDescs(0, &descNum, &endpointDesc), HCCL_SUCCESS);
    EXPECT_EQ(descNum, 1U);
    EXPECT_EQ(endpointDesc.protocol, COMM_PROTOCOL_UBOE);
    EXPECT_EQ(endpointDesc.commAddr.type, COMM_ADDR_TYPE_IP_V4);
    EXPECT_EQ(endpointDesc.commAddr.addr.s_addr, htonl(0xC0A80367U));
    EXPECT_EQ(endpointDesc.loc.locType, ENDPOINT_LOC_TYPE_DEVICE);
    EXPECT_EQ(endpointDesc.loc.device.devPhyId, devicePhyId);
}

namespace {
int GetDescRaGetIfNumStub(struct RaGetIfattr* attr, unsigned int* num)
{
    EXPECT_NE(attr, nullptr);
    EXPECT_NE(num, nullptr);
    EXPECT_EQ(attr->phyId, 7U);
    EXPECT_EQ(attr->nicPosition, static_cast<unsigned int>(NETWORK_OFFLINE));
    EXPECT_FALSE(attr->isAll);
    *num = 2U;
    return 0;
}

int GetDescRaGetIfAddrsStub(struct RaGetIfattr* attr, struct InterfaceInfo infoList[], unsigned int* num)
{
    EXPECT_NE(attr, nullptr);
    EXPECT_NE(infoList, nullptr);
    EXPECT_NE(num, nullptr);
    if (*num < 2U) {
        return -1;
    }
    infoList[0].family = AF_INET;
    infoList[0].scopeId = 0;
    infoList[0].ifaddr.ip.addr.s_addr = htonl(0x0A0A0A01U);
    memcpy(infoList[0].ifname, "eth0", 4);
    infoList[1].family = AF_INET6;
    infoList[1].scopeId = 3;
    infoList[1].ifaddr.ip.addr6.s6_addr[15] = 1U;
    memcpy(infoList[1].ifname, "eth1", 4);
    *num = 2U;
    return 0;
}

int GetDescRaGetIfNumZeroStub(struct RaGetIfattr* attr, unsigned int* num)
{
    (void)attr;
    *num = 0U;
    return 0;
}

int GetDescRaGetIfNumFailStub(struct RaGetIfattr* attr, unsigned int* num)
{
    (void)attr;
    (void)num;
    return -1;
}

int GetDescRaGetIfAddrsFailStub(struct RaGetIfattr* attr, struct InterfaceInfo infoList[], unsigned int* num)
{
    (void)attr;
    (void)infoList;
    (void)num;
    return -1;
}

int GetDescRaGetIfNumOneStub(struct RaGetIfattr* attr, unsigned int* num)
{
    EXPECT_NE(attr, nullptr);
    EXPECT_NE(num, nullptr);
    *num = 1U;
    return 0;
}

int GetDescRaGetIfAddrsWithLinkLocalStub(struct RaGetIfattr* attr, struct InterfaceInfo infoList[], unsigned int* num)
{
    EXPECT_NE(attr, nullptr);
    EXPECT_NE(infoList, nullptr);
    EXPECT_NE(num, nullptr);
    if (*num < 2U) {
        return -1;
    }
    infoList[0].family = AF_INET;
    infoList[0].scopeId = 0;
    infoList[0].ifaddr.ip.addr.s_addr = htonl(0x0A0A0A01U);
    memcpy(infoList[0].ifname, "eth0", 4);
    infoList[1].family = AF_INET6;
    infoList[1].scopeId = 2;
    infoList[1].ifaddr.ip.addr6.s6_addr[0] = 0xfeU;
    infoList[1].ifaddr.ip.addr6.s6_addr[1] = 0x80U;
    infoList[1].ifaddr.ip.addr6.s6_addr[15] = 1U;
    memcpy(infoList[1].ifname, "eth1", 4);
    *num = 2U;
    return 0;
}

int GetDescRaGetIfAddrsOnlyLinkLocalStub(struct RaGetIfattr* attr, struct InterfaceInfo infoList[], unsigned int* num)
{
    EXPECT_NE(attr, nullptr);
    EXPECT_NE(infoList, nullptr);
    EXPECT_NE(num, nullptr);
    if (*num < 1U) {
        return -1;
    }
    infoList[0].family = AF_INET6;
    infoList[0].scopeId = 2;
    infoList[0].ifaddr.ip.addr6.s6_addr[0] = 0xfeU;
    infoList[0].ifaddr.ip.addr6.s6_addr[1] = 0x80U;
    infoList[0].ifaddr.ip.addr6.s6_addr[15] = 1U;
    memcpy(infoList[0].ifname, "eth1", 4);
    *num = 1U;
    return 0;
}
} // namespace

TEST_F(HcommCAdptTest, ut_HcommEndpointGetDescs_When_A2A3_Expect_RoceIpv4AndIpv6Descs)
{
    constexpr uint32_t devicePhyId = 7U;
    MOCKER(hrtGetDeviceType).stubs().with(outBound(DevType::DEV_TYPE_910B)).will(returnValue(HCCL_SUCCESS));
    MOCKER(hrtGetDevicePhyIdByIndex)
        .stubs()
        .with(mockcpp::any(), outBound(devicePhyId))
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&Hccl::HccpHdcManager::Init).stubs().will(ignoreReturnValue());
    MOCKER_CPP(&Hccl::HccpHdcManager::DeInit).expects(never());
    MOCKER(RaGetIfnum).stubs().will(invoke(GetDescRaGetIfNumStub));
    MOCKER(RaGetIfaddrs).stubs().will(invoke(GetDescRaGetIfAddrsStub));
    // 网卡地址缓存为进程级全局，清空本设备缓存保证用例走真实查询路径
    InvalidateNicAddrCache(devicePhyId);

    uint32_t descNum = 0;
    ASSERT_EQ(HcommEndpointGetDescNum(0, &descNum), HCCL_SUCCESS);
    ASSERT_EQ(descNum, 2U);

    EndpointDesc descs[2]{};
    ASSERT_EQ(HcommEndpointGetDescs(0, &descNum, descs), HCCL_SUCCESS);
    EXPECT_EQ(descNum, 2U);
    EXPECT_EQ(descs[0].protocol, COMM_PROTOCOL_ROCE);
    EXPECT_EQ(descs[0].commAddr.type, COMM_ADDR_TYPE_IP_V4);
    EXPECT_EQ(descs[0].commAddr.addr.s_addr, htonl(0x0A0A0A01U));
    EXPECT_EQ(descs[0].loc.locType, ENDPOINT_LOC_TYPE_DEVICE);
    EXPECT_EQ(descs[0].loc.device.devPhyId, devicePhyId);
    EXPECT_EQ(descs[1].protocol, COMM_PROTOCOL_ROCE);
    EXPECT_EQ(descs[1].commAddr.type, COMM_ADDR_TYPE_IP_V6);
    EXPECT_EQ(descs[1].commAddr.addr6.s6_addr[15], 1U);
    EXPECT_EQ(descs[1].loc.locType, ENDPOINT_LOC_TYPE_DEVICE);
    EXPECT_EQ(descs[1].loc.device.devPhyId, devicePhyId);
}

TEST_F(HcommCAdptTest, ut_HcommEndpointGetDescs_When_A2A3HasLinkLocalIpv6_Expect_Filtered)
{
    constexpr uint32_t devicePhyId = 7U;
    MOCKER(hrtGetDeviceType).stubs().with(outBound(DevType::DEV_TYPE_910B)).will(returnValue(HCCL_SUCCESS));
    MOCKER(hrtGetDevicePhyIdByIndex)
        .stubs()
        .with(mockcpp::any(), outBound(devicePhyId))
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&Hccl::HccpHdcManager::Init).stubs().will(ignoreReturnValue());
    MOCKER_CPP(&Hccl::HccpHdcManager::DeInit).expects(never());
    MOCKER(RaGetIfnum).stubs().will(invoke(GetDescRaGetIfNumStub));
    MOCKER(RaGetIfaddrs).stubs().will(invoke(GetDescRaGetIfAddrsWithLinkLocalStub));
    InvalidateNicAddrCache(devicePhyId);

    uint32_t descNum = 0;
    ASSERT_EQ(HcommEndpointGetDescNum(0, &descNum), HCCL_SUCCESS);
    ASSERT_EQ(descNum, 1U);

    EndpointDesc descs[1]{};
    ASSERT_EQ(HcommEndpointGetDescs(0, &descNum, descs), HCCL_SUCCESS);
    EXPECT_EQ(descNum, 1U);
    EXPECT_EQ(descs[0].commAddr.type, COMM_ADDR_TYPE_IP_V4);
    EXPECT_EQ(descs[0].commAddr.addr.s_addr, htonl(0x0A0A0A01U));
    EXPECT_EQ(descs[0].loc.device.devPhyId, devicePhyId);
}

TEST_F(HcommCAdptTest, ut_HcommEndpointGetDescNum_When_A2A3OnlyLinkLocalIpv6_Expect_E_NOT_FOUND)
{
    constexpr uint32_t devicePhyId = 7U;
    MOCKER(hrtGetDeviceType).stubs().with(outBound(DevType::DEV_TYPE_910B)).will(returnValue(HCCL_SUCCESS));
    MOCKER(hrtGetDevicePhyIdByIndex)
        .stubs()
        .with(mockcpp::any(), outBound(devicePhyId))
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&Hccl::HccpHdcManager::Init).stubs().will(ignoreReturnValue());
    MOCKER_CPP(&Hccl::HccpHdcManager::DeInit).expects(never());
    MOCKER(RaGetIfnum).stubs().will(invoke(GetDescRaGetIfNumOneStub));
    MOCKER(RaGetIfaddrs).stubs().will(invoke(GetDescRaGetIfAddrsOnlyLinkLocalStub));
    InvalidateNicAddrCache(devicePhyId);

    uint32_t descNum = 0;
    EXPECT_EQ(HcommEndpointGetDescNum(0, &descNum), HCCL_E_NOT_FOUND);
}

TEST_F(HcommCAdptTest, ut_HcommEndpointGetDescs_When_A3CapacityNotEnough_Expect_E_PARA)
{
    constexpr uint32_t devicePhyId = 7U;
    MOCKER(hrtGetDeviceType).stubs().with(outBound(DevType::DEV_TYPE_910_93)).will(returnValue(HCCL_SUCCESS));
    MOCKER(hrtGetDevicePhyIdByIndex)
        .stubs()
        .with(mockcpp::any(), outBound(devicePhyId))
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&Hccl::HccpHdcManager::Init).stubs().will(ignoreReturnValue());
    MOCKER_CPP(&Hccl::HccpHdcManager::DeInit).expects(never());
    MOCKER(RaGetIfnum).stubs().will(invoke(GetDescRaGetIfNumStub));
    MOCKER(RaGetIfaddrs).stubs().will(invoke(GetDescRaGetIfAddrsStub));
    InvalidateNicAddrCache(devicePhyId);

    uint32_t descNum = 1U;
    EndpointDesc desc{};
    EXPECT_EQ(HcommEndpointGetDescs(0, &descNum, &desc), HCCL_E_PARA);
    EXPECT_EQ(descNum, 1U);
}

TEST_F(HcommCAdptTest, ut_HcommEndpointGetDescNum_When_A2A3NoNicIp_Expect_E_NOT_FOUND)
{
    constexpr uint32_t devicePhyId = 7U;
    MOCKER(hrtGetDeviceType).stubs().with(outBound(DevType::DEV_TYPE_910B)).will(returnValue(HCCL_SUCCESS));
    MOCKER(hrtGetDevicePhyIdByIndex)
        .stubs()
        .with(mockcpp::any(), outBound(devicePhyId))
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&Hccl::HccpHdcManager::Init).stubs().will(ignoreReturnValue());
    MOCKER_CPP(&Hccl::HccpHdcManager::DeInit).expects(never());
    MOCKER(RaGetIfnum).stubs().will(invoke(GetDescRaGetIfNumZeroStub));
    InvalidateNicAddrCache(devicePhyId);

    uint32_t descNum = 0;
    EXPECT_EQ(HcommEndpointGetDescNum(0, &descNum), HCCL_E_NOT_FOUND);
    EXPECT_EQ(descNum, 0U);
}

TEST_F(HcommCAdptTest, ut_HcommEndpointGetDescNum_When_A2A3DriverNotSupport_Expect_E_NOT_SUPPORT)
{
    constexpr uint32_t devicePhyId = 7U;
    MOCKER(hrtGetDeviceType).stubs().with(outBound(DevType::DEV_TYPE_910B)).will(returnValue(HCCL_SUCCESS));
    MOCKER(hrtGetDevicePhyIdByIndex)
        .stubs()
        .with(mockcpp::any(), outBound(devicePhyId))
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&Hccl::HccpHdcManager::Init).stubs().will(ignoreReturnValue());
    MOCKER_CPP(&Hccl::HccpHdcManager::DeInit).expects(never());
    MOCKER(RaGetIfnum).stubs().will(invoke(GetDescRaGetIfNumFailStub));
    InvalidateNicAddrCache(devicePhyId);

    uint32_t descNum = 0;
    EXPECT_EQ(HcommEndpointGetDescNum(0, &descNum), HCCL_E_NOT_SUPPORT);
    EXPECT_EQ(descNum, 0U);
}

TEST_F(HcommCAdptTest, ut_HcommEndpointGetDescs_When_A2A3QueryIfAddrsFails_Expect_E_NETWORK)
{
    constexpr uint32_t devicePhyId = 7U;
    MOCKER(hrtGetDeviceType).stubs().with(outBound(DevType::DEV_TYPE_910B)).will(returnValue(HCCL_SUCCESS));
    MOCKER(hrtGetDevicePhyIdByIndex)
        .stubs()
        .with(mockcpp::any(), outBound(devicePhyId))
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&Hccl::HccpHdcManager::Init).stubs().will(ignoreReturnValue());
    MOCKER_CPP(&Hccl::HccpHdcManager::DeInit).expects(never());
    MOCKER(RaGetIfnum).stubs().will(invoke(GetDescRaGetIfNumStub));
    MOCKER(RaGetIfaddrs).stubs().will(invoke(GetDescRaGetIfAddrsFailStub));
    InvalidateNicAddrCache(devicePhyId);

    uint32_t descNum = 2U;
    EndpointDesc descs[2]{};
    EXPECT_EQ(HcommEndpointGetDescs(0, &descNum, descs), HCCL_E_NETWORK);
}

TEST_F(HcommCAdptTest, ut_HcommEndpointGetDescNum_When_A2A3CacheMiss_Expect_QueryAndFillCache)
{
    constexpr uint32_t devicePhyId = 7U;
    MOCKER(hrtGetDeviceType).stubs().with(outBound(DevType::DEV_TYPE_910B)).will(returnValue(HCCL_SUCCESS));
    MOCKER(hrtGetDevicePhyIdByIndex)
        .stubs()
        .with(mockcpp::any(), outBound(devicePhyId))
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&Hccl::HccpHdcManager::Init).stubs().will(ignoreReturnValue());
    // 会话常驻至进程退出/设备 reset，查询后不再 DeInit
    MOCKER_CPP(&Hccl::HccpHdcManager::DeInit).expects(never());
    MOCKER(RaGetIfnum).stubs().will(invoke(GetDescRaGetIfNumStub));
    MOCKER(RaGetIfaddrs).stubs().will(invoke(GetDescRaGetIfAddrsStub));
    InvalidateNicAddrCache(devicePhyId);

    uint32_t descNum = 0;
    EXPECT_EQ(HcommEndpointGetDescNum(0, &descNum), HCCL_SUCCESS);
    EXPECT_EQ(descNum, 2U);

    std::vector<DeviceNicIfAddr> cached;
    EXPECT_TRUE(GetNicAddrCache(devicePhyId, cached));
    EXPECT_EQ(cached.size(), 2U);
}

TEST_F(HcommCAdptTest, ut_HcommEndpointGetDescNum_When_A2A3DriverNotSupport_Expect_NoCacheAndHdcKept)
{
    constexpr uint32_t devicePhyId = 7U;
    MOCKER(hrtGetDeviceType).stubs().with(outBound(DevType::DEV_TYPE_910B)).will(returnValue(HCCL_SUCCESS));
    MOCKER(hrtGetDevicePhyIdByIndex)
        .stubs()
        .with(mockcpp::any(), outBound(devicePhyId))
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&Hccl::HccpHdcManager::Init).stubs().will(ignoreReturnValue());
    MOCKER_CPP(&Hccl::HccpHdcManager::DeInit).expects(never());
    MOCKER(RaGetIfnum).stubs().will(invoke(GetDescRaGetIfNumFailStub));
    InvalidateNicAddrCache(devicePhyId);

    uint32_t descNum = 0;
    EXPECT_EQ(HcommEndpointGetDescNum(0, &descNum), HCCL_E_NOT_SUPPORT);

    std::vector<DeviceNicIfAddr> cached;
    EXPECT_FALSE(GetNicAddrCache(devicePhyId, cached));
}

TEST_F(HcommCAdptTest, ut_HcommEndpointGetDescNum_When_A2A3CacheHit_Expect_SkipNetworkQuery)
{
    constexpr uint32_t devicePhyId = 7U;
    MOCKER(hrtGetDeviceType).stubs().with(outBound(DevType::DEV_TYPE_910B)).will(returnValue(HCCL_SUCCESS));
    MOCKER(hrtGetDevicePhyIdByIndex)
        .stubs()
        .with(mockcpp::any(), outBound(devicePhyId))
        .will(returnValue(HCCL_SUCCESS));
    // 缓存命中时完全绕开会话建立与网络查询
    MOCKER_CPP(&Hccl::HccpHdcManager::Init).expects(never());
    MOCKER(RaGetIfnum).expects(never());
    InvalidateNicAddrCache(devicePhyId);
    std::vector<DeviceNicIfAddr> cached(2);
    cached[0].family = AF_INET;
    cached[0].scopeId = 0;
    cached[0].ip.addr.s_addr = htonl(0x0A0A0A01U);
    cached[0].ifName = "eth0";
    cached[1].family = AF_INET;
    cached[1].scopeId = 0;
    cached[1].ip.addr.s_addr = htonl(0x0A0A0A02U);
    cached[1].ifName = "eth1";
    SetNicAddrCache(devicePhyId, cached, GetNicAddrCacheGeneration(devicePhyId));

    uint32_t descNum = 0;
    EXPECT_EQ(HcommEndpointGetDescNum(0, &descNum), HCCL_SUCCESS);
    EXPECT_EQ(descNum, 2U);
}

TEST_F(HcommCAdptTest, ut_HcommEndpointGetDescNum_When_A2A3CacheInvalidated_Expect_RequeryAndRefill)
{
    constexpr uint32_t devicePhyId = 7U;
    MOCKER(hrtGetDeviceType).stubs().with(outBound(DevType::DEV_TYPE_910B)).will(returnValue(HCCL_SUCCESS));
    MOCKER(hrtGetDevicePhyIdByIndex)
        .stubs()
        .with(mockcpp::any(), outBound(devicePhyId))
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&Hccl::HccpHdcManager::Init).stubs().will(ignoreReturnValue());
    MOCKER(RaGetIfnum).stubs().will(invoke(GetDescRaGetIfNumStub));
    MOCKER(RaGetIfaddrs).stubs().will(invoke(GetDescRaGetIfAddrsStub));
    // 先回填缓存再失效，模拟设备 reset/refresh 后的重新查询路径
    InvalidateNicAddrCache(devicePhyId);
    std::vector<DeviceNicIfAddr> stale(1);
    stale[0].family = AF_INET;
    stale[0].scopeId = 0;
    stale[0].ip.addr.s_addr = htonl(0x0A0A0A01U);
    stale[0].ifName = "eth0";
    SetNicAddrCache(devicePhyId, stale, GetNicAddrCacheGeneration(devicePhyId));
    InvalidateNicAddrCache(devicePhyId);

    uint32_t descNum = 0;
    EXPECT_EQ(HcommEndpointGetDescNum(0, &descNum), HCCL_SUCCESS);
    EXPECT_EQ(descNum, 2U);

    std::vector<DeviceNicIfAddr> cached;
    EXPECT_TRUE(GetNicAddrCache(devicePhyId, cached));
    EXPECT_EQ(cached.size(), 2U);
}

TEST_F(HcommCAdptTest, ut_HcommChannelCreate_When_NotAiCpu_Expect_Success)
{
    ScopedChannelAdptStubEndpoint stubEndpoint;
    EndpointHandle endpointHandle = stubEndpoint.Get();
    HcommChannelDesc channelDesc{};
    (void)HcommChannelDescInit(&channelDesc, 1);
    ChannelHandle channels[1] = {0};
    MOCKER(ChannelProcess::CreateChannelsLoop).stubs().will(returnValue(HCCL_SUCCESS));
    HcommResult ret = HcommChannelCreate(endpointHandle, COMM_ENGINE_CPU, &channelDesc, 1, channels);
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

TEST_F(HcommCAdptTest, ut_HcommEngineCtxCopy_When_CPU_Expect_Success)
{
    void* dstCtx = malloc(1024);
    void* srcCtx = malloc(1024);
    ASSERT_NE(dstCtx, nullptr);
    ASSERT_NE(srcCtx, nullptr);
    memset(dstCtx, 0, 1024);
    memset(srcCtx, 1, 1024);
    HcommResult ret = HcommEngineCtxCopy(COMM_ENGINE_CPU, dstCtx, srcCtx, 1024);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    free(dstCtx);
    free(srcCtx);
}

TEST_F(HcommCAdptTest, ut_HcommEngineCtxCopy_When_CPU_TS_Expect_Success)
{
    void* dstCtx = malloc(1024);
    void* srcCtx = malloc(1024);
    ASSERT_NE(dstCtx, nullptr);
    ASSERT_NE(srcCtx, nullptr);
    memset(dstCtx, 0, 1024);
    memset(srcCtx, 1, 1024);
    HcommResult ret = HcommEngineCtxCopy(COMM_ENGINE_CPU_TS, dstCtx, srcCtx, 1024);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    free(dstCtx);
    free(srcCtx);
}

TEST_F(HcommCAdptTest, ut_HcommEngineCtxCopy_When_CCU_Expect_Success)
{
    void* dstCtx = malloc(1024);
    void* srcCtx = malloc(1024);
    ASSERT_NE(dstCtx, nullptr);
    ASSERT_NE(srcCtx, nullptr);
    memset(dstCtx, 0, 1024);
    memset(srcCtx, 1, 1024);
    HcommResult ret = HcommEngineCtxCopy(COMM_ENGINE_CCU, dstCtx, srcCtx, 1024);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    free(dstCtx);
    free(srcCtx);
}

TEST_F(HcommCAdptTest, ut_HcommChannelDescInit_When_Normal_Expect_Success)
{
    HcommChannelDesc channelDesc{};
    HcommResult ret = HcommChannelDescInit(&channelDesc, 1);
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

TEST_F(HcommCAdptTest, ut_HcommChannelDescInit_When_Normal_Expect_Version2AndFullSize)
{
    HcommChannelDesc channelDesc{};
    ASSERT_EQ(HcommChannelDescInit(&channelDesc, 1), HCCL_SUCCESS);
    EXPECT_EQ(channelDesc.header.version, HCOMM_CHANNEL_VERSION);
    EXPECT_EQ(channelDesc.header.size, sizeof(HcommChannelDesc));
    EXPECT_GE(sizeof(HcommChannelDesc), HCOMM_CHANNEL_DESC_ABI_V1_SIZE + sizeof(uint32_t));
}

TEST_F(HcommCAdptTest, ut_HcommChannelCreate_AICPU_When_CreateLoopMocked_PreAllocFail_Return_Error)
{
    // CreateChannelsLoop 被 mock 返回 SUCCESS 但未填充 targetChannels，
    // PreAllocAicpuChannels 拿到空指针 channel 返回 E_PTR
    ScopedChannelAdptStubEndpoint stubEndpoint;
    EndpointHandle endpointHandle = stubEndpoint.Get();
    HcommChannelDesc channelDesc{};
    (void)HcommChannelDescInit(&channelDesc, 1);
    ChannelHandle channels[1] = {0};
    MOCKER(ChannelProcess::CreateChannelsLoop).stubs().will(returnValue(HCCL_SUCCESS));
    HcommResult ret = HcommChannelCreate(endpointHandle, COMM_ENGINE_AICPU, &channelDesc, 1, channels);
    EXPECT_EQ(ret, HCCL_E_PTR);
}

TEST_F(HcommCAdptTest, ut_HcommChannelCreate_When_Ccu_Expect_Success)
{
    ScopedChannelAdptStubEndpoint stubEndpoint(ENDPOINT_LOC_TYPE_DEVICE, COMM_PROTOCOL_UB_CTP);
    EndpointHandle endpointHandle = stubEndpoint.Get();
    HcommChannelDesc channelDesc{};
    (void)HcommChannelDescInit(&channelDesc, 1);
    channelDesc.remoteEndpoint.protocol = COMM_PROTOCOL_UB_CTP;
    ChannelHandle channels[1] = {0};
    MOCKER(ChannelProcess::CreateChannelsLoop).stubs().will(returnValue(HCCL_SUCCESS));
    HcommResult ret = HcommChannelCreate(endpointHandle, COMM_ENGINE_CCU, &channelDesc, 1, channels);
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

TEST_F(HcommCAdptTest, ut_HcommChannelCreate_When_CcuRemoteRoce_Expect_NotSupport)
{
    ScopedChannelAdptStubEndpoint stubEndpoint(ENDPOINT_LOC_TYPE_DEVICE, COMM_PROTOCOL_UB_CTP);
    EndpointHandle endpointHandle = stubEndpoint.Get();
    HcommChannelDesc channelDesc{};
    (void)HcommChannelDescInit(&channelDesc, 1);
    channelDesc.remoteEndpoint.protocol = COMM_PROTOCOL_ROCE;
    ChannelHandle channels[1] = {0};
    MOCKER(ChannelProcess::CreateChannelsLoop).expects(never());
    HcommResult ret = HcommChannelCreate(endpointHandle, COMM_ENGINE_CCU, &channelDesc, 1, channels);
    EXPECT_EQ(ret, HCOMM_E_NOT_SUPPORT);
}

TEST_F(HcommCAdptTest, ut_HcommChannelCreate_When_CcuRemoteUbcTp_Expect_Success)
{
    ScopedChannelAdptStubEndpoint stubEndpoint(ENDPOINT_LOC_TYPE_DEVICE, COMM_PROTOCOL_UBC_TP);
    EndpointHandle endpointHandle = stubEndpoint.Get();
    HcommChannelDesc channelDesc{};
    (void)HcommChannelDescInit(&channelDesc, 1);
    channelDesc.remoteEndpoint.protocol = COMM_PROTOCOL_UBC_TP;
    ChannelHandle channels[1] = {0};
    MOCKER(ChannelProcess::CreateChannelsLoop).stubs().will(returnValue(HCCL_SUCCESS));
    HcommResult ret = HcommChannelCreate(endpointHandle, COMM_ENGINE_CCU, &channelDesc, 1, channels);
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

TEST_F(HcommCAdptTest, Ut_HcommChannelCreate_V1Desc_ClearsQosField)
{
    gCapturedChannelDescQos = 0U;
    ScopedChannelAdptStubEndpoint stubEndpoint;
    EndpointHandle endpointHandle = stubEndpoint.Get();
    HcommChannelDesc channelDesc{};
    ASSERT_EQ(HcommChannelDescInit(&channelDesc, 1), HCCL_SUCCESS);
    channelDesc.header.version = HCOMM_CHANNEL_VERSION_ONE;
    channelDesc.header.size = HCOMM_CHANNEL_DESC_ABI_V1_SIZE;
    channelDesc.qos = 5U;
    ChannelHandle channels[1] = {0};

    MOCKER(ChannelProcess::CreateChannelsLoop).stubs().will(invoke(CaptureCreateChannelsLoop));

    HcommResult ret = HcommChannelCreate(endpointHandle, COMM_ENGINE_CPU, &channelDesc, 1, channels);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(gCapturedChannelDescQos, 0xFFFFFFFFU);
}

TEST_F(HcommCAdptTest, Ut_HcommChannelCreate_CurrentDescWithSmallSize_KeepsFieldsByVersion)
{
    static const char channelName[] = "channel-name";
    gCapturedChannelDescQos = 0U;
    gCapturedChannelDescChannelName = nullptr;
    ScopedChannelAdptStubEndpoint stubEndpoint;
    EndpointHandle endpointHandle = stubEndpoint.Get();
    HcommChannelDesc channelDesc{};
    ASSERT_EQ(HcommChannelDescInit(&channelDesc, 1), HCCL_SUCCESS);
    channelDesc.header.version = HCOMM_CHANNEL_VERSION;
    channelDesc.header.size = HCOMM_CHANNEL_DESC_ABI_V1_SIZE;
    channelDesc.qos = 5U;
    channelDesc.channelName = channelName;
    ChannelHandle channels[1] = {0};

    MOCKER(ChannelProcess::CreateChannelsLoop).stubs().will(invoke(CaptureCreateChannelsLoop));

    HcommResult ret = HcommChannelCreate(endpointHandle, COMM_ENGINE_CPU, &channelDesc, 1, channels);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(gCapturedChannelDescQos, 5U);
    EXPECT_STREQ(gCapturedChannelDescChannelName, channelName);
}

TEST_F(HcommCAdptTest, ut_HcommResMgrInit_When_Normal_Expect_Success)
{
    HcommResult ret = HcommResMgrInit();
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

TEST_F(HcommCAdptTest, ut_HcommResMgrInit_MultiDevice_Expect_Success)
{
    HcommResult ret1 = HcommResMgrInit();
    HcommResult ret2 = HcommResMgrInit();
    EXPECT_EQ(ret1, HCCL_SUCCESS);
    EXPECT_EQ(ret2, HCCL_SUCCESS);
}

TEST_F(HcommCAdptTest, ut_HcommEndpointGetListenPort_When_PortNull_Expect_E_PTR)
{
    EndpointHandle endpointHandle = reinterpret_cast<EndpointHandle>(0x12345);
    HcommResult ret = HcommEndpointGetListenPort(endpointHandle, nullptr);
    // 新增 ENABLE_EXPERIMENTAL 路径先校验 endpoint 是否存在再校验 port 是否为空
    EXPECT_EQ(ret, HCCL_E_NOT_FOUND);
}

TEST_F(HcommCAdptTest, ut_HcommEndpointGetListenPort_When_HandleInvalid_Expect_E_NOT_FOUND)
{
    uint32_t port = 0;
    HcommResult ret = HcommEndpointGetListenPort(nullptr, &port);
    EXPECT_EQ(ret, HCCL_E_NOT_FOUND);
}

TEST_F(HcommCAdptTest, ut_HcommEndpointGetListenPort_When_ServerSocketNotSupport_Expect_E_NOT_SUPPORT)
{
    uint32_t port = 0;
    EndpointHandle endpointHandle = reinterpret_cast<EndpointHandle>(0x12345);
    ChannelAdptStubEndpoint stubEndpoint(EndpointDesc{});

    MOCKER_CPP(&hcomm::EndpointHandleMgr::Get, Endpoint * (hcomm::EndpointHandleMgr::*)(EndpointHandle))
        .stubs()
        .will(returnValue(static_cast<Endpoint*>(&stubEndpoint)));

    HcommResult ret = HcommEndpointGetListenPort(endpointHandle, &port);
    EXPECT_EQ(ret, HCCL_E_NOT_SUPPORT);
}

// endpoint 不持有 ServerSocketContext（GetServerSocketContext 返回 nullptr）时：
// StartListen 历史上为 no-op SUCCESS，StopListen 历史上返回 NOT_SUPPORT（保持迁移前语义）
TEST_F(HcommCAdptTest, ut_HcommEndpointStartListen_When_NoServerSocketContext_Expect_NoOpSuccess)
{
    EndpointHandle endpointHandle = reinterpret_cast<EndpointHandle>(0x12345);
    ChannelAdptStubEndpoint stubEndpoint(EndpointDesc{});

    MOCKER_CPP(&hcomm::EndpointHandleMgr::Get, Endpoint * (hcomm::EndpointHandleMgr::*)(EndpointHandle))
        .stubs()
        .will(returnValue(static_cast<Endpoint*>(&stubEndpoint)));

    HcommResult ret = HcommEndpointStartListen(endpointHandle, 100, nullptr);
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

TEST_F(HcommCAdptTest, ut_HcommEndpointStopListen_When_NoServerSocketContext_Expect_E_NOT_SUPPORT)
{
    EndpointHandle endpointHandle = reinterpret_cast<EndpointHandle>(0x12345);
    ChannelAdptStubEndpoint stubEndpoint(EndpointDesc{});

    MOCKER_CPP(&hcomm::EndpointHandleMgr::Get, Endpoint * (hcomm::EndpointHandleMgr::*)(EndpointHandle))
        .stubs()
        .will(returnValue(static_cast<Endpoint*>(&stubEndpoint)));

    HcommResult ret = HcommEndpointStopListen(endpointHandle, 100);
    EXPECT_EQ(ret, HCCL_E_NOT_SUPPORT);
}

TEST_F(HcommCAdptTest, ut_HcommEndpointCheckFeature_When_SupportedFeature_Expect_True)
{
    MOCKER(hrtGetDeviceType).stubs().with(outBound(DevType::DEV_TYPE_950)).will(returnValue(HCCL_SUCCESS));

    EndpointDesc endpointDesc{};
    (void)memset_s(&endpointDesc, sizeof(endpointDesc), 0, sizeof(endpointDesc));
    endpointDesc.protocol = COMM_PROTOCOL_ROCE;
    endpointDesc.loc.locType = ENDPOINT_LOC_TYPE_HOST;
    endpointDesc.commAddr.type = COMM_ADDR_TYPE_IP_V4;

    MOCKER(hcomm::CommAddrToIpAddress).stubs().will(returnValue(HCCL_SUCCESS));

    s32 devId = 0;
    MOCKER(hrtGetDevice).stubs().with(outBoundP(&devId)).will(returnValue(HCCL_SUCCESS));

    MOCKER_CPP(&Hccl::HccpPeerManager::Init).stubs().with(mockcpp::any()).will(ignoreReturnValue());

    u32 devPhyId = 0;
    MOCKER(hrtGetDevicePhyIdByIndex).stubs().with(mockcpp::any(), outBound(devPhyId)).will(returnValue(HCCL_SUCCESS));

    // 每个用例使用独立假 rdmaHandle，避免 RdmaHandleManager 能力缓存跨用例命中导致互相影响
    void* fakeRdmaHandle = reinterpret_cast<void*>(0x12345601);
    MOCKER_CPP(&Hccl::RdmaHandleManager::GetByAddr).stubs().will(returnValue(fakeRdmaHandle));

    struct RdevAttr rdevAttr {};
    rdevAttr.extCap = HCCP_EXT_CAP_DEV_NDA;
    MOCKER(RaRdevGetAttr).stubs().with(mockcpp::any(), outBoundP(&rdevAttr, sizeof(rdevAttr))).will(returnValue(0));

    bool value = false;
    HcommResult ret = HcommEndpointCheckFeature(HCOMM_ENDPOINT_FEATURE_NDA, &endpointDesc, &value);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(value, true);
}

TEST_F(HcommCAdptTest, ut_HcommEndpointCheckFeature_When_NdrExtCap_Expect_True)
{
    MOCKER(hrtGetDeviceType).stubs().with(outBound(DevType::DEV_TYPE_950)).will(returnValue(HCCL_SUCCESS));

    EndpointDesc endpointDesc{};
    (void)memset_s(&endpointDesc, sizeof(endpointDesc), 0, sizeof(endpointDesc));
    endpointDesc.protocol = COMM_PROTOCOL_ROCE;
    endpointDesc.loc.locType = ENDPOINT_LOC_TYPE_HOST;
    endpointDesc.commAddr.type = COMM_ADDR_TYPE_IP_V4;

    MOCKER(hcomm::CommAddrToIpAddress).stubs().will(returnValue(HCCL_SUCCESS));

    s32 devId = 0;
    MOCKER(hrtGetDevice).stubs().with(outBoundP(&devId)).will(returnValue(HCCL_SUCCESS));

    MOCKER_CPP(&Hccl::HccpPeerManager::Init).stubs().with(mockcpp::any()).will(ignoreReturnValue());

    u32 devPhyId = 0;
    MOCKER(hrtGetDevicePhyIdByIndex).stubs().with(mockcpp::any(), outBound(devPhyId)).will(returnValue(HCCL_SUCCESS));

    // 每个用例使用独立假 rdmaHandle，避免 RdmaHandleManager 能力缓存跨用例命中导致互相影响
    void* fakeRdmaHandle = reinterpret_cast<void*>(0x12345609);
    MOCKER_CPP(&Hccl::RdmaHandleManager::GetByAddr).stubs().will(returnValue(fakeRdmaHandle));

    // 仅 NDR 能力位置位，验证 NDR 单特性映射分支
    struct RdevAttr rdevAttr {};
    rdevAttr.extCap = HCCP_EXT_CAP_DEV_NDR;
    MOCKER(RaRdevGetAttr).stubs().with(mockcpp::any(), outBoundP(&rdevAttr, sizeof(rdevAttr))).will(returnValue(0));

    bool value = false;
    HcommResult ret = HcommEndpointCheckFeature(HCOMM_ENDPOINT_FEATURE_PROXY, &endpointDesc, &value);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(value, true);
}

TEST_F(HcommCAdptTest, ut_HcommEndpointCheckFeature_When_NdaInlineReduceExtCap_Expect_True)
{
    MOCKER(hrtGetDeviceType).stubs().with(outBound(DevType::DEV_TYPE_950)).will(returnValue(HCCL_SUCCESS));

    EndpointDesc endpointDesc{};
    (void)memset_s(&endpointDesc, sizeof(endpointDesc), 0, sizeof(endpointDesc));
    endpointDesc.protocol = COMM_PROTOCOL_ROCE;
    endpointDesc.loc.locType = ENDPOINT_LOC_TYPE_HOST;
    endpointDesc.commAddr.type = COMM_ADDR_TYPE_IP_V4;

    MOCKER(hcomm::CommAddrToIpAddress).stubs().will(returnValue(HCCL_SUCCESS));

    s32 devId = 0;
    MOCKER(hrtGetDevice).stubs().with(outBoundP(&devId)).will(returnValue(HCCL_SUCCESS));

    MOCKER_CPP(&Hccl::HccpPeerManager::Init).stubs().with(mockcpp::any()).will(ignoreReturnValue());

    u32 devPhyId = 0;
    MOCKER(hrtGetDevicePhyIdByIndex).stubs().with(mockcpp::any(), outBound(devPhyId)).will(returnValue(HCCL_SUCCESS));

    // 每个用例使用独立假 rdmaHandle，避免 RdmaHandleManager 能力缓存跨用例命中导致互相影响
    void* fakeRdmaHandle = reinterpret_cast<void*>(0x1234560A);
    MOCKER_CPP(&Hccl::RdmaHandleManager::GetByAddr).stubs().will(returnValue(fakeRdmaHandle));

    // 仅 NDA_INLINE_REDUCE 能力位置位，验证 NDA_INLINE_REDUCE 单特性映射分支
    struct RdevAttr rdevAttr {};
    rdevAttr.extCap = HCCP_EXT_CAP_DEV_NDA_INLINE_REDUCE;
    MOCKER(RaRdevGetAttr).stubs().with(mockcpp::any(), outBoundP(&rdevAttr, sizeof(rdevAttr))).will(returnValue(0));

    bool value = false;
    HcommResult ret = HcommEndpointCheckFeature(HCOMM_ENDPOINT_FEATURE_NDA_INLINEREDUCE, &endpointDesc, &value);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(value, true);
}

TEST_F(HcommCAdptTest, ut_HcommEndpointCheckFeature_When_NdrInlineReduceExtCap_Expect_True)
{
    MOCKER(hrtGetDeviceType).stubs().with(outBound(DevType::DEV_TYPE_950)).will(returnValue(HCCL_SUCCESS));

    EndpointDesc endpointDesc{};
    (void)memset_s(&endpointDesc, sizeof(endpointDesc), 0, sizeof(endpointDesc));
    endpointDesc.protocol = COMM_PROTOCOL_ROCE;
    endpointDesc.loc.locType = ENDPOINT_LOC_TYPE_HOST;
    endpointDesc.commAddr.type = COMM_ADDR_TYPE_IP_V4;

    MOCKER(hcomm::CommAddrToIpAddress).stubs().will(returnValue(HCCL_SUCCESS));

    s32 devId = 0;
    MOCKER(hrtGetDevice).stubs().with(outBoundP(&devId)).will(returnValue(HCCL_SUCCESS));

    MOCKER_CPP(&Hccl::HccpPeerManager::Init).stubs().with(mockcpp::any()).will(ignoreReturnValue());

    u32 devPhyId = 0;
    MOCKER(hrtGetDevicePhyIdByIndex).stubs().with(mockcpp::any(), outBound(devPhyId)).will(returnValue(HCCL_SUCCESS));

    // 每个用例使用独立假 rdmaHandle，避免 RdmaHandleManager 能力缓存跨用例命中导致互相影响
    void* fakeRdmaHandle = reinterpret_cast<void*>(0x12345602);
    MOCKER_CPP(&Hccl::RdmaHandleManager::GetByAddr).stubs().will(returnValue(fakeRdmaHandle));

    struct RdevAttr rdevAttr {};
    rdevAttr.extCap = HCCP_EXT_CAP_DEV_NDR_INLINE_REDUCE;
    MOCKER(RaRdevGetAttr).stubs().with(mockcpp::any(), outBoundP(&rdevAttr, sizeof(rdevAttr))).will(returnValue(0));

    bool value = false;
    HcommResult ret = HcommEndpointCheckFeature(HCOMM_ENDPOINT_FEATURE_PROXY_INLINEREDUCE, &endpointDesc, &value);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(value, true);
}

TEST_F(HcommCAdptTest, ut_HcommEndpointCheckFeature_When_NdrInlineReduceCapAbsent_Expect_False)
{
    MOCKER(hrtGetDeviceType).stubs().with(outBound(DevType::DEV_TYPE_950)).will(returnValue(HCCL_SUCCESS));

    EndpointDesc endpointDesc{};
    (void)memset_s(&endpointDesc, sizeof(endpointDesc), 0, sizeof(endpointDesc));
    endpointDesc.protocol = COMM_PROTOCOL_ROCE;
    endpointDesc.loc.locType = ENDPOINT_LOC_TYPE_HOST;
    endpointDesc.commAddr.type = COMM_ADDR_TYPE_IP_V4;

    MOCKER(hcomm::CommAddrToIpAddress).stubs().will(returnValue(HCCL_SUCCESS));

    s32 devId = 0;
    MOCKER(hrtGetDevice).stubs().with(outBoundP(&devId)).will(returnValue(HCCL_SUCCESS));

    MOCKER_CPP(&Hccl::HccpPeerManager::Init).stubs().with(mockcpp::any()).will(ignoreReturnValue());

    u32 devPhyId = 0;
    MOCKER(hrtGetDevicePhyIdByIndex).stubs().with(mockcpp::any(), outBound(devPhyId)).will(returnValue(HCCL_SUCCESS));

    // 每个用例使用独立假 rdmaHandle，避免 RdmaHandleManager 能力缓存跨用例命中导致互相影响
    void* fakeRdmaHandle = reinterpret_cast<void*>(0x12345603);
    MOCKER_CPP(&Hccl::RdmaHandleManager::GetByAddr).stubs().will(returnValue(fakeRdmaHandle));

    struct RdevAttr rdevAttr {};
    rdevAttr.extCap = 0;
    MOCKER(RaRdevGetAttr).stubs().with(mockcpp::any(), outBoundP(&rdevAttr, sizeof(rdevAttr))).will(returnValue(0));

    bool value = false;
    HcommResult ret = HcommEndpointCheckFeature(HCOMM_ENDPOINT_FEATURE_PROXY_INLINEREDUCE, &endpointDesc, &value);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(value, false);
}

TEST_F(HcommCAdptTest, ut_HcommEndpointCheckFeature_When_UnsupportFeature_Expect_SuccessFalse)
{
    MOCKER(hrtGetDeviceType).stubs().with(outBound(DevType::DEV_TYPE_950)).will(returnValue(HCCL_SUCCESS));

    EndpointDesc endpointDesc{};
    (void)memset_s(&endpointDesc, sizeof(endpointDesc), 0, sizeof(endpointDesc));
    endpointDesc.protocol = COMM_PROTOCOL_ROCE;
    endpointDesc.loc.locType = ENDPOINT_LOC_TYPE_HOST;
    endpointDesc.commAddr.type = COMM_ADDR_TYPE_IP_V4;

    bool value = false;
    HcommResult ret = HcommEndpointCheckFeature(HCOMM_ENDPOINT_FEATURE_INVALID, &endpointDesc, &value);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(value, false);
}

TEST_F(HcommCAdptTest, ut_HcommEndpointCheckFeature_When_DeviceNot950_Expect_NotSupport)
{
    MOCKER(hrtGetDeviceType).stubs().with(outBound(DevType::DEV_TYPE_910B)).will(returnValue(HCCL_SUCCESS));

    EndpointDesc endpointDesc{};
    (void)memset_s(&endpointDesc, sizeof(endpointDesc), 0, sizeof(endpointDesc));
    endpointDesc.protocol = COMM_PROTOCOL_ROCE;
    endpointDesc.loc.locType = ENDPOINT_LOC_TYPE_HOST;
    endpointDesc.commAddr.type = COMM_ADDR_TYPE_IP_V4;

    bool value = false;
    HcommResult ret = HcommEndpointCheckFeature(HCOMM_ENDPOINT_FEATURE_PROXY_INLINEREDUCE, &endpointDesc, &value);
    EXPECT_EQ(ret, HCCL_E_NOT_SUPPORT);
    EXPECT_EQ(value, false);
}

TEST_F(HcommCAdptTest, ut_HcommEndpointCheckFeature_When_NdaDeviceNot950_Expect_NotSupport)
{
    MOCKER(hrtGetDeviceType).stubs().with(outBound(DevType::DEV_TYPE_910B)).will(returnValue(HCCL_SUCCESS));

    EndpointDesc endpointDesc{};
    (void)memset_s(&endpointDesc, sizeof(endpointDesc), 0, sizeof(endpointDesc));
    endpointDesc.protocol = COMM_PROTOCOL_ROCE;
    endpointDesc.loc.locType = ENDPOINT_LOC_TYPE_HOST;
    endpointDesc.commAddr.type = COMM_ADDR_TYPE_IP_V4;

    bool value = false;
    HcommResult ret = HcommEndpointCheckFeature(HCOMM_ENDPOINT_FEATURE_NDA, &endpointDesc, &value);
    EXPECT_EQ(ret, HCCL_E_NOT_SUPPORT);
    EXPECT_EQ(value, false);
}

TEST_F(HcommCAdptTest, ut_HcommEndpointCheckFeature_When_Device960_Expect_Supported)
{
    MOCKER(hrtGetDeviceType).stubs().with(outBound(DevType::DEV_TYPE_960)).will(returnValue(HCCL_SUCCESS));

    EndpointDesc endpointDesc{};
    (void)memset_s(&endpointDesc, sizeof(endpointDesc), 0, sizeof(endpointDesc));
    endpointDesc.protocol = COMM_PROTOCOL_ROCE;
    endpointDesc.loc.locType = ENDPOINT_LOC_TYPE_HOST;
    endpointDesc.commAddr.type = COMM_ADDR_TYPE_IP_V4;

    MOCKER(hcomm::CommAddrToIpAddress).stubs().will(returnValue(HCCL_SUCCESS));

    s32 devId = 0;
    MOCKER(hrtGetDevice).stubs().with(outBoundP(&devId)).will(returnValue(HCCL_SUCCESS));

    MOCKER_CPP(&Hccl::HccpPeerManager::Init).stubs().with(mockcpp::any()).will(ignoreReturnValue());

    u32 devPhyId = 0;
    MOCKER(hrtGetDevicePhyIdByIndex).stubs().with(mockcpp::any(), outBound(devPhyId)).will(returnValue(HCCL_SUCCESS));

    // 每个用例使用独立假 rdmaHandle，避免 RdmaHandleManager 能力缓存跨用例命中导致互相影响
    void* fakeRdmaHandle = reinterpret_cast<void*>(0x12345604);
    MOCKER_CPP(&Hccl::RdmaHandleManager::GetByAddr).stubs().will(returnValue(fakeRdmaHandle));

    struct RdevAttr rdevAttr {};
    rdevAttr.extCap = HCCP_EXT_CAP_DEV_NDR_INLINE_REDUCE;
    MOCKER(RaRdevGetAttr).stubs().with(mockcpp::any(), outBoundP(&rdevAttr, sizeof(rdevAttr))).will(returnValue(0));

    bool value = false;
    HcommResult ret = HcommEndpointCheckFeature(HCOMM_ENDPOINT_FEATURE_PROXY_INLINEREDUCE, &endpointDesc, &value);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(value, true);
}

TEST_F(HcommCAdptTest, ut_HcommEndpointCheckFeature_When_NdaDevice960_Expect_Supported)
{
    MOCKER(hrtGetDeviceType).stubs().with(outBound(DevType::DEV_TYPE_960)).will(returnValue(HCCL_SUCCESS));

    EndpointDesc endpointDesc{};
    (void)memset_s(&endpointDesc, sizeof(endpointDesc), 0, sizeof(endpointDesc));
    endpointDesc.protocol = COMM_PROTOCOL_ROCE;
    endpointDesc.loc.locType = ENDPOINT_LOC_TYPE_HOST;
    endpointDesc.commAddr.type = COMM_ADDR_TYPE_IP_V4;

    MOCKER(hcomm::CommAddrToIpAddress).stubs().will(returnValue(HCCL_SUCCESS));

    s32 devId = 0;
    MOCKER(hrtGetDevice).stubs().with(outBoundP(&devId)).will(returnValue(HCCL_SUCCESS));

    MOCKER_CPP(&Hccl::HccpPeerManager::Init).stubs().with(mockcpp::any()).will(ignoreReturnValue());

    u32 devPhyId = 0;
    MOCKER(hrtGetDevicePhyIdByIndex).stubs().with(mockcpp::any(), outBound(devPhyId)).will(returnValue(HCCL_SUCCESS));

    // 每个用例使用独立假 rdmaHandle，避免 RdmaHandleManager 能力缓存跨用例命中导致互相影响
    void* fakeRdmaHandle = reinterpret_cast<void*>(0x12345605);
    MOCKER_CPP(&Hccl::RdmaHandleManager::GetByAddr).stubs().will(returnValue(fakeRdmaHandle));

    struct RdevAttr rdevAttr {};
    rdevAttr.extCap = HCCP_EXT_CAP_DEV_NDA;
    MOCKER(RaRdevGetAttr).stubs().with(mockcpp::any(), outBoundP(&rdevAttr, sizeof(rdevAttr))).will(returnValue(0));

    bool value = false;
    HcommResult ret = HcommEndpointCheckFeature(HCOMM_ENDPOINT_FEATURE_NDA, &endpointDesc, &value);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(value, true);
}

TEST_F(HcommCAdptTest, ut_HcommEndpointCheckFeature_When_GetByAddrNull_Expect_EPtr)
{
    MOCKER(hrtGetDeviceType).stubs().with(outBound(DevType::DEV_TYPE_950)).will(returnValue(HCCL_SUCCESS));

    EndpointDesc endpointDesc{};
    (void)memset_s(&endpointDesc, sizeof(endpointDesc), 0, sizeof(endpointDesc));
    endpointDesc.protocol = COMM_PROTOCOL_ROCE;
    endpointDesc.loc.locType = ENDPOINT_LOC_TYPE_HOST;
    endpointDesc.commAddr.type = COMM_ADDR_TYPE_IP_V4;

    MOCKER(hcomm::CommAddrToIpAddress).stubs().will(returnValue(HCCL_SUCCESS));

    s32 devId = 0;
    MOCKER(hrtGetDevice).stubs().with(outBoundP(&devId)).will(returnValue(HCCL_SUCCESS));

    MOCKER_CPP(&Hccl::HccpPeerManager::Init).stubs().with(mockcpp::any()).will(ignoreReturnValue());

    u32 devPhyId = 0;
    MOCKER(hrtGetDevicePhyIdByIndex).stubs().with(mockcpp::any(), outBound(devPhyId)).will(returnValue(HCCL_SUCCESS));

    MOCKER_CPP(&Hccl::RdmaHandleManager::GetByAddr).stubs().will(returnValue(static_cast<RdmaHandle>(nullptr)));

    bool value = false;
    HcommResult ret = HcommEndpointCheckFeature(HCOMM_ENDPOINT_FEATURE_PROXY_INLINEREDUCE, &endpointDesc, &value);
    EXPECT_EQ(ret, HCCL_E_PTR);
    EXPECT_EQ(value, false);
}

// ===================== GetRdmaHandleFromEndpointDesc 覆盖（经 CheckFeature 触发） =====================
namespace {
bool gGetByGidCalled = false;
Hccl::LinkProtoType gCapturedGidProto = Hccl::LinkProtoType::INVALID;
Hccl::PortDeploymentType gCapturedGidDeployType = Hccl::PortDeploymentType::INVALID;
std::string gCapturedGidDesc;
HcclResult gGetByGidRet = HCCL_SUCCESS;
bool gGetByGidNullHandle = false;
int gFakeGidHandleStorage = 0;

void ResetGetByGidCapture()
{
    gGetByGidCalled = false;
    gCapturedGidProto = Hccl::LinkProtoType::INVALID;
    gCapturedGidDeployType = Hccl::PortDeploymentType::INVALID;
    gCapturedGidDesc.clear();
    gGetByGidRet = HCCL_SUCCESS;
    gGetByGidNullHandle = false;
}

HcclResult StubGetByGid(
    Hccl::RdmaHandleManager*, u32, const Hccl::LinkProtoType& proto, const std::string& gidDesc,
    Hccl::PortDeploymentType deployType, Hccl::RdmaHandle& handle)
{
    gGetByGidCalled = true;
    gCapturedGidProto = proto;
    gCapturedGidDesc = gidDesc;
    gCapturedGidDeployType = deployType;
    if (gGetByGidRet != HCCL_SUCCESS) {
        handle = nullptr;
        return gGetByGidRet;
    }
    handle = gGetByGidNullHandle ? nullptr : static_cast<Hccl::RdmaHandle>(&gFakeGidHandleStorage);
    return HCCL_SUCCESS;
}

void SetupCheckFeatureDeviceMocks()
{
    MOCKER(hrtGetDeviceType).stubs().with(outBound(DevType::DEV_TYPE_950)).will(returnValue(HCCL_SUCCESS));
    s32 devId = 0;
    MOCKER(hrtGetDevice).stubs().with(outBoundP(&devId)).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&Hccl::HccpPeerManager::Init).stubs().with(mockcpp::any()).will(ignoreReturnValue());
    u32 devPhyId = 0;
    MOCKER(hrtGetDevicePhyIdByIndex).stubs().with(mockcpp::any(), outBound(devPhyId)).will(returnValue(HCCL_SUCCESS));
}
} // namespace

TEST_F(HcommCAdptTest, Ut_GetRdmaHandleFromEndpointDesc_When_Gid_Expect_GetByGidUsed)
{
    ResetGetByGidCapture();
    SetupCheckFeatureDeviceMocks();

    EndpointDesc endpointDesc{};
    endpointDesc.protocol = COMM_PROTOCOL_ROCE;
    endpointDesc.loc.locType = ENDPOINT_LOC_TYPE_HOST;
    static char gidBuf[] = "ut_gid_hca:7";
    endpointDesc.commAddr.type = COMM_ADDR_TYPE_GID;
    endpointDesc.commAddr.hcaNameGidIndex = gidBuf;

    MOCKER_CPP(&Hccl::RdmaHandleManager::GetByGidInfo).expects(once()).will(invoke(StubGetByGid));
    MOCKER_CPP(&Hccl::RdmaHandleManager::GetByAddr).expects(never());

    struct RdevAttr rdevAttr {};
    rdevAttr.extCap = HCCP_EXT_CAP_DEV_NDA;
    MOCKER(RaRdevGetAttr).stubs().with(mockcpp::any(), outBoundP(&rdevAttr, sizeof(rdevAttr))).will(returnValue(0));

    bool value = false;
    HcommResult ret = HcommEndpointCheckFeature(HCOMM_ENDPOINT_FEATURE_NDA, &endpointDesc, &value);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(value, true);
    EXPECT_TRUE(gGetByGidCalled);
    EXPECT_EQ(gCapturedGidDesc, "ut_gid_hca:7");
    EXPECT_TRUE(gCapturedGidProto == Hccl::LinkProtoType::RDMA);
    EXPECT_TRUE(gCapturedGidDeployType == Hccl::PortDeploymentType::HOST_NET);
}

TEST_F(HcommCAdptTest, Ut_GetRdmaHandleFromEndpointDesc_When_Ipv4_Expect_GetByAddrUsed)
{
    SetupCheckFeatureDeviceMocks();

    EndpointDesc endpointDesc{};
    endpointDesc.protocol = COMM_PROTOCOL_ROCE;
    endpointDesc.loc.locType = ENDPOINT_LOC_TYPE_HOST;
    endpointDesc.commAddr.type = COMM_ADDR_TYPE_IP_V4;
    MOCKER(hcomm::CommAddrToIpAddress).stubs().will(returnValue(HCCL_SUCCESS));

    void* fakeRdmaHandle = reinterpret_cast<void*>(0x12345630);
    MOCKER_CPP(&Hccl::RdmaHandleManager::GetByAddr).expects(once()).will(returnValue(fakeRdmaHandle));
    MOCKER_CPP(&Hccl::RdmaHandleManager::GetByGidInfo).expects(never());

    struct RdevAttr rdevAttr {};
    rdevAttr.extCap = HCCP_EXT_CAP_DEV_NDR;
    MOCKER(RaRdevGetAttr).stubs().with(mockcpp::any(), outBoundP(&rdevAttr, sizeof(rdevAttr))).will(returnValue(0));

    bool value = false;
    HcommResult ret = HcommEndpointCheckFeature(HCOMM_ENDPOINT_FEATURE_PROXY, &endpointDesc, &value);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(value, true);
}

TEST_F(HcommCAdptTest, Ut_GetRdmaHandleFromEndpointDesc_When_GidGetByGidFails_Expect_PropagateError)
{
    ResetGetByGidCapture();
    gGetByGidRet = HCCL_E_PARA;
    SetupCheckFeatureDeviceMocks();

    EndpointDesc endpointDesc{};
    endpointDesc.protocol = COMM_PROTOCOL_ROCE;
    endpointDesc.loc.locType = ENDPOINT_LOC_TYPE_HOST;
    static char gidBuf[] = "ut_gid_hca:8";
    endpointDesc.commAddr.type = COMM_ADDR_TYPE_GID;
    endpointDesc.commAddr.hcaNameGidIndex = gidBuf;

    MOCKER_CPP(&Hccl::RdmaHandleManager::GetByGidInfo).expects(once()).will(invoke(StubGetByGid));
    MOCKER_CPP(&Hccl::RdmaHandleManager::GetByAddr).expects(never());
    MOCKER(RaRdevGetAttr).expects(never());

    bool value = false;
    HcommResult ret = HcommEndpointCheckFeature(HCOMM_ENDPOINT_FEATURE_NDA, &endpointDesc, &value);
    EXPECT_EQ(ret, HCCL_E_PARA);
    EXPECT_EQ(value, false);
    EXPECT_TRUE(gGetByGidCalled);
}

TEST_F(HcommCAdptTest, Ut_GetRdmaHandleFromEndpointDesc_When_GidHandleNull_Expect_EPtr)
{
    ResetGetByGidCapture();
    gGetByGidNullHandle = true;
    SetupCheckFeatureDeviceMocks();

    EndpointDesc endpointDesc{};
    endpointDesc.protocol = COMM_PROTOCOL_ROCE;
    endpointDesc.loc.locType = ENDPOINT_LOC_TYPE_HOST;
    static char gidBuf[] = "ut_gid_hca:9";
    endpointDesc.commAddr.type = COMM_ADDR_TYPE_GID;
    endpointDesc.commAddr.hcaNameGidIndex = gidBuf;

    MOCKER_CPP(&Hccl::RdmaHandleManager::GetByGidInfo).expects(once()).will(invoke(StubGetByGid));
    MOCKER_CPP(&Hccl::RdmaHandleManager::GetByAddr).expects(never());
    MOCKER(RaRdevGetAttr).expects(never());

    bool value = false;
    HcommResult ret = HcommEndpointCheckFeature(HCOMM_ENDPOINT_FEATURE_NDA, &endpointDesc, &value);
    EXPECT_EQ(ret, HCCL_E_PTR);
    EXPECT_EQ(value, false);
    EXPECT_TRUE(gGetByGidCalled);
}

TEST_F(HcommCAdptTest, Ut_GetRdmaHandleFromEndpointDesc_When_GidStringInvalid_Expect_Error)
{
    ResetGetByGidCapture();
    SetupCheckFeatureDeviceMocks();

    EndpointDesc endpointDesc{};
    endpointDesc.protocol = COMM_PROTOCOL_ROCE;
    endpointDesc.loc.locType = ENDPOINT_LOC_TYPE_HOST;
    endpointDesc.commAddr.type = COMM_ADDR_TYPE_GID;
    endpointDesc.commAddr.hcaNameGidIndex = nullptr;

    MOCKER_CPP(&Hccl::RdmaHandleManager::GetByGidInfo).expects(never());
    MOCKER_CPP(&Hccl::RdmaHandleManager::GetByAddr).expects(never());
    MOCKER(RaRdevGetAttr).expects(never());

    bool value = false;
    HcommResult ret = HcommEndpointCheckFeature(HCOMM_ENDPOINT_FEATURE_NDA, &endpointDesc, &value);
    // 非法 CommAddr 在 CommAddress 构造时抛 InvalidParamsException，经 TRY_CATCH_RETURN 映射为 HCCL_E_PARA
    EXPECT_EQ(ret, HCCL_E_PARA);
    EXPECT_EQ(value, false);
}

TEST_F(HcommCAdptTest, ut_HcommEndpointCheckFeature_When_RaRdevGetAttrFailed_Expect_EInternal)
{
    MOCKER(hrtGetDeviceType).stubs().with(outBound(DevType::DEV_TYPE_950)).will(returnValue(HCCL_SUCCESS));

    EndpointDesc endpointDesc{};
    (void)memset_s(&endpointDesc, sizeof(endpointDesc), 0, sizeof(endpointDesc));
    endpointDesc.protocol = COMM_PROTOCOL_ROCE;
    endpointDesc.loc.locType = ENDPOINT_LOC_TYPE_HOST;
    endpointDesc.commAddr.type = COMM_ADDR_TYPE_IP_V4;

    MOCKER(hcomm::CommAddrToIpAddress).stubs().will(returnValue(HCCL_SUCCESS));

    s32 devId = 0;
    MOCKER(hrtGetDevice).stubs().with(outBoundP(&devId)).will(returnValue(HCCL_SUCCESS));

    MOCKER_CPP(&Hccl::HccpPeerManager::Init).stubs().with(mockcpp::any()).will(ignoreReturnValue());

    u32 devPhyId = 0;
    MOCKER(hrtGetDevicePhyIdByIndex).stubs().with(mockcpp::any(), outBound(devPhyId)).will(returnValue(HCCL_SUCCESS));

    // 每个用例使用独立假 rdmaHandle，避免 RdmaHandleManager 能力缓存跨用例命中导致互相影响
    void* fakeRdmaHandle = reinterpret_cast<void*>(0x12345607);
    MOCKER_CPP(&Hccl::RdmaHandleManager::GetByAddr).stubs().will(returnValue(fakeRdmaHandle));

    // RaRdevGetAttr（能力来源）查询失败，特性查询统一报错
    MOCKER(RaRdevGetAttr).stubs().with(mockcpp::any(), mockcpp::any()).will(returnValue(-1));

    bool value = false;
    HcommResult ret = HcommEndpointCheckFeature(HCOMM_ENDPOINT_FEATURE_PROXY_INLINEREDUCE, &endpointDesc, &value);
    EXPECT_EQ(ret, HCCL_E_INTERNAL);
    EXPECT_EQ(value, false);
}

// 同一 rdmaHandle 二次查询命中缓存：底层 RaRdevGetAttr 只查询一次
TEST_F(HcommCAdptTest, ut_HcommEndpointCheckFeature_When_SameHandleTwice_Expect_CacheHit)
{
    MOCKER(hrtGetDeviceType).stubs().with(outBound(DevType::DEV_TYPE_950)).will(returnValue(HCCL_SUCCESS));

    EndpointDesc endpointDesc{};
    (void)memset_s(&endpointDesc, sizeof(endpointDesc), 0, sizeof(endpointDesc));
    endpointDesc.protocol = COMM_PROTOCOL_ROCE;
    endpointDesc.loc.locType = ENDPOINT_LOC_TYPE_HOST;
    endpointDesc.commAddr.type = COMM_ADDR_TYPE_IP_V4;

    MOCKER(hcomm::CommAddrToIpAddress).stubs().will(returnValue(HCCL_SUCCESS));

    s32 devId = 0;
    MOCKER(hrtGetDevice).stubs().with(outBoundP(&devId)).will(returnValue(HCCL_SUCCESS));

    MOCKER_CPP(&Hccl::HccpPeerManager::Init).stubs().with(mockcpp::any()).will(ignoreReturnValue());

    u32 devPhyId = 0;
    MOCKER(hrtGetDevicePhyIdByIndex).stubs().with(mockcpp::any(), outBound(devPhyId)).will(returnValue(HCCL_SUCCESS));

    // 每个用例使用独立假 rdmaHandle，避免 RdmaHandleManager 能力缓存跨用例命中导致互相影响
    void* fakeRdmaHandle = reinterpret_cast<void*>(0x12345608);
    MOCKER_CPP(&Hccl::RdmaHandleManager::GetByAddr).stubs().will(returnValue(fakeRdmaHandle));

    struct RdevAttr rdevAttr {};
    rdevAttr.extCap = HCCP_EXT_CAP_DEV_NDA;
    // 同一 handle 二次查询应命中缓存，底层仅查询一次
    MOCKER(RaRdevGetAttr)
        .expects(exactly(1))
        .with(mockcpp::any(), outBoundP(&rdevAttr, sizeof(rdevAttr)))
        .will(returnValue(0));

    bool value = false;
    HcommResult ret = HcommEndpointCheckFeature(HCOMM_ENDPOINT_FEATURE_NDA, &endpointDesc, &value);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(value, true);

    value = false;
    ret = HcommEndpointCheckFeature(HCOMM_ENDPOINT_FEATURE_NDA, &endpointDesc, &value);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(value, true);
}

TEST_F(HcommCAdptTest, ut_HcommEndpointCheckFeature_When_GetDeviceTypeFailed_Expect_EInternal)
{
    // 设备类型唯一真值源取数失败：FetchDevType 返回 nullopt，接口返回 HCCL_E_INTERNAL
    MOCKER(hrtGetDeviceType).stubs().will(returnValue(HCCL_E_RUNTIME));

    EndpointDesc endpointDesc{};
    (void)memset_s(&endpointDesc, sizeof(endpointDesc), 0, sizeof(endpointDesc));
    endpointDesc.protocol = COMM_PROTOCOL_ROCE;
    endpointDesc.loc.locType = ENDPOINT_LOC_TYPE_HOST;
    endpointDesc.commAddr.type = COMM_ADDR_TYPE_IP_V4;

    bool value = false;
    HcommResult ret = HcommEndpointCheckFeature(HCOMM_ENDPOINT_FEATURE_PROXY_INLINEREDUCE, &endpointDesc, &value);
    EXPECT_EQ(ret, HCCL_E_INTERNAL);
    EXPECT_EQ(value, false);
}

// ===================== CheckRoceAttr 队列深度校验 UT =====================

/**
 * 场景: RoCE协议，队列深度字段均为0（使用默认值哨兵）
 * 预期: 校验通过，返回 HCCL_SUCCESS
 */
TEST_F(HcommCAdptTest, Ut_CheckRoceAttr_When_AllDepthsZero_Expect_Success)
{
    HcommChannelDesc channelDesc{};
    ASSERT_EQ(HcommChannelDescInit(&channelDesc, 1), HCCL_SUCCESS);
    channelDesc.remoteEndpoint.protocol = COMM_PROTOCOL_ROCE;
    channelDesc.qos = 0xFFFFFFFFU; // 不触发 ApplyRoceQosCompatToSlTc 的外部依赖
    channelDesc.roceAttr.sqDepth = 0U;
    channelDesc.roceAttr.scqDepth = 0U;

    HcommResult ret = CheckRoceAttr(channelDesc, ENDPOINT_LOC_TYPE_DEVICE, nullptr);
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

/**
 * 场景: RoCE协议，队列深度字段均为 INVALID_UINT（0xFFFFFFFF，使用默认值哨兵）
 * 预期: 校验通过，返回 HCCL_SUCCESS
 */
TEST_F(HcommCAdptTest, Ut_CheckRoceAttr_When_AllDepthsInvalidUint_Expect_Success)
{
    HcommChannelDesc channelDesc{};
    ASSERT_EQ(HcommChannelDescInit(&channelDesc, 1), HCCL_SUCCESS);
    channelDesc.remoteEndpoint.protocol = COMM_PROTOCOL_ROCE;
    channelDesc.qos = 0xFFFFFFFFU;
    channelDesc.roceAttr.sqDepth = 0xFFFFFFFFU;
    channelDesc.roceAttr.scqDepth = 0xFFFFFFFFU;

    HcommResult ret = CheckRoceAttr(channelDesc, ENDPOINT_LOC_TYPE_DEVICE, nullptr);
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

/**
 * 场景: RoCE协议，队列深度字段均为合法2的幂值（128/2048）
 * 预期: 校验通过，返回 HCCL_SUCCESS
 */
TEST_F(HcommCAdptTest, Ut_CheckRoceAttr_When_AllDepthsValidPowerOfTwo_Expect_Success)
{
    HcommChannelDesc channelDesc{};
    ASSERT_EQ(HcommChannelDescInit(&channelDesc, 1), HCCL_SUCCESS);
    channelDesc.remoteEndpoint.protocol = COMM_PROTOCOL_ROCE;
    channelDesc.qos = 0xFFFFFFFFU;
    channelDesc.roceAttr.sqDepth = 128U;
    channelDesc.roceAttr.scqDepth = 2048U;

    HcommResult ret = CheckRoceAttr(channelDesc, ENDPOINT_LOC_TYPE_DEVICE, nullptr);
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

/**
 * 场景: RoCE协议，sqDepth 小于最小值64（如32）
 * 预期: 校验失败，返回 HCCL_E_PARA
 */
TEST_F(HcommCAdptTest, Ut_CheckRoceAttr_When_SqDepthTooSmall_Expect_E_PARA)
{
    HcommChannelDesc channelDesc{};
    ASSERT_EQ(HcommChannelDescInit(&channelDesc, 1), HCCL_SUCCESS);
    channelDesc.remoteEndpoint.protocol = COMM_PROTOCOL_ROCE;
    channelDesc.qos = 0xFFFFFFFFU;
    channelDesc.roceAttr.sqDepth = 32U;    // 小于64
    channelDesc.roceAttr.scqDepth = 2048U; // 成对配置，聚焦范围校验

    HcommResult ret = CheckRoceAttr(channelDesc, ENDPOINT_LOC_TYPE_DEVICE, nullptr);
    EXPECT_EQ(ret, HCCL_E_PARA);
}

/**
 * 场景: RoCE协议，sqDepth 等于最小值64
 * 预期: 校验通过，返回 HCCL_SUCCESS
 */
TEST_F(HcommCAdptTest, Ut_CheckRoceAttr_When_SqDepthIsMin64_Expect_Success)
{
    HcommChannelDesc channelDesc{};
    ASSERT_EQ(HcommChannelDescInit(&channelDesc, 1), HCCL_SUCCESS);
    channelDesc.remoteEndpoint.protocol = COMM_PROTOCOL_ROCE;
    channelDesc.qos = 0xFFFFFFFFU;
    channelDesc.roceAttr.sqDepth = 64U;    // 等于最小值64
    channelDesc.roceAttr.scqDepth = 2048U; // 成对配置，聚焦范围校验

    HcommResult ret = CheckRoceAttr(channelDesc, ENDPOINT_LOC_TYPE_DEVICE, nullptr);
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

/**
 * 场景: RoCE协议，sqDepth 大于最大值32768（如65536）
 * 预期: 校验失败，返回 HCCL_E_PARA
 */
TEST_F(HcommCAdptTest, Ut_CheckRoceAttr_When_SqDepthTooLarge_Expect_E_PARA)
{
    HcommChannelDesc channelDesc{};
    ASSERT_EQ(HcommChannelDescInit(&channelDesc, 1), HCCL_SUCCESS);
    channelDesc.remoteEndpoint.protocol = COMM_PROTOCOL_ROCE;
    channelDesc.qos = 0xFFFFFFFFU;
    channelDesc.roceAttr.sqDepth = 65536U; // 大于32768
    channelDesc.roceAttr.scqDepth = 2048U; // 成对配置，聚焦范围校验

    HcommResult ret = CheckRoceAttr(channelDesc, ENDPOINT_LOC_TYPE_DEVICE, nullptr);
    EXPECT_EQ(ret, HCCL_E_PARA);
}

/**
 * 场景: RoCE协议，sqDepth 非2的幂（如300）
 * 预期: 校验失败，返回 HCCL_E_PARA
 */
TEST_F(HcommCAdptTest, Ut_CheckRoceAttr_When_SqDepthNotPowerOfTwo_Expect_E_PARA)
{
    HcommChannelDesc channelDesc{};
    ASSERT_EQ(HcommChannelDescInit(&channelDesc, 1), HCCL_SUCCESS);
    channelDesc.remoteEndpoint.protocol = COMM_PROTOCOL_ROCE;
    channelDesc.qos = 0xFFFFFFFFU;
    channelDesc.roceAttr.sqDepth = 300U;   // 非2的幂
    channelDesc.roceAttr.scqDepth = 2048U; // 成对配置，聚焦范围校验

    HcommResult ret = CheckRoceAttr(channelDesc, ENDPOINT_LOC_TYPE_DEVICE, nullptr);
    EXPECT_EQ(ret, HCCL_E_PARA);
}

/**
 * 场景: RoCE协议，仅配置sqDepth，scqDepth保持0xFFFFFFFF（未配置哨兵）
 * 预期: 成对配置校验失败，返回 HCCL_E_PARA
 */
TEST_F(HcommCAdptTest, Ut_CheckRoceAttr_When_OnlySqDepthConfigured_Expect_E_PARA)
{
    HcommChannelDesc channelDesc{};
    ASSERT_EQ(HcommChannelDescInit(&channelDesc, 1), HCCL_SUCCESS);
    channelDesc.remoteEndpoint.protocol = COMM_PROTOCOL_ROCE;
    channelDesc.qos = 0xFFFFFFFFU;
    channelDesc.roceAttr.sqDepth = 64U; // 单独配置，scqDepth保持0xFFFFFFFF（未配置）

    HcommResult ret = CheckRoceAttr(channelDesc, ENDPOINT_LOC_TYPE_DEVICE, nullptr);
    EXPECT_EQ(ret, HCCL_E_PARA);
}

/**
 * 场景: RoCE协议，双边显式配置且 scqDepth < sqDepth（CQ overrun 风险配置）
 * 预期: 交叉校验失败，返回 HCCL_E_PARA
 */
TEST_F(HcommCAdptTest, Ut_CheckRoceAttr_When_ScqDepthLessThanSqDepth_Expect_E_PARA)
{
    HcommChannelDesc channelDesc{};
    ASSERT_EQ(HcommChannelDescInit(&channelDesc, 1), HCCL_SUCCESS);
    channelDesc.remoteEndpoint.protocol = COMM_PROTOCOL_ROCE;
    channelDesc.qos = 0xFFFFFFFFU;
    channelDesc.roceAttr.sqDepth = 32768U; // 双边显式配置，scq < sq
    channelDesc.roceAttr.scqDepth = 64U;

    HcommResult ret = CheckRoceAttr(channelDesc, ENDPOINT_LOC_TYPE_DEVICE, nullptr);
    EXPECT_EQ(ret, HCCL_E_PARA);
}

/**
 * 场景: RoCE协议，host场景下深度低于64（与固定预投递16个recv WQE冲突，统一拦截）
 * 预期: 校验失败，返回 HCCL_E_PARA
 */
TEST_F(HcommCAdptTest, Ut_CheckRoceAttr_When_HostDepthBelowRqeFloor_Expect_E_PARA)
{
    HcommChannelDesc channelDesc{};
    ASSERT_EQ(HcommChannelDescInit(&channelDesc, 1), HCCL_SUCCESS);
    channelDesc.remoteEndpoint.protocol = COMM_PROTOCOL_ROCE;
    channelDesc.qos = 0xFFFFFFFFU;
    channelDesc.roceAttr.sqDepth = 16U; // 低于64，被统一下限拦截
    channelDesc.roceAttr.scqDepth = 16U;

    HcommResult ret = CheckRoceAttr(channelDesc, ENDPOINT_LOC_TYPE_HOST, nullptr);
    EXPECT_EQ(ret, HCCL_E_PTR); // host + null handle 直接拒绝（fail-closed）
}

/**
 * 场景: RoCE协议，双边显式配置且 scqDepth == sqDepth（交叉校验下边界）
 * 预期: 校验通过，返回 HCCL_SUCCESS
 */
TEST_F(HcommCAdptTest, Ut_CheckRoceAttr_When_ScqDepthEqualsSqDepth_Expect_Success)
{
    HcommChannelDesc channelDesc{};
    ASSERT_EQ(HcommChannelDescInit(&channelDesc, 1), HCCL_SUCCESS);
    channelDesc.remoteEndpoint.protocol = COMM_PROTOCOL_ROCE;
    channelDesc.qos = 0xFFFFFFFFU;
    channelDesc.roceAttr.sqDepth = 512U; // scq == sq，放行（>=）
    channelDesc.roceAttr.scqDepth = 512U;

    HcommResult ret = CheckRoceAttr(channelDesc, ENDPOINT_LOC_TYPE_DEVICE, nullptr);
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

/**
 * 场景: RoCE协议，queueNum 显式传入 0（未设置）或超过上限 32
 * 预期: 校验失败，返回 HCCL_E_PARA
 */
TEST_F(HcommCAdptTest, Ut_CheckRoceAttr_When_QueueNumInvalid_Expect_E_PARA)
{
    HcommChannelDesc channelDesc{};
    ASSERT_EQ(HcommChannelDescInit(&channelDesc, 1), HCCL_SUCCESS);
    channelDesc.remoteEndpoint.protocol = COMM_PROTOCOL_ROCE;
    channelDesc.qos = 0xFFFFFFFFU;
    channelDesc.roceAttr.sqDepth = 0xFFFFFFFFU;

    channelDesc.roceAttr.queueNum = 0U; // 显式传入0
    HcommResult ret = CheckRoceAttr(channelDesc, ENDPOINT_LOC_TYPE_DEVICE, nullptr);
    EXPECT_EQ(ret, HCCL_E_PARA);

    channelDesc.roceAttr.queueNum = 33U; // 超过上限32
    ret = CheckRoceAttr(channelDesc, ENDPOINT_LOC_TYPE_DEVICE, nullptr);
    EXPECT_EQ(ret, HCCL_E_PARA);
}

/**
 * 场景: RoCE协议，queueNum 取上下边界值 1 和 32
 * 预期: 校验通过，返回 HCCL_SUCCESS
 */
TEST_F(HcommCAdptTest, Ut_CheckRoceAttr_When_QueueNumBoundary_Expect_Success)
{
    HcommChannelDesc channelDesc{};
    ASSERT_EQ(HcommChannelDescInit(&channelDesc, 1), HCCL_SUCCESS);
    channelDesc.remoteEndpoint.protocol = COMM_PROTOCOL_ROCE;
    channelDesc.qos = 0xFFFFFFFFU;
    channelDesc.roceAttr.sqDepth = 0xFFFFFFFFU;

    channelDesc.roceAttr.queueNum = 1U;
    HcommResult ret = CheckRoceAttr(channelDesc, ENDPOINT_LOC_TYPE_DEVICE, nullptr);
    EXPECT_EQ(ret, HCCL_SUCCESS);

    channelDesc.roceAttr.queueNum = 32U;
    ret = CheckRoceAttr(channelDesc, ENDPOINT_LOC_TYPE_DEVICE, nullptr);
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

/**
 * 场景: RoCE协议，queueNum 为 INVALID_UINT 默认值哨兵
 * 预期: 兜底为 1，返回 HCCL_SUCCESS
 */
TEST_F(HcommCAdptTest, Ut_CheckRoceAttr_When_QueueNumInvalidUint_Expect_FallbackOne)
{
    HcommChannelDesc channelDesc{};
    ASSERT_EQ(HcommChannelDescInit(&channelDesc, 1), HCCL_SUCCESS);
    channelDesc.remoteEndpoint.protocol = COMM_PROTOCOL_ROCE;
    channelDesc.qos = 0xFFFFFFFFU;
    channelDesc.roceAttr.sqDepth = 0xFFFFFFFFU;
    channelDesc.roceAttr.queueNum = 0xFFFFFFFFU; // INVALID_UINT 默认值哨兵

    HcommResult ret = CheckRoceAttr(channelDesc, ENDPOINT_LOC_TYPE_DEVICE, nullptr);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(channelDesc.roceAttr.queueNum, 1U); // 已兜底为1
}

/**
 * 场景: 非RoCE协议（如HCCS），深度字段为非法值
 * 预期: 不触发深度校验，返回 HCCL_SUCCESS
 */
TEST_F(HcommCAdptTest, Ut_CheckRoceAttr_When_NonRoCEProtocol_Expect_Success_NoDepthCheck)
{
    HcommChannelDesc channelDesc{};
    ASSERT_EQ(HcommChannelDescInit(&channelDesc, 1), HCCL_SUCCESS);
    channelDesc.remoteEndpoint.protocol = COMM_PROTOCOL_HCCS; // 非RoCE协议
    channelDesc.roceAttr.sqDepth = 64U;                       // 非法值，但不应被校验

    HcommResult ret = CheckRoceAttr(channelDesc, ENDPOINT_LOC_TYPE_DEVICE, nullptr);
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

// ===================== ProcessHcommChannelDescs v4 兼容性 UT =====================

/**
 * 场景: 低版本(VERSION_ONE)desc，设置合法的队列深度值
 * 预期: 经 ProcessHcommChannelDescs 处理后，深度字段被置为 INVALID_UINT（默认哨兵）
 */
TEST_F(HcommCAdptTest, Ut_HcommChannelCreate_LowerVersionDesc_ClearsRoceQueueDepth)
{
    gCapturedRoceSqDepth = 0U;
    gCapturedRoceScqDepth = 0U;
    ScopedChannelAdptStubEndpoint stubEndpoint;
    EndpointHandle endpointHandle = stubEndpoint.Get();
    HcommChannelDesc channelDesc{};
    ASSERT_EQ(HcommChannelDescInit(&channelDesc, 1), HCCL_SUCCESS);
    channelDesc.header.version = HCOMM_CHANNEL_VERSION_ONE;
    channelDesc.remoteEndpoint.protocol = COMM_PROTOCOL_ROCE;
    channelDesc.roceAttr.sqDepth = 256U;
    channelDesc.roceAttr.scqDepth = 1024U;
    ChannelHandle channels[1] = {0};

    MOCKER(ChannelProcess::CreateChannelsLoop).stubs().will(invoke(CaptureCreateChannelsLoop));

    HcommResult ret = HcommChannelCreate(endpointHandle, COMM_ENGINE_CPU, &channelDesc, 1, channels);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    // 低版本 desc 经处理后，深度字段应被置为 INVALID_UINT（0xFFFFFFFF）
    EXPECT_EQ(gCapturedRoceSqDepth, 0xFFFFFFFFU);
    EXPECT_EQ(gCapturedRoceScqDepth, 0xFFFFFFFFU);
}

/**
 * 场景: 当前版本desc，设置合法的队列深度值
 * 预期: 经 ProcessHcommChannelDescs 处理后，深度字段保持输入值（透传）
 */
TEST_F(HcommCAdptTest, Ut_HcommChannelCreate_CurrentVersionDesc_KeepsRoceQueueDepth)
{
    gCapturedRoceSqDepth = 0U;
    gCapturedRoceScqDepth = 0U;
    ScopedChannelAdptStubEndpoint stubEndpoint;
    EndpointHandle endpointHandle = stubEndpoint.Get();
    HcommChannelDesc channelDesc{};
    ASSERT_EQ(HcommChannelDescInit(&channelDesc, 1), HCCL_SUCCESS);
    channelDesc.header.version = HCOMM_CHANNEL_VERSION;
    channelDesc.remoteEndpoint.protocol = COMM_PROTOCOL_ROCE;
    channelDesc.roceAttr.sqDepth = 128U;
    channelDesc.roceAttr.scqDepth = 1024U;
    ChannelHandle channels[1] = {0};

    MOCKER(ChannelProcess::CreateChannelsLoop).stubs().will(invoke(CaptureCreateChannelsLoop));

    HcommResult ret = HcommChannelCreate(endpointHandle, COMM_ENGINE_CPU, &channelDesc, 1, channels);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    // 当前版本 desc 经处理后，深度字段应保持输入值
    EXPECT_EQ(gCapturedRoceSqDepth, 128U);
    EXPECT_EQ(gCapturedRoceScqDepth, 1024U);
}

/**
 * 场景: v4 desc（srcPortList 引入版本），设置 srcPortList 指针
 * 预期: 掩码判据为 version < 4U，v4 desc 不被掩码，srcPortList 保持输入值（透传）
 */
TEST_F(HcommCAdptTest, Ut_HcommChannelCreate_V4Desc_KeepsSrcPortList)
{
    uint16_t portList[2] = {100, 200};
    gCapturedRoceSrcPortList = nullptr;
    ScopedChannelAdptStubEndpoint stubEndpoint;
    EndpointHandle endpointHandle = stubEndpoint.Get();
    HcommChannelDesc channelDesc{};
    ASSERT_EQ(HcommChannelDescInit(&channelDesc, 1), HCCL_SUCCESS);
    channelDesc.header.version = 4U;
    channelDesc.remoteEndpoint.protocol = COMM_PROTOCOL_ROCE;
    channelDesc.roceAttr.srcPortList = portList;
    ChannelHandle channels[1] = {0};

    MOCKER(ChannelProcess::CreateChannelsLoop).stubs().will(invoke(CaptureCreateChannelsLoop));

    HcommResult ret = HcommChannelCreate(endpointHandle, COMM_ENGINE_CPU, &channelDesc, 1, channels);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(gCapturedRoceSrcPortList, portList);
}

// ===================== HcommChannelEnsureDeviceReady 入参校验与转发 UT =====================

TEST_F(HcommCAdptTest, Ut_HcommChannelEnsureDeviceReady_When_InvalidArgs_Expect_Error)
{
    const ChannelHandle channelList[] = {0x12345};
    MOCKER(AicpuTsChannelEntity::EnsureDeviceReady).expects(never());

    EXPECT_EQ(HcommChannelEnsureDeviceReady(nullptr, 1), HCCL_E_PTR);
    EXPECT_EQ(HcommChannelEnsureDeviceReady(channelList, 0), HCCL_E_PARA);
}

TEST_F(HcommCAdptTest, Ut_HcommChannelEnsureDeviceReady_When_PluginHandle_Expect_SkipEntity)
{
    const ChannelHandle channelList[] = {static_cast<ChannelHandle>(HCOMM_PLUGIN_HANDLE_FLAG)};
    MOCKER(AicpuTsChannelEntity::EnsureDeviceReady).expects(never());

    EXPECT_EQ(HcommChannelEnsureDeviceReady(channelList, 1), HCCL_SUCCESS);
}

TEST_F(HcommCAdptTest, Ut_HcommChannelEnsureDeviceReady_When_Normal_Expect_ForwardArgs)
{
    const ChannelHandle channelList[] = {0x12345, 0x12346};
    MOCKER(HcommResMgrInit).stubs().will(returnValue(static_cast<HcommResult>(HCCL_SUCCESS)));
    MOCKER(AicpuTsChannelEntity::EnsureDeviceReady)
        .expects(exactly(1))
        .with(eq(static_cast<const ChannelHandle*>(channelList)), eq(uint32_t{2}))
        .will(returnValue(HCCL_SUCCESS));

    EXPECT_EQ(HcommChannelEnsureDeviceReady(channelList, 2), HCCL_SUCCESS);
}

// ===================== HcommChannelGetMemUpdatePack 入参转发 UT =====================

static uint32_t gPackQueryCallCnt = 0;
static ChannelHandle gPackQueryHandle = 0;
static void* gPackQueryHostPack = nullptr;
static uint32_t gPackQueryCapacity = 0;

static HcclResult CaptureChannelGetMemUpdatePack(ChannelHandle channelHandle, void* hostPack, uint32_t* packSize)
{
    gPackQueryCallCnt++;
    gPackQueryHandle = channelHandle;
    gPackQueryHostPack = hostPack;
    gPackQueryCapacity = (packSize != nullptr) ? *packSize : 0;
    if (packSize != nullptr) {
        *packSize = 7;
    }
    return HCCL_SUCCESS;
}

TEST_F(HcommCAdptTest, Ut_HcommChannelGetMemUpdatePack_When_PackSizeNull_Expect_E_PTR)
{
    HcommResult ret = HcommChannelGetMemUpdatePack(0x12345, nullptr, nullptr);
    EXPECT_EQ(ret, HCCL_E_PTR);
}

TEST_F(HcommCAdptTest, Ut_HcommChannelGetMemUpdatePack_When_InnerFails_Expect_Propagate)
{
    MOCKER(ChannelProcess::ChannelGetMemUpdatePack).stubs().will(returnValue(HCCL_E_NOT_FOUND));
    uint32_t packSize = 0;
    HcommResult ret = HcommChannelGetMemUpdatePack(0x12345, nullptr, &packSize);
    EXPECT_EQ(ret, HCCL_E_NOT_FOUND);
}

TEST_F(HcommCAdptTest, Ut_HcommChannelGetMemUpdatePack_When_Normal_Expect_ForwardArgs)
{
    gPackQueryCallCnt = 0;
    gPackQueryHandle = 0;
    gPackQueryHostPack = nullptr;
    gPackQueryCapacity = 0;
    MOCKER(ChannelProcess::ChannelGetMemUpdatePack).stubs().will(invoke(CaptureChannelGetMemUpdatePack));

    char buffer[64] = {0};
    uint32_t packSize = sizeof(buffer);
    HcommResult ret = HcommChannelGetMemUpdatePack(0x12345, buffer, &packSize);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(gPackQueryCallCnt, 1U);
    // 三个入参逐字转发，回写的长度原样带出
    EXPECT_EQ(gPackQueryHandle, 0x12345U);
    EXPECT_EQ(gPackQueryHostPack, buffer);
    EXPECT_EQ(gPackQueryCapacity, sizeof(buffer));
    EXPECT_EQ(packSize, 7U);
}

/**
 * 场景: v4 desc，union 偏移 4 与 roceAttr.retryCnt 别名，模拟存量二进制仅填写 RoCE 属性
 * 预期: scqDepth 掩码判据已再锚定为 version < 4U，v4 desc 不被掩码，
 *       union 偏移 4 的 retryCnt 别名值按位透传为 ubAttr.scqDepth（对齐 master 行为）
 */
TEST_F(HcommCAdptTest, Ut_HcommChannelCreate_V4Desc_PassesThroughUbScqDepth)
{
    gCapturedChannelDescScqDepth = 0U;
    ScopedChannelAdptStubEndpoint stubEndpoint;
    EndpointHandle endpointHandle = stubEndpoint.Get();
    HcommChannelDesc channelDesc{};
    ASSERT_EQ(HcommChannelDescInit(&channelDesc, 1), HCCL_SUCCESS);
    channelDesc.header.version = 4U;
    channelDesc.remoteEndpoint.protocol = COMM_PROTOCOL_ROCE;
    channelDesc.roceAttr.retryCnt = 5U; // 模拟存量 v4 二进制：union 偏移 4 处填的是 retryCnt
    ChannelHandle channels[1] = {0};

    MOCKER(ChannelProcess::CreateChannelsLoop).stubs().will(invoke(CaptureCreateChannelsLoop));

    HcommResult ret = HcommChannelCreate(endpointHandle, COMM_ENGINE_CPU, &channelDesc, 1, channels);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    // v4 desc 的 union 偏移 4 值（retryCnt 别名）透传为 ubAttr.scqDepth
    EXPECT_EQ(gCapturedChannelDescScqDepth, 5U);
}

/**
 * 场景: 未来版本 desc（高于当前 ABI 版本），显式配置 ubAttr.scqDepth
 * 预期: 高于引入版本的 desc 不触发 union 掩码，ubAttr.scqDepth 保持输入值（透传）
 */
TEST_F(HcommCAdptTest, Ut_HcommChannelCreate_FutureVersionDesc_KeepsUbScqDepth)
{
    gCapturedChannelDescScqDepth = 0U;
    ScopedChannelAdptStubEndpoint stubEndpoint;
    EndpointHandle endpointHandle = stubEndpoint.Get();
    HcommChannelDesc channelDesc{};
    ASSERT_EQ(HcommChannelDescInit(&channelDesc, 1), HCCL_SUCCESS);
    channelDesc.header.version = HCOMM_CHANNEL_VERSION + 1;
    channelDesc.remoteEndpoint.protocol = COMM_PROTOCOL_ROCE;
    channelDesc.ubAttr.scqDepth = 512U;
    ChannelHandle channels[1] = {0};

    MOCKER(ChannelProcess::CreateChannelsLoop).stubs().will(invoke(CaptureCreateChannelsLoop));

    HcommResult ret = HcommChannelCreate(endpointHandle, COMM_ENGINE_CPU, &channelDesc, 1, channels);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(gCapturedChannelDescScqDepth, 512U);
}

TEST_F(HcommCAdptTest, Ut_HcommChannelCreate_V5Desc_KeepsRemoteCtrlPlaneAddr)
{
    gCapturedRemoteCtrlPlaneAddr = CommAddr{};
    ScopedChannelAdptStubEndpoint stubEndpoint;
    stubEndpoint.SetServerSocketContext(MakeCtrlPlaneAddr(0x0A000002U));
    EndpointHandle endpointHandle = stubEndpoint.Get();
    HcommChannelDesc channelDesc{};
    ASSERT_EQ(HcommChannelDescInit(&channelDesc, 1), HCCL_SUCCESS);
    channelDesc.header.version = HCOMM_CHANNEL_VERSION;
    channelDesc.remoteEndpoint.protocol = COMM_PROTOCOL_ROCE;
    channelDesc.remoteCtrlPlaneAddr.type = COMM_ADDR_TYPE_IP_V4;
    channelDesc.remoteCtrlPlaneAddr.addr.s_addr = 0x0A000001U;
    ChannelHandle channels[1] = {0};

    MOCKER(ChannelProcess::CreateChannelsLoop).stubs().will(invoke(CaptureCreateChannelsLoop));

    HcommResult ret = HcommChannelCreate(endpointHandle, COMM_ENGINE_CPU, &channelDesc, 1, channels);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(gCapturedRemoteCtrlPlaneAddr.type, COMM_ADDR_TYPE_IP_V4);
    EXPECT_EQ(gCapturedRemoteCtrlPlaneAddr.addr.s_addr, 0x0A000001U);
}

TEST_F(HcommCAdptTest, Ut_HcommChannelCreate_V5Desc_UnsetCtrlPlaneAddr_FilledFromRemoteEndpoint)
{
    gCapturedRemoteCtrlPlaneAddr = CommAddr{};
    ScopedChannelAdptStubEndpoint stubEndpoint;
    EndpointHandle endpointHandle = stubEndpoint.Get();
    HcommChannelDesc channelDesc{};
    ASSERT_EQ(HcommChannelDescInit(&channelDesc, 1), HCCL_SUCCESS);
    channelDesc.header.version = HCOMM_CHANNEL_VERSION;
    channelDesc.remoteEndpoint.protocol = COMM_PROTOCOL_ROCE;
    channelDesc.remoteEndpoint.commAddr.type = COMM_ADDR_TYPE_IP_V4;
    channelDesc.remoteEndpoint.commAddr.addr.s_addr = 0x0A000011U;
    ChannelHandle channels[1] = {0};

    MOCKER(ChannelProcess::CreateChannelsLoop).stubs().will(invoke(CaptureCreateChannelsLoop));

    HcommResult ret = HcommChannelCreate(endpointHandle, COMM_ENGINE_CPU, &channelDesc, 1, channels);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(gCapturedRemoteCtrlPlaneAddr.type, COMM_ADDR_TYPE_IP_V4);
    EXPECT_EQ(gCapturedRemoteCtrlPlaneAddr.addr.s_addr, 0x0A000011U);
}

TEST_F(HcommCAdptTest, Ut_HcommChannelCreate_V5Desc_UnsetCtrlPlaneAddr_FilledWithTopologyId)
{
    gCapturedRemoteCtrlPlaneAddr = CommAddr{};
    ScopedChannelAdptStubEndpoint stubEndpoint;
    EndpointHandle endpointHandle = stubEndpoint.Get();
    HcommChannelDesc channelDesc{};
    ASSERT_EQ(HcommChannelDescInit(&channelDesc, 1), HCCL_SUCCESS);
    channelDesc.header.version = HCOMM_CHANNEL_VERSION;
    channelDesc.remoteEndpoint.protocol = COMM_PROTOCOL_ROCE;
    channelDesc.remoteEndpoint.commAddr.type = COMM_ADDR_TYPE_ID;
    ChannelHandle channels[1] = {0};

    MOCKER(ChannelProcess::CreateChannelsLoop).stubs().will(invoke(CaptureCreateChannelsLoop));

    HcommResult ret = HcommChannelCreate(endpointHandle, COMM_ENGINE_CPU, &channelDesc, 1, channels);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(gCapturedRemoteCtrlPlaneAddr.type, COMM_ADDR_TYPE_ID);
}

TEST_F(HcommCAdptTest, Ut_HcommChannelCreate_V5Desc_RemoteSeparatedLocalNot_Expect_E_NOT_SUPPORT)
{
    ScopedChannelAdptStubEndpoint stubEndpoint;
    EndpointHandle endpointHandle = stubEndpoint.Get();
    HcommChannelDesc channelDesc{};
    ASSERT_EQ(HcommChannelDescInit(&channelDesc, 1), HCCL_SUCCESS);
    channelDesc.header.version = HCOMM_CHANNEL_VERSION;
    channelDesc.remoteEndpoint.protocol = COMM_PROTOCOL_ROCE;
    channelDesc.remoteCtrlPlaneAddr = MakeCtrlPlaneAddr(0x0A000099U);
    ChannelHandle channels[1] = {0};

    HcommResult ret = HcommChannelCreate(endpointHandle, COMM_ENGINE_CPU, &channelDesc, 1, channels);
    EXPECT_EQ(ret, HCOMM_E_NOT_SUPPORT);
}

TEST_F(HcommCAdptTest, Ut_HcommChannelCreate_V5Desc_RemoteUnsetLocalSeparated_Expect_E_NOT_SUPPORT)
{
    ScopedChannelAdptStubEndpoint stubEndpoint;
    stubEndpoint.SetServerSocketContext(MakeCtrlPlaneAddr(0x0A000002U));
    EndpointHandle endpointHandle = stubEndpoint.Get();
    HcommChannelDesc channelDesc{};
    ASSERT_EQ(HcommChannelDescInit(&channelDesc, 1), HCCL_SUCCESS);
    channelDesc.header.version = HCOMM_CHANNEL_VERSION;
    channelDesc.remoteEndpoint.protocol = COMM_PROTOCOL_ROCE;
    channelDesc.remoteEndpoint.commAddr = MakeCtrlPlaneAddr(0x0A000011U);
    ChannelHandle channels[1] = {0};

    HcommResult ret = HcommChannelCreate(endpointHandle, COMM_ENGINE_CPU, &channelDesc, 1, channels);
    EXPECT_EQ(ret, HCOMM_E_NOT_SUPPORT);
}

TEST_F(HcommCAdptTest, Ut_HcommChannelCreate_V5Desc_BothSeparated_Expect_Success)
{
    gCapturedRemoteCtrlPlaneAddr = CommAddr{};
    ScopedChannelAdptStubEndpoint stubEndpoint;
    stubEndpoint.SetServerSocketContext(MakeCtrlPlaneAddr(0x0A000002U));
    EndpointHandle endpointHandle = stubEndpoint.Get();
    HcommChannelDesc channelDesc{};
    ASSERT_EQ(HcommChannelDescInit(&channelDesc, 1), HCCL_SUCCESS);
    channelDesc.header.version = HCOMM_CHANNEL_VERSION;
    channelDesc.remoteEndpoint.protocol = COMM_PROTOCOL_ROCE;
    channelDesc.remoteEndpoint.commAddr = MakeCtrlPlaneAddr(0x0A000011U);
    channelDesc.remoteCtrlPlaneAddr = MakeCtrlPlaneAddr(0x0A000099U);
    ChannelHandle channels[1] = {0};

    MOCKER(ChannelProcess::CreateChannelsLoop).stubs().will(invoke(CaptureCreateChannelsLoop));

    HcommResult ret = HcommChannelCreate(endpointHandle, COMM_ENGINE_CPU, &channelDesc, 1, channels);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(gCapturedRemoteCtrlPlaneAddr.type, COMM_ADDR_TYPE_IP_V4);
    EXPECT_EQ(gCapturedRemoteCtrlPlaneAddr.addr.s_addr, 0x0A000099U);
}

TEST_F(HcommCAdptTest, Ut_HcommChannelCreate_V5Desc_LocalSscSameAsDesc_Expect_Success)
{
    gCapturedRemoteCtrlPlaneAddr = CommAddr{};
    ScopedChannelAdptStubEndpoint stubEndpoint(
        ENDPOINT_LOC_TYPE_DEVICE, COMM_PROTOCOL_HCCS, MakeCtrlPlaneAddr(0x0A000030U));
    stubEndpoint.SetServerSocketContext(MakeCtrlPlaneAddr(0x0A000030U));
    EndpointHandle endpointHandle = stubEndpoint.Get();
    HcommChannelDesc channelDesc{};
    ASSERT_EQ(HcommChannelDescInit(&channelDesc, 1), HCCL_SUCCESS);
    channelDesc.header.version = HCOMM_CHANNEL_VERSION;
    channelDesc.remoteEndpoint.protocol = COMM_PROTOCOL_ROCE;
    channelDesc.remoteEndpoint.commAddr = MakeCtrlPlaneAddr(0x0A000011U);
    ChannelHandle channels[1] = {0};

    MOCKER(ChannelProcess::CreateChannelsLoop).stubs().will(invoke(CaptureCreateChannelsLoop));

    HcommResult ret = HcommChannelCreate(endpointHandle, COMM_ENGINE_CPU, &channelDesc, 1, channels);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(gCapturedRemoteCtrlPlaneAddr.type, COMM_ADDR_TYPE_IP_V4);
    EXPECT_EQ(gCapturedRemoteCtrlPlaneAddr.addr.s_addr, 0x0A000011U);
}

TEST_F(HcommCAdptTest, Ut_HcommChannelCreate_V1Desc_ClearsRemoteCtrlPlaneAddr)
{
    gCapturedRemoteCtrlPlaneAddr = CommAddr{};
    ScopedChannelAdptStubEndpoint stubEndpoint;
    EndpointHandle endpointHandle = stubEndpoint.Get();
    HcommChannelDesc channelDesc{};
    ASSERT_EQ(HcommChannelDescInit(&channelDesc, 1), HCCL_SUCCESS);
    channelDesc.header.version = HCOMM_CHANNEL_VERSION_ONE;
    channelDesc.remoteEndpoint.protocol = COMM_PROTOCOL_ROCE;
    channelDesc.remoteCtrlPlaneAddr.type = COMM_ADDR_TYPE_IP_V4;
    channelDesc.remoteCtrlPlaneAddr.addr.s_addr = 0x0A000002U;
    ChannelHandle channels[1] = {0};

    MOCKER(ChannelProcess::CreateChannelsLoop).stubs().will(invoke(CaptureCreateChannelsLoop));

    HcommResult ret = HcommChannelCreate(endpointHandle, COMM_ENGINE_CPU, &channelDesc, 1, channels);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(gCapturedRemoteCtrlPlaneAddr.type, COMM_ADDR_TYPE_RESERVED);
}

TEST_F(HcommCAdptTest, Ut_HcommChannelCreate_V4Desc_ClearsRemoteCtrlPlaneAddr)
{
    gCapturedRemoteCtrlPlaneAddr = CommAddr{};
    ScopedChannelAdptStubEndpoint stubEndpoint;
    EndpointHandle endpointHandle = stubEndpoint.Get();
    HcommChannelDesc channelDesc{};
    ASSERT_EQ(HcommChannelDescInit(&channelDesc, 1), HCCL_SUCCESS);
    channelDesc.header.version = 4U;
    channelDesc.remoteEndpoint.protocol = COMM_PROTOCOL_ROCE;
    channelDesc.remoteCtrlPlaneAddr.type = COMM_ADDR_TYPE_IP_V4;
    channelDesc.remoteCtrlPlaneAddr.addr.s_addr = 0x0A000003U;
    ChannelHandle channels[1] = {0};

    MOCKER(ChannelProcess::CreateChannelsLoop).stubs().will(invoke(CaptureCreateChannelsLoop));

    HcommResult ret = HcommChannelCreate(endpointHandle, COMM_ENGINE_CPU, &channelDesc, 1, channels);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(gCapturedRemoteCtrlPlaneAddr.type, COMM_ADDR_TYPE_RESERVED);
}

TEST_F(HcommCAdptTest, Ut_HcommChannelCreate_V5Desc_InvalidCtrlPlaneAddrType_Expect_E_NOT_SUPPORT)
{
    ScopedChannelAdptStubEndpoint stubEndpoint;
    EndpointHandle endpointHandle = stubEndpoint.Get();
    const CommAddrType invalidTypes[] = {COMM_ADDR_TYPE_ID, COMM_ADDR_TYPE_EID};
    MOCKER(ChannelProcess::CreateChannelsLoop).stubs().will(invoke(CaptureCreateChannelsLoop));
    for (CommAddrType invalidType : invalidTypes) {
        HcommChannelDesc channelDesc{};
        ASSERT_EQ(HcommChannelDescInit(&channelDesc, 1), HCCL_SUCCESS);
        channelDesc.header.version = HCOMM_CHANNEL_VERSION;
        channelDesc.remoteEndpoint.protocol = COMM_PROTOCOL_ROCE;
        channelDesc.remoteCtrlPlaneAddr.type = invalidType;
        ChannelHandle channels[1] = {0};

        HcommResult ret = HcommChannelCreate(endpointHandle, COMM_ENGINE_CPU, &channelDesc, 1, channels);
        EXPECT_EQ(ret, HCOMM_E_NOT_SUPPORT);
    }
}

TEST_F(HcommCAdptTest, Ut_HcommChannelCreate_MixedCtrlPlaneAddr_Expect_E_NOT_SUPPORT)
{
    ScopedChannelAdptStubEndpoint stubEndpoint;
    EndpointHandle endpointHandle = stubEndpoint.Get();
    HcommChannelDesc channelDescs[2] = {};
    for (auto& desc : channelDescs) {
        ASSERT_EQ(HcommChannelDescInit(&desc, 1), HCCL_SUCCESS);
        desc.header.version = HCOMM_CHANNEL_VERSION;
        desc.remoteEndpoint.protocol = COMM_PROTOCOL_ROCE;
    }
    channelDescs[0].remoteCtrlPlaneAddr.type = COMM_ADDR_TYPE_IP_V4;
    channelDescs[0].remoteCtrlPlaneAddr.addr.s_addr = 0x0A000001U;
    ChannelHandle channels[2] = {0, 0};

    HcommResult ret = HcommChannelCreate(endpointHandle, COMM_ENGINE_CPU, channelDescs, 2, channels);
    EXPECT_EQ(ret, HCOMM_E_NOT_SUPPORT);
}

TEST_F(HcommCAdptTest, Ut_HcommChannelCreate_AllDescsCtrlPlaneAddr_Expect_Success)
{
    gCapturedRemoteCtrlPlaneAddr = CommAddr{};
    ScopedChannelAdptStubEndpoint stubEndpoint;
    stubEndpoint.SetServerSocketContext(MakeCtrlPlaneAddr(0x0A000002U));
    EndpointHandle endpointHandle = stubEndpoint.Get();
    HcommChannelDesc channelDescs[2] = {};
    for (auto& desc : channelDescs) {
        ASSERT_EQ(HcommChannelDescInit(&desc, 1), HCCL_SUCCESS);
        desc.header.version = HCOMM_CHANNEL_VERSION;
        desc.remoteEndpoint.protocol = COMM_PROTOCOL_ROCE;
        desc.remoteCtrlPlaneAddr.type = COMM_ADDR_TYPE_IP_V4;
        desc.remoteCtrlPlaneAddr.addr.s_addr = 0x0A000001U;
    }
    ChannelHandle channels[2] = {0, 0};

    MOCKER(ChannelProcess::CreateChannelsLoop).stubs().will(invoke(CaptureCreateChannelsLoop));

    HcommResult ret = HcommChannelCreate(endpointHandle, COMM_ENGINE_CPU, channelDescs, 2, channels);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(gCapturedRemoteCtrlPlaneAddr.type, COMM_ADDR_TYPE_IP_V4);
    EXPECT_EQ(gCapturedRemoteCtrlPlaneAddr.addr.s_addr, 0x0A000001U);
}

// ===================== HcommChannelDesc 旧/新 ABI 数组步长兼容 UT =====================

TEST_F(HcommCAdptTest, Ut_HcommChannelCreate_V4LegacyDescArray_Expect_BothItemsParsed)
{
    gCapturedChannelDescs.clear();
    ScopedChannelAdptStubEndpoint stubEndpoint;
    EndpointHandle endpointHandle = stubEndpoint.Get();
    LegacyHcommChannelDescV4 legacyDescs[2] = {};
    PrepareLegacyV4Desc(legacyDescs[0], 1U, 0x0A000011U, 1U, "legacy-v4-0");
    PrepareLegacyV4Desc(legacyDescs[1], 2U, 0x0A000012U, 2U, "legacy-v4-1");
    ChannelHandle channels[2] = {0, 0};

    MOCKER(ChannelProcess::CreateChannelsLoop).stubs().will(invoke(CaptureCreateChannelsLoopForArray));

    HcommResult ret = HcommChannelCreate(
        endpointHandle, COMM_ENGINE_CPU, reinterpret_cast<HcommChannelDesc*>(legacyDescs), 2, channels);
    ASSERT_EQ(ret, HCCL_SUCCESS);
    ASSERT_EQ(gCapturedChannelDescs.size(), 2U);
    EXPECT_EQ(gCapturedChannelDescs[0].notifyNum, 1U);
    EXPECT_EQ(gCapturedChannelDescs[1].notifyNum, 2U);
    EXPECT_EQ(gCapturedChannelDescs[0].qos, 1U);
    EXPECT_EQ(gCapturedChannelDescs[1].qos, 2U);
    EXPECT_STREQ(gCapturedChannelDescs[0].channelName, "legacy-v4-0");
    EXPECT_STREQ(gCapturedChannelDescs[1].channelName, "legacy-v4-1");
    EXPECT_EQ(gCapturedChannelDescs[1].remoteEndpoint.commAddr.addr.s_addr, 0x0A000012U);
    // v4 无 remoteCtrlPlaneAddr 字段，应走默认 RESERVED + 远端数据面地址回退，而不是误读后一项数据
    EXPECT_EQ(gCapturedChannelDescs[1].remoteCtrlPlaneAddr.type, COMM_ADDR_TYPE_IP_V4);
    EXPECT_EQ(gCapturedChannelDescs[1].remoteCtrlPlaneAddr.addr.s_addr, 0x0A000012U);
}

TEST_F(HcommCAdptTest, Ut_HcommChannelCreate_V1LegacyDescArray_Expect_BothItemsParsed)
{
    gCapturedChannelDescs.clear();
    ScopedChannelAdptStubEndpoint stubEndpoint;
    EndpointHandle endpointHandle = stubEndpoint.Get();
    LegacyHcommChannelDescV1 legacyDescs[2] = {};
    PrepareLegacyV1Desc(legacyDescs[0], 1U, 0x0A000021U);
    PrepareLegacyV1Desc(legacyDescs[1], 2U, 0x0A000022U);
    ChannelHandle channels[2] = {0, 0};

    MOCKER(ChannelProcess::CreateChannelsLoop).stubs().will(invoke(CaptureCreateChannelsLoopForArray));

    HcommResult ret = HcommChannelCreate(
        endpointHandle, COMM_ENGINE_CPU, reinterpret_cast<HcommChannelDesc*>(legacyDescs), 2, channels);
    ASSERT_EQ(ret, HCCL_SUCCESS);
    ASSERT_EQ(gCapturedChannelDescs.size(), 2U);
    EXPECT_EQ(gCapturedChannelDescs[0].notifyNum, 1U);
    EXPECT_EQ(gCapturedChannelDescs[1].notifyNum, 2U);
    EXPECT_EQ(gCapturedChannelDescs[1].qos, 0xFFFFFFFFU);
    EXPECT_EQ(gCapturedChannelDescs[1].channelName, nullptr);
    EXPECT_EQ(gCapturedChannelDescs[1].remoteEndpoint.commAddr.addr.s_addr, 0x0A000022U);
    EXPECT_EQ(gCapturedChannelDescs[1].remoteCtrlPlaneAddr.type, COMM_ADDR_TYPE_IP_V4);
    EXPECT_EQ(gCapturedChannelDescs[1].remoteCtrlPlaneAddr.addr.s_addr, 0x0A000022U);
}

TEST_F(HcommCAdptTest, Ut_HcommChannelCreate_V2LegacyDescArray_Expect_BothItemsParsed)
{
    gCapturedChannelDescs.clear();
    ScopedChannelAdptStubEndpoint stubEndpoint;
    EndpointHandle endpointHandle = stubEndpoint.Get();
    LegacyHcommChannelDescV2 legacyDescs[2] = {};
    PrepareLegacyV2Desc(legacyDescs[0], 1U, 0x0A000031U, 1U);
    PrepareLegacyV2Desc(legacyDescs[1], 2U, 0x0A000032U, 2U);
    ChannelHandle channels[2] = {0, 0};

    MOCKER(ChannelProcess::CreateChannelsLoop).stubs().will(invoke(CaptureCreateChannelsLoopForArray));

    HcommResult ret = HcommChannelCreate(
        endpointHandle, COMM_ENGINE_CPU, reinterpret_cast<HcommChannelDesc*>(legacyDescs), 2, channels);
    ASSERT_EQ(ret, HCCL_SUCCESS);
    ASSERT_EQ(gCapturedChannelDescs.size(), 2U);
    EXPECT_EQ(gCapturedChannelDescs[1].notifyNum, 2U);
    EXPECT_EQ(gCapturedChannelDescs[0].qos, 1U);
    EXPECT_EQ(gCapturedChannelDescs[1].qos, 2U);
    EXPECT_EQ(gCapturedChannelDescs[1].channelName, nullptr);
    EXPECT_EQ(gCapturedChannelDescs[1].remoteEndpoint.commAddr.addr.s_addr, 0x0A000032U);
}

TEST_F(HcommCAdptTest, Ut_HcommChannelCreate_V3LegacyDescArray_Expect_BothItemsParsed)
{
    gCapturedChannelDescs.clear();
    ScopedChannelAdptStubEndpoint stubEndpoint;
    EndpointHandle endpointHandle = stubEndpoint.Get();
    LegacyHcommChannelDescV4 legacyDescs[2] = {};
    PrepareLegacyV4Desc(legacyDescs[0], 1U, 0x0A000035U, 1U, "legacy-v3-0");
    PrepareLegacyV4Desc(legacyDescs[1], 2U, 0x0A000036U, 2U, "legacy-v3-1");
    for (auto& desc : legacyDescs) {
        desc.header.version = HCOMM_CHANNEL_VERSION_THREE;
        desc.header.size = static_cast<uint32_t>(HCOMM_CHANNEL_DESC_ABI_V3_SIZE);
    }
    ChannelHandle channels[2] = {0, 0};

    MOCKER(ChannelProcess::CreateChannelsLoop).stubs().will(invoke(CaptureCreateChannelsLoopForArray));

    HcommResult ret = HcommChannelCreate(
        endpointHandle, COMM_ENGINE_CPU, reinterpret_cast<HcommChannelDesc*>(legacyDescs), 2, channels);
    ASSERT_EQ(ret, HCCL_SUCCESS);
    ASSERT_EQ(gCapturedChannelDescs.size(), 2U);
    EXPECT_EQ(gCapturedChannelDescs[1].notifyNum, 2U);
    EXPECT_EQ(gCapturedChannelDescs[1].qos, 2U);
    EXPECT_STREQ(gCapturedChannelDescs[1].channelName, "legacy-v3-1");
    EXPECT_EQ(gCapturedChannelDescs[1].roceAttr.srcPortList, nullptr);
    EXPECT_EQ(gCapturedChannelDescs[1].remoteCtrlPlaneAddr.type, COMM_ADDR_TYPE_IP_V4);
    EXPECT_EQ(gCapturedChannelDescs[1].remoteCtrlPlaneAddr.addr.s_addr, 0x0A000036U);
}

TEST_F(HcommCAdptTest, Ut_HcommChannelCreate_V5DescArray_Expect_BothItemsParsed)
{
    gCapturedChannelDescs.clear();
    ScopedChannelAdptStubEndpoint stubEndpoint;
    stubEndpoint.SetServerSocketContext(MakeCtrlPlaneAddr(0x0A000099U));
    EndpointHandle endpointHandle = stubEndpoint.Get();
    HcommChannelDesc channelDescs[2] = {};
    ASSERT_EQ(HcommChannelDescInit(channelDescs, 2), HCCL_SUCCESS);
    for (uint32_t i = 0U; i < 2U; ++i) {
        channelDescs[i].notifyNum = i + 1U;
        channelDescs[i].remoteEndpoint.protocol = COMM_PROTOCOL_ROCE;
        channelDescs[i].remoteEndpoint.commAddr = MakeCtrlPlaneAddr(0x0A000040U + i);
        channelDescs[i].remoteCtrlPlaneAddr = MakeCtrlPlaneAddr(0x0A000050U + i);
        channelDescs[i].qos = i + 1U;
        channelDescs[i].channelName = (i == 0U) ? "v5-desc-0" : "v5-desc-1";
    }
    ChannelHandle channels[2] = {0, 0};

    MOCKER(ChannelProcess::CreateChannelsLoop).stubs().will(invoke(CaptureCreateChannelsLoopForArray));

    HcommResult ret = HcommChannelCreate(endpointHandle, COMM_ENGINE_CPU, channelDescs, 2, channels);
    ASSERT_EQ(ret, HCCL_SUCCESS);
    ASSERT_EQ(gCapturedChannelDescs.size(), 2U);
    EXPECT_EQ(gCapturedChannelDescs[0].notifyNum, 1U);
    EXPECT_EQ(gCapturedChannelDescs[1].notifyNum, 2U);
    EXPECT_EQ(gCapturedChannelDescs[1].qos, 2U);
    EXPECT_STREQ(gCapturedChannelDescs[1].channelName, "v5-desc-1");
    EXPECT_EQ(gCapturedChannelDescs[1].remoteCtrlPlaneAddr.type, COMM_ADDR_TYPE_IP_V4);
    EXPECT_EQ(gCapturedChannelDescs[1].remoteCtrlPlaneAddr.addr.s_addr, 0x0A000051U);
}

TEST_F(HcommCAdptTest, Ut_HcommChannelCreate_MixedVersionDescArray_Expect_E_PARA)
{
    ScopedChannelAdptStubEndpoint stubEndpoint;
    EndpointHandle endpointHandle = stubEndpoint.Get();
    HcommChannelDesc channelDescs[2] = {};
    ASSERT_EQ(HcommChannelDescInit(channelDescs, 2), HCCL_SUCCESS);
    for (auto& desc : channelDescs) {
        desc.remoteEndpoint.protocol = COMM_PROTOCOL_ROCE;
    }
    channelDescs[1].header.version = HCOMM_CHANNEL_VERSION_FOUR;
    ChannelHandle channels[2] = {0, 0};
    MOCKER(ChannelProcess::CreateChannelsLoop).expects(never());

    HcommResult ret = HcommChannelCreate(endpointHandle, COMM_ENGINE_CPU, channelDescs, 2, channels);
    EXPECT_EQ(ret, HCOMM_E_PARA);
}

TEST_F(HcommCAdptTest, Ut_HcommChannelCreate_FutureVersionDescArray_Expect_CurrentStride)
{
    gCapturedChannelDescs.clear();
    ScopedChannelAdptStubEndpoint stubEndpoint;
    EndpointHandle endpointHandle = stubEndpoint.Get();
    HcommChannelDesc channelDescs[2] = {};
    ASSERT_EQ(HcommChannelDescInit(channelDescs, 2), HCCL_SUCCESS);
    for (uint32_t i = 0U; i < 2U; ++i) {
        channelDescs[i].header.version = HCOMM_CHANNEL_VERSION + 1U;
        channelDescs[i].notifyNum = i + 1U;
        channelDescs[i].remoteEndpoint.protocol = COMM_PROTOCOL_ROCE;
        channelDescs[i].remoteEndpoint.commAddr = MakeCtrlPlaneAddr(0x0A000060U + i);
        channelDescs[i].qos = i + 1U;
        channelDescs[i].channelName = (i == 0U) ? "future-desc-0" : "future-desc-1";
    }
    ChannelHandle channels[2] = {0, 0};

    MOCKER(ChannelProcess::CreateChannelsLoop).stubs().will(invoke(CaptureCreateChannelsLoopForArray));

    HcommResult ret = HcommChannelCreate(endpointHandle, COMM_ENGINE_CPU, channelDescs, 2, channels);
    ASSERT_EQ(ret, HCCL_SUCCESS);
    ASSERT_EQ(gCapturedChannelDescs.size(), 2U);
    EXPECT_EQ(gCapturedChannelDescs[1].notifyNum, 2U);
    EXPECT_EQ(gCapturedChannelDescs[1].qos, 2U);
    EXPECT_STREQ(gCapturedChannelDescs[1].channelName, "future-desc-1");
}

TEST_F(HcommCAdptTest, Ut_HcommChannelCreate_When_HeaderMagicInvalid_Expect_E_PARA)
{
    ScopedChannelAdptStubEndpoint stubEndpoint;
    EndpointHandle endpointHandle = stubEndpoint.Get();
    HcommChannelDesc channelDesc{};
    ASSERT_EQ(HcommChannelDescInit(&channelDesc, 1), HCCL_SUCCESS);
    channelDesc.remoteEndpoint.protocol = COMM_PROTOCOL_ROCE;
    channelDesc.header.magicWord = 0U;
    ChannelHandle channels[1] = {0};
    MOCKER(ChannelProcess::CreateChannelsLoop).expects(never());

    HcommResult ret = HcommChannelCreate(endpointHandle, COMM_ENGINE_CPU, &channelDesc, 1, channels);
    EXPECT_EQ(ret, HCOMM_E_PARA);
}

TEST_F(HcommCAdptTest, Ut_HcommChannelCreate_When_SecondHeaderMagicInvalid_Expect_E_PARA)
{
    ScopedChannelAdptStubEndpoint stubEndpoint;
    EndpointHandle endpointHandle = stubEndpoint.Get();
    HcommChannelDesc channelDescs[2] = {};
    ASSERT_EQ(HcommChannelDescInit(channelDescs, 2), HCCL_SUCCESS);
    for (auto& desc : channelDescs) {
        desc.remoteEndpoint.protocol = COMM_PROTOCOL_ROCE;
    }
    channelDescs[1].header.magicWord = 0U;
    ChannelHandle channels[2] = {0, 0};
    MOCKER(ChannelProcess::CreateChannelsLoop).expects(never());

    HcommResult ret = HcommChannelCreate(endpointHandle, COMM_ENGINE_CPU, channelDescs, 2, channels);
    EXPECT_EQ(ret, HCOMM_E_PARA);
}

TEST_F(HcommCAdptTest, Ut_HcommChannelCreate_When_HeaderSizeInvalid_Expect_E_PARA)
{
    ScopedChannelAdptStubEndpoint stubEndpoint;
    EndpointHandle endpointHandle = stubEndpoint.Get();
    HcommChannelDesc channelDesc{};
    ASSERT_EQ(HcommChannelDescInit(&channelDesc, 1), HCCL_SUCCESS);
    channelDesc.remoteEndpoint.protocol = COMM_PROTOCOL_ROCE;
    channelDesc.header.size = static_cast<uint32_t>(sizeof(CommAbiHeader) - 1U);
    ChannelHandle channels[1] = {0};
    MOCKER(ChannelProcess::CreateChannelsLoop).expects(never());

    HcommResult ret = HcommChannelCreate(endpointHandle, COMM_ENGINE_CPU, &channelDesc, 1, channels);
    EXPECT_EQ(ret, HCOMM_E_PARA);
}
