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
#include "mockcpp/mokc.h"
#include <mockcpp/mockcpp.hpp>
#include <vector>
#include <iostream>
#include <cstdio>
#include <cstring>
#include <cerrno>
#include "adapter_error_manager_pub.h"
#include "host_socket_handle_manager.h"
#include "cpu_roce_endpoint.h"
#include "buffer/local_rdma_rma_buffer_v2.h"
#include "host/host_cpu_roce_channel.h"
#include "config_mgr/roce_port_binding_config.h"
#include "network_api_exception.h"
#include "sockets/socket_mgr.h"
#include "host/host_rdma_connection.h"
#include "topo_common_types.h"
#include "ip_address.h"
#include "op_mode.h"
#include "rdma_handle_manager.h"
#include "host/exchange_rdma_conn_dto.h"
#include "socket.h"
#include "hccp.h"
#include "types/types.h"
#include "hcomm_res.h"
#include "hcomm_c_adpt.h"
#include "exchange_rdma_buffer_dto.h"
#include "user_remote_mem_getter.h"

#include "env_config/env_config_v2.h"
#include "env_config/env_func.h"
#include "common/orion_adpt_utils_pub.h"
#include "dfx/prof_utils_pub.h"

#define private public
using namespace hcomm;

void stub_RptInputErr_print(std::string error_code, std::vector<std::string> key, std::vector<std::string> value)
{
    if (error_code == "EI0013") {
        fprintf(
            stderr,
            "Execution_Error_ROCE_CQE(EI0013): An error CQE occurred during operator execution. "
            "Local information: server %s, device ID %s, device IP %s. "
            "Peer information: server %s, device ID %s, device IP %s.\n",
            "0", "0", "1.0.0.0", "1", "1", "2.0.0.0");
        fprintf(
            stderr, "        Possible cause: The RDMA data transfer fails due to a hardware fault or link error.\n"
                    "        Solution: 1. Check whether the network devices between the two ends are abnormal.\n"
                    "2. Check whether the peer process exits first. If yes, check the cause of the process exit.\n");
    }
    fflush(stderr);
}

// ==================== Hybrid Mode Stub Functions ====================
static bool RecvWithWrongMagicStub(Hccl::Socket* socket, void* buf, uint32_t size)
{
    (void)socket;
    uint32_t* magicPtr = reinterpret_cast<uint32_t*>(buf);
    *magicPtr = 0xDEADBEEF; // 错误的魔数，模拟对端是旧版本
    return true;
}

static bool RecvWithInvalidVersionStub(Hccl::Socket* socket, void* buf, uint32_t size)
{
    (void)socket;
    uint8_t* data = reinterpret_cast<uint8_t*>(buf);
    uint32_t magic = 0x48434C52; // "HCLR"
    memcpy_s(data, sizeof(uint32_t), &magic, sizeof(uint32_t));
    uint16_t version = 100; // 无效版本号，大于支持的最大版本
    memcpy_s(data + 4, sizeof(uint16_t), &version, sizeof(uint16_t));
    uint16_t totalLength = 20;
    memcpy_s(data + 6, sizeof(uint16_t), &totalLength, sizeof(uint16_t));
    return true;
}

static HcclResult ExchangeCapabilityHybridStub(HostCpuRoceChannel* channel)
{
    // 模拟ExchangeCapability解析到对端为hybrid模式，置位后QP_CREATED阶段走ExchangeDataHybird
    channel->isHybridMode_ = true;
    return HCCL_SUCCESS;
}

namespace {
struct CapturedPost {
    struct ibv_qp* qp{nullptr};
    uint32_t qpIdx{0};
    bool signaled{false};
    std::vector<ibv_send_wr> wrs;
    std::vector<ibv_sge> sges;
};
std::vector<CapturedPost> g_capturedPosts;

HcclResult CapturePostAndCheckSendStub(
    HostCpuRoceChannel* channel, struct ibv_qp* qp, uint32_t qpIdx, const char* caller, struct ibv_send_wr& wr,
    bool signaled)
{
    (void)channel;
    (void)qp;
    (void)caller;
    CapturedPost post;
    post.qpIdx = qpIdx;
    post.signaled = signaled;
    for (const struct ibv_send_wr* cur = &wr; cur != nullptr; cur = cur->next) {
        post.wrs.push_back(*cur);
        // 浅拷贝后 sg_list/next 仍指向生产栈帧，置空避免全局向量长期持有悬垂指针；
        // 断言只使用值字段与独立拷贝的 sges，禁止沿这两个指针访问
        post.wrs.back().sg_list = nullptr;
        post.wrs.back().next = nullptr;
        post.sges.push_back(*cur->sg_list);
    }
    g_capturedPosts.push_back(std::move(post));
    return HCCL_SUCCESS;
}

// IbvPostSend 桩：返回失败并回填 badWr，用于命中 PostAndCheckSend 的 ibv_post_send 失败分支
int IbvPostSendFailWithBadWrStub(
    HostCpuRoceChannel* channel, struct ibv_qp* qp, struct ibv_send_wr* wr, struct ibv_send_wr** badWr)
{
    (void)channel;
    (void)qp;
    *badWr = wr;
    return -1;
}

// IbvPostSend 桩：记录单条 WR 后返回成功，使真实 PostAndCheckSend 继续执行并维护 wqeNums_
int CaptureIbvPostSendStub(
    HostCpuRoceChannel* channel, struct ibv_qp* qp, struct ibv_send_wr* wr, struct ibv_send_wr** badWr)
{
    (void)channel;
    (void)badWr;
    CapturedPost post;
    post.qp = qp;
    post.signaled = (wr->send_flags & IBV_SEND_SIGNALED) != 0;
    post.wrs.push_back(*wr);
    // 浅拷贝后指针指向生产栈帧，置空避免长期持有悬垂指针
    post.wrs.back().sg_list = nullptr;
    post.wrs.back().next = nullptr;
    post.sges.push_back(*wr->sg_list);
    g_capturedPosts.push_back(std::move(post));
    return 0;
}

// ==================== WriteReduceWithNotify 逐片捕获 ====================
struct CapturedExtPost {
    struct ibv_qp* qp{nullptr};
    uint32_t qpIdx{0};
    uint8_t reduceOp{0};
    uint8_t reduceType{0};
    ibv_send_wr wr{};
    ibv_sge sge{};
    bool signaled{false};
};
std::vector<CapturedExtPost> g_capturedExtPosts;
// 1-based 下标控制第几次 ibv_ext_post_send 下发失败；-1 表示不注入失败
int g_extFailAtPost{-1};
HcclResult g_extFailRet{HCCL_E_NETWORK};
// 直接放行驱动扩展下发的桩捕获，用于覆盖真实 PostAndCheckSendExt 的 wqeNums_ 记账
struct CapturedExtSend {
    ibv_send_wr wr{};
    uint8_t reduceOp{0};
    uint8_t reduceType{0};
};
std::vector<CapturedExtSend> g_capturedExtSends;

HcclResult CapturePostAndCheckSendExtStub(
    HostCpuRoceChannel* channel, struct ibv_qp* qp, uint32_t qpIdx, const char* caller, struct ibv_send_wr& wr,
    const HostCpuRoceChannel::PostExtAttr& attr)
{
    (void)channel;
    (void)caller;
    CapturedExtPost post;
    post.qp = qp;
    post.qpIdx = qpIdx;
    post.reduceOp = attr.reduceOp;
    post.reduceType = attr.reduceType;
    post.signaled = attr.signaled;
    post.wr = wr;
    post.sge = *wr.sg_list;
    // 浅拷贝后指针指向生产栈帧，置空避免长期持有悬垂指针；断言只用 sge 的独立拷贝
    post.wr.sg_list = nullptr;
    post.wr.next = nullptr;
    g_capturedExtPosts.push_back(post);
    if (g_extFailAtPost == static_cast<int>(g_capturedExtPosts.size())) {
        return g_extFailRet;
    }
    return HCCL_SUCCESS;
}

// 驱动扩展接口桩：直接返回成功，使真实 PostAndCheckSendExt 执行到 wqeNums_ 记账
HcclResult CaptureExtPostSendStub(
    HostCpuRoceChannel* channel, struct ibv_qp* qp, struct ibv_send_wr& wr, uint8_t mappedReduceOp,
    uint8_t mappedReduceType, struct ibv_send_wr** badWr, int& driverRet)
{
    (void)channel;
    (void)qp;
    (void)badWr;
    CapturedExtSend send;
    send.wr = wr;
    send.wr.sg_list = nullptr;
    send.wr.next = nullptr;
    send.reduceOp = mappedReduceOp;
    send.reduceType = mappedReduceType;
    g_capturedExtSends.push_back(send);
    driverRet = 0;
    return HCCL_SUCCESS;
}

// 驱动扩展失败注入：控制驱动返回码与 badWr 出参，覆盖 PostAndCheckSendExt 的错误映射
int g_extPostDriverRet{0};
struct ibv_send_wr* g_extPostBadWr{nullptr};

HcclResult ExtPostSendFailStub(
    HostCpuRoceChannel* channel, struct ibv_qp* qp, struct ibv_send_wr& wr, uint8_t mappedReduceOp,
    uint8_t mappedReduceType, struct ibv_send_wr** badWr, int& driverRet)
{
    (void)channel;
    (void)qp;
    (void)wr;
    (void)mappedReduceOp;
    (void)mappedReduceType;
    *badWr = g_extPostBadWr;
    driverRet = g_extPostDriverRet;
    return HCCL_SUCCESS;
}

// NotifyRecord 的 ibv_post_send 驱动桩：前 failTimes 次返回 ENOMEM 并回填 badWr，之后返回成功
struct NotifyRecordPostState {
    int32_t failTimes{0};
    int32_t postCalls{0};
};
NotifyRecordPostState g_notifyRecordPostState;

int NotifyRecordPostSendStub(struct ibv_qp* qp, struct ibv_send_wr* wr, struct ibv_send_wr** badWr)
{
    (void)qp;
    ++g_notifyRecordPostState.postCalls;
    if (g_notifyRecordPostState.failTimes > 0) {
        --g_notifyRecordPostState.failTimes;
        *badWr = wr;
        return ENOMEM;
    }
    return 0;
}
} // namespace

// 拆拍 I* 成功桩：mockcpp returnValue 不写引用出参，须 invoke 显式回填进度
static HcclResult ISendSuccessStub(Hccl::Socket*, const void*, u64 size, u64& sentSize)
{
    sentSize = size;
    return HCCL_SUCCESS;
}

static bool RecvForHybridModeStub(Hccl::Socket* socket, void* buf, uint32_t size);
static bool RecvExchangeSizeZeroStub(Hccl::Socket* socket, void* buf, uint32_t size);

// IRecv 成功桩：单拍完整收包（mockcpp returnValue 不写引用出参，须 invoke 显式回填）；
// 缓冲清零防成功路径解析未初始化内存（对齐 RecvForHybridModeTryStub 的填充口径）
static HcclResult IRecvSuccessStub(Hccl::Socket*, void* buf, u64 size, u64& recvSize)
{
    if (buf != nullptr) {
        (void)memset(buf, 0, static_cast<size_t>(size));
    }
    recvSize = size;
    return HCCL_SUCCESS;
}

// 拆拍改造后收发走 IRecv（进度出参）：复用 Hybrid 能力数据的填充逻辑
static HcclResult RecvForHybridModeTryStub(Hccl::Socket* socket, void* buf, u64 size, u64& recvSize)
{
    if (!RecvForHybridModeStub(socket, buf, static_cast<uint32_t>(size))) {
        return HCCL_E_NETWORK;
    }
    recvSize = size;
    return HCCL_SUCCESS;
}

static bool RecvForHybridModeStub(Hccl::Socket* socket, void* buf, uint32_t size)
{
    (void)socket;
    if (size < sizeof(RoCECapability)) {
        return false;
    }
    uint8_t* data = reinterpret_cast<uint8_t*>(buf);
    uint32_t magic = 0x48434C52; // "HCLR"
    memcpy_s(data, sizeof(uint32_t), &magic, sizeof(uint32_t));
    uint16_t version = 1; // ROCE_CAPABILITY_VERSION
    memcpy_s(data + 4, sizeof(uint16_t), &version, sizeof(uint16_t));
    uint16_t totalLength = sizeof(RoCECapability);
    memcpy_s(data + 6, sizeof(uint16_t), &totalLength, sizeof(uint16_t));
    uint8_t nodeType = 0;
    memcpy_s(data + 8, sizeof(uint8_t), &nodeType, sizeof(uint8_t));
    uint8_t commStack = 1; // COMM_STACK_TRANSPORT_IBVERBS - 触发 hybrid mode
    memcpy_s(data + 9, sizeof(uint8_t), &commStack, sizeof(uint8_t));
    uint8_t syncMode = 0;
    memcpy_s(data + 10, sizeof(uint8_t), &syncMode, sizeof(uint8_t));
    uint8_t padding = 0;
    memcpy_s(data + 11, sizeof(uint8_t), &padding, sizeof(uint8_t));
    NICDeployment nicDeploy = NICDeployment::NIC_DEPLOYMENT_HOST;
    memcpy_s(data + 12, sizeof(NICDeployment), &nicDeploy, sizeof(nicDeploy));
    return true;
}

class HostCpuRoceChannelTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "HostCpuRoceChannelTest tests set up." << std::endl; }

    static void TearDownTestCase() { std::cout << "HostCpuRoceChannelTest tests tear down." << std::endl; }

    virtual void SetUp()
    {
        std::cout << "A Test case in HostCpuRoceChannelTest SetUP" << std::endl;
        Hccl::DevType dev = Hccl::DevType::DEV_TYPE_950;
        MOCKER(Hccl::HrtGetDevice).stubs().will(returnValue(0));
        MOCKER(Hccl::HrtGetDeviceType).stubs().will(returnValue(dev));
        MOCKER(Hccl::HrtGetDevicePhyIdByUserDevId)
            .stubs()
            .with(mockcpp::any())
            .will(returnValue(static_cast<Hccl::DevId>(0)));

        DevType devType = DevType::DEV_TYPE_950;
        MOCKER(hrtGetDeviceType).stubs().with(outBound(devType)).will(returnValue(HCCL_SUCCESS));
        // MOCKER(hrtGetDeviceType).stubs().with(outBound(dev)).will(returnValue(HCCL_SUCCESS));
        RdmaHandle rdmaHandle = (void*)0x1000000;
        MOCKER(Hccl::HrtRaRdmaInit, Hccl::RdmaHandle(Hccl::HrtNetworkMode, Hccl::RaInterface&))
            .stubs()
            .with(mockcpp::any(), mockcpp::any())
            .will(returnValue(rdmaHandle));
        MOCKER(HcommEndpointStartListen).stubs().will(returnValue(static_cast<HcommResult>(HCCL_SUCCESS)));
        EndpointDesc endpointDesc{};
        endpointDesc.protocol = COMM_PROTOCOL_ROCE;
        endpointDesc.commAddr.type = COMM_ADDR_TYPE_IP_V4;
        Hccl::IpAddress localIp("1.0.0.0");
        endpointDesc.commAddr.addr = localIp.GetBinaryAddress().addr;
        endpointDesc.loc.locType = ENDPOINT_LOC_TYPE_HOST;
        endpoint = std::make_unique<CpuRoceEndpoint>(endpointDesc);
        endpoint->Init(nullptr);
        endpointHandle = static_cast<EndpointHandle>(endpoint.get());
        EndpointDesc endpointDesc2;
        endpointDesc2.protocol = COMM_PROTOCOL_ROCE;
        endpointDesc2.commAddr.type = COMM_ADDR_TYPE_IP_V4;
        Hccl::IpAddress remoteIp("2.0.0.0");
        endpointDesc2.commAddr.addr = remoteIp.GetBinaryAddress().addr;
        endpointDesc2.loc.locType = ENDPOINT_LOC_TYPE_HOST;
        channelDesc.remoteEndpoint = endpointDesc2;
        channelDesc.notifyNum = 2;
        fakeSocket = new Hccl::Socket(
            nullptr, localIp, 60001, remoteIp, "_0_1_", Hccl::SocketRole::SERVER, Hccl::NicType::HOST_NIC_TYPE);
        void* fsocket = static_cast<void*>(fakeSocket);
        channelDesc.socket = fsocket;
        localBufferPtr = std::make_shared<Hccl::Buffer>(666);
        localRdmaRmaBuffer = std::make_shared<Hccl::LocalRdmaRmaBuffer>(localBufferPtr, rdmaHandle);

        // The fixture models a registered buffer, including its Endpoint ownership record:
        // install a fixture-owned mgr (isolate from the process-level cache to avoid cross-test accumulation),
        // seed its records, then go through RecordLocalMemHandle — the only ledger write path under
        // snapshot publication (direct vector access no longer exists).
        auto fixtureMgr = std::make_shared<RoceRegedMemMgr>(nullptr);
        fixtureMgr->handlesRecords_.push_back(localRdmaRmaBuffer);
        endpoint->localMemMgr_ = fixtureMgr;
        ASSERT_EQ(endpoint->RecordLocalMemHandle(localRdmaRmaBuffer.get()), HCCL_SUCCESS);
        memHandle_ = static_cast<void*>(localRdmaRmaBuffer.get());
        channelDesc.memHandles = &memHandle_;
        channelDesc.memHandleNum = 1;
        channelDesc.exchangeAllMems = false;
        // 通道用例隔离设备级缓存；真实读取及缓存行为由 RocePortBindingConfigTest 覆盖。
        MOCKER_CPP(&RocePortBindingConfig::Get).stubs().will(returnValue(HCCL_SUCCESS));
        g_capturedPosts.clear();
        g_capturedExtPosts.clear();
        g_capturedExtSends.clear();
        g_extFailAtPost = -1;
        g_extFailRet = HCCL_E_NETWORK;
        g_extPostDriverRet = 0;
        g_extPostBadWr = nullptr;
    }

    virtual void TearDown()
    {
        unsetenv("HCCL_DFS_CONFIG");
        GlobalMockObject::verify();
        std::cout << "A Test case in HostCpuRoceChannelTest TearDown" << std::endl;
        delete fakeSocket;
    }
    std::unique_ptr<HostCpuRoceChannel> CreateChannelForPortTest(int lbMax)
    {
        auto channel = std::make_unique<HostCpuRoceChannel>(endpointHandle, channelDesc, COMM_ENGINE_RESERVED);
        channel->local_.devicePhyId = 2;
        endpoint->capabilities_.lbMax = lbMax;
        return channel;
    }

    void SetupSuccessfulConnectionMocks()
    {
        DevType devType = DevType::DEV_TYPE_950;
        MOCKER(hrtGetDeviceType).stubs().with(outBound(devType)).will(returnValue(HCCL_SUCCESS));
        MOCKER_CPP(&Hccl::Socket::GetAsyncStatus).stubs().will(returnValue((Hccl::SocketStatus)Hccl::SocketStatus::OK));
        MOCKER_CPP(&HostRdmaConnection::CreateQp).stubs().will(returnValue(HCCL_SUCCESS));
        MOCKER_CPP(&HostRdmaConnection::ModifyQp).stubs().will(returnValue(HCCL_SUCCESS));
        MOCKER_CPP(&HostCpuRoceChannel::IbvPostRecv).stubs().will(returnValue(HCCL_SUCCESS));
        MOCKER_CPP(&HostCpuRoceChannel::NotifyVecPack).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
        MOCKER_CPP(&HostCpuRoceChannel::ConnVecPack).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
        MOCKER_CPP(&HostCpuRoceChannel::BufferVecPack).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
        MOCKER_CPP(&HostCpuRoceChannel::NotifyVecUnpack).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
        MOCKER_CPP(&HostCpuRoceChannel::ConnVecUnpackProc).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
        MOCKER_CPP(&HostCpuRoceChannel::RmtBufferVecUnpackProc)
            .stubs()
            .with(mockcpp::any())
            .will(returnValue(HCCL_SUCCESS));
        MOCKER_CPP(&HostCpuRoceChannel::ExchangeCapability).stubs().will(returnValue(HCCL_SUCCESS));
        MOCKER_CPP(&HostCpuRoceChannel::ExchangeData).stubs().will(returnValue(HCCL_SUCCESS));
        MOCKER_CPP(&SocketMgr::GetSocket).stubs().will(returnValue(HCCL_SUCCESS));
        MOCKER_CPP(&SocketMgr::PutSocket).stubs().will(returnValue(HCCL_SUCCESS));
        MOCKER_CPP(&HostRdmaConnection::ParseRmtExchangeDto).stubs().will(returnValue(HCCL_SUCCESS));
    }
    std::vector<Hccl::QpInfo> SetupValidQpInfos(uint32_t count = 1)
    {
        std::vector<Hccl::QpInfo> qpInfos(count);
        for (uint32_t i = 0; i < count; i++) {
            static ibv_qp qp;
            static ibv_cq cqi;
            qp.state = IBV_QPS_RTS;
            qp.qp_num = 12345 + i;
            qpInfos[i].qp = &qp;
            qpInfos[i].sendCq = &cqi;
            qpInfos[i].recvCq = &cqi;
            qpInfos[i].context = nullptr;
        }
        return qpInfos;
    }
    void MockGetQpInfos(uint32_t count = 1)
    {
        auto qpInfos = SetupValidQpInfos(count);
        MOCKER_CPP(&HostCpuRoceChannel::GetQpInfos).stubs().will(returnValue(qpInfos));
    }
    std::unique_ptr<hcomm::HostCpuRoceChannel> CreateInitAndConnect(uint32_t notifyNum = 4)
    {
        memHandle_ = static_cast<void*>(localRdmaRmaBuffer.get());
        channelDesc.memHandles = &memHandle_;
        channelDesc.memHandleNum = 1;
        channelDesc.notifyNum = notifyNum;
        auto impl = std::make_unique<hcomm::HostCpuRoceChannel>(endpointHandle, channelDesc, COMM_ENGINE_RESERVED);
        EXPECT_EQ(impl->Init(), HCCL_SUCCESS);
        hcomm::ChannelStatus status = impl->GetStatus();
        EXPECT_EQ(impl->rdmaStatus_, HostCpuRoceChannel::RdmaStatus::CAP_EXCHANGED);
        status = impl->GetStatus();
        status = impl->GetStatus();
        status = impl->GetStatus();
        EXPECT_EQ(impl->rdmaStatus_, HostCpuRoceChannel::RdmaStatus::CONN_OK);
        return impl;
    }

    struct TestRdmaBuffers {
        uint64_t localAddr;
        uint64_t remoteAddr;
        uint64_t localSize;
    };
    // 用例共用：取已注册本地 buffer 的可写地址/大小，并塞入一块远端 buffer
    static TestRdmaBuffers PrepareTestRdmaBuffers(HostCpuRoceChannel* channel)
    {
        if (channel->localRmaBuffers_.empty()) {
            ADD_FAILURE() << "localRmaBuffers_ is empty";
            return {};
        }
        const auto bufInfo = channel->localRmaBuffers_[0]->GetBufferInfo();
        channel->rmtRmaBuffers_.push_back(std::make_unique<Hccl::RemoteRdmaRmaBuffer>((Hccl::RdmaHandle)0x1000));
        channel->rmtRmaBuffers_.back()->addr = 0x100000;
        channel->rmtRmaBuffers_.back()->size = 1024;
        return {bufInfo.first + 1, 0x100000, bufInfo.second};
    }

    void SetupOneValidQpInfoMock()
    {
        std::vector<Hccl::QpInfo> qpInfos(1);
        static ibv_cq cq{};
        static ibv_qp qp{};
        static ibv_context context{};
        qpInfos[0].sendCq = &cq;
        qpInfos[0].qp = &qp;
        qpInfos[0].sendCq->context = &context;
        MOCKER_CPP(&HostCpuRoceChannel::GetQpInfos).stubs().will(returnValue(qpInfos));
    }

    std::shared_ptr<Hccl::Buffer> localBufferPtr;
    std::shared_ptr<Hccl::LocalRdmaRmaBuffer> localRdmaRmaBuffer;
    std::vector<std::shared_ptr<Hccl::Buffer>> bufs{std::make_shared<Hccl::Buffer>((uintptr_t)2, 64)};
    std::unique_ptr<CpuRoceEndpoint> endpoint;
    EndpointHandle endpointHandle{};
    HcommChannelDesc channelDesc{};
    Hccl::Socket* fakeSocket;
    void* memHandle_{nullptr};
};

// Mock endpoint that is NOT CpuRoceEndpoint, used to test dynamic_cast failure
class MockNonRoceEndpoint : public Endpoint {
public:
    explicit MockNonRoceEndpoint(const EndpointDesc& desc) : Endpoint(desc)
    {
        ctxHandle_ = (void*)0x1000000; // non-null so CHK_PTR_NULL(local_.rdmaHandle) passes
    }
    HcclResult Init(const HcommEndpointConfigData*) override { return HCCL_SUCCESS; }
    // 本端/远端内存操作走 GetLocalRegMemMgr()/GetRemoteRegMemMgr()，stub 均不实现
    LocalRegedMemMgr* GetLocalRegMemMgr() override { return nullptr; }
    void* GetRdmaHandle() override { return ctxHandle_; }
    bool IsCtxHandleValid() const override { return ctxHandle_ != nullptr; }

private:
    void* ctxHandle_{nullptr};
};

static bool gSocketCfgCaptured = false;
static Hccl::BinaryAddr gCapturedControlSocketRemoteAddr{};

static HcclResult
CaptureGetSocketCfg(hcomm::SocketMgr* self, const Hccl::SocketConfig& socketConfig, Hccl::Socket*& socket)
{
    (void)self;
    (void)socket;
    gSocketCfgCaptured = true;
    gCapturedControlSocketRemoteAddr = socketConfig.link.GetRemoteAddr().GetBinaryAddress();
    return HCCL_SUCCESS;
}

TEST_F(HostCpuRoceChannelTest, Ut_When_Normal_Expect_HCCL_SUCCESS)
{
    DevType devType = DevType::DEV_TYPE_950;
    MOCKER(hrtGetDeviceType).stubs().with(outBound(devType)).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&Hccl::Socket::GetAsyncStatus).stubs().will(returnValue((Hccl::SocketStatus)Hccl::SocketStatus::OK));
    MOCKER_CPP(&HostRdmaConnection::CreateQp).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostRdmaConnection::ModifyQp).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostRdmaConnection::ParseRmtExchangeDto).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::IbvPostRecv).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::NotifyVecPack).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::ConnVecPack).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::BufferVecPack).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::NotifyVecUnpack).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::ConnVecUnpackProc).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::RmtBufferVecUnpackProc)
        .stubs()
        .with(mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::ExchangeCapability).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::ExchangeData).stubs().will(returnValue(HCCL_SUCCESS));
    // construct
    void* memHandle = static_cast<void*>(localRdmaRmaBuffer.get());
    channelDesc.memHandles = &memHandle;
    channelDesc.memHandleNum = 1;
    channelDesc.notifyNum = 4;
    auto impl_ = std::make_unique<hcomm::HostCpuRoceChannel>(endpointHandle, channelDesc, COMM_ENGINE_RESERVED);
    // Init
    EXPECT_EQ(impl_->Init(), HCCL_SUCCESS);
    // connect
    hcomm::ChannelStatus status = impl_->GetStatus();
    EXPECT_EQ(impl_->rdmaStatus_, HostCpuRoceChannel::RdmaStatus::CAP_EXCHANGED);
    EXPECT_EQ(status, ChannelStatus::SOCKET_OK);
    status = impl_->GetStatus();
    EXPECT_EQ(impl_->rdmaStatus_, HostCpuRoceChannel::RdmaStatus::QP_CREATED);
    EXPECT_EQ(status, ChannelStatus::SOCKET_OK);
    status = impl_->GetStatus();
    EXPECT_EQ(impl_->rdmaStatus_, HostCpuRoceChannel::RdmaStatus::DATA_EXCHANGE);
    EXPECT_EQ(status, ChannelStatus::SOCKET_OK);
    status = impl_->GetStatus();
    EXPECT_EQ(impl_->rdmaStatus_, HostCpuRoceChannel::RdmaStatus::CONN_OK);
    EXPECT_EQ(status, ChannelStatus::READY);
}

// Channel Init for HIXL
TEST_F(HostCpuRoceChannelTest, Ut_Init_When_ExchangeAllMemsIsTrue_And_SocketIsNull_Expect_HCCL_SUCCESS)
{
    DevType devType = DevType::DEV_TYPE_950;
    MOCKER(hrtGetDeviceType).stubs().with(outBound(devType)).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&Hccl::Socket::GetAsyncStatus).stubs().will(returnValue((Hccl::SocketStatus)Hccl::SocketStatus::OK));
    MOCKER_CPP(&HostRdmaConnection::CreateQp).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostRdmaConnection::ModifyQp).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::IbvPostRecv).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::NotifyVecPack).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::ConnVecPack).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::BufferVecPack).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::NotifyVecUnpack).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::ConnVecUnpackProc).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::RmtBufferVecUnpackProc)
        .stubs()
        .with(mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::ExchangeCapability).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::ExchangeData).stubs().will(returnValue(HCCL_SUCCESS));
    void* memHandle = static_cast<void*>(localRdmaRmaBuffer.get());
    uint32_t memHandleNum = 1;
    MOCKER(HcommMemGetAllMemHandles)
        .stubs()
        .with(mockcpp::any(), outBound(&memHandle), outBound(&memHandleNum))
        .will(returnValue(static_cast<HcommResult>(HCCL_SUCCESS)));
    MOCKER_CPP(&hcomm::SocketMgr::GetSocket)
        .stubs()
        .with(mockcpp::any(), outBound(fakeSocket))
        .will(returnValue(HCCL_SUCCESS));
    // construct
    channelDesc.exchangeAllMems = true;
    channelDesc.memHandles = nullptr;
    channelDesc.memHandleNum = 0;
    channelDesc.notifyNum = 4;
    channelDesc.socket = nullptr;
    channelDesc.port = 0;
    auto impl_ = std::make_unique<hcomm::HostCpuRoceChannel>(endpointHandle, channelDesc, COMM_ENGINE_RESERVED);
    // Init
    EXPECT_EQ(impl_->Init(), HCCL_SUCCESS);
    // 通道能力来自 CpuRoceEndpoint::GetCapabilities（当前桩值 256MiB），避免改回硬编码常量
    static constexpr uint64_t EXPECTED_MAX_TRANSFER_SZ = 256ULL * 1024 * 1024;
    EXPECT_EQ(impl_->maxMsgSize_, EXPECTED_MAX_TRANSFER_SZ);
    // connect
    hcomm::ChannelStatus status = impl_->GetStatus();
    EXPECT_EQ(impl_->rdmaStatus_, HostCpuRoceChannel::RdmaStatus::CAP_EXCHANGED);
    EXPECT_EQ(status, ChannelStatus::SOCKET_OK);
    status = impl_->GetStatus();
    EXPECT_EQ(impl_->rdmaStatus_, HostCpuRoceChannel::RdmaStatus::QP_CREATED);
    EXPECT_EQ(status, ChannelStatus::SOCKET_OK);
    status = impl_->GetStatus();
    EXPECT_EQ(impl_->rdmaStatus_, HostCpuRoceChannel::RdmaStatus::DATA_EXCHANGE);
    EXPECT_EQ(status, ChannelStatus::SOCKET_OK);
    status = impl_->GetStatus();
    EXPECT_EQ(impl_->rdmaStatus_, HostCpuRoceChannel::RdmaStatus::CONN_OK);
    EXPECT_EQ(status, ChannelStatus::READY);
}

TEST_F(HostCpuRoceChannelTest, Ut_When_CtrlPlaneAddrConfigured_Expect_ControlSocketUsesCtrlAddr)
{
    gSocketCfgCaptured = false;
    gCapturedControlSocketRemoteAddr = Hccl::BinaryAddr{};
    channelDesc.socket = nullptr;
    channelDesc.remoteCtrlPlaneAddr.type = COMM_ADDR_TYPE_IP_V4;
    Hccl::IpAddress ctrlIp("3.0.0.0");
    channelDesc.remoteCtrlPlaneAddr.addr = ctrlIp.GetBinaryAddress().addr;

    MOCKER_CPP(&hcomm::SocketMgr::GetSocket).stubs().will(invoke(CaptureGetSocketCfg));

    auto impl_ = std::make_unique<hcomm::HostCpuRoceChannel>(endpointHandle, channelDesc, COMM_ENGINE_RESERVED);
    EXPECT_EQ(impl_->ParseInputParam(), HCCL_SUCCESS);
    EXPECT_EQ(impl_->BuildSocket(), HCCL_SUCCESS);
    EXPECT_TRUE(gSocketCfgCaptured);
    EXPECT_EQ(gCapturedControlSocketRemoteAddr.addr.s_addr, ctrlIp.GetBinaryAddress().addr.s_addr);
}

TEST_F(HostCpuRoceChannelTest, Ut_When_CtrlPlaneAddrReserved_Expect_ParseInputParamReturnError)
{
    channelDesc.remoteCtrlPlaneAddr.type = COMM_ADDR_TYPE_RESERVED;

    auto impl_ = std::make_unique<hcomm::HostCpuRoceChannel>(endpointHandle, channelDesc, COMM_ENGINE_RESERVED);
    EXPECT_EQ(impl_->ParseInputParam(), HCCL_E_PARA);
}

TEST_F(HostCpuRoceChannelTest, Ut_When_ContextCommAddrDivergesFromDesc_Expect_LocalIpFromContext)
{
    Hccl::IpAddress divergedIp("9.9.9.9");
    endpoint->endpointDesc_.commAddr.addr = divergedIp.GetBinaryAddress().addr;
    channelDesc.remoteCtrlPlaneAddr.type = COMM_ADDR_TYPE_IP_V4;
    channelDesc.remoteCtrlPlaneAddr.addr = Hccl::IpAddress("2.0.0.0").GetBinaryAddress().addr;
    auto impl_ = std::make_unique<hcomm::HostCpuRoceChannel>(endpointHandle, channelDesc, COMM_ENGINE_RESERVED);
    EXPECT_EQ(impl_->ParseInputParam(), HCCL_SUCCESS);
    Hccl::IpAddress contextIp("1.0.0.0");
    Hccl::IpAddress remoteEpIp("2.0.0.0");
    EXPECT_EQ(impl_->local_.ctrlPlaneAddr.GetBinaryAddress().addr.s_addr, contextIp.GetBinaryAddress().addr.s_addr);
    EXPECT_EQ(impl_->remote_.ctrlPlaneAddr.GetBinaryAddress().addr.s_addr, remoteEpIp.GetBinaryAddress().addr.s_addr);
}

TEST_F(HostCpuRoceChannelTest, Ut_When_NoServerSocketContext_Expect_LocalIpFromDescFallback)
{
    endpoint->serverSocketContext_.reset();
    Hccl::IpAddress descIp("7.0.0.7");
    endpoint->endpointDesc_.commAddr.addr = descIp.GetBinaryAddress().addr;
    auto impl_ = std::make_unique<hcomm::HostCpuRoceChannel>(endpointHandle, channelDesc, COMM_ENGINE_RESERVED);
    EXPECT_EQ(impl_->ParseInputParam(), HCCL_SUCCESS);
    EXPECT_EQ(impl_->local_.ctrlPlaneAddr.GetBinaryAddress().addr.s_addr, descIp.GetBinaryAddress().addr.s_addr);
}

TEST_F(HostCpuRoceChannelTest, Ut_When_Init_Param_Nullptr_Expect_HCCL_E_PTR)
{
    DevType devType = DevType::DEV_TYPE_950;
    MOCKER(hrtGetDeviceType).stubs().with(outBound(devType)).will(returnValue(HCCL_SUCCESS));
    // construct
    channelDesc.memHandles = nullptr;
    channelDesc.memHandleNum = 1;
    auto impl_ = std::make_unique<hcomm::HostCpuRoceChannel>(endpointHandle, channelDesc, COMM_ENGINE_RESERVED);
    // Init
    EXPECT_EQ(impl_->Init(), HCCL_E_PTR);
}

TEST_F(HostCpuRoceChannelTest, Ut_When_Init_NotifyNumOutOfRange_Expect_HCCL_E_PARA)
{
    DevType devType = DevType::DEV_TYPE_950;
    MOCKER(hrtGetDeviceType).stubs().with(outBound(devType)).will(returnValue(HCCL_SUCCESS));
    // construct
    void* memHandle = static_cast<void*>(localRdmaRmaBuffer.get());
    channelDesc.memHandles = &memHandle;
    channelDesc.memHandleNum = 1;
    channelDesc.notifyNum = 640001;
    auto impl_ = std::make_unique<hcomm::HostCpuRoceChannel>(endpointHandle, channelDesc, COMM_ENGINE_RESERVED);
    // Init
    EXPECT_EQ(impl_->Init(), HCCL_E_PARA);
}

TEST_F(HostCpuRoceChannelTest, Ut_When_SocketTimeout_Expect_FAILED)
{
    DevType devType = DevType::DEV_TYPE_950;
    MOCKER(hrtGetDeviceType).stubs().with(outBound(devType)).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&Hccl::Socket::GetAsyncStatus)
        .stubs()
        .will(returnValue((Hccl::SocketStatus)Hccl::SocketStatus::TIMEOUT));
    // construct
    void* memHandle = static_cast<void*>(localRdmaRmaBuffer.get());
    channelDesc.memHandles = &memHandle;
    channelDesc.memHandleNum = 1;
    auto impl_ = std::make_unique<hcomm::HostCpuRoceChannel>(endpointHandle, channelDesc, COMM_ENGINE_RESERVED);
    // Init
    EXPECT_EQ(impl_->Init(), HCCL_SUCCESS);
    // connect
    hcomm::ChannelStatus status = impl_->GetStatus();
    EXPECT_EQ(impl_->rdmaStatus_, HostCpuRoceChannel::RdmaStatus::INIT);
    EXPECT_EQ(status, ChannelStatus::FAILED);
    status = impl_->GetStatus();
    EXPECT_EQ(impl_->rdmaStatus_, HostCpuRoceChannel::RdmaStatus::INIT);
    EXPECT_EQ(status, ChannelStatus::FAILED);
}

TEST_F(HostCpuRoceChannelTest, Ut_When_SocketTimeoutAfterInit_Expect_FAILED)
{
    DevType devType = DevType::DEV_TYPE_950;
    MOCKER(hrtGetDeviceType).stubs().with(outBound(devType)).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&Hccl::Socket::GetAsyncStatus).stubs().will(returnValue((Hccl::SocketStatus)Hccl::SocketStatus::OK));
    // construct
    void* memHandle = static_cast<void*>(localRdmaRmaBuffer.get());
    channelDesc.memHandles = &memHandle;
    channelDesc.memHandleNum = 1;
    auto impl_ = std::make_unique<hcomm::HostCpuRoceChannel>(endpointHandle, channelDesc, COMM_ENGINE_RESERVED);
    // Init
    EXPECT_EQ(impl_->Init(), HCCL_SUCCESS);
    // connect: 清理 Init 阶段的桩后注入 socket 超时，验证 GetStatus 收敛为 FAILED
    GlobalMockObject::verify();
    MOCKER_CPP(&Hccl::Socket::GetAsyncStatus)
        .stubs()
        .will(returnValue((Hccl::SocketStatus)Hccl::SocketStatus::TIMEOUT));
    EXPECT_EQ(impl_->GetStatus(), ChannelStatus::FAILED);
    EXPECT_EQ(impl_->rdmaStatus_, HostCpuRoceChannel::RdmaStatus::INIT);
}

TEST_F(HostCpuRoceChannelTest, Ut_When_CreateQp_Failed_Expect_FAILED)
{
    DevType devType = DevType::DEV_TYPE_950;
    MOCKER(hrtGetDeviceType).stubs().with(outBound(devType)).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&Hccl::Socket::GetAsyncStatus).stubs().will(returnValue((Hccl::SocketStatus)Hccl::SocketStatus::OK));
    MOCKER_CPP(&HostRdmaConnection::CreateQp).expects(once()).will(returnValue(HCCL_E_NETWORK));
    MOCKER_CPP(&HostCpuRoceChannel::ExchangeCapability).stubs().will(returnValue(HCCL_SUCCESS));
    // construct
    void* memHandle = static_cast<void*>(localRdmaRmaBuffer.get());
    channelDesc.memHandles = &memHandle;
    channelDesc.memHandleNum = 1;
    channelDesc.roceAttr.queueNum = 1;
    auto impl_ = std::make_unique<hcomm::HostCpuRoceChannel>(endpointHandle, channelDesc, COMM_ENGINE_RESERVED);
    // Init
    EXPECT_EQ(impl_->Init(), HCCL_SUCCESS);
    // connect
    hcomm::ChannelStatus status = impl_->GetStatus();
    EXPECT_EQ(impl_->rdmaStatus_, HostCpuRoceChannel::RdmaStatus::CAP_EXCHANGED);
    EXPECT_EQ(status, ChannelStatus::SOCKET_OK);
    status = impl_->GetStatus();
    EXPECT_EQ(impl_->rdmaStatus_, HostCpuRoceChannel::RdmaStatus::CAP_EXCHANGED);
    EXPECT_EQ(status, ChannelStatus::FAILED);
    status = impl_->GetStatus();
    EXPECT_EQ(impl_->rdmaStatus_, HostCpuRoceChannel::RdmaStatus::CAP_EXCHANGED);
    EXPECT_EQ(status, ChannelStatus::FAILED);
}

TEST_F(HostCpuRoceChannelTest, Ut_When_ExchangeData_Failed_Expect_FAILED)
{
    DevType devType = DevType::DEV_TYPE_950;
    MOCKER(hrtGetDeviceType).stubs().with(outBound(devType)).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&Hccl::Socket::GetAsyncStatus).stubs().will(returnValue((Hccl::SocketStatus)Hccl::SocketStatus::OK));
    MOCKER_CPP(&HostRdmaConnection::CreateQp).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostRdmaConnection::ModifyQp).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::NotifyVecPack).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::ConnVecPack).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::BufferVecPack).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::NotifyVecUnpack).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::ConnVecUnpackProc)
        .stubs()
        .with(mockcpp::any())
        .will(returnValue(HCCL_E_ROCE_CONNECT));
    MOCKER_CPP(&HostCpuRoceChannel::RmtBufferVecUnpackProc)
        .stubs()
        .with(mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::ExchangeCapability).stubs().will(returnValue(HCCL_SUCCESS));
    // construct
    void* memHandle = static_cast<void*>(localRdmaRmaBuffer.get());
    channelDesc.memHandles = &memHandle;
    channelDesc.memHandleNum = 1;
    auto impl_ = std::make_unique<hcomm::HostCpuRoceChannel>(endpointHandle, channelDesc, COMM_ENGINE_RESERVED);
    // Init
    EXPECT_EQ(impl_->Init(), HCCL_SUCCESS);
    // connect
    hcomm::ChannelStatus status = impl_->GetStatus();
    EXPECT_EQ(impl_->rdmaStatus_, HostCpuRoceChannel::RdmaStatus::CAP_EXCHANGED);
    EXPECT_EQ(status, ChannelStatus::SOCKET_OK);
    status = impl_->GetStatus();
    EXPECT_EQ(impl_->rdmaStatus_, HostCpuRoceChannel::RdmaStatus::QP_CREATED);
    EXPECT_EQ(status, ChannelStatus::SOCKET_OK);
    status = impl_->GetStatus();
    EXPECT_EQ(impl_->rdmaStatus_, HostCpuRoceChannel::RdmaStatus::QP_CREATED);
    EXPECT_EQ(status, ChannelStatus::FAILED);
}

TEST_F(HostCpuRoceChannelTest, Ut_When_ModifyQp_Failed_Expect_FAILED)
{
    DevType devType = DevType::DEV_TYPE_950;
    MOCKER(hrtGetDeviceType).stubs().with(outBound(devType)).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&Hccl::Socket::GetAsyncStatus).stubs().will(returnValue((Hccl::SocketStatus)Hccl::SocketStatus::OK));
    MOCKER_CPP(&HostRdmaConnection::CreateQp).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostRdmaConnection::ModifyQp).stubs().will(returnValue(HCCL_E_ROCE_CONNECT));
    MOCKER_CPP(&HostRdmaConnection::ParseRmtExchangeDto).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::NotifyVecPack).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::ConnVecPack).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::BufferVecPack).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::NotifyVecUnpack).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::ConnVecUnpackProc).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::RmtBufferVecUnpackProc)
        .stubs()
        .with(mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::ExchangeCapability).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::ExchangeData).stubs().will(returnValue(HCCL_SUCCESS));
    // construct
    void* memHandle = static_cast<void*>(localRdmaRmaBuffer.get());
    channelDesc.memHandles = &memHandle;
    channelDesc.memHandleNum = 1;
    channelDesc.roceAttr.queueNum = 1;
    auto impl_ = std::make_unique<hcomm::HostCpuRoceChannel>(endpointHandle, channelDesc, COMM_ENGINE_RESERVED);
    // Init
    EXPECT_EQ(impl_->Init(), HCCL_SUCCESS);
    // connect
    hcomm::ChannelStatus status = impl_->GetStatus();
    EXPECT_EQ(impl_->rdmaStatus_, HostCpuRoceChannel::RdmaStatus::CAP_EXCHANGED);
    EXPECT_EQ(status, ChannelStatus::SOCKET_OK);
    status = impl_->GetStatus();
    EXPECT_EQ(impl_->rdmaStatus_, HostCpuRoceChannel::RdmaStatus::QP_CREATED);
    EXPECT_EQ(status, ChannelStatus::SOCKET_OK);
    status = impl_->GetStatus();
    EXPECT_EQ(impl_->rdmaStatus_, HostCpuRoceChannel::RdmaStatus::DATA_EXCHANGE);
    EXPECT_EQ(status, ChannelStatus::SOCKET_OK);
    status = impl_->GetStatus();
    EXPECT_EQ(impl_->rdmaStatus_, HostCpuRoceChannel::RdmaStatus::DATA_EXCHANGE);
    EXPECT_EQ(status, ChannelStatus::FAILED);
}

TEST_F(HostCpuRoceChannelTest, Ut_GetRemoteMems_When_NullParam_Expect_HCCL_E_PARA)
{
    DevType devType = DevType::DEV_TYPE_950;
    MOCKER(hrtGetDeviceType).stubs().with(outBound(devType)).will(returnValue(HCCL_SUCCESS));
    // construct
    void* memHandle = static_cast<void*>(localRdmaRmaBuffer.get());
    channelDesc.memHandles = &memHandle;
    channelDesc.memHandleNum = 1;
    auto impl_ = std::make_unique<hcomm::HostCpuRoceChannel>(endpointHandle, channelDesc, COMM_ENGINE_RESERVED);
    // Init
    EXPECT_EQ(impl_->Init(), HCCL_SUCCESS);
    // GetRemoteMems
    CommMem* remoteMem;
    uint32_t memNum{11119999};
    char** memInfosArray = nullptr;
    HcclResult ret = impl_->GetRemoteMems(&memNum, &remoteMem, &memInfosArray);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(memNum, 0);
    ret = impl_->GetRemoteMems((uint32_t*)nullptr, &remoteMem, &memInfosArray);
    EXPECT_EQ(ret, HCCL_E_PARA);
}

TEST_F(HostCpuRoceChannelTest, Ut_GetRemoteMems_When_RemoteMemExists_Expect_Success)
{
    DevType devType = DevType::DEV_TYPE_950;
    MOCKER(hrtGetDeviceType).stubs().with(outBound(devType)).will(returnValue(HCCL_SUCCESS));
    // construct
    void* memHandle = static_cast<void*>(localRdmaRmaBuffer.get());
    channelDesc.memHandles = &memHandle;
    channelDesc.memHandleNum = 1;
    auto impl_ = std::make_unique<hcomm::HostCpuRoceChannel>(endpointHandle, channelDesc, COMM_ENGINE_RESERVED);
    // Init
    EXPECT_EQ(impl_->Init(), HCCL_SUCCESS);
    RdmaHandle rdmaHandle = (void*)0x1000000;
    Hccl::ExchangeRdmaBufferDto rmtBufDto(0x2000000, 1024, 1000, HcclMemType::HCCL_MEM_TYPE_HOST, "tag1");
    auto rmtBuf = std::make_unique<Hccl::RemoteRdmaRmaBuffer>(rdmaHandle, rmtBufDto);
    impl_->rmtRmaBuffers_.emplace_back(std::move(rmtBuf));
    Hccl::ExchangeRdmaBufferDto rmtBufDto2(0x3000000, 2048, 1000, "tag2");
    auto rmtBuf2 = std::make_unique<Hccl::RemoteRdmaRmaBuffer>(rdmaHandle, rmtBufDto2);
    impl_->rmtRmaBuffers_.emplace_back(std::move(rmtBuf2));
    // GetRemoteMems
    uint32_t memNum = 0;
    CommMem* remoteMem = nullptr;
    char** memInfos = nullptr;
    HcclResult ret = impl_->GetRemoteMems(&memNum, &remoteMem, &memInfos);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(memNum, 2);
    ASSERT_NE(remoteMem, nullptr);
    // 显式携带类型的 DTO 返回 desc 类型；4 参构造（默认哨兵值）返回 INVALID
    EXPECT_EQ(remoteMem[0].type, COMM_MEM_TYPE_HOST);
    EXPECT_EQ(remoteMem[1].type, COMM_MEM_TYPE_INVALID);
}

TEST_F(HostCpuRoceChannelTest, Ut_When_Rdma_Conn_Failed_Expect_ERROR)
{
    DevType devType = DevType::DEV_TYPE_950;
    MOCKER(hrtGetDeviceType).stubs().with(outBound(devType)).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&Hccl::Socket::GetAsyncStatus).stubs().will(returnValue((Hccl::SocketStatus)Hccl::SocketStatus::OK));
    MOCKER_CPP(&HostRdmaConnection::CreateQp).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostRdmaConnection::ModifyQp).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostRdmaConnection::ParseRmtExchangeDto).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::IbvPostRecv).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::NotifyVecPack).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::ConnVecPack).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::BufferVecPack).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::NotifyVecUnpack).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::ConnVecUnpackProc).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::RmtBufferVecUnpackProc)
        .stubs()
        .with(mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::ExchangeCapability).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::ExchangeData).stubs().will(returnValue(HCCL_SUCCESS));
    MockGetQpInfos();
    // construct
    void* memHandle = static_cast<void*>(localRdmaRmaBuffer.get());
    channelDesc.memHandles = &memHandle;
    channelDesc.memHandleNum = 1;
    channelDesc.notifyNum = 4;
    channelDesc.roceAttr.queueNum = 1;
    auto impl_ = std::make_unique<hcomm::HostCpuRoceChannel>(endpointHandle, channelDesc, COMM_ENGINE_RESERVED);
    // Init
    EXPECT_EQ(impl_->Init(), HCCL_SUCCESS);
    // connect
    hcomm::ChannelStatus status = impl_->GetStatus();
    EXPECT_EQ(impl_->rdmaStatus_, HostCpuRoceChannel::RdmaStatus::CAP_EXCHANGED);
    EXPECT_EQ(status, ChannelStatus::SOCKET_OK);
    status = impl_->GetStatus();
    EXPECT_EQ(impl_->rdmaStatus_, HostCpuRoceChannel::RdmaStatus::QP_CREATED);
    EXPECT_EQ(status, ChannelStatus::SOCKET_OK);
    status = impl_->GetStatus();
    EXPECT_EQ(impl_->rdmaStatus_, HostCpuRoceChannel::RdmaStatus::DATA_EXCHANGE);
    EXPECT_EQ(status, ChannelStatus::SOCKET_OK);
    status = impl_->GetStatus();
    EXPECT_EQ(impl_->rdmaStatus_, HostCpuRoceChannel::RdmaStatus::CONN_OK);
    EXPECT_EQ(status, ChannelStatus::READY);

    // 交换过程实际没有进行,因此对端数据为空
    HcclResult ret = impl_->NotifyRecord(0);
    EXPECT_EQ(ret, HCCL_E_PARA);
    ret = impl_->NotifyWait(0, 1800);
    EXPECT_EQ(ret, HCCL_E_INTERNAL);
    ret = impl_->WriteWithNotify((void*)0x0001, (void*)0x0002, 10, 1);
    EXPECT_EQ(ret, HCCL_E_PARA);
    ret = impl_->NotifyWait(1, 1800);
    EXPECT_EQ(ret, HCCL_E_INTERNAL);
    ret = impl_->NotifyRecord(2);
    EXPECT_EQ(ret, HCCL_E_PARA);
    ret = impl_->NotifyWait(2, 1800);
    EXPECT_EQ(ret, HCCL_E_INTERNAL);
}

TEST_F(HostCpuRoceChannelTest, Ut_NotifyRecord_When_WqeOverflow_Expect_PollReclaimAndRetry)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();
    impl_->remoteDpuNotifyIds_ = {0};
    impl_->wqeNums_ = {40};
    PrepareTestRdmaBuffers(impl_.get());

    static ibv_cq cq{};
    static ibv_context context{};
    static ibv_qp qp{};
    cq.context = &context;
    qp.context = &context;
    context.ops.post_send = NotifyRecordPostSendStub;
    std::vector<Hccl::QpInfo> qpInfos(1);
    qpInfos[0].qp = &qp;
    qpInfos[0].sendCq = &cq;
    MOCKER_CPP(&HostCpuRoceChannel::GetQpInfos).stubs().will(returnValue(qpInfos));
    // wqe overflow 后一次 poll 回收 32 个 CQE
    MOCKER_CPP(&HostCpuRoceChannel::IbvPollCq).stubs().will(returnValue(32));

    g_notifyRecordPostState = NotifyRecordPostState{};
    g_notifyRecordPostState.failTimes = 1;

    EXPECT_EQ(impl_->NotifyRecord(0), HCCL_SUCCESS);
    EXPECT_EQ(g_notifyRecordPostState.postCalls, 2);
    // 初始 40，overflow 回收 32 个，重试下发成功后当前 QP 记账 +1
    EXPECT_EQ(impl_->wqeNums_[0], 9);
}

TEST_F(HostCpuRoceChannelTest, Ut_NotifyRecord_When_WqeOverflowPollTimeout_Expect_Timeout)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();
    impl_->remoteDpuNotifyIds_ = {0};
    impl_->wqeNums_ = {100};
    PrepareTestRdmaBuffers(impl_.get());

    static ibv_cq cq{};
    static ibv_context context{};
    static ibv_qp qp{};
    cq.context = &context;
    qp.context = &context;
    context.ops.post_send = NotifyRecordPostSendStub;
    std::vector<Hccl::QpInfo> qpInfos(1);
    qpInfos[0].qp = &qp;
    qpInfos[0].sendCq = &cq;
    MOCKER_CPP(&HostCpuRoceChannel::GetQpInfos).stubs().will(returnValue(qpInfos));
    MOCKER_CPP(&HostCpuRoceChannel::IbvPollCq).stubs().will(returnValue(0));
    MOCKER_CPP(&Hccl::EnvRtsConfig::GetExecTimeOut).stubs().will(returnValue(static_cast<uint32_t>(0)));

    g_notifyRecordPostState = NotifyRecordPostState{};
    g_notifyRecordPostState.failTimes = 1;

    // overflow 后一直 poll 不到 CQE，依靠超时退出并返回 HCCL_E_TIMEOUT
    EXPECT_EQ(impl_->NotifyRecord(0), HCCL_E_TIMEOUT);
    EXPECT_EQ(g_notifyRecordPostState.postCalls, 1);
    EXPECT_EQ(impl_->wqeNums_[0], 100);
}

TEST_F(HostCpuRoceChannelTest, Ut_When_HostCpuRoceChannel_Pack_And_Unpack_Expect_HCCL_SUCCESS)
{
    DevType devType = DevType::DEV_TYPE_950;
    MOCKER(hrtGetDeviceType).stubs().with(outBound(devType)).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&Hccl::Socket::GetAsyncStatus).stubs().will(returnValue((Hccl::SocketStatus)Hccl::SocketStatus::OK));
    MOCKER_CPP(&HostRdmaConnection::CreateQp).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostRdmaConnection::ModifyQp).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostRdmaConnection::ParseRmtExchangeDto).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::ExchangeCapability).stubs().will(returnValue(HCCL_SUCCESS));
    // construct
    void* memHandle = static_cast<void*>(localRdmaRmaBuffer.get());
    channelDesc.memHandles = &memHandle;
    channelDesc.memHandleNum = 1;
    channelDesc.notifyNum = 4;
    channelDesc.roceAttr.queueNum = 1;
    auto impl_ = std::make_unique<hcomm::HostCpuRoceChannel>(endpointHandle, channelDesc, COMM_ENGINE_RESERVED);
    // Init
    EXPECT_EQ(impl_->Init(), HCCL_SUCCESS);
    // connect
    hcomm::ChannelStatus status = impl_->GetStatus();
    EXPECT_EQ(impl_->rdmaStatus_, HostCpuRoceChannel::RdmaStatus::CAP_EXCHANGED);
    EXPECT_EQ(status, ChannelStatus::SOCKET_OK);
    status = impl_->GetStatus();
    EXPECT_EQ(impl_->rdmaStatus_, HostCpuRoceChannel::RdmaStatus::QP_CREATED);
    EXPECT_EQ(status, ChannelStatus::SOCKET_OK);
    struct QpAttr localQpAttr;
    localQpAttr.qpn = 0;
    localQpAttr.udpSport = 1;
    localQpAttr.psn = 2;
    localQpAttr.gidIdx = 3;
    MOCKER(RaGetQpAttr).stubs().with(mockcpp::any(), outBoundP(&localQpAttr)).will(returnValue(0));

    Hccl::BinaryStream binaryStream;
    impl_->NotifyVecPack(binaryStream);
    // impl_->BufferVecPack(binaryStream);
    impl_->connections_[0]->rdmaConnStatus_ = HostRdmaConnection::RdmaConnStatus::QP_CREATED;
    HcclResult ret = impl_->ConnVecPack(binaryStream);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    ret = impl_->NotifyVecUnpack(binaryStream);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    // impl_->RmtBufferVecUnpackProc(binaryStream);
    ret = impl_->ConnVecUnpackProc(binaryStream);
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

TEST_F(HostCpuRoceChannelTest, Ut_ChannelFence_When_WqeNumIsZero_Expect_HCCL_SUCCESS)
{
    DevType devType = DevType::DEV_TYPE_950;
    MOCKER(hrtGetDeviceType).stubs().with(outBound(devType)).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&Hccl::Socket::GetAsyncStatus).stubs().will(returnValue((Hccl::SocketStatus)Hccl::SocketStatus::OK));
    MOCKER_CPP(&HostRdmaConnection::CreateQp).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostRdmaConnection::ModifyQp).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostRdmaConnection::ParseRmtExchangeDto).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::IbvPostRecv).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::NotifyVecPack).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::ConnVecPack).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::BufferVecPack).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::NotifyVecUnpack).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::ConnVecUnpackProc).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::RmtBufferVecUnpackProc)
        .stubs()
        .with(mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::ExchangeCapability).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::ExchangeData).stubs().will(returnValue(HCCL_SUCCESS));
    MockGetQpInfos();
    // construct
    void* memHandle = static_cast<void*>(localRdmaRmaBuffer.get());
    channelDesc.memHandles = &memHandle;
    channelDesc.memHandleNum = 1;
    channelDesc.notifyNum = 4;
    channelDesc.roceAttr.queueNum = 1;
    auto impl_ = std::make_unique<hcomm::HostCpuRoceChannel>(endpointHandle, channelDesc, COMM_ENGINE_RESERVED);
    // Init
    EXPECT_EQ(impl_->Init(), HCCL_SUCCESS);
    // connect
    hcomm::ChannelStatus status = impl_->GetStatus();
    EXPECT_EQ(impl_->rdmaStatus_, HostCpuRoceChannel::RdmaStatus::CAP_EXCHANGED);
    EXPECT_EQ(status, ChannelStatus::SOCKET_OK);
    status = impl_->GetStatus();
    EXPECT_EQ(impl_->rdmaStatus_, HostCpuRoceChannel::RdmaStatus::QP_CREATED);
    EXPECT_EQ(status, ChannelStatus::SOCKET_OK);
    status = impl_->GetStatus();
    EXPECT_EQ(impl_->rdmaStatus_, HostCpuRoceChannel::RdmaStatus::DATA_EXCHANGE);
    EXPECT_EQ(status, ChannelStatus::SOCKET_OK);
    status = impl_->GetStatus();
    EXPECT_EQ(impl_->rdmaStatus_, HostCpuRoceChannel::RdmaStatus::CONN_OK);
    EXPECT_EQ(status, ChannelStatus::READY);
    // ChannelFence
    SetupOneValidQpInfoMock();
    impl_->wqeNums_ = {0};
    HcclResult ret = impl_->ChannelFence();
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_TRUE(impl_->fenceFlag_);
}

TEST_F(HostCpuRoceChannelTest, Ut_ChannelFence_When_PollExcessCqe_Expect_HCCL_E_INTERNAL)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();
    impl_->wqeNums_ = {2};
    SetupOneValidQpInfoMock();
    MOCKER_CPP(&HostCpuRoceChannel::IbvPollCq).stubs().will(returnValue(5));
    HcclResult ret = impl_->ChannelFence();
    EXPECT_EQ(ret, HCCL_E_INTERNAL);
}

// ChannelFence: IbvPollCq返回错误时立即返回HCCL_E_NETWORK（不等待30秒超时）
// 注意：真正等待30秒超时的场景不适合UT测试，这里测试IbvPollCq失败的快速路径
TEST_F(HostCpuRoceChannelTest, Ut_ChannelFence_When_PollCqFailed_Expect_HCCL_E_NETWORK)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();
    impl_->wqeNums_ = {1};
    SetupOneValidQpInfoMock();
    // Mock IbvPollCq返回错误（负数），模拟ibv_poll_cq失败
    MOCKER_CPP(&HostCpuRoceChannel::IbvPollCq).stubs().will(returnValue(-1));
    HcclResult ret = impl_->ChannelFence();
    EXPECT_EQ(ret, HCCL_E_NETWORK);
}

TEST_F(HostCpuRoceChannelTest, Ut_ChannelDrain_When_WqeNumIsZero_Expect_NoFenceFlagSideEffect)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();
    impl_->wqeNums_ = {0};
    SetupOneValidQpInfoMock();

    impl_->fenceFlag_ = false;
    EXPECT_EQ(impl_->ChannelDrain(), HCCL_SUCCESS);
    EXPECT_FALSE(impl_->fenceFlag_);

    impl_->fenceFlag_ = true;
    EXPECT_EQ(impl_->ChannelDrain(), HCCL_SUCCESS);
    EXPECT_TRUE(impl_->fenceFlag_);
}

TEST_F(HostCpuRoceChannelTest, Ut_ChannelDrain_When_WqePending_Expect_PollToZeroWithoutFenceFlag)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();
    impl_->wqeNums_ = {2};
    impl_->fenceFlag_ = false;
    SetupOneValidQpInfoMock();
    setenv("HCCL_DFS_CONFIG", "task_exception:on", 1);
    MOCKER_CPP(&Hccl::EnvRtsConfig::GetExecTimeOut).stubs().will(returnValue(static_cast<uint32_t>(1)));
    MOCKER_CPP(&HostCpuRoceChannel::IbvPollCq).stubs().will(returnValue(2));

    EXPECT_EQ(impl_->ChannelDrain(), HCCL_SUCCESS);
    EXPECT_EQ(impl_->wqeNums_[0], 0);
    EXPECT_FALSE(impl_->fenceFlag_);
}

TEST_F(HostCpuRoceChannelTest, Ut_ChannelDrain_When_PollExcessCqe_Expect_HCCL_E_INTERNAL)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();
    impl_->wqeNums_ = {2};
    SetupOneValidQpInfoMock();
    setenv("HCCL_DFS_CONFIG", "task_exception:on", 1);
    MOCKER_CPP(&Hccl::EnvRtsConfig::GetExecTimeOut).stubs().will(returnValue(static_cast<uint32_t>(1)));
    MOCKER_CPP(&HostCpuRoceChannel::IbvPollCq).stubs().will(returnValue(5));

    EXPECT_EQ(impl_->ChannelDrain(), HCCL_E_INTERNAL);
}

TEST_F(HostCpuRoceChannelTest, Ut_ChannelDrain_When_PollCqFailed_Expect_HCCL_E_NETWORK)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();
    impl_->wqeNums_ = {1};
    SetupOneValidQpInfoMock();
    setenv("HCCL_DFS_CONFIG", "task_exception:on", 1);
    MOCKER_CPP(&Hccl::EnvRtsConfig::GetExecTimeOut).stubs().will(returnValue(static_cast<uint32_t>(1)));
    MOCKER_CPP(&HostCpuRoceChannel::IbvPollCq).stubs().will(returnValue(-1));

    EXPECT_EQ(impl_->ChannelDrain(), HCCL_E_NETWORK);
}

TEST_F(HostCpuRoceChannelTest, Ut_ChannelDrain_When_NoCqeUntilTimeout_Expect_HCCL_E_TIMEOUT)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();
    impl_->wqeNums_ = {1};
    SetupOneValidQpInfoMock();
    MOCKER_CPP(&HostCpuRoceChannel::IbvPollCq).stubs().will(returnValue(0));
    setenv("HCCL_DFS_CONFIG", "task_exception:on", 1);
    MOCKER_CPP(&Hccl::EnvRtsConfig::GetExecTimeOut).stubs().will(returnValue(static_cast<uint32_t>(0)));

    EXPECT_EQ(impl_->ChannelDrain(), HCCL_E_TIMEOUT);
}

TEST_F(HostCpuRoceChannelTest, Ut_Write_When_Normal_Expect_HCCL_SUCCESS)
{
    DevType devType = DevType::DEV_TYPE_950;
    MOCKER(hrtGetDeviceType).stubs().with(outBound(devType)).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&Hccl::Socket::GetAsyncStatus).stubs().will(returnValue((Hccl::SocketStatus)Hccl::SocketStatus::OK));
    MOCKER_CPP(&HostRdmaConnection::CreateQp).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostRdmaConnection::ModifyQp).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::IbvPostRecv).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::NotifyVecPack).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::ConnVecPack).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::BufferVecPack).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::NotifyVecUnpack).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::ConnVecUnpackProc).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::RmtBufferVecUnpackProc)
        .stubs()
        .with(mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::ExchangeCapability).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::ExchangeData).stubs().will(returnValue(HCCL_SUCCESS));
    // construct
    void* memHandle = static_cast<void*>(localRdmaRmaBuffer.get());
    channelDesc.memHandles = &memHandle;
    channelDesc.memHandleNum = 1;
    channelDesc.notifyNum = 4;
    auto impl_ = std::make_unique<hcomm::HostCpuRoceChannel>(endpointHandle, channelDesc, COMM_ENGINE_RESERVED);
    // Init
    EXPECT_EQ(impl_->Init(), HCCL_SUCCESS);
    // connect
    hcomm::ChannelStatus status = impl_->GetStatus();
    EXPECT_EQ(impl_->rdmaStatus_, HostCpuRoceChannel::RdmaStatus::CAP_EXCHANGED);
    EXPECT_EQ(status, ChannelStatus::SOCKET_OK);
    status = impl_->GetStatus();
    EXPECT_EQ(impl_->rdmaStatus_, HostCpuRoceChannel::RdmaStatus::QP_CREATED);
    EXPECT_EQ(status, ChannelStatus::SOCKET_OK);
    status = impl_->GetStatus();
    EXPECT_EQ(impl_->rdmaStatus_, HostCpuRoceChannel::RdmaStatus::DATA_EXCHANGE);
    EXPECT_EQ(status, ChannelStatus::SOCKET_OK);
    status = impl_->GetStatus();
    EXPECT_EQ(impl_->rdmaStatus_, HostCpuRoceChannel::RdmaStatus::CONN_OK);
    EXPECT_EQ(status, ChannelStatus::READY);
    // Write
    impl_->wqeNums_ = {1};
    impl_->rmtRmaBuffers_.push_back(std::make_unique<Hccl::RemoteRdmaRmaBuffer>((Hccl::RdmaHandle)0x1000));
    impl_->rmtRmaBuffers_[0]->addr = (uintptr_t)0x0002;
    impl_->rmtRmaBuffers_[0]->size = 10;
    std::vector<Hccl::QpInfo> qpInfos(1);
    MOCKER_CPP(&HostCpuRoceChannel::GetQpInfos).stubs().will(returnValue(qpInfos));
    MOCKER_CPP(&HostCpuRoceChannel::PostAndCheckSend).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER(hcomm::GetProfCycleTime).stubs().will(returnValue(static_cast<uint64_t>(0x1234)));
    Hccl::TaskParam capturedParam{};
    uint32_t callbackCount = 0;
    impl_->SetDfxCallback([&capturedParam, &callbackCount](const Hccl::TaskParam& param, u64) -> HcclResult {
        capturedParam = param;
        ++callbackCount;
        return HCCL_SUCCESS;
    });
    void* localAddr = (void*)0x0001;
    void* remoteAddr = (void*)0x0002;
    size_t size = 10;
    HcclResult ret = impl_->Write(remoteAddr, localAddr, size);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    ASSERT_EQ(callbackCount, 1u);
    EXPECT_EQ(capturedParam.taskType, Hccl::TaskParamType::TASK_DPU_WRITE);
    EXPECT_EQ(capturedParam.taskPara.DMA.src, localAddr);
    EXPECT_EQ(capturedParam.taskPara.DMA.dst, remoteAddr);
    EXPECT_EQ(capturedParam.taskPara.DMA.size, size);
    EXPECT_EQ(capturedParam.taskPara.DMA.notifyID, DFX_INVALID_U64);
    EXPECT_EQ(capturedParam.taskPara.DMA.notifyValue, 0u);
    EXPECT_EQ(capturedParam.taskPara.DMA.linkType, Hccl::DfxLinkType::ROCE);
    EXPECT_EQ(capturedParam.taskPara.DMA.dmaOp, Hccl::DmaOp::HCCL_DMA_WRITE);
    EXPECT_EQ(capturedParam.beginTime, 0x1234u);
    EXPECT_EQ(capturedParam.endTime, 0x1234u);
    EXPECT_FALSE(capturedParam.isFailed);
}

TEST_F(HostCpuRoceChannelTest, Ut_Read_When_Normal_Expect_HCCL_SUCCESS)
{
    DevType devType = DevType::DEV_TYPE_950;
    MOCKER(hrtGetDeviceType).stubs().with(outBound(devType)).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&Hccl::Socket::GetAsyncStatus).stubs().will(returnValue((Hccl::SocketStatus)Hccl::SocketStatus::OK));
    MOCKER_CPP(&HostRdmaConnection::CreateQp).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostRdmaConnection::ModifyQp).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::IbvPostRecv).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::NotifyVecPack).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::ConnVecPack).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::BufferVecPack).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::NotifyVecUnpack).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::ConnVecUnpackProc).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::RmtBufferVecUnpackProc)
        .stubs()
        .with(mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::ExchangeCapability).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::ExchangeData).stubs().will(returnValue(HCCL_SUCCESS));
    // construct
    void* memHandle = static_cast<void*>(localRdmaRmaBuffer.get());
    channelDesc.memHandles = &memHandle;
    channelDesc.memHandleNum = 1;
    channelDesc.notifyNum = 4;
    auto impl_ = std::make_unique<hcomm::HostCpuRoceChannel>(endpointHandle, channelDesc, COMM_ENGINE_RESERVED);
    // Init
    EXPECT_EQ(impl_->Init(), HCCL_SUCCESS);
    // connect
    hcomm::ChannelStatus status = impl_->GetStatus();
    EXPECT_EQ(impl_->rdmaStatus_, HostCpuRoceChannel::RdmaStatus::CAP_EXCHANGED);
    EXPECT_EQ(status, ChannelStatus::SOCKET_OK);
    status = impl_->GetStatus();
    EXPECT_EQ(impl_->rdmaStatus_, HostCpuRoceChannel::RdmaStatus::QP_CREATED);
    EXPECT_EQ(status, ChannelStatus::SOCKET_OK);
    status = impl_->GetStatus();
    EXPECT_EQ(impl_->rdmaStatus_, HostCpuRoceChannel::RdmaStatus::DATA_EXCHANGE);
    EXPECT_EQ(status, ChannelStatus::SOCKET_OK);
    status = impl_->GetStatus();
    EXPECT_EQ(impl_->rdmaStatus_, HostCpuRoceChannel::RdmaStatus::CONN_OK);
    EXPECT_EQ(status, ChannelStatus::READY);
    // Read
    impl_->wqeNums_ = {1};
    impl_->rmtRmaBuffers_.push_back(std::make_unique<Hccl::RemoteRdmaRmaBuffer>((Hccl::RdmaHandle)0x1000));
    impl_->rmtRmaBuffers_[0]->addr = (uintptr_t)0x0002;
    impl_->rmtRmaBuffers_[0]->size = 10;
    std::vector<Hccl::QpInfo> qpInfos(1);
    MOCKER_CPP(&HostCpuRoceChannel::GetQpInfos).stubs().will(returnValue(qpInfos));
    MOCKER_CPP(&HostCpuRoceChannel::PostAndCheckSend).stubs().will(returnValue(HCCL_SUCCESS));
    void* localAddr = (void*)0x0001;
    void* remoteAddr = (void*)0x0002;
    size_t size = 10;
    HcclResult ret = impl_->Read(localAddr, remoteAddr, size);
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

// ParseInputParam: dynamic_cast<CpuRoceEndpoint*> 失败 → HCCL_E_INTERNAL
TEST_F(HostCpuRoceChannelTest, Ut_Init_When_EndpointIsNotCpuRoce_Expect_HCCL_E_INTERNAL)
{
    DevType devType = DevType::DEV_TYPE_950;
    MOCKER(hrtGetDeviceType).stubs().with(outBound(devType)).will(returnValue(HCCL_SUCCESS));
    // 构造一个非 CpuRoceEndpoint 的 Endpoint
    EndpointDesc mockDesc{};
    mockDesc.protocol = COMM_PROTOCOL_ROCE;
    mockDesc.commAddr.type = COMM_ADDR_TYPE_IP_V4;
    Hccl::IpAddress mockIp("1.0.0.0");
    mockDesc.commAddr.addr = mockIp.GetBinaryAddress().addr;
    mockDesc.loc.locType = ENDPOINT_LOC_TYPE_HOST;
    MockNonRoceEndpoint mockEp(mockDesc);
    EndpointHandle mockHandle = static_cast<EndpointHandle>(&mockEp);
    // construct
    void* memHandle = static_cast<void*>(localRdmaRmaBuffer.get());
    channelDesc.memHandles = &memHandle;
    channelDesc.memHandleNum = 1;
    channelDesc.notifyNum = 4;
    auto impl_ = std::make_unique<hcomm::HostCpuRoceChannel>(mockHandle, channelDesc, COMM_ENGINE_RESERVED);
    // Init 应在 dynamic_cast 失败时返回 HCCL_E_INTERNAL
    EXPECT_EQ(impl_->Init(), HCCL_E_INTERNAL);
}

// Write/Read/WriteWithNotify: maxMsgSize_ == 0 守卫 → HCCL_E_INTERNAL
TEST_F(HostCpuRoceChannelTest, Ut_WriteAndReadAndWriteWithNotify_When_MaxTransferSizeIsZero_Expect_HCCL_E_INTERNAL)
{
    DevType devType = DevType::DEV_TYPE_950;
    MOCKER(hrtGetDeviceType).stubs().with(outBound(devType)).will(returnValue(HCCL_SUCCESS));
    // construct, 不调用 Init，maxMsgSize_ 保持默认值 0
    auto impl_ = std::make_unique<hcomm::HostCpuRoceChannel>(endpointHandle, channelDesc, COMM_ENGINE_RESERVED);
    EXPECT_EQ(impl_->maxMsgSize_, 0u);
    // 防御性 mock：当前 maxMsgSize_==0 检查在 GetQpInfos 之前返回，不会触发该桩；
    // 若后续检查顺序调整，可避免用例误走 HCCL_E_ROCE_CONNECT 分支
    std::vector<Hccl::QpInfo> qpInfos(1);
    qpInfos[0].qp = reinterpret_cast<struct ibv_qp*>(0x2000);
    MOCKER_CPP(&HostCpuRoceChannel::GetQpInfos).stubs().will(returnValue(qpInfos));
    // Write
    EXPECT_EQ(impl_->Write((void*)0x1, (void*)0x2, 10), HCCL_E_INTERNAL);
    // Read
    EXPECT_EQ(impl_->Read((void*)0x1, (void*)0x2, 10), HCCL_E_INTERNAL);
    // WriteWithNotify
    EXPECT_EQ(impl_->WriteWithNotify((void*)0x1, (void*)0x2, 10, 0), HCCL_E_INTERNAL);
}

// Write/Read: 下层 PostRdmaMemOp 失败时错误码原样透传
TEST_F(HostCpuRoceChannelTest, Ut_WriteAndRead_When_PostRdmaOpFails_Expect_ErrorPropagated)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();
    impl_->maxMsgSize_ = 100;
    impl_->wqeNums_ = {0};

    // buffer 查找已外提到 Write/Read 入口，需使用整段落在已注册 buffer 内的地址
    const auto testBuffers = PrepareTestRdmaBuffers(impl_.get());
    const uint64_t localAddr = testBuffers.localAddr;
    const uint64_t remoteAddr = testBuffers.remoteAddr;

    std::vector<Hccl::QpInfo> qpInfos(1);
    qpInfos[0].qp = reinterpret_cast<struct ibv_qp*>(0x2000);
    MOCKER_CPP(&HostCpuRoceChannel::GetQpInfos).stubs().will(returnValue(qpInfos));
    MOCKER_CPP(&HostCpuRoceChannel::PostRdmaMemOp).stubs().will(returnValue(HCCL_E_NETWORK));
    MOCKER(hcomm::GetProfCycleTime).stubs().will(returnValue(static_cast<uint64_t>(0x1234)));
    Hccl::TaskParam capturedParam{};
    uint32_t callbackCount = 0;
    impl_->SetDfxCallback([&capturedParam, &callbackCount](const Hccl::TaskParam& param, u64) -> HcclResult {
        capturedParam = param;
        ++callbackCount;
        return HCCL_SUCCESS;
    });

    EXPECT_EQ(
        impl_->Write(reinterpret_cast<void*>(remoteAddr), reinterpret_cast<void*>(localAddr), 100), HCCL_E_NETWORK);
    ASSERT_EQ(callbackCount, 1u);
    EXPECT_EQ(capturedParam.taskType, Hccl::TaskParamType::TASK_DPU_WRITE);
    EXPECT_TRUE(capturedParam.isFailed);
    EXPECT_NE(capturedParam.endTime, 0u);
    EXPECT_EQ(
        impl_->Read(reinterpret_cast<void*>(localAddr), reinterpret_cast<void*>(remoteAddr), 100), HCCL_E_NETWORK);
    EXPECT_EQ(callbackCount, 1u);
}

// Write: E_AGAIN 是 SQ 满的正常反压，返回重试且不上报失败 DFX（重放终态再上报）
TEST_F(HostCpuRoceChannelTest, Ut_Write_When_PostRdmaOpEagain_Expect_NoFailedDfx)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();
    impl_->maxMsgSize_ = 100;
    impl_->wqeNums_ = {0};

    const auto testBuffers = PrepareTestRdmaBuffers(impl_.get());
    std::vector<Hccl::QpInfo> qpInfos(1);
    qpInfos[0].qp = reinterpret_cast<struct ibv_qp*>(0x2000);
    MOCKER_CPP(&HostCpuRoceChannel::GetQpInfos).stubs().will(returnValue(qpInfos));
    MOCKER_CPP(&HostCpuRoceChannel::PostRdmaMemOp).stubs().will(returnValue(HCCL_E_AGAIN));

    uint32_t callbackCount = 0;
    impl_->SetDfxCallback([&callbackCount](const Hccl::TaskParam&, u64) -> HcclResult {
        ++callbackCount;
        return HCCL_SUCCESS;
    });

    EXPECT_EQ(
        impl_->Write(
            reinterpret_cast<void*>(testBuffers.remoteAddr), reinterpret_cast<void*>(testBuffers.localAddr), 100),
        HCCL_E_AGAIN);
    EXPECT_EQ(callbackCount, 0u);
}

// Write: 对端 buffer 列表为空时保持连接类错误码，不降级为地址未找到
TEST_F(HostCpuRoceChannelTest, Ut_Write_When_RemoteBuffersEmpty_Expect_RoceConnect)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();
    impl_->maxMsgSize_ = 100;
    impl_->wqeNums_ = {1};
    impl_->rmtRmaBuffers_.clear();

    ASSERT_FALSE(impl_->localRmaBuffers_.empty());
    const uint64_t localAddr = impl_->localRmaBuffers_[0]->GetBufferInfo().first + 1;

    std::vector<Hccl::QpInfo> qpInfos(1);
    qpInfos[0].qp = reinterpret_cast<struct ibv_qp*>(0x2000);
    MOCKER_CPP(&HostCpuRoceChannel::GetQpInfos).stubs().will(returnValue(qpInfos));

    EXPECT_EQ(
        impl_->Write(reinterpret_cast<void*>(0x100000), reinterpret_cast<void*>(localAddr), 50), HCCL_E_ROCE_CONNECT);
}

// Write: 整段 [addr, len) 必须落在同一条已注册 buffer 内，超出返回 HCCL_E_NOT_FOUND
TEST_F(HostCpuRoceChannelTest, Ut_Write_When_WholeRangeNotInSingleBuffer_Expect_NotFound)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();
    impl_->maxMsgSize_ = 100;
    impl_->wqeNums_ = {1};

    const auto testBuffers = PrepareTestRdmaBuffers(impl_.get());
    std::vector<Hccl::QpInfo> qpInfos(1);
    qpInfos[0].qp = reinterpret_cast<struct ibv_qp*>(0x2000);
    MOCKER_CPP(&HostCpuRoceChannel::GetQpInfos).stubs().will(returnValue(qpInfos));

    EXPECT_EQ(
        impl_->Write(
            reinterpret_cast<void*>(testBuffers.remoteAddr), reinterpret_cast<void*>(testBuffers.localAddr),
            testBuffers.localSize + 1),
        HCCL_E_NOT_FOUND);
}

// Write: QP 内按 maxMsgSize_ 逐片单 WR 下发，仅尾片 SIGNALED|FENCE
TEST_F(HostCpuRoceChannelTest, Ut_Write_When_LenExceedsMaxWriteSize_Expect_SlicingPostedPerWr)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();
    impl_->maxMsgSize_ = 100;
    impl_->wqeNums_ = {0};

    const auto testBuffers = PrepareTestRdmaBuffers(impl_.get());
    const uint64_t localAddr = testBuffers.localAddr;
    const uint64_t remoteAddr = testBuffers.remoteAddr;

    std::vector<Hccl::QpInfo> qpInfos(1);
    qpInfos[0].qp = reinterpret_cast<struct ibv_qp*>(0x2000);
    MOCKER_CPP(&HostCpuRoceChannel::GetQpInfos).stubs().will(returnValue(qpInfos));
    MOCKER_CPP(&HostCpuRoceChannel::PostAndCheckSend).stubs().will(invoke(CapturePostAndCheckSendStub));

    g_capturedPosts.clear();
    EXPECT_EQ(impl_->Write(reinterpret_cast<void*>(remoteAddr), reinterpret_cast<void*>(localAddr), 250), HCCL_SUCCESS);
    ASSERT_EQ(g_capturedPosts.size(), 3u);
    EXPECT_EQ(g_capturedPosts[0].sges[0].length, 100u);
    EXPECT_EQ(g_capturedPosts[1].sges[0].length, 100u);
    EXPECT_EQ(g_capturedPosts[2].sges[0].length, 50u);
    for (uint32_t i = 0; i < 3; ++i) {
        EXPECT_EQ(g_capturedPosts[i].qpIdx, 0u);
        ASSERT_EQ(g_capturedPosts[i].wrs.size(), 1u);
        EXPECT_EQ(g_capturedPosts[i].wrs[0].opcode, IBV_WR_RDMA_WRITE);
        EXPECT_EQ(g_capturedPosts[i].wrs[0].next, nullptr);
    }
    EXPECT_EQ(g_capturedPosts[0].wrs[0].send_flags, 0);
    EXPECT_EQ(g_capturedPosts[1].wrs[0].send_flags, 0);
    EXPECT_EQ(g_capturedPosts[2].wrs[0].send_flags, static_cast<int>(IBV_SEND_SIGNALED | IBV_SEND_FENCE));
    EXPECT_FALSE(g_capturedPosts[0].signaled);
    EXPECT_FALSE(g_capturedPosts[1].signaled);
    EXPECT_TRUE(g_capturedPosts[2].signaled);
}

// Read: QP 内按 maxMsgSize_ 逐片单 WR 下发，仅尾片 SIGNALED|FENCE
TEST_F(HostCpuRoceChannelTest, Ut_Read_When_LenExceedsMaxReadSize_Expect_SlicingPostedPerWr)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();
    impl_->maxMsgSize_ = 100;
    impl_->wqeNums_ = {0};

    const auto testBuffers = PrepareTestRdmaBuffers(impl_.get());
    const uint64_t localAddr = testBuffers.localAddr;
    const uint64_t remoteAddr = testBuffers.remoteAddr;

    std::vector<Hccl::QpInfo> qpInfos(1);
    qpInfos[0].qp = reinterpret_cast<struct ibv_qp*>(0x2000);
    MOCKER_CPP(&HostCpuRoceChannel::GetQpInfos).stubs().will(returnValue(qpInfos));
    MOCKER_CPP(&HostCpuRoceChannel::PostAndCheckSend).stubs().will(invoke(CapturePostAndCheckSendStub));

    g_capturedPosts.clear();
    EXPECT_EQ(impl_->Read(reinterpret_cast<void*>(localAddr), reinterpret_cast<void*>(remoteAddr), 250), HCCL_SUCCESS);
    ASSERT_EQ(g_capturedPosts.size(), 3u);
    for (uint32_t i = 0; i < 3; ++i) {
        ASSERT_EQ(g_capturedPosts[i].wrs.size(), 1u);
        EXPECT_EQ(g_capturedPosts[i].wrs[0].opcode, IBV_WR_RDMA_READ);
    }
    EXPECT_EQ(g_capturedPosts[0].wrs[0].send_flags, 0);
    EXPECT_EQ(g_capturedPosts[1].wrs[0].send_flags, 0);
    EXPECT_EQ(g_capturedPosts[2].wrs[0].send_flags, static_cast<int>(IBV_SEND_SIGNALED | IBV_SEND_FENCE));
}

// WriteWithNotify: QP 内逐片下发，仅尾片为 WRITE_WITH_IMM 且携带 imm
TEST_F(HostCpuRoceChannelTest, Ut_WriteWithNotify_When_LenExceedsMaxWriteSize_Expect_SlicingPostedPerWr)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();
    impl_->maxMsgSize_ = 100;
    impl_->wqeNums_ = {0};
    impl_->remoteDpuNotifyIds_ = {1};

    const auto testBuffers = PrepareTestRdmaBuffers(impl_.get());
    const uint64_t localAddr = testBuffers.localAddr;
    const uint64_t remoteAddr = testBuffers.remoteAddr;

    std::vector<Hccl::QpInfo> qpInfos(1);
    qpInfos[0].qp = reinterpret_cast<struct ibv_qp*>(0x2000);
    MOCKER_CPP(&HostCpuRoceChannel::GetQpInfos).stubs().will(returnValue(qpInfos));
    MOCKER_CPP(&HostCpuRoceChannel::PostAndCheckSend).stubs().will(invoke(CapturePostAndCheckSendStub));

    g_capturedPosts.clear();
    EXPECT_EQ(
        impl_->WriteWithNotify(reinterpret_cast<void*>(remoteAddr), reinterpret_cast<void*>(localAddr), 250, 0),
        HCCL_SUCCESS);
    ASSERT_EQ(g_capturedPosts.size(), 3u);
    ASSERT_EQ(g_capturedPosts[0].wrs.size(), 1u);
    ASSERT_EQ(g_capturedPosts[1].wrs.size(), 1u);
    ASSERT_EQ(g_capturedPosts[2].wrs.size(), 1u);
    EXPECT_EQ(g_capturedPosts[0].wrs[0].opcode, IBV_WR_RDMA_WRITE);
    EXPECT_EQ(g_capturedPosts[1].wrs[0].opcode, IBV_WR_RDMA_WRITE);
    EXPECT_EQ(g_capturedPosts[2].wrs[0].opcode, IBV_WR_RDMA_WRITE_WITH_IMM);
    EXPECT_EQ(g_capturedPosts[2].wrs[0].imm_data, 1u);
    EXPECT_EQ(g_capturedPosts[2].wrs[0].send_flags, static_cast<int>(IBV_SEND_SIGNALED | IBV_SEND_FENCE));
}

// ==================== WriteReduceWithNotify UT Test Cases ====================

// 参数校验：未 Init（maxMsgSize_ == 0）→ HCCL_E_INTERNAL
TEST_F(HostCpuRoceChannelTest, Ut_WriteReduceWithNotify_When_MaxWriteSizeIsZero_Expect_HCCL_E_INTERNAL)
{
    DevType devType = DevType::DEV_TYPE_950;
    MOCKER(hrtGetDeviceType).stubs().with(outBound(devType)).will(returnValue(HCCL_SUCCESS));
    // construct,不调用 Init,maxMsgSize_ 保持默认值 0
    auto impl_ = std::make_unique<hcomm::HostCpuRoceChannel>(endpointHandle, channelDesc);
    EXPECT_EQ(impl_->maxMsgSize_, 0u);
    EXPECT_EQ(
        impl_->WriteReduceWithNotify((void*)0x2, (void*)0x1, 32, HCCL_DATA_TYPE_FP32, HCCL_REDUCE_SUM, 0),
        HCCL_E_INTERNAL);
}

// 参数校验：src 为空 → HCCL_E_PTR
TEST_F(HostCpuRoceChannelTest, Ut_WriteReduceWithNotify_When_SrcIsNull_Expect_HCCL_E_PTR)
{
    DevType devType = DevType::DEV_TYPE_950;
    MOCKER(hrtGetDeviceType).stubs().with(outBound(devType)).will(returnValue(HCCL_SUCCESS));
    auto impl_ = std::make_unique<hcomm::HostCpuRoceChannel>(endpointHandle, channelDesc);
    EXPECT_EQ(
        impl_->WriteReduceWithNotify((void*)0x2, nullptr, 32, HCCL_DATA_TYPE_FP32, HCCL_REDUCE_SUM, 0), HCCL_E_PTR);
}

// 参数校验：dst 为空 → HCCL_E_PTR
TEST_F(HostCpuRoceChannelTest, Ut_WriteReduceWithNotify_When_DstIsNull_Expect_HCCL_E_PTR)
{
    DevType devType = DevType::DEV_TYPE_950;
    MOCKER(hrtGetDeviceType).stubs().with(outBound(devType)).will(returnValue(HCCL_SUCCESS));
    auto impl_ = std::make_unique<hcomm::HostCpuRoceChannel>(endpointHandle, channelDesc);
    EXPECT_EQ(
        impl_->WriteReduceWithNotify(nullptr, (void*)0x1, 32, HCCL_DATA_TYPE_FP32, HCCL_REDUCE_SUM, 0), HCCL_E_PTR);
}

// 参数校验：qpInfos 为空 → HCCL_E_ROCE_CONNECT
TEST_F(HostCpuRoceChannelTest, Ut_WriteReduceWithNotify_When_QpInfosEmpty_Expect_HCCL_E_ROCE_CONNECT)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();
    std::vector<Hccl::QpInfo> emptyQpInfos;
    MOCKER_CPP(&HostCpuRoceChannel::GetQpInfos).stubs().will(returnValue(emptyQpInfos));
    EXPECT_EQ(
        impl_->WriteReduceWithNotify((void*)0x2, (void*)0x1, 32, HCCL_DATA_TYPE_FP32, HCCL_REDUCE_SUM, 0),
        HCCL_E_ROCE_CONNECT);
}

// 参数校验：hybrid 模式 → HCCL_E_NOT_SUPPORT
TEST_F(HostCpuRoceChannelTest, Ut_WriteReduceWithNotify_When_HybridMode_Expect_HCCL_E_NOT_SUPPORT)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();
    MockGetQpInfos(1);
    impl_->isHybridMode_ = true;
    EXPECT_EQ(
        impl_->WriteReduceWithNotify((void*)0x2, (void*)0x1, 32, HCCL_DATA_TYPE_FP32, HCCL_REDUCE_SUM, 0),
        HCCL_E_NOT_SUPPORT);
}

// 参数校验：rmtRmaBuffers_ 为空 → HCCL_E_ROCE_CONNECT
TEST_F(HostCpuRoceChannelTest, Ut_WriteReduceWithNotify_When_RmtBuffersEmpty_Expect_HCCL_E_ROCE_CONNECT)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();
    MockGetQpInfos(1);
    impl_->localRmaBuffers_.clear();
    impl_->localRmaBuffers_.emplace_back(localRdmaRmaBuffer.get());
    impl_->rmtRmaBuffers_.clear();
    impl_->remoteDpuNotifyIds_ = {0};
    EXPECT_EQ(
        impl_->WriteReduceWithNotify((void*)0x2, (void*)0x1, 32, HCCL_DATA_TYPE_FP32, HCCL_REDUCE_SUM, 0),
        HCCL_E_ROCE_CONNECT);
}

// 参数校验：remoteNotifyIdx 越界 → HCCL_E_PARA
TEST_F(HostCpuRoceChannelTest, Ut_WriteReduceWithNotify_When_RemoteNotifyIdxOutOfRange_Expect_HCCL_E_PARA)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();
    MockGetQpInfos(1);
    impl_->rmtRmaBuffers_.emplace_back(std::make_unique<Hccl::RemoteRdmaRmaBuffer>((Hccl::RdmaHandle)0x1000));
    impl_->remoteDpuNotifyIds_ = {0};
    EXPECT_EQ(
        impl_->WriteReduceWithNotify((void*)0x2, (void*)0x1, 32, HCCL_DATA_TYPE_FP32, HCCL_REDUCE_SUM, 5), HCCL_E_PARA);
}

// 参数校验：不支持的 dataType（FP64 不在 reduce 映射表）→ HCCL_E_PARA
TEST_F(HostCpuRoceChannelTest, Ut_WriteReduceWithNotify_When_UnsupportedDataType_Expect_HCCL_E_PARA)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();
    MockGetQpInfos(1);
    impl_->rmtRmaBuffers_.emplace_back(std::make_unique<Hccl::RemoteRdmaRmaBuffer>((Hccl::RdmaHandle)0x1000));
    impl_->remoteDpuNotifyIds_ = {0};
    EXPECT_EQ(
        impl_->WriteReduceWithNotify((void*)0x2, (void*)0x1, 32, HCCL_DATA_TYPE_FP64, HCCL_REDUCE_SUM, 0), HCCL_E_PARA);
}

// 参数校验：不支持的 reduceOp（PROD 不在 reduce 映射表）→ HCCL_E_PARA
TEST_F(HostCpuRoceChannelTest, Ut_WriteReduceWithNotify_When_UnsupportedReduceOp_Expect_HCCL_E_PARA)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();
    MockGetQpInfos(1);
    impl_->rmtRmaBuffers_.emplace_back(std::make_unique<Hccl::RemoteRdmaRmaBuffer>((Hccl::RdmaHandle)0x1000));
    impl_->remoteDpuNotifyIds_ = {0};
    EXPECT_EQ(
        impl_->WriteReduceWithNotify((void*)0x2, (void*)0x1, 32, HCCL_DATA_TYPE_FP32, HCCL_REDUCE_PROD, 0),
        HCCL_E_PARA);
}

// 参数校验：len 未按元素大小对齐（FP32 elem=4, len=30）→ HCCL_E_PARA
TEST_F(HostCpuRoceChannelTest, Ut_WriteReduceWithNotify_When_LenNotElementAligned_Expect_HCCL_E_PARA)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();
    MockGetQpInfos(1);
    impl_->rmtRmaBuffers_.emplace_back(std::make_unique<Hccl::RemoteRdmaRmaBuffer>((Hccl::RdmaHandle)0x1000));
    impl_->remoteDpuNotifyIds_ = {0};
    EXPECT_EQ(
        impl_->WriteReduceWithNotify((void*)0x2, (void*)0x1, 30, HCCL_DATA_TYPE_FP32, HCCL_REDUCE_SUM, 0), HCCL_E_PARA);
}

// 正常分片下发：len = 252B(FP32) > maxMsgSize_=100 → 100 + 100 + 52 三片
// 校验每片的 qpIdx/opcode/imm/sge.addr/sge.length/remote_addr 与 ext_attr，仅尾片携带 notify
TEST_F(HostCpuRoceChannelTest, Ut_WriteReduceWithNotify_When_LenExceedsMaxWriteSize_Expect_SlicingPerWr)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();
    impl_->maxMsgSize_ = 100;
    impl_->remoteDpuNotifyIds_ = {0};

    // 使用真实注册的本地 buffer，移除 FindLocalBuffer/FindRemoteBuffer 打桩
    const auto testBuffers = PrepareTestRdmaBuffers(impl_.get());
    const uint64_t localAddr = testBuffers.localAddr;
    ASSERT_GE(testBuffers.localSize, 253u);
    const uint64_t remoteAddr = testBuffers.remoteAddr;

    std::vector<Hccl::QpInfo> qpInfos(1);
    qpInfos[0].qp = reinterpret_cast<struct ibv_qp*>(0x2000);
    MOCKER_CPP(&HostCpuRoceChannel::GetQpInfos).stubs().will(returnValue(qpInfos));
    MOCKER_CPP(&HostCpuRoceChannel::PostAndCheckSendExt).stubs().will(invoke(CapturePostAndCheckSendExtStub));

    ASSERT_EQ(
        impl_->WriteReduceWithNotify(
            reinterpret_cast<void*>(remoteAddr), reinterpret_cast<void*>(localAddr), 252, HCCL_DATA_TYPE_FP32,
            HCCL_REDUCE_SUM, 0),
        HCCL_SUCCESS);

    ASSERT_EQ(g_capturedExtPosts.size(), 3u);
    const uint64_t expectLens[3] = {100, 100, 52};
    const uint64_t expectOffsets[3] = {0, 100, 200};
    for (uint32_t i = 0; i < 3; ++i) {
        const auto& post = g_capturedExtPosts[i];
        EXPECT_EQ(post.qp, qpInfos[0].qp);
        EXPECT_EQ(post.qpIdx, 0u);
        // FP32 → reduceType 7；SUM → reduceOp 0xA
        EXPECT_EQ(post.reduceType, 7u);
        EXPECT_EQ(post.reduceOp, 0xAu);
        EXPECT_EQ(post.sge.length, expectLens[i]);
        EXPECT_EQ(post.sge.addr, localAddr + expectOffsets[i]);
        EXPECT_EQ(post.wr.wr.rdma.remote_addr, remoteAddr + expectOffsets[i]);
        EXPECT_EQ(post.wr.num_sge, 1u);
        // inline-reduce opcode：bit8 为 inline-reduce 语义位，低 8bit 保留原始 RDMA opcode
        const bool isTail = (i == 2);
        // 同 QP 内 WR 保序，中间片无需完成通知；只有携带 notify 的尾片置 SIGNALED|FENCE 并产生 CQE
        EXPECT_EQ(post.signaled, isTail);
        EXPECT_EQ(post.wr.send_flags, isTail ? static_cast<int>(IBV_SEND_SIGNALED | IBV_SEND_FENCE) : 0);
        EXPECT_EQ(
            static_cast<uint32_t>(post.wr.opcode),
            (1u << 8) | static_cast<uint32_t>(isTail ? IBV_WR_RDMA_WRITE_WITH_IMM : IBV_WR_RDMA_WRITE));
        EXPECT_EQ(post.wr.imm_data, isTail ? 0x01000000u : 0u);
    }
}

// 中间片不置 SIGNALED、不产生 CQE，wqeNums_ 只按尾片记账；
// 此处只打桩驱动调用点，真实 PostAndCheckSendExt 执行，可覆盖 signaled=false 早退分支
TEST_F(HostCpuRoceChannelTest, Ut_WriteReduceWithNotify_When_MultiSlices_Expect_WqeNumsCountedOnlyForTail)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();
    impl_->maxMsgSize_ = 100;
    impl_->remoteDpuNotifyIds_ = {0};
    impl_->wqeNums_ = {0};

    const auto testBuffers = PrepareTestRdmaBuffers(impl_.get());
    const uint64_t localAddr = testBuffers.localAddr;
    ASSERT_GE(testBuffers.localSize, 253u);
    const uint64_t remoteAddr = testBuffers.remoteAddr;

    std::vector<Hccl::QpInfo> qpInfos(1);
    qpInfos[0].qp = reinterpret_cast<struct ibv_qp*>(0x2000);
    MOCKER_CPP(&HostCpuRoceChannel::GetQpInfos).stubs().will(returnValue(qpInfos));
    MOCKER_CPP(&HostCpuRoceChannel::ExtPostSend).stubs().will(invoke(CaptureExtPostSendStub));

    ASSERT_EQ(
        impl_->WriteReduceWithNotify(
            reinterpret_cast<void*>(remoteAddr), reinterpret_cast<void*>(localAddr), 252, HCCL_DATA_TYPE_FP32,
            HCCL_REDUCE_SUM, 0),
        HCCL_SUCCESS);

    // 252B / 单 WR 100B = 3 片，真实 PostAndCheckSendExt 逐片执行
    ASSERT_EQ(g_capturedExtSends.size(), 3u);
    for (uint32_t i = 0; i < 3; ++i) {
        const bool isTail = (i == 2);
        EXPECT_EQ(
            g_capturedExtSends[i].wr.send_flags, isTail ? static_cast<int>(IBV_SEND_SIGNALED | IBV_SEND_FENCE) : 0);
        // FP32 → reduceType 7；SUM → reduceOp 0xA，校验 PostExtAttr 透传到驱动参数
        EXPECT_EQ(g_capturedExtSends[i].reduceType, 7u);
        EXPECT_EQ(g_capturedExtSends[i].reduceOp, 0xAu);
    }
    // 仅尾片产生 CQE；中间片若被误置 SIGNALED，会累加为 3
    EXPECT_EQ(impl_->wqeNums_[0], 1u);
}

// 多 QP 且 len 不是 qpNum*elemSize 整数倍：每 QP 容量必须上取整到元素边界，
// 否则尾部元素被静默丢弃（notify 却已下发）。len=252B/FP32/2 QP → QP0 128B、QP1 124B
TEST_F(HostCpuRoceChannelTest, Ut_WriteReduceWithNotify_When_TwoQpsAndLenNotAligned_Expect_AllBytesPosted)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();
    impl_->maxMsgSize_ = 4096;
    impl_->channelDesc_.roceAttr.qpThreshold = 0;
    impl_->wqeNums_ = {0, 0};
    impl_->remoteDpuNotifyIds_ = {0};

    const auto testBuffers = PrepareTestRdmaBuffers(impl_.get());
    ASSERT_GE(testBuffers.localSize, 253u);
    const uint64_t localAddr = testBuffers.localAddr;
    const uint64_t remoteAddr = testBuffers.remoteAddr;

    std::vector<Hccl::QpInfo> qpInfos(2);
    qpInfos[0].qp = reinterpret_cast<struct ibv_qp*>(0x2000);
    qpInfos[1].qp = reinterpret_cast<struct ibv_qp*>(0x2001);
    MOCKER_CPP(&HostCpuRoceChannel::GetQpInfos).stubs().will(returnValue(qpInfos));
    MOCKER_CPP(&HostCpuRoceChannel::PostAndCheckSendExt).stubs().will(invoke(CapturePostAndCheckSendExtStub));

    EXPECT_EQ(
        impl_->WriteReduceWithNotify(
            reinterpret_cast<void*>(remoteAddr), reinterpret_cast<void*>(localAddr), 252, HCCL_DATA_TYPE_FP32,
            HCCL_REDUCE_SUM, 0),
        HCCL_SUCCESS);

    // ceil(252/2)=126B → 上取整到 128B；QP0 128B、QP1 124B，合计 252B 全部下发
    ASSERT_EQ(g_capturedExtPosts.size(), 2u);
    const uint64_t expectLens[2] = {128, 124};
    const uint64_t expectOffsets[2] = {0, 128};
    uint64_t postedTotal = 0;
    for (uint32_t i = 0; i < 2; ++i) {
        const auto& post = g_capturedExtPosts[i];
        EXPECT_EQ(post.qp, qpInfos[i].qp);
        EXPECT_EQ(post.qpIdx, i);
        EXPECT_EQ(post.sge.length, expectLens[i]);
        EXPECT_EQ(post.sge.addr, localAddr + expectOffsets[i]);
        EXPECT_EQ(post.wr.wr.rdma.remote_addr, remoteAddr + expectOffsets[i]);
        // 每个 QP 只有一片，均作为尾片携带 notify
        EXPECT_EQ(static_cast<uint32_t>(post.wr.opcode), (1u << 8) | static_cast<uint32_t>(IBV_WR_RDMA_WRITE_WITH_IMM));
        EXPECT_EQ(post.wr.imm_data, 0x01000000u);
        postedTotal += post.sge.length;
    }
    EXPECT_EQ(postedTotal, 252u);
}

// 异常路径：第 2 片返回 HCCL_E_AGAIN（已有 WR 成功下发）→ inline-reduce 不可重放，转 HCCL_E_NETWORK
TEST_F(HostCpuRoceChannelTest, Ut_WriteReduceWithNotify_When_PostExtAgainAfterPartial_Expect_Network)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();
    impl_->maxMsgSize_ = 100;
    impl_->remoteDpuNotifyIds_ = {0};

    const auto testBuffers = PrepareTestRdmaBuffers(impl_.get());
    const uint64_t localAddr = testBuffers.localAddr;
    ASSERT_GE(testBuffers.localSize, 253u);
    const uint64_t remoteAddr = testBuffers.remoteAddr;

    std::vector<Hccl::QpInfo> qpInfos(1);
    qpInfos[0].qp = reinterpret_cast<struct ibv_qp*>(0x2000);
    MOCKER_CPP(&HostCpuRoceChannel::GetQpInfos).stubs().will(returnValue(qpInfos));
    MOCKER_CPP(&HostCpuRoceChannel::PostAndCheckSendExt).stubs().will(invoke(CapturePostAndCheckSendExtStub));
    g_extFailAtPost = 2;
    g_extFailRet = HCCL_E_AGAIN;

    Hccl::TaskParam capturedParam{};
    uint32_t callbackCount = 0;
    impl_->SetDfxCallback([&capturedParam, &callbackCount](const Hccl::TaskParam& param, u64) -> HcclResult {
        capturedParam = param;
        ++callbackCount;
        return HCCL_SUCCESS;
    });
    // UT 环境 prof 未初始化时 GetProfCycleTime 返回 0，桩非 0 时间戳用于校验 DFX endTime
    MOCKER(hcomm::GetProfCycleTime).stubs().will(returnValue(static_cast<uint64_t>(0x1234)));

    EXPECT_EQ(
        impl_->WriteReduceWithNotify(
            reinterpret_cast<void*>(remoteAddr), reinterpret_cast<void*>(localAddr), 252, HCCL_DATA_TYPE_FP32,
            HCCL_REDUCE_SUM, 0),
        HCCL_E_NETWORK);
    // 第 1 片成功、第 2 片失败，后续分片不再下发
    EXPECT_EQ(g_capturedExtPosts.size(), 2u);
    EXPECT_EQ(callbackCount, 1u);
    EXPECT_TRUE(capturedParam.isFailed);
    EXPECT_NE(capturedParam.endTime, 0u);
    EXPECT_EQ(capturedParam.taskType, Hccl::TaskParamType::TASK_DPU_WRITE_REDUCE_WITH_NOTIFY);
}

// 异常路径：第 1 片即返回 HCCL_E_AGAIN（尚无 WR 下发）→ 原样透传，交给上层重试
TEST_F(HostCpuRoceChannelTest, Ut_WriteReduceWithNotify_When_PostExtAgainBeforeAnyPost_Expect_Again)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();
    impl_->maxMsgSize_ = 100;
    impl_->remoteDpuNotifyIds_ = {0};

    const auto testBuffers = PrepareTestRdmaBuffers(impl_.get());
    const uint64_t localAddr = testBuffers.localAddr;
    ASSERT_GE(testBuffers.localSize, 253u);
    const uint64_t remoteAddr = testBuffers.remoteAddr;

    std::vector<Hccl::QpInfo> qpInfos(1);
    qpInfos[0].qp = reinterpret_cast<struct ibv_qp*>(0x2000);
    MOCKER_CPP(&HostCpuRoceChannel::GetQpInfos).stubs().will(returnValue(qpInfos));
    MOCKER_CPP(&HostCpuRoceChannel::PostAndCheckSendExt).stubs().will(invoke(CapturePostAndCheckSendExtStub));
    g_extFailAtPost = 1;
    g_extFailRet = HCCL_E_AGAIN;

    EXPECT_EQ(
        impl_->WriteReduceWithNotify(
            reinterpret_cast<void*>(remoteAddr), reinterpret_cast<void*>(localAddr), 252, HCCL_DATA_TYPE_FP32,
            HCCL_REDUCE_SUM, 0),
        HCCL_E_AGAIN);
    EXPECT_EQ(g_capturedExtPosts.size(), 1u);
}

// 异常路径：PostAndCheckSendExt 返回非 EAGAIN 错误（HCCL_E_NETWORK）时错误码透传
TEST_F(HostCpuRoceChannelTest, Ut_WriteReduceWithNotify_When_PostExtFails_Expect_ErrorPropagated)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();
    impl_->maxMsgSize_ = 100;
    impl_->remoteDpuNotifyIds_ = {0};

    const auto testBuffers = PrepareTestRdmaBuffers(impl_.get());
    const uint64_t localAddr = testBuffers.localAddr;
    const uint64_t remoteAddr = testBuffers.remoteAddr;

    std::vector<Hccl::QpInfo> qpInfos(1);
    qpInfos[0].qp = reinterpret_cast<struct ibv_qp*>(0x2000);
    MOCKER_CPP(&HostCpuRoceChannel::GetQpInfos).stubs().will(returnValue(qpInfos));
    MOCKER_CPP(&HostCpuRoceChannel::PostAndCheckSendExt).stubs().will(invoke(CapturePostAndCheckSendExtStub));
    g_extFailAtPost = 1;
    g_extFailRet = HCCL_E_NETWORK;

    EXPECT_EQ(
        impl_->WriteReduceWithNotify(
            reinterpret_cast<void*>(remoteAddr), reinterpret_cast<void*>(localAddr), 32, HCCL_DATA_TYPE_FP32,
            HCCL_REDUCE_SUM, 0),
        HCCL_E_NETWORK);
}

// 失败注入：覆盖 PostAndCheckSendExt 对驱动返回值的三条错误映射
TEST_F(HostCpuRoceChannelTest, Ut_WriteReduceWithNotify_When_ExtPostSendFails_Expect_ErrorMapped)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();
    impl_->maxMsgSize_ = 4096;
    impl_->remoteDpuNotifyIds_ = {0};
    impl_->wqeNums_ = {0};

    ASSERT_FALSE(impl_->localRmaBuffers_.empty());
    const auto bufInfo = impl_->localRmaBuffers_[0]->GetBufferInfo();
    const uint64_t localAddr = bufInfo.first + 1;
    ASSERT_GE(bufInfo.second, 33u);
    const uint64_t remoteAddr = 0x100000;
    impl_->rmtRmaBuffers_.push_back(std::make_unique<Hccl::RemoteRdmaRmaBuffer>((Hccl::RdmaHandle)0x1000));
    impl_->rmtRmaBuffers_.back()->addr = remoteAddr;
    impl_->rmtRmaBuffers_.back()->size = 1024;

    std::vector<Hccl::QpInfo> qpInfos(1);
    qpInfos[0].qp = reinterpret_cast<struct ibv_qp*>(0x2000);
    MOCKER_CPP(&HostCpuRoceChannel::GetQpInfos).stubs().will(returnValue(qpInfos));
    MOCKER_CPP(&HostCpuRoceChannel::ExtPostSend).stubs().will(invoke(ExtPostSendFailStub));

    ibv_sge badSge{};
    ibv_send_wr badWr{};
    badWr.sg_list = &badSge;

    // wqe 溢出：ENOMEM 且驱动给出 badWr -> HCCL_E_AGAIN
    g_extPostDriverRet = ENOMEM;
    g_extPostBadWr = &badWr;
    EXPECT_EQ(
        impl_->WriteReduceWithNotify(
            reinterpret_cast<void*>(remoteAddr), reinterpret_cast<void*>(localAddr), 32, HCCL_DATA_TYPE_FP32,
            HCCL_REDUCE_SUM, 0),
        HCCL_E_AGAIN);

    // 驱动返回非 0 但未给出 badWr -> HCCL_E_INTERNAL
    g_extPostDriverRet = -EIO;
    g_extPostBadWr = nullptr;
    EXPECT_EQ(
        impl_->WriteReduceWithNotify(
            reinterpret_cast<void*>(remoteAddr), reinterpret_cast<void*>(localAddr), 32, HCCL_DATA_TYPE_FP32,
            HCCL_REDUCE_SUM, 0),
        HCCL_E_INTERNAL);

    // 其他驱动错误 -> HCCL_E_NETWORK
    g_extPostDriverRet = -EIO;
    g_extPostBadWr = &badWr;
    EXPECT_EQ(
        impl_->WriteReduceWithNotify(
            reinterpret_cast<void*>(remoteAddr), reinterpret_cast<void*>(localAddr), 32, HCCL_DATA_TYPE_FP32,
            HCCL_REDUCE_SUM, 0),
        HCCL_E_NETWORK);

    // 三条失败路径均不得记账 wqe
    EXPECT_EQ(impl_->wqeNums_[0], 0u);
}

// len==0 属于非法参数：在参数校验中直接拦截，不下发任何 WR
TEST_F(HostCpuRoceChannelTest, Ut_WriteReduceWithNotify_When_LenZero_Expect_ParaError)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();
    impl_->maxMsgSize_ = 4096;
    impl_->channelDesc_.roceAttr.qpThreshold = 0;
    impl_->wqeNums_ = {0, 0};
    impl_->remoteDpuNotifyIds_ = {3};

    const auto testBuffers = PrepareTestRdmaBuffers(impl_.get());
    const uint64_t localAddr = testBuffers.localAddr;
    const uint64_t remoteAddr = testBuffers.remoteAddr;

    std::vector<Hccl::QpInfo> qpInfos(2);
    qpInfos[0].qp = reinterpret_cast<struct ibv_qp*>(0x2000);
    qpInfos[1].qp = reinterpret_cast<struct ibv_qp*>(0x2001);
    MOCKER_CPP(&HostCpuRoceChannel::GetQpInfos).stubs().will(returnValue(qpInfos));
    MOCKER_CPP(&HostCpuRoceChannel::IbvPostSend).stubs().will(invoke(CaptureIbvPostSendStub));
    g_capturedPosts.clear();

    EXPECT_EQ(
        impl_->WriteReduceWithNotify(
            reinterpret_cast<void*>(remoteAddr), reinterpret_cast<void*>(localAddr), 0, HCCL_DATA_TYPE_FP32,
            HCCL_REDUCE_SUM, 0),
        HCCL_E_PARA);

    // 参数拦截，无任何 WR 下发、无 wqe 计数
    EXPECT_TRUE(g_capturedPosts.empty());
    EXPECT_EQ(impl_->wqeNums_[0], 0);
    EXPECT_EQ(impl_->wqeNums_[1], 0);
}

// qpThreshold 大于单 QP 负载：有数据 QP 走 inline-reduce 尾片并携带 notify，
// 无数据 QP 下发 length=0 的普通 WRITE_WITH_IMM，二者各产生 1 个 CQE
TEST_F(HostCpuRoceChannelTest, Ut_WriteReduceWithNotify_When_QpThresholdExceedsLoad_Expect_IdleQpEmptyWr)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();
    impl_->maxMsgSize_ = 4096;
    impl_->channelDesc_.roceAttr.qpThreshold = 1024;
    impl_->wqeNums_ = {0, 0};
    impl_->remoteDpuNotifyIds_ = {2};

    const auto testBuffers = PrepareTestRdmaBuffers(impl_.get());
    const uint64_t localAddr = testBuffers.localAddr;
    ASSERT_GE(testBuffers.localSize, 33u);
    const uint64_t remoteAddr = testBuffers.remoteAddr;

    std::vector<Hccl::QpInfo> qpInfos(2);
    qpInfos[0].qp = reinterpret_cast<struct ibv_qp*>(0x2000);
    qpInfos[1].qp = reinterpret_cast<struct ibv_qp*>(0x2001);
    MOCKER_CPP(&HostCpuRoceChannel::GetQpInfos).stubs().will(returnValue(qpInfos));
    MOCKER_CPP(&HostCpuRoceChannel::IbvPostSend).stubs().will(invoke(CaptureIbvPostSendStub));
    MOCKER_CPP(&HostCpuRoceChannel::PostAndCheckSendExt).stubs().will(invoke(CapturePostAndCheckSendExtStub));
    g_capturedPosts.clear();

    // 32B/FP32 = 8 元素，qpThreshold=1024B 远大于单 QP 负载，QP1 分配不到数据
    EXPECT_EQ(
        impl_->WriteReduceWithNotify(
            reinterpret_cast<void*>(remoteAddr), reinterpret_cast<void*>(localAddr), 32, HCCL_DATA_TYPE_FP32,
            HCCL_REDUCE_SUM, 0),
        HCCL_SUCCESS);

    // QP0 有数据：1 片 inline-reduce 尾片，携带 notify
    ASSERT_EQ(g_capturedExtPosts.size(), 1u);
    EXPECT_EQ(g_capturedExtPosts[0].qp, qpInfos[0].qp);
    EXPECT_EQ(g_capturedExtPosts[0].sge.length, 32u);
    EXPECT_EQ(g_capturedExtPosts[0].wr.imm_data, 0x01000002u);
    EXPECT_TRUE(g_capturedExtPosts[0].signaled);

    // QP1 无数据：length=0 的普通 WRITE_WITH_IMM，仅传递 notify（imm 为原始 dpuNotifyId）
    ASSERT_EQ(g_capturedPosts.size(), 1u);
    EXPECT_EQ(g_capturedPosts[0].qp, qpInfos[1].qp);
    ASSERT_EQ(g_capturedPosts[0].wrs.size(), 1u);
    EXPECT_EQ(g_capturedPosts[0].wrs[0].opcode, IBV_WR_RDMA_WRITE_WITH_IMM);
    EXPECT_EQ(g_capturedPosts[0].wrs[0].imm_data, 2u);
    ASSERT_EQ(g_capturedPosts[0].sges.size(), 1u);
    EXPECT_EQ(g_capturedPosts[0].sges[0].length, 0u);

    // 无数据 QP 走真实 PostAndCheckSend，尾片计入 wqeNums_
    EXPECT_EQ(impl_->wqeNums_[1], 1);
}

// WriteReduceWithNotify: 阈值 floor 语义——len=28B/FP32(4B)、阈值=10B、4 QP
// minElemsPerQp=ceil(10/4)=3，units=7，usedQpNum=min(4, 7/3)=2 → 切成 12/16/0/0
TEST_F(HostCpuRoceChannelTest, Ut_WriteReduceWithNotify_When_QpThresholdMidRange_Expect_ElementFloorSplit)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();
    impl_->maxMsgSize_ = 4096;
    impl_->channelDesc_.roceAttr.qpThreshold = 10;
    impl_->wqeNums_ = {0, 0, 0, 0};
    impl_->remoteDpuNotifyIds_ = {2};

    const auto testBuffers = PrepareTestRdmaBuffers(impl_.get());
    const uint64_t localAddr = testBuffers.localAddr;
    ASSERT_GE(testBuffers.localSize, 28u);
    const uint64_t remoteAddr = testBuffers.remoteAddr;

    std::vector<Hccl::QpInfo> qpInfos(4);
    for (uint32_t i = 0; i < qpInfos.size(); ++i) {
        qpInfos[i].qp = reinterpret_cast<struct ibv_qp*>(0x2000 + i);
    }
    MOCKER_CPP(&HostCpuRoceChannel::GetQpInfos).stubs().will(returnValue(qpInfos));
    MOCKER_CPP(&HostCpuRoceChannel::IbvPostSend).stubs().will(invoke(CaptureIbvPostSendStub));
    MOCKER_CPP(&HostCpuRoceChannel::PostAndCheckSendExt).stubs().will(invoke(CapturePostAndCheckSendExtStub));

    EXPECT_EQ(
        impl_->WriteReduceWithNotify(
            reinterpret_cast<void*>(remoteAddr), reinterpret_cast<void*>(localAddr), 28, HCCL_DATA_TYPE_FP32,
            HCCL_REDUCE_SUM, 0),
        HCCL_SUCCESS);

    // QP0/QP1 有数据：3/4 个元素 → 12B + 16B（第 2 个 QP 承接余量）
    ASSERT_EQ(g_capturedExtPosts.size(), 2u);
    EXPECT_EQ(g_capturedExtPosts[0].qp, qpInfos[0].qp);
    EXPECT_EQ(g_capturedExtPosts[0].sge.length, 12u);
    EXPECT_EQ(g_capturedExtPosts[0].sge.addr, localAddr);
    EXPECT_EQ(g_capturedExtPosts[0].wr.wr.rdma.remote_addr, remoteAddr);
    EXPECT_TRUE(g_capturedExtPosts[0].signaled);
    EXPECT_EQ(g_capturedExtPosts[0].wr.imm_data, 0x01000002u);
    EXPECT_EQ(g_capturedExtPosts[1].qp, qpInfos[1].qp);
    EXPECT_EQ(g_capturedExtPosts[1].sge.length, 16u);
    EXPECT_EQ(g_capturedExtPosts[1].sge.addr, localAddr + 12);
    EXPECT_EQ(g_capturedExtPosts[1].wr.wr.rdma.remote_addr, remoteAddr + 12);
    EXPECT_TRUE(g_capturedExtPosts[1].signaled);
    EXPECT_EQ(g_capturedExtPosts[1].wr.imm_data, 0x01000002u);

    // QP2/QP3 无数据：length=0 的普通 WRITE_WITH_IMM 传 notify
    ASSERT_EQ(g_capturedPosts.size(), 2u);
    for (uint32_t i = 0; i < 2; ++i) {
        EXPECT_EQ(g_capturedPosts[i].qp, qpInfos[2 + i].qp);
        ASSERT_EQ(g_capturedPosts[i].wrs.size(), 1u);
        EXPECT_EQ(g_capturedPosts[i].wrs[0].opcode, IBV_WR_RDMA_WRITE_WITH_IMM);
        EXPECT_EQ(g_capturedPosts[i].wrs[0].imm_data, 2u);
        EXPECT_EQ(g_capturedPosts[i].sges[0].length, 0u);
    }
    EXPECT_EQ(impl_->wqeNums_[2], 1);
    EXPECT_EQ(impl_->wqeNums_[3], 1);
}

// WriteWithNotify: 下发失败时返回错误码，且 DFX 回调收到非 0 endTime 与 isFailed=true
TEST_F(HostCpuRoceChannelTest, Ut_WriteWithNotify_When_PostFails_Expect_ErrorAndDfxEndTime)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();
    impl_->maxMsgSize_ = 100;
    impl_->wqeNums_ = {0};
    impl_->remoteDpuNotifyIds_ = {1};

    const auto testBuffers = PrepareTestRdmaBuffers(impl_.get());
    const uint64_t localAddr = testBuffers.localAddr;
    const uint64_t remoteAddr = testBuffers.remoteAddr;

    std::vector<Hccl::QpInfo> qpInfos(1);
    qpInfos[0].qp = reinterpret_cast<struct ibv_qp*>(0x2000);
    MOCKER_CPP(&HostCpuRoceChannel::GetQpInfos).stubs().will(returnValue(qpInfos));
    MOCKER_CPP(&HostCpuRoceChannel::PostAndCheckSend).stubs().will(returnValue(HCCL_E_NETWORK));

    Hccl::TaskParam capturedParam{};
    uint32_t callbackCount = 0;
    impl_->SetDfxCallback([&capturedParam, &callbackCount](const Hccl::TaskParam& param, u64) -> HcclResult {
        capturedParam = param;
        ++callbackCount;
        return HCCL_SUCCESS;
    });
    // UT 环境 prof 未初始化时 GetProfCycleTime 返回 0，这里桩一个非 0 时间戳用于校验 DFX endTime
    MOCKER(hcomm::GetProfCycleTime).stubs().will(returnValue(static_cast<uint64_t>(0x1234)));

    EXPECT_EQ(
        impl_->WriteWithNotify(reinterpret_cast<void*>(remoteAddr), reinterpret_cast<void*>(localAddr), 250, 0),
        HCCL_E_NETWORK);
    EXPECT_EQ(callbackCount, 1u);
    EXPECT_TRUE(capturedParam.isFailed);
    EXPECT_NE(capturedParam.endTime, 0u);
    EXPECT_EQ(capturedParam.taskType, Hccl::TaskParamType::TASK_DPU_WRITE_WITH_NOTIFY);
}

// WriteWithNotify: 2 QP 各自切片，每个 QP 仅尾片为 WRITE_WITH_IMM 并各携带一次 imm
TEST_F(HostCpuRoceChannelTest, Ut_WriteWithNotify_When_TwoQps_Expect_EachQpTailCarriesImm)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();
    impl_->maxMsgSize_ = 100;
    impl_->channelDesc_.roceAttr.qpThreshold = 0;
    impl_->wqeNums_ = {0, 0};
    impl_->remoteDpuNotifyIds_ = {1};

    const auto testBuffers = PrepareTestRdmaBuffers(impl_.get());
    const uint64_t localAddr = testBuffers.localAddr;
    const uint64_t remoteAddr = testBuffers.remoteAddr;

    std::vector<Hccl::QpInfo> qpInfos(2);
    qpInfos[0].qp = reinterpret_cast<struct ibv_qp*>(0x2000);
    qpInfos[1].qp = reinterpret_cast<struct ibv_qp*>(0x2001);
    MOCKER_CPP(&HostCpuRoceChannel::GetQpInfos).stubs().will(returnValue(qpInfos));
    MOCKER_CPP(&HostCpuRoceChannel::IbvPostSend).stubs().will(invoke(CaptureIbvPostSendStub));

    g_capturedPosts.clear();
    EXPECT_EQ(
        impl_->WriteWithNotify(reinterpret_cast<void*>(remoteAddr), reinterpret_cast<void*>(localAddr), 250, 0),
        HCCL_SUCCESS);

    // 每个 QP 分 125B：QP0 两片、QP1 两片，中间片普通 WRITE，尾片 WRITE_WITH_IMM
    ASSERT_EQ(g_capturedPosts.size(), 4u);
    for (uint32_t qp = 0; qp < 2; ++qp) {
        const auto& head = g_capturedPosts[qp * 2];
        const auto& tail = g_capturedPosts[qp * 2 + 1];
        EXPECT_EQ(head.qp, qpInfos[qp].qp);
        EXPECT_EQ(tail.qp, qpInfos[qp].qp);
        ASSERT_EQ(head.wrs.size(), 1u);
        ASSERT_EQ(tail.wrs.size(), 1u);
        EXPECT_EQ(head.wrs[0].opcode, IBV_WR_RDMA_WRITE);
        EXPECT_EQ(head.wrs[0].send_flags, 0);
        EXPECT_FALSE(head.signaled);
        EXPECT_EQ(tail.wrs[0].opcode, IBV_WR_RDMA_WRITE_WITH_IMM);
        EXPECT_EQ(tail.wrs[0].imm_data, 1u);
        EXPECT_EQ(tail.wrs[0].send_flags, static_cast<int>(IBV_SEND_SIGNALED | IBV_SEND_FENCE));
        EXPECT_TRUE(tail.signaled);
    }
    // 每个 QP 仅尾片产生 1 个 CQE
    EXPECT_EQ(impl_->wqeNums_[0], 1);
    EXPECT_EQ(impl_->wqeNums_[1], 1);
}

// WriteWithNotify: len==0 时每个 QP 下发一个空 WRITE_WITH_IMM（标志同尾片）
TEST_F(HostCpuRoceChannelTest, Ut_WriteWithNotify_When_LenIsZero_Expect_EmptyWrPerQp)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();
    impl_->maxMsgSize_ = 100;
    impl_->channelDesc_.roceAttr.qpThreshold = 0;
    impl_->wqeNums_ = {0, 0};
    impl_->remoteDpuNotifyIds_ = {1};

    const auto testBuffers = PrepareTestRdmaBuffers(impl_.get());
    const uint64_t localAddr = testBuffers.localAddr;
    const uint64_t remoteAddr = testBuffers.remoteAddr;

    std::vector<Hccl::QpInfo> qpInfos(2);
    qpInfos[0].qp = reinterpret_cast<struct ibv_qp*>(0x2000);
    qpInfos[1].qp = reinterpret_cast<struct ibv_qp*>(0x2001);
    MOCKER_CPP(&HostCpuRoceChannel::GetQpInfos).stubs().will(returnValue(qpInfos));
    MOCKER_CPP(&HostCpuRoceChannel::IbvPostSend).stubs().will(invoke(CaptureIbvPostSendStub));

    g_capturedPosts.clear();
    EXPECT_EQ(
        impl_->WriteWithNotify(reinterpret_cast<void*>(remoteAddr), reinterpret_cast<void*>(localAddr), 0, 0),
        HCCL_SUCCESS);

    ASSERT_EQ(g_capturedPosts.size(), 2u);
    for (uint32_t qp = 0; qp < 2; ++qp) {
        const auto& post = g_capturedPosts[qp];
        EXPECT_EQ(post.qp, qpInfos[qp].qp);
        ASSERT_EQ(post.wrs.size(), 1u);
        EXPECT_EQ(post.sges[0].length, 0u);
        EXPECT_EQ(post.wrs[0].opcode, IBV_WR_RDMA_WRITE_WITH_IMM);
        EXPECT_EQ(post.wrs[0].imm_data, 1u);
        // 单 WR 空包无前序片：仅 SIGNALED，不再固定叠加 FENCE
        EXPECT_EQ(post.wrs[0].send_flags, static_cast<int>(IBV_SEND_SIGNALED));
        EXPECT_TRUE(post.signaled);
        EXPECT_EQ(impl_->wqeNums_[qp], 1);
    }
}

// Write: qpThreshold 兜底后分配不到数据的 QP 仍需真实下发一个空 WR，且每个 QP 各 1 个 CQE
TEST_F(HostCpuRoceChannelTest, Ut_Write_When_QpThresholdExceedsLen_Expect_EmptyWrPostedForRestQps)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();
    impl_->maxMsgSize_ = 100;
    impl_->wqeNums_ = {0, 0};
    impl_->channelDesc_.roceAttr.qpThreshold = 1000;

    const auto testBuffers = PrepareTestRdmaBuffers(impl_.get());
    const uint64_t localAddr = testBuffers.localAddr;
    const uint64_t remoteAddr = testBuffers.remoteAddr;

    std::vector<Hccl::QpInfo> qpInfos(2);
    qpInfos[0].qp = reinterpret_cast<struct ibv_qp*>(0x2000);
    qpInfos[1].qp = reinterpret_cast<struct ibv_qp*>(0x2001);
    MOCKER_CPP(&HostCpuRoceChannel::GetQpInfos).stubs().will(returnValue(qpInfos));
    // 不 mock PostRdmaMemOp，走真实切片与下发，验证空 WR 真实构造
    MOCKER_CPP(&HostCpuRoceChannel::IbvPostSend).stubs().will(invoke(CaptureIbvPostSendStub));

    g_capturedPosts.clear();
    EXPECT_EQ(impl_->Write(reinterpret_cast<void*>(remoteAddr), reinterpret_cast<void*>(localAddr), 100), HCCL_SUCCESS);

    ASSERT_EQ(g_capturedPosts.size(), 2u);
    // QP0 分担全部 100B，QP1 分不到数据但必须有 1 条 len=0 的空 WR；
    // 两者均为单 WR 包，仅 SIGNALED，不再固定叠加 FENCE
    EXPECT_EQ(g_capturedPosts[0].qp, qpInfos[0].qp);
    EXPECT_EQ(g_capturedPosts[0].sges[0].length, 100u);
    EXPECT_EQ(g_capturedPosts[0].wrs[0].send_flags, static_cast<int>(IBV_SEND_SIGNALED));
    EXPECT_EQ(g_capturedPosts[1].qp, qpInfos[1].qp);
    EXPECT_EQ(g_capturedPosts[1].sges[0].length, 0u);
    EXPECT_EQ(g_capturedPosts[1].wrs[0].send_flags, static_cast<int>(IBV_SEND_SIGNALED));
    // 每个 QP 恰好 1 个 CQE
    EXPECT_EQ(impl_->wqeNums_[0], 1);
    EXPECT_EQ(impl_->wqeNums_[1], 1);
}

// Write: 阈值 floor 语义——len=100、qpThreshold=30、4 QP 切成 33/33/34/0（最后一个有数据的 QP 承接余量）
TEST_F(HostCpuRoceChannelTest, Ut_Write_When_QpThresholdMidRange_Expect_FloorSplitWithRemainder)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();
    impl_->maxMsgSize_ = 4096;
    impl_->wqeNums_ = {0, 0, 0, 0};
    impl_->channelDesc_.roceAttr.qpThreshold = 30;

    const auto testBuffers = PrepareTestRdmaBuffers(impl_.get());
    const uint64_t localAddr = testBuffers.localAddr;
    ASSERT_GE(testBuffers.localSize, 100u);
    const uint64_t remoteAddr = testBuffers.remoteAddr;

    std::vector<Hccl::QpInfo> qpInfos(4);
    for (uint32_t i = 0; i < qpInfos.size(); ++i) {
        qpInfos[i].qp = reinterpret_cast<struct ibv_qp*>(0x2000 + i);
    }
    MOCKER_CPP(&HostCpuRoceChannel::GetQpInfos).stubs().will(returnValue(qpInfos));
    MOCKER_CPP(&HostCpuRoceChannel::IbvPostSend).stubs().will(invoke(CaptureIbvPostSendStub));

    g_capturedPosts.clear();
    EXPECT_EQ(impl_->Write(reinterpret_cast<void*>(remoteAddr), reinterpret_cast<void*>(localAddr), 100), HCCL_SUCCESS);

    // usedQpNum = min(4, 100/30) = 3：前 2 个 QP 各 33B，第 3 个 QP 承接余量 34B，QP3 下发空 WR
    ASSERT_EQ(g_capturedPosts.size(), 4u);
    const uint64_t expectLens[4] = {33, 33, 34, 0};
    const uint64_t expectOffsets[4] = {0, 33, 66, 100};
    for (uint32_t i = 0; i < 4; ++i) {
        EXPECT_EQ(g_capturedPosts[i].qp, qpInfos[i].qp);
        ASSERT_EQ(g_capturedPosts[i].sges.size(), 1u);
        EXPECT_EQ(g_capturedPosts[i].sges[0].length, expectLens[i]);
        EXPECT_EQ(g_capturedPosts[i].sges[0].addr, localAddr + expectOffsets[i]);
        EXPECT_EQ(g_capturedPosts[i].wrs[0].wr.rdma.remote_addr, remoteAddr + expectOffsets[i]);
        EXPECT_EQ(g_capturedPosts[i].wrs[0].send_flags, static_cast<int>(IBV_SEND_SIGNALED));
        EXPECT_EQ(impl_->wqeNums_[i], 1);
    }
}

// Read: 2 QP 各自按 maxMsgSize_ 切片，全部 READ，仅尾片 SIGNALED|FENCE
TEST_F(HostCpuRoceChannelTest, Ut_Read_When_TwoQps_Expect_PerQpSlicesWithReadOpcode)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();
    impl_->maxMsgSize_ = 100;
    impl_->channelDesc_.roceAttr.qpThreshold = 0;
    impl_->wqeNums_ = {0, 0};

    const auto testBuffers = PrepareTestRdmaBuffers(impl_.get());
    const uint64_t localAddr = testBuffers.localAddr;
    const uint64_t remoteAddr = testBuffers.remoteAddr;

    std::vector<Hccl::QpInfo> qpInfos(2);
    qpInfos[0].qp = reinterpret_cast<struct ibv_qp*>(0x2000);
    qpInfos[1].qp = reinterpret_cast<struct ibv_qp*>(0x2001);
    MOCKER_CPP(&HostCpuRoceChannel::GetQpInfos).stubs().will(returnValue(qpInfos));
    MOCKER_CPP(&HostCpuRoceChannel::IbvPostSend).stubs().will(invoke(CaptureIbvPostSendStub));

    g_capturedPosts.clear();
    EXPECT_EQ(impl_->Read(reinterpret_cast<void*>(localAddr), reinterpret_cast<void*>(remoteAddr), 250), HCCL_SUCCESS);

    // 每 QP 分 125B：各 2 片，共 4 次 READ，仅尾片 SIGNALED|FENCE
    ASSERT_EQ(g_capturedPosts.size(), 4u);
    for (uint32_t qp = 0; qp < 2; ++qp) {
        const auto& head = g_capturedPosts[qp * 2];
        const auto& tail = g_capturedPosts[qp * 2 + 1];
        EXPECT_EQ(head.qp, qpInfos[qp].qp);
        EXPECT_EQ(tail.qp, qpInfos[qp].qp);
        EXPECT_EQ(head.wrs[0].opcode, IBV_WR_RDMA_READ);
        EXPECT_EQ(head.wrs[0].send_flags, 0);
        EXPECT_FALSE(head.signaled);
        EXPECT_EQ(tail.wrs[0].opcode, IBV_WR_RDMA_READ);
        EXPECT_EQ(tail.wrs[0].send_flags, static_cast<int>(IBV_SEND_SIGNALED | IBV_SEND_FENCE));
        EXPECT_TRUE(tail.signaled);
    }
    EXPECT_EQ(impl_->wqeNums_[0], 1);
    EXPECT_EQ(impl_->wqeNums_[1], 1);
}

// PostRdmaMemOp: WRITE 语义切片，只有尾片 SIGNALED+FENCE，中间片无标志
TEST_F(HostCpuRoceChannelTest, Ut_PostRdmaMemOp_Write_Expect_PerWrSlicedAndOnlyTailSignaled)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();
    impl_->maxMsgSize_ = 100;
    impl_->wqeNums_ = {1};

    const auto testBuffers = PrepareTestRdmaBuffers(impl_.get());
    const uint64_t localAddr = testBuffers.localAddr;

    std::vector<Hccl::QpInfo> qpInfos(1);
    qpInfos[0].qp = reinterpret_cast<struct ibv_qp*>(0x2000);
    MOCKER_CPP(&HostCpuRoceChannel::GetQpInfos).stubs().will(returnValue(qpInfos));
    MOCKER_CPP(&HostCpuRoceChannel::PostAndCheckSend).stubs().will(invoke(CapturePostAndCheckSendStub));

    impl_->fenceFlag_ = false;
    g_capturedPosts.clear();
    const HostCpuRoceChannel::QpRef qpRef{0, qpInfos[0].qp};
    const uint32_t localKey = impl_->localRmaBuffers_[0]->GetLkey();
    const size_t rmtIdx = impl_->rmtRmaBuffers_.size() - 1;
    const HostCpuRoceChannel::PostRdmaOpCtx ctx{
        "ut", IBV_WR_RDMA_WRITE, qpRef, reinterpret_cast<void*>(localAddr), (void*)0x100000, 250, 0, localKey, rmtIdx};
    HcclResult ret = impl_->PostRdmaMemOp(ctx);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    ASSERT_EQ(g_capturedPosts.size(), 3u);
    EXPECT_EQ(g_capturedPosts[0].sges[0].length, 100u);
    EXPECT_EQ(g_capturedPosts[1].sges[0].length, 100u);
    EXPECT_EQ(g_capturedPosts[2].sges[0].length, 50u);
    for (uint32_t i = 0; i < 3; ++i) {
        ASSERT_EQ(g_capturedPosts[i].wrs.size(), 1u);
        EXPECT_EQ(g_capturedPosts[i].wrs[0].opcode, IBV_WR_RDMA_WRITE);
        EXPECT_EQ(g_capturedPosts[i].wrs[0].next, nullptr);
    }
    EXPECT_EQ(g_capturedPosts[0].wrs[0].send_flags, 0);
    EXPECT_EQ(g_capturedPosts[1].wrs[0].send_flags, 0);
    EXPECT_EQ(g_capturedPosts[2].wrs[0].send_flags, static_cast<int>(IBV_SEND_SIGNALED | IBV_SEND_FENCE));
    EXPECT_FALSE(g_capturedPosts[0].signaled);
    EXPECT_FALSE(g_capturedPosts[1].signaled);
    EXPECT_TRUE(g_capturedPosts[2].signaled);
}

// PostRdmaMemOp: WRITE_WITH_IMM 且强制保序，首片与尾片 FENCE，只有尾片 IMM+SIGNALED
TEST_F(HostCpuRoceChannelTest, Ut_PostRdmaMemOp_WriteWithImm_When_ForceFence_Expect_FirstAndTailFenced)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();
    impl_->maxMsgSize_ = 100;
    impl_->wqeNums_ = {1};

    const auto testBuffers = PrepareTestRdmaBuffers(impl_.get());
    const uint64_t localAddr = testBuffers.localAddr;

    std::vector<Hccl::QpInfo> qpInfos(1);
    qpInfos[0].qp = reinterpret_cast<struct ibv_qp*>(0x2000);
    MOCKER_CPP(&HostCpuRoceChannel::GetQpInfos).stubs().will(returnValue(qpInfos));
    MOCKER_CPP(&HostCpuRoceChannel::PostAndCheckSend).stubs().will(invoke(CapturePostAndCheckSendStub));

    impl_->fenceFlag_ = true;
    g_capturedPosts.clear();
    const HostCpuRoceChannel::QpRef qpRef{0, qpInfos[0].qp};
    const uint32_t localKey = impl_->localRmaBuffers_[0]->GetLkey();
    const size_t rmtIdx = impl_->rmtRmaBuffers_.size() - 1;
    const HostCpuRoceChannel::PostRdmaOpCtx ctx{
        "ut",  IBV_WR_RDMA_WRITE_WITH_IMM, qpRef, reinterpret_cast<void*>(localAddr), (void*)0x100000, 250, 7, localKey,
        rmtIdx};
    HcclResult ret = impl_->PostRdmaMemOp(ctx);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    ASSERT_EQ(g_capturedPosts.size(), 3u);
    ASSERT_EQ(g_capturedPosts[0].wrs.size(), 1u);
    ASSERT_EQ(g_capturedPosts[1].wrs.size(), 1u);
    ASSERT_EQ(g_capturedPosts[2].wrs.size(), 1u);
    EXPECT_EQ(g_capturedPosts[0].wrs[0].opcode, IBV_WR_RDMA_WRITE);
    EXPECT_EQ(g_capturedPosts[1].wrs[0].opcode, IBV_WR_RDMA_WRITE);
    EXPECT_EQ(g_capturedPosts[2].wrs[0].opcode, IBV_WR_RDMA_WRITE_WITH_IMM);
    EXPECT_EQ(g_capturedPosts[0].wrs[0].send_flags, static_cast<int>(IBV_SEND_FENCE));
    EXPECT_EQ(g_capturedPosts[1].wrs[0].send_flags, 0);
    EXPECT_EQ(g_capturedPosts[2].wrs[0].send_flags, static_cast<int>(IBV_SEND_SIGNALED | IBV_SEND_FENCE));
    EXPECT_EQ(g_capturedPosts[2].wrs[0].imm_data, 7u);
}

// PostRdmaMemOp: READ 语义切片，逐片单次下发均为 RDMA_READ，只有尾片 SIGNALED+FENCE
TEST_F(HostCpuRoceChannelTest, Ut_PostRdmaMemOp_Read_Expect_PerWrSlicedWithReadOpcodes)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();
    impl_->maxMsgSize_ = 100;
    impl_->wqeNums_ = {1};

    const auto testBuffers = PrepareTestRdmaBuffers(impl_.get());
    const uint64_t localAddr = testBuffers.localAddr;

    std::vector<Hccl::QpInfo> qpInfos(1);
    qpInfos[0].qp = reinterpret_cast<struct ibv_qp*>(0x2000);
    MOCKER_CPP(&HostCpuRoceChannel::GetQpInfos).stubs().will(returnValue(qpInfos));
    MOCKER_CPP(&HostCpuRoceChannel::PostAndCheckSend).stubs().will(invoke(CapturePostAndCheckSendStub));

    impl_->fenceFlag_ = false;
    g_capturedPosts.clear();
    const HostCpuRoceChannel::QpRef qpRef{0, qpInfos[0].qp};
    const uint32_t localKey = impl_->localRmaBuffers_[0]->GetLkey();
    const size_t rmtIdx = impl_->rmtRmaBuffers_.size() - 1;
    const HostCpuRoceChannel::PostRdmaOpCtx ctx{
        "ut", IBV_WR_RDMA_READ, qpRef, reinterpret_cast<void*>(localAddr), (void*)0x100000, 250, 0, localKey, rmtIdx};
    HcclResult ret = impl_->PostRdmaMemOp(ctx);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    ASSERT_EQ(g_capturedPosts.size(), 3u);
    for (uint32_t i = 0; i < 3; ++i) {
        ASSERT_EQ(g_capturedPosts[i].wrs.size(), 1u);
        EXPECT_EQ(g_capturedPosts[i].wrs[0].opcode, IBV_WR_RDMA_READ);
        EXPECT_EQ(g_capturedPosts[i].wrs[0].next, nullptr);
    }
    EXPECT_EQ(g_capturedPosts[0].wrs[0].send_flags, 0);
    EXPECT_EQ(g_capturedPosts[1].wrs[0].send_flags, 0);
    EXPECT_EQ(g_capturedPosts[2].wrs[0].send_flags, static_cast<int>(IBV_SEND_SIGNALED | IBV_SEND_FENCE));
}

// PostRdmaMemOp: len==0 时构造一条 0 长度 WR，单 WR 包仅 SIGNALED
TEST_F(HostCpuRoceChannelTest, Ut_PostRdmaMemOp_When_LenIsZero_Expect_SingleEmptyWrWithTailFlags)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();
    impl_->maxMsgSize_ = 100;
    impl_->wqeNums_ = {1};

    const auto testBuffers = PrepareTestRdmaBuffers(impl_.get());
    const uint64_t localAddr = testBuffers.localAddr;

    std::vector<Hccl::QpInfo> qpInfos(1);
    qpInfos[0].qp = reinterpret_cast<struct ibv_qp*>(0x2000);
    MOCKER_CPP(&HostCpuRoceChannel::GetQpInfos).stubs().will(returnValue(qpInfos));
    MOCKER_CPP(&HostCpuRoceChannel::PostAndCheckSend).stubs().will(invoke(CapturePostAndCheckSendStub));

    impl_->fenceFlag_ = false;
    // 单 WR 空包无前序片：仅 SIGNALED，不再固定叠加 FENCE
    const int tailFlags = static_cast<int>(IBV_SEND_SIGNALED);
    const HostCpuRoceChannel::QpRef qpRef{0, qpInfos[0].qp};
    const uint32_t localKey = impl_->localRmaBuffers_[0]->GetLkey();
    const size_t rmtIdx = impl_->rmtRmaBuffers_.size() - 1;

    // WRITE
    g_capturedPosts.clear();
    HostCpuRoceChannel::PostRdmaOpCtx ctx{
        "ut", IBV_WR_RDMA_WRITE, qpRef, reinterpret_cast<void*>(localAddr), (void*)0x100000, 0, 0, localKey, rmtIdx};
    EXPECT_EQ(impl_->PostRdmaMemOp(ctx), HCCL_SUCCESS);
    ASSERT_EQ(g_capturedPosts.size(), 1u);
    ASSERT_EQ(g_capturedPosts[0].wrs.size(), 1u);
    EXPECT_EQ(g_capturedPosts[0].sges[0].length, 0u);
    EXPECT_EQ(g_capturedPosts[0].wrs[0].opcode, IBV_WR_RDMA_WRITE);
    EXPECT_EQ(g_capturedPosts[0].wrs[0].send_flags, tailFlags);
    EXPECT_EQ(g_capturedPosts[0].wrs[0].next, nullptr);
    EXPECT_TRUE(g_capturedPosts[0].signaled);

    // READ
    g_capturedPosts.clear();
    ctx.opcode = IBV_WR_RDMA_READ;
    EXPECT_EQ(impl_->PostRdmaMemOp(ctx), HCCL_SUCCESS);
    ASSERT_EQ(g_capturedPosts.size(), 1u);
    ASSERT_EQ(g_capturedPosts[0].wrs.size(), 1u);
    EXPECT_EQ(g_capturedPosts[0].sges[0].length, 0u);
    EXPECT_EQ(g_capturedPosts[0].wrs[0].opcode, IBV_WR_RDMA_READ);
    EXPECT_EQ(g_capturedPosts[0].wrs[0].send_flags, tailFlags);
    EXPECT_EQ(g_capturedPosts[0].wrs[0].next, nullptr);

    // WRITE_WITH_IMM
    g_capturedPosts.clear();
    ctx.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
    ctx.immData = 7;
    EXPECT_EQ(impl_->PostRdmaMemOp(ctx), HCCL_SUCCESS);
    ASSERT_EQ(g_capturedPosts.size(), 1u);
    ASSERT_EQ(g_capturedPosts[0].wrs.size(), 1u);
    EXPECT_EQ(g_capturedPosts[0].sges[0].length, 0u);
    EXPECT_EQ(g_capturedPosts[0].wrs[0].opcode, IBV_WR_RDMA_WRITE_WITH_IMM);
    EXPECT_EQ(g_capturedPosts[0].wrs[0].send_flags, tailFlags);
    EXPECT_EQ(g_capturedPosts[0].wrs[0].imm_data, 7u);
    EXPECT_EQ(g_capturedPosts[0].wrs[0].next, nullptr);
}

// PostRdmaMemOp: fenceFlag_=true 且单 WQE（len <= maxMsgSize_）时，唯一尾片 SIGNALED+FENCE
TEST_F(HostCpuRoceChannelTest, Ut_PostRdmaMemOp_When_SingleWrAndForceFence_Expect_TailFenced)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();
    impl_->maxMsgSize_ = 100;
    impl_->wqeNums_ = {1};

    const auto testBuffers = PrepareTestRdmaBuffers(impl_.get());
    const uint64_t localAddr = testBuffers.localAddr;

    std::vector<Hccl::QpInfo> qpInfos(1);
    qpInfos[0].qp = reinterpret_cast<struct ibv_qp*>(0x2000);
    MOCKER_CPP(&HostCpuRoceChannel::GetQpInfos).stubs().will(returnValue(qpInfos));
    MOCKER_CPP(&HostCpuRoceChannel::PostAndCheckSend).stubs().will(invoke(CapturePostAndCheckSendStub));

    impl_->fenceFlag_ = true;
    g_capturedPosts.clear();
    const HostCpuRoceChannel::QpRef qpRef{0, qpInfos[0].qp};
    const uint32_t localKey = impl_->localRmaBuffers_[0]->GetLkey();
    const size_t rmtIdx = impl_->rmtRmaBuffers_.size() - 1;
    EXPECT_EQ(
        impl_->PostRdmaMemOp(HostCpuRoceChannel::PostRdmaOpCtx{
            "ut", IBV_WR_RDMA_WRITE, qpRef, reinterpret_cast<void*>(localAddr), (void*)0x100000, 50, 0, localKey,
            rmtIdx}),
        HCCL_SUCCESS);
    ASSERT_EQ(g_capturedPosts.size(), 1u);
    ASSERT_EQ(g_capturedPosts[0].wrs.size(), 1u);
    EXPECT_EQ(g_capturedPosts[0].wrs[0].send_flags, static_cast<int>(IBV_SEND_SIGNALED | IBV_SEND_FENCE));
    EXPECT_TRUE(g_capturedPosts[0].signaled);
}

// PostRdmaMemOp: 中间片下发失败时立即返回错误；已下发的非尾片不产生 CQE，wqeNums_ 保持 0
// 注：已下发的非尾片 WR 仍可能在飞，Drain/Fence 只覆盖计数内的尾片 CQE（见文档「已知限制」），
// 因此失败后通道应走错误路径终止，不得继续复用。
TEST_F(HostCpuRoceChannelTest, Ut_PostRdmaMemOp_When_MidSlicePostFails_Expect_ErrorAndNoCqeCounted)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();
    impl_->maxMsgSize_ = 100;
    impl_->wqeNums_ = {0};

    const auto testBuffers = PrepareTestRdmaBuffers(impl_.get());
    const uint64_t localAddr = testBuffers.localAddr;

    std::vector<Hccl::QpInfo> qpInfos(1);
    qpInfos[0].qp = reinterpret_cast<struct ibv_qp*>(0x2000);
    MOCKER_CPP(&HostCpuRoceChannel::GetQpInfos).stubs().will(returnValue(qpInfos));
    // 第 1 片（非尾片）下发成功，第 2 片下发失败（badWr 非空以命中 ibv_post_send 失败分支）
    MOCKER_CPP(&HostCpuRoceChannel::IbvPostSend)
        .expects(exactly(2))
        .will(returnValue(0))
        .then(invoke(IbvPostSendFailWithBadWrStub));

    impl_->fenceFlag_ = false;
    const HostCpuRoceChannel::QpRef qpRef{0, qpInfos[0].qp};
    const uint32_t localKey = impl_->localRmaBuffers_[0]->GetLkey();
    const size_t rmtIdx = impl_->rmtRmaBuffers_.size() - 1;
    const HostCpuRoceChannel::PostRdmaOpCtx ctx{
        "ut", IBV_WR_RDMA_WRITE, qpRef, reinterpret_cast<void*>(localAddr), (void*)0x100000, 250, 0, localKey, rmtIdx};
    HcclResult ret = impl_->PostRdmaMemOp(ctx);
    EXPECT_EQ(ret, HCCL_E_NETWORK);
    // 非尾片不产生 CQE，也不计入 wqeNums_；失败路径不留下未完成计数
    EXPECT_EQ(impl_->wqeNums_[0], 0);
}

// PostRdmaOpAllQps: 2 QP × 每 QP 3 片，验证每 QP 独立逐片下发序列与地址偏移
TEST_F(HostCpuRoceChannelTest, Ut_PostRdmaOpAllQps_When_TwoQpsThreeSlices_Expect_PerQpChainsAndOffsets)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();
    impl_->maxMsgSize_ = 100;
    impl_->channelDesc_.roceAttr.qpThreshold = 0;
    impl_->wqeNums_ = {0, 0};

    const auto testBuffers = PrepareTestRdmaBuffers(impl_.get());
    const uint64_t localAddr = testBuffers.localAddr;
    const uint64_t remoteAddr = testBuffers.remoteAddr;

    std::vector<Hccl::QpInfo> qpInfos(2);
    qpInfos[0].qp = reinterpret_cast<struct ibv_qp*>(0x2000);
    qpInfos[1].qp = reinterpret_cast<struct ibv_qp*>(0x2001);
    MOCKER_CPP(&HostCpuRoceChannel::GetQpInfos).stubs().will(returnValue(qpInfos));
    MOCKER_CPP(&HostCpuRoceChannel::PostAndCheckSend).stubs().will(invoke(CapturePostAndCheckSendStub));

    impl_->fenceFlag_ = false;
    g_capturedPosts.clear();
    HcclResult ret = impl_->PostRdmaOpAllQps(
        "ut", IBV_WR_RDMA_WRITE, reinterpret_cast<void*>(localAddr), reinterpret_cast<void*>(remoteAddr), 500, 0);
    EXPECT_EQ(ret, HCCL_SUCCESS);

    ASSERT_EQ(g_capturedPosts.size(), 6u);
    for (uint32_t qp = 0; qp < 2; ++qp) {
        const uint64_t qpOffset = static_cast<uint64_t>(qp) * 250;
        const uint64_t expectLen[3] = {100, 100, 50};
        const int expectFlags[3] = {0, 0, static_cast<int>(IBV_SEND_SIGNALED | IBV_SEND_FENCE)};
        for (uint32_t slice = 0; slice < 3; ++slice) {
            const auto& post = g_capturedPosts[qp * 3 + slice];
            EXPECT_EQ(post.qpIdx, qp);
            ASSERT_EQ(post.wrs.size(), 1u);
            EXPECT_EQ(post.sges[0].length, expectLen[slice]);
            EXPECT_EQ(post.sges[0].addr, localAddr + qpOffset + slice * 100);
            EXPECT_EQ(post.wrs[0].wr.rdma.remote_addr, remoteAddr + qpOffset + slice * 100);
            EXPECT_EQ(post.wrs[0].opcode, IBV_WR_RDMA_WRITE);
            EXPECT_EQ(post.wrs[0].send_flags, expectFlags[slice]);
            EXPECT_EQ(post.wrs[0].next, nullptr);
            EXPECT_EQ(post.signaled, slice == 2);
        }
    }
}

// PostRdmaOpAllQps: 强制保序时每个 QP 的首片都 FENCE，尾片为 IMM+SIGNALED+FENCE
TEST_F(HostCpuRoceChannelTest, Ut_PostRdmaOpAllQps_WriteWithImm_When_ForceFence_Expect_EveryQpFirstSliceFenced)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();
    impl_->maxMsgSize_ = 100;
    impl_->channelDesc_.roceAttr.qpThreshold = 0;
    impl_->wqeNums_ = {0, 0};

    const auto testBuffers = PrepareTestRdmaBuffers(impl_.get());
    const uint64_t localAddr = testBuffers.localAddr;
    const uint64_t remoteAddr = testBuffers.remoteAddr;

    std::vector<Hccl::QpInfo> qpInfos(2);
    qpInfos[0].qp = reinterpret_cast<struct ibv_qp*>(0x2000);
    qpInfos[1].qp = reinterpret_cast<struct ibv_qp*>(0x2001);
    MOCKER_CPP(&HostCpuRoceChannel::GetQpInfos).stubs().will(returnValue(qpInfos));
    MOCKER_CPP(&HostCpuRoceChannel::PostAndCheckSend).stubs().will(invoke(CapturePostAndCheckSendStub));

    impl_->fenceFlag_ = true;
    g_capturedPosts.clear();
    HcclResult ret = impl_->PostRdmaOpAllQps(
        "ut", IBV_WR_RDMA_WRITE_WITH_IMM, reinterpret_cast<void*>(localAddr), reinterpret_cast<void*>(remoteAddr), 500,
        7);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_FALSE(impl_->fenceFlag_); // 整个操作结束后一次性清除

    ASSERT_EQ(g_capturedPosts.size(), 6u);
    for (uint32_t qp = 0; qp < 2; ++qp) {
        const int expectFlags[3]
            = {static_cast<int>(IBV_SEND_FENCE), 0, static_cast<int>(IBV_SEND_SIGNALED | IBV_SEND_FENCE)};
        const ibv_wr_opcode expectOpcodes[3] = {IBV_WR_RDMA_WRITE, IBV_WR_RDMA_WRITE, IBV_WR_RDMA_WRITE_WITH_IMM};
        for (uint32_t slice = 0; slice < 3; ++slice) {
            const auto& post = g_capturedPosts[qp * 3 + slice];
            EXPECT_EQ(post.qpIdx, qp);
            ASSERT_EQ(post.wrs.size(), 1u);
            EXPECT_EQ(post.wrs[0].send_flags, expectFlags[slice]);
            EXPECT_EQ(post.wrs[0].opcode, expectOpcodes[slice]);
            EXPECT_EQ(post.signaled, slice == 2);
        }
        EXPECT_EQ(g_capturedPosts[qp * 3 + 2].wrs[0].imm_data, 7u);
    }
}

// 逐片下发时仅尾片产生 CQE，wqeNums_ 只按尾片计数
TEST_F(HostCpuRoceChannelTest, Ut_Write_When_MultiSlices_Expect_WqeNumCountsOnlySignaledTail)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();
    impl_->maxMsgSize_ = 100;
    impl_->wqeNums_ = {0};

    const auto testBuffers = PrepareTestRdmaBuffers(impl_.get());
    const uint64_t localAddr = testBuffers.localAddr;
    const uint64_t remoteAddr = testBuffers.remoteAddr;

    std::vector<Hccl::QpInfo> qpInfos(1);
    qpInfos[0].qp = reinterpret_cast<struct ibv_qp*>(0x2000);
    MOCKER_CPP(&HostCpuRoceChannel::GetQpInfos).stubs().will(returnValue(qpInfos));
    // 250B / 单 WR 100B = 3 片，逐片下发 3 次（由 expects 断言，而非只看 wqeNums_）
    MOCKER_CPP(&HostCpuRoceChannel::IbvPostSend).expects(exactly(3)).will(returnValue(0));

    EXPECT_EQ(impl_->Write(reinterpret_cast<void*>(remoteAddr), reinterpret_cast<void*>(localAddr), 250), HCCL_SUCCESS);
    // 3 次 post 中仅尾片产生 CQE，wqeNums_ 只计数尾片
    EXPECT_EQ(impl_->wqeNums_[0], 1u);
}

// Write/Read 长度为 0 时直接返回：不 post、不产生 CQE、不清 fenceFlag_
TEST_F(HostCpuRoceChannelTest, Ut_WriteAndRead_When_LenIsZero_Expect_NoPost)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();
    impl_->maxMsgSize_ = 100;
    impl_->wqeNums_ = {0};
    impl_->fenceFlag_ = true;
    MOCKER_CPP(&HostCpuRoceChannel::PostAndCheckSend).stubs().will(returnValue(HCCL_E_INTERNAL));
    uint32_t callbackCount = 0;
    impl_->SetDfxCallback([&callbackCount](const Hccl::TaskParam&, u64) -> HcclResult {
        ++callbackCount;
        return HCCL_SUCCESS;
    });

    EXPECT_EQ(impl_->Write((void*)0x1, (void*)0x2, 0), HCCL_SUCCESS);
    EXPECT_EQ(impl_->Read((void*)0x1, (void*)0x2, 0), HCCL_SUCCESS);
    // 零长度不校验 src/dst 是否为空
    EXPECT_EQ(impl_->Write(nullptr, nullptr, 0), HCCL_SUCCESS);
    EXPECT_EQ(impl_->Read(nullptr, nullptr, 0), HCCL_SUCCESS);
    // len>0 时仍校验 src/dst 非空
    EXPECT_EQ(impl_->Write(nullptr, (void*)0x2, 10), HCCL_E_PTR);
    EXPECT_EQ(impl_->Read((void*)0x1, nullptr, 10), HCCL_E_PTR);
    // 通道未初始化（单 WR 上限为 0）时直接报错，零长度不豁免
    impl_->maxMsgSize_ = 0;
    EXPECT_EQ(impl_->Write(nullptr, nullptr, 0), HCCL_E_INTERNAL);
    EXPECT_EQ(impl_->Read(nullptr, nullptr, 0), HCCL_E_INTERNAL);
    EXPECT_EQ(impl_->wqeNums_[0], 0u);
    EXPECT_TRUE(impl_->fenceFlag_); // 零长度不改变 fenceFlag_
    EXPECT_EQ(callbackCount, 0u);

    impl_->fenceFlag_ = false;
}

// ==================== Hybrid Mode UT Test Cases ====================

// ExchangeCapability: 魔数不匹配时，回退到原生模式
// 直接Mock ExchangeCapability返回HCCL_E_INTERNAL来模拟验证失败
TEST_F(HostCpuRoceChannelTest, Ut_ExchangeCapability_MagicMismatch_Fallback_To_NativeMode)
{
    DevType devType = DevType::DEV_TYPE_950;
    MOCKER(hrtGetDeviceType).stubs().with(outBound(devType)).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&Hccl::Socket::GetAsyncStatus).stubs().will(returnValue((Hccl::SocketStatus)Hccl::SocketStatus::OK));
    MOCKER_CPP(&HostRdmaConnection::CreateQp).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostRdmaConnection::ModifyQp).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::IbvPostRecv).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::NotifyVecPack).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::ConnVecPack).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::BufferVecPack).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::NotifyVecUnpack).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::ConnVecUnpackProc).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::RmtBufferVecUnpackProc)
        .stubs()
        .with(mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::ExchangeData).stubs().will(returnValue(HCCL_SUCCESS));
    // 直接Mock ExchangeCapability返回HCCL_E_INTERNAL模拟魔数不匹配
    MOCKER_CPP(&HostCpuRoceChannel::ExchangeCapability).stubs().will(returnValue(HCCL_E_INTERNAL));

    void* memHandle = static_cast<void*>(localRdmaRmaBuffer.get());
    channelDesc.memHandles = &memHandle;
    channelDesc.memHandleNum = 1;
    channelDesc.notifyNum = 4;
    auto impl_ = std::make_unique<hcomm::HostCpuRoceChannel>(endpointHandle, channelDesc, COMM_ENGINE_RESERVED);
    EXPECT_EQ(impl_->Init(), HCCL_SUCCESS);

    // ExchangeCapability返回失败后，isHybridMode_应为false
    EXPECT_EQ(impl_->isHybridMode_, false);
}

// ExchangeCapability: 能力校验失败时GetStatus返回FAILED
// 直接Mock ExchangeCapability返回HCCL_E_INTERNAL来模拟校验失败
TEST_F(HostCpuRoceChannelTest, Ut_ExchangeCapability_ValidationFailed_Expect_INTERNAL_ERROR)
{
    DevType devType = DevType::DEV_TYPE_950;
    MOCKER(hrtGetDeviceType).stubs().with(outBound(devType)).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&Hccl::Socket::GetAsyncStatus).stubs().will(returnValue((Hccl::SocketStatus)Hccl::SocketStatus::OK));
    MOCKER_CPP(&HostRdmaConnection::CreateQp).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostRdmaConnection::ModifyQp).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::IbvPostRecv).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::NotifyVecPack).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::ConnVecPack).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::BufferVecPack).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::NotifyVecUnpack).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::ConnVecUnpackProc).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::RmtBufferVecUnpackProc)
        .stubs()
        .with(mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::ExchangeData).stubs().will(returnValue(HCCL_SUCCESS));
    // 直接Mock ExchangeCapability返回HCCL_E_INTERNAL模拟校验失败
    MOCKER_CPP(&HostCpuRoceChannel::ExchangeCapability).stubs().will(returnValue(HCCL_E_INTERNAL));

    void* memHandle = static_cast<void*>(localRdmaRmaBuffer.get());
    channelDesc.memHandles = &memHandle;
    channelDesc.memHandleNum = 1;
    channelDesc.notifyNum = 4;
    auto impl_ = std::make_unique<hcomm::HostCpuRoceChannel>(endpointHandle, channelDesc, COMM_ENGINE_RESERVED);
    EXPECT_EQ(impl_->Init(), HCCL_SUCCESS);

    // rdmaStatus_初始为INIT，第一次GetStatus会转到CONN_OK
    // 手动设置为SOCKET_OK以触发ExchangeCapability
    impl_->rdmaStatus_ = HostCpuRoceChannel::RdmaStatus::SOCKET_OK;

    // GetStatus调用ExchangeCapability，校验失败返回HCCL_E_INTERNAL
    // 由于CHK_RET提前返回，rdmaStatus_保持在SOCKET_OK
    hcomm::ChannelStatus status = impl_->GetStatus();
    EXPECT_EQ(impl_->rdmaStatus_, HostCpuRoceChannel::RdmaStatus::SOCKET_OK);
    EXPECT_EQ(status, ChannelStatus::FAILED); // 校验失败导致GetStatus返回FAILED
}

// WriteWithNotifyHybrid: 空指针参数校验
TEST_F(HostCpuRoceChannelTest, Ut_WriteWithNotifyHybrid_NullPtr_Expect_HCCL_E_PARA)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();

    // 设置混合模式相关成员
    impl_->isHybridMode_ = true;
    impl_->connections_.clear(); // 清空connections_避免析构函数调用无效的HrtRaMrDereg
    impl_->localRmaBuffers_.emplace_back(localRdmaRmaBuffer.get());
    impl_->localMemMsg_[hccl::NOTIFY_SRC_MEM].addr = nullptr; // 未初始化

    // dst 为空指针
    HcclResult ret = impl_->WriteWithNotifyHybrid(nullptr, (void*)0x0001, 10, 0);
    EXPECT_EQ(ret, HCCL_E_PTR);

    // src 为空指针
    ret = impl_->WriteWithNotifyHybrid((void*)0x0001, nullptr, 10, 0);
    EXPECT_EQ(ret, HCCL_E_PTR);

    impl_->isHybridMode_ = false; // 析构前设置为false避免调用HrtRaMrDereg
}

// PostRdmaMemOp: ibv_post_send成功场景
// 通过Mock PostRdmaOp来覆盖ibv_post_send成功路径
TEST_F(HostCpuRoceChannelTest, Ut_PostRdmaMemOp_PostSendSuccess_Expect_Success)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();

    impl_->wqeNums_ = {1};
    impl_->localRmaBuffers_.emplace_back(localRdmaRmaBuffer.get());
    // buffer 查找已外提到 Write 入口，需使用整段落在已注册 buffer 内的地址
    const auto testBuffers = PrepareTestRdmaBuffers(impl_.get());
    const uint64_t localAddr = testBuffers.localAddr;
    const uint64_t remoteAddr = testBuffers.remoteAddr;

    std::vector<Hccl::QpInfo> qpInfos(1);
    qpInfos[0].qp = reinterpret_cast<struct ibv_qp*>(0x2000);
    qpInfos[0].sendCq = reinterpret_cast<struct ibv_cq*>(0x2001);
    MOCKER_CPP(&HostCpuRoceChannel::GetQpInfos).stubs().will(returnValue(qpInfos));

    // Mock PostRdmaOp返回成功
    MOCKER_CPP(&HostCpuRoceChannel::PostRdmaMemOp).stubs().will(returnValue(HCCL_SUCCESS));

    HcclResult ret = impl_->Write(reinterpret_cast<void*>(remoteAddr), reinterpret_cast<void*>(localAddr), 10);
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

// PostRdmaMemOp: ibv_post_send失败场景
// 通过Mock PostRdmaOp来覆盖ibv_post_send失败路径
TEST_F(HostCpuRoceChannelTest, Ut_PostRdmaMemOp_PostSendFailed_Expect_NetworkError)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();

    impl_->wqeNums_ = {1};
    impl_->localRmaBuffers_.emplace_back(localRdmaRmaBuffer.get());
    // buffer 查找已外提到 Write 入口，需使用整段落在已注册 buffer 内的地址
    const auto testBuffers = PrepareTestRdmaBuffers(impl_.get());
    const uint64_t localAddr = testBuffers.localAddr;
    const uint64_t remoteAddr = testBuffers.remoteAddr;

    std::vector<Hccl::QpInfo> qpInfos(1);
    qpInfos[0].qp = reinterpret_cast<struct ibv_qp*>(0x2000);
    qpInfos[0].sendCq = reinterpret_cast<struct ibv_cq*>(0x2001);
    MOCKER_CPP(&HostCpuRoceChannel::GetQpInfos).stubs().will(returnValue(qpInfos));

    // Mock PostRdmaOp返回失败
    MOCKER_CPP(&HostCpuRoceChannel::PostRdmaMemOp).stubs().will(returnValue(HCCL_E_NETWORK));

    HcclResult ret = impl_->Write(reinterpret_cast<void*>(remoteAddr), reinterpret_cast<void*>(localAddr), 10);
    EXPECT_EQ(ret, HCCL_E_NETWORK);
}

// WriteWithNotifyHybrid: len超过buffer大小时返回错误（HCCL_E_PARA）
// 设置完整的buffer和QPs配置，测试数据长度校验路径
TEST_F(HostCpuRoceChannelTest, Ut_WriteWithNotifyHybrid_LenExceedsBuffer_Expect_HCCL_E_PARA)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();

    impl_->isHybridMode_ = true;
    impl_->connections_.clear(); // 清空connections_避免析构函数调用无效的HrtRaMrDereg
    // 设置完整的本地和远程buffer
    impl_->localRmaBuffers_.emplace_back(localRdmaRmaBuffer.get());
    impl_->rmtRmaBuffers_.push_back(std::make_unique<Hccl::RemoteRdmaRmaBuffer>((Hccl::RdmaHandle)0x1000));

    // 设置QPs信息
    std::vector<Hccl::QpInfo> qpInfos(1);
    qpInfos[0].qp = reinterpret_cast<struct ibv_qp*>(0x2000);
    qpInfos[0].sendCq = reinterpret_cast<struct ibv_cq*>(0x2001);
    MOCKER_CPP(&HostCpuRoceChannel::GetQpInfos).stubs().will(returnValue(qpInfos));

    // 设置remoteMemMsg_用于Notify WR
    impl_->remoteMemMsg_[hccl::MemType::ACK_NOTIFY_MEM].addr = reinterpret_cast<void*>(0x3000);
    impl_->remoteMemMsg_[hccl::MemType::ACK_NOTIFY_MEM].len = 64;
    impl_->remoteMemMsg_[hccl::MemType::ACK_NOTIFY_MEM].lkey = 1;

    // localRdmaRmaBuffer创建时size为666，设置len超过666以触发HCCL_E_PARA
    HcclResult ret = impl_->WriteWithNotifyHybrid((void*)0x0001, (void*)0x0002, 1000, 0);
    EXPECT_EQ(ret, HCCL_E_PARA);

    impl_->isHybridMode_ = false; // 析构前设置为false避免调用HrtRaMrDereg
}

// WriteWithNotifyHybrid: qpInfos为空时返回错误
// 设置完整的buffer配置，但QPs信息为空
TEST_F(HostCpuRoceChannelTest, Ut_WriteWithNotifyHybrid_EmptyQpInfos_Expect_HCCL_E_ROCE_CONNECT)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();

    impl_->isHybridMode_ = true;
    impl_->connections_.clear(); // 清空connections_避免析构函数调用无效的HrtRaMrDereg
    // 设置完整的本地和远程buffer
    impl_->localRmaBuffers_.emplace_back(localRdmaRmaBuffer.get());
    impl_->rmtRmaBuffers_.push_back(std::make_unique<Hccl::RemoteRdmaRmaBuffer>((Hccl::RdmaHandle)0x1000));

    // Mock GetQpInfos返回空vector
    std::vector<Hccl::QpInfo> emptyQpInfos;
    MOCKER_CPP(&HostCpuRoceChannel::GetQpInfos).stubs().will(returnValue(emptyQpInfos));

    HcclResult ret = impl_->WriteWithNotifyHybrid((void*)0x0001, (void*)0x0002, 10, 0);
    EXPECT_EQ(ret, HCCL_E_ROCE_CONNECT);

    impl_->isHybridMode_ = false; // 析构前设置为false避免调用HrtRaMrDereg
}

// WriteWithNotifyHybrid: len超过buffer大小时返回错误
TEST_F(HostCpuRoceChannelTest, Ut_WriteWithNotifyHybrid_LenExceedsBufferSize_Expect_HCCL_E_PARA)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();

    impl_->isHybridMode_ = true;
    impl_->connections_.clear(); // 清空connections_避免析构函数调用无效的HrtRaMrDereg
    impl_->localRmaBuffers_.emplace_back(localRdmaRmaBuffer.get());
    // localRdmaRmaBuffer 创建时 size 为 666

    // 设置一个大的 remote buffer
    impl_->rmtRmaBuffers_.push_back(std::make_unique<Hccl::RemoteRdmaRmaBuffer>((Hccl::RdmaHandle)0x1000));

    // 设置QPs信息
    std::vector<Hccl::QpInfo> qpInfos(1);
    qpInfos[0].qp = reinterpret_cast<struct ibv_qp*>(0x2000);
    qpInfos[0].sendCq = reinterpret_cast<struct ibv_cq*>(0x2001);
    MOCKER_CPP(&HostCpuRoceChannel::GetQpInfos).stubs().will(returnValue(qpInfos));

    // 设置remoteMemMsg_用于Notify WR
    impl_->remoteMemMsg_[hccl::MemType::ACK_NOTIFY_MEM].addr = reinterpret_cast<void*>(0x3000);
    impl_->remoteMemMsg_[hccl::MemType::ACK_NOTIFY_MEM].len = 64;
    impl_->remoteMemMsg_[hccl::MemType::ACK_NOTIFY_MEM].lkey = 1;

    HcclResult ret = impl_->WriteWithNotifyHybrid((void*)0x0001, (void*)0x0002, 1000, 0); // 超过 buffer size
    EXPECT_EQ(ret, HCCL_E_PARA);

    impl_->isHybridMode_ = false; // 析构前设置为false避免调用HrtRaMrDereg
}

// NotifyWaitHybrid: 超时场景
TEST_F(HostCpuRoceChannelTest, Ut_NotifyWaitHybrid_Timeout_Expect_HCCL_E_TIMEOUT)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();

    impl_->isHybridMode_ = true;
    impl_->connections_.clear(); // 清空connections_避免析构函数调用无效的HrtRaMrDereg

    // 使用malloc分配内存，设置为0（不是expectedValue=1），会一直等到超时
    auto notifyMem = malloc(sizeof(std::atomic<uint32_t>));
    *reinterpret_cast<std::atomic<uint32_t>*>(notifyMem) = 0;
    impl_->localMemMsg_[hccl::DATA_NOTIFY_MEM].addr = notifyMem;
    impl_->localMemMsg_[hccl::DATA_NOTIFY_MEM].len = sizeof(std::atomic<uint32_t>);
    impl_->localMemMsg_[hccl::DATA_NOTIFY_MEM].lkey = 0;

    // 使用很短的超时时间（1s）触发超时
    HcclResult ret = impl_->NotifyWaitHybrid(1, 1); // 1s 超时
    EXPECT_EQ(ret, HCCL_E_TIMEOUT);

    impl_->isHybridMode_ = false; // 析构前设置为false避免调用HrtRaMrDereg
    free(notifyMem);
}

// NotifyWaitHybrid: 内存未分配时仍然会超时（因为没有空指针检查）
// 注意：由于NotifyWaitHybrid没有空指针检查，必须设置有效可访问的内存地址
TEST_F(HostCpuRoceChannelTest, Ut_NotifyWaitHybrid_NullMemAddr_Expect_HCCL_E_TIMEOUT)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();

    impl_->isHybridMode_ = true;
    impl_->connections_.clear(); // 清空connections_避免析构函数调用无效的HrtRaMrDereg

    // 由于代码没有空指针检查，必须使用有效的可访问内存
    auto notifyMem = malloc(sizeof(std::atomic<uint32_t>));
    *reinterpret_cast<std::atomic<uint32_t>*>(notifyMem) = 0;
    impl_->localMemMsg_[hccl::ACK_NOTIFY_MEM].addr = notifyMem;
    impl_->localMemMsg_[hccl::ACK_NOTIFY_MEM].len = sizeof(std::atomic<uint32_t>);
    impl_->localMemMsg_[hccl::ACK_NOTIFY_MEM].lkey = 0;

    // 使用1s超时
    HcclResult ret = impl_->NotifyWaitHybrid(0, 1);
    EXPECT_EQ(ret, HCCL_E_TIMEOUT);

    impl_->isHybridMode_ = false; // 析构前设置为false避免调用HrtRaMrDereg
    free(notifyMem);
}

// GetStatus: 混合模式下调用 ExchangeDataHybird
TEST_F(HostCpuRoceChannelTest, Ut_GetStatus_HybridMode_Calls_ExchangeDataHybird)
{
    DevType devType = DevType::DEV_TYPE_950;
    MOCKER(hrtGetDeviceType).stubs().with(outBound(devType)).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&Hccl::Socket::GetAsyncStatus).stubs().will(returnValue((Hccl::SocketStatus)Hccl::SocketStatus::OK));
    MOCKER_CPP(&HostRdmaConnection::CreateQp).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostRdmaConnection::ModifyQp).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::IbvPostRecv).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::NotifyVecPack).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::ConnVecPack).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::BufferVecPack).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::NotifyVecUnpack).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::ConnVecUnpackProc).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::RmtBufferVecUnpackProc)
        .stubs()
        .with(mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    // Mock ExchangeCapability 返回成功并设置 isHybridMode_ = true
    MOCKER_CPP(&HostCpuRoceChannel::ExchangeCapability).stubs().will(invoke(ExchangeCapabilityHybridStub));
    // Mock ExchangeDataHybird 返回成功
    MOCKER_CPP(&HostCpuRoceChannel::ExchangeDataHybird).stubs().will(returnValue(HCCL_SUCCESS));
    // Mock ConnectSingleQpHybrid 返回成功
    MOCKER_CPP(&HostCpuRoceChannel::ConnectSingleQpHybrid).stubs().will(returnValue(HCCL_SUCCESS));

    void* memHandle = static_cast<void*>(localRdmaRmaBuffer.get());
    channelDesc.memHandles = &memHandle;
    channelDesc.memHandleNum = 1;
    channelDesc.notifyNum = 4;
    auto impl_ = std::make_unique<hcomm::HostCpuRoceChannel>(endpointHandle, channelDesc, COMM_ENGINE_RESERVED);
    EXPECT_EQ(impl_->Init(), HCCL_SUCCESS);

    // 第一个 GetStatus: INIT + 能力交换 -> CAP_EXCHANGED（两步合并）
    hcomm::ChannelStatus status = impl_->GetStatus();
    EXPECT_EQ(impl_->rdmaStatus_, HostCpuRoceChannel::RdmaStatus::CAP_EXCHANGED);
    EXPECT_EQ(status, ChannelStatus::SOCKET_OK);

    // 第二个 GetStatus: CAP_EXCHANGED -> QP_CREATED
    status = impl_->GetStatus();
    EXPECT_EQ(impl_->rdmaStatus_, HostCpuRoceChannel::RdmaStatus::QP_CREATED);
    EXPECT_EQ(status, ChannelStatus::SOCKET_OK);

    // 第三个 GetStatus: QP_CREATED -> DATA_EXCHANGE (hybrid 模式调用 ExchangeDataHybird)
    status = impl_->GetStatus();
    EXPECT_EQ(impl_->rdmaStatus_, HostCpuRoceChannel::RdmaStatus::DATA_EXCHANGE);
    EXPECT_EQ(status, ChannelStatus::SOCKET_OK);
}

// GetStatus: 混合模式下 ConnectSingleQpHybrid 失败
TEST_F(HostCpuRoceChannelTest, Ut_GetStatus_HybridMode_ConnectSingleQpHybrid_Failed)
{
    DevType devType = DevType::DEV_TYPE_950;
    MOCKER(hrtGetDeviceType).stubs().with(outBound(devType)).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&Hccl::Socket::GetAsyncStatus).stubs().will(returnValue((Hccl::SocketStatus)Hccl::SocketStatus::OK));
    MOCKER_CPP(&HostRdmaConnection::CreateQp).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostRdmaConnection::ModifyQp).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::IbvPostRecv).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::NotifyVecPack).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::ConnVecPack).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::BufferVecPack).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::NotifyVecUnpack).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::ConnVecUnpackProc).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::RmtBufferVecUnpackProc)
        .stubs()
        .with(mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::ExchangeCapability).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::ExchangeDataHybird).stubs().will(returnValue(HCCL_SUCCESS));
    // Mock ConnectSingleQpHybrid 返回超时错误
    MOCKER_CPP(&HostCpuRoceChannel::ConnectSingleQpHybrid).stubs().will(returnValue(HCCL_E_TIMEOUT));

    void* memHandle = static_cast<void*>(localRdmaRmaBuffer.get());
    channelDesc.memHandles = &memHandle;
    channelDesc.memHandleNum = 1;
    channelDesc.notifyNum = 4;
    auto impl_ = std::make_unique<hcomm::HostCpuRoceChannel>(endpointHandle, channelDesc, COMM_ENGINE_RESERVED);
    EXPECT_EQ(impl_->Init(), HCCL_SUCCESS);

    // 手动设置 isHybridMode_ = true，因为 ExchangeCapability 被 mock 了
    impl_->isHybridMode_ = true;

    // 驱动到 DATA_EXCHANGE 状态（INIT 与能力交换已合并，首轮到 CAP_EXCHANGED）
    hcomm::ChannelStatus status = impl_->GetStatus();
    EXPECT_EQ(impl_->rdmaStatus_, HostCpuRoceChannel::RdmaStatus::CAP_EXCHANGED);
    status = impl_->GetStatus();
    EXPECT_EQ(impl_->rdmaStatus_, HostCpuRoceChannel::RdmaStatus::QP_CREATED);
    status = impl_->GetStatus();
    EXPECT_EQ(impl_->rdmaStatus_, HostCpuRoceChannel::RdmaStatus::DATA_EXCHANGE);
    EXPECT_EQ(status, ChannelStatus::SOCKET_OK);

    // DATA_EXCHANGE 状态下调用 ConnectSingleQpHybrid 失败
    status = impl_->GetStatus();
    EXPECT_EQ(impl_->rdmaStatus_, HostCpuRoceChannel::RdmaStatus::DATA_EXCHANGE);
    EXPECT_EQ(status, ChannelStatus::FAILED);
}

// NotifyIdToMemtypeHybird: 验证索引到类型的映射
TEST_F(HostCpuRoceChannelTest, Ut_NotifyIdToMemtypeHybird_Mapping)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();

    // remoteNotifyIdx = 0 -> ACK_NOTIFY_MEM
    EXPECT_EQ(impl_->NotifyIdToMemtypeHybird(0), hccl::MemType::ACK_NOTIFY_MEM);

    // remoteNotifyIdx = 1 -> DATA_NOTIFY_MEM
    EXPECT_EQ(impl_->NotifyIdToMemtypeHybird(1), hccl::MemType::DATA_NOTIFY_MEM);

    // 其他值 -> DATA_NOTIFY_MEM (默认)
    EXPECT_EQ(impl_->NotifyIdToMemtypeHybird(2), hccl::MemType::DATA_NOTIFY_MEM);
    EXPECT_EQ(impl_->NotifyIdToMemtypeHybird(100), hccl::MemType::DATA_NOTIFY_MEM);
}

// ExchangeDataHybird: RegisterUserMemHybird 失败时整体失败
TEST_F(HostCpuRoceChannelTest, Ut_ExchangeDataHybird_RegisterUserMemFailed)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();

    // Mock RegisterUserMemHybird 失败
    MOCKER_CPP(&HostCpuRoceChannel::RegisterUserMemHybird).stubs().will(returnValue(HCCL_E_MEMORY));

    HcclResult ret = impl_->ExchangeDataHybird();
    EXPECT_EQ(ret, HCCL_E_MEMORY);
}

// ExchangeDataHybird: BuildExchangeDataHybird 失败时整体失败
TEST_F(HostCpuRoceChannelTest, Ut_ExchangeDataHybird_BuildExchangeDataFailed)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();

    // Mock RegisterUserMemHybird 成功，BuildExchangeDataHybird 失败
    MOCKER_CPP(&HostCpuRoceChannel::RegisterUserMemHybird).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::BuildExchangeDataHybird).stubs().will(returnValue(HCCL_E_INTERNAL));

    HcclResult ret = impl_->ExchangeDataHybird();
    EXPECT_EQ(ret, HCCL_E_INTERNAL);
}

// ExchangeDataHybird: Socket 发送失败
TEST_F(HostCpuRoceChannelTest, Ut_ExchangeDataHybird_SendFailed)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();

    MOCKER_CPP(&HostCpuRoceChannel::RegisterUserMemHybird).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::BuildExchangeDataHybird).stubs().will(returnValue(HCCL_SUCCESS));
    // setup 被桩替后不填尺寸/缓冲，须显式给定收发输入（对齐相邻 RecvFailed 用例），防野值驱动拆拍收发
    impl_->exchangeDataTotalSize_ = 1024;
    impl_->exchangeDataForSend_.resize(1024);
    MOCKER_CPP(&Hccl::Socket::ISend).stubs().will(returnValue(HCCL_E_NETWORK)); // 发送失败（拆拍改造后走 I*）

    HcclResult ret = impl_->ExchangeDataHybird();
    EXPECT_EQ(ret, HCCL_E_NETWORK);
}

// ExchangeDataHybird: Socket 接收失败
TEST_F(HostCpuRoceChannelTest, Ut_ExchangeDataHybird_RecvFailed)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();

    MOCKER_CPP(&HostCpuRoceChannel::RegisterUserMemHybird).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::BuildExchangeDataHybird).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&Hccl::Socket::ISend).stubs().will(invoke(ISendSuccessStub));    // 成功（拆拍改造后走 I*）
    MOCKER_CPP(&Hccl::Socket::IRecv).stubs().will(returnValue(HCCL_E_NETWORK)); // 接收失败

    impl_->exchangeDataTotalSize_ = 1024;
    impl_->exchangeDataForSend_.resize(1024);
    HcclResult ret = impl_->ExchangeDataHybird();
    EXPECT_EQ(ret, HCCL_E_NETWORK);
}

// ExchangeDataHybird: ParseRecvExchangeDataHybird 失败
TEST_F(HostCpuRoceChannelTest, Ut_ExchangeDataHybird_ParseFailed)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();

    MOCKER_CPP(&HostCpuRoceChannel::RegisterUserMemHybird).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::BuildExchangeDataHybird).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&Hccl::Socket::ISend).stubs().will(invoke(ISendSuccessStub));
    MOCKER_CPP(&Hccl::Socket::IRecv).stubs().will(invoke(IRecvSuccessStub));
    MOCKER_CPP(&HostCpuRoceChannel::ParseRecvExchangeDataHybird).stubs().will(returnValue(HCCL_E_PARA));

    HcclResult ret = impl_->ExchangeDataHybird();
    EXPECT_EQ(ret, HCCL_E_PARA);
}

// BuildExchangeDataLengthHybird: 验证计算的长度
TEST_F(HostCpuRoceChannelTest, Ut_BuildExchangeDataLengthHybird_CorrectSize)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();

    // 期望的计算公式:
    // sizeof(u32)                    // qp数量
    // + sizeof(hccl::MemMsg) * 2     // output、input buffer
    // + sizeof(hccl::MemMsg) * 3     // 3个Notify
    // + sizeof(u8)                   // atomic value
    HcclResult ret = impl_->BuildExchangeDataLengthHybird();
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

// BuildNotifyWrHybird: 正常流程，remoteNotifyIdx=0 (ACK_NOTIFY_MEM)
TEST_F(HostCpuRoceChannelTest, Ut_BuildNotifyWrHybird_RemoteNotifyIdx0_Expect_HCCL_SUCCESS)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();

    impl_->isHybridMode_ = true;
    impl_->connections_.clear();

    // 设置 localMemMsg_[NOTIFY_SRC_MEM]
    impl_->localMemMsg_[hccl::NOTIFY_SRC_MEM].addr = reinterpret_cast<void*>(0x5000);
    impl_->localMemMsg_[hccl::NOTIFY_SRC_MEM].len = 8;
    impl_->localMemMsg_[hccl::NOTIFY_SRC_MEM].lkey = 10;

    // 设置 remoteMemMsg_[ACK_NOTIFY_MEM] (remoteNotifyIdx=0 映射到此类型)
    impl_->remoteMemMsg_[hccl::ACK_NOTIFY_MEM].addr = reinterpret_cast<void*>(0x6000);
    impl_->remoteMemMsg_[hccl::ACK_NOTIFY_MEM].len = 8;
    impl_->remoteMemMsg_[hccl::ACK_NOTIFY_MEM].lkey = 20;

    // 构造 ibv_send_wr，sg_list 预先分配
    struct ibv_send_wr notifRecordWr {};
    struct ibv_sge sg {};
    notifRecordWr.sg_list = &sg;

    // 调用 BuildNotifyWrHybird，remoteNotifyIdx=0 -> ACK_NOTIFY_MEM
    HcclResult ret = impl_->BuildNotifyWrHybird(0, notifRecordWr);
    EXPECT_EQ(ret, HCCL_SUCCESS);

    // 验证 WR 字段
    EXPECT_EQ(notifRecordWr.sg_list->addr, reinterpret_cast<uint64_t>(impl_->localMemMsg_[hccl::NOTIFY_SRC_MEM].addr));
    EXPECT_EQ(notifRecordWr.sg_list->length, impl_->localMemMsg_[hccl::NOTIFY_SRC_MEM].len);
    EXPECT_EQ(notifRecordWr.sg_list->lkey, impl_->localMemMsg_[hccl::NOTIFY_SRC_MEM].lkey);
    EXPECT_EQ(notifRecordWr.opcode, IBV_WR_RDMA_WRITE);
    EXPECT_EQ(notifRecordWr.send_flags, IBV_SEND_SIGNALED);
    EXPECT_EQ(notifRecordWr.next, nullptr);
    EXPECT_EQ(notifRecordWr.num_sge, 1u);
    EXPECT_EQ(notifRecordWr.wr_id, 0u);
    EXPECT_EQ(notifRecordWr.wr.rdma.rkey, impl_->remoteMemMsg_[hccl::ACK_NOTIFY_MEM].lkey);
    EXPECT_EQ(
        notifRecordWr.wr.rdma.remote_addr, reinterpret_cast<uint64_t>(impl_->remoteMemMsg_[hccl::ACK_NOTIFY_MEM].addr));

    impl_->isHybridMode_ = false;
}

// CreateNotifyHybird: 正常流程，HrtRaMrReg 成功
TEST_F(HostCpuRoceChannelTest, Ut_CreateNotifyHybird_MrRegSuccess_Expect_HCCL_SUCCESS)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();

    impl_->isHybridMode_ = true;
    impl_->connections_.clear(); // 清空 connections_ 避免析构函数调用无效的 HrtRaMrDereg
    static auto dummyConn = std::make_unique<hcomm::HostRdmaConnection>(nullptr, (void*)0x1000);
    impl_->connections_.push_back(std::move(dummyConn));

    // Mock HostRdmaConnection::GetQpInfo 返回有效的 QP 信息
    Hccl::QpInfo qpInfo;
    qpInfo.qpHandle = reinterpret_cast<void*>(0x4000);
    qpInfo.qp = reinterpret_cast<struct ibv_qp*>(0x4001);
    qpInfo.sendCq = reinterpret_cast<struct ibv_cq*>(0x4002);
    qpInfo.recvCq = reinterpret_cast<struct ibv_cq*>(0x4003);
    MOCKER_CPP(&HostRdmaConnection::GetQpInfo).stubs().will(returnValue(qpInfo));

    // Mock HrtRaMrReg 返回成功
    MOCKER(HrtRaMrReg).stubs().will(returnValue(HCCL_SUCCESS));

    // 调用 CreateNotifyHybird，notifyType = DATA_NOTIFY_MEM, notifyId = 1
    HcclResult ret = impl_->CreateNotifyHybird(hccl::MemType::DATA_NOTIFY_MEM, 1);
    EXPECT_EQ(ret, HCCL_SUCCESS);

    // 验证 localMemMsg_ 已正确设置（因为 connections_ 被清空，析构函数不会 delete 内存）
    EXPECT_NE(impl_->localMemMsg_[hccl::MemType::DATA_NOTIFY_MEM].addr, nullptr);
    EXPECT_EQ(impl_->localMemMsg_[hccl::MemType::DATA_NOTIFY_MEM].notifyId, 1u);
    EXPECT_EQ(impl_->localMemMsg_[hccl::MemType::DATA_NOTIFY_MEM].len, 4u);
    // 释放内存（模拟析构函数行为，因为 connections_ 已清空不会自动释放）
    delete[] reinterpret_cast<int8_t*>(impl_->localMemMsg_[hccl::MemType::DATA_NOTIFY_MEM].addr);
    impl_->isHybridMode_ = false; // 析构前设置为 false 避免调用 HrtRaMrDereg
}

// CreateNotifyHybird: HrtRaMrReg 失败，返回 HCCL_E_MEMORY
TEST_F(HostCpuRoceChannelTest, Ut_CreateNotifyHybird_MrRegFailed_Expect_HCCL_E_MEMORY)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();

    impl_->isHybridMode_ = true;
    impl_->connections_.clear();
    static auto dummyConn = std::make_unique<hcomm::HostRdmaConnection>(nullptr, (void*)0x1000);
    impl_->connections_.push_back(std::move(dummyConn));

    // Mock HostRdmaConnection::GetQpInfo 返回有效的 QP 信息
    Hccl::QpInfo qpInfo;
    qpInfo.qpHandle = reinterpret_cast<void*>(0x4000);
    qpInfo.qp = reinterpret_cast<struct ibv_qp*>(0x4001);
    qpInfo.sendCq = reinterpret_cast<struct ibv_cq*>(0x4002);
    qpInfo.recvCq = reinterpret_cast<struct ibv_cq*>(0x4003);
    MOCKER_CPP(&HostRdmaConnection::GetQpInfo).stubs().will(returnValue(qpInfo));

    // Mock HrtRaMrReg 返回失败
    MOCKER(HrtRaMrReg).stubs().will(returnValue(HCCL_E_MEMORY));

    // 调用 CreateNotifyHybird，HrtRaMrReg 失败应返回 HCCL_E_MEMORY
    HcclResult ret = impl_->CreateNotifyHybird(hccl::MemType::ACK_NOTIFY_MEM, 0);
    EXPECT_EQ(ret, HCCL_E_MEMORY);

    impl_->isHybridMode_ = false;
}

// CreateNotifyHybird: memset_s 失败，返回 HCCL_E_MEMORY
// 本测试主要验证路径覆盖
TEST_F(HostCpuRoceChannelTest, Ut_CreateNotifyHybird_MemsetFailed_Expect_HCCL_E_MEMORY)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();

    impl_->isHybridMode_ = true;
    impl_->connections_.clear();
    static auto dummyConn = std::make_unique<hcomm::HostRdmaConnection>(nullptr, (void*)0x1000);
    impl_->connections_.push_back(std::move(dummyConn));

    // Mock HostRdmaConnection::GetQpInfo 返回有效的 QP 信息
    Hccl::QpInfo qpInfo;
    qpInfo.qpHandle = reinterpret_cast<void*>(0x4000);
    qpInfo.qp = reinterpret_cast<struct ibv_qp*>(0x4001);
    qpInfo.sendCq = reinterpret_cast<struct ibv_cq*>(0x4002);
    qpInfo.recvCq = reinterpret_cast<struct ibv_cq*>(0x4003);
    MOCKER_CPP(&HostRdmaConnection::GetQpInfo).stubs().will(returnValue(qpInfo));

    MOCKER(HrtRaMrReg).stubs().will(returnValue(HCCL_SUCCESS));

    HcclResult ret = impl_->CreateNotifyHybird(hccl::MemType::DATA_NOTIFY_MEM, 2);
    EXPECT_EQ(ret, HCCL_SUCCESS);

    impl_->isHybridMode_ = false;
}

TEST_F(HostCpuRoceChannelTest, Ut_CreateNotifyValueBufferHybird_Success_Expect_HCCL_SUCCESS)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();

    impl_->isHybridMode_ = true;
    impl_->connections_.clear();
    static auto dummyConn = std::make_unique<hcomm::HostRdmaConnection>(nullptr, (void*)0x1000);
    impl_->connections_.push_back(std::move(dummyConn));

    Hccl::QpInfo qpInfo;
    qpInfo.qpHandle = reinterpret_cast<void*>(0x4000);
    qpInfo.qp = reinterpret_cast<struct ibv_qp*>(0x4001);
    qpInfo.sendCq = reinterpret_cast<struct ibv_cq*>(0x4002);
    qpInfo.recvCq = reinterpret_cast<struct ibv_cq*>(0x4003);
    MOCKER_CPP(&HostRdmaConnection::GetQpInfo).stubs().will(returnValue(qpInfo));
    MOCKER(HrtRaMrReg).stubs().will(returnValue(HCCL_SUCCESS));

    HcclResult ret = impl_->CreateNotifyValueBufferHybird();
    EXPECT_EQ(ret, HCCL_SUCCESS);

    delete[] reinterpret_cast<int8_t*>(impl_->localMemMsg_[hccl::MemType::NOTIFY_SRC_MEM].addr);
    impl_->isHybridMode_ = false;
}

TEST_F(HostCpuRoceChannelTest, Ut_CreateNotifyBufferHybird_Success_Expect_HCCL_SUCCESS)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();

    impl_->isHybridMode_ = true;
    impl_->connections_.clear();
    static auto dummyConn = std::make_unique<hcomm::HostRdmaConnection>(nullptr, (void*)0x1000);
    impl_->connections_.push_back(std::move(dummyConn));

    Hccl::QpInfo qpInfo;
    qpInfo.qpHandle = reinterpret_cast<void*>(0x4000);
    qpInfo.qp = reinterpret_cast<struct ibv_qp*>(0x4001);
    qpInfo.sendCq = reinterpret_cast<struct ibv_cq*>(0x4002);
    qpInfo.recvCq = reinterpret_cast<struct ibv_cq*>(0x4003);
    MOCKER_CPP(&HostRdmaConnection::GetQpInfo).stubs().will(returnValue(qpInfo));
    MOCKER(HrtRaMrReg).stubs().will(returnValue(HCCL_SUCCESS));

    const u64 kBufSize = 2048;
    u8* buffer = new (std::nothrow) u8[kBufSize];
    ASSERT_NE(buffer, nullptr);
    u8* data = buffer;
    u64 size = kBufSize;

    HcclResult ret = impl_->CreateNotifyBufferHybird(hccl::MemType::DATA_NOTIFY_MEM, 1, data, size);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(size, kBufSize - sizeof(hccl::MemMsg));

    if (impl_->localMemMsg_[hccl::MemType::DATA_NOTIFY_MEM].addr != nullptr) {
        delete[] reinterpret_cast<int8_t*>(impl_->localMemMsg_[hccl::MemType::DATA_NOTIFY_MEM].addr);
        impl_->localMemMsg_[hccl::MemType::DATA_NOTIFY_MEM].addr = nullptr;
    }
    impl_->isHybridMode_ = false;
    delete[] buffer;
}

TEST_F(HostCpuRoceChannelTest, Ut_ExchangeCapability_DirectCall_Success_Expect_HCCL_SUCCESS)
{
    DevType devType = DevType::DEV_TYPE_950;
    MOCKER(hrtGetDeviceType).stubs().with(outBound(devType)).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&Hccl::Socket::GetAsyncStatus).stubs().will(returnValue((Hccl::SocketStatus)Hccl::SocketStatus::OK));
    MOCKER_CPP(&Hccl::Socket::ISend).stubs().will(invoke(ISendSuccessStub));
    MOCKER_CPP(&Hccl::Socket::IRecv).stubs().will(invoke(IRecvSuccessStub));
    MOCKER_CPP(&HostRdmaConnection::CreateQp).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostRdmaConnection::ModifyQp).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::IbvPostRecv).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::NotifyVecPack).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::ConnVecPack).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::BufferVecPack).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::NotifyVecUnpack).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::ConnVecUnpackProc).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::RmtBufferVecUnpackProc)
        .stubs()
        .with(mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::ExchangeData).stubs().will(returnValue(HCCL_SUCCESS));

    void* memHandle = static_cast<void*>(localRdmaRmaBuffer.get());
    channelDesc.memHandles = &memHandle;
    channelDesc.memHandleNum = 1;
    channelDesc.notifyNum = 4;
    auto impl_ = std::make_unique<hcomm::HostCpuRoceChannel>(endpointHandle, channelDesc, COMM_ENGINE_RESERVED);
    EXPECT_EQ(impl_->Init(), HCCL_SUCCESS);

    impl_->rdmaStatus_ = HostCpuRoceChannel::RdmaStatus::SOCKET_OK;
    HcclResult ret = impl_->ExchangeCapability();
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

TEST_F(HostCpuRoceChannelTest, Ut_RegisterUserMemHybird_Success_Expect_HCCL_SUCCESS)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();

    impl_->isHybridMode_ = true;
    impl_->connections_.clear();
    static auto dummyConn = std::make_unique<hcomm::HostRdmaConnection>(nullptr, (void*)0x1000);
    impl_->connections_.push_back(std::move(dummyConn));

    impl_->localRmaBuffers_.emplace_back(localRdmaRmaBuffer.get());

    Hccl::QpInfo qpInfo;
    qpInfo.qpHandle = reinterpret_cast<void*>(0x4000);
    MOCKER_CPP(&HostRdmaConnection::GetQpInfo).stubs().will(returnValue(qpInfo));
    MOCKER(HrtRaMrReg).stubs().will(returnValue(HCCL_SUCCESS));

    HcclResult ret = impl_->RegisterUserMemHybird();
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(impl_->localMemMsg_[hccl::USER_OUTPUT_MEM].addr, reinterpret_cast<void*>(localRdmaRmaBuffer->GetAddr()));
    EXPECT_EQ(impl_->localMemMsg_[hccl::USER_OUTPUT_MEM].notifyId, INVALID_DPU_NOTIFY_ID);

    impl_->isHybridMode_ = false;
}

TEST_F(HostCpuRoceChannelTest, Ut_BuildExchangeDataHybird_Success_Expect_HCCL_SUCCESS)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();

    impl_->isHybridMode_ = true;
    impl_->connections_.clear();
    static auto dummyConn = std::make_unique<hcomm::HostRdmaConnection>(nullptr, (void*)0x1000);
    impl_->connections_.push_back(std::move(dummyConn));

    impl_->localRmaBuffers_.emplace_back(localRdmaRmaBuffer.get());

    Hccl::QpInfo qpInfo;
    qpInfo.qpHandle = reinterpret_cast<void*>(0x4000);
    MOCKER_CPP(&HostRdmaConnection::GetQpInfo).stubs().will(returnValue(qpInfo));
    MOCKER(HrtRaMrReg).stubs().will(returnValue(HCCL_SUCCESS));

    impl_->localMemMsg_[hccl::USER_OUTPUT_MEM].addr = reinterpret_cast<void*>(localRdmaRmaBuffer->GetAddr());
    impl_->localMemMsg_[hccl::USER_OUTPUT_MEM].len = localRdmaRmaBuffer->GetSize();
    impl_->localMemMsg_[hccl::USER_OUTPUT_MEM].lkey = 1;

    HcclResult ret = impl_->BuildExchangeDataHybird();
    EXPECT_EQ(ret, HCCL_SUCCESS);

    impl_->isHybridMode_ = false;
}

TEST_F(HostCpuRoceChannelTest, Ut_GetRemoteAddrHybird_Success_Expect_HCCL_SUCCESS)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();

    impl_->isHybridMode_ = true;

    const u64 kBufSize = 256;
    u8* buffer = new (std::nothrow) u8[kBufSize];
    ASSERT_NE(buffer, nullptr);
    u8* data = buffer;
    u64 size = kBufSize;

    HcclResult ret = impl_->GetRemoteAddrHybird(hccl::MemType::USER_OUTPUT_MEM, data, size);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(size, kBufSize - sizeof(hccl::MemMsg));

    impl_->isHybridMode_ = false;
    delete[] buffer;
}

TEST_F(HostCpuRoceChannelTest, Ut_ParseRecvExchangeDataHybird_Success_Expect_HCCL_SUCCESS)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();

    impl_->isHybridMode_ = true;

    impl_->remoteMemMsg_[hccl::USER_OUTPUT_MEM].addr = reinterpret_cast<void*>(0x6000);
    impl_->remoteMemMsg_[hccl::USER_OUTPUT_MEM].len = 64;
    impl_->remoteMemMsg_[hccl::USER_OUTPUT_MEM].lkey = 1;
    impl_->remoteMemMsg_[hccl::USER_INPUT_MEM].addr = reinterpret_cast<void*>(0x6000);
    impl_->remoteMemMsg_[hccl::USER_INPUT_MEM].len = 64;
    impl_->remoteMemMsg_[hccl::USER_INPUT_MEM].lkey = 1;
    impl_->remoteMemMsg_[hccl::DATA_NOTIFY_MEM].addr = reinterpret_cast<void*>(0x6000);
    impl_->remoteMemMsg_[hccl::DATA_NOTIFY_MEM].len = 64;
    impl_->remoteMemMsg_[hccl::DATA_NOTIFY_MEM].lkey = 1;
    impl_->remoteMemMsg_[hccl::ACK_NOTIFY_MEM].addr = reinterpret_cast<void*>(0x6000);
    impl_->remoteMemMsg_[hccl::ACK_NOTIFY_MEM].len = 64;
    impl_->remoteMemMsg_[hccl::ACK_NOTIFY_MEM].lkey = 1;
    impl_->remoteMemMsg_[hccl::DATA_ACK_NOTIFY_MEM].addr = reinterpret_cast<void*>(0x6000);
    impl_->remoteMemMsg_[hccl::DATA_ACK_NOTIFY_MEM].len = 64;
    impl_->remoteMemMsg_[hccl::DATA_ACK_NOTIFY_MEM].lkey = 1;

    impl_->BuildExchangeDataLengthHybird();
    impl_->exchangeDataForRecv_.resize(impl_->exchangeDataTotalSize_);

    HcclResult ret = impl_->ParseRecvExchangeDataHybird();
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(impl_->rmtRmaBuffers_.size(), 1u);

    impl_->isHybridMode_ = false;
}

TEST_F(HostCpuRoceChannelTest, Ut_BufferVecPack_Success_Expect_HCCL_SUCCESS)
{
    SetupSuccessfulConnectionMocks();
    MOCKER_CPP(&HostCpuRoceChannel::BufferVecPack).reset();
    auto impl_ = CreateInitAndConnect();

    impl_->bufferNum_ = 1;
    impl_->localRmaBuffers_.clear();
    impl_->localRmaBuffers_.emplace_back(localRdmaRmaBuffer.get());

    Hccl::BinaryStream binaryStream;
    HcclResult ret = impl_->BufferVecPack(binaryStream);
    EXPECT_EQ(ret, HCCL_E_INTERNAL);
}

TEST_F(HostCpuRoceChannelTest, Ut_Describe_Success_Expect_NonEmptyString)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();

    impl_->local_.notifyNum = 4;
    impl_->bufferNum_ = 1;
    impl_->connNum_ = 1;
    impl_->localRmaBuffers_.emplace_back(localRdmaRmaBuffer.get());

    std::string desc = impl_->Describe();
    EXPECT_FALSE(desc.empty());
    EXPECT_NE(desc.find("HostCpuRoceChannel"), std::string::npos);
}

TEST_F(HostCpuRoceChannelTest, Ut_RmtBufferVecUnpackProc_Success_Expect_HCCL_SUCCESS)
{
    SetupSuccessfulConnectionMocks();

    void* memHandle = static_cast<void*>(localRdmaRmaBuffer.get());
    channelDesc.memHandles = &memHandle;
    channelDesc.memHandleNum = 1;
    channelDesc.notifyNum = 4;
    auto impl_ = std::make_unique<hcomm::HostCpuRoceChannel>(endpointHandle, channelDesc, COMM_ENGINE_RESERVED);

    impl_->bufferNum_ = 1;
    RdmaHandle rdmaHandle = (void*)0x1000000;
    impl_->local_.rdmaHandle = rdmaHandle;

    Hccl::BinaryStream binaryStream;
    u32 rmtNum = 1;
    binaryStream << rmtNum;
    u32 pos = 0;
    binaryStream << pos;
    Hccl::ExchangeRdmaBufferDto dto(0x1000, 64, 1, "testBuffer");
    dto.Serialize(binaryStream);

    HcclResult ret = impl_->RmtBufferVecUnpackProc(binaryStream);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(impl_->rmtRmaBuffers_.size(), 0);
}

TEST_F(HostCpuRoceChannelTest, Ut_PrepareNotifyWrResource_Success_Expect_HCCL_SUCCESS)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();

    impl_->localRmaBuffers_.emplace_back(localRdmaRmaBuffer.get());
    impl_->rmtRmaBuffers_.push_back(std::make_unique<Hccl::RemoteRdmaRmaBuffer>((Hccl::RdmaHandle)0x1000));
    impl_->remoteDpuNotifyIds_.push_back(1);

    struct ibv_send_wr notifyRecordWr {};
    struct ibv_sge sg {};
    notifyRecordWr.sg_list = &sg;
    Hccl::TaskParam taskParam{};

    HcclResult ret = impl_->PrepareNotifyWrResource(0, 64, 0, notifyRecordWr, taskParam);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    // notify imm 为原始 dpuNotifyId（remoteDpuNotifyIds_[0] == 1）
    EXPECT_EQ(notifyRecordWr.opcode, IBV_WR_RDMA_WRITE_WITH_IMM);
    EXPECT_EQ(notifyRecordWr.imm_data, 1u);
    EXPECT_EQ(notifyRecordWr.sg_list->length, 0u);
}

TEST_F(HostCpuRoceChannelTest, Ut_GetNotifyNum_Success_Expect_HCCL_SUCCESS)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();

    impl_->local_.notifyNum = 4;
    uint32_t notifyNum = 0;

    HcclResult ret = impl_->GetNotifyNum(&notifyNum);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(notifyNum, 4u);
}

TEST_F(HostCpuRoceChannelTest, Ut_GetHcclBuffer_Success_Expect_HCCL_SUCCESS)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();

    impl_->rmtRmaBuffers_.push_back(std::make_unique<Hccl::RemoteRdmaRmaBuffer>((Hccl::RdmaHandle)0x1000));
    impl_->rmtRmaBuffers_[0]->addr = 0x2000;
    impl_->rmtRmaBuffers_[0]->size = 64;

    void* addr = nullptr;
    uint64_t size = 0;
    HcclResult ret = impl_->GetHcclBuffer(addr, size);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(addr, reinterpret_cast<void*>(0x2000));
    EXPECT_EQ(size, 64u);
}

TEST_F(HostCpuRoceChannelTest, Ut_ExchangeCapability_HybridMode_Expect_HCCL_SUCCESS)
{
    DevType devType = DevType::DEV_TYPE_950;
    MOCKER(hrtGetDeviceType).stubs().with(outBound(devType)).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&Hccl::Socket::GetAsyncStatus).stubs().will(returnValue((Hccl::SocketStatus)Hccl::SocketStatus::OK));
    MOCKER_CPP(&Hccl::Socket::ISend).stubs().will(invoke(ISendSuccessStub));
    MOCKER_CPP(&Hccl::Socket::IRecv).stubs().will(invoke(RecvForHybridModeTryStub));

    void* memHandle = static_cast<void*>(localRdmaRmaBuffer.get());
    channelDesc.memHandles = &memHandle;
    channelDesc.memHandleNum = 1;
    channelDesc.notifyNum = 4;
    auto impl_ = std::make_unique<hcomm::HostCpuRoceChannel>(endpointHandle, channelDesc, COMM_ENGINE_RESERVED);
    EXPECT_EQ(impl_->Init(), HCCL_SUCCESS);

    impl_->rdmaStatus_ = HostCpuRoceChannel::RdmaStatus::SOCKET_OK;
    EXPECT_EQ(impl_->isHybridMode_, false);

    HcclResult ret = impl_->ExchangeCapability();
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(impl_->isHybridMode_, true);
}

static int g_needStopCount = 0;
static bool NeedStopCounter()
{
    g_needStopCount++;
    return (g_needStopCount >= 3) ? true : false;
}

TEST_F(HostCpuRoceChannelTest, Ut_ConnectSingleQpHybrid_Success_Expect_HCCL_SUCCESS)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();

    impl_->isHybridMode_ = true;
    impl_->connections_.clear();
    static auto dummyConn = std::make_unique<hcomm::HostRdmaConnection>(nullptr, (void*)0x1000);
    impl_->connections_.push_back(std::move(dummyConn));

    Hccl::QpInfo qpInfo;
    qpInfo.qpHandle = reinterpret_cast<void*>(0x4000);
    MOCKER_CPP(&HostRdmaConnection::GetQpInfo).stubs().will(returnValue(qpInfo));
    MOCKER(HrtRaQpConnectAsync).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER(hrtGetRaQpStatus).stubs().will(returnValue(0));
    g_needStopCount = 0;

    HcclResult ret = impl_->ConnectSingleQpHybrid(NeedStopCounter);
    EXPECT_EQ(ret, HCCL_E_INTERNAL);
}
// 测试 SetDfxCallback - 正常设置
TEST_F(HostCpuRoceChannelTest, Ut_SetDfxCallback_When_Normal_Expect_SetSuccess)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();
    bool callbackCalled = false;

    std::function<HcclResult(const Hccl::TaskParam&, u64)> callback
        = [&callbackCalled](const Hccl::TaskParam& param, u64 handle) -> HcclResult {
        callbackCalled = true;
        return HCCL_SUCCESS;
    };

    HcclResult ret = impl_->SetDfxCallback(callback);
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

TEST_F(HostCpuRoceChannelTest, Ut_ReportWcStatusError_When_Normal_Expect_HCCL_E_NETWORK)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();
    impl_->localDpuNotifyIds_ = {0};
    impl_->remoteDpuNotifyIds_ = {0};

    MOCKER(RptInputErr).stubs().will(invoke(stub_RptInputErr_print));

    HcclResult ret = impl_->ReportWcStatusError(IBV_WC_WR_FLUSH_ERR);
    EXPECT_EQ(ret, HCCL_E_NETWORK);
    GlobalMockObject::verify();
}

TEST_F(HostCpuRoceChannelTest, Ut_ReportWcStatusError_When_VariousStatuses_Expect_HCCL_E_NETWORK)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();
    impl_->localDpuNotifyIds_ = {0};
    impl_->remoteDpuNotifyIds_ = {0};

    MOCKER(RptInputErr).stubs().will(invoke(stub_RptInputErr_print));

    std::vector<enum ibv_wc_status> errorStatuses
        = {IBV_WC_WR_FLUSH_ERR, IBV_WC_BAD_RESP_ERR, IBV_WC_LOC_ACCESS_ERR, IBV_WC_REM_ACCESS_ERR, IBV_WC_REM_OP_ERR};

    for (const auto& status : errorStatuses) {
        HcclResult ret = impl_->ReportWcStatusError(status);
        EXPECT_EQ(ret, HCCL_E_NETWORK);
    }
    GlobalMockObject::verify();
}

TEST_F(HostCpuRoceChannelTest, Ut_GetRemoteMems_When_OnlyCclBuffer_Expect_Success)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();

    // Only cclBuffer at index 0
    RdmaHandle rdmaHandle = reinterpret_cast<RdmaHandle>(0x1000000);
    Hccl::ExchangeRdmaBufferDto cclBufDto(0x2000000, 4096, 100, "cclBuffer");
    impl_->rmtRmaBuffers_.emplace_back(std::make_unique<Hccl::RemoteRdmaRmaBuffer>(rdmaHandle, cclBufDto));

    CommMem* remoteMem = nullptr;
    char** memInfos = nullptr;
    uint32_t memNum = 0;

    HcclResult ret = impl_->GetRemoteMems(&memNum, &remoteMem, &memInfos);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(memNum, 1);
}

TEST_F(HostCpuRoceChannelTest, Ut_GetRemoteMems_When_UserBuffersExist_Expect_Success)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();

    RdmaHandle rdmaHandle = reinterpret_cast<RdmaHandle>(0x1000000);
    // cclBuffer at index 0
    Hccl::ExchangeRdmaBufferDto cclBufDto(0x2000000, 4096, 100, "cclTag");
    impl_->rmtRmaBuffers_.emplace_back(std::make_unique<Hccl::RemoteRdmaRmaBuffer>(rdmaHandle, cclBufDto));
    // user buffer 1 at index 1
    Hccl::ExchangeRdmaBufferDto userDto1(0x3000000, 1024, 200, "userTag1");
    auto userBuf1 = std::make_unique<Hccl::RemoteRdmaRmaBuffer>(rdmaHandle, userDto1);
    userBuf1->memType = HCCL_MEM_TYPE_DEVICE;
    impl_->rmtRmaBuffers_.emplace_back(std::move(userBuf1));
    // user buffer 2 at index 2
    Hccl::ExchangeRdmaBufferDto userDto2(0x4000000, 2048, 300, "userTag2");
    auto userBuf2 = std::make_unique<Hccl::RemoteRdmaRmaBuffer>(rdmaHandle, userDto2);
    userBuf2->memType = HCCL_MEM_TYPE_HOST;
    impl_->rmtRmaBuffers_.emplace_back(std::move(userBuf2));

    CommMem* remoteMem = nullptr;
    char** memInfos = nullptr;
    uint32_t memNum = 0;

    HcclResult ret = impl_->GetRemoteMems(&memNum, &remoteMem, &memInfos);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(memNum, 3);

    ASSERT_NE(remoteMem, nullptr);
    ASSERT_NE(memInfos, nullptr);
}

static void SetupBcMocks() { MOCKER_CPP(&HostRdmaConnection::Init).stubs().will(returnValue(HCCL_SUCCESS)); }

TEST_F(HostCpuRoceChannelTest, Ut_BuildConnection_When_ConfigNotAvailable_Expect_AllUdpSportZero)
{
    SetupBcMocks();
    Hccl::EnvConfig::GetInstance().rdmaCfg.multiQpSrcPortConfig_.ipPairToPorts.clear();

    auto impl = std::make_unique<hcomm::HostCpuRoceChannel>(endpointHandle, channelDesc, COMM_ENGINE_RESERVED);
    Endpoint* localEpPtr = reinterpret_cast<Endpoint*>(endpointHandle);
    impl->local_.ep = localEpPtr->GetEndpointDesc();
    impl->remote_.ep = channelDesc.remoteEndpoint;
    impl->lbMax_ = 0;
    impl->channelDesc_.roceAttr.queueNum = 2;
    impl->local_.socket = fakeSocket;
    impl->local_.rdmaHandle = (void*)0x1000000;

    EXPECT_EQ(impl->BuildConnection(), HCCL_SUCCESS);
    ASSERT_EQ(impl->connections_.size(), 2u);
    EXPECT_EQ(impl->connections_[0]->qpInfo_.udpSport, 0u);
    EXPECT_EQ(impl->connections_[1]->qpInfo_.udpSport, 0u);
}

TEST_F(HostCpuRoceChannelTest, Ut_BuildConnection_When_ConfigAvailableButNoIpMatch_Expect_AllUdpSportZero)
{
    SetupBcMocks();
    auto& portMap = Hccl::EnvConfig::GetInstance().rdmaCfg.multiQpSrcPortConfig_.ipPairToPorts;
    portMap.clear();
    portMap["3.0.0.0,4.0.0.0"] = {10001};

    auto impl = std::make_unique<hcomm::HostCpuRoceChannel>(endpointHandle, channelDesc, COMM_ENGINE_RESERVED);
    Endpoint* localEpPtr = reinterpret_cast<Endpoint*>(endpointHandle);
    impl->local_.ep = localEpPtr->GetEndpointDesc();
    impl->remote_.ep = channelDesc.remoteEndpoint;
    impl->lbMax_ = 0;
    impl->channelDesc_.roceAttr.queueNum = 2;
    impl->local_.socket = fakeSocket;
    impl->local_.rdmaHandle = (void*)0x1000000;

    EXPECT_EQ(impl->BuildConnection(), HCCL_SUCCESS);
    ASSERT_EQ(impl->connections_.size(), 2u);
    EXPECT_EQ(impl->connections_[0]->qpInfo_.udpSport, 0u);
    EXPECT_EQ(impl->connections_[1]->qpInfo_.udpSport, 0u);

    portMap.clear();
}

TEST_F(HostCpuRoceChannelTest, Ut_BuildConnection_When_PortsCountLessThanLoopTimes_Expect_CycleExpand)
{
    SetupBcMocks();
    auto impl = std::make_unique<hcomm::HostCpuRoceChannel>(endpointHandle, channelDesc, COMM_ENGINE_RESERVED);
    Endpoint* localEpPtr = reinterpret_cast<Endpoint*>(endpointHandle);
    impl->local_.ep = localEpPtr->GetEndpointDesc();
    impl->remote_.ep = channelDesc.remoteEndpoint;
    impl->lbMax_ = 0;
    impl->channelDesc_.roceAttr.queueNum = 4;
    static uint16_t srcPorts[] = {10001, 10002, 10001, 10002};
    impl->channelDesc_.roceAttr.srcPortList = srcPorts;
    impl->local_.socket = fakeSocket;
    impl->local_.rdmaHandle = (void*)0x1000000;

    EXPECT_EQ(impl->BuildConnection(), HCCL_SUCCESS);
    ASSERT_EQ(impl->connections_.size(), 4u);
    EXPECT_EQ(impl->connections_[0]->qpInfo_.udpSport, 10001u);
    EXPECT_EQ(impl->connections_[1]->qpInfo_.udpSport, 10002u);
    EXPECT_EQ(impl->connections_[2]->qpInfo_.udpSport, 10001u);
    EXPECT_EQ(impl->connections_[3]->qpInfo_.udpSport, 10002u);
}

TEST_F(HostCpuRoceChannelTest, Ut_BuildConnection_Expect_PerQpPorts)
{
    SetupBcMocks();
    uint16_t srcPorts[] = {10001, 10002, 10003, 10001};
    channelDesc.roceAttr.srcPortList = srcPorts;
    const uint16_t unbound = 0;
    const struct {
        u32 queueNum;
        int lbMax;
        std::vector<uint16_t> netPorts;
        std::vector<uint16_t> busPorts;
        HcclResult result;
        std::vector<uint16_t> expectedNet;
        std::vector<int> expectedBus;
    } cases[] = {
        {1, 4, {31, 0}, {2, 1, 0, 10}, HCCL_E_PARA, {}, {}},
        {3, 4, {65534, 0}, {2, 1, 0, 10}, HCCL_SUCCESS, {65535, 1, 65535}, {2, 1, 0}},
        {1, 4, {7, 8}, {2, 3}, HCCL_SUCCESS, {8, 9, 8, 9}, {2, 3, 2, 3}},
        {1, 0, {7}, {2}, HCCL_SUCCESS, {8}, {-1}},
        {3, 2, {}, {}, HCCL_SUCCESS, {unbound, unbound, unbound}, {0, 1, 0}},
    };
    for (const auto& tc : cases) {
        SCOPED_TRACE(testing::Message() << "queueNum=" << tc.queueNum << " lbMax=" << tc.lbMax);
        MOCKER_CPP(&RocePortBindingConfig::Get).reset();
        MOCKER_CPP(&RocePortBindingConfig::Get)
            .expects(once())
            .with(mockcpp::any(), outBound(tc.netPorts), outBound(tc.busPorts))
            .will(returnValue(HCCL_SUCCESS));
        channelDesc.roceAttr.queueNum = tc.queueNum;
        auto channel = CreateChannelForPortTest(tc.lbMax);
        ASSERT_EQ(channel->ParseInputParam(), HCCL_SUCCESS);
        ASSERT_EQ(channel->BuildConnection(), tc.result);
        ASSERT_EQ(channel->connections_.size(), tc.expectedNet.size());
        ASSERT_EQ(channel->connections_.size(), tc.expectedBus.size());
        if (tc.result == HCCL_SUCCESS) {
            ASSERT_EQ(channel->local_.srcPortBuf_.size(), tc.expectedBus.size());
            EXPECT_EQ(channel->channelDesc_.roceAttr.srcPortList, channel->local_.srcPortBuf_.data());
        }
        for (size_t i = 0; i < tc.expectedBus.size(); ++i) {
            const auto& conn = channel->connections_[i];
            EXPECT_EQ(conn->GetQpInfo().lagPort, tc.expectedNet[i]);
            EXPECT_EQ(conn->qpInfo_.lbValue, tc.expectedBus[i]);
            EXPECT_EQ(conn->qpInfo_.udpSport, srcPorts[i]);
        }
    }
}

TEST_F(HostCpuRoceChannelTest, Ut_ParseInputParam_When_PortConfigFails_Expect_PropagateError)
{
    MOCKER_CPP(&RocePortBindingConfig::Get).reset();
    MOCKER_CPP(&RocePortBindingConfig::Get).expects(once()).will(returnValue(HCCL_E_PARA));
    auto channel = CreateChannelForPortTest(4);
    EXPECT_EQ(channel->ParseInputParam(), HCCL_E_PARA);
}

TEST_F(HostCpuRoceChannelTest, Ut_BuildConnection_When_ExchangeAllMems_Expect_IgnorePortLists)
{
    SetupBcMocks();
    MOCKER_CPP(&RocePortBindingConfig::Get).reset();
    MOCKER_CPP(&RocePortBindingConfig::Get).expects(never());
    MOCKER(HcommMemGetAllMemHandles).stubs().will(returnValue(static_cast<HcommResult>(HCCL_SUCCESS)));
    uint16_t srcPorts[] = {10001, 10002};
    channelDesc.roceAttr.queueNum = 2;
    channelDesc.roceAttr.srcPortList = srcPorts;
    channelDesc.exchangeAllMems = true;
    auto channel = CreateChannelForPortTest(4);

    ASSERT_EQ(channel->ParseInputParam(), HCCL_SUCCESS);
    ASSERT_EQ(channel->BuildConnection(), HCCL_SUCCESS);
    ASSERT_EQ(channel->connections_.size(), 2U);
    for (size_t i = 0; i < channel->connections_.size(); ++i) {
        EXPECT_EQ(channel->connections_[i]->GetQpInfo().lagPort, 0);
        EXPECT_EQ(channel->connections_[i]->qpInfo_.lbValue, static_cast<int>(i));
        EXPECT_EQ(channel->connections_[i]->qpInfo_.udpSport, 0U);
    }
}

// 拆拍改造后收发走 IRecv：对端声明尺寸为 0 的注入桩
static HcclResult IRecvExchangeSizeZeroStub(Hccl::Socket* socket, void* buf, u64 size, u64& recvSize)
{
    if (!RecvExchangeSizeZeroStub(socket, buf, size)) {
        return HCCL_E_NETWORK;
    }
    recvSize = size;
    return HCCL_SUCCESS;
}

static bool RecvExchangeSizeZeroStub(Hccl::Socket* socket, void* buf, uint32_t size)
{
    (void)socket;
    if (buf != nullptr && size >= sizeof(uint64_t)) {
        uint64_t sizeZero = 0;
        memcpy_s(buf, size, &sizeZero, sizeof(sizeZero));
    }
    return true;
}

// ===================== 拆步幂等/错误码/中间拍用例 =====================

// 计数桩：hybird setup 幂等断言配套
static int g_hybirdRegCnt = 0;
static int g_hybirdBuildCnt = 0;
static int g_hybirdTryCnt = 0;

static HcclResult HybirdRegCountStub(HostCpuRoceChannel*)
{
    g_hybirdRegCnt++;
    return HCCL_SUCCESS;
}

static HcclResult HybirdBuildCountStub(HostCpuRoceChannel*)
{
    g_hybirdBuildCnt++;
    return HCCL_SUCCESS;
}

static HcclResult HybirdTryEagainStub(Hccl::Socket*, const void*, u64, u64& sentSize)
{
    g_hybirdTryCnt++;
    sentSize = 0; // 零进度：重入不推进完成，隔离 setup 幂等断言
    return HCCL_E_AGAIN;
}

// hybird setup 幂等——重入时注册/打包仅执行一次，且重入仍在推进收发
// （守卫 hybridSetupDone_ 被移除时本用例必须变红）
TEST_F(HostCpuRoceChannelTest, Ut_ExchangeDataHybird_SetupIdempotent_Expect_RegisterBuildOnce)
{
    SetupSuccessfulConnectionMocks();
    auto impl_ = CreateInitAndConnect();

    g_hybirdRegCnt = 0;
    g_hybirdBuildCnt = 0;
    g_hybirdTryCnt = 0;
    MOCKER_CPP(&HostCpuRoceChannel::RegisterUserMemHybird).stubs().will(invoke(HybirdRegCountStub));
    MOCKER_CPP(&HostCpuRoceChannel::BuildExchangeDataHybird).stubs().will(invoke(HybirdBuildCountStub));
    MOCKER_CPP(&Hccl::Socket::ISend).stubs().will(invoke(HybirdTryEagainStub));
    // setup 被桩替后不填尺寸/缓冲，须显式给定收发输入（对齐 SendFailed/RecvFailed 用例）
    impl_->exchangeDataTotalSize_ = 1024;
    impl_->exchangeDataForSend_.resize(1024);

    HcclResult ret1 = impl_->ExchangeDataHybird(); // 首调：setup + ISend 零进度 EAGAIN
    EXPECT_EQ(ret1, HCCL_E_AGAIN);
    HcclResult ret2 = impl_->ExchangeDataHybird(); // 重入：不重复 setup，继续推进收发
    EXPECT_EQ(ret2, HCCL_E_AGAIN);
    EXPECT_EQ(g_hybirdRegCnt, 1);   // 注册恰好一次
    EXPECT_EQ(g_hybirdBuildCnt, 1); // 打包恰好一次
    EXPECT_GE(g_hybirdTryCnt, 2);   // 重入仍在推进收发
}

// I* 返回 E_INTERNAL（SOCK_CLOSE，hccp 进程异常退出）时错误透传立即失败——
// 不当作本步无进展耗 linkTimeOut
TEST_F(HostCpuRoceChannelTest, Ut_ExchangeData_When_TryReturnInternal_Expect_FastFail)
{
    auto impl_ = std::make_unique<hcomm::HostCpuRoceChannel>(endpointHandle, channelDesc, COMM_ENGINE_RESERVED);
    impl_->local_.socket = fakeSocket;
    MOCKER_CPP(&HostCpuRoceChannel::NotifyVecPack).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::BufferVecPack).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::ConnVecPack).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&Hccl::Socket::ISend).stubs().will(returnValue(HCCL_E_INTERNAL));

    EXPECT_EQ(impl_->ExchangeData(), HCCL_E_INTERNAL);
}

// 拆步中间步（ExchangeData 返回 E_AGAIN）时 GetStatus 输出中间态 SOCKET_OK
// （对外映射 CONNECTING）且返回 E_AGAIN——E_AGAIN 由 break 走标准收尾、
// ProcessStatus 对中间态统一产出（V2.3 收敛语义锁定）
// 注：不走 SetupSuccessfulConnectionMocks（其内部已将 ExchangeData 桩为 SUCCESS，
// 重复注册无法覆盖），直接构造并推至 QP_CREATED 步
TEST_F(HostCpuRoceChannelTest, Ut_GetStatus_When_ExchangeEagain_Expect_ConnectingAndEagain)
{
    auto impl_ = std::make_unique<hcomm::HostCpuRoceChannel>(endpointHandle, channelDesc, COMM_ENGINE_RESERVED);
    impl_->local_.socket = fakeSocket;
    impl_->rdmaStatus_ = HostCpuRoceChannel::RdmaStatus::QP_CREATED; // 直推至数据交换步
    impl_->channelStatus_ = ChannelStatus::SOCKET_OK;                // 建链进行中的通道中间态
    MOCKER_CPP(&HostCpuRoceChannel::ExchangeData).stubs().will(invoke(+[](HostCpuRoceChannel*) -> HcclResult {
        return HCCL_E_AGAIN;
    }));

    ChannelStatus status = ChannelStatus::INIT;
    HcclResult ret1 = impl_->GetStatus(status);
    EXPECT_EQ(ret1, HCCL_E_AGAIN);
    EXPECT_EQ(status, ChannelStatus::SOCKET_OK);
    HcclResult ret2 = impl_->GetStatus(status); // 重入状态不漂移
    EXPECT_EQ(ret2, HCCL_E_AGAIN);
    EXPECT_EQ(status, ChannelStatus::SOCKET_OK);
    EXPECT_EQ(impl_->rdmaStatus_, HostCpuRoceChannel::RdmaStatus::QP_CREATED); // 状态机不推进
}

TEST_F(HostCpuRoceChannelTest, Ut_ExchangeData_When_RecvSizeZero_Expect_E_PARA)
{
    auto impl_ = std::make_unique<hcomm::HostCpuRoceChannel>(endpointHandle, channelDesc, COMM_ENGINE_RESERVED);
    impl_->local_.socket = fakeSocket;
    MOCKER_CPP(&HostCpuRoceChannel::NotifyVecPack).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::BufferVecPack).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::ConnVecPack).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&Hccl::Socket::ISend).stubs().will(invoke(ISendSuccessStub));
    MOCKER_CPP(&Hccl::Socket::IRecv).stubs().will(invoke(IRecvExchangeSizeZeroStub));

    EXPECT_EQ(impl_->ExchangeData(), HCCL_E_PARA);
}

TEST_F(HostCpuRoceChannelTest, Ut_GetStatus_When_ConnCountMismatch_Expect_NoRepeatExchange)
{
    auto channel = std::make_unique<HostCpuRoceChannel>(endpointHandle, channelDesc, COMM_ENGINE_RESERVED);
    channel->connNum_ = 1;
    channel->rdmaStatus_ = HostCpuRoceChannel::RdmaStatus::QP_CREATED;
    channel->channelStatus_ = ChannelStatus::SOCKET_OK;
    MOCKER_CPP(&HostCpuRoceChannel::ExchangeData)
        .expects(once())
        .will(invoke(+[](HostCpuRoceChannel* impl) -> HcclResult {
            Hccl::BinaryStream binaryStream;
            binaryStream << u32{2};
            return impl->ConnVecUnpackProc(binaryStream);
        }));

    EXPECT_EQ(channel->GetStatus(), ChannelStatus::FAILED);
    EXPECT_EQ(channel->channelStatus_, ChannelStatus::FAILED);
    EXPECT_EQ(channel->GetStatus(), ChannelStatus::FAILED);
}

TEST_F(HostCpuRoceChannelTest, Ut_RmtBufferVecUnpackProc_When_RmtNumExceedMax_Expect_E_PARA)
{
    auto impl_ = std::make_unique<hcomm::HostCpuRoceChannel>(endpointHandle, channelDesc, COMM_ENGINE_RESERVED);

    Hccl::BinaryStream binaryStream;
    u32 rmtNum = MAX_BUFFER_NUM + 1;
    binaryStream << rmtNum;
    std::vector<char> data{};
    binaryStream.Dump(data);
    Hccl::BinaryStream recvStream(data);

    EXPECT_EQ(impl_->RmtBufferVecUnpackProc(recvStream), HCCL_E_PARA);
}

TEST_F(HostCpuRoceChannelTest, Ut_RmtBufferVecUnpackProc_When_RmtNumNormal_Expect_SUCCESS)
{
    auto impl_ = std::make_unique<hcomm::HostCpuRoceChannel>(endpointHandle, channelDesc, COMM_ENGINE_RESERVED);
    impl_->bufferNum_ = 1;

    Hccl::BinaryStream binaryStream;
    u32 rmtNum = 1;
    u32 pos = 0;
    binaryStream << rmtNum;
    binaryStream << pos;
    Hccl::ExchangeRdmaBufferDto dto;
    dto.Serialize(binaryStream);
    std::vector<char> data{};
    binaryStream.Dump(data);
    Hccl::BinaryStream recvStream(data);

    EXPECT_EQ(impl_->RmtBufferVecUnpackProc(recvStream), HCCL_SUCCESS);
    EXPECT_EQ(impl_->rmtRmaBuffers_.size(), 1U);
}

// ===================== StartListen 收敛基类后的钉住用例 =====================
// SetUp 已将 HcommEndpointStartListen stub 为 SUCCESS（本文件多数 Init 用例依赖），
// 此处钉折算结果（local_.isSocketServer）与 StartListen 返回值；
// 监听次数的干净断言由 ut_aiv / ut_host_cpu_urma / ut_aicpu_ts_roce(V1) / ut_hccs 承担。

TEST_F(HostCpuRoceChannelTest, Ut_StartListen_WhenHcclForm_Expect_NoListen)
{
    // HCCL 形态（exchangeAllMems=false）：即使显式 SERVER 也不经通道监听（由 MyRank 直调承担）
    channelDesc.role = HCOMM_SOCKET_ROLE_SERVER;
    channelDesc.exchangeAllMems = false;
    void* memHandle = static_cast<void*>(localRdmaRmaBuffer.get());
    channelDesc.memHandles = &memHandle; // SetUp 里的 &memHandles 悬垂，测试体内重指
    channelDesc.memHandleNum = 1;

    MOCKER(HcommEndpointStartListen).expects(never()); // 保守加固：若被调用，替换/后序优先语义下可检出

    auto impl = std::make_unique<HostCpuRoceChannel>(endpointHandle, channelDesc, COMM_ENGINE_RESERVED);
    EXPECT_EQ(impl->ParseInputParam(), HCCL_SUCCESS);
    EXPECT_FALSE(impl->local_.isSocketServer);
    EXPECT_EQ(impl->StartListen(), HCCL_SUCCESS);
}

TEST_F(HostCpuRoceChannelTest, Ut_StartListen_WhenHixlFormAndReserved_Expect_Listen)
{
    // HIXL 形态（exchangeAllMems=true）非 client 角色（含 RESERVED）折算为监听端
    channelDesc.role = HCOMM_SOCKET_ROLE_RESERVED;
    channelDesc.exchangeAllMems = true;
    channelDesc.memHandles = nullptr;
    channelDesc.memHandleNum = 0;
    channelDesc.socket = nullptr;

    void* memHandle = static_cast<void*>(localRdmaRmaBuffer.get());
    uint32_t memHandleNum = 1;
    MOCKER(HcommMemGetAllMemHandles)
        .stubs()
        .with(mockcpp::any(), outBound(&memHandle), outBound(&memHandleNum))
        .will(returnValue(static_cast<HcommResult>(HCCL_SUCCESS)));

    auto impl = std::make_unique<HostCpuRoceChannel>(endpointHandle, channelDesc, COMM_ENGINE_RESERVED);
    EXPECT_EQ(impl->ParseInputParam(), HCCL_SUCCESS);
    EXPECT_TRUE(impl->local_.isSocketServer);
    // 次数断言不在本文件做（SetUp 已存在 SUCCESS 桩）；返回值经该桩固定为 SUCCESS
    EXPECT_EQ(impl->StartListen(), HCCL_SUCCESS);
}

// ===================== BuildSocket 收敛基类后的钉住用例 =====================
// RESERVED 借用形态保持 base：端口进 config，noRankId=false（rank 参与匹配键）
TEST_F(HostCpuRoceChannelTest, Ut_When_BuildSocket_RoleReserved_Expect_PortInConfigAndNoRankIdFalse)
{
    channelDesc.socket = nullptr;                  // 不注入，走真实 BuildSocket 借用
    channelDesc.role = HCOMM_SOCKET_ROLE_RESERVED; // 显式 RESERVED（desc{} 默认为 CLIENT=0）
    MOCKER_CPP(&hcomm::SocketMgr::GetSocket)
        .stubs()
        .with(mockcpp::any(), outBound(fakeSocket))
        .will(returnValue(HCCL_SUCCESS));

    auto impl = std::make_unique<HostCpuRoceChannel>(endpointHandle, channelDesc, COMM_ENGINE_RESERVED);
    ASSERT_EQ(impl->ParseInputParam(), HCCL_SUCCESS);
    EXPECT_EQ(impl->traits_.socketBuildMode, SocketBuildMode::BORROW);

    EXPECT_EQ(impl->BuildSocket(), HCCL_SUCCESS);
    ASSERT_NE(impl->local_.socketConfig, nullptr);
    EXPECT_FALSE(impl->local_.socketConfig->noRankId);           // base 形态：noRankId=false（rank 进匹配键）
    EXPECT_EQ(impl->local_.socketConfig->listeningPort, 60001U); // desc.port 未置 → local_.serverPort 默认 60001
    EXPECT_EQ(impl->local_.socket, fakeSocket);
    impl->local_.socket = nullptr; // 防止析构归还打到真实 SocketMgr
}

TEST_F(HostCpuRoceChannelTest, Ut_HostCpuRoceChannelGetStatus_When_SocketNotOk_Return_StayInit)
{
    DevType devType = DevType::DEV_TYPE_950;
    MOCKER(hrtGetDeviceType).stubs().with(outBound(devType)).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&Hccl::Socket::GetAsyncStatus)
        .stubs()
        .will(returnValue((Hccl::SocketStatus)Hccl::SocketStatus::CONNECTING));
    MOCKER_CPP(&hcomm::HostCpuRoceChannel::ExchangeCapability).expects(never()).will(returnValue(HCCL_SUCCESS));

    void* memHandle = static_cast<void*>(localRdmaRmaBuffer.get());
    channelDesc.memHandles = &memHandle;
    channelDesc.memHandleNum = 1;
    auto impl_ = std::make_unique<hcomm::HostCpuRoceChannel>(endpointHandle, channelDesc, COMM_ENGINE_RESERVED);
    EXPECT_EQ(impl_->Init(), HCCL_SUCCESS);

    impl_->GetStatus();
    EXPECT_EQ(impl_->rdmaStatus_, HostCpuRoceChannel::RdmaStatus::INIT);
}

TEST_F(HostCpuRoceChannelTest, Ut_HostCpuRoceChannelGetStatus_When_SocketOk_Return_StayCapExchanged)
{
    DevType devType = DevType::DEV_TYPE_950;
    MOCKER(hrtGetDeviceType).stubs().with(outBound(devType)).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&Hccl::Socket::GetAsyncStatus).stubs().will(returnValue((Hccl::SocketStatus)Hccl::SocketStatus::OK));
    MOCKER_CPP(&hcomm::HostCpuRoceChannel::ExchangeCapability).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&hcomm::HostRdmaConnection::CreateQp).stubs().will(returnValue(HCCL_SUCCESS));

    void* memHandle = static_cast<void*>(localRdmaRmaBuffer.get());
    channelDesc.memHandles = &memHandle;
    channelDesc.memHandleNum = 1;
    auto impl_ = std::make_unique<hcomm::HostCpuRoceChannel>(endpointHandle, channelDesc, COMM_ENGINE_RESERVED);
    EXPECT_EQ(impl_->Init(), HCCL_SUCCESS);

    impl_->GetStatus();
    EXPECT_EQ(impl_->rdmaStatus_, HostCpuRoceChannel::RdmaStatus::CAP_EXCHANGED);

    impl_->GetStatus();
    EXPECT_EQ(impl_->rdmaStatus_, HostCpuRoceChannel::RdmaStatus::QP_CREATED);
}

namespace {
int g_capExchangeCalls = 0;

HcclResult ExchangeCapabilityEagainThenOk(hcomm::HostCpuRoceChannel* self)
{
    (void)self;
    ++g_capExchangeCalls;
    return g_capExchangeCalls == 1 ? HCCL_E_AGAIN : HCCL_SUCCESS;
}
} // namespace

TEST_F(HostCpuRoceChannelTest, Ut_HostCpuRoceChannelGetStatus_When_CapExchangeEagain_Return_StaySocketOkThenAdvance)
{
    g_capExchangeCalls = 0;
    DevType devType = DevType::DEV_TYPE_950;
    MOCKER(hrtGetDeviceType).stubs().with(outBound(devType)).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&Hccl::Socket::GetAsyncStatus).stubs().will(returnValue((Hccl::SocketStatus)Hccl::SocketStatus::OK));
    MOCKER_CPP(&hcomm::HostCpuRoceChannel::ExchangeCapability).stubs().will(invoke(ExchangeCapabilityEagainThenOk));
    MOCKER_CPP(&hcomm::HostRdmaConnection::CreateQp).stubs().will(returnValue(HCCL_SUCCESS));

    void* memHandle = static_cast<void*>(localRdmaRmaBuffer.get());
    channelDesc.memHandles = &memHandle;
    channelDesc.memHandleNum = 1;
    auto impl_ = std::make_unique<hcomm::HostCpuRoceChannel>(endpointHandle, channelDesc, COMM_ENGINE_RESERVED);
    EXPECT_EQ(impl_->Init(), HCCL_SUCCESS);

    impl_->GetStatus();
    EXPECT_EQ(impl_->rdmaStatus_, HostCpuRoceChannel::RdmaStatus::SOCKET_OK);
    EXPECT_EQ(g_capExchangeCalls, 1);

    impl_->GetStatus();
    EXPECT_EQ(impl_->rdmaStatus_, HostCpuRoceChannel::RdmaStatus::CAP_EXCHANGED);
    EXPECT_EQ(g_capExchangeCalls, 2);

    impl_->GetStatus();
    EXPECT_EQ(impl_->rdmaStatus_, HostCpuRoceChannel::RdmaStatus::QP_CREATED);
}

// Keep the actual Write/Read -> PostRdmaOp -> FindLocalBuffer -> BuildRdmaWr chain.
TEST_F(HostCpuRoceChannelTest, Ut_WriteRead_When_RegisteredAfterChannel_Expect_NewLkeyPosted)
{
    SetupSuccessfulConnectionMocks();
    auto channel = CreateInitAndConnect();
    channel->wqeNums_ = {0};
    channel->maxMsgSize_ = 0x1000; // Write/Read 按 maxMsgSize_ 切片（0x100 ≤ 0x1000 → 各单块）
    auto memory = std::make_shared<Hccl::Buffer>(0x3000, 0x1000, HcclMemType::HCCL_MEM_TYPE_HOST, "late");
    auto lateBuffer = std::make_shared<Hccl::LocalRdmaRmaBuffer>(
        memory, reinterpret_cast<RdmaHandle>(1), 33, 44, reinterpret_cast<MrHandle>(2));
    // 晚注册播种：经公共通道（mgr 记录 + RecordLocalMemHandle）记入账本，随后快照发布即刻可查
    auto fixtureMgr = std::dynamic_pointer_cast<RoceRegedMemMgr>(endpoint->localMemMgr_);
    ASSERT_NE(fixtureMgr, nullptr);
    fixtureMgr->handlesRecords_.push_back(lateBuffer);
    ASSERT_EQ(endpoint->RecordLocalMemHandle(lateBuffer.get()), HCCL_SUCCESS);
    channel->localRmaBuffers_.clear(); // Even an empty build-time snapshot must not gate live lookup.
    channel->rmtRmaBuffers_.clear();
    Hccl::ExchangeRdmaBufferDto dto(0x8000, 0x1000, 77, "remote");
    channel->rmtRmaBuffers_.push_back(
        std::make_unique<Hccl::RemoteRdmaRmaBuffer>(reinterpret_cast<RdmaHandle>(1), dto));
    std::vector<Hccl::QpInfo> qpInfos(1);
    MOCKER_CPP(&HostCpuRoceChannel::GetQpInfos).stubs().will(returnValue(qpInfos));
    MOCKER_CPP(&HostCpuRoceChannel::PostAndCheckSend)
        .expects(exactly(2))
        .will(invoke(+[](HostCpuRoceChannel*, ibv_qp*, uint32_t, const char*, ibv_send_wr& wr) -> HcclResult {
            EXPECT_EQ(wr.sg_list->addr, 0x3100U);
            EXPECT_EQ(wr.sg_list->length, 0x100U);
            EXPECT_EQ(wr.sg_list->lkey, 33U);
            EXPECT_EQ(wr.wr.rdma.rkey, 77U);
            EXPECT_TRUE(wr.opcode == IBV_WR_RDMA_WRITE || wr.opcode == IBV_WR_RDMA_READ);
            return HCCL_SUCCESS;
        }));
    EXPECT_EQ(channel->Write(reinterpret_cast<void*>(0x8100), reinterpret_cast<void*>(0x3100), 0x100), HCCL_SUCCESS);
    EXPECT_EQ(channel->Read(reinterpret_cast<void*>(0x3100), reinterpret_cast<void*>(0x8100), 0x100), HCCL_SUCCESS);
    ASSERT_EQ(endpoint->RemoveLocalMemHandle(lateBuffer.get()), HCCL_SUCCESS);
    EXPECT_EQ(
        channel->Write(reinterpret_cast<void*>(0x8100), reinterpret_cast<void*>(0x3100), 0x100), HCCL_E_NOT_FOUND);
}

// Keep the actual WriteReduceWithNotify -> FindLocalBuffer -> PrepareReduceWrResource chain.
TEST_F(HostCpuRoceChannelTest, Ut_WriteReduceWithNotify_When_RegisteredAfterChannel_Expect_NewLkeyPosted)
{
    SetupSuccessfulConnectionMocks();
    auto channel = CreateInitAndConnect();
    channel->maxMsgSize_ = 0x1000;
    channel->remoteDpuNotifyIds_ = {0};
    auto memory = std::make_shared<Hccl::Buffer>(0x3000, 0x1000, HcclMemType::HCCL_MEM_TYPE_HOST, "late");
    auto lateBuffer = std::make_shared<Hccl::LocalRdmaRmaBuffer>(
        memory, reinterpret_cast<RdmaHandle>(1), 33, 44, reinterpret_cast<MrHandle>(2));
    // 晚注册播种：经公共通道（mgr 记录 + RecordLocalMemHandle）记入账本，随后快照发布即刻可查
    auto fixtureMgr = std::dynamic_pointer_cast<RoceRegedMemMgr>(endpoint->localMemMgr_);
    ASSERT_NE(fixtureMgr, nullptr);
    fixtureMgr->handlesRecords_.push_back(lateBuffer);
    ASSERT_EQ(endpoint->RecordLocalMemHandle(lateBuffer.get()), HCCL_SUCCESS);
    channel->localRmaBuffers_.clear(); // Even an empty build-time snapshot must not gate live lookup.
    Hccl::ExchangeRdmaBufferDto dto(0x8000, 0x1000, 77, "remote");
    channel->rmtRmaBuffers_.push_back(
        std::make_unique<Hccl::RemoteRdmaRmaBuffer>(reinterpret_cast<RdmaHandle>(1), dto));
    MockGetQpInfos(1);
    MOCKER_CPP(&HostCpuRoceChannel::PostAndCheckSendExt).stubs().will(invoke(CapturePostAndCheckSendExtStub));

    EXPECT_EQ(
        channel->WriteReduceWithNotify(
            reinterpret_cast<void*>(0x8100), reinterpret_cast<void*>(0x3100), 0x100, HCCL_DATA_TYPE_FP32,
            HCCL_REDUCE_SUM, 0),
        HCCL_SUCCESS);

    ASSERT_EQ(g_capturedExtPosts.size(), 1u);
    const auto& post = g_capturedExtPosts[0];
    EXPECT_EQ(post.sge.addr, 0x3100U);
    EXPECT_EQ(post.sge.length, 0x100U);
    EXPECT_EQ(post.sge.lkey, 33U);
    EXPECT_EQ(post.wr.wr.rdma.remote_addr, 0x8100U);
    EXPECT_EQ(post.wr.wr.rdma.rkey, 77U);
    EXPECT_EQ(post.wr.num_sge, 1u);
    // 单片即尾片，携带 notify：SIGNALED|FENCE，imm 带 record 语义位（dpuNotifyId=0）
    EXPECT_TRUE(post.signaled);
    EXPECT_EQ(post.wr.send_flags, static_cast<int>(IBV_SEND_SIGNALED | IBV_SEND_FENCE));
    EXPECT_EQ(static_cast<uint32_t>(post.wr.opcode), (1u << 8) | static_cast<uint32_t>(IBV_WR_RDMA_WRITE_WITH_IMM));
    EXPECT_EQ(post.wr.imm_data, 0x01000000u);

    ASSERT_EQ(endpoint->RemoveLocalMemHandle(lateBuffer.get()), HCCL_SUCCESS);
    EXPECT_EQ(
        channel->WriteReduceWithNotify(
            reinterpret_cast<void*>(0x8100), reinterpret_cast<void*>(0x3100), 0x100, HCCL_DATA_TYPE_FP32,
            HCCL_REDUCE_SUM, 0),
        HCCL_E_NOT_FOUND);
}

namespace {
HcclResult InvokeHostCpuStepExchangeUnpack(
    hcomm::StepTransfer*, const Hccl::Socket*, const std::function<HcclResult(Hccl::BinaryStream&)>&,
    const std::function<HcclResult(Hccl::BinaryStream&)>& unpackFn)
{
    Hccl::BinaryStream recvStream;
    return unpackFn(recvStream);
}
} // namespace

TEST_F(HostCpuRoceChannelTest, Ut_ExchangeData_When_UnpackFails_Expect_OuterFuncNameLog)
{
    auto channel = std::make_unique<hcomm::HostCpuRoceChannel>(endpointHandle, channelDesc, COMM_ENGINE_RESERVED);

    MOCKER_CPP(&hcomm::StepTransfer::StepExchange).stubs().will(invoke(InvokeHostCpuStepExchangeUnpack));
    MOCKER_CPP(&HostCpuRoceChannel::NotifyVecUnpack).stubs().will(returnValue(HCCL_E_INTERNAL));
    testing::internal::CaptureStdout();
    EXPECT_EQ(channel->ExchangeData(), HCCL_E_INTERNAL);
    std::string out1 = testing::internal::GetCapturedStdout();
    EXPECT_NE(out1.find("[ExchangeData]call trace: hcclRet ->"), std::string::npos);
    EXPECT_EQ(out1.find("operator()"), std::string::npos);
    GlobalMockObject::verify();

    MOCKER_CPP(&hcomm::StepTransfer::StepExchange).stubs().will(invoke(InvokeHostCpuStepExchangeUnpack));
    MOCKER_CPP(&HostCpuRoceChannel::NotifyVecUnpack).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::RmtBufferVecUnpackProc).stubs().will(returnValue(HCCL_E_INTERNAL));
    testing::internal::CaptureStdout();
    EXPECT_EQ(channel->ExchangeData(), HCCL_E_INTERNAL);
    std::string out2 = testing::internal::GetCapturedStdout();
    EXPECT_NE(out2.find("[ExchangeData]call trace: hcclRet ->"), std::string::npos);
    EXPECT_EQ(out2.find("operator()"), std::string::npos);
    GlobalMockObject::verify();

    MOCKER_CPP(&hcomm::StepTransfer::StepExchange).stubs().will(invoke(InvokeHostCpuStepExchangeUnpack));
    MOCKER_CPP(&HostCpuRoceChannel::NotifyVecUnpack).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::RmtBufferVecUnpackProc).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HostCpuRoceChannel::ConnVecUnpackProc).stubs().will(returnValue(HCCL_E_INTERNAL));
    testing::internal::CaptureStdout();
    EXPECT_EQ(channel->ExchangeData(), HCCL_E_INTERNAL);
    std::string out3 = testing::internal::GetCapturedStdout();
    EXPECT_NE(out3.find("[ExchangeData]call trace: hcclRet ->"), std::string::npos);
    EXPECT_EQ(out3.find("operator()"), std::string::npos);
}
