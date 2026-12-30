/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include "hccl/hccl_comm.h"
#include "mockcpp/mokc.h"
#include <mockcpp/mockcpp.hpp>

#include <memory>
#include <string>
#include <cstring>
#include "hccl_types.h"
#include "hccl/hccl_res.h"
#define private public
#include "dfx/cluster_monitor/cluster_monitor.h"
#include "dfx/cluster_monitor/stuck_detect_counter/stuck_detect_counter_manager.h"
#include "hccl_comm_pub.h"
#include "rank_graph_v2.h"
#include "new_rank_info.h"
#include "hcclCommTaskException.h"
#include "ccuTaskException.h"
#undef private
#include "endpoint_pair/hccl_comm_socket_c_adpt_pub.h"
#include "base_config_legacy.h"
#include "heartbeat.h"
#include "adapter_hal_pub.h"
#include "llt_hccl_stub_rank_graph.h"

using namespace hcomm;

class ClusterMonitorTest : public ::testing::Test {
public:
    void SetUp() override
    {
        testing::Test::SetUp();
        ResetStormSuppressState();
    }
    void TearDown() override
    {
        ResetStormSuppressState();
        testing::Test::TearDown();
        GlobalMockObject::verify();
    }

    static void ResetStormSuppressState()
    {
        std::unique_lock<std::mutex> lock(g_monitor.threadLock_);
        g_monitor.eventTimeWindow_.clear();
        g_monitor.stormSuppressedFlag_ = false;
        g_monitor.stormResumeTime_ = std::chrono::steady_clock::time_point{};
        g_monitor.stuckReportThreshold_ = STUCK_REPORT_THRESHOLD;
    }

    static void StopMonitorThread()
    {
        g_monitor.clusterMonitorThreadFlag_ = false;
        if (g_monitor.clusterMonitorThread_ != nullptr && g_monitor.clusterMonitorThread_->joinable()) {
            g_monitor.clusterMonitorThread_->join();
        }
    }

    static ClusterMonitor g_monitor;
};

ClusterMonitor ClusterMonitorTest::g_monitor;
std::map<uint32_t, std::vector<UIDContext>> g_uidCtxs;

TEST_F(ClusterMonitorTest, Ut_CreateMonitorLinksAsync_When_NormalInput_Expect_CreateLinks)
{
    setenv("HCCL_DFS_CONFIG", "task_exception:on", 1);
    s32 ret;
    SocketDesc socketDesc;
    std::string testTag = "monitor_test_tag";
    struct in_addr localAddr;
    struct in_addr remoteAddr;
    inet_pton(AF_INET, "127.0.0.1", &localAddr);
    socketDesc.localEndpoint.commAddr.addr = localAddr;
    socketDesc.localEndpoint.commAddr.type = CommAddrType::COMM_ADDR_TYPE_IP_V4;
    socketDesc.localEndpoint.loc.locType = EndpointLocType::ENDPOINT_LOC_TYPE_DEVICE;
    socketDesc.localEndpoint.protocol = CommProtocol::COMM_PROTOCOL_ROCE;
    inet_pton(AF_INET, "192.186.0.1", &remoteAddr);
    socketDesc.remoteEndpoint.commAddr.addr = remoteAddr;
    socketDesc.remoteEndpoint.commAddr.type = CommAddrType::COMM_ADDR_TYPE_IP_V4;
    socketDesc.remoteEndpoint.loc.locType = EndpointLocType::ENDPOINT_LOC_TYPE_DEVICE;
    socketDesc.remoteEndpoint.protocol = CommProtocol::COMM_PROTOCOL_ROCE;
    ret = memcpy_s(socketDesc.tag, HCCL_SOCKET_TAG_LEN, testTag.c_str(), testTag.length() + 1);
    EXPECT_EQ(ret, EOK);
    socketDesc.role = HCOMM_SOCKET_ROLE_CLIENT;
    socketDesc.listenPort = 8080;

    SocketDesc socketDesc1;
    testTag = "monitor_test_tag_1";
    inet_pton(AF_INET, "127.0.0.1", &localAddr);
    socketDesc1.localEndpoint.commAddr.addr = localAddr;
    socketDesc1.localEndpoint.commAddr.type = CommAddrType::COMM_ADDR_TYPE_IP_V4;
    socketDesc1.localEndpoint.loc.locType = EndpointLocType::ENDPOINT_LOC_TYPE_HOST;
    socketDesc1.localEndpoint.protocol = CommProtocol::COMM_PROTOCOL_ROCE;
    inet_pton(AF_INET, "192.186.0.2", &remoteAddr);
    socketDesc1.remoteEndpoint.commAddr.addr = remoteAddr;
    socketDesc1.remoteEndpoint.commAddr.type = CommAddrType::COMM_ADDR_TYPE_IP_V4;
    socketDesc1.remoteEndpoint.loc.locType = EndpointLocType::ENDPOINT_LOC_TYPE_DEVICE;
    socketDesc1.remoteEndpoint.protocol = CommProtocol::COMM_PROTOCOL_ROCE;
    ret = memcpy_s(socketDesc1.tag, HCCL_SOCKET_TAG_LEN, testTag.c_str(), testTag.length() + 1);
    EXPECT_EQ(ret, EOK);
    socketDesc1.role = HCOMM_SOCKET_ROLE_CLIENT;
    socketDesc1.listenPort = 8080;

    SocketDesc socketDesc2;
    testTag = "monitor_test_tag_2";
    inet_pton(AF_INET, "127.0.0.1", &localAddr);
    socketDesc2.localEndpoint.commAddr.addr = localAddr;
    socketDesc2.localEndpoint.commAddr.type = CommAddrType::COMM_ADDR_TYPE_IP_V4;
    socketDesc2.localEndpoint.loc.locType = EndpointLocType::ENDPOINT_LOC_TYPE_HOST;
    socketDesc2.localEndpoint.protocol = CommProtocol::COMM_PROTOCOL_ROCE;
    inet_pton(AF_INET, "192.186.0.3", &remoteAddr);
    socketDesc2.remoteEndpoint.commAddr.addr = remoteAddr;
    socketDesc2.remoteEndpoint.commAddr.type = CommAddrType::COMM_ADDR_TYPE_IP_V4;
    socketDesc2.remoteEndpoint.loc.locType = EndpointLocType::ENDPOINT_LOC_TYPE_HOST;
    socketDesc2.remoteEndpoint.protocol = CommProtocol::COMM_PROTOCOL_ROCE;
    ret = memcpy_s(socketDesc2.tag, HCCL_SOCKET_TAG_LEN, testTag.c_str(), testTag.length() + 1);
    EXPECT_EQ(ret, EOK);
    socketDesc2.role = HCOMM_SOCKET_ROLE_CLIENT;
    socketDesc2.listenPort = 8080;

    ClusterMonitorSocketCtx context;
    context.socketDesc = socketDesc;
    context.socketHandler = nullptr;

    ClusterMonitorSocketCtx context1;
    context1.socketDesc = socketDesc1;
    context1.socketHandler = nullptr;

    ClusterMonitorSocketCtx context2;
    context2.socketDesc = socketDesc2;
    context2.socketHandler = nullptr;

    ClusterUIDType uid;
    ret = memcpy_s(uid.id, sizeof(uid.id), "test_uid", sizeof("test_uid") + 1);
    EXPECT_EQ(ret, EOK);

    ClusterUIDType uid1;
    ret = memcpy_s(uid1.id, sizeof(uid1.id), "test_uid1", sizeof("test_uid1") + 1);
    EXPECT_EQ(ret, EOK);

    ClusterUIDType uid2;
    ret = memcpy_s(uid2.id, sizeof(uid2.id), "test_uid2", sizeof("test_uid2") + 1);
    EXPECT_EQ(ret, EOK);

    g_monitor.commIdMap_["comm1"].insert(std::make_pair(uid, false));
    g_monitor.commIdMap_["comm1"].insert(std::make_pair(uid1, false));
    g_monitor.commIdMap_["comm1"].insert(std::make_pair(uid2, false));

    std::unique_lock<std::mutex> linksLock(g_monitor.clusertMonitorLinkMtx_);
    g_monitor.clusterLinkContext_["comm1"].push(std::make_pair(uid, context));
    g_monitor.clusterLinkContext_["comm1"].push(std::make_pair(uid1, context1));
    g_monitor.clusterLinkContext_["comm2"].push(std::make_pair(uid2, context2));
    linksLock.unlock();

    MOCKER_CPP(&Hccl::EnvSocketConfig::GetLinkTimeOut).stubs().with(mockcpp::any()).will(returnValue((s32)(5)));
    g_monitor.CreateHBLinksAsync();

    u32 uncompletedCount = 3;
    auto linkThreadIt = g_monitor.monitorLinkStatusMap_.begin();
    const auto CREATE_LINK_TIMEOUT = std::chrono::seconds(10);
    auto startTime = std::chrono::steady_clock::now();
    while ((std::chrono::steady_clock::now() - startTime) <= CREATE_LINK_TIMEOUT) {
        HCCL_ERROR("Waiting for monitor links to complete, uncompletedCount = %u", uncompletedCount);
        if (linkThreadIt == g_monitor.monitorLinkStatusMap_.end()) {
            linkThreadIt = g_monitor.monitorLinkStatusMap_.begin();
        }
        if (linkThreadIt->second == ClusterMonitor::MonitorLinkStatus::MONITOR_LINK_COMPLETED) {
            uncompletedCount--;
        }
        if (uncompletedCount == 0) {
            break;
        } else {
            linkThreadIt++;
        }
    }

    g_monitor.linkThreadRunning_ = false;
    // 在心跳进程结束之前join所有的建链线程
    for (auto& pair : g_monitor.linkThreadMap_) {
        if (pair.second != nullptr && pair.second->joinable()) {
            pair.second->join();
            HCCL_INFO(
                "[HeartbeatStatusMonitor] thread has joined. Remote uid is [%s]", g_monitor.GetUID(pair.first).c_str());
        }
    }

    EXPECT_EQ(uncompletedCount, 0);
}

TEST_F(ClusterMonitorTest, Ut_SendMonitorFrame_When_NormalInput_Expect_SendFrame)
{
    for (auto iter = g_monitor.uid2SocketRefMap_.begin(); iter != g_monitor.uid2SocketRefMap_.end(); iter++) {
        ClusterUIDType rem = iter->first;
        g_monitor.uid2SocketRefMap_[rem].lostNum++;
        g_monitor.SendFrame(
            rem, g_monitor.myRankUID_, g_monitor.myRankUID_, ClusterMonitorStatus::CLUSTER_MONITOR_STUCK);
        EXPECT_EQ(g_monitor.uid2SocketRefMap_[rem].sendBuffer.size(), 0);
    }
}

TEST_F(ClusterMonitorTest, Ut_SendMonitorFrame_When_SendFrameFromBufferFail_Expect_ReturnError)
{
    for (auto iter = g_monitor.uid2SocketRefMap_.begin(); iter != g_monitor.uid2SocketRefMap_.end(); iter++) {
        ClusterUIDType rem = iter->first;
        ClusterMonitorFrame bufferedFrame(
            rem, g_monitor.myRankUID_, g_monitor.myRankUID_, g_monitor.myRankUID_,
            ClusterMonitorStatus::CLUSTER_MONITOR_STUCK);
        g_monitor.uid2SocketRefMap_[rem].sendBuffer.push(bufferedFrame);
        g_monitor.uid2SocketRefMap_[rem].restSize = sizeof(ClusterMonitorFrame);

        MOCKER(SocketSendNb).stubs().will(returnValue(HCCL_E_INTERNAL));

        HcclResult ret = g_monitor.SendFrame(
            rem, g_monitor.myRankUID_, g_monitor.myRankUID_, ClusterMonitorStatus::CLUSTER_MONITOR_STUCK);
        EXPECT_NE(ret, HCCL_SUCCESS);

        GlobalMockObject::verify();
        std::queue<ClusterMonitorFrame> emptyQueue;
        g_monitor.uid2SocketRefMap_[rem].sendBuffer.swap(emptyQueue);
        g_monitor.uid2SocketRefMap_[rem].restSize = 0;
    }
}

TEST_F(ClusterMonitorTest, Ut_RecvMonitorFrame_When_NormalInput_Expect_RecvFrame)
{
    MOCKER_CPP(&ClusterMonitor::ParseFrame).stubs().will(returnValue(HCCL_SUCCESS));

    uint64_t compSize = 0;
    MOCKER(SocketRecvNb)
        .stubs()
        .with(mockcpp::any(), mockcpp::any(), mockcpp::any(), outBoundP(&compSize, sizeof(uint64_t*)))
        .will(invoke(SocketRecvNb))       // 第1次走真实函数
        .then(returnValue(HCCL_E_AGAIN)); // 第2次返回特定值

    for (auto iter = g_monitor.uid2SocketRefMap_.begin(); iter != g_monitor.uid2SocketRefMap_.end(); iter++) {
        ClusterUIDType rem = iter->first;
        HcclResult ret = g_monitor.RecvFrame(rem);
        EXPECT_EQ(ret, HCCL_SUCCESS);
    }
}

TEST_F(ClusterMonitorTest, Ut_GetCqeErrInfoFromTaskException_When_NormalInput_Expect_SetCqeErrStatus)
{
    std::string netInstId = "localInstance";
    u32 localId = 0;
    ClusterUIDCxt localUidCxt(netInstId, localId);
    ClusterUIDType localUid = g_monitor.FormatUID(localUidCxt);
    g_monitor.myRankUID_ = localUid;
    g_monitor.myRankNetInstId_ = netInstId;
    g_monitor.myRankLocalId_ = localId;
    g_monitor.initialized_ = true;

    u32 remoteLocalId = 1;
    uint16_t status = 1;
    std::string localEid = "localEid";
    std::string remoteEid = "remoteEid";
    std::string remoteInsId = "remoteInsId";

    g_monitor.GetCqeErrInfoFromTaskException(remoteLocalId, status, localEid, remoteEid, remoteInsId);

    // 验证 SetStatus 将 localUid 的状态设为 CQE_ERR
    ClusterUIDCxt remoteUidCxt(remoteInsId, remoteLocalId);
    ClusterUIDType remoteUid = g_monitor.FormatUID(remoteUidCxt);
    EXPECT_EQ(g_monitor.uid2FrameStatusMap_[localUid].status, ClusterMonitorStatus::CLUSTER_MONITOR_CQE_ERR);
    EXPECT_EQ(g_monitor.uid2FrameStatusMap_[localUid].informer, remoteUid);
    EXPECT_EQ(g_monitor.uid2FrameStatusMap_[localUid].needBroadcast, true);
}

TEST_F(ClusterMonitorTest, Ut_ProcessExceptionEvent_When_NormalQueue_Expect_SendFrames)
{
    std::string netInstId = "localInstance";
    u32 localId = 0;
    ClusterUIDCxt localUidCxt(netInstId, localId);
    ClusterUIDType localUid = g_monitor.FormatUID(localUidCxt);
    g_monitor.myRankUID_ = localUid;

    std::string crimerInstId = "remoteInstance";
    ClusterUIDCxt crimerCxt(crimerInstId, 1);
    ClusterUIDType crimerUid = g_monitor.FormatUID(crimerCxt);

    ClusterUIDType informerUid = localUid;

    ClusterMonitor::FrameStatus frameStatus;
    frameStatus.status = ClusterMonitorStatus::CLUSTER_MONITOR_LOST;
    frameStatus.informer = informerUid;
    frameStatus.needBroadcast = false;
    g_monitor.uid2FrameStatusMap_.insert(crimerUid, frameStatus);

    g_monitor.errRankQueue_.push(crimerUid);

    std::string otherInstId = "otherInstance";
    ClusterUIDCxt otherCxt(otherInstId, 2);
    ClusterUIDType otherUid = g_monitor.FormatUID(otherCxt);

    ClusterMonitorSocketCtx socketCtx;
    socketCtx.socketHandler = nullptr;
    g_monitor.uid2SocketRefMap_.insert(otherUid, socketCtx);

    ClusterMonitor::FrameStatus otherStatus;
    otherStatus.status = ClusterMonitorStatus::CLUSTER_MONITOR_OK;
    g_monitor.uid2FrameStatusMap_.insert(otherUid, otherStatus);

    MOCKER(SocketSendNb).stubs().will(returnValue(HCCL_SUCCESS));

    g_monitor.ProcessExceptionEvent();

    EXPECT_TRUE(g_monitor.errRankQueue_.empty());

    GlobalMockObject::verify();
}

TEST_F(ClusterMonitorTest, Ut_ProcessExceptionEvent_When_EmptyQueue_Expect_Return)
{
    while (!g_monitor.errRankQueue_.empty()) {
        g_monitor.errRankQueue_.pop();
    }

    g_monitor.ProcessExceptionEvent();

    EXPECT_TRUE(g_monitor.errRankQueue_.empty());
}

TEST_F(ClusterMonitorTest, Ut_AllowEventForward_When_BelowWindowThreshold_Expect_AllowForward)
{
    EXPECT_TRUE(g_monitor.AllowEventForward());
    EXPECT_EQ(g_monitor.eventTimeWindow_.size(), 1);
}

TEST_F(ClusterMonitorTest, Ut_AllowEventForward_When_ExceedWindowThreshold_Expect_SuppressForward)
{
    for (u32 i = 0; i < hcomm::EVENT_STORM_THRESHOLD; i++) {
        EXPECT_TRUE(g_monitor.AllowEventForward());
    }
    EXPECT_EQ(g_monitor.eventTimeWindow_.size(), hcomm::EVENT_STORM_THRESHOLD);

    auto before = std::chrono::steady_clock::now();
    EXPECT_FALSE(g_monitor.AllowEventForward());
    EXPECT_TRUE(g_monitor.stormSuppressedFlag_);
    EXPECT_EQ(g_monitor.eventTimeWindow_.size(), hcomm::EVENT_STORM_THRESHOLD);
    EXPECT_TRUE(g_monitor.stormResumeTime_ > before);
    EXPECT_TRUE(
        g_monitor.stormResumeTime_
        <= std::chrono::steady_clock::now() + std::chrono::milliseconds(hcomm::EVENT_STORM_COOLDOWN));
}

TEST_F(ClusterMonitorTest, Ut_AllowEventForward_When_Suppressed_Expect_NotForward)
{
    g_monitor.stormSuppressedFlag_ = true;
    g_monitor.stormResumeTime_
        = std::chrono::steady_clock::now() + std::chrono::milliseconds(hcomm::EVENT_STORM_COOLDOWN);

    EXPECT_FALSE(g_monitor.AllowEventForward());
    EXPECT_TRUE(g_monitor.stormSuppressedFlag_);
    EXPECT_EQ(g_monitor.eventTimeWindow_.size(), 0);
}

TEST_F(ClusterMonitorTest, Ut_AllowEventForward_When_SuppressedExpired_Expect_ResumeForward)
{
    g_monitor.stormSuppressedFlag_ = true;
    g_monitor.stormResumeTime_ = std::chrono::steady_clock::now() - std::chrono::seconds(1);

    EXPECT_TRUE(g_monitor.AllowEventForward());
    EXPECT_FALSE(g_monitor.stormSuppressedFlag_);
    EXPECT_EQ(g_monitor.eventTimeWindow_.size(), 1);
}

TEST_F(ClusterMonitorTest, Ut_AllowEventForward_When_WindowEventsExpired_Expect_AllowForward)
{
    auto expiredTime = std::chrono::steady_clock::now() - std::chrono::milliseconds(hcomm::EVENT_STORM_WINDOW + 1000);
    for (u32 i = 0; i < hcomm::EVENT_STORM_THRESHOLD; i++) {
        g_monitor.eventTimeWindow_.push_back(expiredTime);
    }

    EXPECT_TRUE(g_monitor.AllowEventForward());
    EXPECT_EQ(g_monitor.eventTimeWindow_.size(), 1);
}

TEST_F(ClusterMonitorTest, Ut_AllowEventForward_When_PartialEventsExpired_Expect_SlidingCount_AllowForward)
{
    auto now = std::chrono::steady_clock::now();
    auto expiredTime = now - std::chrono::milliseconds(hcomm::EVENT_STORM_WINDOW + 1000);
    for (u32 i = 0; i < 25; i++) {
        g_monitor.eventTimeWindow_.push_back(expiredTime);
    }
    for (u32 i = 0; i < 25; i++) {
        g_monitor.eventTimeWindow_.push_back(now);
    }

    // 25条过期被清理、25条有效保留，未达阈值，允许转发且计数为26
    EXPECT_TRUE(g_monitor.AllowEventForward());
    EXPECT_EQ(g_monitor.eventTimeWindow_.size(), 26);
}

TEST_F(ClusterMonitorTest, Ut_SetStatus_When_NotSuppressed_Expect_EventQueuedForForward)
{
    while (!g_monitor.errRankQueue_.empty()) {
        g_monitor.errRankQueue_.pop();
    }
    while (!g_monitor.errStatusQueue_.empty()) {
        g_monitor.errStatusQueue_.pop();
    }

    std::string crimerStr = "crimerStormNormal";
    ClusterUIDCxt crimerCxt(crimerStr, 1);
    ClusterUIDType crimerUid = g_monitor.FormatUID(crimerCxt);
    std::string informerStr = "informerStormNormal";
    ClusterUIDCxt informerCxt(informerStr, 2);
    ClusterUIDType informerUid = g_monitor.FormatUID(informerCxt);

    g_monitor.SetStatus(crimerUid, informerUid, ClusterMonitorStatus::CLUSTER_MONITOR_LOST, true);

    EXPECT_EQ(g_monitor.errRankQueue_.size(), 1);   // 允许转发：进入转发队列
    EXPECT_EQ(g_monitor.errStatusQueue_.size(), 1); // 事件记录不受影响
    EXPECT_EQ(g_monitor.uid2FrameStatusMap_[crimerUid].status, ClusterMonitorStatus::CLUSTER_MONITOR_LOST);
}

TEST_F(ClusterMonitorTest, Ut_SetStatus_When_Suppressed_Expect_RecordNotForward)
{
    while (!g_monitor.errRankQueue_.empty()) {
        g_monitor.errRankQueue_.pop();
    }
    while (!g_monitor.errStatusQueue_.empty()) {
        g_monitor.errStatusQueue_.pop();
    }

    g_monitor.stormSuppressedFlag_ = true;
    g_monitor.stormResumeTime_
        = std::chrono::steady_clock::now() + std::chrono::milliseconds(hcomm::EVENT_STORM_COOLDOWN);

    std::string crimerStr = "crimerStormSuppressed";
    ClusterUIDCxt crimerCxt(crimerStr, 1);
    ClusterUIDType crimerUid = g_monitor.FormatUID(crimerCxt);
    std::string informerStr = "informerStormSuppressed";
    ClusterUIDCxt informerCxt(informerStr, 2);
    ClusterUIDType informerUid = g_monitor.FormatUID(informerCxt);

    g_monitor.SetStatus(crimerUid, informerUid, ClusterMonitorStatus::CLUSTER_MONITOR_LOST, true);

    EXPECT_TRUE(g_monitor.errRankQueue_.empty()); // 抑制：不入转发队列
    EXPECT_EQ(g_monitor.errStatusQueue_.size(), 1);
    EXPECT_EQ(g_monitor.uid2FrameStatusMap_[crimerUid].status, ClusterMonitorStatus::CLUSTER_MONITOR_LOST);
}

TEST_F(ClusterMonitorTest, Ut_MakeErrMsg_When_LostStatus_Expect_GenerateCorrectMsg)
{
    std::queue<ClusterMonitorFrame> keyEvents;

    std::string crimerStr = "crimerInstance";
    ClusterUIDCxt crimerCxt(crimerStr, 1);
    ClusterUIDType crimerUid = g_monitor.FormatUID(crimerCxt);

    std::string informerStr = "informerInstance";
    ClusterUIDCxt informerCxt(informerStr, 2);
    ClusterUIDType informerUid = g_monitor.FormatUID(informerCxt);

    HcclUs relativeTime = std::chrono::steady_clock::now();
    std::chrono::system_clock::time_point systemTime = std::chrono::system_clock::now();

    ClusterMonitorFrame frame(
        crimerUid, informerUid, ClusterMonitorStatus::CLUSTER_MONITOR_LOST, relativeTime, systemTime);
    keyEvents.push(frame);

    std::vector<std::string> errStatusVec;
    g_monitor.MakeErrMsg(keyEvents, errStatusVec);

    EXPECT_EQ(errStatusVec.size(), 1);
    EXPECT_TRUE(errStatusVec[0].find("Heartbeat Lost Occurred") != std::string::npos);
}

TEST_F(ClusterMonitorTest, Ut_MakeErrMsg_When_CqeErrStatus_Expect_GenerateCorrectMsg)
{
    std::queue<ClusterMonitorFrame> keyEvents;

    std::string crimerStr2 = "crimerInstance";
    ClusterUIDCxt crimerCxt(crimerStr2, 1);
    ClusterUIDType crimerUid = g_monitor.FormatUID(crimerCxt);

    std::string informerStr2 = "informerInstance";
    ClusterUIDCxt informerCxt(informerStr2, 2);
    ClusterUIDType informerUid = g_monitor.FormatUID(informerCxt);

    HcclUs relativeTime = std::chrono::steady_clock::now();
    std::chrono::system_clock::time_point systemTime = std::chrono::system_clock::now();

    ClusterMonitorFrame frame(
        crimerUid, informerUid, ClusterMonitorStatus::CLUSTER_MONITOR_CQE_ERR, relativeTime, systemTime);
    keyEvents.push(frame);

    std::vector<std::string> errStatusVec;
    g_monitor.MakeErrMsg(keyEvents, errStatusVec);

    EXPECT_EQ(errStatusVec.size(), 1);
    EXPECT_TRUE(errStatusVec[0].find("Error cqe Occurred") != std::string::npos);
}

TEST_F(ClusterMonitorTest, Ut_MakeErrMsg_When_EmptyQueue_Expect_EmptyVec)
{
    std::queue<ClusterMonitorFrame> keyEvents;
    std::vector<std::string> errStatusVec;

    g_monitor.MakeErrMsg(keyEvents, errStatusVec);

    EXPECT_EQ(errStatusVec.size(), 0);
}

TEST_F(ClusterMonitorTest, Ut_PrintEvents_When_NormalMap_Expect_ReturnVec)
{
    std::map<ClusterMonitorStatus, std::queue<ClusterMonitorFrame>> keyEvents;

    std::string crimerStr3 = "crimerInstance";
    ClusterUIDCxt crimerCxt(crimerStr3, 1);
    ClusterUIDType crimerUid = g_monitor.FormatUID(crimerCxt);

    std::string informerStr3 = "informerInstance";
    ClusterUIDCxt informerCxt(informerStr3, 2);
    ClusterUIDType informerUid = g_monitor.FormatUID(informerCxt);

    HcclUs relativeTime = std::chrono::steady_clock::now();
    std::chrono::system_clock::time_point systemTime = std::chrono::system_clock::now();

    ClusterMonitorFrame cqeFrame(
        crimerUid, informerUid, ClusterMonitorStatus::CLUSTER_MONITOR_CQE_ERR, relativeTime, systemTime);
    keyEvents[ClusterMonitorStatus::CLUSTER_MONITOR_CQE_ERR].push(cqeFrame);

    ClusterMonitorFrame lostFrame(
        crimerUid, informerUid, ClusterMonitorStatus::CLUSTER_MONITOR_LOST, relativeTime, systemTime);
    keyEvents[ClusterMonitorStatus::CLUSTER_MONITOR_LOST].push(lostFrame);

    auto result = g_monitor.PrintEvents(keyEvents);

    EXPECT_GE(result.size(), 1);
}

TEST_F(ClusterMonitorTest, Ut_PrintEvents_When_EmptyMap_Expect_EmptyVec)
{
    std::map<ClusterMonitorStatus, std::queue<ClusterMonitorFrame>> keyEvents;

    auto result = g_monitor.PrintEvents(keyEvents);

    EXPECT_EQ(result.size(), 0);
}

TEST_F(ClusterMonitorTest, Ut_IsKeyEvent_When_EventAgeWithinWindow_Expect_Key)
{
    MOCKER_CPP(&Hccl::EnvRtsConfig::GetExecTimeOut).stubs().with(mockcpp::any()).will(returnValue((u32)(1000)));
    std::string crimerStr = "crimerIsKey";
    ClusterUIDCxt crimerCxt(crimerStr, 1);
    ClusterUIDType crimerUid = g_monitor.FormatUID(crimerCxt);
    std::string informerStr = "informerIsKey";
    ClusterUIDCxt informerCxt(informerStr, 2);
    ClusterUIDType informerUid = g_monitor.FormatUID(informerCxt);
    HcclUs curTime = std::chrono::steady_clock::now();

    for (s64 ageSec : {800, 1000, 1200}) {
        ClusterMonitorFrame frame(
            crimerUid, informerUid, ClusterMonitorStatus::CLUSTER_MONITOR_LOST, curTime - std::chrono::seconds(ageSec),
            std::chrono::system_clock::now());
        EXPECT_TRUE(g_monitor.IsKeyEvent(frame, curTime));
    }
}

TEST_F(ClusterMonitorTest, Ut_IsKeyEvent_When_EventAgeAtWindowBoundary_Expect_NotKey)
{
    MOCKER_CPP(&Hccl::EnvRtsConfig::GetExecTimeOut).stubs().with(mockcpp::any()).will(returnValue((u32)(1000)));
    std::string crimerStr = "crimerBoundary";
    ClusterUIDCxt crimerCxt(crimerStr, 1);
    ClusterUIDType crimerUid = g_monitor.FormatUID(crimerCxt);
    std::string informerStr = "informerBoundary";
    ClusterUIDCxt informerCxt(informerStr, 2);
    ClusterUIDType informerUid = g_monitor.FormatUID(informerCxt);
    HcclUs curTime = std::chrono::steady_clock::now();

    for (s64 ageSec : {700, 1300}) {
        ClusterMonitorFrame frame(
            crimerUid, informerUid, ClusterMonitorStatus::CLUSTER_MONITOR_CQE_ERR,
            curTime - std::chrono::seconds(ageSec), std::chrono::system_clock::now());
        EXPECT_FALSE(g_monitor.IsKeyEvent(frame, curTime));
    }
}

TEST_F(ClusterMonitorTest, Ut_IsKeyEvent_When_EventAgeOutOfWindow_Expect_NotKey)
{
    MOCKER_CPP(&Hccl::EnvRtsConfig::GetExecTimeOut).stubs().with(mockcpp::any()).will(returnValue((u32)(1000)));
    std::string crimerStr = "crimerOutOfWindow";
    ClusterUIDCxt crimerCxt(crimerStr, 1);
    ClusterUIDType crimerUid = g_monitor.FormatUID(crimerCxt);
    std::string informerStr = "informerOutOfWindow";
    ClusterUIDCxt informerCxt(informerStr, 2);
    ClusterUIDType informerUid = g_monitor.FormatUID(informerCxt);
    HcclUs curTime = std::chrono::steady_clock::now();

    g_monitor.lostThreshold_ = hccl::HCCL_LOST_THRESHOLD;
    for (s64 ageSec : {0, 669, 1331, 5000}) {
        ClusterMonitorFrame frame(
            crimerUid, informerUid, ClusterMonitorStatus::CLUSTER_MONITOR_LOST, curTime - std::chrono::seconds(ageSec),
            std::chrono::system_clock::now());
        EXPECT_FALSE(g_monitor.IsKeyEvent(frame, curTime));
    }
}

TEST_F(ClusterMonitorTest, Ut_IsKeyEvent_When_EventDetectionTimeCompensated_Expect_ShiftedWindow)
{
    MOCKER_CPP(&Hccl::EnvRtsConfig::GetExecTimeOut).stubs().with(mockcpp::any()).will(returnValue((u32)(1000)));
    std::string crimerStr = "crimerLostCompensate";
    ClusterUIDCxt crimerCxt(crimerStr, 1);
    ClusterUIDType crimerUid = g_monitor.FormatUID(crimerCxt);
    std::string informerStr = "informerLostCompensate";
    ClusterUIDCxt informerCxt(informerStr, 2);
    ClusterUIDType informerUid = g_monitor.FormatUID(informerCxt);
    HcclUs curTime = std::chrono::steady_clock::now();

    g_monitor.lostThreshold_ = hccl::HCCL_LOST_THRESHOLD;
    ClusterMonitorFrame lostFrame(
        crimerUid, informerUid, ClusterMonitorStatus::CLUSTER_MONITOR_LOST, curTime - std::chrono::seconds(680),
        std::chrono::system_clock::now());
    ClusterMonitorFrame cqeFrame(
        crimerUid, informerUid, ClusterMonitorStatus::CLUSTER_MONITOR_CQE_ERR, curTime - std::chrono::seconds(680),
        std::chrono::system_clock::now());
    EXPECT_TRUE(g_monitor.IsKeyEvent(lostFrame, curTime));
    EXPECT_FALSE(g_monitor.IsKeyEvent(cqeFrame, curTime));

    for (s64 ageSec : {670, 1270}) {
        ClusterMonitorFrame frame(
            crimerUid, informerUid, ClusterMonitorStatus::CLUSTER_MONITOR_LOST, curTime - std::chrono::seconds(ageSec),
            std::chrono::system_clock::now());
        EXPECT_FALSE(g_monitor.IsKeyEvent(frame, curTime));
    }
}

TEST_F(ClusterMonitorTest, Ut_GetErrStatusVecFromCluserMonitor_When_Normal_Expect_ReturnVec)
{
    while (!g_monitor.errStatusQueue_.empty()) {
        g_monitor.errStatusQueue_.pop();
    }

    std::string crimerStr4 = "crimerInstance";
    ClusterUIDCxt crimerCxt(crimerStr4, 1);
    ClusterUIDType crimerUid = g_monitor.FormatUID(crimerCxt);

    std::string informerStr4 = "informerInstance";
    ClusterUIDCxt informerCxt(informerStr4, 2);
    ClusterUIDType informerUid = g_monitor.FormatUID(informerCxt);

    MOCKER_CPP(&Hccl::EnvRtsConfig::GetExecTimeOut).stubs().with(mockcpp::any()).will(returnValue((u32)(1000)));
    HcclUs relativeTime = std::chrono::steady_clock::now() - std::chrono::seconds(1000);
    std::chrono::system_clock::time_point systemTime = std::chrono::system_clock::now();

    ClusterMonitorFrame frame(
        crimerUid, informerUid, ClusterMonitorStatus::CLUSTER_MONITOR_CQE_ERR, relativeTime, systemTime);
    g_monitor.errStatusQueue_.push(frame);

    auto result = g_monitor.GetErrStatusVecFromCluserMonitor();

    EXPECT_EQ(g_monitor.errStatusQueue_.size(), 0);
    EXPECT_EQ(result.size(), 1);
    EXPECT_TRUE(result[0].find("Error cqe Occurred") != std::string::npos);
}

TEST_F(ClusterMonitorTest, Ut_GetErrStatusVecFromCluserMonitor_When_EmptyQueue_Expect_EmptyVec)
{
    while (!g_monitor.errStatusQueue_.empty()) {
        g_monitor.errStatusQueue_.pop();
    }

    auto result = g_monitor.GetErrStatusVecFromCluserMonitor();

    EXPECT_EQ(result.size(), 0);
}

TEST_F(ClusterMonitorTest, Ut_GetErrStatusVecFromCluserMonitor_When_NonKeyEvent_Expect_Filtered)
{
    while (!g_monitor.errStatusQueue_.empty()) {
        g_monitor.errStatusQueue_.pop();
    }
    MOCKER_CPP(&Hccl::EnvRtsConfig::GetExecTimeOut).stubs().with(mockcpp::any()).will(returnValue((u32)(1000)));

    std::string crimerStr = "crimerStale";
    ClusterUIDCxt crimerCxt(crimerStr, 1);
    ClusterUIDType crimerUid = g_monitor.FormatUID(crimerCxt);
    std::string informerStr = "informerStale";
    ClusterUIDCxt informerCxt(informerStr, 2);
    ClusterUIDType informerUid = g_monitor.FormatUID(informerCxt);

    HcclUs relativeTime = std::chrono::steady_clock::now() - std::chrono::seconds(5000);
    ClusterMonitorFrame frame(
        crimerUid, informerUid, ClusterMonitorStatus::CLUSTER_MONITOR_LOST, relativeTime,
        std::chrono::system_clock::now());
    g_monitor.errStatusQueue_.push(frame);

    auto result = g_monitor.GetErrStatusVecFromCluserMonitor();

    EXPECT_EQ(result.size(), 0);
    EXPECT_EQ(g_monitor.errStatusQueue_.size(), 0);
}

TEST_F(ClusterMonitorTest, Ut_GetErrStatusVecFromCluserMonitor_When_MixedEvents_Expect_OnlyKeyReturned)
{
    while (!g_monitor.errStatusQueue_.empty()) {
        g_monitor.errStatusQueue_.pop();
    }
    MOCKER_CPP(&Hccl::EnvRtsConfig::GetExecTimeOut).stubs().with(mockcpp::any()).will(returnValue((u32)(1000)));

    std::string crimerStr = "crimerMixed";
    ClusterUIDCxt crimerCxt(crimerStr, 1);
    ClusterUIDType crimerUid = g_monitor.FormatUID(crimerCxt);
    std::string informerStr = "informerMixed";
    ClusterUIDCxt informerCxt(informerStr, 2);
    ClusterUIDType informerUid = g_monitor.FormatUID(informerCxt);

    auto now = std::chrono::steady_clock::now();
    ClusterMonitorFrame keyFrame(
        crimerUid, informerUid, ClusterMonitorStatus::CLUSTER_MONITOR_CQE_ERR, now - std::chrono::seconds(1000),
        std::chrono::system_clock::now());
    ClusterMonitorFrame staleFrame(
        crimerUid, informerUid, ClusterMonitorStatus::CLUSTER_MONITOR_LOST, now - std::chrono::seconds(5000),
        std::chrono::system_clock::now());
    g_monitor.errStatusQueue_.push(keyFrame);
    g_monitor.errStatusQueue_.push(staleFrame);

    auto result = g_monitor.GetErrStatusVecFromCluserMonitor();

    EXPECT_EQ(result.size(), 1);
    EXPECT_EQ(g_monitor.errStatusQueue_.size(), 0);
}

TEST_F(ClusterMonitorTest, Ut_MonitorThread_When_Normal_Expect_ProcessEvents)
{
    MOCKER_CPP(&ClusterMonitor::SendFrame).stubs().will(returnValue(HCCL_SUCCESS));

    MOCKER_CPP(&ClusterMonitor::RecvFrame).stubs().will(returnValue(HCCL_SUCCESS));

    MOCKER_CPP(&ClusterMonitor::PrintEvents).stubs().will(returnValue(std::vector<std::string>{"Error Message"}));

    HCCL_ERROR("g_monitor.uid2SocketRefMap_.Size = %d", g_monitor.uid2SocketRefMap_.Size());
    g_monitor.clusterMonitorThreadFlag_ = true;
    g_monitor.RunMonitorThread();
    EXPECT_TRUE(g_monitor.clusterMonitorThread_ != nullptr);
    SalSleep(1); // 等待线程处理完队列中的事件
    g_monitor.clusterMonitorThreadFlag_ = false;

    if (g_monitor.clusterMonitorThread_) {
        if (g_monitor.clusterMonitorThread_->joinable()) {
            g_monitor.clusterMonitorThread_->join();
        }
    }
}

TEST_F(ClusterMonitorTest, Ut_RegisterToClusterMonitor_When_Normal_Expect_Success)
{
    Hccl::RankGraph stub(0);
    void* stubPtr = &stub;
    MOCKER_CPP(&Hccl::HcclCommunicator::GetRankGraphV2).stubs().with(outBound(stubPtr)).will(returnValue(HCCL_SUCCESS));

    MOCKER_CPP(&ClusterMonitor::GetRemEndpointDescs).stubs().will(returnValue(HCCL_SUCCESS));

    MOCKER(hrtGetDeviceType).stubs().with(outBound(DevType::DEV_TYPE_950)).will(returnValue(HCCL_SUCCESS));

    bool isDeviceSide{false};
    MOCKER(GetRunSideIsDevice).stubs().with(outBound(isDeviceSide)).will(returnValue(HCCL_SUCCESS));
    setenv("HCCL_INDEPENDENT_OP", "1", 1);
    setenv("HCCL_RDMA_RETRY_CNT", "7", 1);
    setenv("HCCL_RDMA_TIMEOUT", "20", 1);
    setenv("HCCL_RDMA_TC", "120", 1);
    setenv("HCCL_RDMA_SL", "2", 1);
    setenv("HCCL_DFS_CONFIG", "clusterHeartBeatEnable:on", 1);
    hccl::RankGraphStub rankGraphStub;
    std::shared_ptr<Hccl::RankGraph> rankGraphV2 = rankGraphStub.Create2PGraph();
    void* commV2 = (void*)0x2000;
    uint32_t rank = 1;
    HcclMem cclBuffer;
    cclBuffer.size = 1;
    cclBuffer.type = HcclMemType::HCCL_MEM_TYPE_HOST;
    cclBuffer.addr = (void*)0x1000;
    char commName[128] = {};
    std::shared_ptr<hccl::hcclComm> hcclCommPtr = std::make_shared<hccl::hcclComm>(1, 1, commName);
    HcclCommConfig config{};
    HcclCommConfigInit(&config);
    config.hcclDeterministic = 0;
    config.hcclOpExpansionMode = 1;           // 非CCU模式，避免拉起CCU平台层
    config.hcclRdmaTrafficClass = 0xFFFFFFFF; // 不配置RDMA Traffic Class
    config.hcclRdmaServiceLevel = 0xFFFFFFFF; // 不配置RDMA Service Level
    config.hcclQos = 0xFFFFFFFF;
    unsetenv("HCCL_DFS_CONFIG");
    HcclResult ret = hcclCommPtr->InitCollComm(commV2, rankGraphV2.get(), rank, cclBuffer, commName, &config);
    ASSERT_EQ(ret, HCCL_SUCCESS);
    hccl::CollComm* collComm = hcclCommPtr->GetCollComm();
    ASSERT_NE(collComm, nullptr);
    HcclComm comm = static_cast<HcclComm>(hcclCommPtr.get());

    ret = g_monitor.RegisterToClusterMonitor(comm);
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

TEST_F(ClusterMonitorTest, Ut_UnRegisterToClusterMonitor_When_Normal_Expect_Success)
{
    MOCKER(SocketDestroy).stubs().will(returnValue(HCCL_SUCCESS));

    g_monitor.initialized_ = true; // 设置已初始化标志，允许调用UnRegisterToClusterMonitor
    hccl::RankGraphStub rankGraphStub;
    std::shared_ptr<Hccl::RankGraph> rankGraphV2 = rankGraphStub.Create2PGraph();
    void* commV2 = (void*)0x2000;
    uint32_t rank = 1;
    HcclMem cclBuffer;
    cclBuffer.size = 1;
    cclBuffer.type = HcclMemType::HCCL_MEM_TYPE_HOST;
    cclBuffer.addr = (void*)0x1000;
    char commName[128] = {"comm1"};
    std::shared_ptr<hccl::hcclComm> hcclCommPtr = std::make_shared<hccl::hcclComm>(1, 1, commName);
    HcclCommConfig config{};
    HcclCommConfigInit(&config);
    config.hcclDeterministic = 0;
    config.hcclOpExpansionMode = 1;           // 非CCU模式，避免拉起CCU平台层
    config.hcclRdmaTrafficClass = 0xFFFFFFFF; // 不配置RDMA Traffic Class
    config.hcclRdmaServiceLevel = 0xFFFFFFFF; // 不配置RDMA Service Level
    config.hcclQos = 0xFFFFFFFF;
    HcclResult ret = hcclCommPtr->InitCollComm(commV2, rankGraphV2.get(), rank, cclBuffer, commName, &config);
    ASSERT_EQ(ret, HCCL_SUCCESS);
    hccl::CollComm* collComm = hcclCommPtr->GetCollComm();
    ASSERT_NE(collComm, nullptr);
    HcclComm comm = static_cast<HcclComm>(hcclCommPtr.get());

    std::string commKey(commName);
    std::string netInstId("remoteInstance");
    ClusterUIDCxt clusterUidCxt(netInstId, 1);
    ClusterUIDType clusterUid = g_monitor.FormatUID(clusterUidCxt);
    g_monitor.commIdMap_[commKey][clusterUid] = true;
    ret = g_monitor.UnRegisterToClusterMonitor(collComm);
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

TEST_F(ClusterMonitorTest, Ut_GetConnectRank_When_Normal_Expect_Success)
{
    std::map<ClusterUIDType, ClusterMonitorSocketCtx> needConnectRank;
    std::vector<uint32_t> netLayersVector;
    int ret;
    g_monitor.myRankLocalId_ = 0;
    netLayersVector.push_back(0); // 添加netLayer 0
    netLayersVector.push_back(1); // 添加netLayer 1
    netLayersVector.push_back(2); // 添加netLayer 2
    ClusterUIDType uid1;
    ret = memcpy_s(uid1.id, sizeof(uid1.id), "remoteInstance0/0", sizeof("remoteInstance0/0") + 1);
    EXPECT_EQ(ret, EOK);
    ClusterUIDType uid2;
    ret = memcpy_s(uid2.id, sizeof(uid2.id), "remoteInstance0/1", sizeof("remoteInstance0/1") + 1);
    EXPECT_EQ(ret, EOK);
    ClusterUIDType uid3;
    ret = memcpy_s(uid3.id, sizeof(uid3.id), "remoteInstance0/2", sizeof("remoteInstance0/2") + 1);
    EXPECT_EQ(ret, EOK);
    ClusterUIDType uid4;
    ret = memcpy_s(uid4.id, sizeof(uid4.id), "remoteInstance0/3", sizeof("remoteInstance0/3") + 1);
    EXPECT_EQ(ret, EOK);
    g_uidCtxs[0] = {UIDContext(uid1, 0, 0, 0, "remoteInstance0"), UIDContext(uid2, 0, 1, 1, "remoteInstance1")};
    g_uidCtxs[1] = {UIDContext(uid3, 1, 2, 0, "remoteInstance2"), UIDContext(uid4, 1, 3, 1, "remoteInstance3")};
    g_uidCtxs[2] = {UIDContext(uid3, 2, 4, 0, "remoteInstance4"), UIDContext(uid4, 2, 5, 1, "remoteInstance5")};
    MOCKER_CPP(&ClusterMonitor::GetSamePlaneRank).stubs().will(returnValue(HCCL_SUCCESS));
    ret = g_monitor.GetConnectRank(nullptr, needConnectRank, g_uidCtxs, netLayersVector);
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

static Hccl::LocalId GetLocalIdStub(Hccl::RankGraph* self, Hccl::RankId rankId)
{
    if (rankId == 0) {
        return 0;
    }
    return 1;
}

static Hccl::NetInstance* GetNetInstanceByRankIdStub(Hccl::RankGraph* self, u32 netLayer, Hccl::RankId rankId)
{
    static Hccl::InnerNetInstance netInstance0(0, "netInstance0");
    static Hccl::InnerNetInstance netInstance1(0, "netInstance1");
    if (rankId == 0) {
        return &netInstance0;
    }
    return &netInstance1;
}

static HcclResult
HcclRankGraphGetRanksByLayerStub(HcclComm comm, uint32_t netLayer, uint32_t** ranks, uint32_t* rankNum)
{
    *ranks = (uint32_t*)malloc(sizeof(uint32_t) * 2);
    (*ranks)[0] = 0;
    (*ranks)[1] = 1;
    *rankNum = 2;
    return HCCL_SUCCESS;
}

static HcclResult HcclRankGraphGetLayersStub(HcclComm comm, uint32_t** netLayers, uint32_t* netLayerNum)
{
    *netLayers = (uint32_t*)malloc(sizeof(uint32_t) * 1);
    (*netLayers)[0] = 0;
    *netLayerNum = 1;
    return HCCL_SUCCESS;
}

TEST_F(ClusterMonitorTest, Ut_GetRemEndpointDescs_When_Normal_Expect_Success)
{
    MOCKER(hrtGetDeviceType).stubs().with(outBound(DevType::DEV_TYPE_950)).will(returnValue(HCCL_SUCCESS));

    bool isDeviceSide = false;
    MOCKER(GetRunSideIsDevice).stubs().with(outBound(isDeviceSide)).will(returnValue(HCCL_SUCCESS));
    setenv("HCCL_INDEPENDENT_OP", "1", 1);
    setenv("HCCL_RDMA_RETRY_CNT", "7", 1);
    setenv("HCCL_RDMA_TIMEOUT", "20", 1);
    setenv("HCCL_RDMA_TC", "120", 1);
    setenv("HCCL_RDMA_SL", "2", 1);
    setenv("HCCL_DFS_CONFIG", "clusterHeartBeatEnable:on", 1);

    hccl::RankGraphStub rankGraphStub;
    std::shared_ptr<Hccl::RankGraph> rankGraphV2 = rankGraphStub.Create2PGraph();
    void* stubPtr = rankGraphV2.get();
    MOCKER_CPP(&Hccl::HcclCommunicator::GetRankGraphV2).stubs().with(outBound(stubPtr)).will(returnValue(HCCL_SUCCESS));

    MOCKER(HcclRankGraphGetLayers).stubs().will(invoke(HcclRankGraphGetLayersStub));

    MOCKER(HcclRankGraphGetRanksByLayer).stubs().will(invoke(HcclRankGraphGetRanksByLayerStub));

    MOCKER_CPP((&Hccl::RankGraph::GetLocalId)).stubs().will(invoke(GetLocalIdStub));

    MOCKER_CPP((Hccl::NetInstance * (Hccl::RankGraph::*)(u32, Hccl::RankId))(&Hccl::RankGraph::GetNetInstanceByRankId))
        .stubs()
        .will(invoke(GetNetInstanceByRankIdStub));

    std::shared_ptr<hccl::hcclComm> hcclCommPtr = std::make_shared<hccl::hcclComm>(1, 1, const_cast<char*>("commTest"));
    void* commV2 = (void*)0x2000;
    uint32_t rank = 1;
    HcclMem cclBuffer;
    cclBuffer.size = 1;
    cclBuffer.type = HcclMemType::HCCL_MEM_TYPE_HOST;
    cclBuffer.addr = (void*)0x1000;
    char commName[128] = {};
    HcclCommConfig config{};
    HcclCommConfigInit(&config);
    config.hcclDeterministic = 0;
    config.hcclOpExpansionMode = 1;
    config.hcclRdmaTrafficClass = 0xFFFFFFFF;
    config.hcclRdmaServiceLevel = 0xFFFFFFFF;
    config.hcclQos = 0xFFFFFFFF;
    unsetenv("HCCL_DFS_CONFIG");
    ASSERT_EQ(hcclCommPtr->InitCollComm(commV2, rankGraphV2.get(), rank, cclBuffer, commName, &config), HCCL_SUCCESS);

    HcclComm comm = static_cast<HcclComm>(hcclCommPtr.get());
    std::map<uint32_t, std::vector<UIDContext>> uidCtxs;
    std::vector<uint32_t> netLayersVector;

    HcclResult ret = g_monitor.GetRemEndpointDescs(comm, uidCtxs, netLayersVector);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(netLayersVector.size(), 1);
    EXPECT_EQ(netLayersVector[0], 0);
}

TEST_F(ClusterMonitorTest, Ut_GetRemEndpointDescs_When_NoLayerZero_Expect_DistinctDeviceIdentities)
{
    Hccl::RankGraph graph(0);
    for (Hccl::RankId rank : {0, 1}) {
        // 两台服务器的 localId 相同，不能使用共享的 layer 2 实例标识设备。
        ASSERT_EQ(HCCL_SUCCESS, graph.AddPeer(std::make_shared<Hccl::NetInstance::Peer>(rank, 0, 0, 0)));
    }
    graph.layer0NetInstIds_ = {{0, "server0"}, {1, "server1"}};
    hccl::CollComm comm(nullptr, 0, "selected-dfx", {}, hccl::CollCommInitMode::simpleMode);
    ClusterMonitor monitor;
    uint32_t ranks[] = {0, 1};
    uint32_t* rankPtr = ranks;
    uint32_t count = 2;
    MOCKER(HcclRankGraphGetRanksByLayer)
        .stubs()
        .with(any(), eq(2U), outBoundP(&rankPtr, sizeof(rankPtr)), outBoundP(&count, sizeof(count)))
        .will(returnValue(HCCL_SUCCESS));
    std::map<uint32_t, std::vector<UIDContext>> contexts;
    std::set<uint32_t> seen;
    monitor.GetRemEndpointDescsPerLayer(2, nullptr, &graph, &comm, contexts, seen);
    ASSERT_EQ(2U, contexts[2].size());
    EXPECT_EQ("server0/0", monitor.GetUID(contexts[2][0].uid));
    EXPECT_EQ("server1/0", monitor.GetUID(contexts[2][1].uid));
    EXPECT_EQ("server0/0", monitor.GetUID(monitor.myRankUID_));
    EXPECT_EQ(2U, monitor.commIdMap_[comm.GetCommId()].size());
    monitor.GetRemEndpointDescsPerLayer(2, nullptr, &graph, &comm, contexts, seen);
    EXPECT_EQ(2U, contexts[2].size());
    EXPECT_EQ(0U, graph.GetLevelNum()); // 读取身份不会补建任何通信层。
}

TEST_F(ClusterMonitorTest, Ut_CqeIdentity_When_NoLayerZero_Expect_OriginalIdentityAndSafeFailure)
{
    Hccl::RankGraph graph(0);
    ASSERT_EQ(HCCL_SUCCESS, graph.AddPeer(std::make_shared<Hccl::NetInstance::Peer>(0, 0, 0, 0)));
    graph.layer0NetInstIds_.emplace(0, "server0");
    void* graphPtr = &graph;
    MOCKER_CPP(&Hccl::HcclCommunicator::GetRankGraphV2)
        .stubs()
        .with(outBound(graphPtr))
        .will(returnValue(HCCL_SUCCESS));
    hccl::CollComm comm(reinterpret_cast<void*>(0x2000), 0, "selected-cqe", {}, hccl::CollCommInitMode::simpleMode);
    TaskExceptionHost handler;
    std::string instanceId;
    handler.GetAicpuCqeErrNetInstanceByRankId(&comm, 0, instanceId);
    EXPECT_EQ("server0", instanceId);
    for (auto* input : {&comm, static_cast<hccl::CollComm*>(nullptr)}) {
        instanceId = "stale";
        handler.GetAicpuCqeErrNetInstanceByRankId(input, 99, instanceId);
        EXPECT_TRUE(instanceId.empty());
    }
}

TEST_F(ClusterMonitorTest, Ut_CcuIdentityCallback_When_NoLayerZero_Expect_OriginalIdentity)
{
    Hccl::RankGraph graph(0);
    ASSERT_EQ(HCCL_SUCCESS, graph.AddPeer(std::make_shared<Hccl::NetInstance::Peer>(0, 0, 0, 0)));
    graph.layer0NetInstIds_.emplace(0, "server0");
    void* graphPtr = &graph;
    hccl::CollComm comm(reinterpret_cast<void*>(0x2000), 0, "selected-ccu", {}, hccl::CollCommInitMode::simpleMode);
    Hccl::TaskParam taskParam{};
    Hccl::TaskInfo taskInfo(1, 2, 3, taskParam, nullptr, false);
    taskInfo.dfxOpInfo_ = std::make_shared<Hccl::DfxOpInfo>();
    taskInfo.dfxOpInfo_->comm_ = &comm;
    CcuErrorInfo errorInfo{};
    std::pair<Hccl::IpAddress, Hccl::IpAddress> addresses;
    const auto checkOriginalIdentity
        = +[](u32 remoteLocalId, u32, uint16_t, std::string, std::string, std::string instanceId) {
              EXPECT_EQ(0U, remoteLocalId);
              EXPECT_EQ("server0", instanceId);
          };
    const auto checkInvalidIdentity
        = +[](u32 remoteLocalId, u32, uint16_t, std::string, std::string, std::string instanceId) {
              EXPECT_EQ(Hccl::DFX_INVALID_RANKID, remoteLocalId);
              EXPECT_TRUE(instanceId.empty());
          };
    // 每个场景独立设桩，避免 invoke 顺序桩提前切换到下一回调。
    for (u32 rankId : {0U, 99U}) {
        SCOPED_TRACE(rankId);
        MOCKER_CPP(&Hccl::HcclCommunicator::GetRankGraphV2)
            .stubs()
            .with(outBound(graphPtr))
            .will(returnValue(HCCL_SUCCESS));
        MOCKER(CcuTaskException::GetChannleIdByCcuErrorInfo).stubs().will(returnValue(uint16_t{1}));
        MOCKER(CcuTaskException::GetAddrPairByChannelId).stubs().will(returnValue(addresses));
        MOCKER(CcuTaskException::GetRankIdByChannelId).stubs().will(returnValue(rankId));
        MOCKER(CcuTaskException::ClusterMoniterGetCcuCqeErrInfo)
            .expects(once())
            .will(invoke(rankId == 0 ? checkOriginalIdentity : checkInvalidIdentity));
        // 走真实 L2 回调；无效 rank 保持解码器设置的默认输出。
        CcuTaskException::GetCcuCqeErrorInfo(errorInfo, taskInfo, 0, 1);
        GlobalMockObject::verify();
    }
}

TEST_F(ClusterMonitorTest, Ut_GetSamePlaneRank_When_Size2_Expect_InsertClusterMonitorCtx)
{
    std::map<ClusterUIDType, ClusterMonitorSocketCtx> needConnectRank;
    ClusterUIDType uid1;
    int ret = memcpy_s(uid1.id, sizeof(uid1.id), "remoteInstance0/0", sizeof("remoteInstance0/0") + 1);
    EXPECT_EQ(ret, EOK);
    ClusterUIDType uid2;
    ret = memcpy_s(uid2.id, sizeof(uid2.id), "remoteInstance0/1", sizeof("remoteInstance0/1") + 1);
    EXPECT_EQ(ret, EOK);
    ClusterUIDType myUid;
    ret = memcpy_s(myUid.id, sizeof(myUid.id), "myInstance/0", sizeof("myInstance/0") + 1);
    EXPECT_EQ(ret, EOK);

    g_monitor.myRankUID_ = myUid;
    g_monitor.myRankLocalId_ = 0;
    g_monitor.myRankNetInstId_ = "myInstance";

    std::vector<UIDContext> singlePlaneCtx;
    singlePlaneCtx.push_back(UIDContext(myUid, 0, 0, 0, "myInstance"));
    singlePlaneCtx.push_back(UIDContext(uid1, 0, 1, 1, "remoteInstance0"));

    MOCKER_CPP(&ClusterMonitor::InsertClusterMonitorCtx).stubs().will(returnValue(HCCL_SUCCESS));

    HcclResult result = g_monitor.GetSamePlaneRank(nullptr, singlePlaneCtx, needConnectRank);
    EXPECT_EQ(result, HCCL_SUCCESS);
}

TEST_F(ClusterMonitorTest, Ut_GetSamePlaneRank_When_Size3_Expect_InsertClusterMonitorCtxTwice)
{
    std::map<ClusterUIDType, ClusterMonitorSocketCtx> needConnectRank;
    ClusterUIDType uid1;
    int ret = memcpy_s(uid1.id, sizeof(uid1.id), "remoteInstance0/0", sizeof("remoteInstance0/0") + 1);
    EXPECT_EQ(ret, EOK);
    ClusterUIDType uid2;
    ret = memcpy_s(uid2.id, sizeof(uid2.id), "remoteInstance0/1", sizeof("remoteInstance0/1") + 1);
    EXPECT_EQ(ret, EOK);
    ClusterUIDType uid3;
    ret = memcpy_s(uid3.id, sizeof(uid3.id), "remoteInstance0/2", sizeof("remoteInstance0/2") + 1);
    EXPECT_EQ(ret, EOK);
    ClusterUIDType myUid;
    ret = memcpy_s(myUid.id, sizeof(myUid.id), "myInstance/0", sizeof("myInstance/0") + 1);
    EXPECT_EQ(ret, EOK);

    g_monitor.myRankUID_ = myUid;
    g_monitor.myRankLocalId_ = 0;
    g_monitor.myRankNetInstId_ = "myInstance";

    std::vector<UIDContext> singlePlaneCtx;
    singlePlaneCtx.push_back(UIDContext(myUid, 0, 0, 0, "myInstance"));
    singlePlaneCtx.push_back(UIDContext(uid1, 0, 1, 1, "remoteInstance0"));
    singlePlaneCtx.push_back(UIDContext(uid2, 0, 2, 2, "remoteInstance1"));

    MOCKER_CPP(&ClusterMonitor::InsertClusterMonitorCtx).stubs().will(returnValue(HCCL_SUCCESS));

    HcclResult result = g_monitor.GetSamePlaneRank(nullptr, singlePlaneCtx, needConnectRank);
    EXPECT_EQ(result, HCCL_SUCCESS);
}

TEST_F(ClusterMonitorTest, Ut_InsertClusterMonitorCtx_When_NewConn_Expect_InsertToMap)
{
    ClusterUIDType myUid;
    int ret = memcpy_s(myUid.id, sizeof(myUid.id), "myInstance/0", sizeof("myInstance/0") + 1);
    EXPECT_EQ(ret, EOK);
    ClusterUIDType remoteUid;
    ret = memcpy_s(remoteUid.id, sizeof(remoteUid.id), "remoteInstance/1", sizeof("remoteInstance/1") + 1);
    EXPECT_EQ(ret, EOK);

    g_monitor.myRankUID_ = myUid;
    g_monitor.myRankLocalId_ = 0;
    g_monitor.myRankNetInstId_ = "myInstance";

    UIDContext remoteCtx(remoteUid, 0, 1, 1, "remoteInstance");

    std::map<ClusterUIDType, ClusterMonitorSocketCtx> needConnectRank;

    SocketDesc socketDesc{};
    socketDesc.role = HcommSocketRole::HCOMM_SOCKET_ROLE_CLIENT;
    socketDesc.listenPort = 8080;
    struct in_addr localAddr;
    struct in_addr remoteAddr;
    inet_pton(AF_INET, "127.0.0.1", &localAddr);
    inet_pton(AF_INET, "192.186.0.1", &remoteAddr);
    socketDesc.localEndpoint.commAddr.addr = localAddr;
    socketDesc.localEndpoint.commAddr.type = CommAddrType::COMM_ADDR_TYPE_IP_V4;
    socketDesc.remoteEndpoint.commAddr.addr = remoteAddr;
    socketDesc.remoteEndpoint.commAddr.type = CommAddrType::COMM_ADDR_TYPE_IP_V4;
    std::string tag = "test_tag";
    memcpy_s(socketDesc.tag, sizeof(socketDesc.tag), tag.c_str(), tag.size());

    ClusterMonitorSocketCtx ctx(socketDesc, true);
    needConnectRank.insert(std::make_pair(remoteUid, ctx));

    EXPECT_EQ(needConnectRank.size(), 1);
    EXPECT_EQ(needConnectRank[remoteUid].newConn, true);
}

TEST_F(ClusterMonitorTest, Ut_GetConnectRank_When_HighLayerCommLinks_Expect_SortExecuted)
{
    std::map<ClusterUIDType, ClusterMonitorSocketCtx> needConnectRank;
    std::vector<uint32_t> netLayersVector;
    int ret;
    g_monitor.myRankLocalId_ = 0;

    netLayersVector.push_back(0);
    netLayersVector.push_back(1);

    ClusterUIDType uid1;
    ret = memcpy_s(uid1.id, sizeof(uid1.id), "remoteInstanceA/0", sizeof("remoteInstanceA/0") + 1);
    EXPECT_EQ(ret, EOK);
    ClusterUIDType uid2;
    ret = memcpy_s(uid2.id, sizeof(uid2.id), "remoteInstanceB/0", sizeof("remoteInstanceB/0") + 1);
    EXPECT_EQ(ret, EOK);
    ClusterUIDType uid3;
    ret = memcpy_s(uid3.id, sizeof(uid3.id), "remoteInstanceC/0", sizeof("remoteInstanceC/0") + 1);
    EXPECT_EQ(ret, EOK);
    ClusterUIDType uid4;
    ret = memcpy_s(uid4.id, sizeof(uid4.id), "remoteInstanceD/1", sizeof("remoteInstanceD/1") + 1);
    EXPECT_EQ(ret, EOK);
    ClusterUIDType uid5;
    ret = memcpy_s(uid5.id, sizeof(uid5.id), "remoteInstanceE/1", sizeof("remoteInstanceE/1") + 1);
    EXPECT_EQ(ret, EOK);

    g_uidCtxs[0] = {UIDContext(uid1, 0, 0, 0, "remoteInstanceA"), UIDContext(uid2, 0, 1, 1, "remoteInstanceB")};
    g_uidCtxs[1]
        = {UIDContext(uid3, 1, 2, 0, "remoteInstanceC"), UIDContext(uid4, 1, 3, 1, "remoteInstanceD"),
           UIDContext(uid5, 1, 4, 0, "remoteInstanceE")};

    MOCKER_CPP(&ClusterMonitor::GetSamePlaneRank).stubs().will(returnValue(HCCL_SUCCESS));

    ret = g_monitor.GetConnectRank(nullptr, needConnectRank, g_uidCtxs, netLayersVector);
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

struct InsertTestCtx {
    std::shared_ptr<Hccl::RankGraph> rankGraphData;
    std::shared_ptr<hccl::hcclComm> hcclCommPtr;
    Hccl::RankIpPortMapPtr rankIpPortMap;
};

static InsertTestCtx CreateHcclCommForInsertTest()
{
    InsertTestCtx ctx;
    hccl::RankGraphStub rankGraphStub;
    ctx.rankGraphData = rankGraphStub.Create2PGraph();

    hccl::RankGraphV2* rankGraphV2 = new hccl::RankGraphV2(ctx.rankGraphData.get());

    hccl::ManagerCallbacks callbacks;
    callbacks.getAicpuCommState = []() {
        return false;
    };
    callbacks.setAicpuCommState = [](bool) {};
    callbacks.kernelLaunchAicpuCommInit = []() {
        return HCCL_SUCCESS;
    };

    // 心跳端口查询数据源：(rank, IP) 两级端口表，与 GetSocketDescFromRankInfo 的查询路径保持一致
    ctx.rankIpPortMap = std::make_shared<std::unordered_map<u32, std::unordered_map<Hccl::IpAddress, u32>>>();
    (*ctx.rankIpPortMap)[0][Hccl::IpAddress("2.0.0.1")] = 10000; // remoteRank=0 的对端端口
    (*ctx.rankIpPortMap)[1][Hccl::IpAddress("1.0.0.1")] = 16666; // myRankId=1 的监听端口

    auto collComm
        = std::make_unique<hccl::CollComm>(nullptr, 1, "test_comm", callbacks, hccl::CollCommInitMode::simpleMode);
    collComm->rankgraph_ = rankGraphV2;
    collComm->myRank_ = std::make_shared<hccl::MyRank>(
        nullptr, 1, hccl::CommConfig{"cluster_monitor_ut"}, callbacks, rankGraphV2, ctx.rankIpPortMap);

    ctx.hcclCommPtr = std::make_shared<hccl::hcclComm>(1, 1, "test_comm");
    ctx.hcclCommPtr->collComm_ = std::move(collComm);

    return ctx;
}

TEST_F(ClusterMonitorTest, Ut_InsertClusterMonitorCtx_When_GetLinksFailed_Expect_WarningAndSuccess)
{
    auto ctx = CreateHcclCommForInsertTest();
    ASSERT_NE(ctx.hcclCommPtr, nullptr);
    HcclComm comm = static_cast<HcclComm>(ctx.hcclCommPtr.get());

    ClusterUIDType myUid;
    int ret = memcpy_s(myUid.id, sizeof(myUid.id), "myInstance/1", sizeof("myInstance/1"));
    EXPECT_EQ(ret, EOK);
    g_monitor.myRankUID_ = myUid;
    g_monitor.myRankLocalId_ = 1;
    g_monitor.myRankNetInstId_ = "myInstance";

    ClusterUIDType remoteUid;
    ret = memcpy_s(remoteUid.id, sizeof(remoteUid.id), "remoteInstance/0", sizeof("remoteInstance/0"));
    EXPECT_EQ(ret, EOK);
    UIDContext remoteCtx(remoteUid, 0, 0, 0, "remoteInstance");

    std::map<ClusterUIDType, ClusterMonitorSocketCtx> needConnectRank;

    MOCKER(HcclRankGraphGetLinks).stubs().will(returnValue(HCCL_E_INTERNAL));

    HcclResult result = g_monitor.InsertClusterMonitorCtx(comm, remoteCtx, needConnectRank);
    EXPECT_EQ(result, HCCL_SUCCESS);

    GlobalMockObject::verify();
}

static int g_salSleepCallCount = 0;
static int g_socketGetStatusCallCount = 0;

static void SalSleepStub(u32 sec) { g_salSleepCallCount++; }

static HcclResult SocketGetStatusStub(SocketHandler socketHandle, SocketStates* status)
{
    g_socketGetStatusCallCount++;
    if (g_socketGetStatusCallCount <= 3) {
        *status = SocketStates::SOCKET_CONNECTING;
        return HCCL_SUCCESS;
    }
    return HCCL_E_INTERNAL;
}

TEST_F(ClusterMonitorTest, Ut_CreateLinkWithRemotePonit_When_SocketConnecting_Expect_SalSleepCalled)
{
    g_salSleepCallCount = 0;
    g_socketGetStatusCallCount = 0;

    g_monitor.linkThreadRunning_ = true;
    g_monitor.deviceLogicId_ = 0;

    std::string localInstId = "localInstance";
    std::string remInstId = "remoteInstance";
    ClusterUIDCxt localUidCxt(localInstId, 0);
    ClusterUIDType localUid = g_monitor.FormatUID(localUidCxt);
    g_monitor.myRankUID_ = localUid;
    g_monitor.myRankNetInstId_ = "localInstance";
    g_monitor.myRankLocalId_ = 0;

    ClusterUIDCxt remUidCxt(remInstId, 1);
    ClusterUIDType remUid = g_monitor.FormatUID(remUidCxt);
    std::string commId = "comm_sleep_test";

    ClusterMonitorSocketCtx needConnectRank;
    needConnectRank.socketHandler = (void*)0x1000;
    needConnectRank.newConn = true;

    MOCKER(SocketGetStatus).stubs().will(invoke(SocketGetStatusStub));
    MOCKER(SalSleep).stubs().will(invoke(SalSleepStub));
    MOCKER(SocketDestroy).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&ClusterMonitor::CreateTransportHandle).stubs().will(returnValue(HCCL_SUCCESS));

    std::thread testThread([&]() {
        g_monitor.CreateLinkWithRemotePonit(commId, remUid, needConnectRank);
    });
    testThread.join();

    EXPECT_GT(g_salSleepCallCount, 0);
    EXPECT_EQ(g_salSleepCallCount, 3);
    EXPECT_EQ(g_socketGetStatusCallCount, 4);

    GlobalMockObject::verify();
}

TEST_F(ClusterMonitorTest, Ut_InsertClusterMonitorCtx_When_GetLinksSuccess_ZeroLinks_Expect_Success)
{
    auto ctx = CreateHcclCommForInsertTest();
    ASSERT_NE(ctx.hcclCommPtr, nullptr);
    HcclComm comm = static_cast<HcclComm>(ctx.hcclCommPtr.get());

    ClusterUIDType myUid;
    int ret = memcpy_s(myUid.id, sizeof(myUid.id), "myInstance/1", sizeof("myInstance/1"));
    EXPECT_EQ(ret, EOK);
    g_monitor.myRankUID_ = myUid;
    g_monitor.myRankLocalId_ = 1;
    g_monitor.myRankNetInstId_ = "myInstance";

    ClusterUIDType remoteUid;
    ret = memcpy_s(remoteUid.id, sizeof(remoteUid.id), "remoteInstance/0", sizeof("remoteInstance/0"));
    EXPECT_EQ(ret, EOK);
    UIDContext remoteCtx(remoteUid, 0, 0, 0, "remoteInstance");

    std::map<ClusterUIDType, ClusterMonitorSocketCtx> needConnectRank;

    MOCKER(HcclRankGraphGetLinks).stubs().will(returnValue(HCCL_SUCCESS));

    HcclResult result = g_monitor.InsertClusterMonitorCtx(comm, remoteCtx, needConnectRank);
    EXPECT_EQ(result, HCCL_SUCCESS);

    GlobalMockObject::verify();
}

// 返回1条PCIE协议link，endpoint为DEVICE侧，用于验证PCIE链路
static HcclResult HcclRankGraphGetLinksPcieStub(
    HcclComm comm, uint32_t netLayer, uint32_t srcRank, uint32_t dstRank, CommLink** links, uint32_t* linkNum)
{
    static CommLink link;
    (void)memset_s(&link, sizeof(link), 0, sizeof(link));
    link.srcEndpointDesc.commAddr.type = CommAddrType::COMM_ADDR_TYPE_IP_V4;
    inet_pton(AF_INET, "1.0.0.1", &link.srcEndpointDesc.commAddr.addr);
    link.srcEndpointDesc.loc.locType = EndpointLocType::ENDPOINT_LOC_TYPE_DEVICE;
    link.dstEndpointDesc.commAddr.type = CommAddrType::COMM_ADDR_TYPE_IP_V4;
    inet_pton(AF_INET, "2.0.0.1", &link.dstEndpointDesc.commAddr.addr);
    link.dstEndpointDesc.loc.locType = EndpointLocType::ENDPOINT_LOC_TYPE_DEVICE;
    link.linkAttr.linkProtocol = CommProtocol::COMM_PROTOCOL_PCIE;
    *links = &link;
    *linkNum = 1;
    return HCCL_SUCCESS;
}

TEST_F(ClusterMonitorTest, Ut_InsertClusterMonitorCtx_When_PcieLink_Expect_NotAdded)
{
    auto ctx = CreateHcclCommForInsertTest();
    ASSERT_NE(ctx.hcclCommPtr, nullptr);
    HcclComm comm = static_cast<HcclComm>(ctx.hcclCommPtr.get());

    ClusterUIDType myUid;
    int ret = memcpy_s(myUid.id, sizeof(myUid.id), "myInstance/1", sizeof("myInstance/1"));
    EXPECT_EQ(ret, EOK);
    g_monitor.myRankUID_ = myUid;
    g_monitor.myRankLocalId_ = 1;
    g_monitor.myRankNetInstId_ = "myInstance";

    ClusterUIDType remoteUid;
    ret = memcpy_s(remoteUid.id, sizeof(remoteUid.id), "remoteInstance/0", sizeof("remoteInstance/0"));
    EXPECT_EQ(ret, EOK);
    UIDContext remoteCtx(remoteUid, 0, 0, 0, "remoteInstance");

    std::map<ClusterUIDType, ClusterMonitorSocketCtx> needConnectRank;

    MOCKER(HcclRankGraphGetLinks).stubs().will(invoke(HcclRankGraphGetLinksPcieStub));

    // InsertClusterMonitorCtx内部调用GetSocketDescFromRankInfo，PCIE链路返回NOT_FOUND被跳过
    HcclResult result = g_monitor.InsertClusterMonitorCtx(comm, remoteCtx, needConnectRank);
    EXPECT_EQ(result, HCCL_SUCCESS);
    EXPECT_TRUE(needConnectRank.empty());

    // 直接验证GetSocketDescFromRankInfo对PCIE链路返回NOT_FOUND
    SocketDesc socketDesc{};
    HcclResult sockRet = g_monitor.GetSocketDescFromRankInfo(comm, 0, 0, remoteUid, socketDesc);
    EXPECT_EQ(sockRet, HCCL_E_NOT_FOUND);

    GlobalMockObject::verify();
}

TEST_F(ClusterMonitorTest, Ut_FormatConnTag_When_ClientRole_Expect_CorrectFormat)
{
    ClusterUIDType uid1;
    int ret = memcpy_s(uid1.id, sizeof(uid1.id), "instA/0", sizeof("instA/0"));
    EXPECT_EQ(ret, EOK);
    ClusterUIDType uid2;
    ret = memcpy_s(uid2.id, sizeof(uid2.id), "instB/1", sizeof("instB/1"));
    EXPECT_EQ(ret, EOK);

    std::string tag = g_monitor.FormatConnTag(HCOMM_SOCKET_ROLE_CLIENT, std::make_pair(uid1, uid2));
    EXPECT_TRUE(tag.find("HeartBeat_") != std::string::npos);
}

TEST_F(ClusterMonitorTest, Ut_FormatConnTag_When_ServerRole_Expect_CorrectFormat)
{
    ClusterUIDType uid1;
    int ret = memcpy_s(uid1.id, sizeof(uid1.id), "instA/0", sizeof("instA/0"));
    EXPECT_EQ(ret, EOK);
    ClusterUIDType uid2;
    ret = memcpy_s(uid2.id, sizeof(uid2.id), "instB/1", sizeof("instB/1"));
    EXPECT_EQ(ret, EOK);

    std::string tag = g_monitor.FormatConnTag(HCOMM_SOCKET_ROLE_SERVER, std::make_pair(uid1, uid2));
    EXPECT_TRUE(tag.find("HeartBeat_") != std::string::npos);
}

TEST_F(ClusterMonitorTest, Ut_FormatUID_When_NormalInput_Expect_ReturnUid)
{
    std::string netInstId = "testInstance";
    u32 localId = 42;
    ClusterUIDCxt cxt(netInstId, localId);
    ClusterUIDType uid = g_monitor.FormatUID(cxt);
    EXPECT_TRUE(uid.id[0] != '\0');
}

static HcclResult HcclRankGraphGetLinksDeviceStub(
    HcclComm comm, uint32_t netLayer, uint32_t srcRank, uint32_t dstRank, CommLink** links, uint32_t* linkNum)
{
    static CommLink link;
    (void)memset_s(&link, sizeof(link), 0, sizeof(link));
    // local(src)地址 < remote(dst)地址，使本端作为server监听
    link.srcEndpointDesc.commAddr.type = CommAddrType::COMM_ADDR_TYPE_IP_V4;
    inet_pton(AF_INET, "1.0.0.1", &link.srcEndpointDesc.commAddr.addr);
    link.srcEndpointDesc.loc.locType = EndpointLocType::ENDPOINT_LOC_TYPE_DEVICE;
    link.dstEndpointDesc.commAddr.type = CommAddrType::COMM_ADDR_TYPE_IP_V4;
    inet_pton(AF_INET, "2.0.0.1", &link.dstEndpointDesc.commAddr.addr);
    link.dstEndpointDesc.loc.locType = EndpointLocType::ENDPOINT_LOC_TYPE_DEVICE;
    *links = &link;
    *linkNum = 1;
    return HCCL_SUCCESS;
}

TEST_F(ClusterMonitorTest, Ut_GetSocketDescFromRankInfo_When_RemotePortInvalid_Expect_ParaError)
{
    auto ctx = CreateHcclCommForInsertTest();
    ASSERT_NE(ctx.hcclCommPtr, nullptr);
    HcclComm comm = static_cast<HcclComm>(ctx.hcclCommPtr.get());

    // 对端 (rank 0, 2.0.0.1) 端口表填非法端口，命中 rmtPort 校验分支
    (*ctx.rankIpPortMap)[0][Hccl::IpAddress("2.0.0.1")] = hccl::MAX_VALUE_TCPPORT + 1;
    MOCKER(HcclRankGraphGetLinks).stubs().will(invoke(HcclRankGraphGetLinksDeviceStub));

    SocketDesc socketDesc{};
    HcclResult result = g_monitor.GetSocketDescFromRankInfo(comm, 0, 0, ClusterUIDType{}, socketDesc);
    EXPECT_EQ(result, HCCL_E_PARA);

    GlobalMockObject::verify();
}

// 对端端口正常，本端作为server但监听端口非法时命中 GetSocketDescFromRankInfo 的校验分支
TEST_F(ClusterMonitorTest, Ut_GetSocketDescFromRankInfo_When_ListenPortInvalid_Expect_ParaError)
{
    auto ctx = CreateHcclCommForInsertTest();
    ASSERT_NE(ctx.hcclCommPtr, nullptr);
    HcclComm comm = static_cast<HcclComm>(ctx.hcclCommPtr.get());

    // 对端端口正常(rank 0 -> 10000)，本端 (rank 1, 1.0.0.1) 作为server但监听端口非法，命中 listenPort 校验分支
    (*ctx.rankIpPortMap)[1][Hccl::IpAddress("1.0.0.1")] = hccl::MAX_VALUE_TCPPORT + 1;
    MOCKER(HcclRankGraphGetLinks).stubs().will(invoke(HcclRankGraphGetLinksDeviceStub));

    SocketDesc socketDesc{};
    HcclResult result = g_monitor.GetSocketDescFromRankInfo(comm, 0, 0, ClusterUIDType{}, socketDesc);
    EXPECT_EQ(result, HCCL_E_PARA);

    GlobalMockObject::verify();
}

// 端口表无对端条目时返回 NOT_FOUND，InsertClusterMonitorCtx 会跳过该 rank 的心跳
TEST_F(ClusterMonitorTest, Ut_GetSocketDescFromRankInfo_When_PortEntryMiss_Expect_NotFound)
{
    auto ctx = CreateHcclCommForInsertTest();
    ASSERT_NE(ctx.hcclCommPtr, nullptr);
    HcclComm comm = static_cast<HcclComm>(ctx.hcclCommPtr.get());

    ctx.rankIpPortMap->erase(0);
    MOCKER(HcclRankGraphGetLinks).stubs().will(invoke(HcclRankGraphGetLinksDeviceStub));

    SocketDesc socketDesc{};
    HcclResult result = g_monitor.GetSocketDescFromRankInfo(comm, 0, 0, ClusterUIDType{}, socketDesc);
    EXPECT_EQ(result, HCCL_E_NOT_FOUND);

    GlobalMockObject::verify();
}

TEST_F(ClusterMonitorTest, Ut_GetSocketDescFromRankInfo_When_NormalInput_Expect_Success)
{
    auto ctx = CreateHcclCommForInsertTest();
    ASSERT_NE(ctx.hcclCommPtr, nullptr);
    HcclComm comm = static_cast<HcclComm>(ctx.hcclCommPtr.get());

    MOCKER(HcclRankGraphGetLinks).stubs().will(invoke(HcclRankGraphGetLinksDeviceStub));

    SocketDesc socketDesc{};
    HcclResult result = g_monitor.GetSocketDescFromRankInfo(comm, 0, 0, ClusterUIDType{}, socketDesc);
    EXPECT_EQ(result, HCCL_SUCCESS);
    EXPECT_EQ(socketDesc.role, HcommSocketRole::HCOMM_SOCKET_ROLE_SERVER);
    EXPECT_EQ(socketDesc.listenPort, 16666);

    GlobalMockObject::verify();
}

TEST_F(ClusterMonitorTest, Ut_GetUID_When_NormalInput_Expect_ReturnString)
{
    std::string netInstId = "testInstance";
    u32 localId = 42;
    ClusterUIDCxt cxt(netInstId, localId);
    ClusterUIDType uid = g_monitor.FormatUID(cxt);
    std::string uidStr = g_monitor.GetUID(uid);
    EXPECT_FALSE(uidStr.empty());
}

TEST_F(ClusterMonitorTest, Ut_FreeStuckDetectCounter_When_ManagerNull_Expect_Success)
{
    g_monitor.stuckDetectManager_.reset();
    EXPECT_EQ(g_monitor.FreeStuckDetectCounter("comm-null"), HCCL_SUCCESS);
}

TEST_F(ClusterMonitorTest, Ut_ResetStuckDetectCounter_When_ManagerNull_Expect_Success)
{
    g_monitor.stuckDetectManager_.reset();
    EXPECT_EQ(g_monitor.ResetStuckDetectCounter("comm-null"), HCCL_SUCCESS);
}

TEST_F(ClusterMonitorTest, Ut_IsKeyEvent_When_StuckEventAgeAtThreshold_Expect_Key)
{
    MOCKER_CPP(&Hccl::EnvRtsConfig::GetExecTimeOut).stubs().with(mockcpp::any()).will(returnValue((u32)(1000)));
    g_monitor.stuckReportThreshold_ = 8;
    std::string crimerStr = "stuckCrimer";
    ClusterUIDCxt crimerCxt(crimerStr, 1);
    ClusterUIDType crimerUid = g_monitor.FormatUID(crimerCxt);
    std::string informerStr = "stuckInformer";
    ClusterUIDCxt informerCxt(informerStr, 2);
    ClusterUIDType informerUid = g_monitor.FormatUID(informerCxt);
    HcclUs curTime = std::chrono::steady_clock::now();

    ClusterMonitorFrame keyFrame(
        crimerUid, informerUid, ClusterMonitorStatus::CLUSTER_MONITOR_STUCK, curTime - std::chrono::seconds(520),
        std::chrono::system_clock::now());
    EXPECT_TRUE(g_monitor.IsKeyEvent(keyFrame, curTime));

    ClusterMonitorFrame nonKeyFrame(
        crimerUid, informerUid, ClusterMonitorStatus::CLUSTER_MONITOR_STUCK, curTime - std::chrono::seconds(100),
        std::chrono::system_clock::now());
    EXPECT_FALSE(g_monitor.IsKeyEvent(nonKeyFrame, curTime));
}

TEST_F(ClusterMonitorTest, Ut_ProcessStuckDetect_When_DetectionDisabled_Expect_Success)
{
    MOCKER_CPP(&ClusterMonitor::IsStuckDetectionEnabled).stubs().will(returnValue(false));
    EXPECT_EQ(g_monitor.ProcessStuckDetect(), HCCL_SUCCESS);
}

TEST_F(ClusterMonitorTest, Ut_ProcessStuckDetect_When_NeedReportStuck_ExpectStuckStatus)
{
    StopMonitorThread();
    g_monitor.isDeInit_ = false;
    MOCKER_CPP(&ClusterMonitor::IsStuckDetectionEnabled).stubs().will(returnValue(true));
    g_monitor.stuckDetectManager_ = std::make_shared<hcomm::StuckDetectCounterManager>(0);
    std::string netInstId = "stuck-local";
    g_monitor.myRankUID_ = g_monitor.FormatUID(ClusterUIDCxt(netInstId, 1));
    g_monitor.lastStuckDetectTime_ = std::chrono::steady_clock::now() - std::chrono::seconds(61);
    MOCKER_CPP(&hcomm::StuckDetectCounterManager::CheckProcessStuck)
        .stubs()
        .with(mockcpp::any(), outBound(true))
        .will(returnValue(HCCL_SUCCESS));

    EXPECT_EQ(g_monitor.ProcessStuckDetect(), HCCL_SUCCESS);
    EXPECT_EQ(g_monitor.uid2FrameStatusMap_[g_monitor.myRankUID_].status, ClusterMonitorStatus::CLUSTER_MONITOR_STUCK);
    g_monitor.stuckDetectManager_.reset();
}

TEST_F(ClusterMonitorTest, Ut_ProcessStuckDetect_When_WasStuckAndRecovered_ExpectOkStatus)
{
    StopMonitorThread();
    g_monitor.isDeInit_ = false;
    MOCKER_CPP(&ClusterMonitor::IsStuckDetectionEnabled).stubs().will(returnValue(true));
    g_monitor.stuckDetectManager_ = std::make_shared<hcomm::StuckDetectCounterManager>(0);
    std::string netInstId = "stuck-recover";
    g_monitor.myRankUID_ = g_monitor.FormatUID(ClusterUIDCxt(netInstId, 2));
    g_monitor.lastStuckDetectTime_ = std::chrono::steady_clock::now() - std::chrono::seconds(61);
    g_monitor.uid2FrameStatusMap_[g_monitor.myRankUID_].status = ClusterMonitorStatus::CLUSTER_MONITOR_STUCK;
    MOCKER_CPP(&hcomm::StuckDetectCounterManager::CheckProcessStuck)
        .stubs()
        .with(mockcpp::any(), outBound(false))
        .will(returnValue(HCCL_SUCCESS));

    EXPECT_EQ(g_monitor.ProcessStuckDetect(), HCCL_SUCCESS);
    EXPECT_EQ(g_monitor.uid2FrameStatusMap_[g_monitor.myRankUID_].status, ClusterMonitorStatus::CLUSTER_MONITOR_OK);
    EXPECT_FALSE(g_monitor.uid2FrameStatusMap_[g_monitor.myRankUID_].needBroadcast);
    g_monitor.stuckDetectManager_.reset();
}

TEST_F(ClusterMonitorTest, Ut_DeInit_When_CommIdMapNotEmpty_Expect_StuckDetectManagerReleased)
{
    ClusterMonitor monitor;
    monitor.isDeInit_ = false;
    monitor.initialized_ = true;
    monitor.stuckDetectManager_ = std::make_shared<hcomm::StuckDetectCounterManager>(0);
    monitor.commIdMap_["dummy"] = {};

    EXPECT_EQ(monitor.DeInit(), HCCL_SUCCESS);
    EXPECT_EQ(monitor.stuckDetectManager_, nullptr);
}

// 返回一端为HOST、另一端为DEVICE的混合端点，用于验证混合locType链路是否被心跳跳过
static HcclResult HcclRankGraphGetLinksMixedLocStub(
    HcclComm comm, uint32_t netLayer, uint32_t srcRank, uint32_t dstRank, CommLink** links, uint32_t* linkNum)
{
    static CommLink link;
    (void)memset_s(&link, sizeof(link), 0, sizeof(link));
    link.srcEndpointDesc.commAddr.type = CommAddrType::COMM_ADDR_TYPE_IP_V4;
    inet_pton(AF_INET, "1.0.0.1", &link.srcEndpointDesc.commAddr.addr);
    link.srcEndpointDesc.loc.locType = EndpointLocType::ENDPOINT_LOC_TYPE_HOST;
    link.dstEndpointDesc.commAddr.type = CommAddrType::COMM_ADDR_TYPE_IP_V4;
    inet_pton(AF_INET, "2.0.0.1", &link.dstEndpointDesc.commAddr.addr);
    link.dstEndpointDesc.loc.locType = EndpointLocType::ENDPOINT_LOC_TYPE_DEVICE;
    link.linkAttr.linkProtocol = CommProtocol::COMM_PROTOCOL_ROCE;
    *links = &link;
    *linkNum = 1;
    return HCCL_SUCCESS;
}

// 返回双端均为HOST端点，但在ipAddr指定两端IP（相同IP时比较rankId），用于验证host dpu心跳链路
static HcclResult
HcclRankGraphGetLinksHostHostStub(const char* localIp, const char* remoteIp, CommLink** links, uint32_t* linkNum)
{
    static CommLink link;
    (void)memset_s(&link, sizeof(link), 0, sizeof(link));
    link.srcEndpointDesc.commAddr.type = CommAddrType::COMM_ADDR_TYPE_IP_V4;
    inet_pton(AF_INET, localIp, &link.srcEndpointDesc.commAddr.addr);
    link.srcEndpointDesc.loc.locType = EndpointLocType::ENDPOINT_LOC_TYPE_HOST;
    link.dstEndpointDesc.commAddr.type = CommAddrType::COMM_ADDR_TYPE_IP_V4;
    inet_pton(AF_INET, remoteIp, &link.dstEndpointDesc.commAddr.addr);
    link.dstEndpointDesc.loc.locType = EndpointLocType::ENDPOINT_LOC_TYPE_HOST;
    link.linkAttr.linkProtocol = CommProtocol::COMM_PROTOCOL_ROCE;
    *links = &link;
    *linkNum = 1;
    return HCCL_SUCCESS;
}

static HcclResult HcclRankGraphGetLinksHostHostDiffIpStub(
    HcclComm comm, uint32_t netLayer, uint32_t srcRank, uint32_t dstRank, CommLink** links, uint32_t* linkNum)
{
    return HcclRankGraphGetLinksHostHostStub("1.0.0.1", "2.0.0.1", links, linkNum);
}

static HcclResult HcclRankGraphGetLinksHostHostSameIpStub(
    HcclComm comm, uint32_t netLayer, uint32_t srcRank, uint32_t dstRank, CommLink** links, uint32_t* linkNum)
{
    return HcclRankGraphGetLinksHostHostStub("1.0.0.1", "1.0.0.1", links, linkNum);
}

// MyRank::GetListenPortByLocType的stub：统一返回10000端口，模拟rank表hostPort查询成功。
// mockcpp成员函数的invoke stub首参需为self(this)指针，对齐同文件GetLocalIdStub先例
static HcclResult StubGetListenPortByLocType(
    hccl::MyRank* self, uint32_t rank, const Hccl::IpAddress& addr, EndpointLocType locType, uint32_t* port)
{
    (void)self;
    (void)rank;
    (void)addr;
    (void)locType;
    *port = 10000U;
    return HCCL_SUCCESS;
}

// 只有一端是HOST的链路，按混合端点跳过
TEST_F(ClusterMonitorTest, Ut_GetSocketDescFromRankInfo_When_MixedLocTypeLink_Expect_NotFound)
{
    auto ctx = CreateHcclCommForInsertTest();
    ASSERT_NE(ctx.hcclCommPtr, nullptr);
    HcclComm comm = static_cast<HcclComm>(ctx.hcclCommPtr.get());

    ClusterUIDType remoteUid;
    int ret = memcpy_s(remoteUid.id, sizeof(remoteUid.id), "remoteInstance/0", sizeof("remoteInstance/0"));
    EXPECT_EQ(ret, EOK);

    MOCKER(HcclRankGraphGetLinks).stubs().will(invoke(HcclRankGraphGetLinksMixedLocStub));

    SocketDesc socketDesc{};
    HcclResult sockRet = g_monitor.GetSocketDescFromRankInfo(comm, 0, 0, remoteUid, socketDesc);
    EXPECT_EQ(sockRet, HCCL_E_NOT_FOUND);

    GlobalMockObject::verify();
}

// host dpu：双端HOST端点链路纳入心跳，端口按locType走rank表hostPort查询，IP小方为server
TEST_F(ClusterMonitorTest, Ut_GetSocketDescFromRankInfo_When_HostDpuLink_Expect_ServerByIp)
{
    auto ctx = CreateHcclCommForInsertTest();
    ASSERT_NE(ctx.hcclCommPtr, nullptr);
    HcclComm comm = static_cast<HcclComm>(ctx.hcclCommPtr.get());

    ClusterUIDType remoteUid;
    int ret = memcpy_s(remoteUid.id, sizeof(remoteUid.id), "remoteInstance/0", sizeof("remoteInstance/0"));
    EXPECT_EQ(ret, EOK);

    MOCKER(HcclRankGraphGetLinks).stubs().will(invoke(HcclRankGraphGetLinksHostHostDiffIpStub));
    MOCKER_CPP(&hccl::MyRank::GetListenPortByLocType).stubs().will(invoke(StubGetListenPortByLocType));

    SocketDesc socketDesc{};
    HcclResult sockRet = g_monitor.GetSocketDescFromRankInfo(comm, 0, 0, remoteUid, socketDesc);
    EXPECT_EQ(sockRet, HCCL_SUCCESS);
    EXPECT_EQ(socketDesc.role, HcommSocketRole::HCOMM_SOCKET_ROLE_SERVER);
    EXPECT_EQ(socketDesc.listenPort, static_cast<uint16_t>(10000U));
    EXPECT_EQ(socketDesc.localEndpoint.loc.locType, EndpointLocType::ENDPOINT_LOC_TYPE_HOST);
    EXPECT_EQ(socketDesc.remoteEndpoint.loc.locType, EndpointLocType::ENDPOINT_LOC_TYPE_HOST);

    GlobalMockObject::verify();
}

// host dpu非对称场景存在双端复用同一IP：IP相同下，取rankId较小方为server
TEST_F(ClusterMonitorTest, Ut_GetSocketDescFromRankInfo_When_HostDpuLinkSameIp_Expect_ServerByRankId)
{
    auto ctx = CreateHcclCommForInsertTest();
    ASSERT_NE(ctx.hcclCommPtr, nullptr);
    HcclComm comm = static_cast<HcclComm>(ctx.hcclCommPtr.get());

    uint32_t remoteRank = 2;

    ClusterUIDType remoteUid;
    int ret = memcpy_s(remoteUid.id, sizeof(remoteUid.id), "remoteInstance/2", sizeof("remoteInstance/2"));
    EXPECT_EQ(ret, EOK);

    MOCKER(HcclRankGraphGetLinks).stubs().will(invoke(HcclRankGraphGetLinksHostHostSameIpStub));
    MOCKER_CPP(&hccl::MyRank::GetListenPortByLocType).stubs().will(invoke(StubGetListenPortByLocType));

    SocketDesc socketDesc{};
    HcclResult sockRet = g_monitor.GetSocketDescFromRankInfo(comm, remoteRank, 0, remoteUid, socketDesc);
    EXPECT_EQ(sockRet, HCCL_SUCCESS);
    EXPECT_EQ(socketDesc.role, HcommSocketRole::HCOMM_SOCKET_ROLE_SERVER);
    EXPECT_EQ(socketDesc.listenPort, static_cast<uint16_t>(10000U));

    GlobalMockObject::verify();
}

// 首次收到对端OK心跳帧：清零丢失计数并置firstFrameRecved，后续帧只清零计数不重复标记
TEST_F(ClusterMonitorTest, Ut_ParseFrame_When_FirstOkFrame_Expect_FirstFrameRecvedAndLostNumReset)
{
    std::string localInstId = "parse-frame-local";
    std::string remoteInstId = "parse-frame-remote";
    ClusterUIDType localUid = g_monitor.FormatUID(ClusterUIDCxt(localInstId, 0));
    ClusterUIDType remoteUid = g_monitor.FormatUID(ClusterUIDCxt(remoteInstId, 1));
    g_monitor.myRankUID_ = localUid;

    // 预置心跳链路引用：丢失计数5、表明从未收到过首帧
    g_monitor.uid2SocketRefMap_[remoteUid].lostNum = 5;

    ClusterUIDType crimer = localUid;
    ClusterUIDType informer = remoteUid;
    ClusterMonitorStatus okStatus = ClusterMonitorStatus::CLUSTER_MONITOR_OK;
    ClusterMonitorFrame frame(remoteUid, localUid, crimer, informer, okStatus);

    HcclResult ret = g_monitor.ParseFrame(frame, remoteUid);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(g_monitor.uid2SocketRefMap_[remoteUid].lostNum, 0U);
    EXPECT_TRUE(g_monitor.uid2SocketRefMap_[remoteUid].firstFrameRecved);

    // 第二帧只重置丢失计数
    g_monitor.uid2SocketRefMap_[remoteUid].lostNum = 3;
    ret = g_monitor.ParseFrame(frame, remoteUid);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(g_monitor.uid2SocketRefMap_[remoteUid].lostNum, 0U);
    EXPECT_TRUE(g_monitor.uid2SocketRefMap_[remoteUid].firstFrameRecved);

    g_monitor.uid2SocketRefMap_.erase(remoteUid);
}
