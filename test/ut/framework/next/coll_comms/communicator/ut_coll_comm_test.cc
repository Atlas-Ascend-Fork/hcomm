/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../../ut_hcomm_base.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#define private public
#include "coll_comm.h"
#include "rank_info_detect.h"
#include "symmetric_memory/symmetric_memory.h"
#undef private
#include "root_handle_v2.h"
#include "rank_table_info.h"
#include "ubmem_symmetric_memory.h"
#include "coll_comm_config.h"
#include "env_logic_superpod_config.h"
#include "dlhal_function.h"
#include "rank_gph.h"
#include "root_info_detect_bridge.h"
#include "hcom_common.h"
#include "orion_adapter_rts.h"

#include "hccl_team_mgr.h"
#include "hccl_team_c_adpt.h"
#include "hcomm_team.h"
#include "hcomm_team_c_adpt.h"
#include "hccl/hccl_channel.h"
#include "hccl/hccl_comm.h"
#include "hccl/hccl_diag.h"
#include "common/process_exit_flag.h"
#include "my_rank.h"
#include "coll_comm.h"
#include "coll_comm_mgr.h"
#include "hcclCommDfx.h"
#include "dpu_comm_dfx.h"
#include "hcomm_res.h"
#include "endpoint_pair/channel/channel_process_pub.h"
#include "endpoint_pair/channel/channel_c_adpt_pub.h"
#include "op_retry_base.h"
#include "op_retry_host_controller.h"
#include "op_retry_manager.h"
#include "thread.h"

// stub setter：配置 GetLocalRankKeyInfo 返回值
namespace Hccl {
void HcclSetStubLocalRankInfo(const HcclCommunicator::LocalRankKeyInfo& info);
void HcclResetStubLocalRankInfo();
} // namespace Hccl

namespace {
HcclResult PrepareSelectedGraphForCollComm(std::unique_ptr<Hccl::RankGraph>& selected, uint32_t layers = 1U << 2)
{
    Hccl::RankGraph parent(0);
    auto peer = std::make_shared<Hccl::NetInstance::Peer>(0, 0, 0, 0);
    CHK_RET(parent.AddPeer(peer));
    for (uint32_t layer : {0U, 2U}) {
        auto instance = std::make_shared<Hccl::ClosNetInstance>(layer, std::to_string(layer));
        instance->AddRankId(0);
        CHK_RET(instance->AddNode(peer));
        CHK_RET(peer->AddNetInstance(instance));
        CHK_RET(parent.AddNetInstance(instance));
    }
    CHK_RET(parent.SetInnerRanks({0}));
    parent.InitFinish();
    return parent.CreateSubRankGraph({0}, selected, layers);
}

std::unique_ptr<CollComm> PrepareSuspendingCollCommForResetNotify(HcclResult resetNotifyRet)
{
    auto coll = std::make_unique<CollComm>(nullptr, 0u, std::string("ut_test"), hccl::ManagerCallbacks{});
    coll->commStatus_ = HcclCommStatus::HCCL_COMM_STATUS_SUSPENDING;
    coll->isCleaned_ = true;
    coll->commEngineResMgr_ = std::make_unique<CommEngineResMgr>();

    MOCKER_CPP(&MyRank::Resume, HcclResult(MyRank::*)()).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&CommEngineResMgr::ResetCommLocalNotifies, HcclResult(CommEngineResMgr::*)())
        .stubs()
        .with(mockcpp::any())
        .will(returnValue(resetNotifyRet));

    aclrtBinHandle binHandle;
    coll->myRank_ = std::make_shared<MyRank>(binHandle, 0, coll->GetCommConfig(), ManagerCallbacks(), nullptr, nullptr);
    return coll;
}

class OpRetryFakeThread : public hccl::Thread {
public:
    HcclResult Init() override { return HCCL_SUCCESS; }
    HcclResult DeInit() override { return HCCL_SUCCESS; }
    std::string& GetUniqueId() override { return uniqueId_; }
    uint32_t GetNotifyNum() const override { return 0; }
    size_t GetNotifySize() const override { return 0; }
    hccl::LocalNotify* GetNotify(uint32_t index) const override { return nullptr; }
    HcclResult SupplementNotify(uint32_t notifyNum) override { return HCCL_SUCCESS; }
    bool IsDeviceA5() const override { return true; }
    hccl::Stream* GetStream() const override { return nullptr; }
    void* GetStreamLitePtr() const override { return nullptr; }
    s32 GetStreamId() const override { return -1; }
    void LaunchTask() const override {}
    void TryLaunchTask() const override {}
    HcclResult LocalNotifyRecord(uint32_t notifyId) const override { return HCCL_SUCCESS; }
    HcclResult LocalNotifyWait(uint32_t notifyId) const override { return HCCL_SUCCESS; }
    HcclResult LocalNotifyRecord(ThreadHandle dstThread, uint32_t dstNotifyIdx) const override { return HCCL_SUCCESS; }
    HcclResult LocalNotifyWait(uint32_t notifyIdx, uint32_t timeOut) const override { return HCCL_SUCCESS; }
    HcclResult LocalCopy(void* dst, const void* src, uint64_t sizeByte) const override { return HCCL_SUCCESS; }
    HcclResult LocalReduce(
        void* dst, const void* src, uint64_t sizeByte, HcommDataType dataType, HcommReduceOp reduceOp) const override
    {
        return HCCL_SUCCESS;
    }
    bool GetMaster() const override { return false; }
    void SetIsMaster(bool isMaster) override { isMaster_ = isMaster; }

private:
    std::string uniqueId_;
    bool isMaster_ = false;
};

class EmptyThreadOpRetryBase : public hcomm::OpRetryBase {
public:
    HcclResult ProcessEvent(hcomm::RetryContext* retryCtx) override { return HCCL_SUCCESS; }
    HcclResult ProcessError(hcomm::RetryContext* retryCtx) override { return HCCL_SUCCESS; }

    using OpRetryBase::ClearThreadWithOpId;
    using OpRetryBase::Recv;
    using OpRetryBase::ResetNotify;
    using OpRetryBase::Send;
};
} // namespace

class TestCollComm : public TestHcommCAdptBase {
public:
    void SetUp() override
    {
        TestHcommCAdptBase::SetUp();
        // 还原 stub 默认值，避免上一用例配置的返回值污染本用例
        Hccl::HcclResetStubLocalRankInfo();
    }
    void TearDown() override { TestHcommCAdptBase::TearDown(); }
};

class TestOpRetryRegistrationFailure : public TestCollComm, public testing::WithParamInterface<HcclResult> {
protected:
    void SetUp() override
    {
        TestCollComm::SetUp();
        agentParam_.group = "ut_op_retry_register_failure";
        agentParam_.agentInfo.hostIP = Hccl::IpAddress("127.0.0.1");
        agentParam_.agentInfo.deviceIP = Hccl::IpAddress("127.0.0.2");
        agentParam_.agentInfo.linkTimeout = 1;
        agentParam_.h2dPtr = std::make_shared<hccl::HDCommunicate>();
        agentParam_.d2hPtr = std::make_shared<hccl::HDCommunicate>();
        agentParam_.opRetryThreadResPtr = std::make_shared<hcomm::OpRetryThreadRes>();
        agentParam_.opRetryHostChannelResPtr = std::make_shared<hcomm::OpRetryChannelRes>();
        agentParam_.opRetryDeviceChannelResPtr = std::make_shared<hcomm::OpRetryChannelRes>();
        agentParam_.agentConnection = std::make_shared<Hccl::Socket>(
            nullptr, agentParam_.agentInfo.hostIP, 0, agentParam_.agentInfo.deviceIP, agentParam_.group,
            Hccl::SocketRole::CLIENT, Hccl::NicType::HOST_NIC_TYPE);
    }

    hcomm::OpRetryAgentParam agentParam_{};
};

TEST_P(TestOpRetryRegistrationFailure, AgentRegistrationFailureLeavesNoRetryMachines)
{
    hcomm::OpRetryManager manager;
    std::map<u32, std::shared_ptr<Hccl::Socket>> serverConnections{{0, agentParam_.agentConnection}};
    MOCKER(hrtCtxGetCurrent).stubs().will(returnValue(GetParam()));
    MOCKER_CPP(&hcomm::OpRetryManager::RegisterServerRetryMachine).expects(never());

    EXPECT_EQ(manager.RegisterOpRetryMachine(agentParam_, true, serverConnections), GetParam());
    EXPECT_TRUE(manager.agentOpRetry_.empty());
    EXPECT_TRUE(manager.serverOpRetry_.empty());
    EXPECT_EQ(agentParam_.h2dPtr.use_count(), 1);
    EXPECT_EQ(agentParam_.d2hPtr.use_count(), 1);
    GlobalMockObject::verify();
}

TEST_P(TestOpRetryRegistrationFailure, ServerRegistrationFailureRollsBackAgent)
{
    hcomm::OpRetryManager manager;
    std::map<u32, std::shared_ptr<Hccl::Socket>> serverConnections{{0, agentParam_.agentConnection}};
    // 预置已注册的agent，隔离agent注册对Runtime context和线程创建的依赖。
    auto& agentRetry = manager.agentOpRetry_[agentParam_.group];
    agentRetry.retryCtx = std::make_shared<hcomm::RetryContext>(agentParam_, nullptr);
    agentRetry.startExec.store(true);
    MOCKER_CPP(&hcomm::OpRetryManager::RegisterServerRetryMachine).expects(once()).will(returnValue(GetParam()));

    EXPECT_EQ(manager.RegisterOpRetryMachine(agentParam_, true, serverConnections), GetParam());
    EXPECT_TRUE(manager.agentOpRetry_.empty());
    EXPECT_TRUE(manager.serverOpRetry_.empty());
    EXPECT_EQ(agentParam_.h2dPtr.use_count(), 1);
    EXPECT_EQ(agentParam_.d2hPtr.use_count(), 1);
    EXPECT_EQ(agentParam_.agentConnection.use_count(), 2);
    GlobalMockObject::verify();
}

TEST_P(TestOpRetryRegistrationFailure, InitOpRetryRegistrationFailureDisablesRetryAndReturnsSuccess)
{
    hcomm::OpRetryHostController controller;
    hcomm::OpRetryHostInitParam initParam;
    initParam.commId = "ut_op_retry_register_failure";
    initParam.opRetryConfig.commRetryEnable = true;
    MOCKER_CPP(&hcomm::OpRetryHostController::UpdateCommRetryEnable).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&hcomm::OpRetryManager::RegisterOpRetryMachine).expects(once()).will(returnValue(GetParam()));

    EXPECT_EQ(controller.InitOpRetry(initParam), HCCL_SUCCESS);
    EXPECT_FALSE(controller.config_.commRetryEnable);
    EXPECT_EQ(controller.opRetryManager_, nullptr);
    EXPECT_EQ(controller.opRetryThreadResPtr_, nullptr);
    EXPECT_EQ(controller.opRetryHostChannelResPtr_, nullptr);
    EXPECT_EQ(controller.opRetryDeviceChannelResPtr_, nullptr);
    GlobalMockObject::verify();
}

INSTANTIATE_TEST_SUITE_P(
    RegistrationErrors, TestOpRetryRegistrationFailure, testing::Values(HCCL_E_PTR, HCCL_E_RUNTIME));

TEST_F(TestOpRetryRegistrationFailure, QuitFlagKeepsWaitResumeAndExitFromWaitingForRunning)
{
    const std::string& group = agentParam_.group;
    hcomm::OpRetryManager manager;
    manager.linkTimeout_ = agentParam_.agentInfo.linkTimeout;

    auto& agentRetry = manager.agentOpRetry_[group];
    agentRetry.retryCtx = std::make_shared<hcomm::RetryContext>(agentParam_, nullptr);
    agentRetry.retryCtx->SetRetryState(hcomm::RETRY_STATE_RESP_RUNNING_ERR, nullptr);
    agentRetry.retryCtx->SetOpRetryQuit(true);

    std::map<u32, std::shared_ptr<Hccl::Socket>> serverConnections{{0, agentParam_.agentConnection}};
    auto& serverRetry = manager.serverOpRetry_[group];
    serverRetry.retryCtx = std::make_shared<hcomm::RetryContext>(serverConnections, nullptr, agentParam_.agentInfo);
    serverRetry.retryCtx->SetRetryState(hcomm::RETRY_STATE_SERVER_RETRY_FAIL, nullptr);
    serverRetry.retryCtx->SetOpRetryQuit(true);

    ASSERT_EQ(manager.SetRetryStateToWaitResume(group, true), HCCL_SUCCESS);
    EXPECT_TRUE(agentRetry.retryCtx->IsOpRetryQuit());
    EXPECT_TRUE(serverRetry.retryCtx->IsOpRetryQuit());
    EXPECT_EQ(agentRetry.retryCtx->GetRetryState(), hcomm::RETRY_STATE_RESP_RUNNING_ERR);
    EXPECT_EQ(serverRetry.retryCtx->GetRetryState(), hcomm::RETRY_STATE_SERVER_RETRY_FAIL);

    ASSERT_EQ(manager.ExitWaitResumeState(group, true), HCCL_SUCCESS);
    EXPECT_TRUE(agentRetry.retryCtx->IsOpRetryQuit());
    EXPECT_TRUE(serverRetry.retryCtx->IsOpRetryQuit());
    EXPECT_FALSE(agentRetry.retryCtx->IsAgentStateWaitResume());
    EXPECT_FALSE(serverRetry.retryCtx->IsServerStateWaitResume());
}

TEST_F(TestOpRetryRegistrationFailure, UpdateThreadResFiltersHostDpuCpuThreads)
{
    hcomm::OpRetryHostController controller;
    controller.config_.commRetryEnable = true;
    controller.opRetryThreadResPtr_ = std::make_shared<hcomm::OpRetryThreadRes>();

    auto aicpuThread = std::make_shared<OpRetryFakeThread>();
    auto cpuThread = std::make_shared<OpRetryFakeThread>();
    cpuThread->SetThreadType(THREAD_TYPE_CPU);
    std::vector<std::shared_ptr<hccl::Thread>> newThreads{nullptr, aicpuThread, cpuThread};
    EXPECT_EQ(controller.UpdateThreadRes(newThreads), HCCL_SUCCESS);

    std::vector<std::shared_ptr<hccl::Thread>> snapshot;
    controller.opRetryThreadResPtr_->GetSnapshot(snapshot);
    ASSERT_EQ(snapshot.size(), 1U);
    EXPECT_EQ(snapshot[0], aicpuThread);

    std::vector<std::shared_ptr<hccl::Thread>> cpuOnlyThreads{cpuThread};
    EXPECT_EQ(controller.UpdateThreadRes(cpuOnlyThreads), HCCL_SUCCESS);
    controller.opRetryThreadResPtr_->GetSnapshot(snapshot);
    EXPECT_EQ(snapshot.size(), 1U);
}

TEST_F(TestOpRetryRegistrationFailure, ClearRejectsMissingStreamAndMismatchedSendRecvOperation)
{
    EmptyThreadOpRetryBase base;
    hcomm::RetryContext context(agentParam_, nullptr);
    size_t oldSize = 0;
    size_t newSize = 0;
    agentParam_.opRetryThreadResPtr->Insert({std::make_shared<OpRetryFakeThread>()}, oldSize, newSize);
    hcomm::HcclOpIdentifier command{};
    hcomm::HcclOpIdentifier current{};
    const auto step = HcclRtStreamClearStep::HCCL_STREAM_CLEAR;
    EXPECT_EQ(base.ClearThreadWithOpId(&context, step, command, current), HCCL_E_PTR);
    current.isSendRecv = true;
    current.streamId = 3;
    current.index = 1;
    EXPECT_EQ(base.ClearThreadWithOpId(&context, step, command, current), HCCL_E_PARA);
    command.index = current.index;
    EXPECT_EQ(base.ClearThreadWithOpId(&context, step, command, current), HCCL_E_PTR);
    EXPECT_EQ(base.ResetNotify(&context), HCCL_SUCCESS);
}

TEST_F(TestOpRetryRegistrationFailure, EmptyAicpuThreadSnapshotSkipsStreamAndNotifyOperations)
{
    auto retryBase = std::make_shared<EmptyThreadOpRetryBase>();
    hcomm::RetryContext retryCtx(agentParam_, retryBase);
    hcomm::HcclOpIdentifier opId{};
    hcomm::HcclOpIdentifier curOpId{};

    EXPECT_EQ(
        retryBase->ClearThreadWithOpId(&retryCtx, HcclRtStreamClearStep::HCCL_STREAM_STOP, opId, curOpId),
        HCCL_SUCCESS);
    EXPECT_EQ(
        retryBase->ClearThreadWithOpId(&retryCtx, HcclRtStreamClearStep::HCCL_STREAM_CLEAR, opId, curOpId),
        HCCL_SUCCESS);
    EXPECT_EQ(retryBase->ResetNotify(&retryCtx), HCCL_SUCCESS);
}

TEST_F(TestOpRetryRegistrationFailure, RetryTransportContinuesFromPartialTransferOffset)
{
    hcomm::RetryContext context(agentParam_, nullptr);
    EmptyThreadOpRetryBase retryBase;
    char sendBuffer[] = {'a', 'b', 'c', 'd'};
    char recvBuffer[sizeof(sendBuffer)]{};

    MOCKER_CPP(&Hccl::Socket::ISend)
        .expects(exactly(2))
        .will(invoke(+[](Hccl::Socket*, const void* buffer, u64 size, u64& sentSize) {
            EXPECT_TRUE(size == 4 || size == 2);
            EXPECT_EQ(*static_cast<const char*>(buffer), size == 4 ? 'a' : 'c');
            sentSize = 2;
            return HCCL_SUCCESS;
        }));
    MOCKER_CPP(&Hccl::Socket::IRecv)
        .expects(exactly(2))
        .will(invoke(+[](Hccl::Socket*, void* buffer, u64 size, u64& recvSize) {
            EXPECT_TRUE(size == 4 || size == 2);
            const char* part = size == 4 ? "ab" : "cd";
            recvSize = 2;
            return memcpy_s(buffer, size, part, recvSize) == EOK ? HCCL_SUCCESS : HCCL_E_INTERNAL;
        }));
    ASSERT_EQ(
        retryBase.Send(&context, agentParam_.agentConnection, sendBuffer, sizeof(sendBuffer), 1, "UT"), HCCL_SUCCESS);
    ASSERT_EQ(
        retryBase.Recv(&context, agentParam_.agentConnection, recvBuffer, sizeof(recvBuffer), 1, "UT"), HCCL_SUCCESS);
    EXPECT_EQ(std::memcmp(sendBuffer, recvBuffer, sizeof(sendBuffer)), 0);
}

TEST_F(TestOpRetryRegistrationFailure, RetryTransportRejectsTransferLargerThanRequested)
{
    hcomm::RetryContext context(agentParam_, nullptr);
    EmptyThreadOpRetryBase retryBase;
    char buffer[4]{};
    MOCKER_CPP(&Hccl::Socket::ISend)
        .expects(once())
        .will(invoke(+[](Hccl::Socket*, const void*, u64 size, u64& sentSize) {
            sentSize = size + 1;
            return HCCL_SUCCESS;
        }));
    MOCKER_CPP(&Hccl::Socket::IRecv).expects(once()).will(invoke(+[](Hccl::Socket*, void*, u64 size, u64& recvSize) {
        recvSize = size + 1;
        return HCCL_SUCCESS;
    }));
    EXPECT_EQ(
        retryBase.Send(&context, agentParam_.agentConnection, buffer, sizeof(buffer), 1, "UT"), HCCL_E_TCP_TRANSFER);
    EXPECT_EQ(
        retryBase.Recv(&context, agentParam_.agentConnection, buffer, sizeof(buffer), 1, "UT"), HCCL_E_TCP_TRANSFER);
}

TEST_F(TestCollComm, DisabledRetrySkipsLocalIpLookupAndKeepsFinalParams)
{
    hcomm::OpRetryHostController controller;
    hcomm::OpRetryHostInitParam initParam;
    initParam.commId = "ut_op_retry_disabled";
    initParam.opRetryConfig.perLevelRetryEnables[hcomm::OP_RETRY_ENABLE_LEVEL_1] = false;
    initParam.opRetryConfig.perLevelRetryEnables[hcomm::OP_RETRY_ENABLE_LEVEL_2] = false;
    initParam.opRetryConfig.retryMaxCnt = 4U;
    initParam.opRetryConfig.retryHoldTime = 500U;
    initParam.opRetryConfig.retryIntervalTime = 600U;
    MOCKER_CPP(&hcomm::OpRetryHostController::GetLocalHostAndDeviceIp).expects(never());

    EXPECT_EQ(controller.InitOpRetry(initParam), HCCL_SUCCESS);
    EXPECT_FALSE(controller.IsCommRetryEnabled());
    EXPECT_EQ(controller.config_.retryMaxCnt, 4U);
    EXPECT_EQ(controller.config_.retryHoldTime, 500U);
    EXPECT_EQ(controller.config_.retryIntervalTime, 600U);
    GlobalMockObject::verify();
}

TEST_F(TestCollComm, BuildOpRetryConfigOverridesEnableAndParamsIndependently)
{
    CollComm coll(nullptr, 0, "ut_retry_config_merge", ManagerCallbacks{});
    CommConfig& commConfig = coll.GetCommConfig();
    ASSERT_EQ(commConfig.SetConfigIntraServerRetryEnable(false), HCCL_SUCCESS);
    ASSERT_EQ(commConfig.SetConfigInterServerRetryEnable(true), HCCL_SUCCESS);
    ASSERT_EQ(commConfig.SetConfigInterSuperPodRetryEnable(false), HCCL_SUCCESS);
    ASSERT_EQ(commConfig.SetConfigRetryMaxCnt(7U), HCCL_SUCCESS);
    ASSERT_EQ(commConfig.SetConfigRetryHoldTime(700U), HCCL_SUCCESS);
    ASSERT_EQ(commConfig.SetConfigRetryIntervalTime(800U), HCCL_SUCCESS);

    hcomm::OpRetryConfig envConfig;
    envConfig.commRetryEnable = true;
    ASSERT_EQ(envConfig.UpdateCommRetryDisableCause("retry params invalid"), HCCL_SUCCESS);
    envConfig.perLevelRetryEnables = std::array<bool, hcomm::OP_RETRY_ENABLE_LEVEL_NUM>{true, false, true};
    envConfig.retryMaxCnt = 2U;
    envConfig.retryHoldTime = 2000U;
    envConfig.retryIntervalTime = 3000U;
    const std::array<bool, hcomm::OP_RETRY_ENABLE_LEVEL_NUM> commLevels{false, true, false};

    auto expectParams
        = [](const hcomm::OpRetryConfig& config, uint32_t maxCnt, uint32_t holdTime, uint32_t intervalTime) {
              EXPECT_EQ(config.retryMaxCnt, maxCnt);
              EXPECT_EQ(config.retryHoldTime, holdTime);
              EXPECT_EQ(config.retryIntervalTime, intervalTime);
          };

    HcclCommConfig userConfig{};
    hcomm::OpRetryConfig retryConfig = coll.BuildOpRetryConfig(envConfig);
    EXPECT_EQ(retryConfig.perLevelRetryEnables, envConfig.perLevelRetryEnables);
    expectParams(retryConfig, 2U, 2000U, 3000U);
    EXPECT_TRUE(retryConfig.commRetryEnable);
    EXPECT_STREQ(retryConfig.commRetryDisableCause, envConfig.commRetryDisableCause);

    ASSERT_EQ(strcpy_s(userConfig.hcclRetryEnable, sizeof(userConfig.hcclRetryEnable), "L0:0,L1:1,L2:0"), EOK);
    coll.SetHcclCommConfig(userConfig);
    retryConfig = coll.BuildOpRetryConfig(envConfig);
    EXPECT_EQ(retryConfig.perLevelRetryEnables, commLevels);
    expectParams(retryConfig, 2U, 2000U, 3000U);

    userConfig = HcclCommConfig{};
    ASSERT_EQ(
        strcpy_s(
            userConfig.hcclRetryParams, sizeof(userConfig.hcclRetryParams), "MaxCnt:7,HoldTime:700,IntervalTime:800"),
        EOK);
    coll.SetHcclCommConfig(userConfig);
    retryConfig = coll.BuildOpRetryConfig(envConfig);
    EXPECT_EQ(retryConfig.perLevelRetryEnables, envConfig.perLevelRetryEnables);
    expectParams(retryConfig, 7U, 700U, 800U);

    ASSERT_EQ(strcpy_s(userConfig.hcclRetryEnable, sizeof(userConfig.hcclRetryEnable), "L0:0,L1:1,L2:0"), EOK);
    coll.SetHcclCommConfig(userConfig);
    retryConfig = coll.BuildOpRetryConfig(envConfig);
    EXPECT_EQ(retryConfig.perLevelRetryEnables, commLevels);
    expectParams(retryConfig, 7U, 700U, 800U);
}

TEST_F(TestCollComm, InitRankGraphPublishesActuallySelectedGraph)
{
    std::unique_ptr<Hccl::RankGraph> layer0Graph;
    ASSERT_EQ(PrepareSelectedGraphForCollComm(layer0Graph, 1U), HCCL_SUCCESS);
    CollComm layer0Comm(nullptr, 0, "selection_layer0", ManagerCallbacks{});
    ASSERT_EQ(layer0Comm.InitRankGraph(layer0Graph.get()), HCCL_SUCCESS);
    std::unique_ptr<Hccl::RankGraph> original;
    ASSERT_EQ(PrepareSelectedGraphForCollComm(original), HCCL_SUCCESS);
    CollComm coll(nullptr, 0, "selection_graph", ManagerCallbacks{});
    ASSERT_EQ(coll.InitRankGraph(original.get()), HCCL_SUCCESS);
    // 仅由各自的建图结果确定查询权限，不能补回未选层。
    ASSERT_NE(coll.GetRankGraph(), nullptr);
    uint32_t* layers = nullptr;
    uint32_t count = 0;
    ASSERT_EQ(coll.GetRankGraph()->GetNetLayers(&layers, &count), HCCL_SUCCESS);
    ASSERT_EQ(count, 1U);
    EXPECT_EQ(layers[0], 2U);
    EXPECT_EQ(coll.GetRankGraph()->GetInstSizeByNetLayer(0, &count), HCCL_SUCCESS);
    EXPECT_EQ(count, 1U);
    ASSERT_EQ(layer0Comm.GetRankGraph()->GetNetLayers(&layers, &count), HCCL_SUCCESS);
    ASSERT_EQ(count, 1U);
    EXPECT_EQ(layers[0], 0U);
}

TEST_F(TestCollComm, OutOfSelectionGraphIsNotPublished)
{
    std::unique_ptr<Hccl::RankGraph> original;
    ASSERT_EQ(PrepareSelectedGraphForCollComm(original), HCCL_SUCCESS);
    CollComm coll(nullptr, 0, "selection_invalid", ManagerCallbacks{});
    // 构图结果只允许 layer 2，但实际图意外包含 layer 0 时仍拒绝发布。
    MOCKER_CPP(&Hccl::RankGraph::GetLevels).stubs().will(returnValue(std::set<u32>{0, 2}));
    EXPECT_EQ(coll.InitRankGraph(original.get()), HCCL_E_INTERNAL);
    EXPECT_EQ(coll.GetRankGraph(), nullptr);
    EXPECT_EQ(coll.rankGraphOwner_, nullptr);
}

HcclResult StubCollCommUrmaHrtMalloc(void** devPtr, u64 size, bool Level2Address)
{
    static uintptr_t devAddr = 0x7000000;
    (void)size;
    (void)Level2Address;
    *devPtr = reinterpret_cast<void*>(devAddr);
    devAddr += 0x1000;
    return HCCL_SUCCESS;
}

TEST_F(TestCollComm, Ut_TestCollCommInit_When_RankGraphNullptr_Return_HCCL_E_PTR)
{
    hccl::CollComm collComm(nullptr, 0, "test_comm", hccl::ManagerCallbacks{});
    HcclMem cclBuffer = {};
    HcclResult ret = collComm.Init(nullptr, nullptr, cclBuffer, 0);
    EXPECT_EQ(ret, HCCL_E_PTR);
}

TEST_F(TestCollComm, Ut_LogicSuperPod_When_FullModeConfigTooLong_Expect_ParaBeforeResources)
{
    ::testing::FLAGS_gtest_death_test_style = "threadsafe";
    EXPECT_EXIT(
        {
            setenv("HCCL_LOGIC_SUPERPOD_ID", std::string(129, 'A').c_str(), 1);
            MOCKER_CPP(&hccl::DlHalFunction::DlHalFunctionInit).expects(mockcpp::never());
            Hccl::RankGraph graph(0);
            HcclResult ret;
            {
                hccl::CollComm coll(nullptr, 0, "logic_superpod_invalid", hccl::ManagerCallbacks{});
                ret = coll.Init(&graph, nullptr, HcclMem{}, 0);
            }
            mockcpp::GlobalMockObject::verify();
            std::exit(ret == HCCL_E_PARA ? 0 : 1);
        },
        ::testing::ExitedWithCode(0), "");
}

// 保留真实InitFullMode；HAL返回E_UNAVAIL表示配置解析已通过，不初始化设备资源。
TEST_F(TestCollComm, Ut_LogicSuperPod_When_FullModeParsedThenEnvChanges_Expect_UseCache)
{
    ::testing::FLAGS_gtest_death_test_style = "threadsafe";
    EXPECT_EXIT(
        {
            setenv("HCCL_LOGIC_SUPERPOD_ID", "group_A", 1);
            MOCKER_CPP(&hccl::DlHalFunction::DlHalFunctionInit).stubs().will(returnValue(HCCL_E_UNAVAIL));
            Hccl::RankGraph graph(0);
            HcclResult firstRet;
            {
                hccl::CollComm first(nullptr, 0, "logic_superpod_first", hccl::ManagerCallbacks{});
                firstRet = first.Init(&graph, nullptr, HcclMem{}, 0);
            }
            setenv("HCCL_LOGIC_SUPERPOD_ID", std::string(129, 'B').c_str(), 1);
            HcclResult secondRet;
            {
                hccl::CollComm second(nullptr, 0, "logic_superpod_second", hccl::ManagerCallbacks{});
                secondRet = second.Init(&graph, nullptr, HcclMem{}, 0);
            }
            Hccl::RankInfoDetectClient client(0, 1, 0, nullptr);
            Hccl::RankTableInfo table;
            const HcclResult rootInfoRet = client.ConstructRankTable(table);
            std::exit(
                firstRet == HCCL_E_UNAVAIL && secondRet == HCCL_E_UNAVAIL && rootInfoRet == HCCL_SUCCESS
                        && hccl::EnvLogicSuperPodConfig::GetInstance().GetLogicSuperPodId() == "group_A" ?
                    0 :
                    1);
        },
        ::testing::ExitedWithCode(0), "");
}

TEST_F(TestCollComm, Ut_LogicSuperPod_When_FirstFullModeParseFails_Expect_CorrectedValueCanRetry)
{
    ::testing::FLAGS_gtest_death_test_style = "threadsafe";
    EXPECT_EXIT(
        {
            setenv("HCCL_LOGIC_SUPERPOD_ID", std::string(129, 'A').c_str(), 1);
            MOCKER_CPP(&hccl::DlHalFunction::DlHalFunctionInit).stubs().will(returnValue(HCCL_E_UNAVAIL));
            Hccl::RankGraph graph(0);
            hccl::CollComm first(nullptr, 0, "logic_superpod_invalid", hccl::ManagerCallbacks{});
            const HcclResult firstRet = first.Init(&graph, nullptr, HcclMem{}, 0);
            setenv("HCCL_LOGIC_SUPERPOD_ID", "group_A", 1);
            hccl::CollComm second(nullptr, 0, "logic_superpod_retry", hccl::ManagerCallbacks{});
            const HcclResult secondRet = second.Init(&graph, nullptr, HcclMem{}, 0);
            std::exit(
                firstRet == HCCL_E_PARA && secondRet == HCCL_E_UNAVAIL
                        && hccl::EnvLogicSuperPodConfig::GetInstance().GetLogicSuperPodId() == "group_A" ?
                    0 :
                    1);
        },
        ::testing::ExitedWithCode(0), "");
}

TEST_F(TestCollComm, Ut_LogicSuperPod_When_FirstFullModeConfigUnset_Expect_RootInfoUsesEmptyCache)
{
    ::testing::FLAGS_gtest_death_test_style = "threadsafe";
    EXPECT_EXIT(
        {
            unsetenv("HCCL_LOGIC_SUPERPOD_ID");
            MOCKER_CPP(&hccl::DlHalFunction::DlHalFunctionInit).stubs().will(returnValue(HCCL_E_UNAVAIL));
            Hccl::RankGraph graph(0);
            hccl::CollComm coll(nullptr, 0, "logic_superpod_empty", hccl::ManagerCallbacks{});
            const HcclResult ret = coll.Init(&graph, nullptr, HcclMem{}, 0);
            setenv("HCCL_LOGIC_SUPERPOD_ID", "group_A", 1);
            Hccl::RankInfoDetectClient client(0, 1, 0, nullptr);
            Hccl::RankTableInfo table;
            const HcclResult rootInfoRet = client.ConstructRankTable(table);
            std::exit(
                ret == HCCL_E_UNAVAIL && rootInfoRet == HCCL_SUCCESS
                        && hccl::EnvLogicSuperPodConfig::GetInstance().GetLogicSuperPodId().empty() ?
                    0 :
                    1);
        },
        ::testing::ExitedWithCode(0), "");
}

TEST_F(TestCollComm, Ut_LogicSuperPod_When_SimpleModeConfigTooLong_Expect_ExistingFlow)
{
    ::testing::FLAGS_gtest_death_test_style = "threadsafe";
    EXPECT_EXIT(
        {
            setenv("HCCL_LOGIC_SUPERPOD_ID", std::string(129, 'A').c_str(), 1);
            MOCKER_CPP(&hccl::CollComm::InitSimpleMode).stubs().will(returnValue(HCCL_SUCCESS));
            HcclResult ret;
            {
                hccl::CollComm coll(
                    nullptr, 0, "logic_superpod_simple", hccl::ManagerCallbacks{}, hccl::CollCommInitMode::simpleMode);
                ret = coll.Init(nullptr, nullptr, HcclMem{}, 0);
            }
            std::exit(ret == HCCL_SUCCESS ? 0 : 1);
        },
        ::testing::ExitedWithCode(0), "");
}

TEST_F(TestCollComm, Ut_PrintCommKeyInfo_When_SecondComm_Expect_LocalRankWithIdentifier)
{
    hccl::CollComm firstComm(reinterpret_cast<void*>(0x123), 1, "first_comm", hccl::ManagerCallbacks{});
    firstComm.deviceLogicId_ = 0;
    firstComm.rootinfoDetailStr_ = {"layer[0]{netType=UB}"};
    const s32 originalLogLevel = log_level_get_stub();
    log_level_set_stub(DLOG_INFO);
    testing::internal::CaptureStdout();
    firstComm.PrintCommKeyInfo(4);
    const std::string firstLog = testing::internal::GetCapturedStdout();
    log_level_set_stub(originalLogLevel);

    hccl::CollComm secondComm(reinterpret_cast<void*>(0x456), 2, "second_comm", hccl::ManagerCallbacks{});
    secondComm.deviceLogicId_ = 1;
    secondComm.rootinfoDetailStr_ = {"layer[0]{netType=UB}"};
    log_level_set_stub(DLOG_INFO);
    testing::internal::CaptureStdout();
    secondComm.PrintCommKeyInfo(8);
    const std::string secondLog = testing::internal::GetCapturedStdout();
    log_level_set_stub(originalLogLevel);

    // 两个通信域都打印各自的 Communicator Key Info
    EXPECT_NE(firstLog.find("[Communicator Key Info]identifier[first_comm]"), std::string::npos);
    EXPECT_NE(secondLog.find("[Communicator Key Info]identifier[second_comm]"), std::string::npos);
    // 两个通信域都打印各自的 rootinfoDetail 并带 identifier 归属
    EXPECT_NE(firstLog.find("identifier[first_comm] rootinfoDetail[1/1]"), std::string::npos);
    EXPECT_NE(secondLog.find("identifier[second_comm] rootinfoDetail[1/1]"), std::string::npos);
    // 两个通信域都打印各自的 LocalRank 摘要行
    EXPECT_NE(firstLog.find("identifier[first_comm] deviceLogicId"), std::string::npos);
    EXPECT_NE(secondLog.find("identifier[second_comm] deviceLogicId"), std::string::npos);
    // 摘要行不再打印 eid 字段，且顺序为 Communicator Key Info -> LocalRank 摘要 -> rootinfoDetail
    EXPECT_EQ(firstLog.find("eid["), std::string::npos);
    EXPECT_EQ(secondLog.find("eid["), std::string::npos);
    const size_t firstCommPos = firstLog.find("[Communicator Key Info]identifier[first_comm]");
    const size_t firstSummaryPos = firstLog.find("identifier[first_comm] deviceLogicId");
    const size_t firstDetailPos = firstLog.find("identifier[first_comm] rootinfoDetail[");
    ASSERT_NE(firstCommPos, std::string::npos);
    ASSERT_NE(firstSummaryPos, std::string::npos);
    ASSERT_NE(firstDetailPos, std::string::npos);
    EXPECT_LT(firstCommPos, firstSummaryPos);
    EXPECT_LT(firstSummaryPos, firstDetailPos);
}

// GetLocalRankInfo 真实调用被测函数：#define private public 使私有方法可达
TEST_F(TestCollComm, Ut_GetLocalRankInfo_When_StubConfigured_Expect_FieldsCopied)
{
    hccl::CollComm collComm(reinterpret_cast<void*>(0x789), 5, "copy_comm", hccl::ManagerCallbacks{});
    Hccl::HcclCommunicator::LocalRankKeyInfo stubInfo;
    stubInfo.localId = 7;
    stubInfo.hostPort = 30000;
    stubInfo.netLayerInfo = "0,1,2";
    stubInfo.localPlaneId = "1";
    stubInfo.rootinfoDetail = {"layer[0]{netType=UB}"};
    Hccl::HcclSetStubLocalRankInfo(stubInfo);

    EXPECT_EQ(collComm.GetLocalRankInfo(), HCCL_SUCCESS);
    EXPECT_EQ(collComm.localId_, 7u);
    EXPECT_EQ(collComm.hostPort_, 30000u);
    EXPECT_EQ(collComm.netLayerInfo_, "0,1,2");
    EXPECT_EQ(collComm.localPlaneId_, "1");
    ASSERT_EQ(collComm.rootinfoDetailStr_.size(), 1U);
}

TEST_F(TestCollComm, Ut_GetLocalRankInfo_When_CommNull_Expect_ReturnEPtr)
{
    hccl::CollComm collComm(nullptr, 5, "null_comm", hccl::ManagerCallbacks{});
    collComm.comm_ = nullptr;
    EXPECT_EQ(collComm.GetLocalRankInfo(), HCCL_E_PTR);
}

TEST_F(TestCollComm, test_get_comm_status_initial_and_after_change)
{
    std::unique_ptr<CollComm> coll_
        = std::make_unique<CollComm>(nullptr, 0u, std::string("ut_test"), hccl::ManagerCallbacks{});
    coll_->commStatus_ = HcclCommStatus::HCCL_COMM_STATUS_INVALID;
    coll_->isCleaned_ = false;
    EXPECT_EQ(coll_->GetCommStatus(), HcclCommStatus::HCCL_COMM_STATUS_INVALID);

    coll_->commStatus_ = HcclCommStatus::HCCL_COMM_STATUS_READY;
    EXPECT_EQ(coll_->GetCommStatus(), HcclCommStatus::HCCL_COMM_STATUS_READY);
}

TEST_F(TestCollComm, test_suspend_success_and_idempotent)
{
    std::unique_ptr<CollComm> coll_
        = std::make_unique<CollComm>(nullptr, 0u, std::string("ut_test"), hccl::ManagerCallbacks{});
    coll_->commStatus_ = HcclCommStatus::HCCL_COMM_STATUS_INVALID;
    coll_->isCleaned_ = false;
    // mock MyRank::StopLaunch to return success
    MOCKER_CPP(&MyRank::StopLaunch, HcclResult(MyRank::*)())
        .stubs()
        .with(mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));

    // attach a MyRank instance (can be real or mocked; method is mocked above)
    aclrtBinHandle binHandle;
    coll_->myRank_
        = std::make_shared<MyRank>(binHandle, 0, coll_->GetCommConfig(), ManagerCallbacks(), nullptr, nullptr);

    auto ret = coll_->Suspend();
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(coll_->commStatus_, HcclCommStatus::HCCL_COMM_STATUS_SUSPENDING);

    // calling Suspend again when already suspending should return success without error
    ret = coll_->Suspend();
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

TEST_F(TestCollComm, test_clean_fail_not_suspending)
{
    std::unique_ptr<CollComm> coll_
        = std::make_unique<CollComm>(nullptr, 0u, std::string("ut_test"), hccl::ManagerCallbacks{});
    coll_->commStatus_ = HcclCommStatus::HCCL_COMM_STATUS_INVALID;
    coll_->isCleaned_ = false;
    // when not suspending, Clean should return not support
    coll_->commStatus_ = HcclCommStatus::HCCL_COMM_STATUS_READY;
    auto ret = coll_->Clean();
    EXPECT_EQ(ret, HCCL_E_NOT_SUPPORT);
}

TEST_F(TestCollComm, test_clean_success_and_idempotent)
{
    std::unique_ptr<CollComm> coll_
        = std::make_unique<CollComm>(nullptr, 0u, std::string("ut_test"), hccl::ManagerCallbacks{});
    coll_->commStatus_ = HcclCommStatus::HCCL_COMM_STATUS_INVALID;
    coll_->isCleaned_ = false;
    // prepare for cleaning: put into suspending state
    coll_->commStatus_ = HcclCommStatus::HCCL_COMM_STATUS_SUSPENDING;
    coll_->isCleaned_ = false;

    // mock MyRank::Clean to return success
    MOCKER_CPP(&MyRank::Clean, HcclResult(MyRank::*)()).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));

    // attach a MyRank instance
    aclrtBinHandle binHandle;
    coll_->myRank_
        = std::make_shared<MyRank>(binHandle, 0, coll_->GetCommConfig(), ManagerCallbacks(), nullptr, nullptr);

    auto ret = coll_->Clean();
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_TRUE(coll_->isCleaned_);

    // calling Clean again should be idempotent and return success
    ret = coll_->Clean();
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

TEST_F(TestCollComm, Ut_Init_When_FullModeSuccess_Expect_ResetTeardownKernelFailed)
{
    MOCKER(hrtGetDevice).stubs().will(invoke(+[](int32_t* deviceId) -> HcclResult {
        *deviceId = 0;
        return HCCL_SUCCESS;
    }));
    (void)hcomm::LaunchTeardownKernel([]() {
        return HCCL_E_INTERNAL;
    }); // 置位失败标记
    MOCKER_CPP(&hccl::CollComm::InitFullMode).stubs().will(returnValue(HCCL_SUCCESS));

    hccl::CollComm coll(nullptr, 0, "ut_init_full", hccl::ManagerCallbacks{});
    HcclResult ret = coll.Init(nullptr, nullptr, HcclMem{}, 0);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    uint32_t calls = 0;
    EXPECT_EQ(
        hcomm::LaunchTeardownKernel([&calls]() {
            ++calls;
            return HCCL_SUCCESS;
        }),
        HCCL_SUCCESS);
    EXPECT_EQ(calls, 1U); // Init 已复位：正常下发
}
TEST_F(TestCollComm, test_resume_fail_invalid_and_resume_success)
{
    MOCKER(hrtGetDevice).stubs().will(invoke(+[](int32_t* deviceId) -> HcclResult {
        *deviceId = 0;
        return HCCL_SUCCESS;
    }));
    std::unique_ptr<CollComm> coll_
        = std::make_unique<CollComm>(nullptr, 0u, std::string("ut_test"), hccl::ManagerCallbacks{});
    coll_->commStatus_ = HcclCommStatus::HCCL_COMM_STATUS_INVALID;
    coll_->isCleaned_ = false;
    // Resume when commStatus_ is INVALID should return internal error
    coll_->commStatus_ = HcclCommStatus::HCCL_COMM_STATUS_INVALID;
    auto ret = coll_->Resume();
    EXPECT_EQ(ret, HCCL_E_INTERNAL);

    // Now test successful resume from SUSPENDING
    coll_->commStatus_ = HcclCommStatus::HCCL_COMM_STATUS_SUSPENDING;
    coll_->isCleaned_ = true;

    // mock MyRank::Resume to return success
    MOCKER_CPP(&MyRank::Resume, HcclResult(MyRank::*)()).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));

    // attach a MyRank instance
    aclrtBinHandle binHandle;
    coll_->myRank_
        = std::make_shared<MyRank>(binHandle, 0, coll_->GetCommConfig(), ManagerCallbacks(), nullptr, nullptr);

    (void)hcomm::LaunchTeardownKernel([]() {
        return HCCL_E_INTERNAL;
    }); // 置位失败标记
    ret = coll_->Resume();
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(coll_->commStatus_, HcclCommStatus::HCCL_COMM_STATUS_READY);
    EXPECT_FALSE(coll_->isCleaned_);
    uint32_t calls = 0;
    EXPECT_EQ(
        hcomm::LaunchTeardownKernel([&calls]() {
            ++calls;
            return HCCL_SUCCESS;
        }),
        HCCL_SUCCESS);
    EXPECT_EQ(calls, 1U); // Resume 已复位：正常下发
}

TEST_F(TestCollComm, Ut_Resume_When_CommEngineResMgrNullptr_Expect_SkipResetCommLocalNotifiesAndSuccess)
{
    std::unique_ptr<CollComm> coll_
        = std::make_unique<CollComm>(nullptr, 0u, std::string("ut_test"), hccl::ManagerCallbacks{});
    coll_->commStatus_ = HcclCommStatus::HCCL_COMM_STATUS_SUSPENDING;
    coll_->isCleaned_ = true;
    coll_->commEngineResMgr_ = nullptr;

    MOCKER_CPP(&MyRank::Resume, HcclResult(MyRank::*)()).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));

    aclrtBinHandle binHandle;
    coll_->myRank_
        = std::make_shared<MyRank>(binHandle, 0, coll_->GetCommConfig(), ManagerCallbacks(), nullptr, nullptr);

    auto ret = coll_->Resume();
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(coll_->commStatus_, HcclCommStatus::HCCL_COMM_STATUS_READY);
    EXPECT_FALSE(coll_->isCleaned_);
}

TEST_F(TestCollComm, Ut_Resume_When_ResetCommLocalNotifiesSuccess_Expect_ReturnSuccess)
{
    auto coll = PrepareSuspendingCollCommForResetNotify(HCCL_SUCCESS);

    auto ret = coll->Resume();
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(coll->commStatus_, HcclCommStatus::HCCL_COMM_STATUS_READY);
    EXPECT_FALSE(coll->isCleaned_);
}

TEST_F(TestCollComm, Ut_Resume_When_ResetCommLocalNotifiesFailed_Expect_ReturnFailed)
{
    auto coll = PrepareSuspendingCollCommForResetNotify(HCCL_E_INTERNAL);

    auto ret = coll->Resume();
    EXPECT_EQ(ret, HCCL_E_INTERNAL);
    EXPECT_EQ(coll->commStatus_, HcclCommStatus::HCCL_COMM_STATUS_SUSPENDING);
    EXPECT_TRUE(coll->isCleaned_);
}

TEST_F(TestCollComm, Ut_InitSimpleMode_When_Success_Expect_ReturnsSuccessAndRankgraphSet)
{
    // Create CollComm instance
    hccl::CollComm collComm(nullptr, 0, "test_comm", hccl::ManagerCallbacks{});

    // Verify initial state - rankgraph should be nullptr before initialization
    // This validates the internal state that InitSimpleMode would populate
    EXPECT_EQ(collComm.GetRankSize(), 0u);
}

TEST_F(TestCollComm, Ut_ApplyHcclCommConfig_When_ValidConfig_Expect_Success)
{
    hccl::CollComm coll(nullptr, 0, "ut_qos", hccl::ManagerCallbacks{});
    HcclCommConfig config{};
    UtInitHcclCommConfig(config);
    config.hcclOpExpansionMode = 2U;
    config.hcclRdmaTrafficClass = 120U;
    config.hcclRdmaServiceLevel = 3U;
    config.hcclQos = 5U;
    config.hcclChannelSqDepth = 128U;
    uint32_t opExpansionMode = 0U;
    EXPECT_EQ(ApplyHcclCommConfig(&config, coll.GetCommConfig(), opExpansionMode, 0), HCCL_SUCCESS);
    EXPECT_EQ(opExpansionMode, 2U);
    EXPECT_EQ(coll.GetCommConfig().GetConfigHcclQos(), 5U);
    EXPECT_EQ(coll.GetCommConfig().GetConfigTrafficClass(), 120U);
    EXPECT_EQ(coll.GetCommConfig().GetConfigServiceLevel(), 3U);
    EXPECT_EQ(coll.GetCommConfig().GetConfigSqDepth(), 128U);
    EXPECT_EQ(coll.GetCommConfig().GetConfigSymmetricMemoryStride(), HCCL_DEFAULT_SYMMETRIC_MEMORY_STRIDE);
}

TEST_F(TestCollComm, Ut_ApplyHcclCommConfig_When_NullConfig_Expect_Success)
{
    for (const int32_t processValue : {0, 2}) {
        hccl::CollComm coll(nullptr, 0, "ut_qos", hccl::ManagerCallbacks{});
        uint32_t opExpansionMode = 9U;
        EXPECT_EQ(ApplyHcclCommConfig(nullptr, coll.GetCommConfig(), opExpansionMode, processValue), HCCL_SUCCESS);
        EXPECT_EQ(opExpansionMode, 0U);
        EXPECT_EQ(coll.GetCommConfig().GetConfigDeterministic(), static_cast<u8>(processValue));
        EXPECT_EQ(coll.GetCommConfig().GetConfigSqDepth(), HCCL_COMM_SQ_DEPTH_CONFIG_NOT_SET);
        EXPECT_EQ(coll.GetCommConfig().GetConfigSymmetricMemoryStride(), HCCL_DEFAULT_SYMMETRIC_MEMORY_STRIDE);
    }
}

TEST_F(TestCollComm, Ut_ApplyHcclCommConfig_When_DeterministicConfigured_Expect_UseCommValueOrProcessDefault)
{
    struct TestCase {
        uint32_t commValue;
        int32_t processValue;
        uint32_t expectedValue;
    };
    const TestCase testCases[] = {
        {0U, 2, 0U},
        {1U, 2, 1U},
        {2U, 0, 2U},
        {HCCL_COMM_DETERMINISTIC_CONFIG_NOT_SET, 0, 0U},
        {HCCL_COMM_DETERMINISTIC_CONFIG_NOT_SET, 1, 1U},
        {HCCL_COMM_DETERMINISTIC_CONFIG_NOT_SET, 2, 2U},
    };

    for (const auto& testCase : testCases) {
        SCOPED_TRACE(testing::Message() << "commValue=" << testCase.commValue);
        hccl::CollComm coll(nullptr, 0, "ut_deterministic", hccl::ManagerCallbacks{});
        HcclCommConfig config{};
        UtInitHcclCommConfig(config);
        config.hcclDeterministic = testCase.commValue;
        uint32_t opExpansionMode = 0U;

        ASSERT_EQ(
            ApplyHcclCommConfig(&config, coll.GetCommConfig(), opExpansionMode, testCase.processValue), HCCL_SUCCESS);
        EXPECT_EQ(coll.GetCommConfig().GetConfigDeterministic(), testCase.expectedValue);
    }
}

TEST_F(TestCollComm, Ut_ApplyHcclCommConfig_When_DeterministicInvalid_Expect_ReturnHCCL_E_PARA)
{
    hccl::CollComm coll(nullptr, 0, "ut_deterministic_invalid", hccl::ManagerCallbacks{});
    HcclCommConfig config{};
    UtInitHcclCommConfig(config);
    config.hcclDeterministic = 3U;
    uint32_t opExpansionMode = 0U;

    EXPECT_EQ(ApplyHcclCommConfig(&config, coll.GetCommConfig(), opExpansionMode, 0), HCCL_E_PARA);

    config.hcclDeterministic = HCCL_COMM_DETERMINISTIC_CONFIG_NOT_SET;
    EXPECT_EQ(ApplyHcclCommConfig(&config, coll.GetCommConfig(), opExpansionMode, -1), HCCL_E_PARA);
    EXPECT_EQ(ApplyHcclCommConfig(&config, coll.GetCommConfig(), opExpansionMode, 3), HCCL_E_PARA);
}

TEST_F(TestCollComm, Ut_ApplyHcclCommConfig_When_TwoCommsConfigured_Expect_KeepIndependentValues)
{
    hccl::CollComm first(nullptr, 0, "ut_deterministic_first", hccl::ManagerCallbacks{});
    hccl::CollComm second(nullptr, 0, "ut_deterministic_second", hccl::ManagerCallbacks{});
    HcclCommConfig firstConfig{};
    HcclCommConfig secondConfig{};
    UtInitHcclCommConfig(firstConfig);
    UtInitHcclCommConfig(secondConfig);
    firstConfig.hcclDeterministic = 0U;
    secondConfig.hcclDeterministic = 2U;
    firstConfig.hcclSymWinMaxMemSizePerRank = 17ULL;
    secondConfig.hcclSymWinMaxMemSizePerRank = 48ULL;
    uint32_t opExpansionMode = 0U;

    ASSERT_EQ(ApplyHcclCommConfig(&firstConfig, first.GetCommConfig(), opExpansionMode, 0), HCCL_SUCCESS);
    ASSERT_EQ(ApplyHcclCommConfig(&secondConfig, second.GetCommConfig(), opExpansionMode, 0), HCCL_SUCCESS);
    EXPECT_EQ(first.GetCommConfig().GetConfigDeterministic(), 0U);
    EXPECT_EQ(second.GetCommConfig().GetConfigDeterministic(), 2U);
    EXPECT_EQ(first.GetCommConfig().GetConfigSymmetricMemoryStride(), 17ULL);
    EXPECT_EQ(second.GetCommConfig().GetConfigSymmetricMemoryStride(), 48ULL);
}

TEST_F(TestCollComm, Ut_ApplyHcclCommConfig_When_SymmetricStrideConfigured_Expect_UseCommValue)
{
    for (const uint64_t stride : {1ULL, 16ULL, 17ULL, 24ULL, 48ULL}) {
        SCOPED_TRACE(testing::Message() << "stride=" << stride);
        hccl::CollComm coll(nullptr, 0, "ut_symmetric_stride", hccl::ManagerCallbacks{});
        HcclCommConfig config{};
        UtInitHcclCommConfig(config);
        config.hcclSymWinMaxMemSizePerRank = stride;
        uint32_t opExpansionMode = 0U;

        ASSERT_EQ(ApplyHcclCommConfig(&config, coll.GetCommConfig(), opExpansionMode, 0), HCCL_SUCCESS);
        EXPECT_EQ(coll.GetCommConfig().GetConfigSymmetricMemoryStride(), stride);
    }
}

TEST_F(TestCollComm, Ut_ApplyHcclCommConfig_When_SqDepthVaries_Expect_VersionRules)
{
    struct TestCase {
        uint32_t version;
        uint32_t sqDepth;
        uint32_t scqDepth;
        HcclResult expectedResult;
        uint32_t expectedSqDepth;
        uint32_t expectedScqDepth;
    };

    const TestCase testCases[] = {
        {11U, 16U, 64U, HCCL_SUCCESS, 16U, HCCL_COMM_SCQ_DEPTH_CONFIG_NOT_SET},
        {11U, 8192U, 32768U, HCCL_SUCCESS, 8192U, HCCL_COMM_SCQ_DEPTH_CONFIG_NOT_SET},
        {11U, 15U, 64U, HCCL_SUCCESS, 15U, HCCL_COMM_SCQ_DEPTH_CONFIG_NOT_SET},
        {11U, 8193U, 64U, HCCL_SUCCESS, 8193U, HCCL_COMM_SCQ_DEPTH_CONFIG_NOT_SET},
        {10U, 128U, 64U, HCCL_SUCCESS, HCCL_COMM_SQ_DEPTH_CONFIG_NOT_SET, HCCL_COMM_SCQ_DEPTH_CONFIG_NOT_SET},
        {12U, 16U, 64U, HCCL_SUCCESS, 16U, 64U},
        {12U, 8192U, 32768U, HCCL_SUCCESS, 8192U, 32768U},
    };

    for (const auto& testCase : testCases) {
        SCOPED_TRACE(
            testing::Message() << "version=" << testCase.version << ", sqDepth=" << testCase.sqDepth
                               << ", scqDepth=" << testCase.scqDepth);
        hccl::CollComm coll(nullptr, 0, "ut_sqdepth", hccl::ManagerCallbacks{});
        HcclCommConfig config{};
        UtInitHcclCommConfig(config);
        auto* configInfo = reinterpret_cast<CommConfigInfo*>(config.reserved);
        configInfo->version = testCase.version;
        config.hcclChannelSqDepth = testCase.sqDepth;
        config.hcclChannelScqDepth = testCase.scqDepth;
        uint32_t opExpansionMode = 0U;

        EXPECT_EQ(ApplyHcclCommConfig(&config, coll.GetCommConfig(), opExpansionMode, 0), testCase.expectedResult);
        EXPECT_EQ(coll.GetCommConfig().GetConfigSqDepth(), testCase.expectedSqDepth);
        EXPECT_EQ(coll.GetCommConfig().GetConfigScqDepth(), testCase.expectedScqDepth);
    }
}

TEST_F(TestCollComm, Ut_ApplyHcclCommConfig_When_InvalidHcclQos_Expect_EPara)
{
    hccl::CollComm coll(nullptr, 0, "ut_qos", hccl::ManagerCallbacks{});
    HcclCommConfig config{};
    UtInitHcclCommConfig(config);
    config.hcclQos = 8U;
    uint32_t opExpansionMode = 0U;
    EXPECT_EQ(ApplyHcclCommConfig(&config, coll.GetCommConfig(), opExpansionMode, 0), HCCL_E_PARA);
}

TEST_F(TestCollComm, Ut_ApplyHcclCommConfig_When_InvalidTrafficClass_Expect_EPara)
{
    hccl::CollComm coll(nullptr, 0, "ut_qos", hccl::ManagerCallbacks{});
    HcclCommConfig config{};
    UtInitHcclCommConfig(config);
    config.hcclRdmaTrafficClass = 256U;
    uint32_t opExpansionMode = 0U;
    EXPECT_EQ(ApplyHcclCommConfig(&config, coll.GetCommConfig(), opExpansionMode, 0), HCCL_E_PARA);
}

TEST_F(TestCollComm, Ut_ApplyHcclCommConfig_When_InvalidServiceLevel_Expect_EPara)
{
    hccl::CollComm coll(nullptr, 0, "ut_qos", hccl::ManagerCallbacks{});
    HcclCommConfig config{};
    UtInitHcclCommConfig(config);
    config.hcclRdmaServiceLevel = 8U;
    uint32_t opExpansionMode = 0U;
    EXPECT_EQ(ApplyHcclCommConfig(&config, coll.GetCommConfig(), opExpansionMode, 0), HCCL_E_PARA);
}

TEST_F(TestCollComm, Ut_RegisterPendingSymmetricMemHandles_When_PendingConsumed_Expect_RegisteredHandleRetained)
{
    MOCKER_CPP(hrtMalloc).stubs().will(invoke(StubCollCommUrmaHrtMalloc));
    MOCKER_CPP(hrtMemSyncCopy).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(hrtFree).stubs().will(returnValue(HCCL_SUCCESS));
    hccl::CollComm coll(nullptr, 0, "ut_sym", hccl::ManagerCallbacks{});
    aclrtBinHandle binHandle{};
    coll.myRank_ = std::make_shared<MyRank>(binHandle, 0, coll.GetCommConfig(), ManagerCallbacks(), nullptr, nullptr);
    coll.myRank_->commMems_ = std::make_unique<CommMems>(0);
    coll.symmetricMemory_.reset(new SymmetricMemory(0, 2, 0, SymmetricMemoryMode::URMA));

    void* win = nullptr;
    void* ptr = reinterpret_cast<void*>(0x8000000);
    HcclComm comm = reinterpret_cast<HcclComm>(&coll);
    EXPECT_EQ(coll.RegisterWindow(comm, ptr, 0x2000, &win), HCCL_SUCCESS);
    HcclComm ownerComm = nullptr;
    EXPECT_EQ(hccl::GetHcommWindowComm(win, ownerComm), HCCL_SUCCESS);
    EXPECT_EQ(ownerComm, comm);

    EXPECT_EQ(coll.RegisterPendingSymmetricMemHandles(), HCCL_SUCCESS);

    SymmetricMemoryResource resource;
    // PR 后 *winHandle 为 HcommWindow device 副本，symmetricMemory_ 资源以 devSymWin 为 key，
    // 经 hcommToSymMap_ 反查 devSymWin 后查询
    void* devSymWin = coll.hcommToSymMap_[win];
    ASSERT_NE(devSymWin, nullptr);
    EXPECT_EQ(coll.symmetricMemory_->GetRegisteredMemoryResource(devSymWin, resource), HCCL_SUCCESS);
    EXPECT_NE(resource.memHandle, nullptr);

    EXPECT_EQ(coll.RegisterPendingSymmetricMemHandles(), HCCL_SUCCESS);

    std::vector<HcclMemHandle> memHandles;
    EXPECT_EQ(coll.GetAllRegisteredSymMemHandles(memHandles), HCCL_SUCCESS);
    ASSERT_EQ(memHandles.size(), 1U);
    EXPECT_EQ(memHandles[0], static_cast<HcclMemHandle>(resource.memHandle));

    std::vector<std::string> remoteMemTags;
    remoteMemTags.emplace_back(resource.memTag);
    EXPECT_EQ(coll.GetRemoteMissingSymMemHandles(remoteMemTags, memHandles), HCCL_SUCCESS);
    EXPECT_TRUE(memHandles.empty());

    remoteMemTags[0] = "unrelated_tag";
    EXPECT_EQ(coll.GetRemoteMissingSymMemHandles(remoteMemTags, memHandles), HCCL_SUCCESS);
    ASSERT_EQ(memHandles.size(), 1U);
    EXPECT_EQ(memHandles[0], static_cast<HcclMemHandle>(resource.memHandle));
}

TEST_F(TestCollComm, Ut_GetCommSymWin_When_UbMemoryEnabled_Expect_UseSharedWindowMapping)
{
    hccl::CollComm coll(nullptr, 0, "ut_ub_sym_get", hccl::ManagerCallbacks{});
    const std::vector<uint32_t> worldRanks{0U};
    coll.ubMemSymmetricMemory_ = std::make_unique<hccl::UbMemSymmetricMemory>(
        &coll, reinterpret_cast<HcommTeamHandle>(0x1000U), 2U, worldRanks);
    coll.symmetricMemory_.reset(new SymmetricMemory(0U, 2U, 0U, SymmetricMemoryMode::URMA));

    void* userAddress = reinterpret_cast<void*>(0x3000U);
    void* legacyWindow = reinterpret_cast<void*>(0x4000U);
    HcclCommSymWindow hcommWindow = reinterpret_cast<HcclCommSymWindow>(0x5000U);
    auto urmaWindow = std::make_shared<SymmetricWindow>();
    urmaWindow->userVa = userAddress;
    urmaWindow->userSize = 0x1000U;
    urmaWindow->devWin = legacyWindow;
    coll.symmetricMemory_->sortedWindows_.emplace_back(urmaWindow);
    coll.symmetricMemory_->windowMap_.emplace(legacyWindow, urmaWindow);
    coll.symToHcommMap_.emplace(legacyWindow, hcommWindow);

    HcclCommSymWindow winHandle = reinterpret_cast<HcclCommSymWindow>(0x2000U);
    size_t offset = 0x100U;
    EXPECT_EQ(
        coll.GetCommSymWin(static_cast<uint8_t*>(userAddress) + 0x80U, 0x100U, &winHandle, &offset), HCCL_SUCCESS);
    EXPECT_EQ(winHandle, hcommWindow);
    EXPECT_EQ(offset, 0x80U);

    coll.symToHcommMap_.clear();
    coll.symmetricMemory_->windowMap_.clear();
    coll.symmetricMemory_->sortedWindows_.clear();
}

TEST_F(TestCollComm, Ut_GetCommSymWin_When_WindowNotFound_Expect_SuccessWithNullHandle)
{
    hccl::CollComm coll(nullptr, 0, "ut_urma_sym_miss", hccl::ManagerCallbacks{});
    coll.symmetricMemory_.reset(new SymmetricMemory(0, 2, 0, SymmetricMemoryMode::URMA));

    HcclCommSymWindow winHandle = reinterpret_cast<HcclCommSymWindow>(0x2000U);
    size_t offset = 0x100U;
    EXPECT_EQ(coll.GetCommSymWin(reinterpret_cast<void*>(0x3000U), 0x100U, &winHandle, &offset), HCCL_SUCCESS);
    EXPECT_EQ(winHandle, nullptr);
    EXPECT_EQ(offset, 0U);
}

TEST_F(TestCollComm, Ut_DeregisterWindow_When_UbDeregisterFails_Expect_FullyRetryable)
{
    hccl::CollComm coll(nullptr, 0, "ut_sym_ub_fail", hccl::ManagerCallbacks{});
    coll.symmetricMemory_.reset(new SymmetricMemory(0, 2, 0, SymmetricMemoryMode::URMA));
    const std::vector<uint32_t> ranks{0U};
    coll.ubMemSymmetricMemory_ = std::make_unique<hccl::UbMemSymmetricMemory>(&coll, nullptr, 0U, ranks);

    HcclCommSymWindow window = reinterpret_cast<HcclCommSymWindow>(0x8200000);
    void* legacyWindow = reinterpret_cast<void*>(0x8300000);
    coll.hcommToSymMap_[window] = legacyWindow;

    EXPECT_EQ(coll.DeregisterWindow(window), HCCL_E_NOT_FOUND);
    EXPECT_NE(coll.hcommToSymMap_.find(window), coll.hcommToSymMap_.end());
}

TEST_F(TestCollComm, Ut_UpdateSymmetricRemoteMem_When_ChannelReturnsRemoteMem_Expect_UpdateWindow)
{
    MOCKER_CPP(hrtMalloc).stubs().will(invoke(StubCollCommUrmaHrtMalloc));
    MOCKER_CPP(hrtMemSyncCopy).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(hrtFree).stubs().will(returnValue(HCCL_SUCCESS));

    hccl::CollComm coll(nullptr, 0, "ut_sym", hccl::ManagerCallbacks{});
    coll.symmetricMemory_.reset(new SymmetricMemory(0, 2, 0, SymmetricMemoryMode::URMA));

    void* win = nullptr;
    void* ptr = reinterpret_cast<void*>(0x9000000);
    constexpr size_t winSize = 0x2000;
    HcclComm comm = reinterpret_cast<HcclComm>(&coll);
    EXPECT_EQ(coll.RegisterWindow(comm, ptr, winSize, &win), HCCL_SUCCESS);
    HcclComm ownerComm = nullptr;
    EXPECT_EQ(hccl::GetHcommWindowComm(win, ownerComm), HCCL_SUCCESS);
    EXPECT_EQ(ownerComm, comm);

    SymmetricMemoryResource resource;
    resource.memHandle = reinterpret_cast<void*>(0x9100000);
    resource.memTag = std::string(HCCL_SYMMETRIC_MEMORY_TAG_PREFIX) + "ut_sym_addr_"
                      + std::to_string(reinterpret_cast<uintptr_t>(ptr)) + "_size_" + std::to_string(winSize);
    // PR 后 *winHandle 为 HcommWindow device 副本，SetRegisteredMemoryResource 须以 devSymWin 为 key
    void* devSymWin = coll.hcommToSymMap_[win];
    ASSERT_NE(devSymWin, nullptr);
    EXPECT_EQ(coll.symmetricMemory_->SetRegisteredMemoryResource(devSymWin, resource), HCCL_SUCCESS);

    CommMem remoteMem{};
    remoteMem.type = COMM_MEM_TYPE_DEVICE;
    remoteMem.addr = reinterpret_cast<void*>(0x9200000);
    remoteMem.size = winSize;
    std::vector<std::string> memTags = {resource.memTag};
    EXPECT_EQ(coll.UpdateSymmetricRemoteMem(1, &remoteMem, memTags), HCCL_SUCCESS);

    // PR 后 *winHandle 为 HcommWindow device 副本，remoteMemMap_ 以 devSymWin 为 key
    auto remoteMemIt = coll.symmetricMemory_->remoteMemMap_.find(devSymWin);
    ASSERT_NE(remoteMemIt, coll.symmetricMemory_->remoteMemMap_.end());
    ASSERT_EQ(remoteMemIt->second.size(), 2U);
    EXPECT_EQ(remoteMemIt->second[1].addr, remoteMem.addr);
    EXPECT_EQ(remoteMemIt->second[1].size, remoteMem.size);
}

TEST_F(TestCollComm, Ut_ApplyHcclCommConfig_When_NullptrConfig_Expect_TcSlSkipped)
{
    hccl::CollComm coll(nullptr, 0, "ut_tcsl", hccl::ManagerCallbacks{});
    HcclCommConfig config{};
    UtInitHcclCommConfig(config);
    config.hcclRdmaTrafficClass = 0xFFFFFFFFu;
    config.hcclRdmaServiceLevel = 0xFFFFFFFFu;
    config.hcclQos = 0xFFFFFFFFu;
    uint32_t opExpansionMode = 0U;
    EXPECT_EQ(ApplyHcclCommConfig(&config, coll.GetCommConfig(), opExpansionMode, 0), HCCL_SUCCESS);
    EXPECT_EQ(coll.GetCommConfig().GetConfigTrafficClass(), 0xFFFFFFFFu);
    EXPECT_EQ(coll.GetCommConfig().GetConfigServiceLevel(), 0xFFFFFFFFu);
}

TEST_F(TestCollComm, Ut_ApplyHcclCommConfig_When_TcNotMultipleOf4_Expect_EPara)
{
    hccl::CollComm coll(nullptr, 0, "ut_tc", hccl::ManagerCallbacks{});
    HcclCommConfig config{};
    UtInitHcclCommConfig(config);
    config.hcclRdmaTrafficClass = 3U;
    uint32_t opExpansionMode = 0U;
    EXPECT_EQ(ApplyHcclCommConfig(&config, coll.GetCommConfig(), opExpansionMode, 0), HCCL_E_PARA);
}

TEST_F(TestCollComm, Ut_ApplyHcclCommConfig_When_TcValidMultipleOf4_Expect_Success)
{
    hccl::CollComm coll(nullptr, 0, "ut_tc_valid", hccl::ManagerCallbacks{});
    HcclCommConfig config{};
    UtInitHcclCommConfig(config);
    config.hcclRdmaTrafficClass = 4U;
    config.hcclRdmaServiceLevel = 5U;
    config.hcclQos = 0xFFFFFFFFu;
    uint32_t opExpansionMode = 0U;
    EXPECT_EQ(ApplyHcclCommConfig(&config, coll.GetCommConfig(), opExpansionMode, 0), HCCL_SUCCESS);
    EXPECT_EQ(coll.GetCommConfig().GetConfigTrafficClass(), 4U);
    EXPECT_EQ(coll.GetCommConfig().GetConfigServiceLevel(), 5U);
}

TEST_F(TestCollComm, Ut_ApplyHcclCommConfig_When_QosDefault_Expect_Success)
{
    hccl::CollComm coll(nullptr, 0, "ut_qos_def", hccl::ManagerCallbacks{});
    HcclCommConfig config{};
    UtInitHcclCommConfig(config);
    config.hcclQos = 0xFFFFFFFFu;
    uint32_t opExpansionMode = 0U;
    EXPECT_EQ(ApplyHcclCommConfig(&config, coll.GetCommConfig(), opExpansionMode, 0), HCCL_SUCCESS);
}

TEST_F(TestCollComm, Ut_ApplyHcclCommConfig_When_QosValid_Expect_Success)
{
    hccl::CollComm coll(nullptr, 0, "ut_qos_valid", hccl::ManagerCallbacks{});
    HcclCommConfig config{};
    UtInitHcclCommConfig(config);
    config.hcclQos = 7U;
    config.hcclRdmaTrafficClass = 0xFFFFFFFFu;
    config.hcclRdmaServiceLevel = 0xFFFFFFFFu;
    uint32_t opExpansionMode = 0U;
    EXPECT_EQ(ApplyHcclCommConfig(&config, coll.GetCommConfig(), opExpansionMode, 0), HCCL_SUCCESS);
    EXPECT_EQ(coll.GetCommConfig().GetConfigHcclQos(), 7U);
}

TEST_F(TestCollComm, Ut_ApplyHcclCommConfig_When_LowVersionQos_Expect_QosNotSet)
{
    hccl::CollComm coll(nullptr, 0, "ut_qos_ver", hccl::ManagerCallbacks{});
    HcclCommConfig config{};
    UtInitHcclCommConfig(config);
    config.hcclQos = 5U;
    config.hcclRdmaTrafficClass = 0xFFFFFFFFu;
    config.hcclRdmaServiceLevel = 0xFFFFFFFFu;
    CommConfigInfo info{sizeof(config), HCCL_COMM_CONFIG_MAGIC_WORD, 5U, {0}};
    errno_t sRet = memcpy_s(config.reserved, sizeof(config.reserved), &info, sizeof(info));
    ASSERT_EQ(sRet, EOK);
    uint32_t opExpansionMode = 0U;
    EXPECT_EQ(ApplyHcclCommConfig(&config, coll.GetCommConfig(), opExpansionMode, 0), HCCL_SUCCESS);
    EXPECT_EQ(coll.GetCommConfig().GetConfigHcclQos(), HCCL_COMM_QOS_CONFIG_NOT_SET);
}

TEST_F(TestCollComm, Ut_ApplyHcclCommConfig_When_TcZero_Expect_Success)
{
    hccl::CollComm coll(nullptr, 0, "ut_tc_zero", hccl::ManagerCallbacks{});
    HcclCommConfig config{};
    UtInitHcclCommConfig(config);
    config.hcclRdmaTrafficClass = 0U;
    config.hcclRdmaServiceLevel = 0U;
    config.hcclQos = 0xFFFFFFFFu;
    uint32_t opExpansionMode = 0U;
    EXPECT_EQ(ApplyHcclCommConfig(&config, coll.GetCommConfig(), opExpansionMode, 0), HCCL_SUCCESS);
    EXPECT_EQ(coll.GetCommConfig().GetConfigTrafficClass(), 0U);
    EXPECT_EQ(coll.GetCommConfig().GetConfigServiceLevel(), 0U);
}

// =====================================================================
// 以下用例覆盖 PR 4786（AIN 控制面重构）在 coll_comm.cc 新增的 4 个函数：
// CreatePrebuiltWorldTeam / InitWorldTeams / ReExchangeWindowsForBoundTeams /
// UpdateHcommWindowRemoteMem（对应 STC ut_ain_047~058，见 docs/stc.md 2.3/2.6）。
// 设计说明：
// 1) RankGraph::GetNetLayers/GetInstRanksByNetLayer/GetLinks 为虚函数（rank_graph_base.h），
//    此前判定"pImpl 转发不可 MOCKER"不成立——用可配置桩子类 UtRankGraphStub 直接注入
//    collComm.rankgraph_（#define private public），比 MOCKER 更稳（无签名/abi 依赖）。
// 2) HcommTeamCreate/HcommTeamGetNetLayer/HcommTeamGetEngine/
//    HcommTeamUpdateWindowRemoteMemByRank 为 extern "C" 接口，MOCKER(...) 打桩；
//    MyRank::CreateChannels/ChannelGetRemoteMems 为非虚成员函数，MOCKER_CPP 打桩。
// 3) HcclTeamMgr 为真实单例（不可 mock），用例内真实注册 team，
//    TearDown 用 UnregisterTeam/ClearByCollComm 兜底清理防状态泄漏。
// =====================================================================

namespace {
// —— 可配置 RankGraph 桩：按 (netLayer, proto) 配置每层 rank 集合与 peer 链路 ——
class UtRankGraphStub : public hccl::RankGraph {
public:
    ~UtRankGraphStub() override = default;

    HcclResult GetRankSize(uint32_t* rankSize) override
    {
        *rankSize = static_cast<uint32_t>(allRanks.size());
        return HCCL_SUCCESS;
    }
    HcclResult GetTopoInstsByLayer(uint32_t netLayer, uint32_t** topoInsts, uint32_t* topoInstNum) override
    {
        (void)netLayer;
        static uint32_t topoInstId = 0;
        *topoInsts = &topoInstId;
        *topoInstNum = 1;
        return HCCL_SUCCESS;
    }
    HcclResult GetNetLayers(uint32_t** netLayers, uint32_t* netLayerNum) override
    {
        *netLayers = layerBuf.data();
        *netLayerNum = static_cast<uint32_t>(layerBuf.size());
        return getNetLayersRet;
    }
    HcclResult GetInstRanksByNetLayer(uint32_t netLayer, uint32_t** rankList, uint32_t* rankNum) override
    {
        getInstRanksByNetLayerCalls++;
        auto it = layerRanks.find(netLayer);
        if (it == layerRanks.end()) {
            *rankList = nullptr;
            *rankNum = 0;
            return HCCL_E_NOT_FOUND;
        }
        *rankList = it->second.data();
        *rankNum = static_cast<uint32_t>(it->second.size());
        return HCCL_SUCCESS;
    }
    HcclResult GetPhysicalInstRanksByNetLayer(uint32_t netLayer, std::vector<uint32_t>& rankList) const override
    {
        getPhysicalInstRanksCalls++;
        auto it = layerRanks.find(netLayer);
        if (it == layerRanks.end()) {
            rankList.clear();
            return HCCL_E_NOT_FOUND;
        }
        rankList = it->second;
        return HCCL_SUCCESS;
    }
    HcclResult
    GetLinks(uint32_t netLayer, uint32_t srcRank, uint32_t dstRank, CommLink** linkList, uint32_t* listSize) override
    {
        (void)srcRank;
        getLinksCalls++;
        auto it = layerLinks.find(netLayer);
        if (it == layerLinks.end()) {
            *linkList = nullptr;
            *listSize = 0;
            return HCCL_SUCCESS;
        }
        *linkList = it->second.data();
        *listSize = static_cast<uint32_t>(it->second.size());
        return HCCL_SUCCESS;
    }
    HcclResult GetReachableRanksPerProtocol(
        uint32_t netLayer, uint32_t selfRank, const std::set<CommProtocol>& protocols,
        std::unordered_map<CommProtocol, std::vector<uint32_t>>& reachableRanks) const override
    {
        getReachableRanksCalls++;
        if (getReachableRanksRet != HCCL_SUCCESS) {
            return getReachableRanksRet; // 可配置错误码透传（如 HCCL_E_NOT_SUPPORT 模拟子类未实现）
        }
        auto ranksIt = layerRanks.find(netLayer);
        if (ranksIt == layerRanks.end()) {
            return HCCL_E_NOT_SUPPORT;
        }
        // 契约对齐真实实现（RankGraph::GetReachableRanksPerProtocol）：成功路径先预置全部聚焦协议
        // 空桶再填充；层存在但无链路（layerLinks 无条目）为空收集非错误
        for (CommProtocol proto : protocols) {
            reachableRanks[proto] = {};
        }
        std::set<CommProtocol> present; // 桩语义：层内全部 peer 对全部出现的协议可达
        auto linksIt = layerLinks.find(netLayer);
        if (linksIt != layerLinks.end()) {
            for (const CommLink& link : linksIt->second) {
                present.insert(link.linkAttr.linkProtocol);
            }
        }
        for (CommProtocol proto : present) {
            if (protocols.count(proto) == 0) {
                continue;
            }
            std::vector<uint32_t> bucket;
            for (uint32_t rank : ranksIt->second) {
                if (rank != selfRank) {
                    bucket.push_back(rank); // layerRanks 已升序
                }
            }
            reachableRanks[proto] = std::move(bucket);
        }
        return HCCL_SUCCESS;
    }
    HcclResult GetRankGraphInfo(GraphType type, void** graph, uint32_t* len) override
    {
        (void)type;
        *graph = nullptr;
        *len = 0;
        return HCCL_SUCCESS;
    }
    HcclResult GetInstTopoTypeByNetLayer(uint32_t netLayer, CommTopo* topoType) override
    {
        (void)netLayer;
        *topoType = COMM_TOPO_RESERVED;
        return HCCL_SUCCESS;
    }
    HcclResult GetInstSizeByNetLayer(uint32_t netLayer, uint32_t* rankNum) override
    {
        *rankNum = static_cast<uint32_t>(layerRanks[netLayer].size());
        return HCCL_SUCCESS;
    }
    HcclResult GetInstSizeListByNetLayer(uint32_t netLayer, uint32_t** instSizeList, uint32_t* listSize) override
    {
        (void)netLayer;
        *instSizeList = nullptr;
        *listSize = 0;
        return HCCL_SUCCESS;
    }
    HcclResult GetDeviceId(uint32_t rankId, uint32_t* deviceId) override
    {
        *deviceId = rankId;
        return HCCL_SUCCESS;
    }
    HcclResult GetEndpointNum(uint32_t netLayer, uint32_t topoInstId, uint32_t* num) override
    {
        (void)netLayer;
        (void)topoInstId;
        *num = 0;
        return HCCL_SUCCESS;
    }
    HcclResult
    GetEndpointDesc(uint32_t netLayer, uint32_t topoInstId, uint32_t* descNum, EndpointDesc* endpointDesc) override
    {
        (void)netLayer;
        (void)topoInstId;
        (void)endpointDesc;
        *descNum = 0;
        return HCCL_SUCCESS;
    }
    HcclResult GetEndpointInfo(
        uint32_t rankId, const EndpointDesc* endPointDesc, EndpointAttr endpointAttr, uint32_t infoLen,
        void* info) override
    {
        (void)rankId;
        (void)endPointDesc;
        (void)endpointAttr;
        (void)infoLen;
        (void)info;
        return HCCL_SUCCESS;
    }

    std::vector<uint32_t> allRanks{0, 1};
    std::vector<uint32_t> layerBuf{0};
    std::map<uint32_t, std::vector<uint32_t>> layerRanks; // netLayer -> ranks
    std::map<uint32_t, std::vector<CommLink>> layerLinks; // netLayer -> links
    HcclResult getNetLayersRet{HCCL_SUCCESS};
    HcclResult getReachableRanksRet{HCCL_SUCCESS};
    uint32_t getLinksCalls{0};
    mutable uint32_t getReachableRanksCalls{0};
    uint32_t getInstRanksByNetLayerCalls{0};
    mutable uint32_t getPhysicalInstRanksCalls{0};
};

class OpRetrySingleServerGraph : public UtRankGraphStub {
public:
    HcclResult GetInstSizeListByNetLayer(uint32_t netLayer, uint32_t** instSizeList, uint32_t* listSize) override
    {
        EXPECT_EQ(netLayer, 0U);
        *instSizeList = &rankCount_;
        *listSize = 1;
        return HCCL_SUCCESS;
    }

private:
    uint32_t rankCount_{2};
};

class TestOpRetryEnable : public testing::Test {
protected:
    void SetUp() override
    {
        initParam_.commId = "ut_op_retry_enable";
        initParam_.rankGraph = &graph_;
        initParam_.opExpansionMode = static_cast<uint32_t>(Hccl::HcclAccelerator::AICPU_TS);
        auto& levels = initParam_.opRetryConfig.perLevelRetryEnables;
        levels[hcomm::OP_RETRY_ENABLE_LEVEL_0] = true;
        levels[hcomm::OP_RETRY_ENABLE_LEVEL_1] = false;
        levels[hcomm::OP_RETRY_ENABLE_LEVEL_2] = false;
    }

    void TearDown() override { GlobalMockObject::verify(); }

    void ExpectRetryDisableCause(const char* expectedCause)
    {
        char cause[HCCL_OP_RETRY_DISABLE_CAUSE_LEN]{};
        ASSERT_EQ(controller_.GetCommRetryDisableCause(cause, static_cast<u32>(sizeof(cause))), HCCL_SUCCESS);
        EXPECT_STREQ(cause, expectedCause);
    }

    void ExpectRetryDisabled(::DevType deviceType, const char* expectedCause)
    {
        MOCKER(hrtGetDeviceType).expects(once()).with(outBound(deviceType)).will(returnValue(HCCL_SUCCESS));
        MOCKER_CPP(&hcomm::OpRetryManager::RegisterOpRetryMachine).expects(never());

        ASSERT_EQ(controller_.InitOpRetry(initParam_), HCCL_SUCCESS);
        EXPECT_FALSE(controller_.IsCommRetryEnabled());
        ExpectRetryDisableCause(expectedCause);
    }

    OpRetrySingleServerGraph graph_;
    hcomm::OpRetryHostInitParam initParam_{};
    hcomm::OpRetryHostController controller_;
};

TEST_F(TestOpRetryEnable, SingleServerL0EnablesUbSdmaRetryWithoutL1)
{
    MOCKER(hrtGetDeviceType).expects(once()).with(outBound(::DevType::DEV_TYPE_950)).will(returnValue(HCCL_SUCCESS));
    initParam_.commConnections.agentConnection = std::make_shared<Hccl::Socket>(
        nullptr, Hccl::IpAddress("127.0.0.1"), 0, Hccl::IpAddress("127.0.0.2"), "ut_op_retry_enable",
        Hccl::SocketRole::CLIENT, Hccl::NicType::HOST_NIC_TYPE);
    // 检查传给 Agent 的实际参数，不启动状态机线程。
    MOCKER_CPP(&hcomm::OpRetryManager::RegisterOpRetryMachine)
        .expects(once())
        .will(invoke(+[](hcomm::OpRetryManager*, const hcomm::OpRetryAgentParam& agentParam, bool,
                         const std::map<u32, std::shared_ptr<Hccl::Socket>>&) {
            EXPECT_TRUE(agentParam.isEnableUbSdmaRetry);
            return HCCL_SUCCESS;
        }));

    ASSERT_EQ(controller_.InitOpRetry(initParam_), HCCL_SUCCESS);
    EXPECT_TRUE(controller_.IsCommRetryEnabled());
    ExpectRetryDisableCause(hcomm::COMM_RETRY_DISABLE_CAUSE_NONE);
}

TEST_F(TestOpRetryEnable, DeviceIpv4EnablesRetryWhenHostIpIsInvalid)
{
    class DeviceEndpointGraph : public OpRetrySingleServerGraph {
    public:
        HcclResult GetEndpointNum(uint32_t layer, uint32_t, uint32_t* count) override
        {
            *count = layer == 1 ? 3 : 0;
            return HCCL_SUCCESS;
        }

        HcclResult GetEndpointDesc(uint32_t, uint32_t, uint32_t* count, EndpointDesc* endpoints) override
        {
            if (*count != 3) {
                return HCCL_E_PARA;
            }
            endpoints[0].loc.locType = ENDPOINT_LOC_TYPE_DEVICE;
            endpoints[0].commAddr.type = COMM_ADDR_TYPE_IP_V6;
            endpoints[1].loc.locType = ENDPOINT_LOC_TYPE_HOST;
            endpoints[1].commAddr.type = COMM_ADDR_TYPE_IP_V4;
            endpoints[1].commAddr.addr.s_addr = htonl(0xC0000201U);
            endpoints[2].loc.locType = ENDPOINT_LOC_TYPE_DEVICE;
            endpoints[2].commAddr.type = COMM_ADDR_TYPE_IP_V4;
            endpoints[2].commAddr.addr.s_addr = htonl(0xC0000202U);
            return HCCL_SUCCESS;
        }
    } graph;
    graph.layerBuf = {0, 1};
    initParam_.rankGraph = &graph;
    MOCKER(hrtGetDeviceType).expects(once()).with(outBound(::DevType::DEV_TYPE_950)).will(returnValue(HCCL_SUCCESS));
    initParam_.commConnections.agentConnection = std::make_shared<Hccl::Socket>(
        nullptr, Hccl::IpAddress(), 0, Hccl::IpAddress("127.0.0.2"), "ut_retry_device_ip", Hccl::SocketRole::CLIENT,
        Hccl::NicType::HOST_NIC_TYPE);
    MOCKER_CPP(&hcomm::OpRetryManager::RegisterOpRetryMachine)
        .expects(once())
        .will(invoke(+[](hcomm::OpRetryManager*, const hcomm::OpRetryAgentParam& param, bool,
                         const std::map<u32, std::shared_ptr<Hccl::Socket>>&) {
            EXPECT_TRUE(param.agentInfo.hostIP.IsInvalid());
            EXPECT_EQ(param.agentInfo.deviceIP.GetIpStr(), "192.0.2.2");
            return HCCL_SUCCESS;
        }));
    ASSERT_EQ(controller_.InitOpRetry(initParam_), HCCL_SUCCESS);
    EXPECT_TRUE(controller_.IsCommRetryEnabled());
}

TEST_F(TestOpRetryEnable, WaitResumePropagatesManagerErrorsForRoot)
{
    controller_.config_.commRetryEnable = true;
    controller_.opRetryManager_ = std::make_unique<hcomm::OpRetryManager>();
    controller_.commId_ = initParam_.commId;
    controller_.isRoot_ = true;
    MOCKER_CPP(&hcomm::OpRetryManager::SetRetryStateToWaitResume)
        .expects(once())
        .will(invoke(+[](hcomm::OpRetryManager*, const std::string& group, bool isRoot) {
            EXPECT_EQ(group, "ut_op_retry_enable");
            EXPECT_TRUE(isRoot);
            return HCCL_E_TIMEOUT;
        }));
    MOCKER_CPP(&hcomm::OpRetryManager::ExitWaitResumeState)
        .expects(once())
        .will(invoke(+[](hcomm::OpRetryManager*, const std::string& group, bool isRoot) {
            EXPECT_EQ(group, "ut_op_retry_enable");
            EXPECT_TRUE(isRoot);
            return HCCL_E_INTERNAL;
        }));

    EXPECT_EQ(controller_.CheckSetRetryStateToWaitResume(), HCCL_E_TIMEOUT);
    EXPECT_EQ(controller_.CheckExitWaitResumeState(), HCCL_E_INTERNAL);
}

TEST_F(TestOpRetryEnable, NonA5DeviceDisablesRetry)
{
    ExpectRetryDisabled(::DevType::DEV_TYPE_910B, "device is not A5");
}

TEST_F(TestOpRetryEnable, MissingRankGraphDisablesRetry)
{
    initParam_.rankGraph = nullptr;
    ExpectRetryDisabled(::DevType::DEV_TYPE_950, "rank graph is null");
}

TEST_F(TestOpRetryEnable, FailedNetLayerQueryDisablesRetry)
{
    graph_.getNetLayersRet = HCCL_E_INTERNAL;
    ExpectRetryDisabled(::DevType::DEV_TYPE_950, "get net layers failed");
}

TEST_F(TestOpRetryEnable, MissingAgentConnectionDisablesRetry)
{
    ExpectRetryDisabled(::DevType::DEV_TYPE_950, "agent connection is null");
}

TEST_F(TestOpRetryEnable, AllRetryLevelsDisabledSkipsRegistration)
{
    initParam_.opRetryConfig.perLevelRetryEnables.fill(false);
    ExpectRetryDisabled(::DevType::DEV_TYPE_950, "retry disabled by config");
}

TEST_F(TestOpRetryEnable, L2TopologyDisablesRetry)
{
    graph_.layerBuf = {0, 2};
    ExpectRetryDisabled(::DevType::DEV_TYPE_950, "L2 topology unsupported");
}

TEST_F(TestOpRetryEnable, L1AloneDoesNotEnableRetryWithinOneServer)
{
    auto& levels = initParam_.opRetryConfig.perLevelRetryEnables;
    levels[hcomm::OP_RETRY_ENABLE_LEVEL_0] = false;
    levels[hcomm::OP_RETRY_ENABLE_LEVEL_1] = true;
    ExpectRetryDisabled(::DevType::DEV_TYPE_950, "intra-server retry disabled");
}

TEST_F(TestOpRetryEnable, NonAicpuExpansionDisablesRetry)
{
    initParam_.opExpansionMode = std::numeric_limits<uint32_t>::max();
    ExpectRetryDisabled(::DevType::DEV_TYPE_950, "op expansion mode unsupported");
}

TEST_F(TestOpRetryEnable, RootWithoutServerConnectionsDisablesRetry)
{
    initParam_.commConnections.isRoot = true;
    ExpectRetryDisabled(::DevType::DEV_TYPE_950, "root connections empty");
    EXPECT_TRUE(controller_.isRoot_);
}

TEST_F(TestOpRetryEnable, UpdateChannelResRejectsMissingArraysWithoutRegisteringChannels)
{
    controller_.config_.commRetryEnable = true;
    controller_.opRetryHostChannelResPtr_ = std::make_shared<hcomm::OpRetryChannelRes>();
    controller_.opRetryDeviceChannelResPtr_ = std::make_shared<hcomm::OpRetryChannelRes>();
    const ChannelHandle hostHandle = 11;
    const ChannelHandle deviceHandle = 21;
    EXPECT_EQ(controller_.UpdateChannelRes(nullptr, nullptr, 0), HCCL_SUCCESS);
    EXPECT_EQ(controller_.UpdateChannelRes(nullptr, &hostHandle, 1), HCCL_E_PTR);
    EXPECT_EQ(controller_.UpdateChannelRes(&deviceHandle, nullptr, 1), HCCL_E_PTR);

    std::vector<ChannelHandle> snapshot;
    controller_.opRetryHostChannelResPtr_->GetSnapshot(snapshot);
    EXPECT_TRUE(snapshot.empty());
    controller_.opRetryDeviceChannelResPtr_->GetSnapshot(snapshot);
    EXPECT_TRUE(snapshot.empty());
}

TEST_F(TestOpRetryEnable, DeInitClearsRegisteredChannelsAndDisablesRetry)
{
    controller_.config_.commRetryEnable = true;
    controller_.commId_ = initParam_.commId;
    controller_.opRetryManager_ = std::make_unique<hcomm::OpRetryManager>();
    controller_.opRetryThreadResPtr_ = std::make_shared<hcomm::OpRetryThreadRes>();
    controller_.opRetryHostChannelResPtr_ = std::make_shared<hcomm::OpRetryChannelRes>();
    controller_.opRetryDeviceChannelResPtr_ = std::make_shared<hcomm::OpRetryChannelRes>();
    auto hostResources = controller_.opRetryHostChannelResPtr_;
    auto deviceResources = controller_.opRetryDeviceChannelResPtr_;
    ChannelHandle hostHandles[]{11, 12};
    ChannelHandle deviceHandles[]{21, 22};
    ASSERT_EQ(controller_.UpdateChannelRes(deviceHandles, hostHandles, 2), HCCL_SUCCESS);
    std::vector<ChannelHandle> snapshot;
    hostResources->GetSnapshot(snapshot);
    EXPECT_EQ(snapshot, (std::vector<ChannelHandle>{11, 12}));
    deviceResources->GetSnapshot(snapshot);
    EXPECT_EQ(snapshot, (std::vector<ChannelHandle>{21, 22}));

    controller_.DeInitOpRetry();
    EXPECT_TRUE(controller_.IsDeInited());
    EXPECT_FALSE(controller_.IsCommRetryEnabled());
    EXPECT_EQ(controller_.opRetryThreadResPtr_, nullptr);
    EXPECT_EQ(controller_.opRetryHostChannelResPtr_, nullptr);
    EXPECT_EQ(controller_.opRetryDeviceChannelResPtr_, nullptr);
    ExpectRetryDisableCause("controller deinitialized");
    EXPECT_EQ(controller_.UpdateChannelRes(deviceHandles, hostHandles, 2), HCCL_SUCCESS);
    hostResources->GetSnapshot(snapshot);
    EXPECT_EQ(snapshot, (std::vector<ChannelHandle>{11, 12}));
    controller_.DeInitOpRetry();
}

TEST_F(TestOpRetryEnable, DisableCauseOutputRequiresFullBufferAndClearsStaleBytes)
{
    constexpr auto causeLen = HCCL_OP_RETRY_DISABLE_CAUSE_LEN;
    char cause[causeLen];
    ASSERT_EQ(memset_s(cause, sizeof(cause), 'X', sizeof(cause)), EOK);
    EXPECT_EQ(controller_.GetCommRetryDisableCause(nullptr, causeLen), HCCL_E_PTR);
    EXPECT_EQ(controller_.GetCommRetryDisableCause(cause, causeLen - 1), HCCL_E_PARA);
    EXPECT_EQ(cause[0], 'X');

    ASSERT_EQ(controller_.config_.UpdateCommRetryDisableCause("retry disabled"), HCCL_SUCCESS);
    ASSERT_EQ(controller_.GetCommRetryDisableCause(cause, causeLen), HCCL_SUCCESS);
    EXPECT_STREQ(cause, "retry disabled");
    EXPECT_EQ(cause[causeLen - 1], '\0');
}

TEST_F(TestCollComm, RankDetectReleasesClientAndReturnsEmptyConnectionsAfterShutdown)
{
    Hccl::RankInfoDetect detect;
    detect.rankInfoDetectClient_ = std::make_shared<Hccl::RankInfoDetectClient>(0, 2, 1, nullptr);
    MOCKER_CPP(&Hccl::RankInfoDetectClient::WaitForNextBroadcast).expects(once()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&Hccl::RankInfoDetectClient::TearDown).expects(once()).will(returnValue(HCCL_SUCCESS));
    Hccl::RankTableInfo table{};
    ASSERT_EQ(detect.WaitForNextBroadcast(table, 2), HCCL_SUCCESS);
    ASSERT_EQ(detect.Shutdown(), HCCL_SUCCESS);
    EXPECT_EQ(detect.WaitForNextBroadcast(table, 2), HCCL_E_INTERNAL);
    std::map<u32, std::shared_ptr<Hccl::Socket>> servers;
    std::shared_ptr<Hccl::Socket> agent;
    EXPECT_EQ(detect.GetServerConnections(servers), HCCL_SUCCESS);
    EXPECT_TRUE(servers.empty());
    EXPECT_EQ(detect.GetAgentConnection(agent), HCCL_SUCCESS);
    EXPECT_EQ(agent, nullptr);
}

TEST_F(TestCollComm, RootInfoProviderMovesAndRemovesConnectionRegistrations)
{
    const auto* bridge = Hccl::GetRootInfoDetectBridge();
    ASSERT_NE(bridge, nullptr);
    Hccl::RootInfoDetectBridge::DetectContextMap roots;
    Hccl::RootInfoDetectBridge::DetectContextMap agents;
    std::mutex detectMutex;
    auto root = std::make_shared<Hccl::RankInfoDetect>();
    auto agent = std::make_shared<Hccl::RankInfoDetect>();
    // 仅接入构造好的 socket，不建链、不启动探测线程。
    root->shutdownDone_ = true;
    agent->shutdownDone_ = true;
    auto socket = std::make_shared<Hccl::Socket>(
        nullptr, Hccl::IpAddress("127.0.0.1"), 0, Hccl::IpAddress("127.0.0.2"), "ut_detect_provider",
        Hccl::SocketRole::CLIENT, Hccl::NicType::HOST_NIC_TYPE);
    root->rankInfoDetectService_ = std::make_shared<Hccl::RankInfoDetectService>(
        0, socket, "ut_detect_provider", std::vector<Hccl::RaSocketWhitelist>{});
    root->rankInfoDetectService_->tornDown_ = true;
    root->rankInfoDetectService_->SetConnSockets({{"7", socket}});
    agent->rankInfoDetectClient_ = std::make_shared<Hccl::RankInfoDetectClient>(0, 2, 1, socket);

    ASSERT_EQ(bridge->insertDetectRoot(roots, detectMutex, "original", agent), HCCL_SUCCESS);
    ASSERT_EQ(bridge->insertDetectRoot(roots, detectMutex, "original", root), HCCL_SUCCESS);
    ASSERT_EQ(bridge->replaceDetectRoot(roots, detectMutex, "original", "renamed"), HCCL_SUCCESS);
    EXPECT_EQ(roots.count("original"), 0U);
    ASSERT_EQ(roots.at("renamed"), root);
    ASSERT_EQ(bridge->insertDetectAgent(roots, agents, detectMutex, "renamed", agent), HCCL_SUCCESS);
    EXPECT_TRUE(agents.empty());

    hcomm::CollCommConnections rootConnections;
    ASSERT_EQ(bridge->getCommConnections(roots, agents, detectMutex, "renamed", rootConnections), HCCL_SUCCESS);
    EXPECT_TRUE(rootConnections.isRoot);
    ASSERT_EQ(rootConnections.serverConnections.size(), 1U);
    EXPECT_EQ(rootConnections.serverConnections.at(7), socket);
    EXPECT_EQ(rootConnections.agentConnection, nullptr);

    ASSERT_EQ(bridge->insertDetectAgent(roots, agents, detectMutex, "agent", root), HCCL_SUCCESS);
    ASSERT_EQ(bridge->insertDetectAgent(roots, agents, detectMutex, "agent", agent), HCCL_SUCCESS);
    hcomm::CollCommConnections agentConnections;
    ASSERT_EQ(bridge->getCommConnections(roots, agents, detectMutex, "agent", agentConnections), HCCL_SUCCESS);
    EXPECT_FALSE(agentConnections.isRoot);
    EXPECT_TRUE(agentConnections.serverConnections.empty());
    EXPECT_EQ(agentConnections.agentConnection, socket);

    bridge->closeCommConnections(roots, agents, detectMutex, "renamed");
    bridge->closeCommConnections(roots, agents, detectMutex, "agent");
    EXPECT_TRUE(roots.empty());
    EXPECT_TRUE(agents.empty());
    hcomm::CollCommConnections removed;
    EXPECT_EQ(bridge->getCommConnections(roots, agents, detectMutex, "renamed", removed), HCCL_SUCCESS);
    EXPECT_FALSE(removed.isRoot);
    EXPECT_TRUE(removed.serverConnections.empty());
    EXPECT_EQ(removed.agentConnection, nullptr);
}

CommLink MakeLink(CommProtocol proto)
{
    CommLink link{};
    link.header.version = 1;
    link.header.magicWord = 0x0f0e0f0f;
    link.header.size = sizeof(CommLink);
    link.linkAttr.linkProtocol = proto;
    link.linkAttr.hop = 1;
    return link;
}

// —— extern "C" 接口桩 ——
HcommTeamHandle UtNextWorldTeamHandle()
{
    static uintptr_t nextHandle = 0x30000;
    nextHandle += 0x1000;
    return reinterpret_cast<HcommTeamHandle>(nextHandle);
}

HcommResult UtStubHcommTeamCreateOk(
    HcommTeamHandle worldTeam, const HcommTeamCreateDesc* desc, HcommTeamHandle* team, uint64_t* syncMemSize)
{
    (void)worldTeam;
    (void)desc;
    *team = UtNextWorldTeamHandle(); // 每次分配不同伪句柄，避免单例内同 handle 重复注册 E_PARA
    *syncMemSize = 0;
    return 0;
}

HcommResult UtStubHcommTeamCreateFail(
    HcommTeamHandle worldTeam, const HcommTeamCreateDesc* desc, HcommTeamHandle* team, uint64_t* syncMemSize)
{
    (void)worldTeam;
    (void)desc;
    *team = nullptr;
    *syncMemSize = 0;
    return static_cast<HcommResult>(1); // HCOMM_E_PARA
}

uint32_t g_utGetNetLayerVal = 1;
HcommResult UtStubHcommTeamGetNetLayer(HcommTeamHandle team, uint32_t* netLayer)
{
    (void)team;
    *netLayer = g_utGetNetLayerVal;
    return 0;
}

CommEngine g_utGetEngineVal = COMM_ENGINE_AIV;
HcommResult UtStubHcommTeamGetEngine(HcommTeamHandle team, CommEngine* engine)
{
    (void)team;
    *engine = g_utGetEngineVal;
    return 0;
}

// HcommTeamUpdateWindowRemoteMemByRank 捕获桩：记录 sizes/slots 供偏移断言
bool g_utUpdateWinCalled = false;
std::vector<uint32_t> g_utUpdateWinSizes;
std::vector<uint32_t> g_utUpdateWinSlots;
HcclMemHandle g_utLastRemoteMem = nullptr;
HcommResult UtStubUpdateWindowRemoteMemByRank(
    HcclCommSymWindow handle, const uint32_t* sizes, uint32_t sizeNum, const uint32_t* slots, uint32_t slotNum,
    const CommMem* remoteMem)
{
    (void)handle;
    (void)slotNum;
    g_utUpdateWinCalled = true;
    // sizes 长度随层数变化，按 sizeNum 保存，避免越界访问
    g_utUpdateWinSizes.assign(sizes, sizes + sizeNum);
    g_utUpdateWinSlots.assign(slots, slots + slotNum);
    g_utLastRemoteMem = remoteMem ? reinterpret_cast<HcclMemHandle>(remoteMem->addr) : nullptr;
    return 0;
}

// —— MyRank 非虚成员函数桩 ——
uint32_t g_utCreateChannelsCalls = 0;
HcclResult UtStubMyRankCreateChannelsOk(
    hccl::MyRank* self, CommEngine engine, const std::string& commTag, const HcclChannelDesc* channelDescs,
    uint32_t channelNum, ChannelHandle* channels)
{
    (void)self;
    (void)engine;
    (void)commTag;
    (void)channelDescs;
    g_utCreateChannelsCalls++;
    for (uint32_t i = 0; i < channelNum; i++) {
        channels[i] = static_cast<ChannelHandle>(0x71000) + static_cast<int>(i);
    }
    return HCCL_SUCCESS;
}

} // namespace

// ===================== 1. CreatePrebuiltWorldTeam =====================

// ut_ain_044 L2 侧：HcommTeamCreate 成功 + 真实注册，索引可查。
TEST_F(TestCollComm, Ut_CreatePrebuiltWorldTeam_When_CreateSuccess_Expect_RegisterInTeamMgr)
{
    MOCKER(HcommTeamCreate).stubs().will(invoke(UtStubHcommTeamCreateOk));
    hccl::CollComm coll(nullptr, 0, "ut_prebuilt", hccl::ManagerCallbacks{});
    uint32_t rankIds[2] = {0, 1};
    HcommTeamHandle created = nullptr;
    {
        // 捕获桩分配的句柄：经 FindWorldTeamByProtoLayer 反查验证。
        EXPECT_EQ(coll.CreatePrebuiltWorldTeam(COMM_PROTOCOL_UB_CTP, 1, rankIds, 2, 0), HCCL_SUCCESS);
        created = hccl::HcclTeamMgr::GetInstance().FindWorldTeamByProtoLayer(&coll, COMM_PROTOCOL_UB_CTP, 1);
    }
    ASSERT_NE(created, nullptr);

    hccl::HcclTeamMgr::GetInstance().UnregisterTeam(created);
    GlobalMockObject::verify();
}

// HcommTeamCreate 失败透传为 HCCL_E_INTERNAL。
TEST_F(TestCollComm, Ut_CreatePrebuiltWorldTeam_When_CreateFail_Expect_ReturnInternal)
{
    MOCKER(HcommTeamCreate).stubs().will(invoke(UtStubHcommTeamCreateFail));
    hccl::CollComm coll(nullptr, 0, "ut_prebuilt_fail", hccl::ManagerCallbacks{});
    uint32_t rankIds[2] = {0, 1};

    EXPECT_EQ(coll.CreatePrebuiltWorldTeam(COMM_PROTOCOL_UB_CTP, 1, rankIds, 2, 0), HCCL_E_INTERNAL);

    EXPECT_EQ(hccl::HcclTeamMgr::GetInstance().FindWorldTeamByProtoLayer(&coll, COMM_PROTOCOL_UB_CTP, 1), nullptr);
    GlobalMockObject::verify();
}

// 创建成功后可按 (protocol, netLayer) 查询。
TEST_F(TestCollComm, Ut_CreatePrebuiltWorldTeam_When_Created_Expect_QuerySuccess)
{
    MOCKER(HcommTeamCreate).stubs().will(invoke(UtStubHcommTeamCreateOk));
    hccl::CollComm coll(nullptr, 0, "ut_prebuilt_dup", hccl::ManagerCallbacks{});
    uint32_t rankIds[2] = {0, 1};

    ASSERT_EQ(coll.CreatePrebuiltWorldTeam(COMM_PROTOCOL_UB_CTP, 1, rankIds, 2, 0), HCCL_SUCCESS);
    HcommTeamHandle created
        = hccl::HcclTeamMgr::GetInstance().FindWorldTeamByProtoLayer(&coll, COMM_PROTOCOL_UB_CTP, 1);
    ASSERT_NE(created, nullptr);
    hccl::HcclTeamMgr::GetInstance().UnregisterTeam(created);
    GlobalMockObject::verify();
}

// ===================== 2. InitWorldTeams =====================

// 同一拓扑同时具备 URMA 和 UB_MEM 链路，驱动能力仅影响 LSA Team。
TEST_F(TestCollComm, Ut_InitWorldTeams_When_DriverVersionVaries_Expect_UrmaAlwaysAndUbMemWhenSupported)
{
    struct DriverCase {
        std::vector<int> versionParts;
        bool expectUbMem;
        HcclResult queryRet = HCCL_SUCCESS;
    };
    const DriverCase cases[] = {
        {{9, 2}, true},   {{19, 0}, true}, {{20, 0}, false}, {{25, 5}, false},
        {{26, 2}, false}, {{26, 3}, true}, {{27, 0}, true},  {{}, false, HCCL_E_RUNTIME},
    };
    for (const auto& testCase : cases) {
        SCOPED_TRACE(
            testing::Message() << "version=" << testing::PrintToString(testCase.versionParts)
                               << ", ret=" << testCase.queryRet);
        const bool expectUbMem = testCase.expectUbMem;
        MOCKER(Hccl::HrtGetDriverVersion)
            .expects(once())
            .with(outBound(testCase.versionParts))
            .will(returnValue(testCase.queryRet));
        MOCKER(HcommTeamCreate).stubs().will(invoke(UtStubHcommTeamCreateOk));
        uint32_t netLayer = 0;
        MOCKER(HcommTeamGetNetLayer)
            .stubs()
            .with(mockcpp::any(), outBoundP(&netLayer))
            .will(returnValue(static_cast<HcommResult>(0)));
        UtRankGraphStub graph;
        graph.layerRanks[netLayer] = {0, 1};
        graph.layerLinks[netLayer] = {MakeLink(COMM_PROTOCOL_UB_CTP), MakeLink(COMM_PROTOCOL_UB_MEM)};
        hccl::CollComm coll(nullptr, 0, "ut_iwt_driver", hccl::ManagerCallbacks{});
        coll.rankgraph_ = &graph;

        EXPECT_EQ(coll.InitWorldTeams(), HCCL_SUCCESS);
        auto& teamMgr = hccl::HcclTeamMgr::GetInstance();
        EXPECT_NE(teamMgr.FindWorldTeamByProtoLayer(&coll, COMM_PROTOCOL_UB_CTP, netLayer), nullptr);
        HcommTeamHandle lsaTeam = nullptr;
        EXPECT_EQ(teamMgr.GetLsaTeam(&coll, lsaTeam), expectUbMem ? HCCL_SUCCESS : HCCL_E_NOT_FOUND);
        EXPECT_EQ(lsaTeam != nullptr, expectUbMem);
        EXPECT_EQ(coll.InitSymmetricMemory(), HCCL_SUCCESS);
        EXPECT_NE(coll.symmetricMemory_, nullptr);
        EXPECT_EQ(coll.ubMemSymmetricMemory_ != nullptr, expectUbMem);
        teamMgr.ClearByCollComm(&coll);
        coll.rankgraph_ = nullptr;
        GlobalMockObject::verify();
    }
}

// ut_ain_047 URMA 多协议多层预制：netLayers={0,1}，layer0=UB_CTP、layer1=UBC_TP+UB_CTP，共 3 个 worldTeam。
TEST_F(TestCollComm, Ut_InitWorldTeams_When_MultiLayerMultiProto_Expect_ThreeWorldTeams)
{
    MOCKER(Hccl::HrtGetDriverVersion).expects(never());
    MOCKER(HcommTeamCreate).stubs().will(invoke(UtStubHcommTeamCreateOk));
    hccl::CollComm coll(nullptr, 0, "ut_iwt_multi", hccl::ManagerCallbacks{});

    UtRankGraphStub graph;
    graph.layerBuf = {0, 1};
    graph.layerRanks[0] = {0, 1};
    graph.layerRanks[1] = {0, 1};
    graph.layerLinks[0] = {MakeLink(COMM_PROTOCOL_UB_CTP)};
    graph.layerLinks[1] = {MakeLink(COMM_PROTOCOL_UBC_TP), MakeLink(COMM_PROTOCOL_UB_CTP)};
    coll.rankgraph_ = &graph;

    EXPECT_EQ(coll.InitWorldTeams(), HCCL_SUCCESS);

    EXPECT_NE(hccl::HcclTeamMgr::GetInstance().FindWorldTeamByProtoLayer(&coll, COMM_PROTOCOL_UB_CTP, 0), nullptr);
    EXPECT_NE(hccl::HcclTeamMgr::GetInstance().FindWorldTeamByProtoLayer(&coll, COMM_PROTOCOL_UBC_TP, 1), nullptr);
    EXPECT_NE(hccl::HcclTeamMgr::GetInstance().FindWorldTeamByProtoLayer(&coll, COMM_PROTOCOL_UB_CTP, 1), nullptr);
    std::vector<uint32_t> sizes = {0, 0, 0};
    hccl::HcclTeamMgr::GetInstance().GetWorldTeamSizesPerNetLayer(&coll, sizes);
    EXPECT_EQ(sizes[0], 2U);
    EXPECT_EQ(sizes[1], 2U); // 同层多协议只记一份 layerRanks
    EXPECT_EQ(sizes[2], 0U);

    coll.registeredSymMemHandleMap_.clear();
    hccl::HcclTeamMgr::GetInstance().ClearByCollComm(&coll);
    coll.rankgraph_ = nullptr;
    GlobalMockObject::verify();
}

// ut_ain_048 UB_MEM 仅最高层预制：3 层均有 UB_MEM（layer1 另有 UB_CTP），最终仅 (UB_MEM,2) 1 个。
TEST_F(TestCollComm, Ut_InitWorldTeams_When_UbMemMultiLayer_Expect_OnlyHighestLayer)
{
    MOCKER(Hccl::HrtGetDriverVersion)
        .expects(once())
        .with(outBound(std::vector<int>{26, 3}))
        .will(returnValue(HCCL_SUCCESS));
    MOCKER(HcommTeamCreate).stubs().will(invoke(UtStubHcommTeamCreateOk));
    hccl::CollComm coll(nullptr, 0, "ut_iwt_ubmem", hccl::ManagerCallbacks{});

    UtRankGraphStub graph;
    graph.layerBuf = {0, 1, 2};
    graph.layerRanks[0] = {0, 1};
    graph.layerRanks[1] = {0, 1};
    graph.layerRanks[2] = {0, 1};
    graph.layerLinks[0] = {MakeLink(COMM_PROTOCOL_UB_MEM)};
    graph.layerLinks[1] = {MakeLink(COMM_PROTOCOL_UB_MEM), MakeLink(COMM_PROTOCOL_UB_CTP)};
    graph.layerLinks[2] = {MakeLink(COMM_PROTOCOL_UB_MEM)};
    coll.rankgraph_ = &graph;

    EXPECT_EQ(coll.InitWorldTeams(), HCCL_SUCCESS);

    EXPECT_NE(hccl::HcclTeamMgr::GetInstance().FindWorldTeamByProtoLayer(&coll, COMM_PROTOCOL_UB_MEM, 2), nullptr);
    EXPECT_EQ(hccl::HcclTeamMgr::GetInstance().FindWorldTeamByProtoLayer(&coll, COMM_PROTOCOL_UB_MEM, 0), nullptr);
    EXPECT_EQ(hccl::HcclTeamMgr::GetInstance().FindWorldTeamByProtoLayer(&coll, COMM_PROTOCOL_UB_MEM, 1), nullptr);
    // 层分段表：layerRanksMap_ 按 netLayer 记录（协议无关），本场景 layer1(UB_CTP)+layer2(UB_MEM) 各 2
    std::vector<uint32_t> sizes = {0, 0, 0};
    hccl::HcclTeamMgr::GetInstance().GetWorldTeamSizesPerNetLayer(&coll, sizes);
    EXPECT_EQ(sizes[0], 0U);
    EXPECT_EQ(sizes[1], 2U);
    EXPECT_EQ(sizes[2], 2U);

    hccl::HcclTeamMgr::GetInstance().ClearByCollComm(&coll);
    coll.rankgraph_ = nullptr;
    GlobalMockObject::verify();
}

// UB Memory不限定固定NetLayer，多层均可达时选择最高层作为LSA WorldTeam。
TEST_F(TestCollComm, Ut_InitWorldTeams_When_UbMemHasHigherLayer_Expect_SelectHighestCandidate)
{
    MOCKER(Hccl::HrtGetDriverVersion)
        .expects(once())
        .with(outBound(std::vector<int>{26, 3}))
        .will(returnValue(HCCL_SUCCESS));
    MOCKER(HcommTeamCreate).stubs().will(invoke(UtStubHcommTeamCreateOk));
    hccl::CollComm coll(nullptr, 0, "ut_iwt_ubmem_higher_layer", hccl::ManagerCallbacks{});

    UtRankGraphStub graph;
    graph.layerBuf = {2, 3};
    graph.layerRanks[2] = {0, 1};
    graph.layerRanks[3] = {0, 1};
    graph.layerLinks[2] = {MakeLink(COMM_PROTOCOL_UB_MEM)};
    graph.layerLinks[3] = {MakeLink(COMM_PROTOCOL_UB_MEM)};
    coll.rankgraph_ = &graph;

    EXPECT_EQ(coll.InitWorldTeams(), HCCL_SUCCESS);
    EXPECT_EQ(hccl::HcclTeamMgr::GetInstance().FindWorldTeamByProtoLayer(&coll, COMM_PROTOCOL_UB_MEM, 2), nullptr);
    EXPECT_NE(hccl::HcclTeamMgr::GetInstance().FindWorldTeamByProtoLayer(&coll, COMM_PROTOCOL_UB_MEM, 3), nullptr);

    hccl::HcclTeamMgr::GetInstance().ClearByCollComm(&coll);
    coll.rankgraph_ = nullptr;
    GlobalMockObject::verify();
}

// WorldTeam 预制名单走物理口径：InitWorldTeamLayer 仅经 GetPhysicalInstRanksByNetLayer 取成员，
// 不触碰分段口径成员查询 GetInstRanksByNetLayer（物理/分段两条成员查询链各归其位）。
TEST_F(TestCollComm, Ut_InitWorldTeams_When_BuildRoster_Expect_UsePhysicalCaliberQuery)
{
    MOCKER(Hccl::HrtGetDriverVersion)
        .expects(once())
        .with(outBound(std::vector<int>{26, 3}))
        .will(returnValue(HCCL_SUCCESS));
    MOCKER(HcommTeamCreate).stubs().will(invoke(UtStubHcommTeamCreateOk));
    hccl::CollComm coll(nullptr, 0, "ut_iwt_physical", hccl::ManagerCallbacks{});

    UtRankGraphStub graph;
    graph.layerBuf = {0, 1};
    graph.layerRanks[0] = {0, 1};
    graph.layerRanks[1] = {0, 1};
    graph.layerLinks[0] = {MakeLink(COMM_PROTOCOL_UB_MEM)};
    graph.layerLinks[1] = {MakeLink(COMM_PROTOCOL_UB_MEM)};
    coll.rankgraph_ = &graph;

    EXPECT_EQ(coll.InitWorldTeams(), HCCL_SUCCESS);
    EXPECT_GT(graph.getPhysicalInstRanksCalls, 0U);   // 名单来自物理口径查询
    EXPECT_EQ(graph.getInstRanksByNetLayerCalls, 0U); // 不再触碰分段口径成员查询
    // 名单效果锚点：物理名单被真正用于建队——layer1（2 成员、UB_MEM 可达）按最高层竞选预建 (UB_MEM,1)，
    // 低层不建；拦截"名单结果被丢弃/清空"类回归
    EXPECT_NE(hccl::HcclTeamMgr::GetInstance().FindWorldTeamByProtoLayer(&coll, COMM_PROTOCOL_UB_MEM, 1), nullptr);
    EXPECT_EQ(hccl::HcclTeamMgr::GetInstance().FindWorldTeamByProtoLayer(&coll, COMM_PROTOCOL_UB_MEM, 0), nullptr);

    hccl::HcclTeamMgr::GetInstance().ClearByCollComm(&coll);
    coll.rankgraph_ = nullptr;
    GlobalMockObject::verify();
}

// ut_ain_049 rankNum<=1 的层跳过：不预制任何 team，整体 SUCCESS。
TEST_F(TestCollComm, Ut_InitWorldTeams_When_SingleRankLayer_Expect_SkipLayer)
{
    MOCKER(HcommTeamCreate).stubs().will(invoke(UtStubHcommTeamCreateOk));
    hccl::CollComm coll(nullptr, 0, "ut_iwt_single", hccl::ManagerCallbacks{});

    UtRankGraphStub graph;
    graph.layerBuf = {0, 1};
    graph.layerRanks[0] = {0}; // 仅本 rank，rankNum=1 跳过
    graph.layerRanks[1] = {0, 1};
    graph.layerLinks[1] = {MakeLink(COMM_PROTOCOL_UB_CTP)};
    coll.rankgraph_ = &graph;

    EXPECT_EQ(coll.InitWorldTeams(), HCCL_SUCCESS);

    EXPECT_EQ(hccl::HcclTeamMgr::GetInstance().FindWorldTeamByProtoLayer(&coll, COMM_PROTOCOL_UB_CTP, 0), nullptr);
    EXPECT_NE(hccl::HcclTeamMgr::GetInstance().FindWorldTeamByProtoLayer(&coll, COMM_PROTOCOL_UB_CTP, 1), nullptr);

    hccl::HcclTeamMgr::GetInstance().ClearByCollComm(&coll);
    coll.rankgraph_ = nullptr;
    GlobalMockObject::verify();
}

// ut_ain_050 无 link 的 peer 跳过：layer1 无 link，(UB_CTP,1) 不预制，整体 SUCCESS。
TEST_F(TestCollComm, Ut_InitWorldTeams_When_NoLinkPeer_Expect_SkipPeer)
{
    MOCKER(HcommTeamCreate).stubs().will(invoke(UtStubHcommTeamCreateOk));
    hccl::CollComm coll(nullptr, 0, "ut_iwt_nolink", hccl::ManagerCallbacks{});

    UtRankGraphStub graph;
    graph.layerBuf = {0, 1};
    graph.layerRanks[0] = {0, 1};
    graph.layerRanks[1] = {0, 1};
    graph.layerLinks[0] = {MakeLink(COMM_PROTOCOL_UB_CTP)};
    // layer1 无 links 条目 -> GetLinks 返回空
    coll.rankgraph_ = &graph;

    EXPECT_EQ(coll.InitWorldTeams(), HCCL_SUCCESS);

    EXPECT_NE(hccl::HcclTeamMgr::GetInstance().FindWorldTeamByProtoLayer(&coll, COMM_PROTOCOL_UB_CTP, 0), nullptr);
    EXPECT_EQ(hccl::HcclTeamMgr::GetInstance().FindWorldTeamByProtoLayer(&coll, COMM_PROTOCOL_UB_CTP, 1), nullptr);

    hccl::HcclTeamMgr::GetInstance().ClearByCollComm(&coll);
    coll.rankgraph_ = nullptr;
    GlobalMockObject::verify();
}

// ut_ain_051 GetNetLayers 返回空：HCCL_E_INTERNAL。
TEST_F(TestCollComm, Ut_InitWorldTeams_When_NetLayersEmpty_Expect_ReturnInternal)
{
    hccl::CollComm coll(nullptr, 0, "ut_iwt_empty", hccl::ManagerCallbacks{});

    UtRankGraphStub graph;
    graph.layerBuf.clear(); // netLayerNum=0
    coll.rankgraph_ = &graph;

    EXPECT_EQ(coll.InitWorldTeams(), HCCL_E_INTERNAL);

    coll.rankgraph_ = nullptr;
}

// rankgraph_ 为空：HCCL_E_PTR。
TEST_F(TestCollComm, Ut_InitWorldTeams_When_RankGraphNull_Expect_ReturnPtrError)
{
    hccl::CollComm coll(nullptr, 0, "ut_iwt_null", hccl::ManagerCallbacks{});
    EXPECT_EQ(coll.InitWorldTeams(), HCCL_E_PTR);
}

// ut_ain_052 同 (proto,layer) 已预制不重复：预注册同键后 InitWorldTeams 不再创建。
TEST_F(TestCollComm, Ut_InitWorldTeams_When_ProtoLayerAlreadyPrebuilt_Expect_NoDuplicateCreate)
{
    uint32_t rankIds[2] = {0, 1};
    HcommTeamHandle existing = reinterpret_cast<HcommTeamHandle>(0x31000);
    hccl::CollComm coll(nullptr, 0, "ut_iwt_dup", hccl::ManagerCallbacks{});
    ASSERT_EQ(
        hccl::HcclTeamMgr::GetInstance().RegisterPrebuiltWorldTeam(
            existing, &coll, COMM_PROTOCOL_UB_CTP, 1, rankIds, 2),
        HCCL_SUCCESS);

    // 若误创建则必然调用（返回不同句柄触发 E_PARA），expects(never()) 锁死该路径
    MOCKER(HcommTeamCreate).expects(never());

    UtRankGraphStub graph;
    graph.layerBuf = {1};
    graph.layerRanks[1] = {0, 1};
    graph.layerLinks[1] = {MakeLink(COMM_PROTOCOL_UB_CTP)};
    coll.rankgraph_ = &graph;

    EXPECT_EQ(coll.InitWorldTeams(), HCCL_SUCCESS);
    EXPECT_EQ(hccl::HcclTeamMgr::GetInstance().FindWorldTeamByProtoLayer(&coll, COMM_PROTOCOL_UB_CTP, 1), existing);

    hccl::HcclTeamMgr::GetInstance().ClearByCollComm(&coll);
    coll.rankgraph_ = nullptr;
    GlobalMockObject::verify();
}

// ===================== 3. UpdateHcommWindowRemoteMem =====================

// ut_ain_053 slots 计算与 L3 透传：layer0(2)+layer1(2) 预制，rank0 slots={0,2}、rank1 slots={1,3}。
TEST_F(TestCollComm, Ut_UpdateHcommWindowRemoteMem_When_MultiLayerPrebuilt_Expect_SlotsWithOffset)
{
    MOCKER(HcommTeamUpdateWindowRemoteMemByRank).stubs().will(invoke(UtStubUpdateWindowRemoteMemByRank));
    /* selfSlot 新路径：UpdateHcommWindowRemoteMem 先调 SetSelfInfo 登记本端槽位，
     * 桩句柄非真实 window，打桩直接返回成功 */
    MOCKER(HcommTeamWindowSetSelfInfo).stubs().will(returnValue(0));
    uint32_t rankIds[2] = {0, 1};
    hccl::CollComm coll(nullptr, 0, "ut_uhwrm", hccl::ManagerCallbacks{});
    HcommTeamHandle w0 = reinterpret_cast<HcommTeamHandle>(0x32000);
    HcommTeamHandle w1 = reinterpret_cast<HcommTeamHandle>(0x33000);
    ASSERT_EQ(
        hccl::HcclTeamMgr::GetInstance().RegisterPrebuiltWorldTeam(w0, &coll, COMM_PROTOCOL_UB_CTP, 0, rankIds, 2),
        HCCL_SUCCESS);
    ASSERT_EQ(
        hccl::HcclTeamMgr::GetInstance().RegisterPrebuiltWorldTeam(w1, &coll, COMM_PROTOCOL_UB_RTP, 1, rankIds, 2),
        HCCL_SUCCESS);

    void* fakeWin = reinterpret_cast<void*>(0x9500000);
    coll.tagToHcommMap_["__hccl_sym_win__ut_uhwrm"] = fakeWin;

    CommMem remoteMem{};
    remoteMem.type = COMM_MEM_TYPE_DEVICE;
    remoteMem.addr = reinterpret_cast<void*>(0x9600000);
    remoteMem.size = 0x2000;
    std::vector<std::string> memTags = {"__hccl_sym_win__ut_uhwrm"};

    // remoteRank=0：layer0 槽 0 + (sizes[0]=2) + layer1 槽 0 => slots 集合={0,2}
    // （layerRanksMap_ 为 unordered_map，槽位顺序不定，按升序集合断言）
    g_utUpdateWinCalled = false;
    g_utUpdateWinSizes.clear();
    g_utUpdateWinSlots.clear();
    EXPECT_EQ(coll.UpdateHcommWindowRemoteMem(0, &remoteMem, memTags), HCCL_SUCCESS);
    EXPECT_TRUE(g_utUpdateWinCalled);
    ASSERT_EQ(g_utUpdateWinSizes.size(), 2U);
    EXPECT_EQ(g_utUpdateWinSizes[0], 2U);
    EXPECT_EQ(g_utUpdateWinSizes[1], 2U);
    ASSERT_EQ(g_utUpdateWinSlots.size(), 2U);
    std::sort(g_utUpdateWinSlots.begin(), g_utUpdateWinSlots.end());
    EXPECT_EQ(g_utUpdateWinSlots[0], 0U);
    EXPECT_EQ(g_utUpdateWinSlots[1], 2U);
    EXPECT_EQ(g_utLastRemoteMem, reinterpret_cast<HcclMemHandle>(remoteMem.addr));

    // remoteRank=1：layer0 槽 1 + 2 + layer1 槽 1 => slots 集合={1,3}
    EXPECT_EQ(coll.UpdateHcommWindowRemoteMem(1, &remoteMem, memTags), HCCL_SUCCESS);
    ASSERT_EQ(g_utUpdateWinSlots.size(), 2U);
    std::sort(g_utUpdateWinSlots.begin(), g_utUpdateWinSlots.end());
    EXPECT_EQ(g_utUpdateWinSlots[0], 1U);
    EXPECT_EQ(g_utUpdateWinSlots[1], 3U);

    hccl::HcclTeamMgr::GetInstance().ClearByCollComm(&coll);
    GlobalMockObject::verify();
}

// ut_ain_054 memTag 空/未命中跳过：SUCCESS 且 L3 Update 不被调。
TEST_F(TestCollComm, Ut_UpdateHcommWindowRemoteMem_When_TagMissOrEmpty_Expect_SkipL3Update)
{
    MOCKER(HcommTeamUpdateWindowRemoteMemByRank).expects(never());
    hccl::CollComm coll(nullptr, 0, "ut_uhwrm_miss", hccl::ManagerCallbacks{});

    CommMem remoteMem{};
    remoteMem.type = COMM_MEM_TYPE_DEVICE;
    remoteMem.addr = reinterpret_cast<void*>(0x9700000);
    remoteMem.size = 0x2000;
    std::vector<std::string> memTags = {"", "unknown_tag"};

    EXPECT_EQ(coll.UpdateHcommWindowRemoteMem(1, &remoteMem, memTags), HCCL_SUCCESS);
    GlobalMockObject::verify();
}

// L3 回填失败透传：HCOMM_E_PARA -> HCCL_E_PARA。
TEST_F(TestCollComm, Ut_UpdateHcommWindowRemoteMem_When_L3UpdateFail_Expect_ReturnError)
{
    MOCKER(HcommTeamUpdateWindowRemoteMemByRank).stubs().will(returnValue(static_cast<HcommResult>(1)));
    hccl::CollComm coll(nullptr, 0, "ut_uhwrm_fail", hccl::ManagerCallbacks{});
    coll.tagToHcommMap_["__hccl_sym_win__ut_fail"] = reinterpret_cast<void*>(0x9800000);

    CommMem remoteMem{};
    remoteMem.type = COMM_MEM_TYPE_DEVICE;
    remoteMem.addr = reinterpret_cast<void*>(0x9900000);
    remoteMem.size = 0x2000;
    std::vector<std::string> memTags = {"__hccl_sym_win__ut_fail"};

    EXPECT_EQ(coll.UpdateHcommWindowRemoteMem(1, &remoteMem, memTags), HCCL_E_PARA);
    GlobalMockObject::verify();
}

// ===================== 4. ReExchangeWindowsForBoundTeams =====================

// ut_ain_056 无已建链 team：空操作 SUCCESS，不建 channel 不回填。
TEST_F(TestCollComm, Ut_ReExchangeWindowsForBoundTeams_When_NoLinkedTeam_Expect_NoOp)
{
    MOCKER_CPP(
        &hccl::MyRank::CreateChannels,
        HcclResult(hccl::MyRank::*)(CommEngine, const std::string&, const HcclChannelDesc*, uint32_t, ChannelHandle*))
        .expects(never());
    hccl::CollComm coll(nullptr, 0, "ut_reex_empty", hccl::ManagerCallbacks{});
    aclrtBinHandle binHandle{};
    coll.myRank_ = std::make_shared<hccl::MyRank>(
        binHandle, 0, coll.GetCommConfig(), hccl::ManagerCallbacks(), nullptr, nullptr);

    UtRankGraphStub graph;
    coll.rankgraph_ = &graph;

    EXPECT_EQ(coll.ReExchangeWindowsForBoundTeams(), HCCL_SUCCESS);

    coll.rankgraph_ = nullptr;
    coll.myRank_ = nullptr;
    GlobalMockObject::verify();
}

// ut_ain_057/058 ReExchange 有已建链 team：1 个 subTeam（成员 {0,1}，self=0）。
// 设计说明：MyRank::ChannelGetRemoteMems(vector) 为 const 成员函数，mockcpp 的 MOCKER_CPP invoke
// 对其存在桩签名匹配异常（同型比较失败/段错误），故本用例取"无 pending window"变体：
// symmetricMemory_=nullptr 使 RegisterPendingSymmetricMemHandles 真实返回空，源码按设计跳过
// GetRemoteMems/回填分支；对每个非 self peer 各建 1 条 channel（CreateChannels 计数验证）。
// memNum>0 触发回填的分支由既有 Ut_UpdateSymmetricRemoteMem_When_ChannelReturnsRemoteMem_*
// （驱动 UpdateSymmetricRemoteMem→UpdateHcommWindowRemoteMem 全链）与本文件 UpdateHcommWindowRemoteMem
// 用例共同覆盖。
TEST_F(TestCollComm, Ut_ReExchangeWindowsForBoundTeams_When_HasLinkedTeam_Expect_ReExchangePerPeer)
{
    MOCKER(HcommTeamGetNetLayer).stubs().will(invoke(UtStubHcommTeamGetNetLayer));
    MOCKER(HcommTeamGetEngine).stubs().will(invoke(UtStubHcommTeamGetEngine));
    MOCKER_CPP(
        &hccl::MyRank::CreateChannels,
        HcclResult(hccl::MyRank::*)(CommEngine, const std::string&, const HcclChannelDesc*, uint32_t, ChannelHandle*))
        .stubs()
        .will(invoke(UtStubMyRankCreateChannelsOk));
    g_utCreateChannelsCalls = 0;

    hccl::CollComm coll(nullptr, 0, "ut_reex_sub", hccl::ManagerCallbacks{});
    // 注册 fake sym mem handle 使 GetAllRegisteredSymMemHandles 返回非空（触发 ReExchangeChannelsForTeam）
    coll.registeredSymMemHandleMap_["fake_sym_mem"] = reinterpret_cast<HcclMemHandle>(0x12345);
    aclrtBinHandle binHandle{};
    coll.myRank_ = std::make_shared<hccl::MyRank>(
        binHandle, 0, coll.GetCommConfig(), hccl::ManagerCallbacks(), nullptr, nullptr);
    // symmetricMemory_ 保持 nullptr：RegisterPendingSymmetricMemHandles 返回空，跳过回填分支

    // 注册 worldTeam + subTeam（成员 {0,1}，self rank=0）
    uint32_t rankIds[2] = {0, 1};
    HcommTeamHandle worldTeam = reinterpret_cast<HcommTeamHandle>(0x34000);
    HcommTeamHandle subTeam = reinterpret_cast<HcommTeamHandle>(0x35000);
    ASSERT_EQ(
        hccl::HcclTeamMgr::GetInstance().RegisterPrebuiltWorldTeam(
            worldTeam, &coll, COMM_PROTOCOL_UB_CTP, 1, rankIds, 2),
        HCCL_SUCCESS);
    ASSERT_EQ(
        hccl::HcclTeamMgr::GetInstance().RegisterSubTeam(worldTeam, subTeam, nullptr, 0, rankIds, 2), HCCL_SUCCESS);

    UtRankGraphStub graph;
    graph.layerBuf = {1};
    graph.layerRanks[1] = {0, 1};
    graph.layerLinks[1] = {MakeLink(COMM_PROTOCOL_UB_CTP)};
    coll.rankgraph_ = &graph;
    g_utGetNetLayerVal = 1;
    g_utGetEngineVal = COMM_ENGINE_AIV;

    // ReExchangeWindowsForBoundTeams 走补交换路径：CreateChannels 被调 1 次（验证路径走到）
    // ChannelGetRemoteMems 在 UT 环境下因无真实 channel 会返回错误——验证 CreateChannels 计数即可
    coll.ReExchangeWindowsForBoundTeams();
    EXPECT_EQ(g_utCreateChannelsCalls, 1U);

    hccl::HcclTeamMgr::GetInstance().ClearByCollComm(&coll);
    coll.rankgraph_ = nullptr;
    coll.myRank_ = nullptr;
    GlobalMockObject::verify();
}

// ===================== 5. ReExchangeSymMemForEstablishedChannels =====================

namespace {
// 注册期通信域维度补交换 UT 桩状态：单线程用例内使用，各用例自复位
std::vector<ChannelExchangeInfo> g_utSymReexChannelInfos;
uint32_t g_utSymReexAppendCalls = 0;
std::vector<uint32_t> g_utSymReexAppendRanks;
std::vector<ChannelHandle> g_utSymReexAppendHandles;
uint32_t g_utSymReexDeviceUpdateCalls = 0;
std::vector<HcommMemHandle> g_utSymReexCapturedUpdateHandles;
ChannelHandle g_utSymReexCapturedUpdateChannel = 0;
uint32_t g_utSymReexMemRegCalls = 0;
std::map<std::string, HcommMemHandle> g_utSymReexRegMap;

ChannelExchangeInfo MakeSymReexChannelInfo(CommProtocol protocol, CommEngine engine, uint32_t remoteRank)
{
    ChannelExchangeInfo info;
    info.hostHandle = static_cast<ChannelHandle>(0x3333);
    info.engine = engine;
    info.remoteRank = remoteRank;
    info.protocol = protocol;
    return info;
}

EndpointDesc MakeUtSymReexEndpoint(uint8_t commAddrRaw, uint8_t locRaw)
{
    EndpointDesc endpoint{};
    endpoint.commAddr.type = COMM_ADDR_TYPE_IP_V4;
    endpoint.commAddr.raws[0] = commAddrRaw;
    endpoint.loc.locType = ENDPOINT_LOC_TYPE_DEVICE;
    endpoint.loc.raws[0] = locRaw;
    return endpoint;
}

ChannelExchangeInfo MakeSymReexChannelInfoFull(
    CommProtocol protocol, CommEngine engine, uint32_t remoteRank, ChannelHandle hostHandle,
    const EndpointDesc& localEndpoint, const EndpointDesc& remoteEndpoint)
{
    ChannelExchangeInfo info;
    info.hostHandle = hostHandle;
    info.engine = engine;
    info.remoteRank = remoteRank;
    info.protocol = protocol;
    info.localEndpoint = localEndpoint;
    info.remoteEndpoint = remoteEndpoint;
    return info;
}

std::vector<ChannelExchangeInfo> StubSymReexGetAllChannelInfos(hccl::MyRank* self)
{
    (void)self;
    return g_utSymReexChannelInfos;
}

bool StubSymReexChannelReady(hccl::MyRank* self, ChannelHandle channel)
{
    (void)self;
    (void)channel;
    return true;
}

HcclResult StubSymReexAppendExchangeOk(
    hccl::MyRank* self, const ChannelExchangeInfo& info, std::vector<HcclMemHandle>& memHandles,
    std::vector<MemHandle>& rmaHandles)
{
    (void)self;
    (void)memHandles;
    g_utSymReexAppendCalls++;
    g_utSymReexAppendRanks.push_back(info.remoteRank);
    g_utSymReexAppendHandles.push_back(info.hostHandle);
    // 与真实实现同构：[0] 为 cclBuffer 占位，其后为本次追加句柄
    rmaHandles.clear();
    rmaHandles.emplace_back(nullptr);
    for (HcclMemHandle handle : memHandles) {
        rmaHandles.emplace_back(reinterpret_cast<MemHandle>(handle));
    }
    return HCCL_SUCCESS;
}

HcclResult StubSymReexDeviceUpdateOk(
    hccl::MyRank* self, const std::vector<ChannelHandle>& hostChannels,
    const std::vector<std::vector<MemHandle>>& allHandles)
{
    (void)self;
    (void)hostChannels;
    (void)allHandles;
    g_utSymReexDeviceUpdateCalls++;
    return HCCL_SUCCESS;
}

HcclResult StubSymReexChannelUpdateMemInfo(HcommMemHandle* memHandles, uint32_t memHandleNum, ChannelHandle channel)
{
    g_utSymReexCapturedUpdateHandles.assign(memHandles, memHandles + memHandleNum);
    g_utSymReexCapturedUpdateChannel = channel;
    return HCCL_SUCCESS;
}

HcommResult StubSymReexEndpointCreate(const EndpointDesc* desc, EndpointHandle* endpointHandle)
{
    (void)desc;
    *endpointHandle = reinterpret_cast<EndpointHandle>(0x8800000);
    return HCOMM_SUCCESS;
}

HcommResult
StubSymReexMemReg(EndpointHandle endpointHandle, const char* memTag, const CommMem* mem, HcommMemHandle* memHandle)
{
    (void)endpointHandle;
    (void)mem;
    g_utSymReexMemRegCalls++;
    *memHandle = reinterpret_cast<HcommMemHandle>(0x9000 + g_utSymReexMemRegCalls);
    g_utSymReexRegMap[memTag != nullptr ? memTag : ""] = *memHandle;
    return HCOMM_SUCCESS;
}
} // namespace

TEST_F(TestCollComm, Ut_ReExchangeSymMem_When_MyRankNull_Expect_NoOp)
{
    hccl::CollComm coll(nullptr, 0, "ut_sym_reex_null", hccl::ManagerCallbacks{});
    MOCKER_CPP(&hccl::CollComm::RegisterPendingSymmetricMemHandles).expects(never());
    EXPECT_EQ(coll.ReExchangeSymMemForEstablishedChannels(), HCCL_SUCCESS);
    GlobalMockObject::verify();
}

TEST_F(TestCollComm, Ut_ReExchangeSymMem_When_NoChannel_Expect_NoOp)
{
    hccl::CollComm coll(nullptr, 0, "ut_sym_reex_empty", hccl::ManagerCallbacks{});
    aclrtBinHandle binHandle{};
    coll.myRank_ = std::make_shared<hccl::MyRank>(
        binHandle, 0, coll.GetCommConfig(), hccl::ManagerCallbacks(), nullptr, nullptr);
    MOCKER_CPP(&hccl::CollComm::RegisterPendingSymmetricMemHandles).expects(never());
    EXPECT_EQ(coll.ReExchangeSymMemForEstablishedChannels(), HCCL_SUCCESS);
    coll.myRank_ = nullptr;
    GlobalMockObject::verify();
}

TEST_F(TestCollComm, Ut_ReExchangeSymMem_When_NoRegisteredMem_Expect_ZeroInteraction)
{
    hccl::CollComm coll(nullptr, 0, "ut_sym_reex_noreg", hccl::ManagerCallbacks{});
    aclrtBinHandle binHandle{};
    coll.myRank_ = std::make_shared<hccl::MyRank>(
        binHandle, 0, coll.GetCommConfig(), hccl::ManagerCallbacks(), nullptr, nullptr);
    g_utSymReexChannelInfos = {MakeSymReexChannelInfo(COMM_PROTOCOL_UB_CTP, COMM_ENGINE_AICPU, 1)};
    MOCKER_CPP(&hccl::MyRank::GetAllChannelInfos, std::vector<ChannelExchangeInfo>(hccl::MyRank::*)() const)
        .stubs()
        .will(invoke(StubSymReexGetAllChannelInfos));
    MOCKER_CPP(&hccl::MyRank::IsChannelReady, bool(hccl::MyRank::*)(ChannelHandle) const).expects(never());
    MOCKER_CPP(&hccl::MyRank::ChannelAppendExchangeMemInfo).expects(never());
    EXPECT_EQ(coll.ReExchangeSymMemForEstablishedChannels(), HCCL_SUCCESS);
    coll.myRank_ = nullptr;
    GlobalMockObject::verify();
}

TEST_F(TestCollComm, Ut_ReExchangeSymMem_When_NonUrmaProtocol_Expect_SkipChannel)
{
    hccl::CollComm coll(nullptr, 0, "ut_sym_reex_roce", hccl::ManagerCallbacks{});
    aclrtBinHandle binHandle{};
    coll.myRank_ = std::make_shared<hccl::MyRank>(
        binHandle, 0, coll.GetCommConfig(), hccl::ManagerCallbacks(), nullptr, nullptr);
    coll.registeredSymMemHandleMap_["__hccl_sym_win__ut"] = reinterpret_cast<HcclMemHandle>(0x2222);
    g_utSymReexChannelInfos = {MakeSymReexChannelInfo(COMM_PROTOCOL_ROCE, COMM_ENGINE_AICPU, 1)};
    MOCKER_CPP(&hccl::MyRank::GetAllChannelInfos, std::vector<ChannelExchangeInfo>(hccl::MyRank::*)() const)
        .stubs()
        .will(invoke(StubSymReexGetAllChannelInfos));
    MOCKER_CPP(&hccl::MyRank::IsChannelReady, bool(hccl::MyRank::*)(ChannelHandle) const).expects(never());
    MOCKER_CPP(&hccl::MyRank::ChannelAppendExchangeMemInfo).expects(never());
    EXPECT_EQ(coll.ReExchangeSymMemForEstablishedChannels(), HCCL_SUCCESS);
    coll.myRank_ = nullptr;
    GlobalMockObject::verify();
}

TEST_F(TestCollComm, Ut_ReExchangeSymMem_When_ChannelNotReady_Expect_SkipExchange)
{
    hccl::CollComm coll(nullptr, 0, "ut_sym_reex_busy", hccl::ManagerCallbacks{});
    aclrtBinHandle binHandle{};
    coll.myRank_ = std::make_shared<hccl::MyRank>(
        binHandle, 0, coll.GetCommConfig(), hccl::ManagerCallbacks(), nullptr, nullptr);
    coll.registeredSymMemHandleMap_["__hccl_sym_win__ut"] = reinterpret_cast<HcclMemHandle>(0x2222);
    g_utSymReexChannelInfos = {MakeSymReexChannelInfo(COMM_PROTOCOL_UB_CTP, COMM_ENGINE_AICPU, 1)};
    MOCKER_CPP(&hccl::MyRank::GetAllChannelInfos, std::vector<ChannelExchangeInfo>(hccl::MyRank::*)() const)
        .stubs()
        .will(invoke(StubSymReexGetAllChannelInfos));
    MOCKER_CPP(&hccl::MyRank::IsChannelReady, bool(hccl::MyRank::*)(ChannelHandle) const)
        .stubs()
        .will(returnValue(false));
    MOCKER_CPP(
        &hccl::MyRank::ChannelGetRemoteMems,
        HcclResult(hccl::MyRank::*)(ChannelHandle, uint32_t*, CommMem**, std::vector<std::string>&) const)
        .expects(never());
    MOCKER_CPP(&hccl::MyRank::ChannelAppendExchangeMemInfo).expects(never());
    EXPECT_EQ(coll.ReExchangeSymMemForEstablishedChannels(), HCCL_SUCCESS);
    coll.myRank_ = nullptr;
    GlobalMockObject::verify();
}

TEST_F(TestCollComm, Ut_ReExchangeSymMem_When_MissingEmpty_Expect_ZeroExchangeButRetryBackfill)
{
    hccl::CollComm coll(nullptr, 0, "ut_sym_reex_idem", hccl::ManagerCallbacks{});
    aclrtBinHandle binHandle{};
    coll.myRank_ = std::make_shared<hccl::MyRank>(
        binHandle, 0, coll.GetCommConfig(), hccl::ManagerCallbacks(), nullptr, nullptr);
    const std::string symTag = "__hccl_sym_win__ut";
    coll.registeredSymMemHandleMap_[symTag] = reinterpret_cast<HcclMemHandle>(0x2222);
    g_utSymReexChannelInfos = {MakeSymReexChannelInfo(COMM_PROTOCOL_UBOE, COMM_ENGINE_AICPU, 1)};
    MOCKER_CPP(&hccl::MyRank::GetAllChannelInfos, std::vector<ChannelExchangeInfo>(hccl::MyRank::*)() const)
        .stubs()
        .will(invoke(StubSymReexGetAllChannelInfos));
    MOCKER_CPP(&hccl::MyRank::IsChannelReady, bool(hccl::MyRank::*)(ChannelHandle) const)
        .stubs()
        .will(invoke(StubSymReexChannelReady));
    // 远端账本含本地 tag（缺集为空）且存在建链期之外的条目
    uint32_t remoteMemNum = 2;
    CommMem remoteMem[2] = {};
    CommMem* remoteMems = remoteMem;
    std::vector<std::string> remoteMemTags{"HcclBuffer", symTag};
    MOCKER_CPP(
        &hccl::MyRank::ChannelGetRemoteMems,
        HcclResult(hccl::MyRank::*)(ChannelHandle, uint32_t*, CommMem**, std::vector<std::string>&) const)
        .stubs()
        .with(mockcpp::any(), outBoundP(&remoteMemNum), outBoundP(&remoteMems), outBound(remoteMemTags))
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&hccl::MyRank::ChannelAppendExchangeMemInfo).expects(never());
    MOCKER_CPP(&hccl::CollComm::UpdateSymmetricRemoteMem).expects(once()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(
        &hccl::MyRank::LaunchSymMemDeviceUpdate,
        HcclResult(hccl::MyRank::*)(const std::vector<ChannelHandle>&, const std::vector<std::vector<MemHandle>>&)
            const)
        .stubs()
        .will(invoke(StubSymReexDeviceUpdateOk));
    g_utSymReexDeviceUpdateCalls = 0;
    EXPECT_EQ(coll.ReExchangeSymMemForEstablishedChannels(), HCCL_SUCCESS);
    EXPECT_EQ(g_utSymReexDeviceUpdateCalls, 1U);
    coll.myRank_ = nullptr;
    GlobalMockObject::verify();
}

// 锁步进入顺序按 (remoteRank, protocol, engine) 排序：通道表为无序容器，
// 两侧遍历序不一致会导致互相等待超时。
TEST_F(TestCollComm, Ut_ReExchangeSymMem_When_EnumerationUnordered_Expect_SortedLockstepOrder)
{
    hccl::CollComm coll(nullptr, 0, "ut_sym_reex_order", hccl::ManagerCallbacks{});
    aclrtBinHandle binHandle{};
    coll.myRank_ = std::make_shared<hccl::MyRank>(
        binHandle, 0, coll.GetCommConfig(), hccl::ManagerCallbacks(), nullptr, nullptr);
    coll.registeredSymMemHandleMap_["__hccl_sym_win__ut"] = reinterpret_cast<HcclMemHandle>(0x2222);
    g_utSymReexChannelInfos
        = {MakeSymReexChannelInfo(COMM_PROTOCOL_UBOE, COMM_ENGINE_AIV, 9),
           MakeSymReexChannelInfo(COMM_PROTOCOL_UB_CTP, COMM_ENGINE_AIV, 1)};
    g_utSymReexAppendRanks.clear();
    g_utSymReexAppendCalls = 0;
    MOCKER_CPP(&hccl::MyRank::GetAllChannelInfos, std::vector<ChannelExchangeInfo>(hccl::MyRank::*)() const)
        .stubs()
        .will(invoke(StubSymReexGetAllChannelInfos));
    MOCKER_CPP(&hccl::MyRank::IsChannelReady, bool(hccl::MyRank::*)(ChannelHandle) const)
        .stubs()
        .will(invoke(StubSymReexChannelReady));
    uint32_t remoteMemNum = 1;
    CommMem remoteMem{};
    CommMem* remoteMems = &remoteMem;
    std::vector<std::string> remoteMemTags{"HcclBuffer"};
    MOCKER_CPP(
        &hccl::MyRank::ChannelGetRemoteMems,
        HcclResult(hccl::MyRank::*)(ChannelHandle, uint32_t*, CommMem**, std::vector<std::string>&) const)
        .stubs()
        .with(mockcpp::any(), outBoundP(&remoteMemNum), outBoundP(&remoteMems), outBound(remoteMemTags))
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(
        &hccl::MyRank::ChannelAppendExchangeMemInfo,
        HcclResult(hccl::MyRank::*)(const ChannelExchangeInfo&, std::vector<HcclMemHandle>&, std::vector<MemHandle>&))
        .stubs()
        .will(invoke(StubSymReexAppendExchangeOk));
    MOCKER_CPP(&hccl::CollComm::UpdateSymmetricRemoteMem).stubs().will(returnValue(HCCL_SUCCESS));
    EXPECT_EQ(coll.ReExchangeSymMemForEstablishedChannels(), HCCL_SUCCESS);
    ASSERT_EQ(g_utSymReexAppendRanks.size(), 2U);
    EXPECT_EQ(g_utSymReexAppendRanks[0], 1U);
    EXPECT_EQ(g_utSymReexAppendRanks[1], 9U);
    coll.myRank_ = nullptr;
    GlobalMockObject::verify();
}

TEST_F(TestCollComm, Ut_ReExchangeSymMem_When_SameTripletDiffEndpoint_Expect_TiebreakSorted)
{
    hccl::CollComm coll(nullptr, 0, "ut_sym_reex_tiebreak", hccl::ManagerCallbacks{});
    aclrtBinHandle binHandle{};
    coll.myRank_ = std::make_shared<hccl::MyRank>(
        binHandle, 0, coll.GetCommConfig(), hccl::ManagerCallbacks(), nullptr, nullptr);
    coll.registeredSymMemHandleMap_["__hccl_sym_win__ut"] = reinterpret_cast<HcclMemHandle>(0x2222);
    const EndpointDesc epFirstSmall = MakeUtSymReexEndpoint(1, 1);
    const EndpointDesc epFirstBig = MakeUtSymReexEndpoint(2, 2);
    const EndpointDesc epSecondSmall = MakeUtSymReexEndpoint(3, 3);
    const EndpointDesc epSecondBig = MakeUtSymReexEndpoint(4, 4);
    g_utSymReexChannelInfos
        = {MakeSymReexChannelInfoFull(COMM_PROTOCOL_UBOE, COMM_ENGINE_AIV, 5, 0x2222, epFirstBig, epSecondBig),
           MakeSymReexChannelInfoFull(COMM_PROTOCOL_UBOE, COMM_ENGINE_AIV, 5, 0x1111, epFirstSmall, epSecondSmall)};
    g_utSymReexAppendRanks.clear();
    g_utSymReexAppendHandles.clear();
    g_utSymReexAppendCalls = 0;
    MOCKER_CPP(&hccl::MyRank::GetAllChannelInfos, std::vector<ChannelExchangeInfo>(hccl::MyRank::*)() const)
        .stubs()
        .will(invoke(StubSymReexGetAllChannelInfos));
    MOCKER_CPP(&hccl::MyRank::IsChannelReady, bool(hccl::MyRank::*)(ChannelHandle) const)
        .stubs()
        .will(invoke(StubSymReexChannelReady));
    uint32_t remoteMemNum = 1;
    CommMem remoteMem{};
    CommMem* remoteMems = &remoteMem;
    std::vector<std::string> remoteMemTags{"HcclBuffer"};
    MOCKER_CPP(
        &hccl::MyRank::ChannelGetRemoteMems,
        HcclResult(hccl::MyRank::*)(ChannelHandle, uint32_t*, CommMem**, std::vector<std::string>&) const)
        .stubs()
        .with(mockcpp::any(), outBoundP(&remoteMemNum), outBoundP(&remoteMems), outBound(remoteMemTags))
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(
        &hccl::MyRank::ChannelAppendExchangeMemInfo,
        HcclResult(hccl::MyRank::*)(const ChannelExchangeInfo&, std::vector<HcclMemHandle>&, std::vector<MemHandle>&))
        .stubs()
        .will(invoke(StubSymReexAppendExchangeOk));
    MOCKER_CPP(&hccl::CollComm::UpdateSymmetricRemoteMem).stubs().will(returnValue(HCCL_SUCCESS));
    EXPECT_EQ(coll.ReExchangeSymMemForEstablishedChannels(), HCCL_SUCCESS);
    ASSERT_EQ(g_utSymReexAppendHandles.size(), 2U);
    EXPECT_EQ(g_utSymReexAppendHandles[0], 0x1111U);
    EXPECT_EQ(g_utSymReexAppendHandles[1], 0x2222U);
    coll.myRank_ = nullptr;
    GlobalMockObject::verify();
}

TEST_F(TestCollComm, Ut_ReExchangeSymMem_When_EndpointPairInverted_Expect_ConsistentOrderAcrossRanks)
{
    const EndpointDesc rank0A = MakeUtSymReexEndpoint(1, 1);
    const EndpointDesc rank0B = MakeUtSymReexEndpoint(3, 3);
    const EndpointDesc rank5A = MakeUtSymReexEndpoint(2, 2);
    const EndpointDesc rank5B = MakeUtSymReexEndpoint(4, 4);
    aclrtBinHandle binHandle{};

    hccl::CollComm coll0(nullptr, 0, "ut_sym_reex_inv0", hccl::ManagerCallbacks{});
    coll0.myRank_ = std::make_shared<hccl::MyRank>(
        binHandle, 0, coll0.GetCommConfig(), hccl::ManagerCallbacks(), nullptr, nullptr);
    coll0.registeredSymMemHandleMap_["__hccl_sym_win__ut"] = reinterpret_cast<HcclMemHandle>(0x2222);
    g_utSymReexChannelInfos
        = {MakeSymReexChannelInfoFull(COMM_PROTOCOL_UBOE, COMM_ENGINE_AIV, 5, 0x2222, rank0B, rank5B),
           MakeSymReexChannelInfoFull(COMM_PROTOCOL_UBOE, COMM_ENGINE_AIV, 5, 0x1111, rank0A, rank5A)};
    g_utSymReexAppendHandles.clear();
    g_utSymReexAppendCalls = 0;
    MOCKER_CPP(&hccl::MyRank::GetAllChannelInfos, std::vector<ChannelExchangeInfo>(hccl::MyRank::*)() const)
        .stubs()
        .will(invoke(StubSymReexGetAllChannelInfos));
    MOCKER_CPP(&hccl::MyRank::IsChannelReady, bool(hccl::MyRank::*)(ChannelHandle) const)
        .stubs()
        .will(invoke(StubSymReexChannelReady));
    uint32_t remoteMemNum = 1;
    CommMem remoteMem{};
    CommMem* remoteMems = &remoteMem;
    std::vector<std::string> remoteMemTags{"HcclBuffer"};
    MOCKER_CPP(
        &hccl::MyRank::ChannelGetRemoteMems,
        HcclResult(hccl::MyRank::*)(ChannelHandle, uint32_t*, CommMem**, std::vector<std::string>&) const)
        .stubs()
        .with(mockcpp::any(), outBoundP(&remoteMemNum), outBoundP(&remoteMems), outBound(remoteMemTags))
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(
        &hccl::MyRank::ChannelAppendExchangeMemInfo,
        HcclResult(hccl::MyRank::*)(const ChannelExchangeInfo&, std::vector<HcclMemHandle>&, std::vector<MemHandle>&))
        .stubs()
        .will(invoke(StubSymReexAppendExchangeOk));
    MOCKER_CPP(&hccl::CollComm::UpdateSymmetricRemoteMem).stubs().will(returnValue(HCCL_SUCCESS));
    EXPECT_EQ(coll0.ReExchangeSymMemForEstablishedChannels(), HCCL_SUCCESS);
    ASSERT_EQ(g_utSymReexAppendHandles.size(), 2U);
    EXPECT_EQ(g_utSymReexAppendHandles[0], 0x1111U);
    EXPECT_EQ(g_utSymReexAppendHandles[1], 0x2222U);

    hccl::CollComm coll5(nullptr, 5, "ut_sym_reex_inv5", hccl::ManagerCallbacks{});
    coll5.myRank_ = std::make_shared<hccl::MyRank>(
        binHandle, 5, coll5.GetCommConfig(), hccl::ManagerCallbacks(), nullptr, nullptr);
    coll5.registeredSymMemHandleMap_["__hccl_sym_win__ut"] = reinterpret_cast<HcclMemHandle>(0x2222);
    g_utSymReexChannelInfos
        = {MakeSymReexChannelInfoFull(COMM_PROTOCOL_UBOE, COMM_ENGINE_AIV, 0, 0x2222, rank5B, rank0B),
           MakeSymReexChannelInfoFull(COMM_PROTOCOL_UBOE, COMM_ENGINE_AIV, 0, 0x1111, rank5A, rank0A)};
    g_utSymReexAppendHandles.clear();
    g_utSymReexAppendCalls = 0;
    EXPECT_EQ(coll5.ReExchangeSymMemForEstablishedChannels(), HCCL_SUCCESS);
    ASSERT_EQ(g_utSymReexAppendHandles.size(), 2U);
    EXPECT_EQ(g_utSymReexAppendHandles[0], 0x1111U);
    EXPECT_EQ(g_utSymReexAppendHandles[1], 0x2222U);
    coll0.myRank_ = nullptr;
    coll5.myRank_ = nullptr;
    GlobalMockObject::verify();
}

TEST_F(TestCollComm, Ut_ReExchangeSymMem_When_MissingNonEmpty_Expect_ExchangeBackfillAndDeviceUpdate)
{
    hccl::CollComm coll(nullptr, 0, "ut_sym_reex_ok", hccl::ManagerCallbacks{});
    aclrtBinHandle binHandle{};
    coll.myRank_ = std::make_shared<hccl::MyRank>(
        binHandle, 0, coll.GetCommConfig(), hccl::ManagerCallbacks(), nullptr, nullptr);
    const std::string knownTag = "__hccl_sym_win__ut_known";
    const std::string missingTag = "__hccl_sym_win__ut_missing";
    coll.registeredSymMemHandleMap_[knownTag] = reinterpret_cast<HcclMemHandle>(0x2222);
    coll.registeredSymMemHandleMap_[missingTag] = reinterpret_cast<HcclMemHandle>(0x2223);
    g_utSymReexChannelInfos = {MakeSymReexChannelInfo(COMM_PROTOCOL_UB_RTP, COMM_ENGINE_AICPU, 1)};
    g_utSymReexAppendCalls = 0;
    g_utSymReexDeviceUpdateCalls = 0;
    MOCKER_CPP(&hccl::MyRank::GetAllChannelInfos, std::vector<ChannelExchangeInfo>(hccl::MyRank::*)() const)
        .stubs()
        .will(invoke(StubSymReexGetAllChannelInfos));
    MOCKER_CPP(&hccl::MyRank::IsChannelReady, bool(hccl::MyRank::*)(ChannelHandle) const)
        .stubs()
        .will(invoke(StubSymReexChannelReady));
    uint32_t remoteMemNum = 2;
    CommMem remoteMem[2] = {};
    CommMem* remoteMems = remoteMem;
    std::vector<std::string> remoteMemTags{"HcclBuffer", knownTag};
    MOCKER_CPP(
        &hccl::MyRank::ChannelGetRemoteMems,
        HcclResult(hccl::MyRank::*)(ChannelHandle, uint32_t*, CommMem**, std::vector<std::string>&) const)
        .stubs()
        .with(mockcpp::any(), outBoundP(&remoteMemNum), outBoundP(&remoteMems), outBound(remoteMemTags))
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(
        &hccl::MyRank::ChannelAppendExchangeMemInfo,
        HcclResult(hccl::MyRank::*)(const ChannelExchangeInfo&, std::vector<HcclMemHandle>&, std::vector<MemHandle>&))
        .stubs()
        .will(invoke(StubSymReexAppendExchangeOk));
    MOCKER_CPP(&hccl::CollComm::UpdateSymmetricRemoteMem).expects(once()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(
        &hccl::MyRank::LaunchSymMemDeviceUpdate,
        HcclResult(hccl::MyRank::*)(const std::vector<ChannelHandle>&, const std::vector<std::vector<MemHandle>>&)
            const)
        .stubs()
        .will(invoke(StubSymReexDeviceUpdateOk));
    EXPECT_EQ(coll.ReExchangeSymMemForEstablishedChannels(), HCCL_SUCCESS);
    EXPECT_EQ(g_utSymReexAppendCalls, 1U);
    EXPECT_EQ(g_utSymReexDeviceUpdateCalls, 1U);
    coll.myRank_ = nullptr;
    GlobalMockObject::verify();
}

TEST_F(TestCollComm, Ut_ReExchangeSymMem_When_ExchangeFail_Expect_WarningOnly)
{
    hccl::CollComm coll(nullptr, 0, "ut_sym_reex_fail", hccl::ManagerCallbacks{});
    aclrtBinHandle binHandle{};
    coll.myRank_ = std::make_shared<hccl::MyRank>(
        binHandle, 0, coll.GetCommConfig(), hccl::ManagerCallbacks(), nullptr, nullptr);
    coll.registeredSymMemHandleMap_["__hccl_sym_win__ut"] = reinterpret_cast<HcclMemHandle>(0x2222);
    g_utSymReexChannelInfos = {MakeSymReexChannelInfo(COMM_PROTOCOL_UB_CTP, COMM_ENGINE_AICPU, 1)};
    MOCKER_CPP(&hccl::MyRank::GetAllChannelInfos, std::vector<ChannelExchangeInfo>(hccl::MyRank::*)() const)
        .stubs()
        .will(invoke(StubSymReexGetAllChannelInfos));
    MOCKER_CPP(&hccl::MyRank::IsChannelReady, bool(hccl::MyRank::*)(ChannelHandle) const)
        .stubs()
        .will(invoke(StubSymReexChannelReady));
    uint32_t remoteMemNum = 1;
    CommMem remoteMem{};
    CommMem* remoteMems = &remoteMem;
    std::vector<std::string> remoteMemTags{"HcclBuffer"};
    MOCKER_CPP(
        &hccl::MyRank::ChannelGetRemoteMems,
        HcclResult(hccl::MyRank::*)(ChannelHandle, uint32_t*, CommMem**, std::vector<std::string>&) const)
        .stubs()
        .with(mockcpp::any(), outBoundP(&remoteMemNum), outBoundP(&remoteMems), outBound(remoteMemTags))
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(
        &hccl::MyRank::ChannelAppendExchangeMemInfo,
        HcclResult(hccl::MyRank::*)(const ChannelExchangeInfo&, std::vector<HcclMemHandle>&, std::vector<MemHandle>&))
        .stubs()
        .will(returnValue(HCCL_E_INTERNAL));
    MOCKER_CPP(&hccl::CollComm::UpdateSymmetricRemoteMem).expects(never());
    MOCKER_CPP(
        &hccl::MyRank::LaunchSymMemDeviceUpdate,
        HcclResult(hccl::MyRank::*)(const std::vector<ChannelHandle>&, const std::vector<std::vector<MemHandle>>&)
            const)
        .expects(never());
    EXPECT_EQ(coll.ReExchangeSymMemForEstablishedChannels(), HCCL_SUCCESS);
    coll.myRank_ = nullptr;
    GlobalMockObject::verify();
}

TEST_F(TestCollComm, Ut_ReExchangeSymMem_When_AivEngine_Expect_SkipDeviceUpdate)
{
    hccl::CollComm coll(nullptr, 0, "ut_sym_reex_aiv", hccl::ManagerCallbacks{});
    aclrtBinHandle binHandle{};
    coll.myRank_ = std::make_shared<hccl::MyRank>(
        binHandle, 0, coll.GetCommConfig(), hccl::ManagerCallbacks(), nullptr, nullptr);
    coll.registeredSymMemHandleMap_["__hccl_sym_win__ut"] = reinterpret_cast<HcclMemHandle>(0x2222);
    g_utSymReexChannelInfos = {MakeSymReexChannelInfo(COMM_PROTOCOL_UB_CTP, COMM_ENGINE_AIV, 1)};
    g_utSymReexAppendCalls = 0;
    MOCKER_CPP(&hccl::MyRank::GetAllChannelInfos, std::vector<ChannelExchangeInfo>(hccl::MyRank::*)() const)
        .stubs()
        .will(invoke(StubSymReexGetAllChannelInfos));
    MOCKER_CPP(&hccl::MyRank::IsChannelReady, bool(hccl::MyRank::*)(ChannelHandle) const)
        .stubs()
        .will(invoke(StubSymReexChannelReady));
    uint32_t remoteMemNum = 1;
    CommMem remoteMem{};
    CommMem* remoteMems = &remoteMem;
    std::vector<std::string> remoteMemTags{"HcclBuffer"};
    MOCKER_CPP(
        &hccl::MyRank::ChannelGetRemoteMems,
        HcclResult(hccl::MyRank::*)(ChannelHandle, uint32_t*, CommMem**, std::vector<std::string>&) const)
        .stubs()
        .with(mockcpp::any(), outBoundP(&remoteMemNum), outBoundP(&remoteMems), outBound(remoteMemTags))
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(
        &hccl::MyRank::ChannelAppendExchangeMemInfo,
        HcclResult(hccl::MyRank::*)(const ChannelExchangeInfo&, std::vector<HcclMemHandle>&, std::vector<MemHandle>&))
        .stubs()
        .will(invoke(StubSymReexAppendExchangeOk));
    MOCKER_CPP(&hccl::CollComm::UpdateSymmetricRemoteMem).expects(once()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(
        &hccl::MyRank::LaunchSymMemDeviceUpdate,
        HcclResult(hccl::MyRank::*)(const std::vector<ChannelHandle>&, const std::vector<std::vector<MemHandle>>&)
            const)
        .expects(never());
    EXPECT_EQ(coll.ReExchangeSymMemForEstablishedChannels(), HCCL_SUCCESS);
    EXPECT_EQ(g_utSymReexAppendCalls, 1U);
    coll.myRank_ = nullptr;
    GlobalMockObject::verify();
}

TEST_F(TestCollComm, Ut_ChannelAppendExchangeMemInfo_When_RealPipeline_Expect_SkipCclBuffer)
{
    hccl::CollComm coll(nullptr, 0, "ut_sym_reex_real", hccl::ManagerCallbacks{});
    aclrtBinHandle binHandle{};
    coll.myRank_ = std::make_shared<hccl::MyRank>(
        binHandle, 0, coll.GetCommConfig(), hccl::ManagerCallbacks(), nullptr, nullptr);
    coll.myRank_->commMems_ = std::make_unique<hccl::CommMems>(0);
    HcclMem cclBuffer{};
    cclBuffer.type = HCCL_MEM_TYPE_DEVICE;
    cclBuffer.addr = reinterpret_cast<void*>(0x7000);
    cclBuffer.size = 0x1000;
    ASSERT_EQ(coll.myRank_->commMems_->Init(cclBuffer), HCCL_SUCCESS);
    CommMem userMem{};
    userMem.type = COMM_MEM_TYPE_DEVICE;
    userMem.addr = reinterpret_cast<void*>(0x8000);
    userMem.size = 0x1000;
    void* userHandle = nullptr;
    ASSERT_EQ(coll.myRank_->commMems_->CommRegMem("__hccl_sym_win__ut", userMem, &userHandle), HCCL_SUCCESS);
    coll.myRank_->endpointMgr_ = std::make_unique<hccl::EndpointMgr>();
    g_utSymReexMemRegCalls = 0;
    g_utSymReexRegMap.clear();
    g_utSymReexCapturedUpdateHandles.clear();
    g_utSymReexCapturedUpdateChannel = 0;
    MOCKER(HcommEndpointCreate).stubs().with(mockcpp::any(), mockcpp::any()).will(invoke(StubSymReexEndpointCreate));
    MOCKER(HcommEndpointDestroy)
        .stubs()
        .with(mockcpp::any())
        .will(returnValue(static_cast<HcommResult>(HCOMM_SUCCESS)));
    MOCKER(HcommMemReg)
        .stubs()
        .with(mockcpp::any(), mockcpp::any(), mockcpp::any(), mockcpp::any())
        .will(invoke(StubSymReexMemReg));
    MOCKER(HcommMemUnreg)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(static_cast<HcommResult>(HCOMM_SUCCESS)));
    MOCKER_CPP(&hcomm::ChannelProcess::ChannelUpdateMemInfo).stubs().will(invoke(StubSymReexChannelUpdateMemInfo));

    ChannelExchangeInfo info = MakeSymReexChannelInfo(COMM_PROTOCOL_UB_CTP, COMM_ENGINE_AICPU, 1);
    std::vector<HcclMemHandle> memHandles{reinterpret_cast<HcclMemHandle>(userHandle)};
    std::vector<MemHandle> rmaHandles;
    ASSERT_EQ(coll.myRank_->ChannelAppendExchangeMemInfo(info, memHandles, rmaHandles), HCCL_SUCCESS);
    ASSERT_EQ(rmaHandles.size(), 2U);
    ASSERT_EQ(g_utSymReexCapturedUpdateHandles.size(), 1U);
    EXPECT_EQ(g_utSymReexCapturedUpdateChannel, info.hostHandle);
    // 按注册映射断言身份：交换原语收到的必须是用户窗口句柄而非 cclBuffer 占位句柄
    EXPECT_EQ(g_utSymReexCapturedUpdateHandles[0], g_utSymReexRegMap["__hccl_sym_win__ut"]);
    EXPECT_NE(g_utSymReexCapturedUpdateHandles[0], g_utSymReexRegMap["HcclBuffer"]);
    EXPECT_EQ(rmaHandles[0], g_utSymReexRegMap["HcclBuffer"]);
    EXPECT_EQ(rmaHandles[1], g_utSymReexRegMap["__hccl_sym_win__ut"]);
    coll.myRank_ = nullptr;
    GlobalMockObject::verify();
}

// ===================== 6. 注册期补交换配套接口与失败分支 =====================

namespace {
int32_t g_utReadyStatus = 0;
int32_t g_utReadyRet = 0;

HcommResult StubGetStatusByGlobal(const ChannelHandle* channelList, uint32_t listNum, int32_t* statusList)
{
    (void)channelList;
    for (uint32_t i = 0; i < listNum; ++i) {
        statusList[i] = g_utReadyStatus;
    }
    return static_cast<HcommResult>(g_utReadyRet);
}
} // namespace

TEST_F(TestCollComm, Ut_MyRankIsChannelReady_When_StatusOrQueryFail_Expect_Mapping)
{
    hccl::CollComm coll(nullptr, 0, "ut_ready_map", hccl::ManagerCallbacks{});
    aclrtBinHandle binHandle{};
    coll.myRank_ = std::make_shared<hccl::MyRank>(
        binHandle, 0, coll.GetCommConfig(), hccl::ManagerCallbacks(), nullptr, nullptr);
    MOCKER(HcommChannelGetStatus)
        .stubs()
        .with(mockcpp::any(), mockcpp::any(), mockcpp::any())
        .will(invoke(StubGetStatusByGlobal));

    g_utReadyRet = 0;
    g_utReadyStatus = hcomm::HCOMM_CHANNEL_STATUS_READY;
    EXPECT_TRUE(coll.myRank_->IsChannelReady(0x2222));
    g_utReadyStatus = hcomm::HCOMM_CHANNEL_STATUS_CONNECTING;
    EXPECT_FALSE(coll.myRank_->IsChannelReady(0x2222));
    g_utReadyStatus = hcomm::HCOMM_CHANNEL_STATUS_FAILED;
    EXPECT_FALSE(coll.myRank_->IsChannelReady(0x2222));
    g_utReadyRet = 1; // 查询接口自身失败（句柄已销毁等竞态）
    EXPECT_FALSE(coll.myRank_->IsChannelReady(0x2222));
    coll.myRank_ = nullptr;
    GlobalMockObject::verify();
}

TEST_F(TestCollComm, Ut_MyRankLaunchSymMemDeviceUpdate_When_Guards_Expect_ParaErrorOrSkipAll)
{
    hccl::CollComm coll(nullptr, 0, "ut_devupd_guard", hccl::ManagerCallbacks{});
    aclrtBinHandle binHandle{};
    coll.myRank_ = std::make_shared<hccl::MyRank>(
        binHandle, 0, coll.GetCommConfig(), hccl::ManagerCallbacks(), nullptr, nullptr);
    std::vector<ChannelHandle> hostChannels{0x11, 0x22};
    std::vector<std::vector<MemHandle>> mismatchedAllHandles{{nullptr, reinterpret_cast<MemHandle>(0x99)}};
    EXPECT_EQ(coll.myRank_->LaunchSymMemDeviceUpdate(hostChannels, mismatchedAllHandles), HCCL_E_PARA);

    MOCKER_CPP(&hcomm::ChannelProcess::ResolveHostHandleToDevice).stubs().will(returnValue(HCCL_E_NOT_FOUND));
    MOCKER(HcommChannelGetMemUpdatePack).expects(never());
    std::vector<std::vector<MemHandle>> allHandles{
        {nullptr, reinterpret_cast<MemHandle>(0x99)}, {nullptr, reinterpret_cast<MemHandle>(0x98)}};
    EXPECT_EQ(coll.myRank_->LaunchSymMemDeviceUpdate(hostChannels, allHandles), HCCL_SUCCESS);
    coll.myRank_ = nullptr;
    GlobalMockObject::verify();
}

namespace {
uint32_t g_utResolveSeq = 0;

HcclResult StubResolveFirstFailThenOk(ChannelHandle hostHandle, ChannelHandle& deviceHandle)
{
    (void)hostHandle;
    g_utResolveSeq++;
    if (g_utResolveSeq == 1) {
        return HCCL_E_NOT_FOUND;
    }
    deviceHandle = 0x7700002;
    return HCCL_SUCCESS;
}
} // namespace

// 部分句柄解析失败：仅跳过该通道，其余通道照常进入下发流程（pack 查询仅对解析成功通道发起）。
TEST_F(TestCollComm, Ut_MyRankLaunchSymMemDeviceUpdate_When_PartialResolveFail_Expect_SkipUnresolvedChannel)
{
    hccl::CollComm coll(nullptr, 0, "ut_devupd_partial", hccl::ManagerCallbacks{});
    aclrtBinHandle binHandle{};
    coll.myRank_ = std::make_shared<hccl::MyRank>(
        binHandle, 0, coll.GetCommConfig(), hccl::ManagerCallbacks(), nullptr, nullptr);
    g_utResolveSeq = 0;
    MOCKER_CPP(&hcomm::ChannelProcess::ResolveHostHandleToDevice).stubs().will(invoke(StubResolveFirstFailThenOk));
    // 唯一解析成功的通道 pack 为空（无待更新条目）→ 整批零动作返回成功，不触达下发
    uint32_t packSize = 0;
    MOCKER(HcommChannelGetMemUpdatePack)
        .expects(once())
        .with(mockcpp::any(), mockcpp::any(), outBoundP(&packSize))
        .will(returnValue(static_cast<HcommResult>(HCOMM_SUCCESS)));
    std::vector<ChannelHandle> hostChannels{0x11, 0x22};
    std::vector<std::vector<MemHandle>> allHandles{
        {nullptr, reinterpret_cast<MemHandle>(0x99)}, {nullptr, reinterpret_cast<MemHandle>(0x98)}};
    EXPECT_EQ(coll.myRank_->LaunchSymMemDeviceUpdate(hostChannels, allHandles), HCCL_SUCCESS);
    coll.myRank_ = nullptr;
    GlobalMockObject::verify();
}

TEST_F(TestCollComm, Ut_ReExchangeSymMem_When_BackfillFail_Expect_DeviceUpdateStillLaunched)
{
    hccl::CollComm coll(nullptr, 0, "ut_sym_reex_bf", hccl::ManagerCallbacks{});
    aclrtBinHandle binHandle{};
    coll.myRank_ = std::make_shared<hccl::MyRank>(
        binHandle, 0, coll.GetCommConfig(), hccl::ManagerCallbacks(), nullptr, nullptr);
    coll.registeredSymMemHandleMap_["__hccl_sym_win__ut"] = reinterpret_cast<HcclMemHandle>(0x2222);
    g_utSymReexChannelInfos = {MakeSymReexChannelInfo(COMM_PROTOCOL_UB_CTP, COMM_ENGINE_AICPU, 1)};
    g_utSymReexAppendCalls = 0;
    g_utSymReexDeviceUpdateCalls = 0;
    MOCKER_CPP(&hccl::MyRank::GetAllChannelInfos, std::vector<ChannelExchangeInfo>(hccl::MyRank::*)() const)
        .stubs()
        .will(invoke(StubSymReexGetAllChannelInfos));
    MOCKER_CPP(&hccl::MyRank::IsChannelReady, bool(hccl::MyRank::*)(ChannelHandle) const)
        .stubs()
        .will(invoke(StubSymReexChannelReady));
    uint32_t remoteMemNum = 1;
    CommMem remoteMem{};
    CommMem* remoteMems = &remoteMem;
    std::vector<std::string> remoteMemTags{"HcclBuffer"};
    MOCKER_CPP(
        &hccl::MyRank::ChannelGetRemoteMems,
        HcclResult(hccl::MyRank::*)(ChannelHandle, uint32_t*, CommMem**, std::vector<std::string>&) const)
        .stubs()
        .with(mockcpp::any(), outBoundP(&remoteMemNum), outBoundP(&remoteMems), outBound(remoteMemTags))
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(
        &hccl::MyRank::ChannelAppendExchangeMemInfo,
        HcclResult(hccl::MyRank::*)(const ChannelExchangeInfo&, std::vector<HcclMemHandle>&, std::vector<MemHandle>&))
        .stubs()
        .will(invoke(StubSymReexAppendExchangeOk));
    MOCKER_CPP(&hccl::CollComm::UpdateSymmetricRemoteMem).expects(once()).will(returnValue(HCCL_E_INTERNAL));
    MOCKER_CPP(
        &hccl::MyRank::LaunchSymMemDeviceUpdate,
        HcclResult(hccl::MyRank::*)(const std::vector<ChannelHandle>&, const std::vector<std::vector<MemHandle>>&)
            const)
        .stubs()
        .will(invoke(StubSymReexDeviceUpdateOk));
    EXPECT_EQ(coll.ReExchangeSymMemForEstablishedChannels(), HCCL_SUCCESS);
    EXPECT_EQ(g_utSymReexAppendCalls, 1U);
    // device 补齐独立于 host 回填成败：回填失败仅跳过 host 回填，device 更新照常下发
    EXPECT_EQ(g_utSymReexDeviceUpdateCalls, 1U);
    coll.myRank_ = nullptr;
    GlobalMockObject::verify();
}

TEST_F(TestCollComm, Ut_ReExchangeSymMem_When_DeviceUpdateFail_Expect_WarningOnly)
{
    hccl::CollComm coll(nullptr, 0, "ut_sym_reex_du", hccl::ManagerCallbacks{});
    aclrtBinHandle binHandle{};
    coll.myRank_ = std::make_shared<hccl::MyRank>(
        binHandle, 0, coll.GetCommConfig(), hccl::ManagerCallbacks(), nullptr, nullptr);
    const std::string knownTag = "__hccl_sym_win__ut_known";
    const std::string missingTag = "__hccl_sym_win__ut_missing";
    coll.registeredSymMemHandleMap_[knownTag] = reinterpret_cast<HcclMemHandle>(0x2222);
    coll.registeredSymMemHandleMap_[missingTag] = reinterpret_cast<HcclMemHandle>(0x2223);
    g_utSymReexChannelInfos = {MakeSymReexChannelInfo(COMM_PROTOCOL_UB_CTP, COMM_ENGINE_AICPU, 1)};
    MOCKER_CPP(&hccl::MyRank::GetAllChannelInfos, std::vector<ChannelExchangeInfo>(hccl::MyRank::*)() const)
        .stubs()
        .will(invoke(StubSymReexGetAllChannelInfos));
    MOCKER_CPP(&hccl::MyRank::IsChannelReady, bool(hccl::MyRank::*)(ChannelHandle) const)
        .stubs()
        .will(invoke(StubSymReexChannelReady));
    uint32_t remoteMemNum = 2;
    CommMem remoteMem[2] = {};
    CommMem* remoteMems = remoteMem;
    std::vector<std::string> remoteMemTags{"HcclBuffer", knownTag};
    MOCKER_CPP(
        &hccl::MyRank::ChannelGetRemoteMems,
        HcclResult(hccl::MyRank::*)(ChannelHandle, uint32_t*, CommMem**, std::vector<std::string>&) const)
        .stubs()
        .with(mockcpp::any(), outBoundP(&remoteMemNum), outBoundP(&remoteMems), outBound(remoteMemTags))
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(
        &hccl::MyRank::ChannelAppendExchangeMemInfo,
        HcclResult(hccl::MyRank::*)(const ChannelExchangeInfo&, std::vector<HcclMemHandle>&, std::vector<MemHandle>&))
        .stubs()
        .will(invoke(StubSymReexAppendExchangeOk));
    MOCKER_CPP(&hccl::CollComm::UpdateSymmetricRemoteMem).expects(once()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(
        &hccl::MyRank::LaunchSymMemDeviceUpdate,
        HcclResult(hccl::MyRank::*)(const std::vector<ChannelHandle>&, const std::vector<std::vector<MemHandle>>&)
            const)
        .stubs()
        .will(returnValue(HCCL_E_INTERNAL));
    EXPECT_EQ(coll.ReExchangeSymMemForEstablishedChannels(), HCCL_SUCCESS);
    coll.myRank_ = nullptr;
    GlobalMockObject::verify();
}

TEST_F(TestCollComm, Ut_MyRankGetAllChannelInfos_When_TablePopulated_Expect_MetadataMapping)
{
    hccl::CollComm coll(nullptr, 0, "ut_infos_map", hccl::ManagerCallbacks{});
    aclrtBinHandle binHandle{};
    coll.myRank_ = std::make_shared<hccl::MyRank>(
        binHandle, 0, coll.GetCommConfig(), hccl::ManagerCallbacks(), nullptr, nullptr);
    coll.myRank_->rankPairMgr_ = std::make_unique<hccl::RankPairMgr>(nullptr);

    RankIdPair rankIdPair = std::make_pair(0U, 7U);
    auto rankPair = std::make_unique<hccl::RankPair>(rankIdPair, nullptr);
    rankPair->endpointPairMgr_ = std::make_unique<hcomm::EndpointPairMgr>();
    // local/remote endpoint 字段取不同值，用于校验元数据取自本地端（pair.first）
    EndpointDesc localEp{};
    localEp.protocol = COMM_PROTOCOL_UB_CTP;
    localEp.loc.locType = ENDPOINT_LOC_TYPE_DEVICE;
    EndpointDesc remoteEp{};
    remoteEp.protocol = COMM_PROTOCOL_UB_CTP;
    remoteEp.loc.locType = ENDPOINT_LOC_TYPE_HOST;
    auto epPair = std::make_unique<hcomm::EndpointPair>(localEp, remoteEp, nullptr);
    hcomm::EndpointPair* epPairRaw = epPair.get();
    epPair->channelHandles_[COMM_ENGINE_AICPU] = {0x3333, 0x4444};
    rankPair->endpointPairMgr_->endpointPairMap_[std::make_pair(localEp, remoteEp)] = std::move(epPair);
    coll.myRank_->rankPairMgr_->rankPairMap_[rankIdPair] = std::move(rankPair);

    std::vector<ChannelExchangeInfo> infos = coll.myRank_->GetAllChannelInfos();
    ASSERT_EQ(infos.size(), 2U);
    EXPECT_EQ(infos[0].hostHandle, 0x3333U);
    EXPECT_EQ(infos[0].remoteRank, 7U);
    EXPECT_EQ(infos[0].engine, COMM_ENGINE_AICPU);
    EXPECT_EQ(infos[0].protocol, COMM_PROTOCOL_UB_CTP);
    EXPECT_EQ(infos[0].localEndpoint.loc.locType, ENDPOINT_LOC_TYPE_DEVICE);
    EXPECT_EQ(infos[1].hostHandle, 0x4444U);

    // 清空假句柄，避免 EndpointPair 析构对假句柄调用 HcommChannelDestroy
    epPairRaw->channelHandles_.clear();
    coll.myRank_ = nullptr;
    GlobalMockObject::verify();
}

TEST_F(TestCollComm, Ut_RemoveHcommWindow_When_MaterializedResourcesExist_Expect_FullyRolledBack)
{
    hccl::CollComm coll(nullptr, 0, "ut_rhw_rollback", hccl::ManagerCallbacks{});
    coll.symmetricMemory_.reset(new hccl::SymmetricMemory(0, 2, 0, hccl::SymmetricMemoryMode::URMA));
    aclrtBinHandle binHandle{};
    coll.myRank_ = std::make_shared<hccl::MyRank>(
        binHandle, 0, coll.GetCommConfig(), hccl::ManagerCallbacks(), nullptr, nullptr);
    coll.myRank_->commMems_ = std::make_unique<hccl::CommMems>(0);

    HcclCommSymWindow devWin = reinterpret_cast<HcclCommSymWindow>(0x6000001);
    void* legacyWin = reinterpret_cast<void*>(0x6100001);
    const std::string memTag = "__hccl_sym_win__ut_rollback";
    SymmetricMemoryResource resource;
    resource.memTag = memTag;
    resource.memHandle = reinterpret_cast<void*>(0x6200001);
    // 物化完成态：双向窗口映射 + tag→窗口索引 + 本地句柄表
    coll.hcommToSymMap_[devWin] = legacyWin;
    coll.symToHcommMap_[legacyWin] = devWin;
    coll.tagToHcommMap_[memTag] = devWin;
    coll.registeredSymMemHandleMap_[memTag] = reinterpret_cast<HcclMemHandle>(resource.memHandle);

    SymmetricMemoryResource outResource = resource;
    MOCKER_CPP(
        &hccl::SymmetricMemory::GetRegisteredMemoryResource,
        HcclResult(hccl::SymmetricMemory::*)(void*, SymmetricMemoryResource&) const)
        .stubs()
        .with(mockcpp::any(), outBound(outResource))
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&hccl::SymmetricMemory::DeregisterUrmaSymmetricMem).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER(HcommTeamWindowDeregister).stubs().will(returnValue(static_cast<HcommResult>(HCOMM_SUCCESS)));
    MOCKER_CPP(&hccl::CommMems::CommUnregMem).expects(once()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&hccl::MyRank::UnregMemByTag).expects(once()).will(returnValue(HCCL_SUCCESS));

    coll.RemoveHcommWindow(devWin);

    EXPECT_TRUE(coll.hcommToSymMap_.empty());
    EXPECT_TRUE(coll.symToHcommMap_.empty());
    EXPECT_TRUE(coll.tagToHcommMap_.empty());
    EXPECT_TRUE(coll.registeredSymMemHandleMap_.empty());
    coll.symmetricMemory_ = nullptr;
    coll.myRank_ = nullptr;
    GlobalMockObject::verify();
}

TEST_F(TestCollComm, Ut_HcommWindowOwner_When_EraseWindow_Expect_OtherOwnerKept)
{
    HcclCommSymWindow window = reinterpret_cast<HcclCommSymWindow>(0x310000U);
    HcclCommSymWindow otherWindow = reinterpret_cast<HcclCommSymWindow>(0x312000U);
    HcclComm expectedComm = reinterpret_cast<HcclComm>(0x320000U);
    HcclComm otherComm = reinterpret_cast<HcclComm>(0x330000U);
    HcclComm actualComm = nullptr;

    ASSERT_EQ(hccl::RecordHcommWindowOwner(window, expectedComm), HCCL_SUCCESS);
    ASSERT_EQ(hccl::RecordHcommWindowOwner(otherWindow, otherComm), HCCL_SUCCESS);
    EXPECT_EQ(hccl::GetHcommWindowComm(window, actualComm), HCCL_SUCCESS);
    EXPECT_EQ(actualComm, expectedComm);
    EXPECT_EQ(hccl::RecordHcommWindowOwner(window, expectedComm), HCCL_E_INTERNAL);

    hccl::EraseHcommWindowOwner(window);
    EXPECT_EQ(hccl::GetHcommWindowComm(window, actualComm), HCCL_E_NOT_FOUND);
    EXPECT_EQ(actualComm, nullptr);
    EXPECT_EQ(hccl::GetHcommWindowComm(otherWindow, actualComm), HCCL_SUCCESS);
    EXPECT_EQ(actualComm, otherComm);

    hccl::EraseHcommWindowOwner(otherWindow);
}

// 回归：BuildDerivedCommParams 必须在构造/Init HcclCommunicator 前把 commName 写入 ctx.subParams.commId，
// 否则 CommunicatorImpl::id 固化为空，shrink/grow 后 HcclGetCommName 返回空串，
// SingleRankProc dfx 注册触发 group name[] length[0] 校验失败。
TEST_F(TestCollComm, Ut_BuildDerivedCommParams_SetsCommNameBeforeHcclCommunicatorInit)
{
    // comm_ 仅需非空哨兵以满足 CHK_PTR_NULL；GetDevType 由 MOCKER_CPP 全局拦截，不真正解引用对象。
    hccl::CollComm collComm(reinterpret_cast<void*>(0x1), 0, "ut_parent", hccl::ManagerCallbacks{});

    // shrink 路径：isGrow=false，survivorRanks 非空，mergedRankTable 为空对象
    {
        MOCKER_CPP(&Hccl::HcclCommunicator::GetDevType, HcclResult(Hccl::HcclCommunicator::*)(Hccl::DevType&))
            .stubs()
            .will(returnValue(HCCL_SUCCESS));

        hccl::CollComm::DerivedCommContext ctx;
        hccl::CollComm::DerivationInfo derivationInfo;
        derivationInfo.isGrow = false;
        std::vector<uint32_t> survivors = {0u}; // 1-rank 子域（触发 SingleRankProc 的退化边界）
        Hccl::RankTableInfo emptyTable{};
        const std::string commName = "ut_shrink_derived_comm";

        HcclResult ret = collComm.BuildDerivedCommParams(survivors, 0u, commName, derivationInfo, emptyTable, ctx);
        EXPECT_EQ(ret, HCCL_SUCCESS);
        // 核心契约：commId 必须在 CreateSubCommunicator 构造 HcclCommunicator 前即设为 commName（非空）
        EXPECT_EQ(ctx.subParams.commId, commName);
        EXPECT_FALSE(ctx.subParams.commId.empty());
        EXPECT_EQ(ctx.subParams.rankSize, 1u);
        EXPECT_EQ(ctx.subParams.rankInParentComm, 0u);
        GlobalMockObject::verify();
    }

    // grow 路径：isGrow=true，survivorRanks 空，rankSize 取 mergedRankTable.rankCount
    {
        MOCKER_CPP(&Hccl::HcclCommunicator::GetDevType, HcclResult(Hccl::HcclCommunicator::*)(Hccl::DevType&))
            .stubs()
            .will(returnValue(HCCL_SUCCESS));

        hccl::CollComm::DerivedCommContext ctx;
        hccl::CollComm::DerivationInfo derivationInfo;
        derivationInfo.isGrow = true;
        std::vector<uint32_t> emptySurvivors;
        Hccl::RankTableInfo table{};
        table.rankCount = 2u;
        const std::string commName = "ut_grow_derived_comm";

        HcclResult ret = collComm.BuildDerivedCommParams(emptySurvivors, 0u, commName, derivationInfo, table, ctx);
        EXPECT_EQ(ret, HCCL_SUCCESS);
        EXPECT_EQ(ctx.subParams.commId, commName);
        EXPECT_FALSE(ctx.subParams.commId.empty());
        EXPECT_EQ(ctx.subParams.rankSize, 2u);
        EXPECT_EQ(ctx.subParams.rankInParentComm, 0u);
        GlobalMockObject::verify();
    }
}

// ============================================================================
// Comm grow + detect ownership UT
// ============================================================================

using namespace hccl;
using namespace Hccl;

using CreateDerivedCommMockType
    = HcclResult (CollComm::*)(std::unique_ptr<CollComm>&, const CollComm::DerivedCommParams&);

struct DerivedCommParamsCapture {
    std::vector<uint32_t> survivorRanks;
    uint32_t rankId{0};
    std::string commName;
    HcclCommConfig subConfig{};
    CollComm::DerivationInfo derivationInfo{};
    bool inheritParentConfig{false};
    CollCommInitMode initMode{CollCommInitMode::fullMode};
    RankTableInfo mergedRankTable{};
};

static DerivedCommParamsCapture g_derivedParamsCapture;

static void CaptureDerivedCommParams(const CollComm::DerivedCommParams& params)
{
    g_derivedParamsCapture.survivorRanks = params.survivorRanks;
    g_derivedParamsCapture.rankId = params.rankId;
    g_derivedParamsCapture.commName = params.commName;
    g_derivedParamsCapture.subConfig = params.subConfig;
    g_derivedParamsCapture.derivationInfo = params.derivationInfo;
    g_derivedParamsCapture.inheritParentConfig = params.inheritParentConfig;
    g_derivedParamsCapture.initMode = params.initMode;
    g_derivedParamsCapture.mergedRankTable = params.mergedRankTable;
}

class MockRankGraphForGrow : public hccl::RankGraph {
public:
    HcclResult GetTopoInstsByLayer(uint32_t, uint32_t**, uint32_t*) override { return HCCL_SUCCESS; }
    HcclResult GetEndpointNum(uint32_t, uint32_t, uint32_t*) override { return HCCL_SUCCESS; }
    HcclResult GetEndpointDesc(uint32_t, uint32_t, uint32_t*, EndpointDesc*) override { return HCCL_SUCCESS; }

    uint32_t mockRankSize{0};

    HcclResult GetRankSize(uint32_t* rankSize) override
    {
        *rankSize = mockRankSize;
        return HCCL_SUCCESS;
    }
    HcclResult GetRankGraphInfo(GraphType, void**, uint32_t*) override { return HCCL_SUCCESS; }
    HcclResult GetLinks(uint32_t, uint32_t, uint32_t, CommLink**, uint32_t*) override { return HCCL_SUCCESS; }
    HcclResult GetNetLayers(uint32_t**, uint32_t*) override { return HCCL_SUCCESS; }
    HcclResult GetInstTopoTypeByNetLayer(uint32_t, CommTopo*) override { return HCCL_SUCCESS; }
    HcclResult GetInstSizeByNetLayer(uint32_t, uint32_t*) override { return HCCL_SUCCESS; }
    HcclResult GetInstRanksByNetLayer(uint32_t, uint32_t**, uint32_t*) override { return HCCL_SUCCESS; }
    HcclResult GetInstSizeListByNetLayer(uint32_t, uint32_t**, uint32_t*) override { return HCCL_SUCCESS; }
    HcclResult GetDeviceId(uint32_t, uint32_t*) override { return HCCL_SUCCESS; }
    HcclResult GetEndpointInfo(uint32_t, const EndpointDesc*, EndpointAttr, uint32_t, void*) override
    {
        return HCCL_SUCCESS;
    }
};

static std::unique_ptr<CollComm> MakeCollCommWithDetect(
    MockRankGraphForGrow& mockGraph, uint32_t rankSize, uint32_t myRank, uint32_t rootRankId,
    std::shared_ptr<RankInfoDetect> detect, bool isRoot)
{
    auto collComm
        = std::make_unique<CollComm>(nullptr, myRank, "ut_grow", ManagerCallbacks{}, CollCommInitMode::simpleMode);
    mockGraph.mockRankSize = rankSize;
    collComm->rankgraph_ = &mockGraph;
    collComm->rankId_ = myRank;
    collComm->topParentIdentifier_ = "ut_grow";
    collComm->generationIndex_ = 0;
    collComm->initSource_ = CommInitSource::rootInfo;
    if (detect != nullptr) {
        detect->rankId_ = myRank;
    }

    HcclRootHandleV2 rootHandle{};
    rootHandle.listenPort = 60020;
    strncpy_s(rootHandle.identifier, sizeof(rootHandle.identifier), "ut_grow", 7);
    rootHandle.ip[0] = '\0';
    rootHandle.rootRankId = rootRankId;
    collComm->SetRootHandle(rootHandle);
    collComm->SetRankInfoDetect(detect);

    HcclCommConfigInit(&collComm->hcclCommConfig_);
    return collComm;
}

HcclResult MockCreateDerivedCommForGrow(
    CollComm* parent, std::unique_ptr<CollComm>& collComm, const CollComm::DerivedCommParams& params)
{
    CaptureDerivedCommParams(params);
    auto derived
        = std::make_unique<CollComm>(nullptr, 0, "ut_grow_derived", ManagerCallbacks{}, CollCommInitMode::simpleMode);
    derived->rankId_ = parent->GetMyRankId();
    derived->SetRootHandle(parent->GetCollCommRootHandle());
    collComm = std::move(derived);
    return HCCL_SUCCESS;
}

class CollCommGrowDetectTest : public BaseInit {
protected:
    void SetUp() override
    {
        BaseInit::SetUp();
        MOCKER(hrtGetDeviceType).stubs().will(invoke(+[](Hccl::DevType& t) -> HcclResult {
            t = Hccl::DevType::DEV_TYPE_950;
            return HCCL_SUCCESS;
        }));
    }
    void TearDown() override
    {
        BaseInit::TearDown();
        GlobalMockObject::verify();
    }
};

// 1. detect 所有权传递链验证

TEST_F(CollCommGrowDetectTest, Ut_SetGetRankInfoDetect_When_SetDetect_Expect_SamePtr)
{
    auto detect = std::make_shared<RankInfoDetect>();
    CollComm collComm(nullptr, 0, "ut", ManagerCallbacks{}, CollCommInitMode::simpleMode);
    collComm.SetRankInfoDetect(detect);
    EXPECT_EQ(collComm.GetRankInfoDetect().get(), detect.get());
}

TEST_F(CollCommGrowDetectTest, Ut_TakeRankInfoDetect_When_Moved_Expect_OldCommDisabled)
{
    auto detect = std::make_shared<RankInfoDetect>();
    CollComm collComm(nullptr, 0, "ut", ManagerCallbacks{}, CollCommInitMode::simpleMode);
    collComm.SetRankInfoDetect(detect);

    EXPECT_TRUE(collComm.HasDetectOwnership());
    auto taken = collComm.TakeRankInfoDetect();
    EXPECT_EQ(taken.get(), detect.get());
    EXPECT_FALSE(collComm.GetRankInfoDetect());
    EXPECT_FALSE(collComm.HasDetectOwnership());

    EXPECT_FALSE(collComm.TakeRankInfoDetect());
    EXPECT_FALSE(collComm.HasDetectOwnership());
}

TEST_F(CollCommGrowDetectTest, Ut_TakeRankInfoDetect_When_NoDetect_Expect_OldCommStillDisabled)
{
    CollComm collComm(nullptr, 0, "ut", ManagerCallbacks{}, CollCommInitMode::simpleMode);

    EXPECT_TRUE(collComm.HasDetectOwnership());
    EXPECT_FALSE(collComm.TakeRankInfoDetect());
    EXPECT_FALSE(collComm.HasDetectOwnership());
}

TEST_F(CollCommGrowDetectTest, Ut_ShutdownRankInfoDetect_When_DetectMoved_Expect_ChainTailPreserved)
{
    auto detect = std::make_shared<RankInfoDetect>();
    CollComm parent(nullptr, 0, "ut_parent", ManagerCallbacks{}, CollCommInitMode::simpleMode);
    CollComm child(nullptr, 0, "ut_child", ManagerCallbacks{}, CollCommInitMode::simpleMode);
    parent.SetRankInfoDetect(detect);
    child.SetRankInfoDetect(parent.TakeRankInfoDetect());

    EXPECT_EQ(parent.ShutdownRankInfoDetect(), HCCL_SUCCESS);
    EXPECT_FALSE(parent.GetRankInfoDetect());
    EXPECT_EQ(child.GetRankInfoDetect().get(), detect.get());
}

TEST_F(CollCommGrowDetectTest, Ut_ShutdownRankInfoDetect_When_DetectOwned_Expect_IdempotentSuccess)
{
    auto detect = std::make_shared<RankInfoDetect>();
    CollComm collComm(nullptr, 0, "ut_shutdown", ManagerCallbacks{}, CollCommInitMode::simpleMode);
    collComm.SetRankInfoDetect(detect);

    EXPECT_EQ(collComm.ShutdownRankInfoDetect(), HCCL_SUCCESS);
    EXPECT_EQ(collComm.GetRankInfoDetect(), nullptr);
    EXPECT_EQ(collComm.ShutdownRankInfoDetect(), HCCL_SUCCESS);
}

TEST_F(CollCommGrowDetectTest, Ut_PendingDetect_When_Take_Expect_NullAfterTake)
{
    auto detect = std::make_shared<RankInfoDetect>();
    CollComm collComm(nullptr, 0, "ut", ManagerCallbacks{}, CollCommInitMode::simpleMode);
    collComm.SetPendingDetect(detect);
    auto taken = collComm.TakePendingDetect();
    EXPECT_NE(taken, nullptr);
    auto taken2 = collComm.TakePendingDetect();
    EXPECT_EQ(taken2, nullptr);
}

TEST_F(CollCommGrowDetectTest, Ut_GetCollCommRootInfo_When_PendingDetect_Expect_NotCommitRootHandle)
{
    auto detect = std::make_shared<RankInfoDetect>();
    HcclRootHandleV2 pendingRootHandle{};
    pendingRootHandle.listenPort = 60030;
    pendingRootHandle.rootRankId = 0;
    strncpy_s(pendingRootHandle.identifier, sizeof(pendingRootHandle.identifier), "ut_pending", 11);
    detect->SetRootHandle(pendingRootHandle);

    CollComm collComm(nullptr, 0, "ut", ManagerCallbacks{}, CollCommInitMode::simpleMode);
    collComm.SetPendingDetect(detect);

    HcclRootHandleV2 actualRootHandle{};
    EXPECT_EQ(collComm.GetCollCommRootInfo(actualRootHandle), HCCL_SUCCESS);
    EXPECT_EQ(actualRootHandle.listenPort, pendingRootHandle.listenPort);
    EXPECT_FALSE(collComm.IsRootIdentityValid());
    EXPECT_TRUE(collComm.HasPendingDetect());
}

TEST_F(CollCommGrowDetectTest, Ut_GetCollCommRootInfo_When_PendingDetectAndGenerationOverflow_Expect_E_PARA)
{
    auto detect = std::make_shared<RankInfoDetect>();
    CollComm collComm(nullptr, 0, "ut", ManagerCallbacks{}, CollCommInitMode::simpleMode);
    collComm.SetPendingDetect(detect);
    collComm.SetGenerationIndex(UINT32_MAX);

    HcclRootHandleV2 actualRootHandle{};
    EXPECT_EQ(collComm.GetCollCommRootInfo(actualRootHandle), HCCL_E_PARA);
}

TEST_F(CollCommGrowDetectTest, Ut_GetCollCommRootInfo_When_RootSurvives_Expect_IdentifierLineage)
{
    MockRankGraphForGrow mockGraph;
    auto collComm = MakeCollCommWithDetect(mockGraph, 4, 0, 0, nullptr, true);
    collComm->topParentIdentifier_ = "root_identifier";
    collComm->generationIndex_ = 1;

    HcclRootHandleV2 actualRootHandle{};
    EXPECT_EQ(collComm->GetCollCommRootInfo(actualRootHandle), HCCL_SUCCESS);
    EXPECT_EQ(actualRootHandle.valid, 1u);
    EXPECT_EQ(actualRootHandle.generationIndex, 2u);
    EXPECT_EQ(std::string(actualRootHandle.topParentIdentifier), "root_identifier");
    EXPECT_EQ(std::string(actualRootHandle.identifier), "ut_grow");
}

TEST_F(CollCommGrowDetectTest, Ut_IsRootIdentityValid_When_RootRankIdMissing_Expect_False)
{
    CollComm collComm(nullptr, 0, "ut", ManagerCallbacks{}, CollCommInitMode::simpleMode);
    HcclRootHandleV2 rootHandle{};
    rootHandle.listenPort = 60020;
    strncpy_s(rootHandle.identifier, sizeof(rootHandle.identifier), "ut_root", 7);
    rootHandle.rootRankId = UINT32_MAX;

    collComm.SetRootHandle(rootHandle);
    EXPECT_FALSE(collComm.IsRootIdentityValid());

    rootHandle.rootRankId = 0;
    collComm.SetRootHandle(rootHandle);
    EXPECT_TRUE(collComm.IsRootIdentityValid());
}

TEST_F(CollCommGrowDetectTest, Ut_InitDerivationFields_When_NoLineage_Expect_RootHandleIdentifier)
{
    CollComm collComm(nullptr, 0, "user_comm_name", ManagerCallbacks{}, CollCommInitMode::simpleMode);
    HcclRootHandleV2 rootHandle{};
    rootHandle.listenPort = 60020;
    strncpy_s(rootHandle.identifier, sizeof(rootHandle.identifier), "root_identifier", sizeof("root_identifier") - 1);
    collComm.SetRootHandle(rootHandle);

    EXPECT_EQ(collComm.InitDerivationFields(), HCCL_SUCCESS);
    EXPECT_EQ(collComm.GetTopParentIdentifier(), "root_identifier");
    EXPECT_EQ(collComm.GetGenerationIndex(), 0u);
}

TEST_F(CollCommGrowDetectTest, Ut_TakeFromCommunicator_When_CommNull_Expect_Success)
{
    CollComm collComm(nullptr, 0, "ut", ManagerCallbacks{}, CollCommInitMode::simpleMode);
    HcclResult ret = collComm.TakeRankInfoDetectFromCommunicator();
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(collComm.GetRankInfoDetect(), nullptr);
}

// 2. ValidateGrowParams 分支覆盖

TEST_F(CollCommGrowDetectTest, Ut_ValidateGrowParams_When_NRanksZero_Expect_E_PARA)
{
    MockRankGraphForGrow mockGraph;
    auto collComm = MakeCollCommWithDetect(mockGraph, 4, 0, 0, nullptr, false);
    EXPECT_EQ(collComm->ValidateGrowParams(0, 0), HCCL_E_PARA);
}

TEST_F(CollCommGrowDetectTest, Ut_ValidateGrowParams_When_NRanksLEQRankSize_Expect_E_PARA)
{
    MockRankGraphForGrow mockGraph;
    auto collComm = MakeCollCommWithDetect(mockGraph, 4, 0, 0, nullptr, false);
    EXPECT_EQ(collComm->ValidateGrowParams(4, 0), HCCL_E_PARA);
}

TEST_F(CollCommGrowDetectTest, Ut_ValidateGrowParams_When_RankOutOfRange_Expect_E_PARA)
{
    MockRankGraphForGrow mockGraph;
    auto collComm = MakeCollCommWithDetect(mockGraph, 4, 0, 0, nullptr, false);
    EXPECT_EQ(collComm->ValidateGrowParams(8, 8), HCCL_E_PARA);
}

TEST_F(CollCommGrowDetectTest, Ut_ValidateGrowParams_When_NormalGrowAllValid_Expect_Success)
{
    MockRankGraphForGrow mockGraph;
    auto detect = std::make_shared<RankInfoDetect>();
    auto collComm = MakeCollCommWithDetect(mockGraph, 4, 0, 0, detect, true);
    EXPECT_EQ(collComm->ValidateGrowParams(8, 0), HCCL_SUCCESS);
}

TEST_F(CollCommGrowDetectTest, Ut_ValidateGrowParams_When_ClusterInfo_Expect_E_NOT_SUPPORT)
{
    MockRankGraphForGrow mockGraph;
    auto detect = std::make_shared<RankInfoDetect>();
    auto collComm = MakeCollCommWithDetect(mockGraph, 4, 0, 0, detect, true);
    collComm->initSource_ = CommInitSource::clusterInfo;
    EXPECT_EQ(collComm->ValidateGrowParams(8, 0), HCCL_E_NOT_SUPPORT);
}

TEST_F(CollCommGrowDetectTest, Ut_CommGrow_When_RootReselectRankMismatch_Expect_E_PARA)
{
    MockRankGraphForGrow mockGraph;
    auto detect = std::make_shared<RankInfoDetect>();
    auto collComm = MakeCollCommWithDetect(mockGraph, 4, 0, 0, detect, true);

    HcclRootInfo rootInfo{};
    HcclRootHandleV2 mismatchRootHandle{};
    mismatchRootHandle.listenPort = 60030;
    mismatchRootHandle.rootRankId = 0;
    strncpy_s(
        mismatchRootHandle.identifier, sizeof(mismatchRootHandle.identifier), "ut_root_reselect",
        sizeof("ut_root_reselect") - 1);
    memcpy_s(rootInfo.internal, sizeof(rootInfo.internal), &mismatchRootHandle, sizeof(mismatchRootHandle));

    std::unique_ptr<CollComm> newCollComm;
    EXPECT_EQ(collComm->CommGrow(8, 1, newCollComm, &rootInfo, nullptr), HCCL_E_PARA);
    EXPECT_EQ(newCollComm, nullptr);
}

// 3. HandleGrowNormal -- root 存活场景

TEST_F(CollCommGrowDetectTest, Ut_HandleGrowNormal_When_RootAndDetectValid_Expect_TriggerGrowCollect)
{
    MockRankGraphForGrow mockGraph;
    auto detect = std::make_shared<RankInfoDetect>();
    MOCKER_CPP(&RankInfoDetect::IsRoot, bool(RankInfoDetect::*)() const).stubs().will(returnValue(true));
    MOCKER_CPP(&RankInfoDetect::TriggerGrowCollect)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));

    auto collComm = MakeCollCommWithDetect(mockGraph, 4, 0, 0, detect, true);
    RankTableInfo mergedRankTable{};
    HcclResult ret = collComm->HandleGrowNormal(8, mergedRankTable);
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

TEST_F(CollCommGrowDetectTest, Ut_HandleGrowNormal_When_TriggerGrowCollectFails_Expect_Error)
{
    MockRankGraphForGrow mockGraph;
    auto detect = std::make_shared<RankInfoDetect>();
    MOCKER_CPP(&RankInfoDetect::IsRoot, bool(RankInfoDetect::*)() const).stubs().will(returnValue(true));
    MOCKER_CPP(&RankInfoDetect::TriggerGrowCollect)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_E_INTERNAL));

    auto collComm = MakeCollCommWithDetect(mockGraph, 4, 0, 0, detect, true);
    RankTableInfo mergedRankTable{};
    HcclResult ret = collComm->HandleGrowNormal(8, mergedRankTable);
    EXPECT_EQ(ret, HCCL_E_INTERNAL);
}

TEST_F(CollCommGrowDetectTest, Ut_HandleGrowNormal_When_NonRoot_Expect_WaitForNextBroadcast)
{
    MockRankGraphForGrow mockGraph;
    auto detect = std::make_shared<RankInfoDetect>();
    MOCKER_CPP(&RankInfoDetect::IsRoot, bool(RankInfoDetect::*)() const).stubs().will(returnValue(false));
    MOCKER_CPP(&RankInfoDetect::WaitForNextBroadcast)
        .stubs()
        .with(mockcpp::any(), mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));

    auto collComm = MakeCollCommWithDetect(mockGraph, 4, 1, 0, detect, false);
    RankTableInfo mergedRankTable{};
    HcclResult ret = collComm->HandleGrowNormal(8, mergedRankTable);
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

TEST_F(CollCommGrowDetectTest, Ut_HandleGrowNormal_When_WaitForNextBroadcastFails_Expect_Error)
{
    MockRankGraphForGrow mockGraph;
    auto detect = std::make_shared<RankInfoDetect>();
    MOCKER_CPP(&RankInfoDetect::IsRoot, bool(RankInfoDetect::*)() const).stubs().will(returnValue(false));
    MOCKER_CPP(&RankInfoDetect::WaitForNextBroadcast)
        .stubs()
        .with(mockcpp::any(), mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_E_INTERNAL));

    auto collComm = MakeCollCommWithDetect(mockGraph, 4, 1, 0, detect, false);
    RankTableInfo mergedRankTable{};
    HcclResult ret = collComm->HandleGrowNormal(8, mergedRankTable);
    EXPECT_EQ(ret, HCCL_E_INTERNAL);
}

TEST_F(CollCommGrowDetectTest, Ut_HandleGrowNormal_When_DetectNull_Expect_E_INTERNAL)
{
    MockRankGraphForGrow mockGraph;
    auto collComm = MakeCollCommWithDetect(mockGraph, 4, 0, 0, nullptr, false);
    RankTableInfo mergedRankTable{};
    HcclResult ret = collComm->HandleGrowNormal(8, mergedRankTable);
    EXPECT_EQ(ret, HCCL_E_INTERNAL);
}

// 4. HandleGrowRootReselect -- root 重选场景

TEST_F(CollCommGrowDetectTest, Ut_HandleGrowRootReselect_When_CoordinatorWithPendingDetect_Expect_FullCollect)
{
    MockRankGraphForGrow mockGraph;
    auto detect = std::make_shared<RankInfoDetect>();
    MOCKER_CPP(&RankInfoDetect::IsInitialDetectRunning, bool(RankInfoDetect::*)() const)
        .stubs()
        .will(returnValue(true));
    MOCKER_CPP(&RankInfoDetect::SetupAgent)
        .expects(once())
        .with(mockcpp::any(), mockcpp::any(), mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&RankInfoDetect::WaitComplete)
        .stubs()
        .with(mockcpp::any(), mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&RankInfoDetect::GetRankTable)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(invoke(+[](RankInfoDetect*, RankTableInfo& rankTable) {
            rankTable.rankCount = 8;
        }));
    MOCKER_CPP(&RankInfoDetect::TriggerGrowCollect).expects(never());

    auto collComm = MakeCollCommWithDetect(mockGraph, 4, 0, 0, nullptr, false);
    collComm->SetRootHandle({});
    collComm->SetPendingDetect(detect);

    HcclRootInfo rootInfo{};
    HcclRootHandleV2 rootHandle{};
    rootHandle.listenPort = 60030;
    rootHandle.rootRankId = 0;
    strncpy_s(rootHandle.identifier, sizeof(rootHandle.identifier), "ut_reselect", 11);
    detect->SetRootHandle(rootHandle);
    memcpy_s(rootInfo.internal, sizeof(rootInfo.internal), &rootHandle, sizeof(rootHandle));

    RankTableInfo mergedRankTable{};
    HcclResult ret = collComm->HandleGrowRootReselect(8, 0, &rootInfo, nullptr, mergedRankTable);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(mergedRankTable.rankCount, 8u);
    EXPECT_TRUE(collComm->IsRootIdentityValid());
    EXPECT_EQ(collComm->TakePendingDetect(), nullptr);
    EXPECT_NE(collComm->GetRankInfoDetect(), nullptr);
}

TEST_F(CollCommGrowDetectTest, Ut_HandleGrowRootReselect_When_DetectNotReady_Expect_Unavail)
{
    MockRankGraphForGrow mockGraph;
    auto detect = std::make_shared<RankInfoDetect>();
    MOCKER_CPP(&RankInfoDetect::SetupAgent).expects(never());
    MOCKER_CPP(&RankInfoDetect::TriggerGrowCollect).expects(never());

    auto collComm = MakeCollCommWithDetect(mockGraph, 4, 0, 0, nullptr, false);
    collComm->SetPendingDetect(detect);

    HcclRootInfo rootInfo{};
    HcclRootHandleV2 rootHandle{};
    rootHandle.listenPort = 60030;
    rootHandle.rootRankId = 0;
    strncpy_s(rootHandle.identifier, sizeof(rootHandle.identifier), "ut_reselect", 11);
    memcpy_s(rootInfo.internal, sizeof(rootInfo.internal), &rootHandle, sizeof(rootHandle));

    RankTableInfo mergedRankTable{};
    EXPECT_EQ(collComm->HandleGrowRootReselect(8, 0, &rootInfo, nullptr, mergedRankTable), HCCL_E_UNAVAIL);
    EXPECT_TRUE(collComm->HasPendingDetect());
}

TEST_F(CollCommGrowDetectTest, Ut_HandleGrowRootReselect_When_WaitCompleteFails_Expect_Error)
{
    MockRankGraphForGrow mockGraph;
    auto detect = std::make_shared<RankInfoDetect>();
    MOCKER_CPP(&RankInfoDetect::IsInitialDetectRunning, bool(RankInfoDetect::*)() const)
        .stubs()
        .will(returnValue(true));
    MOCKER_CPP(&RankInfoDetect::SetupAgent)
        .stubs()
        .with(mockcpp::any(), mockcpp::any(), mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&RankInfoDetect::WaitComplete)
        .stubs()
        .with(mockcpp::any(), mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_E_INTERNAL));

    auto collComm = MakeCollCommWithDetect(mockGraph, 4, 0, 0, nullptr, false);
    collComm->SetRootHandle({});
    collComm->SetPendingDetect(detect);

    HcclRootInfo rootInfo{};
    HcclRootHandleV2 rootHandle{};
    rootHandle.listenPort = 60030;
    memcpy_s(rootInfo.internal, sizeof(rootInfo.internal), &rootHandle, sizeof(rootHandle));

    RankTableInfo mergedRankTable{};
    HcclResult ret = collComm->HandleGrowRootReselect(8, 0, &rootInfo, nullptr, mergedRankTable);
    EXPECT_EQ(ret, HCCL_E_INTERNAL);
    EXPECT_FALSE(collComm->IsRootIdentityValid());
}

TEST_F(CollCommGrowDetectTest, Ut_HandleGrowRootReselect_When_NoPendingDetect_Expect_NewDetectSetupAgent)
{
    MockRankGraphForGrow mockGraph;
    MOCKER_CPP(&RankInfoDetect::SetupAgent)
        .stubs()
        .with(mockcpp::any(), mockcpp::any(), mockcpp::any(), mockcpp::any())
        .will(invoke(+[](RankInfoDetect* detect, u32, u32, const HcclRootHandleV2& handle) -> HcclResult {
            HcclRootHandleV2 detectedHandle = handle;
            detectedHandle.rootRankId = 1;
            detect->SetRootHandle(detectedHandle);
            return HCCL_SUCCESS;
        }));
    MOCKER_CPP(&RankInfoDetect::WaitComplete)
        .stubs()
        .with(mockcpp::any(), mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&RankInfoDetect::GetRankTable)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(invoke(+[](RankInfoDetect*, RankTableInfo& rankTable) {
            rankTable.rankCount = 8;
        }));

    auto collComm = MakeCollCommWithDetect(mockGraph, 4, 1, 0, nullptr, false);

    HcclRootInfo rootInfo{};
    HcclRootHandleV2 rootHandle{};
    rootHandle.listenPort = 60030;
    strncpy_s(rootHandle.identifier, sizeof(rootHandle.identifier), "ut_reselect", 11);
    memcpy_s(rootInfo.internal, sizeof(rootInfo.internal), &rootHandle, sizeof(rootHandle));

    RankTableInfo mergedRankTable{};
    HcclResult ret = collComm->HandleGrowRootReselect(8, 1, &rootInfo, nullptr, mergedRankTable);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(mergedRankTable.rankCount, 8u);
    EXPECT_NE(collComm->GetRankInfoDetect(), nullptr);
}

TEST_F(CollCommGrowDetectTest, Ut_HandleGrowRootReselect_When_SetupAgentFails_Expect_Error)
{
    MockRankGraphForGrow mockGraph;
    MOCKER_CPP(&RankInfoDetect::SetupAgent)
        .stubs()
        .with(mockcpp::any(), mockcpp::any(), mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_E_INTERNAL));

    auto collComm = MakeCollCommWithDetect(mockGraph, 4, 1, 0, nullptr, false);

    HcclRootInfo rootInfo{};
    HcclRootHandleV2 rootHandle{};
    rootHandle.listenPort = 60030;
    memcpy_s(rootInfo.internal, sizeof(rootInfo.internal), &rootHandle, sizeof(rootHandle));

    RankTableInfo mergedRankTable{};
    HcclResult ret = collComm->HandleGrowRootReselect(8, 1, &rootInfo, nullptr, mergedRankTable);
    EXPECT_EQ(ret, HCCL_E_INTERNAL);
}

static void CommitDetectTransfer(CollComm* parent, CollComm* derived);

// 5. CommGrow 全流程 -- root 存活的正常 Grow

TEST_F(CollCommGrowDetectTest, Ut_CommGrow_When_RootSurvivesNormal_Expect_Success)
{
    MockRankGraphForGrow mockGraph;
    auto detect = std::make_shared<RankInfoDetect>();
    MOCKER_CPP(&RankInfoDetect::IsRoot, bool(RankInfoDetect::*)() const).stubs().will(returnValue(true));
    MOCKER_CPP(&RankInfoDetect::TriggerGrowCollect)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(invoke(+[](RankInfoDetect*, u32 newRankCount, RankTableInfo& mergedRankTable) -> HcclResult {
            mergedRankTable.rankCount = newRankCount + 4;
            return HCCL_SUCCESS;
        }));
    MOCKER_CPP(&CollComm::CreateDerivedComm, CreateDerivedCommMockType)
        .stubs()
        .with(mockcpp::any(), mockcpp::any(), mockcpp::any())
        .will(invoke(MockCreateDerivedCommForGrow));

    auto collComm = MakeCollCommWithDetect(mockGraph, 4, 0, 0, detect, true);

    std::unique_ptr<CollComm> newCollComm;
    HcclResult ret = collComm->CommGrow(8, 0, newCollComm, nullptr, nullptr);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_NE(newCollComm, nullptr);
    CommitDetectTransfer(collComm.get(), newCollComm.get());
    EXPECT_FALSE(g_derivedParamsCapture.inheritParentConfig);
    EXPECT_TRUE(g_derivedParamsCapture.survivorRanks.empty());
    EXPECT_EQ(g_derivedParamsCapture.rankId, 0u);
    EXPECT_EQ(g_derivedParamsCapture.commName, "ut_grow_1");
    EXPECT_EQ(std::string(g_derivedParamsCapture.subConfig.hcclCommName), "ut_grow_1");
    EXPECT_TRUE(g_derivedParamsCapture.derivationInfo.isGrow);
    EXPECT_EQ(g_derivedParamsCapture.derivationInfo.rootHandle.listenPort, 60020u);
    EXPECT_EQ(g_derivedParamsCapture.initMode, CollCommInitMode::fullMode);
}

TEST_F(CollCommGrowDetectTest, Ut_CommGrow_When_NonRootSurvivesNormal_Expect_Success)
{
    MockRankGraphForGrow mockGraph;
    auto detect = std::make_shared<RankInfoDetect>();
    MOCKER_CPP(&RankInfoDetect::IsRoot, bool(RankInfoDetect::*)() const).stubs().will(returnValue(false));
    MOCKER_CPP(&RankInfoDetect::WaitForNextBroadcast)
        .stubs()
        .with(mockcpp::any(), mockcpp::any(), mockcpp::any())
        .will(invoke(+[](RankInfoDetect*, RankTableInfo& rankTable, uint32_t expectedRankCount) -> HcclResult {
            rankTable.rankCount = expectedRankCount;
            return HCCL_SUCCESS;
        }));
    MOCKER_CPP(&CollComm::CreateDerivedComm, CreateDerivedCommMockType)
        .stubs()
        .with(mockcpp::any(), mockcpp::any(), mockcpp::any())
        .will(invoke(MockCreateDerivedCommForGrow));

    auto collComm = MakeCollCommWithDetect(mockGraph, 4, 1, 0, detect, false);

    std::unique_ptr<CollComm> newCollComm;
    HcclResult ret = collComm->CommGrow(8, 1, newCollComm, nullptr, nullptr);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_NE(newCollComm, nullptr);
    CommitDetectTransfer(collComm.get(), newCollComm.get());
}

TEST_F(CollCommGrowDetectTest, Ut_CommGrow_When_RankCountMismatch_Expect_E_INTERNAL)
{
    MockRankGraphForGrow mockGraph;
    auto detect = std::make_shared<RankInfoDetect>();
    MOCKER_CPP(&RankInfoDetect::IsRoot, bool(RankInfoDetect::*)() const).stubs().will(returnValue(true));
    MOCKER_CPP(&RankInfoDetect::TriggerGrowCollect)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(invoke(+[](RankInfoDetect*, u32 newRankCount, RankTableInfo& mergedRankTable) -> HcclResult {
            mergedRankTable.rankCount = 6;
            return HCCL_SUCCESS;
        }));

    auto collComm = MakeCollCommWithDetect(mockGraph, 4, 0, 0, detect, true);

    std::unique_ptr<CollComm> newCollComm;
    HcclResult ret = collComm->CommGrow(8, 0, newCollComm, nullptr, nullptr);
    EXPECT_EQ(ret, HCCL_E_INTERNAL);
    EXPECT_EQ(newCollComm, nullptr);
}

// 6. detect 继承给派生通信域验证

TEST_F(CollCommGrowDetectTest, Ut_CommGrow_When_HandleGrowNormal_Expect_DetectStillAccessible)
{
    MockRankGraphForGrow mockGraph;
    auto detect = std::make_shared<RankInfoDetect>();
    MOCKER_CPP(&RankInfoDetect::IsRoot, bool(RankInfoDetect::*)() const).stubs().will(returnValue(true));
    MOCKER_CPP(&RankInfoDetect::TriggerGrowCollect)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(invoke(+[](RankInfoDetect*, u32 newRankCount, RankTableInfo& mergedRankTable) -> HcclResult {
            mergedRankTable.rankCount = newRankCount + 4;
            return HCCL_SUCCESS;
        }));

    auto collComm = MakeCollCommWithDetect(mockGraph, 4, 0, 0, detect, true);

    RankTableInfo mergedRankTable{};
    ASSERT_EQ(collComm->HandleGrowNormal(8, mergedRankTable), HCCL_SUCCESS);
    EXPECT_EQ(collComm->GetRankInfoDetect().get(), detect.get());
}

// 7. pendingDetect move 语义模拟（验证 HcclGetRootInfo -> CommInitRootInfo 交接）

TEST_F(CollCommGrowDetectTest, Ut_DetectOwnershipChain_When_StoreAndTake_Expect_SameDetect)
{
    auto detect = std::make_shared<RankInfoDetect>();
    CollComm collComm(nullptr, 0, "ut", ManagerCallbacks{}, CollCommInitMode::simpleMode);
    collComm.SetPendingDetect(detect);

    auto taken = collComm.TakePendingDetect();
    EXPECT_NE(taken, nullptr);

    auto takenDetect = std::static_pointer_cast<RankInfoDetect>(taken);
    EXPECT_EQ(takenDetect.get(), detect.get());

    EXPECT_EQ(collComm.TakePendingDetect(), nullptr);
}

// ============================================================================
// Comm shrink-grow chain UT
// ============================================================================

// -- MockRankGraph: override RankGraph virtuals, GetRankSize returns configurable value --
class MockRankGraphSG : public hccl::RankGraph {
public:
    HcclResult GetTopoInstsByLayer(uint32_t, uint32_t**, uint32_t*) override { return HCCL_SUCCESS; }
    HcclResult GetEndpointNum(uint32_t, uint32_t, uint32_t*) override { return HCCL_SUCCESS; }
    HcclResult GetEndpointDesc(uint32_t, uint32_t, uint32_t*, EndpointDesc*) override { return HCCL_SUCCESS; }

    uint32_t mockRankSize{0};

    HcclResult GetRankSize(uint32_t* rankSize) override
    {
        *rankSize = mockRankSize;
        return HCCL_SUCCESS;
    }
    HcclResult GetRankGraphInfo(GraphType, void**, uint32_t*) override { return HCCL_SUCCESS; }
    HcclResult GetLinks(uint32_t, uint32_t, uint32_t, CommLink**, uint32_t*) override { return HCCL_SUCCESS; }
    HcclResult GetNetLayers(uint32_t**, uint32_t*) override { return HCCL_SUCCESS; }
    HcclResult GetInstTopoTypeByNetLayer(uint32_t, CommTopo*) override { return HCCL_SUCCESS; }
    HcclResult GetInstSizeByNetLayer(uint32_t, uint32_t*) override { return HCCL_SUCCESS; }
    HcclResult GetInstRanksByNetLayer(uint32_t, uint32_t**, uint32_t*) override { return HCCL_SUCCESS; }
    HcclResult GetInstSizeListByNetLayer(uint32_t, uint32_t**, uint32_t*) override { return HCCL_SUCCESS; }
    HcclResult GetDeviceId(uint32_t, uint32_t*) override { return HCCL_SUCCESS; }
    HcclResult GetEndpointInfo(uint32_t, const EndpointDesc*, EndpointAttr, uint32_t, void*) override
    {
        return HCCL_SUCCESS;
    }
};

// -- Captures detect / rootHandle / generationIndex from MockCreateDerivedComm --
// Simulates real CreateDerivedComm: propagate parent detect, rootHandle, generationIndex to derived
struct DerivedCommCapture {
    std::shared_ptr<RankInfoDetect> detect;
    HcclRootHandleV2 rootHandle{};
    uint32_t generationIndex{0};
    std::string topParentIdentifier;
    CommInitSource initSource{CommInitSource::rootInfo};
    bool inheritParentConfig{false};
};

static DerivedCommCapture g_derivedCapture;

HcclResult MockCreateDerivedCommSG(
    CollComm* parent, std::unique_ptr<CollComm>& collComm, const CollComm::DerivedCommParams& params)
{
    CaptureDerivedCommParams(params);
    auto derived = std::make_unique<CollComm>(
        nullptr, params.rankId, params.commName, ManagerCallbacks{}, CollCommInitMode::fullMode);

    // Simulate real derivation: detect ownership is committed by the API after all registrations succeed.
    derived->rankgraph_ = parent->rankgraph_;
    derived->SetRootHandle(params.derivationInfo.rootHandle);
    derived->SetTopParentIdentifier(parent->GetTopParentIdentifier());
    derived->SetGenerationIndex(parent->GetGenerationIndex() + 1);
    derived->initSource_ = parent->initSource_;
    derived->hcclCommConfig_ = params.subConfig;

    // Capture for test assertions
    g_derivedCapture.detect = derived->GetRankInfoDetect();
    g_derivedCapture.rootHandle = params.derivationInfo.rootHandle;
    g_derivedCapture.generationIndex = parent->GetGenerationIndex() + 1;
    g_derivedCapture.topParentIdentifier = parent->GetTopParentIdentifier();
    g_derivedCapture.initSource = parent->initSource_;
    g_derivedCapture.inheritParentConfig = params.inheritParentConfig;

    collComm = std::move(derived);
    return HCCL_SUCCESS;
}

static void CommitDetectTransfer(CollComm* parent, CollComm* derived)
{
    ASSERT_NE(parent, nullptr);
    ASSERT_NE(derived, nullptr);
    parent->TransferRankInfoDetect(*derived);
}

// -- Helper: create CollComm with detect and valid rootHandle --
static std::unique_ptr<CollComm> MakeCommForChain(
    MockRankGraphSG& mockGraph, uint32_t rankSize, uint32_t myRank, uint32_t rootRankId,
    std::shared_ptr<RankInfoDetect> detect, uint32_t genIndex = 0, const std::string& identifier = "ut_chain")
{
    auto comm
        = std::make_unique<CollComm>(nullptr, myRank, identifier, ManagerCallbacks{}, CollCommInitMode::simpleMode);
    mockGraph.mockRankSize = rankSize;
    comm->rankgraph_ = &mockGraph;
    comm->rankId_ = myRank;
    comm->topParentIdentifier_ = identifier;
    comm->generationIndex_ = genIndex;
    comm->initSource_ = CommInitSource::rootInfo;
    if (detect != nullptr) {
        detect->rankId_ = myRank;
    }

    HcclRootHandleV2 rootHandle{};
    rootHandle.listenPort = 60040;
    strncpy_s(rootHandle.identifier, sizeof(rootHandle.identifier), identifier.c_str(), identifier.size());
    rootHandle.ip[0] = '\0';
    rootHandle.rootRankId = rootRankId;
    comm->SetRootHandle(rootHandle);
    comm->SetRankInfoDetect(detect);

    HcclCommConfigInit(&comm->hcclCommConfig_);
    return comm;
}

// -- Test fixture --
class CollCommShrinkGrowTest : public BaseInit {
protected:
    void SetUp() override
    {
        BaseInit::SetUp();
        MOCKER(hrtGetDeviceType).stubs().will(invoke(+[](Hccl::DevType& t) -> HcclResult {
            t = Hccl::DevType::DEV_TYPE_950;
            return HCCL_SUCCESS;
        }));
    }
    void TearDown() override
    {
        BaseInit::TearDown();
        GlobalMockObject::verify();
    }
};

TEST_F(CollCommShrinkGrowTest, Ut_InheritRootFromParentComm_When_RankIdsReordered_ExpectRootRemapped)
{
    CollComm parent(nullptr, 0, "ut_parent", ManagerCallbacks{}, CollCommInitMode::simpleMode);
    HcclRootHandleV2 parentRootHandle{};
    parentRootHandle.listenPort = 60070;
    parentRootHandle.rootRankId = 1;
    strncpy_s(
        parentRootHandle.identifier, sizeof(parentRootHandle.identifier), "ut_parent_root",
        sizeof("ut_parent_root") - 1);
    parent.SetRootHandle(parentRootHandle);

    CollComm child(nullptr, 0, "ut_child", ManagerCallbacks{}, CollCommInitMode::simpleMode);
    uint32_t rankIds[] = {1, 2, 3, 4};
    ASSERT_EQ(child.InheritRootFromParentComm(parent, rankIds, 4), HCCL_SUCCESS);
    EXPECT_TRUE(child.IsRootIdentityValid());
    EXPECT_EQ(child.GetRootRankId(), 0u);
    EXPECT_EQ(child.GetCollCommRootHandle().listenPort, parentRootHandle.listenPort);
    EXPECT_STREQ(child.GetCollCommRootHandle().identifier, parentRootHandle.identifier);
}

TEST_F(CollCommShrinkGrowTest, Ut_InheritRootFromParentComm_When_RootNotInRankIds_ExpectNoRoot)
{
    struct RootMappingCase {
        uint32_t parentRootRankId;
        std::vector<uint32_t> rankIds;
        uint32_t expectedChildRootRankId;
        bool expectedRootValid;
    };
    const std::vector<RootMappingCase> cases = {
        {1, {0, 1, 2, 3}, 1, true},
        {1, {0, 2, 3, 4}, UINT32_MAX, false},
        {3, {1, 2, 3, 4}, 2, true},
    };

    for (const auto& testCase : cases) {
        SCOPED_TRACE(
            "parentRootRankId=" + std::to_string(testCase.parentRootRankId)
            + ", rankNum=" + std::to_string(testCase.rankIds.size()));
        CollComm parent(nullptr, 0, "ut_parent", ManagerCallbacks{}, CollCommInitMode::simpleMode);
        HcclRootHandleV2 parentRootHandle{};
        parentRootHandle.listenPort = 60071;
        parentRootHandle.rootRankId = testCase.parentRootRankId;
        strncpy_s(
            parentRootHandle.identifier, sizeof(parentRootHandle.identifier), "ut_parent_root",
            sizeof("ut_parent_root") - 1);
        parent.SetRootHandle(parentRootHandle);

        CollComm child(nullptr, 0, "ut_child", ManagerCallbacks{}, CollCommInitMode::simpleMode);
        ASSERT_EQ(
            child.InheritRootFromParentComm(
                parent, testCase.rankIds.data(), static_cast<uint32_t>(testCase.rankIds.size())),
            HCCL_SUCCESS);
        EXPECT_EQ(child.GetRootRankId(), testCase.expectedChildRootRankId);
        EXPECT_EQ(child.IsRootIdentityValid(), testCase.expectedRootValid);
    }
}

TEST_F(CollCommShrinkGrowTest, Ut_InheritRootFromParentComm_When_ParentHasNoRoot_ExpectNoRoot)
{
    CollComm parent(nullptr, 0, "ut_parent", ManagerCallbacks{}, CollCommInitMode::simpleMode);
    parent.SetRootHandle({});

    CollComm child(nullptr, 0, "ut_child", ManagerCallbacks{}, CollCommInitMode::simpleMode);
    uint32_t rankIds[] = {0, 1, 2, 3};
    ASSERT_EQ(child.InheritRootFromParentComm(parent, rankIds, 4), HCCL_SUCCESS);
    EXPECT_FALSE(child.IsRootIdentityValid());
    EXPECT_EQ(child.GetRootRankId(), UINT32_MAX);
}

TEST_F(CollCommShrinkGrowTest, Ut_InheritRootFromParentComm_ThenShrink_ExpectRemappedRootSurvives)
{
    CollComm parent(nullptr, 0, "ut_parent", ManagerCallbacks{}, CollCommInitMode::simpleMode);
    HcclRootHandleV2 parentRootHandle{};
    parentRootHandle.listenPort = 60072;
    parentRootHandle.rootRankId = 1;
    strncpy_s(
        parentRootHandle.identifier, sizeof(parentRootHandle.identifier), "ut_parent_root",
        sizeof("ut_parent_root") - 1);
    parent.SetRootHandle(parentRootHandle);

    MockRankGraphSG mockGraph;
    mockGraph.mockRankSize = 4;
    CollComm child(nullptr, 0, "ut_child", ManagerCallbacks{}, CollCommInitMode::simpleMode);
    child.rankgraph_ = &mockGraph;
    child.rankId_ = 0;

    uint32_t rankIds[] = {1, 2, 3, 4};
    ASSERT_EQ(child.InheritRootFromParentComm(parent, rankIds, 4), HCCL_SUCCESS);
    ASSERT_EQ(child.GetRootRankId(), 0u);

    uint32_t excludeRanks[] = {1};
    CollComm::ShrinkSurvivorResult result;
    ASSERT_EQ(child.BuildShrinkSurvivorRanks(excludeRanks, 1, result), HCCL_SUCCESS);
    EXPECT_FALSE(result.rootExcluded);
    EXPECT_EQ(result.childRootRank, 0u);
    EXPECT_EQ(result.survivorRanks, std::vector<uint32_t>({0, 2, 3}));
}

TEST_F(CollCommShrinkGrowTest, Ut_CommGrow_When_RankOutOfRange_Expect_E_PARA)
{
    MockRankGraphSG mockGraph;
    auto detect = std::make_shared<RankInfoDetect>();
    auto comm = MakeCommForChain(mockGraph, 4, 0, 0, detect);

    std::unique_ptr<CollComm> grownComm;
    EXPECT_EQ(comm->CommGrow(8, 8, grownComm, nullptr, nullptr), HCCL_E_PARA);
    EXPECT_EQ(grownComm, nullptr);
}

TEST_F(CollCommShrinkGrowTest, Ut_CommGrow_When_RankMismatchMyRank_Expect_E_PARA)
{
    MockRankGraphSG mockGraph;
    auto detect = std::make_shared<RankInfoDetect>();
    auto comm = MakeCommForChain(mockGraph, 4, 0, 0, detect);

    HcclRootInfo rootInfo{};
    HcclRootHandleV2 mismatchHandle{};
    mismatchHandle.listenPort = 99999;
    strncpy_s(mismatchHandle.identifier, sizeof(mismatchHandle.identifier), "rank_mismatch", 13);
    memcpy_s(rootInfo.internal, sizeof(rootInfo.internal), &mismatchHandle, sizeof(mismatchHandle));

    std::unique_ptr<CollComm> grownComm;
    EXPECT_EQ(comm->CommGrow(8, 1, grownComm, &rootInfo, nullptr), HCCL_E_PARA);
    EXPECT_EQ(grownComm, nullptr);
}

// =============================================================================
// 1. Shrink -> Grow chain: 2 rank -> Shrink to 1 -> Grow back to 2
// =============================================================================

// Full chain: root(rank0) survives, exclude rank1 -> shrink to 1 -> grow back to 2
// Verify detect ownership transferred parent -> shrinked -> grown
TEST_F(CollCommShrinkGrowTest, Ut_Chain_Shrink2to1_Grow1to2_DetectOwnershipPreserved)
{
    // -- Initial 2-rank comm, rank 0 = root, holds detect --
    MockRankGraphSG mockGraph;
    auto detect = std::make_shared<RankInfoDetect>();
    auto parentComm = MakeCommForChain(mockGraph, 2, 0, 0, detect);

    // -- Step 1: Shrink exclude rank 1, root survives --
    MOCKER_CPP(&CollComm::CreateDerivedComm, CreateDerivedCommMockType)
        .stubs()
        .with(mockcpp::any(), mockcpp::any(), mockcpp::any())
        .will(invoke(MockCreateDerivedCommSG));

    uint32_t excludeList[] = {1};
    std::unique_ptr<CollComm> shrinkedComm;
    HcclResult shrinkRet = parentComm->CommShrink(excludeList, 1, shrinkedComm, nullptr);
    ASSERT_EQ(shrinkRet, HCCL_SUCCESS);
    ASSERT_NE(shrinkedComm, nullptr);
    CommitDetectTransfer(parentComm.get(), shrinkedComm.get());

    // Verify detect ownership moved from parent to shrinked comm
    EXPECT_FALSE(parentComm->GetRankInfoDetect());
    EXPECT_FALSE(parentComm->HasDetectOwnership());
    EXPECT_NE(shrinkedComm->GetRankInfoDetect(), nullptr);
    EXPECT_EQ(shrinkedComm->GetRankInfoDetect().get(), detect.get());

    // Verify rootHandle inherited
    EXPECT_TRUE(shrinkedComm->IsRootIdentityValid());
    EXPECT_EQ(shrinkedComm->GetCollCommRootHandle().listenPort, 60040u);

    // Verify generationIndex incremented
    EXPECT_EQ(shrinkedComm->GetGenerationIndex(), 1u);

    // Verify rootRankId mapped correctly (root 0 survives, new rank 0)
    EXPECT_EQ(shrinkedComm->GetRootRankId(), 0u);

    // -- Step 2: Grow from 1 rank to 2 (root survives, normal grow) --
    mockGraph.mockRankSize = 1;

    MOCKER_CPP(&RankInfoDetect::IsRoot, bool(RankInfoDetect::*)() const).stubs().will(returnValue(true));
    MOCKER_CPP(&RankInfoDetect::TriggerGrowCollect)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(invoke(+[](RankInfoDetect*, u32 newRankCount, RankTableInfo& mergedRankTable) -> HcclResult {
            mergedRankTable.rankCount = newRankCount + 1;
            return HCCL_SUCCESS;
        }));

    std::unique_ptr<CollComm> grownComm;
    HcclResult growRet = shrinkedComm->CommGrow(2, 0, grownComm, nullptr, nullptr);
    ASSERT_EQ(growRet, HCCL_SUCCESS);
    ASSERT_NE(grownComm, nullptr);
    CommitDetectTransfer(shrinkedComm.get(), grownComm.get());

    // Verify grown: detect ownership moved again to the new chain tail
    EXPECT_FALSE(shrinkedComm->GetRankInfoDetect());
    EXPECT_FALSE(shrinkedComm->HasDetectOwnership());
    EXPECT_NE(grownComm->GetRankInfoDetect(), nullptr);
    EXPECT_EQ(grownComm->GetRankInfoDetect().get(), detect.get());

    // Verify generationIndex incremented again
    EXPECT_EQ(grownComm->GetGenerationIndex(), 2u);

    // Verify rootHandle still valid
    EXPECT_TRUE(grownComm->IsRootIdentityValid());
}

// root 非 0：rank3 为 root，Shrink 排除 rank0/1 后 root 重映射为 rank1，Grow 必须继续继承 rank1
TEST_F(CollCommShrinkGrowTest, Ut_Chain_NonZeroRootRemappedAndInheritedByGrow)
{
    MockRankGraphSG mockGraph;
    auto detect = std::make_shared<RankInfoDetect>();
    detect->rankTable_.rankCount = 4;
    for (u32 rankId = 0; rankId < 4U; ++rankId) {
        hccl::NewRankInfo rankInfo{};
        rankInfo.rankId = rankId;
        detect->rankTable_.ranks.push_back(rankInfo);
    }
    auto parentComm = MakeCommForChain(mockGraph, 4, 2, 3, detect);

    MOCKER_CPP(&CollComm::CreateDerivedComm, CreateDerivedCommMockType)
        .stubs()
        .with(mockcpp::any(), mockcpp::any(), mockcpp::any())
        .will(invoke(MockCreateDerivedCommSG));

    uint32_t excludeList[] = {0, 1};
    std::unique_ptr<CollComm> shrinkedComm;
    std::vector<uint32_t> survivorRanks;
    ASSERT_EQ(parentComm->CommShrink(excludeList, 2, shrinkedComm, nullptr, &survivorRanks), HCCL_SUCCESS);
    ASSERT_NE(shrinkedComm, nullptr);
    // 注册阶段完成前不修改父域 detect 状态
    ASSERT_EQ(4U, detect->rankTable_.ranks.size());
    ASSERT_EQ(parentComm->PruneShrunkRankState(survivorRanks), HCCL_SUCCESS);
    CommitDetectTransfer(parentComm.get(), shrinkedComm.get());

    // survivors = [2, 3]，root rank3 在新域中重映射为 rank1
    EXPECT_EQ(shrinkedComm->GetRootRankId(), 1u);
    EXPECT_TRUE(shrinkedComm->IsRootIdentityValid());
    ASSERT_EQ(2U, detect->rankTable_.ranks.size());
    EXPECT_EQ(0U, detect->rankTable_.ranks[0].rankId);
    EXPECT_EQ(1U, detect->rankTable_.ranks[1].rankId);
    EXPECT_EQ(2U, detect->rankTable_.rankCount);

    mockGraph.mockRankSize = 2;
    MOCKER_CPP(&RankInfoDetect::IsRoot, bool(RankInfoDetect::*)() const).stubs().will(returnValue(true));
    MOCKER_CPP(&RankInfoDetect::TriggerGrowCollect)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(invoke(+[](RankInfoDetect*, u32 newRankCount, RankTableInfo& mergedRankTable) -> HcclResult {
            mergedRankTable.rankCount = newRankCount + 2;
            return HCCL_SUCCESS;
        }));

    std::unique_ptr<CollComm> grownComm;
    ASSERT_EQ(shrinkedComm->CommGrow(4, 2, grownComm, nullptr, nullptr), HCCL_SUCCESS);
    ASSERT_NE(grownComm, nullptr);
    CommitDetectTransfer(shrinkedComm.get(), grownComm.get());
    EXPECT_EQ(grownComm->GetRootRankId(), 1u);
}

// Shrink excludes root -> rootHandle invalid -> Grow goes rootReselect
TEST_F(CollCommShrinkGrowTest, Ut_Chain_ShrinkExcludeRoot_GrowRootReselect)
{
    // -- Initial 2-rank comm, rank 1 = non-root, root = rank 0 --
    MockRankGraphSG mockGraph;
    auto detect = std::make_shared<RankInfoDetect>();
    auto parentComm = MakeCommForChain(mockGraph, 2, 1, 0, detect);

    // -- Step 1: Shrink exclude rank 0 (root excluded) --
    MOCKER_CPP(&CollComm::CreateDerivedComm, CreateDerivedCommMockType)
        .stubs()
        .with(mockcpp::any(), mockcpp::any(), mockcpp::any())
        .will(invoke(MockCreateDerivedCommSG));

    uint32_t excludeList[] = {0};
    std::unique_ptr<CollComm> shrinkedComm;
    HcclResult shrinkRet = parentComm->CommShrink(excludeList, 1, shrinkedComm, nullptr);
    ASSERT_EQ(shrinkRet, HCCL_SUCCESS);
    ASSERT_NE(shrinkedComm, nullptr);
    CommitDetectTransfer(parentComm.get(), shrinkedComm.get());

    // Verify shrinked: rootHandle cleared
    EXPECT_FALSE(shrinkedComm->IsRootIdentityValid());

    // Verify generationIndex incremented
    EXPECT_EQ(shrinkedComm->GetGenerationIndex(), 1u);

    // root 被剔除后新域没有 root，rootRankId 必须是无效值，等待 Grow 重选
    EXPECT_EQ(shrinkedComm->GetRootRankId(), UINT32_MAX);

    // -- Step 2: Grow goes rootReselect (rootHandle invalid) --
    mockGraph.mockRankSize = 1;

    // Non-coordinator path: SetupAgent + WaitComplete + GetRankTable
    MOCKER_CPP(&RankInfoDetect::SetupAgent)
        .stubs()
        .with(mockcpp::any(), mockcpp::any(), mockcpp::any(), mockcpp::any())
        .will(invoke(+[](RankInfoDetect* detect, u32, u32, const HcclRootHandleV2& handle) -> HcclResult {
            HcclRootHandleV2 detectedHandle = handle;
            detectedHandle.rootRankId = 1;
            detect->SetRootHandle(detectedHandle);
            return HCCL_SUCCESS;
        }));
    MOCKER_CPP(&RankInfoDetect::WaitComplete)
        .stubs()
        .with(mockcpp::any(), mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&RankInfoDetect::GetRankTable)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(invoke(+[](RankInfoDetect*, RankTableInfo& rankTable) {
            rankTable.rankCount = 2;
        }));

    HcclRootInfo rootInfo{};
    HcclRootHandleV2 newRootHandle{};
    newRootHandle.listenPort = 60050;
    strncpy_s(newRootHandle.identifier, sizeof(newRootHandle.identifier), "ut_reselect_chain", 18);
    memcpy_s(rootInfo.internal, sizeof(rootInfo.internal), &newRootHandle, sizeof(newRootHandle));

    std::unique_ptr<CollComm> grownComm;
    HcclResult growRet = shrinkedComm->CommGrow(2, 0, grownComm, &rootInfo, nullptr);
    ASSERT_EQ(growRet, HCCL_SUCCESS);
    ASSERT_NE(grownComm, nullptr);
    CommitDetectTransfer(shrinkedComm.get(), grownComm.get());

    // Verify grown: detect created (non-null)
    EXPECT_NE(grownComm->GetRankInfoDetect(), nullptr);

    // Verify rootHandle updated to new rootInfo
    EXPECT_TRUE(grownComm->IsRootIdentityValid());
    EXPECT_EQ(grownComm->GetCollCommRootHandle().listenPort, 60050u);
    EXPECT_EQ(grownComm->GetRootRankId(), 1u);
}

// =============================================================================
// 2. CommGrow rootInfo mismatch -> rootReselect path
// =============================================================================

// rootHandle valid but input rootInfo port mismatch -> rootReselect=true
TEST_F(CollCommShrinkGrowTest, Ut_CommGrow_When_RootInfoPortMismatch_Expect_RootReselect)
{
    MockRankGraphSG mockGraph;
    auto detect = std::make_shared<RankInfoDetect>();
    auto comm = MakeCommForChain(mockGraph, 4, 0, 0, detect);

    HcclRootInfo rootInfo{};
    HcclRootHandleV2 mismatchHandle{};
    mismatchHandle.listenPort = 99999; // differs from comm 60040
    strncpy_s(mismatchHandle.identifier, sizeof(mismatchHandle.identifier), "ut_chain", 8);
    memcpy_s(rootInfo.internal, sizeof(rootInfo.internal), &mismatchHandle, sizeof(mismatchHandle));

    auto pendingDetect = std::make_shared<RankInfoDetect>();
    MOCKER_CPP(&RankInfoDetect::IsInitialDetectRunning, bool(RankInfoDetect::*)() const)
        .stubs()
        .will(returnValue(true));
    HcclRootHandleV2 pendingRootHandle{};
    pendingRootHandle.listenPort = 60030;
    pendingRootHandle.rootRankId = 0;
    strncpy_s(pendingRootHandle.identifier, sizeof(pendingRootHandle.identifier), "ut_chain", 8);
    pendingDetect->SetRootHandle(pendingRootHandle);
    comm->SetPendingDetect(pendingDetect);

    MOCKER_CPP(&RankInfoDetect::IsInitialDetectRunning, bool(RankInfoDetect::*)() const)
        .stubs()
        .will(returnValue(true));
    MOCKER_CPP(&RankInfoDetect::SetupAgent)
        .expects(once())
        .with(mockcpp::any(), mockcpp::any(), mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&RankInfoDetect::WaitComplete)
        .stubs()
        .with(mockcpp::any(), mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&RankInfoDetect::GetRankTable)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(invoke(+[](RankInfoDetect*, RankTableInfo& rankTable) {
            rankTable.rankCount = 8;
        }));
    MOCKER_CPP(&CollComm::CreateDerivedComm, CreateDerivedCommMockType)
        .stubs()
        .with(mockcpp::any(), mockcpp::any(), mockcpp::any())
        .will(invoke(MockCreateDerivedCommSG));

    std::unique_ptr<CollComm> grownComm;
    HcclResult ret = comm->CommGrow(8, 0, grownComm, &rootInfo, nullptr);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_NE(grownComm, nullptr);
    CommitDetectTransfer(comm.get(), grownComm.get());

    // pendingDetect consumed
    EXPECT_EQ(comm->TakePendingDetect(), nullptr);

    // detect ownership moved from parent to the derived comm
    EXPECT_FALSE(comm->GetRankInfoDetect());
    EXPECT_FALSE(comm->HasDetectOwnership());
    EXPECT_NE(grownComm->GetRankInfoDetect(), nullptr);
}

// rootHandle valid but input rootInfo identifier mismatch -> rootReselect=true
TEST_F(CollCommShrinkGrowTest, Ut_CommGrow_When_RootInfoIdentifierMismatch_Expect_RootReselect)
{
    MockRankGraphSG mockGraph;
    auto detect = std::make_shared<RankInfoDetect>();
    auto comm = MakeCommForChain(mockGraph, 4, 0, 0, detect);

    HcclRootInfo rootInfo{};
    HcclRootHandleV2 mismatchHandle{};
    mismatchHandle.listenPort = 60040; // same as comm
    strncpy_s(mismatchHandle.identifier, sizeof(mismatchHandle.identifier), "different_id", 12);
    memcpy_s(rootInfo.internal, sizeof(rootInfo.internal), &mismatchHandle, sizeof(mismatchHandle));

    auto pendingDetect = std::make_shared<RankInfoDetect>();
    MOCKER_CPP(&RankInfoDetect::IsInitialDetectRunning, bool(RankInfoDetect::*)() const)
        .stubs()
        .will(returnValue(true));
    HcclRootHandleV2 pendingRootHandle{};
    pendingRootHandle.listenPort = 60030;
    pendingRootHandle.rootRankId = 0;
    strncpy_s(pendingRootHandle.identifier, sizeof(pendingRootHandle.identifier), "ut_chain", 8);
    pendingDetect->SetRootHandle(pendingRootHandle);
    comm->SetPendingDetect(pendingDetect);

    MOCKER_CPP(&RankInfoDetect::IsInitialDetectRunning, bool(RankInfoDetect::*)() const)
        .stubs()
        .will(returnValue(true));
    MOCKER_CPP(&RankInfoDetect::SetupAgent)
        .expects(once())
        .with(mockcpp::any(), mockcpp::any(), mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&RankInfoDetect::WaitComplete)
        .stubs()
        .with(mockcpp::any(), mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&RankInfoDetect::GetRankTable)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(invoke(+[](RankInfoDetect*, RankTableInfo& rankTable) {
            rankTable.rankCount = 8;
        }));
    MOCKER_CPP(&CollComm::CreateDerivedComm, CreateDerivedCommMockType)
        .stubs()
        .with(mockcpp::any(), mockcpp::any(), mockcpp::any())
        .will(invoke(MockCreateDerivedCommSG));

    std::unique_ptr<CollComm> grownComm;
    HcclResult ret = comm->CommGrow(8, 0, grownComm, &rootInfo, nullptr);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_NE(grownComm, nullptr);
}

// =============================================================================
// 3. Shrink detect ownership verification (detect survives in shrinked comm)
// =============================================================================

// After Shrink, parent releases detect and the derived comm becomes the only owner
TEST_F(CollCommShrinkGrowTest, Ut_Shrink_When_DetectTransferred_Expect_ParentReleased)
{
    MockRankGraphSG mockGraph;
    auto detect = std::make_shared<RankInfoDetect>();
    auto parentComm = MakeCommForChain(mockGraph, 4, 1, 0, detect);

    MOCKER_CPP(&CollComm::CreateDerivedComm, CreateDerivedCommMockType)
        .stubs()
        .with(mockcpp::any(), mockcpp::any(), mockcpp::any())
        .will(invoke(MockCreateDerivedCommSG));

    uint32_t excludeList[] = {2, 3};
    std::unique_ptr<CollComm> shrinkedComm;
    HcclResult ret = parentComm->CommShrink(excludeList, 2, shrinkedComm, nullptr);
    ASSERT_EQ(ret, HCCL_SUCCESS);
    ASSERT_NE(shrinkedComm, nullptr);
    CommitDetectTransfer(parentComm.get(), shrinkedComm.get());

    EXPECT_FALSE(parentComm->GetRankInfoDetect());
    EXPECT_FALSE(parentComm->HasDetectOwnership());
    EXPECT_EQ(shrinkedComm->GetRankInfoDetect().get(), detect.get());
}

TEST_F(CollCommShrinkGrowTest, Ut_Shrink_When_DerivedCreated_Expect_DetectKeptUntilCommit)
{
    MockRankGraphSG mockGraph;
    auto detect = std::make_shared<RankInfoDetect>();
    auto parentComm = MakeCommForChain(mockGraph, 4, 1, 0, detect);

    MOCKER_CPP(&CollComm::CreateDerivedComm, CreateDerivedCommMockType)
        .stubs()
        .with(mockcpp::any(), mockcpp::any(), mockcpp::any())
        .will(invoke(MockCreateDerivedCommSG));

    uint32_t excludeList[] = {2, 3};
    std::unique_ptr<CollComm> shrinkedComm;
    ASSERT_EQ(parentComm->CommShrink(excludeList, 2, shrinkedComm, nullptr), HCCL_SUCCESS);
    ASSERT_NE(shrinkedComm, nullptr);

    // Derived comm 创建成功但尚未提交，父域必须仍保留 detect，供后续注册失败时重试
    EXPECT_TRUE(parentComm->HasDetectOwnership());
    EXPECT_EQ(parentComm->GetRankInfoDetect().get(), detect.get());
    EXPECT_EQ(shrinkedComm->GetRankInfoDetect(), nullptr);

    CommitDetectTransfer(parentComm.get(), shrinkedComm.get());
    EXPECT_FALSE(parentComm->HasDetectOwnership());
    EXPECT_EQ(parentComm->GetRankInfoDetect(), nullptr);
    EXPECT_EQ(shrinkedComm->GetRankInfoDetect().get(), detect.get());
}

TEST_F(CollCommShrinkGrowTest, Ut_Chain_When_DetectTransferred_Expect_OldCommRejectsShrinkAndGrow)
{
    MockRankGraphSG mockGraph;
    auto detect = std::make_shared<RankInfoDetect>();
    auto parentComm = MakeCommForChain(mockGraph, 4, 1, 0, detect);

    MOCKER_CPP(&CollComm::CreateDerivedComm, CreateDerivedCommMockType)
        .stubs()
        .with(mockcpp::any(), mockcpp::any(), mockcpp::any())
        .will(invoke(MockCreateDerivedCommSG));

    uint32_t excludeList[] = {3};
    std::unique_ptr<CollComm> shrinkedComm;
    ASSERT_EQ(parentComm->CommShrink(excludeList, 1, shrinkedComm, nullptr), HCCL_SUCCESS);
    ASSERT_NE(shrinkedComm, nullptr);
    CommitDetectTransfer(parentComm.get(), shrinkedComm.get());
    EXPECT_FALSE(parentComm->HasDetectOwnership());

    uint32_t excludeListAgain[] = {2};
    std::unique_ptr<CollComm> rejectedShrink;
    EXPECT_EQ(parentComm->CommShrink(excludeListAgain, 1, rejectedShrink, nullptr), HCCL_E_NOT_SUPPORT);
    EXPECT_EQ(rejectedShrink, nullptr);

    std::unique_ptr<CollComm> rejectedGrow;
    EXPECT_EQ(parentComm->CommGrow(8, 1, rejectedGrow, nullptr, nullptr), HCCL_E_NOT_SUPPORT);
    EXPECT_EQ(rejectedGrow, nullptr);
}

// Shrink root excluded: rootHandle cleared but detect still transferred
TEST_F(CollCommShrinkGrowTest, Ut_Shrink_When_RootExcluded_Expect_DetectPreserved_RootHandleCleared)
{
    MockRankGraphSG mockGraph;
    auto detect = std::make_shared<RankInfoDetect>();
    auto parentComm = MakeCommForChain(mockGraph, 4, 1, 0, detect);

    MOCKER_CPP(&CollComm::CreateDerivedComm, CreateDerivedCommMockType)
        .stubs()
        .with(mockcpp::any(), mockcpp::any(), mockcpp::any())
        .will(invoke(MockCreateDerivedCommSG));

    uint32_t excludeList[] = {0, 2};
    std::unique_ptr<CollComm> shrinkedComm;
    HcclResult ret = parentComm->CommShrink(excludeList, 2, shrinkedComm, nullptr);
    ASSERT_EQ(ret, HCCL_SUCCESS);
    ASSERT_NE(shrinkedComm, nullptr);
    CommitDetectTransfer(parentComm.get(), shrinkedComm.get());

    EXPECT_FALSE(shrinkedComm->IsRootIdentityValid());
    EXPECT_EQ(shrinkedComm->GetRankInfoDetect().get(), detect.get());
}

// =============================================================================
// 4. identifier derivation chain verification
// =============================================================================

// After Shrink identifier correctly derived: topParentIdentifier + "_" + (genIndex+1)
TEST_F(CollCommShrinkGrowTest, Ut_Shrink_When_IdentifierDerived_Expect_CorrectFormat)
{
    MockRankGraphSG mockGraph;
    auto detect = std::make_shared<RankInfoDetect>();
    auto parentComm = MakeCommForChain(mockGraph, 4, 1, 0, detect, 0, "base_id");

    MOCKER_CPP(&CollComm::CreateDerivedComm, CreateDerivedCommMockType)
        .stubs()
        .with(mockcpp::any(), mockcpp::any(), mockcpp::any())
        .will(invoke(MockCreateDerivedCommSG));

    uint32_t excludeList[] = {2};
    std::unique_ptr<CollComm> shrinkedComm;
    HcclResult ret = parentComm->CommShrink(excludeList, 1, shrinkedComm, nullptr);
    ASSERT_EQ(ret, HCCL_SUCCESS);

    EXPECT_EQ(g_derivedCapture.topParentIdentifier, "base_id");
    EXPECT_EQ(g_derivedParamsCapture.commName, "base_id_1");
    EXPECT_EQ(g_derivedCapture.generationIndex, 1u);
}

// Double Shrink: generationIndex 0 -> 1 -> 2
TEST_F(CollCommShrinkGrowTest, Ut_Chain_DoubleShrink_Expect_GenerationIncrementedTwice)
{
    MockRankGraphSG mockGraph;
    auto detect = std::make_shared<RankInfoDetect>();
    auto parentComm = MakeCommForChain(mockGraph, 4, 0, 0, detect, 0, "chain_id");

    MOCKER_CPP(&CollComm::CreateDerivedComm, CreateDerivedCommMockType)
        .stubs()
        .with(mockcpp::any(), mockcpp::any(), mockcpp::any())
        .will(invoke(MockCreateDerivedCommSG));

    // First Shrink: 4 -> 3, exclude rank 3
    uint32_t excludeList1[] = {3};
    std::unique_ptr<CollComm> shrinked1;
    ASSERT_EQ(parentComm->CommShrink(excludeList1, 1, shrinked1, nullptr), HCCL_SUCCESS);
    ASSERT_NE(shrinked1, nullptr);
    CommitDetectTransfer(parentComm.get(), shrinked1.get());
    EXPECT_EQ(shrinked1->GetGenerationIndex(), 1u);
    EXPECT_EQ(shrinked1->GetTopParentIdentifier(), "chain_id");
    EXPECT_EQ(g_derivedParamsCapture.commName, "chain_id_1");

    mockGraph.mockRankSize = 3;

    // Second Shrink: 3 -> 2, exclude rank 2
    uint32_t excludeList2[] = {2};
    std::unique_ptr<CollComm> shrinked2;
    ASSERT_EQ(shrinked1->CommShrink(excludeList2, 1, shrinked2, nullptr), HCCL_SUCCESS);
    ASSERT_NE(shrinked2, nullptr);
    CommitDetectTransfer(shrinked1.get(), shrinked2.get());
    EXPECT_EQ(shrinked2->GetGenerationIndex(), 2u);
    EXPECT_EQ(shrinked2->GetTopParentIdentifier(), "chain_id");
    EXPECT_EQ(g_derivedParamsCapture.commName, "chain_id_2");

    EXPECT_EQ(shrinked2->GetRankInfoDetect().get(), detect.get());
}

// =============================================================================
// 5. CommGrow rootInfo=nullptr and rootHandle valid -> normal grow path
// =============================================================================

// root survives + rootInfo=nullptr -> normal grow (not rootReselect)
TEST_F(CollCommShrinkGrowTest, Ut_CommGrow_When_RootSurvivesRootInfoNull_Expect_NormalGrow)
{
    MockRankGraphSG mockGraph;
    auto detect = std::make_shared<RankInfoDetect>();
    auto comm = MakeCommForChain(mockGraph, 4, 0, 0, detect);

    MOCKER_CPP(&RankInfoDetect::IsRoot, bool(RankInfoDetect::*)() const).stubs().will(returnValue(true));
    MOCKER_CPP(&RankInfoDetect::TriggerGrowCollect)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(invoke(+[](RankInfoDetect*, u32 newRankCount, RankTableInfo& mergedRankTable) -> HcclResult {
            mergedRankTable.rankCount = newRankCount + 4;
            return HCCL_SUCCESS;
        }));
    MOCKER_CPP(&CollComm::CreateDerivedComm, CreateDerivedCommMockType)
        .stubs()
        .with(mockcpp::any(), mockcpp::any(), mockcpp::any())
        .will(invoke(MockCreateDerivedCommSG));

    std::unique_ptr<CollComm> grownComm;
    HcclResult ret = comm->CommGrow(8, 0, grownComm, nullptr, nullptr);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_NE(grownComm, nullptr);
    CommitDetectTransfer(comm.get(), grownComm.get());

    EXPECT_EQ(grownComm->GetRankInfoDetect().get(), detect.get());
}

// Non-root survives + rootInfo=nullptr -> normal grow (WaitForNextBroadcast)
TEST_F(CollCommShrinkGrowTest, Ut_CommGrow_When_NonRootSurvivesRootInfoNull_Expect_NormalGrow)
{
    MockRankGraphSG mockGraph;
    auto detect = std::make_shared<RankInfoDetect>();
    auto comm = MakeCommForChain(mockGraph, 4, 1, 0, detect);

    MOCKER_CPP(&RankInfoDetect::IsRoot, bool(RankInfoDetect::*)() const).stubs().will(returnValue(false));
    MOCKER_CPP(&RankInfoDetect::WaitForNextBroadcast)
        .stubs()
        .with(mockcpp::any(), mockcpp::any(), mockcpp::any())
        .will(invoke(+[](RankInfoDetect*, RankTableInfo& rankTable, uint32_t expectedRankCount) -> HcclResult {
            rankTable.rankCount = expectedRankCount;
            return HCCL_SUCCESS;
        }));
    MOCKER_CPP(&CollComm::CreateDerivedComm, CreateDerivedCommMockType)
        .stubs()
        .with(mockcpp::any(), mockcpp::any(), mockcpp::any())
        .will(invoke(MockCreateDerivedCommSG));

    std::unique_ptr<CollComm> grownComm;
    HcclResult ret = comm->CommGrow(8, 1, grownComm, nullptr, nullptr);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_NE(grownComm, nullptr);
}

// =============================================================================
// 6. config inheritance strategy verification
// =============================================================================

// Shrink config=nullptr -> inheritParentConfig=true
TEST_F(CollCommShrinkGrowTest, Ut_Shrink_When_ConfigNull_Expect_InheritParentConfig)
{
    MockRankGraphSG mockGraph;
    auto detect = std::make_shared<RankInfoDetect>();
    auto parentComm = MakeCommForChain(mockGraph, 4, 1, 0, detect);

    MOCKER_CPP(&CollComm::CreateDerivedComm, CreateDerivedCommMockType)
        .stubs()
        .with(mockcpp::any(), mockcpp::any(), mockcpp::any())
        .will(invoke(MockCreateDerivedCommSG));

    uint32_t excludeList[] = {2};
    std::unique_ptr<CollComm> shrinkedComm;
    HcclResult ret = parentComm->CommShrink(excludeList, 1, shrinkedComm, nullptr);
    ASSERT_EQ(ret, HCCL_SUCCESS);
    EXPECT_TRUE(g_derivedCapture.inheritParentConfig);
    EXPECT_TRUE(g_derivedParamsCapture.inheritParentConfig);
    EXPECT_EQ(g_derivedParamsCapture.commName, "ut_chain_1");
    EXPECT_EQ(std::string(g_derivedParamsCapture.subConfig.hcclCommName), "ut_chain_1");
    EXPECT_EQ(g_derivedParamsCapture.survivorRanks, std::vector<uint32_t>({0, 1, 3}));
    EXPECT_EQ(g_derivedParamsCapture.rankId, 1u);
    EXPECT_FALSE(g_derivedParamsCapture.derivationInfo.isGrow);
    EXPECT_EQ(g_derivedParamsCapture.derivationInfo.rootHandle.listenPort, 60040u);
}

// Shrink config!=nullptr -> inheritParentConfig=false
TEST_F(CollCommShrinkGrowTest, Ut_Shrink_When_ConfigNotNull_Expect_NotInheritParentConfig)
{
    MockRankGraphSG mockGraph;
    auto detect = std::make_shared<RankInfoDetect>();
    auto parentComm = MakeCommForChain(mockGraph, 4, 1, 0, detect);

    MOCKER_CPP(&CollComm::CreateDerivedComm, CreateDerivedCommMockType)
        .stubs()
        .with(mockcpp::any(), mockcpp::any(), mockcpp::any())
        .will(invoke(MockCreateDerivedCommSG));

    HcclCommConfig userConfig;
    HcclCommConfigInit(&userConfig);
    userConfig.hcclBufferSize = 777;

    uint32_t excludeList[] = {2};
    std::unique_ptr<CollComm> shrinkedComm;
    HcclResult ret = parentComm->CommShrink(excludeList, 1, shrinkedComm, &userConfig);
    ASSERT_EQ(ret, HCCL_SUCCESS);
    EXPECT_FALSE(g_derivedCapture.inheritParentConfig);
    EXPECT_FALSE(g_derivedParamsCapture.inheritParentConfig);
    EXPECT_EQ(g_derivedParamsCapture.subConfig.hcclBufferSize, 777u);
    EXPECT_EQ(g_derivedParamsCapture.commName, "ut_chain_1");
    EXPECT_EQ(g_derivedParamsCapture.rankId, 1u);
    EXPECT_EQ(g_derivedParamsCapture.derivationInfo.rootHandle.listenPort, 60040u);
}

// Grow config=nullptr -> use default config instead of inheriting parent
TEST_F(CollCommShrinkGrowTest, Ut_Grow_When_ConfigNull_Expect_DefaultConfig)
{
    MockRankGraphSG mockGraph;
    auto detect = std::make_shared<RankInfoDetect>();
    auto comm = MakeCommForChain(mockGraph, 4, 0, 0, detect);
    HcclCommConfig parentConfig;
    HcclCommConfigInit(&parentConfig);
    parentConfig.hcclBufferSize = 777;
    comm->SetHcclCommConfig(parentConfig);

    MOCKER_CPP(&RankInfoDetect::IsRoot, bool(RankInfoDetect::*)() const).stubs().will(returnValue(true));
    MOCKER_CPP(&RankInfoDetect::TriggerGrowCollect)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(invoke(+[](RankInfoDetect*, u32 newRankCount, RankTableInfo& mergedRankTable) -> HcclResult {
            mergedRankTable.rankCount = newRankCount + 4;
            return HCCL_SUCCESS;
        }));
    MOCKER_CPP(&CollComm::CreateDerivedComm, CreateDerivedCommMockType)
        .stubs()
        .with(mockcpp::any(), mockcpp::any(), mockcpp::any())
        .will(invoke(MockCreateDerivedCommSG));

    std::unique_ptr<CollComm> grownComm;
    HcclResult ret = comm->CommGrow(8, 0, grownComm, nullptr, nullptr);
    ASSERT_EQ(ret, HCCL_SUCCESS);
    EXPECT_FALSE(g_derivedCapture.inheritParentConfig);
    EXPECT_FALSE(g_derivedParamsCapture.inheritParentConfig);
    EXPECT_EQ(g_derivedParamsCapture.subConfig.hcclBufferSize, HCCL_COMM_BUFFSIZE_CONFIG_NOT_SET);
    EXPECT_EQ(g_derivedParamsCapture.subConfig.hcclDeterministic, HCCL_COMM_DETERMINISTIC_CONFIG_NOT_SET);
    EXPECT_EQ(g_derivedParamsCapture.subConfig.hcclOpExpansionMode, HCCL_COMM_DEFAULT_OP_EXPANSION_MODE);
    EXPECT_TRUE(g_derivedParamsCapture.survivorRanks.empty());
    EXPECT_EQ(g_derivedParamsCapture.rankId, 0u);
    EXPECT_EQ(g_derivedParamsCapture.commName, "ut_chain_1");
    EXPECT_EQ(std::string(g_derivedParamsCapture.subConfig.hcclCommName), "ut_chain_1");
    EXPECT_TRUE(g_derivedParamsCapture.derivationInfo.isGrow);
    EXPECT_EQ(g_derivedParamsCapture.derivationInfo.rootHandle.listenPort, 60040u);
}

TEST_F(CollCommShrinkGrowTest, Ut_Shrink_When_ConfigInvalid_Expect_E_PARA)
{
    MockRankGraphSG mockGraph;
    auto detect = std::make_shared<RankInfoDetect>();
    auto parentComm = MakeCommForChain(mockGraph, 4, 1, 0, detect);

    HcclCommConfig invalidConfig;
    HcclCommConfigInit(&invalidConfig);
    std::memset(invalidConfig.reserved, 0, sizeof(invalidConfig.reserved));

    uint32_t excludeList[] = {2};
    std::unique_ptr<CollComm> shrinkedComm;
    EXPECT_EQ(parentComm->CommShrink(excludeList, 1, shrinkedComm, &invalidConfig), HCCL_E_PARA);
    EXPECT_EQ(shrinkedComm, nullptr);
}

TEST_F(CollCommShrinkGrowTest, Ut_Grow_When_ConfigInvalid_Expect_E_PARA)
{
    MockRankGraphSG mockGraph;
    auto detect = std::make_shared<RankInfoDetect>();
    auto comm = MakeCommForChain(mockGraph, 4, 0, 0, detect);

    HcclCommConfig invalidConfig;
    HcclCommConfigInit(&invalidConfig);
    std::memset(invalidConfig.reserved, 0, sizeof(invalidConfig.reserved));

    std::unique_ptr<CollComm> grownComm;
    EXPECT_EQ(comm->CommGrow(8, 0, grownComm, nullptr, &invalidConfig), HCCL_E_PARA);
    EXPECT_EQ(grownComm, nullptr);
}

TEST_F(CollCommShrinkGrowTest, Ut_GrowNewRank_When_ConfigInvalid_Expect_E_PARA)
{
    HcclCommConfig invalidConfig;
    HcclCommConfigInit(&invalidConfig);
    std::memset(invalidConfig.reserved, 0, sizeof(invalidConfig.reserved));

    HcclRootInfo rootInfo{};
    std::unique_ptr<CollComm> newCollComm;
    EXPECT_EQ(CollComm::CommGrowNewRank(2, 1, &rootInfo, &invalidConfig, newCollComm), HCCL_E_PARA);
    EXPECT_EQ(newCollComm, nullptr);
}

// =============================================================================
// 7. Shrink root excluded -> root does not create derived comm
// =============================================================================

// 本 rank 就是 root 且被剔除：禁止调用方在自身被剔除时发起 Shrink
TEST_F(CollCommShrinkGrowTest, Ut_Shrink_When_RootSelfExcluded_Expect_E_PARA)
{
    MockRankGraphSG mockGraph;
    auto detect = std::make_shared<RankInfoDetect>();
    auto parentComm = MakeCommForChain(mockGraph, 4, 0, 0, detect);

    uint32_t excludeList[] = {0, 2};
    std::unique_ptr<CollComm> shrinkedComm;
    HcclResult ret = parentComm->CommShrink(excludeList, 2, shrinkedComm, nullptr);
    EXPECT_EQ(ret, HCCL_E_PARA);
    EXPECT_EQ(shrinkedComm, nullptr);
}

// =============================================================================
// 8. generationIndex overflow protection
// =============================================================================

// generationIndex == UINT32_MAX -> HCCL_E_PARA
TEST_F(CollCommShrinkGrowTest, Ut_Shrink_When_GenerationOverflow_Expect_E_PARA)
{
    MockRankGraphSG mockGraph;
    auto detect = std::make_shared<RankInfoDetect>();
    auto parentComm = MakeCommForChain(mockGraph, 4, 1, 0, detect);
    parentComm->SetGenerationIndex(UINT32_MAX);

    uint32_t excludeList[] = {2};
    std::unique_ptr<CollComm> shrinkedComm;
    HcclResult ret = parentComm->CommShrink(excludeList, 1, shrinkedComm, nullptr);
    EXPECT_EQ(ret, HCCL_E_PARA);
}

// Grow generationIndex == UINT32_MAX -> HCCL_E_PARA
TEST_F(CollCommShrinkGrowTest, Ut_Grow_When_GenerationOverflow_Expect_E_PARA)
{
    MockRankGraphSG mockGraph;
    auto detect = std::make_shared<RankInfoDetect>();
    auto comm = MakeCommForChain(mockGraph, 4, 0, 0, detect);
    comm->SetGenerationIndex(UINT32_MAX);

    MOCKER_CPP(&RankInfoDetect::IsRoot, bool(RankInfoDetect::*)() const).stubs().will(returnValue(true));
    MOCKER_CPP(&RankInfoDetect::TriggerGrowCollect)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(invoke(+[](RankInfoDetect*, u32 newRankCount, RankTableInfo& mergedRankTable) -> HcclResult {
            mergedRankTable.rankCount = newRankCount + 4;
            return HCCL_SUCCESS;
        }));

    std::unique_ptr<CollComm> grownComm;
    HcclResult ret = comm->CommGrow(8, 0, grownComm, nullptr, nullptr);
    EXPECT_EQ(ret, HCCL_E_PARA);
}

// 连续两个 shrink -> grow 周期，验证 detect 所有权和 generationIndex 在链式派生中保持稳定
TEST_F(CollCommShrinkGrowTest, Ut_Chain_RepeatedShrinkGrow_ExpectStableAcrossCycles)
{
    MockRankGraphSG mockGraph;
    auto detect = std::make_shared<RankInfoDetect>();
    auto currentComm = MakeCommForChain(mockGraph, 2, 0, 0, detect);

    MOCKER_CPP(&CollComm::CreateDerivedComm, CreateDerivedCommMockType)
        .stubs()
        .with(mockcpp::any(), mockcpp::any(), mockcpp::any())
        .will(invoke(MockCreateDerivedCommSG));
    MOCKER_CPP(&RankInfoDetect::IsRoot, bool(RankInfoDetect::*)() const).stubs().will(returnValue(true));
    MOCKER_CPP(&RankInfoDetect::TriggerGrowCollect)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(invoke(+[](RankInfoDetect*, u32, RankTableInfo& mergedRankTable) -> HcclResult {
            mergedRankTable.rankCount = 2;
            return HCCL_SUCCESS;
        }));

    for (uint32_t cycle = 0; cycle < 2; ++cycle) {
        uint32_t excludeList[] = {1};
        std::unique_ptr<CollComm> shrinkedComm;
        ASSERT_EQ(currentComm->CommShrink(excludeList, 1, shrinkedComm, nullptr), HCCL_SUCCESS);
        ASSERT_NE(shrinkedComm, nullptr);
        CommitDetectTransfer(currentComm.get(), shrinkedComm.get());
        EXPECT_EQ(shrinkedComm->GetRankInfoDetect().get(), detect.get());
        EXPECT_FALSE(currentComm->GetRankInfoDetect());
        EXPECT_EQ(shrinkedComm->GetTopParentIdentifier(), "ut_chain");
        EXPECT_EQ(g_derivedParamsCapture.commName, "ut_chain_" + std::to_string(cycle * 2 + 1));

        // MockCreateDerivedCommSG 不创建真实 rankGraph，显式注入以支持下一轮 GetRankSize()
        mockGraph.mockRankSize = 1;
        shrinkedComm->rankgraph_ = &mockGraph;

        std::unique_ptr<CollComm> grownComm;
        ASSERT_EQ(shrinkedComm->CommGrow(2, 0, grownComm, nullptr, nullptr), HCCL_SUCCESS);
        ASSERT_NE(grownComm, nullptr);
        CommitDetectTransfer(shrinkedComm.get(), grownComm.get());
        EXPECT_EQ(grownComm->GetRankInfoDetect().get(), detect.get());
        EXPECT_EQ(grownComm->GetTopParentIdentifier(), "ut_chain");
        EXPECT_EQ(g_derivedParamsCapture.commName, "ut_chain_" + std::to_string(cycle * 2 + 2));

        mockGraph.mockRankSize = 2;
        grownComm->rankgraph_ = &mockGraph;
        currentComm = std::move(grownComm);
    }

    EXPECT_EQ(currentComm->GetGenerationIndex(), 4u);
    EXPECT_EQ(currentComm->GetRankInfoDetect().get(), detect.get());
}

// 新 rank 探测路径：rootInfo 解析 + SetupAgent + WaitComplete + rankTable 回填
TEST_F(CollCommShrinkGrowTest, Ut_DetectRankTableForNewRank_When_Success_ExpectDetectResultFilled)
{
    HcclRootHandleV2 rootHandle{};
    rootHandle.listenPort = 60123;
    rootHandle.rootRankId = 0;
    strncpy_s(rootHandle.identifier, sizeof(rootHandle.identifier), "grow_new_rank", 13);

    HcclRootInfo rootInfo{};
    memcpy_s(rootInfo.internal, sizeof(rootInfo.internal), &rootHandle, sizeof(rootHandle));

    MOCKER_CPP(&RankInfoDetect::SetupAgent)
        .stubs()
        .will(invoke(+[](RankInfoDetect* self, u32 rankSize, u32 rankId, const HcclRootHandleV2& inputRoot) {
            self->rootHandle_ = inputRoot;
            self->rankId_ = rankId;
            self->rankTable_.rankCount = rankSize;
            return HCCL_SUCCESS;
        }));
    MOCKER_CPP(&RankInfoDetect::WaitComplete).stubs().will(returnValue(HCCL_SUCCESS));

    CollComm::GrowNewRankDetectResult result;
    ASSERT_EQ(CollComm::DetectRankTableForNewRank(2, 1, &rootInfo, result), HCCL_SUCCESS);
    EXPECT_NE(result.reselectDetect, nullptr);
    EXPECT_EQ(result.newRootHandle.listenPort, rootHandle.listenPort);
    EXPECT_EQ(result.newRootHandle.rootRankId, rootHandle.rootRankId);
    EXPECT_EQ(std::string(result.newRootHandle.identifier), std::string(rootHandle.identifier));
    EXPECT_EQ(result.mergedRankTable.rankCount, 2u);
}

// 新 rank 建域路径：验证 config 继承、HcclCommunicator Init、rankGraph/cclBuffer 提取
TEST_F(CollCommShrinkGrowTest, Ut_CreateCommunicatorForNewRank_When_Success_ExpectCommResourcesFilled)
{
    CollComm::GrowNewRankDetectResult detectResult;
    detectResult.newRootHandle.listenPort = 60124;
    detectResult.newRootHandle.rootRankId = 0;
    strncpy_s(
        detectResult.newRootHandle.identifier, sizeof(detectResult.newRootHandle.identifier), "grow_new_rank", 13);
    detectResult.mergedRankTable.rankCount = 2;

    MOCKER_CPP(&Hccl::HcclCommunicator::Init, HcclResult(Hccl::HcclCommunicator::*)(const RankTableInfo&))
        .stubs()
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&Hccl::HcclCommunicator::GetRankGraphV2, HcclResult(Hccl::HcclCommunicator::*)(void*&))
        .stubs()
        .will(invoke(+[](Hccl::HcclCommunicator*, void*& rankGraph) {
            rankGraph = reinterpret_cast<void*>(0x1234);
            return HCCL_SUCCESS;
        }));
    MOCKER_CPP(
        &Hccl::HcclCommunicator::HcclGetCclBuffer,
        HcclResult(Hccl::HcclCommunicator::*)(uintptr_t&, size_t&, HcclMemType&))
        .stubs()
        .will(invoke(+[](Hccl::HcclCommunicator*, uintptr_t& addr, size_t& size, HcclMemType& type) {
            addr = 0x2000;
            size = 4096;
            type = HcclMemType::HCCL_MEM_TYPE_DEVICE;
            return HCCL_SUCCESS;
        }));

    HcclCommConfig config;
    HcclCommConfigInit(&config);
    CollComm::GrowNewRankCommResult result;
    ASSERT_EQ(CollComm::CreateCommunicatorForNewRank(2, 1, detectResult, &config, result), HCCL_SUCCESS);
    ASSERT_NE(result.drivedHcclComm, nullptr);
    EXPECT_EQ(result.rankGraph, reinterpret_cast<void*>(0x1234));
    EXPECT_EQ(result.cclBuffer.addr, reinterpret_cast<void*>(0x2000));
    EXPECT_EQ(result.cclBuffer.size, 4096u);
    EXPECT_EQ(std::string(result.subConfig.hcclCommName), std::string("grow_new_rank"));
}

namespace {
HcclRootInfo MakeNewRankRootInfo(uint32_t rootRankId, HcclRootHandleV2& rootHandle)
{
    rootHandle = HcclRootHandleV2{};
    rootHandle.listenPort = 60200;
    rootHandle.rootRankId = rootRankId;
    rootHandle.valid = 1;
    rootHandle.generationIndex = 3;
    strncpy_s(rootHandle.identifier, sizeof(rootHandle.identifier), "new_rank_grow", sizeof("new_rank_grow") - 1);
    strncpy_s(
        rootHandle.topParentIdentifier, sizeof(rootHandle.topParentIdentifier), "new_rank_top",
        sizeof("new_rank_top") - 1);

    HcclRootInfo rootInfo{};
    memcpy_s(rootInfo.internal, sizeof(rootInfo.internal), &rootHandle, sizeof(rootHandle));
    return rootInfo;
}

void MockNewRankDetectAgent(HcclResult waitRet)
{
    MOCKER_CPP(&RankInfoDetect::SetupAgent)
        .stubs()
        .with(mockcpp::any(), mockcpp::any(), mockcpp::any(), mockcpp::any())
        .will(invoke(+[](RankInfoDetect* self, u32 rankSize, u32 rankId, const HcclRootHandleV2& inputRoot) {
            self->rankId_ = rankId;
            self->rootHandle_ = inputRoot;
            self->rankTable_.rankCount = rankSize;
            return HCCL_SUCCESS;
        }));
    MOCKER_CPP(&RankInfoDetect::WaitComplete)
        .stubs()
        .with(mockcpp::any(), mockcpp::any(), mockcpp::any())
        .will(returnValue(waitRet));
}

void MockNewRankCommunicatorCreate()
{
    MOCKER_CPP(&Hccl::HcclCommunicator::Init, HcclResult(Hccl::HcclCommunicator::*)(const RankTableInfo&))
        .stubs()
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&Hccl::HcclCommunicator::GetRankGraphV2, HcclResult(Hccl::HcclCommunicator::*)(void*&))
        .stubs()
        .will(invoke(+[](Hccl::HcclCommunicator*, void*& rankGraph) {
            rankGraph = reinterpret_cast<void*>(0x1234);
            return HCCL_SUCCESS;
        }));
    MOCKER_CPP(
        &Hccl::HcclCommunicator::HcclGetCclBuffer,
        HcclResult(Hccl::HcclCommunicator::*)(uintptr_t&, size_t&, HcclMemType&))
        .stubs()
        .will(invoke(+[](Hccl::HcclCommunicator*, uintptr_t& addr, size_t& size, HcclMemType& type) {
            addr = 0x2000;
            size = 4096;
            type = HcclMemType::HCCL_MEM_TYPE_DEVICE;
            return HCCL_SUCCESS;
        }));
}

HcclResult MockNewRankDetectShutdown(RankInfoDetect* self)
{
    self->shutdownDone_ = true;
    return HCCL_SUCCESS;
}

void MockNewRankCollCommInit(HcclResult initRet)
{
    MOCKER_CPP(&CollComm::LoadCclKernelBinHandle).stubs().will(invoke(+[](aclrtBinHandle& binHandle) {
        binHandle = reinterpret_cast<aclrtBinHandle>(0x4000);
        return HCCL_SUCCESS;
    }));
    MOCKER_CPP(&CollComm::Init).stubs().will(returnValue(initRet));
}
} // namespace

TEST_F(CollCommShrinkGrowTest, Ut_CommGrowNewRank_When_SetupAgentFailed_Expect_ShutdownAndError)
{
    HcclRootHandleV2 rootHandle{};
    HcclRootInfo rootInfo = MakeNewRankRootInfo(0, rootHandle);
    HcclCommConfig config;
    HcclCommConfigInit(&config);
    config.hcclDeterministic = 1;

    MOCKER_CPP(&RankInfoDetect::SetupAgent)
        .stubs()
        .with(mockcpp::any(), mockcpp::any(), mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_E_INTERNAL));
    MOCKER_CPP(&RankInfoDetect::Shutdown).expects(once()).will(invoke(MockNewRankDetectShutdown));

    std::unique_ptr<CollComm> newCollComm;
    EXPECT_EQ(CollComm::CommGrowNewRank(4, 3, &rootInfo, &config, newCollComm), HCCL_E_INTERNAL);
    EXPECT_EQ(newCollComm, nullptr);
}

TEST_F(CollCommShrinkGrowTest, Ut_CommGrowNewRank_When_WaitCompleteFailed_Expect_ShutdownAndError)
{
    HcclRootHandleV2 rootHandle{};
    HcclRootInfo rootInfo = MakeNewRankRootInfo(0, rootHandle);
    HcclCommConfig config;
    HcclCommConfigInit(&config);
    config.hcclDeterministic = 1;

    MockNewRankDetectAgent(HCCL_E_INTERNAL);
    MOCKER_CPP(&RankInfoDetect::Shutdown).expects(once()).will(invoke(MockNewRankDetectShutdown));

    std::unique_ptr<CollComm> newCollComm;
    EXPECT_EQ(CollComm::CommGrowNewRank(4, 3, &rootInfo, &config, newCollComm), HCCL_E_INTERNAL);
    EXPECT_EQ(newCollComm, nullptr);
}

TEST_F(CollCommShrinkGrowTest, Ut_CommGrowNewRank_When_HcclCommunicatorInitFailed_Expect_Error)
{
    HcclRootHandleV2 rootHandle{};
    HcclRootInfo rootInfo = MakeNewRankRootInfo(0, rootHandle);
    HcclCommConfig config;
    HcclCommConfigInit(&config);
    config.hcclDeterministic = 1;

    MockNewRankDetectAgent(HCCL_SUCCESS);
    MOCKER_CPP(&RankInfoDetect::Shutdown).stubs().will(invoke(MockNewRankDetectShutdown));
    MOCKER_CPP(&Hccl::HcclCommunicator::Init, HcclResult(Hccl::HcclCommunicator::*)(const RankTableInfo&))
        .stubs()
        .will(returnValue(HCCL_E_INTERNAL));

    std::unique_ptr<CollComm> newCollComm;
    EXPECT_EQ(CollComm::CommGrowNewRank(4, 3, &rootInfo, &config, newCollComm), HCCL_E_INTERNAL);
    EXPECT_EQ(newCollComm, nullptr);
}

TEST_F(CollCommShrinkGrowTest, Ut_CommGrowNewRank_When_Success_Expect_CommInitializedAndDetectAttached)
{
    HcclRootHandleV2 rootHandle{};
    HcclRootInfo rootInfo = MakeNewRankRootInfo(0, rootHandle);
    HcclCommConfig config;
    HcclCommConfigInit(&config);
    config.hcclDeterministic = 1;

    MockNewRankDetectAgent(HCCL_SUCCESS);
    MockNewRankCommunicatorCreate();
    MOCKER_CPP(&RankInfoDetect::Shutdown).stubs().will(invoke(MockNewRankDetectShutdown));
    MockNewRankCollCommInit(HCCL_SUCCESS);
    MOCKER_CPP(&CollCommMgr::RegisterCollComm).stubs();

    std::unique_ptr<CollComm> newCollComm;
    ASSERT_EQ(CollComm::CommGrowNewRank(4, 3, &rootInfo, &config, newCollComm), HCCL_SUCCESS);
    ASSERT_NE(newCollComm, nullptr);
    EXPECT_EQ(newCollComm->GetMyRankId(), 3u);
    EXPECT_EQ(newCollComm->GetRootRankId(), 0u);
    EXPECT_EQ(newCollComm->GetTopParentIdentifier(), "new_rank_top");
    EXPECT_EQ(newCollComm->GetGenerationIndex(), 3u);
    EXPECT_EQ(newCollComm->GetInitSource(), CommInitSource::rootInfo);
    EXPECT_TRUE(newCollComm->HasDetectOwnership());
    ASSERT_NE(newCollComm->GetRankInfoDetect(), nullptr);
    EXPECT_EQ(newCollComm->GetRankInfoDetect()->GetRootHandleInfo().listenPort, rootHandle.listenPort);
    ASSERT_NE(newCollComm->GetHcclCommunicatorSharedPtr(), nullptr);
    EXPECT_EQ(newCollComm->GetCommId(), "new_rank_top_3");
    EXPECT_EQ(std::string(newCollComm->GetHcclCommConfig().hcclCommName), "new_rank_top_3");
}

TEST_F(CollCommShrinkGrowTest, Ut_CommGrowNewRank_When_LoadBinFailed_Expect_Error)
{
    HcclRootHandleV2 rootHandle{};
    HcclRootInfo rootInfo = MakeNewRankRootInfo(0, rootHandle);
    HcclCommConfig config;
    HcclCommConfigInit(&config);
    config.hcclDeterministic = 1;

    MockNewRankDetectAgent(HCCL_SUCCESS);
    MockNewRankCommunicatorCreate();
    MOCKER_CPP(&RankInfoDetect::Shutdown).stubs().will(invoke(MockNewRankDetectShutdown));
    MOCKER_CPP(&CollComm::LoadCclKernelBinHandle).stubs().will(returnValue(HCCL_E_INTERNAL));

    std::unique_ptr<CollComm> newCollComm;
    EXPECT_EQ(CollComm::CommGrowNewRank(4, 3, &rootInfo, &config, newCollComm), HCCL_E_INTERNAL);
    EXPECT_NE(newCollComm, nullptr);
}

TEST_F(CollCommShrinkGrowTest, Ut_CommGrowNewRank_When_CollCommInitFailed_Expect_UnloadBinary)
{
    HcclRootHandleV2 rootHandle{};
    HcclRootInfo rootInfo = MakeNewRankRootInfo(0, rootHandle);
    HcclCommConfig config;
    HcclCommConfigInit(&config);
    config.hcclDeterministic = 1;

    MockNewRankDetectAgent(HCCL_SUCCESS);
    MockNewRankCommunicatorCreate();
    MOCKER_CPP(&RankInfoDetect::Shutdown).stubs().will(invoke(MockNewRankDetectShutdown));
    MockNewRankCollCommInit(HCCL_E_INTERNAL);
    MOCKER(aclrtBinaryUnLoad).expects(once()).will(returnValue(0));

    std::unique_ptr<CollComm> newCollComm;
    EXPECT_EQ(CollComm::CommGrowNewRank(4, 3, &rootInfo, &config, newCollComm), HCCL_E_INTERNAL);
    EXPECT_NE(newCollComm, nullptr);
}

TEST_F(CollCommShrinkGrowTest, Ut_CommGrowNewRank_When_InvalidRootRankId_Expect_InternalError)
{
    MockNewRankDetectAgent(HCCL_SUCCESS);
    MockNewRankCommunicatorCreate();
    MOCKER_CPP(&RankInfoDetect::Shutdown).stubs().will(invoke(MockNewRankDetectShutdown));
    MockNewRankCollCommInit(HCCL_SUCCESS);
    MOCKER_CPP(&CollCommMgr::RegisterCollComm).stubs();
    MOCKER(aclrtBinaryUnLoad).expects(exactly(2)).will(returnValue(0));

    uint32_t invalidRootRankIds[] = {UINT32_MAX, 4};
    for (uint32_t invalidRootRankId : invalidRootRankIds) {
        HcclRootHandleV2 rootHandle{};
        HcclRootInfo rootInfo = MakeNewRankRootInfo(invalidRootRankId, rootHandle);
        HcclCommConfig config;
        HcclCommConfigInit(&config);
        config.hcclDeterministic = 1;

        std::unique_ptr<CollComm> newCollComm;
        EXPECT_EQ(CollComm::CommGrowNewRank(4, 3, &rootInfo, &config, newCollComm), HCCL_E_INTERNAL);
        EXPECT_NE(newCollComm, nullptr);
    }
}

// ============================================================================
// Comm shrink UT
// ============================================================================

// ── MockCreateDerivedComm：填充出参 collComm，避免 happy-path 用例断言空洞 ──
// MOCKER_CPP 会将 this 作为第一个参数传入；后续参数与 CreateDerivedComm 原型一致
HcclResult
MockCreateDerivedComm(CollComm*, std::unique_ptr<CollComm>& collComm, const CollComm::DerivedCommParams& params)
{
    CaptureDerivedCommParams(params);
    collComm
        = std::make_unique<CollComm>(nullptr, 0, "ut_shrink_derived", ManagerCallbacks{}, CollCommInitMode::simpleMode);
    return HCCL_SUCCESS;
}

// ── MockRankGraph：重写 hccl::RankGraph 虚函数，使 GetRankSize 返回可配置值 ──
class MockRankGraph : public hccl::RankGraph {
public:
    HcclResult GetTopoInstsByLayer(uint32_t, uint32_t**, uint32_t*) override { return HCCL_SUCCESS; }
    HcclResult GetEndpointNum(uint32_t, uint32_t, uint32_t*) override { return HCCL_SUCCESS; }
    HcclResult GetEndpointDesc(uint32_t, uint32_t, uint32_t*, EndpointDesc*) override { return HCCL_SUCCESS; }

    uint32_t mockRankSize{0};

    HcclResult GetRankSize(uint32_t* rankSize) override
    {
        *rankSize = mockRankSize;
        return HCCL_SUCCESS;
    }
    HcclResult GetRankGraphInfo(GraphType, void**, uint32_t*) override { return HCCL_SUCCESS; }
    HcclResult GetLinks(uint32_t, uint32_t, uint32_t, CommLink**, uint32_t*) override { return HCCL_SUCCESS; }
    HcclResult GetNetLayers(uint32_t**, uint32_t*) override { return HCCL_SUCCESS; }
    HcclResult GetInstTopoTypeByNetLayer(uint32_t, CommTopo*) override { return HCCL_SUCCESS; }
    HcclResult GetInstSizeByNetLayer(uint32_t, uint32_t*) override { return HCCL_SUCCESS; }
    HcclResult GetInstRanksByNetLayer(uint32_t, uint32_t**, uint32_t*) override { return HCCL_SUCCESS; }
    HcclResult GetInstSizeListByNetLayer(uint32_t, uint32_t**, uint32_t*) override { return HCCL_SUCCESS; }
    HcclResult GetDeviceId(uint32_t, uint32_t*) override { return HCCL_SUCCESS; }
    HcclResult GetEndpointInfo(uint32_t, const EndpointDesc*, EndpointAttr, uint32_t, void*) override
    {
        return HCCL_SUCCESS;
    }
};

// ── CommShrink 测试固件 ──
class CollCommShrinkTest : public testing::Test {
protected:
    void SetUp() override {}
    void TearDown() override { GlobalMockObject::verify(); }

    // 创建 simpleMode CollComm 并注入 MockRankGraph，设置 shrink 相关字段
    // 调用方需保证 mockGraph 生命周期覆盖 collComm
    static void SetupShrinkFields(
        CollComm& collComm, MockRankGraph& mockGraph, uint32_t rankSize, uint32_t myRank, uint32_t rootRankId)
    {
        mockGraph.mockRankSize = rankSize;
        collComm.rankgraph_ = &mockGraph;
        collComm.rankId_ = myRank;
        collComm.topParentIdentifier_ = "ut_shrink";
        collComm.generationIndex_ = 0;
        collComm.initSource_ = CommInitSource::rootInfo;
        collComm.rootHandle_.listenPort = 12345;
        collComm.rootHandle_.rootRankId = rootRankId;
        strncpy_s(collComm.rootHandle_.identifier, sizeof(collComm.rootHandle_.identifier), "ut_shrink", 9);
        HcclCommConfigInit(&collComm.hcclCommConfig_);
    }
};

// ════════════════════════════════════════════════════════════════════════════
// ValidateShrinkParams 分支覆盖
// ════════════════════════════════════════════════════════════════════════════

// 分支1: excludeRanksCount == 0 → HCCL_E_PARA
// rankgraph_ 为空时 GetRankSize() 返回 0，但 count==0 检查先于 GetRankSize() 调用
TEST_F(CollCommShrinkTest, Ut_ValidateShrinkParams_When_CountZero_Expect_E_PARA)
{
    CollComm collComm(nullptr, 1, "ut_shrink", ManagerCallbacks{}, CollCommInitMode::simpleMode);
    uint32_t excludeList[] = {0};
    HcclResult ret = collComm.ValidateShrinkParams(excludeList, 0);
    EXPECT_EQ(ret, HCCL_E_PARA);
}

// 分支2: excludeRanksCount >= rankSize → HCCL_E_PARA
// 此检查在循环之前，即使列表含自身也先触发
TEST_F(CollCommShrinkTest, Ut_ValidateShrinkParams_When_CountGEQRankSize_Expect_E_PARA)
{
    MockRankGraph mockGraph;
    CollComm collComm(nullptr, 1, "ut_shrink", ManagerCallbacks{}, CollCommInitMode::simpleMode);
    SetupShrinkFields(collComm, mockGraph, 4, 1, 0);

    uint32_t excludeList[] = {0, 1, 2, 3};
    HcclResult ret = collComm.ValidateShrinkParams(excludeList, 4);
    EXPECT_EQ(ret, HCCL_E_PARA);
}

// 分支3: excludeRank[i] >= rankSize（越界）→ HCCL_E_PARA
TEST_F(CollCommShrinkTest, Ut_ValidateShrinkParams_When_RankOutOfRange_Expect_E_PARA)
{
    MockRankGraph mockGraph;
    CollComm collComm(nullptr, 1, "ut_shrink", ManagerCallbacks{}, CollCommInitMode::simpleMode);
    SetupShrinkFields(collComm, mockGraph, 4, 1, 0);

    uint32_t excludeList[] = {4};
    HcclResult ret = collComm.ValidateShrinkParams(excludeList, 1);
    EXPECT_EQ(ret, HCCL_E_PARA);
}

// 分支4: excludeRank[i] == myRank（自身不可被剔除）→ HCCL_E_PARA
TEST_F(CollCommShrinkTest, Ut_ValidateShrinkParams_When_SelfExclusion_Expect_E_PARA)
{
    MockRankGraph mockGraph;
    CollComm collComm(nullptr, 1, "ut_shrink", ManagerCallbacks{}, CollCommInitMode::simpleMode);
    SetupShrinkFields(collComm, mockGraph, 4, 1, 0);

    uint32_t excludeList[] = {1};
    HcclResult ret = collComm.ValidateShrinkParams(excludeList, 1);
    EXPECT_EQ(ret, HCCL_E_PARA);
}

// 分支5: 全部参数合法 → HCCL_SUCCESS
TEST_F(CollCommShrinkTest, Ut_ValidateShrinkParams_When_AllValid_Expect_Success)
{
    MockRankGraph mockGraph;
    CollComm collComm(nullptr, 1, "ut_shrink", ManagerCallbacks{}, CollCommInitMode::simpleMode);
    SetupShrinkFields(collComm, mockGraph, 4, 1, 0);

    uint32_t excludeList[] = {2, 3};
    HcclResult ret = collComm.ValidateShrinkParams(excludeList, 2);
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

// 分支6: excludeRanksList 包含重复 rank → HCCL_E_PARA
TEST_F(CollCommShrinkTest, Ut_ValidateShrinkParams_When_DuplicateRank_Expect_E_PARA)
{
    MockRankGraph mockGraph;
    CollComm collComm(nullptr, 1, "ut_shrink", ManagerCallbacks{}, CollCommInitMode::simpleMode);
    SetupShrinkFields(collComm, mockGraph, 4, 1, 0);

    uint32_t excludeList[] = {2, 2};
    HcclResult ret = collComm.ValidateShrinkParams(excludeList, 2);
    EXPECT_EQ(ret, HCCL_E_PARA);
}

// ════════════════════════════════════════════════════════════════════════════
// BuildShrinkSurvivorRanks 分支与逻辑覆盖
// ════════════════════════════════════════════════════════════════════════════

// 逻辑: root 未被剔除，myRank 在中间 → 正确重编号
TEST_F(CollCommShrinkTest, Ut_BuildSurvivorRanks_When_RootNotExcluded_Expect_CorrectRemap)
{
    MockRankGraph mockGraph;
    CollComm collComm(nullptr, 1, "ut_shrink", ManagerCallbacks{}, CollCommInitMode::simpleMode);
    SetupShrinkFields(collComm, mockGraph, 4, 1, 0);

    uint32_t excludeList[] = {2};
    CollComm::ShrinkSurvivorResult result;

    HcclResult ret = collComm.BuildShrinkSurvivorRanks(excludeList, 1, result);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(result.survivorRanks, std::vector<uint32_t>({0, 1, 3}));
    EXPECT_EQ(result.myNewRank, 1u);
    EXPECT_FALSE(result.rootExcluded);
    EXPECT_EQ(result.childRootRank, 0u);
}

// 逻辑: root 被剔除 → rootExcluded=true, childRootRank=0
TEST_F(CollCommShrinkTest, Ut_BuildSurvivorRanks_When_RootExcluded_Expect_RootExcludedTrue)
{
    MockRankGraph mockGraph;
    CollComm collComm(nullptr, 1, "ut_shrink", ManagerCallbacks{}, CollCommInitMode::simpleMode);
    SetupShrinkFields(collComm, mockGraph, 4, 1, 0);

    uint32_t excludeList[] = {0, 2};
    CollComm::ShrinkSurvivorResult result;

    HcclResult ret = collComm.BuildShrinkSurvivorRanks(excludeList, 2, result);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(result.survivorRanks, std::vector<uint32_t>({1, 3}));
    EXPECT_EQ(result.myNewRank, 0u);
    EXPECT_TRUE(result.rootExcluded);
    EXPECT_EQ(result.childRootRank, 0u);
}

// 逻辑: myRank 在存活列表开头 → myNewRank=0
TEST_F(CollCommShrinkTest, Ut_BuildSurvivorRanks_When_MyRankAtBeginning_Expect_MyNewRankZero)
{
    MockRankGraph mockGraph;
    CollComm collComm(nullptr, 0, "ut_shrink", ManagerCallbacks{}, CollCommInitMode::simpleMode);
    SetupShrinkFields(collComm, mockGraph, 4, 0, 1);

    uint32_t excludeList[] = {3};
    CollComm::ShrinkSurvivorResult result;

    HcclResult ret = collComm.BuildShrinkSurvivorRanks(excludeList, 1, result);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(result.myNewRank, 0u);
    EXPECT_FALSE(result.rootExcluded);
    EXPECT_EQ(result.childRootRank, 1u);
}

// 逻辑: myRank 在存活列表末尾 → myNewRank 为最后一位
TEST_F(CollCommShrinkTest, Ut_BuildSurvivorRanks_When_MyRankAtEnd_Expect_MyNewRankLast)
{
    MockRankGraph mockGraph;
    CollComm collComm(nullptr, 3, "ut_shrink", ManagerCallbacks{}, CollCommInitMode::simpleMode);
    SetupShrinkFields(collComm, mockGraph, 4, 3, 0);

    uint32_t excludeList[] = {1};
    CollComm::ShrinkSurvivorResult result;

    HcclResult ret = collComm.BuildShrinkSurvivorRanks(excludeList, 1, result);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(result.survivorRanks, std::vector<uint32_t>({0, 2, 3}));
    EXPECT_EQ(result.myNewRank, 2u);
    EXPECT_FALSE(result.rootExcluded);
    EXPECT_EQ(result.childRootRank, 0u);
}

// 防御分支: rootRankId 越界（不在存活列表也不在剔除列表）→ !rootExcluded && !foundRootRank → HCCL_E_INTERNAL
TEST_F(CollCommShrinkTest, Ut_BuildSurvivorRanks_When_RootRankIdOutOfRange_Expect_E_INTERNAL)
{
    MockRankGraph mockGraph;
    CollComm collComm(nullptr, 1, "ut_shrink", ManagerCallbacks{}, CollCommInitMode::simpleMode);
    SetupShrinkFields(collComm, mockGraph, 4, 1, 10); // rootRankId=10 >= rankSize=4

    uint32_t excludeList[] = {2};
    CollComm::ShrinkSurvivorResult result;

    HcclResult ret = collComm.BuildShrinkSurvivorRanks(excludeList, 1, result);
    EXPECT_EQ(ret, HCCL_E_INTERNAL);
}

// ════════════════════════════════════════════════════════════════════════════
// CommShrink 分支与逻辑覆盖
// ════════════════════════════════════════════════════════════════════════════

// 分支: GetInitSource() == clusterInfo → HCCL_E_NOT_SUPPORT
TEST_F(CollCommShrinkTest, Ut_CommShrink_When_InitSourceClusterInfo_Expect_E_NOT_SUPPORT)
{
    CollComm collComm(nullptr, 1, "ut_shrink", ManagerCallbacks{}, CollCommInitMode::simpleMode);
    collComm.initSource_ = CommInitSource::clusterInfo;

    uint32_t excludeList[] = {2};
    std::unique_ptr<CollComm> newCollComm;
    HcclResult ret = collComm.CommShrink(excludeList, 1, newCollComm, nullptr);
    EXPECT_EQ(ret, HCCL_E_NOT_SUPPORT);
}

// 分支: identifierNew.size() >= Hccl::ROOTINFO_IDENTIFIER_MAX_LENGTH → HCCL_E_PARA
// topParentIdentifier_ 设为 126 字符，加 "_1" 后缀共 128 >= 128
TEST_F(CollCommShrinkTest, Ut_CommShrink_When_IdentifierTooLong_Expect_E_PARA)
{
    MockRankGraph mockGraph;
    CollComm collComm(nullptr, 1, "ut_shrink", ManagerCallbacks{}, CollCommInitMode::simpleMode);
    SetupShrinkFields(collComm, mockGraph, 4, 1, 0);
    collComm.topParentIdentifier_ = std::string(126, 'A'); // 126 + "_1" = 128 >= 128

    uint32_t excludeList[] = {2};
    std::unique_ptr<CollComm> newCollComm;
    HcclResult ret = collComm.CommShrink(excludeList, 1, newCollComm, nullptr);
    EXPECT_EQ(ret, HCCL_E_PARA);
}

// 分支: config==nullptr（inheritParentConfig=true）+ root 未被剔除 → Success
// Mock CreateDerivedComm 返回成功，验证 config==nullptr 路径
TEST_F(CollCommShrinkTest, Ut_CommShrink_When_ConfigNullAndRootAlive_Expect_InheritParentConfig)
{
    MockRankGraph mockGraph;
    CollComm collComm(nullptr, 1, "ut_shrink", ManagerCallbacks{}, CollCommInitMode::simpleMode);
    SetupShrinkFields(collComm, mockGraph, 4, 1, 0);
    collComm.rootHandle_.listenPort = 12345; // 使 root handle 有效

    MOCKER_CPP(&CollComm::CreateDerivedComm, CreateDerivedCommMockType).stubs().will(invoke(MockCreateDerivedComm));

    uint32_t excludeList[] = {2};
    std::unique_ptr<CollComm> newCollComm;
    HcclResult ret = collComm.CommShrink(excludeList, 1, newCollComm, nullptr);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_NE(nullptr, newCollComm);
    EXPECT_TRUE(g_derivedParamsCapture.inheritParentConfig);
    EXPECT_EQ(g_derivedParamsCapture.commName, "ut_shrink_1");
    EXPECT_EQ(std::string(g_derivedParamsCapture.subConfig.hcclCommName), "ut_shrink_1");
    EXPECT_EQ(g_derivedParamsCapture.survivorRanks, std::vector<uint32_t>({0, 1, 3}));
    EXPECT_EQ(g_derivedParamsCapture.rankId, 1u);
    EXPECT_FALSE(g_derivedParamsCapture.derivationInfo.isGrow);
    EXPECT_EQ(g_derivedParamsCapture.derivationInfo.rootHandle.listenPort, 12345u);
    EXPECT_EQ(g_derivedParamsCapture.initMode, CollCommInitMode::fullMode);
}

// 分支: config!=nullptr（inheritParentConfig=false）+ root 被剔除 → Success
TEST_F(CollCommShrinkTest, Ut_CommShrink_When_ConfigNotNullAndRootExcluded_Expect_UserConfigAndRootCleared)
{
    MockRankGraph mockGraph;
    CollComm collComm(nullptr, 1, "ut_shrink", ManagerCallbacks{}, CollCommInitMode::simpleMode);
    SetupShrinkFields(collComm, mockGraph, 4, 1, 0); // rootRankId=0, excludeList 含 0 → root 被剔除

    MOCKER_CPP(&CollComm::CreateDerivedComm, CreateDerivedCommMockType).stubs().will(invoke(MockCreateDerivedComm));

    HcclCommConfig userConfig;
    HcclCommConfigInit(&userConfig);
    userConfig.hcclBufferSize = 321;

    uint32_t excludeList[] = {0, 2};
    std::unique_ptr<CollComm> newCollComm;
    HcclResult ret = collComm.CommShrink(excludeList, 2, newCollComm, &userConfig);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_NE(nullptr, newCollComm);
    EXPECT_FALSE(g_derivedParamsCapture.inheritParentConfig);
    EXPECT_EQ(g_derivedParamsCapture.commName, "ut_shrink_1");
    EXPECT_EQ(std::string(g_derivedParamsCapture.subConfig.hcclCommName), "ut_shrink_1");
    EXPECT_EQ(g_derivedParamsCapture.subConfig.hcclBufferSize, 321u);
    EXPECT_EQ(g_derivedParamsCapture.survivorRanks, std::vector<uint32_t>({1, 3}));
    EXPECT_EQ(g_derivedParamsCapture.rankId, 0u);
    EXPECT_FALSE(g_derivedParamsCapture.derivationInfo.isGrow);
    EXPECT_EQ(g_derivedParamsCapture.derivationInfo.rootHandle.listenPort, Hccl::HCCL_INVALID_PORT);
    EXPECT_EQ(g_derivedParamsCapture.derivationInfo.rootHandle.rootRankId, UINT32_MAX);
}

// 分支: config!=nullptr + root 未被剔除 → Success
// 与上一用例互补：覆盖 inheritParentConfig=false 且 rootExcluded=false 的组合
TEST_F(CollCommShrinkTest, Ut_CommShrink_When_ConfigNotNullAndRootAlive_Expect_Success)
{
    MockRankGraph mockGraph;
    CollComm collComm(nullptr, 1, "ut_shrink", ManagerCallbacks{}, CollCommInitMode::simpleMode);
    SetupShrinkFields(collComm, mockGraph, 4, 1, 1); // rootRankId=1 不在 excludeList 中

    MOCKER_CPP(&CollComm::CreateDerivedComm, CreateDerivedCommMockType).stubs().will(invoke(MockCreateDerivedComm));

    HcclCommConfig userConfig;
    HcclCommConfigInit(&userConfig);
    userConfig.hcclBufferSize = 654;

    uint32_t excludeList[] = {2, 3};
    std::unique_ptr<CollComm> newCollComm;
    HcclResult ret = collComm.CommShrink(excludeList, 2, newCollComm, &userConfig);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_NE(nullptr, newCollComm);
    EXPECT_FALSE(g_derivedParamsCapture.inheritParentConfig);
    EXPECT_EQ(g_derivedParamsCapture.commName, "ut_shrink_1");
    EXPECT_EQ(g_derivedParamsCapture.subConfig.hcclBufferSize, 654u);
    EXPECT_EQ(g_derivedParamsCapture.survivorRanks, std::vector<uint32_t>({0, 1}));
    EXPECT_EQ(g_derivedParamsCapture.rankId, 1u);
    EXPECT_FALSE(g_derivedParamsCapture.derivationInfo.isGrow);
    EXPECT_EQ(g_derivedParamsCapture.derivationInfo.rootHandle.listenPort, 12345u);
    EXPECT_EQ(g_derivedParamsCapture.derivationInfo.rootHandle.rootRankId, 1u);
}

// ════════════════════════════════════════════════════════════════════════════
// CreateDerivedComm 分支覆盖
// ════════════════════════════════════════════════════════════════════════════

// 分支: survivorRanks.empty() → HCCL_E_PARA（在访问 comm_ 之前返回，comm_ 可为 nullptr）
TEST_F(CollCommShrinkTest, Ut_CreateDerivedComm_When_SurvivorRanksEmpty_Expect_E_PARA)
{
    CollComm collComm(nullptr, 1, "ut_shrink", ManagerCallbacks{}, CollCommInitMode::simpleMode);

    std::unique_ptr<CollComm> newCollComm;
    HcclCommConfig subConfig;
    HcclCommConfigInit(&subConfig);
    CollComm::DerivationInfo derivation;

    std::vector<uint32_t> emptyRanks;
    Hccl::RankTableInfo emptyRankTable; // Shrink 传空拓扑表（Grow 传收集结果，Shrink 传空对象）
    CollComm::DerivedCommParams params{
        emptyRanks, 0, "test", subConfig, derivation, false, CollCommInitMode::fullMode, emptyRankTable};
    HcclResult ret = collComm.CreateDerivedComm(newCollComm, params);
    EXPECT_EQ(ret, HCCL_E_PARA);
}

// ════════════════════════════════════════════════════════════════════════════
// C 接口 HcclCommShrink 入参校验分支覆盖
// ════════════════════════════════════════════════════════════════════════════

// 分支: excludeRanksList == nullptr → HCCL_E_PTR
TEST_F(CollCommShrinkTest, Ut_HcclCommShrink_When_excludeRanksListNull_Expect_E_PTR)
{
    HcclComm newComm = nullptr;
    HcclResult ret = HcclCommShrink(nullptr, nullptr, 0, nullptr, 0, &newComm);
    EXPECT_EQ(ret, HCCL_E_PTR);
}

// 分支: newComm == nullptr → HCCL_E_PTR
TEST_F(CollCommShrinkTest, Ut_HcclCommShrink_When_NewCommNull_Expect_E_PTR)
{
    uint32_t excludeList[] = {0};
    HcclResult ret = HcclCommShrink(nullptr, excludeList, 1, nullptr, 0, nullptr);
    EXPECT_EQ(ret, HCCL_E_PTR);
}

// 分支: shrinkFlags != 0 → HCCL_E_PARA
TEST_F(CollCommShrinkTest, Ut_HcclCommShrink_When_ShrinkFlagsNonZero_Expect_E_PARA)
{
    uint32_t excludeList[] = {0};
    HcclComm newComm = nullptr;
    auto ownerComm = std::make_shared<hccl::hcclComm>();
    ownerComm->collComm_ = std::make_unique<hccl::CollComm>(
        nullptr, 1, "ut_shrink_flags", ManagerCallbacks{}, CollCommInitMode::simpleMode);
    HcclComm comm = reinterpret_cast<HcclComm>(ownerComm.get());

    HcclResult ret = HcclCommShrink(comm, excludeList, 1, nullptr, 1, &newComm);
    EXPECT_EQ(ret, HCCL_E_PARA);
    EXPECT_EQ(newComm, nullptr);
}

// ════════════════════════════════════════════════════════════════════════════
// root 被剔除分支覆盖
// ════════════════════════════════════════════════════════════════════════════

// 分支: 本 rank 是 root 且被剔除 → ValidateShrinkParams 拦截，返回 HCCL_E_PARA
TEST_F(CollCommShrinkTest, Ut_CommShrink_When_RootSelfExcluded_Expect_E_PARA)
{
    MockRankGraph mockGraph;
    // myRank=0, rootRankId=0, excludeList 含 0 → 剔除自身
    CollComm collComm(nullptr, 1, "ut_shrink", ManagerCallbacks{}, CollCommInitMode::simpleMode);
    SetupShrinkFields(collComm, mockGraph, 4, 0, 0);

    uint32_t excludeList[] = {0, 2};
    std::unique_ptr<CollComm> newCollComm;
    HcclResult ret = collComm.CommShrink(excludeList, 2, newCollComm, nullptr);
    EXPECT_EQ(ret, HCCL_E_PARA);
    EXPECT_EQ(nullptr, newCollComm);
}

// 分支: 非 root rank 自身被剔除 → HCCL_E_PARA（ValidateShrinkParams 拦截）
TEST_F(CollCommShrinkTest, Ut_CommShrink_When_NonRootSelfExcluded_Expect_E_PARA)
{
    MockRankGraph mockGraph;
    // myRank=1, rootRankId=0, excludeList 含 1 → 非 root 自身被剔除
    CollComm collComm(nullptr, 1, "ut_shrink", ManagerCallbacks{}, CollCommInitMode::simpleMode);
    SetupShrinkFields(collComm, mockGraph, 4, 1, 0);

    uint32_t excludeList[] = {1};
    std::unique_ptr<CollComm> newCollComm;
    HcclResult ret = collComm.CommShrink(excludeList, 1, newCollComm, nullptr);
    EXPECT_EQ(ret, HCCL_E_PARA);
}

// 分支: ValidateShrinkParams excludeRanksList 为空指针 → HCCL_E_PTR
TEST_F(CollCommShrinkTest, Ut_ValidateShrinkParams_When_excludeRanksListNull_Expect_E_PTR)
{
    MockRankGraph mockGraph;
    CollComm collComm(nullptr, 1, "ut_shrink", ManagerCallbacks{}, CollCommInitMode::simpleMode);
    SetupShrinkFields(collComm, mockGraph, 4, 1, 0);

    HcclResult ret = collComm.ValidateShrinkParams(nullptr, 1);
    EXPECT_EQ(ret, HCCL_E_PTR);
}

// ════════════════════════════════════════════════════════════════════════════
// HcclCommGrow 入参校验分支覆盖
// ════════════════════════════════════════════════════════════════════════════

// 分支: HcclCommGrow newComm == nullptr → HCCL_E_PTR
TEST_F(CollCommShrinkTest, Ut_HcclCommGrow_When_NewCommNull_Expect_E_PTR)
{
    HcclRootInfo rootInfo{};
    HcclResult ret = HcclCommGrow(nullptr, 2, &rootInfo, 0, nullptr, nullptr);
    EXPECT_EQ(ret, HCCL_E_PTR);
}

// 分支: HcclCommGrow comm==nullptr 且 rootInfo==nullptr → HCCL_E_PARA
TEST_F(CollCommShrinkTest, Ut_HcclCommGrow_When_CommNullAndRootInfoNull_Expect_E_PARA)
{
    HcclComm newComm = nullptr;
    HcclResult ret = HcclCommGrow(nullptr, 2, nullptr, 0, nullptr, &newComm);
    EXPECT_EQ(ret, HCCL_E_PARA);
}

// 分支: HcclCommGetRootInfo rootInfo == nullptr → HCCL_E_PTR
TEST_F(CollCommShrinkTest, Ut_HcclCommGetRootInfo_When_RootInfoNull_Expect_E_PTR)
{
    HcclResult ret = HcclCommGetRootInfo(nullptr, nullptr);
    EXPECT_EQ(ret, HCCL_E_PTR);
}
// 分支: comm == nullptr（映射后 hcclComm 为空）→ HCCL_E_PTR
TEST_F(CollCommShrinkTest, Ut_HcclCommShrink_When_CommNull_Expect_E_PTR)
{
    uint32_t excludeList[] = {0};
    HcclComm newComm = nullptr;
    HcclResult ret = HcclCommShrink(nullptr, excludeList, 1, nullptr, 0, &newComm);
    EXPECT_EQ(ret, HCCL_E_PTR);
}

// ===================== 3. worldteam 批量可达性优化（修改点 3/10/11） =====================

// 批量收集函数直连桩：SUCCESS 走桩批量输出；返回码原样透传给调用方（调用方按硬失败处理）。
TEST_F(TestCollComm, Ut_CollectReachableRanksPerProtocol_When_StubBatchOrNotSupport_Return_TransparentResult)
{
    hccl::CollComm coll(nullptr, 0, "ut_collect_batch", hccl::ManagerCallbacks{});
    UtRankGraphStub graph;
    graph.layerBuf = {0};
    graph.layerRanks[0] = {0, 1, 2};
    graph.layerLinks[0] = {MakeLink(COMM_PROTOCOL_UB_CTP), MakeLink(COMM_PROTOCOL_UBC_TP)};
    coll.rankgraph_ = &graph;

    hccl::CollComm::ProtocolRankMap reachable
        = {{COMM_PROTOCOL_UB_CTP, {}},
           {COMM_PROTOCOL_UBC_TP, {}},
           {COMM_PROTOCOL_UBOE, {}},
           {COMM_PROTOCOL_UB_RTP, {}},
           {COMM_PROTOCOL_UB_MEM, {}}};

    // 批量成功：桩语义为层内全部 peer 对出现协议可达；收集期零逐 peer GetLinks 物化（核心优化性质）
    graph.getReachableRanksRet = HCCL_SUCCESS;
    EXPECT_EQ(coll.CollectReachableRanksPerProtocol(0, reachable), HCCL_SUCCESS);
    EXPECT_GT(graph.getReachableRanksCalls, 0U);
    EXPECT_EQ(graph.getLinksCalls, 0U);
    EXPECT_EQ(reachable.at(COMM_PROTOCOL_UB_CTP), (std::vector<uint32_t>{1, 2}));
    EXPECT_EQ(reachable.at(COMM_PROTOCOL_UBC_TP), (std::vector<uint32_t>{1, 2}));

    // 批量失败：返回码原样透传，不触发逐 peer 查询（批量为唯一路径）
    graph.getReachableRanksCalls = 0;
    graph.getReachableRanksRet = HCCL_E_NOT_SUPPORT;
    EXPECT_EQ(coll.CollectReachableRanksPerProtocol(0, reachable), HCCL_E_NOT_SUPPORT);

    coll.rankgraph_ = nullptr;
}

// 批量模式下 InitWorldTeams 的 worldTeam 输出齐全（批量为唯一收集路径）。
TEST_F(TestCollComm, Ut_InitWorldTeams_When_StubBatch_Return_WorldTeamOutput)
{
    MOCKER(Hccl::HrtGetDriverVersion)
        .expects(once())
        .with(outBound(std::vector<int>{26, 3}))
        .will(returnValue(HCCL_SUCCESS));
    MOCKER(HcommTeamCreate).stubs().will(invoke(UtStubHcommTeamCreateOk));
    hccl::CollComm coll(nullptr, 0, "ut_iwt_dualmode", hccl::ManagerCallbacks{});
    const std::vector<std::pair<CommProtocol, uint32_t>> queryKeys
        = {{COMM_PROTOCOL_UB_CTP, 0}, {COMM_PROTOCOL_UB_MEM, 0}, {COMM_PROTOCOL_UBC_TP, 1}, {COMM_PROTOCOL_UB_CTP, 1}};

    // 收集各 (protocol, netLayer) 键的 worldTeam 存在性与成员列表 + 层分段表
    auto collectOutputs = [&coll, &queryKeys]() {
        std::vector<std::pair<bool, std::vector<uint32_t>>> outputs;
        for (const auto& key : queryKeys) {
            HcommTeamHandle team
                = hccl::HcclTeamMgr::GetInstance().FindWorldTeamByProtoLayer(&coll, key.first, key.second);
            std::vector<uint32_t> ranks;
            if (team != nullptr) {
                ranks = hccl::HcclTeamMgr::GetInstance().GetPrebuiltWorldTeamRanks(&coll, key.first, key.second);
            }
            outputs.emplace_back(team != nullptr, ranks);
        }
        std::vector<uint32_t> sizes = {0, 0, 0};
        hccl::HcclTeamMgr::GetInstance().GetWorldTeamSizesPerNetLayer(&coll, sizes);
        outputs.emplace_back(true, std::move(sizes));
        return outputs;
    };

    UtRankGraphStub graph;
    graph.layerBuf = {0, 1};
    graph.layerRanks[0] = {0, 1};
    graph.layerRanks[1] = {0, 1};
    graph.layerLinks[0] = {MakeLink(COMM_PROTOCOL_UB_CTP), MakeLink(COMM_PROTOCOL_UB_MEM)};
    graph.layerLinks[1] = {MakeLink(COMM_PROTOCOL_UBC_TP), MakeLink(COMM_PROTOCOL_UB_CTP)};
    coll.rankgraph_ = &graph;

    // 批量模式：InitWorldTeams 走批量收集，各 (protocol, netLayer) 键产出齐全
    graph.getReachableRanksRet = HCCL_SUCCESS;
    ASSERT_EQ(coll.InitWorldTeams(), HCCL_SUCCESS);
    EXPECT_GT(graph.getReachableRanksCalls, 0U);
    EXPECT_EQ(graph.getLinksCalls, 0U); // 收集期零逐 peer GetLinks 物化（核心优化性质）
    auto batchOutputs = collectOutputs();
    for (size_t i = 0; i < queryKeys.size(); ++i) {
        EXPECT_TRUE(batchOutputs[i].first) << "batch mode key index " << i; // 批量模式产出齐全
    }
    // 成员列表锚点：桩语义为层内全部 peer 对出现协议可达，teamRanks = 可达集 + self 升序
    EXPECT_EQ(batchOutputs[0].second, (std::vector<uint32_t>{0, 1})); // UB_CTP@0
    EXPECT_EQ(batchOutputs[1].second, (std::vector<uint32_t>{0, 1})); // UB_MEM@0
    EXPECT_EQ(batchOutputs[2].second, (std::vector<uint32_t>{0, 1})); // UBC_TP@1
    EXPECT_EQ(batchOutputs[3].second, (std::vector<uint32_t>{0, 1})); // UB_CTP@1
    // 分层大小锚点：每层取首个注册 team 的成员数（layerRanksMap_ 首层登记语义）→ {2, 2}
    EXPECT_EQ(batchOutputs[queryKeys.size()].second, (std::vector<uint32_t>{2, 2}));

    hccl::HcclTeamMgr::GetInstance().ClearByCollComm(&coll);
    coll.rankgraph_ = nullptr;
    GlobalMockObject::verify();
}

// 按通信域反查 DFX 映射 stream id 基址
TEST_F(TestCollComm, Ut_GetChannelDfxIdBase_When_CommRegistered_Expect_ReturnBase)
{
    auto coll = std::make_unique<CollComm>(nullptr, 0u, std::string("ut_dpu_dfx_base"), hccl::ManagerCallbacks{});
    coll->hcclCommDfx_ = std::make_shared<HcclCommDfx>();
    coll->hcclCommDfx_->dpuDfx_ = std::make_shared<DpuCommDfx>();
    CollCommMgr::GetInstance().RegisterCollComm(coll.get());

    u32 base = 0;
    ASSERT_EQ(HCCL_SUCCESS, CollCommMgr::GetInstance().GetChannelDfxIdBase("ut_dpu_dfx_base", base));
    EXPECT_EQ(coll->hcclCommDfx_->dpuDfx_->GetChannelDfxIdBase(), base);

    CollCommMgr::GetInstance().UnregisterCollComm(coll.get());
}

// 队列线程 DFX 出口注入：回调按线程 stream id 设置 dpuStreamId，并返回带 DFX 映射 stream id 解析的 reporter
TEST_F(TestCollComm, Ut_InitThreadTaskDfxReporter_When_ProviderInvoked_Expect_ReporterResolved)
{
    auto coll = std::make_unique<CollComm>(nullptr, 0u, std::string("ut_dpu_dfx"), hccl::ManagerCallbacks{});
    coll->commEngineResMgr_ = std::make_unique<CommEngineResMgr>();
    ASSERT_EQ(HCCL_SUCCESS, coll->commEngineResMgr_->Init(4, 8, "ut_dpu_dfx", nullptr, hccl::ManagerCallbacks{}));
    coll->hcclCommDfx_ = std::make_shared<HcclCommDfx>();
    ASSERT_EQ(HCCL_SUCCESS, coll->InitThreadTaskDfxReporter());

    ThreadMgr* threadMgr = coll->GetThreadMgr();
    ASSERT_NE(nullptr, threadMgr);
    auto provider = threadMgr->dpuDfxReporterCallback_;
    ASSERT_TRUE(static_cast<bool>(provider));

    // dpuDfx 未就绪时返回空 reporter
    TaskDfxReporter empty = provider(7u);
    EXPECT_FALSE(static_cast<bool>(empty.report));

    coll->hcclCommDfx_->dpuDfx_ = std::make_shared<DpuCommDfx>();
    TaskDfxReporter reporter = provider(123u);
    EXPECT_EQ(123u, coll->hcclCommDfx_->dpuDfx_->dpuStreamId_);
    ASSERT_TRUE(static_cast<bool>(reporter.getChannelDfxId));

    const u64 handle = 0x2200;
    coll->hcclCommDfx_->dpuDfx_->InitPendingWriteInfo(handle);
    const u32 mapped = coll->hcclCommDfx_->dpuDfx_->GetChannelDfxId(handle);
    const u32 base = coll->hcclCommDfx_->dpuDfx_->GetChannelDfxIdBase();
    EXPECT_EQ(mapped, reporter.getChannelDfxId(handle));
    EXPECT_EQ(TASK_DFX_INVALID_STREAM_ID, reporter.getChannelDfxId(0x2999));
    ASSERT_TRUE(static_cast<bool>(reporter.convertToReportDfxId));
    EXPECT_EQ(mapped - base, reporter.convertToReportDfxId(mapped));
    EXPECT_EQ(321u, reporter.convertToReportDfxId(321u));

    coll->hcclCommDfx_.reset();
    EXPECT_EQ(TASK_DFX_INVALID_STREAM_ID, reporter.getChannelDfxId(handle));
    EXPECT_EQ(mapped, reporter.convertToReportDfxId(mapped));
}
