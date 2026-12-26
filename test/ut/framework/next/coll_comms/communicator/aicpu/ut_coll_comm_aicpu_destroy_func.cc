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
#include <string>
#include <cstring>

#define private public
#define protected public
#include "coll_comm_aicpu_destroy_func.h"
#include "coll_comm_aicpu_mgr.h"
#include "coll_comm_aicpu.h"
#include "stream_lite.h"
#undef private
#undef protected
#include "rtsq_poll/aicpu/coll_rtsq_poll_completion_daemon.h"

using namespace hccl;

namespace {
class PollTestRtsq : public Hccl::RtsqBase {
public:
    PollTestRtsq() : Hccl::RtsqBase(0, 0, 0) {}
    void PollCompletion() override { ++pollCount; }

    uint32_t pollCount{0};
};
} // namespace

static Hccl::StreamLite* g_pollStreamLite = nullptr;
static HcommResult StubGetStreamLiteForPoll(ThreadHandle, void** streamLite)
{
    *streamLite = g_pollStreamLite;
    return HCOMM_SUCCESS;
}

class CollCommAicpuDestroyFuncTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "CollCommAicpuDestroyFuncTest set up." << std::endl; }
    static void TearDownTestCase() { std::cout << "CollCommAicpuDestroyFuncTest tear down." << std::endl; }
    void SetUp() override { GlobalMockObject::reset(); }
    void TearDown() override { GlobalMockObject::verify(); }
};

// 测试 Call() - stopCall_ 为 true 时直接返回，不执行 Process
TEST_F(CollCommAicpuDestroyFuncTest, Ut_Call_When_StopCallTrue_Expect_NoProcess)
{
    auto& func = CollCommAicpuDestroyFunc::GetInstance();
    func.stopCall_ = true;
    func.Call();
    EXPECT_TRUE(func.stopCall_);
    func.stopCall_ = false;
}

// 测试 Call() - 无通信域时 Process 正常返回，覆盖 shared_lock 读路径
TEST_F(CollCommAicpuDestroyFuncTest, Ut_Call_When_NoComm_Expect_Success)
{
    auto& func = CollCommAicpuDestroyFunc::GetInstance();
    func.stopCall_ = false;
    func.Call();
    EXPECT_FALSE(func.stopCall_);
}

// 测试 Process() - 有通信域但状态为 INVALID（continue 分支），覆盖 shared_lock 读路径
TEST_F(CollCommAicpuDestroyFuncTest, Ut_Process_When_CommStatusInvalid_Expect_SkipAndSuccess)
{
    // Mock CollCommAicpu::InitAicpuIndOp 跳过实际初始化
    MOCKER_CPP(&CollCommAicpu::InitAicpuIndOp).stubs().will(returnValue(HCCL_SUCCESS));

    CommAicpuParam commAicpuParam;
    std::string commName = "destroy_func_test_group";
    strncpy(commAicpuParam.hcomId, commName.c_str(), HCOMID_MAX_SIZE - 1);
    ASSERT_EQ(CollCommAicpuMgr::GetInstance().InitComm(&commAicpuParam), HCCL_SUCCESS);

    // 直接调用 Process()，通信域状态为 INVALID，会 continue 跳过
    auto& func = CollCommAicpuDestroyFunc::GetInstance();
    HcclResult ret = func.Process();
    EXPECT_EQ(ret, HCCL_SUCCESS);

    // 清理
    EXPECT_EQ(CollCommAicpuMgr::GetInstance().DestroyComm(commAicpuParam.hcomId), HCCL_SUCCESS);
    GlobalMockObject::verify();
}

// 登记表条目须与通信域对象同生共死：DestroyComm 是唯一摘除点，
// 否则同名通信域重建后 Init 的 Find 会取到宿主已释放的共享内存地址
TEST_F(CollCommAicpuDestroyFuncTest, Ut_DestroyComm_When_TaskExpRegistered_Expect_RegistryErased)
{
    MOCKER_CPP(&CollCommAicpu::InitAicpuIndOp).stubs().will(returnValue(HCCL_SUCCESS));

    CommAicpuParam commAicpuParam;
    std::string commName = "destroy_comm_registry_group";
    strncpy(commAicpuParam.hcomId, commName.c_str(), HCOMID_MAX_SIZE - 1);
    ASSERT_EQ(CollCommAicpuMgr::GetInstance().InitComm(&commAicpuParam), HCCL_SUCCESS);

    // 构造「内核入口已登记」的状态：登记表与通信域 dfx_ 各持同一 device VA
    CollCommAicpu* aicpuComm = CollCommAicpuMgr::GetInstance().FindCommByGroup(commName);
    ASSERT_NE(nullptr, aicpuComm);
    void* devVa = reinterpret_cast<void*>(0x1000);
    aicpuComm->GetHcclCommDfxLite()->SetTaskExpDevMem(devVa);
    auto& registry = CollCommAicpuMgr::GetInstance().GetTaskExpDevMemRegistry();
    registry.Register(commName, devVa);
    ASSERT_EQ(devVa, registry.Find(commName));

    EXPECT_EQ(CollCommAicpuMgr::GetInstance().DestroyComm(commName), HCCL_SUCCESS);
    EXPECT_EQ(nullptr, registry.Find(commName));
    GlobalMockObject::verify();
}

// 测试 Call() - 有通信域且状态正常但无 DESTROY_AICPU_COMM 命令，覆盖完整遍历路径
TEST_F(CollCommAicpuDestroyFuncTest, Ut_Call_When_CommReadyButNoDestroyCmd_Expect_Success)
{
    MOCKER_CPP(&CollCommAicpu::InitAicpuIndOp).stubs().will(returnValue(HCCL_SUCCESS));

    CommAicpuParam commAicpuParam;
    std::string commName = "destroy_func_no_cmd_group";
    strncpy(commAicpuParam.hcomId, commName.c_str(), HCOMID_MAX_SIZE - 1);
    ASSERT_EQ(CollCommAicpuMgr::GetInstance().InitComm(&commAicpuParam), HCCL_SUCCESS);

    auto& func = CollCommAicpuDestroyFunc::GetInstance();
    func.stopCall_ = false;
    func.Call();
    EXPECT_FALSE(func.stopCall_);

    // 清理
    EXPECT_EQ(CollCommAicpuMgr::GetInstance().DestroyComm(commAicpuParam.hcomId), HCCL_SUCCESS);
    GlobalMockObject::verify();
}

TEST_F(CollCommAicpuDestroyFuncTest, Ut_CollRtsqPollCompletionDaemon_Call_PollsThreadRtsq)
{
    MOCKER_CPP(&CollCommAicpu::InitAicpuIndOp).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER(HcommThreadGetStreamLite).stubs().will(invoke(StubGetStreamLiteForPoll));

    CommAicpuParam commAicpuParam{};
    std::string commName = "rtsq_poll_daemon_test_group";
    strncpy(commAicpuParam.hcomId, commName.c_str(), HCOMID_MAX_SIZE - 1);
    ASSERT_EQ(CollCommAicpuMgr::GetInstance().InitComm(&commAicpuParam), HCCL_SUCCESS);

    CollCommAicpu* aicpuComm = CollCommAicpuMgr::GetInstance().FindCommByGroup(commName);
    ASSERT_NE(aicpuComm, nullptr);
    aicpuComm->SetCommmStatus(HcclCommStatus::HCCL_COMM_STATUS_READY);
    aicpuComm->commEngineResMgr_ = std::make_unique<CommEngineResAicpuMgr>(aicpuComm->dfx_, [](bool) {
        return HCCL_SUCCESS;
    });
    constexpr ThreadHandle thread = 0x1234;
    aicpuComm->commEngineResMgr_->threadMgr_->threads_.push_back(thread);

    Hccl::StreamLite streamLite(1, 2, 3, 4);
    streamLite.rtsq = std::make_unique<PollTestRtsq>();
    auto* fakeRtsq = static_cast<PollTestRtsq*>(streamLite.GetRtsq());
    g_pollStreamLite = &streamLite;
    auto& daemon = hcomm::CollRtsqPollCompletionDaemon::GetInstance();
    EXPECT_EQ(daemon.GetFuncType(), Hccl::DaemonFuncType::DAEMON_FUNC_TYPE_TIME_SENSITIVE);
    EXPECT_NO_THROW(daemon.Call());
    EXPECT_EQ(fakeRtsq->pollCount, 1U);
    g_pollStreamLite = nullptr;
    aicpuComm->commEngineResMgr_->threadMgr_->threads_.clear();

    EXPECT_EQ(CollCommAicpuMgr::GetInstance().DestroyComm(commName), HCCL_SUCCESS);
    GlobalMockObject::verify();
}
