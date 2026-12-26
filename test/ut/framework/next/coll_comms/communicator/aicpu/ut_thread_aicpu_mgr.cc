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
#include <memory>
#include <string>

#define private public
#include "threads/thread_aicpu_mgr.h"
#include "comm_engine/thread/device/device_thread_pub.h"
#include "comm_engine/thread/dfx/thread_dfx_pub.h"
#include "aicpu_ts_thread.h"
#include "stream_lite.h"
#include "rtsq_a5.h"
#include "aicpu_rtsq_poll_daemon.h"
#undef private
#include "aicpu_thread_process.h"

using namespace hccl;

namespace aicpu {
void GetSqeId(const uint32_t num, uint32_t& start, uint32_t& end)
{
    start = 1;
    end = start + num;
}
} // namespace aicpu

namespace {
// 非捕获 lambda 只能经文件级变量传递桩参数
ThreadHandle g_createdHandle = 0U;

// InitThreads 依赖桩：创建/分类/注册各打一次桩，多批次用例复用同一套桩，仅切换 g_createdHandle
void MockInitThreadDeps()
{
    MOCKER_CPP(&ThreadAicpuMgr::RegisterThreadAddDfxTaskInfo).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER(HcommThreadRegisterCacheCallback).stubs().will(returnValue(static_cast<HcommResult>(HCOMM_SUCCESS)));
    MOCKER(HcommThreadCreateAicpu).stubs().will(invoke(+[](const char*, size_t, ThreadHandle* handle) -> HcommResult {
        *handle = g_createdHandle;
        return HCOMM_SUCCESS;
    }));
    MOCKER(HcommThreadFillEntityRtsq).stubs().will(returnValue(static_cast<HcommResult>(HCOMM_SUCCESS)));
    MOCKER(HcommThreadIsFakeDeviceRes).stubs().will(invoke(+[](ThreadHandle, bool* isFake) -> HcommResult {
        *isFake = false;
        return HCOMM_SUCCESS;
    }));
    // 析构链会对 threads_ 残留句柄回调注册执行状态检查，host 构建下该回调会解引用句柄，打桩保证安全
    MOCKER(HcommThreadRegisterCheckExecStatus).stubs().will(returnValue(static_cast<HcommResult>(HCOMM_SUCCESS)));
}

// 单条真线程批次：模拟 host 按流懒创建、每批 threadNum=1 下发一次 InitThreads；
// createdHandle 为 HcommThreadCreateAicpu 桩返回句柄，entity 为 Host 预分配实体
HcclResult
InitThreadBatch(ThreadAicpuMgr& mgr, const std::string& uid, ThreadHandle createdHandle, HcommThreadEntity& entity)
{
    g_createdHandle = createdHandle;
    std::vector<char> uidBuf(uid.begin(), uid.end());
    ThreadParamEntry entry{0U, static_cast<uint32_t>(uidBuf.size()), 0U};
    HcommThreadEntity* entities[]{&entity};
    ThreadMgrAicpuParam param{};
    param.threadNum = 1U;
    param.deviceHandle = entities;
    param.entryTableAddr = reinterpret_cast<uint64_t>(&entry);
    param.paramBufAddr = reinterpret_cast<uint64_t>(uidBuf.data());
    param.paramBufSize = uidBuf.size();
    return mgr.InitThreads(&param);
}
} // namespace

class ThreadAicpuMgrTest : public testing::Test {
protected:
    void SetUp() override {}
    void TearDown() override { GlobalMockObject::verify(); }
};

TEST_F(ThreadAicpuMgrTest, Constructor_InitializesMembers)
{
    HcclCommDfxLite dfx;
    auto checkCb = [](bool) {
        return HCCL_SUCCESS;
    };
    ThreadAicpuMgr mgr(dfx, checkCb);
    EXPECT_EQ(mgr.GetAllThread().size(), 0u);
}

TEST_F(ThreadAicpuMgrTest, GetThreadMutex_ReturnsValidReference)
{
    HcclCommDfxLite dfx;
    auto checkCb = [](bool) {
        return HCCL_SUCCESS;
    };
    ThreadAicpuMgr mgr(dfx, checkCb);
    // GetThreadMutex 返回有效的 shared_mutex 引用
    std::shared_mutex& mtx = mgr.GetThreadMutex();
    std::shared_lock<std::shared_mutex> lock(mtx);
    EXPECT_TRUE(true);
}

TEST_F(ThreadAicpuMgrTest, InitThreads_NullParam_ReturnsError)
{
    HcclCommDfxLite dfx;
    auto checkCb = [](bool) {
        return HCCL_SUCCESS;
    };
    ThreadAicpuMgr mgr(dfx, checkCb);
    HcclResult ret = mgr.InitThreads(nullptr);
    EXPECT_NE(ret, HCCL_SUCCESS);
}

TEST_F(ThreadAicpuMgrTest, Destructor_CleansUpThreads)
{
    HcclCommDfxLite dfx;
    auto checkCb = [](bool) {
        return HCCL_SUCCESS;
    };
    {
        ThreadAicpuMgr mgr(dfx, checkCb);
        // 析构时无 threads 不应崩溃
    }
    SUCCEED();
}

// 调用冒烟：host 目标下 HcommThreadRegisterCacheCallback 走 NOT_SUPPORT 分支，真实注册链
// （SetAicpuTsThreadPtr/SetNeedCacheTaskCallback/SetAddSqeArrayCallback）无法在此验证。
// 真实注册链的成功/失败分支由 hccl_utest_thread_device（-DCCL_KERNEL_AICPU）覆盖。
TEST_F(ThreadAicpuMgrTest, RegisterThreadCacheCallback_MockSmoke)
{
    MOCKER(HcommThreadRegisterCacheCallback).stubs().will(returnValue(static_cast<HcommResult>(HCOMM_SUCCESS)));
    EXPECT_EQ(HcommThreadRegisterCacheCallback(0), static_cast<HcommResult>(HCOMM_SUCCESS));
}

// 边界线程 C API 的 host 契约：host 目标未定义 CCL_KERNEL_AICPU，各接口统一返回
// HCOMM_E_NOT_SUPPORT（不做设备侧参数校验，传空指针也不崩溃）。
TEST_F(ThreadAicpuMgrTest, DeviceThreadCApi_HostContract_NullArgs_Expect_NotSupport)
{
    EXPECT_EQ(HcommThreadCreateAicpu(nullptr, 0, nullptr), static_cast<HcommResult>(HCOMM_E_NOT_SUPPORT));
    EXPECT_EQ(HcommThreadFillEntityRtsq(0, nullptr), static_cast<HcommResult>(HCOMM_E_NOT_SUPPORT));
    EXPECT_EQ(HcommThreadReset(0), static_cast<HcommResult>(HCOMM_E_NOT_SUPPORT));
    EXPECT_EQ(HcommThreadUnwrapHandle(nullptr), static_cast<HcommResult>(HCOMM_E_NOT_SUPPORT));
    EXPECT_EQ(HcommThreadGetStreamLite(0, nullptr), static_cast<HcommResult>(HCOMM_E_NOT_SUPPORT));
    EXPECT_EQ(HcommThreadRegisterCacheCallback(0), static_cast<HcommResult>(HCOMM_E_NOT_SUPPORT));
    EXPECT_EQ(HcommThreadDestroy(0), static_cast<HcommResult>(HCOMM_E_NOT_SUPPORT));
    EXPECT_EQ(HcommThreadIsFakeDeviceRes(0, nullptr), static_cast<HcommResult>(HCOMM_E_NOT_SUPPORT));
}

TEST_F(ThreadAicpuMgrTest, InvalidThreadParamRejectsBeforeCreate)
{
    // Host 预分配 Entity 前必须先有 entry 表；缺失时按参数错误返回，且不能创建线程。
    ThreadHandle handle = 0x1234;
    HcommThreadEntity entity{};
    HcommThreadEntity* entities[]{&entity};
    ThreadMgrAicpuParam param{};
    param.threadNum = 1;
    param.deviceHandle = entities;
    MOCKER(HcommThreadCreateAicpu).expects(never());
    MOCKER(HcommThreadDestroy).expects(never());
    MOCKER(HcommThreadIsFakeDeviceRes).expects(never());
    HcclCommDfxLite dfx;
    ThreadAicpuMgr mgr(dfx, [](bool) {
        return HCCL_SUCCESS;
    });
    EXPECT_EQ(mgr.InitThreads(&param), HCCL_E_PARA);
    EXPECT_EQ(entity.compatThreadHandle, 0U);
    EXPECT_TRUE(mgr.GetAllThread().empty());
    EXPECT_TRUE(mgr.cpuExportThread_.empty());
}

// 多批次：host 按流懒创建线程，每条流单独下发一次 InitThreads（threadNum=1）。实体表须按批追加，
// 早批活线程实体不得被后续批次覆盖——快恢直接遍历实体表按 compatThreadHandle 刷新，漏实体即漏刷新
TEST_F(ThreadAicpuMgrTest, InitThreads_MultiBatch_AppendsEntitiesAndKeepsEarlierBatch)
{
    HcclCommDfxLite dfx;
    ThreadAicpuMgr mgr(dfx, [](bool) {
        return HCCL_SUCCESS;
    });
    HcommThreadEntity entityA{};
    HcommThreadEntity entityB{};
    MockInitThreadDeps();
    constexpr ThreadHandle handleA = 0x3000U;
    constexpr ThreadHandle handleB = 0x4000U;

    ASSERT_EQ(InitThreadBatch(mgr, "uid_stream_a", handleA, entityA), HCCL_SUCCESS);
    ASSERT_EQ(InitThreadBatch(mgr, "uid_stream_b", handleB, entityB), HCCL_SUCCESS);

    EXPECT_EQ(mgr.GetAllThread(), (std::vector<ThreadHandle>{handleA, handleB}));
    EXPECT_EQ(
        mgr.GetAllThreadHandle(),
        (std::vector<ThreadHandle>{
            reinterpret_cast<ThreadHandle>(&entityA), reinterpret_cast<ThreadHandle>(&entityB)}));
    // 每个实体自带对应线程句柄：快恢直接遍历实体表，无需按句柄反查
    EXPECT_EQ(entityA.compatThreadHandle, handleA);
    EXPECT_EQ(entityB.compatThreadHandle, handleB);
    EXPECT_TRUE(mgr.cpuExportThread_.empty());
    EXPECT_TRUE(mgr.cpuDeviceThreads_.empty());
}

namespace {
class PollTestThread : public hccl::AicpuTsThread {
public:
    explicit PollTestThread(void* streamLite) : hccl::AicpuTsThread(std::string()), streamLitePtr_(streamLite) {}
    void* GetStreamLitePtr() const override { return streamLitePtr_; }

private:
    void* streamLitePtr_;
};

class PollTestRtsq : public Hccl::RtsqBase {
public:
    PollTestRtsq() : Hccl::RtsqBase(0, 0, 0) {}
    void PollCompletion() override { ++pollCount; }

    uint32_t pollCount{0};
};
} // namespace

TEST_F(ThreadAicpuMgrTest, RtsqPollCompletionDaemon_Call_PollsThreads)
{
    auto& daemon = hcomm::RtsqPollCompletionDaemon::GetInstance();
    EXPECT_EQ(daemon.GetFuncType(), Hccl::DaemonFuncType::DAEMON_FUNC_TYPE_TIME_SENSITIVE);

    auto& threads = const_cast<std::vector<std::shared_ptr<hccl::Thread>>&>(AicpuThreadProcess::GetThreads());
    const auto savedThreads = threads;
    threads.clear();
    threads.push_back(nullptr);
    threads.push_back(std::make_shared<PollTestThread>(nullptr));
    Hccl::StreamLite stream(126, 7, 0, 0);
    threads.push_back(std::make_shared<PollTestThread>(&stream));
    Hccl::StreamLite fakeRtsqStream(128, 9, 0, 0);
    fakeRtsqStream.rtsq = std::make_unique<PollTestRtsq>();
    auto* fakeRtsq = static_cast<PollTestRtsq*>(fakeRtsqStream.GetRtsq());
    threads.push_back(std::make_shared<PollTestThread>(&fakeRtsqStream));
    Hccl::StreamLite emptyRtsqStream(127, 8, 0, 0);
    emptyRtsqStream.rtsq.reset();
    threads.push_back(std::make_shared<PollTestThread>(&emptyRtsqStream));

    daemon.Call();
    EXPECT_EQ(fakeRtsq->pollCount, 1U);
    threads = savedThreads;
}
