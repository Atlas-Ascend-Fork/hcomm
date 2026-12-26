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
#include <mockcpp/mokc.h>
#include <mockcpp/mockcpp.hpp>
#define private public
#define protected public
#include "aicpu_daemon_service.h"
#undef protected
#undef private
#include <atomic>
#include <chrono>
#include <thread>

using namespace Hccl;

namespace {
template <typename Pred>
bool WaitUntil(Pred pred, std::chrono::milliseconds timeout)
{
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (std::chrono::steady_clock::now() < deadline) {
        if (pred()) {
            return true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return pred();
}
} // namespace

class AicpuDaemonServiceTest : public testing::Test {
public:
    static void SetUpTestCase() { std::cout << "AicpuDaemonServiceTest SetUP" << std::endl; }

    static void TearDownTestCase() { std::cout << "AicpuDaemonServiceTest TearDown" << std::endl; }

    virtual void SetUp() { std::cout << "A Test case in AicpuDaemonServiceTest SetUp" << std::endl; }

    virtual void TearDown()
    {
        std::cout << "A Test case in AicpuDaemonServiceTest TearDown" << std::endl;
        GlobalMockObject::verify();
    }
};

class DaemonFuncTest : public DaemonFunc {
public:
    static DaemonFuncTest& GetInstance()
    {
        static DaemonFuncTest daemonFunc;
        return daemonFunc;
    }

    void Call() override { std::cout << "DaemonFuncTest" << std::endl; }
};

TEST_F(AicpuDaemonServiceTest, should_success_when_calling_Register)
{
    AicpuDaemonService::GetInstance().Register(&DaemonFuncTest::GetInstance());
}

TEST_F(AicpuDaemonServiceTest, should_success_when_calling_ServiceRun)
{
    CommandToBackGroud info = CommandToBackGroud::Default;
    auto daemonServiceRun = [](void* info) {
        AicpuDaemonService::GetInstance().ServiceRun(info);
    };
    auto daemonServiceStop = [](void* info) {
        AicpuDaemonService::GetInstance().ServiceStop(info);
    };
    auto threadRun = std::thread(daemonServiceRun, &info);
    auto threadStop = std::thread(daemonServiceStop, &info);
    threadStop.join();
    threadRun.join();
    EXPECT_EQ(CommandToBackGroud::Stop, info);
}

TEST_F(AicpuDaemonServiceTest, should_success_when_calling_ServiceStop)
{
    CommandToBackGroud info = CommandToBackGroud::Default;
    AicpuDaemonService::GetInstance().ServiceStop(&info);
    EXPECT_EQ(CommandToBackGroud::Stop, info);
}

TEST_F(AicpuDaemonServiceTest, should_success_when_calling_Break) { AicpuDaemonService::GetInstance().Break(); }

// Wake合并式信号量语义: 高频触发合并为至多一个待处理唤醒, ServiceRun消费后清零
TEST_F(AicpuDaemonServiceTest, should_coalesce_wake_when_triggered_repeatedly)
{
    AicpuDaemonService& service = AicpuDaemonService::GetInstance();
    service.wakePending_ = false;

    service.Wake();
    EXPECT_TRUE(service.wakePending_);
    service.Wake(); // 高频重复触发: 已有待处理唤醒时合并, 不叠加
    EXPECT_TRUE(service.wakePending_);
}

class CiRefreshFuncTest : public DaemonFunc {
public:
    static CiRefreshFuncTest& GetInstance()
    {
        static CiRefreshFuncTest func;
        return func;
    }

    void Call() override { ++callCount_; }

    DaemonFuncType GetFuncType() const override { return DaemonFuncType::DAEMON_FUNC_TYPE_TIME_SENSITIVE; }

    std::atomic<uint32_t> callCount_{0};
};

class OtherFuncTest : public DaemonFunc {
public:
    static OtherFuncTest& GetInstance()
    {
        static OtherFuncTest func;
        return func;
    }

    void Call() override { ++callCount_; }

    std::atomic<uint32_t> callCount_{0};
};

// 被水位提前唤醒时(距上次全量执行不足10ms): 仅执行CI刷新类任务, 其他任务保持10ms节奏不被唤醒风暴带跑。
// 将上次全量时间设为未来时刻，保证线程启动/调度延迟下仍判定为提前唤醒轮，避免 10ms 真实窗口竞态。
TEST_F(AicpuDaemonServiceTest, should_run_only_ci_refresh_when_woken_before_full_interval)
{
    AicpuDaemonService& service = AicpuDaemonService::GetInstance();
    service.needBreak = false; // 前序 Break 用例会置位单例 needBreak, 不复位则本轮线程首轮即退出
    service.Register(&CiRefreshFuncTest::GetInstance());
    service.Register(&OtherFuncTest::GetInstance());
    service.wakePending_ = false;
    service.lastFullRoundTime_ = std::chrono::steady_clock::now() + std::chrono::hours(1);

    const uint32_t ciBefore = CiRefreshFuncTest::GetInstance().callCount_.load();
    const uint32_t otherBefore = OtherFuncTest::GetInstance().callCount_.load();

    CommandToBackGroud info = CommandToBackGroud::Default;
    auto threadRun = std::thread(
        [](void* p) {
            AicpuDaemonService::GetInstance().ServiceRun(p);
        },
        &info);

    EXPECT_TRUE(WaitUntil(
        [&]() {
            return CiRefreshFuncTest::GetInstance().callCount_.load() > ciBefore;
        },
        std::chrono::milliseconds(2000)));
    EXPECT_EQ(OtherFuncTest::GetInstance().callCount_.load(), otherBefore);

    service.ServiceStop(&info);
    service.Wake();
    threadRun.join();
    service.Unregister(&CiRefreshFuncTest::GetInstance());
    service.Unregister(&OtherFuncTest::GetInstance());
    service.wakePending_ = false;
    service.lastFullRoundTime_ = std::chrono::steady_clock::time_point{};
}

// 全量轮执行全部守护任务
TEST_F(AicpuDaemonServiceTest, should_run_all_funcs_when_full_round)
{
    AicpuDaemonService& service = AicpuDaemonService::GetInstance();
    service.needBreak = false;
    service.Register(&CiRefreshFuncTest::GetInstance());
    service.Register(&OtherFuncTest::GetInstance());
    service.wakePending_ = false;
    service.lastFullRoundTime_ = std::chrono::steady_clock::now() - std::chrono::seconds(1);

    const uint32_t ciBefore = CiRefreshFuncTest::GetInstance().callCount_.load();
    const uint32_t otherBefore = OtherFuncTest::GetInstance().callCount_.load();

    CommandToBackGroud info = CommandToBackGroud::Default;
    auto threadRun = std::thread(
        [](void* p) {
            AicpuDaemonService::GetInstance().ServiceRun(p);
        },
        &info);

    EXPECT_TRUE(WaitUntil(
        [&]() {
            return CiRefreshFuncTest::GetInstance().callCount_.load() > ciBefore
                   && OtherFuncTest::GetInstance().callCount_.load() > otherBefore;
        },
        std::chrono::milliseconds(2000)));

    service.ServiceStop(&info);
    service.Wake();
    threadRun.join();
    service.Unregister(&CiRefreshFuncTest::GetInstance());
    service.Unregister(&OtherFuncTest::GetInstance());
    service.wakePending_ = false;
    service.lastFullRoundTime_ = std::chrono::steady_clock::time_point{};
}
