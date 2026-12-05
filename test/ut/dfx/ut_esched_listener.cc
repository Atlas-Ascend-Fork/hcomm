/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <atomic>
#include <cstdint>
#include <gtest/gtest.h>
#include <mockcpp/mockcpp.hpp>
#include <mutex>
#include <set>
#include <thread>
#include <vector>
#include "device_thread_registry.h"

/* 同名异类型约束：HcommExceptionInfo 的 host 版（hcomm_exception_host.h，匿名 struct typedef）
 * 与 device 版（hcomm/hcomm_exception.h 的 tagHcommExceptionInfo）禁止出现在同一编译单元。
 * 本文件只含 host 侧头（经 esched_listener.h），禁止引入 exception_handle.h / hcomm_exception.h。
 * STL 头已在上方预包含，private 宏只作用于 esched_listener.h 本身。 */
#define private public
#include "esched_listener.h"
#undef private

using namespace hcomm;

/* ======================= EschedEventListener lifecycle UT =================== */
/* 测试理由：
 * EschedEventListener 是 host 侧监听单例，停机判据为 DeviceThreadRegistry（每设备句柄登记表，
 * 按 deviceLogicId 路由的静态数组单例）的句柄计数：
 * teardown 事件无会话代次，迟到事件凭计数>0 识别为陈旧并忽略，防止「destroy 后立即
 * 重新 alloc」时旧 teardown 停掉新会话的监听。
 * SetUp 置 listenerStarted_=true 跳过启动路径的真实 dlsym；Register 前置检查经
 * 弱符号在 UT 内解析到 llt 桩，前置检查自然放行。完整链路（attach/subscribe/waitEvent）由真机验证覆盖。
 */

class EschedListenerLifecycleTest : public testing::Test {
protected:
    void SetUp() override
    {
        auto& listener = EschedEventListener::GetInstance();
        /* 每个用例前重置单例内部状态（不影响其他测试的单例观察） */
        for (int32_t dev = 0; dev < DeviceThreadRegistry::MAX_DEVICE_NUM; ++dev) {
            DeviceThreadRegistry* registry = DeviceThreadRegistry::Get(dev);
            if (registry != nullptr) {
                registry->Clear();
            }
        }
        listener.callbacks_.clear();
        /* 跳过 StartListenerLocked 真实 dlsym：本组用例聚焦计数/停机判定/Register 表语义 */
        listener.listenerStarted_ = true;
        listener.running_ = true;
        listener.deiniting_ = false;
    }

    void TearDown() override
    {
        /* 清理本组 MOCKER 残留桩，避免泄漏到后续用例 */
        GlobalMockObject::verify();
    }

    /* 测试句柄：设备 0 用 0x1200_ 段、设备 1 用 0x1300_ 段，避免值域重叠 */
    static constexpr ThreadHandle DEV0_HANDLE_BASE = 0x12000000ULL;
    static constexpr ThreadHandle DEV1_HANDLE_BASE = 0x13000000ULL;
};

TEST_F(EschedListenerLifecycleTest, TeardownKeepsListenerWhenOtherDevicesActive)
{
    auto& listener = EschedEventListener::GetInstance();
    ThreadHandle dev0[2] = {DEV0_HANDLE_BASE, DEV0_HANDLE_BASE + 1};
    ThreadHandle dev1[3] = {DEV1_HANDLE_BASE, DEV1_HANDLE_BASE + 1, DEV1_HANDLE_BASE + 2};
    listener.OnHostThreadAlloc(0, 2, dev0);
    listener.OnHostThreadAlloc(1, 3, dev1);
    listener.OnHostThreadFree(0, dev0, 2); /* 设备 0 全部销毁 */

    listener.HandleTearDownEvent(0); /* 计数[0]=0，但设备 1 仍活跃 */
    EXPECT_TRUE(listener.running_);  /* 不停机 */
    EXPECT_EQ(DeviceThreadRegistry::Get(1)->GetCount(), 3u);
}

TEST_F(EschedListenerLifecycleTest, TeardownStopsListenerWhenAllDevicesIdle)
{
    auto& listener = EschedEventListener::GetInstance();
    ThreadHandle dev0[2] = {DEV0_HANDLE_BASE, DEV0_HANDLE_BASE + 1};
    ThreadHandle dev1[3] = {DEV1_HANDLE_BASE, DEV1_HANDLE_BASE + 1, DEV1_HANDLE_BASE + 2};
    listener.OnHostThreadAlloc(0, 2, dev0);
    listener.OnHostThreadAlloc(1, 3, dev1);
    listener.OnHostThreadFree(0, dev0, 2);
    listener.OnHostThreadFree(1, dev1, 3);

    listener.HandleTearDownEvent(0); /* 全部设备计数归零 */
    EXPECT_FALSE(listener.running_); /* 停机，等待下次 alloc 重启 */
    EXPECT_TRUE(DeviceThreadRegistry::Get(0)->GetCount() == 0u && DeviceThreadRegistry::Get(1)->GetCount() == 0u);
}

TEST_F(EschedListenerLifecycleTest, StaleTeardownAfterReallocDoesNotStopListener)
{
    /* 竞态回归：destroy 提交的旧 teardown 迟到于新会话 alloc 时，凭计数>0 识别为陈旧 */
    auto& listener = EschedEventListener::GetInstance();
    ThreadHandle oldSession[3] = {DEV0_HANDLE_BASE, DEV0_HANDLE_BASE + 1, DEV0_HANDLE_BASE + 2};
    ThreadHandle newSession[5]
        = {DEV0_HANDLE_BASE, DEV0_HANDLE_BASE + 1, DEV0_HANDLE_BASE + 2, DEV0_HANDLE_BASE + 3,
           DEV0_HANDLE_BASE + 4}; /* 地址回收复用旧值，验证无 ABA */
    listener.OnHostThreadAlloc(1, 3, oldSession);
    listener.OnHostThreadFree(1, oldSession, 3);  /* 旧会话销毁，teardown 在途，句柄先删 */
    listener.OnHostThreadAlloc(1, 5, newSession); /* 新会话立即重新 alloc（含复用句柄） */

    listener.HandleTearDownEvent(1); /* 旧 teardown 迟到到达 */
    EXPECT_TRUE(listener.running_);  /* 新会话监听不受影响 */
    EXPECT_EQ(DeviceThreadRegistry::Get(1)->GetCount(), 5u);
    EXPECT_EQ(DeviceThreadRegistry::Get(1)->GetCount(), 5u);
}

TEST_F(EschedListenerLifecycleTest, ReallocAfterTeardownStopRestoresRegistration)
{
    auto& listener = EschedEventListener::GetInstance();
    ThreadHandle h[2] = {DEV0_HANDLE_BASE, DEV0_HANDLE_BASE + 1};
    listener.OnHostThreadAlloc(0, 2, h);
    listener.OnHostThreadFree(0, h, 2);
    listener.HandleTearDownEvent(0);
    EXPECT_FALSE(listener.running_);

    listener.OnHostThreadAlloc(0, 2, h);
    EXPECT_EQ(DeviceThreadRegistry::Get(0)->GetCount(), 2u);
    EXPECT_TRUE(listener.listenerStarted_);
    listener.HandleTearDownEvent(0);
    EXPECT_TRUE(listener.listenerStarted_);
    EXPECT_EQ(DeviceThreadRegistry::Get(0)->GetCount(), 2u);
}

TEST_F(EschedListenerLifecycleTest, PartialFreeTeardownIgnored)
{
    /* 部分销毁后收到 teardown（device 侧 threads_ 非空不应发送；收到即异常）→ 防御性忽略 */
    auto& listener = EschedEventListener::GetInstance();
    ThreadHandle all[4] = {DEV0_HANDLE_BASE, DEV0_HANDLE_BASE + 1, DEV0_HANDLE_BASE + 2, DEV0_HANDLE_BASE + 3};
    ThreadHandle part[2] = {all[0], all[1]};
    listener.OnHostThreadAlloc(0, 4, all);
    listener.OnHostThreadFree(0, part, 2);

    listener.HandleTearDownEvent(0); /* 计数[0]=2>0 → 陈旧 */
    EXPECT_TRUE(listener.running_);
    EXPECT_EQ(DeviceThreadRegistry::Get(0)->GetCount(), 2u);
    EXPECT_EQ(DeviceThreadRegistry::Get(0)->GetCount(), 2u);
}

TEST_F(EschedListenerLifecycleTest, UnknownTeardownIgnored)
{
    auto& listener = EschedEventListener::GetInstance();
    listener.HandleTearDownEvent(99); /* 未登记设备 */
    EXPECT_TRUE(listener.running_);   /* 不参与停机判定 */
}

TEST_F(EschedListenerLifecycleTest, UnregisteredHandleFreeSkipped)
{
    /* free 数组混入未登记句柄（非 AICPU 线程 / 重复 free）：查不到即跳过，只扣登记过的 */
    auto& listener = EschedEventListener::GetInstance();
    ThreadHandle reg[2] = {DEV0_HANDLE_BASE, DEV0_HANDLE_BASE + 1};
    ThreadHandle mixed[3] = {DEV0_HANDLE_BASE, 0x99999999ULL /*未登记*/, 0x9999999AULL /*未登记*/};
    listener.OnHostThreadAlloc(0, 2, reg);
    listener.OnHostThreadFree(0, mixed, 3);

    EXPECT_EQ(DeviceThreadRegistry::Get(0)->GetCount(), 1u); /* 只扣掉登记的 1 个 */
    EXPECT_EQ(DeviceThreadRegistry::Get(0)->GetCount(), 1u);
    listener.HandleTearDownEvent(0); /* 计数=1>0 → 陈旧，不停机 */
    EXPECT_TRUE(listener.running_);
}

TEST_F(EschedListenerLifecycleTest, MultiDeviceFreeDecrementsEachDevice)
{
    /* 各设备按其上下文路由 free 各自扣减；混入他设备的句柄在当前设备登记表中查不到，跳过 */
    auto& listener = EschedEventListener::GetInstance();
    ThreadHandle dev0[2] = {DEV0_HANDLE_BASE, DEV0_HANDLE_BASE + 1};
    ThreadHandle dev1[2] = {DEV1_HANDLE_BASE, DEV1_HANDLE_BASE + 1};
    listener.OnHostThreadAlloc(0, 2, dev0);
    listener.OnHostThreadAlloc(1, 2, dev1);
    ThreadHandle mixed[3] = {dev0[0], dev1[0], dev1[1]};

    listener.OnHostThreadFree(0, mixed, 3); /* 设备 0 上下文：只扣 dev0[0]，dev1 句柄跳过 */
    EXPECT_EQ(DeviceThreadRegistry::Get(0)->GetCount(), 1u);
    EXPECT_EQ(DeviceThreadRegistry::Get(1)->GetCount(), 2u);

    listener.OnHostThreadFree(1, dev1, 2); /* 设备 1 上下文：dev1 全部销毁 */
    EXPECT_EQ(DeviceThreadRegistry::Get(1)->GetCount(), 0u);

    listener.HandleTearDownEvent(1); /* 设备 1 空闲，设备 0 仍活跃 */
    EXPECT_TRUE(listener.running_);
}

TEST_F(EschedListenerLifecycleTest, ReallocRestoresCountAfterFree)
{
    auto& listener = EschedEventListener::GetInstance();
    ThreadHandle first[2] = {DEV0_HANDLE_BASE, DEV0_HANDLE_BASE + 1};
    ThreadHandle second[3] = {DEV1_HANDLE_BASE, DEV1_HANDLE_BASE + 1, DEV1_HANDLE_BASE + 2};
    listener.OnHostThreadAlloc(0, 2, first);
    listener.OnHostThreadFree(0, first, 2);
    listener.OnHostThreadAlloc(0, 3, second); /* 销毁后重新分配 */

    EXPECT_EQ(DeviceThreadRegistry::Get(0)->GetCount(), 3u);
    listener.HandleTearDownEvent(0);
    EXPECT_TRUE(listener.running_); /* 计数>0，teardown 不停机 */
}

TEST_F(EschedListenerLifecycleTest, RoutedFreeOnlyDecrementsGivenDevice)
{
    /* 跨卡同值句柄 + 精确路由：routed free 只扣指定设备的登记，另一卡的相同数值句柄不受影响 */
    auto& listener = EschedEventListener::GetInstance();
    ThreadHandle dev0[1] = {0x12000000ULL};
    ThreadHandle dev1[1] = {0x12000000ULL}; /* 两卡独立地址空间，数值相同 */
    listener.OnHostThreadAlloc(0, 1, dev0);
    listener.OnHostThreadAlloc(1, 1, dev1);

    listener.OnHostThreadFree(1, dev1, 1); /* 按设备 1 路由销毁 */
    EXPECT_EQ(DeviceThreadRegistry::Get(1)->GetCount(), 0u);
    EXPECT_EQ(DeviceThreadRegistry::Get(0)->GetCount(), 1u); /* 设备 0 的同值句柄仍在 */

    listener.HandleTearDownEvent(1); /* 设备 1 空闲，设备 0 仍活跃 */
    EXPECT_TRUE(listener.running_);
}

TEST_F(EschedListenerLifecycleTest, RoutedFreeWithInvalidDeviceSkipped)
{
    /* 路由设备号越界：对齐 OnHostThreadAlloc 对非法设备号的处理，报错并跳过记账 */
    auto& listener = EschedEventListener::GetInstance();
    ThreadHandle dev1[2] = {DEV1_HANDLE_BASE, DEV1_HANDLE_BASE + 1};
    listener.OnHostThreadAlloc(1, 2, dev1);

    listener.OnHostThreadFree(200, dev1, 2);                 /* 越界设备号 */
    EXPECT_EQ(DeviceThreadRegistry::Get(1)->GetCount(), 2u); /* 记账不受影响 */
}

TEST_F(EschedListenerLifecycleTest, RegisterFiltersInvalidAndDedupHandles)
{
    /* 0 句柄不登记；同值句柄去重，计数不虚高 */
    auto& listener = EschedEventListener::GetInstance();
    ThreadHandle batch[3] = {0U, DEV0_HANDLE_BASE, DEV0_HANDLE_BASE};
    listener.OnHostThreadAlloc(0, 3, batch);
    EXPECT_EQ(DeviceThreadRegistry::Get(0)->GetCount(), 1u);

    ThreadHandle mixed[2] = {0U, DEV0_HANDLE_BASE};
    listener.OnHostThreadFree(0, mixed, 2);
    EXPECT_EQ(DeviceThreadRegistry::Get(0)->GetCount(), 0u);
}

TEST_F(EschedListenerLifecycleTest, RegisterIdempotentAndUnregisterRemovesCallback)
{
    auto& listener = EschedEventListener::GetInstance();

    int32_t userData1 = 1;
    int32_t userData2 = 2;
    auto cb = [](const HcommExceptionInfo* info, void* userData) {};

    /* 新增：表内一条，userData 原样透传 */
    EXPECT_EQ(listener.Register(cb, &userData1), HCCL_SUCCESS);
    EXPECT_EQ(listener.callbacks_.size(), 1u);
    EXPECT_EQ(listener.callbacks_[0].userData, &userData1);

    /* 幂等：同 cb 仅刷新 userData，不重复入表 */
    EXPECT_EQ(listener.Register(cb, &userData2), HCCL_SUCCESS);
    EXPECT_EQ(listener.callbacks_.size(), 1u);
    EXPECT_EQ(listener.callbacks_[0].userData, &userData2);

    /* null 回调拦截：首行 CHK_PTR_NULL，表不动 */
    EXPECT_NE(listener.Register(nullptr, nullptr), HCCL_SUCCESS);
    EXPECT_EQ(listener.callbacks_.size(), 1u);

    /* 移除：表清空 */
    EXPECT_EQ(listener.Unregister(cb), HCCL_SUCCESS);
    EXPECT_TRUE(listener.callbacks_.empty());

    /* 移除未注册回调：幂等成功，表仍空 */
    EXPECT_EQ(listener.Unregister(cb), HCCL_SUCCESS);
    EXPECT_TRUE(listener.callbacks_.empty());

    /* null 回调拦截 */
    EXPECT_NE(listener.Unregister(nullptr), HCCL_SUCCESS);
}

TEST_F(EschedListenerLifecycleTest, RegisterNotSupportWhenFatalLatched)
{
    /* Register 前置降级：eschedFatal_ 置位返回 NOT_SUPPORT（hixl 据此走 device 侧 fallback） */
    auto& listener = EschedEventListener::GetInstance();
    listener.eschedFatal_ = true;

    auto cb = [](const HcommExceptionInfo* info, void* userData) {};
    EXPECT_EQ(listener.Register(cb, nullptr), HCCL_E_NOT_SUPPORT);
    EXPECT_TRUE(listener.callbacks_.empty()); /* 前置失败不入表 */

    listener.eschedFatal_ = false;
}

/* ============== host C adapter 返回值透传 UT（自 ut_dfx.cc 拆入） ============== */
/* 测试理由：HcommExceptionRegisterCallback（host C adapter）对
 * EschedEventListener::Register 返回值的透传（成功路径 + 降级路径）。
 * mock Register 隔离弱符号真实环境。
 * 本用例必须在 host 侧 TU：MOCKER 目标类经 hcomm_exception_host.h 引入，
 * 与 ut_dfx.cc 的 device 侧头同名异类型禁止同编译单元。 */
class HostCAdptRegisterPassthroughTest : public testing::Test {
protected:
    static void testCb(const HcommExceptionInfo* info, void* userData)
    {
        (void)info;
        (void)userData;
    }

    void TearDown() override { GlobalMockObject::verify(); }
};

TEST_F(HostCAdptRegisterPassthroughTest, RegisterPassthroughSuccess)
{
    std::atomic<int> called{0};
    MOCKER_CPP(&hcomm::EschedEventListener::Register)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    EXPECT_EQ(HcommExceptionRegisterCallback(testCb, &called), 0);
}

TEST_F(HostCAdptRegisterPassthroughTest, RegisterPassthroughNotSupport)
{
    std::atomic<int> called{0};
    MOCKER_CPP(&hcomm::EschedEventListener::Register)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_E_NOT_SUPPORT));
    EXPECT_EQ(HcommExceptionRegisterCallback(testCb, &called), static_cast<int32_t>(HCCL_E_NOT_SUPPORT));
}

TEST_F(HostCAdptRegisterPassthroughTest, UnregisterPassthroughSuccess)
{
    MOCKER_CPP(&hcomm::EschedEventListener::Unregister).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    EXPECT_EQ(HcommExceptionUnregisterCallback(testCb), 0);
}
