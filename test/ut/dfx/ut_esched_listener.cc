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
#include <chrono>
#include <cstdint>
#include <gtest/gtest.h>
#include <mockcpp/mockcpp.hpp>
#include <mutex>
#include <set>
#include <stdexcept>
#include <thread>
#include <vector>
#include "task_exception/device_thread_registry.h"
#include "ascend_hal.h" /* 驱动桩头：drvError_t/DRV_ERROR_* 与 esched 弱符号声明（真实线程用例桩依赖） */
#include "adapter/adapter_hal.h" /* hrt esched 包装函数声明（attach/dettach/createGrp 桩目标） */

/* 同名异类型约束：HcommExceptionInfo 的 host 版（hcomm_exception_host.h，匿名 struct typedef）
 * 与 device 版（hcomm/hcomm_exception.h 的 tagHcommExceptionInfo）禁止出现在同一编译单元。
 * 本文件只含 host 侧头（经 esched_listener.h），禁止引入 exception_handle.h / hcomm_exception.h。
 * STL 头已在上方预包含，private 宏只作用于 esched_listener.h 本身。 */
#define private public
#include "task_exception/esched_listener.h"
#undef private

using namespace hcomm;
/* 嵌套枚举短名引入（类型别名），避免用例内长限定（EschedEventListener::ListenerState） */
using ListenerState = EschedEventListener::ListenerState;

/* ======================= EschedEventListener lifecycle UT =================== */
/* 测试理由：
 * EschedEventListener 是 host 侧监听单例，停机判据为 DeviceThreadRegistry（每设备句柄登记表，
 * 按 deviceLogicId 路由的静态数组单例）的句柄计数：
 * teardown 事件无会话代次，迟到事件凭计数>0 识别为陈旧并忽略，防止「destroy 后立即
 * 重新 alloc」时旧 teardown 停掉新会话的监听。
 * SetUp 直接注入 state_=RUNNING 跳过启动路径的真实 dlsym；Register 前置检查经
 * 弱符号在 UT 内解析到 llt 桩，前置检查自然放行。attach/subscribe/waitEvent 链路与线程启停由
 * RealThreadLifecycleStopsAndReclaims 等用例在 UT 内覆盖（通道依赖打桩）；真实 esched 通道收发与
 * 跨设备事件分发由真机 HLT 覆盖。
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
        /* 跳过 StartListenerLocked 真实 dlsym：本组用例聚焦计数/停机判定/状态机/Register 表语义；
         * SetState 同时覆盖上一用例残留的 CLOSED 终态，保证用例隔离 */
        listener.SetState(ListenerState::RUNNING);
        /* 桩设备类型为 950，使 EqualToOrGreaterThan950() 返回 true，放行 Register/OnHostThreadAlloc 的代际门控 */
        MOCKER(hrtGetDeviceType).stubs().with(outBound(DevType::DEV_TYPE_950)).will(returnValue(HCCL_SUCCESS));
    }

    void TearDown() override
    {
        /* 清理本组 MOCKER 残留桩，避免泄漏到后续用例 */
        GlobalMockObject::verify();
    }

    /* 测试句柄：设备 0 用 0x1200_ 段、设备 1 用 0x1300_ 段，避免值域重叠 */
    static constexpr ThreadHandle DEV0_HANDLE_BASE = 0x12000000ULL;
    static constexpr ThreadHandle DEV1_HANDLE_BASE = 0x13000000ULL;

    /* 桩监听通道依赖：启动链路（getHostID/attach/createGrp/subscribe/dettach）全成功，
     * waitEvent 按入参返回，支撑真实线程生命周期用例（跨设备事件分发仍由真机 HLT 覆盖） */
    void MockListenerChannel(drvError_t waitEventRet)
    {
        MOCKER(halGetHostID).stubs().with(any()).will(returnValue(DRV_ERROR_NONE));
        MOCKER(hrtHalEschedAttachDevice).stubs().with(any()).will(returnValue(HCCL_SUCCESS));
        MOCKER(hrtHalEschedCreateGrp).stubs().with(any(), any(), any()).will(returnValue(HCCL_SUCCESS));
        MOCKER(halEschedSubscribeEvent).stubs().with(any(), any(), any(), any()).will(returnValue(DRV_ERROR_NONE));
        MOCKER(halEschedWaitEvent).stubs().with(any(), any(), any(), any(), any()).will(returnValue(waitEventRet));
        MOCKER(hrtHalEschedDettachDevice).stubs().with(any()).will(returnValue(HCCL_SUCCESS));
    }
};

TEST_F(EschedListenerLifecycleTest, TeardownKeepsListenerWhenOtherDevicesActive)
{
    auto& listener = EschedEventListener::GetInstance();
    ThreadHandle dev0[2] = {DEV0_HANDLE_BASE, DEV0_HANDLE_BASE + 1};
    ThreadHandle dev1[3] = {DEV1_HANDLE_BASE, DEV1_HANDLE_BASE + 1, DEV1_HANDLE_BASE + 2};
    listener.OnHostThreadAlloc(0, 2, dev0);
    listener.OnHostThreadAlloc(1, 3, dev1);
    listener.OnHostThreadFree(0, dev0, 2); /* 设备 0 全部销毁 */

    listener.HandleTearDownEvent(0);                        /* 计数[0]=0，但设备 1 仍活跃 */
    EXPECT_EQ(listener.GetState(), ListenerState::RUNNING); /* 不停机 */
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

    listener.HandleTearDownEvent(0);                        /* 全部设备计数归零 */
    EXPECT_EQ(listener.GetState(), ListenerState::STOPPED); /* 停机待回收，下次 alloc 重启 */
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

    listener.HandleTearDownEvent(1);                        /* 旧 teardown 迟到到达 */
    EXPECT_EQ(listener.GetState(), ListenerState::RUNNING); /* 新会话监听不受影响 */
    EXPECT_EQ(DeviceThreadRegistry::Get(1)->GetCount(), 5u);
    EXPECT_EQ(DeviceThreadRegistry::Get(1)->GetCount(), 5u);
}

TEST_F(EschedListenerLifecycleTest, ReallocAfterTeardownStopRestoresRegistration)
{
    /* 本用例无真实线程（joinable=false），回收为 no-op，STOPPED 保持，
     * 句柄登记照常恢复；真实重启（join 后 IDLE → 再拉起）在 UT 内由 RealThreadLifecycleStopsAndReclaims
     * 覆盖（通道依赖打桩） */
    auto& listener = EschedEventListener::GetInstance();
    ThreadHandle h[2] = {DEV0_HANDLE_BASE, DEV0_HANDLE_BASE + 1};
    listener.OnHostThreadAlloc(0, 2, h);
    listener.OnHostThreadFree(0, h, 2);
    listener.HandleTearDownEvent(0);
    EXPECT_EQ(listener.GetState(), ListenerState::STOPPED);

    listener.OnHostThreadAlloc(0, 2, h);
    EXPECT_EQ(DeviceThreadRegistry::Get(0)->GetCount(), 2u); /* 登记恢复 */
    EXPECT_EQ(listener.GetState(), ListenerState::STOPPED);  /* 无可回收线程，状态保持 */
}

TEST_F(EschedListenerLifecycleTest, IdleAllocStartsListenerViaStub)
{
    /* IDLE 态 alloc 触发启动：本用例桩掉 StartListenerLocked 以隔离通道依赖；真实 attach/createGrp/subscribe
     * 链路由 RealThreadLifecycleStopsAndReclaims 在 UT 内覆盖（通道依赖打桩），成功后照常登记。
     * expects(once()) 约束启动必须被调用恰好一次：桩本身不改状态，仅凭登记数无法证明启动确实发生 */
    auto& listener = EschedEventListener::GetInstance();
    listener.SetState(ListenerState::IDLE);
    MOCKER_CPP(&hcomm::EschedEventListener::StartListenerLocked).expects(once()).will(returnValue(HCCL_SUCCESS));
    ThreadHandle h[1] = {DEV0_HANDLE_BASE};
    listener.OnHostThreadAlloc(0, 1, h);
    EXPECT_EQ(DeviceThreadRegistry::Get(0)->GetCount(), 1u); /* 启动成功后登记 */
}

TEST_F(EschedListenerLifecycleTest, StartFailureEntersClosedAndSkipsRegistration)
{
    /* 启动失败：由调用方迁移至 CLOSED 终态，句柄不登记；
     * expects(once()) 确保 CLOSED 确由启动失败的返回值触发，而非未调用启动时的其他路径 */
    auto& listener = EschedEventListener::GetInstance();
    listener.SetState(ListenerState::IDLE);
    MOCKER_CPP(&hcomm::EschedEventListener::StartListenerLocked).expects(once()).will(returnValue(HCCL_E_DRV));
    ThreadHandle h[1] = {DEV0_HANDLE_BASE};
    listener.OnHostThreadAlloc(0, 1, h);
    EXPECT_EQ(listener.GetState(), ListenerState::CLOSED);   /* 终态 */
    EXPECT_EQ(DeviceThreadRegistry::Get(0)->GetCount(), 0u); /* 不登记 */
}

TEST_F(EschedListenerLifecycleTest, RealThreadLifecycleStopsAndReclaims)
{
    /* 真实线程全生命周期：桩启动依赖 + waitEvent 无事件，走真实 StartListenerLocked/ListenerLoop/
     * StopAndReclaimLocked（含 join 真实已退出线程）/Deinit join，跨设备事件分发仍由真机 HLT 覆盖 */
    auto& listener = EschedEventListener::GetInstance();
    listener.SetState(ListenerState::IDLE);
    MockListenerChannel(DRV_ERROR_NO_EVENT);
    ThreadHandle h[1] = {DEV0_HANDLE_BASE};

    listener.OnHostThreadAlloc(0, 1, h); /* IDLE → 真实拉起 */
    EXPECT_EQ(listener.GetState(), ListenerState::RUNNING);
    EXPECT_EQ(DeviceThreadRegistry::Get(0)->GetCount(), 1u);

    listener.OnHostThreadFree(0, h, 1);
    listener.HandleTearDownEvent(0); /* 全空闲停机 → STOPPED，线程见非 RUNNING 自退 */
    EXPECT_EQ(listener.GetState(), ListenerState::STOPPED);

    listener.OnHostThreadAlloc(0, 1, h); /* 回收（join 真实已退出线程）复位 IDLE → 重启 */
    EXPECT_EQ(listener.GetState(), ListenerState::RUNNING);
    EXPECT_EQ(DeviceThreadRegistry::Get(0)->GetCount(), 1u);

    listener.OnHostThreadFree(0, h, 1);         /* 仅扣计数不触发停机，状态保持重启后的 RUNNING */
    EXPECT_EQ(listener.Deinit(), HCCL_SUCCESS); /* RUNNING → CLOSED → join，收干净线程资源 */
    EXPECT_EQ(listener.GetState(), ListenerState::CLOSED);
    EXPECT_FALSE(listener.listenerThread_.joinable()); /* 线程已被 join */
}

TEST_F(EschedListenerLifecycleTest, DeinitFromStoppedJoinsExitedThread)
{
    /* STOPPED → CLOSED → join：teardown 停机（线程自退）后未经 alloc 回收直接 Deinit，
     * 锁外 join 已退出线程（对应最后会话停止后进程退出的真实路径） */
    auto& listener = EschedEventListener::GetInstance();
    listener.SetState(ListenerState::IDLE);
    MockListenerChannel(DRV_ERROR_NO_EVENT);
    ThreadHandle h[1] = {DEV0_HANDLE_BASE};

    listener.OnHostThreadAlloc(0, 1, h); /* 真实拉起 */
    EXPECT_EQ(listener.GetState(), ListenerState::RUNNING);

    listener.OnHostThreadFree(0, h, 1);
    listener.HandleTearDownEvent(0); /* 全空闲停机 → STOPPED，线程见非 RUNNING 自退 */
    EXPECT_EQ(listener.GetState(), ListenerState::STOPPED);

    EXPECT_EQ(listener.Deinit(), HCCL_SUCCESS); /* STOPPED → CLOSED → join（已退出线程） */
    EXPECT_EQ(listener.GetState(), ListenerState::CLOSED);
    EXPECT_FALSE(listener.listenerThread_.joinable()); /* 线程已被 join */
}

TEST_F(EschedListenerLifecycleTest, WaitEventErrorEntersClosedAndSurvivesDeinit)
{
    /* waitEvent 通道级错误：线程在错误分支内经 CAS(RUNNING→CLOSED) 原子迁移后自退；
     * CLOSED 为终态，Deinit 不迁移、不复位 */
    auto& listener = EschedEventListener::GetInstance();
    listener.SetState(ListenerState::IDLE);
    MockListenerChannel(DRV_ERROR_INVALID_VALUE);
    ThreadHandle h[1] = {DEV0_HANDLE_BASE};

    listener.OnHostThreadAlloc(0, 1, h); /* 线程起 → waitEvent 首错 → CAS 迁移 CLOSED 自退 */
    /* 前置：确认监听确实已启动。桩立即返回错误，新线程可能在 OnHostThreadAlloc 返回前就已迁移到 CLOSED，
     * 因此这里不断言状态为 RUNNING，改用登记数和线程对象确认 */
    ASSERT_EQ(DeviceThreadRegistry::Get(0)->GetCount(), 1u);
    ASSERT_TRUE(listener.listenerThread_.joinable());
    /* 有界等待（按墙钟计，避免高负载机器上按循环次数等待被调度饿死）：错误分支内 CAS(RUNNING→CLOSED) 完成 */
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (listener.GetState() != ListenerState::CLOSED && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    EXPECT_EQ(listener.GetState(), ListenerState::CLOSED); /* CAS 迁移已执行 */

    EXPECT_EQ(listener.Deinit(), HCCL_SUCCESS);            /* CLOSED：不迁移，直接 join */
    EXPECT_EQ(listener.GetState(), ListenerState::CLOSED); /* 终态保持，Deinit 不复位 */
    EXPECT_FALSE(listener.listenerThread_.joinable());     /* 线程已被 join */
}

TEST_F(EschedListenerLifecycleTest, DeinitKeepsClosedTerminal)
{
    /* 进入 Deinit 前已是 CLOSED：不再迁移，仍不可拉起 */
    auto& listener = EschedEventListener::GetInstance();
    listener.SetState(ListenerState::CLOSED);
    EXPECT_EQ(listener.Deinit(), HCCL_SUCCESS);
    EXPECT_EQ(listener.GetState(), ListenerState::CLOSED);
}

TEST_F(EschedListenerLifecycleTest, CasStateFromClosedDoesNotRewrite)
{
    /* CAS 原语契约：源状态为 CLOSED 时，RUNNING→CLOSED 的 CAS 不生效，状态保持不变。
     * Deinit 自 RUNNING 的迁移与监听线程的错误迁移都依赖这一契约：双方写入目标相同（均为 CLOSED），
     * 无论先后，结果都是 CLOSED。该时序需两线程精确交错，此处只直接验证 CAS 契约本身 */
    auto& listener = EschedEventListener::GetInstance();

    /* 契约：源状态为 CLOSED 时，RUNNING→CLOSED 的 CAS 不生效 */
    listener.SetState(ListenerState::CLOSED);
    EXPECT_FALSE(listener.CasState(ListenerState::RUNNING, ListenerState::CLOSED));
    EXPECT_EQ(listener.GetState(), ListenerState::CLOSED);

    /* 对照：源状态匹配时迁移成功 */
    listener.SetState(ListenerState::RUNNING);
    EXPECT_TRUE(listener.CasState(ListenerState::RUNNING, ListenerState::CLOSED));
    EXPECT_EQ(listener.GetState(), ListenerState::CLOSED);

    /* Deinit 收尾：已是 CLOSED，不再迁移 */
    EXPECT_EQ(listener.Deinit(), HCCL_SUCCESS);
    EXPECT_EQ(listener.GetState(), ListenerState::CLOSED);
}

TEST_F(EschedListenerLifecycleTest, ClosedRegisterNotSupportAndAllocSkipsRestart)
{
    /* CLOSED 终态：Register 返回 NOT_SUPPORT，alloc 不回收不重启 */
    auto& listener = EschedEventListener::GetInstance();
    listener.SetState(ListenerState::CLOSED);

    auto cb = [](const HcommExceptionInfo* info, void* userData) {};
    EXPECT_EQ(listener.Register(cb, nullptr), HCCL_E_NOT_SUPPORT);
    EXPECT_TRUE(listener.callbacks_.empty());
    EXPECT_EQ(listener.Unregister(cb), HCCL_SUCCESS); /* 注销不受 CLOSED 影响 */

    ThreadHandle h[1] = {DEV0_HANDLE_BASE};
    listener.OnHostThreadAlloc(0, 1, h);
    EXPECT_EQ(DeviceThreadRegistry::Get(0)->GetCount(), 1u); /* 不重启监听，但句柄照常登记 */
    EXPECT_EQ(listener.GetState(), ListenerState::CLOSED);   /* 终态不迁移 */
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
    EXPECT_EQ(listener.GetState(), ListenerState::RUNNING);
    EXPECT_EQ(DeviceThreadRegistry::Get(0)->GetCount(), 2u);
    EXPECT_EQ(DeviceThreadRegistry::Get(0)->GetCount(), 2u);
}

TEST_F(EschedListenerLifecycleTest, UnknownTeardownIgnored)
{
    auto& listener = EschedEventListener::GetInstance();
    listener.HandleTearDownEvent(99);                       /* 未登记设备 */
    EXPECT_EQ(listener.GetState(), ListenerState::RUNNING); /* 不参与停机判定 */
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
    EXPECT_EQ(listener.GetState(), ListenerState::RUNNING);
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
    EXPECT_EQ(listener.GetState(), ListenerState::RUNNING);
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
    EXPECT_EQ(listener.GetState(), ListenerState::RUNNING); /* 计数>0，teardown 不停机 */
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
    EXPECT_EQ(listener.GetState(), ListenerState::RUNNING);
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

TEST_F(EschedListenerLifecycleTest, StoppedReclaimRequiresJoinableThread)
{
    /* STOPPED 下回收依赖 joinable 线程；本用例无真实线程（joinable=false），回收为 no-op，
     * STOPPED 状态保持不变（真实 join+复位在 UT 内由 RealThreadLifecycleStopsAndReclaims 覆盖，
     * 残留线程由 Deinit 兜底） */
    auto& listener = EschedEventListener::GetInstance();
    listener.SetState(ListenerState::STOPPED);
    listener.StopAndReclaimLocked();
    EXPECT_EQ(listener.GetState(), ListenerState::STOPPED); /* 无可回收线程，不迁移 */
}

TEST_F(EschedListenerLifecycleTest, DeinitFromRunningTransitionsToClosed)
{
    /* Deinit 状态机路径：RUNNING → CLOSED（无真实线程，join 跳过）；CLOSED 为终态，不再拉起 */
    auto& listener = EschedEventListener::GetInstance();
    EXPECT_EQ(listener.Deinit(), HCCL_SUCCESS);
    EXPECT_EQ(listener.GetState(), ListenerState::CLOSED);
}

TEST_F(EschedListenerLifecycleTest, CasStateOnlyMigratesFromRunning)
{
    /* CAS 契约（监听线程 RUNNING→CLOSED 原子迁移，用于 waitEvent 错误与入口符号缺失）：
     * 状态非 RUNNING 时迁移失败且不覆盖——保护 Deinit 已置的 CLOSED 不被监听线程交错写覆盖 */
    auto& listener = EschedEventListener::GetInstance();

    /* 失败分支：STOPPED（teardown 已停机）不迁移 */
    listener.SetState(ListenerState::STOPPED);
    EXPECT_FALSE(listener.CasState(ListenerState::RUNNING, ListenerState::CLOSED));
    EXPECT_EQ(listener.GetState(), ListenerState::STOPPED);

    /* 失败分支：CLOSED 终态不重复迁移 */
    listener.SetState(ListenerState::CLOSED);
    EXPECT_FALSE(listener.CasState(ListenerState::RUNNING, ListenerState::CLOSED));
    EXPECT_EQ(listener.GetState(), ListenerState::CLOSED);

    /* 成功分支：仅 RUNNING 为合法迁移源 */
    listener.SetState(ListenerState::RUNNING);
    EXPECT_TRUE(listener.CasState(ListenerState::RUNNING, ListenerState::CLOSED));
    EXPECT_EQ(listener.GetState(), ListenerState::CLOSED);
}

TEST_F(EschedListenerLifecycleTest, DeinitFromIdleReturnsDirectly)
{
    /* 从未拉起（IDLE）时 Deinit 直接返回，状态不变 */
    auto& listener = EschedEventListener::GetInstance();
    listener.SetState(ListenerState::IDLE);
    EXPECT_EQ(listener.Deinit(), HCCL_SUCCESS);
    EXPECT_EQ(listener.GetState(), ListenerState::IDLE);
}

TEST_F(EschedListenerLifecycleTest, GenerationBelow950SkipsRegisterAndAlloc)
{
    /* 代际门控：910 等老代际 Register 返回 NOT_SUPPORT、alloc 静默跳过（状态与登记均不动） */
    auto& listener = EschedEventListener::GetInstance();
    /* mockcpp 桩按注册序匹配，SetUp 的 950 桩先生效：先清桩再注册 910 桩 */
    GlobalMockObject::verify();
    MOCKER(hrtGetDeviceType).stubs().with(outBound(DevType::DEV_TYPE_910)).will(returnValue(HCCL_SUCCESS));

    auto cb = [](const HcommExceptionInfo* info, void* userData) {};
    EXPECT_EQ(listener.Register(cb, nullptr), HCCL_E_NOT_SUPPORT);
    EXPECT_TRUE(listener.callbacks_.empty()); /* 门控拦截不入表 */

    ThreadHandle h[1] = {DEV0_HANDLE_BASE};
    listener.OnHostThreadAlloc(0, 1, h);
    EXPECT_EQ(DeviceThreadRegistry::Get(0)->GetCount(), 0u);
    EXPECT_EQ(listener.GetState(), ListenerState::RUNNING); /* 状态不受影响 */
}

TEST_F(EschedListenerLifecycleTest, ClosedAllocRegistersAndFreesHandlesNormally)
{
    /* CLOSED 终态短路回收与重启，但句柄登记/释放照常进行、终态不迁移 */
    auto& listener = EschedEventListener::GetInstance();
    listener.SetState(ListenerState::CLOSED);

    ThreadHandle h[2] = {DEV0_HANDLE_BASE, DEV0_HANDLE_BASE + 1};
    listener.OnHostThreadAlloc(0, 2, h);
    EXPECT_EQ(DeviceThreadRegistry::Get(0)->GetCount(), 2u); /* 登记不受 CLOSED 影响 */
    EXPECT_EQ(listener.GetState(), ListenerState::CLOSED);   /* 终态不迁移 */

    listener.OnHostThreadFree(0, h, 2);
    EXPECT_EQ(DeviceThreadRegistry::Get(0)->GetCount(), 0u);
}

TEST_F(EschedListenerLifecycleTest, ExceptionEventDispatchesFieldsToCallback)
{
    /* 异常事件分发：载荷四个有效字段（thread/taskId/retCode/deviceId）原样透传给已注册回调 */
    auto& listener = EschedEventListener::GetInstance();
    HcommExceptionInfo received = {};
    auto cb = [](const HcommExceptionInfo* info, void* userData) {
        *static_cast<HcommExceptionInfo*>(userData) = *info;
    };
    ASSERT_EQ(listener.Register(cb, &received), HCCL_SUCCESS);

    HcommEschedExceptionMsg msg = {};
    msg.thread = DEV0_HANDLE_BASE;
    msg.taskId = 7;
    msg.retCode = 161;
    msg.deviceId = 3;
    listener.HandleExceptionEvent(msg);

    EXPECT_EQ(received.thread, DEV0_HANDLE_BASE);
    EXPECT_EQ(received.taskId, 7u);
    EXPECT_EQ(received.retCode, 161u);
    EXPECT_EQ(received.deviceId, 3u);
    listener.Unregister(cb);
}

TEST_F(EschedListenerLifecycleTest, ThrowingCallbackIsolatedAndOthersStillInvoked)
{
    /* 回调隔离：单回调抛异常不中断分发，后续回调继续收到事件；null 条目防御跳过 */
    auto& listener = EschedEventListener::GetInstance();
    std::atomic<int> normalCalled{0};
    auto throwingCb = [](const HcommExceptionInfo* info, void* userData) {
        throw std::runtime_error("boom");
    };
    auto normalCb = [](const HcommExceptionInfo* info, void* userData) {
        static_cast<std::atomic<int>*>(userData)->fetch_add(1);
    };
    ASSERT_EQ(listener.Register(throwingCb, nullptr), HCCL_SUCCESS);
    ASSERT_EQ(listener.Register(normalCb, &normalCalled), HCCL_SUCCESS);
    listener.callbacks_.push_back({nullptr, nullptr}); /* 注入非法条目验证防御 */

    HcommEschedExceptionMsg msg = {};
    msg.thread = 4;
    msg.taskId = 2;
    msg.deviceId = 1;
    msg.retCode = 3;
    listener.HandleExceptionEvent(msg); /* 抛异常回调被捕获隔离 */

    EXPECT_EQ(normalCalled.load(), 1);
    listener.Unregister(throwingCb);
    listener.Unregister(normalCb);
}

TEST_F(EschedListenerLifecycleTest, AllocWithInvalidDeviceAndFreeGuardSkipped)
{
    auto& listener = EschedEventListener::GetInstance();

    /* 越界设备号 alloc：不登记到任何设备（若被错误记到其他设备，下面的全设备遍历会检出） */
    ThreadHandle dev1[2] = {DEV1_HANDLE_BASE, DEV1_HANDLE_BASE + 1};
    listener.OnHostThreadAlloc(200, 2, dev1);
    for (int32_t dev = 0; dev < DeviceThreadRegistry::MAX_DEVICE_NUM; ++dev) {
        DeviceThreadRegistry* registry = DeviceThreadRegistry::Get(dev);
        if (registry != nullptr) {
            EXPECT_EQ(registry->GetCount(), 0u) << "dev[" << dev << "]";
        }
    }

    /* free 防御：先登记句柄，再分别以空指针、零数量调用，登记数均不得变化 */
    ThreadHandle h[2] = {DEV0_HANDLE_BASE, DEV0_HANDLE_BASE + 1};
    listener.OnHostThreadAlloc(0, 2, h);
    ASSERT_EQ(DeviceThreadRegistry::Get(0)->GetCount(), 2u);

    listener.OnHostThreadFree(0, nullptr, 1); /* 空指针：直接返回 */
    EXPECT_EQ(DeviceThreadRegistry::Get(0)->GetCount(), 2u);

    listener.OnHostThreadFree(0, h, 0); /* 零数量：直接返回 */
    EXPECT_EQ(DeviceThreadRegistry::Get(0)->GetCount(), 2u);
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
