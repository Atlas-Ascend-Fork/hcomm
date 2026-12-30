/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include "mockcpp/ApiHook.h"
#include "../../../hccl_api_base_test.h"
#define private public
#include "cpu_thread.h"
#undef private
#include "orion_adapter_rts.h"
#include "orion_adapter_hal.h"
#include "driver/ascend_hal.h"
#include "cpu_thread_test_mock_deps.h"

using namespace hccl;
// Hrt* 系列在 namespace Hccl（extern "C" 链接），用目标 using 声明引入，
// 避免 `using namespace Hccl;` 与 hccl 命名空间产生重名二义
using Hccl::HrtGetDevicePhyIdByUserDevId;
using Hccl::HrtHalGetDeviceInfo;
using Hccl::HrtHalHostRegister;
using Hccl::HrtHalHostUnregister;
using Hccl::HrtResetXpuDevice;
using Hccl::HrtSetXpuDevice;

class TestCpuThread : public BaseInit {
public:
    void SetUp() override
    {
        BaseInit::SetUp();
        // main.cc 预置了非法的 HCCL_DFS_CONFIG=connection_fault_detction_time:0，
        // LaunchKernel 经 EnvConfig::GetInstance() 读到会抛异常，须先清除（同 test_thread_api.cc）
        unsetenv("HCCL_DFS_CONFIG");
        // commNum_ 是进程级静态量（两个方案共用，故落在基类 CpuThreadBase）。用例中途失败可能残留
        // 计数，不清零会让用例互相干扰（UT 目标带 -fno-access-control，可访问私有成员）
        CpuThreadBase::commNum_ = 0;
    }
    void TearDown() override
    {
        BaseInit::TearDown();
        GlobalMockObject::verify();
    }
};

namespace {
constexpr uint8_t EXIT_SIGNAL = 3; // 对应 DEVICE_SIGNAL_THIRD，dpu 线程回写的退出信号

// DeInit 错误分支的准备：不跑完整 Init，直接置私有成员（UT 目标带 -fno-access-control），
// 让终止握手第一次读即命中退出信号，从而只观测流销毁/XPU 记账/上下文还原各步的失败处理
uint8_t g_signalBuf[8] = {0};
void PrepareLaunchedState(LegacyDpuThread* legacy)
{
    g_signalBuf[0] = EXIT_SIGNAL;
    legacy->isKernelLaunched_ = true;
    legacy->dputagHostPtr_ = g_signalBuf;
    legacy->rtStream_ = reinterpret_cast<rtStream_t>(0x1000); // 假流句柄：销毁动作已被桩接住
}

// WaitKernelTerminate 无超时上限（自旋等 device 回写 3），测不了「无回写」场景；
// 用观察线程：宿主原子写 2 后立即模拟 dpu 线程原子回写 3，让握手循环正常退出
void WaitAndAckTerminateSignal(std::atomic<bool>* sawSecond)
{
    for (uint32_t i = 0; i < 1000; ++i) {
        if (__atomic_load_n(&g_signalBuf[0], __ATOMIC_ACQUIRE) == 2) {
            sawSecond->store(true, std::memory_order_release);
            __atomic_store_n(&g_signalBuf[0], EXIT_SIGNAL, __ATOMIC_RELEASE);
            return;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    // 兜底：被测代码未写 2 时也回写 3，避免 UT 永久挂起；由 sawSecond 断言失败
    __atomic_store_n(&g_signalBuf[0], EXIT_SIGNAL, __ATOMIC_RELEASE);
}

// 失败出口回收已建流的观测点：断言被回收的正是 StubCreateStreamWithFakeHandle 建出的那条流、
// 且只回收一次（成功后 DeInit 不得二次销毁）
uint32_t g_destroyStreamCount = 0;
uint32_t g_destroyedStreamMatched = 0;
aclError StubDestroyStreamForce(aclrtStream stream)
{
    ++g_destroyStreamCount;
    g_destroyedStreamMatched = (stream == reinterpret_cast<aclrtStream>(FAKE_STREAM)) ? 1u : 0u;
    return ACL_SUCCESS;
}

// Init 完整成功路径（走生产入口 CpuThread::InitLegacy：设备类型缓存 + SetTaskServiceArgs +
// LegacyDpuThread::Init，内部已含 LaunchKernel），并预置退出信号防 WaitKernelTerminate 自旋等待
HcclResult InitAndLaunch(CpuThread& thread)
{
    Hccl::TaskServiceArgs args{"testCommId", 0};
    HcclResult ret = thread.InitLegacy(args);
    if (ret != HCCL_SUCCESS) {
        return ret;
    }
    // 终止握手第一次读就要读到 DEVICE_SIGNAL_THIRD，否则会自旋等待
    *static_cast<uint8_t*>(thread.GetLegacy()->GetDputagAddr()) = EXIT_SIGNAL;
    return HCCL_SUCCESS;
}

// HrtResetXpuDevice 调用计数：mockcpp 的 expects(never()) 会「霸占」同一 MOCKER 后续注册的
// once() 调用链（先注册先命中），无法表达「前半段不调用、后半段恰好一次」，
// 故用 invoke 计数断言「先销毁不 reset、末次才 reset」
uint32_t g_resetXpuCount = 0;
HcclResult StubResetXpuDevice(uint32_t devType, const uint32_t devId)
{
    (void)devType;
    (void)devId;
    ++g_resetXpuCount;
    return HCCL_SUCCESS;
}

// 释放桩：先真正释放再返回失败。既能覆盖 aclrtFreeHost 失败分支，也避免用例泄漏缓冲
// （UT 的 aclrtMallocHost 桩内部是 malloc，mock 直接返回失败会让这块内存无人释放）
aclError StubFreeHostFail(void* hostPtr)
{
    free(hostPtr);
    return ACL_ERROR_RT_PARAM_INVALID;
}

uint32_t g_hostBufferMallocFailCount = 0;
void* StubMallocForHostBufferFailure(size_t size)
{
    if (size == Hccl::SHARE_HBM_MEMORY_SIZE) {
        ++g_hostBufferMallocFailCount;
        return nullptr;
    }
    // 不经 mockcpp 调度 malloc，避免框架自身分配递归进入桩；其余大小用 calloc 正常分配。
    return calloc(1, size);
}
} // namespace

TEST_F(TestCpuThread, Ut_CpuThread_Init_When_Normal_Expect_Return_HCCL_SUCCESS)
{
    MockInitDeps(DevType::DEV_TYPE_950);
    MOCKER(HrtSetXpuDevice).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER(aclrtDestroyStreamForce).stubs().with(mockcpp::any()).will(returnValue(ACL_SUCCESS));
    MOCKER(HrtResetXpuDevice).stubs().will(invoke(StubResetXpuDevice));

    CpuThread thread;
    EXPECT_EQ(HCCL_SUCCESS, InitAndLaunch(thread));
    EXPECT_TRUE(thread.EqualToOrGreaterThan950()); // 已 Init 的 A5 线程与 IsDeviceA5 判定一致
    EXPECT_NE(nullptr, thread.GetStream());
    EXPECT_TRUE(thread.GetLegacy()->IsKernelLaunched());
    EXPECT_EQ(0u, thread.GetNotifyNum());
    EXPECT_EQ(nullptr, thread.GetNotify(0));
    EXPECT_EQ(HCCL_SUCCESS, thread.SupplementNotify(3));
    EXPECT_EQ(3u, thread.GetNotifyNum());
    EXPECT_NO_THROW(thread.LaunchTask());
    // 手动 DeInit 完成 teardown：析构前把 isKernelLaunched_ 清掉，避免 StopTaskexpService 自旋等待
    EXPECT_EQ(HCCL_SUCCESS, thread.GetLegacy()->DeInit());
}

// 扩容只追加增量段：老下标的 id 必须原样保留，否则旧 id 被回收后可能被其他线程复用，
// device 侧按老下标取到的 DFX 标识会失效或串号
TEST_F(TestCpuThread, Ut_CpuThread_SupplementNotifyIds_When_Expand_Expect_OldIdsKept)
{
    CpuThread thread;
    thread.SupplementNotifyIds(0, 3);
    const std::vector<uint32_t> firstIds = thread.GetNotifyIds();
    ASSERT_EQ(3u, firstIds.size());
    const uint32_t invalidId = std::numeric_limits<uint32_t>::max();
    for (uint32_t id : firstIds) {
        EXPECT_NE(invalidId, id);
    }

    thread.SupplementNotifyIds(3, 5);
    const std::vector<uint32_t>& expandedIds = thread.GetNotifyIds();
    ASSERT_EQ(5u, expandedIds.size());
    for (size_t i = 0; i < firstIds.size(); ++i) {
        EXPECT_EQ(firstIds[i], expandedIds[i]) << "old index " << i << " must keep its id";
    }
    // 增量段：id 有效，且与老段及彼此都不重复
    for (size_t i = firstIds.size(); i < expandedIds.size(); ++i) {
        EXPECT_NE(invalidId, expandedIds[i]);
        for (size_t j = 0; j < i; ++j) {
            EXPECT_NE(expandedIds[j], expandedIds[i]) << "duplicated id at index " << i;
        }
    }
}

// 页锁定内存额度比普通内存紧张：aclrtMallocHost 失败时应降级 malloc，通信域仍能正常拉起
TEST_F(TestCpuThread, Ut_CpuThread_Init_When_AclrtMallocHostFails_Expect_FallbackMallocSuccess)
{
    MockInitDeps(DevType::DEV_TYPE_950);
    MOCKER(HrtSetXpuDevice).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER(aclrtDestroyStreamForce).stubs().with(mockcpp::any()).will(returnValue(ACL_SUCCESS));
    MOCKER(HrtResetXpuDevice).stubs().will(invoke(StubResetXpuDevice));
    MOCKER(aclrtMallocHost).expects(once()).will(returnValue(ACL_ERROR_RT_MEMORY_ALLOCATION));

    CpuThread thread;
    EXPECT_EQ(HCCL_SUCCESS, InitAndLaunch(thread));
    EXPECT_FALSE(thread.GetLegacy()->hostShareBufPinned_); // 已降级为 malloc
    EXPECT_NE(nullptr, thread.GetLegacy()->hostShareBuf_);
    EXPECT_EQ(HCCL_SUCCESS, thread.GetLegacy()->DeInit());
}

// 页锁定申请和降级 malloc 均失败时，返回内存错误，析构跳过未分配的 host 缓冲。
TEST_F(TestCpuThread, Ut_CpuThread_Init_When_HostAllocationsFail_Expect_Return_HCCL_E_MEMORY)
{
    MockInitDeps(DevType::DEV_TYPE_950);
    MOCKER(aclrtMallocHost).expects(once()).will(returnValue(ACL_ERROR_RT_MEMORY_ALLOCATION));
    MOCKER(aclrtFreeHost).expects(never());
    g_hostBufferMallocFailCount = 0;

    {
        // 仅精确的 100MB host 缓冲分配失败，共享内存的 4K 对齐余量及其他分配不受影响。
        mockcpp::ApiHook mallocHook(
            reinterpret_cast<void*>(malloc), reinterpret_cast<void*>(StubMallocForHostBufferFailure));
        CpuThread thread;
        EXPECT_EQ(HCCL_E_MEMORY, InitAndLaunch(thread));
        EXPECT_EQ(nullptr, thread.GetLegacy()->hostShareBuf_);
        EXPECT_FALSE(thread.GetLegacy()->hostShareBufPinned_);
        EXPECT_EQ(nullptr, thread.GetLegacy()->GetTaskService());
        EXPECT_FALSE(thread.GetLegacy()->IsKernelLaunched());
    } // 析构在 malloc 故障注入仍生效时完成，hostShareBuf_ 为空，不触发 host 缓冲释放。

    EXPECT_EQ(1u, g_hostBufferMallocFailCount);
}

// 页锁定缓冲释放失败只记日志，析构不得异常或崩溃
TEST_F(TestCpuThread, Ut_CpuThread_Destructor_When_AclrtFreeHostFails_Expect_NoCrash)
{
    MockInitDeps(DevType::DEV_TYPE_950);
    MOCKER(HrtSetXpuDevice).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER(aclrtDestroyStreamForce).stubs().with(mockcpp::any()).will(returnValue(ACL_SUCCESS));
    MOCKER(HrtResetXpuDevice).stubs().will(invoke(StubResetXpuDevice));
    MOCKER(aclrtFreeHost).expects(once()).will(invoke(StubFreeHostFail));

    {
        CpuThread thread;
        EXPECT_EQ(HCCL_SUCCESS, InitAndLaunch(thread));
        EXPECT_TRUE(thread.GetLegacy()->hostShareBufPinned_);
        EXPECT_EQ(HCCL_SUCCESS, thread.GetLegacy()->DeInit());
    } // 析构在此触发 aclrtFreeHost 失败分支
}

// Init 链上依赖抛异常（STL 分配/Esc 解析/实例构造等）时不得穿出 Init：调用者 HcclTaskRegister 是
// extern "C" 边界，异常穿出即 terminate；须转成错误码，交由调用方的 RollbackAcquiredThread 回滚
TEST_F(TestCpuThread, Ut_CpuThread_Init_When_DepThrows_Expect_ErrorNotPropagate)
{
    MockInitDeps(DevType::DEV_TYPE_950, InitFailPoint::kDepThrows);

    CpuThread thread;
    EXPECT_EQ(HCCL_E_INTERNAL, InitAndLaunch(thread)); // 异常被拦下转成错误码，本行不抛
    EXPECT_FALSE(thread.GetLegacy()->IsKernelLaunched());
}

TEST_F(TestCpuThread, Ut_CpuThread_Init_When_SetXpuDeviceFailed_Expect_Return_HCCL_E_INTERNAL)
{
    MockInitDeps(DevType::DEV_TYPE_950);
    MOCKER(HrtSetXpuDevice).stubs().with(mockcpp::any()).will(returnValue(HCCL_E_RUNTIME));
    MOCKER(HrtResetXpuDevice).expects(never());

    CpuThread thread;
    Hccl::TaskServiceArgs args{"testCommId", 0};
    thread.GetLegacy()->SetTaskServiceArgs(args);
    EXPECT_EQ(HCCL_E_INTERNAL, thread.GetLegacy()->Init());
    // Init 半途失败时 kernel 未拉起，DeInit 应早退且不 reset
    EXPECT_EQ(HCCL_SUCCESS, thread.GetLegacy()->DeInit());
}

TEST_F(TestCpuThread, Ut_CpuThread_DeInit_When_NotLaunched_Expect_Success_And_NoReset)
{
    MOCKER(HrtResetXpuDevice).expects(never());

    CpuThread thread;
    EXPECT_EQ(HCCL_SUCCESS, thread.GetLegacy()->DeInit());
    EXPECT_EQ(HCCL_SUCCESS, thread.GetLegacy()->DeInit()); // 幂等
}

TEST_F(TestCpuThread, Ut_CpuThread_DeInit_When_Launched_Expect_ResetOnce)
{
    MockInitDeps(DevType::DEV_TYPE_950);
    MOCKER(HrtSetXpuDevice).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER(aclrtDestroyStreamForce).stubs().with(mockcpp::any()).will(returnValue(ACL_SUCCESS));

    CpuThread thread;
    EXPECT_EQ(HCCL_SUCCESS, InitAndLaunch(thread));

    // launch 后 commNum_ == 1，DeInit 自减归零走 reset 分支
    MOCKER(HrtResetXpuDevice).expects(once()).with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    EXPECT_EQ(HCCL_SUCCESS, thread.GetLegacy()->DeInit());
    // 二次 DeInit 幂等：不再 reset
    MOCKER(HrtResetXpuDevice).expects(never());
    EXPECT_EQ(HCCL_SUCCESS, thread.GetLegacy()->DeInit());
}

TEST_F(TestCpuThread, Ut_CpuThread_DeInit_When_TwoCommsAlive_Expect_ResetOnLastOnly)
{
    MockInitDeps(DevType::DEV_TYPE_950);
    MOCKER(HrtSetXpuDevice).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER(aclrtDestroyStreamForce).stubs().with(mockcpp::any()).will(returnValue(ACL_SUCCESS));

    CpuThread threadA;
    CpuThread threadB;
    EXPECT_EQ(HCCL_SUCCESS, InitAndLaunch(threadA));
    EXPECT_EQ(HCCL_SUCCESS, InitAndLaunch(threadB));

    g_resetXpuCount = 0;
    MOCKER(HrtResetXpuDevice).stubs().will(invoke(StubResetXpuDevice));

    // 两个对象同时存活：commNum_ == 2，先销毁的那个只自减，不 reset
    EXPECT_EQ(HCCL_SUCCESS, threadA.GetLegacy()->DeInit());
    EXPECT_EQ(0u, g_resetXpuCount);

    // 末次销毁才 reset
    EXPECT_EQ(HCCL_SUCCESS, threadB.GetLegacy()->DeInit());
    EXPECT_EQ(1u, g_resetXpuCount);
}

TEST_F(TestCpuThread, Ut_CpuThread_LaunchKernel_When_LaunchFailed_Expect_Return_HCCL_E_INTERNAL)
{
    MockInitDeps(DevType::DEV_TYPE_950);
    MOCKER(HrtSetXpuDevice).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER(aclrtLaunchKernelWithHostArgs)
        .stubs()
        .with(
            mockcpp::any(), mockcpp::any(), mockcpp::any(), mockcpp::any(), mockcpp::any(), mockcpp::any(),
            mockcpp::any(), mockcpp::any())
        .will(returnValue(ACL_ERROR_INVALID_PARAM));

    CpuThread thread;
    // 下发失败发生在 Init 内部的 LaunchKernel 步骤
    EXPECT_EQ(HCCL_E_INTERNAL, InitAndLaunch(thread));

    // 下发失败 → isKernelLaunched_ 仍为假 → DeInit 早退且不 reset
    MOCKER(HrtResetXpuDevice).expects(never());
    EXPECT_EQ(HCCL_SUCCESS, thread.GetLegacy()->DeInit());
}

// kernel 已下发成功、随后切回 npu ctx 失败：kernel 已在跑，标志必须已置位，否则析构链因 !isKernelLaunched_
// 短路，终止握手/流销毁/XPU reset 全被跳过，kernel 线程永不退出
TEST_F(TestCpuThread, Ut_CpuThread_LaunchKernel_When_SetNpuCtxAfterLaunchFailed_Expect_LaunchedAndTeardown)
{
    MockInitDeps(DevType::DEV_TYPE_950, InitFailPoint::kSetContextNpuAfterLaunch);
    MOCKER(HrtSetXpuDevice).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));

    CpuThread thread;
    EXPECT_EQ(HCCL_E_INTERNAL, InitAndLaunch(thread));
    EXPECT_TRUE(thread.GetLegacy()->IsKernelLaunched());

    // InitAndLaunch 失败时不会预置退出信号，此处补齐以避免 WaitKernelTerminate 自旋；
    // 本用例未拉起 AICPU taskexception 监控，预置停止位避免 StopTaskexpService 空等 10s
    *static_cast<uint8_t*>(thread.GetLegacy()->GetDputagAddr()) = EXIT_SIGNAL;
    thread.GetLegacy()->taskExpStopped_ = true;
    MOCKER(aclrtDestroyStreamForce).stubs().with(mockcpp::any()).will(returnValue(ACL_SUCCESS));
    g_resetXpuCount = 0;
    MOCKER(HrtResetXpuDevice).stubs().will(invoke(StubResetXpuDevice));

    // teardown 未被短路：握手读到退出信号 → 流销毁 → 末次销毁走 XPU reset
    EXPECT_EQ(HCCL_SUCCESS, thread.GetLegacy()->DeInit());
    EXPECT_EQ(nullptr, thread.GetLegacy()->rtStream_);
    EXPECT_EQ(1u, g_resetXpuCount);
}

TEST_F(TestCpuThread, Ut_CpuThread_LaunchKernel_When_TaskServiceNull_Expect_Return_HCCL_E_INTERNAL)
{
    CpuThread thread;
    // 未 Init（taskService_ 为空），直接下发 kernel 应失败
    EXPECT_EQ(HCCL_E_INTERNAL, thread.GetLegacy()->LaunchKernel());
}

TEST_F(TestCpuThread, Ut_CpuThread_IsDeviceA5_When_A5Device_Expect_True)
{
    CpuThread thread;
    // 直接置 devType_（-fno-access-control 可访问私有成员），避免走完整 Init 收编三步
    thread.GetLegacy()->devType_ = DevType::DEV_TYPE_950;
    EXPECT_TRUE(thread.IsDeviceA5());
}

TEST_F(TestCpuThread, Ut_CpuThread_IsDeviceA5_When_A3Device_Expect_False)
{
    CpuThread thread;
    thread.GetLegacy()->devType_ = DevType::DEV_TYPE_910;
    EXPECT_FALSE(thread.IsDeviceA5());
}

TEST_F(TestCpuThread, Ut_CpuThread_EqualToOrGreaterThan950_When_A5Device_Expect_True)
{
    CpuThread thread;
    // 判定读取 Init 阶段缓存的设备类型（-fno-access-control 可访问私有成员）
    thread.isGe950_ = true;
    EXPECT_TRUE(thread.EqualToOrGreaterThan950());
}

TEST_F(TestCpuThread, Ut_CpuThread_EqualToOrGreaterThan950_When_A3Device_Expect_False)
{
    CpuThread thread;
    thread.isGe950_ = false;
    EXPECT_FALSE(thread.EqualToOrGreaterThan950());
}

TEST_F(TestCpuThread, Ut_CpuThread_LocalPlaneOps_Expect_Return_HCCL_E_NOT_SUPPORT)
{
    CpuThread thread;
    EXPECT_EQ(HCCL_E_NOT_SUPPORT, thread.LocalNotifyRecord(0U));
    EXPECT_EQ(HCCL_E_NOT_SUPPORT, thread.LocalNotifyWait(0U));
    EXPECT_EQ(HCCL_E_NOT_SUPPORT, thread.LocalNotifyRecord(static_cast<ThreadHandle>(0), 0U));
    EXPECT_EQ(HCCL_E_NOT_SUPPORT, thread.LocalNotifyWait(0U, 1000U));

    void* dst = reinterpret_cast<void*>(0x1000);
    const void* src = reinterpret_cast<const void*>(0x2000);
    EXPECT_EQ(HCCL_E_NOT_SUPPORT, thread.LocalCopy(dst, src, 1024));
    EXPECT_EQ(
        HCCL_E_NOT_SUPPORT,
        thread.LocalReduce(dst, src, 1024, HcommDataType::HCOMM_DATA_TYPE_INT32, HcommReduceOp::HCOMM_REDUCE_SUM));
}

// ---------------- Init 失败矩阵：逐个依赖返回失败并断言对应错误码 ----------------

TEST_F(TestCpuThread, Ut_CpuThread_Init_When_GetDeviceTypeFailed_Expect_E_RUNTIME)
{
    MockInitDeps(DevType::DEV_TYPE_950, InitFailPoint::kGetDeviceType);
    MOCKER(HrtSetXpuDevice).expects(never()); // 首个依赖即失败，未切入 dpu 域

    CpuThread thread;
    thread.GetLegacy()->SetTaskServiceArgs(Hccl::TaskServiceArgs{"testCommId", 0});
    EXPECT_EQ(HCCL_E_RUNTIME, thread.GetLegacy()->Init());
    EXPECT_FALSE(thread.GetLegacy()->IsKernelLaunched());
}

TEST_F(TestCpuThread, Ut_CpuThread_Init_When_LogicDevIdFailed_Expect_E_RUNTIME)
{
    MockInitDeps(DevType::DEV_TYPE_950, InitFailPoint::kLogicDevId);
    MOCKER(HrtSetXpuDevice).expects(never());

    CpuThread thread;
    thread.GetLegacy()->SetTaskServiceArgs(Hccl::TaskServiceArgs{"testCommId", 0});
    // InitShmem 第一步失败：DPUTAG / DPUTASKEXCEPTION 都未申请，无内存泄漏面
    EXPECT_EQ(HCCL_E_RUNTIME, thread.GetLegacy()->Init());
    EXPECT_EQ(nullptr, thread.GetLegacy()->GetDputagAddr());
}

TEST_F(TestCpuThread, Ut_CpuThread_Init_When_GetNpuCtxFailed_Expect_HCCL_E_INTERNAL)
{
    MockInitDeps(DevType::DEV_TYPE_950, InitFailPoint::kGetCurrentContextNpu);
    MOCKER(HrtSetXpuDevice).expects(never());

    CpuThread thread;
    thread.GetLegacy()->SetTaskServiceArgs(Hccl::TaskServiceArgs{"testCommId", 0});
    EXPECT_EQ(HCCL_E_INTERNAL, thread.GetLegacy()->Init());
    EXPECT_FALSE(thread.GetLegacy()->IsKernelLaunched());
}

TEST_F(TestCpuThread, Ut_CpuThread_Init_When_GetDpuCtxFailed_Expect_HCCL_E_INTERNAL)
{
    MockInitDeps(DevType::DEV_TYPE_950, InitFailPoint::kGetCurrentContextDpu);
    MOCKER(HrtSetXpuDevice).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER(HrtResetXpuDevice).expects(never()); // 失败半途未拉起，析构不 reset

    CpuThread thread;
    thread.GetLegacy()->SetTaskServiceArgs(Hccl::TaskServiceArgs{"testCommId", 0});
    // 已在 dpu 域内失败：由 CpuCtxRollback 守卫切回 npu ctx（aclrtSetCurrentContext 已桩成功）
    EXPECT_EQ(HCCL_E_INTERNAL, thread.GetLegacy()->Init());
    EXPECT_FALSE(thread.GetLegacy()->IsKernelLaunched());
}

TEST_F(TestCpuThread, Ut_CpuThread_Init_When_BinaryLoadFailed_Expect_OpenFileFailure)
{
    MockInitDeps(DevType::DEV_TYPE_950, InitFailPoint::kBinaryLoad);
    MOCKER(HrtSetXpuDevice).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));

    CpuThread thread;
    thread.GetLegacy()->SetTaskServiceArgs(Hccl::TaskServiceArgs{"testCommId", 0});
    EXPECT_EQ(HCCL_E_OPEN_FILE_FAILURE, thread.GetLegacy()->Init());
    EXPECT_FALSE(thread.GetLegacy()->IsKernelLaunched());
    EXPECT_EQ(nullptr, thread.GetStream()); // 未走到建流
}

TEST_F(TestCpuThread, Ut_CpuThread_Init_When_CreateStreamFailed_Expect_HCCL_E_INTERNAL)
{
    MockInitDeps(DevType::DEV_TYPE_950, InitFailPoint::kCreateStream);
    MOCKER(HrtSetXpuDevice).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));

    CpuThread thread;
    thread.GetLegacy()->SetTaskServiceArgs(Hccl::TaskServiceArgs{"testCommId", 0});
    EXPECT_EQ(HCCL_E_INTERNAL, thread.GetLegacy()->Init());
    EXPECT_FALSE(thread.GetLegacy()->IsKernelLaunched());
    EXPECT_EQ(nullptr, thread.GetStream());
}

TEST_F(TestCpuThread, Ut_CpuThread_Init_When_GetFunctionFailed_Expect_HCCL_E_INTERNAL)
{
    MockInitDeps(DevType::DEV_TYPE_950, InitFailPoint::kGetFunction);
    MOCKER(HrtSetXpuDevice).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));

    CpuThread thread;
    thread.GetLegacy()->SetTaskServiceArgs(Hccl::TaskServiceArgs{"testCommId", 0});
    EXPECT_EQ(HCCL_E_INTERNAL, thread.GetLegacy()->Init());
    EXPECT_FALSE(thread.GetLegacy()->IsKernelLaunched());
}

// 失败时「流已建、kernel 未下发」：DeInit 因 isKernelLaunched_ 为 false 整体短路，Stream 又不是
// stream owner，不显式回收则半拉起线程被回滚销毁后每次重试都漏一条 dpu 流
TEST_F(TestCpuThread, Ut_CpuThread_Init_When_GetFunctionFailedAfterStreamCreated_Expect_StreamRecycled)
{
    MockInitDeps(DevType::DEV_TYPE_950, InitFailPoint::kGetFunction, true);
    MOCKER(HrtSetXpuDevice).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    g_destroyStreamCount = 0;
    g_destroyedStreamMatched = 0;
    MOCKER(aclrtDestroyStreamForce).stubs().with(mockcpp::any()).will(invoke(StubDestroyStreamForce));

    CpuThread thread;
    thread.GetLegacy()->SetTaskServiceArgs(Hccl::TaskServiceArgs{"testCommId", 0});
    EXPECT_EQ(HCCL_E_INTERNAL, thread.GetLegacy()->Init());
    EXPECT_FALSE(thread.GetLegacy()->IsKernelLaunched());
    // 假流句柄确已建出（否则本用例无意义），且被失败出口按同一句柄回收、句柄已置空
    EXPECT_EQ(1u, g_destroyStreamCount);
    EXPECT_EQ(1u, g_destroyedStreamMatched);
    EXPECT_EQ(nullptr, thread.GetLegacy()->rtStream_);
    EXPECT_EQ(nullptr, thread.GetStream());
    // DeInit 在未拉起时早退，不得二次销毁同一条流
    EXPECT_EQ(HCCL_SUCCESS, thread.GetLegacy()->DeInit());
    EXPECT_EQ(1u, g_destroyStreamCount);
}

// ---------------- WaitKernelTerminate：判空 / 握手读写失败 / 回写握手 ----------------

TEST_F(TestCpuThread, Ut_CpuThread_WaitKernelTerminate_When_DputagPtrNull_Expect_HCCL_E_PTR)
{
    CpuThread thread;
    // InitShmem 未完成（dputagHostPtr_ 为空）：无从读写握手位，直接报指针错
    EXPECT_EQ(HCCL_E_PTR, thread.GetLegacy()->WaitKernelTerminate());
}

TEST_F(TestCpuThread, Ut_CpuThread_WaitKernelTerminate_When_AckAlreadySet_Expect_Success)
{
    // 已回写 3 时不得再写 2 覆盖退出信号
    g_signalBuf[0] = EXIT_SIGNAL;
    CpuThread thread;
    thread.GetLegacy()->dputagHostPtr_ = g_signalBuf;
    EXPECT_EQ(HCCL_SUCCESS, thread.GetLegacy()->WaitKernelTerminate());
    EXPECT_EQ(EXIT_SIGNAL, g_signalBuf[0]);
}

TEST_F(TestCpuThread, Ut_CpuThread_WaitKernelTerminate_When_PeerAck_Expect_Success)
{
    // 宿主原子写 2（DEVICE_SIGNAL_SECOND）后，观察线程原子回写 3，握手循环应正常退出
    g_signalBuf[0] = 0;
    std::atomic<bool> sawSecond{false};
    std::thread ackThread(WaitAndAckTerminateSignal, &sawSecond);

    CpuThread thread;
    thread.GetLegacy()->dputagHostPtr_ = g_signalBuf;
    EXPECT_EQ(HCCL_SUCCESS, thread.GetLegacy()->WaitKernelTerminate());
    ackThread.join();

    EXPECT_TRUE(sawSecond.load());
    EXPECT_EQ(EXIT_SIGNAL, g_signalBuf[0]); // dpu 线程已回写退出信号
}

// ---------------- StopTaskexpService：短路 / 握手读写失败 / 无回执超时 ----------------

TEST_F(TestCpuThread, Ut_CpuThread_StopTaskexpService_When_NoTaskExpMem_Expect_Success)
{
    CpuThread thread;
    auto* legacy = thread.GetLegacy();
    // kernel 已拉起但异常区未申请（910 无 taskexception）：无监控可停，不得空转握手
    legacy->isKernelLaunched_ = true;
    EXPECT_EQ(HCCL_SUCCESS, legacy->StopTaskexpService());
    legacy->isKernelLaunched_ = false;
}

TEST_F(TestCpuThread, Ut_CpuThread_StopTaskexpService_When_AlreadyStopped_Expect_Success)
{
    static uint8_t expBuf[8] = {0};
    expBuf[0] = 1; // 若真进入握手，1 不会被回写成 0，会走到 10s 超时并返回 E_TIMEOUT
    CpuThread thread;
    auto* legacy = thread.GetLegacy();
    legacy->taskExpStopped_ = true;
    legacy->isKernelLaunched_ = true;
    legacy->taskExpMem_ = expBuf;
    EXPECT_EQ(HCCL_SUCCESS, legacy->StopTaskexpService());
    legacy->isKernelLaunched_ = false;
}

TEST_F(TestCpuThread, Ut_CpuThread_StopTaskexpService_When_MemcpyFailed_Expect_HCCL_E_INTERNAL)
{
    MOCKER(memcpy_s).stubs().will(returnValue(1));

    static uint8_t expBuf[8] = {0};
    CpuThread thread;
    auto* legacy = thread.GetLegacy();
    legacy->isKernelLaunched_ = true;
    legacy->taskExpMem_ = expBuf;
    EXPECT_EQ(HCCL_E_INTERNAL, legacy->StopTaskexpService());
    legacy->isKernelLaunched_ = false; // 防析构路径再次进入握手
}

TEST_F(TestCpuThread, Ut_CpuThread_StopTaskexpService_When_NoResponse_Expect_E_TIMEOUT)
{
    static uint8_t expBuf[8] = {0}; // device 侧无人回写 0：吃满 10s 上限后返回超时
    CpuThread thread;
    auto* legacy = thread.GetLegacy();
    legacy->isKernelLaunched_ = true;
    legacy->taskExpMem_ = expBuf;
    EXPECT_EQ(HCCL_E_TIMEOUT, legacy->StopTaskexpService());
    legacy->isKernelLaunched_ = false;
}

// ---------------- DeInit：每一步失败都记首个错误码，且后续步骤必须走完 ----------------

TEST_F(TestCpuThread, Ut_CpuThread_DeInit_When_WaitTerminateFailed_Expect_HCCL_E_PTR)
{
    MOCKER(aclrtSetCurrentContext).stubs().with(mockcpp::any()).will(returnValue(ACL_SUCCESS));
    MOCKER(aclrtDestroyStreamForce).stubs().with(mockcpp::any()).will(returnValue(ACL_SUCCESS));
    MOCKER(HrtResetXpuDevice).stubs().will(returnValue(HCCL_SUCCESS));

    CpuThread thread;
    auto* legacy = thread.GetLegacy();
    legacy->isKernelLaunched_ = true; // dputagHostPtr_ 故意留空：握手前置校验失败
    legacy->rtStream_ = reinterpret_cast<rtStream_t>(0x1000);
    // 握手失败不提前返回：流销毁 / XPU 记账 / 上下文还原仍走完，返回首个错误码
    EXPECT_EQ(HCCL_E_PTR, legacy->DeInit());
    EXPECT_EQ(nullptr, legacy->rtStream_);
}

TEST_F(TestCpuThread, Ut_CpuThread_DeInit_When_SetDpuCtxFailed_Expect_Runtime_And_NoDestroyStream)
{
    g_setCtxCall = 0;
    g_setCtxFailAt = 1; // 第一次切换（切 dpu ctx）失败
    MOCKER(aclrtSetCurrentContext).stubs().will(invoke(StubSetCurrentContext));
    MOCKER(aclrtDestroyStreamForce).expects(never()); // 不在 dpu ctx 内：不得销毁流
    MOCKER(HrtResetXpuDevice).stubs().will(returnValue(HCCL_SUCCESS));

    CpuThread thread;
    auto* legacy = thread.GetLegacy();
    PrepareLaunchedState(legacy);
    EXPECT_EQ(HCCL_E_RUNTIME, legacy->DeInit());
}

TEST_F(TestCpuThread, Ut_CpuThread_DeInit_When_DestroyStreamFailed_Expect_Runtime)
{
    MOCKER(aclrtSetCurrentContext).stubs().with(mockcpp::any()).will(returnValue(ACL_SUCCESS));
    MOCKER(aclrtDestroyStreamForce).stubs().with(mockcpp::any()).will(returnValue(ACL_ERROR_INVALID_PARAM));
    MOCKER(HrtResetXpuDevice).stubs().will(returnValue(HCCL_SUCCESS));

    CpuThread thread;
    auto* legacy = thread.GetLegacy();
    PrepareLaunchedState(legacy);
    EXPECT_EQ(HCCL_E_RUNTIME, legacy->DeInit());
}

TEST_F(TestCpuThread, Ut_CpuThread_DeInit_When_ResetXpuFailed_Expect_Propagate)
{
    MOCKER(aclrtSetCurrentContext).stubs().with(mockcpp::any()).will(returnValue(ACL_SUCCESS));
    MOCKER(aclrtDestroyStreamForce).stubs().with(mockcpp::any()).will(returnValue(ACL_SUCCESS));
    MOCKER(HrtResetXpuDevice).stubs().will(returnValue(HCCL_E_RUNTIME));

    CpuThread thread;
    auto* legacy = thread.GetLegacy();
    PrepareLaunchedState(legacy);
    CpuThreadBase::commNum_ = 1;
    EXPECT_EQ(HCCL_E_RUNTIME, legacy->DeInit());
    EXPECT_EQ(0u, CpuThreadBase::commNum_);
}

TEST_F(TestCpuThread, Ut_CpuThread_DeInit_When_SetNpuCtxFailed_Expect_Runtime)
{
    g_setCtxCall = 0;
    g_setCtxFailAt = 2; // 第二次切换（切回 npu ctx）失败
    MOCKER(aclrtSetCurrentContext).stubs().will(invoke(StubSetCurrentContext));
    MOCKER(aclrtDestroyStreamForce).stubs().with(mockcpp::any()).will(returnValue(ACL_SUCCESS));
    MOCKER(HrtResetXpuDevice).stubs().will(returnValue(HCCL_SUCCESS));

    CpuThread thread;
    auto* legacy = thread.GetLegacy();
    PrepareLaunchedState(legacy);
    EXPECT_EQ(HCCL_E_RUNTIME, legacy->DeInit());
}

TEST_F(TestCpuThread, Ut_CpuThread_MiscAccessors_When_Normal_Expect_DefaultValues)
{
    CpuThread thread;
    EXPECT_EQ(nullptr, thread.GetStreamLitePtr());
    EXPECT_EQ(false, thread.GetMaster());
    thread.SetIsMaster(true);
    EXPECT_TRUE(thread.GetMaster());
    // dpu 流是进程内资源，不参与跨进程序列化，uniqueId 保持为空
    EXPECT_EQ("", thread.GetUniqueId());
    EXPECT_NO_THROW(thread.LaunchTask());
    EXPECT_NO_THROW(thread.TryLaunchTask());
}

TEST_F(TestCpuThread, Ut_CpuThread_SupplementNotify_When_AllocOrHostPtrFails_Expect_OuterFuncNameLog)
{
    CpuThread thread;
    thread.dpuTaskPipe_ = std::make_unique<CpuTaskPipe>();
    MOCKER_CPP(&CpuThreadBase::ResolveDeviceLogicId).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&DpuShmemMgr::Free).stubs();
    MOCKER_CPP(&DpuShmemMgr::Alloc).stubs().will(returnValue(HCCL_E_MEMORY));

    testing::internal::CaptureStdout();
    HcclResult allocFailRet = thread.SupplementNotify(4U);
    std::string allocFailOut = testing::internal::GetCapturedStdout();
    EXPECT_EQ(allocFailRet, HCCL_E_MEMORY);
    EXPECT_NE(allocFailOut.find("[SupplementNotify]call trace: hcclRet ->"), std::string::npos);
    EXPECT_EQ(allocFailOut.find("operator()"), std::string::npos);
    GlobalMockObject::verify();

    MOCKER_CPP(&CpuThreadBase::ResolveDeviceLogicId).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&DpuShmemMgr::Free).stubs();
    MOCKER_CPP(&DpuShmemMgr::Alloc).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&DpuShmemMgr::HostPtr).stubs().will(returnValue(static_cast<void*>(nullptr)));

    testing::internal::CaptureStdout();
    HcclResult nullPtrRet = thread.SupplementNotify(4U);
    std::string nullPtrOut = testing::internal::GetCapturedStdout();
    EXPECT_EQ(nullPtrRet, HCCL_E_PTR);
    EXPECT_NE(nullPtrOut.find("[SupplementNotify]errNo["), std::string::npos);
    EXPECT_EQ(nullPtrOut.find("operator()"), std::string::npos);
}

TEST_F(TestCpuThread, Ut_CpuThread_InitQueueMode_When_StepFails_Expect_OuterFuncNameLog)
{
    Hccl::TaskServiceArgs args{"testCommId", 0};

    {
        CpuThread thread;
        MOCKER(hrtGetDeviceType).stubs().will(returnValue(HCCL_E_RUNTIME));
        testing::internal::CaptureStdout();
        HcclResult ret = thread.InitQueueMode(args);
        std::string output = testing::internal::GetCapturedStdout();
        EXPECT_EQ(ret, HCCL_E_RUNTIME);
        EXPECT_NE(output.find("[InitQueueMode]call trace: hcclRet ->"), std::string::npos);
        EXPECT_EQ(output.find("operator()"), std::string::npos);
        GlobalMockObject::verify();
    }

    {
        CpuThread thread;
        MOCKER(hrtGetDeviceType).stubs().will(returnValue(HCCL_SUCCESS));
        MOCKER_CPP(&CpuThread::InitQueueShmem).stubs().will(returnValue(HCCL_E_MEMORY));
        testing::internal::CaptureStdout();
        HcclResult ret = thread.InitQueueMode(args);
        std::string output = testing::internal::GetCapturedStdout();
        EXPECT_EQ(ret, HCCL_E_MEMORY);
        EXPECT_NE(output.find("[InitQueueMode]call trace: hcclRet ->"), std::string::npos);
        EXPECT_EQ(output.find("operator()"), std::string::npos);
        GlobalMockObject::verify();
    }

    {
        CpuThread thread;
        MOCKER(hrtGetDeviceType).stubs().will(returnValue(HCCL_SUCCESS));
        MOCKER_CPP(&CpuThread::InitQueueShmem).stubs().will(returnValue(HCCL_SUCCESS));
        MOCKER_CPP(&CpuThread::InitNotifyShmem).stubs().will(returnValue(HCCL_E_MEMORY));
        testing::internal::CaptureStdout();
        HcclResult ret = thread.InitQueueMode(args);
        std::string output = testing::internal::GetCapturedStdout();
        EXPECT_EQ(ret, HCCL_E_MEMORY);
        EXPECT_NE(output.find("[InitQueueMode]call trace: hcclRet ->"), std::string::npos);
        EXPECT_EQ(output.find("operator()"), std::string::npos);
        GlobalMockObject::verify();
    }

    {
        CpuThread thread;
        MOCKER(hrtGetDeviceType).stubs().will(returnValue(HCCL_SUCCESS));
        MOCKER_CPP(&CpuThread::InitQueueShmem).stubs().will(returnValue(HCCL_SUCCESS));
        MOCKER_CPP(&CpuThread::InitNotifyShmem).stubs().will(returnValue(HCCL_SUCCESS));
        MOCKER_CPP(&CpuThread::CreateCpuTaskPipe).stubs().will(returnValue(HCCL_E_INTERNAL));
        testing::internal::CaptureStdout();
        HcclResult ret = thread.InitQueueMode(args);
        std::string output = testing::internal::GetCapturedStdout();
        EXPECT_EQ(ret, HCCL_E_INTERNAL);
        EXPECT_NE(output.find("[InitQueueMode]call trace: hcclRet ->"), std::string::npos);
        EXPECT_EQ(output.find("operator()"), std::string::npos);
        GlobalMockObject::verify();
    }
}

static void SetupSupplementNotifyMocks(void* notifyBuf)
{
    MOCKER_CPP(&CpuThreadBase::ResolveDeviceLogicId).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&DpuShmemMgr::Free).stubs();
    MOCKER_CPP(&DpuShmemMgr::Alloc).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&DpuShmemMgr::HostPtr).stubs().will(returnValue(notifyBuf));
}

TEST_F(TestCpuThread, Ut_CpuThread_SupplementNotify_When_MemsetFails_Expect_ReturnMemoryError)
{
    uint8_t dummyNotifyBuf[16]{};
    CpuThread thread;
    thread.dpuTaskPipe_ = std::make_unique<CpuTaskPipe>();

    SetupSupplementNotifyMocks(dummyNotifyBuf);
    // 桩日志自身依赖 DlogRecord→sal_memset→memset_s，mock memset_s 时须同步桩住 sal_memset 避免递归爆栈
    MOCKER(sal_memset).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER(memset_s).stubs().with(mockcpp::any()).will(returnValue(1));

    EXPECT_EQ(HCCL_E_MEMORY, thread.SupplementNotify(4));
    GlobalMockObject::verify();
    thread.dpuTaskPipe_.reset();
}

static uint32_t g_stdThrowInvoked = 0U;

static errno_t StubMemsetThrowStd(void* dest, size_t destMax, int c, size_t count)
{
    (void)dest;
    (void)destMax;
    (void)c;
    (void)count;
    ++g_stdThrowInvoked;
    throw std::runtime_error("ut memset std exception");
}

TEST_F(TestCpuThread, Ut_CpuThread_SupplementNotify_When_StdExceptionThrown_Expect_ReturnInternalError)
{
    uint8_t dummyNotifyBuf[16]{};
    CpuThread thread;
    thread.dpuTaskPipe_ = std::make_unique<CpuTaskPipe>();
    g_stdThrowInvoked = 0U;

    SetupSupplementNotifyMocks(dummyNotifyBuf);
    MOCKER(sal_memset).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER(memset_s).stubs().will(invoke(StubMemsetThrowStd));

    EXPECT_EQ(HCCL_E_INTERNAL, thread.SupplementNotify(4));
    EXPECT_EQ(1U, g_stdThrowInvoked);
    GlobalMockObject::verify();
    thread.dpuTaskPipe_.reset();
}

static uint32_t g_unknownThrowInvoked = 0U;

static errno_t StubMemsetThrowUnknown(void* dest, size_t destMax, int c, size_t count)
{
    (void)dest;
    (void)destMax;
    (void)c;
    (void)count;
    ++g_unknownThrowInvoked;
    throw 1;
}

TEST_F(TestCpuThread, Ut_CpuThread_SupplementNotify_When_UnknownExceptionThrown_Expect_ReturnInternalError)
{
    uint8_t dummyNotifyBuf[16]{};
    CpuThread thread;
    thread.dpuTaskPipe_ = std::make_unique<CpuTaskPipe>();
    g_unknownThrowInvoked = 0U;

    SetupSupplementNotifyMocks(dummyNotifyBuf);
    MOCKER(sal_memset).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER(memset_s).stubs().will(invoke(StubMemsetThrowUnknown));

    EXPECT_EQ(HCCL_E_INTERNAL, thread.SupplementNotify(4));
    EXPECT_EQ(1U, g_unknownThrowInvoked);
    GlobalMockObject::verify();
    thread.dpuTaskPipe_.reset();
}

TEST_F(TestCpuThread, Ut_CpuThread_SupplementNotify_When_Normal_Expect_ReturnSuccess)
{
    uint8_t dummyNotifyBuf[16]{};
    CpuThread thread;
    thread.dpuTaskPipe_ = std::make_unique<CpuTaskPipe>();

    SetupSupplementNotifyMocks(dummyNotifyBuf);
    MOCKER_CPP(&CpuThread::SupplementNotifyIds).stubs();

    EXPECT_EQ(HCCL_SUCCESS, thread.SupplementNotify(4));
    EXPECT_EQ(4U, thread.notifyNum_);
    GlobalMockObject::verify();
    thread.dpuTaskPipe_.reset();
}
