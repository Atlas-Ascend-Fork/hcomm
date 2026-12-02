/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// 设备侧线程边界 C API（thread.cc 的 CCL_KERNEL_AICPU 分支）直接用例。
// 与 hccl_utest_ccore_profiling 同范式：本目标定义 CCL_KERNEL_AICPU 并编入 thread.cc，
// AICPU 框架符号在此本地 stub，避免加载真实运行框架。

#include <gtest/gtest.h>
#include <mockcpp/mockcpp.hpp>
#include <memory>
#include <string>
#define private public
#define protected public
#include "comm_engine/thread/device/device_thread_pub.h"
#include "hcomm_res_entity_defs.h"
#include "aicpu_ts_thread.h"
#include "stream_lite.h"
#include "rtsq_a5.h"
#undef protected
#undef private

namespace aicpu {
void GetSqeId(const uint32_t num, uint32_t& start, uint32_t& end)
{
    start = 0x80000400U;
    end = start + num;
}
} // namespace aicpu

bool IsBatchLaunchMode() { return true; }
uint32_t GetSqFullTimeOut() { return 30U; }
HcclResult HandleDispatchAllStreams() { return HCCL_SUCCESS; }

class ThreadDeviceApiTest : public testing::Test {
protected:
    void TearDown() override
    {
        HcommThreadRegisterDestroyCallback(nullptr);
        GlobalMockObject::verify();
    }
};

// 仅用于验证 GetStreamLite/IsFakeDeviceRes/Destroy 的真实 device 分支
class FakeDeviceThread : public hccl::AicpuTsThread {
public:
    explicit FakeDeviceThread(void* streamLite) : hccl::AicpuTsThread(std::string()), streamLitePtr_(streamLite) {}
    void* GetStreamLitePtr() const override { return streamLitePtr_; }

private:
    void* streamLitePtr_;
};

// 参数校验（device 分支）：空指针/空句柄
// handle==0 经 GetThreadByHandle 校验返回 HCOMM_E_PARA；Destroy 的 handle==0 统一为 HCOMM_E_PARA；
// 出参为 null 经 CHK_PTR_NULL 返回 HCCL_E_PTR（==HCOMM_E_PTR）；UnwrapHandle/CreateAicpu 各自独立校验仍返回 HCOMM_E_PTR
TEST_F(ThreadDeviceApiTest, ParamChecks_NullArgs_Expect_ErrorCode)
{
    EXPECT_EQ(HcommThreadCreateAicpu(nullptr, 0, nullptr), static_cast<HcommResult>(HCOMM_E_PTR));
    EXPECT_EQ(HcommThreadCreateAicpu("t", 1, nullptr), static_cast<HcommResult>(HCOMM_E_PTR));
    ThreadHandle nullHandle = 0;
    EXPECT_EQ(HcommThreadUnwrapHandle(nullptr), HCOMM_E_PTR);
    EXPECT_EQ(HcommThreadUnwrapHandle(&nullHandle), HCOMM_E_PTR);
    void* streamLite = nullptr;
    EXPECT_EQ(HcommThreadGetStreamLite(0, &streamLite), static_cast<HcommResult>(HCOMM_E_PARA));
    EXPECT_EQ(HcommThreadGetStreamLite(0, nullptr), static_cast<HcommResult>(HCOMM_E_PTR));
    EXPECT_EQ(HcommThreadRegisterCacheCallback(0), static_cast<HcommResult>(HCOMM_E_PARA));
    EXPECT_EQ(HcommThreadDestroy(0), static_cast<HcommResult>(HCOMM_E_PARA));
    bool isFake = false;
    EXPECT_EQ(HcommThreadIsFakeDeviceRes(0, &isFake), static_cast<HcommResult>(HCOMM_E_PARA));
}

TEST_F(ThreadDeviceApiTest, UnwrappedEntityCanQueryRegisteredThreadStream)
{
    int streamToken = 0;
    void* expectedStream = &streamToken;
    hccl::AicpuTsThread mockTarget{std::string{}};
    MOCKER_CPP_VIRTUAL(mockTarget, &hccl::AicpuTsThread::Init).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP_VIRTUAL(mockTarget, &hccl::AicpuTsThread::GetStreamLitePtr).stubs().will(returnValue(expectedStream));
    ThreadHandle rawHandle = 0;
    ASSERT_EQ(HcommThreadCreateAicpu("ut", 2, &rawHandle), static_cast<HcommResult>(HCOMM_SUCCESS));
    HcommThreadEntity entity{};
    entity.abiHeader = {HCOMM_THREAD_ENTITY_VERSION, HCOMM_THREAD_ENTITY_MAGIC_WORD, sizeof(entity), 0};
    entity.compatThreadHandle = rawHandle;
    ThreadHandle handle = reinterpret_cast<ThreadHandle>(&entity);
    void* streamLite = nullptr;
    EXPECT_EQ(HcommThreadGetStreamLite(handle, &streamLite), static_cast<HcommResult>(HCOMM_E_NOT_FOUND));
    EXPECT_EQ(HcommThreadUnwrapHandle(&handle), static_cast<HcommResult>(HCOMM_SUCCESS));
    EXPECT_EQ(handle, rawHandle);
    EXPECT_EQ(HcommThreadGetStreamLite(handle, &streamLite), static_cast<HcommResult>(HCOMM_SUCCESS));
    EXPECT_EQ(streamLite, expectedStream);
    EXPECT_EQ(HcommThreadDestroy(rawHandle), static_cast<HcommResult>(HCOMM_SUCCESS));
}

// 未注册（伪造）句柄：GetStreamLite/IsFakeDeviceRes 经 GetThreadByHandle 未找到 → HCOMM_E_NOT_FOUND；
// Destroy 走 erase 未注册 → HCOMM_E_NOT_FOUND
TEST_F(ThreadDeviceApiTest, UnregisteredHandle_QueryNotFound_DestroyNotFound)
{
    FakeDeviceThread thread(reinterpret_cast<void*>(0x1234));
    ThreadHandle handle = reinterpret_cast<ThreadHandle>(&thread);

    HcommThreadEntity entity{};
    void* streamLite = nullptr;
    EXPECT_EQ(HcommThreadGetStreamLite(handle, &streamLite), static_cast<HcommResult>(HCOMM_E_NOT_FOUND));

    bool isFake = true;
    EXPECT_EQ(HcommThreadIsFakeDeviceRes(handle, &isFake), static_cast<HcommResult>(HCOMM_E_NOT_FOUND));

    EXPECT_EQ(HcommThreadDestroy(handle), static_cast<HcommResult>(HCOMM_E_NOT_FOUND));
    EXPECT_EQ(HcommThreadDestroy(handle), static_cast<HcommResult>(HCOMM_E_NOT_FOUND));
}

// 未注册句柄（FakeDeviceThread 不在 map）→ GetThreadByHandle 未找到 → HCOMM_E_NOT_FOUND
TEST_F(ThreadDeviceApiTest, GetStreamLite_UnregisteredHandle_Expect_NotFound)
{
    FakeDeviceThread thread(nullptr);
    ThreadHandle handle = reinterpret_cast<ThreadHandle>(&thread);
    void* streamLite = nullptr;
    EXPECT_EQ(HcommThreadGetStreamLite(handle, &streamLite), static_cast<HcommResult>(HCOMM_E_NOT_FOUND));
}

// 真实创建/销毁（依赖 AicpuTsThread 桩的 Init）：成功则句柄非空可销毁，失败不崩溃
TEST_F(ThreadDeviceApiTest, CreateAndDestroy)
{
    ThreadHandle handle = 0;
    HcommResult ret = HcommThreadCreateAicpu("ut_thread", 9, &handle);
    if (ret == HCOMM_SUCCESS) {
        EXPECT_NE(handle, 0u);
        EXPECT_EQ(HcommThreadDestroy(handle), static_cast<HcommResult>(HCOMM_SUCCESS));
    } else {
        EXPECT_EQ(handle, 0u);
    }
}

TEST_F(ThreadDeviceApiTest, UnwrappedEntityQueriesRegisteredThread)
{
    Hccl::StreamLite stream(126, 7, 0, 0);
    hccl::AicpuTsThread mockThread{std::string()};
    MOCKER_CPP_VIRTUAL(mockThread, &hccl::AicpuTsThread::Init).stubs().will(returnValue(HCCL_SUCCESS));
    void* expectedStream = &stream;
    MOCKER_CPP_VIRTUAL(mockThread, &hccl::AicpuTsThread::GetStreamLitePtr).stubs().will(returnValue(expectedStream));
    HcommThreadEntity entity{};
    entity.abiHeader = {HCOMM_THREAD_ENTITY_VERSION, HCOMM_THREAD_ENTITY_MAGIC_WORD, sizeof(HcommThreadEntity), 0};
    ThreadHandle entityHandle = reinterpret_cast<ThreadHandle>(&entity);
    ThreadHandle rawHandle = 0;
    ASSERT_EQ(HcommThreadCreateAicpu("t", 1, &rawHandle), HCOMM_SUCCESS);
    entity.compatThreadHandle = rawHandle;

    void* streamLite = nullptr;
    EXPECT_EQ(HcommThreadGetStreamLite(entityHandle, &streamLite), HCOMM_E_NOT_FOUND);
    ThreadHandle resolved = entityHandle;
    ASSERT_EQ(HcommThreadUnwrapHandle(&resolved), HCOMM_SUCCESS);
    EXPECT_EQ(resolved, rawHandle);
    EXPECT_EQ(HcommThreadGetStreamLite(resolved, &streamLite), HCOMM_SUCCESS);
    EXPECT_EQ(streamLite, expectedStream);
    EXPECT_EQ(HcommThreadGetStreamLite(rawHandle, &streamLite), HCOMM_SUCCESS);
    EXPECT_EQ(streamLite, expectedStream);
    EXPECT_EQ(HcommThreadGetStreamLite(1, &streamLite), HCOMM_E_NOT_FOUND);

    static ThreadHandle destroyedHandle = 0;
    destroyedHandle = 0;
    ASSERT_EQ(
        HcommThreadRegisterDestroyCallback(+[](ThreadHandle handle) {
            destroyedHandle = handle;
        }),
        HCOMM_SUCCESS);
    EXPECT_EQ(HcommThreadDestroy(entityHandle), HCOMM_E_NOT_FOUND);
    EXPECT_EQ(HcommThreadDestroy(rawHandle), HCOMM_SUCCESS);
    EXPECT_EQ(destroyedHandle, rawHandle);
    EXPECT_EQ(HcommThreadGetStreamLite(entityHandle, &streamLite), HCOMM_E_NOT_FOUND);
    EXPECT_EQ(HcommThreadGetStreamLite(rawHandle, &streamLite), HCOMM_E_NOT_FOUND);
    // Entity 仍存活但对应线程已销毁，解包后仍须由 raw 注册表拒绝查询。
    resolved = entityHandle;
    ASSERT_EQ(HcommThreadUnwrapHandle(&resolved), HCOMM_SUCCESS);
    EXPECT_EQ(HcommThreadGetStreamLite(resolved, &streamLite), HCOMM_E_NOT_FOUND);
    EXPECT_EQ(HcommThreadDestroy(rawHandle), HCOMM_E_NOT_FOUND);
}

TEST_F(ThreadDeviceApiTest, UnwrapRejectsInvalidAndUninitializedEntity)
{
    HcommThreadEntity entity{};
    entity.abiHeader = {HCOMM_THREAD_ENTITY_VERSION, HCOMM_THREAD_ENTITY_MAGIC_WORD, sizeof(HcommThreadEntity), 0};
    ThreadHandle handle = reinterpret_cast<ThreadHandle>(&entity);
    EXPECT_EQ(HcommThreadUnwrapHandle(&handle), HCOMM_E_INTERNAL);
    entity.abiHeader.version = HCOMM_THREAD_ENTITY_VERSION + 1;
    EXPECT_EQ(HcommThreadUnwrapHandle(&handle), HCOMM_E_PARA);
    entity.abiHeader.version = HCOMM_THREAD_ENTITY_VERSION;
    entity.abiHeader.size = sizeof(HcommThreadEntity) - 1;
    EXPECT_EQ(HcommThreadUnwrapHandle(&handle), HCOMM_E_PARA);
}

TEST_F(ThreadDeviceApiTest, GeFakeRawHandleSurvivesUnwrap)
{
    hccl::AicpuTsThread mockThread{std::string()};
    MOCKER_CPP_VIRTUAL(mockThread, &hccl::AicpuTsThread::Init)
        .stubs()
        .will(invoke(+[](hccl::AicpuTsThread* thread) -> HcclResult {
            thread->SetFakeDeviceRes();
            return HCCL_SUCCESS;
        }));
    ThreadHandle rawHandle = 0;
    ASSERT_EQ(HcommThreadCreateAicpu("t", 1, &rawHandle), HCOMM_SUCCESS);
    ThreadHandle resolved = rawHandle;
    ASSERT_EQ(HcommThreadUnwrapHandle(&resolved), HCOMM_SUCCESS);
    EXPECT_EQ(resolved, rawHandle);
    bool isFake = false;
    EXPECT_EQ(HcommThreadIsFakeDeviceRes(resolved, &isFake), HCOMM_SUCCESS);
    EXPECT_TRUE(isFake);
    EXPECT_EQ(HcommThreadDestroy(resolved), HCOMM_SUCCESS);
}

// 未注册（伪造）句柄：GetThreadByHandle 未找到 → HCOMM_E_NOT_FOUND
TEST_F(ThreadDeviceApiTest, RegisterCacheCallback_UnregisteredHandle_Expect_NotFound)
{
    auto stream = std::make_unique<Hccl::StreamLite>(126, 7, 0, 0);
    FakeDeviceThread thread(reinterpret_cast<void*>(stream.get()));
    ThreadHandle handle = reinterpret_cast<ThreadHandle>(&thread);
    EXPECT_EQ(HcommThreadRegisterCacheCallback(handle), static_cast<HcommResult>(HCOMM_E_NOT_FOUND));
}

// 未注册句柄（FakeDeviceThread 不在 map）→ GetThreadByHandle 未找到 → HCOMM_E_NOT_FOUND
TEST_F(ThreadDeviceApiTest, RegisterCacheCallback_NullStream_Expect_NotFound)
{
    FakeDeviceThread thread(nullptr);
    ThreadHandle handle = reinterpret_cast<ThreadHandle>(&thread);
    EXPECT_EQ(HcommThreadRegisterCacheCallback(handle), static_cast<HcommResult>(HCOMM_E_NOT_FOUND));
}

// HcommThreadSetStatus 参数校验：未注册句柄 → GetThreadByHandle 未找到 → HCOMM_E_NOT_FOUND
TEST_F(ThreadDeviceApiTest, SetStatus_UnregisteredHandle_Expect_NotFound)
{
    FakeDeviceThread thread(reinterpret_cast<void*>(0x1234));
    ThreadHandle handle = reinterpret_cast<ThreadHandle>(&thread);
    EXPECT_EQ(
        HcommThreadSetStatus(handle, ThreadStatus::THREAD_EXCEPTION), static_cast<HcommResult>(HCOMM_E_NOT_FOUND));
}

// HcommThreadSetStatus 成功路径：注册线程后置 THREAD_EXCEPTION → HCOMM_SUCCESS 且状态写入生效
TEST_F(ThreadDeviceApiTest, SetStatus_RegisteredHandle_Expect_SuccessAndStateSet)
{
    hccl::AicpuTsThread mockThread{std::string()};
    MOCKER_CPP_VIRTUAL(mockThread, &hccl::AicpuTsThread::Init).stubs().will(returnValue(HCCL_SUCCESS));
    ThreadHandle handle = 0;
    ASSERT_EQ(HcommThreadCreateAicpu("t", 1, &handle), static_cast<HcommResult>(HCOMM_SUCCESS));
    EXPECT_EQ(HcommThreadSetStatus(handle, ThreadStatus::THREAD_EXCEPTION), static_cast<HcommResult>(HCOMM_SUCCESS));
    // handle 是 HcommThreadCreateAicpu 返回的裸 AicpuTsThread*，验证状态真正写入
    EXPECT_TRUE(reinterpret_cast<hccl::AicpuTsThread*>(handle)->IsExceptionState());
    EXPECT_EQ(HcommThreadDestroy(handle), static_cast<HcommResult>(HCOMM_SUCCESS));
}

// HcommThreadSetNsStatus 参数校验：句柄为 0 → HCOMM_E_PARA
TEST_F(ThreadDeviceApiTest, SetNsStatus_ZeroHandle_Expect_ParaError)
{
    EXPECT_EQ(HcommThreadSetNsStatus(0, HCOMM_THREAD_STATUS_SUSPENDING), static_cast<HcommResult>(HCOMM_E_PARA));
}

// HcommThreadSetNsStatus 成功路径：屏障 + volatile 写入后状态可读回，且可在 READY/SUSPENDING 间往返
TEST_F(ThreadDeviceApiTest, SetNsStatus_ValidEntity_Expect_SuccessAndStatusWritten)
{
    MOCKER(hrtGetDeviceType).stubs().with(outBound(DevType::DEV_TYPE_950)).will(returnValue(HCCL_SUCCESS));
    HcommThreadEntity entity{};
    const ThreadHandle entityHandle = reinterpret_cast<ThreadHandle>(&entity);
    EXPECT_EQ(entity.status, HCOMM_THREAD_STATUS_READY);
    EXPECT_EQ(
        HcommThreadSetNsStatus(entityHandle, HCOMM_THREAD_STATUS_SUSPENDING), static_cast<HcommResult>(HCOMM_SUCCESS));
    EXPECT_EQ(entity.status, HCOMM_THREAD_STATUS_SUSPENDING);
    EXPECT_EQ(HcommThreadSetNsStatus(entityHandle, HCOMM_THREAD_STATUS_READY), static_cast<HcommResult>(HCOMM_SUCCESS));
    EXPECT_EQ(entity.status, HCOMM_THREAD_STATUS_READY);
}

// HcommThreadSetNsStatus 非 950 系：不写状态位，直接返回不支持
TEST_F(ThreadDeviceApiTest, SetNsStatus_NotGe950_Expect_NotSupportAndStatusUnchanged)
{
    MOCKER(hrtGetDeviceType).stubs().with(outBound(DevType::DEV_TYPE_910_93)).will(returnValue(HCCL_SUCCESS));
    HcommThreadEntity entity{};
    entity.status = HCOMM_THREAD_STATUS_SUSPENDING;
    const ThreadHandle entityHandle = reinterpret_cast<ThreadHandle>(&entity);

    EXPECT_EQ(
        HcommThreadSetNsStatus(entityHandle, HCOMM_THREAD_STATUS_READY), static_cast<HcommResult>(HCOMM_E_NOT_SUPPORT));
    EXPECT_EQ(entity.status, HCOMM_THREAD_STATUS_SUSPENDING);
}

// HcommThreadReset 参数校验：句柄为 0 → HCOMM_E_PARA；空 sqContextAddr → HCOMM_E_PTR（先于线程查找）
TEST_F(ThreadDeviceApiTest, EntityReset_ZeroHandleOrNullSqContext_Expect_ParaOrPtrError)
{
    MOCKER(hrtGetDeviceType).stubs().with(outBound(DevType::DEV_TYPE_950)).will(returnValue(HCCL_SUCCESS));
    EXPECT_EQ(HcommThreadReset(0), static_cast<HcommResult>(HCOMM_E_PARA));
    HcommThreadEntity entity{};
    EXPECT_EQ(HcommThreadReset(reinterpret_cast<ThreadHandle>(&entity)), static_cast<HcommResult>(HCOMM_E_PTR));
}

// HcommThreadReset 非 950 系直接报不支持：不清账、不查线程（句柄未注册也不报 NOT_FOUND）、不改状态位
TEST_F(ThreadDeviceApiTest, EntityReset_NotGe950_Expect_NotSupportAndUntouched)
{
    MOCKER(hrtGetDeviceType).stubs().with(outBound(DevType::DEV_TYPE_910_93)).will(returnValue(HCCL_SUCCESS));
    HcommThreadSqContext sq{};
    sq.contextInfo.rtsqContext.pendingSqeCnt = 5U;
    sq.contextInfo.rtsqContext.taskId = 5U;
    sq.contextInfo.rtsqContext.taskIdEnd = 8U;
    HcommThreadEntity entity{};
    entity.compatThreadHandle = static_cast<ThreadHandle>(0x1234U);
    entity.sqContextAddr = &sq;
    entity.status = HCOMM_THREAD_STATUS_SUSPENDING;
    const ThreadHandle entityHandle = reinterpret_cast<ThreadHandle>(&entity);

    EXPECT_EQ(HcommThreadReset(entityHandle), static_cast<HcommResult>(HCOMM_E_NOT_SUPPORT));
    EXPECT_EQ(sq.contextInfo.rtsqContext.pendingSqeCnt, 5U);
    EXPECT_EQ(sq.contextInfo.rtsqContext.taskId, 5U);
    EXPECT_EQ(sq.contextInfo.rtsqContext.taskIdEnd, 8U);
    EXPECT_EQ(entity.status, HCOMM_THREAD_STATUS_SUSPENDING);
}

// HcommThreadReset 清账先于线程查找：句柄未注册 → HCOMM_E_NOT_FOUND，旧账本已丢弃且状态保持挂起
TEST_F(ThreadDeviceApiTest, EntityReset_UnregisteredHandle_Expect_NotFoundAndLedgerNotReady)
{
    MOCKER(hrtGetDeviceType).stubs().with(outBound(DevType::DEV_TYPE_950)).will(returnValue(HCCL_SUCCESS));
    HcommThreadSqContext sq{};
    sq.contextInfo.rtsqContext.pendingSqeCnt = 5U;
    sq.contextInfo.rtsqContext.taskId = 5U;
    sq.contextInfo.rtsqContext.taskIdEnd = 8U;
    HcommThreadEntity entity{};
    entity.compatThreadHandle = static_cast<ThreadHandle>(0x1234U);
    entity.sqContextAddr = &sq;
    entity.status = HCOMM_THREAD_STATUS_SUSPENDING;
    const ThreadHandle entityHandle = reinterpret_cast<ThreadHandle>(&entity);

    EXPECT_EQ(HcommThreadReset(entityHandle), static_cast<HcommResult>(HCOMM_E_NOT_FOUND));
    EXPECT_EQ(sq.contextInfo.rtsqContext.pendingSqeCnt, 0U);
    EXPECT_EQ(sq.contextInfo.rtsqContext.taskId, 0U);
    EXPECT_EQ(sq.contextInfo.rtsqContext.taskIdEnd, 0U);
    EXPECT_EQ(entity.status, HCOMM_THREAD_STATUS_SUSPENDING);
}

// HcommThreadReset 成功路径：旧代账本清零 → RTSQ 原位 Reset(true) → Fill 重发布 → 置 READY
TEST_F(ThreadDeviceApiTest, EntityReset_RegisteredHandle_Expect_SuccessAndLedgerRepublishedAndReady)
{
    MOCKER(hrtGetDeviceType).stubs().with(outBound(DevType::DEV_TYPE_950)).will(returnValue(HCCL_SUCCESS));
    Hccl::StreamLite stream(126, 7, 0, 0);
    hccl::AicpuTsThread mockThread{std::string()};
    MOCKER_CPP_VIRTUAL(mockThread, &hccl::AicpuTsThread::Init).stubs().will(returnValue(HCCL_SUCCESS));
    void* expectedStream = &stream;
    MOCKER_CPP_VIRTUAL(mockThread, &hccl::AicpuTsThread::GetStreamLitePtr).stubs().will(returnValue(expectedStream));
    ThreadHandle handle = 0;
    ASSERT_EQ(HcommThreadCreateAicpu("t", 1, &handle), HCOMM_SUCCESS);
    HcommThreadSqContext sq{};
    sq.contextInfo.rtsqContext.pendingSqeCnt = 5U;
    sq.contextInfo.rtsqContext.taskId = 5U;
    sq.contextInfo.rtsqContext.taskIdEnd = 8U;
    HcommThreadEntity entity{};
    entity.compatThreadHandle = handle;
    entity.sqContextAddr = &sq;
    entity.status = HCOMM_THREAD_STATUS_SUSPENDING;
    const ThreadHandle entityHandle = reinterpret_cast<ThreadHandle>(&entity);

    EXPECT_EQ(HcommThreadReset(entityHandle), HCOMM_SUCCESS);
    EXPECT_EQ(sq.contextInfo.rtsqContext.pendingSqeCnt, 0U);
    // Fill 重发布：清零后的账本按 RTSQ 当前 taskId 区间重新发布，而非保持清零态
    void* streamLite = nullptr;
    ASSERT_EQ(HcommThreadGetStreamLite(handle, &streamLite), HCOMM_SUCCESS);
    auto* rtsq = static_cast<Hccl::StreamLite*>(streamLite)->GetRtsq();
    ASSERT_NE(rtsq, nullptr);
    EXPECT_EQ(sq.contextInfo.rtsqContext.taskId, rtsq->GetTaskId());
    EXPECT_EQ(sq.contextInfo.rtsqContext.taskIdEnd, rtsq->GetTaskIdEnd());
    EXPECT_LT(sq.contextInfo.rtsqContext.taskId, sq.contextInfo.rtsqContext.taskIdEnd);
    EXPECT_EQ(entity.status, HCOMM_THREAD_STATUS_READY);
    EXPECT_EQ(HcommThreadDestroy(handle), HCOMM_SUCCESS);
}
