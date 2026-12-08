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
#include <vector>
#include <string>
#include <memory>
#include "hccl_comm_pub.h"
#define private public
#define protected public
#include "dpuTaskException.h"
#include "hcclCommTaskException.h"
#include "cpu_thread.h"
#include "cpu_task_pipe.h"
#undef private
#undef protected
#include "hccl_types.h"

using namespace hcomm;
using namespace hccl;

constexpr size_t DPU_EXP_MEM_SIZE = 20;
constexpr size_t DPU_ERRCODE_OFFSET = sizeof(uint8_t) + sizeof(uint16_t);
constexpr size_t DPU_OPINDEX_OFFSET = DPU_ERRCODE_OFFSET + sizeof(uint16_t);
constexpr size_t DPU_TASKID_OFFSET = DPU_OPINDEX_OFFSET + sizeof(uint32_t);
constexpr size_t DPU_STREAMID_OFFSET = DPU_TASKID_OFFSET + sizeof(uint32_t);

class DpuTaskExceptionTest : public testing::Test {
protected:
    void SetUp() override { CollCommMgr::GetInstance().allCollComms_.clear(); }
    void TearDown() override
    {
        CollCommMgr::GetInstance().allCollComms_.clear();
        GlobalMockObject::verify();
    }
};

TEST_F(DpuTaskExceptionTest, Ut_ProcessDpuException_When_DpuErrCodeZero_Expect_ReturnNotFound)
{
    const s32 testDeviceId = 0;
    rtExceptionInfo_t exceptionInfo{};
    exceptionInfo.deviceid = static_cast<uint32_t>(testDeviceId);
    TaskExceptionHost* host = TaskExceptionHost::GetInstance(testDeviceId);
    ASSERT_NE(host, nullptr);

    HcclResult ret = DpuTaskException::ProcessDpuException(&exceptionInfo, *host);
    EXPECT_EQ(ret, HCCL_E_NOT_FOUND);
}

TEST_F(DpuTaskExceptionTest, Ut_ProcessDpuException_When_DpuErrCodeNonZero_Expect_ReturnSuccess)
{
    const s32 testDeviceId = 7;
    const std::string testCommId = "dpuExpTestComm";
    rtExceptionInfo_t exceptionInfo{};
    exceptionInfo.deviceid = static_cast<uint32_t>(testDeviceId);
    TaskExceptionHost* host = TaskExceptionHost::GetInstance(testDeviceId);
    ASSERT_NE(host, nullptr);

    CollCommMgr::GetInstance().allCollComms_[testCommId] = nullptr;

    auto memBuf = std::make_shared<std::vector<uint8_t>>(DPU_EXP_MEM_SIZE, 0);
    uint16_t errCode = 1;
    memcpy(memBuf->data() + DPU_ERRCODE_OFFSET, &errCode, sizeof(uint16_t));

    MOCKER_CPP(&CollCommMgr::GetDpuDevId)
        .stubs()
        .with(mockcpp::any(), outBound(static_cast<uint32_t>(testDeviceId)))
        .will(returnValue(HCCL_SUCCESS));
    DpuTaskExpMemRef mockRef;
    mockRef.addr = memBuf->data();
    mockRef.keepAlive = memBuf;
    MOCKER_CPP(&CollCommMgr::GetDpuTaskExpMem)
        .stubs()
        .with(mockcpp::any(), outBound(mockRef))
        .will(returnValue(HCCL_SUCCESS));

    HcclResult ret = DpuTaskException::ProcessDpuException(&exceptionInfo, *host);
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

TEST_F(DpuTaskExceptionTest, Ut_ProcessDpuException_When_MemcpyFailed_Expect_ReturnInternal)
{
    const s32 testDeviceId = 5;
    const std::string testCommId = "dpuExpTestComm";
    rtExceptionInfo_t exceptionInfo{};
    exceptionInfo.deviceid = static_cast<uint32_t>(testDeviceId);
    TaskExceptionHost* host = TaskExceptionHost::GetInstance(testDeviceId);
    ASSERT_NE(host, nullptr);

    CollCommMgr::GetInstance().allCollComms_[testCommId] = nullptr;

    auto memBuf = std::make_shared<std::vector<uint8_t>>(DPU_EXP_MEM_SIZE, 0);

    MOCKER_CPP(&CollCommMgr::GetDpuDevId)
        .stubs()
        .with(mockcpp::any(), outBound(static_cast<uint32_t>(testDeviceId)))
        .will(returnValue(HCCL_SUCCESS));
    DpuTaskExpMemRef mockRef;
    mockRef.addr = memBuf->data();
    mockRef.keepAlive = memBuf;
    MOCKER_CPP(&CollCommMgr::GetDpuTaskExpMem)
        .stubs()
        .with(mockcpp::any(), outBound(mockRef))
        .will(returnValue(HCCL_SUCCESS));
    MOCKER(memcpy_s).stubs().will(returnValue(1));

    HcclResult ret = DpuTaskException::ProcessDpuException(&exceptionInfo, *host);
    EXPECT_EQ(ret, HCCL_E_INTERNAL);
}

namespace {
uint32_t g_memcpyCallCnt = 0;
uint32_t g_memcpyFailCall = 0;

errno_t MemcpyFailAtCall(void* dest, size_t destMax, const void* src, size_t count)
{
    ++g_memcpyCallCnt;
    if (g_memcpyCallCnt == g_memcpyFailCall) {
        return 1;
    }
    if (dest == nullptr || src == nullptr || count > destMax) {
        return 1;
    }
    memcpy(dest, src, count);
    return 0;
}

std::shared_ptr<std::vector<uint8_t>> MakeLegacyExceptionMem()
{
    auto memBuf = std::make_shared<std::vector<uint8_t>>(DPU_EXP_MEM_SIZE, 0);
    uint16_t errCode = 1;
    memcpy(memBuf->data() + DPU_ERRCODE_OFFSET, &errCode, sizeof(uint16_t));
    return memBuf;
}

void SetupLegacyExceptionMocks(uint32_t devId, const std::shared_ptr<std::vector<uint8_t>>& memBuf)
{
    MOCKER_CPP(&CollCommMgr::GetDpuDevId).stubs().with(mockcpp::any(), outBound(devId)).will(returnValue(HCCL_SUCCESS));
    DpuTaskExpMemRef mockRef;
    mockRef.addr = memBuf->data();
    mockRef.keepAlive = memBuf;
    MOCKER_CPP(&CollCommMgr::GetDpuTaskExpMem)
        .stubs()
        .with(mockcpp::any(), outBound(mockRef))
        .will(returnValue(HCCL_SUCCESS));
}
} // namespace

TEST_F(DpuTaskExceptionTest, Ut_GetLegacyExceptionInfo_When_OpIndexMemcpyFailed_Expect_ReturnInternal)
{
    const uint32_t testDeviceId = 6;
    const std::string testCommId = "dpuExpTestComm";
    rtExceptionInfo_t exceptionInfo{};
    exceptionInfo.deviceid = testDeviceId;

    auto memBuf = MakeLegacyExceptionMem();
    SetupLegacyExceptionMocks(testDeviceId, memBuf);

    g_memcpyCallCnt = 0;
    g_memcpyFailCall = 2;
    MOCKER(memcpy_s).stubs().will(invoke(MemcpyFailAtCall));

    DpuExceptionRecord record;
    hccl::DpuTaskExpMemRef expRef;
    EXPECT_EQ(DpuTaskException::GetLegacyExceptionInfo(&exceptionInfo, testCommId, record, expRef), HCCL_E_INTERNAL);
}

TEST_F(DpuTaskExceptionTest, Ut_GetLegacyExceptionInfo_When_TaskIdMemcpyFailed_Expect_ReturnInternal)
{
    const uint32_t testDeviceId = 6;
    const std::string testCommId = "dpuExpTestComm";
    rtExceptionInfo_t exceptionInfo{};
    exceptionInfo.deviceid = testDeviceId;

    auto memBuf = MakeLegacyExceptionMem();
    SetupLegacyExceptionMocks(testDeviceId, memBuf);

    g_memcpyCallCnt = 0;
    g_memcpyFailCall = 3;
    MOCKER(memcpy_s).stubs().will(invoke(MemcpyFailAtCall));

    DpuExceptionRecord record;
    hccl::DpuTaskExpMemRef expRef;
    EXPECT_EQ(DpuTaskException::GetLegacyExceptionInfo(&exceptionInfo, testCommId, record, expRef), HCCL_E_INTERNAL);
}

TEST_F(DpuTaskExceptionTest, Ut_GetLegacyExceptionInfo_When_StreamIdMemcpyFailed_Expect_ReturnInternal)
{
    const uint32_t testDeviceId = 6;
    const std::string testCommId = "dpuExpTestComm";
    rtExceptionInfo_t exceptionInfo{};
    exceptionInfo.deviceid = testDeviceId;

    auto memBuf = MakeLegacyExceptionMem();
    SetupLegacyExceptionMocks(testDeviceId, memBuf);

    g_memcpyCallCnt = 0;
    g_memcpyFailCall = 4;
    MOCKER(memcpy_s).stubs().will(invoke(MemcpyFailAtCall));

    DpuExceptionRecord record;
    hccl::DpuTaskExpMemRef expRef;
    EXPECT_EQ(DpuTaskException::GetLegacyExceptionInfo(&exceptionInfo, testCommId, record, expRef), HCCL_E_INTERNAL);
}

TEST_F(DpuTaskExceptionTest, Ut_GetLegacyExceptionInfo_When_MemcpySucceeds_Expect_RecordFilled)
{
    const uint32_t testDeviceId = 4;
    const std::string testCommId = "dpuExpTestComm";
    rtExceptionInfo_t exceptionInfo{};
    exceptionInfo.deviceid = testDeviceId;

    auto memBuf = MakeLegacyExceptionMem();
    const uint32_t opIndex = 0x11;
    const uint32_t taskId = 0x22;
    const uint32_t streamId = 0x33;
    memcpy(memBuf->data() + DPU_OPINDEX_OFFSET, &opIndex, sizeof(uint32_t));
    memcpy(memBuf->data() + DPU_TASKID_OFFSET, &taskId, sizeof(uint32_t));
    memcpy(memBuf->data() + DPU_STREAMID_OFFSET, &streamId, sizeof(uint32_t));
    SetupLegacyExceptionMocks(testDeviceId, memBuf);

    DpuExceptionRecord record;
    hccl::DpuTaskExpMemRef expRef;
    ASSERT_EQ(DpuTaskException::GetLegacyExceptionInfo(&exceptionInfo, testCommId, record, expRef), HCCL_SUCCESS);
    EXPECT_EQ(record.errCode, 1);
    EXPECT_EQ(record.opIndex, opIndex);
    EXPECT_EQ(record.taskId, taskId);
    EXPECT_EQ(record.streamId, streamId);
    EXPECT_FALSE(record.fromQueue);
    EXPECT_EQ(expRef.addr, memBuf->data());
}

TEST_F(DpuTaskExceptionTest, Ut_GetDpuExceptionInfo_When_NoDpuError_Expect_ReturnSuccess)
{
    rtExceptionInfo_t exceptionInfo{};
    DpuExceptionRecord record;
    std::string commId;
    hccl::DpuTaskExpMemRef expRef;
    std::shared_ptr<hccl::CpuThread> cpuThread;
    HcclResult ret = DpuTaskException::GetDpuExceptionInfo(&exceptionInfo, record, commId, expRef, cpuThread);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(record.errCode, 0);
    EXPECT_EQ(expRef.addr, nullptr);
    EXPECT_EQ(cpuThread, nullptr);
}

TEST_F(DpuTaskExceptionTest, Ut_ProcessDpuException_When_DpuCommExistsButErrCodeZero_Expect_ReturnNotFound)
{
    const s32 testDeviceId = 3;
    const std::string testCommId = "dpuExpTestComm";
    rtExceptionInfo_t exceptionInfo{};
    exceptionInfo.deviceid = static_cast<uint32_t>(testDeviceId);
    TaskExceptionHost* host = TaskExceptionHost::GetInstance(testDeviceId);
    ASSERT_NE(host, nullptr);

    CollCommMgr::GetInstance().allCollComms_[testCommId] = nullptr;

    auto memBuf = std::make_shared<std::vector<uint8_t>>(DPU_EXP_MEM_SIZE, 0);

    MOCKER_CPP(&CollCommMgr::GetDpuDevId)
        .stubs()
        .with(mockcpp::any(), outBound(static_cast<uint32_t>(testDeviceId)))
        .will(returnValue(HCCL_SUCCESS));
    DpuTaskExpMemRef mockRef;
    mockRef.addr = memBuf->data();
    mockRef.keepAlive = memBuf;
    MOCKER_CPP(&CollCommMgr::GetDpuTaskExpMem)
        .stubs()
        .with(mockcpp::any(), outBound(mockRef))
        .will(returnValue(HCCL_SUCCESS));

    HcclResult ret = DpuTaskException::ProcessDpuException(&exceptionInfo, *host);
    EXPECT_EQ(ret, HCCL_E_NOT_FOUND);
}

namespace {
std::shared_ptr<CpuThread> MakeQueueThreadWithException(uint32_t deviceId, std::vector<uint8_t>& cqMetaMem)
{
    auto thread = std::make_shared<CpuThread>();
    thread->dpuTaskPipe_ = std::make_unique<CpuTaskPipe>();
    CpuTaskPipe* pipe = thread->dpuTaskPipe_.get();
    pipe->layout_.cqMeta = reinterpret_cast<uint64_t>(cqMetaMem.data());
    pipe->inited_ = true;
    pipe->devId_ = deviceId;
    auto* meta = reinterpret_cast<DpuCqMeta*>(cqMetaMem.data());
    meta->errCode = 5;
    meta->errTaskId = 77;
    meta->errStreamId = 88;
    meta->errOpIndex = 99;
    return thread;
}
} // namespace

TEST_F(DpuTaskExceptionTest, Ut_GetQueueExceptionInfo_When_PipeHasFailure_Expect_Hit)
{
    const s32 testDeviceId = 9;
    std::vector<uint8_t> cqMetaMem(sizeof(DpuCqMeta), 0);
    std::shared_ptr<CpuThread> thread = MakeQueueThreadWithException(static_cast<uint32_t>(testDeviceId), cqMetaMem);
    MOCKER_CPP(&CollCommMgr::GetCpuThread)
        .stubs()
        .with(mockcpp::any(), outBound(thread))
        .will(returnValue(HCCL_SUCCESS));

    rtExceptionInfo_t exceptionInfo{};
    exceptionInfo.deviceid = static_cast<uint32_t>(testDeviceId);
    DpuExceptionRecord record{};
    std::shared_ptr<hccl::CpuThread> gotThread;
    HcclResult ret = DpuTaskException::GetQueueExceptionInfo(&exceptionInfo, "comm", record, gotThread);
    EXPECT_EQ(HCCL_SUCCESS, ret);
    EXPECT_EQ(5, record.errCode);
    EXPECT_EQ(77U, record.taskId);
    EXPECT_EQ(88U, record.streamId);
    EXPECT_EQ(99U, record.opIndex);
    EXPECT_TRUE(record.fromQueue);
}

TEST_F(DpuTaskExceptionTest, Ut_GetQueueExceptionInfo_When_DeviceIdMismatch_Expect_NotFound)
{
    const s32 testDeviceId = 9;
    std::vector<uint8_t> cqMetaMem(sizeof(DpuCqMeta), 0);
    // 留痕属于别的设备：不能认领，否则会把别的设备的失败挂到本通信域
    std::shared_ptr<CpuThread> thread
        = MakeQueueThreadWithException(static_cast<uint32_t>(testDeviceId + 1), cqMetaMem);
    MOCKER_CPP(&CollCommMgr::GetCpuThread)
        .stubs()
        .with(mockcpp::any(), outBound(thread))
        .will(returnValue(HCCL_SUCCESS));

    rtExceptionInfo_t exceptionInfo{};
    exceptionInfo.deviceid = static_cast<uint32_t>(testDeviceId);
    DpuExceptionRecord record{};
    std::shared_ptr<hccl::CpuThread> gotThread;
    EXPECT_EQ(HCCL_E_NOT_FOUND, DpuTaskException::GetQueueExceptionInfo(&exceptionInfo, "comm", record, gotThread));
}

TEST_F(DpuTaskExceptionTest, Ut_ClearDpuException_When_ReadAgain_Expect_NotFound)
{
    // 清零后二次读取必须返回 false：失败记录只一份，不清会让下一次回调重复上报同一次失败
    std::vector<uint8_t> cqMetaMem(sizeof(DpuCqMeta), 0);
    CpuTaskPipe pipe;
    pipe.layout_.cqMeta = reinterpret_cast<uint64_t>(cqMetaMem.data());
    pipe.inited_ = true;
    auto* meta = reinterpret_cast<DpuCqMeta*>(cqMetaMem.data());
    meta->errCode = 5;
    meta->errTaskId = 77;
    meta->errStreamId = 88;
    meta->errOpIndex = 99;

    uint32_t errCode = 0;
    uint32_t taskId = 0;
    uint32_t streamId = 0;
    uint32_t opIndex = 0;
    EXPECT_TRUE(pipe.GetDpuException(errCode, taskId, streamId, opIndex));
    pipe.ClearDpuException();
    EXPECT_FALSE(pipe.GetDpuException(errCode, taskId, streamId, opIndex));
}
