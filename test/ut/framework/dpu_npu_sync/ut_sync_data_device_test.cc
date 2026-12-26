/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../communicator/hccl_api_base_test.h"
#include "aicpu_ts_sync_data_c_adpt.h"

#include <chrono>
#include <thread>
#include "thread.h"
#include "aicpu_ts_thread.h"
#include "thread_entity_test_utils.h"

using namespace hccl;

constexpr size_t SHMEM_SIZE_BYTE = 512;
constexpr size_t MSG_TAG_SIZE_BYTE = 256;
constexpr uint32_t TIMEOUT_SIZE_BYTE = 4;      // timeout字段长度(字节)
constexpr uint32_t CTRL_HDR_DATA_SIZE_LEN = 8; // data size字段长度(字节)

// 测试替身：HcommThreadSynchronize 现依据线程自身缓存的设备类型（EqualToOrGreaterThan950）判定分支，
// 这里固定返回 A5/A6 语义，避免依赖未 Init 线程的 devType_ 或全局 hrtGetDeviceType 桩。
class FakeA5AicpuTsThread : public hccl::AicpuTsThread {
public:
    FakeA5AicpuTsThread() : hccl::AicpuTsThread(std::string()) { isGe950_ = true; }
    ~FakeA5AicpuTsThread() override = default;
    bool IsDeviceA5() const override { return true; }
};

class SyncDataDeviceTest : public BaseInit {
public:
    void SetUp() override { BaseInit::SetUp(); }
    void TearDown() override
    {
        BaseInit::TearDown();
        GlobalMockObject::verify();
    }

#pragma pack(push)
#pragma pack(1)
    struct MsgHeader {
        uint8_t flag;
        char msgTag[MSG_TAG_SIZE_BYTE];
        uint32_t msgId;
        uint32_t timeout;
    };
#pragma pack(pop)

protected:
    // 分配并清零一块模拟设备共享内存
    static void* AllocZeroedShmem()
    {
        void* devShmem = malloc(SHMEM_SIZE_BYTE);
        memset_s(devShmem, SHMEM_SIZE_BYTE, 0, SHMEM_SIZE_BYTE);
        return devShmem;
    }

    // 模拟 DPU kernel：向共享内存写入数据、msgTag、msgId 并置位 flag
    static void
    WriteDpuMsg(void* devShmem, const char* dpuData, size_t dpuDataSizeByte, uint32_t dpuMsgId, uint32_t timeout = 0)
    {
        MsgHeader* structedDevShmem = reinterpret_cast<MsgHeader*>(devShmem);
        strcpy_s(reinterpret_cast<char*>(structedDevShmem) + sizeof(MsgHeader), dpuDataSizeByte, dpuData);
        strcpy_s(structedDevShmem->msgTag, MSG_TAG_SIZE_BYTE, "DPU Msg");
        structedDevShmem->msgId = dpuMsgId;
        structedDevShmem->timeout = timeout;
        structedDevShmem->flag = 1;
        printf("Dpu Kernel End.\n");
    }
};

TEST_F(SyncDataDeviceTest, ut_HcommSendRequest_When_Normal_Expect_ReturnIsHCCL_SUCCESS_And_MemoryIsCorrect)
{
    void* devShmem = malloc(SHMEM_SIZE_BYTE);

    MsgHandle handle = reinterpret_cast<MsgHandle>(devShmem);
    const char msgTag[MSG_TAG_SIZE_BYTE] = "Hello HCCL";
    const char data[] = "Open Source is Good.";
    const size_t dataSizeByte = sizeof(data);
    uint32_t outMsgId = 0;
    int32_t ret = HCCL_E_RESERVED;

    ret = HcommSendRequest(handle, msgTag, data, dataSizeByte, &outMsgId);

    EXPECT_EQ(ret, HCCL_SUCCESS);

    MsgHeader* structedDevShmem = static_cast<MsgHeader*>(devShmem);

    printf(
        "Simulated Device Shared Mem: [ %u | %s | %u | %s ]\n", structedDevShmem->flag, structedDevShmem->msgTag,
        structedDevShmem->msgId, static_cast<char*>(devShmem) + sizeof(MsgHeader));

    EXPECT_EQ(structedDevShmem->flag, 1);
    EXPECT_STREQ(structedDevShmem->msgTag, msgTag);
    EXPECT_EQ(structedDevShmem->msgId, outMsgId);
    EXPECT_STREQ(static_cast<char*>(devShmem) + sizeof(MsgHeader) + CTRL_HDR_DATA_SIZE_LEN, data);

    free(devShmem);
    devShmem = nullptr;
}

TEST_F(SyncDataDeviceTest, ut_HcommSendRequest_When_HandleIsNull_Expect_ReturnIsHCCL_E_PTR)
{
    void* devShmem = nullptr;

    MsgHandle handle = reinterpret_cast<MsgHandle>(devShmem);
    const char msgTag[MSG_TAG_SIZE_BYTE] = "Hello HCCL";
    const char data[] = "Open Source is Good.";
    const size_t dataSizeByte = sizeof(data);
    uint32_t outMsgId = 0;
    int32_t ret = HCCL_E_RESERVED;

    ret = HcommSendRequest(handle, msgTag, data, dataSizeByte, &outMsgId);

    EXPECT_EQ(ret, HCCL_E_PTR);
}

TEST_F(SyncDataDeviceTest, ut_HcommSendRequest_When_MsgIdIsNull_Expect_ReturnIsHCCL_E_PTR)
{
    void* devShmem = AllocZeroedShmem();
    MsgHandle handle = reinterpret_cast<MsgHandle>(devShmem);
    const char msgTag[MSG_TAG_SIZE_BYTE] = "Hello HCCL";
    const char data[] = "Open Source is Good.";

    int32_t ret = HcommSendRequest(handle, msgTag, data, sizeof(data), nullptr);

    EXPECT_EQ(ret, HCCL_E_PTR);
    EXPECT_EQ(static_cast<MsgHeader*>(devShmem)->flag, 0);

    free(devShmem);
    devShmem = nullptr;
}

TEST_F(SyncDataDeviceTest, ut_HcommSendRequest_When_MsgTagLengthIs256_Expect_ReturnIsHCCL_E_PARA)
{
    void* devShmem = AllocZeroedShmem();

    MsgHandle handle = reinterpret_cast<MsgHandle>(devShmem);
    char msgTag[MSG_TAG_SIZE_BYTE + 1] = {};
    memset_s(msgTag, sizeof(msgTag), 'A', MSG_TAG_SIZE_BYTE);
    const char data[] = "Open Source is Good.";
    const size_t dataSizeByte = sizeof(data);
    uint32_t outMsgId = 0;

    int32_t ret = HcommSendRequest(handle, msgTag, data, dataSizeByte, &outMsgId);

    EXPECT_EQ(ret, HCCL_E_PARA);
    EXPECT_EQ(static_cast<MsgHeader*>(devShmem)->flag, 0);

    free(devShmem);
    devShmem = nullptr;
}

TEST_F(SyncDataDeviceTest, ut_HcommSendRequest_When_MsgTagLengthIs255_Expect_ReturnIsHCCL_SUCCESS_And_NullTerminated)
{
    void* devShmem = AllocZeroedShmem();

    MsgHandle handle = reinterpret_cast<MsgHandle>(devShmem);
    char msgTag[MSG_TAG_SIZE_BYTE] = {};
    memset_s(msgTag, sizeof(msgTag), 'A', MSG_TAG_SIZE_BYTE - 1);
    const char data[] = "Open Source is Good.";
    const size_t dataSizeByte = sizeof(data);
    uint32_t outMsgId = 0;

    int32_t ret = HcommSendRequest(handle, msgTag, data, dataSizeByte, &outMsgId);

    EXPECT_EQ(ret, HCCL_SUCCESS);
    MsgHeader* structedDevShmem = static_cast<MsgHeader*>(devShmem);
    EXPECT_EQ(structedDevShmem->flag, 1);
    EXPECT_EQ(structedDevShmem->msgTag[MSG_TAG_SIZE_BYTE - 2], 'A');
    EXPECT_EQ(structedDevShmem->msgTag[MSG_TAG_SIZE_BYTE - 1], '\0');
    EXPECT_EQ(structedDevShmem->msgId, outMsgId);
    EXPECT_STREQ(static_cast<char*>(devShmem) + sizeof(MsgHeader) + CTRL_HDR_DATA_SIZE_LEN, data);

    free(devShmem);
    devShmem = nullptr;
}

TEST_F(SyncDataDeviceTest, ut_HcommWaitResponse_When_Normal_Expect_ReturnIsHCCL_SUCCESS_And_ResultIsCorrect)
{
    void* devShmem = AllocZeroedShmem();

    const char dpuData[] = "Open Source is Good.";
    const size_t dpuDataSizeByte = sizeof(dpuData);
    const uint32_t dpuMsgId = 1145;

    std::thread dpuKernel([=]() {
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
        WriteDpuMsg(devShmem, dpuData, dpuDataSizeByte, dpuMsgId);
    });

    MsgHandle handle = reinterpret_cast<MsgHandle>(devShmem);
    char dst[SHMEM_SIZE_BYTE] = "";
    uint32_t outMsgId = 0;
    int32_t ret = HCCL_E_RESERVED;

    ret = HcommWaitResponse(handle, dst, dpuDataSizeByte, &outMsgId);

    EXPECT_EQ(ret, HCCL_SUCCESS);

    printf("dst: %s\n", dst);

    EXPECT_STREQ(dst, dpuData);
    EXPECT_EQ(outMsgId, dpuMsgId);
    EXPECT_EQ(static_cast<MsgHeader*>(devShmem)->flag, 0); // flag is resetted to 0

    dpuKernel.join();

    free(devShmem);
    devShmem = nullptr;
}

TEST_F(SyncDataDeviceTest, ut_HcommThreadSynchronize_When_ThreadIsValid_Expect_ReturnIsHCCL_SUCCESS)
{
    hccl::AicpuTsThread* aicpuTsThreadPtr = new (std::nothrow) FakeA5AicpuTsThread();
    ASSERT_NE(aicpuTsThreadPtr, nullptr);

    // head==tail：进入 A5 轮询分支后首轮即退出
    MOCKER_CPP(&hccl::AicpuTsThread::GetSqHeadAndTail, HcclResult(hccl::AicpuTsThread::*)(uint32_t&, uint32_t&) const)
        .expects(once())
        .will(invoke(+[](hccl::AicpuTsThread*, uint32_t& sqHead, uint32_t& sqTail) -> HcclResult {
            sqHead = 0;
            sqTail = 0;
            return HCCL_SUCCESS;
        }));

    HcommThreadEntity entity = MakeTestThreadEntity(*aicpuTsThreadPtr);
    ThreadHandle thread = reinterpret_cast<ThreadHandle>(&entity);
    int32_t ret = HcommThreadSynchronize(thread);

    EXPECT_EQ(ret, HCCL_SUCCESS);

    delete aicpuTsThreadPtr;
    aicpuTsThreadPtr = nullptr;
}

// 线程置异常后，HcommThreadSynchronize 应返回 HCCL_E_INTERNAL 退出死循环
// 本用例在调用前置位，验证循环入口的 IsExceptionState() 检查生效：置位后立即返回 HCCL_E_INTERNAL。
TEST_F(SyncDataDeviceTest, ut_HcommThreadSynchronize_When_ExceptionState_Expect_ReturnIsHCCL_E_INTERNAL)
{
    hccl::AicpuTsThread* aicpuTsThreadPtr = new (std::nothrow) FakeA5AicpuTsThread();
    ASSERT_NE(aicpuTsThreadPtr, nullptr);

    aicpuTsThreadPtr->SetStatus(ThreadStatus::THREAD_EXCEPTION);

    HcommThreadEntity entity = MakeTestThreadEntity(*aicpuTsThreadPtr);
    ThreadHandle thread = reinterpret_cast<ThreadHandle>(&entity);
    int32_t ret = HcommThreadSynchronize(thread);

    EXPECT_EQ(ret, HCCL_E_INTERNAL);

    delete aicpuTsThreadPtr;
    aicpuTsThreadPtr = nullptr;
}

// 轮询中置位：GetSqHeadAndTail 首轮返回 head!=tail 使循环继续，并在桩内置 THREAD_EXCEPTION，
// 第二轮循环 IsExceptionState() 为真即返回 HCCL_E_INTERNAL，验证"轮询中置位退出"核心修复路径
TEST_F(SyncDataDeviceTest, ut_HcommThreadSynchronize_When_ExceptionSetDuringPolling_Expect_ReturnIsHCCL_E_INTERNAL)
{
    hccl::AicpuTsThread* aicpuTsThreadPtr = new (std::nothrow) FakeA5AicpuTsThread();
    ASSERT_NE(aicpuTsThreadPtr, nullptr);
    ASSERT_FALSE(aicpuTsThreadPtr->IsExceptionState());

    // mock GetSqHeadAndTail：首轮返回 head!=tail 使 do-while 继续，并在桩内置位 THREAD_EXCEPTION
    MOCKER_CPP(&hccl::AicpuTsThread::GetSqHeadAndTail, HcclResult(hccl::AicpuTsThread::*)(uint32_t&, uint32_t&) const)
        .expects(once())
        .will(invoke(+[](hccl::AicpuTsThread* self, uint32_t& sqHead, uint32_t& sqTail) -> HcclResult {
            sqHead = 1;
            sqTail = 0;
            const_cast<hccl::AicpuTsThread*>(self)->SetStatus(ThreadStatus::THREAD_EXCEPTION);
            return HCCL_SUCCESS;
        }));

    HcommThreadEntity entity = MakeTestThreadEntity(*aicpuTsThreadPtr);
    ThreadHandle thread = reinterpret_cast<ThreadHandle>(&entity);
    int32_t ret = HcommThreadSynchronize(thread);

    EXPECT_EQ(ret, HCCL_E_INTERNAL);

    delete aicpuTsThreadPtr;
    aicpuTsThreadPtr = nullptr;
}

// timeout 字段为 0 时，轮询不做超时判断，flag 稍后置位仍返回 SUCCESS
TEST_F(SyncDataDeviceTest, ut_HcommWaitResponse_When_ExecTimeoutIsZero_Expect_WaitUntilFlagSetReturnSuccess)
{
    void* devShmem = AllocZeroedShmem();

    const char dpuData[] = "Open Source is Good.";
    const size_t dpuDataSizeByte = sizeof(dpuData);
    const uint32_t dpuMsgId = 7890;

    std::thread dpuKernel([=]() {
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        WriteDpuMsg(devShmem, dpuData, dpuDataSizeByte, dpuMsgId, 0);
    });

    MsgHandle handle = reinterpret_cast<MsgHandle>(devShmem);
    char dst[SHMEM_SIZE_BYTE] = "";
    uint32_t outMsgId = 0;
    int32_t ret = HCCL_E_RESERVED;

    ret = HcommWaitResponse(handle, dst, dpuDataSizeByte, &outMsgId);

    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_STREQ(dst, dpuData);
    EXPECT_EQ(outMsgId, dpuMsgId);
    EXPECT_EQ(static_cast<MsgHeader*>(devShmem)->flag, 0);

    dpuKernel.join();

    free(devShmem);
    devShmem = nullptr;
}

// timeout 字段为 1 秒，flag 始终不被置位，轮询超过 1 秒后返回 HCCL_E_TIMEOUT
TEST_F(SyncDataDeviceTest, ut_HcommWaitResponse_When_FlagNotSetAndTimeout_Expect_ReturnHCCL_E_TIMEOUT)
{
    void* devShmem = AllocZeroedShmem();

    // 写入 timeout=1 到共享内存的 timeout 字段
    MsgHeader* structedDevShmem = reinterpret_cast<MsgHeader*>(devShmem);
    structedDevShmem->timeout = 1;

    MsgHandle handle = reinterpret_cast<MsgHandle>(devShmem);
    uint32_t outMsgId = 0;
    int32_t ret = HCCL_E_RESERVED;

    ret = HcommWaitResponse(handle, nullptr, 0, &outMsgId);

    EXPECT_EQ(ret, HCCL_E_TIMEOUT);

    free(devShmem);
    devShmem = nullptr;
}
