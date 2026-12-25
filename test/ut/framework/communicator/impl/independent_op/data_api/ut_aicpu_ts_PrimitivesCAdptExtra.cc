/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aicpu_ts_primitives_c_adpt.h"
#include "comm_engine/thread/dfx/thread_dfx_pub.h"
#include "common/device/plf_resource_runtime_pub.h"
#include "hcclCommOp.h"
#include "ub_transport_lite_impl.h"
#include "ut_aicpu_ts_base.h"

// aicpu_ts_primitives_c_adpt.cc 中这两个接口的链接属性与 hccl_api_data.h 中不一致（前者按 C++ 链接定义，
// 且 CommWriteReduceWithNotify 使用 HcommDataType/HcommReduceOp 入参），此处按被测实现的签名进行声明。
HcclResult CommWriteReduceWithNotify(
    ThreadHandle thread, ChannelHandle channel, void* dst, const void* src, uint64_t count, HcommDataType dataType,
    HcommReduceOp reduceOp, uint32_t remoteNotifyIdx);
extern "C" HcclResult CommFence(ThreadHandle thread, ChannelHandle channel);

using namespace hccl;

class UtAicpuTsPrimitivesCAdptExtra : public UtAicpuTsBase {
protected:
    static void SetUpTestCase() { std::cout << "UtAicpuTsPrimitivesCAdptExtra tests set up." << std::endl; }

    static void TearDownTestCase() { std::cout << "UtAicpuTsPrimitivesCAdptExtra tests tear down." << std::endl; }

    virtual void SetUp() override
    {
        std::cout << "A Test case in UtAicpuTsPrimitivesCAdptExtra SetUp" << std::endl;
        UtAicpuTsBase::SetUp();
    }

    virtual void TearDown() override
    {
        UtAicpuTsBase::TearDown();
        std::cout << "A Test case in UtAicpuTsPrimitivesCAdptExtra TearDown" << std::endl;
    }

    std::function<HcclResult(u32, u32, const Hccl::TaskParam&, u64)> taskInfoCallback
        = [](u32 streamId, u32 taskId, const Hccl::TaskParam& taskParam, u64 handle) {
              return HCCL_SUCCESS;
          };
    std::function<HcclResult(bool)> execStatusCallback = [](bool isExecStatusOk) {
        return HCCL_SUCCESS;
    };
    std::vector<char> uniqueId;
    Hccl::UbTransportLiteImpl transportOnDevice{uniqueId};
    ChannelHandle channel = reinterpret_cast<ChannelHandle>(&transportOnDevice);
    uint64_t dataBuffer[2] = {0, 1};
};

// channel 为空 / 数据类型不支持 reduce / thread 上没有 stream
TEST_F(UtAicpuTsPrimitivesCAdptExtra, Ut_CommWriteReduceWithNotify_When_ArgsInvalid_Expect_ErrCode)
{
    EXPECT_EQ(
        CommWriteReduceWithNotify(
            thread, 0, &dataBuffer[0], &dataBuffer[1], 1, HCOMM_DATA_TYPE_FP32, HCOMM_REDUCE_SUM, 0),
        HCCL_E_PTR);
    EXPECT_EQ(
        CommWriteReduceWithNotify(
            thread, channel, &dataBuffer[0], &dataBuffer[1], 1, HCOMM_DATA_TYPE_UINT8, HCOMM_REDUCE_SUM, 0),
        HCCL_E_PARA);
    EXPECT_EQ(
        CommWriteReduceWithNotify(
            thread, channel, &dataBuffer[0], &dataBuffer[1], 1, HCOMM_DATA_TYPE_FP32, HCOMM_REDUCE_SUM, 0),
        HCCL_E_PTR);
}

// WriteNbi / WriteWithNotifyNbi：A5 线程只支持设备侧实现
TEST_F(UtAicpuTsPrimitivesCAdptExtra, Ut_WriteNbiOnThreadApis_When_ThreadNullOrA5_Expect_ErrCode)
{
    EXPECT_EQ(
        HcommWriteNbiOnThread(thread, channel, &dataBuffer[0], &dataBuffer[1], sizeof(dataBuffer)), HCCL_E_NOT_SUPPORT);
    EXPECT_EQ(
        HcommWriteWithNotifyNbiOnThread(thread, channel, &dataBuffer[0], &dataBuffer[1], sizeof(dataBuffer), 0),
        HCCL_E_NOT_SUPPORT);
}

// Fence：channel 为空 / thread 上没有 stream
TEST_F(UtAicpuTsPrimitivesCAdptExtra, Ut_CommFence_When_ArgsInvalid_Expect_Ptr)
{
    EXPECT_EQ(CommFence(thread, 0), HCCL_E_PTR);
    EXPECT_EQ(CommFence(thread, channel), HCCL_E_PTR);
}

// Dfx 注册类接口：channel 句柄为空报参数错误，正常句柄注册成功
TEST_F(UtAicpuTsPrimitivesCAdptExtra, Ut_RegisterDfxApis_When_NullOrNormal_Expect_Return)
{
    EXPECT_EQ(HcommChannelRegisterDfx(0, taskInfoCallback), HCCL_E_PTR);
    EXPECT_EQ(HcommChannelRegisterDfx(channel, taskInfoCallback), HCCL_SUCCESS);
    const ThreadHandle rawThread = threadEntity.compatThreadHandle;
    EXPECT_EQ(HcommThreadRegisterDfx(rawThread, taskInfoCallback), HCCL_SUCCESS);
    EXPECT_EQ(HcommThreadRegisterCheckExecStatus(rawThread, execStatusCallback), HCCL_SUCCESS);
    EXPECT_EQ(HcommNewThreadRegisterDfx(rawThread, [](Hccl::TaskInfoCircularQueue*) {}), HCCL_SUCCESS);
    EXPECT_EQ(
        HcommNewThreadRegisterGetLatestDfxOpInfo(
            rawThread,
            []() {
                return static_cast<const void*>(nullptr);
            }),
        HCCL_SUCCESS);
}

// 线程级 fence / join / channel drain
TEST_F(UtAicpuTsPrimitivesCAdptExtra, Ut_ThreadFenceJoinDrain_When_A5Thread_Expect_Return)
{
    EXPECT_EQ(HcommFenceOnThread(thread), HCCL_E_NOT_SUPPORT);
    // 设备侧线程的 RTSQ 无真实硬件消费，head == tail 时返回成功、否则按 timeout 超时退出
    int32_t joinRes = HcommThreadJoin(thread, 0);
    EXPECT_TRUE(joinRes == HCCL_SUCCESS || joinRes == HCCL_E_TIMEOUT);
    EXPECT_EQ(HcommChannelDrainOnThread(thread, channel), HCCL_SUCCESS);
}

// 运行时 ops 可取用；非 A5 线程走主机侧分支，返回 NOT_SUPPORT / PTR
TEST_F(UtAicpuTsPrimitivesCAdptExtra, Ut_AdptApis_When_ThreadIsNotA5_Expect_HostBranchReturn)
{
    const Hccl::PlfResourceRuntimeOps* ops = HcclGetPlfResourceRuntimeOps();
    ASSERT_NE(ops, nullptr);
    EXPECT_NE(ops->isBatchLaunchMode, nullptr);
    EXPECT_NE(ops->getProfL1State, nullptr);
    (void)ops->getProfL1State();

    mainDevThread->isGe950_ = false;
    EXPECT_EQ(
        HcommWriteNbiOnThread(thread, channel, &dataBuffer[0], &dataBuffer[1], sizeof(dataBuffer)), HCCL_E_NOT_SUPPORT);
    EXPECT_EQ(
        HcommWriteWithNotifyNbiOnThread(thread, channel, &dataBuffer[0], &dataBuffer[1], sizeof(dataBuffer), 0),
        HCCL_E_NOT_SUPPORT);
    EXPECT_EQ(HcommChannelNotifyRecordOnThread(thread, channel, 0), HCCL_E_PTR);
    EXPECT_EQ(HcommChannelNotifyWaitOnThread(thread, channel, 0, 0), HCCL_E_PTR);
    EXPECT_EQ(HcommChannelFenceOnThread(thread, channel), HCCL_SUCCESS);
    EXPECT_EQ(HcommFenceOnThread(thread), HCCL_E_NOT_SUPPORT);
}
