/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "ut_aicpu_ts_base.h"
#include "ub_transport_lite_impl.h"
#include "common/cast_utils_pub.h"
#include "cpu_device_thread.h"
#include "dpu_sync_layout.h"
#include "hcomm_res_entity_defs.h"

using namespace hccl;

namespace {
// 捕获非 CPU 路径下发的 ReduceIn 入参，用于锁定 HcommDataType/HcommReduceOp 到 Hccl 枚举的值映射
Hccl::DataType gCapturedReduceInDataType = Hccl::DataType::INVALID;
Hccl::ReduceOp gCapturedReduceInReduceOp = Hccl::ReduceOp::INVALID;

HcclResult CaptureWriteReduceWithNotify(
    Hccl::UbTransportLiteImpl*, const Hccl::RmaBufferLite&, const Hccl::Buffer&, const Hccl::ReduceIn& reduceIn,
    const Hccl::WithNotifyIn&, const Hccl::StreamLite&)
{
    gCapturedReduceInDataType = reduceIn.dataType;
    gCapturedReduceInReduceOp = reduceIn.reduceOp;
    return HCCL_SUCCESS;
}
} // namespace

class UtAicpuTsHcommWriteReduceWithNotifyOnThread : public UtAicpuTsBase {
protected:
    static void SetUpTestCase()
    {
        std::cout << "UtAicpuTsHcommWriteReduceWithNotifyOnThread tests set up." << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "UtAicpuTsHcommWriteReduceWithNotifyOnThread tests tear down." << std::endl;
    }

    virtual void SetUp() override
    {
        std::cout << "A Test case in UtAicpuTsHcommWriteReduceWithNotifyOnThread SetUp" << std::endl;
        UtAicpuTsBase::SetUp();
    }

    virtual void TearDown() override
    {
        UtAicpuTsBase::TearDown();
        std::cout << "A Test case in UtAicpuTsHcommWriteReduceWithNotifyOnThread TearDown" << std::endl;
    }

    std::vector<char> uniqueId;
    Hccl::UbTransportLiteImpl transportOnDevice{uniqueId};
    ChannelHandle channel = reinterpret_cast<ChannelHandle>(&transportOnDevice);
    uint64_t tempDst[6] = {1, 1, 1, 1, 1, 1};
    uint64_t tempSrc[6] = {1, 1, 4, 5, 1, 4};
    void* dst = reinterpret_cast<void*>(tempDst);
    void* src = reinterpret_cast<void*>(tempSrc);
    uint64_t len = sizeof(tempDst);
    uint64_t count = len / sizeof(tempDst[0]);
    HcommDataType dataType = HCOMM_DATA_TYPE_FP16;
    HcommReduceOp reduceOp = HCOMM_REDUCE_SUM;
    uint32_t notifyIdx = 0;
    int32_t res{HCCL_E_RESERVED};
};

TEST_F(
    UtAicpuTsHcommWriteReduceWithNotifyOnThread,
    Ut_HcommWriteReduceWithNotifyOnThread_When_Normal_Expect_ReturnIsHCCL_SUCCESS)
{
    res = HcommWriteReduceWithNotifyOnThread(thread, channel, dst, src, count, dataType, reduceOp, notifyIdx);
    EXPECT_EQ(res, HCCL_SUCCESS);
}

TEST_F(
    UtAicpuTsHcommWriteReduceWithNotifyOnThread,
    Ut_HcommWriteReduceWithNotifyOnThread_When_Thread_IsNull_Expect_ReturnIsHCCL_E_PTR)
{
    res = HcommWriteReduceWithNotifyOnThread(0, channel, dst, src, count, dataType, reduceOp, notifyIdx);
    EXPECT_EQ(res, HCCL_E_PTR);
}

TEST_F(
    UtAicpuTsHcommWriteReduceWithNotifyOnThread,
    Ut_HcommWriteReduceWithNotifyOnThread_When_Channel_IsNull_Expect_ReturnIsHCCL_E_PTR)
{
    res = HcommWriteReduceWithNotifyOnThread(thread, 0, dst, src, count, dataType, reduceOp, notifyIdx);
    EXPECT_EQ(res, HCCL_E_PTR);
}

TEST_F(
    UtAicpuTsHcommWriteReduceWithNotifyOnThread,
    Ut_HcommWriteReduceWithNotifyOnThread_When_Dst_IsNull_Expect_ReturnIsHCCL_E_PTR)
{
    res = HcommWriteReduceWithNotifyOnThread(thread, channel, nullptr, src, count, dataType, reduceOp, notifyIdx);
    EXPECT_EQ(res, HCCL_E_PTR);
}

TEST_F(
    UtAicpuTsHcommWriteReduceWithNotifyOnThread,
    Ut_HcommWriteReduceWithNotifyOnThread_When_Src_IsNull_Expect_ReturnIsHCCL_E_PTR)
{
    res = HcommWriteReduceWithNotifyOnThread(thread, channel, dst, nullptr, count, dataType, reduceOp, notifyIdx);
    EXPECT_EQ(res, HCCL_E_PTR);
}

TEST_F(
    UtAicpuTsHcommWriteReduceWithNotifyOnThread,
    Ut_HcommWriteReduceWithNotifyOnThread_When_DataType_IsInvalid_Expect_ReturnIsHCCL_E_PARA)
{
    dataType = HCOMM_DATA_TYPE_RESERVED;
    res = HcommWriteReduceWithNotifyOnThread(thread, channel, dst, src, count, dataType, reduceOp, notifyIdx);
    EXPECT_EQ(res, HCCL_E_PARA);
}

TEST_F(
    UtAicpuTsHcommWriteReduceWithNotifyOnThread,
    Ut_HcommWriteReduceWithNotifyOnThread_When_ReduceOp_IsInvalid_Expect_ReturnIsHCCL_E_PARA)
{
    reduceOp = HCOMM_REDUCE_RESERVED;
    res = HcommWriteReduceWithNotifyOnThread(thread, channel, dst, src, count, dataType, reduceOp, notifyIdx);
    EXPECT_EQ(res, HCCL_E_PARA);
}

TEST_F(
    UtAicpuTsHcommWriteReduceWithNotifyOnThread,
    Ut_HcommWriteReduceWithNotifyOnThread_When_BuildLocRmaBufferLite_Fail_Expect_ReturnIsHCCL_E_INTERNAL)
{
    VerifyMocksAndRestubDevType();
    auto* const transportLitePtr = reinterpret_cast<Hccl::UbTransportLiteImpl*>(channel);
    MOCKER_CPP_VIRTUAL(transportLitePtr, &Hccl::UbTransportLiteImpl::BuildLocRmaBufferLite)
        .stubs()
        .will(returnValue(HCCL_E_INTERNAL));

    res = HcommWriteReduceWithNotifyOnThread(thread, channel, dst, src, count, dataType, reduceOp, notifyIdx);
    EXPECT_EQ(res, HCCL_E_INTERNAL);
}

// DPU(THREAD_TYPE_CPU) 线程分支：channel 是 host 侧句柄，AICPU 侧不得解引用，SQE 必须原样携带入口值
TEST_F(
    UtAicpuTsHcommWriteReduceWithNotifyOnThread,
    Ut_HcommWriteReduceWithNotifyOnThread_When_CpuThread_Expect_SqeKeepsEntryChannel)
{
    constexpr uint32_t sqDepth = 8U;
    std::vector<uint8_t> sqBuf(sqDepth * DPU_SQE_SIZE, 0U);
    uint32_t sqPi = 0U;
    uint32_t sqCi = 0U;
    QueueDescriptor sqDesc{};
    sqDesc.base = ReinterpretAs<uint64_t>(sqBuf.data());
    sqDesc.depth = sqDepth;
    sqDesc.elemSize = DPU_SQE_SIZE;
    sqDesc.piAddr = ReinterpretAs<uint64_t>(&sqPi);
    sqDesc.ciAddr = ReinterpretAs<uint64_t>(&sqCi);

    CpuDeviceThread dpuThread("ut_comm", 0, static_cast<uint32_t>(DevType::DEV_TYPE_950));
    // 设备类型缓存由 Init 阶段写入（与 MakeCpuDeviceThread 一致），不 Init 则 isGe950_ 保持 false
    ASSERT_EQ(dpuThread.Init(), HCCL_SUCCESS);
    dpuThread.SetThreadType(THREAD_TYPE_CPU);
    // 合并 master 后 SetQueueNamecard 为 6 形参（第 6 参 const uint32_t* notifyIds）
    dpuThread.SetQueueNamecard(sqDesc, QueueDescriptor{}, 0U, 0U, 0U, nullptr);
    ASSERT_TRUE(dpuThread.IsNamecardReady());

    // 合法的 ChannelEntity：若 AICPU 侧误解包，句柄会被改写成 compatChannelHandle，与入口值不等
    ChannelEntity entity{};
    entity.abiHeader = CommAbiHeader{
        HCOMM_CHANNEL_ENTITY_VERSION, HCOMM_CHANNEL_ENTITY_MAGIC_WORD, static_cast<uint32_t>(sizeof(ChannelEntity)),
        0U};
    entity.compatChannelHandle = ReinterpretAs<ChannelHandle>(&transportOnDevice);
    const ChannelHandle entryChannel = ReinterpretAs<ChannelHandle>(&entity);

    res = HcommWriteReduceWithNotifyOnThread(
        ReinterpretAs<ThreadHandle>(&dpuThread), entryChannel, dst, src, count, dataType, reduceOp, notifyIdx);
    ASSERT_EQ(res, HCCL_SUCCESS);
    ASSERT_EQ(1U, sqPi);

    const DpuSqe* sqe = ReinterpretAs<const DpuSqe*>(sqBuf.data());
    ASSERT_EQ(static_cast<uint16_t>(DPU_OP_CHANNEL_WRITE_REDUCE_WITH_NOTIFY), sqe->opKind);
    EXPECT_EQ(static_cast<uint64_t>(entryChannel), sqe->u.channelWriteReduceWithNotify.channelHandle);
    EXPECT_EQ(ReinterpretAs<uint64_t>(dst), sqe->u.channelWriteReduceWithNotify.dstAddr);
    EXPECT_EQ(ReinterpretAs<uint64_t>(src), sqe->u.channelWriteReduceWithNotify.srcAddr);
    EXPECT_EQ(count, sqe->u.channelWriteReduceWithNotify.count);
    EXPECT_EQ(static_cast<uint8_t>(dataType), sqe->u.channelWriteReduceWithNotify.dataType);
    EXPECT_EQ(static_cast<uint8_t>(reduceOp), sqe->u.channelWriteReduceWithNotify.reduceOp);
    EXPECT_EQ(notifyIdx, sqe->u.channelWriteReduceWithNotify.notifyIdx);
}

// 非 CPU 线程仍按原契约解包：ChannelEntity → compatChannelHandle（device 侧 transport）
TEST_F(
    UtAicpuTsHcommWriteReduceWithNotifyOnThread,
    Ut_HcommWriteReduceWithNotifyOnThread_When_NonCpuThread_Expect_ChannelUnwrapped)
{
    gCapturedReduceInDataType = Hccl::DataType::INVALID;
    gCapturedReduceInReduceOp = Hccl::ReduceOp::INVALID;
    auto* const transportLitePtr = ReinterpretAs<Hccl::UbTransportLiteImpl*>(&transportOnDevice);
    MOCKER_CPP_VIRTUAL(transportLitePtr, &Hccl::UbTransportLiteImpl::WriteReduceWithNotify)
        .stubs()
        .will(invoke(CaptureWriteReduceWithNotify));

    ChannelEntity entity{};
    entity.abiHeader = CommAbiHeader{
        HCOMM_CHANNEL_ENTITY_VERSION, HCOMM_CHANNEL_ENTITY_MAGIC_WORD, static_cast<uint32_t>(sizeof(ChannelEntity)),
        0U};
    entity.compatChannelHandle = ReinterpretAs<ChannelHandle>(&transportOnDevice);

    res = HcommWriteReduceWithNotifyOnThread(
        thread, ReinterpretAs<ChannelHandle>(&entity), dst, src, count, dataType, reduceOp, notifyIdx);
    EXPECT_EQ(res, HCCL_SUCCESS);
    // 入口为 FP16/SUM，校验转换后下发给 transport 的枚举值（FP16 = 3，SUM = 0）
    EXPECT_EQ(3U, static_cast<uint32_t>(gCapturedReduceInDataType));
    EXPECT_EQ(0U, static_cast<uint32_t>(gCapturedReduceInReduceOp));
}

// transport 返回非异常错误码时须原样透传，不能被 EXCEPTION_CATCH 静默吞掉
TEST_F(
    UtAicpuTsHcommWriteReduceWithNotifyOnThread,
    Ut_HcommWriteReduceWithNotifyOnThread_When_TransportFails_Expect_ErrorPropagated)
{
    auto* const transportLitePtr = ReinterpretAs<Hccl::UbTransportLiteImpl*>(&transportOnDevice);
    MOCKER_CPP_VIRTUAL(transportLitePtr, &Hccl::UbTransportLiteImpl::WriteReduceWithNotify)
        .stubs()
        .will(returnValue(HCCL_E_PARA));

    ChannelEntity entity{};
    entity.abiHeader = CommAbiHeader{
        HCOMM_CHANNEL_ENTITY_VERSION, HCOMM_CHANNEL_ENTITY_MAGIC_WORD, static_cast<uint32_t>(sizeof(ChannelEntity)),
        0U};
    entity.compatChannelHandle = ReinterpretAs<ChannelHandle>(&transportOnDevice);

    res = HcommWriteReduceWithNotifyOnThread(
        thread, ReinterpretAs<ChannelHandle>(&entity), dst, src, count, dataType, reduceOp, notifyIdx);
    EXPECT_EQ(res, HCCL_E_PARA);
}
