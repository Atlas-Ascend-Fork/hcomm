/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <mockcpp/mockcpp.hpp>
#include <memory>
#include <cstring>

#include "hccl/base.h"
#include "hccl/hccl_types.h"
#include "hccl/hcom.h"
#include "hcom_pub.h"
#include "hcom_common.h"
#include "hcom_common_v2.h"
#include "hcom_private.h"
#include "hcom_private_v2.h"
#include "comm_config_pub.h"
#include "common.h"
#include "coll_comm_mgr.h"
#include "orion_adapter_rts.h"

using namespace hccl;

/**
 * @brief HcomSelectAlg 函数测试类
 */
class HcomSelectAlgTest : public testing::Test {
protected:
    void SetUp() override
    {
        comm.reset(new (std::nothrow) hccl::hcclComm());
        if (!comm) {
            HCCL_ERROR("Failed to create hccl::hcclComm");
            return;
        }

        // 初始化测试参数
        count = 1024;
        counts = nullptr;
        dataType = HCCL_DATA_TYPE_FP32;
        reduceOp = HCCL_REDUCE_SUM;
        opType = HcclCMDType::HCCL_CMD_ALLREDUCE;
        aivCoreLimit = 0;
        ifAiv = false;
        memset(algName, 0, ALG_NAME_MAX_LEN);
    }

    void TearDown() override { GlobalMockObject::verify(); }

    std::shared_ptr<hccl::hcclComm> comm;
    u64 count;
    void* counts;
    HcclDataType dataType;
    HcclReduceOp reduceOp;
    HcclCMDType opType;
    int32_t aivCoreLimit;
    bool ifAiv;
    char algName[ALG_NAME_MAX_LEN];
};

// 测试：ifAiv 为空指针，期望返回 HCCL_E_PTR
TEST_F(HcomSelectAlgTest, Ut_HcomSelectAlg_When_IfAivIsNull_Expect_PtrError)
{
    s64 testComm = static_cast<s64>(0x12345678); // 非默认 comm 值

    HcclResult result = HcomSelectAlg(
        testComm, HCCL_WORLD_GROUP, count, counts, dataType, reduceOp, opType, aivCoreLimit, nullptr, algName);

    EXPECT_EQ(result, HCCL_E_PTR);
}

// 测试：使用非默认 comm 值，正常选择算法
TEST_F(HcomSelectAlgTest, Ut_HcomSelectAlg_When_CommIsNotDefault_Expect_Success)
{
    s64 testComm = reinterpret_cast<s64>(comm.get());

    // Mock hcclComm::HcclSelectAlg 方法
    MOCKER_CPP(&hcclComm::HcclSelectAlg).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));

    HcclResult result = HcomSelectAlg(
        testComm, HCCL_WORLD_GROUP, count, counts, dataType, reduceOp, opType, aivCoreLimit, &ifAiv, algName);

    EXPECT_EQ(result, HCCL_SUCCESS);
}

// 测试：使用默认 comm 值，通过 group 获取通信域
TEST_F(HcomSelectAlgTest, Ut_HcomSelectAlg_When_CommIsDefault_Expect_Success)
{
    s64 testComm = static_cast<s64>(CommNumHcom::COMM_VALUE_DEFAULT);
    const char* testGroup = "hccl_world_group";

    // Mock HcomGetCommByGroup
    MOCKER(HcomGetCommByGroup).stubs().with(mockcpp::any(), outBound(comm)).will(returnValue(HCCL_SUCCESS));

    // Mock hcclComm::HcclSelectAlg 方法
    MOCKER_CPP(&hcclComm::HcclSelectAlg).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));

    HcclResult result
        = HcomSelectAlg(testComm, testGroup, count, counts, dataType, reduceOp, opType, aivCoreLimit, &ifAiv, algName);

    EXPECT_EQ(result, HCCL_SUCCESS);
}

// 测试：group 为 nullptr，使用默认 group
TEST_F(HcomSelectAlgTest, Ut_HcomSelectAlg_When_GroupIsNull_Expect_Success)
{
    s64 testComm = static_cast<s64>(CommNumHcom::COMM_VALUE_DEFAULT);

    // Mock HcomGetCommByGroup
    MOCKER(HcomGetCommByGroup).stubs().with(mockcpp::any(), outBound(comm)).will(returnValue(HCCL_SUCCESS));

    // Mock hcclComm::HcclSelectAlg 方法
    MOCKER_CPP(&hcclComm::HcclSelectAlg).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));

    HcclResult result
        = HcomSelectAlg(testComm, nullptr, count, counts, dataType, reduceOp, opType, aivCoreLimit, &ifAiv, algName);

    EXPECT_EQ(result, HCCL_SUCCESS);
}

// 测试：HcomGetCommByGroup 失败
TEST_F(HcomSelectAlgTest, Ut_HcomSelectAlg_When_GetCommByGroupFail_Expect_Error)
{
    s64 testComm = static_cast<s64>(CommNumHcom::COMM_VALUE_DEFAULT);
    const char* testGroup = "invalid_group";

    // Mock HcomGetCommByGroup 返回失败
    MOCKER(HcomGetCommByGroup).stubs().with(mockcpp::any(), outBound(comm)).will(returnValue(HCCL_E_NOT_FOUND));

    HcclResult result
        = HcomSelectAlg(testComm, testGroup, count, counts, dataType, reduceOp, opType, aivCoreLimit, &ifAiv, algName);

    EXPECT_EQ(result, HCCL_E_NOT_FOUND);
}

// 测试：hcclComm::HcclSelectAlg 失败
TEST_F(HcomSelectAlgTest, Ut_HcomSelectAlg_When_HcclSelectAlgFail_Expect_Error)
{
    s64 testComm = reinterpret_cast<s64>(comm.get());

    // Mock hcclComm::HcclSelectAlg 返回失败
    MOCKER_CPP(&hcclComm::HcclSelectAlg).stubs().with(mockcpp::any()).will(returnValue(HCCL_E_INTERNAL));

    HcclResult result = HcomSelectAlg(
        testComm, HCCL_WORLD_GROUP, count, counts, dataType, reduceOp, opType, aivCoreLimit, &ifAiv, algName);

    EXPECT_EQ(result, HCCL_E_INTERNAL);
}

// 测试：不同的操作类型 - ALLGATHER
TEST_F(HcomSelectAlgTest, Ut_HcomSelectAlg_When_OpTypeIsAllGather_Expect_Success)
{
    s64 testComm = reinterpret_cast<s64>(comm.get());
    opType = HcclCMDType::HCCL_CMD_ALLGATHER;

    // Mock hcclComm::HcclSelectAlg 方法
    MOCKER_CPP(&hcclComm::HcclSelectAlg).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));

    HcclResult result = HcomSelectAlg(
        testComm, HCCL_WORLD_GROUP, count, counts, dataType, reduceOp, opType, aivCoreLimit, &ifAiv, algName);

    EXPECT_EQ(result, HCCL_SUCCESS);
}

// 测试：不同的操作类型 - REDUCE_SCATTER
TEST_F(HcomSelectAlgTest, Ut_HcomSelectAlg_When_OpTypeIsReduceScatter_Expect_Success)
{
    s64 testComm = reinterpret_cast<s64>(comm.get());
    opType = HcclCMDType::HCCL_CMD_REDUCE_SCATTER;

    // Mock hcclComm::HcclSelectAlg 方法
    MOCKER_CPP(&hcclComm::HcclSelectAlg).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));

    HcclResult result = HcomSelectAlg(
        testComm, HCCL_WORLD_GROUP, count, counts, dataType, reduceOp, opType, aivCoreLimit, &ifAiv, algName);

    EXPECT_EQ(result, HCCL_SUCCESS);
}

// 测试：不同的规约操作 - MAX
TEST_F(HcomSelectAlgTest, Ut_HcomSelectAlg_When_ReduceOpIsMax_Expect_Success)
{
    s64 testComm = reinterpret_cast<s64>(comm.get());
    reduceOp = HCCL_REDUCE_MAX;

    // Mock hcclComm::HcclSelectAlg 方法
    MOCKER_CPP(&hcclComm::HcclSelectAlg).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));

    HcclResult result = HcomSelectAlg(
        testComm, HCCL_WORLD_GROUP, count, counts, dataType, reduceOp, opType, aivCoreLimit, &ifAiv, algName);

    EXPECT_EQ(result, HCCL_SUCCESS);
}

// 测试：不同的数据类型 - INT32
TEST_F(HcomSelectAlgTest, Ut_HcomSelectAlg_When_DataTypeIsInt32_Expect_Success)
{
    s64 testComm = reinterpret_cast<s64>(comm.get());
    dataType = HCCL_DATA_TYPE_INT32;

    // Mock hcclComm::HcclSelectAlg 方法
    MOCKER_CPP(&hcclComm::HcclSelectAlg).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));

    HcclResult result = HcomSelectAlg(
        testComm, HCCL_WORLD_GROUP, count, counts, dataType, reduceOp, opType, aivCoreLimit, &ifAiv, algName);

    EXPECT_EQ(result, HCCL_SUCCESS);
}

// 测试：count 为 0
TEST_F(HcomSelectAlgTest, Ut_HcomSelectAlg_When_CountIsZero_Expect_Success)
{
    s64 testComm = reinterpret_cast<s64>(comm.get());
    count = 0;

    // Mock hcclComm::HcclSelectAlg 方法
    MOCKER_CPP(&hcclComm::HcclSelectAlg).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));

    HcclResult result = HcomSelectAlg(
        testComm, HCCL_WORLD_GROUP, count, counts, dataType, reduceOp, opType, aivCoreLimit, &ifAiv, algName);

    EXPECT_EQ(result, HCCL_SUCCESS);
}

// 测试：aivCoreLimit 非 0
TEST_F(HcomSelectAlgTest, Ut_HcomSelectAlg_When_AivCoreLimitIsNonZero_Expect_Success)
{
    s64 testComm = reinterpret_cast<s64>(comm.get());
    aivCoreLimit = 8;

    // Mock hcclComm::HcclSelectAlg 方法
    MOCKER_CPP(&hcclComm::HcclSelectAlg).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));

    HcclResult result = HcomSelectAlg(
        testComm, HCCL_WORLD_GROUP, count, counts, dataType, reduceOp, opType, aivCoreLimit, &ifAiv, algName);

    EXPECT_EQ(result, HCCL_SUCCESS);
}

// 测试：counts 为 nullptr
TEST_F(HcomSelectAlgTest, Ut_HcomSelectAlg_When_CountsIsNull_Expect_Success)
{
    s64 testComm = reinterpret_cast<s64>(comm.get());
    counts = nullptr;

    // Mock hcclComm::HcclSelectAlg 方法
    MOCKER_CPP(&hcclComm::HcclSelectAlg).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));

    HcclResult result = HcomSelectAlg(
        testComm, HCCL_WORLD_GROUP, count, counts, dataType, reduceOp, opType, aivCoreLimit, &ifAiv, algName);

    EXPECT_EQ(result, HCCL_SUCCESS);
}

// 测试：使用默认 comm 值，hcclComm::HcclSelectAlg 失败
TEST_F(HcomSelectAlgTest, Ut_HcomSelectAlg_When_DefaultCommAndSelectAlgFail_Expect_Error)
{
    s64 testComm = static_cast<s64>(CommNumHcom::COMM_VALUE_DEFAULT);
    const char* testGroup = "hccl_world_group";

    // Mock HcomGetCommByGroup
    MOCKER(HcomGetCommByGroup).stubs().with(mockcpp::any(), outBound(comm)).will(returnValue(HCCL_SUCCESS));

    // Mock hcclComm::HcclSelectAlg 返回失败
    MOCKER_CPP(&hcclComm::HcclSelectAlg).stubs().with(mockcpp::any()).will(returnValue(HCCL_E_PARA));

    HcclResult result
        = HcomSelectAlg(testComm, testGroup, count, counts, dataType, reduceOp, opType, aivCoreLimit, &ifAiv, algName);

    EXPECT_EQ(result, HCCL_E_PARA);
}

namespace {
HcclResult StubHcomV2SupportTrue(bool* isSupport)
{
    *isSupport = true;
    return HCCL_SUCCESS;
}

HcclResult StubHcomGraphGetRankSize2(s64, u32* rankSize)
{
    *rankSize = 2U;
    return HCCL_SUCCESS;
}

HcclResult StubHcomInitCollCommValid(uint32_t, void**, std::shared_ptr<hccl::hcclComm>& subComm)
{
    subComm = std::make_shared<hccl::hcclComm>(0, 0, "ut_hcom_init_str_v2");
    return HCCL_SUCCESS;
}

HcclResult StubHrtGetDeviceZero(s32& devId)
{
    devId = 0;
    return HCCL_SUCCESS;
}

void AssertOuterFuncLog(const std::string& output, const char* funcName, const char* fragment)
{
    std::string expected = std::string("[") + funcName + "]" + fragment;
    EXPECT_NE(output.find(expected), std::string::npos) << "output=" << output;
    EXPECT_EQ(output.find("operator()"), std::string::npos) << "output=" << output;
}
} // namespace

TEST_F(HcomSelectAlgTest, Ut_HcomInitByString_When_V2Fails_Expect_OuterFuncNameLog)
{
    MOCKER(hrtGetHcclV2Support).stubs().will(invoke(StubHcomV2SupportTrue));
    MOCKER(HcomInitByStringV2).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER(HcomGetCommV2).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER(HcomInitCollComm).stubs().will(invoke(StubHcomInitCollCommValid));
    MOCKER(HcomGetRankSize).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER(HcomSetGroupTopoInfo).stubs().will(returnValue(HCCL_E_INTERNAL));

    testing::internal::CaptureStdout();
    HcclResult ret = HcomInitByString("{\"rank_table\":{}}", "0", HCCL_MODE_SCHED_OS, nullptr);
    std::string output = testing::internal::GetCapturedStdout();
    EXPECT_EQ(ret, HCCL_E_INTERNAL);
    AssertOuterFuncLog(output, "HcomInitByString", "call trace: hcclRet ->");
    HcomGetCtxHomInfo().pComm = nullptr;
}

TEST_F(HcomSelectAlgTest, Ut_HcclCommGraphOps_When_V2Fails_Expect_OuterFuncNameLog)
{
    int dummyIn = 1;
    int dummyOut = 2;
    int dummyStream = 3;
    int dummyCommV2 = 4;
    rtStream_t stream = reinterpret_cast<rtStream_t>(&dummyStream);
    s64 validComm = reinterpret_cast<s64>(comm.get());
    u32 rankVal = 0U;

    MOCKER(hrtGetHcclV2Support).stubs().will(invoke(StubHcomV2SupportTrue));
    MOCKER(hrtGetStreamId).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER(PrintMemoryAttr).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER(SetWorkflowMode).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER(HcclCommGraphGetRankSizeV2).stubs().will(invoke(StubHcomGraphGetRankSize2));
    MOCKER(HcclCommGraphGetRankIdV2).stubs().will(returnValue(HCCL_E_INTERNAL));
    MOCKER(HcclCommGraphAllGatherV2).stubs().will(returnValue(HCCL_E_INTERNAL));
    MOCKER(HcomGraphAllReduceV2).stubs().will(returnValue(HCCL_E_INTERNAL));
    MOCKER(HcomGraphReduceV2).stubs().will(returnValue(HCCL_E_INTERNAL));
    MOCKER(HcomGraphBroadcastV2).stubs().will(returnValue(HCCL_E_INTERNAL));
    MOCKER(HcomGraphReduceScatterV2).stubs().will(returnValue(HCCL_E_INTERNAL));
    MOCKER(HcomGraphSendV2).stubs().will(returnValue(HCCL_E_INTERNAL));
    MOCKER(HcomGraphReceiveV2).stubs().will(returnValue(HCCL_E_INTERNAL));
    MOCKER(HcclCommGraphUnloadTaskV2).stubs().will(returnValue(HCCL_E_INTERNAL));

    // 1. opBaseHcom == 0 -> CHK_PTR_NULL(hcclComm, func)
    testing::internal::CaptureStdout();
    EXPECT_EQ(HcclCommGraphAllGather("t", &dummyIn, &dummyOut, 1U, HCCL_DATA_TYPE_FP32, 0, stream), HCCL_E_PTR);
    AssertOuterFuncLog(testing::internal::GetCapturedStdout(), "HcclCommGraphAllGather", "errNo[");

    testing::internal::CaptureStdout();
    EXPECT_EQ(
        HcclCommGraphAllReduce("t", &dummyIn, &dummyOut, 1U, HCCL_DATA_TYPE_FP32, HCCL_REDUCE_SUM, 0, stream),
        HCCL_E_PTR);
    AssertOuterFuncLog(testing::internal::GetCapturedStdout(), "HcclCommGraphAllReduce", "errNo[");

    testing::internal::CaptureStdout();
    EXPECT_EQ(
        HcclCommGraphReduceScatter("t", &dummyIn, &dummyOut, 1U, HCCL_DATA_TYPE_FP32, HCCL_REDUCE_SUM, 0, stream),
        HCCL_E_PTR);
    AssertOuterFuncLog(testing::internal::GetCapturedStdout(), "HcclCommGraphReduceScatter", "errNo[");

    testing::internal::CaptureStdout();
    EXPECT_EQ(HcclCommGraphGetRankSize(0, &rankVal), HCCL_E_PTR);
    AssertOuterFuncLog(testing::internal::GetCapturedStdout(), "HcclCommGraphGetRankSize", "errNo[");

    testing::internal::CaptureStdout();
    EXPECT_EQ(HcclCommGraphGetRankId(0, &rankVal), HCCL_E_PTR);
    AssertOuterFuncLog(testing::internal::GetCapturedStdout(), "HcclCommGraphGetRankId", "errNo[");

    testing::internal::CaptureStdout();
    EXPECT_EQ(HcclCommGraphUnloadTask(0, "t"), HCCL_E_PTR);
    AssertOuterFuncLog(testing::internal::GetCapturedStdout(), "HcclCommGraphUnloadTask", "errNo[");

    // 2. commV2 == nullptr -> CHK_PTR_NULL(commV2, func)
    MOCKER_CPP(&hcclComm::GetCommunicatorV2).stubs().will(returnValue(static_cast<HcclComm>(nullptr)));
    testing::internal::CaptureStdout();
    EXPECT_EQ(HcclCommGraphAllGather("t", &dummyIn, &dummyOut, 1U, HCCL_DATA_TYPE_FP32, validComm, stream), HCCL_E_PTR);
    AssertOuterFuncLog(testing::internal::GetCapturedStdout(), "HcclCommGraphAllGather", "errNo[");

    testing::internal::CaptureStdout();
    EXPECT_EQ(HcclCommGraphGetRankId(validComm, &rankVal), HCCL_E_PTR);
    AssertOuterFuncLog(testing::internal::GetCapturedStdout(), "HcclCommGraphGetRankId", "errNo[");

    testing::internal::CaptureStdout();
    EXPECT_EQ(HcclCommGraphUnloadTask(validComm, "t"), HCCL_E_PTR);
    AssertOuterFuncLog(testing::internal::GetCapturedStdout(), "HcclCommGraphUnloadTask", "errNo[");
    GlobalMockObject::verify();

    // 3. commV2 != nullptr -> CHK_RET(*V2(...), func) for all 10 Graph APIs
    MOCKER(hrtGetHcclV2Support).stubs().will(invoke(StubHcomV2SupportTrue));
    MOCKER(hrtGetStreamId).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER(PrintMemoryAttr).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER(SetWorkflowMode).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&hcclComm::GetCommunicatorV2).stubs().will(returnValue(static_cast<HcclComm>(&dummyCommV2)));
    MOCKER(HcclCommGraphGetRankSizeV2).stubs().will(invoke(StubHcomGraphGetRankSize2));
    MOCKER(HcclCommGraphGetRankIdV2).stubs().will(returnValue(HCCL_E_INTERNAL));
    MOCKER(HcclCommGraphAllGatherV2).stubs().will(returnValue(HCCL_E_INTERNAL));
    MOCKER(HcomGraphAllReduceV2).stubs().will(returnValue(HCCL_E_INTERNAL));
    MOCKER(HcomGraphReduceV2).stubs().will(returnValue(HCCL_E_INTERNAL));
    MOCKER(HcomGraphBroadcastV2).stubs().will(returnValue(HCCL_E_INTERNAL));
    MOCKER(HcomGraphReduceScatterV2).stubs().will(returnValue(HCCL_E_INTERNAL));
    MOCKER(HcomGraphSendV2).stubs().will(returnValue(HCCL_E_INTERNAL));
    MOCKER(HcomGraphReceiveV2).stubs().will(returnValue(HCCL_E_INTERNAL));
    MOCKER(HcclCommGraphUnloadTaskV2).stubs().will(returnValue(HCCL_E_INTERNAL));

    testing::internal::CaptureStdout();
    EXPECT_EQ(
        HcclCommGraphAllGather("t", &dummyIn, &dummyOut, 1U, HCCL_DATA_TYPE_FP32, validComm, stream), HCCL_E_INTERNAL);
    AssertOuterFuncLog(testing::internal::GetCapturedStdout(), "HcclCommGraphAllGather", "call trace: hcclRet ->");

    testing::internal::CaptureStdout();
    EXPECT_EQ(
        HcclCommGraphAllReduce("t", &dummyIn, &dummyOut, 1U, HCCL_DATA_TYPE_FP32, HCCL_REDUCE_SUM, validComm, stream),
        HCCL_E_INTERNAL);
    AssertOuterFuncLog(testing::internal::GetCapturedStdout(), "HcclCommGraphAllReduce", "call trace: hcclRet ->");

    testing::internal::CaptureStdout();
    EXPECT_EQ(
        HcclCommGraphReduce("t", &dummyIn, &dummyOut, 1U, HCCL_DATA_TYPE_FP32, HCCL_REDUCE_SUM, 0U, validComm, stream),
        HCCL_E_INTERNAL);
    AssertOuterFuncLog(testing::internal::GetCapturedStdout(), "HcclCommGraphReduce", "call trace: hcclRet ->");

    testing::internal::CaptureStdout();
    EXPECT_EQ(HcclCommGraphBroadcast("t", &dummyIn, 1U, HCCL_DATA_TYPE_FP32, 0U, validComm, stream), HCCL_E_INTERNAL);
    AssertOuterFuncLog(testing::internal::GetCapturedStdout(), "HcclCommGraphBroadcast", "call trace: hcclRet ->");

    testing::internal::CaptureStdout();
    EXPECT_EQ(
        HcclCommGraphReduceScatter(
            "t", &dummyIn, &dummyOut, 1U, HCCL_DATA_TYPE_FP32, HCCL_REDUCE_SUM, validComm, stream),
        HCCL_E_INTERNAL);
    AssertOuterFuncLog(testing::internal::GetCapturedStdout(), "HcclCommGraphReduceScatter", "call trace: hcclRet ->");

    testing::internal::CaptureStdout();
    EXPECT_EQ(HcclCommGraphSend("t", &dummyIn, 1U, HCCL_DATA_TYPE_FP32, 1U, 0U, validComm, stream), HCCL_E_INTERNAL);
    AssertOuterFuncLog(testing::internal::GetCapturedStdout(), "HcclCommGraphSend", "call trace: hcclRet ->");

    testing::internal::CaptureStdout();
    EXPECT_EQ(
        HcclCommGraphReceive("t", &dummyOut, 1U, HCCL_DATA_TYPE_FP32, 1U, 0U, validComm, stream), HCCL_E_INTERNAL);
    AssertOuterFuncLog(testing::internal::GetCapturedStdout(), "HcclCommGraphReceive", "call trace: hcclRet ->");

    testing::internal::CaptureStdout();
    EXPECT_EQ(HcclCommGraphGetRankId(validComm, &rankVal), HCCL_E_INTERNAL);
    AssertOuterFuncLog(testing::internal::GetCapturedStdout(), "HcclCommGraphGetRankId", "call trace: hcclRet ->");

    testing::internal::CaptureStdout();
    EXPECT_EQ(HcclCommGraphUnloadTask(validComm, "t"), HCCL_E_INTERNAL);
    AssertOuterFuncLog(testing::internal::GetCapturedStdout(), "HcclCommGraphUnloadTask", "call trace: hcclRet ->");
    GlobalMockObject::verify();

    MOCKER(hrtGetHcclV2Support).stubs().will(invoke(StubHcomV2SupportTrue));
    MOCKER_CPP(&hcclComm::GetCommunicatorV2).stubs().will(returnValue(static_cast<HcclComm>(&dummyCommV2)));
    MOCKER(HcclCommGraphGetRankSizeV2).stubs().will(returnValue(HCCL_E_INTERNAL));
    testing::internal::CaptureStdout();
    EXPECT_EQ(HcclCommGraphGetRankSize(validComm, &rankVal), HCCL_E_INTERNAL);
    AssertOuterFuncLog(testing::internal::GetCapturedStdout(), "HcclCommGraphGetRankSize", "call trace: hcclRet ->");
}

TEST_F(HcomSelectAlgTest, Ut_HcomSetAttachedStream_When_V2Fails_Expect_OuterFuncNameLog)
{
    int dummyS0 = 1;
    int dummyS1 = 2;
    rtStream_t streams[2] = {reinterpret_cast<rtStream_t>(&dummyS0), reinterpret_cast<rtStream_t>(&dummyS1)};

    MOCKER(hrtGetHcclV2Support).stubs().will(invoke(StubHcomV2SupportTrue));
    MOCKER(Hccl::HrtGetDevice).stubs().will(returnValue(HCCL_E_INTERNAL));

    testing::internal::CaptureStdout();
    HcclResult devFailRet = HcomSetAttachedStream("ut_attach_grp", 1U, streams, 2);
    AssertOuterFuncLog(testing::internal::GetCapturedStdout(), "HcomSetAttachedStream", "call trace: hcclRet ->");
    EXPECT_EQ(devFailRet, HCCL_E_INTERNAL);
    GlobalMockObject::verify();

    MOCKER(hrtGetHcclV2Support).stubs().will(invoke(StubHcomV2SupportTrue));
    MOCKER(Hccl::HrtGetDevice).stubs().will(invoke(StubHrtGetDeviceZero));
    MOCKER_CPP(&hccl::OrderLaunchThreadMgr::SetAttachedStream).stubs().will(returnValue(HCCL_E_INTERNAL));

    testing::internal::CaptureStdout();
    HcclResult setFailRet = HcomSetAttachedStream("ut_attach_grp", 1U, streams, 2);
    AssertOuterFuncLog(testing::internal::GetCapturedStdout(), "HcomSetAttachedStream", "call trace: hcclRet ->");
    EXPECT_EQ(setFailRet, HCCL_E_INTERNAL);
}
