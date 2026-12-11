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
#include "dfx/device/dfx_res_pub.h"
#include "mockcpp/mokc.h"
#include <mockcpp/mockcpp.hpp>
#include "hccl_comm_pub.h"
#include "hccl_api_base_test.h"

#define private public
#define protected public
#include "hcclCommTaskExceptionLite.h"
#include "hcclCommTaskException.h"
#include "aicpu_ts_thread.h"
#undef private
#undef protected

#include "hcomm_task_scheduler_error.h"
#include "common/device/aicpu_indop_env_pub.h"
#include "adapter_hal_pub.h"
#include "dlhal_function_v2.h"
#include "rtsq_base.h"
#include "task_param.h"
#include "task_struct_v2.h"
#include "error_message_v2.h"
#include "llt_hccl_stub_pub.h"

using namespace hccl;
using namespace hcomm;

namespace hcomm {
void GetTaskParam(Hccl::TaskParam& taskParam, const Hccl::ErrorMessageReport& errMsgInfo);
}

static DevType g_taskErrMsgDevType = DevType::DEV_TYPE_950;
static HcclResult g_taskErrMsgDevTypeRet = HCCL_SUCCESS;

static HcclResult StubTaskErrMsgGetDeviceType(DevType& devType)
{
    devType = g_taskErrMsgDevType;
    return g_taskErrMsgDevTypeRet;
}

class TaskErrMsgTest : public testing::Test {
protected:
    void SetUp() override
    {
        g_taskErrMsgDevType = DevType::DEV_TYPE_950;
        g_taskErrMsgDevTypeRet = HCCL_SUCCESS;
        MOCKER(hrtGetDeviceType).stubs().will(invoke(StubTaskErrMsgGetDeviceType));
        MOCKER(::getpid).stubs().will(returnValue(12345));
        MOCKER(HrtHalDrvQueryProcessHostPid).stubs().will(returnValue(HCCL_SUCCESS));
        Hccl::DlHalFunctionV2::GetInstance().dlHalEschedSubmitEvent
            = [](unsigned int, struct event_summary*) -> drvError_t {
            return DRV_ERROR_NONE;
        };
        HcclCommTaskExceptionLite::GetInstance().Init(0);
    }
    void TearDown() override
    {
        GlobalMockObject::verify();
        GlobalMockObject::reset();
    }
};

static Hccl::DfxTaskInfo MakeDfxTaskInfo(u8 taskType)
{
    Hccl::DfxTaskInfo taskInfo = {};
    taskInfo.taskType = taskType;
    return taskInfo;
}

static rtLogicCqReport_t MakeExceptionInfo(uint32_t errorCode = 0xAB, uint8_t errorType = 1)
{
    rtLogicCqReport_t info{};
    info.errorCode = errorCode;
    info.errorType = errorType;
    return info;
}

TEST_F(TaskErrMsgTest, Ut_GenerateTaskErrMsg_When_NotifyWait_Expect_NotifyFieldsSet)
{
    auto taskInfo = MakeDfxTaskInfo(static_cast<u8>(Hccl::TaskParamTypeVal::TASK_NOTIFY_WAIT));
    taskInfo.taskPara.Notify.notifyId = 100;
    auto exceptionInfo = MakeExceptionInfo();
    Hccl::ErrorMessageReport errMsgInfo{};

    HcclCommTaskExceptionLite::GetInstance().GenerateTaskErrMsg(taskInfo, errMsgInfo, exceptionInfo);

    EXPECT_EQ(errMsgInfo.notifyId, 100u);
    EXPECT_EQ(errMsgInfo.reduceType, 255u);
}

TEST_F(TaskErrMsgTest, Ut_GenerateTaskErrMsg_When_NotifyRecord_Expect_NotifyFieldsSet)
{
    auto taskInfo = MakeDfxTaskInfo(static_cast<u8>(Hccl::TaskParamTypeVal::TASK_NOTIFY_RECORD));
    taskInfo.taskPara.Notify.notifyId = 300;
    auto exceptionInfo = MakeExceptionInfo();
    Hccl::ErrorMessageReport errMsgInfo{};

    HcclCommTaskExceptionLite::GetInstance().GenerateTaskErrMsg(taskInfo, errMsgInfo, exceptionInfo);

    EXPECT_EQ(errMsgInfo.notifyId, 300u);
    EXPECT_EQ(errMsgInfo.reduceType, 255u);
}

TEST_F(TaskErrMsgTest, Ut_GenerateTaskErrMsg_When_UbReduceInline_Expect_ReduceFieldsSet)
{
    auto taskInfo = MakeDfxTaskInfo(static_cast<u8>(Hccl::TaskParamTypeVal::TASK_UB_REDUCE_INLINE));
    taskInfo.taskPara.Reduce.notifyId = 500;
    taskInfo.taskPara.Reduce.reduceOp = static_cast<u8>(HcclReduceOp::HCCL_REDUCE_SUM);
    taskInfo.taskPara.Reduce.srcAddr = 0x1000;
    taskInfo.taskPara.Reduce.dstAddr = 0x2000;
    taskInfo.taskPara.Reduce.size = 1024;
    taskInfo.linkType = static_cast<u8>(Hccl::DfxLinkType::HCCS);
    auto exceptionInfo = MakeExceptionInfo(0x1234);
    exceptionInfo.sqeType = 9;
    Hccl::ErrorMessageReport errMsgInfo{};

    HcclCommTaskExceptionLite::GetInstance().GenerateTaskErrMsg(taskInfo, errMsgInfo, exceptionInfo);

    EXPECT_EQ(errMsgInfo.notifyId, 500u);
    EXPECT_EQ(errMsgInfo.reduceType, static_cast<uint32_t>(HcclReduceOp::HCCL_REDUCE_SUM));
    EXPECT_EQ(errMsgInfo.ubCqeStatus, 0x34u);
    EXPECT_EQ(errMsgInfo.linkType, Hccl::DfxLinkType::HCCS);
    EXPECT_EQ(errMsgInfo.size, 1024u);
    EXPECT_EQ(errMsgInfo.taskSrcAddr, 0x1000u);
    EXPECT_EQ(errMsgInfo.taskDstAddr, 0x2000u);
}

TEST_F(TaskErrMsgTest, Ut_GenerateTaskErrMsg_When_WriteReduceWithNotify_Expect_ReduceFieldsSet)
{
    auto taskInfo = MakeDfxTaskInfo(static_cast<u8>(Hccl::TaskParamTypeVal::TASK_WRITE_REDUCE_WITH_NOTIFY));
    taskInfo.taskPara.Reduce.notifyId = 700;
    taskInfo.taskPara.Reduce.reduceOp = static_cast<u8>(HcclReduceOp::HCCL_REDUCE_MAX);
    taskInfo.taskPara.Reduce.size = 2048;
    taskInfo.linkType = static_cast<u8>(Hccl::DfxLinkType::PCIE);
    auto exceptionInfo = MakeExceptionInfo(0x5678);
    exceptionInfo.sqeType = 9;
    Hccl::ErrorMessageReport errMsgInfo{};

    HcclCommTaskExceptionLite::GetInstance().GenerateTaskErrMsg(taskInfo, errMsgInfo, exceptionInfo);

    EXPECT_EQ(errMsgInfo.notifyId, 700u);
    EXPECT_EQ(errMsgInfo.reduceType, static_cast<uint32_t>(HcclReduceOp::HCCL_REDUCE_MAX));
    EXPECT_EQ(errMsgInfo.ubCqeStatus, 0x78u);
    EXPECT_EQ(errMsgInfo.linkType, Hccl::DfxLinkType::PCIE);
    EXPECT_EQ(errMsgInfo.size, 2048u);
}

TEST_F(TaskErrMsgTest, Ut_GenerateTaskErrMsg_When_ReduceInline_Expect_OnlyReduceTypeSet)
{
    auto taskInfo = MakeDfxTaskInfo(static_cast<u8>(Hccl::TaskParamTypeVal::TASK_REDUCE_INLINE));
    taskInfo.taskPara.Reduce.reduceOp = static_cast<u8>(HcclReduceOp::HCCL_REDUCE_PROD);
    auto exceptionInfo = MakeExceptionInfo();
    Hccl::ErrorMessageReport errMsgInfo{};

    HcclCommTaskExceptionLite::GetInstance().GenerateTaskErrMsg(taskInfo, errMsgInfo, exceptionInfo);

    EXPECT_EQ(errMsgInfo.reduceType, static_cast<uint32_t>(HcclReduceOp::HCCL_REDUCE_PROD));
    EXPECT_EQ(errMsgInfo.notifyId, 0u);
}

TEST_F(TaskErrMsgTest, Ut_GenerateTaskErrMsg_When_UbInlineWrite_Expect_DmaFieldsSet)
{
    auto taskInfo = MakeDfxTaskInfo(static_cast<u8>(Hccl::TaskParamTypeVal::TASK_UB_INLINE_WRITE));
    taskInfo.taskPara.ubDma.notifyId = 1100;
    taskInfo.taskPara.ubDma.srcAddr = 0x3000;
    taskInfo.taskPara.ubDma.dstAddr = 0x4000;
    taskInfo.taskPara.ubDma.size = 4096;
    taskInfo.linkType = static_cast<u8>(Hccl::DfxLinkType::ROCE);
    auto exceptionInfo = MakeExceptionInfo(0x9ABC);
    exceptionInfo.sqeType = 9;
    Hccl::ErrorMessageReport errMsgInfo{};

    HcclCommTaskExceptionLite::GetInstance().GenerateTaskErrMsg(taskInfo, errMsgInfo, exceptionInfo);

    EXPECT_EQ(errMsgInfo.notifyId, 1100u);
    EXPECT_EQ(errMsgInfo.reduceType, 255u);
    EXPECT_EQ(errMsgInfo.ubCqeStatus, 0xBCu);
    EXPECT_EQ(errMsgInfo.linkType, Hccl::DfxLinkType::ROCE);
    EXPECT_EQ(errMsgInfo.size, 4096u);
    EXPECT_EQ(errMsgInfo.taskSrcAddr, 0x3000u);
    EXPECT_EQ(errMsgInfo.taskDstAddr, 0x4000u);
}

TEST_F(TaskErrMsgTest, Ut_GenerateTaskErrMsg_When_WriteWithNotify_Expect_DmaFieldsSet)
{
    auto taskInfo = MakeDfxTaskInfo(static_cast<u8>(Hccl::TaskParamTypeVal::TASK_WRITE_WITH_NOTIFY));
    taskInfo.taskPara.ubDma.notifyId = 1300;
    auto exceptionInfo = MakeExceptionInfo();
    Hccl::ErrorMessageReport errMsgInfo{};

    HcclCommTaskExceptionLite::GetInstance().GenerateTaskErrMsg(taskInfo, errMsgInfo, exceptionInfo);

    EXPECT_EQ(errMsgInfo.notifyId, 1300u);
    EXPECT_EQ(errMsgInfo.reduceType, 255u);
}

TEST_F(TaskErrMsgTest, Ut_GenerateTaskErrMsg_When_Ub_Expect_UbFieldsSet)
{
    auto taskInfo = MakeDfxTaskInfo(static_cast<u8>(Hccl::TaskParamTypeVal::TASK_UB));
    taskInfo.taskPara.ubDma.srcAddr = 0x1000;
    taskInfo.taskPara.ubDma.dstAddr = 0x2000;
    taskInfo.taskPara.ubDma.size = 2048;
    taskInfo.linkType = static_cast<u8>(Hccl::DfxLinkType::UB);
    auto exceptionInfo = MakeExceptionInfo(0x1234);
    exceptionInfo.sqeType = 9;
    Hccl::ErrorMessageReport errMsgInfo{};

    HcclCommTaskExceptionLite::GetInstance().GenerateTaskErrMsg(taskInfo, errMsgInfo, exceptionInfo);

    EXPECT_EQ(errMsgInfo.linkType, Hccl::DfxLinkType::UB);
    EXPECT_EQ(errMsgInfo.size, 2048u);
    EXPECT_EQ(errMsgInfo.ubCqeStatus, 0x34u);
    EXPECT_EQ(errMsgInfo.reduceType, 255u);
    EXPECT_EQ(errMsgInfo.taskSrcAddr, 0x1000u);
    EXPECT_EQ(errMsgInfo.taskDstAddr, 0x2000u);
}

TEST_F(TaskErrMsgTest, Ut_GenerateTaskErrMsg_When_A6UbJetty0Status_Expect_UbCqeStatusFromJetty0)
{
    g_taskErrMsgDevType = DevType::DEV_TYPE_960;
    auto taskInfo = MakeDfxTaskInfo(static_cast<u8>(Hccl::TaskParamTypeVal::TASK_UB));
    taskInfo.linkType = static_cast<u8>(Hccl::DfxLinkType::UB);

    for (const uint8_t status : {uint8_t{0x2}, uint8_t{0x3}, uint8_t{0x5}}) {
        SCOPED_TRACE(static_cast<uint32_t>(status));
        auto exceptionInfo = MakeExceptionInfo(0xFF);
        exceptionInfo.sqeType = 9;
        exceptionInfo.u1.info[0].status = status;
        Hccl::ErrorMessageReport errMsgInfo{};

        HcclCommTaskExceptionLite::GetInstance().GenerateTaskErrMsg(taskInfo, errMsgInfo, exceptionInfo);

        EXPECT_EQ(errMsgInfo.ubCqeStatus, status);
    }
}

TEST_F(TaskErrMsgTest, Ut_GenerateTaskErrMsg_When_A6UbSubStatusNonZero_Expect_NotMergedIntoUbCqeStatus)
{
    g_taskErrMsgDevType = DevType::DEV_TYPE_960;
    auto taskInfo = MakeDfxTaskInfo(static_cast<u8>(Hccl::TaskParamTypeVal::TASK_UB));
    taskInfo.linkType = static_cast<u8>(Hccl::DfxLinkType::UB);
    auto exceptionInfo = MakeExceptionInfo(0xFF);
    exceptionInfo.sqeType = 9;
    exceptionInfo.u1.info[0].status = 0;
    exceptionInfo.u1.info[0].subStatus = 4;
    Hccl::ErrorMessageReport errMsgInfo{};

    HcclCommTaskExceptionLite::GetInstance().GenerateTaskErrMsg(taskInfo, errMsgInfo, exceptionInfo);

    EXPECT_EQ(errMsgInfo.ubCqeStatus, 0u);
}

TEST_F(TaskErrMsgTest, Ut_GenerateTaskErrMsg_When_A6UbJetty1Abnormal_Expect_UbCqeStatusFromNormalJetty0)
{
    g_taskErrMsgDevType = DevType::DEV_TYPE_960;
    auto taskInfo = MakeDfxTaskInfo(static_cast<u8>(Hccl::TaskParamTypeVal::TASK_UB));
    taskInfo.linkType = static_cast<u8>(Hccl::DfxLinkType::UB);
    auto exceptionInfo = MakeExceptionInfo(0xFF);
    exceptionInfo.sqeType = 9;
    exceptionInfo.u1.info[0].status = 0;
    exceptionInfo.u1.info[1].status = 0x5;
    exceptionInfo.u1.info[1].subStatus = 4;
    Hccl::ErrorMessageReport errMsgInfo{};

    HcclCommTaskExceptionLite::GetInstance().GenerateTaskErrMsg(taskInfo, errMsgInfo, exceptionInfo);

    EXPECT_EQ(errMsgInfo.ubCqeStatus, 0u);
}

TEST_F(TaskErrMsgTest, Ut_GenerateTaskErrMsg_When_UnknownDevice_Expect_InvalidUbCqeStatus)
{
    g_taskErrMsgDevType = DevType::DEV_TYPE_COUNT;
    auto taskInfo = MakeDfxTaskInfo(static_cast<u8>(Hccl::TaskParamTypeVal::TASK_UB));
    taskInfo.linkType = static_cast<u8>(Hccl::DfxLinkType::UB);
    auto exceptionInfo = MakeExceptionInfo(0x1234);
    exceptionInfo.sqeType = 9;
    exceptionInfo.u1.info[0].status = 0x5;
    Hccl::ErrorMessageReport errMsgInfo{};

    HcclCommTaskExceptionLite::GetInstance().GenerateTaskErrMsg(taskInfo, errMsgInfo, exceptionInfo);

    EXPECT_EQ(errMsgInfo.ubCqeStatus, 0xFFu);
}

TEST_F(TaskErrMsgTest, Ut_GenerateTaskErrMsg_When_DeviceTypeQueryFailed_Expect_InvalidUbCqeStatus)
{
    g_taskErrMsgDevTypeRet = HCCL_E_INTERNAL;
    auto taskInfo = MakeDfxTaskInfo(static_cast<u8>(Hccl::TaskParamTypeVal::TASK_UB));
    taskInfo.linkType = static_cast<u8>(Hccl::DfxLinkType::UB);
    auto exceptionInfo = MakeExceptionInfo(0x1234);
    exceptionInfo.sqeType = 9;
    exceptionInfo.u1.info[0].status = 0x5;
    Hccl::ErrorMessageReport errMsgInfo{};

    HcclCommTaskExceptionLite::GetInstance().GenerateTaskErrMsg(taskInfo, errMsgInfo, exceptionInfo);

    EXPECT_EQ(errMsgInfo.ubCqeStatus, 0xFFu);
}

TEST_F(TaskErrMsgTest, Ut_GenerateTaskErrMsg_When_A5UbCqe_Expect_ErrorCodeLowByte)
{
    auto taskInfo = MakeDfxTaskInfo(static_cast<u8>(Hccl::TaskParamTypeVal::TASK_UB));
    taskInfo.linkType = static_cast<u8>(Hccl::DfxLinkType::UB);
    auto exceptionInfo = MakeExceptionInfo(0x1234);
    exceptionInfo.sqeType = 9;
    exceptionInfo.u1.info[0].status = 0x5;
    Hccl::ErrorMessageReport errMsgInfo{};

    HcclCommTaskExceptionLite::GetInstance().GenerateTaskErrMsg(taskInfo, errMsgInfo, exceptionInfo);

    EXPECT_EQ(errMsgInfo.ubCqeStatus, 0x34u);
}

TEST_F(TaskErrMsgTest, Ut_GenerateTaskErrMsg_When_A5UbCqeLowByteFF_Expect_SameAsSentinel)
{
    auto taskInfo = MakeDfxTaskInfo(static_cast<u8>(Hccl::TaskParamTypeVal::TASK_UB));
    taskInfo.linkType = static_cast<u8>(Hccl::DfxLinkType::UB);
    auto exceptionInfo = MakeExceptionInfo(0x12FF);
    exceptionInfo.sqeType = 9;
    exceptionInfo.u1.info[0].status = 0x5;
    Hccl::ErrorMessageReport errMsgInfo{};

    HcclCommTaskExceptionLite::GetInstance().GenerateTaskErrMsg(taskInfo, errMsgInfo, exceptionInfo);

    EXPECT_EQ(errMsgInfo.ubCqeStatus, 0xFFu);
}

TEST_F(TaskErrMsgTest, Ut_GenerateTaskErrMsg_When_A6NonUbCqe_Expect_ErrorCodeLowByte)
{
    g_taskErrMsgDevType = DevType::DEV_TYPE_960;
    auto taskInfo = MakeDfxTaskInfo(static_cast<u8>(Hccl::TaskParamTypeVal::TASK_UB));
    taskInfo.linkType = static_cast<u8>(Hccl::DfxLinkType::UB);
    auto exceptionInfo = MakeExceptionInfo(0x9ABC);
    exceptionInfo.sqeType = 8;
    exceptionInfo.u1.info[0].status = 0x5;
    Hccl::ErrorMessageReport errMsgInfo{};

    HcclCommTaskExceptionLite::GetInstance().GenerateTaskErrMsg(taskInfo, errMsgInfo, exceptionInfo);

    EXPECT_EQ(errMsgInfo.ubCqeStatus, 0xBCu);
}

TEST_F(TaskErrMsgTest, Ut_GenerateTaskErrMsg_When_A6UbSubStatus_Expect_LiteralDescription)
{
    struct SubStatusCase {
        uint8_t status;
        uint8_t subStatus;
        const char* expectedStatusDesc;
        const char* expectedSubStatusDesc;
    };
    const std::vector<SubStatusCase> cases = {
        {0x2, 1, "(local operation error!)", "(local length error!)"},
        {0x2, 2, "(local operation error!)", "(local access error!)"},
        {0x2, 3, "(local operation error!)", "(remote response length error!)"},
        {0x2, 4, "(local operation error!)", "(local data poison!)"},
        {0x3, 1, "(remote operation error!)", "(remote unsupported request!)"},
        {0x3, 2, "(remote operation error!)", "(remote access abort!)"},
        {0x3, 3, "(remote operation error!)", "(reserved)"},
        {0x3, 4, "(remote operation error!)", "(remote data poison!)"},
        {0x2, 5, "(local operation error!)", "(reserved)"},
        {0x5, 1, "(transaction ack timeout!)", "(reserved)"},
    };
    g_taskErrMsgDevType = DevType::DEV_TYPE_960;
    auto taskInfo = MakeDfxTaskInfo(static_cast<u8>(Hccl::TaskParamTypeVal::TASK_UB));
    taskInfo.linkType = static_cast<u8>(Hccl::DfxLinkType::UB);

    log_level_set_stub(DLOG_INFO);
    for (const auto& testCase : cases) {
        rtLogicCqReport_t exceptionInfo{};
        exceptionInfo.sqeType = 9;
        exceptionInfo.u1.info[0].status = testCase.status;
        exceptionInfo.u1.info[0].subStatus = testCase.subStatus;
        Hccl::ErrorMessageReport errMsgInfo{};
        const std::string expected = Hccl::StringFormat(
            "ubCqeStatus=0x%02x%s, ubCqeSubStatus=0x%02x%s", static_cast<uint32_t>(testCase.status),
            testCase.expectedStatusDesc, static_cast<uint32_t>(testCase.subStatus), testCase.expectedSubStatusDesc);
        SCOPED_TRACE(expected);

        testing::internal::CaptureStdout();
        HcclCommTaskExceptionLite::GetInstance().GenerateTaskErrMsg(taskInfo, errMsgInfo, exceptionInfo);
        const std::string output = testing::internal::GetCapturedStdout();

        EXPECT_NE(output.find(expected), std::string::npos);
    }
    log_level_set_stub(DLOG_ERROR);
}

TEST_F(TaskErrMsgTest, Ut_SendTaskExceptionByMBox_When_A6Ub_Expect_TsErrorFromJetty0Status)
{
    g_taskErrMsgDevType = DevType::DEV_TYPE_960;
    rtLogicCqReport_t exceptionInfo{};
    exceptionInfo.sqeType = 9;
    exceptionInfo.errorCode = 0x2;
    exceptionInfo.u1.info[0].status = 0x5;
    uint16_t capturedRetCode = 0;
    Hccl::DlHalFunctionV2::GetInstance().dlHalEschedSubmitEvent
        = [&capturedRetCode](unsigned int, struct event_summary* event) -> drvError_t {
        const auto* msg = reinterpret_cast<const ts_aicpu_msg_info_t*>(event->msg);
        capturedRetCode = msg->u.aicpu_record.ret_code;
        return DRV_ERROR_NONE;
    };

    HcclResult ret = HcclCommTaskExceptionLite::GetInstance().SendTaskExceptionByMBox(100, 2, exceptionInfo);

    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(capturedRetCode, TS_ERROR_HCCL_OP_UB_LINK_FAILED);
}

TEST_F(TaskErrMsgTest, Ut_GenerateTaskErrMsg_When_A6UbStatusFlushed_Expect_JettyDetailPrinted)
{
    g_taskErrMsgDevType = DevType::DEV_TYPE_960;
    auto taskInfo = MakeDfxTaskInfo(static_cast<u8>(Hccl::TaskParamTypeVal::TASK_UB));
    taskInfo.linkType = static_cast<u8>(Hccl::DfxLinkType::UB);
    rtLogicCqReport_t exceptionInfo{};
    exceptionInfo.sqeType = 9;
    exceptionInfo.u1.info[0].status = 0x6;
    Hccl::ErrorMessageReport errMsgInfo{};

    testing::internal::CaptureStdout();
    HcclCommTaskExceptionLite::GetInstance().GenerateTaskErrMsg(taskInfo, errMsgInfo, exceptionInfo);
    const std::string output = testing::internal::GetCapturedStdout();

    EXPECT_NE(output.find("Error UB link info"), std::string::npos);
    EXPECT_NE(output.find("jetty0"), std::string::npos);
}

TEST_F(TaskErrMsgTest, Ut_SendTaskExceptionByMBox_When_DeviceTypeQueryFailed_Expect_OtherErrorTsCode)
{
    g_taskErrMsgDevTypeRet = HCCL_E_INTERNAL;
    rtLogicCqReport_t exceptionInfo{};
    exceptionInfo.sqeType = 9;
    exceptionInfo.errorCode = 0x2;
    exceptionInfo.u1.info[0].status = 0x5;
    uint16_t capturedRetCode = 0;
    Hccl::DlHalFunctionV2::GetInstance().dlHalEschedSubmitEvent
        = [&capturedRetCode](unsigned int, struct event_summary* event) -> drvError_t {
        const auto* msg = reinterpret_cast<const ts_aicpu_msg_info_t*>(event->msg);
        capturedRetCode = msg->u.aicpu_record.ret_code;
        return DRV_ERROR_NONE;
    };

    HcclResult ret = HcclCommTaskExceptionLite::GetInstance().SendTaskExceptionByMBox(100, 2, exceptionInfo);

    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(capturedRetCode, TS_ERROR_HCCL_OTHER_ERROR);
}

TEST_F(TaskErrMsgTest, Ut_FillExceptionInfo_When_A6Ub_Expect_StatusMergedFromJetty0)
{
    g_taskErrMsgDevType = DevType::DEV_TYPE_960;
    rtLogicCqReport_t exceptionInfo{};
    exceptionInfo.sqeType = 9;
    exceptionInfo.errorCode = 0x1234;
    exceptionInfo.errorType = 0x3F;
    exceptionInfo.taskId = 0x12;
    exceptionInfo.streamId = 0x34;
    exceptionInfo.u1.info[0].status = 0x5;
    HcommExceptionInfo info{};

    HcclCommTaskExceptionLite::GetInstance().FillExceptionInfo(info, exceptionInfo);

    EXPECT_EQ(info.retCode, 0x1234u);
    EXPECT_EQ(info.expandInfo.detail.starsInfo.statusMerged, 0x5u);
}

TEST_F(TaskErrMsgTest, Ut_FillExceptionInfo_When_A5Ub_Expect_StatusMergedLowByte)
{
    rtLogicCqReport_t exceptionInfo{};
    exceptionInfo.sqeType = 9;
    exceptionInfo.errorCode = 0x1234;
    exceptionInfo.u1.info[0].status = 0x5;
    HcommExceptionInfo info{};

    HcclCommTaskExceptionLite::GetInstance().FillExceptionInfo(info, exceptionInfo);

    EXPECT_EQ(info.expandInfo.detail.starsInfo.statusMerged, 0x34u);
}

TEST_F(TaskErrMsgTest, Ut_FillExceptionInfo_When_DeviceTypeQueryFailed_Expect_InvalidStatusMerged)
{
    g_taskErrMsgDevTypeRet = HCCL_E_INTERNAL;
    rtLogicCqReport_t exceptionInfo{};
    exceptionInfo.sqeType = 9;
    exceptionInfo.errorCode = 0x1234;
    exceptionInfo.u1.info[0].status = 0x5;
    HcommExceptionInfo info{};

    HcclCommTaskExceptionLite::GetInstance().FillExceptionInfo(info, exceptionInfo);

    EXPECT_EQ(info.expandInfo.detail.starsInfo.statusMerged, 0xFFu);
}

TEST_F(TaskErrMsgTest, Ut_GenerateTaskErrMsg_When_Sdma_Expect_BasicDmaFieldsSet)
{
    auto taskInfo = MakeDfxTaskInfo(static_cast<u8>(Hccl::TaskParamTypeVal::TASK_SDMA));
    taskInfo.linkType = static_cast<u8>(Hccl::DfxLinkType::ROCE);
    auto exceptionInfo = MakeExceptionInfo();
    Hccl::ErrorMessageReport errMsgInfo{};

    HcclCommTaskExceptionLite::GetInstance().GenerateTaskErrMsg(taskInfo, errMsgInfo, exceptionInfo);

    EXPECT_EQ(errMsgInfo.linkType, Hccl::DfxLinkType::ROCE);
    EXPECT_EQ(errMsgInfo.reduceType, 255u);
}

TEST_F(TaskErrMsgTest, Ut_GetTaskParam_When_NotifyWait_Expect_NotifyFieldsSet)
{
    Hccl::ErrorMessageReport errMsgInfo{};
    errMsgInfo.taskType = Hccl::TaskParamType::TASK_NOTIFY_WAIT;
    errMsgInfo.notifyId = 100;
    errMsgInfo.notifyValue = 200;

    Hccl::TaskParam taskParam{};
    taskParam.taskType = errMsgInfo.taskType;
    GetTaskParam(taskParam, errMsgInfo);

    EXPECT_EQ(taskParam.taskPara.Notify.notifyID, 100u);
    EXPECT_EQ(taskParam.taskPara.Notify.value, 200u);
}

TEST_F(TaskErrMsgTest, Ut_GetTaskParam_When_NotifyRecord_Expect_NotifyFieldsSet)
{
    Hccl::ErrorMessageReport errMsgInfo{};
    errMsgInfo.taskType = Hccl::TaskParamType::TASK_NOTIFY_RECORD;
    errMsgInfo.notifyId = 300;
    errMsgInfo.notifyValue = 400;

    Hccl::TaskParam taskParam{};
    taskParam.taskType = errMsgInfo.taskType;
    GetTaskParam(taskParam, errMsgInfo);

    EXPECT_EQ(taskParam.taskPara.Notify.notifyID, 300u);
    EXPECT_EQ(taskParam.taskPara.Notify.value, 400u);
}

TEST_F(TaskErrMsgTest, Ut_GetTaskParam_When_UbReduceInline_Expect_ReduceFieldsSet)
{
    Hccl::ErrorMessageReport errMsgInfo{};
    errMsgInfo.taskType = Hccl::TaskParamType::TASK_UB_REDUCE_INLINE;
    errMsgInfo.notifyId = 500;
    errMsgInfo.notifyValue = 600;
    errMsgInfo.linkType = Hccl::DfxLinkType::HCCS;
    errMsgInfo.size = 1024;
    errMsgInfo.taskSrcAddr = 0x1000;
    errMsgInfo.taskDstAddr = 0x2000;

    Hccl::TaskParam taskParam{};
    taskParam.taskType = errMsgInfo.taskType;
    GetTaskParam(taskParam, errMsgInfo);

    EXPECT_EQ(taskParam.taskPara.Reduce.notifyID, 500u);
    EXPECT_EQ(taskParam.taskPara.Reduce.notifyValue, 600u);
    EXPECT_EQ(taskParam.taskPara.Reduce.linkType, Hccl::DfxLinkType::HCCS);
    EXPECT_EQ(taskParam.taskPara.Reduce.size, 1024u);
    EXPECT_EQ(taskParam.taskPara.Reduce.src, reinterpret_cast<void*>(0x1000));
    EXPECT_EQ(taskParam.taskPara.Reduce.dst, reinterpret_cast<void*>(0x2000));
}

TEST_F(TaskErrMsgTest, Ut_GetTaskParam_When_WriteReduceWithNotify_Expect_ReduceFieldsSet)
{
    Hccl::ErrorMessageReport errMsgInfo{};
    errMsgInfo.taskType = Hccl::TaskParamType::TASK_WRITE_REDUCE_WITH_NOTIFY;
    errMsgInfo.notifyId = 700;
    errMsgInfo.notifyValue = 800;

    Hccl::TaskParam taskParam{};
    taskParam.taskType = errMsgInfo.taskType;
    GetTaskParam(taskParam, errMsgInfo);

    EXPECT_EQ(taskParam.taskPara.Reduce.notifyID, 700u);
    EXPECT_EQ(taskParam.taskPara.Reduce.notifyValue, 800u);
}

TEST_F(TaskErrMsgTest, Ut_GetTaskParam_When_ReduceInline_Expect_OnlyReduceTypeSet)
{
    Hccl::ErrorMessageReport errMsgInfo{};
    errMsgInfo.taskType = Hccl::TaskParamType::TASK_REDUCE_INLINE;
    errMsgInfo.reduceType = static_cast<uint32_t>(HcclReduceOp::HCCL_REDUCE_PROD);

    Hccl::TaskParam taskParam{};
    taskParam.taskType = errMsgInfo.taskType;
    GetTaskParam(taskParam, errMsgInfo);

    EXPECT_EQ(taskParam.taskPara.Reduce.reduceOp, HcclReduceOp::HCCL_REDUCE_PROD);
    EXPECT_EQ(taskParam.taskPara.Reduce.notifyID, 0u);
    EXPECT_EQ(taskParam.taskPara.Reduce.notifyValue, 0u);
}

TEST_F(TaskErrMsgTest, Ut_GetTaskParam_When_UbInlineWrite_Expect_DmaFieldsSet)
{
    Hccl::ErrorMessageReport errMsgInfo{};
    errMsgInfo.taskType = Hccl::TaskParamType::TASK_UB_INLINE_WRITE;
    errMsgInfo.notifyId = 1100;
    errMsgInfo.notifyValue = 1200;
    errMsgInfo.linkType = Hccl::DfxLinkType::ROCE;
    errMsgInfo.size = 4096;
    errMsgInfo.taskSrcAddr = 0x3000;
    errMsgInfo.taskDstAddr = 0x4000;

    Hccl::TaskParam taskParam{};
    taskParam.taskType = errMsgInfo.taskType;
    GetTaskParam(taskParam, errMsgInfo);

    EXPECT_EQ(taskParam.taskPara.DMA.notifyID, 1100u);
    EXPECT_EQ(taskParam.taskPara.DMA.notifyValue, 1200u);
    EXPECT_EQ(taskParam.taskPara.DMA.linkType, Hccl::DfxLinkType::ROCE);
    EXPECT_EQ(taskParam.taskPara.DMA.size, 4096u);
    EXPECT_EQ(taskParam.taskPara.DMA.src, reinterpret_cast<void*>(0x3000));
    EXPECT_EQ(taskParam.taskPara.DMA.dst, reinterpret_cast<void*>(0x4000));
}

TEST_F(TaskErrMsgTest, Ut_GetTaskParam_When_WriteWithNotify_Expect_DmaFieldsSet)
{
    Hccl::ErrorMessageReport errMsgInfo{};
    errMsgInfo.taskType = Hccl::TaskParamType::TASK_WRITE_WITH_NOTIFY;
    errMsgInfo.notifyId = 1300;
    errMsgInfo.notifyValue = 1400;

    Hccl::TaskParam taskParam{};
    taskParam.taskType = errMsgInfo.taskType;
    GetTaskParam(taskParam, errMsgInfo);

    EXPECT_EQ(taskParam.taskPara.DMA.notifyID, 1300u);
    EXPECT_EQ(taskParam.taskPara.DMA.notifyValue, 1400u);
}

TEST_F(TaskErrMsgTest, Ut_GetTaskParam_When_Ub_Expect_UbFieldsSet)
{
    Hccl::ErrorMessageReport errMsgInfo{};
    errMsgInfo.taskType = Hccl::TaskParamType::TASK_UB;
    errMsgInfo.linkType = Hccl::DfxLinkType::UB;
    errMsgInfo.size = 2048;
    errMsgInfo.taskSrcAddr = 0x1000;
    errMsgInfo.taskDstAddr = 0x2000;

    Hccl::TaskParam taskParam{};
    taskParam.taskType = errMsgInfo.taskType;
    GetTaskParam(taskParam, errMsgInfo);

    EXPECT_EQ(taskParam.taskPara.DMA.notifyID, 0u);
    EXPECT_EQ(taskParam.taskPara.DMA.notifyValue, 0u);
    EXPECT_EQ(taskParam.taskPara.DMA.linkType, Hccl::DfxLinkType::UB);
    EXPECT_EQ(taskParam.taskPara.DMA.size, 2048u);
    EXPECT_EQ(taskParam.taskPara.DMA.src, reinterpret_cast<void*>(0x1000));
    EXPECT_EQ(taskParam.taskPara.DMA.dst, reinterpret_cast<void*>(0x2000));
}

TEST_F(TaskErrMsgTest, Ut_GetTaskParam_When_Sdma_Expect_BasicDmaFieldsSet)
{
    Hccl::ErrorMessageReport errMsgInfo{};
    errMsgInfo.taskType = Hccl::TaskParamType::TASK_SDMA;
    errMsgInfo.linkType = Hccl::DfxLinkType::ROCE;
    errMsgInfo.size = 8192;
    errMsgInfo.taskSrcAddr = 0x5000;
    errMsgInfo.taskDstAddr = 0x6000;

    Hccl::TaskParam taskParam{};
    taskParam.taskType = errMsgInfo.taskType;
    GetTaskParam(taskParam, errMsgInfo);

    EXPECT_EQ(taskParam.taskPara.DMA.notifyID, 0u);
    EXPECT_EQ(taskParam.taskPara.DMA.notifyValue, 0u);
    EXPECT_EQ(taskParam.taskPara.DMA.linkType, Hccl::DfxLinkType::ROCE);
    EXPECT_EQ(taskParam.taskPara.DMA.size, 8192u);
    EXPECT_EQ(taskParam.taskPara.DMA.src, reinterpret_cast<void*>(0x5000));
    EXPECT_EQ(taskParam.taskPara.DMA.dst, reinterpret_cast<void*>(0x6000));
}
