/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <memory>
#include <stdexcept>
#include <string>

#include "gtest/gtest.h"
#include "log.h"

namespace {

#define UT_LAMBDA_910_BUFFER_PTR targetPtr
#define UT_LAMBDA_910_SMART_PTR smartPtr

HcclResult NormalChkRet910(HcclResult retVal)
{
    CHK_RET(retVal);
    return HCCL_SUCCESS;
}

HcclResult LambdaChkRet910(HcclResult retVal)
{
    return [retVal, func = __func__]() -> HcclResult {
        CHK_RET(retVal, func);
        return HCCL_SUCCESS;
    }();
}

HcclResult NormalChkPtrNull910(void* targetPtr)
{
    CHK_PTR_NULL(UT_LAMBDA_910_BUFFER_PTR);
    return HCCL_SUCCESS;
}

HcclResult LambdaChkPtrNull910(void* targetPtr)
{
    return [targetPtr, func = __func__]() -> HcclResult {
        CHK_PTR_NULL(UT_LAMBDA_910_BUFFER_PTR, func);
        return HCCL_SUCCESS;
    }();
}

HcclResult NormalChkSmartPtrNull910(const std::shared_ptr<int>& smartPtr)
{
    CHK_SMART_PTR_NULL(UT_LAMBDA_910_SMART_PTR);
    return HCCL_SUCCESS;
}

HcclResult LambdaChkSmartPtrNull910(const std::shared_ptr<int>& smartPtr)
{
    return [&smartPtr, func = __func__]() -> HcclResult {
        CHK_SMART_PTR_NULL(UT_LAMBDA_910_SMART_PTR, func);
        return HCCL_SUCCESS;
    }();
}

void NormalChkPrt910(HcclResult retVal) { CHK_PRT(retVal); }

void LambdaChkPrt910(HcclResult retVal)
{
    [retVal, func = __func__]() {
        CHK_PRT(retVal, func);
    }();
}

HcclResult NormalExceptionCatch910()
{
    HcclResult ret = HCCL_SUCCESS;
    EXCEPTION_CATCH(throw std::runtime_error("normal 910 err"), ret = HCCL_E_INTERNAL);
    return ret;
}

HcclResult LambdaExceptionCatch910()
{
    HcclResult ret = HCCL_SUCCESS;
    [&ret, func = __func__]() {
        EXCEPTION_CATCH(throw std::runtime_error("lambda 910 err"), ret = HCCL_E_INTERNAL, func);
    }();
    return ret;
}

TEST(LambdaLogMacro910Test, Ut_ChkRet_SingleAndDoubleArg_Expect_OuterFuncName)
{
    EXPECT_EQ(NormalChkRet910(HCCL_SUCCESS), HCCL_SUCCESS);
    EXPECT_EQ(LambdaChkRet910(HCCL_SUCCESS), HCCL_SUCCESS);
    EXPECT_EQ(LambdaChkRet910(HCCL_E_AGAIN), HCCL_E_AGAIN);

    testing::internal::CaptureStdout();
    HcclResult normalRet = NormalChkRet910(HCCL_E_INTERNAL);
    std::string normalOut = testing::internal::GetCapturedStdout();
    EXPECT_EQ(normalRet, HCCL_E_INTERNAL);
    EXPECT_NE(normalOut.find("[NormalChkRet910]call trace: hcclRet ->"), std::string::npos);

    testing::internal::CaptureStdout();
    HcclResult lambdaRet = LambdaChkRet910(HCCL_E_INTERNAL);
    std::string lambdaOut = testing::internal::GetCapturedStdout();
    EXPECT_EQ(lambdaRet, HCCL_E_INTERNAL);
    EXPECT_NE(lambdaOut.find("[LambdaChkRet910]call trace: hcclRet ->"), std::string::npos);
    EXPECT_EQ(lambdaOut.find("operator()"), std::string::npos);
}

TEST(LambdaLogMacro910Test, Ut_ChkPtrNull_SingleAndDoubleArg_Expect_OuterFuncNameAndMacroName)
{
    int dummy = 1;
    EXPECT_EQ(NormalChkPtrNull910(&dummy), HCCL_SUCCESS);
    EXPECT_EQ(LambdaChkPtrNull910(&dummy), HCCL_SUCCESS);

    testing::internal::CaptureStdout();
    HcclResult normalRet = NormalChkPtrNull910(nullptr);
    std::string normalOut = testing::internal::GetCapturedStdout();
    EXPECT_EQ(normalRet, HCCL_E_PTR);
    EXPECT_NE(normalOut.find("[NormalChkPtrNull910]errNo["), std::string::npos);
    EXPECT_NE(normalOut.find("ptr [UT_LAMBDA_910_BUFFER_PTR] is nullptr"), std::string::npos);

    testing::internal::CaptureStdout();
    HcclResult lambdaRet = LambdaChkPtrNull910(nullptr);
    std::string lambdaOut = testing::internal::GetCapturedStdout();
    EXPECT_EQ(lambdaRet, HCCL_E_PTR);
    EXPECT_NE(lambdaOut.find("[LambdaChkPtrNull910]errNo["), std::string::npos);
    EXPECT_NE(lambdaOut.find("ptr [UT_LAMBDA_910_BUFFER_PTR] is nullptr"), std::string::npos);
    EXPECT_EQ(lambdaOut.find("operator()"), std::string::npos);
}

TEST(LambdaLogMacro910Test, Ut_ChkPrt_SingleAndDoubleArg_Expect_OuterFuncName)
{
    NormalChkPrt910(HCCL_SUCCESS);
    LambdaChkPrt910(HCCL_SUCCESS);
    LambdaChkPrt910(HCCL_E_AGAIN);

    testing::internal::CaptureStdout();
    NormalChkPrt910(HCCL_E_INTERNAL);
    std::string normalOut = testing::internal::GetCapturedStdout();
    EXPECT_NE(normalOut.find("[NormalChkPrt910]call trace: ret ->"), std::string::npos);

    testing::internal::CaptureStdout();
    LambdaChkPrt910(HCCL_E_INTERNAL);
    std::string lambdaOut = testing::internal::GetCapturedStdout();
    EXPECT_NE(lambdaOut.find("[LambdaChkPrt910]call trace: ret ->"), std::string::npos);
    EXPECT_EQ(lambdaOut.find("operator()"), std::string::npos);
}

TEST(LambdaLogMacro910Test, Ut_ExceptionCatch_TwoAndThreeArg_Expect_OuterFuncName)
{
    testing::internal::CaptureStdout();
    HcclResult normalRet = NormalExceptionCatch910();
    std::string normalOut = testing::internal::GetCapturedStdout();
    EXPECT_EQ(normalRet, HCCL_E_INTERNAL);
    EXPECT_NE(normalOut.find("[NormalExceptionCatch910]Failed, exception caught:normal 910 err"), std::string::npos);

    testing::internal::CaptureStdout();
    HcclResult lambdaRet = LambdaExceptionCatch910();
    std::string lambdaOut = testing::internal::GetCapturedStdout();
    EXPECT_EQ(lambdaRet, HCCL_E_INTERNAL);
    EXPECT_NE(lambdaOut.find("[LambdaExceptionCatch910]Failed, exception caught:lambda 910 err"), std::string::npos);
    EXPECT_EQ(lambdaOut.find("operator()"), std::string::npos);
}

TEST(LambdaLogMacro910Test, Ut_ChkSmartPtrNull_SingleAndDoubleArg_Expect_OuterFuncNameAndMacroName)
{
    auto validPtr = std::make_shared<int>(1);
    std::shared_ptr<int> nullPtr;
    EXPECT_EQ(NormalChkSmartPtrNull910(validPtr), HCCL_SUCCESS);
    EXPECT_EQ(LambdaChkSmartPtrNull910(validPtr), HCCL_SUCCESS);

    testing::internal::CaptureStdout();
    HcclResult normalRet = NormalChkSmartPtrNull910(nullPtr);
    std::string normalOut = testing::internal::GetCapturedStdout();
    EXPECT_EQ(normalRet, HCCL_E_PTR);
    EXPECT_NE(normalOut.find("[NormalChkSmartPtrNull910]errNo["), std::string::npos);
    EXPECT_NE(normalOut.find("ptr [UT_LAMBDA_910_SMART_PTR] is nullptr"), std::string::npos);

    testing::internal::CaptureStdout();
    HcclResult lambdaRet = LambdaChkSmartPtrNull910(nullPtr);
    std::string lambdaOut = testing::internal::GetCapturedStdout();
    EXPECT_EQ(lambdaRet, HCCL_E_PTR);
    EXPECT_NE(lambdaOut.find("[LambdaChkSmartPtrNull910]errNo["), std::string::npos);
    EXPECT_NE(lambdaOut.find("ptr [UT_LAMBDA_910_SMART_PTR] is nullptr"), std::string::npos);
    EXPECT_EQ(lambdaOut.find("operator()"), std::string::npos);
}

#undef UT_LAMBDA_910_SMART_PTR
#undef UT_LAMBDA_910_BUFFER_PTR

} // namespace
