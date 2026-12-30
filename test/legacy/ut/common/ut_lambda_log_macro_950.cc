/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <memory>
#include <stdexcept>
#include <string>

#include "gtest/gtest.h"
#include "hccl_exception.h"
#include "log.h"

namespace {

#define UT_LAMBDA_950_BUFFER_PTR targetPtr
#define UT_LAMBDA_950_SMART_PTR smartPtr

HcclResult NormalChkRet950(HcclResult retVal)
{
    CHK_RET(retVal);
    return HcclResult::HCCL_SUCCESS;
}

HcclResult LambdaChkRet950(HcclResult retVal)
{
    return [retVal, func = __func__]() -> HcclResult {
        CHK_RET(retVal, func);
        return HcclResult::HCCL_SUCCESS;
    }();
}

HcclResult NormalChkPtrNull950(void* targetPtr)
{
    CHK_PTR_NULL(UT_LAMBDA_950_BUFFER_PTR);
    return HcclResult::HCCL_SUCCESS;
}

HcclResult LambdaChkPtrNull950(void* targetPtr)
{
    return [targetPtr, func = __func__]() -> HcclResult {
        CHK_PTR_NULL(UT_LAMBDA_950_BUFFER_PTR, func);
        return HcclResult::HCCL_SUCCESS;
    }();
}

HcclResult NormalChkSmartPtrNull950(const std::shared_ptr<int>& smartPtr)
{
    CHK_SMART_PTR_NULL(UT_LAMBDA_950_SMART_PTR);
    return HcclResult::HCCL_SUCCESS;
}

HcclResult LambdaChkSmartPtrNull950(const std::shared_ptr<int>& smartPtr)
{
    return [&smartPtr, func = __func__]() -> HcclResult {
        CHK_SMART_PTR_NULL(UT_LAMBDA_950_SMART_PTR, func);
        return HcclResult::HCCL_SUCCESS;
    }();
}

void NormalChkPrt950(HcclResult retVal) { CHK_PRT(retVal); }

void LambdaChkPrt950(HcclResult retVal)
{
    [retVal, func = __func__]() {
        CHK_PRT(retVal, func);
    }();
}

HcclResult NormalExceptionCatch950()
{
    HcclResult ret = HcclResult::HCCL_SUCCESS;
    EXCEPTION_CATCH(throw std::runtime_error("normal 950 err"), ret = HcclResult::HCCL_E_INTERNAL);
    return ret;
}

HcclResult LambdaExceptionCatch950()
{
    HcclResult ret = HcclResult::HCCL_SUCCESS;
    [&ret, func = __func__]() {
        EXCEPTION_CATCH(throw std::runtime_error("lambda 950 err"), ret = HcclResult::HCCL_E_INTERNAL, func);
    }();
    return ret;
}

HcclResult LambdaHcclExceptionCatch950()
{
    HcclResult ret = HcclResult::HCCL_SUCCESS;
    [&ret, func = __func__]() {
        EXCEPTION_CATCH(
            throw Hccl::HcclException(Hccl::ExceptionType::INTERNAL_EXCEPTION, "lambda 950 hccl err"),
            ret = HcclResult::HCCL_E_INTERNAL, func);
    }();
    return ret;
}

TEST(LambdaLogMacro950Test, Ut_ChkRet_SingleAndDoubleArg_Expect_OuterFuncName)
{
    EXPECT_EQ(NormalChkRet950(HcclResult::HCCL_SUCCESS), HcclResult::HCCL_SUCCESS);
    EXPECT_EQ(LambdaChkRet950(HcclResult::HCCL_SUCCESS), HcclResult::HCCL_SUCCESS);
    EXPECT_EQ(LambdaChkRet950(HcclResult::HCCL_E_AGAIN), HcclResult::HCCL_E_AGAIN);

    testing::internal::CaptureStdout();
    HcclResult normalRet = NormalChkRet950(HcclResult::HCCL_E_INTERNAL);
    std::string normalOut = testing::internal::GetCapturedStdout();
    EXPECT_EQ(normalRet, HcclResult::HCCL_E_INTERNAL);
    EXPECT_NE(normalOut.find("[NormalChkRet950]call trace: hcclRet ->"), std::string::npos);

    testing::internal::CaptureStdout();
    HcclResult lambdaRet = LambdaChkRet950(HcclResult::HCCL_E_INTERNAL);
    std::string lambdaOut = testing::internal::GetCapturedStdout();
    EXPECT_EQ(lambdaRet, HcclResult::HCCL_E_INTERNAL);
    EXPECT_NE(lambdaOut.find("[LambdaChkRet950]call trace: hcclRet ->"), std::string::npos);
    EXPECT_EQ(lambdaOut.find("operator()"), std::string::npos);
}

TEST(LambdaLogMacro950Test, Ut_ChkPtrNull_SingleAndDoubleArg_Expect_OuterFuncNameAndMacroName)
{
    int dummy = 1;
    EXPECT_EQ(NormalChkPtrNull950(&dummy), HcclResult::HCCL_SUCCESS);
    EXPECT_EQ(LambdaChkPtrNull950(&dummy), HcclResult::HCCL_SUCCESS);

    testing::internal::CaptureStdout();
    HcclResult normalRet = NormalChkPtrNull950(nullptr);
    std::string normalOut = testing::internal::GetCapturedStdout();
    EXPECT_EQ(normalRet, HcclResult::HCCL_E_PTR);
    EXPECT_NE(normalOut.find("[NormalChkPtrNull950]errNo["), std::string::npos);
    EXPECT_NE(normalOut.find("ptr [UT_LAMBDA_950_BUFFER_PTR] is NULL"), std::string::npos);

    testing::internal::CaptureStdout();
    HcclResult lambdaRet = LambdaChkPtrNull950(nullptr);
    std::string lambdaOut = testing::internal::GetCapturedStdout();
    EXPECT_EQ(lambdaRet, HcclResult::HCCL_E_PTR);
    EXPECT_NE(lambdaOut.find("[LambdaChkPtrNull950]errNo["), std::string::npos);
    EXPECT_NE(lambdaOut.find("ptr [UT_LAMBDA_950_BUFFER_PTR] is NULL"), std::string::npos);
    EXPECT_EQ(lambdaOut.find("operator()"), std::string::npos);
}

TEST(LambdaLogMacro950Test, Ut_ExceptionCatch_TwoAndThreeArg_Expect_OuterFuncName)
{
    testing::internal::CaptureStdout();
    HcclResult normalRet = NormalExceptionCatch950();
    std::string normalOut = testing::internal::GetCapturedStdout();
    EXPECT_EQ(normalRet, HcclResult::HCCL_E_INTERNAL);
    EXPECT_NE(normalOut.find("[NormalExceptionCatch950]Failed, exception caught:normal 950 err"), std::string::npos);

    testing::internal::CaptureStdout();
    HcclResult lambdaRet = LambdaExceptionCatch950();
    std::string lambdaOut = testing::internal::GetCapturedStdout();
    EXPECT_EQ(lambdaRet, HcclResult::HCCL_E_INTERNAL);
    EXPECT_NE(lambdaOut.find("[LambdaExceptionCatch950]Failed, exception caught:lambda 950 err"), std::string::npos);
    EXPECT_EQ(lambdaOut.find("operator()"), std::string::npos);

    testing::internal::CaptureStdout();
    HcclResult hcclExcRet = LambdaHcclExceptionCatch950();
    std::string hcclExcOut = testing::internal::GetCapturedStdout();
    EXPECT_EQ(hcclExcRet, HcclResult::HCCL_E_INTERNAL);
    EXPECT_NE(hcclExcOut.find("[LambdaHcclExceptionCatch950]Failed, exception caught:"), std::string::npos);
    EXPECT_EQ(hcclExcOut.find("operator()"), std::string::npos);
}

TEST(LambdaLogMacro950Test, Ut_ChkSmartPtrNull_SingleAndDoubleArg_Expect_OuterFuncNameAndMacroName)
{
    auto validPtr = std::make_shared<int>(1);
    std::shared_ptr<int> nullPtr;
    EXPECT_EQ(NormalChkSmartPtrNull950(validPtr), HcclResult::HCCL_SUCCESS);
    EXPECT_EQ(LambdaChkSmartPtrNull950(validPtr), HcclResult::HCCL_SUCCESS);

    testing::internal::CaptureStdout();
    HcclResult normalRet = NormalChkSmartPtrNull950(nullPtr);
    std::string normalOut = testing::internal::GetCapturedStdout();
    EXPECT_EQ(normalRet, HcclResult::HCCL_E_PTR);
    EXPECT_NE(normalOut.find("[NormalChkSmartPtrNull950]errNo["), std::string::npos);
    EXPECT_NE(normalOut.find("ptr [UT_LAMBDA_950_SMART_PTR] is nullptr"), std::string::npos);

    testing::internal::CaptureStdout();
    HcclResult lambdaRet = LambdaChkSmartPtrNull950(nullPtr);
    std::string lambdaOut = testing::internal::GetCapturedStdout();
    EXPECT_EQ(lambdaRet, HcclResult::HCCL_E_PTR);
    EXPECT_NE(lambdaOut.find("[LambdaChkSmartPtrNull950]errNo["), std::string::npos);
    EXPECT_NE(lambdaOut.find("ptr [UT_LAMBDA_950_SMART_PTR] is nullptr"), std::string::npos);
    EXPECT_EQ(lambdaOut.find("operator()"), std::string::npos);
}

TEST(LambdaLogMacro950Test, Ut_ChkPrt_SingleAndDoubleArg_Expect_OuterFuncName)
{
    NormalChkPrt950(HcclResult::HCCL_SUCCESS);
    LambdaChkPrt950(HcclResult::HCCL_SUCCESS);
    LambdaChkPrt950(HcclResult::HCCL_E_AGAIN);

    testing::internal::CaptureStdout();
    NormalChkPrt950(HcclResult::HCCL_E_INTERNAL);
    std::string normalOut = testing::internal::GetCapturedStdout();
    EXPECT_NE(normalOut.find("[NormalChkPrt950]call trace: ret ->"), std::string::npos);

    testing::internal::CaptureStdout();
    LambdaChkPrt950(HcclResult::HCCL_E_INTERNAL);
    std::string lambdaOut = testing::internal::GetCapturedStdout();
    EXPECT_NE(lambdaOut.find("[LambdaChkPrt950]call trace: ret ->"), std::string::npos);
    EXPECT_EQ(lambdaOut.find("operator()"), std::string::npos);
}

#undef UT_LAMBDA_950_SMART_PTR
#undef UT_LAMBDA_950_BUFFER_PTR

} // namespace
