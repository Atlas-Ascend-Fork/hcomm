/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>

#include <cstring>
#include <limits>
#include <utility>

#include "hcomm_result.h"

namespace {
class HcommGetErrorStringTest : public testing::Test {
public:
    void SetUp() override {}
    void TearDown() override {}
};

// HcommResultDef 定义的 0~6 错误码
const std::pair<HcommResult, const char*> g_errorStringCases[] = {
    {HCOMM_SUCCESS, "no error"},
    {HCOMM_E_PARA, "parameter error"},
    {HCOMM_E_PTR, "empty pointer"},
    {HCOMM_E_MEMORY, "memory error"},
    {HCOMM_E_INTERNAL, "internal error"},
    {HCOMM_E_NOT_SUPPORT, "not support feature"},
    {HCOMM_E_NOT_FOUND, "not found specific resource"},
};
} // namespace

TEST_F(HcommGetErrorStringTest, Ut_HcommGetErrorString_When_DefinedCode_Expect_ReturnMatchedString)
{
    for (const auto& errCase : g_errorStringCases) {
        const char* ret = HcommGetErrorString(errCase.first);
        EXPECT_EQ(strcmp(ret, errCase.second), 0) << "code[" << errCase.first << "]";
    }
}

TEST_F(HcommGetErrorStringTest, Ut_HcommGetErrorString_When_UndefinedCode_Expect_ReturnUnknownError)
{
    EXPECT_EQ(strcmp(HcommGetErrorString(static_cast<HcommResult>(-1)), "unknown error"), 0);
    EXPECT_EQ(strcmp(HcommGetErrorString(static_cast<HcommResult>(7)), "unknown error"), 0);
    EXPECT_EQ(strcmp(HcommGetErrorString(static_cast<HcommResult>(24)), "unknown error"), 0);
    EXPECT_EQ(strcmp(HcommGetErrorString(static_cast<HcommResult>(1041)), "unknown error"), 0);
    EXPECT_EQ(strcmp(HcommGetErrorString(std::numeric_limits<HcommResult>::max()), "unknown error"), 0);
    EXPECT_EQ(strcmp(HcommGetErrorString(std::numeric_limits<HcommResult>::min()), "unknown error"), 0);
}
