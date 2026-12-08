/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>

#include "gtest/gtest.h"
#include <mockcpp/mockcpp.hpp>

#include "ccu_dev_mgr_imp.h"
#include "ccu_comp.h"
#include "common/dev_type_utils_pub.h"
#include "unified_platform/ccu/ccu_device/ccu_component/ccu_component.h"

using namespace hcomm;

namespace {
// 960 → 开源流程（CcuComponent 取 XN/CKE 段 token）；950 等 → legacy 流程（整块 72M 的 token）
constexpr DevType OPEN_SOURCE_DEV_TYPE = DevType::DEV_TYPE_960;
constexpr DevType LEGACY_DEV_TYPE = DevType::DEV_TYPE_950;

DevType g_stubDevType = OPEN_SOURCE_DEV_TYPE;

HcclResult StubHrtGetDeviceType(DevType& devType)
{
    devType = g_stubDevType;
    return HCCL_SUCCESS;
}

// 两个分支的桩值刻意取不同值，分支走反时断言必然失败
constexpr uint64_t OPEN_SOURCE_TOKEN_ID = 0x1111ULL;
constexpr uint64_t OPEN_SOURCE_TOKEN_VALUE = 0x2222ULL;
constexpr uint64_t LEGACY_TOKEN_ID = 0x3333ULL;
constexpr uint64_t LEGACY_TOKEN_VALUE = 0x4444ULL;
} // namespace

class CcuDevMgrImpTest : public testing::Test {
protected:
    void SetUp() override
    {
        mockcpp::GlobalMockObject::verify();
        mockcpp::GlobalMockObject::reset();
        g_stubDevType = OPEN_SOURCE_DEV_TYPE;
        MOCKER(hrtGetDeviceType).stubs().will(invoke(StubHrtGetDeviceType));
    }

    void TearDown() override
    {
        mockcpp::GlobalMockObject::verify();
        mockcpp::GlobalMockObject::reset();
    }

    static void MockDeviceType(const DevType devType) { g_stubDevType = devType; }
};

TEST_F(CcuDevMgrImpTest, Ut_GetCcuResourceSpaceExchangeTokenInfo_When_OpenSource_Expect_ReturnComponentToken)
{
    MockDeviceType(OPEN_SOURCE_DEV_TYPE);
    MOCKER_CPP(&CcuComponent::GetCcuResourceSpaceSegTokenInfo)
        .stubs()
        .with(mockcpp::any(), mockcpp::any(), outBound(OPEN_SOURCE_TOKEN_ID), outBound(OPEN_SOURCE_TOKEN_VALUE))
        .will(returnValue(HcclResult::HCCL_SUCCESS));

    uint64_t tokenId = 0;
    uint64_t tokenValue = 0;
    EXPECT_EQ(CcuDevMgrImp::GetCcuResourceSpaceExchangeTokenInfo(0, 0, tokenId, tokenValue), HcclResult::HCCL_SUCCESS);
    EXPECT_EQ(tokenId, OPEN_SOURCE_TOKEN_ID);
    EXPECT_EQ(tokenValue, OPEN_SOURCE_TOKEN_VALUE);
}

TEST_F(CcuDevMgrImpTest, Ut_GetCcuResourceSpaceExchangeTokenInfo_When_Legacy_Expect_Return72MToken)
{
    MockDeviceType(LEGACY_DEV_TYPE);
    MOCKER_CPP(&Hccl::CcuComponent::GetCcuResourceSpaceTokenInfo)
        .stubs()
        .with(mockcpp::any(), outBound(LEGACY_TOKEN_ID), outBound(LEGACY_TOKEN_VALUE))
        .will(returnValue(HcclResult::HCCL_SUCCESS));

    uint64_t tokenId = 0;
    uint64_t tokenValue = 0;
    EXPECT_EQ(CcuDevMgrImp::GetCcuResourceSpaceExchangeTokenInfo(0, 0, tokenId, tokenValue), HcclResult::HCCL_SUCCESS);
    EXPECT_EQ(tokenId, LEGACY_TOKEN_ID);
    EXPECT_EQ(tokenValue, LEGACY_TOKEN_VALUE);
}

TEST_F(CcuDevMgrImpTest, Ut_GetCcuResourceSpaceTokenInfo_When_OpenSource_Expect_ReturnComponentToken)
{
    MockDeviceType(OPEN_SOURCE_DEV_TYPE);
    MOCKER_CPP(&CcuComponent::GetCcuResourceSpaceTokenInfo)
        .stubs()
        .with(mockcpp::any(), outBound(OPEN_SOURCE_TOKEN_ID), outBound(OPEN_SOURCE_TOKEN_VALUE))
        .will(returnValue(HcclResult::HCCL_SUCCESS));

    uint64_t tokenId = 0;
    uint64_t tokenValue = 0;
    EXPECT_EQ(CcuDevMgrImp::GetCcuResourceSpaceTokenInfo(0, 0, tokenId, tokenValue), HcclResult::HCCL_SUCCESS);
    EXPECT_EQ(tokenId, OPEN_SOURCE_TOKEN_ID);
    EXPECT_EQ(tokenValue, OPEN_SOURCE_TOKEN_VALUE);
}

TEST_F(CcuDevMgrImpTest, Ut_GetCcuResourceSpaceTokenInfo_When_Legacy_Expect_Return72MToken)
{
    MockDeviceType(LEGACY_DEV_TYPE);
    MOCKER_CPP(&Hccl::CcuComponent::GetCcuResourceSpaceTokenInfo)
        .stubs()
        .with(mockcpp::any(), outBound(LEGACY_TOKEN_ID), outBound(LEGACY_TOKEN_VALUE))
        .will(returnValue(HcclResult::HCCL_SUCCESS));

    uint64_t tokenId = 0;
    uint64_t tokenValue = 0;
    EXPECT_EQ(CcuDevMgrImp::GetCcuResourceSpaceTokenInfo(0, 0, tokenId, tokenValue), HcclResult::HCCL_SUCCESS);
    EXPECT_EQ(tokenId, LEGACY_TOKEN_ID);
    EXPECT_EQ(tokenValue, LEGACY_TOKEN_VALUE);
}

// 组件层失败码要原样上抛，不能被吞成成功
TEST_F(CcuDevMgrImpTest, Ut_GetCcuResourceSpaceExchangeTokenInfo_When_ComponentFail_Expect_PropagateError)
{
    MockDeviceType(OPEN_SOURCE_DEV_TYPE);
    MOCKER_CPP(&CcuComponent::GetCcuResourceSpaceSegTokenInfo).stubs().will(returnValue(HcclResult::HCCL_E_NOT_FOUND));

    uint64_t tokenId = 0;
    uint64_t tokenValue = 0;
    EXPECT_EQ(
        CcuDevMgrImp::GetCcuResourceSpaceExchangeTokenInfo(0, 0, tokenId, tokenValue), HcclResult::HCCL_E_NOT_FOUND);
}
