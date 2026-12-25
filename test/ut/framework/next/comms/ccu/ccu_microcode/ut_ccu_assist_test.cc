/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "ccu_assist_v1.h"
#include "ccu_microcode_v1.h"
#include "ccu_api_exception.h"
#include <gtest/gtest.h>
#include <mockcpp/mockcpp.hpp>

namespace hcomm {
namespace CcuRep {
    namespace {

        class CcuAssistTest : public ::testing::Test {
        protected:
            void TearDown() override { GlobalMockObject::verify(); }
        };

        TEST_F(CcuAssistTest, GetLoopParam)
        {
            uint64_t loopCtxId = 5;
            uint64_t gsaOffset = 100;
            uint64_t loopIterNum = 200;
            uint64_t result = GetLoopParam(loopCtxId, gsaOffset, loopIterNum);

            EXPECT_GT(result, 0);
        }

        TEST_F(CcuAssistTest, GetLoopParam_ZeroInputs)
        {
            uint64_t result = GetLoopParam(0, 0, 0);
            EXPECT_EQ(result, 0);
        }

        TEST_F(CcuAssistTest, GetLoopParam_IterNumAtLimit) { EXPECT_EQ(GetLoopParam(0, 0, 8191), 8191ULL); }

        TEST_F(CcuAssistTest, GetLoopParam_IterNumOverLimit) { EXPECT_EQ(GetLoopParam(0, 0, 8192), 0ULL); }

        TEST_F(CcuAssistTest, GetLoopParam_AddrOffsetOverLimit)
        {
            EXPECT_EQ(GetLoopParam(0, uint64_t(1) << 32, 0), 0ULL);
        }

        TEST_F(CcuAssistTest, GetToken)
        {
            uint64_t tokenId = 10;
            uint64_t tokenValue = 0xABCD;
            uint64_t tokenValid = 1;
            uint64_t result = GetToken(tokenId, tokenValue, tokenValid);

            EXPECT_GT(result, 0);
        }

        TEST_F(CcuAssistTest, GetToken_ValidZero)
        {
            uint64_t result = GetToken(0, 0, 0);
            EXPECT_EQ(result, 0);
        }

        TEST_F(CcuAssistTest, GetToken_TokenIdAtLimit)
        {
            uint64_t tokenId = (uint64_t(1) << 20) - 1;
            EXPECT_EQ(GetToken(tokenId, 0, 1), (tokenId << 32) | (uint64_t(1) << 52));
        }

        TEST_F(CcuAssistTest, GetToken_TokenIdOverLimit) { EXPECT_EQ(GetToken(uint64_t(1) << 20, 0, 0), 0ULL); }

        TEST_F(CcuAssistTest, GetToken_TokenValueOverLimit) { EXPECT_EQ(GetToken(0, uint64_t(1) << 32, 0), 0ULL); }

        TEST_F(CcuAssistTest, GetParallelParam_AllFieldsAtLimit)
        {
            uint64_t expected = (uint64_t(127) << 55) | (uint64_t(127) << 48) | (uint64_t(127) << 41);
            EXPECT_EQ(GetParallelParam(127, 127, 127), expected);
        }

        TEST_F(CcuAssistTest, GetParallelParam_LoopNumOverLimit) { EXPECT_EQ(GetParallelParam(0, 0, 128), 0ULL); }

        TEST_F(CcuAssistTest, GetParallelParam_RepeatLoopIndexOverLimit)
        {
            EXPECT_EQ(GetParallelParam(0, 128, 0), 0ULL);
        }

        TEST_F(CcuAssistTest, GetParallelParamV2_AllFieldsAtLimit)
        {
            uint64_t expected = (uint64_t(511) << 19) | (uint64_t(511) << 10) | 1023ULL;
            EXPECT_EQ(GetParallelParamV2(511, 511, 1023), expected);
        }

        TEST_F(CcuAssistTest, GetParallelParamV2_LoopNumOverLimit) { EXPECT_EQ(GetParallelParamV2(0, 0, 1024), 0ULL); }

        TEST_F(CcuAssistTest, GetOffsetParam_AllFieldsAtLimit)
        {
            uint64_t addrOffset = (uint64_t(1) << 32) - 1;
            uint64_t expected = (addrOffset << 21) | (uint64_t(2047) << 10) | 1023ULL;
            EXPECT_EQ(GetOffsetParam(addrOffset, 2047, 1023), expected);
        }

        TEST_F(CcuAssistTest, GetOffsetParam_EventOffsetOverLimit) { EXPECT_EQ(GetOffsetParam(0, 0, 1024), 0ULL); }

        TEST_F(CcuAssistTest, GetOffsetParam_CcuBufferOffsetOverLimit) { EXPECT_EQ(GetOffsetParam(0, 2048, 0), 0ULL); }

        TEST_F(CcuAssistTest, GetCcuReduceType_SUM)
        {
            uint16_t result = GetCcuReduceType(Hccl::ReduceOp::SUM);
            EXPECT_EQ(result, CCU_REDUCE_SUM);
        }

        TEST_F(CcuAssistTest, GetCcuReduceType_MAX)
        {
            uint16_t result = GetCcuReduceType(Hccl::ReduceOp::MAX);
            EXPECT_EQ(result, CCU_REDUCE_MAX);
        }

        TEST_F(CcuAssistTest, GetCcuReduceType_MIN)
        {
            uint16_t result = GetCcuReduceType(Hccl::ReduceOp::MIN);
            EXPECT_EQ(result, CCU_REDUCE_MIN);
        }

        TEST_F(CcuAssistTest, GetCcuReduceType_Unsupported)
        {
            EXPECT_THROW(GetCcuReduceType(Hccl::ReduceOp::PROD), Hccl::CcuApiException);
        }

        TEST_F(CcuAssistTest, GetCcuDataType_FP32_SUM)
        {
            uint16_t result = GetCcuDataType(Hccl::DataType::FP32, Hccl::ReduceOp::SUM);
            EXPECT_EQ(result, 0);
        }

        TEST_F(CcuAssistTest, GetCcuDataType_FP16_SUM)
        {
            uint16_t result = GetCcuDataType(Hccl::DataType::FP16, Hccl::ReduceOp::SUM);
            EXPECT_EQ(result, 1);
        }

        TEST_F(CcuAssistTest, GetCcuDataType_INT32_SUM)
        {
            uint16_t result = GetCcuDataType(Hccl::DataType::INT32, Hccl::ReduceOp::SUM);
            EXPECT_EQ(result, 9);
        }

        TEST_F(CcuAssistTest, GetCcuDataType_FP32_MAX)
        {
            uint16_t result = GetCcuDataType(Hccl::DataType::FP32, Hccl::ReduceOp::MAX);
            EXPECT_EQ(result, 0);
        }

        TEST_F(CcuAssistTest, GetCcuDataType_INT32_MAX)
        {
            uint16_t result = GetCcuDataType(Hccl::DataType::INT32, Hccl::ReduceOp::MAX);
            EXPECT_EQ(result, 9);
        }

        TEST_F(CcuAssistTest, GetCcuDataType_UnsupportedType_SUM)
        {
            EXPECT_THROW(GetCcuDataType(Hccl::DataType::BF16_SAT, Hccl::ReduceOp::SUM), Hccl::CcuApiException);
        }

        TEST_F(CcuAssistTest, GetCcuDataType_UnsupportedType_MAX)
        {
            EXPECT_THROW(GetCcuDataType(Hccl::DataType::FP8E4M3, Hccl::ReduceOp::MAX), Hccl::CcuApiException);
        }

        TEST_F(CcuAssistTest, GetUBReduceType_SUM)
        {
            uint16_t result;
            EXPECT_EQ(GetUBReduceType(Hccl::ReduceOp::SUM, result), HcclResult::HCCL_SUCCESS);
            EXPECT_EQ(result, 10);
        }

        TEST_F(CcuAssistTest, GetUBReduceType_MAX)
        {
            uint16_t result;
            EXPECT_EQ(GetUBReduceType(Hccl::ReduceOp::MAX, result), HcclResult::HCCL_SUCCESS);
            EXPECT_EQ(result, 8);
        }

        TEST_F(CcuAssistTest, GetUBReduceType_MIN)
        {
            uint16_t result;
            EXPECT_EQ(GetUBReduceType(Hccl::ReduceOp::MIN, result), HcclResult::HCCL_SUCCESS);
            EXPECT_EQ(result, 9);
        }

        TEST_F(CcuAssistTest, GetUBReduceType_Unsupported)
        {
            uint16_t result;
            EXPECT_EQ(GetUBReduceType(Hccl::ReduceOp::PROD, result), HcclResult::HCCL_E_PARA);
        }

        TEST_F(CcuAssistTest, GetUBDataType_FP32)
        {
            uint16_t result;
            EXPECT_EQ(GetUBDataType(Hccl::DataType::FP32, result), HcclResult::HCCL_SUCCESS);
            EXPECT_EQ(result, 7);
        }

        TEST_F(CcuAssistTest, GetUBDataType_FP16)
        {
            uint16_t result;
            EXPECT_EQ(GetUBDataType(Hccl::DataType::FP16, result), HcclResult::HCCL_SUCCESS);
            EXPECT_EQ(result, 6);
        }

        TEST_F(CcuAssistTest, GetUBDataType_INT32)
        {
            uint16_t result;
            EXPECT_EQ(GetUBDataType(Hccl::DataType::INT32, result), HcclResult::HCCL_SUCCESS);
            EXPECT_EQ(result, 2);
        }

        TEST_F(CcuAssistTest, GetUBDataType_Unsupported)
        {
            uint16_t result;
            EXPECT_EQ(GetUBDataType(Hccl::DataType::HIF8, result), HcclResult::HCCL_E_PARA);
        }

    } // namespace
} // namespace CcuRep
} // namespace hcomm
