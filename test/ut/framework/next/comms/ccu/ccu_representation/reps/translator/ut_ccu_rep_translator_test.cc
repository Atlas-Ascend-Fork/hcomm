/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "ccu_ins_generator_v1.h"
#include "ccu_ins_generator_v2.h"
#include "ccu_rep_reference_manager_v1.h"
#include "ccu_rep_type_v1.h"
#include "ccu_api_exception.h"
#include "ccu_rep_load_v1.h"
#include "ccu_rep_load_var_v1.h"
#include "ccu_rep_store_v1.h"
#include "ccu_rep_store_var_v1.h"
#include "ccu_rep_loccpy_v1.h"
#include "src/base_comm/resources/ccu/ccu_kernel/ccu_kernel.h"
#include "src/base_comm/resources/ccu/ccu_microcode/ccu_microcode_v1.h"
#include "src/base_comm/resources/ccu/ccu_representation/reps/sync/ccu_rep_record_shared_notify.h"
#include "ccu_assist_v1.h"
#include <gtest/gtest.h>
#include <string>

namespace hcomm {
namespace CcuRep {

    extern uint32_t GetRelativeInstrId(uint32_t currentInstrId, uint32_t targetInstrId);

    namespace {

        class GetRelativeInstrIdTest : public ::testing::Test {};

        TEST_F(GetRelativeInstrIdTest, ForwardOffset)
        {
            EXPECT_EQ(GetRelativeInstrId(10, 20), 10u);
            EXPECT_EQ(GetRelativeInstrId(0, 1), 1u);
            EXPECT_EQ(GetRelativeInstrId(5, 100), 95u);
        }

        TEST_F(GetRelativeInstrIdTest, EqualIds) { EXPECT_EQ(GetRelativeInstrId(50, 50), 0x10000u); }

        TEST_F(GetRelativeInstrIdTest, BackwardOffset)
        {
            EXPECT_EQ(GetRelativeInstrId(20, 10), 0x10000u - 10u);
            EXPECT_EQ(GetRelativeInstrId(100, 5), 0x10000u - 95u);
        }

        TEST_F(GetRelativeInstrIdTest, WrapAround)
        {
            EXPECT_EQ(GetRelativeInstrId(0xFFFF, 0), 1u);
            EXPECT_EQ(GetRelativeInstrId(0xFFFF, 1), 2u);
            EXPECT_EQ(GetRelativeInstrId(1, 0xFFFF), 0x10000u - 2u);
        }

        class CcuInsGeneratorV2GetInstrCountTest : public ::testing::Test {
        protected:
            CcuInsGeneratorV2 insGen;
        };

        TEST_F(CcuInsGeneratorV2GetInstrCountTest, Nop) { EXPECT_EQ(insGen.GetInstrCount(CcuRepType::NOP), 1u); }

        TEST_F(CcuInsGeneratorV2GetInstrCountTest, Add) { EXPECT_GT(insGen.GetInstrCount(CcuRepType::ADD), 0u); }

        TEST_F(CcuInsGeneratorV2GetInstrCountTest, Assign) { EXPECT_GT(insGen.GetInstrCount(CcuRepType::ASSIGN), 0u); }

        TEST_F(CcuInsGeneratorV2GetInstrCountTest, Jump) { EXPECT_GT(insGen.GetInstrCount(CcuRepType::JUMP), 0u); }

        TEST_F(CcuInsGeneratorV2GetInstrCountTest, Load) { EXPECT_GT(insGen.GetInstrCount(CcuRepType::LOAD), 0u); }

        TEST_F(CcuInsGeneratorV2GetInstrCountTest, Shr) { EXPECT_EQ(insGen.GetInstrCount(CcuRepType::SHR), 1u); }

        TEST_F(CcuInsGeneratorV2GetInstrCountTest, Shl) { EXPECT_EQ(insGen.GetInstrCount(CcuRepType::SHL), 1u); }

        // 契约固化: 表值须等于翻译侧两分支实际发射条数(跨Die: AssignI+StoreXToMem+SetCKE; 本Die: SetCKE+2*Nop)
        TEST_F(CcuInsGeneratorV2GetInstrCountTest, RecordSharedNotify)
        {
            EXPECT_EQ(insGen.GetInstrCount(CcuRepType::RECORD_SHARED_NOTIFY), 3u);
        }

        // UINT8/UINT16 的 reduceDataType 编码为 3/4，A6硬件 reserved，V2翻译期拦截
        TEST_F(CcuInsGeneratorV2GetInstrCountTest, WriteReduce_Uint8DataType_Rejected)
        {
            CcuKernel kernel{};
            CcuRep::CcuRepWrite rep(
                &insGen, 0, CcuRep::RemoteAddr{}, CcuRep::LocalAddr{}, CcuRep::Variable{}, 3, 10,
                CcuRep::CompletedEvent{}, 1);
            CcuInstr instr{};
            CcuInstr* instrPtr = &instr;
            EXPECT_EQ(insGen.CcuRepWriteTranslate(&kernel, instrPtr, &rep), HcclResult::HCCL_E_PARA);
        }

        TEST_F(CcuInsGeneratorV2GetInstrCountTest, ReadReduce_Uint16DataType_Rejected)
        {
            CcuKernel kernel{};
            CcuRep::CcuRepRead rep(
                &insGen, 0, CcuRep::LocalAddr{}, CcuRep::RemoteAddr{}, CcuRep::Variable{}, 4, 8,
                CcuRep::CompletedEvent{}, 1);
            CcuInstr instr{};
            CcuInstr* instrPtr = &instr;
            EXPECT_EQ(insGen.CcuRepReadTranslate(&kernel, instrPtr, &rep), HcclResult::HCCL_E_PARA);
        }

        TEST_F(CcuInsGeneratorV2GetInstrCountTest, LocalReduce_Uint8DataType_Rejected)
        {
            CcuKernel kernel{};
            CcuRep::CcuRepLocCpy rep(
                &insGen, CcuRep::LocalAddr{}, CcuRep::LocalAddr{}, CcuRep::Variable{}, 3, 10, CcuRep::CompletedEvent{},
                1);
            CcuInstr instr{};
            CcuInstr* instrPtr = &instr;
            TransDep dep{};
            EXPECT_EQ(insGen.CcuRepLocCpyTranslate(&kernel, instrPtr, &rep, dep), HcclResult::HCCL_E_PARA);
        }

        // BufferReduce: Add 的 dataType=10~15 为 Reserved，V2翻译期拦截
        TEST_F(CcuInsGeneratorV2GetInstrCountTest, BufReduce_AddReservedDataType_Rejected)
        {
            CcuRepContext context;
            std::vector<CcuBuf> mem = {CcuBuf{&context}, CcuBuf{&context}};
            Variable len{&context};
            CompletedEvent sem{&context};
            CcuRep::CcuRepBufReduce rep(&insGen, mem, 2, 10, 0, CCU_REDUCE_SUM, sem, len, 1);
            CcuInstr instr{};
            CcuInstr* instrPtr = &instr;
            EXPECT_EQ(insGen.CcuRepBufReduceTranslate(nullptr, instrPtr, &rep), HcclResult::HCCL_E_PARA);
        }

        // BufferReduce: Max/Min 的 3~5 为 Reserved（HiF8=3 仅 Add 合法），V2翻译期拦截
        TEST_F(CcuInsGeneratorV2GetInstrCountTest, BufReduce_MaxReservedDataType_Rejected)
        {
            CcuRepContext context;
            std::vector<CcuBuf> mem = {CcuBuf{&context}, CcuBuf{&context}};
            Variable len{&context};
            CompletedEvent sem{&context};
            CcuRep::CcuRepBufReduce rep(&insGen, mem, 2, 3, 3, CCU_REDUCE_MAX, sem, len, 1);
            CcuInstr instr{};
            CcuInstr* instrPtr = &instr;
            EXPECT_EQ(insGen.CcuRepBufReduceTranslate(nullptr, instrPtr, &rep), HcclResult::HCCL_E_PARA);
        }

        // BufferReduce: SUM 下 UINT8(7) 为 CastEn NA 仅同精度，升精度输出需拦截
        TEST_F(CcuInsGeneratorV2GetInstrCountTest, BufReduce_SumNaCast_Rejected)
        {
            CcuRepContext context;
            std::vector<CcuBuf> mem = {CcuBuf{&context}, CcuBuf{&context}};
            Variable len{&context};
            CompletedEvent sem{&context};
            CcuRep::CcuRepBufReduce rep(&insGen, mem, 2, 7, 9, CCU_REDUCE_SUM, sem, len, 1);
            CcuInstr instr{};
            CcuInstr* instrPtr = &instr;
            EXPECT_EQ(insGen.CcuRepBufReduceTranslate(nullptr, instrPtr, &rep), HcclResult::HCCL_E_PARA);
        }

        // BufferReduce: SUM Int8(6) 升精度到 Fp32(0) 合法，校验 castEn/dataType 下发正确
        TEST_F(CcuInsGeneratorV2GetInstrCountTest, BufReduce_SumInt8ToFp32_Accepted)
        {
            CcuRepContext context;
            std::vector<CcuBuf> mem = {CcuBuf{&context}, CcuBuf{&context}};
            Variable len{&context};
            CompletedEvent sem{&context};
            CcuRep::CcuRepBufReduce rep(&insGen, mem, 2, 6, 0, CCU_REDUCE_SUM, sem, len, 1);
            CcuInstr instr{};
            CcuInstr* instrPtr = &instr;
            EXPECT_EQ(insGen.CcuRepBufReduceTranslate(nullptr, instrPtr, &rep), HcclResult::HCCL_SUCCESS);
            EXPECT_EQ(instr.v2.reduce.castEn, 0);
            EXPECT_EQ(instr.v2.reduce.dataType, 6);
        }

        // BufferReduce: SUM Int8(6) 升精度到 FP16(1)，断言 castEn 编码 1 档
        TEST_F(CcuInsGeneratorV2GetInstrCountTest, BufReduce_SumInt8ToFp16_Accepted)
        {
            CcuRepContext context;
            std::vector<CcuBuf> mem = {CcuBuf{&context}, CcuBuf{&context}};
            Variable len{&context};
            CompletedEvent sem{&context};
            CcuRep::CcuRepBufReduce rep(&insGen, mem, 2, 6, 1, CCU_REDUCE_SUM, sem, len, 1);
            CcuInstr instr{};
            CcuInstr* instrPtr = &instr;
            EXPECT_EQ(insGen.CcuRepBufReduceTranslate(nullptr, instrPtr, &rep), HcclResult::HCCL_SUCCESS);
            EXPECT_EQ(instr.v2.reduce.castEn, 1);
            EXPECT_EQ(instr.v2.reduce.dataType, 6);
        }

        // BufferReduce: SUM HiF8(3) 升精度到 BFP16(2)，断言 castEn 编码 2 档
        TEST_F(CcuInsGeneratorV2GetInstrCountTest, BufReduce_SumHif8ToBf16_Accepted)
        {
            CcuRepContext context;
            std::vector<CcuBuf> mem = {CcuBuf{&context}, CcuBuf{&context}};
            Variable len{&context};
            CompletedEvent sem{&context};
            CcuRep::CcuRepBufReduce rep(&insGen, mem, 2, 3, 2, CCU_REDUCE_SUM, sem, len, 1);
            CcuInstr instr{};
            CcuInstr* instrPtr = &instr;
            EXPECT_EQ(insGen.CcuRepBufReduceTranslate(nullptr, instrPtr, &rep), HcclResult::HCCL_SUCCESS);
            EXPECT_EQ(instr.v2.reduce.castEn, 2);
            EXPECT_EQ(instr.v2.reduce.dataType, 3);
        }

        // BufferReduce: SUM UINT8(7) 同精度（CastEn NA），断言 castEn 折算为 0
        TEST_F(CcuInsGeneratorV2GetInstrCountTest, BufReduce_SumUint8SamePrecision_Accepted)
        {
            CcuRepContext context;
            std::vector<CcuBuf> mem = {CcuBuf{&context}, CcuBuf{&context}};
            Variable len{&context};
            CompletedEvent sem{&context};
            CcuRep::CcuRepBufReduce rep(&insGen, mem, 2, 7, 7, CCU_REDUCE_SUM, sem, len, 1);
            CcuInstr instr{};
            CcuInstr* instrPtr = &instr;
            EXPECT_EQ(insGen.CcuRepBufReduceTranslate(nullptr, instrPtr, &rep), HcclResult::HCCL_SUCCESS);
            EXPECT_EQ(instr.v2.reduce.castEn, 0);
            EXPECT_EQ(instr.v2.reduce.dataType, 7);
        }

        // BufferReduce: FP16 输出仅限 {FP16, FP32}，FP16->BF16 拦截
        TEST_F(CcuInsGeneratorV2GetInstrCountTest, BufReduce_SumFp16ToBf16_Rejected)
        {
            CcuRepContext context;
            std::vector<CcuBuf> mem = {CcuBuf{&context}, CcuBuf{&context}};
            Variable len{&context};
            CompletedEvent sem{&context};
            CcuRep::CcuRepBufReduce rep(&insGen, mem, 2, 1, 2, CCU_REDUCE_SUM, sem, len, 1);
            CcuInstr instr{};
            CcuInstr* instrPtr = &instr;
            EXPECT_EQ(insGen.CcuRepBufReduceTranslate(nullptr, instrPtr, &rep), HcclResult::HCCL_E_PARA);
        }

        // BufferReduce: BF16 输出仅限 {BF16, FP32}，BF16->FP16 拦截
        TEST_F(CcuInsGeneratorV2GetInstrCountTest, BufReduce_SumBf16ToFp16_Rejected)
        {
            CcuRepContext context;
            std::vector<CcuBuf> mem = {CcuBuf{&context}, CcuBuf{&context}};
            Variable len{&context};
            CompletedEvent sem{&context};
            CcuRep::CcuRepBufReduce rep(&insGen, mem, 2, 2, 1, CCU_REDUCE_SUM, sem, len, 1);
            CcuInstr instr{};
            CcuInstr* instrPtr = &instr;
            EXPECT_EQ(insGen.CcuRepBufReduceTranslate(nullptr, instrPtr, &rep), HcclResult::HCCL_E_PARA);
        }

        // BufferReduce: 合法组合FP16(1)->FP32(0)，翻译层放行
        TEST_F(CcuInsGeneratorV2GetInstrCountTest, BufReduce_SumFp16ToFp32_Accepted)
        {
            CcuRepContext context;
            std::vector<CcuBuf> mem = {CcuBuf{&context}, CcuBuf{&context}};
            Variable len{&context};
            CompletedEvent sem{&context};
            CcuRep::CcuRepBufReduce rep(&insGen, mem, 2, 1, 0, CCU_REDUCE_SUM, sem, len, 1);
            CcuInstr instr{};
            CcuInstr* instrPtr = &instr;
            EXPECT_EQ(insGen.CcuRepBufReduceTranslate(nullptr, instrPtr, &rep), HcclResult::HCCL_SUCCESS);
            EXPECT_EQ(instr.v2.reduce.castEn, 0);
            EXPECT_EQ(instr.v2.reduce.dataType, 1);
        }

        // BufferReduce: Int8 使用 FP32 计算，输出限 {0,1,2}，同类型拦截
        TEST_F(CcuInsGeneratorV2GetInstrCountTest, BufReduce_SumInt8SamePrecision_Rejected)
        {
            CcuRepContext context;
            std::vector<CcuBuf> mem = {CcuBuf{&context}, CcuBuf{&context}};
            Variable len{&context};
            CompletedEvent sem{&context};
            CcuRep::CcuRepBufReduce rep(&insGen, mem, 2, 6, 6, CCU_REDUCE_SUM, sem, len, 1);
            CcuInstr instr{};
            CcuInstr* instrPtr = &instr;
            EXPECT_EQ(insGen.CcuRepBufReduceTranslate(nullptr, instrPtr, &rep), HcclResult::HCCL_E_PARA);
        }

        // BufferReduce: SUM FP8E4M3(4) 升精度到 FP16(1)，断言 castEn 编码 1 档
        TEST_F(CcuInsGeneratorV2GetInstrCountTest, BufReduce_SumFp8E4M3ToFp16_Accepted)
        {
            CcuRepContext context;
            std::vector<CcuBuf> mem = {CcuBuf{&context}, CcuBuf{&context}};
            Variable len{&context};
            CompletedEvent sem{&context};
            CcuRep::CcuRepBufReduce rep(&insGen, mem, 2, 4, 1, CCU_REDUCE_SUM, sem, len, 1);
            CcuInstr instr{};
            CcuInstr* instrPtr = &instr;
            EXPECT_EQ(insGen.CcuRepBufReduceTranslate(nullptr, instrPtr, &rep), HcclResult::HCCL_SUCCESS);
            EXPECT_EQ(instr.v2.reduce.castEn, 1);
            EXPECT_EQ(instr.v2.reduce.dataType, 4);
        }

        // BufferReduce: SUM FP8E5M2(5) 升精度到 BFP16(2)，断言 castEn 编码 2 档
        TEST_F(CcuInsGeneratorV2GetInstrCountTest, BufReduce_SumFp8E5M2ToBf16_Accepted)
        {
            CcuRepContext context;
            std::vector<CcuBuf> mem = {CcuBuf{&context}, CcuBuf{&context}};
            Variable len{&context};
            CompletedEvent sem{&context};
            CcuRep::CcuRepBufReduce rep(&insGen, mem, 2, 5, 2, CCU_REDUCE_SUM, sem, len, 1);
            CcuInstr instr{};
            CcuInstr* instrPtr = &instr;
            EXPECT_EQ(insGen.CcuRepBufReduceTranslate(nullptr, instrPtr, &rep), HcclResult::HCCL_SUCCESS);
            EXPECT_EQ(instr.v2.reduce.castEn, 2);
            EXPECT_EQ(instr.v2.reduce.dataType, 5);
        }

        // BufferReduce: MAX/Min 无 cast 语义，输出不等于输入拦截
        TEST_F(CcuInsGeneratorV2GetInstrCountTest, BufReduce_MaxFp32ToFp16_Rejected)
        {
            CcuRepContext context;
            std::vector<CcuBuf> mem = {CcuBuf{&context}, CcuBuf{&context}};
            Variable len{&context};
            CompletedEvent sem{&context};
            CcuRep::CcuRepBufReduce rep(&insGen, mem, 2, 0, 1, CCU_REDUCE_MAX, sem, len, 1);
            CcuInstr instr{};
            CcuInstr* instrPtr = &instr;
            EXPECT_EQ(insGen.CcuRepBufReduceTranslate(nullptr, instrPtr, &rep), HcclResult::HCCL_E_PARA);
        }

        // BufferReduce: MAX FP32(0) 同精度放行
        TEST_F(CcuInsGeneratorV2GetInstrCountTest, BufReduce_MaxFp32SamePrecision_Accepted)
        {
            CcuRepContext context;
            std::vector<CcuBuf> mem = {CcuBuf{&context}, CcuBuf{&context}};
            Variable len{&context};
            CompletedEvent sem{&context};
            CcuRep::CcuRepBufReduce rep(&insGen, mem, 2, 0, 0, CCU_REDUCE_MAX, sem, len, 1);
            CcuInstr instr{};
            CcuInstr* instrPtr = &instr;
            EXPECT_EQ(insGen.CcuRepBufReduceTranslate(nullptr, instrPtr, &rep), HcclResult::HCCL_SUCCESS);
            EXPECT_EQ(instr.v2.reduce.dataType, 0);
        }

        // BufferReduce: MIN INT8(6) 同精度放行
        TEST_F(CcuInsGeneratorV2GetInstrCountTest, BufReduce_MinInt8SamePrecision_Accepted)
        {
            CcuRepContext context;
            std::vector<CcuBuf> mem = {CcuBuf{&context}, CcuBuf{&context}};
            Variable len{&context};
            CompletedEvent sem{&context};
            CcuRep::CcuRepBufReduce rep(&insGen, mem, 2, 6, 6, CCU_REDUCE_MIN, sem, len, 1);
            CcuInstr instr{};
            CcuInstr* instrPtr = &instr;
            EXPECT_EQ(insGen.CcuRepBufReduceTranslate(nullptr, instrPtr, &rep), HcclResult::HCCL_SUCCESS);
            EXPECT_EQ(instr.v2.reduce.dataType, 6);
        }

        // 合法类型不拦截，并覆盖 4bit 编码域边界：合法 {0,1,2,5,6,7,8}，reserved {3,4} 及未定义 {9~15}
        TEST_F(CcuInsGeneratorV2GetInstrCountTest, InstrReduceDataType_FullDomain_Accepted)
        {
            for (uint16_t dataType : {0, 1, 2, 5, 6, 7, 8}) {
                EXPECT_EQ(CcuRep::CheckInstrReduceDataType(dataType), HcclResult::HCCL_SUCCESS);
            }
            for (uint16_t dataType : {3, 4, 9, 10, 11, 12, 13, 14, 15}) {
                EXPECT_EQ(CcuRep::CheckInstrReduceDataType(dataType), HcclResult::HCCL_E_PARA);
            }
        }

        // 合法 dataType 放行路径校验
        TEST_F(CcuInsGeneratorV2GetInstrCountTest, WriteReduce_Fp32DataType_Accepted)
        {
            CcuKernel kernel{};
            CcuRep::CcuRepWrite rep(
                &insGen, 0, CcuRep::RemoteAddr{}, CcuRep::LocalAddr{}, CcuRep::Variable{}, 7, 10,
                CcuRep::CompletedEvent{}, 1);
            CcuInstr instr{};
            CcuInstr* instrPtr = &instr;
            EXPECT_NE(insGen.CcuRepWriteTranslate(&kernel, instrPtr, &rep), HcclResult::HCCL_E_PARA);
        }

        TEST_F(CcuInsGeneratorV2GetInstrCountTest, ReadReduce_Fp32DataType_Accepted)
        {
            CcuKernel kernel{};
            CcuRep::CcuRepRead rep(
                &insGen, 0, CcuRep::LocalAddr{}, CcuRep::RemoteAddr{}, CcuRep::Variable{}, 7, 8,
                CcuRep::CompletedEvent{}, 1);
            CcuInstr instr{};
            CcuInstr* instrPtr = &instr;
            EXPECT_NE(insGen.CcuRepReadTranslate(&kernel, instrPtr, &rep), HcclResult::HCCL_E_PARA);
        }

        TEST_F(CcuInsGeneratorV2GetInstrCountTest, LocalReduce_Fp32DataType_Accepted)
        {
            CcuKernel kernel{};
            kernel.SetDieId(0);
            ASSERT_EQ(kernel.Add2ConstValue2VarMap({0}), HcclResult::HCCL_SUCCESS);
            CcuRep::CcuRepLocCpy rep(
                &insGen, CcuRep::LocalAddr{}, CcuRep::LocalAddr{}, CcuRep::Variable{}, 7, 10, CcuRep::CompletedEvent{},
                1);
            CcuInstr instr{};
            CcuInstr* instrPtr = &instr;
            TransDep dep{};
            EXPECT_EQ(insGen.CcuRepLocCpyTranslate(&kernel, instrPtr, &rep, dep), HcclResult::HCCL_SUCCESS);
            EXPECT_EQ(instr.v2.transMem.reduceDataType, 7);
            EXPECT_EQ(instr.v2.transMem.reduceOpCode, 10);
            EXPECT_EQ(instr.v2.transMem.udfEnable, 1);
        }

        class CcuInsGeneratorV1GetInstrCountTest : public ::testing::Test {
        protected:
            CcuInsGeneratorV1 insGen;
        };

        TEST_F(CcuInsGeneratorV1GetInstrCountTest, Nop) { EXPECT_EQ(insGen.GetInstrCount(CcuRepType::NOP), 1u); }

        TEST_F(CcuInsGeneratorV1GetInstrCountTest, Add) { EXPECT_GT(insGen.GetInstrCount(CcuRepType::ADD), 0u); }

        TEST_F(CcuInsGeneratorV1GetInstrCountTest, Mul_ThrowsException_WhenNotInTable)
        {
            EXPECT_THROW(insGen.GetInstrCount(CcuRepType::MUL), Hccl::CcuApiException);
        }

        TEST_F(CcuInsGeneratorV1GetInstrCountTest, Shr_ThrowsException_WhenNotInTable)
        {
            EXPECT_THROW(insGen.GetInstrCount(CcuRepType::SHR), Hccl::CcuApiException);
        }

        // UINT8/UINT16 的 reduceDataType 编码为 3/4，A5硬件 reserved，V1翻译期拦截
        TEST_F(CcuInsGeneratorV1GetInstrCountTest, WriteReduce_Uint8DataType_Rejected)
        {
            CcuRep::CcuRepWrite rep(
                &insGen, 0, CcuRep::RemoteAddr{}, CcuRep::LocalAddr{}, CcuRep::Variable{}, 3, 10,
                CcuRep::CompletedEvent{}, 1);
            CcuInstr instr{};
            CcuInstr* instrPtr = &instr;
            EXPECT_EQ(insGen.CcuRepWriteTranslate(nullptr, instrPtr, &rep), HcclResult::HCCL_E_PARA);
        }

        TEST_F(CcuInsGeneratorV1GetInstrCountTest, ReadReduce_Uint16DataType_Rejected)
        {
            CcuRep::CcuRepRead rep(
                &insGen, 0, CcuRep::LocalAddr{}, CcuRep::RemoteAddr{}, CcuRep::Variable{}, 4, 8,
                CcuRep::CompletedEvent{}, 1);
            CcuInstr instr{};
            CcuInstr* instrPtr = &instr;
            EXPECT_EQ(insGen.CcuRepReadTranslate(nullptr, instrPtr, &rep), HcclResult::HCCL_E_PARA);
        }

        TEST_F(CcuInsGeneratorV1GetInstrCountTest, LocalReduce_Uint8DataType_Rejected)
        {
            CcuRep::CcuRepLocCpy rep(
                &insGen, CcuRep::LocalAddr{}, CcuRep::LocalAddr{}, CcuRep::Variable{}, 3, 10, CcuRep::CompletedEvent{},
                1);
            CcuInstr instr{};
            CcuInstr* instrPtr = &instr;
            TransDep dep{};
            EXPECT_EQ(insGen.CcuRepLocCpyTranslate(nullptr, instrPtr, &rep, dep), HcclResult::HCCL_E_PARA);
        }

        // BufferReduce: Add 的 dataType=10~15 为 Reserved，V1翻译期拦截
        TEST_F(CcuInsGeneratorV1GetInstrCountTest, BufReduce_AddReservedDataType_Rejected)
        {
            CcuRepContext context;
            std::vector<CcuBuf> mem = {CcuBuf{&context}, CcuBuf{&context}};
            Variable len{&context};
            CompletedEvent sem{&context};
            CcuRep::CcuRepBufReduce rep(&insGen, mem, 2, 10, 0, CCU_REDUCE_SUM, sem, len, 1);
            CcuInstr instr{};
            CcuInstr* instrPtr = &instr;
            EXPECT_EQ(insGen.CcuRepBufReduceTranslate(nullptr, instrPtr, &rep), HcclResult::HCCL_E_PARA);
        }

        // BufferReduce: Max/Min 的 3~5 为 Reserved（HiF8=3 仅 Add 合法），V1翻译期拦截
        TEST_F(CcuInsGeneratorV1GetInstrCountTest, BufReduce_MaxReservedDataType_Rejected)
        {
            CcuRepContext context;
            std::vector<CcuBuf> mem = {CcuBuf{&context}, CcuBuf{&context}};
            Variable len{&context};
            CompletedEvent sem{&context};
            CcuRep::CcuRepBufReduce rep(&insGen, mem, 2, 3, 3, CCU_REDUCE_MAX, sem, len, 1);
            CcuInstr instr{};
            CcuInstr* instrPtr = &instr;
            EXPECT_EQ(insGen.CcuRepBufReduceTranslate(nullptr, instrPtr, &rep), HcclResult::HCCL_E_PARA);
        }

        // BufferReduce: SUM 下 UINT8(7) 为 CastEn NA 仅同精度，升精度输出拦截
        TEST_F(CcuInsGeneratorV1GetInstrCountTest, BufReduce_SumNaCast_Rejected)
        {
            CcuRepContext context;
            std::vector<CcuBuf> mem = {CcuBuf{&context}, CcuBuf{&context}};
            Variable len{&context};
            CompletedEvent sem{&context};
            CcuRep::CcuRepBufReduce rep(&insGen, mem, 2, 7, 9, CCU_REDUCE_SUM, sem, len, 1);
            CcuInstr instr{};
            CcuInstr* instrPtr = &instr;
            EXPECT_EQ(insGen.CcuRepBufReduceTranslate(nullptr, instrPtr, &rep), HcclResult::HCCL_E_PARA);
        }

        // BufferReduce: SUM Int8(6) 升精度到 Fp32(0) 合法，校验 castEn/dataType 下发正确
        TEST_F(CcuInsGeneratorV1GetInstrCountTest, BufReduce_SumInt8ToFp32_Accepted)
        {
            CcuRepContext context;
            std::vector<CcuBuf> mem = {CcuBuf{&context}, CcuBuf{&context}};
            Variable len{&context};
            CompletedEvent sem{&context};
            CcuRep::CcuRepBufReduce rep(&insGen, mem, 2, 6, 0, CCU_REDUCE_SUM, sem, len, 1);
            CcuInstr instr{};
            CcuInstr* instrPtr = &instr;
            EXPECT_EQ(insGen.CcuRepBufReduceTranslate(nullptr, instrPtr, &rep), HcclResult::HCCL_SUCCESS);
            EXPECT_EQ(instr.v1.add.castEn, 0);
            EXPECT_EQ(instr.v1.add.dataType, 6);
        }

        // BufferReduce: SUM Int8(6) 升精度到 FP16(1)，断言 castEn 编码 1 档
        TEST_F(CcuInsGeneratorV1GetInstrCountTest, BufReduce_SumInt8ToFp16_Accepted)
        {
            CcuRepContext context;
            std::vector<CcuBuf> mem = {CcuBuf{&context}, CcuBuf{&context}};
            Variable len{&context};
            CompletedEvent sem{&context};
            CcuRep::CcuRepBufReduce rep(&insGen, mem, 2, 6, 1, CCU_REDUCE_SUM, sem, len, 1);
            CcuInstr instr{};
            CcuInstr* instrPtr = &instr;
            EXPECT_EQ(insGen.CcuRepBufReduceTranslate(nullptr, instrPtr, &rep), HcclResult::HCCL_SUCCESS);
            EXPECT_EQ(instr.v1.add.castEn, 1);
            EXPECT_EQ(instr.v1.add.dataType, 6);
        }

        // BufferReduce: SUM HiF8(3) 升精度到 BFP16(2)，断言 castEn 编码 2 档
        TEST_F(CcuInsGeneratorV1GetInstrCountTest, BufReduce_SumHif8ToBf16_Accepted)
        {
            CcuRepContext context;
            std::vector<CcuBuf> mem = {CcuBuf{&context}, CcuBuf{&context}};
            Variable len{&context};
            CompletedEvent sem{&context};
            CcuRep::CcuRepBufReduce rep(&insGen, mem, 2, 3, 2, CCU_REDUCE_SUM, sem, len, 1);
            CcuInstr instr{};
            CcuInstr* instrPtr = &instr;
            EXPECT_EQ(insGen.CcuRepBufReduceTranslate(nullptr, instrPtr, &rep), HcclResult::HCCL_SUCCESS);
            EXPECT_EQ(instr.v1.add.castEn, 2);
            EXPECT_EQ(instr.v1.add.dataType, 3);
        }

        // BufferReduce: SUM UINT8(7) 同精度（CastEn NA），断言 castEn 折算为 0
        TEST_F(CcuInsGeneratorV1GetInstrCountTest, BufReduce_SumUint8SamePrecision_Accepted)
        {
            CcuRepContext context;
            std::vector<CcuBuf> mem = {CcuBuf{&context}, CcuBuf{&context}};
            Variable len{&context};
            CompletedEvent sem{&context};
            CcuRep::CcuRepBufReduce rep(&insGen, mem, 2, 7, 7, CCU_REDUCE_SUM, sem, len, 1);
            CcuInstr instr{};
            CcuInstr* instrPtr = &instr;
            EXPECT_EQ(insGen.CcuRepBufReduceTranslate(nullptr, instrPtr, &rep), HcclResult::HCCL_SUCCESS);
            EXPECT_EQ(instr.v1.add.castEn, 0);
            EXPECT_EQ(instr.v1.add.dataType, 7);
        }

        // BufferReduce: FP16 输出仅限 {FP16, FP32}，FP16->BF16 拦截
        TEST_F(CcuInsGeneratorV1GetInstrCountTest, BufReduce_SumFp16ToBf16_Rejected)
        {
            CcuRepContext context;
            std::vector<CcuBuf> mem = {CcuBuf{&context}, CcuBuf{&context}};
            Variable len{&context};
            CompletedEvent sem{&context};
            CcuRep::CcuRepBufReduce rep(&insGen, mem, 2, 1, 2, CCU_REDUCE_SUM, sem, len, 1);
            CcuInstr instr{};
            CcuInstr* instrPtr = &instr;
            EXPECT_EQ(insGen.CcuRepBufReduceTranslate(nullptr, instrPtr, &rep), HcclResult::HCCL_E_PARA);
        }

        // BufferReduce: BF16 输出仅限 {BF16, FP32}，BF16->FP16 拦截
        TEST_F(CcuInsGeneratorV1GetInstrCountTest, BufReduce_SumBf16ToFp16_Rejected)
        {
            CcuRepContext context;
            std::vector<CcuBuf> mem = {CcuBuf{&context}, CcuBuf{&context}};
            Variable len{&context};
            CompletedEvent sem{&context};
            CcuRep::CcuRepBufReduce rep(&insGen, mem, 2, 2, 1, CCU_REDUCE_SUM, sem, len, 1);
            CcuInstr instr{};
            CcuInstr* instrPtr = &instr;
            EXPECT_EQ(insGen.CcuRepBufReduceTranslate(nullptr, instrPtr, &rep), HcclResult::HCCL_E_PARA);
        }

        // BufferReduce: 合法组合FP16(1)->FP32(0)，翻译层放行
        TEST_F(CcuInsGeneratorV1GetInstrCountTest, BufReduce_SumFp16ToFp32_Accepted)
        {
            CcuRepContext context;
            std::vector<CcuBuf> mem = {CcuBuf{&context}, CcuBuf{&context}};
            Variable len{&context};
            CompletedEvent sem{&context};
            CcuRep::CcuRepBufReduce rep(&insGen, mem, 2, 1, 0, CCU_REDUCE_SUM, sem, len, 1);
            CcuInstr instr{};
            CcuInstr* instrPtr = &instr;
            EXPECT_EQ(insGen.CcuRepBufReduceTranslate(nullptr, instrPtr, &rep), HcclResult::HCCL_SUCCESS);
            EXPECT_EQ(instr.v1.add.castEn, 0);
            EXPECT_EQ(instr.v1.add.dataType, 1);
        }

        // BufferReduce: Int8 使用 FP32 计算，输出限 {0,1,2}，同类型拦截
        TEST_F(CcuInsGeneratorV1GetInstrCountTest, BufReduce_SumInt8SamePrecision_Rejected)
        {
            CcuRepContext context;
            std::vector<CcuBuf> mem = {CcuBuf{&context}, CcuBuf{&context}};
            Variable len{&context};
            CompletedEvent sem{&context};
            CcuRep::CcuRepBufReduce rep(&insGen, mem, 2, 6, 6, CCU_REDUCE_SUM, sem, len, 1);
            CcuInstr instr{};
            CcuInstr* instrPtr = &instr;
            EXPECT_EQ(insGen.CcuRepBufReduceTranslate(nullptr, instrPtr, &rep), HcclResult::HCCL_E_PARA);
        }

        // BufferReduce: SUM FP8E4M3(4) 升精度到 FP16(1)，断言 castEn 编码 1 档
        TEST_F(CcuInsGeneratorV1GetInstrCountTest, BufReduce_SumFp8E4M3ToFp16_Accepted)
        {
            CcuRepContext context;
            std::vector<CcuBuf> mem = {CcuBuf{&context}, CcuBuf{&context}};
            Variable len{&context};
            CompletedEvent sem{&context};
            CcuRep::CcuRepBufReduce rep(&insGen, mem, 2, 4, 1, CCU_REDUCE_SUM, sem, len, 1);
            CcuInstr instr{};
            CcuInstr* instrPtr = &instr;
            EXPECT_EQ(insGen.CcuRepBufReduceTranslate(nullptr, instrPtr, &rep), HcclResult::HCCL_SUCCESS);
            EXPECT_EQ(instr.v1.add.castEn, 1);
            EXPECT_EQ(instr.v1.add.dataType, 4);
        }

        // BufferReduce: SUM FP8E5M2(5) 升精度到 BFP16(2)，断言 castEn 编码 2 档
        TEST_F(CcuInsGeneratorV1GetInstrCountTest, BufReduce_SumFp8E5M2ToBf16_Accepted)
        {
            CcuRepContext context;
            std::vector<CcuBuf> mem = {CcuBuf{&context}, CcuBuf{&context}};
            Variable len{&context};
            CompletedEvent sem{&context};
            CcuRep::CcuRepBufReduce rep(&insGen, mem, 2, 5, 2, CCU_REDUCE_SUM, sem, len, 1);
            CcuInstr instr{};
            CcuInstr* instrPtr = &instr;
            EXPECT_EQ(insGen.CcuRepBufReduceTranslate(nullptr, instrPtr, &rep), HcclResult::HCCL_SUCCESS);
            EXPECT_EQ(instr.v1.add.castEn, 2);
            EXPECT_EQ(instr.v1.add.dataType, 5);
        }

        // BufferReduce: MAX/Min 无 cast 语义，输出不等于输入拦截
        TEST_F(CcuInsGeneratorV1GetInstrCountTest, BufReduce_MaxFp32ToFp16_Rejected)
        {
            CcuRepContext context;
            std::vector<CcuBuf> mem = {CcuBuf{&context}, CcuBuf{&context}};
            Variable len{&context};
            CompletedEvent sem{&context};
            CcuRep::CcuRepBufReduce rep(&insGen, mem, 2, 0, 1, CCU_REDUCE_MAX, sem, len, 1);
            CcuInstr instr{};
            CcuInstr* instrPtr = &instr;
            EXPECT_EQ(insGen.CcuRepBufReduceTranslate(nullptr, instrPtr, &rep), HcclResult::HCCL_E_PARA);
        }

        // BufferReduce: MAX FP32(0) 同精度放行
        TEST_F(CcuInsGeneratorV1GetInstrCountTest, BufReduce_MaxFp32SamePrecision_Accepted)
        {
            CcuRepContext context;
            std::vector<CcuBuf> mem = {CcuBuf{&context}, CcuBuf{&context}};
            Variable len{&context};
            CompletedEvent sem{&context};
            CcuRep::CcuRepBufReduce rep(&insGen, mem, 2, 0, 0, CCU_REDUCE_MAX, sem, len, 1);
            CcuInstr instr{};
            CcuInstr* instrPtr = &instr;
            EXPECT_EQ(insGen.CcuRepBufReduceTranslate(nullptr, instrPtr, &rep), HcclResult::HCCL_SUCCESS);
            EXPECT_EQ(instr.v1.max.dataType, 0);
        }

        // BufferReduce: MIN INT8(6) 同精度放行
        TEST_F(CcuInsGeneratorV1GetInstrCountTest, BufReduce_MinInt8SamePrecision_Accepted)
        {
            CcuRepContext context;
            std::vector<CcuBuf> mem = {CcuBuf{&context}, CcuBuf{&context}};
            Variable len{&context};
            CompletedEvent sem{&context};
            CcuRep::CcuRepBufReduce rep(&insGen, mem, 2, 6, 6, CCU_REDUCE_MIN, sem, len, 1);
            CcuInstr instr{};
            CcuInstr* instrPtr = &instr;
            EXPECT_EQ(insGen.CcuRepBufReduceTranslate(nullptr, instrPtr, &rep), HcclResult::HCCL_SUCCESS);
            EXPECT_EQ(instr.v1.min.dataType, 6);
        }

        // 合法类型不拦截，并覆盖 4bit 编码域边界：合法 {0,1,2,5,6,7,8}，reserved {3,4} 及未定义 {9~15}
        TEST_F(CcuInsGeneratorV1GetInstrCountTest, InstrReduceDataType_FullDomain_Accepted)
        {
            for (uint16_t dataType : {0, 1, 2, 5, 6, 7, 8}) {
                EXPECT_EQ(CcuRep::CheckInstrReduceDataType(dataType), HcclResult::HCCL_SUCCESS);
            }
            for (uint16_t dataType : {3, 4, 9, 10, 11, 12, 13, 14, 15}) {
                EXPECT_EQ(CcuRep::CheckInstrReduceDataType(dataType), HcclResult::HCCL_E_PARA);
            }
        }

        // 合法 dataType 放行路径校验
        TEST_F(CcuInsGeneratorV1GetInstrCountTest, WriteReduce_Fp32DataType_Accepted)
        {
            CcuRep::CcuRepWrite rep(
                &insGen, 0, CcuRep::RemoteAddr{}, CcuRep::LocalAddr{}, CcuRep::Variable{}, 7, 10,
                CcuRep::CompletedEvent{}, 1);
            CcuInstr instr{};
            CcuInstr* instrPtr = &instr;
            EXPECT_EQ(insGen.CcuRepWriteTranslate(nullptr, instrPtr, &rep), HcclResult::HCCL_E_INTERNAL);
        }

        TEST_F(CcuInsGeneratorV1GetInstrCountTest, ReadReduce_Fp32DataType_Accepted)
        {
            CcuRep::CcuRepRead rep(
                &insGen, 0, CcuRep::LocalAddr{}, CcuRep::RemoteAddr{}, CcuRep::Variable{}, 7, 8,
                CcuRep::CompletedEvent{}, 1);
            CcuInstr instr{};
            CcuInstr* instrPtr = &instr;
            EXPECT_EQ(insGen.CcuRepReadTranslate(nullptr, instrPtr, &rep), HcclResult::HCCL_E_INTERNAL);
        }

        TEST_F(CcuInsGeneratorV1GetInstrCountTest, LocalReduce_Fp32DataType_Accepted)
        {
            CcuRep::CcuRepLocCpy rep(
                &insGen, CcuRep::LocalAddr{}, CcuRep::LocalAddr{}, CcuRep::Variable{}, 7, 10, CcuRep::CompletedEvent{},
                1);
            CcuInstr instr{};
            CcuInstr* instrPtr = &instr;
            TransDep dep{};
            EXPECT_EQ(insGen.CcuRepLocCpyTranslate(nullptr, instrPtr, &rep, dep), HcclResult::HCCL_SUCCESS);
            EXPECT_EQ(instr.v1.transLocMemToRmtMem.reduceDataType, 7);
            EXPECT_EQ(instr.v1.transLocMemToRmtMem.reduceOpCode, 10);
        }

        class CcuRepReferenceManagerTest : public ::testing::Test {
        protected:
            std::unique_ptr<CcuRepReferenceManager> mgr;

            void SetUp() override { mgr = std::make_unique<CcuRepReferenceManager>(0); }
        };

        TEST_F(CcuRepReferenceManagerTest, Constructor_Normal) { EXPECT_NE(mgr, nullptr); }

        TEST_F(CcuRepReferenceManagerTest, GetResReq_Normal)
        {
            CcuResReq req = CcuRepReferenceManager::GetResReq(0);
            EXPECT_GT(req.xnReq[0], 0u);
        }

        TEST_F(CcuRepReferenceManagerTest, GetResReq_DifferentDieId)
        {
            CcuResReq req = CcuRepReferenceManager::GetResReq(1);
            EXPECT_GT(req.xnReq[1], 0u);
        }

        TEST_F(CcuRepReferenceManagerTest, GetFuncIn_Normal)
        {
            const auto& funcIn = mgr->GetFuncIn();
            EXPECT_EQ(funcIn.size(), static_cast<size_t>(FUNC_ARG_MAX));
        }

        TEST_F(CcuRepReferenceManagerTest, GetFuncOut_Normal)
        {
            const auto& funcOut = mgr->GetFuncOut();
            EXPECT_EQ(funcOut.size(), static_cast<size_t>(FUNC_ARG_MAX));
        }

        TEST_F(CcuRepReferenceManagerTest, GetFuncCall_Normal)
        {
            const Variable& funcCall = mgr->GetFuncCall();
            (void)funcCall;
        }

        TEST_F(CcuRepReferenceManagerTest, GetFuncRet_Layer0)
        {
            const Variable& ret = mgr->GetFuncRet(0);
            (void)ret;
        }

        TEST_F(CcuRepReferenceManagerTest, GetFuncRet_LayerMax)
        {
            const Variable& ret = mgr->GetFuncRet(FUNC_NEST_MAX);
            (void)ret;
        }

        TEST_F(CcuRepReferenceManagerTest, GetFuncRet_ExceedMax_ThrowsException)
        {
            EXPECT_THROW(mgr->GetFuncRet(FUNC_NEST_MAX + 1), Hccl::CcuApiException);
        }

        TEST_F(CcuRepReferenceManagerTest, GetRefBlock_NotExist_ThrowsException)
        {
            EXPECT_THROW(mgr->GetRefBlock("nonexistent"), Hccl::CcuApiException);
        }

        TEST_F(CcuRepReferenceManagerTest, SetRefBlock_ThenGetRefBlock_Success)
        {
            CcuInsGeneratorV2 insGen;
            auto block = std::make_shared<CcuRepBlock>(&insGen, "testLabel");
            EXPECT_EQ(mgr->SetRefBlock("testLabel", block), CcuResult::CCU_SUCCESS);
            auto result = mgr->GetRefBlock("testLabel");
            EXPECT_NE(result, nullptr);
        }

        TEST_F(CcuRepReferenceManagerTest, SetRefBlock_Duplicate_Expect_E_INTERNAL)
        {
            CcuInsGeneratorV2 insGen;
            auto block1 = std::make_shared<CcuRepBlock>(&insGen, "label1");
            auto block2 = std::make_shared<CcuRepBlock>(&insGen, "label1");
            EXPECT_EQ(mgr->SetRefBlock("label1", block1), CcuResult::CCU_SUCCESS);
            EXPECT_EQ(mgr->SetRefBlock("label1", block2), CcuResult::CCU_E_INTERNAL);
        }

        TEST_F(CcuRepReferenceManagerTest, SetRefBlock_DifferentLabels_Success)
        {
            CcuInsGeneratorV2 insGen;
            auto block1 = std::make_shared<CcuRepBlock>(&insGen, "label1");
            auto block2 = std::make_shared<CcuRepBlock>(&insGen, "label2");
            EXPECT_EQ(mgr->SetRefBlock("label1", block1), CcuResult::CCU_SUCCESS);
            EXPECT_EQ(mgr->SetRefBlock("label2", block2), CcuResult::CCU_SUCCESS);
            EXPECT_NE(mgr->GetRefBlock("label1"), nullptr);
            EXPECT_NE(mgr->GetRefBlock("label2"), nullptr);
        }

        TEST_F(CcuRepReferenceManagerTest, GetFuncAddr_NotExist_ThrowsException)
        {
            EXPECT_THROW(mgr->GetFuncAddr("nonexistent"), Hccl::CcuApiException);
        }

        TEST_F(CcuRepReferenceManagerTest, GetFuncAddr_WrongType_ThrowsException)
        {
            CcuInsGeneratorV2 insGen;
            auto block = std::make_shared<CcuRepBlock>(&insGen, "notFunc");
            EXPECT_EQ(mgr->SetRefBlock("notFunc", block), CcuResult::CCU_SUCCESS);
            EXPECT_THROW(mgr->GetFuncAddr("notFunc"), Hccl::CcuApiException);
        }

        TEST_F(CcuRepReferenceManagerTest, ClearRepReference_AfterClear_GetThrows)
        {
            CcuInsGeneratorV2 insGen;
            auto block = std::make_shared<CcuRepBlock>(&insGen, "label");
            EXPECT_EQ(mgr->SetRefBlock("label", block), CcuResult::CCU_SUCCESS);
            mgr->ClearRepReference();
            EXPECT_THROW(mgr->GetRefBlock("label"), Hccl::CcuApiException);
        }

        TEST_F(CcuRepReferenceManagerTest, ClearRepReference_ThenSetAgain_Success)
        {
            CcuInsGeneratorV2 insGen;
            auto block1 = std::make_shared<CcuRepBlock>(&insGen, "label");
            EXPECT_EQ(mgr->SetRefBlock("label", block1), CcuResult::CCU_SUCCESS);
            mgr->ClearRepReference();
            auto block2 = std::make_shared<CcuRepBlock>(&insGen, "label");
            EXPECT_EQ(mgr->SetRefBlock("label", block2), CcuResult::CCU_SUCCESS);
            EXPECT_NE(mgr->GetRefBlock("label"), nullptr);
        }

        TEST_F(CcuRepReferenceManagerTest, Dump_DoesNotCrash)
        {
            CcuInsGeneratorV2 insGen;
            auto block = std::make_shared<CcuRepBlock>(&insGen, "dumpLabel");
            EXPECT_EQ(mgr->SetRefBlock("dumpLabel", block), CcuResult::CCU_SUCCESS);
            mgr->Dump();
            SUCCEED();
        }

        TEST_F(CcuRepReferenceManagerTest, GetRes_Normal)
        {
            CcuRepResource res;
            mgr->GetRes(res);
            EXPECT_FALSE(res.variable[0].empty());
        }

        // A6 敏感常量(token)脱敏链路：PrepareConstValue 登记并挑出 token 标记 ->
        // IsSecConstValue 查询 -> 按 mission 装载的 secFlag 规则打标 -> ParseInstrV2 dump 脱敏
        class SecConstValueDumpTest : public ::testing::Test {
        protected:
            void SetUp() override
            {
                // dieId 默认 UINT32_MAX, 常量登记的 CreateVariable 按其索引资源账本, 须设合法值
                kernel.SetDieId(0);
            }
            CcuInsGeneratorV2 insGen;
            CcuKernel kernel;
        };

        TEST_F(SecConstValueDumpTest, SecConstValueDumpAsTokenInfo)
        {
            const uint64_t addr = 0x1000;
            const uint64_t tokenValue = 0xABCD1234;
            TransDep dep{};
            dep.memTokenInfo = tokenValue;

            // 登记路径: PrepareLoadConstValue 登记 {addr, memToken, size} 并把 memToken 挑进敏感集合
            CcuRepLoad rep(&insGen, addr, kernel.CreateVariableForRepBuild(), 2);
            EXPECT_EQ(insGen.PrepareConstValue(&rep, dep, &kernel), HcclResult::HCCL_SUCCESS);
            EXPECT_EQ(kernel.GetConstValue2VarMap().size(), 3u);
            EXPECT_TRUE(kernel.IsSecConstValue(tokenValue));
            EXPECT_FALSE(kernel.IsSecConstValue(addr));

            // 装载打标与 dump。规则与 CcuRepTranslator::CommonProcess 的 V2 常量装载一致。
            CcuInstr instrs[8]{};
            CcuInstr* instr = instrs;
            uint16_t curInstrId = 0;
            for (const auto& elem : kernel.GetConstValue2VarMap()) {
                const uint16_t secFlag = kernel.IsSecConstValue(elem.first) ? CCU_LOAD_TO_XN_SEC_INFO : 0;
                CcuV2::LoadImdToXn(instr++, elem.second.Id(), elem.first, secFlag);
                curInstrId++;
            }
            EXPECT_EQ(curInstrId, 3u);

            uint32_t secFlagCnt = 0;
            uint32_t plainCnt = 0;
            std::string secDump;
            std::string addrDump;
            for (uint16_t i = 0; i < curInstrId; i++) {
                EXPECT_EQ(instrs[i].header.type, 0x0); // LOAD_TYPE
                EXPECT_EQ(instrs[i].header.code, 0x2); // LOADIMDTOX_CODE
                if (instrs[i].v2.loadImdToX.immediate == tokenValue) {
                    EXPECT_EQ(instrs[i].v2.loadImdToX.secFlag, CCU_LOAD_TO_XN_SEC_INFO);
                    secFlagCnt++;
                    secDump = CcuV2::ParseInstrV2(&instrs[i]);
                } else {
                    EXPECT_EQ(instrs[i].v2.loadImdToX.secFlag, 0u);
                    plainCnt++;
                    if (instrs[i].v2.loadImdToX.immediate == addr) {
                        addrDump = CcuV2::ParseInstrV2(&instrs[i]);
                    }
                }
            }
            EXPECT_EQ(secFlagCnt, 1u); // 仅 token 一条打标
            EXPECT_EQ(plainCnt, 2u);   // addr + size 不打标

            // dump 断言: 敏感常量显示 tokenInfo 且明文不出现, 非敏感常量仍打印明文
            EXPECT_NE(secDump.find("tokenInfo"), std::string::npos);
            EXPECT_EQ(secDump.find("2882343476"), std::string::npos); // 明文 token(0xABCD1234) 不得出现
            EXPECT_NE(addrDump.find("4096"), std::string::npos);      // 0x1000 明文
            EXPECT_EQ(addrDump.find("tokenInfo"), std::string::npos);
        }

        // Prepare*ConstValue 按 rep 类型登记 token: 可低成本构造的 rep 类型逐个断言,
        // PrepareConstValue 后 token 应进入敏感集合(IsSecConstValue 为 true);
        // StoreVar 的 HSCB 分支不含 token, 敏感集合应为空
        TEST_F(SecConstValueDumpTest, PrepareConstValueMarksTokenForRepTypes)
        {
            const uint64_t tokenValue = 0xABCD1234;
            TransDep dep{};
            dep.memTokenInfo = tokenValue;

            // LOAD: 登记 {addr, token, size}, 敏感 {token}
            {
                CcuKernel kernel;
                kernel.SetDieId(0);
                CcuRepLoad rep(&insGen, 0x1000, kernel.CreateVariableForRepBuild(), 1);
                EXPECT_EQ(insGen.PrepareConstValue(&rep, dep, &kernel), HcclResult::HCCL_SUCCESS);
                EXPECT_TRUE(kernel.IsSecConstValue(tokenValue));
                EXPECT_EQ(kernel.GetConstValue2VarMap().size(), 3u);
            }
            // LOAD_VAR: 登记 {token, size}
            {
                CcuKernel kernel;
                kernel.SetDieId(0);
                CcuRepLoadVar rep(&insGen, kernel.CreateVariableForRepBuild(), kernel.CreateVariableForRepBuild(), 1);
                EXPECT_EQ(insGen.PrepareConstValue(&rep, dep, &kernel), HcclResult::HCCL_SUCCESS);
                EXPECT_TRUE(kernel.IsSecConstValue(tokenValue));
            }
            // STORE: 登记 {addr, token, size}
            {
                CcuKernel kernel;
                kernel.SetDieId(0);
                CcuRepStore rep(&insGen, kernel.CreateVariableForRepBuild(), 0x2000, 1);
                EXPECT_EQ(insGen.PrepareConstValue(&rep, dep, &kernel), HcclResult::HCCL_SUCCESS);
                EXPECT_TRUE(kernel.IsSecConstValue(tokenValue));
            }
            // STORE_VAR(非HSCB): 登记 {size, token}
            {
                CcuKernel kernel;
                kernel.SetDieId(0);
                CcuRepStoreVar rep(
                    &insGen, kernel.CreateVariableForRepBuild(), kernel.CreateVariableForRepBuild(), 1, false);
                EXPECT_EQ(insGen.PrepareConstValue(&rep, dep, &kernel), HcclResult::HCCL_SUCCESS);
                EXPECT_TRUE(kernel.IsSecConstValue(tokenValue));
            }
            // STORE_VAR(HSCB): 登记 {size}, 不含 token
            {
                CcuKernel kernel;
                kernel.SetDieId(0);
                CcuRepStoreVar rep(
                    &insGen, kernel.CreateVariableForRepBuild(), kernel.CreateVariableForRepBuild(), 1, true);
                EXPECT_EQ(insGen.PrepareConstValue(&rep, dep, &kernel), HcclResult::HCCL_SUCCESS);
                EXPECT_FALSE(kernel.IsSecConstValue(tokenValue));
            }
            // RECORD_SHARED_NOTIFY: 登记 {token, maskLen, mask}
            {
                CcuKernel kernel;
                kernel.SetDieId(0);
                LocalNotify notify;
                CcuRepRecordSharedNotify rep(&insGen, notify, 0xF);
                EXPECT_EQ(insGen.PrepareConstValue(&rep, dep, &kernel), HcclResult::HCCL_SUCCESS);
                EXPECT_TRUE(kernel.IsSecConstValue(tokenValue));
            }
            // LOCAL_CPY: 登记 {reserveChannalId}, 不含敏感 token
            {
                CcuKernel kernel;
                kernel.SetDieId(0);
                CcuRepContext context;
                Variable len{&context};
                CompletedEvent sem{&context};
                Address dstAddr;
                Variable dstToken;
                Address srcAddr;
                Variable srcToken;
                LocalAddr dst{dstAddr, dstToken};
                LocalAddr src{srcAddr, srcToken};
                CcuRepLocCpy rep(&insGen, dst, src, len, sem, 0xF);
                dep.reserveChannalId[0] = 0x1234;
                EXPECT_EQ(insGen.PrepareConstValue(&rep, dep, &kernel), HcclResult::HCCL_SUCCESS);
                EXPECT_EQ(kernel.GetConstValue2VarMap().size(), 1u);
                EXPECT_EQ(kernel.GetConstValue2VarMap().count(0x1234), 1u);
                EXPECT_FALSE(kernel.IsSecConstValue(tokenValue));
            }
            // LOCAL_REDUCE: 与 LOCAL_CPY 同路径, 登记 {reserveChannalId}, 不含敏感 token
            {
                CcuKernel kernel;
                kernel.SetDieId(0);
                CcuRepContext context;
                Variable len{&context};
                CompletedEvent sem{&context};
                Address dstAddr;
                Variable dstToken;
                Address srcAddr;
                Variable srcToken;
                LocalAddr dst{dstAddr, dstToken};
                LocalAddr src{srcAddr, srcToken};
                CcuRepLocCpy rep(&insGen, dst, src, len, 1, 2, sem, 0xF);
                dep.reserveChannalId[0] = 0x5678;
                EXPECT_EQ(insGen.PrepareConstValue(&rep, dep, &kernel), HcclResult::HCCL_SUCCESS);
                EXPECT_EQ(kernel.GetConstValue2VarMap().size(), 1u);
                EXPECT_EQ(kernel.GetConstValue2VarMap().count(0x5678), 1u);
                EXPECT_FALSE(kernel.IsSecConstValue(tokenValue));
            }
        }

    } // namespace
} // namespace CcuRep
} // namespace hcomm
