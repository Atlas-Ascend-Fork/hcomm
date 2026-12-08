/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "ccu_assist_v1.h"

#include "ccu_microcode_v1.h"

#include "hcomm_adapter_rts.h"

#include "exception_util.h"
#include "ccu_api_exception.h"

#include <set>

namespace hcomm {
namespace CcuRep {

    constexpr uint64_t SetBits(uint16_t start, uint16_t end)
    {
        return ((uint64_t(1) << (end - start + 1)) - uint64_t(1)) << start;
    }

    constexpr uint64_t SetBits(uint16_t end) { return ((uint64_t(1) << (end + 1)) - uint64_t(1)); }

    uint64_t GetLoopParam(uint64_t loopCtxId, uint64_t gsaOffset, uint64_t loopIterNum)
    {
        constexpr uint16_t ctxIdBitNum = 8;
        constexpr uint16_t ctxIdShiftBit = 45;
        constexpr uint16_t gsaBitNum = 32;
        constexpr uint16_t gsaShiftBit = 13;
        constexpr uint16_t loopNumBitNum = 13;
        constexpr uint16_t loopNumShiftBit = 0;
        return ((loopCtxId & SetBits(ctxIdBitNum)) << ctxIdShiftBit) | ((gsaOffset & SetBits(gsaBitNum)) << gsaShiftBit)
               | ((loopIterNum & SetBits(loopNumBitNum)) << loopNumShiftBit);
    }

    uint64_t GetParallelParam(uint64_t repeatNum, uint64_t repeatLoopIndex, uint64_t totalLoopNum)
    {
        constexpr uint16_t repeatBitNum = 7;
        constexpr uint16_t repeatNumShiftBit = 55;
        constexpr uint16_t repeatLoopBitNum = 7;
        constexpr uint16_t repeatLoopShiftBit = 48;
        constexpr uint16_t totalLoopBitNum = 7;
        constexpr uint16_t totalLoopShiftBit = 41;
        return ((repeatNum & SetBits(repeatBitNum)) << repeatNumShiftBit)
               | ((repeatLoopIndex & SetBits(repeatLoopBitNum)) << repeatLoopShiftBit)
               | ((totalLoopNum & SetBits(totalLoopBitNum)) << totalLoopShiftBit);
    }

    uint64_t GetParallelParamV2(uint64_t repeatNum, uint64_t repeatLoopIndex, uint64_t totalLoopNum)
    {
        constexpr uint16_t loopNumBitNum = 10;
        constexpr uint16_t loopNumShiftBit = 0;
        constexpr uint16_t repeatLoopBitNum = 9;
        constexpr uint16_t repeatLoopShiftBit = 10;
        constexpr uint16_t extendBitNum = 9;
        constexpr uint16_t extendShiftBit = 19;
        return ((totalLoopNum & SetBits(loopNumBitNum)) << loopNumShiftBit)
               | ((repeatLoopIndex & SetBits(repeatLoopBitNum)) << repeatLoopShiftBit)
               | ((repeatNum & SetBits(extendBitNum)) << extendShiftBit);
    }

    uint64_t GetOffsetParam(uint64_t gsaOffset, uint64_t msOffset, uint64_t ckeOffset)
    {
        constexpr uint16_t gsaBitNum = 32;
        constexpr uint16_t gsaShiftBit = 21;
        constexpr uint16_t msBitNum = 11;
        constexpr uint16_t msShiftBit = 10;
        constexpr uint16_t ckeBitNum = 10;
        constexpr uint16_t ckeShiftBit = 0;
        return ((gsaOffset & SetBits(gsaBitNum)) << gsaShiftBit) | ((msOffset & SetBits(msBitNum)) << msShiftBit)
               | ((ckeOffset & SetBits(ckeBitNum)) << ckeShiftBit);
    }

    uint64_t GetToken(uint64_t tokenId, uint64_t tokenValue, uint64_t tokenValid)
    {
        constexpr uint16_t tokenValidBitNum = 1;
        constexpr uint16_t tokenValidShiftBit = 52;
        constexpr uint16_t tokenIdBitNum = 20;
        constexpr uint16_t tokenIdShiftBit = 32;
        constexpr uint16_t tokenValueBitNum = 32;
        constexpr uint16_t tokenValueShiftBit = 0;
        return ((tokenValid & SetBits(tokenValidBitNum)) << tokenValidShiftBit)
               | ((tokenId & SetBits(tokenIdBitNum)) << tokenIdShiftBit)
               | ((tokenValue & SetBits(tokenValueBitNum)) << tokenValueShiftBit);
    }

    uint64_t CcuCombineTokenInfo(uint64_t tokenId, uint64_t tokenValue, uint64_t tokenValid)
    {
        return GetToken(tokenId, tokenValue, tokenValid);
    }

    uint16_t GetCcuReduceType(Hccl::ReduceOp reduceOp)
    {
        static std::map<Hccl::ReduceOp, uint16_t> ccuReduceTypeMap = {
            {Hccl::ReduceOp::SUM, CCU_REDUCE_SUM},
            {Hccl::ReduceOp::MAX, CCU_REDUCE_MAX},
            {Hccl::ReduceOp::MIN, CCU_REDUCE_MIN},
        };

        if (ccuReduceTypeMap.find(reduceOp) == ccuReduceTypeMap.end()) {
            Hccl::THROW<Hccl::CcuApiException>("Unsupported ReduceOp[%s] for Ccu", reduceOp.Describe().c_str());
        }

        return ccuReduceTypeMap[reduceOp];
    }

    uint16_t GetCcuDataType(Hccl::DataType dataType, Hccl::ReduceOp reduceOp)
    {
        static std::map<Hccl::DataType, uint16_t> ccuSumDataTypeMap = {
            {Hccl::DataType::FP32, 0},  {Hccl::DataType::FP16, 1},    {Hccl::DataType::BFP16, 2},
            {Hccl::DataType::HIF8, 3},  {Hccl::DataType::FP8E4M3, 4}, {Hccl::DataType::FP8E5M2, 5},
            {Hccl::DataType::INT8, 6},  {Hccl::DataType::UINT8, 7},   {Hccl::DataType::INT16, 8},
            {Hccl::DataType::INT32, 9},
        };

        static std::map<Hccl::DataType, uint16_t> ccuMaxMinDataTypeMap = {
            {Hccl::DataType::FP32, 0},  {Hccl::DataType::FP16, 1},  {Hccl::DataType::BFP16, 2},
            {Hccl::DataType::INT8, 6},  {Hccl::DataType::UINT8, 7}, {Hccl::DataType::INT16, 8},
            {Hccl::DataType::INT32, 9},

        };

        uint16_t ccuReduceType = GetCcuReduceType(reduceOp);
        if (ccuReduceType == CCU_REDUCE_SUM) {
            if (ccuSumDataTypeMap.find(dataType) == ccuSumDataTypeMap.end()) {
                Hccl::THROW<Hccl::CcuApiException>(
                    "Unsupported Hccl::DataType[%s] for Ccu SUM", dataType.Describe().c_str());
            }
            return ccuSumDataTypeMap[dataType];
        }

        if (ccuReduceType == CCU_REDUCE_MAX || ccuReduceType == CCU_REDUCE_MIN) {
            if (ccuMaxMinDataTypeMap.find(dataType) == ccuMaxMinDataTypeMap.end()) {
                Hccl::THROW<Hccl::CcuApiException>(
                    "Unsupported Hccl::DataType[%s] for Ccu MAX/MIN", dataType.Describe().c_str());
            }
            return ccuMaxMinDataTypeMap[dataType];
        }

        return ccuSumDataTypeMap[dataType];
    }

    HcclResult GetUBReduceType(Hccl::ReduceOp reduceOp, uint16_t& result)
    {
        static std::map<Hccl::ReduceOp, uint16_t> ubReduceTypeMap = {
            {Hccl::ReduceOp::SUM, 10},
            {Hccl::ReduceOp::MAX, 8},
            {Hccl::ReduceOp::MIN, 9},
        };

        if (ubReduceTypeMap.find(reduceOp) == ubReduceTypeMap.end()) {
            HCCL_ERROR("Unsupported reduceOp[%s] for UB Reduce", reduceOp.Describe().c_str());
            return HcclResult::HCCL_E_PARA;
        }

        result = ubReduceTypeMap[reduceOp];
        return HcclResult::HCCL_SUCCESS;
    }

    HcclResult GetUBDataType(Hccl::DataType dataType, uint16_t& result)
    {
        static std::map<Hccl::DataType, uint16_t> ubDataTypeMap
            = {{Hccl::DataType::FP32, 7},  {Hccl::DataType::FP16, 6},   {Hccl::DataType::BFP16, 8},
               {Hccl::DataType::INT8, 0},  {Hccl::DataType::UINT8, 3},  {Hccl::DataType::INT16, 1},
               {Hccl::DataType::INT32, 2}, {Hccl::DataType::UINT16, 4}, {Hccl::DataType::UINT32, 5}};

        if (ubDataTypeMap.find(dataType) == ubDataTypeMap.end()) {
            HCCL_ERROR("Unsupported Hccl::DataType[%s] for UB Reduce", dataType.Describe().c_str());
            return HcclResult::HCCL_E_PARA;
        }
        result = ubDataTypeMap[dataType];
        return HcclResult::HCCL_SUCCESS;
    }

    HcclResult CheckInstrReduceDataType(uint16_t reduceDataType)
    {
        // 硬件 Trans*Mem 指令 reduceDataType(4bit) 支持矩阵，V1/A5 与 V2/A6 翻译器共用本矩阵：
        // 0=INT8 1=INT16 2=INT32 3=reserved 4=reserved 5=UINT32 6=FP_NORMAL(fp16) 7=FP32 8=BF16
        // 其他=reserved。 UINT8(3)/UINT16(4) 的映射条目保留在 ubDataTypeMap 作为编码全集，经本矩阵拒绝，避免 reserved
        // 挂死 HA。
        static const std::set<uint16_t> instrReduceDataTypeSupported = {0, 1, 2, 5, 6, 7, 8};
        if (instrReduceDataTypeSupported.find(reduceDataType) == instrReduceDataTypeSupported.end()) {
            HCCL_ERROR("reduceDataType[%u] is not supported by Trans*Mem instr reduce.", reduceDataType);
            return HcclResult::HCCL_E_PARA;
        }
        return HcclResult::HCCL_SUCCESS;
    }

    // 校验 Add/Max/Min 指令 dataType 字段（5bit，见 CcuInstrAdd/Max/Min/Reduce 位域）与输出组合是否在硬件支持矩阵内。
    // Add（A5/A6 FS 已核对一致）：dataType 0~9 合法，输入->允许输出编码映射关系如下：
    //   FP32(0)->{0}；FP16(1)->{1,0}；BF16(2)->{2,0}；
    //   HiF8(3)/FP8E4M3(4)/FP8E5M2(5)/Int8(6)->{0,1,2}（FS32 计算，无同类型）；
    //   UINT8(7)/INT16(8)/INT32(9)->仅同类型。
    // Max/Min：0,1,2,6~9 合法，3~5 与 10~15 Reserved，仅同精度输出。
    // FS 未定义 16~31；软件按白名单校验，>9 编码一律拦截。
    HcclResult CheckInstrBufReduceDataType(uint16_t opType, uint16_t dataType, uint16_t outputDataType)
    {
        static const std::map<uint16_t, std::set<uint16_t>> sumOutputAllowedMap = {
            {0, {0}},       {1, {1, 0}},    {2, {2, 0}}, {3, {0, 1, 2}}, {4, {0, 1, 2}},
            {5, {0, 1, 2}}, {6, {0, 1, 2}}, {7, {7}},    {8, {8}},       {9, {9}},
        };
        static const std::set<uint16_t> maxMinTypeSet = {0, 1, 2, 6, 7, 8, 9};

        if (opType == CCU_REDUCE_SUM) {
            auto it = sumOutputAllowedMap.find(dataType);
            if (it == sumOutputAllowedMap.end()) {
                HCCL_ERROR("Sum dataType[%u] is invalid", dataType);
                return HcclResult::HCCL_E_PARA;
            }
            if (it->second.find(outputDataType) == it->second.end()) {
                HCCL_ERROR("Sum dataType[%u] to outputDataType[%u] is not allowed", dataType, outputDataType);
                return HcclResult::HCCL_E_PARA;
            }
            return HcclResult::HCCL_SUCCESS;
        }
        if (opType == CCU_REDUCE_MAX || opType == CCU_REDUCE_MIN) {
            if (maxMinTypeSet.find(dataType) == maxMinTypeSet.end()) {
                HCCL_ERROR("Max/Min dataType[%u] is invalid", dataType);
                return HcclResult::HCCL_E_PARA;
            }
            if (outputDataType != dataType) {
                HCCL_ERROR("Max/Min has no cast, outputDataType[%u] must equal dataType[%u]", outputDataType, dataType);
                return HcclResult::HCCL_E_PARA;
            }
            return HcclResult::HCCL_SUCCESS;
        }
        HCCL_ERROR("Unsupported opType[%u] for bufferReduce", opType);
        return HcclResult::HCCL_E_PARA;
    }

    uint64_t GetTokenInfo(uint64_t va, uint64_t size)
    {
        rtMemUbTokenInfo info{};
        info.va = va;
        info.size = size;
        if (RtsUbDevQueryInfo(QUERY_PROCESS_TOKEN, info) != HcclResult::HCCL_SUCCESS) {
            Hccl::THROW<Hccl::CcuApiException>("failed to query tokenInfo.");
        }
        return CcuRep::GetToken(info.tokenId, info.tokenValue, 1);
    }

}; // namespace CcuRep
}; // namespace hcomm
