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
#include <mockcpp/mockcpp.hpp>

#include "ccu_res_specs.h"
#include "hccl_common.h"
#include "hccp_tlv.h"
#include "hccp_tlv_hdc_manager.h"
#include "hcomm_adapter_hccp.h"

#define private public
#define protected public

using namespace hcomm;

constexpr int32_t fakeDevLogicId = 45; // 选用一个设备id，避免单例在内存在影响其他用例

static void SetupSpecs(int32_t devLogicId, CcuVersion ccuVersion)
{
    auto& specs = CcuResSpecifications::GetInstance(devLogicId);
    specs.initFlag_ = true;
    specs.ccuVersion_ = ccuVersion;
    specs.serveMode_ = ServeMode::NORMAL;
    specs.dieEnableFlags_[0] = true;
    specs.dieEnableFlags_[1] = true;
    specs.resSpecs_[0].msId = 100;
    specs.resSpecs_[0].missionKey = 200;
    specs.resSpecs_[0].resourceAddr = 0xE7FFBF800000;
    specs.resSpecs_[0].loopEngineNum = 200;
    specs.resSpecs_[0].missionNum = 16;
    specs.resSpecs_[0].instructionNum = 32768;

    if (ccuVersion == CcuVersion::CCU_V2) {
        specs.resSpecs_[0].xnNum = 12288;
        specs.resSpecs_[0].gsaNum = 0;
        specs.resSpecs_[0].channelNum = 1024;
        specs.resSpecs_[0].pfeNum = 20;
        specs.resSpecs_[0].countXnNum = 4096;
        specs.resSpecs_[0].loopCkeNum = 512;
        specs.resSpecs_[0].channelJettyMap = CcuChannelJettyMap(8, 1);
    } else {
        specs.resSpecs_[0].xnNum = 3072;
        specs.resSpecs_[0].gsaNum = 3072;
        specs.resSpecs_[0].channelNum = 128;
        specs.resSpecs_[0].pfeNum = 10;
        specs.resSpecs_[0].countXnNum = 0;
        specs.resSpecs_[0].loopCkeNum = 0;
        specs.resSpecs_[0].channelJettyMap = CcuChannelJettyMap(1, 1);
    }

    specs.resSpecs_[0].msNum = 1536;
    specs.resSpecs_[0].ckeNum = 1024;
    specs.resSpecs_[0].jettyNum = 128;
    specs.resSpecs_[0].wqeBBNum = 4096;

    specs.resSpecs_[1] = specs.resSpecs_[0];
}

static void SetupSpecsV2(int32_t devLogicId) { SetupSpecs(devLogicId, CcuVersion::CCU_V2); }

static void SetupSpecsV1(int32_t devLogicId) { SetupSpecs(devLogicId, CcuVersion::CCU_V1); }

// 捕获 CcuGetMemInfo 发出去的请求，供用例断言"取哪几段、取哪个 die"
static uint64_t gCapturedMemTypeBitmap = 0;
static uint32_t gCapturedUdieIdx = 0;
static uint32_t gCapturedRecvLength = 0;

// GetCcuMemInfoList 通过 TLV 段取地址，UT 里 mock 掉 RaTlvRequest 直接回填段信息
static int FakeTlvMemInfoRsp(
    void* tlvHandle, unsigned int moduleType, struct TlvMsg* sendMsg, struct TlvMsg* recvMsg, uint64_t va0,
    uint32_t size0, uint64_t va1, uint32_t size1)
{
    (void)tlvHandle;
    (void)moduleType;
    if (sendMsg != nullptr && sendMsg->data != nullptr) {
        const auto* req = reinterpret_cast<const CcuMemReq*>(sendMsg->data);
        gCapturedMemTypeBitmap = req->memTypeBitmap;
        gCapturedUdieIdx = req->udieIdx;
    }
    if (recvMsg == nullptr || recvMsg->data == nullptr) {
        return -1;
    }
    gCapturedRecvLength = recvMsg->length;
    auto* rsp = reinterpret_cast<CcuMemTlvRsp*>(recvMsg->data);
    rsp->dieId = 0;
    rsp->num = CCU_EXCHANGE_SEG_NUM;
    rsp->list[0].memVa = va0;
    rsp->list[0].memSize = size0;
    rsp->list[1].memVa = va1;
    rsp->list[1].memSize = size1;
    return 0;
}

static int
FakeTlvMemInfoNormal(void* tlvHandle, unsigned int moduleType, struct TlvMsg* sendMsg, struct TlvMsg* recvMsg)
{
    return FakeTlvMemInfoRsp(tlvHandle, moduleType, sendMsg, recvMsg, 0x100000, 256 * 1024, 0x140000, 64 * 1024);
}

static int
FakeTlvMemInfoVaZero(void* tlvHandle, unsigned int moduleType, struct TlvMsg* sendMsg, struct TlvMsg* recvMsg)
{
    return FakeTlvMemInfoRsp(tlvHandle, moduleType, sendMsg, recvMsg, 0, 256 * 1024, 0x140000, 64 * 1024);
}

static int
FakeTlvMemInfoSizeZero(void* tlvHandle, unsigned int moduleType, struct TlvMsg* sendMsg, struct TlvMsg* recvMsg)
{
    return FakeTlvMemInfoRsp(tlvHandle, moduleType, sendMsg, recvMsg, 0x100000, 256 * 1024, 0x140000, 0);
}

// 驱动/HCCP 不认该 TLV 命令时的返回值
static int
FakeTlvMemInfoRetErr(void* tlvHandle, unsigned int moduleType, struct TlvMsg* sendMsg, struct TlvMsg* recvMsg)
{
    (void)tlvHandle;
    (void)moduleType;
    (void)sendMsg;
    (void)recvMsg;
    return 128308;
}

// 回包 dieId 与请求的 die 不一致（驱动应答串了 die）
static int
FakeTlvMemInfoDieIdMismatch(void* tlvHandle, unsigned int moduleType, struct TlvMsg* sendMsg, struct TlvMsg* recvMsg)
{
    const int ret
        = FakeTlvMemInfoRsp(tlvHandle, moduleType, sendMsg, recvMsg, 0x100000, 256 * 1024, 0x140000, 64 * 1024);
    if (ret != 0) {
        return ret;
    }
    reinterpret_cast<CcuMemTlvRsp*>(recvMsg->data)->dieId = 1;
    return 0;
}

// 回包段数与请求的 bitmap 段数不一致（此处只回 1 段，第 2 段未填充）
static int
FakeTlvMemInfoNumMismatch(void* tlvHandle, unsigned int moduleType, struct TlvMsg* sendMsg, struct TlvMsg* recvMsg)
{
    const int ret
        = FakeTlvMemInfoRsp(tlvHandle, moduleType, sendMsg, recvMsg, 0x100000, 256 * 1024, 0x140000, 64 * 1024);
    if (ret != 0) {
        return ret;
    }
    reinterpret_cast<CcuMemTlvRsp*>(recvMsg->data)->num = 1;
    return 0;
}

class CcuResSpecificationsTest : public testing::Test {
protected:
    void SetUp() override { SetupSpecsV2(fakeDevLogicId); }
    void TearDown() override
    {
        GlobalMockObject::verify();
        GlobalMockObject::reset();
    }
};

TEST_F(CcuResSpecificationsTest, Ut_GetServeMode_Expect_ReturnNORMAL)
{
    EXPECT_EQ(CcuResSpecifications::GetInstance(fakeDevLogicId).GetServeMode(), ServeMode::NORMAL);
}

TEST_F(CcuResSpecificationsTest, Ut_GetCcuVersion_Expect_ReturnV2)
{
    EXPECT_EQ(CcuResSpecifications::GetInstance(fakeDevLogicId).GetCcuVersion(), CcuVersion::CCU_V2);
}

TEST_F(CcuResSpecificationsTest, Ut_GetDieEnableFlag_When_DieEnabled_Expect_True)
{
    bool flag = false;
    EXPECT_EQ(CcuResSpecifications::GetInstance(fakeDevLogicId).GetDieEnableFlag(0, flag), HcclResult::HCCL_SUCCESS);
    EXPECT_TRUE(flag);
}

TEST_F(CcuResSpecificationsTest, Ut_GetDieEnableFlag_When_DieIdInvalid_Expect_ReturnHCCL_E_PARA)
{
    bool flag = false;
    EXPECT_EQ(CcuResSpecifications::GetInstance(fakeDevLogicId).GetDieEnableFlag(5, flag), HcclResult::HCCL_E_PARA);
}

TEST_F(CcuResSpecificationsTest, Ut_GetResourceAddr_When_Normal_Expect_ReturnSuccess)
{
    uint64_t addr = 0;
    EXPECT_EQ(CcuResSpecifications::GetInstance(fakeDevLogicId).GetResourceAddr(0, addr), HcclResult::HCCL_SUCCESS);
    EXPECT_EQ(addr, 0xE7FFBF800000ULL);
}

TEST_F(CcuResSpecificationsTest, Ut_GetResourceAddr_When_DieIdInvalid_Expect_ReturnHCCL_E_PARA)
{
    uint64_t addr = 0;
    EXPECT_EQ(CcuResSpecifications::GetInstance(fakeDevLogicId).GetResourceAddr(5, addr), HcclResult::HCCL_E_PARA);
}

TEST_F(CcuResSpecificationsTest, Ut_GetResourceAddr_When_DieDisabled_Expect_ReturnHCCL_E_PARA)
{
    CcuResSpecifications::GetInstance(fakeDevLogicId).dieEnableFlags_[1] = false;
    uint64_t addr = 0;
    EXPECT_EQ(CcuResSpecifications::GetInstance(fakeDevLogicId).GetResourceAddr(1, addr), HcclResult::HCCL_E_PARA);
}

TEST_F(CcuResSpecificationsTest, Ut_GetXnBaseAddr_When_V2_Expect_ReturnSuccess)
{
    uint64_t addr = 0;
    EXPECT_EQ(CcuResSpecifications::GetInstance(fakeDevLogicId).GetXnBaseAddr(0, addr), HcclResult::HCCL_SUCCESS);
    EXPECT_NE(addr, 0ULL);
}

TEST_F(CcuResSpecificationsTest, Ut_GetXnBaseAddr_When_V1_Expect_ReturnSuccess)
{
    SetupSpecsV1(1);
    uint64_t addr = 0;
    EXPECT_EQ(CcuResSpecifications::GetInstance(1).GetXnBaseAddr(0, addr), HcclResult::HCCL_SUCCESS);
    EXPECT_NE(addr, 0ULL);
}

TEST_F(CcuResSpecificationsTest, Ut_GetXnBaseAddr_When_ResourceAddrZero_Expect_ReturnHCCL_E_INTERNAL)
{
    CcuResSpecifications::GetInstance(fakeDevLogicId).resSpecs_[0].resourceAddr = 0;
    uint64_t addr = 0;
    EXPECT_EQ(CcuResSpecifications::GetInstance(fakeDevLogicId).GetXnBaseAddr(0, addr), HcclResult::HCCL_E_INTERNAL);
}

TEST_F(CcuResSpecificationsTest, Ut_GetCkeBaseAddr_When_V2_Expect_ReturnSuccess)
{
    uint64_t addr = 0;
    EXPECT_EQ(CcuResSpecifications::GetInstance(fakeDevLogicId).GetCkeBaseAddr(0, addr), HcclResult::HCCL_SUCCESS);
    EXPECT_NE(addr, 0ULL);
}

TEST_F(CcuResSpecificationsTest, Ut_GetCkeBaseAddr_When_V1_Expect_ReturnSuccess)
{
    SetupSpecsV1(1);
    uint64_t addr = 0;
    EXPECT_EQ(CcuResSpecifications::GetInstance(1).GetCkeBaseAddr(0, addr), HcclResult::HCCL_SUCCESS);
    EXPECT_NE(addr, 0ULL);
}

TEST_F(CcuResSpecificationsTest, Ut_GetXnOffsetCcumBaseAddr_When_V2_Expect_NonZero)
{
    uint64_t addr = CcuResSpecifications::GetInstance(fakeDevLogicId).GetXnOffsetCcumBaseAddr(0);
    EXPECT_NE(addr, 0ULL);
}

TEST_F(CcuResSpecificationsTest, Ut_GetXnOffsetCcumBaseAddr_When_V1_Expect_NonZero)
{
    SetupSpecsV1(1);
    uint64_t addr = CcuResSpecifications::GetInstance(1).GetXnOffsetCcumBaseAddr(0);
    EXPECT_NE(addr, 0ULL);
}

TEST_F(CcuResSpecificationsTest, Ut_GetXnOffsetCcumBaseAddr_When_DieIdInvalid_Expect_InvalidAddr)
{
    EXPECT_EQ(CcuResSpecifications::GetInstance(fakeDevLogicId).GetXnOffsetCcumBaseAddr(5), INVALID_ADDR);
}

TEST_F(CcuResSpecificationsTest, Ut_GetCkeOffsetCcumBaseAddr_When_V2_Expect_NonZero)
{
    uint64_t addr = CcuResSpecifications::GetInstance(fakeDevLogicId).GetCkeOffsetCcumBaseAddr(0);
    EXPECT_NE(addr, 0ULL);
}

TEST_F(CcuResSpecificationsTest, Ut_GetCkeOffsetCcumBaseAddr_When_V1_Expect_NonZero)
{
    SetupSpecsV1(1);
    uint64_t addr = CcuResSpecifications::GetInstance(1).GetCkeOffsetCcumBaseAddr(0);
    EXPECT_NE(addr, 0ULL);
}

TEST_F(CcuResSpecificationsTest, Ut_GetXnOffsetCcumAddrById_When_Normal_Expect_ReturnSuccess)
{
    uint64_t addr = 0;
    EXPECT_EQ(
        CcuResSpecifications::GetInstance(fakeDevLogicId).GetXnOffsetCcumAddrById(0, 10, addr),
        HcclResult::HCCL_SUCCESS);
    EXPECT_NE(addr, 0ULL);
}

TEST_F(CcuResSpecificationsTest, Ut_GetCkeOffsetCcumAddrById_When_Normal_Expect_ReturnSuccess)
{
    uint64_t addr = 0;
    EXPECT_EQ(
        CcuResSpecifications::GetInstance(fakeDevLogicId).GetCkeOffsetCcumAddrById(0, 10, addr),
        HcclResult::HCCL_SUCCESS);
    EXPECT_NE(addr, 0ULL);
}

TEST_F(CcuResSpecificationsTest, Ut_GetMsId_When_Normal_Expect_ReturnSuccess)
{
    uint32_t msId = 0;
    EXPECT_EQ(CcuResSpecifications::GetInstance(fakeDevLogicId).GetMsId(0, msId), HcclResult::HCCL_SUCCESS);
    EXPECT_EQ(msId, 100U);
}

TEST_F(CcuResSpecificationsTest, Ut_GetMissionKey_When_Normal_Expect_ReturnSuccess)
{
    uint32_t key = 0;
    EXPECT_EQ(CcuResSpecifications::GetInstance(fakeDevLogicId).GetMissionKey(0, key), HcclResult::HCCL_SUCCESS);
    EXPECT_EQ(key, 200U);
}

TEST_F(CcuResSpecificationsTest, Ut_GetInstructionNum_When_Normal_Expect_ReturnSuccess)
{
    uint32_t num = 0;
    EXPECT_EQ(CcuResSpecifications::GetInstance(fakeDevLogicId).GetInstructionNum(0, num), HcclResult::HCCL_SUCCESS);
    EXPECT_EQ(num, 32768U);
}

TEST_F(CcuResSpecificationsTest, Ut_GetMissionNum_When_Normal_Expect_ReturnSuccess)
{
    uint32_t num = 0;
    EXPECT_EQ(CcuResSpecifications::GetInstance(fakeDevLogicId).GetMissionNum(0, num), HcclResult::HCCL_SUCCESS);
    EXPECT_EQ(num, 16U);
}

TEST_F(CcuResSpecificationsTest, Ut_GetLoopEngineNum_When_Normal_Expect_ReturnSuccess)
{
    uint32_t num = 0;
    EXPECT_EQ(CcuResSpecifications::GetInstance(fakeDevLogicId).GetLoopEngineNum(0, num), HcclResult::HCCL_SUCCESS);
    EXPECT_EQ(num, 200U);
}

TEST_F(CcuResSpecificationsTest, Ut_GetCkeNum_When_Normal_Expect_ReturnSuccess)
{
    uint32_t num = 0;
    EXPECT_EQ(CcuResSpecifications::GetInstance(fakeDevLogicId).GetCkeNum(0, num), HcclResult::HCCL_SUCCESS);
    EXPECT_EQ(num, 1024U);
}

TEST_F(CcuResSpecificationsTest, Ut_GetXnNum_When_Normal_Expect_ReturnSuccess)
{
    uint32_t num = 0;
    EXPECT_EQ(CcuResSpecifications::GetInstance(fakeDevLogicId).GetXnNum(0, num), HcclResult::HCCL_SUCCESS);
    EXPECT_EQ(num, 12288U);
}

TEST_F(CcuResSpecificationsTest, Ut_GetGsaNum_When_Normal_Expect_ReturnSuccess)
{
    uint32_t num = 0;
    EXPECT_EQ(CcuResSpecifications::GetInstance(fakeDevLogicId).GetGsaNum(0, num), HcclResult::HCCL_SUCCESS);
    EXPECT_EQ(num, 0U);
}

TEST_F(CcuResSpecificationsTest, Ut_GetMsNum_When_Normal_Expect_ReturnSuccess)
{
    uint32_t num = 0;
    EXPECT_EQ(CcuResSpecifications::GetInstance(fakeDevLogicId).GetMsNum(0, num), HcclResult::HCCL_SUCCESS);
    EXPECT_EQ(num, 1536U);
}

TEST_F(CcuResSpecificationsTest, Ut_GetLoopCkeNum_When_Normal_Expect_ReturnSuccess)
{
    uint32_t num = 0;
    EXPECT_EQ(CcuResSpecifications::GetInstance(fakeDevLogicId).GetLoopCkeNum(0, num), HcclResult::HCCL_SUCCESS);
    EXPECT_EQ(num, 512U);
}

TEST_F(CcuResSpecificationsTest, Ut_GetCountXnNum_When_Normal_Expect_ReturnSuccess)
{
    uint32_t num = 0;
    EXPECT_EQ(CcuResSpecifications::GetInstance(fakeDevLogicId).GetCountXnNum(0, num), HcclResult::HCCL_SUCCESS);
    EXPECT_EQ(num, 4096U);
}

TEST_F(CcuResSpecificationsTest, Ut_GetChannelNum_When_Normal_Expect_ReturnSuccess)
{
    uint32_t num = 0;
    EXPECT_EQ(CcuResSpecifications::GetInstance(fakeDevLogicId).GetChannelNum(0, num), HcclResult::HCCL_SUCCESS);
    EXPECT_EQ(num, 1024U);
}

TEST_F(CcuResSpecificationsTest, Ut_GetJettyNum_When_Normal_Expect_ReturnSuccess)
{
    uint32_t num = 0;
    EXPECT_EQ(CcuResSpecifications::GetInstance(fakeDevLogicId).GetJettyNum(0, num), HcclResult::HCCL_SUCCESS);
    EXPECT_EQ(num, 128U);
}

TEST_F(CcuResSpecificationsTest, Ut_GetPfeReservedNum_When_V2_Expect_Return20)
{
    uint32_t num = 0;
    EXPECT_EQ(CcuResSpecifications::GetInstance(fakeDevLogicId).GetPfeReservedNum(0, num), HcclResult::HCCL_SUCCESS);
    EXPECT_EQ(num, CCU_V2_PER_DIE_PFE_RESERVED_NUM);
}

TEST_F(CcuResSpecificationsTest, Ut_GetPfeReservedNum_When_V1_Expect_Return16)
{
    SetupSpecsV1(1);
    uint32_t num = 0;
    EXPECT_EQ(CcuResSpecifications::GetInstance(1).GetPfeReservedNum(0, num), HcclResult::HCCL_SUCCESS);
    EXPECT_EQ(num, CCU_V1_PER_DIE_PFE_RESERVED_NUM);
}

TEST_F(CcuResSpecificationsTest, Ut_GetPfeNum_When_Normal_Expect_ReturnSuccess)
{
    uint32_t num = 0;
    EXPECT_EQ(CcuResSpecifications::GetInstance(fakeDevLogicId).GetPfeNum(0, num), HcclResult::HCCL_SUCCESS);
    EXPECT_EQ(num, 20U);
}

TEST_F(CcuResSpecificationsTest, Ut_GetWqeBBNum_When_Normal_Expect_ReturnSuccess)
{
    uint32_t num = 0;
    EXPECT_EQ(CcuResSpecifications::GetInstance(fakeDevLogicId).GetWqeBBNum(0, num), HcclResult::HCCL_SUCCESS);
    EXPECT_EQ(num, 4096U);
}

TEST_F(CcuResSpecificationsTest, Ut_GetChannelJettyMap_When_Normal_Expect_ReturnSuccess)
{
    CcuChannelJettyMap map(1, 1);
    EXPECT_EQ(CcuResSpecifications::GetInstance(fakeDevLogicId).GetChannelJettyMap(0, map), HcclResult::HCCL_SUCCESS);
    EXPECT_EQ(map.channelNum, 8U);
    EXPECT_EQ(map.jettyNum, 1U);
}

TEST_F(CcuResSpecificationsTest, Ut_Deinit_When_Normal_Expect_ReturnSuccess)
{
    EXPECT_EQ(CcuResSpecifications::GetInstance(fakeDevLogicId).Deinit(), HcclResult::HCCL_SUCCESS);
    EXPECT_FALSE(CcuResSpecifications::GetInstance(fakeDevLogicId).initFlag_);
}

TEST_F(CcuResSpecificationsTest, Ut_GetCcuMemInfoByType_When_Xn_Expect_ReturnSuccess)
{
    auto& specs = CcuResSpecifications::GetInstance(fakeDevLogicId);
    specs.resSpecs_[0].memInfoNum = CCU_EXCHANGE_SEG_NUM;
    specs.resSpecs_[0].memInfoList[0].memVa = 0x100000;
    specs.resSpecs_[0].memInfoList[0].memSize = 256 * 1024;
    specs.resSpecs_[0].memInfoList[1].memVa = 0x140000;
    specs.resSpecs_[0].memInfoList[1].memSize = 64 * 1024;

    CcuMemSegment info{};
    EXPECT_EQ(specs.GetCcuMemInfoByType(0, CcuMemType::XN, info), HcclResult::HCCL_SUCCESS);
    EXPECT_EQ(info.memVa, 0x100000ULL);
    EXPECT_EQ(info.memSize, 256U * 1024U);
}

TEST_F(CcuResSpecificationsTest, Ut_GetCcuMemInfoByType_When_Cke_Expect_ReturnSuccess)
{
    auto& specs = CcuResSpecifications::GetInstance(fakeDevLogicId);
    specs.resSpecs_[0].memInfoNum = CCU_EXCHANGE_SEG_NUM;
    specs.resSpecs_[0].memInfoList[0].memVa = 0x100000;
    specs.resSpecs_[0].memInfoList[0].memSize = 256 * 1024;
    specs.resSpecs_[0].memInfoList[1].memVa = 0x140000;
    specs.resSpecs_[0].memInfoList[1].memSize = 64 * 1024;

    CcuMemSegment info{};
    EXPECT_EQ(specs.GetCcuMemInfoByType(0, CcuMemType::CKE, info), HcclResult::HCCL_SUCCESS);
    EXPECT_EQ(info.memVa, 0x140000ULL);
    EXPECT_EQ(info.memSize, 64U * 1024U);
}

TEST_F(CcuResSpecificationsTest, Ut_GetCcuMemInfoByType_When_DieIdInvalid_Expect_ReturnHCCL_E_PARA)
{
    CcuMemSegment info{};
    EXPECT_EQ(
        CcuResSpecifications::GetInstance(fakeDevLogicId).GetCcuMemInfoByType(5, CcuMemType::XN, info),
        HcclResult::HCCL_E_PARA);
}

TEST_F(CcuResSpecificationsTest, Ut_GetCcuMemInfoByType_When_MemInfoNumZero_Expect_ReturnHCCL_E_NOT_FOUND)
{
    auto& specs = CcuResSpecifications::GetInstance(fakeDevLogicId);
    specs.resSpecs_[0].memInfoNum = 0;
    CcuMemSegment info{};
    EXPECT_EQ(specs.GetCcuMemInfoByType(0, CcuMemType::XN, info), HcclResult::HCCL_E_NOT_FOUND);
}

TEST_F(CcuResSpecificationsTest, Ut_GetCcuMemInfoByType_When_TypeNotInBitmap_Expect_ReturnHcclEPara)
{
    auto& specs = CcuResSpecifications::GetInstance(fakeDevLogicId);
    specs.resSpecs_[0].memInfoNum = CCU_EXCHANGE_SEG_NUM;
    specs.resSpecs_[0].memInfoList[0].memVa = 0x100000;
    specs.resSpecs_[0].memInfoList[0].memSize = 256 * 1024;
    specs.resSpecs_[0].memInfoList[1].memVa = 0x140000;
    specs.resSpecs_[0].memInfoList[1].memSize = 64 * 1024;

    // INS(1ULL << 0) 是驱动里存在、但不在 CCU_MEM_TYPE_BITMAP 内的类型，不能静默返回 XN 段
    CcuMemSegment info{};
    EXPECT_EQ(specs.GetCcuMemInfoByType(0, static_cast<CcuMemType>(1), info), HcclResult::HCCL_E_PARA);
    EXPECT_EQ(info.memVa, 0U);
    EXPECT_EQ(info.memSize, 0U);
}

TEST_F(CcuResSpecificationsTest, Ut_GetCcuMemInfoByType_When_MemTypeIsCombination_Expect_ReturnHcclEPara)
{
    auto& specs = CcuResSpecifications::GetInstance(fakeDevLogicId);
    specs.resSpecs_[0].memInfoNum = CCU_EXCHANGE_SEG_NUM;
    specs.resSpecs_[0].memInfoList[0].memVa = 0x100000;
    specs.resSpecs_[0].memInfoList[0].memSize = 256 * 1024;
    specs.resSpecs_[0].memInfoList[1].memVa = 0x140000;
    specs.resSpecs_[0].memInfoList[1].memSize = 64 * 1024;

    // XN|CKE 组合值：下标推导会落到 CKE 段，绝不能静默把其中一段返回给调用方
    CcuMemSegment info{};
    EXPECT_EQ(
        specs.GetCcuMemInfoByType(0, static_cast<CcuMemType>(CCU_MEM_TYPE_BITMAP), info), HcclResult::HCCL_E_PARA);
    EXPECT_EQ(info.memVa, 0U);
    EXPECT_EQ(info.memSize, 0U);

    // 带低位杂散位的组合值同样要拦（此前会被越界兜底成 NOT_FOUND，错误码语义不对）
    EXPECT_EQ(
        specs.GetCcuMemInfoByType(0, static_cast<CcuMemType>(CCU_MEM_TYPE_BITMAP | 1ULL), info),
        HcclResult::HCCL_E_PARA);
}

TEST_F(CcuResSpecificationsTest, Ut_GetCcuMemInfoList_When_Normal_Expect_ReturnSuccess)
{
    MOCKER(RaTlvRequest).stubs().will(invoke(FakeTlvMemInfoNormal));

    auto& specs = CcuResSpecifications::GetInstance(fakeDevLogicId);
    std::array<CcuMemSegment, CCU_EXCHANGE_SEG_NUM> memInfoList{};
    uint32_t memInfoNum = CCU_EXCHANGE_SEG_NUM; // 入参=可容纳段数
    EXPECT_EQ(specs.GetCcuMemInfoList(0, memInfoList, memInfoNum), HcclResult::HCCL_SUCCESS);
    EXPECT_EQ(memInfoNum, CCU_EXCHANGE_SEG_NUM);
    EXPECT_EQ(memInfoList[0].memVa, 0x100000ULL);
    EXPECT_EQ(memInfoList[0].memSize, 256U * 1024U);
    EXPECT_EQ(memInfoList[1].memVa, 0x140000ULL);
    EXPECT_EQ(memInfoList[1].memSize, 64U * 1024U);
}

TEST_F(CcuResSpecificationsTest, Ut_GetCcuMemInfoList_When_MemVaZero_Expect_ReturnHCCL_E_INTERNAL)
{
    MOCKER(RaTlvRequest).stubs().will(invoke(FakeTlvMemInfoVaZero));

    auto& specs = CcuResSpecifications::GetInstance(fakeDevLogicId);
    std::array<CcuMemSegment, CCU_EXCHANGE_SEG_NUM> memInfoList{};
    uint32_t memInfoNum = CCU_EXCHANGE_SEG_NUM; // 入参=可容纳段数
    EXPECT_EQ(specs.GetCcuMemInfoList(0, memInfoList, memInfoNum), HcclResult::HCCL_E_INTERNAL);
    // 校验失败时不能把半截数据交给上层，且不回写出参（容量原样保留）
    EXPECT_EQ(memInfoNum, CCU_EXCHANGE_SEG_NUM);
}

TEST_F(CcuResSpecificationsTest, Ut_GetCcuMemInfoList_When_MemSizeZero_Expect_ReturnHCCL_E_INTERNAL)
{
    MOCKER(RaTlvRequest).stubs().will(invoke(FakeTlvMemInfoSizeZero));

    auto& specs = CcuResSpecifications::GetInstance(fakeDevLogicId);
    std::array<CcuMemSegment, CCU_EXCHANGE_SEG_NUM> memInfoList{};
    uint32_t memInfoNum = CCU_EXCHANGE_SEG_NUM; // 入参=可容纳段数
    EXPECT_EQ(specs.GetCcuMemInfoList(0, memInfoList, memInfoNum), HcclResult::HCCL_E_INTERNAL);
    EXPECT_EQ(memInfoNum, CCU_EXCHANGE_SEG_NUM); // 失败不回写出参，容量原样保留
}

TEST_F(CcuResSpecificationsTest, Ut_GetCcuMemInfoList_When_RaTlvRequestFail_Expect_ReturnHCCL_E_NETWORK)
{
    MOCKER(RaTlvRequest).stubs().will(invoke(FakeTlvMemInfoRetErr));

    auto& specs = CcuResSpecifications::GetInstance(fakeDevLogicId);
    std::array<CcuMemSegment, CCU_EXCHANGE_SEG_NUM> memInfoList{};
    uint32_t memInfoNum = CCU_EXCHANGE_SEG_NUM; // 入参=可容纳段数
    EXPECT_EQ(specs.GetCcuMemInfoList(0, memInfoList, memInfoNum), HcclResult::HCCL_E_NETWORK);
    EXPECT_EQ(memInfoNum, CCU_EXCHANGE_SEG_NUM); // 失败不回写出参，容量原样保留
}

TEST_F(CcuResSpecificationsTest, Ut_GetCcuMemInfoList_When_SegNumMismatch_Expect_ReturnHCCL_E_INTERNAL)
{
    MOCKER(RaTlvRequest).stubs().will(invoke(FakeTlvMemInfoNumMismatch));

    auto& specs = CcuResSpecifications::GetInstance(fakeDevLogicId);
    std::array<CcuMemSegment, CCU_EXCHANGE_SEG_NUM> memInfoList{};
    uint32_t memInfoNum = CCU_EXCHANGE_SEG_NUM; // 入参=可容纳段数
    EXPECT_EQ(specs.GetCcuMemInfoList(0, memInfoList, memInfoNum), HcclResult::HCCL_E_INTERNAL);
    EXPECT_EQ(memInfoNum, CCU_EXCHANGE_SEG_NUM); // 失败不回写出参，容量原样保留
}

TEST_F(CcuResSpecificationsTest, Ut_GetCcuMemInfoList_When_RspDieIdMismatch_Expect_ReturnHCCL_E_INTERNAL)
{
    MOCKER(RaTlvRequest).stubs().will(invoke(FakeTlvMemInfoDieIdMismatch));

    auto& specs = CcuResSpecifications::GetInstance(fakeDevLogicId);
    std::array<CcuMemSegment, CCU_EXCHANGE_SEG_NUM> memInfoList{};
    uint32_t memInfoNum = CCU_EXCHANGE_SEG_NUM; // 入参=可容纳段数
    EXPECT_EQ(specs.GetCcuMemInfoList(0, memInfoList, memInfoNum), HcclResult::HCCL_E_INTERNAL);
    EXPECT_EQ(memInfoNum, CCU_EXCHANGE_SEG_NUM); // 失败不回写出参，容量原样保留
}

// ========== CcuGetMemInfo（原 HccpGetCcuMemInfo 用例，随函数迁入 CCU 模块） ==========

namespace {
int FakeTlvMemInfoTlvRsp(
    void* tlvHandle, unsigned int moduleType, struct TlvMsg* sendMsg, struct TlvMsg* recvMsg, uint32_t num)
{
    const int ret = FakeTlvMemInfoRsp(tlvHandle, moduleType, sendMsg, recvMsg, 0x2000, 0x100, 0x3000, 0x200);
    if (ret != 0) {
        return ret;
    }
    auto* rsp = reinterpret_cast<CcuMemTlvRsp*>(recvMsg->data);
    rsp->dieId = 1;
    rsp->num = num;
    return 0;
}

int FakeTlvMemInfoTlvRspTwoSeg(void* tlvHandle, unsigned int moduleType, struct TlvMsg* sendMsg, struct TlvMsg* recvMsg)
{
    return FakeTlvMemInfoTlvRsp(tlvHandle, moduleType, sendMsg, recvMsg, 2);
}

int FakeTlvMemInfoTlvRspThreeSeg(
    void* tlvHandle, unsigned int moduleType, struct TlvMsg* sendMsg, struct TlvMsg* recvMsg)
{
    return FakeTlvMemInfoTlvRsp(tlvHandle, moduleType, sendMsg, recvMsg, 3);
}

int FakeTlvMemInfoTlvRspOneSeg(void* tlvHandle, unsigned int moduleType, struct TlvMsg* sendMsg, struct TlvMsg* recvMsg)
{
    return FakeTlvMemInfoTlvRsp(tlvHandle, moduleType, sendMsg, recvMsg, 1);
}
} // namespace

TEST_F(CcuResSpecificationsTest, Ut_CcuGetMemInfo_When_RspValid_Expect_ReturnSuccess)
{
    MOCKER(RaTlvRequest).stubs().will(invoke(FakeTlvMemInfoTlvRspTwoSeg));

    std::array<CcuMemSegment, CCU_EXCHANGE_SEG_NUM> memInfoList{};
    uint32_t memInfoNum = CCU_EXCHANGE_SEG_NUM; // 入参=可容纳段数
    EXPECT_EQ(CcuGetMemInfo(fakeDevLogicId, 1, 0xCU, memInfoList.data(), memInfoNum), HcclResult::HCCL_SUCCESS);
    EXPECT_EQ(memInfoNum, 2U);
    EXPECT_EQ(memInfoList[0].memVa, 0x2000ULL);
    EXPECT_EQ(memInfoList[0].memSize, 0x100U);
    EXPECT_EQ(memInfoList[1].memVa, 0x3000ULL);
    EXPECT_EQ(memInfoList[1].memSize, 0x200U);
}

TEST_F(CcuResSpecificationsTest, Ut_CcuGetMemInfo_When_RaTlvRequestFail_Expect_ReturnHCCL_E_NETWORK)
{
    MOCKER(RaTlvRequest).stubs().will(returnValue(-1));

    std::array<CcuMemSegment, CCU_EXCHANGE_SEG_NUM> memInfoList{};
    uint32_t memInfoNum = CCU_EXCHANGE_SEG_NUM; // 入参=可容纳段数
    EXPECT_EQ(CcuGetMemInfo(fakeDevLogicId, 1, 0xCU, memInfoList.data(), memInfoNum), HcclResult::HCCL_E_NETWORK);
}

TEST_F(CcuResSpecificationsTest, Ut_CcuGetMemInfo_When_SingleBitBitmap_Expect_ReturnOneSeg)
{
    MOCKER(RaTlvRequest).stubs().will(invoke(FakeTlvMemInfoTlvRspOneSeg));

    std::array<CcuMemSegment, CCU_EXCHANGE_SEG_NUM> memInfoList{};
    uint32_t memInfoNum = CCU_EXCHANGE_SEG_NUM; // 入参=可容纳段数
    // 期望段数由位图位数推导：只请求 XN 一个段位时，驱动回 1 段就应成功，不再绑定 CCU_EXCHANGE_SEG_NUM
    EXPECT_EQ(
        CcuGetMemInfo(fakeDevLogicId, 1, static_cast<uint64_t>(CcuMemType::XN), memInfoList.data(), memInfoNum),
        HcclResult::HCCL_SUCCESS);
    EXPECT_EQ(memInfoNum, 1U);
    EXPECT_EQ(memInfoList[0].memVa, 0x2000ULL);
    EXPECT_EQ(memInfoList[1].memVa, 0U);
}

TEST_F(CcuResSpecificationsTest, Ut_CcuGetMemInfo_When_CapacityLessThanSegNum_Expect_ReturnHcclEPara)
{
    std::array<CcuMemSegment, CCU_EXCHANGE_SEG_NUM> memInfoList{};
    uint32_t memInfoNum = 1U; // 入参只给 1 个位置，bitmap 却请求 2 段
    // 容量校验先于 TLV，直接报 PARA 且不回写出参，不访问驱动
    EXPECT_EQ(CcuGetMemInfo(fakeDevLogicId, 1, 0xCU, memInfoList.data(), memInfoNum), HcclResult::HCCL_E_PARA);
    EXPECT_EQ(memInfoNum, 1U);
}

TEST_F(CcuResSpecificationsTest, Ut_CcuGetMemInfo_When_SegInvalid_Expect_ReturnHcclEInternal)
{
    MOCKER(RaTlvRequest).stubs().will(invoke(FakeTlvMemInfoVaZero));

    std::array<CcuMemSegment, CCU_EXCHANGE_SEG_NUM> memInfoList{};
    uint32_t memInfoNum = CCU_EXCHANGE_SEG_NUM; // 入参=可容纳段数
    // 段内容非法在取段接口内就拦下，不把半截规格返回给调用方
    EXPECT_EQ(CcuGetMemInfo(fakeDevLogicId, 1, 0xCU, memInfoList.data(), memInfoNum), HcclResult::HCCL_E_INTERNAL);
    EXPECT_EQ(memInfoNum, CCU_EXCHANGE_SEG_NUM);
}

TEST_F(CcuResSpecificationsTest, Ut_CcuGetMemInfo_When_RspNumExceedsSegNum_Expect_ReturnHcclEInternal)
{
    MOCKER(RaTlvRequest).stubs().will(invoke(FakeTlvMemInfoTlvRspThreeSeg));

    std::array<CcuMemSegment, CCU_EXCHANGE_SEG_NUM> memInfoList{};
    uint32_t memInfoNum = CCU_EXCHANGE_SEG_NUM; // 入参=可容纳段数
    // 段数强校验：多给的段不能截断后静默使用，直接报错且不回写出参
    EXPECT_EQ(CcuGetMemInfo(fakeDevLogicId, 1, 0xCU, memInfoList.data(), memInfoNum), HcclResult::HCCL_E_INTERNAL);
    EXPECT_EQ(memInfoNum, CCU_EXCHANGE_SEG_NUM);
}

TEST_F(CcuResSpecificationsTest, Ut_CcuGetMemInfo_When_RspNumLessThanSegNum_Expect_ReturnHcclEInternal)
{
    MOCKER(RaTlvRequest).stubs().will(invoke(FakeTlvMemInfoNumMismatch));

    std::array<CcuMemSegment, CCU_EXCHANGE_SEG_NUM> memInfoList{};
    uint32_t memInfoNum = CCU_EXCHANGE_SEG_NUM; // 入参=可容纳段数
    // 少给段同样是驱动/应答异常，不允许当成“部分成功”
    EXPECT_EQ(CcuGetMemInfo(fakeDevLogicId, 1, 0xCU, memInfoList.data(), memInfoNum), HcclResult::HCCL_E_INTERNAL);
    EXPECT_EQ(memInfoNum, CCU_EXCHANGE_SEG_NUM);
}

TEST_F(CcuResSpecificationsTest, Ut_CcuGetMemInfo_When_TlvHandleNull_Expect_ReturnHCCL_E_PTR)
{
    // 句柄已屏蔽进函数内部，空句柄分支改为打桩 GetTlvHandle 返回 nullptr 覆盖
    MOCKER_CPP(&Hccl::HccpTlvHdcManager::GetTlvHandle).stubs().will(returnValue(static_cast<void*>(nullptr)));

    std::array<CcuMemSegment, CCU_EXCHANGE_SEG_NUM> memInfoList{};
    uint32_t memInfoNum = CCU_EXCHANGE_SEG_NUM; // 入参=可容纳段数
    EXPECT_EQ(CcuGetMemInfo(fakeDevLogicId, 1, 0xCU, memInfoList.data(), memInfoNum), HcclResult::HCCL_E_PTR);
}

// Init() 的取段接线覆盖：CheckCcuVersion/CheckDieEnable/CheckResSpecifications 三个静态 helper 都经
// HccpRaTlvCcuCustomChannel 下发，这里按 op 回填各自需要的字段；只使能 die0，与 FakeTlvMemInfoNormal
// 固定回 dieId=0 对齐（否则 CcuGetMemInfo 的 die 校验会在 die1 上失败）
static HcclResult StubCcuCustomChannelForInit(int32_t devLogicId, void* customIn, void* customOut)
{
    (void)devLogicId;
    if (customIn == nullptr || customOut == nullptr) {
        return HcclResult::HCCL_E_PTR;
    }
    auto* in = static_cast<CustomChannelInfoIn*>(customIn);
    auto* out = static_cast<CustomChannelInfoOut*>(customOut);
    switch (in->op) {
        case CcuOpcodeType::CCU_U_OP_GET_VERSION:
            out->data.dataInfo.dataArray[0].ccuVersion = CcuVersionEnum::CCU_V2;
            break;
        case CcuOpcodeType::CCU_U_OP_GET_DIE_WORKING:
            out->data.dataInfo.dataArray[0].dieinfo.enableFlag
                = (in->data.dataInfo.udieIdx == 0) ? Hccl::CCU_ENABLE_FLAG : 0U;
            break;
        case CcuOpcodeType::CCU_U_OP_GET_BASIC_INFO:
            out->data.dataInfo.dataArray[0].baseinfo.resourceAddr = 0xE7FFBF800000ULL;
            break;
        default:
            break;
    }
    return HcclResult::HCCL_SUCCESS;
}

static void StubInitDependencies()
{
    MOCKER(hrtGetDevicePhyIdByIndex).stubs().will(returnValue(HcclResult::HCCL_SUCCESS));
    MOCKER(hcomm::CcuGetMainboardId).stubs().will(returnValue(HcclResult::HCCL_SUCCESS));
    MOCKER(hcomm::HccpRaTlvCcuCustomChannel).stubs().will(invoke(StubCcuCustomChannelForInit));
}

TEST_F(CcuResSpecificationsTest, Ut_Init_When_TlvSuccess_Expect_MemInfoFilled)
{
    auto& specs = CcuResSpecifications::GetInstance(fakeDevLogicId);
    specs.Deinit(); // SetUp 里的 SetupSpecsV2 会把 initFlag_ 置 true，不清掉 Init 会直接短路
    StubInitDependencies();
    MOCKER(RaTlvRequest).stubs().will(invoke(FakeTlvMemInfoNormal));
    gCapturedMemTypeBitmap = 0;
    gCapturedUdieIdx = 0;
    gCapturedRecvLength = 0;

    EXPECT_EQ(specs.Init(), HcclResult::HCCL_SUCCESS);
    EXPECT_TRUE(specs.initFlag_);
    // 请求侧断言：段集合必须是 XN|CKE、die 必须是当前 die，否则真机取段会失败而 UT 发现不了
    EXPECT_EQ(gCapturedMemTypeBitmap, CCU_MEM_TYPE_BITMAP);
    EXPECT_EQ(gCapturedUdieIdx, 0U);
    EXPECT_EQ(gCapturedRecvLength, static_cast<uint32_t>(sizeof(CcuMemTlvRsp)));
    EXPECT_EQ(specs.resSpecs_[0].memInfoNum, CCU_EXCHANGE_SEG_NUM);
    EXPECT_EQ(specs.resSpecs_[0].memInfoList[0].memVa, 0x100000ULL);
    EXPECT_EQ(specs.resSpecs_[0].memInfoList[0].memSize, 256U * 1024U);
    EXPECT_EQ(specs.resSpecs_[0].memInfoList[1].memVa, 0x140000ULL);
    EXPECT_EQ(specs.resSpecs_[0].memInfoList[1].memSize, 64U * 1024U);
    specs.Deinit(); // 还原单例状态，避免影响后续用例
}

TEST_F(CcuResSpecificationsTest, Ut_Init_When_TlvFail_Expect_ReturnHCCL_E_NETWORK)
{
    auto& specs = CcuResSpecifications::GetInstance(fakeDevLogicId);
    specs.Deinit();
    StubInitDependencies();
    MOCKER(RaTlvRequest).stubs().will(returnValue(-1));

    // 取段失败必须让 Init 失败，且不能留下"已初始化"的假状态
    EXPECT_EQ(specs.Init(), HcclResult::HCCL_E_NETWORK);
    EXPECT_FALSE(specs.initFlag_);
    EXPECT_EQ(specs.resSpecs_[0].memInfoNum, 0U);
    specs.Deinit();
}
