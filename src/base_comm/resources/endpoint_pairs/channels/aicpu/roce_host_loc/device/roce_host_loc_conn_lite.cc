/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "roce_host_loc_conn_lite.h"
#include "roce_vendor_1825_ops.h"

namespace Hccl {
constexpr u64 RDMA_DMA_MAX_SIZE = 0x80000000; // Byte, RDMA一次传输的最大size

void RoceHostLocConnLite::ParseSqContext(std::vector<char>& data)
{
    BinaryStream binaryStream(data);
    binaryStream >> sqContext.qpn;
    binaryStream >> sqContext.sqVa;
    binaryStream >> sqContext.wqeSize;
    binaryStream >> sqContext.depth;
    binaryStream >> sqContext.headAddr;
    binaryStream >> sqContext.tailAddr;
    binaryStream >> sqContext.dbHwVa;
    binaryStream >> sqContext.dbSwVa;
    binaryStream >> sqContext.sl;
    binaryStream >> sqContext.dbVendorSpecified;
}

void RoceHostLocConnLite::ParseCqContext(std::vector<char>& data)
{
    BinaryStream binaryStream(data);
    binaryStream >> cqContext.cqn;
    binaryStream >> cqContext.cqVa;
    binaryStream >> cqContext.cqeSize;
    binaryStream >> cqContext.cqDepth;
    binaryStream >> cqContext.headAddr;
    binaryStream >> cqContext.tailAddr;
    binaryStream >> cqContext.dbSwVa;
    binaryStream >> cqContext.dbVendorSpecified;
}

RoceHostLocConnLite::RoceHostLocConnLite(std::vector<char>& uniqueId)
{
    BinaryStream binaryStream(uniqueId);
    binaryStream >> dmaMode_;

    std::vector<char> sqUniqueId;
    binaryStream >> sqUniqueId;
    ParseSqContext(sqUniqueId);

    std::vector<char> cqUniqueId;
    binaryStream >> cqUniqueId;
    ParseCqContext(cqUniqueId);

    // 确定厂商
    GetVendorOps();
}

RoceHostLocConnLite::~RoceHostLocConnLite() {}

std::string RoceHostLocConnLite::Describe()
{
    uint8_t mtuShift
        = static_cast<uint8_t>((sqContext.dbVendorSpecified >> UB_DB_VENDOR_MTUSHIFT_SHIFT) & UB_DB_VENDOR_FIELD_MASK);
    uint8_t cos
        = static_cast<uint8_t>((sqContext.dbVendorSpecified >> UB_DB_VENDOR_COS_SHIFT) & UB_DB_VENDOR_FIELD_MASK);
    uint8_t sgidIndex = static_cast<uint8_t>(
        (sqContext.dbVendorSpecified >> UB_DB_VENDOR_SGID_INDEX_SHIFT) & UB_DB_VENDOR_SGID_INDEX_MASK);

    return StringFormat(
        "RoceHostLocConnLite[QPN=%u, SQ_VA=0x%llx, WQE_SIZE=%u, SQ_DEPTH=%u, SQ_HEAD_ADDR=0x%llx, SQ_TAIL_ADDR=0x%llx, "
        "SL=%u, DB_HW_VA=0x%llx, DB_SW_VA=0x%llx, MTU_SHIFT=%u, COS=%u, SGID_INDEX=%u, "
        "DB_VENDOR_SPECIFIED=0x%llx, CQN=%u, CQ_VA=0x%llx, CQE_SIZE=%u, CQ_DEPTH=%u, "
        "CQ_HEAD_ADDR=0x%llx, CQ_TAIL_ADDR=0x%llx, DB_HW_VA=0x%llx, DB_SW_VA=0x%llx, "
        "CQ_DB_VENDOR_SPECIFIED=0x%llx]",
        sqContext.qpn, sqContext.sqVa, sqContext.wqeSize, sqContext.depth, sqContext.headAddr, sqContext.tailAddr,
        sqContext.sl, sqContext.dbHwVa, sqContext.dbSwVa, mtuShift, cos, sgidIndex, sqContext.dbVendorSpecified,
        cqContext.cqn, cqContext.cqVa, cqContext.cqeSize, cqContext.cqDepth, cqContext.headAddr, cqContext.tailAddr,
        cqContext.dbHwVa, cqContext.dbSwVa, cqContext.dbVendorSpecified);
}

void RoceHostLocConnLite::GetVendorOps()
{
    if (rdmaOps_ != nullptr) {
        return;
    }
    switch (dmaMode_) {
        case 0: { // [PCIe] QBUF_DMA_MODE_DEFAULT
            HCCL_INFO("[RoceHostLocConnLite::%s] Now Aicpu NDA doesn't support PCIE !", __func__);
            rdmaOps_ = nullptr;
            break;
        }
        case 1: { // [UB] QBUF_DMA_MODE_INDEP_UB
            rdmaOps_ = std::make_unique<Roce1825Ops>(&sqContext, &cqContext);
            break;
        }
        default: {
            HCCL_INFO("[RoceHostLocConnLite::%s] Now dmaMode is unsupported !", __func__);
            rdmaOps_ = nullptr;
            break;
        }
    }
}

// 检查Ops不能为空
HcclResult RoceHostLocConnLite::CheckVendorOp()
{
    if (UNLIKELY(rdmaOps_ == nullptr)) {
        HCCL_ERROR("[%s] NDA Op is null, dmaMode_ is %d.", __func__, dmaMode_);
        return HcclResult::HCCL_E_INTERNAL;
    }
    return HcclResult::HCCL_SUCCESS;
}

HcclResult RoceHostLocConnLite::Read(
    const RmaBufSliceLite& loc, const RmtRmaBufSliceLite& rmt, const SqeConfigLite& cfg, u64& dbAddr, u64& dbValue)
{
    HCCL_INFO("[RoceHostLocConnLite::%s] Read start, loc size = %u", __func__, loc.GetSize());
    HcclResult vendorRet = CheckVendorOp();
    if (UNLIKELY(vendorRet != HcclResult::HCCL_SUCCESS)) {
        HCCL_ERROR("[%s] CheckVendorOp failed, ret[%d], dmaMode_[%d]", __func__, vendorRet, dmaMode_);
        return HCCL_E_INTERNAL;
    }

    // 分片操作
    CHK_RET(DoSlice(loc, rmt, [this, &cfg](const RmaBufSliceLite& locSlice, const RmtRmaBufSliceLite& rmtSlice) {
        return rdmaOps_->Read(locSlice, rmtSlice, cfg);
    }));

    // 构造Doorbell并返回
    CHK_RET(rdmaOps_->BuildDoorbell(dbAddr, dbValue));

    HCCL_INFO(
        "[RoceHostLocConnLite::%s] Read end, dbAddr = %llu, dbValue = %llu, conn[%s]", __func__, dbAddr, dbValue,
        Describe().c_str());
    return HCCL_SUCCESS;
}

HcclResult RoceHostLocConnLite::Write(
    const RmaBufSliceLite& loc, const RmtRmaBufSliceLite& rmt, const SqeConfigLite& cfg, u64& dbAddr, u64& dbValue)
{
    HCCL_INFO("[RoceHostLocConnLite::%s] Write start, loc size = %u", __func__, loc.GetSize());
    HcclResult vendorRet = CheckVendorOp();
    if (UNLIKELY(vendorRet != HcclResult::HCCL_SUCCESS)) {
        HCCL_ERROR("[%s] CheckVendorOp failed, ret[%d], dmaMode_[%d]", __func__, vendorRet, dmaMode_);
        return HCCL_E_INTERNAL;
    }

    // 分片操作
    CHK_RET(DoSlice(loc, rmt, [this, &cfg](const RmaBufSliceLite& locSlice, const RmtRmaBufSliceLite& rmtSlice) {
        return rdmaOps_->Write(locSlice, rmtSlice, cfg);
    }));

    // 构造Doorbell并返回
    CHK_RET(rdmaOps_->BuildDoorbell(dbAddr, dbValue));

    HCCL_INFO(
        "[RoceHostLocConnLite::%s] Write end, dbAddr = 0x%llx, dbValue = 0x%llx, conn[%s]", __func__, dbAddr, dbValue,
        Describe().c_str());
    return HCCL_SUCCESS;
}

HcclResult RoceHostLocConnLite::WriteReduce(
    const RmaBufSliceLite& loc, const RmtRmaBufSliceLite& rmt, const SqeConfigLite& cfg, DataType dataType,
    ReduceOp reduceOp, u64& dbAddr, u64& dbValue)
{
    HCCL_INFO("[RoceHostLocConnLite::%s] WriteReduce start, loc size = %u", __func__, loc.GetSize());
    HcclResult vendorRet = CheckVendorOp();
    if (UNLIKELY(vendorRet != HcclResult::HCCL_SUCCESS)) {
        HCCL_ERROR("[%s] CheckVendorOp failed, ret[%d], dmaMode_[%d]", __func__, vendorRet, dmaMode_);
        return HCCL_E_INTERNAL;
    }

    // 分片操作
    CHK_RET(DoSlice(
        loc, rmt,
        [this, &cfg, dataType, reduceOp](const RmaBufSliceLite& locSlice, const RmtRmaBufSliceLite& rmtSlice) {
            return rdmaOps_->WriteReduce(locSlice, rmtSlice, cfg, dataType, reduceOp);
        }));

    // 构造Doorbell并返回
    CHK_RET(rdmaOps_->BuildDoorbell(dbAddr, dbValue));

    HCCL_INFO(
        "[RoceHostLocConnLite::%s] WriteReduce end, dbAddr = %llu, dbValue = %llu, conn[%s]", __func__, dbAddr, dbValue,
        Describe().c_str());
    return HCCL_SUCCESS;
}

HcclResult RoceHostLocConnLite::WriteWithNotify(
    const RmaBufSliceLite& loc, const RmtRmaBufSliceLite& rmt, const RmaBufSliceLite& locNotify,
    const RmtRmaBufSliceLite& notify, const SqeConfigLite& cfg, u64& dbAddr, u64& dbValue)
{
    HCCL_INFO("[RoceHostLocConnLite::%s] WriteWithNotify start, loc size = %u", __func__, loc.GetSize());
    HcclResult vendorRet = CheckVendorOp();
    if (UNLIKELY(vendorRet != HcclResult::HCCL_SUCCESS)) {
        HCCL_ERROR("[%s] CheckVendorOp failed, ret[%d], dmaMode_[%d]", __func__, vendorRet, dmaMode_);
        return HCCL_E_INTERNAL;
    }

    // 分片操作
    CHK_RET(DoSlice(loc, rmt, [this, &cfg](const RmaBufSliceLite& locSlice, const RmtRmaBufSliceLite& rmtSlice) {
        return rdmaOps_->Write(locSlice, rmtSlice, cfg);
    }));

    // 补充一个notify操作
    CHK_RET(rdmaOps_->Write(locNotify, notify, cfg));

    // 构造Doorbell并返回
    CHK_RET(rdmaOps_->BuildDoorbell(dbAddr, dbValue));

    HCCL_INFO(
        "[RoceHostLocConnLite::%s] WriteWithNotify end, dbAddr = %llu, dbValue = %llu, conn[%s]", __func__, dbAddr,
        dbValue, Describe().c_str());
    return HCCL_SUCCESS;
}

HcclResult RoceHostLocConnLite::WriteReduceWithNotify(
    const RmaBufSliceLite& loc, const RmtRmaBufSliceLite& rmt, const RmaBufSliceLite& locNotify,
    const RmtRmaBufSliceLite& notify, const SqeConfigLite& cfg, DataType dataType, ReduceOp reduceOp, u64& dbAddr,
    u64& dbValue)
{
    HCCL_INFO("[RoceHostLocConnLite::%s] WriteReduceWithNotify start, loc size = %u", __func__, loc.GetSize());
    HcclResult vendorRet = CheckVendorOp();
    if (UNLIKELY(vendorRet != HcclResult::HCCL_SUCCESS)) {
        HCCL_ERROR("[%s] CheckVendorOp failed, ret[%d], dmaMode_[%d]", __func__, vendorRet, dmaMode_);
        return HCCL_E_INTERNAL;
    }

    // 分片操作
    CHK_RET(DoSlice(
        loc, rmt,
        [this, &cfg, dataType, reduceOp](const RmaBufSliceLite& locSlice, const RmtRmaBufSliceLite& rmtSlice) {
            return rdmaOps_->WriteReduce(locSlice, rmtSlice, cfg, dataType, reduceOp);
        }));

    // 补充一个notify操作
    CHK_RET(rdmaOps_->Write(locNotify, notify, cfg));

    // 构造Doorbell并返回
    CHK_RET(rdmaOps_->BuildDoorbell(dbAddr, dbValue));

    HCCL_INFO(
        "[RoceHostLocConnLite::%s] WriteReduceWithNotify end, dbAddr = %llu, dbValue = %llu, conn[%s]", __func__,
        dbAddr, dbValue, Describe().c_str());
    return HCCL_SUCCESS;
}

HcclResult RoceHostLocConnLite::DoSlice(
    const RmaBufSliceLite& loc, const RmtRmaBufSliceLite& rmt,
    const std::function<HcclResult(const RmaBufSliceLite&, const RmtRmaBufSliceLite&)>& op) const
{
    const u64 len = loc.GetSize();
    const u32 fullSlices = static_cast<u32>(len / RDMA_DMA_MAX_SIZE);
    const u32 remain = static_cast<u32>(len % RDMA_DMA_MAX_SIZE);
    const u32 totalSlices = fullSlices + (remain > 0 ? 1 : 0);

    for (u32 sliceIdx = 0; sliceIdx < totalSlices; sliceIdx++) {
        const u64 offset = static_cast<u64>(sliceIdx) * RDMA_DMA_MAX_SIZE;
        const u64 localAddr = loc.GetAddr() + offset;
        const u64 remoteAddr = rmt.GetAddr() + offset;
        const u32 sliceSize = (sliceIdx == totalSlices - 1 && remain > 0) ? remain : RDMA_DMA_MAX_SIZE;

        RmaBufSliceLite locSlice(localAddr, sliceSize, loc.GetLkey(), 0);
        RmtRmaBufSliceLite rmtSlice(remoteAddr, sliceSize, rmt.GetRkey(), 0, 0, UINT32_MAX);

        HCCL_INFO(
            "[RoceHostLocConnLite::%s] Slice[%u]: offset=0x%llx, localAddr=0x%llx, "
            "remoteAddr=0x%llx, size=0x%x",
            __func__, sliceIdx, offset, localAddr, remoteAddr, sliceSize);

        CHK_RET(op(locSlice, rmtSlice));
    }
    return HCCL_SUCCESS;
}

HcclResult RoceHostLocConnLite::PollCq(
    int32_t numEntries, int32_t timeOut, std::vector<int32_t>& errList, u64& dbAddr, u64& dbValue)
{
    HcclResult ret = HCCL_SUCCESS;

    CHK_RET(CheckVendorOp());

    // Poll numEntries个Cqe, 只返回异常的status
    ret = rdmaOps_->PollCq(numEntries, timeOut, errList);

    // Build And Ring Cq Soft DB
    rdmaOps_->BuildCqDoorbell(dbAddr, dbValue);

    // 返回前构造cq DB; 超时属于可预期情况不打ERROR, 其余异常打ERROR
    if (ret != HCCL_SUCCESS) {
        if (ret != HCCL_E_TIMEOUT) {
            HCCL_ERROR("[RoceHostLocConnLite::%s] PollCq error, error code: %u", __func__, ret);
        }
        return ret;
    }
    return HCCL_SUCCESS;
}

} // namespace Hccl
