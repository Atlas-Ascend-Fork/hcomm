/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "common/cast_utils_pub.h"
#include "./roce_host_loc_connection.h"
#include "../../host/exchange_rdma_conn_dto.h"
#include "log.h"
#include "acl/acl_rt.h"
#include "hccp.h"
#include "orion_adapter_rts.h"

namespace hcomm {
static constexpr uint32_t DEFAULT_CQN = 0;
// DbVendorSpecified bitfield layout, matching Roce3DbEntry.dw0.bs:
//   cos       at bits 24-26 (3 bits)
//   mtuShift  at bits 50-52 (3 bits)
//   sgidIndex at bits 53-59 (7 bits)
static constexpr uint32_t UB_DB_VENDOR_COS_SHIFT = 24;
static constexpr uint32_t UB_DB_VENDOR_MTUSHIFT_SHIFT = 50;
static constexpr uint32_t UB_DB_VENDOR_SGID_INDEX_SHIFT = 53;
static constexpr uint32_t UB_DB_VENDOR_FIELD_MASK = 0x7;
static constexpr uint32_t UB_DB_VENDOR_SGID_INDEX_MASK = 0x7F;
static constexpr uint64_t UB_QP_VENDOR_SGID_INDEX_MASK = 0xFF00;
static constexpr uint32_t UB_QP_VENDOR_SGID_INDEX_SHIFT = 8;

RoceHostLocConnection::RoceHostLocConnection(Hccl::Socket* socket, RdmaHandle rdmaHandle, uint32_t cqAttrFlags)
    : socket_(socket),
      rdmaHandle_(rdmaHandle),
      cqAttrFlags_(cqAttrFlags),
      ndaQpInfo_{}
{}

HcclResult RoceHostLocConnection::Init()
{
    if (rdmaConnStatus_ != RdmaConnStatus::CLOSED) {
        HCCL_INFO(
            "[RoceHostLocConnection::%s] status[%s] does not need init.", __func__, rdmaConnStatus_.Describe().c_str());
        return HCCL_SUCCESS;
    }

    GetNdaOps();
    CHK_RET(GetDirectFlag());
    CHK_RET(GetDmaMode());

    rdmaConnStatus_ = RdmaConnStatus::INIT;
    return HCCL_SUCCESS;
}

RoceHostLocConnection::~RoceHostLocConnection()
{
    if (rdmaConnStatus_ == RdmaConnStatus::CLOSED || rdmaConnStatus_ == RdmaConnStatus::INIT) {
        return;
    }
    HcclResult ret = DestroyQp();
    if (ret != HCCL_SUCCESS) {
        HCCL_ERROR("[RoceHostLocConnection::%s] call DestroyQp failed: hcclRet -> %d", __func__, ret);
    }
}

std::string RoceHostLocConnection::Describe() const
{
    return Hccl::StringFormat("RoceHostLocConnection[status=%s]", rdmaConnStatus_.Describe().c_str());
}

static void* NdaAlloc(size_t size)
{
    void* ptr = nullptr;
    aclError ret = aclrtMalloc(&ptr, size, static_cast<aclrtMemMallocPolicy>(ACL_MEM_TYPE_HIGH_BAND_WIDTH));
    if (ret != ACL_SUCCESS) {
        HCCL_ERROR("[NdaAlloc] aclrtMalloc failed, ret[%d], size[%zu]", ret, size);
        return nullptr;
    }
    return ptr;
}

static void NdaFree(void* ptr)
{
    if (ptr == nullptr) {
        return;
    }
    aclError ret = aclrtFree(ptr);
    if (ret != ACL_SUCCESS) {
        HCCL_ERROR("[NdaFree] aclrtFree failed, ret[%d], ptr[%p]", ret, ptr);
    }
}

namespace {
    HcclResult GetHrtMemcpyKind(uint32_t direct, Hccl::rtMemcpyKind_t& kind)
    {
        switch (direct) {
            case MEMCPY_DIRECT_HOST_TO_HOST: {
                kind = Hccl::RT_MEMCPY_HOST_TO_HOST;
                break;
            }
            case MEMCPY_DIRECT_HOST_TO_DEVICE: {
                kind = Hccl::RT_MEMCPY_HOST_TO_DEVICE;
                break;
            }
            case MEMCPY_DIRECT_DEVICE_TO_HOST: {
                kind = Hccl::RT_MEMCPY_DEVICE_TO_HOST;
                break;
            }
            case MEMCPY_DIRECT_DEVICE_TO_DEVICE: {
                kind = Hccl::RT_MEMCPY_DEVICE_TO_DEVICE;
                break;
            }
            default: {
                HCCL_ERROR("[RoceHostLocConnection::GetNdaOps] Not support the memory copy type[%d].", direct);
                return HCCL_E_PARA;
            }
        }
        return HCCL_SUCCESS;
    }
} // namespace

void RoceHostLocConnection::GetNdaOps()
{
    ndaOps_ = {
        .alloc = NdaAlloc,
        .free = NdaFree,
        .memset_s =
            [](void* dst, int value, size_t count) {
                HcclResult ret = Hccl::HrtMemsetWithValue(dst, count, count, value);
                if (ret != HCCL_SUCCESS) {
                    HCCL_ERROR(
                        "[RoceHostLocConnection::GetNdaOps] HrtMemsetWithValue failed, ret[%d], "
                        "dst[%p], value[%d], count[%zu]",
                        ret, dst, value, count);
                }
            },
        .memcpy_s = [](void* dst, size_t dstSize, void* src, size_t srcSize, uint32_t direct) -> int {
            Hccl::rtMemcpyKind_t kind = Hccl::RT_MEMCPY_HOST_TO_HOST;
            if (GetHrtMemcpyKind(direct, kind) != HCCL_SUCCESS) {
                return -1;
            }
            HcclResult ret = Hccl::HrtMemcpy(dst, dstSize, src, srcSize, kind);
            if (ret != HCCL_SUCCESS) {
                HCCL_ERROR(
                    "[RoceHostLocConnection::GetNdaOps] HrtMemcpy failed, ret[%d], dst[%p], src[%p], "
                    "dstSize[%zu], srcSize[%zu]",
                    ret, dst, src, dstSize, srcSize);
                return -1;
            }
            return 0;
        },
    };
}

HcclResult RoceHostLocConnection::GetDirectFlag()
{
    s32 ret = RaNdaGetDirectFlag(rdmaHandle_, &directFlag_);
    if (ret != 0) {
        HCCL_ERROR(
            "[RoceHostLocConnection::%s] errNo[0x%016llx] get directFlag fail. "
            "return[%d], params: rdmaHandle[%p], directFlag[%d]",
            __func__, HCCL_ERROR_CODE(HCCL_E_INTERNAL), ret, rdmaHandle_, directFlag_);
        return HCCL_E_INTERNAL;
    }
    return HCCL_SUCCESS;
}

HcclResult RoceHostLocConnection::GetDmaMode()
{
    switch (directFlag_) {
        case DIRECT_FLAG_PCIE: {
            dmaMode_ = QBUF_DMA_MODE_DEFAULT;
            break;
        }
        case DIRECT_FLAG_UB: {
            dmaMode_ = QBUF_DMA_MODE_INDEP_UB;
            break;
        }
        default: {
            HCCL_ERROR("[RoceHostLocConnection::%s] Not support the directFlag [%d].", __func__, directFlag_);
            dmaMode_ = QBUF_DMA_MODE_MAX;
            return HCCL_E_INTERNAL;
        }
    }
    HCCL_INFO("[RoceHostLocConnection::%s] directFlag[%d], dmaMode[%d]", __func__, directFlag_, dmaMode_);
    return HCCL_SUCCESS;
}

HcclResult RoceHostLocConnection::CreateQp()
{
    if (socket_->GetAsyncStatus() != Hccl::SocketStatus::OK) {
        HCCL_WARNING("[RoceHostLocConnection::%s] socket status is not ok, please check socket connection.", __func__);
        return HCCL_E_AGAIN;
    }

    // 上一轮QP已创建但后续RS配置/内存申请失败时会重入本函数，先回收旧QP/CQ，
    // 避免新句柄覆盖旧句柄导致网卡侧资源泄漏
    if (rdmaConnStatus_ == RdmaConnStatus::QP_CREATED) {
        CHK_RET(DestroyQp());
        rdmaConnStatus_ = RdmaConnStatus::INIT;
    } else if (rdmaConnStatus_ != RdmaConnStatus::INIT) {
        HCCL_ERROR(
            "[RoceHostLocConnection::%s] invalid status[%s] for create qp.", __func__,
            rdmaConnStatus_.Describe().c_str());
        return HCCL_E_INTERNAL;
    }

    // cqAttrFlags不为默认值0时，仅QBUF_DMA_MODE_DEFAULT（云脉网卡）支持配置，NPU网卡（INDEP_UB）不支持
    uint32_t cqAttrFlags = 0;
    if (cqAttrFlags_ != 0) {
        if (dmaMode_ == QBUF_DMA_MODE_INDEP_UB) {
            HCCL_ERROR(
                "[RoceHostLocConnection::%s] NPU NIC does not support configuring cqAttrFlags[%u].", __func__,
                cqAttrFlags_);
            return HCCL_E_NOT_SUPPORT;
        }
        cqAttrFlags = cqAttrFlags_;
        HCCL_WARNING("[RoceHostLocConnection::%s] CqAttrFlags is configured to [%u].", __func__, cqAttrFlags);
    }

    CHK_RET(Hccl::HrtRaNdaCqCreate(rdmaHandle_, &ndaOps_, dmaMode_, cqAttrFlags, &ndaCqInfo_, &cqHandle_));

    HcclResult qpRet = Hccl::HrtRaNdaQpCreate(rdmaHandle_, &ndaOps_, dmaMode_, &ndaCqInfo_, &ndaQpInfo_, &qpHandle_);
    if (qpRet != HCCL_SUCCESS) {
        HcclResult cqRet = Hccl::HrtRaNdaCqDestroy(rdmaHandle_, cqHandle_);
        if (cqRet != HCCL_SUCCESS) {
            HCCL_ERROR("[RoceHostLocConnection::%s] HrtRaNdaCqDestroy failed, ret[%d]", __func__, cqRet);
        }
        cqHandle_ = nullptr;
        return qpRet;
    }
    // 状态提前置位，确保后续RS配置或内存申请失败时析构可统一回收QP/CQ
    rdmaConnStatus_ = RdmaConnStatus::QP_CREATED;

    // QP创建后立即刷新RS侧QoS/超时/重传配置，避免ModifyQp时TC/SL一致性校验失败
    struct QosAttr qosAttr = {};
    qosAttr.tc = qpInfo_.trafficClass;
    qosAttr.sl = qpInfo_.serviceLevel;
    s32 ret = RaSetQpAttrQos(qpHandle_, &qosAttr);
    CHK_PRT_RET(
        ret != 0,
        HCCL_ERROR(
            "[RoceHostLocConnection::%s] RaSetQpAttrQos failed, ret[%d], tc[%u], sl[%u]", __func__, ret, qosAttr.tc,
            qosAttr.sl),
        HCCL_E_NETWORK);
    ret = RaSetQpAttrTimeout(qpHandle_, &(qpInfo_.retryInterval));
    CHK_PRT_RET(
        ret != 0,
        HCCL_ERROR(
            "[RoceHostLocConnection::%s] RaSetQpAttrTimeout failed, ret[%d], retryInterval[%u]", __func__, ret,
            qpInfo_.retryInterval),
        HCCL_E_NETWORK);
    ret = RaSetQpAttrRetryCnt(qpHandle_, &(qpInfo_.retryCnt));
    CHK_PRT_RET(
        ret != 0,
        HCCL_ERROR(
            "[RoceHostLocConnection::%s] RaSetQpAttrRetryCnt failed, ret[%d], retryCnt[%u]", __func__, ret,
            qpInfo_.retryCnt),
        HCCL_E_NETWORK);
    HCCL_INFO(
        "[RoceHostLocConnection::%s] set qp rs attr success, tc[%u], sl[%u], retryInterval[%u], retryCnt[%u].",
        __func__, qosAttr.tc, qosAttr.sl, qpInfo_.retryInterval, qpInfo_.retryCnt);

    SqPiMem_ = hccl::DeviceMem::alloc(sizeof(void*));
    SqCiMem_ = hccl::DeviceMem::alloc(sizeof(void*));
    CqPiMem_ = hccl::DeviceMem::alloc(sizeof(void*));
    CqCiMem_ = hccl::DeviceMem::alloc(sizeof(void*));
    CHK_PRT_RET(
        !SqPiMem_ || !SqCiMem_ || !CqPiMem_ || !CqCiMem_,
        HCCL_ERROR(
            "[RoceHostLocConnection::%s] DeviceMem::alloc for SqPi_ or SqCi_ or CqPi_ or CqCi_ failed, size=%zu",
            __func__, sizeof(void*)),
        HCCL_E_MEMORY);

    return HCCL_SUCCESS;
}

HcclResult RoceHostLocConnection::DestroyQp()
{
    if (rdmaConnStatus_ == RdmaConnStatus::CLOSED || rdmaConnStatus_ == RdmaConnStatus::INIT) {
        return HCCL_SUCCESS;
    }

    HcclResult ret = HCCL_SUCCESS;

    if (qpHandle_ != nullptr) {
        Hccl::HrtRaQpDestroy(qpHandle_);
        qpHandle_ = nullptr;
    }

    if (cqHandle_ != nullptr) {
        ret = Hccl::HrtRaNdaCqDestroy(rdmaHandle_, cqHandle_);
        if (ret != HCCL_SUCCESS) {
            HCCL_ERROR("[RoceHostLocConnection::%s] HrtRaNdaCqDestroy failed, ret[%d]", __func__, ret);
        }
        cqHandle_ = nullptr;
    }

    SqPiMem_ = hccl::DeviceMem();
    SqCiMem_ = hccl::DeviceMem();
    CqPiMem_ = hccl::DeviceMem();
    CqCiMem_ = hccl::DeviceMem();

    rdmaConnStatus_ = RdmaConnStatus::CLOSED;
    return ret;
}

HcclResult RoceHostLocConnection::GetExchangeDto(std::unique_ptr<Hccl::Serializable>& serial)
{
    if (rdmaConnStatus_ != RdmaConnStatus::QP_CREATED && rdmaConnStatus_ != RdmaConnStatus::QP_MODIFIED) {
        HCCL_ERROR(
            "[RoceHostLocConnection::%s] status[%s] is not expected.", __func__, rdmaConnStatus_.Describe().c_str());
        return HCCL_E_AGAIN;
    }

    struct QpAttr localQpAttr {};
    s32 ret = RaGetQpAttr(qpHandle_, &localQpAttr);
    if (ret != 0) {
        HCCL_ERROR("[RoceHostLocConnection::%s]RaGetQpAttr failed, ret[%d]", __func__, ret);
        return HCCL_E_ROCE_CONNECT;
    }
    std::unique_ptr<ExchangeRdmaConnDto> dto = nullptr;
    EXCEPTION_CATCH(
        dto = std::make_unique<ExchangeRdmaConnDto>(localQpAttr.qpn, localQpAttr.psn, localQpAttr.gidIdx),
        return HCCL_E_PTR);
    CHK_SAFETY_FUNC_RET(memcpy_s(dto->gid_, HCCP_GID_RAW_LEN, localQpAttr.gid, HCCP_GID_RAW_LEN));
    serial = std::unique_ptr<Hccl::Serializable>(std::move(dto));
    return HCCL_SUCCESS;
}

HcclResult RoceHostLocConnection::ParseRmtExchangeDto(const Hccl::Serializable& rmtDto)
{
    auto dto = dynamic_cast<const ExchangeRdmaConnDto&>(rmtDto);
    HCCL_INFO("[RoceHostLocConnection::%s] remoteConnDto[%s]", __func__, dto.Describe().c_str());
    rmtQpAttr_.psn = dto.psn_;
    rmtQpAttr_.qpn = dto.qpn_;
    rmtQpAttr_.gid_idx = dto.gid_idx_;
    CHK_SAFETY_FUNC_RET(memcpy_s(rmtQpAttr_.gid, HCCP_GID_RAW_LEN, dto.gid_, HCCP_GID_RAW_LEN));
    return HCCL_SUCCESS;
}

HcclResult RoceHostLocConnection::ModifyQp()
{
    if (rdmaConnStatus_ == RdmaConnStatus::QP_MODIFIED) {
        HCCL_WARNING(
            "[RoceHostLocConnection::%s] modify qp already, status[%s].", __func__, rdmaConnStatus_.Describe().c_str());
        return HCCL_SUCCESS;
    }
    if (rdmaConnStatus_ != RdmaConnStatus::QP_CREATED) {
        HCCL_ERROR(
            "[RoceHostLocConnection::%s] status[%s] is not expected.", __func__, rdmaConnStatus_.Describe().c_str());
        return HCCL_E_AGAIN;
    }

    if (!rmtQpAttr_.IsValid()) {
        HCCL_ERROR("[RoceHostLocConnection::%s] remote Qp Attr is empty, exchange qp attr first", __func__);
        return HCCL_E_INTERNAL;
    }

    struct QpAttr localQpAttr {};
    s32 ret = RaGetQpAttr(qpHandle_, &localQpAttr);
    if (ret != 0) {
        HCCL_ERROR("[RoceHostLocConnection::%s]RaGetQpAttr failed, ret[%d]", __func__, ret);
        return HCCL_E_ROCE_CONNECT;
    }

    struct TypicalQp localQp = {};
    struct TypicalQp rmtQp = {};
    localQp.sl = qpInfo_.serviceLevel;
    localQp.tc = qpInfo_.trafficClass;
    localQp.retryCnt = qpInfo_.retryCnt;
    localQp.retryTime = qpInfo_.retryInterval;
    localQp.qpn = localQpAttr.qpn;
    localQp.psn = localQpAttr.psn;
    localQp.gidIdx = localQpAttr.gidIdx;
    localQp.udpSport = qpInfo_.udpSport;
    localQp.lagPort = qpInfo_.lagPort;
    (void)memcpy_s(localQp.gid, HCCP_GID_RAW_LEN, localQpAttr.gid, HCCP_GID_RAW_LEN);
    rmtQp.sl = qpInfo_.serviceLevel;
    rmtQp.tc = qpInfo_.trafficClass;
    rmtQp.retryCnt = qpInfo_.retryCnt;
    rmtQp.retryTime = qpInfo_.retryInterval;
    rmtQp.qpn = rmtQpAttr_.qpn;
    rmtQp.psn = rmtQpAttr_.psn;
    rmtQp.gidIdx = rmtQpAttr_.gid_idx;
    (void)memcpy_s(rmtQp.gid, HCCP_GID_RAW_LEN, rmtQpAttr_.gid, HCCP_GID_RAW_LEN);
    ret = RaTypicalQpModify(qpHandle_, &localQp, &rmtQp);
    if (ret != 0) {
        HCCL_ERROR("[RoceHostLocConnection::%s] modify qp failed, ret(%d)", __func__, ret);
        return HCCL_E_ROCE_CONNECT;
    }
    if (qpInfo_.lbValue >= 0) {
        ret = RaSetQpLbValue(qpHandle_, qpInfo_.lbValue);
        if (ret != 0) {
            HCCL_ERROR("[RoceHostLocConnection::%s] set lbValue[%d] failed, ret(%d)", __func__, qpInfo_.lbValue, ret);
            return HCCL_E_ROCE_CONNECT;
        }
    }
    rdmaConnStatus_ = RdmaConnStatus::QP_MODIFIED;
    return HCCL_SUCCESS;
}

HcclResult RoceHostLocConnection::BuildSqContext(SqContext* context)
{
    if (context == nullptr) {
        HCCL_ERROR("[RoceHostLocConnection::%s] Invalid null pointer for context.", __func__);
        return HCCL_E_PTR;
    }

    // 零初始化roceSq, 确保不同dmaMode下未使用字段有确定值
    (void)memset_s(
        &context->contextInfo.roceSq, sizeof(context->contextInfo.roceSq), 0, sizeof(context->contextInfo.roceSq));
    struct QpAttr localQpAttr {};
    s32 ret = RaGetQpAttr(qpHandle_, &localQpAttr);
    if (ret != 0) {
        HCCL_ERROR("[RoceHostLocConnection::%s]RaGetQpAttr failed, ret[%d]", __func__, ret);
        return HCCL_E_ROCE_CONNECT;
    }

    context->type = SQ_CONTEXT_TYPE_ROCE;
    context->contextInfo.roceSq.qpn = localQpAttr.qpn;
    context->contextInfo.roceSq.sqVa = ndaQpInfo_.sqInfo.qBuf.base;
    context->contextInfo.roceSq.wqeSize = ndaQpInfo_.sqInfo.qBuf.entrySize;
    context->contextInfo.roceSq.depth = ndaQpInfo_.sqInfo.qBuf.entryCnt;
    context->contextInfo.roceSq.headAddr = ReinterpretAs<uint64_t>(SqPiMem_.ptr());
    context->contextInfo.roceSq.tailAddr = ReinterpretAs<uint64_t>(SqCiMem_.ptr());
    context->contextInfo.roceSq.sl = qpInfo_.serviceLevel;
    context->contextInfo.roceSq.dbHwVa = ReinterpretAs<uint64_t>(ndaQpInfo_.sqInfo.dbHwVa.iovBase);
    // PCIe模式(DEFAULT)和UBNIC模式(INDEP_UB)均填入软DB地址, 供上层按需选择使用
    context->contextInfo.roceSq.dbSwVa = ReinterpretAs<uint64_t>(ndaQpInfo_.sqInfo.dbrPiVa.iovBase);
    if (dmaMode_ == QBUF_DMA_MODE_INDEP_UB) {
        const uint8_t mtuShift = static_cast<uint8_t>(localQpAttr.pathMtu - 1);
        const uint8_t dbCos = static_cast<uint8_t>(localQpAttr.vendorPrivInfo & 0xFF);
        const uint8_t sgidIndex = static_cast<uint8_t>(
            (localQpAttr.vendorPrivInfo & UB_QP_VENDOR_SGID_INDEX_MASK) >> UB_QP_VENDOR_SGID_INDEX_SHIFT);
        auto& dbVendorSpecified = context->contextInfo.roceSq.dbVendorSpecified;
        dbVendorSpecified |= (static_cast<uint64_t>(mtuShift & UB_DB_VENDOR_FIELD_MASK) << UB_DB_VENDOR_MTUSHIFT_SHIFT);
        dbVendorSpecified |= (static_cast<uint64_t>(dbCos & UB_DB_VENDOR_FIELD_MASK) << UB_DB_VENDOR_COS_SHIFT);
        dbVendorSpecified
            |= (static_cast<uint64_t>(sgidIndex & UB_DB_VENDOR_SGID_INDEX_MASK) << UB_DB_VENDOR_SGID_INDEX_SHIFT);

        HCCL_INFO(
            "[RoceHostLocConnection::%s] mtuShift=%u, dbCos=%u, sgidIndex=%u", __func__, mtuShift, dbCos, sgidIndex);
    }

    HCCL_INFO(
        "[RoceHostLocConnection::%s] type=%u, QPN=%u, SQ_VA=0x%llx, WQE_SIZE=%u, "
        "SQ_DEPTH=%u, SQ_HEAD_ADDR=0x%llx, SQ_TAIL_ADDR=0x%llx, "
        "SL=%u, DB_HW_VA=0x%llx, DB_SW_VA=0x%llx,"
        "DbVendorSpecified=0x%llx",
        __func__, context->type, context->contextInfo.roceSq.qpn, context->contextInfo.roceSq.sqVa,
        context->contextInfo.roceSq.wqeSize, context->contextInfo.roceSq.depth, context->contextInfo.roceSq.headAddr,
        context->contextInfo.roceSq.tailAddr, context->contextInfo.roceSq.sl, context->contextInfo.roceSq.dbHwVa,
        context->contextInfo.roceSq.dbSwVa, context->contextInfo.roceSq.dbVendorSpecified);
    return HCCL_SUCCESS;
}

HcclResult RoceHostLocConnection::BuildCqContext(CqContext* context)
{
    if (context == nullptr) {
        HCCL_ERROR("[RoceHostLocConnection::%s] Invalid null pointer for context.", __func__);
        return HCCL_E_PTR;
    }

    // 零初始化roceCq, 确保不同dmaMode下未使用字段有确定值
    (void)memset_s(
        &context->contextInfo.roceCq, sizeof(context->contextInfo.roceCq), 0, sizeof(context->contextInfo.roceCq));

    context->type = CQ_CONTEXT_TYPE_ROCE;
    context->contextInfo.roceCq.cqVa = ndaCqInfo_.cqInfo.qBuf.base;
    context->contextInfo.roceCq.cqeSize = ndaCqInfo_.cqInfo.qBuf.entrySize;
    context->contextInfo.roceCq.cqDepth = ndaCqInfo_.cqInfo.qBuf.entryCnt;
    context->contextInfo.roceCq.headAddr = ReinterpretAs<uint64_t>(CqPiMem_.ptr());
    context->contextInfo.roceCq.tailAddr = ReinterpretAs<uint64_t>(CqCiMem_.ptr());
    // PCIe模式(DEFAULT): 硬/软DB均填入, 供上层按需选择; UBNIC模式(INDEP_UB): 仅使用软DB
    context->contextInfo.roceCq.dbSwVa = ReinterpretAs<uint64_t>(ndaCqInfo_.cqInfo.dbrCiVa.iovBase);
    if (dmaMode_ == QBUF_DMA_MODE_DEFAULT) {
        context->contextInfo.roceCq.cqn = ndaCqInfo_.resv[0]; // 云脉网卡NDA直驱，协商ndaCqInfo_.resv[0]字段为CQN
        context->contextInfo.roceCq.dbHwVa = ReinterpretAs<uint64_t>(ndaCqInfo_.cqInfo.dbHwVa.iovBase);
    } else {
        context->contextInfo.roceCq.cqn = DEFAULT_CQN;
    }

    HCCL_INFO(
        "[RoceHostLocConnection::%s] type=%u, CQN=%u, CQ_VA=0x%llx, CQE_SIZE=%u, CQ_DEPTH=%u, "
        "CQ_HEAD_ADDR=0x%llx, CQ_TAIL_ADDR=0x%llx, DB_HW_VA=0x%llx, DB_SW_VA=0x%llx]",
        __func__, context->type, context->contextInfo.roceCq.cqn, context->contextInfo.roceCq.cqVa,
        context->contextInfo.roceCq.cqeSize, context->contextInfo.roceCq.cqDepth, context->contextInfo.roceCq.headAddr,
        context->contextInfo.roceCq.tailAddr, context->contextInfo.roceCq.dbHwVa, context->contextInfo.roceCq.dbSwVa);

    return HCCL_SUCCESS;
}

std::vector<char> RoceHostLocConnection::GetSqUniqueId() const
{
    HCCL_DEBUG("[RoceHostLocConnection::%s] start packing sq uniqueId", __func__);
    struct QpAttr localQpAttr {};
    s32 ret = RaGetQpAttr(qpHandle_, &localQpAttr);
    if (ret != 0) {
        HCCL_ERROR("[RoceHostLocConnection::%s]RaGetQpAttr failed, ret[%d]", __func__, ret);
        return {};
    }
    const uint8_t mtuShift = static_cast<uint8_t>(localQpAttr.pathMtu - 1);
    const uint8_t dbCos = static_cast<uint8_t>(localQpAttr.vendorPrivInfo & 0xFF);
    const uint8_t sgidIndex = static_cast<uint8_t>(
        (localQpAttr.vendorPrivInfo & UB_QP_VENDOR_SGID_INDEX_MASK) >> UB_QP_VENDOR_SGID_INDEX_SHIFT);
    uint64_t dbVendorSpecified = 0;
    dbVendorSpecified |= (static_cast<uint64_t>(mtuShift & UB_DB_VENDOR_FIELD_MASK) << UB_DB_VENDOR_MTUSHIFT_SHIFT);
    dbVendorSpecified |= (static_cast<uint64_t>(dbCos & UB_DB_VENDOR_FIELD_MASK) << UB_DB_VENDOR_COS_SHIFT);
    dbVendorSpecified
        |= (static_cast<uint64_t>(sgidIndex & UB_DB_VENDOR_SGID_INDEX_MASK) << UB_DB_VENDOR_SGID_INDEX_SHIFT);

    Hccl::BinaryStream binaryStream;
    // 打包1825网卡NDA直驱资源
    binaryStream << localQpAttr.qpn;
    binaryStream << ndaQpInfo_.sqInfo.qBuf.base;
    binaryStream << ndaQpInfo_.sqInfo.qBuf.entrySize;
    binaryStream << ndaQpInfo_.sqInfo.qBuf.entryCnt;
    binaryStream << (ReinterpretAs<uint64_t>(SqPiMem_.ptr()));
    binaryStream << (ReinterpretAs<uint64_t>(SqCiMem_.ptr()));
    binaryStream << (ReinterpretAs<uint64_t>(ndaQpInfo_.sqInfo.dbHwVa.iovBase));
    binaryStream << (ReinterpretAs<uint64_t>(ndaQpInfo_.sqInfo.dbrPiVa.iovBase));
    binaryStream << static_cast<uint8_t>(qpInfo_.serviceLevel);
    binaryStream << dbVendorSpecified;

    HCCL_DEBUG(
        "[RoceHostLocConnection::%s] mtuShift[%u], dbCos[%u], sgidIndex[%u], dbVendorSpecified[0x%llx]", __func__,
        mtuShift, dbCos, sgidIndex, dbVendorSpecified);

    std::vector<char> result;
    binaryStream.Dump(result);
    return result;
}

std::vector<char> RoceHostLocConnection::GetCqUniqueId() const
{
    HCCL_DEBUG("[RoceHostLocConnection::%s] start packing cq uniqueId", __func__);
    Hccl::BinaryStream binaryStream;
    // 打包1825网卡NDA直驱资源
    binaryStream << DEFAULT_CQN;
    binaryStream << ndaCqInfo_.cqInfo.qBuf.base;
    binaryStream << ndaCqInfo_.cqInfo.qBuf.entrySize;
    binaryStream << ndaCqInfo_.cqInfo.qBuf.entryCnt;
    binaryStream << (ReinterpretAs<uint64_t>(CqPiMem_.ptr()));
    binaryStream << (ReinterpretAs<uint64_t>(CqCiMem_.ptr()));
    binaryStream << (ReinterpretAs<uint64_t>(ndaCqInfo_.cqInfo.dbrCiVa.iovBase));
    binaryStream << static_cast<uint64_t>(0); // CQ DbVendorSpecified placeholder

    std::vector<char> result;
    binaryStream.Dump(result);
    return result;
}

std::vector<char> RoceHostLocConnection::GetUniqueId() const
{
    HCCL_DEBUG("[RoceHostLocConnection::%s] start packing conn uniqueId", __func__);
    Hccl::BinaryStream binaryStream;
    binaryStream << dmaMode_;
    binaryStream << GetSqUniqueId();
    binaryStream << GetCqUniqueId();

    std::vector<char> result;
    binaryStream.Dump(result);
    return result;
}

} // namespace hcomm
