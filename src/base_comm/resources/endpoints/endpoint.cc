/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "endpoint.h"
#include <functional>
#include <string>
#include "common/dev_type_utils_pub.h"
#include "common/protocol_utils_pub.h"
#include "aicpu_ts_roce_endpoint.h"
#include "cpu_roce_endpoint.h"
#include "urma_endpoint.h"
#include "ub_mem_endpoint.h"
#include "uboe_endpoint.h"
#include "ub_rtp_endpoint.h"
#include "cpu_urma_endpoint.h"
#include "aicputs_hccs_endpoint.h"
#include "hccp_common.h"
#include "hccp.h"
#include "hccp_peer_manager.h"
#include "adapter_rts_common.h"
#include "rdma_handle_manager.h"
#include "proc_reged_mem_mgr_cache.h"
#include "base_comm_node_accessors.h"
#include "dfx/endpoint_monitor.h"
#include "log.h"
#include "common/orion_adpt_utils_pub.h"
#include "common/comm_address_utils_pub.h"
#include "common/comm_address.h"

namespace hcomm {
static bool IsSupported(const EndpointDesc& endpointDesc)
{
    bool protocolSupported = false;
    bool locTypeSupported = false;
    switch (endpointDesc.protocol) {
        case COMM_PROTOCOL_ROCE:
        case COMM_PROTOCOL_UBC_TP:
        case COMM_PROTOCOL_UB_CTP:
        case COMM_PROTOCOL_UB_MEM:
        case COMM_PROTOCOL_PCIE:
        case COMM_PROTOCOL_UBOE:
        case COMM_PROTOCOL_UB_RTP:
        case COMM_PROTOCOL_HCCS:
            protocolSupported = true;
            break;
        default:
            return false;
    }
    switch (endpointDesc.loc.locType) {
        case ENDPOINT_LOC_TYPE_DEVICE:
        case ENDPOINT_LOC_TYPE_HOST:
            locTypeSupported = true;
            break;
        default:
            return false;
    }

    return protocolSupported && locTypeSupported;
}

static HcclResult IsSupportGid(const EndpointDesc& endpointDesc)
{
    if (endpointDesc.commAddr.type == COMM_ADDR_TYPE_GID
        && (endpointDesc.protocol != COMM_PROTOCOL_ROCE || endpointDesc.loc.locType != ENDPOINT_LOC_TYPE_HOST)) {
        HCCL_ERROR(
            "[%s] GID commAddr is only supported by COMM_PROTOCOL_ROCE & ENDPOINT_LOC_TYPE_HOST, "
            "not support protocol[%s], locType[%s].",
            __func__, GetEnumToString(GetCommProtocolStrMap(), endpointDesc.protocol).c_str(),
            GetEndpointLocTypeStr(endpointDesc.loc.locType));
        return HCCL_E_NOT_SUPPORT;
    }
    return HCCL_SUCCESS;
}

static HcclResult IsSupportSetCtrlAddr(const EndpointDesc& endpointDesc, const HcommEndpointConfigData* cfg)
{
    if (cfg != nullptr && endpointDesc.loc.locType != ENDPOINT_LOC_TYPE_HOST) {
        HCCL_ERROR(
            "[%s] endpoint with config only supports ENDPOINT_LOC_TYPE_HOST, but endpointDesc.loc.locType [%s].",
            __func__, GetEndpointLocTypeStr(endpointDesc.loc.locType));
        return HCCL_E_NOT_SUPPORT;
    }
    return HCCL_SUCCESS;
}

Endpoint::Endpoint(const EndpointDesc& endpointDesc) { endpointDesc_ = endpointDesc; }

Endpoint::~Endpoint()
{
    ReleaseEndpointMonitor(static_cast<EndpointHandle>(this));
    // RegedMemMgr 缓存释放（ReleaseCache）由各派生类析构自行处理（缓存成员移至派生类）；
    // JettyContext 由持有它的派生类 unique_ptr 自动析构：refCount 归 0 销毁 jetty。
    // 控制面资源（设备上下文/注册内存）由各子类析构处理，与数据面 jetty 资源解耦。
    // SharedJettyMgr 反查记录由 HcommEndpointDestroy 在 Remove 前摘除，不在 ~Endpoint 调用。
    // 两者同为 EndpointMgr 成员，声明序保证 SharedJettyMgr 晚于 endpoint 表析构（摘除时本表确定存活）。
}

HcclResult Endpoint::CreateEndpoint(
    const EndpointDesc& endpointDesc, const HcommEndpointConfigData* cfg, std::unique_ptr<Endpoint>& endpointPtr)
{
    if (!IsSupported(endpointDesc)) {
        HCCL_ERROR(
            "[%s]endpointDesc is not supported. endpointDesc.protocol [%d] endpointDesc.loc.locType [%d].", __func__,
            endpointDesc.protocol, endpointDesc.loc.locType);
        return HCCL_E_PARA;
    }
    CHK_RET(IsSupportSetCtrlAddr(endpointDesc, cfg));
    CHK_RET(IsSupportGid(endpointDesc));

    HCCL_INFO(
        "[%s]endpointDesc.protocol [%d] endpointDesc.loc.locType [%d].", __func__, endpointDesc.protocol,
        endpointDesc.loc.locType);

    return CreateEndpointBase(endpointDesc, endpointPtr);
}

HcclResult Endpoint::CreateEndpointBase(const EndpointDesc& endpointDesc, std::unique_ptr<Endpoint>& endpointPtr)
{
    using EndpointCreator = std::function<std::unique_ptr<Endpoint>(const EndpointDesc&)>;
    struct Entry {
        CommProtocol protocol;
        EndpointLocType locType;
        EndpointCreator creator;
    };
    static const Entry table[] = {
        {COMM_PROTOCOL_ROCE, ENDPOINT_LOC_TYPE_HOST,
         [](const EndpointDesc& d) {
             return std::make_unique<CpuRoceEndpoint>(d);
         }},
        {COMM_PROTOCOL_UBC_TP, ENDPOINT_LOC_TYPE_HOST,
         [](const EndpointDesc& d) {
             return std::make_unique<CpuUrmaEndpoint>(d);
         }},
        {COMM_PROTOCOL_UB_CTP, ENDPOINT_LOC_TYPE_HOST,
         [](const EndpointDesc& d) {
             return std::make_unique<CpuUrmaEndpoint>(d);
         }},
        {COMM_PROTOCOL_UBC_TP, ENDPOINT_LOC_TYPE_DEVICE,
         [](const EndpointDesc& d) {
             return std::make_unique<UrmaEndpoint>(d);
         }},
        {COMM_PROTOCOL_UB_CTP, ENDPOINT_LOC_TYPE_DEVICE,
         [](const EndpointDesc& d) {
             return std::make_unique<UrmaEndpoint>(d);
         }},
        {COMM_PROTOCOL_UB_MEM, ENDPOINT_LOC_TYPE_DEVICE,
         [](const EndpointDesc& d) {
             return std::make_unique<UbMemEndpoint>(d);
         }},
        {COMM_PROTOCOL_PCIE, ENDPOINT_LOC_TYPE_DEVICE,
         [](const EndpointDesc& d) {
             return std::make_unique<UbMemEndpoint>(d);
         }},
        {COMM_PROTOCOL_UBOE, ENDPOINT_LOC_TYPE_DEVICE,
         [](const EndpointDesc& d) {
             return std::make_unique<UboeEndpoint>(d);
         }},
        {COMM_PROTOCOL_UB_RTP, ENDPOINT_LOC_TYPE_DEVICE,
         [](const EndpointDesc& d) {
             return std::make_unique<UbRtpEndpoint>(d);
         }},
        {COMM_PROTOCOL_ROCE, ENDPOINT_LOC_TYPE_DEVICE,
         [](const EndpointDesc& d) {
             return std::make_unique<AicpuTsRoceEndpoint>(d);
         }},
        {COMM_PROTOCOL_HCCS, ENDPOINT_LOC_TYPE_DEVICE,
         [](const EndpointDesc& d) {
             return std::make_unique<AicpuTsHccsEndpoint>(d);
         }},
    };

    for (const auto& entry : table) {
        if (entry.protocol == endpointDesc.protocol && entry.locType == endpointDesc.loc.locType) {
            EXCEPTION_CATCH(endpointPtr = entry.creator(endpointDesc), return HCCL_E_PTR);
            return HCCL_SUCCESS;
        }
    }

    HCCL_ERROR(
        "[%s] failed, endpointDesc.protocol [%d] and endpointDesc.loc.locType [%d] do not match.", __func__,
        endpointDesc.protocol, endpointDesc.loc.locType);
    return HCCL_E_PARA;
}

static HcclResult GetRdmaHandleFromEndpointDesc(const EndpointDesc& endpointDesc, const char* caller, void*& rdmaHandle)
{
    s32 devId = 0;
    CHK_RET(hrtGetDevice(&devId));
    u32 devPhyId = 0;
    CHK_RET(hrtGetDevicePhyIdByIndex(devId, devPhyId));
    auto& rdmaHandleMgr = Hccl::RdmaHandleManager::GetInstance();
    EXCEPTION_CATCH(Hccl::HccpPeerManager::GetInstance().Init(devId), return HCCL_E_INTERNAL);

    CommAddress commAddress{};
    CHK_RET(CommAddrToCommAddress(endpointDesc.commAddr, commAddress));

    if (commAddress.GetType() == COMM_ADDR_TYPE_GID) {
        const std::string gidAddr = std::get<std::string>(commAddress.Get());
        HCCL_INFO("[%s] gid string[%s]", caller, commAddress.Describe().c_str());
        Hccl::RdmaHandle gidHandle = nullptr;
        CHK_RET(rdmaHandleMgr.GetByGidInfo(
            devPhyId, Hccl::LinkProtoType::RDMA, gidAddr, Hccl::PortDeploymentType::HOST_NET, gidHandle));
        rdmaHandle = static_cast<void*>(gidHandle);
    } else {
        const Hccl::IpAddress ipAddr = std::get<Hccl::IpAddress>(commAddress.Get());
        rdmaHandle = static_cast<void*>(
            rdmaHandleMgr.GetByAddr(devPhyId, Hccl::LinkProtoType::RDMA, ipAddr, Hccl::PortDeploymentType::HOST_NET));
    }
    CHK_PTR_NULL(rdmaHandle);

    HCCL_INFO("[%s] rdmaHandle[%p]", caller, rdmaHandle);
    return HCCL_SUCCESS;
}

static HcclResult GetEndpointFeatureBitmap(const EndpointDesc& endpointDesc, uint64_t& bitmap)
{
    bitmap = 0;

    auto devTypeSupported = EqualToOrGreaterThan950();
    CHK_PRT_RET(
        !devTypeSupported.has_value(), HCCL_ERROR("[%s] failed to get device type.", __func__), HCCL_E_INTERNAL);
    CHK_PRT_RET(
        !devTypeSupported.value(), HCCL_ERROR("[%s] only supports DEV_TYPE_950 and later devices.", __func__),
        HCCL_E_NOT_SUPPORT);

    if (endpointDesc.protocol != COMM_PROTOCOL_ROCE || endpointDesc.loc.locType != ENDPOINT_LOC_TYPE_HOST) {
        HCCL_WARNING(
            "[%s] feature not supported, protocol[%d], locType[%d]", __func__, endpointDesc.protocol,
            endpointDesc.loc.locType);
        return HCCL_SUCCESS;
    }

    void* rdmaHandle = nullptr;
    CHK_RET(GetRdmaHandleFromEndpointDesc(endpointDesc, __func__, rdmaHandle));

    // rdmaHandle 粒度缓存能力信息，首次查询后直接复用，避免重复查询底层；
    // 底层查询失败时由 GetEndpointFeatureCapability 返回错误码，此处直接透传
    Hccl::EndpointFeatureCapability capability{};
    CHK_RET(Hccl::RdmaHandleManager::GetInstance().GetEndpointFeatureCapability(rdmaHandle, capability));

    if (capability.ndaSupported) {
        bitmap |= 1ULL << HCOMM_ENDPOINT_FEATURE_NDA;
    }
    if (capability.ndrSupported) {
        bitmap |= 1ULL << HCOMM_ENDPOINT_FEATURE_PROXY;
    }
    if (capability.ndaInlineReduceSupported) {
        bitmap |= 1ULL << HCOMM_ENDPOINT_FEATURE_NDA_INLINEREDUCE;
    }
    if (capability.ndrInlineReduceSupported) {
        bitmap |= 1ULL << HCOMM_ENDPOINT_FEATURE_PROXY_INLINEREDUCE;
    }
    HCCL_INFO("[%s] SUCCESS. featureBitmap[0x%llx]", __func__, static_cast<unsigned long long>(bitmap));
    return HCCL_SUCCESS;
}

HcclResult Endpoint::CheckFeature(const EndpointDesc& endpointDesc, HcommEndpointFeatureType featureType, bool& value)
{
    value = false; // 出参默认false

    // HCCL_E_NOT_SUPPORT 仅用于设备不支持本接口；featureType 不受支持时按“查询成功、该特性不支持”返回，
    // 兼容调用方传入后续版本新增的枚举值。HCOMM_ENDPOINT_FEATURE_PROXY 为当前最大合法取值。
    if (featureType <= HCOMM_ENDPOINT_FEATURE_INVALID || featureType > HCOMM_ENDPOINT_FEATURE_PROXY) {
        HCCL_WARNING("[%s] unsupported featureType[%d]", __func__, featureType);
        return HCCL_SUCCESS;
    }

    uint64_t bitmap = 0;
    CHK_RET(GetEndpointFeatureBitmap(endpointDesc, bitmap));
    value = (bitmap & (1ULL << static_cast<uint64_t>(featureType))) != 0;
    return HCCL_SUCCESS;
}

void Endpoint::AttachMonitor(s32 logicId) { monitorKeepAlive_ = EndpointMonitor::GetHolder(logicId); }

HcclResult Endpoint::RegisterToEndpointMonitor(s32 logicId, EndpointHandle handle)
{
    CHK_PRT_RET(
        monitorKeepAlive_ == nullptr, HCCL_ERROR("[Endpoint][%s] monitor not attached", __func__), HCCL_E_INTERNAL);
    return monitorKeepAlive_->RegisterToEndpointMonitor(logicId, handle);
}

void Endpoint::ReleaseEndpointMonitor(EndpointHandle handle)
{
    if (monitorKeepAlive_ == nullptr) {
        return;
    }
    monitorKeepAlive_->RemoveEpHandleFromEndpointMonitor(handle);
    monitorKeepAlive_.reset();
}

HcclResult EndpointGetRdevAttr(EndpointHandle endpointHandle, struct RdevAttr& rdevAttr)
{
    auto* endpoint = GetEndpointHandleMgr().Get(endpointHandle);
    CHK_PRT_RET(
        endpoint == nullptr, HCCL_ERROR("[%s] endpoint not found, endpointHandle[%p].", __func__, endpointHandle),
        HCCL_E_NOT_FOUND);
    void* rdmaHandle = endpoint->GetRdmaHandle();
    CHK_PRT_RET(
        rdmaHandle == nullptr,
        HCCL_ERROR("[%s] endpoint rdmaHandle is null, endpointHandle[%p].", __func__, endpointHandle), HCCL_E_PTR);
    int ret = RaRdevGetAttr(rdmaHandle, &rdevAttr);
    CHK_PRT_RET(
        ret != 0, HCCL_ERROR("[%s] RaRdevGetAttr fail, ret[%d], endpointHandle[%p].", __func__, ret, endpointHandle),
        HCCL_E_INTERNAL);
    HCCL_INFO(
        "[%s] rdev attr: status[%u], maxMsgSize[%u], maxQpWr[%u], maxCqe[%u], extCap[0x%x].", __func__,
        static_cast<uint32_t>(rdevAttr.status), rdevAttr.maxMsgSize, rdevAttr.maxQpWr, rdevAttr.maxCqe,
        rdevAttr.extCap);
    return HCCL_SUCCESS;
}
} // namespace hcomm
