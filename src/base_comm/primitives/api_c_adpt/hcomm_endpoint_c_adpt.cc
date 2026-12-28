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
#include <netinet/in.h>
#include <vector>

#include "hcomm_c_adpt.h"
#include "hcomm_c_adpt_common.h"
#include "log.h"
#include "endpoint.h"
#include "endpoint_config.h"
#include "endpoint_monitor.h"
#include "param_check_pub.h"
#include "exception_handler.h"
#include "opbase_adpt.h"
#include "hcomm_res_defs.h"
#include "channel_config.h"
#include "shared_jetty_mgr.h"
#include "hcomm_channel.h"
#include "endpoint_pair/channel/channel_process_pub.h"
#include "endpoint.h"
#include "nic_plugin_holder.h"
#include "nic_plugin_manager.h"
#include "hcomm_adapter_hccp.h"
#include "eid_info_mgr.h"
#include "base_comm_node_accessors.h"
#include "hccp_hdc_manager.h"
#include "common/orion_adpt_utils_pub.h"
#include "rdma_handle_manager.h"
#include "adapter_rts_common.h"
#include "common/dev_type_utils_pub.h"

using namespace hcomm;

namespace {
HcclResult GetDeviceEidInfos(int32_t userDevId, uint32_t devicePhyId, std::vector<DevEidInfo>& eidInfos)
{
    Hccl::HccpHdcManager::GetInstance().Init(static_cast<uint32_t>(userDevId));
    CHK_RET(GetEidInfoMgr(devicePhyId).GetEidInfos(eidInfos));
    CHK_PRT_RET(
        eidInfos.empty(),
        HCCL_ERROR("[%s] no endpoint EID found, userDevId[%d], devicePhyId[%u].", __func__, userDevId, devicePhyId),
        HCCL_E_NOT_FOUND);
    return HCCL_SUCCESS;
}

HcclResult GetEidAddress(const DevEidInfo& eidInfo, Hccl::IpAddress& eidAddress)
{
    CHK_RET(CommAddrToIpAddress(eidInfo.commAddr, eidAddress));
    CHK_PRT_RET(
        eidAddress.IsInvalid(), HCCL_ERROR("[%s] EID address is invalid, eidIndex[%u].", __func__, eidInfo.eidIndex),
        HCCL_E_PARA);
    return HCCL_SUCCESS;
}

HcclResult FillEidCommAddr(const Hccl::IpAddress& eidAddress, CommAddr& commAddr)
{
    commAddr.type = COMM_ADDR_TYPE_EID;
    const Hccl::Eid& eid = eidAddress.GetEid();
    CHK_SAFETY_FUNC_RET(memcpy_s(commAddr.eid, sizeof(commAddr.eid), eid.raw, sizeof(eid.raw)));
    return HCCL_SUCCESS;
}

HcclResult FillEndpointDesc(uint32_t devicePhyId, const DevEidInfo& eidInfo, EndpointDesc& endpointDesc)
{
    Hccl::IpAddress eidAddress{};
    CHK_RET(GetEidAddress(eidInfo, eidAddress));

    endpointDesc.loc.locType = ENDPOINT_LOC_TYPE_DEVICE;
    endpointDesc.loc.device.devPhyId = devicePhyId;

    CommAddr eidCommAddr{};
    CHK_RET(FillEidCommAddr(eidAddress, eidCommAddr));

    auto& rdmaHandleMgr = Hccl::RdmaHandleManager::GetInstance();
    Hccl::RdmaHandle rdmaHandle
        = rdmaHandleMgr.GetByAddr(devicePhyId, Hccl::LinkProtoType::UB, eidAddress, Hccl::PortDeploymentType::DEV_NET);
    CHK_PTR_NULL(rdmaHandle);

    if (HccpCheckUboeSupported(eidInfo.devFeature)) {
        endpointDesc.protocol = COMM_PROTOCOL_UBOE;
        return HccpGetIpByEid(rdmaHandle, eidCommAddr, endpointDesc.commAddr);
    }

    endpointDesc.commAddr = eidCommAddr;
    bool ctpEnable = false;
    CHK_RET(HccpGetCtpEnable(rdmaHandle, ctpEnable));
    endpointDesc.protocol = ctpEnable ? COMM_PROTOCOL_UBC_CTP : COMM_PROTOCOL_UBG;
    return HCCL_SUCCESS;
}

bool IsA2A3Device(DevType deviceType)
{
    return deviceType == DevType::DEV_TYPE_910B || deviceType == DevType::DEV_TYPE_910_93;
}

HcclResult FillRoceEndpointDesc(uint32_t devicePhyId, const DeviceNicIfAddr& nicAddr, EndpointDesc& endpointDesc)
{
    endpointDesc.loc.locType = ENDPOINT_LOC_TYPE_DEVICE;
    endpointDesc.loc.device.devPhyId = devicePhyId;
    endpointDesc.protocol = COMM_PROTOCOL_ROCE;
    if (nicAddr.family == AF_INET) {
        endpointDesc.commAddr.type = COMM_ADDR_TYPE_IP_V4;
        endpointDesc.commAddr.addr = nicAddr.ip.addr;
        return HCCL_SUCCESS;
    }
    if (nicAddr.family == AF_INET6) {
        endpointDesc.commAddr.type = COMM_ADDR_TYPE_IP_V6;
        endpointDesc.commAddr.addr6 = nicAddr.ip.addr6;
        return HCCL_SUCCESS;
    }
    HCCL_ERROR("[%s] unsupported address family[%d].", __func__, nicAddr.family);
    return HCCL_E_NOT_SUPPORT;
}

HcclResult GetDeviceNicAddrs(int32_t userDevId, uint32_t devicePhyId, std::vector<DeviceNicIfAddr>& nicAddrs)
{
    // 缓存命中直接返回，完全绕开会话建立与网络查询；设备 reset/refresh 时已按 devicePhyId 失效
    if (GetNicAddrCache(devicePhyId, nicAddrs)) {
        return HCCL_SUCCESS;
    }
    uint64_t cacheGeneration = GetNicAddrCacheGeneration(devicePhyId);
    Hccl::HccpHdcManager::GetInstance().Init(static_cast<uint32_t>(userDevId));
    HcclResult ret = GetDeviceNicIfAddrs(devicePhyId, nicAddrs);
    CHK_RET(ret);
    // CommAddr 不携带 scopeId，链路本地 IPv6 无法唯一标识，不能用于建链
    nicAddrs.erase(
        std::remove_if(
            nicAddrs.begin(), nicAddrs.end(),
            [](const DeviceNicIfAddr& nicAddr) {
                return nicAddr.family == AF_INET6 && IN6_IS_ADDR_LINKLOCAL(&nicAddr.ip.addr6);
            }),
        nicAddrs.end());
    CHK_PRT_RET(
        nicAddrs.empty(),
        HCCL_WARNING("[%s] no usable nic ip after filtering link-local IPv6, devicePhyId[%u].", __func__, devicePhyId),
        HCCL_E_NOT_FOUND);
    // 仅缓存过滤后成功且非空的结果
    SetNicAddrCache(devicePhyId, nicAddrs, cacheGeneration);
    return HCCL_SUCCESS;
}

HcclResult CheckEndpointDesc(const EndpointDesc* endpoint, const EndpointHandle* endpointHandle)
{
    CHK_PTR_NULL(endpoint);
    CHK_PTR_NULL(endpointHandle);
    if (endpoint->loc.locType != ENDPOINT_LOC_TYPE_DEVICE && endpoint->loc.locType != ENDPOINT_LOC_TYPE_HOST) {
        HCCL_ERROR(
            "[%s] Only support END_POINT_LOCATION_DEVICE AND END_POINT_LOCATION_HOST, but "
            "endpoint->loc.locType is %d",
            __func__, endpoint->loc.locType);
        return HCCL_E_PARA;
    }
    return HCCL_SUCCESS;
}

HcclResult RegisterDeviceEndpointMonitorIfNeeded(const EndpointDesc* endpoint, EndpointHandle handle)
{
    if ((endpoint->loc.locType != ENDPOINT_LOC_TYPE_DEVICE)
        || ((endpoint->protocol != COMM_PROTOCOL_UB_CTP) && (endpoint->protocol != COMM_PROTOCOL_UBC_TP))) {
        return HCCL_SUCCESS;
    }

    s32 devLogicIdSigned = HcclGetThreadDeviceId();
    CHK_PRT_RET(
        devLogicIdSigned < 0, HCCL_ERROR("[%s] HcclGetThreadDeviceId failed, ret[%d]", __func__, devLogicIdSigned),
        HCCL_E_INTERNAL);
    auto* ep = GetEndpointHandleMgr().Get(handle);
    CHK_PRT_RET(ep == nullptr, HCCL_ERROR("[%s] endpoint not found, handle[%p]", __func__, handle), HCCL_E_NOT_FOUND);
    ep->AttachMonitor(devLogicIdSigned);
    CHK_RET(ep->RegisterToEndpointMonitor(devLogicIdSigned, handle));
    return HCCL_SUCCESS;
}

HcommResult CreatePluginEndpointHolder(
    const EndpointDesc* endpoint, const NicPluginEntry* pluginEntry, EndpointHandle* endpointHandle)
{
    CHK_PTR_NULL(endpoint);
    CHK_PTR_NULL(pluginEntry);
    CHK_PTR_NULL(endpointHandle);
    void* pluginCtx = nullptr;
    HcommNicEndpointOps* pluginOps = nullptr;
    HcommResult ret = HCCL_SUCCESS;
    ret = static_cast<HcommResult>(pluginEntry->createEndpoint(endpoint, &pluginCtx, &pluginOps));
    CHK_PRT_RET(
        ret != HCCL_SUCCESS,
        HCCL_ERROR(
            "[NicPlugin][%s] plugin createEndpoint failed, ret[%d], protocol[%d].", __func__, ret, endpoint->protocol),
        ret);

    CHK_PRT_RET(
        !ValidateEndpointOps(pluginOps),
        HCCL_ERROR(
            "[NicPlugin][%s] plugin endpoint ops validation failed, protocol[%d].", __func__, endpoint->protocol),
        HCCL_E_PARA);

    // 确保HcommNicEndpointOps各接口非空实现，后续调用处无需校验
    HcommNicEndpointOps* pluginHolderOps = nullptr;
    ret = FillDefaultEndpointOps(pluginOps, &pluginHolderOps);
    CHK_PRT_RET(
        ret != HCCL_SUCCESS,
        HCCL_ERROR(
            "[NicPlugin][%s] FillDefaultEndpointOps failed, ret[%d], protocol[%d].", __func__, ret, endpoint->protocol),
        ret);

    ret = static_cast<HcommResult>(pluginHolderOps->init(pluginCtx));
    if (ret != HCCL_SUCCESS) {
        int32_t destroyRet = pluginHolderOps->destroy(pluginCtx);
        if (destroyRet != HCCL_SUCCESS) {
            HCCL_WARNING(
                "[%s] plugin endpoint destroy unsuccessfully after init fault, ret[%d].", __func__, destroyRet);
        }
        delete pluginHolderOps;
        HCCL_ERROR("[NicPlugin][%s] plugin endpoint init failed, ret[%d].", __func__, ret);
        return ret;
    }

    auto holder = std::make_unique<PluginEndpointHolder>(*endpoint, pluginEntry);
    holder->SetNicEndpointCtx(pluginHolderOps, pluginCtx);
    const EndpointHandle handle = static_cast<EndpointHandle>(holder.get());
    auto& epMgr = GetEndpointHandleMgr();
    EXCEPTION_CATCH(epMgr.Add(handle, std::move(holder)), return HCCL_E_INTERNAL);
    *endpointHandle = handle;
    HCCL_INFO(
        "[NicPlugin][%s] plugin endpoint created, protocol[%d], handle[%p].", __func__, endpoint->protocol, handle);
    return HCCL_SUCCESS;
}

HcclResult
CreateBuiltinEndpoint(const EndpointDesc* endpoint, const HcommEndpointConfigData* cfg, EndpointHandle* endpointHandle)
{
    CHK_RET(RefreshEndpointContext(*endpoint));
    std::unique_ptr<Endpoint> endpointPtr = nullptr;
    HcclResult ret = Endpoint::CreateEndpoint(*endpoint, cfg, endpointPtr);
    if (ret != HCCL_SUCCESS) {
        HCCL_ERROR("call Endpoint::CreateEndpoint failed");
        return ret;
    }
    CHK_PTR_NULL(endpointPtr);
    ret = endpointPtr->Init(cfg);
    if (ret != HCCL_SUCCESS) {
        HCCL_ERROR("call endpointPtr->Init failed");
        return ret;
    }

    // 内置 endpoint 不再调 SetNicEndpointCtx（内存操作经 GetLocalRegMemMgr()/GetRemoteRegMemMgr() 路径）

    void* rdmaHandle = endpointPtr->GetRdmaHandle();
    const EndpointHandle handle = static_cast<EndpointHandle>(endpointPtr.get());
    Endpoint* rawEndpoint = endpointPtr.get();
    CHK_PTR_NULL(handle);
    auto& epMgr = GetEndpointHandleMgr();
    EXCEPTION_CATCH(epMgr.Add(handle, std::move(endpointPtr)), return HCCL_E_INTERNAL);
    *endpointHandle = handle;
    CHK_RET(RegisterDeviceEndpointMonitorIfNeeded(endpoint, handle));

    // 需置于最后一个步骤进行device内存表的初始化：此前所有失败路径才不会泄露device的内存表
    HcclResult tableRet = rawEndpoint->InitDevEpMemTable();
    if (tableRet != HCCL_SUCCESS) {
        HCCL_ERROR("[%s] init dev ep mem table failed, ret[%d], rollback publish", __func__, tableRet);
        (void)epMgr.Remove(handle);
        return tableRet;
    }

    // UB 协议 endpoint 完整创建成功后，通知 HCCP 开始 DFX 快照采集（避免后续步骤失败时 start 去重占位无回滚）；
    // 仅 DEVICE loc 生效（HOST loc 的 UB endpoint 无 device 语义，loc.device.devPhyId 无效）；
    // 用本端 EID 查所属 die，使通知的 dieId 与 rdmaHandle 对应。
    // （UB_MEM 无 RDMA 上下文，rdmaHandle 恒为 nullptr，不参与快照通知）
    if (endpoint->loc.locType == ENDPOINT_LOC_TYPE_DEVICE
        && (endpoint->protocol == COMM_PROTOCOL_UB_CTP || endpoint->protocol == COMM_PROTOCOL_UBC_TP
            || endpoint->protocol == COMM_PROTOCOL_UB_RTP || endpoint->protocol == COMM_PROTOCOL_UBOE)) {
        // 查询失败（EID 列表未覆盖本 endpoint）时跳过快照通知，不影响 endpoint 创建
        DevEidInfo eidInfo;
        const auto initializedDesc = rawEndpoint->GetEndpointDesc();
        if (GetEidInfoMgr(initializedDesc.loc.device.devPhyId).GetEidInfoByEndpoint(initializedDesc, eidInfo)
            == HCCL_SUCCESS) {
            (void)HccpNotifyDfxSnapshot(rdmaHandle, initializedDesc.loc.device.devPhyId, eidInfo.dieId, true);
        }
    }

    HCCL_INFO(
        "[%s] endpointDesc.protocol [%d] and endpointDesc.loc.locType [%d] create endpointHandle [%p] done.", __func__,
        endpoint->protocol, endpoint->loc.locType, handle);
    return HCCL_SUCCESS;
}

} // namespace

HcommResult HcommEndpointGetDescNum(int32_t userDevId, uint32_t* descNum)
{
    EXCEPTION_HANDLE_BEGIN
    CHK_PTR_NULL(descNum);
    *descNum = 0;
    BaseCommMgr::RegisterDeviceResetCallback();
    BaseCommMgr::RegisterDeviceRefreshCallback();

    CHK_PRT_RET(userDevId < 0, HCCL_ERROR("[%s] userDevId[%d] is invalid.", __func__, userDevId), HCCL_E_PARA);
    DevType deviceType = DevType::DEV_TYPE_COUNT;
    CHK_RET(hrtGetDeviceType(deviceType));
    const bool isA2A3 = IsA2A3Device(deviceType);
    CHK_PRT_RET(
        !isA2A3 && !hcomm::EqualToOrGreaterThan950().value_or(false),
        HCCL_ERROR(
            "[%s] endpoint query only supports DEV_TYPE_910B/910_93/950 and later, current deviceType[%d].", __func__,
            static_cast<int32_t>(deviceType)),
        HCCL_E_NOT_SUPPORT);
    uint32_t devicePhyId = 0;
    CHK_RET(hrtGetDevicePhyIdByIndex(static_cast<uint32_t>(userDevId), devicePhyId));
    if (isA2A3) {
        std::vector<DeviceNicIfAddr> nicAddrs;
        CHK_RET(GetDeviceNicAddrs(userDevId, devicePhyId, nicAddrs));
        *descNum = static_cast<uint32_t>(nicAddrs.size());
    } else {
        std::vector<DevEidInfo> eidInfos;
        CHK_RET(GetDeviceEidInfos(userDevId, devicePhyId, eidInfos));
        *descNum = static_cast<uint32_t>(eidInfos.size());
    }

    HCCL_INFO("[%s] success, userDevId[%d], devicePhyId[%u], descNum[%u].", __func__, userDevId, devicePhyId, *descNum);
    EXCEPTION_HANDLE_END
    return HCCL_SUCCESS;
}

HcommResult HcommEndpointGetDescs(int32_t userDevId, uint32_t* descNum, EndpointDesc* endpointDescs)
{
    EXCEPTION_HANDLE_BEGIN
    CHK_PTR_NULL(descNum);
    CHK_PTR_NULL(endpointDescs);
    BaseCommMgr::RegisterDeviceResetCallback();
    BaseCommMgr::RegisterDeviceRefreshCallback();

    uint32_t devicePhyId = 0;
    CHK_PRT_RET(userDevId < 0, HCCL_ERROR("[%s] userDevId[%d] is invalid.", __func__, userDevId), HCCL_E_PARA);
    const uint32_t capacity = *descNum;
    DevType deviceType = DevType::DEV_TYPE_COUNT;
    CHK_RET(hrtGetDeviceType(deviceType));
    const bool isA2A3 = IsA2A3Device(deviceType);
    CHK_PRT_RET(
        !isA2A3 && !hcomm::EqualToOrGreaterThan950().value_or(false),
        HCCL_ERROR(
            "[%s] endpoint query only supports DEV_TYPE_910B/910_93/950 and later, current deviceType[%d].", __func__,
            static_cast<int32_t>(deviceType)),
        HCCL_E_NOT_SUPPORT);
    CHK_RET(hrtGetDevicePhyIdByIndex(static_cast<uint32_t>(userDevId), devicePhyId));

    uint32_t actualNum = 0;
    HcommResult initRet = HCOMM_SUCCESS;
    if (isA2A3) {
        std::vector<DeviceNicIfAddr> nicAddrs;
        CHK_RET(GetDeviceNicAddrs(userDevId, devicePhyId, nicAddrs));
        CHK_PRT_RET(
            nicAddrs.size() > capacity,
            HCCL_ERROR(
                "[%s] endpointDescs capacity[%u] is smaller than required count[%zu].", __func__, capacity,
                nicAddrs.size()),
            HCCL_E_PARA);
        actualNum = static_cast<uint32_t>(nicAddrs.size());
        initRet = EndpointDescInit(endpointDescs, actualNum);
        CHK_PRT_RET(
            initRet != HCOMM_SUCCESS, HCCL_ERROR("[%s] EndpointDescInit failed, ret[%d].", __func__, initRet), initRet);
        for (uint32_t i = 0; i < actualNum; ++i) {
            CHK_RET(FillRoceEndpointDesc(devicePhyId, nicAddrs[i], endpointDescs[i]));
        }
    } else {
        std::vector<DevEidInfo> eidInfos;
        CHK_RET(GetDeviceEidInfos(userDevId, devicePhyId, eidInfos));
        CHK_PRT_RET(
            eidInfos.size() > capacity,
            HCCL_ERROR(
                "[%s] endpointDescs capacity[%u] is smaller than required count[%zu].", __func__, capacity,
                eidInfos.size()),
            HCCL_E_PARA);
        actualNum = static_cast<uint32_t>(eidInfos.size());
        initRet = EndpointDescInit(endpointDescs, actualNum);
        CHK_PRT_RET(
            initRet != HCOMM_SUCCESS, HCCL_ERROR("[%s] EndpointDescInit failed, ret[%d].", __func__, initRet), initRet);
        for (uint32_t i = 0; i < actualNum; ++i) {
            CHK_RET(FillEndpointDesc(devicePhyId, eidInfos[i], endpointDescs[i]));
        }
    }

    *descNum = actualNum;
    HCCL_INFO("[%s] success, userDevId[%d], devicePhyId[%u], descNum[%u].", __func__, userDevId, devicePhyId, *descNum);
    EXCEPTION_HANDLE_END
    return HCCL_SUCCESS;
}

HcommResult HcommEndpointGet(EndpointHandle endpointHandle, void** endpoint) // 根据endpointHandle返回Endpoint对象指针
{
    CHK_PTR_NULL(endpoint);

    auto it = GetEndpointHandleMgr().Get(endpointHandle);
    CHK_PRT_RET(
        it == nullptr, HCCL_ERROR("[%s] endpoint not found, endpointHandle[%p]", __func__, endpointHandle),
        HCCL_E_NOT_FOUND);

    *endpoint = static_cast<void*>(it);
    HCCL_INFO(
        "[%s] START. endpointHandle[%p] endpoint[%p].", __func__, static_cast<void*>(endpointHandle),
        static_cast<void*>(endpoint));
    return HCCL_SUCCESS;
}

bool IsEndpointCtrlPlaneSeparated(EndpointHandle endpointHandle)
{
    void* endpointRaw = nullptr;
    if (static_cast<HcclResult>(HcommEndpointGet(endpointHandle, &endpointRaw)) != HCCL_SUCCESS
        || endpointRaw == nullptr) {
        return false;
    }
    auto* endpoint = static_cast<Endpoint*>(endpointRaw);
    const ServerSocketContext* serverSocketContext = endpoint->GetServerSocketContext();
    if (serverSocketContext == nullptr) {
        return false;
    }
    CommAddr ctrlPlaneAddr{};
    if (serverSocketContext->GetCommAddr(ctrlPlaneAddr) != HCCL_SUCCESS) {
        return false;
    }
    if (ctrlPlaneAddr.type != COMM_ADDR_TYPE_IP_V4 && ctrlPlaneAddr.type != COMM_ADDR_TYPE_IP_V6) {
        return false;
    }
    return !(ctrlPlaneAddr == endpoint->GetEndpointDesc().commAddr);
}

HcommResult HcommEndpointCreate(const EndpointDesc* endpoint, EndpointHandle* endpointHandle)
{
    EXCEPTION_HANDLE_BEGIN
    CHK_RET(CheckEndpointDesc(endpoint, endpointHandle));
    if (endpoint->loc.locType == ENDPOINT_LOC_TYPE_HOST) {
        const NicPluginEntry* pluginEntry = FindHostNicPlugin(endpoint->protocol);
        if (pluginEntry != nullptr) {
            return CreatePluginEndpointHolder(endpoint, pluginEntry, endpointHandle);
        }
    }
    (void)HcommResMgrInit();
    CHK_RET(CreateBuiltinEndpoint(endpoint, nullptr, endpointHandle));
    BaseCommMgr::RegisterDeviceResetCallback();
    BaseCommMgr::RegisterDeviceRefreshCallback();
    EXCEPTION_HANDLE_END
    return HCCL_SUCCESS;
}

HcommResult
HcommEndpointCreateWithConfig(const EndpointDesc* endpoint, HcommEndpointConfig config, EndpointHandle* endpointHandle)
{
    if (config == nullptr) {
        HCCL_INFO("[%s] config is nullptr, back to HcommEndpointCreate", __func__);
        return HcommEndpointCreate(endpoint, endpointHandle);
    }

    EXCEPTION_HANDLE_BEGIN
    CHK_RET(CheckEndpointDesc(endpoint, endpointHandle));
    auto* cfg = static_cast<hcomm::HcommEndpointConfigData*>(config);
    CHK_PTR_NULL(cfg);
    if (cfg->ctrlPlaneAddr.type == COMM_ADDR_TYPE_RESERVED) {
        HCCL_ERROR("[%s] ctrl plane addr is not configured in config[%p].", __func__, config);
        return HCCL_E_PARA;
    }

    (void)HcommResMgrInit();
    CHK_RET(CreateBuiltinEndpoint(endpoint, cfg, endpointHandle));

    BaseCommMgr::RegisterDeviceResetCallback();
    BaseCommMgr::RegisterDeviceRefreshCallback();
    HCCL_RUN_INFO("[%s] success. endpointHandle[%p].", __func__, *endpointHandle);
    EXCEPTION_HANDLE_END
    return HCCL_SUCCESS;
}

HcommResult HcommEndpointDestroy(EndpointHandle endpointHandle)
{
    // 退出期单例已析构时，endpointMgr 等树成员已失效，跳过后续流程避免访问悬垂对象
    if (hcomm::IsResourceTreeTeardownFinished()) {
        HCCL_INFO("[%s] resource tree teardown finished, skip destroy, endpointHandle[%p].", __func__, endpointHandle);
        return HCCL_SUCCESS;
    }
    HCCL_INFO("[%s] START. endpointHandle[0x%llx].", __func__, endpointHandle);
    auto& epMgr = GetEndpointHandleMgr();
    auto* endpoint = epMgr.Get(endpointHandle);
    auto* pluginHolder = dynamic_cast<PluginEndpointHolder*>(endpoint);
    if (endpoint != nullptr && pluginHolder != nullptr && pluginHolder->GetNicOps() != nullptr) {
        HCCL_INFO("[NicPlugin][%s] destroy plugin endpoint.", __func__);
        // 先摘除 SharedJettyMgr 中该 plugin endpoint 的 channel 注册记录, 避免 plugin 句柄复用误判
        hcomm::GetSharedJettyMgr().UnregisterEndpoint(endpointHandle);
        endpoint->ReleaseEndpointMonitor(endpointHandle);
        auto ret = epMgr.Remove(endpointHandle);
        CHK_PRT_RET(
            ret == false, HCCL_ERROR("[%s] endpoint not found, endpointHandle[0x%llx]", __func__, endpointHandle),
            HCCL_E_NOT_FOUND);
        return HCCL_SUCCESS;
    }
    (void)HcommResMgrInit();
    // 需校验共享 jetty channel 是否已全部销毁，否则残留 channel 持有的 jetty 引用会在 endpoint 销毁后成为悬空引用。
    HcclResult jettyRet = hcomm::GetSharedJettyMgr().CheckEndpointDestroy(endpointHandle);
    CHK_PRT_RET(
        jettyRet != HCCL_SUCCESS,
        HCCL_ERROR(
            "[%s] cannot destroy endpointHandle[0x%llx], shared jetty channels still exist.", __func__, endpointHandle),
        jettyRet);
    if (endpoint != nullptr) {
        CHK_RET(RefreshEndpointContext(endpoint->GetEndpointDesc()));
        // 防止device内存表指针被残留channel引用，在endpoint销毁时须先将channel销毁完再删除device内存表防UAF
        if (endpoint->GetDevEpMemTablePtr() != 0) {
            std::vector<ChannelHandle> leftoverChannels = ChannelProcess::GetAliveChannels(endpointHandle);
            if (!leftoverChannels.empty()) {
                HCCL_WARNING(
                    "[%s] endpointHandle[0x%llx] has [%zu] leftover channel(s), force destroying.", __func__,
                    endpointHandle, leftoverChannels.size());
                HcclResult channelRet = static_cast<HcclResult>(
                    HcommChannelDestroy(leftoverChannels.data(), static_cast<uint32_t>(leftoverChannels.size())));
                if (channelRet != HCCL_SUCCESS) {
                    HCCL_WARNING("[%s] force destroy leftover channels failed, ret[%d].", __func__, channelRet);
                }
            }
        }
        endpoint->ReleaseEndpointMonitor(endpointHandle);
        HcclResult tableRet = endpoint->ReleaseDevEpMemTable();
        if (tableRet != HCCL_SUCCESS) {
            HCCL_WARNING("[%s] release dev ep mem table failed, ret[%d]", __func__, tableRet);
        }
    }
    // 在 Remove 释放 Endpoint 对象前摘除 SharedJettyMgr 反查记录，
    // 避免 Endpoint* 复用误判；此处单例确定存活（运行期），不依赖 ~Endpoint 调用以规避静态析构顺序风险。
    hcomm::GetSharedJettyMgr().UnregisterEndpoint(endpointHandle);
    auto ret = epMgr.Remove(endpointHandle);
    CHK_PRT_RET(
        ret == false, HCCL_ERROR("[%s] endpoint not found, endpointHandle[0x%llx]", __func__, endpointHandle),
        HCCL_E_NOT_FOUND);
    return HCCL_SUCCESS;
}

HcommResult
HcommEndpointStartListen(EndpointHandle endpointHandle, uint32_t port, const HcommEndpointListenConfig* config)
{
    (void)config;
    auto endpoint = GetEndpointHandleMgr().Get(endpointHandle);
    CHK_PRT_RET(
        endpoint == nullptr, HCCL_ERROR("[%s] endpoint not found, endpointHandle[%p]", __func__, endpointHandle),
        HCCL_E_NOT_FOUND);
    ServerSocketContext* serverSocketContext = endpoint->GetServerSocketContext();
    if (serverSocketContext == nullptr) {
        // 非 Socket 类（UbMem）历史上为 no-op SUCCESS，保持现有语义
        HCCL_INFO(
            "[%s] endpoint does not hold server socket context, skip listen, protocol[%d]", __func__,
            endpoint->GetEndpointDesc().protocol);
        return HCCL_SUCCESS;
    }
    return static_cast<HcommResult>(serverSocketContext->ServerSocketListen(port));
}

HcommResult HcommEndpointStopListen(EndpointHandle endpointHandle, uint32_t port)
{
    auto endpoint = GetEndpointHandleMgr().Get(endpointHandle);
    CHK_PRT_RET(
        endpoint == nullptr, HCCL_ERROR("[%s] endpoint not found, endpointHandle[%p]", __func__, endpointHandle),
        HCCL_E_NOT_FOUND);
    ServerSocketContext* serverSocketContext = endpoint->GetServerSocketContext();
    if (serverSocketContext == nullptr) {
        HCCL_ERROR(
            "[%s] endpoint does not support server socket stop listen, protocol[%d]", __func__,
            endpoint->GetEndpointDesc().protocol);
        return HCCL_E_NOT_SUPPORT;
    }
    return static_cast<HcommResult>(serverSocketContext->ServerSocketStopListen(port));
}

HcommResult HcommEndpointGetListenPort(EndpointHandle endpointHandle, uint32_t* port)
{
    (void)HcommResMgrInit();
    auto endpoint = GetEndpointHandleMgr().Get(endpointHandle);
    CHK_PRT_RET(
        endpoint == nullptr, HCCL_ERROR("[%s] endpoint not found, endpointHandle[%p]", __func__, endpointHandle),
        HCCL_E_NOT_FOUND);
    CHK_RET(RefreshEndpointContext(endpoint->GetEndpointDesc()));
    ServerSocketContext* serverSocketContext = endpoint->GetServerSocketContext();
    if (serverSocketContext == nullptr) {
        HCCL_ERROR(
            "[%s] endpoint does not support get listen port, protocol[%d]", __func__,
            endpoint->GetEndpointDesc().protocol);
        return HCCL_E_NOT_SUPPORT;
    }
    return static_cast<HcommResult>(serverSocketContext->ServerSocketGetListenPort(port));
}

HcommResult
HcommEndpointCheckFeature(HcommEndpointFeatureType featureType, const EndpointDesc* endpointDesc, bool* value)
{
    CHK_PTR_NULL(endpointDesc);
    CHK_PTR_NULL(value);
    (void)HcommResMgrInit();

    return static_cast<HcommResult>(Endpoint::CheckFeature(*endpointDesc, featureType, *value));
}
