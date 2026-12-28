/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aiv_roce_dev_loc_channel.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <thread>
#include <vector>

#include <securec.h>
#include "log.h"
#include "hccl/hccl_channel.h"
#include "common/cast_utils_pub.h"
#include "endpoint.h"
#include "../../../endpoints/aicpu_ts_roce_endpoint.h"
#include "server_socket_context/aicpu_ts_roce_server_socket_context.h"
#include "aicpu_ts_roce_reged_mem_mgr.h"
#include "adapter_rts_common.h"
#include "channel_param.h"
#include "dispatcher_ctx.h"
#include "adapter_hccp_common.h"
#include "hccl_dispatcher_ctx.h"
#include "hccl_network.h"
#include "mem_device_pub.h"
#include "sal_pub.h"
#include "env_config.h"
#include "orion_adpt_utils.h"
#include "externalinput_pub.h"
#include "transport_pub.h"
#include "acl/acl_rt.h"

namespace hcomm {
namespace {
    constexpr uint32_t kDefaultRocePort = 16666;
    // dispatcher commId 缓冲区大小
    constexpr uint32_t kDispatcherCommIdBufSize = 160U;
    // AIV 直通通道默认 QP 数与单通道允许交换的 memHandles 上限（防止对端声明超大数量）
    constexpr uint32_t ROCE_DEFAULT_QUEUE_NUM = HCCL_QPS_PER_CONNECTION_DEFAULT;
    constexpr uint8_t kHcommTrafficClassConfigNotSet = 0xff;
    constexpr uint8_t kHcommServiceLevelConfigNotSet = 0xff;
    constexpr uint32_t kAivRoceSqCqDepth = 2048U;          // SQ/发送CQ默认深度
    constexpr u32 TRANSPORT_PARA_DEFAULT_TIMEOUT = 120000; // 默认超时时间

    constexpr uint32_t MAX_CHANNEL_MRS = 256;
    struct WireMr {
        uint64_t addr;
        uint64_t size;
        uint32_t key;
        uint32_t reserved;
    };
    struct MrExchange {
        uint32_t count;
        uint32_t reserved;
        WireMr records[MAX_CHANNEL_MRS];
    };
    HcclResult CommAddrToHcclIp(const CommAddr& ca, hccl::HcclIpAddress& out)
    {
        if (ca.type == COMM_ADDR_TYPE_IP_V4) {
            out = hccl::HcclIpAddress(ca.addr);
            return HCCL_SUCCESS;
        }
        if (ca.type == COMM_ADDR_TYPE_IP_V6) {
            out = hccl::HcclIpAddress(ca.addr6);
            return HCCL_SUCCESS;
        }
        HCCL_ERROR("[AivRoceDevLocChannel] unsupported CommAddr type[%s]", CommAddrTypeToStr(ca.type));
        return HCCL_E_NOT_SUPPORT;
    }

    HcclResult GetRoceRegedMemMgr(EndpointHandle endpointHandle, AicpuTsRoceRegedMemMgr*& mgr)
    {
        auto* ep = static_cast<Endpoint*>(endpointHandle);
        CHK_PTR_NULL(ep);
        mgr = dynamic_cast<AicpuTsRoceRegedMemMgr*>(ep->GetLocalRegMemMgr());
        CHK_PTR_NULL(mgr);
        return HCCL_SUCCESS;
    }

    void FillRoceSqContext(const HcclAiRMAWQ& wq, SqContext& sq)
    {
        sq = SqContext{};
        sq.type = SQ_CONTEXT_TYPE_ROCE;
        auto& roceSq = sq.contextInfo.roceSq;
        roceSq.sqVa = wq.bufAddr;
        roceSq.headAddr = wq.headAddr;
        roceSq.tailAddr = wq.tailAddr;
        // 按 transport 上报的 DB 模式选择硬件/软件 DB 地址
        if (wq.dbMode == DBMode::HW_DB) {
            roceSq.dbHwVa = wq.dbAddr;
        } else if (wq.dbMode == DBMode::SW_DB) {
            roceSq.dbSwVa = wq.dbAddr;
        }
        roceSq.qpn = wq.wqn;
        roceSq.wqeSize = wq.wqeSize;
        roceSq.depth = wq.depth;
        roceSq.sl = static_cast<uint8_t>(wq.sl);
        roceSq.sqHead = 0;
        roceSq.sqTail = 0;
    }

    void FillRoceCqContext(const HcclAiRMACQ& scq, CqContext& cq)
    {
        cq = CqContext{};
        cq.type = CQ_CONTEXT_TYPE_ROCE;
        auto& roce = cq.contextInfo.roceCq;
        roce.cqVa = scq.bufAddr;
        roce.headAddr = scq.headAddr;
        roce.tailAddr = scq.tailAddr;
        roce.dbHwVa = scq.dbAddr;
        roce.cqn = scq.cqn;
        roce.cqeSize = scq.cqeSize;
        roce.cqDepth = scq.depth;
    }

    std::vector<RegedBufferEntity> BuildRmaBuffers(const std::vector<RoceMemDetails>& mems, bool isLocal)
    {
        std::vector<RegedBufferEntity> buffers;
        buffers.reserve(mems.size());
        for (const auto& mem : mems) {
            RegedBufferEntity buffer{};
            buffer.type = REGED_BUFFER_RMA;
            buffer.bufferInfo.rma.addr = mem.devAddr;
            buffer.bufferInfo.rma.size = mem.size;
            buffer.bufferInfo.rma.protectionInfo.type = PROTECTION_TYPE_ROCE;
            // 本端 buffer 使用 lkey，对端 buffer 使用 rkey
            if (isLocal) {
                buffer.bufferInfo.rma.protectionInfo.memInfo.roce.lkey = mem.key;
            } else {
                buffer.bufferInfo.rma.protectionInfo.memInfo.roce.rkey = mem.key;
            }
            buffers.push_back(buffer);
        }
        return buffers;
    }
} // namespace

AivRoceDevLocChannel::AivRoceDevLocChannel(
    EndpointHandle endpointHandle, const HcommChannelDesc& channelDesc, CommEngine engine)
    : Channel(endpointHandle, channelDesc, engine, HcommChannelKind::AIV_ROCE, "AivRoceDevLocChannel")
{}

AivRoceDevLocChannel::~AivRoceDevLocChannel()
{
    if (transportInit_.valid()) {
        transportInit_.wait();
    }
    aivEntity_.ReleaseDeviceEntitySlab();
    transport_.reset();
    if (ownsDispatcherCtx_ && dispatcherCtx_ != nullptr) {
        HcclResult ret = DestroyDispatcherCtx(dispatcherCtx_, dispatcherCommId_.c_str());
        if (ret != HCCL_SUCCESS) {
            HCCL_ERROR("[AivRoceDevLocChannel][%s] DestroyDispatcherCtx failed, ret[%d]", SocketRoleTag(), ret);
        }
        dispatcherCtx_ = nullptr;
        ownsDispatcherCtx_ = false;
    }
    dataSocket_.reset();
    HCCL_INFO("[AivRoceDevLocChannel][%s] destroyed", SocketRoleTag());
}

HcclResult AivRoceDevLocChannel::ParseInputParam()
{
    CHK_RET(Channel::ParseInputParam());
    CHK_PTR_NULL(local_.rdmaHandle);
    // AIV 模式不需要 notify
    local_.notifyNum = 0;
    AicpuTsRoceRegedMemMgr* mgr = nullptr;
    CHK_RET(GetRoceRegedMemMgr(endpointHandle_, mgr));
    void* records = nullptr;
    uint32_t count = 0;
    CHK_RET(mgr->GetAllMemHandles(&records, &count));
    auto* registered = static_cast<HcclBuf*>(records);
    const auto selected = channelDesc_.exchangeAllMems ? count : channelDesc_.memHandleNum;
    CHK_PRT_RET(selected > MAX_CHANNEL_MRS, HCCL_ERROR("Too many AIV RoCE MRs: %u", selected), HCCL_E_PARA);
    // selected 非 0 时必然要读 registered（对端/本端 MR 表），records 为空属于非法状态
    CHK_PRT_RET(
        selected != 0U && registered == nullptr, HCCL_ERROR("AIV RoCE MR table is empty, selected[%u]", selected),
        HCCL_E_PTR);
    for (uint32_t i = 0; i < selected; ++i) {
        auto handle = channelDesc_.exchangeAllMems ? registered[i].handle : channelDesc_.memHandles[i];
        uint32_t j = 0;
        while (j < count && registered[j].handle != handle) {
            ++j;
        }
        CHK_PRT_RET(j == count, HCCL_ERROR("Unregistered AIV RoCE MR at index %u", i), HCCL_E_PARA);
        auto* buffer = static_cast<hccl::LocalRdmaRmaBuffer*>(handle);
        RoceMemDetails mr{};
        mr.devAddr = ReinterpretAs<uintptr_t>(buffer->GetDevAddr());
        mr.size = buffer->GetSize();
        mr.key = buffer->GetKey();
        localMds_.push_back(mr);
    }
    return HCCL_SUCCESS;
}

ChannelStatus AivRoceDevLocChannel::PollTransport()
{
    try {
        if (!transportInit_.valid()) {
            aclrtContext context = nullptr;
            if (aclrtGetCurrentContext(&context) != ACL_SUCCESS) {
                HCCL_ERROR("[AivRoceDevLocChannel] Failed to get transport initialization context");
                return ChannelStatus::FAILED;
            }
            // A blocking peer handshake must not prevent polling the other channels in the batch.
            transportInit_ = std::async(std::launch::async, [this, context]() -> HcclResult {
                if (aclrtSetCurrentContext(context) != ACL_SUCCESS) {
                    HCCL_ERROR("[AivRoceDevLocChannel] Failed to bind transport initialization context");
                    return HCCL_E_INTERNAL;
                }
                return BuildDispatcherAndTransport();
            });
        }
        if (transportInit_.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
            return ChannelStatus::INIT;
        }
        return transportInit_.get() == HCCL_SUCCESS ? ChannelStatus::READY : ChannelStatus::FAILED;
    } catch (const std::exception& error) {
        HCCL_ERROR("[AivRoceDevLocChannel] Transport initialization failed: %s", error.what());
        return ChannelStatus::FAILED;
    }
}

ChannelStatus AivRoceDevLocChannel::GetStatus()
{
    if (channelStatus_ == ChannelStatus::FAILED || channelStatus_ == ChannelStatus::SOCKET_TIMEOUT) {
        return ChannelStatus::FAILED;
    }
    std::lock_guard<std::mutex> lock(statusMutex_);
    switch (roceStatus_) {
        case RoceStatus::INIT:
            return ChannelStatus::INIT;
        case RoceStatus::SOCKET_CONNECTING: {
            const auto socketStatus = dataSocket_->GetStatus();
            if (socketStatus == hccl::HcclSocketStatus::SOCKET_TIMEOUT
                || socketStatus == hccl::HcclSocketStatus::SOCKET_ERROR) {
                roceStatus_ = RoceStatus::FAILED;
                dataSocket_->Close();
                return socketStatus == hccl::HcclSocketStatus::SOCKET_TIMEOUT ? ChannelStatus::SOCKET_TIMEOUT :
                                                                                ChannelStatus::FAILED;
            }
            if (socketStatus != hccl::HcclSocketStatus::SOCKET_OK) {
                return ChannelStatus::INIT;
            }
            roceStatus_ = RoceStatus::SOCKET_OK;
            [[fallthrough]];
        }
        case RoceStatus::SOCKET_OK: {
            const auto status = PollTransport();
            if (status == ChannelStatus::READY) {
                inited_ = true;
                roceStatus_ = RoceStatus::READY;
            } else if (status == ChannelStatus::FAILED) {
                roceStatus_ = RoceStatus::FAILED;
                dataSocket_->Close();
            }

            return status;
        }
        case RoceStatus::READY:
            return ChannelStatus::READY;
        case RoceStatus::FAILED:
            dataSocket_->Close();
            return ChannelStatus::FAILED;
    }
    return ChannelStatus::INIT;
}

HcclResult AivRoceDevLocChannel::DecideSocketRole()
{
    if (channelDesc_.role == HCOMM_SOCKET_ROLE_CLIENT || channelDesc_.role == HCOMM_SOCKET_ROLE_SERVER) {
        return Channel::DecideSocketRole();
    }
    if (channelDesc_.role != HCOMM_SOCKET_ROLE_RESERVED) {
        HCCL_WARNING(
            "[AivRoceDevLocChannel] unexpected channelDesc.role[%d]; "
            "using inner logic to decide socket role based on endpoint IPs",
            static_cast<int>(channelDesc_.role));
    }
    hccl::HcclIpAddress localIp{};
    hccl::HcclIpAddress remoteIp{};
    CHK_RET(CommAddrToHcclIp(local_.ep.commAddr, localIp));
    CHK_RET(CommAddrToHcclIp(remote_.ep.commAddr, remoteIp));
    const std::string localStr(localIp.GetReadableIP());
    const std::string remoteStr(remoteIp.GetReadableIP());
    if (localStr == remoteStr) {
        HCCL_ERROR("[AivRoceDevLocChannel] same readable IP; cannot decide socket role");
        return HCCL_E_PARA;
    }
    local_.isSocketServer = (localStr > remoteStr);
    return HCCL_SUCCESS;
}

HcclResult AivRoceDevLocChannel::StartListen() { return HCCL_SUCCESS; }

HcclResult AivRoceDevLocChannel::BuildSocket()
{
    CHK_RET(BuildDataSocket());
    roceStatus_ = RoceStatus::SOCKET_CONNECTING;
    HCCL_INFO("[AivRoceDevLocChannel][%s] Init success", SocketRoleTag());
    return HCCL_SUCCESS;
}

HcclResult AivRoceDevLocChannel::BuildDataSocket()
{
    HCCL_INFO("[AivRoceDevLocChannel][%s] BuildDataSocket start", SocketRoleTag());
    auto* roceEp = dynamic_cast<AicpuTsRoceEndpoint*>(static_cast<Endpoint*>(endpointHandle_));
    CHK_PTR_NULL(roceEp);

    HcclNetDevCtx netDevCtx = static_cast<HcclNetDevCtx>(roceEp->GetNetDev());
    CHK_PTR_NULL(netDevCtx);

    auto* netDevCtxPtr = static_cast<hccl::NetDevContext*>(netDevCtx);
    machinePara_.localIpAddr = netDevCtxPtr->GetLocalIp();

    hccl::HcclIpAddress remoteIp{};
    CHK_RET(CommAddrToHcclIp(remote_.ep.commAddr, remoteIp));

    uint32_t port = channelDesc_.port != 0 ? channelDesc_.port : kDefaultRocePort;
    std::string socketTag;
    CHK_RET(BuildSocketTagName(socketTag));

    HCCL_INFO(
        "[AivRoceDevLocChannel][%s] BuildDataSocket localIp[%s] remoteIp[%s] port[%u] socketTag[%s]", SocketRoleTag(),
        machinePara_.localIpAddr.GetReadableIP(), remoteIp.GetReadableIP(), port, socketTag.c_str());

    if (IsClientRole()) {
        CHK_RET(BuildClientDataSocket(netDevCtx, remoteIp, port, socketTag));
    } else {
        CHK_RET(BuildServerDataSocket(roceEp, remoteIp, port, socketTag));
    }

    machinePara_.remoteIpAddr = remoteIp;
    machinePara_.localSocketPort = dataSocket_->GetLocalPort();
    machinePara_.remoteSocketPort = dataSocket_->GetRemotePort();
    HCCL_INFO(
        "[AivRoceDevLocChannel][%s] BuildDataSocket done localPort[%u] remotePort[%u]", SocketRoleTag(),
        machinePara_.localSocketPort, machinePara_.remoteSocketPort);
    return HCCL_SUCCESS;
}

HcclResult AivRoceDevLocChannel::BuildClientDataSocket(
    HcclNetDevCtx netDevCtx, const hccl::HcclIpAddress& remoteIp, uint32_t port, const std::string& socketTag)
{
    HCCL_INFO("[AivRoceDevLocChannel][client] BuildClientDataSocket connect to server");
    EXCEPTION_CATCH(
        dataSocket_ = std::make_shared<hccl::HcclSocket>(
            socketTag, netDevCtx, remoteIp, port, hccl::HcclSocketRole::SOCKET_ROLE_CLIENT),
        return HCCL_E_PTR);
    CHK_SMART_PTR_NULL(dataSocket_);
    CHK_RET(dataSocket_->Init());
    CHK_RET(dataSocket_->Connect());
    HCCL_INFO("[AivRoceDevLocChannel][client] BuildClientDataSocket TCP link ready");
    return HCCL_SUCCESS;
}

HcclResult AivRoceDevLocChannel::BuildServerDataSocket(
    AicpuTsRoceEndpoint* roceEp, const hccl::HcclIpAddress& remoteIp, uint32_t port, const std::string& socketTag)
{
    HCCL_INFO("[AivRoceDevLocChannel][server] BuildDataSocket listen and accept");
    auto* roceCtx = static_cast<AicpuTsRoceServerSocketContext*>(roceEp->GetServerSocketContext());
    CHK_PTR_NULL(roceCtx);
    CHK_RET(roceCtx->ServerSocketListen(port));
    SocketWlistInfo wlistEntry{};
    wlistEntry.connLimit = 1U;
    const auto bin = remoteIp.GetBinaryAddress();
    wlistEntry.remoteIp.addr = bin.addr;
    wlistEntry.remoteIp.addr6 = bin.addr6;
    s32 mw = memcpy_s(wlistEntry.tag, sizeof(wlistEntry.tag), socketTag.c_str(), socketTag.size() + 1U);
    CHK_PRT_RET(
        mw != EOK, HCCL_ERROR("[AivRoceDevLocChannel][%s] memcpy_s whitelist tag failed", SocketRoleTag()),
        HCCL_E_MEMORY);
    const std::vector<SocketWlistInfo> wlistVec = {wlistEntry};
    CHK_RET(roceCtx->AddListenSocketWhiteList(port, wlistVec));
    CHK_RET(roceCtx->GetSocket(port, socketTag, dataSocket_));
    CHK_SMART_PTR_NULL(dataSocket_);
    HCCL_INFO("[AivRoceDevLocChannel][server] BuildDataSocket accepted client connection");
    return HCCL_SUCCESS;
}

HcclResult AivRoceDevLocChannel::BuildDispatcherAndTransport()
{
    const u32 devPhyId = static_cast<u32>(local_.ep.loc.device.devPhyId);
    CHK_RET(AssignDispatcherCommId());
    HCCL_INFO(
        "[AivRoceDevLocChannel][%s] BuildDispatcherAndTransport commId[%s]", SocketRoleTag(),
        dispatcherCommId_.c_str());

    CHK_RET(EnsureDispatcherCtx(devPhyId));
    auto* dctx = static_cast<hccl::DispatcherCtx*>(dispatcherCtx_);
    const HcclDispatcher dispatcher = dctx->GetDispatcher();
    CHK_PTR_NULL(dispatcher);

    CHK_RET(ConfigureMachineParaForTransport());
    CHK_RET(ConfigureChannelTransport(machinePara_));
    ConfigureTransportParaForRoce();
    CHK_RET(CreateAndInitTransport(dispatcher));
    inited_ = true;
    HCCL_INFO("[AivRoceDevLocChannel][%s] BuildDispatcherAndTransport done, transport inited", SocketRoleTag());
    return HCCL_SUCCESS;
}
HcclResult AivRoceDevLocChannel::ConfigureChannelTransport(hccl::MachinePara& params)
{
    params.needNotify = false;
    MrExchange payload{};
    payload.count = static_cast<uint32_t>(localMds_.size());
    for (uint32_t i = 0; i < payload.count; ++i) {
        const auto& mr = localMds_[i];
        payload.records[i] = {mr.devAddr, mr.size, mr.key, 0};
    }
    params.exchangeInfo.resize(sizeof(payload));
    CHK_SAFETY_FUNC_RET(memcpy_s(params.exchangeInfo.data(), sizeof(payload), &payload, sizeof(payload)));
    return HCCL_SUCCESS;
}

HcclResult AivRoceDevLocChannel::AssignDispatcherCommId()
{
    char commBuf[kDispatcherCommIdBufSize];
    int nc = snprintf_s(commBuf, sizeof(commBuf), sizeof(commBuf) - 1U, "hcomm_roce_ch_%p", static_cast<void*>(this));
    CHK_PRT_RET(nc < 0, HCCL_ERROR("[AivRoceDevLocChannel] snprintf_s commId failed"), HCCL_E_INTERNAL);
    dispatcherCommId_.assign(commBuf);
    return HCCL_SUCCESS;
}

HcclResult AivRoceDevLocChannel::EnsureDispatcherCtx(u32 devPhyId)
{
    DispatcherCtxPtr ctx = nullptr;
    if (!FindDispatcherByCommId(&ctx, dispatcherCommId_.c_str())) {
        CHK_RET(CreateDispatcherCtx(&ctx, devPhyId, dispatcherCommId_.c_str()));
        ownsDispatcherCtx_ = true;
    } else {
        ownsDispatcherCtx_ = false;
    }
    dispatcherCtx_ = ctx;
    CHK_PTR_NULL(dispatcherCtx_);
    return HCCL_SUCCESS;
}

HcclResult AivRoceDevLocChannel::ConfigureMachineParaForTransport()
{
    machinePara_.machineType
        = IsClientRole() ? hccl::MachineType::MACHINE_CLIENT_TYPE : hccl::MachineType::MACHINE_SERVER_TYPE;
    machinePara_.linkMode = hccl::LinkMode::LINK_DUPLEX_MODE;
    machinePara_.tag = dispatcherCommId_;
    machinePara_.localDeviceId = local_.ep.loc.device.devPhyId;
    machinePara_.remoteDeviceId = remote_.ep.loc.device.devPhyId;
    CHK_RET(hrtGetDevice(&machinePara_.deviceLogicId));
    DevType devType = DevType::DEV_TYPE_COUNT;
    CHK_RET(hrtGetDeviceType(devType));
    machinePara_.deviceType = devType;
    machinePara_.nicDeploy = NICDeployment::NIC_DEPLOYMENT_DEVICE;
    machinePara_.userMemEnable = false;
    machinePara_.drainEnable = false;
    machinePara_.isIndOp = true;
    machinePara_.isAicpuModeEn = true;
    machinePara_.notifyNum = 0;
    if (engine_ == COMM_ENGINE_AIV) {
        // AIV 直驱：使用普通 QP 创建模式，由调用方轮询 CQ，底层才会在 AiQpInfo 中回填 CQ 信息
        machinePara_.qpMode = QPMode::OFFLOAD;
        machinePara_.aivCqCstm = true;
    }
    // 解析用户配置的队列深度：0/INVALID_UINT表示使用默认值，否则使用用户配置（已在CheckRoceAttr校验）
    auto resolveQueueDepth = [](uint32_t userVal, uint32_t defaultVal) -> u32 {
        return (userVal != 0U && userVal != INVALID_UINT) ? userVal : defaultVal;
    };
    machinePara_.queueDepthAttr.sqDepth = resolveQueueDepth(channelDesc_.roceAttr.sqDepth, kAivRoceSqCqDepth);
    machinePara_.queueDepthAttr.sendCqDepth = resolveQueueDepth(channelDesc_.roceAttr.scqDepth, kAivRoceSqCqDepth);
    machinePara_.sockets.clear();
    machinePara_.sockets.push_back(dataSocket_);
    if (channelDesc_.roceAttr.tc != kHcommTrafficClassConfigNotSet) {
        machinePara_.tc = channelDesc_.roceAttr.tc;
    } else {
        machinePara_.tc = EnvConfig::HCCL_RDMA_TC_DEFAULT;
    }
    if (channelDesc_.roceAttr.sl != kHcommServiceLevelConfigNotSet) {
        machinePara_.sl = channelDesc_.roceAttr.sl;
    } else {
        machinePara_.sl = EnvConfig::HCCL_RDMA_SL_DEFAULT;
    }
    if (channelDesc_.roceAttr.retryCnt != INVALID_UINT) {
        machinePara_.retryCnt = channelDesc_.roceAttr.retryCnt;
    }
    if (channelDesc_.roceAttr.retryInterval != INVALID_UINT) {
        machinePara_.retryInterval = channelDesc_.roceAttr.retryInterval;
    }
    return HCCL_SUCCESS;
}

void AivRoceDevLocChannel::ConfigureTransportParaForRoce()
{
    transportPara_.timeout = std::chrono::milliseconds(TRANSPORT_PARA_DEFAULT_TIMEOUT);
    transportPara_.nicDeploy = NICDeployment::NIC_DEPLOYMENT_DEVICE;
}

HcclResult AivRoceDevLocChannel::CreateAndInitTransport(HcclDispatcher dispatcher)
{
    EXCEPTION_CATCH(
        transport_ = std::make_unique<hccl::Transport>(
            hccl::TransportType::TRANS_TYPE_IBV_EXP, transportPara_, dispatcher, notifyPool_, machinePara_),
        return HCCL_E_PTR);
    CHK_SMART_PTR_NULL(transport_);
    HCCL_INFO("[AivRoceDevLocChannel][%s] Transport Init start", SocketRoleTag());
    HcclResult tr = transport_->Init();
    if (tr != HCCL_SUCCESS) {
        transport_.reset();
        return tr;
    }
    return HCCL_SUCCESS;
}

HcclResult AivRoceDevLocChannel::BuildSocketTagName(std::string& outTag) const
{
    if (channelDesc_.channelName != nullptr) {
        outTag = std::string(channelDesc_.channelName);
        if (outTag.size() + 1U > SOCK_CONN_TAG_SIZE) {
            HCCL_ERROR(
                "[AivRoceDevLocChannel] channelName too long (max %u bytes)",
                static_cast<unsigned int>(SOCK_CONN_TAG_SIZE - 1U));
            return HCCL_E_PARA;
        }
        return HCCL_SUCCESS;
    }

    hccl::HcclIpAddress localIp{};
    hccl::HcclIpAddress remoteIp{};
    CHK_RET(CommAddrToHcclIp(local_.ep.commAddr, localIp));
    CHK_RET(CommAddrToHcclIp(remote_.ep.commAddr, remoteIp));
    const std::string clientStr(IsClientRole() ? localIp.GetReadableIP() : remoteIp.GetReadableIP());
    const std::string serverStr(IsClientRole() ? remoteIp.GetReadableIP() : localIp.GetReadableIP());
    const uint32_t port = channelDesc_.port != 0 ? channelDesc_.port : kDefaultRocePort;
    outTag = clientStr + "_" + serverStr + ":" + std::to_string(port);
    if (outTag.size() + 1U > SOCK_CONN_TAG_SIZE) {
        HCCL_ERROR(
            "[AivRoceDevLocChannel] socketTag too long (max %u bytes)",
            static_cast<unsigned int>(SOCK_CONN_TAG_SIZE - 1U));
        return HCCL_E_PARA;
    }
    return HCCL_SUCCESS;
}

HcclResult AivRoceDevLocChannel::GetHostEntityCapacity(
    uint32_t& localBufferNum, uint32_t& remoteBufferNum, uint32_t& sqNum, uint32_t& cqNum)
{
    localBufferNum = static_cast<uint32_t>(localMds_.size());
    remoteBufferNum = MAX_CHANNEL_MRS;
    sqNum = std::max(ROCE_DEFAULT_QUEUE_NUM, GetExternalInputQpsPerConnection());
    cqNum = sqNum;
    return HCCL_SUCCESS;
}

HcclResult AivRoceDevLocChannel::BuildHostEntity(
    ChannelEntity& hostEntity, std::vector<RegedBufferEntity>& locBufList, std::vector<RegedBufferEntity>& rmtBufList,
    std::vector<SqContext>& sqList, std::vector<CqContext>& cqList)
{
    hccl::Transport* transport = GetTransportPtr();
    CHK_PTR_NULL(transport);
    auto payload = transport->GetExchangeInfo();
    MrExchange peer{};
    CHK_PRT_RET(
        payload.size() != sizeof(peer), HCCL_ERROR("Invalid peer MR exchange size: %zu", payload.size()), HCCL_E_PARA);
    CHK_SAFETY_FUNC_RET(memcpy_s(&peer, sizeof(peer), payload.data(), payload.size()));
    CHK_PRT_RET(peer.count > MAX_CHANNEL_MRS, HCCL_ERROR("Invalid peer MR count: %u", peer.count), HCCL_E_PARA);
    std::vector<RoceMemDetails> remoteMds(peer.count);
    for (uint32_t i = 0; i < peer.count; ++i) {
        remoteMds[i].devAddr = peer.records[i].addr;
        remoteMds[i].size = peer.records[i].size;
        remoteMds[i].key = peer.records[i].key;
    }
    locBufList = BuildRmaBuffers(localMds_, true);
    rmtBufList = BuildRmaBuffers(remoteMds, false);
    std::vector<HcclAiRMAQueueInfo> queues;
    CHK_RET(transport->GetAiRMAQueueInfo(queues));
    sqList.clear();
    sqList.reserve(queues.size());
    cqList.clear();
    cqList.reserve(queues.size());

    for (const auto& queue : queues) {
        SqContext sq{};
        FillRoceSqContext(queue.sq, sq);
        sqList.push_back(sq);
        const auto& scq = queue.scq;
        CHK_PRT_RET(
            scq.bufAddr == 0 || scq.depth == 0 || scq.dbAddr == 0, HCCL_ERROR("Missing AIV send CQ resources"),
            HCCL_E_INTERNAL);
        CqContext cq{};
        FillRoceCqContext(scq, cq);
        cqList.push_back(cq);
    }
    // AIV 直通模式下 AI Core 通过 transport 的 send CQ 获取完成事件
    hostEntity = ChannelEntity{};
    hostEntity.abiHeader.version = HCCL_CHANNEL_VERSION;
    hostEntity.abiHeader.magicWord = HCCL_CHANNEL_MAGIC_WORD;
    hostEntity.abiHeader.size = sizeof(ChannelEntity);
    hostEntity.abiHeader.reserved = 0;
    hostEntity.engine = COMM_ENGINE_AIV;
    hostEntity.protocol = COMM_PROTOCOL_ROCE;
    hostEntity.devInfo.devPhyId = local_.devicePhyId;
    // AIV 模式不使用 notify
    hostEntity.localNotifyNum = 0;
    hostEntity.remoteNotifyNum = 0;
    hostEntity.localBufferNum = static_cast<uint32_t>(locBufList.size());
    hostEntity.localBufferAddr = locBufList.empty() ? nullptr : locBufList.data();
    hostEntity.remoteBufferNum = static_cast<uint32_t>(rmtBufList.size());
    hostEntity.remoteBufferAddr = rmtBufList.empty() ? nullptr : rmtBufList.data();
    hostEntity.sqNum = static_cast<uint32_t>(sqList.size());
    hostEntity.sqContextAddr = sqList.empty() ? nullptr : sqList.data();
    hostEntity.cqNum = static_cast<uint32_t>(cqList.size());
    hostEntity.cqContextAddr = cqList.empty() ? nullptr : cqList.data();

    HCCL_INFO(
        "[AivRoceDevLocChannel][%s] localBufferNum[%u] remoteBufferNum[%u] sqNum[%u] cqNum[%u]", __func__,
        hostEntity.localBufferNum, hostEntity.remoteBufferNum, hostEntity.sqNum, hostEntity.cqNum);
    return HCCL_SUCCESS;
}

HcclResult AivRoceDevLocChannel::GetRemoteMems(uint32_t* memNum, CommMem** remoteMem, char*** memInfos)
{
    (void)remoteMem;
    (void)memInfos;
    (void)memNum;
    HCCL_DEBUG("[AivRoceDevLocChannel][%s] GetRemoteMems not supported for AICPU TS RoCE channel", SocketRoleTag());
    return HCCL_E_NOT_SUPPORT;
}
HcclResult AivRoceDevLocChannel::GetNotifyNum(uint32_t* notifyNum) const
{
    CHK_PTR_NULL(notifyNum);
    *notifyNum = 0; // AIV 模式无 notify
    return HCCL_SUCCESS;
}
} // namespace hcomm
