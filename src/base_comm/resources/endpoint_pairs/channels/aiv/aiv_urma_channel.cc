/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aiv_urma_channel.h"
#include "endpoint.h"
#include "base_comm_node_accessors.h"
#include "orion_adpt_utils.h"
#include "common/protocol_utils_pub.h"
#include "rdma_handle_manager.h"
#include "shared_jetty_channel_helper.h"

#include "hcomm_c_adpt.h"
#include "config_plf_log_v2.h"

// Orion
#include "topo_common_types.h"
#include "virtual_topo.h"
#include "orion_adapter_hccp.h"
#include "adapter_rts.h"
#include "acl/acl_rt.h"

#include <cstdint>
#include <cstdlib>

namespace hcomm {
using Hccl::PLF_CHANNEL;

AivUrmaChannel::AivUrmaChannel(EndpointHandle endpointHandle, const HcommChannelDesc& channelDesc, CommEngine engine)
    : Channel(endpointHandle, channelDesc, engine, HcommChannelKind::AIV_URMA, "AivUrmaChannel")
{}

AivUrmaChannel::~AivUrmaChannel() { aivChannelEntity_.ReleaseDeviceEntitySlab(); }

HcclResult AivUrmaChannel::ParseInputParam()
{
    CHK_RET(Channel::ParseInputParam());

    CHK_RET(CollectLocalRmaBuffers(local_.commonRes.bufferVec));

    return HCCL_SUCCESS;
}

HcclResult AivUrmaChannel::StartListen()
{
    CHK_RET(Channel::StartListen());
    return HCCL_SUCCESS;
}

HcclResult AivUrmaChannel::BuildSocket()
{
    CHK_RET(Channel::BuildSocket());
    return HCCL_SUCCESS;
}

HcclResult AivUrmaChannel::BuildConnection()
{
    UbConnBuildContext ctx;
    CHK_RET(Channel::BuildConnection());
    CHK_RET(BuildAttr());
    CHK_RET(HccpRaGetDevBaseAttr(local_.rdmaHandle, &devBaseAttr_));
    CHK_RET(PrepareUbConnBuildContext(local_.ep, remote_.ep, channelDesc_, ctx));
    CHK_RET(CheckUbSqDepth(ctx, devBaseAttr_));
    CHK_RET(CheckUbScqDepth(ctx, HrtUbJfcMode::USER_CTL));
    /* 需求边界：scqDepth 仅在独占 JFC 场景（CreateUbConnectionByProtocol 走 SELF_CREATE）生效；
     * 共享 jetty 模式（EXTERNAL_INJECT）复用同 Endpoint 已创建的 jetty，不创建独占 JFC，
     * scqDepth 的"独占创建"语义不适用，深度由 SetSharedJettyFields 的 sDepth 统一决定。
     * 但 BuildConnection 统一从 ctx 取 scqDepth 并统一经 CheckUbScqDepth 校验（无效值一律拒绝），
     * 有效值在共享 jetty 下被静默忽略，故此处显式告警提示用户，避免"校验通过却不生效"的困惑。 */
    if (IsSharedQueue() && ctx.scqDepth != UB_SCQ_DEPTH_NOT_SET && ctx.scqDepth != 0) {
        HCCL_WARNING(
            "[%s::%s] scqDepth[%u] is not effective in shared jetty mode, "
            "depth is determined by SetSharedJettyFields.",
            channelClassName_, __func__, ctx.scqDepth);
    }
    if (IsUboeProtocol()) {
        return InitUboeEidExchange(ctx);
    }
    return BuildUbConnection(ctx);
}

HcclResult AivUrmaChannel::BuildUbConnection(const UbConnBuildContext& ctx)
{
    // 共享 jetty 模式：主 connection 构造时传 EXTERNAL_INJECT，跳过建 JFC/jetty，等 SetSharedJettyFields 填充
    auto jettyMode = IsSharedQueue() ? Hccl::DevUbConnection::JettyMode::EXTERNAL_INJECT :
                                       Hccl::DevUbConnection::JettyMode::SELF_CREATE;
    std::unique_ptr<Hccl::DevUbConnection> ubConn = nullptr;
    CHK_RET(CreateUbConnectionByProtocol(ctx, ubConn, jettyMode));
    CHK_SMART_PTR_NULL(ubConn);

    // 共享 jetty 模式：复用同 Endpoint 下已创建的 jetty。
    // 必须在 push_back(move(ubConn)) 之前调用：AcquireSharedJetty 失败时 ubConn 仍为局部变量，
    // 函数返回时自动析构，不会在 connections_/connVec 中残留不完整 connection。
    if (IsSharedQueue()) {
        CHK_RET(AcquireSharedJettyInBuildConnection(ctx, ubConn.get()));
    }

    local_.commonRes.connVec.clear();
    connections_.clear();
    local_.commonRes.connVec.emplace_back(ubConn.get());
    connections_.push_back(std::move(ubConn));
    PLF_CONFIG_INFO(
        PLF_CHANNEL, "[%s::%s] build DevUbConnection, protocol[%s] sqDepth[%u] sharedJetty[%d].", channelClassName_,
        __func__, ctx.protocol.Describe().c_str(), ctx.sqDepth, static_cast<int>(IsSharedQueue()));

    return HCCL_SUCCESS;
}

HcclResult AivUrmaChannel::BuildNotify()
{
    CHK_RET(Channel::BuildNotify());
    return HCCL_SUCCESS;
}

HcclResult AivUrmaChannel::BuildBuffer()
{
    // UBoE 仅在本轮 WAIT_CONNECTION 阶段创建 transport，其他阶段暂缓或保留已有 transport。
    if (IsUboeProtocol() && uboeState_ != UboeState::WAIT_CONNECTION) {
        return HCCL_SUCCESS;
    }
    CHK_RET(Channel::BuildBuffer());
    CHK_PTR_NULL(local_.socket);
    const Hccl::Socket& socket = *local_.socket;

    Hccl::LinkData linkData = BuildDefaultLinkData();
    CHK_RET(EndpointDescPairToLinkData(local_.ep, remote_.ep, linkData));

    // make_unique / make_shared / release 包一层抛异常的宏
    EXCEPTION_CATCH(
        transport_ = std::make_unique<Hccl::AivUrmaTransport>(
            local_.commonRes, local_.attr, linkData, socket, local_.rdmaHandle), // 这里区分是否是优先recv
        return HCCL_E_PTR);
    PLF_CONFIG_INFO(
        PLF_CHANNEL, "[%s::%s] create AivUrmaTransport, socket[%s], linkData[%s].", channelClassName_, __func__,
        local_.socket->Describe().c_str(), linkData.Describe().c_str());
    return HCCL_SUCCESS;
}

HcclResult AivUrmaChannel::GetNotifyNum([[maybe_unused]] uint32_t* notifyNum) const
{
    HCCL_INFO("[%s::%s] AivUrmaChannel GetNotifyNum is not supported.", channelClassName_, __func__);
    return HCCL_SUCCESS;
}

HcclResult AivUrmaChannel::GetRemoteMems(uint32_t* memNum, CommMem** remoteMem, char*** memInfos)
{
    CHK_SMART_PTR_NULL(transport_);
    return transport_->GetRemoteMems(memNum, remoteMem, memInfos);
}

ChannelStatus AivUrmaChannel::GetStatus()
{
    if (channelStatus_ == ChannelStatus::FAILED || channelStatus_ == ChannelStatus::SOCKET_TIMEOUT) {
        return channelStatus_;
    }

    if (!IsUboeProtocol()) {
        channelStatus_ = QueryTransportStatus();
        return channelStatus_;
    }

    if (uboeState_ != UboeState::TRANSPORT) {
        channelStatus_ = ProgressUboeConnectionSetup();
    } else {
        channelStatus_ = QueryTransportStatus();
    }
    return channelStatus_;
}

ChannelStatus AivUrmaChannel::QueryTransportStatus()
{
    if (transport_ == nullptr) {
        HCCL_ERROR(
            "[%s::%s] transport is null, channel[%p] protocol[%s]", channelClassName_, __func__,
            static_cast<void*>(this),
            GetEnumToString(GetCommProtocolStrMap(), channelDesc_.remoteEndpoint.protocol).c_str());
        return ChannelStatus::FAILED;
    }
    Hccl::TransportStatus transportStatus = transport_->GetStatus();
    switch (transportStatus) {
        case Hccl::TransportStatus::INIT:
            return ChannelStatus::INIT;
        case Hccl::TransportStatus::SOCKET_OK:
            return ChannelStatus::SOCKET_OK;
        case Hccl::TransportStatus::SOCKET_TIMEOUT:
            return ChannelStatus::SOCKET_TIMEOUT;
        case Hccl::TransportStatus::READY:
            return ChannelStatus::READY;
        default:
            HCCL_ERROR("[%s::%s] Invalid TransportStatus[%d]", channelClassName_, __func__, transportStatus);
            return ChannelStatus::FAILED;
    }
}

HcclResult AivUrmaChannel::UpdateMemInfo(HcommMemHandle* memHandles, uint32_t memHandleNum)
{
    CHK_SMART_PTR_NULL(transport_);
    return transport_->UpdateMemInfo(memHandles, memHandleNum);
}

HcclResult AivUrmaChannel::Clean()
{
    PLF_CONFIG_INFO(PLF_CHANNEL, "[%s::%s] clean channel resource.", channelClassName_, __func__);
    aivChannelEntity_.ReleaseDeviceEntitySlab();
    transport_.reset();
    if (IsUboeProtocol()) {
        uboeState_ = UboeState::SEND_EID;
        // Clean 后停止推进 EID 交换，等待 Resume 重新初始化。
        channelStatus_ = ChannelStatus::FAILED;
    }
    return HCCL_SUCCESS;
}

HcclResult AivUrmaChannel::Resume()
{
    // Resume 会重建底层连接，旧实体中的队列描述不可继续作为就绪缓存返回。
    aivChannelEntity_.InvalidateDeviceEntity();
    if (IsUboeProtocol()) {
        // UBoE 异步重建连接，先释放旧 Transport，避免替换 connection 后留下悬空指针。
        transport_.reset();
    }
    CHK_RET(BuildConnection());
    CHK_RET(BuildBuffer());
    channelStatus_ = ChannelStatus::INIT;
    return HCCL_SUCCESS;
}

HcclResult AivUrmaChannel::BuildAttr()
{
    local_.attr.devicePhyId = local_.ep.loc.device.devPhyId;
    local_.attr.opMode = Hccl::OpMode::OPBASE;
    local_.attr.opAcceState = Hccl::AcceleratorState::AIV;
    return HCCL_SUCCESS;
}

HcclResult AivUrmaChannel::CreateUbConnectionByProtocol(
    const UbConnBuildContext& ctx, std::unique_ptr<Hccl::DevUbConnection>& ubConn,
    Hccl::DevUbConnection::JettyMode jettyMode)
{
    Hccl::OpMode opMode = Hccl::OpMode::OPBASE;
    bool devUsed = true;
    Hccl::HrtUbJfcMode jfcMode = Hccl::HrtUbJfcMode::USER_CTL;
    u8 taTimeOut = 0;
    uint32_t taTimeOutValue = 0;
    switch (ctx.protocol) {
        case Hccl::LinkProtocol::UBOE:
            CHK_RET(hcomm::GetConfigMgr().GetRdmaConfig().GetTaRtpUboeTimeOut(taTimeOutValue));
            taTimeOut = static_cast<u8>(taTimeOutValue);
            EXCEPTION_CATCH(
                ubConn = std::make_unique<Hccl::DevUbUboeConnection>(
                    local_.rdmaHandle, localEid_, remoteEid_, opMode, devUsed, jfcMode, ctx.locAddr, ctx.rmtAddr,
                    ctx.qosPre, taTimeOut, COMM_ENGINE_AIV, ctx.sqDepth, ctx.scqDepth, jettyMode),
                return HCCL_E_PTR);
            ubConn->SetMaxReadSize(devBaseAttr_.maxReadSize);
            ubConn->SetMaxWriteSize(devBaseAttr_.maxWriteSize);
            break;
        case Hccl::LinkProtocol::UB_TP:
            CHK_RET(hcomm::GetConfigMgr().GetRdmaConfig().GetTaRtpUbTimeOut(taTimeOutValue));
            taTimeOut = static_cast<u8>(taTimeOutValue);
            EXCEPTION_CATCH(
                ubConn = std::make_unique<Hccl::DevUbTpConnection>(
                    local_.rdmaHandle, ctx.locAddr, ctx.rmtAddr, opMode, devUsed, jfcMode, Hccl::IpAddress(),
                    Hccl::IpAddress(), ctx.qosPre, taTimeOut, COMM_ENGINE_AIV, ctx.sqDepth, ctx.scqDepth, jettyMode),
                return HCCL_E_PTR);
            break;
        case Hccl::LinkProtocol::UB_CTP:
            CHK_RET(hcomm::GetConfigMgr().GetRdmaConfig().GetTaCtpUbTimeOut(taTimeOutValue));
            taTimeOut = static_cast<u8>(taTimeOutValue);
            EXCEPTION_CATCH(
                ubConn = std::make_unique<Hccl::DevUbCtpConnection>(
                    local_.rdmaHandle, ctx.locAddr, ctx.rmtAddr, opMode, devUsed, jfcMode, Hccl::IpAddress(),
                    Hccl::IpAddress(), ctx.qosPre, taTimeOut, COMM_ENGINE_AIV, ctx.sqDepth, ctx.scqDepth, jettyMode),
                return HCCL_E_PTR);
            break;
        case Hccl::LinkProtocol::UB_RTP:
            CHK_RET(hcomm::GetConfigMgr().GetRdmaConfig().GetTaRtpUbTimeOut(taTimeOutValue));
            taTimeOut = static_cast<u8>(taTimeOutValue);
            EXCEPTION_CATCH(
                ubConn = std::make_unique<Hccl::DevUbRtpConnection>(
                    local_.rdmaHandle, ctx.locAddr, ctx.rmtAddr, opMode, devUsed, jfcMode, ctx.locAddr, ctx.rmtAddr,
                    ctx.qosPre, taTimeOut, COMM_ENGINE_AIV, ctx.sqDepth, ctx.scqDepth, jettyMode),
                return HCCL_E_PTR);
            break;
        default:
            HCCL_ERROR("[%s::%s] No LinkProtocol to match", channelClassName_, __func__);
            return HCCL_E_NOT_SUPPORT;
    }
    return HCCL_SUCCESS;
}

HcclResult
AivUrmaChannel::AcquireSharedJettyInBuildConnection(const UbConnBuildContext& ctx, Hccl::DevUbConnection* connection)
{
    if (ctx.protocol == Hccl::LinkProtocol::UBOE) {
        return AcquireSharedUboeJetty(ctx, connection);
    }
    Endpoint* endpoint = static_cast<Endpoint*>(endpointHandle_);
    // UB_CTP → HCOMM_TA_CTP_UB_TIMEOUT，UB_TP/UB_RTP → HCOMM_TA_RTP_UB_TIMEOUT
    u8 taTimeOut = 0;
    uint32_t taTimeOutValue = 0;
    if (ctx.protocol == Hccl::LinkProtocol::UB_CTP) {
        CHK_RET(hcomm::GetConfigMgr().GetRdmaConfig().GetTaCtpUbTimeOut(taTimeOutValue));
    } else {
        CHK_RET(hcomm::GetConfigMgr().GetRdmaConfig().GetTaRtpUbTimeOut(taTimeOutValue));
    }
    taTimeOut = static_cast<u8>(taTimeOutValue);
    auto tempFactory = [rdmaHandle = local_.rdmaHandle, &ctxLoc = ctx.locAddr, &ctxRmt = ctx.rmtAddr,
                        qosPre = ctx.qosPre, protocol = ctx.protocol, sqDepth = ctx.sqDepth,
                        taTimeOut = taTimeOut]() -> std::unique_ptr<Hccl::DevUbConnection> {
        return CreateSharedJettyConnection(rdmaHandle, ctxLoc, ctxRmt, qosPre, protocol, taTimeOut, sqDepth);
    };
    return hcomm::AcquireSharedJettyForChannel(endpoint, connection, tempFactory, sharedJettyCtx_);
}

std::unique_ptr<Hccl::DevUbConnection> AivUrmaChannel::CreateSharedJettyConnection(
    Hccl::RdmaHandle rdmaHandle, const Hccl::IpAddress& locAddr, const Hccl::IpAddress& rmtAddr, u8 qosPre,
    Hccl::LinkProtocol protocol, u8 taTimeOut, u32 sqDepth)
{
    switch (protocol) {
        case Hccl::LinkProtocol::UB_TP: {
            std::unique_ptr<Hccl::DevUbConnection> conn;
            EXCEPTION_CATCH(
                conn = std::make_unique<Hccl::DevUbTpConnection>(
                    rdmaHandle, locAddr, rmtAddr, Hccl::OpMode::OPBASE, true, Hccl::HrtUbJfcMode::USER_CTL,
                    Hccl::IpAddress(), Hccl::IpAddress(), qosPre, taTimeOut, COMM_ENGINE_AIV, sqDepth),
                return nullptr);
            return conn;
        }
        case Hccl::LinkProtocol::UB_CTP: {
            std::unique_ptr<Hccl::DevUbConnection> conn;
            EXCEPTION_CATCH(
                conn = std::make_unique<Hccl::DevUbCtpConnection>(
                    rdmaHandle, locAddr, rmtAddr, Hccl::OpMode::OPBASE, true, Hccl::HrtUbJfcMode::USER_CTL,
                    Hccl::IpAddress(), Hccl::IpAddress(), qosPre, taTimeOut, COMM_ENGINE_AIV, sqDepth),
                return nullptr);
            return conn;
        }
        case Hccl::LinkProtocol::UB_RTP: {
            std::unique_ptr<Hccl::DevUbConnection> conn;
            EXCEPTION_CATCH(
                conn = std::make_unique<Hccl::DevUbRtpConnection>(
                    rdmaHandle, locAddr, rmtAddr, Hccl::OpMode::OPBASE, true, Hccl::HrtUbJfcMode::USER_CTL, locAddr,
                    rmtAddr, qosPre, taTimeOut, COMM_ENGINE_AIV, sqDepth),
                return nullptr);
            return conn;
        }
        default:
            HCCL_ERROR(
                "[AivUrmaChannel::%s] unsupported protocol[%s], return nullptr.", __func__,
                protocol.Describe().c_str());
            return nullptr;
    }
}

HcclResult AivUrmaChannel::InitUboeEidExchange(const UbConnBuildContext& ctx)
{
    CHK_PRT_RET(
        devBaseAttr_.maxReadSize == 0 || devBaseAttr_.maxWriteSize == 0,
        HCCL_ERROR("UBoE maxReadSize/maxWriteSize must not be zero"), HCCL_E_PARA);
    auto ret = Hccl::RdmaHandleManager::GetInstance().GetEidByIpv4Addr(ctx.locAddr, localEid_);
    CHK_PRT_RET(
        ret != HCCL_SUCCESS,
        HCCL_ERROR(
            "UBoE local EID lookup failed, channel[%p] localIp[%s] ret[%d]", static_cast<void*>(this),
            ctx.locAddr.Describe().c_str(), ret),
        ret);
    CHK_PRT_RET(
        localEid_.GetEid() == Hccl::Eid{},
        HCCL_ERROR(
            "All-zero local UBoE EID, channel[%p] localIp[%s]", static_cast<void*>(this),
            ctx.locAddr.Describe().c_str()),
        HCCL_E_PARA);
    // 与 AICPU UBoE 使用相同的 EID 序列化格式和异步收发接口。
    sendEidData_ = localEid_.GetUniqueId();
    recvEidData_.assign(sendEidData_.size(), 0);
    uboeState_ = UboeState::SEND_EID;
    uboeSocketWaitLogged_ = false;
    channelStatus_ = ChannelStatus::INIT;
    return HCCL_SUCCESS;
}

const char* AivUrmaChannel::GetUboeStateName() const
{
    switch (uboeState_) {
        case UboeState::SEND_EID:
            return "SEND_EID";
        case UboeState::RECV_EID:
            return "RECV_EID";
        case UboeState::BUILD_CONNECTION:
            return "BUILD_CONNECTION";
        case UboeState::WAIT_CONNECTION:
            return "WAIT_CONNECTION";
        case UboeState::TRANSPORT:
            return "TRANSPORT";
        default:
            return "UNKNOWN";
    }
}

ChannelStatus AivUrmaChannel::ProgressUboeConnectionSetup()
{
    if (local_.socket == nullptr) {
        HCCL_ERROR("[%s] UBoE socket is null, channel[%p]", __func__, static_cast<void*>(this));
        return ChannelStatus::FAILED;
    }
    // 同时检查 socket 建连和上一笔异步收发；完成前不执行下一阶段。
    auto socketStatus = local_.socket->GetAsyncStatus();
    if (socketStatus == Hccl::SocketStatus::TIMEOUT) {
        HCCL_ERROR(
            "[%s] UBoE connection setup timed out, channel[%p], state[%s], socket[%s]", __func__,
            static_cast<void*>(this), GetUboeStateName(), local_.socket->Describe().c_str());
        return ChannelStatus::SOCKET_TIMEOUT;
    }
    if (socketStatus != Hccl::SocketStatus::OK) {
        if (socketStatus == Hccl::SocketStatus::CONNECTING && uboeState_ == UboeState::SEND_EID
            && !uboeSocketWaitLogged_) {
            HCCL_INFO(
                "[%s] UBoE waiting for socket connection before sending EID, channel[%p], socket[%s]", __func__,
                static_cast<void*>(this), local_.socket->Describe().c_str());
            uboeSocketWaitLogged_ = true;
        }
        return channelStatus_;
    }
    HcclResult ret = StepUboeStateMachine();
    if (ret != HCCL_SUCCESS) {
        HCCL_ERROR(
            "[%s] UBoE connection setup failed, channel[%p], state[%s], ret[%d]", __func__, static_cast<void*>(this),
            GetUboeStateName(), static_cast<int>(ret));
        return ChannelStatus::FAILED;
    }
    return ChannelStatus::SOCKET_OK;
}

HcclResult AivUrmaChannel::StepUboeStateMachine()
{
    switch (uboeState_) {
        case UboeState::SEND_EID:
            CHK_RET(SendEidData());
            uboeState_ = UboeState::RECV_EID;
            break;
        case UboeState::RECV_EID:
            CHK_RET(RecvEidData());
            uboeState_ = UboeState::BUILD_CONNECTION;
            break;
        case UboeState::BUILD_CONNECTION:
            CHK_RET(BuildUboeConnectionFromPeerEid());
            uboeState_ = UboeState::WAIT_CONNECTION;
            break;
        case UboeState::WAIT_CONNECTION: {
            CHK_PRT_RET(
                connections_.size() != 1, HCCL_ERROR("UBoE expects one connection per channel"), HCCL_E_INTERNAL);
            auto status = connections_.front()->GetStatus();
            if (status == Hccl::RmaConnStatus::CONN_INVALID || status == Hccl::RmaConnStatus::CLOSE) {
                return HCCL_E_INTERNAL;
            }
            if (status != Hccl::RmaConnStatus::EXCHANGEABLE && status != Hccl::RmaConnStatus::READY) {
                break;
            }
            CHK_RET(BuildBuffer());
            uboeState_ = UboeState::TRANSPORT;
            break;
        }
        case UboeState::TRANSPORT:
            break;
        default:
            HCCL_ERROR("[%s] Invalid UBoE state[%d]", __func__, static_cast<int>(uboeState_));
            return HCCL_E_INTERNAL;
    }
    return HCCL_SUCCESS;
}

HcclResult AivUrmaChannel::BuildUboeConnectionFromPeerEid()
{
    remoteEid_ = Hccl::IpAddress(recvEidData_);
    UbConnBuildContext ctx;
    CHK_RET(PrepareUbConnBuildContext(local_.ep, remote_.ep, channelDesc_, ctx));
    CHK_PRT_RET(
        remoteEid_.GetEid() == Hccl::Eid{},
        HCCL_ERROR("Received all-zero UBoE EID from remoteIp[%s]", ctx.rmtAddr.Describe().c_str()), HCCL_E_PARA);
    CHK_PRT_RET(
        remoteEid_.GetEid() == localEid_.GetEid(),
        HCCL_ERROR(
            "Identical local and remote UBoE EIDs, channel[%p] localIp[%s] remoteIp[%s] eid[%s]",
            static_cast<void*>(this), ctx.locAddr.Describe().c_str(), ctx.rmtAddr.Describe().c_str(),
            localEid_.GetEid().Describe().c_str()),
        HCCL_E_PARA);
    HCCL_INFO(
        "[AivUrmaChannel::%s] EID exchange complete, channel[%p], localIp[%s] localEid[%s], "
        "remoteIp[%s] remoteEid[%s].",
        __func__, static_cast<void*>(this), ctx.locAddr.Describe().c_str(), localEid_.Describe().c_str(),
        ctx.rmtAddr.Describe().c_str(), remoteEid_.Describe().c_str());
    return BuildUbConnection(ctx);
}

HcclResult AivUrmaChannel::SendEidData()
{
    TRY_CATCH_RETURN(local_.socket->SendAsync(sendEidData_.data(), sendEidData_.size()););
    return HCCL_SUCCESS;
}

HcclResult AivUrmaChannel::RecvEidData()
{
    TRY_CATCH_RETURN(local_.socket->RecvAsync(recvEidData_.data(), recvEidData_.size()););
    return HCCL_SUCCESS;
}

HcclResult AivUrmaChannel::AcquireSharedUboeJetty(const UbConnBuildContext& ctx, Hccl::DevUbConnection* connection)
{
    Endpoint* endpoint = static_cast<Endpoint*>(endpointHandle_);
    uint32_t taTimeOutValue = 0;
    CHK_RET(hcomm::GetConfigMgr().GetRdmaConfig().GetTaRtpUboeTimeOut(taTimeOutValue));
    auto uboeFactory = [this, &ctx, taTimeOut = static_cast<u8>(taTimeOutValue),
                        func = __func__]() -> std::unique_ptr<Hccl::DevUbConnection> {
        std::unique_ptr<Hccl::DevUbConnection> conn;
        EXCEPTION_CATCH(
            conn = std::make_unique<Hccl::DevUbUboeConnection>(
                local_.rdmaHandle, localEid_, remoteEid_, Hccl::OpMode::OPBASE, true, Hccl::HrtUbJfcMode::USER_CTL,
                ctx.locAddr, ctx.rmtAddr, ctx.qosPre, taTimeOut, COMM_ENGINE_AIV, ctx.sqDepth),
            return nullptr, func);
        conn->SetMaxReadSize(devBaseAttr_.maxReadSize);
        conn->SetMaxWriteSize(devBaseAttr_.maxWriteSize);
        return conn;
    };
    return hcomm::AcquireSharedJettyForChannel(endpoint, connection, uboeFactory, sharedJettyCtx_);
}

} // namespace hcomm
