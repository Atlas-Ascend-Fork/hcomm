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
#include "base_comm_node_accessors.h"
#include "endpoint.h"
#include "aicpu_res_package_helper.h"
#include "hcomm_c_adpt.h"
#include "exception_handler.h"
#include "mem_transport_common.h"
#include "acl_device_slab_guard.h"

#include "acl/acl_rt.h"

// Orion
#include "exchange_rdma_buffer_dto.h"
#include "dev_capability.h"
#include "orion_adapter_rts.h"
#include "aicpu_ts_roce_host_loc_channel.h"
#include "../../../../../common/orion_adpt_utils.h"
#include "../../../sockets/socket_mgr.h"
#include "adapter_rts.h"

namespace hcomm {

constexpr uint32_t TC_TEMP = 132;
constexpr uint32_t SL_TEMP = 4;
constexpr uint32_t RETRY_CNT_TEMP = 7;
constexpr uint32_t RETRY_TIME_TEMP = 20;

static HcclResult SetModuleDataName(Hccl::ModuleData& module, const std::string& name)
{
    int ret = strcpy_s(module.name, sizeof(module.name), name.c_str());
    if (ret != 0) {
        HCCL_ERROR("[AicpuTsRoceHostLocChannel::%s] strcpy_s name %s failed", __func__, name.c_str());
        return HCCL_E_INTERNAL;
    }

    return HCCL_SUCCESS;
}

AicpuTsRoceHostLocChannel::AicpuTsRoceHostLocChannel(
    EndpointHandle endpointHandle, HcommChannelDesc channelDesc, CommEngine engine)
    : Channel(
          endpointHandle, channelDesc, engine, HcommChannelKind::AICPU_TS_ROCE_HOST_LOC, "AicpuTsRoceHostLocChannel")
{
    const u32 queueNum = channelDesc_.roceAttr.queueNum;
    if (channelDesc_.roceAttr.srcPortList != nullptr && queueNum > 0 && queueNum != 0xFFFFFFFF) {
        local_.srcPortBuf_.assign(channelDesc_.roceAttr.srcPortList, channelDesc_.roceAttr.srcPortList + queueNum);
        channelDesc_.roceAttr.srcPortList = local_.srcPortBuf_.data();
    }
}

AicpuTsRoceHostLocChannel::~AicpuTsRoceHostLocChannel() {}

HcclResult AicpuTsRoceHostLocChannel::ParseInputParam()
{
    CHK_RET(Channel::ParseInputParam());
    if (!channelDesc_.exchangeAllMems) {
        CHK_RET(GetConfigMgr().GetRocePortBindingConfig().Get(local_.devicePhyId, netPorts_, busPorts_));
    }
    return HCCL_SUCCESS;
}

HcclResult AicpuTsRoceHostLocChannel::DecideSocketRole()
{
    local_.isSocketServer = channelDesc_.exchangeAllMems && (channelDesc_.role != HCOMM_SOCKET_ROLE_CLIENT);
    return HCCL_SUCCESS;
}

HcclResult AicpuTsRoceHostLocChannel::StartListen()
{
    CHK_RET(Channel::StartListen());
    return HCCL_SUCCESS;
}

HcclResult AicpuTsRoceHostLocChannel::BuildSocket()
{
    CHK_RET(Channel::BuildSocket());
    return HCCL_SUCCESS;
}

HcclResult AicpuTsRoceHostLocChannel::BuildConnection()
{
    CHK_RET(Channel::BuildConnection());
    const u32 queueNum = channelDesc_.roceAttr.queueNum;
    const u32 loopTimes = (queueNum == 0xFFFFFFFF || queueNum == 0) ? 1 : queueNum;
    HCCL_INFO(
        "[%s::%s] queueNum[%u], loopTimes[%u]", channelClassName_, __func__, channelDesc_.roceAttr.queueNum, loopTimes);
    int lbMax = 0;
    if (RaGetLbMax(local_.rdmaHandle, &lbMax) != 0 || lbMax < 0) {
        lbMax = 0;
    }
    CHK_RET(CheckRoceBusPorts(busPorts_, loopTimes, static_cast<u32>(lbMax)));
    for (u32 i = 0; i < loopTimes; i++) {
        std::unique_ptr<RoceHostLocConnection> conn;
        EXCEPTION_CATCH(
            conn = std::make_unique<RoceHostLocConnection>(
                local_.socket, local_.rdmaHandle, channelDesc_.roceAttr.cqAttrFlags),
            return HCCL_E_INTERNAL);
        CHK_PTR_NULL(conn);
        CHK_RET(conn->Init());
        ConfigureQp(*conn, i, static_cast<u32>(lbMax));
        connections_.emplace_back(std::move(conn));
    }
    connNum_ = connections_.size();
    HCCL_INFO("[AicpuTsRoceHostLocChannel::%s] connection num [%u]", __func__, connNum_);
    return HCCL_SUCCESS;
}

void AicpuTsRoceHostLocChannel::ConfigureQp(RoceHostLocConnection& conn, u32 qpIndex, u32 lbMax) const
{
    const auto& attr = channelDesc_.roceAttr;
    const u32 queueNum = attr.queueNum;
    Hccl::QpInfo& qpInfo = conn.GetQpInfo();
    qpInfo.serviceLevel = attr.sl == 0xFF ? SL_TEMP : attr.sl;
    qpInfo.trafficClass = attr.tc == 0xFF ? TC_TEMP : attr.tc;
    qpInfo.retryCnt = attr.retryCnt == 0xFFFFFFFF ? RETRY_CNT_TEMP : attr.retryCnt;
    qpInfo.retryInterval = attr.retryInterval == 0xFFFFFFFF ? RETRY_TIME_TEMP : attr.retryInterval;

    // 正常入口已将缺省 QP 数解析为 1。直接传入的 0 或 0xFFFFFFFF 仅兜底建链，不自动选端口。
    if (lbMax > 0 && !busPorts_.empty()) {
        conn.SetLbValue(busPorts_[qpIndex % busPorts_.size()]);
    } else if (lbMax > 1 && !channelDesc_.exchangeAllMems && queueNum > 0 && queueNum != 0xFFFFFFFF) {
        // 单 QP 的 qpIndex 恒为 0，按物理卡分散总线端口。多 QP 按连接序号轮转。
        const u32 index = queueNum == 1 ? local_.devicePhyId : qpIndex;
        conn.SetLbValue(static_cast<s32>(index % lbMax));
    }
    const bool useSrcPortList
        = !channelDesc_.exchangeAllMems && attr.srcPortList != nullptr && queueNum > 0 && queueNum != 0xFFFFFFFF;
    qpInfo.udpSport = useSrcPortList ? attr.srcPortList[qpIndex % queueNum] : 0;
    const uint16_t lagPort = netPorts_.empty() ? 0 : netPorts_[qpIndex % netPorts_.size()] + 1;
    conn.SetLagPort(lagPort);
    HCCL_INFO(
        "[%s::%s] QpInfo[%u]: serviceLevel[%u], trafficClass[%u], retryCnt[%u], "
        "retryInterval[%u], udpSport[%u], lbValue[%d], lagPort[%u].",
        channelClassName_, __func__, qpIndex, qpInfo.serviceLevel, qpInfo.trafficClass, qpInfo.retryCnt,
        qpInfo.retryInterval, qpInfo.udpSport, qpInfo.lbValue, lagPort);
}

HcclResult AicpuTsRoceHostLocChannel::BuildNotify()
{
    CHK_RET(Channel::BuildNotify());

    logicalNotifyNum_ = local_.notifyNum;
    local_.notifyNum = logicalNotifyNum_ * connNum_;
    HCCL_INFO(
        "[AicpuTsRoceHostLocChannel::%s] expand notify num to [%u] (logicalNotifyNum_[%u] * connNum_[%u])", __func__,
        local_.notifyNum, logicalNotifyNum_, connNum_);

    local_.notifies.clear();
    bool devUsed = true;
    for (uint32_t i = 0; i < local_.notifyNum; ++i) {
        std::unique_ptr<Hccl::RdmaLocalNotify> notifyPtr = nullptr;
        EXCEPTION_CATCH(
            notifyPtr = std::make_unique<Hccl::RdmaLocalNotify>(local_.rdmaHandle, devUsed), return HCCL_E_PTR);
        local_.notifies.emplace_back(std::move(notifyPtr));
    }
    HCCL_INFO("[AicpuTsRoceHostLocChannel::%s] notify num [%u]", __func__, local_.notifyNum);
    return HCCL_SUCCESS;
}

HcclResult AicpuTsRoceHostLocChannel::BuildBuffer()
{
    CHK_RET(Channel::BuildBuffer());
    if (channelDesc_.exchangeAllMems) {
        // Get memHandles from endpoint
        HCCL_INFO("[%s::%s] exchangeAllMems == True. Get memHandles from endpoint.", channelClassName_, __func__);
        std::shared_ptr<Hccl::LocalRdmaRmaBuffer>* memHandles = nullptr;
        uint32_t memHandleNum = 0;
        CHK_RET(static_cast<HcclResult>(
            HcommMemGetAllMemHandles(endpointHandle_, ReinterpretAs<void**>(&memHandles), &memHandleNum)));
        HCCL_INFO("[%s::%s] Got memHandleNum[%u].", channelClassName_, __func__, memHandleNum);
        for (uint32_t i = 0; i < memHandleNum; ++i) {
            std::shared_ptr<Hccl::LocalRdmaRmaBuffer>& localRdmaBuffer = memHandles[i];
            CHK_SMART_PTR_NULL(localRdmaBuffer);
            Hccl::Buffer* buf = localRdmaBuffer->GetBuf();
            CHK_PTR_NULL(buf);
            HCCL_INFO(
                "[%s::%s] Got memHandle No.%u: addr[0x%llx], size[0x%llx], memType[%d], memInfo[%s].",
                channelClassName_, __func__, i, static_cast<unsigned long long>(localRdmaBuffer->GetAddr()),
                static_cast<unsigned long long>(localRdmaBuffer->GetSize()), static_cast<int>(buf->GetMemType()),
                buf->GetMemInfo().c_str());
            localRmaBuffers_.emplace_back(localRdmaBuffer.get());
        }
    } else {
        // 从 channelDesc 的 memHandle，获得 localRmaBuffers_
        HCCL_INFO("[%s::%s] exchangeAllMems == false. Get memHandles from channelDesc.", channelClassName_, __func__);
        CHK_PTR_NULL(channelDesc_.memHandles);
        for (uint32_t i = 0; i < channelDesc_.memHandleNum; ++i) {
            CHK_PTR_NULL(channelDesc_.memHandles[i]);
            auto* localRdmaBuffer = ReinterpretAs<Hccl::LocalRdmaRmaBuffer*>(channelDesc_.memHandles[i]);
            Hccl::Buffer* buf = localRdmaBuffer->GetBuf();
            CHK_PTR_NULL(buf);
            HCCL_INFO(
                "[%s::%s] Got memHandle No.%u: addr[0x%llx], size[0x%llx], memType[%d], memInfo[%s].",
                channelClassName_, __func__, i, static_cast<unsigned long long>(localRdmaBuffer->GetAddr()),
                static_cast<unsigned long long>(localRdmaBuffer->GetSize()), static_cast<int>(buf->GetMemType()),
                buf->GetMemInfo().c_str());
            localRmaBuffers_.emplace_back(localRdmaBuffer);
        }
    }
    bufferNum_ = localRmaBuffers_.size();
    HCCL_INFO("[AicpuTsRoceHostLocChannel::%s] buffer num [%u]", __func__, bufferNum_);
    return BuildNotifyValueBuffer();
}

HcclResult AicpuTsRoceHostLocChannel::GetNotifyNum(uint32_t* notifyNum) const
{
    CHK_PTR_NULL(notifyNum);
    *notifyNum = logicalNotifyNum_;
    return HCCL_SUCCESS;
}

HcclResult AicpuTsRoceHostLocChannel::GetBufferNum(uint32_t* bufferNum) const
{
    CHK_PTR_NULL(bufferNum);
    *bufferNum = bufferNum_;
    return HCCL_SUCCESS;
}

HcclResult AicpuTsRoceHostLocChannel::GetQpNum(uint32_t* qpNum) const
{
    CHK_PTR_NULL(qpNum);
    *qpNum = connNum_;
    return HCCL_SUCCESS;
}

HcclResult AicpuTsRoceHostLocChannel::GetRemoteMems(uint32_t* memNum, CommMem** remoteMem, char*** memInfos)
{
    return remote_.memCache.Get(rmtRmaBuffers_, memNum, remoteMem, memInfos);
}

// 当前AICPU和框架没有改为返回错误码形式，所有暂时使用该方法转换
ChannelStatus AicpuTsRoceHostLocChannel::GetStatus()
{
    if (channelStatus_ == ChannelStatus::SOCKET_TIMEOUT || channelStatus_ == ChannelStatus::FAILED) {
        return ChannelStatus::FAILED;
    }

    ChannelStatus status;
    HcclResult ret = GetStatus(status);
    if (ret != HCCL_SUCCESS && ret != HCCL_E_AGAIN) {
        HCCL_ERROR("[%s::%s] get status exception occurred, HcclResult=[%d]", channelClassName_, __func__, ret);
        channelStatus_ = ChannelStatus::FAILED;
        return ChannelStatus::FAILED;
    }
    return status;
}

HcclResult AicpuTsRoceHostLocChannel::GetStatus(ChannelStatus& status)
{
    switch (rdmaStatus_) {
        case RdmaStatus::INIT:
            // 检查socket状态
            CHK_RET(CheckSocketStatus());
            break;
        case RdmaStatus::SOCKET_OK:
            // 准备资源
            CHK_RET(CreateQp());
            rdmaStatus_ = RdmaStatus::QP_CREATED;
            break;
        case RdmaStatus::QP_CREATED: {
            // 发送交换数据（EAGAIN 表示数据未交换未完全，下次轮询重试）
            HcclResult exRet = ExchangeData();
            if (exRet == HCCL_E_AGAIN) {
                break;
            }
            CHK_RET(exRet);
            rdmaStatus_ = RdmaStatus::DATA_EXCHANGE;
            break;
        }
        case RdmaStatus::DATA_EXCHANGE:
            CHK_RET(ModifyQp());
            rdmaStatus_ = RdmaStatus::QP_MODIFIED;
            [[fallthrough]];
        case RdmaStatus::QP_MODIFIED:
        default:
            rdmaStatus_ = RdmaStatus::CONN_OK;
            channelStatus_ = ChannelStatus::READY;
    }

    status = channelStatus_;
    return ProcessStatus();
}

HcclResult AicpuTsRoceHostLocChannel::Clean() { return HCCL_SUCCESS; }

HcclResult AicpuTsRoceHostLocChannel::Resume()
{
    channelStatus_ = ChannelStatus::INIT;
    return HCCL_SUCCESS;
}

HcclResult AicpuTsRoceHostLocChannel::ProcessStatus()
{
    switch (channelStatus_) {
        case ChannelStatus::READY:
            return HCCL_SUCCESS;
        case ChannelStatus::SOCKET_TIMEOUT:
            HCCL_ERROR("[%s::%s] get socket timeout", channelClassName_, __func__);
            return HCCL_E_ROCE_CONNECT;
        default:
            return HCCL_E_AGAIN;
    }
}

std::string AicpuTsRoceHostLocChannel::Describe() const
{
    std::string msg = "AicpuTsRoceHostLocChannel{";
    msg += Hccl::StringFormat("notifyNum:%u, localNotifies:[", local_.notifyNum);
    for (auto& notify : local_.notifies) {
        msg += notify->Describe();
        msg += ", ";
    }
    msg += "]";
    msg += Hccl::StringFormat(", bufferNum:%u, localRmaBuffers:[", bufferNum_);
    for (auto& buf : localRmaBuffers_) {
        msg += buf->Describe();
        msg += ", ";
    }
    msg += "]";
    msg += Hccl::StringFormat(", connNum:%u, connections:[", connNum_);
    for (auto& conn : connections_) {
        msg += conn->Describe();
        msg += ", ";
    }
    msg += "]";
    msg += Hccl::StringFormat(", rdmaHandle:%p, %s, ", local_.rdmaHandle, channelStatus_.Describe().c_str());
    if (local_.socket != nullptr) {
        msg += local_.socket->Describe();
    }
    msg += "}";
    return msg;
}

HcclResult AicpuTsRoceHostLocChannel::H2DResPack(std::vector<char>& buffer) const
{
    CHK_RET(PackOpData(buffer));
    HCCL_INFO(
        "[%s::%s] Pack Buffer data[%p], Pack Buffer size[%zu].", channelClassName_, __func__, buffer.data(),
        buffer.size());
    return HCCL_SUCCESS;
}

HcclResult AicpuTsRoceHostLocChannel::Serialize(std::shared_ptr<hccl::DeviceMem>& out)
{
    out.reset();
    CHK_PRT_RET(
        channelStatus_ != ChannelStatus::READY,
        HCCL_ERROR("[%s::%s] channel not ready, status[%d]", channelClassName_, __func__, channelStatus_),
        HCCL_E_INTERNAL);

    std::vector<char> hostBuffer;
    CHK_RET(H2DResPack(hostBuffer));

    u64 totalBytes = static_cast<u64>(hostBuffer.size());
    CHK_PRT_RET(
        totalBytes == 0, HCCL_ERROR("[%s::%s] serialized buffer is empty", channelClassName_, __func__),
        HCCL_E_INTERNAL);

    hccl::DeviceMem devMem;
    EXCEPTION_CATCH(devMem = hccl::DeviceMem::alloc(totalBytes), return HCCL_E_PTR);

    CHK_RET(Hccl::HrtMemcpy(
        devMem.ptr(), totalBytes, hostBuffer.data(), totalBytes, Hccl::tagRtMemcpyKind::RT_MEMCPY_HOST_TO_DEVICE));

    out = std::make_shared<hccl::DeviceMem>(std::move(devMem));

    HCCL_INFO("[%s::%s] serialize success, size[%llu]", channelClassName_, __func__, totalBytes);
    return HCCL_SUCCESS;
}

HcclResult AicpuTsRoceHostLocChannel::BuildNotifyValueBuffer()
{
    Hccl::DevType devType = Hccl::DevType::INVALID;
    CHK_RET(Hccl::HrtGetDeviceType(devType));
    Hccl::DevCapability::GetInstance().Init(devType);
    u32 notifysize = Hccl::DevCapability::GetInstance().GetNotifySize();
    EXCEPTION_CATCH((notifyValueMem_ = std::make_shared<Hccl::DevBuffer>(notifysize)), return HCCL_E_PTR);
    HCCL_DEBUG(
        "[AicpuTsRoceHostLocChannel::%s] create notify value buffer[%p], size[%u]", __func__, notifyValueMem_.get(),
        notifyValueMem_->GetSize());
    u64 notifyValue = 1; // notify值写1表示record
    CHK_RET(Hccl::HrtMemcpy(
        ReinterpretAs<void*>(notifyValueMem_->GetAddr()), notifyValueMem_->GetSize(), &notifyValue, notifysize,
        Hccl::tagRtMemcpyKind::RT_MEMCPY_HOST_TO_DEVICE));
    EXCEPTION_CATCH(
        (notifyValueBuffer_ = std::make_unique<Hccl::LocalRdmaRmaBuffer>(notifyValueMem_, local_.rdmaHandle)),
        return HCCL_E_PTR);
    HCCL_INFO("[AicpuTsRoceHostLocChannel::%s] build notify value buffer success.", __func__);
    return HCCL_SUCCESS;
}

HcclResult AicpuTsRoceHostLocChannel::CheckSocketStatus()
{
    CHK_PTR_NULL(local_.socket);
    EXCEPTION_HANDLE_BEGIN
    Hccl::SocketStatus socketStatus = local_.socket->GetAsyncStatus(); // 非阻塞查询，避免串行遍历链路时逐条阻塞
    HCCL_DEBUG("[%s::%s] socket status = %s", channelClassName_, __func__, socketStatus.Describe().c_str());
    if (socketStatus == Hccl::SocketStatus::OK) {
        rdmaStatus_ = RdmaStatus::SOCKET_OK;
        channelStatus_ = ChannelStatus::SOCKET_OK;
    } else if (socketStatus == Hccl::SocketStatus::TIMEOUT) {
        channelStatus_ = ChannelStatus::SOCKET_TIMEOUT;
    }
    EXCEPTION_HANDLE_END
    return HCCL_SUCCESS;
}

// 准备资源（创建QP）
HcclResult AicpuTsRoceHostLocChannel::CreateQp()
{
    for (auto& conn : connections_) {
        CHK_PTR_NULL(conn);
        HcclResult ret = conn->CreateQp();
        if (ret == HCCL_E_AGAIN) {
            return HCCL_SUCCESS;
        }
        if (ret != HCCL_SUCCESS) {
            return ret;
        }
    }
    HCCL_INFO("[AicpuTsRoceHostLocChannel::%s] all connections resources connected.", __func__);
    return HCCL_SUCCESS;
}

// 数据交换
HcclResult AicpuTsRoceHostLocChannel::ExchangeData()
{
    HCCL_INFO(
        "[AicpuTsRoceHostLocChannel::%s] Start to SendExchangeData, notifyNum=%u, bufferNum=%u, connNum=%u", __func__,
        local_.notifyNum, bufferNum_, connNum_);

    // 交换数据字节流打包
    auto packFn = [this, func = __func__](Hccl::BinaryStream& binaryStream) -> HcclResult {
        NotifyVecPack(binaryStream);
        CHK_RET(BufferVecPack(binaryStream), func);
        CHK_RET(ConnVecPack(binaryStream), func);
        return HCCL_SUCCESS;
    };
    // 交换数据字节流解包
    auto unpackFn = [this, func = __func__](Hccl::BinaryStream& recvBinStream) -> HcclResult {
        CHK_RET(NotifyVecUnpack(recvBinStream), func);
        CHK_RET(RmtBufferVecUnpackProc(recvBinStream), func);
        CHK_RET(ConnVecUnpackProc(recvBinStream), func);
        return HCCL_SUCCESS;
    };
    CHK_RET(exchangeTransfer_.StepExchange(local_.socket, packFn, unpackFn));

    HCCL_INFO("[AicpuTsRoceHostLocChannel::%s] Unpack exchange Data success. ", __func__);
    return HCCL_SUCCESS;
}

HcclResult AicpuTsRoceHostLocChannel::ModifyQp()
{
    for (size_t i = 0; i < connections_.size(); ++i) {
        CHK_PTR_NULL(connections_[i]);
        CHK_RET(connections_[i]->ParseRmtExchangeDto(rmtConnDtos_[i]));
        HcclResult ret = connections_[i]->ModifyQp();
        if (ret == HCCL_E_AGAIN) {
            return HCCL_SUCCESS;
        }
        if (ret != HCCL_SUCCESS) {
            return ret;
        }
    }
    HCCL_INFO("[AicpuTsRoceHostLocChannel::%s] all connections resources modify success.", __func__);
    return HCCL_SUCCESS;
}

void AicpuTsRoceHostLocChannel::NotifyVecPack(Hccl::BinaryStream& binaryStream)
{
    binaryStream << local_.notifyNum;
    HCCL_INFO("[%s::%s] start pack notifyVec", channelClassName_, __func__);
    u32 pos = 0;
    for (auto& it : local_.notifies) {
        binaryStream << pos;
        std::unique_ptr<Hccl::Serializable> dto = it->GetExchangeDto();
        dto->Serialize(binaryStream);
        HCCL_INFO("[%s::%s] pack notify pos=%u, dto %s", channelClassName_, __func__, pos, dto->Describe().c_str());
        pos++;
    }
}

HcclResult AicpuTsRoceHostLocChannel::BufferVecPack(Hccl::BinaryStream& binaryStream)
{
    binaryStream << bufferNum_;
    HCCL_INFO("[AicpuTsRoceHostLocChannel::%s] start to pack RmaBuffers", __func__);
    u32 pos = 0;
    for (auto& it : localRmaBuffers_) {
        binaryStream << pos;
        if (it != nullptr) { // 非空的buffer，从buffer中获取 dto
            std::unique_ptr<Hccl::Serializable> dto = it->GetExchangeDto();
            dto->Serialize(binaryStream);
            HCCL_INFO("[%s::%s] pack buffer pos=%u dto %s", channelClassName_, __func__, pos, dto->Describe().c_str());
        } else { // 空的buffer，dto所有字段为0(size=0)
            Hccl::ExchangeRdmaBufferDto exchangeDto;
            exchangeDto.Serialize(binaryStream);
            HCCL_INFO(
                "[%s::%s] pack buffer pos=%u, dto is null %s", channelClassName_, __func__, pos,
                exchangeDto.Describe().c_str());
        }
        pos++;
    }
    HCCL_INFO("[AicpuTsRoceHostLocChannel::%s] pack RmaBuffers finish", __func__);
    return HCCL_SUCCESS;
}

HcclResult AicpuTsRoceHostLocChannel::ConnVecPack(Hccl::BinaryStream& binaryStream)
{
    binaryStream << connNum_;
    HCCL_INFO("[AicpuTsRoceHostLocChannel::%s] start to pack connections", __func__);
    u32 pos = 0;
    for (auto& it : connections_) {
        binaryStream << pos;
        std::unique_ptr<Hccl::Serializable> dto = nullptr;
        CHK_RET(it->GetExchangeDto(dto));
        dto->Serialize(binaryStream);
        HCCL_INFO("[%s::%s] pack connection pos=%u, dto %s", channelClassName_, __func__, pos, dto->Describe().c_str());
        pos++;
    }
    HCCL_INFO("[AicpuTsRoceHostLocChannel::%s] pack connections finish", __func__);
    return HCCL_SUCCESS;
}

HcclResult AicpuTsRoceHostLocChannel::NotifyVecUnpack(Hccl::BinaryStream& binaryStream)
{
    uint32_t notifySize = 0;
    binaryStream >> notifySize;
    if (notifySize != local_.notifyNum) {
        HCCL_ERROR(
            "[%s::%s] rmtNum=%u is not equal to localNum=%u", channelClassName_, __func__, notifySize,
            local_.notifyNum);
        return HCCL_E_ROCE_CONNECT;
    }
    remoteNotifies_.clear();
    u32 pos = 0;
    for (pos = 0; pos < notifySize; pos++) {
        binaryStream >> pos;
        Hccl::ExchangeRdmaBufferDto dto;
        dto.Deserialize(binaryStream);
        HCCL_INFO("[%s::%s] unpack pos=%u, dto %s", channelClassName_, __func__, pos, dto.Describe().c_str());
        remoteNotifies_.push_back(std::make_unique<Hccl::RemoteRdmaRmaBuffer>(local_.rdmaHandle, dto));
        HCCL_INFO(
            "[%s::%s] unpack notify pos=%u, rmtRmaBuffer=%s", channelClassName_, __func__, pos,
            remoteNotifies_.back()->Describe().c_str());
    }
    return HCCL_SUCCESS;
}

HcclResult AicpuTsRoceHostLocChannel::RmtBufferVecUnpackProc(Hccl::BinaryStream& binaryStream)
{
    u32 rmtNum;
    binaryStream >> rmtNum;

    HCCL_INFO("[AicpuTsRoceHostLocChannel::%s] bufferNum_=%u, rmtNum=%u", __func__, bufferNum_, rmtNum);

    // 对端声明的buffer数量不可信，超过上限时拒绝，防止直接resize导致超大内存申请
    CHK_PRT_RET(
        rmtNum > MAX_BUFFER_NUM,
        HCCL_ERROR("[AicpuTsRoceHostLocChannel::%s] rmtNum[%u] exceeds maxNum[%u]", __func__, rmtNum, MAX_BUFFER_NUM),
        HCCL_E_PARA);

    rmtRmaBuffers_.resize(rmtNum);
    for (u32 i = 0; i < rmtNum; i++) {
        u32 pos;
        binaryStream >> pos;
        if (pos >= rmtNum) {
            HCCL_ERROR("[AicpuTsRoceHostLocChannel::%s] pos=%u out of range (rmtNum=%u)", __func__, pos, rmtNum);
            return HCCL_E_INTERNAL;
        }
        Hccl::ExchangeRdmaBufferDto dto;
        dto.Deserialize(binaryStream);

        HCCL_INFO("[AicpuTsRoceHostLocChannel::%s] pos=%u, dto %s", __func__, pos, dto.Describe().c_str());
        EXCEPTION_CATCH(
            rmtRmaBuffers_[pos] = std::make_unique<Hccl::RemoteRdmaRmaBuffer>(local_.rdmaHandle, dto),
            HCCL_ERROR(
                "[AicpuTsRoceHostLocChannel::%s] make_unique<Hccl::RemoteRdmaRmaBuffer> throws an exception!",
                __func__);
            return HCCL_E_INTERNAL);
        HCCL_INFO(
            "[AicpuTsRoceHostLocChannel::%s] pos=%u, rmtRmaBuffer=%s", __func__, pos,
            rmtRmaBuffers_[pos]->Describe().c_str());
    }

    return HCCL_SUCCESS;
}

HcclResult AicpuTsRoceHostLocChannel::ConnVecUnpackProc(Hccl::BinaryStream& binaryStream)
{
    u32 rmtConnNum;
    binaryStream >> rmtConnNum;
    HCCL_INFO(
        "[%s::%s] start unpack conn, connNum=%u, rmtConnNum=%u", channelClassName_, __func__, connNum_, rmtConnNum);
    if (connNum_ != rmtConnNum) {
        HCCL_ERROR(
            "[%s::%s] connNum=%u is not equal to rmtConnNum=%u", channelClassName_, __func__, connNum_, rmtConnNum);
        channelStatus_ = ChannelStatus::FAILED;
        return HCCL_E_ROCE_CONNECT;
    }

    rmtConnDtos_.resize(rmtConnNum);
    for (u32 i = 0; i < rmtConnNum; i++) {
        u32 pos;
        binaryStream >> pos;
        rmtConnDtos_[i].Deserialize(binaryStream);
    }
    return HCCL_SUCCESS;
}

std::vector<char> AicpuTsRoceHostLocChannel::GetLocalNotifyUniqueIds() const
{
    HCCL_DEBUG("[%s::%s] start packing local notify uniqueIds", channelClassName_, __func__);
    std::vector<char> result(0);
    for (auto& it : local_.notifies) {
        HCCL_INFO(
            "[%s::%s] AicpuTsRoceHostLocChannel local notify %s", channelClassName_, __func__, it->Describe().c_str());
        auto uniqueId = it->GetUniqueId();
        result.insert(result.end(), uniqueId.begin(), uniqueId.end());
    }
    return result;
}

std::vector<char> AicpuTsRoceHostLocChannel::GetRemoteNotifyUniqueIds() const
{
    HCCL_DEBUG("[%s::%s] start packing remote notify uniqueIds", channelClassName_, __func__);
    std::vector<char> result(0);
    Hccl::BinaryStream binaryStream;
    for (auto& it : remoteNotifies_) {
        auto uniqueId = GetSingleRmaBufferUniqueId(static_cast<uint64_t>(it->GetAddr()), it->GetSize(), it->GetRkey());
        HCCL_INFO(
            "[%s::%s] AicpuTsRoceHostLocChannel remote notify %s", channelClassName_, __func__, it->Describe().c_str());
        result.insert(result.end(), uniqueId.begin(), uniqueId.end());
    }
    binaryStream.Dump(result);
    return result;
}

std::vector<char> AicpuTsRoceHostLocChannel::GetLocBufferUniqueIds() const
{
    HCCL_DEBUG("[%s::%s] start packing local buffer uniqueIds", channelClassName_, __func__);
    std::vector<char> result(0);
    for (auto& it : localRmaBuffers_) {
        std::vector<char> uniqueId;
        if (it != nullptr) {
            uniqueId = GetSingleRmaBufferUniqueId(static_cast<uint64_t>(it->GetAddr()), it->GetSize(), it->GetLkey());
            HCCL_INFO(
                "[%s::%s] AicpuTsRoceHostLocChannel::GetLocBufferUniqueIds, %s", channelClassName_, __func__,
                it->Describe().c_str());
        } else {
            uniqueId = GetSingleRmaBufferUniqueId(0, 0, 0); // 填充一个空的buffer
            HCCL_INFO(
                "[%s::%s] AicpuTsRoceHostLocChannel::GetLocBufferUniqueIds, null buffer", channelClassName_, __func__);
        }
        result.insert(result.end(), uniqueId.begin(), uniqueId.end());
    }
    return result;
}

std::vector<char> AicpuTsRoceHostLocChannel::GetRmtBufferUniqueIds() const
{
    HCCL_DEBUG("[%s::%s] start packing remote buffer uniqueIds", channelClassName_, __func__);
    std::vector<char> result(0);
    for (auto& it : rmtRmaBuffers_) {
        std::vector<char> uniqueId;
        if (it != nullptr) {
            uniqueId = GetSingleRmaBufferUniqueId(static_cast<uint64_t>(it->GetAddr()), it->GetSize(), it->GetRkey());
            HCCL_INFO(
                "[%s::%s] AicpuTsRoceHostLocChannel::GetRmtBufferUniqueIds, %s", channelClassName_, __func__,
                it->Describe().c_str());
        } else {
            uniqueId = GetSingleRmaBufferUniqueId(0, 0, 0); // 填充一个空的buffer
            HCCL_INFO(
                "[%s::%s] AicpuTsRoceHostLocChannel::GetRmtBufferUniqueIds, null buffer", channelClassName_, __func__);
        }
        result.insert(result.end(), uniqueId.begin(), uniqueId.end());
    }
    return result;
}

std::vector<char> AicpuTsRoceHostLocChannel::GetNotifyValueBufferUniqueIds() const
{
    HCCL_DEBUG("[%s::%s] start packing notify value buffer uniqueIds", channelClassName_, __func__);
    auto uniqueId = GetSingleRmaBufferUniqueId(
        static_cast<uint64_t>(notifyValueBuffer_->GetAddr()), notifyValueBuffer_->GetSize(),
        notifyValueBuffer_->GetLkey());
    HCCL_INFO(
        "[%s::%s] AicpuTsRoceHostLocChannel notify value buffer %s", channelClassName_, __func__,
        notifyValueBuffer_->Describe().c_str());
    return uniqueId;
}

std::vector<char> AicpuTsRoceHostLocChannel::GetSingleRmaBufferUniqueId(u64 addr, u64 size, u32 key) const
{
    Hccl::BinaryStream binaryStream;
    binaryStream << addr;
    binaryStream << size;
    binaryStream << key;
    std::vector<char> result;
    binaryStream.Dump(result);
    return result;
}

std::vector<char> AicpuTsRoceHostLocChannel::GetConnUniqueIds() const
{
    HCCL_DEBUG("[%s::%s] start packing all conn uniqueIds", channelClassName_, __func__);
    std::vector<char> result(0);
    for (auto& it : connections_) {
        HCCL_INFO("[%s::%s] AicpuTsRoceHostLocChannel %s", channelClassName_, __func__, it->Describe().c_str());
        auto uniqueId = it->GetUniqueId();
        result.insert(result.end(), uniqueId.begin(), uniqueId.end());
    }
    return result;
}

std::vector<char> AicpuTsRoceHostLocChannel::GetUniqueId() const
{
    if (channelStatus_ != ChannelStatus::READY) {
        HCCL_ERROR(
            "[AicpuTsRoceHostLocChannel::%s] channel status[%d] is not ready[%d], please check.", __func__,
            channelStatus_, ChannelStatus::READY);
    }
    u32 type = static_cast<u32>(Hccl::TransportType::ROCE);
    Hccl::BinaryStream binaryStream;
    binaryStream << type;
    binaryStream << local_.notifyNum;
    binaryStream << bufferNum_;
    binaryStream << connNum_;

    binaryStream << channelDesc_.roceAttr.qpThreshold;

    auto locNotifyUniqueIds = GetLocalNotifyUniqueIds();
    binaryStream << locNotifyUniqueIds;

    auto rmtNotifyUniqueIds = GetRemoteNotifyUniqueIds();
    binaryStream << rmtNotifyUniqueIds;

    auto notifyValueBufferUniqueIds = GetNotifyValueBufferUniqueIds();
    binaryStream << notifyValueBufferUniqueIds;

    auto locBufferUniqueIds = GetLocBufferUniqueIds();
    binaryStream << locBufferUniqueIds;

    auto rmtBufferUniqueIds = GetRmtBufferUniqueIds();
    binaryStream << rmtBufferUniqueIds;

    auto connUniqueIds = GetConnUniqueIds();
    binaryStream << connUniqueIds;

    std::vector<char> result;
    binaryStream.Dump(result);
    return result;
}

HcclResult AicpuTsRoceHostLocChannel::PackOpData(std::vector<char>& data) const
{
    std::vector<Hccl::ModuleData> dataVec;
    dataVec.resize(Hccl::AicpuResMgrType::__COUNT__);

    Hccl::AicpuResMgrType resType = Hccl::AicpuResMgrType::STREAM;
    CHK_RET(SetModuleDataName(dataVec[resType], "AicpuTsRoceHostLocChannel"));

    std::vector<char> result;
    Hccl::BinaryStream binaryStream;
    binaryStream << GetUniqueId();

    binaryStream.Dump(result);

    dataVec[resType].data = result;

    Hccl::AicpuResPackageHelper helper;
    data = helper.GetPackedData(dataVec);

    return HCCL_SUCCESS;
}

} // namespace hcomm
