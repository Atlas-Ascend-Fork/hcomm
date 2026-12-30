/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "common/cast_utils_pub.h"
#include "host_cpu_roce_channel.h"
#include "ibv_ext_post_send_abi.h"
#include "cpu_thread/cpu_abort_flag.h"
#include "endpoint.h"
#include "dpu_notify/dpu_notify_manager.h"
#include "base_comm_node_accessors.h"
#include "hcomm_res.h"
#include "hcomm_c_adpt.h"
#include "exception_handler.h"
#include "cpu_roce_endpoint.h"
#include "adapter_error_manager_pub.h"
#include "../../sockets/socket_mgr.h"
#include "common/hccl_log_keywords_pub.h"

// Orion
#include "log.h"
#include "orion_adapter_hccp.h"
#include "orion_adpt_utils.h"
#include "exchange_rdma_buffer_dto.h"
#include "rdma_handle_manager.h"
#include "exchange_rdma_conn_dto.h"
#include "sal.h"
#include "adapter_hccp.h"
#include "binary_stream.h"
#include "../../../../../legacy/ascend910/platform/resource/notify/notify_pool_impl.h"
#include "../../../../../base_comm/resources/hccp/inc/network/hccp_common.h"
#include "dfx/prof_utils_pub.h"
#include "user_remote_mem_getter.h"
#include "env_config/env_config_v2.h"
#include "hccl_dl.h"

namespace hcomm {
constexpr u32 MEM_BLOCK_SIZE = 128;
constexpr u32 SEND_RQE_COUNT = 16;
constexpr u32 DEFAULT_NOTIFY_WAIT_TIMEOUT_S = 30; // NotifyWait超时默认值（单位：秒）

namespace {
    // notify record 的 immediate 编码：低 24bit 为 notify 偏移，bit24 置位表示 record 语义
    constexpr uint32_t WRITE_NOTIFY_OFFSET_MASK = 0xffffff;
    constexpr uint32_t WRITE_NOTIFY_VALUE_RECORD = 0x1000000;

    // reduce 数据类型/操作映射非法值
    constexpr uint8_t REDUCE_MAPPING_INVALID = 0xFF;
    // wqe overflow 后单次 poll 的 CQE 数
    constexpr uint32_t WQE_OVERFLOW_POLL_CQE_NUM = 32;

// 以下 inline-reduce 的 opcode 宏取自 RoCE 驱动 ULD 接口 ibv_ext_post_send。
// 扩展属性结构体与函数指针类型统一由 ibv_ext_post_send_abi.h 定义，并含 sizeof 静态断言。
#define ROCE_WR_OVERLAY_INLINE_REDUCE_OP 1
#define ROCE_WR_OPCODE_OVERLAY_OFFSET 8
#define ROCE_WR_OPCODE_OVERLAY_SET(overlay_op) ((overlay_op) << ROCE_WR_OPCODE_OVERLAY_OFFSET)

#define ROCE_WR_INLINE_REDUCE_OVER_WRITE \
    (ROCE_WR_OPCODE_OVERLAY_SET(ROCE_WR_OVERLAY_INLINE_REDUCE_OP) | static_cast<int>(IBV_WR_RDMA_WRITE))
#define ROCE_WR_INLINE_REDUCE_OVER_WRITE_WITH_IMM \
    (ROCE_WR_OPCODE_OVERLAY_SET(ROCE_WR_OVERLAY_INLINE_REDUCE_OP) | static_cast<int>(IBV_WR_RDMA_WRITE_WITH_IMM))

    using IbvExtPostSendFunc = ibvExtPostSend::PostSendFunc;

    // RoCE 驱动 ULD 扩展库，需先 dlopen 再 dlsym 取扩展接口符号，
    // 避免对驱动库产生链接期硬依赖（加载方式与 dl_ibverbs_function.c 的 RsOpenHrnSo 保持一致）。
    constexpr const char* IBV_EXTEND_LIB_NAME = "libhrn5.so";

    // 懒加载 RoCE 驱动扩展接口 ibv_ext_post_send，进程内仅加载一次。
    // 本函数在逐 WR 下发路径上被高频调用，日志只在首次加载时打一次，避免热路径刷屏
    IbvExtPostSendFunc GetIbvExtPostSendFunc()
    {
        static IbvExtPostSendFunc extPostSend = []() -> IbvExtPostSendFunc {
            void* handle = HcclDlopen(IBV_EXTEND_LIB_NAME, RTLD_NOW | RTLD_GLOBAL);
            if (handle == nullptr) {
                HCCL_WARNING(
                    "[HostCpuRoceChannel] HcclDlopen[%s] doesn't exist, inline-reduce is unavailable.",
                    IBV_EXTEND_LIB_NAME);
                return nullptr;
            }

            void* symbol = HcclDlsym(handle, "ibv_ext_post_send");
            if (symbol == nullptr) {
                HCCL_ERROR("[HostCpuRoceChannel] HcclDlsym[ibv_ext_post_send] is null.");
                (void)HcclDlclose(handle);
                return nullptr;
            }
            HCCL_INFO("[HostCpuRoceChannel] ibv_ext_post_send is available.");
            return ReinterpretAs<IbvExtPostSendFunc>(symbol);
        }();
        return extPostSend;
    }

    // HcclDataType -> 硬件 reduce 数据类型映射表（对齐 RDMA_REDUCE_DATA_TYPE_TABLE）
    constexpr std::pair<HcclDataType, uint8_t> REDUCE_DATA_TYPE_TABLE[] = {
        {HCCL_DATA_TYPE_INT8, 0}, {HCCL_DATA_TYPE_INT16, 1}, {HCCL_DATA_TYPE_INT32, 2},
        {HCCL_DATA_TYPE_FP16, 6}, {HCCL_DATA_TYPE_FP32, 7},  {HCCL_DATA_TYPE_BFP16, 8},
    };

    uint8_t MapReduceDataType(HcclDataType dataType)
    {
        for (const auto& entry : REDUCE_DATA_TYPE_TABLE) {
            if (entry.first == dataType) {
                return entry.second;
            }
        }
        return REDUCE_MAPPING_INVALID;
    }

    // HcclReduceOp -> 硬件 reduce 操作映射表。
    // 本表为 Ascend950 DPU 硬件的 reduce op 编码：MAX=0x8/MIN=0x9/SUM=0xA，已与驱动侧确认。
    // 注意与 legacy 侧 RDMA_REDUCE_OP_TYPE_TABLE（MAX=0/MIN=1/SUM=2，见
    // src/legacy/ascend910/platform/resource/transport/host/transport_ibverbs_pub.h）不一致：
    // 两代硬件编码不同，虽同经 ibv_ext_post_send 的 ext_attr.reduce_op 下发，但不可直接复用。
    constexpr std::pair<HcclReduceOp, uint8_t> REDUCE_OP_TYPE_TABLE[] = {
        {HCCL_REDUCE_SUM, 0xA},
        {HCCL_REDUCE_MAX, 0x8},
        {HCCL_REDUCE_MIN, 0x9},
    };

    uint8_t MapReduceOpType(HcclReduceOp reduceOp)
    {
        for (const auto& entry : REDUCE_OP_TYPE_TABLE) {
            if (entry.first == reduceOp) {
                return entry.second;
            }
        }
        return REDUCE_MAPPING_INVALID;
    }

    // 硬件 reduce 数据类型 -> 元素字节数映射表，用于按元素对齐切分传输，避免跨 WR 撕裂元素
    constexpr std::pair<uint8_t, uint32_t> REDUCE_ELEM_SIZE_TABLE[] = {
        {0, 1}, // INT8
        {1, 2}, // INT16
        {2, 4}, // INT32
        {6, 2}, // FP16
        {7, 4}, // FP32
        {8, 2}, // BF16
    };

    uint32_t GetReduceElemSize(uint8_t mappedReduceType)
    {
        for (const auto& entry : REDUCE_ELEM_SIZE_TABLE) {
            if (entry.first == mappedReduceType) {
                return entry.second;
            }
        }
        return 0;
    }

    // 整型上取整除法 ceil(dividend / divisor)，divisor 必须非 0
    constexpr uint64_t DivCeil(uint64_t dividend, uint64_t divisor)
    {
        return dividend / divisor + (dividend % divisor != 0 ? 1 : 0);
    }
} // namespace

HostCpuRoceChannel::HostCpuRoceChannel(EndpointHandle endpointHandle, HcommChannelDesc channelDesc, CommEngine engine)
    : Channel(endpointHandle, channelDesc, engine, HcommChannelKind::CPU_ROCE, "HostCpuRoceChannel")
{}

HostCpuRoceChannel::~HostCpuRoceChannel()
{
    HcclResult ret;

    if (isHybridMode_ && connections_.size() != 0) {
        auto qpInfo = connections_[0]->GetQpInfo();
        struct MrInfoT mrInfo = {};

        for (uint32_t i = 0; i < hccl::MEM_TYPE_RESERVED; i++) {
            if (localMemMsg_[i].addr == nullptr) {
                continue;
            }

            mrInfo.addr = localMemMsg_[i].addr;
            ret = HrtRaMrDereg(qpInfo.qpHandle, &mrInfo);
            if (ret != HCCL_SUCCESS) {
                HCCL_ERROR(
                    "[%s::%s] Dereg mem, ret=%d, type=%d, addr:%p, lkey:%d, size:%llu, access:%d", channelClassName_,
                    __func__, ret, i, mrInfo.addr, mrInfo.lkey, mrInfo.size, mrInfo.access);
            } else {
                HCCL_INFO(
                    "[%s::%s] Dereg mem, type=%d, addr:%p, lkey:%d, size:%llu, access:%d", channelClassName_, __func__,
                    i, mrInfo.addr, mrInfo.lkey, mrInfo.size, mrInfo.access);
            }

            if (localMemMsg_[i].notifyId != INVALID_DPU_NOTIFY_ID) {
                delete[] (int8_t*)localMemMsg_[i].addr;
            }
            localMemMsg_[i].addr = nullptr;
        }
    }

    ret = GetDpuNotifyManager().FreeNotifyIds(local_.notifyNum, localDpuNotifyIds_);
    if (ret != HCCL_SUCCESS) {
        HCCL_ERROR("[%s::%s] exception occurred, HcclResult=[%d]", channelClassName_, __func__, ret);
    }
}

HcclResult HostCpuRoceChannel::ParseInputParam()
{
    CHK_RET(Channel::ParseInputParam());

    if (channelDesc_.exchangeAllMems) { // true for HIXL, false for HCCL
        // 3. Get memHandles from endpoint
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
        // 3. 从 channelDesc 的 memHandle，获得 bufs_
        // 记账约定：收集的句柄须已经 CpuRoceEndpoint::RecordLocalMemHandle 记入本实例账本（仓内 HCCL 路径
        // 由 MyRank::BatchCreateChannels 保证：HcommMemReg 记账后的 tag 解析句柄覆盖 channelDesc_.memHandles，
        // 且 channel 绑定同一 epHandle），否则后续 FindLocalBuffer 查账将 NOT_FOUND（跨实例隔离为设计语义）。
        HCCL_INFO("[%s::%s] exchangeAllMems == false. Get memHandles from channelDesc.", channelClassName_, __func__);
        CHK_PTR_NULL(channelDesc_.memHandles);
        for (uint32_t i = 0; i < channelDesc_.memHandleNum; ++i) {
            CHK_PTR_NULL(channelDesc_.memHandles[i]);
            auto* localRdmaBuffer = static_cast<Hccl::LocalRdmaRmaBuffer*>(channelDesc_.memHandles[i]);
            localRmaBuffers_.emplace_back(localRdmaBuffer);
        }
        CHK_RET(GetConfigMgr().GetRocePortBindingConfig().Get(local_.devicePhyId, netPorts_, busPorts_));
    }

    auto* localCpuRoceEpPtr = dynamic_cast<CpuRoceEndpoint*>(local_.epPtr);
    if (localCpuRoceEpPtr == nullptr) {
        HCCL_ERROR("[%s::%s] endpointHandle_ is not CpuRoceEndpoint.", channelClassName_, __func__);
        return HCCL_E_INTERNAL;
    }
    CpuRoceEndpoint::Capabilities caps{};
    CHK_RET(localCpuRoceEpPtr->GetCapabilities(caps));
    maxMsgSize_ = caps.maxMsgSize;
    lbMax_ = caps.lbMax;
    CHK_PRT_RET(
        maxMsgSize_ == 0,
        HCCL_ERROR("[%s::%s] invalid max transfer size, maxMsgSize_[%llu].", channelClassName_, __func__, maxMsgSize_),
        HCCL_E_PARA);
    HCCL_INFO("[%s::%s] maxMsgSize_[0x%llx].", channelClassName_, __func__, maxMsgSize_);

    return HCCL_SUCCESS;
}

HcclResult HostCpuRoceChannel::DecideSocketRole()
{
    local_.isSocketServer = channelDesc_.exchangeAllMems && (channelDesc_.role != HCOMM_SOCKET_ROLE_CLIENT);
    return HCCL_SUCCESS;
}

HcclResult HostCpuRoceChannel::StartListen()
{
    CHK_RET(Channel::StartListen());
    return HCCL_SUCCESS;
}

HcclResult HostCpuRoceChannel::BuildSocket()
{
    CHK_RET(Channel::BuildSocket());
    return HCCL_SUCCESS;
}

HostRdmaConnection::RoceAttr HostCpuRoceChannel::BuildRoceAttrFromDesc() const
{
    HostRdmaConnection::RoceAttr roceAttr;
    roceAttr.queueNum = channelDesc_.roceAttr.queueNum;
    roceAttr.sl = channelDesc_.roceAttr.sl;
    roceAttr.tc = channelDesc_.roceAttr.tc;
    roceAttr.retryCnt = channelDesc_.roceAttr.retryCnt;
    roceAttr.retryInterval = channelDesc_.roceAttr.retryInterval;
    // INVALID_UINT归一为0，底层以0表示使用默认深度
    roceAttr.sqDepth = (channelDesc_.roceAttr.sqDepth == INVALID_UINT) ? 0 : channelDesc_.roceAttr.sqDepth;
    roceAttr.scqDepth = (channelDesc_.roceAttr.scqDepth == INVALID_UINT) ? 0 : channelDesc_.roceAttr.scqDepth;
    return roceAttr;
}

HcclResult HostCpuRoceChannel::BuildConnection()
{
    CHK_RET(Channel::BuildConnection());
    u32 loopTimes = 0;
    if (lbMax_ > 0 && channelDesc_.roceAttr.queueNum == 1) { // 1825场景且默认qp数量
        loopTimes = lbMax_;
    } else {
        loopTimes = channelDesc_.roceAttr.queueNum;
    }
    CHK_RET(CheckRoceBusPorts(busPorts_, loopTimes, lbMax_));
    if (channelDesc_.roceAttr.srcPortList != nullptr) {
        local_.srcPortBuf_.assign(channelDesc_.roceAttr.srcPortList, channelDesc_.roceAttr.srcPortList + loopTimes);
        channelDesc_.roceAttr.srcPortList = local_.srcPortBuf_.data();
    }
    HostRdmaConnection::RoceAttr roceAttr = BuildRoceAttrFromDesc();
    for (u32 i = 0; i < loopTimes; i++) {
        std::unique_ptr<HostRdmaConnection> conn;
        EXCEPTION_CATCH(
            conn = std::make_unique<HostRdmaConnection>(local_.socket, local_.rdmaHandle), return HCCL_E_INTERNAL);
        CHK_PTR_NULL(conn);
        CHK_RET(conn->Init());
        conn->SetRoceAttr(roceAttr);
        ConfigureQp(*conn, i);
        connections_.emplace_back(std::move(conn));
    }
    connNum_ = connections_.size();
    wqeNums_.resize(connNum_, 0);
    HCCL_INFO("[%s::%s] Success, Qp count = %u", channelClassName_, __func__, connNum_);
    return HCCL_SUCCESS;
}

void HostCpuRoceChannel::ConfigureQp(HostRdmaConnection& conn, u32 qpIndex) const
{
    const auto& roceAttr = conn.GetRoceAttr();
    s32 lbValue = -1;
    if (lbMax_ > 0) {
        const u32 port = busPorts_.empty() ? qpIndex % lbMax_ : busPorts_[qpIndex % busPorts_.size()];
        lbValue = static_cast<s32>(port);
        conn.SetLbValue(lbValue);
    }
    const auto* srcPortList = channelDesc_.roceAttr.srcPortList;
    const u32 udpSport
        = (!channelDesc_.exchangeAllMems && srcPortList != nullptr) ? static_cast<u32>(srcPortList[qpIndex]) : 0;
    conn.SetUdpSport(udpSport);
    const uint16_t lagPort = netPorts_.empty() ? 0 : netPorts_[qpIndex % netPorts_.size()] + 1;
    conn.SetLagPort(lagPort);
    HCCL_INFO(
        "[%s::%s] QpInfo[%u]: lbValue[%d], serviceLevel[%u], trafficClass[%u], "
        "retryCnt[%u], retryInterval[%u], udpSport[%u], sqDepth[%u], scqDepth[%u], lagPort[%u].",
        channelClassName_, __func__, qpIndex, lbValue, roceAttr.sl, roceAttr.tc, roceAttr.retryCnt,
        roceAttr.retryInterval, udpSport, roceAttr.sqDepth, roceAttr.scqDepth, static_cast<u32>(lagPort));
}

HcclResult HostCpuRoceChannel::BuildNotify()
{
    CHK_RET(Channel::BuildNotify());
    CHK_RET(GetDpuNotifyManager().AllocNotifyIds(local_.notifyNum, localDpuNotifyIds_));
    return HCCL_SUCCESS;
}

HcclResult HostCpuRoceChannel::BuildBuffer()
{
    CHK_RET(Channel::BuildBuffer());
    bufferNum_ = localRmaBuffers_.size();
    return HCCL_SUCCESS;
}

HcclResult HostCpuRoceChannel::GetNotifyNum(uint32_t* notifyNum) const
{
    CHK_PTR_NULL(notifyNum);
    *notifyNum = local_.notifyNum;
    return HCCL_SUCCESS;
}

HcclResult HostCpuRoceChannel::GetRemoteMems(uint32_t* memNum, CommMem** remoteMem, char*** memInfos)
{
    return remote_.memCache.Get(rmtRmaBuffers_, memNum, remoteMem, memInfos);
}

// 当前AICPU和框架没有改为返回错误码形式，所有暂时使用该方法转换
ChannelStatus HostCpuRoceChannel::GetStatus()
{
    if (channelStatus_ == ChannelStatus::SOCKET_TIMEOUT || channelStatus_ == ChannelStatus::FAILED) {
        return ChannelStatus::FAILED;
    }

    ChannelStatus status;
    HcclResult ret = GetStatus(status);
    if (ret != HCCL_SUCCESS && ret != HCCL_E_AGAIN) {
        HCCL_ERROR(
            "[%s::%s] get status exception occurred, ctrlPlaneAddr, local[%s], remote[%s]; dataPlaneAddr, local[%s], "
            "remote[%s], HcclResult[%d]",
            channelClassName_, __func__, local_.ctrlPlaneAddr.GetIpStr().c_str(),
            remote_.ctrlPlaneAddr.GetIpStr().c_str(), local_.dataPlaneAddr.Describe().c_str(),
            remote_.dataPlaneAddr.Describe().c_str(), ret);
        channelStatus_ = ChannelStatus::FAILED;
        return ChannelStatus::FAILED;
    }
    return status;
}

HcclResult HostCpuRoceChannel::GetStatus(ChannelStatus& status)
{
    switch (rdmaStatus_) {
        case RdmaStatus::INIT:
            // 检查socket状态
            CHK_RET(CheckSocketStatus());
            // [sm-chain] socket 未就绪时保持 INIT 下一轮重试；就绪后同轮进入 SOCKET_OK 完成能力交换。
            if (rdmaStatus_ != RdmaStatus::SOCKET_OK) {
                break;
            }
            [[fallthrough]];
        case RdmaStatus::SOCKET_OK: {
            // 发送交换数据（EAGAIN 表示数据未交换未完全，下次轮询重试）
            HcclResult capRet = ExchangeCapability();
            if (capRet == HCCL_E_AGAIN) {
                break;
            }
            CHK_RET(capRet);
            rdmaStatus_ = RdmaStatus::CAP_EXCHANGED;
            break;
        }
        case RdmaStatus::CAP_EXCHANGED:
            // 准备资源
            CHK_RET(CreateQp());
            rdmaStatus_ = RdmaStatus::QP_CREATED;
            break;
        case RdmaStatus::QP_CREATED: {
            // 发送交换数据（EAGAIN 表示数据未交换未完全，下次轮询重试）
            HcclResult exRet = isHybridMode_ ? ExchangeDataHybird() : ExchangeData();
            if (exRet == HCCL_E_AGAIN) {
                break;
            }
            CHK_RET(exRet);
            rdmaStatus_ = RdmaStatus::DATA_EXCHANGE;
            break;
        }
        case RdmaStatus::DATA_EXCHANGE:
            if (isHybridMode_) {
                CHK_RET(ConnectSingleQpHybrid([]() -> bool {
                    return 0;
                }));
            } else {
                CHK_RET(ModifyQp());
            }
            rdmaStatus_ = RdmaStatus::QP_MODIFIED;
            // modify完就不需要再轮询状态了，直接向下走准备Rqe的流程。
            [[fallthrough]];
        case RdmaStatus::QP_MODIFIED: {
            HcclResult syncRet = SyncAfterModifyQp();
            if (syncRet == HCCL_E_AGAIN) {
                break;
            }
            CHK_RET(syncRet);
            // Prepare Rqes
            if (!isHybridMode_) {
                for (uint32_t i = 0; i < SEND_RQE_COUNT; ++i) {
                    CHK_RET(IbvPostRecv());
                }
            }
            [[fallthrough]];
        }
        default:
            rdmaStatus_ = RdmaStatus::CONN_OK;
            channelStatus_ = ChannelStatus::READY;
    }

    status = channelStatus_;
    return ProcessStatus();
}

HcclResult HostCpuRoceChannel::Clean() { return HCCL_SUCCESS; }

HcclResult HostCpuRoceChannel::Resume()
{
    channelStatus_ = ChannelStatus::INIT;
    return HCCL_SUCCESS;
}

HcclResult HostCpuRoceChannel::ProcessStatus()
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

std::string HostCpuRoceChannel::Describe() const
{
    std::string msg = "HostCpuRoceChannel{";
    msg += Hccl::StringFormat("notifyNum:%u, dpuNotifyList:[-]", local_.notifyNum);
    msg += Hccl::StringFormat(", bufferNum:%u, localRmaBuffers: [", bufferNum_);
    for (auto& buf : localRmaBuffers_) {
        msg += buf->Describe();
        msg += ", ";
    }
    msg += Hccl::StringFormat("], connNum:%u, connections:[", connNum_);
    for (auto& conn : connections_) {
        msg += conn->Describe();
        msg += ", ";
    }
    msg += Hccl::StringFormat("], rdmaHandle: %p, %s, ", local_.rdmaHandle, channelStatus_.Describe().c_str());

    if (local_.socket != nullptr) {
        msg += local_.socket->Describe();
    }

    msg += ", ";
    return msg;
}

HcclResult HostCpuRoceChannel::SetDfxCallback(std::function<HcclResult(const Hccl::TaskParam&, u64)> callback)
{
    dfxCallback_ = callback;
    return HCCL_SUCCESS;
}

HcclResult HostCpuRoceChannel::ReportDfxTaskEnd(Hccl::TaskParam& taskParam, bool isFailed) const
{
    if (dfxCallback_ == nullptr) {
        return HCCL_SUCCESS;
    }
    taskParam.isFailed = isFailed;
    taskParam.endTime = hcomm::GetProfCycleTime();
    HcclResult ret = dfxCallback_(taskParam, ReinterpretAs<u64>(this));
    if (ret != HCCL_SUCCESS) {
        HCCL_ERROR("[%s::%s] dfxCallback_ failed, ret[%d].", channelClassName_, __func__, ret);
        return ret;
    }
    return HCCL_SUCCESS;
}

HcclResult HostCpuRoceChannel::NotifyRecord(const uint32_t remoteNotifyIdx)
{
    // 1.构造send_WR
    struct ibv_send_wr notifyRecordWr {};
    struct ibv_send_wr* sendbadWr = nullptr;
    struct ibv_sge sgList {};
    notifyRecordWr.sg_list = &sgList;
    Hccl::TaskParam taskParam{};

    std::vector<Hccl::QpInfo> qpInfo = GetQpInfos();
    CHK_PRT_RET(qpInfo.empty(), HCCL_ERROR("[HostCpuRoceChannel::%s] qpInfos is Empty", __func__), HCCL_E_ROCE_CONNECT);

    // 3.调用ibv_post_send
    for (uint32_t i = 0; i < qpInfo.size(); i++) {
        if (isHybridMode_) {
            BuildNotifyWrHybird(remoteNotifyIdx, notifyRecordWr);
        } else {
            CHK_RET(PrepareNotifyWrResource(i, MEM_BLOCK_SIZE, remoteNotifyIdx, notifyRecordWr, taskParam));
        }
        int32_t ret = 0;
        while (true) {
            sendbadWr = nullptr;
            ret = ibv_post_send(qpInfo[i].qp, &notifyRecordWr, &sendbadWr);
            if (ret != 0 && sendbadWr == nullptr) {
                HCCL_ERROR("[HostCpuRoceChannel::%s] ibv_post_send failed while badWr is nullptr", __func__);
                (void)ReportDfxTaskEnd(taskParam, true);
                return HCCL_E_INTERNAL;
            }
            if (ret != ENOMEM) {
                break;
            }
            HCCL_WARNING(
                "[%s::%s] post send wqe overflow. ret:%d, wqeNums_[%u]=%d, badWr->wr_id[%llu], "
                "badWr->sg_list->addr[%llu], badWr->wr.rdma.remote_addr[%llu], badWr->wr.ud.remote_qpn[%u]",
                channelClassName_, __func__, ret, i, wqeNums_[i], sendbadWr->wr_id, sendbadWr->sg_list->addr,
                sendbadWr->wr.rdma.remote_addr, sendbadWr->wr.ud.remote_qpn);
            // poll 已下发的 signaled WR 回收 CQE 并扣减 wqeNums_，随后重试当前 QP 的 notify 下发
            CHK_RET(ReclaimWqeOnOverflow(qpInfo[i], i, __func__));
        }
        if (ret != 0) {
            HCCL_ERROR(
                "[%s::%s] ibv_post_send failed. ret:%d, badWr->wr_id[%llu], badWr->sg_list->addr[%llu],"
                " badWr->wr.rdma.remote_addr[%llu], badWr->wr.ud.remote_qpn[%u], wqeNums_[%u]=%d, qp_state[%u] = [%u]",
                channelClassName_, __func__, ret, sendbadWr->wr_id, sendbadWr->sg_list->addr,
                sendbadWr->wr.rdma.remote_addr, sendbadWr->wr.ud.remote_qpn, i, wqeNums_[i], i, qpInfo[i].qp->state);
            (void)ReportDfxTaskEnd(taskParam, true);
            return HCCL_E_NETWORK;
        }
        if (wqeNums_[i] == INT32_MAX) {
            HCCL_ERROR("[HostCpuRoceChannel::%s] wqeNums_[%u] has reached the maximum value of int32_t.", __func__, i);
            (void)ReportDfxTaskEnd(taskParam, true);
            return HCCL_E_INTERNAL;
        }
        wqeNums_[i]++;
    }

    taskParam.endTime = hcomm::GetProfCycleTime();
    (void)ReportDfxTaskEnd(taskParam, false);
    return HCCL_SUCCESS;
}

HcclResult HostCpuRoceChannel::NotifyWait(const uint32_t localNotifyIdx, const uint32_t timeout)
{
    Hccl::TaskParam taskParam{};
    taskParam.beginTime = hcomm::GetProfCycleTime();

    if (isHybridMode_) {
        return NotifyWaitHybrid(localNotifyIdx, timeout);
    }

    CHK_PRT_RET(
        localNotifyIdx >= localDpuNotifyIds_.size(),
        HCCL_ERROR(
            "[HostCpuRoceChannel::%s] localNotifyIdx[%u] out of the range of localDpuNotifyIds_[%zu].", __func__,
            localNotifyIdx, localDpuNotifyIds_.size()),
        HCCL_E_PARA);

    uint32_t dpuNotifyId = localDpuNotifyIds_[localNotifyIdx];
    taskParam.taskType = Hccl::TaskParamType::TASK_DPU_NOTIFY_WAIT;
    taskParam.taskPara.Notify.notifyID = dpuNotifyId;

    // 1. 准备WR
    struct ibv_wc wc {};
    std::lock_guard<std::mutex> lock(cq_mutex);
    std::vector<Hccl::QpInfo> qpInfo = GetQpInfos();
    CHK_PRT_RET(qpInfo.empty(), HCCL_ERROR("[HostCpuRoceChannel::%s] qpInfos is Empty", __func__), HCCL_E_ROCE_CONNECT);

    Hccl::IpAddress remoteIp;
    (void)CommAddrToIpAddress(remote_.ep.commAddr, remoteIp);

    // 2.轮询rq_cq
    auto startTime = std::chrono::steady_clock::now();
    // timeout 减 5 秒，防止上层误报超时导致 DPU 错误报不上来
    uint32_t actualTimeout = (timeout > 5) ? (timeout - 5) : timeout;
    auto waitTime = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::seconds(actualTimeout));
    for (uint32_t i = 0; i < qpInfo.size(); i++) {
        CHK_PRT_RET(
            qpInfo[i].recvCq == nullptr, HCCL_ERROR("[HostCpuRoceChannel::%s] recvCq[%u] is null", __func__, i),
            HCCL_E_INTERNAL);
        CHK_PRT_RET(
            qpInfo[i].qp == nullptr, HCCL_ERROR("[HostCpuRoceChannel::%s] qp[%u] is null", __func__, i),
            HCCL_E_INTERNAL);
        CHK_PRT_RET(
            qpInfo[i].recvCq->context == nullptr,
            HCCL_ERROR("[HostCpuRoceChannel::%s] recvCq[%u]->context is null", __func__, i), HCCL_E_INTERNAL);

        while (true) {
            if (hccl::IsCpuAbortFlagSet()) {
                HCCL_RUN_INFO(
                    "[HostCpuRoceChannel::%s] recv abort request during notify wait, localNotifyIdx[%u]", __func__,
                    localNotifyIdx);
                (void)ReportDfxTaskEnd(taskParam, true);
                return HCCL_E_SUSPENDING;
            }
            auto actualNum = ibv_poll_cq(qpInfo[i].recvCq, 1, &wc);
            if (actualNum < 0) {
                HCCL_ERROR(
                    "[HostCpuRoceChannel::%s] ibv_poll_cq err. actualNum=%d, qpInfo[%u].qp->qp_num[%u], "
                    "qp_state[%u]=[%u], remoteInfo{server[%u], deviceId[%u], deviceIp[%s]}",
                    __func__, actualNum, i, qpInfo[i].qp->qp_num, i, qpInfo[i].qp->state,
                    remote_.ep.loc.device.serverIdx, remote_.ep.loc.device.devPhyId, remoteIp.GetIpStr().c_str());
                (void)ReportDfxTaskEnd(taskParam, true);
                return HCCL_E_NETWORK;
            }

            if (actualNum > 0) {
                if (wc.status != IBV_WC_SUCCESS) {
                    HCCL_ERROR(
                        "[%s::%s] ibv_poll_cq return wc.status[%d], wc.opcode[%d], wc.vendorErr[%u], "
                        "wc.byteLen[%u], wc.wcFlags[%u], wc.sl[%u], qpInfo[%u].qp->qp_num[%u], qp_state[%u]=[%u], "
                        "remoteInfo{server[%u], deviceId[%u], deviceIp[%s]}",
                        channelClassName_, __func__, wc.status, wc.opcode, wc.vendor_err, wc.byte_len, wc.wc_flags,
                        wc.sl, i, qpInfo[i].qp->qp_num, i, qpInfo[i].qp->state, remote_.ep.loc.device.serverIdx,
                        remote_.ep.loc.device.devPhyId, remoteIp.GetIpStr().c_str());
                    (void)ReportDfxTaskEnd(taskParam, true);
                    return ReportWcStatusError(wc.status);
                }
                // 对端 imm_data 低 24bit 为 notifyId、bit24 为 record 标志位；按 notifyId 位域比较，
                // 兼容 write-with-notify（不带标志）与 inline-reduce write-with-notify（带标志）两种来源
                if ((wc.imm_data & WRITE_NOTIFY_OFFSET_MASK) != (dpuNotifyId & WRITE_NOTIFY_OFFSET_MASK)) {
                    HCCL_ERROR(
                        "[HostCpuRoceChannel::%s] polled cq unexpected. imm_data[%u] != dpuNotifyId[%u], "
                        "qpInfo[%u].qp->qp_num[%u], qp_state[%u]=[%u], remoteInfo{server[%u], deviceId[%u], "
                        "deviceIp[%s]}",
                        __func__, wc.imm_data, dpuNotifyId, i, qpInfo[i].qp->qp_num, i, qpInfo[i].qp->state,
                        remote_.ep.loc.device.serverIdx, remote_.ep.loc.device.devPhyId, remoteIp.GetIpStr().c_str());
                    (void)ReportDfxTaskEnd(taskParam, true);
                    return HCCL_E_NETWORK;
                }
                HCCL_INFO(
                    "[%s::%s] poll cq success. actualNum[%d], qpInfo[%u].qp->qp_num[%u], wc.status[%d], "
                    "wc.opcode[%d], wc.imm_data[0x%x], wc.byteLen[%u], wc.wrId[%llu], wc.wcFlags[%u], wc.sl[%u], "
                    "localNotifyIdx[%u], dpuNotifyId[%u], qp_state[%u]=[%u], remoteInfo{server[%u], deviceId[%u], "
                    "deviceIp[%s]}",
                    channelClassName_, __func__, actualNum, i, qpInfo[i].qp->qp_num, wc.status, wc.opcode, wc.imm_data,
                    wc.byte_len, wc.wr_id, wc.wc_flags, wc.sl, localNotifyIdx, dpuNotifyId, i, qpInfo[i].qp->state,
                    remote_.ep.loc.device.serverIdx, remote_.ep.loc.device.devPhyId, remoteIp.GetIpStr().c_str());
                break;
            }

            if ((std::chrono::steady_clock::now() - startTime) >= waitTime) {
                HCCL_ERROR(
                    "[%s::%s] call ibv_poll_cq timeout. actualNum=%d, localNotifyIdx[%u], "
                    "dpuNotifyId[%u], qpInfo[%u].qp->qp_num[%u], qp_state[%u]=[%u], remoteInfo{server[%u], "
                    "deviceId[%u], deviceIp[%s]}",
                    channelClassName_, __func__, actualNum, localNotifyIdx, dpuNotifyId, i, qpInfo[i].qp->qp_num, i,
                    qpInfo[i].qp->state, remote_.ep.loc.device.serverIdx, remote_.ep.loc.device.devPhyId,
                    remoteIp.GetIpStr().c_str());
                (void)ReportDfxTaskEnd(taskParam, true);
                return HCCL_E_TIMEOUT;
            }
        }
    }

    CHK_RET(IbvPostRecv());
    taskParam.taskType = Hccl::TaskParamType::TASK_DPU_NOTIFY_WAIT;
    taskParam.taskPara.Notify.notifyID = dpuNotifyId;
    taskParam.taskPara.Notify.value = 1;
    taskParam.endTime = hcomm::GetProfCycleTime();
    (void)ReportDfxTaskEnd(taskParam, false);
    return HCCL_SUCCESS;
}

HcclResult HostCpuRoceChannel::ReportWcStatusError(enum ibv_wc_status status)
{
    Hccl::IpAddress localIp, remoteIp;
    (void)CommAddrToIpAddress(local_.ep.commAddr, localIp);
    (void)CommAddrToIpAddress(remote_.ep.commAddr, remoteIp);
    RPT_INPUT_ERR(
        true, "EI0013",
        std::vector<std::string>(
            {"localServerId", "localDeviceId", "localDeviceIp", "remoteServerId", "remoteDeviceId", "remoteDeviceIp"}),
        std::vector<std::string>(
            {std::to_string(local_.ep.loc.device.serverIdx), std::to_string(local_.ep.loc.device.devPhyId),
             localIp.GetIpStr(), std::to_string(remote_.ep.loc.device.serverIdx),
             std::to_string(remote_.ep.loc.device.devPhyId), remoteIp.GetIpStr()}));
    HCCL_ERROR(
        "[%s][%s][%s] cqe error status[%u], localInfo{server[%s], deviceId[%s], deviceIp[%s]}, "
        "remoteInfo{server[%s], deviceId[%s], deviceIp[%s]}",
        LOG_KEYWORDS_TASK_EXEC.c_str(), LOG_KEYWORDS_RUN_FAILED.c_str(), LOG_KEYWORDS_CQE_ERROR.c_str(),
        static_cast<u32>(status), std::to_string(local_.ep.loc.device.serverIdx).c_str(),
        std::to_string(local_.ep.loc.device.devPhyId).c_str(), localIp.GetIpStr().c_str(),
        std::to_string(remote_.ep.loc.device.serverIdx).c_str(), std::to_string(remote_.ep.loc.device.devPhyId).c_str(),
        remoteIp.GetIpStr().c_str());
    return HCCL_E_NETWORK;
}

HcclResult
HostCpuRoceChannel::WriteWithNotify(void* dst, const void* src, const uint64_t len, const uint32_t remoteNotifyIdx)
{
    CHK_PTR_NULL(src);
    CHK_PTR_NULL(dst);
    CHK_PRT_RET(
        maxMsgSize_ == 0, HCCL_ERROR("[%s::%s] maxMsgSize_ is 0, channel not initialized", channelClassName_, __func__),
        HCCL_E_INTERNAL);
    CHK_PRT_RET(
        GetQpInfos().empty(), HCCL_ERROR("[%s::%s] qpInfos is Empty", channelClassName_, __func__),
        HCCL_E_ROCE_CONNECT);

    if (isHybridMode_) {
        return WriteWithNotifyHybrid(dst, src, len, remoteNotifyIdx);
    }

    CHK_PRT_RET(
        remoteNotifyIdx >= remoteDpuNotifyIds_.size(),
        HCCL_ERROR(
            "[%s::%s] remoteNotifyIdx[%u] out of the range of remoteDpuNotifyIds_[%zu].", channelClassName_, __func__,
            remoteNotifyIdx, remoteDpuNotifyIds_.size()),
        HCCL_E_PARA);
    const uint32_t dpuNotifyId = remoteDpuNotifyIds_[remoteNotifyIdx];

    Hccl::TaskParam taskParam{};
    taskParam.beginTime = hcomm::GetProfCycleTime();
    taskParam.taskType = Hccl::TaskParamType::TASK_DPU_WRITE_WITH_NOTIFY;
    taskParam.taskPara.DMA.src = src;
    taskParam.taskPara.DMA.dst = dst;
    taskParam.taskPara.DMA.size = len;
    taskParam.taskPara.DMA.notifyID = dpuNotifyId;
    taskParam.taskPara.DMA.notifyValue = 1;
    taskParam.taskPara.DMA.linkType = Hccl::DfxLinkType::ROCE;
    taskParam.taskPara.DMA.dmaOp = Hccl::DmaOp::HCCL_DMA_WRITE;

    // 每个 QP 的尾片使用 WRITE_WITH_IMM，保证对端每个 QP 都能收到一个 imm。
    HcclResult ret = PostRdmaOpAllQps(__func__, IBV_WR_RDMA_WRITE_WITH_IMM, src, dst, len, dpuNotifyId);
    if (ret != HCCL_SUCCESS) {
        HCCL_ERROR(
            "[%s::%s] post write with notify failed. len[0x%llx], ret[%d].", channelClassName_, __func__, len,
            static_cast<int32_t>(ret));
        (void)ReportDfxTaskEnd(taskParam, true);
        return ret;
    }
    (void)ReportDfxTaskEnd(taskParam, false);
    return HCCL_SUCCESS;
}

void HostCpuRoceChannel::BuildRdmaWr(
    [[maybe_unused]] const char* caller, ibv_wr_opcode opcode, const void* localAddr, const void* remoteAddr,
    uint64_t len, uint32_t localKey, size_t rmtIdx, uint32_t sendFlags, uint32_t immData, struct ibv_send_wr& wr,
    struct ibv_sge& sg) const
{
    wr.sg_list = &sg;
    wr.sg_list->addr = ReinterpretAs<uint64_t>(localAddr);
    wr.sg_list->length = static_cast<uint32_t>(len);
    wr.sg_list->lkey = localKey;

    wr.opcode = opcode;
    wr.send_flags = sendFlags;
    wr.next = nullptr;
    wr.num_sge = 1;
    wr.wr_id = 0;
    if (opcode == IBV_WR_RDMA_WRITE_WITH_IMM) {
        wr.imm_data = immData;
    }
    wr.wr.rdma.rkey = rmtRmaBuffers_[rmtIdx]->GetRkey();
    wr.wr.rdma.remote_addr = ReinterpretAs<uint64_t>(remoteAddr);
}

HcclResult HostCpuRoceChannel::PostAndCheckSend(
    struct ibv_qp* qp, const uint32_t qpIdx, const char* caller, struct ibv_send_wr& wr, bool signaled)
{
    struct ibv_send_wr* badWr = nullptr;
    s32 ret = IbvPostSend(qp, &wr, &badWr);
    if (ret != 0 && badWr == nullptr) {
        HCCL_ERROR("[%s::%s] ibv_post_send failed while badWr is nullptr", channelClassName_, caller);
        return HCCL_E_INTERNAL;
    }
    CHK_PRT_RET(
        ret == ENOMEM,
        HCCL_WARNING(
            "[%s::%s] post send wqe overflow. ret:%d, "
            "badWr->wr_id[%llu], badWr->sg_list->addr[%llu], badWr->wr.rdma.remote_addr[%llu], "
            "badWr->wr.ud.remote_qpn[%u]",
            channelClassName_, caller, ret, badWr->wr_id, badWr->sg_list->addr, badWr->wr.rdma.remote_addr,
            badWr->wr.ud.remote_qpn),
        HCCL_E_AGAIN);
    CHK_PRT_RET(
        ret != 0,
        HCCL_ERROR(
            "[%s::%s] ibv_post_send failed. ret:%d, "
            "badWr->wr_id[%llu], badWr->sg_list->addr[%llu], badWr->wr.rdma.remote_addr[%llu], "
            "badWr->wr.ud.remote_qpn[%u]",
            channelClassName_, caller, ret, badWr->wr_id, badWr->sg_list->addr, badWr->wr.rdma.remote_addr,
            badWr->wr.ud.remote_qpn),
        HCCL_E_NETWORK);
    // 逐 WR 下发时只有尾片置 SIGNALED、产生 CQE；wqeNums_ 需与 CQE 数保持一致
    if (!signaled) {
        return HCCL_SUCCESS;
    }
    CHK_PRT_RET(
        wqeNums_[qpIdx] == INT32_MAX,
        HCCL_ERROR("[%s::%s] wqeNums_[%u] has reached the maximum value of int32_t.", channelClassName_, caller, qpIdx),
        HCCL_E_INTERNAL);
    wqeNums_[qpIdx]++;
    return HCCL_SUCCESS;
}

HcclResult HostCpuRoceChannel::PostRdmaOpAllQps(
    const char* caller, ibv_wr_opcode opcode, const void* localAddr, const void* remoteAddr, const uint64_t len,
    uint32_t immData)
{
    std::vector<Hccl::QpInfo> qpInfos = GetQpInfos();
    CHK_PRT_RET(
        qpInfos.empty(), HCCL_ERROR("[%s::%s] qpInfos is Empty", channelClassName_, caller), HCCL_E_ROCE_CONNECT);
    // 保持旧实现“连接未就绪优先于地址查找失败”的错误码语义
    CHK_PRT_RET(
        rmtRmaBuffers_.empty(), HCCL_ERROR("[%s::%s] rmtRmaBuffers is Empty", channelClassName_, caller),
        HCCL_E_ROCE_CONNECT);

    // 查找[localAddr, len)/[remoteAddr, len)所在的rma buffer
    std::shared_ptr<Hccl::LocalRdmaRmaBuffer> localBuffer;
    CHK_RET(FindLocalBuffer(ReinterpretAs<uint64_t>(localAddr), len, localBuffer));
    size_t rmtIdx = 0;
    CHK_RET(FindRemoteBuffer(ReinterpretAs<uint64_t>(remoteAddr), len, rmtIdx));
    const uint32_t localKey = localBuffer->GetLkey();

    // 计算用于发送数据的QP数量usedQpNum与每个QP发送的数据量chunkSizePerQp
    // 确保len>=qpThreshold时usedQpNum个QP发送的数据均不小于qpThreshold
    const uint64_t threshold = channelDesc_.roceAttr.qpThreshold;
    const uint64_t qpNum = static_cast<uint64_t>(qpInfos.size());
    uint64_t usedQpNum = qpNum;
    uint64_t chunkSizePerQp = DivCeil(len, qpNum);
    if (threshold != 0ULL) {
        usedQpNum = std::min<uint64_t>(qpNum, std::max<uint64_t>(1ULL, len / threshold));
        chunkSizePerQp = len / usedQpNum;
    }
    // 循环i轮开始前已经发送的数据长度
    uint64_t offset = 0;
    for (uint32_t i = 0; i < qpNum; ++i) {
        uint64_t chunkLen = 0ULL;
        // 前usedQpNum-1个QP各承接chunkSizePerQp长度数据，最后一个QP承接余量；usedQpNum>1时每个有数据QP的数据量不小于qpThreshold
        // min仅兜底qpThreshold==0时len不足以均分的旧行为，启用阈值时不会生效
        if (i + 1 < usedQpNum) {
            chunkLen = std::min(chunkSizePerQp, len - offset);
        } else if (i + 1 == usedQpNum) {
            chunkLen = len - offset;
        }
        // 复用外层已取到的 QP 句柄，避免重复获取 QPs
        const QpRef qpRef{i, qpInfos[i].qp};
        const PostRdmaOpCtx ctx{
            caller,
            opcode,
            qpRef,
            static_cast<const char*>(localAddr) + offset,
            static_cast<const char*>(remoteAddr) + offset,
            chunkLen,
            immData,
            localKey,
            rmtIdx};
        CHK_RET(PostRdmaMemOp(ctx));
        offset += chunkLen;
    }
    fenceFlag_ = false;
    HCCL_INFO(
        "[%s::%s] SUCCESS. localAddr[%p], remoteAddr[%p], len[0x%llx], qpNum[%zu], usedQpNum[%llu], "
        "chunkSizePerQp[0x%llx], qpThreshold[0x%x].",
        channelClassName_, caller, localAddr, remoteAddr, len, qpInfos.size(),
        static_cast<unsigned long long>(usedQpNum), static_cast<unsigned long long>(chunkSizePerQp),
        channelDesc_.roceAttr.qpThreshold);
    return HCCL_SUCCESS;
}

HcclResult HostCpuRoceChannel::PostRdmaMemOp(const PostRdmaOpCtx& ctx)
{
    HCCL_INFO(
        "[%s::%s] START. qpIdx[%u], opcode[%d], localAddr[%p], remoteAddr[%p], len[0x%llx], maxMsgSize_[0x%llx].",
        channelClassName_, ctx.caller, ctx.qpRef.idx, static_cast<int32_t>(ctx.opcode), ctx.localAddr, ctx.remoteAddr,
        ctx.len, maxMsgSize_);

    // 1. 参数校验
    CHK_PRT_RET(
        ctx.opcode != IBV_WR_RDMA_WRITE && ctx.opcode != IBV_WR_RDMA_READ && ctx.opcode != IBV_WR_RDMA_WRITE_WITH_IMM,
        HCCL_ERROR(
            "[%s::%s] invalid opcode[%d], only WRITE[%d], READ[%d] and WRITE_WITH_IMM[%d] are supported.",
            channelClassName_, ctx.caller, static_cast<int32_t>(ctx.opcode), IBV_WR_RDMA_WRITE, IBV_WR_RDMA_READ,
            IBV_WR_RDMA_WRITE_WITH_IMM),
        HCCL_E_PARA);
    CHK_PRT_RET(
        maxMsgSize_ == 0,
        HCCL_ERROR("[%s::%s] maxMsgSize_ is 0, channel not initialized", channelClassName_, ctx.caller),
        HCCL_E_INTERNAL);
    CHK_PRT_RET(
        rmtRmaBuffers_.empty(), HCCL_ERROR("[%s::%s] rmtRmaBuffers is Empty", channelClassName_, ctx.caller),
        HCCL_E_ROCE_CONNECT);

    // 2. 切片参数计算：空数据也下发一个空 WR（标志同尾片），保证每个 QP 都有 CQE
    const uint64_t wrNum = (ctx.len == 0) ? 1 : DivCeil(ctx.len, maxMsgSize_);
    HCCL_INFO(
        "[%s::%s] maxMsgSize[0x%llx], wrNum[%llu], fenceFlag_[%u].", channelClassName_, ctx.caller, maxMsgSize_, wrNum,
        static_cast<uint32_t>(fenceFlag_));

    // 3. 逐 WR 单次下发
    for (uint64_t i = 0; i < wrNum; ++i) {
        const uint64_t offset = i * maxMsgSize_;
        const uint64_t wrLen = (ctx.len == 0) ? 0 : std::min(maxMsgSize_, ctx.len - offset);
        const bool isTail = (i + 1 == wrNum);

        // 通知设置：仅尾片置 SIGNALED，产生 CQE（单 WQE 时即唯一一片）
        // 保序设置：多 WQE 时尾片置 FENCE；强制保序（fenceFlag_，ChannelFence 后首个操作）时，
        // 单 WQE 的唯一片、多 WQE 的首片额外置 FENCE
        uint32_t sendFlags = 0;
        if (isTail) {
            sendFlags |= static_cast<uint32_t>(IBV_SEND_SIGNALED);
        }
        if ((wrNum > 1 && isTail) || (fenceFlag_ && i == 0)) {
            sendFlags |= static_cast<uint32_t>(IBV_SEND_FENCE);
        }

        // 中间片统一为普通 WRITE/READ；WRITE_WITH_IMM 仅尾片携带 imm
        ibv_wr_opcode wrOpcode = IBV_WR_RDMA_WRITE;
        uint32_t wrImmData = 0;
        switch (ctx.opcode) {
            case IBV_WR_RDMA_WRITE:
            case IBV_WR_RDMA_READ:
                wrOpcode = ctx.opcode;
                break;
            case IBV_WR_RDMA_WRITE_WITH_IMM:
                wrOpcode = isTail ? IBV_WR_RDMA_WRITE_WITH_IMM : IBV_WR_RDMA_WRITE;
                wrImmData = isTail ? ctx.immData : 0;
                break;
            default:
                break;
        }

        struct ibv_send_wr wr {};
        struct ibv_sge sg {};
        BuildRdmaWr(
            ctx.caller, wrOpcode, static_cast<const char*>(ctx.localAddr) + offset,
            static_cast<const char*>(ctx.remoteAddr) + offset, wrLen, ctx.localKey, ctx.rmtIdx, sendFlags, wrImmData,
            wr, sg);
        // 逐 WR 单次下发；仅尾片置 SIGNALED，因此只有尾片计入 wqeNums_
        CHK_RET(PostAndCheckSend(ctx.qpRef.qp, ctx.qpRef.idx, ctx.caller, wr, isTail));
    }

    HCCL_INFO(
        "[%s::%s] SUCCESS. qpIdx[%u], len[0x%llx], wrNum[%llu].", channelClassName_, ctx.caller, ctx.qpRef.idx, ctx.len,
        wrNum);
    return HCCL_SUCCESS;
}

HcclResult HostCpuRoceChannel::Write(void* dst, const void* src, const uint64_t len)
{
    // 通道未初始化（单 WR 上限为 0）时直接报错，零长度不豁免
    CHK_PRT_RET(
        maxMsgSize_ == 0, HCCL_ERROR("[%s::%s] maxMsgSize_ is 0, channel not initialized", channelClassName_, __func__),
        HCCL_E_INTERNAL);
    // len 为 0 时直接返回：不校验指针、不产生 WR/CQE，也不清 fenceFlag_
    if (len == 0) {
        HCCL_INFO("[%s::%s] len is 0, skip posting.", channelClassName_, __func__);
        return HCCL_SUCCESS;
    }
    CHK_PTR_NULL(src);
    CHK_PTR_NULL(dst);

    Hccl::TaskParam taskParam{};
    taskParam.beginTime = hcomm::GetProfCycleTime();
    taskParam.taskType = Hccl::TaskParamType::TASK_DPU_WRITE;
    taskParam.taskPara.DMA.src = src;
    taskParam.taskPara.DMA.dst = dst;
    taskParam.taskPara.DMA.size = len;
    taskParam.taskPara.DMA.notifyID = DFX_INVALID_U64;
    taskParam.taskPara.DMA.notifyValue = 0;
    taskParam.taskPara.DMA.linkType = Hccl::DfxLinkType::ROCE;
    taskParam.taskPara.DMA.dmaOp = Hccl::DmaOp::HCCL_DMA_WRITE;

    HcclResult ret = PostRdmaOpAllQps(__func__, IBV_WR_RDMA_WRITE, src, dst, len, 0);
    if (ret == HCCL_E_AGAIN) {
        // E_AGAIN 是 SQ 满的正常反压，由 task pipe drain 后重放；重放终态再上报 DFX，
        // 避免每次重试都产生一条假失败记录并打断写聚合
        return HCCL_E_AGAIN;
    }
    if (ret != HCCL_SUCCESS) {
        HCCL_ERROR(
            "[%s::%s] post write failed. len[0x%llx], ret[%d].", channelClassName_, __func__, len,
            static_cast<int32_t>(ret));
        (void)ReportDfxTaskEnd(taskParam, true);
        return ret;
    }
    (void)ReportDfxTaskEnd(taskParam, false);
    return HCCL_SUCCESS;
}

HcclResult HostCpuRoceChannel::Read(void* dst, const void* src, const uint64_t len)
{
    // 通道未初始化（单 WR 上限为 0）时直接报错，零长度不豁免
    CHK_PRT_RET(
        maxMsgSize_ == 0, HCCL_ERROR("[%s::%s] maxMsgSize_ is 0, channel not initialized", channelClassName_, __func__),
        HCCL_E_INTERNAL);
    // len 为 0 时直接返回：不校验指针、不产生 WR/CQE，也不清 fenceFlag_
    if (len == 0) {
        HCCL_INFO("[%s::%s] len is 0, skip posting.", channelClassName_, __func__);
        return HCCL_SUCCESS;
    }
    CHK_PTR_NULL(src);
    CHK_PTR_NULL(dst);
    return PostRdmaOpAllQps(__func__, IBV_WR_RDMA_READ, dst, src, len, 0);
}

HcclResult HostCpuRoceChannel::ChannelFence()
{
    std::lock_guard<std::mutex> lock(sendCq_mutex);
    Hccl::TaskParam taskParam{};
    taskParam.beginTime = hcomm::GetProfCycleTime();
    HcclResult ret = WaitForWqeCompletion();
    taskParam.taskType = Hccl::TaskParamType::TASK_DPU_CHANNEL_FENCE;
    taskParam.taskPara.Notify.notifyID = INVALID_U64;
    taskParam.taskPara.Notify.value = 1;
    taskParam.endTime = hcomm::GetProfCycleTime();
    (void)ReportDfxTaskEnd(taskParam, false);
    CHK_RET(ret);
    fenceFlag_ = true;
    return HCCL_SUCCESS;
}

HcclResult HostCpuRoceChannel::ChannelDrain()
{
    std::lock_guard<std::mutex> lock(sendCq_mutex);
    Hccl::TaskParam taskParam{};
    taskParam.beginTime = hcomm::GetProfCycleTime();
    HcclResult ret = WaitForWqeCompletion();
    taskParam.taskType = Hccl::TaskParamType::TASK_DPU_CHANNEL_DRAIN;
    taskParam.taskPara.Notify.notifyID = INVALID_U64;
    taskParam.taskPara.Notify.value = 1;
    taskParam.endTime = hcomm::GetProfCycleTime();
    (void)ReportDfxTaskEnd(taskParam, false);
    return ret;
}

HcclResult HostCpuRoceChannel::GetHcclBuffer(void*& addr, uint64_t& size)
{
    if (rmtRmaBuffers_.empty()) {
        HCCL_ERROR(
            "[HostCpuRoceChannel::%s] remote buffer is empty, please check if channel complete exchange data",
            __func__);
        return HCCL_E_INTERNAL;
    }
    addr = ReinterpretAs<void*>(rmtRmaBuffers_[0]->GetAddr());
    size = static_cast<uint64_t>(rmtRmaBuffers_[0]->GetSize());
    return HCCL_SUCCESS;
}

HcclResult HostCpuRoceChannel::CheckSocketStatus()
{
    CHK_PTR_NULL(local_.socket);
    EXCEPTION_HANDLE_BEGIN
    HCCL_DEBUG("[%s::%s] socket GetAsyncStatus start", channelClassName_, __func__);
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
HcclResult HostCpuRoceChannel::CreateQp()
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
    HCCL_INFO("[HostCpuRoceChannel::%s] Success.", __func__);
    return HCCL_SUCCESS;
}

// 数据交换
HcclResult HostCpuRoceChannel::ExchangeData()
{
    HCCL_INFO(
        "[HostCpuRoceChannel::%s] Start to SendExchangeData, notifyNum=%u, bufferNum=%u, connNum=%u", __func__,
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

    HCCL_INFO(
        "[HostCpuRoceChannel::%s] Success, send size[%llu], receive size[%llu].", __func__,
        exchangeTransfer_.GetSendBufSize(), exchangeTransfer_.GetRecvBufSize());
    return HCCL_SUCCESS;
}

HcclResult HostCpuRoceChannel::ModifyQp()
{
    HCCL_INFO(
        "[%s::%s] Start. Modified QpInfo: serviceLevel[%u], trafficClass[%u], retryCnt[%u], "
        "retryInterval[%u].",
        channelClassName_, __func__, channelDesc_.roceAttr.sl, channelDesc_.roceAttr.tc, channelDesc_.roceAttr.retryCnt,
        channelDesc_.roceAttr.retryInterval);
    for (uint32_t i = 0; i < connections_.size(); i++) {
        auto& conn = connections_[i];
        CHK_PTR_NULL(conn);
        CHK_RET(conn->ParseRmtExchangeDto(rmtConnDtos_[i]));
        conn->SetRoceAttr(BuildRoceAttrFromDesc());
        HcclResult ret = conn->ModifyQp();
        if (ret == HCCL_E_AGAIN) {
            return HCCL_SUCCESS;
        }
        if (ret != HCCL_SUCCESS) {
            return ret;
        }
    }
    HCCL_INFO("[%s::%s] Success, connection size[%zu].", channelClassName_, __func__, connections_.size());
    return HCCL_SUCCESS;
}

HcclResult HostCpuRoceChannel::SyncAfterModifyQp()
{
    // 拆步：0=发 ModifyQp 完成标志 1=收对端完成标志；单次尝试，EAGAIN 即返回
    if (syncFlagStep_ == 0) {
        uint8_t sendFlag = 1;
        HcclResult ret = syncFlagTransfer_.StepSend(local_.socket, &sendFlag, sizeof(sendFlag));
        if (ret == HCCL_E_AGAIN) {
            return HCCL_E_AGAIN;
        }
        CHK_RET(ret);
        HCCL_INFO("[HostCpuRoceChannel::%s] Send sendFlag of data success.", __func__);
        syncFlagStep_ = 1;
    }
    HcclResult ret = syncFlagTransfer_.StepRecv(local_.socket, &syncRecvFlag_, sizeof(syncRecvFlag_));
    if (ret == HCCL_E_AGAIN) {
        return HCCL_E_AGAIN;
    }
    CHK_RET(ret);
    HCCL_INFO("[HostCpuRoceChannel::%s] Receive recvFlag[%u] of data success.", __func__, syncRecvFlag_);
    return HCCL_SUCCESS;
}

void HostCpuRoceChannel::NotifyVecPack(Hccl::BinaryStream& binaryStream)
{
    binaryStream << local_.notifyNum;
    HCCL_INFO("[%s::%s] start pack DpuRoceChannel notifyVec", channelClassName_, __func__);
    u32 pos = 0;
    for (auto& it : localDpuNotifyIds_) {
        binaryStream << it;
        HCCL_INFO("[%s::%s] pack notify pos=%u, notifyId=%u", channelClassName_, __func__, pos, it);
        pos++;
    }
}

HcclResult HostCpuRoceChannel::BufferVecPack(Hccl::BinaryStream& binaryStream)
{
    binaryStream << bufferNum_;
    HCCL_INFO("[HostCpuRoceChannel::%s] start to pack RmaBuffers", __func__);
    u32 pos = 0;
    for (auto& it : localRmaBuffers_) {
        binaryStream << pos;
        if (it != nullptr) { // 非空的buffer，从buffer中获取 dto
            std::unique_ptr<Hccl::Serializable> dto = it->GetExchangeDto();
            if (dto == nullptr) {
                return HCCL_E_INTERNAL;
            }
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
    HCCL_INFO("[HostCpuRoceChannel::%s] pack RmaBuffers finish", __func__);
    return HCCL_SUCCESS;
}

HcclResult HostCpuRoceChannel::ConnVecPack(Hccl::BinaryStream& binaryStream)
{
    binaryStream << connNum_;
    HCCL_INFO("[HostCpuRoceChannel::%s] start to pack connections", __func__);
    u32 pos = 0;
    binaryStream << channelDesc_.roceAttr.queueNum;
    for (auto& it : connections_) {
        binaryStream << pos;

        binaryStream << channelDesc_.roceAttr.retryCnt;
        binaryStream << channelDesc_.roceAttr.retryInterval;
        binaryStream << channelDesc_.roceAttr.sl;
        binaryStream << channelDesc_.roceAttr.tc;

        std::unique_ptr<Hccl::Serializable> dto = nullptr;
        CHK_RET(it->GetExchangeDto(dto));
        dto->Serialize(binaryStream);
        HCCL_INFO("[%s::%s] pack connection pos=%u, dto %s", channelClassName_, __func__, pos, dto->Describe().c_str());
        pos++;
    }
    HCCL_INFO("[HostCpuRoceChannel::%s] pack connections finish", __func__);
    return HCCL_SUCCESS;
}

HcclResult HostCpuRoceChannel::NotifyVecUnpack(Hccl::BinaryStream& binaryStream)
{
    uint32_t notifySize = 0;
    binaryStream >> notifySize;
    if (notifySize != local_.notifyNum) {
        HCCL_ERROR(
            "[%s::%s] rmtNum=%u is not equal to localNum=%u", channelClassName_, __func__, notifySize,
            local_.notifyNum);
        return HCCL_E_ROCE_CONNECT;
    }
    remoteDpuNotifyIds_.clear();
    u32 pos = 0;
    for (pos = 0; pos < notifySize; pos++) {
        uint32_t notifyId;
        binaryStream >> notifyId;
        remoteDpuNotifyIds_.push_back(notifyId);
    }
    HCCL_INFO("[%s::%s] unpack dpuNotify", channelClassName_, __func__);
    return HCCL_SUCCESS;
}

HcclResult HostCpuRoceChannel::RmtBufferVecUnpackProc(Hccl::BinaryStream& binaryStream)
{
    u32 rmtNum;
    binaryStream >> rmtNum;

    HCCL_INFO("[HostCpuRoceChannel::%s] bufferNum_=%u, rmtNum=%u", __func__, bufferNum_, rmtNum);

    // 对端声明的buffer数量不可信，超过上限时拒绝，防止直接resize导致超大内存申请
    CHK_PRT_RET(
        rmtNum > MAX_BUFFER_NUM,
        HCCL_ERROR("[HostCpuRoceChannel::%s] rmtNum[%u] exceeds maxNum[%u]", __func__, rmtNum, MAX_BUFFER_NUM),
        HCCL_E_PARA);

    rmtRmaBuffers_.resize(rmtNum);
    for (u32 i = 0; i < rmtNum; i++) {
        u32 pos;
        binaryStream >> pos;
        if (pos >= rmtNum) {
            HCCL_ERROR("[HostCpuRoceChannel::%s] pos=%u out of range (rmtNum=%u)", __func__, pos, rmtNum);
            return HCCL_E_INTERNAL;
        }
        Hccl::ExchangeRdmaBufferDto dto;
        dto.Deserialize(binaryStream);

        HCCL_INFO("[HostCpuRoceChannel::%s] pos=%u, dto %s", __func__, pos, dto.Describe().c_str());
        EXCEPTION_CATCH(
            rmtRmaBuffers_[pos] = std::make_unique<Hccl::RemoteRdmaRmaBuffer>(local_.rdmaHandle, dto),
            HCCL_ERROR(
                "[HostCpuRoceChannel::%s] make_unique<Hccl::RemoteRdmaRmaBuffer> throws an exception!", __func__);
            return HCCL_E_INTERNAL);
    }

    return HCCL_SUCCESS;
}

HcclResult HostCpuRoceChannel::ConnVecUnpackProc(Hccl::BinaryStream& binaryStream)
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

    uint32_t localQpNum = channelDesc_.roceAttr.queueNum;
    binaryStream >> channelDesc_.roceAttr.queueNum;
    if (localQpNum != channelDesc_.roceAttr.queueNum) {
        HCCL_ERROR(
            "[%s::%s] localQpNum[%u] is not equal to remoteQpNum[%u]", channelClassName_, __func__, localQpNum,
            channelDesc_.roceAttr.queueNum);
        channelStatus_ = ChannelStatus::FAILED;
        return HCCL_E_ROCE_CONNECT;
    }

    rmtConnDtos_.resize(rmtConnNum);
    for (u32 i = 0; i < rmtConnNum; i++) {
        u32 pos;
        binaryStream >> pos;
        binaryStream >> channelDesc_.roceAttr.retryCnt;
        binaryStream >> channelDesc_.roceAttr.retryInterval;
        binaryStream >> channelDesc_.roceAttr.sl;
        binaryStream >> channelDesc_.roceAttr.tc;
        rmtConnDtos_[i].Deserialize(binaryStream);
    }

    return HCCL_SUCCESS;
}

std::vector<Hccl::QpInfo> HostCpuRoceChannel::GetQpInfos() const
{
    std::vector<Hccl::QpInfo> qpInfos;
    for (auto& rdmaConn : connections_) {
        qpInfos.emplace_back(rdmaConn->GetQpInfo());
    }
    return qpInfos;
}

HcclResult HostCpuRoceChannel::ExchangeCapability()
{
    HCCL_INFO("[Hybrid][%s::%s] Starting capability exchange", channelClassName_, __func__);

    // 拆步：capabilitySendDone_ 0=发能力 1=收能力；单次尝试，EAGAIN 即返回，进度保留跨步推进
    if (capabilitySendDone_ == 0) {
        // 本地能力信息
        localCapability_.InitDefaults();
        localCapability_.nicDeploy = NICDeployment::NIC_DEPLOYMENT_HOST;
        localCapability_.commStack = CommStackType::COMM_STACK_HOST_CPU_ROCE;

        HcclResult capRet = capabilityTransfer_.StepSend(local_.socket, &localCapability_, sizeof(localCapability_));
        if (capRet == HCCL_E_AGAIN) {
            return HCCL_E_AGAIN;
        }
        CHK_RET(capRet);
        HCCL_INFO(
            "[Hybrid][%s::%s] Sent capability, version=%u", channelClassName_, __func__, localCapability_.version);
        capabilitySendDone_ = 1;
    }
    // 接收对端能力（拆步接收，进度保留）
    HcclResult recvRet = capabilityTransfer_.StepRecv(local_.socket, &recvCapability_, sizeof(recvCapability_));
    if (recvRet == HCCL_E_AGAIN) {
        return HCCL_E_AGAIN;
    }
    CHK_RET(recvRet);
    HCCL_INFO("[Hybrid][%s::%s] recvCap success", channelClassName_, __func__);

    // 4. 先检查魔数，如果不对可能是旧版本，需要回退
    if (!RoCECapability::CheckMagic(ReinterpretAs<uint8_t*>(&recvCapability_), sizeof(recvCapability_))) {
        HCCL_WARNING(
            "[Hybrid][%s::%s] Magic mismatch, peer may be old version. "
            "Falling back to native mode.",
            channelClassName_, __func__);
        // 回退到原生模式
        isHybridMode_ = false;
        // 标记为"跳过混合模式协商"，后续流程继续使用原生模式
        remoteCap_.magic = 0; // 标记为无效
        return HCCL_SUCCESS;
    }

    // 5. 魔数正确，解析对端能力
    if (!remoteCap_.Deserialize(ReinterpretAs<uint8_t*>(&recvCapability_), sizeof(recvCapability_))) {
        HCCL_ERROR("[Hybrid][%s::%s] Failed to deserialize capability", channelClassName_, __func__);
        return HCCL_E_PARA;
    }

    // 6. 校验字段有效性
    if (!remoteCap_.Validate()) {
        HCCL_ERROR("[Hybrid][%s::%s] Capability validation failed", channelClassName_, __func__);
        return HCCL_E_INTERNAL;
    }

    // 7. 版本兼容性处理（高版本兼容低版本）
    if (remoteCap_.version > ROCE_CAPABILITY_VERSION) {
        // 对端版本更高，使用本地版本的功能集（最小公分母）
        HCCL_INFO(
            "[Hybrid][%s::%s] Remote version %u > local %u, using local version features", channelClassName_, __func__,
            remoteCap_.version, ROCE_CAPABILITY_VERSION);
    } else if (remoteCap_.version < ROCE_CAPABILITY_VERSION) {
        // 对端版本更低，使用对端版本的功能集（向下兼容）
        HCCL_INFO(
            "[Hybrid][%s::%s] Remote version %u < local %u, using remote version features", channelClassName_, __func__,
            remoteCap_.version, ROCE_CAPABILITY_VERSION);
    }

    isHybridMode_ = (remoteCap_.commStack == CommStackType::COMM_STACK_TRANSPORT_IBVERBS) ? true : false;

    HCCL_INFO(
        "[Hybrid][%s::%s] Capability exchange success, "
        "remote commStack=%u, version=%u, mode=%s",
        channelClassName_, __func__, static_cast<uint8_t>(remoteCap_.commStack), remoteCap_.version,
        isHybridMode_ ? "hybrid" : "normal");
    return HCCL_SUCCESS;
}

HcclResult HostCpuRoceChannel::ExchangeDataHybird()
{
    HCCL_INFO("[Hybrid][%s::%s] Starting hybrid data exchange", channelClassName_, __func__);

    // 注册/打包为一次性 setup：GetStatus 重入只推进 hybridTransfer_ 收发
    if (!hybridSetupDone_) {
        CHK_RET(RegisterUserMemHybird());
        CHK_RET(BuildExchangeDataHybird());
        hybridSetupDone_ = true;
    }

    // 拆步：hybridStep_ 0=发数据 1=收数据；StepTransfer 内部维护偏移，整块完成返回 SUCCESS
    if (hybridStep_ == 0) {
        HcclResult ret = hybridTransfer_.StepSend(local_.socket, exchangeDataForSend_.data(), exchangeDataTotalSize_);
        if (ret == HCCL_E_AGAIN) {
            return HCCL_E_AGAIN;
        }
        CHK_RET(ret);
        exchangeDataForRecv_.resize(exchangeDataTotalSize_);
        hybridStep_ = 1;
    }
    HcclResult ret = hybridTransfer_.StepRecv(local_.socket, exchangeDataForRecv_.data(), exchangeDataTotalSize_);
    if (ret == HCCL_E_AGAIN) {
        return HCCL_E_AGAIN;
    }
    CHK_RET(ret);

    CHK_RET(ParseRecvExchangeDataHybird());

    return HCCL_SUCCESS;
}
HcclResult HostCpuRoceChannel::GetRemoteAddrHybird(hccl::MemType memType, u8*& data, u64& size)
{
    CHK_SAFETY_FUNC_RET(
        memcpy_s(&remoteMemMsg_[static_cast<u32>(memType)], sizeof(hccl::MemMsg), data, sizeof(hccl::MemMsg)));
    data += sizeof(hccl::MemMsg);
    size -= sizeof(hccl::MemMsg);
    return HCCL_SUCCESS;
}

HcclResult HostCpuRoceChannel::ParseRecvExchangeDataHybird()
{
    u8* data = exchangeDataForRecv_.data();
    u64 size = exchangeDataTotalSize_;

    u32 remoteQpNum = 0;
    CHK_SAFETY_FUNC_RET(memcpy_s(ReinterpretAs<void*>(&remoteQpNum), sizeof(u32), data, sizeof(u32)));
    data += sizeof(u32);
    size -= sizeof(u32);

    CHK_RET(GetRemoteAddrHybird(hccl::USER_OUTPUT_MEM, data, size));
    CHK_RET(GetRemoteAddrHybird(hccl::USER_INPUT_MEM, data, size));
    CHK_RET(GetRemoteAddrHybird(hccl::DATA_NOTIFY_MEM, data, size));
    CHK_RET(GetRemoteAddrHybird(hccl::ACK_NOTIFY_MEM, data, size));
    CHK_RET(GetRemoteAddrHybird(hccl::DATA_ACK_NOTIFY_MEM, data, size));

    data += sizeof(u8);
    size -= sizeof(u8);

    if (size != 0) {
        HCCL_ERROR(
            "[%s::%s] HostCpuRoceChannel::ParseRecvExchangeDataHybird: failed to parse exchange data, size=%lld",
            channelClassName_, __func__, size);
        return HCCL_E_INTERNAL;
    }

    Hccl::ExchangeRdmaBufferDto dto(
        ReinterpretAs<u64>(remoteMemMsg_[static_cast<u32>(hccl::USER_OUTPUT_MEM)].addr),
        remoteMemMsg_[static_cast<u32>(hccl::USER_OUTPUT_MEM)].len,
        remoteMemMsg_[static_cast<u32>(hccl::USER_OUTPUT_MEM)].lkey, "HcclBuffer");
    rmtRmaBuffers_.push_back(std::make_unique<Hccl::RemoteRdmaRmaBuffer>(local_.rdmaHandle, dto));

    return HCCL_SUCCESS;
}

constexpr u32 DATA_NOTIFY_ID = 1;     // DATA_NOTIFY_MEM类型使用的notifyId
constexpr u32 ACK_NOTIFY_ID = 0;      // ACK_NOTIFY_MEM类型使用的notifyId
constexpr u32 DATA_ACK_NOTIFY_ID = 2; // DATA_ACK_NOTIFY_MEM类型使用的notifyId
HcclResult HostCpuRoceChannel::BuildExchangeDataHybird()
{
    CHK_RET(BuildExchangeDataLengthHybird());

    exchangeDataForSend_.resize(exchangeDataTotalSize_);

    u8* data = exchangeDataForSend_.data();
    u64 size = exchangeDataTotalSize_;

    u32 qpNum = 1;
    CHK_SAFETY_FUNC_RET(memcpy_s(data, size, ReinterpretAs<void*>(&qpNum), sizeof(u32)));
    data += sizeof(u32);
    size -= sizeof(u32);

    CHK_SAFETY_FUNC_RET(
        memcpy_s(data, size, ReinterpretAs<void*>(&localMemMsg_[hccl::USER_OUTPUT_MEM]), sizeof(hccl::MemMsg)));
    data += sizeof(hccl::MemMsg);
    size -= sizeof(hccl::MemMsg);
    CHK_SAFETY_FUNC_RET(
        memcpy_s(data, size, ReinterpretAs<void*>(&localMemMsg_[hccl::USER_OUTPUT_MEM]), sizeof(hccl::MemMsg)));
    data += sizeof(hccl::MemMsg);
    size -= sizeof(hccl::MemMsg);

    CHK_RET(CreateNotifyValueBufferHybird());
    CHK_RET(CreateNotifyBufferHybird(hccl::DATA_NOTIFY_MEM, DATA_NOTIFY_ID, data, size));
    CHK_RET(CreateNotifyBufferHybird(hccl::ACK_NOTIFY_MEM, ACK_NOTIFY_ID, data, size));
    CHK_RET(CreateNotifyBufferHybird(hccl::DATA_ACK_NOTIFY_MEM, DATA_ACK_NOTIFY_ID, data, size));

    u8 atomicWrite = 1;
    CHK_SAFETY_FUNC_RET(memcpy_s(data, size, ReinterpretAs<void*>(&atomicWrite), sizeof(u8)));
    data += sizeof(u8);
    size -= sizeof(u8);

    if (size != 0) {
        HCCL_ERROR(
            "[%s::%s] HostCpuRoceChannel::BuildExchangeDataHybird, failed to construct exchange data, size=%llu",
            channelClassName_, __func__, size);
        return HCCL_E_INTERNAL;
    }

    return HCCL_SUCCESS;
}

constexpr u32 BUFFER_NUM = 2; // output、input buffer
constexpr u32 NOTIFY_NUM = 3; // 3个Notify
HcclResult HostCpuRoceChannel::BuildExchangeDataLengthHybird()
{
    exchangeDataTotalSize_ = 0;
    exchangeDataTotalSize_ += sizeof(u32);                       // qp数量
    exchangeDataTotalSize_ += sizeof(hccl::MemMsg) * BUFFER_NUM; // output、input buffer
    exchangeDataTotalSize_ += sizeof(hccl::MemMsg) * NOTIFY_NUM; // 3个Notify
    exchangeDataTotalSize_ += sizeof(u8);                        // atomic value
    HCCL_INFO("[%s::%s] ExchangeDataSize:%ld", channelClassName_, __func__, exchangeDataTotalSize_);
    return HCCL_SUCCESS;
}

constexpr u32 DEFAULT_MRINFO_ACCESS = 7;
HcclResult HostCpuRoceChannel::RegisterUserMemHybird()
{
    struct MrInfoT mrInfo = {};
    mrInfo.addr = ReinterpretAs<void*>(localRmaBuffers_[0]->GetAddr());
    mrInfo.size = localRmaBuffers_[0]->GetSize();
    mrInfo.access = DEFAULT_MRINFO_ACCESS;
    auto qpInfo = connections_[0]->GetQpInfo();
    CHK_RET(HrtRaMrReg(qpInfo.qpHandle, &mrInfo));

    localMemMsg_[hccl::USER_OUTPUT_MEM].addr = ReinterpretAs<void*>(localRmaBuffers_[0]->GetAddr());
    localMemMsg_[hccl::USER_OUTPUT_MEM].lkey = mrInfo.lkey;
    localMemMsg_[hccl::USER_OUTPUT_MEM].memType = hccl::USER_OUTPUT_MEM;
    localMemMsg_[hccl::USER_OUTPUT_MEM].len = localRmaBuffers_[0]->GetSize();
    localMemMsg_[hccl::USER_OUTPUT_MEM].notifyId = INVALID_DPU_NOTIFY_ID;

    return HCCL_SUCCESS;
}

HcclResult HostCpuRoceChannel::BuildNotifyWrHybird(const uint32_t remoteNotifyIdx, struct ibv_send_wr& notifRecordWr)
{
    hccl::MemType type = NotifyIdToMemtypeHybird(remoteNotifyIdx);

    notifRecordWr.sg_list->addr = ReinterpretAs<uint64_t>(localMemMsg_[hccl::NOTIFY_SRC_MEM].addr);
    notifRecordWr.sg_list->length = localMemMsg_[hccl::NOTIFY_SRC_MEM].len;
    notifRecordWr.sg_list->lkey = localMemMsg_[hccl::NOTIFY_SRC_MEM].lkey;
    notifRecordWr.opcode = IBV_WR_RDMA_WRITE;
    notifRecordWr.send_flags = IBV_SEND_SIGNALED;
    notifRecordWr.next = nullptr;
    notifRecordWr.num_sge = 1;
    notifRecordWr.wr_id = 0;
    notifRecordWr.wr.rdma.rkey = remoteMemMsg_[type].lkey;
    notifRecordWr.wr.rdma.remote_addr = ReinterpretAs<uint64_t>(remoteMemMsg_[type].addr);

    return HCCL_SUCCESS;
}

constexpr u32 WQE_NUM_STEP = 2; // 增加步长
HcclResult HostCpuRoceChannel::WriteWithNotifyHybrid(void* dst, const void* src, uint64_t len, uint32_t remoteNotifyIdx)
{
    CHK_PTR_NULL(src);
    CHK_PTR_NULL(dst);
    HCCL_INFO("[Hybrid][%s::%s] WriteWithNotifyHybrid start, len=%lu", channelClassName_, __func__, len);

    // 参数校验
    CHK_PRT_RET(
        localRmaBuffers_.empty(), HCCL_ERROR("[Hybrid][%s::%s] localRmaBuffer is Empty", channelClassName_, __func__),
        HCCL_E_ROCE_CONNECT);

    std::vector<Hccl::QpInfo> qpInfo = GetQpInfos();
    CHK_PRT_RET(
        qpInfo.empty(), HCCL_ERROR("[Hybrid][%s::%s] qpInfos is Empty", channelClassName_, __func__),
        HCCL_E_ROCE_CONNECT);

    // 获取本地 buffer 信息
    hccl::MemType type = NotifyIdToMemtypeHybird(remoteNotifyIdx);

    // 校验数据长度
    CHK_PRT_RET(
        len > localRmaBuffers_[0]->GetSize(),
        HCCL_ERROR(
            "[Hybrid][%s::%s] Data length %lu exceeds buffer size %lu", channelClassName_, __func__, len,
            localRmaBuffers_[0]->GetSize()),
        HCCL_E_PARA);

    // 构造发送 WR 链：数据 WR + Notify WR
    struct ibv_send_wr dataWr {};
    struct ibv_send_wr notifyWr {};
    struct ibv_send_wr* badWr = nullptr;
    struct ibv_sge dataSge {};
    struct ibv_sge notifySge {};

    // 1. 数据 WR（RDMA Write）
    dataSge.addr = ReinterpretAs<uint64_t>(src);
    dataSge.length = len;
    dataSge.lkey = localRmaBuffers_[0]->GetLkey();

    dataWr.wr_id = 0;
    dataWr.opcode = IBV_WR_RDMA_WRITE;
    dataWr.send_flags = IBV_SEND_SIGNALED; // 需要 CQE 确认完成
    dataWr.sg_list = &dataSge;
    dataWr.num_sge = 1;
    dataWr.wr.rdma.remote_addr = ReinterpretAs<uint64_t>(dst);
    dataWr.wr.rdma.rkey = rmtRmaBuffers_[0]->GetRkey();

    // 2. Notify WR（写入对端 TransportIbverbs 的 Notify 内存）
    notifySge.addr = ReinterpretAs<uint64_t>(localMemMsg_[hccl::NOTIFY_SRC_MEM].addr);
    notifySge.length = localMemMsg_[hccl::NOTIFY_SRC_MEM].len;
    notifySge.lkey = localMemMsg_[hccl::NOTIFY_SRC_MEM].lkey; // 使用本地 buffer 的 lkey

    notifyWr.wr_id = 1;
    notifyWr.opcode = IBV_WR_RDMA_WRITE;
    notifyWr.send_flags = IBV_SEND_SIGNALED;
    notifyWr.sg_list = &notifySge;
    notifyWr.num_sge = 1;
    // Notify 写入对端 hostNotifyAddr 的偏移位置
    notifyWr.wr.rdma.remote_addr = ReinterpretAs<uint64_t>(remoteMemMsg_[type].addr);
    notifyWr.wr.rdma.rkey = remoteMemMsg_[type].lkey;

    // 链接 WR 链：dataWr -> notifyWr
    dataWr.next = &notifyWr;
    notifyWr.next = nullptr;

    // 3. 下发 WR 链
    int32_t ret = ibv_post_send(qpInfo[0].qp, &dataWr, &badWr);
    CHK_PRT_RET(
        ret != 0, HCCL_ERROR("[Hybrid][%s::%s] ibv_post_send failed, ret=%d", channelClassName_, __func__, ret),
        HCCL_E_NETWORK);

    wqeNums_[0] += WQE_NUM_STEP;

    HCCL_INFO("[Hybrid][%s::%s] WriteWithNotifyHybrid success", channelClassName_, __func__);
    return HCCL_SUCCESS;
}

HcclResult HostCpuRoceChannel::NotifyWaitHybrid(uint32_t localNotifyIdx, uint32_t timeout)
{
    HCCL_INFO("[Hybrid][%s::%s] NotifyWaitHybrid start, idx=%u", channelClassName_, __func__, localNotifyIdx);

    hccl::MemType type = NotifyIdToMemtypeHybird(localNotifyIdx);

    // 使用配置的超时时间和轮询间隔（timeOut单位为秒，默认30s）
    uint32_t pollTimeout = (timeout == 0) ? DEFAULT_NOTIFY_WAIT_TIMEOUT_S : timeout;
    uint32_t pollInterval = 1;

    // 使用原子操作读取 Notify 内存
    std::atomic<uint32_t>* notifyAddr = ReinterpretAs<std::atomic<uint32_t>*>(localMemMsg_[type].addr);
    const uint64_t expectedValue = 1;

    auto startTime = std::chrono::steady_clock::now();
    auto waitTime = std::chrono::seconds(pollTimeout);

    while (true) {
        // 使用原子操作读取，确保内存可见性
        if (notifyAddr->load(std::memory_order_acquire) == expectedValue) {
            // 读取成功后清零，为下一次通知做准备
            notifyAddr->store(0, std::memory_order_release);
            HCCL_INFO("[Hybrid][%s::%s] NotifyWaitHybrid success", channelClassName_, __func__);
            return HCCL_SUCCESS;
        }

        // 检查超时
        if ((std::chrono::steady_clock::now() - startTime) >= waitTime) {
            HCCL_ERROR(
                "[Hybrid][%s::%s] NotifyWaitHybrid timeout, notify idx:%d", channelClassName_, __func__,
                localNotifyIdx);
            return HCCL_E_TIMEOUT;
        }

        SaluSleep(pollInterval);
    }
}

constexpr u32 DEFAULT_LOCAL_NOTIFY_ACCESS = 7;

constexpr u32 DEFAULT_LOCAL_NOTIFY_SIZE = 4;

HcclResult HostCpuRoceChannel::CreateNotifyHybird(hccl::MemType notifyType, uint32_t notifyId)
{
    localNotifyAccess_ = DEFAULT_LOCAL_NOTIFY_ACCESS;
    localNotifySize_ = DEFAULT_LOCAL_NOTIFY_SIZE;

    int8_t* ptr = new (std::nothrow) int8_t[localNotifySize_];
    CHK_PTR_NULL(ptr);

    if (memset_s(ptr, localNotifySize_, 0, localNotifySize_) < 0) {
        HCCL_ERROR("[%s::%s] memset_s failed", channelClassName_, __func__);
        delete[] ptr;
        return HCCL_E_MEMORY;
    }

    struct MrInfoT mrInfo = {};
    mrInfo.addr = ptr;
    mrInfo.size = localNotifySize_;
    mrInfo.access = localNotifyAccess_;
    auto qpInfo = connections_[0]->GetQpInfo();
    if (HrtRaMrReg(qpInfo.qpHandle, &mrInfo) != HCCL_SUCCESS) {
        HCCL_ERROR("[%s::%s] MrReg failed", channelClassName_, __func__);
        delete[] ptr;
        return HCCL_E_MEMORY;
    }

    localMemMsg_[notifyType].addr = ptr;
    localMemMsg_[notifyType].lkey = mrInfo.lkey;
    localMemMsg_[notifyType].memType = notifyType;
    localMemMsg_[notifyType].len = localNotifySize_;
    localMemMsg_[notifyType].notifyId = notifyId;

    return HCCL_SUCCESS;
}

HcclResult HostCpuRoceChannel::CreateNotifyValueBufferHybird()
{
    if (CreateNotifyHybird(hccl::MemType::NOTIFY_SRC_MEM, hccl::MemType::NOTIFY_SRC_MEM) != HCCL_SUCCESS) {
        HCCL_ERROR(
            "[%s::%s] Create host notify fail, type=%d", channelClassName_, __func__, hccl::MemType::NOTIFY_SRC_MEM);
        return HCCL_E_MEMORY;
    }
    *ReinterpretAs<uint32_t*>(localMemMsg_[hccl::MemType::NOTIFY_SRC_MEM].addr) = 1;
    return HCCL_SUCCESS;
}

HcclResult
HostCpuRoceChannel::CreateNotifyBufferHybird(hccl::MemType notifyType, uint32_t notifyId, u8*& data, u64& size)
{
    if (CreateNotifyHybird(notifyType, notifyId) != HCCL_SUCCESS) {
        HCCL_ERROR("[%s::%s] Create host notify buffer fail, type=%d", channelClassName_, __func__, notifyType);
        return HCCL_E_MEMORY;
    }

    CHK_SAFETY_FUNC_RET(memcpy_s(data, size, ReinterpretAs<void*>(&localMemMsg_[notifyType]), sizeof(hccl::MemMsg)));

    data += sizeof(hccl::MemMsg);
    size -= sizeof(hccl::MemMsg);

    return HCCL_SUCCESS;
}

hccl::MemType HostCpuRoceChannel::NotifyIdToMemtypeHybird(uint32_t remoteNotifyIdx) const
{
    if (remoteNotifyIdx == 0) {
        return hccl::MemType::ACK_NOTIFY_MEM;
    } else {
        return hccl::MemType::DATA_NOTIFY_MEM;
    }

    return hccl::MemType::DATA_NOTIFY_MEM;
}

constexpr u32 GET_QP_SLEEP_TIME = 1000;

HcclResult HostCpuRoceChannel::ConnectSingleQpHybrid(std::function<bool()> needStop)
{
    auto qpInfo = connections_[0]->GetQpInfo();
    bool hasSocket = (local_.socket != nullptr);
    if (!hasSocket) {
        CHK_RET(GetSocketMgr(local_.devicePhyId).GetSocket(*local_.socketConfig, local_.socket));
    }
    CHK_RET(HrtRaQpConnectAsync(qpInfo.qpHandle, local_.socket->GetFdHandle(), needStop));

    // 查询QP建链是否成功
    s32 qpStatus = 0;
    s32 raRet = 0;
    constexpr uint32_t timeoutSec = 120;
    constexpr auto timeout = std::chrono::seconds(timeoutSec);
    auto startTime = std::chrono::steady_clock::now();
    HCCL_INFO("[%s::%s] HostCpuRoceChannel: waiting for qp status ready...", channelClassName_, __func__);
    while (true) {
        CHK_PRT_RET(
            needStop(),
            HCCL_ERROR("[%s::%s] Terminating operation due to external request", channelClassName_, __func__),
            HCCL_E_INTERNAL);

        if ((std::chrono::steady_clock::now() - startTime) >= timeout) {
            HCCL_ERROR(
                "[%s::%s] get qp status timeout_=[%lld s], qp_status=[%d]", channelClassName_, __func__, timeout,
                qpStatus);
            if (!hasSocket) {
                GetSocketMgr(local_.devicePhyId).PutSocket(local_.socketConfig, local_.socket);
            }
            return HCCL_E_TIMEOUT;
        }
        raRet = hrtGetRaQpStatus(qpInfo.qpHandle, &qpStatus);
        if ((raRet == 0) && (qpStatus == 1)) { // 为1时，qp 建链成功
            HCCL_INFO("[%s::%s] In link ibv, QP get status success.", channelClassName_, __func__);
            break;
        } else {
            SaluSleep(GET_QP_SLEEP_TIME);
        }
    }
    if (!hasSocket) {
        GetSocketMgr(local_.devicePhyId).PutSocket(local_.socketConfig, local_.socket);
    }
    return HCCL_SUCCESS;
}

HcclResult HostCpuRoceChannel::IbvPostRecv() const
{
    std::vector<Hccl::QpInfo> qpInfo = GetQpInfos();
    CHK_PRT_RET(qpInfo.empty(), HCCL_ERROR("[HostCpuRoceChannel::%s] qpInfos is Empty", __func__), HCCL_E_ROCE_CONNECT);
    CHK_PRT_RET(
        localRmaBuffers_.empty(), HCCL_ERROR("[HostCpuRoceChannel::%s] localRmaBuffer is Empty", __func__),
        HCCL_E_ROCE_CONNECT);
    CHK_PRT_RET(
        rmtRmaBuffers_.empty(), HCCL_ERROR("[HostCpuRoceChannel::%s] rmtRmaBuffers is Empty", __func__),
        HCCL_E_ROCE_CONNECT);

    // 准备wr
    for (uint32_t i = 0; i < qpInfo.size(); i++) {
        ibv_recv_wr recvWr{};
        ibv_recv_wr* recvbadWr = nullptr;
        ibv_sge recvsgList{};
        recvsgList.addr = localRmaBuffers_[0]->GetBufferInfo().first
                          + MEM_BLOCK_SIZE * i; // 本端起始地址，cclbuffer最小为1MB，足够使用
        recvsgList.length = MEM_BLOCK_SIZE;
        recvsgList.lkey = localRmaBuffers_[0]->GetLkey(); // 本端的访问秘钥
        recvWr.wr_id = i;
        recvWr.sg_list = &recvsgList;
        recvWr.next = nullptr;
        recvWr.num_sge = 1;

        int32_t ret = ibv_post_recv(qpInfo[i].qp, &recvWr, &recvbadWr);
        CHK_PRT_RET(
            ret == ENOMEM,
            HCCL_WARNING(
                "[%s::%s] post recv wqe overflow. ret:%d, "
                "badWr->wr_id[%llu], badWr->sg_list->addr[%llu]",
                channelClassName_, __func__, ret, recvbadWr->wr_id, recvbadWr->sg_list->addr),
            HCCL_E_AGAIN);

        CHK_PRT_RET(
            ret != 0,
            HCCL_ERROR(
                "[%s::%s] ibv_post_recv failed. ret:%d, "
                "badWr->wr_id[%llu], badWr->sg_list->addr[%llu]",
                channelClassName_, __func__, ret, recvbadWr->wr_id, recvbadWr->sg_list->addr),
            HCCL_E_NETWORK);
    }

    return HCCL_SUCCESS;
}

HcclResult HostCpuRoceChannel::PrepareNotifyWrResource(
    uint32_t qpIdx, const uint64_t len, const uint32_t remoteNotifyIdx, struct ibv_send_wr& notifyRecordWr,
    Hccl::TaskParam& taskParam) const
{
    taskParam.beginTime = hcomm::GetProfCycleTime();
    if (remoteNotifyIdx >= remoteDpuNotifyIds_.size()) {
        HCCL_ERROR(
            "[HostCpuRoceChannel::%s] remoteNotifyIdx[%u] out of the range of remoteDpuNotifyIds_[%zu].", __func__,
            remoteNotifyIdx, remoteDpuNotifyIds_.size());
        return HCCL_E_PARA;
    }
    uint32_t dpuNotifyId = remoteDpuNotifyIds_[remoteNotifyIdx];

    CHK_PRT_RET(
        localRmaBuffers_.empty(), HCCL_ERROR("[HostCpuRoceChannel::%s] localRmaBuffer is Empty", __func__),
        HCCL_E_ROCE_CONNECT);
    CHK_PRT_RET(
        rmtRmaBuffers_.empty(), HCCL_ERROR("[HostCpuRoceChannel::%s] rmtRmaBuffers is Empty", __func__),
        HCCL_E_ROCE_CONNECT);

    // 构造send_WR
    notifyRecordWr.sg_list->addr = localRmaBuffers_[0]->GetBufferInfo().first; // 本端起始地址
    notifyRecordWr.sg_list->length = 0;                                        // 取的本端长度
    notifyRecordWr.sg_list->lkey = localRmaBuffers_[0]->GetLkey();             // 本端的访问秘钥
    notifyRecordWr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
    notifyRecordWr.send_flags = IBV_SEND_SIGNALED;
    notifyRecordWr.imm_data = dpuNotifyId;
    notifyRecordWr.next = nullptr;
    notifyRecordWr.num_sge = 1;
    notifyRecordWr.wr_id = qpIdx; // 用户定义工作请求id，建议：设为有意义的值
    notifyRecordWr.wr.rdma.rkey = rmtRmaBuffers_[0]->GetRkey();                               // 远端秘钥
    notifyRecordWr.wr.rdma.remote_addr = static_cast<uint64_t>(rmtRmaBuffers_[0]->GetAddr()); // 远端地址

    taskParam.taskType = Hccl::TaskParamType::TASK_DPU_INLINE_WRITE;
    taskParam.taskPara.DMA.dst = ReinterpretAs<void*>(static_cast<uint64_t>(rmtRmaBuffers_[0]->GetAddr()));
    taskParam.taskPara.DMA.size = len;
    taskParam.taskPara.DMA.notifyID = dpuNotifyId;
    taskParam.taskPara.DMA.notifyValue = 1;
    taskParam.taskPara.DMA.linkType = Hccl::DfxLinkType::ROCE;
    taskParam.taskPara.DMA.dmaOp = Hccl::DmaOp::HCCL_DMA_WRITE;
    return HCCL_SUCCESS;
}

HcclResult HostCpuRoceChannel::PrepareReduceWrResource(
    const void* dst, const void* src, const uint64_t len, const bool withNotify, const uint32_t dpuNotifyId,
    const uint32_t lkey, const size_t rmtIdx, struct ibv_send_wr& reduceWr) const
{
    CHK_PRT_RET(
        len > UINT32_MAX, HCCL_ERROR("[HostCpuRoceChannel::%s] the len[%llu] exceeds the size of u32.", __func__, len),
        HCCL_E_PARA);

    reduceWr.sg_list->addr = ReinterpretAs<uint64_t>(src); // 本端起始地址
    reduceWr.sg_list->length = static_cast<uint32_t>(len);
    reduceWr.sg_list->lkey = lkey; // 本端的访问秘钥

    // inline-reduce write 的 opcode 定义见文件头部（取自 RoCE 驱动 ULD 接口）
    reduceWr.opcode = static_cast<ibv_wr_opcode>(
        withNotify ? ROCE_WR_INLINE_REDUCE_OVER_WRITE_WITH_IMM : ROCE_WR_INLINE_REDUCE_OVER_WRITE);
    // 同一 QP 内 WR 天然保序，中间片无需完成通知；只有携带 notify 的尾片置 SIGNALED|FENCE，
    // 逐片置标志会让 CQE 数随分片数线性增长，放大 WaitForWqeCompletion 的轮询开销
    reduceWr.send_flags
        = withNotify ? (static_cast<uint32_t>(IBV_SEND_SIGNALED) | static_cast<uint32_t>(IBV_SEND_FENCE)) : 0U;
    reduceWr.next = nullptr;
    reduceWr.num_sge = 1;
    reduceWr.wr_id = 0;
    // 字节序由驱动 ibv_ext_post_send 内部统一转换，此处只做位域打包
    reduceWr.imm_data = withNotify ? ((dpuNotifyId & WRITE_NOTIFY_OFFSET_MASK) | WRITE_NOTIFY_VALUE_RECORD) : 0;
    reduceWr.wr.rdma.rkey = rmtRmaBuffers_[rmtIdx]->GetRkey();
    reduceWr.wr.rdma.remote_addr = ReinterpretAs<uint64_t>(dst);
    return HCCL_SUCCESS;
}

HcclResult HostCpuRoceChannel::PostReduceOp(const ReduceOpCtx& ctx)
{
    // elemSize 为 0 时下方除法会先触发异常，校验必须前移
    CHK_PRT_RET(
        ctx.elemSize == 0, HCCL_ERROR("[HostCpuRoceChannel::%s] elemSize is 0, invalid reduce param.", ctx.caller),
        HCCL_E_PARA);
    // 单 WR 长度按元素对齐，避免把一个 reduce 元素拆到两个 WR
    const uint64_t maxReduceChunk = (maxMsgSize_ / ctx.elemSize) * ctx.elemSize;
    CHK_PRT_RET(
        maxReduceChunk == 0,
        HCCL_ERROR(
            "[HostCpuRoceChannel::%s] maxMsgSize_[%llu] is smaller than elemSize[%llu].", ctx.caller, maxMsgSize_,
            ctx.elemSize),
        HCCL_E_INTERNAL);

    // 调用方保证 len > 0（len 为 0 在 WriteReduceWithNotify 参数校验中已拦截）
    const uint64_t wrNum = DivCeil(ctx.len, maxReduceChunk);

    for (uint64_t i = 0; i < wrNum; ++i) {
        const uint64_t offset = i * maxReduceChunk;
        const uint64_t wrLen = std::min(maxReduceChunk, ctx.len - offset);
        const bool isTail = (i + 1 == wrNum);

        struct ibv_send_wr reduceWr {};
        struct ibv_sge sgList {};
        reduceWr.sg_list = &sgList;
        CHK_RET(PrepareReduceWrResource(
            static_cast<const char*>(ctx.remoteAddr) + offset, static_cast<const char*>(ctx.localAddr) + offset, wrLen,
            isTail, ctx.dpuNotifyId, ctx.lkey, ctx.rmtIdx, reduceWr));

        const PostExtAttr extAttr{ctx.mappedReduceOp, ctx.mappedReduceType, isTail};
        HcclResult sendRet = PostAndCheckSendExt(ctx.qpRef.qp, ctx.qpRef.idx, ctx.caller, reduceWr, extAttr);
        if (sendRet != HCCL_SUCCESS) {
            if (sendRet == HCCL_E_AGAIN) {
                HCCL_WARNING("[%s::%s] call trace: hcclRet -> %d", channelClassName_, ctx.caller, sendRet);
            } else {
                HCCL_ERROR("[%s::%s] call trace: hcclRet -> %d", channelClassName_, ctx.caller, sendRet);
            }
            return sendRet;
        }
        ctx.anyPosted = true;
        HCCL_DEBUG(
            "[HostCpuRoceChannel::%s] SUCCESS. qpIdx[%u], offset[0x%llx], wrLen[0x%llx], isTail[%d].", __func__,
            ctx.qpRef.idx, offset, wrLen, static_cast<int>(isTail));
    }
    return HCCL_SUCCESS;
}

HcclResult HostCpuRoceChannel::WriteReduceWithNotify(
    void* dst, const void* src, const uint64_t len, const HcclDataType dataType, const HcclReduceOp reduceOp,
    const uint32_t remoteNotifyIdx)
{
    CHK_PTR_NULL(src);
    CHK_PTR_NULL(dst);

    const std::vector<Hccl::QpInfo> qpInfo = GetQpInfos();
    uint32_t dpuNotifyId = 0;
    CHK_RET(CheckWriteReducePrecondition(__func__, qpInfo, remoteNotifyIdx, dpuNotifyId));

    // 映射并校验 reduce 数据类型/操作；长度需按元素大小对齐，非法参数直接返回
    uint8_t mappedReduceType = 0;
    uint8_t mappedReduceOp = 0;
    uint32_t elemSize = 0;
    CHK_RET(MapAndCheckReduceParam(__func__, dataType, reduceOp, len, mappedReduceType, mappedReduceOp, elemSize));

    // 整段 [src, len)/[dst, len) 必须在同一个已注册 buffer 内，循环前一次性校验，
    // 避免部分分片已下发后才因 buffer 归属失败（残留 WR 未 drain 且 notify 缺失）；
    // localBuffer 存活覆盖整个下发过程，endpoint 侧注销不回收在途记录
    std::shared_ptr<Hccl::LocalRdmaRmaBuffer> localBuffer;
    size_t rmtIdx = 0;
    CHK_RET(FindLocalBuffer(ReinterpretAs<uint64_t>(src), len, localBuffer));
    CHK_RET(FindRemoteBuffer(ReinterpretAs<uint64_t>(dst), len, rmtIdx));

    // 整个 write-reduce-with-notify 任务只上报一次 DFX
    Hccl::TaskParam taskParam = BuildWriteReduceTaskParam(dst, src, len, dpuNotifyId, reduceOp, dataType);
    const HcclResult ret = PostWriteReduceChunks(
        __func__, qpInfo, src, dst, len, elemSize, mappedReduceOp, mappedReduceType, dpuNotifyId,
        localBuffer->GetLkey(), rmtIdx);
    (void)ReportDfxTaskEnd(taskParam, ret != HCCL_SUCCESS);
    return ret;
}

HcclResult HostCpuRoceChannel::CheckWriteReducePrecondition(
    const char* caller, const std::vector<Hccl::QpInfo>& qpInfo, const uint32_t remoteNotifyIdx,
    uint32_t& dpuNotifyId) const
{
    CHK_PRT_RET(
        maxMsgSize_ == 0, HCCL_ERROR("[HostCpuRoceChannel::%s] maxMsgSize_ is 0, channel not initialized", caller),
        HCCL_E_INTERNAL);
    CHK_PRT_RET(qpInfo.empty(), HCCL_ERROR("[HostCpuRoceChannel::%s] qpInfos is Empty", caller), HCCL_E_ROCE_CONNECT);
    CHK_PRT_RET(
        isHybridMode_,
        HCCL_ERROR("[HostCpuRoceChannel::%s] hybrid mode does not support write-reduce-with-notify.", caller),
        HCCL_E_NOT_SUPPORT);
    CHK_PRT_RET(
        rmtRmaBuffers_.empty(), HCCL_ERROR("[HostCpuRoceChannel::%s] rmtRmaBuffers is Empty", caller),
        HCCL_E_ROCE_CONNECT);
    CHK_PRT_RET(
        remoteNotifyIdx >= remoteDpuNotifyIds_.size(),
        HCCL_ERROR(
            "[HostCpuRoceChannel::%s] remoteNotifyIdx[%u] out of the range of remoteDpuNotifyIds_[%zu].", caller,
            remoteNotifyIdx, remoteDpuNotifyIds_.size()),
        HCCL_E_PARA);
    dpuNotifyId = remoteDpuNotifyIds_[remoteNotifyIdx];
    return HCCL_SUCCESS;
}

HcclResult HostCpuRoceChannel::MapAndCheckReduceParam(
    const char* caller, const HcclDataType dataType, const HcclReduceOp reduceOp, const uint64_t len,
    uint8_t& mappedReduceType, uint8_t& mappedReduceOp, uint32_t& elemSize) const
{
    mappedReduceType = MapReduceDataType(dataType);
    mappedReduceOp = MapReduceOpType(reduceOp);
    elemSize = GetReduceElemSize(mappedReduceType);
    CHK_PRT_RET(
        elemSize == 0 || mappedReduceOp == REDUCE_MAPPING_INVALID || len == 0 || (len % elemSize) != 0,
        HCCL_ERROR(
            "[HostCpuRoceChannel::%s] invalid reduce param, dataType[%d], reduceOp[%d], len[%llu], elemSize[%u].",
            caller, dataType, reduceOp, len, elemSize),
        HCCL_E_PARA);
    const uint64_t maxReduceChunk = (maxMsgSize_ / elemSize) * elemSize; // 按元素对齐的单块最大长度
    CHK_PRT_RET(
        maxReduceChunk == 0,
        HCCL_ERROR(
            "[HostCpuRoceChannel::%s] maxMsgSize_[%llu] is smaller than elemSize[%u].", caller, maxMsgSize_, elemSize),
        HCCL_E_INTERNAL);
    return HCCL_SUCCESS;
}

Hccl::TaskParam HostCpuRoceChannel::BuildWriteReduceTaskParam(
    void* dst, const void* src, const uint64_t len, const uint32_t dpuNotifyId, const HcclReduceOp reduceOp,
    const HcclDataType dataType) const
{
    Hccl::TaskParam taskParam{};
    taskParam.beginTime = hcomm::GetProfCycleTime();
    taskParam.taskType = Hccl::TaskParamType::TASK_DPU_WRITE_REDUCE_WITH_NOTIFY;
    taskParam.taskPara.Reduce.src = src;
    taskParam.taskPara.Reduce.dst = dst;
    taskParam.taskPara.Reduce.size = len;
    taskParam.taskPara.Reduce.notifyID = dpuNotifyId;
    taskParam.taskPara.Reduce.notifyValue = 1;
    taskParam.taskPara.Reduce.linkType = Hccl::DfxLinkType::ROCE;
    taskParam.taskPara.Reduce.reduceOp = reduceOp;
    taskParam.taskPara.Reduce.dataType = dataType;
    return taskParam;
}

HcclResult HostCpuRoceChannel::PostWriteReducePerQp(
    const char* caller, const QpRef& qpRef, const void* localAddr, const void* remoteAddr, const uint64_t chunkLen,
    const uint32_t elemSize, const uint8_t mappedReduceOp, const uint8_t mappedReduceType, const uint32_t dpuNotifyId,
    const uint32_t lkey, const size_t rmtIdx, bool& anyPosted)
{
    if (chunkLen != 0) {
        // 第二级切片：本 QP 内按 maxReduceChunk 切分，尾片携带 notify
        ReduceOpCtx ctx{caller,           qpRef,       localAddr, remoteAddr, chunkLen, elemSize, mappedReduceOp,
                        mappedReduceType, dpuNotifyId, lkey,      rmtIdx,     anyPosted};
        return PostReduceOp(ctx);
    }
    // 分配不到数据的 QP 改走普通 WRITE_WITH_IMM（原始 opcode），只传递 notify；整段 len==0 已在前置校验返回
    const HcclResult sendRet = PostRdmaMemOp(
        PostRdmaOpCtx{caller, IBV_WR_RDMA_WRITE_WITH_IMM, qpRef, localAddr, remoteAddr, 0, dpuNotifyId, lkey, rmtIdx});
    if (sendRet == HCCL_SUCCESS) {
        anyPosted = true;
    }
    return sendRet;
}

HcclResult HostCpuRoceChannel::PostWriteReduceChunks(
    const char* caller, const std::vector<Hccl::QpInfo>& qpInfo, const void* localAddr, const void* remoteAddr,
    const uint64_t len, const uint32_t elemSize, const uint8_t mappedReduceOp, const uint8_t mappedReduceType,
    const uint32_t dpuNotifyId, const uint32_t lkey, const size_t rmtIdx)
{
    // 将阈值下限（Byte）按元素大小换算为元素个数，计算用于发送数据的QP数量usedQpNum与每个QP发送的元素个数chunkElemsPerQp
    // 确保len>=qpThreshold时usedQpNum个QP发送的数据均不小于qpThreshold
    const uint64_t units = len / elemSize;
    const uint64_t qpNum = static_cast<uint64_t>(qpInfo.size());
    uint64_t usedQpNum = qpNum;
    uint64_t chunkElemsPerQp = std::max<uint64_t>(1, DivCeil(units, qpNum));
    if (channelDesc_.roceAttr.qpThreshold != 0ULL) {
        const uint64_t minElemsPerQp = DivCeil(channelDesc_.roceAttr.qpThreshold, elemSize);
        usedQpNum = std::min<uint64_t>(qpNum, std::max<uint64_t>(1ULL, units / minElemsPerQp));
        chunkElemsPerQp = units / usedQpNum;
    }
    uint64_t offset = 0;
    // inline-reduce 不是幂等操作：一旦有 WR 成功下发，后续失败不能再向上返回 E_AGAIN，
    // 否则上层重放会对同一区间重复规约并重复递增 notify
    bool anyPosted = false;
    for (uint32_t i = 0; i < qpNum; ++i) {
        // 前usedQpNum-1个QP各承接chunkElemsPerQp个元素的数据，最后一个QP承接余量；
        // usedQpNum>1时每个有数据QP的数据量不小于qpThreshold。min仅兜底qpThreshold==0时len不足以均分的旧行为，启用阈值时不会生效
        uint64_t chunkLen = 0ULL;
        if (i + 1 < usedQpNum) {
            chunkLen = std::min(chunkElemsPerQp * elemSize, len - offset);
        } else if (i + 1 == usedQpNum) {
            chunkLen = len - offset;
        }
        const QpRef qpRef{i, qpInfo[i].qp};
        const HcclResult sendRet = PostWriteReducePerQp(
            caller, qpRef, static_cast<const char*>(localAddr) + offset, static_cast<const char*>(remoteAddr) + offset,
            chunkLen, elemSize, mappedReduceOp, mappedReduceType, dpuNotifyId, lkey, rmtIdx, anyPosted);
        if (sendRet != HCCL_SUCCESS) {
            if (sendRet == HCCL_E_AGAIN && anyPosted) {
                HCCL_ERROR(
                    "[%s::%s] post send returns HCCL_E_AGAIN after partial WRs posted, "
                    "inline-reduce is not replayable, return HCCL_E_NETWORK. qpIdx[%u], offset[0x%llx].",
                    channelClassName_, caller, i, offset);
                return HCCL_E_NETWORK;
            }
            return sendRet;
        }
        offset += chunkLen;
    }
    return HCCL_SUCCESS;
}

HcclResult HostCpuRoceChannel::ExtPostSend(
    struct ibv_qp* qp, struct ibv_send_wr& wr, uint8_t mappedReduceOp, uint8_t mappedReduceType,
    struct ibv_send_wr** badWr, int& driverRet) const
{
    IbvExtPostSendFunc extPostSend = GetIbvExtPostSendFunc();
    if (extPostSend == nullptr) {
        return HCCL_E_NOT_SUPPORT;
    }

    ibvExtPostSend::ExtAttr extAttr{};
    extAttr.reduceOp = mappedReduceOp;
    extAttr.reduceType = mappedReduceType;
    driverRet = extPostSend(qp, &wr, badWr, &extAttr);
    return HCCL_SUCCESS;
}

HcclResult HostCpuRoceChannel::PostAndCheckSendExt(
    struct ibv_qp* qp, const uint32_t qpIdx, const char* caller, struct ibv_send_wr& wr, const PostExtAttr& attr)
{
    // 本函数按 WR 逐个调用，日志保持 DEBUG，避免大消息分片时 INFO 洪泛
    HCCL_DEBUG(
        "[HostCpuRoceChannel::%s] ENTER. caller[%s], qpIdx[%u], mappedReduceOp[%u], mappedReduceType[%u].", __func__,
        caller, qpIdx, static_cast<unsigned int>(attr.reduceOp), static_cast<unsigned int>(attr.reduceType));
    struct ibv_send_wr* badWr = nullptr;
    s32 ret = 0;
    HcclResult callRet = ExtPostSend(qp, wr, attr.reduceOp, attr.reduceType, &badWr, ret);
    CHK_PRT_RET(
        callRet != HCCL_SUCCESS, HCCL_ERROR("[HostCpuRoceChannel::%s] ibv_ext_post_send is not available.", caller),
        callRet);

    HCCL_DEBUG(
        "[HostCpuRoceChannel::%s] ibv_ext_post_send ret[%d], caller[%s], qpIdx[%u].", __func__, ret, caller, qpIdx);
    if (ret != 0 && badWr == nullptr) {
        HCCL_ERROR("[HostCpuRoceChannel::%s] ibv_ext_post_send failed while badWr is nullptr", caller);
        return HCCL_E_INTERNAL;
    }
    CHK_PRT_RET(
        ret == ENOMEM,
        HCCL_WARNING(
            "[HostCpuRoceChannel::%s] post send wqe overflow. ret:%d, "
            "badWr->wr_id[%llu], badWr->sg_list->addr[%llu], badWr->wr.rdma.remote_addr[%llu]",
            caller, ret, badWr->wr_id, badWr->sg_list->addr, badWr->wr.rdma.remote_addr),
        HCCL_E_AGAIN);
    CHK_PRT_RET(
        ret != 0,
        HCCL_ERROR(
            "[HostCpuRoceChannel::%s] ibv_ext_post_send failed. ret:%d, "
            "badWr->wr_id[%llu], badWr->sg_list->addr[%llu], badWr->wr.rdma.remote_addr[%llu], reduceOp[%u], "
            "reduceType[%u]",
            caller, ret, badWr->wr_id, badWr->sg_list->addr, badWr->wr.rdma.remote_addr, attr.reduceOp,
            attr.reduceType),
        HCCL_E_NETWORK);
    // 只有置了 SIGNALED 的 WR 才产生 CQE，wqeNums_ 必须与 CQE 数保持一致
    if (!attr.signaled) {
        return HCCL_SUCCESS;
    }
    CHK_PRT_RET(
        wqeNums_[qpIdx] == INT32_MAX,
        HCCL_ERROR("[HostCpuRoceChannel::%s] wqeNums_[%u] has reached the maximum value of uint32_t.", caller, qpIdx),
        HCCL_E_INTERNAL);
    wqeNums_[qpIdx]++;
    return HCCL_SUCCESS;
}

HcclResult HostCpuRoceChannel::FindLocalBuffer(
    uint64_t addr, uint64_t len, std::shared_ptr<Hccl::LocalRdmaRmaBuffer>& buffer) const
{
    buffer.reset();
    CHK_PTR_NULL(local_.epPtr);
    std::shared_ptr<Hccl::LocalRmaBuffer> localBuffer;
    // 查账失败带 addr/len 上下文（对齐 FindRemoteBuffer 诊断粒度）：便于定位未记账/已注销句柄
    HcclResult findRet = local_.epPtr->FindLocalBuffer(addr, len, localBuffer);
    CHK_PRT_RET(
        findRet != HCCL_SUCCESS,
        HCCL_ERROR(
            "[HostCpuRoceChannel::%s] FAIL. Can not Found Target Buffer addr[0x%llx], len[0x%llx], addr+len[0x%llx]. "
            "channel[0x%llx], localIp[%s].",
            __func__, addr, len, addr + len, ReinterpretAs<uint64_t>(this), local_.dataPlaneAddr.Describe().c_str()),
        findRet);
    CHK_PRT_RET(
        localBuffer == nullptr || localBuffer->GetRmaType() != Hccl::RmaType::RDMA,
        HCCL_ERROR("[HostCpuRoceChannel::%s] endpoint returned an invalid RoCE buffer", __func__), HCCL_E_INTERNAL);
    // CpuRoceEndpoint owns LocalRdmaRmaBuffer records; avoid requiring RTTI across shared libraries.
    buffer = std::static_pointer_cast<Hccl::LocalRdmaRmaBuffer>(localBuffer);
    return HCCL_SUCCESS;
}

HcclResult HostCpuRoceChannel::FindRemoteBuffer(const uint64_t addr, const uint64_t len, size_t& targetIdx) const
{
    uint64_t endAddr = addr + len;
    for (size_t i = 0; i < rmtRmaBuffers_.size(); ++i) {
        CHK_PTR_NULL(rmtRmaBuffers_[i]);
        uint64_t bufAddr = static_cast<uint64_t>(rmtRmaBuffers_[i]->GetAddr());
        uint64_t bufSize = rmtRmaBuffers_[i]->GetSize();
        uint64_t bufEndAddr = bufAddr + bufSize;
        if (addr >= bufAddr && endAddr <= bufEndAddr) {
            targetIdx = i;
            return HCCL_SUCCESS;
        }
    }
    HCCL_ERROR(
        "[HostCpuRoceChannel::%s] FAIL. Can not Found Target Buffer addr[0x%llx], len[0x%llx], addr+len[0x%llx]. "
        "channel[0x%llx], remoteIp[%s].",
        __func__, addr, len, endAddr, ReinterpretAs<uint64_t>(this), remote_.dataPlaneAddr.Describe().c_str());
    return HCCL_E_NOT_FOUND;
}

HcclResult HostCpuRoceChannel::ReclaimWqeOnOverflow(const Hccl::QpInfo& qpInfo, uint32_t qpIdx, const char* caller)
{
    CHK_RET(CheckQpInfoForPolling(qpInfo, qpIdx));
    std::vector<struct ibv_wc> wc(WQE_OVERFLOW_POLL_CQE_NUM);
    // timeout 减 5 秒，防止上层误报超时导致 DPU 错误报不上来
    const uint64_t execTimeout = Hccl::EnvConfig::GetInstance().GetRtsConfig().GetExecTimeOut();
    const uint64_t actualTimeoutSec = (execTimeout > 5) ? (execTimeout - 5) : execTimeout;
    const uint64_t timeoutMs = actualTimeoutSec * 1000ULL;
    const auto timeout = std::chrono::milliseconds(timeoutMs);
    auto startTime = std::chrono::steady_clock::now();
    while (true) {
        if (hccl::IsCpuAbortFlagSet()) {
            HCCL_RUN_INFO(
                "[%s::%s] recv abort request during wqe overflow reclaim, qp[%u] wqeNums[%d].", channelClassName_,
                caller, qpIdx, wqeNums_[qpIdx]);
            return HCCL_E_SUSPENDING;
        }
        // wqe overflow 后一次最多 poll 32 个 CQE，实际 poll 到即扣减 wqeNums_ 并返回继续重试下发
        const int actualNum = IbvPollCq(qpInfo.sendCq, WQE_OVERFLOW_POLL_CQE_NUM, wc.data());
        CHK_RET(CheckPollCqResult(qpInfo, qpIdx, actualNum, wc.data()));
        if (actualNum > 0) {
            wqeNums_[qpIdx] -= actualNum;
            startTime = std::chrono::steady_clock::now();
            return HCCL_SUCCESS;
        }
        CHK_PRT_RET(
            (std::chrono::steady_clock::now() - startTime) >= timeout,
            HCCL_ERROR(
                "[%s::%s] qp[%u] call ibv_poll_cq timeout on wqe overflow, wqeNums[%d].", channelClassName_, caller,
                qpIdx, wqeNums_[qpIdx]),
            HCCL_E_TIMEOUT);
    }
}

HcclResult HostCpuRoceChannel::WaitForWqeCompletion()
{
    const std::vector<Hccl::QpInfo> qpInfo = GetQpInfos();
    CHK_PRT_RET(qpInfo.empty(), HCCL_ERROR("[HostCpuRoceChannel::%s] qpInfos is Empty", __func__), HCCL_E_ROCE_CONNECT);
    uint32_t fenceCount = 0;
    for (uint32_t i = 0; i < qpInfo.size(); i++) {
        if (wqeNums_[i] == 0) {
            fenceCount += 1;
        }
    }
    if (fenceCount == qpInfo.size()) {
        HCCL_INFO("[HostCpuRoceChannel::%s] SUCCESS. elements in wqeNums_ are 0.", __func__);
        return HCCL_SUCCESS;
    }

    // timeout 减 5 秒，防止上层误报超时导致 DPU 错误报不上来
    const uint64_t execTimeout = Hccl::EnvConfig::GetInstance().GetRtsConfig().GetExecTimeOut();
    const uint64_t actualTimeoutSec = (execTimeout > 5) ? (execTimeout - 5) : execTimeout;
    const uint64_t timeoutMs = actualTimeoutSec * 1000ULL;
    for (uint32_t i = 0; i < qpInfo.size(); i++) {
        CHK_RET(WaitForSingleQpWqeCompletion(qpInfo[i], i, timeoutMs));
    }
    return HCCL_SUCCESS;
}

HcclResult
HostCpuRoceChannel::WaitForSingleQpWqeCompletion(const Hccl::QpInfo& qpInfo, uint32_t qpIdx, uint64_t timeoutMs)
{
    CHK_RET(CheckQpInfoForPolling(qpInfo, qpIdx));
    std::vector<struct ibv_wc> wc(wqeNums_[qpIdx]);
    const auto timeout = std::chrono::milliseconds(timeoutMs);
    auto startTime = std::chrono::steady_clock::now();
    while (true) {
        if (hccl::IsCpuAbortFlagSet()) {
            HCCL_RUN_INFO(
                "[%s::%s] recv abort request during wqe wait, qp[%u] remaining wqeNum[%u].", channelClassName_,
                __func__, qpIdx, wqeNums_[qpIdx]);
            return HCCL_E_SUSPENDING;
        }
        const int actualNum = IbvPollCq(qpInfo.sendCq, wqeNums_[qpIdx], wc.data());
        CHK_RET(CheckPollCqResult(qpInfo, qpIdx, actualNum, wc.data()));
        if (actualNum > 0) {
            wqeNums_[qpIdx] -= actualNum;
            if (wqeNums_[qpIdx] == 0) {
                break;
            }
            startTime = std::chrono::steady_clock::now();
        }
        CHK_PRT_RET(
            (std::chrono::steady_clock::now() - startTime) >= timeout,
            HCCL_ERROR(
                "[%s::%s] qp[%u] call ibv_poll_cq timeout, remaining wqeNum[%u].", channelClassName_, __func__, qpIdx,
                wqeNums_[qpIdx]),
            HCCL_E_TIMEOUT);
    }
    wqeNums_[qpIdx] = 0;
    return HCCL_SUCCESS;
}

HcclResult HostCpuRoceChannel::CheckQpInfoForPolling(const Hccl::QpInfo& qpInfo, uint32_t qpIdx) const
{
    CHK_PRT_RET(
        qpInfo.sendCq == nullptr, HCCL_ERROR("[HostCpuRoceChannel::%s] qp[%u] sendCq is null", __func__, qpIdx),
        HCCL_E_INTERNAL);
    CHK_PRT_RET(
        qpInfo.qp == nullptr, HCCL_ERROR("[HostCpuRoceChannel::%s] qp[%u] is null", __func__, qpIdx), HCCL_E_INTERNAL);
    CHK_PRT_RET(
        qpInfo.sendCq->context == nullptr,
        HCCL_ERROR("[HostCpuRoceChannel::%s] qp[%u] sendCq->context is null", __func__, qpIdx), HCCL_E_INTERNAL);
    return HCCL_SUCCESS;
}

HcclResult HostCpuRoceChannel::CheckPollCqResult(
    const Hccl::QpInfo& qpInfo, uint32_t qpIdx, int actualNum, const struct ibv_wc* wc) const
{
    if (actualNum < 0) {
        HCCL_ERROR("[HostCpuRoceChannel::%s] qp[%u] ibv_poll_cq failed. actualNum: %d.", __func__, qpIdx, actualNum);
        return HCCL_E_NETWORK;
    }
    if (actualNum > wqeNums_[qpIdx]) {
        HCCL_ERROR(
            "[HostCpuRoceChannel::%s] qp[%u] ibv_poll_cq polled more completions (%d) than expected (%d).", __func__,
            qpIdx, actualNum, wqeNums_[qpIdx]);
        return HCCL_E_INTERNAL;
    }
    for (int i = 0; i < actualNum; i++) {
        if (wc[i].status != IBV_WC_SUCCESS) {
            HCCL_ERROR(
                "[HostCpuRoceChannel::%s] ibv_poll_cq error. wc[%d] status[%d], opcode[%d], vendorErr[%u], "
                "byteLen[%u], wcFlags[%u], sl[%u]. qpInfo[%u].qp->qp_num[%u]",
                __func__, i, wc[i].status, wc[i].opcode, wc[i].vendor_err, wc[i].byte_len, wc[i].wc_flags, wc[i].sl,
                qpIdx, qpInfo.qp->qp_num);
            return HCCL_E_NETWORK;
        }
    }
    return HCCL_SUCCESS;
}

} // namespace hcomm
