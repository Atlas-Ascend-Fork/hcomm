#include "ccu_device.h"
/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "rdma_handle_manager.h"
#include "dfx/device/dfx_res_pub.h"
#include "socket/socket.h"
#include "sal.h"

#include "buffer.h"
#include "dev_buffer.h"
#include "local_ub_rma_buffer.h"
#include "exchange_rdma_buffer_dto.h"
#include "socket_handle_manager.h"
#include "base_config_legacy.h"
#include "env_config_v2.h"
#include "plf_debug_config.h"
#include <initializer_list>
#include "topo_info.h"
#include "rank_graph_builder.h"
#include "orion_adapter_rts.h"
#include "orion_adapter_hccp.h"
#include "net_instance.h"
#include "host_socket_handle_manager.h"
#include "hccp_hdc_manager.h"
#include "rma_buffer_lite.h"
#include "ub_mem_transport.h"
#include "socket/socket.h"
#include "notify_lite.h"
#include "stream_lite.h"
#include "rtsq_base.h"
#include "rtsq_a5.h"
#include "sqe.h"
#include "ub_conn_lite_mgr.h"
#include "rmt_rma_buf_slice_lite.h"
#include "aicpu_res_package_helper.h"
#include "dev_ub_connection.h"
// #include "hccl_one_sided_service.h"
#include "ub_local_notify.h"
#include "op_base.h"
#include "hcom_common_v2.h"
#include "hcom_private_v2.h"
#include "local_rdma_rma_buffer_manager.h"
#include "local_ub_rma_buffer_manager.h"
#include "local_rdma_rma_buffer.h"
#include "local_rma_buffer.h"
#include "exchange_rdma_buffer_dto.h"
#include "local_rdma_rma_buffer_manager.h"
#include "rmt_rma_buffer_lite.h"
#include "rts_notify.h"
#include "rdma_local_notify.h"
#include "aicpu_ts_thread.h"
#include "thread_entity_resources.h"

#include "../../../legacy/ascend950/unified_platform/resource/buffer/local_ipc_rma_buffer_v2.h"
#include "../../../base_comm/resources/endpoint_pairs/channels/aicpu/device/aicpu_channel_process.h"
#include "../../../legacy/ascend950/unified_platform/resource/buffer/exchange_ipc_buffer_dto.h"

#include "../../../legacy/ascend950/framework/resource_manager/socket/socket_manager.h"

#include "tp_manager.h"
#include "inner_net_dev_manager.h"
#include "hccp_hdc_manager.h"
#include "hccp_peer_manager.h"
#include "hccp_tlv_hdc_manager.h"
#include "ccu_driver_handle.h"
#include "rdma_handle_manager.h"
#include "socket_handle_manager.h"
#include "host_socket_handle_manager.h"

#include "ccu_context_mgr_imp.h"
#include "../../../legacy/ascend950/unified_platform/ccu/ccu_device/ccu_res_batch_allocator_legacy.h"
#include "ccu_component.h"
#include "../../../legacy/ascend950/unified_platform/ccu/ccu_device/ccu_res_specs_legacy.h"
#include "task_info.h"

#include <sstream>
#include <iostream>
#include <cstdint>
#include <iomanip>
#include <array>
#include "rt_external.h"
#include "adapter_rts_common.h"
#include "externalinput_pub.h"
#include "config_log.h"
#include "sal_pub.h"
#include "acl/error_codes/rt_error_codes.h"

#include "dispatcher_task_types.h"
#include "../../../legacy/ascend950/framework/dfx/common/task_info.h"
#include "../../../legacy/ascend950/framework/dfx/common/mirror_task_manager.h"
#include "../../../legacy/ascend950/framework/dfx/common/global_mirror_tasks.h"
#include "../../../legacy/ascend950/framework/dfx/common/circular_queue.h"
#include "dfx_profiling_handler.h"
#include "hcclCommOp.h"
#include "comm_engine/thread/dfx/thread_dfx_pub.h"
#include "comm_engine/thread/thread_pub.h"
#include "op_mode.h"
#include "dfx_profiling_reporter.h"
#include "../../../legacy/ascend950/framework/dfx/aicpu/profiling/profiling_handler_lite.h"
#include "../../../legacy/ascend950/framework/dfx/aicpu/profiling/profiling_reporter_lite.h"
#include "dfx_profiling_reporter_lite.h"
#include "../../../legacy/ascend950/unified_platform/common/dlhal_function_v2.h"
#include "dfx_dlprof_function.h"
#include "../../../legacy/ascend950/framework/dfx/profiling/dlprof_function_v2.h"
#include "../../../legacy/ascend950/framework/communicator/aicpu/daemon/aicpu_daemon_service.h"
#include "../../../legacy/ascend950/framework/dfx/task_exception/task_exception_handler.h"
#include "../../../legacy/ascend950/unified_platform/external_system/orion_adapter_hccp.h"
#include "../../../legacy/ascend950/include/hccl_communicator.h"
#include "../../../legacy/ascend950/unified_platform/ccu/ccu_microcode/ccu_assist.h"
#include "../../../legacy/ascend950/framework/entrance/rank_table_crc_bridge.h"
#include "acl/acl_rt.h"

#include "p2p_transport.h"
// 本编译单元已通过 op_base.h 链引入 ascend910 的 hccl_common.h，其与 hccl_common_v2.h 存在同名常量定义
// （INVALID_INT/MAX_MODULE_DEVICE_NUM 等），二者不可共存。p2p_enable_manager.h 仅依赖 hccl_common_v2.h 中的
// MAX_MODULE_DEVICE_NUM，910 侧已提供同值定义，故预定义其 include guard 跳过，避免重定义冲突
#define HCCL_COMMON_V2_H
#include "p2p_enable_manager.h"
#undef HCCL_COMMON_V2_H
#include "dev_capability.h"
#include "p2p_connection.h"
#include "rts_cnt_notify.h"
#include "rts_1ton_cnt_notify.h"
#include "ipc_local_notify.h"
#include "host_ub_connection.h"
#include "urma_api.h"
#include "coll_operator.h"
#include "coll_operator_check.h"

namespace Hccl {

constexpr u32 LLT_UB_WQE_NUM_PER_SQE = 4;

HcclResult HrtMalloc(u64 size, aclrtMemType_t memType, void*& devPtr)
{
    devPtr = (void*)0x12345678;
    return HCCL_SUCCESS;
}

HcclResult HrtMemset(void* dst, uint64_t destMax, uint64_t count)
{
    memset(dst, 0, count);
    return HCCL_SUCCESS;
}

HcclResult HrtMemsetWithValue(void* dst, uint64_t destMax, uint64_t count, int value)
{
    memset(dst, value, count);
    return HCCL_SUCCESS;
}

HcclResult HrtMemcpy(void* dst, uint64_t destMax, const void* src, uint64_t count, rtMemcpyKind_t kind)
{
    (void)kind;
    if (dst == nullptr || src == nullptr || count > destMax) {
        return HCCL_E_PARA;
    }
    (void)memcpy_s(dst, destMax, src, count);
    return HCCL_SUCCESS;
}

SocketStatus Socket::GetAsyncStatus() { return SocketStatus::OK; }

void Socket::ConnectAsync()
{
    if (role == SocketRole::SERVER) {
        std::cout << "Socket Server, connect async passed." << std::endl;
        return;
    }

    std::cout << "Socket client, connect async do." << std::endl;
    return;
}

void Socket::SendAsync(const void* sendBuf, u32 size) { return; }

void Socket::Listen()
{
    HrtNetworkMode netMode = nicType == NicType::HOST_NIC_TYPE ? HrtNetworkMode::PEER : HrtNetworkMode::HDC;
    RaSocketListenParam param(socketHandle, listenPort, localIp);
    HrtRaSocketListenOneStart(param, netMode);
    isListening = true;
    socketStatus = SocketStatus::LISTENING;
    std::cout << "Socket Server, listen." << std::endl;
}
void Socket::RecvAsync(void* recvBuf, u32 size) { return; }

bool Socket::Listen(u32& port)
{
    HrtNetworkMode netMode = nicType == NicType::HOST_NIC_TYPE ? HrtNetworkMode::PEER : HrtNetworkMode::HDC;
    RaSocketListenParam param(socketHandle, port, localIp);
    bool ret = HrtRaSocketTryListenOneStart(param, netMode);
    if (!ret) {
        return false;
    }
    port = port == AUTO_LISTEN_PORT ? param.port : port;
    listenPort = port;
    isListening = true;
    socketStatus = SocketStatus::LISTENING;
    std::cout << "Socket Server, listen on port" << port << std::endl;
    return true;
}

void Socket::Connect() {}

Socket::~Socket() {}

void Socket::Destroy() {}

std::size_t HashCombine(std::initializer_list<std::size_t> hashItem)
{
    std::size_t res = 17;
    std::size_t padding = 31;
    for (auto begin = hashItem.begin(); begin != hashItem.end(); ++begin) {
        res = padding * res + (*begin);
    }
    return res;
}

DevBuffer::DevBuffer(uintptr_t devAddr, std::size_t devSize) : Buffer(devSize), selfOwned(false)
{
    addr_ = devAddr;
    size_ = devSize;
}

DevBuffer::DevBuffer(std::size_t allocSize) : Buffer(allocSize), selfOwned(true) { addr_ = (uintptr_t)(0x12345678); }

std::shared_ptr<DevBuffer> DevBuffer::Create(uintptr_t devAddr, std::size_t devSize)
{
    if (devAddr == 0 || devSize == 0) {
        return nullptr;
    }
    return std::shared_ptr<DevBuffer>(new (std::nothrow) DevBuffer(devAddr, devSize));
}

DevBuffer::DevBuffer(std::size_t allocSize, std::uint32_t policy, PolicyTag /*tag*/)
    : Buffer(allocSize),
      selfOwned(true)
{
    addr_ = 0x12345678;
}

std::shared_ptr<DevBuffer> DevBuffer::CreateHugePageBuf(std::size_t size)
{
    std::shared_ptr<DevBuffer> buffer(new (std::nothrow) DevBuffer(size));
    if (buffer != nullptr) {
        void* devPtr = nullptr;
        if (HrtMalloc(size, static_cast<aclrtMemType_t>(ACL_MEM_MALLOC_HUGE_ONLY), devPtr) == HCCL_SUCCESS) {
            buffer->addr_ = reinterpret_cast<uintptr_t>(devPtr);
        }
    }
    return buffer;
}

DevBuffer::~DevBuffer() {}

std::string DevBuffer::Describe() const { return ""; }

LocalUbRmaBuffer::LocalUbRmaBuffer(std::shared_ptr<Buffer> buf) : LocalRmaBuffer(buf, RmaType::UB) {}

LocalUbRmaBuffer::LocalUbRmaBuffer(std::shared_ptr<Buffer> buf, RdmaHandle rdmaHandle)
    : LocalRmaBuffer(buf, RmaType::UB)
{}

LocalUbRmaBuffer::LocalUbRmaBuffer(std::shared_ptr<Buffer> buf, RdmaHandle rdmaHandle, const LocalUbRmaBuffer& parent)
    : LocalRmaBuffer(buf, RmaType::UB, true),
      rdmaHandle(rdmaHandle),
      tokenValue(parent.tokenValue),
      tokenId(parent.tokenId),
      tokenIdHandle(parent.tokenIdHandle),
      reqReg(parent.reqReg)
{}

LocalUbRmaBuffer::~LocalUbRmaBuffer() {}

std::unique_ptr<Serializable> LocalUbRmaBuffer::GetExchangeDto() { return nullptr; }

std::string LocalUbRmaBuffer::Describe() const { return ""; }

u32 LocalUbRmaBuffer::GetTokenId() const { return 0; }

u32 LocalUbRmaBuffer::GetTokenValue() const { return 0; }

TokenIdHandle LocalUbRmaBuffer::GetTokenIdHandle() const { return 0x12345678; }

u32 GetUbToken() { return 0; }

void SaluSleep(uint32_t usec) { return; }

// const EnvTopoFilePathConfig &EnvConfig::GetTopoFilePathConfig()
// {
//     // return topoFilePathCfg;
//     return *((EnvTopoFilePathConfig *)0x12345678);
// }

HcclResult HrtGetDevice(s32& userDevId)
{
    userDevId = 1;
    return HCCL_SUCCESS;
}
HcclResult HrtGetDevicePhyIdByUserDevId(s32 deviceLogicId, DevId& devicePhyIdOut)
{
    devicePhyIdOut = static_cast<DevId>(1U);
    return HCCL_SUCCESS;
}

HcclResult HrtGetDriverVersion(std::vector<int>&) { return HCCL_E_RUNTIME; }

HcclResult HrtGetDeviceType(DevType& devType)
{
    devType = DevType::DEV_TYPE_950;
    return HCCL_SUCCESS;
}

HcclResult HrtGetMainboardId(uint32_t deviceLogicId, HcclMainboardId& hcclMainboardId)
{
    (void)deviceLogicId;
    hcclMainboardId = HcclMainboardId::MAINBOARD_OTHERS;
    return HcclResult::HCCL_SUCCESS;
}

// serverId 桩：UbMemEndpoint::Init 在 hccl_llt 内经此取固定 server 标识（stub 类不参与判定，仅供链接）
HcclResult HrtGetServerId(uint32_t userDevId, u64& serverId)
{
    (void)userDevId;
    serverId = 1;
    return HcclResult::HCCL_SUCCESS;
}

RdmaHandle HrtRaRdmaInit(HrtNetworkMode netMode, RaInterface& in) { return (RdmaHandle)0x12345678; }
s32 HrtRaRdmaInit(HrtNetworkMode, RaInterface&, RdmaHandle& rdmaHandle)
{
    rdmaHandle = reinterpret_cast<RdmaHandle>(0x12345678);
    return 0;
}

// GID 查询路径桩（orion_adapter_hccp 定义于 hccl_v2/libhcomm，hccl_llt 需链接符号）
bool gStubGidInitSuccess = false;
int gStubGidInitCalls = 0;
HcclResult HrtRaRdmaInitByGidInfo(HrtNetworkMode, u32, const std::string&, RdmaHandle& rdmaHandle)
{
    gStubGidInitCalls++;
    if (!gStubGidInitSuccess) {
        rdmaHandle = nullptr;
        return HCCL_E_NOT_SUPPORT;
    }
    rdmaHandle = (RdmaHandle)(0x56780000U + static_cast<u32>(gStubGidInitCalls));
    return HCCL_SUCCESS;
}

HcclResult HrtGetSocVer(std::string& socName)
{
    socName = "Ascend958B";
    return HCCL_SUCCESS;
}

QpHandle HrtRaQpCreate(RdmaHandle rdmaHandle, int flag, int qpMode) { return (QpHandle)0x12345678; }

int HrtGetRaQpStatus(QpHandle qpHandle) { return 0; }

u32 HrtGetQpNum(QpHandle qpHandle)
{
    (void)qpHandle;
    return 0;
}

SocketHandle HostSocketHandleManager::Get(unsigned int, Hccl::IpAddress const&) { return (void*)0x12345678; }

SocketHandle HostSocketHandleManager::Create(unsigned int, Hccl::IpAddress const&) { return (void*)0x12345678; }

HostSocketHandleManager& HostSocketHandleManager::GetInstance()
{
    static HostSocketHandleManager hostSocketHandleManager;
    return hostSocketHandleManager;
}

HostSocketHandleManager::~HostSocketHandleManager() {}
HostSocketHandleManager::HostSocketHandleManager() {}

SocketStatus Socket::GetStatus(u32 timeout) { return SocketStatus::OK; }
bool Socket::Send(const void* sendBuf, u64 size) const { return true; }
bool Socket::Recv(void* recvBuf, u64 size) const { return true; }
// 拆拍桩：单次尝试即完整收发（与上方 Send/Recv 即时完成语义一致）
HcclResult Socket::ISend(const void* sendBuf, u64 size, u64& sentSize) const
{
    sentSize = size;
    return HCCL_SUCCESS;
}
HcclResult Socket::IRecv(void* recvBuf, u64 size, u64& recvSize) const
{
    recvSize = size;
    return HCCL_SUCCESS;
}

RtsqBase::RtsqBase(u32 devPhyId, u32 streamId, u32 sqId) : devPhyId_(devPhyId), streamId_(streamId), sqId_(sqId)
{
    // UT 环境无硬件可查，给出合法 SQ 深度，避免 RtsqA5 取 SQE 缓存时对 sqDepth_ 取模除零
    sqDepth_ = AC_SQE_MAX_CNT;
}

void RtsqBase::Reset(bool reset) { (void)reset; }

// aicpu::GetSqeId 为 aicpu 框架提供的弱符号，UT 环境需提供强定义，供 RtsqBase 构造函数申请 taskId
namespace aicpu {
    void GetSqeId(const uint32_t num, uint32_t& start, uint32_t& end)
    {
        start = 1;
        end = start + num;
    }
} // namespace aicpu

HcclResult
RtsqBase::GetSqeHeaderFieldsBySqIdx(u32 sqIdx, uint16_t& streamId, uint16_t& taskId, u8& sqeType, u32& notifyId) const
{
    return HCCL_SUCCESS;
}

StreamLite::StreamLite(std::vector<char>& uniqueId)
{
    (void)uniqueId;
    id = 0;
    sqId = 0;
    rtsq = std::make_unique<RtsqA5>(devPhyId, id, sqId);
}

StreamLite::StreamLite(u32 id, u32 sqIds, u32 phyId, u32 cqIds) : id(id), sqId(sqIds), devPhyId(phyId), cqId(cqIds)
{
    rtsq = std::make_unique<RtsqBase>(phyId, id, sqIds);
}

StreamLite::StreamLite(u32 id, u32 sqIds, u32 phyId, u32 cqIds, bool launchFlag)
    : id(id),
      sqId(sqIds),
      devPhyId(phyId),
      cqId(cqIds)
{
    (void)launchFlag;
    rtsq = std::make_unique<RtsqBase>(phyId, id, sqIds);
}

RtsqBase* StreamLite::GetRtsq() const { return rtsq.get(); }

TaskInfoCircularQueue* StreamLite::GetTaskInfos() const { return &taskInfos_; }

DfxTaskInfo* StreamLite::NextTaskSlot() const { return static_cast<DfxTaskInfo*>(taskInfos_.NextSlot()); }

void StreamLite::SetReportStreamTaskCallback(std::function<void(TaskInfoCircularQueue*)> callback)
{
    reportStreamTaskCallback_ = std::move(callback);
}

bool StreamLite::HasReportStreamTaskCallback() const { return reportStreamTaskCallback_ != nullptr; }

void StreamLite::ReportStreamTask() const
{
    if (reportStreamTaskCallback_ != nullptr) {
        reportStreamTaskCallback_(&taskInfos_);
    }
}

void StreamLite::SetGetLatestDfxOpInfoCallback(std::function<const void*()> callback)
{
    getLatestDfxOpInfoCallback_ = std::move(callback);
}

const void* StreamLite::GetLatestDfxOpInfo() const
{
    if (getLatestDfxOpInfoCallback_ != nullptr) {
        return getLatestDfxOpInfoCallback_();
    }
    return nullptr;
}

u32 GetKernelExecTimeoutFromEnvConfig() { return 0; }

std::vector<ModuleData> AicpuResPackageHelper::ParsePackedData(const std::vector<char, std::allocator<char>>&) const
{
    std::vector<ModuleData> result;

    return result;
}

std::vector<char>
AicpuResPackageHelper::GetPackedData(std::vector<Hccl::ModuleData, std::allocator<Hccl::ModuleData>>&) const
{
    std::vector<char> result;

    return result;
}

DevUbConnection::DevUbConnection(
    const RdmaHandle rdmaHandle, const IpAddress& locAddr, const IpAddress& rmtAddr, const OpMode opMode,
    const bool devUsed, const HrtUbJfcMode jfcMode, const IpAddress& locIpv4Addr, const IpAddress& rmtIpv4Addr,
    const u8 qos, const u8 taTimeOut, CommEngine engine, u32 inSqDepth, u32 inScqDepth, JettyMode jettyMode)
    : RmaConnection(nullptr, RmaConnType::UB),
      rdmaHandle(rdmaHandle),
      locAddr(locAddr),
      rmtAddr(rmtAddr),
      opMode(opMode),
      jfcMode(jfcMode),
      engine_(engine),
      locIpv4Addr(locIpv4Addr),
      rmtIpv4Addr(rmtIpv4Addr),
      rmtEid(rmtAddr.GetEid()),
      locEid(locAddr.GetEid()),
      rmtReverseEid(rmtAddr.GetReverseEid()),
      qos_(qos),
      taTimeOut_(taTimeOut),
      sqDepth(inSqDepth),
      scqDepth(inScqDepth),
      jettyMode_(jettyMode)
{
    if (sqDepth == UB_SQ_DEPTH_NOT_SET) {
        const bool isAicpuEngine = (engine_ == COMM_ENGINE_AICPU || engine_ == COMM_ENGINE_AICPU_TS);
        sqDepth = isAicpuEngine ? 1024U : 8192U;
        if (opMode == OpMode::OFFLOAD && !devUsed) {
            sqDepth = 128U;
        }
    }
}

DevUbTpConnection::DevUbTpConnection(
    const RdmaHandle rdmaHandle, const IpAddress& locAddr, const IpAddress& rmtAddr, const OpMode opMode,
    const bool devUsed, const HrtUbJfcMode jfcMode, const IpAddress& locIpv4Addr, const IpAddress& rmtIpv4Addr,
    const u8 qos, const u8 taTimeOut, CommEngine engine, u32 sqDepth, u32 scqDepth, JettyMode jettyMode)
    : DevUbConnection(
          rdmaHandle, locAddr, rmtAddr, opMode, devUsed, jfcMode, locIpv4Addr, rmtIpv4Addr, qos, taTimeOut, engine,
          sqDepth, scqDepth, jettyMode)
{
    tpProtocol = TpProtocol::TP;
}

DevUbCtpConnection::DevUbCtpConnection(
    const RdmaHandle rdmaHandle, const IpAddress& locAddr, const IpAddress& rmtAddr, const OpMode opMode,
    const bool devUsed, const HrtUbJfcMode jfcMode, const IpAddress& locIpv4Addr, const IpAddress& rmtIpv4Addr,
    const u8 qos, const u8 taTimeOut, CommEngine engine, u32 sqDepth, u32 scqDepth, JettyMode jettyMode)
    : DevUbConnection(
          rdmaHandle, locAddr, rmtAddr, opMode, devUsed, jfcMode, locIpv4Addr, rmtIpv4Addr, qos, taTimeOut, engine,
          sqDepth, scqDepth, jettyMode)
{
    tpProtocol = TpProtocol::CTP;
}

DevUbUboeConnection::DevUbUboeConnection(
    const RdmaHandle rdmaHandle, const IpAddress& locAddr, const IpAddress& rmtAddr, const OpMode opMode,
    const bool devUsed, const HrtUbJfcMode jfcMode, const IpAddress& locIpv4Addr, const IpAddress& rmtIpv4Addr,
    const u8 qos, const u8 taTimeOut, CommEngine engine, u32 sqDepth, u32 scqDepth, JettyMode jettyMode)
    : DevUbConnection(
          rdmaHandle, locAddr, rmtAddr, opMode, devUsed, jfcMode, locIpv4Addr, rmtIpv4Addr, qos, taTimeOut, engine,
          sqDepth, scqDepth, jettyMode)
{
    tpProtocol = TpProtocol::UBOE;
}

DevUbRtpConnection::DevUbRtpConnection(
    const RdmaHandle rdmaHandle, const IpAddress& locAddr, const IpAddress& rmtAddr, const OpMode opMode,
    const bool devUsed, const HrtUbJfcMode jfcMode, const IpAddress& locAddrEid, const IpAddress& rmtAddrEid,
    const u8 qos, const u8 taTimeOut, CommEngine engine, u32 sqDepth, u32 scqDepth, JettyMode jettyMode)
    : DevUbConnection(
          rdmaHandle, locAddr, rmtAddr, opMode, devUsed, jfcMode, locAddrEid, rmtAddrEid, qos, taTimeOut, engine,
          sqDepth, scqDepth, jettyMode)
{
    tpProtocol = TpProtocol::UB_RTP;
}

std::vector<char> DevUbConnection::GetUniqueId() const
{
    std::vector<char> result;

    return result;
}

void DevUbConnection::Connect() {}

void DevUbConnection::SetSqContextInfo(SqContext& sq)
{
    sq.contextInfo.ubJfs.jfsID = jettyId;
    sq.contextInfo.ubJfs.dbVa = dbAddr;
    sq.contextInfo.ubJfs.sqVa = sqBuffVa;
    sq.contextInfo.ubJfs.sqDepth = sqDepth * LLT_UB_WQE_NUM_PER_SQE;
    sq.contextInfo.ubJfs.tpID = tpn;
    (void)memcpy_s(
        sq.contextInfo.ubJfs.remoteEID, sizeof(sq.contextInfo.ubJfs.remoteEID), rmtReverseEid.raw,
        sizeof(sq.contextInfo.ubJfs.remoteEID));
}

void DevUbConnection::SetCqContextInfo(CqContext& cq) const
{
    cq.contextInfo.ubJfc.jfcID = cqInfo_.id;
    cq.contextInfo.ubJfc.scqVa = cqInfo_.va;
    cq.contextInfo.ubJfc.cqeSize = cqInfo_.cqeSize;
    cq.contextInfo.ubJfc.cqDepth = cqInfo_.cqDepth;
    cq.contextInfo.ubJfc.dbVa = cqInfo_.swdbAddr;
}

inline uint32_t GetRandomNum() { return 3; }

RmaConnStatus DevUbConnection::GetStatus() { return RmaConnStatus::READY; }

std::unique_ptr<Serializable> DevUbConnection::GetExchangeDto() { return nullptr; }

HcclResult DevUbConnection::ParseRmtExchangeDto(const Serializable& rmtDto) { return HCCL_SUCCESS; }

HcclResult DevUbConnection::ImportRmtDto() { return HCCL_SUCCESS; }

void DevUbConnection::ThrowAbnormalStatus(std::string funcName) {}

bool DevUbConnection::CheckRequestResult() { return true; }

void DevUbConnection::CreateJetty(const bool devUsed) {}

void DevUbConnection::SetJettyInfo() {}

bool DevUbConnection::GetTpInfo() { return true; }

void DevUbConnection::GenerateLocalPsn() {}

void DevUbConnection::ImportJetty() {}

void DevUbConnection::SetImportInfo() {}

void DevUbConnection::ReleaseResource() {}

void DevUbConnection::CreateAivUrmaJfc() {}

DevUbConnection::~DevUbConnection() {}

HcclResult DevUbConnection::SetSharedJettyFields(
    JettyHandle jettyHdl, void* jettyHdlPtr, uint32_t jId, uint64_t sqVa, uint64_t db, const uint8_t* qpKey,
    uint32_t kSize, uint32_t sDepth, JfcHandle sharedJfc, CqCreateInfo sharedCqInfo, uint32_t sharedLocalPsn,
    void* epTag, std::function<void(void*)> releaseCb, AcquireSharedRemoteJettyCallback acquireRemoteCb,
    PublishSharedRemoteJettyCallback publishRemoteCb)
{
    if (qpKey != nullptr && kSize > 0 && kSize <= HRT_UB_QP_KEY_MAX_LEN) {
        s32 ret = memcpy_s(localQpKey, HRT_UB_QP_KEY_MAX_LEN, qpKey, kSize);
        if (ret != 0) {
            return HCCL_E_INTERNAL;
        }
    }
    endpointTag_ = epTag;
    releaseCb_ = std::move(releaseCb);
    acquireRemoteCb_ = std::move(acquireRemoteCb);
    publishRemoteCb_ = std::move(publishRemoteCb);
    releaseTpOnDestroy_ = true; // 与源码同步：主 connection 各自 GetTpInfo 申请新 tpHandle，析构需 ReleaseTp
    jettyHandle = jettyHdl;
    jettyHandlePtr = jettyHdlPtr;
    jettyId = jId;
    sqBuffVa = sqVa;
    dbAddr = db;
    keySize = kSize;
    sqDepth = sDepth;
    jfcHandle = sharedJfc;
    cqInfo_ = sharedCqInfo;
    jettyImportCfg.localPsn = sharedLocalPsn;
    return HCCL_SUCCESS;
}

void DevUbConnection::DetachJetty() { jettyDetached_ = true; }

HcclResult DevUbConnection::DetachTpOwnership(TpOwnership& outOwnership)
{
    // 与源码同步：幂等防御——已移交过（releaseTpOnDestroy_=false）重复调用返回 NOT_FOUND，
    // 不再产出第二个释放回调；tpHandle=0 无有效引用同样返回 NOT_FOUND（析构仍 ReleaseTp）
    outOwnership = TpOwnership{};
    if (!releaseTpOnDestroy_) {
        return HCCL_E_NOT_FOUND;
    }
    outOwnership.devLogicId = devLogicId;
    outOwnership.locAddr = locAddr;
    outOwnership.rmtAddr = rmtAddr;
    outOwnership.tpProtocol = tpProtocol;
    outOwnership.qos = static_cast<u32>(qos_);
    outOwnership.tpInfo = tpInfo;
    if (tpInfo.tpHandle == 0) {
        return HCCL_E_NOT_FOUND;
    }
    releaseTpOnDestroy_ = false;
    return HCCL_SUCCESS;
}

void DevUbConnection::RestoreTpOwnershipOnDestroy()
{
    // 与源码同步：回调构造失败回滚，还原析构释放
    releaseTpOnDestroy_ = true;
}

HcclResult DevUbConnection::GetJettyInfo(JettyInfo& info) const
{
    info.handle = jettyHandle;
    info.handlePtr = jettyHandlePtr;
    info.jettyId = jettyId;
    info.sqBuffVa = sqBuffVa;
    info.dbAddr = dbAddr;
    info.keySize = keySize;
    info.sqDepth = sqDepth;
    info.rdmaHandle = rdmaHandle;
    info.jfcHandle = jfcHandle;
    info.cqInfo = cqInfo_;
    info.localPsn = jettyImportCfg.localPsn;
    auto sRet = memcpy_s(info.localQpKey, HRT_UB_QP_KEY_MAX_LEN, localQpKey, HRT_UB_QP_KEY_MAX_LEN);
    if (sRet != EOK) {
        return HCCL_E_INTERNAL;
    }
    return HCCL_SUCCESS;
}

// Suspend接口当前已不使用，由框架调用触发析构流程
bool DevUbConnection::Suspend() { return true; }

string DevUbConnection::Describe() const { return "heelo"; }

void DevUbConnection::SetMaxReadSize(u32 value) {}

void DevUbConnection::SetMaxWriteSize(u32 value) {}

HcclResult DevUbConnection::Describe(std::string& dfxMsg)
{
    dfxMsg = "DevUbConnectionTest";
    return HCCL_SUCCESS;
}

RmaConnection::RmaConnection(Socket* socket, const RmaConnType rmaConnType) : socket(socket), rmaConnType(rmaConnType)
{}

RmaConnection::~RmaConnection() {}

void RmaConnection::Close() {}

RmaConnStatus RmaConnection::GetStatus() { return RmaConnStatus::READY; }

void RmaConnection::Bind(RemoteRmaBuffer* remoteRmaBuf, BufferType bufType) {}

RemoteRmaBuffer* RmaConnection::GetRemoteRmaBuffer(const BufferType& bufType) { return nullptr; }

unique_ptr<BaseTask>
RmaConnection::PrepareRead(const MemoryBuffer& remoteMemBuf, const MemoryBuffer& localMemBuf, const SqeConfig& config)
{
    return nullptr;
}

unique_ptr<BaseTask> RmaConnection::PrepareReadReduce(
    const MemoryBuffer& remoteMemBuf, const MemoryBuffer& localMemBuf, DataType datatype, ReduceOp reduceOp,
    const SqeConfig& config)
{
    return nullptr;
}

unique_ptr<BaseTask>
RmaConnection::PrepareWrite(const MemoryBuffer& remoteMemBuf, const MemoryBuffer& localMemBuf, const SqeConfig& config)
{
    return nullptr;
}

unique_ptr<BaseTask> RmaConnection::PrepareWriteReduce(
    const MemoryBuffer& remoteMemBuf, const MemoryBuffer& localMemBuf, DataType datatype, ReduceOp reduceOp,
    const SqeConfig& config)
{
    return nullptr;
}

unique_ptr<BaseTask>
RmaConnection::PrepareInlineWrite(const MemoryBuffer& remoteMemBuf, u64 data, const SqeConfig& config)
{
    return nullptr;
}

unique_ptr<BaseTask> RmaConnection::PrepareWriteWithNotify(
    const MemoryBuffer& remoteMemBuf, const MemoryBuffer& localMemBuf, u64 data, const MemoryBuffer& remoteNotifyMemBuf,
    const SqeConfig& config)
{
    return nullptr;
}

unique_ptr<BaseTask> RmaConnection::PrepareWriteReduceWithNotify(
    const MemoryBuffer& remoteMemBuf, const MemoryBuffer& localMemBuf, DataType datatype, ReduceOp reduceOp, u64 data,
    const MemoryBuffer& remoteNotifyMemBuf, const SqeConfig& config)
{
    return nullptr;
}
void HrtRaSocketWhiteListAdd(void*, std::vector<Hccl::RaSocketWhitelist, std::allocator<Hccl::RaSocketWhitelist>>&) {}
// HcclResult DpuNotifyManager::AllocNotifyIds(uint32_t notifyNum,
//     std::vector<uint32_t> &notifyIds)  // std::unique_ptr<uint64_t[]>& handles)
// {

//     return HCCL_SUCCESS;
// }
// DpuNotifyManager &DpuNotifyManager::GetInstance()
// {
//     int numNotify = 8192;
//     static DpuNotifyManager instance{numNotify};
//     return instance;
// }
// HcclResult DpuNotifyManager::FreeNotifyIds(uint32_t notifyNum, std::vector<uint32_t> &notifyIds)
// {

//     return HCCL_SUCCESS;
// }
// DpuNotifyManager::~DpuNotifyManager()
// {

// }
// DpuNotifyManager::DpuNotifyManager(int)
// {

// }
RemoteUbRmaBuffer::RemoteUbRmaBuffer(RdmaHandle rdmaHandle) : RemoteRmaBuffer(RmaType::UB), rdmaHandle(rdmaHandle) {}

RemoteUbRmaBuffer::RemoteUbRmaBuffer(
    uintptr_t addr, u64 size, u32 tokenId, u32 tokenValue, HcclMemType memType, const std::string& memInfo)
    : RemoteRmaBuffer(RmaType::UB),
      tokenId(tokenId),
      tokenValue(tokenValue)
{
    this->addr = addr;
    this->size = size;
    this->memType = memType;
    this->memInfo = memInfo;
}

RemoteUbRmaBuffer::RemoteUbRmaBuffer(RdmaHandle rdmaHandle1, const Serializable& rmtDto)
    : RemoteRmaBuffer(RmaType::UB),
      rdmaHandle(rdmaHandle1)
{ // 从 DTO 取得数据，然后生成 memHandle
}

RemoteIpcRmaBuffer::RemoteIpcRmaBuffer() : RemoteRmaBuffer(RmaType::IPC), isOpened(true) {}

RemoteIpcRmaBuffer::RemoteIpcRmaBuffer(const Serializable& rmtDto, uint8_t pathMode, u64 localServerId)
    : RemoteRmaBuffer(RmaType::IPC),
      pathMode_(pathMode),
      isOpened(true)
{
    // 桩实现不做 IPC 内存打开，但字段语义需与真实构造函数保持一致，供上层出参用例校验
    (void)localServerId;
    const auto& dto = dynamic_cast<const ExchangeIpcBufferDto&>(rmtDto);
    addr = dto.addr + dto.offset;
    size = dto.size;
    memInfo = dto.memInfo;
    memType = dto.memType;
}

RemoteIpcRmaBuffer::RemoteIpcRmaBuffer(const Serializable& rmtDto, const string tag, uint8_t pathMode)
    : RemoteRmaBuffer(RmaType::IPC),
      pathMode_(pathMode),
      isOpened(true)
{
    (void)tag;
    const auto& dto = dynamic_cast<const ExchangeIpcBufferDto&>(rmtDto);
    addr = dto.addr + dto.offset;
    size = dto.size;
    memInfo = dto.memInfo;
    memType = dto.memType;
}

void RemoteIpcRmaBuffer::Close() const {}

RemoteIpcRmaBuffer::~RemoteIpcRmaBuffer() {}

string RemoteIpcRmaBuffer::Describe() const { return "hello"; }

RemoteRdmaRmaBuffer::RemoteRdmaRmaBuffer(RdmaHandle rdmaHandle)
    : RemoteRmaBuffer(RmaType::RDMA),
      rdmaHandle(rdmaHandle),
      keyValidLen(RDMA_MEM_KEY_LEN_ROCE)
{}

// 桩对齐真实构造（remote_rma_buffer.cc）：从 DTO 拷贝 addr/size/rkey/memType/memInfo，供 UT 侧
// FindRemoteBuffer 窗口查找、WR rkey 断言与 GetRemoteMems 类型映射消费；static_cast 免跨 so RTTI（UT 二进制与桩 TU
// 各持一份 类定义，dynamic_cast 不可靠，先例见 HostCpuRoceChannel::FindLocalBuffer 注释）
RemoteRdmaRmaBuffer::RemoteRdmaRmaBuffer(RdmaHandle rdmaHandle, const Serializable& rmtDto)
    : RemoteRmaBuffer(RmaType::RDMA),
      rdmaHandle(rdmaHandle)
{
    auto& dto = static_cast<const ExchangeRdmaBufferDto&>(rmtDto);
    addr = dto.addr;
    size = dto.size;
    rkey = dto.rkey;
    memType = dto.memType;
    memInfo = dto.memInfo;
}

RemoteRdmaRmaBuffer::~RemoteRdmaRmaBuffer()
{
    // 待修改:  使用rdmaHandle调用 HCCP 新接口 unimport 接口，销毁key
}

string RemoteRdmaRmaBuffer::Describe() const { return "hello"; }

RemoteUbRmaBuffer::~RemoteUbRmaBuffer() {}

string RemoteUbRmaBuffer::Describe() const { return "hello"; }

UbLocalNotify::UbLocalNotify(RdmaHandle rdmaHandle, bool devUsed)
    : BaseLocalNotify(RmaType::UB, devUsed),
      rdmaHandle(rdmaHandle)
{}

string UbLocalNotify::Describe() const { return "hello"; }

void UbLocalNotify::Wait(const Stream& stream, u32 timeout) const {}

void UbLocalNotify::Post(const Stream& stream) const {}

std::unique_ptr<Serializable> UbLocalNotify::GetExchangeDto() { return nullptr; }

void UbLocalNotify::ReleaseResource() {}

UbLocalNotify::~UbLocalNotify() {}

// RtsNotify::RtsNotify(bool devUsed)
// {}
// RtsNotify::~RtsNotify()
// {}

UbMemTransport::UbMemTransport(
    CommonLocRes& commonLocRes, Attribution& attr, const LinkData& linkData, const Socket& socket,
    RdmaHandle rdmaHandle1, LocCntNotifyRes& locCntNotifyRes1, bool isRecvFirst, uint64_t devEpMemTablePtr)
    : BaseMemTransport(commonLocRes, attr, linkData, socket, TransportType::UB),
      rdmaHandle(rdmaHandle1),
      devEpMemTablePtr_(devEpMemTablePtr),
      locCntNotifyRes(locCntNotifyRes1),
      isRecvFirst_(isRecvFirst)
{}

UbMemTransport::UbMemTransport(
    CommonLocRes& commonLocRes, Attribution& attr, const LinkData& linkData, const Socket& socket,
    RdmaHandle rdmaHandle1, LocCntNotifyRes& locCntNotifyRes1,
    std::function<void(u32 streamId, u32 taskId, const TaskParam& taskParam)> callback, uint64_t devEpMemTablePtr)
    : BaseMemTransport(commonLocRes, attr, linkData, socket, TransportType::UB, callback),
      rdmaHandle(rdmaHandle1),
      devEpMemTablePtr_(devEpMemTablePtr),
      locCntNotifyRes(locCntNotifyRes1)
{}

std::string UbMemTransport::Describe() const { return "msg"; }

bool UbMemTransport::IsResReady() { return true; }

bool UbMemTransport::IsConnsReady() { return true; }

HcclResult UbMemTransport::HandleInitStatus() { return HCCL_SUCCESS; }

HcclResult UbMemTransport::HandleSendAllStatus() { return HCCL_SUCCESS; }

HcclResult UbMemTransport::HandleRecvSizeStatus() { return HCCL_SUCCESS; }

HcclResult UbMemTransport::HandleRecvDataStatus() { return HCCL_SUCCESS; }

HcclResult UbMemTransport::HandleProcessDataStatus() { return HCCL_SUCCESS; }

HcclResult UbMemTransport::HandleSendFinStatus() { return HCCL_SUCCESS; }

HcclResult UbMemTransport::HandleRecvFinStatus() { return HCCL_SUCCESS; }

HcclResult UbMemTransport::HandleSetReadyStatus() { return HCCL_SUCCESS; }

TransportStatus UbMemTransport::GetStatus() { return TransportStatus::READY; }

HcclResult UbMemTransport::SendExchangeData() { return HCCL_SUCCESS; }

HcclResult UbMemTransport::RecvExchangeData() { return HCCL_SUCCESS; }

HcclResult UbMemTransport::RecvDataProcess(bool& needSendFinish)
{
    BinaryStream binaryStream(recvData);
    return ConnVecUnpackProc(binaryStream, needSendFinish);
}

void UbMemTransport::BufferVecPack(BinaryStream& binaryStream, std::vector<LocalRmaBuffer*>& bufferVec) {}

void UbMemTransport::CntNotifyVecPack(BinaryStream& binaryStream) {}

void UbMemTransport::CntNotifyDescPack(BinaryStream& binaryStream) {}
HcclResult UbMemTransport::CntNotifyDescUnpack(BinaryStream& binaryStream) { return HCCL_SUCCESS; }

HcclResult UbMemTransport::RmtBufferVecUnpackProc(
    u32 locNum, BinaryStream& binaryStream, RemoteBufferVec& bufferVec, UbRmtBufType type, bool skipExisting)
{
    return HCCL_SUCCESS;
}

HcclResult UbMemTransport::ConnVecUnpackProc(BinaryStream& binaryStream, bool& needSendFinish)
{
    needSendFinish = false;
    return HCCL_SUCCESS;
}

void UbMemTransport::FillRmtRmaBufferVec(RemoteRmaBuffer* rmaBuffer, UbRmtBufType type) {}

HcclResult UbMemTransport::SendFinish() { return HCCL_SUCCESS; }

HcclResult UbMemTransport::RecvFinish() { return HCCL_SUCCESS; }

std::vector<char> UbMemTransport::GetUniqueId()
{
    std::vector<char> result;

    return result;
}

HcclResult UbMemTransport::GetUniqueIdV2(std::vector<char>& result) { return HCCL_SUCCESS; }

std::vector<char>
UbMemTransport::GetSingleRmtBufferUniqueId(u64 addr, u64 size, u32 tokenId, u32 tokenValue, u32 notifyId) const
{
    std::vector<char> result;

    return result;
}

std::vector<char> UbMemTransport::GetSingleLocBufferUniqueId(u64 addr, u64 size, u32 tokenId, u32 tokenValue) const
{
    std::vector<char> result;

    return result;
}

std::vector<char> UbMemTransport::GetNotifyUniqueIds()
{
    std::vector<char> result(0);

    return result;
}

std::vector<char> UbMemTransport::GetRmtBufferUniqueIds(RemoteBufferVec& bufferVec, UbRmtBufType type) const
{
    std::vector<char> result(0);

    return result;
}

std::vector<char> UbMemTransport::GetLocBufferUniqueIds(LocalBufferVec& bufferVec, UbRmtBufType type) const
{
    std::vector<char> result(0);

    return result;
}

std::vector<char> UbMemTransport::GetConnUniqueIds()
{
    std::vector<char> result(0);

    return result;
}

HcclResult UbMemTransport::GetRemoteMems(uint32_t* memNum, CommMem** remoteMem, char*** memInfos)
{
    return HCCL_SUCCESS;
}

HcclResult UbMemTransport::CheckSocketStatus(std::string socketOpreator) { return HCCL_SUCCESS; }

HcclResult UbMemTransport::UpdateMemInfo(std::vector<LocalRmaBuffer*>& bufferVecTemp) { return HCCL_SUCCESS; }

std::vector<char> UbMemTransport::GetMemUpdatePack() const { return {}; }

HcclResult UbMemTransport::Init() { return HCCL_SUCCESS; }

HcclResult UbMemTransport::DeInit() const { return HCCL_SUCCESS; }

HcclResult UbMemTransport::Describe(std::string& dfxMsg) { dfxMsg = "UbMemTransportTest"; }

HcclResult UbMemTransport::GetRemoteSeg(const void* addr, u64 len, u64* seg) { return HCCL_SUCCESS; }

LocalRdmaRmaBufferMgr* LocalRdmaRmaBufferManager::GetInstance()
{
    LocalRdmaRmaBufferMgr instance;
    return &instance;
}

LocalUbRmaBufferMgr* LocalUbRmaBufferManager::GetInstance()
{
    LocalUbRmaBufferMgr instance;
    return &instance;
}

LocalRdmaRmaBuffer::LocalRdmaRmaBuffer(std::shared_ptr<Buffer> buf, RdmaHandle rdmaHandle)
    : LocalRmaBuffer(buf, RmaType::RDMA),
      rdmaHandle(rdmaHandle)
{}

// 桩对齐真实别名构造（local_rdma_rma_buffer.cc）：存储 lkey/rkey/mrHandle，供 UT 侧
// BuildRdmaWr 的 lkey 断言消费；硬件注册仍按桩语义省略（CPU-only 别名）
LocalRdmaRmaBuffer::LocalRdmaRmaBuffer(
    std::shared_ptr<Buffer> buf, RdmaHandle rdmaHandle, u32 lkey, u32 rkey, MrHandle mrHandle)
    : LocalRmaBuffer(buf, RmaType::RDMA, true),
      rdmaHandle(rdmaHandle),
      lkey(lkey),
      rkey(rkey),
      mrHandle(mrHandle)
{}

LocalRdmaRmaBuffer::~LocalRdmaRmaBuffer() {}

string LocalRdmaRmaBuffer::Describe() const { return "hello"; }

std::unique_ptr<Serializable> LocalRdmaRmaBuffer::GetExchangeDto() { return nullptr; }

BaseMemTransport::BaseMemTransport(
    CommonLocRes& commonLocRes, Attribution& attr, const LinkData& linkData, const Socket& socket, TransportType type)
    : commonLocRes(commonLocRes),
      attr(attr),
      linkData(linkData),
      socket(const_cast<Socket*>(&socket)),
      transportType(type)
{}

BaseMemTransport::BaseMemTransport(
    CommonLocRes& commonLocRes, Attribution& attr, const LinkData& linkData, const Socket& socket, TransportType type,
    std::function<void(u32 streamId, u32 taskId, TaskParam taskParam)> callback)
    : commonLocRes(commonLocRes),
      attr(attr),
      linkData(linkData),
      socket(const_cast<Socket*>(&socket)),
      transportType(type),
      callback(callback)
{}

void BaseMemTransport::Establish() {}

void BaseMemTransport::SetBaseStatusReady() {}

bool BaseMemTransport::IsSocketReady() { return true; }

void BaseMemTransport::NotifyVecPack(BinaryStream& binaryStream) {}

void BaseMemTransport::ConnVecPack(BinaryStream& binaryStream) {}

void BaseMemTransport::HandshakeMsgPack(BinaryStream& binaryStream) {}

HcclResult BaseMemTransport::HandshakeMsgUnpack(BinaryStream& binaryStream) { return HCCL_SUCCESS; }

string BaseMemTransport::GetLinkDescInfo() { return "hello"; }

string BaseMemTransport::DescribeSocket() const { return "hello"; }

HcclResult BaseMemTransport::CheckLocNotify(CommonLocRes& res) { return HCCL_SUCCESS; }

void BaseMemTransport::CheckLocBuffer(CommonLocRes& res) {}

HcclResult BaseMemTransport::CheckLocConn(CommonLocRes& res) { return HCCL_SUCCESS; }

HcclResult BaseMemTransport::CheckCommonLocRes(CommonLocRes& res) { return HCCL_SUCCESS; }
HcclResult HrtRaCreateQpWithCq(
    RdmaHandle rdmaHandle, s32 sqEvent, s32 rqEvent, void* sendChannel, void* recvChannel, QpInfo& info, CqInfo& cq,
    bool isHdcMode)
{
    return HCCL_SUCCESS;
}

// RaRdevGetAttr 打桩：与 ra_host.c 桩值保持一致（maxQpWr=32768，maxCqe=65535），供 EndpointGetRdevAttr 链接；
// maxMsgSize 供 CpuRoceEndpoint::GetCapabilities 查询硬件单次传输上限（RoCE 下读写同值）
extern "C" int RaRdevGetAttr(void* rdevHandle, struct RdevAttr* attr)
{
    (void)rdevHandle;
    if (attr == nullptr) {
        return -1;
    }
    attr->status = PORT_STATUS_ACTIVE;
    attr->maxMsgSize = 256U * 1024U * 1024U;
    attr->maxQpWr = 32768U;
    attr->maxCqe = 65535U;
    attr->extCap = 0;
    return 0;
}

HcclResult HrtRaDestroyQpWithCq(const QpInfo& info, bool isHdcMode) { return HCCL_SUCCESS; }

LocalUbRmaBuffer::LocalUbRmaBuffer(std::shared_ptr<Buffer> buf, void* netDevice, bool flag)
    : LocalRmaBuffer(buf, RmaType::UB)
{}

LocalIpcRmaBuffer::LocalIpcRmaBuffer(std::shared_ptr<Buffer> buf, u64 serverId) : LocalRmaBuffer(buf, RmaType::IPC)
{
    this->serverId = serverId;
}

LocalIpcRmaBuffer::LocalIpcRmaBuffer(std::shared_ptr<Buffer> buf, const LocalIpcRmaBuffer& parent, u64 serverId)
    : LocalRmaBuffer(buf, RmaType::IPC, true)
{
    (void)memcpy_s(name, RTS_IPC_MEM_NAME_LEN, parent.name, RTS_IPC_MEM_NAME_LEN);
    ipcPtr = parent.ipcPtr;
    ipcOffset = parent.ipcOffset;
    ipcSize = parent.ipcSize;
    this->serverId = serverId;
}

LocalIpcRmaBuffer::~LocalIpcRmaBuffer() {}

string LocalIpcRmaBuffer::Describe() const { return ""; }

std::unique_ptr<Serializable> LocalIpcRmaBuffer::GetExchangeDto()
{
    auto dto = std::make_unique<ExchangeIpcBufferDto>(
        static_cast<u64>(buf->GetAddr()), static_cast<u64>(buf->GetSize()), ipcOffset, static_cast<u32>(0),
        buf->GetMemInfo().c_str(), buf->GetMemType());
    (void)memcpy_s(dto->name, RTS_IPC_MEM_NAME_LEN, name, RTS_IPC_MEM_NAME_LEN);
    dto->serverId = serverId; // 与真实实现语义一致：携带构造时注入的本端 serverId
    return std::unique_ptr<Serializable>(dto.release());
}

void LocalIpcRmaBuffer::Grant(u32 pid) {}

HccpTlvHdcManager& HccpTlvHdcManager::GetInstance()
{
    static HccpTlvHdcManager HccpTlvHdcManager;
    return HccpTlvHdcManager;
}

HccpTlvHdcManager::HccpTlvHdcManager() {}

HccpTlvHdcManager::~HccpTlvHdcManager() {}

HccpPeerManager& HccpPeerManager::GetInstance()
{
    static HccpPeerManager hccpPeerManager;
    return hccpPeerManager;
}

HccpPeerManager::~HccpPeerManager() {}

void HccpPeerManager::Init(s32 deviceLogicId) {}

InnerNetDevManager& InnerNetDevManager::GetInstance()
{
    static InnerNetDevManager instance;
    return instance;
}

InnerNetDev::~InnerNetDev() {}

TpManager& TpManager::GetInstance(const int32_t deviceLogicId)
{
    static TpManager tpManager;
    return tpManager;
}

void TpManager::Init() {}

TaskInfo::TaskInfo(
    u32 streamId, u32 taskId, u32 remoteRank, const TaskParam& taskParam, const std::shared_ptr<DfxOpInfo>& dfxOpInfo,
    bool isMaster)
    : streamId_(streamId),
      taskId_(taskId),
      remoteRank_(remoteRank),
      taskParam_(taskParam),
      dfxOpInfo_(dfxOpInfo),
      isMaster_(isMaster)
{}

std::string TaskInfo::Describe() const { return ""; }

std::string TaskInfo::GetBaseInfo() const { return ""; }

std::string TaskInfo::GetConciseBaseInfo() const { return ""; }

u32 TaskInfo::GetRemoteRankId() const { return 0; }

GlobalMirrorTasks GlobalMirrorTasks::ins_;

GlobalMirrorTasks::GlobalMirrorTasks() {}

GlobalMirrorTasks::~GlobalMirrorTasks() {}

GlobalMirrorTasks& GlobalMirrorTasks::Instance()
{
    static GlobalMirrorTasks instance;
    return instance;
}

u32 GlobalMirrorTasks::DevSize() const { return 0; }

TaskInfoQueue& GlobalMirrorTasks::CreateQueue(u32 devId, u32 streamId, QueueType type)
{
    static CircularQueue<std::unique_ptr<TaskInfo>> queue(MAX_CIRCULAR_QUEUE_LENGTH);
    return queue;
}

TaskInfoQueue* GlobalMirrorTasks::GetQueue(u32 devId, u32 streamId) const
{
    static CircularQueue<std::unique_ptr<TaskInfo>> queue(MAX_CIRCULAR_QUEUE_LENGTH);
    return &queue;
}

void GlobalMirrorTasks::DestroyQueue(u32 devId, u32 streamId) {}

TaskInfoQueueMap::iterator GlobalMirrorTasks::Begin(u32 devId)
{
    static TaskInfoQueueMap map;
    return map.begin();
}

TaskInfoQueueMap::iterator GlobalMirrorTasks::End(u32 devId)
{
    static TaskInfoQueueMap map;
    return map.end();
}

TaskInfo* GlobalMirrorTasks::GetTaskInfo(u32 devId, u32 streamId, u32 taskId) const { return nullptr; }

HcclResult GlobalMirrorTasks::FindTaskInfo(u32 devId, u32 streamId, u32 taskId, TaskInfo*& curTask) const
{
    return HCCL_E_NOT_FOUND;
}

MirrorTaskManager::MirrorTaskManager(u32 devId, GlobalMirrorTasks* globalMirrorTasks, bool devUsed)
    : devId_(devId),
      globalMirrorTasks_(globalMirrorTasks),
      devUsed_(devUsed)
{}

void MirrorTaskManager::RegFullyCallBack(std::function<void()> callBack) {}

void MirrorTaskManager::AddTaskInfo(std::unique_ptr<TaskInfo>&& taskInfo) {}

HcclResult MirrorTaskManager::AddTaskInfo(
    u32 streamId, u32 taskId, u32 remoteRankId, const TaskParam& taskParam, std::shared_ptr<DfxOpInfo> dfxOpInfo,
    bool isMaster, u32 tid, std::function<u32(u64)> getRemoteRankByHandle)
{
    return HCCL_SUCCESS;
}

bool MirrorTaskManager::IsStaticGraphMode(const CollOperator& collOperator) const { return false; }

void MirrorTaskManager::SetCurrDfxOpInfo(std::shared_ptr<DfxOpInfo> dfxOpInfo) {}

std::shared_ptr<DfxOpInfo> MirrorTaskManager::GetCurrDfxOpInfo() const { return std::make_shared<DfxOpInfo>(); }

TaskInfoQueue* MirrorTaskManager::GetQueue(u32 streamId) const {}

std::unordered_map<u32, MirrorStreamQueueEntry>::iterator MirrorTaskManager::Begin()
{
    static std::unordered_map<u32, MirrorStreamQueueEntry> queueMap;
    return queueMap.begin();
}

std::unordered_map<u32, MirrorStreamQueueEntry>::iterator MirrorTaskManager::End()
{
    static std::unordered_map<u32, MirrorStreamQueueEntry> queueMap;
    return queueMap.end();
}

MirrorTaskManager::~MirrorTaskManager() {}

MirrorTaskManagerLite::MirrorTaskManagerLite() {}

void MirrorTaskManagerLite::RegFullyCallBack(std::function<void()> callBack) {}

void MirrorTaskManagerLite::RegGetRemoteRankCallBack(std::function<u32(u64)> callBack) {}

HcclResult MirrorTaskManagerLite::AddTaskInfo(u32 streamId, u32 taskId, const Hccl::TaskParam& taskParam, u64 handle)
{
    return HCCL_SUCCESS;
}

void MirrorTaskManagerLite::AddTaskInfo(std::unique_ptr<TaskInfo>&& taskInfo) {}

HcclResult MirrorTaskManagerLite::SetCurrDfxOpInfo(std::shared_ptr<DfxOpInfo> dfxOpInfo) { return HCCL_SUCCESS; }

TaskInfo* MirrorTaskManagerLite::GetTaskInfo(u32 streamId, u32 taskId) const { return nullptr; }

std::shared_ptr<DfxOpInfo> MirrorTaskManagerLite::GetCurrDfxOpInfo() const { return nullptr; }

TaskInfoQueue* MirrorTaskManagerLite::GetQueue(u32 streamId) const {}

MirrorTaskManagerLite::~MirrorTaskManagerLite() {}

std::string TaskInfo::GetParaInfo() const { return ""; }

std::string TaskInfo::GetOpInfo() const { return ""; }

std::string TaskInfo::GetIndopDataInfo() const { return ""; }

std::string TaskInfo::GetIndopBaseInfo() const { return ""; }

ProfilingHandlerLite ProfilingHandlerLite::instance_;

ProfilingHandlerLite::ProfilingHandlerLite() {}

ProfilingHandlerLite::~ProfilingHandlerLite() {}

ProfilingHandlerLite& ProfilingHandlerLite::GetInstance()
{
    static ProfilingHandlerLite instance;
    return instance;
}

HcclResult ProfilingHandlerLite::Init() { return HCCL_SUCCESS; }

void ProfilingHandlerLite::ReportHcclOpInfo(const DfxOpInfo& opInfo) const {}

void ProfilingHandlerLite::ReportHcclTaskDetails(const std::vector<TaskInfo*>& taskInfo) const {}

void ProfilingHandlerLite::GetTaskDetailInfos(const TaskInfo* it, MsprofAicpuHcclTaskInfo& taskDetailsInfos) const {}

void ProfilingHandlerLite::DumpTaskDetails(
    const MsprofAicpuHcclTaskInfo& taskDetailsInfos, const TaskInfo* taskInfo) const
{}

void ProfilingHandlerLite::ReportMainStreamTask(const FlagTaskInfo& flagTaskInfo) const {}

void ProfilingHandlerLite::ReportAdditionInfo(const MsprofAdditionalInfo& reporterData) const {}

void ProfilingHandlerLite::UpdateProfSwitch() {}

bool ProfilingHandlerLite::IsProfOn(uint64_t feature) const { return false; }

bool ProfilingHandlerLite::IsProfSwitchOn(ProfilingLevel level) { return false; }

bool ProfilingHandlerLite::IsL1fromOffToOn() { return false; }

void ProfilingHandlerLite::SetProL1On(bool val) {}

void ProfilingHandlerLite::SetProL0On(bool val) {}

uint64_t ProfilingHandlerLite::GetProfHashId(const char* name, uint32_t len) const { return 0; }

void ProfilingHandlerLite::SetCachedGroupName(const std::string& groupName, u32 rankSize) {}

DfxProfilingReporter::DfxProfilingReporter(MirrorTaskManager* mirrorTaskMgr, DfxProfilingHandler* profilingHandler)
    : mirrorTaskMgr_(mirrorTaskMgr),
      profilingHandler_(profilingHandler)
{}

DfxProfilingReporter::~DfxProfilingReporter() {}

HcclResult DfxProfilingReporter::Init() { return HCCL_SUCCESS; }

void DfxProfilingReporter::SetCurrDfxOpInfo(std::shared_ptr<DfxOpInfo> dfxOpInfo) const {}

HcclResult DfxProfilingReporter::ReportOp(uint64_t beginTime, bool cachedReq, bool opbased) const
{
    return HCCL_SUCCESS;
}

HcclResult DfxProfilingReporter::ReportCallBackAllTasks(bool cachedReq) { return HCCL_SUCCESS; }

HcclResult DfxProfilingReporter::ReportAllTasks(bool cachedReq) { return HCCL_SUCCESS; }

/* 中途打开profiling开关 */
void DfxProfilingReporter::UpdateProfStat() {}

HcclResult DfxProfilingReporter::CallReportMc2CommInfo(
    const Stream& kfcStream, const Stream& stream, const std::vector<Stream*>& aicpuStreams, const std::string& id,
    RankId myRank, u32 rankSize, RankId rankInParentComm) const
{
    return HCCL_SUCCESS;
}

HcclResult DfxProfilingReporter::CallReportMc2CommInfo(
    const u32 kfcStreamId, const std::vector<u32>& aicpuStreamsId, const std::string& id, RankId myRank, u32 rankSize,
    RankId rankInParentComm) const
{
    return HCCL_SUCCESS;
}

ProfilingReporterLite::ProfilingReporterLite(
    MirrorTaskManagerLite* mirrorTaskMgrLite, ProfilingHandlerLite* profilingHandlerLite, bool isIndop)
    : mirrorTaskMgrLite_(mirrorTaskMgrLite),
      profilingHandlerLite_(profilingHandlerLite)
{}

ProfilingReporterLite::~ProfilingReporterLite() {}

HcclResult ProfilingReporterLite::Init() { return HCCL_SUCCESS; }

void ProfilingReporterLite::ReportAllTasks() {}

void ProfilingReporterLite::UpdateProfStat() const {}

DlHalFunctionV2::DlHalFunctionV2() : handle_(nullptr) {}

DlHalFunctionV2::~DlHalFunctionV2() {}

DlHalFunctionV2& DlHalFunctionV2::GetInstance()
{
    static DlHalFunctionV2 instance;
    return instance;
}

HcclResult DlHalFunctionV2::DlHalFunctionInit() { return HCCL_SUCCESS; }

HcclResult DlHalFunctionV2::DlHalFunctionEschedInit() { return HCCL_SUCCESS; }

DlProfFunction::DlProfFunction() : handle_(nullptr) { DlProfFunctionStubInit(); }

DlProfFunction::~DlProfFunction() {}

void DlProfFunction::DlProfFunctionStubInit() {}

DlProfFunction& DlProfFunction::GetInstance()
{
    static DlProfFunction instance;
    return instance;
}

HcclResult DlProfFunction::DlProfFunctionInit() { return HCCL_SUCCESS; }

HcclResult DlProfFunction::DlProfFunctionInterInit() { return HCCL_SUCCESS; }

DfxDlProfFunction::DfxDlProfFunction() : handle_(nullptr) { DfxDlProfFunctionStubInit(); }

DfxDlProfFunction::~DfxDlProfFunction() {}

void DfxDlProfFunction::DfxDlProfFunctionStubInit()
{
    dlMsprofRegisterCallback = [](uint32_t, ProfCommandHandle) {
        return (int32_t)0;
    };
    dlMsprofRegTypeInfo = [](uint16_t, uint32_t, const char*) {
        return (int32_t)0;
    };
    dlMsprofReportApi = [](uint32_t, const MsprofApi*) {
        return (int32_t)0;
    };
    dlMsprofReportCompactInfo = [](uint32_t, const VOID_PTR, uint32_t) {
        return (int32_t)0;
    };
    dlMsprofReportAdditionalInfo = [](uint32_t, const VOID_PTR, uint32_t) {
        return (int32_t)0;
    };
    dlMsprofReportBatchAdditionalInfo = [](uint32_t, const VOID_PTR, uint32_t) {
        return (int32_t)0;
    };
    dlMsprofStr2Id = [](const char*, uint32_t) {
        return (uint64_t)0;
    };
    dlMsprofSysCycleTime = []() {
        return (uint64_t)0;
    };
}

DfxDlProfFunction& DfxDlProfFunction::GetInstance()
{
    static DfxDlProfFunction instance;
    return instance;
}

HcclResult DfxDlProfFunction::DfxDlProfFunctionInit() { return HCCL_SUCCESS; }

HcclResult DfxDlProfFunction::DfxDlProfFunctionInterInit() { return HCCL_SUCCESS; }

AicpuDaemonService& AicpuDaemonService::GetInstance()
{
    static AicpuDaemonService instance;
    return instance;
}

void AicpuDaemonService::ServiceRun(void* info) {}

void AicpuDaemonService::ServiceStop(void* info) const {}

void AicpuDaemonService::Register(DaemonFunc* daemonFunc) {}

void AicpuDaemonService::Unregister(DaemonFunc* daemonFunc) {}

void AicpuDaemonService::Break() {}

std::mutex AicpuDaemonService::mutexForFuncs_;

void AicpuDaemonService::Wake() {}

void TaskExceptionHandler::Process(rtExceptionInfo_t* expectionInfo) {}

void TaskExceptionHandler::PrintAicpuErrorMessage(rtExceptionInfo_t* expectionInfo, bool& isExistAicpuError) {}

std::array<TaskExceptionHandler*, 65> TaskExceptionHandlerManager::handlers_;

HcclResult RaGetAuxInfo(const RdmaHandle rdmaHandle, AuxInfoIn auxInfoIn, AuxInfoOut& auxInfoOut)
{
    return HCCL_SUCCESS;
}

void HrtRaSocketGetVnicIpInfos(u32 phyId, DeviceIdType deviceIdType, u32 deviceId, IpAddress& vnicIP) {}

extern "C" {
aclError aclrtExceptionInfoCallbackRegister(aclrtExceptionInfoCallback callback) { return ACL_ERROR_NONE; }
aclError aclrtExceptionInfoCallbackUnregister(aclrtExceptionInfoCallback callback) { return ACL_ERROR_NONE; }
}

HcclResult HrtUnregTaskExceptionCallbackByModule(aclrtExceptionInfoCallback callback) { return HCCL_SUCCESS; }

u32 Hccl::HcclCommunicator::GetRankInParentComm() { return 0; }

const std::string& Hccl::HcclCommunicator::GetId() const
{
    static const std::string id = "group";
    return id;
}

u32 Hccl::HcclCommunicator::GetDeviceLogicId() const { return 0; }

HcclResult Hccl::HcclCommunicator::GetCommConnections(hcomm::CollCommConnections& commConnections)
{
    commConnections = {};
    return HCCL_SUCCESS;
}

HcclResult Hccl::HcclCommunicator::GetCclBufferSharedPtr(std::shared_ptr<Hccl::DevBuffer>& cclBuffer)
{
    return HCCL_SUCCESS;
}

HcclResult CcuCleanTaskKillState(const int32_t deviceLogicId) { return HCCL_SUCCESS; }

uint16_t CcuRep::ParseRepeatNumFromParallelParam(uint64_t parallelParam) { return 3; }

HcclResult GetCcuErrorMsg(
    s32 deviceId, uint16_t status, const ParaCcu& ccuTaskParam, const std::string& groupRankContent,
    std::vector<CcuErrorInfo>& errorInfo)
{
    return HCCL_SUCCESS;
}

HcclResult GetCcuJettys(s32 deviceLogicId, const ParaCcu& ccuTaskParam, std::vector<CcuJetty*>& ccuJettys)
{
    return HCCL_SUCCESS;
}

HcclResult
RaBatchQueryJettyStatus(const std::vector<JettyHandle>& jettyHandles, std::vector<JettyStatus>& jettyAttrs, u32& num)
{
    return HCCL_SUCCESS;
}
HcclResult HrtGetTaskIdAndStreamID(u32& taskId, u32& streamId) { return HCCL_SUCCESS; }

HcclResult CcuCleanDieCkes(const int32_t deviceLogicId, const uint8_t dieId) { return HCCL_SUCCESS; }

DevCapability::DevCapability() {}

DevCapability& DevCapability::GetInstance()
{
    static DevCapability instance;
    return instance;
}

void DevCapability::Init(DevType givenDevType) {}

void DevCapability::Reset() {}

RmtRmaBufferLite::RmtRmaBufferLite(u64 addr, u64 size) : type_(RmaType::RDMA), addr_(addr), size_(size) {}

RmtRmaBufferLite::RmtRmaBufferLite(u64 addr, u64 size, u32 rkey)
    : type_(RmaType::RDMA),
      addr_(addr),
      size_(size),
      rkey_(rkey)
{}

RmtRmaBufferLite::RmtRmaBufferLite(u64 addr, u64 size, u32 tokenId, u32 tokenValue)
    : type_(RmaType::UB),
      addr_(addr),
      size_(size),
      tokenId_(tokenId),
      tokenValue_(tokenValue)
{}

std::string RmtRmaBufferLite::Describe() const { return "RmtRmaBufferLite"; }

RdmaLocalNotify::RdmaLocalNotify(RdmaHandle rdmaHandle, bool devUsed)
    : BaseLocalNotify(RmaType::RDMA, devUsed),
      rdmaHandle(rdmaHandle)
{}

RdmaLocalNotify::~RdmaLocalNotify() {}

void RdmaLocalNotify::Wait(const Stream& stream, u32 timeout) const {}

void RdmaLocalNotify::Post(const Stream& stream) const {}

string RdmaLocalNotify::Describe() const { return "RdmaLocalNotify"; }

std::unique_ptr<Serializable> RdmaLocalNotify::GetExchangeDto() { return nullptr; }

HcclResult HcclCommunicator::SetAccelerator(HcclAccelerator hcclAccelerator, bool isCcuMsAvailable)
{
    return HCCL_SUCCESS;
}

HcclResult HcclCommunicator::SetAccelerator(int32_t accelerator, bool isCcuMsAvailable) { return HCCL_SUCCESS; }

CollOperatorDef CollOperatorDef::GetPackedData(std::vector<char>& byteVector)
{
    (void)byteVector;
    return {};
}

void CheckCollOperator(const CollOperator& localOpData, const CollOperator& remoteOpData)
{
    (void)localOpData;
    (void)remoteOpData;
}

HcclResult HcclCommunicator::GetRankGraphV2(void*& rankGraph) { return HCCL_SUCCESS; }
class CommunicatorImpl {};
HcclCommunicator::HcclCommunicator(const CommParams& commParams, const HcclCommConfig* config)
{
    (void)commParams;
    (void)config;
}
HcclCommunicator::~HcclCommunicator() {}
HcclResult HcclCommunicator::Init(const RankTableInfo& ranktable)
{
    (void)ranktable;
    return HCCL_SUCCESS;
}

void HcclCommunicator::SetRankInfoDetect(std::shared_ptr<void> detect) { (void)detect; }

std::shared_ptr<void> HcclCommunicator::GetRankInfoDetect() const { return nullptr; }

// HcclCommunicator 桩实现：为 HcclCommShrink 缩容特性补充的桩方法
HcclResult HcclCommunicator::GetDevType(DevType& devType)
{
    devType = DevType::DEV_TYPE_950;
    return HCCL_SUCCESS;
}

HcclResult
HcclCommunicator::HcclGetCclBuffer(uintptr_t& cclBufferAddr, size_t& cclBufferSize, HcclMemType& cclBufferMemType)
{
    cclBufferAddr = 0;
    cclBufferSize = 0;
    cclBufferMemType = HCCL_MEM_TYPE_DEVICE;
    return HCCL_SUCCESS;
}

HcclResult HcclCommunicator::CreateSubComm(
    const CommParams& subCommParams, const std::vector<u32>& rankIds, std::shared_ptr<HcclCommunicator>& subHcclComm,
    HcclCommConfig& subConfig)
{
    (void)subCommParams;
    (void)rankIds;
    (void)subConfig;
    subHcclComm = nullptr;
    return HCCL_SUCCESS;
}

HcclResult HcclCommunicator::GetRankIpPortMap(RankIpPortMapPtr& rankIpPortMap)
{
    static auto emptyMap = std::make_shared<std::unordered_map<u32, std::unordered_map<IpAddress, u32>>>();
    rankIpPortMap = emptyMap;
    return HCCL_SUCCESS;
}

// stub：使 GetLocalRankKeyInfo 返回值可配置
namespace {
    Hccl::HcclCommunicator::LocalRankKeyInfo g_stubInfo;
} // namespace

void HcclCommunicator::GetLocalRankKeyInfo(LocalRankKeyInfo& out) const { out = g_stubInfo; }

void HcclSetStubLocalRankInfo(const Hccl::HcclCommunicator::LocalRankKeyInfo& info) { g_stubInfo = info; }

void HcclResetStubLocalRankInfo() { g_stubInfo = {}; }

HcclResult HrtFree(void* devPtr) { return HCCL_SUCCESS; }

HcclResult HrtRaNdaQpCreate(
    RdmaHandle rdmaHandle, NdaOps* ndaOps, uint32_t dmaMode, NdaCqInfo* cqInfo, NdaQpInfo* qpInfo, QpHandle* qpHandle)
{
    return HCCL_SUCCESS;
}

HcclResult HrtRaNdaCqCreate(
    RdmaHandle rdmaHandle, NdaOps* ndaOps, uint32_t dmaMode, uint32_t cqAttrFlags, NdaCqInfo* cqInfo,
    CqHandle* cqHandle)
{
    return HCCL_SUCCESS;
}

HcclResult HrtRaNdaCqDestroy(RdmaHandle rdmaHandle, CqHandle cqHandle) { return HCCL_SUCCESS; }

void HrtRaQpDestroy(QpHandle qpHandle) {}
} // namespace Hccl

// RegisterDerivedCommToGroupMap 桩实现：为 HcclCommShrink/Grow 派生域注册补充的桩函数（全局命名空间）
HcclResult RegisterDerivedCommToGroupMap(std::shared_ptr<Hccl::HcclCommunicator> comm)
{
    (void)comm;
    return HCCL_SUCCESS;
}

namespace Hccl {
class CommunicatorImplLite {
public:
    CommunicatorImplLite(u32 commId) : commId_(commId) {}
    ~CommunicatorImplLite() {}

private:
    u32 commId_;
};

class CommunicatorImplLiteMgr {
public:
    CommunicatorImplLiteMgr();
    ~CommunicatorImplLiteMgr();
    static CommunicatorImplLiteMgr& GetInstance();
    void DestroyComm(u32 commIdIndex);
    CommunicatorImplLite* Get(const u32 commIdIndex);
    std::vector<CommunicatorImplLite*> GetAll();
    void SetEnvConfig(const HcclDeviceEnvConfigLite& envConfig) { envConfig_ = envConfig; }
    const HcclDeviceEnvConfigLite& GetEnvConfig() { return envConfig_; }

private:
    std::unordered_map<u32, std::unique_ptr<CommunicatorImplLite>> communicatorImplLites;
    std::mutex serialMutex;
    HcclDeviceEnvConfigLite envConfig_;
};

CommunicatorImplLiteMgr::CommunicatorImplLiteMgr() {}
CommunicatorImplLiteMgr::~CommunicatorImplLiteMgr() {}

CommunicatorImplLiteMgr& CommunicatorImplLiteMgr::GetInstance()
{
    static CommunicatorImplLiteMgr instance;
    return instance;
}

void CommunicatorImplLiteMgr::DestroyComm(u32 commIdIndex) { (void)commIdIndex; }

CommunicatorImplLite* CommunicatorImplLiteMgr::Get(const u32 commIdIndex)
{
    (void)commIdIndex;
    return nullptr;
}

std::vector<CommunicatorImplLite*> CommunicatorImplLiteMgr::GetAll() { return {}; }

std::string CollOpToString(const BaseCollOperator& collOp) { return "collOp"; }

HcclResult HrtIpcOpenNotifyWithFlag(const char_t* name, uint32_t flags, RtNotify_t& ptr)
{
    ptr = nullptr;
    return HCCL_SUCCESS;
}

HcclResult HrtStreamGetCqId(const aclrtStream ptr, u32& logicCqId)
{
    logicCqId = 0;
    return HCCL_SUCCESS;
}

HcclResult HrtNotifyDestroy(RtNotify_t ptr) { return HCCL_SUCCESS; }

HcclResult HrtGetStreamId(aclrtStream ptr, s32& streamId)
{
    streamId = 0;
    return HCCL_SUCCESS;
}

HcclResult HrtStreamCreateWithFlags(uint32_t priority, uint32_t flag, aclrtStream& ptr)
{
    static aclrtStream stream;
    ptr = stream;
    return HCCL_SUCCESS;
}

HcclResult HrtStreamSetMode(HcclRtStream streamPtr, const uint64_t stmMode) { return HCCL_SUCCESS; }

HcclResult HrtNotifyGetOffset(RtNotify_t ptr, u32& offset)
{
    offset = 0;
    return HCCL_SUCCESS;
}

HcclResult HrtGetNotifyID(RtNotify_t notifyHandle, u32& notifyID)
{
    notifyID = 0;
    return HCCL_SUCCESS;
}

HcclResult HrtDeviceGetBareTgid(s32& pid)
{
    pid = 0;
    return HCCL_SUCCESS;
}

HcclResult HrtSetIpcNotifyPid(aclrtNotify notify, int32_t pid) { return HCCL_SUCCESS; }

HcclResult HrtStreamDestroy(aclrtStream ptr) { return HCCL_SUCCESS; }

HcclResult HrtIpcSetNotifyName(RtNotify_t ptr, char_t* name, uint32_t len) { return HCCL_SUCCESS; }

HcclResult HrtNotifyCreateWithFlag(u32 devId, u32 flag, aclrtNotify& ptr)
{
    static aclrtNotify notify;
    ptr = notify;
    return HCCL_SUCCESS;
}

HcclResult HrtNotifyCreate(s32 deviceLogicId, aclrtNotify& ptr)
{
    static aclrtNotify notify;
    ptr = notify;
    return HCCL_SUCCESS;
}

HcclResult HrtNotifyGetAddr(RtNotify_t notifyHandle, u64& addr)
{
    addr = 0;
    return HCCL_SUCCESS;
}

HcclResult HrtIpcOpenNotify(const char_t* name, RtNotify_t& notify)
{
    notify = nullptr;
    return HCCL_SUCCESS;
}

HcclResult HrtStreamGetSqId(const aclrtStream ptr, u32& sqId)
{
    sqId = 0;
    return HCCL_SUCCESS;
}

HcclResult HrtNotifyRecord(RtNotify_t notifyPtr, aclrtStream streamPtr) { return HCCL_SUCCESS; }

HcclResult HrtNotifyWaitWithTimeOut(RtNotify_t notifyPtr, aclrtStream streamPtr, uint32_t timeOut)
{
    return HCCL_SUCCESS;
}

// AivUbMemTransport 按需 enable p2p 依赖 P2PEnableManager（真实实现 p2p_enable_manager.cc 未编入 stub 库），
// 此处提供最小桩符号；UT 需要控制行为时可用 MOCKER_CPP 拦截这些成员函数
P2PEnableManager& P2PEnableManager::GetInstance()
{
    static P2PEnableManager instance;
    return instance;
}

P2PEnableManager::~P2PEnableManager() {}

HcclResult P2PEnableManager::EnableP2P(std::vector<uint32_t> remoteDevices)
{
    (void)remoteDevices;
    return HCCL_SUCCESS;
}

HcclResult P2PEnableManager::DisableP2P(uint32_t localDeviceLogicID, std::vector<uint32_t> remoteDevices)
{
    (void)localDeviceLogicID;
    (void)remoteDevices;
    return HCCL_SUCCESS;
}

HcclResult P2PEnableManager::WaitP2PEnabled(uint32_t localDeviceLogicID, uint32_t remoteDevicePhysicID, bool& isEnabled)
{
    (void)localDeviceLogicID;
    (void)remoteDevicePhysicID;
    isEnabled = true;
    return HCCL_SUCCESS;
}

P2PTransport::P2PTransport(
    CommonLocRes& commonLocRes, Attribution& attr, const LinkData& linkData, const Socket& socket)
    : BaseMemTransport(commonLocRes, attr, linkData, socket, TransportType::P2P)
{}

// vtable 的 key function（第一个非 inline 虚函数），必须在桩中定义，否则 libhccl_llt.so 链接时 vtable 未定义
P2PTransport::~P2PTransport() {}

HcclResult P2PTransport::GetRemoteMems(uint32_t* memNum, CommMem** remoteMem, char*** memInfos) { return HCCL_SUCCESS; }

HcclResult P2PTransport::GetUniqueIdV2(std::vector<char>& result) { return HCCL_SUCCESS; }

std::string P2PTransport::Describe() const { return ""; }

TransportStatus P2PTransport::GetStatus() { return TransportStatus::READY; }

std::vector<char> P2PTransport::GetUniqueId() { return {}; }

void P2PTransport::Post(u32 index, const Stream& stream) { return; }

void P2PTransport::Read(const RmaBufferSlice& locSlice, const RmtRmaBufferSlice& rmtSlice, const Stream& stream)
{
    return;
}

void P2PTransport::ReadReduce(
    const RmaBufferSlice& locSlice, const RmtRmaBufferSlice& rmtSlice, const ReduceIn& reduceIn, const Stream& stream)
{
    return;
}

void P2PTransport::Write(const RmaBufferSlice& locSlice, const RmtRmaBufferSlice& rmtSlice, const Stream& stream)
{
    return;
}

void P2PTransport::WriteReduce(
    const RmaBufferSlice& locSlice, const RmtRmaBufferSlice& rmtSlice, const ReduceIn& reduceIn, const Stream& stream)
{
    return;
}

P2PConnection::P2PConnection(Socket* socket, const std::string& tag) : RmaConnection(socket, RmaConnType::P2P) {}

void P2PConnection::Connect() { return; }
RmaConnStatus P2PConnection::GetStatus() { return RmaConnStatus::READY; }
string P2PConnection::Describe() const { return ""; }

unique_ptr<BaseTask>
P2PConnection::PrepareRead(const MemoryBuffer& remoteMemBuf, const MemoryBuffer& localMemBuf, const SqeConfig& config)
{
    return nullptr;
}

unique_ptr<BaseTask> P2PConnection::PrepareReadReduce(
    const MemoryBuffer& remoteMemBuf, const MemoryBuffer& localMemBuf, DataType datatype, ReduceOp reduceOp,
    const SqeConfig& config)
{
    return nullptr;
}

unique_ptr<BaseTask>
P2PConnection::PrepareWrite(const MemoryBuffer& remoteMemBuf, const MemoryBuffer& localMemBuf, const SqeConfig& config)
{
    return nullptr;
}

unique_ptr<BaseTask> P2PConnection::PrepareWriteReduce(
    const MemoryBuffer& remoteMemBuf, const MemoryBuffer& localMemBuf, DataType datatype, ReduceOp reduceOp,
    const SqeConfig& config)
{
    return nullptr;
}

std::string RtsCntNotify::Describe() const { return ""; }

std::string Rts1ToNCntNotify::Describe() const { return ""; }

IpcLocalNotify::IpcLocalNotify(bool devUsed) : BaseLocalNotify(RmaType::IPC, devUsed) {}

void IpcLocalNotify::Wait(const Stream& stream, u32 timeout) const { return; }

void IpcLocalNotify::Post(const Stream& stream) const { return; }

std::unique_ptr<Serializable> IpcLocalNotify::GetExchangeDto() { return nullptr; }

string IpcLocalNotify::Describe() const { return ""; }

} // namespace Hccl

HcclResult HcclCommDestroyV2(HcclComm comm) { return HCCL_SUCCESS; }

// Provide a callable target for the weak HCOM V2 entry in UT builds.
extern "C" HcclResult HcomDestroyGroupImplV2(const std::string& group) { return HCCL_SUCCESS; }

HcclResult HcclGetCommNameV2(HcclComm commHandle, char* commName) { return HCCL_SUCCESS; }

HcclResult HcclGetConfigV2(HcclConfig config, HcclConfigValue* configValue)
{
    CHK_PTR_NULL(configValue);
    CHK_PRT_RET(
        config != HCCL_DETERMINISTIC, HCCL_ERROR("Unsupported config type[%d].", static_cast<int32_t>(config)),
        HCCL_E_PARA);
    configValue->value = static_cast<int32_t>(Hccl::EnvConfig::GetInstance().GetAlgoConfig().GetDeterministic());
    return HCCL_SUCCESS;
}

HcclResult
HcclGetCclBuffer(HcclComm comm, uintptr_t& cclBufferAddr, size_t& cclBufferSize, HcclMemType& cclBufferMemType)
{
    return HCCL_SUCCESS;
}

HcclResult HcclGetRankSizeV2(HcclComm comm, uint32_t* rankSize)
{
    if (rankSize != nullptr) {
        *rankSize = 1;
    }
    return HCCL_SUCCESS;
}

HcclResult HcclGetRankGraphV2(const HcclComm* comm, void** rankGraph) { return HCCL_SUCCESS; }

// Provide callable weak targets for V2 entries in UT builds so MOCKER can intercept them safely.
extern "C" {
HcclResult __attribute__((weak)) HcomDestroyV2(void) { return HCCL_SUCCESS; }
HcclResult __attribute__((weak)) HcomCreateGroupImplV2(const std::string&, u32, const std::vector<u32>&)
{
    return HCCL_SUCCESS;
}
HcclResult __attribute__((weak)) HcomGetCommV2(void**) { return HCCL_SUCCESS; }
HcclResult __attribute__((weak)) HcomGetGroupParamsV2(const char*, void*, void**) { return HCCL_SUCCESS; }
HcclResult __attribute__((weak)) HcomInitByFileV2(const char*, const char*) { return HCCL_SUCCESS; }
HcclResult __attribute__((weak)) HcomInitByStringV2(const char*, const char*) { return HCCL_SUCCESS; }
HcclResult __attribute__((weak)) HcclCommGraphGetRankIdV2(s64, u32*) { return HCCL_SUCCESS; }
HcclResult __attribute__((weak)) HcclCommGraphGetRankSizeV2(s64, u32*) { return HCCL_SUCCESS; }
HcclResult __attribute__((weak)) HcclCommGraphAllGatherV2(const char*, void*, void*, u64, HcclDataType, s64, rtStream_t)
{
    return HCCL_SUCCESS;
}
HcclResult __attribute__((weak))
HcomGraphAllReduceV2(const char*, void*, void*, u64, HcclDataType, HcclReduceOp, s64, rtStream_t)
{
    return HCCL_SUCCESS;
}
HcclResult __attribute__((weak))
HcomGraphReduceV2(const char*, void*, void*, u64, HcclDataType, HcclReduceOp, u32, s64, rtStream_t)
{
    return HCCL_SUCCESS;
}
HcclResult __attribute__((weak)) HcomGraphBroadcastV2(const char*, void*, u64, HcclDataType, u32, s64, rtStream_t)
{
    return HCCL_SUCCESS;
}
HcclResult __attribute__((weak))
HcomGraphReduceScatterV2(const char*, void*, void*, u64, HcclDataType, HcclReduceOp, s64, rtStream_t&)
{
    return HCCL_SUCCESS;
}
HcclResult __attribute__((weak)) HcomGraphSendV2(const char*, void*, u64, HcclDataType, u32, u32, s64, rtStream_t&)
{
    return HCCL_SUCCESS;
}
HcclResult __attribute__((weak)) HcomGraphReceiveV2(const char*, void*, u64, HcclDataType, u32, u32, s64, rtStream_t&)
{
    return HCCL_SUCCESS;
}
HcclResult __attribute__((weak)) HcclCommGraphUnloadTaskV2(s64, const char*) { return HCCL_SUCCESS; }
HcclResult __attribute__((weak)) HcclCommInitAllV2(uint32_t, int32_t*, HcclComm*) { return HCCL_SUCCESS; }
HcclResult __attribute__((weak)) HcclCommInitClusterInfoV2(const char*, uint32_t, HcclComm*) { return HCCL_SUCCESS; }
HcclResult __attribute__((weak)) HcclCommInitClusterInfoConfigV2(const char*, uint32_t, HcclCommConfig*, HcclComm*)
{
    return HCCL_SUCCESS;
}
HcclResult __attribute__((weak)) HcclCommInitClusterInfoMemConfigV2(const char*, uint32_t, HcclCommConfig*, HcclComm*)
{
    return HCCL_SUCCESS;
}
HcclResult __attribute__((weak))
HcclCreateSubCommConfigV2(HcclComm*, uint32_t, uint32_t*, uint64_t, uint32_t, HcclCommConfig*, HcclComm*)
{
    return HCCL_SUCCESS;
}
HcclResult __attribute__((weak))
HcclCommInitRootInfoV2(uint32_t, const HcclRootInfo*, uint32_t, HcclComm*, std::string&)
{
    return HCCL_SUCCESS;
}
HcclResult __attribute__((weak))
HcclCommInitRootInfoConfigV2(uint32_t, const HcclRootInfo*, uint32_t, const HcclCommConfig*, HcclComm*)
{
    return HCCL_SUCCESS;
}
HcclResult __attribute__((weak)) HcclCommInitRootInfoScalableV2(
    uint32_t, uint32_t, const HcclRootInfo*, uint32_t, uint32_t, const HcclCommConfig*, HcclComm*)
{
    return HCCL_SUCCESS;
}
HcclResult __attribute__((weak))
HcclAllReduceV2(void*, void*, uint64_t, HcclDataType, HcclReduceOp, HcclComm, aclrtStream)
{
    return HCCL_SUCCESS;
}
HcclResult __attribute__((weak)) HcclBarrierV2(HcclComm, aclrtStream) { return HCCL_SUCCESS; }
HcclResult __attribute__((weak)) HcclBroadcastV2(void*, uint64_t, HcclDataType, uint32_t, HcclComm, aclrtStream)
{
    return HCCL_SUCCESS;
}
HcclResult __attribute__((weak))
HcclReduceScatterV2(void*, void*, uint64_t, HcclDataType, HcclReduceOp, HcclComm, aclrtStream)
{
    return HCCL_SUCCESS;
}
HcclResult __attribute__((weak))
HcclReduceScatterVV2(void*, void*, void*, void*, uint64_t, HcclDataType, HcclReduceOp, HcclComm, aclrtStream)
{
    return HCCL_SUCCESS;
}
HcclResult __attribute__((weak)) HcclScatterV2(void*, void*, uint64_t, HcclDataType, uint32_t, HcclComm, aclrtStream)
{
    return HCCL_SUCCESS;
}
HcclResult __attribute__((weak)) HcclAllGatherV2(void*, void*, uint64_t, HcclDataType, HcclComm, aclrtStream)
{
    return HCCL_SUCCESS;
}
HcclResult __attribute__((weak))
HcclAllGatherVV2(void*, uint64_t, void*, void*, void*, HcclDataType, HcclComm, aclrtStream)
{
    return HCCL_SUCCESS;
}
HcclResult __attribute__((weak)) HcclSendV2(void*, uint64_t, HcclDataType, uint32_t, HcclComm, aclrtStream)
{
    return HCCL_SUCCESS;
}
HcclResult __attribute__((weak)) HcclRecvV2(void*, uint64_t, HcclDataType, uint32_t, HcclComm, aclrtStream)
{
    return HCCL_SUCCESS;
}
HcclResult __attribute__((weak))
HcclAlltoAllV2(const void*, uint64_t, HcclDataType, const void*, uint64_t, HcclDataType, HcclComm, aclrtStream)
{
    return HCCL_SUCCESS;
}
HcclResult __attribute__((weak)) HcclAlltoAllVV2(
    const void*, const void*, const void*, HcclDataType, const void*, const void*, const void*, HcclDataType, HcclComm,
    aclrtStream)
{
    return HCCL_SUCCESS;
}
HcclResult __attribute__((weak))
HcclAlltoAllVCV2(const void*, const void*, HcclDataType, const void*, HcclDataType, HcclComm, rtStream_t)
{
    return HCCL_SUCCESS;
}
HcclResult __attribute__((weak))
HcclReduceV2(void*, void*, uint64_t, HcclDataType, HcclReduceOp, uint32_t, HcclComm, aclrtStream)
{
    return HCCL_SUCCESS;
}
HcclResult __attribute__((weak)) HcclGetAicpuOpStreamAndNotifyV2(HcclComm, rtStream_t*, u8, void**)
{
    return HCCL_SUCCESS;
}
HcclResult __attribute__((weak)) HcclBatchSendRecvV2(HcclSendRecvItem*, uint32_t, HcclComm, aclrtStream)
{
    return HCCL_SUCCESS;
}
HcclResult __attribute__((weak)) HcclCommSuspendV2(HcclComm) { return HCCL_SUCCESS; }
HcclResult __attribute__((weak)) HcclCommResumeV2(HcclComm) { return HCCL_SUCCESS; }
HcclResult __attribute__((weak)) HcclCommUnsetMemoryRangeV2(const HcclComm, void*) { return HCCL_SUCCESS; }
HcclResult __attribute__((weak)) HcclCommActivateCommMemoryV2(const HcclComm, void*, size_t, size_t, void*, uint64_t)
{
    return HCCL_SUCCESS;
}
HcclResult __attribute__((weak)) HcclCommDeactivateCommMemoryV2(const HcclComm, void*) { return HCCL_SUCCESS; }
HcclResult __attribute__((weak)) HcclCommWorkingDevNicSetV2(const HcclComm, uint32_t*, bool*, uint32_t)
{
    return HCCL_SUCCESS;
}
HcclResult __attribute__((weak)) CommGetCCLBufSizeCfgV2(HcclComm, uint64_t*) { return HCCL_SUCCESS; }
HcclResult __attribute__((weak)) HcclAllocComResourceByTilingV2(HcclComm, const void*, void*, void**)
{
    return HCCL_SUCCESS;
}
HcclResult __attribute__((weak)) HcclCommResPrepareV2(HcclComm, char*, void*, void**) { return HCCL_SUCCESS; }
}

namespace Hccl {

HcclResult TpManager::GetTpInfo(const RaUbGetTpInfoParam& param, TpInfo& tpInfo, bool isSync)
{
    tpInfo.tpHandle = 1;
    tpInfo.mappedJettyPriority = static_cast<uint32_t>(param.qos & 0xFU);
    tpInfo.hasMappedJettyPriority = true;
    return HcclResult::HCCL_SUCCESS;
}

HcclResult TpManager::ReleaseTpInfo(const RaUbGetTpInfoParam& param, const TpInfo& tpInfo)
{
    (void)param;
    (void)tpInfo;
    return HcclResult::HCCL_SUCCESS;
}

HcclResult TpManager::GetTpTotalTimeout(const TpAttrInfo& tpAttrInfo, uint32_t& tpTimeOutMs)
{
    (void)tpAttrInfo;
    tpTimeOutMs = 0;
    return HcclResult::HCCL_SUCCESS;
}

uint32_t TpManager::TaHwValueToMs(uint8_t hwValue)
{
    uint8_t gear = hwValue / 8;
    switch (gear) {
        case 0:
            return 512;
        case 1:
            return 4000;
        case 2:
            return 8000;
        case 3:
            return 32000;
        default:
            return 8000;
    }
}

uint8_t TpManager::FindMinTaHwValue(uint32_t tpTotalTimeoutMs)
{
    if (tpTotalTimeoutMs < 512)
        return 0;
    if (tpTotalTimeoutMs < 4000)
        return 8;
    if (tpTotalTimeoutMs < 8000)
        return 16;
    return 24;
}

uint8_t TpManager::CalcTaTimeout(TpProtocol tpProtocol, uint8_t taTimeOut, uint32_t tpTimeOutMs)
{
    uint8_t envValue = (taTimeOut != TA_TIMEOUT_NOT_SET) ? taTimeOut : ((tpProtocol == TpProtocol::CTP) ? 8 : 16);
    if (tpProtocol == TpProtocol::CTP) {
        return envValue;
    }
    uint32_t envTimeOutMs = TaHwValueToMs(envValue);
    if (envTimeOutMs <= tpTimeOutMs) {
        return FindMinTaHwValue(tpTimeOutMs);
    }
    return envValue;
}

HcclResult ReleaseUbConnectionTp(
    const int32_t devLogicId, const IpAddress& locAddr, const IpAddress& rmtAddr, const TpProtocol tpProtocol,
    TpInfo& tpInfo, const uint32_t requestQos)
{
    // 与源码同步：返回释放结果供调用方审计（stub 环境无 TpManager 缓存，恒成功）
    (void)devLogicId;
    (void)locAddr;
    (void)rmtAddr;
    (void)tpProtocol;
    (void)requestQos;
    tpInfo.tpHandle = 0;
    return HCCL_SUCCESS;
}

HrtRaUbLocalMemRegOutParam HrtRaUbLocalMemReg(RdmaHandle handle, const HrtRaUbLocMemRegParam& in)
{
    (void)handle;
    (void)in;
    return HrtRaUbLocalMemRegOutParam{};
}

HrtRaUbJettyCreatedOutParam HrtRaUbCreateJetty(RdmaHandle handle, const HrtRaUbCreateJettyParam& in)
{
    return HrtRaUbJettyCreatedOutParam{};
}

void HrtRaUbDestroyJetty(JettyHandle jettyHandle) {}

HrtRaUbJettyImportedOutParam RaUbImportJetty(RdmaHandle handle, u8* key, u32 keyLen, u32 tokenValue)
{
    return HrtRaUbJettyImportedOutParam{};
}

void HrtRaUbUnimportJetty(RdmaHandle handle, TargetJettyHandle targetJettyHandle) {}

HrtRaUbJettyImportedOutParam
RaUbTpImportJetty(RdmaHandle handle, u8* key, u32 keyLen, u32 tokenValue, const JettyImportCfg& jettyImportCfg)
{
    return HrtRaUbJettyImportedOutParam{};
}

ReqHandleResult HrtRaGetAsyncReqResult(RequestHandle& reqHandle) { return ReqHandleResult::COMPLETED; }
} // namespace Hccl

int32_t HcommChannelRegisterDfx(
    ChannelHandle channel,
    std::function<HcclResult(unsigned int, unsigned int, const Hccl::TaskParam&, unsigned long long)> callback)
{
    return 0;
}

namespace Hccl {
using namespace std;

RdmaHandle HrtRaUbCtxInit(const HrtRaUbCtxInitParamDef& in) { return reinterpret_cast<RdmaHandle>(0x1); }

u64 HrtRaUbCreateJfc(RdmaHandle handle, CqCreateInfo& cqInfo, HrtUbJfcMode jfcMode, u32 cqDepth) { return 0x2; }

u64 HrtRaUbCreateJfcUserCtl(RdmaHandle handle, CqCreateInfo& cqInfo) { return 0x3; }

SocketHandle HrtRaSocketInit(HrtNetworkMode netMode, RaInterface& in) { return reinterpret_cast<SocketHandle>(0x04); }

vector<HrtDevEidInfo> HrtRaGetDevEidInfoList(const HRaInfo& raInfo) { return {}; }

HcclResult HrtRaGetEidByIp(RdmaHandle handle, const vector<IpAddress>& ipV4Address, vector<IpAddress>& eidAddrList)
{
    return HCCL_SUCCESS;
}

HcclResult HrtGetUboeFlagEnable(u32 devPhyId) { return HCCL_E_NOT_FOUND; }

HcclResult HraGetRtpEnable(RdmaHandle handle, bool& rtpEnable)
{
    (void)handle;
    rtpEnable = false;
    return HCCL_SUCCESS;
}

pair<uint32_t, uint32_t> HraGetDieAndFuncId(RdmaHandle handle)
{
    return make_pair(static_cast<uint32_t>(0), static_cast<uint32_t>(0));
}

pair<u64, uint32_t> RaUbAllocTokenIdHandle(RdmaHandle handle)
{
    return make_pair(static_cast<u64>(0), static_cast<uint32_t>(0));
}

void HrtRaInit(HRaInitConfig& cfg) {}

HcclResult HrtOpenTsdProcess(u32 deviceLogicId) { return HCCL_SUCCESS; }
} // namespace Hccl

RankTableCrcBridge& RankTableCrcBridge::GetInstance()
{
    static RankTableCrcBridge instance;
    return instance;
}

RankTableCrcBridge::~RankTableCrcBridge() = default;

u32 RankTableCrcBridge::ConsumeRankTableJsonCrc(s32 deviceLogicId) { return 0; }

namespace Hccl {

DfxProfilingReporterLite::DfxProfilingReporterLite(DfxProfilingHandlerLite* profilingHandlerLite)
    : profilingHandlerLite_(profilingHandlerLite)
{}

DfxProfilingReporterLite::~DfxProfilingReporterLite() {}

HcclResult DfxProfilingReporterLite::Init() { return HCCL_SUCCESS; }

void DfxProfilingReporterLite::ReportAllTasks(const std::vector<ThreadHandle>& threads, const DfxCommContext& ctx) {}

void DfxProfilingReporterLite::ReportStreamTask(TaskInfoCircularQueue* taskQueue, const DfxCommContext& ctx) {}

void DfxProfilingReporterLite::UpdateProfStat() {}

HcclResult EnvPlfDebugConfig::Parse() { return HCCL_SUCCESS; }

u64 EnvPlfDebugConfig::GetConfigValue() const { return 0; }

void PrintTaskLog(u32 streamId, u32 taskId, const TaskParam& taskParam, u32 remoteRankId)
{
    (void)streamId;
    (void)taskParam;
    (void)remoteRankId;
}

} // namespace Hccl

int32_t HcommNewThreadRegisterDfx(ThreadHandle thread, std::function<void(Hccl::TaskInfoCircularQueue*)> callback)
{
    (void)thread;
    (void)callback;
    return 0;
}

int32_t HcommNewThreadRegisterGetLatestDfxOpInfo(ThreadHandle thread, std::function<const void*()> callback)
{
    (void)thread;
    (void)callback;
    return 0;
}

namespace Hccl {
// UT hook：next 用例通过该钩子驱动 Socket::Accept 的成功/超时分支（默认空 = 无连接）
std::function<HcclResult(const std::string&, std::shared_ptr<Socket>&)> g_utSocketAcceptHook;

// UT stub：Socket::Accept 默认无连接（供 SocketMgr::AcceptSocket 所在 stub 库链接；真实实现由 socket.cc 提供，
// 在同时链接真实 socket.cc 的用例二进制中由可执行文件内的定义优先）
HcclResult Socket::Accept(const std::string& tag, std::shared_ptr<Socket>& acceptedSocket, u32 acceptTimeOut)
{
    (void)acceptTimeOut;
    acceptedSocket = nullptr;
    if (g_utSocketAcceptHook != nullptr) {
        return g_utSocketAcceptHook(tag, acceptedSocket);
    }
    return HCCL_E_AGAIN;
}
} // namespace Hccl

namespace hccl {
// UT 侧适配：aicpu_ts_thread.cc 在 UT(hccl_llt) 中以 CCL_KERNEL_AICPU 编入，用于验证 AICPU-ts 通道级
// inline-reduce 数据面分支；该宏会同时编掉其 #ifndef CCL_KERNEL_AICPU 的 Entity 导出实现，而 host 侧
// thread.cc / thread_entity_resources.cc 仍引用这两个成员。此处补齐同语义实现（委托仓库既有 *Common
// 辅助函数），行为与未定义该宏的 host 编译完全一致，仅用于消除 UT 链接期的未定义符号。
HcclResult AicpuTsThread::PreAllocThreadEntity(ThreadHandle& handle, CommEngine targetEngine)
{
    return PreAllocThreadEntityCommon(*this, threadHandleMap_, handle, targetEngine);
}

ThreadEntityResources* AicpuTsThread::GetThreadEntityResources(CommEngine targetEngine) const
{
    return GetThreadEntityResourcesCommon(threadHandleMap_, targetEngine);
}
} // namespace hccl

// ub_conn_lite.cc 以 CCL_KERNEL_AICPU 编译后，等满等待路径会引用这些符号。
bool IsBatchLaunchMode() { return false; }

u32 GetSqFullTimeOut() { return 1; } // 1s 超时兜底，避免单测长时间等待

HcclResult HandleDispatchAllStreams() { return HCCL_SUCCESS; }
