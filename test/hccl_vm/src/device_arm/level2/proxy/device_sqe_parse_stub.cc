/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// 日志染色: 模块 tag (须在 include sim_log.h 之前)
#define HCCL_VM_MODULE "DEVICE"

#include "device_sqe_parse_stub.h"

#include <cstdint>
#include <cstring>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#include "hccl_task_collection.h"
#include "operation_data/operation_data_ops.h"
#include "runtime_state/db_sim_runner_common.h"
#include "runtime_state/db_sim_runner_ops.h"
#include "runtime_state/sim_tp_protocol.h"
#include "sim_capacity_limits.h"
#include "sim_log.h"
#include "sim_ip_address.h"
#include "sim_task_identity.h"
#include "sqe_v82_stub.h"
#include "store_sim_run_mode.h"
#include "udma_data_struct_stub.h"

constexpr int SHIFT_BIT32 = 32;
// SDMA strideMode0 的 lengthMove 为 32bit：下发 4GiB 会截断成 0，硬件按模 2^32
// 回绕把 0 解释为 4GiB；故桩读到 0（stride==0 排除 strideMode2）时还原为 4GiB。
constexpr uint64_t SDMA_LENGTH_WRAP_4GB = 1ULL << 32;
static uint32_t g_currSqeGroupId = 0;

// 任务身份解析: CurrOpDetailId() → OpDetailTab(commId/rankId/deviceId), 公共入口与 UT 共用
bool ResolveCurrentTaskIdentity(TaskIdentity& identity)
{
    const auto& context = HcclSim::g_hcommLevel2Context;
    if (sim::operation::CurrOpDetailId() == 0 && context.active) {
        identity = {HcclSim::HCOMM_LEVEL2_CAPTURE_ID, context.rankId, context.deviceId};
        return true;
    }
    if (sim::operation::CurrOpDetailId() == 0) {
        // 未经过算子入口劫持（如 HcclBarrier）时 opDetailId 为 0：
        // 按当前设备查 Communicator 表取首行作默认身份，供 SQE 任务标注
        auto members = sim::runtime::Db::GetByPred<sim::runtime::Communicator>(
            HcclSim::Storage::Eq(&sim::runtime::Communicator::device_id, GetCurDeviceKey()));
        if (!members.ok() || !members.value.has_value() || members->empty()) {
            HCCL_VM_ERROR("cannot resolve task identity for opDetailId={}", sim::operation::CurrOpDetailId());
            return false;
        }
        identity.commId = members->front().id;
        identity.rankId = members->front().rank_id;
        identity.deviceId = GetCurDeviceKey();
        HCCL_VM_WARN(
            "sqe parse falls back to default communicator, commId={}, rankId={}, deviceId={}", identity.commId,
            identity.rankId, identity.deviceId);
        return true;
    }
    // 同一 kernel 的 SQE 解析共用同一 opDetailId, 单条目缓存避免每条 SQE 重复查库
    static thread_local uint32_t s_cachedOpDetailId{0};
    static thread_local TaskIdentity s_cachedIdentity{};
    if (sim::operation::CurrOpDetailId() == s_cachedOpDetailId) {
        identity = s_cachedIdentity;
        return true;
    }
    if (sim::operation::QueryOpDetailIdentity(
            sim::operation::CurrOpDetailId(), identity.commId, identity.rankId, identity.deviceId)
            != 0
        || identity.commId == 0) {
        HCCL_VM_ERROR("cannot resolve task identity for opDetailId={}", sim::operation::CurrOpDetailId());
        return false;
    }
    s_cachedOpDetailId = sim::operation::CurrOpDetailId();
    s_cachedIdentity = identity;
    return true;
}

namespace {
void SetTaskIdentity(HcclTaskMetaData& task, const TaskIdentity& identity)
{
    task.commId = identity.commId;
    task.rankId = identity.rankId;
    task.deviceId = identity.deviceId;
    if (identity.commId == HcclSim::HCOMM_LEVEL2_CAPTURE_ID) {
        task.captureLevel = 2U;
        task.validationPhase = HcclSim::g_hcommLevel2Context.phase;
        task.captureKind = HcclSim::g_hcommLevel2Context.payloadKernel ? 2U : 0U;
    }
}

// WQE 内 rmtEid 为 uint32[4] 小端字存储, 16字节整体翻转后与 ranktable.json
// 十六进制串字节序(EndPoint.eid/RankEidMap 同序)一致, rmEid 统一存该序
void CopyRmtEidFromWqe(uint8_t* dst, const uint8_t* src)
{
    for (uint32_t i = 0; i < HcclSim::URMA_EID_LEN; ++i) {
        dst[i] = src[HcclSim::URMA_EID_LEN - i - 1];
    }
}

// 评估模式: deviceId字段承载通信域rankId
void SetRemoteNotifyEndpointsEstimate(
    HcclTaskMetaData& task, const TaskIdentity& identity, uint32_t remoteDeviceId, uint32_t remoteRankId)
{
    const uint32_t localDeviceId = GetCurDeviceKey();
    task.taskData.notify.srcDeviceId = identity.rankId;
    task.taskData.notify.dstDeviceId = remoteRankId;
    HCCL_VM_INFO(
        "recorded Notify endpoints, localDeviceId={}, remoteDeviceId={}, srcDeviceId={}, dstDeviceId={}, notifyId={}",
        localDeviceId, remoteDeviceId, identity.rankId, remoteRankId, task.taskData.notify.notifyId);
}

// 非评估模式: deviceId字段表达针织deviceId
void SetNotifySourceDevice(HcclTaskMetaData& task)
{
    task.taskData.notify.srcDeviceId = GetCurDeviceKey();
    task.taskData.notify.dstDeviceId = 0;
}

void SetRemoteNotifyEndpoints(HcclTaskMetaData& task, uint32_t remoteDeviceId)
{
    const uint32_t localDeviceId = GetCurDeviceKey();
    task.taskData.notify.srcDeviceId = localDeviceId;
    task.taskData.notify.dstDeviceId = remoteDeviceId;
    HCCL_VM_INFO(
        "recorded Notify endpoints, localDeviceId={}, remoteDeviceId={}, notifyId={}", localDeviceId, remoteDeviceId,
        task.taskData.notify.notifyId);
}

// Drain(UbTransportLiteImpl::Drain) 的 UDMA READ 以本端 notify ID 为目的地址
bool ParseDavidDrainReadSqeWithIdentity(
    uint64_t locAddr, uint32_t streamId, uint32_t jettyId, const TaskIdentity& identity, HcclTaskMetaData& taskMeta)
{
    const uint64_t notifyTaskId = HcclSim::MakeNotifyTaskId(identity.deviceId, locAddr);
    if (!HcclSim::IsValidNotifyTaskId(notifyTaskId)) {
        HCCL_VM_ERROR(
            "skip drain READ notify record: invalid notify id, locAddr=0x{:x}, deviceId={}, streamId={}, jettyId={}",
            locAddr, identity.deviceId, streamId, jettyId);
        return false;
    }

    taskMeta.taskType = HccLTaskMetaType::NOTIFY_RECORD;
    taskMeta.profInfo = HcclTaskProfInfo(
        ProfTaskParamType::TASK_NOTIFY_RECORD, ProfLinkType::LINK_UB, ProfTransportType::TRANSPORT_UB);
    taskMeta.taskData.notify.notifyId = notifyTaskId;
    SetNotifySourceDevice(taskMeta);
    HCCL_VM_INFO(
        "drain READ into local notify: locAddr={:#x}, deviceId={}, notifyId={:#x}, streamId={}, jettyId={}", locAddr,
        identity.deviceId, notifyTaskId, streamId, jettyId);
    PrintTaskMetaData(taskMeta);
    InsertTaskToCollectionDev(&taskMeta);
    return true;
}

bool AnnotateUbTransfer(
    HcclTaskMetaData& task, bool isRead, uint8_t srcType, uint8_t dstType, uint64_t srcRaw, uint64_t dstRaw)
{
    if (task.captureLevel != 2U) {
        return true;
    }
    auto jetty = sim::runtime::Db::GetOneByPred<sim::runtime::RaJetty>(HcclSim::Storage::And(
        HcclSim::Storage::Eq(&sim::runtime::RaJetty::jetty_id, task.jettyId),
        HcclSim::Storage::Eq(&sim::runtime::RaJetty::pid, static_cast<uint64_t>(getppid())),
        HcclSim::Storage::Eq(&sim::runtime::RaJetty::mode, HcclSim::HCCL_VM_JETTY_MODE_USER_CTL_NORMAL)));
    if (!jetty.ok()) {
        HcclSim::g_hcommLevel2Context.failed = true;
        return false;
    }
    uint8_t protocol = 0U;
    if (srcType != 1U || dstType != 1U || !sim::runtime::ResolveJettyTpProtocol(*jetty.value, protocol)) {
        HCCL_VM_ERROR("cannot resolve actual TP resources for jetty {:d}", jetty->id);
        HcclSim::g_hcommLevel2Context.failed = true;
        return false;
    }
    auto& transfer = task.taskData.transMem;
    transfer.protocol = protocol;
    transfer.operation = isRead ? 2U : 1U;
    transfer.srcMemType = srcType;
    transfer.dstMemType = dstType;
    auto& capture = HcclSim::g_hcommLevel2Context;
    if (!capture.payloadKernel) {
        return true;
    }
    for (const auto& span : capture.spans) {
        if (srcRaw < span.src || dstRaw < span.dst || srcRaw - span.src != dstRaw - span.dst) {
            continue;
        }
        const uint64_t offset = srcRaw - span.src;
        if (offset >= span.length || transfer.len > span.length - offset || transfer.srcOffset < offset
            || transfer.dstOffset < offset) {
            continue;
        }
        task.captureKind = 1U;
        transfer.validationTransferId = span.id;
        transfer.requestedSrcOffset = transfer.srcOffset - offset;
        transfer.requestedDstOffset = transfer.dstOffset - offset;
        transfer.requestedLength = span.length;
        return true;
    }
    if (isRead && capture.flagSize != 0U && srcRaw == capture.remoteFlag && dstRaw == capture.localFlag
        && transfer.len == capture.flagSize) {
        task.captureKind = 2U;
        return true;
    }
    HCCL_VM_ERROR("HiXL southbound transfer does not match payload or completion flag");
    capture.failed = true;
    return false;
}

} // namespace

void ParseA5SqeFromSqBuffer(uint32_t devId, struct halSqCqConfigInfo* info)
{
    TaskIdentity identity{};
    if (!ResolveCurrentTaskIdentity(identity)) {
        HCCL_VM_ERROR("cannot parse SQE without current task identity");
        return;
    }
    // 运行模式，区分评估/非评估模式路径
    const bool estimateMode = sim::IsEstimateMode();
    uint32_t streamId = info->sqId;
    int tail = info->value[0];
    int head = GetSqTail(streamId);
    UpdateSqTail(streamId, tail);

    uint8_t* sqBuffer = nullptr;
    GetSqBufferAddr(&sqBuffer);

    // 计算本轮下发的SQE的数量
    int sqeCnt = (HCCL_SQE_MAX_CNT + tail - head) % HCCL_SQE_MAX_CNT;
    //  临时缓冲区，用于存放从sqBuffer拷贝的数据
    uint8_t tempBuffer[HCCL_SQE_SIZE * HCCL_SQE_MAX_CNT];
    if (tail >= head) {
        // 数据未绕圈，直接拷贝
        memcpy(tempBuffer, sqBuffer + head * HCCL_SQE_SIZE, sqeCnt * HCCL_SQE_SIZE);
    } else {
        // 数据绕圈，分两次拷贝
        int firstPart = HCCL_SQE_MAX_CNT - head; // 从head到缓冲区  末尾的拷贝数量
        int secondPart = tail;                   // 从缓冲区开头到tail的拷贝数量
        memcpy(tempBuffer, sqBuffer + head * HCCL_SQE_SIZE, firstPart * HCCL_SQE_SIZE);
        memcpy(tempBuffer + firstPart * HCCL_SQE_SIZE, sqBuffer, secondPart * HCCL_SQE_SIZE);
    }

    for (int i = 0; i < sqeCnt; i++) {
        int sqOffIndex = i;
        void* sqeBuf = static_cast<uint8_t*>(tempBuffer) + sqOffIndex * HCCL_SQE_SIZE;
        Rt91095StarsSqeHeader* header = reinterpret_cast<Rt91095StarsSqeHeader*>(sqeBuf);
        switch (header->type) {
            case static_cast<int>(Rt91095StarsSqeType::RT_91095_SQE_TYPE_SDMA): {
                estimateMode ? ParseDavidSDMASqeEstimate(streamId, sqeBuf, identity) :
                               ParseDavidSDMASqeWithIdentity(streamId, sqeBuf, identity);
                break;
            }
            case static_cast<int>(Rt91095StarsSqeType::RT_91095_SQE_TYPE_NOTIFY_WAIT): {
                estimateMode ? ParseDavidNotifySqeEstimate(streamId, sqeBuf, false, identity) :
                               ParseDavidNotifySqeWithIdentity(streamId, sqeBuf, false, identity);
                break;
            }
            case static_cast<int>(Rt91095StarsSqeType::RT_91095_SQE_TYPE_NOTIFY_RECORD): {
                estimateMode ? ParseDavidNotifySqeEstimate(streamId, sqeBuf, true, identity) :
                               ParseDavidNotifySqeWithIdentity(streamId, sqeBuf, true, identity);
                break;
            }
            case static_cast<int>(Rt91095StarsSqeType::RT_91095_SQE_TYPE_WRITE_VALUE): {
                estimateMode ? ParseDavidWriteValueSqeEstimate(streamId, sqeBuf, identity) :
                               ParseDavidWriteValueSqeWithIdentity(streamId, sqeBuf, identity);
                break;
            }
            case static_cast<int>(Rt91095StarsSqeType::RT_91095_SQE_TYPE_UBDMA): {
                ParseDavidUDMASqeWithIdentity(streamId, sqeBuf, identity);
                break;
            }
            default: {
                HCCL_VM_ERROR("not support sqe type[{}].", static_cast<uint32_t>(header->type));
                if (HcclSim::g_hcommLevel2Context.active) {
                    HcclSim::g_hcommLevel2Context.failed = true;
                }
                break;
            }
        }
    }
}

// 评估模式: 保留原始设备地址, deviceId字段承载通信域rankId
void ParseDavidSDMASqeEstimate(uint32_t streamId, void* sqeBuf, const TaskIdentity& identity)
{
    Rt91095StarsMemcpySqe* sqe = reinterpret_cast<Rt91095StarsMemcpySqe*>(sqeBuf);
    HcclTaskMetaData taskMeta;
    SetTaskIdentity(taskMeta, identity);
    taskMeta.streamId = streamId;
    taskMeta.jettyId = UINT32_MAX;

    uint64_t length = (sqe->u.strideMode0.lengthMove == 0) ? SDMA_LENGTH_WRAP_4GB : sqe->u.strideMode0.lengthMove;
    uint64_t srcOffset = GetFull64BitAddr(sqe->u.strideMode0.srcAddrLow, sqe->u.strideMode0.srcAddrHigh);
    uint64_t dstOffset = GetFull64BitAddr(sqe->u.strideMode0.dstAddrLow, sqe->u.strideMode0.dstAddrHigh);

    // 与非评估模式对齐：src 为暂存地址（如 kernel args）不生成 Task，按原始地址直接执行
    if (!ResolveTaskAddressLocalOrImported(srcOffset, GetCurDeviceKey()).ok()) {
        if (sqe->opcode == 0) { // memcpy
            auto dstResolution = ResolveTaskAddressLocalOrImported(dstOffset, GetCurDeviceKey());
            if (!dstResolution.ok()) {
                HCCL_VM_ERROR(
                    "skip direct-exec SDMA memcpy (estimate) because dst address resolution failed, srcAddr=0x{:x}, "
                    "dstAddr=0x{:x}, code={}, diagnostic={}",
                    srcOffset, dstOffset, static_cast<uint32_t>(dstResolution.code), dstResolution.diagnostic);
                return;
            }
            if (length > dstResolution->mappedEndAddress - dstOffset) {
                HCCL_VM_ERROR(
                    "skip direct-exec SDMA memcpy (estimate): length exceeds dst registered range, srcAddr=0x{:x}, "
                    "dstAddr=0x{:x}, len={}, dstRangeEnd=0x{:x}",
                    srcOffset, dstOffset, length, dstResolution->mappedEndAddress);
                return;
            }
            memcpy(reinterpret_cast<void*>(dstOffset), reinterpret_cast<const void*>(srcOffset), length);
            HCCL_VM_INFO(
                "direct-exec SDMA memcpy (estimate, unresolved host-staging src), srcAddr=0x{:x}, dstAddr=0x{:x}, "
                "len={}, no task collected",
                srcOffset, dstOffset, length);
        } else { // reduce：保持跳过
            HCCL_VM_WARN(
                "skip SDMA reduce SQE (estimate) because src address resolution failed, srcAddr=0x{:x}", srcOffset);
        }
        return;
    }

    if (sqe->opcode == 0) { // 表示是memcpy
        taskMeta.taskType = HccLTaskMetaType::MEM_CPY;
        taskMeta.profInfo = HcclTaskProfInfo(
            ProfTaskParamType::TASK_SDMA, ProfLinkType::LINK_ONCHIP,
            ProfTransportType::TRANSPORT_LOCAL); // 评估模式 src/dst 同本设备
        taskMeta.taskData.transMem.srcDeviceId = identity.rankId;
        taskMeta.taskData.transMem.srcOffset = srcOffset;
        taskMeta.taskData.transMem.dstDeviceId = identity.rankId;
        taskMeta.taskData.transMem.dstOffset = dstOffset;
        taskMeta.taskData.transMem.len = length;
        InsertTaskToCollectionDev(&taskMeta);
        PrintTaskMetaData(taskMeta);
    } else { // reduce
        taskMeta.taskType = HccLTaskMetaType::REDUCE;
        taskMeta.profInfo = HcclTaskProfInfo(
            ProfTaskParamType::TASK_REDUCE_INLINE, ProfLinkType::LINK_ONCHIP,
            ProfTransportType::TRANSPORT_LOCAL); // 评估模式 src/dst 同本设备
        taskMeta.taskData.reduce.reduceOp = ParseReduceTypeDavid(sqe->opcode);
        taskMeta.taskData.reduce.dataType = ParseDataTypeDavid(sqe->opcode);
        taskMeta.taskData.reduce.srcDeviceId = identity.rankId;
        taskMeta.taskData.reduce.srcOffset = srcOffset;
        taskMeta.taskData.reduce.dstDeviceId = identity.rankId;
        taskMeta.taskData.reduce.dstOffset = dstOffset;
        taskMeta.taskData.reduce.dataCount = length;
        InsertTaskToCollectionDev(&taskMeta);
        PrintTaskMetaData(taskMeta);
    }
}

// 非评估模式: 虚拟地址 + 地址反查 deviceId
void ParseDavidSDMASqeWithIdentity(uint32_t streamId, void* sqeBuf, const TaskIdentity& identity)
{
    Rt91095StarsMemcpySqe* sqe = reinterpret_cast<Rt91095StarsMemcpySqe*>(sqeBuf);
    HcclTaskMetaData taskMeta;
    SetTaskIdentity(taskMeta, identity);
    taskMeta.streamId = streamId;
    taskMeta.jettyId = UINT32_MAX;

    uint64_t length = (sqe->u.strideMode0.lengthMove == 0) ? SDMA_LENGTH_WRAP_4GB : sqe->u.strideMode0.lengthMove;
    // SDMA 的 src/dst 有两种地址来源，必须分别按属主解析：
    // 1) 本设备映射地址——片内搬运/归约，以及 host 暂存块（aclrtMalloc 返回的 dev_mapped_ptr），
    //    落在本设备的 VirtualMemBlock 分片内；
    // 2) 对端设备内存——A5 跨 PCIe switch 组无 UB 直连时 hcomm 走 P2P 传输
    //    （P2PTransportLiteImpl::Read/ReadReduce → SdmaCopy(src=对端 buffer, dst=本地)），
    //    该地址是 aclrtIpcMemImportByKey 返回的导入地址，属主是对端设备，
    //    而 SDMA SQE 内既无 rmtEid 也无 deviceId（对比 UBDMA 靠 rmtEid 定位对端），
    //    只能按导入映射(IpcMemImport)反查属主。
    // 故统一走 ResolveTaskAddressLocalOrImported：先本设备口径，未命中再导入映射口径；
    // 两者返回同一 TaskAddressResolution 口径（virtualAddress + physicalDeviceId）。
    const uint64_t localDeviceId = GetCurDeviceKey();
    auto srcResolution = ResolveTaskAddressLocalOrImported(
        GetFull64BitAddr(sqe->u.strideMode0.srcAddrLow, sqe->u.strideMode0.srcAddrHigh), localDeviceId);
    if (!srcResolution.ok()) {
        if (HcclSim::g_hcommLevel2Context.active) {
            HcclSim::g_hcommLevel2Context.failed = true;
            return;
        }
        if (sim::IsCheckOnlyMode()) {
            HCCL_VM_ERROR("check-only mode does not support direct memory access, please switch to normal mode");
            return;
        }
        // 数据库异常不能作为未注册 CPU 暂存地址处理。
        if (srcResolution.code != HcclSim::Storage::DbCode::NOT_FOUND) {
            HCCL_VM_ERROR("cannot resolve SDMA source: {}", srcResolution.diagnostic);
            return;
        }
        // 适配 AlltoAllVC 新增的 LocalCopyMatrixRow，实现 AICPU 直读本卡 sendCounts，至 cclBuffer
        // src 为 device 侧的暂存地址（kernel args，未登记到 VirtualMemBlock）：不生成 Task 直接执行
        const uint64_t srcAddr = GetFull64BitAddr(sqe->u.strideMode0.srcAddrLow, sqe->u.strideMode0.srcAddrHigh);
        const uint64_t dstAddr = GetFull64BitAddr(sqe->u.strideMode0.dstAddrLow, sqe->u.strideMode0.dstAddrHigh);
        if (sqe->opcode == 0) { // memcpy
            auto dstResolution = ResolveTaskAddressLocalOrImported(dstAddr, localDeviceId);
            if (!dstResolution.ok()) {
                HCCL_VM_ERROR(
                    "skip direct-exec SDMA memcpy because dst address resolution failed, srcAddr=0x{:x}, "
                    "dstAddr=0x{:x}, localDeviceId={:d}, code={}, diagnostic={}",
                    srcAddr, dstAddr, localDeviceId, static_cast<uint32_t>(dstResolution.code),
                    dstResolution.diagnostic);
                return;
            }
            if (length > dstResolution->mappedEndAddress - dstAddr) {
                HCCL_VM_ERROR(
                    "skip direct-exec SDMA memcpy: length exceeds dst registered range, srcAddr=0x{:x}, "
                    "dstAddr=0x{:x}, len={}, dstRangeEnd=0x{:x}, localDeviceId={:d}",
                    srcAddr, dstAddr, length, dstResolution->mappedEndAddress, localDeviceId);
                return;
            }
            memcpy(reinterpret_cast<void*>(dstAddr), reinterpret_cast<const void*>(srcAddr), length);
            HCCL_VM_INFO(
                "direct-exec SDMA memcpy (unresolved host-staging src), srcAddr=0x{:x}, dstAddr=0x{:x}, len={}, "
                "localDeviceId={:d}, no task collected",
                srcAddr, dstAddr, length, localDeviceId);
        } else { // reduce：保持跳过
            HCCL_VM_WARN(
                "skip SDMA reduce SQE because src address resolution failed, srcAddr=0x{:x}, localDeviceId={:d}, "
                "code={}, diagnostic={}",
                srcAddr, localDeviceId, static_cast<uint32_t>(srcResolution.code), srcResolution.diagnostic);
        }
        return;
    }
    auto dstResolution = ResolveTaskAddressLocalOrImported(
        GetFull64BitAddr(sqe->u.strideMode0.dstAddrLow, sqe->u.strideMode0.dstAddrHigh), localDeviceId);
    if (!dstResolution.ok()) {
        HCCL_VM_ERROR(
            "skip SDMA SQE because dst address resolution failed, dstAddr=0x{:x}, localDeviceId={:d}, code={}, "
            "diagnostic={}",
            GetFull64BitAddr(sqe->u.strideMode0.dstAddrLow, sqe->u.strideMode0.dstAddrHigh), localDeviceId,
            static_cast<uint32_t>(dstResolution.code), dstResolution.diagnostic);
        return;
    }
    const uint64_t srcOffset = srcResolution->virtualAddress;
    const uint64_t dstOffset = dstResolution->virtualAddress;
    const uint32_t srcDeviceId = srcResolution->physicalDeviceId;
    const uint32_t dstDeviceId = dstResolution->physicalDeviceId;
    // 同设备为本地搬运(ONCHIP+LOCAL), 跨设备为跨片 SDMA 通道(PCIE+SDMA), 对齐 hcomm P2P transport
    const ProfLinkType link = (srcDeviceId == dstDeviceId) ? ProfLinkType::LINK_ONCHIP : ProfLinkType::LINK_PCIE;
    const ProfTransportType transport
        = (srcDeviceId == dstDeviceId) ? ProfTransportType::TRANSPORT_LOCAL : ProfTransportType::TRANSPORT_SDMA;

    if (sqe->opcode == 0) { // 表示是memcpy
        taskMeta.taskType = HccLTaskMetaType::MEM_CPY;
        taskMeta.profInfo = HcclTaskProfInfo(ProfTaskParamType::TASK_SDMA, link, transport);
        taskMeta.taskData.transMem.srcOffset = srcOffset;
        taskMeta.taskData.transMem.dstOffset = dstOffset;
        taskMeta.taskData.transMem.dstDeviceId = dstDeviceId;
        taskMeta.taskData.transMem.srcDeviceId = srcDeviceId;
        taskMeta.taskData.transMem.len = length;
        InsertTaskToCollectionDev(&taskMeta);
        PrintTaskMetaData(taskMeta);
    } else { // reduce
        taskMeta.taskType = HccLTaskMetaType::REDUCE;
        taskMeta.profInfo = HcclTaskProfInfo(ProfTaskParamType::TASK_REDUCE_INLINE, link, transport);
        taskMeta.taskData.reduce.reduceOp = ParseReduceTypeDavid(sqe->opcode);
        taskMeta.taskData.reduce.dataType = ParseDataTypeDavid(sqe->opcode);
        taskMeta.taskData.reduce.srcOffset = srcOffset;
        taskMeta.taskData.reduce.dstOffset = dstOffset;
        taskMeta.taskData.reduce.dstDeviceId = dstDeviceId;
        taskMeta.taskData.reduce.srcDeviceId = srcDeviceId;
        taskMeta.taskData.reduce.dataCount = length;
        InsertTaskToCollectionDev(&taskMeta);
        PrintTaskMetaData(taskMeta);
    }
}

// 评估模式: deviceId字段承载通信域rankId
void ParseDavidNotifySqeEstimate(uint32_t streamId, void* sqeBuf, bool isPost, const TaskIdentity& identity)
{
    Rt91095StarsNotifySqe* sqe = reinterpret_cast<Rt91095StarsNotifySqe*>(sqeBuf);
    HcclTaskMetaData taskMeta;
    SetTaskIdentity(taskMeta, identity);
    taskMeta.streamId = streamId;
    taskMeta.jettyId = UINT32_MAX;
    taskMeta.taskType = isPost ? HccLTaskMetaType::NOTIFY_RECORD : HccLTaskMetaType::NOTIFY_WAIT;
    taskMeta.profInfo = HcclTaskProfInfo(
        isPost ? ProfTaskParamType::TASK_NOTIFY_RECORD : ProfTaskParamType::TASK_NOTIFY_WAIT, ProfLinkType::LINK_ONCHIP,
        ProfTransportType::TRANSPORT_LOCAL); // 本端 notify
    const uint64_t notifyId = sqe->notifyId;
    taskMeta.taskData.notify.notifyId = notifyId;
    taskMeta.taskData.notify.srcDeviceId = identity.rankId;
    taskMeta.taskData.notify.dstDeviceId = identity.rankId;
    PrintTaskMetaData(taskMeta);
    InsertTaskToCollectionDev(&taskMeta);
}

// 非评估模式: notify端点仅deviceId维度, 对端device置0
void ParseDavidNotifySqeWithIdentity(uint32_t streamId, void* sqeBuf, bool isPost, const TaskIdentity& identity)
{
    Rt91095StarsNotifySqe* sqe = reinterpret_cast<Rt91095StarsNotifySqe*>(sqeBuf);
    HcclTaskMetaData taskMeta;
    SetTaskIdentity(taskMeta, identity);
    taskMeta.streamId = streamId;
    taskMeta.jettyId = UINT32_MAX;
    taskMeta.taskType = isPost ? HccLTaskMetaType::NOTIFY_RECORD : HccLTaskMetaType::NOTIFY_WAIT;
    taskMeta.profInfo = HcclTaskProfInfo(
        isPost ? ProfTaskParamType::TASK_NOTIFY_RECORD : ProfTaskParamType::TASK_NOTIFY_WAIT, ProfLinkType::LINK_ONCHIP,
        ProfTransportType::TRANSPORT_LOCAL); // 本端 notify
    const uint32_t deviceNotifyId = static_cast<uint32_t>(sqe->notifyId);
    const uint64_t notifyTaskId = HcclSim::MakeNotifyTaskId(identity.deviceId, deviceNotifyId);
    if (!HcclSim::IsValidNotifyTaskId(notifyTaskId)) {
        HCCL_VM_ERROR(
            "invalid rank-scoped notify SQE: deviceId={:d}, deviceNotifyId={:d}", identity.deviceId, deviceNotifyId);
        return;
    }
    taskMeta.taskData.notify.notifyId = notifyTaskId;
    SetNotifySourceDevice(taskMeta);
    PrintTaskMetaData(taskMeta);
    InsertTaskToCollectionDev(&taskMeta);
}

namespace {
// A5 上 WRITE_VALUE(type8) 仅用于 P2P(PCIe) 通道的跨芯片 notify record:
// P2PTransportLiteImpl::BuildNotifyRecordTask → RtsqA5::P2PWriteValue → BuildA5SqeP2pWriteValue,
// 往对端 notify 写地址写立即数 1(NOTIFY_RECORD_WRITE_VALUE), awsize 固定 32bit, DFX 上下文 LINK_PCIE+SDMA。
// writeAddr 由 rtGetNotifyAddress 桩下发, 是 device 作用域的 notifyTaskId
// ([deviceKey<<22]|[shmIdx<<17]|deviceNotifyId), 与对端 NOTIFY_WAIT 任务的 notifyId 同源, 故可直接
// 透传用于 checker 的 record/wait 配对。
constexpr uint32_t kNotifyRecordWriteValue = 1;

bool ResolveWriteValueNotify(
    const Rt91095StarsWriteValueSqe* sqe, uint32_t streamId, uint32_t deviceKey, uint64_t& notifyTaskId)
{
    if (sqe->awsize != RT_91095_STARS_WRITE_VALUE_SIZE_TYPE_32BIT
        || sqe->writeValuePart[0] != kNotifyRecordWriteValue) {
        HCCL_VM_ERROR(
            "unsupported WRITE_VALUE SQE, only P2P notify record(awsize=32bit, value=1) is supported: "
            "awsize={:d}, writeValue={:d}, subType={:d}, va={:d}, streamId={:d}",
            static_cast<uint32_t>(sqe->awsize), sqe->writeValuePart[0], sqe->subType, static_cast<uint32_t>(sqe->va),
            streamId);
        return false;
    }

    uint64_t writeAddr = GetFull64BitAddr(sqe->writeAddrLow, sqe->writeAddrHigh);

    uint32_t shmIdx = 0;
    uint64_t offset = 0;
    if (TryResolveShmNotifyAddr(writeAddr, shmIdx, offset)) {
        notifyTaskId = HcclSim::MakeNotifyTaskId(deviceKey, static_cast<uint32_t>(offset), shmIdx);
        HCCL_VM_INFO(
            "WRITE_VALUE from shm: writeAddr={:#x}, shmIdx={}, offset={}, deviceKey={}, notifyTaskId={:#x}, "
            "streamId={:d}",
            writeAddr, shmIdx, offset, deviceKey, notifyTaskId, streamId);
    } else {
        notifyTaskId = writeAddr;
    }

    if (!HcclSim::IsValidNotifyTaskId(notifyTaskId)) {
        HCCL_VM_ERROR(
            "invalid WRITE_VALUE notify: writeAddr={:#x}, notifyTaskId={:#x}, streamId={:d}", writeAddr, notifyTaskId,
            streamId);
        return false;
    }
    return true;
}

void FillWriteValueNotifyTask(HcclTaskMetaData& taskMeta, uint32_t streamId, uint64_t notifyTaskId)
{
    taskMeta.streamId = streamId;
    taskMeta.jettyId = UINT32_MAX;
    taskMeta.taskType = HccLTaskMetaType::NOTIFY_RECORD;
    // 对齐 hcomm P2PTransportLiteImpl::BuildNotifyRecordTask 的 DFX 上下文: LINK_PCIE + SDMA
    taskMeta.profInfo = HcclTaskProfInfo(
        ProfTaskParamType::TASK_NOTIFY_RECORD, ProfLinkType::LINK_PCIE, ProfTransportType::TRANSPORT_SDMA);
    taskMeta.taskData.notify.notifyId = notifyTaskId;
}
} // namespace

// 评估模式: deviceId字段承载通信域rankId; 对端device不查表(Communicator无对端行), 仅记rank
// （file-static 定义在下方，此处前置声明供本函数解 deviceKey→通信域 rank）
static bool GetCommRankCached(uint64_t commId, uint64_t deviceId, uint32_t& rankId);

void ParseDavidWriteValueSqeEstimate(uint32_t streamId, void* sqeBuf, const TaskIdentity& identity)
{
    Rt91095StarsWriteValueSqe* sqe = reinterpret_cast<Rt91095StarsWriteValueSqe*>(sqeBuf);
    uint64_t notifyTaskId = 0;
    if (!ResolveWriteValueNotify(sqe, streamId, identity.deviceId, notifyTaskId)) {
        return;
    }

    // 按内嵌 deviceKey 反解通信域 rankId，保持评估模式"deviceId 字段承载 comm rankId"的填充语义
    const uint32_t rmtDeviceKey = HcclSim::GetNotifyTaskDeviceKey(notifyTaskId);
    uint32_t rmtRankForEstimate = UINT32_MAX;
    if (!GetCommRankCached(identity.commId, rmtDeviceKey, rmtRankForEstimate)) {
        HCCL_VM_WARN(
            "estimate WRITE_VALUE cannot resolve comm rank, commId={:d}, rmtDeviceKey={:d}, streamId={:d}",
            identity.commId, rmtDeviceKey, streamId);
    }

    HcclTaskMetaData taskMeta;
    SetTaskIdentity(taskMeta, identity);
    FillWriteValueNotifyTask(taskMeta, streamId, notifyTaskId);
    SetRemoteNotifyEndpointsEstimate(taskMeta, identity, UINT32_MAX, rmtRankForEstimate);
    PrintTaskMetaData(taskMeta);
    InsertTaskToCollectionDev(&taskMeta);
}

// 非评估模式: writeAddr自带对端deviceKey(Device表主键), 按主键直查对端设备后落跨芯片notify record
void ParseDavidWriteValueSqeWithIdentity(uint32_t streamId, void* sqeBuf, const TaskIdentity& identity)
{
    Rt91095StarsWriteValueSqe* sqe = reinterpret_cast<Rt91095StarsWriteValueSqe*>(sqeBuf);
    uint64_t notifyTaskId = 0;
    if (!ResolveWriteValueNotify(sqe, streamId, identity.deviceId, notifyTaskId)) {
        return;
    }

    // 按内嵌 deviceKey 直查对端设备，不再经通信域 rank 反查（多通信域下 rank 口径不一致会落空）
    const uint32_t rmtDeviceKey = HcclSim::GetNotifyTaskDeviceKey(notifyTaskId);
    const auto rmtDeviceRes = sim::runtime::Db::GetById<sim::runtime::Device>(rmtDeviceKey);
    if (!rmtDeviceRes.ok()) {
        HCCL_VM_ERROR(
            "skip WRITE_VALUE SQE because remote device resolution failed, rmtDeviceKey={:d}, streamId={:d}",
            rmtDeviceKey, streamId);
        return;
    }

    HcclTaskMetaData taskMeta;
    SetTaskIdentity(taskMeta, identity);
    FillWriteValueNotifyTask(taskMeta, streamId, notifyTaskId);
    SetRemoteNotifyEndpoints(taskMeta, static_cast<uint32_t>(rmtDeviceRes->id));
    PrintTaskMetaData(taskMeta);
    InsertTaskToCollectionDev(&taskMeta);
}

// 反推本批 ci（上一门铃 pi，模 65536）。pi 为 u16 自由递增（按 WQEBB 计：普通 WQE +1、
// WN +2），槽位 = piPos % ringDepth（合同见 sim_capacity_limits.h）。无状态回扫：从 pi
// 按 WQE 起始锚点向后数 cqe=1 批末标记（每批恰一个），第 2 个标记末尾即 ci。
//   - 命中全零槽（真实 WQE 恒 se=1 必非零）= 新环未写区，返回 0；
//   - 扫满一圈无第二标记（满环批/丢门铃）→ 兜底 ci=pi-ringDepth，WARN。
// 取址恒在环内，回扫以 ringDepth 为界，不越界、不死循环。
uint32_t CalculateCiValue(uint64_t wqeBuffer, uint32_t piValue, uint32_t ringDepth)
{
    constexpr uint32_t PI_MOD = HcclSim::HCCL_VM_UB_PI_MOD;
    const uint32_t pi = piValue & (PI_MOD - 1);
    auto readHeader = [&](uint32_t piPos) {
        return reinterpret_cast<const UdmaSqeCommon*>(wqeBuffer + (piPos % ringDepth) * HCCL_WQE_SIZE);
    };
    uint32_t piPos = (pi + PI_MOD - 2) & (PI_MOD - 1); // 首探 pi-2（notify 占两槽）
    uint32_t cqeCnt = 0;
    for (uint32_t step = 0; step < ringDepth; ++step) {
        const UdmaSqeCommon* ubCommon = readHeader(piPos);
        if (ubCommon->opcode != UdmaSqOpcode::UDMA_OPC_WRITE_WITH_NOTIFY) {
            // pi-2 非 notify 起始 → 批末为 64B WQE，锚 pi-1（与旧实现步进一致）
            piPos = (piPos + 1) & (PI_MOD - 1);
            ubCommon = readHeader(piPos);
        }
        uint32_t words[2] = {0, 0};
        memcpy(words, ubCommon, sizeof(words));
        if (words[0] == 0 && words[1] == 0) {
            return 0; // 从未写过区域：新环，从环头解析
        }
        if (ubCommon->cqe == 1) {
            ++cqeCnt;
            if (cqeCnt == 2) {
                const uint32_t wqeSlots = (ubCommon->opcode == UdmaSqOpcode::UDMA_OPC_WRITE_WITH_NOTIFY) ? 2 : 1;
                return (piPos + wqeSlots) & (PI_MOD - 1);
            }
        }
        piPos = (piPos + PI_MOD - 2) & (PI_MOD - 1);
    }
    HCCL_VM_WARN(
        "CalculateCiValue full-lap fallback: pi[{}] ringDepth[{}] cqeCnt[{}], ci=pi-ringDepth", pi, ringDepth, cqeCnt);
    return (pi + PI_MOD - ringDepth) & (PI_MOD - 1);
}

// UDMA 统一入口: 骨架同主线, case 内按运行模式分派;
// 本端 lcEid 经 jettyId 查询, 评估/非评估模式均随 jetty 路径任务下发。
// WQE 环为环形缓冲：槽位 = piPos % ringDepth；notify WQE 起始槽 = ringDepth-1 时
// hcomm 跨环尾拆分（前 64B 在尾槽、后 32B 在槽 0，ub_conn_lite.cc
// LaunchOneWqeWithNotify），解析前拼装到本地连续 128B。
void ParseDavidUDMASqeWithIdentity(uint32_t streamId, void* sqeBuf, const TaskIdentity& identity)
{
    Rt91095StarsUbdmaDBmodeSqe* ubSqe = reinterpret_cast<Rt91095StarsUbdmaDBmodeSqe*>(sqeBuf);
    uint32_t jettyId = ubSqe->jettyId1;
    uint64_t wqeBuffer = 0;
    uint32_t ringDepth = 0;
    uint8_t lcEid[HcclSim::URMA_EID_LEN] = {0};
    bool eidResolved = false;
    // 一次读取供给 WQE 基址、环深与 lcEid（原 GetWqebufferByJettyId/GetLocalEidByJettyId
    // 两次同谓词查询同一行合并；错误分支语义不变：行定位失败按致命返回，
    // EID 链失败仅记日志继续）。
    if (!GetWqeBufferAndLocalEidByJettyId(jettyId, wqeBuffer, ringDepth, lcEid, eidResolved) || wqeBuffer == 0) {
        HCCL_VM_ERROR("GetWqebufferByJettyId failed or returned null, jettyId[{}].", jettyId);
        return;
    }

    // SQE+多WQE场景, 组号 = 门铃批号 (环形递增 1..255, 0 保留为未打标)
    g_currSqeGroupId = g_currSqeGroupId % 255u + 1u;

    if (!eidResolved) {
        HCCL_VM_ERROR("GetLocalEidByJettyId failed, jettyId[{}].", jettyId);
    }

    const uint32_t piValue = ubSqe->piValue1;
    const uint32_t ciValue = CalculateCiValue(wqeBuffer, piValue, ringDepth);
    // u16 模差 = 本批 WQEBB 槽数（天然覆盖 65536→0 回绕）
    const uint32_t slotCount = (piValue - ciValue) & (HcclSim::HCCL_VM_UB_PI_MOD - 1);
    if (slotCount == 0) {
        HCCL_VM_INFO(
            "jettyId[{}] ciVal[{}] piValue[{}] streamId[{}] empty batch.", jettyId, ciValue, piValue, streamId);
        return;
    }
    if (slotCount > ringDepth) {
        HCCL_VM_ERROR(
            "jettyId[{}] invalid batch: ciVal[{}] piValue[{}] count[{}] > ringDepth[{}] streamId[{}].", jettyId,
            ciValue, piValue, slotCount, ringDepth, streamId);
        return;
    }

    HCCL_VM_INFO(
        "jettyId[{}] ciVal[{}] piValue[{}] streamId[{}] ringDepth[{}].", jettyId, ciValue, piValue, streamId,
        ringDepth);
    const bool estimateMode = sim::IsEstimateMode();
    uint32_t consumed = 0;
    while (consumed < slotCount) {
        const uint32_t piPos = (ciValue + consumed) & (HcclSim::HCCL_VM_UB_PI_MOD - 1);
        const uint32_t slot = piPos % ringDepth;
        uint64_t wqeAddr = wqeBuffer + slot * HCCL_WQE_SIZE;
        const UdmaSqeCommon* ubCommon = reinterpret_cast<const UdmaSqeCommon*>(wqeAddr);
        switch (ubCommon->opcode) {
            case static_cast<int>(UdmaSqOpcode::UDMA_OPC_WRITE):
            case static_cast<int>(UdmaSqOpcode::UDMA_OPC_READ): {
                const bool isRead = (ubCommon->opcode == static_cast<uint32_t>(UdmaSqOpcode::UDMA_OPC_READ));
                estimateMode ?
                    ParseDavidUBReadWriteSqeEstimate(wqeAddr, streamId, jettyId, isRead, identity, lcEid) :
                    ParseDavidUBReadWriteSqeWithIdentity(wqeAddr, streamId, jettyId, isRead, identity, lcEid);
                consumed += 1;
                break;
            }
            case static_cast<int>(UdmaSqOpcode::UDMA_OPC_WRITE_WITH_NOTIFY): {
                // 占 128 字节两个 WQE；起始槽 = ringDepth-1 时 hcomm 跨环尾拆分，
                // 拼装本地连续 128B（尾槽 64B + 槽 0 64B）再解析。
                alignas(64) uint8_t straddleBuf[HCCL_WQE_SIZE * 2];
                uint64_t parseAddr = wqeAddr;
                if (slot == ringDepth - 1) {
                    memcpy(straddleBuf, reinterpret_cast<const void*>(wqeAddr), HCCL_WQE_SIZE);
                    memcpy(straddleBuf + HCCL_WQE_SIZE, reinterpret_cast<const void*>(wqeBuffer), HCCL_WQE_SIZE);
                    parseAddr = reinterpret_cast<uint64_t>(straddleBuf);
                }
                estimateMode ?
                    ParseDavidUBWriteWithNotifySqeEstimate(parseAddr, streamId, jettyId, identity, lcEid) :
                    ParseDavidUBWriteWithNotifySqeWithIdentity(parseAddr, streamId, jettyId, identity, lcEid);
                consumed += 2; // 占128字节两个WQE
                break;
            }
            case static_cast<int>(UdmaSqOpcode::UDMA_OPC_NOP): {
                // task-cache VOp 掩码 notify/零计数占位 WQE（sgeNum=0、无 notify），硬件空操作，不落任务
                HCCL_VM_INFO(
                    "jettyId[{}] NOP placeholder skipped (no task), piPos[{}] slot[{}] streamId[{}].", jettyId, piPos,
                    slot, streamId);
                consumed += 1;
                break;
            }
            default: {
                HCCL_VM_ERROR(
                    "not support opcode[{}], jettyId[{}] ciVal[{}] piValue[{}] piPos[{}] slot[{}] ringDepth[{}].",
                    static_cast<uint32_t>(ubCommon->opcode), jettyId, ciValue, piValue, piPos, slot, ringDepth);
                if (HcclSim::g_hcommLevel2Context.active) {
                    HcclSim::g_hcommLevel2Context.failed = true;
                }
                return;
            }
        }
    }
}

// 评估模式: 原始地址 + EID 解析对端(deviceId字段承载rankId), 收集lcEid
void ParseDavidUBReadWriteSqeEstimate(
    uint64_t wqeAddr, uint32_t streamId, uint32_t jettyId, bool isRead, const TaskIdentity& identity,
    const uint8_t* lcEid)
{
    UdmaSqeWrite* ubWqe = reinterpret_cast<UdmaSqeWrite*>(wqeAddr);
    HcclTaskMetaData taskMeta;
    SetTaskIdentity(taskMeta, identity);
    taskMeta.streamId = streamId;
    taskMeta.jettyId = jettyId;
    taskMeta.sqeGroupId = g_currSqeGroupId;
    CopyRmtEidFromWqe(taskMeta.rmEid, reinterpret_cast<const uint8_t*>(ubWqe->comm.rmtEid));
    if (lcEid != nullptr) {
        memcpy(taskMeta.lcEid, lcEid, sizeof(taskMeta.lcEid));
    }

    uint32_t rmtDeviceId = 0;
    if (!GetRmtDeviceIdByEid(reinterpret_cast<const uint8_t*>(ubWqe->comm.rmtEid), rmtDeviceId)) {
        HCCL_VM_ERROR(
            "skip UDMA SQE because remote device resolution failed, streamId={}, jettyId={}", streamId, jettyId);
        return;
    }
    // 对端rankId: rank增强信息, 解析失败(如非EID模式)不丢任务, 以UINT32_MAX标记
    uint32_t rmtRankId = UINT32_MAX;
    if (!GetRmtRankIdByEid(reinterpret_cast<const uint8_t*>(ubWqe->comm.rmtEid), rmtRankId)) {
        rmtRankId = UINT32_MAX;
    }
    // case1:UbConnLite::InlineWrite 写Notify
    if (ubWqe->comm.inlineEn == 1) {
        uint64_t notifyAddr = GetFull64BitAddr(ubWqe->comm.rmtAddrLow, ubWqe->comm.rmtAddrHigh);
        taskMeta.taskType = HccLTaskMetaType::NOTIFY_RECORD;
        taskMeta.profInfo = HcclTaskProfInfo(
            ProfTaskParamType::TASK_UB_INLINE_WRITE, ProfLinkType::LINK_UB,
            ProfTransportType::TRANSPORT_UB); // hcomm UbTransportLite: UB+UB
        taskMeta.taskData.notify.notifyId = notifyAddr;
        SetRemoteNotifyEndpointsEstimate(taskMeta, identity, rmtDeviceId, rmtRankId);
        PrintTaskMetaData(taskMeta);
        InsertTaskToCollectionDev(&taskMeta);
        return;
    }

    uint64_t length = static_cast<uint64_t>(ubWqe->u.sge.length);
    uint64_t locAddr = GetFull64BitAddr(ubWqe->u.sge.dataAddrLow, ubWqe->u.sge.dataAddrHigh);
    uint64_t rmtAddr = GetFull64BitAddr(ubWqe->comm.rmtAddrLow, ubWqe->comm.rmtAddrHigh);
    uint64_t srcOffset = isRead ? rmtAddr : locAddr;
    uint64_t dstOffset = isRead ? locAddr : rmtAddr;
    // 评估模式: deviceId字段承载通信域rankId, write = src 本端/dst 对端, read = src 对端/dst 本端
    uint32_t srcRankId = isRead ? rmtRankId : identity.rankId;
    uint32_t dstRankId = isRead ? identity.rankId : rmtRankId;
    taskMeta.taskType = HccLTaskMetaType::MEM_CPY;
    taskMeta.profInfo = HcclTaskProfInfo(
        ProfTaskParamType::TASK_UB, ProfLinkType::LINK_UB,
        ProfTransportType::TRANSPORT_UB); // hcomm UbTransportLite: UB+UB
    taskMeta.taskData.transMem.srcDeviceId = srcRankId;
    taskMeta.taskData.transMem.srcOffset = srcOffset;
    taskMeta.taskData.transMem.dstDeviceId = dstRankId;
    taskMeta.taskData.transMem.dstOffset = dstOffset;
    taskMeta.taskData.transMem.len = length;

    // case3:UbConnLite::WriteReduce Reduce
    if (ubWqe->comm.udfFlag == 1) {
        taskMeta.taskType = HccLTaskMetaType::REDUCE;
        taskMeta.profInfo = HcclTaskProfInfo(
            ProfTaskParamType::TASK_UB_REDUCE_INLINE, ProfLinkType::LINK_UB, ProfTransportType::TRANSPORT_UB);
        taskMeta.taskData.reduce.reduceOp = ParseUbReduceTypeDavid(ubWqe->comm.inlinedata.udfData.reduceOp);
        taskMeta.taskData.reduce.dataType = ParseUbDataTypeDavid(ubWqe->comm.inlinedata.udfData.reduceType);
        taskMeta.taskData.reduce.srcDeviceId = srcRankId;
        taskMeta.taskData.reduce.srcOffset = srcOffset;
        taskMeta.taskData.reduce.dstDeviceId = dstRankId;
        taskMeta.taskData.reduce.dstOffset = dstOffset;
        taskMeta.taskData.reduce.dataCount = length;
    }

    PrintTaskMetaData(taskMeta);
    InsertTaskToCollectionDev(&taskMeta);
}

namespace {
std::mutex g_commRankCacheMtx;
std::unordered_map<uint64_t, uint32_t> g_commRankCache; // key=(commId<<32)|deviceId，只缓存正结果
} // namespace

// normal/check-only 直接查询；estimate 保留原有正结果缓存和未命中重试语义。
static bool GetCommRankCached(uint64_t commId, uint64_t deviceId, uint32_t& rankId)
{
    if (!sim::IsEstimateMode()) {
        return sim::runtime::GetCommRankByDeviceId(commId, deviceId, rankId);
    }
    const uint64_t key = (commId << 32U) | (deviceId & 0xFFFFFFFFU);
    {
        std::lock_guard<std::mutex> lock(g_commRankCacheMtx);
        auto it = g_commRankCache.find(key);
        if (it != g_commRankCache.end()) {
            rankId = it->second;
            return true;
        }
    }
    if (!sim::runtime::GetCommRankByDeviceId(commId, deviceId, rankId)) {
        return false;
    }
    std::lock_guard<std::mutex> lock(g_commRankCacheMtx);
    g_commRankCache.emplace(key, rankId);
    return true;
}

// 非评估模式: 虚拟地址 + 地址反查deviceId
void ParseDavidUBReadWriteSqeWithIdentity(
    uint64_t wqeAddr, uint32_t streamId, uint32_t jettyId, bool isRead, const TaskIdentity& identity,
    const uint8_t* lcEid)
{
    UdmaSqeWrite* ubWqe = reinterpret_cast<UdmaSqeWrite*>(wqeAddr);
    HcclTaskMetaData taskMeta;
    SetTaskIdentity(taskMeta, identity);
    taskMeta.streamId = streamId;
    taskMeta.jettyId = jettyId;
    taskMeta.sqeGroupId = g_currSqeGroupId;
    // 主线为原序 memcpy; CI 统一翻转序, 对齐 EndPoint.eid/ranktable.json 字节序
    CopyRmtEidFromWqe(taskMeta.rmEid, reinterpret_cast<const uint8_t*>(ubWqe->comm.rmtEid));
    if (lcEid != nullptr) {
        memcpy(taskMeta.lcEid, lcEid, sizeof(taskMeta.lcEid));
    }

    uint32_t rmtDeviceId = 0;
    if (!GetRmtDeviceIdByEid(reinterpret_cast<const uint8_t*>(ubWqe->comm.rmtEid), rmtDeviceId)) {
        if (HcclSim::g_hcommLevel2Context.active) {
            HcclSim::g_hcommLevel2Context.failed = true;
        }
        HCCL_VM_ERROR(
            "skip UDMA SQE because remote device resolution failed, streamId={}, jettyId={}", streamId, jettyId);
        return;
    }
    // case1:UbConnLite::InlineWrite 写Notify
    if (ubWqe->comm.inlineEn == 1) {
        uint64_t notifyAddr = GetFull64BitAddr(ubWqe->comm.rmtAddrLow, ubWqe->comm.rmtAddrHigh);
        taskMeta.taskType = HccLTaskMetaType::NOTIFY_RECORD;
        taskMeta.profInfo = HcclTaskProfInfo(
            ProfTaskParamType::TASK_UB_INLINE_WRITE, ProfLinkType::LINK_UB,
            ProfTransportType::TRANSPORT_UB); // hcomm UbTransportLite: UB+UB
        const uint64_t notifyTaskId = HcclSim::MakeNotifyTaskId(rmtDeviceId, notifyAddr);
        taskMeta.taskData.notify.notifyId = notifyTaskId;
        SetRemoteNotifyEndpoints(taskMeta, rmtDeviceId);
        PrintTaskMetaData(taskMeta);
        InsertTaskToCollectionDev(&taskMeta);
        return;
    }

    uint64_t length = static_cast<uint64_t>(ubWqe->u.sge.length);
    // loc 为当前设备映射、rmt 为远端设备（EID 解析出的 rmtDeviceId）映射：
    // 两端各按 (映射设备, 映射地址) 一次定位，虚拟地址与物理属主同取；
    // READ 时 src=远端/dst=本地，WRITE 时 src=本地/dst=远端，任务字段语义不变。
    const uint64_t locAddr = GetFull64BitAddr(ubWqe->u.sge.dataAddrLow, ubWqe->u.sge.dataAddrHigh);
    const uint64_t localDeviceId = GetCurDeviceKey();
    auto locResolution = ResolveTaskAddress(locAddr, localDeviceId, length);
    if (!locResolution.ok()) {
        // READ 目的地址可能是本端 notify ID(Drain), 命中则转 NOTIFY_RECORD; 其余保持原报错
        if (isRead && ParseDavidDrainReadSqeWithIdentity(locAddr, streamId, jettyId, identity, taskMeta)) {
            return;
        }
        HCCL_VM_ERROR(
            "skip UDMA SQE because local address resolution failed, locAddr=0x{:x}, localDeviceId={}, "
            "isRead={}, len={}, code={}, diagnostic={}, streamId={}, jettyId={}",
            locAddr, localDeviceId, isRead, length, static_cast<uint32_t>(locResolution.code), locResolution.diagnostic,
            streamId, jettyId);
        return;
    }
    const uint64_t rmtAddr = GetFull64BitAddr(ubWqe->comm.rmtAddrLow, ubWqe->comm.rmtAddrHigh);
    auto rmtResolution = ResolveTaskAddress(rmtAddr, rmtDeviceId, length);
    if (!rmtResolution.ok()) {
        HCCL_VM_ERROR(
            "skip UDMA SQE because remote address resolution failed, rmtAddr=0x{:x}, rmtDeviceId={}, "
            "isRead={}, len={}, code={}, diagnostic={}, streamId={}, jettyId={}",
            rmtAddr, rmtDeviceId, isRead, length, static_cast<uint32_t>(rmtResolution.code), rmtResolution.diagnostic,
            streamId, jettyId);
        return;
    }
    const auto& srcResolution = isRead ? rmtResolution : locResolution;
    const auto& dstResolution = isRead ? locResolution : rmtResolution;
    const uint64_t srcOffset = srcResolution->virtualAddress;
    const uint64_t dstOffset = dstResolution->virtualAddress;
    const uint32_t srcDeviceId = srcResolution->physicalDeviceId;
    const uint32_t dstDeviceId = dstResolution->physicalDeviceId;
    taskMeta.taskType = HccLTaskMetaType::MEM_CPY;
    taskMeta.profInfo = HcclTaskProfInfo(
        ProfTaskParamType::TASK_UB, ProfLinkType::LINK_UB,
        ProfTransportType::TRANSPORT_UB); // hcomm UbTransportLite: UB+UB
    taskMeta.taskData.transMem.srcOffset = srcOffset;
    taskMeta.taskData.transMem.dstOffset = dstOffset;
    taskMeta.taskData.transMem.dstDeviceId = dstDeviceId;
    taskMeta.taskData.transMem.srcDeviceId = srcDeviceId;
    taskMeta.taskData.transMem.len = length;

    const uint64_t localRaw = GetFull64BitAddr(ubWqe->u.sge.dataAddrLow, ubWqe->u.sge.dataAddrHigh);
    const uint64_t remoteRaw = GetFull64BitAddr(ubWqe->comm.rmtAddrLow, ubWqe->comm.rmtAddrHigh);
    if (!AnnotateUbTransfer(
            taskMeta, isRead, srcResolution->memoryType, dstResolution->memoryType, isRead ? remoteRaw : localRaw,
            isRead ? localRaw : remoteRaw)) {
        return;
    }

    // case3:UbConnLite::WriteReduce Reduce
    if (ubWqe->comm.udfFlag == 1) {
        taskMeta.taskType = HccLTaskMetaType::REDUCE;
        taskMeta.profInfo = HcclTaskProfInfo(
            ProfTaskParamType::TASK_UB_REDUCE_INLINE, ProfLinkType::LINK_UB, ProfTransportType::TRANSPORT_UB);
        taskMeta.taskData.reduce.reduceOp = ParseUbReduceTypeDavid(ubWqe->comm.inlinedata.udfData.reduceOp);
        taskMeta.taskData.reduce.dataType = ParseUbDataTypeDavid(ubWqe->comm.inlinedata.udfData.reduceType);
        taskMeta.taskData.reduce.srcOffset = srcOffset;
        taskMeta.taskData.reduce.dstOffset = dstOffset;
        taskMeta.taskData.reduce.dstDeviceId = dstDeviceId;
        taskMeta.taskData.reduce.srcDeviceId = srcDeviceId;
        taskMeta.taskData.reduce.dataCount = length;
    }

    PrintTaskMetaData(taskMeta);
    InsertTaskToCollectionDev(&taskMeta);
    constexpr uint64_t NOTIFY_BASE = 0x700000000000ULL;
    constexpr uint64_t NOTIFY_SIZE = 8U;
    // A hardware READ into an allocated Notify MMIO register records the
    // notification only after the preceding copy completes on this stream.
    // ResolveTaskAddress above must have found the Runtime-created backing.
    if (taskMeta.captureLevel == 2U && taskMeta.captureKind == 2U && isRead && localRaw >= NOTIFY_BASE
        && (localRaw - NOTIFY_BASE) % NOTIFY_SIZE == 0U && length == NOTIFY_SIZE) {
        const uint64_t notifyId = (localRaw - NOTIFY_BASE) / NOTIFY_SIZE;
        const uint64_t taskId = HcclSim::MakeNotifyTaskId(identity.deviceId, notifyId);
        if (!HcclSim::IsValidNotifyTaskId(taskId)) {
            HcclSim::g_hcommLevel2Context.failed = true;
            return;
        }
        HcclTaskMetaData record;
        SetTaskIdentity(record, identity);
        record.streamId = streamId;
        record.jettyId = UINT32_MAX;
        record.taskType = HccLTaskMetaType::NOTIFY_RECORD;
        record.taskData.notify.notifyId = taskId;
        SetNotifySourceDevice(record);
        InsertTaskToCollectionDev(&record);
    }
}

// 评估模式: 原始地址 + EID 解析对端(deviceId字段承载rankId), 收集lcEid; 写(MEM_CPY/REDUCE)与notify组合为单任务
void ParseDavidUBWriteWithNotifySqeEstimate(
    uint64_t wqeAddr, uint32_t streamId, uint32_t jettyId, const TaskIdentity& identity, const uint8_t* lcEid)
{
    UdmaSqeWriteWithNotify* ubWqe = reinterpret_cast<UdmaSqeWriteWithNotify*>(wqeAddr);
    HcclTaskMetaData taskMeta;
    SetTaskIdentity(taskMeta, identity);
    taskMeta.streamId = streamId;
    taskMeta.jettyId = jettyId;
    taskMeta.sqeGroupId = g_currSqeGroupId;
    CopyRmtEidFromWqe(taskMeta.rmEid, reinterpret_cast<const uint8_t*>(ubWqe->comm.rmtEid));
    if (lcEid != nullptr) {
        memcpy(taskMeta.lcEid, lcEid, sizeof(taskMeta.lcEid));
    }
    uint32_t rmtDeviceId = 0;
    if (!GetRmtDeviceIdByEid(reinterpret_cast<const uint8_t*>(ubWqe->comm.rmtEid), rmtDeviceId)) {
        HCCL_VM_ERROR(
            "skip UDMA write-with-notify SQE because remote device resolution failed, "
            "streamId={}, jettyId={}",
            streamId, jettyId);
        return;
    }
    // 对端rankId: 解析失败(如非EID模式)不丢任务, 以UINT32_MAX标记
    uint32_t rmtRankId = UINT32_MAX;
    if (!GetRmtRankIdByEid(reinterpret_cast<const uint8_t*>(ubWqe->comm.rmtEid), rmtRankId)) {
        rmtRankId = UINT32_MAX;
    }
    uint64_t dstOffset = GetFull64BitAddr(ubWqe->comm.rmtAddrLow, ubWqe->comm.rmtAddrHigh);
    uint64_t srcOffset = GetFull64BitAddr(ubWqe->localU.sge.dataAddrLow, ubWqe->localU.sge.dataAddrHigh);
    uint64_t length = static_cast<uint64_t>(ubWqe->localU.sge.length);
    uint64_t notifyAddr = GetFull64BitAddr(ubWqe->notify.notifyAddrLow, ubWqe->notify.notifyAddrHigh);
    // 评估模式: deviceId字段承载通信域rankId, write = src 本端/dst 对端;
    // notifyId 沿用原始值, 与评估模式 NOTIFY_RECORD/WAIT 的原始 ID 空间一致(不做 rank 编码)
    taskMeta.taskType = HccLTaskMetaType::WRITE_WITH_NOTIFY;
    taskMeta.profInfo = HcclTaskProfInfo(
        ProfTaskParamType::TASK_WRITE_WITH_NOTIFY, ProfLinkType::LINK_UB,
        ProfTransportType::TRANSPORT_UB); // hcomm UbTransportLite: UB+UB
    WriteWithNotifyTask& wn = taskMeta.taskData.writeWithNotify;
    wn.srcDeviceId = identity.rankId;
    wn.srcOffset = srcOffset;
    wn.dstDeviceId = rmtRankId;
    wn.dstOffset = dstOffset;
    wn.len = length;
    wn.notifyId = notifyAddr;
    if (ubWqe->comm.udfFlag == 1) { // Reduce操作标识
        wn.isReduce = 1;
        taskMeta.profInfo = HcclTaskProfInfo(
            ProfTaskParamType::TASK_WRITE_REDUCE_WITH_NOTIFY, ProfLinkType::LINK_UB, ProfTransportType::TRANSPORT_UB);
        wn.reduceOp = ParseUbReduceTypeDavid(ubWqe->comm.inlinedata.udfData.reduceOp);
        wn.dataType = ParseUbDataTypeDavid(ubWqe->comm.inlinedata.udfData.reduceType);
    }
    PrintTaskMetaData(taskMeta);
    InsertTaskToCollectionDev(&taskMeta);
}

// 非评估模式: 虚拟地址 + 地址反查deviceId, 写与notify组合为单任务
void ParseDavidUBWriteWithNotifySqeWithIdentity(
    uint64_t wqeAddr, uint32_t streamId, uint32_t jettyId, const TaskIdentity& identity, const uint8_t* lcEid)
{
    UdmaSqeWriteWithNotify* ubWqe = reinterpret_cast<UdmaSqeWriteWithNotify*>(wqeAddr);
    HcclTaskMetaData taskMeta;
    SetTaskIdentity(taskMeta, identity);
    taskMeta.streamId = streamId;
    taskMeta.jettyId = jettyId;
    taskMeta.sqeGroupId = g_currSqeGroupId;
    // 主线为原序 memcpy; CI 统一翻转序, 对齐 EndPoint.eid/ranktable.json 字节序
    CopyRmtEidFromWqe(taskMeta.rmEid, reinterpret_cast<const uint8_t*>(ubWqe->comm.rmtEid));
    if (lcEid != nullptr) {
        memcpy(taskMeta.lcEid, lcEid, sizeof(taskMeta.lcEid));
    }
    uint32_t rmtDeviceId = 0;
    if (!GetRmtDeviceIdByEid(reinterpret_cast<const uint8_t*>(ubWqe->comm.rmtEid), rmtDeviceId)) {
        HCCL_VM_ERROR(
            "skip UDMA write-with-notify SQE because remote device resolution failed, "
            "streamId={}, jettyId={}",
            streamId, jettyId);
        return;
    }
    // 写部分: 数据段 src=当前设备映射、dst=远端设备映射，各按 (映射设备, 映射地址) 一次定位
    auto dstResolution
        = ResolveTaskAddress(GetFull64BitAddr(ubWqe->comm.rmtAddrLow, ubWqe->comm.rmtAddrHigh), rmtDeviceId);
    if (!dstResolution.ok()) {
        HCCL_VM_ERROR(
            "skip UDMA write-with-notify SQE because remote address resolution failed, "
            "code={}, diagnostic={}, streamId={}, jettyId={}",
            static_cast<uint32_t>(dstResolution.code), dstResolution.diagnostic, streamId, jettyId);
        return;
    }
    auto srcResolution = ResolveTaskAddress(
        GetFull64BitAddr(ubWqe->localU.sge.dataAddrLow, ubWqe->localU.sge.dataAddrHigh), GetCurDeviceKey());
    if (!srcResolution.ok()) {
        HCCL_VM_ERROR(
            "skip UDMA write-with-notify SQE because local address resolution failed, "
            "code={}, diagnostic={}, streamId={}, jettyId={}",
            static_cast<uint32_t>(srcResolution.code), srcResolution.diagnostic, streamId, jettyId);
        return;
    }
    uint64_t length = static_cast<uint64_t>(ubWqe->localU.sge.length);
    const uint64_t srcOffset = srcResolution->virtualAddress;
    const uint64_t dstOffset = dstResolution->virtualAddress;
    const uint32_t srcDeviceId = srcResolution->physicalDeviceId;
    const uint32_t dstDeviceId = dstResolution->physicalDeviceId;
    if (taskMeta.captureLevel == 2U) {
        // HiXL 采集使用独立的数据搬运与通知任务，普通及评估路径保留主线的组合任务。
        if (ubWqe->comm.udfFlag == 1) {
            HcclSim::g_hcommLevel2Context.failed = true;
            return;
        }
        taskMeta.taskType = HccLTaskMetaType::MEM_CPY;
        auto& transfer = taskMeta.taskData.transMem;
        transfer.srcOffset = srcOffset;
        transfer.dstOffset = dstOffset;
        transfer.dstDeviceId = dstDeviceId;
        transfer.srcDeviceId = srcDeviceId;
        transfer.len = length;
        if (!AnnotateUbTransfer(
                taskMeta, false, srcResolution->memoryType, dstResolution->memoryType,
                GetFull64BitAddr(ubWqe->localU.sge.dataAddrLow, ubWqe->localU.sge.dataAddrHigh),
                GetFull64BitAddr(ubWqe->comm.rmtAddrLow, ubWqe->comm.rmtAddrHigh))) {
            return;
        }
        InsertTaskToCollectionDev(&taskMeta);
        auto notify = taskMeta;
        notify.taskType = HccLTaskMetaType::NOTIFY_RECORD;
        const auto address = GetFull64BitAddr(ubWqe->notify.notifyAddrLow, ubWqe->notify.notifyAddrHigh);
        notify.taskData.notify.notifyId = HcclSim::MakeNotifyTaskId(rmtDeviceId, static_cast<uint32_t>(address));
        SetRemoteNotifyEndpoints(notify, rmtDeviceId);
        InsertTaskToCollectionDev(&notify);
        return;
    }
    const uint64_t notifyAddr = GetFull64BitAddr(ubWqe->notify.notifyAddrLow, ubWqe->notify.notifyAddrHigh);
    taskMeta.taskType = HccLTaskMetaType::WRITE_WITH_NOTIFY;
    taskMeta.profInfo = HcclTaskProfInfo(
        ProfTaskParamType::TASK_WRITE_WITH_NOTIFY, ProfLinkType::LINK_UB,
        ProfTransportType::TRANSPORT_UB); // hcomm UbTransportLite: UB+UB
    WriteWithNotifyTask& wn = taskMeta.taskData.writeWithNotify;
    wn.srcDeviceId = srcDeviceId;
    wn.srcOffset = srcOffset;
    wn.dstDeviceId = dstDeviceId;
    wn.dstOffset = dstOffset;
    wn.len = length;
    wn.notifyId = HcclSim::MakeNotifyTaskId(rmtDeviceId, static_cast<uint32_t>(notifyAddr));
    if (ubWqe->comm.udfFlag == 1) { // Reduce操作标识
        wn.isReduce = 1;
        taskMeta.profInfo = HcclTaskProfInfo(
            ProfTaskParamType::TASK_WRITE_REDUCE_WITH_NOTIFY, ProfLinkType::LINK_UB, ProfTransportType::TRANSPORT_UB);
        wn.reduceOp = ParseUbReduceTypeDavid(ubWqe->comm.inlinedata.udfData.reduceOp);
        wn.dataType = ParseUbDataTypeDavid(ubWqe->comm.inlinedata.udfData.reduceType);
    }
    PrintTaskMetaData(taskMeta);
    InsertTaskToCollectionDev(&taskMeta);
}

void ParseDavidSDMASqe(uint32_t streamId, void* sqeBuf)
{
    TaskIdentity identity{};
    if (!ResolveCurrentTaskIdentity(identity)) {
        return;
    }
    if (sim::IsEstimateMode()) {
        ParseDavidSDMASqeEstimate(streamId, sqeBuf, identity);
        return;
    }
    ParseDavidSDMASqeWithIdentity(streamId, sqeBuf, identity);
}

void ParseDavidNotifySqe(uint32_t streamId, void* sqeBuf, bool isPost)
{
    TaskIdentity identity{};
    if (!ResolveCurrentTaskIdentity(identity)) {
        return;
    }
    if (sim::IsEstimateMode()) {
        ParseDavidNotifySqeEstimate(streamId, sqeBuf, isPost, identity);
        return;
    }
    ParseDavidNotifySqeWithIdentity(streamId, sqeBuf, isPost, identity);
}

uint64_t GetFull64BitAddr(uint32_t lowAddr, uint32_t highAddr)
{
    return (static_cast<uint64_t>(highAddr) << SHIFT_BIT32) | static_cast<uint64_t>(lowAddr);
}

std::map<uint32_t, HcclReduceOp> DavidReduceOpMap
    = {{0x01, HcclReduceOp::HCCL_REDUCE_SUM},
       {0x02, HcclReduceOp::HCCL_REDUCE_MAX},
       {0x03, HcclReduceOp::HCCL_REDUCE_MIN}};

HcclReduceOp ParseReduceTypeDavid(uint8_t result)
{
    uint8_t reduceType = result & 0x0F; // 直接与 0x0F 按位与，保留低 4 位
    if (DavidReduceOpMap.find(static_cast<uint32_t>(reduceType)) != DavidReduceOpMap.end()) {
        return DavidReduceOpMap[reduceType];
    }

    HCCL_VM_ERROR("not support reduceType[{}].", reduceType);
    return HcclReduceOp::HCCL_REDUCE_RESERVED;
}

std::map<uint32_t, HcclDataType> DavidDataTypeMap
    = {{0x00, HcclDataType::HCCL_DATA_TYPE_INT8},   {0x10, HcclDataType::HCCL_DATA_TYPE_INT16},
       {0x20, HcclDataType::HCCL_DATA_TYPE_INT32},  {0x30, HcclDataType::HCCL_DATA_TYPE_UINT8},
       {0x40, HcclDataType::HCCL_DATA_TYPE_UINT16}, {0x50, HcclDataType::HCCL_DATA_TYPE_UINT32},
       {0x60, HcclDataType::HCCL_DATA_TYPE_FP16},   {0x70, HcclDataType::HCCL_DATA_TYPE_FP32},
       {0x80, HcclDataType::HCCL_DATA_TYPE_BFP16}};

HcclDataType ParseDataTypeDavid(uint8_t result)
{
    uint8_t dataType = static_cast<uint32_t>(result) & 0xF0; // 提取高4位
    if (DavidDataTypeMap.find(static_cast<uint32_t>(dataType)) != DavidDataTypeMap.end()) {
        return DavidDataTypeMap[dataType];
    }

    HCCL_VM_ERROR("not support dataType[{}].", dataType);
    return HcclDataType::HCCL_DATA_TYPE_RESERVED;
}

std::map<uint32_t, HcclReduceOp> DavidUbReduceOpMap = {
    {0xA, HcclReduceOp::HCCL_REDUCE_SUM}, {0x8, HcclReduceOp::HCCL_REDUCE_MAX}, {0x9, HcclReduceOp::HCCL_REDUCE_MIN}};

HcclReduceOp ParseUbReduceTypeDavid(uint32_t type)
{
    if (DavidUbReduceOpMap.find(type) != DavidUbReduceOpMap.end()) {
        return DavidUbReduceOpMap[type];
    }

    HCCL_VM_ERROR("not support type[{}].", type);
    return HcclReduceOp::HCCL_REDUCE_RESERVED;
}

std::map<uint32_t, HcclDataType> DavidUbDataTypeMap
    = {{0x0, HcclDataType::HCCL_DATA_TYPE_INT8},   {0x1, HcclDataType::HCCL_DATA_TYPE_INT16},
       {0x2, HcclDataType::HCCL_DATA_TYPE_INT32},  {0x3, HcclDataType::HCCL_DATA_TYPE_UINT8},
       {0x4, HcclDataType::HCCL_DATA_TYPE_UINT16}, {0x5, HcclDataType::HCCL_DATA_TYPE_UINT32},
       {0x6, HcclDataType::HCCL_DATA_TYPE_FP16},   {0x7, HcclDataType::HCCL_DATA_TYPE_FP32},
       {0x8, HcclDataType::HCCL_DATA_TYPE_BFP16}};

HcclDataType ParseUbDataTypeDavid(uint32_t type)
{
    if (DavidUbDataTypeMap.find(type) != DavidUbDataTypeMap.end()) {
        return DavidUbDataTypeMap[type];
    }

    HCCL_VM_ERROR("not support type[{}].", type);
    return HcclDataType::HCCL_DATA_TYPE_RESERVED;
}

void PrintTaskMetaData(const HcclTaskMetaData& taskMeta)
{
    pid_t pid = getpid();
    const auto eidInfo = [&taskMeta]() -> std::string {
        // estimate 保留原有文本组装；正常路径在 INFO 关闭时跳过额外加工。
        if (!sim::IsEstimateMode() && hcclvm::g_logWriter == nullptr && g_logger != nullptr
            && !g_logger->should_log(spdlog::level::info) && !g_logger->should_backtrace()) {
            return {};
        }
        HcclSim::Eid rmEidTmp{};
        HcclSim::Eid lcEidTmp{};
        (void)memcpy(rmEidTmp.raw, taskMeta.rmEid, HcclSim::URMA_EID_LEN);
        (void)memcpy(lcEidTmp.raw, taskMeta.lcEid, HcclSim::URMA_EID_LEN);
        return ", rmEid[" + HcclSim::IpAddress(rmEidTmp).EidToHexString() + "], lcEid["
               + HcclSim::IpAddress(lcEidTmp).EidToHexString() + "]";
    };
    switch (taskMeta.taskType) {
        case HccLTaskMetaType::MEM_CPY:
            HCCL_VM_DEBUG(
                "rankId[{}] streamId[{}] taskType[MEM_CPY], jettyId[{}], srcOffset[{}] dstOffset[{}], len[{}], "
                "srcDeviceId[{}] dstDeviceId[{}]{}",
                taskMeta.rankId, taskMeta.streamId, taskMeta.jettyId, taskMeta.taskData.transMem.srcOffset,
                taskMeta.taskData.transMem.dstOffset, taskMeta.taskData.transMem.len,
                taskMeta.taskData.transMem.srcDeviceId, taskMeta.taskData.transMem.dstDeviceId, eidInfo());
            break;
        case HccLTaskMetaType::REDUCE:
            HCCL_VM_DEBUG(
                "rankId[{}] streamId[{}] taskType[REDUCE], jettyId[{}], srcOffset[{}] dstOffset[{}], len[{}], "
                "srcDeviceId[{}] dstDeviceId[{}], reduceOp[%{}], dataType[%{}]{}",
                taskMeta.rankId, taskMeta.streamId, taskMeta.jettyId, taskMeta.taskData.reduce.srcOffset,
                taskMeta.taskData.reduce.dstOffset, taskMeta.taskData.reduce.dataCount,
                taskMeta.taskData.reduce.srcDeviceId, taskMeta.taskData.reduce.dstDeviceId,
                taskMeta.taskData.reduce.reduceOp, taskMeta.taskData.reduce.dataType, eidInfo());
            break;
        case HccLTaskMetaType::NOTIFY_WAIT:
            HCCL_VM_DEBUG(
                "rankId[{}] streamId[{}] taskType[NOTIFY_WAIT], jettyId[{}], notifyId[{}], recordDeviceId[{}], "
                "waitDeviceId[{}]{}",
                taskMeta.rankId, taskMeta.streamId, taskMeta.jettyId, taskMeta.taskData.notify.notifyId,
                taskMeta.taskData.notify.srcDeviceId, taskMeta.taskData.notify.dstDeviceId, eidInfo());
            break;
        case HccLTaskMetaType::NOTIFY_RECORD:
            HCCL_VM_DEBUG(
                "rankId[{}] streamId[{}] taskType[NOTIFY_RECORD], jettyId[{}], notifyId[{}], recordDeviceId[{}], "
                "waitDeviceId[{}]{}",
                taskMeta.rankId, taskMeta.streamId, taskMeta.jettyId, taskMeta.taskData.notify.notifyId,
                taskMeta.taskData.notify.srcDeviceId, taskMeta.taskData.notify.dstDeviceId, eidInfo());
            break;
        case HccLTaskMetaType::WRITE_WITH_NOTIFY:
            HCCL_VM_DEBUG(
                "pid{}: rankId[{}] streamId[{}] taskType[WRITE_WITH_NOTIFY], jettyId[{}], isReduce[{}], srcOffset[{}] "
                "dstOffset[{}], len[{}], notifyId[{}], srcDeviceId[{}] dstDeviceId[{}]{}",
                pid, taskMeta.rankId, taskMeta.streamId, taskMeta.jettyId, taskMeta.taskData.writeWithNotify.isReduce,
                taskMeta.taskData.writeWithNotify.srcOffset, taskMeta.taskData.writeWithNotify.dstOffset,
                taskMeta.taskData.writeWithNotify.len, taskMeta.taskData.writeWithNotify.notifyId,
                taskMeta.taskData.writeWithNotify.srcDeviceId, taskMeta.taskData.writeWithNotify.dstDeviceId,
                eidInfo());
            break;
        default:
            break;
    }
}

namespace {
// estimate 专用 EID -> {deviceId, rankId} 联合缓存；保留原有解析流程。
struct EidResolution {
    bool hasDevice{false};
    uint32_t deviceId{0};
    bool hasRank{false};
    uint32_t rankId{0};
};

std::mutex g_eidResMapMtx;
std::unordered_map<std::string, EidResolution>
    g_eidResMap; // 逐 EID 缓存(含负缓存): hasDevice/hasRank 皆 false 表示已确认不存在

// 按 EID 索引点查 EndPoint(deviceId) 与 RankEidMap(rankId)。调用方须持有 g_eidResMapMtx。
// 返回 true 表示结果可固化(含负结果); false 表示拓扑未就绪或查询出错, 不固化待重试。
bool ResolveEidByPointQueryLocked(const std::string& eidKey, EidResolution& res)
{
    std::vector<uint8_t> eidBytes(eidKey.begin(), eidKey.end());

    auto epRet = sim::runtime::Db::GetOneByPred<sim::runtime::EndPoint>(
        HcclSim::Storage::Eq(&sim::runtime::EndPoint::eid, eidBytes));
    if (epRet.ok()) {
        res.hasDevice = true;
        res.deviceId = static_cast<uint32_t>((*epRet).device_id);
    } else if (epRet.code == HcclSim::Storage::DbCode::NOT_FOUND) {
        // 表空视为拓扑未就绪(启动竞态), 不固化负结果
        if (sim::runtime::Db::Count<sim::runtime::EndPoint>(HcclSim::Storage::All<sim::runtime::EndPoint>())
                .value_or(0U)
            == 0) {
            return false;
        }
    } else {
        HCCL_VM_ERROR("query EndPoint by eid failed: {}", epRet.diagnostic);
        return false;
    }

    auto mapRet = sim::runtime::Db::GetOneByPred<sim::runtime::RankEidMap>(
        HcclSim::Storage::Eq(&sim::runtime::RankEidMap::eid, eidBytes));
    if (mapRet.ok()) {
        res.hasRank = true;
        res.rankId = static_cast<uint32_t>((*mapRet).rank_id);
    } else if (mapRet.code == HcclSim::Storage::DbCode::NOT_FOUND) {
        if (sim::runtime::Db::Count<sim::runtime::RankEidMap>(HcclSim::Storage::All<sim::runtime::RankEidMap>())
                .value_or(0U)
            == 0) {
            return false;
        }
    } else {
        HCCL_VM_ERROR("query RankEidMap by eid failed: {}", mapRet.diagnostic);
        return false;
    }
    return true;
}

// 把线上字节序的对端 EID 翻转为与 DB 存储一致的字节序。
HcclSim::Eid FlipToDbEid(const uint8_t* eid)
{
    HcclSim::Eid remoteEid{};
    for (uint32_t i = 0; i < sizeof(remoteEid.raw); ++i) {
        remoteEid.raw[i] = eid[sizeof(remoteEid.raw) - i - 1];
    }
    return remoteEid;
}

// 查 EID 解析结果, 未命中缓存时按 EID 索引点查并固化(含负结果)。
// 返回 true 表示结果就绪(命中与否由 found 给出); false 表示拓扑尚未就绪或查询出错。
bool LookupEidResolution(const HcclSim::Eid& remoteEid, EidResolution& out, bool& found)
{
    const std::string eidKey(reinterpret_cast<const char*>(remoteEid.raw), sizeof(remoteEid.raw));
    std::lock_guard<std::mutex> lock(g_eidResMapMtx);
    auto it = g_eidResMap.find(eidKey);
    if (it == g_eidResMap.end()) {
        EidResolution res;
        if (!ResolveEidByPointQueryLocked(eidKey, res)) {
            return false;
        }
        it = g_eidResMap.emplace(eidKey, res).first;
    }
    out = it->second;
    found = out.hasDevice || out.hasRank;
    return true;
}

// estimate：保留原有 EndPoint/RankEidMap 联合缓存解析。
bool GetRmtDeviceIdByEidEstimate(const HcclSim::Eid& remoteEid, uint32_t& deviceId)
{
    const HcclSim::IpAddress address(remoteEid);
    EidResolution res;
    bool found = false;
    if (!LookupEidResolution(remoteEid, res, found) || !found || !res.hasDevice) {
        HCCL_VM_ERROR("failed to resolve remote device by eid={}", address.EidToHexString());
        return false;
    }
    deviceId = res.deviceId;
    return true;
}

// normal/check-only：只查询真实设备身份，不使用估算 rank 映射或缓存。
bool GetRmtDeviceIdByEidNormalAndCheckOnly(const HcclSim::Eid& remoteEid, uint32_t& deviceId)
{
    sim::runtime::EndPoint endpoint{};
    if (sim::runtime::GetEndPointByEid(HcclSim::IpAddress(remoteEid), endpoint) != ACL_SUCCESS) {
        return false;
    }
    deviceId = static_cast<uint32_t>(endpoint.device_id);
    return true;
}
} // namespace

bool GetRmtDeviceIdByEid(const uint8_t* eid, uint32_t& deviceId)
{
    if (eid == nullptr) {
        HCCL_VM_ERROR("remote eid is null");
        return false;
    }
    // 两种模式均保留线上 EID 到数据库 EID 的字节序转换。
    const HcclSim::Eid remoteEid = FlipToDbEid(eid);
    if (sim::IsEstimateMode()) {
        return GetRmtDeviceIdByEidEstimate(remoteEid, deviceId);
    }
    return GetRmtDeviceIdByEidNormalAndCheckOnly(remoteEid, deviceId);
}

// 估算模式专用: 非估算(主线)路径不解析对端 rankId, rank 字段保持 0
bool GetRmtRankIdByEid(const uint8_t* eid, uint32_t& rankId)
{
    if (eid == nullptr) {
        HCCL_VM_ERROR("remote eid is null");
        return false;
    }
    const HcclSim::Eid remoteEid = FlipToDbEid(eid);
    const HcclSim::IpAddress address(remoteEid);
    // RankEidMap.eid 由 ranktable.json 按字节直译入库, 与 EndPoint.eid 同源;
    // estimate 模式 Communicator 表只有本 rank 一行, 对端 rankId 以 RankEidMap 为准。
    EidResolution res;
    bool found = false;
    if (!LookupEidResolution(remoteEid, res, found) || !found || !res.hasRank) {
        HCCL_VM_ERROR("failed to resolve rmtRankId by eid={}", address.EidToHexString());
        return false;
    }
    rankId = res.rankId;
    HCCL_VM_INFO("record rmtRankId[{}] by eid={}", rankId, address.EidToHexString());
    return true;
}
