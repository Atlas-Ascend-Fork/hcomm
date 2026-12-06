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
#include "sal.h"
#include "device_exec_timeout_pub.h"
#include "dfx/device/dfx_res_pub.h"
#include "ub_transport_lite_impl.h"
#include "binary_stream.h"
#include "ub_conn_lite_mgr.h"
#include "dev_ep_mem_table.h"
#include "endpoint_pair/channel/channel_param_pub.h" // LocUbBufLite（表条目类型，已下沉 base_comm）/ UB_UNIQUE_ID_EXT_*
#include "exception_util.h"
#include "internal_exception.h"
#include "dfx/device/dfx_profiling_handler_lite_pub.h"
#include <securec.h>

namespace Hccl {
constexpr u32 UB_WQE_MAX_SIZE = 128; // 针对WriteWithNotify类型WQE，最大是128Byte
constexpr u32 UB_INLINE_WRITE_SIZE = 4;
constexpr u32 UB_RELAX_ORDER = 0X01; // Relax Order表示当前SQE与后续Strong Order SQE有保序要求
constexpr u32 UB_STRONG_ORDER = 0X02; // Strong Order表示当前SQE有保序要求，该SQE不能超越前面的Relax Order SQE
constexpr u32 UB_NO_COMPLETION = 0; // 表示当前报文和前面报文没有completion序要求，报文对应的CQE可以乱序上报
constexpr u32 UB_COMPLETION = 1; // 表示当前报文和前面报文有completion序要求，报文对应的CQE需要保序上报
constexpr u8 UB_FENCE_ENABLED = 1; // fence使能
// V1/V2 共用固定头长度：type/notifyNum/bufferNum/rmtbufferNum/connNum（5×u32）
static constexpr u32 UB_UNIQUE_ID_FIXED_HEADER_BYTES = sizeof(u32) * 5U;
UbTransportLiteImpl::UbTransportLiteImpl(
    std::vector<char>& uniqueId, std::function<void(u32 streamId, u32 taskId, const TaskParam& taskParam)> callback)
{
    callback_ = callback;
    // [header...][notifyUniqueId...][rmtNotifyUniqueId...][rmtBufferUniqueIds...]
    BinaryStream binaryStream(uniqueId);
    u32 theType;
    binaryStream >> theType;
    binaryStream >> notifyNum;
    binaryStream >> bufferNum;
    binaryStream >> rmtbufferNum;
    binaryStream >> connNum;
    // V1 布局岗哨：固定头（5×u32）后若出现 V2 扩展区魔数，说明版本化数据误入 V1 解析路径——
    // 其表指针 8 字节会被当 vector 长度前缀（超大分配/越界读），此处快速失败而非错位解析
    u32 extMagic{0};
    if (uniqueId.size() >= UB_UNIQUE_ID_FIXED_HEADER_BYTES + sizeof(extMagic)) {
        (void)memcpy_s(
            &extMagic, sizeof(extMagic), uniqueId.data() + UB_UNIQUE_ID_FIXED_HEADER_BYTES, sizeof(extMagic));
    }
    if (UNLIKELY(extMagic == UB_UNIQUE_ID_EXT_MAGIC_WORD)) {
        THROW<InternalException>(StringFormat(
            "versioned uniqueId (V2 ext magic[0x%x]) enters V1 parse path, check producer wiring", extMagic));
    }
    linkType_ = (theType == static_cast<u32>(TransportType::UB)) ? DfxLinkType::UB : DfxLinkType::UBoE;

    std::vector<char> notifyUniqueIds;
    binaryStream >> notifyUniqueIds;
    ParseLocNotifyVec(notifyUniqueIds);

    std::vector<char> rmtNotifyUniqueIds;
    binaryStream >> rmtNotifyUniqueIds;
    ParseRmtBufferVec(rmtNotifyUniqueIds, RmaUbBufType::NOTIFY);

    std::vector<char> rmtBufferUniqueIds;
    binaryStream >> rmtBufferUniqueIds;
    ParseRmtBufferVec(rmtBufferUniqueIds, RmaUbBufType::BUFFER);

    std::vector<char> connUniqueIds;
    binaryStream >> connUniqueIds;
    ParseConnVec(connUniqueIds);
}
UbTransportLiteImpl::UbTransportLiteImpl(std::vector<char>& uniqueId) { Init(uniqueId); }

void UbTransportLiteImpl::Init(std::vector<char>& uniqueId)
{
    BinaryStream binaryStream(uniqueId);
    u32 theType;
    binaryStream >> theType;
    binaryStream >> notifyNum;
    binaryStream >> bufferNum;
    binaryStream >> rmtbufferNum;
    binaryStream >> connNum;
    // 扩展区头校验（契约见 channel_param_pub.h UB_UNIQUE_ID_EXT_*）：魔数/版本不符（V1 旧格式、
    // 异构数据、未知新版本）快速失败，防止位置错位把后续 vector 长度前缀当表指针、向野地址写表
    u32 extMagic{0};
    u32 extVersion{0};
    binaryStream >> extMagic;
    binaryStream >> extVersion;
    if (UNLIKELY(extMagic != UB_UNIQUE_ID_EXT_MAGIC_WORD || extVersion != UB_UNIQUE_ID_EXT_VERSION)) {
        THROW<InternalException>(StringFormat(
            "uniqueId ext header mismatch, magic[0x%x] version[%u], expect magic[0x%x] version[%u], "
            "check producer/consumer format coherence",
            extMagic, extVersion, UB_UNIQUE_ID_EXT_MAGIC_WORD, UB_UNIQUE_ID_EXT_VERSION));
    }
    binaryStream >> devEpMemTablePtr_;
    linkType_ = (theType == static_cast<u32>(TransportType::UB)) ? DfxLinkType::UB : DfxLinkType::UBoE;

    std::vector<char> notifyUniqueIds;
    binaryStream >> notifyUniqueIds;
    ParseLocNotifyVec(notifyUniqueIds);

    std::vector<char> rmtNotifyUniqueIds;
    binaryStream >> rmtNotifyUniqueIds;
    ParseRmtBufferVec(rmtNotifyUniqueIds, RmaUbBufType::NOTIFY);

    // locBuffer 段保留：Urma 家族 host 实体预解析（AicpuChannelEntityResources::Build）装配槽位仍消费；
    // device 侧仅推进流位置、不再补表——表唯一写入器 = Reg/Unreg。显式句柄跨 endpoint 场景经产品确认
    // 不存在（依赖调用方契约，无代码防护），段内内存 Reg 时已入表，补表动作全冗余。
    // 注意：读取不可删（BinaryStream 无跳过接口，位置式布局三方镜像），防误删致后续段错位
    std::vector<char> locBufferUniqueIds;
    binaryStream >> locBufferUniqueIds;
    (void)locBufferUniqueIds;

    std::vector<char> rmtBufferUniqueIds;
    binaryStream >> rmtBufferUniqueIds;
    ParseRmtBufferVec(rmtBufferUniqueIds, RmaUbBufType::BUFFER);

    // 解析drain相关的资源信息
    std::vector<char> drainBufferUniqueIds;
    binaryStream >> drainBufferUniqueIds;
    ParseDrainResource(drainBufferUniqueIds);

    std::vector<char> connUniqueIds;
    binaryStream >> connUniqueIds;
    ParseConnVec(connUniqueIds);
}

UbTransportLiteImpl::~UbTransportLiteImpl()
{
    UbConnLiteMgr::GetInstance().UnRegisterCiTracker(this);
    cachedConn_ = nullptr;
    for (auto& it : connUniqueIdVec) {
        DECTOR_TRY_CATCH("UbTransportLiteImpl", UbConnLiteMgr::GetInstance().Clear(it));
    }
}

std::string UbTransportLiteImpl::Describe() const
{
    std::string desc = "UbTransportLiteImpl[";

    u32 idx = 0;
    desc += "locNotifyVec=[";
    for (auto& it : locNotifyVec) {
        desc += StringFormat("idx=%u, %s;", idx, it->Describe().c_str());
        idx++;
    }

    idx = 0;
    desc += "], rmtNotifyVec=[";
    for (auto& it : rmtNotifyVec) {
        desc += StringFormat("idx=%u, %s;", idx, it.Describe().c_str());
        idx++;
    }

    idx = 0;
    desc += "], rmtBufferVec=[";
    for (auto& it : rmtBufferVec) {
        desc += StringFormat("idx=%u, %s;", idx, it.Describe().c_str());
        idx++;
    }

    idx = 0;
    desc += "], connVec=[";
    for (auto& it : connVec) {
        desc += StringFormat("idx=%u, %s;", idx, it->Describe().c_str());
        idx++;
    }

    desc += "]]";
    return desc;
}

void UbTransportLiteImpl::ParseLocNotifyVec(std::vector<char>& data)
{
    if (notifyNum == 0) {
        HCCL_WARNING("UbTransportLiteImpl::ParseLocNotifyVec num is 0");
        return;
    }
    u32 notifySizePerDto = data.size() / notifyNum;

    for (u32 idx = 0; idx < notifyNum; idx++) {
        auto start = data.begin() + idx * notifySizePerDto;
        auto end = start + notifySizePerDto;
        std::vector<char> dto(start, end);
        locNotifyVec.push_back(std::make_unique<NotifyLite>(dto));
        HCCL_INFO("locNotify idx=%u, %s", idx, locNotifyVec.back()->Describe().c_str());
    }
}

void UbTransportLiteImpl::ParseRmtBufferVec(std::vector<char>& data, RmaUbBufType rmtType)
{
    u32 num = 0;
    if (rmtType == RmaUbBufType::NOTIFY) {
        num = notifyNum;
    } else {
        num = rmtbufferNum;
    }

    if (num == 0) {
        HCCL_WARNING("UbTransportLiteImpl::ParseRmtBufferVec %s num is 0", rmtType.Describe().c_str());
        return;
    }

    u32 rmtBufferSizePerDto = data.size() / num;
    HCCL_INFO("Parse %s num=%u, sizePerDto=%u", rmtType.Describe().c_str(), num, rmtBufferSizePerDto);
    BinaryStream binaryStream(data);

    for (u32 idx = 0; idx < num; idx++) {
        RmtUbBufLite ubBufLite;
        binaryStream >> ubBufLite.addr;
        binaryStream >> ubBufLite.size;
        binaryStream >> ubBufLite.tokenId;
        binaryStream >> ubBufLite.tokenValue;
        binaryStream >> ubBufLite.notifyId;
        HCCL_INFO("idx=%u, %s %s", idx, rmtType.Describe().c_str(), ubBufLite.Describe().c_str());
        if (rmtType == RmaUbBufType::NOTIFY) {
            rmtNotifyVec.push_back(ubBufLite);
        } else {
            rmtBufferMap[static_cast<uintptr_t>(ubBufLite.addr)] = ubBufLite;
            rmtBufferVec.push_back(ubBufLite);
        }
    }
}

void UbTransportLiteImpl::ParseDrainResource(std::vector<char>& data)
{
    if (data.size() == 0) {
        HCCL_WARNING("UbTransportLiteImpl::ParseDrainResource is null");
        return;
    }

    BinaryStream binaryStream(data);
    binaryStream >> drainNotify_.addr;
    binaryStream >> drainNotify_.size;
    binaryStream >> drainNotify_.tokenId;
    binaryStream >> drainNotify_.tokenValue;
    binaryStream >> drainNotify_.notifyId;
    HCCL_INFO("drain notify %s", drainNotify_.Describe().c_str());

    binaryStream >> rmtDrainBuffer_.addr;
    binaryStream >> rmtDrainBuffer_.size;
    binaryStream >> rmtDrainBuffer_.tokenId;
    binaryStream >> rmtDrainBuffer_.tokenValue;
    binaryStream >> rmtDrainBuffer_.notifyId;
    HCCL_INFO("drain remote buffer %s", rmtDrainBuffer_.Describe().c_str());
}

void UbTransportLiteImpl::ParseConnVec(std::vector<char>& data)
{
    if (connNum == 0) {
        HCCL_WARNING("UbTransportLiteImpl::ParseConnVec num is 0");
        return;
    }
    u32 connSizePerDto = data.size() / connNum;
    HCCL_INFO("Parse ConnVec num=%u, connSizePerDto=%u", connNum, connSizePerDto);
    for (u32 idx = 0; idx < connNum; idx++) {
        auto start = data.begin() + idx * connSizePerDto;
        auto end = start + connSizePerDto;
        std::vector<char> connUniqueId(start, end);
        connUniqueIdVec.push_back(connUniqueId);
        // connLite的复用由 ubConnLiteMgr管理
        auto lite = UbConnLiteMgr::GetInstance().Get(connUniqueId);
        connVec.push_back(lite);
        HCCL_INFO("[%s]idx=%u, %s", __func__, idx, lite->Describe().c_str());
    }
    cachedConn_ = connVec[0];
    UbConnLiteMgr::GetInstance().RegisterCiTracker(this, cachedConn_);

    CheckConnVec("after ParseConnVec");
}

HcclResult UbTransportLiteImpl::BuildUbDbSendTask(const StreamLite& stream, RmaConnLite* conn, u16 pi)
{
    u16 seq;
    UbJettyLiteId jettyLiteId = conn->GetUbJettyLiteIdAndSeq(seq);
    TRY_CATCH_RETURN(stream.GetRtsq()->UbDbSend(jettyLiteId, pi, seq, this););
    return HCCL_SUCCESS;
}

void UbTransportLiteImpl::BuildNotifyWaitTask(const StreamLite& stream, u32 notifyId)
{
    stream.GetRtsq()->SetCurrentTransportContext(ReinterpretAs<u64>(this), GetUbLinkTypeVal(), GetUbTransportTypeVal());
    stream.GetRtsq()->NotifyWait(notifyId);
}

Buffer UbTransportLiteImpl::GetRmtBuffer(u32 index)
{
    if (UNLIKELY(index >= rmtBufferVec.size())) {
        THROW<InternalException>(StringFormat(
            "UbTransportLiteImpl::GetRmtBuffer out-of-bounds. index=%u, size=%zu", index, rmtBufferVec.size()));
    }
    return Buffer(rmtBufferVec[index].addr, rmtBufferVec[index].size);
}

HcclResult UbTransportLiteImpl::GetRmtNotifySliceLite(u32 index, RmtRmaBufSliceLite& rmtSlice)
{
    // notifyIdx 由数据面调用方传入，越界时返回错误码替代越界读导致的核心转储
    if (UNLIKELY(index >= rmtNotifyVec.size())) {
        HCCL_ERROR("[%s] out-of-bounds. index=%u, size=%zu", __func__, index, rmtNotifyVec.size());
        return HCCL_E_PARA;
    }
    RmtUbBufLite& lite = rmtNotifyVec[index];
    // ub conn lite 不关心rkey , rkey 设定为0
    rmtSlice = RmtRmaBufSliceLite(lite.addr, lite.size, 0, lite.tokenId, lite.tokenValue, lite.notifyId);
    return HCCL_SUCCESS;
}

HcclResult UbTransportLiteImpl::GetRmtRmaBufSliceLite(const Buffer& rmtBuf, RmtRmaBufSliceLite& rmtSlice) const
{
    auto it = rmtBufferMap.upper_bound(rmtBuf.GetAddr());

    while (it != rmtBufferMap.begin()) {
        --it;
        Buffer iterBuf(it->second.addr, it->second.size);
        if (iterBuf.Contains(rmtBuf.GetAddr(), rmtBuf.GetSize())) {
            rmtSlice = RmtRmaBufSliceLite(
                rmtBuf.GetAddr(), rmtBuf.GetSize(), 0, it->second.tokenId, it->second.tokenValue, UINT32_MAX);
            return HCCL_SUCCESS;
        }
    }
    HCCL_ERROR("[%s] %s is not in current transport", __func__, rmtBuf.Describe().c_str());
    return HCCL_E_INTERNAL;
}

RmtRmaBufSliceLite UbTransportLiteImpl::GetRmtRmaBufSliceLite(const RmaBufferLite& lite) const
{
    return RmtRmaBufSliceLite(lite.GetAddr(), lite.GetSize(), 0, lite.GetTokenId(), lite.GetTokenValue(), UINT32_MAX);
}

// 收发按址查表的唯一入口；调用方（primitives / ExecuteBatchTransfer / task cache）经同一虚函数，零改动。
// 表（DevEpMemTable）为唯一数据来源：本函数仅做适配（判空 + 哨兵 + Find/FindFirst），
// 算法与数据均在 device 侧表内；旧 channel 私有 locBufferMap 副本已删除。
HcclResult
UbTransportLiteImpl::BuildLocRmaBufferLite(const uintptr_t addr, const size_t size, RmaBufferLite& rmaBufferLite)
{
    if (UNLIKELY(devEpMemTablePtr_ == 0)) {
        // 版本化生产端声明的"无表"（host 无表路径）或异常缺表：按址查表为唯一数据来源，快速失败
        HCCL_ERROR("[UbTransportLiteImpl::%s] ep mem table not inited, tablePtr is null", __func__);
        return HCCL_E_INTERNAL;
    }
    auto* table = ReinterpretAs<DevEpMemTable*>(devEpMemTablePtr_);
    // 哨兵校验：表已销毁（endpoint 先于 channel 销毁的异常顺序）时快速失败，而非查野指针
    if (!table->CheckAbi()) {
        HCCL_ERROR("[UbTransportLiteImpl::%s] ep mem table bad abi, tablePtr[0x%llx]", __func__, devEpMemTablePtr_);
        return HCCL_E_INTERNAL;
    }
    LocUbBufLite hit{};
    if (table->Find(addr, size, hit)) {
        rmaBufferLite = RmaBufferLite(addr, size, hit.tokenId, hit.tokenValue);
        return HCCL_SUCCESS;
    }
    // 未命中：保留既有回退语义（WARNING + 借用首条），行为与改造前一致
    HCCL_WARNING(
        "[UbTransportLiteImpl::%s] addr[0x%llx], size[0x%llx] not in any range of ep mem table, use the first",
        __func__, static_cast<u64>(addr), static_cast<u64>(size));
    if (!table->FindFirst(hit)) {
        HCCL_ERROR("[UbTransportLiteImpl::%s] ep mem table is empty.", __func__);
        return HCCL_E_INTERNAL;
    }
    rmaBufferLite = RmaBufferLite(addr, size, hit.tokenId, hit.tokenValue);
    return HCCL_SUCCESS;
}

void UbTransportLiteImpl::ClearConnOut()
{
    wqeData.clear();
    wqeData.resize(UB_WQE_MAX_SIZE);
    connOut.data = (u8*)wqeData.data();
    connOut.dataSize = sizeof(wqeData);
}

// 检查connection不能为空
void UbTransportLiteImpl::CheckConnVec(const std::string& desc)
{
    if (UNLIKELY(connVec.size() == 0)) {
        THROW<InternalException>(StringFormat("connVec size is 0 %s", desc.c_str()));
    }

    u32 idx = 0;
    for (auto& it : connVec) {
        if (UNLIKELY(it == nullptr)) {
            THROW<InternalException>(StringFormat("connVec[%u] is null %s", idx, desc.c_str()));
        }
        idx++;
    }
}

RmaBufSliceLite UbTransportLiteImpl::GetRmaBufSlicelite(const RmaBufferLite& lite) const
{
    // ub conn lite 不关心rkey , rkey 设定为0
    return RmaBufSliceLite(lite.GetAddr(), lite.GetSize(), 0, lite.GetTokenId());
}

HcclResult UbTransportLiteImpl::Post(u32 index, const StreamLite& stream)
{
    SqeConfigLite cfg;
    if (index == 1) { // PostFin场景
        cfg.cqeEn = true;
        cfg.placeOdr = UB_STRONG_ORDER;
        cfg.compOrder = UB_COMPLETION;
        cfg.userConfig = true;
    }
    u32 inlineData = 1;

    auto taskId = stream.GetRtsq()->GetTaskId();

    // 当前使用1个connection，下标为0 构建sqe
    RmaConnLite* conn = connVec[0];

    // 展开下发WQE前, 按需设置cache context
    UbConnLite* ubConnLitePtr = nullptr;
    bool needCacheTask = false;
    CHK_RET(PreLaunchWqe(ubConnLitePtr, needCacheTask, conn));
    // 展开下发WQE
    RmtRmaBufSliceLite rmtBuffSliceLite;
    CHK_RET(GetRmtNotifySliceLite(index, rmtBuffSliceLite));
    CHK_RET(conn->InlineWrite(
        ReinterpretAs<u8*>(&inlineData), UB_INLINE_WRITE_SIZE, rmtBuffSliceLite, cfg, stream, connOut));

    // 展开下发WQE后, 展开下发DbSqe前, 按需缓存wqe及DbSqeIdx
    // 注意: pendingSqeCnt由PostLaunchWqe在展开后、下发DbSqe前读取
    // 注意: 一定要在展开下发DbSqe前调用PostLaunchWqe, 否则如果下发DbSqe触发LaunchTask,
    // 而尚未调用PostLaunchWqe插入当前WQE数组，
    //     会导致AicpuTaskCache找不到当前WQE数组, 无法正确更新对应的DbSqeLocation
    const bool isReportTask = IsReportTask();
    DbSqeProfInfo dbSqeProfInfo;
    if (needCacheTask && isReportTask) { // 构造DbSqeProfInfo
        dbSqeProfInfo.isValid = true;
        dbSqeProfInfo.taskParamType = TaskParamType::TASK_UB_INLINE_WRITE;
        FillDbSqeProfInfoDmaPub(
            ReinterpretAs<void*>(rmtBuffSliceLite.GetAddr()), rmtBuffSliceLite.GetSize(), DmaOp::HCCL_DMA_WRITE,
            dbSqeProfInfo);
        dbSqeProfInfo.notifyId = rmtBuffSliceLite.GetNotifyId();
    }
    CHK_RET(PostLaunchWqe(stream, ubConnLitePtr, needCacheTask, isReportTask, dbSqeProfInfo));

    // 构建rts 的 sqe
    CHK_RET(BuildUbDbSendTask(stream, conn, connOut.pi));

    HCCL_INFO(
        "UbTransportLiteImpl::Post notifyId[%u], pi=[%u], locEid[%s], rmtEid[%s]", rmtBuffSliceLite.GetNotifyId(),
        connOut.pi, GetLocEid().Describe().c_str(), GetRmtEid().Describe().c_str());

    NotifyRecordProfilingProcess(
        ReinterpretAs<void*>(rmtBuffSliceLite.GetAddr()), rmtBuffSliceLite.GetSize(), stream, taskId,
        rmtBuffSliceLite.GetNotifyId());

    return HCCL_SUCCESS;
}

void UbTransportLiteImpl::Wait(u32 index, const StreamLite& stream)
{
    WaitWithTimeout(index, stream, Hccl::GetDeviceExecTimeout());
}

void UbTransportLiteImpl::WaitWithTimeout(u32 index, const StreamLite& stream, u32 timeout)
{
    auto taskId = stream.GetRtsq()->GetTaskId();
    auto notifyId = locNotifyVec[index]->GetId();
    stream.GetRtsq()->SetCurrentTransportContext(ReinterpretAs<u64>(this), GetUbLinkTypeVal(), GetUbTransportTypeVal());
    stream.GetRtsq()->NotifyWait(notifyId, timeout);

    if (!IsReportTask()) {
        return;
    }

    if (callback_) {
        TaskParam taskParam{};
        taskParam.taskType = TaskParamType::TASK_NOTIFY_WAIT;
        taskParam.beginTime = ProfGetCurCpuTimestamp();
        taskParam.taskPara.Notify.notifyID = notifyId;
        taskParam.taskPara.Notify.value = 1;
        AddTaskCallback(stream, taskId, taskParam);
    }
    FillSlotWaitInfo(stream, taskId, notifyId);
}

void UbTransportLiteImpl::ProfilingProcess(
    void* src, void* dst, u64 size, const StreamLite& stream, DmaOp dmaOp, u32 taskId)
{
    if (!IsReportTask()) {
        return;
    }

    if (callback_) {
        TaskParam taskParam{};
        taskParam.taskType = TaskParamType::TASK_UB;
        taskParam.beginTime = ProfGetCurCpuTimestamp();
        FillTaskParamDmaPub(taskParam, dst, size, dmaOp);
        taskParam.taskPara.DMA.src = src;
        AddTaskCallback(stream, taskId, taskParam);
    }
    FillSlotUbDmaInfo(
        stream, taskId, TaskParamTypeVal::TASK_UB, ReinterpretAs<u64>(src), ReinterpretAs<u64>(dst), size, INVALID_U32);
}

void UbTransportLiteImpl::ReduceProfilingProcess(
    void* src, void* dst, u64 size, const ReduceIn& reduceIn, const StreamLite& stream, u32 taskId)

{
    if (!IsReportTask()) {
        return;
    }

    if (callback_) {
        TaskParam taskParam{};
        taskParam.taskType = TaskParamType::TASK_UB_REDUCE_INLINE;
        taskParam.beginTime = ProfGetCurCpuTimestamp();
        FillTaskParamReducePub(taskParam, src, dst, size, reduceIn);
        taskParam.taskPara.Reduce.notifyID = INVALID_VALUE_NOTIFYID;
        AddTaskCallback(stream, taskId, taskParam);
    }
    FillSlotReduceInfo(
        stream, taskId, TaskParamTypeVal::TASK_UB_REDUCE_INLINE, ReinterpretAs<u64>(src), ReinterpretAs<u64>(dst), size,
        INVALID_U32, static_cast<u8>(ConvertReduceOpToHcclReduceOp(reduceIn.reduceOp)));
}

void UbTransportLiteImpl::WriteWithNotifyProfilingProcess(
    void* src, void* dst, u64 size, const StreamLite& stream, u32 taskId, u64 notifyId)
{
    if (!IsReportTask()) {
        return;
    }

    if (callback_) {
        TaskParam taskParam{};
        taskParam.taskType = TaskParamType::TASK_WRITE_WITH_NOTIFY;
        taskParam.beginTime = ProfGetCurCpuTimestamp();
        FillTaskParamDmaPub(taskParam, dst, size, DmaOp::HCCL_DMA_WRITE);
        taskParam.taskPara.DMA.src = src;
        taskParam.taskPara.DMA.notifyID = notifyId;
        taskParam.taskPara.DMA.notifyValue = 1;
        AddTaskCallback(stream, taskId, taskParam);
    }
    FillSlotUbDmaInfo(
        stream, taskId, TaskParamTypeVal::TASK_WRITE_WITH_NOTIFY, ReinterpretAs<u64>(src), ReinterpretAs<u64>(dst),
        size, static_cast<u32>(notifyId));
}

void UbTransportLiteImpl::WriteReduceWithNotifyProfilingProcess(
    void* src, void* dst, u64 size, const ReduceIn& reduceIn, const StreamLite& stream, u32 taskId, u64 notifyId)
{
    if (!IsReportTask()) {
        return;
    }

    if (callback_) {
        TaskParam taskParam{};
        taskParam.taskType = TaskParamType::TASK_WRITE_REDUCE_WITH_NOTIFY;
        taskParam.beginTime = ProfGetCurCpuTimestamp();
        FillTaskParamReducePub(taskParam, src, dst, size, reduceIn);
        taskParam.taskPara.Reduce.notifyID = notifyId;
        AddTaskCallback(stream, taskId, taskParam);
    }
    FillSlotReduceInfo(
        stream, taskId, TaskParamTypeVal::TASK_WRITE_REDUCE_WITH_NOTIFY, ReinterpretAs<u64>(src),
        ReinterpretAs<u64>(dst), size, static_cast<u32>(notifyId),
        static_cast<u8>(ConvertReduceOpToHcclReduceOp(reduceIn.reduceOp)));
}

void UbTransportLiteImpl::NotifyRecordProfilingProcess(
    void* dst, u64 size, const StreamLite& stream, u32 taskId, u64 notifyId)
{
    if (!IsReportTask()) {
        return;
    }

    if (callback_) {
        TaskParam taskParam{};
        taskParam.taskType = TaskParamType::TASK_UB_INLINE_WRITE;
        taskParam.beginTime = ProfGetCurCpuTimestamp();
        FillTaskParamDmaPub(taskParam, dst, size, DmaOp::HCCL_DMA_WRITE);
        taskParam.taskPara.DMA.notifyID = notifyId;
        taskParam.taskPara.DMA.notifyValue = 1;
        AddTaskCallback(stream, taskId, taskParam);
    }
    FillSlotUbDmaInfo(
        stream, taskId, TaskParamTypeVal::TASK_UB_INLINE_WRITE, 0, ReinterpretAs<u64>(dst), size,
        static_cast<u32>(notifyId));
}

void UbTransportLiteImpl::FillSlotUbDmaInfo(
    const StreamLite& stream, u32 taskId, TaskParamTypeVal taskType, u64 srcAddr, u64 dstAddr, u64 size,
    u32 notifyId) const
{
    DfxTaskInfo* slot = stream.NextTaskSlot();
    slot->taskType = static_cast<u8>(taskType);
    slot->sqId = stream.GetSqId();
    slot->taskId = taskId;
    const void* opInfo = stream.GetLatestDfxOpInfo();
    slot->dfxOpInfo = (opInfo != nullptr) ? ReinterpretAs<u64>(opInfo) : INVALID_U64;
    slot->linkType = (linkType_ == DfxLinkType::UB) ? DfxLinkTypeVal::LINK_UB : DfxLinkTypeVal::LINK_UBoE;
    slot->transportType = static_cast<u8>(DfxTransportType::DFX_TRANSPORT_TYPE_UB);
    slot->channelHandle = ReinterpretAs<u64>(this);
    slot->taskPara.ubDma.srcAddr = srcAddr;
    slot->taskPara.ubDma.dstAddr = dstAddr;
    slot->taskPara.ubDma.size = size;
    slot->taskPara.ubDma.notifyId = notifyId;
    slot->taskPara.ubDma.jettyHandle = GetJettyHandle();
    slot->taskPara.ubDma.jettyId = GetJettyId();
    slot->taskPara.ubDma.tpn = GetTpn();
    PLF_CONFIG_INFO(Hccl::PLF_TASK, "[%s] %s", __func__, slot->Describe().c_str());
}

void UbTransportLiteImpl::FillSlotReduceInfo(
    const StreamLite& stream, u32 taskId, TaskParamTypeVal taskType, u64 srcAddr, u64 dstAddr, u64 size, u32 notifyId,
    u8 reduceOp) const
{
    DfxTaskInfo* slot = stream.NextTaskSlot();
    slot->taskType = static_cast<u8>(taskType);
    slot->sqId = stream.GetSqId();
    slot->taskId = taskId;
    const void* opInfo = stream.GetLatestDfxOpInfo();
    slot->dfxOpInfo = (opInfo != nullptr) ? ReinterpretAs<u64>(opInfo) : INVALID_U64;
    slot->linkType = (linkType_ == DfxLinkType::UB) ? DfxLinkTypeVal::LINK_UB : DfxLinkTypeVal::LINK_UBoE;
    slot->transportType = static_cast<u8>(DfxTransportType::DFX_TRANSPORT_TYPE_UB);
    slot->channelHandle = ReinterpretAs<u64>(this);
    slot->taskPara.Reduce.srcAddr = srcAddr;
    slot->taskPara.Reduce.dstAddr = dstAddr;
    slot->taskPara.Reduce.size = size;
    slot->taskPara.Reduce.notifyId = notifyId;
    slot->taskPara.Reduce.reduceOp = reduceOp;
    slot->taskPara.Reduce.jettyHandle = GetJettyHandle();
    slot->taskPara.Reduce.jettyId = GetJettyId();
    slot->taskPara.Reduce.tpn = GetTpn();
    PLF_CONFIG_INFO(Hccl::PLF_TASK, "[%s] %s", __func__, slot->Describe().c_str());
}

void UbTransportLiteImpl::FillSlotWaitInfo(const StreamLite& stream, u32 taskId, u32 notifyId) const
{
    DfxTaskInfo* slot = stream.NextTaskSlot();
    slot->taskType = static_cast<u8>(TaskParamTypeVal::TASK_NOTIFY_WAIT);
    slot->sqId = stream.GetSqId();
    slot->taskId = taskId;
    const void* opInfo = stream.GetLatestDfxOpInfo();
    slot->dfxOpInfo = (opInfo != nullptr) ? ReinterpretAs<u64>(opInfo) : INVALID_U64;
    slot->linkType = (linkType_ == DfxLinkType::UB) ? DfxLinkTypeVal::LINK_UB : DfxLinkTypeVal::LINK_UBoE;
    slot->transportType = static_cast<u8>(DfxTransportType::DFX_TRANSPORT_TYPE_UB);
    slot->channelHandle = ReinterpretAs<u64>(this);
    slot->taskPara.Notify.notifyId = notifyId;
    PLF_CONFIG_INFO(Hccl::PLF_TASK, "[%s] %s", __func__, slot->Describe().c_str());
}

HcclResult UbTransportLiteImpl::Read(const RmaBufferLite& loc, const Buffer& rmt, const StreamLite& stream)
{
    SqeConfigLite cfg;
    SetFenceConfig(cfg);

    auto taskId = stream.GetRtsq()->GetTaskId();

    // 当前使用1个connection,下标为0
    RmaConnLite* conn = connVec[0];

    // 展开下发WQE前, 按需设置cache context
    UbConnLite* ubConnLitePtr = nullptr;
    bool needCacheTask = false;
    CHK_RET(PreLaunchWqe(ubConnLitePtr, needCacheTask, conn));
    // 展开下发WQE
    auto locRmaBufSlicelite = GetRmaBufSlicelite(loc);
    RmtRmaBufSliceLite rmtRmaBufSlicelite;
    CHK_RET(GetRmtRmaBufSliceLite(rmt, rmtRmaBufSlicelite));
    CHK_RET(conn->Read(locRmaBufSlicelite, rmtRmaBufSlicelite, cfg, stream, connOut));

    // 展开下发WQE后, 展开下发DbSqe前, 按需缓存wqe及DbSqeIdx
    // 注意: pendingSqeCnt由PostLaunchWqe在展开后、下发DbSqe前读取
    // 注意: 一定要在展开下发DbSqe前调用PostLaunchWqe, 否则如果下发DbSqe触发LaunchTask,
    // 而尚未调用PostLaunchWqe插入当前WQE数组，
    //     会导致AicpuTaskCache找不到当前WQE数组, 无法正确更新对应的DbSqeLocation
    const bool isReportTask = IsReportTask();
    DbSqeProfInfo dbSqeProfInfo;
    if (needCacheTask && isReportTask) {
        BuildDbSqeProfInfoForProfilingProcess(
            ReinterpretAs<void*>(locRmaBufSlicelite.GetAddr()), ReinterpretAs<void*>(rmtRmaBufSlicelite.GetAddr()),
            locRmaBufSlicelite.GetSize(), DmaOp::HCCL_DMA_READ, dbSqeProfInfo);
    }
    CHK_RET(PostLaunchWqe(stream, ubConnLitePtr, needCacheTask, isReportTask, dbSqeProfInfo));

    CHK_RET(BuildUbDbSendTask(stream, conn, connOut.pi));

    ProfilingProcess(
        ReinterpretAs<void*>(locRmaBufSlicelite.GetAddr()), ReinterpretAs<void*>(rmtRmaBufSlicelite.GetAddr()),
        locRmaBufSlicelite.GetSize(), stream, DmaOp::HCCL_DMA_READ, taskId);

    return HCCL_SUCCESS;
}

HcclResult UbTransportLiteImpl::Write(const RmaBufferLite& loc, const Buffer& rmt, const StreamLite& stream)
{
    SqeConfigLite cfg;
    SetFenceConfig(cfg);

    auto taskId = stream.GetRtsq()->GetTaskId();

    // 当前使用1个connection，下标为0
    RmaConnLite* conn = connVec[0];

    // 展开下发WQE前, 按需设置cache context
    UbConnLite* ubConnLitePtr = nullptr;
    bool needCacheTask = false;
    CHK_RET(PreLaunchWqe(ubConnLitePtr, needCacheTask, conn));
    // 展开下发WQE
    auto locRmaBufSlicelite = GetRmaBufSlicelite(loc);
    RmtRmaBufSliceLite rmtRmaBufSlicelite;
    CHK_RET(GetRmtRmaBufSliceLite(rmt, rmtRmaBufSlicelite));
    CHK_RET(conn->Write(locRmaBufSlicelite, rmtRmaBufSlicelite, cfg, stream, connOut));

    // 展开下发WQE后, 展开下发DbSqe前, 按需缓存wqe及DbSqeIdx
    // 注意: pendingSqeCnt由PostLaunchWqe在展开后、下发DbSqe前读取
    // 注意: 一定要在展开下发DbSqe前调用PostLaunchWqe, 否则如果下发DbSqe触发LaunchTask,
    // 而尚未调用PostLaunchWqe插入当前WQE数组，
    //     会导致AicpuTaskCache找不到当前WQE数组, 无法正确更新对应的DbSqeLocation
    const bool isReportTask = IsReportTask();
    DbSqeProfInfo dbSqeProfInfo;
    if (needCacheTask && isReportTask) {
        BuildDbSqeProfInfoForProfilingProcess(
            ReinterpretAs<void*>(locRmaBufSlicelite.GetAddr()), ReinterpretAs<void*>(rmtRmaBufSlicelite.GetAddr()),
            locRmaBufSlicelite.GetSize(), DmaOp::HCCL_DMA_WRITE, dbSqeProfInfo);
    }
    CHK_RET(PostLaunchWqe(stream, ubConnLitePtr, needCacheTask, isReportTask, dbSqeProfInfo));

    CHK_RET(BuildUbDbSendTask(stream, conn, connOut.pi));

    ProfilingProcess(
        ReinterpretAs<void*>(locRmaBufSlicelite.GetAddr()), ReinterpretAs<void*>(rmtRmaBufSlicelite.GetAddr()),
        locRmaBufSlicelite.GetSize(), stream, DmaOp::HCCL_DMA_WRITE, taskId);

    return HCCL_SUCCESS;
}

void UbTransportLiteImpl::ReadReduce(
    const RmaBufferLite& loc, const Buffer& rmt, const ReduceIn& reduceIn, const StreamLite& stream)
{
    SqeConfigLite cfg;
    SetFenceConfig(cfg);

    auto taskId = stream.GetRtsq()->GetTaskId();

    // 当前使用1个connection，下标为0
    RmaConnLite* conn = connVec[0];

    // 展开下发WQE前, 按需设置cache context
    UbConnLite* ubConnLitePtr = nullptr;
    bool needCacheTask = false;
    CHK_RET_THROW(
        InternalException, "[UbTransportLiteImpl]PreLaunchWqe failed",
        PreLaunchWqe(ubConnLitePtr, needCacheTask, conn));
    // 展开下发WQE
    auto locRmaBufSlicelite = GetRmaBufSlicelite(loc);
    RmtRmaBufSliceLite rmtRmaBufSlicelite;
    CHK_RET_THROW(
        InternalException, "[UbTransportLiteImpl]ReadReduce GetRmtRmaBufSliceLite failed",
        GetRmtRmaBufSliceLite(rmt, rmtRmaBufSlicelite));
    CHK_RET_THROW(
        InternalException, "[UbTransportLiteImpl]ReadReduce conn->ReadReduce failed",
        conn->ReadReduce(reduceIn, locRmaBufSlicelite, rmtRmaBufSlicelite, stream, cfg, connOut));

    // 展开下发WQE后, 展开下发DbSqe前, 按需缓存wqe及DbSqeIdx
    // 注意: pendingSqeCnt由PostLaunchWqe在展开后、下发DbSqe前读取
    // 注意: 一定要在展开下发DbSqe前调用PostLaunchWqe, 否则如果下发DbSqe触发LaunchTask,
    // 而尚未调用PostLaunchWqe插入当前WQE数组，
    //     会导致AicpuTaskCache找不到当前WQE数组, 无法正确更新对应的DbSqeLocation
    const bool isReportTask = IsReportTask();
    DbSqeProfInfo dbSqeProfInfo;
    if (needCacheTask && isReportTask) {
        BuildDbSqeProfInfoForReduceProfilingProcess(
            ReinterpretAs<void*>(locRmaBufSlicelite.GetAddr()), ReinterpretAs<void*>(rmtRmaBufSlicelite.GetAddr()),
            locRmaBufSlicelite.GetSize(), reduceIn, dbSqeProfInfo);
    }
    CHK_RET_THROW(
        InternalException, "[UbTransportLiteImpl]PostLaunchWqe failed",
        PostLaunchWqe(stream, ubConnLitePtr, needCacheTask, isReportTask, dbSqeProfInfo));

    CHK_RET_THROW(
        InternalException, "[UbTransportLiteImpl]BuildUbDbSendTask failed",
        BuildUbDbSendTask(stream, conn, connOut.pi));

    ReduceProfilingProcess(
        ReinterpretAs<void*>(locRmaBufSlicelite.GetAddr()), ReinterpretAs<void*>(rmtRmaBufSlicelite.GetAddr()),
        locRmaBufSlicelite.GetSize(), reduceIn, stream, taskId);
}

HcclResult UbTransportLiteImpl::WriteReduce(
    const RmaBufferLite& loc, const Buffer& rmt, const ReduceIn& reduceIn, const StreamLite& stream)
{
    SqeConfigLite cfg;
    SetFenceConfig(cfg);

    auto taskId = stream.GetRtsq()->GetTaskId();

    // 当前使用1个connection，下标为0
    RmaConnLite* conn = connVec[0];

    // 展开下发WQE前, 按需设置cache context
    UbConnLite* ubConnLitePtr = nullptr;
    bool needCacheTask = false;
    CHK_RET(PreLaunchWqe(ubConnLitePtr, needCacheTask, conn));
    // 展开下发WQE
    auto locRmaBufSlicelite = GetRmaBufSlicelite(loc);
    RmtRmaBufSliceLite rmtRmaBufSlicelite;
    CHK_RET(GetRmtRmaBufSliceLite(rmt, rmtRmaBufSlicelite));
    CHK_RET(conn->WriteReduce(
        reduceIn.dataType, reduceIn.reduceOp, locRmaBufSlicelite, stream, rmtRmaBufSlicelite, cfg, connOut));

    // 展开下发WQE后, 展开下发DbSqe前, 按需缓存wqe及DbSqeIdx
    // 注意: pendingSqeCnt由PostLaunchWqe在展开后、下发DbSqe前读取
    // 注意: 一定要在展开下发DbSqe前调用PostLaunchWqe, 否则如果下发DbSqe触发LaunchTask,
    // 而尚未调用PostLaunchWqe插入当前WQE数组，
    //     会导致AicpuTaskCache找不到当前WQE数组, 无法正确更新对应的DbSqeLocation
    const bool isReportTask = IsReportTask();
    DbSqeProfInfo dbSqeProfInfo;
    if (needCacheTask && isReportTask) {
        BuildDbSqeProfInfoForReduceProfilingProcess(
            ReinterpretAs<void*>(locRmaBufSlicelite.GetAddr()), ReinterpretAs<void*>(rmtRmaBufSlicelite.GetAddr()),
            locRmaBufSlicelite.GetSize(), reduceIn, dbSqeProfInfo);
    }
    CHK_RET(PostLaunchWqe(stream, ubConnLitePtr, needCacheTask, isReportTask, dbSqeProfInfo));

    CHK_RET(BuildUbDbSendTask(stream, conn, connOut.pi));

    ReduceProfilingProcess(
        ReinterpretAs<void*>(locRmaBufSlicelite.GetAddr()), ReinterpretAs<void*>(rmtRmaBufSlicelite.GetAddr()),
        locRmaBufSlicelite.GetSize(), reduceIn, stream, taskId);

    return HCCL_SUCCESS;
}

HcclResult UbTransportLiteImpl::ExecProfiling(
    const RmaBufferLite& loc, const Buffer& rmt, const u64 totalSize,
    const BaseTransportLiteImpl::TransferOp& transferOp, const StreamLite& stream, u32 taskId)
{
    if (transferOp.transType == TransferType::NOTIFY_RECORD) {
        return HCCL_SUCCESS;
    }
    RmtRmaBufSliceLite rmtSlice;
    CHK_RET(GetRmtRmaBufSliceLite(rmt, rmtSlice));
    if (transferOp.reduceIn.reduceOp == ReduceOp::INVALID) {
        DmaOp dmaOp = DmaOp::HCCL_DMA_WRITE;
        if (transferOp.transType == TransferType::READ) {
            dmaOp = DmaOp::HCCL_DMA_READ;
        }
        ProfilingProcess(
            ReinterpretAs<void*>(GetRmaBufSlicelite(loc).GetAddr()), ReinterpretAs<void*>(rmtSlice.GetAddr()),
            totalSize, stream, dmaOp, taskId);
    } else {
        ReduceProfilingProcess(
            ReinterpretAs<void*>(GetRmaBufSlicelite(loc).GetAddr()), ReinterpretAs<void*>(rmtSlice.GetAddr()),
            totalSize, transferOp.reduceIn, stream, taskId);
    }
    return HCCL_SUCCESS;
}

HcclResult UbTransportLiteImpl::ExecProfilingAll(
    const RmaBufferLite& loc, const Buffer& rmt, const u64 totalSize,
    const BaseTransportLiteImpl::TransferOp& transferOp, const StreamLite& stream, u32 taskId, const uint32_t notifyIdx)
{
    if (transferOp.transType == TransferType::NOTIFY_RECORD) {
        RmtRmaBufSliceLite notifySlice;
        CHK_RET(GetRmtNotifySliceLite(notifyIdx, notifySlice));
        NotifyRecordProfilingProcess(
            ReinterpretAs<void*>(notifySlice.GetAddr()), notifySlice.GetSize(), stream, taskId,
            notifySlice.GetNotifyId());
        return HCCL_SUCCESS;
    }
    RmtRmaBufSliceLite rmtSlice;
    CHK_RET(GetRmtRmaBufSliceLite(rmt, rmtSlice));
    if (transferOp.transType == TransferType::READ) {
        ProfilingProcess(
            ReinterpretAs<void*>(GetRmaBufSlicelite(loc).GetAddr()), ReinterpretAs<void*>(rmtSlice.GetAddr()),
            totalSize, stream, DmaOp::HCCL_DMA_READ, taskId);
    } else if (transferOp.transType == TransferType::WRITE) {
        ProfilingProcess(
            ReinterpretAs<void*>(GetRmaBufSlicelite(loc).GetAddr()), ReinterpretAs<void*>(rmtSlice.GetAddr()),
            totalSize, stream, DmaOp::HCCL_DMA_WRITE, taskId);
    } else if (transferOp.transType == TransferType::READ_REDUCE) {
        ReduceProfilingProcess(
            ReinterpretAs<void*>(GetRmaBufSlicelite(loc).GetAddr()), ReinterpretAs<void*>(rmtSlice.GetAddr()),
            totalSize, transferOp.reduceIn, stream, taskId);
    } else if (transferOp.transType == TransferType::WRITE_REDUCE) {
        ReduceProfilingProcess(
            ReinterpretAs<void*>(GetRmaBufSlicelite(loc).GetAddr()), ReinterpretAs<void*>(rmtSlice.GetAddr()),
            totalSize, transferOp.reduceIn, stream, taskId);
    } else if (transferOp.transType == TransferType::WRITE_WITH_NOTIFY) {
        RmtRmaBufSliceLite notifySlice;
        CHK_RET(GetRmtNotifySliceLite(notifyIdx, notifySlice));
        WriteWithNotifyProfilingProcess(
            ReinterpretAs<void*>(GetRmaBufSlicelite(loc).GetAddr()), ReinterpretAs<void*>(rmtSlice.GetAddr()),
            totalSize, stream, taskId, notifySlice.GetNotifyId());
    } else if (transferOp.transType == TransferType::WRITE_REDUCE_WITH_NOTIFY) {
        RmtRmaBufSliceLite notifySlice;
        CHK_RET(GetRmtNotifySliceLite(notifyIdx, notifySlice));
        WriteReduceWithNotifyProfilingProcess(
            ReinterpretAs<void*>(GetRmaBufSlicelite(loc).GetAddr()), ReinterpretAs<void*>(rmtSlice.GetAddr()),
            totalSize, transferOp.reduceIn, stream, taskId, notifySlice.GetNotifyId());
    }
    return HCCL_SUCCESS;
}

void UbTransportLiteImpl::BatchTransfer(
    const std::vector<RmaBufferLite>& loc, const std::vector<Buffer>& rmt,
    const std::vector<BaseTransportLiteImpl::TransferOp>& transferOp, const StreamLite& stream)
{
    if (UNLIKELY(loc.empty())) {
        return;
    }
    SqeConfigLite cfg;
    SetFenceConfig(cfg);

    auto taskId = stream.GetRtsq()->GetTaskId();

    // 当前使用1个connection，下标为0 (当前只有一个connection，对应一个jetty)
    RmaConnLite* conn = connVec[0];

    u32 insNum = loc.size();

    // 展开下发WQE前, 按需设置cache context
    UbConnLite* ubConnLitePtr = nullptr;
    bool needCacheTask = false;
    CHK_RET_THROW(
        InternalException, "[UbTransportLiteImpl]PreLaunchWqe failed",
        PreLaunchWqe(ubConnLitePtr, needCacheTask, conn));
    for (u32 i = 0; i < insNum; i++) {
        cfg.cqeEn = (i == insNum - 1) ? true : false; // 返回最后一个sqe的cqe
        cfg.placeOdr = UB_RELAX_ORDER;
        cfg.compOrder = UB_NO_COMPLETION;
        cfg.userConfig = true;

        auto localBuffer = GetRmaBufSlicelite(loc[i]);
        RmtRmaBufSliceLite remoteBuffer;
        CHK_RET_THROW(
            InternalException, "[UbTransportLiteImpl]GetRmtRmaBufSliceLite failed",
            GetRmtRmaBufSliceLite(rmt[i], remoteBuffer));
        if (transferOp[i].transType == TransferType::WRITE) {
            CHK_RET_THROW(
                InternalException, "[UbTransportLiteImpl]BatchTransfer conn->Write failed",
                conn->Write(localBuffer, remoteBuffer, cfg, stream, connOut)); // 当前只有一个connection，对应一个jetty
        } else if (transferOp[i].transType == TransferType::WRITE_REDUCE) { // write reduce
            CHK_RET_THROW(
                InternalException, "[UbTransportLiteImpl]BatchTransfer conn->WriteReduce failed",
                conn->WriteReduce(
                    transferOp[i].reduceIn.dataType, transferOp[i].reduceIn.reduceOp, localBuffer, stream, remoteBuffer,
                    cfg, connOut));
        } else if (transferOp[i].transType == TransferType::READ) {
            CHK_RET_THROW(
                InternalException, "[UbTransportLiteImpl]BatchTransfer conn->Read failed",
                conn->Read(localBuffer, remoteBuffer, cfg, stream, connOut)); // 当前只有一个connection，对应一个jetty
        } else if (transferOp[i].transType == TransferType::READ_REDUCE) { // read reduce
            CHK_RET_THROW(
                InternalException, "[UbTransportLiteImpl]BatchTransfer conn->ReadReduce failed",
                conn->ReadReduce(transferOp[i].reduceIn, localBuffer, remoteBuffer, stream, cfg, connOut));
        }
    }

    // 按需计算totalSize
    const bool isReportTask = IsReportTask();
    u64 totalSize = 0;
    if (isReportTask) {
        for (u32 i = 0; i < insNum; i++) {
            totalSize += GetRmaBufSlicelite(loc[i]).GetSize();
        }
    }

    // 展开下发WQE后, 展开下发DbSqe前, 按需缓存wqe及DbSqeIdx
    // 注意: pendingSqeCnt由PostLaunchWqe在展开后、下发DbSqe前读取
    // 注意: 一定要在展开下发DbSqe前调用PostLaunchWqe, 否则如果下发DbSqe触发LaunchTask,
    // 而尚未调用PostLaunchWqe插入当前WQE数组，
    //     会导致AicpuTaskCache找不到当前WQE数组, 无法正确更新对应的DbSqeLocation
    DbSqeProfInfo dbSqeProfInfo;
    if (needCacheTask && isReportTask) {
        CHK_RET_THROW(
            InternalException, "[UbTransportLiteImpl]BuildDbSqeProfInfoForExecProfiling failed",
            BuildDbSqeProfInfoForExecProfiling(
                loc[insNum - 1], rmt[insNum - 1], totalSize, transferOp[insNum - 1], dbSqeProfInfo));
    }
    CHK_RET_THROW(
        InternalException, "[UbTransportLiteImpl]PostLaunchWqe failed",
        PostLaunchWqe(stream, ubConnLitePtr, needCacheTask, isReportTask, dbSqeProfInfo));

    CHK_RET_THROW(
        InternalException, "[UbTransportLiteImpl]BuildUbDbSendTask failed",
        BuildUbDbSendTask(stream, conn, connOut.pi));

    CHK_RET_THROW(
        InternalException, "[UbTransportLiteImpl]ExecProfiling failed",
        ExecProfiling(loc[insNum - 1], rmt[insNum - 1], totalSize, transferOp[insNum - 1], stream, taskId));
}

// Convert hccl::HcommDataType => Hccl::DataType, hccl::HcommReduceOp => Hccl::ReduceOp
static const std::unordered_map<HcommReduceOp, Hccl::ReduceOp> mapHcommReduceOpA5
    = {{HcommReduceOp::HCOMM_REDUCE_SUM, Hccl::ReduceOp::SUM},
       {HcommReduceOp::HCOMM_REDUCE_PROD, Hccl::ReduceOp::PROD},
       {HcommReduceOp::HCOMM_REDUCE_MAX, Hccl::ReduceOp::MAX},
       {HcommReduceOp::HCOMM_REDUCE_MIN, Hccl::ReduceOp::MIN},
       {HcommReduceOp::HCOMM_REDUCE_RESERVED, Hccl::ReduceOp::INVALID}};

static const std::unordered_map<HcommDataType, Hccl::DataType> mapHcommDataTypeA5 = {
#ifndef OPEN_BUILD_PROJECT
    {HcommDataType::HCOMM_DATA_TYPE_HIF8, Hccl::DataType::HIF8},
    {HcommDataType::HCOMM_DATA_TYPE_FP8E4M3, Hccl::DataType::FP8E4M3},
    {HcommDataType::HCOMM_DATA_TYPE_FP8E5M2, Hccl::DataType::FP8E5M2},
    {HcommDataType::HCOMM_DATA_TYPE_FP8E8M0, Hccl::DataType::FP8E8M0},
#endif
    {HcommDataType::HCOMM_DATA_TYPE_INT8, Hccl::DataType::INT8},
    {HcommDataType::HCOMM_DATA_TYPE_INT16, Hccl::DataType::INT16},
    {HcommDataType::HCOMM_DATA_TYPE_INT32, Hccl::DataType::INT32},
    {HcommDataType::HCOMM_DATA_TYPE_INT64, Hccl::DataType::INT64},
    {HcommDataType::HCOMM_DATA_TYPE_INT128, Hccl::DataType::INT128},
    {HcommDataType::HCOMM_DATA_TYPE_UINT8, Hccl::DataType::UINT8},
    {HcommDataType::HCOMM_DATA_TYPE_UINT16, Hccl::DataType::UINT16},
    {HcommDataType::HCOMM_DATA_TYPE_UINT32, Hccl::DataType::UINT32},
    {HcommDataType::HCOMM_DATA_TYPE_UINT64, Hccl::DataType::UINT64},
    {HcommDataType::HCOMM_DATA_TYPE_FP16, Hccl::DataType::FP16},
    {HcommDataType::HCOMM_DATA_TYPE_FP32, Hccl::DataType::FP32},
    {HcommDataType::HCOMM_DATA_TYPE_FP64, Hccl::DataType::FP64},
    {HcommDataType::HCOMM_DATA_TYPE_BFP16, Hccl::DataType::BFP16},
    {HcommDataType::HCOMM_DATA_TYPE_RESERVED, Hccl::DataType::INVALID}};

static HcclResult CheckReduceHcommDataTypeAndHcommReduceOp(HcommDataType dataType, HcommReduceOp reduceOp)
{
    auto dataTypeIt = mapHcommDataTypeA5.find(dataType); // reduce类型，dataType不能是RESERVED
    if (dataTypeIt == mapHcommDataTypeA5.end() || dataTypeIt->first == HcommDataType::HCOMM_DATA_TYPE_RESERVED) {
        HCCL_ERROR("[%s] type[%u] is not supported.", __func__, dataType);
        return HCCL_E_PARA;
    }

    auto reduceOpIt = mapHcommReduceOpA5.find(reduceOp); // reduce类型，reduceOp不能是RESERVED
    if (reduceOpIt == mapHcommReduceOpA5.end() || reduceOpIt->first == HcommReduceOp::HCOMM_REDUCE_RESERVED) {
        HCCL_ERROR("[%s] op[%u] is not supported.", __func__, reduceOp);
        return HCCL_E_PARA;
    }

    return HCCL_SUCCESS;
}

constexpr u32 SIZE_TABLE[HCCL_DATA_TYPE_RESERVED]
    = {sizeof(s8),
       sizeof(s16),
       sizeof(s32),
       2,
       sizeof(float),
       sizeof(s64),
       sizeof(u64),
       sizeof(u8),
       sizeof(u16),
       sizeof(u32),
       8,
       2,
       16,
       2,
       1,
       1,
       1,
       1};

static HcclResult ParasReduceData(
    const HcommBatchTransferDesc& transferDesc, uint64_t& len, HcommDataType& dataType, HcommReduceOp& reduceOp)
{
    len = transferDesc.transferInfo.reduce.count;
    dataType = transferDesc.transferInfo.reduce.dataType;
    reduceOp = transferDesc.transferInfo.reduce.reduceOp;
    auto ret = CheckReduceHcommDataTypeAndHcommReduceOp(dataType, reduceOp);
    CHK_PRT_RET(
        ret != HCCL_SUCCESS,
        HCCL_ERROR("FAIL at CheckReduceHcommDataTypeAndHcommReduceOp dataType[%d], reduceOp[%d].", dataType, reduceOp),
        ret);
    return HCCL_SUCCESS;
}

static HcclResult ParseData(
    const HcommBatchTransferDesc& transferDesc, void*& rmt, void*& loc, uint64_t& len, Hccl::TransferType& tfType,
    HcommDataType& dataType, HcommReduceOp& reduceOp, uint32_t& notifyIdx)
{
    if (transferDesc.transType == HCOMM_TRANSFER_TYPE_WRITE) {
        rmt = transferDesc.transferInfo.write.dst; // write操作，dst是远端地址
        loc = transferDesc.transferInfo.write.src; // src是本端地址
        len = transferDesc.transferInfo.write.len;
        tfType = Hccl::TransferType::WRITE;
    } else if (transferDesc.transType == HCOMM_TRANSFER_TYPE_READ) {
        rmt = transferDesc.transferInfo.read.src; // read操作，src是远端地址
        loc = transferDesc.transferInfo.read.dst; // dst是本端地址
        len = transferDesc.transferInfo.read.len;
        tfType = Hccl::TransferType::READ;
    } else if (transferDesc.transType == HCOMM_TRANSFER_TYPE_WRITE_REDUCE) {
        rmt = transferDesc.transferInfo.reduce.dst;
        loc = transferDesc.transferInfo.reduce.src;
        tfType = Hccl::TransferType::WRITE_REDUCE;
        CHK_RET(ParasReduceData(transferDesc, len, dataType, reduceOp));
    } else if (transferDesc.transType == HCOMM_TRANSFER_TYPE_READ_REDUCE) {
        rmt = transferDesc.transferInfo.reduce.src;
        loc = transferDesc.transferInfo.reduce.dst;
        tfType = Hccl::TransferType::READ_REDUCE;
        CHK_RET(ParasReduceData(transferDesc, len, dataType, reduceOp));
    } else if (transferDesc.transType == HCOMM_TRANSFER_TYPE_WRITE_WITH_NOTIFY) {
        rmt = transferDesc.transferInfo.writeWithNotify.dst; // write操作，dst是远端地址
        loc = transferDesc.transferInfo.writeWithNotify.src; // src是本端地址
        len = transferDesc.transferInfo.writeWithNotify.len;
        notifyIdx = transferDesc.transferInfo.writeWithNotify.notifyIdx;
        tfType = Hccl::TransferType::WRITE_WITH_NOTIFY;
    } else if (transferDesc.transType == HCOMM_TRANSFER_TYPE_WRITE_REDUCE_WITH_NOTIFY) {
        rmt = transferDesc.transferInfo.writeReduceWithNotify.dst;
        loc = transferDesc.transferInfo.writeReduceWithNotify.src;
        len = transferDesc.transferInfo.writeReduceWithNotify.count;
        dataType = transferDesc.transferInfo.writeReduceWithNotify.dataType;
        reduceOp = transferDesc.transferInfo.writeReduceWithNotify.reduceOp;
        notifyIdx = transferDesc.transferInfo.writeReduceWithNotify.notifyIdx;
        tfType = Hccl::TransferType::WRITE_REDUCE_WITH_NOTIFY;
        CHK_RET(CheckReduceHcommDataTypeAndHcommReduceOp(dataType, reduceOp));
    } else if (transferDesc.transType == HCOMM_TRANSFER_TYPE_NOTIFY_RECORD) {
        notifyIdx = transferDesc.transferInfo.notifyRecord.notifyIdx;
        tfType = Hccl::TransferType::NOTIFY_RECORD;
    } else {
        HCCL_ERROR("[%s] unsupported transType[%d]", __func__, transferDesc.transType);
        return HCCL_E_NOT_SUPPORT;
    }
    if (reduceOp != HcommReduceOp::HCOMM_REDUCE_RESERVED) { // 对于规约类型, size = count * sizeof(datatype)
        len = len * SIZE_TABLE[dataType];
    }
    return HCCL_SUCCESS;
}
constexpr uint32_t NOTIFYIDX_INVALID_VALUE = 0xFFFFFFFF; // NOTIFY idex非法值

HcclResult UbTransportLiteImpl::ExecuteBatchTransfer(
    StreamLite* streamLitePtr, const HcommBatchTransferDesc* transferDescs, uint32_t transferDescNum)
{
    if (transferDescNum == 0) {
        return HCCL_SUCCESS;
    }
    // 预计算每个 desc 展开的 WQEBB 数：依赖 ParseData 解析出的 len（reduce 需乘 dataTypeSize），故在此单独解析。
    // 此处只保留轻量参数校验（transType 无效 / dst、src 为空 / notifyIdx INVALID），地址查表
    // (BuildLocRmaBufferLite、GetRmtRmaBufSliceLite)与 notifyIdx 越界等重活均留待下发阶段
    // ExecuteBatchTransferRange 处理，避免在此重复查表拖慢数据面。
    UbConnLite* ubConn = nullptr;
    if (!connVec.empty()) {
        ubConn = dynamic_cast<UbConnLite*>(connVec[0]);
    }
    std::vector<uint32_t> wqeCounts;
    wqeCounts.reserve(transferDescNum);
    for (uint32_t i = 0; i < transferDescNum; i++) {
        void* rmt = nullptr;
        void* loc = nullptr;
        uint64_t len = 0;
        Hccl::TransferType tfType;
        HcommDataType dataType{HcommDataType::HCOMM_DATA_TYPE_RESERVED};
        HcommReduceOp reduceOp{HcommReduceOp::HCOMM_REDUCE_RESERVED};
        uint32_t notifyIdx = NOTIFYIDX_INVALID_VALUE;
        CHK_RET(ParseData(transferDescs[i], rmt, loc, len, tfType, dataType, reduceOp, notifyIdx));
        if (tfType != Hccl::TransferType::NOTIFY_RECORD) {
            CHK_PTR_NULL(rmt);
            CHK_PTR_NULL(loc);
        }
        if (tfType == Hccl::TransferType::NOTIFY_RECORD || tfType == Hccl::TransferType::WRITE_WITH_NOTIFY
            || tfType == Hccl::TransferType::WRITE_REDUCE_WITH_NOTIFY) {
            CHK_PRT_RET(
                notifyIdx == NOTIFYIDX_INVALID_VALUE,
                HCCL_ERROR(
                    "[%s] FAIL at ParseData for index %u. tfType[%u], notifyIdx[%u].", __func__, i, tfType, notifyIdx),
                HCCL_E_PARA);
        }
        // 单次传输拆 slice 上限取连接协商值：READ 类用 maxReadSize，WRITE 类用 maxWriteSize；
        // conn 无效时传 0，GetDescWqeCount 内回退默认 256MiB 保守预算
        uint64_t maxSliceSize = 0;
        if (ubConn != nullptr) {
            maxSliceSize = (tfType == Hccl::TransferType::READ || tfType == Hccl::TransferType::READ_REDUCE) ?
                               ubConn->GetMaxReadSize() :
                               ubConn->GetMaxWriteSize();
        }
        // reduce 类需按数据元素大小对齐切片上限，与 UbConnLite 的切片规则保持一致；
        // SIZE_TABLE 只允许用合法 reduce 数据类型下标，非 reduce 类型传 0 不参与对齐
        const uint32_t dataTypeSize = (reduceOp != HcommReduceOp::HCOMM_REDUCE_RESERVED) ? SIZE_TABLE[dataType] : 0;
        // 把每个desc的 WQE cnt算出来，方便下面直接切段
        wqeCounts.push_back(GetDescWqeCount(tfType, len, maxSliceSize, dataTypeSize));
    }

    // 每段 WQEBB 预算 = 1/4 Jetty SQ 深度（至少 1）：批量展开越界时按 desc 实际 WQEBB 分段下发，避免单批撑爆 SQ。
    // connVec 为空（transport 未正确初始化，如空 uniqueId 构造）时无 SQ 深度可取，越界访问会崩溃；此处取 0，
    // 后续按最小预算(segBudget=1)切段后走 ExecuteBatchTransferRange，与改造前(无预算切段)的失败/收尾路径保持一致
    const uint32_t sqDepth = connVec.empty() ? 0 : connVec[0]->GetSqDepth();
    const uint32_t segBudget = (sqDepth >= 4) ? (sqDepth / 4) : 1;

    // 按 WQEBB 预算切段：只有一段(整批未超预算)时循环只走一次，多段时按 [begin, end) 分段多次下发
    const std::vector<std::pair<uint32_t, uint32_t>> segments = SplitDescSegments(wqeCounts, segBudget);
    for (const auto& seg : segments) {
        CHK_RET(ExecuteBatchTransferRange(streamLitePtr, transferDescs + seg.first, seg.second - seg.first));
    }
    return HCCL_SUCCESS;
}

HcclResult UbTransportLiteImpl::ExecuteBatchTransferRange(
    StreamLite* streamLitePtr, const HcommBatchTransferDesc* transferDescs, uint32_t transferDescNum)
{
    std::vector<Hccl::RmaBufferLite> locSlices;
    std::vector<Hccl::Buffer> rmtSlices;
    std::vector<Hccl::BaseTransportLiteImpl::TransferOp> transferOps;
    std::vector<uint32_t> notifyIdxs;

    locSlices.reserve(transferDescNum);
    rmtSlices.reserve(transferDescNum);
    transferOps.reserve(transferDescNum);
    notifyIdxs.reserve(transferDescNum);

    for (uint32_t i = 0; i < transferDescNum; i++) {
        Hccl::RmaBufferLite locRmaBuf;
        void* rmt = nullptr;
        void* loc = nullptr;
        uint64_t len = 0;
        Hccl::TransferType tfType;
        HcommDataType dataType{HcommDataType::HCOMM_DATA_TYPE_RESERVED};
        HcommReduceOp reduceOp{HcommReduceOp::HCOMM_REDUCE_RESERVED};
        uint32_t notifyIdx = NOTIFYIDX_INVALID_VALUE;
        CHK_RET(ParseData(transferDescs[i], rmt, loc, len, tfType, dataType, reduceOp, notifyIdx));
        if (tfType != Hccl::TransferType::NOTIFY_RECORD) { // NOTIFY_RECORD时没有地址字段
            CHK_PTR_NULL(rmt);
            CHK_PTR_NULL(loc);
            HcclResult ret = BuildLocRmaBufferLite(ReinterpretAs<uintptr_t>(loc), len, locRmaBuf);
            CHK_PRT_RET(
                ret != HCCL_SUCCESS,
                HCCL_ERROR(
                    "[%s] FAIL at BuildLocRmaBufferLite for index %u. rmt[%p], loc[%p], len[0x%llx], tfType[%u], "
                    "dataType[%d], reduceOp[%d].",
                    __func__, i, rmt, loc, len, tfType, dataType, reduceOp),
                ret);
        }
        if (tfType == Hccl::TransferType::NOTIFY_RECORD || tfType == Hccl::TransferType::WRITE_WITH_NOTIFY
            || tfType == Hccl::TransferType::WRITE_REDUCE_WITH_NOTIFY) {
            CHK_PRT_RET(
                notifyIdx == NOTIFYIDX_INVALID_VALUE,
                HCCL_ERROR(
                    "[%s] FAIL at ParseData for index %u. tfType[%u], notifyIdx[%u].", __func__, i, tfType, notifyIdx),
                HCCL_E_PARA);
        }
        notifyIdxs.push_back(notifyIdx);
        locSlices.push_back(locRmaBuf);

        const Hccl::Buffer rmtBuf{ReinterpretAs<uintptr_t>(rmt), len};
        rmtSlices.push_back(rmtBuf);

        Hccl::ReduceIn reduceIn{mapHcommDataTypeA5.at(dataType), mapHcommReduceOpA5.at(reduceOp)};

        transferOps.push_back(Hccl::BaseTransportLiteImpl::TransferOp{tfType, reduceIn});

        HCCL_DEBUG(
            "[%s] Prepared transfer op for index %u. rmt[%p], loc[%p], len[0x%llx], tfType[%u], dataType[%d], "
            "reduceOp[%d].",
            __func__, i, rmt, loc, len, tfType, dataType, reduceOp);
    }
    EXCEPTION_CATCH(
        BatchTransferAll(locSlices, rmtSlices, transferOps, notifyIdxs, *streamLitePtr), return HCCL_E_INTERNAL);
    return HCCL_SUCCESS;
}

void UbTransportLiteImpl::BatchTransferAll(
    const std::vector<RmaBufferLite>& loc, const std::vector<Buffer>& rmt,
    const std::vector<BaseTransportLiteImpl::TransferOp>& transferOp, const std::vector<uint32_t>& notifyIdxs,
    const StreamLite& stream)
{
    if (UNLIKELY(loc.empty())) {
        return;
    }

    auto taskId = stream.GetRtsq()->GetTaskId();

    // 当前使用1个connection，下标为0 (当前只有一个connection，对应一个jetty)
    RmaConnLite* conn = connVec[0];

    // 展开下发WQE前, 按需设置cache context
    UbConnLite* ubConnLitePtr = nullptr;
    bool needCacheTask = false;
    CHK_RET_THROW(
        InternalException, "[UbTransportLiteImpl]PreLaunchWqe failed",
        PreLaunchWqe(ubConnLitePtr, needCacheTask, conn));
    // 批量展开下发WQE
    u32 insNum = loc.size();
    u64 totalSize = 0;
    BatchTransferAllWqe_(loc, rmt, transferOp, notifyIdxs, stream, conn, totalSize);

    const bool isReportTask = IsReportTask();
    // 展开下发WQE后, 展开下发DbSqe前, 按需缓存wqe及DbSqeIdx
    // 注意: pendingSqeCnt由PostLaunchWqe在展开后、下发DbSqe前读取
    // 注意: 一定要在展开下发DbSqe前调用PostLaunchWqe, 否则如果下发DbSqe触发LaunchTask,
    // 而尚未调用PostLaunchWqe插入当前WQE数组，
    //     会导致AicpuTaskCache找不到当前WQE数组, 无法正确更新对应的DbSqeLocation
    DbSqeProfInfo dbSqeProfInfo;
    if (needCacheTask && isReportTask) {
        CHK_RET_THROW(
            InternalException, "[UbTransportLiteImpl]BuildDbSqeProfInfoForExecProfilingAll failed",
            BuildDbSqeProfInfoForExecProfilingAll(
                loc[insNum - 1], rmt[insNum - 1], totalSize, transferOp[insNum - 1], notifyIdxs[insNum - 1],
                dbSqeProfInfo));
    }
    CHK_RET_THROW(
        InternalException, "[UbTransportLiteImpl]PostLaunchWqe failed",
        PostLaunchWqe(stream, ubConnLitePtr, needCacheTask, isReportTask, dbSqeProfInfo));

    CHK_RET_THROW(
        InternalException, "[UbTransportLiteImpl]BuildUbDbSendTask failed",
        BuildUbDbSendTask(stream, conn, connOut.pi)); // 约束使用一批wqe的个数不会导致反压

    CHK_RET_THROW(
        InternalException, "[UbTransportLiteImpl]ExecProfilingAll failed",
        ExecProfilingAll(
            loc[insNum - 1], rmt[insNum - 1], totalSize, transferOp[insNum - 1], stream, taskId,
            notifyIdxs[insNum - 1]));
}

inline void UbTransportLiteImpl::BatchTransferAllWqe_(
    const std::vector<RmaBufferLite>& loc, const std::vector<Buffer>& rmt,
    const std::vector<BaseTransportLiteImpl::TransferOp>& transferOp, const std::vector<uint32_t>& notifyIdxs,
    const StreamLite& stream, RmaConnLite* conn, u64& totalSize)
{
    u64 notifyData = 1; // 普通notify，固定1，用于writeWithNotify与writeReduceWithNotify
    SqeConfigLite cfg;
    SetFenceConfig(cfg);
    u32 insNum = loc.size();
    const bool isReportTask = IsReportTask();

    for (u32 i = 0; i < insNum; i++) {
        cfg.cqeEn = (i == insNum - 1) ? true : false;                        // 返回最后一个sqe的cqe
        cfg.placeOdr = (i == insNum - 1) ? UB_STRONG_ORDER : UB_RELAX_ORDER; // 最后一个要求保序
        cfg.compOrder = (i == insNum - 1) ? UB_COMPLETION : UB_NO_COMPLETION;
        cfg.userConfig = true;

        if (transferOp[i].transType == TransferType::NOTIFY_RECORD) { // notifyRecord操作没有loc/rmt，因此单独处理
            if (notifyIdxs[i] == 1) {                                 // PostFin场景
                cfg.cqeEn = true;
                cfg.placeOdr = UB_STRONG_ORDER;
                cfg.compOrder = UB_COMPLETION;
                cfg.userConfig = true;
            }
            u32 inlineData = 1;
            // 当前使用1个connection，下标为0 构建sqe
            RmtRmaBufSliceLite notifySlice;
            CHK_RET_THROW(
                InternalException, "[UbTransportLiteImpl]GetRmtNotifySliceLite failed",
                GetRmtNotifySliceLite(notifyIdxs[i], notifySlice));
            CHK_RET_THROW(
                InternalException, "[UbTransportLiteImpl]BatchTransferAllWqe_ conn->InlineWrite failed",
                conn->InlineWrite(
                    ReinterpretAs<u8*>(&inlineData), UB_INLINE_WRITE_SIZE, notifySlice, cfg, stream, connOut));
        } else {
            auto localBuffer = GetRmaBufSlicelite(loc[i]);
            RmtRmaBufSliceLite remoteBuffer;
            CHK_RET_THROW(
                InternalException, "[UbTransportLiteImpl]GetRmtRmaBufSliceLite failed",
                GetRmtRmaBufSliceLite(rmt[i], remoteBuffer));
            if (transferOp[i].transType == TransferType::WRITE) {
                CHK_RET_THROW(
                    InternalException, "[UbTransportLiteImpl]BatchTransferAllWqe_ conn->Write failed",
                    conn->Write(localBuffer, remoteBuffer, cfg, stream, connOut));
            } else if (transferOp[i].transType == TransferType::WRITE_REDUCE) {
                CHK_RET_THROW(
                    InternalException, "[UbTransportLiteImpl]BatchTransferAllWqe_ conn->WriteReduce failed",
                    conn->WriteReduce(
                        transferOp[i].reduceIn.dataType, transferOp[i].reduceIn.reduceOp, localBuffer, stream,
                        remoteBuffer, cfg, connOut));
            } else if (transferOp[i].transType == TransferType::READ) {
                CHK_RET_THROW(
                    InternalException, "[UbTransportLiteImpl]BatchTransferAllWqe_ conn->Read failed",
                    conn->Read(localBuffer, remoteBuffer, cfg, stream, connOut));
            } else if (transferOp[i].transType == TransferType::READ_REDUCE) {
                CHK_RET_THROW(
                    InternalException, "[UbTransportLiteImpl]BatchTransferAllWqe_ conn->ReadReduce failed",
                    conn->ReadReduce(transferOp[i].reduceIn, localBuffer, remoteBuffer, stream, cfg, connOut));
            } else if (transferOp[i].transType == TransferType::WRITE_WITH_NOTIFY) {
                RmtRmaBufSliceLite notifySlice;
                CHK_RET_THROW(
                    InternalException, "[UbTransportLiteImpl]GetRmtNotifySliceLite failed",
                    GetRmtNotifySliceLite(notifyIdxs[i], notifySlice));
                CHK_RET_THROW(
                    InternalException, "[UbTransportLiteImpl]BatchTransferAllWqe_ conn->WriteWithNotify failed",
                    conn->WriteWithNotify(
                        localBuffer, remoteBuffer, cfg, connOut, notifySlice, stream,
                        notifyData)); // 当前使用1个connection，下标为0
            } else if (transferOp[i].transType == TransferType::WRITE_REDUCE_WITH_NOTIFY) {
                RmtRmaBufSliceLite notifySlice;
                CHK_RET_THROW(
                    InternalException, "[UbTransportLiteImpl]GetRmtNotifySliceLite failed",
                    GetRmtNotifySliceLite(notifyIdxs[i], notifySlice));
                CHK_RET_THROW(
                    InternalException, "[UbTransportLiteImpl]BatchTransferAllWqe_ conn->WriteReduceWithNotify failed",
                    conn->WriteReduceWithNotify(
                        transferOp[i].reduceIn.dataType, transferOp[i].reduceIn.reduceOp, localBuffer, remoteBuffer,
                        cfg, stream, connOut, notifySlice,
                        notifyData)); // 当前使用1个connection，下标为0
            }
        }
        if (isReportTask) {
            totalSize += GetRmaBufSlicelite(loc[i]).GetSize();
        }
    }
}

void UbTransportLiteImpl::Drain(const StreamLite& stream)
{
    std::lock_guard<std::mutex> lock(drainMtx_);
    if (drainNotify_.size == 0 || rmtDrainBuffer_.size == 0) {
        HCCL_WARNING("[UbTransportLiteImpl::%s] drain resource is null skip", __func__);
        return;
    }

    SqeConfigLite cfg;
    Fence();
    SetFenceConfig(cfg);

    auto taskId = stream.GetRtsq()->GetTaskId();

    // 当前使用1个connection，下标为0 (当前只有一个connection，对应一个jetty)
    RmaConnLite* conn = connVec[0];

    // 展开下发WQE前, 按需设置cache context
    UbConnLite* ubConnLitePtr = nullptr;
    bool needCacheTask = false;
    CHK_RET_THROW(
        InternalException, "[UbTransportLiteImpl]PreLaunchWqe failed",
        PreLaunchWqe(ubConnLitePtr, needCacheTask, conn));
    // 展开下发WQE
    auto drainNotifyBufSlice = RmaBufSliceLite(drainNotify_.addr, drainNotify_.size, 0, drainNotify_.tokenId);
    auto drainConstBufSlice = RmtRmaBufSliceLite(
        rmtDrainBuffer_.addr, rmtDrainBuffer_.size, 0, rmtDrainBuffer_.tokenId, rmtDrainBuffer_.tokenValue, UINT32_MAX);
    CHK_RET_THROW(
        InternalException, "[UbTransportLiteImpl]Drain conn->Read failed",
        conn->Read(drainNotifyBufSlice, drainConstBufSlice, cfg, stream, connOut));

    const bool isReportTask = IsReportTask();
    // 展开下发WQE后, 展开下发DbSqe前, 按需缓存wqe及DbSqeIdx
    // 注意: pendingSqeCnt由PostLaunchWqe在展开后、下发DbSqe前读取
    // 注意: 一定要在展开下发DbSqe前调用PostLaunchWqe, 否则如果下发DbSqe触发LaunchTask,
    // 而尚未调用PostLaunchWqe插入当前WQE数组，
    //     会导致AicpuTaskCache找不到当前WQE数组, 无法正确更新对应的DbSqeLocation
    DbSqeProfInfo dbSqeProfInfo;
    if (needCacheTask && isReportTask) {
        BuildDbSqeProfInfoForProfilingProcess(
            ReinterpretAs<void*>(drainNotifyBufSlice.GetAddr()), ReinterpretAs<void*>(drainConstBufSlice.GetAddr()),
            drainNotifyBufSlice.GetSize(), DmaOp::HCCL_DMA_READ, dbSqeProfInfo);
    }
    CHK_RET_THROW(
        InternalException, "[UbTransportLiteImpl]PostLaunchWqe failed",
        PostLaunchWqe(stream, ubConnLitePtr, needCacheTask, isReportTask, dbSqeProfInfo));

    CHK_RET_THROW(
        InternalException, "[UbTransportLiteImpl]BuildUbDbSendTask failed",
        BuildUbDbSendTask(stream, conn, connOut.pi));
    ProfilingProcess(
        ReinterpretAs<void*>(drainNotifyBufSlice.GetAddr()), ReinterpretAs<void*>(drainConstBufSlice.GetAddr()),
        drainNotifyBufSlice.GetSize(), stream, DmaOp::HCCL_DMA_READ, taskId);

    auto waitTaskId = stream.GetRtsq()->GetTaskId();
    BuildNotifyWaitTask(stream, drainNotify_.notifyId);
    if (IsReportTask()) {
        if (callback_) {
            TaskParam taskParam{};
            taskParam.taskType = TaskParamType::TASK_NOTIFY_WAIT;
            taskParam.beginTime = ProfGetCurCpuTimestamp();
            taskParam.taskPara.Notify.notifyID = drainNotify_.notifyId;
            taskParam.taskPara.Notify.value = 1;
            AddTaskCallback(stream, waitTaskId, taskParam);
        }
        FillSlotWaitInfo(stream, waitTaskId, drainNotify_.notifyId);
    }
}

HcclResult UbTransportLiteImpl::WriteWithNotify(
    const RmaBufferLite& loc, const Buffer& rmt, const WithNotifyIn& withNotify, const StreamLite& stream)
{
    SqeConfigLite cfg;
    SetFenceConfig(cfg);
    u64 notifyData = 1; // 普通notify，固定1

    auto taskId = stream.GetRtsq()->GetTaskId();

    // 当前使用1个connection，下标为0
    RmaConnLite* conn = connVec[0];

    // 展开下发WQE前, 按需设置cache context
    UbConnLite* ubConnLitePtr = nullptr;
    bool needCacheTask = false;
    CHK_RET(PreLaunchWqe(ubConnLitePtr, needCacheTask, conn));
    // 展开下发WQE
    auto locRmaBufSlicelite = GetRmaBufSlicelite(loc);
    RmtRmaBufSliceLite rmtRmaBufSlicelite;
    CHK_RET(GetRmtRmaBufSliceLite(rmt, rmtRmaBufSlicelite));
    RmtRmaBufSliceLite rmtNotifySliceLite;
    CHK_RET(GetRmtNotifySliceLite(withNotify.index_, rmtNotifySliceLite));
    CHK_RET(conn->WriteWithNotify(
        locRmaBufSlicelite, rmtRmaBufSlicelite, cfg, connOut, rmtNotifySliceLite, stream, notifyData));

    // 展开下发WQE后, 展开下发DbSqe前, 按需缓存wqe及DbSqeIdx
    // 注意: pendingSqeCnt由PostLaunchWqe在展开后、下发DbSqe前读取
    // 注意: 一定要在展开下发DbSqe前调用PostLaunchWqe, 否则如果下发DbSqe触发LaunchTask,
    // 而尚未调用PostLaunchWqe插入当前WQE数组，
    //     会导致AicpuTaskCache找不到当前WQE数组, 无法正确更新对应的DbSqeLocation
    const bool isReportTask = IsReportTask();
    DbSqeProfInfo dbSqeProfInfo;
    if (needCacheTask && isReportTask) {
        BuildDbSqeProfInfoForWriteWithNotify(
            ReinterpretAs<void*>(locRmaBufSlicelite.GetAddr()), ReinterpretAs<void*>(rmtRmaBufSlicelite.GetAddr()),
            locRmaBufSlicelite.GetSize(), rmtNotifySliceLite.GetNotifyId(), dbSqeProfInfo);
    }
    CHK_RET(PostLaunchWqe(stream, ubConnLitePtr, needCacheTask, isReportTask, dbSqeProfInfo));

    CHK_RET(BuildUbDbSendTask(stream, conn, connOut.pi));

    WriteWithNotifyProfilingProcess(
        ReinterpretAs<void*>(locRmaBufSlicelite.GetAddr()), ReinterpretAs<void*>(rmtRmaBufSlicelite.GetAddr()),
        locRmaBufSlicelite.GetSize(), stream, taskId, rmtNotifySliceLite.GetNotifyId());

    return HCCL_SUCCESS;
}

HcclResult UbTransportLiteImpl::WriteReduceWithNotify(
    const RmaBufferLite& loc, const Buffer& rmt, const ReduceIn& reduceIn, const WithNotifyIn& withNotify,
    const StreamLite& stream)
{
    SqeConfigLite cfg;
    SetFenceConfig(cfg);
    u64 notifyData = 1; // 普通notify，固定1

    auto taskId = stream.GetRtsq()->GetTaskId();

    // 当前使用1个connection，下标为0
    RmaConnLite* conn = connVec[0];

    // 展开下发WQE前, 按需设置cache context
    UbConnLite* ubConnLitePtr = nullptr;
    bool needCacheTask = false;
    CHK_RET(PreLaunchWqe(ubConnLitePtr, needCacheTask, conn));
    // 展开下发WQE
    auto locRmaBufSlicelite = GetRmaBufSlicelite(loc);
    RmtRmaBufSliceLite rmtRmaBufSlicelite;
    CHK_RET(GetRmtRmaBufSliceLite(rmt, rmtRmaBufSlicelite));
    RmtRmaBufSliceLite rmtNotifySliceLite;
    CHK_RET(GetRmtNotifySliceLite(withNotify.index_, rmtNotifySliceLite));
    CHK_RET(conn->WriteReduceWithNotify(
        reduceIn.dataType, reduceIn.reduceOp, locRmaBufSlicelite, rmtRmaBufSlicelite, cfg, stream, connOut,
        rmtNotifySliceLite, notifyData));

    // 展开下发WQE后, 展开下发DbSqe前, 按需缓存wqe及DbSqeIdx
    // 注意: pendingSqeCnt由PostLaunchWqe在展开后、下发DbSqe前读取
    // 注意: 一定要在展开下发DbSqe前调用PostLaunchWqe, 否则如果下发DbSqe触发LaunchTask,
    // 而尚未调用PostLaunchWqe插入当前WQE数组，
    //     会导致AicpuTaskCache找不到当前WQE数组, 无法正确更新对应的DbSqeLocation
    const bool isReportTask = IsReportTask();
    DbSqeProfInfo dbSqeProfInfo;
    if (needCacheTask && isReportTask) {
        BuildDbSqeProfInfoForWriteReduceWithNotify(
            ReinterpretAs<void*>(locRmaBufSlicelite.GetAddr()), ReinterpretAs<void*>(rmtRmaBufSlicelite.GetAddr()),
            locRmaBufSlicelite.GetSize(), reduceIn, rmtNotifySliceLite.GetNotifyId(), dbSqeProfInfo);
    }
    CHK_RET(PostLaunchWqe(stream, ubConnLitePtr, needCacheTask, isReportTask, dbSqeProfInfo));

    CHK_RET(BuildUbDbSendTask(stream, conn, connOut.pi));

    WriteReduceWithNotifyProfilingProcess(
        ReinterpretAs<void*>(locRmaBufSlicelite.GetAddr()), ReinterpretAs<void*>(rmtRmaBufSlicelite.GetAddr()),
        locRmaBufSlicelite.GetSize(), reduceIn, stream, taskId, rmtNotifySliceLite.GetNotifyId());

    return HCCL_SUCCESS;
}

void UbTransportLiteImpl::BatchOneSidedRead(
    const vector<RmaBufSliceLite>& loc, const vector<RmtRmaBufSliceLite>& rmt, const StreamLite& stream)
{
    SqeConfigLite cfg;
    SetFenceConfig(cfg);

    // 当前使用1个connection，下标为0
    RmaConnLite* conn = connVec[0];

    // 展开下发WQE前, 按需设置cache context
    UbConnLite* ubConnLitePtr = nullptr;
    bool needCacheTask = false;
    CHK_RET_THROW(
        InternalException, "[UbTransportLiteImpl]PreLaunchWqe failed",
        PreLaunchWqe(ubConnLitePtr, needCacheTask, conn));
    // 展开下发WQE
    conn->BatchOneSidedRead(loc, rmt, cfg, stream, connOut);

    // 展开下发WQE后, 展开下发DbSqe前, 按需缓存wqe及DbSqeIdx
    // 注意: pendingSqeCnt由PostLaunchWqe在展开后、下发DbSqe前读取
    // 注意: 一定要在展开下发DbSqe前调用PostLaunchWqe, 否则如果下发DbSqe触发LaunchTask,
    // 而尚未调用PostLaunchWqe插入当前WQE数组，
    //     会导致AicpuTaskCache找不到当前WQE数组, 无法正确更新对应的DbSqeLocation
    CHK_RET_THROW(
        InternalException, "[UbTransportLiteImpl]PostLaunchWqe failed",
        PostLaunchWqe(stream, ubConnLitePtr, needCacheTask, false, DbSqeProfInfo()));

    CHK_RET_THROW(
        InternalException, "[UbTransportLiteImpl]BuildUbDbSendTask failed",
        BuildUbDbSendTask(stream, conn, connOut.pi));
}

void UbTransportLiteImpl::BatchOneSidedWrite(
    const vector<RmaBufSliceLite>& loc, const vector<RmtRmaBufSliceLite>& rmt, const StreamLite& stream)
{
    SqeConfigLite cfg;
    SetFenceConfig(cfg);

    // 当前使用1个connection，下标为0
    RmaConnLite* conn = connVec[0];

    // 展开下发WQE前, 按需设置cache context
    UbConnLite* ubConnLitePtr = nullptr;
    bool needCacheTask = false;
    CHK_RET_THROW(
        InternalException, "[UbTransportLiteImpl]PreLaunchWqe failed",
        PreLaunchWqe(ubConnLitePtr, needCacheTask, conn));
    // 展开下发WQE
    conn->BatchOneSidedWrite(loc, rmt, cfg, stream, connOut);

    // 展开下发WQE后, 展开下发DbSqe前, 按需缓存wqe及DbSqeIdx
    // 注意: pendingSqeCnt由PostLaunchWqe在展开后、下发DbSqe前读取
    // 注意: 一定要在展开下发DbSqe前调用PostLaunchWqe, 否则如果下发DbSqe触发LaunchTask,
    // 而尚未调用PostLaunchWqe插入当前WQE数组，
    //     会导致AicpuTaskCache找不到当前WQE数组, 无法正确更新对应的DbSqeLocation
    CHK_RET_THROW(
        InternalException, "[UbTransportLiteImpl]PostLaunchWqe failed",
        PostLaunchWqe(stream, ubConnLitePtr, needCacheTask, false, DbSqeProfInfo()));

    CHK_RET_THROW(
        InternalException, "[UbTransportLiteImpl]BuildUbDbSendTask failed",
        BuildUbDbSendTask(stream, conn, connOut.pi));
}

Eid UbTransportLiteImpl::GetLocEid() const { return connVec[0]->GetLocEid(); }

Eid UbTransportLiteImpl::GetRmtEid() const { return connVec[0]->GetRmtEid(); }

uint64_t UbTransportLiteImpl::GetJettyHandle() const { return connVec[0]->GetJettyHandle(); }

uint32_t UbTransportLiteImpl::GetJettyId() const { return connVec[0]->GetJettyId(); }

uint32_t UbTransportLiteImpl::GetTpn() const { return connVec[0]->GetTpn(); }

HcclResult UbTransportLiteImpl::Clean()
{
    locNotifyVec.clear();
    rmtNotifyVec.clear();
    rmtBufferVec.clear();
    rmtBufferMap.clear();

    UbConnLiteMgr::GetInstance().UnRegisterCiTracker(this);
    cachedConn_ = nullptr;
    // 清理connVec，connLite由UbConnLiteMgr管理
    for (auto& it : connUniqueIdVec) {
        DECTOR_TRY_CATCH("UbTransportLiteImpl", UbConnLiteMgr::GetInstance().Clear(it));
    }
    connUniqueIdVec.clear();
    connVec.clear();

    return HCCL_SUCCESS;
}

HcclResult UbTransportLiteImpl::Resume(std::vector<char>& uniqueId)
{
    // Clean() 会删除 UbConnLiteMgr 中可能被其他 transport 复用的 connection，因此只刷新本对象资源。
    // CI tracker 指向的 RmaConnLite 由 UbConnLiteMgr 全局持有，跨 Resume 存活，
    // 先反注册再由 Init 按新的 connection 重新登记，避免登记表残留旧指针。
    UbConnLiteMgr::GetInstance().UnRegisterCiTracker(this);
    locNotifyVec.clear();
    rmtNotifyVec.clear();
    rmtBufferVec.clear();
    rmtBufferMap.clear();
    connUniqueIdVec.clear();
    connVec.clear();
    cachedConn_ = nullptr;

    TRY_CATCH_RETURN(Init(uniqueId));
    return HCCL_SUCCESS;
}

HcclResult UbTransportLiteImpl::UpdateMemInfoEntry(const RmaBufEntryLite& entry)
{
    RmtUbBufLite ubBufLite{entry.addr, entry.size, entry.tokenId, entry.tokenValue, entry.notifyId};
    auto it = rmtBufferMap.find(static_cast<uintptr_t>(entry.addr));
    if (it == rmtBufferMap.end()) {
        rmtBufferMap.insert({static_cast<uintptr_t>(entry.addr), ubBufLite});
        HCCL_INFO("[UbTransportLiteImpl::%s] insert %s.", __func__, ubBufLite.Describe().c_str());
    } else if (entry.size >= it->second.size) {
        it->second = ubBufLite;
        HCCL_INFO("[UbTransportLiteImpl::%s] update %s.", __func__, ubBufLite.Describe().c_str());
    } else {
        HCCL_INFO(
            "[UbTransportLiteImpl::%s] keep existing %s, ignore smaller %s.", __func__, it->second.Describe().c_str(),
            ubBufLite.Describe().c_str());
    }
    // 按下标的视图 rmtBufferVec 不随本流程更新——消费方按地址查 rmtBufferMap
    return HCCL_SUCCESS;
}

HcclResult UbTransportLiteImpl::Fence()
{
    fence_ = true;
    HCCL_INFO("[%s] SUCCESS. fence[%d]", __func__, fence_);
    return HCCL_SUCCESS;
}

void UbTransportLiteImpl::SetFenceConfig(SqeConfigLite& cfg)
{
    if (fence_) {
        cfg.fence = UB_FENCE_ENABLED;
        cfg.placeOdr = UB_STRONG_ORDER;
        cfg.compOrder = UB_COMPLETION;
        cfg.userConfig = true;
    }
    fence_ = false;
}

bool UbTransportLiteImpl::IsReportTask() const { return taskExceptionEnable_ || PlfGetProfL1State(); }

} // namespace Hccl
