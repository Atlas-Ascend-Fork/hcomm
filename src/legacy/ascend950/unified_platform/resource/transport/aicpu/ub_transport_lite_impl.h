/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef UB_MEM_TRANSPORT_LITE_H
#define UB_MEM_TRANSPORT_LITE_H

#include "common/cast_utils_pub.h"
#include "common/device/plf_resource_runtime_access.h"
#include <vector>
#include <map>
#include <memory>
#include <unordered_map>
#include <mutex>
#include "base_transport_lite_impl.h"
#include "notify_lite.h"
#include "task_param.h"
#include "rmt_rma_buf_slice_lite.h"
#include "rma_conn_lite.h"
#include "kernel_param_lite.h"
#include "hcomm_primitives.h"
#include "ub_conn_lite.h"
#include "rtsq_a5.h"
#include "aicpu_task_utils.h"

namespace hcomm {
class AicpuTaskCacheEntry;
}

namespace Hccl {

class UbTransportLiteImpl : public BaseTransportLiteImpl {
public:
    explicit UbTransportLiteImpl(
        std::vector<char>& uniqueId,
        std::function<void(u32 streamId, u32 taskId, const TaskParam& taskParam)> callback);

    UbTransportLiteImpl(std::vector<char>& uniqueId);
    void Init(std::vector<char>& uniqueId);

    ~UbTransportLiteImpl() override;

    std::string Describe() const override;

    Buffer GetRmtBuffer(u32 index) override;

    Eid GetLocEid() const;
    Eid GetRmtEid() const;
    uint64_t GetJettyHandle() const;
    uint32_t GetJettyId() const;
    uint32_t GetTpn() const;

    HcclResult Post(u32 index, const StreamLite& stream) override;

    void Wait(u32 index, const StreamLite& stream) override;

    void WaitWithTimeout(u32 index, const StreamLite& stream, u32 timeout) override;

    HcclResult Read(const RmaBufferLite& loc, const Buffer& rmt, const StreamLite& stream) override;

    HcclResult Write(const RmaBufferLite& loc, const Buffer& rmt, const StreamLite& stream) override;

    void ReadReduce(
        const RmaBufferLite& loc, const Buffer& rmt, const ReduceIn& reduceIn, const StreamLite& stream) override;

    HcclResult WriteReduce(
        const RmaBufferLite& loc, const Buffer& rmt, const ReduceIn& reduceIn, const StreamLite& stream) override;

    HcclResult WriteWithNotify(
        const RmaBufferLite& loc, const Buffer& rmt, const WithNotifyIn& withNotify, const StreamLite& stream) override;

    HcclResult WriteReduceWithNotify(
        const RmaBufferLite& loc, const Buffer& rmt, const ReduceIn& reduceIn, const WithNotifyIn& withNotify,
        const StreamLite& stream) override;

    void BatchOneSidedWrite(
        const vector<RmaBufSliceLite>& loc, const vector<RmtRmaBufSliceLite>& rmt, const StreamLite& stream) override;

    void BatchOneSidedRead(
        const vector<RmaBufSliceLite>& loc, const vector<RmtRmaBufSliceLite>& rmt, const StreamLite& stream) override;

    void BatchTransfer(
        const std::vector<RmaBufferLite>& loc, const std::vector<Buffer>& rmt,
        const std::vector<TransferOp>& transferOp, const StreamLite& stream) override;
    // 子类独有方法，支持所有操作类型，用于aicpu场景批量下发任务
    void BatchTransferAll(
        const std::vector<RmaBufferLite>& loc, const std::vector<Buffer>& rmt,
        const std::vector<TransferOp>& transferOp, const std::vector<uint32_t>& notifyIdxs, const StreamLite& stream);

    inline void BatchTransferAllWqe_(
        const std::vector<RmaBufferLite>& loc, const std::vector<Buffer>& rmt,
        const std::vector<TransferOp>& transferOp, const std::vector<uint32_t>& notifyIdxs, const StreamLite& stream,
        RmaConnLite* conn, u64& totalSize);

    void Drain(const StreamLite& stream) override;

    HcclResult BuildLocRmaBufferLite(const uintptr_t addr, const size_t size, RmaBufferLite& rmaBufferLite) override;
    HcclResult Fence() override;

    HcclResult Clean() override;
    HcclResult Resume(std::vector<char>& uniqueId) override;
    void SetTaskExceptionEnable(bool flag) override { taskExceptionEnable_ = flag; }

    // 按地址 upsert 进 rmtBufferMap：host 侧下发的是当前全量表，重复录入幂等
    HcclResult UpdateMemInfoEntry(const RmaBufEntryLite& entry) override;

    // 失败时返回错误码，内层 SetSqPiCi 的结果原样上抛
    HcclResult SetSqPiCi(uint32_t* pi, uint32_t* ci)
    {
        if (UNLIKELY(pi == nullptr || ci == nullptr)) {
            HCCL_ERROR("[UbTransportLiteImpl::%s] pi or ci is null", __func__);
            return HCCL_E_PTR;
        }
        if (UNLIKELY(connVec.empty())) {
            HCCL_ERROR("[UbTransportLiteImpl::%s] connVec is empty", __func__);
            return HCCL_E_INTERNAL;
        }
        auto* ubConn = dynamic_cast<UbConnLite*>(connVec[0]);
        if (UNLIKELY(ubConn == nullptr)) {
            HCCL_ERROR("[UbTransportLiteImpl::%s] ubConn is null", __func__);
            return HCCL_E_INTERNAL;
        }
        return ubConn->SetSqPiCi(pi, ci);
    }

    HcclResult ExecuteBatchTransfer(
        StreamLite* streamLitePtr, const HcommBatchTransferDesc* transferDescs, uint32_t transferDescNum);

    // 预算单个 desc 展开的 WQEBB 数（PI 推进量）：数据按 maxSliceSize 拆 slice，每个 slice 一个 WQE；
    // 普通 WQE 占 1 个 wqebb，带 notify 的 WQE(96 字节) 占 2 个 wqebb，NOTIFY_RECORD 为 inline write 占 1 个 wqebb。
    // 切片规则（含 reduce 按 dataTypeSize 向下对齐）复用 UbConnLite::AlignSliceSize/CalcSliceNum，
    // 与 ProcessSlices/ProcessSlicesWithNotify 完全一致，避免预算与实际下发漂移。
    // 入参 tfType/len 为 ParseData 后的解析结果（len 已是字节数，reduce 已乘 dataTypeSize）；
    // maxSliceSize 为连接协商的单次传输拆 slice 上限（READ 类取 conn maxReadSize，WRITE 类取 maxWriteSize），
    // 0 视为未协商，回退默认 256MiB 保守预算（与 UbConnLite 默认 UB_DMA_MAX_READ_WEITE_SIZE 一致）；
    // dataTypeSize 为 reduce 类型的数据元素字节数，非 reduce 类型传 0（不参与切片对齐）。
    static inline uint32_t
    GetDescWqeCount(Hccl::TransferType tfType, uint64_t len, uint64_t maxSliceSize, uint32_t dataTypeSize = 0)
    {
        if (tfType == Hccl::TransferType::NOTIFY_RECORD) {
            return 1;
        }
        if (maxSliceSize == 0) {
            maxSliceSize = 256 * 1024 * 1024;
        }
        // maxSliceSize 来自连接协商的 u32 上限，收窄安全
        const uint64_t effectiveSliceSize
            = UbConnLite::AlignSliceSize(static_cast<uint32_t>(maxSliceSize), dataTypeSize);
        const uint64_t sliceCount = UbConnLite::CalcSliceNum(len, effectiveSliceSize);
        switch (tfType) {
            case Hccl::TransferType::WRITE_WITH_NOTIFY:
            case Hccl::TransferType::WRITE_REDUCE_WITH_NOTIFY:
                // 尾片是 notify WQE，占 2 个 WQEBB，比普通 WQE 多 1 个
                return static_cast<uint32_t>(sliceCount + 1);
            case Hccl::TransferType::WRITE:
            case Hccl::TransferType::WRITE_REDUCE:
            case Hccl::TransferType::READ:
            case Hccl::TransferType::READ_REDUCE:
                return static_cast<uint32_t>(sliceCount);
            default:
                // 新增类型必须显式声明 WQEBB 占用：未知类型按超预算处理、独占一段（fail-closed）
                HCCL_ERROR(
                    "[%s] unexpected transfer type[%u], treat as single segment", __func__,
                    static_cast<uint32_t>(tfType));
                return UINT32_MAX;
        }
    }

    // 按每段 WQEBB 预算(segBudget)把 desc 切成若干 [begin, end) 区间：入参 wqeCounts 为各 desc 展开的 WQEBB 数，
    // 整批 WQEBB 不超过 segBudget 时只有一段 [0, wqeCounts.size())
    static std::vector<std::pair<uint32_t, uint32_t>>
    SplitDescSegments(const std::vector<uint32_t>& wqeCounts, uint32_t segBudget)
    {
        std::vector<std::pair<uint32_t, uint32_t>> segments;
        uint32_t begin = 0;
        uint32_t curWqe = 0;
        for (uint32_t i = 0; i < wqeCounts.size(); i++) {
            // 用相减比较，避免 curWqe + wqeCounts[i] 溢出（wqeCounts 可能是 fail-closed 的超大值）
            if (curWqe > 0 && (curWqe >= segBudget || wqeCounts[i] > segBudget - curWqe)) {
                segments.emplace_back(begin, i);
                begin = i;
                curWqe = 0;
            }
            curWqe += wqeCounts[i];
        }
        segments.emplace_back(begin, wqeCounts.size());
        return segments;
    }

    // 用于aicpu task cache
    inline HcclResult SetNeedCacheTaskCallback(std::function<bool()> callback)
    {
        CHK_PTR_NULL(callback);
        needCacheTaskCallback_ = callback;
        return HCCL_SUCCESS;
    }
    inline HcclResult SetAddWqeArrayCallback(std::function<HcclResult(
                                                 UbConnLite*, UbTransportLiteImpl*, const std::vector<WqeTask>&,
                                                 const uint32_t, const uint32_t, const bool, const DbSqeProfInfo&)>
                                                 callback)
    {
        CHK_PTR_NULL(callback);
        addWqeArrayCallback_ = callback;
        return HCCL_SUCCESS;
    }
    std::function<void(u32, u32, const TaskParam&)> GetCallback() { return callback_; }

    friend class hcomm::AicpuTaskCacheEntry;

private:
    u32 notifyNum{0};
    u32 bufferNum{0};
    u32 rmtbufferNum{0};
    u32 connNum{0};
    DfxLinkType linkType_{DfxLinkType::UB};
    bool fence_{false};
    bool taskExceptionEnable_{true};
    u64 devEpMemTablePtr_{0};

    inline u8 GetUbLinkTypeVal() const
    {
        return (linkType_ == DfxLinkType::UB) ? DfxLinkTypeVal::LINK_UB : DfxLinkTypeVal::LINK_UBoE;
    }

    inline u8 GetUbTransportTypeVal() const { return static_cast<u8>(DfxTransportType::DFX_TRANSPORT_TYPE_UB); }

    struct RmtUbBufLite {
        u64 addr;
        u64 size;
        u32 tokenId;
        u32 tokenValue;
        u32 notifyId;
        std::string Describe() const
        {
            return StringFormat("RmtUbBufLite[addr=0x%llx, size=%llu, notifyId=%u]", addr, size, notifyId);
        }
    };

    struct DrainNotify {
        u64 addr;
        u64 size;
        u32 tokenId;
        u32 tokenValue;
        u32 notifyId;
        std::string Describe() const
        {
            return StringFormat("DrainNotify[addr=0x%llx, size=0x%llx, notifyId=%u]", addr, size, notifyId);
        }
    };

    std::vector<char> wqeData;    // connection返回的WQE内容
    ConnLiteOperationOut connOut; // connection的输出

    void ClearConnOut();

    // 单段 [begin, end) 批量下发：ParseData + BatchTransferAll，ExecuteBatchTransfer 分段后逐段调用
    HcclResult ExecuteBatchTransferRange(
        StreamLite* streamLitePtr, const HcommBatchTransferDesc* transferDescs, uint32_t transferDescNum);

    using RmtUbBufLiteVec = std::vector<RmtUbBufLite>;
    using RmtUbBufLiteMap = std::map<uintptr_t, RmtUbBufLite>;
    MAKE_ENUM(RmaUbBufType, NOTIFY, BUFFER)
    RmtUbBufLiteVec rmtNotifyVec;
    RmtUbBufLiteVec rmtBufferVec;
    RmtUbBufLiteMap rmtBufferMap; // 性能优化使用

    HcclResult GetRmtNotifySliceLite(u32 index, RmtRmaBufSliceLite& rmtSlice);
    HcclResult GetRmtRmaBufSliceLite(const Buffer& rmtBuf, RmtRmaBufSliceLite& rmtSlice) const;

    RmaBufSliceLite GetRmaBufSlicelite(const RmaBufferLite& lite) const;
    RmtRmaBufSliceLite GetRmtRmaBufSliceLite(const RmaBufferLite& lite) const;

    std::vector<std::unique_ptr<NotifyLite>> locNotifyVec;

    std::mutex drainMtx_;
    DrainNotify drainNotify_{};
    RmtUbBufLite rmtDrainBuffer_{};

    // N秒快恢需要清理的两个资源
    std::vector<std::vector<char>> connUniqueIdVec;
    std::vector<RmaConnLite*> connVec;

    std::function<void(u32 streamId, u32 taskId, const TaskParam& taskParam)> callback_{nullptr};
    RmaConnLite* cachedConn_{nullptr}; // 缓存connVec[0]，避免重复做vector索引

    void ProfilingProcess(void* src, void* dst, u64 size, const StreamLite& stream, DmaOp dmaOp, u32 taskId);

    inline void BuildDbSqeProfInfoForProfilingProcess(
        void* loc, void* rmt, u64 size, DmaOp dmaOp, DbSqeProfInfo& dbSqeProfInfo) const
    {
        FillDbSqeProfInfoDmaPub(rmt, size, dmaOp, dbSqeProfInfo);

        // 构造DbSqeProfInfo (注意: 其他字段已在FillDbSqeProfInfo设置)
        dbSqeProfInfo.taskParamType = TaskParamType::TASK_UB;
        dbSqeProfInfo.locAddr = ReinterpretAs<uint64_t>(loc);
    }

    void ReduceProfilingProcess(
        void* src, void* dst, u64 size, const ReduceIn& reduceIn, const StreamLite& stream, u32 taskId);

    inline void BuildDbSqeProfInfoForReduceProfilingProcess(
        void* loc, void* rmt, u64 size, const ReduceIn& reduceIn, DbSqeProfInfo& dbSqeProfInfo) const
    {
        // 构造DbSqeProfInfo
        dbSqeProfInfo.isValid = true;
        dbSqeProfInfo.taskParamType = TaskParamType::TASK_UB_REDUCE_INLINE;
        FillDbSqeProfInfoReducePub(loc, rmt, size, reduceIn, dbSqeProfInfo);
    }

    void ParseLocNotifyVec(std::vector<char>& data);

    void ParseRmtBufferVec(std::vector<char>& data, RmaUbBufType rmtType);

    void ParseDrainResource(std::vector<char>& data);

    void ParseConnVec(std::vector<char>& data);

    HcclResult BuildUbDbSendTask(const StreamLite& stream, RmaConnLite* conn, u16 pi);

    void BuildNotifyWaitTask(const StreamLite& stream, u32 notifyId);

    void CheckConnVec(const std::string& desc) const;

    inline RmaConnLite* GetConnPtr(const char* desc) const
    {
        if (UNLIKELY(cachedConn_ == nullptr)) {
            CheckConnVec(desc);
            return connVec.empty() ? nullptr : connVec[0];
        }
        return cachedConn_;
    }

    void SetFenceConfig(SqeConfigLite& cfg);

    bool IsReportTask() const;

    HcclResult ExecProfiling(
        const RmaBufferLite& loc, const Buffer& rmt, const u64 totalSize,
        const BaseTransportLiteImpl::TransferOp& transferOp, const StreamLite& stream, u32 taskId);

    inline HcclResult BuildDbSqeProfInfoForExecProfiling(
        const RmaBufferLite& loc, const Buffer& rmt, const u64 totalSize,
        const BaseTransportLiteImpl::TransferOp& transferOp, DbSqeProfInfo& dbSqeProfInfo)
    {
        RmtRmaBufSliceLite rmtSlice;
        CHK_RET(GetRmtRmaBufSliceLite(rmt, rmtSlice));
        if (transferOp.reduceIn.reduceOp == ReduceOp::INVALID) {
            DmaOp dmaOp = DmaOp::HCCL_DMA_WRITE;
            if (transferOp.transType == TransferType::READ) {
                dmaOp = DmaOp::HCCL_DMA_READ;
            }
            BuildDbSqeProfInfoForProfilingProcess(
                ReinterpretAs<void*>(GetRmaBufSlicelite(loc).GetAddr()), ReinterpretAs<void*>(rmtSlice.GetAddr()),
                totalSize, dmaOp, dbSqeProfInfo);
        } else {
            BuildDbSqeProfInfoForReduceProfilingProcess(
                ReinterpretAs<void*>(GetRmaBufSlicelite(loc).GetAddr()), ReinterpretAs<void*>(rmtSlice.GetAddr()),
                totalSize, transferOp.reduceIn, dbSqeProfInfo);
        }
        return HCCL_SUCCESS;
    }

    inline void AddTaskCallback(const StreamLite& stream, u32 taskId, const TaskParam& taskParam)
    {
        if (callback_ != nullptr) {
            callback_(stream.GetSqId(), taskId, taskParam);
        }
    }

    inline void FillTaskParamDmaPub(TaskParam& taskParam, void* dst, u64 size, DmaOp dmaOp) const
    {
        taskParam.taskPara.DMA.dst = dst;
        taskParam.taskPara.DMA.size = size;
        taskParam.taskPara.DMA.notifyID = INVALID_VALUE_NOTIFYID;
        taskParam.taskPara.DMA.notifyValue = 0xffffffff;
        taskParam.taskPara.DMA.linkType = linkType_;
        taskParam.taskPara.DMA.dmaOp = dmaOp;
        taskParam.taskPara.DMA.locEid = GetLocEid();
        taskParam.taskPara.DMA.rmtEid = GetRmtEid();
    }

    inline void FillDbSqeProfInfoDmaPub(void* rmt, u64 size, DmaOp dmaOp, DbSqeProfInfo& dbSqeProfInfo) const
    {
        // 构造DbSqeProfInfo
        dbSqeProfInfo.isValid = true;
        dbSqeProfInfo.rmtAddr = ReinterpretAs<uint64_t>(rmt);
        dbSqeProfInfo.size = size;
        dbSqeProfInfo.dmaOp = dmaOp;
        dbSqeProfInfo.locEid = GetLocEid();
        dbSqeProfInfo.rmtEid = GetRmtEid();
        dbSqeProfInfo.jettyHandle = GetJettyHandle();
        dbSqeProfInfo.jettyId = GetJettyId();
        dbSqeProfInfo.tpn = GetTpn();
    }

    inline void
    FillTaskParamReducePub(TaskParam& taskParam, void* src, void* dst, u64 size, const ReduceIn& reduceIn) const
    {
        taskParam.taskPara.Reduce.src = src;
        taskParam.taskPara.Reduce.dst = dst;
        taskParam.taskPara.Reduce.size = size;
        taskParam.taskPara.Reduce.notifyValue = 1;
        taskParam.taskPara.Reduce.linkType = linkType_;
        taskParam.taskPara.Reduce.reduceOp = ConvertReduceOpToHcclReduceOp(reduceIn.reduceOp);
        taskParam.taskPara.Reduce.dataType = DataTypeToHcclDataType(reduceIn.dataType);
        taskParam.taskPara.Reduce.locEid = GetLocEid();
        taskParam.taskPara.Reduce.rmtEid = GetRmtEid();
    }

    inline void FillDbSqeProfInfoReducePub(
        void* loc, void* rmt, u64 size, const ReduceIn& reduceIn, DbSqeProfInfo& dbSqeProfInfo) const
    {
        dbSqeProfInfo.locAddr = ReinterpretAs<uint64_t>(loc);
        dbSqeProfInfo.rmtAddr = ReinterpretAs<uint64_t>(rmt);
        dbSqeProfInfo.size = size;
        dbSqeProfInfo.locEid = GetLocEid();
        dbSqeProfInfo.rmtEid = GetRmtEid();
        dbSqeProfInfo.reduceOp = ConvertReduceOpToHcclReduceOp(reduceIn.reduceOp);
        dbSqeProfInfo.dataType = DataTypeToHcclDataType(reduceIn.dataType);
        dbSqeProfInfo.jettyHandle = GetJettyHandle();
        dbSqeProfInfo.jettyId = GetJettyId();
        dbSqeProfInfo.tpn = GetTpn();
    }

    HcclResult ExecProfilingAll(
        const RmaBufferLite& loc, const Buffer& rmt, const u64 totalSize,
        const BaseTransportLiteImpl::TransferOp& transferOp, const StreamLite& stream, u32 taskId,
        const uint32_t notifyIdx);

    inline HcclResult BuildDbSqeProfInfoForExecProfilingAll(
        const RmaBufferLite& loc, const Buffer& rmt, const u64 totalSize,
        const BaseTransportLiteImpl::TransferOp& transferOp, const uint32_t notifyIdx, DbSqeProfInfo& dbSqeProfInfo)
    {
        if (transferOp.transType == TransferType::NOTIFY_RECORD) {
            RmtRmaBufSliceLite notifySlice;
            CHK_RET(GetRmtNotifySliceLite(notifyIdx, notifySlice));
            BuildDbSqeProfInfoForNotifyRecord(
                ReinterpretAs<void*>(notifySlice.GetAddr()), notifySlice.GetSize(), notifySlice.GetNotifyId(),
                dbSqeProfInfo);
            return HCCL_SUCCESS;
        }
        RmtRmaBufSliceLite rmtSlice;
        CHK_RET(GetRmtRmaBufSliceLite(rmt, rmtSlice));
        if (transferOp.transType == TransferType::READ) {
            BuildDbSqeProfInfoForProfilingProcess(
                ReinterpretAs<void*>(GetRmaBufSlicelite(loc).GetAddr()), ReinterpretAs<void*>(rmtSlice.GetAddr()),
                totalSize, DmaOp::HCCL_DMA_READ, dbSqeProfInfo);
        } else if (transferOp.transType == TransferType::WRITE) {
            BuildDbSqeProfInfoForProfilingProcess(
                ReinterpretAs<void*>(GetRmaBufSlicelite(loc).GetAddr()), ReinterpretAs<void*>(rmtSlice.GetAddr()),
                totalSize, DmaOp::HCCL_DMA_WRITE, dbSqeProfInfo);
        } else if (transferOp.transType == TransferType::READ_REDUCE) {
            BuildDbSqeProfInfoForReduceProfilingProcess(
                ReinterpretAs<void*>(GetRmaBufSlicelite(loc).GetAddr()), ReinterpretAs<void*>(rmtSlice.GetAddr()),
                totalSize, transferOp.reduceIn, dbSqeProfInfo);
        } else if (transferOp.transType == TransferType::WRITE_REDUCE) {
            BuildDbSqeProfInfoForReduceProfilingProcess(
                ReinterpretAs<void*>(GetRmaBufSlicelite(loc).GetAddr()), ReinterpretAs<void*>(rmtSlice.GetAddr()),
                totalSize, transferOp.reduceIn, dbSqeProfInfo);
        } else if (transferOp.transType == TransferType::WRITE_WITH_NOTIFY) {
            RmtRmaBufSliceLite notifySlice;
            CHK_RET(GetRmtNotifySliceLite(notifyIdx, notifySlice));
            BuildDbSqeProfInfoForWriteWithNotify(
                ReinterpretAs<void*>(GetRmaBufSlicelite(loc).GetAddr()), ReinterpretAs<void*>(rmtSlice.GetAddr()),
                totalSize, notifySlice.GetNotifyId(), dbSqeProfInfo);
        } else if (transferOp.transType == TransferType::WRITE_REDUCE_WITH_NOTIFY) {
            RmtRmaBufSliceLite notifySlice;
            CHK_RET(GetRmtNotifySliceLite(notifyIdx, notifySlice));
            BuildDbSqeProfInfoForWriteReduceWithNotify(
                ReinterpretAs<void*>(GetRmaBufSlicelite(loc).GetAddr()), ReinterpretAs<void*>(rmtSlice.GetAddr()),
                totalSize, transferOp.reduceIn, notifySlice.GetNotifyId(), dbSqeProfInfo);
        }
        return HCCL_SUCCESS;
    }

    void
    WriteWithNotifyProfilingProcess(void* src, void* dst, u64 size, const StreamLite& stream, u32 taskId, u64 notifyId);

    inline void BuildDbSqeProfInfoForWriteWithNotify(
        void* loc, void* rmt, u64 size, u64 notifyId, DbSqeProfInfo& dbSqeProfInfo) const
    {
        FillDbSqeProfInfoDmaPub(rmt, size, DmaOp::HCCL_DMA_WRITE, dbSqeProfInfo);

        // 构造DbSqeProfInfo (注意: 其他字段已在FillDbSqeProfInfo设置)
        dbSqeProfInfo.taskParamType = TaskParamType::TASK_WRITE_WITH_NOTIFY;
        dbSqeProfInfo.locAddr = ReinterpretAs<uint64_t>(loc);
        dbSqeProfInfo.notifyId = notifyId;
    }

    void WriteReduceWithNotifyProfilingProcess(
        void* src, void* dst, u64 size, const ReduceIn& reduceIn, const StreamLite& stream, u32 taskId, u64 notifyId);

    inline void BuildDbSqeProfInfoForWriteReduceWithNotify(
        void* loc, void* rmt, u64 size, const ReduceIn& reduceIn, u64 notifyId, DbSqeProfInfo& dbSqeProfInfo) const
    {
        // 构造DbSqeProfInfo
        dbSqeProfInfo.isValid = true;
        dbSqeProfInfo.taskParamType = TaskParamType::TASK_WRITE_REDUCE_WITH_NOTIFY;
        FillDbSqeProfInfoReducePub(loc, rmt, size, reduceIn, dbSqeProfInfo);
        dbSqeProfInfo.notifyId = notifyId;
    }

    void NotifyRecordProfilingProcess(void* dst, u64 size, const StreamLite& stream, u32 taskId, u64 notifyId);

    inline void BuildDbSqeProfInfoForNotifyRecord(void* rmt, u64 size, u64 notifyId, DbSqeProfInfo& dbSqeProfInfo) const
    {
        FillDbSqeProfInfoDmaPub(rmt, size, DmaOp::HCCL_DMA_WRITE, dbSqeProfInfo);

        // 构造DbSqeProfInfo (注意: 其他字段已在FillDbSqeProfInfo设置)
        dbSqeProfInfo.taskParamType = TaskParamType::TASK_UB_INLINE_WRITE;
        dbSqeProfInfo.notifyId = notifyId;
    }

    // 用于aicpu task cache
    std::function<bool()> needCacheTaskCallback_{nullptr};
    std::function<HcclResult(
        UbConnLite*, UbTransportLiteImpl*, const std::vector<WqeTask>&, const uint32_t, const uint32_t, const bool,
        const DbSqeProfInfo& dbSqeProfInfo)>
        addWqeArrayCallback_{nullptr};

    // 展开下发WQE前，按需设置wqe tasks
    inline HcclResult PreLaunchWqe(UbConnLite*& ubConnLitePtr, bool& needCacheTask, RmaConnLite* connPtr)
    {
        if (UNLIKELY(connPtr == nullptr)) {
            GetConnPtr("PreLaunchWqe");
            HCCL_ERROR("[UbTransportLiteImpl][PreLaunchWqe] connPtr is null");
            return HCCL_E_INTERNAL;
        }

        // 校验needCacheTaskCallback_
        // 注意: A5新流程下needCacheTaskCallback_一定非空; 但A5老流程下不支持aicpu task cache,
        // needCacheTaskCallback_为空;
        //     为避免A5老流程报错, 这里为空时跳过执行而非报错
        needCacheTask = false;
        if (UNLIKELY(needCacheTaskCallback_ == nullptr)) {
            HCCL_WARNING(
                "[UbTransportLiteImpl][PreLaunchWqe] needCacheTaskCallback_ is null, keep needCacheTask as false");
        } else {
            needCacheTask = needCacheTaskCallback_();
        }

        // 校验是否需要打印WQE
        bool needDumpWqe = false;
        if ((UNLIKELY((PlfGetDebugConfig() & PLF_TASK) != 0)) || UNLIKELY(HcclCheckLogLevel(HCCL_LOG_INFO))) {
            needDumpWqe = true;
        }

        // 如果需要缓存WQE 或者 打印WQE
        if (needCacheTask || UNLIKELY(needDumpWqe)) {
            // 校验connPtr
            if (UNLIKELY(connPtr == nullptr)) {
                HCCL_ERROR("[UbTransportLiteImpl][PreLaunchWqe] connPtr is null");
                return HCCL_E_INTERNAL;
            }

            // 转换ubConnLitePtr并校验
            ubConnLitePtr = dynamic_cast<UbConnLite*>(connPtr);
            if (UNLIKELY(ubConnLitePtr == nullptr)) {
                HCCL_ERROR("[UbTransportLiteImpl][PreLaunchWqe] ubConnLitePtr is null");
                return HCCL_E_INTERNAL;
            }

            HcclResult ret = ubConnLitePtr->EnableWqeTasks();
            if (UNLIKELY(ret != HCCL_SUCCESS)) {
                HCCL_ERROR(
                    "[UbTransportLiteImpl][PreLaunchWqe] "
                    "ubConnLitePtr->EnableWqeTasks failed, ret %d",
                    ret);
                return HCCL_E_INTERNAL;
            }
        }

        return HCCL_SUCCESS;
    }

    // 展开下发WQE后, 展开下发DbSqe前, 按需缓存wqe及DbSqeIdx 或者 打印正常展开的WQE
    inline HcclResult PostLaunchWqe(
        const StreamLite& stream, UbConnLite* ubConnLitePtr, bool needCacheTask, const bool isReportTask,
        const DbSqeProfInfo& dbSqeProfInfo)
    {
        // 校验是否需要打印WQE
        bool needDumpWqe = false;
        if ((UNLIKELY((PlfGetDebugConfig() & PLF_TASK) != 0)) || UNLIKELY(HcclCheckLogLevel(HCCL_LOG_INFO))) {
            needDumpWqe = true;
        }

        // 如果需要缓存WQE 或者 打印WQE
        if (needCacheTask || UNLIKELY(needDumpWqe)) {
            // 校验ubConnLitePtr
            if (UNLIKELY(ubConnLitePtr == nullptr)) {
                HCCL_ERROR("[UbTransportLiteImpl][PostLaunchWqe] ubConnLitePtr is null");
                return HCCL_E_INTERNAL;
            }

            HcclResult ret = HCCL_SUCCESS;

            // 按需缓存WQE
            if (needCacheTask) {
                // 校验addWqeArrayCallback_
                // 注意: 如果needCacheTask为true, 一定是A5新流程, 所以addWqeArrayCallback_一定非空
                if (UNLIKELY(addWqeArrayCallback_ == nullptr)) {
                    HCCL_ERROR("[UbTransportLiteImpl][PostLaunchWqe] addWqeArrayCallback_ is null");
                    return HCCL_E_INTERNAL;
                }

                // 调用addWqeArrayCallback_函数, 缓存wqe
                // 注意: pendingSqeCnt即下发DbSqe前RtsqA5的pendingSqeCnt_(DbSqe落位下标),
                //       此处(PostLaunchWqe在WQE展开完成后被调用)重新读取, 保证与本批DbSqe真实落位一致;
                //       展开期间SQ满可能触发MakeSureAvailableSpace的dispatch下发本流pending批次并清零pendingSqeCnt_,
                //       若沿用展开前快照会与UbDbSend(按展开后计数)错位
                const uint32_t pendingSqeCnt = stream.GetRtsq()->GetPendingSqeCnt();
                ret = addWqeArrayCallback_(
                    ubConnLitePtr, this, ubConnLitePtr->GetWqeTasks(), stream.GetId(), pendingSqeCnt, isReportTask,
                    dbSqeProfInfo);
                if (UNLIKELY(ret != HCCL_SUCCESS)) {
                    HCCL_ERROR(
                        "[UbTransportLiteImpl][PostLaunchWqe] "
                        "addWqeArrayCallback_ failed, ret %d",
                        ret);
                    return HCCL_E_INTERNAL;
                }
            }

            // 按需打印WQE
            if (UNLIKELY(needDumpWqe)) {
                const std::vector<WqeTask>& wqeTasks = ubConnLitePtr->GetWqeTasks();
                const uint64_t wqeCount = wqeTasks.size();
                PLF_CONFIG_INFO(
                    PLF_TASK,
                    "[UbTransportLiteImpl][PostLaunchWqe] dump %llu generated WQEs "
                    "in jetty[%u, %u, %u]",
                    static_cast<u64>(wqeCount), ubConnLitePtr->GetUbJettyLiteId().GetDieId(),
                    ubConnLitePtr->GetUbJettyLiteId().GetFuncId(), ubConnLitePtr->GetUbJettyLiteId().GetJettyId());
                for (size_t wqeIdx = 0; wqeIdx < wqeCount; wqeIdx++) {
                    PLF_CONFIG_DEBUG(
                        PLF_TASK,
                        "[UbTransportLiteImpl][PostLaunchWqe] %zuth generated WQE "
                        "in jetty[%u, %u, %u]",
                        wqeIdx, ubConnLitePtr->GetUbJettyLiteId().GetDieId(),
                        ubConnLitePtr->GetUbJettyLiteId().GetFuncId(), ubConnLitePtr->GetUbJettyLiteId().GetJettyId());
                    ret = PlfDumpWqe(ReinterpretAs<const uint8_t*>(&wqeTasks[wqeIdx]));
                    if (UNLIKELY(ret != HCCL_SUCCESS)) {
                        HCCL_ERROR(
                            "[UbTransportLiteImpl][PostLaunchWqe] "
                            "AicpuTaskUtils::DumpWqeContent failed, ret %d",
                            ret);
                        return HCCL_E_INTERNAL;
                    }
                }
            }

            // 缓存或者打印后清理wqe tasks
            ret = ubConnLitePtr->DisableWqeTasks();
            if (UNLIKELY(ret != HCCL_SUCCESS)) {
                HCCL_ERROR(
                    "[UbTransportLiteImpl][PostLaunchWqe] "
                    "ubConnLitePtr->DisableWqeTasks failed, ret %d",
                    ret);
                return HCCL_E_INTERNAL;
            }
        }

        return HCCL_SUCCESS;
    }

    void FillSlotUbDmaInfo(
        const StreamLite& stream, u32 taskId, TaskParamTypeVal taskType, u64 srcAddr, u64 dstAddr, u64 size,
        u32 notifyId) const;
    void FillSlotReduceInfo(
        const StreamLite& stream, u32 taskId, TaskParamTypeVal taskType, u64 srcAddr, u64 dstAddr, u64 size,
        u32 notifyId, u8 reduceOp) const;
    void FillSlotWaitInfo(const StreamLite& stream, u32 taskId, u32 notifyId) const;
};

} // namespace Hccl
#endif
