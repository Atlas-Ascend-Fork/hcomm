/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CPU_TASK_PIPE_H
#define CPU_TASK_PIPE_H

#include <atomic>
#include <cstdint>
#include <functional>
#include <mutex>
#include "hccl_types.h"
#include "hcomm_res_defs.h"
#include "dpu_sync_layout.h"
#include "dfx/task_dfx_reporter_pub.h"
#include "common/cast_utils_pub.h"
#include "log.h"

namespace hccl {

constexpr uint64_t DPU_DFX_TASK_ID_INVALID = 0xFFFFFFFFFFFFFFFFULL;

// E_AGAIN 重放上界：宿主 SQ 打满时返回 E_AGAIN，本次零 WR 下发、可安全重放，但需先 drain 回收 WQE 才有进展；
// 有界重试以避免长期自旋（drain 自带超时，失败即回执）
constexpr uint32_t DPU_AGAIN_MAX_DRAIN_RETRY = 3;

/**
 * @note SQ/CQ 队列的任务管道：一条通信域一个实例，同时持有 SQ（取任务）与 CQ（回执）两端。
 *       实例由host构造、kernel 侧只取裸指针，见 dpu_sync_layout.h 同址约定。
 *       SQ 生产侧是 device 侧 AICPU 编排，它到不了本类（本类不在 ccl_kernel 镜像里），故入队与
 *       taskId 分配归 CpuDeviceSqSubmitter（cpu_thread/cpu_device_sq_submitter.h）。
 */
class CpuTaskPipe {
public:
    CpuTaskPipe() = default;
    ~CpuTaskPipe() = default;
    // 队列语义要求单一实例、游标只有一份，禁止复制与移动
    CpuTaskPipe(const CpuTaskPipe&) = delete;
    CpuTaskPipe& operator=(const CpuTaskPipe&) = delete;
    CpuTaskPipe(CpuTaskPipe&&) = delete;
    CpuTaskPipe& operator=(CpuTaskPipe&&) = delete;

    /**
     * @brief 显式清零两页元数据，并写入 depth/elemSize
     * @param[in] layout 队列地址名片（host按半区偏移算好后传入）
     * @return HcclResult 成功返回 HCCL_SUCCESS
     * @note DpuShmemMgr::Alloc 只清零首字节，不显式初始化会让游标是垃圾值；幂等
     */
    HcclResult Init(const DpuSyncLayout& layout);

    /**
     * @brief kernel 侧主循环：阻塞轮询 SQ，直到 host 置 destroyFlag_ 或 SQE 执行失败
     * @return HcclResult 成功返回 HCCL_SUCCESS，执行失败返回该错误码
     */
    HcclResult Run();

    /**
     * @brief 写一条 CQ 回执并推进 CQ pi（kernel 侧）
     * @note CQ 满时丢弃本事件
     */
    HcclResult PushCqe(const DpuCqe& cqe);

    DpuSqMeta* SqMeta() const { return ReinterpretAs<DpuSqMeta*>(layout_.sqMeta); }
    DpuCqMeta* CqMeta() const { return ReinterpretAs<DpuCqMeta*>(layout_.cqMeta); }
    const DpuSyncLayout& GetLayout() const { return layout_; }
    bool IsInited() const { return inited_; }
    void SetNotifyInfo(uint32_t notifyNum, uint8_t* notifyAddr, const uint32_t* notifyIds = nullptr)
    {
        notifyNum_ = notifyNum;
        notifyAddr_ = notifyAddr;
        notifyIds_ = notifyIds;
    }
    void SetDevId(uint32_t devId) { devId_ = devId; }
    uint32_t GetDevId() const { return devId_; }
    void SetLogicDevId(uint32_t logicDevId) { logicDevId_ = logicDevId; }
    void SetThreadHandle(ThreadHandle threadHandle) { threadHandle_ = threadHandle; }
    void SetDpuStreamId(uint32_t streamId) { dpuStreamId_ = streamId; }

    bool GetDfxCurrTask(uint32_t& streamId, uint32_t& taskId) const;
    bool GetDfxCurrOpIndex(uint32_t& opIndex) const;
    uint32_t GetDfxCurrAicpuTaskId() const;

    // CQE 会被 device 侧守护消费掉，host 只能读这份不被覆盖的记录
    bool GetDpuException(uint32_t& errCode, uint32_t& taskId, uint32_t& streamId, uint32_t& opIndex) const;
    // 上报完一轮即清零，避免下一次异常回调把同一次失败再报一遍
    void ClearDpuException();

    // 出口由上层注入，未注入即不上报；注入与执行侧读取须串行
    void ReportAllDfx() const
    {
        auto reportAll = GetDfxReportAll();
        if (reportAll) {
            reportAll();
            return;
        }
        if (!reportMissingLogged_) {
            HCCL_INFO(
                "[CpuTaskPipe][%s] dfx reporter is not registered, skip report, threadHandle[0x%llx]", __func__,
                static_cast<unsigned long long>(threadHandle_));
            reportMissingLogged_ = true;
        }
    }

    void SetDfxReporter(TaskDfxReporter reporter)
    {
        std::lock_guard<std::mutex> lock(dfxReporterMtx_);
        dfxReporter_ = std::move(reporter);
    }

    void RequestDestroy() { destroyFlag_.store(true, std::memory_order_release); }
    void RequestAbort() { abortFlag_.store(true, std::memory_order_release); }
    bool IsDestroyFlagSet() const { return destroyFlag_.load(std::memory_order_acquire); }
    bool IsAbortFlagSet() const { return abortFlag_.load(std::memory_order_acquire); }
    bool HasNotExited() const { return !hasExited_.load(std::memory_order_acquire); }

private:
    HcclResult RunLoop();
    HcclResult ExecuteByOpKind(const DpuSqe& sqe);
    // 执行结束须复位，否则非执行路径的回调会挂到上一条任务
    void SetDfxCurrTask(const DpuSqe& sqe);
    void ClearDfxCurrTask();
    void ReportDfxTask(Hccl::TaskParam& taskParam) const;
    // task exception所需的stream id：channel 任务取映射值，其余取dpu stream id
    uint32_t ResolveCqeStreamId(const DpuSqe& sqe) const;
    // 将 DFX 映射的 stream id 转为上报 stream id，仅日志展示用
    uint32_t ConvertToReportDfxId(uint32_t dfxId) const;
    void ReportDfxNotifyTask(
        Hccl::TaskParamType taskType, uint64_t notifyId, uint64_t beginTime, uint64_t endTime, bool isFailed) const;
    uint64_t NotifyDfxIdByIndex(uint32_t notifyIdx) const;
    void ReportDfxLocalCopy(const DpuLocalCopyInfo& info, uint64_t beginTime, uint64_t endTime, bool isFailed) const;
    void ReportDfxThreadFence(uint64_t beginTime, uint64_t endTime, bool isFailed) const;
    uint64_t NowForDfx() const
    {
        std::function<uint64_t()> now;
        {
            std::lock_guard<std::mutex> lock(dfxReporterMtx_);
            now = dfxReporter_.now;
        }
        return now ? now() : 0;
    }
    std::function<void(Hccl::TaskParam&, bool, const TaskDfxCtx&)> GetDfxReport() const
    {
        std::lock_guard<std::mutex> lock(dfxReporterMtx_);
        return dfxReporter_.report;
    }
    std::function<void()> GetDfxReportAll() const
    {
        std::lock_guard<std::mutex> lock(dfxReporterMtx_);
        return dfxReporter_.reportAll;
    }
    std::function<uint32_t(uint64_t)> GetChannelDfxId() const
    {
        std::lock_guard<std::mutex> lock(dfxReporterMtx_);
        return dfxReporter_.getChannelDfxId;
    }
    HcclResult ExecuteThreadNotifyWait(const DpuThreadNotifyWaitInfo& info) const;
    HcclResult ExecuteThreadNotifyRecordToDpu(const DpuThreadNotifyRecordToDpuInfo& info) const;
    HcclResult ExecuteThreadNotifyRecordToNpu(const DpuThreadNotifyRecordToNpuInfo& info) const;
    HcclResult ExecuteChannelNotifyWait(const DpuChannelNotifyWaitInfo& info) const;
    HcclResult ExecuteChannelNotifyRecord(const DpuChannelNotifyRecordInfo& info) const;
    HcclResult ExecuteChannelWriteNbi(const DpuChannelWriteInfo& info) const;
    HcclResult ExecuteChannelWriteWithNotifyNbi(const DpuChannelWriteWithNotifyInfo& info) const;
    HcclResult ExecuteChannelWriteReduceWithNotify(const DpuChannelWriteReduceWithNotifyInfo& info) const;
    HcclResult ExecuteChannelDrain(const DpuChannelDrainOrFenceInfo& info) const;
    HcclResult ExecuteChannelFence(const DpuChannelDrainOrFenceInfo& info) const;
    HcclResult ExecuteFence() const;
    HcclResult ExecuteLocalCopy(const DpuLocalCopyInfo& info) const;
    void RecordDpuException(const DpuCqe& cqe, uint32_t opIndex);
    // 清空 SQ 元素区并重置 pi/ci（复位请求触发，不退出轮询）
    HcclResult ResetSq();
    DpuSqe* SqeAt(uint32_t slot) const { return ReinterpretAs<DpuSqe*>(layout_.sqElem + slot * layout_.elemSize); }
    DpuCqe* CqeAt(uint32_t slot) const { return ReinterpretAs<DpuCqe*>(layout_.cqElem + slot * layout_.elemSize); }
    // 游标与标志位由另一侧写：与 CpuDeviceSqSubmitter 的 LoadU32/StoreU32 同口径用 acquire/release 定序，
    // 值不会被缓存进寄存器，也免去 memcpy_s 的逐次参数校验
    static void WriteU8(uint8_t* dst, uint8_t value);
    static uint32_t ReadU32(const uint32_t* src);
    static void WriteU32(uint32_t* dst, uint32_t value);

    DpuSyncLayout layout_{};
    uint32_t notifyNum_{0};
    uint8_t* notifyAddr_{nullptr};
    const uint32_t* notifyIds_{nullptr};
    uint32_t devId_{0};
    uint32_t logicDevId_{UINT32_MAX};
    ThreadHandle threadHandle_{0};
    uint32_t dpuStreamId_{TASK_DFX_INVALID_STREAM_ID};
    std::atomic<uint32_t> dfxCurrTaskId_{static_cast<uint32_t>(DPU_DFX_TASK_ID_INVALID)};
    std::atomic<uint32_t> dfxCurrOpIndex_{TASK_DFX_OP_INDEX_INVALID};
    std::atomic<uint32_t> dfxCurrAicpuTaskId_{TASK_DFX_AICPU_TASK_ID_INVALID};
    mutable std::mutex dfxReporterMtx_; // 注入侧与执行侧并发访问 dfxReporter_ 的串行化
    mutable bool reportMissingLogged_{false};
    TaskDfxReporter dfxReporter_{};
    bool inited_{false};
    uint32_t againRetryCnt_{0}; // 当前 SQE 连续 E_AGAIN 重放次数（成功后清零），用于给重放加上界
    std::atomic<bool> destroyFlag_{false};
    std::atomic<bool> abortFlag_{false};
    std::atomic<bool> hasExited_{false};
};

} // namespace hccl

#endif // CPU_TASK_PIPE_H
