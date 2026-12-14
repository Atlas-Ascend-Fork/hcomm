/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef THREAD_H
#define THREAD_H

#include <string>
#include <vector>
#include <memory>
#include "hccl_types.h"
#include "hccl_common.h"
#include "comm_engine/aicpu_comm_def_pub.h"
#include "hcomm_primitives.h"
#include "hcomm_res_defs.h"
#include "local_notify.h"
#include "stream_pub.h"
#include "acl/acl_rt.h"
#include "adapter_hal_pub.h"
#include "device_capacity.h"
#include "task_param.h"
#include "sal_pub.h"
#include "stream_lite.h"
#include "task_info.h"
#include "adapter_prof.h"
#include "thread_entity_resources.h"

namespace hccl {
/**
 * @note 职责：通信引擎的Thread的C++抽象接口类，表达并行资源，内部包含thread间的同步Notify。
 */
class Thread {
public:
    virtual ~Thread() = default;
    virtual HcclResult Init() = 0;
    virtual HcclResult DeInit() = 0;
    virtual std::string& GetUniqueId() = 0;
    virtual uint32_t GetNotifyNum() const = 0;
    virtual size_t GetNotifySize() const = 0;
    virtual LocalNotify* GetNotify(uint32_t index) const = 0;
    virtual HcclResult SupplementNotify(uint32_t notifyNum) = 0;

    // A3 Stream & A5 Stream
    virtual bool IsDeviceA5() const = 0;
    // A5/A6 设备判定：数据面高频路径使用，读各实现缓存的设备类型；调用方须保证线程已 Init
    bool EqualToOrGreaterThan950() const { return isGe950_; };
    virtual Stream* GetStream() const = 0;
    virtual void* GetStreamLitePtr() const = 0;
    virtual s32 GetStreamId() const = 0;
    virtual void LaunchTask() const = 0;
    virtual void TryLaunchTask() const = 0;

    // Local Data Plane Functions
    virtual HcclResult LocalNotifyRecord(uint32_t notifyId) const = 0;
    virtual HcclResult LocalNotifyWait(uint32_t notifyId) const = 0;

    virtual HcclResult LocalNotifyRecord(ThreadHandle dstThread, uint32_t dstNotifyIdx) const = 0;
    virtual HcclResult LocalNotifyWait(uint32_t notifyIdx, uint32_t timeOut) const = 0;
    virtual HcclResult LocalNotifyWaitById([[maybe_unused]] uint32_t notifyId, [[maybe_unused]] uint32_t timeOut) const
    {
        return HCCL_E_NOT_SUPPORT;
    }

    // 注意：以下 LocalChannel* 系列基类接口为不合理封装——入参是裸 ChannelHandle，内部隐含句柄解包与
    // device transport 强转，调用方无法从签名判断句柄的 host/device 语义。仅供既有子类覆盖实现，
    // 后续请勿参考或扩展此模式。
    virtual HcclResult LocalChannelNotifyWait(
        [[maybe_unused]] ChannelHandle channel, [[maybe_unused]] uint32_t notifyIdx,
        [[maybe_unused]] uint32_t timeout) const
    {
        return HCCL_E_NOT_SUPPORT;
    }

    virtual HcclResult
    LocalChannelNotifyRecord([[maybe_unused]] ChannelHandle channel, [[maybe_unused]] uint32_t notifyIdx) const
    {
        return HCCL_E_NOT_SUPPORT;
    }

    virtual HcclResult LocalChannelWriteWithNotifyNbi(
        [[maybe_unused]] ChannelHandle channel, [[maybe_unused]] void* dst, [[maybe_unused]] const void* src,
        [[maybe_unused]] uint64_t len, [[maybe_unused]] uint32_t notifyIdx) const
    {
        return HCCL_E_NOT_SUPPORT;
    }

    virtual HcclResult LocalChannelWriteNbi(
        [[maybe_unused]] ChannelHandle channel, [[maybe_unused]] void* dst, [[maybe_unused]] const void* src,
        [[maybe_unused]] uint64_t len) const
    {
        return HCCL_E_NOT_SUPPORT;
    }

    // 通道级 inline-reduce-over-write（RoCE 侧对应 IBV_WR_RDMA_WRITE / _WITH_IMM 叠加 reduce overlay）
    virtual HcclResult LocalChannelWriteReduceWithNotify(
        [[maybe_unused]] const ChannelHandle channel, [[maybe_unused]] void* dst, [[maybe_unused]] const void* src,
        [[maybe_unused]] uint64_t count, [[maybe_unused]] HcommDataType dataType,
        [[maybe_unused]] HcommReduceOp reduceOp, [[maybe_unused]] uint32_t notifyIdx) const
    {
        return HCCL_E_NOT_SUPPORT;
    }

    virtual HcclResult LocalChannelDrain([[maybe_unused]] ChannelHandle channel) const { return HCCL_E_NOT_SUPPORT; }

    virtual HcclResult LocalChannelFence([[maybe_unused]] ChannelHandle channel) const { return HCCL_E_NOT_SUPPORT; }

    virtual HcclResult LocalCommFence() const { return HCCL_E_NOT_SUPPORT; }

    virtual HcclResult
    GetNotifyDevShmAddr([[maybe_unused]] uint32_t notifyIdx, [[maybe_unused]] uint64_t& shmAddr) const
    {
        return HCCL_E_NOT_SUPPORT;
    }

    virtual HcclResult
    GetNotifyHostShmAddr([[maybe_unused]] uint32_t notifyIdx, [[maybe_unused]] uint64_t& shmAddr) const
    {
        return HCCL_E_NOT_SUPPORT;
    }

    virtual HcclResult GetNotifyId([[maybe_unused]] uint32_t notifyIdx, [[maybe_unused]] uint32_t& notifyId) const
    {
        return HCCL_E_NOT_SUPPORT;
    }

    virtual HcclResult GetDfxNotifyId([[maybe_unused]] uint32_t notifyIdx, [[maybe_unused]] uint32_t& notifyId) const
    {
        return HCCL_E_NOT_SUPPORT;
    }

    virtual HcclResult LocalCopy(void* dst, const void* src, uint64_t sizeByte) const = 0;
    virtual HcclResult
    LocalReduce(void* dst, const void* src, uint64_t sizeByte, HcommDataType dataType, HcommReduceOp reduceOp) const
        = 0;
    virtual bool GetMaster() const = 0;
    virtual void SetIsMaster(bool isMaster) = 0;

    // 同一 Thread 的资源管理操作（导出、扩容、释放等）须由调用方串行执行。
    HcclResult AddThreadHandleToMap(CommEngine commEngine, ThreadHandle threadHandle);
    // 查询指定引擎已登记的句柄；未登记或仅预分配 Entity 时返回 0。
    ThreadHandle FindThreadHandleByCommEngine(CommEngine commEngine) const;
    HcclResult SetAddTaskInfoCallback(std::function<HcclResult(u32, u32, const Hccl::TaskParam&, u64)> callback)
    {
        CHK_PTR_NULL(callback);
        callback_ = callback;
        return HCCL_SUCCESS;
    }
    std::function<HcclResult(u32, u32, const Hccl::TaskParam&, u64)> GetCallback() { return callback_; }
    virtual HcclResult SetCheckExecStatusCallback([[maybe_unused]] std::function<HcclResult(bool)> callback)
    {
        return HCCL_SUCCESS;
    }

    void SetCommEngine(CommEngine engine) { engine_ = engine; }
    CommEngine GetCommEngine() const { return engine_; }
    // 创建时的线程类型，与 engine_ 同口径由 host 侧携带并随下发参数块传到 device：
    // device 侧据此决定建哪类实体（THREAD_TYPE_CPU = HostDpu DPU 线程 → CpuDeviceThread）
    void SetThreadType(ThreadType threadType) { threadType_ = threadType; }
    ThreadType GetThreadType() const { return threadType_; }

    std::string FormatThreadInfo() const;
    // 不持有设备流资源的线程标记：置位线程无 StreamLite/pImpl_/Rtsq，资源注册与任务下发统一按此
    // 标志拦截跳过。两类置位者：GE 保序桩线程（host 侧导出为 ONLINE + 零值 streamParam，device 侧
    // 解析到该假流签名时置位）与 HostDpu DPU 线程（device 侧构造实体时直接置位）
    void SetFakeDeviceRes() { fakeDeviceRes_ = true; }
    bool IsFakeDeviceRes() const { return fakeDeviceRes_; }

protected:
    HcclResult ReportAicpuNotifyWaitTask(u64 notifyId, u64 beginTime, u32 taskId, u32 sqId) const;
    HcclResult ReportHostNotifyWaitTask(u64 notifyId, u64 beginTime, bool isMaster) const;
    HcclResult ReportAicpuNotifyRecordTask(u64 notifyId, u64 beginTime, u32 taskId, u32 sqId) const;
    HcclResult ReportHostNotifyRecordTask(u64 notifyId, u64 beginTime, bool isMaster) const;
    HcclResult
    ReportAicpuLocalCopyTask(void* dst, const void* src, uint64_t sizeByte, u64 beginTime, u32 taskId, u32 sqId) const;
    HcclResult
    ReportHostLocalCopyTask(void* dst, const void* src, uint64_t sizeByte, u64 beginTime, bool isMaster) const;
    HcclResult ReportAicpuLocalReduceTask(
        void* dst, const void* src, uint64_t sizeByte, HcommDataType dataType, HcommReduceOp reduceOp, u64 beginTime,
        u32 taskId, u32 sqId) const;
    HcclResult ReportHostLocalReduceTask(
        void* dst, const void* src, uint64_t sizeByte, HcommDataType dataType, HcommReduceOp reduceOp, u64 beginTime,
        bool isMaster) const;
    bool IsReportTask() const;
    HcclResult GetIsGreaterThan950();

private:
    std::function<HcclResult(u32, u32, const Hccl::TaskParam&, u64)> callback_; // 上报task信息的回调函数
    CommEngine engine_ = COMM_ENGINE_RESERVED;                                  // 创建时设置的引擎类型
    ThreadType threadType_ = THREAD_TYPE_TS;                                    // 创建时设置的线程类型
    bool isGe950_{false};

protected:
    bool fakeDeviceRes_{false}; // host侧流导出线程标记，见 SetFakeDeviceRes 注释

    // 按目标引擎保存 Thread entity 资源及发布状态；同一 Thread 的操作须由调用方串行。
    std::unordered_map<CommEngine, ThreadHandleEntry> threadHandleMap_;
};

/**
 * @brief 逐行打印 Thread 中的 notifyId 信息
 * @param[in] thread 线程对象指针，空指针打印错误日志后跳过
 * @param[in] className 调用方类名
 * @param[in] func 调用方函数名
 */
void LogThreadNotifyInfo(const Thread* thread, const std::string& className, const std::string& func);

inline Stream* GetStream(uint64_t thread)
{
    Thread* threadPtr = reinterpret_cast<Thread*>(thread);
    if (UNLIKELY(threadPtr == nullptr)) {
        HCCL_ERROR("[Thread][GetStream]thread is nullptr");
        return nullptr;
    }
    return threadPtr->GetStream();
}

inline LocalNotify* GetNotify(uint64_t thread, uint32_t index)
{
    Thread* threadPtr = reinterpret_cast<Thread*>(thread);
    if (UNLIKELY(threadPtr == nullptr)) {
        HCCL_ERROR("[Thread][GetNotify]thread is nullptr");
        return nullptr;
    }
    return threadPtr->GetNotify(index);
}

HcclResult CreateThread(
    CommEngine engine, ThreadType threadType, StreamType streamType, uint32_t notifyNum, NotifyLoadType loadType,
    std::shared_ptr<Thread>& out_thread);
HcclResult CommEngineToNotifyLoadType(CommEngine engine, NotifyLoadType& type);
HcclResult CommHostEngineToNotifyLoadType(CommEngine engine, NotifyLoadType& type);
HcclResult CommEngineToStreamType(CommEngine engine, StreamType& type);
HcclResult GetNotifyLoadType(CommEngine engine, ThreadType threadType, NotifyLoadType& type);
HcclResult GetStreamType(CommEngine engine, ThreadType threadType, StreamType& type);
HcclResult SaveThreads(const std::vector<std::shared_ptr<hccl::Thread>>& newThreads);
HcclResult
FillThreadD2HMap(const ThreadHandle* deviceThreadHandles, const ThreadHandle* hostThreadHandles, uint32_t listNum);
HcclResult StoreThreadHandles(
    std::vector<std::shared_ptr<hccl::Thread>>& newThreads, ThreadHandle* threads, CommEngine engine,
    aclrtBinHandle binHandle);
HcclResult StoreThreadHandles(
    std::vector<std::shared_ptr<hccl::Thread>>& newThreads, const std::string& commId, ThreadHandle* threads,
    CommEngine engine, aclrtBinHandle binHandle);
HcclResult FreeThreads(const ThreadHandle* threads, uint32_t threadNum, aclrtBinHandle binHandle);
HcclResult SupplementThreadNotify(ThreadHandle handle, uint32_t notifyNum);
/**
 * @brief 按句柄查全局线程表，获取对应的 shared_ptr<Thread>
 * @param[in] handle 线程句柄
 * @param[out] outThread 输出的线程共享指针
 * @return HcclResult 成功返回 HCCL_SUCCESS，未找到返回 HCCL_E_NOT_FOUND
 */
HcclResult LookupThreadByHandle(ThreadHandle handle, std::shared_ptr<hccl::Thread>& outThread);

/**
 * @brief 按 device 句柄查 device→host 映射表，返回对应的 host 句柄
 * @param[in] deviceHandle device 侧线程句柄
 * @param[out] outHostHandle 输出的 host 侧线程句柄
 * @return HcclResult 成功返回 HCCL_SUCCESS，未找到返回 HCCL_E_NOT_FOUND
 */
HcclResult LookupD2HHandle(ThreadHandle deviceHandle, ThreadHandle& outHostHandle);

/**
 * @brief 登记线程为order控制流线程（进程级集合，key=host侧线程对象句柄，即EngineThreadMap的key，
 *        与export入参句柄可能为device句柄无关——登记/查询统一在host对象地址空间）。幂等；
 *        由HcclDedicatedThreadAcquire保序分支（仅OPBASE/ACLGRAPH，context级共享线程）获取即登记，
 *        线程释放时自动摘除
 * @param[in] hostHandle host侧线程对象句柄（EngineThreadMap的key）
 */
void MarkOrderCtrlThread(ThreadHandle hostHandle);

/**
 * @brief 判定线程是否order控制流线程（PrepareThreadMgrParam按下发批次逐线程查询，
 *        填充ThreadParamEntry.orderCtrlFlag传device侧）
 * @param[in] hostHandle host侧线程对象句柄（EngineThreadMap的key）
 * @return true=order控制流线程
 */
bool IsOrderCtrlThread(ThreadHandle hostHandle);
} // namespace hccl
#endif // THREAD_H
