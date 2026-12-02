/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef TASK_SERVICE_H
#define TASK_SERVICE_H

#include <atomic>
#include <functional>
#include <unordered_map>
#include <mutex>
#include <string>
#include <cstdint>
#include "hccl_types.h"
#include "task_param.h"
#include "dpu_types.h"

namespace Hccl {
/**
 * 1. 使用共享 HBM 内存传递任务信息和数据
 * 2. 内存布局(npu2dpuMem_/dpu2npuMem_)分为两块等长区域：
 *    - NPU -> DPU (npu2dpuShmem)
 * +----------------+---------------------------+------------------+--------------------+----------------+
 * | flag (uint8_t) | taskType (256字节定长空间) | msgId (uint32_t) | timeout (uint32_t) |      data      |
 * +----------------+---------------------------+------------------+--------------------+----------------+
 *    - DPU -> NPU (dpu2npuShmem)
 * +----------------+---------------------------+------------------+--------------------+
 * | flag (uint8_t) | taskType (256字节定长空间) | msgId (uint32_t) | timeout (uint32_t) |
 * +----------------+---------------------------+------------------+--------------------+
 * 3. host侧内存装载npu2dpuShmem 的 data部分
 * +----------------+
 * |      data      |
 * +----------------+
 */
/**
 * @note ABI：本类经 ccl_dpu.map 跨 so 导出，两库必须同版本配套；新增非静态数据成员会改变 sizeof/布局，
 *       修改构造/析构签名会改变导出符号并须同步 ccl_dpu.map。
 */
class TaskService {
public:
    TaskService() = default;
    ~TaskService();
    // isPcieLink=true 时 dmaSrcMem 必须非空；参数平铺导出，扩展需同步 ccl_dpu.map
    TaskService(
        void* deviceMem, int32_t deviceMemSize, void* hostMem, int32_t hostMemSize, void* taskExpMem,
        std::string commId, uint32_t devId, bool isPcieLink = false, void* dmaSrcMem = nullptr);
    HcclResult TaskRun();
    HcclResult TaskRegister(std::string taskType, CallbackTemplate callback);
    HcclResult TaskUnRegister(std::string taskType);
    HcclResult TaskProfRegister(ProfCallbackTemplate profCallback);
    HcclResult TaskReportRegister(ReportCallbackTemplate reportCallback);
    HcclResult TaskGetDpuTaskInfoRegister(GetDpuTaskInfoCallbackTemplate getDpuTaskInfoCallback);

    /**
     * @brief 取 DPUTASKEXCEPTION 共享内存 host 侧地址，供 dfx 异常链路读回 DPU 任务错误码
     */
    void* GetTaskExpMem() const { return taskExpMem_; }

private:
    // 控制头布局常量：CTRL_HDR_READ_LEN 同时作为 ctrlHdr 定长数组的编译期尺寸
    static constexpr uint32_t CTRL_HDR_FLAG_LENGTH = 1;
    static constexpr uint32_t TASKTYPE_ADDR_LENGTH = 256;
    static constexpr uint32_t CTRL_HDR_MSG_ID_LEN = 4;
    static constexpr uint32_t TIMEOUT_SIZE_BYTE = 4; // timeout字段长度为4字节，表示超时时间，单位为秒
    static constexpr uint32_t CTRL_HDR_DATA_SIZE_LEN = 8; // size_t 在不同平台上长度不同，取最大值
    static constexpr uint32_t CTRL_HDR_DEFAULT_DATA_LEN = 512;
    // 控制信息长度：|flag|taskType|msgId|timeout|dataSize|，其后的 data 段长度由 dataSize 字段在运行期给出
    static constexpr uint32_t CTRL_HDR_BASE_LEN = CTRL_HDR_FLAG_LENGTH + TASKTYPE_ADDR_LENGTH + CTRL_HDR_MSG_ID_LEN
                                                  + TIMEOUT_SIZE_BYTE + CTRL_HDR_DATA_SIZE_LEN;
    // 单次从 deviceMem 读入的长度 = 控制信息 + 随行默认数据，编译期常量，避免运行期长度放大为栈溢出
    static constexpr uint32_t CTRL_HDR_READ_LEN = CTRL_HDR_BASE_LEN + CTRL_HDR_DEFAULT_DATA_LEN;

    HcclResult WriteFlag(std::atomic<uint8_t>* flagPtr, uint8_t newFlag) const;
    // 空闲只读 1 字节 flag，确认有任务后再读整块控制头
    HcclResult ReadFlag(uint8_t& flag) const;
    // ctrlHdr 以定长数组引用传入，长度由类型携带，避免退化为裸指针
    HcclResult ReadControlHeader(uint8_t (&ctrlHdr)[CTRL_HDR_READ_LEN]) const;
    HcclResult ReadTaskType(const uint8_t* ctrlHdr, const uint8_t* srcTaskTypePtr, std::string& taskTypeStr) const;
    HcclResult ExecuteTask(uint8_t* ctrlHdr, uint8_t* srcPtr, std::string taskTypeStr);
    HcclResult SynchronizeControlInfo();
    HcclResult ProcessTaskOk(uint8_t* ctrlHdr, uint8_t* srcFlagPtr, uint8_t* srcTaskTypePtr);
    HcclResult ExecuteTaskClean() const;
    HcclResult ExecuteTaskexception(int32_t ret, u32 taskId, u32 streamId);
    HcclResult ExecuteExit(uint8_t* srcFlagPtr) const;
    HcclResult TaskRunImpl();

private:
    std::mutex cbMtx_; // callbacks_ 的并发保护，替代原 g_serMapMutex 对回调表的职责
    std::unordered_map<std::string, CallbackTemplate> callbacks_;
    ProfCallbackTemplate profCallback_{nullptr};
    ReportCallbackTemplate reportCallback_{nullptr};
    GetDpuTaskInfoCallbackTemplate getDpuTaskInfoCallback_{nullptr};
    void* npu2dpuMem_{nullptr};
    void* dpu2npuMem_{nullptr};
    int32_t shmemSize_{0};
    int32_t leftSize_{0}; // npu2dpuMem_中除去控制信息后剩余的可用空间大小
    void* hostMem_{nullptr};
    int32_t hostMemSize_{0};
    void* taskExpMem_{nullptr}; // DPUTASKEXCEPTION 共享内存 host 侧地址，异常时回写错误码
    std::string commId_{};
    uint32_t devId_{UINT32_MAX};
    bool isPcieLink_{false}; // PCIE链路下共享内存拷贝走HrtMemcpy, 非PCIE(UB)链路直接用memcpy_s
    // HrtMemcpy 专用 device 侧源地址（PCIE 下 DpuShmem::va_），与 npu2dpuMem_ 指向同块物理内存，
    // 避免把 host 访问地址（DpuShmem::accessVA_）当作 DEVICE_TO_HOST 的 device 源地址
    void* dmaSrcMem_{nullptr};
};
} // namespace Hccl

#endif // TASK_SERVICE_H
