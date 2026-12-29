/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef COLL_COMM_AICPU_H
#define COLL_COMM_AICPU_H

#include "common.h"
#include "aicpu_init_param.h"
#include "topo_matcher.h"
#include "hcomm_primitives.h"
#include "transport_pub.h"
#include "local_notify.h"
#include "ub_transport_lite_impl.h"
#include "p2p_transport_lite_impl.h"
#include "task_exception.h"
#include "comm_engine/aicpu_launch_manager_pub.h"
#include "endpoint_pair/channel/channel_param_pub.h"
#include "hdc_pub.h"
#include "ns_recovery/aicpu/ns_recovery_lite.h"
#include <atomic>
#include "hcclCommDfxLite.h"
#include "error_message_v2.h"
#include "kfc.h"
#include "aicpu_hdc.h"
#include "hccl/hccl_types.h"
#include "hccl/hccl_diag.h"
#include "comm_engine_res_aicpu_mgr.h"
#include <vector>
#include "op_retry/device/aicpu_op_retry_lite.h"
#include "op_retry_common_def.h"

namespace hccl {
class HcclCommAicpu;
}

class CollCommAicpu {
public:
    ~CollCommAicpu();
    HcclResult InitAicpuIndOp(CommAicpuParam* commAicpuParam);

    // 资源管理 — 通过mgr指针暴露，调用者通过mgr操作资源
    CommEngineResAicpuMgr* GetCommEngineResMgr() { return commEngineResMgr_.get(); }

    // 910B legacy 通信域管理
    hccl::HcclCommAicpu* GetLegacy910CollComm();
    void SetLegacy910CollComm(std::shared_ptr<hccl::HcclCommAicpu> comm);
    bool IsLegacy910CollCommBusy();
    void SetLegacy910CollCommBusy(bool busy);

    const hccl::HcclTopoInfo& GetTopoInfo() { return topoInfo_; }
    const std::string& GetIdentifier() { return identifier_; }
    const std::string& GetUdi() { return udi_; }

    // taskException
    bool IsErrorReported() { return isErrorReported_; }
    void SetErrorReported(bool isErrorReported) { isErrorReported_ = isErrorReported; }
    HcclResult SendErrorMessageReportToHost(Hccl::ErrorMessageReport& errMsgInfo);
    HcclResult RegisterProfCallBack();
    hccl::HcclCommDfxLite* GetHcclCommDfxLite() { return &dfx_; };
    u32 GetDevId() { return devId_; }

    // h2d - d2h通道信息交互
    HcclResult BackGroundGetCmd(Hccl::KfcCommand& cmd);
    HcclResult BackGroundSetStatus(Hccl::KfcStatus state);
    u32 UpdateIndex();
    u32 GetIndex() const { return index_; }

    HcclCommStatus GetCommmStatus() { return commStatus_; }
    void SetCommmStatus(HcclCommStatus status);

    // N秒快恢
    bool IsRecoveryStatusErrorReported() { return isRecoveryStatusErrorReported_; }
    void SetRecoveryStatusErrorReported(bool isReported) { isRecoveryStatusErrorReported_ = isReported; }
    hccl::NsRecoveryLitePtr GetNsRecoveryLitePtr();
    HcclResult Resume(HcclChannelUrmaRes* commParam);
    // 建链后由 RunAicpuCommRecordChannels kernel 记录本 comm 的 handle 列表，供后台线程 Clean 使用
    HcclResult RecordChannels(const ChannelHandle* handleList, uint32_t num);
    // 后台线程（KFC 触发）清理本 comm 的 device transport
    HcclResult Clean();

    HcclResult CheckIndOpExecStatus(bool timeout);

    // DFX — 单通信域粒度操作
    HcclResult InitDfxOpInfo(HcclDfxOpInfo* aicpuDfxInfo);
    HcclResult ProfilingReportDeviceOp();
    HcclResult UpdateTask();

    // 重执行相关
    hccl::OpRetryLite& GetOpRetryLite();
    bool GetCommRetryEnable() const { return commRetryEnable_; }
    const char* GetCommRetryDisableCause() const { return commRetryDisableCause_; }
    u32 GetRetryHoldTime() const { return retryHoldTime_; }
    u32 GetRetryIntervalTime() const { return retryIntervalTime_; }
    s32 GetLinkTimeout() const { return linkTimeout_; }
    HcclResult CalcRetryableOpExecIndex(HcclCcKernelParam* opUnfoldParam, u32& opIndex);

private:
    HcclResult InitHDCommunicate(CommAicpuParam* commAicpuParam);
    HcclResult WriteOpIndexToTaskExpMem(u32 opIndex);
    // 把算子序和 cpuWaitAicpuNotifyId 下发到通信域内cpu device thread，随其后的 SQE 带出
    void UpdateCpuDeviceThreadDfxInfo(u32 opIndex, u32 cpuWaitAicpuNotifyId);

    u32 devId_{0};
    // 通用的通道
    std::shared_ptr<hccl::HDCommunicate> kfcControlTransferH2D_{nullptr};
    std::shared_ptr<hccl::HDCommunicate> kfcStatusTransferD2H_{nullptr};

    std::string identifier_;
    std::string udi_;
    HcclCommStatus commStatus_{HcclCommStatus::HCCL_COMM_STATUS_INVALID};
    hccl::HcclTopoInfo topoInfo_;

    // dfx — 必须在 commEngineResMgr_ 之前声明，确保后析构
    bool isErrorReported_{false};
    hccl::HcclCommDfxLite dfx_;

    // 资源管理 — 通过mgr持有（持有 dfx_ 引用）
    std::unique_ptr<CommEngineResAicpuMgr> commEngineResMgr_;

    // 910B legacy 通信域 — CollCommAicpu 作为 wrapper，通过 shared_ptr 共享所有权
    // std::atomic_bool 用于标记使用中
    std::pair<std::shared_ptr<hccl::HcclCommAicpu>, std::atomic_bool> legacy910CollComm_;

    // N秒快恢相关
    bool isRecoveryStatusErrorReported_{false}; // 避免HandleStopLaunch中设置RecoveryStatus的error日志刷屏
    hccl::NsRecoveryLitePtr nsRecoveryLitePtr_{nullptr};
    // 本 comm 的 device handle 列表（建链后由记录 channel kernel 填充，Clean 时遍历）
    std::vector<ChannelHandle> channelHandleList_;

    u32 index_{0};
    u32 dpuOpIndex_{0};

    // 重执行相关
    // 以下变量通过commConfig逐通信域配置，在CollCommAicpu中单独维护，不在aicpu_env_config中使用全局变量。
    bool commRetryEnable_{false};
    char commRetryDisableCause_[HCCL_OP_RETRY_DISABLE_CAUSE_LEN]{}; // 与opRetryDisableCause共享常量避免引入hccd依赖
    u32 retryHoldTime_{0};
    u32 retryIntervalTime_{0};
    s32 linkTimeout_{0};

    // 重执行背景同步(retryFlag/recoveryStatus)/HDC相关
    hccl::OpRetryLite opRetryLite_;
    std::shared_ptr<hccl::HDCommunicate> opRetryControlTransferH2D_{nullptr};
    std::shared_ptr<hccl::HDCommunicate> opRetryStatusTransferD2H_{nullptr};
    std::unordered_map<s32, u32> opExecIndexMap_;
};

#endif // COLL_COMM_AICPU_H
