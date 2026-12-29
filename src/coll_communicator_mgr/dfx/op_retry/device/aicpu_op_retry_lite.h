/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef HCCL_COMM_OP_RETRY_LITE_H
#define HCCL_COMM_OP_RETRY_LITE_H

#include "hdc_pub.h"
#include "aicpu_op_retry_hdc_handler.h"
#include <array>
#include <atomic>
#include "op_retry_common_def.h"
#include <memory>
#include <mutex>
#include <string>

namespace hccl {

// 用于aicpu kernel与背景线程ns快恢模块同步 (清理/恢复channel存在竞争冲突)
enum RecoveryStatus : u8 {
    RECOVERY_STATUS_DEFAULT = 0,     // 默认状态
    RECOVERY_STATUS_OP_RETRY = 1,    // 正在算子重执行
    RECOVERY_STATUS_NS_RECOVERY = 2, // 正在Ns快恢
};

// 用于aicpu kernel与背景线程轮询CQ模块同步 (清理/轮询CQ存在竞争冲突)
enum OpRetryFlag : u32 {
    FLAG_NO_RETRY = 0, // 无重执行
    FLAG_CANNOT_RETRY = 1, // 不能重执行 (背景线程的TaskExceptionLite, RtsqPollCompletion, StreamTaskMonitor正在查询CQ)
    FLAG_RETRYING = 2, // 正在重执行流程 (即收到了error CQE或者stop launch命令)
};

// DFX枚举信息 (后台需要等待retryFlag的Lite模块)
enum BackgroundLiteType : u32 {
    BACKGROUND_LITE_TYPE_TASK_EXCEPTION = 0,
    BACKGROUND_LITE_TYPE_RTSQ_POLL_COMPLETION = 1,
    BACKGROUND_LITE_TYPE_STREAM_TASK_MONITOR = 2,
    MAX_BACKGROUND_LITE_TYPE, // 表示枚举类型有效值数量 (如需新enum选项需要在这之前添加)
};

struct RetryFlagInfo {
    mutable std::mutex lock;
    OpRetryFlag flag = FLAG_NO_RETRY;
    u32 refCnt = 0;

    // 记录背景线程acquire retry flag的lite modules, 作为dfx信息用于超时后定位问题
    // 注意: index需要与BackgroundLiteType value匹配
    std::array<bool, MAX_BACKGROUND_LITE_TYPE> backgroundLiteStatus{}; // 默认会填充false
};

enum RetryFlagOpType : u32 {
    RETRY_FLAG_OP_TYPE_ACQUIRE = 0,
    RETRY_FLAG_OP_TYPE_RELEASE = 1,
    MAX_RETRY_FLAG_OP_TYPE, // 表示枚举类型有效值数量 (如需新enum选项需要在这之前添加)
};

class OpRetryLite {
public:
    static constexpr u32 RETRY_STATE_WAIT_TIMEOUT_MS = 10000; // 背景线程相关daemon轮询RetryFlagInfo超时时间
    OpRetryLite();
    void Init(
        const std::shared_ptr<HDCommunicate>& opRetryControlTransferH2D,
        const std::shared_ptr<HDCommunicate>& opRetryStatusTransferD2H);

    // RecoveryStatus相关
    bool RecoveryStatusCheck0AndSet(RecoveryStatus newStatus, RecoveryStatus& oldStatus) noexcept
    {
        RecoveryStatus expected = RECOVERY_STATUS_DEFAULT;
        bool result = recoveryStatus_.compare_exchange_strong(expected, newStatus);
        oldStatus = expected; // 如果compare_exchange_strong失败, 则expected会被修改为当前recoveryStatus
        return result;
    }
    void ResetRecoveryStatus() noexcept { recoveryStatus_.store(RECOVERY_STATUS_DEFAULT); }
    [[nodiscard]] RecoveryStatus GetRecoveryStatus() const noexcept { return recoveryStatus_.load(); }

    // HDC相关
    HcclResult OpRetryGetCmd(hcomm::OpRetryKfcCommand& cmd, HcclChannelUrmaRes** channelInfo);
    HcclResult OpRetrySetStatus(
        hcomm::OpRetryKfcStatus status, hcomm::OpRetryKfcErrType errorCode, const hcomm::KfcRetryInfo& retryInfo);

    // RetryFlagInfo相关 (外部无需超时阻塞)
    // 背景查询进入保护区。通过isAcquired返回是否获取引用；重执行已开始时不获取引用。
    [[nodiscard]] HcclResult AcquireRetryFlag(BackgroundLiteType backgroundLiteType, bool& isAcquired);
    // 背景查询退出保护区。最后一个查询者退出时恢复为FLAG_NO_RETRY。
    [[nodiscard]] HcclResult ReleaseRetryFlag(BackgroundLiteType backgroundLiteType);
    [[nodiscard]] OpRetryFlag GetRetryFlag() const;

    // 背景线程重执行日志打印状态相关
    HcclResult IsRetryFlagErrorReported(
        BackgroundLiteType backgroundLiteType, RetryFlagOpType retryFlagOpType, bool& isReported) const;
    HcclResult SetRetryFlagErrorReported(
        BackgroundLiteType backgroundLiteType, RetryFlagOpType retryFlagOpType, bool reportedStatus);

    // RetryFlagInfo相关 (外部需要超时阻塞)
    // 异常查询线程持有一个引用时使用：等待其他查询者退出，并原子地释放自身引用和发布重执行状态。
    [[nodiscard]] HcclResult TryMarkRetryingAndDecRefCnt(BackgroundLiteType backgroundLiteType, bool& isMarked);
    // 不持有查询引用的线程使用：仅在没有背景查询者时发布重执行状态。
    [[nodiscard]] bool TryMarkRetrying();
    // 恢复完成时使用：仅在没有背景查询者时清除重执行状态。
    [[nodiscard]] bool TryMarkNoNeedRetry();
    std::string GetBackgroundLiteStatusStr() const; // 注意: 只有超时才会调用, 用于DFX信息打印

private:
    // 用于aicpu kernel与背景线程ns快恢模块同步 (清理/恢复channel存在竞争冲突)
    std::atomic<RecoveryStatus> recoveryStatus_{RECOVERY_STATUS_DEFAULT};

    // 用于aicpu kernel与背景线程轮询CQ模块同步 (清理/轮询CQ存在竞争冲突)
    RetryFlagInfo retryFlagInfo_;

    // 背景线程重执行相关日志打印状态
    // 第一维按 BackgroundLiteType 索引，第二维按 RetryFlagOpType (acquire/release) 索引
    std::array<std::array<bool, MAX_RETRY_FLAG_OP_TYPE>, MAX_BACKGROUND_LITE_TYPE> retryFlagErrorReported_{};

    std::unique_ptr<AicpuOpRetryHdcHandler> hdcHandler_{nullptr};
    hcomm::OpRetryKfcCommand lastCmd_{hcomm::OpRetryKfcCommand::NONE};
    std::mutex hdcShmLock_;
};

} // namespace hccl

#endif
