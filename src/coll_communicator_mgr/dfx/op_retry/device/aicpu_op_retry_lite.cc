/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aicpu_op_retry_lite.h"

namespace hccl {

OpRetryLite::OpRetryLite() {}

// H2D: hcomm::OpRetryKfcCommandInfo
// D2H: hcomm::OpRetryKfcExecStatus
void OpRetryLite::Init(
    const std::shared_ptr<HDCommunicate>& opRetryControlTransferH2D,
    const std::shared_ptr<HDCommunicate>& opRetryStatusTransferD2H)
{
    hdcHandler_ = std::make_unique<AicpuOpRetryHdcHandler>(opRetryControlTransferH2D, opRetryStatusTransferD2H);
    lastCmd_ = hcomm::OpRetryKfcCommand::NONE;
}

HcclResult OpRetryLite::OpRetryGetCmd(hcomm::OpRetryKfcCommand& cmd, HcclChannelUrmaRes** channelInfo)
{
    std::unique_lock<std::mutex> lock(hdcShmLock_);
    hcomm::OpRetryKfcCommand newCmd{hcomm::OpRetryKfcCommand::NONE};
    HcclResult ret = hdcHandler_->GetKfcCommand(newCmd);
    if (ret != HCCL_SUCCESS) {
        HCCL_ERROR(
            "[AICPU][OpRetry][%s] failed, ret = 0x%016llx, cmd = %s", __func__, HCCL_ERROR_CODE(ret),
            hcomm::GetReadableOpRetryKfcCommand(newCmd));
        return ret;
    }
    if ((newCmd == hcomm::OpRetryKfcCommand::OPRETRY_EXIT)
        || (newCmd == hcomm::OpRetryKfcCommand::OPRETRY_STOP_LAUNCH)) {
        cmd = newCmd;
    } else {
        cmd = (lastCmd_ != newCmd) ? newCmd : hcomm::OpRetryKfcCommand::NONE;
    }
    lastCmd_ = newCmd;
    if (cmd != hcomm::OpRetryKfcCommand::NONE) {
        HCCL_INFO("[AICPU][OpRetry][%s] hccl aicpu get cmd:%u", __func__, static_cast<uint32_t>(cmd));
    }
    if (cmd == hcomm::OpRetryKfcCommand::OPRETRY_RETRY) {
        CHK_PTR_NULL(channelInfo);
        CHK_RET(hdcHandler_->GetChannelInfo(*channelInfo));
    }
    return HCCL_SUCCESS;
}

HcclResult OpRetryLite::OpRetrySetStatus(
    hcomm::OpRetryKfcStatus status, hcomm::OpRetryKfcErrType errorCode, const hcomm::KfcRetryInfo& retryInfo)
{
    std::unique_lock<std::mutex> lock(hdcShmLock_);
    return hdcHandler_->SetKfcExecStatus(status, errorCode, retryInfo);
}

HcclResult OpRetryLite::AcquireRetryFlag(BackgroundLiteType backgroundLiteType, bool& isAcquired)
{
    std::lock_guard<std::mutex> lock(retryFlagInfo_.lock);

    // AICPU kernel正在处理重执行流程, 后台线程不能获取flag查询CQ
    isAcquired = false;
    if (retryFlagInfo_.flag == FLAG_RETRYING) {
        return HCCL_SUCCESS;
    }

    // 设置status
    // 注意: index不应该越界, 且status应该为false (尚未占用)
    const u32 index = static_cast<u32>(backgroundLiteType);
    CHK_PRT_RET(
        index >= MAX_BACKGROUND_LITE_TYPE || retryFlagInfo_.backgroundLiteStatus[index],
        HCCL_ERROR(
            "[AICPU][OpRetry][%s] invalid backgroundLiteType[%u] or status[%d]", __func__, index,
            index < MAX_BACKGROUND_LITE_TYPE ? retryFlagInfo_.backgroundLiteStatus[index] : -1),
        HCCL_E_INTERNAL);
    retryFlagInfo_.backgroundLiteStatus[index] = true;

    // 背景线程占用retry flag, 标记暂停处理重执行流程
    retryFlagInfo_.flag = FLAG_CANNOT_RETRY;
    ++retryFlagInfo_.refCnt;

    isAcquired = true;
    return HCCL_SUCCESS;
}

HcclResult OpRetryLite::ReleaseRetryFlag(BackgroundLiteType backgroundLiteType)
{
    std::lock_guard<std::mutex> lock(retryFlagInfo_.lock);
    const u32 index = static_cast<u32>(backgroundLiteType);

    // 设置status
    // 注意: refCnt不应该为0 (至少当前lite已占用), index不应该越界, 且status应该为true (已占用)
    CHK_PRT_RET(
        retryFlagInfo_.refCnt == 0 || index >= MAX_BACKGROUND_LITE_TYPE || !retryFlagInfo_.backgroundLiteStatus[index],
        HCCL_ERROR(
            "[AICPU][OpRetry][%s] invalid refCnt[%u], backgroundLiteType[%u], or status[%d]", __func__,
            retryFlagInfo_.refCnt, index,
            index < MAX_BACKGROUND_LITE_TYPE ? retryFlagInfo_.backgroundLiteStatus[index] : -1),
        HCCL_E_INTERNAL);
    retryFlagInfo_.backgroundLiteStatus[index] = false;

    --retryFlagInfo_.refCnt;
    if (retryFlagInfo_.refCnt == 0) {
        // refCnt==0, 说明背景线程已无lite模块在查询CQ, 恢复为初始状态
        // 注意: 因为本函数调用前refCnt>0, 当前一定不在处理重执行流程 (只有refCnt=0时, 才能设置flag为RETRYING)
        retryFlagInfo_.flag = FLAG_NO_RETRY;
    }
    return HCCL_SUCCESS;
}

OpRetryFlag OpRetryLite::GetRetryFlag() const
{
    std::lock_guard<std::mutex> lock(retryFlagInfo_.lock);
    return retryFlagInfo_.flag;
}

// 背景线程重执行日志打印相关
HcclResult OpRetryLite::IsRetryFlagErrorReported(
    BackgroundLiteType backgroundLiteType, RetryFlagOpType retryFlagOpType, bool& isReported) const
{
    const u32 liteIndex = static_cast<u32>(backgroundLiteType);
    const u32 opIndex = static_cast<u32>(retryFlagOpType);
    CHK_PRT_RET(
        liteIndex >= MAX_BACKGROUND_LITE_TYPE || opIndex >= MAX_RETRY_FLAG_OP_TYPE,
        HCCL_ERROR(
            "[AICPU][OpRetry][%s] invalid backgroundLiteType[%u] or retryFlagOpType[%u]", __func__, liteIndex, opIndex),
        HCCL_E_INTERNAL);
    isReported = retryFlagErrorReported_[liteIndex][opIndex];
    return HCCL_SUCCESS;
}

HcclResult OpRetryLite::SetRetryFlagErrorReported(
    BackgroundLiteType backgroundLiteType, RetryFlagOpType retryFlagOpType, bool reportedStatus)
{
    const u32 liteIndex = static_cast<u32>(backgroundLiteType);
    const u32 opIndex = static_cast<u32>(retryFlagOpType);
    CHK_PRT_RET(
        liteIndex >= MAX_BACKGROUND_LITE_TYPE || opIndex >= MAX_RETRY_FLAG_OP_TYPE,
        HCCL_ERROR(
            "[AICPU][OpRetry][%s] invalid backgroundLiteType[%u] or retryFlagOpType[%u]", __func__, liteIndex, opIndex),
        HCCL_E_INTERNAL);
    retryFlagErrorReported_[liteIndex][opIndex] = reportedStatus;
    return HCCL_SUCCESS;
}

HcclResult OpRetryLite::TryMarkRetryingAndDecRefCnt(BackgroundLiteType backgroundLiteType, bool& isMarked)
{
    std::lock_guard<std::mutex> lock(retryFlagInfo_.lock);

    // 校验liteType及status
    // 注意: 本函数只有hcclCommTaskExceptionLite调用, 且一定已经占用了retry flag
    isMarked = false;
    uint32_t index = static_cast<uint32_t>(backgroundLiteType);
    CHK_PRT_RET(
        backgroundLiteType != BACKGROUND_LITE_TYPE_TASK_EXCEPTION || index >= MAX_BACKGROUND_LITE_TYPE
            || !retryFlagInfo_.backgroundLiteStatus[index],
        HCCL_ERROR(
            "[AICPU][OpRetry][%s] invalid backgroundLiteType[%u] or status[%d]", __func__, index,
            index < MAX_BACKGROUND_LITE_TYPE ? retryFlagInfo_.backgroundLiteStatus[index] : -1),
        HCCL_E_INTERNAL);

    // 背景线程其他lite模块仍在查询CQ, 不能设置重执行
    if (retryFlagInfo_.refCnt != 1) {
        return HCCL_SUCCESS;
    }

    // refCnt==1, 说明仅有hcclCommTaskExceptionLite在操作RetryFlagInfo, 可以结束查询CQ并设置重执行
    retryFlagInfo_.refCnt = 0;
    retryFlagInfo_.backgroundLiteStatus[index] = false;
    retryFlagInfo_.flag = FLAG_RETRYING;
    isMarked = true;
    return HCCL_SUCCESS;
}

bool OpRetryLite::TryMarkRetrying()
{
    std::lock_guard<std::mutex> lock(retryFlagInfo_.lock);
    if (retryFlagInfo_.refCnt != 0) {
        return false;
    }
    // refCnt==0, 说明背景线程无组件在查询CQ, 可以设置重执行
    retryFlagInfo_.flag = FLAG_RETRYING;
    return true;
}

bool OpRetryLite::TryMarkNoNeedRetry()
{
    std::lock_guard<std::mutex> lock(retryFlagInfo_.lock);
    if (retryFlagInfo_.refCnt != 0) {
        return false;
    }
    // refCnt==0, 说明背景线程无组件在查询CQ, 可以设置无重执行
    retryFlagInfo_.flag = FLAG_NO_RETRY;
    return true;
}

std::string OpRetryLite::GetBackgroundLiteStatusStr() const
{
    std::lock_guard<std::mutex> lock(retryFlagInfo_.lock);

    // 注意: 只有超时报错才会调用此函数, 非性能热点
    constexpr const char* BACKGROUND_LITE_NAMES[MAX_BACKGROUND_LITE_TYPE]
        = {"TaskException", "RtsqPollCompletion", "StreamTaskMonitor"};
    std::string str;
    str.reserve(128);
    str += "refCnt[" + std::to_string(retryFlagInfo_.refCnt) + "]";
    for (u32 i = 0; i < MAX_BACKGROUND_LITE_TYPE; ++i) {
        if (retryFlagInfo_.backgroundLiteStatus[i]) {
            str += " ref[" + std::to_string(i) + "]=" + BACKGROUND_LITE_NAMES[i];
        }
    }
    return str;
}

} // namespace hccl
