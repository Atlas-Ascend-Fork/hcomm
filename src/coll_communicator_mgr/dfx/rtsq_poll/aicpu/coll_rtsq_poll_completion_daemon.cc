/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "coll_rtsq_poll_completion_daemon.h"
#include "comm_engine/thread/device/device_thread_pub.h"
#include "exception_util.h"
#include "log.h"
#include "stream_lite.h"

namespace hcomm {

CollRtsqPollCompletionDaemon& CollRtsqPollCompletionDaemon::GetInstance()
{
    static CollRtsqPollCompletionDaemon instance;
    return instance;
}

static void PollAllComms()
{
    std::shared_lock<std::shared_mutex> rwlock(CollCommAicpuMgr::GetInstance().GetMutex());

    std::vector<std::pair<std::string, CollCommAicpu*>> aicpuCommInfo;
    HcclResult ret = CollCommAicpuMgr::GetInstance().GetAllComms(aicpuCommInfo);
    if (ret != HCCL_SUCCESS) {
        HCCL_ERROR("[CollRtsqPoll][BackGround] GetAllComms failed, errNo[0x%016llx]", ret);
        return;
    }

    for (auto& commInfo : aicpuCommInfo) {
        CollCommAicpu* aicpuComm = commInfo.second;
        if (aicpuComm == nullptr) {
            continue;
        }
        HcclCommStatus status = aicpuComm->GetCommmStatus();
        if (status == HcclCommStatus::HCCL_COMM_STATUS_INVALID
            || status == HcclCommStatus::HCCL_COMM_STATUS_SUSPENDING) {
            continue;
        }

        // 如果使能重执行, 避免aicpu背景线程轮询CQ与host清流冲突;
        // 如果后续对SR/BSR支持重执行, 则需更细粒度控制 (只对当前通信域下故障BSR相关的streams跳过CQE轮询,
        // 避免遗漏其他CQE)
        hccl::OpRetryLite& opRetryLite = aicpuComm->GetOpRetryLite();
        bool isAcquired = false;
        if (aicpuComm->GetCommRetryEnable()) {
            ret = opRetryLite.AcquireRetryFlag(hccl::BACKGROUND_LITE_TYPE_RTSQ_POLL_COMPLETION, isAcquired);

            // 因枚举越界/backgroundLiteStatus已占用返回错误码, 不属于不可恢复错误, 打印error日志后继续等待下一轮处理
            if (UNLIKELY(ret != HCCL_SUCCESS)) {
                bool isReported = false;
                // 注意: IsRetryFlagErrorReported 的入参均为合法枚举常量, 一定不会因越界返回错误码;
                // 此处不处理返回值, 避免错误日志刷屏
                (void)(opRetryLite.IsRetryFlagErrorReported(
                    hccl::BACKGROUND_LITE_TYPE_RTSQ_POLL_COMPLETION, hccl::RETRY_FLAG_OP_TYPE_ACQUIRE, isReported));
                if (!isReported) {
                    HCCL_ERROR(
                        "[CollRtsqPoll][BackGround] AcquireRetryFlag failed, ret[%d], group[%s]", ret,
                        aicpuComm->GetIdentifier().c_str());
                    // 标记error日志已打印, 避免重复打印 (同上不处理返回值)
                    (void)(opRetryLite.SetRetryFlagErrorReported(
                        hccl::BACKGROUND_LITE_TYPE_RTSQ_POLL_COMPLETION, hccl::RETRY_FLAG_OP_TYPE_ACQUIRE, true));
                }
                continue;
            }

            // 因aicpu kernel正在重执行流程未获取retryFlag, 继续等待下一轮处理
            if (!isAcquired) {
                continue;
            }

            // 成功获取retryFlag后, 重置error日志打印状态 (同上不处理返回值)
            (void)(opRetryLite.SetRetryFlagErrorReported(
                hccl::BACKGROUND_LITE_TYPE_RTSQ_POLL_COMPLETION, hccl::RETRY_FLAG_OP_TYPE_ACQUIRE, false));
        }

        CommEngineResAicpuMgr* resMgr = aicpuComm->GetCommEngineResMgr();
        if (resMgr != nullptr) {
            std::shared_lock<std::shared_mutex> threadRwlock(resMgr->GetThreadMutex());
            const std::vector<ThreadHandle>& threads = resMgr->GetAllThread();
            for (auto thread : threads) {
                if (thread == 0) {
                    continue;
                }
                void* streamLitePtr = nullptr;
                if (HcommThreadGetStreamLite(thread, &streamLitePtr) != HCOMM_SUCCESS) {
                    continue;
                }
                Hccl::StreamLite* streamLite = static_cast<Hccl::StreamLite*>(streamLitePtr);
                if (streamLite == nullptr) {
                    continue;
                }
                Hccl::RtsqBase* rtsq = streamLite->GetRtsq();
                if (rtsq == nullptr) {
                    continue;
                }
                EXCEPTION_CATCH(rtsq->PollCompletion(), continue);
            }
        }

        // 注意: 如果不使能重执行, isAcquired一定是false
        if (isAcquired) {
            ret = opRetryLite.ReleaseRetryFlag(hccl::BACKGROUND_LITE_TYPE_RTSQ_POLL_COMPLETION);

            // 因refCnt不一致/枚举越界/backgroundLiteStatus已占用返回错误码, 不属于不可恢复错误,
            // 打印error日志后继续等待下一轮处理
            if (UNLIKELY(ret != HCCL_SUCCESS)) {
                bool isReported = false;
                // 注意: IsRetryFlagErrorReported 的入参均为合法枚举常量, 一定不会因越界返回错误码;
                // 此处不处理返回值, 避免错误日志刷屏
                (void)(opRetryLite.IsRetryFlagErrorReported(
                    hccl::BACKGROUND_LITE_TYPE_RTSQ_POLL_COMPLETION, hccl::RETRY_FLAG_OP_TYPE_RELEASE, isReported));
                if (!isReported) {
                    HCCL_ERROR(
                        "[CollRtsqPoll][BackGround] ReleaseRetryFlag failed, ret[%d], group[%s]", ret,
                        aicpuComm->GetIdentifier().c_str());
                    // 标记error日志已打印, 避免重复打印 (同上不处理返回值)
                    (void)(opRetryLite.SetRetryFlagErrorReported(
                        hccl::BACKGROUND_LITE_TYPE_RTSQ_POLL_COMPLETION, hccl::RETRY_FLAG_OP_TYPE_RELEASE, true));
                }
            } else {
                // 成功释放retryFlag后, 重置error日志打印状态 (同上不处理返回值)
                (void)(opRetryLite.SetRetryFlagErrorReported(
                    hccl::BACKGROUND_LITE_TYPE_RTSQ_POLL_COMPLETION, hccl::RETRY_FLAG_OP_TYPE_RELEASE, false));
            }
        }
    }
}

void CollRtsqPollCompletionDaemon::Call() { TRY_CATCH_PRINT_ERROR(PollAllComms()); }

} // namespace hcomm
