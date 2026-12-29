/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aicpu_opunfold_kernel.h"

#include <mutex>
#include <chrono>
#include <sched.h>
#include <thread>
#include <dlfcn.h>

#include "aicpu_op_retry_log_control.h"
#include "adapter_rts.h"
#include "common/cast_utils_pub.h"
#include "log.h"
#include "op_retry_common_def.h"
#include "aicpu_op_retry_aicpu_def.h"
#include "coll_comm_aicpu_mgr.h"
#include "hcclCommTaskExceptionLite.h"
#include "hcomm_primitives.h"
#include "hcomm_task_scheduler_error.h"
#include "ns_recovery_func_lite.h"
#include "thread.h"

using hcomm::HcclOpExecFSM;

namespace {

constexpr u64 NSEC_PER_SEC = 1000000000ULL;
constexpr u32 USEC_PER_MSEC = 1000U; // one millisecond

// WaitFinishWhileLoop 使用纳秒时间戳进行超时判断；该辅助函数必须在调用前可见。
inline u64 GetCurCpuTimestamp()
{
    struct timespec timestamp {
        0, 0
    };
    (void)clock_gettime(CLOCK_MONOTONIC_RAW, &timestamp);
    return static_cast<u64>((timestamp.tv_sec * NSEC_PER_SEC) + timestamp.tv_nsec);
}

} // namespace

// hcomm AICPU进程是否已加载过libscatter_aicpu_kernel.so
// 加载和符号解析全部完成后才置为 true，所有初始化调用共用此锁。
static std::mutex hcclDeviceSoLoadMutex;
static bool isHcclDeviceSoLoaded = false;
static void* gHcclDeviceBinHandle = nullptr;
// 注意: 假设传入的函数始终相同, 不会改变
static HcclResult (*gHcclUnfoldFunc)(void* opParam) = nullptr;

HcclResult LoadHcclDeviceSo(const char* soName)
{
    CHK_PTR_NULL(soName);

    // 获取二进制文件的库目录路径
    std::vector<std::string> libPathVec;
    char* ldLibPathEnvStr = std::getenv("LD_LIBRARY_PATH");
    if (ldLibPathEnvStr != nullptr) {
        // 注意: libPath应该包含:
        // (i) /usr/lib64/aicpu_kernels/0/aicpu_kernels_device/
        // (ii) /usr/lib64/aicpu_kernels/0/aicpu_kernels_device/sand_box/
        // (iii) /home/HwHiAiUser/hs/0/runtime/lib64/
        // (iv) /usr/lib64/device-compat/plugin/0/
        // (v) /usr/lib64/device-sw-plugin/0/device-sw-plugin/

        // 循环解析ldLibPath，将每个路径添加到libPathVec
        std::string tmpLibPath;
        std::stringstream ss(ldLibPathEnvStr);
        while (std::getline(ss, tmpLibPath, ':')) {
            libPathVec.push_back(tmpLibPath);
        }
    } else {
        libPathVec.push_back("/usr/lib64/aicpu_kernels/0/aicpu_kernels_device/");
        HCCL_WARNING("[AICPU][OpRetry][%s] ENV:LD_LIBRARY_PATH is not set", __func__);
    }

    // 循环打印libPathVec
    HCCL_INFO("[AICPU][OpRetry][%s] libPathVec size[%zu]", __func__, libPathVec.size());
    for (size_t i = 0; i < libPathVec.size(); i++) {
        HCCL_INFO("[AICPU][OpRetry][%s] libPathVec[%zu] = %s]", __func__, i, libPathVec[i].c_str());
    }

    // 循环尝试libPathVec, 直到找到libscatter_aicpu_kernel.so
    std::string hcclDeviceSoDirPath = "";
    for (size_t i = 0; i < libPathVec.size(); i++) {
        // 防止末尾无路径分隔符
        hcclDeviceSoDirPath = libPathVec[i]; // 重新赋值, 覆盖上一轮遗留路径
        if (!hcclDeviceSoDirPath.empty() && hcclDeviceSoDirPath.back() != '/') {
            hcclDeviceSoDirPath += '/';
        }

        // 拼接so文件路径
        hcclDeviceSoDirPath += std::string(soName);
        HCCL_INFO("[AICPU][OpRetry][%s] try dlopen hcclDeviceSoDirPath[%s]", __func__, hcclDeviceSoDirPath.c_str());

        // 加载so文件
        gHcclDeviceBinHandle = dlopen(hcclDeviceSoDirPath.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (gHcclDeviceBinHandle != nullptr) {
            HCCL_INFO(
                "[AICPU][OpRetry][%s] find hccl device so at hcclDeviceSoDirPath[%s]", __func__,
                hcclDeviceSoDirPath.c_str());
            break;
        } else {
            const char* dlError = dlerror(); // 写入OS维护的缓冲区, 读取即清除
            HCCL_WARNING(
                "[AICPU][OpRetry][%s] dlopen fail for path[%s], reason[%s]", __func__, hcclDeviceSoDirPath.c_str(),
                dlError == nullptr ? "unknown" : dlError);
        }
    }

    CHK_PRT_RET(
        gHcclDeviceBinHandle == nullptr, HCCL_ERROR("[AICPU][OpRetry][%s] dlopen fail for %s", __func__, soName),
        HCCL_E_INTERNAL);

    return HCCL_SUCCESS;
}

static constexpr u32 HCCL_AICPU_WAIT_HOST_BASE_TIME_MS = 200 * 1000;
u32 GetWaitStopExecCmdTimeout(const CollCommAicpu* collCommAicpu)
{
    u32 linkTimeoutMs = static_cast<u32>(collCommAicpu->GetLinkTimeout()) * TIME_S_TO_MS;
    return std::max(linkTimeoutMs, HCCL_AICPU_WAIT_HOST_BASE_TIME_MS);
}

HcclResult UpdateOpExecStatus(
    CollCommAicpu* collCommAicpu, HcclOpExecFSM& fsmState, const hcomm::HcclOpIdentifier& opId,
    hcomm::OpRetryKfcStatus state, hcomm::OpRetryKfcErrType& errorCode, uint32_t retryCnt)
{
    HCCL_INFO(
        "[AICPU][OpRetry][%s] fsmState %d, tag %s, index %u, state %d, errorCode %d, retryCnt %u.", __func__, fsmState,
        opId.tag, opId.index, state, errorCode, retryCnt);

    hccl::OpRetryLite& opRetryLite = collCommAicpu->GetOpRetryLite();

    // D2H状态必须携带当前算子的真实标识: SetKfcExecStatus按整结构体覆写, 写空opId会擦掉INIT阶段上报的标识
    HcclResult ret = opRetryLite.OpRetrySetStatus(state, errorCode, hcomm::KfcRetryInfo{opId, retryCnt});
    if (UNLIKELY(ret != HCCL_SUCCESS)) {
        HCCL_ERROR("[AICPU][OpRetry][%s] OpRetrySetStatus failed, ret:%u", __func__, ret);
        errorCode = hcomm::OpRetryKfcErrType::EXEC;
        fsmState = HcclOpExecFSM::HCCL_OP_EXEC_FSM_ERROR;
        return ret;
    }

    return ret;
}

HcclResult UpdateSuspendStatus(
    CollCommAicpu* collCommAicpu, HcclOpExecFSM& fsmState, hcomm::OpRetryKfcErrType& errorCode, uint32_t retryCnt,
    const hcomm::HcclOpIdentifier& executeOpId)
{
    // 如果已经接收到Ns快恢命令立刻退出
    if (collCommAicpu->GetNsRecoveryLitePtr()->IsNeedClean()) {
        HCCL_RUN_INFO("[AICPU][OpRetry][%s] hccl aicpu force stop and transition to Ns recovery", __func__);
        fsmState = HcclOpExecFSM::HCCL_OP_EXEC_FSM_STOP_LAUNCH;
    } else { // 重执行
        HCCL_RUN_INFO(
            "[AICPU][OpRetry][%s] hccl aicpu force stop for stop cmd or recoverable task exception, identify[%s]",
            __func__, collCommAicpu->GetIdentifier().c_str());

        hccl::OpRetryLite& opRetryLite = collCommAicpu->GetOpRetryLite();
        hccl::OpRetryFlag retryVal = opRetryLite.GetRetryFlag();
        if (retryVal == hccl::FLAG_RETRYING) { // 故障卡收到error CQE或者非故障卡收到STOP_LAUNCH命令
            errorCode = hcomm::OpRetryKfcErrType(hcomm::OpRetryKfcErrType::SDMA_UB);
        }

        CHK_RET(UpdateOpExecStatus(
            collCommAicpu, fsmState, executeOpId, hcomm::OpRetryKfcStatus::OPRETRY_STOP_LAUNCH, errorCode, retryCnt));
        fsmState = HcclOpExecFSM::HCCL_OP_EXEC_FSM_STOPPING;
    }
    return HCCL_SUCCESS;
}

HcclResult HcclOpExecFsmInitProcess(
    HcclCcKernelParam* opUnfoldParam, CollCommAicpu* collCommAicpu, HcclOpExecFSM& fsmState,
    hcomm::OpRetryKfcErrType& errorCode, hcomm::HcclOpIdentifier& executeOpId)
{
    // 1. 填充executeOpId，如果有需要的话从hccl拿取opparam相关信息，通过opUnfoldParam透传进来
    HcclResult calcRet = collCommAicpu->CalcRetryableOpExecIndex(opUnfoldParam, executeOpId.index);
    if (UNLIKELY(calcRet != HCCL_SUCCESS)) {
        HCCL_ERROR("[HcclOpExecFsmInitProcess] CalcRetryableOpExecIndex failed, ret[%d]", calcRet);
        errorCode = hcomm::OpRetryKfcErrType::INNER;
        fsmState = HcclOpExecFSM::HCCL_OP_EXEC_FSM_ERROR;
        return calcRet;
    }
    s32 ret = memset_s(executeOpId.tag, sizeof(executeOpId.tag), 0, sizeof(executeOpId.tag));
    if (UNLIKELY(ret != EOK)) {
        HCCL_ERROR("[HcclOpExecFsmInitProcess] memset_s failed, ret[%d]", ret);
        errorCode = hcomm::OpRetryKfcErrType::INNER;
        fsmState = HcclOpExecFSM::HCCL_OP_EXEC_FSM_ERROR;
        return HCCL_E_INTERNAL;
    }
    ret = memcpy_s(executeOpId.tag, sizeof(executeOpId.tag), opUnfoldParam->tag, sizeof(opUnfoldParam->tag));
    if (UNLIKELY(ret != EOK)) {
        HCCL_ERROR("[HcclOpExecFsmInitProcess] memcpy_s failed, ret[%d]", ret);
        errorCode = hcomm::OpRetryKfcErrType::INNER;
        fsmState = HcclOpExecFSM::HCCL_OP_EXEC_FSM_ERROR;
        return HCCL_E_INTERNAL;
    }
    // A3时这个值一直为~0u，这里将其赋值为真实streamID
    executeOpId.streamId = opUnfoldParam->streamId;
    executeOpId.opType = opUnfoldParam->cmdType;
    if (opUnfoldParam->cmdType == HcclCMDType::HCCL_CMD_SEND) {
        executeOpId.isSendRecv = true;
        executeOpId.dstRank = opUnfoldParam->sendRecvRemoteRank;
        executeOpId.srcRank = opUnfoldParam->userRank;
    } else if (opUnfoldParam->cmdType == HcclCMDType::HCCL_CMD_RECEIVE) {
        executeOpId.isSendRecv = true;
        executeOpId.dstRank = opUnfoldParam->userRank;
        executeOpId.srcRank = opUnfoldParam->sendRecvRemoteRank;
    }
    if (collCommAicpu->GetOpRetryLite().GetRecoveryStatus() != hccl::RECOVERY_STATUS_DEFAULT) {
        HCCL_WARNING(
            "[AICPU][OpRetry][%s] transition INIT -> STOP_LAUNCH, tag[%s], index[%u].", __func__,
            ReinterpretAs<const char*>(executeOpId.tag), executeOpId.index);
        fsmState = HcclOpExecFSM::HCCL_OP_EXEC_FSM_STOP_LAUNCH;
        return HCCL_SUCCESS;
    }

    hccl::OpRetryLite& opRetryLite = collCommAicpu->GetOpRetryLite();
    const hcomm::KfcRetryInfo initRetryInfo{executeOpId, 0};
    HcclResult initRet = opRetryLite.OpRetrySetStatus(
        hcomm::OpRetryKfcStatus::OPRETRY_RUNNING, hcomm::OpRetryKfcErrType::NONE, initRetryInfo);
    if (UNLIKELY(initRet != HCCL_SUCCESS)) {
        HCCL_ERROR(
            "[AICPU][OpRetry][%s] OpRetrySetStatus failed, "
            "ret[%u], tag[%s], index[%u], transition INIT -> ERROR.",
            __func__, initRet, ReinterpretAs<const char*>(executeOpId.tag), executeOpId.index);
        errorCode = hcomm::OpRetryKfcErrType::EXEC;
        fsmState = HcclOpExecFSM::HCCL_OP_EXEC_FSM_ERROR;
        return initRet;
    }

    fsmState = HcclOpExecFSM::HCCL_OP_EXEC_FSM_LAUNCH;
    HCCL_INFO(
        "[AICPU][OpRetry][%s] success, tag[%s], index[%u], retryCount[%u], transition INIT -> LAUNCH.", __func__,
        ReinterpretAs<const char*>(executeOpId.tag), executeOpId.index, initRetryInfo.retryCount);
    return HCCL_SUCCESS;
}

HcclResult QuerySqStatusByHeadOrTail(ThreadHandle mainThreadHandle, bool head, uint32_t& sqePos)
{
    void* streamLitePtr = nullptr;
    CHK_RET(static_cast<HcclResult>(HcommThreadGetStreamLite(mainThreadHandle, &streamLitePtr)));
    Hccl::StreamLite* streamLite = static_cast<Hccl::StreamLite*>(streamLitePtr);
    CHK_PTR_NULL(streamLite);
    auto* rtsq = streamLite->GetRtsq();
    CHK_PTR_NULL(rtsq);

    if (head) {
        sqePos = rtsq->QuerySqHead();
    } else {
        sqePos = rtsq->QuerySqTail();
    }
    return HCCL_SUCCESS;
}

HcclResult QuerySqDepth(ThreadHandle mainThreadHandle, uint32_t& sqDepth)
{
    void* streamLitePtr = nullptr;
    CHK_RET(static_cast<HcclResult>(HcommThreadGetStreamLite(mainThreadHandle, &streamLitePtr)));
    Hccl::StreamLite* streamLite = static_cast<Hccl::StreamLite*>(streamLitePtr);
    CHK_PTR_NULL(streamLite);
    auto* rtsq = streamLite->GetRtsq();
    CHK_PTR_NULL(rtsq);

    sqDepth = rtsq->GetSqDepth();
    return HCCL_SUCCESS;
}

HcclResult QueryCqeStatus(ThreadHandle mainThreadHandle, uint32_t& status)
{
    void* streamLitePtr = nullptr;
    CHK_RET(static_cast<HcclResult>(HcommThreadGetStreamLite(mainThreadHandle, &streamLitePtr)));
    Hccl::StreamLite* streamLite = static_cast<Hccl::StreamLite*>(streamLitePtr);
    CHK_PTR_NULL(streamLite);
    auto* rtsq = streamLite->GetRtsq();
    CHK_PTR_NULL(rtsq);

    status = rtsq->QueryCqeStatus();
    return HCCL_SUCCESS;
}

HcclResult HcclOpExecFsmLaunchProcess(
    HcclCcKernelParam* opUnfoldParam, CollCommAicpu* collCommAicpu, HcclOpExecFSM& fsmState,
    hcomm::OpRetryKfcErrType& errorCode, uint32_t& beginSqePos, uint32_t& endSqePos, uint32_t retryCnt,
    hcomm::HcclOpIdentifier& executeOpId)
{
    HCCL_DEBUG(
        "[AICPU][OpRetry][%s] hccl aicpu start launch task: "
        "tag[%s], index[%u], retryCount[%u].",
        __func__, ReinterpretAs<const char*>(executeOpId.tag), executeOpId.index, retryCnt);

    // 记录任务下发前SQ尾部位置, 用于重执行时判断该task是否已执行
    HcclResult queryRet = QuerySqStatusByHeadOrTail(opUnfoldParam->aicpuMainThread, false, beginSqePos);
    if (UNLIKELY(queryRet != HCCL_SUCCESS)) {
        // 注意: 当前尚未获取recovery status, 无需ResetRecoveryStatus
        HCCL_ERROR("[OpRetry][AICPU][HcclOpExecFsmLaunchProcess] QuerySqStatusByHeadOrTail failed, ret:%u", queryRet);
        errorCode = hcomm::OpRetryKfcErrType::INNER;
        fsmState = HcclOpExecFSM::HCCL_OP_EXEC_FSM_ERROR;
        return queryRet;
    }

    hccl::OpRetryLite& opRetryLite = collCommAicpu->GetOpRetryLite();

    // 标记为正在执行算子重执行
    hccl::RecoveryStatus oldStatus = hccl::RecoveryStatus::RECOVERY_STATUS_DEFAULT;
    if (UNLIKELY(
            !collCommAicpu->GetOpRetryLite().RecoveryStatusCheck0AndSet(hccl::RECOVERY_STATUS_OP_RETRY, oldStatus))) {
        HCCL_WARNING(
            "[AICPU][OpRetry][%s] cannot get recovery status, oldStatus[%d]; "
            "hccl aicpu force stop in launch loop, transition LAUNCH -> STOP_LAUNCH.",
            __func__, oldStatus);
        fsmState = HcclOpExecFSM::HCCL_OP_EXEC_FSM_STOP_LAUNCH;
        return HCCL_SUCCESS;
    }

    // 执行hccl提供的算子展开函数
    HcclResult ret = static_cast<HcclResult>(gHcclUnfoldFunc(ReinterpretAs<void*>(opUnfoldParam->opParamData)));

    // 如果已经接收到Ns快恢命令立刻退出
    // 注意: 由于aicpu kernel当前持有recoveryStatus_ = RECOVERY_STATUS_OP_RETRY, ns快恢只能设置needClean flag,
    //     通信域状态一定不会设置为suspending
    if (UNLIKELY(collCommAicpu->GetNsRecoveryLitePtr()->IsNeedClean())) {
        HCCL_INFO("[AICPU][OpRetry][%s] hccl aicpu force stop and transition to Ns recovery", __func__);
        collCommAicpu->GetOpRetryLite().ResetRecoveryStatus();
        fsmState = HcclOpExecFSM::HCCL_OP_EXEC_FSM_STOP_LAUNCH;
        return HCCL_SUCCESS;
    }

    // 记录任务下发后SQ尾部位置, 与beginSqePos构成当前算子的SQE区间
    queryRet = QuerySqStatusByHeadOrTail(opUnfoldParam->aicpuMainThread, false, endSqePos);
    // 注意: 不需要循环读取, 留到WaitEnd FSM中循环处理
    hccl::OpRetryFlag retryVal = opRetryLite.GetRetryFlag();
    if (UNLIKELY(ret == HCCL_SUCCESS && queryRet == HCCL_SUCCESS && retryVal == hccl::FLAG_RETRYING)) {
        errorCode = hcomm::OpRetryKfcErrType(hcomm::OpRetryKfcErrType::SDMA_UB);
        ret = UpdateOpExecStatus(
            collCommAicpu, fsmState, executeOpId, hcomm::OpRetryKfcStatus::OPRETRY_STOP_LAUNCH, errorCode, retryCnt);
        if (ret == HCCL_SUCCESS) {
            fsmState = HcclOpExecFSM::HCCL_OP_EXEC_FSM_STOPPING;
        }
    } else if (LIKELY(ret == HCCL_SUCCESS && queryRet == HCCL_SUCCESS)) {
        // 下发成功, 并且没有检测到异常cq或中断命令
        fsmState = HcclOpExecFSM::HCCL_OP_EXEC_FSM_WAIT_END;
    } else {
        HCCL_ERROR("[AICPU][OpRetry][%s] gHcclUnfoldFunc failed, ret:%u, queryRet: %u", __func__, ret, queryRet);
        errorCode = hcomm::OpRetryKfcErrType::INNER;
        fsmState = HcclOpExecFSM::HCCL_OP_EXEC_FSM_ERROR;
    }
    collCommAicpu->GetOpRetryLite().ResetRecoveryStatus();
    if (ret != HCCL_SUCCESS) {
        return ret;
    } else if (queryRet != HCCL_SUCCESS) {
        return queryRet;
    } else {
        return HCCL_SUCCESS;
    }
}

static HcclResult CheckOpExecStatus(HcclCcKernelParam* opUnfoldParam, CollCommAicpu* collCommAicpu)
{
    CHK_PTR_NULL(opUnfoldParam);
    CHK_PTR_NULL(collCommAicpu);
    hccl::OpRetryLite& opRetryLite = collCommAicpu->GetOpRetryLite();
    hccl::NsRecoveryLitePtr nsRecoveryLite = collCommAicpu->GetNsRecoveryLitePtr();
    CHK_SMART_PTR_NULL(nsRecoveryLite);

    hccl::OpRetryFlag retryVal = opRetryLite.GetRetryFlag();
    HcclCommStatus curCommStatus = collCommAicpu->GetCommmStatus();

    // 注意: 由于aicpu kernel当前处于重执行流程持有recoveryStatus_ = RECOVERY_STATUS_OP_RETRY,
    // 所以背景线程ns快恢模块一定无法设置commStatus为suspending状态, 只需要检验needClean flag即可
    const bool nsRecovery = collCommAicpu->GetNsRecoveryLitePtr()->IsNeedClean();

    // A5通过通信域状态、NeedRetry标记和retry开关识别可重执行的ERROR CQE。
    if (UNLIKELY(retryVal == hccl::FLAG_RETRYING)) { // 重执行: 故障卡收到error CQE
        HCCL_RUN_INFO(
            "[AICPU][OpRetry][%s] wait interrupted by error CQE for opretry, group[%s], tag[%s]", __func__,
            collCommAicpu->GetIdentifier().c_str(), opUnfoldParam->tag);
        return HCCL_E_SUSPENDING;
    } else if (UNLIKELY(nsRecovery)) { // ns快恢
        // ns快恢场景下, 由于aicpu kernel持有recoveryStatus_ = RECOVERY_STATUS_OP_RETRY,
        // nsRecoveryFuncLite尚未设置通信域状态, 一定不是suspending
        CHK_PRT_RET(
            curCommStatus == HcclCommStatus::HCCL_COMM_STATUS_SUSPENDING,
            HCCL_ERROR(
                "[AICPU][OpRetry][%s] invalid commStatus[%u] for nsRecoveryFlag[%d]", __func__, curCommStatus,
                nsRecovery),
            HCCL_E_INTERNAL);

        // NS_STOP_LAUNCH由NsRecovery后台线程转换为NsRecoveryFlag，不依赖retry开关。
        HCCL_RUN_INFO(
            "[AICPU][OpRetry][%s] wait interrupted by NS recovery, group[%s], tag[%s]", __func__,
            collCommAicpu->GetIdentifier().c_str(), opUnfoldParam->tag);
        return HCCL_E_SUSPENDING;
    } else if (curCommStatus == HcclCommStatus::HCCL_COMM_STATUS_INVALID) {
        HCCL_ERROR("[AICPU][OpRetry][%s] hccl aicpu stop wait finish, for recv destroy comm cmd", __func__);
        return HCCL_E_INTERNAL;
    }

    hcomm::OpRetryKfcCommand cmd = hcomm::OpRetryKfcCommand::NONE;
    HcclChannelUrmaRes* channelInfo = nullptr;
    CHK_RET(opRetryLite.OpRetryGetCmd(cmd, &channelInfo));
    if (cmd == hcomm::OpRetryKfcCommand::OPRETRY_STOP_LAUNCH) { // 重执行: 非故障卡收到STOP_LAUNCH命令
        // 注意: 如果进入WaitEnd, 说明展开过程中未感知到error CQE或者stop launch命令, 此时opRetry flag还是false;
        // 这里必须设置为true才能正常执行后续重执行流程
        const auto startTime = std::chrono::steady_clock::now();
        while (!opRetryLite.TryMarkRetrying()) {
            if (UNLIKELY(
                    std::chrono::steady_clock::now() - startTime
                    >= std::chrono::milliseconds(hccl::OpRetryLite::RETRY_STATE_WAIT_TIMEOUT_MS))) {
                HCCL_ERROR(
                    "[AICPU][OpRetry][%s] wait background query timeout[%u ms], retryFlag[%u], group[%s]; "
                    "background exec status: %s",
                    __func__, hccl::OpRetryLite::RETRY_STATE_WAIT_TIMEOUT_MS, opRetryLite.GetRetryFlag(),
                    collCommAicpu->GetIdentifier().c_str(), opRetryLite.GetBackgroundLiteStatusStr().c_str());
                return HCCL_E_TIMEOUT;
            }
            // 注意: 这里不要yield让核, 避免性能开销
        }
        HCCL_RUN_INFO(
            "[AICPU][OpRetry][%s] hccl aicpu stop wait finish, for recv stop launch cmd, identify[%s]", __func__,
            collCommAicpu->GetIdentifier().c_str());
        return HCCL_E_SUSPENDING;
    } else if (cmd == hcomm::OpRetryKfcCommand::OPRETRY_EXIT) {
        HCCL_ERROR(
            "[AICPU][OpRetry][%s] hccl aicpu stop wait finish, for recv exit cmd, identify[%s]", __func__,
            collCommAicpu->GetIdentifier().c_str());
        return HCCL_E_INTERNAL;
    }

    return HCCL_SUCCESS;
}

HcclResult
WaitFinishWhileLoop(HcclCcKernelParam* opUnfoldParam, CollCommAicpu* collCommAicpu, const uint32_t& beginSqePos)
{
    // 注意: A3 aicpu_communicator.cc中WaitFinishWhileLoop调用的profiling函数ReportHcclTaskInfo/ClearLocalBuff,
    // 在A5中与A3 ReportHcclOpInfo (End FSM中调用) 合并为HcommProfilingReportDeviceOp, 已在hccl kernel_launch.cc中调用,
    // 此处无需重复调用
    CHK_PTR_NULL(opUnfoldParam);
    CHK_PTR_NULL(collCommAicpu);

    // A3下MC2算子也会跳过等待；A5没有对应的MC2重执行逻辑，这里不能按MC2场景跳过。
    // A5仅在retry未开启时跳过SQ任务等待，但是当前不开重执行不会进入新流程

    const u32 devId = collCommAicpu->GetDevId();
    const u32 timeoutSec = opUnfoldParam->retryWaitTimeout;
    const u64 startTime = GetCurCpuTimestamp();
    u64 lastPrintTime = startTime;
    // 与src/base_comm/primitives/api_c_adpt/aicpu_ts_primitives_c_adpt.cc中的HcommThreadJoin函数保持一致。
    const uint64_t kPrintSqInterval = 30U;
    uint32_t sqHead = 0;
    uint32_t sqTail = 0;

    CHK_RET(QuerySqStatusByHeadOrTail(opUnfoldParam->aicpuMainThread, false, sqTail));
    CHK_RET(QuerySqStatusByHeadOrTail(opUnfoldParam->aicpuMainThread, true, sqHead));

    while (sqHead != sqTail) {
        HcclResult ret = CheckOpExecStatus(opUnfoldParam, collCommAicpu);

        // 返回错误码代表触发重执行 (error CQE / stop launch命令) / 重执行失败 (exit命令) / 感知到ns快恢;
        // 参考A3 aicpu_communicator.cc中的WaitFinishWhileLoop, 以RunInfo打印日志后, 返回错误码退出当前函数;
        // 注意: 后续错误码由外层HcclOpExecFsmWaitEndProcess处理, 重执行进stopping FSM及后续重执行流程,
        //     ns快恢进NsStopLaunch FSM退出kernel, 其他错误进Error FSM退出kernel
        CHK_PRT_RET(
            ret != HCCL_SUCCESS,
            HCCL_RUN_INFO("[AICPU][OpRetry][%s] CheckOpExecStatus exception, ret[%u]", __func__, ret), ret);

        CHK_RET(QuerySqStatusByHeadOrTail(opUnfoldParam->aicpuMainThread, true, sqHead));

        const u64 currentTime = GetCurCpuTimestamp();
        if (currentTime - lastPrintTime >= NSEC_PER_SEC * kPrintSqInterval) {
            lastPrintTime = currentTime;
            HCCL_RUN_INFO(
                "[AICPU][OpRetry][%s] Current state. devId:%u, head:%u, tail:%u, "
                "beginSqePos[%u] group[%s] tag[%s]",
                __func__, devId, sqHead, sqTail, beginSqePos, collCommAicpu->GetIdentifier().c_str(),
                opUnfoldParam->tag);
        }

        if (timeoutSec != 0 && currentTime - startTime > static_cast<u64>(NSEC_PER_SEC) * timeoutSec) {
            // 复用通信域已有的超时处理，打印当前通信域及其它通信域的TaskException。
            uint32_t cqeStatus = 0U;
            HcclResult queryRet = QueryCqeStatus(opUnfoldParam->aicpuMainThread, cqeStatus);
            CHK_PRT_RET(
                queryRet != HCCL_SUCCESS,
                HCCL_ERROR("[AICPU][OpRetry][%s] QueryCqeStatus failed. ret = %u", __func__, queryRet), queryRet);
            HCCL_ERROR(
                "[AICPU][OpRetry][%s] task timeout, devId:%u, head:%u, tail:%u, "
                "timeout:%us, group[%s], tag[%s]",
                __func__, devId, sqHead, sqTail, timeoutSec, collCommAicpu->GetIdentifier().c_str(),
                opUnfoldParam->tag);
            return HCCL_E_TIMEOUT;
        }
    }

    return HCCL_SUCCESS;
}

HcclResult HcclOpExecFsmWaitEndProcess(
    HcclCcKernelParam* opUnfoldParam, CollCommAicpu* collCommAicpu, HcclOpExecFSM& fsmState,
    hcomm::OpRetryKfcErrType& errorCode, uint32_t retryCnt, const uint32_t& beginSqePos,
    hcomm::HcclOpIdentifier& executeOpId)
{
    HCCL_DEBUG(
        "[AICPU][OpRetry][%s] hccl aicpu wait task finish: tag[%s], index[%u], retryCount[%u].", __func__,
        ReinterpretAs<const char*>(executeOpId.tag), executeOpId.index, retryCnt);

    // 标记为正在执行算子重执行
    hccl::RecoveryStatus oldStatus = hccl::RecoveryStatus::RECOVERY_STATUS_DEFAULT;
    if (!collCommAicpu->GetOpRetryLite().RecoveryStatusCheck0AndSet(hccl::RECOVERY_STATUS_OP_RETRY, oldStatus)) {
        HCCL_WARNING(
            "[AICPU][OpRetry][%s] cannot get recovery status, oldStatus[%d]; "
            "hccl aicpu force stop in launch loop, transition WaitEnd -> STOP_LAUNCH.",
            __func__, oldStatus);
        fsmState = HcclOpExecFSM::HCCL_OP_EXEC_FSM_STOP_LAUNCH;
        return HCCL_SUCCESS;
    }
    HcclResult ret = WaitFinishWhileLoop(opUnfoldParam, collCommAicpu, beginSqePos);
    if (ret == HCCL_SUCCESS) {
        HCCL_DEBUG("[AICPU][OpRetry][%s] hccl aicpu exec complete.", __func__);
        fsmState = HcclOpExecFSM::HCCL_OP_EXEC_FSM_END;
    } else if (ret == HCCL_E_SUSPENDING) { // 重执行或ns快恢
        HCCL_RUN_INFO("[AICPU][OpRetry][%s] hccl aicpu force stop in wait end, retryCnt[%u]", __func__, retryCnt);
        HcclResult updateSuspendRet = UpdateSuspendStatus(collCommAicpu, fsmState, errorCode, retryCnt, executeOpId);
        if (UNLIKELY(updateSuspendRet != HCCL_SUCCESS)) {
            ret = updateSuspendRet;
        }
    } else {
        HCCL_ERROR(
            "[AICPU][OpRetry][%s] WaitTaskFinish failed, ret:%u, identifier[%s]", __func__, ret,
            collCommAicpu->GetIdentifier().c_str());
        errorCode = hcomm::OpRetryKfcErrType::EXEC;
        fsmState = HcclOpExecFSM::HCCL_OP_EXEC_FSM_ERROR;
    }
    collCommAicpu->GetOpRetryLite().ResetRecoveryStatus();
    return ret;
}

HcclResult SendTaskExceptionByMBox(CollCommAicpu* collCommAicpu)
{
    hccl::HcclCommDfxLite* hcclCommDfxLite = collCommAicpu->GetHcclCommDfxLite();
    CHK_PTR_NULL(hcclCommDfxLite);
    // 由于流上notifID均相同，所以直接读取最新信息
    const Hccl::DfxDfxOpInfo* curDfxOpInfo
        = static_cast<const Hccl::DfxDfxOpInfo*>(hcclCommDfxLite->GetLatestDfxOpInfo());
    CHK_PTR_NULL(curDfxOpInfo);
    u32 notifyId = curDfxOpInfo->cpuWaitAicpuNotifyId;
    rtLogicCqReport_t exceptionInfo{};
    exceptionInfo.errorCode = TS_ERROR_AICPU_HCCL_OP_RETRY_FAILED;
    HCCL_INFO("[AICPU][OpRetry][%s] send task exception by mbox with errorCode[%u]", __func__, exceptionInfo.errorCode);
    CHK_RET(hcomm::HcclCommTaskExceptionLite::GetInstance().SendTaskExceptionByMBox(notifyId, 0, exceptionInfo));
    return HCCL_SUCCESS;
}

HcclResult HcclOpExecFsmStoppingProcess(
    CollCommAicpu* collCommAicpu, HcclOpExecFSM& fsmState, hcomm::OpRetryKfcErrType& errorCode, uint32_t retryCnt,
    hcomm::HcclOpIdentifier& executeOpId)
{
    HCCL_DEBUG(
        "[AICPU][OpRetry][%s] hccl aicpu stopping: tag[%s], index[%u], retryCount[%u].", __func__,
        ReinterpretAs<const char*>(executeOpId.tag), executeOpId.index, retryCnt);

    // 如果已经接收到Ns快恢命令立刻退出
    // 注意: 此时还没有占用RecoveryStatus, 无需reset
    if (UNLIKELY(collCommAicpu->GetNsRecoveryLitePtr()->IsNeedClean())) {
        HCCL_INFO("[AICPU][OpRetry][%s] hccl aicpu force stop and transition to Ns recovery", __func__);
        fsmState = HcclOpExecFSM::HCCL_OP_EXEC_FSM_STOP_LAUNCH;
        return HCCL_SUCCESS;
    }

    // 标记为正在执行算子重执行
    hccl::RecoveryStatus oldStatus = hccl::RecoveryStatus::RECOVERY_STATUS_DEFAULT;
    if (!collCommAicpu->GetOpRetryLite().RecoveryStatusCheck0AndSet(hccl::RECOVERY_STATUS_OP_RETRY, oldStatus)) {
        HCCL_WARNING(
            "[AICPU][OpRetry][%s] cannot get recovery status, oldStatus[%d]; "
            "hccl aicpu force stop in launch loop, transition Stopping -> STOP_LAUNCH.",
            __func__, oldStatus);
        fsmState = HcclOpExecFSM::HCCL_OP_EXEC_FSM_STOP_LAUNCH;
        return HCCL_SUCCESS;
    }

    hccl::OpRetryLite& opRetryLite = collCommAicpu->GetOpRetryLite();
    hcomm::OpRetryKfcCommand cmd = hcomm::OpRetryKfcCommand::NONE;
    HcclChannelUrmaRes* channelInfo = nullptr;
    HcclResult ret = opRetryLite.OpRetryGetCmd(cmd, &channelInfo);
    if (UNLIKELY(ret != HCCL_SUCCESS)) {
        HCCL_ERROR("[AICPU][OpRetry][%s] GetOpExecCtrlCmd failed, ret:%u", __func__, ret);
        errorCode = hcomm::OpRetryKfcErrType::EXEC;
        fsmState = HcclOpExecFSM::HCCL_OP_EXEC_FSM_ERROR;
        collCommAicpu->GetOpRetryLite().ResetRecoveryStatus();
        return ret;
    }
    if (cmd == hcomm::OpRetryKfcCommand::OPRETRY_EXIT) {
        HCCL_RUN_INFO("[AICPU][OpRetry][%s] hccl aicpu exec fsm stop by exit cmd.", __func__);
        errorCode = hcomm::OpRetryKfcErrType::EXIT;
        fsmState = HcclOpExecFSM::HCCL_OP_EXEC_FSM_ERROR;
        collCommAicpu->GetOpRetryLite().ResetRecoveryStatus();
    } else if (cmd == hcomm::OpRetryKfcCommand::OPRETRY_STOP_EXEC) {
        HCCL_RUN_INFO("[AICPU][OpRetry][%s] hccl aicpu get stop exec cmd.", __func__);
        fsmState = HcclOpExecFSM::HCCL_OP_EXEC_FSM_STOPPED;
        collCommAicpu->GetOpRetryLite().ResetRecoveryStatus();
    } else if (
        (cmd == hcomm::OpRetryKfcCommand::NONE) || (cmd == hcomm::OpRetryKfcCommand::OPRETRY_RETRY)
        || (cmd == hcomm::OpRetryKfcCommand::OPRETRY_STOP_LAUNCH)) {
        HCCL_DEBUG("[AICPU][OpRetry][%s] hccl aicpu wait for stop exec cmd.", __func__);
        collCommAicpu->GetOpRetryLite().ResetRecoveryStatus();
        // do nothing
    } else if (cmd == hcomm::OpRetryKfcCommand::OPRETRY_REPORT_RETRY_ERR) {
        HCCL_ERROR("[AICPU][OpRetry][%s] hccl aicpu can not retry err cmd[%d]", __func__, static_cast<int>(cmd));
        // 防止下一行直接报错返回，提前重置状态
        collCommAicpu->GetOpRetryLite().ResetRecoveryStatus();
        CHK_PRT(SendTaskExceptionByMBox(collCommAicpu));
        errorCode = hcomm::OpRetryKfcErrType::EXIT;
        fsmState = HcclOpExecFSM::HCCL_OP_EXEC_FSM_ERROR;
        return HCCL_E_OPRETRY_FAIL;
    } else {
        HCCL_ERROR(
            "[AICPU][OpRetry][%s] GetOpExecCtrlCmd failed, invalid cmd[%u]", __func__, static_cast<uint32_t>(cmd));
        errorCode = hcomm::OpRetryKfcErrType::EXEC;
        fsmState = HcclOpExecFSM::HCCL_OP_EXEC_FSM_ERROR;
        collCommAicpu->GetOpRetryLite().ResetRecoveryStatus();
    }
    return HCCL_SUCCESS;
}

HcclResult HcclOpExecFsmStoppedProcess(
    HcclOpExecFSM& fsmState, hcomm::OpRetryKfcErrType& errorCode, uint32_t retryCnt, CollCommAicpu* collCommAicpu,
    ThreadHandle aicpuMainThread, uint32_t beginSqePos, uint32_t endSqePos, hcomm::HcclOpIdentifier& executeOpId)
{
    HCCL_DEBUG(
        "[AICPU][OpRetry][%s] hccl aicpu stop exec: tag[%s], index[%u], retryCount[%u].", __func__,
        ReinterpretAs<const char*>(executeOpId.tag), executeOpId.index, retryCnt);

    // 标记为正在执行算子重执行
    hccl::RecoveryStatus oldStatus = hccl::RecoveryStatus::RECOVERY_STATUS_DEFAULT;
    if (!collCommAicpu->GetOpRetryLite().RecoveryStatusCheck0AndSet(hccl::RECOVERY_STATUS_OP_RETRY, oldStatus)) {
        HCCL_WARNING(
            "[AICPU][OpRetry][%s] cannot get recovery status, oldStatus[%d]; "
            "hccl aicpu force stop in launch loop, transition Stopped -> STOP_LAUNCH.",
            __func__, oldStatus);
        fsmState = HcclOpExecFSM::HCCL_OP_EXEC_FSM_STOP_LAUNCH;
        return HCCL_SUCCESS;
    }

    hccl::OpRetryLite& opRetryLite = collCommAicpu->GetOpRetryLite();
    hcomm::OpRetryKfcCommand cmd = hcomm::OpRetryKfcCommand::NONE;
    HcclChannelUrmaRes* channelInfo = nullptr;
    HcclResult ret = opRetryLite.OpRetryGetCmd(cmd, &channelInfo);
    if (ret != HCCL_SUCCESS) {
        HCCL_ERROR("[AICPU][OpRetry][%s] GetOpExecCtrlCmd failed, ret:%u", __func__, ret);
        errorCode = hcomm::OpRetryKfcErrType::EXEC;
        fsmState = HcclOpExecFSM::HCCL_OP_EXEC_FSM_ERROR;
        collCommAicpu->GetOpRetryLite().ResetRecoveryStatus();
        return ret;
    }

    if (cmd == hcomm::OpRetryKfcCommand::OPRETRY_EXIT) {
        HCCL_ERROR("[AICPU][OpRetry][%s] hccl aicpu exec fsm stop by exit cmd.", __func__);
        errorCode = hcomm::OpRetryKfcErrType::EXIT;
        fsmState = HcclOpExecFSM::HCCL_OP_EXEC_FSM_ERROR;
        collCommAicpu->GetOpRetryLite().ResetRecoveryStatus();
        return HCCL_SUCCESS;
    } else if (cmd == hcomm::OpRetryKfcCommand::OPRETRY_REPORT_RETRY_ERR) {
        HCCL_ERROR("[AICPU][OpRetry][%s] hccl aicpu can not retry err cmd[%d]", __func__, static_cast<int>(cmd));
        // 防止下一行直接报错返回，提前重置状态
        collCommAicpu->GetOpRetryLite().ResetRecoveryStatus();
        CHK_PRT(SendTaskExceptionByMBox(collCommAicpu));
        errorCode = hcomm::OpRetryKfcErrType::EXIT;
        fsmState = HcclOpExecFSM::HCCL_OP_EXEC_FSM_ERROR;
        return HCCL_E_OPRETRY_FAIL;
    }

    // 查询最新sqHead (执行进度)
    uint32_t sqHead = 0xFFFFFFFF;
    ret = QuerySqStatusByHeadOrTail(aicpuMainThread, true, sqHead);
    if (UNLIKELY(ret != HCCL_SUCCESS)) {
        HCCL_ERROR("[AICPU][OpRetry][%s] QuerySqStatusByHeadOrTail failed, ret:%u", __func__, ret);
        errorCode = hcomm::OpRetryKfcErrType::INNER;
        fsmState = HcclOpExecFSM::HCCL_OP_EXEC_FSM_ERROR;
        collCommAicpu->GetOpRetryLite().ResetRecoveryStatus();
        return ret;
    }

    // 查询sqDepth
    uint32_t sqDepth = 0;
    ret = QuerySqDepth(aicpuMainThread, sqDepth);
    if (UNLIKELY(ret != HCCL_SUCCESS)) {
        HCCL_ERROR("[AICPU][OpRetry][%s] QuerySqDepth failed, ret:%u", __func__, ret);
        errorCode = hcomm::OpRetryKfcErrType::INNER;
        fsmState = HcclOpExecFSM::HCCL_OP_EXEC_FSM_ERROR;
        collCommAicpu->GetOpRetryLite().ResetRecoveryStatus();
        return ret;
    }

    // 校验SQ相关信息合法性
    if (UNLIKELY(sqDepth == 0 || sqHead >= sqDepth || beginSqePos >= sqDepth || endSqePos >= sqDepth)) {
        HCCL_ERROR(
            "[AICPU][OpRetry][%s] invalid sq position. params: sqHead %u, beginSqePos %u, endSqePos %u, sqDepth %u",
            __func__, sqHead, beginSqePos, endSqePos, sqDepth);
        errorCode = hcomm::OpRetryKfcErrType::INNER;
        fsmState = HcclOpExecFSM::HCCL_OP_EXEC_FSM_ERROR;
        collCommAicpu->GetOpRetryLite().ResetRecoveryStatus();
        return HCCL_E_INTERNAL;
    }

    if (sqHead == endSqePos) {
        CHK_PRT(SendTaskExceptionByMBox(collCommAicpu));

        HCCL_ERROR(
            "[AICPU][OpRetry][%s] hccl aicpu record complete task is complete, can not retry. "
            "params: sqHead %u, beginSqePos %u endSqePos %u",
            __func__, sqHead, beginSqePos, endSqePos);
        errorCode = hcomm::OpRetryKfcErrType::EXEC_CONSTRAINT;
        fsmState = HcclOpExecFSM::HCCL_OP_EXEC_FSM_ERROR;
        ret = HCCL_E_OPRETRY_FAIL;
    } else if (sqHead == beginSqePos) {
        CHK_PRT(SendTaskExceptionByMBox(collCommAicpu));

        HCCL_ERROR(
            "[AICPU][OpRetry][%s] hccl aicpu wait start task is not complete, can not retry. "
            "params: sqHead %u, beginSqePos %u endSqePos %u",
            __func__, sqHead, beginSqePos, endSqePos);
        errorCode = hcomm::OpRetryKfcErrType::EXEC_CONSTRAINT;
        fsmState = HcclOpExecFSM::HCCL_OP_EXEC_FSM_ERROR;
        ret = HCCL_E_OPRETRY_FAIL;
    } else {
        // 前面的分支已排除 sqHead == beginSqePos 和 sqHead == endSqePos，
        // 因此 headOffset == 0 和 headOffset == opLen 均不会在此出现。
        const uint32_t opLen = endSqePos >= beginSqePos ? endSqePos - beginSqePos : endSqePos + sqDepth - beginSqePos;
        const uint32_t headOffset = sqHead >= beginSqePos ? sqHead - beginSqePos : sqHead + sqDepth - beginSqePos;
        if (headOffset > opLen) { // 当前算子SQ区间外, 即前序不可重执行算子SQ区间内
            CHK_PRT(SendTaskExceptionByMBox(collCommAicpu));

            HCCL_ERROR(
                "[AICPU][OpRetry][%s] hccl aicpu sq head is outside current op range, previous unretryable "
                "op may not be complete, can not retry. params: sqHead %u, beginSqePos %u, endSqePos %u, "
                "sqDepth %u, opLen %u, headOffset %u",
                __func__, sqHead, beginSqePos, endSqePos, sqDepth, opLen, headOffset);
            errorCode = hcomm::OpRetryKfcErrType::EXEC_CONSTRAINT;
            fsmState = HcclOpExecFSM::HCCL_OP_EXEC_FSM_ERROR;
            ret = HCCL_E_OPRETRY_FAIL;
        } else {
            HCCL_RUN_INFO(
                "[AICPU][OpRetry][%s] hccl aicpu op is running, can retry. params: sqHead %u, "
                "beginSqePos %u endSqePos %u, sqDepth %u, opLen %u, headOffset %u",
                __func__, sqHead, beginSqePos, endSqePos, sqDepth, opLen, headOffset);
            errorCode = hcomm::OpRetryKfcErrType::NONE;
            HcclResult updateOpExecRet = UpdateOpExecStatus(
                collCommAicpu, fsmState, executeOpId, hcomm::OpRetryKfcStatus::OPRETRY_STOP_EXEC, errorCode, retryCnt);
            if (UNLIKELY(updateOpExecRet != HCCL_SUCCESS)) {
                ret = updateOpExecRet;
            } else {
                fsmState = HcclOpExecFSM::HCCL_OP_EXEC_FSM_WAIT_RETRY;
            }
        }
    }
    collCommAicpu->GetOpRetryLite().ResetRecoveryStatus();
    return ret;
}

HcclResult StreamClean(CollCommAicpu* deviceComm)
{
    CHK_PTR_NULL(deviceComm);

    // 查询停流是否完成
    hccl::NsRecoveryFuncLite::StreamClean(deviceComm);

    // 通过thread获得streamlite信息，清理资源
    CommEngineResAicpuMgr* commEngineResMgr = deviceComm->GetCommEngineResMgr();
    CHK_PTR_NULL(commEngineResMgr);
    std::shared_lock<std::shared_mutex> threadRwlock(commEngineResMgr->GetThreadMutex());
    const std::vector<ThreadHandle>& threads = commEngineResMgr->GetAllThread();
    // 这里保持和老快恢一样的流程，在clean强制清理，且允许还有剩余sq
    for (auto& thread : threads) {
        hccl::Thread* threadPtr = ReinterpretAs<hccl::Thread*>(thread);
        if (UNLIKELY(threadPtr == nullptr)) {
            HCCL_ERROR("[AICPU][OpRetry][%s] thread is nullptr.", __func__);
            return HCCL_E_INTERNAL;
        }

        if (threadPtr->GetCommEngine() != COMM_ENGINE_AICPU && threadPtr->GetCommEngine() != COMM_ENGINE_AICPU_TS) {
            HCCL_DEBUG(
                "[AICPU][OpRetry][%s] skip non-AICPU thread[0x%llx], engine[%d].", __func__,
                static_cast<unsigned long long>(thread), static_cast<int32_t>(threadPtr->GetCommEngine()));
            continue;
        }
        Hccl::StreamLite* streamLitePtr = ReinterpretAs<Hccl::StreamLite*>(threadPtr->GetStreamLitePtr());
        CHK_PTR_NULL(streamLitePtr);
        auto* rtsq = streamLitePtr->GetRtsq();
        if (rtsq == nullptr) {
            HCCL_INFO(
                "[AICPU][OpRetry][%s] rtsq is not initialized, skip thread[0x%llx].", __func__,
                static_cast<unsigned long long>(thread));
            continue;
        }
        rtsq->Reset(false);
    }
    HCCL_INFO("[AICPU][OpRetry][%s] commId[%s] streamClean success.", __func__, deviceComm->GetIdentifier().c_str());
    return HCCL_SUCCESS;
}

// 仿造HcclCommTaskExceptionLite::HandleExceptionCqe()
HcclResult ClearStreamCqeException(CollCommAicpu* aicpuComm)
{
    CHK_PTR_NULL(aicpuComm);
    hcomm::OpRetryLogControl logControl(false, false); // 重执行ERROR日志控制，析构时重置日志设置
    CommEngineResAicpuMgr* commEngineResMgr = aicpuComm->GetCommEngineResMgr();
    CHK_PTR_NULL(commEngineResMgr);
    std::shared_lock<std::shared_mutex> threadRwlock(commEngineResMgr->GetThreadMutex());
    const std::vector<ThreadHandle>& threads = commEngineResMgr->GetAllThread();
    for (auto thread : threads) {
        hccl::Thread* threadPtr = ReinterpretAs<hccl::Thread*>(thread);
        if (UNLIKELY(threadPtr == nullptr)) {
            HCCL_ERROR("[AICPU][OpRetry][%s] thread is nullptr.", __func__);
            return HCCL_E_INTERNAL;
        }

        if (threadPtr->GetCommEngine() != COMM_ENGINE_AICPU && threadPtr->GetCommEngine() != COMM_ENGINE_AICPU_TS) {
            HCCL_DEBUG(
                "[AICPU][OpRetry][%s] skip non-AICPU thread[0x%llx], engine[%d].", __func__,
                static_cast<unsigned long long>(thread), static_cast<int32_t>(threadPtr->GetCommEngine()));
            continue;
        }
        rtLogicCqReport_t cqeException;
        dfx::CqeStatus cqeStatus = dfx::CqeStatus::kDefault;
        Hccl::StreamLite* streamLite = static_cast<Hccl::StreamLite*>(threadPtr->GetStreamLitePtr());
        CHK_PTR_NULL(streamLite);

        bool isPollCqe = true;
        while (isPollCqe) {
            constexpr u32 reportSize = MAX_REPORT_CNT;
            rtLogicCqReport_t streamReport[reportSize];

            CqeQueryInput cqeQueryInput;
            cqeQueryInput.devId = aicpuComm->GetDevId();
            cqeQueryInput.streamId = streamLite->GetId();
            cqeQueryInput.sqId = streamLite->GetSqId();
            cqeQueryInput.cqId = streamLite->GetCqId();
            cqeQueryInput.type = static_cast<uint32_t>(DRV_LOGIC_TYPE);
            cqeQueryInput.cqeAddr = ReinterpretAs<uint8_t*>(streamReport);

            cqeStatus = CqReportRecv(cqeQueryInput, cqeException);
            if (cqeStatus == dfx::CqeStatus::kCqeInnerError) {
                HCCL_ERROR(
                    "[AICPU][OpRetry][%s] CqReportRecv fail, aicpuComm[%s], streamId[%u], CqeQueryInput:%s", __func__,
                    aicpuComm->GetIdentifier().c_str(), streamLite->GetId(), cqeQueryInput.ToString().c_str());
                return HCCL_E_INTERNAL;
            }
            isPollCqe = (cqeStatus == dfx::CqeStatus::kCqeException);
        }
    }
    return HCCL_SUCCESS;
}

HcclResult ResetOpRetryException(CollCommAicpu* collCommAicpu)
{
    CHK_PTR_NULL(collCommAicpu);
    CHK_RET(StreamClean(collCommAicpu));
    CHK_RET(ClearStreamCqeException(collCommAicpu));
    return HCCL_SUCCESS;
}

HcclResult HcclOpExecFsmWaitRetryProcess(
    CollCommAicpu* collCommAicpu, HcclOpExecFSM& fsmState, hcomm::OpRetryKfcErrType& errorCode, uint32_t retryCnt,
    hcomm::HcclOpIdentifier& executeOpId)
{
    HCCL_DEBUG(
        "[AICPU][OpRetry][%s] hccl aicpu wait for retry cmd: tag[%s], index[%u], retryCount[%u].", __func__,
        ReinterpretAs<const char*>(executeOpId.tag), executeOpId.index, retryCnt);

    // 如果已经接收到Ns快恢命令立刻退出
    // 注意: 此时还没有占用RecoveryStatus, 无需reset
    if (UNLIKELY(collCommAicpu->GetNsRecoveryLitePtr()->IsNeedClean())) {
        HCCL_INFO("[AICPU][OpRetry][%s] hccl aicpu force stop and transition to Ns recovery", __func__);
        fsmState = HcclOpExecFSM::HCCL_OP_EXEC_FSM_STOP_LAUNCH;
        return HCCL_SUCCESS;
    }

    // 标记为正在执行算子重执行
    hccl::RecoveryStatus oldStatus = hccl::RecoveryStatus::RECOVERY_STATUS_DEFAULT;
    if (!collCommAicpu->GetOpRetryLite().RecoveryStatusCheck0AndSet(hccl::RECOVERY_STATUS_OP_RETRY, oldStatus)) {
        HCCL_WARNING(
            "[AICPU][OpRetry][%s] cannot get recovery status, oldStatus[%d]; "
            "hccl aicpu force stop in launch loop, transition WaitRetry -> STOP_LAUNCH.",
            __func__, oldStatus);
        fsmState = HcclOpExecFSM::HCCL_OP_EXEC_FSM_STOP_LAUNCH;
        return HCCL_SUCCESS;
    }

    hccl::OpRetryLite& opRetryLite = collCommAicpu->GetOpRetryLite();
    hcomm::OpRetryKfcCommand cmd = hcomm::OpRetryKfcCommand::NONE;
    HcclChannelUrmaRes* channelInfo = nullptr;
    HcclResult ret = opRetryLite.OpRetryGetCmd(cmd, &channelInfo);
    if (ret != HCCL_SUCCESS) {
        HCCL_ERROR("[AICPU][OpRetry][%s] GetOpExecCtrlCmd failed, ret:%u", __func__, ret);
        errorCode = hcomm::OpRetryKfcErrType::EXEC;
        fsmState = HcclOpExecFSM::HCCL_OP_EXEC_FSM_ERROR;
        collCommAicpu->GetOpRetryLite().ResetRecoveryStatus();
        return ret;
    }

    if (cmd == hcomm::OpRetryKfcCommand::OPRETRY_RETRY) {
        HCCL_RUN_INFO("[AICPU][OpRetry][%s] hccl aicpu recv retry cmd from host.", __func__);
        ret = ResetOpRetryException(collCommAicpu);
        if (ret != HCCL_SUCCESS) {
            HCCL_ERROR("[AICPU][OpRetry][%s] reset stream failed, ret:%u", __func__, ret);
            errorCode = hcomm::OpRetryKfcErrType::INNER;
            fsmState = HcclOpExecFSM::HCCL_OP_EXEC_FSM_ERROR;
            collCommAicpu->GetOpRetryLite().ResetRecoveryStatus();
            return ret;
        }

        ret = collCommAicpu->Clean();
        if (ret != HCCL_SUCCESS) {
            HCCL_ERROR("[AICPU][OpRetry][%s] clean channel failed, ret:%u", __func__, ret);
            errorCode = hcomm::OpRetryKfcErrType::INNER;
            fsmState = HcclOpExecFSM::HCCL_OP_EXEC_FSM_ERROR;
            collCommAicpu->GetOpRetryLite().ResetRecoveryStatus();
            return ret;
        }

        ret = collCommAicpu->Resume(channelInfo);
        if (ret != HCCL_SUCCESS) {
            HCCL_ERROR("[AICPU][OpRetry][%s] resume channel failed, ret:%u", __func__, ret);
            errorCode = hcomm::OpRetryKfcErrType::INNER;
            fsmState = HcclOpExecFSM::HCCL_OP_EXEC_FSM_ERROR;
            collCommAicpu->GetOpRetryLite().ResetRecoveryStatus();
            return ret;
        }

        fsmState = HcclOpExecFSM::HCCL_OP_EXEC_FSM_RETRY;
    } else if (cmd == hcomm::OpRetryKfcCommand::OPRETRY_EXIT) {
        HCCL_RUN_INFO("[AICPU][OpRetry][%s] hccl aicpu recv exit cmd from host.", __func__);
        errorCode = hcomm::OpRetryKfcErrType::EXIT;
        fsmState = HcclOpExecFSM::HCCL_OP_EXEC_FSM_ERROR;
    } else if (cmd == hcomm::OpRetryKfcCommand::OPRETRY_REPORT_RETRY_ERR) {
        HCCL_RUN_INFO("[AICPU][OpRetry][%s] hccl aicpu get report retry err cmd.", __func__);
        CHK_PRT(SendTaskExceptionByMBox(collCommAicpu));
        errorCode = hcomm::OpRetryKfcErrType::EXIT;
        fsmState = HcclOpExecFSM::HCCL_OP_EXEC_FSM_ERROR;
        collCommAicpu->GetOpRetryLite().ResetRecoveryStatus();
        return HCCL_E_OPRETRY_FAIL;
    } else {
        // do nothing
    }
    collCommAicpu->GetOpRetryLite().ResetRecoveryStatus();
    return HCCL_SUCCESS;
}

HcclResult RetryOrchestrateHcclOp(
    HcclCcKernelParam* opUnfoldParam, CollCommAicpu* collCommAicpu, uint32_t& beginSqePos, uint32_t& endSqePos,
    HcclOpExecFSM& fsmState, hcomm::OpRetryKfcErrType& errorCode, uint32_t retryCnt,
    const hcomm::HcclOpIdentifier& executeOpId)
{
    // 注意: 执行此函数前, CollCommAicpu::Resume已经重置retryFlag=0, commStatus=READY,
    //     recoveryStatus_仍然为RECOVERY_STATUS_OP_RETRY
    hcomm::OpRetryLogControl logControl(false, false); // 重执行ERROR日志控制，析构时重置日志设置

    // 流复位后SQ序号空间重新开始，重新记录本轮算子下发前的SQ尾部位置
    HcclResult queryRet = QuerySqStatusByHeadOrTail(opUnfoldParam->aicpuMainThread, false, beginSqePos);
    if (UNLIKELY(queryRet != HCCL_SUCCESS)) {
        HCCL_ERROR("[AICPU][OpRetry][%s] QuerySqStatusByHeadOrTail begin failed, ret:%u", __func__, queryRet);
        errorCode = hcomm::OpRetryKfcErrType::INNER;
        fsmState = HcclOpExecFSM::HCCL_OP_EXEC_FSM_ERROR;
        return queryRet;
    }

    // 标记正在重执行故障算子，retry状态已在Resume中复位。
    collCommAicpu->SetCommmStatus(HcclCommStatus::HCCL_COMM_STATUS_OP_RETRYING);

    // 重新执行hccl提供的展开函数 (函数内部感知故障算子重执行, 决定是否跳过order record + notify wait)
    HcclResult ret = gHcclUnfoldFunc(ReinterpretAs<void*>(opUnfoldParam->opParamData));

    // 复位commStatus为READY
    // 注意: 由于aicpu kernel当前持有recoveryStatus_ = RECOVERY_STATUS_OP_RETRY, ns快恢只能设置needClean flag,
    //     通信域状态一定不会设置为suspending, 不存在覆盖问题
    collCommAicpu->SetCommmStatus(HcclCommStatus::HCCL_COMM_STATUS_READY);

    // 如果已经接收到Ns快恢命令立刻退出
    if (UNLIKELY(collCommAicpu->GetNsRecoveryLitePtr()->IsNeedClean())) {
        // 注意: 外部HcclOpExecFsmRetryProcess会统一reset recoveryStatus, 这里无需reset
        HCCL_INFO("[RetryOrchestrateHcclOp] hccl aicpu force stop and transition to Ns recovery");
        fsmState = HcclOpExecFSM::HCCL_OP_EXEC_FSM_STOP_LAUNCH;
        return HCCL_SUCCESS;
    }

    queryRet = QuerySqStatusByHeadOrTail(opUnfoldParam->aicpuMainThread, false, endSqePos);

    hccl::OpRetryLite& opRetryLite = collCommAicpu->GetOpRetryLite();
    // 注意: 不需要循环读取, 留到WaitEnd FSM中循环处理
    hccl::OpRetryFlag retryVal = opRetryLite.GetRetryFlag();
    if (UNLIKELY(ret == HCCL_SUCCESS && queryRet == HCCL_SUCCESS && retryVal == hccl::FLAG_RETRYING)) {
        errorCode = hcomm::OpRetryKfcErrType(hcomm::OpRetryKfcErrType::SDMA_UB);
        CHK_RET(UpdateOpExecStatus(
            collCommAicpu, fsmState, executeOpId, hcomm::OpRetryKfcStatus::OPRETRY_STOP_LAUNCH, errorCode, retryCnt));
        fsmState = HcclOpExecFSM::HCCL_OP_EXEC_FSM_STOPPING;
        HCCL_RUN_INFO("[AICPU][OpRetry][%s] hccl aicpu force stop in retry launch process.", __func__);
    } else if (LIKELY(ret == HCCL_SUCCESS && queryRet == HCCL_SUCCESS)) {
        HCCL_RUN_INFO(
            "[AICPU][OpRetry][%s] hccl aicpu retry launch hccl op task success. devId:%u begin:%u end:%u", __func__,
            collCommAicpu->GetDevId(), beginSqePos, endSqePos);
        // 保留retry状态；随后发生的新故障由WAIT_END读取，不能在这里覆盖为0。
        errorCode = hcomm::OpRetryKfcErrType::NONE;
        CHK_RET(UpdateOpExecStatus(
            collCommAicpu, fsmState, executeOpId, hcomm::OpRetryKfcStatus::OPRETRY_RUNNING, errorCode, retryCnt));
        fsmState = HcclOpExecFSM::HCCL_OP_EXEC_FSM_WAIT_END;
    } else {
        HCCL_ERROR("[AICPU][OpRetry][%s] gHcclUnfoldFunc failed, ret:%u, queryRet:%u", __func__, ret, queryRet);
        errorCode = hcomm::OpRetryKfcErrType::INNER;
        fsmState = HcclOpExecFSM::HCCL_OP_EXEC_FSM_ERROR;
    }

    if (ret != HCCL_SUCCESS) {
        return ret;
    } else if (queryRet != HCCL_SUCCESS) {
        return queryRet;
    } else {
        return HCCL_SUCCESS;
    }
}

HcclResult HcclOpExecFsmRetryProcess(
    HcclCcKernelParam* opUnfoldParam, CollCommAicpu* collCommAicpu, HcclOpExecFSM& fsmState,
    hcomm::OpRetryKfcErrType& errorCode, uint32_t& retryCnt, uint32_t& beginSqePos, uint32_t& endSqePos,
    hcomm::HcclOpIdentifier& executeOpId)
{
    HCCL_RUN_INFO(
        "[AICPU][OpRetry][%s] retry launch start, retryCnt:%u, tag[%s], index[%u], retryCount[%u].", __func__, retryCnt,
        ReinterpretAs<const char*>(executeOpId.tag), executeOpId.index, retryCnt);

    hccl::RecoveryStatus oldStatus = hccl::RecoveryStatus::RECOVERY_STATUS_DEFAULT;
    if (!collCommAicpu->GetOpRetryLite().RecoveryStatusCheck0AndSet(hccl::RECOVERY_STATUS_OP_RETRY, oldStatus)) {
        HCCL_WARNING(
            "[AICPU][OpRetry][%s] cannot get recovery status, oldStatus[%d]; "
            "hccl aicpu force stop in launch loop, transition Retry -> STOP_LAUNCH.",
            __func__, oldStatus);
        fsmState = HcclOpExecFSM::HCCL_OP_EXEC_FSM_STOP_LAUNCH;
        return HCCL_SUCCESS;
    }
    retryCnt++;
    HcclResult ret = RetryOrchestrateHcclOp(
        opUnfoldParam, collCommAicpu, beginSqePos, endSqePos, fsmState, errorCode, retryCnt, executeOpId);
    collCommAicpu->GetOpRetryLite().ResetRecoveryStatus();
    return ret;
}

HcclResult HcclOpExecFsmEndProcess(CollCommAicpu* collCommAicpu, const hcomm::HcclOpIdentifier& opId, uint32_t retryCnt)
{
    HCCL_DEBUG(
        "[AICPU][OpRetry][%s] End, tag[%s], index[%u], retryCount[%u].", __func__, ReinterpretAs<const char*>(opId.tag),
        opId.index, retryCnt);

    hcomm::KfcRetryInfo retryInfo{opId, retryCnt};
    hccl::OpRetryLite& opRetryLite = collCommAicpu->GetOpRetryLite();
    HcclResult ret
        = opRetryLite.OpRetrySetStatus(hcomm::OpRetryKfcStatus::END, hcomm::OpRetryKfcErrType::NONE, retryInfo);
    if (ret != HCCL_SUCCESS) {
        HCCL_ERROR("[AICPU][OpRetry][%s] SetKfcExecStatus failed, ret:%u", __func__, ret);
    }
    HCCL_DEBUG("---------- [AICPU][OpRetry] end AICPU_HcclOpExecFsmEndProcess ----------");
    return ret;
}

HcclResult UnfoldWithOpRetry(HcclCcKernelParam* opUnfoldParam, CollCommAicpu* collCommAicpu)
{
    // 注意: opUnfoldParam已经在RunAicpuOpUnfold校验过, 这里无需校验

    // 参考A3 aicpu_communicator.cc中的Orchestrate, 存在aicpuShareData记录OpRingBufferIdx/OpInfo等dfxInfo,
    // 以及ProfilingManager::UpdateStartReportSqeIdx记录StartSqe -> 这里无需上述记录;
    // 注意: A5 AICPU算子的dfxInfo由kernel_launch.cc中GetMainThreadAndRegDfx调用HcclDfxRegOpInfoByCommId记录;
    // 注意: A5 profiling由kernel_launch.cc中HcommProfilingReportKernelStartTask/EndTask记录起止位置;

    // 注意: profiling开关在通信域初始化时已经注册到数据面, 此处无需刷新

    // 注意: A5暂不考虑前同步 (isInplacePreSync) 和后同步 (isPostSync)

    hcomm::OpRetryLogControl logControl(false, false); // 重执行ERROR日志保底控制，析构时重置日志设置
    HCCL_INFO("[AICPU][OpRetry][%s] start op unfold in commName[%s]", __func__, opUnfoldParam->commName);

    // HCCL_OP_EXEC_FSM_STOPPING状态最多等待时长
    u32 waitStopExecCmdTimeoutMs = GetWaitStopExecCmdTimeout(collCommAicpu);
    auto waitStopExecCmdTimeout = std::chrono::milliseconds(waitStopExecCmdTimeoutMs);

    // 记录重执行算子耗时
    auto opStartTime = std::chrono::steady_clock::now();
    auto startTime = std::chrono::steady_clock::now();

    hcomm::OpRetryKfcErrType errorCode = hcomm::OpRetryKfcErrType::NONE;
    uint32_t retryCnt = 0;
    bool retryProcessing = false;
    uint32_t beginSqePos = INVALID_UINT;
    uint32_t endSqePos = INVALID_UINT;
    HcclOpExecFSM state = HcclOpExecFSM::HCCL_OP_EXEC_FSM_INIT;
    HcclResult ret = HCCL_SUCCESS;
    hcomm::HcclOpIdentifier executeOpId;

    while (true) {
        switch (state) {
            case HcclOpExecFSM::HCCL_OP_EXEC_FSM_INIT: // 初始化当前正在执行的算子信息并通知host
                ret = HcclOpExecFsmInitProcess(opUnfoldParam, collCommAicpu, state, errorCode, executeOpId);
                break;
            case HcclOpExecFSM::HCCL_OP_EXEC_FSM_LAUNCH: // 正常展开aicpu kernel
                ret = HcclOpExecFsmLaunchProcess(
                    opUnfoldParam, collCommAicpu, state, errorCode, beginSqePos, endSqePos, retryCnt, executeOpId);
                // A3下mc2算子有自己的重执行逻辑，故按照以下条件直接退出
                // A5当前无这种逻辑，所以mc2算子如果出现问题，和其他不支持重执行算子相同，走状态机发送mailbox
                if (state == HcclOpExecFSM::HCCL_OP_EXEC_FSM_STOPPING) {
                    startTime = std::chrono::steady_clock::now();
                }
                break;
            case HcclOpExecFSM::HCCL_OP_EXEC_FSM_WAIT_END:
                ret = HcclOpExecFsmWaitEndProcess(
                    opUnfoldParam, collCommAicpu, state, errorCode, retryCnt, beginSqePos, executeOpId);
                if (state == HcclOpExecFSM::HCCL_OP_EXEC_FSM_STOPPING) {
                    startTime = std::chrono::steady_clock::now();
                }
                break;
            case HcclOpExecFSM::HCCL_OP_EXEC_FSM_STOPPING:
                retryProcessing = true;
                if ((std::chrono::steady_clock::now() - startTime) >= waitStopExecCmdTimeout) {
                    HCCL_ERROR(
                        "[AICPU][OpRetry][%s] hccl aicpu wait stop exec timeout[%u ms].", __func__,
                        waitStopExecCmdTimeoutMs);
                    errorCode = hcomm::OpRetryKfcErrType::TIMEOUT;
                    state = HcclOpExecFSM::HCCL_OP_EXEC_FSM_ERROR;
                } else {
                    ret = HcclOpExecFsmStoppingProcess(collCommAicpu, state, errorCode, retryCnt, executeOpId);
                    // 若状态未切换则休眠1ms，避免持续占核查询
                    if (state == HcclOpExecFSM::HCCL_OP_EXEC_FSM_STOPPING) {
                        SaluSleep(USEC_PER_MSEC);
                    }
                }
                break;
            case HcclOpExecFSM::HCCL_OP_EXEC_FSM_STOPPED:
                ret = HcclOpExecFsmStoppedProcess(
                    state, errorCode, retryCnt, collCommAicpu, opUnfoldParam->aicpuMainThread, beginSqePos, endSqePos,
                    executeOpId);
                if (state == HcclOpExecFSM::HCCL_OP_EXEC_FSM_WAIT_RETRY) {
                    startTime = std::chrono::steady_clock::now();
                }
                break;
            case HcclOpExecFSM::HCCL_OP_EXEC_FSM_WAIT_RETRY: {
                // 根据retryCnt刷新等待超时时间
                const u32 retryWaitTime
                    = (retryCnt == 0) ? collCommAicpu->GetRetryHoldTime() : collCommAicpu->GetRetryIntervalTime();
                const u32 waitRetryCmdTimeoutMs = waitStopExecCmdTimeoutMs + retryWaitTime;
                const auto waitRetryCmdTimeout = std::chrono::milliseconds(waitRetryCmdTimeoutMs);

                if ((std::chrono::steady_clock::now() - startTime) >= waitRetryCmdTimeout) {
                    HCCL_ERROR(
                        "[AICPU][OpRetry][%s] hccl aicpu wait retry timeout[%u ms].", __func__, waitRetryCmdTimeoutMs);
                    errorCode = hcomm::OpRetryKfcErrType::TIMEOUT;
                    state = HcclOpExecFSM::HCCL_OP_EXEC_FSM_ERROR;
                } else {
                    ret = HcclOpExecFsmWaitRetryProcess(collCommAicpu, state, errorCode, retryCnt, executeOpId);
                    // 若状态未切换则休眠1ms，避免持续占核查询
                    if (state == HcclOpExecFSM::HCCL_OP_EXEC_FSM_WAIT_RETRY) {
                        SaluSleep(USEC_PER_MSEC);
                    }
                }
                break;
            }
            case HcclOpExecFSM::HCCL_OP_EXEC_FSM_RETRY:
                // 注意: 当前位置无法清理故障算子的cache entry, 因此hccl不感知数据面故障触发重执行,
                // 故障算子执行时认为展开成功, 执行HcommAicpuTsTaskCacheEnd将cacheTag重置为空,
                // 导致当前场景无法获取故障算子cacheTag用于cache清理;
                // -> 推迟到HcclOpExecFsmRetryProcess内部完成, 具体通过gHcclUnfoldFunc,
                // 即kernel_launch.cc中HcclOpUnfoldKernel, 故障算子重执行时hccl感知到重执行状态,
                // 根据新构建的cacheTag清理cache entry, 并同步清理hccl侧的AicpuTaskCacheCommManager
                ret = HcclOpExecFsmRetryProcess(
                    opUnfoldParam, collCommAicpu, state, errorCode, retryCnt, beginSqePos, endSqePos, executeOpId);
                if (state == HcclOpExecFSM::HCCL_OP_EXEC_FSM_STOPPING) {
                    startTime = std::chrono::steady_clock::now();
                }
                break;
            case HcclOpExecFSM::HCCL_OP_EXEC_FSM_END:
                if (retryCnt > 0) {
                    // 参考A3 aicpu_communicator.cc, 使用RecordReportStatus记录重执行结果 (成功/失败), 背景线程通过
                    // CannErrorReporter周期性读取重执行结果, 并调用driver hrtHalSensorNodeUpdateState接口, 将重执行
                    // 事件上报DMS (device management system)用于上层运维.
                    // 注意: 暂不实现CannErrorReporter重执行结果上报
                    retryProcessing = false;
                    auto opEndTime = std::chrono::steady_clock::now();
                    auto duration = std::chrono::duration_cast<std::chrono::seconds>(opEndTime - opStartTime).count();
                    HCCL_RUN_INFO(
                        "[AICPU][OpRetry][%s] retry exec success, retryCnt [%u], tag [%s], take time [%ld]s", __func__,
                        retryCnt, opUnfoldParam->tag, duration);
                }
                // 注意: A3 aicpu_communicator.cc End FSM中CombineReportOpInfo调用ReportHcclOpInfo上报profiling opInfo;
                // A5已并入HcommProfilingReportDeviceOp, 并在hccl kernel_launch.cc中调用, 此处无需重复调用
                return HcclOpExecFsmEndProcess(collCommAicpu, executeOpId, retryCnt);
            case HcclOpExecFSM::HCCL_OP_EXEC_FSM_STOP_LAUNCH: // initProcess失败或者获取RecoveryStatus失败 (即ns快恢)
                HCCL_DEBUG(
                    "[AICPU][OpRetry][%s] stop the kernel, tag[%s], index[%u], retryCount[%u].", __func__,
                    ReinterpretAs<const char*>(executeOpId.tag), executeOpId.index, retryCnt);
                // 如果检测到未处于Ns快恢流程中直接退出
                if (!collCommAicpu->GetNsRecoveryLitePtr()->IsNeedClean()) {
                    return HCCL_E_SUSPENDING;
                }
                ret = UpdateOpExecStatus(
                    // 注意: 使用OPRETRY_ERROR而非A3使用的OPRETRY_STOP_LAUNCH, 避免agent误认为是stop
                    // launch命令的正常回复
                    collCommAicpu, state, executeOpId, hcomm::OpRetryKfcStatus::OPRETRY_ERROR, errorCode, retryCnt);
                if (ret == HCCL_SUCCESS) {
                    return HCCL_E_SUSPENDING;
                } else {
                    break;
                }
            case HcclOpExecFSM::HCCL_OP_EXEC_FSM_ERROR: // initProcess失败或者重执行失败
            default: {
                if (retryProcessing) {
                    // 暂不实现CannErrorReporter
                    // RecordReportStatus(dfx::ReportStatus::kRetryFail);
                    retryProcessing = false;
                }
                UpdateOpExecStatus(
                    collCommAicpu, state, executeOpId, hcomm::OpRetryKfcStatus::OPRETRY_ERROR, errorCode, retryCnt);
                HCCL_INFO(
                    "[AICPU][OpRetry][%s] Error FSM, hccl aicpu set OpRetryKfcStatus[%d], "
                    "tag[%s], index[%u], retryCount[%u].",
                    __func__, static_cast<int>(hcomm::OpRetryKfcStatus::OPRETRY_ERROR),
                    ReinterpretAs<const char*>(executeOpId.tag), executeOpId.index, retryCnt);
                return (ret == HCCL_SUCCESS) ? HCCL_E_INTERNAL : ret;
            }
        }
    }

    // 注意: 理论上此处代码不可达, 保守起见补充error日志打印
    CHK_PRT_RET(
        ret != HCCL_SUCCESS, HCCL_ERROR("[AICPU][OpRetry][%s] HcclOpUnfoldKernel failed, ret[%u]", __func__, ret), ret);
    return ret;
}

extern "C" {
__attribute__((visibility("default"))) uint32_t RunAicpuOpUnfold(void* args)
{
    // 注意: 由HcclAicpuKernelLaunch -> HcclAicpuKernelLaunchCc下发

    // 校验芯片类型
    DevType deviceType;
    CHK_RET(hrtGetDeviceType(deviceType));
    CHK_PRT_RET(
        deviceType != DevType::DEV_TYPE_950,
        HCCL_ERROR("[AICPU][OpRetry][%s] deviceType[%u] is not DevType::DEV_TYPE_950", __func__, deviceType),
        HCCL_E_PARA); // parameter error (value: 1)

    // 修改当前进程的调度策略和优先级
    struct sched_param schedParam;
    schedParam.sched_priority = 0; // 设置优先级为0
    if (sched_setscheduler(0, SCHED_OTHER, &schedParam) == -1) {
        HCCL_ERROR(
            "[AICPU][OpRetry] [%s] sched_setscheduler failed, policy[%d], priority[%d], ret[%u]", __func__, SCHED_OTHER,
            schedParam.sched_priority, static_cast<uint32_t>(HCCL_E_SYSCALL));
        return HCCL_E_SYSCALL; // call system interface error （value: 8)
    }

    // 校验入参 (失败返回HCCL_E_PARA = 1, 代表parameter error)
    CHK_PRT_RET(args == nullptr, HCCL_ERROR("[AICPU][OpRetry][%s] args is null.", __func__), HCCL_E_PARA); // error 1
    HcclCcKernelParam* opUnfoldParam = ReinterpretAs<HcclCcKernelParam*>(args);
    CHK_PRT_RET(
        opUnfoldParam->opParamSize == 0, HCCL_ERROR("[AICPU][OpRetry][%s] opParamSize is 0", __func__),
        HCCL_E_PARA); // error 1

    // 打印入口日志
    std::string group = opUnfoldParam->commName;
    HCCL_INFO("[AICPU][OpRetry] Entry-%s, commName[%s]", __func__, group.c_str());

    // 转换opUnfoldParam->aicpuMainThread (HcommThreadEntity) 为 HcclThreadHandle (device handle)
    CHK_RET(static_cast<HcclResult>(HcommThreadUnwrapHandle(&(opUnfoldParam->aicpuMainThread))));

    // 等待 SO 加载及符号解析完成；失败时保持未加载状态，后续调用可重试。
    {
        std::lock_guard<std::mutex> lock(hcclDeviceSoLoadMutex);
        if (!isHcclDeviceSoLoaded) {
            // 符号解析失败后保留已加载的句柄，重试时避免重复 dlopen。
            if (gHcclDeviceBinHandle == nullptr) {
                CHK_RET(LoadHcclDeviceSo(opUnfoldParam->hcclDeviceSoName)); // 失败返回HCCL_E_INTERNAL = 4
            }

            // 校验展开函数非空
            CHK_PRT_RET(
                std::string(opUnfoldParam->unfoldFuncName).empty(),
                HCCL_ERROR("[AICPU][OpRetry] [%s] unfoldFuncName is empty", __func__),
                HCCL_E_PARA); // error 1

            // 解析展开函数
            (void)dlerror(); // 读清遗留error信息
            gHcclUnfoldFunc
                = ReinterpretAs<HcclResult (*)(void*)>(dlsym(gHcclDeviceBinHandle, opUnfoldParam->unfoldFuncName));
            const char* dlError = dlerror(); // 获取当前dlsym的error信息
            CHK_PRT_RET(
                (gHcclUnfoldFunc == nullptr) || (dlError != nullptr),
                HCCL_ERROR(
                    "[AICPU][OpRetry][%s] dlsym fail for %s, reason[%s]", __func__, opUnfoldParam->unfoldFuncName,
                    dlError == nullptr ? "unknown" : dlError),
                HCCL_E_INTERNAL); // error 4
            isHcclDeviceSoLoaded = true;
        }
    }

    // 获取通信域唯一控制权并注册task cache回调；成功后通过线程上下文取得CollCommAicpu
    // 注意: HcommAcquireComm之前严禁访问CollCommAicpu通信域资源!
    int32_t acquireRet = HcommAcquireComm(group.c_str());
    CHK_PRT_RET(
        acquireRet != HCCL_SUCCESS,
        HCCL_ERROR(
            "[AICPU][OpRetry][%s] HcommAcquireComm fail, ret[%d], group[%s]", __func__, acquireRet, group.c_str()),
        acquireRet);
    CollCommAicpu* collCommAicpu = CollCommAicpuMgr::GetInstance().GetCurrentComm(group);
    if (UNLIKELY(collCommAicpu == nullptr)) {
        HcommReleaseComm(group.c_str());
        HCCL_ERROR("[AICPU][OpRetry][%s] GetCurrentComm is null, group[%s]", __func__, group.c_str());
        return HCCL_E_PTR;
    }

    // 校验通信域状态 (参考kernel_launch.cc中HcclLaunchAicpuKernel的校验逻辑)
    // 注意: 此时通信域状态不可能是HCCL_COMM_STATUS_OP_RETRYING
    HcclCommStatus commStatus = collCommAicpu->GetCommmStatus();
    if (UNLIKELY(commStatus != HCCL_COMM_STATUS_READY)) {
        uint32_t ret = 0;
        if (commStatus == HCCL_COMM_STATUS_SUSPENDING) {
            ret = 301U; /* 301U: AICPUSUSPENDING_ERROR */
        } else {
            ret = HCCL_E_INTERNAL; // error 4
        }

        HcommReleaseComm(group.c_str());
        HCCL_ERROR(
            "[AICPU][OpRetry][%s] commStatus is not ready!, commStatus = %d, ret = %u -> release group[%s]", __func__,
            static_cast<int>(commStatus), ret, group.c_str());
        return ret;
    }

    // 执行算子重执行状态机，并保存结果，先释放控制权，再判断结果
    HcclResult unfoldRet = UnfoldWithOpRetry(opUnfoldParam, collCommAicpu);

    // 释放CollCommAicpu控制权
    HcommReleaseComm(group.c_str());
    CHK_PRT_RET(
        unfoldRet != HCCL_SUCCESS,
        HCCL_ERROR(
            "[AICPU][OpRetry][%s] UnfoldWithOpRetry fail, ret[%u], group[%s]", __func__, unfoldRet, group.c_str()),
        unfoldRet);

    HCCL_INFO("[AICPU][OpRetry][%s] success, commName[%s]", __func__, group.c_str());
    return HCCL_SUCCESS;
}
}
