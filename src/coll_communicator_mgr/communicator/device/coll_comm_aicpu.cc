/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "coll_comm_aicpu.h"
#include "aicpu_init_param.h"
#include "dfx/device/dfx_res_pub.h"
#include "coll_comm_aicpu_mgr.h"
#include "aicpu_communicator.h"
#include "adapter_hal_pub.h"
#include "dlhal_function_v2.h"
#include "dfx_profiling_command_handle_lite.h"
#include "hcclCommTaskExceptionLite.h"
#include "hccl_diag.h"
#include "hcclCommDfxLite.h"
#include "cpu_device_thread_registry.h"
#include "env_config/env_config_v2.h"
#include "aicpu_res_package_helper.h"
#include "base_transport_lite_impl.h"
#include "endpoint_pair/channel/device/aicpu_channel_pub.h"
#include "aicpu_channel_process.h"
#include "log.h"
#include "common/cast_utils_pub.h"
#include <chrono>
#include <cstdint>
#include <unordered_set>
#include <thread>

using hcomm::IsValidLiteTransportHandle;
using hcomm::UnwrapChannelHandle;

CollCommAicpu::~CollCommAicpu()
{
    HCCL_RUN_INFO("[CollCommAicpu][%s]Group[%s] destroy success", __func__, identifier_.c_str());
}

HcclResult CollCommAicpu::InitAicpuIndOp(CommAicpuParam* commAicpuParam)
{
    // 注意: 通信域处于算子重执行状态下, 一定已经初始化过, 无需重新初始化
    if (commStatus_ == HcclCommStatus::HCCL_COMM_STATUS_READY
        || commStatus_ == HcclCommStatus::HCCL_COMM_STATUS_OP_RETRYING) {
        HCCL_RUN_INFO(
            "[CollCommAicpu][%s] Group[%s] commStatus[%d] already initialized, skip reinit", __func__,
            identifier_.c_str(), commStatus_);
        return HCCL_SUCCESS;
    }
    CHK_PTR_NULL(commAicpuParam);
    topoInfo_.deviceLogicId = commAicpuParam->deviceLogicId;
    topoInfo_.devicePhyId = commAicpuParam->devicePhyId;
    topoInfo_.deviceType = static_cast<DevType>(commAicpuParam->deviceType);
    identifier_ = std::string(commAicpuParam->hcomId);
    udi_ = std::string(commAicpuParam->udi);
    topoInfo_.userRankSize = commAicpuParam->userRankSize;
    topoInfo_.userRank = commAicpuParam->userRank;

    // 重执行相关配置
    commRetryEnable_ = commAicpuParam->commConfig.commRetryEnable;
    const size_t commCauseLen
        = strnlen(commAicpuParam->commConfig.commRetryDisableCause, HCCL_OP_RETRY_DISABLE_CAUSE_LEN);
    if (commCauseLen >= HCCL_OP_RETRY_DISABLE_CAUSE_LEN) {
        HCCL_ERROR("[CollCommAicpu][%s] commRetryDisableCause is not null-terminated.", __func__);
        return HCCL_E_PARA;
    }
    CHK_SAFETY_FUNC_RET(memcpy_s(
        commRetryDisableCause_, sizeof(commRetryDisableCause_), commAicpuParam->commConfig.commRetryDisableCause,
        commCauseLen + 1));
    retryHoldTime_ = commAicpuParam->commConfig.retryHoldTime;
    retryIntervalTime_ = commAicpuParam->commConfig.retryIntervalTime;
    linkTimeout_ = commAicpuParam->commConfig.linkTimeout;

    CHK_RET(hrtSetWorkModeAicpu(true));
    CHK_RET(hrtSetlocalDevice(topoInfo_.deviceLogicId));
    CHK_RET(hrtSetlocalDeviceType(topoInfo_.deviceType));
    CHK_RET(hrtDrvGetLocalDevIDByHostDevID(topoInfo_.devicePhyId, &devId_));
    CHK_RET(dfx_.Init(devId_, identifier_, topoInfo_.userRankSize, topoInfo_.userRank));
    void* taskExpDevMem = CollCommAicpuMgr::GetInstance().GetTaskExpDevMemRegistry().Find(identifier_);
    if (taskExpDevMem != nullptr) {
        dfx_.SetTaskExpDevMem(taskExpDevMem);
    }
    CHK_RET(RegisterProfCallBack());
    CHK_RET(InitHDCommunicate(commAicpuParam));

    EXCEPTION_CATCH(nsRecoveryLitePtr_ = std::make_shared<hccl::NsRecoveryLite>(), return HCCL_E_PTR);
    nsRecoveryLitePtr_->Init(kfcControlTransferH2D_, kfcStatusTransferD2H_);

    // 初始化opRetryLite (host始终会为重执行初始化HDC, 这里无需判断commRetryEnable_)
    opRetryLite_.Init(opRetryControlTransferH2D_, opRetryStatusTransferD2H_);

    CHK_RET(Hccl::DlHalFunctionV2::GetInstance().DlHalFunctionInit());

    // commEngineResMgr_ 为 CollCommAicpu 成员（unique_ptr），生命周期被 this 严格包含，
    // 因此 lambda 捕获 this 安全，不会产生悬垂指针（析构顺序见 coll_comm_aicpu.h 成员声明）
    EXCEPTION_CATCH(
        commEngineResMgr_ = std::make_unique<CommEngineResAicpuMgr>(
            dfx_,
            [this](bool isTimeout) {
                return this->CheckIndOpExecStatus(isTimeout);
            }),
        return HCCL_E_PTR);
    CHK_SMART_PTR_NULL(commEngineResMgr_);

    commStatus_ = HcclCommStatus::HCCL_COMM_STATUS_READY;

    HCCL_RUN_INFO(
        "[%s]success, group[%s], hcclUdi[%s], deviceLogicId[%u], devicePhyId[%u], deviceType[%u], rankSize[%u] "
        "userRank[%u], devId[%u], commRetryEnable[%d], retryHoldTime[%u ms], retryIntervalTime[%u ms], "
        "linkTimeout[%d s]",
        __func__, identifier_.c_str(), udi_.c_str(), topoInfo_.deviceLogicId, topoInfo_.devicePhyId,
        topoInfo_.deviceType, topoInfo_.userRankSize, topoInfo_.userRank, devId_, commRetryEnable_, retryHoldTime_,
        retryIntervalTime_, linkTimeout_);
    return HCCL_SUCCESS;
}

HcclResult CollCommAicpu::InitHDCommunicate(CommAicpuParam* commAicpuParam)
{
    if (commAicpuParam->kfcControlTransferH2DParams.buffLen != 0 && kfcControlTransferH2D_ == nullptr) {
        EXCEPTION_CATCH((kfcControlTransferH2D_ = std::make_shared<hccl::HDCommunicate>()), return HCCL_E_PTR);
        CHK_SMART_PTR_NULL(kfcControlTransferH2D_);
        CHK_RET(kfcControlTransferH2D_->InitDevice(commAicpuParam->kfcControlTransferH2DParams));
    }
    if (commAicpuParam->kfcStatusTransferD2HParams.buffLen != 0 && kfcStatusTransferD2H_ == nullptr) {
        EXCEPTION_CATCH((kfcStatusTransferD2H_ = std::make_shared<hccl::HDCommunicate>()), return HCCL_E_PTR);
        CHK_SMART_PTR_NULL(kfcStatusTransferD2H_);
        CHK_RET(kfcStatusTransferD2H_->InitDevice(commAicpuParam->kfcStatusTransferD2HParams));
    }

    // 反序列化重执行专用HDC (host始终会为重执行初始化HDC, 这里无需判断commRetryEnable_)
    if (commAicpuParam->opRetryControlTransferH2DParams.buffLen != 0 && opRetryControlTransferH2D_ == nullptr) {
        EXCEPTION_CATCH((opRetryControlTransferH2D_ = std::make_shared<hccl::HDCommunicate>()), return HCCL_E_PTR);
        CHK_SMART_PTR_NULL(opRetryControlTransferH2D_);
        CHK_RET(opRetryControlTransferH2D_->InitDevice(commAicpuParam->opRetryControlTransferH2DParams));
    }
    if (commAicpuParam->opRetryStatusTransferD2HParams.buffLen != 0 && opRetryStatusTransferD2H_ == nullptr) {
        EXCEPTION_CATCH((opRetryStatusTransferD2H_ = std::make_shared<hccl::HDCommunicate>()), return HCCL_E_PTR);
        CHK_SMART_PTR_NULL(opRetryStatusTransferD2H_);
        CHK_RET(opRetryStatusTransferD2H_->InitDevice(commAicpuParam->opRetryStatusTransferD2HParams));
    }
    return HCCL_SUCCESS;
}

void CollCommAicpu::SetCommmStatus(HcclCommStatus status)
{
    HCCL_INFO("[%s]group[%s], commStatus[%d]", __func__, identifier_.c_str(), static_cast<int>(status));
    commStatus_ = status;
}

hccl::OpRetryLite& CollCommAicpu::GetOpRetryLite() { return opRetryLite_; }

// N秒快恢通道恢复：逐 channel 解析序列化的 transport uniqueId，调用对应 transport 的 Resume 重建链路
static HcclResult ResumeChannels(HcclChannelUrmaRes* commParam)
{
    auto* channelList = static_cast<ChannelHandle*>(commParam->channelList);
    u8* srcAddr = static_cast<u8*>(commParam->uniqueIdAddr);
    u32* addSize = static_cast<u32*>(commParam->channelSizeAddr);
    CHK_PTR_NULL(channelList);
    CHK_PTR_NULL(srcAddr);
    CHK_PTR_NULL(addSize);

    for (u32 i = 0; i < commParam->listNum; ++i) {
        std::vector<char> data(*addSize);
        CHK_SAFETY_FUNC_RET(memcpy_s(data.data(), data.size(), srcAddr, *addSize));
        srcAddr += *addSize;
        addSize++;

        Hccl::AicpuResPackageHelper helper;
        auto dataVec = helper.ParsePackedData(data);
        Hccl::AicpuResMgrType resType = Hccl::AicpuResMgrType::STREAM;
        if (static_cast<u32>(resType) >= dataVec.size()) {
            HCCL_ERROR("[CollCommAicpu][%s] fail, resType[%d], dataVec size[%zu]", __func__, resType, dataVec.size());
            return HCCL_E_PARA;
        }
        ChannelHandle handle = channelList[i];
        // ctx 模式下入参为 ctxPtr，解包为 ctx->deviceChannel；非 ctx 模式原样返回
        CHK_RET(hcomm::UnwrapChannelHandle(handle));
        // 句柄可能因通道销毁而悬垂，reinterpret_cast 前先查在册性
        if (!IsValidLiteTransportHandle(handle)) {
            HCCL_ERROR(
                "[CollCommAicpu][%s] fail, index[%u], handle[0x%llx] not found in lite transport map", __func__, i,
                static_cast<unsigned long long>(handle));
            return HCCL_E_PARA;
        }
        auto* impl = ReinterpretAs<Hccl::BaseTransportLiteImpl*>(handle);
        Hccl::BinaryStream binaryStream(dataVec[resType].data);
        std::vector<char> transpUniqueId;
        binaryStream >> transpUniqueId;
        CHK_RET(impl->Resume(transpUniqueId));

        if (commParam->entityPiCiAddrList != nullptr) {
            auto** piCiAddrList = ReinterpretAs<void**>(commParam->entityPiCiAddrList);
            if (piCiAddrList[i] != nullptr) {
                CHK_RET(AicpuChannelProcess::SetSqPiCiByTransport(impl, piCiAddrList[i], i));
            } else {
                // 该 index 未提供地址，不做绑定
                HCCL_INFO("[CollCommAicpu][%s] index[%u] piCiAddr is null, skip binding.", __func__, i);
            }
        }
    }
    return HCCL_SUCCESS;
}

HcclResult CollCommAicpu::Resume(HcclChannelUrmaRes* commParam)
{
    CHK_PTR_NULL(commParam);
    CHK_RET(ResumeChannels(commParam));
    nsRecoveryLitePtr_->SetNeedClean(false);

    auto* engineResMgr = GetCommEngineResMgr();
    CHK_SMART_PTR_NULL(engineResMgr);
    // 取写锁：Reset 会清 RTSQ 账本，与后台轮询线程竞争
    std::unique_lock<std::shared_mutex> threadRwlock(engineResMgr->GetThreadMutex());
    const auto& resumeHandles = engineResMgr->GetAllThreadHandle();
    for (auto handle : resumeHandles) {
        CHK_RET(static_cast<HcclResult>(HcommThreadReset(handle)));
    }

    // 如果使能重执行, 重置重执行相关状态
    if (commRetryEnable_) {
        opRetryLite_.ResetRecoveryStatus();

        const auto startTime = std::chrono::steady_clock::now();
        while (!opRetryLite_.TryMarkNoNeedRetry()) {
            if (std::chrono::steady_clock::now() - startTime
                >= std::chrono::milliseconds(hccl::OpRetryLite::RETRY_STATE_WAIT_TIMEOUT_MS)) {
                HCCL_ERROR(
                    "[CollCommAicpu][Resume] wait background query timeout[%u ms], retryFlag[%u], commId[%s]; "
                    "background exec status: %s",
                    hccl::OpRetryLite::RETRY_STATE_WAIT_TIMEOUT_MS, opRetryLite_.GetRetryFlag(), identifier_.c_str(),
                    opRetryLite_.GetBackgroundLiteStatusStr().c_str());
                return HCCL_E_TIMEOUT;
            }
            std::this_thread::yield();
        }
    }

    SetErrorReported(false);
    commStatus_ = HcclCommStatus::HCCL_COMM_STATUS_READY;
    HCCL_RUN_INFO("[CollCommAicpu][NsRecovery][%s] commId[%s] resume success.", __func__, identifier_.c_str());

    return HCCL_SUCCESS;
}

HcclResult CollCommAicpu::RecordChannels(const ChannelHandle* handleList, uint32_t num)
{
    CHK_PTR_NULL(handleList);
    const size_t previousSize = channelHandleList_.size();
    // 多批次建链会多次调用本接口，按批累积去重，保证 Clean 遍历全量通道
    std::unordered_set<ChannelHandle> existed(channelHandleList_.begin(), channelHandleList_.end());
    channelHandleList_.reserve(channelHandleList_.size() + num);
    for (uint32_t i = 0; i < num; ++i) {
        if (existed.insert(handleList[i]).second) {
            channelHandleList_.push_back(handleList[i]);
        }
    }
    HCCL_INFO(
        "[%s]group[%s], record channels input[%u], added[%zu], total[%zu]", __func__, identifier_.c_str(), num,
        channelHandleList_.size() - previousSize, channelHandleList_.size());
    return HCCL_SUCCESS;
}

HcclResult CollCommAicpu::Clean()
{
    u32 skippedNum = 0;
    u32 failedNum = 0;
    for (ChannelHandle handle : channelHandleList_) {
        ChannelHandle h = handle;
        // ctx 模式下 handle 为 ctxPtr，解包为 deviceChannel（transport 指针）
        HcclResult unwrapRet = UnwrapChannelHandle(h);
        if (unwrapRet != HCCL_SUCCESS) {
            skippedNum++;
            HCCL_WARNING(
                "[%s]group[%s] unwrap channel handle fail, handle[0x%llx], ret[%d], skip", __func__,
                identifier_.c_str(), static_cast<unsigned long long>(h), unwrapRet);
            continue;
        }
        // 解包仅校验 ctx 头部，句柄可能悬垂；未在册跳过，尽力清完其余通道
        if (!IsValidLiteTransportHandle(h)) {
            skippedNum++;
            continue;
        }
        auto* transport = ReinterpretAs<Hccl::BaseTransportLiteImpl*>(h);
        HcclResult ret = transport->Clean();
        if (ret != HCCL_SUCCESS) {
            failedNum++;
            HCCL_WARNING(
                "[NsRecovery][%s]group[%s] clean transport fail, handle[0x%llx], ret[%d]", __func__,
                identifier_.c_str(), static_cast<unsigned long long>(h), ret);
        }
    }
    HCCL_INFO(
        "[NsRecovery][%s]group[%s], clean transport num[%zu], skipped num[%u], unfinished num[%u]", __func__,
        identifier_.c_str(), channelHandleList_.size(), skippedNum, failedNum);
    return HCCL_SUCCESS;
}

hccl::NsRecoveryLitePtr CollCommAicpu::GetNsRecoveryLitePtr() { return nsRecoveryLitePtr_; }

HcclResult CollCommAicpu::CheckIndOpExecStatus(bool timeout)
{
    hcomm::OpRetryKfcCommand cmd{hcomm::OpRetryKfcCommand::NONE};
    HcclResult ret = HCCL_SUCCESS;
    hccl::OpRetryFlag retryVal = hccl::FLAG_NO_RETRY;
    if (commRetryEnable_) {
        HcclChannelUrmaRes* channelInfo = nullptr;
        ret = opRetryLite_.OpRetryGetCmd(cmd, &channelInfo);
        CHK_PRT_RET(
            ret != HCCL_SUCCESS,
            HCCL_ERROR("[%s]comm[%s] opRetryGetCmd fail, ret[%d]", __func__, identifier_.c_str(), ret),
            HCCL_E_INTERNAL);
        retryVal = opRetryLite_.GetRetryFlag();
    }
    if (UNLIKELY(timeout)) {
        HCCL_ERROR("[%s]comm[%s] op launch timeout, print taskException", __func__, identifier_.c_str());
        hcomm::HcclCommTaskExceptionLite::GetInstance().PrintCommTaskException(this);
        hcomm::HcclCommTaskExceptionLite::GetInstance().PrintAllCommTaskException();
        return HCCL_E_INTERNAL;
    } else if (UNLIKELY(commStatus_ == HCCL_COMM_STATUS_SUSPENDING || retryVal == hccl::FLAG_RETRYING)) {
        // 发生task exception, 触发ns快恢 或者 算子重执行
        HCCL_WARNING(
            "[%s]comm[%s] commStatus[%d] is suspending (retryValue[%u])", __func__, identifier_.c_str(), commStatus_,
            retryVal);
        return HCCL_E_SUSPENDING;
    } else if (UNLIKELY(commStatus_ != HCCL_COMM_STATUS_READY && commStatus_ != HCCL_COMM_STATUS_OP_RETRYING)) {
        // 注意: 通信域处于算子重执行状态下, 也是合理的算子执行状态
        HCCL_ERROR(
            "[%s]comm[%s] commStatus[%d] is not ready or retrying, return fail", __func__, identifier_.c_str(),
            commStatus_);
        return HCCL_E_INTERNAL;
    } else if (UNLIKELY(ret == HCCL_SUCCESS && cmd == hcomm::OpRetryKfcCommand::OPRETRY_STOP_LAUNCH)) {
        HCCL_WARNING(
            "[%s]comm[%s] is suspending because of cmd[%d]", __func__, identifier_.c_str(), static_cast<int>(cmd));

        // 如果使能重执行, 尝试标记retry flag为重执行状态
        if (commRetryEnable_) {
            const auto startTime = std::chrono::steady_clock::now();
            while (!opRetryLite_.TryMarkRetrying()) {
                if (UNLIKELY(
                        std::chrono::steady_clock::now() - startTime
                        >= std::chrono::milliseconds(hccl::OpRetryLite::RETRY_STATE_WAIT_TIMEOUT_MS))) {
                    HCCL_ERROR(
                        "[%s] wait background query timeout[%u ms], retryFlag[%u], comm[%s]; "
                        "background exec status: %s",
                        __func__, hccl::OpRetryLite::RETRY_STATE_WAIT_TIMEOUT_MS, opRetryLite_.GetRetryFlag(),
                        identifier_.c_str(), opRetryLite_.GetBackgroundLiteStatusStr().c_str());
                    return HCCL_E_TIMEOUT;
                }
                // 注意: CheckIndOpExecStatus由aicpu kernel下发SQE时调用, 检查通信域状态, 确认是否继续下发;
                // 当前分支接收到STOP_LAUNCH命令, 说明已有其他卡故障, 应尽快进入重执行流程, 不要yield让核避免阻塞重执行;
                // 与Resume不同 (Resume时aicpu kernel均退出, host单独下发kernel恢复通信域, 不存在阻塞问题).
            }
        }
        return HCCL_E_SUSPENDING;
    }
    return HCCL_SUCCESS;
}

HcclResult CollCommAicpu::BackGroundGetCmd(Hccl::KfcCommand& cmd)
{
    CHK_SMART_PTR_NULL(kfcControlTransferH2D_);
    HcclResult ret = kfcControlTransferH2D_->Get(0, sizeof(Hccl::KfcCommand), reinterpret_cast<uint8_t*>(&cmd));
    CHK_PRT_RET(ret != HCCL_SUCCESS, HCCL_ERROR("[%s]fail, group[%s]", __func__, identifier_.c_str()), ret);
    return HCCL_SUCCESS;
}

HcclResult CollCommAicpu::BackGroundSetStatus(Hccl::KfcStatus state)
{
    Hccl::KfcExecStatus status;
    status.kfcStatus = state;
    HCCL_INFO("[%s]group[%s], state[%d]", __func__, identifier_.c_str(), static_cast<int>(state));
    HcclResult ret = kfcStatusTransferD2H_->Put(0, sizeof(status.kfcStatus), reinterpret_cast<uint8_t*>(&status));
    CHK_PRT_RET(ret != HCCL_SUCCESS, HCCL_ERROR("[%s]fail, group[%s]", __func__, identifier_.c_str()), ret);
    return HCCL_SUCCESS;
}

HcclResult CollCommAicpu::SendErrorMessageReportToHost(Hccl::ErrorMessageReport& errMsgInfo)
{
    CHK_SMART_PTR_NULL(kfcStatusTransferD2H_);
    CHK_RET(kfcStatusTransferD2H_->Put(
        sizeof(Hccl::KfcStatus) + sizeof(Hccl::KfcErrType), sizeof(errMsgInfo),
        reinterpret_cast<uint8_t*>(&errMsgInfo)));
    return HCCL_SUCCESS;
}

HcclResult CollCommAicpu::RegisterProfCallBack() { return Hccl::DfxRegisterProfCallBack(); }

u32 CollCommAicpu::UpdateIndex() { return index_ += 1; }

HcclResult CollCommAicpu::CalcRetryableOpExecIndex(HcclCcKernelParam* opUnfoldParam, u32& opIndex)
{
    s32 commIndex = 0;
    // 用于重执行和taskException打印的算子计数，bsr/sendrecv/其他算子分别计数
    if (opUnfoldParam->cmdType == HcclCMDType::HCCL_CMD_BATCH_SEND_RECV) {
        commIndex = -1; // batchSendRecv使用 key = -1
    } else if (
        opUnfoldParam->cmdType == HcclCMDType::HCCL_CMD_SEND
        || opUnfoldParam->cmdType == HcclCMDType::HCCL_CMD_RECEIVE) {
        commIndex = opUnfoldParam->sendRecvRemoteRank;
    } else {
        commIndex = opUnfoldParam->userRank;
    }

    auto it = opExecIndexMap_.find(commIndex);
    if (it != opExecIndexMap_.end()) {
        // 编号从 1 开始，返回 0 表示计数已耗尽。
        CHK_PRT_RET(
            it->second == UINT32_MAX,
            HCCL_ERROR("[%s] op index exhausted, group[%s], commIndex[%d]", __func__, identifier_.c_str(), commIndex),
            HCCL_E_INTERNAL);
        opIndex = ++(it->second);
    } else {
        opExecIndexMap_.insert({commIndex, 1});
        opIndex = 1;
    }

    HCCL_DEBUG(
        "%s tag:%s opType:%u commIndex:%d opIndex:%u index_:%u", __func__, opUnfoldParam->tag, opUnfoldParam->cmdType,
        commIndex, opIndex, index_);
    return HCCL_SUCCESS;
}

HcclResult CollCommAicpu::InitDfxOpInfo(HcclDfxOpInfo* aicpuDfxInfo)
{
    HCCL_INFO(
        "[%s]group[%s], algTag[%s], profiling L0[%d], L1[%d]", __func__, identifier_.c_str(), aicpuDfxInfo->algTag,
        Hccl::DfxProfilingHandlerLite::GetInstance().GetProfL0State(),
        Hccl::DfxProfilingHandlerLite::GetInstance().GetProfL1State());

    Hccl::DfxDfxOpInfo newDfxOpInfo{};
    newDfxOpInfo.opType = static_cast<u8>(aicpuDfxInfo->opType);
    newDfxOpInfo.dataType = static_cast<u8>(aicpuDfxInfo->dataType);

    newDfxOpInfo.commHandle = this;
    newDfxOpInfo.count = aicpuDfxInfo->dataCount;
    newDfxOpInfo.srcAddr = aicpuDfxInfo->inputMemAddr;
    newDfxOpInfo.dstAddr = aicpuDfxInfo->outputMemAddr;
    newDfxOpInfo.srcSize = aicpuDfxInfo->inputMemSize;
    newDfxOpInfo.dstSize = aicpuDfxInfo->outputMemSize;
    newDfxOpInfo.opIndex = UpdateIndex();
    newDfxOpInfo.cpuWaitAicpuNotifyId = aicpuDfxInfo->cpuWaitAicpuNotifyId;
    newDfxOpInfo.opRetryEnable = aicpuDfxInfo->opRetryEnable;
    CHK_SAFETY_FUNC_RET(strncpy_s(
        newDfxOpInfo.opRetryDisableCause, sizeof(newDfxOpInfo.opRetryDisableCause), aicpuDfxInfo->opRetryDisableCause,
        sizeof(newDfxOpInfo.opRetryDisableCause) - 1));
    newDfxOpInfo.algType = static_cast<u8>(Hccl::AlgTypeVal::ALG_TYPE_NOT_SPECIFIED);
    auto algTagLen = strnlen(aicpuDfxInfo->algTag, sizeof(newDfxOpInfo.algTag) - 1);
    CHK_SAFETY_FUNC_RET(
        memcpy_s(newDfxOpInfo.algTag, sizeof(newDfxOpInfo.algTag) - 1, aicpuDfxInfo->algTag, algTagLen));

    (void)WriteOpIndexToTaskExpMem(newDfxOpInfo.opIndex);
    // P2P 的 Wait 和 Record 在 AICPU TS 线程上执行，算法标签为空，不更新信息
    if (algTagLen != 0) {
        ++dpuOpIndex_;
        UpdateCpuDeviceThreadDfxInfo(dpuOpIndex_, newDfxOpInfo.cpuWaitAicpuNotifyId);
    }

    CHK_RET(dfx_.SetCurrDfxOpInfo(&newDfxOpInfo));
    return HCCL_SUCCESS;
}

// 随 SQE 下发算子序和 cpuWaitAicpuNotifyId，异常回调使用失败任务提交时的上下文
void CollCommAicpu::UpdateCpuDeviceThreadDfxInfo(u32 opIndex, u32 cpuWaitAicpuNotifyId)
{
    CommEngineResAicpuMgr* resMgr = GetCommEngineResMgr();
    if (resMgr == nullptr) {
        return;
    }
    std::shared_lock<std::shared_mutex> threadRwlock(resMgr->GetThreadMutex());
    for (const ThreadHandle handle : resMgr->GetAllCpuDeviceThread()) {
        std::shared_ptr<hccl::CpuDeviceThread> entity = FindCpuDeviceThread(handle);
        if (entity != nullptr) {
            entity->SetDfxOpInfo(opIndex, cpuWaitAicpuNotifyId);
        }
    }
}

HcclResult CollCommAicpu::WriteOpIndexToTaskExpMem(u32 opIndex)
{
    auto taskExpDevMem = dfx_.GetTaskExpDevMem();
    if (taskExpDevMem == nullptr) {
        return HCCL_SUCCESS;
    }
    constexpr u32 OPINDEX_OFFSET = 5;
    auto memRet = memcpy_s(static_cast<uint8_t*>(taskExpDevMem) + OPINDEX_OFFSET, sizeof(u32), &opIndex, sizeof(u32));
    if (memRet != EOK) {
        HCCL_ERROR("[%s] write opIndex[%u] to DPUTASKEXCEPTION failed, ret[%d]", __func__, opIndex, memRet);
        return HCCL_E_MEMORY;
    }
    return HCCL_SUCCESS;
}

HcclResult CollCommAicpu::ProfilingReportDeviceOp()
{
    hccl::HcclCommDfxLite* hcclCommDfxLite = GetHcclCommDfxLite();
    CHK_PTR_NULL(hcclCommDfxLite);
    auto* currDfxOpInfo = static_cast<const Hccl::DfxDfxOpInfo*>(hcclCommDfxLite->GetLatestDfxOpInfo());
    if (currDfxOpInfo == nullptr) {
        HCCL_WARNING("[%s] no op info registered, skip ProfilingReportDeviceOp.", __func__);
        return HCCL_SUCCESS;
    }

    const auto& threads = commEngineResMgr_->GetAllThread();
    hcclCommDfxLite->ReportAllTasks(threads);
    EXCEPTION_CATCH(
        Hccl::DfxProfilingHandlerLite::GetInstance().ReportHcclOpInfo(
            *currDfxOpInfo, hcclCommDfxLite->GetDfxCommContext()),
        return HCCL_E_INTERNAL);
    return HCCL_SUCCESS;
}

HcclResult CollCommAicpu::UpdateTask()
{
    CHK_RET(dfx_.UpdateProfStat());
    return HCCL_SUCCESS;
}

hccl::HcclCommAicpu* CollCommAicpu::GetLegacy910CollComm() { return legacy910CollComm_.first.get(); }

void CollCommAicpu::SetLegacy910CollComm(std::shared_ptr<hccl::HcclCommAicpu> comm)
{
    legacy910CollComm_.first = std::move(comm);
}

bool CollCommAicpu::IsLegacy910CollCommBusy() { return legacy910CollComm_.second.load(); }

void CollCommAicpu::SetLegacy910CollCommBusy(bool busy) { legacy910CollComm_.second.store(busy); }
