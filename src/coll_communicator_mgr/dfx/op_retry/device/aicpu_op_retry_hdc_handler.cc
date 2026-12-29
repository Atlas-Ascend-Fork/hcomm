/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aicpu_op_retry_hdc_handler.h"
#include "log.h"

namespace hccl {

AicpuOpRetryHdcHandler::AicpuOpRetryHdcHandler(
    const std::shared_ptr<HDCommunicate>& h2dTransfer, const std::shared_ptr<HDCommunicate>& d2hTransfer)
    : h2dTransfer_(h2dTransfer),
      d2hTransfer_(d2hTransfer)
{}

HcclResult AicpuOpRetryHdcHandler::GetKfcCommand(hcomm::OpRetryKfcCommand& cmd)
{
    CHK_SMART_PTR_NULL(h2dTransfer_);
    auto ret = h2dTransfer_->Get(0, sizeof(hcomm::OpRetryKfcCommand), reinterpret_cast<uint8_t*>(&cmd));
    if (ret != HcclResult::HCCL_SUCCESS) {
        HCCL_ERROR("[AicpuOpRetryHdcHandler][GetKfcCommand] h2dTransfer Get fail, ret[%d]", ret);
        return ret;
    }
    if (lastCmd_ != cmd) {
        HCCL_INFO(
            "[AicpuOpRetryHdcHandler][GetKfcCommand] Get new OpRetryKfcCommand[%d], last OpRetryKfcCommand[%d]",
            static_cast<int>(cmd), static_cast<int>(lastCmd_));
        lastCmd_ = cmd;
    }
    return HCCL_SUCCESS;
}

HcclResult AicpuOpRetryHdcHandler::GetChannelInfo(HcclChannelUrmaRes*& channelInfo)
{
    CHK_SMART_PTR_NULL(h2dTransfer_);
    uint64_t channelUrmaResAddrVal = 0;
    HcclResult ret = h2dTransfer_->Get(
        sizeof(hcomm::OpRetryKfcCommand), sizeof(uint64_t), reinterpret_cast<uint8_t*>(&channelUrmaResAddrVal));
    if (ret != HcclResult::HCCL_SUCCESS) {
        HCCL_ERROR("[AicpuOpRetryHdcHandler][GetChannelInfo] h2dTransfer Get fail, ret[%d]", ret);
        return ret;
    }
    channelInfo = reinterpret_cast<HcclChannelUrmaRes*>(channelUrmaResAddrVal);
    if (channelInfo == nullptr) {
        HCCL_ERROR("[AicpuOpRetryHdcHandler][GetChannelInfo] channelInfo addr is null after read from h2d");
        return HCCL_E_PTR;
    }
    return HCCL_SUCCESS;
}

HcclResult AicpuOpRetryHdcHandler::SetKfcExecStatus(
    hcomm::OpRetryKfcStatus state, hcomm::OpRetryKfcErrType errorCode, const hcomm::KfcRetryInfo& retryInfo)
{
    CHK_SMART_PTR_NULL(d2hTransfer_);
    hcomm::OpRetryKfcExecStatus status{};
    status.kfcStatus = state;
    status.kfcError = errorCode;
    status.kfcRetryInfo = retryInfo;
    HCCL_INFO(
        "[AicpuOpRetryHdcHandler][SetKfcExecStatus] SetKfcExecStatus: state[%d], errorCode[%d]",
        static_cast<int>(state), static_cast<int>(errorCode));
    HcclResult ret = d2hTransfer_->Put(0, sizeof(hcomm::OpRetryKfcExecStatus), reinterpret_cast<uint8_t*>(&status));
    if (ret != HcclResult::HCCL_SUCCESS) {
        HCCL_ERROR("[AicpuOpRetryHdcHandler][SetKfcExecStatus] d2hTransfer Put fail, ret[%d]", ret);
    }
    return ret;
}

} // namespace hccl
