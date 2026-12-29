/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OP_RETRY_AICPU_HDC_HANDLER_H
#define OP_RETRY_AICPU_HDC_HANDLER_H

#include "hdc_pub.h"
#include "channel_param.h"
#include "op_retry_common_def.h"

namespace hccl {

class AicpuOpRetryHdcHandler {
public:
    AicpuOpRetryHdcHandler(
        const std::shared_ptr<HDCommunicate>& h2dTransfer, const std::shared_ptr<HDCommunicate>& d2hTransfer);
    ~AicpuOpRetryHdcHandler() = default;

    HcclResult GetKfcCommand(hcomm::OpRetryKfcCommand& cmd);
    HcclResult GetChannelInfo(HcclChannelUrmaRes*& channelInfo);
    HcclResult SetKfcExecStatus(
        hcomm::OpRetryKfcStatus state, hcomm::OpRetryKfcErrType errorCode, const hcomm::KfcRetryInfo& retryInfo);

private:
    std::shared_ptr<HDCommunicate> h2dTransfer_{nullptr};
    std::shared_ptr<HDCommunicate> d2hTransfer_{nullptr};
    hcomm::OpRetryKfcCommand lastCmd_{hcomm::OpRetryKfcCommand::NONE};
};

} // namespace hccl

#endif // OP_RETRY_AICPU_HDC_HANDLER_H
