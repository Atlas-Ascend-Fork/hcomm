/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef HCCL_COMM_OP_RETRY_HOST_CONTROLLER_H
#define HCCL_COMM_OP_RETRY_HOST_CONTROLLER_H

#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "hdc_pub.h"
#include "op_retry_config_parser.h"
#include "op_retry_manager.h"

namespace hccl {
class RankGraph;
}

namespace hcomm {
struct OpRetryHostInitParam {
    CollCommConnections commConnections{};
    std::string commId;
    u32 rankId{0};
    s32 deviceLogicId{0};
    u32 rankSize{0};
    u32 opExpansionMode{0};
    s32 linkTimeout{0};
    hccl::RankGraph* rankGraph{nullptr};
    // 以下通信域不支持重执行：静态扩缩容派生域、scalable多root域、无原通信域直接扩容的新rank域。
    bool isNonRetryableComm{false};
    OpRetryConfig opRetryConfig{};
};

class OpRetryHostController {
public:
    OpRetryHostController() = default;
    ~OpRetryHostController() = default;

    HcclResult InitHDCommunicateForOpRetry(s32 deviceLogicId, const std::string& commId);
    // 先初始化 H2D/D2H 通道；返回成功后以 IsCommRetryEnabled() 为准。
    HcclResult InitOpRetry(const OpRetryHostInitParam& param);
    void DeInitOpRetry();
    HcclResult GetHDCommunicateForOpRetry(
        hccl::HDCommunicateParams& controlTransferH2DParams, hccl::HDCommunicateParams& statusTransferD2HParams) const;
    HcclResult UpdateThreadRes(const std::vector<std::shared_ptr<hccl::Thread>>& newThreads);
    HcclResult UpdateChannelRes(
        const ChannelHandle* newDeviceChannelHandleList, const ChannelHandle* newHostChannelHandleList,
        uint32_t channelNum);
    HcclResult SetChannelStatus(const std::vector<ChannelHandle>& hostChannelHandles, bool statusStop) const;
    // 以下两个接口在重执行启用时会阻塞等待状态切换。
    HcclResult CheckSetRetryStateToWaitResume();
    HcclResult CheckExitWaitResumeState();

    bool IsCommRetryEnabled() const;
    HcclResult GetCommRetryDisableCause(char* cause, u32 causeLen) const;
    u32 GetRetryHoldTime() const { return config_.retryHoldTime; }
    u32 GetRetryIntervalTime() const { return config_.retryIntervalTime; }
    bool IsDeInited() const;

private:
    HcclResult
    UpdateCommRetryEnable(CollCommConnections& commConnections, Hccl::IpAddress& hostIp, Hccl::IpAddress& devIp);
    HcclResult GetLocalHostAndDeviceIp(
        CollCommConnections& commConnections, Hccl::IpAddress& hostIp, Hccl::IpAddress& devIp) const;

    OpRetryConfig config_;
    // 保护重执行开关、状态机及资源容器，确保DeInit与资源更新/状态检查不会并发访问已释放对象。
    mutable std::mutex opRetryMutex_;
    std::unique_ptr<OpRetryManager> opRetryManager_{nullptr};
    std::shared_ptr<OpRetryThreadRes> opRetryThreadResPtr_{nullptr};
    std::shared_ptr<OpRetryChannelRes> opRetryHostChannelResPtr_{nullptr};
    std::shared_ptr<OpRetryChannelRes> opRetryDeviceChannelResPtr_{nullptr};
    std::shared_ptr<hccl::HDCommunicate> opRetryControlTransferH2D_{nullptr};
    std::shared_ptr<hccl::HDCommunicate> opRetryStatusTransferD2H_{nullptr};
    std::string commId_;
    hccl::RankGraph* rankGraph_{nullptr};
    u32 opExpansionMode_{0};
    bool isRoot_{false};
};
} // namespace hcomm

#endif // HCCL_COMM_OP_RETRY_HOST_CONTROLLER_H
