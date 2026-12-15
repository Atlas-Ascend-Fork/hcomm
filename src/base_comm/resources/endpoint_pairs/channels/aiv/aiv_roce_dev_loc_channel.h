/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AIV_ROCE_DEV_LOC_CHANNEL_H
#define AIV_ROCE_DEV_LOC_CHANNEL_H

#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include <chrono>
#include <future>
#include <mutex>
#include "acl/acl_rt.h"
#include "hccl_dispatcher_ctx.h"
#include "hccl_socket.h"
#include "mem_device_pub.h"
#include "transport_pub.h"
#include "../channel.h"
#include "aicpu_ts_roce_reged_mem_mgr.h"
#include "aiv_channel_entity.h"

namespace hcomm {

class AicpuTsRoceEndpoint;

/**
 * @note 职责：AIV 引擎（A2/A3）RoCE 通道，与 AicpuTsRoceDevLocChannel 平级派生（均继承 Channel），独立实现
 *       AIV 所需的建联、初始化、状态推进与销毁控制链路；AIV 模式不使用 notify。
 *       transport 就绪后由 host 导出设备侧 ChannelEntity：SQ/CQ 取自 transport 队列信息，
 *       buffer 取自  强类型接口。
 * @note channelKind 取 AIV_ROCE（与 AivRoceHostLocChannel 一致）：AIV 通道走通用 kernel 启动路径，
 *       由 hostEntity 内容区分 HostLoc/DevLoc，不沿用 AICPU_TS_ROCE_DEV_LOC。
 */
class AivRoceDevLocChannel final : public Channel, public IAivHostEntitySource {
public:
    AivRoceDevLocChannel(EndpointHandle endpointHandle, const HcommChannelDesc& channelDesc, CommEngine engine);
    ~AivRoceDevLocChannel() override;
    ChannelStatus GetStatus() override;
    HcclResult GetNotifyNum(uint32_t* notifyNum) const override;
    HcclResult GetRemoteMems(uint32_t* memNum, CommMem** remoteMem, char*** memInfos) override;
    IChannelEntity* GetChannelEntity() override { return &aivEntity_; }

    // IAivHostEntitySource
    bool IsChannelReady() override { return GetStatus() == ChannelStatus::READY; }
    HcclResult GetHostEntityCapacity(
        uint32_t& localBufferNum, uint32_t& remoteBufferNum, uint32_t& sqNum, uint32_t& cqNum) override;
    HcclResult BuildHostEntity(
        ChannelEntity& hostEntity, std::vector<RegedBufferEntity>& locBufList,
        std::vector<RegedBufferEntity>& rmtBufList, std::vector<SqContext>& sqList,
        std::vector<CqContext>& cqList) override;
    hccl::Transport* GetTransportPtr() const { return transport_.get(); }

protected:
    HcclResult ParseInputParam() override;
    HcclResult ConfigureChannelTransport(hccl::MachinePara&);

private:
    HcclResult DecideSocketRole() override;
    HcclResult StartListen() override;
    HcclResult BuildSocket() override;
    HcclResult BuildDataSocket();
    HcclResult BuildClientDataSocket(
        HcclNetDevCtx netDevCtx, const hccl::HcclIpAddress& remoteIp, uint32_t port, const std::string& socketTag);
    HcclResult BuildServerDataSocket(
        AicpuTsRoceEndpoint* roceEp, const hccl::HcclIpAddress& remoteIp, uint32_t port, const std::string& socketTag);
    HcclResult BuildDispatcherAndTransport();
    HcclResult AssignDispatcherCommId();
    HcclResult EnsureDispatcherCtx(u32 devPhyId);
    HcclResult ConfigureMachineParaForTransport();
    void ConfigureTransportParaForRoce();
    HcclResult CreateAndInitTransport(HcclDispatcher dispatcher);
    HcclResult BuildSocketTagName(std::string& outTag) const;
    ChannelStatus PollTransport();
    std::mutex statusMutex_;
    std::future<HcclResult> transportInit_;
    std::vector<RoceMemDetails> localMds_;

    bool IsClientRole() const noexcept { return !local_.isSocketServer; }
    const char* SocketRoleTag() const noexcept { return IsClientRole() ? "client" : "server"; }
    AivHostEntityChannelEntity aivEntity_{*this};

    std::unique_ptr<hccl::NotifyPool> notifyPool_{};
    std::shared_ptr<hccl::HcclSocket> dataSocket_{};
    std::string dispatcherCommId_{};
    DispatcherCtxPtr dispatcherCtx_{nullptr};
    bool ownsDispatcherCtx_{false};
    hccl::MachinePara machinePara_{};
    hccl::TransportPara transportPara_{};
    std::unique_ptr<hccl::Transport> transport_{};

    enum class RoceStatus {
        INIT,              // 初始状态
        SOCKET_CONNECTING, // Socket正在连接
        SOCKET_OK,         // Socket建立连接
        READY,             // Dispatcher + Transport初始化完成
        FAILED             // 建链失败
    };
    bool inited_{false};
    RoceStatus roceStatus_{RoceStatus::INIT};
};

} // namespace hcomm

#endif // AIV_ROCE_DEV_LOC_CHANNEL_H
