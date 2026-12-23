/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef HCCL_COMM_OP_RETRY_BASE_H
#define HCCL_COMM_OP_RETRY_BASE_H

#include <algorithm>
#include <atomic>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "op_retry_host_def.h"
#include "socket.h"
#include "hdc_pub.h" // 注意: CollCommAicpu使用的HDC资源由CollComm创建, 使用的是hdc_pub.h下的hccl::HDCommunicate
#include "exception_util.h"
#include "adapter_rts_common.h"
#include "endpoint_pair/channel/channel_process_pub.h"

namespace hcomm {
constexpr u32 OP_RETRY_WAIT_AICPU_TIMEOUT = 5;            // 等待Aicpu的时长, 单位s
constexpr u32 OP_RETRY_POLL_AICPU_ERROR_INTERVAL = 1;     // 正常状态轮询Aicpu错误码的间隔, 单位s
constexpr u32 OP_RETRY_POLL_RDMA_ERROR_INTERVAL = 1;      // 正常状态轮询RDMA错误码的间隔, 单位s
constexpr u32 OP_RETRY_POLL_AICPU_STATE_INTERVAL = 10000; // 重执行状态轮询Aicpu状态的间隔, 单位us
constexpr u32 OP_RETRY_SEND_RECV_TIMEOUT = 200;           // 发送和接收的超时时间, 单位s
constexpr u32 OP_RETRY_SEND_RECV_INTERVAL = 10000;        // 发送和接收的间隔时间, 单位us
constexpr u32 OP_RETRY_KEEP_INTERVAL = 1;                 // 保活时间间隔, 单位s
constexpr u32 OP_RETRY_RUNNING_POLL_INTERVAL = 100000;    // 重执行状态轮询状态的间隔, 单位us
constexpr u32 TIME_MS_TO_US = 1000;

// 重执行初始化需要用到的参数
struct OpRetryAgentParam {
    std::string group = ""; // 通信域ID (默认为rootHandle.identifier, 或者使用commConfig中指定的commName if any)
    std::shared_ptr<Hccl::Socket> agentConnection = nullptr;
    std::shared_ptr<hccl::HDCommunicate> h2dPtr = nullptr;
    std::shared_ptr<hccl::HDCommunicate> d2hPtr = nullptr;
    std::shared_ptr<OpRetryThreadRes> opRetryThreadResPtr = nullptr;         // AICPU main/slave streams
    std::shared_ptr<OpRetryChannelRes> opRetryHostChannelResPtr = nullptr;   // AICPU host channels
    std::shared_ptr<OpRetryChannelRes> opRetryDeviceChannelResPtr = nullptr; // AICPU device channels

    // Stop/Resume Transport阶段清理/恢复Host Channel
    std::function<HcclResult(const std::vector<ChannelHandle>&, bool)> setChannelStatusCallback = nullptr;

    // 注意: A5暂不支持RDMA停止恢复transport/跨超借轨/BSR算子, 因此注释以下变量
    // OpRetrySetTransportStatusCallback setTransportStatusCallback;
    // OpRetrySetTransportResumeStatusCallBack setTransportResumeStatusCallback;
    // OpRetryGetSwitchRanksCallback getSwitchRanksCallback;
    // bool isEnableBackupLink;

    bool isEnableUbSdmaRetry = false; // 来自HcclCommConfig或者EnvOpRetryConfig的L0||L1使能flag
    OpRetryAgentInfo agentInfo;
};

// 注意: A5算子重执行暂不支持跨超借轨, 这里只保留cmd用于server-agent交互以及日志打印
// 后续如需适配, 参考A5 opretry_base.h struct LinkPortStatus
struct LinkPortStatus {
    u32 cmd = LINK_PORT_STATUS_CMD; // 表示LinkPortStatus为agent-to-server link port status
};

// server持有每个agent对应的HcclAgentInfo
using HcclAgentInfo = struct HcclAgentInfoDef {
    std::shared_ptr<Hccl::Socket> socket{nullptr}; // server连接该agent的socket
    AgentRetryInfo agentRetryInfo;                 // agent上报给server的localRetryInfo
    LinkPortStatus linkPortStatus;
};

class RetryContext;

// 状态基类
class OpRetryBase {
public:
    virtual HcclResult Handle(RetryContext* retryCtx);
    virtual HcclResult ProcessEvent(RetryContext* retryCtx) = 0;
    virtual HcclResult ProcessError(RetryContext* retryCtx) = 0;

    OpRetryBase() {};
    virtual ~OpRetryBase() {
        // 注意: channelsDeviceMemPtr_是RetryCtx的成员变量, RetryCtx析构时会自动销毁,
        // 这里无需调用ReleaseChannelsDeviceMem
    };

protected:
    /* server-agent 交互 */
    // agent向server发送数据
    HcclResult IssueResponse(
        RetryContext* retryCtx, std::shared_ptr<Hccl::Socket> socket, AgentRetryInfo& retryInfo, s32 linkTimeout);
    // server等待agent回复
    HcclResult WaitResponse(
        RetryContext* retryCtx, std::shared_ptr<Hccl::Socket> socket, AgentRetryInfo& retryInfo, s32 linkTimeout);

    // server向agent发送命令
    HcclResult
    IssueCommand(RetryContext* retryCtx, std::shared_ptr<Hccl::Socket> socket, RetryCommand command, s32 linkTimeout);
    HcclResult WaitCommand( // agent轮询命令
        RetryContext* retryCtx, std::shared_ptr<Hccl::Socket> socket, RetryCommand& command, s32 linkTimeout);

    // server向agent发送命令, 携带opid
    HcclResult IssueCommandWithOpId(
        RetryContext* retryCtx, std::shared_ptr<Hccl::Socket> socket, RetryCommandInfo& commandInfo, s32 linkTimeout);
    // agent轮询命令, 携带opid
    HcclResult WaitCommandWithOpId(
        RetryContext* retryCtx, std::shared_ptr<Hccl::Socket> socket, RetryCommandInfo& commandInfo, s32 linkTimeout);

    // agent向server发送当前网口情况 (A5只用于告知HCCS换链等待完成, 不包括主备网口信息, 即空LinkPortStatus)
    HcclResult IssueLinkPortCheckResult(
        RetryContext* retryCtx, std::shared_ptr<Hccl::Socket> socket, LinkPortStatus& linkPortStatus, s32 linkTimeout);
    // server接收当前网口情况 (A5只用于告知HCCS换链等待完成, 不包括主备网口信息, 即空LinkPortStatus)
    HcclResult WaitLinkPortCheckResult(
        RetryContext* retryCtx, std::shared_ptr<Hccl::Socket> socket, LinkPortStatus& linkPortStatus, s32 linkTimeout);

    // 注意: A5算子重执行暂不支持跨超借轨, 因此无需实现以下函数 (后续如需适配, 参考A3 opretry_base.cc):
    // (i) InitChangeLinkInfo用于agent初始化借轨信息;
    // (ii) IssueChangeLink用于server向agent发送借轨信息;
    // (iii) WaitChangeLink用于agent轮询借轨信息;
    // (iv) SetOpChangeLinkInfo用于agent向device发送借轨信息

    // 注意: A5算子重执行暂不支持主动借轨, 因此无需实现以下函数 (后续如需适配, 参考A3 opretry_base.cc):
    // (i) GetSwitchRanks用于agent获取SwitchRanks等信息;
    // (ii) IssueActiveSwitchInfo用于agent向server发送主动借轨信息;
    // (iii) WaitActiveSwitchInfo用于server收到主动借轨信息;
    // (iv) RecvActiveSwitchInfo用于server处理收到主动借轨信息函数;

    /* 校验 */
    HcclResult CheckRetryInfo(RetryContext& retryCtx); // 校验收到的N个RetryInfo
    HcclResult GetRetryInfo(RetryContext* retryCtx, AgentRetryInfo& retryInfo);

    /* agent-device 交互 */
    HcclResult GetOpExecInfo(std::shared_ptr<hccl::HDCommunicate> hdcPtr, hcomm::OpRetryKfcExecStatus& opInfo);
    HcclResult SetOpExecCmd(std::shared_ptr<hccl::HDCommunicate> hdcPtr, hcomm::OpRetryKfcCommand opCmd);
    // Resume阶段将aicpu host channels序列化后的HcclChannelUrmaRes HBM地址写入重执行H2D通道对应位置
    HcclResult SetChannelUrmaResAddr(std::shared_ptr<hccl::HDCommunicate> hdcPtr, void* channelUrmaResAddr);
    // Host侧统一释放resume transport阶段创建的AicpuChannelPackDeviceMem (即aicpu channels resume相关的DeviceMem)
    HcclResult ReleaseChannelsDeviceMem(RetryContext* retryCtx);
    HcclResult SetOpExecCmdWithOpId(
        std::shared_ptr<hccl::HDCommunicate> hdcPtr, hcomm::OpRetryKfcCommand opCmd, HcclOpIdentifier& opId);
    // 对应A3 opretry_base.cc中的ClearStreamWithOpId
    HcclResult ClearThreadWithOpId(
        RetryContext* retryCtx, HcclRtStreamClearStep clearStep, HcclOpIdentifier& opId, HcclOpIdentifier& curOpId);
    HcclResult SetChannelStatusForStop(RetryContext* retryCtx);   // StopTransport阶段清理aicpu host channels
    HcclResult SetChannelStatusForResume(RetryContext* retryCtx); // ResumeTransport阶段恢复aicpu host channels
    HcclResult ResetNotify(RetryContext* retryCtx);               // 重置notify
    HcclResult
    GetLinkPortStatus(RetryContext* retryCtx, LinkPortStatus& linkPortStatus, bool isGetGroupAllRemoteRank = false);

    // 注意: A5暂不支持RDMA停止恢复transport/跨超借轨/BSR算子, 因此无需实现SetTransportStatusForStop/Resume
    // (原用于STOP_TRANSPORT/RESUME_TRANSPORT状态) (后续如需适配, 参考A3 opretry_base.cc)

    // 注意: A5算子重执行暂不支持BSR算子, 因此无需实现Set/GetBsrOpId用于获取batchsendrecv rdma重执行时的故障信息;
    // 后续如需适配, 参考A3 opretry_base.cc

    // private:
    // 阻塞式发送 && 非阻塞式接收, 接口内部不报错, 返回值在上层判断并打印日志, 避免未进入重执行时出现ERROR日志
    HcclResult Send(
        RetryContext* retryCtx, std::shared_ptr<Hccl::Socket> socket, void* data, u64 size, s32 linkTimeout,
        const std::string& role);
    HcclResult Recv(
        RetryContext* retryCtx, std::shared_ptr<Hccl::Socket> socket, void* data, u64 size, s32 linkTimeout,
        const std::string& role);

    // 判断本次send/recv是否因被禁用而跳过: 返回true时调用方须立即return HCCL_SUCCESS, 结束本次状态处理
    bool IsSendRecvSkipped(RetryContext* retryCtx, HcclResult ret, const char* func) const;

    HcclResult CheckOpName(const AgentRetryInfo& retryInfo1, const AgentRetryInfo& retryInfo2); // 校验算子一致
    HcclResult CheckMaxRetryCnt(const AgentRetryInfo& retryInfo, u32 retryMaxCnt);              // 校验重执行次数
    HcclResult CheckLinkStates(const AgentRetryInfo& retryInfo);                                // 校验link状态

    // 注意: A5当前尚未支持snapshot, 重执行状态机暂不需要实现CheckSnapshotStatus用于同步snapshot状态决定是否sleep
    // 后续如需适配, 参考A3 opretry_base.cc
};

class RetryContext {
public:
    // agent状态机初始化
    RetryContext(OpRetryAgentParam& param, std::shared_ptr<OpRetryBase> retryBase)
    {
        group_ = param.group;
        agentSocket_ = param.agentConnection;
        h2dPtr_ = param.h2dPtr;
        d2hPtr_ = param.d2hPtr;
        opRetryThreadResPtr_ = param.opRetryThreadResPtr;
        opRetryHostChannelResPtr_ = param.opRetryHostChannelResPtr;
        opRetryDeviceChannelResPtr_ = param.opRetryDeviceChannelResPtr;
        setChannelStatusCallback_ = param.setChannelStatusCallback;
        isEnableUbSdmaRetry_ = param.isEnableUbSdmaRetry;
        retryBase_ = retryBase;
        isRootRetryCtx_ = false;

        rankId_ = param.agentInfo.userRank;
        deviceLogicId_ = param.agentInfo.deviceLogicId;
        std::string dfxInfo = "deviceIP:" + std::string(param.agentInfo.deviceIP.GetIpStr())
                              + ", hostIP:" + std::string(param.agentInfo.hostIP.GetIpStr());
        const size_t copyLen = std::min(dfxInfo.size(), sizeof(localRetryInfo_.dfxIpInfo) - 1);
        int ret = memcpy_s(localRetryInfo_.dfxIpInfo, sizeof(localRetryInfo_.dfxIpInfo), dfxInfo.c_str(), copyLen);
        if (UNLIKELY(ret != EOK)) {
            Hccl::THROW<Hccl::InternalException>("RetryContext] memcpy_s dfxIpInfo failed");
        }
        localRetryInfo_.dfxIpInfo[copyLen] = '\0';

        retryMaxCnt_ = param.agentInfo.retryMaxCnt;
        linkTimeout_ = param.agentInfo.linkTimeout;
        retryIntervalTime_ = param.agentInfo.retryIntervalTime;
        retryHoldTime_ = param.agentInfo.retryHoldTime;
    }

    // server状态机初始化
    RetryContext(
        std::map<u32, std::shared_ptr<Hccl::Socket>>& sockets, std::shared_ptr<OpRetryBase> retryBase,
        const OpRetryAgentInfo& agentInfo)
    {
        retryBase_ = retryBase;
        isRootRetryCtx_ = true;
        for (auto it = sockets.begin(); it != sockets.end(); ++it) {
            HcclAgentInfo tempAgentInfo;
            tempAgentInfo.socket = it->second;
            serverSockets_.insert(std::make_pair(it->first, std::move(tempAgentInfo)));
        }

        rankId_ = agentInfo.userRank;
        deviceLogicId_ = agentInfo.deviceLogicId;
        std::string dfxInfo = "deviceIP:" + std::string(agentInfo.deviceIP.GetIpStr())
                              + ", hostIP:" + std::string(agentInfo.hostIP.GetIpStr());
        const size_t copyLen = std::min(dfxInfo.size(), sizeof(localRetryInfo_.dfxIpInfo) - 1);
        int ret = memcpy_s(localRetryInfo_.dfxIpInfo, sizeof(localRetryInfo_.dfxIpInfo), dfxInfo.c_str(), copyLen);
        if (UNLIKELY(ret != EOK)) {
            Hccl::THROW<Hccl::InternalException>("RetryContext] memcpy_s dfxIpInfo failed");
        }
        localRetryInfo_.dfxIpInfo[copyLen] = '\0';

        retryMaxCnt_ = agentInfo.retryMaxCnt;
        linkTimeout_ = agentInfo.linkTimeout;
        retryIntervalTime_ = agentInfo.retryIntervalTime;
        retryHoldTime_ = agentInfo.retryHoldTime;
    }

    RetryState GetRetryState() { return state_.load(); }

    inline const char* GetReadableCtxState() const { return GetReadableState(state_.load()); }

    inline void SetRetryState(RetryState nextState, std::shared_ptr<OpRetryBase> retryBase)
    {
        HCCL_RUN_INFO(
            "[OpRetry][%s]State Transfer, cur state %s, next state %s", GetOpRetryMachineType(),
            GetReadableState(state_.load()), GetReadableState(nextState));
        retryBase_ = retryBase;
        localRetryInfo_.retryState = nextState;
        state_.store(nextState);
    }

    // 设置是否直接退出send/recv循环状态，规避长时间阻塞，无法切换状态
    inline void SetEnableSendRecv(bool enable) { enableSendRecv_.store(enable); }
    inline bool IsEnableSendRecv() const { return enableSendRecv_.load(); }

    // 外部接口调用Request()
    HcclResult Request()
    {
        CHK_SMART_PTR_NULL(retryBase_);
        return retryBase_->Handle(this);
    }

    const char* GetOpRetryMachineType() const { return isRootRetryCtx_ ? "Server" : "Agent"; }

    bool IsRootRetryCtx() { return isRootRetryCtx_; }

    const char* GetDfxIpInfo() const { return localRetryInfo_.dfxIpInfo; }

    void ResetAgentState()
    {
        localRetryInfo_.opInfo.kfcError = hcomm::OpRetryKfcErrType::NONE;
        localRetryInfo_.isNeedReportOpRetryErr = false;
    }

    void ResetServerState()
    {
        errorRankList_.clear();
        needRetryServerRanks_.clear();
        isNeedReportOpRetryErr_ = false;
    }

    std::shared_ptr<hccl::HDCommunicate> GetH2dPtr() { return h2dPtr_; }

    std::shared_ptr<hccl::HDCommunicate> GetD2hPtr() { return d2hPtr_; }

    bool IsPaused() const { return isPaused_.load(); }

    inline u32 GetRankId() const { return rankId_; }

    // agent/server状态机共享信息

    AgentRetryInfo& GetAgentRetryInfo() { return localRetryInfo_; }

    HcclOpIdentifier& GetCurFaultOpId() { return curFaultOpId_; }

    inline u32 GetRetryMaxCnt() const { return retryMaxCnt_; }

    inline u32 GetRetryIntervalTime() const { return retryIntervalTime_; }

    inline u32 GetRetryHoldTime() const { return retryHoldTime_; }

    inline s32 GetLinkTimeout() const { return linkTimeout_; }

    inline std::string& GetGroup() { return group_; }

    // agent状态机储存信息

    inline std::shared_ptr<Hccl::Socket> GetAgentSocket() { return agentSocket_; }

    inline bool IsEnableUbSdmaRetry() { return isEnableUbSdmaRetry_; }

    inline LinkPortStatus& GetLinkPortStatus() { return linkPortStatus_; }

    inline bool IsAgentStateWaitResume() { return isAgentStateWaitResume_.load(); }

    inline void SetAgentStateWaitResume(bool waitResume) { isAgentStateWaitResume_.store(waitResume); }

    inline std::shared_ptr<OpRetryThreadRes> GetOpRetryThreadResPtr() { return opRetryThreadResPtr_; }

    // 用于Stop/Resume Transport阶段清理/恢复aicpu host channels
    inline std::shared_ptr<OpRetryChannelRes> GetOpRetryHostChannelResPtr() { return opRetryHostChannelResPtr_; }
    // 用于Resume Transport阶段, 将需要恢复的aicpu device channels通过H2D传给AICPU
    inline std::shared_ptr<OpRetryChannelRes> GetOpRetryDeviceChannelResPtr() { return opRetryDeviceChannelResPtr_; }

    inline AicpuChannelPackDeviceMem* GetChannelsDeviceMemPtrValue() { return channelsDeviceMemPtr_.get(); }

    inline HcclResult SetChannelsDeviceMemPtr(std::unique_ptr<AicpuChannelPackDeviceMem>& channelsDeviceMemPtr)
    {
        if (channelsDeviceMemPtr == nullptr) {
            HCCL_INFO(
                "[Host][OpRetry][Agent][%s] input channelsDeviceMemPtr is nullptr, "
                "no need to set channelsDeviceMemPtr_",
                __func__);
            return HCCL_SUCCESS;
        }

        // 先释放旧对象, 避免逐成员右值赋值覆盖已持有(ptr_ != nullptr && owner_ = true)的DeviceMem造成泄漏
        // 注意: OpRetryBase::SetChannelStatusForResume调用本函数前会手动清理上次resume遗留的DeviceMem,
        // 理论上这里不会再清理
        if (channelsDeviceMemPtr_.get() != nullptr) {
            HCCL_INFO("[Host][OpRetry][Agent][%s] reset old channelsDeviceMemPtr_", __func__);
            channelsDeviceMemPtr_.reset();
        }

        // 对AicpuChannelPackDeviceMem逐成员右值赋值, 内部每个DeviceMem走DeviceMem::operator=(DeviceMem&&)右值拷贝,
        // ptr_/size_/owner_搬移至channelsDeviceMemPtr_, 源对象置空, owner_ = true随之转移, reset()析构时自动hrtFree释放
        EXCEPTION_CATCH((channelsDeviceMemPtr_ = std::make_unique<AicpuChannelPackDeviceMem>()), return HCCL_E_PTR);
        *channelsDeviceMemPtr_ = std::move(*channelsDeviceMemPtr);

        return HCCL_SUCCESS;
    }

    inline void ResetChannelsDeviceMemPtr() { channelsDeviceMemPtr_.reset(); }

    inline const std::function<HcclResult(const std::vector<ChannelHandle>&, bool)>& GetSetChannelStatusCallback() const
    {
        return setChannelStatusCallback_;
    }

    // server状态机储存信息

    inline std::map<u32, HcclAgentInfo>& GetServerSockets() { return serverSockets_; }

    inline bool IsOpRetryQuit() { return isOpRetryQuit_.load(); }

    inline void SetOpRetryQuit(bool quit) { isOpRetryQuit_.store(quit); }

    inline std::vector<u32>& GetNeedRetryServerRanks() { return needRetryServerRanks_; }

    inline std::map<u32, HcclOpIdentifier>& GetErrorRankList() { return errorRankList_; }

    inline bool IsServerStateWaitResume() { return isServerStateWaitResume_.load(); }

    inline void SetServerStateWaitResume(bool waitResume) { isServerStateWaitResume_.store(waitResume); }

    inline bool IsNeedReportOpRetryErr() { return isNeedReportOpRetryErr_; }

    inline void SetNeedReportOpRetryErr(bool needReport) { isNeedReportOpRetryErr_ = needReport; }

private:
    /* agent/server状态机共享信息 */
    AgentRetryInfo localRetryInfo_;
    HcclOpIdentifier curFaultOpId_;
    u32 retryMaxCnt_ = 0;       // 最大重执行次数
    u32 retryIntervalTime_ = 0; // 重执行间隔时间
    u32 retryHoldTime_ = 0;     // 首次重执行等待时间
    s32 linkTimeout_ = 0;       // socket超时时间

    std::string group_ = "";
    s32 deviceLogicId_ = INVALID_INT;
    u32 rankId_ = INVALID_UINT;

    // A3 haveCommEnableBackupLink_来自g_enableBackupLinkCommCount > 0, 表示是否有通信域开启了备用链路;
    // 各通信域初始化时, 更新g_enableBackupLinkCommCount, 记录进程粒度开启备份链路的通信域数目;
    // 注意: A5算子重执行当前不支持跨超借轨, 因此注释此变量
    // bool haveCommEnableBackupLink_ = false;

    /* agent状态机储存信息 */
    std::shared_ptr<Hccl::Socket> agentSocket_ = nullptr;
    std::shared_ptr<OpRetryThreadRes> opRetryThreadResPtr_
        = nullptr; // 对应A3的std::shared_ptr<HcclOpStreamRes> opStreamPtr_
    // Stop/Resume Transport阶段清理/恢复aicpu host channels
    std::shared_ptr<OpRetryChannelRes> opRetryHostChannelResPtr_ = nullptr;
    // Resume阶段序列化aicpu device channel handles
    std::shared_ptr<OpRetryChannelRes> opRetryDeviceChannelResPtr_ = nullptr;
    // Resume阶段打包channel相关信息, 包括序列化aicpu host channels以及aicpu device channel handles
    std::unique_ptr<AicpuChannelPackDeviceMem> channelsDeviceMemPtr_ = nullptr;
    std::function<HcclResult(const std::vector<ChannelHandle>&, bool)> setChannelStatusCallback_ = nullptr;
    bool isEnableUbSdmaRetry_ = false; // 来自HcclCommConfig或者EnvOpRetryConfig的L0||L1使能flag
    LinkPortStatus linkPortStatus_;
    std::atomic<bool> isAgentStateWaitResume_{false}; // 用于nsrecovery时切换agent状态机

    // 注意: A5暂不支持RDMA停止恢复transport/跨超借轨/BSR算子, 因此无需实现以下变量:
    // setTransportStatusCallback_, setTransportReseumeStatusCallback_, getSwitchRanksCallback_;
    // localChangeLinkInfo_, isChangeLinkInfoInit_, isBSRRdmaRecvError_, isBSRRdmaSendError_;
    // RemainSendOpId_, RemainRecvOpId_;

    // 注意: A5暂不支持RDMA及主备网卡, 因此无需实现以下变量:
    // isEnableBackupLink_, lastLinkPortStatus_, isUseDefaultPort_, netDevCtx_, backUpNetDevCtx_, isRdmaError;

    // 注意: A5算子重执行暂不支持ns快恢过程中 (WaitResume状态) 主动借轨, 因此无需实现以下变量:
    // isRecivedCmdToRunning, isRecivedCmdToCheckLink, switchInfo_, isAlreadyChangeLink, switchInfoMap_;

    /* server状态机储存信息 */
    std::map<u32, HcclAgentInfo> serverSockets_;
    std::vector<u32> needRetryServerRanks_;
    std::map<u32, HcclOpIdentifier> errorRankList_;
    std::atomic<bool> isServerStateWaitResume_{false}; // 用于nsrecovery时切换server状态机
    bool isNeedReportOpRetryErr_ = false;              // 针对重执行算子不一致和inplace场景，上报故障

    // 状态机因无法内部消化的错误退出后保持置位，供WaitResume及其Exit流程重复识别，通信域销毁前不复位
    std::atomic<bool> isOpRetryQuit_{false};

    // snapshot相关 (暂无写入点, 待snapshot上线后适配)
    std::atomic<bool> isPaused_{false};

private:
    std::shared_ptr<OpRetryBase> retryBase_ = nullptr;
    std::atomic<RetryState> state_{RETRY_STATE_RESERVED};
    bool isRootRetryCtx_ = false;
    std::atomic<bool> enableSendRecv_{true}; // host server-agent socket-based send/recv

    std::shared_ptr<hccl::HDCommunicate> h2dPtr_ = nullptr;
    std::shared_ptr<hccl::HDCommunicate> d2hPtr_ = nullptr;
};

} // namespace hcomm

#endif
