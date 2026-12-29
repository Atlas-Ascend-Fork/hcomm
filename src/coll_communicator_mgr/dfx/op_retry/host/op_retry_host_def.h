/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef HCCL_COMM_OP_RETRY_HOST_DEF_H
#define HCCL_COMM_OP_RETRY_HOST_DEF_H

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <vector>

#include "hccl_exception.h"
#include "log.h"
#include "hcomm_res_defs.h"
#include "op_retry_common_def.h"
#include "ip_address.h"
#include "sal_pub.h"

// 注意: 为了避免hccl_common.h与hccl_common_v2.h冲突, 这里不包含完整的thread.h (thread暂不支持编译到hccl_v2中)
namespace hccl {
class Thread;
}

namespace hcomm {

// 解决A3/A5的log模块冲突，兼容声明仅在hcomm命名空间内可见。
#ifdef HCCL_V2
using Hccl::CallDlog;
using Hccl::CallDlogMemError;
using Hccl::CallDlogNoSzFormat;
using Hccl::CallDlogPrintError;
using Hccl::HCCL_LOG_DEBUG;
using Hccl::HCCL_LOG_ERROR;
using Hccl::HCCL_LOG_INFO;
using Hccl::HCCL_LOG_RUN_INFO;
using Hccl::HCCL_LOG_WARN;
using Hccl::HCCL_MODULE_ID;
using Hccl::HcclCheckLogLevel;
using Hccl::HcclSubModuleID;
using Hccl::LOG_TMPBUF_SIZE;
using Hccl::SYSTEM_RESERVE_ERROR;

using Hccl::SaluSleep;
using Hccl::SetThreadName;
#endif

// IP info字符串用于日志打印 (host IP + device IP)
constexpr u32 OP_RETRY_DFX_IPINFO_LENGTH = 256;

// 注意: A5算子重执行暂不支持跨超借轨, 注释以下常量
// constexpr u32 CONNECT_REMOTE_DEFAULT = 1;
// constexpr u32 CONNECT_REMOTE_BACKUP = 2;
// constexpr u32 ACTIVE_SWITCH_TIMES = 2;

// 下发线程写、重执行线程读，统一通过原子接口追加或获取快照；读侧取快照后再执行资源操作。
struct OpRetryThreadRes {
    void
    Insert(const std::vector<std::shared_ptr<hccl::Thread>>& newThreads, std::size_t& oldSize, std::size_t& newSize)
    {
        std::unique_lock<std::shared_mutex> lock(mutex_);
        oldSize = threads_.size();
        threads_.insert(threads_.end(), newThreads.begin(), newThreads.end());
        newSize = threads_.size();
    }

    void GetSnapshot(std::vector<std::shared_ptr<hccl::Thread>>& snapshot) const
    {
        std::shared_lock<std::shared_mutex> lock(mutex_);
        snapshot = threads_;
    }

private:
    mutable std::shared_mutex mutex_;
    std::vector<std::shared_ptr<hccl::Thread>> threads_;
};

// 下发线程写、重执行线程读，统一通过原子接口追加或获取快照；读侧取快照后再执行资源操作。
struct OpRetryChannelRes {
    void Insert(const ChannelHandle* newChannels, uint32_t channelNum, std::size_t& oldSize, std::size_t& newSize)
    {
        std::unique_lock<std::shared_mutex> lock(mutex_);
        oldSize = channels_.size();
        channels_.insert(channels_.end(), newChannels, newChannels + channelNum);
        newSize = channels_.size();
    }

    void GetSnapshot(std::vector<ChannelHandle>& snapshot) const
    {
        std::shared_lock<std::shared_mutex> lock(mutex_);
        snapshot = channels_;
    }

private:
    mutable std::shared_mutex mutex_;
    std::vector<ChannelHandle> channels_;
};

// 参考A3 hccl_comm.h
using HcclRtContext = void*;

// server/agent状态定义
// 注意: A5算子重执行暂不支持跨超借轨, 相关状态保留但暂不使用 (相关agent/server状态机跳过对应逻辑)
typedef enum {
    // server状态
    RETRY_STATE_SERVER_RUNNING = 0,
    RETRY_STATE_CMD_CHECK_LINK,
    RETRY_STATE_WAIT_LINK_CHECKED,
    RETRY_STATE_CHECK_ALL_LINK,
    RETRY_STATE_CMD_CHANGE_LINK,
    RETRY_STATE_WAIT_LINK_CHANGED,
    RETRY_STATE_HANDLE_ALL_ERR,
    RETRY_STATE_CMD_STOP_AICPU,    // 发送StopAicpu命令
    RETRY_STATE_WAIT_AICPU_STOPED, // 等待Aicpu停止
    RETRY_STATE_CMD_STOP_STREAM,
    RETRY_STATE_WAIT_STREAM_STOPED,
    RETRY_STATE_CMD_CLEAR_STREAM,
    RETRY_STATE_WAIT_STREAM_CLEARED,
    RETRY_STATE_CMD_STOP_TRANSPORT,
    RETRY_STATE_WAIT_STOP_TRANSPORT,
    RETRY_STATE_CMD_RESET_NOTIFY,
    RETRY_STATE_WAIT_NOTIFY_RESETED,
    RETRY_STATE_CMD_RESUME_TRANSPORT,
    RETRY_STATE_WAIT_RESUME_TRANSPORT,
    RETRY_STATE_CMD_CHECK,
    RETRY_STATE_WAIT_CHECK_INFO,
    RETRY_STATE_CHECK_OP,
    RETRY_STATE_CMD_CAN_RETRY,
    RETRY_STATE_WAIT_CAN_RETRY,
    RETRY_STATE_SERVER_RETRY_FAIL,
    RETRY_STATE_CMD_PLAN_SWITCH_NIC,
    RETRY_STATE_SERVER_WAIT_RESUME,
    RETRY_RESUME_STATE_SERVER_CHECK_LINK,
    RETRY_RESUME_STATE_SERVER_CHANGE_LINK,

    // agent状态
    RETRY_STATE_AGENT_RUNNING,
    RETRY_STATE_RESP_AICPU_ERR,
    RETRY_STATE_RESP_LINK_CHECKED,
    RETRY_STATE_WAIT_CMD_STOP_AICPU,
    RETRY_STATE_POLL_AICPU_STOPED,
    RETRY_STATE_RESP_AICPU_STOPED,
    RETRY_STATE_WAIT_CMD_STOP_STREAM,
    RETRY_STATE_POLL_STREAM_STOPED,
    RETRY_STATE_RESP_STREAM_STOPED,
    RETRY_STATE_WAIT_CMD_CLEAR_STREAM,
    RETRY_STATE_RESP_STREAM_CLEARED,
    RETRY_STATE_RESP_LINK_CHANGED,
    RETRY_STATE_WAIT_CHANGE_LINK_INFO,
    RETRY_STATE_POLL_AICPU_CHANGED,
    RETRY_STATE_WAIT_CMD_STOP_TRANSPORT,
    RETRY_STATE_RESP_STOP_TRANSPORT,
    RETRY_STATE_WAIT_CMD_RESET_NOTIFY,
    RETRY_STATE_RESP_NOTIFY_RESETED,
    RETRY_STATE_WAIT_CMD_CHECK_LINK,
    RETRY_STATE_WAIT_CMD_RESUME_TRANSPORT,
    RETRY_STATE_RESP_RESUME_TRANSPORT,
    RETRY_STATE_WAIT_CMD_CHECK,
    RETRY_STATE_RESP_CHECK_INFO,
    RETRY_STATE_WAIT_CMD_CAN_RETRY,
    RETRY_STATE_POLL_AICPU_RETRYEND,
    RETRY_STATE_RESP_AICPU_RETRYEND,
    RETRY_STATE_RESP_RUNNING_ERR,
    RETRY_STATE_WAIT_CMD_RETRY_FAIL,
    RETRY_STATE_AGENT_RETRY_FAIL,
    RETRY_STATE_SEND_SWITCH_INFO,
    RETRY_STATE_WAIT_CMD_SEND_AICPU,
    RETRY_STATE_AGENT_WAIT_RESUME,
    RETRY_RESUME_STATE_AGENT_CHECK_LINK,
    RETRY_RESUME_STATE_AGENT_CHANGE_LINK,

    RETRY_STATE_RESERVED,
} RetryState;

// server/agent状态映射字符串
// 注意: A5算子重执行暂不支持跨超借轨, 相关状态保留但暂不使用 (相关agent/server状态机跳过对应逻辑)
inline const std::map<RetryState, std::string> RETRY_STATE_STR_MAP{
    // server状态
    {RETRY_STATE_SERVER_RUNNING, "RETRY_STATE_SERVER_RUNNING"},
    {RETRY_STATE_CMD_CHECK_LINK, "RETRY_STATE_CMD_CHECK_LINK"},
    {RETRY_STATE_CMD_CHANGE_LINK, "RETRY_STATE_CMD_CHANGE_LINK"},
    {RETRY_STATE_WAIT_LINK_CHANGED, "RETRY_STATE_WAIT_LINK_CHANGED"},
    {RETRY_STATE_WAIT_LINK_CHECKED, "RETRY_STATE_WAIT_LINK_CHECKED"},
    {RETRY_STATE_CHECK_ALL_LINK, "RETRY_STATE_CHECK_ALL_LINK"},
    {RETRY_STATE_HANDLE_ALL_ERR, "RETRY_STATE_HANDLE_ALL_ERR"},
    {RETRY_STATE_CMD_STOP_AICPU, "RETRY_STATE_CMD_STOP_AICPU"},
    {RETRY_STATE_WAIT_AICPU_STOPED, "RETRY_STATE_WAIT_AICPU_STOPED"},
    {RETRY_STATE_CMD_STOP_STREAM, "RETRY_STATE_CMD_STOP_STREAM"},
    {RETRY_STATE_WAIT_STREAM_STOPED, "RETRY_STATE_WAIT_STREAM_STOPED"},
    {RETRY_STATE_CMD_CLEAR_STREAM, "RETRY_STATE_CMD_CLEAR_STREAM"},
    {RETRY_STATE_WAIT_STREAM_CLEARED, "RETRY_STATE_WAIT_STREAM_CLEARED"},
    {RETRY_STATE_CMD_RESET_NOTIFY, "RETRY_STATE_CMD_RESET_NOTIFY"},
    {RETRY_STATE_CMD_STOP_TRANSPORT, "RETRY_STATE_CMD_STOP_TRANSPORT"},
    {RETRY_STATE_WAIT_STOP_TRANSPORT, "RETRY_STATE_WAIT_STOP_TRANSPORT"},
    {RETRY_STATE_WAIT_NOTIFY_RESETED, "RETRY_STATE_WAIT_NOTIFY_RESETED"},
    {RETRY_STATE_WAIT_CMD_CHECK_LINK, "RETRY_STATE_WAIT_CMD_CHECK_LINK"},
    {RETRY_STATE_CMD_RESUME_TRANSPORT, "RETRY_STATE_CMD_RESUME_TRANSPORT"},
    {RETRY_STATE_WAIT_RESUME_TRANSPORT, "RETRY_STATE_WAIT_RESUME_TRANSPORT"},
    {RETRY_STATE_CMD_CHECK, "RETRY_STATE_CMD_CHECK"},
    {RETRY_STATE_WAIT_CHECK_INFO, "RETRY_STATE_WAIT_CHECK_INFO"},
    {RETRY_STATE_CHECK_OP, "RETRY_STATE_CHECK_OP"},
    {RETRY_STATE_CMD_CAN_RETRY, "RETRY_STATE_CMD_CAN_RETRY"},
    {RETRY_STATE_WAIT_CAN_RETRY, "RETRY_STATE_WAIT_CAN_RETRY"},
    {RETRY_STATE_SERVER_RETRY_FAIL, "RETRY_STATE_SERVER_RETRY_FAIL"},
    {RETRY_STATE_CMD_PLAN_SWITCH_NIC, "RETRY_STATE_CMD_PLAN_SWITCH_NIC"},
    {RETRY_STATE_SERVER_WAIT_RESUME, "RETRY_STATE_SERVER_WAIT_RESUME"},
    {RETRY_RESUME_STATE_SERVER_CHECK_LINK, "RETRY_RESUME_STATE_SERVER_CHECK_LINK"},
    {RETRY_RESUME_STATE_SERVER_CHANGE_LINK, "RETRY_RESUME_STATE_SERVER_CHANGE_LINK"},

    // agent状态
    {RETRY_STATE_AGENT_RUNNING, "RETRY_STATE_AGENT_RUNNING"},
    {RETRY_STATE_RESP_AICPU_ERR, "RETRY_STATE_RESP_AICPU_ERR"},
    {RETRY_STATE_RESP_LINK_CHECKED, "RETRY_STATE_RESP_LINK_CHECKED"},
    {RETRY_STATE_RESP_LINK_CHANGED, "RETRY_STATE_RESP_LINK_CHANGED"},
    {RETRY_STATE_POLL_AICPU_CHANGED, "RETRY_STATE_POLL_AICPU_CHANGED"},
    {RETRY_STATE_WAIT_CMD_STOP_AICPU, "RETRY_STATE_WAIT_CMD_STOP_AICPU"},
    {RETRY_STATE_POLL_AICPU_STOPED, "RETRY_STATE_POLL_AICPU_STOPED"},
    {RETRY_STATE_RESP_AICPU_STOPED, "RETRY_STATE_RESP_AICPU_STOPED"},
    {RETRY_STATE_WAIT_CMD_STOP_STREAM, "RETRY_STATE_WAIT_CMD_STOP_STREAM"},
    {RETRY_STATE_POLL_STREAM_STOPED, "RETRY_STATE_POLL_STREAM_STOPED"},
    {RETRY_STATE_RESP_STREAM_STOPED, "RETRY_STATE_RESP_STREAM_STOPED"},
    {RETRY_STATE_WAIT_CMD_CLEAR_STREAM, "RETRY_STATE_WAIT_CMD_CLEAR_STREAM"},
    {RETRY_STATE_WAIT_CHANGE_LINK_INFO, "RETRY_STATE_WAIT_CHANGE_LINK_INFO"},
    {RETRY_STATE_RESP_STREAM_CLEARED, "RETRY_STATE_RESP_STREAM_CLEARED"},
    {RETRY_STATE_WAIT_CMD_STOP_TRANSPORT, "RETRY_STATE_WAIT_CMD_STOP_TRANSPORT"},
    {RETRY_STATE_RESP_STOP_TRANSPORT, "RETRY_STATE_RESP_STOP_TRANSPORT"},
    {RETRY_STATE_WAIT_CMD_RESET_NOTIFY, "RETRY_STATE_WAIT_CMD_RESET_NOTIFY"},
    {RETRY_STATE_RESP_NOTIFY_RESETED, "RETRY_STATE_RESP_NOTIFY_RESETED"},
    {RETRY_STATE_WAIT_CMD_RESUME_TRANSPORT, "RETRY_STATE_WAIT_CMD_RESUME_TRANSPORT"},
    {RETRY_STATE_RESP_RESUME_TRANSPORT, "RETRY_STATE_RESP_RESUME_TRANSPORT"},
    {RETRY_STATE_WAIT_CMD_CHECK, "RETRY_STATE_WAIT_CMD_CHECK"},
    {RETRY_STATE_RESP_CHECK_INFO, "RETRY_STATE_RESP_CHECK_INFO"},
    {RETRY_STATE_WAIT_CMD_CAN_RETRY, "RETRY_STATE_WAIT_CMD_CAN_RETRY"},
    {RETRY_STATE_POLL_AICPU_RETRYEND, "RETRY_STATE_POLL_AICPU_RETRYEND"},
    {RETRY_STATE_RESP_AICPU_RETRYEND, "RETRY_STATE_RESP_AICPU_RETRYEND"},
    {RETRY_STATE_RESP_RUNNING_ERR, "RETRY_STATE_RESP_RUNNING_ERR"},
    {RETRY_STATE_WAIT_CMD_RETRY_FAIL, "RETRY_STATE_WAIT_CMD_RETRY_FAIL"},
    {RETRY_STATE_AGENT_RETRY_FAIL, "RETRY_STATE_AGENT_RETRY_FAIL"},
    {RETRY_STATE_SEND_SWITCH_INFO, "RETRY_STATE_SEND_SWITCH_INFO"},
    {RETRY_STATE_WAIT_CMD_SEND_AICPU, "RETRY_STATE_WAIT_CMD_SEND_AICPU"},
    {RETRY_STATE_AGENT_WAIT_RESUME, "RETRY_STATE_AGENT_WAIT_RESUME"},
    {RETRY_RESUME_STATE_AGENT_CHECK_LINK, "RETRY_RESUME_STATE_AGENT_CHECK_LINK"},
    {RETRY_RESUME_STATE_AGENT_CHANGE_LINK, "RETRY_RESUME_STATE_AGENT_CHANGE_LINK"},

    {RETRY_STATE_RESERVED, "RETRY_STATE_RESERVED"}};

inline const char* GetReadableState(RetryState retryState)
{
    auto it = RETRY_STATE_STR_MAP.find(retryState);
    return (it != RETRY_STATE_STR_MAP.end()) ? it->second.c_str() : "unknown state";
}

// server-to-agent命令
// 注意: A5算子重执行暂不支持跨超借轨, 相关CMD保留但暂不使用 (相关agent/server状态机跳过对应逻辑)
typedef enum {
    RETRY_CMD_RUNNING = 0, // 正常运行
    RETRY_CMD_CHECK_LINK,
    RETRY_CMD_STOP_AICPU,
    RETRY_CMD_STOP_STREAM,
    RETRY_CMD_CLEAR_STREAM,
    RETRY_CMD_STOP_TRANSPORT,
    RETRY_CMD_RESET_NOTIFY,
    RETRY_CMD_RESUME_TRANSPORT,
    RETRY_CMD_CHECK_OPNAME,
    RETRY_CMD_CAN_RETRY,
    RETRY_CMD_RETRY_FAIL,
    RETRY_CMD_NOTIFY_SWITCH_SUC,
    RETRY_CMD_NOTIFY_SWITCH_FAIL,
    RETRY_CMD_RETRY_CONSTRAINT_FAIL, // 当前需要上报故障的重执行约束：inplace约束、算子不一致
    RESUME_CMD_CHECK_LINK,
    RESUME_CMD_RUNNING,
    RETRY_CMD_RESERVED, // 保留命令, 放在最后
} RetryCommand;

// server-to-agent命令映射字符串
// 注意: A5算子重执行暂不支持跨超借轨, 相关CMD保留但暂不使用 (相关agent/server状态机跳过对应逻辑)
inline const std::map<RetryCommand, std::string> RETRY_COMMAND_STR_MAP{
    {RETRY_CMD_RUNNING, "RETRY_CMD_RUNNING"},
    {RETRY_CMD_CHECK_LINK, "RETRY_CMD_CHECK_LINK"},
    {RETRY_CMD_STOP_AICPU, "RETRY_CMD_STOP_AICPU"},
    {RETRY_CMD_STOP_STREAM, "RETRY_CMD_STOP_STREAM"},
    {RETRY_CMD_CLEAR_STREAM, "RETRY_CMD_CLEAR_STREAM"},
    {RETRY_CMD_STOP_TRANSPORT, "RETRY_CMD_STOP_TRANSPORT"},
    {RETRY_CMD_RESET_NOTIFY, "RETRY_CMD_RESET_NOTIFY"},
    {RETRY_CMD_RESUME_TRANSPORT, "RETRY_CMD_RESUME_TRANSPORT"},
    {RETRY_CMD_CHECK_OPNAME, "RETRY_CMD_CHECK_OPNAME"},
    {RETRY_CMD_CAN_RETRY, "RETRY_CMD_CAN_RETRY"},
    {RETRY_CMD_RETRY_FAIL, "RETRY_CMD_RETRY_FAIL"},
    {RETRY_CMD_NOTIFY_SWITCH_SUC, "RETRY_CMD_NOTIFY_SWITCH_SUC"},
    {RETRY_CMD_NOTIFY_SWITCH_FAIL, "RETRY_CMD_NOTIFY_SWITCH_FAIL"},
    {RETRY_CMD_RESERVED, "RETRY_CMD_RESERVED"},
    {RETRY_CMD_RETRY_CONSTRAINT_FAIL, "RETRY_CMD_RETRY_CONSTRAINT_FAIL"},
    {RESUME_CMD_CHECK_LINK, "RESUME_CMD_CHECK_LINK"},
    {RESUME_CMD_RUNNING, "RESUME_CMD_RUNNING"},
};

inline const char* GetReadableCmd(RetryCommand retryCommand)
{
    auto it = RETRY_COMMAND_STR_MAP.find(retryCommand);
    return (it != RETRY_COMMAND_STR_MAP.end()) ? it->second.c_str() : "unknown cmd";
}

// server状态机 WaitResp状态对应的agent状态
inline const std::map<RetryState, RetryState> RETRY_SERVER_WAIT_AGENT_STATE_LABEL{
    {RETRY_STATE_WAIT_LINK_CHECKED, RETRY_STATE_RESP_LINK_CHECKED},
    {RETRY_STATE_WAIT_AICPU_STOPED, RETRY_STATE_RESP_AICPU_STOPED},
    {RETRY_STATE_WAIT_STREAM_STOPED, RETRY_STATE_RESP_STREAM_STOPED},
    {RETRY_STATE_WAIT_STREAM_CLEARED, RETRY_STATE_RESP_STREAM_CLEARED},
    {RETRY_STATE_WAIT_LINK_CHANGED, RETRY_STATE_RESP_LINK_CHANGED},
    {RETRY_STATE_WAIT_STOP_TRANSPORT, RETRY_STATE_RESP_STOP_TRANSPORT},
    {RETRY_STATE_WAIT_NOTIFY_RESETED, RETRY_STATE_RESP_NOTIFY_RESETED},
    {RETRY_STATE_WAIT_RESUME_TRANSPORT, RETRY_STATE_RESP_RESUME_TRANSPORT},
    {RETRY_STATE_WAIT_CHECK_INFO, RETRY_STATE_RESP_CHECK_INFO},
    {RETRY_STATE_WAIT_CAN_RETRY, RETRY_STATE_RESP_AICPU_RETRYEND},
};

// 注意: 暂不支持基于ranktable初始化的通信域使能AICPU算子重执行, 因此无需OpRetryServerInfo

// 用于重执行host状态机初始化 (host agent/server共享)
struct OpRetryAgentInfo {
    u32 retryMaxCnt;       // 最大重执行次数
    u32 retryIntervalTime; // 重执行间隔时间
    u32 retryHoldTime;     // 首次重执行等待时间
    s32 linkTimeout;       // HCCL_CONNECT_TIMEOUT, socket超时时间
    u32 userRank;          // 本group中的userrank
    s32 deviceLogicId;
    Hccl::IpAddress hostIP;   // 当前rank对应的hostIP
    Hccl::IpAddress deviceIP; // 当前rank对应的deviceIP

    // 注意: A5算子重执行暂不支持RDMA主备网卡, 无需NetDevCtx获取主备网口信息
    // HcclNetDevCtx netDevCtx;
    // HcclNetDevCtx backUpNetDevCtx;
};

typedef enum {
    RETRY_INFO_CMD = 1,     // agent-to-server response
    RETRY_COMMAND_INFO_CMD, // server-to-agent command
    LINK_PORT_STATUS_CMD,   // agent-to-server link port status
    // ACTIVE_SWITCH_INFO_CMD, // agent-to-server主动借轨信息 (暂不支持)
} RetryStructCommand;

// 用于agent to server发送response
// 注意: 对应A3 hccl_op_retry_pub.h的RetryInfo
struct AgentRetryInfo {
    u32 cmd = RETRY_INFO_CMD; // 表示AgentRetryInfo为agent-to-server response
    u32 rankId = 0;
    RetryState retryState = RETRY_STATE_RESERVED;     // 重执行状态机当前状态
    bool linkState = true;                            // 预留, link状态
    hcomm::OpRetryKfcExecStatus opInfo;               // 用于device to agent上报算子执行状态
    char dfxIpInfo[OP_RETRY_DFX_IPINFO_LENGTH] = {0}; // 重执行状态机维测信息（deviceIP + hostIP）
    bool isNeedReportOpRetryErr = false;              // 针对重执行算子不一致和inplace场景，上报故障

    // 注意: A5算子重执行暂不支持借轨, 注释此变量
    // bool isChangeLinkFlag = false;  // 当前是否为借轨
};

struct RetryCommandInfo {
    u32 cmd = RETRY_COMMAND_INFO_CMD;                 // 表示RetryCommandInfo为server-to-agent command
    hcomm::RetryCommand command = RETRY_CMD_RESERVED; // 初始化为reserved, 避免未定义行为
    hcomm::HcclOpIdentifier opId;
};

} // namespace hcomm

#endif
