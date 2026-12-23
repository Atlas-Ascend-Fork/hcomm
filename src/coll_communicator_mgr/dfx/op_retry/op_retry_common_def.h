/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef HCCL_COMM_OP_RETRY_COMMON_DEF_H
#define HCCL_COMM_OP_RETRY_COMMON_DEF_H

#include <memory>
#include <map>
#include "hccl/hccl_types.h"
#include "hccl/hccl_launch.h"

namespace Hccl {
class Socket;
}

namespace hcomm {

// 通信域级算子重执行不可用原因字符串长度，包含末尾'\0';
// 其他具体原因在对应约束分支通过临时std::string设置，并在写入前校验长度
constexpr uint32_t COMM_RETRY_DISABLE_CAUSE_LEN = 32;
constexpr char COMM_RETRY_DISABLE_CAUSE_UNKNOWN[] = "unknown"; // 未知原因
constexpr char COMM_RETRY_DISABLE_CAUSE_NONE[] = "none";       // 无禁用原因

struct CollCommConnections {
    bool isRoot{false};
    std::shared_ptr<Hccl::Socket> agentConnection{nullptr};
    std::map<uint32_t, std::shared_ptr<Hccl::Socket>> serverConnections;
};

// A5算子重执行H2D通道: OpRetryKfcCommand + uint64_t;
// OpRetryKfcCommand: agent to device的重执行命令;
// uint64_t: resume transport阶段用于指向aicpu host channels序列化后的HcclChannelUrmaRes (HBM).
enum class OpRetryKfcCommand : uint8_t {
    NONE = 0,
    OPRETRY_STOP_LAUNCH = 1,
    OPRETRY_EXIT = 2,
    OPRETRY_STOP_EXEC = 3,
    OPRETRY_RETRY = 4,
    OPRETRY_REPORT_RETRY_ERR = 5,
};

inline const char* GetReadableOpRetryKfcCommand(OpRetryKfcCommand kfcCommand)
{
    switch (kfcCommand) {
        case OpRetryKfcCommand::NONE:
            return "NONE";
        case OpRetryKfcCommand::OPRETRY_STOP_LAUNCH:
            return "OPRETRY_STOP_LAUNCH";
        case OpRetryKfcCommand::OPRETRY_EXIT:
            return "OPRETRY_EXIT";
        case OpRetryKfcCommand::OPRETRY_STOP_EXEC:
            return "OPRETRY_STOP_EXEC";
        case OpRetryKfcCommand::OPRETRY_RETRY:
            return "OPRETRY_RETRY";
        case OpRetryKfcCommand::OPRETRY_REPORT_RETRY_ERR:
            return "OPRETRY_REPORT_RETRY_ERR";
        default:
            return "UNKNOWN";
    }
}

// H2D按1字节对齐，地址偏移为sizeof(hcomm::OpRetryKfcCommand)，与host/device分段读写保持一致。
#pragma pack(push, 1)
struct OpRetryKfcCommandInfo {
    OpRetryKfcCommand kfcCommand{OpRetryKfcCommand::NONE};
    uint64_t channelUrmaResAddr{0};
};
#pragma pack(pop)

enum class OpRetryKfcStatus : uint8_t {
    NONE = 0,
    OPRETRY_STOP_LAUNCH = 1,
    OPRETRY_STOP_EXEC = 2,
    OPRETRY_RUNNING = 3,
    OPRETRY_ERROR = 4,
    END = 5,
};

inline const char* GetReadableOpRetryKfcStatus(OpRetryKfcStatus kfcStatus)
{
    switch (kfcStatus) {
        case OpRetryKfcStatus::NONE:
            return "NONE";
        case OpRetryKfcStatus::OPRETRY_STOP_LAUNCH:
            return "OPRETRY_STOP_LAUNCH";
        case OpRetryKfcStatus::OPRETRY_STOP_EXEC:
            return "OPRETRY_STOP_EXEC";
        case OpRetryKfcStatus::OPRETRY_RUNNING:
            return "OPRETRY_RUNNING";
        case OpRetryKfcStatus::OPRETRY_ERROR:
            return "OPRETRY_ERROR";
        case OpRetryKfcStatus::END:
            return "END";
        default:
            return "UNKNOWN";
    }
}

// A5算子重执行D2H通道: OpRetryKfcStatus + OpRetryKfcErrType + KfcRetryInfo;
// OpRetryKfcStatus: AICPU 向 Host Agent 上报算子状态;
// OpRetryKfcErrType: AICPU to agent的错误码;
// KfcRetryInfo: 算子重试信息 (HcclOpIdentifier + u32 retryCount).
struct HcclOpIdentifier { // 这个随用随补充
    enum : uint32_t {
        OP_NAME_LENGTH = 32,
        COMM_IDENTIFIER_MAX_LENGTH = 128,
        TAG_LENGTH = OP_NAME_LENGTH + COMM_IDENTIFIER_MAX_LENGTH,
    };
    char tag[TAG_LENGTH]{}; // 通信算子的标签
    uint32_t index = 0;     // 集合通信算子在通信域内的编号
    uint32_t streamId = ~0u; // 用于Send/Recv/BSR停止/清理指定stream -> A5算子重执行暂不支持, 始终为默认非法值
    HcclCMDType opType = HcclCMDType::HCCL_CMD_INVALID;
    bool isSendRecv = false;
    uint32_t srcRank = ~0u; // 初始化时使用默认非法值，与rank0区别开
    uint32_t dstRank = ~0u;
};

enum class OpRetryKfcErrType : uint8_t { NONE = 0, TIMEOUT, EXEC, EXIT, INNER, SDMA_UB, EXEC_CONSTRAINT };

inline const char* GetReadableOpRetryKfcErrType(OpRetryKfcErrType kfcError)
{
    switch (kfcError) {
        case OpRetryKfcErrType::NONE:
            return "NONE";
        case OpRetryKfcErrType::TIMEOUT:
            return "TIMEOUT";
        case OpRetryKfcErrType::EXEC:
            return "EXEC";
        case OpRetryKfcErrType::EXIT:
            return "EXIT";
        case OpRetryKfcErrType::INNER:
            return "INNER";
        case OpRetryKfcErrType::SDMA_UB:
            return "SDMA_UB";
        case OpRetryKfcErrType::EXEC_CONSTRAINT:
            return "EXEC_CONSTRAINT";
        default:
            return "UNKNOWN";
    }
}

struct KfcRetryInfo {
    HcclOpIdentifier opId{};
    uint32_t retryCount{0};
};

// D2H按1字节对齐, 各地址偏移host/device分段读写保持一致。
#pragma pack(push, 1)
struct OpRetryKfcExecStatus {
    OpRetryKfcStatus kfcStatus{OpRetryKfcStatus::NONE};
    OpRetryKfcErrType kfcError{OpRetryKfcErrType::NONE};
    KfcRetryInfo kfcRetryInfo{};
};
#pragma pack(pop)

} // namespace hcomm

// Host/device共用的AICPU集合通信kernel参数，末尾连续保存opParamSize字节的算子参数。
struct HcclCcKernelParam {
    char commName[hcomm::HcclOpIdentifier::COMM_IDENTIFIER_MAX_LENGTH] = "";
    char hcclDeviceSoName[HCCL_KERNEL_SO_NAME_MAX_LEN] = ""; // hccl device so文件名
    char unfoldFuncName[HCCL_KERNEL_FUNC_NAME_MAX_LEN] = ""; // hccl算子展开的函数名
    char tag[hcomm::HcclOpIdentifier::TAG_LENGTH] = "";      // 保存topoInfo的key值
    HcclCMDType cmdType = HcclCMDType::HCCL_CMD_INVALID;
    uint32_t retryWaitTimeout = 0;
    uint32_t userRank = 0;
    uint32_t sendRecvRemoteRank = ~0u;
    uint32_t streamId = ~0u;
    ThreadHandle aicpuMainThread = 0; // HcommThreadEntity, 使用前需通过HcommThreadUnwrapHandle取出device handle

    // 注意: 新增字段必须加在零长数组前
    uint64_t opParamSize = 0;
    uint8_t opParamData[0]; // 参考OpParam实现使用零长数组，指向后续连续的opParamSize byte
};

#endif
