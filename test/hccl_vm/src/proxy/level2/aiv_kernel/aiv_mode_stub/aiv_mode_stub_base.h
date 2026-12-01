/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AIV_AIV_MODE_STUB_BASE_H
#define AIV_AIV_MODE_STUB_BASE_H

#include <cstdint>
#include <sstream>
#include <string>

namespace AivSim {
using RankId = uint32_t;
using DeviceId = uint32_t;
using BlockId = uint32_t;
using TaskId = uint32_t;
constexpr uint32_t AIV_OP_KERNEL_NAME_MAX_LEN = 256;

struct AivOpParam {
    uint32_t dataType;
    uint64_t len;
    uint32_t reduceOp;
    uint32_t root;
    uint32_t sliceId;
    uint64_t inputStride;
    uint64_t outputStride;
    // AIV URMA：同一套 kernel 跑两趟（框间 level=1 → 框内 level=0），
    // 记录期靠这两个字段选分级 rank 表 / 算 channel 权重。
    uint32_t subCommRankLevel;
    uint32_t level0ChannelNumPerRank;
    char kernelName[AIV_OP_KERNEL_NAME_MAX_LEN];
    // 仅在一次 launch 调用栈内使用的可选接收布局；不属于快照 POD 序列化内容。
    // AllToAllV 用它注册每个对端不同的 output 偏移，其他算子为空即统一使用 output 基址。
    const uint64_t* recvDispls{nullptr};
    uint32_t recvDisplsSize{0};
};

enum class AivBufferType : uint32_t {
    INPUT = 0,
    OUTPUT,
    CCL,
    UB,
    AIV_COMM,
};

std::string inline GetAivBufferTypeName(AivBufferType bufferType)
{
    switch (bufferType) {
        case AivBufferType::INPUT:
            return "INPUT";
        case AivBufferType::OUTPUT:
            return "OUTPUT";
        case AivBufferType::CCL:
            return "CCL";
        case AivBufferType::UB:
            return "UB";
        case AivBufferType::AIV_COMM:
            return "AIV_COMM";
        default:
            return "UNKNOWN";
    }
}

class AivDataSlice {
public:
    AivDataSlice() : type_(AivBufferType::INPUT), deviceId_(UINT32_MAX), offset_(0), virtualAddr_(0), size_(0) {}
    AivDataSlice(AivBufferType type, uint64_t offset, uint64_t size) : AivDataSlice(type, UINT32_MAX, offset, 0, size)
    {}
    AivDataSlice(AivBufferType type, DeviceId deviceId, uint64_t offset, uint64_t virtualAddr, uint64_t size)
        : type_(type),
          deviceId_(deviceId),
          offset_(offset),
          virtualAddr_(virtualAddr),
          size_(size)
    {}
    inline AivBufferType GetType() const { return type_; }
    inline DeviceId GetDeviceId() const { return deviceId_; }
    inline uint64_t GetOffset() const { return offset_; }
    inline uint64_t GetVirtualAddr() const { return virtualAddr_; }
    inline uint64_t GetSize() const { return size_; }
    void SetBufferType(const AivBufferType type) { type_ = type; }
    void SetDeviceId(DeviceId deviceId) { deviceId_ = deviceId; }
    void SetOffset(uint64_t offset) { offset_ = offset; }
    void SetVirtualAddr(uint64_t virtualAddr) { virtualAddr_ = virtualAddr; }
    void SetSize(uint64_t size) { size_ = size; }

    std::string Describe() const
    {
        std::stringstream ss;
        ss << "DataSlice[type=" << GetAivBufferTypeName(type_) << ", deviceId=" << deviceId_ << ", offset=0x"
           << std::uppercase << std::hex << offset_ << std::dec << ", virtualAddr=0x" << std::uppercase << std::hex
           << virtualAddr_ << std::dec << ", size=" << size_ << "]";
        return ss.str();
    }

private:
    AivBufferType type_;
    DeviceId deviceId_;
    uint64_t offset_;
    uint64_t virtualAddr_;
    uint64_t size_;
};

struct Mem {
    uint64_t addr{0};
    uint64_t size{0};

    std::string Describe() const
    {
        std::stringstream ss;
        ss << "{Addr=0x" << std::hex << addr << std::dec << ", Size=" << size << "}";
        return ss.str();
    }
};

enum class ReduceOp : uint32_t {
    REDUCE_SUM = 0,
    REDUCE_PROD,
    REDUCE_MAX,
    REDUCE_MIN,
    REDUCE_RESERVED,
};

std::string inline GetReduceOpName(ReduceOp reduceOp)
{
    switch (reduceOp) {
        case ReduceOp::REDUCE_SUM:
            return "SUM";
        case ReduceOp::REDUCE_PROD:
            return "PROD";
        case ReduceOp::REDUCE_MAX:
            return "MAX";
        case ReduceOp::REDUCE_MIN:
            return "MIN";
        default:
            return "UNKNOWN";
    }
}
} // namespace AivSim

#endif // AIV_AIV_MODE_STUB_BASE_H
