/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// AIV launch host 参数的字节级 ABI 契约与防呆分派。
//
// hccl host 侧对 AllToAllV 有三种下发形态（hccl_aiv_utils.h / aiv_defines.h）：
//   1) rankSize <= MAX_RANK_SIZE_V(256)          : 标量段 + 内联 ExtraArgs（4×[256] u64）
//   2) 256 < rankSize <= MAX_RANK_SIZE_V_LARGE(768): 标量段 + 内联 ExtraArgsLarge（4×[768] u64）
//   3) rankSize > LARGE_BY_PTR 阈值（常规 768 / URMA 128）: 标量段 + tablesAddr 单指针
//      （表太大不入 launch 参数；devBuf 槽内四段连续 [sendCounts][sendDispls][recvCounts][recvDispls]，
//        每段 rankSize × u64，host/kernel 两侧约定，见 hccl aiv_all_to_all_v_op.h by-ptr 入口注释）
//
// 本头把三种形态的镜像结构与分派判定收在一处：
//   - 结构体标量段必须与 hccl host 侧逐字节一致（继承复用 + static_assert 防漂移）；
//   - ClassifyAivHostArgs 按 kernelName + argsSize 唯一判定形态，组合非法时返回
//     kMismatch 由调用方显式报错——绝不按猜测的布局解析（历史教训：by-ptr 未识别时
//     按无表形态调用 kernel，tablesAddr 落到 0，1024p 全 rank 段错误）。
#ifndef PROXY_LEVEL2_AIV_HOST_ARGS_ABI_H
#define PROXY_LEVEL2_AIV_HOST_ARGS_ABI_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <type_traits>

namespace ops_hccl {

// 与 hccl host 侧 hccl_aiv_utils.h 常量对齐（改动需两侧同步）：
// MAX_RANK_SIZE_V / MAX_RANK_SIZE_V_LARGE / AIV_ALLTOALLV_MAX_RANK_SIZE
constexpr uint32_t AIV_STUB_MAX_RANK_SIZE_V = 256;
constexpr uint32_t AIV_STUB_MAX_RANK_SIZE_V_LARGE = 768;
constexpr uint32_t AIV_STUB_MAX_RANK_SIZE_BY_PTR = 1024;

struct ExtraArgs {
    uint64_t sendCounts[AIV_STUB_MAX_RANK_SIZE_V] = {};
    uint64_t sendDispls[AIV_STUB_MAX_RANK_SIZE_V] = {};
    uint64_t recvCounts[AIV_STUB_MAX_RANK_SIZE_V] = {};
    uint64_t recvDispls[AIV_STUB_MAX_RANK_SIZE_V] = {};
};

// 与 hccl aiv_defines.h ExtraArgsLarge 逐字节一致（256 < rankSize <= 768 内联大表）
struct ExtraArgsLarge {
    uint64_t sendCounts[AIV_STUB_MAX_RANK_SIZE_V_LARGE] = {};
    uint64_t sendDispls[AIV_STUB_MAX_RANK_SIZE_V_LARGE] = {};
    uint64_t recvCounts[AIV_STUB_MAX_RANK_SIZE_V_LARGE] = {};
    uint64_t recvDispls[AIV_STUB_MAX_RANK_SIZE_V_LARGE] = {};
};

// 与 hccl host 侧 AivKernelArgsDef 逐字节一致（无 extraArgs 的普通 AIV kernel）
struct AivKernelArgs {
    const void* buffersIn = nullptr;
    uint64_t input = 0;
    uint64_t output = 0;
    uint32_t rank = 0;
    uint32_t sendRecvRemoteRank = 0;
    uint32_t rankSize = 0;
    uint64_t len = 0;
    uint32_t dataType = 0;
    uint32_t reduceOp = 0;
    uint32_t root = 0;
    uint32_t tag = 0;
    uint64_t inputSliceStride = 0;
    uint64_t outputSliceStride = 0;
    uint64_t repeatNum = 0;
    uint64_t inputRepeatStride = 0;
    uint64_t outputRepeatStride = 0;
    uint32_t numBlocks = 0;
    bool isOpBase = false;
    const void* headCountMem = nullptr;
    const void* tailCountMem = nullptr;
    const void* addOneMem = nullptr;
    uint32_t counterMemSize = 0;
    // 布局须与 hccl host 侧 AivKernelArgsDef 逐字节一致（含 alignas）：hccl 用
    // alignas(sizeof(u32)) 修饰这两个 bool，少了对齐后续字段会整体前移 8 字节。
    alignas(sizeof(uint32_t)) bool isEnableCounter = false;
    alignas(sizeof(uint32_t)) bool isWrite = false;
    uint32_t subCommRankLevel = 0;
    uint32_t level0ChannelNumPerRank = 0;
};

// 与 hccl host 侧 AivExtraKernelArgsDef<ExtraArgs> 逐字节一致（内联 256 表形态）。
// 标量段与 AivKernelArgs 同构（历史镜像保持独立定义，靠下方 static_assert 锁偏移）。
struct AivExtraKernelArgs {
    const void* buffersIn = nullptr;
    uint64_t input = 0;
    uint64_t output = 0;
    uint32_t rank = 0;
    uint32_t sendRecvRemoteRank = 0;
    uint32_t rankSize = 0;
    uint64_t len = 0;
    uint32_t dataType = 0;
    uint32_t reduceOp = 0;
    uint32_t root = 0;
    uint32_t tag = 0;
    uint64_t inputSliceStride = 0;
    uint64_t outputSliceStride = 0;
    uint64_t repeatNum = 0;
    uint64_t inputRepeatStride = 0;
    uint64_t outputRepeatStride = 0;
    uint32_t numBlocks = 0;
    bool isOpBase = false;
    const void* headCountMem = nullptr;
    const void* tailCountMem = nullptr;
    const void* addOneMem = nullptr;
    uint32_t counterMemSize = 0;
    // 同 AivKernelArgs：与 hccl host 侧 AivExtraKernelArgsDef 逐字节一致；这 3 个字段
    // 必须在 extraArgs 之前，否则 extraArgs（sendCounts/recvCounts 等）整体错位。
    alignas(sizeof(uint32_t)) bool isEnableCounter = false;
    alignas(sizeof(uint32_t)) bool isWrite = false;
    uint32_t subCommRankLevel = 0;
    uint32_t level0ChannelNumPerRank = 0;
    ExtraArgs extraArgs = {};
};

// 内联大表形态（aiv_alltoallv_large_*，256 < rankSize <= 768）：与 hccl host 侧
// AivExtraKernelArgsDef<ExtraArgsLarge> 逐字节一致。标量段与 AivExtraKernelArgs 同构
// （独立镜像 + 下方 sizeof static_assert 锁一致性；不用继承，保持 standard-layout，
// offsetof 可用且无 -Winvalid-offsetof 告警）。
struct AivExtraLargeKernelArgs {
    const void* buffersIn = nullptr;
    uint64_t input = 0;
    uint64_t output = 0;
    uint32_t rank = 0;
    uint32_t sendRecvRemoteRank = 0;
    uint32_t rankSize = 0;
    uint64_t len = 0;
    uint32_t dataType = 0;
    uint32_t reduceOp = 0;
    uint32_t root = 0;
    uint32_t tag = 0;
    uint64_t inputSliceStride = 0;
    uint64_t outputSliceStride = 0;
    uint64_t repeatNum = 0;
    uint64_t inputRepeatStride = 0;
    uint64_t outputRepeatStride = 0;
    uint32_t numBlocks = 0;
    bool isOpBase = false;
    const void* headCountMem = nullptr;
    const void* tailCountMem = nullptr;
    const void* addOneMem = nullptr;
    uint32_t counterMemSize = 0;
    // 同 AivExtraKernelArgs：这 3 个字段必须在 extraArgs 之前，否则整体错位
    alignas(sizeof(uint32_t)) bool isEnableCounter = false;
    alignas(sizeof(uint32_t)) bool isWrite = false;
    uint32_t subCommRankLevel = 0;
    uint32_t level0ChannelNumPerRank = 0;
    ExtraArgsLarge extraArgs = {};
};

// 混合传参形态（*_by_ptr_*）：与 hccl host 侧 AivExtraKernelArgsLargeByPtr 逐字节一致。
// hccl 侧同名 static_assert：offsetof(tablesAddr) == offsetof(Large, extraArgs)。
struct AivByPtrKernelArgs {
    const void* buffersIn = nullptr;
    uint64_t input = 0;
    uint64_t output = 0;
    uint32_t rank = 0;
    uint32_t sendRecvRemoteRank = 0;
    uint32_t rankSize = 0;
    uint64_t len = 0;
    uint32_t dataType = 0;
    uint32_t reduceOp = 0;
    uint32_t root = 0;
    uint32_t tag = 0;
    uint64_t inputSliceStride = 0;
    uint64_t outputSliceStride = 0;
    uint64_t repeatNum = 0;
    uint64_t inputRepeatStride = 0;
    uint64_t outputRepeatStride = 0;
    uint32_t numBlocks = 0;
    bool isOpBase = false;
    const void* headCountMem = nullptr;
    const void* tailCountMem = nullptr;
    const void* addOneMem = nullptr;
    uint32_t counterMemSize = 0;
    // 同 AivExtraKernelArgs：这 3 个字段必须在 tablesAddr 之前，否则整体错位
    alignas(sizeof(uint32_t)) bool isEnableCounter = false;
    alignas(sizeof(uint32_t)) bool isWrite = false;
    uint32_t subCommRankLevel = 0;
    uint32_t level0ChannelNumPerRank = 0;
    // devBuf 槽视图设备地址：[sendCounts][sendDispls][recvCounts][recvDispls] 四段连续，
    // 每段 rankSize × u64（表布局契约见 hccl aiv_all_to_all_v_op.h by-ptr 入口）
    const void* tablesAddr = nullptr;
};

static_assert(
    sizeof(ExtraArgs) == 4 * AIV_STUB_MAX_RANK_SIZE_V * sizeof(uint64_t), "ExtraArgs must be 4 inline u64 tables");
static_assert(
    sizeof(ExtraArgsLarge) == 4 * AIV_STUB_MAX_RANK_SIZE_V_LARGE * sizeof(uint64_t),
    "ExtraArgsLarge must be 4 inline u64 tables");
// 三种带标量段的形态：标量段必须完全同构（extraArgs/tablesAddr 落在同一偏移），
// 任何一侧字段增删都会在此编译期报错，而不是运行期按错位布局解析。
static_assert(
    offsetof(AivExtraKernelArgs, extraArgs) == offsetof(AivExtraLargeKernelArgs, extraArgs),
    "scalar section drift between AivExtraKernelArgs and AivExtraLargeKernelArgs");
static_assert(
    offsetof(AivExtraKernelArgs, extraArgs) == offsetof(AivByPtrKernelArgs, tablesAddr),
    "scalar section drift between AivExtraKernelArgs and AivByPtrKernelArgs");
static_assert(
    sizeof(AivByPtrKernelArgs) == offsetof(AivExtraKernelArgs, extraArgs) + sizeof(const void*),
    "AivByPtrKernelArgs must be scalar section plus one table pointer");
static_assert(
    sizeof(AivExtraLargeKernelArgs) == offsetof(AivExtraKernelArgs, extraArgs) + sizeof(ExtraArgsLarge),
    "AivExtraLargeKernelArgs must be scalar section plus inline large tables");
// 采集/重放按 POD 整块 memcpy 序列化（graph_capture / LaunchAivKernelRaw），不得引入非平凡成员
static_assert(
    std::is_trivially_copyable<AivKernelArgs>::value && std::is_trivially_copyable<AivExtraKernelArgs>::value
        && std::is_trivially_copyable<AivExtraLargeKernelArgs>::value
        && std::is_trivially_copyable<AivByPtrKernelArgs>::value,
    "AIV host args mirrors must stay trivially copyable");

enum class AivHostArgsAbi {
    kPlain = 0,        // AivKernelArgs：无 extraArgs
    kInlineExtra,      // AivExtraKernelArgs：内联 256 表
    kInlineExtraLarge, // AivExtraLargeKernelArgs：内联 768 表
    kByPtrTables,      // AivByPtrKernelArgs：标量 + tablesAddr（四段表在设备内存）
    kMismatch,         // 名称/大小组合非法：调用方必须显式报错，不得猜布局
};

// by-ptr kernel 命名契约：aiv_alltoallv_large_by_ptr_<type> / aiv_urma_alltoallv_large_by_ptr_<type>
inline bool IsAivByPtrKernelName(const std::string& kernelName)
{
    return kernelName.find("_by_ptr_") != std::string::npos;
}

// 内联大表 kernel 命名契约：aiv_alltoallv_large_<type>（仅 alltoallv 家族存在 large 形态；
// URMA 无内联大表，rankSize > 128 直接走 by-ptr）
inline bool IsAivInlineLargeKernelName(const std::string& kernelName)
{
    return kernelName.find("_alltoallv_large_") != std::string::npos && !IsAivByPtrKernelName(kernelName);
}

// 按 kernelName + argsSize 分派，名称与大小必须成对自洽，否则 kMismatch 防呆：
//   - by-ptr 以名称为准（其大小 = 标量段 + 8，与"普通形态 + 尾部填充"存在理论混淆面）；
//   - 内联大表按大小精确匹配，且名称必须是 *_alltoallv_large_*（防 hccl 侧名称/打包漂移）；
//   - 普通内联表保留历史 >= 语义（hccl 尾部追加字段仍可解析公共前缀）。
inline AivHostArgsAbi ClassifyAivHostArgs(const std::string& kernelName, size_t argsSize)
{
    if (IsAivByPtrKernelName(kernelName)) {
        return argsSize == sizeof(AivByPtrKernelArgs) ? AivHostArgsAbi::kByPtrTables : AivHostArgsAbi::kMismatch;
    }
    const bool largeName = IsAivInlineLargeKernelName(kernelName);
    if (argsSize == sizeof(AivExtraLargeKernelArgs)) {
        return largeName ? AivHostArgsAbi::kInlineExtraLarge : AivHostArgsAbi::kMismatch;
    }
    if (largeName) {
        // large 名称但大小不是 large 布局：任何猜测解析都会错位，显式拒绝
        return AivHostArgsAbi::kMismatch;
    }
    if (argsSize >= sizeof(AivExtraKernelArgs)) {
        return AivHostArgsAbi::kInlineExtra;
    }
    if (argsSize >= sizeof(AivKernelArgs)) {
        return AivHostArgsAbi::kPlain;
    }
    return AivHostArgsAbi::kMismatch;
}

// by-ptr 四段表中 recvDispls 段的元素偏移（uint64_t 为单位）：前三段各占 rankSize 个元素
inline constexpr uint64_t AivByPtrRecvDisplsElemOffset(uint32_t rankSize)
{
    return 3ULL * static_cast<uint64_t>(rankSize);
}

inline constexpr uint64_t AivByPtrTablesBytes(uint32_t rankSize)
{
    return 4ULL * static_cast<uint64_t>(rankSize) * sizeof(uint64_t);
}

// 首地址落在物理块内还不够，DSO 会连续读取完整的四段表。
inline constexpr bool IsAivByPtrTablesRangeValid(uint64_t offset, uint64_t phyMemSize, uint32_t rankSize)
{
    return rankSize > 0 && offset <= phyMemSize && AivByPtrTablesBytes(rankSize) <= phyMemSize - offset;
}

} // namespace ops_hccl

#endif // PROXY_LEVEL2_AIV_HOST_ARGS_ABI_H
