/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AIV_HCOMM_SIM_TYPES_H
#define AIV_HCOMM_SIM_TYPES_H

// 仿真桩：复刻 devkit 中 kernel 可见的 Hcomm 类型，来源是两个真机头：
//   1) asc/include/adv_api/hcomm/hcomm_common.h
//        ChannelHandle / BufDesc / CommProtocol / HcommUrmaReduceOp
//        （该头另有等价的公开 WqeEntry；AIV URMA 只用 UrmaWqeEntry，故未复刻）
//   2) asc/impl/adv_api/detail/hcomm/common/hcomm_inner_def.h
//        UrmaWqeEntry / URMA_DEFAULT_CFG / URMA_INLINE_CFG / MultiChannelHandle /
//        UbcBatchHandle / UbcMultiBatchHandle / HandleTraits / BatchHandle
//
// 不引入 hcomm.h（那是 Hcomm 类的声明，见 hcomm_sim.h），也不引入 hcomm_host.h：
// host 侧的全局 ::MultiChannelHandle 是 uint64_t 别名，kernel 侧用的是
// AscendC::MultiChannelHandle（enum class，定义在 hcomm_inner_def.h）。
//
// 只复刻 “编译期 + 语义” 需要的部分：协议枚举、句柄、WQE 配置、batch 句柄。
// 不复刻 SqContext/CqContext/BatchQueueCursor/远端 token 等设备内部结构 —— 本方案不建模 SQ/CQ。
//
// 取值必须与 devkit 9.2+ 一致，否则真实 kernel 的行为假设（odr/fence/cqe/inlineEn）会漂移。

#include <cstdint>

#include "ascendc_base_stub.h"
#include "local_tensor_stub.h"

// device 侧的地址空间限定符；仿真环境统一退化为普通指针。
#ifndef __ubuf__
#define __ubuf__
#endif
#ifndef __gm__
#define __gm__
#endif

namespace AscendC {
using ChannelHandle = uint64_t;

// 多通道句柄：本版未建模，仅保留类型使 kernel 侧重载可解析。
enum class MultiChannelHandle : uint64_t {};

/** @brief scatter/gather 场景下的本地 GM 缓冲段描述。 */
struct BufDesc {
    GM_ADDR addr; ///< 本地 GM 缓冲段起始地址。
    uint32_t len; ///< 缓冲段长度，单位字节。
};

#pragma pack(push, 1)
/** @brief WQE 控制配置。RoCE 路径只用 cqe 与 fence，其余字段忽略。 */
struct UrmaWqeEntry {
    uint32_t odr : 3; ///< 乱序属性。bit[1:0]：执行序（00 无序、01 松弛序、10 强序）；bit[2]：完成序。
    uint32_t fence : 1;    ///< 置 1 表示本条 WQE 等待此前所有 WQE 完成。
    uint32_t se : 1;       ///< 置 1 表示完成时触发远端事件通知。
    uint32_t cqe : 1;      ///< 置 1 表示完成时产生一个完成队列条目。
    uint32_t inlineEn : 1; ///< 置 1 表示数据内联在 WQE 里，不引用 SGE。
} __attribute__((packed));
#pragma pack(pop)

static constexpr UrmaWqeEntry URMA_DEFAULT_CFG = {.odr = 5, .fence = 1, .se = 0, .cqe = 1, .inlineEn = 0};
static constexpr UrmaWqeEntry URMA_INLINE_CFG = {.odr = 5, .fence = 1, .se = 0, .cqe = 1, .inlineEn = 1};

/**
 * @brief 通信协议类型枚举（与 devkit CommProtocol 取值一致）
 */
typedef enum {
    COMM_PROTOCOL_RESERVED = -1,
    COMM_PROTOCOL_HCCS = 0,
    COMM_PROTOCOL_ROCE = 1,
    COMM_PROTOCOL_PCIE = 2,
    COMM_PROTOCOL_SIO = 3,
    COMM_PROTOCOL_UB_CTP = 4,
    COMM_PROTOCOL_UBC_CTP = COMM_PROTOCOL_UB_CTP,
    COMM_PROTOCOL_UBC_TP = 5,
    COMM_PROTOCOL_UB_MEM = 6,
    COMM_PROTOCOL_UBOE = 7,
    COMM_PROTOCOL_HCCS_ONLY = 8,
    COMM_PROTOCOL_UB_RTP = 9,
    COMM_PROTOCOL_UBG = COMM_PROTOCOL_UB_RTP,
} CommProtocol;

enum class HcommUrmaReduceOp : uint32_t {
    MAX = 0x8U,
    MIN = 0x9U,
    SUM = 0xAU,
};

// ---------------------------------------------------------------------------
// Batch 句柄
//
// 真实 devkit 通过 HandleTraits 把 ChannelHandle 映射到 UbcBatchHandle（含 SQ/CQ 上下文）。
// 仿真侧保留同样的类型关系（kernel 里 BatchHandle<T> 的推导必须成立），但内容只留记录所需：
// 通道、UB 工作区、容量、已攒任务数。
// ---------------------------------------------------------------------------
struct UbcBatchHandle {
    ChannelHandle channelHandle{0};
    LocalTensor<uint8_t> buffer{};
    // 容量以 64B WQEBB 计（真机 bufferCapacity = buffLen / HCOMM_URMA_WQEBB_SIZE）。
    uint32_t bufferCapacity{0};
    // 已攒的 WQE 条数（每次 Write 调用 +1），仅用于审计/复位。
    uint32_t pending{0};
    // 已攒的 WQEBB 数：普通写 1、带 notify 写 2、inline 写 1。
    // 真机用它做 "preSqCnt > bufferCapacity" 的容量 TRAP，仿真侧同样据此判容量。
    uint32_t pendingWqeBb{0};
    bool valid{false};
};

typedef struct {
    UbcBatchHandle handle;
    ChannelHandle channelHandle;
    uint32_t channelNum;
    uint32_t reserved;
    uint64_t remoteInfoAddr;
} UbcMultiBatchHandle;

template <typename T>
struct HandleTraits;

template <>
struct HandleTraits<ChannelHandle> {
    using BatchHandleType = UbcBatchHandle;
};

template <>
struct HandleTraits<MultiChannelHandle> {
    using BatchHandleType = UbcMultiBatchHandle;
};

template <typename T>
using BatchHandle = typename HandleTraits<T>::BatchHandleType;

template <>
struct HandleTraits<UbcBatchHandle> {
    using BatchHandleType = UbcBatchHandle;
    using ChannelType = ChannelHandle;
};

template <>
struct HandleTraits<UbcMultiBatchHandle> {
    using BatchHandleType = UbcBatchHandle;
    using ChannelType = MultiChannelHandle;
};
} // namespace AscendC

#endif // AIV_HCOMM_SIM_TYPES_H
