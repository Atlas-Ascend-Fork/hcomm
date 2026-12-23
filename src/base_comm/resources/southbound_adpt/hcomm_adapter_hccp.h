/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef HCOMM_ADAPTER_HCCP_H
#define HCOMM_ADAPTER_HCCP_H

#include <vector>
#include <string>

#include "hccp.h"
#include "hccp_ctx.h"

#include "env_config.h"
#include "enum_factory.h"
#include "hccl_rank_graph.h"
// orion 暂时复用
#include "ip_address.h"

namespace hcomm {

// 暂时放在adapter
constexpr uint32_t URMA_EID_LEN = 16;
MAKE_ENUM(HrtNetworkMode, PEER, HDC);

using Eid = HccpEid; // 使用hccp定义的union表示eid
// 当前支持编译定义，后续考虑直接使用hccp数据结构
struct DevEidInfo {
    std::string name{};
    CommAddr commAddr{};
    uint32_t eidIndex{0};
    uint32_t type{0};
    uint32_t dieId{0};
    uint32_t chipId{0};
    uint32_t funcId{0};
    uint32_t devFeature{0};
};

HcclResult IpAddressToHccpEid(const Hccl::IpAddress& ipAddr, Eid& eid);
HcclResult IpAddressToReverseHcclEid(const Hccl::IpAddress& ipAddr, Hccl::Eid& eid);

HcclResult RaGetDevEidInfos(const RaInfo& raInfo, std::vector<DevEidInfo>& devEidInfos);

using RequestHandle = u64;
MAKE_ENUM(
    RequestResult, COMPLETED, NOT_COMPLETED, SOCK_E_AGAIN, INVALID_PARA, GET_REQ_RESULT_FAILED, ASYNC_REQUEST_FAILED);

RequestResult HccpGetAsyncReqResult(RequestHandle& reqHandle);

using CtxHandle = void*;
using JettyHandle = void*;
using TargetJettyHandle = void*;
using JfcHandle = void*;
using TokenIdHandle = void*;

HcclResult HrtRaDumpJettyContext(JettyHandle jettyHandle, u32 jettyId);

MAKE_ENUM(HrtTransportMode, RM);
// STANDARD: URMA标准CreateJetty
// HOST_OFFLOAD: HOST侧展开下沉算子，需要指定sqeBbNum
// HOST_OPBASE: Host展开单算子，需要指定sqeBbNum,
// DEV_USED: 在Dev的APICPU展开算子，STARS不能使用UB DirectWQE的task，可以使用UB DbSend task，不需要指定sqeBbNum
// CACHE_LOCK_DWQE: 该模式下，      STARS仅能使用UB DirectWQE的task，不能使用UB DbSend task,，需要指定sqeBbNum
// CCU_CCUM_CACHE: 不需要指定sqeBbNum
// CCU_TA_CACHE: A6 CCU专用
MAKE_ENUM(HrtJettyMode, STANDARD, HOST_OFFLOAD, HOST_OPBASE, DEV_USED, CACHE_LOCK_DWQE, CCU_CCUM_CACHE, CCU_TA_CACHE);
MAKE_ENUM(HrtUbJfcMode, NORMAL, STARS_POLL, CCU_POLL, USER_CTL);
using HrtRaUbCreateJettyParam = struct HrtRaUbJettyCreateParamDef {
    JfcHandle sjfcHandle{nullptr};
    JfcHandle rjfcHandle{nullptr};

    // CCU的DB需要注册，填写tokenValue
    u32 tokenValue{0};
    TokenIdHandle tokenIdHandle{0};

    HrtJettyMode jettyMode{HrtJettyMode::STANDARD};

    // 如果jettyId为0，则代表UB自行申请jetty,如果jettyId不为0，则代表使用预留jetty id
    // [1024, 1024 +127]为ccuJetty预留的id
    // [1024 + 192, 1024 + 192 + 4K - 1]为starsJetty预留的id
    u32 jettyId{0};

    // 指定内存，需要填写的参数，CCU类型 和 DEV_USED类型需要填写
    u64 sqBufVa{0};
    u32 sqBufSize{0};
    // 指定sqeBB资源起始id，当前预留
    u32 sqeBufIndex{0};

    // HOST_OFFLOAD / HOST_OPBASE / CACHE_LOCK_DWQE 类型的Jetty ，需要指定WQEBB的数目
    // STANDARD 类型Jetty，该参数代表SQ深度
    u32 sqDepth{0};
    u32 rqDepth{64};
    HrtTransportMode transMode{HrtTransportMode::RM}; // 仅能使用RM模式的Jetty
    u8 errTimeout{16};
    /// 低 4bit 映射 UB Jetty 创建属性中的 priority（attr.ub.priority = qos & 0xF）
    u32 qos{EnvConfig::UB_QOS_DEFAULT};

    HrtRaUbJettyCreateParamDef() {}

    HrtRaUbJettyCreateParamDef(
        JfcHandle sjfcHandle, JfcHandle rjfcHandle, u32 tokenValue, TokenIdHandle tokenIdHandle, HrtJettyMode jettyMode,
        u32 jettyId, u64 sqBufVa, u32 sqBufSize, u32 sqeBufIndex, u32 sqDepth, u8 errTimeout = 16)
        : sjfcHandle(sjfcHandle),
          rjfcHandle(rjfcHandle),
          tokenValue(tokenValue),
          tokenIdHandle(tokenIdHandle),
          jettyMode(jettyMode),
          jettyId(jettyId),
          sqBufVa(sqBufVa),
          sqBufSize(sqBufSize),
          sqeBufIndex(sqeBufIndex),
          sqDepth(sqDepth),
          errTimeout(errTimeout)
    {}
};

constexpr u32 HRT_UB_QP_KEY_MAX_LEN = 64; // UB 最大的QpKey长度

using HrtRaUbJettyCreatedOutParam = struct HrtRaUbJettyCreatedOutParamDef {
    JettyHandle handle{0};
    u8 key[HRT_UB_QP_KEY_MAX_LEN]{0};
    u64 jettyVa{0};
    u32 uasid{0};
    u32 id{0};
    u32 keySize{0};
    u64 dbVa{0};
    u32 dbTokenId{0};
};

HcclResult
HccpUbCreateJetty(const CtxHandle ctxhandle, const HrtRaUbCreateJettyParam& in, HrtRaUbJettyCreatedOutParam& out);

HcclResult HccpUbCreateJettyAsync(
    const CtxHandle ctxhandle, const HrtRaUbCreateJettyParam& in, std::vector<char>& out, void*& jettyHandle,
    RequestHandle& reqHandle);

MAKE_ENUM(JettyStatus, RESET, READY, SUSPENDED, ERROR);
constexpr u32 MAX_JETTY_QUERY_NUM = 128;
HcclResult HccpBatchQueryJettyStatus(
    const CtxHandle ctxHandle, const std::vector<JettyHandle>& jettyHandles, std::vector<JettyStatus>& jettyAttrs,
    u32& num);

using HrtRaUbJettyImportedOutParam = struct HrtRaUbJettyImportedOutParamDef {
    TargetJettyHandle handle{0};
    u64 targetJettyVa{0};
    u32 tpn{0};
};

MAKE_ENUM(TpProtocol, CTP, RTP, UBOE);

struct JettyImportCfg {
    u64 localTpHandle{0};
    u64 remoteTpHandle{0};
    u64 localTag{0}; // tag是hccp预留字段，暂不需要赋值
    u32 localPsn{0};
    u32 remotePsn{0};
    TpProtocol protocol{TpProtocol::INVALID};
};

HcclResult HccpUbTpImportJetty(
    const CtxHandle ctxHandle, u8* key, const u32 keyLen, const u32 tokenValue, const JettyImportCfg& jettyImportCfg,
    HrtRaUbJettyImportedOutParam& out);

using HccpUbJettyImportedInParam = struct HccpUbJettyImportedInParamDef {
    u8* key{nullptr};
    u32 keyLen{0};
    u32 tokenValue{0};
    JettyImportCfg jettyImportCfg{};
};

HcclResult HccpUbTpImportJettyAsync(
    const CtxHandle ctxHandle, const HccpUbJettyImportedInParam& in, std::vector<char>& out, void*& remQpHandle,
    RequestHandle& reqHandle);

HcclResult HccpRaTlvCcuCustomChannel(int32_t devLogicId, void* customIn, void* customOut);

HcclResult HccpRaTlvRequestForCustomChannel(void* tlvHandle, unsigned int msgType, void* customIn, void* customOut);

HcclResult HccpRaGetDevBaseAttr(void* ctxHandle, struct DevBaseAttr* attr);

/**
 * @brief 查询已初始化HCCP Context对应URMA Device是否支持CTP
 */
HcclResult HccpGetCtpEnable(void* ctxHandle, bool& ctpEnable);

constexpr u32 GET_UBOE_FLAG_ENABLE_OPCODE = 57;
constexpr u32 GET_UBOE_FLAG_ENABLE_VERSION = 2;
constexpr u32 UBOE_DEV_FLAG_RIGHT_SHIFT = 19;

HcclResult HccpGetUboeFlagEnable(const u32 devPhyId);

struct DeviceNicIfAddr {
    int family{0};
    int scopeId{0};
    HccpIpAddr ip{};
    std::string ifName{};
};

// 驱动包不支持返回HCCL_E_NOT_SUPPORT，设备未配置IP返回HCCL_E_NOT_FOUND
HcclResult GetDeviceNicIfAddrs(u32 devicePhyId, std::vector<DeviceNicIfAddr>& nicAddrs);

// 网卡地址缓存：按 devicePhyId 缓存过滤后的查询结果，命中时完全绕开会话建立与网络查询；
// 设备 reset/refresh 时经 InvalidateNicAddrCache 失效，下次查询重新拉取。
// 代际契约：SetNicAddrCache 仅在 generation 与当前代际相等时写入，否则丢弃；
// 调用方必须在查询前用 GetNicAddrCacheGeneration 采样，查询后原样回传，防止 reset 竞态回填旧地址。
bool GetNicAddrCache(u32 devicePhyId, std::vector<DeviceNicIfAddr>& nicAddrs);
uint64_t GetNicAddrCacheGeneration(u32 devicePhyId);
void SetNicAddrCache(u32 devicePhyId, const std::vector<DeviceNicIfAddr>& nicAddrs, uint64_t generation);
void InvalidateNicAddrCache(u32 devicePhyId);

/**
 * @brief 使用已初始化的HCCP Context将Device上的UBoE EID查询为IPv4地址
 */
HcclResult HccpGetIpByEid(void* ctxHandle, const CommAddr& eidAddr, CommAddr& ipAddr);

inline bool HccpCheckUboeSupported(const u32 devFeature)
{
    // 设备特性位掩码, 右移取UBOE标志位, 值为1表示支持
    return (devFeature >> UBOE_DEV_FLAG_RIGHT_SHIFT) & 1;
}

/**
 * @brief 通过 RaCtxNotifyEvent 通知 HCCP 开始/结束 DFX 快照采集。
 * @note start：按 (设备, die) 去重，每个 die 无论成败只通知一次；
 *       end：一次故障全局结束——任一次通信故障触发 end 时，结束本进程内所有已成功 start 的 die
 *       （跨设备、跨 die，各用其 start 时的 ctxHandle 下发）。多卡单进程场景下，任意设备的故障
 *       都会连带结束本进程内其他设备的采集；进程退出/设备 reset 由 HccpResetDfxSnapshot 按设备清理。
 */
HcclResult HccpNotifyDfxSnapshot(void* ctxHandle, u32 devPhyId, u32 dieId, bool start);

void HccpResetDfxSnapshot(u32 devPhyId);
} // namespace hcomm
#endif // HCOMM_ADAPTER_HCCP_H
