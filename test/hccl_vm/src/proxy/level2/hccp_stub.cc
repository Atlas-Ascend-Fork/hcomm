/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// 日志染色: 模块 tag (须在 include sim_log.h 之前)
#define HCCL_VM_MODULE "HCCP_STUB"

#include <algorithm>
#include <arpa/inet.h>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <fstream>
#include <ifaddrs.h>
#include <iostream>
#include <map>
#include <mutex>
#include <net/if.h>
#include <netinet/in.h>
#include <string>
#include <sys/socket.h>
#include <type_traits>
#include <unordered_map>
#include <unistd.h>
#include <utility>
#include <vector>

#include "acl/acl_base.h"
#include "acl/acl_rt.h"
#include "hccl_proxy_common.h"
#include "atrace_types.h"
#include "dtype_common.h"
#include "stat/res_stat.h"
#include "sim_log.h"
#include "sim_capacity_limits.h"
#include "hccp_common.h"
#include "hcomm/hcomm_res_defs.h"
#include "hccp_ctx.h"
#include "hccp_async_request.h"
#include "hccp_tlv.h"
#include "hccp_socket_mode.h"
#include "sim_ip_address.h"
#include "sim_common_defs.h"
#include "mem.h"
#include "rts_device.h"
#include "runtime/base.h"
#include "store_sim_device_memory_manager.h"
#include "store_sim_memory_manager.h"
#include "operation_data/operation_data_ops.h"
#include "runtime_state/db_sim_runner_common.h"
#include "runtime_state/db_sim_runner_ops.h"
#include "runtime_state/sim_tp_protocol.h"

#include "device_spec/device_spec_registry.h"
#include "device_spec/device_spec_types.h"
#include "resource_limit_manager.h"
#include "storage/table_access.h"
#include "store_sim_run_mode.h"
#include "ibv_dpu_stub.h"
#include "sim_aicpu_pipe_msg.h"
#include "sim_sub_process_manager.h"

extern uint64_t g_cur_server_key;

struct FakeQpCache {
    struct ibv_qp* fakeQp;
    struct ibv_cq* sendCq;
    struct ibv_cq* recvCq;
    bool ownsCq;         // CQ 是否由本处内部创建（如 loopback），需在销毁时 delete
    uint64_t pairedQpId; // loopback 配对的另一端 QP DB id，0 表示无配对
    struct ibv_qp* pairedFakeQp;
    struct ibv_cq* pairedSendCq;
    struct ibv_cq* pairedRecvCq;
};
struct WhiteListInfo {
    void* sockWrap;
    struct SocketWlistInfoT* wlistDataArray;
    unsigned int num;
};
struct RmaImportInfo {
    void* rmaWrap;
    struct MrImportInfoT* memImpInfoArray;
    unsigned int memImpNum;
    struct QpImportInfoT* jettyImportInfoArray;
    unsigned int jettyImpNum;
};

// Jetty相关结构体（复用SDK的QpCreateAttr和QpCreateInfo）
struct JettyResInfo {
    struct QpCreateAttr in;
    struct QpCreateInfo out;
};

struct JettyRelatedResInfo {
    bool jfcShare;
    struct CqInfoT* jfcResInfoArray;
    unsigned int jfcNum;
    struct JettyResInfo* jettyResInfoArray;
    unsigned int jettyNum;
};

// TP相关结构体
struct TpResInfo {
    struct GetTpCfg cfg;
    unsigned int getAttrBitmap;
    unsigned int setAttrBitmap;
    struct TpAttr attr;
    struct HccpTpInfo tpInfo;
};

// Segment相关结构体
struct SegmentResInfo {
    struct MrRegInfoT* regInfoArray;
    unsigned int num;
};

// 批量RMA资源准备的主结构
struct RmaResInfo {
    void* rmaWrap;
    struct JettyRelatedResInfo jettyRelatedResInfo;
    struct TpResInfo tpResInfo;
    struct SegmentResInfo segResInfo;
};

struct RmaResErrorInfo {
    int resType; // 1.jetty相关 2.Tp相关 3.Segment相关 4.其他
    struct ErrorInfo errInfo;
};

static std::mutex g_fakeQpCacheMutex;
static std::unordered_map<uint64_t, FakeQpCache> g_fakeQpCache;

// 惰性解析真实 HCCP 符号统一走 hccl_proxy_common.h 的 DlsymRealWithFallback(RTLD_NEXT + 按 SONAME
// fallback dlopen + 句柄缓存), 不再本地维护缓存表。libra.so 作为 fallback SONAME, 命中场景与
// 原 RTLD_NEXT 一致(真实 libra.so 因 libhcomm DT_NEEDED 早已 eager 加载)。
// ccu_mem_info/ccu_mem_rsp 布局与 hcomm orion_adapter_hccp.h（PR 6186 后）一致；
// 工具侧自建、不 include hcomm 头，避免与 hcomm 移入 Hccl 命名空间的同名定义二义。
struct ccu_mem_info {
    unsigned int long long mem_va;
    unsigned int mem_size;
    unsigned int resv[1];
};

struct ccu_mem_rsp {
    unsigned int die_id;
    unsigned int num;
    struct ccu_mem_info list[64U];
};

namespace {

// hcomm CcuMemTypeBitmap 位定义（orion_adapter_hccp.h 的 enum）。工具侧自建常量而不
// include hcomm 头：hcomm 的同名 struct/enum 在 Hccl 命名空间，引入其头会产生二义性。
constexpr uint64_t kCcuMemTypeBitIns = 1ULL << 0;
constexpr uint64_t kCcuMemTypeBitGsa = 1ULL << 1;
constexpr uint64_t kCcuMemTypeBitXn = 1ULL << 2;
constexpr uint64_t kCcuMemTypeBitCke = 1ULL << 3;
constexpr uint64_t kCcuMemTypeBitPfe = 1ULL << 5;
constexpr uint64_t kCcuMemTypeBitChn = 1ULL << 6;
constexpr uint64_t kCcuMemTypeBitJettyCtx = 1ULL << 7;
constexpr uint64_t kCcuMemTypeBitMissionCtx = 1ULL << 8;
constexpr uint64_t kCcuMemTypeBitLoopCtx = 1ULL << 9;

// memTypeBitmap 位 → device spec region 类型的映射表；按位升序即应答下标顺序
// （与 regions 的 offset 升序一致：INSTR < GSA < XN < CKE < PFE < CHN < JETTY < MISSION < LOOP）。
struct CcuMemTypeBitToRegion {
    uint64_t bit;
    sim::devspec::CcuResType type;
};
constexpr CcuMemTypeBitToRegion kCcuMemTypeBitToRegions[] = {
    {kCcuMemTypeBitIns, sim::devspec::CcuResType::INSTR},
    {kCcuMemTypeBitGsa, sim::devspec::CcuResType::GSA},
    {kCcuMemTypeBitXn, sim::devspec::CcuResType::XN},
    {kCcuMemTypeBitCke, sim::devspec::CcuResType::CKE},
    {kCcuMemTypeBitPfe, sim::devspec::CcuResType::PFE},
    {kCcuMemTypeBitChn, sim::devspec::CcuResType::CHANNEL},
    {kCcuMemTypeBitJettyCtx, sim::devspec::CcuResType::JETTY},
    {kCcuMemTypeBitMissionCtx, sim::devspec::CcuResType::MISSION},
    {kCcuMemTypeBitLoopCtx, sim::devspec::CcuResType::LOOP},
};

/**
 * 判断 memTypeBitmap 是否为"全量枚举 CCU 资源空间"的请求（legacy 950 流程）。
 *
 * @param memTypeBitmap 请求位图（CcuMemReq.memTypeBitmap）
 * @return 全量枚举返回 true（须走"窗口+全部区域"应答）；按位请求返回 false
 * @note 区分特征取 INS 位（bit0）而非写死全量掩码：legacy GetMemTypeVector 首元素
 *       恒为 CCU_MEMTYPE_INS，全量 bitmap 必含该位；开源 960 流程按 PR 6186 固定发
 *       XN|CKE（0xC，不含 INS）。hcomm 增删 GetMemTypeVector 类型位不影响本判定
 *       （线上版本已去掉 LOOP_CKE，全量=0xf00007fef；写死 0xF0007FFF 会误判成
 *       按位请求、丢掉 72M 窗口条目 → legacy ccuRmaBufferMap 匹配失败）。bitmap 为
 *       0 视为全量枚举，保持对旧调用方的兼容（旧实现本就不看 bitmap）。
 */
bool IsWholeSpaceCcuMemRequest(const uint64_t memTypeBitmap)
{
    return memTypeBitmap == 0 || (memTypeBitmap & kCcuMemTypeBitIns) != 0;
}

/**
 * 解析当前进程的 CCU die 基址与 device spec regions（两条流程共用）。
 *
 * @param dieId    目标 die
 * @param dieBase  输出：CCU die 基址（GetCcuResourceBaseAddr 解析）
 * @param specRow  输出：当前 device 的规格行（legacy 应答取 resource_space_size 用）
 * @param regions  输出：该规格的 regions（offset 升序）
 * @return 解析成功返回 true；失败原因已打日志，返回 false
 */
bool ResolveCcuDieRegions(
    const uint32_t dieId, uint64_t& dieBase, sim::runtime::DeviceSpec& specRow,
    std::vector<sim::runtime::DeviceSpecRegion>& regions)
{
    const uint64_t devKey = sim::runtime::GetCurrDeviceId();
    if (devKey == 0) {
        HCCL_VM_ERROR("GetCcuMemInfo: cannot resolve current device (GetCurrDeviceId returned 0)");
        return false;
    }
    if (!sim::runtime::GetCcuResourceBaseAddr(devKey, dieId, dieBase) || dieBase == 0) {
        HCCL_VM_ERROR("GetCcuMemInfo: resolve ccu base addr failed, dev={} die={}", devKey, dieId);
        return false;
    }
    if (sim::runtime::GetDeviceSpecByDeviceKey(devKey, specRow) != ACL_SUCCESS) {
        HCCL_VM_ERROR("GetCcuMemInfo: cannot find device spec for dev={}", devKey);
        return false;
    }
    if (!sim::runtime::GetDeviceSpecRegions(specRow.id, regions) || regions.empty()) {
        HCCL_VM_ERROR("GetCcuMemInfo: no regions for spec id={}", specRow.id);
        return false;
    }
    return true;
}

/**
 * 按 memTypeBitmap 过滤 spec regions 并填入 TLV 应答（PR 6186 开源/960 流程）。
 *
 * @param dieBase       CCU die 基址；段 mem_va = dieBase + region.offset
 * @param memTypeBitmap 请求的类型位图（CcuMemReq.memTypeBitmap）
 * @param regions       device spec regions
 * @param rsp           输出：list 按 bitmap 位序填充（hcomm 按位序反推段下标，XN→0/CKE→1），num 为段数
 * @return 填入的段数
 * @note 只返回 spec 已建模且类型位被请求的 region；MS_BLOCK/CQE 等未建模类型静默跳过。
 *       应答不含 72M 窗口条目——开源流程强校验 num==CCU_REMOTE_SEG_NUM(2)，多一条即失败。
 */
uint32_t FillCcuMemInfoByBitmap(
    const uint64_t dieBase, const uint64_t memTypeBitmap, const std::vector<sim::runtime::DeviceSpecRegion>& regions,
    ccu_mem_rsp& rsp)
{
    rsp.num = 0;
    for (const auto& [bit, type] : kCcuMemTypeBitToRegions) {
        if ((memTypeBitmap & bit) == 0) {
            continue;
        }
        const auto it = std::find_if(regions.begin(), regions.end(), [type](const sim::runtime::DeviceSpecRegion& r) {
            return r.type == static_cast<uint16_t>(type);
        });
        if (it == regions.end()) {
            HCCL_VM_WARN("GetCcuMemInfo: requested memType bit[0x{:x}] has no spec region, skip", bit);
            continue;
        }
        ccu_mem_info info = {0, 0, {0}};
        info.mem_va = dieBase + it->offset;
        info.mem_size = (it->size > UINT32_MAX) ? UINT32_MAX : static_cast<unsigned int>(it->size);
        rsp.list[rsp.num++] = info;
    }
    return rsp.num;
}

} // namespace

namespace {
std::mutex g_v4CompatEidAliasMutex;
// deviceKey -> (EID字节串 -> EndPoint主键), 仅登记回退命中的纯地址EID(IPv4/IPv6, 如::1.1.0.1)
std::map<uint64_t, std::map<std::string, uint64_t>> g_v4CompatEidAliases;
} // namespace

void RegisterV4CompatEidAlias(uint64_t deviceKey, uint64_t endpointId, const uint8_t* eid)
{
    std::string eidKey(reinterpret_cast<const char*>(eid), URMA_EID_LEN);
    std::lock_guard<std::mutex> lock(g_v4CompatEidAliasMutex);
    g_v4CompatEidAliases[deviceKey].emplace(std::move(eidKey), endpointId);
}

std::vector<std::pair<std::string, uint64_t>> GetV4CompatEidAliases(uint64_t deviceKey)
{
    std::lock_guard<std::mutex> lock(g_v4CompatEidAliasMutex);
    const auto it = g_v4CompatEidAliases.find(deviceKey);
    if (it == g_v4CompatEidAliases.end()) {
        return {};
    }
    return {it->second.begin(), it->second.end()};
}

namespace {
// 业务 PR 将 RdevAttr.isInlineReduceSupported(bool) 改为 extCap(uint32_t), 探测成员以兼容新旧头文件
template <typename T, typename = void>
struct RdevAttrHasExtCap : std::false_type {};
template <typename T>
struct RdevAttrHasExtCap<T, std::void_t<decltype(std::declval<T&>().extCap)>> : std::true_type {};

template <typename T>
void SetRdevAttrInlineReduceCap(T& attr)
{
    if constexpr (RdevAttrHasExtCap<T>::value) {
        attr.extCap = 1;
    } else {
        attr.isInlineReduceSupported = false;
    }
}
} // namespace

namespace {
// 本线程最近一次 HcommEndpointCreate 入参协议(CommProtocol); -1 表示尚未捕获。
// 真机 endpoint 协议经 HcommEndpointCreate -> UbRtpEndpoint/UboeEndpoint::Init ->
// EndpointCtxMgr::Acquire -> RaCtxInit 下传时 CtxInitAttr 不携带协议字段, 故以 TLS 记录,
// 供 RaCtxInit 还原"本次 ctx 为何种协议"做设备能力校验。存储与 Get/Set 落在本编译单元
// (与 RaCtxInit 同源), 使仅链接 hccp_stub.cc 的测试目标也能解析; hcomm_api_stub.cc 经 Set 写入。
thread_local int32_t t_capturedEndpointProtocol = -1;
} // namespace

namespace sim {
int32_t HcommStubGetCapturedEndpointProtocol() { return t_capturedEndpointProtocol; }

void HcommStubSetCapturedEndpointProtocol(int32_t protocol) { t_capturedEndpointProtocol = protocol; }
} // namespace sim

#ifdef __cplusplus
extern "C" {
#endif // __cplusplus

static void* AllocateWqeBuff(uint64_t size)
{
    uint8_t rspCmd;
    uint32_t rspLen = 0;
    RspGetDevPtrPayload rspPayload{};
    ReqGetWqePtrPayload reqPayload{};
    reqPayload.size = size;
    if (sim::GetAicpuProcMgr().Request(
            PIPE_CMD_GET_WQE_PTR, &reqPayload, sizeof(reqPayload), rspCmd, &rspPayload, sizeof(rspPayload), rspLen)
        != 0) {
        HCCL_VM_ERROR("Request PIPE_CMD_GET_WQE_PTR failed.");
        return nullptr;
    }
    HCCL_VM_INFO("alloc wqe buff ptr:{:p}, size:{:d}", (void*)rspPayload.ptr, size);
    return (void*)rspPayload.ptr;
}

static void FreeWqeBuff(void* ptr)
{
    uint8_t rspCmd;
    uint32_t rspLen = 0;
    ReqDevPtrPayload freePayload{};
    RspFreeDevPtrPayload rspPayload{};
    freePayload.ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr));
    if (sim::GetAicpuProcMgr().Request(
            PIPE_CMD_FREE_WQE_PTR, &freePayload, sizeof(freePayload), rspCmd, &rspPayload, sizeof(rspPayload), rspLen)
        != 0) {
        HCCL_VM_ERROR("Request PIPE_CMD_FREE_WQE_PTR failed ");
    }
    HCCL_VM_INFO("free wqe buff ptr:{:p}", ptr);
    return;
}

int SimRaCustomChannel(void* tlvHandle, struct TlvMsg* sendMsg, struct TlvMsg* recvMsg);

//////////////////////RDMA/////////////////////////////

int RaSocketGetVnicIpInfos(
    unsigned int phyId, enum IdType type, unsigned int ids[], unsigned int num, struct IpInfo infos[])
{
    for (unsigned int i = 0; i < num; i++) {
        sim::runtime::Device device{};
        // hccp IdType语义(hccp_common.h): PHY_ID_VNIC_IP→ids[]为物理卡号, SDID_VNIC_IP→ids[]
        // 为super device id. 原实现无视type一律按logic_id查——POD形态下logic_id与physical_id
        // 映射不等(如logic2→phy5), 且仅本进程set过的卡才有logic_id, 必然查空: hcomm
        // InsertPcieFallbackLevel0拿不到vnic ip, fallback层无rank_addr, SocketManager端口map
        // 错乱导致HOST socket建链120s超时(scatter hcclRet=4的直接根因)
        if (type == PHY_ID_VNIC_IP) {
            if (sim::runtime::GetDeviceByPhysicalId(ids[i], device) != ACL_SUCCESS) {
                HCCL_VM_ERROR("get device by phy id {:d} failed.", ids[i]);
                continue;
            }
        } else {
            auto ret = sim::runtime::Db::GetOneByPred<sim::runtime::Device>(
                HcclSim::Storage::Eq(&sim::runtime::Device::super_device_id, ids[i]));
            if (!ret.ok()) {
                HCCL_VM_ERROR("get device by sdid {:d} failed.", ids[i]);
                continue;
            }
            device = *ret;
        }
        uint64_t deviceIdx = device.id;
        auto endPointsResult = sim::runtime::Db::GetByPred<sim::runtime::EndPoint>(HcclSim::Storage::And(
            HcclSim::Storage::Eq(&sim::runtime::EndPoint::device_id, deviceIdx),
            HcclSim::Storage::Eq(&sim::runtime::EndPoint::status, 1)));
        if (!endPointsResult.ok() || !endPointsResult.value.has_value() || endPointsResult.value->empty()) {
            HCCL_VM_ERROR("no endpoints found for device {:d}", deviceIdx);
            continue;
        }
        const auto& endPoints = *endPointsResult.value;

        // EID直接取DB原值下发: 高位字节含super pod/die/port编码, 由ip_addr反推会清零高位,
        // 导致后续RaSocketInit按EID全字节匹配失败(port号非0的拓扑如pciesw必然触发)
        Eid eid{};
        (void)memcpy(eid.raw, endPoints[0].eid, URMA_EID_LEN);
        IpAddress addr(eid);
        auto binaryAddr = addr.GetBinaryAddress();
        infos[i].family = addr.GetFamily();
        infos[i].ip.addr = binaryAddr.addr;
        infos[i].ip.addr6 = binaryAddr.addr6;
        HCCL_VM_INFO(
            "phyId:{:d} ids:{}, type:{:d} infos[{:d}]={} eid={}", phyId, ids[i], (int)type, i, endPoints[0].ip_addr,
            addr.EidToHexString().c_str());
    }

    return 0;
}

int RaGetInterfaceVersion(unsigned int phyId, unsigned int interfaceOpcode, unsigned int* interfaceVersion)
{
    *interfaceVersion = 2; // GET_UBOE_FLAG_ENABLE_VERSION
    return 0;
}

int RaGetTsqpDepth(void* rdevHandle, unsigned int* tempDepth, unsigned int* qpNum)
{
    HCCL_VM_DEBUG("is empty");
    return 0;
}
int RaSetTsqpDepth(void* rdevHandle, unsigned int tempDepth, unsigned int* qpNum)
{
    HCCL_VM_DEBUG("is empty");
    return 0;
}

int RaRdevGetSupportLite(void* rdmaHandle, int* supportLite)
{
    if (rdmaHandle == nullptr || supportLite == nullptr) {
        HCCL_VM_ERROR("invalid params, rdmaHandle: {}, supportLite: {}", rdmaHandle, (void*)supportLite);
        return -1;
    }
    *supportLite = 1;
    uint64_t handleVal = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(rdmaHandle));
    HCCL_VM_INFO("rdmaHandle:{:d} supportLite:1", handleVal);
    return 0;
}

int RaSocketSetWhiteListStatus(unsigned int enable)
{
    HCCL_VM_DEBUG("is empty");
    return 0;
}

int RaSocketGetWhiteListStatus(unsigned int* enable)
{
    HCCL_VM_DEBUG("is empty");
    return 0;
}

extern struct ibv_context* CreateFakeIbvContext();
extern struct ibv_cq* CreateFakeCq(uint32_t cqe);
extern struct ibv_qp* CreateFakeQp(struct ibv_cq* sendCq, struct ibv_cq* recvCq, uint32_t qpNum);

static std::mutex g_fakeCqMapMutex;
static std::unordered_map<uint64_t, std::pair<struct ibv_cq*, struct ibv_cq*>> g_fakeCqByRaCqId;

int RaNormalQpCreate(void* rdevHandle, struct ibv_qp_init_attr* qpInitAttr, void** qpHandle, void** qp)
{
    if (rdevHandle == nullptr || qpInitAttr == nullptr || qpHandle == nullptr || qp == nullptr) {
        HCCL_VM_ERROR(
            "invalid params: rdevHandle={}, qpInitAttr={}, qpHandle={}, qp={}", (void*)rdevHandle, (void*)qpInitAttr,
            (void*)qpHandle, (void*)qp);
        return -1;
    }

    uint64_t raDevId = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(rdevHandle));

    auto raDevOpt = sim::runtime::Db::GetById<sim::runtime::RaDevice>(raDevId);
    if (!raDevOpt.ok()) {
        HCCL_VM_ERROR("RaDevice {:d} not found", raDevId);
        return -1;
    }

    static std::atomic<uint32_t> s_normalQpNumCounter{1};
    uint32_t qpNum = (static_cast<uint32_t>(getpid() & 0xFFFF) << 16) | s_normalQpNumCounter.fetch_add(1);

    struct ibv_cq* sendCq = qpInitAttr->send_cq;
    struct ibv_cq* recvCq = qpInitAttr->recv_cq;
    if (sendCq == nullptr || recvCq == nullptr) {
        HCCL_VM_ERROR("qpInitAttr CQs are null sendCq={:p} recvCq={:p}", (void*)sendCq, (void*)recvCq);
        return -1;
    }

    auto* fakeQp = CreateFakeQp(sendCq, recvCq, qpNum);
    if (fakeQp == nullptr) {
        HCCL_VM_ERROR("failed to create fake QP");
        return -1;
    }

    sim::runtime::RaQP qpInfo{};
    qpInfo.state = 0;
    qpInfo.ra_dev_id = raDevId;
    qpInfo.qp_num = qpNum;
    qpInfo.type = qpInitAttr->qp_type;
    qpInfo.send_cq_handle = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(sendCq));
    qpInfo.recv_cq_handle = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(recvCq));
    qpInfo.mode = 3;
    qpInfo.pid = static_cast<uint64_t>(getpid());

    qpInfo.id = 0;
    auto inserted = sim::runtime::Db::Add<sim::runtime::RaQP>(qpInfo);
    if (!inserted.ok() || !inserted.value.has_value()) {
        return -1;
    }
    auto id = inserted.value->value;
    void* qpId = reinterpret_cast<void*>(static_cast<uintptr_t>(id));
    *qpHandle = qpId;
    *qp = fakeQp;

    {
        std::lock_guard<std::mutex> lock(g_fakeQpCacheMutex);
        g_fakeQpCache[id] = {fakeQp, sendCq, recvCq, false, 0, nullptr, nullptr, nullptr};
    }

    RegisterDpuQp(fakeQp, id, qpNum, static_cast<uint32_t>(raDevOpt.value->device_id), sendCq, recvCq);

    HCCL_VM_INFO(
        "raDev={:d}, id={:d}, qp_num={:d}, type={:d}, "
        "qpHandle={:p}, qp={:p}, sendCq={:p}, recvCq={:p}",
        raDevId, id, qpInfo.qp_num, qpInfo.type, qpId, *qp, (void*)sendCq, (void*)recvCq);
    return 0;
}

// 清理单个 fake QP 的 g_dpuCtx 映射并释放 fake 资源（fakeQp、ownsCq 时的 CQ）。
// 本端与 loopback 配对端共用同一套逻辑，避免两份实现漂移。
static void CleanupOneFakeQp(const FakeQpCache& ctx)
{
    if (ctx.fakeQp != nullptr) {
        std::lock_guard<std::mutex> lock(g_dpuCtx.mtx);
        g_dpuCtx.qpInfo.erase(ctx.fakeQp);
        if (ctx.sendCq != nullptr) {
            g_dpuCtx.sendCqToQp.erase(ctx.sendCq);
            g_dpuCtx.pendingWqeCount.erase(ctx.sendCq);
            g_dpuCtx.pendingWrIds.erase(ctx.sendCq);
        }
        if (ctx.recvCq != nullptr) {
            g_dpuCtx.recvCqToQp.erase(ctx.recvCq);
        }
    }

    delete ctx.fakeQp;
    if (ctx.ownsCq) {
        delete ctx.sendCq;
        delete ctx.recvCq;
    }
}

// 线程安全地从 g_fakeQpCache 查询 fakeQp 指针，未命中返回 nullptr。
static struct ibv_qp* LookupFakeQp(uint64_t qpId)
{
    std::lock_guard<std::mutex> lock(g_fakeQpCacheMutex);
    auto it = g_fakeQpCache.find(qpId);
    return (it != g_fakeQpCache.end()) ? it->second.fakeQp : nullptr;
}

// 统一清理 fake QP/CQ 资源：从 g_fakeQpCache 移除、清 g_dpuCtx 映射、delete 指针。
// ownsCq=true 时 CQ 由本处内部创建（如 loopback），需 delete；否则 CQ 归 RaCqCreate 所有，不在此 delete。
// 若存在 loopback 配对端，一并清理其 fake 资源、g_dpuCtx 映射与 DB 记录，避免泄漏。
// 注意：本端 QP 的 DB 记录(RaQP)由调用方删除，配对端 DB 记录在此删除。
static void CleanupFakeQpResources(uint64_t qpId)
{
    FakeQpCache entry{};
    FakeQpCache paired{};
    bool hasPaired = false;

    {
        std::lock_guard<std::mutex> lock(g_fakeQpCacheMutex);
        auto it = g_fakeQpCache.find(qpId);
        if (it == g_fakeQpCache.end()) {
            return;
        }
        entry = it->second;
        g_fakeQpCache.erase(it);

        if (entry.pairedQpId != 0 && entry.pairedFakeQp != nullptr) {
            auto pit = g_fakeQpCache.find(entry.pairedQpId);
            if (pit != g_fakeQpCache.end()) {
                paired = pit->second;
                g_fakeQpCache.erase(pit);
                hasPaired = true;
            }
        }
    }

    CleanupOneFakeQp(entry);

    if (hasPaired) {
        CleanupOneFakeQp(paired);
        (void)sim::runtime::Db::Delete<sim::runtime::RaQP>(
            HcclSim::Storage::Eq(&sim::runtime::RaQP::id, entry.pairedQpId));
        HCCL_VM_INFO("cleaned paired QP id={:d} for QP id={:d}", entry.pairedQpId, qpId);
    }
}

int RaNormalQpDestroy(void* qpHandle)
{
    if (qpHandle == nullptr) {
        HCCL_VM_ERROR("qpHandle is null");
        return HCCL_E_PTR;
    }

    uint64_t qpId = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(qpHandle));
    CleanupFakeQpResources(qpId);

    (void)sim::runtime::Db::Delete<sim::runtime::RaQP>(HcclSim::Storage::Eq(&sim::runtime::RaQP::id, qpId));

    HCCL_VM_INFO("deleted QP id={:d}", qpId);
    return 0;
}

int RaMrReg(void* qpHandle, struct MrInfoT* info)
{
    if (qpHandle == nullptr || info == nullptr) {
        HCCL_VM_ERROR("invalid params, qpHandle: {}, info: {}", qpHandle, (void*)info);
        return -1;
    }

    uint64_t qpId = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(qpHandle));
    auto qpOpt = sim::runtime::Db::GetById<sim::runtime::RaQP>(qpId);
    if (!qpOpt.ok()) {
        HCCL_VM_ERROR("QP {:d} not found", qpId);
        return -1;
    }

    sim::runtime::RaMR mr{};
    mr.addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(info->addr));
    mr.length = info->size;
    mr.local_key = (qpId << 32) | (rand() & 0xFFFFFFFF);
    mr.remote_key = mr.local_key | 0x1;

    mr.id = 0;
    auto inserted = sim::runtime::Db::Add<sim::runtime::RaMR>(mr);
    if (!inserted.ok() || !inserted.value.has_value()) {
        return -1;
    }
    auto mrId = inserted.value->value;
    info->lkey = mr.local_key;
    info->rkey = mr.remote_key;

    HCCL_VM_INFO(
        "QP {:d} reg MR id:{:d}, addr:{:x}, len:{:d}, lkey:{:x}, rkey:{:x}", qpId, mrId, mr.addr, mr.length,
        mr.local_key, mr.remote_key);
    return 0;
}

int RaMrDereg(void* qpHandle, struct MrInfoT* info)
{
    if (qpHandle == nullptr || info == nullptr) {
        HCCL_VM_ERROR("invalid params, qpHandle: {}, info: {}", qpHandle, (void*)info);
        return -1;
    }

    auto mrResult = sim::runtime::Db::GetByPred<sim::runtime::RaMR>(
        HcclSim::Storage::Eq(&sim::runtime::RaMR::local_key, info->lkey));
    if (!mrResult.ok() || !mrResult.value.has_value()) {
        return -1;
    }
    const auto& mrList = *mrResult.value;

    if (mrList.empty()) {
        HCCL_VM_WARN("MR with lkey {:x} not found", info->lkey);
        return 0;
    }

    for (const auto& mr : mrList) {
        (void)sim::runtime::Db::Delete<sim::runtime::RaMR>(HcclSim::Storage::Eq(&sim::runtime::RaMR::id, mr.id));
        HCCL_VM_INFO("dereg MR id:{:d}, lkey:{:x}", mr.id, mr.local_key);
    }

    return 0;
}

int RaRegisterMr(const void* rdmaHandle, struct MrInfoT* info, void** mrHandle)
{
    if (rdmaHandle == nullptr || info == nullptr || mrHandle == nullptr) {
        HCCL_VM_ERROR(
            "invalid params, rdmaHandle: {}, info: {}, mrHandle: {}", rdmaHandle, (void*)info, (void*)mrHandle);
        return -1;
    }

    uint64_t raDevId = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(rdmaHandle));

    sim::runtime::RaMR mr{};
    mr.addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(info->addr));
    mr.length = info->size;
    mr.local_key = (raDevId << 32) | (rand() & 0xFFFFFFFF);
    mr.remote_key = mr.local_key | 0x1;

    mr.id = 0;
    auto inserted = sim::runtime::Db::Add<sim::runtime::RaMR>(mr);
    if (!inserted.ok() || !inserted.value.has_value()) {
        return -1;
    }
    auto mrId = inserted.value->value;
    *mrHandle = reinterpret_cast<void*>(static_cast<uintptr_t>(mrId));
    info->lkey = mr.local_key;
    info->rkey = mr.remote_key;

    HCCL_VM_INFO("RaDev {:d} reg MR id:{:d}, addr:{:x}, len:{:d}", raDevId, mrId, mr.addr, mr.length);
    return 0;
}

int RaRemapMr(const void* rdmaHandle, struct MemRemapInfo info[], unsigned int num)
{
    HCCL_VM_DEBUG("is empty");
    return 0;
}

int RaDeregisterMr(const void* rdmaHandle, void* mrHandle)
{
    if (rdmaHandle == nullptr || mrHandle == nullptr) {
        HCCL_VM_ERROR("invalid params, rdmaHandle: {}, mrHandle: {}", rdmaHandle, mrHandle);
        return -1;
    }

    uint64_t mrId = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(mrHandle));
    auto mrOpt = sim::runtime::Db::GetById<sim::runtime::RaMR>(mrId);
    if (!mrOpt.ok()) {
        HCCL_VM_WARN("MR {:d} not found", mrId);
        return 0;
    }

    (void)sim::runtime::Db::Delete<sim::runtime::RaMR>(HcclSim::Storage::Eq(&sim::runtime::RaMR::id, mrId));
    HCCL_VM_INFO("dereg MR id:{:d}", mrId);
    return 0;
}

int RaSendWr(void* qpHandle, struct SendWr* wr, struct SendWrRsp* opRsp)
{
    if (qpHandle == nullptr || wr == nullptr) {
        HCCL_VM_ERROR("invalid params, qpHandle: {}, wr: {}", qpHandle, (void*)wr);
        return -1;
    }

    uint64_t qpId = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(qpHandle));
    auto qpOpt = sim::runtime::Db::GetById<sim::runtime::RaQP>(qpId);
    if (!qpOpt.ok()) {
        HCCL_VM_ERROR("QP {:d} not found", qpId);
        return -1;
    }

    if (qpOpt.value->state != 3) {
        HCCL_VM_ERROR("QP {:d} not in RTS state, current state:{:d}", qpId, qpOpt.value->state);
        return -1;
    }

    HCCL_VM_INFO("QP {:d} send op:{:d}, bufNum:{:d}, dstAddr:{:x}", qpId, wr->op, wr->bufNum, wr->dstAddr);
    return 0;
}

int RaSetQpAttrQos(void* qpHandle, struct QosAttr* attr)
{
    HCCL_VM_DEBUG("is empty");
    return 0;
}

int RaSetQpAttrTimeout(void* qpHandle, unsigned int* timeout)
{
    HCCL_VM_DEBUG("is empty");
    return 0;
}

int RaSetQpAttrRetryCnt(void* qpHandle, unsigned int* retryCnt)
{
    HCCL_VM_DEBUG("is empty");
    return 0;
}

int RaGetCqeErrInfo(unsigned int phyId, struct CqeErrInfo* info)
{
    HCCL_VM_DEBUG("is empty");
    return 0;
}

int RaCreateSrq(const void* rdmaHandle, struct SrqAttr* attr)
{
    HCCL_VM_DEBUG("is empty");
    return 0;
}

int RaDestroySrq(const void* rdmaHandle, struct SrqAttr* attr)
{
    HCCL_VM_DEBUG("is empty");
    return 0;
}

int RaCreateEventHandle(int* eventHandle)
{
    HCCL_VM_DEBUG("is empty");
    return 0;
}

int RaCtlEventHandle(int eventHandle, const void* fdHandle, int opcode, enum RaEpollEvent event)
{
    HCCL_VM_DEBUG("is empty");
    return 0;
}

int RaWaitEventHandle(
    int eventHandle, struct SocketEventInfoT* eventInfos, int timeout, unsigned int maxevents, unsigned int* eventsNum)
{
    HCCL_VM_DEBUG("is empty");
    return 0;
}

int RaDestroyEventHandle(int* eventHandle)
{
    HCCL_VM_DEBUG("is empty");
    return 0;
}

int RaCreateCompChannel(const void* rdmaHandle, void** compChannel)
{
    *compChannel = reinterpret_cast<void*>(static_cast<uintptr_t>(0xabcdU));
    return ((rdmaHandle == nullptr) || (compChannel == nullptr)) ? -1 : 0;
}

int RaDestroyCompChannel(const void* rdmaHandle, void* compChannel)
{
    return ((rdmaHandle == nullptr) || (compChannel == nullptr)) ? -1 : 0;
}

int RaLoopbackQpCreate(void* rdevHandle, struct LoopbackQpPair* qpPair, void** qpHandle)
{
    if (rdevHandle == nullptr || qpPair == nullptr || qpHandle == nullptr) {
        HCCL_VM_ERROR("invalid params");
        return -1;
    }

    uint64_t raDevId = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(rdevHandle));
    auto raDevOpt = sim::runtime::Db::GetById<sim::runtime::RaDevice>(raDevId);
    if (!raDevOpt.ok()) {
        HCCL_VM_ERROR("RaDevice {:d} not found", raDevId);
        return -1;
    }

    static std::atomic<uint32_t> s_lbQpNumCounter{0x80000000};
    uint32_t qpNum0 = s_lbQpNumCounter.fetch_add(1);
    uint32_t qpNum1 = s_lbQpNumCounter.fetch_add(1);

    auto* sendCq0 = CreateFakeCq(16);
    auto* recvCq0 = CreateFakeCq(16);
    auto* qp0 = CreateFakeQp(sendCq0, recvCq0, qpNum0);

    auto* sendCq1 = CreateFakeCq(16);
    auto* recvCq1 = CreateFakeCq(16);
    auto* qp1 = CreateFakeQp(sendCq1, recvCq1, qpNum1);

    sim::runtime::RaQP qpInfo0{};
    qpInfo0.state = 0;
    qpInfo0.ra_dev_id = raDevId;
    qpInfo0.qp_num = qpNum0;
    qpInfo0.type = 2;
    qpInfo0.mode = 3;
    qpInfo0.pid = static_cast<uint64_t>(getpid());
    qpInfo0.id = 0;
    auto inserted0 = sim::runtime::Db::Add<sim::runtime::RaQP>(qpInfo0);
    if (!inserted0.ok() || !inserted0.value.has_value()) {
        return -1;
    }
    auto id0 = inserted0.value->value;

    sim::runtime::RaQP qpInfo1{};
    qpInfo1.state = 0;
    qpInfo1.ra_dev_id = raDevId;
    qpInfo1.qp_num = qpNum1;
    qpInfo1.type = 2;
    qpInfo1.mode = 3;
    qpInfo1.pid = static_cast<uint64_t>(getpid());
    qpInfo1.id = 0;
    auto inserted1 = sim::runtime::Db::Add<sim::runtime::RaQP>(qpInfo1);
    if (!inserted1.ok() || !inserted1.value.has_value()) {
        return -1;
    }
    auto id1 = inserted1.value->value;

    qpPair->ibvQp0 = qp0;
    qpPair->ibvQp1 = qp1;
    *qpHandle = reinterpret_cast<void*>(static_cast<uintptr_t>(id0));

    {
        std::lock_guard<std::mutex> lock(g_fakeQpCacheMutex);
        // loopback 的 CQ 由本处内部创建（ownsCq=true），销毁时需 delete；
        // 同时记录配对端，以便任一端销毁时清理另一端的 fake 资源与 g_dpuCtx 映射。
        g_fakeQpCache[id0] = {qp0, sendCq0, recvCq0, true, id1, qp1, sendCq1, recvCq1};
        g_fakeQpCache[id1] = {qp1, sendCq1, recvCq1, true, id0, qp0, sendCq0, recvCq0};
    }

    const uint32_t localDeviceId = static_cast<uint32_t>(raDevOpt.value->device_id);
    RegisterDpuQp(qp0, id0, qpNum0, localDeviceId, sendCq0, recvCq0);
    RegisterDpuQp(qp1, id0, qpNum1, localDeviceId, sendCq1, recvCq1);

    HCCL_VM_INFO(
        "raDev={:d}, id0={:d}, id1={:d}, qpNum0={:d}, qpNum1={:d}, "
        "qp0={:p}, qp1={:p}",
        raDevId, id0, id1, qpNum0, qpNum1, (void*)qp0, (void*)qp1);
    return 0;
}

int RaQpConnectAsync(void* qpHandle, const void* fdHandle)
{
    if (qpHandle == nullptr) {
        HCCL_VM_ERROR("qpHandle is null");
        return -1;
    }

    uint64_t qpId = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(qpHandle));
    auto qpOpt = sim::runtime::Db::GetById<sim::runtime::RaQP>(qpId);
    if (!qpOpt.ok()) {
        HCCL_VM_ERROR("QP {:d} not found", qpId);
        return -1;
    }

    auto update = sim::runtime::Db::Update<sim::runtime::RaQP>(
        HcclSim::Storage::Eq(&sim::runtime::RaQP::id, qpId), HcclSim::Storage::Set(&sim::runtime::RaQP::state, 3));
    if (!update.ok()) {
        return -1;
    }

    HCCL_VM_INFO("QP {:d} connected, state -> RTS", qpId);
    return 0;
}

int RaSendWrV2(void* qpHandle, struct SendWrV2* wr, struct SendWrRsp* opRsp)
{
    if (qpHandle == nullptr || wr == nullptr) {
        HCCL_VM_ERROR("invalid params, qpHandle: {}, wr: {}", qpHandle, (void*)wr);
        return -1;
    }

    uint64_t qpId = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(qpHandle));
    auto qpOpt = sim::runtime::Db::GetById<sim::runtime::RaQP>(qpId);
    if (!qpOpt.ok()) {
        HCCL_VM_ERROR("QP {:d} not found", qpId);
        return -1;
    }

    if (qpOpt.value->state != 3) {
        HCCL_VM_ERROR("QP {:d} not in RTS state", qpId);
        return -1;
    }

    HCCL_VM_INFO("QP {:d} send V2", qpId);
    return 0;
}

int RaPollCq(void* qpHandle, bool isSendCq, unsigned int numEntries, void* wc)
{
    if (qpHandle == nullptr) {
        HCCL_VM_ERROR("qpHandle is null");
        return -1;
    }

    uint64_t qpId = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(qpHandle));
    auto qpOpt = sim::runtime::Db::GetById<sim::runtime::RaQP>(qpId);
    if (!qpOpt.ok()) {
        HCCL_VM_ERROR("QP {:d} not found", qpId);
        return -1;
    }

    uint64_t cqId = isSendCq ? qpOpt.value->send_cq_handle : qpOpt.value->recv_cq_handle;

    auto cqOpt = sim::runtime::Db::GetById<sim::runtime::RaCQ>(cqId);
    if (!cqOpt.ok()) {
        HCCL_VM_WARN("CQ {:d} not found for QP {:d}", cqId, qpId);
        return 0;
    }

    auto cqeResult = sim::runtime::Db::GetByPred<sim::runtime::RaCQE>(HcclSim::Storage::And(
        HcclSim::Storage::Eq(&sim::runtime::RaCQE::cq_handle, cqId),
        HcclSim::Storage::Eq(&sim::runtime::RaCQE::status, 0)));
    if (!cqeResult.ok() || !cqeResult.value.has_value()) {
        return -1;
    }
    const auto& cqeList = *cqeResult.value;

    unsigned int polled = 0;
    for (const auto& cqe : cqeList) {
        if (polled >= numEntries) {
            break;
        }
        (void)sim::runtime::Db::Delete<sim::runtime::RaCQE>(HcclSim::Storage::Eq(&sim::runtime::RaCQE::id, cqe.id));
        polled++;
    }

    HCCL_VM_INFO("QP {:d} CQ {:d} polled {:d} entries (isSendCq:{:d})", qpId, cqId, polled, isSendCq);
    return polled;
}

int RaRecvWrlist(void* qpHandle, struct RecvWrlistData* wr, unsigned int recvNum, unsigned int* completeNum)
{
    if (qpHandle == nullptr || wr == nullptr) {
        HCCL_VM_ERROR("invalid params, qpHandle: {}, wr: {}", qpHandle, (void*)wr);
        return -1;
    }

    uint64_t qpId = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(qpHandle));
    auto qpOpt = sim::runtime::Db::GetById<sim::runtime::RaQP>(qpId);
    if (!qpOpt.ok()) {
        HCCL_VM_ERROR("QP {:d} not found", qpId);
        return -1;
    }

    if (qpOpt.value->state != 3) {
        HCCL_VM_ERROR("QP {:d} not in RTS state", qpId);
        return -1;
    }

    if (completeNum != nullptr) {
        *completeNum = recvNum;
    }

    HCCL_VM_INFO("QP {:d} post {:d} recv WRs", qpId, recvNum);
    return 0;
}

int RaGetQpContext(void* qpHandle, void** qp, void** sendCq, void** recvCq)
{
    if (qpHandle == nullptr) {
        HCCL_VM_ERROR("qpHandle is null");
        return -1;
    }

    uint64_t qpId = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(qpHandle));
    auto qpOpt = sim::runtime::Db::GetById<sim::runtime::RaQP>(qpId);
    if (!qpOpt.ok()) {
        HCCL_VM_ERROR("QP {:d} not found", qpId);
        return -1;
    }

    if (qp != nullptr) {
        struct ibv_qp* fakeQp = LookupFakeQp(qpId);
        *qp = (fakeQp != nullptr) ? fakeQp : qpHandle;
    }
    if (sendCq != nullptr) {
        *sendCq = reinterpret_cast<void*>(static_cast<uintptr_t>(qpOpt.value->send_cq_handle));
    }
    if (recvCq != nullptr) {
        *recvCq = reinterpret_cast<void*>(static_cast<uintptr_t>(qpOpt.value->recv_cq_handle));
    }

    HCCL_VM_INFO("QP {:d} sendCq:{:d} recvCq:{:d}", qpId, qpOpt.value->send_cq_handle, qpOpt.value->recv_cq_handle);
    return 0;
}

int RaQpBatchModify(void* rdmaHandle, void* qpHandle[], unsigned int num, int expectStatus)
{
    if (qpHandle == nullptr || num == 0) {
        HCCL_VM_ERROR("invalid params, rdmaHandle: {}", rdmaHandle);
        return -1;
    }

    unsigned int modified = 0;
    for (unsigned int i = 0; i < num; i++) {
        if (qpHandle[i] == nullptr) {
            continue;
        }
        uint64_t qpId = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(qpHandle[i]));
        auto qpOpt = sim::runtime::Db::GetById<sim::runtime::RaQP>(qpId);
        if (!qpOpt.ok()) {
            HCCL_VM_WARN("QP {:d} not found", qpId);
            continue;
        }

        auto update = sim::runtime::Db::Update<sim::runtime::RaQP>(
            HcclSim::Storage::Eq(&sim::runtime::RaQP::id, qpId),
            HcclSim::Storage::Set(&sim::runtime::RaQP::state, expectStatus));
        if (!update.ok()) {
            return -1;
        }
        modified++;
    }

    HCCL_VM_INFO("batch modify {:d} QPs to state {:d}", modified, expectStatus);
    return 0;
}

int RaRdevGetCqeErrInfoList(void* rdmaHandle, struct CqeErrInfo* infoList, unsigned int* num)
{
    HCCL_VM_DEBUG("is empty");
    return 0;
}

int RaRdevGetHandle(unsigned int phyId, void** rdmaHandle)
{
    if (rdmaHandle == nullptr) {
        HCCL_VM_ERROR("rdmaHandle is null");
        return -1;
    }

    sim::runtime::Device device{};
    if (sim::runtime::GetDeviceByPhysicalId(phyId, device) != ACL_SUCCESS) {
        HCCL_VM_ERROR("get device by phy id {} failed.", phyId);
        return -1;
    }

    auto raDevRes = sim::runtime::Db::GetOneByPred<sim::runtime::RaDevice>(
        HcclSim::Storage::Eq(&sim::runtime::RaDevice::device_id, device.id));

    if (raDevRes.ok()) {
        *rdmaHandle = reinterpret_cast<void*>(static_cast<uintptr_t>(raDevRes.value->id));
        HCCL_VM_INFO("found RaDevice id:{:d} for phyId:{:d}", raDevRes.value->id, phyId);
        return 0;
    }

    HCCL_VM_ERROR("no RaDevice found for phyId:{:d}", phyId);
    return -1;
}

int RaSaveSnapshot(struct RaInfo* info, enum SaveSnapshotAction action)
{
    HCCL_VM_DEBUG("is empty");
    return 0;
}

int RaRestoreSnapshot(struct RaInfo* info)
{
    HCCL_VM_DEBUG("is empty");
    return 0;
}
int RaRdevInitWithBackup(
    struct RdevInitInfo* initInfo, struct rdev* rdevInfo, struct rdev* backupRdevInfo, void** rdmaHandle)
{
    HCCL_VM_DEBUG("is empty");
    return 0;
}

int RaGetQpStatus(void* qpHandle, int* status)
{
    if (qpHandle == nullptr || status == nullptr) {
        HCCL_VM_ERROR("invalid params, qpHandle: {}, status: {}", qpHandle, (void*)status);
        return -1;
    }

    uint64_t qpId = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(qpHandle));
    auto qpOpt = sim::runtime::Db::GetById<sim::runtime::RaQP>(qpId);
    if (!qpOpt.ok()) {
        HCCL_VM_ERROR("QP {:d} not found", qpId);
        return -1;
    }

    *status = qpOpt.value->state;
    HCCL_VM_INFO("QP {:d} status:{:d}", qpId, *status);
    return 0;
}

int RaSendWrlist(
    void* qpHandle, struct SendWrlistData wr[], struct SendWrRsp opRsp[], unsigned int sendNum,
    unsigned int* completeNum)
{
    if (qpHandle == nullptr || wr == nullptr) {
        HCCL_VM_ERROR("invalid params, qpHandle: {}, wr: {}", qpHandle, (void*)wr);
        return -1;
    }

    uint64_t qpId = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(qpHandle));
    auto qpOpt = sim::runtime::Db::GetById<sim::runtime::RaQP>(qpId);
    if (!qpOpt.ok()) {
        HCCL_VM_ERROR("QP {:d} not found", qpId);
        return -1;
    }

    if (qpOpt.value->state != 3) {
        HCCL_VM_ERROR("QP {:d} not in RTS state", qpId);
        return -1;
    }

    unsigned int completed = sendNum;

    if (completeNum != nullptr) {
        *completeNum = completed;
    }

    HCCL_VM_INFO("QP {:d} send {:d} WRs, completed:{:d}", qpId, sendNum, completed);
    return 0;
}

int RaSendWrlistExt(
    void* qpHandle, struct SendWrlistDataExt wr[], struct SendWrRsp opRsp[], unsigned int sendNum,
    unsigned int* completeNum)
{
    if (qpHandle == nullptr || wr == nullptr) {
        HCCL_VM_ERROR("invalid params, qpHandle: {}, wr: {}", qpHandle, (void*)wr);
        return -1;
    }

    uint64_t qpId = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(qpHandle));
    auto qpOpt = sim::runtime::Db::GetById<sim::runtime::RaQP>(qpId);
    if (!qpOpt.ok()) {
        HCCL_VM_ERROR("QP {:d} not found", qpId);
        return -1;
    }

    if (qpOpt.value->state != 3) {
        HCCL_VM_ERROR("QP {:d} not in RTS state", qpId);
        return -1;
    }

    unsigned int completed = sendNum;

    if (completeNum != nullptr) {
        *completeNum = completed;
    }

    HCCL_VM_INFO("QP {:d} send {:d} WRs (Ext), completed:{:d}", qpId, sendNum, completed);
    return 0;
}

int RaSendNormalWrlist(
    void* qpHandle, struct WrInfo wr[], struct SendWrRsp opRsp[], unsigned int sendNum, unsigned int* completeNum)
{
    if (qpHandle == nullptr || wr == nullptr) {
        HCCL_VM_ERROR("invalid params, qpHandle: {}, wr: {}", qpHandle, (void*)wr);
        return -1;
    }

    uint64_t qpId = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(qpHandle));
    auto qpOpt = sim::runtime::Db::GetById<sim::runtime::RaQP>(qpId);
    if (!qpOpt.ok()) {
        HCCL_VM_ERROR("QP {:d} not found", qpId);
        return -1;
    }

    if (qpOpt.value->state != 3) {
        HCCL_VM_ERROR("QP {:d} not in RTS state", qpId);
        return -1;
    }

    unsigned int completed = sendNum;

    if (completeNum != nullptr) {
        *completeNum = completed;
    }

    HCCL_VM_INFO("QP {:d} send {:d} normal WRs, completed:{:d}", qpId, sendNum, completed);
    return 0;
}

int RaGetNotifyBaseAddr(void* rdevHandle, unsigned long long* va, unsigned long long* size)
{
    HCCL_VM_DEBUG("is empty");
    return 0;
}

int RaGetNotifyMrInfo(void* rdevHandle, struct MrInfoT* info)
{
    HCCL_VM_DEBUG("is empty");
    return 0;
}

// RaInit/RaDeinit 按 nicPosition 分流 (topo 探测支持, 2026-11-09):
//   nicPosition==NETWORK_PEER_ONLINE(0) → 直通真实库 (device 数据腿 RaPeerInit/RsInit 真实路径可跑通);
//   其余(含 HDC 控制腿 nicPosition=1)   → 空桩返回 0, 不真跑 RaHdcInit (其 sessionConnect 拿不到假
//   session, 真实 libra_hdc.so 自带 dl_hal 拷贝绕开 LD_PRELOAD, 见 new_feature/Topo探测支持-2026-11-07/feature.md).
int RaInit(struct RaInitConfig* config)
{
    if (config->nicPosition == NETWORK_PEER_ONLINE) {
        using InitFunc = int (*)(struct RaInitConfig*);
        const auto realInit = reinterpret_cast<InitFunc>(sim::DlsymRealWithFallback("RaInit", "libra.so"));
        if (realInit == nullptr) {
            HCCL_VM_ERROR("PEER_ONLINE real RaInit unavailable");
            return -1;
        }
        const int ret = realInit(config);
        HCCL_VM_INFO("PEER_ONLINE real RaInit phyId:{} nicPosition:{}", config->phyId, config->nicPosition);
        return ret;
    } else {
        HCCL_VM_INFO(
            "stubbed phyId:{} nicPosition:{} (non-PEER_ONLINE, skip real RaHdcInit)", config->phyId,
            config->nicPosition);
        return 0;
    }
}

int RaDeinit(struct RaInitConfig* config)
{
    if (config->nicPosition == NETWORK_PEER_ONLINE) {
        using DeinitFunc = int (*)(struct RaInitConfig*);
        const auto realDeinit = reinterpret_cast<DeinitFunc>(sim::DlsymRealWithFallback("RaDeinit", "libra.so"));
        if (realDeinit == nullptr) {
            HCCL_VM_ERROR("PEER_ONLINE real RaDeinit unavailable");
            return -1;
        }
        const int ret = realDeinit(config);
        HCCL_VM_INFO("PEER_ONLINE real RaDeinit phyId:{} nicPosition:{}", config->phyId, config->nicPosition);
        return ret;
    } else {
        HCCL_VM_INFO("stubbed phyId:{} nicPosition:{} (non-PEER_ONLINE)", config->phyId, config->nicPosition);
        return 0;
    }
}

int RaGetTlsEnable(struct RaInfo* info, bool* tlsEnable)
{
    HCCL_VM_DEBUG("is empty");
    return 0;
}

int RaGetHccnCfg(struct RaInfo* info, enum HccnCfgKey key, char* value, unsigned int* valueLen)
{
    // 对齐真实实现: hccp ra_common.c RaGetHccnCfg -> rs.c RsGetHccnCfg -> file_opt.c FileReadCfg
    static constexpr unsigned int HCCN_CFG_MSG_DATA_LEN = 2048U;
    static constexpr unsigned int RA_MAX_PHY_ID_NUM = 64U;
    static const char* HCCN_OFFLINE_CFGFILE_PATH = "/etc/hccl.cfg";
    static const char* HCCN_PEER_ONLINE_CFGFILE_PATH = "/etc/hcomm.cfg";
    static const char* HCCN_CFG_KEY_NAMES[]
        = {"udp_port_mode", "multi_qp_count", "multi_qp_udp_ports", "resv_mem", "qos_dscp"};

    if (info == nullptr || value == nullptr || valueLen == nullptr) {
        HCCL_VM_ERROR("invalid params, info: {}, value: {}, valueLen: {}", (void*)info, (void*)value, (void*)valueLen);
        return -EINVAL;
    }
    if (*valueLen < HCCN_CFG_MSG_DATA_LEN) {
        HCCL_VM_ERROR("valueLen[{}] < min_len[{}]", *valueLen, HCCN_CFG_MSG_DATA_LEN);
        return -EINVAL;
    }
    if (info->phyId >= RA_MAX_PHY_ID_NUM) {
        HCCL_VM_ERROR("phyId[{}] must be smaller than {}", info->phyId, RA_MAX_PHY_ID_NUM);
        return -EINVAL;
    }
    auto cfgKey = static_cast<unsigned int>(key);
    if (cfgKey >= static_cast<unsigned int>(HCCN_CFG_KEY_INVALID)) {
        HCCL_VM_ERROR("key[{}] should < {}", cfgKey, static_cast<unsigned int>(HCCN_CFG_KEY_INVALID));
        return -EINVAL;
    }

    const char* cfgFilePath = nullptr;
    if (info->mode == NETWORK_PEER_ONLINE) {
        cfgFilePath = HCCN_PEER_ONLINE_CFGFILE_PATH;
    } else if (info->mode == NETWORK_OFFLINE) {
        cfgFilePath = HCCN_OFFLINE_CFGFILE_PATH;
    } else {
        HCCL_VM_ERROR("do not support mode[{}] phyId[{}]", info->mode, info->phyId);
        return -ENOTSUP;
    }

    const unsigned int bufLen = *valueLen;
    *valueLen = 0;
    std::ifstream cfgFile(cfgFilePath);
    if (!cfgFile.is_open()) {
        HCCL_VM_WARN("open hccn cfg file[{}] failed, treat as empty cfg", cfgFilePath);
        return 0;
    }
    const std::string confName = std::string(HCCN_CFG_KEY_NAMES[cfgKey]) + "_" + std::to_string(info->phyId);
    std::string line;
    while (std::getline(cfgFile, line)) {
        if (line.size() < 3 || line[0] == '#') {
            continue;
        }
        const auto eqPos = line.find('=');
        if (eqPos == std::string::npos || eqPos != confName.size() || line.compare(0, eqPos, confName) != 0) {
            continue;
        }
        const std::string confValue = line.substr(eqPos + 1);
        if (confValue.size() + 1 > bufLen) {
            HCCL_VM_ERROR("value_len[{}] > buf_len[{}]", confValue.size() + 1, bufLen);
            return -ENOMEM;
        }
        std::copy(confValue.begin(), confValue.end(), value);
        value[confValue.size()] = '\0';
        if (!confValue.empty()) {
            *valueLen = static_cast<unsigned int>(confValue.size()) + 1;
        }
        HCCL_VM_INFO("get hccn cfg[{}] value[{}] len[{}] from file[{}]", confName, value, *valueLen, cfgFilePath);
        return 0;
    }
    HCCL_VM_INFO("hccn cfg[{}] not found in file[{}], treat as empty cfg", confName, cfgFilePath);
    return 0;
}

// 按rdev本端地址解析EndPoint: family为AF_INET时地址是点分IPv4(查ip_addr), 否则是EID(按eid全字节查)
static bool ResolveEndPointByRdevAddr(const struct rdev& rdevInfo, sim::runtime::EndPoint& endPoint)
{
    BinaryAddr ba{};
    (void)memcpy(&ba, &rdevInfo.localIp, sizeof(BinaryAddr));
    const IpAddress addr(ba, (rdevInfo.family == AF_INET) ? AF_INET : AF_INET6);
    if (sim::runtime::GetEndPointByEidOrIpV4(addr, endPoint) != ACL_SUCCESS) {
        // 解析失败不阻断rdev注册(endpoint_id留0, RaGetQpAttr回退按设备查端口), 故仅告警
        HCCL_VM_WARN(" cannot find endpoint, family:{:d} addr:{}", rdevInfo.family, addr.EidToHexString().c_str());
        return false;
    }
    return true;
}

// QP本端EndPoint: 优先rdev注册时绑定的endpoint_id, 其次该设备在用(status=1)端口, 最后回退该设备任一端口
static bool GetQpLocalEndPoint(uint64_t raDevEndpointId, uint64_t deviceIdx, sim::runtime::EndPoint& endPoint)
{
    if (raDevEndpointId != 0) {
        auto boundOpt = sim::runtime::Db::GetById<sim::runtime::EndPoint>(raDevEndpointId);
        if (boundOpt.ok() && boundOpt.value.has_value()) {
            endPoint = *boundOpt.value;
            return true;
        }
    }

    auto activeOpt = sim::runtime::Db::GetOneByPred<sim::runtime::EndPoint>(HcclSim::Storage::And(
        HcclSim::Storage::Eq(&sim::runtime::EndPoint::device_id, deviceIdx),
        HcclSim::Storage::Eq(&sim::runtime::EndPoint::status, 1)));
    if (activeOpt.ok() && activeOpt.value.has_value()) {
        endPoint = *activeOpt.value;
        return true;
    }

    auto anyOpt = sim::runtime::Db::GetOneByPred<sim::runtime::EndPoint>(
        HcclSim::Storage::Eq(&sim::runtime::EndPoint::device_id, deviceIdx));
    if (anyOpt.ok() && anyOpt.value.has_value()) {
        endPoint = *anyOpt.value;
        return true;
    }
    return false;
}

int RaRdevInitV2(struct RdevInitInfo initInfo, struct rdev rdevInfo, void** rdmaHandle)
{
    auto serverId = sim::runtime::GetCurServerId();
    if (serverId == 0) {
        HCCL_VM_ERROR("GetCurServerId failed");
        return -1;
    }

    sim::runtime::Runner runner;
    if (!sim::runtime::GetCurrRunnerTls(serverId, runner)) {
        HCCL_VM_ERROR("GetCurrRunnerTls failed");
        return -1;
    }
    auto currCtx = sim::runtime::Db::GetById<sim::runtime::Context>(runner.current_ctx_id);
    if (!currCtx.ok()) {
        HCCL_VM_ERROR("can not get CurrContext: {:d}", runner.current_ctx_id);
        return -1;
    }

    sim::runtime::RaDevice dev{};
    dev.device_id = currCtx.value->device_id;
    // 绑定本端EndPoint: RaGetQpAttr据此回填真实EID(gid), 避免由ip_addr反推丢失EID高位编码
    sim::runtime::EndPoint localEp{};
    if (ResolveEndPointByRdevAddr(rdevInfo, localEp)) {
        dev.endpoint_id = localEp.id;
    }
    dev.id = 0;
    auto inserted = sim::runtime::Db::Add<sim::runtime::RaDevice>(dev);
    if (!inserted.ok() || !inserted.value.has_value()) {
        return -1;
    }
    auto id = inserted.value->value;

    *rdmaHandle = reinterpret_cast<void*>(static_cast<uintptr_t>(id));
    HCCL_VM_INFO("add radev id {:d}", id);
    return 0;
}

int RaRdevInit(int mode, unsigned int notifyType, struct rdev rdevInfo, void** rdmaHandle)
{
    struct RdevInitInfo initInfo;
    RaRdevInitV2(initInfo, rdevInfo, rdmaHandle);
    return 0;
}

int RaRdevDeinit(void* rdmaHandle, unsigned int notifyType)
{
    uint64_t id = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(rdmaHandle));
    (void)sim::runtime::Db::Delete<sim::runtime::RaDevice>(HcclSim::Storage::Eq(&sim::runtime::RaDevice::id, id));
    HCCL_VM_INFO("delete id {:d}", id);
    return 0;
}

int RaCqCreate(void* rdevHandle, struct CqAttr* attr)
{
    uint64_t raDevId = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(rdevHandle));
    sim::runtime::RaCQ cq{};
    cq.ra_dev_id = raDevId;
    cq.id = 0;
    auto inserted = sim::runtime::Db::Add<sim::runtime::RaCQ>(cq);
    if (!inserted.ok() || !inserted.value.has_value()) {
        return -1;
    }
    auto id = inserted.value->value;

    *(attr->qpContext) = CreateFakeIbvContext();

    uint32_t sendDepth = attr->sendCqDepth > 0 ? static_cast<uint32_t>(attr->sendCqDepth) : 128;
    uint32_t recvDepth = attr->recvCqDepth > 0 ? static_cast<uint32_t>(attr->recvCqDepth) : 128;
    auto* sendCq = CreateFakeCq(sendDepth);
    auto* recvCq = CreateFakeCq(recvDepth);
    if (sendCq == nullptr || recvCq == nullptr) {
        HCCL_VM_ERROR("failed to create fake CQ, sendCq={}, recvCq={}", (void*)sendCq, (void*)recvCq);
        delete sendCq;
        delete recvCq;
        return -1;
    }

    *(attr->ibSendCq) = sendCq;
    *(attr->ibRecvCq) = recvCq;

    {
        std::lock_guard<std::mutex> lock(g_fakeCqMapMutex);
        g_fakeCqByRaCqId[id] = {sendCq, recvCq};
    }

    HCCL_VM_INFO("RaDev {:d} add RaCQ id:{:d}, sendCq:{:p}, recvCq:{:p}", raDevId, id, (void*)sendCq, (void*)recvCq);
    return 0;
}

int RaCqDestroy(void* rdevHandle, struct CqAttr* attr)
{
    uint64_t raDevId = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(rdevHandle));
    auto* sendCq = (attr && attr->ibSendCq) ? *(attr->ibSendCq) : nullptr;
    auto* recvCq = (attr && attr->ibRecvCq) ? *(attr->ibRecvCq) : nullptr;

    {
        std::lock_guard<std::mutex> lock(g_fakeCqMapMutex);
        for (auto it = g_fakeCqByRaCqId.begin(); it != g_fakeCqByRaCqId.end(); ++it) {
            if (it->second.first == sendCq && it->second.second == recvCq) {
                (void)sim::runtime::Db::Delete<sim::runtime::RaCQ>(
                    HcclSim::Storage::Eq(&sim::runtime::RaCQ::id, it->first));
                g_fakeCqByRaCqId.erase(it);
                break;
            }
        }
    }

    delete sendCq;
    delete recvCq;
    HCCL_VM_INFO("RaDev {:d} delete RaCQ, sendCq:{:p}, recvCq:{:p}", raDevId, (void*)sendCq, (void*)recvCq);

    return 0;
}

int RaQpCreate(void* rdevHandle, int flag, int qpMode, void** qpHandle)
{
    if (rdevHandle == nullptr || qpHandle == nullptr) {
        HCCL_VM_ERROR("invalid params, rdevHandle: {}, qpHandle: {}", rdevHandle, (void*)qpHandle);
        return -1;
    }

    uint64_t raDevId = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(rdevHandle));

    auto raDevOpt = sim::runtime::Db::GetById<sim::runtime::RaDevice>(raDevId);
    if (!raDevOpt.ok()) {
        HCCL_VM_ERROR("RaDevice {:d} not found", raDevId);
        return -1;
    }

    static std::atomic<uint32_t> s_raQpNumCounter{1};

    sim::runtime::RaQP qp{};
    qp.state = 0;
    qp.ra_dev_id = raDevId;
    qp.device_id = raDevOpt->device_id;
    qp.qp_num = s_raQpNumCounter.fetch_add(1);
    qp.type = qpMode;
    qp.send_cq_handle = 0;
    qp.recv_cq_handle = 0;
    qp.peer_qpn = 0;
    qp.perr_lid = 0;
    qp.taJettyId = 0;

    qp.id = 0;
    auto inserted = sim::runtime::Db::Add<sim::runtime::RaQP>(qp);
    if (!inserted.ok() || !inserted.value.has_value()) {
        return -1;
    }
    auto id = inserted.value->value;
    *qpHandle = reinterpret_cast<void*>(static_cast<uintptr_t>(id));
    HCCL_VM_STAT_QP_ALLOC(qp.device_id);
    HCCL_VM_INFO("RaDev {:d} create QP id:{:d}, qp_num:{:d}, type:{:d}", raDevId, id, qp.qp_num, qp.type);
    return 0;
}

int RaQpCreateWithAttrs(void* rdevHandle, struct QpExtAttrs* extAttrs, void** qpHandle)
{
    if (rdevHandle == nullptr || qpHandle == nullptr) {
        HCCL_VM_ERROR("invalid params, rdevHandle: {}, qpHandle: {}", rdevHandle, (void*)qpHandle);
        return -1;
    }

    uint64_t raDevId = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(rdevHandle));

    auto raDevOpt = sim::runtime::Db::GetById<sim::runtime::RaDevice>(raDevId);
    if (!raDevOpt.ok()) {
        HCCL_VM_ERROR("RaDevice {:d} not found", raDevId);
        return -1;
    }

    static std::atomic<uint32_t> s_qpWithAttrsCounter{1000};

    sim::runtime::RaQP qp{};
    qp.state = 0;
    qp.ra_dev_id = raDevId;
    qp.device_id = raDevOpt->device_id;
    qp.qp_num = s_qpWithAttrsCounter.fetch_add(1);
    qp.send_cq_handle = 0;
    qp.recv_cq_handle = 0;
    qp.peer_qpn = 0;
    qp.perr_lid = 0;
    qp.taJettyId = 0;

    if (extAttrs != nullptr) {
        qp.type = extAttrs->qpMode;
    } else {
        qp.type = 0;
    }

    qp.id = 0;
    auto inserted = sim::runtime::Db::Add<sim::runtime::RaQP>(qp);
    if (!inserted.ok() || !inserted.value.has_value()) {
        return -1;
    }
    auto id = inserted.value->value;
    *qpHandle = reinterpret_cast<void*>(static_cast<uintptr_t>(id));
    HCCL_VM_STAT_QP_ALLOC(qp.device_id);
    HCCL_VM_INFO("RaDev {:d} create QP id:{:d}, qp_num:{:d}, qpMode:{:d}", raDevId, id, qp.qp_num, qp.type);
    return 0;
}

int RaAiQpCreate(void* rdevHandle, struct QpExtAttrs* attrs, struct AiQpInfo* info, void** qpHandle)
{
    int ret = RaQpCreate(rdevHandle, 0, 0, qpHandle);
    return ret;
}

int RaTypicalQpCreate(void* rdevHandle, int flag, int qpMode, struct TypicalQp* qpInfo, void** qpHandle)
{
    int ret = RaQpCreate(rdevHandle, 0, 0, qpHandle);
    return ret;
}

int RaCtxInit(struct CtxInitCfg* cfg, struct CtxInitAttr* attr, void** ctxHandle)
{
    // 判断eid是否为全0
    static constexpr uint8_t zeroEid[URMA_EID_LEN] = {0};
    if (memcmp(attr->ub.eid.raw, zeroEid, URMA_EID_LEN) == 0) {
        HCCL_VM_WARN("skip ctx info. eid is zero");
        return 0;
    }

    Eid simEid{};
    memcpy(simEid.raw, attr->ub.eid.raw, sizeof(simEid));
    auto addr = IpAddress(simEid);
    auto eidStr = addr.EidToHexString();
    HCCL_VM_INFO("eid:{}", eidStr.c_str());

    sim::runtime::EndPoint endPoint{};
    if (sim::runtime::GetEndPointByEidOrIpV4(addr, endPoint) != 0) {
        HCCL_VM_ERROR("cannot find endpoint eid:{}", eidStr.c_str());
        return -1;
    }

    // 仿真真机 RsUbCtxInit(rs_ub.c) -> urma_get_device_by_eid(eid, URMA_TRANSPORT_UB) 的
    // 设备协议能力校验: 真机按 EID 命中的必须是能承载本次 ctx 协议的 UB 设备。UBOE 端口
    // (EndPoint.is_uboe=true)走以太网, 不是 URMA_TRANSPORT_UB 的 RTP/CTP 设备; 用 UB_RTP/
    // UB_CTP 协议在 UBOE 端口上建 ctx 时真机 urmaDev=NULL、errno=ENODEV(19) 而失败。
    // 协议取自北向 HcommEndpointCreate 的 TLS 捕获(CtxInitAttr 本身不带协议); 未捕获(-1)
    // 时跳过校验保持原行为。UBOE ctx(协议=UBOE)则要求命中 UBOE 端口, 与真机一致。
    const int32_t endpointProtocol = sim::HcommStubGetCapturedEndpointProtocol();
    if (endpointProtocol >= 0) {
        const bool isUboeCtx = (endpointProtocol == COMM_PROTOCOL_UBOE);
        if (endPoint.is_uboe != isUboeCtx) {
            HCCL_VM_ERROR(
                "urma_get_device_by_eid failed, urmaDev is NULL, errno:19(ENODEV) eid:{}, protocol:{}, is_uboe:{}",
                eidStr.c_str(), endpointProtocol, endPoint.is_uboe);
            return -1;
        }
    }

    // 纯地址EID(IPv4/IPv6, 如::1.1.0.1)回退命中时登记别名, 供设备EID列表额外上报使hcomm可命中
    if (memcmp(simEid.raw, endPoint.eid, URMA_EID_LEN) != 0) {
        RegisterV4CompatEidAlias(endPoint.device_id, endPoint.id, simEid.raw);
    }

    sim::runtime::RaContext devRaCtx{};
    devRaCtx.device_id = endPoint.device_id;
    devRaCtx.endpoint_id = endPoint.id;
    devRaCtx.eidIndex = attr->ub.eidIndex;
    devRaCtx.mode = cfg->mode;
    devRaCtx.id = 0;
    auto inserted = sim::runtime::Db::Add<sim::runtime::RaContext>(devRaCtx);
    if (!inserted.ok() || !inserted.value.has_value()) {
        return -1;
    }
    auto ctxId = inserted.value->value;

    sim::runtime::RaTp tp{};
    tp.ctx_handle = ctxId;
    tp.id = 0;
    auto tpInserted = sim::runtime::Db::Add<sim::runtime::RaTp>(tp);
    if (!tpInserted.ok()) {
        // 失败路径回滚已插入的 RaContext，避免遗留孤儿记录。
        (void)sim::runtime::Db::Delete<sim::runtime::RaContext>(
            HcclSim::Storage::Eq(&sim::runtime::RaContext::id, ctxId));
        return -1;
    }

    HCCL_VM_INFO("add ctx id {:d}, eid {}", ctxId, eidStr.c_str());
    *ctxHandle = reinterpret_cast<void*>(static_cast<uintptr_t>(ctxId));
    return 0;
}

int RaCtxDeinit(void* ctxHandle)
{
    uint64_t id = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ctxHandle));
    HCCL_VM_INFO("soft delete ctx id {:d}, kept for checker use", id);
    return 0;
}

int RaGetDevBaseAttr(void* ctxHandle, struct DevBaseAttr* attr)
{
    uint64_t id = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ctxHandle));
    auto devCtx = sim::runtime::Db::GetById<sim::runtime::RaContext>(id);
    if (!devCtx.ok()) {
        HCCL_VM_ERROR("can not find dev by id:{:d}", id);
        return -1;
    }

    auto endPoint = sim::runtime::Db::GetById<sim::runtime::EndPoint>(devCtx.value->endpoint_id);
    if (!endPoint.ok()) {
        HCCL_VM_ERROR("can not find endpoint:{:d}", devCtx.value->endpoint_id);
        return -1;
    }

    attr->ub.dieId = static_cast<uint32_t>(endPoint.value->die_id);
    attr->ub.funcId = endPoint.value->func_id;

    for (int i = 0; i < MAX_PRIORITY_CNT; i++) {
        CtxSlInfo& priorityInfo = attr->ub.priorityInfo[i];
        priorityInfo.tpType.bs.rtp = 1;
        priorityInfo.tpType.bs.ctp = 1;
    }

    attr->sqMaxDepth = 8192;                // max_jfs_depth
    attr->rqMaxDepth = 32768;               // max_jfr_depth
    attr->sqMaxSge = 13;                    // max_jfs_sge
    attr->rqMaxSge = 4;                     // max_jfr_sge
    attr->maxReadSize = 256 * 1024 * 1024;  // max_read_size
    attr->maxWriteSize = 256 * 1024 * 1024; // max_write_size
    attr->maxMsgSize = 65536;               // max_msg_size

    return 0;
}

int RaQpDestroy(void* qpHandle)
{
    if (qpHandle == nullptr) {
        HCCL_VM_ERROR("qpHandle is null");
        return -1;
    }

    uint64_t qpId = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(qpHandle));
    auto qpOpt = sim::runtime::Db::GetById<sim::runtime::RaQP>(qpId);
    if (!qpOpt.ok()) {
        HCCL_VM_WARN("QP {:d} not found", qpId);
        return 0;
    }

    // 统一清理 fake QP/CQ 资源与 g_dpuCtx 映射（含 loopback 配对端），避免悬空指针与 double-free
    CleanupFakeQpResources(qpId);

    auto mrResult
        = sim::runtime::Db::GetByPred<sim::runtime::RaMR>(HcclSim::Storage::Eq(&sim::runtime::RaMR::vptr_id, qpId));
    if (!mrResult.ok() || !mrResult.value.has_value()) {
        return -1;
    }
    const auto& mrList = *mrResult.value;
    for (const auto& mr : mrList) {
        (void)sim::runtime::Db::Delete<sim::runtime::RaMR>(HcclSim::Storage::Eq(&sim::runtime::RaMR::id, mr.id));
        HCCL_VM_INFO("cleanup MR {:d} for QP {:d}", mr.id, qpId);
    }

    auto cqeResult = sim::runtime::Db::GetByPred<sim::runtime::RaCQE>(HcclSim::Storage::Or(
        HcclSim::Storage::Eq(&sim::runtime::RaCQE::cq_handle, qpOpt.value->send_cq_handle),
        HcclSim::Storage::Eq(&sim::runtime::RaCQE::cq_handle, qpOpt.value->recv_cq_handle)));
    if (!cqeResult.ok() || !cqeResult.value.has_value()) {
        return -1;
    }
    const auto& cqeList = *cqeResult.value;
    for (const auto& cqe : cqeList) {
        (void)sim::runtime::Db::Delete<sim::runtime::RaCQE>(HcclSim::Storage::Eq(&sim::runtime::RaCQE::id, cqe.id));
    }
    HCCL_VM_STAT_QP_ALLOC(qpOpt.value->device_id);

    HCCL_VM_INFO("destroy QP {:d}, qp_num:{:d}", qpId, qpOpt.value->qp_num);
    (void)sim::runtime::Db::Delete<sim::runtime::RaQP>(HcclSim::Storage::Eq(&sim::runtime::RaQP::id, qpId));
    return 0;
}

int RaCtxQpCreate(void* ctxHandle, struct QpCreateAttr* attr, struct QpCreateInfo* info, void** qpHandle)
{
    if (ctxHandle == nullptr || attr == nullptr || info == nullptr || qpHandle == nullptr) {
        HCCL_VM_ERROR(
            "invalid params, ctxHandle: {}, attr: {}, info: {}, qpHandle: {}", ctxHandle, (void*)attr, (void*)info,
            (void*)qpHandle);
        return -1;
    }

    uint64_t ctxId = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ctxHandle));

    // 1. 先做不持有资源即可失败的校验（context/endpoint 查库），再申请编号与 WQE。
    auto devCtx = sim::runtime::Db::GetById<sim::runtime::RaContext>(ctxId);
    if (!devCtx.ok()) {
        HCCL_VM_ERROR("can not find Context:{:d}", ctxId);
        return -1;
    }

    const uint64_t deviceKey = devCtx.value->device_id;

    auto endPoint = sim::runtime::Db::GetById<sim::runtime::EndPoint>(devCtx.value->endpoint_id);
    if (!endPoint.ok()) {
        HCCL_VM_ERROR("can not find endpoint:{:d}", devCtx.value->endpoint_id);
        return -1;
    }

    uint32_t rankId = 0;
    auto commRes = sim::runtime::Db::GetOneByPred<sim::runtime::Communicator>(
        HcclSim::Storage::Eq(&sim::runtime::Communicator::device_id, endPoint.value->device_id));
    if (commRes.ok()) {
        rankId = commRes.value->rank_id;
    }

    // 2. 资源申请。编号合同见 sim_capacity_limits.h：USER_CTL_NORMAL(AICPU) 按 rank 进程内
    // 分配真实硬件编号 [5312,9407]（CAS 有界、单调不复用、耗尽稳定失败）；其余模式沿用
    // caller 下发的编号（各模式编号空间按硬件合同不相交）。数据库行主键仅作句柄使用，
    // 不写入 SQE 16 位字段——行主键随表规模无界增长，256p 起经 16 位字段回绕成错误编号
    // （b4 实测行主键 65536~65792 回绕为 0~256，命中错误行导致数据面 SQE 丢弃）。
    // 编号消耗策略：WQE 分配或行插入失败时编号视为已消耗（不回收，防旧引用复活）。
    uint64_t sqBuffer = 0;
    uint8_t sqBufferMallocFlag = 0;
    uint32_t aicpuJettyHwId = 0;
    void* ownedWqeBuf = nullptr; // 仅跟踪本函数分配的 WQE；caller 传入的 buffVa 不归本函数管理
    bool aicpuMode = (attr->ub.mode == JettyMode::JETTY_MODE_USER_CTL_NORMAL) && sim::GetAicpuProcMgr().IsAlive();
    // 环深合同见 sim_capacity_limits.h：sqDepth(WQE)×4=WQEBB 环深，须 2 的幂且 ≤ u16 pi 空间，否则建链拒绝
    uint32_t wqebbDepth = 0;
    if (aicpuMode) {
        uint32_t sqDepthWqe = attr->sqDepth;
        if (sqDepthWqe == 0 || sqDepthWqe == UINT32_MAX) {
            sqDepthWqe = HcclSim::HCCL_VM_UB_SQ_DEPTH_WQE_DEFAULT;
        }
        if ((sqDepthWqe & (sqDepthWqe - 1)) != 0
            || sqDepthWqe > HcclSim::HCCL_VM_UB_PI_MOD / HcclSim::HCCL_VM_UB_WQEBB_PER_WQE) {
            HCCL_VM_ERROR(
                "invalid ub sqDepth[{}] (WQE units, must be power of two and <= {})", sqDepthWqe,
                HcclSim::HCCL_VM_UB_PI_MOD / HcclSim::HCCL_VM_UB_WQEBB_PER_WQE);
            return -1;
        }
        wqebbDepth = sqDepthWqe * HcclSim::HCCL_VM_UB_WQEBB_PER_WQE;
        // UB Jetty 存活配额（yaml device_res.ub_jetty.normal_pool_size）+ AICPU 硬件编号（[5312,9407]）
        // 合并发放（ResourceLimitManager 内先 quota +1 判定、再消耗编号，编号耗尽自动回滚 quota）：
        // 任一层耗尽对齐真机资源耗尽返回 RMA_ENOSPC(228103)，不消耗编号、不污染存活值。
        if (!HCCL_VM_ACQUIRE_UB_JETTY(deviceKey, aicpuJettyHwId)) {
            HCCL_VM_ERROR(
                "Ctx:{:d} ub jetty resource exhausted, over device pool quota or aicpu hw id pool capacity {}", ctxId,
                HCCL_VM_AICPU_JETTY_CAPACITY_PER_RANK);
            return RMA_ENOSPC;
        }
        sqBuffer = attr->ub.extMode.sq.buffVa;
        if (sqBuffer == 0) { // 判断是否需要由桩函数分配sqBuffer
            ownedWqeBuf = AllocateWqeBuff(static_cast<uint64_t>(wqebbDepth) * HcclSim::HCCL_VM_UB_WQEBB_BYTES);
            if (ownedWqeBuf == nullptr) {
                HCCL_VM_ERROR("get wqe buff failed, jetty hw id[{}] consumed", aicpuJettyHwId);
                HCCL_VM_RELEASE_UB_JETTY(deviceKey); // WQE 分配失败，回滚前置占用的存活配额
                return -1;
            }
            sqBufferMallocFlag = 1;
            sqBuffer = reinterpret_cast<uint64_t>(ownedWqeBuf);
        }
    }

    // 3. 行组装与插入。插入失败时释放本函数分配的 WQE（caller 传入的绝不能在此释放）。
    sim::runtime::RaJetty jty{};
    jty.ctx_handle = ctxId;
    jty.device_id = devCtx.value->device_id;
    // aicpu 模式行记录进程内硬件编号；其余模式保留 caller 下发的原始编号。
    jty.jetty_id = aicpuMode ? aicpuJettyHwId : attr->ub.jettyId;
    jty.rank_id = rankId;
    jty.dieId = endPoint.value->die_id;
    jty.type = (uint8_t)attr->transportMode;
    jty.send_cq_handle = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(attr->scqHandle));
    jty.recv_cq_handle = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(attr->rcqHandle));
    jty.mode = attr->ub.mode;
    jty.sqBuffer = sqBuffer;
    jty.sqBufType = sqBufferMallocFlag;
    // WQEBB（64B 槽）单位的环深，供 device 侧 UDMA 解析按 pi % 环深 回绕取址；
    // 非 AICPU 模式不走 WQE 环解析，保持 0。
    jty.sqDepth = wqebbDepth;
    jty.pid = getpid();

    jty.id = 0;
    auto inserted = sim::runtime::Db::Add<sim::runtime::RaJetty>(jty);
    if (!inserted.ok() || !inserted.value.has_value()) {
        if (ownedWqeBuf != nullptr) {
            FreeWqeBuff(ownedWqeBuf); // 桩分配的 WQE 随失败释放；编号已消耗（不复用）
        }
        if (aicpuMode) {
            HCCL_VM_RELEASE_UB_JETTY(deviceKey); // 行插入失败，回滚前置占用的存活配额
        }
        return -1;
    }

    // 4. 插入成功后才向调用方发布句柄与编号；失败路径不留下可被当成成功的输出。
    auto id = inserted.value->value;
    *qpHandle = reinterpret_cast<void*>(static_cast<uintptr_t>(id));

    if (info != nullptr) {
        // info->key.value / *qpHandle 为行主键（跨进程唯一的数据库句柄，供 QpImport/QpModify/
        // QpDestroy 使用）；info->ub.id 是 guest 写入 SQE 16 位字段的 jetty 硬件编号。
        *(uint64_t*)(info->key.value) = id;
        info->key.size = sizeof(uint64_t);
        info->ub.sqBuffVa = sqBuffer;
        info->ub.id = aicpuMode ? aicpuJettyHwId : attr->ub.jettyId;
    }

    HCCL_VM_STAT_JETTY_ALLOC(devCtx.value->device_id);
    HCCL_VM_INFO(
        "Ctx:{:d} create QP id:{:d}, scqHandle:{:d}, rcqHandle:{:d}, JettyId:{:d}, mode:{:d}, mem:{:d}", ctxId, id,
        jty.send_cq_handle, jty.recv_cq_handle, jty.jetty_id, jty.mode, sqBufferMallocFlag);
    return 0;
}

int RaCtxQpImport(void* ctxHandle, struct QpImportInfoT* qpInfo, void** remQpHandle)
{
    if (ctxHandle == nullptr || qpInfo == nullptr || remQpHandle == nullptr
        || qpInfo->in.key.size != sizeof(uint64_t)) {
        return -1;
    }
    *remQpHandle = nullptr;
    uint64_t remoteQpId = 0U;
    std::memcpy(&remoteQpId, qpInfo->in.key.value, sizeof(remoteQpId));
    auto remoteQpOpt = sim::runtime::Db::GetById<sim::runtime::RaJetty>(remoteQpId);
    if (!remoteQpOpt.ok()) {
        HCCL_VM_ERROR("remote QP {:d} not found", remoteQpId);
        return -1;
    }

    auto rmtRaCtxOpt = sim::runtime::Db::GetById<sim::runtime::RaContext>(remoteQpOpt.value->ctx_handle);
    if (!rmtRaCtxOpt.ok()) {
        HCCL_VM_ERROR("remote RaContext {:d} not found", remoteQpOpt.value->ctx_handle);
        return -1;
    }

    uint64_t localRaCtxId = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ctxHandle));
    auto localRaCtxOpt = sim::runtime::Db::GetById<sim::runtime::RaContext>(localRaCtxId);
    if (!localRaCtxOpt.ok()) {
        HCCL_VM_ERROR("local RaContext {:d} not found", localRaCtxId);
        return -1;
    }
    uint64_t localEndpointId = localRaCtxOpt.value->endpoint_id;
    uint64_t remoteEndpointId = rmtRaCtxOpt.value->endpoint_id;
    auto importedJetty = *remoteQpOpt.value;
    const bool capture = HcclSim::IsHixlCtpEnabled();
    const bool hasTp = qpInfo->in.ub.mode == JETTY_IMPORT_MODE_EXP && qpInfo->in.ub.expImportCfg.tpHandle != 0U
                       && qpInfo->in.ub.expImportCfg.peerTpHandle != 0U;
    if (capture && !hasTp) {
        HCCL_VM_ERROR("HiXL Jetty import requires explicit TP resources, remote jetty={:d}", remoteQpId);
        return -1;
    }
    if (capture) {
        // The imported jetty is owned by the remote context, so reverse the TP handles.
        importedJetty.local_tp_handle = qpInfo->in.ub.expImportCfg.peerTpHandle;
        importedJetty.peer_tp_handle = qpInfo->in.ub.expImportCfg.tpHandle;
        importedJetty.tp_import_ctx = localRaCtxId;
        importedJetty.peer_endpoint_id = localEndpointId;
        uint8_t protocol = 0U;
        if (!sim::runtime::ResolveJettyTpProtocol(importedJetty, protocol)
            || (remoteQpOpt->local_tp_handle != 0U
                && (remoteQpOpt->local_tp_handle != importedJetty.local_tp_handle
                    || remoteQpOpt->peer_tp_handle != importedJetty.peer_tp_handle
                    || remoteQpOpt->tp_import_ctx != localRaCtxId))) {
            HCCL_VM_ERROR("invalid or conflicting TP binding for remote jetty {:d}", remoteQpId);
            return -1;
        }
        HCCL_VM_INFO(
            "TP binding jetty={:d} localTp={:d} peerTp={:d} protocol={:d} rawTpType={:d}", remoteQpId,
            importedJetty.local_tp_handle, importedJetty.peer_tp_handle, protocol, qpInfo->in.ub.tpType);
    }
    auto pairOpt = sim::runtime::Db::GetOneByPred<sim::runtime::EndPointPair>(HcclSim::Storage::And(
        HcclSim::Storage::Eq(&sim::runtime::EndPointPair::local_enpoint_id, localEndpointId),
        HcclSim::Storage::Eq(&sim::runtime::EndPointPair::remote_enpoint_id, remoteEndpointId)));

    if (pairOpt.code == HcclSim::Storage::DbCode::NOT_FOUND) {
        sim::runtime::EndPointPair endpointPair{};
        endpointPair.local_enpoint_id = localEndpointId;
        endpointPair.remote_enpoint_id = remoteEndpointId;
        endpointPair.tp_type = qpInfo->in.ub.tpType;
        endpointPair.id = 0;
        auto inserted = sim::runtime::Db::Add<sim::runtime::EndPointPair>(endpointPair);
        if (!inserted.ok() || !inserted.value.has_value()) {
            return -1;
        }
    } else if (!pairOpt.ok()) {
        return -1;
    }

    // 回填归属: 被import的远端jetty属于本端endpoint到远端endpoint的链路；本端jetty的归属由对端import时回填
    // CCU 的多个对端可以共享一个 Jetty，独占 TP 绑定仅用于 HiXL 采集场景。
    // 普通导入保留已有的 Endpoint 映射。
    auto bindingUpdated
        = capture ? sim::runtime::Db::Update<sim::runtime::RaJetty>(
                        HcclSim::Storage::Eq(&sim::runtime::RaJetty::id, remoteQpId),
                        HcclSim::Storage::Set(&sim::runtime::RaJetty::peer_endpoint_id, localEndpointId),
                        HcclSim::Storage::Set(&sim::runtime::RaJetty::local_tp_handle, importedJetty.local_tp_handle),
                        HcclSim::Storage::Set(&sim::runtime::RaJetty::peer_tp_handle, importedJetty.peer_tp_handle),
                        HcclSim::Storage::Set(&sim::runtime::RaJetty::tp_import_ctx, importedJetty.tp_import_ctx)) :
                    sim::runtime::Db::Update<sim::runtime::RaJetty>(
                        HcclSim::Storage::Eq(&sim::runtime::RaJetty::id, remoteQpId),
                        HcclSim::Storage::Set(&sim::runtime::RaJetty::peer_endpoint_id, localEndpointId));
    if (!bindingUpdated.ok()) {
        return -1;
    }

#if 0
    sim::operation::JettyMapTab jettyMapInfo {};
    jettyMapInfo.id = 0;
    jettyMapInfo.opDetailId = 0;
    jettyMapInfo.srcDieId = localRaCtxOpt.value->eidIndex;
    jettyMapInfo.dstDieId = rmtRaCtxOpt.value->eidIndex;
    jettyMapInfo.srcRankId = localRaCtxOpt.value->device_id;
    jettyMapInfo.dstRankId = rmtRaCtxOpt.value->device_id;
    memcpy(jettyMapInfo.leid, &localEndpointId, sizeof(localEndpointId));
    memcpy(jettyMapInfo.reid, &remoteEndpointId, sizeof(remoteEndpointId));
    jettyMapInfo.protocol = 0;
    auto ret = sim::operation::InsertJettyMap(jettyMapInfo);
    if (ret != 0) {
        HCCL_VM_ERROR("insert jetty map failed");
        return -1;
    }
#endif

    *remQpHandle = reinterpret_cast<void*>(static_cast<uintptr_t>(remoteQpId));
    HCCL_VM_INFO(
        "import remote QpId:{:d}, pair l:{:d}, r:{:d}, tp_type:{:d}", remoteQpId, localEndpointId, remoteEndpointId,
        qpInfo->in.ub.tpType);
    return 0;
}

int RaCtxQpImportAsync(void* ctxHandle, struct QpImportInfoT* info, void** remQpHandle, void** reqHandle)
{
    if (ctxHandle == nullptr || info == nullptr || remQpHandle == nullptr || reqHandle == nullptr) {
        HCCL_VM_ERROR(
            "invalid params, ctxHandle: {}, info: {}, remQpHandle: {}, reqHandle: {}", ctxHandle, (void*)info,
            (void*)remQpHandle, (void*)reqHandle);
        return -1;
    }

    auto ret = RaCtxQpImport(ctxHandle, info, remQpHandle);
    *reqHandle = hccp_async_req::Register((ret == 0) ? 0 : static_cast<int>(ret), hccp_async_req::OP_QP_IMPORT);
    if (*reqHandle == nullptr) {
        return -1;
    }

    HCCL_VM_INFO(
        "ctx {:d} import QP {:d}", static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ctxHandle)),
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(*remQpHandle)));
    return ret;
}

int RaCtxQpBind(void* qpHandle, void* remQpHandle)
{
    if (qpHandle == nullptr || remQpHandle == nullptr) {
        HCCL_VM_ERROR("invalid params, qpHandle: {}, remQpHandle: {}", qpHandle, remQpHandle);
        return -1;
    }

    uint64_t localQpId = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(qpHandle));
    uint64_t remoteQpId = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(remQpHandle));

    auto localQpOpt = sim::runtime::Db::GetById<sim::runtime::RaJetty>(localQpId);
    if (!localQpOpt.ok()) {
        HCCL_VM_ERROR("local QP {:d} not found", localQpId);
        return -1;
    }

    auto remoteQpOpt = sim::runtime::Db::GetById<sim::runtime::RaJetty>(remoteQpId);
    if (!remoteQpOpt.ok()) {
        HCCL_VM_ERROR("remote QP {:d} not found", remoteQpId);
        return -1;
    }

    auto update = sim::runtime::Db::Update<sim::runtime::RaJetty>(
        HcclSim::Storage::Eq(&sim::runtime::RaJetty::id, localQpId),
        HcclSim::Storage::Set(&sim::runtime::RaJetty::peer_jetty_handle, remoteQpId),
        HcclSim::Storage::Set(&sim::runtime::RaJetty::state, 3));
    if (!update.ok()) {
        return -1;
    }

    HCCL_VM_INFO("bind local QP {:d} remote QP {:d}", localQpId, remoteQpId);
    return 0;
}

int RaCtxQpUnimport(void* ctxHandle, void* remQpHandle)
{
    uint64_t localRaDevId = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ctxHandle));
    uint64_t remoteQpId = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(remQpHandle));
    auto remoteQpOpt = sim::runtime::Db::GetById<sim::runtime::RaJetty>(remoteQpId);
    if (!remoteQpOpt.ok()) {
        HCCL_VM_ERROR("remote QP {:d} not found", remoteQpId);
        return -1;
    }

    auto rmtRaCtxOpt = sim::runtime::Db::GetById<sim::runtime::RaContext>(remoteQpOpt.value->ctx_handle);
    if (!rmtRaCtxOpt.ok()) {
        HCCL_VM_ERROR("remote RaContext {:d} not found", remoteQpOpt.value->ctx_handle);
        return -1;
    }

    HCCL_VM_INFO("unimport rmtQp {:d}  pair l:{:d}, r:{:d}", remoteQpId, localRaDevId, rmtRaCtxOpt.value->id);
    return 0;
}

static int ResolveRemoteDeviceFromQp(uint64_t localQpId, uint32_t remoteQpn, uint8_t gid[16])
{
    auto qpOpt = sim::runtime::Db::GetById<sim::runtime::RaQP>(localQpId);
    if (!qpOpt.ok())
        return static_cast<int>(INVALID_DEVICE_ID);

    // 1. GID-based: 用远端IP直接匹配远端EndPoint → 远端Device (最可靠)
    //    gid[12..15] 携带远端 IPv4 地址，能唯一定位远端设备。
    //    注意: 不能依赖 RaDevice.endpoint_id (该字段从未被赋值),
    //    也不能用 device_id 查 EndPoint (一个设备有多个EndPoint, 会命中错误的一个)。
    if (gid != nullptr) {
        char ipStr[64]{};
        std::snprintf(ipStr, sizeof(ipStr), "%u.%u.%u.%u", gid[12], gid[13], gid[14], gid[15]);

        auto matchedEp = sim::runtime::Db::GetOneByPred<sim::runtime::EndPoint>(
            HcclSim::Storage::Eq(&sim::runtime::EndPoint::ip_addr, std::string(ipStr)));
        if (matchedEp.ok()) {
            return static_cast<int>(matchedEp.value->device_id);
        }
    }

    // 2. Fallback: 通过全局唯一 qp_num 跨进程查找远端 QP → RaDevice → Device
    auto remoteQpsResult = sim::runtime::Db::GetByPred<sim::runtime::RaQP>(HcclSim::Storage::And(
        HcclSim::Storage::Eq(&sim::runtime::RaQP::qp_num, remoteQpn),
        HcclSim::Storage::Ne(&sim::runtime::RaQP::pid, static_cast<uint64_t>(getpid()))));
    if (remoteQpsResult.ok() && remoteQpsResult.value.has_value() && remoteQpsResult.value->size() == 1) {
        auto remoteDevOpt = sim::runtime::Db::GetById<sim::runtime::RaDevice>((*remoteQpsResult.value)[0].ra_dev_id);
        if (remoteDevOpt.ok()) {
            return static_cast<int>(remoteDevOpt.value->device_id);
        }
    }

    return static_cast<int>(INVALID_DEVICE_ID);
}

int RaTypicalQpModify(void* qpHandle, struct TypicalQp* localQpInfo, struct TypicalQp* remoteQpInfo)
{
    if (qpHandle == nullptr) {
        HCCL_VM_ERROR("qpHandle is null");
        return -1;
    }

    uint64_t qpId = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(qpHandle));
    auto qpOpt = sim::runtime::Db::GetById<sim::runtime::RaQP>(qpId);
    if (!qpOpt.ok()) {
        HCCL_VM_ERROR("QP {:d} not found", qpId);
        return -1;
    }

    if (remoteQpInfo != nullptr) {
        auto update = sim::runtime::Db::Update<sim::runtime::RaQP>(
            HcclSim::Storage::Eq(&sim::runtime::RaQP::id, qpId), HcclSim::Storage::Set(&sim::runtime::RaQP::state, 3),
            HcclSim::Storage::Set(&sim::runtime::RaQP::peer_qpn, remoteQpInfo->qpn),
            HcclSim::Storage::Set(&sim::runtime::RaQP::perr_lid, remoteQpInfo->psn));
        if (!update.ok()) {
            return -1;
        }

        int remoteDeviceId = ResolveRemoteDeviceFromQp(qpId, remoteQpInfo->qpn, remoteQpInfo->gid);
        struct ibv_qp* fakeQp = LookupFakeQp(qpId);
        if (fakeQp != nullptr) {
            std::lock_guard<std::mutex> lock(g_dpuCtx.mtx);
            auto qpIt = g_dpuCtx.qpInfo.find(fakeQp);
            if (qpIt != g_dpuCtx.qpInfo.end()) {
                qpIt->second.remoteDeviceId = static_cast<uint32_t>(remoteDeviceId);
                qpIt->second.isDpu = true;
                std::memcpy(qpIt->second.rmEid, remoteQpInfo->gid, 16);
            }
        }

        HCCL_VM_INFO(
            "QP {:d} modify to RTS, peer_qpn:{:d}, psn:{:d}, remoteDevice:{:d}", qpId, remoteQpInfo->qpn,
            remoteQpInfo->psn, remoteDeviceId);
    } else {
        auto update = sim::runtime::Db::Update<sim::runtime::RaQP>(
            HcclSim::Storage::Eq(&sim::runtime::RaQP::id, qpId), HcclSim::Storage::Set(&sim::runtime::RaQP::state, 3));
        if (!update.ok()) {
            return -1;
        }
        HCCL_VM_INFO("QP {:d} modify to RTS", qpId);
    }

    return 0;
}

int RaTypicalSendWr(void* qpHandle, struct SendWr* wr, struct SendWrRsp* opRsp)
{
    if (qpHandle == nullptr || wr == nullptr) {
        HCCL_VM_ERROR("invalid params, qpHandle: {}, wr: {}", qpHandle, (void*)wr);
        return -1;
    }

    uint64_t qpId = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(qpHandle));
    auto qpOpt = sim::runtime::Db::GetById<sim::runtime::RaQP>(qpId);
    if (!qpOpt.ok()) {
        HCCL_VM_ERROR("QP {:d} not found", qpId);
        return -1;
    }

    if (qpOpt.value->state != 3) {
        HCCL_VM_ERROR("QP {:d} not in RTS state", qpId);
        return -1;
    }

    HCCL_VM_INFO("QP {:d} typical send op:{:d}, bufNum:{:d}", qpId, wr->op, wr->bufNum);
    return 0;
}

int RaRdevGetPortStatus(void* rdmaHandle, enum PortStatus* status)
{
    if (rdmaHandle == nullptr || status == nullptr) {
        HCCL_VM_ERROR("invalid params, rdmaHandle: {}, status: {}", rdmaHandle, (void*)status);
        return -1;
    }

    *status = PORT_STATUS_ACTIVE;
    HCCL_VM_INFO("rdmaHandle:{:d} port status:UP", static_cast<uint64_t>(reinterpret_cast<uintptr_t>(rdmaHandle)));
    return 0;
}

int RaGetQpAttr(void* qpHandle, struct QpAttr* attr)
{
    if (qpHandle == nullptr || attr == nullptr) {
        HCCL_VM_ERROR("invalid params, qpHandle: {}, attr: {}", qpHandle, (void*)attr);
        return -1;
    }

    uint64_t qpId = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(qpHandle));
    auto qpOpt = sim::runtime::Db::GetById<sim::runtime::RaQP>(qpId);
    if (!qpOpt.ok()) {
        HCCL_VM_ERROR("QP {:d} not found", qpId);
        return -1;
    }

    attr->qpn = qpOpt.value->qp_num;
    attr->udpSport = 0;
    attr->psn = 0;
    attr->gidIdx = 0;
    std::memset(attr->gid, 0, sizeof(attr->gid));

    auto devOpt = sim::runtime::Db::GetById<sim::runtime::RaDevice>(qpOpt.value->ra_dev_id);
    if (devOpt.ok()) {
        // gid即本端EID, 必须取DB原值: 由ip_addr反推会清零EID高位(super pod/die/port编码),
        // 该gid经HCCL交换后在对端存为rmEid, 并按EID全字节查EndPoint/RankEidMap
        static_assert(sizeof(attr->gid) == URMA_EID_LEN, "QpAttr.gid and EID length mismatch");
        sim::runtime::EndPoint localEp{};
        if (GetQpLocalEndPoint(devOpt.value->endpoint_id, devOpt.value->device_id, localEp)) {
            std::memcpy(attr->gid, localEp.eid, sizeof(attr->gid));
        } else {
            HCCL_VM_ERROR(
                "no endpoint found for raDev:{:d} device:{:d}, gid stays zero", qpOpt.value->ra_dev_id,
                devOpt.value->device_id);
        }
    }

    // 评估时序绑定锚点: 记录QP, 同线程下一次socket send时绑定真实对端
    if (sim::IsEstimateMode()) {
        struct ibv_qp* fakeQpForBind = LookupFakeQp(qpId);
        if (fakeQpForBind != nullptr) {
            DpuRecordPendingBindQp(fakeQpForBind);
        }
    }

    Eid gidEid{};
    (void)memcpy(gidEid.raw, attr->gid, URMA_EID_LEN);
    HCCL_VM_INFO(
        "QP {:d} qpn:{:d} gid={:d}.{:d}.{:d}.{:d} eid={}", qpId, attr->qpn, attr->gid[12], attr->gid[13], attr->gid[14],
        attr->gid[15], IpAddress(gidEid).EidToHexString().c_str());
    return 0;
}

// PEER_ONLINE socket 的白名单直通真 libra: host 面真 TCP 建链的 accept 门禁
// (RsServerValidAsync→RsFindWhiteList) 按 connCb->whiteList 链表校验, 条目必须由
// 本 API 真正加入; 原空桩 return 0 造成 hcomm 侧误判成功、条目从未入库——
// server 端 wlist check 全量拒绝(can not be found), hostport 数据面连接
// 120s 超时(scatter hcclRet=4 根因). OFFLINE/ONLINE 桩 handle 真库不认, 维持空桩.
int RaSocketWhiteListAdd(void* socketHandle, struct SocketWlistInfoT whiteList[], unsigned int num)
{
    if (socketHandle != nullptr && QuerySocketMode(socketHandle) == NETWORK_PEER_ONLINE) {
        using WlFunc = int (*)(void*, struct SocketWlistInfoT[], unsigned int);
        const auto realAdd = reinterpret_cast<WlFunc>(sim::DlsymRealWithFallback("RaSocketWhiteListAdd", "libra.so"));
        if (realAdd == nullptr) {
            HCCL_VM_ERROR("PEER_ONLINE real RaSocketWhiteListAdd unavailable");
            return -1;
        }
        return realAdd(socketHandle, whiteList, num);
    }
    HCCL_VM_DEBUG("is empty");
    return 0;
}

int RaSocketWhiteListDel(void* socketHandle, struct SocketWlistInfoT whiteList[], unsigned int num)
{
    if (socketHandle != nullptr && QuerySocketMode(socketHandle) == NETWORK_PEER_ONLINE) {
        using WlFunc = int (*)(void*, struct SocketWlistInfoT[], unsigned int);
        const auto realDel = reinterpret_cast<WlFunc>(sim::DlsymRealWithFallback("RaSocketWhiteListDel", "libra.so"));
        if (realDel == nullptr) {
            HCCL_VM_ERROR("PEER_ONLINE real RaSocketWhiteListDel unavailable");
            return -1;
        }
        return realDel(socketHandle, whiteList, num);
    }
    HCCL_VM_DEBUG("is empty");
    return 0;
}

int RaSocketWhiteListBatchAdd(struct WhiteListInfo wlistInfoArray[], unsigned int num, struct ErrorInfo* errInfo)
{
    for (unsigned int i = 0; i < num; i++) {
        int ret
            = RaSocketWhiteListAdd(wlistInfoArray[i].sockWrap, wlistInfoArray[i].wlistDataArray, wlistInfoArray[i].num);
        if (ret != 0) {
            errInfo->errIndex = i;
            errInfo->errCode = ret;
            return -1;
        }
    }
    return 0;
}

int RaSocketWhiteListBatchDel(
    struct WhiteListInfo wlistInfoArray[], unsigned int num, struct ErrorInfo errInfoArray[], unsigned int* errNum)
{
    *errNum = 0;
    for (unsigned int i = 0; i < num; i++) {
        int ret
            = RaSocketWhiteListDel(wlistInfoArray[i].sockWrap, wlistInfoArray[i].wlistDataArray, wlistInfoArray[i].num);
        if (ret != 0) {
            errInfoArray[*errNum].errIndex = i;
            errInfoArray[*errNum].errCode = ret;
            (*errNum)++;
        }
    }
    return (*errNum > 0) ? -1 : 0;
}

int RaSocketAcceptCreditAdd(struct SocketListenInfoT conn[], unsigned int num, unsigned int creditLimit)
{
    HCCL_VM_DEBUG("is empty");
    return 0;
}

// host 侧接口枚举 (nicPosition==NETWORK_PEER_ONLINE): topo 探测 host socket 直通真实 TCP,
// bootstrap IP 必须返回本机真实可达地址, 与真实库 RaPeerGetIfaddrs(getifaddrs) 行为对齐.
// 本特性按方案 A 只下发 IPv4: 业务进程走 hccl_config.sh 配置 IPv4 网卡段,
// eth0=172.24.167.134 等真实网卡即可被 bootstrap_ip.cc 的 AF_INET-first 逻辑选中,
// 避免此前下发 device EID(AF_INET6) 触发真实库 RsGetIpv6ScopeId 校验失败(-22).
static int CollectHostInterfaceInfos(struct InterfaceInfo infos[], unsigned int cap, unsigned int* count)
{
    struct ifaddrs* ifaddr = nullptr;
    if (getifaddrs(&ifaddr) != 0) {
        HCCL_VM_ERROR("getifaddrs failed, errno[{}]", errno);
        return -1;
    }
    unsigned int n = 0;
    for (struct ifaddrs* ifa = ifaddr; ifa != nullptr && n < cap; ifa = ifa->ifa_next) {
        if (ifa->ifa_addr == nullptr || ifa->ifa_addr->sa_family != AF_INET) {
            continue;
        }
        if ((ifa->ifa_flags & IFF_UP) == 0 || (ifa->ifa_flags & IFF_LOOPBACK) != 0) {
            continue;
        }
        const auto* sin = reinterpret_cast<const struct sockaddr_in*>(ifa->ifa_addr);
        infos[n].family = AF_INET;
        infos[n].scopeId = 0;
        infos[n].ifaddr.ip.addr = sin->sin_addr;
        const auto* nm = reinterpret_cast<const struct sockaddr_in*>(ifa->ifa_netmask);
        infos[n].ifaddr.mask.s_addr = (nm != nullptr) ? nm->sin_addr.s_addr : htonl(0xFFFFFF00u);
        snprintf(infos[n].ifname, MAX_INTERFACE_NAME_LEN, "%s", ifa->ifa_name);
        n++;
    }
    freeifaddrs(ifaddr);
    if (n == 0) {
        HCCL_VM_ERROR("no valid host IPv4 interface found");
        return -1;
    }
    *count = n;
    return 0;
}

int RaGetIfnum(struct RaGetIfattr* config, unsigned int* num)
{
    // host 腿 (topo 探测): 真实网卡 IPv4, 与 RaSocket PEER_ONLINE 直通配套
    if (config->nicPosition == NETWORK_PEER_ONLINE) {
        struct InterfaceInfo tmp[MAX_INTERFACE_NUM];
        unsigned int cnt = 0;
        int ret = CollectHostInterfaceInfos(tmp, MAX_INTERFACE_NUM, &cnt);
        if (ret != 0) {
            return ret;
        }
        *num = cnt;
        HCCL_VM_INFO("host if num (PEER_ONLINE) = {:d}", *num);
        return 0;
    } else {
        sim::runtime::Device device{};
        if (sim::runtime::GetDeviceByPhysicalId(config->phyId, device) != ACL_SUCCESS) {
            HCCL_VM_ERROR("get device by logic id {} failed.", config->phyId);
            return -1;
        }

        uint64_t deviceIdx = device.id;
        auto endPointsResult = sim::runtime::Db::GetByPred<sim::runtime::EndPoint>(
            HcclSim::Storage::Eq(&sim::runtime::EndPoint::device_id, deviceIdx));
        if (!endPointsResult.ok() || !endPointsResult.value.has_value()) {
            return -1;
        }
        const auto& endPoints = *endPointsResult.value;

        *num = static_cast<unsigned int>(endPoints.size());
        HCCL_VM_WARN("Get num:{:d}", *num);
        return 0;
    }
}

int RaGetIfaddrs(struct RaGetIfattr* config, struct InterfaceInfo interfaceInfos[], unsigned int* num)
{
    // host 腿 (topo 探测): 真实网卡 IPv4, 与 RaGetIfnum 的 host 分支配套, 数组以 *num 为界
    if (config->nicPosition == NETWORK_PEER_ONLINE) {
        unsigned int cnt = 0;
        int ret = CollectHostInterfaceInfos(interfaceInfos, *num, &cnt);
        if (ret != 0) {
            return ret;
        }
        *num = cnt;
        HCCL_VM_INFO("host if addrs (PEER_ONLINE) num={:d}, [0]={}", *num, interfaceInfos[0].ifname);
        return 0;
    } else {
        sim::runtime::Device device{};
        if (sim::runtime::GetDeviceByPhysicalId(config->phyId, device) != ACL_SUCCESS) {
            HCCL_VM_ERROR("get device by logic id {} failed.", config->phyId);
            return -1;
        }

        uint64_t deviceIdx = device.id;
        auto endPointsResult = sim::runtime::Db::GetByPred<sim::runtime::EndPoint>(
            HcclSim::Storage::Eq(&sim::runtime::EndPoint::device_id, deviceIdx));
        if (!endPointsResult.ok() || !endPointsResult.value.has_value()) {
            return -1;
        }
        const auto& endPoints = *endPointsResult.value;

        *num = static_cast<unsigned int>(endPoints.size());
        for (unsigned int i = 0; i < *num; i++) {
            // 地址直接取DB中EndPoint.eid原值: 由ip_addr拼"::x.x.x.x"会清零EID高位(super pod/die/port编码),
            // 上层据此建的IpAddress再按EID查库必然失配
            Eid eid{};
            (void)memcpy(eid.raw, endPoints.at(i).eid, URMA_EID_LEN);
            IpAddress addr(eid);
            auto binaryAddr = addr.GetBinaryAddress();
            interfaceInfos[i].family = addr.GetFamily();
            interfaceInfos[i].ifaddr.ip.addr = binaryAddr.addr;
            interfaceInfos[i].ifaddr.ip.addr6 = binaryAddr.addr6;
            sprintf(interfaceInfos[i].ifname, "%s", endPoints.at(i).ip_addr);
            interfaceInfos[i].scopeId = 0;

            HCCL_VM_INFO(
                "get Ip addr is ipaddr[{:d}]={} eid={}", i, endPoints.at(i).ip_addr, addr.EidToHexString().c_str());
        }
        return 0;
    }
}

int RaTlvInit(struct TlvInitInfo* initInfo, unsigned int* bufferSize, void** tlvHandle)
{
    auto phyId = initInfo->phyId;
    sim::runtime::RaTlv raTlv{};
    raTlv.physical_id = phyId;
    raTlv.id = 0;
    auto inserted = sim::runtime::Db::Add<sim::runtime::RaTlv>(raTlv);
    if (!inserted.ok() || !inserted.value.has_value()) {
        return -1;
    }
    auto tlvId = inserted.value->value;
    *tlvHandle = reinterpret_cast<void*>(static_cast<uintptr_t>(tlvId));
    return 0;
}

int RaTlvDeinit(void* tlvHandle)
{
    auto tlvId = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(tlvHandle));
    (void)sim::runtime::Db::Delete<sim::runtime::RaTlv>(HcclSim::Storage::Eq(&sim::runtime::RaTlv::id, tlvId));
    return 0;
}

/**
 * 构造 MSG_TYPE_CCU_GET_MEM_INFO 应答（hcomm CCU 资源段查询的唯一应答方）。
 *
 * @param sendMsg 输入：TLV 请求（CcuMemReq：udieIdx + memTypeBitmap）
 * @param recvMsg 输出：ccu_mem_rsp（die_id + 段列表）
 * @return 成功返回 0；解析失败返回 -1
 * @note 两种流程共用本桩，按 CcuMemReq.memTypeBitmap 分流：
 *   - legacy 950 全量 bitmap：返回"72M 窗口 + 全部 regions"。窗口条目 memVa==resourceAddr，
 *     legacy CreateCcuRmaBuffer 靠等值匹配建 ccuRmaBufferMap（loop channel 依赖之），
 *     缺了即 HCCL_E_NOT_FOUND → 建链中止；
 *   - PR 6186 开源 960 按位请求（XN|CKE）：只返回匹配段、按 bitmap 位序（XN bit2→[0]、
 *     CKE bit3→[1]）、不带窗口条目。hcomm 强校验 num==CCU_REMOTE_SEG_NUM(2)、
 *     die_id 与每段 memVa/memSize 非零，任一不满足即 HCCL_E_INTERNAL → CCU 初始化失败。
 */
int GetCcuMemInfo(struct TlvMsg* sendMsg, struct TlvMsg* recvMsg)
{
    auto sendData = (CcuMemReq*)sendMsg->data;
    const auto dieId = sendData->udieIdx;
    const uint64_t memTypeBitmap = sendData->memTypeBitmap;

    struct ccu_mem_rsp rsp {};
    rsp.die_id = dieId;
    rsp.num = 0;

    uint64_t dieBase = 0;
    sim::runtime::DeviceSpec specRow{};
    std::vector<sim::runtime::DeviceSpecRegion> regions;
    if (!ResolveCcuDieRegions(dieId, dieBase, specRow, regions)) {
        return -1;
    }

    if (!IsWholeSpaceCcuMemRequest(memTypeBitmap)) {
        const uint32_t segNum = FillCcuMemInfoByBitmap(dieBase, memTypeBitmap, regions, rsp);
        HCCL_VM_INFO(
            "GetCcuMemInfo(filtered): die={} dieBase={:#x} bitmap={:#x} segNum={}", dieId, dieBase, memTypeBitmap,
            segNum);
        memcpy(recvMsg->data, &rsp, sizeof(rsp));
        return 0;
    }

    // 首条：CCU 资源空间整体窗口（legacy 契约：memVa==resourceAddr 等值匹配建 ccuRmaBufferMap）。
    ccu_mem_info resWindow = {0, 0, {0}};
    resWindow.mem_va = dieBase;
    resWindow.mem_size = (specRow.resource_space_size > UINT32_MAX) ?
                             UINT32_MAX :
                             static_cast<unsigned int>(specRow.resource_space_size);
    rsp.list[rsp.num++] = resWindow;

    // regions 已按 offset 升序（GetDeviceSpecRegions 保证），与原生成的
    // instr→gsa→xn→ckb→pfe→channel→jetty→mission→loop 顺序一致（A6 无 gsa）。
    constexpr uint32_t kMaxListEntries = sizeof(rsp.list) / sizeof(rsp.list[0]);
    for (const auto& r : regions) {
        if (rsp.num >= kMaxListEntries) {
            HCCL_VM_WARN("region list truncated at {} entries (spec has {})", kMaxListEntries, regions.size());
            break;
        }
        ccu_mem_info info = {0, 0, {0}};
        info.mem_va = dieBase + r.offset;
        // mem_size 取预留的地址空间 extent；unsigned int 足够（单区域最大 0x100000）
        info.mem_size = (r.size > UINT32_MAX) ? UINT32_MAX : static_cast<unsigned int>(r.size);
        rsp.list[rsp.num++] = info;
    }

    HCCL_VM_INFO(
        "GetCcuMemInfo(legacy): die={} dieBase={:#x} windowSize={:#x} regionEntries={} totalEntries={}", dieId, dieBase,
        resWindow.mem_size, regions.size(), rsp.num);
    memcpy(recvMsg->data, &rsp, sizeof(rsp));
    return 0;
}

int RaTlvRequest(void* tlvHandle, unsigned int moduleType, struct TlvMsg* sendMsg, struct TlvMsg* recvMsg)
{
    switch (sendMsg->type) {
        case TlvCcuMsgType::MSG_TYPE_CCU_INIT:
            HCCL_VM_WARN("not support CCU_INIT");
            return 0;
        case TlvCcuMsgType::MSG_TYPE_CCU_UNINIT:
            HCCL_VM_WARN("not support CCU_UNINIT");
            return 0;
        case TlvCcuMsgType::MSG_TYPE_CCU_GET_MEM_INFO:
            GetCcuMemInfo(sendMsg, recvMsg);
            break;
        case TlvCcuMsgType::MSG_TYPE_CCU_DISPATCH_CMD:
            SimRaCustomChannel(tlvHandle, sendMsg, recvMsg);
            break;
        default:
            break;
    }
    return 0;
}

int RaPingInit(struct PingInitAttr* initAttr, struct PingInitInfo* initInfo, void** pingHandle)
{
    HCCL_VM_DEBUG("is empty");
    return 0;
}

int RaPingDeinit(void* pingHandle)
{
    HCCL_VM_DEBUG("is empty");
    return 0;
}

int RaPingTargetAdd(void* pingHandle, struct PingTargetInfo target[], uint32_t num)
{
    HCCL_VM_DEBUG("is empty");
    return 0;
}

int RaPingTaskStart(void* pingHandle, struct PingTaskAttr* attr)
{
    HCCL_VM_DEBUG("is empty");
    return 0;
}

int RaPingGetResults(void* pingHandle, struct PingTargetResult target[], uint32_t* num)
{
    HCCL_VM_DEBUG("is empty");
    return 0;
}

int RaPingTargetDel(void* pingHandle, struct PingTargetCommInfo target[], uint32_t num)
{
    HCCL_VM_DEBUG("is empty");
    return 0;
}

int RaPingTaskStop(void* pingHandle)
{
    HCCL_VM_DEBUG("is empty");
    return 0;
}

int RaCtxTokenIdAlloc(void* ctxHandle, struct HccpTokenId* info, void** tokenIdHandle)
{
    if (ctxHandle == nullptr || info == nullptr || tokenIdHandle == nullptr) {
        HCCL_VM_ERROR(
            "invalid params, ctxHandle: {}, info: {}, tokenIdHandle: {}", ctxHandle, (void*)info, (void*)tokenIdHandle);
        return -1;
    }
    sim::runtime::RaTokenId tokenId{};
    tokenId.ctx_handle = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ctxHandle));
    tokenId.token_id = ((uint32_t)(tokenId.ctx_handle >> 32)) ^ ((uint32_t)rand());
    info->tokenId = tokenId.token_id;
    tokenId.id = 0;
    auto inserted = sim::runtime::Db::Add<sim::runtime::RaTokenId>(tokenId);
    if (!inserted.ok() || !inserted.value.has_value()) {
        return -1;
    }
    auto id = inserted.value->value;
    *tokenIdHandle = reinterpret_cast<void*>(static_cast<uintptr_t>(id));
    return 0;
}

int RaGetSecRandom(struct RaInfo* info, uint32_t* value)
{
    HCCL_VM_DEBUG("is empty");
    return 0;
}

int RaCtxLmemUnregister(void* ctxHandle, void* lmemHandle)
{
    if (ctxHandle == nullptr || lmemHandle == nullptr) {
        HCCL_VM_ERROR("invalid params, ctxHandle: {}, lmemHandle: {}", ctxHandle, lmemHandle);
        return -1;
    }
    uint64_t id = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(lmemHandle));
    auto removed = sim::runtime::Db::Delete<sim::runtime::RaLmem>(HcclSim::Storage::Eq(&sim::runtime::RaLmem::id, id));
    if (!removed.ok()) {
        // 删除失败/未命中都会泄漏 checker 依赖的注册行：显式暴露，不再静默吞掉
        HCCL_VM_ERROR("delete lmem id {:d} failed, ret: {}", id, static_cast<uint32_t>(removed.code));
    } else if (removed.affectedRows == 0U) {
        HCCL_VM_ERROR("delete lmem id {:d} matched no row (leak suspect)", id);
    } else {
        HCCL_VM_DEBUG("delete lmem id {:d}, kept for checker use", id);
    }

    return 0;
}

int RaCtxRmemUnimport(void* ctxHandle, void* rmemHandle)
{
    if (ctxHandle == nullptr || rmemHandle == nullptr) {
        HCCL_VM_ERROR("invalid params, ctxHandle: {}, rmemHandle: {}", ctxHandle, rmemHandle);
        return -1;
    }
    uint64_t id = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(rmemHandle));
    auto removed = sim::runtime::Db::Delete<sim::runtime::RaRmem>(HcclSim::Storage::Eq(&sim::runtime::RaRmem::id, id));
    if (!removed.ok()) {
        HCCL_VM_ERROR("delete rmem id {:d} failed, ret: {}", id, static_cast<uint32_t>(removed.code));
    } else if (removed.affectedRows == 0U) {
        HCCL_VM_ERROR("delete rmem id {:d} matched no row (leak suspect)", id);
    } else {
        HCCL_VM_DEBUG("delete rmem id {:d}, kept for checker use", id);
    }
    return 0;
}

int RaBatchRmaUnImport(void* rmaWrapArray[], unsigned int num, struct RmaConnErrorInfo errInfo[], unsigned int* errNum)
{
    *errNum = 0;
    for (unsigned int i = 0; i < num; i++) {
        uint64_t ctxId = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(rmaWrapArray[i]));

        auto jettys = sim::runtime::Db::GetByPred<sim::runtime::RaJetty>(
            HcclSim::Storage::Eq(&sim::runtime::RaJetty::ctx_handle, ctxId));
        if (jettys.ok() && jettys.value.has_value()) {
            for (auto& j : *jettys.value) {
                void* remQpHandle = reinterpret_cast<void*>(static_cast<uintptr_t>(j.id));
                int ret = RaCtxQpUnimport(rmaWrapArray[i], remQpHandle);
                if (ret != 0) {
                    errInfo[*errNum].errInfo.errIndex = i;
                    errInfo[*errNum].errInfo.errCode = ret;
                    errInfo[*errNum].resType = 0;
                    (*errNum)++;
                }
            }
        }

        auto rmems = sim::runtime::Db::GetByPred<sim::runtime::RaRmem>(
            HcclSim::Storage::Eq(&sim::runtime::RaRmem::ctx_handle, ctxId));
        if (rmems.ok() && rmems.value.has_value()) {
            for (auto& m : *rmems.value) {
                void* rmemHandle = reinterpret_cast<void*>(static_cast<uintptr_t>(m.id));
                int ret = RaCtxRmemUnimport(rmaWrapArray[i], rmemHandle);
                if (ret != 0) {
                    errInfo[*errNum].errInfo.errIndex = i;
                    errInfo[*errNum].errInfo.errCode = ret;
                    errInfo[*errNum].resType = 1;
                    (*errNum)++;
                }
            }
        }
    }
    return (*errNum > 0) ? -1 : 0;
}

int RaCtxQpUnimportAsync(void* remQpHandle, void** reqHandle)
{
    (void)remQpHandle;
    *reqHandle = hccp_async_req::Register(0, hccp_async_req::OP_QP_UNIMPORT);
    if (*reqHandle == nullptr) {
        return -1;
    }
    return 0;
}

int RaCtxLmemUnregisterAsync(void* ctxHandle, void* lmemHandle, void** reqHandle)
{
    // 修复：旧实现只回请求句柄、不删除 RaLmem 行——异步注销路径的注册行永久泄漏
    // （checker 依赖的注册记录被无限累积）。与 RaCtxQpDestroyAsync 同一模式：
    // 模拟器内同步完成删除，再返回请求句柄。
    const int ret = RaCtxLmemUnregister(ctxHandle, lmemHandle);
    *reqHandle = hccp_async_req::Register((ret == 0) ? 0 : ret, hccp_async_req::OP_LMEM_UNREGISTER);
    if (*reqHandle == nullptr) {
        return -1;
    }
    return ret;
}

int RaCtxQpDestroyAsync(void* qpHandle, void** reqHandle)
{
    if (qpHandle == nullptr || reqHandle == nullptr) {
        HCCL_VM_ERROR("invalid params, qpHandle: {}, reqHandle: {}", qpHandle, (void*)reqHandle);
        return -1;
    }

    int ret = RaCtxQpDestroy(qpHandle);
    *reqHandle = hccp_async_req::Register((ret == 0) ? 0 : ret, hccp_async_req::OP_QP_DESTROY);
    if (*reqHandle == nullptr) {
        return -1;
    }

    HCCL_VM_INFO(
        "destroy QP {:d}, reqHandle:{:x}", static_cast<uint64_t>(reinterpret_cast<uintptr_t>(qpHandle)),
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(*reqHandle)));
    return ret;
}

int RaCtxQpDestroyBatchAsync(void* ctxHandle, void* qpHandle[], unsigned int* num, void** reqHandle)
{
    HCCL_VM_INFO("enter num {:d}", *num);
    int ret = 0;
    for (uint32_t i = 0; i < *num; i++) {
        ret |= RaCtxQpDestroyAsync(qpHandle[i], reqHandle);
    }
    return ret;
}

int RaCtxRmemImport(void* ctxHandle, struct MrImportInfoT* rmemInfo, void** rmemHandle)
{
    uint64_t remoteMemId = *(uint64_t*)(rmemInfo->in.key.value);
    auto remoteMemOpt = sim::runtime::Db::GetById<sim::runtime::RaLmem>(remoteMemId);
    if (!remoteMemOpt.ok()) {
        HCCL_VM_ERROR("remote Mem {:d} not found", remoteMemId);
        return -1;
    }

    // remote_eid 直接取注册时保存在 RaLmem 的 endpoint_id 快照（RaCtxLmemRegister
    // 已校验远端 RaContext 存在并保存），不再按远端 ctx_handle 二次查询。
    sim::runtime::RaRmem mem{};
    mem.ctx_handle = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ctxHandle));
    mem.remote_key = remoteMemOpt.value->mem_key;
    mem.target_seg_handle = remoteMemId;
    mem.remote_eid = remoteMemOpt.value->endpoint_id;
    mem.id = 0;
    auto inserted = sim::runtime::Db::Add<sim::runtime::RaRmem>(mem);
    if (!inserted.ok() || !inserted.value.has_value()) {
        return -1;
    }
    // 修复句柄错位：旧实现把远端 RaLmem 的 id 当作句柄返回，Unimport 拿它按
    // RaRmem 主键删除——永远删不中本行（注册行泄漏），且 RaLmem/RaRmem 两表
    // 自增序列独立、id 撞号时会误删无关 RaRmem 行（checker 判据数据被破坏）。
    // 句柄改为本 RaRmem 行自己的 id（与 RaCtxLmemRegister 的既有合同一致）；
    // 远端 id 已在 target_seg_handle 字段保留。
    const uint64_t rmemId = inserted.value->value;
    rmemInfo->out.ub.targetSegHandle = rmemId;
    *rmemHandle = reinterpret_cast<void*>(static_cast<uintptr_t>(rmemId));
    return 0;
}

int RaBatchRmaImport(struct RmaImportInfo rmaConnInfoArray[], unsigned int num, struct RmaConnErrorInfo* errInfo)
{
    for (unsigned int i = 0; i < num; i++) {
        for (unsigned int j = 0; j < rmaConnInfoArray[i].memImpNum; j++) {
            void* rmemHandle = nullptr;
            int ret
                = RaCtxRmemImport(rmaConnInfoArray[i].rmaWrap, &rmaConnInfoArray[i].memImpInfoArray[j], &rmemHandle);
            if (ret != 0) {
                errInfo->errInfo.errIndex = i;
                errInfo->errInfo.errCode = ret;
                errInfo->resType = 1;
                return -1;
            }
        }

        for (unsigned int k = 0; k < rmaConnInfoArray[i].jettyImpNum; k++) {
            void* remQpHandle = nullptr;
            int ret = RaCtxQpImport(
                rmaConnInfoArray[i].rmaWrap, &rmaConnInfoArray[i].jettyImportInfoArray[k], &remQpHandle);
            if (ret != 0) {
                errInfo->errInfo.errIndex = i;
                errInfo->errInfo.errCode = ret;
                errInfo->resType = 0;
                return -1;
            }
        }
    }
    return 0;
}

int RaCtxChanCreate(void* ctxHandle, struct ChanInfoT* chanInfo, void** chanHandle)
{
    uint64_t raCtxId = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ctxHandle));
    sim::runtime::RaChan ch{};
    ch.ctx_handle = raCtxId;
    ch.id = 0;
    auto inserted = sim::runtime::Db::Add<sim::runtime::RaChan>(ch);
    if (!inserted.ok() || !inserted.value.has_value()) {
        return -1;
    }
    auto id = inserted.value->value;
    *(chanHandle) = reinterpret_cast<void*>(static_cast<uintptr_t>(id));

    HCCL_VM_WARN("RaChan {:d} add RaChan id:{:d}", raCtxId, id);
    return 0;
}

int RaCtxChanDestroy(void* ctxHandle, void* chanHandle)
{
    uint64_t id = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ctxHandle));
    HCCL_VM_INFO("soft delete chan id {:d}, kept for checker use", id);
    return 0;
}

int RaCtxQpDestroy(void* qpHandle)
{
    if (qpHandle == nullptr) {
        HCCL_VM_ERROR("qpHandle is null");
        return -1;
    }

    uint64_t id = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(qpHandle));
    auto jty = sim::runtime::Db::GetById<sim::runtime::RaJetty>(id);
    if (!jty.ok()) {
        HCCL_VM_ERROR("Ra Jetty {:d} not found", id);
        return -1;
    }

    if (jty.value->sqBufType == 1) {
        void* sqBuf = reinterpret_cast<void*>(static_cast<uintptr_t>(jty.value->sqBuffer));
        // WQE 缓冲区由 HCCP 模拟层分配, 使用对应释放接口回收, 避免走 ACL 内存释放路径.
        FreeWqeBuff(sqBuf);
    }

    // 与创建侧严格对应：仅 AICPU(mode3) 实际分配了 [5312,9407] 硬件编号的行才计入过
    // ResourceLimitManager 的 ub_jetty 存活计数，软删时据编号区间回减；未走 AICPU 编号池的行不在此回减。
    if (HcclSim::IsAicpuJettyHwIdInRange(jty.value->jetty_id)) {
        HCCL_VM_RELEASE_UB_JETTY(jty.value->device_id);
    }
    HCCL_VM_STAT_JETTY_FREE(jty.value->device_id);
    HCCL_VM_DEBUG("soft delete jetty id {:d}, kept for checker use", id);
    return 0;
}

int RaCtxTokenIdFree(void* ctxHandle, void* tokenIdHandle)
{
    if (ctxHandle == nullptr || tokenIdHandle == nullptr) {
        HCCL_VM_ERROR("invalid params, ctxHandle: {}, tokenIdHandle: {}", ctxHandle, tokenIdHandle);
        return -1;
    }
    uint64_t id = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(tokenIdHandle));
    HCCL_VM_DEBUG("soft delete token id {:d}, kept for checker use", id);
    return 0;
}

int RaCtxLmemRegister(void* ctxHandle, struct MrRegInfoT* lmemInfo, void** lmemHandle)
{
    if (ctxHandle == nullptr || lmemInfo == nullptr || lmemHandle == nullptr) {
        HCCL_VM_ERROR(
            "invalid params, ctxHandle: {}, lmemInfo: {}, lmemHandle: {}", ctxHandle, (void*)lmemInfo,
            (void*)lmemHandle);
        return -1;
    }
    const uint64_t ctxId = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ctxHandle));
    sim::runtime::RaLmem memInfo{};
    memInfo.ctx_handle = ctxId;
    memInfo.addr = lmemInfo->in.mem.addr;
    memInfo.size = lmemInfo->in.mem.size;
    uint64_t token = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(lmemInfo->in.ub.tokenIdHandle));
    auto tokenInfo = sim::runtime::Db::GetById<sim::runtime::RaTokenId>(token);
    if (!tokenInfo.ok()) {
        HCCL_VM_ERROR("tokenHandle {:d} not found", token);
        return -1;
    }
    // 所属 RaContext 必须存在（缺失即明确失败，不写不完整行）；endpoint_id
    // 快照保存在本行，Import 免按远端 ctx_handle 二次查询 RaContext。
    auto raCtxInfo = sim::runtime::Db::GetById<sim::runtime::RaContext>(ctxId);
    if (!raCtxInfo.ok()) {
        HCCL_VM_ERROR("RaContext {:d} not found", ctxId);
        return -1;
    }
    memInfo.endpoint_id = raCtxInfo.value->endpoint_id;
    memInfo.token_id = tokenInfo.value->token_id;
    memInfo.mem_key = (token << 32) | (rand() & 0xFFFFFFFF);
    memInfo.id = 0;
    auto inserted = sim::runtime::Db::Add<sim::runtime::RaLmem>(memInfo);
    if (!inserted.ok() || !inserted.value.has_value()) {
        return -1;
    }
    auto id = inserted.value->value;
    *reinterpret_cast<uint64_t*>(lmemInfo->out.key.value) = id;
    lmemInfo->out.key.size = sizeof(uint64_t);
    lmemInfo->out.ub.tokenId = memInfo.token_id;
    lmemInfo->out.ub.targetSegHandle = id;

    *lmemHandle = reinterpret_cast<void*>(static_cast<uintptr_t>(id));
    return 0;
}

int RaCtxLmemRegisterAsync(void* ctxHandle, struct MrRegInfoT* lmemInfo, void** lmemHandle, void** reqHandle)
{
    HCCL_VM_ERROR("not support");
    return -1;
}

int RaGetTpInfoListAsync(
    void* ctxHandle, struct GetTpCfg* cfg, struct HccpTpInfo infoList[], unsigned int* num, void** reqHandle)
{
    if (!HcclSim::IsHixlCtpEnabled()) {
        (void)ctxHandle;
        (void)cfg;
        *reqHandle = hccp_async_req::Register(0, hccp_async_req::OP_TP_INFO_LIST);
        if (*reqHandle == nullptr) {
            return -1;
        }
        *num = 1;
        infoList[0].tpHandle = 0x12345678;
        return 0;
    }

    if (reqHandle == nullptr) {
        return -1;
    }
    *reqHandle = nullptr;
    if (ctxHandle == nullptr || cfg == nullptr || infoList == nullptr || num == nullptr || *num == 0U) {
        return -1;
    }
    if (!cfg->flag.bs.ctp || cfg->flag.bs.rtp || cfg->flag.bs.uboe || cfg->flag.bs.utp) {
        return -1;
    }
    const uint64_t ctxId = reinterpret_cast<uintptr_t>(ctxHandle);
    auto context = sim::runtime::Db::GetById<sim::runtime::RaContext>(ctxId);
    sim::runtime::EndPoint local{};
    sim::runtime::EndPoint peer{};
    Eid localEid{};
    Eid peerEid{};
    std::memcpy(localEid.raw, cfg->localEid.raw, sizeof(localEid.raw));
    std::memcpy(peerEid.raw, cfg->peerEid.raw, sizeof(peerEid.raw));
    if (!context.ok() || sim::runtime::GetEndPointByEidOrIpV4(IpAddress(localEid), local) != ACL_SUCCESS
        || sim::runtime::GetEndPointByEidOrIpV4(IpAddress(peerEid), peer) != ACL_SUCCESS
        || context->endpoint_id != local.id || local.is_uboe || peer.is_uboe) {
        return -1;
    }
    sim::runtime::RaTp tp{};
    tp.ctx_handle = ctxId;
    tp.local_endpoint_id = local.id;
    tp.remote_endpoint_id = peer.id;
    tp.protocol = HcclSim::HIXL_CTP_PROTOCOL;
    tp.tp_type = 1U;
    tp.status = 1U;
    tp.sl_bitmap = 0xeU;
    auto inserted = sim::runtime::Db::Add<sim::runtime::RaTp>(tp);
    if (!inserted.ok() || !inserted.value.has_value()) {
        return -1;
    }
    *reqHandle = hccp_async_req::Register(0, hccp_async_req::OP_TP_INFO_LIST);
    if (*reqHandle == nullptr) {
        (void)sim::runtime::Db::Delete<sim::runtime::RaTp>(
            HcclSim::Storage::Eq(&sim::runtime::RaTp::id, inserted.value->value));
        return -1;
    }
    *num = 1;
    infoList[0] = {};
    infoList[0].tpHandle = inserted.value->value;
    HCCL_VM_INFO(
        "TP query ctx={:d} handle={:d} protocol={:d} localEndpoint={:d} peerEndpoint={:d}", ctxId, infoList[0].tpHandle,
        tp.protocol, local.id, peer.id);
    return 0;
}

int RaGetEidByIpAsync(void* ctxHandle, struct IpInfo ip[], union HccpEid eid[], unsigned int* num, void** reqHandle)
{
    HCCL_VM_ERROR("not support");
    return -1;
}

int RaGetTpAttrAsync(void* ctxHandle, uint64_t tpHandle, uint32_t* attrBitmap, struct TpAttr* attr, void** reqHandle)
{
    if (!HcclSim::IsHixlCtpEnabled()) {
        (void)ctxHandle;
        (void)tpHandle;
        (void)attrBitmap;
        *reqHandle = hccp_async_req::Register(0, hccp_async_req::OP_TP_ATTR_GET);
        if (*reqHandle == nullptr) {
            return -1;
        }
        attr->slBitmap = 0xe;
        return 0;
    }

    if (reqHandle == nullptr) {
        return -1;
    }
    *reqHandle = nullptr;
    auto tp = sim::runtime::Db::GetById<sim::runtime::RaTp>(tpHandle);
    if (attr == nullptr || attrBitmap == nullptr || !tp.ok() || tp->status != 1U
        || tp->ctx_handle != reinterpret_cast<uintptr_t>(ctxHandle)) {
        return -1;
    }
    *reqHandle = hccp_async_req::Register(0, hccp_async_req::OP_TP_ATTR_GET);
    if (*reqHandle == nullptr) {
        return -1;
    }
    attr->slBitmap = tp->sl_bitmap;
    return 0;
}

int RaCtxQpQueryBatch(void* qpHandle[], struct JettyAttr attr[], unsigned int* num)
{
    HCCL_VM_ERROR("not support");
    return -1;
}

int RaCtxQpUnbind(void* qpHandle)
{
    if (qpHandle == nullptr) {
        HCCL_VM_ERROR("qpHandle is null");
        return -1;
    }

    uint64_t jtyId = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(qpHandle));
    auto jtyOpt = sim::runtime::Db::GetById<sim::runtime::RaJetty>(jtyId);
    if (!jtyOpt.ok()) {
        HCCL_VM_WARN("QP {:d} not found", jtyId);
        return 0;
    }

    auto update = sim::runtime::Db::Update<sim::runtime::RaJetty>(
        HcclSim::Storage::Eq(&sim::runtime::RaJetty::id, jtyId),
        HcclSim::Storage::Set(&sim::runtime::RaJetty::peer_jetty_handle, 0),
        HcclSim::Storage::Set(&sim::runtime::RaJetty::state, 0));
    if (!update.ok()) {
        return -1;
    }

    HCCL_VM_INFO("unbind QP {:d}, reset to RESET state", jtyId);
    return 0;
}

int RaBatchSendWr(
    void* qpHandle, struct SendWrData wrList[], struct SendWrResp opResp[], unsigned int num, unsigned int* completeNum)
{
    HCCL_VM_ERROR("not support");
    return -1;
}

int RaCtxCqCreate(void* ctxHandle, struct CqInfoT* info, void** cqHandle)
{
    *cqHandle = reinterpret_cast<void*>(static_cast<uintptr_t>(0xabcdU));
    return 0;
}

int RaCtxCqDestroy(void* ctxHandle, void* cqHandle)
{
    HCCL_VM_DEBUG("is empty");
    return 0;
}

int ra_get_async_req_result(void* req_handle, int* req_result)
{
    if (req_handle == nullptr || req_result == nullptr) {
        HCCL_VM_ERROR("invalid params, req_handle: {}, req_result: {}", req_handle, (void*)req_result);
        return -1;
    }

    *req_result = 1;
    HCCL_VM_INFO("req_handle:{:x} result:completed", static_cast<uint64_t>(reinterpret_cast<uintptr_t>(req_handle)));
    return 0;
}

int ra_get_qp_context(void* qpHandle, void** qp, void** sendCq, void** recvCq)
{
    HCCL_VM_DEBUG("is empty");
    return 0;
}

int ra_get_tsqp_depth(void* rdev_handle, unsigned int* temp_depth, unsigned int* qp_num)
{
    *temp_depth = 1;
    *qp_num = 1;
    return 0;
}

int ra_set_tsqp_depth(void* rdev_handle, unsigned int temp_depth, unsigned int* qp_num)
{
    HCCL_VM_DEBUG("is empty");
    return 0;
}

int ra_get_notify_mr_info(void* handle, struct mr_info* mrInfo)
{
    HCCL_VM_DEBUG("is empty");
    return 0;
}

int ra_send_wrlist_ext(
    void* qp_handle, struct send_wrlist_data_ext wr[], struct send_wr_rsp op_rsp[], unsigned int send_num,
    unsigned int* complete_num)
{
    HCCL_VM_DEBUG("is empty");
    return 0;
}

int ra_register_mr(const void* handle, struct mr_info* mrInfo, void** mrHandle)
{
    *mrHandle = reinterpret_cast<void*>(static_cast<uintptr_t>(0xabcdU));
    return ((handle == nullptr) || (mrInfo == nullptr)) ? -1 : 0;
}

int ra_deregister_mr(const void* handle, void* mrHandle)
{
    return ((handle == nullptr) || (mrHandle == nullptr)) ? -1 : 0;
}

int ra_is_first_used(int ins_id)
{
    HCCL_VM_DEBUG("is empty");
    return 0;
}

int ra_epoll_ctl_add(const void* fd_handle, RaEpollEvent event)
{
    HCCL_VM_DEBUG("is empty");
    return 0;
}

int ra_epoll_ctl_mod(const void* fd_handle, RaEpollEvent event)
{
    HCCL_VM_DEBUG("is empty");
    return 0;
}

int ra_epoll_ctl_del(const void* fd_handle)
{
    HCCL_VM_DEBUG("is empty");
    return 0;
}

int RaCtxQpCreateAsync(
    void* ctxHandle, struct QpCreateAttr* attr, struct QpCreateInfo* info, void** qpHandle, void** reqHandle)
{
    if (ctxHandle == nullptr || attr == nullptr || qpHandle == nullptr || reqHandle == nullptr) {
        HCCL_VM_ERROR(
            "invalid params, ctxHandle: {}, attr: {}, qpHandle: {}, reqHandle: {}", ctxHandle, (void*)attr,
            (void*)qpHandle, (void*)reqHandle);
        return -1;
    }

    int ret = RaCtxQpCreate(ctxHandle, attr, info, qpHandle);
    if (ret != 0) {
        HCCL_VM_ERROR("RaCtxQpCreate failed");
        return ret;
    }

    *reqHandle = hccp_async_req::Register(0, hccp_async_req::OP_QP_CREATE);
    if (*reqHandle == nullptr) {
        return -1;
    }
    HCCL_VM_INFO(
        "ctx {:d} async create QP {:d}, reqHandle:{:x}, jettyId:{:d}, jettyyMode:{:d}",
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ctxHandle)),
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(*qpHandle)),
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(*reqHandle)), attr->ub.jettyId,
        static_cast<uint32_t>(attr->ub.mode));

    return 0;
}

int RaSetTpAttrAsync(void* ctxHandle, uint64_t tpHandle, uint32_t attrBitmap, struct TpAttr* attr, void** reqHandle)
{
    if (!HcclSim::IsHixlCtpEnabled()) {
        (void)ctxHandle;
        (void)tpHandle;
        (void)attrBitmap;
        (void)attr;
        *reqHandle = hccp_async_req::Register(0, hccp_async_req::OP_TP_ATTR_SET);
        if (*reqHandle == nullptr) {
            return -1;
        }
        return 0;
    }

    if (reqHandle == nullptr) {
        return -1;
    }
    *reqHandle = nullptr;
    auto tp = sim::runtime::Db::GetById<sim::runtime::RaTp>(tpHandle);
    if (attr == nullptr || !tp.ok() || tp->status != 1U || tp->ctx_handle != reinterpret_cast<uintptr_t>(ctxHandle)) {
        return -1;
    }
    (void)attrBitmap;
    *reqHandle = hccp_async_req::Register(0, hccp_async_req::OP_TP_ATTR_SET);
    if (*reqHandle == nullptr) {
        return -1;
    }
    return 0;
}

int RaCtxGetAuxInfo(void* ctxHandle, struct HccpAuxInfoIn* in, struct HccpAuxInfoOut* out)
{
    HCCL_VM_ERROR("Not support yet");
    return -1;
}

int RaCtxGetCrErrInfoList(void* ctxHandle, struct CrErrInfo* infoList, unsigned int* num)
{
    HCCL_VM_ERROR("Not support yet");
    return -1;
}

TraStatus AtraceSubmit(TraHandle handle, const void* buffer, uint32_t bufSize)
{
    if (handle == 0) {
        return 0;
    } else if (handle == 1) {
        HCCL_VM_ERROR("invalid params, handle: {}", handle);
        return -1;
    }
    return 0;
}

rtError_t rtPointerGetAttributes(rtPointerAttributes_t* attributes, const void* ptr)
{
    HCCL_VM_DEBUG("is empty");
    return 0;
}

rtError_t rtStreamGetCqid(const rtStream_t stm, uint32_t* cqId, uint32_t* logicCqId)
{
    static uint32_t i = 0U;
    *logicCqId = i++;
    return 0;
}

int RaGetEidByIp(void* ctxHandle, struct IpInfo ip[], union HccpEid eid[], unsigned int* num)
{
    if (ctxHandle == nullptr || ip == nullptr || eid == nullptr || num == nullptr) {
        HCCL_VM_ERROR(
            "invalid params, ctxHandle: {:p}, ip: {:p}, eid: {:p}, num: {}", ctxHandle, (void*)ip, (void*)eid,
            (void*)num);
        return -1;
    }

    if (*num == 0 || *num > HCCP_EID_IP_QUERY_MAX_NUM) {
        HCCL_VM_ERROR("num({}) must be in range [1, {}]", *num, HCCP_EID_IP_QUERY_MAX_NUM);
        return -1;
    }

    for (uint32_t i = 0; i < *num; i++) {
        BinaryAddr ipAddr;
        ipAddr.addr = ip[i].ip.addr;
        ipAddr.addr6 = ip[i].ip.addr6;

        IpAddress addr(ipAddr, ip[i].family);
        auto simEid = addr.GetEid();
        for (uint32_t j = 0; j < URMA_EID_LEN; j++) {
            eid[i].raw[j] = simEid.raw[j];
        }
    }

    return 0;
}

int RaGetIpByEid(void* ctxHandle, union HccpEid eid[], struct IpInfo ip[], unsigned int* num)
{
    if (ctxHandle == nullptr || ip == nullptr || eid == nullptr || num == nullptr) {
        HCCL_VM_ERROR(
            "invalid params, ctxHandle: {:p}, ip: {:p}, eid: {:p}, num: {}", ctxHandle, (void*)ip, (void*)eid,
            (void*)num);
        return -1;
    }

    if (*num == 0 || *num > HCCP_EID_IP_QUERY_MAX_NUM) {
        HCCL_VM_ERROR("num({}) must be in range [1, {}]", *num, HCCP_EID_IP_QUERY_MAX_NUM);
        return -1;
    }

    for (uint32_t i = 0; i < *num; i++) {
        Eid simEid;
        for (uint32_t j = 0; j < URMA_EID_LEN; j++) {
            simEid.raw[j] = eid[i].raw[j];
        }
        auto ipAddr = IpAddress(simEid);
        auto ipInfo = ipAddr.GetBinaryAddress();
        ip[i].ip.addr = ipInfo.addr;
        ip[i].ip.addr6 = ipInfo.addr6;
        ip[i].family = ipAddr.GetFamily();
    }

    return 0;
}

int RaGetIpByEidAsync(void* ctxHandle, union HccpEid eid[], struct IpInfo ip[], unsigned int* num, void** reqHandle)
{
    HCCL_VM_WARN("enter");
    if (reqHandle == nullptr) {
        HCCL_VM_ERROR("invalid params, reqHandle: {:p}", (void*)reqHandle);
        return -1;
    }
    return RaGetIpByEid(ctxHandle, eid, ip, num);
}

int RaGetLbMax(void* rdevHandle, int* lbMax)
{
    (void)rdevHandle;
    if (lbMax != nullptr) {
        *lbMax = 0;
    }
    HCCL_VM_INFO("stub: return lbMax=0");
    return 0;
}

int RaRdevGetAttr(void* rdevHandle, struct RdevAttr* attr)
{
    (void)rdevHandle;
    if (attr == nullptr) {
        HCCL_VM_ERROR("stub: attr is null");
        return -1;
    }
    attr->status = PORT_STATUS_ACTIVE;
    // RoCE 下 maxReadSize/maxWriteSize/maxMsgSize 为 union，读写共用同一单次传输上限
    attr->maxMsgSize = 256U * 1024U * 1024U;
    attr->maxQpWr = 32768U;
    attr->maxCqe = 65535U;
    SetRdevAttrInlineReduceCap(*attr);
    HCCL_VM_INFO("stub: return maxMsgSize={}", attr->maxMsgSize);
    return 0;
}

int RaBatchRmaResPrepare(struct RmaResInfo rmaResInfoArray[], unsigned int num, struct RmaResErrorInfo* errInfo)
{
    if (rmaResInfoArray == nullptr || errInfo == nullptr) {
        HCCL_VM_ERROR("invalid params, rmaResInfoArray: {:p}, errInfo: {:p}", (void*)rmaResInfoArray, (void*)errInfo);
        return -1;
    }

    for (unsigned int i = 0; i < num; i++) {
        void* rmaWrap = rmaResInfoArray[i].rmaWrap;
        // 1. JFC资源创建
        struct JettyRelatedResInfo& jettyRelated = rmaResInfoArray[i].jettyRelatedResInfo;
        for (unsigned int j = 0; j < jettyRelated.jfcNum; j++) {
            void* cqHandle = nullptr;
            int ret = RaCtxCqCreate(rmaWrap, &jettyRelated.jfcResInfoArray[j], &cqHandle);
            if (ret != 0) {
                errInfo->resType = 1;
                errInfo->errInfo.errIndex = i;
                errInfo->errInfo.errCode = ret;
                return -1;
            }
        }
        // 2. Jetty资源创建
        for (unsigned int k = 0; k < jettyRelated.jettyNum; k++) {
            void* qpHandle = nullptr;
            int ret = RaCtxQpCreate(
                rmaWrap, &jettyRelated.jettyResInfoArray[k].in, &jettyRelated.jettyResInfoArray[k].out, &qpHandle);
            if (ret != 0) {
                errInfo->resType = 1;
                errInfo->errInfo.errIndex = i;
                errInfo->errInfo.errCode = ret;
                return -1;
            }
        }

        // 3. TP资源处理：GetTpInfoList → GetTpAttr → SetTpAttr
        struct TpResInfo& tpRes = rmaResInfoArray[i].tpResInfo;
        unsigned int tpNum = 1;
        struct HccpTpInfo tpInfoList[1];
        void* reqHandle = nullptr;
        int ret = RaGetTpInfoListAsync(rmaWrap, &tpRes.cfg, tpInfoList, &tpNum, &reqHandle);
        if (ret != 0) {
            errInfo->resType = 2;
            errInfo->errInfo.errIndex = i;
            errInfo->errInfo.errCode = ret;
            return -1;
        }

        if (tpNum > 0) {
            tpRes.tpInfo = tpInfoList[0];
            // GetTpAttr
            if (tpRes.getAttrBitmap != 0) {
                uint32_t bitmap = tpRes.getAttrBitmap;
                ret = RaGetTpAttrAsync(rmaWrap, tpRes.tpInfo.tpHandle, &bitmap, &tpRes.attr, &reqHandle);
                if (ret != 0) {
                    errInfo->resType = 2;
                    errInfo->errInfo.errIndex = i;
                    errInfo->errInfo.errCode = ret;
                    return -1;
                }
            }

            // SetTpAttr
            if (tpRes.setAttrBitmap != 0) {
                ret = RaSetTpAttrAsync(rmaWrap, tpRes.tpInfo.tpHandle, tpRes.setAttrBitmap, &tpRes.attr, &reqHandle);
                if (ret != 0) {
                    errInfo->resType = 2;
                    errInfo->errInfo.errIndex = i;
                    errInfo->errInfo.errCode = ret;
                    return -1;
                }
            }
        }

        // 4. Segment/MR资源注册
        struct SegmentResInfo& segRes = rmaResInfoArray[i].segResInfo;
        for (unsigned int m = 0; m < segRes.num; m++) {
            void* lmemHandle = nullptr;
            ret = RaCtxLmemRegister(rmaWrap, &segRes.regInfoArray[m], &lmemHandle);
            if (ret != 0) {
                errInfo->resType = 3;
                errInfo->errInfo.errIndex = i;
                errInfo->errInfo.errCode = ret;
                return -1;
            }
        }
    }
    return 0;
}

int RaBatchRmaResRelease(
    void* rmaWrapArray[], unsigned int num, struct RmaResErrorInfo errInfoArray[], unsigned int* errNum)
{
    if (rmaWrapArray == nullptr || errInfoArray == nullptr || errNum == nullptr) {
        HCCL_VM_ERROR(
            "invalid params, rmaWrapArray: {:p}, errInfoArray: {:p}, errNum: {:p}", (void*)rmaWrapArray,
            (void*)errInfoArray, (void*)errNum);
        return -1;
    }
    *errNum = 0;
    for (unsigned int i = 0; i < num; i++) {
        uint64_t ctxId = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(rmaWrapArray[i]));

        // 1. Release JFC/CQ resources
        auto jfcs = sim::runtime::Db::GetByPred<sim::runtime::RaJfc>(
            HcclSim::Storage::Eq(&sim::runtime::RaJfc::ctx_handle, ctxId));
        if (jfcs.ok() && jfcs.value.has_value()) {
            for (auto& j : *jfcs.value) {
                void* cqHandle = reinterpret_cast<void*>(static_cast<uintptr_t>(j.id));
                int ret = RaCtxCqDestroy(rmaWrapArray[i], cqHandle);
                if (ret != 0) {
                    errInfoArray[*errNum].errInfo.errIndex = i;
                    errInfoArray[*errNum].errInfo.errCode = ret;
                    errInfoArray[*errNum].resType = 1; // JFC/CQ related
                    (*errNum)++;
                }
            }
        }

        // 2. Release Jetty resources
        auto jettys = sim::runtime::Db::GetByPred<sim::runtime::RaJetty>(
            HcclSim::Storage::Eq(&sim::runtime::RaJetty::ctx_handle, ctxId));
        if (jettys.ok() && jettys.value.has_value()) {
            for (auto& j : *jettys.value) {
                void* qpHandle = reinterpret_cast<void*>(static_cast<uintptr_t>(j.id));
                int ret = RaCtxQpDestroy(qpHandle);
                if (ret != 0) {
                    errInfoArray[*errNum].errInfo.errIndex = i;
                    errInfoArray[*errNum].errInfo.errCode = ret;
                    errInfoArray[*errNum].resType = 1; // Jetty related
                    (*errNum)++;
                }
            }
        }

        auto lmems = sim::runtime::Db::GetByPred<sim::runtime::RaLmem>(
            HcclSim::Storage::Eq(&sim::runtime::RaLmem::ctx_handle, ctxId));
        if (lmems.ok() && lmems.value.has_value()) {
            for (auto& m : *lmems.value) {
                void* lmemHandle = reinterpret_cast<void*>(static_cast<uintptr_t>(m.id));
                int ret = RaCtxLmemUnregister(rmaWrapArray[i], lmemHandle);
                if (ret != 0) {
                    errInfoArray[*errNum].errInfo.errIndex = i;
                    errInfoArray[*errNum].errInfo.errCode = ret;
                    errInfoArray[*errNum].resType = 3; // Segment related
                    (*errNum)++;
                }
            }
        }
    }
    return (*errNum > 0) ? -1 : 0;
}

#ifdef __cplusplus
}
#endif // __cplusplus
