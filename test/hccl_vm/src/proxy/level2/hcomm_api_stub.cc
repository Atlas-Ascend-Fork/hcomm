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
#define HCCL_VM_MODULE "HCOMM_STUB"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include "operation_data/operation_data_ops.h"
#include "hccl/hccl_types.h"
#include "hccl/hccl_channel.h"
#include "hcomm_primitives.h"
#include "hcomm/hcomm_res_defs.h"
#include "hcomm/hcomm_res.h"
#include "hccl_proxy_common.h"
#include "sim_log.h"
#include "store_sim_run_mode.h"
#include "runtime_state/db_sim_runner_common.h"
#include "ibv_dpu_stub.h"
#include "sim_common_defs.h"
#include "store_sim_store_pub.h"
#include "sim_capacity_limits.h"

namespace {
// HcclDfxOpInfoCompat 布局复刻 (hccl 仓 hccl_res_dl.h / CANN hccl_diag.h,
// CommAbiHeader 见 hcomm_res_defs.h): header(16B) + begin/endTime(16B) +
// 5×u32(20B) + pad(4B) + dataCount(8B) + root(4B) → algTag 偏移 68, 长 288
// (HCOMM_ALG_TAG_LENGTH), 其后 engine 偏移 356。
// 更靠后的字段与本桩无关, 不复刻。业务侧头文件漂移由 algTag 内容校验兜底
// (不匹配则跳过截取, 不影响转发)。
struct CommAbiHeaderReplica {
    uint32_t version;
    uint32_t magicWord;
    uint32_t size;
    uint32_t reserved;
};
struct HcclDfxOpInfoReplica {
    CommAbiHeaderReplica header;
    uint64_t beginTime;
    uint64_t endTime;
    uint32_t opMode;
    uint32_t opType;
    uint32_t reduceOp;
    uint32_t dataType;
    uint32_t outputType;
    uint64_t dataCount;
    uint32_t root;
    char algTag[288];
    CommEngine engine;
};
static_assert(
    offsetof(HcclDfxOpInfoReplica, algTag) == 68,
    "HcclDfxOpInfoCompat.algTag offset drifted from hccl_res_dl.h layout");
static_assert(
    offsetof(HcclDfxOpInfoReplica, engine) == 356,
    "HcclDfxOpInfoCompat.engine offset drifted from hccl_res_dl.h layout");

// algTag 格式 (hccl 仓 SetOpParamAlgTag/BuildCcuExtraTag):
//   "{opType_commName}_{algName}_{host|device}[_{dataType}[_{reduceOp}[_r{root}]]]"
//   图模式 CCU: "Graph_{algName}_{launchMode}..." (无 commName 段)
// 算法名本身不含下划线; 借 commId 参数定位前缀、launchMode 后缀校验结构,
// 过滤 op-begin 等不含算法名的注册 (如 "{opType}_{comm}_{dtype}_{count}")
bool ExtractAlgNameFromDfxTag(const char* tag, const char* commId, std::string& algName)
{
    if (tag == nullptr) {
        return false;
    }
    const std::string s(tag);
    if (s.empty() || s.size() >= 288) {
        return false;
    }
    size_t start = std::string::npos;
    if (s.rfind("Graph_", 0) == 0) {
        start = 6; // strlen("Graph_")
    } else {
        if (commId == nullptr || commId[0] == '\0') {
            return false;
        }
        const std::string pat = std::string("_") + commId + "_";
        const size_t p = s.find(pat);
        if (p == std::string::npos) {
            return false;
        }
        start = p + pat.size();
    }
    const size_t end = s.find('_', start);
    if (end == std::string::npos) {
        return false;
    }
    const std::string rest = s.substr(end + 1);
    // 后随 launchMode ("host"/"device"), 借此确认中间字段确为算法名
    if (rest.rfind("host", 0) != 0 && rest.rfind("device", 0) != 0) {
        return false;
    }
    algName = s.substr(start, end - start);
    return !algName.empty() && algName.size() <= 128;
}

/**
 * @brief DFX 上报的通信引擎（CommEngine）→ 模型展开模式（engine → opExpansionMode 映射）。
 *
 * 依据 hccl 侧 ConstructHcclDfxOpInfo（op_common.cc）：hcclDfxOpInfo.engine = param.engine，
 * 而 param.engine 由 SetCommEngine/ApplyOpExpansionMode 按**最终** opExecuteConfig 赋值
 * （含 CCU 资源不足退 SCHED、CCU/AIV 协商降级 AICPU、非法配置回退 AICPU_TS），
 * 因此本函数拿到的是"本算子真正用哪个引擎执行"，比环境变量请求值可靠。
 *
 * @param engine DFX 上报的通信引擎取值。
 * @return 对应的模型展开模式；返回 SIM_OP_EXPANSION_MODE_RESERVED 表示本次不刷新。
 */
uint8_t MapDfxEngineToExpansionMode(CommEngine engine)
{
    switch (static_cast<int>(engine)) {
        case COMM_ENGINE_CPU:
        case COMM_ENGINE_CPU_TS:
        case COMM_ENGINE_AICPU:
        case COMM_ENGINE_AICPU_TS:
            return static_cast<uint8_t>(sim::runtime::SimOpExpansionMode::SIM_OP_EXPANSION_MODE_AICPU);
        case COMM_ENGINE_AIV:
            return static_cast<uint8_t>(sim::runtime::SimOpExpansionMode::SIM_OP_EXPANSION_MODE_AIV);
        case COMM_ENGINE_CCU:
            return static_cast<uint8_t>(sim::runtime::SimOpExpansionMode::SIM_OP_EXPANSION_MODE_CCU);
        default:
            return static_cast<uint8_t>(sim::runtime::SimOpExpansionMode::SIM_OP_EXPANSION_MODE_RESERVED);
    }
}

/**
 * @brief 直接读环境变量 HCCL_OP_EXPANSION_MODE，解析为模型展开模式。
 * @return 对应的模型展开模式；无法识别返回 SIM_OP_EXPANSION_MODE_RESERVED。
 */
int CurrentExpansionModeFromEnv()
{
    const char* env = std::getenv("HCCL_OP_EXPANSION_MODE");
    if (env == nullptr) {
        return static_cast<int>(sim::runtime::SimOpExpansionMode::SIM_OP_EXPANSION_MODE_RESERVED);
    }
    const std::string mode(env);
    if (mode == "AI_CPU") {
        return static_cast<int>(sim::runtime::SimOpExpansionMode::SIM_OP_EXPANSION_MODE_AICPU);
    }
    if (mode == "AIV") {
        return static_cast<int>(sim::runtime::SimOpExpansionMode::SIM_OP_EXPANSION_MODE_AIV);
    }
    if (mode == "CCU_MS" || mode == "CCU_SCHED") {
        return static_cast<int>(sim::runtime::SimOpExpansionMode::SIM_OP_EXPANSION_MODE_CCU);
    }
    return static_cast<int>(sim::runtime::SimOpExpansionMode::SIM_OP_EXPANSION_MODE_RESERVED);
}

/**
 * @brief 展开模式的日志名（仅用于 DFX 刷新时的"模式切换"日志）。
 * @param mode 展开模式取值。
 * @return 可读名称。
 */
const char* ExpansionModeName(int mode)
{
    switch (mode) {
        case sim::runtime::SimOpExpansionMode::SIM_OP_EXPANSION_MODE_CCU:
            return "CCU";
        case sim::runtime::SimOpExpansionMode::SIM_OP_EXPANSION_MODE_AICPU:
            return "AICPU";
        case sim::runtime::SimOpExpansionMode::SIM_OP_EXPANSION_MODE_AIV:
            return "AIV";
        default:
            return "RESERVED";
    }
}
} // namespace

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief 按通信域 ID 注册算子级 DFX 信息 (劫持: algTag 截取 + 转发)。
 *
 * 业务侧 (hccl 仓 op_common.cc) 在算法选择完成后逐算子调用本接口, 入参
 * HcclDfxOpInfoCompat.algTag 携带所选算法名。Level=2 模式 (默认) 仅挂
 * level0+level2, level1 的 dfx_stub 不在进程内; 本桩以 level2 (LD_PRELOAD)
 * 强符号抢占解析 (先于业务经 python 插件链加载的 libhcomm.so), 截取
 * algTag 中的算法名回填 opDetails.algorithmName 后转发真实实现:
 *   1. 解析 algTag 得算法名 + 读 engine 得展开模式，一次 UPDATE 回填同一行.
 *   2. DlsymRealWithFallback (RTLD_NEXT + libhcomm.so SONAME 回退) 转发,
 *      返回值透传, 保持原有调用流程与语义
 * Level=1 模式下 level1 的 dfx_stub 先于本桩参与解析, 本桩被遮蔽 (行为
 * 同旧版), 截取退回日志路径兜底。
 */
HcclResult HcclDfxRegOpInfoByCommId(char* commId, void* hcclDfxOpInfo)
{
    // 防自调回环: 转发目标解析异常时重入会在此被打断, 避免无限递归
    static thread_local bool inCall = false;
    if (inCall) {
        HCCL_VM_ERROR("re-entered (self-recursion detected), abort.");
        return HCCL_E_INTERNAL;
    }
    inCall = true;

    if (commId == nullptr) {
        inCall = false;
        HCCL_VM_ERROR("commId is nullptr");
        return HCCL_E_PTR;
    }

    // 仅截取呈现信息, 不改变任何调用语义; 结构/内容校验不过则静默跳过
    if (hcclDfxOpInfo != nullptr) {
        const auto* info = static_cast<const HcclDfxOpInfoReplica*>(hcclDfxOpInfo);
        std::string algName;
        (void)ExtractAlgNameFromDfxTag(info->algTag, commId, algName);
        if (algName.empty()) {
            algName = info->algTag;
        }

        // 展开模式刷新：DFX 在算子入口之后、任务下发之前上报，engine 是本算子最终引擎
        // （含 CCU_MS 退 SCHED、CCU/AIV 降 AICPU），据此覆盖算子入口按 env 写的请求值。
        const uint8_t expansionMode = MapDfxEngineToExpansionMode(info->engine);
        const int reserved = static_cast<int>(sim::runtime::SimOpExpansionMode::SIM_OP_EXPANSION_MODE_RESERVED);

        // engine 映射不到模型档位属异常，报错并跳过本次回填。
        if (algName.empty()) {
            HCCL_VM_ERROR("algTag is empty, skip opDetail update, commId={}", commId);
        } else if (static_cast<int>(expansionMode) == reserved) {
            HCCL_VM_ERROR(
                "unmappable dfx engine[{}], skip opDetail update, commId={}, algName={}",
                static_cast<int32_t>(info->engine), commId, algName);
        } else {
            // "是否发生切换"直接读环境变量判断（env 是算子入口写下的请求值），不回查 DB
            const int envMode = CurrentExpansionModeFromEnv();
            if (envMode != reserved && envMode != static_cast<int>(expansionMode)) {
                HCCL_VM_INFO(
                    "Switch the expansion mode[{} -> {}] by dfx engine.", ExpansionModeName(envMode),
                    ExpansionModeName(expansionMode));
            }
            (void)sim::operation::UpdateOpDetailAlgNameAndExpansionMode(algName, expansionMode);
        }
        HCCL_VM_INFO(
            "commId={}, algTag algName={} captured, engine={}, expansionMode={}", commId, algName,
            static_cast<int32_t>(info->engine), ExpansionModeName(expansionMode));
    }

    // 转发真实 libhcomm 实现
    using RealFunc = HcclResult (*)(char*, void*);
    const auto realFn = reinterpret_cast<RealFunc>(sim::DlsymRealWithFallback(__func__, "libhcomm.so"));
    if (realFn == nullptr) {
        inCall = false;
        HCCL_VM_ERROR("real libhcomm impl not found, skip forward (dfx info dropped)");
        return HCCL_SUCCESS;
    }
    // 解析结果须来自真实库而非 proxy 桩 (防符号插入回环)
    Dl_info resolvedInfo{};
    if (dladdr(reinterpret_cast<void*>(realFn), &resolvedInfo) == 0 || resolvedInfo.dli_fname == nullptr
        || std::string(resolvedInfo.dli_fname).find("libhccl_proxy") != std::string::npos) {
        inCall = false;
        HCCL_VM_ERROR(
            "realFn comes from a proxy stub ({}), abort to avoid self-call.",
            (resolvedInfo.dli_fname != nullptr) ? resolvedInfo.dli_fname : "unknown");
        return HCCL_E_INTERNAL;
    }

    inCall = false;
    return realFn(commId, hcclDfxOpInfo);
}

// 评估模式+HostDPU侧专用劫持: 记录(channel, idx)供ibv层建立槽位映射，正常模式纯转发
int32_t HcommChannelNotifyRecordOnThread(ThreadHandle thread, ChannelHandle channel, uint32_t remoteNotifyIdx)
{
    using RealFunc = int32_t (*)(ThreadHandle, ChannelHandle, uint32_t);
    const auto realFn = reinterpret_cast<RealFunc>(sim::DlsymRealWithFallback(__func__, "libccl_dpu.so"));
    if (realFn == nullptr) {
        HCCL_VM_ERROR("dlsym failed");
        return 1; // HCCL_E_PARA
    }
    if (!sim::IsEstimateMode()) {
        return realFn(thread, channel, remoteNotifyIdx);
    }
    HCCL_VM_INFO("prim: record ch={:x} idx={}", channel, remoteNotifyIdx);
    DpuSetNotifyRecordContext(channel, remoteNotifyIdx);
    int32_t ret = realFn(thread, channel, remoteNotifyIdx);
    DpuClearNotifyContext();
    return ret;
}

int32_t HcommWriteWithNotifyOnThread(
    ThreadHandle thread, ChannelHandle channel, void* dst, const void* src, uint64_t len, uint32_t remoteNotifyIdx)
{
    using RealFunc = int32_t (*)(ThreadHandle, ChannelHandle, void*, const void*, uint64_t, uint32_t);
    const auto realFn = reinterpret_cast<RealFunc>(sim::DlsymRealWithFallback(__func__, "libhcomm.so"));
    if (realFn == nullptr) {
        HCCL_VM_ERROR("dlsym failed");
        return 1;
    }
    if (!sim::IsEstimateMode()) {
        return realFn(thread, channel, dst, src, len, remoteNotifyIdx);
    }
    DpuSetNotifyRecordContext(channel, remoteNotifyIdx);
    int32_t ret = realFn(thread, channel, dst, src, len, remoteNotifyIdx);
    DpuClearNotifyContext();
    return ret;
}

int32_t HcommWriteWithNotifyNbiOnThread(
    ThreadHandle thread, ChannelHandle channel, void* dst, const void* src, uint64_t len, uint32_t remoteNotifyIdx)
{
    using RealFunc = int32_t (*)(ThreadHandle, ChannelHandle, void*, const void*, uint64_t, uint32_t);
    const auto realFn = reinterpret_cast<RealFunc>(sim::DlsymRealWithFallback(__func__, "libhcomm.so"));
    if (realFn == nullptr) {
        HCCL_VM_ERROR("dlsym failed");
        return 1;
    }
    if (!sim::IsEstimateMode()) {
        return realFn(thread, channel, dst, src, len, remoteNotifyIdx);
    }
    DpuSetNotifyRecordContext(channel, remoteNotifyIdx);
    int32_t ret = realFn(thread, channel, dst, src, len, remoteNotifyIdx);
    DpuClearNotifyContext();
    return ret;
}

int32_t
HcommChannelNotifyWaitOnThread(ThreadHandle thread, ChannelHandle channel, uint32_t localNotifyIdx, uint32_t timeOut)
{
    using RealFunc = int32_t (*)(ThreadHandle, ChannelHandle, uint32_t, uint32_t);
    const auto realFn = reinterpret_cast<RealFunc>(sim::DlsymRealWithFallback(__func__, "libccl_dpu.so"));
    if (realFn == nullptr) {
        HCCL_VM_ERROR("dlsym failed");
        return 1;
    }
    if (!sim::IsEstimateMode()) {
        return realFn(thread, channel, localNotifyIdx, timeOut);
    }
    HCCL_VM_INFO("prim: wait ch={:x} idx={}", channel, localNotifyIdx);
    DpuSetNotifyWaitContext(channel, localNotifyIdx);
    int32_t ret = realFn(thread, channel, localNotifyIdx, timeOut);
    DpuClearNotifyContext();
    return ret;
}

int32_t
HcommChannelNotifyWaitOnThreadWithDefaultTimeout(ThreadHandle thread, ChannelHandle channel, uint32_t localNotifyIdx)
{
    using RealFunc = int32_t (*)(ThreadHandle, ChannelHandle, uint32_t);
    const auto realFn = reinterpret_cast<RealFunc>(sim::DlsymRealWithFallback(__func__, "libhcomm.so"));
    if (realFn == nullptr) {
        HCCL_VM_ERROR("dlsym failed");
        return 1;
    }
    if (!sim::IsEstimateMode()) {
        return realFn(thread, channel, localNotifyIdx);
    }
    HCCL_VM_INFO("prim: wait ch={:x} idx={}", channel, localNotifyIdx);
    DpuSetNotifyWaitContext(channel, localNotifyIdx);
    int32_t ret = realFn(thread, channel, localNotifyIdx);
    DpuClearNotifyContext();
    return ret;
}

// HcommEndpointCreate 拦截: 记录本线程 endpoint 协议后纯转发真身(不改变建链行为)。
// 目的: 真机 RsUbCtxInit 经 urma_get_device_by_eid(eid, URMA_TRANSPORT_UB) 按协议能力
// 选设备——UBOE 端口(is_uboe)不能承载 UB_RTP/UB_CTP 的 UB ctx, 真机返回 NULL/ENODEV。
// 工具南向 RaCtxInit 桩原先仅按 EID/IP 查表(无协议能力校验), 会让 UB_RTP-on-UBOE 误成功;
// 此处捕获协议后由 RaCtxInit 补校验。level1 模式下 level1 桩在 LD_PRELOAD 中先于 level2,
// HcommEndpointCreate 符号由 level1 接管, 本桩不生效, 不影响北向劫持流程。
HcommResult HcommEndpointCreate(const EndpointDesc* endpoint, EndpointHandle* endpointHandle)
{
    using RealFunc = HcommResult (*)(const EndpointDesc*, EndpointHandle*);
    const auto realFn = reinterpret_cast<RealFunc>(sim::DlsymRealWithFallback(__func__, "libhcomm.so"));
    if (realFn == nullptr) {
        HCCL_VM_ERROR("dlsym failed");
        return HCCL_E_INTERNAL;
    }
    if (endpoint != nullptr) {
        sim::HcommStubSetCapturedEndpointProtocol(static_cast<int32_t>(endpoint->protocol));
    }
    return realFn(endpoint, endpointHandle);
}

// 评估模式: 通道创建拦截(RoCE通道), 创建后按HcclChannelDesc.notifyNum预填槽位映射; 正常模式纯转发
HcclResult HcclChannelAcquire(
    HcclComm comm, CommEngine engine, const HcclChannelDesc* channelDescs, uint32_t channelNum, ChannelHandle* channels)
{
    using RealFunc = HcclResult (*)(HcclComm, CommEngine, const HcclChannelDesc*, uint32_t, ChannelHandle*);
    // torch_npu may load libhcomm.so with RTLD_LOCAL; resolve it explicitly if RTLD_NEXT fails.
    const auto realFn = reinterpret_cast<RealFunc>(sim::DlsymRealWithFallback(__func__, "libhcomm.so"));
    if (realFn == nullptr) {
        HCCL_VM_ERROR("dlsym failed");
        return HCCL_E_INTERNAL;
    }
    // 解决的问题: realFn真实建链期间, QP在socket收包路径被绑定(BindDpuPendingQps), 但那时只能拿到deviceId/eid,
    // 拿不到rank. 因此realFn调用前按desc顺序把对端rank 入队本FIFO,
    // QP绑定路径按"先进先出"出队消费——建链顺序=入队顺序=出队顺序,于是每个被绑定的QP都能对应上正确的对端rank.
    if (sim::IsEstimateMode() && engine == COMM_ENGINE_CPU && channelDescs != nullptr) {
        DpuResetAcquirePeerRanks();
        for (uint32_t i = 0; i < channelNum; i++) {
            DpuQueueAcquirePeerRank(channelDescs[i].remoteRank);
        }
    }
    HcclResult ret = realFn(comm, engine, channelDescs, channelNum, channels);
    if (sim::IsEstimateMode() && ret == HCCL_SUCCESS && channels != nullptr && engine == COMM_ENGINE_CPU) {
        for (uint32_t i = 0; i < channelNum; i++) {
            uint32_t notifyNum = (channelDescs != nullptr) ? channelDescs[i].notifyNum : 0;
            uint32_t remoteRank = (channelDescs != nullptr) ? channelDescs[i].remoteRank : 0;
            DpuOnChannelCreatedEstimate(channels[i], notifyNum, remoteRank);
        }
    }
    return ret;
}

// H2 thread notify wait 桩：业务 cpu_notify_wait_hook.h 声明的劫持锚点（PR 6577），符号名+形参即 ABI。
// 不跑真身（阻塞 shm 轮询），直接落任务；destroyFlag 为销毁让位标志，桩不消费。
extern "C" HcclResult HcommCpuThreadNotifyWaitHook(
    uint8_t* notifyBase, uint32_t notifyNum, uint32_t notifyIdx, uint32_t timeOut, const std::atomic<bool>* destroyFlag,
    uint32_t deviceId, uint64_t threadHandle)
{
    HCCL_VM_INFO(
        "notifyBase={:p}, notifyNum={:d}, notifyIdx={:d}, timeOut={:d}, deviceId={:d}, threadHandle={:x}",
        static_cast<const void*>(notifyBase), notifyNum, notifyIdx, timeOut, deviceId, threadHandle);

    // Communicator.device_id 存 Db 设备键（本线程经 launch 快照/kernel 入口置位）;业务传入的 deviceId 是逻辑
    // id，直接查表必然落空。
    uint32_t commDeviceId = deviceId;
    if (sim::runtime::g_cur_device_key != 0) {
        commDeviceId = static_cast<uint32_t>(sim::runtime::g_cur_device_key);
    }

    HcclTaskMetaData taskMetaData{};
    taskMetaData.taskType = HccLTaskMetaType::NOTIFY_WAIT;
    taskMetaData.profInfo = HcclTaskProfInfo(
        ProfTaskParamType::TASK_NOTIFY_WAIT, ProfLinkType::LINK_ONCHIP, ProfTransportType::TRANSPORT_LOCAL);
    taskMetaData.deviceId = commDeviceId;
    FillTaskCommInfo(taskMetaData, commDeviceId);
    // 本线程 DPU 虚拟流：deviceKey+slot 均来自 launch 快照 TLS
    taskMetaData.streamId
        = HcclSim::MakeDpuVirtualStreamId(sim::runtime::g_cur_device_key, sim::runtime::g_dpuThreadSlot);

    // 编码分量取 deviceKey（deviceId）；shmIdx=0 即"非 shm notify"
    uint32_t shmIdx = 0;
    uint64_t notifyTaskId = 0;
    if (TryResolveHostShmIdx(reinterpret_cast<uint64_t>(notifyBase), shmIdx)) {
        notifyTaskId = HcclSim::MakeNotifyTaskId(taskMetaData.deviceId, notifyIdx, shmIdx);
        HCCL_VM_INFO(
            "shm notify, deviceKey={}, notifyIdx={}, shmIdx={}, notifyTaskId={:#x}", taskMetaData.deviceId, notifyIdx,
            shmIdx, notifyTaskId);
    } else {
        notifyTaskId = HcclSim::MakeNotifyTaskId(taskMetaData.deviceId, notifyIdx);
        HCCL_VM_INFO(
            "device notify, deviceKey={}, notifyIdx={}, notifyTaskId={:#x}", taskMetaData.deviceId, notifyIdx,
            notifyTaskId);
    }
    taskMetaData.taskData.notify.notifyId = notifyTaskId;
    taskMetaData.taskData.notify.notifyCount = static_cast<uint8_t>(notifyIdx);
    if (sim::IsEstimateMode()) {
        taskMetaData.taskData.notify.srcDeviceId = taskMetaData.rankId;
        taskMetaData.taskData.notify.dstDeviceId = taskMetaData.rankId;
    } else {
        taskMetaData.taskData.notify.srcDeviceId = commDeviceId;
        taskMetaData.taskData.notify.dstDeviceId = commDeviceId;
    }

    uint32_t taskIndex = 0u;
    auto insertRet = InsertTaskToCollection(&taskMetaData, &taskIndex);
    if (insertRet != HcclSim::HcclVmResult::HCCL_SIM_SUCCESS) {
        HCCL_VM_ERROR("InsertTaskToCollection failed, ret={:d}", static_cast<int>(insertRet));
        return HCCL_E_INTERNAL;
    }

    HCCL_VM_INFO(
        "success, deviceId={:d}, threadHandle={:x}, notifyIdx={:d}, streamId={:d}, taskIndex={:d}", deviceId,
        threadHandle, notifyIdx, taskMetaData.streamId, taskIndex);

    return HCCL_SUCCESS;
}

#ifdef __cplusplus
}
#endif // __cplusplus
