/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aiv_model_init.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <thread>
#include <vector>

#include "aiv_task_json.h"
#include "aiv_db_runtime.h"
#include "proxy/common/hccl_proxy_common.h"
#include "runtime_state/db_sim_runner_common.h"
#include "runtime_state/db_sim_runner_ops.h"
#include "storage/table_access.h"
#include "store_sim_run_mode.h"
#include "sim_log.h"
#include "sim_common_defs.h"

using sim::runtime::g_cur_comm_key;
using sim::runtime::g_cur_device_key;

namespace {
template <size_t N>
std::string ReadCommunicatorName(const char (&name)[N])
{
    size_t length = 0;
    while (length < N && name[length] != '\0') {
        ++length;
    }
    return std::string(name, length);
}

bool InitRankDeviceIds(AivSim::AivKernelExecutor& executor, uint32_t rankSize, uint64_t commId)
{
    if (commId == 0) {
        HCCL_VM_ERROR("cannot initialize AIV rank/device mapping without commId");
        return false;
    }
    const auto currentComm = sim::runtime::Db::GetById<sim::runtime::Communicator>(commId);
    if (!currentComm.ok()) {
        HCCL_VM_ERROR("failed to resolve AIV communicator by commId={}", commId);
        return false;
    }
    const std::string commName = ReadCommunicatorName(currentComm->comm_id);
    const uint64_t commHash = currentComm->comm_hash;
    if (currentComm->rank_id != executor.GetRankId() || currentComm->rank_size != rankSize
        || executor.GetRankSize() != rankSize || commName.empty()) {
        HCCL_VM_ERROR(
            "invalid current AIV communicator, commId={}, commName={}, dbRank={}, executorRank={}, "
            "dbRankSize={}, rankSize={}",
            commId, commName, currentComm->rank_id, executor.GetRankId(), currentComm->rank_size, rankSize);
        return false;
    }

    if (executor.GetCommId() == commId) {
        if (executor.GetCommName() != commName) {
            HCCL_VM_ERROR(
                "AIV communicator name changed for commId={}, oldName={}, newName={}", commId, executor.GetCommName(),
                commName);
            return false;
        }
        for (uint32_t rankId = 0; rankId < rankSize; ++rankId) {
            if (executor.GetDeviceId(rankId) == UINT32_MAX) {
                HCCL_VM_ERROR("incomplete persistent AIV rank device mapping, commId={}, rankId={}", commId, rankId);
                return false;
            }
        }
        return true;
    }

    std::vector<AivSim::DeviceId> deviceIds(rankSize, UINT32_MAX);

    if (sim::IsEstimateMode()) {
        // estimate 单进程评估(仅限单通信域, 由 EnsureEstimateSingleCommDomain 防护):
        // Communicator 表只有本 rank 一行(幻影对端不注册), 且 hcomm 幻影建链已把
        // 远端 rank 的 cclBuffer/aivCommInfo 回环分配到本地 device。与 AICPU/CCU 的
        // estimate 口径一致: 动态注册表只查本 rank, 对端 rank→device 一律以本地
        // deviceKey 回环占位, 仅用于地址翻译与 slice 解析。estimate 不跑 checker/runner,
        // 对端 deviceId 元数据无消费方(性能仿真当前跳过 AIV 任务)。
        if (g_cur_device_key == 0 || g_cur_device_key >= UINT32_MAX) {
            HCCL_VM_ERROR(
                "estimate AIV rank device mapping failed: invalid local deviceKey={}, commId={}, rankId={}",
                g_cur_device_key, commId, executor.GetRankId());
            return false;
        }
        const auto localDeviceKey = static_cast<AivSim::DeviceId>(g_cur_device_key);
        for (uint32_t rankId = 0; rankId < rankSize; ++rankId) {
            deviceIds[rankId] = localDeviceKey;
        }
        HCCL_VM_INFO(
            "estimate mode: AIV rank device mapping looped back to local deviceKey={}, commId={}, rankSize={}",
            localDeviceKey, commId, rankSize);
    } else {
        for (uint32_t rankId = 0; rankId < rankSize; ++rankId) {
            const auto rankCommResult
                = sim::runtime::Db::GetOneByPred<sim::runtime::Communicator>(HcclSim::Storage::And(
                    HcclSim::Storage::Eq(&sim::runtime::Communicator::rank_id, rankId),
                    HcclSim::Storage::Eq(&sim::runtime::Communicator::comm_hash, commHash),
                    HcclSim::Storage::Eq(&sim::runtime::Communicator::comm_id, commName)));
            if (!rankCommResult.ok()) {
                HCCL_VM_ERROR(
                    "failed to resolve rank communicator, commId={}, commName={}, rankId={}", commId, commName, rankId);
                return false;
            }
            const sim::runtime::Communicator& rankComm = *rankCommResult;
            const std::string rankCommName = ReadCommunicatorName(rankComm.comm_id);
            if (rankCommName != commName || rankComm.comm_hash != commHash || rankComm.rank_size != rankSize
                || rankComm.rank_id != rankId || rankComm.device_id >= UINT32_MAX) {
                HCCL_VM_ERROR(
                    "invalid AIV rank device mapping, commId={}, commName={}, resolvedCommName={}, "
                    "rankSize={}, resolvedRankSize={}, requestedRank={}, resolvedRank={}, deviceId={}",
                    commId, commName, rankCommName, rankSize, rankComm.rank_size, rankId, rankComm.rank_id,
                    rankComm.device_id);
                return false;
            }
            deviceIds[rankId] = static_cast<AivSim::DeviceId>(rankComm.device_id);
        }
    }

    // Publish the new communication-domain identity and its complete device map
    // only after every rank has been resolved successfully.
    if (!executor.SetCommIdentity(commId, commName)) {
        return false;
    }
    for (uint32_t rankId = 0; rankId < rankSize; ++rankId) {
        if (!executor.SetDeviceId(rankId, deviceIds[rankId])) {
            HCCL_VM_ERROR(
                "failed to publish AIV rank device mapping, rankId={}, deviceId={}", rankId, deviceIds[rankId]);
            return false;
        }
    }
    return true;
}

// 翻译族选择规则（合同见 hccl_device_pub.cc FindDevMappedVirMemByDeviceNormalAndCheckOnly）：
// 本翻译并非只查本 rank 的输入输出——aiv_env_init 按 cclBuffer/aivCommInfo 表
// 遍历通信域全部 rank 的成员缓冲（各自 deviceId）。正常发射期各成员缓冲存活，
// 活动行优先（同址复用后新任务命中新分配）；活动行未命中（NOT_FOUND）回退
// 原始无谓词查询，保留迟到读取——目标 rank 先拆卸（成员缓冲已标记 free）而
// 慢 rank 仍在初始化时，历史行仍可解析，不因活动谓词直接失败；引擎错误不吞。
uint64_t TransDevMappedAddrToVirtual(uint64_t devMappedAddr, uint32_t deviceId)
{
    if (devMappedAddr == 0) {
        return 0;
    }
    auto virMemRes = sim::runtime::Db::GetOneByPred<sim::runtime::VirtualMemBlock>(HcclSim::Storage::And(
        HcclSim::Storage::Le(&sim::runtime::VirtualMemBlock::dev_mapped_ptr, devMappedAddr),
        HcclSim::Storage::Gt(&sim::runtime::VirtualMemBlock::dev_mapped_end_ptr, devMappedAddr),
        HcclSim::Storage::Eq(
            &sim::runtime::VirtualMemBlock::src_type, static_cast<uint8_t>(sim::runtime::VIR_MEM_TYPE_DEV)),
        HcclSim::Storage::Eq(&sim::runtime::VirtualMemBlock::device_id, deviceId),
        HcclSim::Storage::Eq(&sim::runtime::VirtualMemBlock::is_freed, uint64_t{0})));
    if (!virMemRes.ok() && virMemRes.code == HcclSim::Storage::DbCode::NOT_FOUND) {
        virMemRes = sim::runtime::Db::GetOneByPred<sim::runtime::VirtualMemBlock>(HcclSim::Storage::And(
            HcclSim::Storage::Le(&sim::runtime::VirtualMemBlock::dev_mapped_ptr, devMappedAddr),
            HcclSim::Storage::Gt(&sim::runtime::VirtualMemBlock::dev_mapped_end_ptr, devMappedAddr),
            HcclSim::Storage::Eq(
                &sim::runtime::VirtualMemBlock::src_type, static_cast<uint8_t>(sim::runtime::VIR_MEM_TYPE_DEV)),
            HcclSim::Storage::Eq(&sim::runtime::VirtualMemBlock::device_id, deviceId)));
    }
    if (!virMemRes.ok()) {
        HCCL_VM_ERROR("cannot find AIV virtual memory, devMappedAddr=0x{:x}, deviceId={}", devMappedAddr, deviceId);
        return 0;
    }
    return virMemRes->start_ptr + (devMappedAddr - virMemRes->dev_mapped_ptr);
}
} // namespace

// ---------------------------------------------------------------------------
// AIV 直驱 URMA：把 host 写入 buffIn 的控制信息抄到宿主侧缓存
//
// host（真 hccl 的 GetAlgRes 路径）在 launch 前已经把 AivUrmaChannelInfo 与分级 rank 表
// haclrtMemcpy 到 buffIn 的固定偏移。记录期不能靠 DataCopy 读它们（那些只会生成任务、
// 不会执行），所以在 env_init 里直接解析，供 AivUrmaCommBase 查表。
// ---------------------------------------------------------------------------
namespace {
// 通道表布局校验：SimUrmaChannelInfo 必须与 hccl 侧 AivUrmaChannelInfo 逐字节一致。
//
// 这里用运行期检查而不是 static_assert：
//   · 布局漂移时能打出"实际尺寸 vs 期望尺寸"，比编译错误更直观；
//   · sizeof 是编译期常量，一旦漂移该分支恒为真，每次 URMA launch 都会立刻失败，
//     不会带着错误布局继续跑出脏任务。
bool IsUrmaKernelName(const char* kernelName)
{
    constexpr const char* URMA_KERNEL_PREFIX = "aiv_urma";
    return kernelName != nullptr && std::strncmp(kernelName, URMA_KERNEL_PREFIX, 8) == 0;
}

bool CheckUrmaChannelInfoLayout()
{
    // 102408 的来历（hccl 侧 AivUrmaChannelInfo 的线上尺寸，64 位下按 8 字节对齐）：
    //   rankSize            uint32_t                      4
    //   channelsPerRank     uint32_t[1024]             4096
    //   （为对齐后续 uint64_t 数组补齐）                   4
    //   channelHandle       uint64_t[1024*8] = 8192*8  65536
    //   portNum             uint32_t[1024*8] = 8192*4  32768
    //                                            合计 102408
    constexpr size_t kExpectedSize = 102408;
    constexpr size_t kActualSize = sizeof(AivSim::SimUrmaChannelInfo);
    if (kActualSize != kExpectedSize) {
        HCCL_VM_ERROR(
            "AIV URMA channel info layout drifted: sizeof(SimUrmaChannelInfo)={}, expected AivUrmaChannelInfo size={}",
            kActualSize, kExpectedSize);
        return false;
    }
    return true;
}

// 模型不变量：aivCommInfo 的 empty 段（ClearGM 的零源）必须全 0。
// 真机由通信域初始化保证该区为零，所以模拟器一旦发现非 0，说明内存初始化口径已漂移，
// 必须让本次 launch 失败，而不是让 ClearGM 把脏数据当零搬出去。
bool CheckAivEmptyRegionZero(const uint8_t* aivCommInfo, uint32_t checkBytes)
{
    // 默认覆盖 address(8KB) + data(64KB) 两段 notify 槽，足以覆盖当前所有清零源读取。
    constexpr uint32_t kDefaultCheckBytes = 128U * 1024U;
    const uint32_t bytes = (checkBytes == 0U) ? kDefaultCheckBytes : checkBytes;
    const uint64_t begin = AivCommInfoLayout::EMPTY_CLEAR_OFFSET;
    if (aivCommInfo == nullptr || begin > AivCommInfoLayout::SIZE_BYTES
        || static_cast<uint64_t>(bytes) > AivCommInfoLayout::SIZE_BYTES - begin) {
        HCCL_VM_ERROR(
            "AIV empty region check has invalid range, ptr={:p}, begin=0x{:x}, bytes={}, size={}",
            static_cast<const void*>(aivCommInfo), begin, bytes, AivCommInfoLayout::SIZE_BYTES);
        return false;
    }
    const uint8_t* base = aivCommInfo + begin;
    for (uint32_t i = 0; i < bytes; ++i) {
        if (base[i] != 0U) {
            HCCL_VM_ERROR(
                "AIV empty region must stay zero, firstNonZeroOffset=0x{:x}, value=0x{:x}, "
                "checkBegin=0x{:x}, checkBytes={}",
                begin + i, static_cast<uint32_t>(base[i]), begin, bytes);
            return false;
        }
    }
    return true;
}

// 记录期把 URMA channel 表注册进 executor：env_init 之后 kernel 里的每次 Hcomm 调用
// 都要按 handle 查到所属 channel（peerRank/queueId）。
bool InitUrmaLaunchContext(
    AivSim::AivKernelExecutor& executor, const void* buffIn, uint32_t rankId, uint32_t levelRankSize,
    uint32_t totalRankSize, uint8_t* aivCommInfo, uint64_t output, uint64_t outputSize)
{
    if (aivCommInfo == nullptr) {
        HCCL_VM_ERROR("URMA kernel launched without aivCommInfo buffer, rankId={}", rankId);
        return false;
    }
    if (!CheckUrmaChannelInfoLayout()) {
        HCCL_VM_ERROR("URMA launch rejected on channel info layout drift, rankId={}", rankId);
        return false;
    }
    // ClearGM 以 empty 段为“零源”，该段必须全 0；非 0 视为内存初始化口径漂移，直接失败。
    if (!CheckAivEmptyRegionZero(aivCommInfo, 0U)) {
        HCCL_VM_ERROR("URMA launch rejected on non-zero empty region, rankId={}", rankId);
        return false;
    }

    AivSim::SimUrmaChannelInfo channelInfo{};
    std::memcpy(
        &channelInfo, aivCommInfo + AivCommInfoLayout::URMA_CHANNEL_INFO_OFFSET, sizeof(AivSim::SimUrmaChannelInfo));

    const uint32_t channelRankSize
        = channelInfo.rankSize == 0 ? totalRankSize : std::min(channelInfo.rankSize, totalRankSize);
    if (!executor.SetUrmaChannelInfo(
            channelInfo.channelsPerRank, channelInfo.channelHandle, channelInfo.portNum, channelRankSize)) {
        HCCL_VM_ERROR("failed to cache URMA channel info, rankId={}, rankSize={}", rankId, channelRankSize);
        return false;
    }

    uint32_t registeredChannels = 0;
    for (uint32_t peerRank = 0; peerRank < channelRankSize; ++peerRank) {
        const uint32_t channelCount
            = std::min(channelInfo.channelsPerRank[peerRank], AivCommInfoLayout::URMA_MAX_CHANNELS_PER_RANK);
        for (uint32_t ch = 0; ch < channelCount; ++ch) {
            const size_t slot = static_cast<size_t>(peerRank) * AivCommInfoLayout::URMA_MAX_CHANNELS_PER_RANK + ch;
            const uint64_t handle = channelInfo.channelHandle[slot];
            if (handle == 0) {
                HCCL_VM_ERROR("URMA channel handle is empty, rankId={}, peerRank={}, ch={}", rankId, peerRank, ch);
                return false;
            }
            // portNum 是 host 侧从拓扑端点属性取来的 channel 权重；仿真里若拓扑桩没给出，
            // 退化成 1（等权）而不是 0 —— 0 会让权重和归零，全部数据被塞进最后一个 channel。
            uint32_t portNum = channelInfo.portNum[slot];
            if (portNum == 0) {
                HCCL_VM_WARN(
                    "URMA channel portNum is 0, fall back to equal weight, rankId={}, peerRank={}, ch={}", rankId,
                    peerRank, ch);
                portNum = 1;
                channelInfo.portNum[slot] = 1;
            }
            if (executor.RegisterUrmaChannel(handle, peerRank, ch, portNum) == 0) {
                return false;
            }
            ++registeredChannels;
        }
    }

    // 分级 rank 表：本趟 launch 只关心自己那一级。
    const uint64_t rankTableOffset = AivCommInfoLayout::URMA_SUBCOMM_RANKS_START_OFFSET
                                     + static_cast<uint64_t>(executor.GetCurOp().subCommRankLevel)
                                           * AivCommInfoLayout::URMA_SUBCOMM_RANKS_PER_LEVEL_BYTES;
    if (rankTableOffset + static_cast<uint64_t>(levelRankSize) * sizeof(uint32_t)
        > AivCommInfoLayout::URMA_SUBCOMM_RANKS_AREA_END) {
        HCCL_VM_ERROR(
            "URMA subComm rank table overflows, rankId={}, level={}, levelRankSize={}", rankId,
            executor.GetCurOp().subCommRankLevel, levelRankSize);
        return false;
    }
    std::vector<AivSim::RankId> subCommRanks(levelRankSize);
    if (levelRankSize > 0) {
        std::memcpy(subCommRanks.data(), aivCommInfo + rankTableOffset, levelRankSize * sizeof(uint32_t));
    }
    executor.SetUrmaSubCommRanks(subCommRanks);

    // 本 rank 视角的各 owner output 地址、owner 视图基址与视图大小都由 host 经 aiv_env_init
    // 入参直传，录制期不再读写 buffIn 的地址槽（少一次拷贝，也不依赖地址交换任务是否执行）。

    HCCL_VM_INFO(
        "URMA launch context ready, rankId={}, level={}, levelRankSize={}, channelRankSize={}, channels={}, "
        "output=0x{:x}, outputSize={}",
        rankId, executor.GetCurOp().subCommRankLevel, levelRankSize, channelRankSize, registeredChannels, output,
        outputSize);
    return true;
}
} // namespace

bool aiv_env_init(
    uint64_t commId, uint32_t rankId, size_t blockNum, const void* buffIn, uint32_t rankSize, uint64_t input,
    uint64_t inputSize, uint64_t output, uint64_t outputSize, uint64_t inputGlobalOffsetBase,
    uint64_t outputGlobalOffsetBase, uint64_t cclBufferSize, uint64_t aivCommInfoSize, AivSim::AivOpParam opParam,
    const uint64_t* urmaPeerOutputAddrs, const uint64_t* urmaOwnerOutputBases, const uint64_t* urmaOwnerOutputSizes,
    uint32_t urmaOutputCount)
{
    AscendC::block_num = blockNum;
    auto& executor = AivSim::AivKernelExecutor::GetInstance();

    // URMA kernel 的 rankSize 入参是“本级子通信域大小”（框间 d1 / 框内 d0），
    // 不是通信域总 rank 数；而执行器的 rank 表必须按总 rank 数分配，否则
    // peer 的 commInfo 地址会越界取空。总 rank 数取 host 写入的 ChannelInfo.rankSize。
    const bool isUrmaKernel = IsUrmaKernelName(opParam.kernelName);
    uint32_t effectiveRankSize = rankSize;
    if (isUrmaKernel && buffIn != nullptr) {
        AivSim::SimUrmaChannelInfo channelInfoView{};
        std::memcpy(
            &channelInfoView, static_cast<const uint8_t*>(buffIn) + AivCommInfoLayout::URMA_CHANNEL_INFO_OFFSET,
            sizeof(AivSim::SimUrmaChannelInfo));
        if (channelInfoView.rankSize > effectiveRankSize) {
            effectiveRankSize = channelInfoView.rankSize;
        }
        HCCL_VM_INFO(
            "URMA kernel detected, rankId={}, level={}, levelRankSize={}, totalRankSize={}", rankId,
            opParam.subCommRankLevel, rankSize, effectiveRankSize);
    }

    executor.Init(rankId, blockNum, effectiveRankSize);
    if (!InitRankDeviceIds(executor, effectiveRankSize, commId)) {
        return false;
    }
    if (!AivSim::InitAivUB(executor, blockNum)) {
        HCCL_VM_ERROR("failed to initialize persistent AIV hardware UB buffers, rankId={}", rankId);
        return false;
    }
    executor.SetCurOp(opParam);
    const std::string inputMemDesc = AivSim::Mem{input, inputSize}.Describe();
    const std::string outputMemDesc = AivSim::Mem{output, outputSize}.Describe();
    HCCL_VM_DEBUG("begin");
    HCCL_VM_DEBUG("rankId={}, blockNum={}, buffIn={:p}, rankSize={}", rankId, blockNum, buffIn, rankSize);
    HCCL_VM_DEBUG(
        "input={}, output={}, "
        "inputGlobalOffsetBase={}, outputGlobalOffsetBase={}, cclBufferSize={}, aivCommInfoSize={}",
        inputMemDesc, outputMemDesc, inputGlobalOffsetBase, outputGlobalOffsetBase, cclBufferSize, aivCommInfoSize);
    HCCL_VM_DEBUG(
        "curOp: dataType={}, len={}, reduceOp={}, root={}, sliceId={}, inputStride={}, "
        "outputStride={}, kernelName={}",
        opParam.dataType, opParam.len, opParam.reduceOp, opParam.root, opParam.sliceId, opParam.inputStride,
        opParam.outputStride, opParam.kernelName);

    HCCL_VM_DEBUG("SetIoBuffer");
    executor.SetIoBuffer(input, inputSize, output, outputSize, inputGlobalOffsetBase, outputGlobalOffsetBase);

    if (buffIn == nullptr) {
        HCCL_VM_DEBUG("buffIn is null, skip SetCommBuffer initialization");
        return true;
    }

    const auto* cclBufferTable = static_cast<const uint64_t*>(buffIn);
    const auto* aivCommInfoTable = reinterpret_cast<const uint64_t*>(
        static_cast<const uint8_t*>(buffIn) + AivCommInfoLayout::GM_OUT_TABLE_OFFSET);
    for (uint32_t i = 0; i < effectiveRankSize; ++i) {
        const uint32_t deviceId = executor.GetDeviceId(i);
        const uint64_t cclBuffer = TransDevMappedAddrToVirtual(cclBufferTable[i], deviceId);
        const uint64_t aivCommInfoBuffer = TransDevMappedAddrToVirtual(aivCommInfoTable[i], deviceId);
        if ((cclBufferTable[i] != 0 && cclBuffer == 0) || (aivCommInfoTable[i] != 0 && aivCommInfoBuffer == 0)) {
            HCCL_VM_ERROR("Trans ccl or aivcomminfo dev_mapped_addr to vir addr fail");
            return false;
        }
        const std::string cclMemDesc = AivSim::Mem{cclBuffer, cclBufferSize}.Describe();
        const std::string aivCommInfoMemDesc = AivSim::Mem{aivCommInfoBuffer, aivCommInfoSize}.Describe();
        HCCL_VM_DEBUG("SetCommBuffer rank={}, cclBuffer={}, aivCommInfoBuffer={}", i, cclMemDesc, aivCommInfoMemDesc);
        executor.SetCommBuffer(i, cclBuffer, cclBufferSize, aivCommInfoBuffer, aivCommInfoSize);
    }

    if (isUrmaKernel) {
        if (!InitUrmaLaunchContext(
                executor, buffIn, rankId, rankSize, effectiveRankSize, static_cast<uint8_t*>(const_cast<void*>(buffIn)),
                output, outputSize)) {
            return false;
        }
        // 全局 output 视图由 host 在 launch 前收集好、经入参传进来：
        //   urmaPeerOutputAddrs[owner]：本 rank 该往 owner 写的地址（已含本 rank 的偏移）；
        //   urmaOwnerOutputBases[owner]：owner 本级 output 视图基址；
        //   urmaOwnerOutputSizes[owner]：owner 本级 output 视图大小。
        const uint32_t outputRankCount = std::min(urmaOutputCount, effectiveRankSize);
        if (urmaPeerOutputAddrs != nullptr && outputRankCount > 0) {
            executor.SetUrmaPeerOutputAddrs(
                std::vector<uint64_t>(urmaPeerOutputAddrs, urmaPeerOutputAddrs + outputRankCount));
        }
        if (urmaOwnerOutputBases != nullptr && urmaOwnerOutputSizes == nullptr) {
            HCCL_VM_ERROR(
                "URMA owner output sizes are missing while bases are provided, rankId={}, count={}", rankId,
                outputRankCount);
            return false;
        }
        std::vector<AivSim::SimUrmaOutputView> outputViews(outputRankCount);
        for (uint32_t ownerRank = 0; urmaOwnerOutputBases != nullptr && ownerRank < outputRankCount; ++ownerRank) {
            outputViews[ownerRank].deviceId = executor.GetDeviceId(ownerRank);
            outputViews[ownerRank].viewAddr = urmaOwnerOutputBases[ownerRank];
            outputViews[ownerRank].viewSize = urmaOwnerOutputSizes[ownerRank];
        }
        executor.SetUrmaOutputViews(std::move(outputViews));
    }
    return true;
}

void aiv_set_block_idx(int64_t blockIdx) { AscendC::block_idx = blockIdx; }

void aiv_dump_tasks(uint32_t launchIndex)
{
    auto& executor = AivSim::AivKernelExecutor::GetInstance();
    // batch 的效果任务在 BatchCommit 前只存在于 pendingTasks，不会出现在快照的 channel 队列里；
    // 落盘时若还有暂存任务，说明 kernel 漏了 CommitByBatchHandle/BatchCommit，必须让本次 launch 失败。
    for (const auto& channel : executor.GetUrmaChannels()) {
        if (!channel.pendingTasks.empty()) {
            HCCL_VM_ERROR(
                "URMA channel has uncommitted batched tasks at dump, queueId={}, pendingTasks={}", channel.queueId,
                channel.pendingTasks.size());
            executor.ReportRecordError("URMA channel has uncommitted batched tasks at dump");
            return;
        }
    }
    executor.DumpAllTasks();
    if (!AivSim::DumpExecutorToJsonFile(executor, launchIndex)) {
        executor.ReportRecordError("failed to dump AIV task snapshot, launchIndex=" + std::to_string(launchIndex));
    }
}

bool aiv_has_record_error() { return AivSim::AivKernelExecutor::GetInstance().HasRecordError(); }

const char* aiv_get_record_error()
{
    // 返回内部缓冲区的地址：调用方在本进程内同步使用，不做跨线程持有。
    return AivSim::AivKernelExecutor::GetInstance().GetRecordError().c_str();
}
