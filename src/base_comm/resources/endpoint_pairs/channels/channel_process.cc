/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "common/cast_utils_pub.h"
#include "common/process_exit_flag.h"
#include "endpoint_pair/channel/channel_process_pub.h"
#include "channel_map_registry.h"
#include <cstdint>
#include <map>
#include <memory>
#include <utility>
#include <vector>
#include "exception_handler.h"
#include "channel_param.h"
#include "channel.h"
#include "aicpu_ts_channel_entity.h"
#include "aiv_channel_entity.h"
#include "aiv_roce_host_loc_channel.h"
#include "aicpu_ts_urma_channel.h"
#include "ccu_urma_channel.h"
#include "aicpu_ts_uboe_channel.h"
#include "aicpu_ts_ub_rtp_channel.h"
#include "aicpu_ts_roce_host_loc_channel.h"
#include "acl/acl_rt.h"
#include "launch_aicpu.h"
#include "env_config/env_config_v2.h"
#include "aicpu_ts_p2p_channel.h"
#include "aiv_urma_channel.h"
#include "mem_device_pub.h"
#include "common/comm_engine_utils_pub.h"
#include "comm_configer.h"
#include "common/dev_type_utils_pub.h"
#include "base_comm_node_accessors.h"
#include "sal_pub.h"

namespace hcomm {

static ChannelHandleRegistryProc& ChannelRegistry() { return GetChannelHandleRegistryProc(); }

// 按句柄取出 Channel 并调用 func。Locked 指注册表查找在锁内完成，func 在锁外执行，
// 其间的对象存活由这里持有的 shared_ptr 保证。
template <typename Func>
HcclResult ChannelProcess::WithChannelByHandleLocked(ChannelHandle inHandle, Func&& func)
{
    int32_t deviceId = 0;
    CHK_RET(hrtGetDevice(&deviceId));

    std::shared_ptr<Channel> channelPtr = nullptr;
    {
        // 单锁：该锁同时保护 ChannelRegistry().ChannelD2HMap() 和 ChannelRegistry().ChannelMap()
        std::lock_guard<std::mutex> lock(ChannelRegistry().ChannelMapMtx());

        // 1) D2H 映射
        DeviceChannelKey key{deviceId, inHandle};
        auto itH = ChannelRegistry().ChannelD2HMap().find(key);
        if (itH == ChannelRegistry().ChannelD2HMap().end()) {
            HCCL_ERROR(
                "[ChannelProcess::%s] handle not found in ChannelD2HMap, deviceId[%d], inHandle[0x%llx].", __func__,
                deviceId, inHandle);
            return HcclResult::HCCL_E_NOT_FOUND;
        }
        const ChannelHandle mappedHandle = itH->second;

        // 2) ChannelMap 查找
        auto itC = ChannelRegistry().ChannelMap().find(mappedHandle);
        if (itC == ChannelRegistry().ChannelMap().end() || !itC->second) {
            HCCL_ERROR(
                "[ChannelProcess::%s] channel not found in ChannelMap, deviceId[%d], inHandle[0x%llx], "
                "mappedHandle[0x%llx].",
                __func__, deviceId, inHandle, mappedHandle);
            return HcclResult::HCCL_E_INTERNAL;
        }

        channelPtr = itC->second;
        if (channelPtr == nullptr) {
            HCCL_ERROR(
                "[ChannelProcess::%s] null channel pointer, deviceId[%d], inHandle[0x%llx], mappedHandle[0x%llx].",
                __func__, deviceId, inHandle, mappedHandle);
            return HcclResult::HCCL_E_INTERNAL;
        }
    }

    // 3) 执行用户逻辑
    return std::forward<Func>(func)(*channelPtr);
}

HcclResult ChannelProcess::CreateChannelsLoop(
    EndpointHandle endpointHandle, CommEngine engine, HcommChannelDesc* channelDescs, uint32_t channelNum,
    HcommChannelConfig config, ChannelHandle* outHandles)
{
    CHK_PTR_NULL(endpointHandle);

    int32_t deviceId = 0;
    CHK_RET(hrtGetDevice(&deviceId));

    // 注册进程退出钩子，供通道销毁流程在退出期跳过 device 销毁 kernel 下发
    if (engine == COMM_ENGINE_AICPU || engine == COMM_ENGINE_AICPU_TS) {
        ProcessExitFlag::RegisterExitHook();
    }

    for (uint32_t i = 0; i < channelNum; ++i) {
        std::shared_ptr<Channel> tmpPtr = nullptr;
        CHK_RET_UNAVAIL(Channel::CreateChannel(endpointHandle, engine, channelDescs[i], config, tmpPtr));
        CHK_SMART_PTR_NULL(tmpPtr);

        ChannelHandle handle = reinterpret_cast<ChannelHandle>(tmpPtr.get());
        outHandles[i] = handle;
        HCCL_INFO(
            "[ChannelProcess::%s] deviceId[%d], handle[0x%llx], ptr[%p]", __func__, deviceId, handle, tmpPtr.get());

        // 仅在修改全局表时持锁
        {
            std::lock_guard<std::mutex> lock(ChannelRegistry().ChannelMapMtx());

            if (ChannelRegistry().ChannelMap().find(handle) != ChannelRegistry().ChannelMap().end()) {
                HCCL_ERROR(
                    "[ChannelProcess::%s] channel handle already exists [0x%llx] in ChannelMap", __func__, handle);
                return HCCL_E_INTERNAL;
            }
            DeviceChannelKey key{deviceId, handle};
            if (ChannelRegistry().ChannelD2HMap().find(key) != ChannelRegistry().ChannelD2HMap().end()) {
                HCCL_ERROR(
                    "[ChannelProcess::%s] channel handle already exists deviceId[%d], handle[0x%llx] in "
                    "ChannelD2HMap",
                    __func__, deviceId, handle);
                return HCCL_E_INTERNAL;
            }

            ChannelRegistry().ChannelMap().emplace(handle, std::move(tmpPtr));
            ChannelRegistry().ChannelD2HMap().emplace(key, handle);
            DeviceChannelKey h2dKey{deviceId, handle};
            ChannelRegistry().ChannelH2DMap().emplace(h2dKey, handle);
        }
    }
    return HCCL_SUCCESS;
}

std::vector<ChannelHandle> ChannelProcess::GetAliveChannels(const EndpointHandle endpointHandle)
{
    std::lock_guard<std::mutex> lock(ChannelRegistry().ChannelMapMtx());
    std::vector<ChannelHandle> aliveChannels;
    for (const auto& kv : ChannelRegistry().ChannelMap()) {
        if (kv.second != nullptr && kv.second->GetEndpointHandle() == endpointHandle) {
            aliveChannels.push_back(kv.first);
        }
    }
    return aliveChannels;
}

HcclResult InsertPluginChannelToMap(ChannelHandle handle, std::shared_ptr<Channel> channelPtr)
{
    std::lock_guard<std::mutex> lock(ChannelRegistry().ChannelMapMtx());
    if (ChannelRegistry().ChannelMap().find(handle) != ChannelRegistry().ChannelMap().end()) {
        HCCL_ERROR(
            "[NicPlugin][ChannelProcess::%s] channel handle already exists [0x%llx] in ChannelMap", __func__, handle);
        return HCCL_E_INTERNAL;
    }

    ChannelRegistry().ChannelMap().emplace(handle, std::move(channelPtr));
    HCCL_INFO("[NicPlugin][ChannelProcess::%s] plugin channel inserted, handle[0x%llx].", __func__, handle);

    return HCCL_SUCCESS;
}

HcclResult RemovePluginChannelFromMap(ChannelHandle handle)
{
    std::lock_guard<std::mutex> lock(ChannelRegistry().ChannelMapMtx());

    auto iter = ChannelRegistry().ChannelMap().find(handle);
    if (iter == ChannelRegistry().ChannelMap().end()) {
        HCCL_ERROR("[ChannelProcess::%s] channel not found in ChannelMap, handle[0x%llx].", __func__, handle);
        return HCCL_E_NOT_FOUND;
    }
    ChannelRegistry().ChannelMap().erase(iter);

    HCCL_INFO("[ChannelProcess::%s] unregister plugin channel, handle[0x%llx].", __func__, handle);
    return HCCL_SUCCESS;
}

void ClearPluginChannelMap()
{
    std::lock_guard<std::mutex> lock(ChannelRegistry().ChannelMapMtx());
    ChannelRegistry().ChannelMap().clear();
    return;
}

HcclResult ChannelProcess::ResolveUserHandleToHost(ChannelHandle userHandle, ChannelHandle& hostHandle)
{
    // 0 句柄不是合法的 device 句柄：直接按未映射处理（由调用方按 host 句柄兜底），
    // 避免 {deviceId, 0} 这类异常映射被误当成有效句柄
    if (userHandle == 0) {
        return HCCL_E_NOT_FOUND;
    }

    int32_t deviceId = 0;
    CHK_RET(hrtGetDevice(&deviceId));

    std::lock_guard<std::mutex> lock(ChannelRegistry().ChannelMapMtx());
    DeviceChannelKey key{deviceId, userHandle};
    auto it = ChannelRegistry().ChannelD2HMap().find(key);
    if (it == ChannelRegistry().ChannelD2HMap().end()) {
        return HCCL_E_NOT_FOUND;
    }
    hostHandle = it->second;
    return HCCL_SUCCESS;
}

HcclResult ChannelProcess::ResolveHostHandleToDevice(ChannelHandle hostHandle, ChannelHandle& deviceHandle)
{
    // 0 句柄不是合法的 host 句柄：直接按未映射处理（由调用方按原值兜底）
    if (hostHandle == 0) {
        return HCCL_E_NOT_FOUND;
    }

    int32_t deviceId = 0;
    CHK_RET(hrtGetDevice(&deviceId));

    std::lock_guard<std::mutex> lock(ChannelRegistry().ChannelMapMtx());
    DeviceChannelKey key{deviceId, hostHandle};
    auto it = ChannelRegistry().ChannelH2DMap().find(key);
    if (it == ChannelRegistry().ChannelH2DMap().end()) {
        return HCCL_E_NOT_FOUND;
    }
    deviceHandle = it->second;
    return HCCL_SUCCESS;
}

HcclResult ChannelProcess::ResolveHostHandleToOriginalDevice(ChannelHandle hostHandle, ChannelHandle& deviceHandle)
{
    if (hostHandle == 0) {
        return HCCL_E_NOT_FOUND;
    }

    int32_t deviceId = 0;
    CHK_RET(hrtGetDevice(&deviceId));

    std::lock_guard<std::mutex> lock(ChannelRegistry().ChannelMapMtx());
    const DeviceChannelKey key{deviceId, hostHandle};
    const auto destroyIter = ChannelRegistry().ChannelDestroyHandleMap().find(key);
    if (destroyIter == ChannelRegistry().ChannelDestroyHandleMap().end()) {
        return HCCL_E_NOT_FOUND;
    }

    deviceHandle = destroyIter->second;
    return HCCL_SUCCESS;
}

HcclResult
ChannelProcess::ChannelUpdateMemInfo(HcommMemHandle* memHandles, uint32_t memHandleNum, ChannelHandle channelHandle)
{
    EXCEPTION_HANDLE_BEGIN
    int32_t deviceId = 0;
    CHK_RET(hrtGetDevice(&deviceId));

    Channel* channel = nullptr;
    {
        std::lock_guard<std::mutex> lock(ChannelRegistry().ChannelMapMtx());
        // 1) D2H 映射
        DeviceChannelKey key{deviceId, channelHandle};
        auto itH = ChannelRegistry().ChannelD2HMap().find(key);
        if (itH == ChannelRegistry().ChannelD2HMap().end()) {
            HCCL_ERROR(
                "[ChannelProcess::%s] handle not found in ChannelD2HMap, deviceId[%d], channelHandle[0x%llx].",
                __func__, deviceId, channelHandle);
            return HcclResult::HCCL_E_NOT_FOUND;
        }
        const ChannelHandle mappedHandle = itH->second;

        // 2) ChannelMap 查找
        auto itC = ChannelRegistry().ChannelMap().find(mappedHandle);
        if (itC == ChannelRegistry().ChannelMap().end() || !itC->second) {
            HCCL_ERROR(
                "[ChannelProcess::%s] channel not found in ChannelMap, deviceId[%d], channelHandle[0x%llx], "
                "mappedHandle[0x%llx].",
                __func__, deviceId, channelHandle, mappedHandle);
            return HcclResult::HCCL_E_INTERNAL;
        }
        channel = itC->second.get();
    }
    // UpdateMemInfo需要rank间交互，若在锁内执行会导致单进程多线程场景其他rank被锁拦住
    CHK_RET(channel->UpdateMemInfo(memHandles, memHandleNum));
    EXCEPTION_HANDLE_END
    return HCCL_SUCCESS;
}

HcclResult ChannelProcess::ChannelGetMemUpdatePack(ChannelHandle channelHandle, void* hostPack, uint32_t* packSize)
{
    CHK_PTR_NULL(packSize);

    int32_t deviceId = 0;
    CHK_RET(hrtGetDevice(&deviceId));

    std::lock_guard<std::mutex> lock(ChannelRegistry().ChannelMapMtx());
    DeviceChannelKey key{deviceId, channelHandle};
    auto itH = ChannelRegistry().ChannelD2HMap().find(key);
    if (itH == ChannelRegistry().ChannelD2HMap().end()) {
        HCCL_ERROR(
            "[%s] handle not found in ChannelD2HMap, deviceId[%d], channelHandle[0x%llx].", __func__, deviceId,
            channelHandle);
        return HcclResult::HCCL_E_NOT_FOUND;
    }
    const ChannelHandle mappedHandle = itH->second;

    auto itC = ChannelRegistry().ChannelMap().find(mappedHandle);
    if (itC == ChannelRegistry().ChannelMap().end() || !itC->second) {
        HCCL_ERROR(
            "[%s] channel not found in ChannelMap, deviceId[%d], channelHandle[0x%llx], mappedHandle[0x%llx].",
            __func__, deviceId, channelHandle, mappedHandle);
        return HcclResult::HCCL_E_INTERNAL;
    }
    Channel* channel = itC->second.get();

    const IChannelEntity* entity = channel->GetChannelEntity();
    if (entity == nullptr || !entity->IsDeviceEntityReady()) {
        HCCL_INFO("[%s] device entity not ready, channelHandle[0x%llx], skip mem update.", __func__, channelHandle);
        *packSize = 0;
        return HCCL_SUCCESS;
    }

    const std::vector<char> pack = channel->GetMemUpdatePack();
    if (pack.empty()) {
        HCCL_INFO("[%s] no mem update pack, channelHandle[0x%llx], skip mem update.", __func__, channelHandle);
        *packSize = 0;
        return HCCL_SUCCESS;
    }
    if (hostPack == nullptr) {
        *packSize = static_cast<uint32_t>(pack.size());
        return HCCL_SUCCESS;
    }
    CHK_PRT_RET(
        *packSize < pack.size(),
        HCCL_ERROR("[%s] hostPack buffer too small, capacity[%u], need[%zu].", __func__, *packSize, pack.size()),
        HCCL_E_PARA);
    CHK_SAFETY_FUNC_RET(memcpy_s(hostPack, *packSize, pack.data(), pack.size()));
    *packSize = static_cast<uint32_t>(pack.size());
    return HCCL_SUCCESS;
}

// 是否为通道失败终态（含资源不足），供 ChannelGetStatus 轮询跳过与结果归类使用
static inline bool IsChannelFailureStatus(int32_t status)
{
    return status == ChannelStatus::FAILED || status == ChannelStatus::SOCKET_TIMEOUT
           || status == ChannelStatus::RES_LOC_UNAVAIL || status == ChannelStatus::RES_RMT_UNAVAIL;
}

// 批量状态归类：仍有通道未就绪返回 AGAIN；整批就绪返回 SUCCESS；
// 设计约定：资源不足错误仅在整批没有其他失败时才返回，混有网络/超时类失败时优先返回 NETWORK
static HcclResult ClassifyBatchStatus(const int32_t* statusList, uint32_t listNum, u32 readyCount, u32 failCount)
{
    if (readyCount + failCount < listNum) {
        return HCCL_E_AGAIN;
    }
    if (readyCount == listNum) {
        return HCCL_SUCCESS;
    }
    bool hasNetworkFail = false;
    bool hasResUnavailable = false;
    for (uint32_t i = 0; i < listNum; ++i) {
        if (statusList[i] == ChannelStatus::FAILED || statusList[i] == ChannelStatus::SOCKET_TIMEOUT) {
            hasNetworkFail = true;
        }
        if (statusList[i] == ChannelStatus::RES_LOC_UNAVAIL || statusList[i] == ChannelStatus::RES_RMT_UNAVAIL) {
            hasResUnavailable = true;
        }
    }
    if (hasNetworkFail) {
        HCCL_ERROR(
            "[ChannelProcess::%s] NETWORK, readyCount[%u], failCount[%u], listNum[%u]", __func__, readyCount, failCount,
            listNum);
        return HCCL_E_NETWORK;
    }
    if (hasResUnavailable) {
        HCCL_WARNING(
            "[ChannelProcess::%s] RESOURCE UNAVAILABLE, readyCount[%u], failCount[%u], listNum[%u]", __func__,
            readyCount, failCount, listNum);
        return HCCL_E_UNAVAIL;
    }
    HCCL_ERROR(
        "[ChannelProcess::%s] NETWORK, readyCount[%u], failCount[%u], listNum[%u]", __func__, readyCount, failCount,
        listNum);
    return HCCL_E_NETWORK;
}

HcclResult ChannelProcess::ChannelGetStatus(const ChannelHandle* channelList, uint32_t listNum, int32_t* statusList)
{
    HcclResult result = HCCL_SUCCESS;
    EXCEPTION_HANDLE_BEGIN

    // 不得随意添加无效日志，可能造成刷屏
    CHK_PTR_NULL(channelList);
    CHK_PTR_NULL(statusList);

    u32 readyCount = 0;
    u32 failCount = 0;

    for (uint32_t i = 0; i < listNum; ++i) {
        const ChannelHandle inHandle = channelList[i];
        int32_t status = 0;
        // 当前通道状态如果已为失败终态(FAILED/SOCKET_TIMEOUT/资源不足)，说明前面已经失败过，
        // 无需再重新获取状态，继续轮询下一个通道，避免日志刷屏
        if (IsChannelFailureStatus(statusList[i])) {
            failCount++;
            continue;
        }
        // 单锁：D2H 映射 + 查 map
        HcclResult ret = WithChannelByHandleLocked(inHandle, [&status](Channel& channel) -> HcclResult {
            status = channel.GetStatus();
            return HcclResult::HCCL_SUCCESS;
        });
        if (ret != HcclResult::HCCL_SUCCESS) {
            HCCL_ERROR("[ChannelProcess::%s] Get ChannelHandle failed.", __func__);
            return ret;
        }
        // 某一个channel状态为失败终态时不直接返回，否则后面的channel无法轮询完，状态无法到达终态；
        if (status == ChannelStatus::FAILED) {
            HCCL_ERROR("[ChannelProcess::%s] FAILED, channel idx[%u], status[%d]", __func__, i, status);
            failCount++;
        }
        if (status == ChannelStatus::SOCKET_TIMEOUT) {
            HCCL_ERROR("[ChannelProcess::%s] TIMEOUT, channel idx[%u], status[%d]", __func__, i, status);
            failCount++;
        }
        if (status == ChannelStatus::RES_LOC_UNAVAIL) {
            HCCL_WARNING(
                "[ChannelProcess::%s] LOC RESOURCE UNAVAILABLE, channel idx[%u], status[%d]", __func__, i, status);
            failCount++;
        }
        if (status == ChannelStatus::RES_RMT_UNAVAIL) {
            HCCL_WARNING(
                "[ChannelProcess::%s] RMT RESOURCE UNAVAILABLE, channel idx[%u], status[%d]", __func__, i, status);
            failCount++;
        }

        readyCount += (status == ChannelStatus::READY) ? 1 : 0;
        statusList[i] = status;
    }
    result = ClassifyBatchStatus(statusList, listNum, readyCount, failCount);
    SaluSleep(ONE_MILLISECOND_OF_USLEEP);
    EXCEPTION_HANDLE_END
    return result;
}

static void PrintChannelStatusDistribution(
    const ChannelHandle* channelList, uint32_t listNum, const std::vector<ChannelStatus>& statusList)
{
    uint32_t ready = 0;
    uint32_t socketOk = 0;
    uint32_t failed = 0;
    for (uint32_t i = 0; i < listNum; i++) {
        if (statusList[i] == ChannelStatus::READY) {
            ready++;
        } else if (statusList[i] == ChannelStatus::SOCKET_OK) {
            socketOk++;
        } else if (statusList[i] == ChannelStatus::FAILED || statusList[i] == ChannelStatus::SOCKET_TIMEOUT) {
            failed++;
        }
    }
    constexpr uint32_t statusLogIntervalSec = 1;
    static thread_local auto lastLog = std::chrono::steady_clock::time_point{};
    auto now = std::chrono::steady_clock::now();
    if (std::chrono::duration_cast<std::chrono::seconds>(now - lastLog).count() >= statusLogIntervalSec) {
        HCCL_RUN_INFO(
            "[%s] batch[0x%llx] link_ready[%u] socket_ok[%u] connecting[%u] abnormal[%u] total[%u]", __func__,
            static_cast<unsigned long long>(channelList[0]), ready, socketOk, listNum - ready - socketOk - failed,
            failed, listNum);
        lastLog = now;
    }
}
HcclResult ChannelProcess::GetChannelsInfo(
    const ChannelHandle* channelList, uint32_t listNum, std::vector<CommEngine>& engines,
    std::vector<HcommChannelDesc>& channelDescs, std::vector<ChannelStatus>& statusList)
{
    EXCEPTION_HANDLE_BEGIN
    CHK_PTR_NULL(channelList);
    CHK_PRT_RET(
        (listNum == 0), HCCL_ERROR("[ChannelProcess::%s] Invalid listNum, listNum[%u]", __func__, listNum),
        HCCL_E_PARA);

    channelDescs.resize(listNum);
    statusList.resize(listNum);
    engines.resize(listNum);
    for (uint32_t i = 0; i < listNum; ++i) {
        HcclResult ret = WithChannelByHandleLocked(
            channelList[i], [i, &engines, &channelDescs, &statusList](Channel& channel) -> HcclResult {
                engines[i] = channel.GetEngine();
                channelDescs[i] = channel.GetChannelDesc();
                statusList[i] = channel.GetStatus();
                return HcclResult::HCCL_SUCCESS;
            });
        if (ret != HcclResult::HCCL_SUCCESS) {
            HCCL_ERROR("[ChannelProcess::%s] Get channel[%u] info failed.", __func__, i);
            return ret;
        }
    }
    PrintChannelStatusDistribution(channelList, listNum, statusList);
    SaluSleep(ONE_MILLISECOND_OF_USLEEP);
    HCCL_DEBUG("[ChannelProcess::%s] SUCCESS.", __func__);
    EXCEPTION_HANDLE_END
    return HCCL_SUCCESS;
}

void ConvertToLinkStatus(const std::vector<ChannelStatus>& internalStatus, std::vector<int32_t>& linkStatusList)
{
    for (size_t i = 0; i < internalStatus.size(); i++) {
        switch (internalStatus[i]) {
            case ChannelStatus::FAILED:
                linkStatusList[i] = HCOMM_CHANNEL_STATUS_FAILED;
                break;
            case ChannelStatus::SOCKET_TIMEOUT:
                linkStatusList[i] = HCOMM_CHANNEL_STATUS_TIMEOUT;
                break;
            case ChannelStatus::READY:
                linkStatusList[i] = HCOMM_CHANNEL_STATUS_READY;
                break;
            case ChannelStatus::RES_LOC_UNAVAIL:
                linkStatusList[i] = HCOMM_CHANNEL_STATUS_RES_LOC_UNAVAIL;
                break;
            case ChannelStatus::RES_RMT_UNAVAIL:
                linkStatusList[i] = HCOMM_CHANNEL_STATUS_RES_RMT_UNAVAIL;
                break;
            default:
                linkStatusList[i] = HCOMM_CHANNEL_STATUS_CONNECTING;
                break;
        }
    }
}

void CopyLinkStatusToOutput(const std::vector<int32_t>& linkStatusList, int32_t* statusList, uint32_t listNum)
{
    for (uint32_t i = 0; i < listNum; i++) {
        statusList[i] = linkStatusList[i];
    }
}

HcclResult ChannelProcess::HandleStatusByEngine(
    const ChannelHandle* channelList, uint32_t listNum, const std::vector<CommEngine>& engines,
    const std::vector<HcommChannelDesc>& channelDescFinals, const std::vector<ChannelStatus>& internalStatus,
    int32_t* statusList)
{
    std::vector<int32_t> linkStatusList(listNum);
    ConvertToLinkStatus(internalStatus, linkStatusList);

    std::map<CommEngine, std::vector<uint32_t>> groups;
    for (uint32_t i = 0; i < listNum; i++) {
        groups[engines[i]].push_back(i);
    }

    for (auto& entry : groups) {
        CommEngine engine = entry.first;
        const std::vector<uint32_t>& indices = entry.second;
        uint32_t subNum = static_cast<uint32_t>(indices.size());
        std::vector<ChannelHandle> subChannels(subNum);
        std::vector<HcommChannelDesc> subDescs(subNum);
        std::vector<int32_t> subLinkStatus(subNum);
        for (uint32_t j = 0; j < subNum; j++) {
            subChannels[j] = channelList[indices[j]];
            subDescs[j] = channelDescFinals[indices[j]];
            subLinkStatus[j] = linkStatusList[indices[j]];
        }

        std::vector<int32_t> subStatus(subNum);
        if (engine == COMM_ENGINE_AICPU || engine == COMM_ENGINE_AICPU_TS) {
            CHK_RET(AicpuTsChannelEntity::HandleStatus(
                subChannels.data(), subNum, engine, subDescs.data(), subLinkStatus, subStatus.data()));
        } else if (engine == COMM_ENGINE_AIV) {
            CHK_RET(AivChannelEntity::HandleStatus(
                subChannels.data(), subNum, subDescs.data(), subLinkStatus, subStatus.data()));
        } else {
            CopyLinkStatusToOutput(subLinkStatus, subStatus.data(), subNum);
        }

        for (uint32_t j = 0; j < subNum; j++) {
            statusList[indices[j]] = subStatus[j];
        }
    }

    return HCCL_SUCCESS;
}

HcclResult
ChannelProcess::CombineHostMemory(const std::vector<std::vector<char>>& hostPackBuffers, hccl::HostMem& hostPackBuf)
{
    if (hostPackBuffers.empty()) {
        HCCL_ERROR("[ChannelProcess::%s] hostPackBuffers is empty, please check.", __func__);
        return HCCL_E_PARA;
    }

    // 将离散数据复制到连续内存中
    u8* dstPtr = static_cast<u8*>(hostPackBuf.ptr()); // 目标内存起始地址
    u64 dstMax = hostPackBuf.size();
    u64 packSize = 0;

    for (const auto& mem : hostPackBuffers) {
        packSize += mem.size();
        CHK_PRT_RET(
            packSize > dstMax,
            HCCL_ERROR(
                "[ChannelProcess::%s] fail, packSize[%llu] is bigger than dstMax[%llu]", __func__, packSize, dstMax),
            HCCL_E_PARA);

        CHK_SAFETY_FUNC_RET(memcpy_s(dstPtr, mem.size(), mem.data(), mem.size()));
        dstPtr += mem.size(); // 移动目标指针
    }

    HCCL_INFO(
        "[ChannelProcess::%s] end of merging host memory, hostPackBuf.addr[%p], hostPackBuf.size[%zu]", __func__,
        hostPackBuf.ptr(), hostPackBuf.size());

    return HCCL_SUCCESS;
}

HcclResult ChannelProcess::FillChannelD2HMap(
    const ChannelHandle* deviceChannelHandles, const ChannelHandle* hostChannelHandles, uint32_t listNum)
{
    CHK_PTR_NULL(deviceChannelHandles);
    CHK_PTR_NULL(hostChannelHandles);
    CHK_PRT_RET(
        (listNum == 0), HCCL_ERROR("[ChannelProcess::%s] Invalid listNum, listNum[%u]", __func__, listNum),
        HCCL_E_PARA);

    int32_t deviceId = 0;
    CHK_RET(hrtGetDevice(&deviceId));

    std::lock_guard<std::mutex> lock(ChannelRegistry().ChannelMapMtx());
    for (uint32_t idx = 0; idx < listNum; idx++) {
        auto deviceChannelHandle = deviceChannelHandles[idx];
        auto hostChannelHandle = hostChannelHandles[idx];
        if (deviceChannelHandle == 0 || hostChannelHandle == 0) {
            continue;
        }
        HCCL_INFO(
            "[ChannelProcess::%s] deviceId[%d], deviceChannelHandle[0x%llx], hostChannelHandle[0x%llx]", __func__,
            deviceId, deviceChannelHandle, hostChannelHandle);
        DeviceChannelKey key{deviceId, deviceChannelHandle};
        ChannelRegistry().ChannelD2HMap()[key] = hostChannelHandle;
        DeviceChannelKey h2dKey{deviceId, hostChannelHandle};
        ChannelRegistry().ChannelH2DMap()[h2dKey] = deviceChannelHandle;
    }

    return HCCL_SUCCESS;
}

HcclResult ChannelProcess::RegisterChannelD2HMap(
    ChannelHandle* deviceChannelHandles, ChannelHandle* hostChannelHandles, uint32_t listNum)
{
    return FillChannelD2HMap(deviceChannelHandles, hostChannelHandles, listNum);
}

HcclResult ChannelProcess::RegisterOriginalChannelHandle(
    const ChannelHandle* deviceChannelHandles, const ChannelHandle* hostChannelHandles, uint32_t listNum)
{
    CHK_PTR_NULL(deviceChannelHandles);
    CHK_PTR_NULL(hostChannelHandles);
    CHK_PRT_RET(
        (listNum == 0), HCCL_ERROR("[ChannelProcess::%s] Invalid listNum, listNum[%u]", __func__, listNum),
        HCCL_E_PARA);

    int32_t deviceId = 0;
    CHK_RET(hrtGetDevice(&deviceId));

    std::lock_guard<std::mutex> lock(ChannelRegistry().ChannelMapMtx());
    for (uint32_t idx = 0; idx < listNum; idx++) {
        if (deviceChannelHandles[idx] == 0 || hostChannelHandles[idx] == 0) {
            continue;
        }
        ChannelRegistry().ChannelDestroyHandleMap()[DeviceChannelKey{deviceId, hostChannelHandles[idx]}]
            = deviceChannelHandles[idx];
    }
    return HCCL_SUCCESS;
}

HcclResult ChannelProcess::RegisterChannelHandleAlias(ChannelHandle publicHandle, ChannelHandle hostHandle)
{
    if (publicHandle == 0 || hostHandle == 0) {
        return HCCL_SUCCESS;
    }
    int32_t deviceId = 0;
    CHK_RET(hrtGetDevice(&deviceId));

    std::lock_guard<std::mutex> lock(ChannelRegistry().ChannelMapMtx());
    DeviceChannelKey key{deviceId, publicHandle};
    ChannelRegistry().ChannelD2HMap()[key] = hostHandle;
    DeviceChannelKey h2dKey{deviceId, hostHandle};
    const auto oldUserHandle = ChannelRegistry().ChannelH2DMap().find(h2dKey);
    ChannelHandle previousUserHandle = 0;
    if (oldUserHandle != ChannelRegistry().ChannelH2DMap().end() && oldUserHandle->second != 0
        && oldUserHandle->second != publicHandle
        && ChannelRegistry().ChannelDestroyHandleMap().find(h2dKey)
               == ChannelRegistry().ChannelDestroyHandleMap().end()) {
        previousUserHandle = oldUserHandle->second;
        ChannelRegistry().ChannelDestroyHandleMap()[h2dKey] = previousUserHandle;
    }
    ChannelRegistry().ChannelH2DMap()[h2dKey] = publicHandle;
    HCCL_INFO(
        "[%s] register channel entity alias, deviceId[%d], entityHandle[0x%llx], hostHandle[0x%llx], "
        "previousUserHandle[0x%llx].",
        __func__, deviceId, publicHandle, hostHandle, previousUserHandle);
    return HCCL_SUCCESS;
}

static HcclResult FillChannelParam(
    HcclChannelUrmaRes& channelParam, const std::string& commTag, hccl::DeviceMem& deviceChannelList,
    hccl::DeviceMem& devicePackBuf, uint32_t listNum, uint32_t totalPackSize, hccl::DeviceMem& channelSizeAddr)
{
    s32 sRet = strncpy_s(channelParam.hcomId, HCOMID_MAX_LENGTH, commTag.c_str(), HCOMID_MAX_LENGTH - 1);
    CHK_PRT_RET(
        sRet != EOK, HCCL_ERROR("[ChannelProcess::%s] str copy fail. return[%d]", __func__, sRet), HCCL_E_INTERNAL);

    // 填充host channel序列化信息
    channelParam.listNum = listNum;
    channelParam.uniqueIdAddr = static_cast<void*>(devicePackBuf.ptr());
    channelParam.uniqueIdSize = totalPackSize;
    channelParam.channelSizeAddr = static_cast<void*>(channelSizeAddr.ptr());

    // 填充device channel handles
    channelParam.channelList = static_cast<void*>(deviceChannelList.ptr());

    // 填充deviceType
    CHK_RET(hrtGetDevice(&channelParam.deviceLogicId));
    DevType devType;
    CHK_RET(hrtGetDeviceType(devType));
    channelParam.deviceType = static_cast<u32>(devType);

    return HCCL_SUCCESS;
}

template <typename T>
static HcclResult
LaunchKernelDeviceParam(const T& channelParam, aclrtBinHandle binHandle, const std::string& kernelName)
{
    hccl::Stream localStream = hccl::Stream(hccl::StreamType::STREAM_TYPE_ONLINE);
    constexpr u32 aicpuStreamMode = 1;
    CHK_RET(hrtStreamSetMode(localStream.ptr(), aicpuStreamMode));

    hccl::DeviceMem addr = hccl::DeviceMem::alloc(sizeof(T));
    CHK_PTR_NULL(addr.ptr());

    CHK_RET(hrtMemSyncCopy(
        addr.ptr(), sizeof(T), &channelParam, sizeof(T), HcclRtMemcpyKind::HCCL_RT_MEMCPY_KIND_HOST_TO_DEVICE));

    uint64_t context = ReinterpretAs<uint64_t>(addr.ptr());

    uint32_t envTimeout = 0;
    auto isGe950 = EqualToOrGreaterThan950();
    if (!isGe950.has_value()) {
        HCCL_ERROR("[%s] get device type failed.", __func__);
        return HCCL_E_RUNTIME;
    }
    if (*isGe950) {
        envTimeout = Hccl::EnvConfig::GetInstance().GetRtsConfig().GetExecTimeOut();
    } else {
        envTimeout = hccl::CommConfiger::GetInstance().GetCommConfigExecTimeOut("");
    }
    s32 timeOut = envTimeout + 25 > std::numeric_limits<u16>::max() ? std::numeric_limits<u16>::max() :
                                                                      envTimeout + 25; // 多25s，避免超时

    CHK_RET(hccl::AicpuAclKernelLaunch(
        localStream.ptr(), static_cast<void*>(&context), sizeof(context), binHandle, kernelName, true,
        static_cast<u16>(timeOut)));

    CHK_RET(hcclStreamSynchronize(localStream.ptr(), timeOut));

    HCCL_INFO("[ChannelProcess::%s] kernel[%s] launch success.", __func__, kernelName.c_str());
    return HCCL_SUCCESS;
}

static HcclResult
LaunchKernel(const HcclChannelUrmaRes& channelParam, aclrtBinHandle binHandle, const std::string& kernelName)
{
    return LaunchKernelDeviceParam(channelParam, binHandle, kernelName);
}

static bool HasAnyPiCiAddr(const std::vector<void*>& addrList)
{
    for (const void* addr : addrList) {
        if (addr != nullptr) {
            return true;
        }
    }
    return false;
}

// launch/update 与 ChannelDestroy 必须由上层串行（本函数持裸 Channel* 做 Ensure/Get）。
static HcclResult
CollectPiCiAddrList(const ChannelHandle* hostChannelHandles, uint32_t listNum, std::vector<void*>& out)
{
    out.assign(listNum, nullptr);
    for (uint32_t i = 0; i < listNum; ++i) {
        auto* channel = ReinterpretAs<Channel*>(hostChannelHandles[i]);
        CHK_RET(channel->EnsureSqContextDevAddr());
        uint64_t addr = channel->GetSqContextDevAddr();
        if (addr != 0) {
            out[i] = ReinterpretAs<void*>(addr);
        }
    }
    return HCCL_SUCCESS;
}

static HcclResult
StageEntityPiCiAddrList(const std::vector<void*>& addrList, hccl::DeviceMem& piCiAddrListDev, void*& outAddrList)
{
    outAddrList = nullptr;
    if (!HasAnyPiCiAddr(addrList)) {
        return HCCL_SUCCESS;
    }
    piCiAddrListDev = hccl::DeviceMem::alloc(addrList.size() * sizeof(void*));
    CHK_PTR_NULL(piCiAddrListDev.ptr());
    CHK_RET(hrtMemSyncCopy(
        piCiAddrListDev.ptr(), addrList.size() * sizeof(void*), addrList.data(), addrList.size() * sizeof(void*),
        HcclRtMemcpyKind::HCCL_RT_MEMCPY_KIND_HOST_TO_DEVICE));
    outAddrList = static_cast<void*>(piCiAddrListDev.ptr());
    return HCCL_SUCCESS;
}

static HcclResult PackAicpuTsChannelH2DRes(ChannelHandle hostChannelHandle, std::vector<char>& hostPackBuffer)
{
    CHK_PRT_RET(
        hostChannelHandle == 0, HCCL_ERROR("[ChannelProcess::%s] hostChannelHandle is null.", __func__), HCCL_E_PARA);
    Channel* channel = ReinterpretAs<Channel*>(hostChannelHandle);
    switch (channel->GetChannelKind()) {
        case HcommChannelKind::AICPU_TS_URMA:
            return ReinterpretAs<AicpuTsUrmaChannel*>(hostChannelHandle)->H2DResPack(hostPackBuffer);
        case HcommChannelKind::AICPU_TS_UBOE:
            return ReinterpretAs<AicpuTsUboeChannel*>(hostChannelHandle)->H2DResPack(hostPackBuffer);
        case HcommChannelKind::AICPU_TS_UB_RTP:
            return ReinterpretAs<AicpuTsUbRtpChannel*>(hostChannelHandle)->H2DResPack(hostPackBuffer);
        case HcommChannelKind::AICPU_TS_ROCE_HOST_LOC:
            return ReinterpretAs<AicpuTsRoceHostLocChannel*>(hostChannelHandle)->H2DResPack(hostPackBuffer);
        default:
            HCCL_ERROR(
                "[ChannelProcess::%s] unsupported channel kind[%s].", __func__,
                HcommChannelKindToString(channel->GetChannelKind()));
            return HCCL_E_NOT_SUPPORT;
    }
}

HcclResult ChannelProcess::CopyUpdateKernelPackResToDevice(
    const std::vector<std::vector<char>>& hostPackBuffers, const std::vector<u32>& channelSizeVec,
    uint32_t totalListNum, hccl::DeviceMem& channelSizeAddr, hccl::DeviceMem& devicePackBuf)
{
    channelSizeAddr = hccl::DeviceMem::alloc(channelSizeVec.size() * sizeof(u32));
    CHK_PTR_NULL(channelSizeAddr.ptr());
    CHK_RET(hrtMemSyncCopy(
        channelSizeAddr.ptr(), channelSizeVec.size() * sizeof(u32), channelSizeVec.data(),
        channelSizeVec.size() * sizeof(u32), HcclRtMemcpyKind::HCCL_RT_MEMCPY_KIND_HOST_TO_DEVICE));

    hccl::HostMem hostPackBuf = hccl::HostMem::alloc(totalListNum);
    CHK_PTR_NULL(hostPackBuf.ptr());
    u8* dstPtr = static_cast<u8*>(hostPackBuf.ptr());
    const u64 dstMax = static_cast<u64>(totalListNum);
    u64 copiedSize = 0;
    for (const auto& mem : hostPackBuffers) {
        const u64 memSize = static_cast<u64>(mem.size());
        CHK_PRT_RET(
            copiedSize > dstMax,
            HCCL_ERROR(
                "[ChannelProcess::%s] copiedSize[%llu] is bigger than dstMax[%llu]", __func__, copiedSize, dstMax),
            HCCL_E_PARA);
        const u64 remainingSize = dstMax - copiedSize;
        CHK_PRT_RET(
            memSize > remainingSize,
            HCCL_ERROR(
                "[ChannelProcess::%s] memSize[%llu] is bigger than remainingSize[%llu]", __func__, memSize,
                remainingSize),
            HCCL_E_PARA);
        CHK_SAFETY_FUNC_RET(memcpy_s(dstPtr, remainingSize, mem.data(), mem.size()));
        dstPtr += mem.size();
        copiedSize += memSize;
    }
    CHK_PRT_RET(
        copiedSize != dstMax,
        HCCL_ERROR("[ChannelProcess::%s] copiedSize[%llu] is not equal to dstMax[%llu]", __func__, copiedSize, dstMax),
        HCCL_E_PARA);

    devicePackBuf = hccl::DeviceMem::alloc(totalListNum);
    CHK_PTR_NULL(devicePackBuf.ptr());
    CHK_RET(hrtMemSyncCopy(
        devicePackBuf.ptr(), totalListNum, hostPackBuf.ptr(), totalListNum,
        HcclRtMemcpyKind::HCCL_RT_MEMCPY_KIND_HOST_TO_DEVICE));
    return HCCL_SUCCESS;
}

static HcclResult CopyDeviceChannelHandlesToDeviceMem(
    ChannelHandle* deviceChannelHandles, uint32_t listNum, hccl::DeviceMem& deviceChannelList)
{
    deviceChannelList = hccl::DeviceMem::alloc(listNum * sizeof(ChannelHandle));
    CHK_PTR_NULL(deviceChannelList.ptr());
    CHK_RET(hrtMemSyncCopy(
        deviceChannelList.ptr(), listNum * sizeof(ChannelHandle), deviceChannelHandles, listNum * sizeof(ChannelHandle),
        HcclRtMemcpyKind::HCCL_RT_MEMCPY_KIND_HOST_TO_DEVICE));
    return HCCL_SUCCESS;
}

HcclResult ChannelProcess::PackHostChannelResToDeviceMem(
    ChannelHandle* hostChannelHandles, uint32_t listNum, hccl::DeviceMem& channelSizeMem, hccl::DeviceMem& packDataMem,
    uint32_t& totalPackSize)
{
    CHK_PTR_NULL(hostChannelHandles);

    // 获取host侧序列化的地址
    std::vector<std::vector<char>> hostPackBuffers(listNum);
    totalPackSize = 0;
    std::vector<u32> channelSizeVec{};
    for (uint32_t index = 0; index < listNum; index++) {
        Channel* channel = ReinterpretAs<Channel*>(hostChannelHandles[index]);
        CHK_PTR_NULL(channel);
        if (channel->GetChannelKind() != HcommChannelKind::AICPU_TS_URMA) {
            CHK_RET(PackAicpuTsChannelH2DRes(hostChannelHandles[index], hostPackBuffers[index]));
        } else {
            auto aicpuTsUrmaChannel = ReinterpretAs<AicpuTsUrmaChannel*>(hostChannelHandles[index]);
            CHK_RET(aicpuTsUrmaChannel->H2DResPack(hostPackBuffers[index]));
        }
        uint32_t packSize = static_cast<uint32_t>(hostPackBuffers[index].size());
        totalPackSize += packSize;
        channelSizeVec.push_back(packSize);
    }
    HCCL_INFO("[ChannelProcess::%s] totalPackSize[%u]", __func__, totalPackSize);

    return CopyUpdateKernelPackResToDevice(hostPackBuffers, channelSizeVec, totalPackSize, channelSizeMem, packDataMem);
}

HcclResult ChannelProcess::LaunchChannelKernelCommon(
    ChannelHandle* channelHandles, ChannelHandle* hostChannelHandles, const HcommChannelDesc* hcommDesc,
    uint32_t listNum, const std::string& commTag, aclrtBinHandle binHandle, const std::string& kernelName)
{
    CHK_PTR_NULL(channelHandles);
    CHK_PTR_NULL(hostChannelHandles);
    CHK_PRT_RET(
        (listNum == 0), HCCL_ERROR("[ChannelProcess::%s] Invalid listNum, listNum[%u]", __func__, listNum),
        HCCL_E_PARA);

    HCCL_RUN_INFO("[%s] listNum[%u], commTag[%s]", __func__, listNum, commTag.c_str());
    std::vector<std::vector<char>> hostPackBuffers(listNum);
    HcclChannelUrmaRes channelParam{};
    CHK_SAFETY_FUNC_RET(memset_s(&channelParam, sizeof(channelParam), 0, sizeof(channelParam)));

    std::vector<void*> piCiAddrList;
    CHK_RET(CollectPiCiAddrList(hostChannelHandles, listNum, piCiAddrList));
    hccl::DeviceMem piCiAddrListDev;
    CHK_RET(StageEntityPiCiAddrList(piCiAddrList, piCiAddrListDev, channelParam.entityPiCiAddrList));

    // 获取host侧序列化的地址
    std::vector<u32> channelSizeVec{};
    uint32_t totalListNum = 0;
    for (uint32_t index = 0; index < listNum; index++) {
        if (hcommDesc[index].remoteEndpoint.protocol == CommProtocol::COMM_PROTOCOL_PCIE) {
            auto aicpuTsP2pChannel = ReinterpretAs<AicpuTsP2pChannel*>(hostChannelHandles[index]);
            CHK_PRT(aicpuTsP2pChannel->H2DResPack(hostPackBuffers[index]));
        } else if (hcommDesc[index].remoteEndpoint.protocol == CommProtocol::COMM_PROTOCOL_UBOE) {
            auto aicpuTsUboeChannel = ReinterpretAs<AicpuTsUboeChannel*>(hostChannelHandles[index]);
            CHK_PRT(aicpuTsUboeChannel->H2DResPack(hostPackBuffers[index]));
        } else if (hcommDesc[index].remoteEndpoint.protocol == CommProtocol::COMM_PROTOCOL_UB_RTP) {
            auto aicpuTsUbRtpChannel = ReinterpretAs<AicpuTsUbRtpChannel*>(hostChannelHandles[index]);
            CHK_PRT(aicpuTsUbRtpChannel->H2DResPack(hostPackBuffers[index]));
        } else if (hcommDesc[index].remoteEndpoint.protocol == CommProtocol::COMM_PROTOCOL_ROCE) {
            auto aicpuTsRoceHostLocChannel = ReinterpretAs<AicpuTsRoceHostLocChannel*>(hostChannelHandles[index]);
            CHK_PRT(aicpuTsRoceHostLocChannel->H2DResPack(hostPackBuffers[index]));
        } else {
            auto aicpuTsUrmaChannel = ReinterpretAs<AicpuTsUrmaChannel*>(hostChannelHandles[index]);
            CHK_PRT(aicpuTsUrmaChannel->H2DResPack(hostPackBuffers[index]));
        }
        totalListNum += hostPackBuffers[index].size();
        channelSizeVec.push_back(hostPackBuffers[index].size());
    }
    HCCL_INFO("[ChannelProcess::%s] totalListNum[%u]", __func__, totalListNum);

    // 分配连续的host内存，将序列化的地址放入其中
    hccl::HostMem hostPackBuf = hccl::HostMem::alloc(totalListNum);
    CHK_PTR_NULL(hostPackBuf.ptr());
    CHK_RET(CombineHostMemory(hostPackBuffers, hostPackBuf));
    hccl::DeviceMem devicePackBuf = hccl::DeviceMem::alloc(totalListNum);
    CHK_PTR_NULL(devicePackBuf.ptr());

    // 将host侧序列化内容拷贝到device侧内存中
    CHK_RET(hrtMemSyncCopy(
        devicePackBuf.ptr(), totalListNum, hostPackBuf.ptr(), totalListNum,
        HcclRtMemcpyKind::HCCL_RT_MEMCPY_KIND_HOST_TO_DEVICE));

    hccl::DeviceMem channelSizeAddr = hccl::DeviceMem::alloc(channelSizeVec.size() * sizeof(u32));
    CHK_PTR_NULL(channelSizeAddr.ptr());

    CHK_RET(hrtMemSyncCopy(
        channelSizeAddr.ptr(), channelSizeVec.size() * sizeof(u32), channelSizeVec.data(),
        channelSizeVec.size() * sizeof(u32), HcclRtMemcpyKind::HCCL_RT_MEMCPY_KIND_HOST_TO_DEVICE));
    // 为device侧的channelList分配内存
    hccl::DeviceMem deviceChannelList = hccl::DeviceMem::alloc(listNum * sizeof(ChannelHandle));
    CHK_PTR_NULL(deviceChannelList.ptr());

    CHK_RET(FillChannelParam(
        channelParam, commTag, deviceChannelList, devicePackBuf, listNum, totalListNum, channelSizeAddr));

    // ctx模式：检测channel是否预分配了ctx，复用deviceChannelList填ctx指针，跳过D2H
    bool isCtxMode = false;
    CHK_RET(AicpuTsChannelEntity::TryFillCtxList(
        hostChannelHandles, listNum, deviceChannelList, channelParam.ctxList, isCtxMode));

    // 调用抽离的通用内核启动函数
    CHK_RET(LaunchKernel(channelParam, binHandle, kernelName));

    if (!isCtxMode) {
        // 将device侧的channelList拷贝回host侧的channelList
        CHK_RET(hrtMemSyncCopy(
            channelHandles, listNum * sizeof(ChannelHandle), deviceChannelList.ptr(), listNum * sizeof(ChannelHandle),
            HcclRtMemcpyKind::HCCL_RT_MEMCPY_KIND_DEVICE_TO_HOST));

        CHK_RET(FillChannelD2HMap(channelHandles, hostChannelHandles, listNum));
    }

    HCCL_INFO("[ChannelProcess::%s] channel kernel launch success.", __func__);
    return HCCL_SUCCESS;
}

HcclResult ChannelProcess::ChannelKernelLaunchForBase(
    ChannelHandle* channelHandles, ChannelHandle* hostChannelHandles, HcommChannelDesc* hcommDesc, uint32_t listNum,
    aclrtBinHandle binHandle)
{
    return LaunchChannelKernelCommon(
        channelHandles, hostChannelHandles, hcommDesc, listNum, "", binHandle, "RunAicpuChannelInitV2");
}

namespace {

    struct KHost {
        std::vector<std::shared_ptr<hccl::DeviceMem>> mem;
        std::vector<void*> ptr;
        std::vector<u64> sz;
        std::vector<u32> kind;
    };

    struct KDev {
        hccl::DeviceMem data;
        hccl::DeviceMem size;
        hccl::DeviceMem type;
    };

    HcclResult PackHost(ChannelHandle* host, uint32_t n, HcommChannelKind k, KHost& out)
    {
        out.mem.resize(n);
        out.ptr.resize(n);
        out.sz.resize(n);
        out.kind.resize(n);
        for (uint32_t i = 0; i < n; ++i) {
            auto* channel = ReinterpretAs<Channel*>(host[i]);
            CHK_PTR_NULL(channel);
            CHK_RET(channel->Serialize(out.mem[i]));
            CHK_PTR_NULL(out.mem[i]);
            CHK_PTR_NULL(out.mem[i]->ptr());
            out.ptr[i] = out.mem[i]->ptr();
            out.sz[i] = out.mem[i]->size();
            out.kind[i] = static_cast<u32>(k);
        }
        return HCCL_SUCCESS;
    }

    HcclResult PushDev(uint32_t n, const KHost& in, KDev& out)
    {
        out.data = hccl::DeviceMem::alloc(n * sizeof(void*));
        CHK_PTR_NULL(out.data.ptr());
        out.size = hccl::DeviceMem::alloc(n * sizeof(u64));
        CHK_PTR_NULL(out.size.ptr());
        out.type = hccl::DeviceMem::alloc(n * sizeof(u32));
        CHK_PTR_NULL(out.type.ptr());

        CHK_RET(hrtMemSyncCopy(
            out.data.ptr(), n * sizeof(void*), in.ptr.data(), n * sizeof(void*),
            HcclRtMemcpyKind::HCCL_RT_MEMCPY_KIND_HOST_TO_DEVICE));
        CHK_RET(hrtMemSyncCopy(
            out.size.ptr(), n * sizeof(u64), in.sz.data(), n * sizeof(u64),
            HcclRtMemcpyKind::HCCL_RT_MEMCPY_KIND_HOST_TO_DEVICE));
        CHK_RET(hrtMemSyncCopy(
            out.type.ptr(), n * sizeof(u32), in.kind.data(), n * sizeof(u32),
            HcclRtMemcpyKind::HCCL_RT_MEMCPY_KIND_HOST_TO_DEVICE));
        return HCCL_SUCCESS;
    }

} // namespace

HcclResult ChannelProcess::LaunchCommonChannelKernel(
    ChannelHandle* channelHandles, ChannelHandle* hostChannelHandles, uint32_t listNum, uint32_t channelKind,
    aclrtBinHandle binHandle)
{
    HCCL_RUN_INFO("[%s] listNum[%u] HcommChannelRes path", __func__, listNum);
    CHK_PRT_RET(
        (listNum == 0), HCCL_ERROR("[ChannelProcess::%s] Invalid listNum, listNum[%u]", __func__, listNum),
        HCCL_E_PARA);

    const HcommChannelKind kind = static_cast<HcommChannelKind>(channelKind);
    KHost host;
    CHK_RET(PackHost(hostChannelHandles, listNum, kind, host));
    KDev dev;
    CHK_RET(PushDev(listNum, host, dev));

    hccl::DeviceMem deviceChannelList = hccl::DeviceMem::alloc(listNum * sizeof(ChannelHandle));
    CHK_PTR_NULL(deviceChannelList.ptr());

    HcommChannelRes channelParam{};
    channelParam.channelList = static_cast<void*>(deviceChannelList.ptr());
    channelParam.listNum = listNum;
    channelParam.channelDataListAddr = static_cast<void*>(dev.data.ptr());
    channelParam.channelDataSizeListAddr = static_cast<void*>(dev.size.ptr());
    channelParam.channelTypeListAddr = static_cast<void*>(dev.type.ptr());
    CHK_RET(hrtGetDevice(&channelParam.deviceInfo.deviceLogicId));
    CHK_RET(hrtGetDevicePhyIdByIndex(
        static_cast<u32>(channelParam.deviceInfo.deviceLogicId), channelParam.deviceInfo.devicePhyId));
    DevType devType;
    CHK_RET(hrtGetDeviceType(devType));
    channelParam.deviceInfo.deviceType = static_cast<u32>(devType);

    // ctx模式：检测channel是否预分配了ctx，复用deviceChannelList填ctx指针，跳过D2H
    bool isCtxMode = false;
    CHK_RET(AicpuTsChannelEntity::TryFillCtxList(
        hostChannelHandles, listNum, deviceChannelList, channelParam.ctxList, isCtxMode));

    CHK_RET(LaunchKernelDeviceParam(channelParam, binHandle, "RunAicpuChannelInitV3"));

    if (!isCtxMode) {
        CHK_RET(hrtMemSyncCopy(
            channelHandles, listNum * sizeof(ChannelHandle), deviceChannelList.ptr(), listNum * sizeof(ChannelHandle),
            HcclRtMemcpyKind::HCCL_RT_MEMCPY_KIND_DEVICE_TO_HOST));

        CHK_RET(FillChannelD2HMap(channelHandles, hostChannelHandles, listNum));
    }
    HCCL_INFO("[ChannelProcess::%s] channel kernel (HcommChannelRes) launch success.", __func__);
    return HCCL_SUCCESS;
}

static bool Is950PlusChannelKind(HcommChannelKind kind)
{
    return kind == HcommChannelKind::AICPU_TS_URMA || kind == HcommChannelKind::AICPU_TS_UBOE
           || kind == HcommChannelKind::AICPU_TS_UB_RTP || kind == HcommChannelKind::AICPU_TS_ROCE_HOST_LOC
           || kind == HcommChannelKind::AICPU_TS_PCIE;
}

HcclResult ChannelProcess::LaunchChannelKernel(
    ChannelHandle* channelHandles, ChannelHandle* hostChannelHandles, HcommChannelDesc* hcommDesc, uint32_t listNum,
    aclrtBinHandle binHandle)
{
    HCCL_RUN_INFO("[%s] listNum[%u]", __func__, listNum);
    CHK_PRT_RET(listNum == 0U, HCCL_ERROR("[ChannelProcess::%s] listNum is 0", __func__), HCCL_E_PARA);
    auto* ch = ReinterpretAs<Channel*>(hostChannelHandles[0]);
    CHK_PTR_NULL(ch);
    HcommChannelKind channelKind = ch->GetChannelKind();
    // 防御性校验：同一批 channel 必须走同一路径（950 或 910），不允许混用
    bool is950PlusChannelKind = Is950PlusChannelKind(channelKind);
    for (uint32_t i = 1; i < listNum; ++i) {
        auto* curCh = ReinterpretAs<Channel*>(hostChannelHandles[i]);
        CHK_PTR_NULL(curCh);
        HcommChannelKind curKind = curCh->GetChannelKind();
        if (Is950PlusChannelKind(curKind) != is950PlusChannelKind) {
            HCCL_ERROR(
                "[ChannelProcess::%s] mixed channel kind in one batch: index[0] kind[%s] vs index[%u] kind[%s]",
                __func__, HcommChannelKindToString(channelKind), i, HcommChannelKindToString(curKind));
            return HCCL_E_PARA;
        }
    }
    if (is950PlusChannelKind) {
        return ChannelKernelLaunchForBase(channelHandles, hostChannelHandles, hcommDesc, listNum, binHandle);
    }
    return LaunchCommonChannelKernel(
        channelHandles, hostChannelHandles, listNum, static_cast<uint32_t>(channelKind), binHandle);
}

HcclResult ChannelProcess::PrepareUserChannels(
    ChannelHandle* targetChannels, ChannelHandle* userChannels, HcommChannelDesc* channelDescs, uint32_t channelNum,
    CommEngine engine)
{
    CHK_PTR_NULL(targetChannels);
    CHK_PTR_NULL(userChannels);
    CHK_PRT_RET(
        (channelNum == 0), HCCL_ERROR("[ChannelProcess::%s] Invalid channelNum, channelNum[%u]", __func__, channelNum),
        HCCL_E_PARA);

    HCCL_INFO(
        "[ChannelProcess::%s] engine[%s], channelNum[%u].", __func__,
        GetEnumToString(GetCommEngineStatusStrMap(), engine).c_str(), channelNum);
    if (engine == COMM_ENGINE_AICPU || engine == COMM_ENGINE_AICPU_TS) {
        CHK_RET(AicpuTsChannelEntity::PreAllocChannels(targetChannels, userChannels, channelDescs, channelNum));
    } else if (engine == COMM_ENGINE_AIV) {
        CHK_RET(AivChannelEntity::PreAllocChannels(targetChannels, userChannels, channelDescs, channelNum));
    } else {
        HCCL_INFO(
            "[ChannelProcess::%s] engine[%s] no need to pre-alloc.", __func__,
            GetEnumToString(GetCommEngineStatusStrMap(), engine).c_str());
        for (uint32_t i = 0; i < channelNum; i++) {
            userChannels[i] = targetChannels[i];
        }
    }
    return HCCL_SUCCESS;
}

HcclResult ChannelProcess::ChannelGetNotifyNum(ChannelHandle channelHandle, uint32_t* notifyNum)
{
    return WithChannelByHandleLocked(channelHandle, [&notifyNum](Channel& channel) -> HcclResult {
        channel.GetNotifyNum(notifyNum);
        return HcclResult::HCCL_SUCCESS;
    });
}

HcclResult ChannelProcess::ChannelGetRemoteMems(
    ChannelHandle channelHandle, uint32_t* memNum, CommMem** remoteMem, char*** memInfos)
{
    CHK_PTR_NULL(remoteMem);
    CHK_PTR_NULL(memNum);
    CHK_PTR_NULL(memInfos);

    return WithChannelByHandleLocked(channelHandle, [&memNum, &remoteMem, &memInfos](Channel& channel) -> HcclResult {
        return channel.GetRemoteMems(memNum, remoteMem, memInfos);
    });
}

HcclResult ChannelProcess::ChannelGetDesc(ChannelHandle channelHandle, HcommChannelDesc* channelDesc)
{
    CHK_PTR_NULL(channelDesc);
    return WithChannelByHandleLocked(channelHandle, [&channelDesc](Channel& channel) -> HcclResult {
        *channelDesc = channel.GetChannelDesc();
        return HcclResult::HCCL_SUCCESS;
    });
}

HcclResult ChannelProcess::PreAllocSqContexts(ChannelHandle hostChannelHandle)
{
    // 通过 shared_ptr 持有 Channel，使对象在判定与预分配期间不被 ChannelDestroy 析构。
    // 锁仍只覆盖注册表查找，device 内存在锁外分配。
    return WithChannelByHandleLocked(
        hostChannelHandle, [hostChannelHandle, funcName = __func__](Channel& channel) -> HcclResult {
            const HcommChannelKind kind = channel.GetChannelKind();
            if (kind != HcommChannelKind::AICPU_TS_URMA && kind != HcommChannelKind::AICPU_TS_UBOE
                && kind != HcommChannelKind::AICPU_TS_UB_RTP) {
                HCCL_INFO(
                    "[ChannelProcess::%s] skip prealloc sqContext, handle[0x%llx], kind[%s]", funcName,
                    static_cast<unsigned long long>(hostChannelHandle), HcommChannelKindToString(kind));
                return HCCL_SUCCESS;
            }
            auto* entity = channel.GetChannelEntity();
            CHK_PTR_NULL(entity, funcName);
            if (entity->IsDeviceEntityReady()) {
                HCCL_INFO(
                    "[ChannelProcess::%s] device entity ready, skip prealloc sqContext, handle[0x%llx]", funcName,
                    static_cast<unsigned long long>(hostChannelHandle));
                return HCCL_SUCCESS;
            }
            // URMA 预分配也走 Ensure 接口，不再按类型直达。
            return channel.EnsureSqContextDevAddr();
        });
}

HcclResult ChannelProcess::ChannelIsAicpuTsEntity(ChannelHandle channelHandle, bool& isAicpuTsEntity)
{
    isAicpuTsEntity = false;
    return WithChannelByHandleLocked(channelHandle, [&isAicpuTsEntity](Channel& channel) -> HcclResult {
        isAicpuTsEntity = channel.GetChannelKind() == HcommChannelKind::AICPU_TS_URMA
                          || channel.GetChannelKind() == HcommChannelKind::AICPU_TS_UBOE
                          || channel.GetChannelKind() == HcommChannelKind::AICPU_TS_UB_RTP
                          || channel.GetChannelKind() == HcommChannelKind::AICPU_TS_PCIE;
        return HcclResult::HCCL_SUCCESS;
    });
}

HcclResult ChannelProcess::CcuChannelGetRmtMemToken(ChannelHandle channelHandle, uint64_t srcVa, uint64_t& tokenInfo)
{
    return WithChannelByHandleLocked(
        channelHandle, [&srcVa, &tokenInfo, func = __func__](Channel& channel) -> HcclResult {
            auto* ccuChannel = dynamic_cast<CcuUrmaChannel*>(&channel);
            CHK_PTR_NULL(ccuChannel, func);
            return ccuChannel->CcuGetRmtMemToken(srcVa, tokenInfo);
        });
}

HcclResult ChannelProcess::ChannelGet(const ChannelHandle channelHandle, void** channel)
{
    CHK_PTR_NULL(channel);
    int32_t deviceId = 0;
    CHK_RET(hrtGetDevice(&deviceId));

    std::lock_guard<std::mutex> lock(ChannelRegistry().ChannelMapMtx());
    DeviceChannelKey key{deviceId, channelHandle};
    const auto& D2HhandleIter = ChannelRegistry().ChannelD2HMap().find(key);
    if (D2HhandleIter == ChannelRegistry().ChannelD2HMap().end()) {
        HCCL_ERROR("[ChannelProcess::%s] deviceId[%d], channel[%llx] not found.", __func__, deviceId, channelHandle);
        return HcclResult::HCCL_E_NOT_FOUND;
    }

    const auto handle = D2HhandleIter->second;
    const auto& handleIter = ChannelRegistry().ChannelMap().find(handle);
    if (handleIter == ChannelRegistry().ChannelMap().end()) {
        HCCL_ERROR("[ChannelProcess::%s] deviceId[%d], channel[%llx] not found.", __func__, deviceId, handle);
        return HcclResult::HCCL_E_NOT_FOUND;
    }
    *channel = ReinterpretAs<void*>(handleIter->second.get());
    return HcclResult::HCCL_SUCCESS;
}

// 校验并构建 CCU Channel 实体快照；remoteBuffers 借用线程本地数组，调用方须在下一次查询前完成深拷贝。
HcclResult ChannelProcess::CcuChannelGetEntity(ChannelHandle channelHandle, HcommCcuChannelEntity* channelEntity)
{
    CHK_PTR_NULL(channelEntity);
    *channelEntity = HcommCcuChannelEntity{};

    // remoteBuffers 写入线程本地存储，地址独立于 Channel 生命周期。
    thread_local std::vector<RegedBufferEntity> remoteBuffers{};
    HcclResult ret
        = WithChannelByHandleLocked(channelHandle, [channelEntity, func = __func__](Channel& channel) -> HcclResult {
              auto* ccuChannel = dynamic_cast<CcuUrmaChannel*>(&channel);
              CHK_PRT_RET(
                  ccuChannel == nullptr,
                  HCCL_WARNING(
                      "[%s] channel is not a CcuUrmaChannel, channelKind[%s].", func,
                      HcommChannelKindToString(channel.GetChannelKind())),
                  HCCL_E_NOT_SUPPORT);

              remoteBuffers.clear();
              CHK_RET(ccuChannel->BuildHcommCcuChannelEntity(*channelEntity, remoteBuffers), func);
              return HCCL_SUCCESS;
          });
    if (ret != HCCL_SUCCESS) {
        *channelEntity = HcommCcuChannelEntity{};
    }
    return ret;
}

HcclResult
ChannelProcess::ChannelKernelDestroy(ChannelHandle* channelHandles, uint32_t listNum, aclrtBinHandle binHandle)
{
    HCCL_RUN_INFO("[%s] listNum[%u]", __func__, listNum);
    HcclChannelUrmaRes channelParam{};
    CHK_SAFETY_FUNC_RET(memset_s(&channelParam, sizeof(channelParam), 0, sizeof(channelParam)));

    // 将 host 侧的 channel handles 拷贝到 device 内存，供内核使用
    hccl::DeviceMem deviceChannelList = hccl::DeviceMem::alloc(listNum * sizeof(ChannelHandle));
    CHK_PTR_NULL(deviceChannelList.ptr());
    CHK_RET(hrtMemSyncCopy(
        deviceChannelList.ptr(), listNum * sizeof(ChannelHandle), channelHandles, listNum * sizeof(ChannelHandle),
        HcclRtMemcpyKind::HCCL_RT_MEMCPY_KIND_HOST_TO_DEVICE));

    // 填充 channelParam（只需 channelList 和 listNum）
    channelParam.channelList = static_cast<void*>(deviceChannelList.ptr());
    channelParam.listNum = listNum;

    // 下 kernel
    std::string kernelName = "RunAicpuChannelDestroyV2";

    // 调用抽离的通用内核启动函数
    CHK_RET(LaunchKernel(channelParam, binHandle, kernelName));

    HCCL_INFO("[ChannelProcess::%s] channel kernel destroy success.", __func__);
    return HCCL_SUCCESS;
}

HcclResult ChannelProcess::RemoveSingleChannel(
    int32_t deviceId, ChannelHandle inHandle, std::vector<ChannelHandle>& deviceHandles, void* retainedChannels)
{
    // 优先通过 H2D 映射解析句柄，未命中则保留输入。
    ChannelHandle deviceHandle = inHandle;
    DeviceChannelKey h2dKey{deviceId, inHandle};
    auto h2dIt = ChannelRegistry().ChannelH2DMap().find(h2dKey);
    if (h2dIt != ChannelRegistry().ChannelH2DMap().end()) {
        deviceHandle = h2dIt->second;
    }

    DeviceChannelKey key{deviceId, deviceHandle};
    auto itH = ChannelRegistry().ChannelD2HMap().find(key);
    if (itH == ChannelRegistry().ChannelD2HMap().end()) {
        HCCL_ERROR(
            "[Hcomm][ChannelProcess::%s] failed to find handle mapping in ChannelD2HMap, deviceId[%d], "
            "inHandle[0x%llx].",
            __func__, deviceId, inHandle);
        return HcclResult::HCCL_E_NOT_FOUND;
    }
    const ChannelHandle mappedHandle = itH->second;
    // H2D 保存当前用户句柄（Entity）；destroy 映射保留原始 device channel 句柄。
    const DeviceChannelKey hostKey{deviceId, mappedHandle};

    auto itC = ChannelRegistry().ChannelMap().find(mappedHandle);
    if (itC == ChannelRegistry().ChannelMap().end()) {
        HCCL_ERROR(
            "[Hcomm][ChannelProcess::%s] failed to find channel in ChannelMap, deviceId[%d], inHandle[0x%llx], "
            "mappedHandle[0x%llx].",
            __func__, deviceId, inHandle, mappedHandle);
        return HcclResult::HCCL_E_NOT_FOUND;
    }
    CHK_SMART_PTR_NULL(itC->second);
    const CommEngine engine = itC->second->GetEngine();
    // 收集 AICPU/AICPU_TS 通道的 device 句柄，供销毁 kernel 批量清理 device 侧通道资源
    if (engine == COMM_ENGINE_AICPU || engine == COMM_ENGINE_AICPU_TS) {
        const auto itDestroy = ChannelRegistry().ChannelDestroyHandleMap().find(hostKey);
        if (itDestroy != ChannelRegistry().ChannelDestroyHandleMap().end()) {
            deviceHandle = itDestroy->second;
        }
        deviceHandles.push_back(deviceHandle);
    }

    HCCL_INFO(
        "[Hcomm][ChannelProcess::%s] erase channel: deviceId[%d], inHandle[0x%llx], mappedHandle[0x%llx], ptr[%p]",
        __func__, deviceId, inHandle, mappedHandle, itC->second.get());

    auto* retained = static_cast<std::vector<std::shared_ptr<Channel>>*>(retainedChannels);
    if (retained != nullptr) {
        // device destroy 仍需通过 ctx 解包实际句柄，移除索引后保留 Channel/ctx 的所有权。
        retained->push_back(itC->second);
    }
    ChannelRegistry().ChannelMap().erase(itC);

    for (auto it = ChannelRegistry().ChannelD2HMap().begin(); it != ChannelRegistry().ChannelD2HMap().end();) {
        if (it->first.deviceId == deviceId && it->second == mappedHandle) {
            it = ChannelRegistry().ChannelD2HMap().erase(it);
        } else {
            ++it;
        }
    }
    // 同步删除 H2D 反向映射（键为 {deviceId, host 句柄}）
    ChannelRegistry().ChannelH2DMap().erase(hostKey);
    ChannelRegistry().ChannelDestroyHandleMap().erase(hostKey);
    return HCCL_SUCCESS;
}

HcclResult ChannelProcess::ChannelDestroy(const ChannelHandle* channels, uint32_t channelNum, aclrtBinHandle binHandle)
{
    CHK_PTR_NULL(channels);
    CHK_PRT_RET((channelNum == 0), HCCL_ERROR("[ChannelProcess::%s] Invalid channelNum[0]", __func__), HCCL_E_PARA);
    HCCL_INFO("[ChannelProcess::%s] START. channelNum[%u].", __func__, channelNum);

    int32_t deviceId = 0;
    CHK_RET(hrtGetDevice(&deviceId));

    std::vector<ChannelHandle> deviceHandles;
    deviceHandles.reserve(channelNum);
    // 在同步 device 销毁调用返回前持有 Channel；无 kernel 的路径保持原有释放时机。
    std::vector<std::shared_ptr<Channel>> retainedChannels;
    auto* channelsToRetain = binHandle != nullptr ? &retainedChannels : nullptr;
    if (channelsToRetain != nullptr) {
        retainedChannels.reserve(channelNum);
    }

    {
        std::lock_guard<std::mutex> lock(ChannelRegistry().ChannelMapMtx());
        for (uint32_t i = 0; i < channelNum; ++i) {
            HcclResult ret = RemoveSingleChannel(deviceId, channels[i], deviceHandles, channelsToRetain);
            if (ret != HCCL_SUCCESS) {
                return ret;
            }
        }
    }

    if (!deviceHandles.empty() && binHandle != nullptr) {
        auto launchChannelDestroy = [&deviceHandles, binHandle]() {
            return ChannelKernelDestroy(deviceHandles.data(), deviceHandles.size(), binHandle);
        };
        HcclResult launchRet = LaunchTeardownKernel(launchChannelDestroy);
        CHK_PRT_RET(
            launchRet != HCCL_SUCCESS,
            HCCL_ERROR(
                "[ChannelProcess::%s] channel destroy kernel launch failed, ret[0x%llx].", __func__,
                HCCL_ERROR_CODE(launchRet)),
            launchRet);
    }
    HCCL_INFO("[ChannelProcess::%s] SUCCESS.", __func__);
    return HCCL_SUCCESS;
}

HcclResult ChannelProcess::ChannelClean(const ChannelHandle* channelList, uint32_t channelNum)
{
    CHK_PTR_NULL(channelList);

    for (uint32_t i = 0; i < channelNum; ++i) {
        const ChannelHandle inHandle = channelList[i];
        // 单锁：D2H 映射 + 查 map
        HcclResult ret = WithChannelByHandleLocked(inHandle, [](Channel& channel) -> HcclResult {
            return channel.Clean();
        });
        if (ret != HcclResult::HCCL_SUCCESS) {
            HCCL_ERROR(
                "[ChannelProcess::%s] ChannelHandle Clean failed, ret = 0x%016llx, i = %u", __func__,
                HCCL_ERROR_CODE(ret), i);
            return ret;
        }
    }

    return HcclResult::HCCL_SUCCESS;
}

HcclResult ChannelProcess::ChannelResumeConcurrency(const ChannelHandle* channelList, uint32_t channelNum)
{
    for (uint32_t i = 0; i < channelNum; ++i) {
        const ChannelHandle inHandle = channelList[i];
        HcclResult ret = WithChannelByHandleLocked(inHandle, [](Channel& channel) -> HcclResult {
            return channel.Resume();
        });
        if (ret != HcclResult::HCCL_SUCCESS) {
            HCCL_ERROR(
                "[ChannelProcess::%s] Get ChannelHandle failed, ret = 0x%016llx, i = %u", __func__,
                HCCL_ERROR_CODE(ret), i);
            return ret;
        }
    }
    return HCCL_SUCCESS;
}
HcclResult ChannelProcess::ChannelResume(const ChannelHandle* channelList, uint32_t channelNum)
{
    CHK_PTR_NULL(channelList);

    // 1.resume resource
    HcclResult ret = ChannelResumeConcurrency(channelList, channelNum);
    if (ret != HcclResult::HCCL_SUCCESS) {
        HCCL_ERROR(
            "[ChannelProcess::%s] HcommChannelResumeConcurrency error, ret = 0x%016llx", __func__,
            HCCL_ERROR_CODE(ret));
        return ret;
    }

    auto timeout = std::chrono::seconds(Hccl::EnvConfig::GetInstance().GetSocketConfig().GetLinkTimeOut());
    auto startTime = std::chrono::steady_clock::now();
    HCCL_INFO("[ChannelProcess::%s] start resuming channels, timeout[%u]sec", __func__, timeout);

    std::vector<int32_t> statusVec(channelNum, 0);
    int32_t* statusList = statusVec.data();
    uint32_t retryCount{0};
    while (true) {
        HcclResult ret = ChannelGetStatus(channelList, channelNum, statusList);
        // 1. 检查超时
        if ((std::chrono::steady_clock::now() - startTime) >= timeout) {
            auto elapsed
                = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - startTime)
                      .count();
            HCCL_ERROR(
                "[ChannelProcess::%s] channel resume timeout after %u sec, channelNum[%u], elapsed[%lld]ms, "
                "retryCount[%u]",
                __func__, timeout, channelNum, elapsed, retryCount);
            return HCCL_E_TIMEOUT;
        }

        // 2. 处理重试（去除频繁的重试日志，一秒可能重试上千次）
        if (ret == HCCL_E_AGAIN) {
            ++retryCount;
            continue;
        }

        // 3. 处理失败
        if (ret != HCCL_SUCCESS) {
            auto elapsed
                = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - startTime)
                      .count();
            HCCL_ERROR(
                "[ChannelProcess::%s] channel connect failed, channelNum[%u], ret[%d], elapsed[%lld]ms, retryCount[%u]",
                __func__, channelNum, ret, elapsed, retryCount);
            return ret;
        }

        // 4. 正常情况：所有通道连接成功
        auto elapsed
            = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - startTime)
                  .count();
        HCCL_INFO(
            "[ChannelProcess::%s] all channels connected successfully, channelNum[%u], elapsed[%lld]ms, retryCount[%u]",
            __func__, channelNum, elapsed, retryCount);
        // 快恢新增逻辑：根据 channelList 对 ChannelEntity 进行更新
        for (uint32_t i = 0; i < channelNum; ++i) {
            CHK_RET(WithChannelByHandleLocked(channelList[i], [](Channel& channel) -> HcclResult {
                if (channel.GetChannelKind() != HcommChannelKind::AICPU_TS_URMA) {
                    return HCCL_SUCCESS;
                }
                return ReinterpretAs<AicpuTsUrmaChannel*>(&channel)->RefreshDeviceEntity();
            }));
        }
        break;
    }

    return HcclResult::HCCL_SUCCESS;
}

AicpuChannelPackDeviceMem& AicpuChannelPackDeviceMem::operator=(AicpuChannelPackDeviceMem&& that)
{
    if (this == &that) {
        return *this;
    }

    // 移动赋值前先释放目标对象持有的设备内存
    channelParamMem.free();
    channelListMem.free();
    channelSizeMem.free();
    packDataMem.free();
    piCiAddrListDev.free();

    channelParamMem = std::move(that.channelParamMem);
    channelListMem = std::move(that.channelListMem);
    channelSizeMem = std::move(that.channelSizeMem);
    packDataMem = std::move(that.packDataMem);
    piCiAddrListDev = std::move(that.piCiAddrListDev);

    return *this;
}

HcclResult ChannelProcess::PrepareAicpuChannelUpdateParam(
    ChannelHandle* deviceChannelHandles, ChannelHandle* hostChannelHandles, uint32_t listNum,
    const std::string& commTag, AicpuChannelPackDeviceMem& packMem, HcclChannelUrmaRes& channelParam)
{
    CHK_SAFETY_FUNC_RET(memset_s(&channelParam, sizeof(channelParam), 0, sizeof(channelParam)));

    uint32_t totalPackSize = 0;
    CHK_RET(PackHostChannelResToDeviceMem(
        hostChannelHandles, listNum, packMem.channelSizeMem, packMem.packDataMem, totalPackSize));

    std::vector<void*> piCiAddrList;
    CHK_RET(CollectPiCiAddrList(hostChannelHandles, listNum, piCiAddrList));
    CHK_RET(StageEntityPiCiAddrList(piCiAddrList, packMem.piCiAddrListDev, channelParam.entityPiCiAddrList));

    CHK_RET(CopyDeviceChannelHandlesToDeviceMem(deviceChannelHandles, listNum, packMem.channelListMem));

    CHK_RET(FillChannelParam(
        channelParam, commTag, packMem.channelListMem, packMem.packDataMem, listNum, totalPackSize,
        packMem.channelSizeMem));
    return HCCL_SUCCESS;
}

HcclResult ChannelProcess::PackAicpuChannelsToDeviceMem(
    ChannelHandle* deviceChannelHandles, ChannelHandle* hostChannelHandles, uint32_t listNum,
    const std::string& commTag, AicpuChannelPackDeviceMem& packMem)
{
    // A5算子重执行resume transport状态内调用，外部已校验展开引擎为AICPU
    HCCL_RUN_INFO("[%s] listNum[%u], commTag[%s]", __func__, listNum, commTag.c_str());

    // 校验入参出参
    // 注意: packMem中的五个DeviceMem成员均为出参，函数内按需分配；重执行调用时已reset为空;
    //     重执行会持有到确认AICPU不再访问这些数据后才释放 (收到RetryEnd或者下一次重新resume transport).
    auto& channelParamMem = packMem.channelParamMem;
    auto& channelListMem = packMem.channelListMem;
    auto& channelSizeMem = packMem.channelSizeMem;
    auto& packDataMem = packMem.packDataMem;
    auto& piCiAddrListDev = packMem.piCiAddrListDev;
    const std::pair<const hccl::DeviceMem*, const char*> packMemItems[] = {
        {&channelParamMem, "channelParamMem"}, {&channelListMem, "channelListMem"},
        {&channelSizeMem, "channelSizeMem"},   {&packDataMem, "packDataMem"},
        {&piCiAddrListDev, "piCiAddrListDev"},
    };
    for (const auto& item : packMemItems) {
        CHK_PRT_RET(
            item.first->ptr() != nullptr, HCCL_ERROR("[ChannelProcess::%s] %s must be empty", __func__, item.second),
            HCCL_E_PARA);
    }
    CHK_PTR_NULL(deviceChannelHandles);
    CHK_PRT_RET(
        (listNum == 0), HCCL_ERROR("[ChannelProcess::%s] Invalid listNum, listNum[%u]", __func__, listNum),
        HCCL_E_PARA);

    HcclChannelUrmaRes channelParam{};
    CHK_RET(PrepareAicpuChannelUpdateParam(
        deviceChannelHandles, hostChannelHandles, listNum, commTag, packMem, channelParam));

    // 拷贝HcclChannelUrmaRes到device memory
    channelParamMem = hccl::DeviceMem::alloc(sizeof(HcclChannelUrmaRes));
    CHK_PTR_NULL(channelParamMem.ptr());
    CHK_RET(hrtMemSyncCopy(
        channelParamMem.ptr(), sizeof(HcclChannelUrmaRes), &channelParam, sizeof(HcclChannelUrmaRes),
        HcclRtMemcpyKind::HCCL_RT_MEMCPY_KIND_HOST_TO_DEVICE));

    HCCL_INFO(
        "[ChannelProcess::%s] pack aicpu channels success, commTag[%s], deviceLogicId[%d], totalPackSize[%u]", __func__,
        commTag.c_str(), channelParam.deviceLogicId, channelParam.uniqueIdSize);
    return HCCL_SUCCESS;
}

HcclResult ChannelProcess::ChannelUpdateKernelLaunch(
    ChannelHandle* deviceChannelHandles, ChannelHandle* hostChannelHandles, uint32_t listNum,
    const std::string& commTag, aclrtBinHandle binHandle)
{
    // ns快恢调用，外部已校验展开引擎为AICPU
    HCCL_RUN_INFO("[%s] listNum[%u], commTag[%s]", __func__, listNum, commTag.c_str());

    // 函数退出后, AicpuChannelPackDeviceMem析构会级联析构内部DeviceMem, 销毁对应资源
    AicpuChannelPackDeviceMem packMem;
    HcclChannelUrmaRes channelParam{};
    CHK_RET(PrepareAicpuChannelUpdateParam(
        deviceChannelHandles, hostChannelHandles, listNum, commTag, packMem, channelParam));

    // 快恢走 RunAicpuIndOpChannelUpdateV2：ResumeChannels 在 device 侧按句柄直调全局
    // lite transport 的 Resume（IsValidLiteTransportHandle 在册校验），并统一恢复通信域状态。
    CHK_RET(LaunchKernel(channelParam, binHandle, "RunAicpuIndOpChannelUpdateV2"));

    HCCL_INFO("[ChannelProcess::%s] channel kernel launch success.", __func__);
    return HCCL_SUCCESS;
}

HcclResult ChannelProcess::ChannelBuildDeviceEntity(ChannelHandle channelHandle, uint64_t* devChannelEntity)
{
    CHK_PTR_NULL(devChannelEntity);
    // AIV 通道 Create 阶段已预分配 device 实体：入参可能是 host 句柄或 device 句柄，加锁前先解析，
    // 避免与 WithChannelByHandleLocked 的全局表锁重入。
    ChannelHandle preAllocDeviceHandle = 0;
    ChannelHandle resolvedHostHandle = 0;
    if (ResolveUserHandleToHost(channelHandle, resolvedHostHandle) == HcclResult::HCCL_SUCCESS
        && resolvedHostHandle != channelHandle) {
        preAllocDeviceHandle = channelHandle;
    } else {
        (void)ResolveHostHandleToDevice(channelHandle, preAllocDeviceHandle);
    }
    return WithChannelByHandleLocked(
        channelHandle,
        [preAllocDeviceHandle, channelHandle, devChannelEntity, func = __func__](Channel& channel) -> HcclResult {
            if (dynamic_cast<IAivHostEntitySource*>(&channel) != nullptr) {
                // 入参为 device 实体句柄时 preAllocDeviceHandle 即其自身，属合法场景；仅无预分配地址时报错
                if (preAllocDeviceHandle == 0) {
                    HCCL_ERROR(
                        "[ChannelProcess::%s] AIV channel pre-allocated device entity not found, userHandle[0x%llx].",
                        func, static_cast<unsigned long long>(channelHandle));
                    return HcclResult::HCCL_E_INTERNAL;
                }
                *devChannelEntity = static_cast<uint64_t>(preAllocDeviceHandle);
                return HcclResult::HCCL_SUCCESS;
            }
            if (auto* roceV2 = dynamic_cast<AivRoceHostLocChannel*>(&channel); roceV2 != nullptr) {
                return roceV2->BuildAndGetDevChannelEntity(devChannelEntity);
            }
            if (auto* aivUrma = dynamic_cast<AivUrmaChannel*>(&channel); aivUrma != nullptr) {
                void* devChannelPtr = nullptr;
                CHK_RET(aivUrma->GetChannelEntity()->BuildChannelEntityToDevice(&devChannelPtr), func);
                CHK_PTR_NULL(devChannelPtr, func);
                *devChannelEntity = static_cast<uint64_t>(ReinterpretAs<uintptr_t>(devChannelPtr));
                return HcclResult::HCCL_SUCCESS;
            }
            HCCL_ERROR(
                "[ChannelBuildDeviceEntity] channel kind[%u] is not AIV direct device channel",
                static_cast<uint32_t>(channel.GetChannelKind()));
            return HcclResult::HCCL_E_PARA;
        });
}

} // namespace hcomm
