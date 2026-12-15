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
#include "aicpu_ts_channel_entity.h"
#include "endpoint_pair/channel/channel_process_pub.h"
#include "channel.h"
#include "launch_aicpu.h"
#include "launch_device.h"
#include "common/comm_engine_utils_pub.h"
#include "adapter_rts_common.h"
#include "base_comm_node_accessors.h"

#include <chrono>

namespace hcomm {

HcclResult AicpuTsChannelEntity::HandleStatus(
    const ChannelHandle* channelList, uint32_t listNum, CommEngine engine, const HcommChannelDesc* channelDescs,
    const std::vector<int32_t>& linkStatusList, int32_t* statusList)
{
    bool allReady = true;
    for (uint32_t i = 0; i < listNum; i++) {
        if (linkStatusList[i] != HCOMM_CHANNEL_STATUS_READY) {
            allReady = false;
            break;
        }
    }
    if (!allReady) {
        for (uint32_t i = 0; i < listNum; i++) {
            statusList[i] = linkStatusList[i];
        }
        return HCCL_SUCCESS;
    }
    CHK_RET(GetAicpuCommEngineBinProc().EnsureKernelBinLoaded(engine));
    HcclResult kernelRet
        = LaunchKernel(channelList, listNum, engine, channelDescs, GetAicpuCommEngineBinProc().GetBinHandle());
    if (kernelRet != HCCL_SUCCESS) {
        HCCL_ERROR("[AicpuTsChannelEntity::%s] LaunchKernel failed, ret[%d]", __func__, kernelRet);
        return HCCL_E_INTERNAL;
    }
    for (uint32_t i = 0; i < listNum; i++) {
        statusList[i] = linkStatusList[i];
    }
    return HCCL_SUCCESS;
}

HcclResult AicpuTsChannelEntity::EnsureDeviceReady(const ChannelHandle* channelList, uint32_t listNum)
{
    CHK_PTR_NULL(channelList);
    CHK_PRT_RET((listNum == 0), HCCL_ERROR("[%s] Invalid listNum, listNum[%u]", __func__, listNum), HCCL_E_PARA);

    // 校验引擎并收集 desc（LaunchKernel 入参）
    std::vector<HcommChannelDesc> channelDescs(listNum);
    CommEngine engine = COMM_ENGINE_RESERVED;
    for (uint32_t i = 0; i < listNum; i++) {
        void* ch = nullptr;
        CHK_RET(ChannelProcess::ChannelGet(channelList[i], &ch));
        CHK_PTR_NULL(ch);
        auto* channel = static_cast<Channel*>(ch);
        CommEngine curEngine = channel->GetEngine();
        if (curEngine != COMM_ENGINE_AICPU && curEngine != COMM_ENGINE_AICPU_TS) {
            HCCL_ERROR(
                "[%s] unsupported engine[%s], only AICPU/AICPU_TS channels have device entity.", __func__,
                GetEnumToString(GetCommEngineStatusStrMap(), curEngine).c_str());
            return HCCL_E_NOT_SUPPORT;
        }
        if (i == 0) {
            engine = curEngine;
        }
        channelDescs[i] = channel->GetChannelDesc();
    }

    CHK_RET(GetAicpuCommEngineBinProc().EnsureKernelBinLoaded(engine));
    return LaunchKernel(channelList, listNum, engine, channelDescs.data(), GetAicpuCommEngineBinProc().GetBinHandle());
}

HcclResult AicpuTsChannelEntity::PreAllocChannels(
    ChannelHandle* targetChannels, ChannelHandle* userChannels, [[maybe_unused]] HcommChannelDesc* channelDescs,
    uint32_t channelNum)
{
    CHK_PTR_NULL(targetChannels);
    CHK_PTR_NULL(userChannels);
    CHK_PRT_RET(
        (channelNum == 0),
        HCCL_ERROR("[AicpuTsChannelEntity::%s] Invalid channelNum, channelNum[%u]", __func__, channelNum), HCCL_E_PARA);

    for (uint32_t i = 0; i < channelNum; i++) {
        auto* channel = ReinterpretAs<Channel*>(targetChannels[i]);
        CHK_PTR_NULL(channel);
        auto* helper = channel->GetChannelEntity();
        CHK_PTR_NULL(helper);
        CHK_RET(helper->PreAllocCtx(userChannels[i]));
        // 清零 ctx device 内存，防止脏数据 magic 误匹配
        CHK_RET(
            hrtMemSet(helper->GetCtxPtr(), sizeof(hcomm::HcommAicpuChannelCtx), sizeof(hcomm::HcommAicpuChannelCtx)));
    }

    CHK_RET(ChannelProcess::FillChannelD2HMap(userChannels, targetChannels, channelNum));
    return HCCL_SUCCESS;
}

HcclResult AicpuTsChannelEntity::TryFillCtxList(
    ChannelHandle* hostChannelHandles, uint32_t listNum, const hccl::DeviceMem& deviceChannelList, void*& outCtxList,
    bool& isCtxMode)
{
    auto* firstCh = ReinterpretAs<Channel*>(hostChannelHandles[0]);
    CHK_PTR_NULL(firstCh);
    auto* firstHelper = firstCh->GetChannelEntity();
    CHK_PTR_NULL(firstHelper);
    isCtxMode = (firstHelper->GetCtxPtr() != nullptr);
    HCCL_INFO("[AicpuTsChannelEntity::%s] isCtxMode[%d].", __func__, isCtxMode);
    if (!isCtxMode) {
        return HCCL_SUCCESS;
    }
    std::vector<void*> ctxVec(listNum);
    for (uint32_t i = 0; i < listNum; i++) {
        auto* ch = ReinterpretAs<Channel*>(hostChannelHandles[i]);
        CHK_PTR_NULL(ch);
        auto* helper = ch->GetChannelEntity();
        CHK_PTR_NULL(helper);
        ctxVec[i] = helper->GetCtxPtr();
    }
    HcclResult ret = hrtMemSyncCopy(
        deviceChannelList.ptr(), listNum * sizeof(void*), ctxVec.data(), listNum * sizeof(void*),
        HcclRtMemcpyKind::HCCL_RT_MEMCPY_KIND_HOST_TO_DEVICE);
    if (ret != HCCL_SUCCESS) {
        HCCL_ERROR("[AicpuTsChannelEntity::%s] hrtMemSyncCopy failed, ret[%d]", __func__, ret);
        return ret;
    }
    outCtxList = deviceChannelList.ptr();
    return HCCL_SUCCESS;
}

HcclResult AicpuTsChannelEntity::LaunchKernel(
    const ChannelHandle* channelList, uint32_t listNum, [[maybe_unused]] CommEngine engine,
    const HcommChannelDesc* channelDescs, aclrtBinHandle binHandle)
{
    CHK_PTR_NULL(channelList);
    CHK_PRT_RET(
        (listNum == 0), HCCL_ERROR("[AicpuTsChannelEntity::%s] Invalid listNum, listNum[%u]", __func__, listNum),
        HCCL_E_PARA);

    // 过滤出未就绪的子集，避免重复下 kernel 导致 device 侧 channel 对象泄漏
    std::vector<ChannelHandle> subHostHandles;
    std::vector<HcommChannelDesc> subDescs;
    std::vector<Channel*> subChannels;
    subHostHandles.reserve(listNum);
    subDescs.reserve(listNum);
    subChannels.reserve(listNum);
    for (uint32_t i = 0; i < listNum; i++) {
        void* ch = nullptr;
        CHK_RET(ChannelProcess::ChannelGet(channelList[i], &ch));
        CHK_PTR_NULL(ch);
        auto* channel = static_cast<Channel*>(ch);
        auto* entity = channel->GetChannelEntity();
        CHK_PTR_NULL(entity);
        if (entity->IsDeviceEntityReady()) {
            continue;
        }
        subHostHandles.push_back(ReinterpretAs<ChannelHandle>(ch));
        subDescs.push_back(channelDescs[i]);
        subChannels.push_back(channel);
    }
    if (subHostHandles.empty()) {
        HCCL_INFO("[AicpuTsChannelEntity::%s] all channels already ready, skip kernel launch.", __func__);
        return HCCL_SUCCESS;
    }
    const auto start = std::chrono::steady_clock::now();
    std::vector<ChannelHandle> devHandles(subHostHandles.size());
    CHK_RET(ChannelProcess::LaunchChannelKernel(
        devHandles.data(), subHostHandles.data(), subDescs.data(), subHostHandles.size(), binHandle));

    if (!subChannels.empty()) {
        auto* firstEntity = subChannels[0]->GetChannelEntity();
        if (firstEntity != nullptr && firstEntity->GetCtxPtr() != nullptr) {
            for (size_t i = 0; i < subHostHandles.size(); ++i) {
                auto* entity = subChannels[i]->GetChannelEntity();
                CHK_PTR_NULL(entity);
                void* ctxPtr = entity->GetCtxPtr();
                CHK_PTR_NULL(ctxPtr);

                HcommAicpuChannelCtx ctx{};
                CHK_RET(hrtMemSyncCopy(
                    &ctx, sizeof(ctx), ctxPtr, sizeof(ctx), HcclRtMemcpyKind::HCCL_RT_MEMCPY_KIND_DEVICE_TO_HOST));
                CHK_PRT_RET(
                    ctx.abiHeader.version != HCOMM_AICPU_CHANNEL_CTX_VERSION
                        || ctx.abiHeader.magicWord != HCOMM_AICPU_CHANNEL_CTX_MAGIC_WORD,
                    HCCL_ERROR(
                        "[AicpuTsChannelEntity::%s] invalid AICPU channel ctx ABI, version[%u], magicWord[0x%x].",
                        __func__, ctx.abiHeader.version, ctx.abiHeader.magicWord),
                    HCCL_E_INTERNAL);
                CHK_PRT_RET(
                    ctx.abiHeader.size < sizeof(ctx),
                    HCCL_ERROR(
                        "[AicpuTsChannelEntity::%s] invalid AICPU channel ctx size[%u], expect at least[%zu].",
                        __func__, ctx.abiHeader.size, sizeof(ctx)),
                    HCCL_E_INTERNAL);
                CHK_PRT_RET(
                    ctx.deviceChannel == nullptr,
                    HCCL_ERROR("[AicpuTsChannelEntity::%s] AICPU channel ctx deviceChannel is nullptr.", __func__),
                    HCCL_E_INTERNAL);
                devHandles[i] = ReinterpretAs<ChannelHandle>(ctx.deviceChannel);
            }
            CHK_RET(ChannelProcess::RegisterOriginalChannelHandle(
                devHandles.data(), subHostHandles.data(), static_cast<uint32_t>(subHostHandles.size())));
        }
    }

    for (auto* channel : subChannels) {
        auto* entity = channel->GetChannelEntity();
        CHK_PTR_NULL(entity);
        entity->SetDeviceEntityReady();
    }
    const auto end = std::chrono::steady_clock::now();
    const auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();
    HCCL_INFO(
        "[AicpuTsChannelEntity::%s] aicpu kernel launch success, launched[%zu]/total[%u].", __func__,
        subHostHandles.size(), listNum);
    HCCL_RUN_INFO(
        "[AicpuTsChannelEntity::%s] AICPU channel device init elapsed[%lld]us, launched[%zu]/total[%u].", __func__,
        static_cast<long long>(duration), subHostHandles.size(), listNum);
    return HCCL_SUCCESS;
}

} // namespace hcomm
