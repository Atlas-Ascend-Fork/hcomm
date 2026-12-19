/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aicpu_ts_channel_entity_resources.h"

#include <cstdint>
#include <cstring>
#include <new>
#include <type_traits>

#include "adapter_rts_common.h"
#include "aicpu_res_package_helper.h"
#include "binary_stream.h"
#include "common/cast_utils_pub.h"
#include "endpoint_pair/channel/channel_param_pub.h" // UB_UNIQUE_ID_EXT_*：建链序列化扩展区契约
#include "log.h"
#include "orion_adapter_rts.h"
#include "orion_adpt_utils.h"

namespace {

using namespace hcomm;
using HcommJfsContext = decltype(((SqContext*)nullptr)->contextInfo.ubJfs);

constexpr size_t URMA_EID_SIZE = 16U;
constexpr u32 STREAM_RES_TYPE = static_cast<u32>(Hccl::AicpuResMgrType::STREAM);
constexpr size_t DRAIN_RESOURCE_NUM = 2U; // drain notify + drain buffer
constexpr size_t PCIE_NOTIFY_SIZE = sizeof(uint32_t) * 2U;
constexpr size_t PCIE_REMOTE_NOTIFY_SIZE = sizeof(uint64_t) * 2U + sizeof(uint32_t);
constexpr size_t PCIE_BUFFER_SIZE = sizeof(uint64_t) * 2U;

class ChannelEntityReader {
public:
    ChannelEntityReader(const void* data, size_t size) : data_(static_cast<const uint8_t*>(data)), size_(size) {}

    template <typename T>
    bool Read(T& value)
    {
        static_assert(std::is_trivially_copyable<T>::value, "channel entity field must be trivially copyable");
        return ReadBytes(&value, sizeof(value));
    }

    bool ReadBytes(void* dst, size_t size)
    {
        if (offset_ > size_) {
            return false;
        }
        if (size > size_ - offset_) {
            return false;
        }
        if (size != 0) {
            errno_t ret = memcpy_s(dst, size, data_ + offset_, size);
            if (ret != EOK) {
                return false;
            }
        }
        offset_ += size;
        return true;
    }

    bool ReadVector(std::vector<char>& value)
    {
        size_t size = 0;
        if (!Read(size) || size > size_ - offset_) {
            return false;
        }
        value.assign(data_ + offset_, data_ + offset_ + size);
        offset_ += size;
        return true;
    }

private:
    const uint8_t* data_;
    size_t size_;
    size_t offset_{0};
};

struct ChannelRemoteResource {
    uint64_t addr;
    uint64_t size;
    uint32_t tokenId;
    uint32_t tokenValue;
    uint32_t notifyId;
};

struct ChannelLocalResource {
    uint64_t addr;
    uint64_t size;
    uint32_t tokenId;
    uint32_t tokenValue;
};

void FillUrmaProtection(ProtectionInfo& protection, uint32_t tokenId, uint32_t tokenValue)
{
    protection = {};
    protection.type = PROTECTION_TYPE_UB;
    protection.memInfo.ub.tokenId = tokenId;
    protection.memInfo.ub.tokenValue = tokenValue;
}

bool IsValidNotifyId(uint32_t notifyId)
{
    constexpr uint32_t upperBound = static_cast<uint32_t>(INT32_MAX) + 1U;
    return notifyId < upperBound || notifyId == UINT32_MAX;
}

void FillRegedNotify(RegedNotifyEntity& notify, const ChannelRemoteResource& resource)
{
    notify = {};
    notify.type = REGED_NOTIFY_RMA_RT;
    notify.notifyInfo.rmaRt.addr = resource.addr;
    notify.notifyInfo.rmaRt.notifyId = static_cast<int32_t>(resource.notifyId);
    notify.notifyInfo.rmaRt.size = static_cast<uint32_t>(resource.size);
    FillUrmaProtection(notify.notifyInfo.rmaRt.protectionInfo, resource.tokenId, resource.tokenValue);
}

bool ReadPcieRemoteNotify(
    const std::vector<char>& data, size_t offset, uint64_t& addr, uint64_t& size, uint32_t& notifyId)
{
    ChannelEntityReader reader(data.data() + offset, PCIE_REMOTE_NOTIFY_SIZE);
    return reader.Read(addr) && reader.Read(size) && reader.Read(notifyId);
}

bool ReadPcieLocalNotify(const std::vector<char>& data, size_t offset, uint32_t& notifyId, uint32_t& devPhyId)
{
    ChannelEntityReader reader(data.data() + offset, PCIE_NOTIFY_SIZE);
    return reader.Read(notifyId) && reader.Read(devPhyId);
}

bool ReadPcieBuffer(const std::vector<char>& data, size_t offset, uint64_t& addr, uint64_t& size)
{
    ChannelEntityReader reader(data.data() + offset, PCIE_BUFFER_SIZE);
    return reader.Read(addr) && reader.Read(size);
}

HcclResult FillPcieBuffer(const std::vector<char>& data, size_t& cursor, uint32_t index, RegedBufferEntity& buffer)
{
    uint64_t addr = 0;
    uint64_t size = 0;
    CHK_PRT_RET(
        !ReadPcieBuffer(data, cursor, addr, size), HCCL_ERROR("[%s] invalid PCIE buffer[%u].", __func__, index),
        HCCL_E_PARA);
    cursor += PCIE_BUFFER_SIZE;
    buffer = {};
    if (addr == 0 && size == 0) {
        buffer.type = REGED_BUFFER_INVALID;
        return HCCL_SUCCESS;
    }
    CHK_PRT_RET(
        addr == 0 || size == 0,
        HCCL_ERROR("[%s] invalid PCIE buffer[%u], addr[%llu], size[%llu].", __func__, index, addr, size), HCCL_E_PARA);
    buffer.type = REGED_BUFFER_IPC;
    buffer.bufferInfo.ipc.addr = addr;
    buffer.bufferInfo.ipc.size = size;
    return HCCL_SUCCESS;
}

template <typename Resource>
void FillRegedBuffer(RegedBufferEntity& buffer, const Resource& resource)
{
    buffer = {};
    buffer.type = REGED_BUFFER_RMA;
    buffer.bufferInfo.rma.addr = resource.addr;
    buffer.bufferInfo.rma.size = resource.size;
    FillUrmaProtection(buffer.bufferInfo.rma.protectionInfo, resource.tokenId, resource.tokenValue);
}

constexpr size_t REMOTE_RESOURCE_SIZE = sizeof(uint64_t) * 2U + sizeof(uint32_t) * 3U;

bool ReadRemoteResource(const char* data, size_t recordSize, ChannelRemoteResource& resource)
{
    ChannelEntityReader reader(data, recordSize);
    return reader.Read(resource.addr) && reader.Read(resource.size) && reader.Read(resource.tokenId)
           && reader.Read(resource.tokenValue) && reader.Read(resource.notifyId);
}

bool ReadRemoteResources(const std::vector<char>& data, uint32_t count, std::vector<ChannelRemoteResource>& resources)
{
    if (count == 0) {
        resources.clear();
        return true;
    }
    if (data.size() % count != 0 || data.size() / count != REMOTE_RESOURCE_SIZE) {
        HCCL_ERROR("[%s] invalid resource blob size[%zu], count[%u].", __func__, data.size(), count);
        return false;
    }
    const size_t recordSize = data.size() / count;
    resources.resize(count);
    for (size_t index = 0; index < resources.size(); ++index) {
        if (!ReadRemoteResource(data.data() + index * recordSize, recordSize, resources[index])) {
            return false;
        }
    }
    return true;
}

bool ReadLocalResources(const std::vector<char>& data, uint32_t count, std::vector<ChannelLocalResource>& resources)
{
    constexpr size_t RESOURCE_SIZE = sizeof(uint64_t) * 2U + sizeof(uint32_t) * 2U;
    if (count == 0) {
        resources.clear();
        return true;
    }
    if (data.size() % count != 0 || data.size() / count != RESOURCE_SIZE) {
        HCCL_ERROR("[%s] invalid resource blob size[%zu], count[%u].", __func__, data.size(), count);
        return false;
    }
    const size_t recordSize = data.size() / count;
    resources.resize(count);
    for (size_t index = 0; index < resources.size(); ++index) {
        ChannelEntityReader reader(data.data() + index * recordSize, recordSize);
        auto& resource = resources[index];
        if (!reader.Read(resource.addr) || !reader.Read(resource.size) || !reader.Read(resource.tokenId)
            || !reader.Read(resource.tokenValue)) {
            return false;
        }
    }
    return true;
}

// 平铺UB连接上下文。契约：
//   sqDepth   —— 控制面乘4填最终WQEBB深度，数据面直用
//   remoteEID —— 控制面逆序为硬件形态(WQE.rmtEid字节序)，数据面零转换直取
//   dieId/funcId —— 存于channel.devInfo(非jfs)，doorbell的唯一来源
bool FillJfsContext(const std::vector<char>& data, HcommJfsContext& jfs, HcommDevInfo& devInfo)
{
    ChannelEntityReader reader(data.data(), data.size());
    uint32_t dieId = 0;
    uint32_t funcId = 0;
    uint32_t serializedSqDepth = 0;
    uint32_t jfcPollMode = 0;
    uint8_t dwqeCacheLocked = 0;
    uint64_t dbVa = 0;
    uint64_t sqCiAddr = 0;
    uint8_t localEid[URMA_EID_SIZE]{};
    uint64_t jettyHandle = 0;
    jfs = {};
    if (!reader.Read(dieId) || !reader.Read(funcId) || !reader.Read(jfs.jfsID) || !reader.Read(jfcPollMode)
        || !reader.Read(dwqeCacheLocked) || !reader.Read(dbVa) || !reader.Read(sqCiAddr) || !reader.Read(jfs.sqVa)
        || !reader.Read(serializedSqDepth) || !reader.Read(jfs.tpID) || !reader.ReadBytes(jfs.remoteEID, URMA_EID_SIZE)
        || !reader.ReadBytes(localEid, URMA_EID_SIZE) || !reader.Read(jfs.maxReadSize) || !reader.Read(jfs.maxWriteSize)
        || !reader.Read(jettyHandle)) {
        return false;
    }
    (void)jfcPollMode;
    (void)jettyHandle;
    (void)dwqeCacheLocked; // 契约定案：恒按直写WQE处理，不再传递该标志；定宽 uint8 避免非法 bool 表示。
    jfs.wqeSize = 64U;
    jfs.dbVa = dbVa;
    jfs.tailAddr = sqCiAddr;
    jfs.sqDepth = serializedSqDepth * UB_WQEBB_NUM_PER_WQE;
    // 契约(CHANNEL ABI=2起)：remoteEID填最终消费值(硬件逆序形态)，数据面零转换直取。
    // 序列化流中为正序业务形态，与WQE.rmtEid硬件格式(逐字节逆序)对齐在此完成。
    for (uint32_t i = 0; i < URMA_EID_SIZE / 2U; i++) {
        uint8_t eidByte = jfs.remoteEID[i];
        jfs.remoteEID[i] = jfs.remoteEID[URMA_EID_SIZE - 1U - i];
        jfs.remoteEID[URMA_EID_SIZE - 1U - i] = eidByte;
    }
    if (dieId > UINT8_MAX || funcId > UINT8_MAX) {
        HCCL_ERROR("[%s] invalid doorbell id, dieId[%u], funcId[%u].", __func__, dieId, funcId);
        return false;
    }
    devInfo.dieId = static_cast<uint8_t>(dieId);
    devInfo.funcId = static_cast<uint8_t>(funcId);
    return true;
}

template <typename T>
// 把 host 源数组 staging 到设备内存并回填设备指针。
HcclResult StageToDevice(const std::vector<T>& source, hcomm::DeviceMem& mem, T*& outPtr)
{
    if (source.empty()) {
        outPtr = nullptr;
        return HCCL_SUCCESS;
    }
    mem = hcomm::DeviceMem::alloc(sizeof(T) * source.size());
    CHK_PRT_RET(
        !mem, HCCL_ERROR("[%s] alloc device memory failed, count[%zu].", __func__, source.size()), HCCL_E_MEMORY);
    CHK_RET(hrtMemSyncCopy(
        mem.ptr(), mem.size(), source.data(), sizeof(T) * source.size(),
        HcclRtMemcpyKind::HCCL_RT_MEMCPY_KIND_HOST_TO_DEVICE));
    outPtr = static_cast<T*>(mem.ptr());
    return HCCL_SUCCESS;
}

HcclResult StagePcieEntity(
    ChannelEntity& entity, const std::vector<RegedNotifyEntity>& localNotifies,
    const std::vector<RegedNotifyEntity>& remoteNotifies, const std::vector<RegedBufferEntity>& localBuffers,
    const std::vector<RegedBufferEntity>& remoteBuffers, DeviceMem& localNotifiesMem, DeviceMem& remoteNotifiesMem,
    DeviceMem& localBuffersMem, DeviceMem& remoteBuffersMem, DeviceMem& entityMem, ChannelHandle& entityHandle)
{
    CHK_RET(StageToDevice(localNotifies, localNotifiesMem, entity.localNotifyAddr));
    CHK_RET(StageToDevice(remoteNotifies, remoteNotifiesMem, entity.remoteNotifyAddr));
    CHK_RET(StageToDevice(localBuffers, localBuffersMem, entity.localBufferAddr));
    CHK_RET(StageToDevice(remoteBuffers, remoteBuffersMem, entity.remoteBufferAddr));

    entityMem = DeviceMem::alloc(sizeof(ChannelEntity));
    CHK_PRT_RET(!entityMem, HCCL_ERROR("[%s] alloc device entity failed.", __func__), HCCL_E_MEMORY);
    CHK_RET(hrtMemSyncCopy(
        entityMem.ptr(), sizeof(ChannelEntity), &entity, sizeof(ChannelEntity),
        HcclRtMemcpyKind::HCCL_RT_MEMCPY_KIND_HOST_TO_DEVICE));
    entityHandle = ReinterpretAs<ChannelHandle>(entityMem.ptr());
    return HCCL_SUCCESS;
}

} // namespace

namespace hcomm {

HcclResult AicpuChannelEntityResources::PreAllocSqContexts()
{
    constexpr uint32_t sqContextNum = 1U;
    if (sqContexts_.ptr() != nullptr) { // 已分配则直接返回（两个入口都会调）
        return HCCL_SUCCESS;
    }
    sqContexts_ = DeviceMem::alloc(sizeof(SqContext) * sqContextNum);
    CHK_PRT_RET(!sqContexts_, HCCL_ERROR("[%s] alloc sqContexts failed.", __func__), HCCL_E_MEMORY);
    HCCL_INFO("[%s] prealloc sqContexts, addr[0x%llx].", __func__, GetSqContextsDevAddr());
    return HCCL_SUCCESS;
}

HcclResult AicpuChannelEntityResources::BuildPcie(
    const std::vector<char>& packedChannelData, CommEngine engine, CommProtocol protocol, ChannelHandle originHandle,
    ChannelHandle& entityHandle)
{
    CHK_PRT_RET(
        protocol != COMM_PROTOCOL_PCIE,
        HCCL_ERROR("[%s] protocol[%u] is not PCIE.", __func__, static_cast<uint32_t>(protocol)), HCCL_E_PARA);

    Hccl::AicpuResPackageHelper packageHelper;
    std::vector<Hccl::ModuleData> dataVec = packageHelper.ParsePackedData(packedChannelData);
    CHK_PRT_RET(
        STREAM_RES_TYPE >= dataVec.size(),
        HCCL_ERROR("[%s] invalid packed channel data, size[%zu].", __func__, dataVec.size()), HCCL_E_PARA);

    Hccl::BinaryStream binaryStream(dataVec[STREAM_RES_TYPE].data);
    std::vector<char> transportUniqueId;
    binaryStream >> transportUniqueId;
    CHK_PRT_RET(transportUniqueId.empty(), HCCL_ERROR("[%s] transport unique id is empty.", __func__), HCCL_E_PARA);

    ChannelEntityReader reader(transportUniqueId.data(), transportUniqueId.size());
    uint32_t transportType = 0;
    uint32_t notifyNum = 0;
    uint32_t bufferNum = 0;
    CHK_PRT_RET(
        !reader.Read(transportType) || !reader.Read(notifyNum) || !reader.Read(bufferNum),
        HCCL_ERROR(
            "[%s] invalid PCIE transport unique id header, transportType[%u], notifyNum[%u], bufferNum[%u].", __func__,
            transportType, notifyNum, bufferNum),
        HCCL_E_PARA);
    (void)transportType;

    std::vector<char> localNotifyData;
    std::vector<char> remoteNotifyData;
    std::vector<char> localBufferData;
    std::vector<char> remoteBufferData;
    CHK_PRT_RET(
        !reader.ReadVector(localNotifyData) || !reader.ReadVector(remoteNotifyData)
            || !reader.ReadVector(localBufferData) || !reader.ReadVector(remoteBufferData),
        HCCL_ERROR("[%s] invalid PCIE transport unique id resource sections.", __func__), HCCL_E_PARA);

    size_t localNotifyOffset = 0;
    size_t remoteNotifyOffset = 0;
    size_t localBufferOffset = 0;
    size_t remoteBufferOffset = 0;

    ChannelEntity entity{};
    entity.compatChannelHandle = originHandle;

    std::vector<RegedNotifyEntity> localNotifies;
    localNotifies.reserve(notifyNum);
    for (uint32_t index = 0; index < notifyNum; ++index) {
        uint32_t notifyId = 0;
        uint32_t devPhyId = 0;
        CHK_PRT_RET(
            !ReadPcieLocalNotify(localNotifyData, localNotifyOffset, notifyId, devPhyId),
            HCCL_ERROR("[%s] invalid PCIE local notify[%u].", __func__, index), HCCL_E_PARA);
        localNotifyOffset += PCIE_NOTIFY_SIZE;
        CHK_PRT_RET(
            !IsValidNotifyId(notifyId),
            HCCL_ERROR("[%s] invalid PCIE local notify[%u], id[%u].", __func__, index, notifyId), HCCL_E_PARA);
        RegedNotifyEntity notify{};
        notify.type = REGED_NOTIFY_IPC_RT;
        notify.notifyInfo.ipcRt.addr = 0;
        notify.notifyInfo.ipcRt.size = 0;
        notify.notifyInfo.ipcRt.notifyId = static_cast<int32_t>(notifyId);
        localNotifies.push_back(notify);
    }

    std::vector<RegedNotifyEntity> remoteNotifies;
    remoteNotifies.reserve(notifyNum);
    for (uint32_t index = 0; index < notifyNum; ++index) {
        uint64_t addr = 0;
        uint64_t size = 0;
        uint32_t notifyId = 0;
        CHK_PRT_RET(
            !ReadPcieRemoteNotify(remoteNotifyData, remoteNotifyOffset, addr, size, notifyId),
            HCCL_ERROR("[%s] invalid PCIE remote notify[%u].", __func__, index), HCCL_E_PARA);
        remoteNotifyOffset += PCIE_REMOTE_NOTIFY_SIZE;
        CHK_PRT_RET(
            (notifyId != UINT32_MAX && (addr == 0 || size < sizeof(uint32_t))) || !IsValidNotifyId(notifyId),
            HCCL_ERROR(
                "[%s] invalid PCIE remote notify[%u], addr[%llu], size[%llu], id[%u].", __func__, index, addr, size,
                notifyId),
            HCCL_E_PARA);
        RegedNotifyEntity notify{};
        notify.type = REGED_NOTIFY_IPC_RT;
        notify.notifyInfo.ipcRt.addr = addr;
        notify.notifyInfo.ipcRt.size = static_cast<uint32_t>(size);
        notify.notifyInfo.ipcRt.notifyId = static_cast<int32_t>(notifyId);
        remoteNotifies.push_back(notify);
    }

    std::vector<RegedBufferEntity> localBuffers;
    std::vector<RegedBufferEntity> remoteBuffers;
    localBuffers.reserve(bufferNum);
    remoteBuffers.reserve(bufferNum);
    for (uint32_t index = 0; index < bufferNum; ++index) {
        RegedBufferEntity buffer{};
        CHK_RET(FillPcieBuffer(localBufferData, localBufferOffset, index, buffer));
        localBuffers.push_back(buffer);
    }
    for (uint32_t index = 0; index < bufferNum; ++index) {
        RegedBufferEntity buffer{};
        CHK_RET(FillPcieBuffer(remoteBufferData, remoteBufferOffset, index, buffer));
        remoteBuffers.push_back(buffer);
    }
    entity.abiHeader = {HCOMM_CHANNEL_ENTITY_VERSION, HCOMM_CHANNEL_ENTITY_MAGIC_WORD, sizeof(ChannelEntity), 0};
    entity.engine = engine;
    entity.protocol = protocol;
    entity.localNotifyNum = notifyNum;
    entity.remoteNotifyNum = notifyNum;
    entity.localBufferNum = bufferNum;
    entity.remoteBufferNum = bufferNum;
    entity.sqNum = 0;
    entity.cqNum = 0;

    entity_ = entity;
    return StagePcieEntity(
        entity_, localNotifies, remoteNotifies, localBuffers, remoteBuffers, localNotifies_, remoteNotifies_,
        localBuffers_, remoteBuffers_, entityMem_, entityHandle);
}

HcclResult AicpuChannelEntityResources::Build(
    const std::vector<char>& packedChannelData, CommEngine engine, CommProtocol protocol, ChannelHandle originHandle,
    ChannelHandle& entityHandle)
{
    if (entityMem_) {
        entityHandle = ReinterpretAs<ChannelHandle>(entityMem_.ptr());
        return HCCL_SUCCESS;
    }
    Hccl::AicpuResPackageHelper packageHelper;
    std::vector<Hccl::ModuleData> dataVec = packageHelper.ParsePackedData(packedChannelData);
    CHK_PRT_RET(
        STREAM_RES_TYPE >= dataVec.size(),
        HCCL_ERROR("[%s] invalid packed channel data, size[%zu].", __func__, dataVec.size()), HCCL_E_PARA);

    Hccl::BinaryStream binaryStream(dataVec[STREAM_RES_TYPE].data);
    std::vector<char> transportUniqueId;
    binaryStream >> transportUniqueId;
    CHK_PRT_RET(transportUniqueId.empty(), HCCL_ERROR("[%s] transport unique id is empty.", __func__), HCCL_E_PARA);

    ChannelEntityReader reader(transportUniqueId.data(), transportUniqueId.size());
    uint32_t transportType = 0;
    uint32_t notifyNum = 0;
    uint32_t localBufferNum = 0;
    uint32_t remoteBufferNum = 0;
    uint32_t connectionNum = 0;
    // connNum 后的扩展区头 + 表指针：与 device 侧 Init 布局对齐（契约见 channel_param_pub.h
    // UB_UNIQUE_ID_EXT_*），host 预解析校验魔数/版本后跳过表指针不使用
    uint32_t extMagic = 0;
    uint32_t extVersion = 0;
    uint64_t devEpMemTablePtr = 0;
    std::vector<char> localNotifyData;
    std::vector<char> remoteNotifyData;
    std::vector<char> localBufferData;
    std::vector<char> remoteBufferData;
    std::vector<char> drainData;
    std::vector<char> connectionData;
    CHK_PRT_RET(
        !reader.Read(transportType) || !reader.Read(notifyNum) || !reader.Read(localBufferNum)
            || !reader.Read(remoteBufferNum) || !reader.Read(connectionNum) || !reader.Read(extMagic)
            || !reader.Read(extVersion) || extMagic != UB_UNIQUE_ID_EXT_MAGIC_WORD
            || extVersion != UB_UNIQUE_ID_EXT_VERSION || !reader.Read(devEpMemTablePtr)
            || !reader.ReadVector(localNotifyData) || !reader.ReadVector(remoteNotifyData)
            || !reader.ReadVector(localBufferData) || !reader.ReadVector(remoteBufferData)
            || !reader.ReadVector(drainData) || !reader.ReadVector(connectionData),
        HCCL_ERROR(
            "[%s] invalid UB transport unique id, extMagic[0x%x], extVersion[%u], size[%zu].", __func__, extMagic,
            extVersion, transportUniqueId.size()),
        HCCL_E_PARA);
    CHK_PRT_RET(
        connectionNum == 0 || connectionData.size() % connectionNum != 0,
        HCCL_ERROR(
            "[%s] invalid UB connection resource, num[%u], size[%zu].", __func__, connectionNum, connectionData.size()),
        HCCL_E_PARA);
    (void)transportType;
    (void)devEpMemTablePtr;

    auto& entity = entity_;
    entity = {};
    entity.compatChannelHandle = originHandle;

    // host侧组装实体源数据；0号槽位固定预留给drain，普通资源从1号槽位开始
    constexpr size_t LOCAL_NOTIFY_SIZE = sizeof(uint32_t) * 2U;
    CHK_PRT_RET(
        notifyNum != 0 && localNotifyData.size() / notifyNum != LOCAL_NOTIFY_SIZE,
        HCCL_ERROR(
            "[%s] invalid local notify resource size[%zu], num[%u].", __func__, localNotifyData.size(), notifyNum),
        HCCL_E_PARA);
    std::vector<RegedNotifyEntity> localNotifies(1);
    localNotifies[0].type = REGED_NOTIFY_INVALID;
    localNotifies.reserve(static_cast<size_t>(notifyNum) + 1U);
    const size_t localNotifySize = LOCAL_NOTIFY_SIZE;
    for (uint32_t index = 0; index < notifyNum; ++index) {
        ChannelEntityReader localNotifyReader(
            localNotifyData.data() + static_cast<size_t>(index) * localNotifySize, localNotifySize);
        uint32_t notifyId = 0;
        uint32_t devPhyId = 0;
        CHK_PRT_RET(
            !localNotifyReader.Read(notifyId) || !localNotifyReader.Read(devPhyId),
            HCCL_ERROR("[%s] invalid local notify[%u].", __func__, index), HCCL_E_PARA);
        (void)devPhyId;
        const ChannelRemoteResource res{0, sizeof(uint32_t), 0, 0, notifyId};
        if (!IsValidNotifyId(notifyId)) {
            HCCL_ERROR("[%s] invalid local notify[%u].", __func__, index);
            return HCCL_E_PARA;
        }
        RegedNotifyEntity notify{};
        FillRegedNotify(notify, res);
        localNotifies.push_back(notify);
    }

    std::vector<ChannelRemoteResource> remoteNotifyResources;
    std::vector<ChannelRemoteResource> remoteBufferResources;
    std::vector<ChannelLocalResource> localBufferResources;
    CHK_PRT_RET(
        !ReadRemoteResources(remoteNotifyData, notifyNum, remoteNotifyResources)
            || !ReadLocalResources(localBufferData, localBufferNum, localBufferResources)
            || !ReadRemoteResources(remoteBufferData, remoteBufferNum, remoteBufferResources),
        HCCL_ERROR("[%s] invalid UB buffer or notify resource.", __func__), HCCL_E_PARA);

    std::vector<RegedNotifyEntity> remoteNotifies;
    remoteNotifies.reserve(remoteNotifyResources.size());
    for (const auto& res : remoteNotifyResources) {
        RegedNotifyEntity notify{};
        CHK_PRT_RET(
            !IsValidNotifyId(res.notifyId), HCCL_ERROR("[%s] invalid remote notify resource.", __func__), HCCL_E_PARA);
        FillRegedNotify(notify, res);
        remoteNotifies.push_back(notify);
    }

    std::vector<RegedBufferEntity> localBuffers;
    localBuffers.reserve(localBufferResources.size());
    for (const auto& res : localBufferResources) {
        RegedBufferEntity buffer{};
        FillRegedBuffer(buffer, res);
        localBuffers.push_back(buffer);
    }

    // 0号槽位固定预留给drain，普通远端Buffer从1号槽位开始；无drain时保持空槽。
    std::vector<RegedBufferEntity> remoteBuffers(1);
    remoteBuffers[0].type = REGED_BUFFER_INVALID;
    remoteBuffers.reserve(remoteBufferResources.size() + 1U);
    for (const auto& res : remoteBufferResources) {
        RegedBufferEntity buffer{};
        FillRegedBuffer(buffer, res);
        remoteBuffers.push_back(buffer);
    }

    std::vector<SqContext> sqContexts(1);
    sqContexts[0].type = SQ_CONTEXT_TYPE_UB_JFS;
    const size_t connectionSize = connectionData.size() / connectionNum;
    std::vector<char> firstConnection(connectionData.begin(), connectionData.begin() + connectionSize);
    CHK_PRT_RET(
        !FillJfsContext(firstConnection, sqContexts[0].contextInfo.ubJfs, entity.devInfo),
        HCCL_ERROR("[%s] invalid first UB connection resource.", __func__), HCCL_E_PARA);

    // 契约定案：drain资源固定放在localNotifies/remoteBuffers的0号槽位。
    if (!drainData.empty()) {
        std::vector<ChannelRemoteResource> drainResources;
        CHK_PRT_RET(
            !ReadRemoteResources(drainData, DRAIN_RESOURCE_NUM, drainResources),
            HCCL_ERROR("[%s] invalid UB drain resource.", __func__), HCCL_E_PARA);
        RegedNotifyEntity drainNotify{};
        CHK_PRT_RET(
            !IsValidNotifyId(drainResources[0].notifyId), HCCL_ERROR("[%s] invalid drain notify resource.", __func__),
            HCCL_E_PARA);
        FillRegedNotify(drainNotify, drainResources[0]);
        localNotifies[0] = drainNotify;
        RegedBufferEntity drainBuffer{};
        FillRegedBuffer(drainBuffer, drainResources[1]);
        remoteBuffers[0] = drainBuffer;
    }

    entity.abiHeader = {HCOMM_CHANNEL_ENTITY_VERSION, HCOMM_CHANNEL_ENTITY_MAGIC_WORD, sizeof(ChannelEntity), 0};
    entity.engine = engine;
    entity.protocol = protocol;
    entity.localNotifyNum = static_cast<uint32_t>(localNotifies.size());
    entity.remoteNotifyNum = static_cast<uint32_t>(remoteNotifies.size());
    entity.localBufferNum = static_cast<uint32_t>(localBuffers.size());
    entity.remoteBufferNum = static_cast<uint32_t>(remoteBuffers.size());
    entity.sqNum = static_cast<uint32_t>(sqContexts.size());
    entity.cqNum = 0;

    CHK_RET(StageToDevice(localNotifies, localNotifies_, entity.localNotifyAddr));
    CHK_RET(StageToDevice(remoteNotifies, remoteNotifies_, entity.remoteNotifyAddr));
    CHK_RET(StageToDevice(localBuffers, localBuffers_, entity.localBufferAddr));
    CHK_RET(StageToDevice(remoteBuffers, remoteBuffers_, entity.remoteBufferAddr));
    // 未经 CreateChannels 预分配的路径（老 AICPU 引擎/公有直连），Build 内自分配兜底。
    if (!sqContexts_) {
        CHK_RET(PreAllocSqContexts());
    }
    CHK_RET(hrtMemSyncCopy(
        sqContexts_.ptr(), sizeof(SqContext) * sqContexts.size(), sqContexts.data(),
        sizeof(SqContext) * sqContexts.size(), HcclRtMemcpyKind::HCCL_RT_MEMCPY_KIND_HOST_TO_DEVICE));
    entity.sqContextAddr = static_cast<SqContext*>(sqContexts_.ptr());
    entity.cqContextAddr = nullptr;

    DeviceMem entityMem = DeviceMem::alloc(sizeof(ChannelEntity));
    CHK_PRT_RET(!entityMem, HCCL_ERROR("[%s] alloc device entity failed.", __func__), HCCL_E_MEMORY);
    CHK_RET(hrtMemSyncCopy(
        entityMem.ptr(), sizeof(ChannelEntity), &entity, sizeof(ChannelEntity),
        HcclRtMemcpyKind::HCCL_RT_MEMCPY_KIND_HOST_TO_DEVICE));
    entityMem_ = std::move(entityMem);
    entityHandle = ReinterpretAs<ChannelHandle>(entityMem_.ptr());
    return HCCL_SUCCESS;
}

HcclResult AicpuChannelEntityResources::Refresh(
    const std::vector<char>& packedChannelData, CommEngine engine, CommProtocol protocol)
{
    if (!entityMem_) {
        HCCL_INFO("[%s] entity is not published, skip refresh.", __func__);
        return HCCL_SUCCESS;
    }
    CHK_PRT_RET(
        !sqContexts_ || !entityMem_,
        HCCL_ERROR(
            "[%s] published entity resources are not preallocated, sqContexts[%p], entity[%p].", __func__,
            static_cast<void*>(sqContexts_.ptr()), static_cast<void*>(entityMem_.ptr())),
        HCCL_E_PTR);
    AicpuChannelEntityResources staged;
    ChannelHandle stagedHandle = 0;
    CHK_RET(staged.Build(packedChannelData, engine, protocol, entity_.compatChannelHandle, stagedHandle));
    CHK_PRT_RET(
        staged.sqContexts_.size() != sqContexts_.size(),
        HCCL_ERROR(
            "[%s] staged sqContexts size[%zu] mismatch published[%zu].", __func__, staged.sqContexts_.size(),
            sqContexts_.size()),
        HCCL_E_PARA);
    HcclResult ret = Hccl::HrtMemcpy(
        sqContexts_.ptr(), sqContexts_.size(), staged.sqContexts_.ptr(), staged.sqContexts_.size(),
        Hccl::tagRtMemcpyKind::RT_MEMCPY_DEVICE_TO_DEVICE);
    CHK_PRT_RET(
        ret != HCCL_SUCCESS,
        HCCL_ERROR("[%s] publish sqContexts failed, ret[0x%016llx].", __func__, HCCL_ERROR_CODE(ret)), ret);
    staged.entity_.sqContextAddr = static_cast<SqContext*>(sqContexts_.ptr());
    staged.entity_.compatChannelHandle = entity_.compatChannelHandle;
    ret = Hccl::HrtMemcpy(
        entityMem_.ptr(), entityMem_.size(), &staged.entity_, sizeof(staged.entity_),
        Hccl::tagRtMemcpyKind::RT_MEMCPY_HOST_TO_DEVICE);
    CHK_PRT_RET(
        ret != HCCL_SUCCESS, HCCL_ERROR("[%s] publish entity failed, ret[0x%016llx].", __func__, HCCL_ERROR_CODE(ret)),
        ret);

    localNotifies_.free();
    remoteNotifies_.free();
    localBuffers_.free();
    remoteBuffers_.free();
    entity_ = staged.entity_;
    localNotifies_ = std::move(staged.localNotifies_);
    remoteNotifies_ = std::move(staged.remoteNotifies_);
    localBuffers_ = std::move(staged.localBuffers_);
    remoteBuffers_ = std::move(staged.remoteBuffers_);
    return HCCL_SUCCESS;
}

} // namespace hcomm
