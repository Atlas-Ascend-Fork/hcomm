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
#define HCCL_VM_MODULE "STUB"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unistd.h>

#include "ascend_hal.h"
#include "barrier_real_wait.h"
#include "device_sqe_parse_stub.h"
#include "hccl_device_pub.h"
#include "runtime_state/sim_models.h"
#include "runtime_state/db_sim_runner_common.h"
#include "runtime_state/db_sim_runner_ops.h"
#include "sim_common_defs.h"

#include "sim_log.h"

using namespace HcclSim;

#ifdef __cplusplus
extern "C" {
#endif // __cplusplus

drvError_t halEschedAttachDevice(unsigned int devId)
{
    (void)devId;
    HCCL_VM_DEBUG("AttachDevice is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halEschedDettachDevice(unsigned int devId)
{
    (void)devId;
    HCCL_VM_DEBUG("DettachDevice is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halEschedCreateGrpEx(uint32_t devId, struct esched_grp_para* grpPara, unsigned int* grpId)
{
    (void)devId;
    (void)grpPara;
    (void)grpId;
    HCCL_VM_DEBUG("CreateGrpEx is empty.");
    return DRV_ERROR_NONE;
}

drvError_t
halEschedSubscribeEvent(unsigned int devId, unsigned int grpId, unsigned int threadId, unsigned long long eventBitmap)
{
    (void)devId;
    (void)grpId;
    (void)threadId;
    (void)eventBitmap;
    HCCL_VM_DEBUG("SubscribeEvent is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halEschedQueryInfo(
    unsigned int devId, ESCHED_QUERY_TYPE type, struct esched_input_info* inPut, struct esched_output_info* outPut)
{
    (void)devId;
    (void)type;
    (void)inPut;
    (void)outPut;
    HCCL_VM_DEBUG("QueryInfo is empty.");
    return DRV_ERROR_NONE;
}

drvError_t
halEschedWaitEvent(unsigned int devId, unsigned int grpId, unsigned int threadId, int timeout, struct event_info* event)
{
    (void)devId;
    (void)grpId;
    (void)threadId;
    (void)timeout;
    (void)event;
    HCCL_VM_DEBUG("WaitEvent is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halEschedRegisterAckFunc(
    unsigned int grpId, EVENT_ID eventId,
    void (*ackFunc)(unsigned int devId, unsigned int subevent_id, char* msg, unsigned int msgLen))
{
    (void)grpId;
    (void)eventId;
    (void)ackFunc;
    HCCL_VM_DEBUG("RegisterAckFunc is empty.");
    return DRV_ERROR_NONE;
}

drvError_t drvGetDevNum(uint32_t* num_dev)
{
    *num_dev = 1;
    HCCL_VM_INFO("num_dev:{}", *num_dev);
    return DRV_ERROR_NONE;
}

drvError_t halGetChipInfo(unsigned int devId, halChipInfo* chipInfo)
{
    uint32_t devKey = GetCurDeviceKey();
    auto locDevice = sim::runtime::Db::GetById<sim::runtime::Device>(devKey);
    if (!locDevice.ok()) {
        HCCL_VM_ERROR("get device by key {} failed.", devKey);
        return DRV_ERROR_INNER_ERR;
    }
    if (locDevice->physical_id != devId) {
        HCCL_VM_WARN("devId {} mismatch physicalId {} of device key {}.", devId, locDevice->physical_id, devKey);
    }
    strncpy((char*)chipInfo->name, locDevice->soc_version, MAX_CHIP_NAME - 1);
    HCCL_VM_INFO("return socVersion[{}] for devId[{}].", locDevice->soc_version, devId);
    return DRV_ERROR_NONE;
}

drvError_t halHostRegister(void* src_ptr, UINT64 size, UINT32 flag, UINT32 devid, void** dst_ptr)
{
    (void)src_ptr;
    (void)size;
    (void)flag;
    (void)devid;
    (void)dst_ptr;
    HCCL_VM_DEBUG("HostRegister is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halHostUnregister(void* src_ptr, UINT32 devid)
{
    (void)src_ptr;
    (void)devid;
    HCCL_VM_DEBUG("HostUnregister is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halMemCtl(int type, void* param_value, size_t param_value_size, void* out_value, size_t* out_size_ret)
{
    (void)type;
    (void)param_value;
    (void)param_value_size;
    (void)out_value;
    (void)out_size_ret;
    HCCL_VM_DEBUG("MemCtl is empty.");
    return DRV_ERROR_NONE;
}

drvError_t drvGetPlatformInfo(uint32_t* info)
{
    // 0 表示 device 侧(与真机一致)，hcomm 依此选择 AICPU dispatcher
    *info = 0;
    HCCL_VM_INFO("drvGetPlatform:{}", *info);
    return DRV_ERROR_NONE;
}

drvError_t drvQueryProcessHostPid(
    int pid, unsigned int* chip_id, unsigned int* vfid, unsigned int* host_pid, unsigned int* cp_type)
{
    (void)pid;
    (void)chip_id;
    (void)vfid;
    (void)host_pid;
    (void)cp_type;
    HCCL_VM_DEBUG("QueryProcessHostPid is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halGetDeviceInfo(uint32_t devId, int32_t moduleType, int32_t infoType, int64_t* value)
{
    (void)devId;
    if (moduleType == (int32_t)MODULE_TYPE_SYSTEM && infoType == (int32_t)INFO_TYPE_VERSION) {
        int64_t hardwareVersion = 0xf00;
        // *value = hardwareVersion;
    } else if ((moduleType == (int32_t)MODULE_TYPE_SYSTEM) && (infoType == (int32_t)INFO_TYPE_CORE_NUM)) {
        *value = 1;
    } else if ((moduleType == (int32_t)MODULE_TYPE_AICORE) && (infoType == (int32_t)INFO_TYPE_CORE_NUM)) {
        // 模拟昇腾 AI CORE 数量
        *value = AI_CORE_NUM;
    } else if ((moduleType == (int32_t)MODULE_TYPE_VECTOR_CORE) && (infoType == (int32_t)INFO_TYPE_CORE_NUM)) {
        // 模拟昇腾 VECTOR CORE 数量
        *value = g_aivCoreNum;
    } else {
        *value = 0;
    }
    return DRV_ERROR_NONE;
}

drvError_t halEschedSubmitEvent(unsigned int devId, struct event_summary* event)
{
    (void)devId;
    (void)event;
    HCCL_VM_DEBUG("SubmitEvent is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halEschedSubmitEventEx(unsigned int devId, unsigned int hostId, struct event_summary* event)
{
    (void)devId;
    (void)hostId;
    (void)event;
    HCCL_VM_DEBUG("SubmitEventEx is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halBindCgroup(BIND_CGROUP_TYPE bindType)
{
    (void)bindType;
    HCCL_VM_DEBUG("BindCgroup is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halGetAPIVersion(int* halAPIVersion)
{
    (void)halAPIVersion;
    HCCL_VM_DEBUG("GetAPIVersion is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halSensorNodeRegister(uint32_t devId, struct halSensorNodeCfg* cfg, uint64_t* handle)
{
    (void)devId;
    (void)cfg;
    (void)handle;
    HCCL_VM_DEBUG("RegisterSensorNode is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halSensorNodeUnregister(uint32_t devId, uint64_t handle)
{
    (void)devId;
    (void)handle;
    HCCL_VM_DEBUG("UnregisterSensorNode is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halSensorNodeUpdateState(uint32_t devId, uint64_t handle, int val, halGeneralEventType_t assertion)
{
    (void)devId;
    (void)handle;
    (void)val;
    (void)assertion;
    HCCL_VM_DEBUG("UpdateSensorNodeState is empty.");
    return DRV_ERROR_NONE;
}

drvError_t drvDeviceGetPhyIdByIndex(uint32_t devIndex, uint32_t* phyId)
{
    (void)devIndex;
    (void)phyId;
    return DRV_ERROR_NONE;
}

drvError_t drvMemcpy(DVdeviceptr dst, size_t dest_max, DVdeviceptr src, size_t byte_count)
{
    (void)dst;
    (void)dest_max;
    (void)src;
    (void)byte_count;
    return DRV_ERROR_NONE;
}

int halGrpQuery(GroupQueryCmdType cmd, void* inBuff, unsigned int inLen, void* outBuff, unsigned int* outLen)
{
    (void)cmd;
    (void)inBuff;
    (void)inLen;
    (void)outBuff;
    (void)outLen;
    HCCL_VM_DEBUG("GrpQuery is empty.");
    return 0;
}

pid_t drvDeviceGetBareTgid(void)
{
    pid_t pid = getpid();
    HCCL_VM_INFO("pid:{}", pid);
    return pid;
}

drvError_t halResourceIdCheck(struct drvResIdKey* info)
{
    (void)info;
    HCCL_VM_DEBUG("ResourceIdCheck is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halSqCqQuery(uint32_t devId, struct halSqCqQueryInfo* info)
{
    (void)devId;
    HCCL_VM_DEBUG("SqCqQuery is empty.");
    if (info == nullptr) {
        return DRV_ERROR_INNER_ERR;
    }

    SetLastQuerySqId(info->sqId);
    int head = GetSqTail(info->sqId);
    switch (info->prop) {
        case DRV_SQCQ_PROP_SQ_HEAD: {
            // 方案二（level2 形态，2a′；详见设计文档 §9.2）：自动门控命中（当前算子为
            // reduce 类 + 64bit/PROD 内联 CPU 归约，判定见 barrier_real_wait.cc）且 runner
            // 已安装时，先在本查询内阻塞等待该 sqId 流上已记录任务全部被 runner 回放完成
            // （isDone），再按原契约应答 head=tail——计数契约不变（"head 追上 tail"=数据已
            // 落地），等待藏进查询内部，等价于真机"head 由 SDMA 硬件完成推进"的一次性到位
            // 形态。由此 HcommThreadJoin/HcommThreadSynchronize 自旋、MakeSureAvailableSpace
            // 容量检查、PollCompletion 等全部 head 消费者统一获得反压，无需任何北向符号抢占。
            // 门控未命中 / runner 未安装 / 异常 fail-open 时立即返回，与基线逐字节一致；
            // 其余 prop 分支（SQ_TAIL/SQ_DEPTH/SQ_BASE 等）行为完全不变。
            (void)sim::BarrierRealWait(static_cast<uint64_t>(info->sqId), /*wholeTable=*/false, "L2-SqHead");
            info->value[0] = head;
            return DRV_ERROR_NONE;
        }
        case DRV_SQCQ_PROP_SQ_DEPTH: {
            info->value[0] = HCCL_SQE_MAX_CNT; // 2048
            return DRV_ERROR_NONE;
        }
        case DRV_SQCQ_PROP_SQ_TAIL: {
            info->value[0] = head; // 代表sqBuffer一直为空
            return DRV_ERROR_NONE;
        };
        case DRV_SQCQ_PROP_SQ_BASE: {
            uint8_t* buffer = nullptr;
            GetSqBufferAddr(&buffer);
            info->value[0] = reinterpret_cast<uintptr_t>(buffer) & 0xFFFFFFFF;
            info->value[1] = reinterpret_cast<uintptr_t>(buffer) >> 32;
        }
        default:
            return DRV_ERROR_NONE;
    }
    return DRV_ERROR_NONE;
}

drvError_t halSqCqConfig(uint32_t devId, struct halSqCqConfigInfo* info)
{
    HCCL_VM_DEBUG("devId[{}] is empty.", devId);
    if (info->prop == DRV_SQCQ_PROP_SQ_TAIL) {
        ParseA5SqeFromSqBuffer(devId, info);
    }
    return DRV_ERROR_NONE;
}

drvError_t halCqReportRecv(uint32_t devId, struct halReportRecvInfo* info)
{
    (void)devId;
    if (info == nullptr) {
        return DRV_ERROR_INNER_ERR;
    }
    info->report_cqe_num = 0;
    return DRV_ERROR_NONE;
}

drvError_t halShrIdInfoGet(const char* name, struct shrIdGetInfo* info)
{
    (void)name;
    (void)info;
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halTsdrvCtl(uint32_t devId, int cmd, void* param, size_t paramSize, void* out, size_t* outSize)
{
    (void)devId;
    (void)cmd;
    (void)param;
    (void)paramSize;
    (void)out;
    (void)outSize;
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t halResourceIdRestore(struct drvResIdKey* info)
{
    (void)info;
    HCCL_VM_DEBUG("is empty.");
    return DRV_ERROR_NONE;
}

drvError_t drvGetLocalDevIDByHostDevID(uint32_t host_dev_id, uint32_t* local_dev_id)
{
    *local_dev_id = host_dev_id;
    HCCL_VM_DEBUG("host_dev_id:{}, local_dev_id:{}", host_dev_id, *local_dev_id);
    return DRV_ERROR_NONE;
}

drvError_t halEschedCreateGrp(unsigned int devId, unsigned int grpId, GROUP_TYPE type)
{
    (void)devId;
    (void)grpId;
    (void)type;
    HCCL_VM_DEBUG("CreateGrp is empty.");
    return DRV_ERROR_NONE;
}

drvError_t drvGetDevIDByLocalDevID(uint32_t localDevId, uint32_t* devId)
{
    *devId = localDevId;
    HCCL_VM_INFO("localDevId:{}, devId:{}", localDevId, *devId);
    return DRV_ERROR_NONE;
}

drvError_t halHostUnregisterEx(void* src_ptr, UINT32 devid, UINT32 flag)
{
    (void)src_ptr;
    (void)devid;
    (void)flag;
    HCCL_VM_DEBUG("HostUnregisterEx is empty.");
    return DRV_ERROR_NONE;
}

#ifdef __cplusplus
}
#endif
