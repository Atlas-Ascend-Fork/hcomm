/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// HcclAicpuKernelLaunchColl

#include <mutex>
#include <thread>
#include <sstream>
#include <string>
#include <vector>

#include "adapter_rts.h"
#include "log.h"
#include "hccl/hccl_launch.h"
#include "hccl/hccl_res.h"
#include "op_retry_common_def.h"
#include "hccl_comm_pub.h"
#include "hccl_comm.h"
#include "coll_comm.h"
#include "my_rank.h"
#include "hccl_diag.h"
#include "hccl_kernel_launch_aicpu.h"

// 是否已拷贝过hccl device so到device侧
// 拷贝成功后才置为 true，其他下发线程需等待拷贝完成。
static std::mutex hcclDeviceSoCopyMutex;
static bool isHcclDeviceSoCopied = false;

constexpr uint32_t AICPU_KERNEL_EXEC_TIMEOUT_OFFSET = 25;

HcclResult CopyHcclDeviceSoToDevice(HcclComm comm, const HcclKernelFuncInfo* funcInfo)
{
    // 获取libhccl_aicpu_kernel.so在host侧的句柄
    aclrtBinHandle hcclBinKernelHandle = nullptr;
    hccl::hcclComm* hcclComm = static_cast<hccl::hcclComm*>(comm);
    hccl::CollComm* collComm = hcclComm->GetCollComm();
    CHK_PTR_NULL(collComm);
    CHK_RET(collComm->GetHcclBinHandle(hcclBinKernelHandle, funcInfo->kernelSoName));

    // 强制调用aclrtBinaryGetFunction, 确保libhccl_aicpu_kernel.so被拷贝到device
    // 注意: 只用来触发so拷贝, 不会真的下发hccl aicpu kernel
    aclrtFuncHandle hcclFuncHandle;
    aclError ret = aclrtBinaryGetFunction(hcclBinKernelHandle, funcInfo->kernelFuncName, &hcclFuncHandle);
    CHK_PRT_RET(
        ret != ACL_SUCCESS,
        HCCL_ERROR(
            "[CopyHcclDeviceSoToDevice] get func handle failed, ret[%d], soName:%s, kernelName:%s", ret,
            funcInfo->kernelSoName, funcInfo->kernelFuncName),
        HCCL_E_RUNTIME);

    HCCL_INFO(
        "[CopyHcclDeviceSoToDevice] use aclrtBinaryGetFunction for kernel[%s] to copy %s to device",
        funcInfo->kernelFuncName, funcInfo->kernelSoName);

    return HCCL_SUCCESS;
}

HcclResult GetHcommFuncHandle(HcclComm comm, const std::string& kernelFuncName, aclrtFuncHandle& hcommFuncHandle)
{
    hccl::hcclComm* hcclComm = static_cast<hccl::hcclComm*>(comm);
    aclrtBinHandle hcommBinHandle = hcclComm->GetBinHandle(); // hcomm lib_ccl_kernel.so
    CHK_PTR_NULL(hcommBinHandle);

    aclError ret = aclrtBinaryGetFunction(hcommBinHandle, kernelFuncName.c_str(), &hcommFuncHandle);
    CHK_PRT_RET(
        ret != ACL_SUCCESS,
        HCCL_ERROR("[GetHcommFuncHandle] get func handle failed, ret[%d], kernelName:%s", ret, kernelFuncName.c_str()),
        HCCL_E_RUNTIME);

    return HCCL_SUCCESS;
}

HcclResult PrepareArgsHandle(
    HcclComm comm, aclrtFuncHandle funcHandle, const std::string& kernelFuncName, const HcclKernelFuncInfo* funcInfo,
    ThreadHandle aicpuThreadHandle, aclrtArgsHandle& argsHandle, const HcclOpDesc* opInfo,
    const HcclKernelLaunchCfg* kernelLaunchCfg)
{
    // 1. 获取args指向OpParam
    uint32_t argSize = funcInfo->argSize;
    void* args = funcInfo->args;

    // 2. 初始化hcomm aicpu kernel的参数 (需存放变长struct OpParam)
    const uint64_t ccKernelParamSize = sizeof(HcclCcKernelParam) + argSize;
    void* ccKernelParamMem = malloc(ccKernelParamSize);
    if (!ccKernelParamMem) {
        // 内存分配失败
        HCCL_ERROR("[PrepareArgsHandle] malloc HcclCcKernelParam failed!");
        return HCCL_E_INTERNAL;
    }
    HcclCcKernelParam* tmpCcKernelParamPtr = new (ccKernelParamMem) HcclCcKernelParam(); // placement-new
    auto deleter = [](HcclCcKernelParam* p) {
        if (p) {
            p->~HcclCcKernelParam();
            free(p);
        }
    };
    std::unique_ptr<HcclCcKernelParam, decltype(deleter)> ccKernelParamPtr(tmpCcKernelParamPtr, deleter);
    HcclCcKernelParam& ccKernelParam = *ccKernelParamPtr;

    // 3. 准备参数
    // 注意: HcclGetCommName会将commName string后面的\0一起拷贝, 因此无需memset
    CHK_RET(HcclGetCommName(comm, ccKernelParam.commName));
    // 注意: kernelSoName/kernelFuncName在op_common.c中使用sprintf_s设置, 已包含\0, 无需memset
    CHK_SAFETY_FUNC_RET(strcpy_s(ccKernelParam.hcclDeviceSoName, HCCL_KERNEL_SO_NAME_MAX_LEN, funcInfo->kernelSoName));
    CHK_SAFETY_FUNC_RET(
        strcpy_s(ccKernelParam.unfoldFuncName, HCCL_KERNEL_FUNC_NAME_MAX_LEN, funcInfo->kernelFuncName));
    // 注意: tag 当前由 opType_commName 拼成
    static const std::map<HcclCMDType, std::string> hcclOpTypeMap = {
        {HcclCMDType::HCCL_CMD_BROADCAST, "Broadcast_"},
        {HcclCMDType::HCCL_CMD_ALLREDUCE, "AllReduce_"},
        {HcclCMDType::HCCL_CMD_REDUCE, "Reduce_"},
        {HcclCMDType::HCCL_CMD_ALLGATHER, "AllGather_"},
        {HcclCMDType::HCCL_CMD_ALLGATHER_V, "AllGatherV_"},
        {HcclCMDType::HCCL_CMD_REDUCE_SCATTER, "ReduceScatter_"},
        {HcclCMDType::HCCL_CMD_REDUCE_SCATTER_V, "ReduceScatterV_"},
        {HcclCMDType::HCCL_CMD_ALLTOALL, "ALLTOALL_"},
        {HcclCMDType::HCCL_CMD_ALLTOALLV, "ALLTOALLV_"},
        {HcclCMDType::HCCL_CMD_ALLTOALLVC, "ALLTOALLVC_"},
        {HcclCMDType::HCCL_CMD_SCATTER, "Scatter_"},
    };
    const auto opTypeIt = hcclOpTypeMap.find(opInfo->coll.cmdType);
    CHK_PRT_RET(
        opTypeIt == hcclOpTypeMap.end(),
        HCCL_ERROR("[PrepareArgsHandle] unsupported cmdType[%u]", static_cast<uint32_t>(opInfo->coll.cmdType)),
        HCCL_E_PARA);
    std::string tag = opTypeIt->second + std::string(ccKernelParam.commName);
    CHK_SAFETY_FUNC_RET(strncpy_s(ccKernelParam.tag, hcomm::HcclOpIdentifier::TAG_LENGTH, tag.c_str(), tag.length()));
    ccKernelParam.cmdType = opInfo->coll.cmdType;
    const u32 execTimeOutSec
        = kernelLaunchCfg->execTimeOut; // 用户配置的kernel基础执行时间 (各timeout在此基础上加偏移量)
    if (execTimeOutSec == 0 || execTimeOutSec == 0xFFFFFFFFu) {
        ccKernelParam.retryWaitTimeout = 0;
    } else if (execTimeOutSec > UINT32_MAX - AICPU_KERNEL_EXEC_TIMEOUT_OFFSET) {
        ccKernelParam.retryWaitTimeout = UINT32_MAX;
    } else {
        ccKernelParam.retryWaitTimeout = execTimeOutSec + AICPU_KERNEL_EXEC_TIMEOUT_OFFSET;
    } // 防止execTimeOutSec回绕，丢失真实数值

    const hccl::CollComm* collComm = static_cast<hccl::hcclComm*>(comm)->GetCollComm();
    CHK_PTR_NULL(collComm);
    ccKernelParam.userRank = collComm->GetMyRankId();

    // aicpuThreadHandle保存的是Device侧HcommThreadEntity的地址
    // Device侧按内部线程句柄查表前，需通过HcommThreadUnwrapHandle取出compatThreadHandle
    ccKernelParam.aicpuMainThread = aicpuThreadHandle;
    ccKernelParam.opParamSize = argSize;
    CHK_SAFETY_FUNC_RET(memcpy_s(ccKernelParam.opParamData, argSize, args, argSize));

    // 4. 初始化argsHandle并追加参数
    aclError ret = aclrtKernelArgsInit(funcHandle, &argsHandle);
    CHK_PRT_RET(
        ret != ACL_SUCCESS,
        HCCL_ERROR("[PrepareArgsHandle] args init failed, ret[%d], kernelName:%s", ret, kernelFuncName.c_str()),
        HCCL_E_RUNTIME);

    aclrtParamHandle paraHandle;
    ret = aclrtKernelArgsAppend(argsHandle, &ccKernelParam, ccKernelParamSize, &paraHandle);
    CHK_PRT_RET(
        ret != ACL_SUCCESS,
        HCCL_ERROR("[PrepareArgsHandle] args append failed, ret[%d], kernelName:%s", ret, kernelFuncName.c_str()),
        HCCL_E_RUNTIME);

    // 5. finalize args
    ret = aclrtKernelArgsFinalize(argsHandle);
    CHK_PRT_RET(
        ret != ACL_SUCCESS,
        HCCL_ERROR("[PrepareArgsHandle] args finalize failed, ret[%d], kernelName:%s", ret, kernelFuncName.c_str()),
        HCCL_E_RUNTIME);

    return HCCL_SUCCESS;
}

HcclResult LaunchOpUnfoldKernel(
    aclrtFuncHandle funcHandle, aclrtArgsHandle argsHandle, const HcclOpDesc* opInfo,
    const HcclKernelLaunchCfg* kernelLaunchCfg, const std::string& kernelFuncName)
{
    // 准备下发配置
    aclrtLaunchKernelCfg cfg;
    aclrtLaunchKernelAttr attr;
    attr.id = ACL_RT_LAUNCH_KERNEL_ATTR_TIMEOUT;
    attr.value.timeout = kernelLaunchCfg->timeOut;
    cfg.numAttrs = 1;
    cfg.attrs = &attr;
    constexpr u32 numBlocks = 1;

    // 下发aicpu kernel
    // 注意: op_common.cc中传入的unfoldStream已经判断了提前展开及ThreadResGetInfo的结果,
    // 一定是unfoldThread或者param.stream
    aclrtStream unfoldStream = opInfo->coll.unfoldStream;
    CHK_PTR_NULL(unfoldStream);
    aclError ret = aclrtLaunchKernelWithConfig(funcHandle, numBlocks, unfoldStream, &cfg, argsHandle, nullptr);
    CHK_PRT_RET(
        ret != ACL_SUCCESS,
        HCCL_ERROR("[LaunchOpUnfoldKernel] launch kernel failed, ret[%d], kernelName:%s", ret, kernelFuncName.c_str()),
        HCCL_E_RUNTIME);

    return HCCL_SUCCESS;
}

HcclResult HcclAicpuKernelLaunchColl(
    HcclComm comm, const HcclOpDesc* opInfo, const HcclKernelFuncInfo* funcInfo, ThreadHandle aicpuThreadHandle,
    const HcclKernelLaunchCfg* kernelLaunchCfg)
{
    // 注意: 入参在HcclAicpuKernelLaunch中已经校验过非空

    // 校验芯片类型
    DevType deviceType;
    CHK_RET(hrtGetDeviceType(deviceType));
    CHK_PRT_RET(
        deviceType != DevType::DEV_TYPE_950,
        HCCL_ERROR("[HcclAicpuKernelLaunchColl] deviceType[%u] is not DevType::DEV_TYPE_950", deviceType), HCCL_E_PARA);

    // aicpu kernel profiling开始时间
    uint64_t beginTime = HcommGetProfilingSysCycleTime();

    // 校验入参
    CHK_PRT_RET(
        opInfo->opDescType != HCCL_OP_DESC_TYPE_COLL,
        HCCL_ERROR("[HcclAicpuKernelLaunchColl] opDescType[%u] is not HCCL_OP_DESC_TYPE_COLL", opInfo->opDescType),
        HCCL_E_PARA);
    CHK_PRT_RET(
        funcInfo->argSize > 0 && funcInfo->args == nullptr,
        HCCL_ERROR("[HcclAicpuKernelLaunchColl] args is null but argSize[%u] > 0", funcInfo->argSize), HCCL_E_PTR);

    // 打印信息
    HCCL_INFO(
        "[HcclAicpuKernelLaunchColl] opDescType[%u], kernelSo[%s], kernelFuncName[%s], "
        "argSize[%u], kernelLaunchTimeout[%llu],  kernelExecTimeout[%u]",
        opInfo->opDescType, funcInfo->kernelSoName, funcInfo->kernelFuncName, funcInfo->argSize,
        kernelLaunchCfg->timeOut, kernelLaunchCfg->execTimeOut);

    // 进程粒度首个AICPU kernel被hcomm接管时, 确保libhccl_aicpu_kernel.so被拷贝到device
    {
        std::lock_guard<std::mutex> lock(hcclDeviceSoCopyMutex);
        if (!isHcclDeviceSoCopied) {
            CHK_RET(CopyHcclDeviceSoToDevice(comm, funcInfo));
            isHcclDeviceSoCopied = true;
        }
    }

    // 获取function handle (hcomm aicpu entrance kernel)
    const std::string kernelFuncName = "RunAicpuOpUnfold";
    aclrtFuncHandle hcommFuncHandle; // host funcHandle of hcomm aicpu kernel
    CHK_RET(GetHcommFuncHandle(comm, kernelFuncName, hcommFuncHandle));

    // 获取args handle
    aclrtArgsHandle argsHandle;
    CHK_RET(PrepareArgsHandle(
        comm, hcommFuncHandle, kernelFuncName, funcInfo, aicpuThreadHandle, argsHandle, opInfo, kernelLaunchCfg));

    // 下发hcomm aicpu entrance kernel
    CHK_RET(LaunchOpUnfoldKernel(hcommFuncHandle, argsHandle, opInfo, kernelLaunchCfg, kernelFuncName));

    // Report hcomm aicpu entrance kernel profiling
    char* kernelNameCStr = const_cast<char*>(kernelFuncName.c_str());
    HcclResult ret = HcclReportAicpuKernel(comm, beginTime, kernelNameCStr);
    if (ret != HCCL_SUCCESS) {
        HCCL_ERROR(
            "[HcclAicpuKernelLaunchColl] HcclReportAicpuKernel failed, beginTime %lu, kernelNameCStr %s, ret %d ",
            beginTime, kernelNameCStr, ret);
        return ret;
    }

    return HCCL_SUCCESS;
}
