/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gtest/gtest.h"
#include <mockcpp/mokc.h>
#include <mockcpp/mockcpp.hpp>
#include <stdexcept>
#include <string>
#define private public
#define protected public
#include "profiling_handler.h"
#include "dlprof_function_v2.h"
#include "mirror_task_manager.h"
#include "communicator_impl.h"

#undef private
#undef protected

using namespace Hccl;

class ProfilingHandlerTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "ProfilingHandlerTest SetUP" << std::endl; }

    static void TearDownTestCase() { std::cout << "ProfilingHandlerTest TearDown" << std::endl; }

    virtual void SetUp()
    {
        std::cout << "A Test case in ProfilingHandlerTest SetUP" << std::endl;
        // 重置 DlProfFunction 为 stub 模式，避免加载 libprofapi.so 导致真实 profiling 函数返回错误
        Hccl::DlProfFunction::GetInstance().initializedFlag_ = false;
        Hccl::DlProfFunction::GetInstance().DlProfFunctionStubInit();
    }

    virtual void TearDown()
    {
        GlobalMockObject::verify();
        std::cout << "A Test case in ProfilingHandlerTest TearDown" << std::endl;
    }
};

// 全局状态为false：测试ReportHcclOpInfo接口
TEST_F(ProfilingHandlerTest, ReportHostApi_test)
{
    ProfilingHandler& handler = Hccl::ProfilingHandler::GetInstance();
    OpType opTyep = OpType::ALLREDUCE;
    uint64_t beginTime = 0;
    uint64_t endTime = 2;
    bool cachedReq = true;
    bool isAiCpu = 0;
    handler.ReportHostApi(opTyep, beginTime, endTime, cachedReq, isAiCpu);
}

TEST_F(ProfilingHandlerTest, ReportHcclOp_test)
{
    GlobalMirrorTasks& globalMirrorTasks = GlobalMirrorTasks::Instance();
    ProfilingHandler& handler = Hccl::ProfilingHandler::GetInstance();
    MirrorTaskManager mirrorTaskManager(0, &globalMirrorTasks, 0);
    std::shared_ptr<DfxOpInfo> dfxOpInfo = std::make_shared<DfxOpInfo>();
    CollOperator op;
    op.opType = OpType::ALLREDUCE;
    op.staticAddr = false;
    CommunicatorImpl* comm = new CommunicatorImpl;
    comm->rankSize = 2;
    dfxOpInfo->comm_ = comm;
    dfxOpInfo->op_ = op;
    mirrorTaskManager.SetCurrDfxOpInfo(dfxOpInfo);
    bool cachedReq = true;
    u32 ranksize = comm->GetRankSize();
    handler.ReportHcclOp(*dfxOpInfo, cachedReq);
    delete comm;
}

TEST_F(ProfilingHandlerTest, ReportHcclTaskApi_test)
{
    ProfilingHandler& handler = Hccl::ProfilingHandler::GetInstance();
    // 初始化TaskParam
    TaskParam taskParam
        = {.taskType = TaskParamType::TASK_NOTIFY_RECORD,
           .beginTime = 0,
           .endTime = 0,
           .taskPara = {.Notify = {.notifyID = 123, .value = 456}}};
    uint64_t beginTime = 0;
    uint64_t endTime = 1;
    bool isMasterSream = true;
    bool igonreLevel = false;
    bool cachedReq = true;
    handler.ReportHcclTaskApi(taskParam.taskType, beginTime, endTime, isMasterSream, cachedReq, igonreLevel);
}

TEST_F(ProfilingHandlerTest, ReportHcclTaskApi1_test)
{
    ProfilingHandler& handler = Hccl::ProfilingHandler::GetInstance();
    // 初始化TaskParam
    TaskParam taskParam
        = {.taskType = TaskParamType::TASK_NOTIFY_RECORD,
           .beginTime = 0,
           .endTime = 0,
           .taskPara = {.Notify = {.notifyID = 123, .value = 456}}};
    uint64_t beginTime = 0;
    uint64_t endTime = 1;
    bool isMasterSream = true;
    bool igonreLevel = false;
    bool cachedReq = true;
    handler.enableHcclNode_ = true;
    handler.enableHcclL1_ = true;
    handler.ReportHcclTaskApi(taskParam.taskType, beginTime, endTime, isMasterSream, cachedReq, igonreLevel);
}

TEST_F(ProfilingHandlerTest, ReportHcclTaskApi2_test)
{
    ProfilingHandler& handler = Hccl::ProfilingHandler::GetInstance();
    // 初始化TaskParam
    TaskParam taskParam
        = {.taskType = TaskParamType::TASK_NOTIFY_RECORD,
           .beginTime = 0,
           .endTime = 0,
           .taskPara = {.Notify = {.notifyID = 123, .value = 456}}};
    uint64_t beginTime = 0;
    uint64_t endTime = 1;
    bool isMasterSream = true;
    bool igonreLevel = false;
    bool cachedReq = true;
    handler.enableHcclNode_ = true;
    handler.ReportHcclTaskApi(taskParam.taskType, beginTime, endTime, isMasterSream, cachedReq, igonreLevel);
}

TEST_F(ProfilingHandlerTest, ReportHcclTaskDetails_test)
{
    ProfilingHandler& handler = Hccl::ProfilingHandler::GetInstance();
    bool cachedReq = true;
    GlobalMirrorTasks& globalMirrorTasks = GlobalMirrorTasks::Instance();
    MirrorTaskManager mirrorTaskManager(0, &globalMirrorTasks, 0);
    // 初始化TaskParam
    TaskParam taskParam
        = {.taskType = TaskParamType::TASK_NOTIFY_RECORD,
           .beginTime = 0,
           .endTime = 0,
           .taskPara = {.Notify = {.notifyID = 123, .value = 456}}};
    // 初始化dfxOpInfo
    std::shared_ptr<DfxOpInfo> dfxOpInfo = std::make_shared<DfxOpInfo>();
    CollOperator op;
    op.opType = OpType::ALLREDUCE;
    op.staticAddr = false;
    dfxOpInfo->op_ = op;
    CommunicatorImpl* comm = new CommunicatorImpl;
    dfxOpInfo->comm_ = comm;
    mirrorTaskManager.SetCurrDfxOpInfo(dfxOpInfo);
    auto taskInfo = std::make_unique<TaskInfo>(3, 0, 0, taskParam, dfxOpInfo);
    handler.ReportHcclTaskDetails(*taskInfo, cachedReq);
    delete comm;
}

TEST_F(ProfilingHandlerTest, ut_CommandHandle_When_ParamIsNullptr_Expect_ReturnHCCL_E_PARA)
{
    ProfilingHandler& handler = Hccl::ProfilingHandler::GetInstance();
    uint32_t rtType = 0;
    void* data = nullptr;
    uint32_t len = 0;
    auto ret = handler.CommandHandle(rtType, data, len);
    EXPECT_EQ(ret, HCCL_E_PARA);
}

TEST_F(ProfilingHandlerTest, ut_CommandHandle_When_TypeIsUnexpected_Expect_ReturnHCCL_SUCCESS)
{
    ProfilingHandler& handler = Hccl::ProfilingHandler::GetInstance();
    uint32_t rtType = 1;
    rtProfCommandHandle_t data{};
    data.type = 0;
    uint32_t len = 0;
    auto ret = handler.CommandHandle(rtType, static_cast<void*>(&data), len);
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

TEST_F(ProfilingHandlerTest, GetHCCLReportData_test)
{
    ProfilingHandler& handler = Hccl::ProfilingHandler::GetInstance();
    bool cachedReq = true;
    GlobalMirrorTasks& globalMirrorTasks = GlobalMirrorTasks::Instance();
    MirrorTaskManager mirrorTaskManager(0, &globalMirrorTasks, 0);
    // 初始化TaskParam
    TaskParam taskParam
        = {.taskType = TaskParamType::TASK_SDMA,
           .beginTime = 0,
           .endTime = 0,
           .taskPara = {.Notify = {.notifyID = 123, .value = 456}}};
    // 初始化dfxOpInfo
    std::shared_ptr<DfxOpInfo> dfxOpInfo = std::make_shared<DfxOpInfo>();
    CollOperator op;
    op.opType = OpType::ALLREDUCE;
    op.staticAddr = false;
    dfxOpInfo->op_ = op;
    CommunicatorImpl* comm = new CommunicatorImpl;
    dfxOpInfo->comm_ = comm;
    mirrorTaskManager.SetCurrDfxOpInfo(dfxOpInfo);
    auto taskInfo = std::make_unique<TaskInfo>(3, 0, 0, taskParam, dfxOpInfo);
    HCCLReportData hcclReportData;
    handler.GetHCCLReportData(*taskInfo, hcclReportData);
    delete comm;
}

TEST_F(ProfilingHandlerTest, GetHCCLReportData1_test)
{
    ProfilingHandler& handler = Hccl::ProfilingHandler::GetInstance();
    bool cachedReq = true;
    GlobalMirrorTasks& globalMirrorTasks = GlobalMirrorTasks::Instance();
    MirrorTaskManager mirrorTaskManager(0, &globalMirrorTasks, 0);
    // 初始化TaskParam
    TaskParam taskParam
        = {.taskType = TaskParamType::TASK_REDUCE_INLINE,
           .beginTime = 0,
           .endTime = 0,
           .taskPara = {.Notify = {.notifyID = 123, .value = 456}}};
    // 初始化dfxOpInfo
    std::shared_ptr<DfxOpInfo> dfxOpInfo = std::make_shared<DfxOpInfo>();
    CollOperator op;
    op.opType = OpType::ALLREDUCE;
    op.staticAddr = false;
    dfxOpInfo->op_ = op;
    CommunicatorImpl* comm = new CommunicatorImpl;
    dfxOpInfo->comm_ = comm;
    mirrorTaskManager.SetCurrDfxOpInfo(dfxOpInfo);
    auto taskInfo = std::make_unique<TaskInfo>(3, 0, 0, taskParam, dfxOpInfo);
    HCCLReportData hcclReportData;
    handler.GetHCCLReportData(*taskInfo, hcclReportData);
    delete comm;
}

TEST_F(ProfilingHandlerTest, GetHCCLReportData2_test)
{
    ProfilingHandler& handler = Hccl::ProfilingHandler::GetInstance();
    bool cachedReq = true;
    GlobalMirrorTasks& globalMirrorTasks = GlobalMirrorTasks::Instance();
    MirrorTaskManager mirrorTaskManager(0, &globalMirrorTasks, 0);
    // 初始化TaskParam
    TaskParam taskParam
        = {.taskType = TaskParamType::TASK_NOTIFY_RECORD,
           .beginTime = 0,
           .endTime = 0,
           .taskPara = {.Notify = {.notifyID = 123, .value = 456}}};
    // 初始化dfxOpInfo
    std::shared_ptr<DfxOpInfo> dfxOpInfo = std::make_shared<DfxOpInfo>();
    CollOperator op;
    op.opType = OpType::ALLREDUCE;
    op.staticAddr = false;
    dfxOpInfo->op_ = op;
    CommunicatorImpl* comm = new CommunicatorImpl;
    dfxOpInfo->comm_ = comm;
    mirrorTaskManager.SetCurrDfxOpInfo(dfxOpInfo);
    auto taskInfo = std::make_unique<TaskInfo>(3, 0, 0, taskParam, dfxOpInfo);
    HCCLReportData hcclReportData;
    handler.GetHCCLReportData(*taskInfo, hcclReportData);
    delete comm;
}

TEST_F(ProfilingHandlerTest, GetHCCLReportData3_test)
{
    ProfilingHandler& handler = Hccl::ProfilingHandler::GetInstance();
    bool cachedReq = true;
    GlobalMirrorTasks& globalMirrorTasks = GlobalMirrorTasks::Instance();
    MirrorTaskManager mirrorTaskManager(0, &globalMirrorTasks, 0);
    // 初始化TaskParam
    TaskParam taskParam
        = {.taskType = TaskParamType::TASK_CCU,
           .beginTime = 0,
           .endTime = 0,
           .taskPara = {.Notify = {.notifyID = 123, .value = 456}}};
    std::shared_ptr<std::vector<CcuProfilingInfo>> ccuDetailInfo = std::make_shared<std::vector<CcuProfilingInfo>>();
    for (int i = 0; i < 3; ++i) {
        CcuProfilingInfo info;
        info.name = "StubTask" + std::to_string(i);
        info.type = i % 2; // 循环使用不同的类型
        info.dieId = i;
        info.missionId = i + 1;
        info.instrId = i + 2;
        info.reduceOpType = i + 3;
        info.inputDataType = i + 4;
        info.outputDataType = i + 5;
        info.dataSize = (i + 1) * 1024;
        info.ckeId = i + 6;
        info.mask = i + 7;
        for (int j = 0; j < CCU_MAX_CHANNEL_NUM; ++j) {
            info.channelId[j] = j;
            info.remoteRankId[j] = j + 1;
        }
        ccuDetailInfo->push_back(info);
    }
    taskParam.ccuDetailInfo = std::move(ccuDetailInfo);
    // 初始化dfxOpInfo
    std::shared_ptr<DfxOpInfo> dfxOpInfo = std::make_shared<DfxOpInfo>();
    CollOperator op;
    op.opType = OpType::ALLREDUCE;
    op.staticAddr = false;
    dfxOpInfo->op_ = op;
    CommunicatorImpl* comm = new CommunicatorImpl;
    dfxOpInfo->comm_ = comm;
    mirrorTaskManager.SetCurrDfxOpInfo(dfxOpInfo);
    auto taskInfo = std::make_unique<TaskInfo>(3, 0, 0, taskParam, dfxOpInfo);
    HCCLReportData hcclReportData;
    handler.GetHCCLReportData(*taskInfo, hcclReportData);
    delete comm;
}

TEST_F(ProfilingHandlerTest, GetHCCLReportData4_test)
{
    ProfilingHandler& handler = Hccl::ProfilingHandler::GetInstance();
    bool cachedReq = true;
    GlobalMirrorTasks& globalMirrorTasks = GlobalMirrorTasks::Instance();
    MirrorTaskManager mirrorTaskManager(0, &globalMirrorTasks, 0);
    // 初始化TaskParam
    TaskParam taskParam
        = {.taskType = TaskParamType::TASK_CCU,
           .beginTime = 0,
           .endTime = 0,
           .taskPara = {.Notify = {.notifyID = 123, .value = 456}}};

    std::shared_ptr<std::vector<CcuProfilingInfo>> ccuDetailInfo = std::make_shared<std::vector<CcuProfilingInfo>>();
    for (int i = 0; i < 3; ++i) {
        CcuProfilingInfo info;
        info.name = "StubTask" + std::to_string(i);
        info.type = i % 2; // 循环使用不同的类型
        info.dieId = i;
        info.missionId = i + 1;
        info.instrId = i + 2;
        info.reduceOpType = i + 3;
        info.inputDataType = i + 4;
        info.outputDataType = i + 5;
        info.dataSize = (i + 1) * 1024;
        info.ckeId = i + 6;
        info.mask = i + 7;
        for (int j = 0; j < CCU_MAX_CHANNEL_NUM; ++j) {
            info.channelId[j] = j;
            info.remoteRankId[j] = j + 1;
        }
        ccuDetailInfo->push_back(info);
    }
    taskParam.ccuDetailInfo = std::move(ccuDetailInfo);

    // 初始化dfxOpInfo
    std::shared_ptr<DfxOpInfo> dfxOpInfo = std::make_shared<DfxOpInfo>();
    CollOperator op;
    op.opType = OpType::ALLREDUCE;
    op.staticAddr = false;
    dfxOpInfo->op_ = op;
    CommunicatorImpl* comm = new CommunicatorImpl;
    dfxOpInfo->comm_ = comm;
    mirrorTaskManager.SetCurrDfxOpInfo(dfxOpInfo);
    auto taskInfo = std::make_unique<TaskInfo>(3, 0, 0, taskParam, dfxOpInfo);
    CcuProfilingInfo info;
    handler.GetCcuGroupInfo(*taskInfo, info);
    delete comm;
}

// 测试 GetHCCLReportData - TASK_DPU_INLINE_WRITE 类型
TEST_F(ProfilingHandlerTest, GetHCCLReportData_DpuInlineWrite_test)
{
    ProfilingHandler& handler = Hccl::ProfilingHandler::GetInstance();
    GlobalMirrorTasks& globalMirrorTasks = GlobalMirrorTasks::Instance();
    MirrorTaskManager mirrorTaskManager(0, &globalMirrorTasks, 0);
    // 初始化TaskParam - TASK_DPU_INLINE_WRITE 使用 DMA 参数
    TaskParam taskParam
        = {.taskType = TaskParamType::TASK_DPU_INLINE_WRITE,
           .beginTime = 100,
           .endTime = 200,
           .aicpuTaskId = 12345,
           .npuDevId = 0,
           .taskPara
           = {.DMA
              = {.src = (void*)0x1000,
                 .dst = (void*)0x2000,
                 .size = 1024,
                 .notifyID = 1,
                 .linkType = Hccl::DfxLinkType::PCIE}}};
    // 初始化dfxOpInfo
    std::shared_ptr<DfxOpInfo> dfxOpInfo = std::make_shared<DfxOpInfo>();
    CollOperator op;
    op.opType = OpType::ALLREDUCE;
    op.staticAddr = false;
    dfxOpInfo->op_ = op;
    CommunicatorImpl* comm = new CommunicatorImpl;
    dfxOpInfo->comm_ = comm;
    mirrorTaskManager.SetCurrDfxOpInfo(dfxOpInfo);
    auto taskInfo = std::make_unique<TaskInfo>(3, 0, 0, taskParam, dfxOpInfo);
    HCCLReportData hcclReportData;
    handler.GetHCCLReportData(*taskInfo, hcclReportData);
    delete comm;
}

// 测试 GetHCCLReportData - TASK_DPU_WRITE_WITH_NOTIFY 类型
TEST_F(ProfilingHandlerTest, GetHCCLReportData_DpuWriteWithNotify_test)
{
    ProfilingHandler& handler = Hccl::ProfilingHandler::GetInstance();
    GlobalMirrorTasks& globalMirrorTasks = GlobalMirrorTasks::Instance();
    MirrorTaskManager mirrorTaskManager(0, &globalMirrorTasks, 0);
    // 初始化TaskParam - TASK_DPU_WRITE_WITH_NOTIFY 使用 DMA 参数
    TaskParam taskParam
        = {.taskType = TaskParamType::TASK_DPU_WRITE_WITH_NOTIFY,
           .beginTime = 100,
           .endTime = 200,
           .aicpuTaskId = 12346,
           .npuDevId = 1,
           .taskPara
           = {.DMA
              = {.src = (void*)0x3000,
                 .dst = (void*)0x4000,
                 .size = 2048,
                 .notifyID = 2,
                 .linkType = Hccl::DfxLinkType::ROCE}}};
    // 初始化dfxOpInfo
    std::shared_ptr<DfxOpInfo> dfxOpInfo = std::make_shared<DfxOpInfo>();
    CollOperator op;
    op.opType = OpType::ALLREDUCE;
    op.staticAddr = false;
    dfxOpInfo->op_ = op;
    CommunicatorImpl* comm = new CommunicatorImpl;
    dfxOpInfo->comm_ = comm;
    mirrorTaskManager.SetCurrDfxOpInfo(dfxOpInfo);
    auto taskInfo = std::make_unique<TaskInfo>(4, 1, 0, taskParam, dfxOpInfo);
    HCCLReportData hcclReportData;
    handler.GetHCCLReportData(*taskInfo, hcclReportData);
    delete comm;
}

// 测试 GetHCCLReportData - TASK_DPU_NOTIFY_WAIT 类型
TEST_F(ProfilingHandlerTest, GetHCCLReportData_DpuNotifyWait_test)
{
    ProfilingHandler& handler = Hccl::ProfilingHandler::GetInstance();
    GlobalMirrorTasks& globalMirrorTasks = GlobalMirrorTasks::Instance();
    MirrorTaskManager mirrorTaskManager(0, &globalMirrorTasks, 0);
    // 初始化TaskParam - TASK_DPU_NOTIFY_WAIT 使用 Notify 参数
    TaskParam taskParam
        = {.taskType = TaskParamType::TASK_DPU_NOTIFY_WAIT,
           .beginTime = 100,
           .endTime = 200,
           .aicpuTaskId = 12347,
           .npuDevId = 2,
           .taskPara = {.Notify = {.notifyID = 3, .value = 456}}};
    // 初始化dfxOpInfo
    std::shared_ptr<DfxOpInfo> dfxOpInfo = std::make_shared<DfxOpInfo>();
    CollOperator op;
    op.opType = OpType::ALLREDUCE;
    op.staticAddr = false;
    dfxOpInfo->op_ = op;
    CommunicatorImpl* comm = new CommunicatorImpl;
    dfxOpInfo->comm_ = comm;
    mirrorTaskManager.SetCurrDfxOpInfo(dfxOpInfo);
    auto taskInfo = std::make_unique<TaskInfo>(5, 2, 0, taskParam, dfxOpInfo);
    HCCLReportData hcclReportData;
    handler.GetHCCLReportData(*taskInfo, hcclReportData);
    delete comm;
}

// 测试 GetHCCLReportData - TASK_DPU_CHANNEL_FENCE 类型
TEST_F(ProfilingHandlerTest, GetHCCLReportData_DpuChannelFence_test)
{
    ProfilingHandler& handler = Hccl::ProfilingHandler::GetInstance();
    GlobalMirrorTasks& globalMirrorTasks = GlobalMirrorTasks::Instance();
    MirrorTaskManager mirrorTaskManager(0, &globalMirrorTasks, 0);
    // 初始化TaskParam - TASK_DPU_CHANNEL_FENCE 使用 Notify 参数
    TaskParam taskParam
        = {.taskType = TaskParamType::TASK_DPU_CHANNEL_FENCE,
           .beginTime = 100,
           .endTime = 200,
           .aicpuTaskId = 12348,
           .npuDevId = 3,
           .taskPara = {.Notify = {.notifyID = 4, .value = 789}}};
    // 初始化dfxOpInfo
    std::shared_ptr<DfxOpInfo> dfxOpInfo = std::make_shared<DfxOpInfo>();
    CollOperator op;
    op.opType = OpType::ALLREDUCE;
    op.staticAddr = false;
    dfxOpInfo->op_ = op;
    CommunicatorImpl* comm = new CommunicatorImpl;
    dfxOpInfo->comm_ = comm;
    mirrorTaskManager.SetCurrDfxOpInfo(dfxOpInfo);
    auto taskInfo = std::make_unique<TaskInfo>(6, 3, 0, taskParam, dfxOpInfo);
    HCCLReportData hcclReportData;
    handler.GetHCCLReportData(*taskInfo, hcclReportData);
    delete comm;
}

TEST_F(ProfilingHandlerTest, GetCcuWaitSignalInfo_test)
{
    ProfilingHandler& handler = Hccl::ProfilingHandler::GetInstance();
    bool cachedReq = true;
    GlobalMirrorTasks& globalMirrorTasks = GlobalMirrorTasks::Instance();
    MirrorTaskManager mirrorTaskManager(0, &globalMirrorTasks, 0);
    // 初始化TaskParam
    TaskParam taskParam
        = {.taskType = TaskParamType::TASK_CCU,
           .beginTime = 0,
           .endTime = 0,
           .taskPara = {.Notify = {.notifyID = 123, .value = 456}}};

    std::shared_ptr<std::vector<CcuProfilingInfo>> ccuDetailInfo = std::make_shared<std::vector<CcuProfilingInfo>>();
    for (int i = 0; i < 3; ++i) {
        CcuProfilingInfo info;
        info.name = "StubTask" + std::to_string(i);
        info.type = i % 2; // 循环使用不同的类型
        info.dieId = i;
        info.missionId = i + 1;
        info.instrId = i + 2;
        info.reduceOpType = i + 3;
        info.inputDataType = i + 4;
        info.outputDataType = i + 5;
        info.dataSize = (i + 1) * 1024;
        info.ckeId = i + 6;
        info.mask = i + 7;
        for (int j = 0; j < CCU_MAX_CHANNEL_NUM; ++j) {
            info.channelId[j] = j;
            info.remoteRankId[j] = j + 1;
        }
        ccuDetailInfo->push_back(info);
    }
    taskParam.ccuDetailInfo = std::move(ccuDetailInfo);

    // 初始化dfxOpInfo
    std::shared_ptr<DfxOpInfo> dfxOpInfo = std::make_shared<DfxOpInfo>();
    CollOperator op;
    op.opType = OpType::ALLREDUCE;
    op.staticAddr = false;
    dfxOpInfo->op_ = op;
    CommunicatorImpl* comm = new CommunicatorImpl;
    dfxOpInfo->comm_ = comm;
    mirrorTaskManager.SetCurrDfxOpInfo(dfxOpInfo);
    auto taskInfo = std::make_unique<TaskInfo>(3, 0, 0, taskParam, dfxOpInfo);
    CcuProfilingInfo info;
    handler.GetCcuWaitSignalInfo(*taskInfo, info);
    delete comm;
}

TEST_F(ProfilingHandlerTest, ReportAclApi_test)
{
    ProfilingHandler& handler = Hccl::ProfilingHandler::GetInstance();
    uint32_t cmdType = 0;
    uint64_t beginTime = 0;
    uint64_t endTime = 1;
    uint64_t cmdItemId = 0;
    uint32_t threadId = 0;
    handler.ReportAclApi(cmdType, beginTime, endTime, cmdItemId, threadId, false);
}

TEST_F(ProfilingHandlerTest, ReportAclApi_CachedReq_test)
{
    ProfilingHandler& handler = Hccl::ProfilingHandler::GetInstance();
    uint32_t cmdType = 0;
    uint64_t beginTime = 0;
    uint64_t endTime = 1;
    uint64_t cmdItemId = 0;
    uint32_t threadId = 0;
    bool cachedReq = true;
    size_t beforeSize = handler.cachedAclApiInfo_.size();
    handler.ReportAclApi(cmdType, beginTime, endTime, cmdItemId, threadId, cachedReq);
    EXPECT_EQ(handler.cachedAclApiInfo_.size(), beforeSize + 1);
}

TEST_F(ProfilingHandlerTest, ReportNodeApi_test)
{
    ProfilingHandler& handler = Hccl::ProfilingHandler::GetInstance();
    uint64_t beginTime = 0;
    uint64_t endTime = 1;
    uint64_t cmdItemId = 0;
    uint32_t threadId = 0;
    handler.enableHostApi_ = true;
    handler.ReportNodeApi(beginTime, endTime, cmdItemId, threadId, false);
}

TEST_F(ProfilingHandlerTest, ReportNodeBasicInfo_test)
{
    ProfilingHandler& handler = Hccl::ProfilingHandler::GetInstance();
    uint64_t timeStamp = 0;
    uint64_t cmdItemId = 0;
    uint32_t threadId = 0;
    handler.enableHcclL1_ = true;
    handler.ReportNodeBasicInfo(timeStamp, cmdItemId, threadId, false);
}

TEST_F(ProfilingHandlerTest, ReportHcclOpInfo_test)
{
    ProfilingHandler& handler = Hccl::ProfilingHandler::GetInstance();
    uint64_t timeStamp = 0;
    uint32_t threadId = 0;
    // 初始化dfxOpInfo
    std::shared_ptr<DfxOpInfo> dfxOpInfo = std::make_shared<DfxOpInfo>();
    CollOperator op;
    op.opTag = "StubTag";
    op.opType = OpType::ALLREDUCE;
    op.staticAddr = false;
    CommunicatorImpl* comm = new CommunicatorImpl;
    comm->rankSize = 2;
    dfxOpInfo->comm_ = comm;
    dfxOpInfo->op_ = op;
    handler.enableHcclL0_ = true;
    u32 ranksize = comm->GetRankSize();
    handler.ReportHcclOpInfo(timeStamp, *dfxOpInfo, threadId, false);
    delete comm;
}

TEST_F(ProfilingHandlerTest, ReportHcclOpInfo_alltoallv_test)
{
    ProfilingHandler& handler = Hccl::ProfilingHandler::GetInstance();
    uint64_t timeStamp = 0;
    uint32_t threadId = 0;
    // 初始化dfxOpInfo
    std::shared_ptr<DfxOpInfo> dfxOpInfo = std::make_shared<DfxOpInfo>();
    CollOperator op;
    op.opTag = "StubTag";
    op.opType = OpType::ALLTOALLV;
    op.staticAddr = false;
    u64 sendCounts[2] = {1, 2};
    op.all2AllVDataDes.sendCounts = sendCounts;
    CommunicatorImpl* comm = new CommunicatorImpl;
    comm->rankSize = 2;
    dfxOpInfo->comm_ = comm;
    dfxOpInfo->op_ = op;
    handler.enableHcclL0_ = true;
    u32 ranksize = comm->GetRankSize();
    handler.ReportHcclOpInfo(timeStamp, *dfxOpInfo, threadId, false);
    delete comm;
}

TEST_F(ProfilingHandlerTest, StartSubscribe_test)
{
    ProfilingHandler& handler = Hccl::ProfilingHandler::GetInstance();
    uint64_t profconfig = 0;
    handler.StartSubscribe(profconfig);
    profconfig = PROF_ACL_API_MASK;
    handler.StartSubscribe(profconfig);
    profconfig = PROF_TASK_TIME_MASK;
    handler.StartSubscribe(profconfig);
    profconfig = PROF_TASK_TIME_L1_MASK;
    handler.StartSubscribe(profconfig);
}

// 跑完后看是否还可以继续添加接口调用
TEST_F(ProfilingHandlerTest, GetInitCacheData_test)
{
    ProfilingHandler& handler = Hccl::ProfilingHandler::GetInstance();
    uint64_t profconfig = 0;
    handler.StartSubscribe(profconfig);
    handler.StartHostApiSubscribe();
    handler.StartHostHcclOpSubscribe();
    handler.StartTaskApiSubscribe();
    handler.StartAdditionInfoSubscribe();
    handler.StartCcuSubscribe();
    handler.StopSubscribe();
}

TEST_F(ProfilingHandlerTest, GetProfState_test)
{
    ProfilingHandler& handler = Hccl::ProfilingHandler::GetInstance();
    EXPECT_EQ(false, handler.GetHostApiState());
    EXPECT_EQ(false, handler.GetHcclNodeState());
    EXPECT_EQ(false, handler.GetHcclL0State());
    EXPECT_EQ(false, handler.GetHcclL1State());
}

TEST_F(ProfilingHandlerTest, Ut_ReportCcuInfo_When_ReportAllType)
{
    MOCKER_CPP(&Hccl::ProfilingHandler::GetCcuTaskInfo).stubs().will(ignoreReturnValue());
    MOCKER_CPP(&Hccl::ProfilingHandler::GetCcuWaitSignalInfo).stubs().will(ignoreReturnValue());
    MOCKER_CPP(&Hccl::ProfilingHandler::GetCcuGroupInfo).stubs().will(ignoreReturnValue());
    ProfilingHandler& handler = Hccl::ProfilingHandler::GetInstance();
    handler.enableHcclL1_ = true;
    std::shared_ptr<std::vector<CcuProfilingInfo>> ccuDetailInfo = std::make_shared<std::vector<CcuProfilingInfo>>();
    CcuProfilingInfo info0{};
    CcuProfilingInfo info1{};
    CcuProfilingInfo infoCcu{};
    info0.type = 0;
    info1.type = 1;
    infoCcu.type = 2;
    ccuDetailInfo->push_back(info0);
    ccuDetailInfo->push_back(info1);
    ccuDetailInfo->push_back(infoCcu);
    TaskParam fakeTaskParam{};
    TaskInfo fakeTaskInfo(0, 0, 0, fakeTaskParam, nullptr, true);
    fakeTaskInfo.taskParam_.ccuDetailInfo = ccuDetailInfo;
    handler.ReportCcuInfo(fakeTaskInfo);
}

TEST_F(ProfilingHandlerTest, Ut_ReportHcclTaskDetails_When_DfxOpInfoNullptr_Expect_ReturnNormally)
{
    ProfilingHandler& handler = Hccl::ProfilingHandler::GetInstance();
    handler.enableHcclL1_ = true;
    TaskParam taskParam{};
    TaskInfo taskInfo(0, 0, 0, taskParam, nullptr);
    bool cachedReq = true;
    EXPECT_NO_THROW(handler.ReportHcclTaskDetails(taskInfo, cachedReq));
}

TEST_F(ProfilingHandlerTest, Ut_ReportHcclTaskDetails_When_CommNullptr_Expect_ReturnNormally)
{
    ProfilingHandler& handler = Hccl::ProfilingHandler::GetInstance();
    handler.enableHcclL1_ = true;
    std::shared_ptr<DfxOpInfo> dfxOpInfo = std::make_shared<DfxOpInfo>();
    dfxOpInfo->comm_ = nullptr;
    CollOperator op;
    op.opType = OpType::ALLREDUCE;
    op.staticAddr = false;
    dfxOpInfo->op_ = op;
    TaskParam taskParam{};
    TaskInfo taskInfo(0, 0, 0, taskParam, dfxOpInfo);
    bool cachedReq = true;
    EXPECT_NO_THROW(handler.ReportHcclTaskDetails(taskInfo, cachedReq));
}

TEST_F(ProfilingHandlerTest, Ut_GetHCCLReportData_When_DfxOpInfoNullptr_Expect_ReturnNormally)
{
    ProfilingHandler& handler = Hccl::ProfilingHandler::GetInstance();
    TaskParam taskParam{};
    TaskInfo taskInfo(0, 0, 0, taskParam, nullptr);
    HCCLReportData hcclReportData;
    EXPECT_NO_THROW(handler.GetHCCLReportData(taskInfo, hcclReportData));
}

TEST_F(ProfilingHandlerTest, Ut_ReportCcuInfo_When_DfxOpInfoNullptr_Expect_ReturnNormally)
{
    ProfilingHandler& handler = Hccl::ProfilingHandler::GetInstance();
    handler.enableHcclL1_ = true;
    TaskParam taskParam{};
    TaskInfo taskInfo(0, 0, 0, taskParam, nullptr);
    EXPECT_NO_THROW(handler.ReportCcuInfo(taskInfo));
}

TEST_F(ProfilingHandlerTest, Ut_ReportHcclMC2CommInfoLog_When_Normal_Expect_Success)
{
    ProfilingHandler& handler = Hccl::ProfilingHandler::GetInstance();
    u32 kfcStreamId = 0;
    std::vector<u32> aicpuStreamsId = {1, 2, 3};
    std::string id = "test_comm_group";
    RankId myRank = 0;
    u32 rankSize = 4;
    RankId rankInParentComm = 0;
    EXPECT_NO_THROW(
        handler.ReportHcclMC2CommInfoLog(kfcStreamId, aicpuStreamsId, id, myRank, rankSize, rankInParentComm));
}

TEST_F(ProfilingHandlerTest, Ut_ReportHcclTaskDetailsBatch_When_TaskInfosEmpty_Expect_ReturnNormally)
{
    ProfilingHandler& handler = Hccl::ProfilingHandler::GetInstance();
    std::vector<TaskInfo*> taskInfos;
    bool cachedReq = true;
    EXPECT_NO_THROW(handler.ReportHcclTaskDetailsBatch(taskInfos, cachedReq));
}

TEST_F(ProfilingHandlerTest, Ut_ReportHcclTaskDetailsBatch_When_DfxOpInfoNullptr_Expect_ReturnNormally)
{
    ProfilingHandler& handler = Hccl::ProfilingHandler::GetInstance();
    handler.enableHcclL1_ = true;
    TaskParam taskParam{};
    auto taskInfo = std::make_unique<TaskInfo>(0, 0, 0, taskParam, nullptr);
    std::vector<TaskInfo*> taskInfos{taskInfo.get()};
    bool cachedReq = true;
    EXPECT_NO_THROW(handler.ReportHcclTaskDetailsBatch(taskInfos, cachedReq));
}

TEST_F(ProfilingHandlerTest, Ut_ReportHcclTaskDetailsBatch_When_CommNullptr_Expect_ReturnNormally)
{
    ProfilingHandler& handler = Hccl::ProfilingHandler::GetInstance();
    handler.enableHcclL1_ = true;
    std::shared_ptr<DfxOpInfo> dfxOpInfo = std::make_shared<DfxOpInfo>();
    dfxOpInfo->comm_ = nullptr;
    CollOperator op;
    op.opType = OpType::ALLREDUCE;
    op.staticAddr = false;
    dfxOpInfo->op_ = op;
    TaskParam taskParam{};
    auto taskInfo = std::make_unique<TaskInfo>(0, 0, 0, taskParam, dfxOpInfo);
    std::vector<TaskInfo*> taskInfos{taskInfo.get()};
    bool cachedReq = true;
    EXPECT_NO_THROW(handler.ReportHcclTaskDetailsBatch(taskInfos, cachedReq));
}

TEST_F(ProfilingHandlerTest, Ut_ReportHcclTaskDetailsBatch_When_L1DisabledAndNotCached_Expect_ReturnEarly)
{
    ProfilingHandler& handler = Hccl::ProfilingHandler::GetInstance();
    handler.enableHcclL1_ = false;
    std::shared_ptr<DfxOpInfo> dfxOpInfo = std::make_shared<DfxOpInfo>();
    CommunicatorImpl* comm = new CommunicatorImpl;
    dfxOpInfo->comm_ = comm;
    CollOperator op;
    op.opType = OpType::ALLREDUCE;
    op.staticAddr = false;
    dfxOpInfo->op_ = op;
    TaskParam taskParam{};
    auto taskInfo = std::make_unique<TaskInfo>(0, 0, 0, taskParam, dfxOpInfo);
    std::vector<TaskInfo*> taskInfos{taskInfo.get()};
    bool cachedReq = false;
    EXPECT_NO_THROW(handler.ReportHcclTaskDetailsBatch(taskInfos, cachedReq));
    delete comm;
}

TEST_F(ProfilingHandlerTest, Ut_ReportHcclTaskDetailsBatch_When_CachedReq_Expect_CacheTaskInfos)
{
    ProfilingHandler& handler = Hccl::ProfilingHandler::GetInstance();
    handler.enableHcclL1_ = false;
    std::shared_ptr<DfxOpInfo> dfxOpInfo = std::make_shared<DfxOpInfo>();
    CommunicatorImpl* comm = new CommunicatorImpl;
    dfxOpInfo->comm_ = comm;
    CollOperator op;
    op.opType = OpType::ALLREDUCE;
    op.staticAddr = false;
    dfxOpInfo->op_ = op;
    TaskParam taskParam{};
    auto taskInfo = std::make_unique<TaskInfo>(0, 0, 0, taskParam, dfxOpInfo);
    std::vector<TaskInfo*> taskInfos{taskInfo.get()};
    bool cachedReq = true;
    size_t beforeSize = handler.cacheTaskInfos_.size();
    EXPECT_NO_THROW(handler.ReportHcclTaskDetailsBatch(taskInfos, cachedReq));
    EXPECT_EQ(handler.cacheTaskInfos_.size(), beforeSize + taskInfos.size());
    delete comm;
}

TEST_F(ProfilingHandlerTest, Ut_ReportHcclTaskDetailsBatch_When_L1EnabledAndCached_Expect_ReportNormally)
{
    MOCKER_CPP(&Hccl::ProfilingHandler::CallAdditionInfo).stubs().will(ignoreReturnValue());
    ProfilingHandler& handler = Hccl::ProfilingHandler::GetInstance();
    handler.enableHcclL1_ = true;
    std::shared_ptr<DfxOpInfo> dfxOpInfo = std::make_shared<DfxOpInfo>();
    CommunicatorImpl* comm = new CommunicatorImpl;
    dfxOpInfo->comm_ = comm;
    CollOperator op;
    op.opType = OpType::ALLREDUCE;
    op.staticAddr = false;
    dfxOpInfo->op_ = op;
    TaskParam taskParam
        = {.taskType = TaskParamType::TASK_NOTIFY_RECORD,
           .beginTime = 0,
           .endTime = 0,
           .taskPara = {.Notify = {.notifyID = 123, .value = 456}}};
    auto taskInfo1 = std::make_unique<TaskInfo>(1, 0, 0, taskParam, dfxOpInfo);
    auto taskInfo2 = std::make_unique<TaskInfo>(2, 1, 0, taskParam, dfxOpInfo);
    std::vector<TaskInfo*> taskInfos{taskInfo1.get(), taskInfo2.get()};
    bool cachedReq = true;
    EXPECT_NO_THROW(handler.ReportHcclTaskDetailsBatch(taskInfos, cachedReq));
    delete comm;
}

// 新增 DPU 任务类型：taskType 映射，以及 FillTaskAdditionInfo 的 DPU / HCCL 两条填充分支
TEST_F(ProfilingHandlerTest, Ut_FillTaskAdditionInfo_When_TaskTypeGroup_Expect_FieldsFilled)
{
    ProfilingHandler& handler = Hccl::ProfilingHandler::GetInstance();
    GlobalMirrorTasks& globalMirrorTasks = GlobalMirrorTasks::Instance();
    MirrorTaskManager mirrorTaskManager(0, &globalMirrorTasks, 0);
    std::shared_ptr<DfxOpInfo> dfxOpInfo = std::make_shared<DfxOpInfo>();
    CollOperator op;
    op.opType = OpType::ALLREDUCE;
    op.staticAddr = false;
    dfxOpInfo->op_ = op;
    CommunicatorImpl* comm = new CommunicatorImpl;
    comm->rankSize = 2;
    dfxOpInfo->comm_ = comm;
    mirrorTaskManager.SetCurrDfxOpInfo(dfxOpInfo);
    MsprofAdditionalInfo additionInfo{};

    // 场景1：新增 DPU 类型（含 DPU_W / WRN / 线程级 notify）落 DPU track，其余落 HCCL track
    EXPECT_EQ(
        handler.GetTaskTypeValue(TaskParamType::TASK_DPU_WRITE),
        static_cast<uint32_t>(ProfTaskType::TASK_DPU_HCCL_INFO));
    EXPECT_EQ(
        handler.GetTaskTypeValue(TaskParamType::TASK_DPU_WRITE_REDUCE_WITH_NOTIFY),
        static_cast<uint32_t>(ProfTaskType::TASK_DPU_HCCL_INFO));
    EXPECT_EQ(
        handler.GetTaskTypeValue(TaskParamType::TASK_DPU_THREAD_NOTIFY_RECORD),
        static_cast<uint32_t>(ProfTaskType::TASK_DPU_HCCL_INFO));
    EXPECT_EQ(
        handler.GetTaskTypeValue(TaskParamType::TASK_DPU_THREAD_NOTIFY_WAIT),
        static_cast<uint32_t>(ProfTaskType::TASK_DPU_HCCL_INFO));
    EXPECT_EQ(handler.GetTaskTypeValue(TaskParamType::TASK_SDMA), static_cast<uint32_t>(ProfTaskType::TASK_HCCL_INFO));

    // 场景2：DPU 写取 DMA 段
    TaskParam dmaParam = {};
    dmaParam.taskType = TaskParamType::TASK_DPU_WRITE;
    dmaParam.beginTime = 100;
    dmaParam.endTime = 200;
    dmaParam.aicpuTaskId = 11;
    dmaParam.npuDevId = 2;
    dmaParam.taskPara.DMA.src = (void*)0x1000;
    dmaParam.taskPara.DMA.dst = (void*)0x2000;
    dmaParam.taskPara.DMA.size = 64;
    dmaParam.taskPara.DMA.notifyID = 5;
    dmaParam.taskPara.DMA.linkType = Hccl::DfxLinkType::PCIE;
    auto dmaTask = std::make_unique<TaskInfo>(7, 0, 0, dmaParam, dfxOpInfo);
    handler.FillTaskAdditionInfo(*dmaTask, additionInfo);
    EXPECT_EQ(additionInfo.type, static_cast<uint32_t>(ProfTaskType::TASK_DPU_HCCL_INFO));
    auto* dpuInfo = reinterpret_cast<MsprofDpuHcclTrack*>(additionInfo.data);
    EXPECT_EQ(dpuInfo->srcAddr, 0x1000ULL);
    EXPECT_EQ(dpuInfo->dstAddr, 0x2000ULL);
    EXPECT_EQ(dpuInfo->dataSize, 64U);
    EXPECT_EQ(dpuInfo->notifyID, 5U);

    // 场景3：DPU 写归约取 Reduce 段，linkType 不能取 DMA 段
    TaskParam reduceParam = {};
    reduceParam.taskType = TaskParamType::TASK_DPU_WRITE_REDUCE_WITH_NOTIFY;
    reduceParam.beginTime = 100;
    reduceParam.endTime = 200;
    reduceParam.aicpuTaskId = 12;
    reduceParam.npuDevId = 3;
    reduceParam.taskPara.Reduce.src = (void*)0x3000;
    reduceParam.taskPara.Reduce.dst = (void*)0x4000;
    reduceParam.taskPara.Reduce.size = 128;
    reduceParam.taskPara.Reduce.notifyID = 6;
    reduceParam.taskPara.Reduce.linkType = Hccl::DfxLinkType::HCCS;
    auto reduceTask = std::make_unique<TaskInfo>(8, 0, 0, reduceParam, dfxOpInfo);
    MsprofAdditionalInfo reduceAdditionInfo{};
    reduceAdditionInfo.timeStamp = 100;
    handler.FillTaskAdditionInfo(*reduceTask, reduceAdditionInfo);
    EXPECT_EQ(reduceAdditionInfo.type, static_cast<uint32_t>(ProfTaskType::TASK_DPU_HCCL_INFO));
    dpuInfo = reinterpret_cast<MsprofDpuHcclTrack*>(reduceAdditionInfo.data);
    EXPECT_EQ(dpuInfo->srcAddr, 0x3000ULL);
    EXPECT_EQ(dpuInfo->dstAddr, 0x4000ULL);
    EXPECT_EQ(dpuInfo->dataSize, 128U);
    EXPECT_EQ(dpuInfo->notifyID, 6U);

    // 场景4：线程级 notify record / wait
    TaskParam notifyParam = {};
    notifyParam.taskType = TaskParamType::TASK_DPU_THREAD_NOTIFY_RECORD;
    notifyParam.aicpuTaskId = 13;
    notifyParam.taskPara.Notify.notifyID = 77;
    notifyParam.taskPara.Notify.value = 1;
    auto recordTask = std::make_unique<TaskInfo>(9, 0, 0, notifyParam, dfxOpInfo);
    MsprofAdditionalInfo notifyAdditionInfo{};
    handler.FillTaskAdditionInfo(*recordTask, notifyAdditionInfo);
    EXPECT_EQ(notifyAdditionInfo.type, static_cast<uint32_t>(ProfTaskType::TASK_DPU_HCCL_INFO));
    notifyParam.taskType = TaskParamType::TASK_DPU_THREAD_NOTIFY_WAIT;
    auto waitTask = std::make_unique<TaskInfo>(10, 0, 0, notifyParam, dfxOpInfo);
    MsprofAdditionalInfo waitAdditionInfo{};
    handler.FillTaskAdditionInfo(*waitTask, waitAdditionInfo);
    EXPECT_EQ(waitAdditionInfo.type, static_cast<uint32_t>(ProfTaskType::TASK_DPU_HCCL_INFO));

    // 场景5：非 DPU 任务走 TASK_HCCL_INFO
    TaskParam sdmaParam = {};
    sdmaParam.taskType = TaskParamType::TASK_SDMA;
    sdmaParam.beginTime = 100;
    sdmaParam.endTime = 200;
    sdmaParam.aicpuTaskId = 2;
    sdmaParam.npuDevId = 1;
    sdmaParam.taskPara.DMA.src = (void*)0x111;
    sdmaParam.taskPara.DMA.dst = (void*)0x222;
    sdmaParam.taskPara.DMA.size = 32;
    sdmaParam.taskPara.DMA.notifyID = 4;
    TaskInfo sdmaTask(1, 0, 0, sdmaParam, dfxOpInfo);
    MsprofAdditionalInfo sdmaAdditionInfo{};
    handler.FillTaskAdditionInfo(sdmaTask, sdmaAdditionInfo);
    EXPECT_EQ(sdmaAdditionInfo.type, static_cast<uint32_t>(ProfTaskType::TASK_HCCL_INFO));
    auto* sdmaInfo = reinterpret_cast<MsprofHcclInfo*>(sdmaAdditionInfo.data);
    EXPECT_EQ(sdmaInfo->srcAddr, static_cast<u64>(0x111));
    EXPECT_EQ(sdmaInfo->dstAddr, static_cast<u64>(0x222));

    // 场景6：Reduce 任务同样落 TASK_HCCL_INFO
    TaskParam normalReduceParam = {};
    normalReduceParam.taskType = TaskParamType::TASK_REDUCE_TBE;
    normalReduceParam.beginTime = 100;
    normalReduceParam.endTime = 200;
    normalReduceParam.aicpuTaskId = 3;
    normalReduceParam.npuDevId = 1;
    normalReduceParam.taskPara.Reduce.src = (void*)0x333;
    normalReduceParam.taskPara.Reduce.dst = (void*)0x444;
    normalReduceParam.taskPara.Reduce.size = 48;
    normalReduceParam.taskPara.Reduce.notifyID = 6;
    TaskInfo normalReduceTask(2, 0, 0, normalReduceParam, dfxOpInfo);
    MsprofAdditionalInfo normalReduceAdditionInfo{};
    handler.FillTaskAdditionInfo(normalReduceTask, normalReduceAdditionInfo);
    EXPECT_EQ(normalReduceAdditionInfo.type, static_cast<uint32_t>(ProfTaskType::TASK_HCCL_INFO));
    auto* reduceInfo = reinterpret_cast<MsprofHcclInfo*>(normalReduceAdditionInfo.data);
    EXPECT_EQ(reduceInfo->srcAddr, static_cast<u64>(0x333));
    EXPECT_EQ(reduceInfo->dstAddr, static_cast<u64>(0x444));
    delete comm;
}

// GetHCCLReportData：DPU 写取 DMA 段，DPU 写归约取 Reduce 段（linkType 也取 Reduce 段）
TEST_F(ProfilingHandlerTest, Ut_GetHCCLReportData_When_DpuTasks_Expect_FieldsFilled)
{
    ProfilingHandler& handler = Hccl::ProfilingHandler::GetInstance();
    GlobalMirrorTasks& globalMirrorTasks = GlobalMirrorTasks::Instance();
    MirrorTaskManager mirrorTaskManager(0, &globalMirrorTasks, 0);
    std::shared_ptr<DfxOpInfo> dfxOpInfo = std::make_shared<DfxOpInfo>();
    CollOperator op;
    op.opType = OpType::ALLREDUCE;
    op.staticAddr = false;
    dfxOpInfo->op_ = op;
    CommunicatorImpl* comm = new CommunicatorImpl;
    comm->rankSize = 2;
    dfxOpInfo->comm_ = comm;
    mirrorTaskManager.SetCurrDfxOpInfo(dfxOpInfo);

    // 场景1：DPU 写取 DMA 段
    TaskParam dmaParam = {};
    dmaParam.taskType = TaskParamType::TASK_DPU_WRITE;
    dmaParam.beginTime = 100;
    dmaParam.endTime = 200;
    dmaParam.aicpuTaskId = 14;
    dmaParam.npuDevId = 4;
    dmaParam.taskPara.DMA.src = (void*)0x5000;
    dmaParam.taskPara.DMA.dst = (void*)0x6000;
    dmaParam.taskPara.DMA.size = 256;
    dmaParam.taskPara.DMA.notifyID = 8;
    dmaParam.taskPara.DMA.linkType = Hccl::DfxLinkType::ROCE;
    auto dmaTask = std::make_unique<TaskInfo>(11, 0, 0, dmaParam, dfxOpInfo);
    HCCLReportData hcclReportData{};
    handler.GetHCCLReportData(*dmaTask, hcclReportData);
    EXPECT_EQ(hcclReportData.dpuProfInfo.srcAddr, 0x5000ULL);
    EXPECT_EQ(hcclReportData.dpuProfInfo.dstAddr, 0x6000ULL);
    EXPECT_EQ(hcclReportData.dpuProfInfo.dataSize, 256U);
    EXPECT_EQ(hcclReportData.dpuProfInfo.notifyID, 8U);

    // 场景2：DPU 写归约取 Reduce 段，DMA 段在此类型下无意义
    TaskParam reduceParam = {};
    reduceParam.taskType = TaskParamType::TASK_DPU_WRITE_REDUCE_WITH_NOTIFY;
    reduceParam.beginTime = 100;
    reduceParam.endTime = 200;
    reduceParam.aicpuTaskId = 15;
    reduceParam.npuDevId = 5;
    reduceParam.taskPara.Reduce.src = (void*)0x7000;
    reduceParam.taskPara.Reduce.dst = (void*)0x8000;
    reduceParam.taskPara.Reduce.size = 512;
    reduceParam.taskPara.Reduce.notifyID = 9;
    reduceParam.taskPara.Reduce.linkType = Hccl::DfxLinkType::HCCS;
    auto reduceTask = std::make_unique<TaskInfo>(12, 0, 0, reduceParam, dfxOpInfo);
    HCCLReportData reduceReportData{};
    handler.GetHCCLReportData(*reduceTask, reduceReportData);
    EXPECT_EQ(reduceReportData.dpuProfInfo.srcAddr, 0x7000ULL);
    EXPECT_EQ(reduceReportData.dpuProfInfo.dstAddr, 0x8000ULL);
    EXPECT_EQ(reduceReportData.dpuProfInfo.dataSize, 512U);
    EXPECT_EQ(reduceReportData.dpuProfInfo.notifyID, 9U);
    EXPECT_EQ(reduceReportData.dpuProfInfo.linkType, static_cast<uint16_t>(Hccl::DfxLinkType::HCCS));
    delete comm;
}

TEST_F(ProfilingHandlerTest, Ut_ReportHcclOpInfo_When_AlgTypeValid_Expect_HashUsed)
{
    ProfilingHandler& handler = Hccl::ProfilingHandler::GetInstance();
    handler.cachedAlgTypeHashId_.store(0x11223344ULL);
    while (!handler.cacheHcclOpInfo_.empty()) {
        handler.cacheHcclOpInfo_.pop();
    }

    auto& dlProf = DlProfFunction::GetInstance();
    auto origStr2Id = dlProf.dlMsprofStr2Id;
    dlProf.dlMsprofStr2Id = [](const char*, uint32_t) -> uint64_t {
        return 0xAABBCCDDULL;
    };

    std::shared_ptr<DfxOpInfo> dfxOpInfo = std::make_shared<DfxOpInfo>();
    CollOperator op;
    op.opTag = "StubTag";
    op.opType = OpType::ALLREDUCE;
    op.staticAddr = false;
    CommunicatorImpl* comm = new CommunicatorImpl;
    comm->rankSize = 2;
    dfxOpInfo->comm_ = comm;
    dfxOpInfo->op_ = op;
    dfxOpInfo->algType_ = "InsAllReduceNHR";
    handler.enableHostApi_ = false;
    handler.ReportHcclOpInfo(0, *dfxOpInfo, 0, true);
    ASSERT_FALSE(handler.cacheHcclOpInfo_.empty());
    EXPECT_EQ(handler.cacheHcclOpInfo_.back().data.hcclopInfo.algType, 0xAABBCCDDULL);
    handler.cacheHcclOpInfo_.pop();

    // algType_ 为空：回落到 cachedAlgTypeHashId_
    dfxOpInfo->algType_.clear();
    handler.ReportHcclOpInfo(0, *dfxOpInfo, 0, true);
    ASSERT_FALSE(handler.cacheHcclOpInfo_.empty());
    EXPECT_EQ(handler.cacheHcclOpInfo_.back().data.hcclopInfo.algType, 0x11223344ULL);
    handler.cacheHcclOpInfo_.pop();
    dlProf.dlMsprofStr2Id = origStr2Id;
    delete comm;
}

TEST_F(ProfilingHandlerTest, Ut_Init_When_FlagReset_Expect_Initialized)
{
    ProfilingHandler& handler = Hccl::ProfilingHandler::GetInstance();
    handler.initializedFlag_ = false;
    EXPECT_EQ(handler.Init(), HCCL_SUCCESS);
    EXPECT_TRUE(handler.initializedFlag_);
}
