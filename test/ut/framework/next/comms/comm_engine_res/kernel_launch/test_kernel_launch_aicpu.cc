/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../../../hccl_api_base_test.h"
#include "hccl/hccl_launch.h"
#include "hccl_independent_common.h"
#include "op_retry_common_def.h"
#include "acl/acl_rt.h"
#include "hccl_group.h"
#include "hccl/hccl_diag.h"
#include "hccl/hccl_res_expt.h"
#include "hcomm_primitives.h"
#include <vector>
#include <memory>

#define private public
#include "group_schedule_mgr.h"
#undef private

extern HcclResult groupLaunchA5();
extern HcclResult CopyHcclDeviceSoToDevice(HcclComm comm, const HcclKernelFuncInfo* funcInfo);

class TestKernelLaunchAicpu : public BaseInit {
public:
    void SetUp() override
    {
        BaseInit::SetUp();
        SetHcclP2pTaskNums(0);
        GetHcclGroupCommList().clear();
    }
    void TearDown() override
    {
        BaseInit::TearDown();
        GlobalMockObject::verify();
        SetHcclP2pTaskNums(0);
        GetHcclGroupCommList().clear();
    }
};

static aclrtStream g_usrStream = reinterpret_cast<aclrtStream>(0x4000);
static uint32_t g_notifyNum = 2;
static aclrtFuncHandle g_mockFuncHandle = reinterpret_cast<aclrtFuncHandle>(0x7000);
static aclrtArgsHandle g_mockArgsHandle = reinterpret_cast<aclrtArgsHandle>(0x8000);
static aclrtParamHandle g_mockParamHandle = reinterpret_cast<aclrtParamHandle>(0x9000);

HcclResult MockGetUsrStream(aclrtStream& usrStream)
{
    usrStream = g_usrStream;
    return HCCL_SUCCESS;
}

HcclResult MockHcclGetNotifyNumInThread(HcclComm, ThreadHandle, CommEngine, uint32_t* notifyNum)
{
    *notifyNum = g_notifyNum;
    return HCCL_SUCCESS;
}

aclError MockAclrtBinaryGetFunction(const aclrtBinHandle, const char*, aclrtFuncHandle* funcHandle)
{
    *funcHandle = g_mockFuncHandle;
    return ACL_SUCCESS;
}

aclError MockAclrtKernelArgsInit(aclrtFuncHandle, aclrtArgsHandle* argsHandle)
{
    *argsHandle = g_mockArgsHandle;
    return ACL_SUCCESS;
}

aclError MockAclrtKernelArgsAppend(aclrtArgsHandle, void*, uint64_t, aclrtParamHandle* paramHandle)
{
    *paramHandle = g_mockParamHandle;
    return ACL_SUCCESS;
}

TEST_F(TestKernelLaunchAicpu, Ut_HcclAicpuKernelLaunch_When_CommIsNull_Expect_HCCL_E_PTR)
{
    HcclOpDesc opInfo;
    HcclKernelFuncInfo funcInfo;
    ThreadHandle aicpuThreadHandle = 0;
    aclrtStream userStream = reinterpret_cast<aclrtStream>(0x1000);
    HcclKernelLaunchCfg kernelLaunchCfg;
    kernelLaunchCfg.timeOut = 120U;

    HcclResult ret
        = HcclAicpuKernelLaunch(nullptr, &opInfo, &funcInfo, aicpuThreadHandle, userStream, &kernelLaunchCfg);
    EXPECT_EQ(ret, HCCL_E_PTR);
}

TEST_F(TestKernelLaunchAicpu, Ut_HcclAicpuKernelLaunch_When_FuncInfoIsNull_Expect_HCCL_E_PTR)
{
    HcclComm comm = reinterpret_cast<HcclComm>(0x1000);
    HcclOpDesc opInfo;
    ThreadHandle aicpuThreadHandle = 0;
    aclrtStream userStream = reinterpret_cast<aclrtStream>(0x1000);
    HcclKernelLaunchCfg kernelLaunchCfg;
    kernelLaunchCfg.timeOut = 120U;

    HcclResult ret = HcclAicpuKernelLaunch(comm, &opInfo, nullptr, aicpuThreadHandle, userStream, &kernelLaunchCfg);
    EXPECT_EQ(ret, HCCL_E_PTR);
}

TEST_F(TestKernelLaunchAicpu, Ut_HcclAicpuKernelLaunch_When_UserStreamIsNull_Expect_HCCL_E_PTR)
{
    HcclComm comm = reinterpret_cast<HcclComm>(0x1000);
    HcclOpDesc opInfo{};
    ASSERT_EQ(HcclOpDescInit(&opInfo), HCCL_SUCCESS);
    opInfo.opDescType = HCCL_OP_DESC_TYPE_P2P;
    HcclKernelFuncInfo funcInfo{};
    ThreadHandle aicpuThreadHandle = 0;
    HcclKernelLaunchCfg kernelLaunchCfg{};
    ASSERT_EQ(HcclKernelLaunchCfgInit(&kernelLaunchCfg), HCCL_SUCCESS);
    kernelLaunchCfg.timeOut = 120U;

    HcclResult ret = HcclAicpuKernelLaunch(comm, &opInfo, &funcInfo, aicpuThreadHandle, nullptr, &kernelLaunchCfg);
    EXPECT_EQ(ret, HCCL_E_PTR);
}

TEST_F(TestKernelLaunchAicpu, Ut_HcclAicpuKernelLaunch_When_ArgSizePositiveButArgsNull_Expect_HCCL_E_PTR)
{
    HcclComm comm = reinterpret_cast<HcclComm>(0x1000);
    HcclOpDesc opInfo{};
    ASSERT_EQ(HcclOpDescInit(&opInfo), HCCL_SUCCESS);
    opInfo.opDescType = HCCL_OP_DESC_TYPE_P2P;
    HcclKernelFuncInfo funcInfo{};
    funcInfo.argSize = 100;
    funcInfo.args = nullptr;
    ThreadHandle aicpuThreadHandle = 0;
    aclrtStream userStream = reinterpret_cast<aclrtStream>(0x1000);
    HcclKernelLaunchCfg kernelLaunchCfg{};
    ASSERT_EQ(HcclKernelLaunchCfgInit(&kernelLaunchCfg), HCCL_SUCCESS);
    kernelLaunchCfg.timeOut = 120U;

    HcclResult ret = HcclAicpuKernelLaunch(comm, &opInfo, &funcInfo, aicpuThreadHandle, userStream, &kernelLaunchCfg);
    EXPECT_EQ(ret, HCCL_E_PTR);
}

TEST_F(TestKernelLaunchAicpu, Ut_HcclAicpuKernelLaunch_When_P2pHeaderNotMatchAndArgsNull_Expect_HCCL_E_PTR)
{
    HcclComm comm = reinterpret_cast<HcclComm>(0x1000);
    HcclOpDesc opInfo{};
    opInfo.opDescType = HCCL_OP_DESC_TYPE_P2P;
    HcclKernelFuncInfo funcInfo{};
    funcInfo.argSize = 100;
    funcInfo.args = nullptr;
    aclrtStream userStream = reinterpret_cast<aclrtStream>(0x1000);
    HcclKernelLaunchCfg kernelLaunchCfg{};

    HcclResult ret = HcclAicpuKernelLaunch(comm, &opInfo, &funcInfo, 0, userStream, &kernelLaunchCfg);
    EXPECT_EQ(ret, HCCL_E_PTR);
}

TEST_F(TestKernelLaunchAicpu, Ut_HcclAicpuKernelLaunch_When_CollOpDescHeaderNotMatch_Expect_HCCL_E_NOT_SUPPORT)
{
    HcclComm comm = reinterpret_cast<HcclComm>(0x1000);
    HcclOpDesc opInfo{};
    opInfo.opDescType = HCCL_OP_DESC_TYPE_COLL;
    HcclKernelFuncInfo funcInfo{};
    HcclKernelLaunchCfg kernelLaunchCfg{};
    ASSERT_EQ(HcclKernelLaunchCfgInit(&kernelLaunchCfg), HCCL_SUCCESS);

    HcclResult ret = HcclAicpuKernelLaunch(comm, &opInfo, &funcInfo, 0, g_usrStream, &kernelLaunchCfg);
    EXPECT_EQ(ret, HCCL_E_NOT_SUPPORT);
}

TEST_F(TestKernelLaunchAicpu, Ut_HcclAicpuKernelLaunch_When_CollLaunchCfgHeaderNotMatch_Expect_HCCL_E_NOT_SUPPORT)
{
    HcclComm comm = reinterpret_cast<HcclComm>(0x1000);
    HcclOpDesc opInfo{};
    ASSERT_EQ(HcclOpDescInit(&opInfo), HCCL_SUCCESS);
    opInfo.opDescType = HCCL_OP_DESC_TYPE_COLL;
    HcclKernelFuncInfo funcInfo{};
    HcclKernelLaunchCfg kernelLaunchCfg{};

    HcclResult ret = HcclAicpuKernelLaunch(comm, &opInfo, &funcInfo, 0, g_usrStream, &kernelLaunchCfg);
    EXPECT_EQ(ret, HCCL_E_NOT_SUPPORT);
}

TEST_F(TestKernelLaunchAicpu, Ut_HcclAicpuKernelLaunch_Expect_AicpuKernelLaunchDirectPassed)
{
    hccl::hcclComm mockHcclComm;
    HcclComm comm = static_cast<HcclComm>(&mockHcclComm);
    GetHcclGroupCommList().push_back(comm);
    hcclGroupDepth = 0;
    uint8_t arg;
    HcclOpDesc opInfo{};
    ASSERT_EQ(HcclOpDescInit(&opInfo), HCCL_SUCCESS);
    opInfo.opDescType = HCCL_OP_DESC_TYPE_P2P;
    opInfo.p2p.unfoldStream = reinterpret_cast<aclrtStream>(0x2000);
    HcclKernelFuncInfo funcInfo{};
    funcInfo.argSize = 1;
    funcInfo.args = static_cast<void*>(&arg);
    ASSERT_EQ(strcpy_s(funcInfo.kernelSoName, HCCL_KERNEL_SO_NAME_MAX_LEN, "libscatter_aicpu_kernel.so"), EOK);
    ThreadHandle aicpuThreadHandle = 0;
    aclrtStream userStream = reinterpret_cast<aclrtStream>(0x1000);
    HcclKernelLaunchCfg kernelLaunchCfg{};
    ASSERT_EQ(HcclKernelLaunchCfgInit(&kernelLaunchCfg), HCCL_SUCCESS);
    kernelLaunchCfg.timeOut = 120U;

    static CollComm g_mockCollComm(nullptr, 0, "test", ManagerCallbacks{}, CollCommInitMode::simpleMode);
    MOCKER_CPP(&hcclComm::GetCollComm).stubs().will(returnValue(&g_mockCollComm));
    MOCKER_CPP(&hcclComm::GetBinHandle).stubs().will(returnValue((aclrtBinHandle)0x1000));
    MOCKER(HcclThreadAcquire).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER(HcclThreadAcquireWithStream).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER(HcclThreadExportToCommEngine).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER(HcclGetNotifyNumInThread).stubs().will(invoke(MockHcclGetNotifyNumInThread));
    MOCKER(HcclGetCommName).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER(HcommThreadNotifyRecordOnThread).stubs().will(returnValue(0));
    MOCKER(HcommThreadNotifyWaitOnThreadWithDefaultTimeout).stubs().will(returnValue(0));
    MOCKER(aclrtBinaryGetFunction).stubs().will(invoke(MockAclrtBinaryGetFunction));
    MOCKER(aclrtKernelArgsInit).stubs().will(invoke(MockAclrtKernelArgsInit));
    MOCKER(aclrtKernelArgsAppend).stubs().will(invoke(MockAclrtKernelArgsAppend));
    MOCKER(aclrtKernelArgsFinalize).stubs().will(returnValue(ACL_SUCCESS));
    MOCKER(aclrtLaunchKernelWithConfig).stubs().will(returnValue(ACL_SUCCESS));
    MOCKER(HcclReportAicpuKernel).stubs().will(returnValue(ACL_SUCCESS));
    MOCKER(HcommGetProfilingSysCycleTime).stubs().will(returnValue(0x1000U));

    HcclResult ret = HcclAicpuKernelLaunch(comm, &opInfo, &funcInfo, aicpuThreadHandle, userStream, &kernelLaunchCfg);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    GlobalMockObject::verify();
}

class TestCollKernelLaunchAicpu : public TestKernelLaunchAicpu {
protected:
    hccl::hcclComm hostComm;
    HcclOpDesc opInfo{};
    HcclKernelFuncInfo funcInfo{};
    HcclKernelLaunchCfg cfg{};
    uint8_t payload = 0x5a;

    void SetUp() override
    {
        TestKernelLaunchAicpu::SetUp();
        ASSERT_EQ(HcclOpDescInit(&opInfo), HCCL_SUCCESS);
        ASSERT_EQ(HcclKernelLaunchCfgInit(&cfg), HCCL_SUCCESS);
        opInfo.opDescType = HCCL_OP_DESC_TYPE_COLL;
        opInfo.coll.unfoldStream = g_usrStream;
        cfg.execTimeOut = 100;
        funcInfo.args = &payload;
        funcInfo.argSize = sizeof(payload);
        ASSERT_EQ(strcpy_s(funcInfo.kernelSoName, sizeof(funcInfo.kernelSoName), "libhccl_aicpu_kernel.so"), EOK);
        ASSERT_EQ(strcpy_s(funcInfo.kernelFuncName, sizeof(funcInfo.kernelFuncName), "HcclOpUnfoldKernel"), EOK);

        static CollComm collComm(nullptr, 0, "test", ManagerCallbacks{}, CollCommInitMode::simpleMode);
        MOCKER_CPP(&hcclComm::GetCollComm).stubs().will(returnValue(&collComm));
        MOCKER_CPP(&hcclComm::GetBinHandle).stubs().will(returnValue(reinterpret_cast<aclrtBinHandle>(0x1000)));
        static const DevType deviceType = DevType::DEV_TYPE_950;
        MOCKER(hrtGetDeviceType).stubs().with(outBound(deviceType)).will(returnValue(HCCL_SUCCESS));
        MOCKER(CopyHcclDeviceSoToDevice).stubs().will(returnValue(HCCL_SUCCESS));
        MOCKER(HcommGetProfilingSysCycleTime).stubs().will(returnValue(uint64_t{1}));
        MOCKER(aclrtBinaryGetFunction)
            .expects(once())
            .will(invoke(+[](aclrtBinHandle, const char* name, aclrtFuncHandle* handle) -> aclError {
                EXPECT_STREQ("RunAicpuOpUnfold", name);
                *handle = g_mockFuncHandle;
                return ACL_SUCCESS;
            }));
        MOCKER(HcclGetCommName).expects(once()).will(invoke(+[](HcclComm, char* name) -> HcclResult {
            return strcpy_s(name, hcomm::HcclOpIdentifier::COMM_IDENTIFIER_MAX_LENGTH, "test") == EOK ? HCCL_SUCCESS :
                                                                                                        HCCL_E_INTERNAL;
        }));
    }
};

TEST_F(TestCollKernelLaunchAicpu, AllReducePacksArgumentsAndLaunches)
{
    opInfo.coll.cmdType = HcclCMDType::HCCL_CMD_ALLREDUCE;
    MOCKER(aclrtKernelArgsInit).stubs().will(invoke(MockAclrtKernelArgsInit));
    MOCKER(aclrtKernelArgsAppend)
        .expects(once())
        .will(invoke(+[](aclrtArgsHandle, void* data, uint64_t size, aclrtParamHandle* handle) -> aclError {
            EXPECT_NE(nullptr, data);
            EXPECT_EQ(sizeof(HcclCcKernelParam) + sizeof(uint8_t), size);
            if (data != nullptr && size == sizeof(HcclCcKernelParam) + sizeof(uint8_t)) {
                const auto* param = static_cast<const HcclCcKernelParam*>(data);
                EXPECT_STREQ("AllReduce_test", param->tag);
                EXPECT_EQ(125U, param->retryWaitTimeout);
                EXPECT_EQ(1U, param->opParamSize);
                EXPECT_EQ(0x5a, param->opParamData[0]);
            }
            *handle = g_mockParamHandle;
            return ACL_SUCCESS;
        }));
    MOCKER(aclrtKernelArgsFinalize).stubs().will(returnValue(ACL_SUCCESS));
    MOCKER(aclrtLaunchKernelWithConfig)
        .expects(once())
        .with(eq(g_mockFuncHandle), mockcpp::any(), eq(g_usrStream), mockcpp::any(), eq(g_mockArgsHandle))
        .will(returnValue(ACL_SUCCESS));
    MOCKER(HcclReportAicpuKernel).stubs().will(returnValue(HCCL_SUCCESS));

    EXPECT_EQ(HCCL_SUCCESS, HcclAicpuKernelLaunch(&hostComm, &opInfo, &funcInfo, 0, g_usrStream, &cfg));
}

TEST_F(TestCollKernelLaunchAicpu, UnsupportedCollCommandReturnsParaWithoutLaunching)
{
    opInfo.coll.cmdType = HcclCMDType::HCCL_CMD_SEND;
    MOCKER(aclrtKernelArgsInit).expects(never());
    MOCKER(aclrtLaunchKernelWithConfig).expects(never());

    EXPECT_EQ(HCCL_E_PARA, HcclAicpuKernelLaunch(&hostComm, &opInfo, &funcInfo, 0, g_usrStream, &cfg));
}

TEST_F(TestKernelLaunchAicpu, Ut_groupLaunchA5_When_OneSendAndOneRecvTask_Expect_HCCL_SUCCESS)
{
    GetHcclGroupCommList().clear();
    SetHcclP2pTaskNums(2);
    hccl::hcclComm mockHcclComm;
    HcclComm comm = static_cast<HcclComm>(&mockHcclComm);
    GetHcclGroupCommList().push_back(comm);
    static CollComm g_mockCollComm(nullptr, 0, "test", ManagerCallbacks{}, CollCommInitMode::simpleMode);
    g_mockCollComm.groupScheduleMgr.reset(new GroupScheduleMgr());

    std::vector<HcclP2pTask> mockSendQue;
    std::vector<HcclP2pTask> mockRecvQue;
    HcclP2pTask sendTask;
    sendTask.stream = reinterpret_cast<aclrtStream>(0x3000);
    sendTask.usrStream = reinterpret_cast<aclrtStream>(0x4000);
    sendTask.argSize = 1;
    sendTask.funcInfo.kernelFuncName[0] = '\0';
    ASSERT_EQ(strcpy_s(sendTask.funcInfo.kernelSoName, HCCL_KERNEL_SO_NAME_MAX_LEN, "libscatter_aicpu_kernel.so"), EOK);
    HcclP2pTask recvTask;
    recvTask.stream = reinterpret_cast<aclrtStream>(0x5000);
    recvTask.usrStream = reinterpret_cast<aclrtStream>(0x6000);
    recvTask.argSize = 1;
    recvTask.funcInfo.kernelFuncName[0] = '\0';
    ASSERT_EQ(strcpy_s(recvTask.funcInfo.kernelSoName, HCCL_KERNEL_SO_NAME_MAX_LEN, "libscatter_aicpu_kernel.so"), EOK);
    mockSendQue.push_back(sendTask);
    mockRecvQue.push_back(recvTask);

    MOCKER_CPP(&hcclComm::GetCollComm).stubs().will(returnValue(&g_mockCollComm));
    MOCKER_CPP(&hcclComm::GetBinHandle).stubs().will(returnValue((aclrtBinHandle)0x1000));
    MOCKER_CPP(
        &GroupScheduleMgr::GetP2pTaskSchedule,
        HcclResult(GroupScheduleMgr::*)(std::vector<HcclP2pTask>&, std::vector<HcclP2pTask>&))
        .stubs()
        .with(outBound(mockSendQue), outBound(mockRecvQue))
        .will(returnValue(HCCL_SUCCESS));
    MOCKER(HcclThreadAcquire).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER(HcclThreadAcquireWithStream).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER(HcclThreadExportToCommEngine).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER(HcclGetNotifyNumInThread).stubs().will(invoke(MockHcclGetNotifyNumInThread));
    MOCKER(HcommThreadNotifyRecordOnThread).stubs().will(returnValue(0));
    MOCKER(HcommThreadNotifyWaitOnThreadWithDefaultTimeout).stubs().will(returnValue(0));
    MOCKER(aclrtBinaryGetFunction).stubs().will(invoke(MockAclrtBinaryGetFunction));
    MOCKER(aclrtKernelArgsInit).stubs().will(invoke(MockAclrtKernelArgsInit));
    MOCKER(aclrtKernelArgsAppend).stubs().will(invoke(MockAclrtKernelArgsAppend));
    MOCKER(aclrtKernelArgsFinalize).stubs().will(returnValue(ACL_SUCCESS));
    MOCKER(aclrtLaunchKernelWithConfig).stubs().will(returnValue(ACL_SUCCESS));
    MOCKER(HcclGetCommName).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER(HcclReportAicpuKernel).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER(HcommGetProfilingSysCycleTime).stubs().will(returnValue(0x1000U));
    MOCKER(HcclProfilingReportOp).stubs().will(returnValue(HCCL_SUCCESS));

    HcclResult ret = groupLaunchA5();
    EXPECT_EQ(ret, HCCL_SUCCESS);
    GlobalMockObject::verify();
}

TEST_F(TestKernelLaunchAicpu, Ut_HcclAicpuKernelLaunch_When_OpInfoNull_Expect_HCCL_E_PTR)
{
    HcclComm comm = reinterpret_cast<HcclComm>(0x1000);
    HcclKernelFuncInfo funcInfo;
    ThreadHandle aicpuThreadHandle = 0;
    aclrtStream userStream = reinterpret_cast<aclrtStream>(0x1000);
    HcclKernelLaunchCfg kernelLaunchCfg;
    kernelLaunchCfg.timeOut = 120U;

    HcclResult ret = HcclAicpuKernelLaunch(comm, nullptr, &funcInfo, aicpuThreadHandle, userStream, &kernelLaunchCfg);
    EXPECT_EQ(ret, HCCL_E_PTR);
}

TEST_F(TestKernelLaunchAicpu, Ut_HcclAicpuKernelLaunch_When_KernelLaunchCfgNull_Expect_HCCL_E_PTR)
{
    HcclComm comm = reinterpret_cast<HcclComm>(0x1000);
    HcclOpDesc opInfo;
    HcclKernelFuncInfo funcInfo;
    ThreadHandle aicpuThreadHandle = 0;
    aclrtStream userStream = reinterpret_cast<aclrtStream>(0x1000);

    HcclResult ret = HcclAicpuKernelLaunch(comm, &opInfo, &funcInfo, aicpuThreadHandle, userStream, nullptr);
    EXPECT_EQ(ret, HCCL_E_PTR);
}

TEST_F(TestKernelLaunchAicpu, Ut_groupLaunchA5_When_NoGroupComm_Expect_HCCL_SUCCESS)
{
    GetHcclGroupCommList().clear();
    SetHcclP2pTaskNums(0);
    HcclResult ret = groupLaunchA5();
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

TEST_F(TestKernelLaunchAicpu, RejectsIncompatibleHeadersBeforeDispatch)
{
    hccl::hcclComm comm;
    HcclOpDesc op{};
    HcclKernelLaunchCfg cfg{};
    HcclKernelFuncInfo func{};
    ASSERT_EQ(HcclOpDescInit(&op), HCCL_SUCCESS);
    ASSERT_EQ(HcclKernelLaunchCfgInit(&cfg), HCCL_SUCCESS);
    auto launch = [&]() {
        return HcclAicpuKernelLaunch(&comm, &op, &func, 0, g_usrStream, &cfg);
    };

    ++op.header.version;
    EXPECT_EQ(launch(), HCCL_E_NOT_SUPPORT);
    ASSERT_EQ(HcclOpDescInit(&op), HCCL_SUCCESS);
    cfg.header.magicWord ^= 1U;
    EXPECT_EQ(launch(), HCCL_E_NOT_SUPPORT);
    ASSERT_EQ(HcclKernelLaunchCfgInit(&cfg), HCCL_SUCCESS);
    EXPECT_EQ(launch(), HCCL_E_PARA);
    op.opDescType = HCCL_OP_DESC_TYPE_INVALID;
    EXPECT_EQ(launch(), HCCL_E_PARA);
}

TEST_F(TestKernelLaunchAicpu, GroupSendCopiesArgumentsBeforeReturning)
{
    hccl::hcclComm comm;
    CollComm coll(nullptr, 0, "ut_group_send", ManagerCallbacks{}, CollCommInitMode::simpleMode);
    coll.groupScheduleMgr = std::make_shared<GroupScheduleMgr>();
    auto& planner = *coll.groupScheduleMgr;
    planner.nTasksP2p_ = 0;
    planner.peers_.resize(1);
    MOCKER_CPP(&hcclComm::GetCollComm).stubs().will(returnValue(&coll));
    HcclOpDesc op{};
    HcclKernelLaunchCfg cfg{};
    ASSERT_EQ(HcclOpDescInit(&op), HCCL_SUCCESS);
    ASSERT_EQ(HcclKernelLaunchCfgInit(&cfg), HCCL_SUCCESS);
    op.opDescType = HCCL_OP_DESC_TYPE_P2P;
    op.p2p.cmdType = HCCL_CMD_SEND;
    op.p2p.remoteRank = 0;
    op.p2p.unfoldStream = g_usrStream;
    uint8_t arg = 42;
    HcclKernelFuncInfo func{};
    func.args = &arg;
    func.argSize = sizeof(arg);

    const auto oldDepth = hcclGroupDepth;
    hcclGroupDepth = 1;
    auto ret = HcclAicpuKernelLaunch(&comm, &op, &func, 0, g_usrStream, &cfg);
    hcclGroupDepth = oldDepth;
    ASSERT_EQ(ret, HCCL_SUCCESS);
    arg = 0;
    ASSERT_EQ(planner.peers_[0].sendQue.size(), 1U);
    const auto& task = planner.peers_[0].sendQue.front();
    ASSERT_EQ(task.argSize, 1U);
    EXPECT_EQ(task.args[0], 42);
    EXPECT_EQ(task.usrStream, g_usrStream);
}

TEST_F(TestCollKernelLaunchAicpu, ArgumentFinalizationFailurePreventsKernelLaunch)
{
    opInfo.coll.cmdType = HCCL_CMD_ALLREDUCE;
    MOCKER(aclrtKernelArgsInit).stubs().will(invoke(MockAclrtKernelArgsInit));
    MOCKER(aclrtKernelArgsAppend).stubs().will(invoke(MockAclrtKernelArgsAppend));
    MOCKER(aclrtKernelArgsFinalize).expects(once()).will(returnValue(static_cast<aclError>(1)));
    MOCKER(aclrtLaunchKernelWithConfig).expects(never());
    EXPECT_EQ(HcclAicpuKernelLaunch(&hostComm, &opInfo, &funcInfo, 0, g_usrStream, &cfg), HCCL_E_RUNTIME);
}

TEST_F(TestKernelLaunchAicpu, DeviceLibraryCopyPropagatesRuntimeLookupFailure)
{
    hccl::hcclComm host;
    CollComm coll(nullptr, 0, "ut_copy", ManagerCallbacks{}, CollCommInitMode::simpleMode);
    HcclKernelFuncInfo info{};
    ASSERT_EQ(strcpy_s(info.kernelSoName, sizeof(info.kernelSoName), "libhccl_aicpu_kernel.so"), EOK);
    ASSERT_EQ(strcpy_s(info.kernelFuncName, sizeof(info.kernelFuncName), "HcclOpUnfoldKernel"), EOK);
    MOCKER_CPP(&hcclComm::GetCollComm).stubs().will(returnValue(&coll));
    MOCKER_CPP(&CollComm::GetHcclBinHandle)
        .expects(exactly(2))
        .will(invoke(+[](CollComm*, aclrtBinHandle& bin, const std::string& name) {
            EXPECT_EQ(name, "libhccl_aicpu_kernel.so");
            bin = reinterpret_cast<aclrtBinHandle>(0x1000);
            return HCCL_SUCCESS;
        }));
    MOCKER(aclrtBinaryGetFunction)
        .expects(exactly(2))
        .will(returnValue(static_cast<aclError>(1)))
        .then(invoke(MockAclrtBinaryGetFunction));
    EXPECT_EQ(CopyHcclDeviceSoToDevice(&host, &info), HCCL_E_RUNTIME);
    EXPECT_EQ(CopyHcclDeviceSoToDevice(&host, &info), HCCL_SUCCESS);
}
