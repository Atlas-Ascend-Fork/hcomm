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
#include "test_mock_setup.h"
#define private public
#define protected public
#include "coll_service_device_mode.h"
#include "ccu_instruction_all_gather_mesh1d.h"
#include "aicpu_res_package_helper.h"
#include "alg_topo_package_helper.h"
#include "aicpu_kernel_launcher.h"
#include "dev_buffer.h"
#include "rma_buffer.h"
#undef private
#undef protected

using namespace Hccl;
using namespace std;

class AicpuKernelLauncherTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "CommunicatorImplTest SetUP" << std::endl; }

    static void TearDownTestCase() { std::cout << "CommunicatorImplTest TearDown" << std::endl; }

    virtual void SetUp()
    {
        SETUP_COMM_NOTIFY_MOCKS();
        std::pair<u32, u32> pair(0, 1);
        MOCKER(HrtUbDevQueryToken).stubs().with(mockcpp::any(), mockcpp::any()).will(returnValue(pair));
        comm.InitNotifyManager();
        comm.InitSocketManager();
        comm.InitRmaConnManager();
        comm.InitStreamManager();
        comm.myRank = 0;
        comm.id = "testTag";
        std::shared_ptr<Buffer> buffer = DevBuffer::Create(0x100, 10);
        std::shared_ptr<Buffer> buffer1 = DevBuffer::Create(0x100, 10);
        comm.dataBufferManager = std::make_unique<DataBufManager>();
        comm.dataBufferManager->Register("testTag", BufferType::SCRATCH, buffer);
        comm.rankGraph = std::make_unique<RankGraph>(0);
        comm.connLocalNotifyManager = std::make_unique<ConnLocalNotifyManager>(&comm);
        comm.connLocalCntNotifyManager = std::make_unique<ConnLocalCntNotifyManager>(&comm);
        comm.rmaConnectionManager = std::make_unique<RmaConnManager>(comm);
        comm.currentCollOperator = std::make_unique<CollOperator>();
        comm.currentCollOperator->opMode = OpMode::OPBASE;
        comm.currentCollOperator->opType = OpType::DEBUGCASE;
        comm.currentCollOperator->opTag = "test";
        comm.currentCollOperator->inputMem = DevBuffer::Create(0x100, 10);
        comm.currentCollOperator->outputMem = DevBuffer::Create(0x100, 10);
        s32 rankId = 0;
        s32 localId = 0;
        DeviceId deviceId = 0;
        IpAddress inputAddr(0);
        std::set<string> ports = {"0/1"};
        shared_ptr<NetInstance::Peer> peer0 = std::make_shared<NetInstance::Peer>(rankId, localId, localId, deviceId);
        std::set<LinkProtocol> protocols = {LinkProtocol::UB_CTP};
        shared_ptr<NetInstance::ConnInterface> connInterface = std::make_shared<NetInstance::ConnInterface>(
            inputAddr, ports, AddrPosition::HOST, LinkType::PEER2PEER, protocols);
        peer0->AddConnInterface(0, connInterface);
        comm.rankGraph->AddPeer(peer0);
        comm.localRmaBufManager = std::make_unique<LocalRmaBufManager>(comm);
        comm.cclBuffer = DevBuffer::Create(0x100, 10);
        comm.aicpuStreamManager->AllocFreeStream();
        std::cout << "A Test case in CommunicatorImplTest SetUP" << std::endl;
    }

    virtual void TearDown()
    {
        GlobalMockObject::verify();
        std::cout << "A Test case in CommunicatorImplTest TearDown" << std::endl;
    }

    u32 fakeDevPhyId = 1;
    u64 fakeNotifyHandleAddr = 100;
    u32 fakeNotifyId = 1;
    u64 fakeOffset = 200;
    u64 fakeAddress = 300;
    u32 fakePid = 100;
    char fakeName[65] = "testRtsNotify";
    CommunicatorImpl comm;
};

TEST_F(AicpuKernelLauncherTest, test_SetHcclKernelLaunchParam_offload)
{
    CollServiceAiCpuImpl collService{&comm};
    comm.collService = &collService;
    comm.collService->counterBuf = DevBuffer::Create(0x100, 10);
    comm.currentCollOperator->opMode = OpMode::OFFLOAD;
    AicpuKernelLauncher aicpuKernelLauncher(comm);
    HcclKernelLaunchParam param;
    EXPECT_NO_THROW(aicpuKernelLauncher.SetHcclKernelLaunchParam(param));
}

TEST_F(AicpuKernelLauncherTest, test_SetHcclKernelLaunchParam_opbase)
{
    CollServiceAiCpuImpl collService{&comm};
    comm.collService = &collService;
    comm.collService->counterBuf = DevBuffer::Create(0x100, 10);
    comm.currentCollOperator->opMode = OpMode::OPBASE;
    AicpuKernelLauncher aicpuKernelLauncher(comm);
    HcclKernelLaunchParam param;
    EXPECT_NO_THROW(aicpuKernelLauncher.SetHcclKernelLaunchParam(param));
}

TEST_F(AicpuKernelLauncherTest, test_AicpuKernelLaunch_collServiceNotDeviceMode_throw)
{
    // 通信域服务不是 CollServiceDeviceMode 时不得解引用转型结果，须抛可捕获异常
    CollServiceAiCpuImpl collService{&comm};
    comm.collService = &collService;
    MOCKER(HrtGetStreamId).stubs().with(mockcpp::any(), outBound(0)).will(returnValue(HcclResult::HCCL_SUCCESS));

    AicpuKernelLauncher aicpuKernelLauncher(comm);
    Stream stream(reinterpret_cast<aclrtStream>(0x1));
    EXPECT_THROW(aicpuKernelLauncher.AicpuKernelLaunch(stream, "testAlg"), NullPtrException);
}

TEST_F(AicpuKernelLauncherTest, test_AicpuKernelLaunch_resBufferNotExist_throw)
{
    // 指定 algName 的资源缓冲不存在时，沿用 GetAicpuResBuffer 的 NullPtrException
    CollServiceDeviceMode collService{&comm};
    comm.collService = &collService;
    MOCKER(HrtGetStreamId).stubs().with(mockcpp::any(), outBound(0)).will(returnValue(HcclResult::HCCL_SUCCESS));

    AicpuKernelLauncher aicpuKernelLauncher(comm);
    Stream stream(reinterpret_cast<aclrtStream>(0x1));
    EXPECT_THROW(aicpuKernelLauncher.AicpuKernelLaunch(stream, "notExistAlg"), NullPtrException);
}

TEST_F(AicpuKernelLauncherTest, test_AicpuKernelLaunch_collServiceNullptr_throw)
{
    // 通信域服务未初始化时须明确报 collService 为空，而不是误报类型不匹配
    comm.collService = nullptr;
    MOCKER(HrtGetStreamId).stubs().with(mockcpp::any(), outBound(0)).will(returnValue(HcclResult::HCCL_SUCCESS));

    AicpuKernelLauncher aicpuKernelLauncher(comm);
    Stream stream(reinterpret_cast<aclrtStream>(0x1));
    try {
        aicpuKernelLauncher.AicpuKernelLaunch(stream, "testAlg");
        FAIL() << "AicpuKernelLaunch should throw NullPtrException when collService is nullptr";
    } catch (const NullPtrException& e) {
        const string msg = e.what();
        EXPECT_NE(msg.find("collService is nullptr"), string::npos) << msg;
        EXPECT_EQ(msg.find("is not CollServiceDeviceMode"), string::npos) << msg;
    }
}

TEST_F(AicpuKernelLauncherTest, test_SetHcclKernelLaunchParam_alltoallvNotDeviceMode_throw)
{
    // SetHcclKernelLaunchParam 被 UT/ST 直接调用（绕过入口校验），须防御转型失败解引用
    CollServiceAiCpuImpl collService{&comm};
    comm.collService = &collService;
    comm.collService->counterBuf = DevBuffer::Create(0x100, 10);
    comm.currentCollOperator->opMode = OpMode::OPBASE;
    comm.currentCollOperator->opType = OpType::ALLTOALLV;

    AicpuKernelLauncher aicpuKernelLauncher(comm);
    HcclKernelLaunchParam param;
    EXPECT_THROW(aicpuKernelLauncher.SetHcclKernelLaunchParam(param), NullPtrException);
}

TEST_F(AicpuKernelLauncherTest, test_SetHcclKernelLaunchParam_collServiceNullptr_throw)
{
    // 直接调用路径上 collService 为空时，须在解引用前抛出，且消息明确是 collService 为空
    comm.collService = nullptr;
    comm.currentCollOperator->opMode = OpMode::OPBASE;

    AicpuKernelLauncher aicpuKernelLauncher(comm);
    HcclKernelLaunchParam param;
    try {
        aicpuKernelLauncher.SetHcclKernelLaunchParam(param);
        FAIL() << "SetHcclKernelLaunchParam should throw when collService is nullptr";
    } catch (const NullPtrException& e) {
        const string msg = e.what();
        EXPECT_NE(msg.find("collService is nullptr"), string::npos) << msg;
        EXPECT_EQ(msg.find("counterBuf is nullptr"), string::npos) << msg;
    }
}

TEST_F(AicpuKernelLauncherTest, test_SetHcclKernelLaunchParam_counterBufNullptr_throw)
{
    // 对照场景：collService 非空但 counterBuf 为空，须报 counterBuf is nullptr 而不是解引用
    CollServiceAiCpuImpl collService{&comm};
    comm.collService = &collService;
    comm.currentCollOperator->opMode = OpMode::OPBASE;

    AicpuKernelLauncher aicpuKernelLauncher(comm);
    HcclKernelLaunchParam param;
    try {
        aicpuKernelLauncher.SetHcclKernelLaunchParam(param);
        FAIL() << "SetHcclKernelLaunchParam should throw when counterBuf is nullptr";
    } catch (const NullPtrException& e) {
        const string msg = e.what();
        EXPECT_NE(msg.find("counterBuf is nullptr"), string::npos) << msg;
        EXPECT_EQ(msg.find("collService is nullptr"), string::npos) << msg;
    }
}
