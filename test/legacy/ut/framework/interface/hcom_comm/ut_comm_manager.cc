/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "nlohmann/json.hpp"
#include "gtest/gtest.h"
#include <mockcpp/mokc.h>
#include <mockcpp/mockcpp.hpp>
#include <stdio.h>
#include <algorithm>
#include <fstream>
#include <future>
#include <list>
#include <thread>
#include <vector>
#include <string>
#include <linux/limits.h>
#include <securec.h>
#include <hccl/hccl_types.h>
#include "hccl/base.h"
#include "orion_adapter_rts.h"
#include "hccl_communicator.h"
#define private public
#include "comm_manager.h"
#undef private
#include "hcom_v2.h"
#include "param_check_v2.h"
#include "log.h"
#include "hccl_common_v2.h"
#include "communicator_impl.h"
#include "ccu_dev_mgr.h"
#include "mc2_type.h"

using namespace std;
using namespace Hccl;

static nlohmann::json rank_table_950_1server_8rank = nlohmann::json::object(
    {{"version", "2.0"},
     {"rank_count", "4"},
     {"rank_list", nlohmann::json::array(
                       {nlohmann::json::object(
                            {{"rank_id", 0},
                             {"local_id", 0},
                             {"level_list", nlohmann::json::array({nlohmann::json::object(
                                                {{"level", 0},
                                                 {"id", "az0-rack0"},
                                                 {"fabric_type", "INNER"},
                                                 {"rank_addr_type", ""},
                                                 {"rank_addrs", nlohmann::json::array()}})})}}),
                        nlohmann::json::object(
                            {{"rank_id", 1},
                             {"local_id", 1},
                             {"level_list", nlohmann::json::array({nlohmann::json::object(
                                                {{"level", 0},
                                                 {"id", "az0-rack0"},
                                                 {"fabric_type", "INNER"},
                                                 {"rank_addr_type", ""},
                                                 {"rank_addrs", nlohmann::json::array()}})})}}),
                        nlohmann::json::object(
                            {{"rank_id", 2},
                             {"local_id", 2},
                             {"level_list", nlohmann::json::array({nlohmann::json::object(
                                                {{"level", 0},
                                                 {"id", "az0-rack0"},
                                                 {"fabric_type", "INNER"},
                                                 {"rank_addr_type", ""},
                                                 {"rank_addrs", nlohmann::json::array()}})})}}),
                        nlohmann::json::object(
                            {{"rank_id", 3},
                             {"local_id", 3},
                             {"level_list", nlohmann::json::array({nlohmann::json::object(
                                                {{"level", 0},
                                                 {"id", "az0-rack0"},
                                                 {"fabric_type", "INNER"},
                                                 {"rank_addr_type", ""},
                                                 {"rank_addrs", nlohmann::json::array()}})})}})})}});

class HcomutCommManagerTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "HcomTest SetUP" << std::endl; }

    static void TearDownTestCase() { std::cout << "HcomTest TearDown" << std::endl; }

    virtual void SetUp() { std::cout << "A Test case in HcomTest SetUp" << std::endl; }

    virtual void TearDown()
    {
        std::cout << "A Test case in HcomTest TearDown" << std::endl;
        GlobalMockObject::verify();
    }
};

TEST_F(HcomutCommManagerTest, ut_V2_gradient_Manage_Split_API)
{
    HcclGroupParamsV2 hcclGroupParamsV2;
    Hccl::CommParams commParams;
    commParams.rankSize = 5;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    hcclGroupParamsV2.pComm = hcclComm;
    std::map<std::string, HcclGroupParamsV2> hcclGroupMap = {{"hccl_world_group", hcclGroupParamsV2}};
    CommManager::GetInstance(0).GetCommInfoV2().hcclGroupMap = hcclGroupMap;
    CommManager::GetInstance(0).GetCommInfoV2().commParams = commParams;
    CommManager::GetInstance(0).GetCommInfoV2().isUsed = true;
    CommManager::GetInstance(0).GetCommInfoV2().pComm = hcclComm;
    MOCKER(HrtGetDevice).stubs().with(outBound(0)).will(returnValue(HcclResult::HCCL_SUCCESS));

    HcclGroupParamsV2 params;
    params.pComm = hcclComm;
    CommManager::GetInstance(0).GetCommInfoV2().hcclGroupMap["hccl_world_group"] = params;
    int ret;

    u32 ranksize = 0;
    ret = HcomGetRankSizeV2(NULL, &ranksize);
    EXPECT_EQ(ret, HCCL_SUCCESS);

    u32 groupRank = 0;
    u32 worldRank = 0;
    ret = HcomGetWorldRankFromGroupRankV2(NULL, groupRank, &worldRank);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    ret = HcomGetGroupRankFromWorldRankV2(worldRank, NULL, &groupRank);
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

TEST_F(HcomutCommManagerTest, ut_hcomv2_backlog_group)
{
    HcclGroupParamsV2 hcclGroupParamsV2;
    Hccl::CommParams commParams;
    commParams.rankSize = 5;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    hcclGroupParamsV2.pComm = hcclComm;
    std::map<std::string, HcclGroupParamsV2> hcclGroupMap = {{"hccl_world_group", hcclGroupParamsV2}};
    CommManager::GetInstance(0).GetCommInfoV2().hcclGroupMap = hcclGroupMap;
    CommManager::GetInstance(0).GetCommInfoV2().commParams = commParams;
    CommManager::GetInstance(0).GetCommInfoV2().isUsed = true;
    CommManager::GetInstance(0).GetCommInfoV2().pComm = hcclComm;
    CommManager::GetInstance(0).GetCommInfoV2().devId = 0;
    MOCKER(HrtGetDevice).stubs().with(outBound(0)).will(returnValue(HcclResult::HCCL_SUCCESS));

    HcclGroupParamsV2 params;
    params.pComm = hcclComm;
    CommManager::GetInstance(0).GetCommInfoV2().hcclGroupMap["hccl_world_group"] = params;
    const u32 groupRanksNum = 4;
    std::string strGroup = "group1";
    std::vector<u32> rankIds = {0, 1, 2, 3};
    int ret = HCCL_SUCCESS;
    MOCKER_CPP(static_cast<HcclResult (CommunicatorImpl::*)(
                   const CommParams& subCommParams, const std::vector<u32>& rankIds, CommunicatorImpl* subCommImpl)>(
                   &CommunicatorImpl::CreateSubComm))
        .stubs()
        .with(mockcpp::any(), mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&CommunicatorImpl::SetCommExecuteConfig).stubs().will(ignoreReturnValue());
    ret = HcomCreateGroupImplV2(strGroup, groupRanksNum, rankIds);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    ret = HcomDestroyGroupImplV2(strGroup);
    EXPECT_EQ(ret, HCCL_SUCCESS);

    ret = HcomCreateGroupImplV2(strGroup, groupRanksNum, rankIds);
    EXPECT_EQ(ret, HCCL_SUCCESS);

    // GROUP 已存在
    ret = HcomCreateGroupImplV2(strGroup, groupRanksNum, rankIds);
    EXPECT_EQ(ret, HCCL_E_PARA);

    s32 deviceId = 0;
    char* identify = "0";
    s32 rankSize = 1;
    s32 rank = atoi(identify);
    u32 devLogicId = 0;
    HrtSetDevice(devLogicId);

    nlohmann::json rank_table = rank_table_950_1server_8rank;
    char file_name_t[] = "./st_hcom_test_rank_table_1server_8rank_950.json";
    std::ofstream outfile(file_name_t, std::ios::out | std::ios::trunc | std::ios::binary);

    if (outfile.is_open()) {
        outfile << std::setw(1) << rank_table << std::endl;
        HCCL_INFO("open %s success", file_name_t);
    } else {
        HCCL_ERROR("open %s failed", file_name_t);
    }

    // GROUP 已存在
    ret = HcomCreateGroupImplV2(strGroup, groupRanksNum, rankIds);
    EXPECT_EQ(ret, HCCL_E_PARA);

    ret = HcomDestroyGroupImplV2(strGroup);
    EXPECT_EQ(ret, HCCL_SUCCESS);

    ret = HcomDestroyV2();
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

TEST_F(HcomutCommManagerTest, Ut_GetFileSize_When_InvalidFilePath_Expect_Exception)
{
    char file_name_t[] = "./test/orion/testranktable.json";
    int ret = GetFileSize(file_name_t);
    EXPECT_EQ(ret, 0);
}

TEST_F(HcomutCommManagerTest, Ut_GetFileSize_When_RightFilePath_Expect_Sucess)
{
    std::string file_name_t{HCOMM_CODE_ROOT_DIR "/test/legacy/ut/framework/interface/hcom_comm/testranktable.json"};
    u64 ranktablesize = 739;
    int ret = GetFileSize(file_name_t.c_str());
    EXPECT_EQ(ret, ranktablesize);
}

TEST_F(HcomutCommManagerTest, Ut_HcomInitByFileV2_When_InvalidRanktableSize_Expect_Exception)
{
    char* identify = "0";
    std::string file_name_t{HCOMM_CODE_ROOT_DIR "/test/legacy/ut/framework/interface/hcom_comm/testranktable.json"};
    CommManager::GetInstance(0).GetCommInfoV2().hcclGroupMap.clear();
    CommManager::GetInstance(0).GetCommInfoV2().pComm = nullptr;
    MOCKER(GetFileSize).stubs().will(returnValue(RANKTABLE_FILE_MAX_SIZE + 1));
    int ret = HcomInitByFileV2(file_name_t.c_str(), identify);
    EXPECT_EQ(ret, HCCL_E_OPEN_FILE_FAILURE);
}

TEST_F(HcomutCommManagerTest, ut_v2_comm_manager_max_device_id_test)
{
    HcclGroupParamsV2 hcclGroupParamsV2;
    Hccl::CommParams commParams;
    commParams.rankSize = 5;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    hcclGroupParamsV2.pComm = hcclComm;
    std::map<std::string, HcclGroupParamsV2> hcclGroupMap = {{"hccl_world_group", hcclGroupParamsV2}};
    CommManager::GetInstance(::MAX_MODULE_DEVICE_NUM + 1);
    MOCKER(aclrtGetDevice).stubs().will(returnValue(1));
    CommManager::GetInstance(0).GetCommInfoV2().hcclGroupMap = hcclGroupMap;
    CommManager::GetInstance(0).GetCommInfoV2().commParams = commParams;
    CommManager::GetInstance(0).GetCommInfoV2().isUsed = true;
    CommManager::GetInstance(0).GetCommInfoV2().pComm = hcclComm;
    EXPECT_NO_THROW(GetCommInfoV2());
}

TEST_F(HcomutCommManagerTest, ut_v2_comm_manager_CallSingletons_Exception_test1)
{
    MOCKER(HrtGetDevice)
        .stubs()
        .with(outBound(static_cast<s32>(::MAX_MODULE_DEVICE_NUM + 1)))
        .will(returnValue(HcclResult::HCCL_SUCCESS));
    EXPECT_EQ(HcclResult::HCCL_E_RUNTIME, CallSingletons());
}

TEST_F(HcomutCommManagerTest, ut_v2_comm_manager_CallSingletons_Exception_test2)
{
    MOCKER(aclrtGetDevice).stubs().will(returnValue(1));
    EXPECT_EQ(HcclResult::HCCL_E_RUNTIME, CallSingletons());
}

TEST_F(HcomutCommManagerTest, ut_v2_comm_manager_CallSingletons_Exception_test3)
{
    MOCKER(HrtGetDevice).stubs().with(outBound(0)).will(returnValue(HcclResult::HCCL_SUCCESS));
    char targetChipVer[CHIP_VERSION_MAX_LEN] = "Ascend910B1";
    MOCKER(HrtGetSocVer).stubs().with(outBound(std::string("Ascend910B1"))).will(returnValue(HcclResult::HCCL_SUCCESS));
    EXPECT_NO_THROW(CallSingletons());
}

TEST_F(HcomutCommManagerTest, ut_v2_comm_manager_PrintChannelInfo_test1)
{
    HcclGroupParamsV2 hcclGroupParamsV2;
    Hccl::CommParams commParams;
    commParams.rankSize = 5;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    hcclGroupParamsV2.pComm = hcclComm;
    std::map<std::string, HcclGroupParamsV2> hcclGroupMap = {{"hccl_world_group", hcclGroupParamsV2}};
    CommManager::GetInstance(::MAX_MODULE_DEVICE_NUM + 1);
    CommManager::GetInstance(0).GetCommInfoV2().hcclGroupMap = hcclGroupMap;

    MOCKER(CcuGetChannelSpecNum, HcclResult(int32_t, uint8_t, uint32_t&)).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&Hccl::HcclCommunicator::GetUsedChannelCount).stubs().will(returnValue(static_cast<u32>(1)));
    CommManager::GetInstance(0).PrintChannelInfo();
    GlobalMockObject::verify();

    MOCKER(CcuGetChannelSpecNum, HcclResult(int32_t, uint8_t, uint32_t&)).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&Hccl::HcclCommunicator::GetUsedChannelCount).stubs().will(returnValue(static_cast<u32>(0)));
    CommManager::GetInstance(0).PrintChannelInfo();
    GlobalMockObject::verify();

    MOCKER(CcuGetChannelSpecNum, HcclResult(int32_t, uint8_t, uint32_t&)).stubs().will(returnValue(HCCL_E_PARA));
    MOCKER_CPP(&Hccl::HcclCommunicator::GetUsedChannelCount).stubs().will(returnValue(static_cast<u32>(0)));
    CommManager::GetInstance(0).PrintChannelInfo();
    GlobalMockObject::verify();
}

TEST_F(HcomutCommManagerTest, CcuResAllocAndCtxMgrInitTest)
{
    CcuStatus ccuStatus;
    EXPECT_EQ(ccuStatus.InsertCommId("1", false, false), HcclResult::HCCL_SUCCESS);
    EXPECT_EQ(ccuStatus.InsertCommId("1", false, true), HcclResult::HCCL_SUCCESS);
    EXPECT_EQ(ccuStatus.InsertCommId("1", false, true), HcclResult::HCCL_SUCCESS);
}

TEST_F(HcomutCommManagerTest, ut_v2_comm_manager_InsertMsCommId)
{
    CcuStatus ccuStatus;
    ccuStatus.useMsCommIds.push_back("comm1");

    EXPECT_EQ(ccuStatus.InsertCommId("comm2", true, false), HcclResult::HCCL_E_INTERNAL);

    ccuStatus.useMsCommIds.clear();
    EXPECT_EQ(ccuStatus.InsertCommId("comm2", true, false), HcclResult::HCCL_SUCCESS);

    EXPECT_EQ(ccuStatus.useMsCommIds.at(0), "comm2");
}

TEST_F(HcomutCommManagerTest, ut_v2_GetCcuTaskInfo_When_Normal_Expect_Success)
{
    HcclGroupParamsV2 hcclGroupParamsV2;
    Hccl::CommParams commParams;
    commParams.rankSize = 5;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    hcclGroupParamsV2.pComm = hcclComm;
    std::map<std::string, HcclGroupParamsV2> hcclGroupMap = {{"hccl_world_group", hcclGroupParamsV2}};
    CommManager::GetInstance(0).GetCommInfoV2().hcclGroupMap = hcclGroupMap;
    Mc2InitTilingInner mc2Tiling;
    mc2Tiling.version = UNKNOWN_TILING_V2;
    rtCcuTaskGroup_t ccuTaskGroup;
    MOCKER_CPP(&HcclCommunicator::GetCcuTaskInfo).stubs().will(returnValue(HCCL_SUCCESS));
    EXPECT_EQ(HcomGetCcuTaskInfo("hccl_world_group", (void*)&mc2Tiling, (void*)&ccuTaskGroup), HCCL_SUCCESS);
}

TEST_F(HcomutCommManagerTest, ut_v2_GetCcuTaskInfo_When_GroupNotExist_Expect_PARA)
{
    Mc2InitTilingInner mc2Tiling;
    mc2Tiling.version = UNKNOWN_TILING_V2;
    rtCcuTaskGroup_t ccuTaskGroup;
    EXPECT_EQ(HcomGetCcuTaskInfo("comm1", (void*)&mc2Tiling, (void*)&ccuTaskGroup), HCCL_E_PARA);
}

TEST_F(HcomutCommManagerTest, ut_v2_GetCcuTaskInfo_When_Fail_Expect_Internal)
{
    HcclGroupParamsV2 hcclGroupParamsV2;
    Hccl::CommParams commParams;
    commParams.rankSize = 5;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    hcclGroupParamsV2.pComm = hcclComm;
    std::map<std::string, HcclGroupParamsV2> hcclGroupMap = {{"hccl_world_group", hcclGroupParamsV2}};
    CommManager::GetInstance(0).GetCommInfoV2().hcclGroupMap = hcclGroupMap;
    Mc2InitTilingInner mc2Tiling;
    mc2Tiling.version = UNKNOWN_TILING_V2;
    rtCcuTaskGroup_t ccuTaskGroup;
    MOCKER_CPP(&HcclCommunicator::GetCcuTaskInfo).stubs().will(returnValue(HCCL_E_INTERNAL));
    EXPECT_EQ(HcomGetCcuTaskInfo("hccl_world_group", (void*)&mc2Tiling, (void*)&ccuTaskGroup), HCCL_E_INTERNAL);
}

TEST_F(HcomutCommManagerTest, ut_HcomInitByStringV2_expectHCCL_E_INTERNAL)
{
    MOCKER(CallSingletons).stubs().will(returnValue(HCCL_SUCCESS));
    GlobalMockObject::verify();
    nlohmann::json rank_table
        = {{"version", "2.0"},
           {"rank_count", "1"},
           {"rank_list",
            {{{"rank_id", "0"},
              {"device_id", "0"},
              {"local_id", "0"},
              {"level_list",
               {{{"net_layer", "0"},
                 {"net_instance_id", "az0-rack0"},
                 {"net_type", "TOPO_FILE_DESC"},
                 {"net_attr", ""},
                 {"rank_addr_list", {{{"addr_type", "IPV4"}, {"addr", "223.0.0.28"}, {"ports", {{"0/0"}}}}}}}}}}}}};

    std::string rank_table_string = rank_table.dump();
    Hccl::CommParams commParams;
    commParams.rankSize = 1;
    CommManager::GetInstance(0).GetCommInfoV2().hcclGroupMap.clear();
    CommManager::GetInstance(0).GetCommInfoV2().pComm = nullptr;

    MOCKER_CPP(&HcclCommunicator::Init, HcclResult(HcclCommunicator::*)(const std::string&))
        .stubs()
        .with(mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    MOCKER(HrtGetDevice).stubs().with(outBound(0)).will(returnValue(HcclResult::HCCL_SUCCESS));
    MOCKER_CPP(&CommManager::SetCommAcceleratorV2).stubs().will(returnValue(HCCL_SUCCESS));
    HcclResult ret;

    ret = HcomInitByStringV2(rank_table_string.c_str(), "0");
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

TEST_F(HcomutCommManagerTest, ut_HcomGetCommV2_When_Normal_Expect_ReturnIsHCCL_SUCCESS)
{
    HcclCommInfoV2& hcomCommInfoV2 = GetCommInfoV2();
    Hccl::CommParams commParams;
    hcomCommInfoV2.pComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    void* commV2 = nullptr;
    HcclResult ret = HcomGetCommV2(&commV2);
    EXPECT_NE(commV2, nullptr);
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

TEST_F(HcomutCommManagerTest, ut_HcomGetGroupParamsV2_When_Normal_Expect_ReturnIsHCCL_SUCCESS)
{
    HcclCommInfoV2& hcomCommInfoV2 = GetCommInfoV2();
    HcclGroupParamsV2 groupParamsV2;
    groupParamsV2.worldRank = 1;
    groupParamsV2.groupRank = 2;
    groupParamsV2.serverNum = 3;
    groupParamsV2.totalRanks = 4;
    std::vector<u32> vec{0, 1, 2, 3};
    groupParamsV2.groupRanks = vec;
    groupParamsV2.refCounter = 0;
    groupParamsV2.destroyFlag = true;
    Hccl::CommParams commParams;
    groupParamsV2.pComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    std::string strGroup = "group2";
    hcomCommInfoV2.hcclGroupMap.insert(std::make_pair(strGroup, groupParamsV2));
    HcclGroupParamsV2 groupParams;
    void* commV2 = nullptr;
    HcclResult ret = HcomGetGroupParamsV2(strGroup.c_str(), static_cast<void*>(&groupParams), &commV2);
    EXPECT_EQ(groupParams.worldRank, 1);
    EXPECT_EQ(groupParams.groupRank, 2);
    EXPECT_EQ(groupParams.serverNum, 3);
    EXPECT_EQ(groupParams.totalRanks, 4);
    EXPECT_EQ(groupParams.groupRanks, vec);
    EXPECT_EQ(groupParams.refCounter, 0);
    EXPECT_EQ(groupParams.destroyFlag, true);
    EXPECT_NE(commV2, nullptr);
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

// 8个写线程循环调用 SetCommGroupParams，模拟并发初始化/更新；
// 8个读线程并发调用 CommGroupExists / GetCommGroupParams，模拟并发查重/查询；
TEST_F(HcomutCommManagerTest, Ut_CommGroupWrapper_ConcurrentAccess)
{
    HcclCommInfoCtxV2 ctx;
    const std::string commId = "ut_group_concurrent";
    constexpr int threadNum = 8;
    constexpr int rounds = 100;
    const u32 maxRank = static_cast<u32>(threadNum * rounds);
    std::promise<void> startPromise;
    std::shared_future<void> startSignal = startPromise.get_future().share();
    std::vector<u32> invalidReads(threadNum, 0);
    std::vector<std::thread> threads;
    threads.reserve(threadNum * 2);

    for (int i = 0; i < threadNum; ++i) {
        threads.emplace_back([&ctx, &commId, startSignal, i, rounds]() {
            startSignal.wait();
            for (int round = 0; round < rounds; ++round) {
                HcclGroupParamsV2 params{};
                params.groupRank = static_cast<u32>(i * rounds + round + 1);
                ctx.SetCommGroupParams(commId, params);
            }
        });
    }
    for (int i = 0; i < threadNum; ++i) {
        threads.emplace_back([&ctx, &commId, startSignal, &invalidReads, i, rounds, maxRank]() {
            startSignal.wait();
            for (int round = 0; round < rounds; ++round) {
                (void)ctx.CommGroupExists(commId);
                HcclGroupParamsV2 params{};
                if (ctx.GetCommGroupParams(commId, params) && (params.groupRank == 0 || params.groupRank > maxRank)) {
                    invalidReads[i]++;
                }
            }
        });
    }

    startPromise.set_value();
    for (auto& thread : threads) {
        thread.join();
    }

    for (int i = 0; i < threadNum; ++i) {
        EXPECT_EQ(invalidReads[i], 0u);
    }
    HcclGroupParamsV2 lastParams{};
    lastParams.groupRank = maxRank + 1;
    ctx.SetCommGroupParams(commId, lastParams);
    HcclGroupParamsV2 finalParams{};
    EXPECT_TRUE(ctx.GetCommGroupParams(commId, finalParams));
    EXPECT_EQ(finalParams.groupRank, maxRank + 1);
}

namespace {
// 桩成员函数：首参为 this 指针，其余与原函数一致
HcclAccelerator g_setAcceleratorReceived{HcclAccelerator::DEFAULT};

HcclResult SetAcceleratorSpy(HcclCommunicator*, HcclAccelerator accelerator, bool)
{
    g_setAcceleratorReceived = accelerator;
    return HCCL_SUCCESS;
}

const std::string& GetIdSpy(HcclCommunicator*)
{
    static const std::string communicatorId = "ut_comm_manager_stub_comm";
    return communicatorId;
}

// 保存/恢复单例isCcuAvailable，RAII保证用例间隔离
class CcuAvailableGuard {
public:
    explicit CcuAvailableGuard(CommManager& mgr) : mgr_(mgr), saved_(mgr.isCcuAvailable) {}

    ~CcuAvailableGuard() { mgr_.isCcuAvailable = saved_; }

    CcuAvailableGuard(const CcuAvailableGuard&) = delete;
    CcuAvailableGuard& operator=(const CcuAvailableGuard&) = delete;

private:
    CommManager& mgr_;
    bool saved_;
};
} // namespace

// ccu only新增枚举后合法范围扩为[0,9]；aiv_urma新增枚举(AIV_URMA=10)后扩为[0,10]，越界值（11/-1）应报HCCL_E_NOT_SUPPORT
TEST_F(HcomutCommManagerTest, ut_SetCommAcceleratorV2_When_InvalidAcceleratorValue_Expect_NotSupport)
{
    Hccl::CommParams commParams;
    auto communicator = std::make_shared<Hccl::HcclCommunicator>(commParams);

    EXPECT_EQ(CommManager::GetInstance(0).SetCommAcceleratorV2(communicator.get(), 11), HCCL_E_NOT_SUPPORT);
    EXPECT_EQ(CommManager::GetInstance(0).SetCommAcceleratorV2(communicator.get(), -1), HCCL_E_NOT_SUPPORT);
}

// 单设备多进程CCU不可复用时：老流程不感知ccu
// only语义，8/9与5/6一致回退AICPU_TS正常下发（ONLY不回退契约由next流程MyRank执行）
TEST_F(HcomutCommManagerTest, ut_SetCommAcceleratorV2_When_CcuOnlyMode_And_CcuUnavailable_Expect_FallbackAicpuTs)
{
    auto& commManager = CommManager::GetInstance(0);
    CcuAvailableGuard ccuAvailableGuard(commManager);
    commManager.isCcuAvailable = false;
    Hccl::CommParams commParams;
    auto communicator = std::make_shared<Hccl::HcclCommunicator>(commParams);

    MOCKER_CPP(&HcclCommunicator::GetId, const std::string& (HcclCommunicator::*)() const)
        .stubs()
        .will(invoke(GetIdSpy));
    MOCKER_CPP(&HcclCommunicator::SetAccelerator, HcclResult(HcclCommunicator::*)(HcclAccelerator, bool))
        .stubs()
        .will(invoke(SetAcceleratorSpy));
    EXPECT_EQ(commManager.SetCommAcceleratorV2(communicator.get(), 8), HCCL_SUCCESS);
    EXPECT_EQ(g_setAcceleratorReceived, HcclAccelerator::AICPU_TS);
    EXPECT_EQ(commManager.SetCommAcceleratorV2(communicator.get(), 9), HCCL_SUCCESS);
    EXPECT_EQ(g_setAcceleratorReceived, HcclAccelerator::AICPU_TS);
    EXPECT_EQ(commManager.SetCommAcceleratorV2(communicator.get(), 5), HCCL_SUCCESS);
    EXPECT_EQ(g_setAcceleratorReceived, HcclAccelerator::AICPU_TS);
}

// 正向链路: 合法值10经SetCommAcceleratorV2透传HcclAccelerator::AIV_URMA(映射落AIV族由
// communicator_impl真实实现执行, 本用例锁通信域管理侧的合法值放行与枚举透传)
TEST_F(HcomutCommManagerTest, ut_SetCommAcceleratorV2_When_AivUrmaValue_Expect_PassThroughAivUrma)
{
    auto& commManager = CommManager::GetInstance(0);
    Hccl::CommParams commParams;
    auto communicator = std::make_shared<Hccl::HcclCommunicator>(commParams);

    MOCKER_CPP(&HcclCommunicator::GetId, const std::string& (HcclCommunicator::*)() const)
        .stubs()
        .will(invoke(GetIdSpy));
    MOCKER_CPP(&HcclCommunicator::SetAccelerator, HcclResult(HcclCommunicator::*)(HcclAccelerator, bool))
        .stubs()
        .will(invoke(SetAcceleratorSpy));
    EXPECT_EQ(commManager.SetCommAcceleratorV2(communicator.get(), 10), HCCL_SUCCESS);
    EXPECT_EQ(g_setAcceleratorReceived, HcclAccelerator::AIV_URMA);
}

TEST_F(HcomutCommManagerTest, Ut_HcomLoadRankTableFileV2_When_NormalFile_Expect_Success)
{
    std::string filePath{HCOMM_CODE_ROOT_DIR "/test/legacy/ut/framework/interface/hcom_comm/testranktable.json"};
    MOCKER(aclrtGetDevice).stubs().will(returnValue(0));

    std::string rankTableM;
    HcclResult ret = HcomLoadRankTableFileV2(filePath.c_str(), rankTableM);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    // 一次read直读预分配string，内容与文件一致
    std::ifstream infoFile(filePath, std::ifstream::in | std::ifstream::ate);
    ASSERT_TRUE(infoFile.is_open());
    std::streamsize fileSize = infoFile.tellg();
    std::string expect;
    expect.resize(static_cast<size_t>(fileSize));
    infoFile.seekg(0, std::ifstream::beg);
    infoFile.read(&expect[0], fileSize);
    EXPECT_EQ(rankTableM, expect);
}

TEST_F(HcomutCommManagerTest, Ut_HcomLoadRankTableFileV2_When_EmptyFile_Expect_Para)
{
    const std::string emptyPath = "/tmp/hcomm_ut_empty_ranktable.json";
    std::ofstream ofs(emptyPath);
    ofs.close();
    MOCKER(aclrtGetDevice).stubs().will(returnValue(0));

    std::string rankTableM;
    HcclResult ret = HcomLoadRankTableFileV2(emptyPath.c_str(), rankTableM);
    EXPECT_EQ(ret, HCCL_E_PARA);
    std::remove(emptyPath.c_str());
}

TEST_F(HcomutCommManagerTest, Ut_HcomLoadRankTableFileV2_When_NonexistentPath_Expect_Para)
{
    MOCKER(aclrtGetDevice).stubs().will(returnValue(0));
    std::string rankTableM;
    HcclResult ret = HcomLoadRankTableFileV2("/tmp/hcomm_ut_no_such_file.json", rankTableM);
    EXPECT_EQ(ret, HCCL_E_PARA);
}

TEST_F(HcomutCommManagerTest, Ut_HcomLoadRankTableFileV2_When_PathTooLong_Expect_Para)
{
    std::string longPath(PATH_MAX, 'a');
    std::string rankTableM;
    HcclResult ret = HcomLoadRankTableFileV2(longPath.c_str(), rankTableM);
    EXPECT_EQ(ret, HCCL_E_PARA);
}
