/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "hccl_api_base_test.h"
#include "coll_comm_mgr.h"
#include "hccl_group.h"
#include "hcom_common.h"
#include <mutex>

class HcclCommDestroyTest : public BaseInit {
public:
    void SetUp() override
    {
        BaseInit::SetUp();
        UT_USE_1SERVER_1RANK_AS_DEFAULT;
    }
    void TearDown() override
    {
        BaseInit::TearDown();
        GlobalMockObject::verify();
    }
};

TEST_F(HcclCommDestroyTest, Ut_HcclCommDestroy_When_CommIsNull_Expect_ReturnIsHCCL_SUCCESS)
{
    Ut_Device_Set(0);

    HcclResult ret = HcclCommDestroy(comm);
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

TEST_F(HcclCommDestroyTest, Ut_HcclCommDestroy_When_GetDeviceError_Expect_ReturnIsHCCL_E_INTERNAL)
{
    MOCKER(aclrtGetDevice).stubs().will(returnValue(ACL_ERROR_RT_CONTEXT_NULL));

    HcclResult ret = HcclCommDestroy(comm);
    EXPECT_EQ(ret, HCCL_E_RUNTIME);
}

TEST_F(HcclCommDestroyTest, Ut_HcclCommDestroy_When_InitSuccess_Expect_ReturnIsHCCL_SUCCESS)
{
    UT_COMM_CREATE_DEFAULT(comm);

    HcclResult ret = HcclCommDestroy(comm);
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

TEST_F(HcclCommDestroyTest, Ut_HcclCommDestroyV2_WhenCurrentDeviceDiffers_ExpectOnlyOwnerRemoved)
{
    ASSERT_EQ(hcclGroupDepth, 0);
    constexpr s32 ownerDeviceId = 1;
    const std::string group = "ut_sync_destroy_owner";
    auto& manager = hccl::CollCommMgr::GetInstance();
    auto& currentCtx = manager.opHcomInfos_[0];
    auto& ownerCtx = manager.opHcomInfos_[ownerDeviceId];
    ASSERT_EQ(currentCtx.opGroup2CommMap.count(group), 0U);
    ASSERT_EQ(ownerCtx.opGroup2CommMap.count(group), 0U);

    const bool currentWasUsed = currentCtx.isUsed;
    const bool ownerWasUsed = ownerCtx.isUsed;
    const bool currentWasInited = manager.baseCommInited_[0];
    const bool ownerWasInited = manager.baseCommInited_[ownerDeviceId];
    currentCtx.isUsed = ownerCtx.isUsed = true;
    manager.baseCommInited_[0] = manager.baseCommInited_[ownerDeviceId] = true;

    char commV2Token = 0;
    auto target = std::make_shared<hccl::hcclComm>(0, 0, group);
    target->collComm_ = std::make_unique<hccl::CollComm>(
        &commV2Token, 0, group, hccl::ManagerCallbacks{}, hccl::CollCommInitMode::simpleMode);
    target->collComm_->deviceLogicId_ = ownerDeviceId;
    ownerCtx.opGroup2CommMap.emplace(group, target);
    auto current = std::make_shared<hccl::hcclComm>(0, 0, group);
    currentCtx.opGroup2CommMap.emplace(group, current);

    MOCKER(HcclDeviceRefresh).stubs().with(outBound(0)).will(returnValue(HCCL_SUCCESS));
    MOCKER(hrtGetHcclV2Support).stubs().will(invoke(+[](bool* support) -> HcclResult {
        *support = true;
        return HCCL_SUCCESS;
    }));
    MOCKER(HcclGetDeviceId).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER(HcclGetThreadDeviceId).stubs().will(returnValue(0));
    MOCKER(HcclCommDestroyV2)
        .expects(once())
        .with(eq(static_cast<HcclComm>(&commV2Token)))
        .will(returnValue(HCCL_SUCCESS));

    EXPECT_EQ(HcclCommDestroy(target.get()), HCCL_SUCCESS);
    EXPECT_EQ(ownerCtx.opGroup2CommMap.count(group), 0U);
    auto iter = currentCtx.opGroup2CommMap.find(group);
    EXPECT_TRUE(iter != currentCtx.opGroup2CommMap.end() && iter->second == current);

    currentCtx.opGroup2CommMap.erase(group);
    ownerCtx.opGroup2CommMap.erase(group);
    currentCtx.isUsed = currentWasUsed;
    ownerCtx.isUsed = ownerWasUsed;
    manager.baseCommInited_[0] = currentWasInited;
    manager.baseCommInited_[ownerDeviceId] = ownerWasInited;
}

TEST_F(HcclCommDestroyTest, Ut_HcclOneSidedCommDestroy_When_CommNotFoundInMap_Expect_CleanupAndReinitSuccess)
{
    hrtSetDevice(0);
    const std::string commName = "ut_onesided_destroy_miss";
    /* 单 rank 不初始化 RA 网卡资源，UT 环境下无需额外 mock */
    const std::string clusterInfo = rank_table_910_1server_1rank.dump();
    HcclCommConfig commConfig;
    HcclCommConfigInit(&commConfig);
    commConfig.hcclBufferSize = 800;
    strcpy_s(commConfig.hcclCommName, COMM_NAME_MAX_LENGTH, commName.c_str());

    void* comm = nullptr;
    HcclResult ret = HcclCommInitClusterInfoMemConfig(const_cast<char*>(clusterInfo.c_str()), 0, &commConfig, &comm);
    ASSERT_EQ(ret, HCCL_SUCCESS);
    ASSERT_NE(comm, nullptr);

    const std::string group = static_cast<hccl::hcclComm*>(comm)->GetIdentifier();
    s32 deviceLogicId = -1;
    ASSERT_EQ(HcclDeviceRefresh(deviceLogicId), HCCL_SUCCESS);
    EXPECT_TRUE(IsCommNameExistInOneSidedComms(deviceLogicId, group));

    /* 模拟 opGroup2CommMap 中已无该通信域的异常场景 */
    {
        HcclOpInfoCtx& oneSidedHcom = GetOneSidedOpInfoCtx(deviceLogicId, group);
        std::lock_guard<std::mutex> lock(oneSidedHcom.opGroupMapMutex);
        EXPECT_EQ(oneSidedHcom.opGroup2CommMap.erase(group), 1U);
    }

    EXPECT_EQ(HcclCommDestroy(comm), HCCL_SUCCESS);
    EXPECT_FALSE(IsCommNameExistInOneSidedComms(deviceLogicId, group));

    /* 通信域名已释放，同名重建应成功 */
    void* commAgain = nullptr;
    ret = HcclCommInitClusterInfoMemConfig(const_cast<char*>(clusterInfo.c_str()), 0, &commConfig, &commAgain);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    if (commAgain != nullptr) {
        EXPECT_EQ(HcclCommDestroy(commAgain), HCCL_SUCCESS);
    }
}
