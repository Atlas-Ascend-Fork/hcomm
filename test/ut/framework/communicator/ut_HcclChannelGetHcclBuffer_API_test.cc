/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "hccl_api_base_test.h"
#include "hccl/hccl_channel.h"
#include "coll_comm.h"
#include "my_rank.h"
class HcclChannelGetHcclBufferTest : public BaseInit {
public:
    void SetUp() override
    {
        BaseInit::SetUp();
        UT_USE_RANK_TABLE_910_1SERVER_1RANK;
        UT_COMM_CREATE_DEFAULT(comm);
    }
    void TearDown() override
    {
        Ut_Comm_Destroy(comm);
        BaseInit::TearDown();
        GlobalMockObject::verify();
    }
};

TEST_F(HcclChannelGetHcclBufferTest, Ut_HcclChannelGetHcclBuffer_When_Params_Nullptr_Return_EPTR)
{
    // 测试接口入参为空指针的场景
    HcclResult ret = HcclChannelGetHcclBuffer(nullptr, 0, nullptr, nullptr);
    EXPECT_EQ(ret, HCCL_E_PTR);

    ret = HcclChannelGetHcclBuffer(comm, 0, nullptr, nullptr);
    EXPECT_EQ(ret, HCCL_E_PTR);

    char* buffer[1];
    ret = HcclChannelGetHcclBuffer(comm, 0, (void**)&buffer, nullptr);
    EXPECT_EQ(ret, HCCL_E_PTR);
}

TEST_F(HcclChannelGetHcclBufferTest, Ut_HcclChannelGetHcclBuffer_When_V2CollCommNull_Expect_OuterFuncNameLog)
{
    auto fakeComm = std::make_shared<hccl::hcclComm>(0, 0, "ut_channel_buf_v2");
    void* buffer = nullptr;
    uint64_t size = 0;

    MOCKER(hrtGetHcclV2Support).stubs().will(invoke(+[](bool* support) -> HcclResult {
        *support = true;
        return HCCL_SUCCESS;
    }));

    testing::internal::CaptureStdout();
    HcclResult ret = HcclChannelGetHcclBuffer(fakeComm.get(), 0, &buffer, &size);
    std::string output = testing::internal::GetCapturedStdout();
    GlobalMockObject::verify();

    EXPECT_EQ(ret, HCCL_E_PTR);
    EXPECT_NE(output.find("[HcclChannelGetHcclBuffer]errNo["), std::string::npos);
    EXPECT_EQ(output.find("operator()"), std::string::npos);
}

TEST_F(HcclChannelGetHcclBufferTest, Ut_HcclChannelGetRemoteMems_When_V2CollCommNull_Expect_OuterFuncNameLog)
{
    auto fakeComm = std::make_shared<hccl::hcclComm>(0, 0, "ut_channel_rmt_v2");
    uint32_t memNum = 0;
    CommMem* remoteMems = nullptr;
    char** memTags = nullptr;

    MOCKER(hrtGetHcclV2Support).stubs().will(invoke(+[](bool* support) -> HcclResult {
        *support = true;
        return HCCL_SUCCESS;
    }));

    testing::internal::CaptureStdout();
    HcclResult ret = HcclChannelGetRemoteMems(fakeComm.get(), 0, &memNum, &remoteMems, &memTags);
    std::string output = testing::internal::GetCapturedStdout();
    GlobalMockObject::verify();

    EXPECT_EQ(ret, HCCL_E_PTR);
    EXPECT_NE(output.find("[HcclChannelGetRemoteMems]errNo["), std::string::npos);
    EXPECT_EQ(output.find("operator()"), std::string::npos);
}

TEST_F(HcclChannelGetHcclBufferTest, Ut_HcclChannelGetHcclBuffer_When_V2MyRankNullOrFail_Expect_OuterFuncNameLog)
{
    auto fakeComm = std::make_shared<hccl::hcclComm>(0, 0, "ut_channel_buf_v2_rank");
    hccl::CollComm collComm(
        nullptr, 0, "ut_channel_buf_v2_rank", hccl::ManagerCallbacks{}, hccl::CollCommInitMode::simpleMode);
    hccl::MyRank myRank(nullptr, 0, collComm.GetCommConfig(), hccl::ManagerCallbacks{}, nullptr, nullptr);
    void* buffer = nullptr;
    uint64_t size = 0;

    MOCKER(hrtGetHcclV2Support).stubs().will(invoke(+[](bool* support) -> HcclResult {
        *support = true;
        return HCCL_SUCCESS;
    }));
    MOCKER_CPP(&hccl::hcclComm::GetCollComm).stubs().will(returnValue(&collComm));
    MOCKER_CPP(&hccl::CollComm::GetMyRank).stubs().will(returnValue(static_cast<hccl::MyRank*>(nullptr)));

    testing::internal::CaptureStdout();
    HcclResult nullRankRet = HcclChannelGetHcclBuffer(fakeComm.get(), 0, &buffer, &size);
    std::string nullRankOut = testing::internal::GetCapturedStdout();
    EXPECT_EQ(nullRankRet, HCCL_E_PTR);
    EXPECT_NE(nullRankOut.find("[HcclChannelGetHcclBuffer]errNo["), std::string::npos);
    EXPECT_EQ(nullRankOut.find("operator()"), std::string::npos);
    GlobalMockObject::verify();

    MOCKER(hrtGetHcclV2Support).stubs().will(invoke(+[](bool* support) -> HcclResult {
        *support = true;
        return HCCL_SUCCESS;
    }));
    MOCKER_CPP(&hccl::hcclComm::GetCollComm).stubs().will(returnValue(&collComm));
    MOCKER_CPP(&hccl::CollComm::GetMyRank).stubs().will(returnValue(&myRank));
    MOCKER_CPP(&hccl::MyRank::ChannelGetHcclBuffer).stubs().will(returnValue(HCCL_E_INTERNAL));

    testing::internal::CaptureStdout();
    HcclResult failRet = HcclChannelGetHcclBuffer(fakeComm.get(), 0, &buffer, &size);
    std::string failOut = testing::internal::GetCapturedStdout();
    GlobalMockObject::verify();

    EXPECT_EQ(failRet, HCCL_E_INTERNAL);
    EXPECT_NE(failOut.find("[HcclChannelGetHcclBuffer]call trace: hcclRet ->"), std::string::npos);
    EXPECT_EQ(failOut.find("operator()"), std::string::npos);
}

TEST_F(HcclChannelGetHcclBufferTest, Ut_HcclChannelGetRemoteMems_When_V2MyRankNullOrFail_Expect_OuterFuncNameLog)
{
    auto fakeComm = std::make_shared<hccl::hcclComm>(0, 0, "ut_channel_rmt_v2_rank");
    hccl::CollComm collComm(
        nullptr, 0, "ut_channel_rmt_v2_rank", hccl::ManagerCallbacks{}, hccl::CollCommInitMode::simpleMode);
    hccl::MyRank myRank(nullptr, 0, collComm.GetCommConfig(), hccl::ManagerCallbacks{}, nullptr, nullptr);
    uint32_t memNum = 0;
    CommMem* remoteMems = nullptr;
    char** memTags = nullptr;

    MOCKER(hrtGetHcclV2Support).stubs().will(invoke(+[](bool* support) -> HcclResult {
        *support = true;
        return HCCL_SUCCESS;
    }));
    MOCKER_CPP(&hccl::hcclComm::GetCollComm).stubs().will(returnValue(&collComm));
    MOCKER_CPP(&hccl::CollComm::GetMyRank).stubs().will(returnValue(static_cast<hccl::MyRank*>(nullptr)));

    testing::internal::CaptureStdout();
    HcclResult nullRankRet = HcclChannelGetRemoteMems(fakeComm.get(), 0, &memNum, &remoteMems, &memTags);
    std::string nullRankOut = testing::internal::GetCapturedStdout();
    EXPECT_EQ(nullRankRet, HCCL_E_PTR);
    EXPECT_NE(nullRankOut.find("[HcclChannelGetRemoteMems]errNo["), std::string::npos);
    EXPECT_EQ(nullRankOut.find("operator()"), std::string::npos);
    GlobalMockObject::verify();

    MOCKER(hrtGetHcclV2Support).stubs().will(invoke(+[](bool* support) -> HcclResult {
        *support = true;
        return HCCL_SUCCESS;
    }));
    MOCKER_CPP(&hccl::hcclComm::GetCollComm).stubs().will(returnValue(&collComm));
    MOCKER_CPP(&hccl::CollComm::GetMyRank).stubs().will(returnValue(&myRank));
    MOCKER_CPP(static_cast<HcclResult (hccl::MyRank::*)(ChannelHandle, uint32_t*, CommMem**, char***) const>(
                   &hccl::MyRank::ChannelGetRemoteMems))
        .stubs()
        .will(returnValue(HCCL_E_INTERNAL));

    testing::internal::CaptureStdout();
    HcclResult failRet = HcclChannelGetRemoteMems(fakeComm.get(), 0, &memNum, &remoteMems, &memTags);
    std::string failOut = testing::internal::GetCapturedStdout();
    GlobalMockObject::verify();

    EXPECT_EQ(failRet, HCCL_E_INTERNAL);
    EXPECT_NE(failOut.find("[HcclChannelGetRemoteMems]call trace: hcclRet ->"), std::string::npos);
    EXPECT_EQ(failOut.find("operator()"), std::string::npos);
}
