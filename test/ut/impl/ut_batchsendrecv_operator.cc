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
#include <memory>
#include <string>
#include <vector>
#define private public
#define protected public
#include "batchsendrecv_operator.h"
#include "coll_alg_operator.h"
#include "topo_matcher.h"
#include "alg_configurator.h"
#include "ccl_buffer_manager.h"
#include "coll_alg_param.h"
#include "coll_alg_utils.h"
#include "workflow.h"
#include "stream_utils.h"
#undef private
#undef protected

using namespace hccl;

namespace {
constexpr u32 RANK_SIZE_TWO = 2;
constexpr u64 TEST_CCL_BUFFER_SIZE = 1 * 1024 * 1024;
const std::string TEST_TAG = "BatchSendRecv_0";
} // namespace

class BatchSendRecvOperatorTest : public testing::Test {
protected:
    void SetUp() override
    {
        HcclTopoAttr topoAttr;
        topoAttr.deviceType = DevType::DEV_TYPE_910B;
        topoAttr.userRank = 0;
        topoAttr.userRankSize = RANK_SIZE_TWO;
        topoAttr.serverNum = RANK_SIZE_TWO;
        topoAttr.superPodNum = RANK_SIZE_TWO;
        topoAttr.useSuperPodMode = false;
        topoAttr.meshAggregationRankSize = 1;
        HcclAlgoAttr algoAttr;
        algConfigurator = std::make_unique<AlgConfigurator>(algoAttr, topoAttr);
        cclBufferManager.InitCCLbuffer(TEST_CCL_BUFFER_SIZE, TEST_CCL_BUFFER_SIZE);
        topoMatcher = std::make_unique<TopoMatcher>(
            commPlaneRanks, isBridgeVector, topoInfo, algoInfo, externalEnable, serverAndsuperPodToRank);
        op = std::make_unique<BatchSendRecvOperator>(algConfigurator.get(), cclBufferManager, nullptr, topoMatcher);
    }

    std::unique_ptr<AlgConfigurator> algConfigurator;
    CCLBufferManager cclBufferManager;
    HcclTopoInfo topoInfo;
    HcclAlgoInfo algoInfo;
    HcclExternalEnable externalEnable;
    std::vector<std::vector<std::vector<u32>>> commPlaneRanks;
    std::vector<bool> isBridgeVector;
    std::vector<std::vector<std::vector<u32>>> serverAndsuperPodToRank;
    std::unique_ptr<TopoMatcher> topoMatcher;
    std::unique_ptr<BatchSendRecvOperator> op;
};

/* 普通算法 + capture：newTag 保持原形态，不追加算法后缀 */
TEST_F(BatchSendRecvOperatorTest, Ut_SelectAlg_CaptureDefault_ExpectNoSuffix)
{
    OpParam param;
    param.aicpuUnfoldMode = true;
    param.isCapture = true;
    std::string algName;
    std::string newTag;

    EXPECT_EQ(op->SelectAlg(TEST_TAG, param, algName, newTag), HCCL_SUCCESS);
    EXPECT_EQ(algName, "BatchSendRecv");
    EXPECT_EQ(newTag, TEST_TAG + "_device");
}

/* Group 算法 + capture：newTag 追加 _Group，避免与普通算法复用同一份资源 */
TEST_F(BatchSendRecvOperatorTest, Ut_SelectAlg_CaptureGroup_ExpectGroupSuffix)
{
    OpParam param;
    param.aicpuUnfoldMode = true;
    param.isCapture = true;
    param.isGroupMode = true;
    std::string algName;
    std::string newTag;

    EXPECT_EQ(op->SelectAlg(TEST_TAG, param, algName, newTag), HCCL_SUCCESS);
    EXPECT_EQ(algName, "BatchSendRecvGroup");
    EXPECT_EQ(newTag, TEST_TAG + "_Group_device");
}

/* Retry 算法 + capture：newTag 追加 _Retry */
TEST_F(BatchSendRecvOperatorTest, Ut_SelectAlg_CaptureRetry_ExpectRetrySuffix)
{
    op->retryEnable_ = true;
    OpParam param;
    param.aicpuUnfoldMode = true;
    param.isCapture = true;
    std::string algName;
    std::string newTag;

    EXPECT_EQ(op->SelectAlg(TEST_TAG, param, algName, newTag), HCCL_SUCCESS);
    EXPECT_EQ(algName, "BatchSendRecvRetry");
    EXPECT_EQ(newTag, TEST_TAG + "_Retry_device");
}

/* Retry 优先于 Group：后缀与 algName 保持一致 */
TEST_F(BatchSendRecvOperatorTest, Ut_SelectAlg_CaptureRetryAndGroup_ExpectRetryPriority)
{
    op->retryEnable_ = true;
    OpParam param;
    param.aicpuUnfoldMode = true;
    param.isCapture = true;
    param.isGroupMode = true;
    std::string algName;
    std::string newTag;

    EXPECT_EQ(op->SelectAlg(TEST_TAG, param, algName, newTag), HCCL_SUCCESS);
    EXPECT_EQ(algName, "BatchSendRecvRetry");
    EXPECT_EQ(newTag, TEST_TAG + "_Retry_device");
}

/* 非 capture（eager）：即使算法不同也不追加后缀，保持原有 tag 形态 */
TEST_F(BatchSendRecvOperatorTest, Ut_SelectAlg_NonCaptureGroup_ExpectNoSuffix)
{
    OpParam param;
    param.aicpuUnfoldMode = true;
    param.isCapture = false;
    param.isGroupMode = true;
    std::string algName;
    std::string newTag;

    EXPECT_EQ(op->SelectAlg(TEST_TAG, param, algName, newTag), HCCL_SUCCESS);
    EXPECT_EQ(algName, "BatchSendRecvGroup");
    EXPECT_EQ(newTag, TEST_TAG + "_device");
}

/* host 模式 + capture + Group：后缀位于 _host 之前 */
TEST_F(BatchSendRecvOperatorTest, Ut_SelectAlg_CaptureGroupHostMode_ExpectHostSuffix)
{
    OpParam param;
    param.aicpuUnfoldMode = false;
    param.isCapture = true;
    param.isGroupMode = true;
    std::string algName;
    std::string newTag;

    EXPECT_EQ(op->SelectAlg(TEST_TAG, param, algName, newTag), HCCL_SUCCESS);
    EXPECT_EQ(algName, "BatchSendRecvGroup");
    EXPECT_EQ(newTag, TEST_TAG + "_Group_host");
}
