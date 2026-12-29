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
#include <mockcpp/mockcpp.hpp>

#include <string>
#include <vector>

#include "adapter_hccp_common.h"
#include "multi_qpInfo_manager.h"

using namespace hccl;

namespace {
std::string gHccnCfgMode;
std::string gHccnCfgCount;
std::string gHccnCfgPorts;
} // namespace

HcclResult StubHrtRaGetHccnCfgByKey(s32 networkMode, u32 devicePhyId, enum HccnCfgKeyT key, std::string& value)
{
    (void)networkMode;
    (void)devicePhyId;
    switch (key) {
        case HccnCfgKeyT::HCCN_UDP_PORT_MODE:
            value = gHccnCfgMode;
            break;
        case HccnCfgKeyT::HCCN_MULTI_QP_COUNT:
            value = gHccnCfgCount;
            break;
        case HccnCfgKeyT::HCCN_MULTI_QP_UDP_PORTS:
            value = gHccnCfgPorts;
            break;
        default:
            value.clear();
            break;
    }
    return HCCL_SUCCESS;
}

class MultiQpInfoManagerTest : public testing::Test {
protected:
    virtual void SetUp()
    {
        gHccnCfgMode = "multi_qp";
        gHccnCfgCount = "2";
        gHccnCfgPorts.clear();
    }
    virtual void TearDown() { GlobalMockObject::verify(); }
};

// 覆盖 DevMulPorts 空段分支：首段为空时立即返回参数错误
TEST_F(MultiQpInfoManagerTest, DevMulPorts_LeadingEmptySegment)
{
    gHccnCfgPorts = ",1000";
    MOCKER(HrtRaGetHccnCfg).stubs().will(invoke(StubHrtRaGetHccnCfgByKey));

    DevCfgMulQpInfoCache cache(NICDeployment::NIC_DEPLOYMENT_HOST, 0);
    EXPECT_EQ(cache.Init(), HcclResult::HCCL_E_PARA);
    EXPECT_FALSE(cache.IsAvailable());
}

// 覆盖 DevMulPorts 空段分支：中间段为空时立即返回参数错误
TEST_F(MultiQpInfoManagerTest, DevMulPorts_MiddleEmptySegment)
{
    gHccnCfgPorts = "1000,,2000";
    MOCKER(HrtRaGetHccnCfg).stubs().will(invoke(StubHrtRaGetHccnCfgByKey));

    DevCfgMulQpInfoCache cache(NICDeployment::NIC_DEPLOYMENT_HOST, 0);
    EXPECT_EQ(cache.Init(), HcclResult::HCCL_E_PARA);
    EXPECT_FALSE(cache.IsAvailable());
}

// 覆盖 DevMulPorts 尾随分隔符分支：末段为空时返回参数错误，不再解析空串
TEST_F(MultiQpInfoManagerTest, DevMulPorts_TrailingSeparator)
{
    gHccnCfgPorts = "1000,";
    MOCKER(HrtRaGetHccnCfg).stubs().will(invoke(StubHrtRaGetHccnCfgByKey));

    DevCfgMulQpInfoCache cache(NICDeployment::NIC_DEPLOYMENT_HOST, 0);
    EXPECT_EQ(cache.Init(), HcclResult::HCCL_E_PARA);
    EXPECT_FALSE(cache.IsAvailable());
}

// 覆盖 DevMulPorts 末段合法分支：末段经 DevStrToUint16 校验后入队
TEST_F(MultiQpInfoManagerTest, DevMulPorts_ValidLastSegment)
{
    gHccnCfgPorts = "1000,2000";
    MOCKER(HrtRaGetHccnCfg).stubs().will(invoke(StubHrtRaGetHccnCfgByKey));

    DevCfgMulQpInfoCache cache(NICDeployment::NIC_DEPLOYMENT_HOST, 0);
    EXPECT_EQ(cache.Init(), HcclResult::HCCL_SUCCESS);
    EXPECT_TRUE(cache.IsAvailable());

    MulQpSourcePorts ports;
    EXPECT_EQ(cache.GetSpecialSourcePortsByIpPair(ports), HcclResult::HCCL_SUCCESS);
    ASSERT_EQ(ports.size(), 2U);
    EXPECT_EQ(ports[0], 1000);
    EXPECT_EQ(ports[1], 2000);
}

// 覆盖 DevMulPorts 末段非法分支：末段非数字时返回参数错误，不抛异常
TEST_F(MultiQpInfoManagerTest, DevMulPorts_InvalidLastSegment)
{
    gHccnCfgPorts = "1000,abc";
    MOCKER(HrtRaGetHccnCfg).stubs().will(invoke(StubHrtRaGetHccnCfgByKey));

    DevCfgMulQpInfoCache cache(NICDeployment::NIC_DEPLOYMENT_HOST, 0);
    EXPECT_EQ(cache.Init(), HcclResult::HCCL_E_PARA);
    EXPECT_FALSE(cache.IsAvailable());
}

// 覆盖 DevMulPorts 末段越界分支：末段超过 uint16 范围时返回参数错误
TEST_F(MultiQpInfoManagerTest, DevMulPorts_LastSegmentOutOfRange)
{
    gHccnCfgPorts = "1000,65536";
    MOCKER(HrtRaGetHccnCfg).stubs().will(invoke(StubHrtRaGetHccnCfgByKey));

    DevCfgMulQpInfoCache cache(NICDeployment::NIC_DEPLOYMENT_HOST, 0);
    EXPECT_EQ(cache.Init(), HcclResult::HCCL_E_PARA);
    EXPECT_FALSE(cache.IsAvailable());
}
