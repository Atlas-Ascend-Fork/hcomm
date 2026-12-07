/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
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
#include <string>
#include <utility>
#include <vector>
#include "adapter_hccp_common.h"
#include "externalinput.h"
#include "sal_pub.h"

using HostIfInfos = std::vector<std::pair<std::string, hccl::HcclIpAddress>>;

// 选卡时的链路检测通过ioctl查询网卡flags，该检测为sal.cc内部实现，UT无法直接mock。
// 用例借助真实网卡状态覆盖选卡逻辑：回环网卡lo链路始终up；不存在的网卡名会使ioctl失败。
// 不能使用lo的别名（如lo:1）：别名未配置时并不存在，ioctl会失败。
class SalHostIpTest : public testing::Test {
protected:
    void SetUp() override
    {
        // 用例覆盖的是默认选卡路径。外部输入只在进程首次初始化时解析环境变量，这里清除显式的网卡配置后
        // 重新解析，避免选卡走显式配置路径（受同进程其他用例或运行环境遗留取值的影响）
        unsetenv("HCCL_IF_IP");
        unsetenv("HCCL_SOCKET_IFNAME");
        unsetenv("HCCL_SOCKET_FAMILY");
        ASSERT_EQ(ParseHcclIfIp(), HCCL_SUCCESS);
        ASSERT_EQ(ParseHcclSocketIfName(), HCCL_SUCCESS);
        ASSERT_EQ(ParseHcclSocketFamily(), HCCL_SUCCESS);
        ASSERT_TRUE(GetExternalInputMasterInfo().agentIp.IsInvalid());
        ASSERT_TRUE(GetExternalInputHcclControlIfIp().IsInvalid());
        ASSERT_TRUE(GetExternalInputHcclSocketIfName().configIfNames.empty());
    }

    void TearDown() override { GlobalMockObject::verify(); }

    // 地址形式为"ip%网卡名"，HcclIpAddress通过%后的内容记录网卡名
    static HostIfInfos MakeLoopbackIfInfos() { return {{"lo", hccl::HcclIpAddress("127.0.0.1%lo")}}; }
};

TEST_F(SalHostIpTest, Ut_GetLocalHostIP_When_DefaultConfigAndLinkUp_Expect_SelectLinkUpNic)
{
    HostIfInfos ifInfos = MakeLoopbackIfInfos();
    MOCKER(hrtGetHostIf).stubs().with(outBound(ifInfos), mockcpp::any()).will(returnValue(HCCL_SUCCESS));

    hccl::HcclIpAddress ip;
    EXPECT_EQ(GetLocalHostIP(ip), HCCL_SUCCESS);
    EXPECT_TRUE(ip == ifInfos.front().second);
}

TEST_F(SalHostIpTest, Ut_GetLocalHostIP_When_NoHostIf_Expect_ReturnNotFound)
{
    HostIfInfos ifInfos;
    MOCKER(hrtGetHostIf).stubs().with(outBound(ifInfos), mockcpp::any()).will(returnValue(HCCL_SUCCESS));

    hccl::HcclIpAddress ip;
    EXPECT_EQ(GetLocalHostIP(ip), HCCL_E_NOT_FOUND);
}

TEST_F(SalHostIpTest, Ut_GetLocalHostIP_When_LinkCheckFailedForAllNics_Expect_ReturnNotFound)
{
    // 唯一的候选网卡名不存在，链路状态查询失败会被跳过；所有候选网卡都不可用时返回HCCL_E_NOT_FOUND
    HostIfInfos ifInfos = {{"utNotExist0", hccl::HcclIpAddress("127.0.0.3%utNotExist0")}};
    MOCKER(hrtGetHostIf).stubs().with(outBound(ifInfos), mockcpp::any()).will(returnValue(HCCL_SUCCESS));

    hccl::HcclIpAddress ip;
    EXPECT_EQ(GetLocalHostIP(ip), HCCL_E_NOT_FOUND);
}

TEST_F(SalHostIpTest, Ut_GetLocalHostIP_When_FirstNicLinkCheckFailed_Expect_SwitchToNextNic)
{
    // 第一张网卡名不存在，链路状态查询失败，应跳过它并选中第二张链路up的回环网卡
    HostIfInfos ifInfos = {{"utNotExist0", hccl::HcclIpAddress("127.0.0.3%utNotExist0")}};
    HostIfInfos loopbackIfInfos = MakeLoopbackIfInfos();
    ifInfos.insert(ifInfos.end(), loopbackIfInfos.begin(), loopbackIfInfos.end());
    MOCKER(hrtGetHostIf).stubs().with(outBound(ifInfos), mockcpp::any()).will(returnValue(HCCL_SUCCESS));

    hccl::HcclIpAddress ip;
    EXPECT_EQ(GetLocalHostIP(ip), HCCL_SUCCESS);
    EXPECT_TRUE(ip == loopbackIfInfos.front().second);
}

TEST_F(SalHostIpTest, Ut_GetLocalHostIP_When_FirstNicIfNameIsEmpty_Expect_SwitchToNextNic)
{
    // 第一张网卡的地址未携带网卡名（没有%ifname），链路检测参数非法，应跳过它并选中第二张链路up的回环网卡
    HostIfInfos ifInfos = {{"utNic0", hccl::HcclIpAddress("127.0.0.4")}};
    HostIfInfos loopbackIfInfos = MakeLoopbackIfInfos();
    ifInfos.insert(ifInfos.end(), loopbackIfInfos.begin(), loopbackIfInfos.end());
    MOCKER(hrtGetHostIf).stubs().with(outBound(ifInfos), mockcpp::any()).will(returnValue(HCCL_SUCCESS));

    hccl::HcclIpAddress ip;
    EXPECT_EQ(GetLocalHostIP(ip), HCCL_SUCCESS);
    EXPECT_TRUE(ip == loopbackIfInfos.front().second);
}
