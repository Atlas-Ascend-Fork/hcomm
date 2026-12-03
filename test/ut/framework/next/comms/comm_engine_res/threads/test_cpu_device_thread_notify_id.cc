/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>
#define private public
#include "cpu_device_thread.h"
#undef private

using namespace hccl;

class CpuDeviceThreadNotifyIdTest : public testing::Test {};

TEST_F(CpuDeviceThreadNotifyIdTest, Ut_GetDfxNotifyId_When_InRange_Expect_Hit)
{
    CpuDeviceThread thread("test_comm", 0, 0);
    const uint32_t ids[3] = {11U, 22U, 33U};
    thread.SetNotifyIds(3U, ids);

    uint32_t id = 0;
    EXPECT_EQ(HCCL_SUCCESS, thread.GetDfxNotifyId(1U, id));
    EXPECT_EQ(22U, id);
}

TEST_F(CpuDeviceThreadNotifyIdTest, Ut_GetDfxNotifyId_When_OutOfRange_Expect_ParaError)
{
    CpuDeviceThread thread("test_comm", 0, 0);
    const uint32_t ids[2] = {11U, 22U};
    thread.SetNotifyIds(2U, ids);

    uint32_t id = 0;
    EXPECT_EQ(HCCL_E_PARA, thread.GetDfxNotifyId(2U, id));
}

TEST_F(CpuDeviceThreadNotifyIdTest, Ut_SetNotifyIds_When_ZeroNum_Expect_TableCleared)
{
    CpuDeviceThread thread("test_comm", 0, 0);
    const uint32_t ids[2] = {11U, 22U};
    thread.SetNotifyIds(2U, ids);
    thread.SetNotifyIds(0U, nullptr);

    uint32_t id = 0;
    EXPECT_EQ(HCCL_E_PARA, thread.GetDfxNotifyId(0U, id));
}

TEST_F(CpuDeviceThreadNotifyIdTest, Ut_SetNotifyIds_When_NullIds_Expect_TableCleared)
{
    CpuDeviceThread thread("test_comm", 0, 0);
    const uint32_t ids[2] = {11U, 22U};
    thread.SetNotifyIds(2U, ids);
    thread.SetNotifyIds(2U, nullptr);

    uint32_t id = 0;
    EXPECT_EQ(HCCL_E_PARA, thread.GetDfxNotifyId(0U, id));
}

TEST_F(CpuDeviceThreadNotifyIdTest, Ut_SetNotifyIds_When_Replaced_Expect_NewTableUsed)
{
    CpuDeviceThread thread("test_comm", 0, 0);
    const uint32_t first[1] = {7U};
    const uint32_t second[3] = {8U, 9U, 10U};
    thread.SetNotifyIds(1U, first);
    thread.SetNotifyIds(3U, second);

    uint32_t id = 0;
    EXPECT_EQ(HCCL_SUCCESS, thread.GetDfxNotifyId(2U, id));
    EXPECT_EQ(10U, id);
}
