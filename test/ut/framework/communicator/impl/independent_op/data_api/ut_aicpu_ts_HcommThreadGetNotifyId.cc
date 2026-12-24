/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "comm_engine/thread/device/aicpu_ts_primitives_c_adpt_pub.h"
#include "ut_aicpu_ts_base.h"

using namespace hccl;

class UtAicpuTsHcommThreadGetNotifyId : public UtAicpuTsBase {
protected:
    static void SetUpTestCase() { std::cout << "UtAicpuTsHcommThreadGetNotifyId tests set up." << std::endl; }

    static void TearDownTestCase() { std::cout << "UtAicpuTsHcommThreadGetNotifyId tests tear down." << std::endl; }

    virtual void SetUp() override
    {
        std::cout << "A Test case in UtAicpuTsHcommThreadGetNotifyId SetUP" << std::endl;
        UtAicpuTsBase::SetUp();
    }

    virtual void TearDown() override
    {
        UtAicpuTsBase::TearDown();
        std::cout << "A Test case in UtAicpuTsHcommThreadGetNotifyId TearDown" << std::endl;
    }

    uint32_t notifyId{0};
};

// 正常取 notifyId / notifyIdx 越界
TEST_F(UtAicpuTsHcommThreadGetNotifyId, Ut_HcommThreadGetNotifyId_When_ScenarioGroup_Expect_Return)
{
    ASSERT_NE(mainDevThread->GetNotify(0), nullptr);
    EXPECT_EQ(HcommThreadGetNotifyId(thread, 0, &notifyId), HCCL_SUCCESS);
    EXPECT_EQ(notifyId, mainDevThread->GetNotify(0)->notifyId_);

    // GetNotify 越界返回 nullptr，必须在解引用前拦下
    ASSERT_EQ(mainDevThread->GetNotify(mainDevThread->GetNotifyNum()), nullptr);
    EXPECT_EQ(HcommThreadGetNotifyId(thread, mainDevThread->GetNotifyNum(), &notifyId), HCCL_E_PTR);
}
