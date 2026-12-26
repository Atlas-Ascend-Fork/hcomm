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

#include "mirror_task_manager_lite.h"

namespace Hccl {

class MirrorTaskManagerLiteTest : public testing::Test {
protected:
    void TearDown() override { GlobalMockObject::verify(); }
};

TEST_F(MirrorTaskManagerLiteTest, Ut_GetTaskInfo_When_StreamNotExist_Expect_Nullptr)
{
    MirrorTaskManagerLite manager;
    EXPECT_EQ(manager.GetQueue(0), nullptr);
    EXPECT_EQ(manager.GetTaskInfo(0, 0), nullptr);
}

TEST_F(MirrorTaskManagerLiteTest, Ut_GetTaskInfo_When_TaskNotExist_Expect_Nullptr)
{
    MirrorTaskManagerLite manager;
    TaskParam taskParam{};
    auto taskInfo = std::make_unique<TaskInfo>(1, 100, 0, taskParam);
    manager.AddTaskInfo(std::move(taskInfo));

    // 队列非空但 taskId 未命中：Find 返回 end 哨兵，应直接返回 nullptr，不得解引用 end
    EXPECT_EQ(manager.GetTaskInfo(1, 200), nullptr);
    // 已入队的 taskId 仍能正常命中
    EXPECT_NE(manager.GetTaskInfo(1, 100), nullptr);
    // 队列清空后：即使之前存在该 taskId，也应因 IsEmpty 分支直接返回 nullptr
    manager.GetQueue(1)->PopFront();
    EXPECT_EQ(manager.GetTaskInfo(1, 100), nullptr);
}

} // namespace Hccl
