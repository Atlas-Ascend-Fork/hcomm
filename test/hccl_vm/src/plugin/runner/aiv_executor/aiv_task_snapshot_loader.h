/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AIV_TASK_SNAPSHOT_LOADER_H
#define AIV_TASK_SNAPSHOT_LOADER_H

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "aiv_task.h"

struct AivRuntimeBlockTaskSnapshot {
    uint32_t blockIdx{0};
    std::vector<std::shared_ptr<AivSim::AivTask>> scalarTasks;
    std::vector<std::shared_ptr<AivSim::AivTask>> mte2Tasks;
    std::vector<std::shared_ptr<AivSim::AivTask>> mte3Tasks;
};

// AIV 直驱 URMA 的一条 channel 虚拟流：与 producer 侧 SimUrmaChannelState 对应。
// 执行顺序 = 队列 FIFO 顺序；组边界、等待关系都由任务自身的成对信息表达，不再额外推导组号。
struct AivRuntimeUrmaChannelTaskSnapshot {
    // 硬件 channel handle：channel 的唯一标识（不再维护虚拟 queueId）。
    uint64_t channelHandle{0};
    std::vector<std::shared_ptr<AivSim::AivTask>> tasks;
};

struct AivRuntimeTaskSnapshot {
    std::string filePath;
    std::vector<AivRuntimeBlockTaskSnapshot> blocks;
    std::vector<AivRuntimeUrmaChannelTaskSnapshot> urmaChannels;
};

class AivTaskSnapshotLoader {
public:
    static bool LoadRuntimeTasks(
        uint64_t deviceId, uint64_t launchIndex, AivRuntimeTaskSnapshot& taskSnapshot,
        std::string* errorMessage = nullptr);

private:
    static void SetError(std::string* errorMessage, const std::string& message);
};

#endif // AIV_TASK_SNAPSHOT_LOADER_H
