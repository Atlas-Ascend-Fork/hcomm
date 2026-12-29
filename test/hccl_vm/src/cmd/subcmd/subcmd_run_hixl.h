/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef HCCL_VM_RUN_HIXL_COMMAND_H
#define HCCL_VM_RUN_HIXL_COMMAND_H

#include <chrono>
#include <cstdint>
#include <string>
#include <vector>
#include "cmd_base.h"

namespace HcclSim {
int HixlWorkloadExitCode(int status);
bool WaitForHixlValidationResult(const std::string& path, std::chrono::milliseconds timeout);

class RunHixlCommand : public CommandBase {
public:
    static std::string StaticName() { return "run-hixl"; }
    void Setup(CLI::App& app) override;
    int ExitCode() const override { return exitCode_; }

private:
    void Execute(CLI::App& app);
    void ExecuteWorkload(const std::vector<std::string>& workload);

    std::string configClusterName_;
    std::string topoMetaName_;
    uint32_t level_ = 2U;
    bool validateTasks_ = false;
    int exitCode_ = 0;
};
} // namespace HcclSim
#endif
