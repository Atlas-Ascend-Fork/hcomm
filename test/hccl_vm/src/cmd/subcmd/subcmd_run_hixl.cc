/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "subcmd_run_hixl.h"

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <optional>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <utility>

#include "cmd_base_utils.h"
#include "cmd_cluster_model_utils.h"
#include "operation_data/operation_data_ops.h"
#include "runtime_state/db_sim_runner_ops.h"
#include "runtime_state/db_sim_runner_common.h"
#include "sim_common_api.h"
#include "sim_log.h"
#include "store_sim_resource_root.h"
#include "store_sim_run_mode.h"

namespace HcclSim {
namespace {
    // Restore the caller's environment on every return, including partial startup.
    class HixlRunScope {
    public:
        explicit HixlRunScope(int& exitCode) : exitCode_(exitCode)
        {
            for (const char* name :
                 {"LD_PRELOAD", "HCCL_VM_LEVEL", "HCCL_VM_VALIDATE_TASKS", "HCCL_VM_VALIDATE_RESULT_PATH",
                  "HCCL_VM_VALIDATE_EXPECTATION_PATH"}) {
                const char* value = std::getenv(name);
                environment_.emplace_back(
                    name, value == nullptr ? std::nullopt : std::make_optional(std::string(value)));
            }
            unsetenv("HCCL_VM_VALIDATE_TASKS");
            unsetenv("HCCL_VM_VALIDATE_RESULT_PATH");
            unsetenv("HCCL_VM_VALIDATE_EXPECTATION_PATH");
        }

        ~HixlRunScope()
        {
            for (const auto& [name, value] : environment_) {
                if (value.has_value()) {
                    setenv(name.c_str(), value->c_str(), 1);
                } else {
                    unsetenv(name.c_str());
                }
            }
            if (runnerStarted_ && ExitRunnerPlugin() != HcclVmResult::HCCL_SIM_SUCCESS && exitCode_ == 0) {
                exitCode_ = 1;
            }
            if (started_ && HcclVmExit() != HcclVmResult::HCCL_SIM_SUCCESS && exitCode_ == 0) {
                exitCode_ = 1;
            }
        }

        void MarkStarted() { started_ = true; }
        void MarkRunnerStarted() { runnerStarted_ = true; }

    private:
        int& exitCode_;
        bool started_ = false;
        bool runnerStarted_ = false;
        std::vector<std::pair<std::string, std::optional<std::string>>> environment_;
    };
} // namespace

int HixlWorkloadExitCode(int status)
{
    if (status == -1) {
        return 1;
    }
    if (WIFEXITED(status)) {
        return WEXITSTATUS(status);
    }
    return WIFSIGNALED(status) ? 128 + WTERMSIG(status) : 1;
}

bool WaitForHixlValidationResult(const std::string& path, std::chrono::milliseconds timeout)
{
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    do {
        std::ifstream input(path);
        std::string result;
        if (input >> result) {
            return result == "PASS";
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    } while (std::chrono::steady_clock::now() < deadline);
    return false;
}

void RunHixlCommand::Setup(CLI::App& app)
{
    auto* command
        = app.add_subcommand("run-hixl", "运行真实 HiXL workload，使用 Level 2 Proxy，可选 Runner/Checker 验证");
    command->add_option("configFile", configClusterName_, "Ascend950 集群拓扑配置名")
        ->required()
        ->check(GenerateClusterTopo);
    command->add_option("--level", level_, "模拟等级，仅支持 2，默认 2")->check(CLI::IsMember({2U}));
    command->add_option("--topo-meta", topoMetaName_, "通信域拓扑元数据配置名，例如 112")->required();
    command->add_flag("--validate-tasks", validateTasks_, "启用 Runner/Checker 任务及数据一致性验证");
    // Stop parsing HCCL-VM options at the workload executable. Its flags belong to it.
    command->prefix_command();
    command->callback([this, &app]() {
        Execute(app);
    });
}

void RunHixlCommand::Execute(CLI::App& app)
{
    exitCode_ = 1;
#ifdef HCCLVM_LEVEL1_ONLY
    HCCL_VM_ERROR("run-hixl requires a full build with Level 2 support");
    return;
#endif
    if (g_hcclVmBashFlag) {
        HCCL_VM_ERROR("run-hixl must be executed outside an HCCL-VM sub-bash");
        return;
    }
    const auto workload = app.get_subcommand("run-hixl")->remaining();
    if (workload.empty() || workload.front().empty() || workload.front().front() == '-') {
        HCCL_VM_ERROR("run-hixl requires a workload executable; --check-only/--estimate are not supported");
        return;
    }
    g_hcclVmLevel = level_;
    if (sim::operation::EnsureProcessStorageSession() != 0) {
        HCCL_VM_ERROR("Failed to initialize simulation database");
        return;
    }
    ExecuteWorkload(workload);
    if (exitCode_ == 0 && validateTasks_) {
        // 脚本使用的稳定命令行成功结果，不受日志级别过滤。
        std::cout << "PASS HCOMM Runner/Checker task validation" << std::endl;
    }
}

void RunHixlCommand::ExecuteWorkload(const std::vector<std::string>& workload)
{
    HixlRunScope scope(exitCode_);
    std::string resultPath;
    if (validateTasks_) {
        const auto root = sim::SimResourceRoot::GetInstance().GetRoot();
        resultPath = root + "/hcomm_validation.status";
        const auto expectationPath = root + "/hcomm_validation_expectation.json";
        if (setenv("HCCL_VM_VALIDATE_TASKS", "1", 1) != 0
            || setenv("HCCL_VM_VALIDATE_RESULT_PATH", resultPath.c_str(), 1) != 0
            || setenv("HCCL_VM_VALIDATE_EXPECTATION_PATH", expectationPath.c_str(), 1) != 0) {
            return;
        }
        (void)unlink(resultPath.c_str());
        (void)unlink(expectationPath.c_str());
    }
    const auto clusterDir = InstallPath::ResolveToInstallRoot("config/network/cluster/" + configClusterName_);
    if (LinkTopoFile(clusterDir) != HcclVmResult::HCCL_SIM_SUCCESS) {
        HCCL_VM_ERROR("Failed to link topology for run-hixl");
        return;
    }
    g_hcclVmRunMode = sim::RUN_MODE_NORMAL;
    if (!sim::runtime::SetRunMode(g_hcclVmRunMode)) {
        return;
    }
    scope.MarkStarted();
    if (InitHvmEnv(clusterDir, level_, false) != HcclVmResult::HCCL_SIM_HOST_SUCCESS_CMD) {
        HCCL_VM_ERROR("Failed to initialize HiXL simulation environment");
        return;
    }
    if (validateTasks_ && InstallUserPlugin("@checker") != HcclVmResult::HCCL_SIM_HOST_SUCCESS_CMD) {
        HCCL_VM_ERROR("Failed to start checker for HiXL validation");
        return;
    }
    // Runner is needed for real transfers even when post-run validation is disabled.
    if (InstallUserPlugin("@runner") != HcclVmResult::HCCL_SIM_HOST_SUCCESS_CMD) {
        HCCL_VM_ERROR("Failed to start runner for HiXL");
        return;
    }
    scope.MarkRunnerStarted();
    TopoMeta topology{};
    if (!ParseYamlTopo(topoMetaName_, topology) || !sim::runtime::RefreshTopoMetaConfig(topoMetaName_, &topology)
        || InitHvmCommEnv(topology, topoMetaName_, level_) != HcclVmResult::HCCL_SIM_HOST_SUCCESS_CMD) {
        HCCL_VM_ERROR("Failed to initialize communication domain from topo meta {}", topoMetaName_);
        return;
    }
    const auto libDir = "lib/" + GetArchStr() + "/";
    const auto preload = InstallPath::ResolveToInstallRoot(libDir + "libhccl_proxy_level0.so") + ":"
                         + InstallPath::ResolveToInstallRoot(libDir + "libhccl_proxy_level2.so");
    if (setenv("LD_PRELOAD", preload.c_str(), 1) != 0 || setenv("HCCL_VM_LEVEL", "2", 1) != 0) {
        return;
    }
    CstyleCmd command(workload);
    HCCL_VM_INFO("run-hixl executing: {}", command.cmd());
    exitCode_ = HixlWorkloadExitCode(std::system(command.cmd().c_str()));
    if (exitCode_ != 0) {
        HCCL_VM_ERROR("HiXL workload failed, exit code={}", exitCode_);
        return;
    }
    if (validateTasks_) {
        const auto sent = HcclPluginManager::GetInstance().SendMessageToPlugin("checker", "validate_hcomm");
        if (sent != HcclVmResult::HCCL_SIM_SUCCESS
            || !WaitForHixlValidationResult(resultPath, std::chrono::seconds(30))) {
            HCCL_VM_ERROR("HCOMM Runner/Checker validation failed or timed out");
            exitCode_ = 1;
        }
    }
}

static inline CommandAutoRegister<RunHixlCommand> g_run_hixl_cmd_reg{};
} // namespace HcclSim
