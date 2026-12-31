/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * See the License in the specific file packaged with this Software for details.
 */

// 线程类内核参数透传回归：device 进程在 aclrtSetDevice 时已拉起，其后
// aclrtMalloc 返回的即是 device 可访问地址（is_dev_access=1），handler 对
// kernel args 不做任何地址换算/改写：
//   1) args 指针与内容原样到达 kernel（不经过任何转换/改写）；
//   2) kernel 非零返回值沿 status 链传回设备响应。
// kernel .so（test_kern_comminit.cc）记录调用计数与收到的 args。
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <string>
#include <unistd.h>

#include <gtest/gtest.h>

#include "hccl_device_pub.h"
#include "sim_aicpu_pipe_handler.h"
#include "sim_aicpu_pipe_msg.h"
#include "sim_common_defs.h"
#include "sim_pipe_io.h"
#include "sqlite/simulation_storage_test_helper.h"
#include "operation_data/operation_data_ops.h"
#include "runtime_state/db_sim_runner_ops.h"

#ifndef HCCL_VM_TEST_KERNEL_SO
#define HCCL_VM_TEST_KERNEL_SO "libtest_kern_comminit.so"
#endif

namespace {
const std::string kRunnerDbPath = "/tmp/test_comminit_runner.db";
const std::string kOpDbPath = "/tmp/test_comminit_op.db";

// 线程类内核透传回归的共用载荷：前 8 字节为已知模式（HCOMM 以 &context
// 8 字节 device 地址发起的合同形状），其余填充，用于核对“原样透传”
constexpr uint64_t kThreadArgsPattern = 0x0123456789ABCDEFULL;
constexpr uint32_t kThreadArgsBytes = 64;

// InstallPath 安装根进程内首次使用即缓存：main 前注入 HCCL_VM_INSTALL_ROOT
// 并拷入受控 kernel .so（只拷一次——dlopen 后文件被映射不可覆写）
std::string TestInstallRoot()
{
    static const std::string root = "/tmp/hccl_vm_comminit_root_" + std::to_string(::getpid());
    return root;
}
const bool kInstallRootGuard = [] {
    std::error_code ec;
    const std::string libDir = TestInstallRoot() + "/lib/" + GetArchStr();
    std::filesystem::create_directories(libDir, ec);
    std::filesystem::copy_file(
        HCCL_VM_TEST_KERNEL_SO, libDir + "/libtest_kern_comminit.so", std::filesystem::copy_options::overwrite_existing,
        ec);
    ::setenv("HCCL_VM_INSTALL_ROOT", TestInstallRoot().c_str(), 1);
    return true;
}();

/// 受控 .so 的完整路径（与被测代码经安装根解析到的同一文件——同一路径
/// dlopen 返回同一 handle，导出变量与 kernel 所写共享）
std::string TestKernelSoPath() { return TestInstallRoot() + "/lib/" + GetArchStr() + "/libtest_kern_comminit.so"; }
} // namespace

class AicpuKernelPassThroughTest : public ::testing::Test {
protected:
    void SetUp() override
    {
        (void)kInstallRootGuard;
        ASSERT_TRUE(std::filesystem::exists(TestInstallRoot() + "/lib/" + GetArchStr() + "/libtest_kern_comminit.so"));
        ASSERT_TRUE(runnerdb_test::ResetTestSession(kRunnerDbPath, kOpDbPath));

        ASSERT_EQ(::pipe(pipeFds_), 0);
        InitPipeFds(pipeFds_[0], pipeFds_[1]);
        SetCurRankId(3);
        SetCurDeviceKey(kDeviceKey);
    }

    void TearDown() override
    {
        sim::operation::CurrOpDetailId() = 0;
        SetCurDeviceKey(0);
        ::close(pipeFds_[0]);
        ::close(pipeFds_[1]);
        runnerdb_test::CleanUpDatabases(kRunnerDbPath, kOpDbPath);
    }

    /// 下发线程类内核（四个入口共用同一验证），返回设备响应 status；
    /// sentArgs 输出本次载荷中 args 起始地址，供“指针原样透传”核对
    int32_t ExecThreadKernel(const char* kernelName, const void** sentArgs)
    {
        std::vector<uint8_t> buffer(sizeof(ExecKernelPayload) + kThreadArgsBytes, 0);
        auto* req = reinterpret_cast<ExecKernelPayload*>(buffer.data());
        std::strncpy(req->kernelName, kernelName, sizeof(req->kernelName) - 1);
        std::strncpy(req->soName, "libtest_kern_comminit.so", sizeof(req->soName) - 1);
        req->opDetailId = 0; // 普通 kernel：无通信域身份上下文
        uint8_t* args = buffer.data() + sizeof(ExecKernelPayload);
        std::memcpy(args, &kThreadArgsPattern, sizeof(kThreadArgsPattern));
        for (uint32_t i = sizeof(kThreadArgsPattern); i < kThreadArgsBytes; ++i) {
            args[i] = static_cast<uint8_t>(0x40 + (i & 0x3F));
        }
        if (sentArgs != nullptr) {
            *sentArgs = args;
        }

        const int rc = sim::HandlePipeCmdExecKernel(buffer.data(), static_cast<uint32_t>(buffer.size()));
        uint8_t rspCmd = 0;
        RspExecKernelPayload rsp{};
        uint32_t rspLen = 0;
        std::vector<uint8_t> rspBuf;
        EXPECT_EQ(sim::PipeRecvMsg(pipeFds_[0], rspCmd, rspBuf, rspLen), 0);
        EXPECT_EQ(rspCmd, PIPE_RSP_EXEC_KERNEL);
        EXPECT_EQ(rspLen, sizeof(rsp));
        if (rspLen == sizeof(rsp)) {
            std::memcpy(&rsp, rspBuf.data(), sizeof(rsp));
        }
        EXPECT_EQ(rc, static_cast<int>(rsp.status)); // handler 返回值与 status 同源
        return rsp.status;
    }

    static constexpr uint64_t kDeviceKey = 42;
    int pipeFds_[2]{-1, -1};
};

// ===== 线程类内核参数透传回归（PR !923 整改后合同）=====
// 四个线程入口共用同一组参数化验证：
//   1) args 指针与首 8 字节内容原样到达 kernel（不经过任何转换/改写）；
//   2) kernel 非零返回值沿 status 链传回设备响应。
// 不复制 HCOMM 私有结构，不构造冷启动地址场景。
TEST_F(AicpuKernelPassThroughTest, ThreadKernelArgsPassedThroughAndRetPropagates)
{
    void* handle = dlopen(TestKernelSoPath().c_str(), RTLD_NOW | RTLD_GLOBAL);
    ASSERT_NE(handle, nullptr);
    auto* threadCount = reinterpret_cast<std::atomic<uint32_t>*>(dlsym(handle, "g_test_thread_call_count"));
    auto* lastArgs = reinterpret_cast<void**>(dlsym(handle, "g_test_thread_last_args"));
    auto* lastHead = reinterpret_cast<uint64_t*>(dlsym(handle, "g_test_thread_last_args_head"));
    auto* retVal = reinterpret_cast<std::atomic<uint32_t>*>(dlsym(handle, "g_test_thread_ret_value"));
    ASSERT_NE(threadCount, nullptr);
    ASSERT_NE(lastArgs, nullptr);
    ASSERT_NE(lastHead, nullptr);
    ASSERT_NE(retVal, nullptr);

    const char* threadKernels[] = {
        "RunAicpuThreadInit",
        "RunAicpuThreadDestroy",
        "RunAicpuThreadSupplementNotify",
        "RunAicpuIndOpThreadInit",
    };
    for (const char* kernelName : threadKernels) {
        SCOPED_TRACE(kernelName);

        // 返回 0：args 指针与内容原样交给 kernel，status=0
        retVal->store(0);
        threadCount->store(0);
        const void* sentArgs = nullptr;
        ASSERT_EQ(ExecThreadKernel(kernelName, &sentArgs), 0);
        EXPECT_EQ(threadCount->load(), 1U);
        EXPECT_EQ(*lastArgs, sentArgs) << "args 指针须原样交给 kernel";
        EXPECT_EQ(*lastHead, kThreadArgsPattern) << "args 内容不得被转换改写";

        // kernel 非零返回：沿 status 链传回设备响应
        retVal->store(42);
        threadCount->store(0);
        ASSERT_EQ(ExecThreadKernel(kernelName, nullptr), 42);
        EXPECT_EQ(threadCount->load(), 1U);
    }
}
