/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// 文件职责：MariaDB 后端下 aclrtActiveStream / aclrtNotifyBatchReset 的同值 UPDATE
// 语义回归（链接真实桩实现）。历史缺陷：MariaDB 默认 affected-rows 只计值实际
// 变化的行，重复激活已激活流（activated 已为 1）、重复重置 value 已为 0 的
// Notify 命中行但 0 变更，被误报 ACL_ERROR_INVALID_PARAM；现引擎连接带
// CLIENT_FOUND_ROWS 归一为与 SQLite 一致的命中行语义，affected==0 即行不存在。
// 本用例端到端锁定该合同：同值更新成功、不存在句柄仍返回 INVALID_PARAM。
// endpoint 由 HCCL_VM_MARIADB_CONFORMANCE_ENDPOINT 提供，未设置 GTEST_SKIP，
// 设置但不可用必须失败。
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <string>

#include <gtest/gtest.h>

#include "acl/acl_rt.h"
#include "runtime_state/db_sim_runner_ops.h"
#include "storage/storage_runtime.h"
#include "storage/table_access.h"
#include "storage/internal/storage_runtime_impl.h"
#include "storage_backends/mariadb/composition/mariadb_backend_module.h"
#include "storage_backends/mariadb/engine/mariadb_backend_factory.h"

using sim::backends::kMariadbBackendName;

// 链接占位：aclrt_notify_stub.cc 引用 graph_capture.cc 的捕获路径符号（本用例
// 不触达该路径；生产中由 hccl_proxy_level2 一并链接）。graph_capture.h 以
// extern "C" 声明，签名与其 160/186 行一致，HcclTaskMetaData 为全局 struct
// （sim_common_defs.h）。
struct HcclTaskMetaData;
extern "C" {
bool IsCapturingStream(uint64_t streamId)
{
    (void)streamId;
    return false;
}
bool RecordThreadTaskAction(uint64_t streamId, const HcclTaskMetaData& taskMeta)
{
    (void)streamId;
    (void)taskMeta;
    return false;
}
} // extern "C"

namespace {

/// MariaDB 会话安装/收尾夹具（镜像 conformance fixture 协议）：
/// endpoint 未设置 -> 整组跳过；已设置但会话装配失败 -> 整组失败。
class MariadbSameValueUpdateTest : public ::testing::Test {
protected:
    void SetUp() override
    {
        const char* endpointEnv = std::getenv("HCCL_VM_MARIADB_CONFORMANCE_ENDPOINT");
        if (endpointEnv == nullptr || endpointEnv[0] == '\0') {
            GTEST_SKIP() << "HCCL_VM_MARIADB_CONFORMANCE_ENDPOINT 未设置";
        }
        endpointUri_ = endpointEnv;

        HcclSim::Storage::MariadbConnectionProfile profile;
        profile.uri = endpointUri_;
        profile.connectionEstablishmentTimeoutS = 3;
        profile.packetReadTimeoutS = 30;
        profile.packetWriteTimeoutS = 30;
        profile.wireProtocolCompression = false;

        auto& runtime = HcclSim::Storage::detail::StorageRuntimeImpl::Instance();
        runtime.ResetForTest();
        runtime.RegisterEngineFactory(
            kMariadbBackendName,
            [profile](const HcclSim::Storage::LogicalDatabaseRuntimeConfig& databaseConfig)
                -> HcclSim::Storage::DbResult<std::unique_ptr<HcclSim::Storage::IStorageEngine>> {
                return HcclSim::Storage::CreateMariadbEngine(
                    HcclSim::Storage::Ddl::kRunnerDatabase, databaseConfig, profile);
            });
        runtime.UseDatabase(HcclSim::Storage::Ddl::kRunnerDatabase);
        const HcclSim::Storage::StorageRuntimeConfig sessionConfig{
            {{std::string{HcclSim::Storage::Ddl::kRunnerDatabase.databaseId}, kMariadbBackendName, endpointUri_}}};
        ASSERT_TRUE(HcclSim::Storage::StorageRuntime::EnsureProcessSession(sessionConfig).ok())
            << "MariaDB 会话装配失败（endpoint 已配置但不可用必须失败）";

        // 共享服务器隔离：清空本组用例触达的表
        ASSERT_TRUE(HcclSim::Storage::Clear<sim::runtime::Context>(HcclSim::Storage::ClearMode::RESET_SEQUENCE).ok());
        ASSERT_TRUE(HcclSim::Storage::Clear<sim::runtime::Stream>(HcclSim::Storage::ClearMode::RESET_SEQUENCE).ok());
        ASSERT_TRUE(HcclSim::Storage::Clear<sim::runtime::Notify>(HcclSim::Storage::ClearMode::RESET_SEQUENCE).ok());
    }

    void TearDown() override
    {
        if (endpointUri_.empty()) {
            return;
        }
        (void)HcclSim::Storage::StorageRuntime::CloseProcessSession();
        HcclSim::Storage::detail::StorageRuntimeImpl::Instance().ResetForTest();
    }

    /// 插入一条 Context 并返回 id（Stream.ctx_id / Notify.create_ctx_id 取真实外键值）
    uint64_t AddContext()
    {
        sim::runtime::Context ctx{};
        ctx.device_id = 1U;
        ctx.is_default = 1U;
        ctx.ref_cnt = 1U;
        auto added = sim::runtime::Db::Add<sim::runtime::Context>(ctx);
        EXPECT_TRUE(added.ok() && added.value.has_value());
        return (added.ok() && added.value.has_value()) ? added.value->value : 0U;
    }

    std::string endpointUri_;
};

// 重复激活已激活流：SET activated=1 命中行但值未变，归一后按命中行计
// affected=1；引擎归一前该路径曾被误判为行不存在而返回 INVALID_PARAM。
TEST_F(MariadbSameValueUpdateTest, ReactivateAlreadyActivatedStreamSucceeds)
{
    const uint64_t ctxId = AddContext();
    sim::runtime::Stream stream{};
    stream.ctx_id = ctxId;
    stream.activated = 1U; // 已处于激活态
    auto added = sim::runtime::Db::Add<sim::runtime::Stream>(stream);
    ASSERT_TRUE(added.ok() && added.value.has_value());
    const auto handle = reinterpret_cast<aclrtStream>(static_cast<uintptr_t>(added.value->value));

    EXPECT_EQ(ACL_SUCCESS, aclrtActiveStream(handle, handle));
}

// 批量重置 value 已为 0 的 Notify（含重复句柄）：每个元素都是同值 UPDATE，
// 归一后按命中行计 affected=1；引擎归一前曾误报 INVALID_PARAM。
TEST_F(MariadbSameValueUpdateTest, ResetAlreadyZeroNotifySucceeds)
{
    const uint64_t ctxId = AddContext();
    sim::runtime::Notify notify{};
    notify.create_ctx_id = ctxId;
    notify.device_id = 1U;
    notify.value = 0U; // 已为 0
    auto added = sim::runtime::Db::Add<sim::runtime::Notify>(notify);
    ASSERT_TRUE(added.ok() && added.value.has_value());
    const auto handle = reinterpret_cast<aclrtNotify>(static_cast<uintptr_t>(added.value->value));

    aclrtNotify batch[2] = {handle, handle}; // 重复句柄：两次都是同值 UPDATE
    EXPECT_EQ(ACL_SUCCESS, aclrtNotifyBatchReset(batch, 2));
}

//  sanity：值确实变化的 UPDATE（affected-rows=1）成功且 0 落库（新旧代码一致）。
TEST_F(MariadbSameValueUpdateTest, ChangedValueResetSucceedsAndPersistsZero)
{
    const uint64_t ctxId = AddContext();
    sim::runtime::Notify notify{};
    notify.create_ctx_id = ctxId;
    notify.device_id = 1U;
    notify.value = 1U;
    auto added = sim::runtime::Db::Add<sim::runtime::Notify>(notify);
    ASSERT_TRUE(added.ok() && added.value.has_value());
    const uint64_t notifyId = added.value->value;
    auto handle = reinterpret_cast<aclrtNotify>(static_cast<uintptr_t>(notifyId));

    ASSERT_EQ(ACL_SUCCESS, aclrtNotifyBatchReset(&handle, 1));
    auto readBack = sim::runtime::Db::GetById<sim::runtime::Notify>(notifyId);
    ASSERT_TRUE(readBack.ok() && readBack.value.has_value());
    EXPECT_EQ(0U, readBack.value->value);
}

// 无效句柄语义保持：不存在的 Stream 行仍须返回 INVALID_PARAM。
TEST_F(MariadbSameValueUpdateTest, NonexistentStreamHandleStillInvalidParam)
{
    const auto missing = reinterpret_cast<aclrtStream>(static_cast<uintptr_t>(0xF0000001U));
    EXPECT_EQ(ACL_ERROR_INVALID_PARAM, aclrtActiveStream(missing, missing));
}

// 无效句柄语义保持：不存在的 Notify 行仍须返回 INVALID_PARAM。
TEST_F(MariadbSameValueUpdateTest, NonexistentNotifyHandleStillInvalidParam)
{
    auto missing = reinterpret_cast<aclrtNotify>(static_cast<uintptr_t>(0xF0000002U));
    EXPECT_EQ(ACL_ERROR_INVALID_PARAM, aclrtNotifyBatchReset(&missing, 1));
}

} // namespace
