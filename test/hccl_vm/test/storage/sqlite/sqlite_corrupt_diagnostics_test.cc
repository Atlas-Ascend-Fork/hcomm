/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// 文件职责：SQLITE_CORRUPT 取证诊断（CorruptSuffix）回归测试——损坏页 step
// 失败携带扩展错误码/库路径/quick_check 输出；非 CORRUPT 错误零附加。
#include <gtest/gtest.h>

#include <cstdio>
#include <fstream>
#include <string>

#include <sqlite3.h>

#include "operation_data/operation_data_ops.h"
#include "storage/engine/i_relational_engine.h"
#include "storage_backends/sqlite/engine/sqlite_backend_factory.h"
#include "storage_composition/storage_composition.h"
#include "storage/storage_runtime.h"
#include "storage/table_access.h"
#include "storage_backends/sqlite/composition/sqlite_backend_module.h"

namespace {
const char* kRunnerPath = "/tmp/test_sqlite_corrupt_diag_runner.db";
const char* kOpDataPath = "/tmp/test_sqlite_corrupt_diag_opdata.db";
const char* kMarker = "[corrupt-diagnostics]";

void RemoveDbTriple(const char* path)
{
    std::remove(path);
    std::remove((std::string(path) + "-wal").c_str());
    std::remove((std::string(path) + "-shm").c_str());
}

/// 读取物理库的 page_size 与指定表的 rootpage（损坏定位用；失败返回 0）。
long long QueryInt64(const char* path, const std::string& sql)
{
    sqlite3* db = nullptr;
    if (sqlite3_open_v2(path, &db, SQLITE_OPEN_READONLY, nullptr) != SQLITE_OK) {
        sqlite3_close(db);
        return 0;
    }
    sqlite3_stmt* stmt = nullptr;
    long long value = 0;
    if (sqlite3_prepare_v2(db, sql.c_str(), -1, &stmt, nullptr) == SQLITE_OK && sqlite3_step(stmt) == SQLITE_ROW) {
        value = static_cast<long long>(sqlite3_column_int64(stmt, 0));
    }
    sqlite3_finalize(stmt);
    sqlite3_close(db);
    return value;
}

class SqliteCorruptDiagnosticsTest : public testing::Test {
protected:
    void SetUp() override
    {
        CleanFiles();
        InstallSession();
    }

    void TearDown() override
    {
        (void)HcclSim::Storage::StorageRuntime::CloseProcessSession();
        CleanFiles();
    }

    static void CleanFiles()
    {
        RemoveDbTriple(kRunnerPath);
        RemoveDbTriple(kOpDataPath);
    }

    static void InstallSession()
    {
        HcclSim::Storage::StorageRuntimeConfig sessionConfig;
        sessionConfig.databases.push_back(
            {std::string{"RUNNER_DB"}, sim::backends::kSqliteBackendName, std::string{kRunnerPath}});
        sessionConfig.databases.push_back(
            {std::string{"OP_DATA_DB"}, sim::backends::kSqliteBackendName, std::string{kOpDataPath}});
        auto ensured = sim::EnsureSimulatorStorageSession(sessionConfig);
        ASSERT_TRUE(ensured.ok()) << ensured.diagnostic;
    }

    static void InsertOneSyncRecord(uint32_t pid)
    {
        auto table = HcclSim::Storage::AcquireTable<sim::operation::SyncRecordTab>();
        ASSERT_TRUE(table.ok());
        sim::operation::SyncRecordTab record{};
        record.pid = pid;
        record.rankId = pid;
        record.rankSize = 1;
        record.syncIter = 1;
        record.streamId = 1;
        record.status = 0;
        auto inserted = table->Insert(record);
        ASSERT_TRUE(inserted.ok()) << inserted.diagnostic;
    }
};

// 损坏页上的 SELECT step 失败时，诊断携带取证后缀（扩展错误码 + 库路径 +
// quick_check 输出），错误码映射保持 IO_ERROR 不变。
TEST_F(SqliteCorruptDiagnosticsTest, CorruptPageStepFailureCarriesForensics)
{
    InsertOneSyncRecord(1);
    // 关闭会话：末连接关闭时 SQLite 自动 checkpoint，数据落主库、-wal 移除
    ASSERT_TRUE(HcclSim::Storage::StorageRuntime::CloseProcessSession().ok());

    const long long pageSize = QueryInt64(kOpDataPath, "PRAGMA page_size");
    const long long rootPage = QueryInt64(kOpDataPath, "SELECT rootpage FROM sqlite_master WHERE name='SyncRecordTab'");
    ASSERT_GT(pageSize, 0);
    ASSERT_GT(rootPage, 1); // 页 1 为 schema 页，业务表 root 必在其后

    // 破坏 SyncRecordTab 的 root 页头（页类型置非法值）：单行小表 root 即叶子页，
    // 任何对该表的扫描都必然读它 → SQLITE_CORRUPT 确定触发
    {
        std::fstream file(kOpDataPath, std::ios::in | std::ios::out | std::ios::binary);
        ASSERT_TRUE(file.is_open());
        file.seekp((rootPage - 1) * pageSize);
        const char garbage[8] = {'\xFF', '\xEE', '\xDD', '\xCC', '\xBB', '\xAA', '\x99', '\x88'};
        file.write(garbage, sizeof(garbage));
        ASSERT_TRUE(file.good());
    }

    InstallSession(); // 冷连接重装（损坏后打开行为本身不在本用例断言范围）
    auto table = HcclSim::Storage::AcquireTable<sim::operation::SyncRecordTab>();
    ASSERT_TRUE(table.ok());
    const auto rows = table->Select(HcclSim::Storage::All<sim::operation::SyncRecordTab>());
    ASSERT_FALSE(rows.ok());
    EXPECT_EQ(rows.code, HcclSim::Storage::DbCode::IO_ERROR); // CORRUPT → IO_ERROR 映射不变
    EXPECT_NE(rows.diagnostic.find(kMarker), std::string::npos) << rows.diagnostic;
    EXPECT_NE(rows.diagnostic.find("extended_rc="), std::string::npos) << rows.diagnostic;
    EXPECT_NE(rows.diagnostic.find("db="), std::string::npos) << rows.diagnostic;
    EXPECT_NE(rows.diagnostic.find("quick_check"), std::string::npos) << rows.diagnostic;
}

// 对照：非 CORRUPT 错误（缺表 DML 失败）不附加取证后缀。
TEST_F(SqliteCorruptDiagnosticsTest, NonCorruptErrorsCarryNoForensicsSuffix)
{
    // 重建只含 legacy 表的库：对缺失静态表的 Insert 以 "no such table" 暴露
    ASSERT_TRUE(HcclSim::Storage::StorageRuntime::CloseProcessSession().ok());
    RemoveDbTriple(kOpDataPath);
    sqlite3* raw = nullptr;
    ASSERT_EQ(sqlite3_open(kOpDataPath, &raw), SQLITE_OK);
    const char* legacyDdl = "PRAGMA journal_mode=WAL; CREATE TABLE legacy_payload (payload TEXT);";
    char* diagnostic = nullptr;
    ASSERT_EQ(sqlite3_exec(raw, legacyDdl, nullptr, nullptr, &diagnostic), SQLITE_OK)
        << (diagnostic == nullptr ? "" : diagnostic);
    sqlite3_free(diagnostic);
    sqlite3_close(raw);

    auto engine = HcclSim::Storage::CreateSqliteEngine(
        HcclSim::Storage::Ddl::kOpDataDatabase, kOpDataPath,
        HcclSim::Storage::SqliteConnectionProfile{10000, false, 200});
    ASSERT_TRUE(engine.ok()) << engine.diagnostic;
    auto& relational = static_cast<HcclSim::Storage::IRelationalEngine&>(**engine.value);
    HcclSim::Storage::EngineOpenRequest openRequest;
    openRequest.mode = HcclSim::Storage::StorageOpenMode::READ_EXISTING;
    ASSERT_TRUE(relational.Open(openRequest).ok());
    ASSERT_TRUE(relational.Prepare().ok());

    const auto& meta = HcclSim::Storage::RecordSchema<sim::operation::OpDetailTab>::Meta();
    sim::operation::OpDetailTab probe{};
    const auto rejected = relational.Insert(meta, HcclSim::Storage::TableScope::Static(), &probe, nullptr);
    EXPECT_NE(rejected.code, HcclSim::Storage::DbCode::OK);
    EXPECT_NE(rejected.diagnostic.find("OpDetailTab"), std::string::npos);
    EXPECT_EQ(rejected.diagnostic.find(kMarker), std::string::npos) << rejected.diagnostic;
    EXPECT_TRUE(relational.Close().ok());
}

} // namespace
