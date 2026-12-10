/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdio>

#include "runtime_state/db_sim_runner_common.h"
#include "sqlite/simulation_storage_test_helper.h"

// Keep runtime-state headers separate from checker headers: they expose different
// historical definitions of task metadata under the same include guard.
namespace sync_stream_test {
bool ResetDatabase(const std::string& runner, const std::string& opdata)
{
    return runnerdb_test::ResetTestSession(runner, opdata);
}

void CleanDatabase(const std::string& runner, const std::string& opdata)
{
    runnerdb_test::CleanUpDatabases(runner, opdata);
}

uint64_t SeedCommunicator(uint32_t deviceId, uint32_t rankId, uint32_t rankSize, const char* name)
{
    sim::runtime::Communicator comm{};
    const int written = std::snprintf(comm.comm_id, sizeof(comm.comm_id), "%s", name);
    if (written < 0 || static_cast<size_t>(written) >= sizeof(comm.comm_id)) {
        return 0;
    }
    comm.device_id = deviceId;
    comm.rank_id = rankId;
    comm.rank_size = rankSize;
    return runnerdb_test::InsertRecord(comm);
}

void SetCurrentDevice(uint32_t deviceId) { sim::runtime::g_cur_device_key = deviceId; }
} // namespace sync_stream_test
