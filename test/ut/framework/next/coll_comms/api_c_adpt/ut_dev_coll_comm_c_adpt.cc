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
#include <mockcpp/mockcpp.hpp>
#include <string>
#include "aicpu_ts_thread.h"
#include "hcomm_res_entity_defs.h"
#include "dtype_common.h"
#include "coll_comm_aicpu_mgr.h"
#include "comm_engine/thread/device/aicpu_ts_primitives_c_adpt_pub.h"
#include "dfx/device/dfx_profiling_handler_lite_pub.h"
#include "hccl/hcomm_diag.h"

// 仅 HcclDfxRegOpInfoByCommId 依赖此原语，当前目标不链接 AICPU 数据面。
HcommResult HcommThreadGetNotifyId(ThreadHandle, uint32_t, uint32_t*) { return HCOMM_E_NOT_SUPPORT; }

class DevCollCommCAdptTest : public testing::Test {
protected:
    void SetUp() override
    {
        MOCKER(hrtGetDeviceType).stubs().with(outBound(DevType::DEV_TYPE_950)).will(returnValue(HCCL_SUCCESS));
        CollCommAicpuMgr::currentComm_ = &comm_;
        profiling_.SetProL1On(true);
        entity_.abiHeader = {HCOMM_THREAD_ENTITY_VERSION, HCOMM_THREAD_ENTITY_MAGIC_WORD, sizeof(entity_), 0};
    }

    void TearDown() override
    {
        profiling_.SetProL1On(previousL1_);
        CollCommAicpuMgr::currentComm_ = previousComm_;
        GlobalMockObject::verify();
    }

    CollCommAicpu* const previousComm_ = CollCommAicpuMgr::currentComm_;
    Hccl::DfxProfilingHandlerLite& profiling_ = Hccl::DfxProfilingHandlerLite::GetInstance();
    const bool previousL1_ = profiling_.GetProfL1State();
    CollCommAicpu comm_;
    HcommThreadEntity entity_{};
    const ThreadHandle handle_ = reinterpret_cast<ThreadHandle>(&entity_);
};

TEST_F(DevCollCommCAdptTest, KernelProfilingRejectsUnregisteredThread)
{
    MOCKER_CPP(&CollCommAicpu::UpdateTask).expects(once()).will(returnValue(HCCL_SUCCESS));
    hccl::AicpuTsThread unregistered{std::string{}};
    entity_.compatThreadHandle = reinterpret_cast<ThreadHandle>(&unregistered);

    EXPECT_EQ(HcommProfilingReportKernelStartTask(handle_, "ut"), HCCL_E_NOT_FOUND);
    EXPECT_EQ(HcommProfilingReportKernelEndTask(handle_, "ut"), HCCL_E_PTR);
}
