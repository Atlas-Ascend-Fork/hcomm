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

#include "batchsendrecv_semantics_checker.h"

namespace HcclSim {
TEST(BatchSendRecvSemanticsCheckerTest, ItemValidationUsesDeclaredPeerAndReceiveBuffer)
{
    using sim::operation::BatchSendRecvItemRecord;
    const std::vector<DeviceId> rankToDevice{10, 20, 30};
    const std::map<RankId, std::vector<BatchSendRecvItemRecord>> items{
        {0,
         {{0x100, 16, 16, 1, HCCL_DATA_TYPE_INT8, HCCL_SEND, 0}, {0x200, 8, 8, 1, HCCL_DATA_TYPE_INT8, HCCL_SEND, 0}}},
        {1,
         {{0x300, 8, 8, 0, HCCL_DATA_TYPE_INT8, HCCL_RECV, 0}, {0x400, 16, 16, 0, HCCL_DATA_TYPE_INT8, HCCL_RECV, 0}}},
        {2, {}}};
    PhysicalMemorySemantics memory;
    auto& receive = memory[20];
    BufferSemantic first(0x300, 4);
    first.srcBufs.emplace(10, INPUT, 0x200);
    receive.emplace(first.startAddr, first);
    BufferSemantic tail(0x304, 4);
    tail.srcBufs.emplace(10, INPUT, 0x204);
    receive.emplace(tail.startAddr, tail);
    BufferSemantic second(0x400, 16);
    second.srcBufs.emplace(10, INPUT, 0x100);
    receive.emplace(second.startAddr, second);
    EXPECT_EQ(TaskCheckBatchSendRecvSemantics(memory, items, rankToDevice), HCCL_SUCCESS);

    receive.at(0x400).size = 8;
    EXPECT_EQ(TaskCheckBatchSendRecvSemantics(memory, items, rankToDevice), HCCL_E_PARA);
    receive.at(0x400) = second;
    receive.at(0x400).srcBufs = {{30, INPUT, 0x100}};
    EXPECT_EQ(TaskCheckBatchSendRecvSemantics(memory, items, rankToDevice), HCCL_E_PARA);
}

TEST(BatchSendRecvSemanticsCheckerTest, EmptyListAndZeroSizeReceive)
{
    const std::map<RankId, std::vector<sim::operation::BatchSendRecvItemRecord>> items{
        {0, {}}, {1, {{0, 0, 0, 0, HCCL_DATA_TYPE_INT8, HCCL_RECV, 0}}}};
    EXPECT_EQ(TaskCheckBatchSendRecvSemantics({}, items, {10, 20}), HCCL_SUCCESS);
}
} // namespace HcclSim
