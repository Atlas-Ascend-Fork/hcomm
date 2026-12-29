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
#include <functional>
#include <future>
#include <thread>
#include "aicpu_op_retry_lite.h"

namespace {
using namespace hccl;

bool Acquire(OpRetryLite& retry, BackgroundLiteType type)
{
    bool acquired = false;
    EXPECT_EQ(retry.AcquireRetryFlag(type, acquired), HCCL_SUCCESS);
    return acquired;
}

void Release(OpRetryLite& retry, BackgroundLiteType type, HcclResult expected = HCCL_SUCCESS)
{
    EXPECT_EQ(retry.ReleaseRetryFlag(type), expected);
}

bool MarkRetryingAndDecRefCnt(OpRetryLite& retry, HcclResult expected = HCCL_SUCCESS)
{
    bool marked = false;
    EXPECT_EQ(retry.TryMarkRetryingAndDecRefCnt(BACKGROUND_LITE_TYPE_TASK_EXCEPTION, marked), expected);
    return marked;
}

TEST(OpRetryLiteStateTest, InvalidDiagnosticIndicesLeaveExistingReportIntact)
{
    OpRetryLite retry;
    constexpr auto reader = BACKGROUND_LITE_TYPE_TASK_EXCEPTION;
    constexpr auto operation = RETRY_FLAG_OP_TYPE_RELEASE;
    ASSERT_EQ(retry.SetRetryFlagErrorReported(reader, operation, true), HCCL_SUCCESS);
    bool reported = false;
    EXPECT_EQ(retry.SetRetryFlagErrorReported(MAX_BACKGROUND_LITE_TYPE, operation, false), HCCL_E_INTERNAL);
    EXPECT_EQ(retry.IsRetryFlagErrorReported(reader, MAX_RETRY_FLAG_OP_TYPE, reported), HCCL_E_INTERNAL);
    EXPECT_FALSE(reported);
    ASSERT_EQ(retry.IsRetryFlagErrorReported(reader, operation, reported), HCCL_SUCCESS);
    EXPECT_TRUE(reported);
}

TEST(OpRetryLiteStateTest, DiagnosticIdentifiesOnlyActiveReaders)
{
    OpRetryLite retry;
    ASSERT_TRUE(Acquire(retry, BACKGROUND_LITE_TYPE_STREAM_TASK_MONITOR));
    const std::string active = retry.GetBackgroundLiteStatusStr();
    EXPECT_NE(active.find("StreamTaskMonitor"), std::string::npos);
    EXPECT_EQ(active.find("TaskException"), std::string::npos);
    Release(retry, BACKGROUND_LITE_TYPE_STREAM_TASK_MONITOR);
    EXPECT_EQ(retry.GetBackgroundLiteStatusStr().find("StreamTaskMonitor"), std::string::npos);
}

TEST(OpRetryLiteStateTest, LastReaderRestoresNoRetryAndPreventsReferenceUnderflow)
{
    OpRetryLite retry;
    EXPECT_EQ(retry.GetRetryFlag(), FLAG_NO_RETRY);
    ASSERT_TRUE(Acquire(retry, BACKGROUND_LITE_TYPE_TASK_EXCEPTION));
    ASSERT_TRUE(Acquire(retry, BACKGROUND_LITE_TYPE_RTSQ_POLL_COMPLETION));
    EXPECT_EQ(retry.GetRetryFlag(), FLAG_CANNOT_RETRY);
    EXPECT_FALSE(retry.TryMarkRetrying());
    EXPECT_FALSE(retry.TryMarkNoNeedRetry());
    Release(retry, BACKGROUND_LITE_TYPE_TASK_EXCEPTION);
    EXPECT_EQ(retry.GetRetryFlag(), FLAG_CANNOT_RETRY);
    Release(retry, BACKGROUND_LITE_TYPE_RTSQ_POLL_COMPLETION);
    EXPECT_EQ(retry.GetRetryFlag(), FLAG_NO_RETRY);
    Release(retry, BACKGROUND_LITE_TYPE_TASK_EXCEPTION, HCCL_E_INTERNAL);
    EXPECT_EQ(retry.GetRetryFlag(), FLAG_NO_RETRY);
    EXPECT_TRUE(retry.TryMarkRetrying());
}

TEST(OpRetryLiteStateTest, ExceptionReaderConsumesOnlyItsLastReferenceWhenPublishingRetry)
{
    OpRetryLite retry;
    EXPECT_FALSE(MarkRetryingAndDecRefCnt(retry, HCCL_E_INTERNAL));
    ASSERT_TRUE(Acquire(retry, BACKGROUND_LITE_TYPE_TASK_EXCEPTION));
    ASSERT_TRUE(Acquire(retry, BACKGROUND_LITE_TYPE_RTSQ_POLL_COMPLETION));
    EXPECT_FALSE(MarkRetryingAndDecRefCnt(retry));
    EXPECT_EQ(retry.GetRetryFlag(), FLAG_CANNOT_RETRY);
    Release(retry, BACKGROUND_LITE_TYPE_RTSQ_POLL_COMPLETION);
    ASSERT_TRUE(MarkRetryingAndDecRefCnt(retry));
    EXPECT_EQ(retry.GetRetryFlag(), FLAG_RETRYING);
    EXPECT_FALSE(Acquire(retry, BACKGROUND_LITE_TYPE_STREAM_TASK_MONITOR));
    Release(retry, BACKGROUND_LITE_TYPE_TASK_EXCEPTION, HCCL_E_INTERNAL);
    EXPECT_EQ(retry.GetRetryFlag(), FLAG_RETRYING);
    ASSERT_TRUE(retry.TryMarkNoNeedRetry());
    EXPECT_EQ(retry.GetRetryFlag(), FLAG_NO_RETRY);
    EXPECT_TRUE(Acquire(retry, BACKGROUND_LITE_TYPE_TASK_EXCEPTION));
    Release(retry, BACKGROUND_LITE_TYPE_TASK_EXCEPTION);
}

TEST(OpRetryLiteStateTest, RetryingWithoutReadersCanBeResetAndBlocksNewReaders)
{
    OpRetryLite retry;
    ASSERT_TRUE(retry.TryMarkRetrying());
    EXPECT_EQ(retry.GetRetryFlag(), FLAG_RETRYING);
    EXPECT_FALSE(Acquire(retry, BACKGROUND_LITE_TYPE_TASK_EXCEPTION));
    EXPECT_TRUE(retry.TryMarkRetrying());
    ASSERT_TRUE(retry.TryMarkNoNeedRetry());
    EXPECT_EQ(retry.GetRetryFlag(), FLAG_NO_RETRY);
}

TEST(OpRetryLiteStateTest, SeparateInstancesHaveIndependentReferenceCountsAndFlags)
{
    OpRetryLite first;
    OpRetryLite second;
    ASSERT_TRUE(first.TryMarkRetrying());
    ASSERT_TRUE(Acquire(second, BACKGROUND_LITE_TYPE_TASK_EXCEPTION));
    ASSERT_TRUE(Acquire(second, BACKGROUND_LITE_TYPE_RTSQ_POLL_COMPLETION));
    EXPECT_EQ(first.GetRetryFlag(), FLAG_RETRYING);
    EXPECT_EQ(second.GetRetryFlag(), FLAG_CANNOT_RETRY);
    Release(second, BACKGROUND_LITE_TYPE_TASK_EXCEPTION);
    EXPECT_EQ(second.GetRetryFlag(), FLAG_CANNOT_RETRY);
    EXPECT_TRUE(first.TryMarkNoNeedRetry());
    EXPECT_FALSE(second.TryMarkRetrying());
    Release(second, BACKGROUND_LITE_TYPE_RTSQ_POLL_COMPLETION);
    EXPECT_TRUE(second.TryMarkRetrying());
    EXPECT_EQ(first.GetRetryFlag(), FLAG_NO_RETRY);
}

TEST(OpRetryLiteStateTest, DuplicateAcquireIsRejectedWithoutLeakingReference)
{
    OpRetryLite retry;
    ASSERT_TRUE(Acquire(retry, BACKGROUND_LITE_TYPE_TASK_EXCEPTION));

    bool acquired = true;
    EXPECT_EQ(retry.AcquireRetryFlag(BACKGROUND_LITE_TYPE_TASK_EXCEPTION, acquired), HCCL_E_INTERNAL);
    EXPECT_FALSE(acquired);

    Release(retry, BACKGROUND_LITE_TYPE_TASK_EXCEPTION);
    EXPECT_EQ(retry.GetRetryFlag(), FLAG_NO_RETRY);
    EXPECT_TRUE(retry.TryMarkRetrying());
}

TEST(OpRetryLiteStateTest, RecoveryStatusRejectsCompetingTransitionsUntilReset)
{
    OpRetryLite retry;
    RecoveryStatus oldStatus = RECOVERY_STATUS_NS_RECOVERY;
    EXPECT_EQ(retry.GetRecoveryStatus(), RECOVERY_STATUS_DEFAULT);
    EXPECT_TRUE(retry.RecoveryStatusCheck0AndSet(RECOVERY_STATUS_OP_RETRY, oldStatus));
    EXPECT_EQ(oldStatus, RECOVERY_STATUS_DEFAULT);
    EXPECT_EQ(retry.GetRecoveryStatus(), RECOVERY_STATUS_OP_RETRY);
    EXPECT_FALSE(retry.RecoveryStatusCheck0AndSet(RECOVERY_STATUS_NS_RECOVERY, oldStatus));
    EXPECT_EQ(oldStatus, RECOVERY_STATUS_OP_RETRY);
    EXPECT_EQ(retry.GetRecoveryStatus(), RECOVERY_STATUS_OP_RETRY);

    retry.ResetRecoveryStatus();
    EXPECT_TRUE(retry.RecoveryStatusCheck0AndSet(RECOVERY_STATUS_NS_RECOVERY, oldStatus));
    EXPECT_EQ(oldStatus, RECOVERY_STATUS_DEFAULT);
    EXPECT_EQ(retry.GetRecoveryStatus(), RECOVERY_STATUS_NS_RECOVERY);
    retry.ResetRecoveryStatus();
    EXPECT_EQ(retry.GetRecoveryStatus(), RECOVERY_STATUS_DEFAULT);
}

TEST(OpRetryLiteStateTest, ConcurrentReadersBlockRetryUntilBothRelease)
{
    OpRetryLite retry;
    std::promise<bool> firstReady;
    std::promise<bool> secondReady;
    std::promise<void> release;
    auto releaseReaders = release.get_future().share();
    auto reader = [&](BackgroundLiteType type, std::promise<bool>& ready) {
        const bool acquired = Acquire(retry, type);
        ready.set_value(acquired);
        releaseReaders.wait();
        if (acquired) {
            Release(retry, type);
        }
    };
    std::thread first(reader, BACKGROUND_LITE_TYPE_TASK_EXCEPTION, std::ref(firstReady));
    std::thread second(reader, BACKGROUND_LITE_TYPE_RTSQ_POLL_COMPLETION, std::ref(secondReady));
    EXPECT_TRUE(firstReady.get_future().get());
    EXPECT_TRUE(secondReady.get_future().get());
    EXPECT_EQ(retry.GetRetryFlag(), FLAG_CANNOT_RETRY);
    EXPECT_FALSE(retry.TryMarkRetrying());
    EXPECT_FALSE(retry.TryMarkNoNeedRetry());
    release.set_value();
    first.join();
    second.join();
    EXPECT_EQ(retry.GetRetryFlag(), FLAG_NO_RETRY);
    EXPECT_TRUE(retry.TryMarkRetrying());
}

hcomm::OpRetryKfcCommand currentCommand{hcomm::OpRetryKfcCommand::NONE};
HcclChannelUrmaRes channelInfo{};

HcclResult ReadCommand(AicpuOpRetryHdcHandler*, hcomm::OpRetryKfcCommand& command)
{
    command = currentCommand;
    return HCCL_SUCCESS;
}

HcclResult ReadChannel(AicpuOpRetryHdcHandler*, HcclChannelUrmaRes*& channel)
{
    channel = &channelInfo;
    return HCCL_SUCCESS;
}

class OpRetryCommandIsolationTest : public testing::Test {
protected:
    void SetUp() override
    {
        currentCommand = hcomm::OpRetryKfcCommand::NONE;
        MOCKER_CPP(&AicpuOpRetryHdcHandler::GetKfcCommand).stubs().will(invoke(ReadCommand));
        MOCKER_CPP(&AicpuOpRetryHdcHandler::GetChannelInfo).stubs().will(invoke(ReadChannel));
        first.Init(nullptr, nullptr);
        second.Init(nullptr, nullptr);
    }

    void TearDown() override { GlobalMockObject::verify(); }

    void ExpectCommand(OpRetryLite& retry, hcomm::OpRetryKfcCommand expected)
    {
        hcomm::OpRetryKfcCommand command{hcomm::OpRetryKfcCommand::NONE};
        HcclChannelUrmaRes* channelInfo = nullptr;
        ASSERT_EQ(retry.OpRetryGetCmd(command, &channelInfo), HCCL_SUCCESS);
        EXPECT_EQ(static_cast<int>(command), static_cast<int>(expected));
    }

    OpRetryLite first;
    OpRetryLite second;
};

TEST_F(OpRetryCommandIsolationTest, SameCommandIsDeliveredOnceToEachInstance)
{
    currentCommand = hcomm::OpRetryKfcCommand::OPRETRY_STOP_EXEC;
    ExpectCommand(first, currentCommand);
    ExpectCommand(second, currentCommand);
    ExpectCommand(first, hcomm::OpRetryKfcCommand::NONE);
    ExpectCommand(second, hcomm::OpRetryKfcCommand::NONE);
}

TEST_F(OpRetryCommandIsolationTest, OtherInstanceCannotResetCommandHistory)
{
    currentCommand = hcomm::OpRetryKfcCommand::OPRETRY_STOP_EXEC;
    ExpectCommand(first, currentCommand);
    currentCommand = hcomm::OpRetryKfcCommand::NONE;
    ExpectCommand(second, hcomm::OpRetryKfcCommand::NONE);
    currentCommand = hcomm::OpRetryKfcCommand::OPRETRY_STOP_EXEC;
    ExpectCommand(first, hcomm::OpRetryKfcCommand::NONE);
}

TEST_F(OpRetryCommandIsolationTest, StopAndExitCommandsRemainVisibleOnRepeatedReads)
{
    for (const auto command : {hcomm::OpRetryKfcCommand::OPRETRY_EXIT, hcomm::OpRetryKfcCommand::OPRETRY_STOP_LAUNCH}) {
        currentCommand = command;
        ExpectCommand(first, currentCommand);
        ExpectCommand(first, currentCommand);
        ExpectCommand(second, currentCommand);
    }
}

TEST_F(OpRetryCommandIsolationTest, RetryCommandReturnsChannelInformationToEachInstance)
{
    currentCommand = hcomm::OpRetryKfcCommand::OPRETRY_RETRY;
    hcomm::OpRetryKfcCommand command{hcomm::OpRetryKfcCommand::NONE};
    HcclChannelUrmaRes* firstChannel = nullptr;
    HcclChannelUrmaRes* secondChannel = nullptr;
    ASSERT_EQ(first.OpRetryGetCmd(command, &firstChannel), HCCL_SUCCESS);
    EXPECT_EQ(static_cast<int>(command), static_cast<int>(currentCommand));
    EXPECT_EQ(firstChannel, &channelInfo);
    ASSERT_EQ(second.OpRetryGetCmd(command, &secondChannel), HCCL_SUCCESS);
    EXPECT_EQ(static_cast<int>(command), static_cast<int>(currentCommand));
    EXPECT_EQ(secondChannel, &channelInfo);
}
} // namespace
