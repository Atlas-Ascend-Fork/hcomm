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
#include <securec.h>
#include <memory>
#include <cstdlib>
#include <deque>
#include <dlfcn.h>
#include <optional>
#include <sched.h>
#include "aicpu_opunfold_kernel.h"
#include "coll_comm_aicpu_mgr.h"
#include "hcomm_primitives.h"
#include "adapter_rts.h"
#include "comm_engine/thread/device/device_thread_pub.h"
#include "rtsq_base.h"
#include "stream_lite.h"
#include "aicpu_op_retry_aicpu_def.h"
#include "coll_comm_aicpu.h"
#include "ns_recovery/aicpu/ns_recovery_lite.h"

HcclResult UnfoldWithOpRetry(HcclCcKernelParam*, CollCommAicpu*);
HcclResult HcclOpExecFsmInitProcess(
    HcclCcKernelParam*, CollCommAicpu*, hcomm::HcclOpExecFSM&, hcomm::OpRetryKfcErrType&, hcomm::HcclOpIdentifier&);
HcclResult HcclOpExecFsmStoppingProcess(
    CollCommAicpu*, hcomm::HcclOpExecFSM&, hcomm::OpRetryKfcErrType&, uint32_t, hcomm::HcclOpIdentifier&);
HcclResult HcclOpExecFsmWaitRetryProcess(
    CollCommAicpu*, hcomm::HcclOpExecFSM&, hcomm::OpRetryKfcErrType&, uint32_t, hcomm::HcclOpIdentifier&);
HcclResult UpdateSuspendStatus(
    CollCommAicpu*, hcomm::HcclOpExecFSM&, hcomm::OpRetryKfcErrType&, uint32_t, const hcomm::HcclOpIdentifier&);
HcclResult WaitFinishWhileLoop(HcclCcKernelParam*, CollCommAicpu*, const uint32_t&);
HcclResult HcclOpExecFsmWaitEndProcess(
    HcclCcKernelParam*, CollCommAicpu*, hcomm::HcclOpExecFSM&, hcomm::OpRetryKfcErrType&, uint32_t, const uint32_t&,
    hcomm::HcclOpIdentifier&);
HcclResult QuerySqStatusByHeadOrTail(ThreadHandle, bool, uint32_t&);
HcclResult QuerySqDepth(ThreadHandle, uint32_t&);
HcclResult HcclOpExecFsmStoppedProcess(
    hcomm::HcclOpExecFSM&, hcomm::OpRetryKfcErrType&, uint32_t, CollCommAicpu*, ThreadHandle, uint32_t, uint32_t,
    hcomm::HcclOpIdentifier&);
HcclResult HcclOpExecFsmRetryProcess(
    HcclCcKernelParam*, CollCommAicpu*, hcomm::HcclOpExecFSM&, hcomm::OpRetryKfcErrType&, uint32_t&, uint32_t&,
    uint32_t&, hcomm::HcclOpIdentifier&);
HcclResult HcclOpExecFsmEndProcess(CollCommAicpu*, const hcomm::HcclOpIdentifier&, uint32_t);
HcclResult ResetOpRetryException(CollCommAicpu*);
HcclResult SendTaskExceptionByMBox(CollCommAicpu*);

namespace {
using hcomm::HcclOpExecFSM;

class AicpuOpRetryFsmTest : public testing::Test {
protected:
    static HcclResult ReadHdc(hccl::HDCommunicate*, u32 offset, u32 size, u8* data)
    {
        ++readCalls_;
        if (readResult_ != HCCL_SUCCESS) {
            return readResult_;
        }
        if (offset == 0 && size == sizeof(command_)) {
            return memcpy_s(data, size, &command_, sizeof(command_)) == EOK ? HCCL_SUCCESS : HCCL_E_INTERNAL;
        }
        if (offset == sizeof(command_) && size == sizeof(channelAddress_)) {
            return memcpy_s(data, size, &channelAddress_, sizeof(channelAddress_)) == EOK ? HCCL_SUCCESS :
                                                                                            HCCL_E_INTERNAL;
        }
        return HCCL_E_PARA;
    }

    static HcclResult WriteHdc(hccl::HDCommunicate*, u32 offset, u32 size, u8* data)
    {
        ++writeCalls_;
        if (writeResult_ != HCCL_SUCCESS) {
            return writeResult_;
        }
        if (offset != 0 || size != sizeof(reportedStatus_)) {
            return HCCL_E_PARA;
        }
        return memcpy_s(&reportedStatus_, sizeof(reportedStatus_), data, size) == EOK ? HCCL_SUCCESS : HCCL_E_INTERNAL;
    }

    static HcclResult ResetException(CollCommAicpu*) { return resetResult_; }

    static HcclResult QuerySqHead(ThreadHandle, bool head, uint32_t& sqePos)
    {
        if (!head) {
            return HCCL_E_PARA;
        }
        sqePos = sqHead_;
        return HCCL_SUCCESS;
    }

    static HcclResult QueryDepth(ThreadHandle, uint32_t& sqDepth)
    {
        sqDepth = sqDepth_;
        return HCCL_SUCCESS;
    }

    static HcclResult CleanDevice(CollCommAicpu*)
    {
        ++cleanCalls_;
        return cleanResult_;
    }

    static HcclResult ResumeDevice(CollCommAicpu* comm, HcclChannelUrmaRes* channels)
    {
        ++resumeCalls_;
        EXPECT_EQ(reinterpret_cast<uint64_t>(channels), channelAddress_);
        if (resumeResult_ == HCCL_SUCCESS) {
            EXPECT_TRUE(comm->GetOpRetryLite().TryMarkNoNeedRetry());
        }
        return resumeResult_;
    }

    void SetUp() override
    {
        readResult_ = writeResult_ = resetResult_ = cleanResult_ = resumeResult_ = HCCL_SUCCESS;
        readCalls_ = writeCalls_ = cleanCalls_ = resumeCalls_ = 0;
        command_ = hcomm::OpRetryKfcCommand::NONE;
        reportedStatus_ = hcomm::OpRetryKfcExecStatus{};
        comm_.nsRecoveryLitePtr_ = std::make_shared<hccl::NsRecoveryLite>();
        comm_.GetOpRetryLite().Init(std::make_shared<hccl::HDCommunicate>(), std::make_shared<hccl::HDCommunicate>());
        MOCKER_CPP(&hccl::HDCommunicate::Get).stubs().will(invoke(ReadHdc));
        MOCKER_CPP(&hccl::HDCommunicate::Put).stubs().will(invoke(WriteHdc));
        MOCKER(ResetOpRetryException).stubs().will(invoke(ResetException));
        MOCKER_CPP(&CollCommAicpu::Clean).stubs().will(invoke(CleanDevice));
        MOCKER_CPP(&CollCommAicpu::Resume).stubs().will(invoke(ResumeDevice));
        MOCKER(SendTaskExceptionByMBox).stubs().will(returnValue(HCCL_SUCCESS));
    }

    void TearDown() override { GlobalMockObject::verify(); }

    CollCommAicpu comm_;
    hcomm::HcclOpIdentifier opId_{};
    inline static hcomm::OpRetryKfcCommand command_{hcomm::OpRetryKfcCommand::NONE};
    inline static uint64_t channelAddress_ = 0x12340000ULL;
    inline static hcomm::OpRetryKfcExecStatus reportedStatus_{};
    inline static HcclResult readResult_ = HCCL_SUCCESS;
    inline static HcclResult writeResult_ = HCCL_SUCCESS;
    inline static HcclResult resetResult_ = HCCL_SUCCESS;
    inline static uint32_t sqHead_ = 0;
    inline static uint32_t sqDepth_ = 1024;
    inline static HcclResult cleanResult_ = HCCL_SUCCESS;
    inline static HcclResult resumeResult_ = HCCL_SUCCESS;
    inline static u32 readCalls_ = 0;
    inline static u32 writeCalls_ = 0;
    inline static u32 cleanCalls_ = 0;
    inline static u32 resumeCalls_ = 0;
};

TEST_F(AicpuOpRetryFsmTest, InitReportsDirectionAndSharesSequenceForSamePeer)
{
    HcclCcKernelParam param{};
    param.userRank = 2;
    param.sendRecvRemoteRank = 7;
    param.streamId = 13;
    ASSERT_EQ(strcpy_s(param.tag, sizeof(param.tag), "peer-op"), EOK);
    uint32_t expectedIndex = 1;
    for (auto command : {HCCL_CMD_SEND, HCCL_CMD_RECEIVE}) {
        param.cmdType = command;
        auto state = HcclOpExecFSM::HCCL_OP_EXEC_FSM_INIT;
        auto error = hcomm::OpRetryKfcErrType::NONE;
        ASSERT_EQ(HcclOpExecFsmInitProcess(&param, &comm_, state, error, opId_), HCCL_SUCCESS);
        ASSERT_EQ(state, HcclOpExecFSM::HCCL_OP_EXEC_FSM_LAUNCH);
        EXPECT_EQ(reportedStatus_.kfcStatus, hcomm::OpRetryKfcStatus::OPRETRY_RUNNING);
        const auto& id = reportedStatus_.kfcRetryInfo.opId;
        EXPECT_TRUE(id.isSendRecv);
        EXPECT_EQ(id.srcRank, command == HCCL_CMD_SEND ? 2U : 7U);
        EXPECT_EQ(id.dstRank, command == HCCL_CMD_SEND ? 7U : 2U);
        EXPECT_EQ(id.index, expectedIndex++);
        EXPECT_EQ(id.streamId, 13U);
        EXPECT_STREQ(id.tag, "peer-op");
    }
}

TEST_F(AicpuOpRetryFsmTest, InitStopsBeforePublishingWhenRecoveryOwnsCommunicator)
{
    hccl::RecoveryStatus previous = hccl::RECOVERY_STATUS_DEFAULT;
    ASSERT_TRUE(comm_.GetOpRetryLite().RecoveryStatusCheck0AndSet(hccl::RECOVERY_STATUS_NS_RECOVERY, previous));
    HcclCcKernelParam param{};
    param.cmdType = HCCL_CMD_BATCH_SEND_RECV;
    auto state = HcclOpExecFSM::HCCL_OP_EXEC_FSM_INIT;
    auto error = hcomm::OpRetryKfcErrType::NONE;
    EXPECT_EQ(HcclOpExecFsmInitProcess(&param, &comm_, state, error, opId_), HCCL_SUCCESS);
    EXPECT_EQ(state, HcclOpExecFSM::HCCL_OP_EXEC_FSM_STOP_LAUNCH);
    EXPECT_EQ(writeCalls_, 0U);
}

TEST_F(AicpuOpRetryFsmTest, InitExitsOnExhaustedIndexBeforeReportingRunning)
{
    HcclCcKernelParam param{};
    param.cmdType = HCCL_CMD_ALLREDUCE;
    comm_.opExecIndexMap_[param.userRank] = UINT32_MAX;
    auto state = HcclOpExecFSM::HCCL_OP_EXEC_FSM_INIT;
    auto error = hcomm::OpRetryKfcErrType::NONE;
    EXPECT_EQ(HcclOpExecFsmInitProcess(&param, &comm_, state, error, opId_), HCCL_E_INTERNAL);
    EXPECT_EQ(state, HcclOpExecFSM::HCCL_OP_EXEC_FSM_ERROR);
    EXPECT_EQ(error, hcomm::OpRetryKfcErrType::INNER);
    EXPECT_EQ(writeCalls_, 0U);
}

TEST_F(AicpuOpRetryFsmTest, InitFailsWhenHostStatusCannotBeWritten)
{
    HcclCcKernelParam param{};
    param.cmdType = HCCL_CMD_ALLREDUCE;
    writeResult_ = HCCL_E_RUNTIME;
    auto state = HcclOpExecFSM::HCCL_OP_EXEC_FSM_INIT;
    auto error = hcomm::OpRetryKfcErrType::NONE;
    EXPECT_NE(HcclOpExecFsmInitProcess(&param, &comm_, state, error, opId_), HCCL_SUCCESS);
    EXPECT_EQ(state, HcclOpExecFSM::HCCL_OP_EXEC_FSM_ERROR);
    EXPECT_EQ(error, hcomm::OpRetryKfcErrType::EXEC);
}

TEST_F(AicpuOpRetryFsmTest, UnfoldReportsLaunchQueryErrorWithOriginalOpAndReturnsDriverFailure)
{
    HcclCcKernelParam param{};
    param.cmdType = HCCL_CMD_ALLREDUCE;
    ASSERT_EQ(strcpy_s(param.tag, sizeof(param.tag), "launch-error"), EOK);
    MOCKER(QuerySqStatusByHeadOrTail).expects(once()).will(returnValue(HCCL_E_DRV));
    EXPECT_EQ(UnfoldWithOpRetry(&param, &comm_), HCCL_E_DRV);
    EXPECT_EQ(writeCalls_, 2U);
    EXPECT_EQ(reportedStatus_.kfcStatus, hcomm::OpRetryKfcStatus::OPRETRY_ERROR);
    EXPECT_EQ(reportedStatus_.kfcError, hcomm::OpRetryKfcErrType::INNER);
    EXPECT_STREQ(reportedStatus_.kfcRetryInfo.opId.tag, "launch-error");
    EXPECT_EQ(reportedStatus_.kfcRetryInfo.retryCount, 0U);
}

TEST_F(AicpuOpRetryFsmTest, UnfoldAcknowledgesNsRecoveryWithoutLaunching)
{
    hccl::RecoveryStatus oldStatus = hccl::RECOVERY_STATUS_DEFAULT;
    ASSERT_TRUE(comm_.GetOpRetryLite().RecoveryStatusCheck0AndSet(hccl::RECOVERY_STATUS_NS_RECOVERY, oldStatus));
    comm_.nsRecoveryLitePtr_->SetNeedClean(true);
    HcclCcKernelParam param{};
    param.cmdType = HCCL_CMD_ALLREDUCE;
    MOCKER(QuerySqStatusByHeadOrTail).expects(never());
    EXPECT_EQ(UnfoldWithOpRetry(&param, &comm_), HCCL_E_SUSPENDING);
    EXPECT_EQ(writeCalls_, 1U);
    EXPECT_EQ(reportedStatus_.kfcStatus, hcomm::OpRetryKfcStatus::OPRETRY_ERROR);
    EXPECT_EQ(comm_.GetOpRetryLite().GetRecoveryStatus(), hccl::RECOVERY_STATUS_NS_RECOVERY);
}

TEST_F(AicpuOpRetryFsmTest, HostStopDuringOutstandingWorkTransitionsToStopping)
{
    HcclCcKernelParam param{};
    comm_.SetCommmStatus(HCCL_COMM_STATUS_READY);
    command_ = hcomm::OpRetryKfcCommand::OPRETRY_STOP_LAUNCH;
    MOCKER(QuerySqStatusByHeadOrTail).expects(exactly(2)).will(invoke(+[](ThreadHandle, bool head, uint32_t& pos) {
        pos = head ? 1U : 2U;
        return HCCL_SUCCESS;
    }));
    auto state = HcclOpExecFSM::HCCL_OP_EXEC_FSM_WAIT_END;
    auto error = hcomm::OpRetryKfcErrType::NONE;
    EXPECT_EQ(HcclOpExecFsmWaitEndProcess(&param, &comm_, state, error, 0, 1U, opId_), HCCL_E_SUSPENDING);
    EXPECT_EQ(state, HcclOpExecFSM::HCCL_OP_EXEC_FSM_STOPPING);
    EXPECT_EQ(comm_.GetOpRetryLite().GetRetryFlag(), hccl::FLAG_RETRYING);
    EXPECT_EQ(comm_.GetOpRetryLite().GetRecoveryStatus(), hccl::RECOVERY_STATUS_DEFAULT);
    EXPECT_EQ(reportedStatus_.kfcError, hcomm::OpRetryKfcErrType::SDMA_UB);
}

class OpRetryKernelEntryTest : public AicpuOpRetryFsmTest {
protected:
    void SetUp() override
    {
        AicpuOpRetryFsmTest::SetUp();
        const char* previous = std::getenv("LD_LIBRARY_PATH");
        if (previous != nullptr) {
            oldSearchPath_ = previous;
        }
        Dl_info library{};
        ASSERT_NE(dladdr(dlsym(RTLD_DEFAULT, "UtHcclOpUnfold"), &library), 0);
        const std::string path(library.dli_fname);
        const auto separator = path.rfind('/');
        ASSERT_NE(separator, std::string::npos);
        ASSERT_EQ(setenv("LD_LIBRARY_PATH", path.substr(0, separator).c_str(), 1), 0);
        param_ = new (storage_) HcclCcKernelParam{};
        ASSERT_EQ(
            strcpy_s(param_->hcclDeviceSoName, sizeof(param_->hcclDeviceSoName), path.substr(separator + 1).c_str()),
            EOK);
        ASSERT_EQ(strcpy_s(param_->unfoldFuncName, sizeof(param_->unfoldFuncName), "UtHcclOpUnfold"), EOK);
        ASSERT_EQ(strcpy_s(param_->commName, sizeof(param_->commName), "ut_kernel_retry"), EOK);
        param_->opParamSize = 2;
        param_->cmdType = HCCL_CMD_ALLREDUCE;
        param_->retryWaitTimeout = 1;
        stream_ = std::make_unique<Hccl::StreamLite>(0, 0, 0, 0);
        param_->aicpuMainThread = reinterpret_cast<ThreadHandle>(stream_.get());
        comm_.SetCommmStatus(HCCL_COMM_STATUS_READY);
        MOCKER(hrtGetDeviceType).stubs().with(outBound(DevType::DEV_TYPE_950)).will(returnValue(HCCL_SUCCESS));
        MOCKER(sched_setscheduler).stubs().will(returnValue(0));
        MOCKER(HcommThreadUnwrapHandle).stubs().will(returnValue(static_cast<HcommResult>(HCOMM_SUCCESS)));
        MOCKER(HcommThreadGetStreamLite).stubs().will(invoke(+[](ThreadHandle handle, void** stream) -> HcommResult {
            *stream = reinterpret_cast<void*>(handle);
            return HCOMM_SUCCESS;
        }));
        using GetCurrentCommByGroup = CollCommAicpu* (CollCommAicpuMgr::*)(const std::string&);
        MOCKER(HcommAcquireComm).expects(once()).will(returnValue(int32_t{0}));
        MOCKER_CPP(&CollCommAicpuMgr::GetCurrentComm, GetCurrentCommByGroup).expects(once()).will(returnValue(&comm_));
        MOCKER(HcommReleaseComm).expects(once()).will(returnValue(int32_t{0}));
    }

    void TearDown() override
    {
        if (oldSearchPath_) {
            setenv("LD_LIBRARY_PATH", oldSearchPath_->c_str(), 1);
        } else {
            unsetenv("LD_LIBRARY_PATH");
        }
        AicpuOpRetryFsmTest::TearDown();
    }

    alignas(HcclCcKernelParam) uint8_t storage_[sizeof(HcclCcKernelParam) + 2]{};
    HcclCcKernelParam* param_ = nullptr;
    std::unique_ptr<Hccl::StreamLite> stream_;
    std::optional<std::string> oldSearchPath_;
};

TEST_F(OpRetryKernelEntryTest, HostStopThenRetryLaunchesAgainAndReportsCompletion)
{
    using Command = hcomm::OpRetryKfcCommand;
    // First launch covers [10,14), and its SQ head is at 11 when the host stops execution.
    // After reset, the second launch covers [0,4) and completes at 4.
    MOCKER_CPP(&Hccl::RtsqBase::QuerySqTail)
        .expects(exactly(6))
        .will(returnValue(10U))
        .then(returnValue(14U))
        .then(returnValue(14U))
        .then(returnValue(0U))
        .then(returnValue(4U))
        .then(returnValue(4U));
    MOCKER_CPP(&Hccl::RtsqBase::QuerySqHead)
        .expects(exactly(3))
        .will(returnValue(11U))
        .then(returnValue(11U))
        .then(returnValue(4U));
    static std::deque<Command> commands;
    commands = {Command::OPRETRY_STOP_LAUNCH, Command::OPRETRY_STOP_EXEC, Command::NONE, Command::OPRETRY_RETRY};
    MOCKER_CPP(&hccl::AicpuOpRetryHdcHandler::GetKfcCommand)
        .stubs()
        .will(invoke(+[](hccl::AicpuOpRetryHdcHandler*, Command& command) {
            if (commands.empty()) {
                return HCCL_E_INTERNAL;
            }
            command = commands.front();
            commands.pop_front();
            return HCCL_SUCCESS;
        }));

    EXPECT_EQ(RunAicpuOpUnfold(param_), HCCL_SUCCESS);
    EXPECT_TRUE(commands.empty());
    EXPECT_EQ(param_->opParamData[0], 2U);
    EXPECT_EQ(cleanCalls_, 1U);
    EXPECT_EQ(resumeCalls_, 1U);
    EXPECT_EQ(reportedStatus_.kfcStatus, hcomm::OpRetryKfcStatus::END);
    EXPECT_EQ(reportedStatus_.kfcRetryInfo.retryCount, 1U);
    EXPECT_EQ(comm_.GetCommmStatus(), HCCL_COMM_STATUS_READY);
    EXPECT_EQ(comm_.GetOpRetryLite().GetRecoveryStatus(), hccl::RECOVERY_STATUS_DEFAULT);
}

TEST_F(OpRetryKernelEntryTest, UnfoldFailureIsReportedAndCommunicatorReleased)
{
    param_->opParamData[1] = static_cast<uint8_t>(HCCL_E_RUNTIME);
    MOCKER_CPP(&Hccl::RtsqBase::QuerySqTail).stubs().will(returnValue(1U));
    EXPECT_EQ(RunAicpuOpUnfold(param_), HCCL_E_RUNTIME);
    EXPECT_EQ(param_->opParamData[0], 1U);
    EXPECT_EQ(reportedStatus_.kfcStatus, hcomm::OpRetryKfcStatus::OPRETRY_ERROR);
    EXPECT_EQ(reportedStatus_.kfcError, hcomm::OpRetryKfcErrType::INNER);
}

TEST_F(OpRetryKernelEntryTest, SuspendedCommunicatorIsReleasedBeforeUnfold)
{
    comm_.SetCommmStatus(HCCL_COMM_STATUS_SUSPENDING);
    EXPECT_EQ(RunAicpuOpUnfold(param_), 301U);
    EXPECT_EQ(param_->opParamData[0], 0U);
    EXPECT_EQ(writeCalls_, 0U);
}

TEST_F(AicpuOpRetryFsmTest, WaitChecksInvalidCommHostExitAndPendingNsClean)
{
    HcclCcKernelParam param{};
    param.retryWaitTimeout = 1;
    MOCKER(QuerySqStatusByHeadOrTail).stubs().will(invoke(+[](ThreadHandle, bool head, uint32_t& position) {
        position = head ? 1U : 2U;
        return HCCL_SUCCESS;
    }));
    comm_.SetCommmStatus(HCCL_COMM_STATUS_INVALID);
    EXPECT_EQ(WaitFinishWhileLoop(&param, &comm_, 0), HCCL_E_INTERNAL);
    comm_.SetCommmStatus(HCCL_COMM_STATUS_READY);
    command_ = hcomm::OpRetryKfcCommand::OPRETRY_EXIT;
    EXPECT_EQ(WaitFinishWhileLoop(&param, &comm_, 0), HCCL_E_INTERNAL);
    comm_.GetNsRecoveryLitePtr()->SetNeedClean(true);
    EXPECT_EQ(WaitFinishWhileLoop(&param, &comm_, 0), HCCL_E_SUSPENDING);
    comm_.SetCommmStatus(HCCL_COMM_STATUS_SUSPENDING);
    EXPECT_EQ(WaitFinishWhileLoop(&param, &comm_, 0), HCCL_E_INTERNAL);
}

TEST_F(OpRetryKernelEntryTest, NsRecoveryStopsKernelAfterFirstLaunch)
{
    comm_.GetNsRecoveryLitePtr()->SetNeedClean(true);
    MOCKER_CPP(&Hccl::RtsqBase::QuerySqTail).expects(once()).will(returnValue(1U));
    EXPECT_EQ(RunAicpuOpUnfold(param_), HCCL_E_SUSPENDING);
    EXPECT_EQ(param_->opParamData[0], 1U);
    EXPECT_EQ(reportedStatus_.kfcStatus, hcomm::OpRetryKfcStatus::OPRETRY_ERROR);
    EXPECT_EQ(comm_.GetOpRetryLite().GetRecoveryStatus(), hccl::RECOVERY_STATUS_DEFAULT);
}

TEST_F(AicpuOpRetryFsmTest, KernelRejectsInvalidPayloadBeforeAcquiringCommunicator)
{
    MOCKER(hrtGetDeviceType).stubs().with(outBound(DevType::DEV_TYPE_950)).will(returnValue(HCCL_SUCCESS));
    MOCKER(sched_setscheduler).stubs().will(returnValue(0));
    MOCKER(HcommAcquireComm).expects(never());
    EXPECT_EQ(RunAicpuOpUnfold(nullptr), HCCL_E_PARA);
    HcclCcKernelParam empty{};
    EXPECT_EQ(RunAicpuOpUnfold(&empty), HCCL_E_PARA);
}

struct StoppingCase {
    hcomm::OpRetryKfcCommand command;
    HcclResult readResult;
    HcclOpExecFSM expectedState;
    hcomm::OpRetryKfcErrType expectedError;
    HcclResult expectedResult;
};

class AicpuStoppingTransitionTest : public AicpuOpRetryFsmTest, public testing::WithParamInterface<StoppingCase> {};

TEST_P(AicpuStoppingTransitionTest, CommandDeterminesTransitionAndReleasesRecoveryOwnership)
{
    const auto& entry = GetParam();
    command_ = entry.command;
    readResult_ = entry.readResult;
    auto state = HcclOpExecFSM::HCCL_OP_EXEC_FSM_STOPPING;
    hcomm::OpRetryKfcErrType error = hcomm::OpRetryKfcErrType::NONE;
    EXPECT_EQ(HcclOpExecFsmStoppingProcess(&comm_, state, error, 2, opId_), entry.expectedResult);
    EXPECT_EQ(state, entry.expectedState);
    EXPECT_EQ(error, entry.expectedError);
    EXPECT_EQ(comm_.GetOpRetryLite().GetRecoveryStatus(), hccl::RECOVERY_STATUS_DEFAULT);
}

INSTANTIATE_TEST_SUITE_P(
    HostCommands, AicpuStoppingTransitionTest,
    testing::Values(
        StoppingCase{
            hcomm::OpRetryKfcCommand::NONE, HCCL_SUCCESS, HcclOpExecFSM::HCCL_OP_EXEC_FSM_STOPPING,
            hcomm::OpRetryKfcErrType::NONE, HCCL_SUCCESS},
        StoppingCase{
            hcomm::OpRetryKfcCommand::OPRETRY_STOP_LAUNCH, HCCL_SUCCESS, HcclOpExecFSM::HCCL_OP_EXEC_FSM_STOPPING,
            hcomm::OpRetryKfcErrType::NONE, HCCL_SUCCESS},
        StoppingCase{
            hcomm::OpRetryKfcCommand::OPRETRY_RETRY, HCCL_SUCCESS, HcclOpExecFSM::HCCL_OP_EXEC_FSM_STOPPING,
            hcomm::OpRetryKfcErrType::NONE, HCCL_SUCCESS},
        StoppingCase{
            hcomm::OpRetryKfcCommand::OPRETRY_STOP_EXEC, HCCL_SUCCESS, HcclOpExecFSM::HCCL_OP_EXEC_FSM_STOPPED,
            hcomm::OpRetryKfcErrType::NONE, HCCL_SUCCESS},
        StoppingCase{
            hcomm::OpRetryKfcCommand::OPRETRY_EXIT, HCCL_SUCCESS, HcclOpExecFSM::HCCL_OP_EXEC_FSM_ERROR,
            hcomm::OpRetryKfcErrType::EXIT, HCCL_SUCCESS},
        // OpRetryKfcCommand枚举之外的编码, 验证未识别命令走ERROR分支
        // 注意: 取0xFF而非紧邻枚举的值, 后续新增命令不会与本用例冲突
        StoppingCase{
            static_cast<hcomm::OpRetryKfcCommand>(0xFF), HCCL_SUCCESS, HcclOpExecFSM::HCCL_OP_EXEC_FSM_ERROR,
            hcomm::OpRetryKfcErrType::EXEC, HCCL_SUCCESS},
        StoppingCase{
            hcomm::OpRetryKfcCommand::NONE, HCCL_E_RUNTIME, HcclOpExecFSM::HCCL_OP_EXEC_FSM_ERROR,
            hcomm::OpRetryKfcErrType::EXEC, HCCL_E_RUNTIME},
        StoppingCase{
            hcomm::OpRetryKfcCommand::OPRETRY_REPORT_RETRY_ERR, HCCL_SUCCESS, HcclOpExecFSM::HCCL_OP_EXEC_FSM_ERROR,
            hcomm::OpRetryKfcErrType::EXIT, HCCL_E_OPRETRY_FAIL}));

TEST_F(AicpuOpRetryFsmTest, StoppingLeavesNsRecoveryOwnershipIntact)
{
    auto& lite = comm_.GetOpRetryLite();
    hccl::RecoveryStatus oldStatus = hccl::RECOVERY_STATUS_DEFAULT;
    ASSERT_TRUE(lite.RecoveryStatusCheck0AndSet(hccl::RECOVERY_STATUS_NS_RECOVERY, oldStatus));
    auto state = HcclOpExecFSM::HCCL_OP_EXEC_FSM_STOPPING;
    hcomm::OpRetryKfcErrType error = hcomm::OpRetryKfcErrType::NONE;
    EXPECT_EQ(HcclOpExecFsmStoppingProcess(&comm_, state, error, 2, opId_), HCCL_SUCCESS);
    EXPECT_EQ(state, HcclOpExecFSM::HCCL_OP_EXEC_FSM_STOP_LAUNCH);
    EXPECT_EQ(lite.GetRecoveryStatus(), hccl::RECOVERY_STATUS_NS_RECOVERY);
    EXPECT_EQ(readCalls_, 0U);
}

TEST_F(AicpuOpRetryFsmTest, WaitRetryRestoresChannelsBeforeTransitioningToRetry)
{
    command_ = hcomm::OpRetryKfcCommand::OPRETRY_RETRY;
    auto state = HcclOpExecFSM::HCCL_OP_EXEC_FSM_WAIT_RETRY;
    hcomm::OpRetryKfcErrType error = hcomm::OpRetryKfcErrType::NONE;
    EXPECT_EQ(HcclOpExecFsmWaitRetryProcess(&comm_, state, error, 2, opId_), HCCL_SUCCESS);
    EXPECT_EQ(state, HcclOpExecFSM::HCCL_OP_EXEC_FSM_RETRY);
    EXPECT_EQ(cleanCalls_, 1U);
    EXPECT_EQ(resumeCalls_, 1U);
    EXPECT_EQ(comm_.GetOpRetryLite().GetRecoveryStatus(), hccl::RECOVERY_STATUS_DEFAULT);
}

enum class RestoreFailure { RESET_EXCEPTION, CLEAN_CHANNEL, RESUME_CHANNEL };

class AicpuRestoreFailureTest : public AicpuOpRetryFsmTest, public testing::WithParamInterface<RestoreFailure> {};

TEST_P(AicpuRestoreFailureTest, FailureEntersErrorAndReleasesRecoveryOwnership)
{
    const auto stage = GetParam();
    resetResult_ = stage == RestoreFailure::RESET_EXCEPTION ? HCCL_E_RUNTIME : HCCL_SUCCESS;
    cleanResult_ = stage == RestoreFailure::CLEAN_CHANNEL ? HCCL_E_RUNTIME : HCCL_SUCCESS;
    resumeResult_ = stage == RestoreFailure::RESUME_CHANNEL ? HCCL_E_RUNTIME : HCCL_SUCCESS;
    command_ = hcomm::OpRetryKfcCommand::OPRETRY_RETRY;
    auto state = HcclOpExecFSM::HCCL_OP_EXEC_FSM_WAIT_RETRY;
    hcomm::OpRetryKfcErrType error = hcomm::OpRetryKfcErrType::NONE;
    EXPECT_EQ(HcclOpExecFsmWaitRetryProcess(&comm_, state, error, 2, opId_), HCCL_E_RUNTIME);
    EXPECT_EQ(state, HcclOpExecFSM::HCCL_OP_EXEC_FSM_ERROR);
    EXPECT_EQ(error, hcomm::OpRetryKfcErrType::INNER);
    EXPECT_EQ(comm_.GetOpRetryLite().GetRecoveryStatus(), hccl::RECOVERY_STATUS_DEFAULT);
    EXPECT_EQ(cleanCalls_, stage == RestoreFailure::RESET_EXCEPTION ? 0U : 1U);
    EXPECT_EQ(resumeCalls_, stage == RestoreFailure::RESUME_CHANNEL ? 1U : 0U);
}

INSTANTIATE_TEST_SUITE_P(
    RestoreStages, AicpuRestoreFailureTest,
    testing::Values(RestoreFailure::RESET_EXCEPTION, RestoreFailure::CLEAN_CHANNEL, RestoreFailure::RESUME_CHANNEL));

TEST_F(AicpuOpRetryFsmTest, WaitRetryReadFailureReleasesRecoveryOwnership)
{
    readResult_ = HCCL_E_RUNTIME;
    auto state = HcclOpExecFSM::HCCL_OP_EXEC_FSM_WAIT_RETRY;
    hcomm::OpRetryKfcErrType error = hcomm::OpRetryKfcErrType::NONE;
    EXPECT_EQ(HcclOpExecFsmWaitRetryProcess(&comm_, state, error, 2, opId_), HCCL_E_RUNTIME);
    EXPECT_EQ(state, HcclOpExecFSM::HCCL_OP_EXEC_FSM_ERROR);
    EXPECT_EQ(error, hcomm::OpRetryKfcErrType::EXEC);
    EXPECT_EQ(comm_.GetOpRetryLite().GetRecoveryStatus(), hccl::RECOVERY_STATUS_DEFAULT);
}

TEST_F(AicpuOpRetryFsmTest, NsSuspendSwitchesToStopLaunchAndReleasesRecoveryOwnership)
{
    comm_.GetNsRecoveryLitePtr()->SetNeedClean(true);
    auto state = HcclOpExecFSM::HCCL_OP_EXEC_FSM_WAIT_END;
    hcomm::OpRetryKfcErrType error = hcomm::OpRetryKfcErrType::NONE;
    HcclCcKernelParam opUnfoldParam{};
    uint32_t beginSqePos = 0;
    MOCKER(WaitFinishWhileLoop).stubs().will(returnValue(HCCL_E_SUSPENDING));
    EXPECT_EQ(
        HcclOpExecFsmWaitEndProcess(&opUnfoldParam, &comm_, state, error, 3, beginSqePos, opId_), HCCL_E_SUSPENDING);
    EXPECT_EQ(state, HcclOpExecFSM::HCCL_OP_EXEC_FSM_STOP_LAUNCH);
    EXPECT_EQ(comm_.GetOpRetryLite().GetRecoveryStatus(), hccl::RECOVERY_STATUS_DEFAULT);
    EXPECT_EQ(writeCalls_, 0U);
}

TEST_F(AicpuOpRetryFsmTest, RetrySuspendReportsCurrentRetryCountAndMovesToStopping)
{
    ASSERT_TRUE(comm_.GetOpRetryLite().TryMarkRetrying());
    // 构造send/recv算子标识: D2H上报必须原样携带,
    // 否则host侧POLL_AICPU_STOPED的Tag交叉校验会被空opId的!isSendRecv短路
    ASSERT_EQ(strcpy_s(opId_.tag, sizeof(opId_.tag), "ut_send_recv_tag"), EOK);
    opId_.index = 42;
    opId_.isSendRecv = true;
    auto state = HcclOpExecFSM::HCCL_OP_EXEC_FSM_WAIT_END;
    hcomm::OpRetryKfcErrType error = hcomm::OpRetryKfcErrType::NONE;
    EXPECT_EQ(UpdateSuspendStatus(&comm_, state, error, 3, opId_), HCCL_SUCCESS);
    EXPECT_EQ(state, HcclOpExecFSM::HCCL_OP_EXEC_FSM_STOPPING);
    EXPECT_EQ(error, hcomm::OpRetryKfcErrType::SDMA_UB);
    EXPECT_EQ(reportedStatus_.kfcStatus, hcomm::OpRetryKfcStatus::OPRETRY_STOP_LAUNCH);
    EXPECT_EQ(reportedStatus_.kfcRetryInfo.retryCount, 3U);
    EXPECT_STREQ(reportedStatus_.kfcRetryInfo.opId.tag, "ut_send_recv_tag");
    EXPECT_EQ(reportedStatus_.kfcRetryInfo.opId.index, 42U);
    EXPECT_TRUE(reportedStatus_.kfcRetryInfo.opId.isSendRecv);
}

TEST_F(AicpuOpRetryFsmTest, SuspendReportFailureEntersError)
{
    writeResult_ = HCCL_E_RUNTIME;
    auto state = HcclOpExecFSM::HCCL_OP_EXEC_FSM_WAIT_END;
    hcomm::OpRetryKfcErrType error = hcomm::OpRetryKfcErrType::NONE;
    EXPECT_EQ(UpdateSuspendStatus(&comm_, state, error, 3, opId_), HCCL_E_RUNTIME);
    EXPECT_EQ(state, HcclOpExecFSM::HCCL_OP_EXEC_FSM_ERROR);
    EXPECT_EQ(error, hcomm::OpRetryKfcErrType::EXEC);
}

TEST_F(AicpuOpRetryFsmTest, RetryBeginQueryFailureEntersErrorAndReleasesRecoveryOwnership)
{
    HcclCcKernelParam param{};
    uint32_t begin = 40;
    uint32_t end = 60;
    uint32_t retryCount = 0;
    auto state = HcclOpExecFSM::HCCL_OP_EXEC_FSM_RETRY;
    auto error = hcomm::OpRetryKfcErrType::NONE;
    MOCKER(QuerySqStatusByHeadOrTail)
        .expects(once())
        .with(eq(param.aicpuMainThread), eq(false))
        .will(returnValue(HCCL_E_RUNTIME));

    EXPECT_EQ(HcclOpExecFsmRetryProcess(&param, &comm_, state, error, retryCount, begin, end, opId_), HCCL_E_RUNTIME);
    EXPECT_EQ(state, HcclOpExecFSM::HCCL_OP_EXEC_FSM_ERROR);
    EXPECT_EQ(error, hcomm::OpRetryKfcErrType::INNER);
    EXPECT_EQ(comm_.GetOpRetryLite().GetRecoveryStatus(), hccl::RECOVERY_STATUS_DEFAULT);
}

class RetryExitCommandTest :
    public AicpuOpRetryFsmTest,
    public testing::WithParamInterface<hcomm::OpRetryKfcCommand> {};

TEST_P(RetryExitCommandTest, StoppedAndWaitingStatesHonorHostTermination)
{
    command_ = GetParam();
    const auto expected = command_ == hcomm::OpRetryKfcCommand::OPRETRY_EXIT ? HCCL_SUCCESS : HCCL_E_OPRETRY_FAIL;
    auto state = HcclOpExecFSM::HCCL_OP_EXEC_FSM_STOPPED;
    auto error = hcomm::OpRetryKfcErrType::NONE;
    EXPECT_EQ(HcclOpExecFsmStoppedProcess(state, error, 1, &comm_, 0, 0, 0, opId_), expected);
    EXPECT_EQ(state, HcclOpExecFSM::HCCL_OP_EXEC_FSM_ERROR);
    EXPECT_EQ(error, hcomm::OpRetryKfcErrType::EXIT);
    EXPECT_EQ(comm_.GetOpRetryLite().GetRecoveryStatus(), hccl::RECOVERY_STATUS_DEFAULT);

    command_ = hcomm::OpRetryKfcCommand::NONE;
    state = HcclOpExecFSM::HCCL_OP_EXEC_FSM_WAIT_RETRY;
    ASSERT_EQ(HcclOpExecFsmWaitRetryProcess(&comm_, state, error, 1, opId_), HCCL_SUCCESS);
    ASSERT_EQ(state, HcclOpExecFSM::HCCL_OP_EXEC_FSM_WAIT_RETRY);
    command_ = GetParam();
    error = hcomm::OpRetryKfcErrType::NONE;
    EXPECT_EQ(HcclOpExecFsmWaitRetryProcess(&comm_, state, error, 1, opId_), expected);
    EXPECT_EQ(state, HcclOpExecFSM::HCCL_OP_EXEC_FSM_ERROR);
    EXPECT_EQ(error, hcomm::OpRetryKfcErrType::EXIT);
    EXPECT_EQ(comm_.GetOpRetryLite().GetRecoveryStatus(), hccl::RECOVERY_STATUS_DEFAULT);
}

INSTANTIATE_TEST_SUITE_P(
    HostCommands, RetryExitCommandTest,
    testing::Values(hcomm::OpRetryKfcCommand::OPRETRY_EXIT, hcomm::OpRetryKfcCommand::OPRETRY_REPORT_RETRY_ERR));

TEST_F(AicpuOpRetryFsmTest, StoppedReleasesRecoveryOwnerOnCommandHeadAndDepthReadFailures)
{
    MOCKER(QuerySqStatusByHeadOrTail).expects(exactly(2)).will(returnValue(HCCL_E_RUNTIME)).then(invoke(QuerySqHead));
    MOCKER(QuerySqDepth).expects(once()).will(returnValue(HCCL_E_RUNTIME));
    readResult_ = HCCL_E_RUNTIME;
    for (const auto expectedError :
         {hcomm::OpRetryKfcErrType::EXEC, hcomm::OpRetryKfcErrType::INNER, hcomm::OpRetryKfcErrType::INNER}) {
        auto state = HcclOpExecFSM::HCCL_OP_EXEC_FSM_STOPPED;
        auto error = hcomm::OpRetryKfcErrType::NONE;
        EXPECT_EQ(HcclOpExecFsmStoppedProcess(state, error, 0, &comm_, 0, 0, 1, opId_), HCCL_E_RUNTIME);
        EXPECT_EQ(error, expectedError);
        EXPECT_EQ(state, HcclOpExecFSM::HCCL_OP_EXEC_FSM_ERROR);
        EXPECT_EQ(comm_.GetOpRetryLite().GetRecoveryStatus(), hccl::RECOVERY_STATUS_DEFAULT);
        readResult_ = HCCL_SUCCESS;
    }
}

struct StoppedRangeCase {
    uint32_t sqHead;
    uint32_t beginSqePos;
    uint32_t endSqePos;
    uint32_t sqDepth;
    bool canRetry;
};

class AicpuStoppedRangeTest : public AicpuOpRetryFsmTest, public testing::WithParamInterface<StoppedRangeCase> {};

TEST_P(AicpuStoppedRangeTest, OnlyHeadInsideCurrentOpRangeCanRetry)
{
    const StoppedRangeCase& testCase = GetParam();
    sqHead_ = testCase.sqHead;
    sqDepth_ = testCase.sqDepth;
    MOCKER(QuerySqStatusByHeadOrTail).stubs().will(invoke(QuerySqHead));
    MOCKER(QuerySqDepth).stubs().will(invoke(QueryDepth));

    auto state = HcclOpExecFSM::HCCL_OP_EXEC_FSM_STOPPED;
    hcomm::OpRetryKfcErrType error = hcomm::OpRetryKfcErrType::NONE;
    const HcclResult ret = HcclOpExecFsmStoppedProcess(
        state, error, 0, &comm_, ThreadHandle{0}, testCase.beginSqePos, testCase.endSqePos, opId_);

    if (testCase.canRetry) {
        EXPECT_EQ(ret, HCCL_SUCCESS);
        EXPECT_EQ(state, HcclOpExecFSM::HCCL_OP_EXEC_FSM_WAIT_RETRY);
        EXPECT_EQ(error, hcomm::OpRetryKfcErrType::NONE);
    } else {
        EXPECT_EQ(ret, HCCL_E_OPRETRY_FAIL);
        EXPECT_EQ(state, HcclOpExecFSM::HCCL_OP_EXEC_FSM_ERROR);
        EXPECT_EQ(error, hcomm::OpRetryKfcErrType::EXEC_CONSTRAINT);
    }
    EXPECT_EQ(comm_.GetOpRetryLite().GetRecoveryStatus(), hccl::RECOVERY_STATUS_DEFAULT);
}

INSTANTIATE_TEST_SUITE_P(
    SqPositions, AicpuStoppedRangeTest,
    testing::Values(
        StoppedRangeCase{110, 100, 120, 1024, true}, StoppedRangeCase{4, 1010, 10, 1024, true},
        StoppedRangeCase{100, 100, 120, 1024, false}, StoppedRangeCase{120, 100, 120, 1024, false},
        StoppedRangeCase{90, 100, 120, 1024, false}, StoppedRangeCase{130, 100, 120, 1024, false},
        StoppedRangeCase{1005, 1010, 10, 1024, false}));

TEST_F(AicpuOpRetryFsmTest, RejectsInvalidSqPositions)
{
    struct InvalidPositionCase {
        uint32_t sqHead;
        uint32_t beginSqePos;
        uint32_t endSqePos;
        uint32_t sqDepth;
    };
    const InvalidPositionCase cases[] = {
        {100, 100, 120, 0},
        {1024, 100, 120, 1024},
        {110, 1024, 120, 1024},
        {110, 100, 1024, 1024},
    };
    MOCKER(QuerySqStatusByHeadOrTail).stubs().will(invoke(QuerySqHead));
    MOCKER(QuerySqDepth).stubs().will(invoke(QueryDepth));

    for (const auto& testCase : cases) {
        SCOPED_TRACE(
            testing::Message() << "sqHead=" << testCase.sqHead << ", begin=" << testCase.beginSqePos
                               << ", end=" << testCase.endSqePos << ", depth=" << testCase.sqDepth);
        sqHead_ = testCase.sqHead;
        sqDepth_ = testCase.sqDepth;
        auto state = HcclOpExecFSM::HCCL_OP_EXEC_FSM_STOPPED;
        hcomm::OpRetryKfcErrType error = hcomm::OpRetryKfcErrType::NONE;

        const HcclResult ret = HcclOpExecFsmStoppedProcess(
            state, error, 0, &comm_, ThreadHandle{0}, testCase.beginSqePos, testCase.endSqePos, opId_);
        EXPECT_EQ(ret, HCCL_E_INTERNAL);
        EXPECT_EQ(state, HcclOpExecFSM::HCCL_OP_EXEC_FSM_ERROR);
        EXPECT_EQ(error, hcomm::OpRetryKfcErrType::INNER);
        EXPECT_EQ(comm_.GetOpRetryLite().GetRecoveryStatus(), hccl::RECOVERY_STATUS_DEFAULT);
    }
}

TEST_F(AicpuOpRetryFsmTest, EndReportsOperatorIdentityAndCurrentRetryCount)
{
    opId_.index = 42;
    EXPECT_EQ(HcclOpExecFsmEndProcess(&comm_, opId_, 3), HCCL_SUCCESS);
    EXPECT_EQ(reportedStatus_.kfcStatus, hcomm::OpRetryKfcStatus::END);
    EXPECT_EQ(reportedStatus_.kfcError, hcomm::OpRetryKfcErrType::NONE);
    EXPECT_EQ(reportedStatus_.kfcRetryInfo.opId.index, 42U);
    EXPECT_EQ(reportedStatus_.kfcRetryInfo.retryCount, 3U);
}
} // namespace
