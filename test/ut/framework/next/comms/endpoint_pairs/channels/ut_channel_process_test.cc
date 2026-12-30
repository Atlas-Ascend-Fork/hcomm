/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../../../ut_hcomm_base.h"
#include "endpoint_pair/endpoint_pair_pub.h"
#include "endpoint_pair/channel/channel_process_pub.h"
#include "endpoint_pair/channel/channel_param_pub.h"
#include "endpoint_pair/channel/channel_c_adpt_pub.h"
#include "channel_map_registry.h"
#include "common/process_exit_flag.h"
#include "aiv_urma_channel.h"
#include "aiv_roce_host_loc_channel.h"
#include "aicpu_ts_channel_entity.h"
#include "aicpu_ts_uboe_channel.h"
#include "aicpu_ts_uboe_ub_rtp_channel_helper.h"
#include "aicpu_ts_urma_channel.h"
#include "aiv_channel_entity.h"
#include "launch_aicpu.h"
#include "ep_mem_table_launch.h"
#include "common/process_exit_flag.h"
#include "ip_address.h"
#include "endpoint.h"
#include "mem_device_pub.h"
#include "opbase_adpt.h"
#include "ccu/ccu_urma_channel.h"
#include "hcomm_res_ccu_entity.h"
#include "base_comm_node_accessors.h"

#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <utility>

using hcomm::HCOMM_AICPU_CHANNEL_CTX_MAGIC_WORD;
using hcomm::HCOMM_AICPU_CHANNEL_CTX_VERSION;
using hcomm::HcommAicpuChannelCtx;
using hcomm::UnwrapChannelHandle;

static hcomm::ChannelHandleRegistryProc& ChannelRegistry() { return hcomm::GetChannelHandleRegistryProc(); }

// ConvertToLinkStatus 是 channel_process.cc 内 hcomm 命名空间下的自由函数(外部链接),
// 头文件未声明, 这里前向声明以便 UT 直接验证终态映射契约。
namespace hcomm {
void ConvertToLinkStatus(const std::vector<ChannelStatus>& internalStatus, std::vector<int32_t>& linkStatusList);
}

class TestChannelProcess : public TestHcommCAdptBase {
public:
    void SetUp() override { TestHcommCAdptBase::SetUp(); }
    void TearDown() override
    {
        // 持锁清四张表
        auto& registry = ChannelRegistry();
        std::lock_guard<std::mutex> lock(registry.ChannelMapMtx());
        registry.ChannelMap().clear();
        registry.ChannelD2HMap().clear();
        registry.ChannelH2DMap().clear();
        registry.ChannelDestroyHandleMap().clear();
        // 用例可能置位 teardown 失败标记（hrtGetDevice mock 仍生效，清 device 0 槽），
        // 防止残留影响后续用例/其它 fixture
        hcomm::ResetTeardownKernelFailed();
        TestHcommCAdptBase::TearDown();
    }
};

class FakeChannelForProcess : public hcomm::Channel, public hcomm::IChannelEntity {
public:
    explicit FakeChannelForProcess(
        hcomm::HcommChannelKind kind, CommEngine engine = COMM_ENGINE_RESERVED, EndpointHandle endpointHandle = nullptr)
        : hcomm::Channel(endpointHandle, HcommChannelDesc{}, engine, kind, "FakeChannelForProcess")
    {}
    HcclResult GetNotifyNum(uint32_t*) const override { return HCCL_SUCCESS; }
    HcclResult GetRemoteMems(uint32_t*, CommMem**, char***) override { return HCCL_SUCCESS; }
    hcomm::ChannelStatus GetStatus() override { return hcomm::ChannelStatus::READY; }
    const HcommChannelDesc& GetChannelDesc() const override
    {
        static HcommChannelDesc defaultDesc{};
        return defaultDesc;
    }
    HcclResult Clean() override { return HCCL_SUCCESS; }
    HcclResult Resume() override { return HCCL_SUCCESS; }
    HcclResult NotifyRecord(const uint32_t) override { return HCCL_SUCCESS; }
    HcclResult NotifyWait(const uint32_t, const uint32_t) override { return HCCL_SUCCESS; }
    HcclResult WriteWithNotify(void*, const void*, const uint64_t, uint32_t) override { return HCCL_SUCCESS; }
    HcclResult Write(void*, const void*, uint64_t) override { return HCCL_SUCCESS; }
    HcclResult Read(void*, const void*, uint64_t) override { return HCCL_SUCCESS; }
    HcclResult ChannelFence() override { return HCCL_SUCCESS; }

    // fake 自身充当实体，Set/IsDeviceEntityReady 用例调用走实体接口（对齐 FakeChannel）
    hcomm::IChannelEntity* GetChannelEntity() override { return this; }
    HcclResult PreAllocCtx(ChannelHandle& outHandle) override { return HCCL_SUCCESS; }
    void* GetCtxPtr() const override { return ctxPtr_; }
    void SetCtxPtr(void* ctxPtr) { ctxPtr_ = ctxPtr; }

    HcclResult EnsureSqContextDevAddr() override
    {
        ++ensureCallCount_;
        if (onEnsure_ != nullptr) {
            onEnsure_();
        }
        return ensureRet_;
    }
    void SetEnsureSqContextDevAddrResult(HcclResult ret) { ensureRet_ = ret; }
    uint32_t GetEnsureCallCount() const { return ensureCallCount_; }
    void SetOnEnsure(std::function<void()> onEnsure) { onEnsure_ = std::move(onEnsure); }

private:
    void* ctxPtr_{nullptr};
    HcclResult ensureRet_{HCCL_SUCCESS};
    uint32_t ensureCallCount_{0};
    std::function<void()> onEnsure_{};
};

class FakeAicpuChannelForDestroy : public FakeChannelForProcess {
public:
    explicit FakeAicpuChannelForDestroy(
        CommEngine engine = COMM_ENGINE_AICPU_TS, EndpointHandle endpointHandle = nullptr)
        : FakeChannelForProcess(hcomm::HcommChannelKind::AICPU_TS_URMA, engine, endpointHandle)
    {}
    hcomm::IChannelEntity* GetChannelEntity() override { return &entity_; }

private:
    hcomm::AicpuTsChannelEntity entity_;
};

static void RunChannelCreationExitHookDeathTest(CommEngine engine)
{
    testing::FLAGS_gtest_death_test_style = "threadsafe";
    ASSERT_EXIT(
        {
            // 独立进程不预读退出标志：先登记 owner 清理，再由真实创建入口注册置位回调。
            (void)ChannelRegistry();
            if (std::atexit([]() {
                    std::_Exit(hcomm::ProcessExitFlag::IsExiting() ? 0 : 1);
                })
                != 0) {
                std::_Exit(2);
            }
            MOCKER(hrtGetDevice).stubs().will(invoke(+[](int32_t* deviceId) -> HcclResult {
                *deviceId = 0;
                return HCCL_SUCCESS;
            }));
            MOCKER(hcomm::Channel::CreateChannel)
                .stubs()
                .will(invoke(
                    +[](EndpointHandle, CommEngine channelEngine, const HcommChannelDesc&, HcommChannelConfig,
                        std::shared_ptr<hcomm::Channel>& channel) -> HcclResult {
                        channel
                            = std::make_shared<FakeChannelForProcess>(hcomm::HcommChannelKind::INVALID, channelEngine);
                        return HCCL_SUCCESS;
                    }));

            HcommChannelDesc desc{};
            ChannelHandle handle = 0;
            HcclResult ret = hcomm::ChannelProcess::CreateChannelsLoop(
                reinterpret_cast<EndpointHandle>(1), engine, &desc, 1, nullptr, &handle);
            if (ret != HCCL_SUCCESS || handle == 0) {
                std::_Exit(3);
            }
            GlobalMockObject::verify();
            std::exit(0);
        },
        testing::ExitedWithCode(0), "");
}

TEST(ChannelProcessExitDeathTest, AicpuChannelCreationRegistersExitHookBeforeOwnerCleanup)
{
    RunChannelCreationExitHookDeathTest(COMM_ENGINE_AICPU);
}

TEST(ChannelProcessExitDeathTest, AicpuTsChannelCreationRegistersExitHookBeforeOwnerCleanup)
{
    RunChannelCreationExitHookDeathTest(COMM_ENGINE_AICPU_TS);
}

// 保留真实 ChannelDestroy、RemoveSingleChannel 和 ctx 所有权，仅替换设备内存与 kernel 边界。
class TestChannelDestroyLifecycle : public TestChannelProcess {
public:
    void SetUp() override
    {
        TestChannelProcess::SetUp();
        hcomm::ProcessExitFlag::ResetForTest();
        activeTest_ = this;
        MOCKER(hrtGetDevice).stubs().will(invoke(+[](int32_t* deviceId) -> HcclResult {
            *deviceId = 0;
            return HCCL_SUCCESS;
        }));
        // 隔离设备级 teardown 失败标记：前序用例（故意造下发失败）可能置位 g_TeardownFailFlags，
        // 导致后续销毁用例的 kernel 下发被跳过；必须在 hrtGetDevice mock 之后复位（此时才清 device 0 槽）
        hcomm::ResetTeardownKernelFailed();
        MOCKER(hrtMalloc).stubs().will(invoke(+[](void** ptr, u64 size, bool) -> HcclResult {
            *ptr = std::calloc(1, size);
            return *ptr != nullptr ? HCCL_SUCCESS : HCCL_E_MEMORY;
        }));
        MOCKER(hrtFree).stubs().will(invoke(+[](void* ptr) -> HcclResult {
            ++activeTest_->freedCtxCount_;
            std::free(ptr);
            return HCCL_SUCCESS;
        }));
        MOCKER(hcomm::ChannelProcess::ChannelKernelDestroy).stubs().will(invoke(CheckDestroyKernel));
    }

    void TearDown() override
    {
        TestChannelProcess::TearDown();
        hcomm::ProcessExitFlag::ResetForTest();
        activeTest_ = nullptr;
    }

    void AddChannel(ChannelHandle& hostHandle, ChannelHandle& userHandle, CommEngine engine = COMM_ENGINE_AICPU_TS)
    {
        auto channel = std::make_shared<FakeAicpuChannelForDestroy>(engine);
        hostHandle = reinterpret_cast<ChannelHandle>(channel.get());
        ASSERT_EQ(channel->GetChannelEntity()->PreAllocCtx(userHandle), HCCL_SUCCESS);
        auto* ctx = static_cast<HcommAicpuChannelCtx*>(channel->GetChannelEntity()->GetCtxPtr());
        ctx->abiHeader.version = HCOMM_AICPU_CHANNEL_CTX_VERSION;
        ctx->abiHeader.magicWord = HCOMM_AICPU_CHANNEL_CTX_MAGIC_WORD;
        ctx->abiHeader.size = sizeof(HcommAicpuChannelCtx);
        ctx->deviceChannel = reinterpret_cast<void*>(0x1000U + channels_.size());
        channels_.push_back(channel);
        hostHandles_.push_back(hostHandle);
        userHandles_.push_back(userHandle);
        ASSERT_EQ(hcomm::InsertPluginChannelToMap(hostHandle, std::move(channel)), HCCL_SUCCESS);
        ASSERT_EQ(hcomm::ChannelProcess::FillChannelD2HMap(&hostHandle, &hostHandle, 1), HCCL_SUCCESS);
        ASSERT_EQ(hcomm::ChannelProcess::FillChannelD2HMap(&userHandle, &hostHandle, 1), HCCL_SUCCESS);
    }

    void AddNonAicpuChannel(CommEngine engine, ChannelHandle& hostHandle, ChannelHandle userHandle = 0)
    {
        auto channel = std::make_shared<FakeChannelForProcess>(hcomm::HcommChannelKind::INVALID, engine);
        hostHandle = reinterpret_cast<ChannelHandle>(channel.get());
        if (userHandle == 0) {
            userHandle = hostHandle;
        }
        nonAicpuChannels_.push_back(channel);
        hostHandles_.push_back(hostHandle);
        ASSERT_EQ(hcomm::InsertPluginChannelToMap(hostHandle, std::move(channel)), HCCL_SUCCESS);
        ASSERT_EQ(hcomm::ChannelProcess::FillChannelD2HMap(&hostHandle, &hostHandle, 1), HCCL_SUCCESS);
        ASSERT_EQ(hcomm::ChannelProcess::FillChannelD2HMap(&userHandle, &hostHandle, 1), HCCL_SUCCESS);
    }

    void CheckHostChannelsRemoved()
    {
        for (const auto& hostHandle : hostHandles_) {
            EXPECT_EQ(hcomm::RemovePluginChannelFromMap(hostHandle), HCCL_E_NOT_FOUND);
        }
        EXPECT_TRUE(ChannelRegistry().ChannelD2HMap().empty());
        EXPECT_TRUE(ChannelRegistry().ChannelH2DMap().empty());
    }

    static HcclResult CheckDestroyKernel(ChannelHandle* handles, uint32_t num, aclrtBinHandle binHandle)
    {
        auto& test = *activeTest_;
        ++test.kernelCalls_;
        EXPECT_NE(binHandle, nullptr);
        if (num != test.channels_.size()) {
            ADD_FAILURE() << "Unexpected channel count in AICPU destroy kernel: " << num;
            return HCCL_E_INTERNAL;
        }
        EXPECT_EQ(test.freedCtxCount_, 0U);
        test.CheckHostChannelsRemoved();
        for (const auto& channel : test.nonAicpuChannels_) {
            EXPECT_FALSE(channel.expired());
        }
        for (uint32_t i = 0; i < num; ++i) {
            EXPECT_EQ(handles[i], test.userHandles_[i]);
            // 先判断生命周期，避免回归时测试本身解引用已释放的 ctx。
            if (test.channels_[i].expired()) {
                ADD_FAILURE() << "Channel/ctx released before device destroy";
                return HCCL_E_INTERNAL;
            }
            ChannelHandle transport = handles[i];
            EXPECT_EQ(hcomm::UnwrapChannelHandle(transport), HCCL_SUCCESS);
            EXPECT_EQ(transport, 0x1000U + i);
        }
        return test.kernelResult_;
    }

    static TestChannelDestroyLifecycle* activeTest_;
    std::vector<std::weak_ptr<FakeAicpuChannelForDestroy>> channels_;
    std::vector<std::weak_ptr<FakeChannelForProcess>> nonAicpuChannels_;
    std::vector<ChannelHandle> hostHandles_;
    std::vector<ChannelHandle> userHandles_;
    uint32_t freedCtxCount_{0};
    uint32_t kernelCalls_{0};
    HcclResult kernelResult_{HCCL_SUCCESS};
};

TestChannelDestroyLifecycle* TestChannelDestroyLifecycle::activeTest_ = nullptr;

TEST_F(TestChannelDestroyLifecycle, EndpointPairDestructorDestroysDeviceChannel)
{
    const auto binHandle = reinterpret_cast<aclrtBinHandle>(1);
    MOCKER(HcommResMgrInit).stubs().will(returnValue(static_cast<HcommResult>(HCCL_SUCCESS)));
    MOCKER_CPP(&hcomm::AicpuCommEngineBinProc::GetBinHandle).expects(exactly(1)).will(returnValue(binHandle));

    ChannelHandle host = 0;
    ChannelHandle user = 0;
    AddChannel(host, user);
    ASSERT_EQ(channels_.size(), 1U);
    channels_[0].lock()->GetChannelEntity()->SetDeviceEntityReady();

    {
        EndpointDesc local{};
        EndpointDesc remote{};
        Hccl::RankIpPortMapPtr rankIpPortMap;
        hcomm::EndpointPair endpointPair(local, remote, rankIpPortMap);
        // 通过现有创建接口登记 owner 句柄，保留真实析构与销毁路径。
        MOCKER(HcommChannelCreate)
            .expects(exactly(1))
            .with(mockcpp::any(), eq(COMM_ENGINE_AICPU_TS), mockcpp::any(), eq(1U), outBoundP(&user, sizeof(user)))
            .will(returnValue(static_cast<HcommResult>(HCCL_SUCCESS)));
        HcommChannelDesc desc{};
        ChannelHandle createdHost = 0;
        ChannelHandle createdUser = 0;
        ASSERT_EQ(
            endpointPair.CreateChannel(
                reinterpret_cast<EndpointHandle>(1), COMM_ENGINE_AICPU_TS, 0, &desc, &createdHost, &createdUser),
            HCCL_SUCCESS);
        EXPECT_EQ(createdHost, host);
        EXPECT_EQ(createdUser, user);
    }

    EXPECT_EQ(kernelCalls_, 1U);
    CheckHostChannelsRemoved();
    EXPECT_TRUE(channels_[0].expired());
    EXPECT_EQ(freedCtxCount_, 1U);
}

TEST_F(TestChannelDestroyLifecycle, SkipsKernelLaunchWhenTeardownFailedFlagSet)
{
    // 模拟此前同类型 teardown kernel 已下发失败（如 stream abort），标记置位
    (void)hcomm::LaunchTeardownKernel([]() {
        return HCCL_E_INTERNAL;
    });

    const auto binHandle = reinterpret_cast<aclrtBinHandle>(1);
    MOCKER(HcommResMgrInit).stubs().will(returnValue(static_cast<HcommResult>(HCCL_SUCCESS)));
    MOCKER_CPP(&hcomm::AicpuCommEngineBinProc::GetBinHandle).stubs().will(returnValue(binHandle));

    ChannelHandle host = 0;
    ChannelHandle user = 0;
    AddChannel(host, user);
    ASSERT_EQ(channels_.size(), 1U);
    channels_[0].lock()->GetChannelEntity()->SetDeviceEntityReady();

    {
        EndpointDesc local{};
        EndpointDesc remote{};
        Hccl::RankIpPortMapPtr rankIpPortMap;
        hcomm::EndpointPair endpointPair(local, remote, rankIpPortMap);
        // 通过现有创建接口登记 owner 句柄，保留真实析构与销毁路径。
        MOCKER(HcommChannelCreate)
            .expects(exactly(1))
            .with(mockcpp::any(), eq(COMM_ENGINE_AICPU_TS), mockcpp::any(), eq(1U), outBoundP(&user, sizeof(user)))
            .will(returnValue(static_cast<HcommResult>(HCCL_SUCCESS)));
        HcommChannelDesc desc{};
        ChannelHandle createdHost = 0;
        ChannelHandle createdUser = 0;
        ASSERT_EQ(
            endpointPair.CreateChannel(
                reinterpret_cast<EndpointHandle>(1), COMM_ENGINE_AICPU_TS, 0, &desc, &createdHost, &createdUser),
            HCCL_SUCCESS);
        EXPECT_EQ(createdHost, host);
        EXPECT_EQ(createdUser, user);
    }

    // 标记置位 → kernel 桩调用次数为 0（跳过 device 侧下发），host 侧照常摘除并释放
    EXPECT_EQ(kernelCalls_, 0U);
    CheckHostChannelsRemoved();
    EXPECT_TRUE(channels_[0].expired());
    EXPECT_EQ(freedCtxCount_, 1U);
}

TEST_F(TestChannelDestroyLifecycle, EndpointPairDestructorSkipsDeviceKernelWhenProcessExiting)
{
    const auto binHandle = reinterpret_cast<aclrtBinHandle>(1);
    MOCKER(HcommResMgrInit).stubs().will(returnValue(static_cast<HcommResult>(HCCL_SUCCESS)));
    MOCKER_CPP(&hcomm::AicpuCommEngineBinProc::GetBinHandle).expects(exactly(1)).will(returnValue(binHandle));

    ChannelHandle host = 0;
    ChannelHandle user = 0;
    AddChannel(host, user);
    channels_[0].lock()->GetChannelEntity()->SetDeviceEntityReady();
    hcomm::ProcessExitFlag::SetExiting();

    {
        EndpointDesc local{};
        EndpointDesc remote{};
        Hccl::RankIpPortMapPtr rankIpPortMap;
        hcomm::EndpointPair endpointPair(local, remote, rankIpPortMap);
        // 通过现有创建接口登记 owner 句柄，保留真实析构与销毁路径。
        MOCKER(HcommChannelCreate)
            .expects(exactly(1))
            .with(mockcpp::any(), eq(COMM_ENGINE_AICPU_TS), mockcpp::any(), eq(1U), outBoundP(&user, sizeof(user)))
            .will(returnValue(static_cast<HcommResult>(HCCL_SUCCESS)));
        HcommChannelDesc desc{};
        ChannelHandle createdHost = 0;
        ChannelHandle createdUser = 0;
        ASSERT_EQ(
            endpointPair.CreateChannel(
                reinterpret_cast<EndpointHandle>(1), COMM_ENGINE_AICPU_TS, 0, &desc, &createdHost, &createdUser),
            HCCL_SUCCESS);
        EXPECT_EQ(createdHost, host);
        EXPECT_EQ(createdUser, user);
    }

    EXPECT_EQ(kernelCalls_, 0U);
    CheckHostChannelsRemoved();
    EXPECT_TRUE(channels_[0].expired());
    EXPECT_EQ(freedCtxCount_, 1U);
}

TEST_F(TestChannelDestroyLifecycle, SkipsDeviceKernelAndReleasesMixedHandlesWhenProcessExiting)
{
    ChannelHandle host[2]{};
    ChannelHandle user[2]{};
    AddChannel(host[0], user[0], COMM_ENGINE_AICPU);
    AddChannel(host[1], user[1], COMM_ENGINE_AICPU_TS);
    ChannelHandle handles[]{host[0], user[1]};
    hcomm::ProcessExitFlag::SetExiting();

    EXPECT_EQ(hcomm::ChannelProcess::ChannelDestroy(handles, 2, reinterpret_cast<aclrtBinHandle>(1)), HCCL_SUCCESS);
    EXPECT_EQ(kernelCalls_, 0U);
    CheckHostChannelsRemoved();
    EXPECT_TRUE(channels_[0].expired());
    EXPECT_TRUE(channels_[1].expired());
    EXPECT_EQ(freedCtxCount_, 2U);
}

TEST_F(TestChannelDestroyLifecycle, KeepsCtxAliveUntilDeviceDestroyReturns)
{
    ChannelHandle host = 0;
    ChannelHandle user = 0;
    AddChannel(host, user);

    EXPECT_EQ(hcomm::ChannelProcess::ChannelDestroy(&user, 1, reinterpret_cast<aclrtBinHandle>(1)), HCCL_SUCCESS);
    EXPECT_EQ(kernelCalls_, 1U);
    EXPECT_TRUE(channels_[0].expired());
    EXPECT_EQ(freedCtxCount_, 1U);
}

TEST_F(TestChannelDestroyLifecycle, KeepsWholeBatchAliveForMixedHostAndCtxHandles)
{
    ChannelHandle host[2]{};
    ChannelHandle user[2]{};
    AddChannel(host[0], user[0]);
    AddChannel(host[1], user[1]);
    ChannelHandle handles[]{host[0], user[1]};

    EXPECT_EQ(hcomm::ChannelProcess::ChannelDestroy(handles, 2, reinterpret_cast<aclrtBinHandle>(1)), HCCL_SUCCESS);
    EXPECT_EQ(kernelCalls_, 1U);
    EXPECT_TRUE(channels_[0].expired());
    EXPECT_TRUE(channels_[1].expired());
    EXPECT_EQ(freedCtxCount_, 2U);
}

TEST_F(TestChannelDestroyLifecycle, ReleasesCtxWithoutLaunchingWhenBinHandleIsNull)
{
    ChannelHandle host = 0;
    ChannelHandle user = 0;
    AddChannel(host, user);

    EXPECT_EQ(hcomm::ChannelProcess::ChannelDestroy(&host, 1), HCCL_SUCCESS);
    EXPECT_EQ(kernelCalls_, 0U);
    EXPECT_TRUE(channels_[0].expired());
    EXPECT_EQ(freedCtxCount_, 1U);
}

TEST_F(TestChannelDestroyLifecycle, ReleasesRemovedChannelsOnInvalidBatchWithoutLaunching)
{
    ChannelHandle host = 0;
    ChannelHandle user = 0;
    AddChannel(host, user);
    ChannelHandle handles[]{user, 0};

    EXPECT_EQ(hcomm::ChannelProcess::ChannelDestroy(handles, 2, reinterpret_cast<aclrtBinHandle>(1)), HCCL_E_NOT_FOUND);
    EXPECT_EQ(kernelCalls_, 0U);
    EXPECT_TRUE(channels_[0].expired());
    EXPECT_EQ(freedCtxCount_, 1U);
}

TEST_F(TestChannelDestroyLifecycle, ReleasesCtxAndPropagatesKernelLaunchFailure)
{
    ChannelHandle host = 0;
    ChannelHandle user = 0;
    AddChannel(host, user);
    kernelResult_ = HCCL_E_RUNTIME; // 模拟尚未提交任务的 launch 失败，不模拟仍在运行的超时任务。

    EXPECT_EQ(hcomm::ChannelProcess::ChannelDestroy(&user, 1, reinterpret_cast<aclrtBinHandle>(1)), HCCL_E_RUNTIME);
    EXPECT_EQ(kernelCalls_, 1U);
    EXPECT_TRUE(channels_[0].expired());
    EXPECT_EQ(freedCtxCount_, 1U);
}

TEST_F(TestChannelDestroyLifecycle, SkipsCcuKernelWithLoadedBin)
{
    ChannelHandle host = 0;
    AddNonAicpuChannel(COMM_ENGINE_CCU, host);

    EXPECT_EQ(hcomm::ChannelProcess::ChannelDestroy(&host, 1, reinterpret_cast<aclrtBinHandle>(1)), HCCL_SUCCESS);
    EXPECT_EQ(kernelCalls_, 0U);
    EXPECT_TRUE(nonAicpuChannels_[0].expired());
    CheckHostChannelsRemoved();
}

TEST_F(TestChannelDestroyLifecycle, SkipsAivKernelWithLoadedBin)
{
    ChannelHandle host = 0;
    ChannelHandle user = 0x2000;
    AddNonAicpuChannel(COMM_ENGINE_AIV, host, user);

    EXPECT_EQ(hcomm::ChannelProcess::ChannelDestroy(&user, 1, reinterpret_cast<aclrtBinHandle>(1)), HCCL_SUCCESS);
    EXPECT_EQ(kernelCalls_, 0U);
    EXPECT_TRUE(nonAicpuChannels_[0].expired());
    CheckHostChannelsRemoved();
}

TEST_F(TestChannelDestroyLifecycle, SkipsReservedEngineKernelWithLoadedBin)
{
    ChannelHandle host = 0;
    AddNonAicpuChannel(COMM_ENGINE_RESERVED, host);

    EXPECT_EQ(hcomm::ChannelProcess::ChannelDestroy(&host, 1, reinterpret_cast<aclrtBinHandle>(1)), HCCL_SUCCESS);
    EXPECT_EQ(kernelCalls_, 0U);
    EXPECT_TRUE(nonAicpuChannels_[0].expired());
    CheckHostChannelsRemoved();
}

TEST_F(TestChannelDestroyLifecycle, FiltersMixedEngineBatchAndRetainsChannelsUntilKernelReturns)
{
    ChannelHandle host[3]{};
    ChannelHandle user[2]{};
    AddNonAicpuChannel(COMM_ENGINE_CCU, host[0]);
    AddChannel(host[1], user[0]);
    AddChannel(host[2], user[1], COMM_ENGINE_AICPU);
    ChannelHandle handles[]{host[0], user[0], host[2]};

    EXPECT_EQ(hcomm::ChannelProcess::ChannelDestroy(handles, 3, reinterpret_cast<aclrtBinHandle>(1)), HCCL_SUCCESS);
    EXPECT_EQ(kernelCalls_, 1U);
    EXPECT_TRUE(nonAicpuChannels_[0].expired());
    EXPECT_TRUE(channels_[0].expired());
    EXPECT_TRUE(channels_[1].expired());
    EXPECT_EQ(freedCtxCount_, 2U);
    CheckHostChannelsRemoved();
}

// ===================== HcommEndpointDestroy 有表 endpoint 销毁链 UT =====================
// 检视整改：销毁链"残留 channel 收编 + 删表"此前零覆盖——既有 endpoint UT 的 init 桩恒置表地址 0，
// "有表"分支（GetDevEpMemTablePtr()!=0）不可达。本组用例以非零假表地址驱动真实销毁链，
// 锚定不变量：先销尽名下 channel、再删 device 表（否则存活 channel 的数据面将读写已释放堆）。
constexpr uint64_t UT_FAKE_TABLE_ADDR = 0x5A5A0000U;

class TestEndpointDestroyWithTable : public TestChannelProcess {
public:
    void SetUp() override
    {
        TestChannelProcess::SetUp();
        activeTest_ = this;
        // 与既有 endpoint UT 相反：init 桩回写非零假表地址，endpoint 进入"有表"语义
        MOCKER(hcomm::LaunchEpMemTableInit).stubs().will(invoke(+[](uint64_t& outTablePtr) -> HcclResult {
            outTablePtr = UT_FAKE_TABLE_ADDR;
            return HCCL_SUCCESS;
        }));
        MOCKER(hcomm::LaunchEpMemTableDestroy).stubs().will(invoke(StubTableDestroy));
        // Reg/Unreg 钩子不参与本组用例，置 SUCCESS 防意外路径回滚
        MOCKER(hcomm::SyncUbLocMemToEpTable).stubs().will(returnValue(HCCL_SUCCESS));
        // channel 收编销毁复用 lifecycle 用例已验证的设备边界桩
        MOCKER(hrtGetDevice).stubs().will(invoke(+[](int32_t* deviceId) -> HcclResult {
            *deviceId = 0;
            return HCCL_SUCCESS;
        }));
        // 隔离设备级 teardown 失败标记：须在 hrtGetDevice mock 之后复位，否则清的是兜底槽而非 device 0 槽
        hcomm::ResetTeardownKernelFailed();
        MOCKER(hrtGetDeviceRefresh).stubs().will(invoke(+[](s32* deviceLogicId) -> HcclResult {
            *deviceLogicId = 0;
            return HCCL_SUCCESS;
        }));
        MOCKER(hrtMalloc).stubs().will(invoke(+[](void** ptr, u64 size, bool) -> HcclResult {
            *ptr = std::calloc(1, size);
            return *ptr != nullptr ? HCCL_SUCCESS : HCCL_E_MEMORY;
        }));
        MOCKER(hrtFree).stubs().will(invoke(+[](void* ptr) -> HcclResult {
            std::free(ptr);
            return HCCL_SUCCESS;
        }));
        MOCKER(hcomm::ChannelProcess::ChannelKernelDestroy).stubs().will(invoke(StubChannelKernelDestroy));
        // bin 非空以驱动 AICPU channel 的 kernel 下发路径（对齐生产态 bin 已加载）
        MOCKER_CPP(&hcomm::AicpuCommEngineBinProc::GetBinHandle).stubs().will(returnValue(fakeBinHandle_));
    }

    void TearDown() override
    {
        TestChannelProcess::TearDown();
        activeTest_ = nullptr;
        // 退出标志为进程级全局态，置位用例结束即复位，防污染同二进制其它用例
        hcomm::ProcessExitFlag::ResetForTest();
    }

    // UB_RTP + DEVICE loc：唯一建 device 表的 endpoint 家族（UbDeviceEndpointBase）
    static HcommResult CreateUbRtpEndpoint(EndpointHandle& endpointHandle, const std::string& ip = "1.0.0.0")
    {
        EndpointDesc endpointDesc;
        Hccl::IpAddress localIp(ip);
        endpointDesc.protocol = COMM_PROTOCOL_UB_RTP;
        endpointDesc.commAddr.type = COMM_ADDR_TYPE_IP_V4;
        endpointDesc.commAddr.addr = localIp.GetBinaryAddress().addr;
        endpointDesc.loc.locType = ENDPOINT_LOC_TYPE_DEVICE;
        return HcommEndpointCreate(&endpointDesc, &endpointHandle);
    }

    void AddLeftoverChannel(EndpointHandle endpointHandle, ChannelHandle& hostHandle, ChannelHandle& userHandle)
    {
        auto channel = std::make_shared<FakeAicpuChannelForDestroy>(COMM_ENGINE_AICPU_TS, endpointHandle);
        hostHandle = reinterpret_cast<ChannelHandle>(channel.get());
        ASSERT_EQ(channel->GetChannelEntity()->PreAllocCtx(userHandle), HCCL_SUCCESS);
        auto* ctx = static_cast<HcommAicpuChannelCtx*>(channel->GetChannelEntity()->GetCtxPtr());
        ctx->abiHeader.version = HCOMM_AICPU_CHANNEL_CTX_VERSION;
        ctx->abiHeader.magicWord = HCOMM_AICPU_CHANNEL_CTX_MAGIC_WORD;
        ctx->abiHeader.size = sizeof(HcommAicpuChannelCtx);
        leftoverChannel_ = channel;
        ASSERT_EQ(hcomm::InsertPluginChannelToMap(hostHandle, std::move(channel)), HCCL_SUCCESS);
        ASSERT_EQ(hcomm::ChannelProcess::FillChannelD2HMap(&hostHandle, &hostHandle, 1), HCCL_SUCCESS);
        ASSERT_EQ(hcomm::ChannelProcess::FillChannelD2HMap(&userHandle, &hostHandle, 1), HCCL_SUCCESS);
    }

    static HcclResult StubTableDestroy(uint64_t tablePtr)
    {
        auto& test = *activeTest_;
        ++test.tableDestroyCalls_;
        test.destroyedTablePtr_ = tablePtr;
        test.tableDestroySeq_ = ++test.opSeq_;
        // 不变量核心：删表时刻名下 channel 必须已全部从全局表摘除（锁已释放，此处可安全查询）
        EXPECT_TRUE(hcomm::ChannelProcess::GetAliveChannels(test.probeEndpointHandle_).empty());
        return HCCL_SUCCESS;
    }

    static HcclResult StubChannelKernelDestroy(ChannelHandle* handles, uint32_t num, aclrtBinHandle binHandle)
    {
        auto& test = *activeTest_;
        (void)handles;
        ++test.kernelDestroyCalls_;
        test.kernelDestroyHandles_ += num;
        test.kernelDestroySeq_ = ++test.opSeq_;
        EXPECT_NE(binHandle, nullptr);
        return test.kernelResult_;
    }

    static TestEndpointDestroyWithTable* activeTest_;
    const aclrtBinHandle fakeBinHandle_{reinterpret_cast<aclrtBinHandle>(1)};
    EndpointHandle probeEndpointHandle_{nullptr};
    std::weak_ptr<FakeAicpuChannelForDestroy> leftoverChannel_{};
    uint64_t destroyedTablePtr_{0};
    uint32_t tableDestroyCalls_{0};
    uint32_t tableDestroySeq_{0};
    uint32_t kernelDestroyCalls_{0};
    uint32_t kernelDestroyHandles_{0};
    uint32_t kernelDestroySeq_{0};
    uint32_t opSeq_{0};
    HcclResult kernelResult_{HCCL_SUCCESS};
};

TestEndpointDestroyWithTable* TestEndpointDestroyWithTable::activeTest_ = nullptr;

// 主链路：有表 endpoint 销毁 → 残留 channel 收编销毁 → 删表，全程真实编排（仅桩设备边界）
TEST_F(TestEndpointDestroyWithTable, Ut_When_DestroyEndpointWithLeftoverChannel_Expect_ChannelsDrainedThenTableReleased)
{
    // 建真实 UB_RTP endpoint：InitDevEpMemTable 经 init 桩写入假表地址
    EndpointHandle epHandle = nullptr;
    ASSERT_EQ(CreateUbRtpEndpoint(epHandle), HCCL_SUCCESS);
    probeEndpointHandle_ = epHandle;

    // 前置断言："有表"门必触发（非 0 表地址），且名下确有残留 channel
    hcomm::Endpoint* endpoint = nullptr;
    ASSERT_EQ(HcommEndpointGet(epHandle, reinterpret_cast<void**>(&endpoint)), HCCL_SUCCESS);
    ASSERT_NE(endpoint, nullptr);
    ASSERT_EQ(endpoint->GetDevEpMemTablePtr(), UT_FAKE_TABLE_ADDR);
    ChannelHandle hostHandle = 0;
    ChannelHandle userHandle = 0;
    AddLeftoverChannel(epHandle, hostHandle, userHandle);
    ASSERT_EQ(hcomm::ChannelProcess::GetAliveChannels(epHandle).size(), 1U);

    EXPECT_EQ(HcommEndpointDestroy(epHandle), HCCL_SUCCESS);

    // channel 已从全局表摘除（host 对象释放，weak_ptr 过期），kernel 销毁路径走到
    EXPECT_TRUE(hcomm::ChannelProcess::GetAliveChannels(epHandle).empty());
    EXPECT_TRUE(leftoverChannel_.expired());
    EXPECT_EQ(kernelDestroyCalls_, 1U);
    EXPECT_EQ(kernelDestroyHandles_, 1U);
    // 删表恰一次，且删的是 init 桩建的那张表。表指针清零属 endpoint 对象内部状态，
    // 对象已被 epMgr.Remove 销毁、事后读取即 UAF，故以销毁入参同一性等价锚定
    EXPECT_EQ(tableDestroyCalls_, 1U);
    EXPECT_EQ(destroyedTablePtr_, UT_FAKE_TABLE_ADDR);
    // 顺序不变量：channel kernel 销毁先于删表（StubTableDestroy 内另断言删表时刻名下已无存活 channel）
    EXPECT_LT(kernelDestroySeq_, tableDestroySeq_);
}

TEST_F(TestEndpointDestroyWithTable, Ut_When_LeftoverChannelKernelDestroyFails_Expect_TableDestroySkipped)
{
    EndpointHandle epHandle = nullptr;
    ASSERT_EQ(CreateUbRtpEndpoint(epHandle), HCCL_SUCCESS);
    probeEndpointHandle_ = epHandle;
    ChannelHandle hostHandle = 0;
    ChannelHandle userHandle = 0;
    AddLeftoverChannel(epHandle, hostHandle, userHandle);
    kernelResult_ = HCCL_E_RUNTIME;

    EXPECT_EQ(HcommEndpointDestroy(epHandle), HCCL_SUCCESS);
    // host 侧账本摘除（RemoveSingleChannel 语义），channel 对象照常释放
    EXPECT_TRUE(hcomm::ChannelProcess::GetAliveChannels(epHandle).empty());
    EXPECT_TRUE(leftoverChannel_.expired());
    // channel 失败已置位设备标记：同设备 table destroy kernel 跳过
    EXPECT_EQ(tableDestroyCalls_, 0U);
}

// 退出期销毁：进程退出标志置位后销毁有表 endpoint——ReleaseDevEpMemTable 退出期守卫命中，
// 跳过 destroy kernel 下发（退出期 runtime 资源不稳定，下发会 core），表由进程退出回收；
// 正常期"必下发、恰一次"基线由 Ut_When_DestroyEndpointWithLeftoverChannel 系用例锚定
TEST_F(TestEndpointDestroyWithTable, Ut_When_DestroyEndpointAtProcessExit_Expect_SkipTableDestroyKernel)
{
    EndpointHandle epHandle = nullptr;
    ASSERT_EQ(CreateUbRtpEndpoint(epHandle), HCCL_SUCCESS);
    probeEndpointHandle_ = epHandle;

    hcomm::ProcessExitFlag::SetExiting();
    EXPECT_EQ(HcommEndpointDestroy(epHandle), HCCL_SUCCESS);

    // destroy kernel 不下发；无残留 channel，host 侧全局表干净
    EXPECT_EQ(tableDestroyCalls_, 0U);
    EXPECT_TRUE(hcomm::ChannelProcess::GetAliveChannels(epHandle).empty());
}

// GetAliveChannels 作用域：仅返回归属指定 endpoint 的 channel，未知句柄返回空；
// 返回后不持锁——查询后可立即继续注册/再查询（若仍持锁将死锁）
TEST_F(TestChannelProcess, Ut_GetAliveChannels_When_MultipleEndpoints_Expect_ScopedToOwner)
{
    const EndpointHandle ep1 = reinterpret_cast<EndpointHandle>(0x1111);
    const EndpointHandle ep2 = reinterpret_cast<EndpointHandle>(0x2222);
    const EndpointHandle unknownEp = reinterpret_cast<EndpointHandle>(0x3333);

    std::vector<std::shared_ptr<FakeChannelForProcess>> keepAlive;
    auto addChannelUnder = [&keepAlive](EndpointHandle owner) {
        auto channel
            = std::make_shared<FakeChannelForProcess>(hcomm::HcommChannelKind::INVALID, COMM_ENGINE_RESERVED, owner);
        const ChannelHandle hostHandle = reinterpret_cast<ChannelHandle>(channel.get());
        keepAlive.push_back(channel);
        EXPECT_EQ(hcomm::InsertPluginChannelToMap(hostHandle, std::move(channel)), HCCL_SUCCESS);
        return hostHandle;
    };
    const ChannelHandle ep1Channel = addChannelUnder(ep1);
    const ChannelHandle ep2Channel = addChannelUnder(ep2);

    auto channelsOfEp1 = hcomm::ChannelProcess::GetAliveChannels(ep1);
    ASSERT_EQ(channelsOfEp1.size(), 1U);
    EXPECT_EQ(channelsOfEp1[0], ep1Channel);
    auto channelsOfEp2 = hcomm::ChannelProcess::GetAliveChannels(ep2);
    ASSERT_EQ(channelsOfEp2.size(), 1U);
    EXPECT_EQ(channelsOfEp2[0], ep2Channel);
    EXPECT_TRUE(hcomm::ChannelProcess::GetAliveChannels(unknownEp).empty());

    // 返回后锁已释放：可立即再注册并再次查询
    (void)addChannelUnder(ep1);
    EXPECT_EQ(hcomm::ChannelProcess::GetAliveChannels(ep1).size(), 2U);
    EXPECT_EQ(hcomm::ChannelProcess::GetAliveChannels(ep2).size(), 1U);
}

static std::vector<std::string> launchedKernelNames;

// CreateChannelsLoop 空指针测试
TEST_F(TestChannelProcess, Ut_TestCreateChannelsLoop_When_EndpointHandleNullptr_Return_HCCL_E_PTR)
{
    HcommChannelDesc desc = {};
    ChannelHandle outHandles[1] = {};
    HcclResult ret
        = hcomm::ChannelProcess::CreateChannelsLoop(nullptr, COMM_ENGINE_AICPU, &desc, 1, nullptr, outHandles);
    EXPECT_EQ(ret, HCCL_E_PTR);
}

// FillChannelD2HMap 空指针和参数校验测试
TEST_F(TestChannelProcess, Ut_TestFillChannelD2HMap_When_DeviceChannelHandlesNullptr_Return_HCCL_E_PTR)
{
    ChannelHandle hostHandles[1] = {};
    HcclResult ret = hcomm::ChannelProcess::FillChannelD2HMap(nullptr, hostHandles, 1);
    EXPECT_EQ(ret, HCCL_E_PTR);
}

TEST_F(TestChannelProcess, Ut_TestFillChannelD2HMap_When_HostChannelHandlesNullptr_Return_HCCL_E_PTR)
{
    ChannelHandle deviceHandles[1] = {};
    HcclResult ret = hcomm::ChannelProcess::FillChannelD2HMap(deviceHandles, nullptr, 1);
    EXPECT_EQ(ret, HCCL_E_PTR);
}

TEST_F(TestChannelProcess, Ut_TestFillChannelD2HMap_When_ListNumZero_Return_HCCL_E_PARA)
{
    ChannelHandle deviceHandles[1] = {};
    ChannelHandle hostHandles[1] = {};
    HcclResult ret = hcomm::ChannelProcess::FillChannelD2HMap(deviceHandles, hostHandles, 0);
    EXPECT_EQ(ret, HCCL_E_PARA);
}

// LaunchChannelKernelCommon 空指针和参数校验测试
TEST_F(TestChannelProcess, Ut_TestLaunchChannelKernelCommon_When_ChannelHandlesNullptr_Return_HCCL_E_PTR)
{
    HcommChannelDesc hcommDescs[1] = {};
    ChannelHandle hostHandles[1] = {};
    HcclResult ret = hcomm::ChannelProcess::LaunchChannelKernelCommon(
        nullptr, hostHandles, hcommDescs, 1, "test_tag", nullptr, "test_kernel");
    EXPECT_EQ(ret, HCCL_E_PTR);
}

TEST_F(TestChannelProcess, Ut_TestLaunchChannelKernelCommon_When_HostChannelHandlesNullptr_Return_HCCL_E_PTR)
{
    HcommChannelDesc hcommDescs[1] = {};
    ChannelHandle deviceHandles[1] = {};
    HcclResult ret = hcomm::ChannelProcess::LaunchChannelKernelCommon(
        deviceHandles, nullptr, hcommDescs, 1, "test_tag", nullptr, "test_kernel");
    EXPECT_EQ(ret, HCCL_E_PTR);
}

TEST_F(TestChannelProcess, Ut_TestLaunchChannelKernelCommon_When_ListNumZero_Return_HCCL_E_PARA)
{
    HcommChannelDesc hcommDescs[1] = {};
    ChannelHandle deviceHandles[1] = {};
    ChannelHandle hostHandles[1] = {};
    HcclResult ret = hcomm::ChannelProcess::LaunchChannelKernelCommon(
        deviceHandles, hostHandles, hcommDescs, 0, "test_tag", nullptr, "test_kernel");
    EXPECT_EQ(ret, HCCL_E_PARA);
}

// --- RegisterOriginalChannelHandle: 参数校验 ---
TEST_F(TestChannelProcess, Ut_RegisterOriginalChannelHandle_When_DeviceHandlesNullptr_Return_HCCL_E_PTR)
{
    ChannelHandle hostHandles[1] = {};
    EXPECT_EQ(hcomm::ChannelProcess::RegisterOriginalChannelHandle(nullptr, hostHandles, 1), HCCL_E_PTR);
}

TEST_F(TestChannelProcess, Ut_RegisterOriginalChannelHandle_When_HostHandlesNullptr_Return_HCCL_E_PTR)
{
    ChannelHandle deviceHandles[1] = {};
    EXPECT_EQ(hcomm::ChannelProcess::RegisterOriginalChannelHandle(deviceHandles, nullptr, 1), HCCL_E_PTR);
}

TEST_F(TestChannelProcess, Ut_RegisterOriginalChannelHandle_When_ListNumZero_Return_HCCL_E_PARA)
{
    ChannelHandle deviceHandles[1] = {};
    ChannelHandle hostHandles[1] = {};
    EXPECT_EQ(hcomm::ChannelProcess::RegisterOriginalChannelHandle(deviceHandles, hostHandles, 0), HCCL_E_PARA);
}

// ChannelGetRemoteMems 空指针测试
TEST_F(TestChannelProcess, Ut_TestChannelGetRemoteMems_When_RemoteMemNullptr_Return_HCCL_E_PTR)
{
    char** memInfos = nullptr;
    uint32_t memNum = 0;
    HcclResult ret = hcomm::ChannelProcess::ChannelGetRemoteMems(0, &memNum, nullptr, &memInfos);
    EXPECT_EQ(ret, HCCL_E_PTR);
}

TEST_F(TestChannelProcess, Ut_TestChannelGetRemoteMems_When_MemInfosNullptr_Return_HCCL_E_PTR)
{
    CommMem* remoteMem = nullptr;
    uint32_t memNum = 0;
    HcclResult ret = hcomm::ChannelProcess::ChannelGetRemoteMems(0, &memNum, &remoteMem, nullptr);
    EXPECT_EQ(ret, HCCL_E_PTR);
}

TEST_F(TestChannelProcess, Ut_TestChannelGetRemoteMems_When_MemNumNullptr_Return_HCCL_E_PTR)
{
    CommMem* remoteMem = nullptr;
    char** memInfos = nullptr;
    HcclResult ret = hcomm::ChannelProcess::ChannelGetRemoteMems(0, nullptr, &remoteMem, &memInfos);
    EXPECT_EQ(ret, HCCL_E_PTR);
}

// CCU Channel 实体出参为空指针
TEST_F(TestChannelProcess, Ut_CcuChannelGetEntity_When_EntityNullptr_Return_HCCL_E_PTR)
{
    HcclResult ret = hcomm::ChannelProcess::CcuChannelGetEntity(1, nullptr);
    EXPECT_EQ(ret, HCCL_E_PTR);
}

// 对外入口直接透传 ChannelProcess 查询结果，空出参应保持错误码语义一致
TEST_F(TestChannelProcess, Ut_HcommCcuChannelGetEntity_When_EntityNullptr_Return_HCCL_E_PTR)
{
    HcommResult ret = HcommCcuChannelGetEntity(1, nullptr);
    EXPECT_EQ(ret, static_cast<HcommResult>(HCCL_E_PTR));
}

TEST_F(TestChannelProcess, Ut_ChannelClean_NullList_Returns_E_PARA)
{
    // Passing null pointer should return parameter error
    auto ret = hcomm::ChannelProcess::ChannelClean(nullptr, 1);
    EXPECT_EQ(ret, HCCL_E_PTR);
}

TEST_F(TestChannelProcess, Ut_ChannelResumeConcurrency_ZeroChannels_Returns_SUCCESS)
{
    // Zero channel count should be a no-op and return success
    ChannelHandle dummyList[1] = {0};
    auto ret = hcomm::ChannelProcess::ChannelResumeConcurrency(dummyList, 0);
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

TEST_F(TestChannelProcess, Ut_ChannelResume_When_ResumeConcurrencyFails_ReturnsError)
{
    ChannelHandle list[1] = {(ChannelHandle)0x1};
    // Mock ChannelResumeConcurrency to return internal error
    MOCKER_CPP(&hcomm::ChannelProcess::ChannelResumeConcurrency, HcclResult(const ChannelHandle*, uint32_t))
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_E_INTERNAL));

    auto ret = hcomm::ChannelProcess::ChannelResume(list, 1);
    EXPECT_EQ(ret, HCCL_E_INTERNAL);
}

TEST_F(TestChannelProcess, Ut_ChannelResume_NullList_Returns_E_PARA)
{
    auto ret = hcomm::ChannelProcess::ChannelResume(nullptr, 1);
    EXPECT_EQ(ret, HCCL_E_PTR);
}

// 公共：mock LaunchChannelKernelCommon 短接 V2 路径，验证指定 kind 命中 V2 分流
// （ChannelKernelLaunchForBase → LaunchChannelKernelCommon）。UBOE/ROCE_HOST_LOC/PCIE 三个 kind 共用。
static void LaunchChannelKernelForKindExpectsV2(hcomm::HcommChannelKind kind)
{
    HcommChannelDesc hcommDescs[1] = {};
    ChannelHandle deviceHandles[1] = {};

    FakeChannelForProcess fakeChannel(kind);
    ChannelHandle hostHandles[1] = {reinterpret_cast<ChannelHandle>(&fakeChannel)};

    MOCKER_CPP(
        &hcomm::ChannelProcess::LaunchChannelKernelCommon,
        HcclResult(
            ChannelHandle*, ChannelHandle*, const HcommChannelDesc*, uint32_t, const std::string&, aclrtBinHandle,
            const std::string&))
        .stubs()
        .with(
            mockcpp::any(), mockcpp::any(), mockcpp::any(), mockcpp::any(), mockcpp::any(), mockcpp::any(),
            mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));

    auto ret = hcomm::ChannelProcess::LaunchChannelKernel(deviceHandles, hostHandles, hcommDescs, 1, nullptr);
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

TEST_F(TestChannelProcess, Ut_LaunchChannelKernel_When_ChannelKindIsUBOE_CallsChannelKernelLaunchForBase)
{
    LaunchChannelKernelForKindExpectsV2(hcomm::HcommChannelKind::AICPU_TS_UBOE);
}

TEST_F(TestChannelProcess, Ut_LaunchChannelKernel_When_ChannelKindIsRoceHostLoc_CallsChannelKernelLaunchForBase)
{
    LaunchChannelKernelForKindExpectsV2(hcomm::HcommChannelKind::AICPU_TS_ROCE_HOST_LOC);
}

TEST_F(TestChannelProcess, Ut_LaunchChannelKernel_When_ChannelKindIsPcie_CallsChannelKernelLaunchForBase)
{
    LaunchChannelKernelForKindExpectsV2(hcomm::HcommChannelKind::AICPU_TS_PCIE);
}

// ns快恢入口与重执行Pack入口的校验范围不同，以下覆盖打包阶段实际存在的host入参检查
TEST_F(TestChannelProcess, Ut_ChannelUpdateKernelLaunch_When_HostChannelNull_Expect_Ptr)
{
    ChannelHandle hostHandles[1] = {0};

    HcclResult ret = hcomm::ChannelProcess::ChannelUpdateKernelLaunch(nullptr, hostHandles, 1, "test_tag", nullptr);
    EXPECT_EQ(ret, HCCL_E_PTR);
}

TEST_F(TestChannelProcess, Ut_ChannelUpdateKernelLaunch_When_ListNumZeroWithNullHostHandles_Expect_Ptr)
{
    ChannelHandle deviceHandles[1] = {static_cast<ChannelHandle>(0x1234)};

    HcclResult ret = hcomm::ChannelProcess::ChannelUpdateKernelLaunch(deviceHandles, nullptr, 0, "test_tag", nullptr);
    EXPECT_EQ(ret, HCCL_E_PTR);
}

TEST_F(TestChannelProcess, Ut_ChannelUpdateKernelLaunch_When_ChannelKindUnsupported_Expect_NotSupport)
{
    FakeChannelForProcess unsupportedChannel(hcomm::HcommChannelKind::INVALID);
    ChannelHandle deviceHandles[1] = {static_cast<ChannelHandle>(0x1234)};
    ChannelHandle hostHandles[1] = {reinterpret_cast<ChannelHandle>(&unsupportedChannel)};

    HcclResult ret
        = hcomm::ChannelProcess::ChannelUpdateKernelLaunch(deviceHandles, hostHandles, 1, "test_tag", nullptr);
    EXPECT_EQ(ret, HCCL_E_NOT_SUPPORT);
}

static HcclResult StubAicpuKernelLaunchCaptureName(
    rtStream_t, void*, u32, aclrtBinHandle, const std::string& kernelName, bool, u16, void*, u32)
{
    launchedKernelNames.push_back(kernelName);
    return HCCL_SUCCESS;
}

TEST_F(TestChannelProcess, Ut_ChannelUpdateKernelLaunch_When_ChannelSupported_Expect_LaunchRecoveryKernel)
{
    launchedKernelNames.clear();

    hcomm::AicpuTsUrmaChannel channel(nullptr, HcommChannelDesc{}, COMM_ENGINE_RESERVED);
    ChannelHandle deviceHandles[1] = {static_cast<ChannelHandle>(0x1234)};
    ChannelHandle hostHandles[1] = {reinterpret_cast<ChannelHandle>(&channel)};

    MOCKER_CPP(&hcomm::AicpuTsUrmaChannel::PackOpData, HcclResult(hcomm::AicpuTsUrmaChannel::*)(std::vector<char>&))
        .stubs()
        .will(returnValue(HCCL_SUCCESS));
    MOCKER(hccl::AicpuAclKernelLaunch).stubs().will(invoke(StubAicpuKernelLaunchCaptureName));
    MOCKER(hcclStreamSynchronize).stubs().will(returnValue(HCCL_SUCCESS));

    HcclResult ret
        = hcomm::ChannelProcess::ChannelUpdateKernelLaunch(deviceHandles, hostHandles, 1, "test_tag", nullptr);
    EXPECT_EQ(ret, HCCL_SUCCESS);

    ASSERT_EQ(launchedKernelNames.size(), 1U);
    EXPECT_EQ(launchedKernelNames[0], "RunAicpuIndOpChannelUpdateV2");
}

struct PackChannelParamCopy {
    void* dst{nullptr};
    HcclChannelUrmaRes param{};
    bool captured{false};
};

static PackChannelParamCopy g_packChannelParamCopy;

static HcclResult
StubMemSyncCopyCaptureChannelParam(void* dst, uint64_t destMax, const void* src, uint64_t count, HcclRtMemcpyKind kind)
{
    (void)destMax;
    if (kind == HcclRtMemcpyKind::HCCL_RT_MEMCPY_KIND_HOST_TO_DEVICE && count == sizeof(HcclChannelUrmaRes)
        && src != nullptr) {
        g_packChannelParamCopy.dst = dst;
        g_packChannelParamCopy.param = *static_cast<const HcclChannelUrmaRes*>(src);
        g_packChannelParamCopy.captured = true;
    }
    return HCCL_SUCCESS;
}

// 统计 hrtFree 调用次数, 用于校验 AicpuChannelPackDeviceMem 移动赋值是否释放目标对象原有内存
static uint32_t g_packHrtFreeCount = 0;

class TestPackAicpuChannels : public TestChannelProcess {
public:
    void SetUp() override
    {
        TestChannelProcess::SetUp();
        g_packChannelParamCopy = PackChannelParamCopy{};
        g_packHrtFreeCount = 0;
        MOCKER(hrtGetDevice).stubs().will(invoke(+[](int32_t* deviceId) -> HcclResult {
            *deviceId = 0;
            return HCCL_SUCCESS;
        }));
        MOCKER(hrtMalloc).stubs().will(invoke(+[](void** ptr, u64 size, bool) -> HcclResult {
            *ptr = std::malloc(static_cast<size_t>(size));
            return *ptr != nullptr ? HCCL_SUCCESS : HCCL_E_MEMORY;
        }));
        MOCKER(hrtFree).stubs().will(invoke(+[](void* ptr) -> HcclResult {
            ++g_packHrtFreeCount;
            std::free(ptr);
            return HCCL_SUCCESS;
        }));
        MOCKER(hrtMemSyncCopy).stubs().will(invoke(StubMemSyncCopyCaptureChannelParam));
    }
};

class FakeAicpuUrmaChannelForPack : public hcomm::AicpuTsUrmaChannel {
public:
    explicit FakeAicpuUrmaChannelForPack(uint64_t sqContextDevAddr = 0)
        : hcomm::AicpuTsUrmaChannel(nullptr, HcommChannelDesc{}, COMM_ENGINE_RESERVED),
          sqContextDevAddr_(sqContextDevAddr)
    {}

    HcclResult EnsureSqContextDevAddr() override { return HCCL_SUCCESS; }
    uint64_t GetSqContextDevAddr() const override { return sqContextDevAddr_; }

private:
    uint64_t sqContextDevAddr_{0};
};

constexpr size_t PACK_TEST_DATA_SIZE = 32U;

static HcclResult StubPackH2DResWithPayload(hcomm::AicpuTsUrmaChannel*, std::vector<char>& buffer)
{
    buffer.assign(PACK_TEST_DATA_SIZE, 'x');
    return HCCL_SUCCESS;
}

static void ExpectPackedChannelParam(const hcomm::AicpuChannelPackDeviceMem& packMem, bool hasSqContext)
{
    ASSERT_TRUE(g_packChannelParamCopy.captured);
    EXPECT_EQ(g_packChannelParamCopy.dst, packMem.channelParamMem.ptr());

    const HcclChannelUrmaRes& param = g_packChannelParamCopy.param;
    EXPECT_STREQ(param.hcomId, "test_tag");
    EXPECT_EQ(param.listNum, 1U);
    EXPECT_EQ(param.uniqueIdSize, PACK_TEST_DATA_SIZE);
    ASSERT_NE(param.channelList, nullptr);
    EXPECT_EQ(param.channelList, packMem.channelListMem.ptr());
    ASSERT_NE(param.uniqueIdAddr, nullptr);
    EXPECT_EQ(param.uniqueIdAddr, packMem.packDataMem.ptr());
    ASSERT_NE(param.channelSizeAddr, nullptr);
    EXPECT_EQ(param.channelSizeAddr, packMem.channelSizeMem.ptr());
    if (hasSqContext) {
        EXPECT_NE(param.entityPiCiAddrList, nullptr);
        EXPECT_EQ(param.entityPiCiAddrList, packMem.piCiAddrListDev.ptr());
    } else {
        EXPECT_EQ(param.entityPiCiAddrList, nullptr);
        EXPECT_EQ(packMem.piCiAddrListDev.ptr(), nullptr);
    }
}

TEST_F(TestPackAicpuChannels, Ut_PackAicpuChannels_When_PackMemNotEmpty_Expect_Para)
{
    hcomm::AicpuChannelPackDeviceMem packMem;
    packMem.channelParamMem = hccl::DeviceMem(reinterpret_cast<void*>(0x1), 1);
    ChannelHandle deviceHandles[1] = {static_cast<ChannelHandle>(0x1234)};

    EXPECT_EQ(
        hcomm::ChannelProcess::PackAicpuChannelsToDeviceMem(deviceHandles, nullptr, 1, "test_tag", packMem),
        HCCL_E_PARA);
}

TEST_F(TestPackAicpuChannels, Ut_PackAicpuChannels_When_DeviceHandlesNull_Expect_Ptr)
{
    hcomm::AicpuChannelPackDeviceMem packMem;
    EXPECT_EQ(
        hcomm::ChannelProcess::PackAicpuChannelsToDeviceMem(nullptr, nullptr, 1, "test_tag", packMem), HCCL_E_PTR);
}

TEST_F(TestPackAicpuChannels, Ut_PackAicpuChannels_When_ListNumZero_Expect_Para)
{
    hcomm::AicpuChannelPackDeviceMem packMem;
    ChannelHandle deviceHandles[1] = {static_cast<ChannelHandle>(0x1234)};

    EXPECT_EQ(
        hcomm::ChannelProcess::PackAicpuChannelsToDeviceMem(deviceHandles, nullptr, 0, "test_tag", packMem),
        HCCL_E_PARA);
}

TEST_F(TestPackAicpuChannels, Ut_PackAicpuChannels_When_HostHandlesNull_Expect_Ptr)
{
    hcomm::AicpuChannelPackDeviceMem packMem;
    ChannelHandle deviceHandles[1] = {static_cast<ChannelHandle>(0x1234)};

    EXPECT_EQ(
        hcomm::ChannelProcess::PackAicpuChannelsToDeviceMem(deviceHandles, nullptr, 1, "test_tag", packMem),
        HCCL_E_PTR);
}

TEST_F(TestPackAicpuChannels, Ut_PackAicpuChannels_When_HostChannelNull_Expect_Ptr)
{
    hcomm::AicpuChannelPackDeviceMem packMem;
    ChannelHandle deviceHandles[1] = {static_cast<ChannelHandle>(0x1234)};
    ChannelHandle hostHandles[1] = {0};

    EXPECT_EQ(
        hcomm::ChannelProcess::PackAicpuChannelsToDeviceMem(deviceHandles, hostHandles, 1, "test_tag", packMem),
        HCCL_E_PTR);
}

TEST_F(TestPackAicpuChannels, Ut_PackAicpuChannels_When_UrmaChannelValid_Expect_AllDeviceMemReady)
{
    FakeAicpuUrmaChannelForPack channel(0x2000);
    ChannelHandle deviceHandles[1] = {static_cast<ChannelHandle>(0x1234)};
    ChannelHandle hostHandles[1] = {reinterpret_cast<ChannelHandle>(&channel)};
    hcomm::AicpuChannelPackDeviceMem packMem;

    MOCKER_CPP(&hcomm::AicpuTsUrmaChannel::H2DResPack, HcclResult(hcomm::AicpuTsUrmaChannel::*)(std::vector<char>&))
        .stubs()
        .will(invoke(StubPackH2DResWithPayload));

    HcclResult ret
        = hcomm::ChannelProcess::PackAicpuChannelsToDeviceMem(deviceHandles, hostHandles, 1, "test_tag", packMem);
    ASSERT_EQ(ret, HCCL_SUCCESS);

    EXPECT_NE(packMem.channelParamMem.ptr(), nullptr);
    EXPECT_NE(packMem.channelListMem.ptr(), nullptr);
    EXPECT_NE(packMem.channelSizeMem.ptr(), nullptr);
    EXPECT_NE(packMem.packDataMem.ptr(), nullptr);
    EXPECT_NE(packMem.piCiAddrListDev.ptr(), nullptr);
    EXPECT_EQ(packMem.channelListMem.size(), sizeof(ChannelHandle));
    EXPECT_EQ(packMem.channelSizeMem.size(), sizeof(u32));
    EXPECT_EQ(packMem.packDataMem.size(), PACK_TEST_DATA_SIZE);
    EXPECT_EQ(packMem.piCiAddrListDev.size(), sizeof(void*));
    ExpectPackedChannelParam(packMem, true);
}

TEST_F(TestPackAicpuChannels, Ut_PackAicpuChannels_When_NoSqContext_Expect_EntityPiCiAddrListNull)
{
    FakeAicpuUrmaChannelForPack channel(0);
    ChannelHandle deviceHandles[1] = {static_cast<ChannelHandle>(0x1234)};
    ChannelHandle hostHandles[1] = {reinterpret_cast<ChannelHandle>(&channel)};
    hcomm::AicpuChannelPackDeviceMem packMem;

    MOCKER_CPP(&hcomm::AicpuTsUrmaChannel::H2DResPack, HcclResult(hcomm::AicpuTsUrmaChannel::*)(std::vector<char>&))
        .stubs()
        .will(invoke(StubPackH2DResWithPayload));

    HcclResult ret
        = hcomm::ChannelProcess::PackAicpuChannelsToDeviceMem(deviceHandles, hostHandles, 1, "test_tag", packMem);
    ASSERT_EQ(ret, HCCL_SUCCESS);

    ExpectPackedChannelParam(packMem, false);
}

TEST_F(TestPackAicpuChannels, Ut_AicpuChannelPackDeviceMem_When_MoveAssign_Expect_OldMemFreed)
{
    hcomm::AicpuChannelPackDeviceMem src;
    src.channelParamMem = hccl::DeviceMem::alloc(sizeof(HcclChannelUrmaRes));
    src.channelListMem = hccl::DeviceMem::alloc(sizeof(ChannelHandle));
    src.channelSizeMem = hccl::DeviceMem::alloc(sizeof(u32));
    src.packDataMem = hccl::DeviceMem::alloc(PACK_TEST_DATA_SIZE);
    src.piCiAddrListDev = hccl::DeviceMem::alloc(sizeof(void*));

    hcomm::AicpuChannelPackDeviceMem dst;
    dst.channelParamMem = hccl::DeviceMem::alloc(sizeof(HcclChannelUrmaRes));
    dst.channelListMem = hccl::DeviceMem::alloc(sizeof(ChannelHandle));
    dst.channelSizeMem = hccl::DeviceMem::alloc(sizeof(u32));
    dst.packDataMem = hccl::DeviceMem::alloc(PACK_TEST_DATA_SIZE);
    dst.piCiAddrListDev = hccl::DeviceMem::alloc(sizeof(void*));

    void* srcParamPtr = src.channelParamMem.ptr();
    void* srcListPtr = src.channelListMem.ptr();
    void* srcSizePtr = src.channelSizeMem.ptr();
    void* srcPackPtr = src.packDataMem.ptr();
    void* srcPiCiPtr = src.piCiAddrListDev.ptr();
    ASSERT_NE(srcParamPtr, nullptr);
    ASSERT_NE(srcListPtr, nullptr);
    ASSERT_NE(srcSizePtr, nullptr);
    ASSERT_NE(srcPackPtr, nullptr);
    ASSERT_NE(srcPiCiPtr, nullptr);

    dst = std::move(src);

    // 目标对象接管源对象内存, 源对象被置空
    EXPECT_EQ(dst.channelParamMem.ptr(), srcParamPtr);
    EXPECT_EQ(dst.channelListMem.ptr(), srcListPtr);
    EXPECT_EQ(dst.channelSizeMem.ptr(), srcSizePtr);
    EXPECT_EQ(dst.packDataMem.ptr(), srcPackPtr);
    EXPECT_EQ(dst.piCiAddrListDev.ptr(), srcPiCiPtr);
    EXPECT_EQ(src.channelParamMem.ptr(), nullptr);
    EXPECT_EQ(src.channelListMem.ptr(), nullptr);
    EXPECT_EQ(src.channelSizeMem.ptr(), nullptr);
    EXPECT_EQ(src.packDataMem.ptr(), nullptr);
    EXPECT_EQ(src.piCiAddrListDev.ptr(), nullptr);

    // 移动赋值前先释放目标对象原有的 5 块设备内存
    EXPECT_EQ(g_packHrtFreeCount, 5U);
}

TEST_F(TestPackAicpuChannels, Ut_AicpuChannelPackDeviceMem_When_SelfMoveAssign_Expect_Unchanged)
{
    hcomm::AicpuChannelPackDeviceMem packMem;
    packMem.channelParamMem = hccl::DeviceMem::alloc(sizeof(HcclChannelUrmaRes));
    packMem.packDataMem = hccl::DeviceMem::alloc(PACK_TEST_DATA_SIZE);

    void* paramPtr = packMem.channelParamMem.ptr();
    void* packPtr = packMem.packDataMem.ptr();
    ASSERT_NE(paramPtr, nullptr);
    ASSERT_NE(packPtr, nullptr);

    // 通过别名触发自赋值, 避免 -Wself-move 告警
    hcomm::AicpuChannelPackDeviceMem& alias = packMem;
    packMem = std::move(alias);

    EXPECT_EQ(packMem.channelParamMem.ptr(), paramPtr);
    EXPECT_EQ(packMem.packDataMem.ptr(), packPtr);
    // 自赋值不释放内存
    EXPECT_EQ(g_packHrtFreeCount, 0U);
}

TEST_F(TestChannelProcess, Ut_CopyUpdateKernelPackResToDevice_When_TotalSizeTooSmall_Expect_Para)
{
    std::vector<std::vector<char>> hostPackBuffers{{'a', 'b'}, {'c', 'd'}};
    std::vector<u32> channelSizeVec{2U, 2U};
    hccl::DeviceMem channelSizeAddr;
    hccl::DeviceMem devicePackBuf;
    MOCKER(memcpy_s).stubs().will(returnValue(EOK));

    HcclResult ret = hcomm::ChannelProcess::CopyUpdateKernelPackResToDevice(
        hostPackBuffers, channelSizeVec, 3U, channelSizeAddr, devicePackBuf);
    EXPECT_EQ(ret, HCCL_E_PARA);
}

// ===================== 非阻塞建链 UT =====================

// 通用 FakeChannel，支持配置 engine/kind/status/deviceEntityReady/ctxMem
class FakeChannel : public hcomm::Channel, public hcomm::IChannelEntity {
public:
    FakeChannel(CommEngine eng = COMM_ENGINE_AICPU, hcomm::ChannelStatus sta = hcomm::ChannelStatus::READY)
    {
        engine_ = eng;
        channelKind_ = hcomm::HcommChannelKind::AICPU_TS_UBOE;
        fakeStatus_ = sta;
    }
    ~FakeChannel() = default;

    void SetStatus(hcomm::ChannelStatus s) { fakeStatus_ = s; }
    void SetDesc(const HcommChannelDesc& d) { desc_ = d; }
    void SetChannelKind(hcomm::HcommChannelKind kind) { channelKind_ = kind; }
    void SetCtxPtrForTest(void* ctxPtr) { ctxPtr_ = ctxPtr; }
    uint32_t GetEnsureSqContextCalls() const { return ensureSqContextCalls_; }

    HcclResult GetNotifyNum(uint32_t* notifyNum) const override { return HCCL_SUCCESS; }
    HcclResult GetRemoteMems(uint32_t* memNum, CommMem** remoteMem, char*** memInfos) override { return HCCL_SUCCESS; }
    hcomm::ChannelStatus GetStatus() override { return fakeStatus_; }
    const HcommChannelDesc& GetChannelDesc() const override { return desc_; }
    HcclResult Clean() override { return HCCL_SUCCESS; }
    HcclResult Resume() override { return HCCL_SUCCESS; }
    HcclResult NotifyRecord(const uint32_t remoteNotifyIdx) override { return HCCL_SUCCESS; }
    HcclResult NotifyWait(const uint32_t localNotifyIdx, const uint32_t timeout) override { return HCCL_SUCCESS; }
    HcclResult WriteWithNotify(void* dst, const void* src, const uint64_t len, uint32_t remoteNotifyIdx) override
    {
        return HCCL_SUCCESS;
    }
    HcclResult Write(void* dst, const void* src, uint64_t len) override { return HCCL_SUCCESS; }
    HcclResult Read(void* dst, const void* src, uint64_t len) override { return HCCL_SUCCESS; }
    HcclResult ChannelFence() override { return HCCL_SUCCESS; }
    HcclResult EnsureSqContextDevAddr() override
    {
        ++ensureSqContextCalls_;
        return HCCL_SUCCESS;
    }

    // 数据面实体窄接口：fake 自身充当实体，Set/IsDeviceEntityReady 用例调用走实体接口
    hcomm::IChannelEntity* GetChannelEntity() override { return this; }
    HcclResult PreAllocCtx(ChannelHandle& outHandle) override { return HCCL_SUCCESS; }
    void* GetCtxPtr() const override { return ctxPtr_; }
    bool IsDeviceEntityReady() const override { return deviceEntityReady_; }
    void SetDeviceEntityReady() override { deviceEntityReady_ = true; }

private:
    hcomm::ChannelStatus fakeStatus_{hcomm::ChannelStatus::INIT};
    HcommChannelDesc desc_{};
    bool deviceEntityReady_{false};
    uint32_t ensureSqContextCalls_{0};
    void* ctxPtr_{nullptr};
};

// 辅助：注册 FakeChannel 到全局 map
static ChannelHandle RegisterFakeChannel(std::shared_ptr<FakeChannel>& ch)
{
    ChannelHandle handle = reinterpret_cast<ChannelHandle>(ch.get());
    int32_t deviceId = 0;
    // mock hrtGetDevice 返回 0
    hcomm::DeviceChannelKey key{0, handle};
    std::lock_guard<std::mutex> lock(ChannelRegistry().ChannelMapMtx());
    ChannelRegistry().ChannelMap().emplace(handle, ch);
    ChannelRegistry().ChannelD2HMap().emplace(key, handle);
    return handle;
}

// --- HcommChannelBuildDeviceEntity：参数校验 + 三路分发（RoceV2/AivUrma/非 AIV→E_PARA）的 else 分支 ---
TEST_F(TestChannelProcess, Ut_HcommChannelBuildDeviceEntity_When_DevEntityNullptr_Return_E_PTR)
{
    MOCKER(hrtGetDevice).stubs().will(returnValue(HCCL_SUCCESS));
    auto ch = std::make_shared<FakeChannel>(COMM_ENGINE_AICPU, hcomm::ChannelStatus::READY);
    ChannelHandle handle = RegisterFakeChannel(ch);
    EXPECT_EQ(HcommChannelBuildDeviceEntity(handle, nullptr), static_cast<HcommResult>(HCCL_E_PTR));
}

TEST_F(TestChannelProcess, Ut_HcommChannelBuildDeviceEntity_When_NotAivDirectChannel_Expect_E_PARA)
{
    MOCKER(hrtGetDevice).stubs().will(returnValue(HCCL_SUCCESS));
    auto ch = std::make_shared<FakeChannel>(COMM_ENGINE_AICPU, hcomm::ChannelStatus::READY);
    ch->SetChannelKind(hcomm::HcommChannelKind::CPU_ROCE);
    ChannelHandle handle = RegisterFakeChannel(ch);
    uint64_t devEntity = 0;
    // FakeChannel 既非 AivRoceHostLocChannel 也非 AivUrmaChannel → 命中 else 分支返回 E_PARA
    EXPECT_EQ(HcommChannelBuildDeviceEntity(handle, &devEntity), static_cast<HcommResult>(HCCL_E_PARA));
}

TEST_F(TestChannelProcess, Ut_HcommChannelBuildDeviceEntity_When_HandleNotFound_Expect_NotFound)
{
    MOCKER(hrtGetDevice).stubs().will(returnValue(HCCL_SUCCESS));
    ChannelHandle handle = static_cast<ChannelHandle>(0x9999);
    uint64_t devEntity = 0;
    EXPECT_EQ(HcommChannelBuildDeviceEntity(handle, &devEntity), static_cast<HcommResult>(HCCL_E_NOT_FOUND));
}

// UBOE/UB_RTP 已纳入实体白名单，经统一入口应走到 helper 的 BuildDeviceEntity
TEST_F(TestChannelProcess, Ut_HcommChannelBuildDeviceEntity_When_Uboe_Expect_DispatchToHelper)
{
    MOCKER(hrtGetDevice).stubs().will(returnValue(HCCL_SUCCESS));
    hcomm::AicpuTsUboeChannel channel(nullptr, HcommChannelDesc{}, COMM_ENGINE_RESERVED);
    ChannelHandle hostHandle = reinterpret_cast<ChannelHandle>(&channel);
    ChannelHandle deviceHandle = static_cast<ChannelHandle>(0x5678);

    int32_t deviceId = 0;
    hcomm::DeviceChannelKey d2hKey{deviceId, deviceHandle};
    hcomm::DeviceChannelKey h2dKey{deviceId, hostHandle};
    {
        std::lock_guard<std::mutex> lock(ChannelRegistry().ChannelMapMtx());
        ChannelRegistry().ChannelMap().emplace(
            hostHandle, std::shared_ptr<hcomm::Channel>(&channel, [](hcomm::Channel*) {}));
        ChannelRegistry().ChannelD2HMap()[d2hKey] = hostHandle;
        ChannelRegistry().ChannelH2DMap()[h2dKey] = deviceHandle;
        ChannelRegistry().ChannelDestroyHandleMap()[h2dKey] = deviceHandle;
    }

    MOCKER_CPP(&hcomm::AicpuTsUboeUbRtpChannelHelper::BuildDeviceEntity)
        .expects(once())
        .will(invoke(+[](hcomm::AicpuTsUboeUbRtpChannelHelper*, ChannelHandle, ChannelHandle& out) {
            out = static_cast<ChannelHandle>(0x9abc);
            return HCCL_SUCCESS;
        }));

    uint64_t devEntity = 0;
    EXPECT_EQ(HcommChannelBuildDeviceEntity(deviceHandle, &devEntity), static_cast<HcommResult>(HCCL_SUCCESS));
    EXPECT_EQ(devEntity, 0x9abcU);

    std::lock_guard<std::mutex> lock(ChannelRegistry().ChannelMapMtx());
    ChannelRegistry().ChannelMap().erase(hostHandle);
    ChannelRegistry().ChannelD2HMap().erase(d2hKey);
    ChannelRegistry().ChannelH2DMap().erase(h2dKey);
    ChannelRegistry().ChannelDestroyHandleMap().erase(h2dKey);
}

TEST_F(TestChannelProcess, Ut_ChannelIsAicpuTsEntity_When_UbFamily_Expect_True)
{
    MOCKER(hrtGetDevice).stubs().will(returnValue(HCCL_SUCCESS));
    auto ch = std::make_shared<FakeChannel>(COMM_ENGINE_AICPU, hcomm::ChannelStatus::READY);
    ch->SetChannelKind(hcomm::HcommChannelKind::AICPU_TS_UBOE);
    ChannelHandle handle = RegisterFakeChannel(ch);

    bool isEntity = false;
    EXPECT_EQ(hcomm::ChannelProcess::ChannelIsAicpuTsEntity(handle, isEntity), HCCL_SUCCESS);
    EXPECT_TRUE(isEntity);
}

TEST_F(TestChannelProcess, Ut_PreAllocSqContexts_When_Uboe_Expect_EnsureCalled)
{
    auto ch = std::make_shared<FakeChannel>(COMM_ENGINE_AICPU, hcomm::ChannelStatus::READY);
    ch->SetChannelKind(hcomm::HcommChannelKind::AICPU_TS_UB_RTP);
    ChannelHandle handle = RegisterFakeChannel(ch);

    EXPECT_EQ(hcomm::ChannelProcess::PreAllocSqContexts(handle), HCCL_SUCCESS);
    EXPECT_EQ(ch->GetEnsureSqContextCalls(), 1U);
}

TEST_F(TestChannelProcess, Ut_PreAllocSqContexts_When_KindNotInWhiteList_Expect_EnsureNotCalled)
{
    auto ch = std::make_shared<FakeChannel>(COMM_ENGINE_AICPU, hcomm::ChannelStatus::READY);
    ch->SetChannelKind(hcomm::HcommChannelKind::AICPU_TS_PCIE);
    ChannelHandle handle = RegisterFakeChannel(ch);

    EXPECT_EQ(hcomm::ChannelProcess::PreAllocSqContexts(handle), HCCL_SUCCESS);
    EXPECT_EQ(ch->GetEnsureSqContextCalls(), 0U);
}

// 辅助：注册任意 Channel 子类到全局 map
static ChannelHandle RegisterChannel(std::shared_ptr<hcomm::Channel>& ch)
{
    ChannelHandle handle = reinterpret_cast<ChannelHandle>(ch.get());
    hcomm::DeviceChannelKey key{0, handle};
    ChannelRegistry().ChannelMap().emplace(handle, ch);
    ChannelRegistry().ChannelD2HMap().emplace(key, handle);
    return handle;
}

static HcclResult StubBuildAivChannelEntity(hcomm::IChannelEntity*, void** devChannelPtr)
{
    *devChannelPtr = reinterpret_cast<void*>(0x1);
    return HCCL_SUCCESS;
}

// 三路分发之一：AivRoceHostLocChannel → BuildAndGetDevChannelEntity
TEST_F(TestChannelProcess, Ut_HcommChannelBuildDeviceEntity_When_RoceV2_Expect_DelegateRoceV2Build)
{
    MOCKER(hrtGetDevice).stubs().will(returnValue(HCCL_SUCCESS));
    std::shared_ptr<hcomm::Channel> ch
        = std::make_shared<hcomm::AivRoceHostLocChannel>(EndpointHandle{0}, HcommChannelDesc{}, COMM_ENGINE_AIV);
    ChannelHandle handle = RegisterChannel(ch);
    MOCKER_CPP(&hcomm::AivRoceHostLocChannel::BuildAndGetDevChannelEntity).stubs().will(returnValue(HCCL_SUCCESS));
    uint64_t devEntity = 0;
    EXPECT_EQ(HcommChannelBuildDeviceEntity(handle, &devEntity), static_cast<HcommResult>(HCCL_SUCCESS));
}

// 三路分发之二：AivUrmaChannel → GetChannelEntity()->BuildChannelEntityToDevice
TEST_F(TestChannelProcess, Ut_HcommChannelBuildDeviceEntity_When_AivUrma_Expect_DelegateAivBuild)
{
    MOCKER(hrtGetDevice).stubs().will(returnValue(HCCL_SUCCESS));
    std::shared_ptr<hcomm::Channel> ch
        = std::make_shared<hcomm::AivUrmaChannel>(EndpointHandle{0}, HcommChannelDesc{}, COMM_ENGINE_RESERVED);
    ChannelHandle handle = RegisterChannel(ch);
    MOCKER_CPP_VIRTUAL(*ch->GetChannelEntity(), &hcomm::IChannelEntity::BuildChannelEntityToDevice)
        .stubs()
        .will(invoke(StubBuildAivChannelEntity));
    uint64_t devEntity = 0;
    EXPECT_EQ(HcommChannelBuildDeviceEntity(handle, &devEntity), static_cast<HcommResult>(HCCL_SUCCESS));
    EXPECT_NE(devEntity, 0u);
}

TEST_F(TestChannelProcess, Ut_HcommChannelBuildDeviceEntity_When_AivUboe_Expect_DelegateAivBuild)
{
    MOCKER(hrtGetDevice).stubs().will(returnValue(HCCL_SUCCESS));
    HcommChannelDesc desc{};
    desc.remoteEndpoint.protocol = COMM_PROTOCOL_UBOE;
    std::shared_ptr<hcomm::Channel> ch
        = std::make_shared<hcomm::AivUrmaChannel>(EndpointHandle{0}, desc, COMM_ENGINE_AIV);
    ChannelHandle handle = RegisterChannel(ch);
    MOCKER_CPP_VIRTUAL(*ch->GetChannelEntity(), &hcomm::IChannelEntity::BuildChannelEntityToDevice)
        .stubs()
        .will(invoke(StubBuildAivChannelEntity));
    uint64_t devEntity = 0;
    EXPECT_EQ(HcommChannelBuildDeviceEntity(handle, &devEntity), static_cast<HcommResult>(HCCL_SUCCESS));
    EXPECT_EQ(devEntity, 1U);
}

// FakeChannel 同时实现 IAivHostEntitySource：命中 ChannelBuildDeviceEntity 的 AIV 预分配实体分支
class FakeAivHostChannel : public FakeChannel, public hcomm::IAivHostEntitySource {
public:
    FakeAivHostChannel() : FakeChannel(COMM_ENGINE_AIV, hcomm::ChannelStatus::READY)
    {
        // AIV host 实体走 ChannelBuildDeviceEntity 的 AIV 分支，不能落入 AICPU TS 实体白名单
        SetChannelKind(hcomm::HcommChannelKind::AIV_URMA);
    }

    bool IsChannelReady() override { return true; }
    HcclResult GetHostEntityCapacity(
        uint32_t& localBufferNum, uint32_t& remoteBufferNum, uint32_t& sqNum, uint32_t& cqNum) override
    {
        localBufferNum = 0;
        remoteBufferNum = 0;
        sqNum = 0;
        cqNum = 0;
        return HCCL_SUCCESS;
    }
    HcclResult BuildHostEntity(
        ChannelEntity&, std::vector<RegedBufferEntity>&, std::vector<RegedBufferEntity>&, std::vector<SqContext>&,
        std::vector<CqContext>&) override
    {
        return HCCL_SUCCESS;
    }
};

// 辅助：注册 AIV 预分配实体通道；registerH2D=false 模拟预分配地址缺失
static ChannelHandle
RegisterFakeAivHostChannel(std::shared_ptr<FakeAivHostChannel>& ch, ChannelHandle deviceEntity, bool registerH2D)
{
    ChannelHandle handle = reinterpret_cast<ChannelHandle>(ch.get());
    hcomm::DeviceChannelKey key{0, handle};
    ChannelRegistry().ChannelMap().emplace(handle, ch);
    ChannelRegistry().ChannelD2HMap().emplace(key, handle);
    if (registerH2D) {
        ChannelRegistry().ChannelH2DMap().emplace(key, deviceEntity);
    }
    return handle;
}

TEST_F(TestChannelProcess, Ut_HcommChannelBuildDeviceEntity_When_AivHostEntity_Expect_ReturnPreAllocAddress)
{
    MOCKER(hrtGetDevice).stubs().will(returnValue(HCCL_SUCCESS));
    auto ch = std::make_shared<FakeAivHostChannel>();
    const ChannelHandle deviceEntityAddr = static_cast<ChannelHandle>(0x7fff0000ULL);
    ChannelHandle handle = RegisterFakeAivHostChannel(ch, deviceEntityAddr, true);

    uint64_t devEntity = 0;
    EXPECT_EQ(HcommChannelBuildDeviceEntity(handle, &devEntity), static_cast<HcommResult>(HCCL_SUCCESS));
    EXPECT_EQ(devEntity, deviceEntityAddr);
}

TEST_F(TestChannelProcess, Ut_HcommChannelBuildDeviceEntity_When_InputIsDeviceHandle_Expect_SameAddress)
{
    MOCKER(hrtGetDevice).stubs().will(returnValue(HCCL_SUCCESS));
    auto ch = std::make_shared<FakeAivHostChannel>();
    const ChannelHandle deviceEntityAddr = static_cast<ChannelHandle>(0x7fff1000ULL);
    ChannelHandle handle = RegisterFakeAivHostChannel(ch, deviceEntityAddr, true);
    // 设备实体地址反查 host 通道
    ChannelRegistry().ChannelD2HMap().emplace(hcomm::DeviceChannelKey{0, deviceEntityAddr}, handle);

    uint64_t devEntity = 0;
    EXPECT_EQ(HcommChannelBuildDeviceEntity(deviceEntityAddr, &devEntity), static_cast<HcommResult>(HCCL_SUCCESS));
    EXPECT_EQ(devEntity, deviceEntityAddr);
}

TEST_F(TestChannelProcess, Ut_HcommChannelBuildDeviceEntity_When_AivHostEntityNoPreAlloc_Expect_E_INTERNAL)
{
    MOCKER(hrtGetDevice).stubs().will(returnValue(HCCL_SUCCESS));
    auto ch = std::make_shared<FakeAivHostChannel>();
    ChannelHandle handle = RegisterFakeAivHostChannel(ch, 0, false);

    uint64_t devEntity = 0;
    EXPECT_EQ(HcommChannelBuildDeviceEntity(handle, &devEntity), static_cast<HcommResult>(HCCL_E_INTERNAL));
}

// --- GetChannelsInfo 参数校验 ---
TEST_F(TestChannelProcess, Ut_GetChannelsInfo_When_Nullptr_Return_E_PTR)
{
    std::vector<CommEngine> engines;
    std::vector<HcommChannelDesc> descs;
    std::vector<hcomm::ChannelStatus> status;
    EXPECT_EQ(hcomm::ChannelProcess::GetChannelsInfo(nullptr, 1, engines, descs, status), HCCL_E_PTR);
}

TEST_F(TestChannelProcess, Ut_GetChannelsInfo_When_ZeroNum_Return_E_PARA)
{
    ChannelHandle list[1] = {};
    std::vector<CommEngine> engines;
    std::vector<HcommChannelDesc> descs;
    std::vector<hcomm::ChannelStatus> status;
    EXPECT_EQ(hcomm::ChannelProcess::GetChannelsInfo(list, 0, engines, descs, status), HCCL_E_PARA);
}

// --- GetChannelsInfo 正常路径 ---
TEST_F(TestChannelProcess, Ut_GetChannelsInfo_When_Normal_Return_Success)
{
    auto ch = std::make_shared<FakeChannel>(COMM_ENGINE_AICPU, hcomm::ChannelStatus::READY);
    ChannelHandle handle = RegisterFakeChannel(ch);

    std::vector<CommEngine> engines;
    std::vector<HcommChannelDesc> descs;
    std::vector<hcomm::ChannelStatus> status;
    EXPECT_EQ(hcomm::ChannelProcess::GetChannelsInfo(&handle, 1, engines, descs, status), HCCL_SUCCESS);
    EXPECT_EQ(engines[0], COMM_ENGINE_AICPU);
    EXPECT_EQ(status[0], hcomm::ChannelStatus::READY);
}

TEST_F(TestChannelProcess, GetChannelsInfoConvertsStatusExceptionToError)
{
    class ThrowingChannel : public FakeChannel {
    public:
        hcomm::ChannelStatus GetStatus() override { throw std::runtime_error("status query failed"); }
    };
    std::shared_ptr<FakeChannel> ch = std::make_shared<ThrowingChannel>();
    ChannelHandle handle = RegisterFakeChannel(ch);
    std::vector<CommEngine> engines;
    std::vector<HcommChannelDesc> descs;
    std::vector<hcomm::ChannelStatus> status;
    EXPECT_EQ(hcomm::ChannelProcess::GetChannelsInfo(&handle, 1, engines, descs, status), HCCL_E_RUNTIME);
}

// --- GetChannelsInfo channel not found ---
TEST_F(TestChannelProcess, Ut_GetChannelsInfo_When_NotFound_Return_Error)
{
    ChannelHandle handle = static_cast<ChannelHandle>(0x9999);
    std::vector<CommEngine> engines;
    std::vector<HcommChannelDesc> descs;
    std::vector<hcomm::ChannelStatus> status;
    EXPECT_NE(hcomm::ChannelProcess::GetChannelsInfo(&handle, 1, engines, descs, status), HCCL_SUCCESS);
}

// --- GetChannelsInfo 单通道失败时仍继续采集其余通道，保证错误表能覆盖到所有通道 ---
TEST_F(TestChannelProcess, Ut_GetChannelsInfo_When_OneChannelFailed_ContinueCollecting)
{
    auto failed = std::make_shared<FakeChannel>(COMM_ENGINE_CPU, hcomm::ChannelStatus::FAILED);
    auto ready = std::make_shared<FakeChannel>(COMM_ENGINE_CPU, hcomm::ChannelStatus::READY);
    ChannelHandle handles[2] = {RegisterFakeChannel(failed), RegisterFakeChannel(ready)};

    std::vector<CommEngine> engines;
    std::vector<HcommChannelDesc> descs;
    std::vector<hcomm::ChannelStatus> status;
    EXPECT_EQ(hcomm::ChannelProcess::GetChannelsInfo(handles, 2, engines, descs, status), HCCL_SUCCESS);
    EXPECT_EQ(status[0], hcomm::ChannelStatus::FAILED);
    EXPECT_EQ(status[1], hcomm::ChannelStatus::READY);
}

// --- LaunchAicpuKernel: 全部已 ready 则跳过 ---
TEST_F(TestChannelProcess, Ut_LaunchAicpuKernel_When_AllReady_Skip)
{
    auto ch = std::make_shared<FakeChannel>();
    ch->SetDeviceEntityReady();
    ChannelHandle handle = RegisterFakeChannel(ch);

    HcommChannelDesc descs[1] = {};
    std::vector<int32_t> linkStatus = {hcomm::HCOMM_CHANNEL_STATUS_READY};
    int32_t statusList[1] = {0};
    EXPECT_EQ(
        hcomm::AicpuTsChannelEntity::HandleStatus(&handle, 1, COMM_ENGINE_AICPU, descs, linkStatus, statusList),
        HCCL_SUCCESS);
}

TEST_F(TestChannelProcess, Ut_EnsureDeviceReady_When_NotAicpuEngine_Return_NotSupport)
{
    MOCKER(hrtGetDevice).stubs().will(invoke(+[](int32_t* deviceId) -> HcclResult {
        *deviceId = 0;
        return HCCL_SUCCESS;
    }));
    MOCKER_CPP(&hcomm::AicpuCommEngineBinProc::EnsureKernelBinLoaded).expects(never());
    MOCKER(hcomm::ChannelProcess::LaunchChannelKernel).expects(never());

    for (CommEngine engine : {COMM_ENGINE_CPU, COMM_ENGINE_AIV, COMM_ENGINE_CCU}) {
        auto ch = std::make_shared<FakeChannel>(engine);
        ChannelHandle handle = RegisterFakeChannel(ch);

        EXPECT_EQ(hcomm::AicpuTsChannelEntity::EnsureDeviceReady(&handle, 1), HCCL_E_NOT_SUPPORT) << engine;
    }
}

TEST_F(TestChannelProcess, Ut_EnsureDeviceReady_When_AllReady_Expect_NoKernelLaunch)
{
    MOCKER(hrtGetDevice).stubs().will(invoke(+[](int32_t* deviceId) -> HcclResult {
        *deviceId = 0;
        return HCCL_SUCCESS;
    }));
    // 隔离 bin 文件加载，保留 EnsureDeviceReady 到 LaunchKernel 的真实筛选路径。
    MOCKER_CPP(&hcomm::AicpuCommEngineBinProc::EnsureKernelBinLoaded).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER(hcomm::ChannelProcess::LaunchChannelKernel).expects(never());

    for (CommEngine engine : {COMM_ENGINE_AICPU, COMM_ENGINE_AICPU_TS}) {
        auto first = std::make_shared<FakeChannel>(engine);
        auto second = std::make_shared<FakeChannel>(engine);
        first->SetDeviceEntityReady();
        second->SetDeviceEntityReady();
        const ChannelHandle channelList[] = {RegisterFakeChannel(first), RegisterFakeChannel(second)};

        EXPECT_EQ(hcomm::AicpuTsChannelEntity::EnsureDeviceReady(channelList, 2), HCCL_SUCCESS) << engine;
        EXPECT_TRUE(first->GetChannelEntity()->IsDeviceEntityReady());
        EXPECT_TRUE(second->GetChannelEntity()->IsDeviceEntityReady());
    }
}

class TestChannelEnsureDeviceReady : public TestChannelProcess {
public:
    void SetUp() override
    {
        TestChannelProcess::SetUp();
        activeTest_ = this;
        MOCKER(hrtGetDevice).stubs().will(invoke(+[](int32_t* deviceId) -> HcclResult {
            *deviceId = 0;
            return HCCL_SUCCESS;
        }));
        // 隔离设备级 teardown 失败标记：须在 hrtGetDevice mock 之后复位，否则清的是兜底槽而非 device 0 槽
        hcomm::ResetTeardownKernelFailed();
    }

    void TearDown() override
    {
        TestChannelProcess::TearDown();
        activeTest_ = nullptr;
    }

    static HcclResult InitUnreadyChannel(
        ChannelHandle* deviceHandles, ChannelHandle* hostHandles, HcommChannelDesc* descs, uint32_t num,
        aclrtBinHandle binHandle)
    {
        auto& test = *activeTest_;
        if (num != 1 || deviceHandles == nullptr || hostHandles == nullptr || descs == nullptr) {
            ADD_FAILURE() << "Expected exactly one unready channel";
            return HCCL_E_INTERNAL;
        }
        EXPECT_EQ(hostHandles[0], test.unreadyHost_);
        EXPECT_EQ(descs[0].notifyNum, 7U);
        EXPECT_EQ(binHandle, test.binHandle_);
        // 模拟 kernel 写入 ctx；输出数组保持为零，映射必须通过真实 ctx 回读完成。
        test.ctx_.abiHeader.size = sizeof(test.ctx_);
        test.ctx_.deviceChannel = &test.transport_;
        return HCCL_SUCCESS;
    }

    static HcclResult InitUnreadyChannelBadCtxSize(
        ChannelHandle* deviceHandles, ChannelHandle* hostHandles, HcommChannelDesc* descs, uint32_t num,
        aclrtBinHandle binHandle)
    {
        HcclResult ret = InitUnreadyChannel(deviceHandles, hostHandles, descs, num, binHandle);
        if (ret != HCCL_SUCCESS) {
            return ret;
        }
        activeTest_->ctx_.abiHeader.size = sizeof(activeTest_->ctx_) - 1;
        return HCCL_SUCCESS;
    }

    static TestChannelEnsureDeviceReady* activeTest_;
    const aclrtBinHandle binHandle_{reinterpret_cast<aclrtBinHandle>(1)};
    ChannelHandle unreadyHost_{0};
    hcomm::HcommAicpuChannelCtx ctx_{};
    uint64_t transport_{0};
};

TestChannelEnsureDeviceReady* TestChannelEnsureDeviceReady::activeTest_ = nullptr;

TEST_F(TestChannelEnsureDeviceReady, Ut_EnsureDeviceReady_When_PartiallyReady_Expect_InitUnreadyOnly)
{
    auto ready = std::make_shared<FakeChannel>(COMM_ENGINE_AICPU_TS);
    auto unready = std::make_shared<FakeChannel>(COMM_ENGINE_AICPU_TS);
    ready->SetDeviceEntityReady();
    unready->SetCtxPtrForTest(&ctx_);
    HcommChannelDesc desc{};
    desc.notifyNum = 7;
    unready->SetDesc(desc);
    const ChannelHandle hostHandles[] = {RegisterFakeChannel(ready), RegisterFakeChannel(unready)};
    unreadyHost_ = hostHandles[1];

    uint64_t readyTransport = 0;
    const ChannelHandle originalDeviceHandles[]
        = {reinterpret_cast<ChannelHandle>(&readyTransport), reinterpret_cast<ChannelHandle>(&ctx_)};
    ASSERT_EQ(hcomm::ChannelProcess::FillChannelD2HMap(originalDeviceHandles, hostHandles, 2), HCCL_SUCCESS);
    MOCKER_CPP(&hcomm::AicpuCommEngineBinProc::EnsureKernelBinLoaded).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&hcomm::AicpuCommEngineBinProc::GetBinHandle).stubs().will(returnValue(binHandle_));
    MOCKER(hcomm::ChannelProcess::LaunchChannelKernel)
        .expects(exactly(1))
        .with(mockcpp::any(), mockcpp::any(), mockcpp::any(), eq(uint32_t{1}), eq(binHandle_))
        .will(invoke(InitUnreadyChannel));
    MOCKER(hrtMemSyncCopy)
        .expects(exactly(1))
        .with(
            mockcpp::any(), eq(uint64_t{sizeof(ctx_)}), eq(static_cast<const void*>(&ctx_)), eq(uint64_t{sizeof(ctx_)}),
            eq(HcclRtMemcpyKind::HCCL_RT_MEMCPY_KIND_DEVICE_TO_HOST))
        .will(invoke(+[](void* dst, uint64_t destMax, const void* src, uint64_t count, HcclRtMemcpyKind) -> HcclResult {
            return memcpy_s(dst, destMax, src, count) == EOK ? HCCL_SUCCESS : HCCL_E_INTERNAL;
        }));

    ASSERT_EQ(hcomm::AicpuTsChannelEntity::EnsureDeviceReady(hostHandles, 2), HCCL_SUCCESS);
    EXPECT_TRUE(ready->IsDeviceEntityReady());
    EXPECT_TRUE(unready->IsDeviceEntityReady());

    // Query/复用路径读取 H2D，应继续返回 Acquire 发布的 ctx 句柄，而不是 transport 句柄。
    ChannelHandle deviceHandle = 0;
    ASSERT_EQ(hcomm::ChannelProcess::ResolveHostHandleToDevice(unreadyHost_, deviceHandle), HCCL_SUCCESS);
    EXPECT_EQ(deviceHandle, reinterpret_cast<ChannelHandle>(&ctx_));
    // 内部路径读取 original 表，应拿到 ctx 回填的真实 transport 句柄。
    ChannelHandle originalHandle = 0;
    ASSERT_EQ(hcomm::ChannelProcess::ResolveHostHandleToOriginalDevice(unreadyHost_, originalHandle), HCCL_SUCCESS);
    EXPECT_EQ(originalHandle, reinterpret_cast<ChannelHandle>(&transport_));
    // transport 不再登记 D2H；外部输入应使用 ctx/entity，内部原始句柄仅供销毁和 Entity 兼容路径。
    ChannelHandle hostHandle = 0;
    EXPECT_EQ(hcomm::ChannelProcess::ResolveUserHandleToHost(originalHandle, hostHandle), HCCL_E_NOT_FOUND);
    ASSERT_EQ(hcomm::ChannelProcess::ResolveHostHandleToDevice(hostHandles[0], deviceHandle), HCCL_SUCCESS);
    EXPECT_EQ(deviceHandle, originalDeviceHandles[0]);

    // 第二次调用全部已就绪，不应再次下发 kernel 或回读 ctx。
    EXPECT_EQ(hcomm::AicpuTsChannelEntity::EnsureDeviceReady(hostHandles, 2), HCCL_SUCCESS);
}

TEST_F(TestChannelEnsureDeviceReady, Ut_EnsureDeviceReady_When_LoadBinFailed_Expect_Error)
{
    auto channel = std::make_shared<FakeChannel>(COMM_ENGINE_AICPU_TS);
    const ChannelHandle hostHandle = RegisterFakeChannel(channel);
    const ChannelHandle ctxHandle = reinterpret_cast<ChannelHandle>(&ctx_);
    ASSERT_EQ(hcomm::ChannelProcess::FillChannelD2HMap(&ctxHandle, &hostHandle, 1), HCCL_SUCCESS);
    MOCKER_CPP(&hcomm::AicpuCommEngineBinProc::EnsureKernelBinLoaded)
        .expects(exactly(1))
        .will(returnValue(HCCL_E_RUNTIME));
    MOCKER_CPP(&hcomm::AicpuCommEngineBinProc::GetBinHandle).expects(never());
    MOCKER(hcomm::ChannelProcess::LaunchChannelKernel).expects(never());

    EXPECT_EQ(hcomm::AicpuTsChannelEntity::EnsureDeviceReady(&hostHandle, 1), HCCL_E_RUNTIME);
    EXPECT_FALSE(channel->IsDeviceEntityReady());
    ChannelHandle deviceHandle = 0;
    ASSERT_EQ(hcomm::ChannelProcess::ResolveHostHandleToDevice(hostHandle, deviceHandle), HCCL_SUCCESS);
    EXPECT_EQ(deviceHandle, ctxHandle);
}

// --- EnsureDeviceReady: ctx size 不足时在回读校验处失败，不标记 device 就绪 ---
TEST_F(TestChannelEnsureDeviceReady, Ut_EnsureDeviceReady_When_CtxSizeInvalid_Expect_Error)
{
    auto unready = std::make_shared<FakeChannel>(COMM_ENGINE_AICPU_TS);
    unready->SetCtxPtrForTest(&ctx_);
    HcommChannelDesc desc{};
    desc.notifyNum = 7;
    unready->SetDesc(desc);
    const ChannelHandle hostHandles[] = {RegisterFakeChannel(unready)};
    unreadyHost_ = hostHandles[0];

    const ChannelHandle originalDeviceHandles[] = {reinterpret_cast<ChannelHandle>(&ctx_)};
    ASSERT_EQ(hcomm::ChannelProcess::FillChannelD2HMap(originalDeviceHandles, hostHandles, 1), HCCL_SUCCESS);
    MOCKER_CPP(&hcomm::AicpuCommEngineBinProc::EnsureKernelBinLoaded).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&hcomm::AicpuCommEngineBinProc::GetBinHandle).stubs().will(returnValue(binHandle_));
    MOCKER(hcomm::ChannelProcess::LaunchChannelKernel)
        .expects(exactly(1))
        .with(mockcpp::any(), mockcpp::any(), mockcpp::any(), eq(uint32_t{1}), eq(binHandle_))
        .will(invoke(InitUnreadyChannelBadCtxSize));
    MOCKER(hrtMemSyncCopy)
        .expects(exactly(1))
        .with(
            mockcpp::any(), eq(uint64_t{sizeof(ctx_)}), eq(static_cast<const void*>(&ctx_)), eq(uint64_t{sizeof(ctx_)}),
            eq(HcclRtMemcpyKind::HCCL_RT_MEMCPY_KIND_DEVICE_TO_HOST))
        .will(invoke(+[](void* dst, uint64_t destMax, const void* src, uint64_t count, HcclRtMemcpyKind) -> HcclResult {
            return memcpy_s(dst, destMax, src, count) == EOK ? HCCL_SUCCESS : HCCL_E_INTERNAL;
        }));

    EXPECT_EQ(hcomm::AicpuTsChannelEntity::EnsureDeviceReady(hostHandles, 1), HCCL_E_INTERNAL);
    EXPECT_FALSE(unready->IsDeviceEntityReady());
}

// --- FillAivDevEntities: 全 ready 跳过 ---
TEST_F(TestChannelProcess, Ut_FillAivDevEntities_When_AllReady_Skip)
{
    auto ch = std::make_shared<FakeChannel>();
    ch->SetDeviceEntityReady();
    ChannelHandle handle = RegisterFakeChannel(ch);

    HcommChannelDesc descs[1] = {};
    std::vector<int32_t> linkStatus = {hcomm::HCOMM_CHANNEL_STATUS_READY};
    int32_t statusList[1] = {0};
    EXPECT_EQ(hcomm::AivChannelEntity::HandleStatus(&handle, 1, descs, linkStatus, statusList), HCCL_SUCCESS);
}

// --- FillAivDevEntities: 非 READY 状态跳过 ---
TEST_F(TestChannelProcess, Ut_FillAivDevEntities_When_NotReadyStatus_Skip)
{
    auto ch = std::make_shared<FakeChannel>();
    ChannelHandle handle = RegisterFakeChannel(ch);

    HcommChannelDesc descs[1] = {};
    std::vector<int32_t> linkStatus = {hcomm::HCOMM_CHANNEL_STATUS_CONNECTING};
    int32_t statusList[1] = {0};
    EXPECT_EQ(hcomm::AivChannelEntity::HandleStatus(&handle, 1, descs, linkStatus, statusList), HCCL_SUCCESS);
    EXPECT_FALSE(ch->GetChannelEntity()->IsDeviceEntityReady());
}

// --- PreAllocChannels: 非 AICPU/AIV engine 直接拷贝 ---
TEST_F(TestChannelProcess, Ut_PreAllocChannels_When_NotSupported_Return_HostHandle)
{
    auto ch = std::make_shared<FakeChannel>(COMM_ENGINE_CPU);
    ChannelHandle target = reinterpret_cast<ChannelHandle>(ch.get());

    ChannelHandle userChannels[1] = {};
    HcommChannelDesc descs[1] = {};
    EXPECT_EQ(
        hcomm::ChannelProcess::PrepareUserChannels(&target, userChannels, descs, 1, COMM_ENGINE_CPU), HCCL_SUCCESS);
    EXPECT_EQ(userChannels[0], target);
}

// --- PreAllocChannels: 参数校验 ---
TEST_F(TestChannelProcess, Ut_PreAllocChannels_When_Nullptr_Return_E_PTR)
{
    ChannelHandle userChannels[1] = {};
    HcommChannelDesc descs[1] = {};
    EXPECT_EQ(
        hcomm::ChannelProcess::PrepareUserChannels(nullptr, userChannels, descs, 1, COMM_ENGINE_AICPU), HCCL_E_PTR);
}

// --- PreAllocChannels: channelNum=0 ---
TEST_F(TestChannelProcess, Ut_PreAllocChannels_When_ZeroNum_Return_E_PARA)
{
    ChannelHandle target[1] = {};
    ChannelHandle userChannels[1] = {};
    HcommChannelDesc descs[1] = {};
    EXPECT_EQ(
        hcomm::ChannelProcess::PrepareUserChannels(target, userChannels, descs, 0, COMM_ENGINE_AICPU), HCCL_E_PARA);
}

// --- UnwrapChannelHandle: handle=0 ---
TEST_F(TestChannelProcess, Ut_UnwrapChannelHandle_When_HandleZero_Return_E_PTR)
{
    ChannelHandle handle = 0;
    EXPECT_EQ(hcomm::UnwrapChannelHandle(handle), HCCL_E_PTR);
}

// --- UnwrapChannelHandle: AICPU ChannelEntity 解包为原 hcomm 通道句柄 ---
TEST_F(TestChannelProcess, Ut_UnwrapChannelHandle_When_ChannelEntity_UnwrapCompatHandle)
{
    ChannelEntity entity{};
    entity.abiHeader.version = HCOMM_CHANNEL_ENTITY_VERSION;
    entity.abiHeader.magicWord = HCOMM_CHANNEL_ENTITY_MAGIC_WORD;
    entity.abiHeader.size = sizeof(ChannelEntity);
    entity.compatChannelHandle = static_cast<ChannelHandle>(0x1234);

    ChannelHandle handle = reinterpret_cast<ChannelHandle>(&entity);
    EXPECT_EQ(hcomm::UnwrapChannelHandle(handle), HCCL_SUCCESS);
    EXPECT_EQ(handle, static_cast<ChannelHandle>(0x1234));
}

// --- UnwrapChannelHandle: upstream ctx 句柄解包为 device transport 句柄 ---
TEST_F(TestChannelProcess, Ut_UnwrapChannelHandle_When_LegacyCtx_UnwrapDeviceHandle)
{
    hcomm::HcommAicpuChannelCtx ctx{};
    ctx.abiHeader.size = sizeof(ctx);
    ctx.deviceChannel = reinterpret_cast<void*>(0x1234);

    ChannelHandle handle = reinterpret_cast<ChannelHandle>(&ctx);
    EXPECT_EQ(hcomm::UnwrapChannelHandle(handle), HCCL_SUCCESS);
    EXPECT_EQ(handle, static_cast<ChannelHandle>(0x1234));
}

// --- UnwrapChannelHandle: upstream ctx 未完成 device 初始化时报错 ---
TEST_F(TestChannelProcess, Ut_UnwrapChannelHandle_When_LegacyCtxDeviceHandleNull_Return_E_INTERNAL)
{
    hcomm::HcommAicpuChannelCtx ctx{};
    ctx.abiHeader.size = sizeof(ctx);

    ChannelHandle handle = reinterpret_cast<ChannelHandle>(&ctx);
    EXPECT_EQ(hcomm::UnwrapChannelHandle(handle), HCCL_E_INTERNAL);
}

// --- UnwrapChannelHandle: ctx abiHeader.size 非法时报错 ---
TEST_F(TestChannelProcess, Ut_UnwrapChannelHandle_When_LegacyCtxSizeInvalid_Return_E_INTERNAL)
{
    HcommAicpuChannelCtx ctx{};
    ctx.abiHeader.version = HCOMM_AICPU_CHANNEL_CTX_VERSION;
    ctx.abiHeader.magicWord = HCOMM_AICPU_CHANNEL_CTX_MAGIC_WORD;
    ctx.abiHeader.size = sizeof(ctx) - 1;
    ctx.deviceChannel = reinterpret_cast<void*>(0x1234);

    ChannelHandle handle = reinterpret_cast<ChannelHandle>(&ctx);
    EXPECT_EQ(UnwrapChannelHandle(handle), HCCL_E_INTERNAL);
}

// --- UnwrapChannelHandle: magic word 不匹配则保持不变 ---
TEST_F(TestChannelProcess, Ut_UnwrapChannelHandle_When_MagicNotMatch_KeepHandle)
{
    uint8_t rawStorage[sizeof(ChannelEntity)] = {};
    auto* header = reinterpret_cast<CommAbiHeader*>(rawStorage);
    header->version = 0;
    header->magicWord = 0;

    ChannelHandle handle = reinterpret_cast<ChannelHandle>(rawStorage);
    ChannelHandle original = handle;
    EXPECT_EQ(hcomm::UnwrapChannelHandle(handle), HCCL_SUCCESS);
    EXPECT_EQ(handle, original);
}

TEST_F(TestChannelProcess, Ut_RegisterChannelHandleAlias_When_QueryAndDestroyUseDifferentHandles)
{
    constexpr ChannelHandle deviceHandle = 0x1234;
    constexpr ChannelHandle hostHandle = 0x9abc;

    ChannelEntity entity{};
    entity.abiHeader.version = HCOMM_CHANNEL_ENTITY_VERSION;
    entity.abiHeader.magicWord = HCOMM_CHANNEL_ENTITY_MAGIC_WORD;
    entity.abiHeader.size = sizeof(ChannelEntity);
    const ChannelHandle entityHandle = reinterpret_cast<ChannelHandle>(&entity);

    hcomm::DeviceChannelKey deviceKey{0, deviceHandle};
    hcomm::DeviceChannelKey hostKey{0, hostHandle};
    {
        std::lock_guard<std::mutex> lock(ChannelRegistry().ChannelMapMtx());
        ChannelRegistry().ChannelD2HMap()[deviceKey] = hostHandle;
        ChannelRegistry().ChannelH2DMap()[hostKey] = deviceHandle;
    }

    EXPECT_EQ(hcomm::ChannelProcess::RegisterChannelHandleAlias(entityHandle, hostHandle), HCCL_SUCCESS);

    ChannelHandle queryHandle = 0;
    EXPECT_EQ(hcomm::ChannelProcess::ResolveHostHandleToDevice(hostHandle, queryHandle), HCCL_SUCCESS);
    EXPECT_EQ(queryHandle, entityHandle);

    ChannelHandle destroyHandle = 0;
    {
        std::lock_guard<std::mutex> lock(ChannelRegistry().ChannelMapMtx());
        const auto itDestroy = ChannelRegistry().ChannelDestroyHandleMap().find(hostKey);
        ASSERT_TRUE(itDestroy != ChannelRegistry().ChannelDestroyHandleMap().end());
        destroyHandle = itDestroy->second;
    }
    EXPECT_EQ(destroyHandle, deviceHandle);
}

TEST_F(TestChannelProcess, Ut_RegisterChannelHandleAlias_When_RepeatedBuildKeepOriginalDeviceHandle)
{
    constexpr ChannelHandle deviceHandle = 0x1234;
    constexpr ChannelHandle hostHandle = 0x9abc;

    ChannelEntity firstEntity{};
    firstEntity.abiHeader.version = HCOMM_CHANNEL_ENTITY_VERSION;
    firstEntity.abiHeader.magicWord = HCOMM_CHANNEL_ENTITY_MAGIC_WORD;
    firstEntity.abiHeader.size = sizeof(ChannelEntity);
    const ChannelHandle firstEntityHandle = reinterpret_cast<ChannelHandle>(&firstEntity);

    ChannelEntity secondEntity{};
    secondEntity.abiHeader.version = HCOMM_CHANNEL_ENTITY_VERSION;
    secondEntity.abiHeader.magicWord = HCOMM_CHANNEL_ENTITY_MAGIC_WORD;
    secondEntity.abiHeader.size = sizeof(ChannelEntity);
    const ChannelHandle secondEntityHandle = reinterpret_cast<ChannelHandle>(&secondEntity);

    hcomm::DeviceChannelKey deviceKey{0, deviceHandle};
    hcomm::DeviceChannelKey hostKey{0, hostHandle};
    {
        std::lock_guard<std::mutex> lock(ChannelRegistry().ChannelMapMtx());
        ChannelRegistry().ChannelD2HMap()[deviceKey] = hostHandle;
        ChannelRegistry().ChannelH2DMap()[hostKey] = deviceHandle;
    }

    ASSERT_EQ(hcomm::ChannelProcess::RegisterChannelHandleAlias(firstEntityHandle, hostHandle), HCCL_SUCCESS);
    ASSERT_EQ(hcomm::ChannelProcess::RegisterChannelHandleAlias(secondEntityHandle, hostHandle), HCCL_SUCCESS);

    ChannelHandle currentHandle = 0;
    ASSERT_EQ(hcomm::ChannelProcess::ResolveHostHandleToDevice(hostHandle, currentHandle), HCCL_SUCCESS);
    EXPECT_EQ(currentHandle, secondEntityHandle);

    ChannelHandle originalHandle = 0;
    ASSERT_EQ(hcomm::ChannelProcess::ResolveHostHandleToOriginalDevice(hostHandle, originalHandle), HCCL_SUCCESS);
    EXPECT_EQ(originalHandle, deviceHandle);
}

TEST_F(TestChannelProcess, Ut_ResolveOriginalDevice_When_DestroyHandleMissing_Expect_NotFound)
{
    constexpr ChannelHandle hostHandle = 0x1234;
    constexpr ChannelHandle publicHandle = 0x9abc;
    const hcomm::DeviceChannelKey hostKey{0, hostHandle};
    {
        std::lock_guard<std::mutex> lock(ChannelRegistry().ChannelMapMtx());
        ChannelRegistry().ChannelH2DMap()[hostKey] = publicHandle;
    }

    ChannelHandle originalHandle = 0;
    EXPECT_EQ(hcomm::ChannelProcess::ResolveHostHandleToOriginalDevice(hostHandle, originalHandle), HCCL_E_NOT_FOUND);
}

TEST_F(TestChannelProcess, Ut_RegisterChannelHandleAlias_When_SamePublicHandleRepeated_Expect_KeepDestroyHandle)
{
    constexpr ChannelHandle deviceHandle = 0x1234;
    constexpr ChannelHandle hostHandle = 0x9abc;
    constexpr ChannelHandle publicHandle = 0x7777;

    hcomm::DeviceChannelKey deviceKey{0, deviceHandle};
    hcomm::DeviceChannelKey hostKey{0, hostHandle};
    {
        std::lock_guard<std::mutex> lock(ChannelRegistry().ChannelMapMtx());
        ChannelRegistry().ChannelD2HMap()[deviceKey] = hostHandle;
        ChannelRegistry().ChannelH2DMap()[hostKey] = publicHandle;
    }

    ASSERT_EQ(hcomm::ChannelProcess::RegisterChannelHandleAlias(publicHandle, hostHandle), HCCL_SUCCESS);

    std::lock_guard<std::mutex> lock(ChannelRegistry().ChannelMapMtx());
    EXPECT_EQ(
        ChannelRegistry().ChannelDestroyHandleMap().find(hostKey), ChannelRegistry().ChannelDestroyHandleMap().end());
}

// 可配置 GetStatus 返回值的 Fake Channel，用于 ChannelGetStatus 测试
class FakeStatusChannel : public hcomm::Channel {
public:
    explicit FakeStatusChannel(hcomm::ChannelStatus status)
        : hcomm::Channel(
              nullptr, HcommChannelDesc{}, COMM_ENGINE_RESERVED, hcomm::HcommChannelKind::AICPU_TS_UBOE,
              "FakeStatusChannel"),
          status_(status)
    {}
    const HcommChannelDesc& GetChannelDesc() const override { return channelDesc_; }
    void SetChannelDesc(const HcommChannelDesc& channelDesc) { channelDesc_ = channelDesc; }
    HcclResult GetNotifyNum(uint32_t* notifyNum) const override { return HCCL_SUCCESS; }
    HcclResult GetRemoteMems(uint32_t* memNum, CommMem** remoteMem, char*** memInfos) override { return HCCL_SUCCESS; }
    hcomm::ChannelStatus GetStatus() override { return status_; }
    HcclResult Clean() override { return HCCL_SUCCESS; }
    HcclResult Resume() override { return HCCL_SUCCESS; }
    HcclResult NotifyRecord(const uint32_t remoteNotifyIdx) override { return HCCL_SUCCESS; }
    HcclResult NotifyWait(const uint32_t localNotifyIdx, const uint32_t timeout) override { return HCCL_SUCCESS; }
    HcclResult WriteWithNotify(void* dst, const void* src, const uint64_t len, uint32_t remoteNotifyIdx) override
    {
        return HCCL_SUCCESS;
    }
    HcclResult Write(void* dst, const void* src, uint64_t len) override { return HCCL_SUCCESS; }
    HcclResult Read(void* dst, const void* src, uint64_t len) override { return HCCL_SUCCESS; }
    HcclResult ChannelFence() override { return HCCL_SUCCESS; }

private:
    hcomm::ChannelStatus status_;
    HcommChannelDesc channelDesc_{};
};

// 将 channel 注册到 ChannelMap / ChannelD2HMap（deviceId=0，handle 即 channel 指针值）
static ChannelHandle RegisterFakeChannel(std::shared_ptr<hcomm::Channel> channel)
{
    ChannelHandle handle = reinterpret_cast<ChannelHandle>(channel.get());
    ChannelRegistry().ChannelMap()[handle] = std::move(channel);
    hcomm::DeviceChannelKey key{0, handle};
    ChannelRegistry().ChannelD2HMap()[key] = handle;
    return handle;
}

// 注册到通道表中的非 CCU 通道应返回不支持，避免错误解读实体地址
TEST_F(TestChannelProcess, Ut_CcuChannelGetEntity_When_ChannelIsNotCcu_Return_HCCL_E_NOT_SUPPORT)
{
    auto channel = std::make_shared<FakeChannelForProcess>(hcomm::HcommChannelKind::AICPU_TS_UBOE);
    ChannelHandle handle = RegisterFakeChannel(channel);
    HcclSetThreadDeviceId(0);

    HcommCcuChannelEntity channelEntity{};
    auto ret = hcomm::ChannelProcess::CcuChannelGetEntity(handle, &channelEntity);
    EXPECT_EQ(ret, HCCL_E_NOT_SUPPORT);
    EXPECT_EQ(channelEntity.header.size, 0U);
}

// 未建立 transport 的 CCU 通道应返回未就绪，覆盖入口到 CcuUrmaChannel 的分发
TEST_F(TestChannelProcess, Ut_CcuChannelGetEntity_When_CcuChannelNotReady_Return_HCCL_E_UNAVAIL)
{
    HcommChannelDesc desc{};
    auto channel = std::make_shared<hcomm::CcuUrmaChannel>(nullptr, desc, COMM_ENGINE_RESERVED);
    ChannelHandle handle = RegisterFakeChannel(channel);
    HcclSetThreadDeviceId(0);

    HcommCcuChannelEntity channelEntity{};
    auto ret = hcomm::ChannelProcess::CcuChannelGetEntity(handle, &channelEntity);
    EXPECT_EQ(ret, HCCL_E_UNAVAIL);
    EXPECT_EQ(channelEntity.header.size, 0U);
}

// 正常链路应完成 entity 装配，且同线程两次查询复用同一个远端 buffer 数组地址。
TEST_F(TestChannelProcess, Ut_CcuChannelGetEntity_When_Normal_Expect_EntityAndTlsBufferReused)
{
    auto channel = std::make_shared<hcomm::CcuUrmaChannel>(nullptr, HcommChannelDesc{}, COMM_ENGINE_RESERVED);
    hcomm::CcuChannelInfo channelInfo{};
    channelInfo.channelId = 101U;
    channelInfo.dieId = 1U;
    static hcomm::UrmaEndpoint endpoint{EndpointDesc{}};
    channel->ccuEndpoint_ = &endpoint;
    channel->local_.socket = reinterpret_cast<Hccl::Socket*>(0x1);
    channel->memHandles_.push_back(reinterpret_cast<HcommMemHandle>(0x1));
    channel->isFirstPrintChannelInfo_ = false;
    channel->channelStatus_ = hcomm::ChannelStatus::SOCKET_OK;

    auto connection = std::make_unique<hcomm::CcuConnection>(
        CommAddr{}, CommAddr{}, channelInfo, std::vector<hcomm::CcuJetty*>{}, Hccl::UB_QOS_DEFAULT);
    connection->rmtCcuBufAddr_ = 0x10000U;
    connection->rmtCcuBufSize_ = 0x1000U;
    connection->rmtCcuBufTokenId_ = 10U;
    connection->rmtCcuBufTokenValue_ = 20U;
    auto impl = std::make_unique<hcomm::CcuTransport>(
        reinterpret_cast<Hccl::Socket*>(0x1), std::move(connection), hcomm::CcuTransport::CclBufferInfo{});
    impl->dieId_ = 1U;
    impl->userDevId_ = 0;
    impl->SetLocResStatus(hcomm::CcuTransport::CcuResStatus::RES_OK);
    impl->locRes_.ckes = {10U, 11U};
    impl->locRes_.xns = {20U, 21U};
    impl->rmtRes_.ckes = {30U, 31U};
    impl->rmtRes_.xns = {40U, 41U};
    impl->transStatus_ = hcomm::CcuTransport::TransStatus::READY;
    impl->rmtBufferVec_.push_back(
        std::make_unique<Hccl::RemoteUbRmaBuffer>(0x20000U, 0x2000U, 11U, 12U, HCCL_MEM_TYPE_DEVICE, "ccu_user"));
    channel->impl_ = std::move(impl);

    ChannelHandle handle = RegisterFakeChannel(channel);
    MOCKER(hrtGetDevice).stubs().will(invoke(+[](int32_t* deviceId) -> HcclResult {
        *deviceId = 0;
        return HCCL_SUCCESS;
    }));
    const hcomm::CcuVersion version = hcomm::CcuVersion::CCU_V2;
    MOCKER(hcomm::CcuDevMgrImp::GetCcuVersion)
        .stubs()
        .with(mockcpp::any(), outBound(version))
        .will(returnValue(HCCL_SUCCESS));

    HcommCcuChannelEntity firstEntity{};
    ASSERT_EQ(hcomm::ChannelProcess::CcuChannelGetEntity(handle, &firstEntity), HCCL_SUCCESS);
    ASSERT_EQ(firstEntity.remoteBufferNum, 1U);
    ASSERT_NE(firstEntity.remoteBuffers, nullptr);
    EXPECT_EQ(firstEntity.remoteBuffers[0].bufferInfo.rma.addr, 0x20000U);

    HcommCcuChannelEntity secondEntity{};
    ASSERT_EQ(hcomm::ChannelProcess::CcuChannelGetEntity(handle, &secondEntity), HCCL_SUCCESS);
    EXPECT_EQ(secondEntity.remoteBuffers, firstEntity.remoteBuffers);

    GlobalMockObject::verify();
    GlobalMockObject::reset();
}

// ChannelGetStatus channelList 空指针测试
TEST_F(TestChannelProcess, Ut_ChannelGetStatus_When_ChannelListNullptr_Return_HCCL_E_PTR)
{
    int32_t statusList[1] = {0};
    HcclResult ret = hcomm::ChannelProcess::ChannelGetStatus(nullptr, 1, statusList);
    EXPECT_EQ(ret, HCCL_E_PTR);
}

// ChannelGetStatus statusList 空指针测试
TEST_F(TestChannelProcess, Ut_ChannelGetStatus_When_StatusListNullptr_Return_HCCL_E_PTR)
{
    ChannelHandle channelList[1] = {0};
    HcclResult ret = hcomm::ChannelProcess::ChannelGetStatus(channelList, 1, nullptr);
    EXPECT_EQ(ret, HCCL_E_PTR);
}

// 全部通道 READY 返回 SUCCESS，并回写状态
TEST_F(TestChannelProcess, Ut_ChannelGetStatus_When_AllReady_Return_SUCCESS)
{
    auto channel = std::make_shared<FakeStatusChannel>(hcomm::ChannelStatus::READY);
    ChannelHandle handle = RegisterFakeChannel(channel);
    ChannelHandle channelList[1] = {handle};
    int32_t statusList[1] = {0};
    MOCKER(hrtGetDevice).stubs().will(returnValue(HCCL_SUCCESS));

    HcclResult ret = hcomm::ChannelProcess::ChannelGetStatus(channelList, 1, statusList);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(statusList[0], static_cast<int32_t>(hcomm::ChannelStatus::READY));
}

// 存在 FAILED 通道（全部到终态但非全 READY）返回 HCCL_E_NETWORK
TEST_F(TestChannelProcess, Ut_ChannelGetStatus_When_HasFailed_Return_HCCL_E_NETWORK)
{
    auto channel = std::make_shared<FakeStatusChannel>(hcomm::ChannelStatus::FAILED);
    ChannelHandle handle = RegisterFakeChannel(channel);
    ChannelHandle channelList[1] = {handle};
    int32_t statusList[1] = {0};
    MOCKER(hrtGetDevice).stubs().will(returnValue(HCCL_SUCCESS));

    HcclResult ret = hcomm::ChannelProcess::ChannelGetStatus(channelList, 1, statusList);
    EXPECT_EQ(ret, HCCL_E_NETWORK);
    EXPECT_EQ(statusList[0], static_cast<int32_t>(hcomm::ChannelStatus::FAILED));
}

// 存在 SOCKET_TIMEOUT 通道（全部到终态但非全 READY）返回 HCCL_E_NETWORK
TEST_F(TestChannelProcess, Ut_ChannelGetStatus_When_HasSocketTimeout_Return_HCCL_E_NETWORK)
{
    auto channel = std::make_shared<FakeStatusChannel>(hcomm::ChannelStatus::SOCKET_TIMEOUT);
    ChannelHandle handle = RegisterFakeChannel(channel);
    ChannelHandle channelList[1] = {handle};
    int32_t statusList[1] = {0};
    MOCKER(hrtGetDevice).stubs().will(returnValue(HCCL_SUCCESS));

    HcclResult ret = hcomm::ChannelProcess::ChannelGetStatus(channelList, 1, statusList);
    EXPECT_EQ(ret, HCCL_E_NETWORK);
    EXPECT_EQ(statusList[0], static_cast<int32_t>(hcomm::ChannelStatus::SOCKET_TIMEOUT));
}

// 存在未到终态通道（INIT）返回 HCCL_E_AGAIN
TEST_F(TestChannelProcess, Ut_ChannelGetStatus_When_HasNotReady_Return_HCCL_E_AGAIN)
{
    auto channel = std::make_shared<FakeStatusChannel>(hcomm::ChannelStatus::INIT);
    ChannelHandle handle = RegisterFakeChannel(channel);
    ChannelHandle channelList[1] = {handle};
    int32_t statusList[1] = {0};
    MOCKER(hrtGetDevice).stubs().will(returnValue(HCCL_SUCCESS));

    HcclResult ret = hcomm::ChannelProcess::ChannelGetStatus(channelList, 1, statusList);
    EXPECT_EQ(ret, HCCL_E_AGAIN);
}

// READY + FAILED 混合（全部到终态但非全 READY）返回 HCCL_E_NETWORK
TEST_F(TestChannelProcess, Ut_ChannelGetStatus_When_MixReadyAndFailed_Return_HCCL_E_NETWORK)
{
    auto chReady = std::make_shared<FakeStatusChannel>(hcomm::ChannelStatus::READY);
    auto chFailed = std::make_shared<FakeStatusChannel>(hcomm::ChannelStatus::FAILED);
    ChannelHandle hReady = RegisterFakeChannel(chReady);
    ChannelHandle hFailed = RegisterFakeChannel(chFailed);
    ChannelHandle channelList[2] = {hReady, hFailed};
    int32_t statusList[2] = {0, 0};
    MOCKER(hrtGetDevice).stubs().will(returnValue(HCCL_SUCCESS));

    HcclResult ret = hcomm::ChannelProcess::ChannelGetStatus(channelList, 2, statusList);
    EXPECT_EQ(ret, HCCL_E_NETWORK);
}

// READY + INIT 混合（存在未到终态通道）返回 HCCL_E_AGAIN
TEST_F(TestChannelProcess, Ut_ChannelGetStatus_When_MixReadyAndInit_Return_HCCL_E_AGAIN)
{
    auto chReady = std::make_shared<FakeStatusChannel>(hcomm::ChannelStatus::READY);
    auto chInit = std::make_shared<FakeStatusChannel>(hcomm::ChannelStatus::INIT);
    ChannelHandle hReady = RegisterFakeChannel(chReady);
    ChannelHandle hInit = RegisterFakeChannel(chInit);
    ChannelHandle channelList[2] = {hReady, hInit};
    int32_t statusList[2] = {0, 0};
    MOCKER(hrtGetDevice).stubs().will(returnValue(HCCL_SUCCESS));

    HcclResult ret = hcomm::ChannelProcess::ChannelGetStatus(channelList, 2, statusList);
    EXPECT_EQ(ret, HCCL_E_AGAIN);
}

// statusList 已预标记 FAILED 的通道被 continue 跳过，不再获取状态，但计入 failCount
TEST_F(TestChannelProcess, Ut_ChannelGetStatus_When_StatusListPreMarkedFailed_SkipGetStatus)
{
    auto chReady = std::make_shared<FakeStatusChannel>(hcomm::ChannelStatus::READY);
    auto chFailed = std::make_shared<FakeStatusChannel>(hcomm::ChannelStatus::FAILED);
    ChannelHandle hReady = RegisterFakeChannel(chReady);
    ChannelHandle hFailed = RegisterFakeChannel(chFailed);
    ChannelHandle channelList[2] = {hReady, hFailed};
    // 第二个通道预标记为 FAILED，触发 continue 分支，不再调用其 GetStatus
    int32_t statusList[2] = {0, static_cast<int32_t>(hcomm::ChannelStatus::FAILED)};
    MOCKER(hrtGetDevice).stubs().will(returnValue(HCCL_SUCCESS));

    HcclResult ret = hcomm::ChannelProcess::ChannelGetStatus(channelList, 2, statusList);
    // 被跳过的通道计入 failCount，故 readyCount(1)+failCount(1)=2 == listNum，且非全 READY，返回 HCCL_E_NETWORK
    EXPECT_EQ(ret, HCCL_E_NETWORK);
    // 被跳过通道的状态保持预标记值不变
    EXPECT_EQ(statusList[1], static_cast<int32_t>(hcomm::ChannelStatus::FAILED));
    // 第一个通道状态被刷新为 READY
    EXPECT_EQ(statusList[0], static_cast<int32_t>(hcomm::ChannelStatus::READY));
}

// handle 未注册时 WithChannelByHandleLocked 返回 HCCL_E_NOT_FOUND
TEST_F(TestChannelProcess, Ut_ChannelGetStatus_When_HandleNotFound_Return_HCCL_E_NOT_FOUND)
{
    ChannelHandle channelList[1] = {static_cast<ChannelHandle>(0xDEADBEEFULL)};
    int32_t statusList[1] = {0};
    MOCKER(hrtGetDevice).stubs().will(returnValue(HCCL_SUCCESS));

    HcclResult ret = hcomm::ChannelProcess::ChannelGetStatus(channelList, 1, statusList);
    EXPECT_EQ(ret, HCCL_E_NOT_FOUND);
}

TEST_F(TestChannelProcess, Ut_ChannelGetStatus_When_RmtUnavail_Return_HCCL_E_UNAVAIL)
{
    auto channel = std::make_shared<FakeStatusChannel>(hcomm::ChannelStatus::RES_RMT_UNAVAIL);
    ChannelHandle handle = RegisterFakeChannel(channel);
    ChannelHandle channelList[1] = {handle};
    int32_t statusList[1] = {0};
    MOCKER(hrtGetDevice).stubs().will(returnValue(HCCL_SUCCESS));

    HcclResult ret = hcomm::ChannelProcess::ChannelGetStatus(channelList, 1, statusList);
    EXPECT_EQ(ret, HCCL_E_UNAVAIL);
    EXPECT_EQ(statusList[0], static_cast<int32_t>(hcomm::ChannelStatus::RES_RMT_UNAVAIL));
}

TEST_F(TestChannelProcess, Ut_ChannelGetStatus_When_LocUnavail_Return_HCCL_E_UNAVAIL)
{
    auto channel = std::make_shared<FakeStatusChannel>(hcomm::ChannelStatus::RES_LOC_UNAVAIL);
    ChannelHandle handle = RegisterFakeChannel(channel);
    ChannelHandle channelList[1] = {handle};
    int32_t statusList[1] = {0};
    MOCKER(hrtGetDevice).stubs().will(returnValue(HCCL_SUCCESS));

    HcclResult ret = hcomm::ChannelProcess::ChannelGetStatus(channelList, 1, statusList);
    EXPECT_EQ(ret, HCCL_E_UNAVAIL);
    EXPECT_EQ(statusList[0], static_cast<int32_t>(hcomm::ChannelStatus::RES_LOC_UNAVAIL));
}

// TC-CP-013: 混合终态(READY + FAILED + RES_LOC_UNAVAIL), 存在网络类失败时优先返回 NETWORK
TEST_F(TestChannelProcess, Ut_ChannelGetStatus_When_MixUnavailAndFailed_Expect_NETWORK)
{
    auto chReady = std::make_shared<FakeStatusChannel>(hcomm::ChannelStatus::READY);
    auto chFailed = std::make_shared<FakeStatusChannel>(hcomm::ChannelStatus::FAILED);
    auto chLocUnavail = std::make_shared<FakeStatusChannel>(hcomm::ChannelStatus::RES_LOC_UNAVAIL);
    ChannelHandle hReady = RegisterFakeChannel(chReady);
    ChannelHandle hFailed = RegisterFakeChannel(chFailed);
    ChannelHandle hLocUnavail = RegisterFakeChannel(chLocUnavail);
    ChannelHandle channelList[3] = {hReady, hFailed, hLocUnavail};
    int32_t statusList[3] = {0, 0, 0};
    MOCKER(hrtGetDevice).stubs().will(returnValue(HCCL_SUCCESS));

    HcclResult ret = hcomm::ChannelProcess::ChannelGetStatus(channelList, 3, statusList);
    // 设计约定: 资源不足仅在整批无其他失败时返回 UNAVAIL, 混有网络类失败时优先返回 NETWORK
    EXPECT_EQ(ret, HCCL_E_NETWORK);
    EXPECT_EQ(statusList[0], static_cast<int32_t>(hcomm::ChannelStatus::READY));
    EXPECT_EQ(statusList[1], static_cast<int32_t>(hcomm::ChannelStatus::FAILED));
    EXPECT_EQ(statusList[2], static_cast<int32_t>(hcomm::ChannelStatus::RES_LOC_UNAVAIL));
}

// TC-CP-013b: 混合终态(READY + SOCKET_TIMEOUT + RES_LOC_UNAVAIL), 存在超时类失败时优先返回 NETWORK
TEST_F(TestChannelProcess, Ut_ChannelGetStatus_When_MixTimeoutAndUnavail_Expect_NETWORK)
{
    auto chReady = std::make_shared<FakeStatusChannel>(hcomm::ChannelStatus::READY);
    auto chTimeout = std::make_shared<FakeStatusChannel>(hcomm::ChannelStatus::SOCKET_TIMEOUT);
    auto chLocUnavail = std::make_shared<FakeStatusChannel>(hcomm::ChannelStatus::RES_LOC_UNAVAIL);
    ChannelHandle hReady = RegisterFakeChannel(chReady);
    ChannelHandle hTimeout = RegisterFakeChannel(chTimeout);
    ChannelHandle hLocUnavail = RegisterFakeChannel(chLocUnavail);
    ChannelHandle channelList[3] = {hReady, hTimeout, hLocUnavail};
    int32_t statusList[3] = {0, 0, 0};
    MOCKER(hrtGetDevice).stubs().will(returnValue(HCCL_SUCCESS));

    HcclResult ret = hcomm::ChannelProcess::ChannelGetStatus(channelList, 3, statusList);
    EXPECT_EQ(ret, HCCL_E_NETWORK);
}

// statusList 已预标记 RES_* 的通道被 continue 跳过, 计入 failCount 且整批无网络类失败时返回 UNAVAIL
TEST_F(TestChannelProcess, Ut_ChannelGetStatus_When_StatusPreMarkedResUnavail_SkipGetStatus)
{
    auto chReady = std::make_shared<FakeStatusChannel>(hcomm::ChannelStatus::READY);
    auto chUnavail = std::make_shared<FakeStatusChannel>(hcomm::ChannelStatus::RES_RMT_UNAVAIL);
    ChannelHandle hReady = RegisterFakeChannel(chReady);
    ChannelHandle hUnavail = RegisterFakeChannel(chUnavail);
    ChannelHandle channelList[2] = {hReady, hUnavail};
    int32_t statusList[2] = {0, static_cast<int32_t>(hcomm::ChannelStatus::RES_RMT_UNAVAIL)};
    MOCKER(hrtGetDevice).stubs().will(returnValue(HCCL_SUCCESS));

    HcclResult ret = hcomm::ChannelProcess::ChannelGetStatus(channelList, 2, statusList);
    EXPECT_EQ(ret, HCCL_E_UNAVAIL);
    // 被跳过通道的状态保持预标记值不变
    EXPECT_EQ(statusList[1], static_cast<int32_t>(hcomm::ChannelStatus::RES_RMT_UNAVAIL));
}

// 资源不足终态与仍在连接的通道并存时, 先返回 E_AGAIN, 不提前报 UNAVAIL
TEST_F(TestChannelProcess, Ut_ChannelGetStatus_When_ResUnavailAndConnecting_Expect_AGAIN)
{
    auto chReady = std::make_shared<FakeStatusChannel>(hcomm::ChannelStatus::READY);
    auto chUnavail = std::make_shared<FakeStatusChannel>(hcomm::ChannelStatus::RES_LOC_UNAVAIL);
    auto chInit = std::make_shared<FakeStatusChannel>(hcomm::ChannelStatus::INIT);
    ChannelHandle hReady = RegisterFakeChannel(chReady);
    ChannelHandle hUnavail = RegisterFakeChannel(chUnavail);
    ChannelHandle hInit = RegisterFakeChannel(chInit);
    ChannelHandle channelList[3] = {hReady, hUnavail, hInit};
    int32_t statusList[3] = {0, 0, 0};
    MOCKER(hrtGetDevice).stubs().will(returnValue(HCCL_SUCCESS));

    HcclResult ret = hcomm::ChannelProcess::ChannelGetStatus(channelList, 3, statusList);
    EXPECT_EQ(ret, HCCL_E_AGAIN);
}

// TC-CP-014: ConvertToLinkStatus 终态映射契约, 资源不足状态映射到对应 link status 码
TEST_F(TestChannelProcess, Ut_ConvertToLinkStatus_When_ResUnavail_Expect_CorrectMapping)
{
    std::vector<hcomm::ChannelStatus> internalStatus = {
        hcomm::ChannelStatus::RES_LOC_UNAVAIL, hcomm::ChannelStatus::RES_RMT_UNAVAIL, hcomm::ChannelStatus::READY,
        hcomm::ChannelStatus::FAILED,          hcomm::ChannelStatus::SOCKET_TIMEOUT,
    };
    std::vector<int32_t> linkStatusList(internalStatus.size(), -1);
    hcomm::ConvertToLinkStatus(internalStatus, linkStatusList);

    EXPECT_EQ(linkStatusList[0], hcomm::HCOMM_CHANNEL_STATUS_RES_LOC_UNAVAIL);
    EXPECT_EQ(linkStatusList[1], hcomm::HCOMM_CHANNEL_STATUS_RES_RMT_UNAVAIL);
    // 回归既有映射, 确保新增资源不足分支不破坏默认行为
    EXPECT_EQ(linkStatusList[2], hcomm::HCOMM_CHANNEL_STATUS_READY);
    EXPECT_EQ(linkStatusList[3], hcomm::HCOMM_CHANNEL_STATUS_FAILED);
    EXPECT_EQ(linkStatusList[4], hcomm::HCOMM_CHANNEL_STATUS_TIMEOUT);
    // 显式校验资源不足码值, 锁定 STC V2.0 契约
    EXPECT_EQ(hcomm::HCOMM_CHANNEL_STATUS_RES_LOC_UNAVAIL, 4);
    EXPECT_EQ(hcomm::HCOMM_CHANNEL_STATUS_RES_RMT_UNAVAIL, 5);
}

// ==================== ChannelGetMemUpdatePack：取通道当刻的待下发条目 ======
namespace {
// pack 内容可在两轮之间变化，用于验证两轮取包协议不是原子的
class FakePackChannel : public FakeChannelForProcess {
public:
    explicit FakePackChannel(std::vector<char> pack)
        : FakeChannelForProcess(hcomm::HcommChannelKind::AICPU_TS_URMA),
          pack_(std::move(pack))
    {}

    std::vector<char> GetMemUpdatePack() override
    {
        callCnt_++;
        if (growOnSecondCall_ && callCnt_ >= 2) {
            return std::vector<char>(pack_.size() + 1, 0x5A);
        }
        return pack_;
    }

    void SetGrowOnSecondCall(bool grow) { growOnSecondCall_ = grow; }

    uint32_t callCnt_{0};

private:
    std::vector<char> pack_;
    bool growOnSecondCall_{false};
};
} // namespace

TEST_F(TestChannelProcess, Ut_ChannelGetMemUpdatePack_When_PackSizeNull_Return_E_PTR)
{
    EXPECT_EQ(hcomm::ChannelProcess::ChannelGetMemUpdatePack(0, nullptr, nullptr), HCCL_E_PTR);
}

TEST_F(TestChannelProcess, Ut_ChannelGetMemUpdatePack_When_HandleNotInD2HMap_Return_E_NOT_FOUND)
{
    uint32_t packSize = 0;
    MOCKER(hrtGetDevice).stubs().will(returnValue(HCCL_SUCCESS));

    EXPECT_EQ(hcomm::ChannelProcess::ChannelGetMemUpdatePack(0x1234, nullptr, &packSize), HCCL_E_NOT_FOUND);
}

TEST_F(TestChannelProcess, Ut_ChannelGetMemUpdatePack_When_ChannelMapMiss_Return_E_INTERNAL)
{
    ChannelHandle hostHandle = 0x1234;
    hcomm::DeviceChannelKey key{0, hostHandle};
    ChannelRegistry().ChannelD2HMap()[key] = 0x5678;
    uint32_t packSize = 0;
    MOCKER(hrtGetDevice).stubs().will(returnValue(HCCL_SUCCESS));

    EXPECT_EQ(hcomm::ChannelProcess::ChannelGetMemUpdatePack(hostHandle, nullptr, &packSize), HCCL_E_INTERNAL);
}

TEST_F(TestChannelProcess, Ut_ChannelGetMemUpdatePack_When_ChannelSlotNull_Return_E_INTERNAL)
{
    ChannelHandle hostHandle = 0x1234;
    hcomm::DeviceChannelKey key{0, hostHandle};
    ChannelRegistry().ChannelD2HMap()[key] = 0x5678;
    ChannelRegistry().ChannelMap()[0x5678] = nullptr;
    uint32_t packSize = 0;
    MOCKER(hrtGetDevice).stubs().will(returnValue(HCCL_SUCCESS));

    EXPECT_EQ(hcomm::ChannelProcess::ChannelGetMemUpdatePack(hostHandle, nullptr, &packSize), HCCL_E_INTERNAL);
}

TEST_F(TestChannelProcess, Ut_ChannelGetMemUpdatePack_When_DeviceEntityNotReady_Expect_SizeZeroAndNoPackQuery)
{
    auto channel = std::make_shared<FakePackChannel>(std::vector<char>(60, 0x11));
    ChannelHandle handle = RegisterFakeChannel(channel);
    uint32_t packSize = 0;
    MOCKER(hrtGetDevice).stubs().will(returnValue(HCCL_SUCCESS));

    // 未就绪直接短路，通道的取包虚槽一次都不调
    EXPECT_EQ(hcomm::ChannelProcess::ChannelGetMemUpdatePack(handle, nullptr, &packSize), HCCL_SUCCESS);
    EXPECT_EQ(packSize, 0U);
    EXPECT_EQ(channel->callCnt_, 0U);
}

TEST_F(TestChannelProcess, Ut_ChannelGetMemUpdatePack_When_BaseChannelPackEmpty_Expect_SizeZero)
{
    auto channel = std::make_shared<FakeChannelForProcess>(hcomm::HcommChannelKind::AICPU_TS_URMA);
    channel->GetChannelEntity()->SetDeviceEntityReady();
    ChannelHandle handle = RegisterFakeChannel(channel);
    uint32_t packSize = 0;
    MOCKER(hrtGetDevice).stubs().will(returnValue(HCCL_SUCCESS));

    // 基类默认实现回空表，未覆写的通道按「无条目」处理
    EXPECT_EQ(hcomm::ChannelProcess::ChannelGetMemUpdatePack(handle, nullptr, &packSize), HCCL_SUCCESS);
    EXPECT_EQ(packSize, 0U);
}

TEST_F(TestChannelProcess, Ut_ChannelGetMemUpdatePack_When_HostPackNull_Expect_RequiredSize)
{
    // 4 字节包头 + 2 条 28 字节条目
    std::vector<char> pack(60, 0x11);
    auto channel = std::make_shared<FakePackChannel>(pack);
    channel->GetChannelEntity()->SetDeviceEntityReady();
    ChannelHandle handle = RegisterFakeChannel(channel);
    uint32_t packSize = 0;
    MOCKER(hrtGetDevice).stubs().will(returnValue(HCCL_SUCCESS));

    EXPECT_EQ(hcomm::ChannelProcess::ChannelGetMemUpdatePack(handle, nullptr, &packSize), HCCL_SUCCESS);
    EXPECT_EQ(packSize, pack.size());
}

TEST_F(TestChannelProcess, Ut_ChannelGetMemUpdatePack_When_CapacitySmaller_Return_E_PARA)
{
    std::vector<char> pack(60, 0x11);
    auto channel = std::make_shared<FakePackChannel>(pack);
    channel->GetChannelEntity()->SetDeviceEntityReady();
    ChannelHandle handle = RegisterFakeChannel(channel);
    char buffer[128] = {0};
    uint32_t packSize = static_cast<uint32_t>(pack.size() - 1);
    MOCKER(hrtGetDevice).stubs().will(returnValue(HCCL_SUCCESS));

    EXPECT_EQ(hcomm::ChannelProcess::ChannelGetMemUpdatePack(handle, buffer, &packSize), HCCL_E_PARA);
}

TEST_F(TestChannelProcess, Ut_ChannelGetMemUpdatePack_When_CapacityEnough_Expect_CopyBytesAndKeepTail)
{
    std::vector<char> pack(60, 0x11);
    auto channel = std::make_shared<FakePackChannel>(pack);
    channel->GetChannelEntity()->SetDeviceEntityReady();
    ChannelHandle handle = RegisterFakeChannel(channel);
    char buffer[128];
    const size_t bufferSize = sizeof(buffer);
    for (size_t i = 0; i < bufferSize; ++i) {
        buffer[i] = 0x7F;
    }
    uint32_t packSize = static_cast<uint32_t>(bufferSize);
    MOCKER(hrtGetDevice).stubs().will(returnValue(HCCL_SUCCESS));

    EXPECT_EQ(hcomm::ChannelProcess::ChannelGetMemUpdatePack(handle, buffer, &packSize), HCCL_SUCCESS);
    EXPECT_EQ(packSize, pack.size());
    EXPECT_EQ(memcmp(buffer, pack.data(), pack.size()), 0);
    // 容量按调用方给的算，回写的长度之外不碰
    EXPECT_EQ(static_cast<unsigned char>(buffer[pack.size()]), 0x7F);
    EXPECT_EQ(static_cast<unsigned char>(buffer[bufferSize - 1]), 0x7F);
}

TEST_F(TestChannelProcess, Ut_ChannelGetMemUpdatePack_When_PackGrowsBetweenRounds_Return_E_PARA)
{
    auto channel = std::make_shared<FakePackChannel>(std::vector<char>(60, 0x11));
    channel->GetChannelEntity()->SetDeviceEntityReady();
    channel->SetGrowOnSecondCall(true);
    ChannelHandle handle = RegisterFakeChannel(channel);
    char buffer[128] = {0};
    MOCKER(hrtGetDevice).stubs().will(returnValue(HCCL_SUCCESS));

    uint32_t packSize = 0;
    ASSERT_EQ(hcomm::ChannelProcess::ChannelGetMemUpdatePack(handle, nullptr, &packSize), HCCL_SUCCESS);
    ASSERT_EQ(packSize, 60U);

    // 两轮之间包变大：按第一轮问到的长度拷贝会被拒
    packSize = 60;
    EXPECT_EQ(hcomm::ChannelProcess::ChannelGetMemUpdatePack(handle, buffer, &packSize), HCCL_E_PARA);
}

// ChannelGetDesc: channelDesc 空指针返回 E_PTR
TEST_F(TestChannelProcess, Ut_ChannelGetDesc_When_DescNullptr_Return_HCCL_E_PTR)
{
    HcclResult ret = hcomm::ChannelProcess::ChannelGetDesc((ChannelHandle)0x1, nullptr);
    EXPECT_EQ(ret, HCCL_E_PTR);
}

// ChannelGetDesc: handle 未注册时返回错误
TEST_F(TestChannelProcess, Ut_ChannelGetDesc_When_HandleNotFound_Return_Error)
{
    MOCKER(hrtGetDevice).stubs().will(returnValue(HCCL_SUCCESS));
    HcommChannelDesc desc{};
    HcclResult ret = hcomm::ChannelProcess::ChannelGetDesc((ChannelHandle)0x1234, &desc);
    EXPECT_EQ(ret, HCCL_E_NOT_FOUND);
}

// ChannelGetDesc: 正常返回 channel 内保存的 desc
TEST_F(TestChannelProcess, Ut_ChannelGetDesc_When_Normal_Return_ChannelDesc)
{
    auto channel = std::make_shared<FakeStatusChannel>(hcomm::ChannelStatus::READY);
    HcommChannelDesc expectDesc{};
    expectDesc.role = HCOMM_SOCKET_ROLE_SERVER;
    expectDesc.socket = reinterpret_cast<HcommSocket>(0xABCD);
    channel->SetChannelDesc(expectDesc);
    ChannelHandle handle = RegisterFakeChannel(channel);
    MOCKER(hrtGetDevice).stubs().will(returnValue(HCCL_SUCCESS));

    HcommChannelDesc desc{};
    HcclResult ret = hcomm::ChannelProcess::ChannelGetDesc(handle, &desc);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(desc.role, HCOMM_SOCKET_ROLE_SERVER);
    EXPECT_EQ(desc.socket, reinterpret_cast<HcommSocket>(0xABCD));
}

TEST_F(TestChannelProcess, Ut_PreAllocSqContexts_When_ChannelKindNotInWhitelist_Expect_SkipAndSuccess)
{
    auto channel = std::make_shared<FakeChannelForProcess>(hcomm::HcommChannelKind::AICPU_TS_PCIE);
    channel->SetEnsureSqContextDevAddrResult(HCCL_E_INTERNAL);
    ChannelHandle handle = RegisterFakeChannel(channel);
    MOCKER(hrtGetDevice).stubs().will(returnValue(HCCL_SUCCESS));

    EXPECT_EQ(hcomm::ChannelProcess::PreAllocSqContexts(handle), HCCL_SUCCESS);
    EXPECT_EQ(channel->GetEnsureCallCount(), 0U);
}

TEST_F(TestChannelProcess, Ut_PreAllocSqContexts_When_DeviceEntityReady_Expect_SkipAndSuccess)
{
    auto channel = std::make_shared<FakeChannelForProcess>(hcomm::HcommChannelKind::AICPU_TS_URMA);
    channel->SetDeviceEntityReady();
    ASSERT_TRUE(channel->IsDeviceEntityReady());
    channel->SetEnsureSqContextDevAddrResult(HCCL_E_INTERNAL);
    ChannelHandle handle = RegisterFakeChannel(channel);
    MOCKER(hrtGetDevice).stubs().will(returnValue(HCCL_SUCCESS));

    EXPECT_EQ(hcomm::ChannelProcess::PreAllocSqContexts(handle), HCCL_SUCCESS);
    EXPECT_EQ(channel->GetEnsureCallCount(), 0U);
}

TEST_F(TestChannelProcess, Ut_PreAllocSqContexts_When_UrmaEntityNotReady_Expect_EnsureCalledAndRetPropagated)
{
    auto channel = std::make_shared<FakeChannelForProcess>(hcomm::HcommChannelKind::AICPU_TS_URMA);
    ASSERT_FALSE(channel->IsDeviceEntityReady());
    channel->SetEnsureSqContextDevAddrResult(HCCL_E_MEMORY);
    ChannelHandle handle = RegisterFakeChannel(channel);
    MOCKER(hrtGetDevice).stubs().will(returnValue(HCCL_SUCCESS));

    EXPECT_EQ(hcomm::ChannelProcess::PreAllocSqContexts(handle), HCCL_E_MEMORY);
    EXPECT_EQ(channel->GetEnsureCallCount(), 1U);
}

TEST_F(TestChannelProcess, Ut_PreAllocSqContexts_When_ChannelRemovedDuringCall_Expect_ObjectStillAlive)
{
    auto channel = std::make_shared<FakeChannelForProcess>(hcomm::HcommChannelKind::AICPU_TS_URMA);
    ChannelHandle handle = RegisterFakeChannel(channel);
    std::weak_ptr<hcomm::Channel> observed = channel;
    bool aliveInsideEnsure = false;
    channel->SetOnEnsure([&aliveInsideEnsure, &observed, handle]() {
        {
            std::lock_guard<std::mutex> lock(ChannelRegistry().ChannelMapMtx());
            ChannelRegistry().ChannelMap().erase(handle);
        }
        aliveInsideEnsure = !observed.expired();
    });
    channel.reset();
    MOCKER(hrtGetDevice).stubs().will(returnValue(HCCL_SUCCESS));

    EXPECT_EQ(hcomm::ChannelProcess::PreAllocSqContexts(handle), HCCL_SUCCESS);
    EXPECT_TRUE(aliveInsideEnsure);
}

TEST_F(TestChannelProcess, Ut_PreAllocSqContexts_When_HandleNotFound_Expect_NotFound)
{
    MOCKER(hrtGetDevice).stubs().will(returnValue(HCCL_SUCCESS));
    ChannelHandle unknown = static_cast<ChannelHandle>(0x7A7A);
    EXPECT_EQ(hcomm::ChannelProcess::PreAllocSqContexts(unknown), HCCL_E_NOT_FOUND);
}

TEST_F(TestChannelProcess, Ut_CcuChannelGetRmtMemToken_When_NotCcuChannel_Expect_OuterFuncNameLog)
{
    auto channel = std::make_shared<FakeChannelForProcess>(hcomm::HcommChannelKind::AICPU_TS_URMA);
    ChannelHandle handle = RegisterFakeChannel(channel);
    MOCKER(hrtGetDevice).stubs().will(returnValue(HCCL_SUCCESS));

    uint64_t tokenInfo = 0;
    testing::internal::CaptureStdout();
    HcclResult ret = hcomm::ChannelProcess::CcuChannelGetRmtMemToken(handle, 0x1000, tokenInfo);
    std::string output = testing::internal::GetCapturedStdout();

    EXPECT_EQ(ret, HCCL_E_PTR);
    EXPECT_NE(output.find("[CcuChannelGetRmtMemToken]errNo["), std::string::npos);
    EXPECT_EQ(output.find("operator()"), std::string::npos);
}

namespace {
class FakeBuildChannelEntity : public hcomm::IChannelEntity {
public:
    HcclResult ret{HCCL_E_INTERNAL};
    void* outPtr{nullptr};

    HcclResult BuildChannelEntityToDevice(void** devChannelPtr) override
    {
        *devChannelPtr = outPtr;
        return ret;
    }
};

class FakeBuildAivUrmaChannel : public hcomm::AivUrmaChannel {
public:
    FakeBuildAivUrmaChannel() : hcomm::AivUrmaChannel(nullptr, HcommChannelDesc{}, COMM_ENGINE_AIV) {}

    hcomm::IChannelEntity* GetChannelEntity() override { return &fakeEntity_; }

    FakeBuildChannelEntity fakeEntity_;
};
} // namespace

TEST_F(TestChannelProcess, Ut_ChannelBuildDeviceEntity_When_AivUrmaBuildFailOrNull_Expect_OuterFuncNameLog)
{
    auto aivUrma = std::make_shared<FakeBuildAivUrmaChannel>();
    ChannelHandle handle = RegisterFakeChannel(aivUrma);
    MOCKER(hrtGetDevice).stubs().will(returnValue(HCCL_SUCCESS));

    uint64_t devChannelEntity = 0;
    aivUrma->fakeEntity_.ret = HCCL_E_INTERNAL;
    aivUrma->fakeEntity_.outPtr = nullptr;

    testing::internal::CaptureStdout();
    HcclResult failRet = hcomm::ChannelProcess::ChannelBuildDeviceEntity(handle, &devChannelEntity);
    std::string failOut = testing::internal::GetCapturedStdout();
    EXPECT_EQ(failRet, HCCL_E_INTERNAL);
    EXPECT_NE(failOut.find("[ChannelBuildDeviceEntity]call trace: hcclRet ->"), std::string::npos);
    EXPECT_EQ(failOut.find("operator()"), std::string::npos);

    aivUrma->fakeEntity_.ret = HCCL_SUCCESS;
    aivUrma->fakeEntity_.outPtr = nullptr;

    testing::internal::CaptureStdout();
    HcclResult nullRet = hcomm::ChannelProcess::ChannelBuildDeviceEntity(handle, &devChannelEntity);
    std::string nullOut = testing::internal::GetCapturedStdout();
    EXPECT_EQ(nullRet, HCCL_E_PTR);
    EXPECT_NE(nullOut.find("[ChannelBuildDeviceEntity]errNo["), std::string::npos);
    EXPECT_EQ(nullOut.find("operator()"), std::string::npos);
}
