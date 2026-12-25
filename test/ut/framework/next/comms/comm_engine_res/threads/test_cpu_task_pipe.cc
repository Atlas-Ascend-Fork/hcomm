/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// 新方案控制面的用例：SQ/CQ 布局契约、任务管道的进出与两重退出、队列模式与旧方案的互斥、
// CQ 描述登记与地址投递 kernel、以及 device 侧 CQ 轮询的读表/上报链
#include <atomic>
#include <chrono>
#include <cstring>
#include <functional>
#include <thread>
#include <vector>
#include "../../../hccl_api_base_test.h"
#include "cpu_thread.h"
#include "dfx/res_pub.h"
#include "securec.h"
#include "dpu_sync_layout.h"
#include "cpu_device_sq_submitter.h"
#include "cpu_task_pipe.h"
#include "cpu_abort_flag.h"
#include "flush_manager.h"
#include "cpu_device_queue_namecard_restore_kernel.h"
#include "cpu_device_thread.h"
#include "cpu_device_thread_registry.h"
#include "dpu_task_exception_lite.h"
#include "common/device/aicpu_indop_env_pub.h"
#include "coll_comm_aicpu.h"
#include "hcclCommDfxLite.h"
#include "hcclCommTaskExceptionLite.h"
#include "orion_adapter_rts.h"
#include "orion_adapter_hal.h"
#include "driver/ascend_hal.h"
#include "cpu_thread_test_mock_deps.h"
#include "thread_entity_test_utils.h"

using namespace hccl;
// Hrt* 系列在 namespace Hccl（extern "C" 链接），用目标 using 声明引入，
// 避免 `using namespace Hccl;` 与 hccl 命名空间产生重名二义
using Hccl::HrtGetDevicePhyIdByUserDevId;
using Hccl::HrtHalGetDeviceInfo;
using Hccl::HrtHalHostRegister;
using Hccl::HrtHalHostUnregister;
using Hccl::HrtResetXpuDevice;
using Hccl::HrtSetXpuDevice;

namespace {
constexpr uint8_t EXIT_SIGNAL = 3; // 旧方案 TaskService 通道的退出回执（DEVICE_SIGNAL_THIRD）

// 上游 DPU 用例仅需要固定测试容量，非资源上限。
constexpr uint32_t NOTIFY_TEST_NUM = 256U;

// 当前用例的链路档位：SetUp 按 GetParam() 写入，FakeDputag 默认取它，UB / PCIE 各跑一遍
inline const DpuTagLayoutSpec* g_activeLayout = &DPU_TAG_LAYOUT_UB;
const DpuTagLayoutSpec& ActiveLayout() { return *g_activeLayout; }

// 当前档位对应的连接类型：驱动 InitQueueShmem 的布局选择分支
int64_t ActiveConnectType()
{
    return (&ActiveLayout() == &DPU_TAG_LAYOUT_UB) ? HOST_DEVICE_CONNECT_TYPE_UB : HOST_DEVICE_CONNECT_TYPE_PCIE;
}

// 与真实 DPUTAG 同形的假缓冲：按 DpuTagLayoutSpec 切分半区与偏移，CQ 半区不得越出 tagBytes
static_assert(
    DPU_TAG_LAYOUT_UB.cqHalfBytes <= DPU_TAG_LAYOUT_UB.tagBytes - DPU_TAG_LAYOUT_UB.sqHalfBytes,
    "UB 档 CQ 半区超出 FakeDputag 缓冲");
static_assert(
    DPU_TAG_LAYOUT_PCIE.cqHalfBytes <= DPU_TAG_LAYOUT_PCIE.tagBytes - DPU_TAG_LAYOUT_PCIE.sqHalfBytes,
    "PCIE 档 CQ 半区超出 FakeDputag 缓冲");

class FakeDputag {
public:
    explicit FakeDputag(const DpuTagLayoutSpec& spec = ActiveLayout())
        : buf_(spec.tagBytes, 0xAA) // 全填垃圾：Init 若不清零，用例就会看到 0xAA
    {
        const uint64_t sqHalf = reinterpret_cast<uint64_t>(buf_.data());
        const uint64_t cqHalf = sqHalf + spec.sqHalfBytes;
        layout_.sqMeta = sqHalf + DPU_SQ_META_OFF;
        layout_.sqElem = sqHalf + DPU_SQ_ELEM_OFF;
        layout_.cqMeta = cqHalf + DPU_CQ_META_OFF;
        layout_.cqElem = cqHalf + DPU_CQ_ELEM_OFF;
        layout_.sqDepth = spec.sqDepth;
        layout_.cqDepth = DPU_CQ_DEPTH;
        layout_.elemSize = DPU_SQE_SIZE;
    }

    const DpuSyncLayout& Layout() const { return layout_; }

    // host视角（本轮 kernel 与host同址）的 CQ 描述，供守护用例喂 PollOneComm
    QueueDescriptor CqDesc() const
    {
        QueueDescriptor desc{};
        desc.base = layout_.cqElem;
        desc.depth = layout_.cqDepth;
        desc.elemSize = DPU_CQE_SIZE;
        desc.piAddr = layout_.cqMeta + offsetof(DpuCqMeta, pi);
        desc.ciAddr = layout_.cqMeta + offsetof(DpuCqMeta, ci);
        return desc;
    }

    // host视角的 SQ 描述，与 cpu_thread.cc 的 GetDevSyncLayout 同形
    QueueDescriptor SqDesc() const
    {
        QueueDescriptor desc{};
        desc.base = layout_.sqElem;
        desc.depth = layout_.sqDepth;
        desc.elemSize = DPU_SQE_SIZE;
        desc.piAddr = layout_.sqMeta + offsetof(DpuSqMeta, pi);
        desc.ciAddr = layout_.sqMeta + offsetof(DpuSqMeta, ci);
        return desc;
    }

    DpuSqe PeekSqElem(uint32_t slot) const
    {
        DpuSqe sqe{};
        EXPECT_EQ(
            EOK, memcpy_s(
                     &sqe, sizeof(sqe), reinterpret_cast<const void*>(layout_.sqElem + slot * layout_.elemSize),
                     sizeof(sqe)));
        return sqe;
    }

    void PokeSqElem(uint32_t slot, const DpuSqe& sqe)
    {
        ASSERT_EQ(
            EOK,
            memcpy_s(
                reinterpret_cast<void*>(layout_.sqElem + slot * layout_.elemSize), sizeof(sqe), &sqe, sizeof(sqe)));
    }

    void PokeSqPi(uint32_t pi) { ASSERT_EQ(EOK, memcpy_s(&pipeSqMeta()->pi, sizeof(pi), &pi, sizeof(pi))); }

    void PokeSqCi(uint32_t ci) { ASSERT_EQ(EOK, memcpy_s(&pipeSqMeta()->ci, sizeof(ci), &ci, sizeof(ci))); }

    void PokeCq(uint32_t pi, uint32_t ci)
    {
        ASSERT_EQ(EOK, memcpy_s(&pipeCqMeta()->pi, sizeof(pi), &pi, sizeof(pi)));
        ASSERT_EQ(EOK, memcpy_s(&pipeCqMeta()->ci, sizeof(ci), &ci, sizeof(ci)));
    }

    uint32_t PeekCqPi() const
    {
        uint32_t pi = 0;
        EXPECT_EQ(EOK, memcpy_s(&pi, sizeof(pi), &pipeCqMeta()->pi, sizeof(pi)));
        return pi;
    }

    void PokeCqElem(uint32_t slot, const DpuCqe& cqe)
    {
        ASSERT_EQ(
            EOK,
            memcpy_s(
                reinterpret_cast<void*>(layout_.cqElem + slot * layout_.elemSize), sizeof(cqe), &cqe, sizeof(cqe)));
    }

    DpuCqe PeekCqElem(uint32_t slot) const
    {
        DpuCqe cqe{};
        EXPECT_EQ(
            EOK, memcpy_s(
                     &cqe, sizeof(cqe), reinterpret_cast<const void*>(layout_.cqElem + slot * layout_.elemSize),
                     sizeof(cqe)));
        return cqe;
    }

    DpuSqMeta* pipeSqMeta() const { return reinterpret_cast<DpuSqMeta*>(layout_.sqMeta); }
    DpuCqMeta* pipeCqMeta() const { return reinterpret_cast<DpuCqMeta*>(layout_.cqMeta); }

private:
    std::vector<uint8_t> buf_;
    DpuSyncLayout layout_{};
};

// RECORD_TO_NPU 执行分支的 halResourceConfig 入参捕获：SQE notifyId 到 HAL 入参的映射只有这一处
struct HalResourceConfigArgs {
    uint32_t devId;
    drvIdType_t type;
    uint32_t tsId;
    uint32_t resourceId;
    drvResourceConfigType_t prop;
    uint32_t value;
} g_halResourceConfigArgs;

drvError_t StubHalResourceConfig(uint32_t devId, struct halResourceIdInputInfo* in, struct halResourceConfigInfo* para)
{
    g_halResourceConfigArgs.devId = devId;
    g_halResourceConfigArgs.type = in->type;
    g_halResourceConfigArgs.tsId = in->tsId;
    g_halResourceConfigArgs.resourceId = in->resourceId;
    g_halResourceConfigArgs.prop = para->prop;
    g_halResourceConfigArgs.value = para->value[0];
    return DRV_ERROR_NONE;
}

int g_memcpyCallCount = 0;
int g_failAtCall = 0;

// HandleDpuCq 里 memcpy_s 失败分支的注入桩：第 g_failAtCall 次调用报失败、其余按等价语义
// 转发 libc 拷贝（被 mock 的符号自身不可直调）
errno_t StubMemcpyFailAt(void* dest, size_t destMax, const void* src, size_t count)
{
    (void)destMax;
    ++g_memcpyCallCount;
    if (g_memcpyCallCount == g_failAtCall) {
        return EINVAL;
    }
    (void)std::memcpy(dest, src, count);
    return EOK;
}

// 队列模式拉起：身份注入与 1 thread 1 kernel 的交叉判据都在 CpuThread 上，故走 thread.InitQueueMode
HcclResult InitQueueMode(CpuThread& thread)
{
    Hccl::TaskServiceArgs args{"testCommId", 0};
    return thread.InitQueueMode(args);
}

// 模拟 kernel：真实 kernel 下发到 dpu 流上跑，UT 里没有流，改本地线程跑 pipe->Run()。
// 队列通道的终止靠 destroyFlag_（host 置 true、kernel 写回 false）：不起这个消费者，
// 后续 DeInit 的 WaitKernelTerminate 就永远等不到回写
void StartKernelSim(CpuThread& thread, std::thread& sim)
{
    sim = std::thread([pipe = thread.GetTaskPipe()]() {
        (void)pipe->Run();
    });
}

// 有界等待：用例必须自己保证「等不到也中止」，否则失败会挂死整个 UT
bool WaitUntil(const std::function<bool()>& pred, uint32_t timeoutMs = 2000)
{
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeoutMs);
    while (std::chrono::steady_clock::now() < deadline) {
        if (pred()) {
            return true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return pred();
}

// 游标在生产侧走 __atomic_load_n/__atomic_store_n，这里同口径读：
// 一边原子一边普通读且并发，就是数据竞争
uint32_t LoadCursor(const uint32_t* cursor) { return __atomic_load_n(cursor, __ATOMIC_ACQUIRE); }

// 断言失败会让用例中途返回，此时 joinable 的 std::thread 一析构就 std::terminate：
// 守卫先把被测线程停下再 join，让失败只终止这个用例
class ThreadJoiner {
public:
    ThreadJoiner(std::thread& thread, std::function<void()> stop) : thread_(thread), stop_(std::move(stop)) {}

    ~ThreadJoiner()
    {
        if (!thread_.joinable()) {
            return;
        }
        stop_();
        thread_.join();
    }

    ThreadJoiner(const ThreadJoiner&) = delete;
    ThreadJoiner& operator=(const ThreadJoiner&) = delete;

private:
    std::thread& thread_;
    std::function<void()> stop_;
};

constexpr uint32_t PEER_NOTIFY_ID = 9u;

// channel 级失败分支的公共现场：桩已由用例挂好，一条 SQE 喂给 Run，
// 断言以注入码退出、ci 停在出错格、CQE 按 hcclErrCode/taskId/streamId 回执
void RunSqeExpectErrorCqe(FakeDputag& mem, CpuTaskPipe& pipe, const DpuSqe& sqe, HcclResult expected)
{
    pipe.SetDpuStreamId(6);
    mem.PokeSqElem(0, sqe);
    mem.PokeSqPi(1);

    std::atomic<bool> exited{false};
    std::atomic<int32_t> runRet{0};
    std::thread runner([&pipe, &exited, &runRet]() {
        runRet = static_cast<int32_t>(pipe.Run());
        exited = true;
    });
    ASSERT_TRUE(WaitUntil([&exited]() {
        return exited.load();
    }));
    runner.join();

    EXPECT_EQ(static_cast<int32_t>(expected), runRet.load());
    EXPECT_EQ(0u, pipe.SqMeta()->ci); // 失败格不消费：SQ 停在出错现场
    EXPECT_EQ(1u, pipe.CqMeta()->pi); // 失败须回执
    const DpuCqe cqe = mem.PeekCqElem(0);
    EXPECT_EQ(static_cast<int32_t>(expected), cqe.hcclErrCode);
    EXPECT_EQ(sqe.taskId, cqe.taskId);
    EXPECT_EQ(6u, cqe.streamId); // dpuStreamId_ 随回执带出，镜像队列按它认领
}

// TO_NPU 退化臂的对端 NPU 线程：notify 地址口径不适用（GetNotifyHostShmAddr 走基类默认
// NOT_SUPPORT），notifyId 按固定值给出，供 TO_NPU SQE 的 notifyId 字段断言
class NpuPeerThread : public Thread {
public:
    HcclResult Init() override { return HCCL_SUCCESS; }
    HcclResult DeInit() override { return HCCL_SUCCESS; }
    std::string& GetUniqueId() override { return uniqueId_; }
    uint32_t GetNotifyNum() const override { return 0; }
    size_t GetNotifySize() const override { return 0; }
    LocalNotify* GetNotify(uint32_t index) const override { return nullptr; }
    HcclResult SupplementNotify(uint32_t notifyNum) override { return HCCL_SUCCESS; }
    bool IsDeviceA5() const override { return false; }
    Stream* GetStream() const override { return nullptr; }
    void* GetStreamLitePtr() const override { return nullptr; }
    s32 GetStreamId() const override { return -1; }
    void LaunchTask() const override {}
    void TryLaunchTask() const override {}
    HcclResult LocalNotifyRecord(uint32_t notifyId) const override { return HCCL_SUCCESS; }
    HcclResult LocalNotifyWait(uint32_t notifyId) const override { return HCCL_SUCCESS; }
    HcclResult LocalNotifyRecord(ThreadHandle dstThread, uint32_t dstNotifyIdx) const override { return HCCL_SUCCESS; }
    HcclResult LocalNotifyWait(uint32_t notifyIdx, uint32_t timeOut) const override { return HCCL_SUCCESS; }
    HcclResult LocalCopy(void* dst, const void* src, uint64_t sizeByte) const override { return HCCL_SUCCESS; }
    HcclResult LocalReduce(
        void* dst, const void* src, uint64_t sizeByte, HcommDataType dataType, HcommReduceOp reduceOp) const override
    {
        return HCCL_SUCCESS;
    }
    bool GetMaster() const override { return false; }
    void SetIsMaster(bool isMaster) override {}
    HcclResult GetNotifyId(uint32_t notifyIdx, uint32_t& notifyId) const override
    {
        notifyId = PEER_NOTIFY_ID;
        return HCCL_SUCCESS;
    }

private:
    std::string uniqueId_{"npu_peer_thread"};
};

// 名片参数块与尾部的 notify id 表须落在同一块连续内存：device kernel 按 notifyNum 反序列化
std::vector<uint8_t> MakeNamecardArgs(const DpuQueueNamecardParam& param)
{
    std::vector<uint8_t> args(sizeof(param) + param.notifyNum * sizeof(uint32_t), 0);
    std::memcpy(args.data(), &param, sizeof(param));
    auto* notifyIds = reinterpret_cast<uint32_t*>(args.data() + sizeof(param));
    for (uint32_t i = 0; i < param.notifyNum; ++i) {
        notifyIds[i] = i;
    }
    return args;
}
} // namespace

// 参数化：同一批用例在 UB 紧凑布局与 PCIE 旧 2×128KB 布局下各跑一遍
class TestCpuTaskPipe : public BaseInit, public testing::WithParamInterface<const DpuTagLayoutSpec*> {
public:
    void SetUp() override
    {
        BaseInit::SetUp();
        g_activeLayout = GetParam();
        // main.cc 预置了非法的 HCCL_DFS_CONFIG=connection_fault_detction_time:0，
        // LaunchDpuKernelWithArgs 经 EnvConfig 读到会抛异常，须先清除（同 test_cpu_thread_class.cc）
        unsetenv("HCCL_DFS_CONFIG");
        CpuThreadBase::commNum_ = 0;
        ClearCpuDeviceThread();
    }
    void TearDown() override
    {
        ClearCpuDeviceThread();
        BaseInit::TearDown();
        GlobalMockObject::verify();
        g_activeLayout = &DPU_TAG_LAYOUT_UB;
    }

    // DPU 名片类用例的公共准备：建 950 上的 CPU 线程实体
    static std::shared_ptr<Thread> MakeFakeCpuEntity(const char* tag, bool& isCpuDeviceThread)
    {
        std::shared_ptr<Thread> entity;
        EXPECT_EQ(
            HCCL_SUCCESS,
            MakeCpuDeviceThread(
                THREAD_TYPE_CPU, tag, 0, static_cast<uint32_t>(DevType::DEV_TYPE_950), isCpuDeviceThread, entity));
        return entity;
    }
};

// ==================== 布局契约 ====================

TEST_P(TestCpuTaskPipe, Ut_Layout_When_StaticContract_Expect_ExactSizes)
{
    // 头里已有 static_assert，这里运行期再钉一遍：跨核 POD 的尺寸一旦漂移就是静默错位
    EXPECT_EQ(64u, sizeof(DpuSqe));
    EXPECT_EQ(8u, offsetof(DpuSqe, userDfxData));
    EXPECT_EQ(16u, offsetof(DpuSqe, cpuWaitAicpuNotifyId));
    EXPECT_EQ(20u, offsetof(DpuSqe, reserved));
    EXPECT_EQ(24u, offsetof(DpuSqe, u));
    EXPECT_EQ(24u, offsetof(DpuSqe, u.channelWrite.channelHandle)); // channelHandle 已下沉进 channel 变体首字段
    EXPECT_EQ(64u, sizeof(DpuCqe));
    EXPECT_EQ(4u, offsetof(DpuCqe, taskId));
    EXPECT_EQ(8u, offsetof(DpuCqe, streamId));
    EXPECT_EQ(12u, offsetof(DpuCqe, cpuWaitAicpuNotifyId));
    EXPECT_EQ(16u, offsetof(DpuCqe, extra));
    EXPECT_EQ(4096u, sizeof(DpuSqMeta));
    EXPECT_EQ(4096u, sizeof(DpuCqMeta));
    EXPECT_EQ(16u, offsetof(DpuCqMeta, opIndex));
    EXPECT_EQ(20u, offsetof(DpuCqMeta, errCode));
    EXPECT_EQ(32u, sizeof(QueueDescriptor));
    EXPECT_EQ(48u, sizeof(DpuSyncLayout));
    EXPECT_EQ(16u, sizeof(DpuQueueLaunchParam));
    EXPECT_EQ(8u, offsetof(DpuQueueLaunchParam, deviceId));
    EXPECT_EQ(0u, offsetof(DpuQueueNamecardParam, cqDesc));
    EXPECT_EQ(65536u, DPU_SQ_DEPTH_UB);
    EXPECT_EQ(1024u, DPU_SQ_DEPTH_PCIE);
    EXPECT_EQ(1u, DPU_CQ_DEPTH);
    EXPECT_EQ(65535u, DPU_SQ_DEPTH_UB - 1U);
    EXPECT_EQ(1023u, DPU_SQ_DEPTH_PCIE - 1U);
    // UB 档：半区即「元数据 + 元素区」，无保留位（SQ 4KB + 4MB、CQ 4KB + 64B）
    EXPECT_EQ(4198400ULL, DPU_TAG_LAYOUT_UB.sqHalfBytes);
    EXPECT_EQ(4160ULL, DPU_TAG_LAYOUT_UB.cqHalfBytes);
    // 布局占用 4202560B，申请尺寸按 4K 向上取整到 4206592B（1027 页）
    EXPECT_EQ(4202560ULL, DPU_TAG_LAYOUT_UB.sqHalfBytes + DPU_TAG_LAYOUT_UB.cqHalfBytes);
    EXPECT_EQ(4206592ULL, DPU_TAG_LAYOUT_UB.tagBytes);
    EXPECT_EQ(0ULL, DPU_TAG_LAYOUT_UB.tagBytes % 4096ULL);
    EXPECT_EQ(DPU_TAG_LAYOUT_UB.sqHalfBytes, DPU_SQ_ELEM_OFF + 65536ULL * DPU_SQE_SIZE);
    EXPECT_EQ(DPU_TAG_LAYOUT_UB.cqHalfBytes, DPU_CQ_ELEM_OFF + DPU_CQ_ELEM_BYTES);
    // PCIE 档：保持旧的 2×128KB 半区（含尾部保留），不跟随 UB 变大
    EXPECT_EQ(131072ULL, DPU_TAG_LAYOUT_PCIE.sqHalfBytes);
    EXPECT_EQ(131072ULL, DPU_TAG_LAYOUT_PCIE.cqHalfBytes);
    EXPECT_EQ(262144ULL, DPU_TAG_LAYOUT_PCIE.tagBytes);
    // SQ 元数据落半区偏移 0：终止/复位握手已不落共享内存，无需再留位
    EXPECT_EQ(0ULL, DPU_SQ_META_OFF);
    EXPECT_EQ(0ULL, DPU_CQ_META_OFF);
}

// ==================== CpuTaskPipe：建队列 ====================

TEST_P(TestCpuTaskPipe, Ut_TaskPipe_Init_When_LayoutGiven_Expect_MetaZeroedAndFilled)
{
    FakeDputag mem;
    CpuTaskPipe pipe;

    EXPECT_EQ(HCCL_SUCCESS, pipe.Init(mem.Layout()));
    EXPECT_TRUE(pipe.IsInited());
    // DpuShmemMgr::Alloc 只清首字节，游标与算子序号必须是本步显式清零的（假半区预填 0xAA）
    EXPECT_EQ(ActiveLayout().sqDepth, pipe.SqMeta()->depth);
    EXPECT_EQ(DPU_SQE_SIZE, pipe.SqMeta()->elemSize);
    EXPECT_EQ(0u, pipe.SqMeta()->pi);
    EXPECT_EQ(0u, pipe.SqMeta()->ci);
    EXPECT_EQ(DPU_CQ_DEPTH, pipe.CqMeta()->depth);
    EXPECT_EQ(DPU_SQE_SIZE, pipe.CqMeta()->elemSize);
    EXPECT_EQ(0u, pipe.CqMeta()->pi);
    EXPECT_EQ(0u, pipe.CqMeta()->ci);
    EXPECT_EQ(0u, pipe.CqMeta()->opIndex);

    // 幂等：二次 Init 无副作用（游标仍保持清零）
    EXPECT_EQ(HCCL_SUCCESS, pipe.Init(mem.Layout()));
    EXPECT_TRUE(pipe.IsInited());
}

TEST_P(TestCpuTaskPipe, Ut_TaskPipe_Init_When_LayoutInvalid_Expect_Para)
{
    CpuTaskPipe pipe;
    FakeDputag mem;
    DpuSyncLayout layout = mem.Layout();

    DpuSyncLayout nullLayout{};
    EXPECT_EQ(HCCL_E_PARA, pipe.Init(nullLayout));
    EXPECT_FALSE(pipe.IsInited());

    layout.sqDepth = 100U; // SQ 非 2 的幂
    EXPECT_EQ(HCCL_E_PARA, pipe.Init(layout));

    layout = mem.Layout();
    layout.sqDepth = 0U;
    EXPECT_EQ(HCCL_E_PARA, pipe.Init(layout));

    layout = mem.Layout();
    layout.cqDepth = 0U; // CQ 槽数不可为 0
    EXPECT_EQ(HCCL_E_PARA, pipe.Init(layout));

    layout = mem.Layout();
    layout.elemSize = DPU_SQE_SIZE + 1U; // 格宽必须是 SQE 宽
    EXPECT_EQ(HCCL_E_PARA, pipe.Init(layout));

    EXPECT_FALSE(pipe.IsInited());
}

TEST_P(TestCpuTaskPipe, Ut_TaskPipe_Run_When_NotInited_Expect_Internal)
{
    CpuTaskPipe pipe;
    EXPECT_EQ(HCCL_E_INTERNAL, pipe.Run());
}

// ==================== CpuTaskPipe：destroy/reset 退出 ====================

TEST_P(TestCpuTaskPipe, Ut_TaskPipe_Run_When_DestroyFlag_Expect_ExitAndAck)
{
    FakeDputag mem;
    CpuTaskPipe pipe;
    ASSERT_EQ(HCCL_SUCCESS, pipe.Init(mem.Layout()));

    pipe.RequestDestroy();               // host 写 destroyFlag_
    EXPECT_EQ(HCCL_SUCCESS, pipe.Run()); // Run 读到即写回并退出
    EXPECT_FALSE(pipe.IsDestroyFlagSet());
    EXPECT_FALSE(pipe.HasNotExited());
}

TEST_P(TestCpuTaskPipe, Ut_TaskPipe_Run_When_ErrorExit_Then_Destroy_Expect_Acked)
{
    FakeDputag mem;
    CpuTaskPipe pipe;
    ASSERT_EQ(HCCL_SUCCESS, pipe.Init(mem.Layout()));

    DpuSqe sqe{};
    sqe.opKind = 0x18; // 不支持的类型：Run 直接返回
    sqe.taskId = 7;
    mem.PokeSqElem(0, sqe);
    mem.PokeSqPi(1);
    EXPECT_EQ(HCCL_E_NOT_SUPPORT, pipe.Run());

    EXPECT_FALSE(pipe.HasNotExited()); // 主循环已退出，host 据此不再等回写

    pipe.RequestDestroy();
    EXPECT_TRUE(pipe.IsDestroyFlagSet()); // 没人回写了，只有 HasNotExited 能兜住
}

TEST_P(TestCpuTaskPipe, Ut_TaskPipe_Run_When_AbortFlag_Expect_ClearSqAndResetCursorWithoutExit)
{
    FakeDputag mem;
    CpuTaskPipe pipe;
    ASSERT_EQ(HCCL_SUCCESS, pipe.Init(mem.Layout()));

    // 先让消费侧取走一条把 ci 推到 1，再补一条抬高 pi：abort 应把两者归零、清空元素区且不退出
    uint8_t scratch[8] = {0};
    pipe.SetNotifyInfo(sizeof(scratch), scratch);
    DpuSqe sqe{};
    sqe.opKind = DPU_OP_THREAD_NOTIFY_RECORD_TO_DPU;
    sqe.taskId = 7;
    sqe.u.threadNotifyRecordToDpu.addr = reinterpret_cast<uint64_t>(scratch);
    mem.PokeSqElem(0, sqe);
    mem.PokeSqPi(1);

    std::atomic<bool> exited{false};
    std::thread runner([&pipe, &exited]() {
        (void)pipe.Run();
        exited = true;
    });

    EXPECT_TRUE(WaitUntil([&pipe]() {
        return LoadCursor(&pipe.SqMeta()->ci) == 1u;
    }));

    mem.PokeSqElem(1, sqe);
    mem.PokeSqPi(2);
    pipe.RequestAbort();

    EXPECT_TRUE(WaitUntil([&pipe]() {
        return LoadCursor(&pipe.SqMeta()->pi) == 0u && LoadCursor(&pipe.SqMeta()->ci) == 0u;
    }));
    EXPECT_FALSE(exited.load());             // abort 只清空、不退出轮询
    EXPECT_EQ(0u, mem.PeekSqElem(0).taskId); // 元素区已清零

    pipe.RequestDestroy(); // 收尾：让 runner 退出
    runner.join();
    EXPECT_TRUE(exited.load());
}

TEST_P(TestCpuTaskPipe, Ut_TaskPipe_Run_When_UnsupportedSqe_Expect_StopWithNotSupportCqe)
{
    FakeDputag mem;
    CpuTaskPipe pipe;
    ASSERT_EQ(HCCL_SUCCESS, pipe.Init(mem.Layout()));
    pipe.SetDpuStreamId(6);

    DpuSqe sqe{};
    sqe.opKind = 0x18;
    sqe.taskId = 7;
    mem.PokeSqElem(0, sqe);
    mem.PokeSqPi(1);

    std::atomic<bool> exited{false};
    std::atomic<int32_t> runRet{0};
    std::thread runner([&pipe, &exited, &runRet]() {
        runRet = static_cast<int32_t>(pipe.Run());
        exited = true;
    });
    ThreadJoiner joiner(runner, [&pipe]() {
        pipe.RequestDestroy();
    });

    ASSERT_TRUE(WaitUntil([&exited]() {
        return exited.load();
    }));
    runner.join();
    EXPECT_EQ(static_cast<int32_t>(HCCL_E_NOT_SUPPORT), runRet.load());
    EXPECT_EQ(0u, pipe.SqMeta()->ci); // 失败格不消费：SQ 停在出错现场
    EXPECT_EQ(1u, pipe.CqMeta()->pi); // 不支持的 opKind 同样要回执
    const DpuCqe cqe = mem.PeekCqElem(0);
    EXPECT_EQ(static_cast<int32_t>(HCCL_E_NOT_SUPPORT), cqe.hcclErrCode);
    EXPECT_EQ(7u, cqe.taskId);
    EXPECT_EQ(6u, cqe.streamId);
}

TEST_P(TestCpuTaskPipe, Ut_TaskPipe_Run_When_SqeFailed_Expect_ExceptionRecordedForHost)
{
    FakeDputag mem;
    CpuTaskPipe pipe;
    ASSERT_EQ(HCCL_SUCCESS, pipe.Init(mem.Layout()));

    DpuSqe sqe{};
    sqe.opKind = 0x18;
    sqe.taskId = 7;
    sqe.userDfxData = 3; // 生产侧盖的算子序
    RunSqeExpectErrorCqe(mem, pipe, sqe, HCCL_E_NOT_SUPPORT);

    // CQ 回执会被 device 侧守护消费掉，host 的异常回调读的是这份留痕
    uint32_t errCode = 0;
    uint32_t taskId = 0;
    uint32_t streamId = 0;
    uint32_t opIndex = 0;
    EXPECT_TRUE(pipe.GetDpuException(errCode, taskId, streamId, opIndex));
    EXPECT_EQ(static_cast<uint32_t>(HCCL_E_NOT_SUPPORT), errCode);
    EXPECT_EQ(7u, taskId);
    EXPECT_EQ(6u, streamId);
    EXPECT_EQ(3u, opIndex);

    pipe.ClearDpuException();
    EXPECT_FALSE(pipe.GetDpuException(errCode, taskId, streamId, opIndex));
}

TEST_P(TestCpuTaskPipe, Ut_TaskPipe_Run_When_LocalCopySqe_Expect_DstCopiedAndCiAdvances)
{
    FakeDputag mem;
    CpuTaskPipe pipe;
    ASSERT_EQ(HCCL_SUCCESS, pipe.Init(mem.Layout()));

    uint8_t srcBuf[] = {0, 1, 2, 3, 4, 5, 6, 7};
    uint8_t dstBuf[sizeof(srcBuf)] = {0};
    DpuSqe sqe{};
    sqe.opKind = DPU_OP_LOCAL_COPY;
    sqe.taskId = 7;
    sqe.u.localCopy.dst = reinterpret_cast<uint64_t>(dstBuf);
    sqe.u.localCopy.src = reinterpret_cast<uint64_t>(srcBuf);
    sqe.u.localCopy.len = sizeof(srcBuf);
    mem.PokeSqElem(0, sqe);
    mem.PokeSqPi(1);

    std::atomic<bool> exited{false};
    std::thread runner([&pipe, &exited]() {
        (void)pipe.Run();
        exited = true;
    });

    bool picked = WaitUntil([&pipe]() {
        return LoadCursor(&pipe.SqMeta()->ci) == 1u;
    });
    EXPECT_TRUE(picked);
    EXPECT_EQ(0, memcmp(dstBuf, srcBuf, sizeof(srcBuf)));

    pipe.RequestDestroy();
    runner.join();
    EXPECT_TRUE(exited.load());
    EXPECT_EQ(1u, pipe.SqMeta()->ci);
}

// ==================== CpuTaskPipe：Run 侧 thread 级 notify 分派 ====================

TEST_P(TestCpuTaskPipe, Ut_TaskPipe_Run_When_ThreadNotifyWaitSqe_Expect_ConsumeAndZeroBack)
{
    FakeDputag mem;
    CpuTaskPipe pipe;
    ASSERT_EQ(HCCL_SUCCESS, pipe.Init(mem.Layout()));

    uint8_t notifyShmem[NOTIFY_TEST_NUM] = {0};
    pipe.SetNotifyInfo(NOTIFY_TEST_NUM, notifyShmem);
    notifyShmem[3] = 1; // 对端已 record：wait 首轮即命中

    DpuSqe sqe{};
    sqe.opKind = DPU_OP_THREAD_NOTIFY_WAIT;
    sqe.taskId = 7;
    sqe.u.threadNotifyWait.notifyIdx = 3;
    sqe.u.threadNotifyWait.timeOut = 2;
    mem.PokeSqElem(0, sqe);
    mem.PokeSqPi(1);

    std::atomic<bool> exited{false};
    std::thread runner([&pipe, &exited]() {
        (void)pipe.Run();
        exited = true;
    });
    ThreadJoiner joiner(runner, [&pipe]() {
        pipe.RequestDestroy();
    });

    ASSERT_TRUE(WaitUntil([&pipe]() {
        return LoadCursor(&pipe.SqMeta()->ci) == 1u;
    }));
    EXPECT_EQ(0u, notifyShmem[3]); // 消费即清零：同一个字节供下一轮 record/wait 复用
    EXPECT_FALSE(exited.load());   // wait 命中不退出，继续等host驱动

    pipe.RequestDestroy();
    runner.join();
    EXPECT_TRUE(exited.load());
}

TEST_P(TestCpuTaskPipe, Ut_TaskPipe_ThreadNotifyWait_When_IdDegraded_Expect_InvalidSentinelReported)
{
    FakeDputag mem;
    CpuTaskPipe pipe;
    ASSERT_EQ(HCCL_SUCCESS, pipe.Init(mem.Layout()));

    uint8_t notifyShmem[NOTIFY_TEST_NUM] = {0};
    uint32_t notifyIds[NOTIFY_TEST_NUM] = {0};
    notifyIds[2] = UINT32_MAX;
    pipe.SetNotifyInfo(NOTIFY_TEST_NUM, notifyShmem, notifyIds);
    pipe.SetDpuStreamId(11);
    notifyShmem[2] = 1;

    uint32_t reportCount = 0;
    uint64_t reportedNotifyId = 0;
    pipe.SetDfxReporter(TaskDfxReporter{
        []() -> uint64_t {
            return 0;
        },
        [&](Hccl::TaskParam& taskParam, bool, const TaskDfxCtx&) {
            ++reportCount;
            reportedNotifyId = taskParam.taskPara.Notify.notifyID;
        }});

    DpuSqe sqe{};
    sqe.opKind = DPU_OP_THREAD_NOTIFY_WAIT;
    sqe.taskId = 7;
    sqe.u.threadNotifyWait.notifyIdx = 2;
    sqe.u.threadNotifyWait.timeOut = 2;
    mem.PokeSqElem(0, sqe);
    mem.PokeSqPi(1);

    std::thread runner([&pipe]() {
        (void)pipe.Run();
    });
    ThreadJoiner joiner(runner, [&pipe]() {
        pipe.RequestDestroy();
    });
    ASSERT_TRUE(WaitUntil([&pipe]() {
        return LoadCursor(&pipe.SqMeta()->ci) == 1u;
    }));
    pipe.RequestDestroy();
    runner.join();

    EXPECT_EQ(1u, reportCount);
    EXPECT_EQ(DFX_INVALID_U64, reportedNotifyId);
}

TEST_P(TestCpuTaskPipe, Ut_TaskPipe_ThreadNotifyWait_When_ReporterInjected_Expect_ReportWithExecutingTask)
{
    FakeDputag mem;
    CpuTaskPipe pipe;
    ASSERT_EQ(HCCL_SUCCESS, pipe.Init(mem.Layout()));

    uint8_t notifyShmem[NOTIFY_TEST_NUM] = {0};
    pipe.SetNotifyInfo(NOTIFY_TEST_NUM, notifyShmem);
    pipe.SetDpuStreamId(11);
    notifyShmem[2] = 1; // 对端已 record：wait 首轮即命中

    uint32_t reportCount = 0;
    uint32_t reportedStreamId = 0;
    uint32_t reportedTaskId = 0;
    bool reportedFailed = true;
    Hccl::TaskParamType reportedType = Hccl::TaskParamType::TASK_SDMA;
    pipe.SetDfxReporter(TaskDfxReporter{
        []() -> uint64_t {
            return 0;
        },
        [&](Hccl::TaskParam& taskParam, bool isFailed, const TaskDfxCtx& ctx) {
            ++reportCount;
            reportedType = taskParam.taskType;
            reportedFailed = isFailed;
            reportedStreamId = ctx.valid ? ctx.streamId : 0;
            reportedTaskId = ctx.taskId;
        }});

    DpuSqe sqe{};
    sqe.opKind = DPU_OP_THREAD_NOTIFY_WAIT;
    sqe.taskId = 7;
    sqe.u.threadNotifyWait.notifyIdx = 2;
    sqe.u.threadNotifyWait.timeOut = 2;
    mem.PokeSqElem(0, sqe);
    mem.PokeSqPi(1);

    std::thread runner([&pipe]() {
        (void)pipe.Run();
    });
    ThreadJoiner joiner(runner, [&pipe]() {
        pipe.RequestDestroy();
    });
    ASSERT_TRUE(WaitUntil([&pipe]() {
        return LoadCursor(&pipe.SqMeta()->ci) == 1u;
    }));
    pipe.RequestDestroy();
    runner.join(); // join 之后 runner 的写对这里可见

    // 上报的标识由执行段给出：stream id 取本线程的 rtStream，任务号取当前 SQE，不必回查通信域
    EXPECT_EQ(1u, reportCount);
    EXPECT_EQ(Hccl::TaskParamType::TASK_DPU_THREAD_NOTIFY_WAIT, reportedType);
    EXPECT_FALSE(reportedFailed);
    EXPECT_EQ(11u, reportedStreamId);
    EXPECT_EQ(7u, reportedTaskId);
}

TEST_P(TestCpuTaskPipe, Ut_TaskPipe_LocalCopy_When_ReporterInjected_Expect_Reported)
{
    FakeDputag mem;
    CpuTaskPipe pipe;
    ASSERT_EQ(HCCL_SUCCESS, pipe.Init(mem.Layout()));

    uint8_t srcBuf[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    uint8_t dstBuf[sizeof(srcBuf)] = {0};

    uint32_t reportCount = 0;
    Hccl::TaskParamType reportedType = Hccl::TaskParamType::TASK_AICPU_KERNEL;
    uint64_t reportedSize = 0;
    bool reportedFailed = true;
    pipe.SetDfxReporter(TaskDfxReporter{
        []() -> uint64_t {
            return 0;
        },
        [&](Hccl::TaskParam& taskParam, bool isFailed, const TaskDfxCtx&) {
            ++reportCount;
            reportedType = taskParam.taskType;
            reportedSize = taskParam.taskPara.DMA.size;
            reportedFailed = isFailed;
        }});

    DpuSqe sqe{};
    sqe.opKind = DPU_OP_LOCAL_COPY;
    sqe.taskId = 7;
    sqe.u.localCopy.dst = reinterpret_cast<uint64_t>(dstBuf);
    sqe.u.localCopy.src = reinterpret_cast<uint64_t>(srcBuf);
    sqe.u.localCopy.len = sizeof(srcBuf);
    mem.PokeSqElem(0, sqe);
    mem.PokeSqPi(1);

    std::thread runner([&pipe]() {
        (void)pipe.Run();
    });
    ThreadJoiner joiner(runner, [&pipe]() {
        pipe.RequestDestroy();
    });
    ASSERT_TRUE(WaitUntil([&pipe]() {
        return LoadCursor(&pipe.SqMeta()->ci) == 1u;
    }));
    pipe.RequestDestroy();
    runner.join();

    EXPECT_EQ(1u, reportCount);
    EXPECT_EQ(Hccl::TaskParamType::TASK_SDMA, reportedType);
    EXPECT_EQ(sizeof(srcBuf), reportedSize);
    EXPECT_FALSE(reportedFailed);
}

TEST_P(TestCpuTaskPipe, Ut_TaskPipe_LocalCopy_When_LenZero_Expect_NoReport)
{
    FakeDputag mem;
    CpuTaskPipe pipe;
    ASSERT_EQ(HCCL_SUCCESS, pipe.Init(mem.Layout()));

    uint8_t buf[8] = {0};
    uint32_t reportCount = 0;
    pipe.SetDfxReporter(TaskDfxReporter{
        []() -> uint64_t {
            return 0;
        },
        [&](Hccl::TaskParam&, bool, const TaskDfxCtx&) {
            ++reportCount;
        }});

    DpuSqe sqe{};
    sqe.opKind = DPU_OP_LOCAL_COPY;
    sqe.taskId = 8;
    sqe.u.localCopy.dst = reinterpret_cast<uint64_t>(buf);
    sqe.u.localCopy.src = reinterpret_cast<uint64_t>(buf);
    sqe.u.localCopy.len = 0U;
    mem.PokeSqElem(0, sqe);
    mem.PokeSqPi(1);

    std::thread runner([&pipe]() {
        (void)pipe.Run();
    });
    ThreadJoiner joiner(runner, [&pipe]() {
        pipe.RequestDestroy();
    });
    ASSERT_TRUE(WaitUntil([&pipe]() {
        return LoadCursor(&pipe.SqMeta()->ci) == 1u;
    }));
    pipe.RequestDestroy();
    runner.join();

    EXPECT_EQ(0u, reportCount);
}

TEST_P(TestCpuTaskPipe, Ut_TaskPipe_ThreadNotifyRecordToDpu_When_ShmemMissing_Expect_ReportedFailed)
{
    FakeDputag mem;
    CpuTaskPipe pipe;
    ASSERT_EQ(HCCL_SUCCESS, pipe.Init(mem.Layout()));

    uint32_t reportCount = 0;
    uint64_t reportedNotifyId = 0;
    bool reportedFailed = false;
    Hccl::TaskParamType reportedType = Hccl::TaskParamType::TASK_AICPU_KERNEL;
    pipe.SetDfxReporter(TaskDfxReporter{
        []() -> uint64_t {
            return 0;
        },
        [&](Hccl::TaskParam& taskParam, bool isFailed, const TaskDfxCtx&) {
            ++reportCount;
            reportedType = taskParam.taskType;
            reportedNotifyId = taskParam.taskPara.Notify.notifyID;
            reportedFailed = isFailed;
        }});

    DpuSqe sqe{};
    sqe.opKind = DPU_OP_THREAD_NOTIFY_RECORD_TO_DPU;
    sqe.taskId = 9;
    sqe.u.threadNotifyRecordToDpu.addr = 0x1000U;
    sqe.u.threadNotifyRecordToDpu.notifyId = 42U;
    mem.PokeSqElem(0, sqe);
    mem.PokeSqPi(1);

    std::atomic<bool> exited{false};
    std::thread runner([&pipe, &exited]() {
        (void)pipe.Run();
        exited = true;
    });
    ThreadJoiner joiner(runner, [&pipe]() {
        pipe.RequestDestroy();
    });
    ASSERT_TRUE(WaitUntil([&exited]() {
        return exited.load();
    }));
    runner.join();

    EXPECT_EQ(0u, pipe.SqMeta()->ci);
    EXPECT_EQ(1u, reportCount);
    EXPECT_EQ(Hccl::TaskParamType::TASK_DPU_THREAD_NOTIFY_RECORD, reportedType);
    EXPECT_TRUE(reportedFailed);
    EXPECT_EQ(42U, reportedNotifyId);
}

TEST_P(TestCpuTaskPipe, Ut_TaskPipe_CommFence_When_ReporterInjected_Expect_Reported)
{
    FakeDputag mem;
    CpuTaskPipe pipe;
    ASSERT_EQ(HCCL_SUCCESS, pipe.Init(mem.Layout()));

    MOCKER(&Hccl::FlushManager::Flush).stubs().will(returnValue(HCCL_SUCCESS));

    uint32_t reportCount = 0;
    bool reportedFailed = true;
    Hccl::TaskParamType reportedType = Hccl::TaskParamType::TASK_AICPU_KERNEL;
    pipe.SetDfxReporter(TaskDfxReporter{
        []() -> uint64_t {
            return 0;
        },
        [&](Hccl::TaskParam& taskParam, bool isFailed, const TaskDfxCtx&) {
            ++reportCount;
            reportedType = taskParam.taskType;
            reportedFailed = isFailed;
        }});

    DpuSqe sqe{};
    sqe.opKind = DPU_OP_COMM_FENCE;
    sqe.taskId = 3;
    mem.PokeSqElem(0, sqe);
    mem.PokeSqPi(1);

    std::thread runner([&pipe]() {
        (void)pipe.Run();
    });
    ThreadJoiner joiner(runner, [&pipe]() {
        pipe.RequestDestroy();
    });
    ASSERT_TRUE(WaitUntil([&pipe]() {
        return LoadCursor(&pipe.SqMeta()->ci) == 1u;
    }));
    pipe.RequestDestroy();
    runner.join();

    EXPECT_EQ(1u, reportCount);
    EXPECT_EQ(Hccl::TaskParamType::TASK_DPU_THREAD_FENCE, reportedType);
    EXPECT_FALSE(reportedFailed);
}

TEST_P(TestCpuTaskPipe, Ut_TaskPipe_Run_When_ThreadNotifyWaitTimeout_Expect_TimeoutCqe)
{
    FakeDputag mem;
    CpuTaskPipe pipe;
    ASSERT_EQ(HCCL_SUCCESS, pipe.Init(mem.Layout()));

    uint8_t notifyShmem[NOTIFY_TEST_NUM] = {0}; // 恒为 0：等不到对端 record
    pipe.SetNotifyInfo(NOTIFY_TEST_NUM, notifyShmem);
    pipe.SetDpuStreamId(6);

    DpuSqe sqe{};
    sqe.opKind = DPU_OP_THREAD_NOTIFY_WAIT;
    sqe.taskId = 7;
    sqe.u.threadNotifyWait.notifyIdx = 3;
    // 超时单位为秒，1 是最小有效值；0 表示永久等待，本用例不得使用
    sqe.u.threadNotifyWait.timeOut = 1;
    mem.PokeSqElem(0, sqe);
    mem.PokeSqPi(1);

    std::atomic<bool> exited{false};
    std::atomic<int32_t> runRet{0};
    std::thread runner([&pipe, &exited, &runRet]() {
        runRet = static_cast<int32_t>(pipe.Run());
        exited = true;
    });
    ThreadJoiner joiner(runner, [&pipe]() {
        pipe.RequestDestroy();
    });
    // notify 超时预算为 1 秒，等待窗口须留足 CI 慢机的调度与轮询粒度余量
    ASSERT_TRUE(WaitUntil(
        [&exited]() {
            return exited.load();
        },
        10000));
    runner.join();

    EXPECT_EQ(static_cast<int32_t>(HCCL_E_TIMEOUT), runRet.load());
    EXPECT_EQ(0u, pipe.SqMeta()->ci); // 失败格不消费：SQ 停在出错现场
    EXPECT_EQ(1u, pipe.CqMeta()->pi); // 失败须回执
    const DpuCqe cqe = mem.PeekCqElem(0);
    EXPECT_EQ(static_cast<int32_t>(HCCL_E_TIMEOUT), cqe.hcclErrCode);
    EXPECT_EQ(7u, cqe.taskId);
    EXPECT_EQ(6u, cqe.streamId); // dpuStreamId_ 随回执带出，镜像队列按它认领
}

TEST_P(TestCpuTaskPipe, Ut_TaskPipe_Run_When_ThreadNotifyWaitNoShmem_Expect_ParaCqe)
{
    FakeDputag mem;
    CpuTaskPipe pipe;
    ASSERT_EQ(HCCL_SUCCESS, pipe.Init(mem.Layout()));
    // 不 SetNotifyInfo：通知内存未接线是配置错误，必须立即失败而不是空转轮询

    DpuSqe sqe{};
    sqe.opKind = DPU_OP_THREAD_NOTIFY_WAIT;
    sqe.taskId = 9;
    sqe.u.threadNotifyWait.notifyIdx = 0;
    sqe.u.threadNotifyWait.timeOut = 2;
    mem.PokeSqElem(0, sqe);
    mem.PokeSqPi(1);

    std::atomic<bool> exited{false};
    std::atomic<int32_t> runRet{0};
    std::thread runner([&pipe, &exited, &runRet]() {
        runRet = static_cast<int32_t>(pipe.Run());
        exited = true;
    });
    ThreadJoiner joiner(runner, [&pipe]() {
        pipe.RequestDestroy();
    });
    ASSERT_TRUE(WaitUntil([&exited]() {
        return exited.load();
    }));
    runner.join();

    EXPECT_EQ(static_cast<int32_t>(HCCL_E_PARA), runRet.load());
    EXPECT_EQ(0u, pipe.SqMeta()->ci);
    EXPECT_EQ(1u, pipe.CqMeta()->pi);
    const DpuCqe cqe = mem.PeekCqElem(0);
    EXPECT_EQ(static_cast<int32_t>(HCCL_E_PARA), cqe.hcclErrCode);
    EXPECT_EQ(9u, cqe.taskId);
}

TEST_P(TestCpuTaskPipe, Ut_TaskPipe_Run_When_ThreadNotifyRecordToDpuSqe_Expect_NotifyByteMarked)
{
    FakeDputag mem;
    CpuTaskPipe pipe;
    ASSERT_EQ(HCCL_SUCCESS, pipe.Init(mem.Layout()));

    uint8_t notifyShmem[NOTIFY_TEST_NUM] = {0};
    pipe.SetNotifyInfo(NOTIFY_TEST_NUM, notifyShmem);
    DpuSqe sqe{};
    sqe.opKind = DPU_OP_THREAD_NOTIFY_RECORD_TO_DPU;
    sqe.taskId = 7;
    // SQE 烧 host 视角绝对地址（执行段在 host 侧直写），对端 wait 轮询的就是这个字节
    sqe.u.threadNotifyRecordToDpu.addr = reinterpret_cast<uint64_t>(notifyShmem + 5);
    mem.PokeSqElem(0, sqe);
    mem.PokeSqPi(1);

    std::atomic<bool> exited{false};
    std::thread runner([&pipe, &exited]() {
        (void)pipe.Run();
        exited = true;
    });
    ThreadJoiner joiner(runner, [&pipe]() {
        pipe.RequestDestroy();
    });

    ASSERT_TRUE(WaitUntil([&pipe]() {
        return LoadCursor(&pipe.SqMeta()->ci) == 1u;
    }));
    EXPECT_EQ(1u, notifyShmem[5]);
    EXPECT_FALSE(exited.load());

    pipe.RequestDestroy();
    runner.join();
    EXPECT_TRUE(exited.load());
}

TEST_P(TestCpuTaskPipe, Ut_TaskPipe_Run_When_ThreadNotifyRecordToNpuSqe_Expect_RecordToNotifyId)
{
    FakeDputag mem;
    CpuTaskPipe pipe;
    ASSERT_EQ(HCCL_SUCCESS, pipe.Init(mem.Layout()));
    pipe.SetDevId(5);
    pipe.SetLogicDevId(3);

    DpuSqe sqe{};
    sqe.opKind = DPU_OP_THREAD_NOTIFY_RECORD_TO_NPU;
    sqe.taskId = 7;
    sqe.u.threadNotifyRecordToNpu.notifyId = 9;
    mem.PokeSqElem(0, sqe);
    mem.PokeSqPi(1);

    std::atomic<bool> exited{false};
    std::thread runner([&pipe, &exited]() {
        (void)pipe.Run();
        exited = true;
    });
    ThreadJoiner joiner(runner, [&pipe]() {
        pipe.RequestDestroy();
    });

    // 第一条走桩库真身：halResourceConfig 弱桩返回 DRV_ERROR_NONE 即本分支的成功路径
    ASSERT_TRUE(WaitUntil([&pipe]() {
        return LoadCursor(&pipe.SqMeta()->ci) == 1u;
    }));
    EXPECT_FALSE(exited.load());

    // 第二条换捕获桩：SQE notifyId 到 HAL 入参的映射只在此处可验
    MOCKER(halResourceConfig).stubs().will(invoke(StubHalResourceConfig));
    mem.PokeSqElem(1, sqe);
    mem.PokeSqPi(2);
    ASSERT_TRUE(WaitUntil([&pipe]() {
        return LoadCursor(&pipe.SqMeta()->ci) == 2u;
    }));
    EXPECT_EQ(3u, g_halResourceConfigArgs.devId);
    EXPECT_EQ(DRV_NOTIFY_ID, g_halResourceConfigArgs.type);
    EXPECT_EQ(0u, g_halResourceConfigArgs.tsId);
    EXPECT_EQ(9u, g_halResourceConfigArgs.resourceId);
    EXPECT_EQ(DRV_ID_RECORD, g_halResourceConfigArgs.prop);
    EXPECT_EQ(1u, g_halResourceConfigArgs.value);

    pipe.RequestDestroy();
    runner.join();
    EXPECT_TRUE(exited.load());
}

TEST_P(TestCpuTaskPipe, Ut_TaskPipe_Run_When_ThreadNotifyRecordToNpuSqe_Expect_ReportAllOnce)
{
    FakeDputag mem;
    CpuTaskPipe pipe;
    ASSERT_EQ(HCCL_SUCCESS, pipe.Init(mem.Layout()));
    pipe.SetLogicDevId(5);

    std::atomic<uint32_t> reportAllCnt{0};
    pipe.SetDfxReporter(TaskDfxReporter{
        []() -> uint64_t {
            return 0;
        },
        [](Hccl::TaskParam&, bool, const TaskDfxCtx&) {},
        [&reportAllCnt]() {
            reportAllCnt.fetch_add(1);
        }});

    DpuSqe sqe{};
    sqe.opKind = DPU_OP_THREAD_NOTIFY_RECORD_TO_NPU;
    sqe.taskId = 7;
    sqe.u.threadNotifyRecordToNpu.notifyId = 9;
    mem.PokeSqElem(0, sqe);
    mem.PokeSqPi(1);

    std::atomic<bool> exited{false};
    std::thread runner([&pipe, &exited]() {
        (void)pipe.Run();
        exited = true;
    });
    ThreadJoiner joiner(runner, [&pipe]() {
        pipe.RequestDestroy();
    });

    ASSERT_TRUE(WaitUntil([&pipe]() {
        return LoadCursor(&pipe.SqMeta()->ci) == 1u;
    }));
    EXPECT_EQ(1u, reportAllCnt.load());

    pipe.RequestDestroy();
    runner.join();
    EXPECT_TRUE(exited.load());
}

TEST_P(TestCpuTaskPipe, Ut_TaskPipe_Run_When_ThreadNotifyRecordToNpuSqeWithoutReporter_Expect_NoCrash)
{
    FakeDputag mem;
    CpuTaskPipe pipe;
    ASSERT_EQ(HCCL_SUCCESS, pipe.Init(mem.Layout()));
    pipe.SetLogicDevId(5);

    DpuSqe sqe{};
    sqe.opKind = DPU_OP_THREAD_NOTIFY_RECORD_TO_NPU;
    sqe.taskId = 7;
    sqe.u.threadNotifyRecordToNpu.notifyId = 9;
    mem.PokeSqElem(0, sqe);
    mem.PokeSqPi(1);

    std::atomic<bool> exited{false};
    std::thread runner([&pipe, &exited]() {
        (void)pipe.Run();
        exited = true;
    });
    ThreadJoiner joiner(runner, [&pipe]() {
        pipe.RequestDestroy();
    });

    // reporter 未注入时上报静默跳过，执行链不受影响
    ASSERT_TRUE(WaitUntil([&pipe]() {
        return LoadCursor(&pipe.SqMeta()->ci) == 1u;
    }));

    pipe.RequestDestroy();
    runner.join();
    EXPECT_TRUE(exited.load());
}

TEST_P(TestCpuTaskPipe, Ut_TaskPipe_Run_When_RecordToDpuSqe_Then_Destroy_Expect_ReportAllOnExit)
{
    FakeDputag mem;
    CpuTaskPipe pipe;
    ASSERT_EQ(HCCL_SUCCESS, pipe.Init(mem.Layout()));

    uint8_t scratch[8] = {0};
    pipe.SetNotifyInfo(sizeof(scratch), scratch);
    std::atomic<uint32_t> reportAllCnt{0};
    std::atomic<bool> destroyFlagSeen{false}; // 冲刷时 destroyFlag 是否仍未清
    pipe.SetDfxReporter(TaskDfxReporter{
        []() -> uint64_t {
            return 0;
        },
        [](Hccl::TaskParam&, bool, const TaskDfxCtx&) {},
        [&reportAllCnt, &pipe, &destroyFlagSeen]() {
            reportAllCnt.fetch_add(1);
            if (pipe.IsDestroyFlagSet()) {
                destroyFlagSeen.store(true);
            }
        }});

    DpuSqe sqe{};
    sqe.opKind = DPU_OP_THREAD_NOTIFY_RECORD_TO_DPU;
    sqe.taskId = 7;
    sqe.u.threadNotifyRecordToDpu.addr = reinterpret_cast<uint64_t>(scratch);
    mem.PokeSqElem(0, sqe);
    mem.PokeSqPi(1);

    std::atomic<bool> exited{false};
    std::thread runner([&pipe, &exited]() {
        (void)pipe.Run();
        exited = true;
    });
    ThreadJoiner joiner(runner, [&pipe]() {
        pipe.RequestDestroy();
    });

    ASSERT_TRUE(WaitUntil([&pipe]() {
        return LoadCursor(&pipe.SqMeta()->ci) == 1u;
    }));
    EXPECT_EQ(0u, reportAllCnt.load()); // 普通任务执行不触发上报

    pipe.RequestDestroy();
    runner.join();
    EXPECT_TRUE(exited.load());
    EXPECT_EQ(1u, reportAllCnt.load());  // 退出前兜底导出
    EXPECT_TRUE(destroyFlagSeen.load()); // 导出先于清标志：否则宿主可能在导出完成前释放 pipe
}

TEST_P(TestCpuTaskPipe, Ut_TaskPipe_Run_When_Abort_Expect_ReportAllOnAbort)
{
    FakeDputag mem;
    CpuTaskPipe pipe;
    ASSERT_EQ(HCCL_SUCCESS, pipe.Init(mem.Layout()));

    uint8_t scratch[8] = {0};
    pipe.SetNotifyInfo(sizeof(scratch), scratch);
    std::atomic<uint32_t> reportAllCnt{0};
    std::atomic<bool> abortFlagSeen{false}; // 冲刷时 abortFlag 是否仍未清
    pipe.SetDfxReporter(TaskDfxReporter{
        []() -> uint64_t {
            return 0;
        },
        [](Hccl::TaskParam&, bool, const TaskDfxCtx&) {},
        [&reportAllCnt, &pipe, &abortFlagSeen]() {
            reportAllCnt.fetch_add(1);
            if (pipe.IsAbortFlagSet()) {
                abortFlagSeen.store(true);
            }
        }});

    DpuSqe sqe{};
    sqe.opKind = DPU_OP_THREAD_NOTIFY_RECORD_TO_DPU;
    sqe.taskId = 7;
    sqe.u.threadNotifyRecordToDpu.addr = reinterpret_cast<uint64_t>(scratch);
    mem.PokeSqElem(0, sqe);
    mem.PokeSqPi(1);

    std::atomic<bool> exited{false};
    std::thread runner([&pipe, &exited]() {
        (void)pipe.Run();
        exited = true;
    });
    ThreadJoiner joiner(runner, [&pipe]() {
        pipe.RequestDestroy();
    });

    ASSERT_TRUE(WaitUntil([&pipe]() {
        return LoadCursor(&pipe.SqMeta()->ci) == 1u;
    }));
    pipe.RequestAbort();
    EXPECT_TRUE(WaitUntil([&reportAllCnt]() {
        return reportAllCnt.load() >= 1u;
    }));
    EXPECT_TRUE(abortFlagSeen.load()); // 导出先于清标志：否则宿主可能在导出完成前释放 pipe
    EXPECT_FALSE(exited.load());       // abort 只清空、不退出轮询

    pipe.RequestDestroy();
    runner.join();
}

TEST_P(TestCpuTaskPipe, Ut_TaskPipe_Run_When_ThreadNotifyRecordToNpuFailed_Expect_InternalCqe)
{
    FakeDputag mem;
    CpuTaskPipe pipe;
    ASSERT_EQ(HCCL_SUCCESS, pipe.Init(mem.Layout()));
    pipe.SetLogicDevId(5);

    std::atomic<uint32_t> reportAllCnt{0};
    pipe.SetDfxReporter(TaskDfxReporter{
        []() -> uint64_t {
            return 0;
        },
        [](Hccl::TaskParam&, bool, const TaskDfxCtx&) {},
        [&reportAllCnt]() {
            reportAllCnt.fetch_add(1);
        }});
    MOCKER(halResourceConfig).stubs().will(returnValue(DRV_ERROR_INNER_ERR));

    DpuSqe sqe{};
    sqe.opKind = DPU_OP_THREAD_NOTIFY_RECORD_TO_NPU;
    sqe.taskId = 7;
    sqe.u.threadNotifyRecordToNpu.notifyId = 9;
    mem.PokeSqElem(0, sqe);
    mem.PokeSqPi(1);

    std::atomic<bool> exited{false};
    std::atomic<int32_t> runRet{0};
    std::thread runner([&pipe, &exited, &runRet]() {
        runRet = static_cast<int32_t>(pipe.Run());
        exited = true;
    });
    ThreadJoiner joiner(runner, [&pipe]() {
        pipe.RequestDestroy();
    });
    ASSERT_TRUE(WaitUntil([&exited]() {
        return exited.load();
    }));
    runner.join();

    EXPECT_EQ(static_cast<int32_t>(HCCL_E_INTERNAL), runRet.load()); // HAL 失败必须转成回执而非静默
    EXPECT_EQ(0u, reportAllCnt.load()); // 失败退出不冲刷，整体导出只挂在 abort/destroy
    EXPECT_EQ(0u, pipe.SqMeta()->ci);
    EXPECT_EQ(1u, pipe.CqMeta()->pi);
    const DpuCqe cqe = mem.PeekCqElem(0);
    EXPECT_EQ(static_cast<int32_t>(HCCL_E_INTERNAL), cqe.hcclErrCode);
    EXPECT_EQ(7u, cqe.taskId);
}

// ==================== CpuTaskPipe：Run 侧 channel 级分派 ====================

TEST_P(TestCpuTaskPipe, Ut_TaskPipe_Run_When_ChannelOpsSqe_Expect_ConsumedWithoutCqe)
{
    FakeDputag mem;
    CpuTaskPipe pipe;
    ASSERT_EQ(HCCL_SUCCESS, pipe.Init(mem.Layout()));

    // 原语真身按句柄解引用 channel 实体，UT 无实体只能全桩死；
    // 各桩 expects(once())：分派错走旁支原语时由 TearDown 的 verify 兜底挂出
    MOCKER(HcommChannelNotifyWaitOnThread).expects(once()).will(returnValue(static_cast<int32_t>(HCCL_SUCCESS)));
    MOCKER(HcommChannelNotifyRecordOnThread).expects(once()).will(returnValue(static_cast<int32_t>(HCCL_SUCCESS)));
    MOCKER(HcommWriteNbiOnThread).expects(once()).will(returnValue(static_cast<int32_t>(HCCL_SUCCESS)));
    MOCKER(HcommWriteWithNotifyNbiOnThread).expects(once()).will(returnValue(static_cast<int32_t>(HCCL_SUCCESS)));
    MOCKER(HcommChannelDrainOnThread).expects(once()).will(returnValue(static_cast<int32_t>(HCCL_SUCCESS)));
    MOCKER(HcommChannelFenceOnThread).expects(once()).will(returnValue(static_cast<int32_t>(HCCL_SUCCESS)));
    MOCKER(&Hccl::FlushManager::Flush).expects(once()).will(returnValue(HCCL_SUCCESS));

    // 7 个 channel 级分支一次喂齐：channelHandle 已下沉为各变体首字段（union 同偏移）
    const ChannelHandle channel = 0x3000ULL;
    auto pokeChannelSqe = [&mem, channel](uint32_t slot, DpuOpKind opKind, uint32_t taskId) {
        DpuSqe sqe{};
        sqe.opKind = opKind;
        sqe.taskId = taskId;
        sqe.u.channelNotifyWait.channelHandle = channel;
        mem.PokeSqElem(slot, sqe);
    };
    pokeChannelSqe(0, DPU_OP_CHANNEL_NOTIFY_WAIT, 11);
    pokeChannelSqe(1, DPU_OP_CHANNEL_NOTIFY_RECORD, 12);
    pokeChannelSqe(2, DPU_OP_CHANNEL_WRITE_WITH_NOTIFY_NBI, 13);
    pokeChannelSqe(3, DPU_OP_CHANNEL_DRAIN, 14);
    pokeChannelSqe(4, DPU_OP_CHANNEL_FENCE, 15);
    pokeChannelSqe(5, DPU_OP_COMM_FENCE, 16);
    pokeChannelSqe(6, DPU_OP_CHANNEL_WRITE_NBI, 17);
    mem.PokeSqPi(7);

    std::atomic<bool> exited{false};
    std::thread runner([&pipe, &exited]() {
        (void)pipe.Run();
        exited = true;
    });

    ASSERT_TRUE(WaitUntil([&pipe]() {
        return pipe.SqMeta()->ci == 7u;
    }));
    EXPECT_EQ(0u, pipe.CqMeta()->pi); // 成功路径不产生 CQE
    EXPECT_FALSE(exited.load());      // 全部消费后不退出，继续等host驱动

    pipe.RequestDestroy();
    runner.join();
    EXPECT_TRUE(exited.load());
}

TEST_P(TestCpuTaskPipe, Ut_TaskPipe_Run_When_WriteReduceAgain_Expect_RetryWithoutExit)
{
    FakeDputag mem;
    CpuTaskPipe pipe;
    ASSERT_EQ(HCCL_SUCCESS, pipe.Init(mem.Layout()));

    // 宿主侧 SQ 打满时 inline-reduce 返回 HCCL_E_AGAIN（本次未下发、可重放），
    // RunLoop 必须先 drain 回收 WQE 再重放当前 SQE，而不是回执失败并退出轮询
    MOCKER(HcommChannelDrainOnThread).stubs().will(returnValue(static_cast<int32_t>(HCCL_SUCCESS)));
    MOCKER(HcommWriteReduceWithNotifyOnThread)
        .expects(exactly(2))
        .will(returnValue(static_cast<int32_t>(HCCL_E_AGAIN)))
        .then(returnValue(static_cast<int32_t>(HCCL_SUCCESS)));

    DpuSqe sqe{};
    sqe.opKind = DPU_OP_CHANNEL_WRITE_REDUCE_WITH_NOTIFY;
    sqe.taskId = 21;
    sqe.u.channelWriteReduceWithNotify.channelHandle = 0x3000ULL;
    mem.PokeSqElem(0, sqe);
    mem.PokeSqPi(1);

    std::atomic<bool> exited{false};
    std::thread runner([&pipe, &exited]() {
        (void)pipe.Run();
        exited = true;
    });
    ThreadJoiner joiner(runner, [&pipe]() {
        pipe.RequestDestroy();
    });

    ASSERT_TRUE(WaitUntil([&pipe]() {
        return pipe.SqMeta()->ci == 1u;
    }));
    EXPECT_EQ(0u, pipe.CqMeta()->pi); // E_AGAIN 不得回执失败 CQE
    EXPECT_FALSE(exited.load());      // 管道线程不得退出

    pipe.RequestDestroy();
    runner.join();
    EXPECT_TRUE(exited.load());
}

TEST_P(TestCpuTaskPipe, Ut_TaskPipe_Run_When_WriteNbiAgain_Expect_RetryWithoutExit)
{
    FakeDputag mem;
    CpuTaskPipe pipe;
    ASSERT_EQ(HCCL_SUCCESS, pipe.Init(mem.Layout()));

    // 宿主侧 SQ 打满时 channel write 返回 HCCL_E_AGAIN（本次未下发、可重放），
    // RunLoop 必须先 drain 回收 WQE 再重放当前 SQE，而不是回执失败并退出轮询
    MOCKER(HcommChannelDrainOnThread).stubs().will(returnValue(static_cast<int32_t>(HCCL_SUCCESS)));
    MOCKER(HcommWriteNbiOnThread)
        .expects(exactly(2))
        .will(returnValue(static_cast<int32_t>(HCCL_E_AGAIN)))
        .then(returnValue(static_cast<int32_t>(HCCL_SUCCESS)));

    DpuSqe sqe{};
    sqe.opKind = DPU_OP_CHANNEL_WRITE_NBI;
    sqe.taskId = 23;
    sqe.u.channelWrite.channelHandle = 0x4000ULL;
    mem.PokeSqElem(0, sqe);
    mem.PokeSqPi(1);

    std::atomic<bool> exited{false};
    std::thread runner([&pipe, &exited]() {
        (void)pipe.Run();
        exited = true;
    });
    ThreadJoiner joiner(runner, [&pipe]() {
        pipe.RequestDestroy();
    });

    ASSERT_TRUE(WaitUntil([&pipe]() {
        return pipe.SqMeta()->ci == 1u;
    }));
    EXPECT_EQ(0u, pipe.CqMeta()->pi); // E_AGAIN 不得回执失败 CQE
    EXPECT_FALSE(exited.load());      // 管道线程不得退出

    pipe.RequestDestroy();
    runner.join();
    EXPECT_TRUE(exited.load());
}

// WQ 被 drain 也回收不了的 WR 持续占满（drain 成功但写规约恒 E_AGAIN）：
// 重放必须有上界，超界后回执失败 CQE 并退出，不能永久自旋
TEST_P(TestCpuTaskPipe, Ut_TaskPipe_Run_When_WriteReduceAgainPersist_Expect_BoundedRetryThenErrorCqe)
{
    FakeDputag mem;
    CpuTaskPipe pipe;
    ASSERT_EQ(HCCL_SUCCESS, pipe.Init(mem.Layout()));

    MOCKER(HcommChannelDrainOnThread).stubs().will(returnValue(static_cast<int32_t>(HCCL_SUCCESS)));
    // 首次 + 上界次重放，共 DPU_AGAIN_MAX_DRAIN_RETRY + 1 次；exactly 同时锁住"不越界重放"
    MOCKER(HcommWriteReduceWithNotifyOnThread)
        .expects(exactly(static_cast<int>(DPU_AGAIN_MAX_DRAIN_RETRY + 1U)))
        .will(returnValue(static_cast<int32_t>(HCCL_E_AGAIN)));

    pipe.SetDpuStreamId(6);
    DpuSqe sqe{};
    sqe.opKind = DPU_OP_CHANNEL_WRITE_REDUCE_WITH_NOTIFY;
    sqe.taskId = 22;
    sqe.u.channelWriteReduceWithNotify.channelHandle = 0x3000ULL;
    mem.PokeSqElem(0, sqe);
    mem.PokeSqPi(1);

    std::atomic<bool> exited{false};
    std::atomic<int32_t> runRet{0};
    std::thread runner([&pipe, &exited, &runRet]() {
        runRet = static_cast<int32_t>(pipe.Run());
        exited = true;
    });

    ASSERT_TRUE(WaitUntil([&exited]() {
        return exited.load();
    }));
    runner.join();

    EXPECT_EQ(static_cast<int32_t>(HCCL_E_AGAIN), runRet.load());
    EXPECT_EQ(0u, pipe.SqMeta()->ci); // 失败格不消费：SQ 停在出错现场
    EXPECT_EQ(1u, pipe.CqMeta()->pi); // 有界重放耗尽后仍要回执
    const DpuCqe cqe = mem.PeekCqElem(0);
    EXPECT_EQ(static_cast<int32_t>(HCCL_E_AGAIN), cqe.hcclErrCode);
    EXPECT_EQ(22u, cqe.taskId);
    EXPECT_EQ(6u, cqe.streamId);
}

TEST_P(TestCpuTaskPipe, Ut_TaskPipe_Run_When_ChannelNotifyWaitFailed_Expect_InternalCqe)
{
    FakeDputag mem;
    CpuTaskPipe pipe;
    ASSERT_EQ(HCCL_SUCCESS, pipe.Init(mem.Layout()));

    MOCKER(HcommChannelNotifyWaitOnThread).stubs().will(returnValue(static_cast<int32_t>(HCCL_E_INTERNAL)));

    DpuSqe sqe{};
    sqe.opKind = DPU_OP_CHANNEL_NOTIFY_WAIT;
    sqe.taskId = 11;
    sqe.u.channelNotifyWait.channelHandle = 0x3000ULL;
    sqe.u.channelNotifyWait.notifyIdx = 5;
    sqe.u.channelNotifyWait.timeOut = 9;
    RunSqeExpectErrorCqe(mem, pipe, sqe, HCCL_E_INTERNAL);
}

// channel 任务失败回执：注入了 DFX 映射出口时 CQE 带映射的 stream id，验证不回退管道 stream id
TEST_P(TestCpuTaskPipe, Ut_TaskPipe_Run_When_ChannelDfxIdMapped_Expect_CqeUsesMappedId)
{
    FakeDputag mem;
    CpuTaskPipe pipe;
    ASSERT_EQ(HCCL_SUCCESS, pipe.Init(mem.Layout()));
    pipe.SetDfxReporter(TaskDfxReporter{
        []() -> uint64_t {
            return 0;
        },
        [](Hccl::TaskParam&, bool, const TaskDfxCtx&) {}, []() {},
        [](uint64_t) -> uint32_t {
            return 99u;
        },
        [](uint32_t dfxId) -> uint32_t {
            return dfxId == 99u ? 1u : dfxId;
        }});
    MOCKER(HcommChannelNotifyWaitOnThread).stubs().will(returnValue(static_cast<int32_t>(HCCL_E_INTERNAL)));

    DpuSqe sqe{};
    sqe.opKind = DPU_OP_CHANNEL_NOTIFY_WAIT;
    sqe.taskId = 11;
    sqe.u.channelNotifyWait.channelHandle = 0x3000ULL;
    sqe.u.channelNotifyWait.notifyIdx = 5;
    sqe.u.channelNotifyWait.timeOut = 9;
    pipe.SetDpuStreamId(6);
    mem.PokeSqElem(0, sqe);
    mem.PokeSqPi(1);

    std::atomic<bool> exited{false};
    std::thread runner([&pipe, &exited]() {
        (void)pipe.Run();
        exited = true;
    });
    ASSERT_TRUE(WaitUntil([&exited]() {
        return exited.load();
    }));
    runner.join();

    EXPECT_EQ(99u, mem.PeekCqElem(0).streamId);
    EXPECT_EQ(1u, pipe.ConvertToReportDfxId(99u));
}

// 映射出口返回无效值时回退管道流号
TEST_P(TestCpuTaskPipe, Ut_TaskPipe_Run_When_ChannelDfxIdUnmapped_Expect_CqeUsesPipeStreamId)
{
    FakeDputag mem;
    CpuTaskPipe pipe;
    ASSERT_EQ(HCCL_SUCCESS, pipe.Init(mem.Layout()));
    pipe.SetDfxReporter(TaskDfxReporter{
        []() -> uint64_t {
            return 0;
        },
        [](Hccl::TaskParam&, bool, const TaskDfxCtx&) {}, []() {},
        [](uint64_t) -> uint32_t {
            return TASK_DFX_INVALID_STREAM_ID;
        }});
    MOCKER(HcommChannelNotifyWaitOnThread).stubs().will(returnValue(static_cast<int32_t>(HCCL_E_INTERNAL)));

    DpuSqe sqe{};
    sqe.opKind = DPU_OP_CHANNEL_NOTIFY_WAIT;
    sqe.taskId = 11;
    sqe.u.channelNotifyWait.channelHandle = 0x3000ULL;
    sqe.u.channelNotifyWait.notifyIdx = 5;
    sqe.u.channelNotifyWait.timeOut = 9;
    pipe.SetDpuStreamId(6);
    mem.PokeSqElem(0, sqe);
    mem.PokeSqPi(1);

    std::atomic<bool> exited{false};
    std::thread runner([&pipe, &exited]() {
        (void)pipe.Run();
        exited = true;
    });
    ASSERT_TRUE(WaitUntil([&exited]() {
        return exited.load();
    }));
    runner.join();

    EXPECT_EQ(6u, mem.PeekCqElem(0).streamId);
}

TEST_P(TestCpuTaskPipe, Ut_TaskPipe_Run_When_ChannelNotifyRecordFailed_Expect_InternalCqe)
{
    FakeDputag mem;
    CpuTaskPipe pipe;
    ASSERT_EQ(HCCL_SUCCESS, pipe.Init(mem.Layout()));

    MOCKER(HcommChannelNotifyRecordOnThread).stubs().will(returnValue(static_cast<int32_t>(HCCL_E_INTERNAL)));

    DpuSqe sqe{};
    sqe.opKind = DPU_OP_CHANNEL_NOTIFY_RECORD;
    sqe.taskId = 12;
    sqe.u.channelNotifyRecord.channelHandle = 0x3000ULL;
    sqe.u.channelNotifyRecord.notifyIdx = 5;
    RunSqeExpectErrorCqe(mem, pipe, sqe, HCCL_E_INTERNAL);
}

// NotifyRecord 的 E_AGAIN 可能发生在部分 QP 已下发之后，不具备重放安全性，
// 必须保持失败回执语义，不能像 write-reduce 那样重放当前 SQE
TEST_P(TestCpuTaskPipe, Ut_TaskPipe_Run_When_ChannelNotifyRecordAgain_Expect_ErrorCqeNotReplay)
{
    FakeDputag mem;
    CpuTaskPipe pipe;
    ASSERT_EQ(HCCL_SUCCESS, pipe.Init(mem.Layout()));

    // once() 同时锁住"不重放"：若 RunLoop 重放，第二次调用会打破 mock 预期
    MOCKER(HcommChannelNotifyRecordOnThread).expects(once()).will(returnValue(static_cast<int32_t>(HCCL_E_AGAIN)));

    DpuSqe sqe{};
    sqe.opKind = DPU_OP_CHANNEL_NOTIFY_RECORD;
    sqe.taskId = 12;
    sqe.u.channelNotifyRecord.channelHandle = 0x3000ULL;
    sqe.u.channelNotifyRecord.notifyIdx = 5;
    RunSqeExpectErrorCqe(mem, pipe, sqe, HCCL_E_AGAIN);
}

TEST_P(TestCpuTaskPipe, Ut_TaskPipe_Run_When_ChannelWriteWithNotifyNbiFailed_Expect_InternalCqe)
{
    FakeDputag mem;
    CpuTaskPipe pipe;
    ASSERT_EQ(HCCL_SUCCESS, pipe.Init(mem.Layout()));

    MOCKER(HcommWriteWithNotifyNbiOnThread).stubs().will(returnValue(static_cast<int32_t>(HCCL_E_INTERNAL)));

    DpuSqe sqe{};
    sqe.opKind = DPU_OP_CHANNEL_WRITE_WITH_NOTIFY_NBI;
    sqe.taskId = 13;
    sqe.u.channelWriteWithNotify.channelHandle = 0x3000ULL;
    sqe.u.channelWriteWithNotify.dstAddr = 0x1000ULL;
    sqe.u.channelWriteWithNotify.srcAddr = 0x2000ULL;
    sqe.u.channelWriteWithNotify.len = 64;
    sqe.u.channelWriteWithNotify.notifyIdx = 5;
    RunSqeExpectErrorCqe(mem, pipe, sqe, HCCL_E_INTERNAL);
}

TEST_P(TestCpuTaskPipe, Ut_TaskPipe_Run_When_ChannelWriteNbiFailed_Expect_InternalCqe)
{
    FakeDputag mem;
    CpuTaskPipe pipe;
    ASSERT_EQ(HCCL_SUCCESS, pipe.Init(mem.Layout()));

    MOCKER(HcommWriteNbiOnThread).stubs().will(returnValue(static_cast<int32_t>(HCCL_E_INTERNAL)));

    DpuSqe sqe{};
    sqe.opKind = DPU_OP_CHANNEL_WRITE_NBI;
    sqe.taskId = 17;
    sqe.u.channelWrite.channelHandle = 0x3000ULL;
    sqe.u.channelWrite.dstAddr = 0x1000ULL;
    sqe.u.channelWrite.srcAddr = 0x2000ULL;
    sqe.u.channelWrite.len = 64;
    RunSqeExpectErrorCqe(mem, pipe, sqe, HCCL_E_INTERNAL);
}

TEST_P(TestCpuTaskPipe, Ut_TaskPipe_Run_When_ChannelDrainFailed_Expect_InternalCqe)
{
    FakeDputag mem;
    CpuTaskPipe pipe;
    ASSERT_EQ(HCCL_SUCCESS, pipe.Init(mem.Layout()));

    MOCKER(HcommChannelDrainOnThread).stubs().will(returnValue(static_cast<int32_t>(HCCL_E_INTERNAL)));

    DpuSqe sqe{};
    sqe.opKind = DPU_OP_CHANNEL_DRAIN;
    sqe.taskId = 14;
    sqe.u.channelDrainOrFence.channelHandle = 0x3000ULL;
    RunSqeExpectErrorCqe(mem, pipe, sqe, HCCL_E_INTERNAL);
}

TEST_P(TestCpuTaskPipe, Ut_TaskPipe_Run_When_ChannelFenceFailed_Expect_InternalCqe)
{
    FakeDputag mem;
    CpuTaskPipe pipe;
    ASSERT_EQ(HCCL_SUCCESS, pipe.Init(mem.Layout()));

    MOCKER(HcommChannelFenceOnThread).stubs().will(returnValue(static_cast<int32_t>(HCCL_E_INTERNAL)));

    DpuSqe sqe{};
    sqe.opKind = DPU_OP_CHANNEL_FENCE;
    sqe.taskId = 15;
    sqe.u.channelDrainOrFence.channelHandle = 0x3000ULL;
    RunSqeExpectErrorCqe(mem, pipe, sqe, HCCL_E_INTERNAL);
}

TEST_P(TestCpuTaskPipe, Ut_TaskPipe_Run_When_CommFenceFailed_Expect_InternalCqe)
{
    FakeDputag mem;
    CpuTaskPipe pipe;
    ASSERT_EQ(HCCL_SUCCESS, pipe.Init(mem.Layout()));

    MOCKER(&Hccl::FlushManager::Flush).stubs().will(returnValue(HCCL_E_INTERNAL));

    DpuSqe sqe{};
    sqe.opKind = DPU_OP_COMM_FENCE;
    sqe.taskId = 16;
    RunSqeExpectErrorCqe(mem, pipe, sqe, HCCL_E_INTERNAL);
}

// ==================== CpuDeviceSqSubmitter：SQ 生产侧（数据面填 SQE，本接口入队） ====================

// 每个用例先 pipe.Init：它清零两页元数据，这正是host在投递名片之前的动作，
// 之后 submitter.Init 读到的初始 pi 才是 0 而不是假半区的 0xAA
TEST_P(TestCpuTaskPipe, Ut_SqSubmitter_Init_When_DescInvalid_Expect_Para)
{
    FakeDputag mem;
    CpuTaskPipe pipe;
    ASSERT_EQ(HCCL_SUCCESS, pipe.Init(mem.Layout()));

    CpuDeviceSqSubmitter submitter;
    EXPECT_FALSE(submitter.IsInited());
    // 未 Init 就提交：给调用方一次明确的失败，而不是往野地址里写
    DpuSqe sqe{};
    uint32_t taskId = 0;
    EXPECT_EQ(HCCL_E_INTERNAL, submitter.Submit(sqe, taskId));

    QueueDescriptor bad{};
    EXPECT_EQ(HCCL_E_PARA, submitter.Init(bad)); // 全 0 名片

    bad = mem.SqDesc();
    bad.elemSize = DPU_CQE_SIZE + 1U; // 元素宽度与布局契约不一致
    EXPECT_EQ(HCCL_E_PARA, submitter.Init(bad));

    bad = mem.SqDesc();
    bad.depth = 1000U; // 非 2 的幂：取模环撑不住
    EXPECT_EQ(HCCL_E_PARA, submitter.Init(bad));

    EXPECT_FALSE(submitter.IsInited());

    ASSERT_EQ(HCCL_SUCCESS, submitter.Init(mem.SqDesc()));
    EXPECT_TRUE(submitter.IsInited());
    EXPECT_EQ(mem.SqDesc().base, submitter.GetSqDesc().base);
}

TEST_P(TestCpuTaskPipe, Ut_SqSubmitter_Submit_When_Normal_Expect_ElemWrittenAndPiAdvanced)
{
    FakeDputag mem;
    CpuTaskPipe pipe;
    ASSERT_EQ(HCCL_SUCCESS, pipe.Init(mem.Layout()));

    CpuDeviceSqSubmitter submitter;
    ASSERT_EQ(HCCL_SUCCESS, submitter.Init(mem.SqDesc()));
    EXPECT_EQ(0u, pipe.SqMeta()->pi);

    DpuSqe first{};
    first.opKind = DPU_OP_CHANNEL_WRITE;
    first.taskId = 0xFFFFFFFFU; // 调用方填的一律作废：身份由本接口盖章
    first.u.channelWrite.dstAddr = 0x1234U;
    first.u.channelWrite.len = 0x99U;
    uint32_t taskId = 0xFFFFFFFFU;
    ASSERT_EQ(HCCL_SUCCESS, submitter.Submit(first, taskId));

    EXPECT_EQ(0u, taskId); // 从 0 起连续分配
    EXPECT_EQ(1u, pipe.SqMeta()->pi);
    const DpuSqe got = mem.PeekSqElem(0);
    EXPECT_EQ(static_cast<uint16_t>(DPU_OP_CHANNEL_WRITE), got.opKind);
    EXPECT_EQ(0u, got.taskId);
    EXPECT_EQ(DPU_NOTIFY_ID_INVALID, got.cpuWaitAicpuNotifyId); // 尚未注册算子信息
    EXPECT_EQ(0x1234U, got.u.channelWrite.dstAddr);
    EXPECT_EQ(0x99U, got.u.channelWrite.len);

    DpuSqe second{};
    second.opKind = DPU_OP_CHANNEL_READ;
    ASSERT_EQ(HCCL_SUCCESS, submitter.Submit(second, taskId));
    EXPECT_EQ(1u, taskId);
    EXPECT_EQ(2u, pipe.SqMeta()->pi);
    EXPECT_EQ(static_cast<uint16_t>(DPU_OP_CHANNEL_READ), mem.PeekSqElem(1).opKind);
}

TEST_P(TestCpuTaskPipe, Ut_SqSubmitter_Submit_When_RingFull_Expect_Timeout)
{
    FakeDputag mem;
    CpuTaskPipe pipe;
    ASSERT_EQ(HCCL_SUCCESS, pipe.Init(mem.Layout()));
    // 满判据牺牲一格：在途 depth-1 条即视为满，此时 pi 已到 ci + depth - 1
    const uint32_t depth = ActiveLayout().sqDepth;
    mem.PokeSqCi(0);
    mem.PokeSqPi(depth - 1U);

    CpuDeviceSqSubmitter submitter;
    ASSERT_EQ(HCCL_SUCCESS, submitter.Init(mem.SqDesc()));

    DpuSqe sqe{};
    uint32_t taskId = 0xFFFFFFFFU;
    EXPECT_EQ(HCCL_E_TIMEOUT, submitter.Submit(sqe, taskId, 0)); // timeOutMs = 0：只探查一次
    EXPECT_EQ(depth - 1U, pipe.SqMeta()->pi);                    // 队列满不动 pi，也不占 taskId
    EXPECT_EQ(0xFFFFFFFFU, taskId);

    // 对端放走一格后立刻可入队
    mem.PokeSqCi(1);
    ASSERT_EQ(HCCL_SUCCESS, submitter.Submit(sqe, taskId, 0));
    EXPECT_EQ(depth, pipe.SqMeta()->pi); // 放行一格后 pi = depth - 1 + 1
    EXPECT_EQ(0u, taskId);
}

TEST_P(TestCpuTaskPipe, Ut_IsDispatchFailureRecoverable_When_NotSupport_Expect_True)
{
    EXPECT_TRUE(IsDispatchFailureRecoverable(HCCL_E_NOT_SUPPORT));
}

TEST_P(TestCpuTaskPipe, Ut_IsDispatchFailureRecoverable_When_Internal_Expect_False)
{
    EXPECT_FALSE(IsDispatchFailureRecoverable(HCCL_E_INTERNAL));
}

TEST_P(TestCpuTaskPipe, Ut_CalcSqFullTimeoutMs_When_Zero_Expect_Unlimited)
{
    EXPECT_EQ(UINT32_MAX, CalcSqFullTimeoutMs(0U));
}

TEST_P(TestCpuTaskPipe, Ut_CalcSqFullTimeoutMs_When_NormalSeconds_Expect_MilliSeconds)
{
    EXPECT_EQ(1856000U, CalcSqFullTimeoutMs(1856U));
}

TEST_P(TestCpuTaskPipe, Ut_CalcSqFullTimeoutMs_When_Overflow_Expect_ClampToMax)
{
    EXPECT_EQ(UINT32_MAX, CalcSqFullTimeoutMs(UINT32_MAX));
}

TEST_P(TestCpuTaskPipe, Ut_SqSubmitter_When_ProducerConsumer_Expect_SameSlotIndex)
{
    FakeDputag mem;
    CpuTaskPipe pipe;
    ASSERT_EQ(HCCL_SUCCESS, pipe.Init(mem.Layout()));

    CpuDeviceSqSubmitter submitter;
    ASSERT_EQ(HCCL_SUCCESS, submitter.Init(mem.SqDesc()));

    uint8_t scratch[8] = {0};
    pipe.SetNotifyInfo(sizeof(scratch), scratch);
    DpuSqe sqe{};
    sqe.opKind = DPU_OP_THREAD_NOTIFY_RECORD_TO_DPU;
    sqe.u.threadNotifyRecordToDpu.addr = reinterpret_cast<uint64_t>(scratch);
    uint32_t taskId = 0;
    ASSERT_EQ(HCCL_SUCCESS, submitter.Submit(sqe, taskId));
    EXPECT_EQ(0u, taskId);
    // 生产侧按 pi % depth 落格、消费侧按 ci % depth 取格：两侧对同一条任务的定位必须落在同一格
    EXPECT_EQ(1u, pipe.SqMeta()->pi);
    EXPECT_EQ(0u, pipe.SqMeta()->ci);
    EXPECT_EQ(0u, mem.PeekSqElem(0u).taskId);

    std::atomic<bool> exited{false};
    std::thread runner([&pipe, &exited]() {
        (void)pipe.Run();
        exited = true;
    });
    const bool consumed = WaitUntil([&pipe]() {
        return LoadCursor(&pipe.SqMeta()->ci) == 1u;
    });
    EXPECT_TRUE(consumed);
    EXPECT_FALSE(exited.load()); // 取走一条不退出，继续等host驱动
    pipe.RequestDestroy();
    runner.join();
    EXPECT_TRUE(exited.load());
}

namespace {
constexpr uint32_t WRAP_CONSUME_NUM = 4U; // 绕回消费段待消费格数：depth-2 / depth-1 / 0 / 1

// 构造一条 local copy SQE（taskId 默认 0）
DpuSqe MakeLocalCopySqe(uint64_t dst, uint64_t src, uint32_t len, uint32_t taskId = 0)
{
    DpuSqe sqe{};
    sqe.opKind = DPU_OP_LOCAL_COPY;
    sqe.taskId = taskId;
    sqe.u.localCopy.dst = dst;
    sqe.u.localCopy.src = src;
    sqe.u.localCopy.len = len;
    return sqe;
}

// 生产侧单次提交：ci/pi 取指定值时提交一条 local copy，核对 pi 推进一格且整格落在 pi % depth
void SubmitLocalCopyAt(uint32_t depth, uint32_t ci, uint32_t pi)
{
    uint8_t srcBuf[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    uint8_t dstBuf[sizeof(srcBuf)] = {0};
    FakeDputag mem;
    CpuTaskPipe pipe;
    ASSERT_EQ(HCCL_SUCCESS, pipe.Init(mem.Layout()));
    mem.PokeSqCi(ci);
    mem.PokeSqPi(pi);

    CpuDeviceSqSubmitter submitter;
    ASSERT_EQ(HCCL_SUCCESS, submitter.Init(mem.SqDesc()));

    DpuSqe sqe
        = MakeLocalCopySqe(reinterpret_cast<uint64_t>(dstBuf), reinterpret_cast<uint64_t>(srcBuf), sizeof(srcBuf));
    uint32_t taskId = 0xFFFFFFFFU;
    ASSERT_EQ(HCCL_SUCCESS, submitter.Submit(sqe, taskId, 0));
    EXPECT_EQ(0u, taskId);

    // 写侧：pi +1、ci 不动；整格落在 slot = pi % depth（depth-1 的下一格即 slot 0）
    EXPECT_EQ(pi + 1U, LoadCursor(&pipe.SqMeta()->pi));
    EXPECT_EQ(ci, LoadCursor(&pipe.SqMeta()->ci));
    const DpuSqe written = mem.PeekSqElem(pi % depth);
    EXPECT_EQ(static_cast<uint16_t>(DPU_OP_LOCAL_COPY), written.opKind);
    EXPECT_EQ(0u, written.taskId);
    EXPECT_EQ(reinterpret_cast<uint64_t>(dstBuf), written.u.localCopy.dst);
}

// 非零基准的满判据：pi - ci == depth - 1 时 Submit 超时且不占 taskId，ci 放行一格后恢复可提交
void VerifyRingFullAtNonZeroBase(uint32_t depth)
{
    uint8_t srcBuf[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    uint8_t dstBuf[sizeof(srcBuf)] = {0};
    FakeDputag mem;
    CpuTaskPipe pipe;
    ASSERT_EQ(HCCL_SUCCESS, pipe.Init(mem.Layout()));

    const uint32_t ci = depth - 2U;
    const uint32_t pi = ci + depth - 1U; // pi - ci == depth - 1，且基准已在第二轮附近
    mem.PokeSqCi(ci);
    mem.PokeSqPi(pi);

    CpuDeviceSqSubmitter submitter;
    ASSERT_EQ(HCCL_SUCCESS, submitter.Init(mem.SqDesc()));

    DpuSqe sqe
        = MakeLocalCopySqe(reinterpret_cast<uint64_t>(dstBuf), reinterpret_cast<uint64_t>(srcBuf), sizeof(srcBuf));
    uint32_t taskId = 0xFFFFFFFFU;
    EXPECT_EQ(HCCL_E_TIMEOUT, submitter.Submit(sqe, taskId, 0));
    EXPECT_EQ(0xFFFFFFFFU, taskId); // 满时连 taskId 都不占
    EXPECT_EQ(pi, LoadCursor(&pipe.SqMeta()->pi));
    EXPECT_EQ(ci, LoadCursor(&pipe.SqMeta()->ci));

    // 消费侧放行一格（ci + 1）后不再满：写进 slot = pi % depth
    mem.PokeSqCi(ci + 1U);
    ASSERT_EQ(HCCL_SUCCESS, submitter.Submit(sqe, taskId, 0));
    EXPECT_EQ(0u, taskId);
    EXPECT_EQ(pi + 1U, LoadCursor(&pipe.SqMeta()->pi));
    EXPECT_EQ(ci + 1U, LoadCursor(&pipe.SqMeta()->ci));
    EXPECT_EQ(0u, mem.PeekSqElem(pi % depth).taskId);
    EXPECT_EQ(reinterpret_cast<uint64_t>(dstBuf), mem.PeekSqElem(pi % depth).u.localCopy.dst);
}

// 消费侧铺格：memset 清空 SQ 元素区（未写格 opKind=0，读错格会走 default 暴露），再按 ci % depth 绕回铺格
void PrepareWrapConsumeSqes(FakeDputag& mem, uint32_t depth, uint32_t ci, uint8_t dst[][8], uint8_t payload[][8])
{
    memset(reinterpret_cast<void*>(mem.Layout().sqElem), 0, static_cast<size_t>(depth) * DPU_SQE_SIZE);
    memset(dst, 0, WRAP_CONSUME_NUM * 8U);
    for (uint32_t k = 0; k < WRAP_CONSUME_NUM; ++k) {
        for (uint32_t b = 0; b < 8; ++b) {
            payload[k][b] = static_cast<uint8_t>(0x10U * k + b + 1U);
        }
        mem.PokeSqElem(
            (ci + k) % depth,
            MakeLocalCopySqe(reinterpret_cast<uint64_t>(dst[k]), reinterpret_cast<uint64_t>(payload[k]), 8, ci + k));
    }
    mem.PokeSqCi(ci);
    mem.PokeSqPi(ci + WRAP_CONSUME_NUM);
}

// 消费侧：ci 从 depth-2 起逐格消费，核对按 ci % depth 绕回取格、pi 不变且无 CQE
void VerifyConsumeWrapBoundary(uint32_t depth)
{
    FakeDputag mem;
    CpuTaskPipe pipe;
    ASSERT_EQ(HCCL_SUCCESS, pipe.Init(mem.Layout()));

    const uint32_t ci = depth - 2U;
    uint8_t payload[WRAP_CONSUME_NUM][8];
    uint8_t dst[WRAP_CONSUME_NUM][8];
    PrepareWrapConsumeSqes(mem, depth, ci, dst, payload);

    std::atomic<bool> exited{false};
    std::thread runner([&pipe, &exited]() {
        (void)pipe.Run();
        exited = true;
    });
    const bool drained = WaitUntil([&pipe, ci]() {
        return LoadCursor(&pipe.SqMeta()->ci) == ci + WRAP_CONSUME_NUM;
    });
    pipe.RequestDestroy();
    runner.join();
    EXPECT_TRUE(exited.load());
    ASSERT_TRUE(drained);

    // 消费侧：ci 逐格推进 N 格，pi 不变；每个 ci 取到的都是 ci % depth 那格
    EXPECT_EQ(ci + WRAP_CONSUME_NUM, LoadCursor(&pipe.SqMeta()->ci));
    EXPECT_EQ(ci + WRAP_CONSUME_NUM, LoadCursor(&pipe.SqMeta()->pi));
    EXPECT_EQ(0u, LoadCursor(&pipe.CqMeta()->pi)); // 全部成功，无 CQE
    for (uint32_t k = 0; k < WRAP_CONSUME_NUM; ++k) {
        EXPECT_EQ(0, memcmp(dst[k], payload[k], 8));
    }
}
} // namespace

TEST_P(TestCpuTaskPipe, Ut_Sq_WrapBoundary_When_PiCiNearDepth_Expect_SlotAndCursor)
{
    const uint32_t depth = ActiveLayout().sqDepth; // 当前档位队列深度：UB 65536 / PCIE 1024

    // 生产侧：ci/pi 落在 depth-2..depth+1，Submit 后 pi 推进一格且整格落在 pi % depth
    SubmitLocalCopyAt(depth, depth - 2U, depth - 2U); // 未绕回：写 slot depth-2
    SubmitLocalCopyAt(depth, depth - 1U, depth - 1U); // 末格：写 slot depth-1
    SubmitLocalCopyAt(depth, depth, depth);           // 第二轮起点：绕过 depth 回到 slot 0
    SubmitLocalCopyAt(depth, depth + 1U, depth + 1U); // 第二轮第二格：写 slot 1

    VerifyRingFullAtNonZeroBase(depth); // 生产侧满判据：非零基准、pi - ci == depth - 1
    VerifyConsumeWrapBoundary(depth);   // 消费侧：ci 依次取 depth-2/depth-1/depth/depth+1
}

TEST_P(TestCpuTaskPipe, Ut_Sq_Layout_When_PiAtDepth_Expect_HalfBlockAndWrap)
{
    const DpuTagLayoutSpec& spec = ActiveLayout();
    const uint32_t depth = spec.sqDepth;
    FakeDputag mem; // 默认按当前参数档位构造
    CpuTaskPipe pipe;
    ASSERT_EQ(HCCL_SUCCESS, pipe.Init(mem.Layout()));
    EXPECT_EQ(depth, pipe.SqMeta()->depth);
    // 半区起点：UB 档 CQ 紧贴 SQ 元素区末尾（无保留位），PCIE 档仍是 128KB 旧边界
    EXPECT_EQ(mem.Layout().sqMeta + spec.sqHalfBytes, mem.Layout().cqMeta);

    // 从末格 depth-1 开始：写 slot depth-1（pi depth-1 -> depth），再写一格应绕回 slot 0（pi depth -> depth+1）
    mem.PokeSqCi(depth - 1U);
    mem.PokeSqPi(depth - 1U);
    CpuDeviceSqSubmitter submitter;
    ASSERT_EQ(HCCL_SUCCESS, submitter.Init(mem.SqDesc()));

    uint8_t srcBuf[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    uint8_t dstBuf[sizeof(srcBuf)] = {0};
    DpuSqe sqe{};
    sqe.opKind = DPU_OP_LOCAL_COPY;
    sqe.u.localCopy.dst = reinterpret_cast<uint64_t>(dstBuf);
    sqe.u.localCopy.src = reinterpret_cast<uint64_t>(srcBuf);
    sqe.u.localCopy.len = sizeof(srcBuf);

    uint32_t taskId = 0xFFFFFFFFU;
    ASSERT_EQ(HCCL_SUCCESS, submitter.Submit(sqe, taskId, 0));
    EXPECT_EQ(0u, taskId);
    EXPECT_EQ(depth, LoadCursor(&pipe.SqMeta()->pi));
    EXPECT_EQ(0u, mem.PeekSqElem(depth - 1U).taskId);

    ASSERT_EQ(HCCL_SUCCESS, submitter.Submit(sqe, taskId, 0));
    EXPECT_EQ(1u, taskId);
    EXPECT_EQ(depth + 1U, LoadCursor(&pipe.SqMeta()->pi));
    EXPECT_EQ(1u, mem.PeekSqElem(0u).taskId); // 绕回第一格

    // 消费侧按 ci % depth 取格：两条都消费成功，ci 停在 depth+1，无 CQE
    std::atomic<bool> exited{false};
    std::thread runner([&pipe, &exited]() {
        (void)pipe.Run();
        exited = true;
    });
    const bool drained = WaitUntil([&pipe, depth]() {
        return LoadCursor(&pipe.SqMeta()->ci) == depth + 1U;
    });
    pipe.RequestDestroy();
    runner.join();
    EXPECT_TRUE(exited.load());
    ASSERT_TRUE(drained);
    EXPECT_EQ(depth + 1U, LoadCursor(&pipe.SqMeta()->ci));
    EXPECT_EQ(0u, LoadCursor(&pipe.CqMeta()->pi));
}

TEST_P(TestCpuTaskPipe, Ut_Sq_Guard_When_MaxSlotWritten_Expect_CqUntouched)
{
    const uint32_t depth = ActiveLayout().sqDepth;
    FakeDputag mem;
    CpuTaskPipe pipe;
    ASSERT_EQ(HCCL_SUCCESS, pipe.Init(mem.Layout()));

    // 合法写入范围 [sqElem, sqEnd)：UB 档 sqEnd == cqMeta，PCIE 档 sqEnd 后为半区保留区
    const uint64_t sqEnd = mem.Layout().sqElem + static_cast<uint64_t>(depth) * DPU_SQE_SIZE;
    EXPECT_LE(sqEnd, mem.Layout().cqMeta);
    // 哨兵快照取紧邻 SQ 元素区之后的 64B：若末格写穿 1 格，这份快照必然对不上
    uint8_t guardBefore[DPU_SQE_SIZE] = {0};
    ASSERT_EQ(EOK, memcpy_s(guardBefore, sizeof(guardBefore), reinterpret_cast<const void*>(sqEnd), DPU_SQE_SIZE));
    const DpuCqMeta cqMetaBefore = *mem.pipeCqMeta();

    // CQ 元素区另放哨兵，确认 SQ 写满也不碰 CQ 元素
    DpuCqe cqSentinel{};
    cqSentinel.hcclErrCode = static_cast<int32_t>(HCCL_E_INTERNAL);
    cqSentinel.taskId = 0x5A5A5A5AU;
    cqSentinel.streamId = 0x1234U;
    mem.PokeCqElem(0, cqSentinel);

    CpuDeviceSqSubmitter submitter;
    ASSERT_EQ(HCCL_SUCCESS, submitter.Init(mem.SqDesc()));

    // pi 指向最后一格（队列空，不触发满判据）：提交恰好写 slot depth-1，之后 pi 推进到 depth
    mem.PokeSqCi(depth - 1U);
    mem.PokeSqPi(depth - 1U);

    uint8_t srcBuf[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    uint8_t dstBuf[sizeof(srcBuf)] = {0};
    DpuSqe sqe{};
    sqe.opKind = DPU_OP_LOCAL_COPY;
    sqe.u.localCopy.dst = reinterpret_cast<uint64_t>(dstBuf);
    sqe.u.localCopy.src = reinterpret_cast<uint64_t>(srcBuf);
    sqe.u.localCopy.len = static_cast<uint64_t>(sizeof(srcBuf));
    uint32_t taskId = 0xFFFFFFFFU;
    ASSERT_EQ(HCCL_SUCCESS, submitter.Submit(sqe, taskId, 0));
    EXPECT_EQ(0u, taskId);
    EXPECT_EQ(depth, LoadCursor(&pipe.SqMeta()->pi));
    EXPECT_EQ(depth - 1U, LoadCursor(&pipe.SqMeta()->ci));

    // 末格整格落在 [sqEnd-64, sqEnd)，内容完整可读回
    const DpuSqe written = mem.PeekSqElem(depth - 1U);
    EXPECT_EQ(static_cast<uint16_t>(DPU_OP_LOCAL_COPY), written.opKind);
    EXPECT_EQ(0u, written.taskId);
    EXPECT_EQ(reinterpret_cast<uint64_t>(dstBuf), written.u.localCopy.dst);
    EXPECT_EQ(reinterpret_cast<uint64_t>(srcBuf), written.u.localCopy.src);
    EXPECT_EQ(static_cast<uint64_t>(sizeof(srcBuf)), written.u.localCopy.len);

    // 越界守卫：紧邻 SQ 元素区之后的 64B 与 CQ 元数据原样未动、CQ 元素哨兵仍可读回
    EXPECT_EQ(0, std::memcmp(guardBefore, reinterpret_cast<const void*>(sqEnd), DPU_SQE_SIZE));
    EXPECT_EQ(0, std::memcmp(&cqMetaBefore, mem.pipeCqMeta(), sizeof(DpuCqMeta)));
    const DpuCqe cqeAfter = mem.PeekCqElem(0);
    EXPECT_EQ(cqSentinel.hcclErrCode, cqeAfter.hcclErrCode);
    EXPECT_EQ(cqSentinel.taskId, cqeAfter.taskId);
    EXPECT_EQ(cqSentinel.streamId, cqeAfter.streamId);
}

// ==================== CpuTaskPipe：回执 ====================

TEST_P(TestCpuTaskPipe, Ut_TaskPipe_PushCqe_When_Normal_Expect_PiAdvanced)
{
    FakeDputag mem;
    CpuTaskPipe pipe;
    EXPECT_EQ(HCCL_E_INTERNAL, pipe.PushCqe(DpuCqe{})); // 未建队列
    ASSERT_EQ(HCCL_SUCCESS, pipe.Init(mem.Layout()));

    DpuCqe cqe{};
    cqe.taskId = 11;
    cqe.streamId = 3;
    cqe.hcclErrCode = static_cast<int32_t>(HCCL_E_INTERNAL);
    EXPECT_EQ(HCCL_SUCCESS, pipe.PushCqe(cqe));
    EXPECT_EQ(1u, pipe.CqMeta()->pi);

    DpuCqe readBack{};
    ASSERT_EQ(
        EOK,
        memcpy_s(&readBack, sizeof(readBack), reinterpret_cast<const void*>(mem.Layout().cqElem), sizeof(readBack)));
    EXPECT_EQ(11u, readBack.taskId);
    EXPECT_EQ(3u, readBack.streamId);
    EXPECT_EQ(static_cast<int32_t>(HCCL_E_INTERNAL), readBack.hcclErrCode);
}

TEST_P(TestCpuTaskPipe, Ut_TaskPipe_PushCqe_When_CqFull_Expect_DropWithoutAdvance)
{
    FakeDputag mem;
    CpuTaskPipe pipe;
    ASSERT_EQ(HCCL_SUCCESS, pipe.Init(mem.Layout()));

    mem.PokeCq(DPU_CQ_DEPTH, 0u); // pi - ci == cqDepth 即满（单槽信箱）
    DpuCqe cqe{};
    cqe.taskId = 13;
    EXPECT_EQ(HCCL_SUCCESS, pipe.PushCqe(cqe)); // 上报可以丢
    EXPECT_EQ(DPU_CQ_DEPTH, pipe.CqMeta()->pi);
}

// ==================== 地址投递 kernel ====================

TEST_P(TestCpuTaskPipe, Ut_QueueNamecardRestore_When_ArgsNull_Expect_Fail)
{
    EXPECT_EQ(1u, RunDpuQueueNamecardRestore(nullptr)); // 1 = DPU_QUEUE_NAMECARD_RESTORE_FAIL
}

TEST_P(TestCpuTaskPipe, Ut_QueueNamecardRestore_When_DescIncomplete_Expect_Fail)
{
    FakeDputag mem;
    DpuQueueNamecardParam param{};
    param.cqDesc = mem.CqDesc();
    param.cqDesc.piAddr = 0; // 游标地址缺失 → 名片残缺，宁可失败也不能让实体拿到半张名片
    EXPECT_EQ(1u, RunDpuQueueNamecardRestore(&param));

    param.cqDesc = mem.CqDesc();
    param.cqDesc.elemSize = 0; // 格宽必须是 CQE 的 64B，0 显然不合法
    EXPECT_EQ(1u, RunDpuQueueNamecardRestore(&param));
}

TEST_P(TestCpuTaskPipe, Ut_QueueNamecardRestore_When_ThreadHandleUninitialized_Expect_Fail)
{
    FakeDputag mem;
    DpuQueueNamecardParam param{};
    param.sqDesc = mem.SqDesc();
    param.cqDesc = mem.CqDesc();

    // 实体的 compatThreadHandle 未初始化，解包后句柄为 0，名片没有落点
    HcommThreadEntity entity{};
    param.threadHandle = reinterpret_cast<ThreadHandle>(&entity);
    EXPECT_EQ(1u, RunDpuQueueNamecardRestore(&param));
}

TEST_P(TestCpuTaskPipe, Ut_InitDfxOpInfo_When_P2pWaitAndRecord_Expect_OnlyRealOpsAdvanceDpuIndex)
{
    FakeDputag mem;
    CpuTaskPipe pipe;
    ASSERT_EQ(HCCL_SUCCESS, pipe.Init(mem.Layout()));
    auto queue = std::make_unique<Hccl::DfxOpInfoCircularQueue>();
    CollCommAicpu comm;
    comm.dfx_.opInfoQueue_ = queue.get();
    comm.commEngineResMgr_ = std::make_unique<CommEngineResAicpuMgr>(comm.dfx_, [](bool) {
        return HCCL_SUCCESS;
    });
    bool isCpuDeviceThread = false;
    auto entity = MakeFakeCpuEntity("comm_p2p_dfx", isCpuDeviceThread);
    ASSERT_TRUE(isCpuDeviceThread);
    ASSERT_NE(nullptr, entity.get());
    comm.commEngineResMgr_->threadMgr_->cpuDeviceThreads_.push_back(reinterpret_cast<ThreadHandle>(entity.get()));
    auto& submitter = static_cast<CpuDeviceThread*>(entity.get())->GetSqSubmitter();
    ASSERT_EQ(HCCL_SUCCESS, submitter.Init(mem.SqDesc()));

    HcclDfxOpInfo info{};
    info.opType = HCCL_CMD_SEND; // 即使辅助 Kernel 携带算子类型，也不应推进 DPU 计数。
    info.cpuWaitAicpuNotifyId = 5U;
    ASSERT_EQ(HCCL_SUCCESS, comm.InitDfxOpInfo(&info)); // Wait
    EXPECT_EQ(0U, comm.dpuOpIndex_);
    EXPECT_EQ(TASK_DFX_OP_INDEX_INVALID, submitter.opIndex_);
    EXPECT_EQ(DPU_NOTIFY_ID_INVALID, submitter.cpuWaitAicpuNotifyId_);
    info.algTag[0] = 'S';
    info.cpuWaitAicpuNotifyId = 7U;
    ASSERT_EQ(HCCL_SUCCESS, comm.InitDfxOpInfo(&info));
    DpuSqe sqe{};
    uint32_t taskId = 0;
    ASSERT_EQ(HCCL_SUCCESS, submitter.Submit(sqe, taskId));
    EXPECT_EQ(1U, static_cast<uint32_t>(mem.PeekSqElem(0).userDfxData));
    EXPECT_EQ(7U, mem.PeekSqElem(0).cpuWaitAicpuNotifyId);

    HcclDfxOpInfo record{};
    ASSERT_EQ(HCCL_SUCCESS, comm.InitDfxOpInfo(&record));
    EXPECT_EQ(1U, comm.dpuOpIndex_);
    EXPECT_EQ(1U, submitter.opIndex_);
    EXPECT_EQ(7U, submitter.cpuWaitAicpuNotifyId_);
    info.opType = HCCL_CMD_ALLREDUCE;
    info.cpuWaitAicpuNotifyId = 9U;
    ASSERT_EQ(HCCL_SUCCESS, comm.InitDfxOpInfo(&info));
    ASSERT_EQ(HCCL_SUCCESS, submitter.Submit(sqe, taskId));
    EXPECT_EQ(2U, static_cast<uint32_t>(mem.PeekSqElem(1).userDfxData));
    EXPECT_EQ(9U, mem.PeekSqElem(1).cpuWaitAicpuNotifyId);
    EXPECT_EQ(4U, comm.index_);
}

// ==================== device 侧 CQ 轮询 ====================

TEST_P(TestCpuTaskPipe, Ut_DpuCqPoll_When_DepthZero_Expect_NoOp)
{
    CollCommAicpu aicpuComm;
    aicpuComm.identifier_ = "dpuCqPollDepthZero";
    QueueDescriptor cqDesc{};
    cqDesc.base = 0x1000ULL; // depth == 0 的名片不可用，轮询直接返回
    EXPECT_EQ(HCCL_SUCCESS, hcomm::DpuTaskExceptionLite::HandleDpuCq(&aicpuComm, cqDesc));
    EXPECT_FALSE(aicpuComm.IsErrorReported());
}

TEST_P(TestCpuTaskPipe, Ut_DpuCqPoll_When_NextOpSubmitted_Expect_ReportFailedOpNotifyId)
{
    FakeDputag mem;
    CpuTaskPipe pipe;
    ASSERT_EQ(HCCL_SUCCESS, pipe.Init(mem.Layout()));
    CpuDeviceSqSubmitter submitter;
    ASSERT_EQ(HCCL_SUCCESS, submitter.Init(mem.SqDesc()));
    DpuSqe sqe{};
    sqe.opKind = DPU_OP_INVALID; // 触发失败回执
    uint32_t taskId = 0;
    submitter.SetDfxOpInfo(42U, 7U);
    ASSERT_EQ(HCCL_SUCCESS, submitter.Submit(sqe, taskId));
    submitter.SetDfxOpInfo(43U, 9U);
    ASSERT_EQ(HCCL_SUCCESS, submitter.Submit(sqe, taskId));
    EXPECT_EQ(7U, mem.PeekSqElem(0).cpuWaitAicpuNotifyId);
    EXPECT_EQ(9U, mem.PeekSqElem(1).cpuWaitAicpuNotifyId);
    ASSERT_EQ(HCCL_E_NOT_SUPPORT, pipe.Run());
    const auto cqe = mem.PeekCqElem(0);
    EXPECT_EQ(7U, cqe.cpuWaitAicpuNotifyId);

    CollCommAicpu aicpuComm;
    aicpuComm.identifier_ = "dpuCqPollCqe";
    MOCKER_CPP(&hcomm::HcclCommTaskExceptionLite::SendTaskExceptionByMBox)
        .expects(once())
        .with(eq(7U), eq(0U), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    EXPECT_EQ(HCCL_SUCCESS, hcomm::DpuTaskExceptionLite::HandleDpuCq(&aicpuComm, mem.CqDesc()));
    EXPECT_EQ(1U, mem.pipeCqMeta()->ci);
    EXPECT_TRUE(aicpuComm.IsErrorReported());
}

TEST_P(TestCpuTaskPipe, Ut_DpuCqPoll_When_MBoxFails_Expect_ReturnErrorAndKeepCqe)
{
    FakeDputag mem;
    CpuTaskPipe pipe;
    ASSERT_EQ(HCCL_SUCCESS, pipe.Init(mem.Layout()));
    DpuCqe cqe{};
    cqe.cpuWaitAicpuNotifyId = 7U;
    cqe.hcclErrCode = static_cast<int32_t>(HCCL_E_INTERNAL);
    mem.PokeCqElem(0, cqe);
    mem.PokeCq(1U, 0U);

    CollCommAicpu aicpuComm;
    aicpuComm.identifier_ = "dpuCqPollMBoxFails";
    MOCKER_CPP(&hcomm::HcclCommTaskExceptionLite::SendTaskExceptionByMBox)
        .expects(once())
        .with(eq(7U), eq(0U), mockcpp::any())
        .will(returnValue(HCCL_E_DRV));
    EXPECT_EQ(HCCL_E_DRV, hcomm::DpuTaskExceptionLite::HandleDpuCq(&aicpuComm, mem.CqDesc()));
    EXPECT_EQ(0U, mem.pipeCqMeta()->ci);
    EXPECT_FALSE(aicpuComm.IsErrorReported());
}

TEST_P(TestCpuTaskPipe, Ut_DpuCqPoll_When_InvalidNotifyId_Expect_ForwardIdToMBox)
{
    FakeDputag mem;
    CpuTaskPipe pipe;
    ASSERT_EQ(HCCL_SUCCESS, pipe.Init(mem.Layout()));

    CollCommAicpu aicpuComm;
    aicpuComm.identifier_ = "dpuCqPollInvalidNotifyId";
    MOCKER_CPP(&hcomm::HcclCommTaskExceptionLite::SendTaskExceptionByMBox)
        .expects(once())
        .with(eq(DPU_NOTIFY_ID_INVALID), eq(0U), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    QueueDescriptor cqDesc = mem.CqDesc();

    DpuCqe cqe{};
    cqe.cpuWaitAicpuNotifyId = DPU_NOTIFY_ID_INVALID;
    cqe.hcclErrCode = static_cast<int32_t>(HCCL_E_INTERNAL);
    mem.PokeCqElem(0, cqe);
    mem.PokeCq(1u, 0u);

    EXPECT_EQ(HCCL_SUCCESS, hcomm::DpuTaskExceptionLite::HandleDpuCq(&aicpuComm, cqDesc));
    EXPECT_EQ(1u, mem.pipeCqMeta()->ci);
    EXPECT_EQ(HCCL_SUCCESS, hcomm::DpuTaskExceptionLite::HandleDpuCq(&aicpuComm, cqDesc));
    EXPECT_EQ(1u, mem.pipeCqMeta()->ci);
    EXPECT_TRUE(aicpuComm.IsErrorReported());
}

// 失败注入的公共现场：一格错误回执待消费（pi = 1, ci = 0），
// stub 按调用序把第 g_failAtCall 次 memcpy_s 报失败。游标读写走原子操作，不可注入。
TEST_P(TestCpuTaskPipe, Ut_DpuCqPoll_When_CqeReadFail_Expect_MemoryError)
{
    FakeDputag mem;
    CpuTaskPipe pipe;
    ASSERT_EQ(HCCL_SUCCESS, pipe.Init(mem.Layout()));

    CollCommAicpu aicpuComm;
    aicpuComm.identifier_ = "dpuCqPollCqeFail";
    QueueDescriptor cqDesc = mem.CqDesc();

    DpuCqe cqe{};
    cqe.hcclErrCode = static_cast<int32_t>(HCCL_E_INTERNAL);
    mem.PokeCqElem(0, cqe);
    mem.PokeCq(1u, 0u);

    g_memcpyCallCount = 0;
    g_failAtCall = 1; // 读 cqe（pi/ci 已读出，pi != ci 进入消费）
    MOCKER(memcpy_s).stubs().will(invoke(StubMemcpyFailAt));

    EXPECT_EQ(HCCL_E_MEMORY, hcomm::DpuTaskExceptionLite::HandleDpuCq(&aicpuComm, cqDesc));
    EXPECT_EQ(0u, mem.pipeCqMeta()->ci); // 回执没读出来不算消费，ci 不动
    EXPECT_FALSE(aicpuComm.IsErrorReported());
}

TEST_P(TestCpuTaskPipe, Ut_DpuCqPoll_When_TaskExceptionDisabled_Expect_EarlyReturn)
{
    FakeDputag mem;
    CpuTaskPipe pipe;
    ASSERT_EQ(HCCL_SUCCESS, pipe.Init(mem.Layout()));

    CollCommAicpu aicpuComm;
    aicpuComm.identifier_ = "dpuCqPollDisabled";
    QueueDescriptor cqDesc = mem.CqDesc();

    DpuCqe cqe{};
    cqe.cpuWaitAicpuNotifyId = 0U; // 0 也是有效 ID
    cqe.hcclErrCode = static_cast<int32_t>(HCCL_E_INTERNAL);
    mem.PokeCqElem(0, cqe);
    mem.PokeCq(1u, 0u);

    MOCKER_CPP(&hcomm::HcclCommTaskExceptionLite::SendTaskExceptionByMBox)
        .expects(once())
        .with(eq(0U), eq(0U), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));

    const bool savedEnable = hcomm::GetTaskExceptionEnable();
    hcomm::SetTaskExceptionEnable(false);
    EXPECT_EQ(HCCL_SUCCESS, hcomm::DpuTaskExceptionLite::HandleDpuCq(&aicpuComm, cqDesc));
    EXPECT_EQ(0u, mem.pipeCqMeta()->ci);
    EXPECT_FALSE(aicpuComm.IsErrorReported());

    hcomm::SetTaskExceptionEnable(true);
    EXPECT_EQ(HCCL_SUCCESS, hcomm::DpuTaskExceptionLite::HandleDpuCq(&aicpuComm, cqDesc));
    EXPECT_EQ(1u, mem.pipeCqMeta()->ci);
    EXPECT_TRUE(aicpuComm.IsErrorReported());
    hcomm::SetTaskExceptionEnable(savedEnable);
}

TEST_P(TestCpuTaskPipe, Ut_DpuCqPoll_When_AlreadyReported_Expect_EarlyReturn)
{
    FakeDputag mem;
    CpuTaskPipe pipe;
    ASSERT_EQ(HCCL_SUCCESS, pipe.Init(mem.Layout()));

    CollCommAicpu aicpuComm;
    aicpuComm.identifier_ = "dpuCqPollDup";
    aicpuComm.SetErrorReported(true); // 与 task exception 上报共用同一份「已上报」状态
    QueueDescriptor cqDesc = mem.CqDesc();

    DpuCqe cqe{};
    cqe.hcclErrCode = static_cast<int32_t>(HCCL_E_INTERNAL);
    mem.PokeCqElem(0, cqe);
    mem.PokeCq(1u, 0u);

    EXPECT_EQ(HCCL_SUCCESS, hcomm::DpuTaskExceptionLite::HandleDpuCq(&aicpuComm, cqDesc));
    // 防重早退发生在读游标之前：重复轮询不二次消费、也不二次上报
    EXPECT_EQ(0u, mem.pipeCqMeta()->ci);
    EXPECT_TRUE(aicpuComm.IsErrorReported());
}

TEST_P(TestCpuTaskPipe, Ut_DpuCqPoll_When_QueueEmpty_Expect_EarlyReturn)
{
    FakeDputag mem;
    CpuTaskPipe pipe;
    ASSERT_EQ(HCCL_SUCCESS, pipe.Init(mem.Layout()));

    CollCommAicpu aicpuComm;
    aicpuComm.identifier_ = "dpuCqPollEmpty";
    QueueDescriptor cqDesc = mem.CqDesc();

    mem.PokeCq(0u, 0u); // pi == ci：无回执

    EXPECT_EQ(HCCL_SUCCESS, hcomm::DpuTaskExceptionLite::HandleDpuCq(&aicpuComm, cqDesc));
    EXPECT_EQ(0u, mem.pipeCqMeta()->ci);
    EXPECT_FALSE(aicpuComm.IsErrorReported());
}

// ==================== 队列模式与旧方案的互斥 ====================

TEST_P(TestCpuTaskPipe, Ut_QueueMode_When_Normal_Expect_LaunchedWithoutTaskService)
{
    MockInitDeps(DevType::DEV_TYPE_950);
    MOCKER(HrtSetXpuDevice).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER(aclrtDestroyStreamForce).stubs().with(mockcpp::any()).will(returnValue(ACL_SUCCESS));
    MOCKER(HrtResetXpuDevice).stubs().will(returnValue(HCCL_SUCCESS));

    CpuThread thread;
    std::thread sim;
    EXPECT_EQ(HCCL_SUCCESS, InitQueueMode(thread));
    StartKernelSim(thread, sim);
    EXPECT_TRUE(thread.IsKernelLaunched());
    // 新方案不构造 TaskService：这是它与旧方案在同一条 thread 上共存的前提
    EXPECT_EQ(nullptr, thread.GetLegacy()->GetTaskService());
    EXPECT_NE(nullptr, thread.GetTaskPipe());
    EXPECT_TRUE(thread.GetTaskPipe()->IsInited());

    // 二次进入幂等（判据是 dpuTaskPipe_ 本身，不是 launchMode_ 之类的状态位）
    EXPECT_EQ(HCCL_SUCCESS, InitQueueMode(thread));
    EXPECT_EQ(HCCL_SUCCESS, thread.DeInit());
    sim.join();
}

TEST_P(TestCpuTaskPipe, Ut_QueueMode_When_SetXpuDeviceFailed_Expect_NoPipeLeftBehind)
{
    MockInitDeps(DevType::DEV_TYPE_950);
    MOCKER(HrtSetXpuDevice).stubs().with(mockcpp::any()).will(returnValue(HCCL_E_RUNTIME));
    MOCKER(HrtResetXpuDevice).expects(never());

    CpuThread thread;
    Hccl::TaskServiceArgs args{"testCommId", 0};
    EXPECT_EQ(HCCL_E_INTERNAL, thread.InitQueueMode(args));
    // 半途失败必须把 dpuTaskPipe_ 收回：留着它会让重试的幂等判据假成功（pipe 在、kernel 没起）
    EXPECT_EQ(nullptr, thread.GetTaskPipe());
    EXPECT_FALSE(thread.IsKernelLaunched());
    EXPECT_EQ(HCCL_SUCCESS, thread.DeInit()); // 未拉起则早退，不 reset
}

TEST_P(TestCpuTaskPipe, Ut_QueueMode_When_LegacyOccupied_Expect_NotSupport)
{
    MockInitDeps(DevType::DEV_TYPE_950);
    MOCKER(HrtSetXpuDevice).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER(aclrtDestroyStreamForce).stubs().with(mockcpp::any()).will(returnValue(ACL_SUCCESS));
    MOCKER(HrtResetXpuDevice).stubs().will(returnValue(HCCL_SUCCESS));

    CpuThread thread;
    // 先按旧方案的入口拉起：1 thread 1 kernel，新方案必须拒绝而不是再下一个 kernel
    Hccl::TaskServiceArgs args{"testCommId", 0};
    ASSERT_EQ(HCCL_SUCCESS, thread.InitLegacy(args));
    *static_cast<uint8_t*>(thread.GetLegacy()->GetDputagAddr()) = EXIT_SIGNAL;
    EXPECT_NE(nullptr, thread.GetLegacy()->GetTaskService());

    EXPECT_EQ(HCCL_E_NOT_SUPPORT, thread.InitQueueMode(args));
    EXPECT_EQ(nullptr, thread.GetTaskPipe());
    EXPECT_EQ(HCCL_SUCCESS, thread.GetLegacy()->DeInit());
}

TEST_P(TestCpuTaskPipe, Ut_LegacyInit_When_QueueModeOccupied_Expect_NotSupport)
{
    MockInitDeps(DevType::DEV_TYPE_950);
    MOCKER(HrtSetXpuDevice).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER(aclrtDestroyStreamForce).stubs().with(mockcpp::any()).will(returnValue(ACL_SUCCESS));
    MOCKER(HrtResetXpuDevice).stubs().will(returnValue(HCCL_SUCCESS));

    CpuThread thread;
    std::thread sim;
    ASSERT_EQ(HCCL_SUCCESS, InitQueueMode(thread));
    StartKernelSim(thread, sim);

    // 反向判据：已被新方案占用的 thread 走旧方案的入口也必须被挡住（不新增 launchMode_ 的前提）
    EXPECT_EQ(HCCL_E_NOT_SUPPORT, thread.InitLegacy(Hccl::TaskServiceArgs{"testCommId", 0}));
    EXPECT_EQ(nullptr, thread.GetLegacy()->GetTaskService());
    EXPECT_EQ(HCCL_SUCCESS, thread.DeInit());
    sim.join();
}

TEST_P(TestCpuTaskPipe, Ut_QueueMode_When_NotInited_Expect_DescriptorRefused)
{
    CpuThread thread;
    DpuSyncLayout layout{};
    QueueDescriptor sqDesc{};
    QueueDescriptor cqDesc{};
    uint64_t notifyHostAddr = 0;
    uint64_t notifyDevAddr = 0;
    // 未拉起队列时取不到 device 视角描述，投递方必须据此放弃
    EXPECT_EQ(HCCL_E_INTERNAL, thread.GetDevSyncLayout(layout, sqDesc, cqDesc, notifyHostAddr, notifyDevAddr));
}

TEST_P(TestCpuTaskPipe, Ut_QueueMode_When_Launched_Expect_DevSyncLayoutConsistent)
{
    const DpuTagLayoutSpec& spec = ActiveLayout();
    // 按当前档位桩出连接类型，两个参数实例各走一遍 InitQueueShmem 的布局选择分支
    MockInitDeps(DevType::DEV_TYPE_950, InitFailPoint::kNone, false, ActiveConnectType());
    MOCKER(HrtSetXpuDevice).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER(aclrtDestroyStreamForce).stubs().with(mockcpp::any()).will(returnValue(ACL_SUCCESS));
    MOCKER(HrtResetXpuDevice).stubs().will(returnValue(HCCL_SUCCESS));

    CpuThread thread;
    std::thread sim;
    ASSERT_EQ(HCCL_SUCCESS, InitQueueMode(thread));
    StartKernelSim(thread, sim);
    ThreadJoiner simJoiner(sim, [&thread]() {
        thread.GetTaskPipe()->RequestDestroy();
    });

    DpuSyncLayout layout{};
    QueueDescriptor sqDesc{};
    QueueDescriptor cqDesc{};
    uint64_t notifyHostAddr = 0;
    uint64_t notifyDevAddr = 0;
    ASSERT_EQ(HCCL_SUCCESS, thread.GetDevSyncLayout(layout, sqDesc, cqDesc, notifyHostAddr, notifyDevAddr));
    const DpuSyncLayout& hostLayout = thread.GetQueueLayout();
    // 布局选择运行期断言：队列深度、半区偏移、申请注册尺寸均与当前档位一致
    EXPECT_EQ(spec.sqDepth, layout.sqDepth);
    EXPECT_EQ(spec.sqHalfBytes, layout.cqMeta - layout.sqMeta);
    EXPECT_EQ(spec.tagBytes, g_hostRegisterSize);
    EXPECT_EQ(hostLayout.sqDepth, layout.sqDepth);
    EXPECT_EQ(hostLayout.cqDepth, layout.cqDepth);
    EXPECT_EQ(hostLayout.elemSize, layout.elemSize);
    // device 地址 = device 基址 + (host 地址 - host 基址)。本用例的 HostRegister 桩让两个基址同值，
    // 于是名片上每个地址都应恰好等于 host 视角的对应地址（相对偏移一致这条契约的运行期形式）
    EXPECT_EQ(hostLayout.sqMeta, layout.sqMeta);
    EXPECT_EQ(hostLayout.sqElem, layout.sqElem);
    EXPECT_EQ(hostLayout.cqMeta, layout.cqMeta);
    EXPECT_EQ(hostLayout.cqElem, layout.cqElem);

    // SQ 只承载任务：格宽取 SQE 语义
    EXPECT_EQ(layout.sqElem, sqDesc.base);
    EXPECT_EQ(layout.sqDepth, sqDesc.depth);
    EXPECT_EQ(DPU_SQE_SIZE, sqDesc.elemSize);
    EXPECT_EQ(layout.sqMeta + offsetof(DpuSqMeta, pi), sqDesc.piAddr);
    EXPECT_EQ(layout.sqMeta + offsetof(DpuSqMeta, ci), sqDesc.ciAddr);

    // CQ 侧只承载回执，两个描述必须落在同一张名片的不同半区
    EXPECT_EQ(layout.cqElem, cqDesc.base);
    EXPECT_EQ(layout.cqDepth, cqDesc.depth);
    EXPECT_EQ(DPU_CQE_SIZE, cqDesc.elemSize);
    EXPECT_EQ(layout.cqMeta + offsetof(DpuCqMeta, pi), cqDesc.piAddr);
    EXPECT_EQ(layout.cqMeta + offsetof(DpuCqMeta, ci), cqDesc.ciAddr);
    EXPECT_NE(sqDesc.base, cqDesc.base);
    EXPECT_EQ(HCCL_SUCCESS, thread.DeInit());
    sim.join();
}

// ==================== 新方案挂 AICPU 引擎：device 侧实体与其登记表 ====================

TEST_P(TestCpuTaskPipe, Ut_DpuEntity_When_ThreadTypeCpu_Expect_EntityWithFakeRes)
{
    bool isCpuDeviceThread = false;
    std::shared_ptr<Thread> entity;
    ASSERT_EQ(
        HCCL_SUCCESS,
        MakeCpuDeviceThread(
            THREAD_TYPE_CPU, "testCommId", 0, static_cast<uint32_t>(DevType::DEV_TYPE_950), isCpuDeviceThread, entity));

    ASSERT_TRUE(isCpuDeviceThread);
    ASSERT_NE(nullptr, entity);
    // 复用 fakeDeviceRes_ 是本案的关键契约：L2/L3 的 DFX/Cache 注册与 GetAllThread() 消费方全按它分流
    EXPECT_TRUE(entity->IsFakeDeviceRes());
    EXPECT_EQ(nullptr, entity->GetStream());
    EXPECT_EQ(nullptr, entity->GetStreamLitePtr());
    EXPECT_EQ(0u, entity->GetNotifyNum());
    EXPECT_TRUE(entity->GetUniqueId().empty()); // 身份走参数块 out-of-band 字段，不进序列化 blob

    const auto handle = reinterpret_cast<ThreadHandle>(entity.get());
    EXPECT_EQ(entity.get(), FindCpuDeviceThread(handle).get());
    EXPECT_EQ(std::string("testCommId"), static_cast<CpuDeviceThread*>(entity.get())->GetCommId());

    EXPECT_TRUE(EraseCpuDeviceThread(handle));
    EXPECT_EQ(nullptr, FindCpuDeviceThread(handle));
}

TEST_P(TestCpuTaskPipe, Ut_DpuEntity_When_ThreadTypeTs_Expect_NotDpuThread)
{
    bool isCpuDeviceThread = true;
    std::shared_ptr<Thread> entity;
    // 旧批次（TS/未置类型）必须原样走 AicpuTsThread：这里只断言「不是 DPU 线程」，不代造实体
    ASSERT_EQ(
        HCCL_SUCCESS,
        MakeCpuDeviceThread(
            THREAD_TYPE_TS, "testCommId", 0, static_cast<uint32_t>(DevType::DEV_TYPE_950), isCpuDeviceThread, entity));
    EXPECT_FALSE(isCpuDeviceThread);
    EXPECT_EQ(nullptr, entity);
}

TEST_P(TestCpuTaskPipe, Ut_DpuEntity_When_DataPlaneOps_Expect_NotSupport)
{
    CpuDeviceThread entity("testCommId", 0, static_cast<uint32_t>(DevType::DEV_TYPE_950));
    EXPECT_TRUE(entity.IsFakeDeviceRes());
    EXPECT_EQ(HCCL_SUCCESS, entity.Init());
    EXPECT_EQ(HCCL_SUCCESS, entity.DeInit());
    EXPECT_EQ(HCCL_SUCCESS, entity.SupplementNotify(1)); // 无 notify 可补，按空操作处理而非报错
    EXPECT_EQ(nullptr, entity.GetNotify(0));
    EXPECT_EQ(HCCL_E_NOT_SUPPORT, entity.LocalNotifyRecord(0u));
    EXPECT_EQ(HCCL_E_NOT_SUPPORT, entity.LocalNotifyWait(0u));
    EXPECT_EQ(HCCL_E_NOT_SUPPORT, entity.LocalReduce(nullptr, nullptr, 0, HCOMM_DATA_TYPE_FP32, HCOMM_REDUCE_SUM));
}

TEST_P(TestCpuTaskPipe, Ut_DpuEntity_When_IsDeviceA5_Expect_TrueFor950)
{
    EXPECT_TRUE(CpuDeviceThread("c", 0, static_cast<uint32_t>(DevType::DEV_TYPE_950)).IsDeviceA5());
    EXPECT_FALSE(CpuDeviceThread("c", 0, static_cast<uint32_t>(DevType::DEV_TYPE_910B)).IsDeviceA5());
}

TEST_P(TestCpuTaskPipe, Ut_DpuEntity_LocalCopy_When_NamecardGiven_Expect_SqeSubmitted)
{
    FakeDputag mem;
    mem.PokeSqPi(0);
    mem.PokeSqCi(0);
    bool isCpuDeviceThread = false;
    std::shared_ptr<Thread> entity;
    ASSERT_EQ(
        HCCL_SUCCESS,
        MakeCpuDeviceThread(
            THREAD_TYPE_CPU, "comm_lc", 0, static_cast<uint32_t>(DevType::DEV_TYPE_950), isCpuDeviceThread, entity));
    ASSERT_TRUE(isCpuDeviceThread);

    EXPECT_EQ(HCCL_E_INTERNAL, entity->LocalCopy(nullptr, nullptr, 0));

    DpuQueueNamecardParam param{};
    param.cqDesc = mem.CqDesc();
    param.sqDesc = mem.SqDesc();
    param.layout = mem.Layout();
    HcommThreadEntity threadEntity = MakeTestThreadEntity(*entity);
    param.threadHandle = reinterpret_cast<ThreadHandle>(&threadEntity);
    ASSERT_EQ(0u, RunDpuQueueNamecardRestore(&param));

    void* dst = reinterpret_cast<void*>(0x1000ULL);
    const void* src = reinterpret_cast<const void*>(0x2000ULL);
    EXPECT_EQ(HCCL_SUCCESS, entity->LocalCopy(dst, src, 64));

    DpuSqe got = mem.PeekSqElem(0);
    EXPECT_EQ(static_cast<uint16_t>(DPU_OP_LOCAL_COPY), got.opKind);
    EXPECT_EQ(0x1000ULL, got.u.localCopy.dst);
    EXPECT_EQ(0x2000ULL, got.u.localCopy.src);
    EXPECT_EQ(64U, got.u.localCopy.len);
    EXPECT_EQ(0U, got.taskId);

    EXPECT_TRUE(EraseCpuDeviceThread(threadEntity.compatThreadHandle));
}

TEST_P(TestCpuTaskPipe, Ut_DpuEntity_NotifyWait_When_NamecardGiven_Expect_SqeSubmitted)
{
    FakeDputag mem;
    mem.PokeSqPi(0);
    mem.PokeSqCi(0);
    bool isCpuDeviceThread = false;
    std::shared_ptr<Thread> entity;
    ASSERT_EQ(
        HCCL_SUCCESS,
        MakeCpuDeviceThread(
            THREAD_TYPE_CPU, "comm_nw", 0, static_cast<uint32_t>(DevType::DEV_TYPE_950), isCpuDeviceThread, entity));
    ASSERT_TRUE(isCpuDeviceThread);

    // 越界下标在构造 SQE 之前就被挡住：不占 taskId、不推进 pi
    EXPECT_EQ(HCCL_E_PARA, entity->LocalNotifyWait(NOTIFY_TEST_NUM, 2));
    EXPECT_EQ(HCCL_E_PARA, entity->LocalNotifyWait(3, 7));

    DpuQueueNamecardParam param{};
    param.cqDesc = mem.CqDesc();
    param.sqDesc = mem.SqDesc();
    param.layout = mem.Layout();
    HcommThreadEntity threadEntity = MakeTestThreadEntity(*entity);
    param.threadHandle = reinterpret_cast<ThreadHandle>(&threadEntity);
    param.notifyNum = NOTIFY_TEST_NUM;
    std::vector<uint8_t> args = MakeNamecardArgs(param);
    ASSERT_EQ(0u, RunDpuQueueNamecardRestore(args.data()));

    EXPECT_EQ(HCCL_SUCCESS, entity->LocalNotifyWait(3, 7));

    DpuSqe got = mem.PeekSqElem(0);
    EXPECT_EQ(static_cast<uint16_t>(DPU_OP_THREAD_NOTIFY_WAIT), got.opKind);
    EXPECT_EQ(3u, got.u.threadNotifyWait.notifyIdx);
    EXPECT_EQ(7u, got.u.threadNotifyWait.timeOut);
    EXPECT_EQ(0u, got.taskId);
    EXPECT_EQ(1u, mem.pipeSqMeta()->pi);

    EXPECT_TRUE(EraseCpuDeviceThread(threadEntity.compatThreadHandle));
}

TEST_P(TestCpuTaskPipe, Ut_DpuEntity_NotifyRecord_When_DstVariants_Expect_MatchedSqeOrError)
{
    FakeDputag mem;
    mem.PokeSqPi(0);
    mem.PokeSqCi(0);
    bool isCpuDeviceThread = false;
    std::shared_ptr<Thread> entity;
    ASSERT_EQ(
        HCCL_SUCCESS,
        MakeCpuDeviceThread(
            THREAD_TYPE_CPU, "comm_nr", 0, static_cast<uint32_t>(DevType::DEV_TYPE_950), isCpuDeviceThread, entity));
    ASSERT_TRUE(isCpuDeviceThread);

    DpuQueueNamecardParam param{};
    param.cqDesc = mem.CqDesc();
    param.sqDesc = mem.SqDesc();
    param.layout = mem.Layout();
    HcommThreadEntity threadEntity = MakeTestThreadEntity(*entity);
    param.threadHandle = reinterpret_cast<ThreadHandle>(&threadEntity);
    ASSERT_EQ(0u, RunDpuQueueNamecardRestore(&param));

    // 空句柄：参数错误直接失败，不占 taskId
    EXPECT_EQ(HCCL_E_PTR, entity->LocalNotifyRecord(0, 5));

    CpuDeviceThread bareDst("bareDst", 0, static_cast<uint32_t>(DevType::DEV_TYPE_950));
    EXPECT_EQ(HCCL_E_PARA, entity->LocalNotifyRecord(reinterpret_cast<ThreadHandle>(&bareDst), 5));

    // 对端是 DPU 线程：烧对端的 host 视角绝对地址（notifyHostAddr + dstNotifyIdx）
    uint8_t devShmem[NOTIFY_TEST_NUM] = {0};
    uint8_t hostShmem[NOTIFY_TEST_NUM] = {0};
    uint32_t notifyIdShmem[NOTIFY_TEST_NUM] = {0};
    notifyIdShmem[5] = 0x1234U;
    CpuDeviceThread dpuDst("dpuDst", 0, static_cast<uint32_t>(DevType::DEV_TYPE_950));
    dpuDst.SetQueueNamecard(
        mem.SqDesc(), mem.CqDesc(), NOTIFY_TEST_NUM, reinterpret_cast<uint64_t>(hostShmem),
        reinterpret_cast<uint64_t>(devShmem), notifyIdShmem);
    EXPECT_EQ(HCCL_SUCCESS, entity->LocalNotifyRecord(reinterpret_cast<ThreadHandle>(&dpuDst), 5));

    DpuSqe got = mem.PeekSqElem(0);
    EXPECT_EQ(static_cast<uint16_t>(DPU_OP_THREAD_NOTIFY_RECORD_TO_DPU), got.opKind);
    EXPECT_EQ(reinterpret_cast<uint64_t>(hostShmem + 5), got.u.threadNotifyRecordToDpu.addr);
    // 上报要目的 notify 的真实 id：由提交侧按目的 handle 从 id 表解析后随 SQE 带过去
    EXPECT_EQ(0x1234U, got.u.threadNotifyRecordToDpu.notifyId);
    EXPECT_EQ(0u, got.taskId);

    // 对端是 NPU 线程：地址口径不适用，退化为 notifyId
    NpuPeerThread npuDst;
    EXPECT_EQ(HCCL_SUCCESS, entity->LocalNotifyRecord(reinterpret_cast<ThreadHandle>(&npuDst), 3));

    got = mem.PeekSqElem(1);
    EXPECT_EQ(static_cast<uint16_t>(DPU_OP_THREAD_NOTIFY_RECORD_TO_NPU), got.opKind);
    EXPECT_EQ(PEER_NOTIFY_ID, got.u.threadNotifyRecordToNpu.notifyId);
    EXPECT_EQ(1u, got.taskId); // taskId 跨两次提交连续分配
    EXPECT_EQ(2u, mem.pipeSqMeta()->pi);

    EXPECT_TRUE(EraseCpuDeviceThread(threadEntity.compatThreadHandle));
}

TEST_P(TestCpuTaskPipe, Ut_DpuEntity_ChannelOps_When_NamecardGiven_Expect_SqeFields)
{
    FakeDputag mem;
    mem.PokeSqPi(0);
    mem.PokeSqCi(0);
    bool isCpuDeviceThread = false;
    std::shared_ptr<Thread> entity;
    ASSERT_EQ(
        HCCL_SUCCESS,
        MakeCpuDeviceThread(
            THREAD_TYPE_CPU, "comm_ch", 0, static_cast<uint32_t>(DevType::DEV_TYPE_950), isCpuDeviceThread, entity));
    ASSERT_TRUE(isCpuDeviceThread);

    DpuQueueNamecardParam param{};
    param.cqDesc = mem.CqDesc();
    param.sqDesc = mem.SqDesc();
    param.layout = mem.Layout();
    HcommThreadEntity threadEntity = MakeTestThreadEntity(*entity);
    param.threadHandle = reinterpret_cast<ThreadHandle>(&threadEntity);
    ASSERT_EQ(0u, RunDpuQueueNamecardRestore(&param));

    const ChannelHandle channel = 0x3000ULL;
    void* dst = reinterpret_cast<void*>(0x1000ULL);
    const void* src = reinterpret_cast<const void*>(0x2000ULL);

    EXPECT_EQ(HCCL_SUCCESS, entity->LocalChannelNotifyWait(channel, 5, 9));
    DpuSqe got = mem.PeekSqElem(0);
    EXPECT_EQ(static_cast<uint16_t>(DPU_OP_CHANNEL_NOTIFY_WAIT), got.opKind);
    EXPECT_EQ(channel, got.u.channelNotifyWait.channelHandle);
    EXPECT_EQ(5u, got.u.channelNotifyWait.notifyIdx);
    EXPECT_EQ(9u, got.u.channelNotifyWait.timeOut);
    EXPECT_EQ(0u, got.taskId);

    EXPECT_EQ(HCCL_SUCCESS, entity->LocalChannelNotifyRecord(channel, 5));
    got = mem.PeekSqElem(1);
    EXPECT_EQ(static_cast<uint16_t>(DPU_OP_CHANNEL_NOTIFY_RECORD), got.opKind);
    EXPECT_EQ(channel, got.u.channelNotifyRecord.channelHandle);
    EXPECT_EQ(5u, got.u.channelNotifyRecord.notifyIdx);
    EXPECT_EQ(1u, got.taskId);

    EXPECT_EQ(HCCL_SUCCESS, entity->LocalChannelWriteWithNotifyNbi(channel, dst, src, 64, 5));
    got = mem.PeekSqElem(2);
    EXPECT_EQ(static_cast<uint16_t>(DPU_OP_CHANNEL_WRITE_WITH_NOTIFY_NBI), got.opKind);
    EXPECT_EQ(channel, got.u.channelWriteWithNotify.channelHandle);
    EXPECT_EQ(0x1000ULL, got.u.channelWriteWithNotify.dstAddr);
    EXPECT_EQ(0x2000ULL, got.u.channelWriteWithNotify.srcAddr);
    EXPECT_EQ(64U, got.u.channelWriteWithNotify.len);
    EXPECT_EQ(5u, got.u.channelWriteWithNotify.notifyIdx);
    EXPECT_EQ(2u, got.taskId);

    EXPECT_EQ(HCCL_SUCCESS, entity->LocalChannelDrain(channel));
    got = mem.PeekSqElem(3);
    EXPECT_EQ(static_cast<uint16_t>(DPU_OP_CHANNEL_DRAIN), got.opKind);
    EXPECT_EQ(channel, got.u.channelDrainOrFence.channelHandle);
    EXPECT_EQ(3u, got.taskId);

    EXPECT_EQ(HCCL_SUCCESS, entity->LocalChannelFence(channel));
    got = mem.PeekSqElem(4);
    EXPECT_EQ(static_cast<uint16_t>(DPU_OP_CHANNEL_FENCE), got.opKind);
    EXPECT_EQ(channel, got.u.channelDrainOrFence.channelHandle);
    EXPECT_EQ(4u, got.taskId);

    EXPECT_EQ(HCCL_SUCCESS, entity->LocalCommFence());
    got = mem.PeekSqElem(5);
    EXPECT_EQ(static_cast<uint16_t>(DPU_OP_COMM_FENCE), got.opKind);
    EXPECT_EQ(5u, got.taskId); // taskId 从 0 起连续分配

    EXPECT_EQ(6u, mem.pipeSqMeta()->pi);

    EXPECT_TRUE(EraseCpuDeviceThread(threadEntity.compatThreadHandle));
}

TEST_P(TestCpuTaskPipe, Ut_DpuEntity_NotifyShmAddr_When_IdxAndNamecard_Expect_AddrOrError)
{
    FakeDputag mem;
    bool isCpuDeviceThread = false;
    std::shared_ptr<Thread> entity;
    ASSERT_EQ(
        HCCL_SUCCESS,
        MakeCpuDeviceThread(
            THREAD_TYPE_CPU, "comm_na", 0, static_cast<uint32_t>(DevType::DEV_TYPE_950), isCpuDeviceThread, entity));
    ASSERT_TRUE(isCpuDeviceThread);

    uint64_t shmAddr = 0;
    EXPECT_EQ(HCCL_E_PARA, entity->GetNotifyDevShmAddr(0, shmAddr));
    EXPECT_EQ(HCCL_E_PARA, entity->GetNotifyHostShmAddr(0, shmAddr));

    uint8_t devShmem[NOTIFY_TEST_NUM] = {0};
    uint8_t hostShmem[NOTIFY_TEST_NUM] = {0};
    DpuQueueNamecardParam param{};
    param.cqDesc = mem.CqDesc();
    param.sqDesc = mem.SqDesc();
    param.layout = mem.Layout();
    HcommThreadEntity threadEntity = MakeTestThreadEntity(*entity);
    param.threadHandle = reinterpret_cast<ThreadHandle>(&threadEntity);
    param.notifyDevAddr = reinterpret_cast<uint64_t>(devShmem);
    param.notifyHostAddr = reinterpret_cast<uint64_t>(hostShmem);
    param.notifyNum = NOTIFY_TEST_NUM;
    std::vector<uint8_t> args = MakeNamecardArgs(param);
    ASSERT_EQ(0u, RunDpuQueueNamecardRestore(args.data()));

    // 名片的两个 notify 地址各自随下标偏移一字节
    EXPECT_EQ(HCCL_SUCCESS, entity->GetNotifyDevShmAddr(7, shmAddr));
    EXPECT_EQ(reinterpret_cast<uint64_t>(devShmem + 7), shmAddr);
    EXPECT_EQ(HCCL_SUCCESS, entity->GetNotifyHostShmAddr(9, shmAddr));
    EXPECT_EQ(reinterpret_cast<uint64_t>(hostShmem + 9), shmAddr);

    // 越界下标两侧同判参数错误
    EXPECT_EQ(HCCL_E_PARA, entity->GetNotifyDevShmAddr(NOTIFY_TEST_NUM, shmAddr));
    EXPECT_EQ(HCCL_E_PARA, entity->GetNotifyHostShmAddr(NOTIFY_TEST_NUM, shmAddr));

    EXPECT_TRUE(EraseCpuDeviceThread(threadEntity.compatThreadHandle));
}

// 名片初始化失败路径：SQ 描述非法 -> 名片不就绪、提交器未初始化；shmem 地址未设 -> 取值报错
TEST_P(TestCpuTaskPipe, Ut_DpuEntity_Namecard_When_DescInvalidOrShmAddrUnset_Expect_ErrCode)
{
    FakeDputag mem;
    bool isCpuDeviceThread = false;
    uint64_t shmAddr = 0;
    uint8_t devShmem[NOTIFY_TEST_NUM] = {0};
    uint8_t hostShmem[NOTIFY_TEST_NUM] = {0};

    // 场景1：SQ 描述非法
    auto badSqEntity = MakeFakeCpuEntity("comm_badsq", isCpuDeviceThread);
    ASSERT_TRUE(isCpuDeviceThread);
    auto* badSqCpu = static_cast<CpuDeviceThread*>(badSqEntity.get());
    badSqCpu->SetQueueNamecard(
        QueueDescriptor{}, mem.CqDesc(), NOTIFY_TEST_NUM, reinterpret_cast<uint64_t>(hostShmem),
        reinterpret_cast<uint64_t>(devShmem), nullptr);
    // 名片不能进入「已就绪」，否则后续提交恒失败且无恢复路径
    EXPECT_FALSE(badSqCpu->IsNamecardReady());
    EXPECT_EQ(0u, badSqCpu->GetNotifyNum());
    // 提交器没被初始化，数据面提交直接失败
    EXPECT_EQ(HCCL_E_INTERNAL, badSqEntity->LocalCommFence());
    EXPECT_TRUE(EraseCpuDeviceThread(reinterpret_cast<ThreadHandle>(badSqEntity.get())));

    // 场景2：notify 容量已登记但两个 shmem 地址都没给，合法下标也要报内部错误，不能返回野地址
    auto noAddrEntity = MakeFakeCpuEntity("comm_noaddr", isCpuDeviceThread);
    ASSERT_TRUE(isCpuDeviceThread);
    auto* noAddrCpu = static_cast<CpuDeviceThread*>(noAddrEntity.get());
    noAddrCpu->SetQueueNamecard(mem.SqDesc(), mem.CqDesc(), NOTIFY_TEST_NUM, 0, 0, nullptr);
    EXPECT_TRUE(noAddrCpu->IsNamecardReady());
    EXPECT_EQ(HCCL_E_INTERNAL, noAddrEntity->GetNotifyDevShmAddr(0, shmAddr));
    EXPECT_EQ(HCCL_E_INTERNAL, noAddrEntity->GetNotifyHostShmAddr(0, shmAddr));
    EXPECT_EQ(HCCL_E_PARA, noAddrEntity->GetNotifyDevShmAddr(NOTIFY_TEST_NUM, shmAddr));
    EXPECT_EQ(HCCL_E_PARA, noAddrEntity->GetNotifyHostShmAddr(NOTIFY_TEST_NUM, shmAddr));
    EXPECT_TRUE(EraseCpuDeviceThread(reinterpret_cast<ThreadHandle>(noAddrEntity.get())));
}

// 名片正常路径：UpdateNotifyInfo 刷新地址/容量；提交 NBI / WRN 时 SQE 字段与 taskId 递增
TEST_P(TestCpuTaskPipe, Ut_DpuEntity_NotifyInfoAndSubmit_When_Normal_Expect_FieldsMatched)
{
    FakeDputag mem;
    bool isCpuDeviceThread = false;
    uint64_t shmAddr = 0;

    // 场景1：UpdateNotifyInfo 登记 4 个 notify 后收缩到 2 个
    auto upEntity = MakeFakeCpuEntity("comm_upd", isCpuDeviceThread);
    ASSERT_TRUE(isCpuDeviceThread);
    auto* upCpu = static_cast<CpuDeviceThread*>(upEntity.get());
    upCpu->SetQueueNamecard(mem.SqDesc(), mem.CqDesc(), 0, 0, 0, nullptr);
    ASSERT_TRUE(upCpu->IsNamecardReady());
    uint8_t devShmem[4] = {0};
    uint8_t hostShmem[4] = {0};
    uint32_t notifyIds[4] = {10U, 11U, 12U, 13U};
    upCpu->UpdateNotifyInfo(4, reinterpret_cast<uint64_t>(hostShmem), reinterpret_cast<uint64_t>(devShmem), notifyIds);
    EXPECT_EQ(4u, upCpu->GetNotifyNum());
    EXPECT_EQ(HCCL_SUCCESS, upEntity->GetNotifyDevShmAddr(3, shmAddr));
    EXPECT_EQ(reinterpret_cast<uint64_t>(devShmem + 3), shmAddr);
    EXPECT_EQ(HCCL_SUCCESS, upEntity->GetNotifyHostShmAddr(3, shmAddr));
    EXPECT_EQ(reinterpret_cast<uint64_t>(hostShmem + 3), shmAddr);
    EXPECT_EQ(HCCL_E_PARA, upEntity->GetNotifyDevShmAddr(4, shmAddr));
    uint32_t notifyId = 0;
    EXPECT_EQ(HCCL_SUCCESS, upEntity->GetDfxNotifyId(2, notifyId));
    EXPECT_EQ(12U, notifyId);
    // 再刷一次：容量收缩后按下标判越界
    upCpu->UpdateNotifyInfo(2, reinterpret_cast<uint64_t>(hostShmem), reinterpret_cast<uint64_t>(devShmem), notifyIds);
    EXPECT_EQ(2u, upCpu->GetNotifyNum());
    EXPECT_EQ(HCCL_E_PARA, upEntity->GetNotifyDevShmAddr(2, shmAddr));
    EXPECT_TRUE(EraseCpuDeviceThread(reinterpret_cast<ThreadHandle>(upEntity.get())));

    // 场景2：NBI / WRN 提交后 SQE 字段与序号
    mem.PokeSqPi(0);
    mem.PokeSqCi(0);
    auto wrEntity = MakeFakeCpuEntity("comm_wr", isCpuDeviceThread);
    ASSERT_TRUE(isCpuDeviceThread);
    DpuQueueNamecardParam param{};
    param.cqDesc = mem.CqDesc();
    param.sqDesc = mem.SqDesc();
    param.layout = mem.Layout();
    HcommThreadEntity threadEntity = MakeTestThreadEntity(*wrEntity);
    param.threadHandle = reinterpret_cast<ThreadHandle>(&threadEntity);
    ASSERT_EQ(0u, RunDpuQueueNamecardRestore(&param));

    const ChannelHandle channel = 0x5000ULL;
    void* dst = reinterpret_cast<void*>(0x1100ULL);
    const void* src = reinterpret_cast<const void*>(0x2200ULL);

    EXPECT_EQ(HCCL_SUCCESS, wrEntity->LocalChannelWriteNbi(channel, dst, src, 128));
    DpuSqe got = mem.PeekSqElem(0);
    EXPECT_EQ(static_cast<uint16_t>(DPU_OP_CHANNEL_WRITE_NBI), got.opKind);
    EXPECT_EQ(channel, got.u.channelWrite.channelHandle);
    EXPECT_EQ(0x1100ULL, got.u.channelWrite.dstAddr);
    EXPECT_EQ(0x2200ULL, got.u.channelWrite.srcAddr);
    EXPECT_EQ(128U, got.u.channelWrite.len);
    EXPECT_EQ(0u, got.taskId);

    EXPECT_EQ(
        HCCL_SUCCESS,
        wrEntity->LocalChannelWriteReduceWithNotify(channel, dst, src, 32, HCOMM_DATA_TYPE_INT32, HCOMM_REDUCE_SUM, 6));
    got = mem.PeekSqElem(1);
    EXPECT_EQ(static_cast<uint16_t>(DPU_OP_CHANNEL_WRITE_REDUCE_WITH_NOTIFY), got.opKind);
    EXPECT_EQ(channel, got.u.channelWriteReduceWithNotify.channelHandle);
    EXPECT_EQ(0x1100ULL, got.u.channelWriteReduceWithNotify.dstAddr);
    EXPECT_EQ(0x2200ULL, got.u.channelWriteReduceWithNotify.srcAddr);
    EXPECT_EQ(32U, got.u.channelWriteReduceWithNotify.count);
    EXPECT_EQ(static_cast<uint8_t>(HCOMM_DATA_TYPE_INT32), got.u.channelWriteReduceWithNotify.dataType);
    EXPECT_EQ(static_cast<uint8_t>(HCOMM_REDUCE_SUM), got.u.channelWriteReduceWithNotify.reduceOp);
    EXPECT_EQ(6U, got.u.channelWriteReduceWithNotify.notifyIdx);
    EXPECT_EQ(1u, got.taskId);
    EXPECT_EQ(2u, mem.pipeSqMeta()->pi);

    EXPECT_TRUE(EraseCpuDeviceThread(threadEntity.compatThreadHandle));
}

TEST_P(TestCpuTaskPipe, Ut_QueueNamecardRestore_When_ThreadHandleGiven_Expect_NamecardFilled)
{
    FakeDputag mem;
    bool isCpuDeviceThread = false;
    std::shared_ptr<Thread> entity;
    ASSERT_EQ(
        HCCL_SUCCESS,
        MakeCpuDeviceThread(
            THREAD_TYPE_CPU, "comm_k", 0, static_cast<uint32_t>(DevType::DEV_TYPE_950), isCpuDeviceThread, entity));
    ASSERT_TRUE(isCpuDeviceThread);

    DpuQueueNamecardParam param{};
    param.cqDesc = mem.CqDesc();
    param.sqDesc = mem.SqDesc();
    param.layout = mem.Layout();
    HcommThreadEntity threadEntity = MakeTestThreadEntity(*entity);
    param.threadHandle = reinterpret_cast<ThreadHandle>(&threadEntity);

    auto* dpuEntity = static_cast<CpuDeviceThread*>(entity.get());
    EXPECT_FALSE(dpuEntity->IsNamecardReady());
    EXPECT_FALSE(dpuEntity->GetSqSubmitter().IsInited());
    EXPECT_EQ(0u, RunDpuQueueNamecardRestore(&param));
    EXPECT_TRUE(dpuEntity->IsNamecardReady());
    EXPECT_EQ(param.cqDesc.base, dpuEntity->GetCqDesc().base);
    EXPECT_EQ(param.cqDesc.depth, dpuEntity->GetCqDesc().depth);
    // 名片一到手，SQ 生产侧即可用：AICPU 编排此后按 handle → 实体 → submitter 下发任务
    EXPECT_TRUE(dpuEntity->GetSqSubmitter().IsInited());
    EXPECT_EQ(param.sqDesc.base, dpuEntity->GetSqSubmitter().GetSqDesc().base);

    EXPECT_TRUE(EraseCpuDeviceThread(threadEntity.compatThreadHandle));
}

TEST_P(TestCpuTaskPipe, Ut_QueueNamecardRestore_When_ThreadHandleUnknown_Expect_OkWithoutNamecard)
{
    FakeDputag mem;
    // device 侧会先解引用句柄，句柄必须是有效实体地址；这里只让 compatThreadHandle
    // 不在登记表里，模拟销毁与投递竞争时名片无处可落
    HcommThreadEntity entity{};
    entity.abiHeader = {HCOMM_THREAD_ENTITY_VERSION, HCOMM_THREAD_ENTITY_MAGIC_WORD, sizeof(entity), 0};
    entity.compatThreadHandle = 0x1234ULL;

    DpuQueueNamecardParam param{};
    param.sqDesc = mem.SqDesc();
    param.cqDesc = mem.CqDesc();
    param.threadHandle = reinterpret_cast<ThreadHandle>(&entity);

    EXPECT_EQ(0u, RunDpuQueueNamecardRestore(&param)); // 名片落空，但不判投递失败
}

// ==================== 新方案的 host→device 类型判据与线程分派 ====================

TEST_P(TestCpuTaskPipe, Ut_ConvertTable_When_AicpuCpuPair_Expect_HostNotifyOnline)
{
    NotifyLoadType loadType = NotifyLoadType::DEVICE_NOTIFY;
    StreamType streamType = StreamType::STREAM_TYPE_DEVICE;
    // 无 TS 真流：取 DEVICE 会被读方误判为「有 device 流」，故与 (CPU,CPU) 同口径
    ASSERT_EQ(HCCL_SUCCESS, GetNotifyLoadType(COMM_ENGINE_AICPU, THREAD_TYPE_CPU, loadType));
    EXPECT_EQ(NotifyLoadType::HOST_NOTIFY, loadType);
    ASSERT_EQ(HCCL_SUCCESS, GetStreamType(COMM_ENGINE_AICPU, THREAD_TYPE_CPU, streamType));
    EXPECT_EQ(StreamType::STREAM_TYPE_ONLINE, streamType);

    // 对照：AICPU 的 TS 线程仍取 DEVICE，两条口径不得互相污染
    ASSERT_EQ(HCCL_SUCCESS, GetStreamType(COMM_ENGINE_AICPU, THREAD_TYPE_TS, streamType));
    EXPECT_EQ(StreamType::STREAM_TYPE_DEVICE, streamType);
}

TEST_P(TestCpuTaskPipe, Ut_CreateThread_When_ThreadTypeCpu_Expect_CpuThreadForBothEngines)
{
    for (CommEngine engine : {COMM_ENGINE_CPU, COMM_ENGINE_AICPU}) {
        std::shared_ptr<Thread> thread;
        ASSERT_EQ(
            HCCL_SUCCESS,
            CreateThread(
                engine, THREAD_TYPE_CPU, StreamType::STREAM_TYPE_ONLINE, 0, NotifyLoadType::HOST_NOTIFY, thread));
        ASSERT_NE(nullptr, thread);
        EXPECT_NE(nullptr, std::dynamic_pointer_cast<CpuThread>(thread));
        // 两条路的host壳同型，device 侧靠这一字段决定建哪类实体
        EXPECT_EQ(engine, thread->GetCommEngine());
        EXPECT_EQ(THREAD_TYPE_CPU, thread->GetThreadType());
    }
}

// ==================== cpu_abort_flag ====================

TEST_P(TestCpuTaskPipe, Ut_CpuAbortFlag_When_NotSet_Expect_False)
{
    // 未登记时检查恒为 false：控制面线程与老流程都走这条，不得误判
    EXPECT_FALSE(hccl::IsCpuAbortFlagSet());
}

TEST_P(TestCpuTaskPipe, Ut_CpuAbortFlag_When_Set_Expect_ReflectAbortFlag)
{
    std::atomic<bool> abortFlag{false};
    {
        hccl::ScopedCpuAbortFlag guard(&abortFlag);
        EXPECT_FALSE(hccl::IsCpuAbortFlagSet());

        abortFlag.store(true, std::memory_order_release);
        EXPECT_TRUE(hccl::IsCpuAbortFlagSet());
    }
    // 守卫析构后登记被清除，不再跟随 abortFlag
    EXPECT_FALSE(hccl::IsCpuAbortFlagSet());
    abortFlag.store(true, std::memory_order_release);
    EXPECT_FALSE(hccl::IsCpuAbortFlagSet());
}

TEST_P(TestCpuTaskPipe, Ut_CpuAbortFlag_When_SetRepeatedly_Expect_FirstFlagKept)
{
    std::atomic<bool> first{true};
    std::atomic<bool> second{false};
    {
        hccl::ScopedCpuAbortFlag guard(&first);
        // 重复登记被拒绝、不改写已有登记：仍读第一个 flag
        hccl::ScopedCpuAbortFlag duplicate(&second);
        EXPECT_TRUE(hccl::IsCpuAbortFlagSet());

        first.store(false, std::memory_order_release);
        second.store(true, std::memory_order_release);
        EXPECT_FALSE(hccl::IsCpuAbortFlagSet());
    }
    EXPECT_FALSE(hccl::IsCpuAbortFlagSet());
}

TEST_P(TestCpuTaskPipe, Ut_CpuThread_Abort_When_LegacyLaunched_Expect_NotSupport)
{
    MockInitDeps(DevType::DEV_TYPE_950);
    MOCKER(HrtSetXpuDevice).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER(aclrtDestroyStreamForce).stubs().with(mockcpp::any()).will(returnValue(ACL_SUCCESS));
    MOCKER(HrtResetXpuDevice).stubs().will(returnValue(HCCL_SUCCESS));

    CpuThread thread;
    Hccl::TaskServiceArgs args{"testCommId", 0};
    ASSERT_EQ(HCCL_SUCCESS, thread.InitLegacy(args));
    ASSERT_TRUE(thread.GetLegacy()->IsKernelLaunched());

    EXPECT_EQ(HCCL_E_NOT_SUPPORT, thread.RequestAbort());
    EXPECT_EQ(HCCL_E_NOT_SUPPORT, thread.WaitAbortDone(1));

    *static_cast<uint8_t*>(thread.GetLegacy()->GetDputagAddr()) = EXIT_SIGNAL;
    EXPECT_EQ(HCCL_SUCCESS, thread.DeInit());
}

TEST_P(TestCpuTaskPipe, Ut_CpuThread_Abort_When_NoKernel_Expect_NotSupport)
{
    CpuThread thread;
    ASSERT_EQ(nullptr, thread.GetTaskPipe());

    EXPECT_EQ(HCCL_E_NOT_SUPPORT, thread.RequestAbort());
    EXPECT_EQ(HCCL_E_NOT_SUPPORT, thread.WaitAbortDone(1));

    EXPECT_EQ(HCCL_E_NOT_SUPPORT, thread.WaitAbortDone(0));
}

INSTANTIATE_TEST_SUITE_P(
    PerLinkLayout, TestCpuTaskPipe, testing::Values(&DPU_TAG_LAYOUT_UB, &DPU_TAG_LAYOUT_PCIE),
    [](const testing::TestParamInfo<const DpuTagLayoutSpec*>& info) {
        return std::string(info.param == &DPU_TAG_LAYOUT_UB ? "UB" : "PCIE");
    });
