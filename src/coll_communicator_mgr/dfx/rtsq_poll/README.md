# CollRtsqPollCompletionDaemon RTSQ完成轮询守护模块说明

---

## 功能描述

`CollRtsqPollCompletionDaemon` 是 HCOMM 在 `coll_communicator_mgr/dfx/rtsq_poll/` 路径下的 AICPU RTSQ 完成轮询守护模块（L2 层），用于 **在集合通信域（Communicator）运行期间，由后台线程周期性地轮询所有通信域关联的 AICPU Stream 的 RTSQ 完成事件，推进 CI（Consumer Index）**。

核心能力：

1. **遍历通信域**：通过 `CollCommAicpuMgr::GetAllComms` 获取所有已注册的 `CollCommAicpu` 实例。
2. **状态过滤**：跳过 `INVALID` 和 `SUSPENDING` 状态的通信域，仅对活跃通信域执行轮询。
3. **线程级轮询**：对每个通信域的 `CommEngineResAicpuMgr` 持有的全部 AICPU 线程，获取其 `StreamLite` 的 `RtsqBase`，调用 `PollCompletion()` 推进 CI。
4. **读写锁保护**：通过 `CollCommAicpuMgr` 的 `shared_mutex` 和 `CommEngineResAicpuMgr` 的 `ThreadMutex` 两级读锁，确保轮询期间通信域和线程列表不被并发修改。
5. **时间敏感任务标记与水位提前唤醒**：`GetFuncType()` 返回 `DAEMON_FUNC_TYPE_TIME_SENSITIVE`；数据面 JFS 水位达阈值时直接调用 `AicpuDaemonService::GetInstance().Wake()` 提前唤醒后台线程，距上次全量执行不足 10ms 的轮次仅执行时间敏感类任务（本守护）；等满等待循环中数据面同样调用 `AicpuDaemonService::GetInstance().Wake()` 提前唤醒后台线程刷新 CI。

模块属于 DFX（Design For X）范畴，是 AICPU 软件轮询 CI 机制在 L2 层的入口。

---

## 目录描述

```text
rtsq_poll/
├── CMakeLists.txt                          # 顶层构建脚本，仅 add_subdirectory(aicpu)
└── aicpu/
    ├── CMakeLists.txt                      # 将 coll_rtsq_poll_completion_daemon.cc 加入 ccl_kernel 目标
    ├── coll_rtsq_poll_completion_daemon.h  # 类声明（单例，继承 Hccl::DaemonFunc）
    └── coll_rtsq_poll_completion_daemon.cc  # Call() 实现：遍历通信域 → 遍历线程 → PollCompletion
```

**定位与依赖声明**：**层级归属**：L2（`coll_communicator_mgr/dfx/rtsq_poll/`）；**编译归属**：Device 侧 `ccl_kernel`（`aicpu/CMakeLists.txt` 将 `coll_rtsq_poll_completion_daemon.cc` 加入 `ccl_kernel`）；**依赖头**：`src/legacy/ascend950/framework/communicator/aicpu/daemon/daemon_func.h`、`src/legacy/ascend950/unified_platform/resource/stream/aicpu/stream_lite.h` 与 `src/coll_communicator_mgr/communicator/device/coll_comm_aicpu_mgr.h`；**被谁调用**：`AicpuDaemonService`（`CollCommAicpuMgr::InitBackGroundThread` 注册后由后台线程周期调用 `Call()`）。

**目录特征**：

- 位于 `coll_communicator_mgr/dfx/rtsq_poll/`，隶属 L2 层 DFX 功能；
- 单例实例通过 `CollCommAicpuMgr::InitBackGroundThread` 注册到 `AicpuDaemonService`；
- 依赖外部：`daemon_func.h`（基类）、`coll_comm_aicpu_mgr.h`（通信域管理）、`stream_lite.h`（RTSQ 访问）。

---

## 接口描述

### 公共接口

| 接口 | 说明 |
|------|------|
| `static CollRtsqPollCompletionDaemon& GetInstance()` | 获取单例引用。 |
| `void Call() override` | 守护周期调用入口：遍历所有活跃通信域的 AICPU 线程，对每个线程的 RTSQ 执行 `PollCompletion()`，单个 RTSQ 异常经 `EXCEPTION_CATCH` 记日志后跳过该线程，不影响其余线程；外层 `TRY_CATCH_PRINT_ERROR` 兜底：异常只记日志不外抛，下一 tick 自动重试，进程不退出。 |
| `DaemonFuncType GetFuncType() const override` | 返回 `DAEMON_FUNC_TYPE_TIME_SENSITIVE`（时间敏感类）：被数据面水位提前唤醒的轮次仅执行此类任务。 |

### Daemon 注册与注销

| 时机 | 调用方 | 操作 |
|------|--------|------|
| 通信域初始化 | `CollCommAicpuMgr::InitBackGroundThread(devId)` | `AicpuDaemonService::Register(&CollRtsqPollCompletionDaemon::GetInstance())` |

注册后，`AicpuDaemonService::ServiceRun` 在后台线程中周期性调用 `Call()`。后台线程由 `StartMC2MaintenanceThread`（runtime 弱符号）启动，多个 Daemon 共享同一个后台线程。

数据面 `UbConnLite::MakeSureAvailableSpace` 在 JFS 水位达到 `sqDepth_ * JFS_WAKE_WATERMARK_RATIO`（默认 0.5）时直接调用 `AicpuDaemonService::GetInstance().Wake()`（合并式信号量）提前唤醒后台线程；距上次全量执行不足 10ms 的被唤醒轮次仅执行 `GetFuncType() == DAEMON_FUNC_TYPE_TIME_SENSITIVE` 的任务（本守护），其余守护保持 10ms 全量节奏。等满等待循环中数据面同样调用 `AicpuDaemonService::GetInstance().Wake()` 提前唤醒后台线程刷新 CI。

> **注意**：本模块无显式 `Unregister` 调用，Daemon 生命周期与进程一致。

---

## 调用周期

```mermaid
sequenceDiagram
    autonumber
    participant Mgr as CollCommAicpuMgr
    participant Svc as AicpuDaemonService
    participant Daemon as CollRtsqPollCompletionDaemon
    participant Comm as CollCommAicpu
    participant Thread as AICPU Thread
    participant DP as 数据面(UbConnLite)
    participant Rtsq as RtsqBase

    rect rgb(230, 245, 255)
    Note over Mgr: 通信域初始化阶段
    Mgr->>Svc: Register(&CollRtsqPollCompletionDaemon::GetInstance())
    Mgr->>Svc: StartMC2MaintenanceThread(ServiceRun, ...)
    end

    rect rgb(230, 255, 230)
    Note over Daemon, Rtsq: 后台线程周期调用
    loop 每个 Daemon 周期
    alt 全量轮(距上次全量执行 >= 10ms)
    Svc->>Daemon: Call()
    else 提前唤醒轮(距上次全量执行 < 10ms)
    Note over Svc, Daemon: 仅执行 GetFuncType()==DAEMON_FUNC_TYPE_TIME_SENSITIVE 的任务
    Svc->>Daemon: Call()
    end
    Daemon->>Mgr: GetAllComms(aicpuCommInfo) [shared_lock]
    loop 每个活跃通信域
    Daemon->>Comm: GetCommEngineResMgr()
    Daemon->>Comm: GetAllThread() [shared_lock]
    loop 每个 AICPU 线程
    Daemon->>Thread: GetStreamLitePtr()
    Daemon->>Rtsq: GetRtsq()
    Daemon->>Rtsq: PollCompletion()
    end
    end
    end
    end

    rect rgb(255, 245, 220)
    Note over DP, Daemon: 数据面水位提前唤醒与等满等待循环唤醒
    DP->>Svc: AicpuDaemonService::GetInstance().Wake() [合并式信号量]
    Svc->>Daemon: 提前唤醒轮次仅执行时间敏感任务 Call()
    DP->>Svc: AicpuDaemonService::GetInstance().Wake() [等满等待循环提前唤醒]
    Svc->>Daemon: 提前唤醒轮次仅执行时间敏感任务 Call()
    Daemon->>Rtsq: PollCompletion()
    end
```

---

## 使用限制

| 类别 | 约束 |
|------|------|
| **平台依赖** | 仅 `DEV_TYPE_950` / `DEV_TYPE_960` 设备启用（由 `CollCommAicpuMgr::InitBackGroundThread` 调用时机决定）。 |
| **线程模型** | Daemon `Call()` 在 `StartMC2MaintenanceThread` 启动的后台线程中执行，与数据面线程分离。 |
| **异常兜底** | `Call()` 内 `PollCompletion` 链路（如 `QuerySqHead -> QuerySqStatusByType` 的 hal 查询失败）会 THROW；每个 RTSQ 的 `PollCompletion()` 由 `EXCEPTION_CATCH` 捕获，单个 RTSQ 异常仅记日志并跳过该线程，其余线程继续轮询；外层 `TRY_CATCH_PRINT_ERROR` 捕获其余全部异常，仅打印日志不外抛，后台线程不退出，下一 tick 自动重试。 |
| **唤醒与节拍** | 数据面水位提前唤醒与等满等待循环中的唤醒（`AicpuDaemonService::Wake`，合并式信号量）仅执行 `GetFuncType() == DAEMON_FUNC_TYPE_TIME_SENSITIVE` 的任务（本守护）；全量任务（含非时间敏感守护）按 `lastFullRoundTime_` 锚点保持 10ms 节奏。 |
| **并发安全** | 通过 `CollCommAicpuMgr` 的 `shared_mutex`（通信域级）和 `CommEngineResAicpuMgr` 的 `ThreadMutex`（线程级）两级读锁保护，确保遍历期间列表不被修改。 |
| **状态过滤** | `INVALID` 和 `SUSPENDING` 状态的通信域被跳过，不执行轮询。 |
| **层级归属** | L2（`coll_communicator_mgr`），与 L3 层 `RtsqPollCompletionDaemon` 功能对称，区别在于遍历通信域的来源不同（`CollCommAicpuMgr` vs `AicpuThreadProcess`）。 |
| **依赖方向** | 依赖 `legacy/ascend950` 的 `daemon/daemon_func.h`、`unified_platform/resource/stream/aicpu/stream_lite.h` 与 L2 的 `communicator/device/coll_comm_aicpu_mgr.h`，符合分层依赖方向约束。 |
