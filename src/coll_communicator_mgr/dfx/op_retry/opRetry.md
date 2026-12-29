# opRetry模块代码解析

## 功能描述

opRetry模块是HCOMM集合通信基础库中的 **算子级重执行子系统（Operator-level Retry Subsystem）**，负责在AICPU算子执行过程中检测可恢复的故障（SDMA UB错误、链路中断等），并通过Host Agent/Server + AICPU状态机的协同控制流程，完成故障算子的"停流 → 清资源 → 链路检查 → 恢复transport → 重置notify → 重执行"全链路闭环。该模块横跨Host侧和AICPU侧两个运行环境：

- **Host侧**：以每个通信域（per-group）为单位运行Server/Agent两套状态机。Server仅在root rank上创建，集中管理组内所有Agent的故障状态；每个rank上独立运行Agent状态机，与本rank的AICPU通过H2D/D2H通道交互。两个状态机之间通过基于Host NIC的 `Hccl::Socket` 发送 `RetryCommand`/`AgentRetryInfo` 进行命令与响应的同步，并通过linkTimeout等时长约束保证不阻塞主线程。
- **AICPU侧**：以 `HcclOpExecFSM` 状态机包裹算子展开函数（`gHcclUnfoldFunc`），并通过 `OpRetryLite`（`AicpuOpRetryHdcHandler`）从Host Agent接收 `OpRetryKfcCommand`、向Host上报 `OpRetryKfcStatus`/`OpRetryKfcErrType`。故障判定后由状态机自动进入STOPPING/STOPPED/WAIT_RETRY/RETRY子流程，最终通过 `RetryOrchestrateHcclOp` 重新调用展开函数完成重执行。

核心能力包括：

1. 算子重执行注册/注销（每个通信域一个 `OpRetryManager` 实例）
2. AICPU故障检测（error CQE检测 + `NeedRetry` 标记 + `OpRetryKfcCommand::OPRETRY_STOP_LAUNCH`）
3. Server集中决策：根据Agent上报的 `OpRetryKfcErrType`、`opInfo.kfcRetryInfo.opId` 等决定是否进入重执行、选择参与重执行的rank集合（集合通信走所有rank；当前不支持Send/Recv/BatchSendRecv）
4. 停流（StopAICPU → StopStream → ClearStream → StopTransport）+ 重置notify + 恢复transport + AICPU链路一致性校验
5. 重执行约束校验（`CheckRetryInfo` → `CheckOpName`/`CheckMaxRetryCnt`/`CheckLinkStates`）：算子tag/index一致性、重试次数与linkState校验。**Ascend 950PR&950DT系列产品限制**：因暂不支持跨超借轨，`AgentRetryInfo::linkState` 全代码无写入路径，初始值恒为 `true`（见 [op_retry_host_def.h](./host/op_retry_host_def.h)），因此 `CheckLinkStates` 在Ascend 950PR&950DT系列产品上实际为恒通过、不参与重决。
6. 重执行失败上报：`RETRY_CMD_RETRY_FAIL` / `RETRY_CMD_RETRY_CONSTRAINT_FAIL` 下发 + `isNeedReportOpRetryErr` 标记 + `SendTaskExceptionByMBox`（AICPU通过Mailbox通知TSFW）
7. AICPU状态机：`HcclOpExecFSM`（INIT → LAUNCH → WAIT_END → STOPPING → STOPPED → WAIT_RETRY → RETRY → END，含STOP_LAUNCH/ERROR异常出口）
8. Ns快恢集成：通过 `isPaused_`/`isAgentStateWaitResume_`/`isServerStateWaitResume_` 协调agent/server进入 `*_WAIT_RESUME` 状态等待Ns恢复完成

> **注意**：Ascend 950PR&950DT系列产品算子重执行当前 **不支持** RDMA重连、跨超借轨、BSR算子重执行，源码中保留了相关变量和函数但暂未启用（相关Server/Agent状态机直接跳过对应逻辑）。

---

## 目录描述

```text
op_retry/
├── op_retry_common_def.h                # Common type definitions: CollCommConnections / HcclOpIdentifier (operator identity: tag / index / streamId / opType / isSendRecv / srcRank / dstRank)
├── host/                                    # Host侧算子重执行（Server/Agent状态机 + 管理器）
│   ├── op_retry_host_def.h                  # Host侧类型与常量：RetryState枚举（50+状态，含正常运行/重执行/暂停恢复/约束失败）、RetryCommand枚举、OpRetryAgentInfo / AgentRetryInfo / RetryCommandInfo
│   ├── op_retry_base.h                      # OpRetryBase公共基类、RetryContext状态机上下文、OpRetryAgentParam、OpRetryChannelDeviceMem、LinkPortStatus、OP_RETRY_MAX_CNT=3 等常量
│   ├── op_retry_manager.h                   # OpRetryManager声明：per-group管理器，注册Server/Agent、重执行状态监控
│   ├── op_retry_manager.cc                  # OpRetryManager实现：RegisterOpRetryMachine、RetryStateMonitor、状态机驱动线程
│   ├── op_retry_server.h                    # OpRetryServerBase及状态处理子类
│   ├── op_retry_server.cc                   # OpRetryServer状态机实现：ProcessEvent、SetNeedRetryServerRank、CheckRetryInfo（含CheckOpName/CheckMaxRetryCnt/CheckLinkStates）、下发Server命令
│   ├── op_retry_agent.h                     # OpRetryAgentBase / Running / Response / WaitCmd / PollAicpuStop / RetryFail / WaitResume
│   └── op_retry_agent.cc                    # OpRetryAgent状态机实现：与本rank AICPU通过H2D/D2H通道交互，构造AgentRetryInfo上报Server、执行Server下发命令
└── device/                                  # AICPU侧算子重执行（状态机 + HDC句柄）
    ├── aicpu_op_retry_hdc_handler.h         # AicpuOpRetryHdcHandler声明：重执行专用HDC读写封装，与ns快恢的handler相互独立
    ├── aicpu_op_retry_hdc_handler.cc        # AicpuOpRetryHdcHandler实现：GetKfcCommand / GetChannelInfo / SetKfcExecStatus
    ├── aicpu_op_retry_aicpu_def.h           # AICPU公共枚举：HcclOpExecFSM状态机（INIT/LAUNCH/WAIT_END/STOPPING/STOPPED/CHANGE_LINK/WAIT_RETRY/RETRY/END/ERROR/STOP_LAUNCH）
    ├── aicpu_op_retry_lite.h                # OpRetryLite声明：包装AicpuOpRetryHdcHandler接收OpRetryKfcCommand / 上报OpRetryKfcStatus & OpRetryKfcErrType
    ├── aicpu_op_retry_lite.cc               # OpRetryLite实现：等待Host下发命令、解析OpRetryKfcCommand、上报状态/错误
    ├── aicpu_opunfold_kernel.h              # AICPU入口声明：RunAicpuOpUnfold
    └── aicpu_opunfold_kernel.cc             # AICPU入口实现：HcclOpExecFSM状态机主循环、RetryOrchestrateHcclOp重执行调度、SendTaskExceptionByMBox
```

### 文件间关系

| 文件 | 功能 | 依赖关系 |
|------|------|----------|
| `op_retry_common_def.h` | Host/device共用定义：`CollCommConnections`、`HcclOpIdentifier`、`HcclCcKernelParam`；重执行HDC协议（H2D的 `hcomm::OpRetryKfcCommand`/`OpRetryKfcCommandInfo`，D2H的 `hcomm::OpRetryKfcStatus`/`OpRetryKfcErrType`/`KfcRetryInfo`/`OpRetryKfcExecStatus`）及日志辅助 `GetReadableOpRetryKfcCommand`/`GetReadableOpRetryKfcStatus` | 包含hccl_types.h和hccl_launch.h，由Host/device使用；与legacy kfc.h的 `Hccl::` 定义相互独立 |
| `op_retry_host_def.h` | Host侧枚举与结构体：`RetryState`（50+状态，含Server/Agent完整生命周期）、`RetryCommand`（Server→Agent命令集合）、`OpRetryAgentInfo`、`AgentRetryInfo`、`RetryCommandInfo` | 依赖共享定义、IP类型和同步原语 |
| `op_retry_base.h` | Host侧基础抽象：`OpRetryBase`（Server/Agent共同基类，提供事件/错误处理及通信/资源辅助方法）、`RetryContext`（per-group共享上下文，保存group、状态、HDC与资源引用）、`OpRetryAgentParam`（Agent注册参数）、`OpRetryChannelDeviceMem`（channel设备内存）、`LinkPortStatus`、`OP_RETRY_MAX_CNT=3` | 依赖 `op_retry_common_def.h`、`op_retry_host_def.h` |
| `op_retry_manager.h/.cc` | per-group管理器（实际按group划分）：`OpRetryManager::RegisterOpRetryMachine` 注册Server/Agent；`RetryStateMonitor` 循环调用 `RetryContext::Request()` 驱动状态机 | 依赖 `op_retry_base.h`；创建并管理 `OpRetryServerBase` / `OpRetryAgentBase` 实例；读取coll communicator拓扑与channels |
| `op_retry_server.h/.cc` | Server状态机（root rank上1个）：决策者；接收Agent上报的 `AgentRetryInfo`，根据 `OpRetryKfcErrType`、`HcclOpIdentifier` 决定是否进入重执行；`CheckRetryInfo`（含 `CheckOpName`/`CheckMaxRetryCnt`/`CheckLinkStates`）校验重执行约束；通过Server命令协调重执行 | 依赖 `op_retry_base.h`、`op_retry_manager.h`；通过基于Host NIC的 `Hccl::Socket` 与各rank Agent通信；调用coll communicator接口执行停流/清资源/恢复transport |
| `op_retry_agent.h/.cc` | 接收Server命令，向H2D写OpRetryKfcCommand，从D2H读OpRetryKfcExecStatus，并上报AgentRetryInfo | 使用OpRetryBase的HDC和资源辅助方法，OpRetryLite运行在AICPU侧 |
| `aicpu_op_retry_aicpu_def.h` | AICPU状态机枚举 `HcclOpExecFSM`（INIT/LAUNCH/WAIT_END/STOPPING/STOPPED/CHANGE_LINK/WAIT_RETRY/RETRY/END/ERROR/STOP_LAUNCH） | 包含op_retry_common_def.h，由aicpu_opunfold_kernel.cc使用 |
| `aicpu_op_retry_hdc_handler.h/.cc` | 重执行专用HDC读写封装 `AicpuOpRetryHdcHandler`：`GetKfcCommand` 读H2D命令、`GetChannelInfo` 读channel资源地址、`SetKfcExecStatus` 写D2H状态与重试信息 | 依赖HDC和 `op_retry_common_def.h`；与ns快恢的 `communicator/device/hccl_aicpu_hdc_handler.h` 相互独立，各自绑定自己的HDC通道对 |
| `aicpu_op_retry_lite.h/.cc` | AICPU侧HDC句柄封装 `OpRetryLite`（组合持有 `AicpuOpRetryHdcHandler`）：接收Host Agent下发的 `OpRetryKfcCommand`（含 `OPRETRY_STOP_LAUNCH`/`OPRETRY_STOP_EXEC` 等），向Host上报 `OpRetryKfcStatus`/`OpRetryKfcErrType` | 依赖HDC和op_retry_common_def.h，由aicpu_opunfold_kernel.cc与背景模块调用 |
| `aicpu_opunfold_kernel.h/.cc` | AICPU算子展开入口：`RunAicpuOpUnfold` 包裹 `gHcclUnfoldFunc`；`HcclOpExecFSM` 状态机主循环；`RetryOrchestrateHcclOp` 重新调用展开函数；`SendTaskExceptionByMBox` 通过Mailbox通知TSFW；`isNeedReportOpRetryErr` 标记重执行异常上报 | 依赖 `aicpu_op_retry_aicpu_def.h`、`aicpu_op_retry_lite.h`；调用HCCL算子展开API；由Host按配置的 `retryMaxCnt_` 校验重执行次数 |

### opRetry文件交互

```mermaid
flowchart LR
    HCCL[HCCL算子]

    subgraph Host侧
        Manager[OpRetryManager]
        Server[OpRetryServer<br/>状态机]
        Agent[OpRetryAgent<br/>状态机]
        Ctx[Per-group<br/>RetryContext]
        CollComm[CollComm]
        Socket[Host Socket]
    end

    subgraph AICPU侧
        FoldKernel[RunAicpuOpUnfold<br/>HcclOpExecFSM]
        Lite[OpRetryLite<br/>AicpuOpRetryHdcHandler]
        Unfold[gHcclUnfoldFunc]
        HDC[HDC通道]
    end

    subgraph外部组件
        Runtime[Runtime/Tsfw]
        MBox[Mailbox]
    end

    HCCL -->|RegisterOpRetryMachine| Manager
    Manager -->|RegisterServerRetryMachine| Server
    Manager -->|RegisterAgentRetryMachine| Agent
    Server --> Ctx
    Agent --> Ctx
    Server <-->|RetryCommand/<br/>AgentRetryInfo| Socket
    Agent <-->|RetryCommand/<br/>AgentRetryInfo| Socket
    Agent -->|清理流/更新channel/<br/>重置 notify| CollComm
    Ctx --> CollComm

    FoldKernel -->|OpRetrySetStatus| Lite
    Lite -->|OpRetryKfcCommand| FoldKernel
    Agent <-->|H2D OpRetryKfcCommand/<br/>D2H OpRetryKfcExecStatus| HDC
    HDC <--> Lite
    FoldKernel --> Unfold

    FoldKernel -->|SendTaskExceptionByMBox| MBox
    MBox --> Runtime
```

> AICPU kernel感知 `FLAG_RETRYING` 后，经 `OpRetryLite` 向D2H上报 `SDMA_UB`。Host Agent轮询D2H，再通过socket将故障信息上报Server。`RetryStateMonitor` 循环调用 `retryCtx->Request()`，驱动Server或Agent状态机。

---

## 流程描述

### 注册流程

#### Host侧注册流程

```mermaid
sequenceDiagram
    participant HCCL
    participant Manager as OpRetryManager
    participant CollComm
    participant Server as OpRetryServerBase
    participant Agent as OpRetryAgentBase
    participant Context as RetryContext

    Note over HCCL,Context: 通信域初始化阶段

    HCCL->>Manager: RegisterOpRetryMachine(agentParam, rankSize, isRoot, serverConnections)
    Note right of Manager: per-group创建管理器<br/>首次注册时实例化

    Manager->>Context: 构造RetryContext
    Note right of Context: 收集streams/notifyIds<br/>groupInfo/identifier等

    alt root rank
        Manager->>Server: make_shared<OpRetryServerRunning>()
        Note right of Server: 仅在group内rank 0创建<br/>初始化状态机实例
    end

    Manager->>Agent: make_shared<OpRetryAgentRunning>()
    Note right of Agent: 每个rank创建一个<br/>初始化本rank Agent

    Server->>Server: SetRetryState(RETRY_STATE_SERVER_RUNNING, retryBase)
    Agent->>Agent: SetRetryState(RETRY_STATE_AGENT_RUNNING, retryBase)
```

> Server启动后直接进入 `RETRY_STATE_SERVER_RUNNING`（见 [op_retry_manager.cc](./host/op_retry_manager.cc) `SetRetryState(RETRY_STATE_SERVER_RUNNING, ...)`），源码中没有独立的 `SERVER_INIT` / `SERVER_MONITOR` 状态；`RetryStateMonitor` 是一个独立的后台线程，循环调用 `retryCtx->Request()`，经 `OpRetryBase::Handle` 驱动当前Server或Agent状态处理对象。

#### AICPU侧注册流程

```mermaid
sequenceDiagram
    participant Comm as CollCommAicpu
    participant OpUnfold as RunAicpuOpUnfold
    participant FSM as HcclOpExecFSM
    participant Unfold as gHcclUnfoldFunc
    participant Lite as OpRetryLite
    participant HDC
    participant Agent as Host Agent
    Note over Comm,Agent: 重执行已使能，以下为初始化与首次展开的成功路径
    Comm->>Comm: InitHDCommunicate
    Comm->>Lite: Init(opRetryControlTransferH2D_, opRetryStatusTransferD2H_)
    Lite->>Lite: 创建AicpuOpRetryHdcHandler，重置lastCmd_
    Note over OpUnfold,Agent: 后续算子进入AICPU kernel
    OpUnfold->>FSM: UnfoldWithOpRetry，初始状态INIT
    FSM->>FSM: HcclOpExecFsmInitProcess填充opId并检查recoveryStatus_
    FSM->>Lite: OpRetrySetStatus(OPRETRY_RUNNING, NONE, initRetryInfo)
    Lite->>HDC: D2H写入OpRetryKfcExecStatus
    Note over HDC,Agent: Agent后台线程通过GetRetryInfo轮询D2H
    FSM->>FSM: INIT → LAUNCH
    FSM->>Unfold: gHcclUnfoldFunc(opParamData)
    Unfold-->>FSM: HCCL_SUCCESS
    FSM->>FSM: 正常下发后进入WAIT_END
```

### 正常运行流程

```mermaid
sequenceDiagram
    participant Agent as OpRetryAgent(RUNNING)
    participant AICPU as HcclOpExecFSM
    participant Lite as OpRetryLite
    participant Server as OpRetryServer(RUNNING)
    participant Monitor as RetryStateMonitor
    participant CollComm

    Note over Agent,CollComm: 正常运行

    AICPU->>Lite: INIT上报OpRetryKfcStatus(OPRETRY_RUNNING)
    Lite->>Agent: OpRetryKfcStatus
    Agent->>Server: AgentRetryInfo(opInfo.kfcStatus=OPRETRY_RUNNING)

    loop定时监控
        Monitor->>Agent: RetryContext::Request / OpRetryBase::Handle
        Monitor->>Server: RetryContext::Request / OpRetryBase::Handle
        Note right of Monitor: Agent和Server分别由各自线程驱动
    end

    AICPU->>AICPU: 算子正常完成
    AICPU->>Lite: 上报OpRetryKfcStatus(END)
    Lite->>Agent: OpRetryKfcStatus
    Agent->>Agent: 状态保持RUNNING
```

### 重执行触发流程

```mermaid
sequenceDiagram
    participant AICPU as AICPU FSM
    participant Lite as OpRetryLite
    participant Agent as Host Agent
    participant Server as Host Server
    participant CollComm as Host CollComm
    participant Tsfw as Runtime/Tsfw
    Note over AICPU,Server: H2D/D2H箭头表示共享内存传递，Server/Agent通过socket通信
    AICPU->>AICPU: 检测到FLAG_RETRYING，进入STOPPING
    AICPU->>Lite: 上报OPRETRY_STOP_LAUNCH + SDMA_UB
    Lite-->>Agent: D2H中的OpRetryKfcExecStatus
    Agent->>Agent: AGENT_RUNNING → RESP_AICPU_ERR
    Agent->>Server: IssueResponse(AgentRetryInfo)，携带错误与opId
    Agent->>Agent: WAIT_CMD_STOP_AICPU
    Server->>Server: SERVER_RUNNING → HANDLE_ALL_ERR
    Server->>Server: SetNeedRetryServerRank选择参与rank，进入CMD_STOP_AICPU
    Note right of Server: 当前Ascend 950PR&950DT系列产品的集合通信选择全部rank
    Server->>Agent: RETRY_CMD_STOP_AICPU
    Agent->>Lite: H2D OPRETRY_STOP_LAUNCH
    Agent->>Agent: POLL_AICPU_STOPED等待D2H停止下发状态
    Agent->>Server: RESP_AICPU_STOPED
    Server->>Agent: RETRY_CMD_STOP_STREAM
    Agent->>CollComm: ClearThreadWithOpId(HCCL_STREAM_STOP)
    Agent->>Lite: H2D OPRETRY_STOP_EXEC
    Lite-->>AICPU: OPRETRY_STOP_EXEC
    AICPU->>AICPU: STOPPING → STOPPED
    AICPU->>Lite: SQ边界校验通过，上报OPRETRY_STOP_EXEC，进入WAIT_RETRY
    Lite-->>Agent: D2H OPRETRY_STOP_EXEC
    Agent->>Server: RESP_STREAM_STOPED
    Server->>Agent: RETRY_CMD_CLEAR_STREAM
    Agent->>CollComm: ClearThreadWithOpId(HCCL_STREAM_CLEAR)
    Agent->>Server: RESP_STREAM_CLEARED
    Server->>Agent: RETRY_CMD_STOP_TRANSPORT
    Agent->>CollComm: SetChannelStatusForStop
    Agent->>Server: RESP_STOP_TRANSPORT
    Server->>Agent: RETRY_CMD_CHECK_OPNAME
    Agent->>Agent: GetRetryInfo刷新本地执行信息
    Agent->>Server: RESP_CHECK_INFO
    Server->>Server: WAIT_CHECK_INFO → CHECK_OP
    Server->>Server: CheckRetryInfo(CheckOpName / CheckMaxRetryCnt / CheckLinkStates)
    alt约束通过
        Server->>Agent: RETRY_CMD_CHECK_LINK
        Agent->>Agent: 等待retryHoldTime或retryIntervalTime
        Agent->>Server: IssueLinkPortCheckResult，Ascend 950PR&950DT系列产品仅携带cmd
        Server->>Server: WAIT_LINK_CHECKED → CHECK_ALL_LINK → CMD_RESUME_TRANSPORT
        Note over Server,Agent: Ascend 950PR&950DT系列产品跳过跨超借轨与ChangeLinkInfo交换
        Server->>Agent: RETRY_CMD_RESUME_TRANSPORT
        Agent->>CollComm: SetChannelStatusForResume
        Agent->>Server: RESP_RESUME_TRANSPORT
        Server->>Agent: RETRY_CMD_RESET_NOTIFY
        Agent->>CollComm: ResetNotify
        Agent->>Server: RESP_NOTIFY_RESETED
        Server->>Agent: RETRY_CMD_CAN_RETRY
        Agent->>Lite: H2D OPRETRY_RETRY
        Lite-->>AICPU: OPRETRY_RETRY + channelInfo
        AICPU->>AICPU: ResetOpRetryException / Clean / Resume，进入RETRY
        AICPU->>AICPU: RetryOrchestrateHcclOp / gHcclUnfoldFunc
        AICPU->>Lite: 上报OPRETRY_STOP_LAUNCH / OPRETRY_RUNNING / END
        Lite-->>Agent: D2H匹配任一上述状态
        Agent->>Agent: ReleaseChannelsDeviceMem
        Agent->>Server: RESP_AICPU_RETRYEND
        Agent->>Agent: AGENT_RUNNING
        Server->>Server: WAIT_CAN_RETRY → SERVER_RUNNING
        Note over AICPU,Server: Host结束本轮协调，故障算子的后续执行由Device FSM推进
    else约束失败
        Server->>Server: SERVER_RETRY_FAIL，按上报标志选择失败命令
        Server->>Agent: RETRY_CMD_RETRY_CONSTRAINT_FAIL / RETRY_CMD_RETRY_FAIL
        Server->>Server: SERVER_RUNNING
        Agent->>Agent: AGENT_RETRY_FAIL / ReleaseChannelsDeviceMem
        Agent->>Lite: H2D OPRETRY_REPORT_RETRY_ERR / OPRETRY_EXIT
        Agent->>Agent: AGENT_RUNNING
        opt AICPU收到OPRETRY_REPORT_RETRY_ERR
            Lite-->>AICPU: OPRETRY_REPORT_RETRY_ERR
            AICPU->>Tsfw: SendTaskExceptionByMBox
        end
    end
```

### Server重执行状态转移

Server启动后**直接进入 `RUNNING`**（即 `RETRY_STATE_SERVER_RUNNING`，对应源码见 [op_retry_manager.cc](./host/op_retry_manager.cc)），源码中不存在 `INIT` / `MONITOR` 状态。下文按"功能阶段"拆分为4个子图。

> 下图Server状态名省略 `RETRY_STATE_` 前缀，其中 `RUNNING` 对应 `RETRY_STATE_SERVER_RUNNING`。定义见 [op_retry_host_def.h](./host/op_retry_host_def.h)，迁移表见 [op_retry_server.h](./host/op_retry_server.h)。

#### RUNNING入口与约束检查

```mermaid
stateDiagram-v2
    direction LR
    [*] --> RUNNING: RegisterServerRetryMachine
    RUNNING --> RUNNING: 正常保活
    RUNNING --> HANDLE_ALL_ERR: 收到SDMA_UB/EXEC_CONSTRAINT
    HANDLE_ALL_ERR --> CMD_STOP_AICPU: 收集故障并选择参与rank
    CHECK_OP --> SERVER_RETRY_FAIL: CheckRetryInfo失败
```

#### 命令下发链路

```mermaid
stateDiagram-v2
    direction LR
    CMD_STOP_AICPU --> WAIT_AICPU_STOPED: RETRY_CMD_STOP_AICPU
    WAIT_AICPU_STOPED --> CMD_STOP_STREAM: 收齐RESP_AICPU_STOPED
    CMD_STOP_STREAM --> WAIT_STREAM_STOPED: RETRY_CMD_STOP_STREAM
    WAIT_STREAM_STOPED --> CMD_CLEAR_STREAM: 收齐RESP_STREAM_STOPED
    CMD_CLEAR_STREAM --> WAIT_STREAM_CLEARED: RETRY_CMD_CLEAR_STREAM
    WAIT_STREAM_CLEARED --> CMD_STOP_TRANSPORT: 收齐RESP_STREAM_CLEARED
    CMD_STOP_TRANSPORT --> WAIT_STOP_TRANSPORT: RETRY_CMD_STOP_TRANSPORT
    WAIT_STOP_TRANSPORT --> CMD_CHECK: 收齐RESP_STOP_TRANSPORT
    CMD_CHECK --> WAIT_CHECK_INFO: RETRY_CMD_CHECK_OPNAME
    WAIT_CHECK_INFO --> CHECK_OP: 收齐RESP_CHECK_INFO
    CHECK_OP --> CMD_CHECK_LINK: CheckRetryInfo通过
    CMD_CHECK_LINK --> WAIT_LINK_CHECKED: RETRY_CMD_CHECK_LINK
    WAIT_LINK_CHECKED --> CHECK_ALL_LINK: 收齐LinkPortStatus
    CHECK_ALL_LINK --> CMD_RESUME_TRANSPORT: Ascend 950PR&950DT系列产品跳过借轨
    CMD_RESUME_TRANSPORT --> WAIT_RESUME_TRANSPORT: RETRY_CMD_RESUME_TRANSPORT
    WAIT_RESUME_TRANSPORT --> CMD_RESET_NOTIFY: 收齐RESP_RESUME_TRANSPORT
    CMD_RESET_NOTIFY --> WAIT_NOTIFY_RESETED: RETRY_CMD_RESET_NOTIFY
    WAIT_NOTIFY_RESETED --> CMD_CAN_RETRY: 收齐RESP_NOTIFY_RESETED
```

#### 重执行与终结

```mermaid
stateDiagram-v2
    direction LR
    CMD_CAN_RETRY --> WAIT_CAN_RETRY: RETRY_CMD_CAN_RETRY
    WAIT_CAN_RETRY --> RUNNING: 收齐RESP_AICPU_RETRYEND
    WAIT_CAN_RETRY --> SERVER_RETRY_FAIL: 收到RESP_RUNNING_ERR
    SERVER_RETRY_FAIL --> RUNNING: 下发失败命令完成
```

#### Ns快恢（Server侧）

```mermaid
stateDiagram-v2
    direction LR
    RUNNING --> WAIT_RESUME: Ns快恢触发
    WAIT_RESUME --> RUNNING: 恢复完成
```

> **Ascend 950PR&950DT系列产品简化说明**（与跨超借轨相关，已在源码中保留相关Server状态但跳过对应逻辑）：
>
> - `CHECK_OP → SERVER_RETRY_FAIL` 中的链路校验依赖 `AgentRetryInfo::linkState`，该字段在Ascend 950PR&950DT系列产品上始终为初始值 `true`，因此此项校验通过（见 [op_retry_base.cc](./host/op_retry_base.cc)）。
> - `OpRetryServerWaitLinkInfo`（状态 `RETRY_STATE_WAIT_LINK_CHECKED`）接收的是Agent上报的**空 `LinkPortStatus`**（仅 `cmd` 字段），不包含主备网口信息；它不参与任何实际链路判断，仅作为Ascend 950PR&950DT系列产品不支持跨超借轨的占位流程（见 [op_retry_server.cc](./host/op_retry_server.cc)）。
> - `OpRetryServerCheckAllLink`（状态 `RETRY_STATE_CHECK_ALL_LINK`）拿到所有Agent的linkPortStatus后，**不构造也不校验 `ChangeLinkInfo`**，直接跳转至 `RETRY_STATE_CMD_RESUME_TRANSPORT`（见 [op_retry_server.cc](./host/op_retry_server.cc)）。
> - `OpRetryServerIssueChangeLinkAndResume`（状态 `RETRY_STATE_CMD_RESUME_TRANSPORT`）**不下发 `ChangeLinkInfo`**，仅把自己替换为 `OpRetryServerIssueCmd` 实例，由后续 `RETRY_STATE_CMD_RESUME_TRANSPORT` 沿用通用命令下发链路给所有Agent发 `RETRY_CMD_RESUME_TRANSPORT`（见 [op_retry_server.cc](./host/op_retry_server.cc)）。

### Agent重执行状态转移

Agent状态机在源码中按 `RETRY_AGENT_*` 三张迁移表（`RETRY_AGENT_RESP_STATE_LABEL` / `RETRY_AGENT_WAITCMD_STATE_LABEL` / `RETRY_AGENT_POLLAICPU_STATE_LABEL`，见 [op_retry_agent.h](./host/op_retry_agent.h)）组织，内部细分为 ~25个 `RETRY_STATE_*` 子状态；为便于阅读，下文按"功能阶段"归并展示，并拆分为4个子图（停卡/停流/清流/停transport、检查/链路/恢复/重置、失败路径、Ns快恢）。

#### 从停卡到停止传输

```mermaid
stateDiagram-v2
    direction LR
    [*] --> AGENT_RUNNING: CreateOpRetryAgentByState

    AGENT_RUNNING --> RESP_AICPU_ERR: 轮询发现SDMA_UB
    AGENT_RUNNING --> WAIT_CMD_STOP_AICPU: 收到STOP_AICPU

    RESP_AICPU_ERR --> WAIT_CMD_STOP_AICPU: IssueResponse回调

    WAIT_CMD_STOP_AICPU --> POLL_AICPU_STOPED: 匹配命令
    POLL_AICPU_STOPED --> RESP_AICPU_STOPED: AICPU上报STOP_LAUNCH/STOP_EXEC

    WAIT_CMD_STOP_STREAM --> POLL_STREAM_STOPED: 匹配命令
    POLL_STREAM_STOPED --> RESP_STREAM_STOPED: AICPU上报STOP_EXEC

    WAIT_CMD_CLEAR_STREAM --> RESP_STREAM_CLEARED: 匹配命令

    WAIT_CMD_STOP_TRANSPORT --> RESP_STOP_TRANSPORT: 匹配命令
```

#### 从约束检查到重执行

```mermaid
stateDiagram-v2
    direction LR
    RESP_STOP_TRANSPORT --> WAIT_CMD_CHECK: IssueResponse回调
    WAIT_CMD_CHECK --> RESP_CHECK_INFO: 匹配CHECK_OPNAME
    RESP_CHECK_INFO --> WAIT_CMD_CHECK_LINK: IssueResponse回调
    WAIT_CMD_CHECK_LINK --> RESP_LINK_CHECKED: 匹配CHECK_LINK
    RESP_LINK_CHECKED --> WAIT_CHANGE_LINK_INFO: 上报空LinkPortStatus
    WAIT_CHANGE_LINK_INFO --> WAIT_CMD_RESUME_TRANSPORT: Ascend 950PR&950DT系列产品跳过借轨

    WAIT_CMD_RESUME_TRANSPORT --> RESP_RESUME_TRANSPORT: 匹配命令

    WAIT_CMD_RESET_NOTIFY --> RESP_NOTIFY_RESETED: 匹配命令
    RESP_NOTIFY_RESETED --> WAIT_CMD_CAN_RETRY: IssueResponse回调

    WAIT_CMD_CAN_RETRY --> POLL_AICPU_RETRYEND: 匹配CAN_RETRY
    POLL_AICPU_RETRYEND --> RESP_AICPU_RETRYEND: AICPU上报STOP_LAUNCH/RUNNING/END
    RESP_AICPU_RETRYEND --> AGENT_RUNNING: ReleaseChannelsDeviceMem + IssueResponse
```

#### 失败路径

```mermaid
stateDiagram-v2
    direction LR
    WAIT_CMD_STOP_AICPU --> RESP_RUNNING_ERR: ProcessEvent返回错误
    WAIT_CMD_STOP_STREAM --> RESP_RUNNING_ERR: ProcessEvent返回错误
    POLL_AICPU_STOPED --> RESP_RUNNING_ERR: AICPU上报EXEC_CONSTRAINT/超时
    POLL_STREAM_STOPED --> RESP_RUNNING_ERR: AICPU上报 EXEC_CONSTRAINT/超时
    WAIT_CMD_STOP_AICPU --> AGENT_RETRY_FAIL: 收到RETRY_CONSTRAINT_FAIL/RETRY_FAIL
    WAIT_CMD_STOP_STREAM --> AGENT_RETRY_FAIL: 收到RETRY_CONSTRAINT_FAIL/RETRY_FAIL

    RESP_RUNNING_ERR --> WAIT_CMD_RETRY_FAIL: IssueResponse回调
    WAIT_CMD_RETRY_FAIL --> AGENT_RETRY_FAIL: 匹配RETRY_FAIL

    AGENT_RETRY_FAIL --> AGENT_RUNNING: SetOpExecCmd(REPORT_RETRY_ERR/EXIT)
```

#### Ns快恢（Agent侧）

```mermaid
stateDiagram-v2
    direction LR
    AGENT_RUNNING --> AGENT_WAIT_RESUME: IsAgentStateWaitResume触发
    RESP_AICPU_ERR --> AGENT_WAIT_RESUME: IsAgentStateWaitResume触发
    WAIT_CMD_STOP_AICPU --> AGENT_WAIT_RESUME: IsAgentStateWaitResume触发
    POLL_AICPU_STOPED --> AGENT_WAIT_RESUME: IsAgentStateWaitResume触发
    AGENT_WAIT_RESUME --> AGENT_RUNNING: Ns恢复完成
```

> **关键推进路径**（与Server状态机对应）：
> `AGENT_RUNNING → RESP_AICPU_ERR → WAIT_CMD_STOP_AICPU → POLL_AICPU_STOPED → RESP_AICPU_STOPED → WAIT_CMD_STOP_STREAM → POLL_STREAM_STOPED → RESP_STREAM_STOPED → WAIT_CMD_CLEAR_STREAM → RESP_STREAM_CLEARED → WAIT_CMD_STOP_TRANSPORT → RESP_STOP_TRANSPORT → WAIT_CMD_CHECK → RESP_CHECK_INFO → WAIT_CMD_CHECK_LINK → RESP_LINK_CHECKED → WAIT_CHANGE_LINK_INFO → WAIT_CMD_RESUME_TRANSPORT → RESP_RESUME_TRANSPORT → WAIT_CMD_RESET_NOTIFY → RESP_NOTIFY_RESETED → WAIT_CMD_CAN_RETRY → POLL_AICPU_RETRYEND → RESP_AICPU_RETRYEND → AGENT_RUNNING`。
>
> **Ascend 950PR&950DT系列产品简化说明**（与跨超借轨/RDMA相关，已在源码中保留状态但跳过对应逻辑）：
>
> - `OpRetryAgentResponseLinkInfo`（状态 `RETRY_STATE_RESP_LINK_CHECKED`）通过 `IssueLinkPortCheckResult` 上报的是**空 `LinkPortStatus`**（仅 `cmd` 字段，见 [op_retry_base.h](./host/op_retry_base.h)），Ascend 950PR&950DT系列产品不收集也不上报主备网口状态。
> - `OpRetryAgentWaitChangeLinkInfo`（状态 `RETRY_STATE_WAIT_CHANGE_LINK_INFO`）**不接收Server的 `ChangeLinkInfo`**，直接跳转至 `RETRY_STATE_WAIT_CMD_RESUME_TRANSPORT`（见 [op_retry_agent.cc](./host/op_retry_agent.cc)）。
> - `OpRetryAgentRunning::ParseRdmaErr` 当前Ascend 950PR&950DT系列产品永远置 `RETRY_STATE_RESERVED`，不参与轮询；后续如需RDMA触发重执行再启用（见 [op_retry_agent.cc](./host/op_retry_agent.cc)）。

#### Agent归并阶段与源码状态的对应关系

| 归并阶段（图） | `RETRY_STATE_*` | 阶段语义 | 关键动作 / 等待 |
|---|---|---|---|
| AGENT_RUNNING | `RETRY_STATE_AGENT_RUNNING` | 正常运行 + 保活 | 定时 `ParseKfcErr`、收 `RETRY_CMD_STOP_AICPU`/`RETRY_CMD_RUNNING`、周期 `IssueResponse`（保活） |
| RESP_AICPU_ERR | `RETRY_STATE_RESP_AICPU_ERR` | 上报AICPU故障 | 通过socket `IssueResponse(localRetryInfo)`，目标状态 `WAIT_CMD_STOP_AICPU` |
| WAIT_CMD_STOP_AICPU | `RETRY_STATE_WAIT_CMD_STOP_AICPU` | 等待Server停卡命令 | `WaitCommandWithOpId`，匹配 `RETRY_CMD_STOP_AICPU` → 写 `OpRetryKfcCommand::OPRETRY_STOP_LAUNCH` 到H2D |
| POLL_AICPU_STOPED | `RETRY_STATE_POLL_AICPU_STOPED` | 轮询AICPU已停 | D2H轮询 `OpRetryKfcStatus::OPRETRY_STOP_LAUNCH/OPRETRY_STOP_EXEC`（EXEC_CONSTRAINT异常时切 `RESP_RUNNING_ERR`） |
| RESP_AICPU_STOPED | `RETRY_STATE_RESP_AICPU_STOPED` | 上报已停 | `IssueResponse` 后切 `WAIT_CMD_STOP_STREAM` |
| WAIT_CMD_STOP_STREAM | `RETRY_STATE_WAIT_CMD_STOP_STREAM` | 等待Server停流命令 | 匹配 `RETRY_CMD_STOP_STREAM` → `HCCL_STREAM_STOP` + H2D `OPRETRY_STOP_EXEC` |
| POLL_STREAM_STOPED | `RETRY_STATE_POLL_STREAM_STOPED` | 轮询流已停 | 等待 `OPRETRY_STOP_EXEC` |
| RESP_STREAM_STOPED | `RETRY_STATE_RESP_STREAM_STOPED` | 上报流已停 | `IssueResponse` 后切 `WAIT_CMD_CLEAR_STREAM` |
| WAIT_CMD_CLEAR_STREAM | `RETRY_STATE_WAIT_CMD_CLEAR_STREAM` | 等待Server清流命令 | 匹配 `RETRY_CMD_CLEAR_STREAM` → `HCCL_STREAM_CLEAR` |
| RESP_STREAM_CLEARED | `RETRY_STATE_RESP_STREAM_CLEARED` | 上报流已清 | `IssueResponse` 后切 `WAIT_CMD_STOP_TRANSPORT` |
| WAIT_CMD_STOP_TRANSPORT | `RETRY_STATE_WAIT_CMD_STOP_TRANSPORT` | 等待Server停transport命令 | 匹配 `RETRY_CMD_STOP_TRANSPORT` → `SetChannelStatusForStop` |
| RESP_STOP_TRANSPORT | `RETRY_STATE_RESP_STOP_TRANSPORT` | 上报transport已停 | `IssueResponse` 后切 `WAIT_CMD_CHECK` |
| WAIT_CMD_CHECK | `RETRY_STATE_WAIT_CMD_CHECK` | 等待约束检查命令 | 匹配 `RETRY_CMD_CHECK_OPNAME` → `GetRetryInfo`（供Server `CheckOpName/CheckMaxRetryCnt`） |
| RESP_CHECK_INFO | `RETRY_STATE_RESP_CHECK_INFO` | 上报检查结果 | `IssueResponse` 后切 `WAIT_CMD_CHECK_LINK` |
| WAIT_CMD_CHECK_LINK | `RETRY_STATE_WAIT_CMD_CHECK_LINK` | 等待链路检查命令（Ascend 950PR&950DT系列产品仅等待HCCS/UB收敛） | 匹配 `RETRY_CMD_CHECK_LINK` → `SaluSleep(retryHoldTime/retryIntervalTime)` + `GetLinkPortStatus`（**Ascend 950PR&950DT系列产品下 `GetLinkPortStatus` 仅打日志、不获取主备网口**，见 [op_retry_base.cc](./host/op_retry_base.cc)） |
| RESP_LINK_CHECKED | `RETRY_STATE_RESP_LINK_CHECKED` | 上报链路检查结果（Ascend 950PR&950DT系列产品仅发送空 `LinkPortStatus`） | `IssueLinkPortCheckResult(retryCtx->GetLinkPortStatus())`（**Ascend 950PR&950DT系列产品下 `linkPortStatus_` 始终为初始值**，仅 `cmd` 字段），后切 `WAIT_CHANGE_LINK_INFO`（见 [op_retry_agent.cc](./host/op_retry_agent.cc)） |
| WAIT_CHANGE_LINK_INFO | `RETRY_STATE_WAIT_CHANGE_LINK_INFO` | 等待Server借轨命令（**Ascend 950PR&950DT系列产品跳过，直接跳转**） | 源码注释 + 实现：Ascend 950PR&950DT系列产品不支持跨超借轨，固定跳转 `WAIT_CMD_RESUME_TRANSPORT`，**不调用 `WaitChangeLink`、不接收 `ChangeLinkInfo`**（见 [op_retry_agent.cc](./host/op_retry_agent.cc)） |
| WAIT_CMD_RESUME_TRANSPORT | `RETRY_STATE_WAIT_CMD_RESUME_TRANSPORT` | 等待恢复transport命令 | 匹配 `RETRY_CMD_RESUME_TRANSPORT` → `SetChannelStatusForResume` |
| RESP_RESUME_TRANSPORT | `RETRY_STATE_RESP_RESUME_TRANSPORT` | 上报transport已恢复 | `IssueResponse` 后切 `WAIT_CMD_RESET_NOTIFY` |
| WAIT_CMD_RESET_NOTIFY | `RETRY_STATE_WAIT_CMD_RESET_NOTIFY` | 等待重置notify命令 | 匹配 `RETRY_CMD_RESET_NOTIFY` → `ResetNotify` |
| RESP_NOTIFY_RESETED | `RETRY_STATE_RESP_NOTIFY_RESETED` | 上报notify已重置 | `IssueResponse` 后切 `WAIT_CMD_CAN_RETRY` |
| WAIT_CMD_CAN_RETRY | `RETRY_STATE_WAIT_CMD_CAN_RETRY` | 等待重执行命令 | 匹配 `RETRY_CMD_CAN_RETRY` → H2D `OPRETRY_RETRY`（不覆盖deviceMemPtr） |
| POLL_AICPU_RETRYEND | `RETRY_STATE_POLL_AICPU_RETRYEND` | 轮询AICPU重执行结束 | 等待 `OPRETRY_STOP_LAUNCH/OPRETRY_RUNNING/END` |
| RESP_AICPU_RETRYEND | `RETRY_STATE_RESP_AICPU_RETRYEND` | 上报AICPU重执行结束 | `ReleaseChannelsDeviceMem` + `IssueResponse`，切回 `AGENT_RUNNING` |
| RESP_RUNNING_ERR | `RETRY_STATE_RESP_RUNNING_ERR` | 运行异常上报 | `IssueResponse` 后切 `WAIT_CMD_RETRY_FAIL` |
| WAIT_CMD_RETRY_FAIL | `RETRY_STATE_WAIT_CMD_RETRY_FAIL` | 等待失败确认命令 | 匹配 `RETRY_CMD_RETRY_FAIL` |
| AGENT_RETRY_FAIL | `RETRY_STATE_AGENT_RETRY_FAIL` | 重执行失败终结 | `ReleaseChannelsDeviceMem` + H2D `OPRETRY_REPORT_RETRY_ERR`（约束失败）或 `OPRETRY_EXIT`，切回 `AGENT_RUNNING` |
| AGENT_WAIT_RESUME | `RETRY_STATE_AGENT_WAIT_RESUME` | Ns快恢等待 | 由 `OpRetryBase::Handle` 在 `IsAgentStateWaitResume()` 时强制跳转，结束时切回 `AGENT_RUNNING` |

#### Server命令与Agent子状态迁移矩阵

下表给出每个 `WAIT_CMD_*` 子状态在收到对应 `RetryCommand` 时的迁移（源自 [op_retry_agent.cc](./host/op_retry_agent.cc) `OpRetryAgentWaitCmd::ParseCommandWithOpId`）：

| 当前Agent子状态 | 匹配命令 | 下一切换状态 | 主要动作 |
|---|---|---|---|
| `WAIT_CMD_STOP_AICPU` | `RETRY_CMD_STOP_AICPU` | `POLL_AICPU_STOPED` | H2D: `OPRETRY_STOP_LAUNCH` |
| `WAIT_CMD_STOP_STREAM` | `RETRY_CMD_STOP_STREAM` | `POLL_STREAM_STOPED` | `HCCL_STREAM_STOP` + H2D: `OPRETRY_STOP_EXEC` |
| `WAIT_CMD_CLEAR_STREAM` | `RETRY_CMD_CLEAR_STREAM` | `RESP_STREAM_CLEARED` | `HCCL_STREAM_CLEAR` |
| `WAIT_CMD_STOP_TRANSPORT` | `RETRY_CMD_STOP_TRANSPORT` | `RESP_STOP_TRANSPORT` | `SetChannelStatusForStop` |
| `WAIT_CMD_CHECK` | `RETRY_CMD_CHECK_OPNAME` | `RESP_CHECK_INFO` | `GetRetryInfo`（刷新本地RetryInfo供Server校验） |
| `WAIT_CMD_CHECK_LINK` | `RETRY_CMD_CHECK_LINK` | `RESP_LINK_CHECKED` | `SaluSleep`（首次 `retryHoldTime`/后续 `retryIntervalTime`） + `GetLinkPortStatus`（**Ascend 950PR&950DT系列产品下仅日志，不获取主备网口**） |
| `WAIT_CMD_RESUME_TRANSPORT` | `RETRY_CMD_RESUME_TRANSPORT` | `RESP_RESUME_TRANSPORT` | `SetChannelStatusForResume` |
| `WAIT_CMD_RESET_NOTIFY` | `RETRY_CMD_RESET_NOTIFY` | `RESP_NOTIFY_RESETED` | `ResetNotify` |
| `WAIT_CMD_CAN_RETRY` | `RETRY_CMD_CAN_RETRY` | `POLL_AICPU_RETRYEND` | H2D: `OPRETRY_RETRY`（不覆盖deviceMemPtr） |
| 任意 `WAIT_CMD_*` | `RETRY_CMD_RETRY_CONSTRAINT_FAIL` | `AGENT_RETRY_FAIL` | 置 `isNeedReportOpRetryErr = true`（例如tag/index不一致） |
| 任意 `WAIT_CMD_*` | `RETRY_CMD_RETRY_FAIL` | `AGENT_RETRY_FAIL` | 其他失败 |
| `WAIT_CMD_RETRY_FAIL` | `RETRY_CMD_RETRY_FAIL` | `AGENT_RETRY_FAIL` | 失败终结 |
| `RESP_*` (RESP_LINK_CHECKED/RESP_AICPU_ERR/...) | —（自动 `IssueResponse`） | 见 `RETRY_AGENT_RESP_STATE_LABEL` 表 | 发送 `AgentRetryInfo` 后跳转 |

> **注意点**：
>
> - 任意Agent子状态若在 `Handle` 中检测到 `retryCtx->IsAgentStateWaitResume()` 为真，会被 `OpRetryBase::Handle` 强制重定向到 `AGENT_WAIT_RESUME`，对应迁移图中所有"→ AGENT_WAIT_RESUME"分支。
> - `POLL_AICPU_STOPED` / `POLL_STREAM_STOPED` 在AICPU上报 `OpRetryKfcStatus::OPRETRY_ERROR + OpRetryKfcErrType::EXEC_CONSTRAINT` 或轮询超时（`OP_RETRY_WAIT_AICPU_TIMEOUT`）时，会切到 `RESP_RUNNING_ERR` 进入失败路径。
> - `POLL_AICPU_RETRYEND` 等待 `OPRETRY_STOP_LAUNCH/OPRETRY_RUNNING/END` 任意一种即视为重执行完成。

### AICPU侧状态机

> 完整枚举及声明顺序见 [aicpu_op_retry_aicpu_def.h](./device/aicpu_op_retry_aicpu_def.h)：`INIT/LAUNCH/WAIT_END/STOPPING/STOPPED/CHANGE_LINK/WAIT_RETRY/RETRY/END/ERROR/STOP_LAUNCH`。其中 `CHANGE_LINK` 当前为预留状态，在device目录中无实际迁移；`STOP_LAUNCH` 用于恢复状态冲突或Ns快恢场景。

```mermaid
stateDiagram-v2
    state "CHANGE_LINK（预留，当前未使用）" as CHANGE_LINK
    [*] --> INIT: 算子开始
    INIT --> LAUNCH: 填充opId并成功上报OPRETRY_RUNNING
    INIT --> STOP_LAUNCH: 已处于恢复流程
    INIT --> ERROR: 初始化或状态上报失败
    LAUNCH --> WAIT_END: gHcclUnfoldFunc正常submit
    LAUNCH --> STOPPING: 下发后检测到FLAG_RETRYING
    LAUNCH --> STOP_LAUNCH: RecoveryStatus占用失败或Ns快恢
    LAUNCH --> ERROR: SQ查询或算子展开失败
    WAIT_END --> END: 算子最终完成
    WAIT_END --> STOPPING: NeedRetry=true/链接中断/OPRETRY_STOP_LAUNCH
    WAIT_END --> STOP_LAUNCH: RecoveryStatus占用失败或Ns快恢
    WAIT_END --> ERROR: 等待算子完成失败
    STOPPING --> STOPPED: OPRETRY_STOP_EXEC
    STOPPING --> STOP_LAUNCH: RecoveryStatus占用失败或Ns快恢
    STOPPING --> ERROR: 退出命令/异常/超时
    STOPPED --> WAIT_RETRY: SQ边界校验通过
    STOPPED --> STOP_LAUNCH: RecoveryStatus占用失败或Ns快恢
    STOPPED --> ERROR: SQ边界校验失败或退出命令
    WAIT_RETRY --> RETRY: 收到OPRETRY_RETRY且资源恢复成功
    WAIT_RETRY --> STOP_LAUNCH: RecoveryStatus占用失败或Ns快恢
    WAIT_RETRY --> ERROR: 退出命令/资源恢复失败/超时
    RETRY --> WAIT_END: 重执行submit完成
    RETRY --> STOPPING: 重执行后再次检测到FLAG_RETRYING
    RETRY --> STOP_LAUNCH: RecoveryStatus占用失败或Ns快恢
    RETRY --> ERROR: 重执行异常
    STOP_LAUNCH --> [*]: 返回HCCL_E_SUSPENDING
    ERROR --> [*]: 上报OPRETRY_ERROR并返回
    END --> [*]
```

### 重执行约束失败流程

```mermaid
sequenceDiagram
    participant Server as Host Server
    participant Agent as Host Agent
    participant Lite as OpRetryLite
    participant AICPU as AICPU FSM
    participant Tsfw as Runtime/Tsfw
    Note over Server,Agent: 已完成停transport，Agent刷新执行信息并上报
    Agent->>Server: RESP_CHECK_INFO
    Server->>Server: WAIT_CHECK_INFO → CHECK_OP
    Server->>Server: CheckRetryInfo
    alt tag/index不一致，返回HCCL_E_OPRETRY_FAIL
        Server->>Server: SetNeedReportOpRetryErr(true)
    else次数达到上限等校验失败，返回HCCL_E_PARA
        Note right of Server: CHECK_OP选择失败处理状态
    end
    Server->>Server: SERVER_RETRY_FAIL
    alt IsNeedReportOpRetryErr()
        Server->>Agent: RETRY_CMD_RETRY_CONSTRAINT_FAIL
        Agent->>Agent: isNeedReportOpRetryErr = true
    else
        Server->>Agent: RETRY_CMD_RETRY_FAIL
    end
    Server->>Server: SERVER_RUNNING
    Agent->>Agent: AGENT_RETRY_FAIL / ReleaseChannelsDeviceMem
    alt localRetryInfo.isNeedReportOpRetryErr
        Agent->>Lite: H2D OPRETRY_REPORT_RETRY_ERR
    else
        Agent->>Lite: H2D OPRETRY_EXIT
    end
    Agent->>Agent: AGENT_RUNNING
    Note over Lite,AICPU: AICPU在STOPPING或WAIT_RETRY中轮询H2D命令
    alt OPRETRY_REPORT_RETRY_ERR
        Lite-->>AICPU: OpRetryGetCmd
        AICPU->>Tsfw: SendTaskExceptionByMBox
        AICPU->>AICPU: errorCode = EXIT / FSM_ERROR / HCCL_E_OPRETRY_FAIL
    else OPRETRY_EXIT
        Lite-->>AICPU: OpRetryGetCmd
        AICPU->>AICPU: errorCode = EXIT / FSM_ERROR
    end
    AICPU->>Lite: D2H上报OPRETRY_ERROR，UnfoldWithOpRetry返回错误
```

---

## 数据描述

### 整体类关系

类图列出相关核心成员与接口，包含继承的受保护辅助方法。类图中的RetryState与RetryCommand为取值节选，完整枚举见 [op_retry_host_def.h](./host/op_retry_host_def.h)。

```mermaid
classDiagram
    class OpRetryManager {
        -serverOpRetry_
        -agentOpRetry_
        -atomic~bool~ initialized_
        +RegisterOpRetryMachine(agentParam, rankSize, isRoot, serverConnections) HcclResult
        +UnRegisterOpRetryMachine(group) HcclResult
        -RetryStateMonitor(group, retryCtx, startExec, rtCtx) void
    }

    class RetryContext {
        -HcclOpIdentifier curFaultOpId_
        -shared_ptr~OpRetryThreadRes~ opRetryThreadResPtr_
        -shared_ptr~OpRetryChannelRes~ opRetryHostChannelResPtr_
        -string group_
        -serverSockets_
        -unique_ptr~OpRetryChannelDeviceMem~ channelsDeviceMemPtr_
        -u32 retryMaxCnt_
        -atomic~RetryState~ state_
        -bool isPaused_
    }

    class OpRetryBase {
        #bool enableSendRecv_
        +Handle(retryCtx) HcclResult
        +ProcessEvent(retryCtx) HcclResult*
        +ProcessError(retryCtx) HcclResult*
    }

    class OpRetryServerBase {
        +ProcessError(retryCtx) HcclResult
        #WaitResponse(socket, retryInfo, linkTimeout) HcclResult
        #IssueCommandWithOpId(socket, commandInfo, linkTimeout) HcclResult
        #CheckRetryInfo(retryCtx) HcclResult
        #CheckOpName(retryInfo1, retryInfo2) HcclResult
    }

    class OpRetryAgentBase {
        +ProcessError(retryCtx) HcclResult
        #WaitCommandWithOpId(socket, commandInfo, linkTimeout) HcclResult
        #IssueResponse(socket, retryInfo, linkTimeout) HcclResult
        #SetOpExecCmd(hdcPtr, opCmd) HcclResult
        #GetOpExecInfo(hdcPtr, opInfo) HcclResult
    }

    class OpRetryAgentRunning {
        #lastPollAicpuTime_
        +ProcessEvent(retryCtx) HcclResult
        #ParseKfcErr(retryCtx, nextState) HcclResult
    }

    class OpRetryAgentWaitCmd {
        +ProcessEvent(retryCtx) HcclResult
        -ParseCommandWithOpId(retryCtx, commandinfo, nextState) HcclResult
    }

    class OpRetryAgentPollAicpuStop {
        +ProcessEvent(retryCtx) HcclResult
    }

    class OpRetryAgentRetryFail {
        +ProcessEvent(retryCtx) HcclResult
        #ReleaseChannelsDeviceMem(retryCtx) HcclResult
        #SetOpExecCmd(hdcPtr, opCmd) HcclResult
    }

    class OpRetryServerRunning {
        +ProcessEvent(retryCtx) HcclResult
    }

    class OpRetryServerHandleError {
        +ProcessEvent(retryCtx) HcclResult
        -SetNeedRetryServerRank(retryCtx, opId) HcclResult
    }

    class OpRetryServerCheckOp {
        +ProcessEvent(retryCtx) HcclResult
        #CheckRetryInfo(retryCtx) HcclResult
        #CheckMaxRetryCnt(retryInfo, retryMaxCnt) HcclResult
    }

    class OpRetryServerWaitResp {
        +ProcessEvent(retryCtx) HcclResult
        -PrintAgentInfoAfterFail(serverSockets, receivedRanks, agentInfo) void
    }

    class OpRetryLite {
        -unique_ptr~AicpuOpRetryHdcHandler~ hdcHandler_
        -OpRetryKfcCommand lastCmd_
        +OpRetryGetCmd(cmd, channelInfo) HcclResult
        +OpRetrySetStatus(status, errorCode, retryInfo) HcclResult
    }

    class HcclOpExecFSM {
        <<enumeration>>
        HCCL_OP_EXEC_FSM_INIT
        HCCL_OP_EXEC_FSM_LAUNCH
        HCCL_OP_EXEC_FSM_WAIT_END
        HCCL_OP_EXEC_FSM_STOPPING
        HCCL_OP_EXEC_FSM_STOPPED
        HCCL_OP_EXEC_FSM_CHANGE_LINK
        HCCL_OP_EXEC_FSM_WAIT_RETRY
        HCCL_OP_EXEC_FSM_RETRY
        HCCL_OP_EXEC_FSM_END
        HCCL_OP_EXEC_FSM_ERROR
        HCCL_OP_EXEC_FSM_STOP_LAUNCH
    }

    class RetryState {
        <<enumeration>>
        RETRY_STATE_SERVER_RUNNING
        RETRY_STATE_CMD_STOP_AICPU
        RETRY_STATE_WAIT_AICPU_STOPED
        RETRY_STATE_CMD_STOP_STREAM
        RETRY_STATE_WAIT_STREAM_STOPED
        RETRY_STATE_CMD_CLEAR_STREAM
        RETRY_STATE_WAIT_STREAM_CLEARED
        RETRY_STATE_CHECK_OP
        RETRY_STATE_CMD_CAN_RETRY
        RETRY_STATE_WAIT_CAN_RETRY
        RETRY_STATE_SERVER_RETRY_FAIL
        RETRY_STATE_SERVER_WAIT_RESUME
        RETRY_STATE_AGENT_RUNNING
        RETRY_STATE_RESP_AICPU_ERR
        RETRY_STATE_WAIT_CMD_STOP_AICPU
        RETRY_STATE_POLL_AICPU_STOPED
        RETRY_STATE_WAIT_CMD_STOP_STREAM
        RETRY_STATE_POLL_STREAM_STOPED
        RETRY_STATE_WAIT_CMD_CAN_RETRY
        RETRY_STATE_POLL_AICPU_RETRYEND
        RETRY_STATE_RESP_AICPU_RETRYEND
        RETRY_STATE_AGENT_RETRY_FAIL
        RETRY_STATE_AGENT_WAIT_RESUME
    }

    class RetryCommand {
        <<enumeration>>
        RETRY_CMD_RUNNING
        RETRY_CMD_STOP_AICPU
        RETRY_CMD_STOP_STREAM
        RETRY_CMD_CAN_RETRY
        RETRY_CMD_RETRY_CONSTRAINT_FAIL
        RETRY_CMD_RETRY_FAIL
        RESUME_CMD_RUNNING
    }

    class HcclOpIdentifier {
        +char[] tag
        +u32 index
        +u32 streamId
        +HcclCMDType opType
        +bool isSendRecv
        +uint32_t srcRank
        +uint32_t dstRank
    }

    class AgentRetryInfo {
        +u32 cmd
        +u32 rankId
        +RetryState retryState
        +bool linkState
        +OpRetryKfcExecStatus opInfo
        +char[] dfxIpInfo
        +bool isNeedReportOpRetryErr
    }

    class RetryCommandInfo {
        +u32 cmd
        +RetryCommand command
        +HcclOpIdentifier opId
    }

    OpRetryManager "1" o-- "many" RetryContext : manages
    OpRetryBase <|-- OpRetryServerBase
    OpRetryBase <|-- OpRetryAgentBase
    OpRetryServerBase <|-- OpRetryServerRunning
    OpRetryServerRunning <|-- OpRetryServerHandleError
    OpRetryServerBase <|-- OpRetryServerCheckOp
    OpRetryServerBase <|-- OpRetryServerWaitResp
    OpRetryAgentBase <|-- OpRetryAgentRunning
    OpRetryAgentBase <|-- OpRetryAgentWaitCmd
    OpRetryAgentBase <|-- OpRetryAgentPollAicpuStop
    OpRetryAgentBase <|-- OpRetryAgentRetryFail
    RetryContext o-- OpRetryBase : handler
    RetryContext --> HcclOpIdentifier : holds
    OpRetryAgentBase ..> HDCommunicate : HDC interaction
    OpRetryServerBase ..> OpRetryAgentBase : dispatch RetryCommand
    OpRetryAgentBase ..> OpRetryServerBase : report AgentRetryInfo
```

---

## 接口描述

### 对外接口总表

| 接口 | 所属类或头文件 | 调用方 | 功能 |
|------|----------------|--------|------|
| `OpRetryManager::RegisterOpRetryMachine` | `OpRetryManager` | `CollComm` | 注册通信域的Server/Agent状态机 |
| `OpRetryManager::UnRegisterOpRetryMachine` | `OpRetryManager` | `CollComm` | 停止并回收通信域的状态机线程 |
| `OpRetryManager::SetRetryStateToWaitResume` | `OpRetryManager` | `CollComm` | 驱动Server/Agent进入Ns快恢等待状态 |
| `OpRetryManager::ExitWaitResumeState` | `OpRetryManager` | `CollComm` | 驱动Server/Agent退出等待并恢复运行 |
| `RunAicpuOpUnfold` | `aicpu_opunfold_kernel.h` | AICPU算子展开加载器 | AICPU算子展开入口，驱动 `HcclOpExecFSM` 执行展开与重执行 |
| `OpRetryLite::Init` | `OpRetryLite` | `CollCommAicpu` | 初始化H2D/D2H通道句柄 |
| `OpRetryLite::RecoveryStatusCheck0AndSet` | `OpRetryLite` | `NsRecoveryFuncLite` | 原子占用恢复状态，协调Ns快恢与算子重执行 |
| `OpRetryLite::ResetRecoveryStatus` | `OpRetryLite` | `CollCommAicpu` | 将恢复状态复位为默认值 |
| `OpRetryLite::OpRetryGetCmd` | `OpRetryLite` | `CollCommAicpu` | 从H2D通道读取Host命令 |
| `OpRetryLite::AcquireRetryFlag` | `OpRetryLite` | `HcclCommTaskExceptionLite`、`StreamTaskMonitor`、`CollRtsqPollCompletionDaemon` | 背景查询进入保护区，阻止并发启动重执行 |
| `OpRetryLite::ReleaseRetryFlag` | `OpRetryLite` | `HcclCommTaskExceptionLite`、`StreamTaskMonitor`、`CollRtsqPollCompletionDaemon` | 背景查询退出保护区并释放引用 |
| `OpRetryLite::GetRetryFlag` | `OpRetryLite` | `CollCommAicpu`、`HcclCommTaskExceptionLite`、`NsRecoveryFuncLite` | 查询当前重执行标志 |
| `OpRetryLite::TryMarkRetryingAndDecRefCnt` | `OpRetryLite` | `HcclCommTaskExceptionLite` | 释放异常查询引用，并在无其他查询者时发布重执行状态 |
| `OpRetryLite::TryMarkRetrying` | `OpRetryLite` | `CollCommAicpu` | 在无背景查询者时发布重执行状态 |
| `OpRetryLite::TryMarkNoNeedRetry` | `OpRetryLite` | `CollCommAicpu`、`NsRecoveryFuncLite` | 在无背景查询者时清除重执行状态 |
| `OpRetryLite::GetBackgroundLiteStatusStr` | `OpRetryLite` | `CollCommAicpu`、`HcclCommTaskExceptionLite`、`NsRecoveryFuncLite` | 获取背景查询引用状态，用于超时诊断 |

### OpRetryManager

| 接口 | 类型 | 参数 | 返回值 | 功能说明 |
|------|------|------|--------|----------|
| `RegisterOpRetryMachine(OpRetryAgentParam& agentParam, u32 rankSize, bool isRoot, std::map<u32, std::shared_ptr<Hccl::Socket>>& serverConnections)` | 公有（对外） | [in/out] agentParam, serverConnections. [in] rankSize, isRoot | `HcclResult` | 注册算子重执行状态机 |
| `UnRegisterOpRetryMachine(const std::string& group)` | 公有（对外） | [in] group | `HcclResult` | 停止并回收指定group的状态机线程 |
| `SetRetryStateToWaitResume(const std::string& group, bool isRoot)` | 公有（对外） | [in] group, isRoot | `HcclResult` | 设置Agent/Server的WaitResume标志，并在 `linkTimeout_` 内等待进入对应等待状态 |
| `ExitWaitResumeState(const std::string& group, bool isRoot)` | 公有（对外） | [in] group, isRoot | `HcclResult` | 清除WaitResume标志，并在 `linkTimeout_` 内等待Agent/Server恢复RUNNING |
| `RetryStateMonitor(const std::string& group, std::shared_ptr<RetryContext> retryCtx, const std::atomic<bool>& startExec, HcclRtContext rtCtx)` | 私有 | [in] group, retryCtx, startExec, rtCtx | `void` | 循环调用Request驱动当前状态 |

### RetryContext

| 接口 | 类型 | 参数 | 返回值 | 功能说明 |
|------|------|------|--------|----------|
| `GetCurFaultOpId()` | 公有 | 无 | `HcclOpIdentifier&` | 访问当前故障算子身份 |
| `GetOpRetryThreadResPtr()` | 公有 | 无 | `std::shared_ptr<OpRetryThreadRes>` | 获取重执行线程资源 |
| `GetOpRetryHostChannelResPtr()` | 公有 | 无 | `std::shared_ptr<OpRetryChannelRes>` | 获取Host channel资源 |
| `GetGroup()` | 公有 | 无 | `std::string&` | 获取通信域名称 |
| `GetServerSockets()` | 公有 | 无 | `std::map<u32, HcclAgentInfo>&` | 访问各rank的连接与上报状态 |
| `GetChannelsDeviceMemPtrValue()` | 公有 | 无 | `OpRetryChannelDeviceMem*` | 获取恢复阶段使用的设备内存信息 |
| `GetRetryMaxCnt() const` | 公有 | 无 | `u32` | 读取配置的重试上限，当前次数由 `opInfo.kfcRetryInfo.retryCount` 上报 |
| `IsPaused() const` | 公有 | 无 | `bool` | 读取snapshot暂停标志 |

### OpRetryServerBase及其状态子类

| 接口 | 类型 | 参数 | 返回值 | 功能说明 |
|------|------|------|--------|----------|
| `WaitResponse(std::shared_ptr<Hccl::Socket> socket, AgentRetryInfo& retryInfo, s32 linkTimeout)` | 受保护 | [in] socket, linkTimeout. [out] retryInfo | `HcclResult` | 接收Agent上报信息，继承自OpRetryBase |
| `IssueCommandWithOpId(std::shared_ptr<Hccl::Socket> socket, RetryCommandInfo& commandInfo, s32 linkTimeout)` | 受保护 | [in] socket, commandInfo, linkTimeout | `HcclResult` | 向Agent下发命令与算子身份，继承自OpRetryBase |
| `OpRetryServerHandleError::SetNeedRetryServerRank(RetryContext* retryCtx, const HcclOpIdentifier& opId)` | 私有 | [in/out] retryCtx. [in] opId | `HcclResult` | 设置参与重执行的rank集合 |
| `CheckRetryInfo(RetryContext& retryCtx)` | 受保护 | [in/out] retryCtx | `HcclResult` | 重执行约束校验入口，继承自OpRetryBase |
| `CheckOpName(const AgentRetryInfo& retryInfo1, const AgentRetryInfo& retryInfo2)` | 受保护 | [in] retryInfo1, retryInfo2 | `HcclResult` | 比较参与rank的tag与index |
| `CheckMaxRetryCnt(const AgentRetryInfo& retryInfo, u32 retryMaxCnt)` | 受保护 | [in] retryInfo, retryMaxCnt | `HcclResult` | 校验上报次数小于配置上限 |
| `CheckLinkStates(const AgentRetryInfo& retryInfo)` | 受保护 | [in] retryInfo | `HcclResult` | 校验linkState |
| `OpRetryServerRunning::ProcessEvent(RetryContext* retryCtx)` | 公有 | [in/out] retryCtx | `HcclResult` | 接收Agent上报并解析故障 |
| `OpRetryServerWaitResp::ProcessEvent(RetryContext* retryCtx)` | 公有 | [in/out] retryCtx | `HcclResult` | 等待参与rank的预期响应 |
| `OpRetryServerIssueCmd::ProcessEvent(RetryContext* retryCtx)` | 公有 | [in/out] retryCtx | `HcclResult` | 按当前状态下发Server命令 |

### OpRetryAgentBase及其状态子类

| 接口 | 类型 | 参数 | 返回值 | 功能说明 |
|------|------|------|--------|----------|
| `WaitCommandWithOpId(std::shared_ptr<Hccl::Socket> socket, RetryCommandInfo& commandInfo, s32 linkTimeout)` | 受保护 | [in] socket, linkTimeout. [out] commandInfo | `HcclResult` | 接收Server命令与算子身份，继承自OpRetryBase |
| `IssueResponse(std::shared_ptr<Hccl::Socket> socket, AgentRetryInfo& retryInfo, s32 linkTimeout)` | 受保护 | [in] socket, retryInfo, linkTimeout | `HcclResult` | 向Server上报本rank信息，继承自OpRetryBase |
| `GetOpExecInfo(std::shared_ptr<HDCommunicate> hdcPtr, hcomm::OpRetryKfcExecStatus& opInfo)` | 受保护 | [in] hdcPtr. [out] opInfo | `HcclResult` | 通过D2H读取AICPU执行状态 |
| `OpRetryAgentRunning::ProcessEvent(RetryContext* retryCtx)` | 公有 | [in/out] retryCtx | `HcclResult` | 轮询AICPU状态与Server命令 |
| `OpRetryAgentResponse::ProcessEvent(RetryContext* retryCtx)` | 公有 | [in/out] retryCtx | `HcclResult` | 上报AgentRetryInfo并切换下一状态 |
| `OpRetryAgentWaitCmd::ParseCommandWithOpId(RetryContext* retryCtx, RetryCommandInfo& commandinfo, RetryState& nextState)` | 私有 | [in/out] retryCtx. [in] commandinfo. [out] nextState | `HcclResult` | 解析命令并执行对应停流或资源操作 |
| `ClearThreadWithOpId(std::shared_ptr<OpRetryThreadRes> opThreadPtr, HcclRtStreamClearStep clearStep, HcclOpIdentifier& opId, HcclOpIdentifier& curOpId)` | 受保护 | [in] opThreadPtr, clearStep, opId, curOpId | `HcclResult` | 按故障算子身份停止或清理线程，继承自OpRetryBase |
| `OpRetryAgentPollAicpuStop::ProcessEvent(RetryContext* retryCtx)` | 公有 | [in/out] retryCtx | `HcclResult` | 等待AICPU上报预期执行状态 |
| `SetOpExecCmdWithOpId(std::shared_ptr<HDCommunicate> hdcPtr, hcomm::OpRetryKfcCommand opCmd, HcclOpIdentifier& opId)` | 受保护 | [in] hdcPtr, opCmd, opId | `HcclResult` | 通过H2D下发重执行命令 |
| `OpRetryAgentRetryFail::ProcessEvent(RetryContext* retryCtx)` | 公有 | [in/out] retryCtx | `HcclResult` | 释放恢复资源，并下发EXIT或REPORT_RETRY_ERR命令 |
| `SetOpExecCmd(std::shared_ptr<HDCommunicate> hdcPtr, hcomm::OpRetryKfcCommand opCmd)` | 受保护 | [in] hdcPtr, opCmd | `HcclResult` | 通过H2D向AICPU写入命令 |

### OpRetryBase公共方法

| 接口 | 类型 | 参数 | 返回值 | 功能说明 |
|------|------|------|--------|----------|
| `Handle(RetryContext* retryCtx)` | 公有 | [in/out] retryCtx | `HcclResult` | 处理暂停与WaitResume，再调用事件或错误处理 |
| `ProcessEvent(RetryContext* retryCtx)` | 公有纯虚 | [in/out] retryCtx | `HcclResult` | 由具体状态处理类实现 |
| `ProcessError(RetryContext* retryCtx)` | 公有纯虚 | [in/out] retryCtx | `HcclResult` | 由Server/Agent基类实现错误处理 |

### OpRetryLite

| 接口 | 类型 | 参数 | 返回值 | 功能说明 |
|------|------|------|--------|----------|
| `Init(const std::shared_ptr<HDCommunicate>& opRetryControlTransferH2D, const std::shared_ptr<HDCommunicate>& opRetryStatusTransferD2H)` | 公有（对外） | [in] opRetryControlTransferH2D, opRetryStatusTransferD2H | `void` | 创建 `AicpuOpRetryHdcHandler`，并将 `lastCmd_` 复位为 `NONE` |
| `RecoveryStatusCheck0AndSet(RecoveryStatus newStatus, RecoveryStatus& oldStatus) noexcept` | 公有（对外） | [in] newStatus. [out] oldStatus | `bool` | 仅当当前状态为 `RECOVERY_STATUS_DEFAULT` 时原子写入 `newStatus`；`oldStatus` 返回原状态 |
| `ResetRecoveryStatus() noexcept` | 公有（对外） | 无 | `void` | 将恢复状态复位为 `RECOVERY_STATUS_DEFAULT` |
| `GetRecoveryStatus() const noexcept` | 公有 | 无 | `RecoveryStatus` | 读取当前恢复状态 |
| `OpRetryGetCmd(hcomm::OpRetryKfcCommand& cmd, HcclChannelUrmaRes** channelInfo)` | 公有（对外） | [out] cmd, channelInfo | `HcclResult` | 读取Host命令；`channelInfo` 无默认值，调用时必须显式传入；命令为 `OPRETRY_RETRY` 时通过 `channelInfo` 读取channel地址，此时该参数不能为空 |
| `OpRetrySetStatus(hcomm::OpRetryKfcStatus status, hcomm::OpRetryKfcErrType errorCode, const hcomm::KfcRetryInfo& retryInfo)` | 公有 | [in] status, errorCode, retryInfo | `HcclResult` | 通过D2H同时上报算子身份与重试次数 |
| `AcquireRetryFlag(BackgroundLiteType backgroundLiteType, bool& isAcquired)` | 公有（对外） | [in] backgroundLiteType. [out] isAcquired | `HcclResult` | 重执行未开始时记录背景查询引用并置 `FLAG_CANNOT_RETRY`；已处于 `FLAG_RETRYING` 时不获取引用 |
| `ReleaseRetryFlag(BackgroundLiteType backgroundLiteType)` | 公有（对外） | [in] backgroundLiteType | `HcclResult` | 释放指定背景模块的查询引用，最后一个引用退出时恢复 `FLAG_NO_RETRY` |
| `GetRetryFlag() const` | 公有（对外） | 无 | `OpRetryFlag` | 在锁保护下读取当前重执行标志 |
| `TryMarkRetryingAndDecRefCnt(BackgroundLiteType backgroundLiteType, bool& isMarked)` | 公有（对外） | [in] backgroundLiteType. [out] isMarked | `HcclResult` | 仅允许TaskException在持有查询引用时调用；仅剩自身引用时释放引用并置 `FLAG_RETRYING` |
| `TryMarkRetrying()` | 公有（对外） | 无 | `bool` | 仅当背景查询引用计数为0时置 `FLAG_RETRYING` 并返回 `true` |
| `TryMarkNoNeedRetry()` | 公有（对外） | 无 | `bool` | 仅当背景查询引用计数为0时置 `FLAG_NO_RETRY` 并返回 `true` |
| `GetBackgroundLiteStatusStr() const` | 公有（对外） | 无 | `std::string` | 返回背景查询引用计数及持有模块名称，用于超时诊断 |

### AICPU状态机入口与状态处理函数

| 接口 | 类型 | 参数 | 返回值 | 功能说明 |
|------|------|------|--------|----------|
| `RunAicpuOpUnfold(void* args)` | C入口（对外） | [in] args | `uint32_t` | AICPU算子展开入口 |
| `RetryOrchestrateHcclOp(HcclCcKernelParam* opUnfoldParam, CollCommAicpu* collCommAicpu, uint32_t& beginSqePos, uint32_t& endSqePos, HcclOpExecFSM& fsmState, hcomm::OpRetryKfcErrType& errorCode, uint32_t retryCnt)` | 普通函数 | [in] opUnfoldParam, retryCnt. [in/out] collCommAicpu, beginSqePos, endSqePos, fsmState, errorCode | `HcclResult` | 重新调用gHcclUnfoldFunc |
| `SendTaskExceptionByMBox(CollCommAicpu* collCommAicpu)` | 普通函数 | [in/out] collCommAicpu | `HcclResult` | 由AICPU通过Mailbox上报重执行失败 |
| `HcclOpExecFsmInitProcess(HcclCcKernelParam* opUnfoldParam, CollCommAicpu* collCommAicpu, HcclOpExecFSM& fsmState, hcomm::OpRetryKfcErrType& errorCode, hcomm::HcclOpIdentifier& excuteOpId)` | 普通函数 | [in] opUnfoldParam. [in/out] collCommAicpu, fsmState, errorCode, excuteOpId | `HcclResult` | 处理FSM INIT |
| `HcclOpExecFsmLaunchProcess(HcclCcKernelParam* opUnfoldParam, CollCommAicpu* collCommAicpu, HcclOpExecFSM& fsmState, hcomm::OpRetryKfcErrType& errorCode, uint32_t& beginSqePos, uint32_t& endSqePos, uint32_t retryCnt, hcomm::HcclOpIdentifier& excuteOpId)` | 普通函数 | [in] opUnfoldParam, retryCnt. [in/out] collCommAicpu, fsmState, errorCode, beginSqePos, endSqePos, excuteOpId | `HcclResult` | 处理FSM LAUNCH |
| `HcclOpExecFsmWaitEndProcess(HcclCcKernelParam* opUnfoldParam, CollCommAicpu* collCommAicpu, HcclOpExecFSM& fsmState, hcomm::OpRetryKfcErrType& errorCode, uint32_t retryCnt, const uint32_t& beginSqePos, hcomm::HcclOpIdentifier& excuteOpId)` | 普通函数 | [in] opUnfoldParam, retryCnt, beginSqePos. [in/out] collCommAicpu, fsmState, errorCode, excuteOpId | `HcclResult` | 处理FSM WAIT_END |
| `HcclOpExecFsmStoppingProcess(CollCommAicpu* collCommAicpu, HcclOpExecFSM& fsmState, hcomm::OpRetryKfcErrType& errorCode, uint32_t retryCnt, hcomm::HcclOpIdentifier& excuteOpId)` | 普通函数 | [in] retryCnt. [in/out] collCommAicpu, fsmState, errorCode, excuteOpId | `HcclResult` | 处理FSM STOPPING |
| `HcclOpExecFsmStoppedProcess(HcclOpExecFSM& fsmState, hcomm::OpRetryKfcErrType& errorCode, uint32_t retryCnt, CollCommAicpu* collCommAicpu, ThreadHandle aicpuMainThread, uint32_t beginSqePos, uint32_t endSqePos, hcomm::HcclOpIdentifier& excuteOpId)` | 普通函数 | [in] retryCnt, aicpuMainThread, beginSqePos, endSqePos. [in/out] fsmState, errorCode, collCommAicpu, excuteOpId | `HcclResult` | 处理FSM STOPPED |
| `HcclOpExecFsmWaitRetryProcess(CollCommAicpu* collCommAicpu, HcclOpExecFSM& fsmState, hcomm::OpRetryKfcErrType& errorCode, uint32_t retryCnt, hcomm::HcclOpIdentifier& excuteOpId)` | 普通函数 | [in] retryCnt. [in/out] collCommAicpu, fsmState, errorCode, excuteOpId | `HcclResult` | 处理FSM WAIT_RETRY |
| `HcclOpExecFsmRetryProcess(HcclCcKernelParam* opUnfoldParam, CollCommAicpu* collCommAicpu, HcclOpExecFSM& fsmState, hcomm::OpRetryKfcErrType& errorCode, uint32_t& retryCnt, uint32_t& beginSqePos, uint32_t& endSqePos, hcomm::HcclOpIdentifier& excuteOpId)` | 普通函数 | [in] opUnfoldParam. [in/out] collCommAicpu, fsmState, errorCode, retryCnt, beginSqePos, endSqePos, excuteOpId | `HcclResult` | 处理FSM RETRY |
| `UnfoldWithOpRetry(HcclCcKernelParam* opUnfoldParam, CollCommAicpu* collCommAicpu)` | 普通函数 | [in] opUnfoldParam. [in/out] collCommAicpu | `HcclResult` | 驱动FSM主循环，处理STOP_LAUNCH与ERROR分支 |
| `HcclOpExecFsmEndProcess(CollCommAicpu* collCommAicpu, const hcomm::HcclOpIdentifier& opId, uint32_t retryCnt)` | 普通函数 | [in] opId, retryCnt. [in/out] collCommAicpu | `HcclResult` | 处理FSM END并上报算子身份与次数 |

### 关键常量与映射表

| 常量 | 值 | 功能说明 |
|------|------|----------|
| `OP_RETRY_MAX_CNT` | `3` | 预留常量，实际使用可配置的 `retryMaxCnt_`，默认1，范围 [1, 10] |
| `Server States` | `RETRY_STATE_SERVER_RUNNING` / `RETRY_STATE_CMD_CHECK_LINK` / `RETRY_STATE_WAIT_LINK_CHECKED` / `RETRY_STATE_CHECK_ALL_LINK` / `RETRY_STATE_CMD_CHANGE_LINK` / `RETRY_STATE_WAIT_LINK_CHANGED` / `RETRY_STATE_HANDLE_ALL_ERR` / `RETRY_STATE_CMD_STOP_AICPU` / `RETRY_STATE_WAIT_AICPU_STOPED` / `RETRY_STATE_CMD_STOP_STREAM` / `RETRY_STATE_WAIT_STREAM_STOPED` / `RETRY_STATE_CMD_CLEAR_STREAM` / `RETRY_STATE_WAIT_STREAM_CLEARED` / `RETRY_STATE_CMD_STOP_TRANSPORT` / `RETRY_STATE_WAIT_STOP_TRANSPORT` / `RETRY_STATE_CMD_RESET_NOTIFY` / `RETRY_STATE_WAIT_NOTIFY_RESETED` / `RETRY_STATE_CMD_RESUME_TRANSPORT` / `RETRY_STATE_WAIT_RESUME_TRANSPORT` / `RETRY_STATE_CMD_CHECK` / `RETRY_STATE_WAIT_CHECK_INFO` / `RETRY_STATE_CHECK_OP` / `RETRY_STATE_CMD_CAN_RETRY` / `RETRY_STATE_WAIT_CAN_RETRY` / `RETRY_STATE_SERVER_RETRY_FAIL` / `RETRY_STATE_CMD_PLAN_SWITCH_NIC` / `RETRY_STATE_SERVER_WAIT_RESUME` / `RETRY_RESUME_STATE_SERVER_CHECK_LINK` / `RETRY_RESUME_STATE_SERVER_CHANGE_LINK` | RetryState中的Server状态，含Ascend 950PR&950DT系列产品预留值 |
| `Agent States` | `RETRY_STATE_AGENT_RUNNING` / `RETRY_STATE_RESP_AICPU_ERR` / `RETRY_STATE_RESP_LINK_CHECKED` / `RETRY_STATE_WAIT_CMD_STOP_AICPU` / `RETRY_STATE_POLL_AICPU_STOPED` / `RETRY_STATE_RESP_AICPU_STOPED` / `RETRY_STATE_WAIT_CMD_STOP_STREAM` / `RETRY_STATE_POLL_STREAM_STOPED` / `RETRY_STATE_RESP_STREAM_STOPED` / `RETRY_STATE_WAIT_CMD_CLEAR_STREAM` / `RETRY_STATE_RESP_STREAM_CLEARED` / `RETRY_STATE_RESP_LINK_CHANGED` / `RETRY_STATE_WAIT_CHANGE_LINK_INFO` / `RETRY_STATE_POLL_AICPU_CHANGED` / `RETRY_STATE_WAIT_CMD_STOP_TRANSPORT` / `RETRY_STATE_RESP_STOP_TRANSPORT` / `RETRY_STATE_WAIT_CMD_RESET_NOTIFY` / `RETRY_STATE_RESP_NOTIFY_RESETED` / `RETRY_STATE_WAIT_CMD_CHECK_LINK` / `RETRY_STATE_WAIT_CMD_RESUME_TRANSPORT` / `RETRY_STATE_RESP_RESUME_TRANSPORT` / `RETRY_STATE_WAIT_CMD_CHECK` / `RETRY_STATE_RESP_CHECK_INFO` / `RETRY_STATE_WAIT_CMD_CAN_RETRY` / `RETRY_STATE_POLL_AICPU_RETRYEND` / `RETRY_STATE_RESP_AICPU_RETRYEND` / `RETRY_STATE_RESP_RUNNING_ERR` / `RETRY_STATE_WAIT_CMD_RETRY_FAIL` / `RETRY_STATE_AGENT_RETRY_FAIL` / `RETRY_STATE_SEND_SWITCH_INFO` / `RETRY_STATE_WAIT_CMD_SEND_AICPU` / `RETRY_STATE_AGENT_WAIT_RESUME` / `RETRY_RESUME_STATE_AGENT_CHECK_LINK` / `RETRY_RESUME_STATE_AGENT_CHANGE_LINK` | RetryState中的Agent状态，含Ascend 950PR&950DT系列产品预留值 |
| `RetryCommand` | `RETRY_CMD_RUNNING` / `RETRY_CMD_CHECK_LINK` / `RETRY_CMD_STOP_AICPU` / `RETRY_CMD_STOP_STREAM` / `RETRY_CMD_CLEAR_STREAM` / `RETRY_CMD_STOP_TRANSPORT` / `RETRY_CMD_RESET_NOTIFY` / `RETRY_CMD_RESUME_TRANSPORT` / `RETRY_CMD_CHECK_OPNAME` / `RETRY_CMD_CAN_RETRY` / `RETRY_CMD_RETRY_FAIL` / `RETRY_CMD_NOTIFY_SWITCH_SUC` / `RETRY_CMD_NOTIFY_SWITCH_FAIL` / `RETRY_CMD_RETRY_CONSTRAINT_FAIL` / `RESUME_CMD_CHECK_LINK` / `RESUME_CMD_RUNNING` / `RETRY_CMD_RESERVED` | Server→Agent命令 |
| `HcclOpExecFSM` | `INIT`/`LAUNCH`/`WAIT_END`/`STOPPING`/`STOPPED`/`CHANGE_LINK`/`WAIT_RETRY`/`RETRY`/`END`/`ERROR`/`STOP_LAUNCH` | AICPU状态机，`CHANGE_LINK` 当前预留 |
| `OpRetryKfcCommand` | `OPRETRY_STOP_LAUNCH` / `OPRETRY_EXIT` / `OPRETRY_STOP_EXEC` / `OPRETRY_RETRY` / `OPRETRY_REPORT_RETRY_ERR` | Host Agent→AICPU重执行命令 |
| `HcclOpIdentifier` | `tag`/`index`/`streamId`/`opType`/`isSendRecv`/`srcRank`/`dstRank` | 算子身份 |
| `LinkPortStatus` | `struct { u32 cmd = LINK_PORT_STATUS_CMD; /* Ascend 950PR&950DT系列产品: defaultPort/backupPort/rankSize/rankList 字段已注释, 仅保留 cmd */ }` | 链路口状态上报结构体（Ascend 950PR&950DT系列产品仅保留 `cmd` 字段，所有主备网口信息字段都被注释，见 [op_retry_base.h](./host/op_retry_base.h)） |
| `AgentRetryInfo::linkState` | `bool linkState = true` | 链路状态预留字段（Ascend 950PR&950DT系列产品全代码无写入路径，初始值恒为 `true`，被 `CheckLinkStates` 消费但永远通过，见 [op_retry_host_def.h](./host/op_retry_host_def.h)） |
| `约束失败原因` | 算子身份不一致 / 重试次数达到上限 / linkState异常 | CheckRetryInfo校验失败原因 |

---

## 使用限制

### 支持的场景

| 芯片 | 运行模式 | Host侧 | AICPU侧 | 说明 |
|------|------|---------|----------|------|
| Ascend 950PR/Ascend 950DT | AICPU | 支持 | 支持 | 标准算子级重执行链路 |
| Ascend 950PR/Ascend 950DT | 集合通信（白名单内算子） | 支持 | 支持 | 集合通信选择全部rank；当前不支持Send/Recv/BatchSendRecv |
| Ascend 950PR/Ascend 950DT | Ns快恢接入 | 支持 | 支持 | *_WAIT_RESUME等待Ns恢复 |

### 规格约束

opRetry的开启与执行受三类约束共同作用：**通信域粒度**（通信域初始化时一次性判定，见 [op_retry_host_controller.cc](./host/op_retry_host_controller.cc) `UpdateCommRetryEnable`）、**算子粒度**（每次算子下发时判定，见 [HCCL op_common.cc](https://gitcode.com/cann/hccl/blob/master/src/ops/op_common/op_common.cc) `CanSupportOpRetry`）、以及其它全局约束。

#### 通信域粒度约束

| 约束 | 说明 | 源码位置 |
|---|---|---|
| 设备类型 | 仅 `DevType::DEV_TYPE_950`（Ascend 950PR&950DT系列产品）开启OpRetry | [op_retry_host_controller.cc](./host/op_retry_host_controller.cc) |
| 拓扑与重执行级别 | `rankGraph_` 非空且 `config_.perLevelRetryEnables[OP_RETRY_ENABLE_LEVEL_1]`、`config_.perLevelRetryEnables[OP_RETRY_ENABLE_LEVEL_2]` 中任一开启时，查询网络层。网络层列表有效、无L2且 `serverNum >= 1` 时按L1开关设置 `commRetryEnable`，否则禁用OpRetry | [op_retry_host_controller.cc](./host/op_retry_host_controller.cc) |
| 展开模式 | 仅 `HcclAccelerator::AICPU_TS` 与 `HcclAccelerator::AICPU` 两种展开模式支持；其它模式（CCU/AIV等）禁用OpRetry | [op_retry_host_controller.cc](./host/op_retry_host_controller.cc) |
| Host/Device IP | `hostIp` 与 `devIp` 至少一个有效，两者均无效时禁用 | [op_retry_host_controller.cc](./host/op_retry_host_controller.cc) |
| 通信域初始化方式 | 必须为rootinfo模式（不考虑ranktable）；`agentConnection` 对所有节点必需；`serverConnections` 对root节点必需 | [op_retry_host_controller.cc](./host/op_retry_host_controller.cc) |

#### 算子粒度约束

| 约束 | 说明 | 源码位置 |
|---|---|---|
| inplace | 算子为inplace时直接走原launch流程，不进入OpRetry | [HCCL op_common.cc](https://gitcode.com/cann/hccl/blob/master/src/ops/op_common/op_common.cc) |
| 设备类型 | 仅Ascend 950PR&950DT系列产品（`HcclDevType::DEV_TYPE_950`）走OpRetry，其它型号走原流程 | [HCCL op_common.cc](https://gitcode.com/cann/hccl/blob/master/src/ops/op_common/op_common.cc) |
| MC2算子 | MC2算子不支持OpRetry | [HCCL op_common.cc](https://gitcode.com/cann/hccl/blob/master/src/ops/op_common/op_common.cc) |
| 零拷贝 | `isZeroCopy=true` 不支持OpRetry | [HCCL op_common.cc](https://gitcode.com/cann/hccl/blob/master/src/ops/op_common/op_common.cc) |
| 对称内存 | `supportSymmetricMemory=true` 不支持OpRetry | [HCCL op_common.cc](https://gitcode.com/cann/hccl/blob/master/src/ops/op_common/op_common.cc) |
| 算子类型白名单 | 仅 `BROADCAST / ALLREDUCE / REDUCE / ALLGATHER / ALLGATHER_V / REDUCE_SCATTER / REDUCE_SCATTER_V / ALLTOALL / ALLTOALLV / ALLTOALLVC / SCATTER` 支持 | [HCCL op_common.cc](https://gitcode.com/cann/hccl/blob/master/src/ops/op_common/op_common.cc) |
| 通信域粒度联动 | 通过 `HcclConfigGetInfo(HCCL_CONFIG_TYPE_OP_RETRY_ENABLE_EFFECTIVE)` 查询综合环境变量、commConfig和通信域约束后最终生效的算子重执行使能状态；未开启走原流程 | [HCCL op_common.cc](https://gitcode.com/cann/hccl/blob/master/src/ops/op_common/op_common.cc) |
| 网络协议 | 当前Ascend 950PR&950DT系列产品AICPU算子重执行仅支持 `COMM_PROTOCOL_UB_CTP`（UB_CTP本身具备端到端可靠性）；其它协议（跨超RDMA、UBOE、PCIe P2P等）不支持 | [HCCL op_common.cc](https://gitcode.com/cann/hccl/blob/master/src/ops/op_common/op_common.cc) |

#### 其它约束

| 约束 | 说明 |
|---|---|
| **重执行次数限制** | `MaxCnt` 可配置，默认1，范围 [1, 10]。`retryCount >= RetryContext::GetRetryMaxCnt()` 时拒绝 |
| **算子一致性** | `CheckOpName` 比较本次故障算子参与rank上报的 `tag` 与 `index` |
| **链路状态约束** | 所有参与rank的channel端口必须UP |
| &nbsp;&nbsp;&nbsp;&nbsp;↳ **Ascend 950PR&950DT系列产品实际** | 因暂不支持跨超借轨，`AgentRetryInfo::linkState` 全代码无写入路径，初始值恒为 `true`（见 [op_retry_host_def.h](./host/op_retry_host_def.h)），`CheckLinkStates` 永远返回 `HCCL_SUCCESS`，本约束在Ascend 950PR&950DT系列产品上为占位、不参与重决；Agent ↔ Server之间的 `LinkPortStatus` 也仅交换空结构体（仅 `cmd` 字段），并不实际包含主备网口信息 |
| **Ascend 950PR&950DT系列产品限制** | 不支持RDMA重连、跨超借轨、BSR算子重执行 |
| **Server仅root rank** | 每个group仅在rank 0上创建Server |
| **per-group管理器** | 按 `groupId` 维护 `RetryContext` |
| **AICPU入口** | `RunAicpuOpUnfold` 必须包裹 `gHcclUnfoldFunc` |
| **状态机完整性** | 正常完成路径为 `INIT → LAUNCH → WAIT_END → END`。重执行时经 `STOPPING → STOPPED → WAIT_RETRY → RETRY` 后回到 `WAIT_END`，挂起与错误分别经 `STOP_LAUNCH`、`ERROR` 返回 |
| **AICPU ↔ Host通道** | 通过 `OpRetryLite`（基于 `AicpuOpRetryHdcHandler`）H2D/D2H交互 |
| **Server ↔ Agent通信** | 通过基于Host NIC的 `Hccl::Socket` 同步 |
| **Ns快恢集成** | 通过 `isPaused_` / `isAgentStateWaitResume_` / `isServerStateWaitResume_` 三标志 |
| **失败上报** | Server按上报标志下发失败命令，Agent按本地标志选择 `OPRETRY_REPORT_RETRY_ERR` 或 `OPRETRY_EXIT`。AICPU收到 `OPRETRY_REPORT_RETRY_ERR` 后调用Mailbox通知TSFW |
| **运行时依赖** | 算子必须先经 `RegisterOpRetryMachine` 注册 |
| **线程安全** | `state_` 为 `std::atomic<RetryState>`。`initialized_`、`startExec` 与WaitResume/退出标志为原子变量。`retryCnt` 是 `UnfoldWithOpRetry` 的局部变量 |
| **未启用功能** | Ascend 950PR&950DT系列产品限制相关状态保留变量但跳过对应逻辑 |
