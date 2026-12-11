# taskException 模块代码解析

## 功能描述

taskException 模块是 HCCL 集合通信库中的 **DFX（Design for eXcellence）异常诊断子系统**，负责在集合通信任务执行失败时进行异常捕获、错误信息解析、诊断日志打印和错误上报。该模块横跨 Host 侧和 AICPU 侧两个运行环境：

- **Host 侧**：接收 Runtime 下发的异常回调，根据异常来源与任务类型分发到不同的异常处理流程（通用任务异常 / CCU 任务异常 / NDA（RoCE）任务异常），完成 AICPU 错误信息读取、UB DFX 寄存器信息打印、集群监控错误上报等。
- **AICPU 侧**：以守护线程方式定期检测各通信域流上的 CQE（Completion Queue Entry）异常，完成异常 CQE 解析、错误信息组织、通过 HDC 通道上报到 Host 侧、通过 Mailbox 通知 TSFW。

核心能力包括：

1. 向 Runtime 注册/注销异常回调函数
2. 基于 GlobalMirrorTasks 查找异常 TaskInfo
3. 通过 HDC 通道从 AICPU 侧读取 ErrorMessageReport
4. 解析 CCU（Cube Compute Unit）任务异常，基于 CcuRep 指令表示体系还原出错指令上下文
5. 打印 UB DFX 寄存器信息辅助硬件诊断
6. 向集群监控上报 CQE 错误信息
7. 打印异常任务前序上下文（最多 50 条 task 信息）

---

## 目录描述

```text
taskException/
├── host/                                    # Host 侧异常处理
│   ├── hcclCommTaskException.h              # TaskExceptionHost / TaskExceptionHostManager 类声明
│   ├── hcclCommTaskException.cc             # Host 侧通用异常处理实现 + 回调注册管理
│   ├── ccuTaskException.h                   # CcuTaskException 类声明
│   ├── ccuTaskException.cc                  # CCU 任务异常处理实现（指令解析、寄存器读取、错误信息生成）
│   ├── ndaTaskException.h                   # NdaTaskException 类声明（NDA/RoCE 任务异常独立处理）
│   ├── ndaTaskException.cc                  # NDA（RoCE）异常处理实现（通信域快照、KFC D2H 报文读取、EI0002/EI0018 上报）
│   ├── dpuTaskException.h                   # DpuTaskException / DpuExceptionRecord 类声明（Host DPU 任务异常）
│   └── dpuTaskException.cc                  # Host DPU 任务异常：legacy 异常区与队列 CQ 失败留痕双来源定位
├── aicpu/                                   # AICPU 侧异常处理
│   ├── hcclCommTaskExceptionLite.h          # HcclCommTaskExceptionLite 类声明
│   ├── hcclCommTaskExceptionLite.cc         # AICPU 侧异常检测、CQE 解析、错误上报实现
│   ├── dpu_task_exception_lite.h            # DpuTaskExceptionLite 类声明（消费 DPU 线程 CQ）
│   ├── dpu_task_exception_lite.cc           # CQ 守护：轮询 CQE、组织错误、推进 ci
│   └── dpu_taskexp_dev_mem_registry.h/.cc   # DPU 异常共享内存注册表
└── common/res_TE.h                          # 异常区布局等公共定义
```

```text
ccu_dfx/（位于 base_comm/resources/ccu/ccu_dfx/）
├── ccu_error_info_v1.h                  # Ascend 950 错误信息数据结构定义（CcuErrorInfo、CcuLoopContext、CcuMissionContext 等）
├── ccu_error_info_v2.h                  # Ascend 960 错误信息数据结构定义（CcuLoopContextV2、CcuMissionContextV2）
├── ccu_dfx_schema.h                     # V1/V2 schema 分派接口声明（CcuVersionOps、GetCcuOps）
└── ccu_dfx_schema.cc                    # V1/V2 schema 分派实现（按设备类型 950→V1 / 960→V2 选取解码与打印实现）
```

> **层级归属**：L2（coll_communicator_mgr/dfx，依据 architecture-brief.md）；**编译归属**：Host 侧 `hcomm_coll_comm_obj`、Device 侧 `ccl_kernel`；**依赖头**：L3 的 `base_comm/inc/dfx/` 发布头及模块内 host/aicpu 头文件；**被谁调用**：coll_comm/communicator 与 AicpuDaemonService。

### 文件间关系

| 文件 | 功能 | 依赖关系 |
|------|------|----------|
| `hcclCommTaskException.h/.cc` | Host 侧主入口，注册 Runtime 异常回调，分发到通用/CCU 异常处理 | 依赖 `ccuTaskException.h` 处理 CCU 类型异常；依赖 `global_mirror_tasks.h` 查找 TaskInfo；通过回调从 AICPU 侧获取 ErrorMessageReport |
| `ccuTaskException.h/.cc` | CCU 任务异常专用处理，解析 CcuRep 指令表示、读取硬件寄存器 | 依赖 `ccu_error_info_v1.h` 的数据结构；依赖 `ccu_kernel_mgr.h` 获取 CcuRepContext；依赖 `ccu_urma_channel.h` 获取通道信息 |
| `ndaTaskException.h/.cc` | NDA（RoCE）任务异常独立处理类：遍历通信域快照读取 AICPU 上报的 ErrorMessageReport，按 linkType（ROCE/STANDARD_ROCE）分流，复用 TaskExceptionHost 打印任务上下文并上报 EI0002/EI0018 | 依赖 `coll_comm_mgr.h` 获取通信域快照（SnapshotCollComms/GetAicpuTaskException）；依赖 `global_mirror_tasks.h` 查找 TaskInfo；`.cc` 依赖 `hcclCommTaskException.h` 复用 TaskExceptionHost 的打印与上报能力 |
| `ccu_error_info_v1.h`（位于 `base_comm/resources/ccu/ccu_dfx/`） | Ascend 950 错误信息数据结构定义（CcuErrorInfo、CcuLoopContext、CcuMissionContext 等） | 被 `ccuTaskException.h/.cc` 引用；依赖 `ccu_rep_type_v1.h` 定义 CcuRepType 枚举 |
| `ccu_error_info_v2.h`（位于 `base_comm/resources/ccu/ccu_dfx/`） | Ascend 960 错误信息数据结构定义（CcuLoopContextV2、CcuMissionContextV2） | 被 `ccuTaskException.h` 引用；零外部依赖 |
| `ccu_dfx_schema.h`（位于 `base_comm/resources/ccu/ccu_dfx/`） | V1/V2 schema 分派接口声明，定义 CcuMissionInfo/CcuLoopInfo 语义输出结构与 CcuVersionOps 分派表项，声明 GetCcuOps 入口 | 依赖 `hccl_types.h` 定义 HcclResult；被 `ccu_dfx_schema.cc` 实现并被 `ccuTaskException.cc` 引用（GetCcuOps 被 ProcessCcuException / PrintPanicLogInfo / DecodeRawMissionInfo / FetchAndDecodeLoopInfo 调用） |
| `ccu_dfx_schema.cc`（位于 `base_comm/resources/ccu/ccu_dfx/`） | V1/V2 schema 分派实现，按设备类型（950→V1 / 960→V2）选取对应的 Mission/Loop 上下文解码与 CCUM DFX 寄存器打印实现 | 依赖 `ccu_dfx_schema.h` 接口；依赖 `ccu_error_info_v1.h` 的 CcuMissionContext / CcuLoopContext；依赖 `ccu_error_info_v2.h` 的 CcuMissionContextV2 / CcuLoopContextV2；依赖 `adapter_rts_common.h` 的 hrtGetDeviceType 获取设备类型 |
| `dpuTaskException.h/.cc` | Host DPU 任务异常入口：按 `(deviceId, streamId, taskId)` 定位失败任务，打印上下文并上报 EI0002 | 依赖 `coll_comm_mgr.h` 按 commId 反查线程/设备/异常区；依赖 `cpu_task_pipe.h` 读队列失败留痕（`GetDpuException`/`ClearDpuException`）；依赖 `global_mirror_tasks.h` 查找 TaskInfo |
| `dpu_task_exception_lite.h/.cc` | AICPU 侧 DPU 线程 CQ 守护：轮询 CQ、解析 CQE、推进 `ci` | 依赖 `coll_comm_aicpu.h` 取通信域 CQ 名片；依赖 `res_TE.h` 的异常区布局 |
| `hcclCommTaskExceptionLite.h/.cc` | AICPU 侧守护线程，检测 CQE 异常并上报 Host | 依赖 `coll_comm_aicpu.h` 获取 AICPU 通信域；依赖 `error_message_v2.h` 组织 ErrorMessageReport 并通过 HDC 上报 Host |

### TaskException文件交互

```mermaid
graph TB
    subgraph 注册入口
        HCCL[HCCL]
    end

    subgraph 异常触发源
        Runtime[Runtime]
    end

    subgraph Host侧
        hcomm_c_adpt_H[hcomm_c_adpt]
        CollComm[CollComm]
        HcclCommDfx[HcclCommDfx]
        MirrorTaskManager[MirrorTaskManager]
        TaskExceptionHost[TaskExceptionHost]
        NdaTaskException[NdaTaskException]
        CcuTaskException[CcuTaskException]
        CcuKernelMgr[CcuKernelMgr]
    end

    subgraph AICPU侧
        hcomm_c_adpt_D[hcomm_c_adpt]
        AicpuIndopProcess[AicpuIndopProcess]
        CollCommAicpu[CollCommAicpu]
        HcclCommDfxLite[HcclCommDfxLite]
        MirrorTaskManagerLite[MirrorTaskManagerLite]
        BGThread[AICPU背景线程]
        Lite[HcclCommTaskExceptionLite]
        StreamLite[StreamLite]
    end

    subgraph 外部组件
        hccp[hccp组件]
        rts[rts组件]
        error_manager[error_manager组件]
        hal[hal组件]
    end

    HCCL -->|HcclDfxRegOpInfoByCommId| hcomm_c_adpt_H
    HCCL -->|HcclDfxRegOpInfoByCommId| hcomm_c_adpt_D
    hcomm_c_adpt_H -->|RegisterAicpuTaskExceptionCallback| CollComm
    CollComm -->|Register| TaskExceptionHost
    hcomm_c_adpt_H -->|GetMirrorTaskManager| HcclCommDfx
    HcclCommDfx -->|SetCurrDfxOpInfo/AddTaskInfo| MirrorTaskManager
    hcomm_c_adpt_D -->|AicpuDfxOpInfoInit| AicpuIndopProcess
    AicpuIndopProcess -->|GetHcclCommDfxLite| CollCommAicpu
    CollCommAicpu -->|GetMirrorTaskManagerLite| HcclCommDfxLite
    HcclCommDfxLite -->|SetCurrDfxOpInfo/AddTaskInfo| MirrorTaskManagerLite
    Runtime -->|Process| TaskExceptionHost
    BGThread -->|Call| Lite
    TaskExceptionHost -->|ProcessNdaException| NdaTaskException
    TaskExceptionHost -->|ProcessCcuException| CcuTaskException
    CcuTaskException --> CcuKernelMgr
    Lite -->|GetThreadCqe| StreamLite
    Lite -->|HDC通道| TaskExceptionHost
    Lite -->|Mailbox| Runtime
    TaskExceptionHost -->|adapter_error_manager_pub| error_manager
    CcuTaskException -->|HccpRaCustomChannel| hccp
    TaskExceptionHost -->|orion_adapter_hccp| hccp
    TaskExceptionHost -->|orion_adapter_rts| rts
    Lite -->|dlHalEschedSubmitEvent| hal
```

---

## 流程描述

### 注册流程

#### Aicpu模式Host侧注册流程

```mermaid
sequenceDiagram
    participant HCCL
    participant hcomm_c_adpt
    participant CollComm
    participant TaskExceptionHost
    participant HcclCommDfx
    participant MirrorTaskManager

    Note over HCCL,MirrorTaskManager: 算子注册阶段

    HCCL->>hcomm_c_adpt: HcclDfxRegOpInfoByCommId
    Note right of hcomm_c_adpt: 注册算子DFX信息

    hcomm_c_adpt->>hcomm_c_adpt: ConvertToDfxOpInfo
    Note right of hcomm_c_adpt: 转换为内部DfxOpInfo<br/>设置isIndop_=true

    hcomm_c_adpt->>CollComm: RegisterAicpuTaskExceptionCallback
    Note right of CollComm: 注册AICPU异常回调

    CollComm->>TaskExceptionHost: Register
    Note right of TaskExceptionHost: 写入CommRegisterMap_<br/>首个comm注册时调用<br/>aclrtExceptionInfoCallbackRegister

    hcomm_c_adpt->>HcclCommDfx: GetMirrorTaskManager
    HcclCommDfx-->>hcomm_c_adpt: mirrorTaskManager
    hcomm_c_adpt->>MirrorTaskManager: SetCurrDfxOpInfo
    Note right of MirrorTaskManager: 设置当前算子信息

    Note over HCCL,MirrorTaskManager: 任务下发阶段

    HcclCommDfx->>HcclCommDfx: AddTaskInfoCallback
    Note right of HcclCommDfx: Thread/Channel回调触发<br/>创建TaskInfo关联DfxOpInfo
    HcclCommDfx->>MirrorTaskManager: AddTaskInfo
    Note right of MirrorTaskManager: 注册到GlobalMirrorTasks
```

#### Aicpu模式Device侧注册流程

```mermaid
sequenceDiagram
    participant HCCL
    participant hcomm_c_adpt
    participant AicpuIndopProcess
    participant CollCommAicpu
    participant HcclCommDfxLite
    participant MirrorTaskManagerLite

    Note over HCCL,MirrorTaskManagerLite: 算子注册阶段

    HCCL->>hcomm_c_adpt: HcclDfxRegOpInfoByCommId
    Note right of hcomm_c_adpt: aicpu_ts_primitives_c_adpt<br/>获取cpuWaitAicpuNotifyId

    hcomm_c_adpt->>AicpuIndopProcess: AicpuDfxOpInfoInit
    Note right of AicpuIndopProcess: 初始化AICPU侧算子信息

    AicpuIndopProcess->>AicpuIndopProcess: ConvertToDfxOpInfo
    Note right of AicpuIndopProcess: 设置isIndop_=true<br/>opIndex_自增

    AicpuIndopProcess->>CollCommAicpu: GetHcclCommDfxLite
    CollCommAicpu-->>AicpuIndopProcess: hcclCommDfxLite
    AicpuIndopProcess->>HcclCommDfxLite: GetMirrorTaskManagerLite
    HcclCommDfxLite-->>AicpuIndopProcess: mirrorTaskManagerLite
    AicpuIndopProcess->>MirrorTaskManagerLite: SetCurrDfxOpInfo
    Note right of MirrorTaskManagerLite: 设置当前算子信息

    Note over HCCL,MirrorTaskManagerLite: 任务下发阶段

    HcclCommDfxLite->>HcclCommDfxLite: AddTaskInfoCallback
    Note right of HcclCommDfxLite: Thread回调触发<br/>创建TaskInfo关联DfxOpInfo
    HcclCommDfxLite->>MirrorTaskManagerLite: AddTaskInfo
    Note right of MirrorTaskManagerLite: 注册到MirrorTaskManagerLite
```

#### CCU模式注册流程

```mermaid
sequenceDiagram
    participant HCCL
    participant hcomm_c_adpt
    participant HcclCommDfx
    participant MirrorTaskManager

    Note over HCCL,MirrorTaskManager: CCU与Aicpu共享HcclDfxRegOpInfoByCommId入口

    HCCL->>hcomm_c_adpt: HcclDfxRegOpInfoByCommId
    Note right of hcomm_c_adpt: 非AICPU_TS引擎时<br/>跳过RegAicpuTaskException

    hcomm_c_adpt->>hcomm_c_adpt: ConvertToDfxOpInfo
    Note right of hcomm_c_adpt: 设置isIndop_=true

    hcomm_c_adpt->>HcclCommDfx: GetMirrorTaskManager
    HcclCommDfx-->>hcomm_c_adpt: mirrorTaskManager
    hcomm_c_adpt->>MirrorTaskManager: SetCurrDfxOpInfo

    Note over HCCL,MirrorTaskManager: CCU任务下发阶段

    HcclCommDfx->>HcclCommDfx: AddTaskInfoCallback
    Note right of HcclCommDfx: AddTaskInfoCallback仅登记TaskInfo并注册getRemoteRankByHandle回调<br/>remoteRankId在profiling上报/异常处理消费时惰性填充
    HcclCommDfx->>HcclCommDfx: 创建TaskInfo关联DfxOpInfo
    HcclCommDfx->>MirrorTaskManager: AddTaskInfo
    Note right of MirrorTaskManager: 注册到GlobalMirrorTasks
```

### 异常处理流程

#### Host DPU（队列模式）异常处理流程

Host DPU 模式下任务由通信域内的 DPU 线程通过 SQ/CQ 队列执行，失败痕迹与 legacy 不同：legacy 写独立的 20B 异常区，队列模式则写进 `DpuCqMeta` 的 err 字段——CQE 会被 AICPU 侧 CQ 守护消费掉，只有这份元数据是持久可读的。

```mermaid
sequenceDiagram
    participant Runtime
    participant TaskExceptionHost
    participant DpuTaskException
    participant CollCommMgr
    participant CpuTaskPipe
    participant GlobalMirrorTasks

    Runtime->>TaskExceptionHost: ProcessCallback
    TaskExceptionHost->>DpuTaskException: ProcessDpuException(exceptionInfo, host)
    DpuTaskException->>CollCommMgr: SnapshotCollComms()
    loop 每个 commId
        DpuTaskException->>DpuTaskException: GetLegacyExceptionInfo（20B 异常区）
        alt legacy 命中
            Note right of DpuTaskException: 读 dstret/opIndex/taskId/streamId，fromQueue=false
        else 未命中
            DpuTaskException->>CollCommMgr: GetCpuThread(commId)
            DpuTaskException->>CpuTaskPipe: GetDpuException(errCode, taskId, streamId, opIndex)
            Note right of CpuTaskPipe: 读 CqMeta.err*，fromQueue=true
        end
    end
    alt record.errCode == 0
        DpuTaskException-->>TaskExceptionHost: HCCL_E_NOT_FOUND（非 DPU 任务，继续下一级分发）
    else 命中
        DpuTaskException->>GlobalMirrorTasks: FindTaskInfo(deviceid, streamId, taskId)
        DpuTaskException->>DpuTaskException: HandleDpuErrorReport（打印上下文 + EI0002）
        DpuTaskException->>CpuTaskPipe: ClearDpuException()
        Note right of CpuTaskPipe: 失败记录只一份，不清会让下次回调重复上报
    end
```

**失败留痕的写入约定**：执行段失败时先写 `errTaskId`/`errStreamId`/`errOpIndex`，内存屏障之后再写 `errCode`；读侧见到 `errCode` 非 0 才认为其余字段已落全。清理同样只由 host 侧异常回调做一次。

#### Aicpu模式Host侧异常处理流程

```mermaid
sequenceDiagram
    participant Runtime
    participant TaskExceptionHost
    participant NdaTaskException
    participant MirrorTaskManager
    participant CollComm
    participant CcuTaskException
    participant Legacy
    participant hccp组件
    participant error_manager组件

    Runtime->>TaskExceptionHost: ProcessCallback
    Note right of TaskExceptionHost: Runtime异常回调<br/>转发到Process

    alt IsMC2Exception
        TaskExceptionHost->>Legacy: TaskExceptionHandler::Process
        Note right of Legacy: 回退旧流程
    else 非MC2异常
        TaskExceptionHost->>NdaTaskException: ProcessNdaException
        Note right of NdaTaskException: 遍历通信域快照读KFC D2H报文<br/>仅ROCE/STANDARD_ROCE链路接管，已消费则回退

        alt NDA接管RoCE异常
            NdaTaskException->>CollComm: GetAicpuTaskException
            CollComm-->>NdaTaskException: ErrorMessageReport
            Note right of NdaTaskException: 认领成功，置hasAicpuReport_=true<br/>后续异常不再重复读旧报文
            NdaTaskException->>MirrorTaskManager: FindTaskInfo
            MirrorTaskManager-->>NdaTaskException: TaskInfo
            NdaTaskException->>NdaTaskException: PrintNdaErrorLog
            Note right of NdaTaskException: 打印BaseInfo/ParaInfo与任务上下文
            NdaTaskException->>error_manager组件: RPT_INPUT_ERR
            Note right of error_manager组件: TASK_NOTIFY_WAIT→EI0002<br/>其余RoCE异常→EI0018
        end

        TaskExceptionHost->>MirrorTaskManager: FindTaskInfo
        MirrorTaskManager-->>TaskExceptionHost: curTask

        alt 非Indop任务或commHandle未注册
            TaskExceptionHost->>Legacy: TaskExceptionHandler::Process
            Note right of Legacy: 回退旧流程
        else Indop任务且commHandle已注册
            alt taskType==TASK_CCU
                TaskExceptionHost->>CcuTaskException: ProcessCcuException
                Note right of CcuTaskException: 转CCU异常处理流程
            else 非CCU任务
                TaskExceptionHost->>TaskExceptionHost: ProcessException
                Note right of TaskExceptionHost: 检查hasAicpuReport_

                alt hasAicpuReport_为false
                    TaskExceptionHost->>CollComm: GetAicpuTaskException
                    CollComm-->>TaskExceptionHost: ErrorMessageReport
                end

                alt AICPU已上报错误(tag非空)
                    TaskExceptionHost->>TaskExceptionHost: HandleAicpuErrorReport
                    Note right of TaskExceptionHost: hasAicpuReport_=true
                    TaskExceptionHost->>TaskExceptionHost: 打印错误日志
                    Note right of TaskExceptionHost: BaseInfo/ParaInfo<br/>GroupInfo/OpDataInfo
                    TaskExceptionHost->>hccp组件: PrintUbDfxInfo→PrintUbRegisters→RaGetAuxInfo
                    Note right of hccp组件: RaCtxGetAuxInfo读取UB寄存器
                    TaskExceptionHost->>error_manager组件: ReportErrorMsg→RPT_INPUT_ERR
                    Note right of error_manager组件: TASK_NOTIFY_WAIT→EI0002<br/>UB/Write→EI0018
                    TaskExceptionHost->>TaskExceptionHost: GetAicpuCqeErrInfo
                    Note right of TaskExceptionHost: 上报集群监控<br/>ubCqeStatus非0且非0xFF（无效哨兵）时触发
                else AICPU无错误上报
                    TaskExceptionHost->>TaskExceptionHost: HandleHostErrorReport
                    Note right of TaskExceptionHost: Host侧自行打印错误信息<br/>TASK_NOTIFY_WAIT时打印前序task
                end
            end
        end
    end
```

#### Aicpu模式Device侧异常处理流程

```mermaid
sequenceDiagram
    participant AICPU背景线程
    participant HcclCommTaskExceptionLite
    participant CollCommAicpu
    participant StreamLite
    participant TaskExceptionHost
    participant hal组件

    AICPU背景线程->>HcclCommTaskExceptionLite: Call

    alt stopCall_为true
        Note right of HcclCommTaskExceptionLite: 跳过,防止刷屏
    else stopCall_为false
        HcclCommTaskExceptionLite->>HcclCommTaskExceptionLite: HandleExceptionCqe
        Note right of HcclCommTaskExceptionLite: 检测所有通信域CQE异常

        loop 遍历所有通信域
            HcclCommTaskExceptionLite->>CollCommAicpu: GetAllThread
            loop 遍历所有线程
                HcclCommTaskExceptionLite->>StreamLite: GetThreadCqe
                Note right of StreamLite: CqReportRecv获取CQE
                StreamLite-->>HcclCommTaskExceptionLite: cqeException, cqeStatus

                alt 存在异常CQE
                    HcclCommTaskExceptionLite->>HcclCommTaskExceptionLite: HcommThreadSetStatus(thread, THREAD_EXCEPTION)
                    Note right of HcclCommTaskExceptionLite: 标记线程异常状态，使 HcommThreadSynchronize 退出 sqHead != sqTail 死循环
                    HcclCommTaskExceptionLite->>HcclCommTaskExceptionLite: HcommExceptionExecuteCallback
                    Note right of HcclCommTaskExceptionLite: 先于报告开关向已注册回调转发错误事件
                    HcclCommTaskExceptionLite->>HcclCommTaskExceptionLite: PrintTaskExceptionBySqeId
                    Note right of HcclCommTaskExceptionLite: 打印Task/EID/Group/OpData
                    HcclCommTaskExceptionLite->>HcclCommTaskExceptionLite: ReportErrMsg

                    alt IsErrorReported为false
                        HcclCommTaskExceptionLite->>HcclCommTaskExceptionLite: GenerateErrorMessageReport
                        HcclCommTaskExceptionLite->>TaskExceptionHost: SendErrorMessageReportToHost
                        Note right of TaskExceptionHost: HDC通道上报
                        HcclCommTaskExceptionLite->>hal组件: SendTaskExceptionByMBox→dlHalEschedSubmitEvent
                        Note right of hal组件: Mailbox上报<br/>错误码转换见下方表格
                        HcclCommTaskExceptionLite->>CollCommAicpu: SetErrorReported(true)
                    end

                    alt NotifyWait超时(sqeType==PLACE_HOLDER)
                        HcclCommTaskExceptionLite->>CollCommAicpu: PrintCommTaskException
                        Note right of CollCommAicpu: 打印当前通信域所有流
                        loop 遍历其他通信域
                            HcclCommTaskExceptionLite->>HcclCommTaskExceptionLite: PrintAllCommTaskException
                        end
                    end
                end
            end
        end

        alt HandleExceptionCqe失败
            Note right of HcclCommTaskExceptionLite: stopCall_=true<br/>停止后续调用
        end
    end
```

**SendTaskExceptionByMBox 错误码转换表**（源码：`hcclCommTaskExceptionLite.cc:429-435`，常量定义：`hcomm_task_scheduler_error.h`）

| CQE sqeType | CQE errorCode | TS 错误码 | 值 | 说明 |
|-------------|--------------|-----------|-----|------|
| UB (sqeType=9) | 0x02 | TS_ERROR_HCCL_OP_UB_DDRC_FAILED | 0x3ea | UB本端返回ERROR |
| UB (sqeType=9) | 0x03 | TS_ERROR_HCCL_OP_UB_POISON_FAILED | 0x3eb | UB远端返回ERROR |
| UB (sqeType=9) | 0x05 | TS_ERROR_HCCL_OP_UB_LINK_FAILED | 0x3ec | UB网络异常，taack超时 |
| UB (sqeType=9) | 其他 | TS_ERROR_HCCL_OTHER_ERROR | 0x223 | UB其他错误 |
| SDMA (sqeType=11) | 0x09 | TS_ERROR_SDMA_LINK_ERROR | 0x222 | SDMA写拷贝超时代答或地址译码错误 |
| SDMA (sqeType=11) | 0x0a | TS_ERROR_SDMA_POISON_ERROR | 0x221 | SDMA读拷贝超时代答或读HBM返回ERROR |
| SDMA (sqeType=11) | 0x08 | TS_ERROR_SDMA_DDRC_ERROR | 0x220 | SDMA读HBM返回ERROR |
| SDMA (sqeType=11) | 其他 | TS_ERROR_HCCL_OTHER_ERROR | 0x223 | SDMA其他错误 |
| 其他sqeType | - | TS_ERROR_HCCL_OTHER_ERROR | 0x223 | 非UB/SDMA错误 |

#### CCU模式异常处理流程

```mermaid
sequenceDiagram
    participant Runtime
    participant TaskExceptionHost
    participant MirrorTaskManager
    participant CcuTaskException
    participant CcuKernelMgr
    participant CcuComponent
    participant hccp组件

    Runtime->>TaskExceptionHost: Process
    TaskExceptionHost->>MirrorTaskManager: FindTaskInfo
    MirrorTaskManager-->>TaskExceptionHost: curTask
    Note right of TaskExceptionHost: taskType==TASK_CCU时分派

    TaskExceptionHost->>CcuTaskException: ProcessCcuException
    Note right of CcuTaskException: 打印baseInfo/groupRank/opData

    CcuTaskException->>CcuKernelMgr: InitChannelMap
    Note right of CcuKernelMgr: GetInstance→GetKernel→GetChannels<br/>建立channelId→handle映射

    loop 遍历ccuExDetailInfo.missionInfo
        CcuTaskException->>CcuTaskException: PrintCcuErrorInfo
        CcuTaskException->>CcuTaskException: PrintPanicLogInfo
        Note right of CcuTaskException: 打印CCUM DFX寄存器
    end

    CcuTaskException->>CcuComponent: CleanTaskKillState
    CcuTaskException->>CcuComponent: CleanDieCkes

    Note over CcuTaskException,hccp组件: PrintCcuErrorInfo内部流程

    CcuTaskException->>CcuTaskException: GetCcuErrorMsg
    Note right of CcuTaskException: 生成CcuErrorInfo列表

    CcuTaskException->>hccp组件: HccpRaCustomChannel
    Note right of hccp组件: GetCcuMissionContext<br/>读取MissionContext寄存器
    hccp组件-->>CcuTaskException: missionContext

    CcuTaskException->>CcuKernelMgr: GetKernel
    CcuKernelMgr-->>CcuTaskException: kernel

    CcuTaskException->>CcuKernelMgr: GetRepByInstrId
    Note right of CcuKernelMgr: kernel强转为CcuRepContext<br/>查找异常指令对应的Rep
    CcuKernelMgr-->>CcuTaskException: rep

    CcuTaskException->>CcuTaskException: GenStatusInfo
    Note right of CcuTaskException: 生成Mission状态信息<br/>上报EI0002

    alt LOOPGROUP
        CcuTaskException->>CcuTaskException: GenErrorInfoLoopGroup
        Note right of CcuTaskException: 解析LoopGroup→遍历Loop→GenErrorInfoLoop
    else LOC_WAIT_EVENT
        CcuTaskException->>CcuTaskException: GenErrorInfoByRepType
        CcuTaskException->>CcuTaskException: 按mask位回溯依赖Rep
        Note right of CcuTaskException: 检查CKE期望值vs实际值<br/>按未置位bit回溯依赖Rep
    else 其他Rep(含LOC_WAIT_NOTIFY)
        CcuTaskException->>CcuTaskException: GenErrorInfoByRepType
        Note right of CcuTaskException: HANDLER_MAP分派到<br/>Read/Write/Notify等处理
    end

    CcuTaskException->>CcuTaskException: PrintCcuErrorLog
    Note right of CcuTaskException: 按CcuErrorType打印错误信息

    alt UB错误(missionStatus 0x01~0x05)
        CcuTaskException->>hccp组件: PrintCcuUbRegisters→RaBatchQueryJettyStatus
        Note right of hccp组件: 查询Jetty状态
        CcuTaskException->>hccp组件: PrintUbRegisters→RaGetAuxInfo
        Note right of hccp组件: RaCtxGetAuxInfo读取UB寄存器
        alt repType为READ/WRITE/BUF_READ/BUF_WRITE
            CcuTaskException->>CcuTaskException: GetCcuCqeErrorInfo
            Note right of CcuTaskException: ClusterMoniterGetCcuCqeErrInfo<br/>上报集群监控
        end
    end
```

---

## 接口描述（类图）

```mermaid
classDiagram
    class TaskExceptionHost {
        -mutex taskExceptionMutex_
        -unordered_set~u64~ CommRegisterMap_
        -atomic~bool~ hasAicpuReport_
        +GetInstance(s32) TaskExceptionHost*$
        +Register(u64) HcclResult
        +UnRegister(u64) HcclResult
        +ProcessCallback(rtExceptionInfo_t*) void$
        -Process(rtExceptionInfo_t*) void
        -HandleAicpuErrorReport(rtExceptionInfo_t*, ErrorMessageReport, TaskInfo) void
        -HandleHostErrorReport(rtExceptionInfo_t*, TaskInfo) void
        -ReportErrorMsg(TaskInfo, string, ErrorMessageReport, rtExceptionInfo_t*) void
        -GetGroupRankInfo(TaskInfo) string
        -ProcessException(rtExceptionInfo_t*, TaskInfo) void
        -PrintTaskContextInfo(uint32_t, uint32_t, uint32_t) void
        -PrintUbDfxInfo(rtExceptionInfo_t*, ErrorMessageReport) void
        -PrintGroupErrorMessage(...) void
        -PrintOpDataErrorMessage(...) void
        -PrintUbRegisters(s32, RdmaHandle) HcclResult
        -GetAicpuCqeErrInfo(...) void
        -ClusterMoniterGetAicpuCqeErrInfo(...) void
        -GetAicpuCqeErrRemoteLocalIdByRankId(CollComm, uint32_t, u32&) void
        -GetAicpuCqeErrNetInstanceByRankId(CollComm, uint32_t, string&) void
    }

    class NdaTaskException {
        +ProcessNdaException(rtExceptionInfo_t*, TaskExceptionHost&) HcclResult$
        -ReadNdaErrorMessage(rtExceptionInfo_t*, ErrorMessageReport&, string&) HcclResult$
        -PrintNdaTaskContextInfo(rtExceptionInfo_t*, TaskInfo, string, TaskExceptionHost&) void$
        -PrintNdaErrorLog(rtExceptionInfo_t*, TaskInfo, string, TaskExceptionHost&) void$
        -ReportNdaError(TaskInfo, ErrorMessageReport, rtExceptionInfo_t*, string, TaskExceptionHost&) void$
    }

    class CcuTaskException {
        +ProcessCcuException(rtExceptionInfo_t*, TaskInfo) void$
        -InitChannelMap(s32, u64) HcclResult$
        -GetCcuErrorMsg(deviceId, missionStatus, TaskInfo, vector~CcuErrorInfo~&) HcclResult$
        -GenErrorInfoByRepType(ErrorInfoBase, CcuRepBase*, vector~CcuErrorInfo~&) void$
        -GenErrorInfoLoop(ErrorInfoBase, CcuRepContext&, vector~CcuErrorInfo~&) HcclResult$
        -GenErrorInfoLoopGroup(ErrorInfoBase, CcuRepBase*, CcuRepContext&, vector~CcuErrorInfo~&) HcclResult$
        -GenStatusInfo(ErrorInfoBase, TaskInfo, vector~CcuErrorInfo~&) void$
        -PrintCcuErrorInfo(...) void$
        -PrintCcuErrorLog(...) void$
        -PrintCcuUbRegisters(...) HcclResult$
        -GetCcuJettys(...) HcclResult$
        -PrintUbRegisters(s32, RdmaHandle) HcclResult$
        -GetCcuErrorMsgByType(...) string$
        -GetCcuCqeErrorInfo(...) void$
        -GetRankIdByChannelId(...) RankId$
        -GetAddrPairByChannelId(...) pair$
    }

    class HcclCommTaskExceptionLite {
        -bool stopCall_
        -u32 devId_
        -MirrorTaskManager* mirrorTaskManager_
        -unordered_map threadsPrinted_
        +GetInstance() HcclCommTaskExceptionLite&$
        +Init(u32) void
        +Call() void
        +PrintAllCommTaskException() HcclResult
        +PrintCommTaskException(CollCommAicpu) HcclResult
        -HandleExceptionCqe() HcclResult
        -GetThreadCqe(thread, cqeException, cqeStatus) HcclResult
        -ProcessCqe(aicpuComm, exceptionInfo, cqeStatus, aicpuCommInfo) HcclResult
        -FillExceptionInfo(info, exceptionInfo) void
        -ReportErrMsg(aicpuComm, exceptionInfo) HcclResult
        -GenerateErrorMessageReport(...) HcclResult
        -GenerateTaskErrMsg(...) void
        -FillNotifyErrMsg(...) void
        -FillReduceErrMsg(...) void
        -FillDmaErrMsg(...) void
        -FillSdmaErrMsg(...) void
        -FillUbErrMsg(...) void
        -FillReduceInlineErrMsg(...) void
        -SendTaskExceptionByMBox(notifyId, tsId, exceptionInfo) HcclResult
        -SwitchUBCqeErrCodeToTsErrCode(u32) uint16_t
        -SwitchSdmaCqeErrCodeToTsErrCode(u32) uint16_t
        -PrintTaskExceptionBySqeId(...) HcclResult
        -PrintTaskContextInfo(...) HcclResult
        -CollectTaskContext(...) HcclResult
        -PrintEid(TaskInfo) void
        -GetGroupInfo(CollCommAicpu) string
        -GetSqeId(uint16_t, uint16_t) u32
    }

    class CcuErrorInfo {
        +CcuErrorType type
        +CcuRepType repType
        +uint8_t dieId
        +uint8_t missionId
        +uint16_t instrId
        +union msg
        +SetBaseInfo(...) void
    }

    class ErrorInfoBase {
        +int32_t deviceId
        +uint8_t dieId
        +uint8_t missionId
        +uint16_t currentInsId
        +uint16_t status
    }

    class CcuLoopContext {
        +GetCurrentIns() uint16_t
        +GetCurrentCnt() uint16_t
        +GetAddrStride() uint32_t
    }

    class CcuMissionContext {
        +GetStatus() uint16_t
        +GetCurrentIns() uint16_t
        +GetStartIns() uint16_t
        +GetEndIns() uint16_t
    }

    class CcuComponent {
        +GetInstance(devLogicId) CcuComponent$
        +CleanTaskKillState() HcclResult
        +CleanDieCkes(dieId) HcclResult
    }

    TaskExceptionHost ..> NdaTaskException : RoCE异常分派
    NdaTaskException ..> TaskExceptionHost : 复用私有打印/上报能力
    TaskExceptionHost ..> CcuTaskException : TASK_CCU时分派
    HcclCommTaskExceptionLite ..> TaskExceptionHost : HDC通道上报
    HcclCommTaskExceptionLite ..> hal组件 : dlHalEschedSubmitEvent
    TaskExceptionHost ..> hccp组件 : RaGetAuxInfo/HccpRaCustomChannel
    TaskExceptionHost ..> error_manager组件 : RPT_INPUT_ERR
    CcuTaskException ..> CcuComponent : 清理状态
    CcuTaskException ..> hccp组件 : HccpRaCustomChannel/RaGetAuxInfo
    CcuTaskException ..> CcuErrorInfo : 生成
    CcuTaskException ..> ErrorInfoBase : 使用
    CcuTaskException ..> CcuLoopContext : 读取寄存器
    CcuTaskException ..> CcuMissionContext : 读取寄存器
```

---

## 接口描述

### TaskExceptionHost

| 接口 | 类型 | 参数 | 返回值 | 功能说明 |
|------|------|------|--------|----------|
| `GetInstance(s32)` | 公有静态 | [in] deviceLogicID | `TaskExceptionHost*` | 获取指定设备的异常处理器，最大支持 65 个设备 |
| `Register(u64)` | 公有 | [in] commHandle | `HcclResult` | 将 commHandle 写入 CommRegisterMap_；首个 comm 注册时调用 `aclrtExceptionInfoCallbackRegister(ProcessCallback)` 向 RTS 注册异常回调 |
| `UnRegister(u64)` | 公有 | [in] commHandle | `HcclResult` | 从 CommRegisterMap_ 移除 commHandle；最后一个 comm 注销时调用 `aclrtExceptionInfoCallbackUnregister(ProcessCallback)` 向 RTS 注销回调 |
| `ProcessCallback(rtExceptionInfo_t*)` | 公有静态 | [in] exceptionInfo | void | Runtime 异常回调入口，通过 GetInstance 获取处理器后转发到 Process |
| `HandleAicpuErrorReport(rtExceptionInfo_t*, const ErrorMessageReport&, const TaskInfo&)` | 私有 | [in] exceptionInfo, [in] errorMessage, [in] taskInfo | void | 处理 AICPU 侧已上报的错误：打印 BaseInfo/ParaInfo/GroupInfo/OpDataInfo，调用 PrintUbDfxInfo、ReportErrorMsg，ubCqeStatus 非零且非 0xFF（无效哨兵）时调用 GetAicpuCqeErrInfo；命中哨兵时打 ERROR 日志并跳过 |
| `HandleHostErrorReport(rtExceptionInfo_t*, const TaskInfo&)` | 私有 | [in] exceptionInfo, [in] taskInfo | void | Host 侧自行处理异常：TASK_NOTIFY_WAIT 时打印前序 task 上下文并上报 EI0002，打印集群监控错误信息 |
| `ReportErrorMsg(const TaskInfo&, const string&, const ErrorMessageReport&, rtExceptionInfo_t*)` | 私有 | [in] exceptionTaskInfo, [in] groupRankContent, [in] errorMessage, [in] exceptionInfo | void | 根据任务类型上报不同错误码：TASK_NOTIFY_WAIT→EI0002，UB/Write 类型→EI0018 |
| `ProcessException(rtExceptionInfo_t*, const TaskInfo&)` | 私有 | [in] exceptionInfo, [in] taskInfo | void | 通用异常处理入口：检查 hasAicpuReport_，未上报时通过 CollComm::GetAicpuTaskException 获取 ErrorMessageReport，分派到 HandleAicpuErrorReport 或 HandleHostErrorReport |
| `PrintTaskContextInfo(uint32_t, uint32_t, uint32_t)` | 私有 | [in] deviceId, [in] streamId, [in] taskId | void | 打印异常任务前最多 50 条前序 task 上下文信息 |
| `PrintUbDfxInfo(rtExceptionInfo_t*, const ErrorMessageReport&)` | 私有 | [in] exceptionInfo, [in] errorMessage | void | 针对 UB 类型任务（TASK_WRITE_WITH_NOTIFY/TASK_UB 等）打印 UB CQE 状态和 EID 信息，并读取 UB DFX 寄存器 |
| `PrintUbRegisters(s32, RdmaHandle)` | 私有 | [in] devLogicId, [in] rdmaHandle | `HcclResult` | 通过 RaGetAuxInfo 读取并打印 UB DFX 寄存器信息 |
| `GetGroupRankInfo(const TaskInfo&)` | 私有 | [in] taskInfo | string | 从 TaskInfo 中获取 group/rankSize/rankId 信息 |
| `GetAicpuCqeErrRemoteLocalIdByRankId(CollComm*, uint32_t, u32&)` | 私有 | [in] collComm, [in] rankid, [out] remoteLocalId | void | 通过 RankGraph 获取远端 rank 对应的 LocalId |
| `GetAicpuCqeErrNetInstanceByRankId(CollComm*, uint32_t, string&)` | 私有 | [in] collComm, [in] rankid, [out] netInstanceId | void | 通过 RankGraph 获取远端 rank 对应的 NetInstanceId |

### DpuTaskException

| 接口 | 类型 | 参数 | 返回值 | 功能说明 |
|------|------|------|--------|----------|
| `ProcessDpuException(const rtExceptionInfo_t*, const TaskExceptionHost&)` | 公有静态 | [in] exceptionInfo, [in] host | `HcclResult` | DPU 任务异常入口：双来源定位失败任务（legacy 20B 异常区 / 队列 `CqMeta` err 字段），命中后上报 EI0002 并清零留痕；未命中返回 `HCCL_E_NOT_FOUND`，由调用方继续 NDA / 通用分发 |
| `GetLegacyExceptionInfo(const rtExceptionInfo_t*, const string&, DpuExceptionRecord&, DpuTaskExpMemRef&)` | 私有静态 | [in] exceptionInfo, [in] commId, [out] record, [out] expRef | `HcclResult` | legacy 来源：按 commId 反查异常区地址，读 dstret（错误码）、opIndex、taskId、streamId |
| `GetQueueExceptionInfo(const rtExceptionInfo_t*, const string&, DpuExceptionRecord&, shared_ptr<CpuThread>&)` | 私有静态 | [in] exceptionInfo, [in] commId, [out] record, [out] cpuThread | `HcclResult` | 队列来源：取通信域 CpuThread 的 `CpuTaskPipe`，`GetDpuException` 读失败留痕；deviceId 不匹配视为非本设备 |
| `ClearDpuExceptionInfo(const rtExceptionInfo_t*, const string&, CpuTaskPipe*)` | 私有静态 | [in] exceptionInfo, [in] commId, [in] queuePipe | `HcclResult` | 队列来源清 `errCode` 等字段；legacy 来源 memset 异常区。失败记录只一份，不清会重复上报 |
| `ReportDpuException(const rtExceptionInfo_t*, const DpuExceptionRecord&, const string&, const TaskExceptionHost&)` | 私有静态 | [in] exceptionInfo, [in] record, [in] commId, [in] host | `HcclResult` | 按 `(deviceid, streamId, taskId)` 在镜像队列定位失败任务，交给 `HandleDpuErrorReport` 打印上下文并上报 |
| `PrintDpuTaskContextInfo(uint32_t, const TaskInfo&, const string&)` | 私有静态 | [in] deviceId, [in] taskInfo, [in] stageErrInfo | void | 打印失败任务前最多 50 条上下文，图例覆盖 SDMA 与 DPU 线程级类型 |

`DpuExceptionRecord` 为定位结果载体：`errCode`（错误码）、`taskId` / `streamId` / `opIndex`（失败任务标识）、`fromQueue`（区分 legacy / 队列来源）。

### CcuTaskException

| 接口 | 类型 | 参数 | 返回值 | 功能说明 |
|------|------|------|--------|----------|
| `ProcessCcuException(const rtExceptionInfo_t*, const TaskInfo&)` | 公有静态 | [in] exceptionInfo, [in] taskInfo | void | CCU 任务异常处理主入口，初始化通道映射、遍历 Mission、打印错误和寄存器、清理 TaskKill 状态 |
| `InitChannelMap(s32, u64)` | 私有静态 | [in] deviceId, [in] ccuKernelHandle | `HcclResult` | 初始化 channelId→channelHandle 全局映射 `g_channelIdToHandle` |
| `GetCcuErrorMsg(int32_t, uint16_t, const TaskInfo&, vector<CcuErrorInfo>&)` | 私有静态 | [in] deviceId, [in] missionStatus, [in] taskInfo, [out] errorInfo | `HcclResult` | 获取 CCU 错误信息核心方法：读取 MissionContext，查找异常 Rep，分派到不同的 GenErrorInfo 方法 |
| `GenStatusInfo(const ErrorInfoBase&, const TaskInfo&, vector<CcuErrorInfo>&)` | 私有静态 | [in] baseInfo, [in] taskInfo, [out] errorInfo | void | 生成状态错误信息；EI0002 分支经 GetGroupRankInfo(taskInfo) 填充 group_rank_content（含 hcclUdi） |
| `GenErrorInfoByRepType(const ErrorInfoBase&, shared_ptr<CcuRepBase>, vector<CcuErrorInfo>&)` | 私有静态 | [in] baseInfo, [in] repBase, [out] errorInfo | void | 根据 CcuRepType 分派到对应的 GenErrorInfo 方法（使用 HANDLER_MAP 函数表） |
| `GenErrorInfoLoop(const ErrorInfoBase&, CcuRepContext&, vector<CcuErrorInfo>&)` | 私有静态 | [in] baseInfo, [in] ctx, [out] errorInfo | `HcclResult` | 解析 Loop 类型异常：读取 LoopContext 寄存器，递归解析 Loop 内的 Rep |
| `GenErrorInfoLoopGroup(const ErrorInfoBase&, shared_ptr<CcuRepBase>, CcuRepContext&, vector<CcuErrorInfo>&)` | 私有静态 | [in] baseInfo, [in] repBase, [in] ctx, [out] errorInfo | `HcclResult` | 解析 LoopGroup 类型异常：展开所有 Loop 并逐个解析 |
| `PrintCcuUbRegisters(const vector<CcuErrorInfo>&, s32, const TaskInfo&)` | 私有静态 | [in] errorInfos, [in] devLogicId, [in] taskInfo | `HcclResult` | 获取 CCU Jetty 状态，对错误 Jetty 打印 UB 寄存器 |
| `GetCcuJettys(const CcuErrorInfo&, pair<CcuChannelInfo, vector<CcuJetty*>>&)` | 私有静态 | [in] errorInfo, [out] ctx | `HcclResult` | 从 CcuErrorInfo 中获取 channelId，通过 channel→endpoint→ctxPool 链路获取 Jetty |
| `GetCcuCqeErrorInfo(const CcuErrorInfo&, const TaskInfo&, u32, uint8_t)` | 私有静态 | [in] ccuErrorInfo, [in] taskInfo, [in] locDeviceId, [in] missionStatus | void | 通过 channelId 获取 remoteRankId 和 NetInstanceId，调用 ClusterMoniterGetCcuCqeErrInfo 上报集群监控 |

### NdaTaskException

| 接口 | 类型 | 参数 | 返回值 | 功能说明 |
|------|------|------|--------|----------|
| `ProcessNdaException(const rtExceptionInfo_t*, TaskExceptionHost&)` | 公有静态 | [in] exceptionInfo, [in] host | `HcclResult` | NDA（RoCE）异常处理主入口：AICPU 报文已被消费时直接返回 NOT_FOUND 交回兜底；否则遍历通信域快照读取 KFC D2H 报文，仅 ROCE/STANDARD_ROCE 链路接管，查表后打印并上报 EI0002/EI0018 |
| `ReadNdaErrorMessage(const rtExceptionInfo_t*, ErrorMessageReport&, string&)` | 私有静态 | [in] exceptionInfo, [out] errMsg, [out] commId | `HcclResult` | 经 `CollCommMgr::GetAicpuTaskException` 在锁内读取各通信域的 AICPU 报文并按值返回，命中 RoCE 链路时返回 SUCCESS |
| `PrintNdaTaskContextInfo(const rtExceptionInfo_t*, const TaskInfo&, const string&, TaskExceptionHost&)` | 私有静态 | [in] exceptionInfo, [in] task, [in] stageErrInfo, [in] host | void | 复用 TaskExceptionHost::PrintTaskContextInfo 打印异常 task 前最多 50 条前序 task 上下文 |
| `PrintNdaErrorLog(const rtExceptionInfo_t*, const TaskInfo&, const string&, TaskExceptionHost&)` | 私有静态 | [in] exceptionInfo, [in] task, [in] stageErrInfo, [in] host | void | 分级打印 IndopBaseInfo/ParaInfo/BaseInfo(legacy) 及任务前序上下文 |
| `ReportNdaError(const TaskInfo&, const ErrorMessageReport&, const rtExceptionInfo_t*, const string&, TaskExceptionHost&)` | 私有静态 | [in] task, [in] errMsg, [in] exceptionInfo, [in] stageErrInfo, [in] host | void | TASK_NOTIFY_WAIT 上报 EI0002（ShouldReportError 去重），其余 RoCE 异常复用 ReportEI0018Error 上报 EI0018 |

### HcclCommTaskExceptionLite

| 接口 | 类型 | 参数 | 返回值 | 功能说明 |
|------|------|------|--------|----------|
| `GetInstance()` | 公有静态 | 无 | `HcclCommTaskExceptionLite&` | 获取单例实例 |
| `Init(u32)` | 公有 | [in] devId | void | 初始化设备ID |
| `Call()` | 公有 | 无 | void | 守护线程回调入口，调用 HandleExceptionCqe；失败后设置 stopCall_ 防止刷屏 |
| `HandleExceptionCqe()` | 私有 | 无 | `HcclResult` | 遍历所有通信域的所有线程，检测 CQE 异常并处理；检测到 error CQE 时调用 `HcommThreadSetStatus(thread, THREAD_EXCEPTION)` 标记线程异常状态，使 `HcommThreadSynchronize` 能退出 sqHead != sqTail 死循环 |
| `GetThreadCqe(Thread*, rtLogicCqReport_t&, CqeStatus&)` | 私有 | [in] thread, [out] cqeException, [out] cqeStatus | `HcclResult` | 通过 CqReportRecv 获取指定线程的 CQE 异常信息 |
| `ProcessCqe(CollCommAicpu*, const rtLogicCqReport_t&, const CqeStatus&, const vector<pair<string,CollCommAicpuMgr*>>&)` | 私有 | [in] aicpuComm, [in] exceptionInfo, [in] cqeStatus, [in] aicpuCommInfo | `HcclResult` | 处理 CQE 异常：先向已注册回调转发错误事件（载荷 taskId 为 32 位拼合全量、retCode 装原始 CQE errorCode），再打印 TaskException + 上报 Host + NotifyWait 超时时打印全通信域信息 |
| `FillExceptionInfo(HcommExceptionInfo&, const rtLogicCqReport_t&)` | 私有 | [in,out] info, [in] exceptionInfo | void | 组装异常回调载荷：taskId 为 32 位拼合全量，retCode 装原始 CQE errorCode；statusMerged 由 ResolveUbCqeStatus 按代际解析（960 取 jetty0.status，依据见「UB CQE 状态解析约束」；950 取 errorCode 低 8 位，查询失败或未适配置 0xFF 哨兵；非 UB 场景也取 errorCode 低 8 位） |
| `ReportErrMsg(CollCommAicpu*, const rtLogicCqReport_t&)` | 私有 | [in] aicpuComm, [in] exceptionInfo | `HcclResult` | 检查 IsErrorReported，未上报时生成 ErrorMessageReport 通过 HDC 上报 Host，并通过 Mailbox 通知 TSFW，然后 SetErrorReported(true) |
| `GenerateErrorMessageReport(CollCommAicpu*, const TaskInfo&, const rtLogicCqReport_t&, ErrorMessageReport&)` | 私有 | [in] aicpuComm, [in] taskInfo, [in] exceptionInfo, [out] errMsgInfo | `HcclResult` | 根据任务信息填充 ErrorMessageReport 的公共字段，然后调用 GenerateTaskErrMsg 填充任务类型特定字段 |
| `GenerateTaskErrMsg(const TaskInfo&, ErrorMessageReport&, const rtLogicCqReport_t&)` | 私有 | [in] taskInfo, [out] errMsgInfo, [in] exceptionInfo | void | 根据 taskType 分派到 FillNotifyErrMsg/FillReduceErrMsg/FillDmaErrMsg/FillUbErrMsg/FillSdmaErrMsg/FillReduceInlineErrMsg；960 UB 任务经 PrintUbLinkErrInfo 打印 jetty0 全字段明细行（含 status/subStatus 文本），非 UB 保持默认打印 |
| `FillNotifyErrMsg(const TaskInfo&, ErrorMessageReport&)` | 私有 | [in] taskInfo, [out] errMsgInfo | void | 填充 NOTIFY_WAIT/NOTIFY_RECORD 类型的 notifyId 和 notifyValue |
| `FillReduceErrMsg(const TaskInfo&, ErrorMessageReport&, const rtLogicCqReport_t&)` | 私有 | [in] taskInfo, [out] errMsgInfo, [in] exceptionInfo | void | 填充 UB_REDUCE_INLINE/WRITE_REDUCE_WITH_NOTIFY 类型的 reduceOp、notifyId、locEid、rmtEid、ubCqeStatus 等 |
| `FillDmaErrMsg(const TaskInfo&, ErrorMessageReport&, const rtLogicCqReport_t&)` | 私有 | [in] taskInfo, [out] errMsgInfo, [in] exceptionInfo | void | 填充 UB_INLINE_WRITE/WRITE_WITH_NOTIFY 类型，内部调用 FillUbErrMsg |
| `FillUbErrMsg(const TaskInfo&, ErrorMessageReport&, const rtLogicCqReport_t&)` | 私有 | [in] taskInfo, [out] errMsgInfo, [in] exceptionInfo | void | 填充 UB 类型的 locEid、rmtEid、ubCqeStatus、linkType、size 等 |
| `FillSdmaErrMsg(const TaskInfo&, ErrorMessageReport&)` | 私有 | [in] taskInfo, [out] errMsgInfo | void | 填充 SDMA 类型的 linkType、size、srcAddr、dstAddr |
| `FillReduceInlineErrMsg(const TaskInfo&, ErrorMessageReport&)` | 私有 | [in] taskInfo, [out] errMsgInfo | void | 填充 REDUCE_INLINE 类型的 reduceOp |
| `SendTaskExceptionByMBox(u32, u32, const rtLogicCqReport_t&)` | 私有 | [in] notifyId, [in] tsId, [in] exceptionInfo | `HcclResult` | 通过 Mailbox 向 TSFW 上报任务异常事件，包含错误码转换（UB/SDMA 错误码→TS 错误码） |
| `SwitchUBCqeErrCodeToTsErrCode(u32)` | 私有 | [in] cqeErrCode | `uint16_t` | UB CQE 错误码转 TS 错误码（详见 3.2.2 表格） |
| `SwitchSdmaCqeErrCodeToTsErrCode(u32)` | 私有 | [in] cqeErrCode | `uint16_t` | SDMA CQE 错误码转 TS 错误码（详见 3.2.2 表格） |
| `PrintAllCommTaskException()` | 公有 | 无 | `HcclResult` | 打印所有通信域的所有 Task 异常信息 |
| `PrintCommTaskException(CollCommAicpu*)` | 公有 | [in] aicpuComm | `HcclResult` | 打印指定通信域所有线程的 Task 异常信息 |
| `PrintTaskExceptionBySqeId(CollCommAicpu*, u32, u32)` | 私有 | [in] aicpuComm, [in] sqId, [in] sqeId | `HcclResult` | 打印指定 sqId/sqeId 的 Task 异常信息：BaseInfo/ParaInfo、EID、GroupInfo、OpData/TaskContext |
| `PrintTaskContextInfo(CollCommAicpu*, u32, u32)` | 私有 | [in] aicpuComm, [in] sqId, [in] taskId | `HcclResult` | 打印异常 task 前最多 50 条前序 task 上下文信息（按 opIndex 分段打印） |
| `CollectTaskContext(CollCommAicpu*, u32, u32, vector<TaskInfo*>&)` | 私有 | [in] aicpuComm, [in] sqId, [in] taskId, [out] taskContext | `HcclResult` | 从 MirrorTaskManagerLite 的队列中收集异常 task 前最多 50 条 task 信息 |
| `PrintEid(const TaskInfo&)` | 私有 | [in] taskInfo | void | UB 类型任务打印 localEid 和 remoteEid |
| `GetGroupInfo(CollCommAicpu*)` | 私有 | [in] aicpuComm | string | 获取通信域的 group/rankSize/localRank 信息 |
| `GetSqeId(uint16_t, uint16_t)` | 私有 | [in] taskId, [in] streamId | `u32` | 将 taskId 和 streamId 组合为 sqeId |

### 全局回调注册接口

| 接口 | 参数 | 功能说明 |
|------|------|----------|
| `RegisterGetAicpuCqeErrInfoCallBackHcomm(callback)` | AICPU CQE 错误信息回调 | 注册 AICPU CQE 错误信息上报到集群监控的回调 |
| `RegisterAicpuGetErrStatusVecCallBack(callback)` | AICPU 错误状态向量回调 | 注册获取 AICPU 侧异常设备状态列表的回调 |
| `RegisterGetCcuCqeErrInfoCallBackHcomm(callback)` | CCU CQE 错误信息回调 | 注册 CCU CQE 错误信息上报到集群监控的回调 |
| `RegisterCcuGetErrStatusVecCallBack(callback)` | CCU 错误状态向量回调 | 注册获取 CCU 侧异常设备状态列表的回调 |

---

## 使用限制

### 支持的场景

| 芯片 | 模式 | Host 侧 | AICPU 侧 | 说明 |
|------|------|---------|----------|------|
| Ascend 950PR/Ascend 950DT | AICPU | 支持 | 支持 | Indop 任务走新流程，非 Indop 任务回退 legacy TaskExceptionHandler |
| Ascend 950PR/Ascend 950DT | CCU | 支持 | 不涉及 | TASK_CCU 类型由 CcuTaskException 处理 |
| Ascend 950PR/Ascend 950DT | MC2 | 回退 legacy | 不涉及 | 回退至 legacy 目录下的 TaskExceptionHandler |

### 规格约束

1. **设备数量限制**：最大支持 65 个设备（`MAX_MODULE_DEVICE_NUM_V2 = 65`），`TaskExceptionHostManager::GetHandler` 在 devId >= 65 时返回 nullptr
2. **CCU 消息长度**：CCU 传输长度不能超过 256MB（`CCU_MSG_256MB_LEN`），超出时打印警告
3. **AICPU 重复上报防护**：Host 侧通过 `hasAicpuReport_` 标志位防止同一 TaskExceptionHost 重复处理 AICPU 上报的错误；AICPU 侧通过 `CollCommAicpu::IsErrorReported()` 标志位防止同一通信域重复上报
4. **Host 侧 comm 注册管理**：通过 `CommRegisterMap_` 管理 commHandle 注册，Process 时校验 commHandle 是否已注册，最后一个 comm 注销时清除 RTS 回调
4. **AICPU 侧刷屏防护**：`HcclCommTaskExceptionLite` 在 `HandleExceptionCqe` 失败后设置 `stopCall_=true`，停止后续调用
5. **CQE 错误信息获取**：CCU 侧通过 `isGetCqeErrInfo` 原子标志位避免重复获取 CQE 错误信息
6. **集群监控上报限制**：异常设备信息最多列出 3 个（`maxListSize = 3`）
7. **任务上下文打印限制**：最多打印异常 task 前 50 条 task 信息（`TASK_CONTEXT_SIZE = 50`），单次打印长度不超过 `TASK_CONTEXT_INFO_SIZE`
8. **CCU Mission 数量**：当前 `ccuMissionNum` 为 1，仅处理单个 Mission 异常
9. **CCU 指令回溯限制**：打印出错指令前最多 10 条指令（`loopUpInstrNum = 10`）
10. **CCU Loop 展开**：Loop 内的指令通过 `GenErrorInfoLoop` 递归展开，LoopGroup 通过 `GenErrorInfoLoopGroup` 展开所有 Loop
11. **错误码转换**：AICPU 侧 UB/SDMA 错误码需转换为 TS 错误码后才能通过 Mailbox 上报，未识别的错误码统一转为 `TS_ERROR_HCCL_OTHER_ERROR`
12. **线程安全**：`g_communicatorCallbackMapV2` 和 `g_channelIdToHandle` 均通过 mutex 保护并发访问

### UB CQE 状态解析约束（jetty0 契约依据）

960 芯片的 UB 类型 CQE（`sqeType == ubSqeType`）中，`rtLogicCqReport_t.u1` 携带两个 jetty 槽位的状态：`u1.info[0]` 为 jetty0 槽位，`u1.info[1]` 为 jetty1 槽位，分别对应 UB doorbell SQE 的两个 doorbell 槽位。`ResolveUbCqeStatus` 与 `PrintUbLinkErrInfo` 只解析 jetty0 槽位，依据如下：

1. **解析规则**：`ubCqeStatus` 取 jetty0 槽位的 `status`；`subStatus` 仅用于生成日志文本，不并入状态码；jetty1 槽位不参与解析
2. **生产者侧依据**：HCOMM 构造 UB doorbell SQE 时固定 `doorbellNum = 1`，只填写第 1 个 doorbell 槽位（`jettyId1/funcId1/piValue1/dieId1`），见 `BuildA5SqeUbDbSend`（`src/legacy/ascend950/unified_platform/resource/stream/aicpu/sqe_build_a5.h`）。因此 HCOMM 下发的 SQE 对应的 CQE 中，只有 jetty0 槽位可能携带有效状态
3. **传递侧依据**：驱动将硬件 CQE 的两个 jetty 槽位按下标一一对应写入软逻辑 CQE（driver-dev 仓 `trs_stars_v2_cqe_to_logic_cqe`），再经 `halCqReportRecv` 原样拷贝给 HCOMM。该链路不做槽位合并或重排，异常槽位不会被前置到 jetty0
4. **结论**：对 HCOMM 下发的 UB 任务，jetty0 槽位即代表状态。即使 jetty1 槽位出现异常值，`ubCqeStatus` 仍以 jetty0 槽位为准，UT `Ut_GenerateTaskErrMsg_When_A6UbJetty1Abnormal_Expect_UbCqeStatusFromNormalJetty0` 固化该行为
5. **演进约束**：若后续 HCOMM 在一个 UB doorbell SQE 中下发两个 doorbell（`doorbellNum = 2`），或驱动调整槽位填写规则，需将解析改为扫描两个槽位，并同步更新上述 UT
