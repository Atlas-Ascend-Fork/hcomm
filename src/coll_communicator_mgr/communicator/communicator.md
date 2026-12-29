# communicator模块代码解析

## 功能描述

communicator模块是HCOMM集合通信域管理（HCCM，L2层）的**核心模块**，负责集合通信域上下文的创建、初始化、销毁管理，以及多通信域间的资源共享。该模块横跨Host侧和AICPU侧两个运行环境：

- **Host侧**：`CollComm` 承载单个通信域上下文（RankGraph、MyRank、通信引擎资源、对称内存、KFC通道等）；`CollCommMgr` 以单例管理多个 `CollComm` 的注册/注销，并提供集群监控、保序下发线程、任务终止处理、CCU CcuBuffer模式通信域预留等共享资源；`IndependentOp` 支撑独立算子（自定义算子）AICPU通信域的公共初始化；`GroupScheduleMgr` 负责Group P2P任务的收发排序调度。
- **AICPU侧**：`CollCommAicpuMgr` 以单例管理group→`CollCommAicpu` 注册表；`CollCommAicpu` 承载AICPU侧通信域上下文（线程资源、通道句柄、DFX、N秒快恢）；`c_adpt` 提供kernel入口及其C++适配层；`resource_mgr` 下的 `ThreadAicpuMgr` 管理设备流线程。

核心能力包括：

1. Host侧通信域初始化（fullMode/simpleMode 两种模式）与销毁
2. 通信域初始化时按protocol + netLayer预制URMA/UB Memory worldTeam
3. URMA / UB Memory对称内存窗口的注册、注销、查询与远端内存回填
4. Host与AICPU间KFC（Kernel Function Control）H2D/D2H命令通道
5. AICPU侧通信域生命周期管理（创建、使用标记、销毁命令处理、背景守护线程）
6. AICPU侧设备流线程初始化，以及建链后通道句柄记录、DFX注册与复用通道内存追加
7. 通信域N秒快恢（Suspend/Clean/Resume）
8. Group P2P任务的调度排布（按server分组生成send/recv轮次表并排序任务）
9. 多通信域共享资源管理（ClusterMonitor、OrderLaunchThreadMgr、TaskAbortHandler、CCU CcuBuffer模式通信域预留）

---

## 目录描述

- **层级归属** — `coll_communicator_mgr` / `communicator`
- **编译归属** — Host (`hcomm_coll_comm_obj`), AICPU (`ccl_kernel`)
- **依赖头** — Host (`comm_engine_res_manager.h`, `hcclCommDfx.h`), AICPU (`comm_engine_res_aicpu_mgr.h`, `hcclCommDfxLite.h`)
- **被谁调用** — `HcclDfxRegOpInfoByCommId` (Host, AICPU), `RunAicpuDfxInitV2` (AICPU)

```text
communicator/
├── coll_comm.h                              # CollComm 类声明 + HcommWindow 全局索引接口
├── coll_comm.cc                             # CollComm 实现（初始化/销毁/对称内存窗口/N秒快恢）
├── coll_comm_mgr.h                          # CollCommMgr 单例类声明
├── coll_comm_mgr.cc                         # CollCommMgr 实现（多通信域注册表 + 共享资源）
├── independent_op.h                         # IndependentOp 类声明
├── independent_op.cc                        # IndependentOp 实现（独立算子AICPU通信域公共初始化）
├── independent_op_context_manager.h         # ContextManager 类声明（通信引擎上下文管理）
├── independent_op_context_manager.cc        # ContextManager 实现（引擎 ctx 创建/查询/拷贝/销毁 + 互斥保护）
├── legacy_op_hcom_info.h                    # legacy ascend910 历史兼容（HcclInfoTag/HcclOpInfoCtx）
├── group_schedule_mgr/
│   ├── group_schedule_mgr.h                 # GroupScheduleMgr类声明 + thread_local P2P任务接口
│   └── group_schedule_mgr.cc                # Group P2p调度生成与任务排序实现
└── device/                                  # AICPU侧
    ├── coll_comm_aicpu.h                    # CollCommAicpu类声明
    ├── coll_comm_aicpu.cc                   # AICPU通信域上下文实现（初始化/快恢/DFX）
    ├── coll_comm_aicpu_mgr.h                # CollCommAicpuMgr单例类声明
    ├── coll_comm_aicpu_mgr.cc               # AICPU通信域注册表 + 全局环境/背景线程初始化
    ├── coll_comm_aicpu_destroy_func.h       # CollCommAicpuDestroyFunc类声明
    ├── coll_comm_aicpu_destroy_func.cc      # AICPU守护函数：处理DESTROY_AICPU_COMM命令
    ├── hccl_aicpu_hdc_handler.h             # HcclAicpuHdcHandler类声明
    ├── hccl_aicpu_hdc_handler.cc            # KFC命令H2D/D2H通道封装实现
    ├── c_adpt/                              # kernel入口与适配层
    │   ├── coll_comm_aicpu_kernel.h         # extern "C" kernel入口声明（RunAicpuCommInit等）
    │   ├── coll_comm_aicpu_kernel.cc        # kernel入口实现（按设备类型分派新/旧流程）
    │   ├── coll_comm_aicpu_kernel_adpt.h    # kernel入口C++适配层声明
    │   └── coll_comm_aicpu_kernel_adpt.cc   # Acquire→操作→Release流程封装
    └── resource_mgr/                        # AICPU资源管理
        └── local/my_rank/comm_engine_reses/
            ├── comm_engine_res_aicpu_mgr.h  # CommEngineResAicpuMgr类声明
            ├── comm_engine_res_aicpu_mgr.cc # 线程资源聚合管理
            └── threads/
                ├── thread_aicpu_mgr.h       # ThreadAicpuMgr类声明
                └── thread_aicpu_mgr.cc      # 设备流线程管理（真线程/桩线程分流+回调注册）
```

### 文件间关系

| 文件 | 功能 | 依赖关系 |
|------|------|----------|
| `coll_comm.h/.cc` | Host侧通信域上下文：RankGraph/MyRank/资源管理器持有、worldTeam预制、对称内存窗口管理、N秒快恢 | 依赖 `RankGraphV2`/`MyRank`/`CommEngineResMgr`/`ChannelManager`/`HcclCommDfx`；依赖 `HcclTeamMgr`/`HcommTeam*` 接口（base_comm）管理team与window；依赖 `TaskExceptionHost` 注册异常回调；依赖 `HDCommunicate` 建立KFC通道 |
| `coll_comm_mgr.h/.cc` | 多通信域注册表与共享资源单例 | 持有 `CollComm*` 注册表、每设备 `ClusterMonitor`/`OrderLaunchThreadMgr`、`HcclTaskAbortHandler`、`CollCommConfigMgr`；GetInstance中先构造base_comm单例（`HcommResMgrInit`）并预热 `SharedJettyChannelPool` 保证析构顺序 |
| `independent_op.h/.cc` | 独立算子AICPU通信域公共初始化 | 组装 `CommAicpuParam` 下发参数；依赖 `CommEngineResMgr`/`ChannelManager`/`CommMemMgr`；通过 `AicpuAclKernelLaunch` 下发 `RunAicpuCommInit` kernel |
| `legacy_op_hcom_info.h` | legacy ascend910历史兼容的算子通信域信息（`HcclOpInfoCtx`） | 被 `CollCommMgr` 的Legacy系列接口持有；仅bug修复与兼容维护，不再演进 |
| `group_schedule_mgr/group_schedule_mgr.h/.cc` | Group P2P任务调度：按server分组生成收发轮次表并排序任务 | 依赖 `HcclRankGraphGetInstSizeListByLayer` 获取server规模；依赖 `CalGCD`（coll_alg_utils）；thread_local维护 `hcclP2pTaskNums` 与 `hcclGroupCommListV2` |
| `device/coll_comm_aicpu.h/.cc` | AICPU侧通信域上下文：初始化、快恢、DFX、legacy 910B wrapper | 依赖 `HcclCommDfxLite`（DFX）、`NsRecoveryLite`（快恢）、`HDCommunicate`（KFC通道）、`CommEngineResAicpuMgr`（资源）与base_comm transport（通道清理/恢复）；被 `CollCommAicpuMgr` 持有 |
| `device/coll_comm_aicpu_mgr.h/.cc` | AICPU侧通信域注册表单例与全局环境初始化 | 持有group→`CollCommAicpu` map（读写锁）；`InitBackGroundThread` 向 `AicpuDaemonService` 注册 `HcclCommTaskExceptionLite`/`CollCommAicpuDestroyFunc`/`NsRecoveryFuncLite`/`CollRtsqPollCompletionDaemon`/`StreamTaskMonitor`，并调 `StartMC2MaintenanceThread` 拉起背景线程 |
| `device/coll_comm_aicpu_destroy_func.h/.cc` | AICPU守护函数：轮询各通信域KFC命令，处理 `DESTROY_AICPU_COMM` | 依赖 `CollCommAicpuMgr` 遍历与销毁通信域；依赖 `StreamTaskMonitor` 清理流监控数据；依赖 `FindTaskExpDevMem`/`EraseTaskExpDevMem` 管理DPU taskexception共享内存 |
| `device/hccl_aicpu_hdc_handler.h/.cc` | KFC命令通道封装：H2D取命令、D2H回状态 | 依赖 `HDCommunicate` 与 `KfcCommand`/`KfcExecStatus` 数据结构；被 `NsRecoveryLite`（dfx/ns_recovery/aicpu）持有，封装CollCommAicpu经 `NsRecoveryLite::Init` 传入的KFC通道 |
| `device/c_adpt/coll_comm_aicpu_kernel.h/.cc` | extern "C" kernel入口（6个），按设备类型分派 | 950/960设备走新流程（`CollCommAicpuKernelAdpt*` / `CollCommAicpuMgr`）；其他设备回退 `AicpuHcclProcess` legacy流程 |
| `device/c_adpt/coll_comm_aicpu_kernel_adpt.h/.cc` | kernel入口C++适配层，封装Acquire→操作→Release骨架 | 依赖 `CollCommAicpuMgr` 获取/释放通信域；委托 `CommEngineResAicpuMgr`/`CollCommAicpu` 完成具体操作 |
| `device/c_adpt/aicpu_ts_diag_c_adapt.cc` | AICPU诊断C接口适配：`HcommRegOpInfo`/`HcommRegOpTaskException` 转发到 `AicpuHcclProcess` | 依赖 `hcomm_diag.h`、`AicpuHcclProcess`；编入 `ccl_kernel`/`aicpu_custom` |
| `device/resource_mgr/.../comm_engine_res_aicpu_mgr.h/.cc` | AICPU通信引擎资源聚合管理（线程） | 组合 `ThreadAicpuMgr`，被 `CollCommAicpu` 持有 |
| `device/resource_mgr/.../threads/thread_aicpu_mgr.h/.cc` | 设备流线程管理：创建 `AicpuTsThread`、真/桩线程分流、DFX与缓存回调注册 | 依赖 `AicpuTsThread`/`StreamLite`/`RtsqA5`（base_comm）；依赖 `HcclCommDfxLite` 上报流任务；依赖 `AicpuTaskCacheManager` 注册任务缓存回调 |

### communicator文件交互

```mermaid
graph TB
    subgraph Host侧
        HCCL[HCCL/GE框架]
        hcomm_c_adpt[hcomm_c_adpt]
        Legacy910[legacy hccl_comm]
        CollCommMgr[CollCommMgr]
        CollComm[CollComm]
        IndependentOp[IndependentOp]
        GroupScheduleMgr[GroupScheduleMgr]
        MyRank[MyRank]
        HcclCommDfx[HcclCommDfx]
        SymmetricMemory[SymmetricMemory/UbMemSymmetricMemory]
    end

    subgraph AICPU侧
        Kernel[c_adpt kernel入口]
        KernelAdpt[KernelAdpt]
        CollCommAicpuMgr[CollCommAicpuMgr]
        CollCommAicpu[CollCommAicpu]
        CommEngineResAicpuMgr[CommEngineResAicpuMgr]
        ThreadAicpuMgr[ThreadAicpuMgr]
        DestroyFunc[CollCommAicpuDestroyFunc]
        HdcHandler[HcclAicpuHdcHandler]
    end

    subgraph仓内关联模块
        TaskException[taskException模块]
        NsRecoveryLite[NsRecoveryLite]
        base_comm[base_comm L3: HcommTeam/HcommChannel/Thread/Transport]
        DaemonService[AicpuDaemonService]
        AicpuHcclProcess[AicpuHcclProcess legacy]
    end

    HCCL -->|commInit/资源注册| hcomm_c_adpt
    hcomm_c_adpt -->|创建/Init| CollComm
    hcomm_c_adpt -->|独立算子配置| IndependentOp
    Legacy910 -->|RegisterCollComm| CollCommMgr
    CollComm -->|Register/UnRegister| CollCommMgr
    CollComm --> MyRank
    CollComm --> HcclCommDfx
    CollComm --> SymmetricMemory
    CollComm -->|持有groupScheduleMgr| GroupScheduleMgr
    CollComm -->|Register| TaskException
    CollComm -->|HcommTeam*/HcommChannel*| base_comm
    CollCommMgr -->|HcommResMgrInit预热| base_comm
    CollComm -->|KFC H2D/D2H通道| CollCommAicpu
    IndependentOp -->|RunAicpuCommInit kernel| Kernel
    Kernel -->|950/960| KernelAdpt
    Kernel -->|其他设备| AicpuHcclProcess
    KernelAdpt -->|Acquire/Release| CollCommAicpuMgr
    KernelAdpt -->|InitThreads| CommEngineResAicpuMgr
    Kernel -->|FindCommByGroup| CollCommAicpuMgr
    Kernel -->|RecordChannels| CollCommAicpu
    Kernel -->|UpdateMemInfoEntry| base_comm
    KernelAdpt -->|Resume| CollCommAicpu
    CollCommAicpuMgr -->|持有| CollCommAicpu
    CollCommAicpu --> CommEngineResAicpuMgr
    CollCommAicpu -->|Clean/Resume transport| base_comm
    CommEngineResAicpuMgr --> ThreadAicpuMgr
    ThreadAicpuMgr -->|AicpuTsThread/RtsqA5| base_comm
    DestroyFunc -->|GetAllComms/DestroyComm| CollCommAicpuMgr
    DestroyFunc -->|BackGroundGetCmd/SetStatus| CollCommAicpu
    DestroyFunc -->|Register| DaemonService
    CollCommAicpuMgr -->|InitBackGroundThread注册| DaemonService
    CollCommAicpu -->|持有 nsRecoveryLitePtr_| NsRecoveryLite
    NsRecoveryLite -->|持有| HdcHandler
```

---

## 流程描述

### 通信域初始化流程

#### Host侧fullMode初始化流程（Ascend 950PR&950DT系列产品及后续新架构）

```mermaid
sequenceDiagram
    participant hcomm_c_adpt
    participant CollComm
    participant CollCommMgr
    participant MyRank
    participant base_comm
    participant TaskExceptionHost

    hcomm_c_adpt->>CollComm: Init(rankGraph, binHandle, cclBuffer)
    CollComm->>CollCommMgr: InitConfigMgr
    Note right of CollCommMgr: 初始化CollCommConfigMgr

    CollComm->>CollComm: DlHalFunctionInit
    CollComm->>CollComm: rankGraphOwner_ = RankGraphV2(rankGraph)
    CollComm->>CollComm: GetRankIpPortMap
    Note right of CollComm: 从HcclCommunicator获取<br/>RankId→(IP→端口)映射<br/>单卡多进程防端口冲突

    CollComm->>CollComm: CommEngineResMgr/ContextManager创建
    CollComm->>MyRank: make_shared + Init
    CollComm->>CollComm: hrtGetDevice → deviceLogicId_

    CollComm->>base_comm: InitWorldTeams
    Note right of base_comm: 遍历 netLayer，按协议预制 URMA worldTeam<br/>选取左右邻居均有 UB_MEM 链路的最高层<br/>有候选层且驱动支持时预制 LSA worldTeam

    CollComm->>base_comm: InitSymmetricMemory
    Note right of base_comm: 创建URMA SymmetricMemory<br/>存在LSA Team时创建<br/>UbMemSymmetricMemory并Init

    CollComm->>CollComm: InitHDCommunicate
    Note right of CollComm: 创建KFC与重执行各一对H2D/D2H<br/>共享内存通道(InitHost)

    CollComm->>CollComm: HcclCommDfx Init
    CollComm->>TaskExceptionHost: Register(this)
    CollComm->>MyRank: SetKfcControlTransfer
    Note right of CollComm: commStatus_=READY<br/>持有cclBuffer shared_ptr
```

#### Host侧simpleMode初始化流程（A2/A3老芯片）

```mermaid
sequenceDiagram
    participant hcomm_c_adpt
    participant CollComm
    participant MyRank

    hcomm_c_adpt->>CollComm: Init(rankGraph, binHandle, cclBuffer)
    Note right of CollComm: initMode_==simpleMode<br/>架构限制仅管理RankGraph/MyRank

    CollComm->>CollComm: DlHalFunctionInit
    CollComm->>CollComm: rankgraph_ = static_cast<RankGraph*>(rankGraph)
    Note right of CollComm: 静态对象裸指针<br/>CollComm不负责释放

    CollComm->>CollComm: rankgraph_->GetRankSize
    CollComm->>MyRank: make_shared + Init
    Note right of CollComm: commStatus_=READY
```

#### AICPU侧通信域初始化流程

```mermaid
sequenceDiagram
    participant Host侧
    participant Kernel
    participant CollCommAicpuMgr
    participant CollCommAicpu
    participant AicpuDaemonService
    participant 背景线程

    Host侧->>Kernel: RunAicpuCommInit(commAicpuParam)
    Note right of Kernel: 由IndependentOp::<br/>KernelLaunchAicpuCommInit<br/>经AicpuAclKernelLaunch下发

    alt 设备类型为950/960
        Kernel->>CollCommAicpuMgr: InitComm
        CollCommAicpuMgr->>CollCommAicpuMgr: AcquireAndCreateComm(group)
        Note right of CollCommAicpuMgr: 已存在则复用<br/>不存在则创建CommEntry

        CollCommAicpuMgr->>CollCommAicpu: InitAicpuIndOp
        Note right of CollCommAicpu: READY时幂等跳过<br/>hrtSetWorkModeAicpu(true)<br/>设置localDevice/DeviceType

        CollCommAicpu->>CollCommAicpu: dfx_.Init + SetTaskExpDevMem
        CollCommAicpu->>CollCommAicpu: RegisterProfCallBack
        CollCommAicpu->>CollCommAicpu: InitHDCommunicate(InitDevice)
        CollCommAicpu->>CollCommAicpu: NsRecoveryLite创建并Init
        CollCommAicpu->>CollCommAicpu: CommEngineResAicpuMgr创建
        Note right of CollCommAicpu: commStatus_=READY

        CollCommAicpuMgr->>CollCommAicpuMgr: call_once InitIndopEnv
        Note right of CollCommAicpuMgr: SetTaskExceptionEnable<br/>SetPlfDebugConfigValue<br/>StreamTaskMonitor SetInterval

        CollCommAicpuMgr->>CollCommAicpuMgr: call_once InitBackGroundThread
        CollCommAicpuMgr->>AicpuDaemonService: Register(5个DaemonFunc)
        Note right of AicpuDaemonService: HcclCommTaskExceptionLite<br/>CollCommAicpuDestroyFunc<br/>NsRecoveryFuncLite<br/>CollRtsqPollCompletionDaemon<br/>StreamTaskMonitor
        CollCommAicpuMgr->>背景线程: StartMC2MaintenanceThread
        Note right of 背景线程: 周期调用各DaemonFunc::Call
    else其他设备
        Kernel->>Kernel: AicpuHcclProcess::AicpuIndOpCommInit
        Note right of Kernel: 回退legacy流程
    end
```

#### AICPU侧资源初始化流程（线程）

```mermaid
sequenceDiagram
    participant Host侧
    participant Kernel
    participant KernelAdpt
    participant CollCommAicpuMgr
    participant CollCommAicpu
    participant CommEngineResAicpuMgr

    Host侧->>Kernel: RunAicpuIndOpThreadInit
    Note right of Kernel: 参数经device地址传递:<br/>devAddr = *(uint64_t*)args

    Kernel->>KernelAdpt: InitThreads
    KernelAdpt->>CollCommAicpuMgr: AcquireCommForUse(group)
    Note right of CollCommAicpuMgr: isUsed时10us轮询等待<br/>设置thread_local currentComm_

    alt InitThreads
        KernelAdpt->>CommEngineResAicpuMgr: InitThreads(param)
        Note right of CommEngineResAicpuMgr: 创建AicpuTsThread<br/>按原始序写回deviceHandle<br/>真/桩线程分流<br/>真线程注册CheckExecStatus/<br/>DFX/任务缓存回调
    end

    KernelAdpt->>CollCommAicpuMgr: ReleaseComm(group)
    Note right of CollCommAicpuMgr: isUsed=false<br/>currentComm_=nullptr
```

### 通信域销毁流程

#### Host侧发起销毁流程

```mermaid
sequenceDiagram
    participant hcomm_c_adpt
    participant CollComm
    participant TaskExceptionHost
    participant HcclTeamMgr
    participant CollCommAicpu
    participant CollCommMgr

    hcomm_c_adpt->>CollComm: ~CollComm

    alt fullMode
        CollComm->>TaskExceptionHost: UnRegister(this)
        Note right of CollComm: 先注销TaskException<br/>防止资源销毁后rts回调

        CollComm->>CollComm: HcclBinaryUnLoad
        CollComm->>CollComm: ubMemSymmetricMemory_.reset
        CollComm->>HcclTeamMgr: ClearByCollComm(this)
        Note right of HcclTeamMgr: 兜底释放所有team的syncMem

        CollComm->>CollComm: 清理hcommToSymMap_/symToHcommMap_
        Note right of CollComm: 锁外逐个EraseHcommWindowOwner<br/>+HcommTeamWindowDeregister

        CollComm->>CollCommAicpu: DestroyAicpuComm
        Note right of CollCommAicpu: KFC通道Put<br/>DESTROY_AICPU_COMM命令

        loop 最大等待10秒
            CollCommAicpu-->>CollComm: KfcStatus::DESTROY_AICPU_COMM_DONE
            Note right of CollComm: 每10ms轮询一次<br/>超时返回HCCL_E_TIMEOUT
        end
    else simpleMode
        Note right of CollComm: 仅RankGraph/MyRank<br/>无需析构以下资源
    end

    hcomm_c_adpt->>CollCommMgr: UnregisterCollComm(collComm)
    Note right of CollCommMgr: erase + taskAbortHandler UnRegister<br/>+ ClusterMonitor UnRegister<br/>+ OrderLaunch UnRegister
```

#### AICPU侧销毁命令处理流程

```mermaid
sequenceDiagram
    participant 背景线程
    participant DestroyFunc
    participant CollCommAicpuMgr
    participant CollCommAicpu
    participant StreamTaskMonitor

    背景线程->>DestroyFunc: Call

    alt stopCall_为true
        Note right of DestroyFunc: 跳过,防止刷屏
    else stopCall_为false
        DestroyFunc->>DestroyFunc: Process
        Note right of DestroyFunc: 持commMapMutex_共享锁

        loop遍历所有通信域
            DestroyFunc->>CollCommAicpu: BackGroundGetCmd
            alt cmd==DESTROY_AICPU_COMM
                DestroyFunc->>CollCommAicpu: BackGroundSetStatus(DESTROY_AICPU_COMM_DONE)
                DestroyFunc->>StreamTaskMonitor: OnCommDestroy(aicpuComm)
                Note right of StreamTaskMonitor: 清理流监控数据<br/>防止map无限增长
                DestroyFunc->>DestroyFunc: EraseTaskExpDevMem(identifier)
                Note right of DestroyFunc: 清理dpu taskexception共享内存
                DestroyFunc->>DestroyFunc: destroyComm.push_back(identifier)
            end
        end

        DestroyFunc->>CollCommAicpuMgr: DestroyComm(group)
        Note right of CollCommAicpuMgr: isUsed或legacy busy时<br/>返回HCCL_E_AGAIN稍后重试<br/>否则erase销毁

        alt Process失败
            DestroyFunc->>DestroyFunc: stopCall_=true
        end
    end
```

### N秒快恢流程

```mermaid
sequenceDiagram
    participant Host侧
    participant CollComm
    participant MyRank
    participant Kernel
    participant CollCommAicpu
    participant base_comm

    Note over Host侧,base_comm: Suspend阶段
    Host侧->>CollComm: Suspend
    Note right of CollComm: commStatus_=SUSPENDING<br/>幂等保护
    CollComm->>MyRank: StopLaunch

    Note over Host侧,base_comm: Clean阶段
    Host侧->>CollComm: Clean
    Note right of CollComm: 需SUSPENDING状态<br/>isCleaned_防重复清理
    CollComm->>MyRank: Clean

    Note over Host侧,base_comm: Resume阶段
    Host侧->>CollComm: Resume
    CollComm->>MyRank: Resume
    CollComm->>CollComm: ResetCommLocalNotifies
    Note right of CollComm: commStatus_=READY<br/>isCleaned_=false

    Host侧->>Kernel: RunAicpuIndOpChannelUpdateV2
    Kernel->>CollCommAicpu: Resume(commParam)
    CollCommAicpu->>base_comm: transport->Resume(transpUniqueId)
    Note right of CollCommAicpu: Resume()内调文件级static ResumeChannels<br/>仅UB类型实现恢复

    CollCommAicpu->>CollCommAicpu: nsRecoveryLite SetNeedClean(false)
    CollCommAicpu->>CollCommAicpu: 遍历真线程Rtsq Reset(true)
    Note right of CollCommAicpu: 重置sq tail/head<br/>仅真线程,桩线程不在threads_
    CollCommAicpu->>CollCommAicpu: SetErrorReported(false)<br/>commStatus_=READY
```

### 对称内存窗口管理流程

#### 窗口注册流程

```mermaid
sequenceDiagram
    participant 使用方
    participant CollComm
    participant SymmetricMemory
    participant UbMemSymmetricMemory
    participant HcclTeamMgr
    participant base_comm

    使用方->>CollComm: RegisterWindow(comm, ptr, size, winHandle)

    CollComm->>SymmetricMemory: RegisterUrmaSymmetricMem(ptr, size)
    SymmetricMemory-->>CollComm: devLegacySymWin
    CollComm->>base_comm: HcommTeamWindowRegister(devLegacySymWin)
    base_comm-->>CollComm: devWin(HcclCommSymWindow)
    CollComm->>CollComm: RegisterHcommWindowMapping(devWin, devLegacySymWin)
    Note right of CollComm: 维护双向索引<br/>hcommToSymMap_/symToHcommMap_
    CollComm->>base_comm: HcommTeamWindowSetSelfInfo(devWin, ptr, size)

    CollComm->>HcclTeamMgr: GetLinkedSubTeams(this)
    alt存在已建链Team
        CollComm->>CollComm: RegisterPendingSymmetricMemHandles
        Note right of CollComm: 延迟执行的CommRegMem<br/>登记memTag→memHandle索引
        CollComm->>base_comm: ReExchangeChannelsForTeam
        Note right of base_comm: 携带新window的memHandle<br/>重新执行通道交换并<br/>回填远端内存信息
    else无已建链Team(常规时序)
        Note right of CollComm: 空操作<br/>window先于Team建链
    end

    CollComm->>CollComm: ReExchangeSymMemForEstablishedChannels
    Note right of CollComm: 对称内存窗口交换：<br/>利用通信域已建URMA通道<br/>完成交换并回填窗口远端地址表

    alt存在UB Memory(有LSA Team)
        CollComm->>UbMemSymmetricMemory: RegisterWindow(ptr, size, devWin, comm)
        Note right of UbMemSymmetricMemory: UB与URMA共用<br/>同一个HcommWindow
    else fullMode无UB Memory
        CollComm->>CollComm: RecordHcommWindowOwner(devWin, comm)
        Note right of CollComm: 全局索引,供解注册<br/>时定位CollComm
    end

    CollComm-->>使用方: winHandle
```

#### 窗口注销与远端内存回填流程

```mermaid
sequenceDiagram
    participant 使用方
    participant CollComm
    participant SymmetricMemory
    participant UbMemSymmetricMemory
    participant HcclTeamMgr
    participant base_comm

    使用方->>CollComm: DeregisterWindow(winHandle)
    CollComm->>CollComm: FindLegacySymmetricWindow(winHandle)

    CollComm->>UbMemSymmetricMemory: DeregisterWindow
    Note right of UbMemSymmetricMemory: UB侧先注销,失败不推进<br/>避免悬空引用

    CollComm->>CollComm: 清理tagToHcommMap_对应条目
    CollComm->>SymmetricMemory: DeregisterUrmaSymmetricMem
    CollComm->>CollComm: 清理registeredSymMemHandleMap_<br/>+UnregisterSymmetricMemoryResource
    Note right of CollComm: CommUnregMem+UnregMemByTag

    CollComm->>CollComm: UnregisterHcommWindowMapping
    CollComm->>base_comm: HcommTeamWindowDeregister
    Note right of CollComm: 各步失败记录firstError<br/>继续清理保证索引不残留

    Note over 使用方,base_comm: 建链回填阶段(通道交换后)

    使用方->>CollComm: UpdateSymmetricRemoteMem(remoteRank, remoteMems, memTags)
    CollComm->>SymmetricMemory: UpdateRemoteMem
    CollComm->>HcclTeamMgr: GetWorldTeamSizesPerNetLayer/GetRankLayerSlots
    Note right of CollComm: 计算各层worldTeam槽位:<br/>slot = sum(sizes[0..L-1]) + 层内槽位
    CollComm->>base_comm: HcommTeamWindowSetSelfInfo(登记本端槽位)
    CollComm->>base_comm: HcommTeamUpdateWindowRemoteMemByRank
    Note right of base_comm: 回填HcommWindow<br/>netWin.baseRemoteMemAddr偏移表
```

### Group P2P 任务调度流程

```mermaid
sequenceDiagram
    participant HCCL
    participant GroupScheduleMgr
    participant RankGraph
    participant thread_local

    HCCL->>GroupScheduleMgr: AppendGroupP2pTask(comm, task, p2pDesc)

    alt nTasksP2p_==-1(首次)
        GroupScheduleMgr->>RankGraph: HcclRankGraphGetInstSizeListByLayer(layer=0)
        Note right of GroupScheduleMgr: 获取各server的rank数<br/>构建serverToRankSize_/<br/>serverToRankList_

        GroupScheduleMgr->>GroupScheduleMgr: HcclP2pSchedulerGenerate
        Note right of GroupScheduleMgr: GetCurLocalRank→CalculateGroupSize<br/>groupSize=各server rank数的GCD<br/>（单server时=rankSize）→按group分组<br/>GenerateP2pSchedule生成<br/>rankSize轮收发对(send,recv)<br/>round数必须等于rankSize
        GroupScheduleMgr->>GroupScheduleMgr: peers_.resize(rankSize)
    end

    alt cmdType==HCCL_CMD_SEND
        GroupScheduleMgr->>GroupScheduleMgr: peers_[remoteRank].sendQue入队
    else HCCL_CMD_RECV
        GroupScheduleMgr->>GroupScheduleMgr: peers_[remoteRank].recvQue入队
    end

    GroupScheduleMgr->>thread_local: hcclP2pTaskNums++<br/>hcclGroupCommListV2登记comm

    HCCL->>GroupScheduleMgr: GetP2pTaskSchedule(sortedSendQue, sortedRecvQue)
    loop直到nTasksP2p_==0(最多maxEpochNum轮)
        loop遍历p2pSchedule_各round
            GroupScheduleMgr->>GroupScheduleMgr: 弹出sendRank的sendQue队头→sortedSendQue
            GroupScheduleMgr->>GroupScheduleMgr: 弹出recvRank的recvQue队头→sortedRecvQue
        end
    end
    Note right of GroupScheduleMgr: epoch超过maxEpochNum<br/>返回HCCL_E_INTERNAL
```

---

## 接口描述（类图）

```mermaid
classDiagram
    class CollComm {
        -void* comm_
        -uint32_t rankId_
        -string commId_
        -shared_ptr~HDCommunicate~ opRetryControlTransferH2D_
        -shared_ptr~HDCommunicate~ opRetryStatusTransferD2H_
        -HcclCommStatus commStatus_
        -CollCommInitMode initMode_
        -RankGraph* rankgraph_
        -unique_ptr~CommEngineResMgr~ commEngineResMgr_
        -unique_ptr~ContextManager~ contextMgr_
        -unique_ptr~CommMemMgr~ commMemMgr_
        -unique_ptr~ChannelManager~ channelMgr_
        -shared_ptr~MyRank~ myRank_
        -unique_ptr~HcclCommDfx~ hcclCommDfx_
        -unique_ptr~SymmetricMemory~ symmetricMemory_
        -unique_ptr~UbMemSymmetricMemory~ ubMemSymmetricMemory_
        -unordered_map~string,HcclMemHandle~ registeredSymMemHandleMap_
        -unordered_map~void*,void*~ hcommToSymMap_
        -unordered_map~void*,void*~ symToHcommMap_
        -unordered_map~string,void*~ tagToHcommMap_
        +Init(rankGraph, binHandle, cclBuffer, opExpansionMode) HcclResult
        +GetRankGraph() RankGraph*
        +GetMyRank() MyRank*
        +GetMyRankId() uint32_t
        +GetRankSize() uint32_t
        +IsFullMode() bool
        +GetHcclCommDfx() HcclCommDfx*
        +GetHDCommunicate(HDCommunicateParams&, HDCommunicateParams&) HcclResult
        +GetHDCommunicateForOpRetry(HDCommunicateParams&, HDCommunicateParams&) HcclResult
        +GetAicpuTaskException() ErrorMessageReport
        +GetCommStatus() HcclCommStatus
        +Suspend() HcclResult
        +Clean() HcclResult
        +Resume() HcclResult
        +RegisterWindow(comm, ptr, size, winHandle*) HcclResult
        +DeregisterWindow(winHandle) HcclResult
        +GetCommSymWin(ptr, size, winHandle*, offset*) HcclResult
        +RegisterPendingSymmetricMemHandles() HcclResult
        +GetAllRegisteredSymMemHandles(memHandles&) HcclResult
        +GetRemoteMissingSymMemHandles(remoteMemTags, memHandles&) HcclResult
        +UpdateSymmetricRemoteMem(remoteRank, remoteMems, memTags) HcclResult
        +GetHcclBinHandle(binHcclHandle&, soName) HcclResult
        +shared_ptr~GroupScheduleMgr~ groupScheduleMgr
        +UpdateOpRetryThreadRes(newThreads&) HcclResult
        +UpdateOpRetryChannelRes(newDeviceChannelHandleList, newHostChannelHandleList, channelNum) HcclResult
        +SetChannelStatus(hostChannelHandles, statusStop) HcclResult
        +GetCommRetryEnable() bool
        +GetRetryHoldTime() u32
        +GetRetryIntervalTime() u32
        +CheckSetRetryStateToWaitResume() HcclResult
        +CheckExitWaitResumeState() HcclResult
        -InitFullMode(...) HcclResult
        -InitSimpleMode(...) HcclResult
        -InitWorldTeams() HcclResult
        -InitSymmetricMemory() HcclResult
        -InitHDCommunicate() HcclResult
        -InitTaskExceptionHandler() HcclResult
        -InitThreadTaskDfxReporter() HcclResult
        -DestroyAicpuComm() HcclResult
        -ReExchangeWindowsForBoundTeams() HcclResult
        -ReExchangeSymMemForEstablishedChannels() HcclResult
    }

    class CollCommMgr {
        -unordered_map~string,CollComm*~ allCollComms_
        -array~ClusterMonitor,65~ clusterMonitor_
        -array~string,65~ ccuMsCommIds_
        -array~OrderLaunchThreadMgr,65~ orderLaunchThreadMgrs_
        -HcclTaskAbortHandler taskAbortHandler_
        -CollCommConfigMgr configMgr_
        -array~HcclOpInfoCtx,66~ opHcomInfos_
        -array~bool,66~ baseCommInited_
        +GetInstance() CollCommMgr&$
        +RegisterCollComm(CollComm*) void
        +UnregisterCollComm(CollComm*) void
        +GetAllCollComms() unordered_map&
        +GetClusterMonitor(deviceLogicId) ClusterMonitor&
        +TryReserveCcuMsComm(deviceLogicId, commId, reserved&) HcclResult
        +ReleaseCcuMsComm(deviceLogicId, commId) void
        +GetOrderLaunchThreadMgr(deviceLogicId) OrderLaunchThreadMgr&
        +GetTaskAbortHandler() HcclTaskAbortHandler&
        +InitBaseCommRes(devLogicId) void
        +InitConfigMgr() HcclResult
        +LegacyGetOpHcomInfo(devId) HcclOpInfoCtx&
        +LegacyGetHcclExistDeviceOpInfoCtx(devId) HcclOpInfoCtx&
        +LegacyGetHcclOpInfoCtx() HcclOpInfoCtx&
    }

    class IndependentOp {
        -int32_t commEngine_
        -u32 threadNum_
        -u32 notifyNumPerThread_
        -u64 cclBufferSize_
        -string commId_
        -aclrtBinHandle binHandle_
        -CommMemMgr commMemMgr_
        -CommEngineResMgr engineResMgr_
        -ContextManager contextMgr_
        -ChannelManager channelMgr_
        -atomic~bool~ isAicpuCommInit_
        -CommAicpuParam commAicpuParam_
        +SetIndependentOpConfig(...) HcclResult
        +SetChannelCallbacks(callbacks) HcclResult
        +GetAicpuCommState() bool
        +SetAicpuCommState(bool) void
        +KernelLaunchAicpuCommInit() HcclResult
    }

    class GroupScheduleMgr {
        -uint32_t userRank_
        -uint32_t serverNum_
        -map~uint32_t,uint32_t~ serverToRankSize_
        -map~uint32_t,vector~uint32_t~~ serverToRankList_
        -uint32_t rankSize_
        -uint32_t groupSize_
        -uint32_t nGroups_
        -int32_t nTasksP2p_
        -aclrtStream usrStream_
        -vector~HcclP2pPair~ p2pSchedule_
        -vector~HcclP2pSendRecvQueue~ peers_
        +GetUsrStream(usrStream&) HcclResult
        +SetUsrStream(usrStream) HcclResult
        +AppendGroupP2pTask(comm, task, p2pDesc) HcclResult
        +GetP2pTaskSchedule(sortedSendQue&, sortedRecvQue&) HcclResult
        -InitGroupPlanner(comm) HcclResult
        -CalculateGroupSize() HcclResult
        -GenerateP2pSchedule(...) uint32_t
        -HcclP2pSchedulerGenerate() HcclResult
        -GetCurLocalRank(localRank&) HcclResult
    }

    class CollCommAicpu {
        -u32 devId_
        -shared_ptr~HDCommunicate~ kfcControlTransferH2D_
        -shared_ptr~HDCommunicate~ kfcStatusTransferD2H_
        -string identifier_
        -string udi_
        -HcclCommStatus commStatus_
        -HcclTopoInfo topoInfo_
        -bool isErrorReported_
        -HcclCommDfxLite dfx_
        -unique_ptr~CommEngineResAicpuMgr~ commEngineResMgr_
        -vector~ChannelHandle~ channelHandleList_
        -pair~shared_ptr~HcclCommAicpu~,atomic_bool~ legacy910CollComm_
        -NsRecoveryLitePtr nsRecoveryLitePtr_
        +InitAicpuIndOp(commAicpuParam) HcclResult
        +GetCommEngineResMgr() CommEngineResAicpuMgr*
        +RecordChannels(handleList, num) HcclResult
        +IsErrorReported() bool
        +SetErrorReported(bool) void
        +SendErrorMessageReportToHost(errMsgInfo) HcclResult
        +BackGroundGetCmd(cmd) HcclResult
        +BackGroundSetStatus(state) HcclResult
        +Clean() HcclResult
        +Resume(commParam) HcclResult
        +CheckIndOpExecStatus(timeout) HcclResult
        +InitDfxOpInfo(aicpuDfxInfo) HcclResult
        +ProfilingReportDeviceOp() HcclResult
        +UpdateTask() HcclResult
        +GetLegacy910CollComm() HcclCommAicpu*
        +IsLegacy910CollCommBusy() bool
    }

    class CollCommAicpuMgr {
        -shared_mutex commMapMutex_
        -unordered_map~string,CommEntry~ commMap_
        -thread_local CollCommAicpu* currentComm_$
        +GetInstance() CollCommAicpuMgr&$
        +InitComm(commAicpuParam) HcclResult
        +AcquireCommForUse(group) CollCommAicpu*
        +AcquireAndCreateComm(group, outComm) HcclResult
        +ReleaseComm(group) void
        +GetCurrentComm(group) CollCommAicpu*
        +FindCommByGroup(group) CollCommAicpu*
        +DestroyComm(group) HcclResult
        +GetAllComms(aicpuCommInfo) HcclResult
        +GetMutex() shared_mutex&
        +InitIndopEnv(commAicpuParam) void
        +InitBackGroundThread(devId) void
    }

    class CommEngineResAicpuMgr {
        -unique_ptr~ThreadAicpuMgr~ threadMgr_
        +InitThreads(param) HcclResult
        +GetAllThread() vector~ThreadHandle~&
        +GetThreadMutex() shared_mutex&
    }

    class ThreadAicpuMgr {
        -shared_mutex threadMutex_
        -vector~ThreadSPtr~ threads_
        -vector~ThreadSPtr~ cpuExportThread_
        -HcclCommDfxLite& dfx_
        +InitThreads(param) HcclResult
        +GetAllThread() vector~ThreadHandle~&
        +GetThreadMutex() shared_mutex&
        -RegisterThreadAddDfxTaskInfo(thread) HcclResult
        -HcommThreadRegisterCacheCallback(thread) HcommResult
    }

    class CollCommAicpuDestroyFunc {
        -bool stopCall_
        +GetInstance() CollCommAicpuDestroyFunc&$
        +Call() void
        -Process() HcclResult
    }

    class HcclAicpuHdcHandler {
        -shared_ptr~HDCommunicate~ h2dTransfer_
        -shared_ptr~HDCommunicate~ d2hTransfer_
        -KfcCommand lastCmd_
        +GetKfcCommand(cmd) HcclResult
        +SetKfcExecStatus(state, errorCode) void
    }

    CollCommMgr "1" o-- "N" CollComm : allCollComms_
    CollComm "1" --> "1" GroupScheduleMgr : groupScheduleMgr
    CollCommAicpuMgr "1" o-- "N" CollCommAicpu : commMap_
    CollCommAicpu "1" *-- "1" CommEngineResAicpuMgr : commEngineResMgr_
    CollCommAicpu ..> base_comm : 校验在册transport并调用Clean/Resume
    CommEngineResAicpuMgr "1" *-- "1" ThreadAicpuMgr : threadMgr_
    CollComm ..> base_comm : HcommTeam*/HcommChannel*
    CollCommAicpu ..> taskException模块 : SendErrorMessageReportToHost
    CollCommAicpuMgr ..> AicpuDaemonService : InitBackGroundThread注册
```

---

## 接口描述

### CollComm

| 接口 | 类型 | 参数 | 返回值 | 功能说明 |
|------|------|------|--------|----------|
| `Init(void*, aclrtBinHandle, HcclMem, uint32_t)` | 公有 | [in] rankGraph, [in] binHandle, [in] cclBuffer, [in] opExpansionMode | `HcclResult` | 初始化通信域：先调InitConfigMgr，fullMode走InitFullMode，simpleMode走InitSimpleMode |
| `GetCommConfig()` | 公有内联 | 无 | `CommConfig&` | 获取通信域配置 |
| `GetRankGraph()` | 公有内联 | 无 | `RankGraph*` | 获取RankGraph指针 |
| `GetCommEngineResMgr()` | 公有内联 | 无 | `CommEngineResMgr*` | 获取通信引擎资源管理器 |
| `GetContextManager()` | 公有内联 | 无 | `ContextManager*` | 获取上下文管理器 |
| `GetCommMemMgr()` | 公有内联 | 无 | `CommMemMgr*` | 获取通信内存管理器 |
| `GetChannelManager()` | 公有内联 | 无 | `ChannelManager*` | 获取通道管理器 |
| `GetCommunicatorV2()` | 公有 | 无 | `void*` | 获取HcclCommunicator指针（comm_） |
| `GetMyRank()` | 公有 | 无 | `MyRank*` | 获MyRank对象 |
| `GetMyRankId()` | 公有 | 无 | `uint32_t` | 获取本rank ID |
| `GetRankSize()` | 公有内联 | 无 | `uint32_t` | 获取rank数量，rankgraph_为空或查询失败返回0 |
| `GetDeviceLogicId()` | 公有内联 | 无 | `s32` | 获取设备逻辑ID |
| `IsFullMode()` | 公有 | 无 | `bool` | 是否全功能模式，供外部owner在注册/注销前判断是否需要管理 |
| `GetHcclCommDfx()` | 公有 | 无 | `HcclCommDfx*` | 获取DFX对象 |
| `GetDfxCallback()` | 公有 | 无 | `std::function` | 获取DFX任务回调，hcclCommDfx_为空时返回nullptr |
| `GetCommId()` | 公有 | 无 | `const std::string&` | 获取通信域ID（commName） |
| `GetHDCommunicate(HDCommunicateParams&, HDCommunicateParams&)` | 公有 | [out] kfcControlTransferH2DParams, [out] kfcStatusTransferD2HParams | `HcclResult` | 获取KFC的一对H2D/D2H通道初始化参数，供AICPU侧InitDevice使用；任一通道为空时返回HCCL_E_PTR |
| `GetHDCommunicateForOpRetry(HDCommunicateParams&, HDCommunicateParams&)` | 公有 | [out] opRetryControlTransferH2DParams, [out] opRetryStatusTransferD2HParams | `HcclResult` | 获取算子重执行的一对H2D/D2H通道初始化参数，供AICPU侧InitDevice使用；任一通道为空时返回HCCL_E_PTR |
| `GetAicpuTaskException()` | 公有 | 无 | `Hccl::ErrorMessageReport` | 从KFC D2H通道尾部（偏移sizeof(KfcStatus)+sizeof(KfcErrType)）读取AICPU上报的异常错误信息 |
| `GetParentRankId(u32&)` | 公有 | [out] parentRankId | `HcclResult` | 从HcclCommunicator获取父通信域中的rank ID |
| `UpdateIndex()` | 公有 | 无 | `uint32_t` | 递增并返回内部计数index_ |
| `GetCommStatus()` | 公有 | 无 | `HcclCommStatus` | 加commMutex_锁获取通信域状态 |
| `Suspend()` | 公有 | 无 | `HcclResult` | 挂起通信域：状态置SUSPENDING（幂等），调用myRank_->StopLaunch |
| `Clean()` | 公有 | 无 | `HcclResult` | 清理通信域：需处于SUSPENDING状态且未清理过（isCleaned_），先清理Host侧（myRank_->Clean） |
| `Resume()` | 公有 | 无 | `HcclResult` | 恢复通信域：myRank_->Resume + ResetCommLocalNotifies，状态置READY、isCleaned_=false |
| `RegisterWindow(HcclComm, void*, size_t, HcclCommSymWindow*)` | 公有 | [in] comm, [in] ptr, [in] size, [out] winHandle | `HcclResult` | 注册对称内存窗口：URMA注册→HcommTeamWindowRegister→建立双向映射→Team维度补交换→通信域维度补交换→UB Memory注册或记录全局owner |
| `DeregisterWindow(HcclCommSymWindow)` | 公有 | [in] winHandle | `HcclResult` | 注销对称内存窗口：UB侧先注销，再依次清理URMA内存、本地索引、映射与HcommWindow；各步失败记录firstError继续清理 |
| `GetCommSymWin(void*, size_t, HcclCommSymWindow*, size_t*)` | 公有 | [in] ptr, [in] size, [out] winHandle, [out] offset | `HcclResult` | 按地址查询所属对称窗口：FindUrmaSymmetricWindow后经symToHcommMap_反查；未命中返回空句柄（回退普通内存路径） |
| `RegisterPendingSymmetricMemHandles()` | 公有 | 无 | `HcclResult` | 补注册pending窗口的内存：GetPendingRegisterInfos→CommRegMem→登记registeredSymMemHandleMap_与tagToHcommMap_ |
| `GetAllRegisteredSymMemHandles(std::vector<HcclMemHandle>&)` | 公有 | [out] memHandles | `HcclResult` | 获取本地全部已完成注册的对称内存句柄（共享锁） |
| `GetRemoteMissingSymMemHandles(remoteMemTags, memHandles&)` | 公有 | [in] remoteMemTags, [out] memHandles | `HcclResult` | 返回目标通道远端尚未拥有的本地句柄（差集） |
| `UpdateSymmetricRemoteMem(remoteRank, remoteMems, memTags)` | 公有 | [in] remoteRank, [in] remoteMems, [in] memTags | `HcclResult` | 回填远端内存：symmetricMemory_->UpdateRemoteMem + UpdateHcommWindowRemoteMem（层槽位计算与HcommWindow回填） |
| `GetHcclBinHandle(aclrtBinHandle&, const std::string& soName)` | 公有 | [out] binHcclHandle, [in] soName | `HcclResult` | 按soName推导json文件名（去 `.so` 后缀加 `.json` 后缀）懒加载二进制（CPU_KERNEL_MODE），binHcclmutex_保护；soName为空返回HCCL_E_PARA |
| `groupScheduleMgr` | 公有成员 | 无 | `shared_ptr<GroupScheduleMgr>` | Group P2P调度管理器（for group） |
| `UpdateOpRetryThreadRes(std::vector<std::shared_ptr<Thread>>&)` | 公有 | [in] newThreads | `HcclResult` | 重执行使能时，将新增线程追加到共享线程资源列表；未使能时不操作 |
| `UpdateOpRetryChannelRes(ChannelHandle*, ChannelHandle*, uint32_t)` | 公有 | [in] newDeviceChannelHandleList, [in] newHostChannelHandleList, [in] channelNum | `HcclResult` | 重执行使能时，分别追加新增device/host通道句柄，供后续恢复使用；未使能时不操作 |
| `SetChannelStatus(const std::vector<ChannelHandle>&, bool)` | 公有 | [in] hostChannelHandles, [in] statusStop | `HcclResult` | Stop/Resume Transport阶段操作host通道：statusStop=true 调用ChannelClean，false调用ChannelResume；空列表直接成功返回 |
| `GetCommRetryEnable() const` | 公有内联 | 无 | `bool` | 获取当前通信域的重执行使能结果 |
| `GetRetryHoldTime() const` | 公有内联 | 无 | `u32` | 获取首次重执行的等待时间，单位为毫秒 |
| `GetRetryIntervalTime() const` | 公有内联 | 无 | `u32` | 获取后续重执行的间隔时间，单位为毫秒 |
| `CheckSetRetryStateToWaitResume()` | 公有 | 无 | `HcclResult` | N秒快恢挂起阶段，重执行使能且管理器存在时，按root角色调用SetRetryStateToWaitResume，使host server/agent状态机进入WaitResume |
| `CheckExitWaitResumeState()` | 公有 | 无 | `HcclResult` | N秒快恢恢复阶段，重执行使能且管理器存在时，按root角色调用ExitWaitResumeState，退出 WaitResume并等待host server/agent恢复运行 |

`GetHDCommunicate`和`GetHDCommunicateForOpRetry`的出参均为`HDCommunicateParams`，分别用于建立KFC与算子重执行的共享内存通道。下表说明各通道承载的数据：

| 出参 | 方向 | 通道承载内容 |
|------|------|--------------|
| `kfcControlTransferH2DParams` | Host → AICPU | `Hccl::KfcCommand`，用于快恢及通信域销毁控制 |
| `kfcStatusTransferD2HParams` | AICPU → Host | `Hccl::KfcExecStatus`，用于KFC状态及异常信息上报 |
| `opRetryControlTransferH2DParams` | Host agent → AICPU | `hcomm::OpRetryKfcCommandInfo`：`OpRetryKfcCommand`与`uint64_t channelUrmaResAddr`，后者为恢复通道所需的`HcclChannelUrmaRes`的片上内存地址 |
| `opRetryStatusTransferD2HParams` | AICPU → Host agent | `hcomm::OpRetryKfcExecStatus`，包含状态、错误信息及`KfcRetryInfo`重执行信息 |

#### CollComm私有方法（关键）

| 接口 | 功能说明 |
|------|----------|
| `InitFullMode(...)` | fullMode完整初始化：DlHalFunctionInit→RankGraphV2→GetRankSize→GetRankIpPortMap→GetLocalRankInfo（搬运CommunicatorImpl的 localId/hostPort/netLayer/localPlaneId/rootinfoDetail，EID随rootinfoDetail文本输出）→CommEngineResMgr→ContextMgr→MyRank→hrtGetDevice→hrtGetDevicePhyIdByIndex→PrintCommKeyInfo→InitWorldTeams→InitSymmetricMemory→InitHDCommunicate→HcclCommDfx→InitTaskExceptionHandler→InitThreadTaskDfxReporter→InitKfcAndRegisterCollComm→InitFlushHandle（InitLocalRankInfo为CommunicatorImpl::InitRankGraph内部步骤，在RankGraphV2前已完成） |
| `InitSimpleMode(...)` | simpleMode简化初始化：仅DlHalFunctionInit→RankGraph裸指针→MyRank，不创建下列fullMode资源 |
| `InitWorldTeams()` | 遍历 netLayer，通过 GetPhysicalInstRanksByNetLayer 取得物理成员名单，由 RankGraphV2 批量收集各协议可达成员并调用 CreateUrmaWorldTeams。仅当存在 UB_MEM 候选层时查询驱动版本，驱动支持时在最高候选层预制 LSA worldTeam |
| `CreatePrebuiltWorldTeam(protocol, netLayer, ranks, rankNum, selfMemberId)` | 创建并注册预制worldTeam（不通信、不创建syncMem，barrierCount：UB_MEM=0，其他=1），失败时销毁team |
| `CollectReachableRanksPerProtocol(netLayer, reachableRanksByProtocol)` | 按协议批量收集本Rank在指定netLayer内的可达Rank（图邻接单次遍历，出参自洽预置聚焦协议空桶）；WorldTeam预制链路恒为RankGraphV2，非SUCCESS由调用方按硬失败处理 |
| `InitSymmetricMemory()` | 创建URMA SymmetricMemory；存在LSA Team时创建UbMemSymmetricMemory并Init；未预制LSA Team表示仅使用URMA（正常场景） |
| `InitHDCommunicate()` | 创建KFC与重执行各一对共享内存通道并InitHost：KFC H2D为sizeof(Hccl::KfcCommand)、KFC D2H为sizeof(Hccl::KfcExecStatus)；重执行H2D为sizeof(hcomm::OpRetryKfcCommandInfo)、重执行D2H为sizeof(hcomm::OpRetryKfcExecStatus)。两对通道各自独立，命令/状态定义也相互独立 |
| `InitTaskExceptionHandler()` | 向TaskExceptionHost::GetInstance(deviceLogicId_)注册本通信域（commHandle=this指针） |
| `InitThreadTaskDfxReporter()` | 经 SetDpuDfxReporterCallback 向 ThreadMgr 注入「构造线程级 DFX reporter」的回调：reporter 在申请 DPU 线程时构造并注入 CpuTaskPipe，出口内按当前 DFX 开关判定是否上报 |
| `InitKfcAndRegisterCollComm()` | myRank_->SetKfcControlTransfer挂接KFC通道，commStatus_置READY |
| `DestroyAicpuComm()` | AICPU通信域存在（getAicpuCommState）时经KFC通道发送DESTROY_AICPU_COMM，轮询等待DESTROY_AICPU_COMM_DONE，最大10秒 |
| `PrepareSharedSymmetricWindow(...)` | URMA注册→HcommTeamWindowRegister→RegisterHcommWindowMapping→SetSelfInfo，任一步失败回滚已注册资源 |
| `RegisterHcommWindowMapping / FindLegacySymmetricWindow / UnregisterHcommWindowMapping` | 维护HcommWindow与URMA底层Window的双向索引（hcommToSymMap_/symToHcommMap_，hcommWindowMutex_读写锁） |
| `ReExchangeWindowsForBoundTeams()` | window后注册补交换：对已建链Team重新调CreateChannels，把新window的memHandle带入交换并回填；常规时序（window先于Team）为空操作 |
| `ReExchangeChannelsForTeam(...)` | 单team补交换：组装channelDesc建链（symm memHandle挂desc参与交换），建链后UpdateSymmetricRemoteMem双回填 |
| `ReExchangeSymMemForEstablishedChannels()` | 对称内存窗口交换：利用通信域已建URMA通道，将还未与对端交换的对称内存窗口在既有通道上交换并回填窗口远端地址表。通道按 (remoteRank, protocol, engine, endpoint) 排序保证锁步交换期间多rank间不会环形等待，其中endpoint为无向端点对、按rank归一化为有序对；仅处理READY的URMA通道，按通道远端账计算缺集后调ChannelAppendExchangeMemInfo交换；AICPU引擎通道交换后补launch内核更新device侧地址表 |
| `UpdateHcommWindowRemoteMem(...)` | 按各netLayer worldTeam大小与层槽位（sum(sizes[0..L-1])+层内槽位）计算偏移，HcommTeamWindowSetSelfInfo登记本端槽位（幂等）、HcommTeamUpdateWindowRemoteMemByRank回填远端内存 |
| `RegisterSymmetricMemoryResource / UnregisterSymmetricMemoryResource` | 单条对称内存的CommRegMem（memTag = 前缀+commId+addr+size）与CommUnregMem/UnregMemByTag |
| `HcclBinaryUnLoad()` | 析构时aclrtBinaryUnLoad卸载binHcclHandle_ |

### 全局窗口索引接口（coll_comm.h/.cc）

| 接口 | 参数 | 返回值 | 功能说明 |
|------|------|--------|----------|
| `RecordHcommWindowOwner(winHandle, comm)` | [in] winHandle, [in] comm | `HcclResult` | 记录Ascend 950PR&950DT系列产品fullMode统一HcommWindow所属通信域（全局map，mutex保护），重复注册报错 |
| `GetHcommWindowComm(winHandle, comm&)` | [in] winHandle, [out] comm | `HcclResult` | 查询winHandle所属通信域，未找到返回HCCL_E_NOT_FOUND |
| `EraseHcommWindowOwner(winHandle)` | [in] winHandle | void | 移除全局窗口索引条目 |

### CollCommMgr

| 接口 | 类型 | 参数 | 返回值 | 功能说明 |
|------|------|------|--------|----------|
| `GetInstance()` | 公有静态 | 无 | `CollCommMgr&` | 获取单例；首次调用先构造base_comm单例（HcommResMgrInit）并预热SharedJettyChannelPool，保证析构顺序 |
| `RegisterCollComm(CollComm*)` | 公有 | [in] collComm | void | 注册通信域：allCollComms_[commId]、taskAbortHandler_.Register、按设备注册 OrderLaunch |
| `UnregisterCollComm(CollComm*)` | 公有 | [in] collComm | void | 注销通信域：erase、taskAbortHandler UnRegister、ClusterMonitor UnRegister、OrderLaunch UnRegister |
| `GetAllCollComms()` | 公有 | 无 | `unordered_map&` | 获取全部已注册通信域（commId→CollComm*） |
| `GetClusterMonitor(s32)` | 公有 | [in] deviceLogicId | `ClusterMonitor&` | 获取指定设备的集群监控器，deviceLogicId越界回退 [0] |
| `TryReserveCcuMsComm(s32, const std::string&, bool&)` | 公有 | [in] deviceLogicId, [in] commId, [out] reserved | `HcclResult` | 尝试为CCU CcuBuffer模式独占预留该设备通信域槽位；已被占用时reserved=false |
| `ReleaseCcuMsComm(s32, const std::string&)` | 公有 | [in] deviceLogicId, [in] commId | void | 释放CCU CcuBuffer模式通信域预留（仅owner一致时清空） |
| `GetOrderLaunchThreadMgr(s32)` | 公有 | [in] deviceLogicId | `OrderLaunchThreadMgr&` | 获取指定设备的保序下发线程管理器，越界回退 [0] |
| `GetTaskAbortHandler()` | 公有 | 无 | `HcclTaskAbortHandler&` | 获取任务终止处理器 |
| `InitBaseCommRes(uint32_t)` | 公有 | [in] devId | void | 初始化base_comm资源（HcommResMgrInit） |
| `InitConfigMgr()` | 公有 | 无 | `HcclResult` | 初始化CollCommConfigMgr |
| `GetConfigMgr()` | 公有内联 | 无 | `const CollCommConfigMgr&` | 获取CollCommConfigMgr配置管理器（HostMultiQpConfig等配置经此读取） |
| `LegacyGetOpHcomInfo(uint32_t)` | 公有 | [in] devId | `HcclOpInfoCtx&` | legacy接口：获取指定设备的算子通信域信息，首次访问时懒初始化base_comm资源 |
| `LegacyGetHcclExistDeviceOpInfoCtx(s32)` | 公有 | [in] devId | `HcclOpInfoCtx&` | legacy接口：设的ctx未被占用且backup槽位已被占用时回退backup槽位（MAX_MODULE_DEVICE_NUM），否则标记isUsed=true并返回当前devId的ctx |
| `LegacyGetHcclOpInfoCtx()` | 公有 | 无 | `HcclOpInfoCtx&` | legacy接口：未设置设备时遍历选择已占用ctx或backup槽位 |

### IndependentOp

| 接口 | 类型 | 参数 | 返回值 | 功能说明 |
|------|------|------|--------|----------|
| `SetIndependentOpConfig(...)` | 公有 | [in] commConfig, [in] rankTable, [in] topoAttr, [in] binHandle, [in/out] kfc参数, [in] bufferManager | `HcclResult` | 初始化资源管理器：注册AICPU状态回调、engineResMgr_/channelMgr_ Init、组装commAicpuParam_、设置QoS |
| `SetChannelCallbacks(const ChannelManagerCallbacks&)` | 公有 | [in] channelCallbacks | `HcclResult` | 设置通道回调 |
| `GetThreadNum() / GetNotifyNumPerThread()` | 公有 | 无 | `u32` | 获取配置的线程数/每线程notify数 |
| `GetAicpuCommState() / SetAicpuCommState(bool)` | 公有 | 无 / [in] aicpuCommState | `bool` / void | 获取/设置AICPU通信域初始化状态（atomic，acquire/release序） |
| `GetCommMemMgr() / GetCommEngineResMgr() / GetContextManager() / GetChannelManager()` | 公有内联 | 无 | 引用 | 获取各资源管理器 |
| `KernelLaunchAicpuCommInit()` | 公有 | 无 | `HcclResult` | 创建局部流（aicpuStreamMode=1），下发 `RunAicpuCommInit` kernel完成AICPU侧通信域公共初始化，同步后上报kernel耗时（HcommProfilingReportKernel） |

### ContextManager（independent_op_context_manager.h/.cc）

| 接口 | 类型 | 参数 | 返回值 | 功能说明 |
|------|------|------|--------|----------|
| `CreateCommEngineCtx(const std::string&, CommEngine, uint64_t, void**)` | 公有 | [in] tag, [in] engine, [in] size, [out] ctx | `HcclResult` | 按 tag+engine 创建上下文：CPU/CPU_TS/CCU 用 malloc，AICPU/AICPU_TS/AIV 用 hrtMalloc；同 key 重复创建返回 `HCCL_E_PARA`；全程持 `mutex_` |
| `GetCommEngineCtx(const std::string&, CommEngine, void**, uint64_t*)` | 公有 | [in] tag, [in] engine, [out] ctx, [out] size | `HcclResult` | 查询上下文地址与长度（`mutex_` 内委托 `GetCommEngineCtxNoLock`）；未命中返回 `HCCL_E_PARA` |
| `CopyCommEngineCtx(const std::string&, CommEngine, const void*, uint64_t, uint64_t)` | 公有 | [in] tag, [in] engine, [in] srcCtx, [in] size, [in] dstCtxOffset | `HcclResult` | 将 srcCtx 拷入目标 ctx 的 `[dstCtxOffset, dstCtxOffset+size)`：持 `mutex_` 完成查表、校验与拷贝；先比偏移再比剩余空间（防 `dstCtxOffset + size` 回绕），越界返回 `HCCL_E_PARA` 且不写入；拷贝复用 `HcommEngineCtxCopy` |
| `DestroyCommEngineCtx(const std::string&, CommEngine)` | 公有 | [in] tag, [in] engine | `HcclResult` | 释放并移除 ctx（`mutex_` 保护），与 `CopyCommEngineCtx` 互斥 |
| `GetCommEngineCtxNoLock(...)` | 私有 | 同 `GetCommEngineCtx` | `HcclResult` | 无锁查表实现，仅供已持 `mutex_` 的成员调用 |

### GroupScheduleMgr 及全局 P2P 接口

| 接口 | 类型 | 参数 | 返回值 | 功能说明 |
|------|------|------|--------|----------|
| `GetUsrStream(aclrtStream&)` | 公有 | [out] usrStream | `HcclResult` | 获取用户流（未设置时报错） |
| `SetUsrStream(const aclrtStream&)` | 公有 | [in] usrStream | `HcclResult` | 设置用户流 |
| `AppendGroupP2pTask(HcclComm, const HcclP2pTask&, const HcclOpP2pDesc&)` | 公有 | [in] comm, [in] task, [in] p2pDesc | `HcclResult` | 追加P2P任务：首次调用时初始化planner并生成调度表；按SEND/RECV入peers_队列；维护thread_local计数与comm列表 |
| `GetP2pTaskSchedule(std::vector<HcclP2pTask>&, std::vector<HcclP2pTask>&)` | 公有 | [out] sortedSendQue, [out] sortedRecvQue | `HcclResult` | 按调度表轮次排序任务：逐round弹出各peer队头，直到任务清空；epoch超过任务总数时报错 |
| `ClearHcclGroupCommList()` | 全局 | 无 | void | 清空thread_local的group comm列表 |
| `GetHcclGroupCommList()` | 全局 | 无 | `std::vector<HcclComm>&` | 获取thread_local的group comm列表 |
| `GetHcclP2pTaskNums() / SetHcclP2pTaskNums(int32_t)` | 全局 | 无 / [in] targetP2pTaskNums | `int32_t` / void | 获取/设置thread_local的P2P任务计数 |

### CollCommAicpu

| 接口 | 类型 | 参数 | 返回值 | 功能说明 |
|------|------|------|--------|----------|
| `InitAicpuIndOp(CommAicpuParam*)` | 公有 | [in] commAicpuParam | `HcclResult` | AICPU通信域初始化（READY时幂等跳过）：设置工作模式/设备→dfx Init→ProfCallBack→KFC InitDevice→NsRecoveryLite→资源mgr创建→READY |
| `GetCommEngineResMgr()` | 公有内联 | 无 | `CommEngineResAicpuMgr*` | 获取通信引擎资源管理器（线程） |
| `GetLegacy910CollComm() / SetLegacy910CollComm(shared_ptr)` | 公有 | 无 / [in] comm | `HcclCommAicpu*` / void | 910B legacy通信域wrapper（shared_ptr共享所有权） |
| `IsLegacy910CollCommBusy() / SetLegacy910CollCommBusy(bool)` | 公有 | 无 / [in] busy | `bool` / void | legacy通信域使用中标记（atomic_bool） |
| `GetTopoInfo() / GetIdentifier() / GetUdi()` | 公有 | 无 | 引用 | 获取拓扑信息/通信域标识/UDI |
| `IsErrorReported() / SetErrorReported(bool)` | 公有 | 无 / [in] isErrorReported | `bool` / void | taskException已上报标记（防重复上报） |
| `SendErrorMessageReportToHost(ErrorMessageReport&)` | 公有 | [in] errMsgInfo | `HcclResult` | 将ErrorMessageReport写入KFC D2H通道尾部上报Host |
| `RegisterProfCallBack()` | 公有 | 无 | `HcclResult` | 注册profiling回调（DfxRegisterProfCallBack） |
| `GetHcclCommDfxLite()` | 公有内联 | 无 | `HcclCommDfxLite*` | 获取AICPU侧DFX对象 |
| `GetDevId()` | 公有内联 | 无 | `u32` | 获取AICPU侧设备ID（devId_） |
| `BackGroundGetCmd(KfcCommand&)` | 公有 | [out] cmd | `HcclResult` | 背景线程从KFC H2D通道读取命令 |
| `BackGroundSetStatus(KfcStatus)` | 公有 | [in] state | `HcclResult` | 背景线程向KFC D2H通道写状态 |
| `GetCommmStatus() / SetCommmStatus(HcclCommStatus)` | 公有 | 无 / [in] status | `HcclCommStatus` / void | 获取/设置通信域状态 |
| `GetNsRecoveryLitePtr()` | 公有 | 无 | `NsRecoveryLitePtr` | 获取N秒快恢Lite对象 |
| `RecordChannels(const ChannelHandle*, uint32_t)` | 公有 | [in] handleList, [in] num | `HcclResult` | 累积去重记录通道句柄（channelHandleList_），供Clean遍历 |
| `Clean()` | 公有 | 无 | `HcclResult` | 通道资源清理（遍历channelHandleList_调用transport->Clean） |
| `Resume(HcclChannelUrmaRes*)` | 公有 | [in] commParam | `HcclResult` | 快恢：ResumeChannels + nsRecovery SetNeedClean(false) + 真线程Rtsq Reset + SetErrorReported(false) + READY |
| `CheckIndOpExecStatus(bool)` | 公有 | [in] timeout | `HcclResult` | 算子执行状态检查（注册为线程回调）：超时打印taskException返回HCCL_E_INTERNAL；SUSPENDING返回HCCL_E_SUSPENDING；非READY失败 |
| `InitDfxOpInfo(HcclDfxOpInfo*)` | 公有 | [in] aicpuDfxInfo | `HcclResult` | 将算子信息写入 `dfx_`。若已配置 TaskException 共享内存，将 `opIndex` 写入偏移 5 字节处。仅当 `algTagLen != 0` 时，递增 `dpuOpIndex_` 并将其与 `cpuWaitAicpuNotifyId` 同步到通信域内的所有 `CpuDeviceThread`，供提交 DPU SQE 使用。P2P 的 Wait 和 Record 标签为空，保留原有 DPU 线程上下文 |
| `ProfilingReportDeviceOp()` | 公有 | 无 | `HcclResult` | 上报设备侧算子profiling：ReportAllTasks(threads) + ReportHcclOpInfo |
| `UpdateTask()` | 公有 | 无 | `HcclResult` | 更新profiling统计（dfx_.UpdateProfStat） |

### CollCommAicpuMgr

| 接口 | 类型 | 参数 | 返回值 | 功能说明 |
|------|------|------|--------|----------|
| `GetInstance()` | 公有静态 | 无 | `CollCommAicpuMgr&` | 获取单例 |
| `InitComm(CommAicpuParam*)` | 公有 | [in] commAicpuParam | `HcclResult` | 通信域初始化入口：AcquireAndCreateComm→InitAicpuIndOp→call_once InitIndopEnv / InitBackGroundThread（顺序不可颠倒，否则背景线程首轮监控被跳过） |
| `AcquireCommForUse(const std::string&)` | 公有 | [in] group | `CollCommAicpu*` | 获取并标记使用中：isUsed时10us轮询等待（每10s打印一次等待日志），命中后设置thread_local currentComm_ |
| `AcquireAndCreateComm(const std::string&, CollCommAicpu**)` | 公有 | [in] group, [out] outComm | `HcclResult` | 创建或获取通信域（不标记使用中） |
| `ReleaseComm(const std::string&)` | 公有 | [in] group | void | 释放使用标记（isUsed=false、currentComm_=nullptr） |
| `GetCurrentComm(const std::string&)` | 公有 | [in] group | `CollCommAicpu*` | 获取当前线程通信域：校验currentComm_非空且identifier与group一致 |
| `FindCommByGroup(const std::string&)` | 公有 | [in] group | `CollCommAicpu*` | 从map按group查找（共享锁，不校验使用状态） |
| `DestroyComm(const std::string&)` | 公有 | [in] group | `HcclResult` | 销毁通信域：置INVALID；isUsed或legacy busy时返回HCCL_E_AGAIN让调用方稍后重试；否则erase |
| `GetAllComms(std::vector<...>&)` | 公有 | [out] aicpuCommInfo | `HcclResult` | 导出全部通信域（调用方必须在外部持有commMapMutex_共享锁） |
| `GetMutex()` | 公有 | 无 | `std::shared_mutex&` | 获取注册表读写锁（供遍历方加锁） |
| `InitIndopEnv(CommAicpuParam*)` | 公有 | [in] commAicpuParam | void | 全局环境初始化：taskExceptionEnable、plfDebugConfig、StreamTaskMonitor监控间隔 |
| `InitBackGroundThread(u32)` | 公有 | [in] devId | void | 拉起背景线程：向AicpuDaemonService注册5个DaemonFunc并StartMC2MaintenanceThread |

### kernel入口（coll_comm_aicpu_kernel.h，extern "C"）

| 接口 | 参数 | 返回值 | 功能说明 |
|------|------|--------|----------|
| `RunAicpuCommInit(void* args)` | [in] args（CommAicpuParam*） | `uint32_t` | AICPU通信域公共初始化：950/960走CollCommAicpuMgr::InitComm，其他设备回退AicpuHcclProcess::AicpuIndOpCommInit |
| `RunAicpuIndOpThreadInit(void* args)` | [in] args（device 地址） | `uint32_t` | 设备流线程初始化：950/960走CollCommAicpuKernelAdptInitThreads，其他回退AicpuIndOpThreadInit |
| `RunAicpuCommRecordChannels(void* args)` | [in] args（device 地址指针） | `uint32_t` | 按commTag定位通信域→RecordChannels；remoteRankList非空时注册remoteRankId |
| `RunAicpuChannelMemUpdate(void* args)` | [in] args（device 地址指针） | `uint32_t` | 远端内存更新：解包条目→transport->UpdateMemInfoEntry（UB按地址插入或更新） |
| `RunAicpuIndOpChannelUpdateV2(void* args)` | [in] args（device 地址） | `uint32_t` | URMA通道恢复（快恢）：委托CollCommAicpuKernelAdptUpdateChannel |
| `RunAicpuDfxInitV2(void* args)` | [in] args（context + commTag） | `uint32_t` | AICPU DFX算子信息初始化：取currentComm后调用InitDfxOpInfo |

### kernel适配层（coll_comm_aicpu_kernel_adpt.h）

| 接口 | 参数 | 返回值 | 功能说明 |
|------|------|--------|----------|
| `CollCommAicpuKernelAdptInitThreads(ThreadMgrAicpuParam*)` | [in] param | `HcclResult` | 线程初始化：Acquire→commEngineResMgr->InitThreads→Release |
| `CollCommAicpuKernelAdptUpdateChannel(HcclChannelUrmaRes*)` | [in] commParam | `HcclResult` | 通道恢复：Acquire→aicpuComm->Resume（统一处理通道恢复与状态重置）→Release |

### CommEngineResAicpuMgr / ThreadAicpuMgr

| 接口 | 所属类 | 参数 | 返回值 | 功能说明 |
|------|--------|------|--------|----------|
| `InitThreads(ThreadMgrAicpuParam*)` | CommEngineResAicpuMgr | [in] param | `HcclResult` | 委托ThreadAicpuMgr初始化设备流线程 |
| `GetAllThread()` | CommEngineResAicpuMgr | 无 | `const std::vector<ThreadHandle>&` | 获取全部真线程（委托ThreadAicpuMgr） |
| `GetThreadMutex()` | CommEngineResAicpuMgr | 无 | `std::shared_mutex&` | 获取线程表读写锁 |
| `InitThreads(ThreadMgrAicpuParam*)` | ThreadAicpuMgr | [in] param | `HcclResult` | 逐个创建AicpuTsThread并Init；设备句柄按原始输入序写回（真/桩都写，防句柄错位）；IsFakeDeviceRes分流真线程（threads_）/桩线程（cpuExportThread_）；仅真线程注册CheckExecStatus/DFX/缓存回调 |
| `RegisterThreadAddDfxTaskInfo(ThreadHandle)` | ThreadAicpuMgr | [in] thread | `HcclResult` | 注册执行状态检查回调（HcommThreadRegisterCheckExecStatus）与DFX回调（ReportStreamTask / GetLatestDfxOpInfo） |
| `HcommThreadRegisterCacheCallback(ThreadHandle)` | ThreadAicpuMgr | [in] thread | `HcclResult` | 注册任务缓存回调：RtsqA5 SetAicpuTsThreadPtr + NeedCacheTask/AddSqeArray（AicpuTaskCacheManager） |

### CollCommAicpuDestroyFunc / HcclAicpuHdcHandler

| 接口 | 所属类 | 参数 | 返回值 | 功能说明 |
|------|--------|------|--------|----------|
| `Call()` | CollCommAicpuDestroyFunc | 无 | void | 背景线程回调入口：调Process，失败置stopCall_防止刷屏 |
| `Process()` | CollCommAicpuDestroyFunc | 无 | `HcclResult` | 持共享锁遍历所有通信域，读取DESTROY_AICPU_COMM命令→回DONE状态→清理StreamTaskMonitor与taskexception共享内存→锁外DestroyComm |
| `GetKfcCommand(KfcCommand&)` | HcclAicpuHdcHandler | [out] cmd | `HcclResult` | 从H2D通道读KFC命令，命令变化时打印日志（lastCmd_） |
| `SetKfcExecStatus(KfcStatus, KfcErrType)` | HcclAicpuHdcHandler | [in] state, [in] errorCode | `void` | 向D2H通道写 Hccl::KfcExecStatus，供ns快恢上报握手状态；写失败仅打日志不返回错误 |

---

## 使用限制

### 支持的场景

| 芯片 | 模式 | Host 侧 | AICPU 侧 | 说明 |
|------|------|---------|----------|------|
| Ascend 950PR&950DT系列产品及后续新架构 | fullMode | 支持 | 支持（新流程） | 完整CollComm初始化与资源管理；kernel入口走CollCommAicpuKernelAdpt/CollCommAicpuMgr |
| A2/A3 老芯片 | simpleMode | 支持 | 回退legacy | 仅将RankGraph、MyRank等放入CollComm管理；kernel入口回退AicpuHcclProcess |
| 910B | legacy wrapper | 不涉及 | 支持 | CollCommAicpu通过shared_ptr包装HcclCommAicpu，busy标记（atomic_bool）防并发销毁 |

### 规格约束

1. **初始化模式**：`CollCommInitMode` 分fullMode（Ascend 950PR&950DT系列产品及后续，完整初始化）与simpleMode（A2/A3，仅RankGraph/MyRank）；simpleMode析构直接返回，不清理fullMode资源；simpleMode的RankGraph为外部静态对象裸指针，CollComm不负责释放
2. **设备数量限制**：单server双模组最大支持65个设备（`MAX_MODULE_DEVICE_NUM = 65`）；`clusterMonitor_`/`orderLaunchThreadMgrs_` 按65定长数组组织，GetClusterMonitor/GetOrderLaunchThreadMgr在deviceLogicId越界时回退 [0]；`ccuMsCommIds_` 亦按65定长数组组织，`TryReserveCcuMsComm` 越界返回 `HCCL_E_PARA`、`ReleaseCcuMsComm` 越界仅打印告警后返回；legacy `opHcomInfos_` 为65+1（backup槽位 `MAX_MODULE_DEVICE_NUM`）
3. **AICPU通信域销毁超时**：Host侧 `DestroyAicpuComm` 轮询等待 `DESTROY_AICPU_COMM_DONE` 最大10秒（`WAIT_CMD_TIMEOUT = 10 * 1000` ms，每10ms轮询一次），超时返回 `HCCL_E_TIMEOUT`
4. **AICPU通信域占用等待**：`AcquireCommForUse` 在isUsed时以10us间隔轮询等待（`pollIntervalUs = 10`），每10秒（`pollTimeoutMs = 10000`）打印一次等待日志
5. **销毁重试语义**：`DestroyComm` 在通信域isUsed或legacy 910B busy（防御性检查，避免与isUsed不同步）时返回 `HCCL_E_AGAIN`，由调用方稍后重试
6. **背景线程初始化顺序**：`InitComm` 中 `InitIndopEnv` 必须先于 `InitBackGroundThread` 执行（call_once），否则背景线程启动时taskMonitorInterval未赋值，首轮Call会跳过监控且不会自愈
7. **Group P2P任务数量**：单线程P2P任务上限2048（`MAX_P2P_TASK_NUM = 2048`，thread_local `hcclP2pTaskNums`），超出返回 `HCCL_E_INTERNAL`
8. **P2P调度正确性约束**：`GenerateP2pSchedule` 生成的round数必须等于rankSize，否则报错；`GetP2pTaskSchedule`的epoch超过任务总数（maxEpochNum）时报`HCCL_E_INTERNAL`；groupSize取各server rank数的GCD（单server时等于rankSize），groupSize为0报错
9. **线程/桩线程分流**：`ThreadAicpuMgr`按`IsFakeDeviceRes` 将线程分为真线程（threads_，持有StreamLite/Rtsq）与桩线程（cpuExportThread_，GE保序导出）；设备句柄必须按原始输入序写回（真/桩都写），混合批次按紧缩序写入会导致句柄整体错位；桩线程不注册DFX/缓存回调，Resume/异常CQE/DFX遍历仅依赖真线程
10. **通道类型限制**：AICPU task cache仅支持UB.URMA协议；`ResumeChannels`仅支持UB类型transport恢复，非UB报`HCCL_E_INTERNAL`；不支持的transType报`HCCL_E_PARA`
11. **对称内存窗口**：memTag 格式为 `HCCL_SYMMETRIC_MEMORY_TAG_PREFIX + commId + "_addr_" + 地址 + "_size_" + 大小`；`HcclCommSymWinRegister` 只记录窗口，真正CommRegMem延迟到ChannelAcquire阶段执行；UB Memory与URMA共用同一个HcommWindow（URMA维护netWin/legacySymWindow，UB Memory补充lsaWin）；DeregisterWindow各步失败记录firstError并继续清理，保证索引不残留悬空
12. **worldTeam预制约束**：URMA 按 UB_CTP/UBC_TP/UBOE/UB_RTP 协议预制（barrierCount=1）。UB_MEM 要求本 rank 的左右邻居均有 UB_MEM 链路，且当前驱动版本支持 UB_MEM。满足条件时在最高候选层预制 LSA Team（barrierCount=0，不通信、不建 syncMem）。驱动版本不支持、查询失败或无法解析时，通信域仅使用 URMA。
13. **错误上报防重**：AICPU侧通过 `isErrorReported_` 标志位防止同一通信域重复上报（快恢Resume时重置为false）；ErrorMessageReport附加在KFC D2H通道尾部（偏移sizeof(KfcStatus)+sizeof(KfcErrType)）
14. **DFX opIndex偏移**：`WriteOpIndexToTaskExpMem` 将opIndex写入DPU taskexception共享内存的固定偏移5（`OPINDEX_OFFSET = 5`）处
15. **单例析构顺序保证**：`CollCommMgr::GetInstance` 首次调用先执行 `HcommResMgrInit`（base_comm单例先构造、后析构）并预热 `SharedJettyChannelPool`，避免~CollCommMgr→~CollComm→~MyRank链路命中已析构的静态对象；获取设备ID失败时devPhyId回退0（首要目的为保证构造顺序，后续由LegacyGetOpHcomInfo用正确devLogicId覆盖初始化）
16. **线程安全**：`CollCommMgr` 的 `mutex_`/`ccuMsCommMutex_`/`opHcomInfosMutex_` 分别保护注册表/CCU预留/legacy ctx；`CollCommAicpuMgr::commMapMutex_` 为读写锁（GetAllComms需外部持共享锁）；`currentComm_` 为thread_local；`CollComm` 的 `commMutex_`（状态）、`binHcclmutex_`（bin句柄）、`registeredSymMemHandleMapMtx_`（句柄索引，读多写少）、`hcommWindowMutex_`（窗口映射，读写锁）、`symMemExchangeMtx_`（串行化对称内存交换全流程，防止并发注册/注销修改缓存导致缺集计算与实际交换不一致）分别保护对应资源；全局 `g_hcommWindowCommMapMutex_` 保护窗口owner索引
17. **legacy兼容约束**：`legacy_op_hcom_info.h`与`CollCommMgr`的Legacy系列接口仅用于ascend910历史兼容，只做bug修复与兼容维护，不承接新特性、不再演进；新增能力应落`base_comm/`或`coll_communicator_mgr/`正式目录
