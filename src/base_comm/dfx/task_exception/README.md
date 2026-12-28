# Task Exception模块说明（host侧esched监听 + device侧CQE异常检测上报）

---

## 功能描述

本模块位于`base_comm/dfx/task_exception/`（L3层），提供task exception（算子任务异常）的完整检测-上报-消费链路：device侧检测AICPU线程CQE（Completion Queue Entry，完成队列项）异常并组装事件（本地回调分发 + 跨设备投递host），host侧监听esched（Event Scheduler，驱动事件调度器）事件并分发给已注册的回调消费方（hixl等）。

核心能力：

1. **事件接收**（`ListenerLoop`，host）：常驻单线程waitEvent有界等待，接收所有device投递到hostId上的事件，按subevent路由。
2. **回调分发**（`HandleExceptionEvent`，host）：组装精简版`HcommExceptionInfo`（header+thread/taskId/retCode/deviceId五字段，header供ABI校验），快照后解锁调用回调。
3. **生命周期管理**（`OnHostThreadAlloc` / `OnHostThreadFree` / `HandleTearDownEvent`，host）：首次`HcommThreadAlloc`拉起监听（attach + createGrp + subscribe + 起线程）并累加设备线程计数；teardown事件到达时若全部设备计数归零则停止，下次alloc回收后重启。停机判据只认host侧同步计数（teardown事件无会话代次，迟到事件凭计数 > 0判陈旧忽略）。
4. **公开API**（`HcommExceptionRegisterCallback` / `HcommExceptionUnregisterCallback`，host）：host侧注册/注销异常回调。
5. **CQE异常检测**（`ExceptionHandle`，device）：后台线程轮询AICPU线程的error CQE，解析组装`HcommExceptionInfo`后先触发device本地回调（`ExceptionCallbackMgr`，供device侧注册的消费方），再组装`HcommEschedExceptionMsg`跨设备投递host。
6. **跨设备事件投递**（`HcommEschedNotifyHost`，device）：经`halEschedSubmitEventEx`按hostPid路由投递异常/teardown子事件给host监听（双边载荷契约见 `inc/esched_event_pub.h`）；弱符号缺失/hostPid不可寻址/投递失败时降级返回错误码，不阻断本地回调路径。

---

## 目录描述

```text
task_exception/
├── CMakeLists.txt           # host源文件加入hcomm_base_obj目标，挂device/子目录
├── esched_listener.h        # 监听单例类声明（Register/Unregister/OnHostThreadAlloc/OnHostThreadFree/Deinit）
├── esched_listener.cc       # 监听实现（SDK头直调+hrt包装、线程启停、事件路由分发）
├── device_thread_registry.h/.cc # 每设备句柄登记表（停机判据）
├── inc/esched_event_pub.h   # 双边共用事件契约（载荷结构、子事件/组号/事件号常量）
└── device/                  # device侧：CQE异常检测（exception_handle）、本地回调表
                              # （exception_callback_mgr）、回调分发（hcomm_exception_execute_callback）、
                              # esched投递接口声明（esched_event_dev.h，实现见exception_handle.cc）
```

**定位与依赖声明**：

| 要素 | 说明 |
|---|---|
| **层级归属** | L3，`base_comm/dfx/task_exception/`；只依赖同层及更下层，不反向依赖`coll_communicator_mgr` |
| **编译归属** | host侧（`esched_listener.cc`、`device_thread_registry.cc`）编入`hcomm_base_obj`；device侧（`device/`下三个`.cc`）编入`base_comm_aicpu`；`inc/`仅头文件，不单独编译 |
| **依赖头** | `ascend_hal.h`、`adapter/adapter_hal.h`（esched驱动符号及其legacy包装）；`hcomm_exception.h`（`include/`，公开API）；`hccl_types.h`（基础类型） |
| **被谁调用** | host：`hcomm_exception_host_c_adpt.cc`（Register/Unregister）、`hcomm_thread_c_adpt.cc`（OnHostThreadAlloc/OnHostThreadFree）。device：`hcomm_exception_mgr_c_adpt.cc`（本地回调表）、`aicpu_thread_process.cc`（teardown上报`HcommEschedNotifyHost`）、异常检测后台线程（`ExceptionHandle::Call`）；`HcommExceptionExecuteCallback`供L2 `coll_communicator_mgr/dfx/taskException`调用 |

**依赖外部**：

- `ascend_hal.h`（驱动SDK，runtime交付）：esched驱动符号声明；subscribe/wait/getHostID以弱符号直调+判空降级
- `adapter/adapter_hal.h`（legacy平台）：attach/dettach/createGrp经`hrtHalEsched*`dlopen包装调用
- `hcomm_exception.h`（include/）：共用公开API头（host/device同名不同实现，结构体与回调类型统一定义）
- `esched_event_pub.h`（task_exception/inc）：双边事件契约（消息结构、常量）

---

## 流程描述

### 事件协议约定

| 常量 | 值 | 含义 |
|---|---|---|
| `HCOMM_ESCHED_HOST_GROUP_ID` | 1 | host CreateGrp与device SubmitEventEx的grp_id统一值 |
| `HCOMM_ESCHED_EVENT_ID` | 49 | hcomm自有事件号（无pre-proc属主，驱动只做 < 64范围检查） |
| `HCOMM_ESCHED_SUB_EVENT_TEARDOWN` | 0 | device本地监听结束，通知host删除活跃设备 |
| `HCOMM_ESCHED_SUB_EVENT_EXCEPTION` | 1 | CQE异常上报 |
| `HcommEschedExceptionMsg` | 128B | 事件载荷（static_assert锁死），device → host跨设备投递 |

### 监听生命周期

监听线程生命周期状态机（`ListenerState`四态，经`GetState`/`SetState`原子读写、`CasState`条件迁移）：

```mermaid
stateDiagram-v2
    [*] --> IDLE: 初始
    IDLE --> RUNNING: OnHostThreadAlloc<br/>（首次alloc：attach + createGrp + subscribe + 起线程）
    RUNNING --> RUNNING: OnHostThreadAlloc / OnHostThreadFree<br/>（累加/扣减设备线程计数）
    RUNNING --> STOPPED: HandleTearDownEvent<br/>（全部设备计数归零，请求停机）
    STOPPED --> IDLE: StopAndReclaimLocked<br/>（下次alloc回收已退出线程后复位）
    RUNNING --> CLOSED: waitEvent通道级错误<br/>/ ListenerLoop入口符号缺失<br/>（CAS原子迁移）
    RUNNING --> CLOSED: Deinit关闭监听器<br/>（CAS原子迁移）
    STOPPED --> CLOSED: Deinit关闭监听器
    IDLE --> CLOSED: Register前置弱符号缺失<br/>/ StartListenerLocked失败
    CLOSED --> CLOSED: 终态，本进程内不再拉起
```

要点：

- 监听线程退出条件为「见非RUNNING」（STOPPED与CLOSED均兼任停机请求），`Deinit`将RUNNING/STOPPED置为CLOSED。
- STOPPED时线程已退出/待回收，下次alloc先join回收复位IDLE再重启。
- CLOSED为终态，表示监听器不再拉起，成因有两种：esched通道故障，或`Deinit`关闭。两者可通过日志区分。进入后`Register`返回`HCOMM_E_NOT_SUPPORT`、alloc不回收不重启（残留线程由`Deinit`兜底join）；`Deinit`遇CLOSED不再迁移、直接join。

### device侧异常检测流程

```mermaid
sequenceDiagram
    participant Daemon as 异常检测后台线程
    participant EH as ExceptionHandle
    participant CQ as CQE队列
    participant Mgr as ExceptionCallbackMgr
    participant Host as host侧EschedEventListener

    Daemon->>EH: Call()
    EH->>EH: HandleExceptionCqe() 遍历句柄线程表
    loop 每个AICPU线程
        EH->>CQ: CheckExceptionCqe() 读取CQE
        CQ-->>EH: error CQE
        Note over EH: 同一SQE经threadsPrinted_去重，<br/>已上报kCqeInnerError的SQ经sqCqeErrorSet_跳过
        EH->>Mgr: NotifyAll(exceptionInfo)
        Note over Mgr: 逐个调用device侧本地回调
        EH->>Host: HcommEschedNotifyHost(devId, EXCEPTION, msg)
    end
```

### host/device双侧职责

```mermaid
sequenceDiagram
    participant D as device（AI CPU）
    participant H as host（业务进程）
    participant L as EschedEventListener

    Note over D: CQE异常检测
    D->>H: SubmitEventEx(devId, hostId, event)
    Note over H: 事件路由到hostPid的grp
    L->>L: waitEvent → event received
    L->>H: dispatch exception<br/>（组装Info → 快照回调 → 逐个调用）
```

---

## 数据描述

| 数据 | 位置 | 说明 |
|---|---|---|
| `EschedEventListener::callbacks_` | listener私有（host） | 回调表（Register/Unregister操作，快照后解锁分发） |
| `DeviceThreadRegistry` | 模块级（每设备一张） | 句柄登记与线程计数合一（RegisterHandles/UnregisterHandles/GetCount，alloc/free钩子同步维护；非AI CPU线程不入表即跳过，引擎过滤隐式完成；停机判据，teardown迟到事件凭计数 > 0判陈旧忽略） |
| `listenerThread_` | listener私有 | 监听线程（prctl命名`Hccl_Esched_Listener`） |
| `state_` | listener私有 | `std::atomic<ListenerState>`（经`GetState`/`SetState`读写、`CasState`条件迁移封装），IDLE/RUNNING/STOPPED/CLOSED四态，迁移见「监听生命周期」 |
| 驱动esched符号 | SDK头/legacy包装 | subscribe/wait/getHostID弱符号直调+判空；attach/dettach/createGrp经`hrtHalEsched*`dlopen包装 |
| `ExceptionHandle::threadsPrinted_` | ExceptionHandle私有（device） | sqId到sqeId的映射，用于同一SQE的去重，避免重复上报 |
| `ExceptionHandle::sqCqeErrorSet_` | ExceptionHandle私有（device） | 记录曾上报`kCqeInnerError`的sqId，命中的SQ不再轮询 |
| `ExceptionHandle::userDevId_` | ExceptionHandle私有（device） | 上报载荷中deviceId的来源；未下发时为-1，降级使用本地设备id |
| `ExceptionCallbackMgr::callbacks_` | ExceptionCallbackMgr私有（device） | device侧本地回调表（Register/Unregister操作，NotifyAll分发） |

---

## 接口描述

| 接口 | 签名 | 说明 |
|---|---|---|
| `HcommExceptionRegisterCallback` | `HcommResult(cb, userData)` | 注册回调（幂等，同cb仅刷新userData）；入口前置探测弱符号（subscribe/wait/getHostID），首次调用即可感知esched环境——符号缺失或通道CLOSED时返回`HCOMM_E_NOT_SUPPORT`（调用方据此走device侧fallback） |
| `HcommExceptionUnregisterCallback` | `HcommResult(cb)` | 注销回调 |
| `EschedEventListener::OnHostThreadAlloc` | `void(userDevId, threadNum, threads)` | host侧线程分配钩子（HcommThreadAlloc成功后登记句柄并累加计数） |
| `EschedEventListener::OnHostThreadFree` | `void(userDevId, threads, threadNum)` | host侧线程释放钩子（HcommThreadFree下发销毁kernel前，按句柄查表扣减计数） |
| `EschedEventListener::Deinit` | `HcclResult()` | 进程退出路径停监听（RUNNING/STOPPED → CLOSED，锁外join；已是CLOSED则不迁移、直接join） |
| `HcommEschedNotifyHost` | `HcclResult(devId, subEventId, msg)`（`device/esched_event_dev.h`） | device侧跨设备事件投递：经`halEschedSubmitEventEx`按hostPid路由异常/teardown子事件给host监听；弱符号缺失/hostPid不可寻址/halGetHostID失败/投递失败降级返回错误码，不阻断device本地回调路径（aicpu_thread_process的teardown上报与exception_handle的异常上报调用） |
| `ExceptionHandle::HandleExceptionCqe` | `HcclResult()`（`device/exception_handle.h`，public） | device侧CQE异常检测入口（后台守护经`Call()`触发）：遍历句柄线程表，逐线程调私有`CheckExceptionCqe`轮询error CQE——解析组装后触发本地回调并投递host |

---

## 限制与降级

1. **esched符号缺失**：老环境无esched扩展符号时，`Register`在锁内迁移CLOSED终态并返回`HCOMM_E_NOT_SUPPORT`（首次调用即可感知，弱符号在动态链接期已解析）；`StartListenerLocked`中attach/subscribe失败同样由调用方迁移CLOSED，后续`Register`返回`HCOMM_E_NOT_SUPPORT`；`CreateGrp`返回66（组已存在）幂等容忍。
2. **平台门控**：`Register`/`OnHostThreadAlloc`入口按设备代际判定（`EqualToOrGreaterThan950()`），仅950及后续代际启用host侧监听与回调注册，较早代际（如Atlas A2系列及更早产品）不拉起host监听线程、`Register`直接返回`HCOMM_E_NOT_SUPPORT`（调用方可据此fallback device侧注册）。attach/subscribe失败则迁移CLOSED终态：本进程内不再拉起监听，后续`Register`返回`HCOMM_E_NOT_SUPPORT`。事件源的平台差异在device侧：CQE检测后台线程仅`DEV_TYPE_950`/`960`启用（见threads/device模块），较早代际产品无事件投递。
3. **createGrp组残留**：停止路径只detach不销毁组；重启时靠`DRV_ERROR_GROUP_EXIST`（66）容忍。
4. **waitEvent首错即退**：任何非超时/无事件错误码，线程立即退出（detach + loop exit）并经CAS迁移CLOSED终态，本进程内不再重启（Deinit 亦不复位该终态）。
5. **单事件级异常容错**：msg_len错配/拷贝失败的报文丢弃并继续监听（仅首次打ERROR，避免畸形报文导致日志过多/误判通道异常）；waitEvent通道级错误仍维持熔断。
6. **并发安全**：回调分发使用快照（快照后解锁，回调内Register/Unregister不死锁）；`state_`经`GetState`/`SetState`/`CasState`原子访问保证线程安全启停——监听线程的入口符号缺失路径与waitEvent错误路径均经`CasState(RUNNING→CLOSED)`条件迁移（compare_exchange_strong）；Deinit持锁将RUNNING迁移到CLOSED时同样经CasState条件迁移。监听线程不取锁，Deinit与它可能并发写入，双方均以「仅当状态仍为RUNNING才写CLOSED」的原子操作完成迁移：先到者生效，后到者不生效，结果均为CLOSED，不会出现无锁check-then-act的交错覆盖。
