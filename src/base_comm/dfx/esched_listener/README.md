# Esched Event Listener模块说明

---

## 功能描述

本模块位于`base_comm/dfx/esched_listener/`（L3层），提供host侧esched事件监听能力：接收device侧跨设备投递的异常/teardown事件，分发给已注册的回调消费方（hixl等）。

核心能力：
1. **事件接收**（`ListenerLoop`）：常驻单线程waitEvent有界等待，接收所有device投递到hostId上的事件，按subevent路由。
2. **回调分发**（`HandleExceptionEvent`）：组装精简版`HcommExceptionInfo`（header+thread/taskId/retCode/deviceId五字段，header供ABI校验），快照后解锁调用回调。
3. **生命周期管理**（`OnHostThreadAlloc` / `OnHostThreadFree` / `HandleTearDownEvent`）：首次`HcommThreadAlloc`拉起监听（attach + createGrp + subscribe + 起线程）并累加设备线程计数；teardown事件到达时若全部设备计数归零则停止，下次alloc回收后重启。停机判据只认host侧同步计数（teardown事件无会话代次，迟到事件凭计数 > 0判陈旧忽略）。
4. **公开API**（`HcommExceptionRegisterCallback` / `HcommExceptionUnregisterCallback`）：host侧注册/注销异常回调。

---

## 目录描述

```text
esched_listener/
├── CMakeLists.txt           # 将模块源文件加入hcomm_base_obj目标
├── esched_listener.h        # 监听单例类声明（Register/Unregister/OnHostThreadAlloc/OnHostThreadFree/Deinit）
└── esched_listener.cc       # 监听实现（SDK头直调+hrt包装、线程启停、事件路由分发）
```

**依赖外部**：
- `ascend_hal.h`（驱动SDK，runtime交付）：esched驱动符号声明；subscribe/wait/getHostID以弱符号直调+判空降级
- `adapter/adapter_hal.h`（legacy平台）：attach/dettach/createGrp经`hrtHalEsched*`dlopen包装调用
- `hcomm_exception.h`（include/）：共用公开API头（host/device同名不同实现，结构体与回调类型统一定义）
- `esched_event_pub.h`（base_comm/dfx）：双边事件契约（消息结构、常量）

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

```mermaid
stateDiagram-v2
    [*] --> Idle: 初始
    Idle --> Running: OnHostThreadAlloc<br/>（首次alloc：attach + createGrp + subscribe + 起线程）
    Running --> Running: OnHostThreadAlloc / OnHostThreadFree<br/>（累加/扣减设备线程计数）
    Running --> Stopped: HandleTearDownEvent<br/>（全部设备计数归零，立即停机）
    Stopped --> Running: OnHostThreadAlloc<br/>（回收后重启）
    Running --> [*]: Deinit<br/>（进程退出路径）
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
| `callbacks_` | listener私有 | 回调表（Register/Unregister操作，快照后解锁分发） |
| `DeviceThreadRegistry` | 模块级（每设备一张） | 句柄登记与线程计数合一（RegisterHandles/UnregisterHandles/GetCount，alloc/free钩子同步维护；非AI CPU线程不入表即跳过，引擎过滤隐式完成；停机判据，teardown迟到事件凭计数 > 0判陈旧忽略） |
| `listenerThread_` | listener私有 | 监听线程（prctl命名`Hccl_Esched_Listener`） |
| `running_` | listener私有 | `std::atomic<bool>`（acquire/release，控制线程循环） |
| `listenerStarted_` | listener私有 | 监听线程登记标记（与回收配对） |
| 驱动esched符号 | SDK头/legacy包装 | subscribe/wait/getHostID弱符号直调+判空；attach/dettach/createGrp经`hrtHalEsched*`dlopen包装 |

---

## 接口描述

| 接口 | 签名 | 说明 |
|---|---|---|
| `HcommExceptionRegisterCallback` | `HcommResult(cb, userData)` | 注册回调（幂等，同cb仅刷新userData）；esched通道已判定不可用（`eschedFatal_`置位）时返回`HCOMM_E_NOT_SUPPORT`（调用方据此走device侧fallback）；首次调用（监听未拉起）恒成功，降级信号在后续调用才可感知 |
| `HcommExceptionUnregisterCallback` | `HcommResult(cb)` | 注销回调 |
| `EschedEventListener::OnHostThreadAlloc` | `void(userDevId, threadNum, threads)` | host侧线程分配钩子（HcommThreadAlloc成功后登记句柄并累加计数） |
| `EschedEventListener::OnHostThreadFree` | `void(userDevId, threads, threadNum)` | host侧线程释放钩子（HcommThreadFree下发销毁kernel前，按句柄查表扣减计数） |
| `EschedEventListener::Deinit` | `HcclResult()` | 进程退出路径停监听（锁外join） |

---

## 限制与降级

1. **esched符号缺失**：老环境无esched扩展符号时，弱引用判空使`StartListenerLocked`返回`HCOMM_E_NOT_SUPPORT`并置`eschedFatal_`（本进程不再拉起，后续`Register`调用返回`HCOMM_E_NOT_SUPPORT`）；首次`Register`在监听拉起前恒成功，需尽早感知的调用方应在首次`HcommThreadAlloc`后二次调用探测；`CreateGrp`返回66（组已存在）幂等容忍。
2. **无平台门控**：本模块（Register/监听启停）不做产品代际判定，`HcommThreadAlloc`挂钩仅区分engine类型。非esched环境（如Atlas A2系列及更早产品）自然降级：首次`HcommThreadAlloc`时弱符号判空使监听启动失败并置`eschedFatal_`，后续`Register`返回`HCOMM_E_NOT_SUPPORT`（调用方可据此fallback device侧注册；首次`Register`在监听拉起前恒成功）。attach/subscribe失败则置`eschedFatal_`：本进程内不再拉起监听，后续`Register`返回`HCOMM_E_NOT_SUPPORT`。事件源的平台差异在device侧：CQE检测后台线程仅`DEV_TYPE_950`/`960`启用（见threads/device模块），较早代际产品无事件投递，host监听空转至teardown。
3. **createGrp组残留**：停止路径只detach不销毁组；重启时靠`DRV_ERROR_GROUP_EXIST`（66）容忍。
4. **waitEvent首错即退**：任何非超时/无事件错误码，线程立即退出（detach + loop exit）并置`eschedFatal_`，本进程内不再重启。
5. **单事件级异常容错**：msg_len错配/拷贝失败的报文丢弃并继续监听（仅首次打ERROR，避免畸形报文导致日志过多/误判通道异常）；waitEvent通道级错误仍维持熔断。
6. **并发安全**：回调分发使用快照（快照后解锁，回调内Register/Unregister不死锁）；`running_` acquire/release保证线程安全启停。
