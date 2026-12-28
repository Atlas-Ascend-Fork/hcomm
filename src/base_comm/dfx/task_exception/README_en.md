# Task Exception Module Description (host-side esched listening + device-side CQE exception detection and reporting)

---

## Function Description

This module lives in `base_comm/dfx/task_exception/` (L3 layer) and provides the full task-exception (operator task exception) detect-report-consume chain: the device side detects AICPU-thread CQE (Completion Queue Entry) exceptions and assembles events (local callback dispatch + cross-device delivery to host), while the host side listens for esched (Event Scheduler, the driver-level event dispatcher) events and dispatches them to registered callback consumers (hixl, etc.).

Core capabilities:

1. **Event reception** (`ListenerLoop`, host): a resident single thread performs bounded waits on waitEvent, receives all events delivered by devices to the hostId, and routes them by subevent.
2. **Callback dispatch** (`HandleExceptionEvent`, host): assembles the compact `HcommExceptionInfo` (header plus thread/taskId/retCode/deviceId; header carries magicWord/version/size for ABI validation), snapshots the callback table, releases the lock, then invokes callbacks.
3. **Lifecycle management** (`OnHostThreadAlloc` / `OnHostThreadFree` / `HandleTearDownEvent`, host): the first `HcommThreadAlloc` brings the listener up (attach + createGrp + subscribe + start thread) and increments the device thread count; when a teardown event arrives, the listener stops only if all device counts are zero, and is restarted by the next alloc after reclamation. The stop criterion trusts only the host-side synchronous count (teardown events carry no session generation; late events with count > 0 are identified as stale and ignored).
4. **Public API** (`HcommExceptionRegisterCallback` / `HcommExceptionUnregisterCallback`, host): host-side registration/unregistration of exception callbacks.
5. **CQE exception detection** (`ExceptionHandle`, device): a background thread polls error CQEs of AICPU threads, assembles `HcommExceptionInfo`, first triggers device-local callbacks (`ExceptionCallbackMgr`, for device-side registered consumers), then assembles `HcommEschedExceptionMsg` and delivers it cross-device to the host.
6. **Cross-device event delivery** (`HcommEschedNotifyHost`, device): delivers exception/teardown subevents to the host listener via `halEschedSubmitEventEx`, routed by hostPid (bilateral payload contract in `inc/esched_event_pub.h`); degrades to an error code when weak symbols are missing / hostPid is unresolvable / delivery fails, without blocking the local callback path.

---

## Directory Description

```text
task_exception/
├── CMakeLists.txt           # Adds the host source files to the hcomm_base_obj target and mounts the device/ subdirectory
├── esched_listener.h        # Listener singleton class declaration (Register/Unregister/OnHostThreadAlloc/OnHostThreadFree/Deinit)
├── esched_listener.cc       # Listener implementation (SDK-header direct calls + hrt wrappers, thread start/stop, event routing and dispatch)
├── device_thread_registry.h/.cc # Per-device handle registry (stop criterion)
├── inc/esched_event_pub.h   # Bilateral event contract (payload struct, sub-event/group/event ID constants)
└── device/                  # Device side: CQE exception detection (exception_handle), local callback table
                              # (exception_callback_mgr), callback dispatch (hcomm_exception_execute_callback),
                              # esched delivery interface declaration (esched_event_dev.h, implementation in exception_handle.cc)
```

**Positioning and dependency declaration**:

| Element | Description |
|---|---|
| **Layer Affiliation** | L3, `base_comm/dfx/task_exception/`; depends only on the same or lower layers, never on `coll_communicator_mgr` |
| **Build Affiliation** | host side (`esched_listener.cc`, `device_thread_registry.cc`) is compiled into `hcomm_base_obj`; device side (the three `.cc` files under `device/`) into `base_comm_aicpu`; `inc/` contains headers only and is not compiled separately |
| **Dependency Headers** | `ascend_hal.h`, `adapter/adapter_hal.h` (esched driver symbols and their legacy wrappers); `hcomm_exception.h` (`include/`, public API); `hccl_types.h` (basic types) |
| **Upstream Callers** | host: `hcomm_exception_host_c_adpt.cc` (Register/Unregister), `hcomm_thread_c_adpt.cc` (OnHostThreadAlloc/OnHostThreadFree). device: `hcomm_exception_mgr_c_adpt.cc` (local callback table), `aicpu_thread_process.cc` (teardown report via `HcommEschedNotifyHost`), the exception-detection background thread (`ExceptionHandle::Call`); `HcommExceptionExecuteCallback` is called by L2 `coll_communicator_mgr/dfx/taskException` |

**External dependencies**:

- `ascend_hal.h` (driver SDK, delivered by runtime): esched driver symbol declarations; subscribe/wait/getHostID are invoked directly as weak symbols with null-check degradation
- `adapter/adapter_hal.h` (legacy platform): attach/dettach/createGrp go through the `hrtHalEsched*` dlopen wrappers
- `hcomm_exception.h` (include/): shared public API header (host/device same-name different-implementation; unified struct and callback type definitions)
- `esched_event_pub.h` (task_exception/inc): bilateral event contract (message structure, constants)

---

## Flow Description

### Event Protocol Conventions

| Constant | Value | Meaning |
|---|---|---|
| `HCOMM_ESCHED_HOST_GROUP_ID` | 1 | Unified grp_id for host CreateGrp and device SubmitEventEx |
| `HCOMM_ESCHED_EVENT_ID` | 49 | hcomm-owned event ID (no pre-proc owner; the driver only checks the < 64 range) |
| `HCOMM_ESCHED_SUB_EVENT_TEARDOWN` | 0 | Device-local listening has ended; asks host to remove the active device |
| `HCOMM_ESCHED_SUB_EVENT_EXCEPTION` | 1 | CQE exception report |
| `HcommEschedExceptionMsg` | 128B | Event payload (locked by static_assert), device → host cross-device delivery |

### Listener Lifecycle

Listener-thread lifecycle state machine (`ListenerState`, four states; atomically read/written via `GetState`/`SetState`, conditionally migrated via `CasState`):

```mermaid
stateDiagram-v2
    [*] --> IDLE: initial
    IDLE --> RUNNING: OnHostThreadAlloc<br/>(first alloc: attach + createGrp + subscribe + start thread)
    RUNNING --> RUNNING: OnHostThreadAlloc / OnHostThreadFree<br/>(increment/decrement device thread counts)
    RUNNING --> STOPPED: HandleTearDownEvent<br/>(all device counts reach zero, stop requested)
    STOPPED --> IDLE: StopAndReclaimLocked<br/>(next alloc reclaims the exited thread and resets)
    RUNNING --> CLOSED: waitEvent channel-level error<br/>/ waitEvent symbol missing at ListenerLoop entry<br/>(CAS atomic migration)
    RUNNING --> CLOSED: Deinit closes the listener<br/>(CAS atomic migration)
    STOPPED --> CLOSED: Deinit closes the listener
    IDLE --> CLOSED: Register weak-symbol pre-check missing<br/>/ StartListenerLocked failure
    CLOSED --> CLOSED: terminal, never started again in this process
```

Key points:

- The listener thread exits on seeing non-RUNNING (STOPPED and CLOSED both act as stop requests); `Deinit` moves RUNNING/STOPPED to CLOSED.
- In STOPPED the thread has exited and awaits reclamation; the next alloc first joins and resets to IDLE, then restarts.
- CLOSED is the terminal state meaning the listener is never started again. It has two causes, an esched channel failure or closure by `Deinit`, which can be told apart from the logs. `Register` returns `HCOMM_E_NOT_SUPPORT`, alloc neither reclaims nor restarts (residual thread joined by `Deinit`); when the state is already CLOSED, `Deinit` joins directly without migrating.

### Device-Side Exception Detection Flow

```mermaid
sequenceDiagram
    participant Daemon as exception-detection background thread
    participant EH as ExceptionHandle
    participant CQ as CQE queue
    participant Mgr as ExceptionCallbackMgr
    participant Host as host-side EschedEventListener

    Daemon->>EH: Call()
    EH->>EH: HandleExceptionCqe() iterates the handle-thread table
    loop each AICPU thread
        EH->>CQ: CheckExceptionCqe() reads the CQE
        CQ-->>EH: error CQE
        Note over EH: the same SQE is deduplicated via threadsPrinted_,<br/>SQs that reported kCqeInnerError are skipped via sqCqeErrorSet_
        EH->>Mgr: NotifyAll(exceptionInfo)
        Note over Mgr: invoke device-side local callbacks one by one
        EH->>Host: HcommEschedNotifyHost(devId, EXCEPTION, msg)
    end
```

### Host/Device Responsibilities

```mermaid
sequenceDiagram
    participant D as device (AI CPU)
    participant H as host (business process)
    participant L as EschedEventListener

    Note over D: CQE exception detection
    D->>H: SubmitEventEx(devId, hostId, event)
    Note over H: Event routed to the grp of hostPid
    L->>L: waitEvent → event received
    L->>H: dispatch exception<br/>(assemble Info → snapshot callbacks → invoke one by one)
```

---

## Data Description

| Data | Location | Description |
|---|---|---|
| `EschedEventListener::callbacks_` | listener private (host) | Callback table (manipulated by Register/Unregister; snapshot-then-unlock dispatch) |
| `DeviceThreadRegistry` | module-level (one per device) | handle registration and thread count in one table (RegisterHandles/UnregisterHandles/GetCount, maintained synchronously by alloc/free hooks; non-AI CPU threads are never registered and are skipped, so engine filtering is implicit; serves as the stop criterion, late teardown events with count > 0 are identified as stale and ignored) |
| `listenerThread_` | listener private | Listener thread (prctl name `Hccl_Esched_Listener`) |
| `state_` | listener private | `std::atomic<ListenerState>` (encapsulated by `GetState`/`SetState` reads/writes and `CasState` conditional migration); IDLE/RUNNING/STOPPED/CLOSED four states, see "Listener Lifecycle" |
| driver esched symbols | SDK header / legacy wrappers | subscribe/wait/getHostID invoked directly as weak symbols with null checks; attach/dettach/createGrp via the `hrtHalEsched*` dlopen wrappers |
| `ExceptionHandle::threadsPrinted_` | ExceptionHandle private (device) | sqId-to-sqeId map used to deduplicate the same SQE and avoid repeated reports |
| `ExceptionHandle::sqCqeErrorSet_` | ExceptionHandle private (device) | sqIds that have reported `kCqeInnerError`; listed SQs are no longer polled |
| `ExceptionHandle::userDevId_` | ExceptionHandle private (device) | source of deviceId in the report payload; -1 when not delivered, in which case the local device id is used |
| `ExceptionCallbackMgr::callbacks_` | ExceptionCallbackMgr private (device) | device-side local callback table (manipulated by Register/Unregister, dispatched by NotifyAll) |

---

## Interface Description

| Interface | Signature | Description |
|---|---|---|
| `HcommExceptionRegisterCallback` | `HcommResult(cb, userData)` | Register a callback (idempotent; same cb only refreshes userData); pre-checks weak symbols (subscribe/wait/getHostID) at entry — first call detects esched availability; returns `HCOMM_E_NOT_SUPPORT` when symbols are missing or the channel is CLOSED (caller falls back to device side) |
| `HcommExceptionUnregisterCallback` | `HcommResult(cb)` | Unregister a callback |
| `EschedEventListener::OnHostThreadAlloc` | `void(userDevId, threadNum, threads)` | Host-side thread allocation hook (registers handles and increments the count after HcommThreadAlloc succeeds) |
| `EschedEventListener::OnHostThreadFree` | `void(userDevId, threads, threadNum)` | Host-side thread release hook (before HcommThreadFree launches the destroy kernel, decrements the count by handle-table lookup) |
| `EschedEventListener::Deinit` | `HcclResult()` | Stop the listener on the process exit path (RUNNING/STOPPED → CLOSED, join outside the lock; if already CLOSED, join directly without migrating) |
| `HcommEschedNotifyHost` | `HcclResult(devId, subEventId, msg)` (`device/esched_event_dev.h`) | Device-side cross-device event delivery: delivers exception/teardown subevents to the host listener via `halEschedSubmitEventEx`, routed by hostPid; degrades to an error code when weak symbols are missing / hostPid is unresolvable / halGetHostID fails / delivery fails, without blocking the device-local callback path (called by the teardown report in aicpu_thread_process and the exception report in exception_handle) |
| `ExceptionHandle::HandleExceptionCqe` | `HcclResult()` (`device/exception_handle.h`, public) | Device-side CQE exception detection entry (triggered by the background daemon via `Call()`): iterates the handle-thread table and calls the private `CheckExceptionCqe` per thread to poll error CQEs — parsed and assembled to trigger local callbacks and deliver to host |

---

## Limitations and Degradation

1. **esched symbols missing**: in legacy environments without esched extension symbols, `Register` migrates to the terminal CLOSED state under the lock and returns `HCOMM_E_NOT_SUPPORT` (detectable on the first call, weak symbols are resolved at dynamic link time); attach/subscribe failures in `StartListenerLocked` also migrate to CLOSED by the caller, and subsequent `Register` calls return `HCOMM_E_NOT_SUPPORT`. `CreateGrp` returning 66 (group already exists) is tolerated idempotently.
2. **Platform gating**: `Register`/`OnHostThreadAlloc` check the device generation at entry (`EqualToOrGreaterThan950()`); host-side listening and callback registration are only enabled on 950 and later generations. On earlier generations (e.g. Atlas A2 series and earlier products), the host listener thread is never started and `Register` returns `HCOMM_E_NOT_SUPPORT` directly (caller can fall back to device-side registration). Attach/subscribe failures migrate to the terminal CLOSED state: the listener is never started again within this process, and subsequent `Register` calls return `HCOMM_E_NOT_SUPPORT`. The platform difference of the event source is on the device side: the CQE-detection background thread is only enabled on `DEV_TYPE_950`/`960` (see the threads/device module); earlier-generation products deliver no events.
3. **createGrp residue**: the stop path only detaches without destroying the group; restart relies on the `DRV_ERROR_GROUP_EXIST` (66) tolerance.
4. **waitEvent exits on first error**: on any error code other than timeout/no-event, the thread exits immediately (detach + loop exit) and migrates to the terminal CLOSED state via CAS; it is never restarted within this process (Deinit does not reset this terminal state either).
5. **Per-event anomaly tolerance**: events with msg_len mismatch or copy failure are dropped and listening continues (only the first failure logs an ERROR, avoiding excessive logging or false channel failure detection on malformed events); channel-level waitEvent errors remain fatal.
6. **Concurrency safety**: callback dispatch uses a snapshot (unlocked after snapshot, so Register/Unregister inside callbacks never deadlock); `state_` is accessed atomically via `GetState`/`SetState`/`CasState`, guaranteeing thread-safe start/stop — both the entry symbol-missing path and the waitEvent error path in the listener thread migrate via `CasState(RUNNING→CLOSED)` (compare_exchange_strong), and Deinit likewise migrates RUNNING to CLOSED via CasState while holding the lock. The listener thread takes no lock, so it may write concurrently with Deinit; both sides use the same atomic operation "write CLOSED only if the state is still RUNNING", so whichever comes first takes effect and the other does not, leaving CLOSED in place and avoiding the unlocked check-then-act interleaving window.
