# AICPU Thread Device Module Description

---

## Function Description

This module is located at `base_comm/resources/comm_engine_res/threads/device/` (L3 layer), providing AICPU device-side thread lifecycle management, background daemon functionality, and DPU thread device-side entity with queue namecard delivery.

Core capabilities:

1. **Thread lifecycle management** (`AicpuThreadProcess`): Manages AICPU thread initialization, destruction, and supplementary notification; maintains the global thread list and read-write lock.
2. **Thread entry interfaces** (`aicpu_thread_kernel.h`): Declares `extern "C"` visible thread entry functions for runtime invocation.
3. **RTSQ completion polling daemon** (`RtsqPollCompletionDaemon`): A background thread periodically polls all AICPU threads' RTSQ completion events to advance CI; when the data-plane JFS watermark is reached or the SQ-full wait loop calls `AicpuDaemonService::Wake()`, the background thread is woken early, and an early-woken round (less than 10ms since the last full round) executes only time-sensitive tasks (this daemon).
4. **DPU thread device-side entity and queue namecard delivery** (`CpuDeviceThread` + `cpu_device_thread_registry`): Builds and registers the device-side entity for DPU threads by handle, and receives the queue namecard (SQ/CQ descriptors and notify addressing) and notify address updates delivered from the host side; the entity holds the SQ submitter, CQ descriptor and notify addressing, so the AICPU orchestration side submits SQEs by handle and the CQ daemon fetches the CQ by handle.

---

## Directory Description

```text
device/
├── CMakeLists.txt                              # Adds module source files to the base_comm_aicpu target
├── aicpu_thread_kernel.h                       # extern "C" thread entry declarations (RunAicpuThreadInit, etc.)
├── aicpu_thread_kernel.cc                      # Thread entry implementation, delegates to AicpuThreadProcess
├── aicpu_thread_process.h                      # Thread management class declaration (static methods + static members)
├── aicpu_thread_process.cc                     # Thread management implementation (Init/Destroy/BackgroundThread, DPU thread entity creation and destruction branches, indop handle fallback destroy via global registry)
├── aicpu_rtsq_poll_daemon.h                    # RTSQ polling daemon class declaration (singleton, inherits Hccl::DaemonFunc)
├── aicpu_rtsq_poll_daemon.cc                   # Call() implementation: iterate threads → PollCompletion
├── cpu_device_thread.h                         # DPU thread device-side entity declaration (CpuDeviceThread, MakeCpuDeviceThread)
├── cpu_device_thread.cc                        # Entity implementation: Thread protocol methods submit SQEs; namecard/notify backfill
├── cpu_device_thread_registry.h                # handle → entity registry declaration (Register/Find/Erase/Clear)
├── cpu_device_thread_registry.cc               # Registry implementation: global unordered_map + mutex
├── cpu_device_queue_namecard_restore_kernel.h  # Queue namecard delivery kernel entry declaration (RunDpuQueueNamecardRestore)
├── cpu_device_queue_namecard_restore_kernel.cc # Namecard delivery implementation: validates SQ/CQ descriptors, backfills entity by handle
├── cpu_device_notify_addr_update_kernel.h      # Notify address update kernel entry declaration (RunCpuThreadNotifyAddrUpdate)
├── cpu_device_notify_addr_update_kernel.cc     # Notify address update implementation: backfills entity notify addressing by handle
└── thread_entity_utils.h                       # ThreadEntity unwrapping (reads compatThreadHandle via offsetof)
```

**Position and dependency declaration**: **Layer Affiliation**: L3 (`base_comm/resources/comm_engine_res/threads/device/`); **Build Affiliation**: device-side `base_comm_aicpu` (`CMakeLists.txt` adds the module sources to `base_comm_aicpu`); **Dependency Headers**: `src/legacy/ascend950/framework/communicator/aicpu/daemon/aicpu_daemon_service.h`, `src/legacy/ascend950/framework/communicator/aicpu/daemon/daemon_func.h`, `src/legacy/ascend950/unified_platform/resource/stream/aicpu/stream_lite.h`, `src/base_comm/inc/comm_engine/thread/device/device_thread_pub.h`; **Upstream Callers**: AICPU runtime (`RunAicpuThread*` entries), `AicpuDaemonService` (the background thread invokes daemon `Call()`).

**Directory features**:

- Located in `base_comm/resources/comm_engine_res/threads/device/`, belongs to the L3 layer;
- `AicpuThreadProcess`'s static thread list `threads_` is iterated by `RtsqPollCompletionDaemon`;
- External dependencies: `aicpu_daemon_service.h` (daemon service), `stream_lite.h` (RTSQ access), `daemon_func.h` (base class);
- `cpu_device_thread_registry` provides handle → entity reverse lookup (the handle is the entity's device-side address; `dynamic_cast` on `Thread*` is unreliable on the device side, hence this explicit registry): the DPU thread entity is created and registered by the L2-side thread creation flow (created at L2), and destruction always goes through this module's `AicpuThreadProcess::AicpuThreadDestroy`, which erases the entry by handle idempotently (destroyed at L3); the queue namecard (SQ/CQ descriptors) stays on the entity itself — the registry only locates the entity;
- External dependencies (DPU entity): `cpu_device_sq_submitter.h` (SQ submitter), `dpu_sync_layout.h` (param-block layout contract shared by the host/device sides, located at `../cpu_thread/`).

---

## Interface Description

### AicpuThreadProcess

| Interface | Description |
|-----------|-------------|
| `static HcclResult InitThreads(ThreadMgrAicpuParam* param)` | Creates and registers AICPU threads and fills `compatThreadHandle` in the input `HcommThreadEntity` pointer array. |
| `static HcclResult AicpuThreadInit(ThreadMgrAicpuParam* param)` | Thread initialization entry (sets device, initializes threads, starts background thread). |
| `static HcclResult AicpuThreadDestroy(ThreadMgrAicpuParam* param)` | Reads `compatThreadHandle` from the input `HcommThreadEntity` pointer array and destroys specified threads; handles not in `threads_` (indop/exported-channel threads registered in the device global registry) are collected and destroyed outside the lock via `HcommThreadDestroy`, triggering process-level destroy callbacks (e.g., order Registry unregistration) with failures warning-only and skipped; stops background thread when thread list is empty. |
| `static HcclResult AicpuThreadSupplementNotify(ThreadMgrAicpuParam* param)` | Supplementary notification for threads. |
| `static const std::vector<std::shared_ptr<hccl::Thread>>& GetThreads()` | Returns the currently registered thread list (requires read lock). |
| `static std::shared_mutex& GetMutex()` | Returns the thread list read-write lock. |

### aicpu_thread_kernel.h (extern "C" entry points)

| Interface | Description |
|-----------|-------------|
| `RunAicpuIndOpThreadInit(void* args)` | Independent operator thread initialization entry. |
| `RunAicpuThreadInit(void* args)` | AICPU thread initialization entry, delegates to `AicpuThreadProcess::AicpuThreadInit`. |
| `RunAicpuThreadDestroy(void* args)` | AICPU thread destruction entry, delegates to `AicpuThreadProcess::AicpuThreadDestroy`. |
| `RunAicpuThreadSupplementNotify(void* args)` | Supplementary notification entry, delegates to `AicpuThreadProcess::AicpuThreadSupplementNotify`. |

### RtsqPollCompletionDaemon

| Interface | Description |
|-----------|-------------|
| `static RtsqPollCompletionDaemon& GetInstance()` | Returns the singleton reference. |
| `void Call() override` | Daemon cycle entry point: holds the `AicpuThreadProcess::GetMutex()` read lock while iterating `AicpuThreadProcess::GetThreads()`, calls `PollCompletion()` on each thread's RTSQ; a per-RTSQ `EXCEPTION_CATCH` logs and skips only that thread without affecting the rest; the outer `TRY_CATCH_PRINT_ERROR` catches all exceptions, logs only without rethrowing, the next tick retries automatically and the process does not exit. |
| `DaemonFuncType GetFuncType() const override` | Returns `DAEMON_FUNC_TYPE_TIME_SENSITIVE` (time-sensitive): only tasks of this type run in an early-woken round triggered by the data-plane watermark. |

### Daemon Registration and Unregistration

| Timing | Caller | Operation |
|--------|--------|-----------|
| Thread initialization | `AicpuThreadProcess::InitBackGroundThread(userDevId)` | ①esched attach (local devid converted via `drvGetLocalDevIDByHostDevID`; on success records `bgEschedAttached_`/`bgEschedDevId_`) ② register daemons: `AicpuDaemonService::Register(&ExceptionHandle::GetInstance())`, `AicpuDaemonService::Register(&RtsqPollCompletionDaemon::GetInstance())` |
| Last thread destruction | `AicpuThreadProcess::StopBackGroundThread()` | ① esched teardown notify to host (`HcommEschedNotifyHost`) + esched detach (strictly 1:1 with attach, executed only when `bgEschedAttached_` is true) ② unregister daemons: `AicpuDaemonService::Unregister(&ExceptionHandle::GetInstance())`, `AicpuDaemonService::Unregister(&RtsqPollCompletionDaemon::GetInstance())` |

After registration, `AicpuDaemonService::ServiceRun` periodically calls `Call()` in a background thread. The background thread is started by `StartMC2MaintenanceThread` (runtime weak symbol), shared across multiple Daemons.

When the data-plane `UbConnLite::MakeSureAvailableSpace` reaches the JFS watermark (`sqDepth_ * JFS_WAKE_WATERMARK_RATIO`, default 0.5), it directly calls `AicpuDaemonService::GetInstance().Wake()` (merged-semaphore semantics) to wake the background thread early; a woken round less than 10ms since the last full round executes only tasks with `GetFuncType() == DAEMON_FUNC_TYPE_TIME_SENSITIVE` (this daemon), while other daemons keep the 10ms full-round cadence. In the SQ-full wait loop, the data plane also calls `AicpuDaemonService::GetInstance().Wake()` to wake the background thread early and refresh CI.

### cpu_device_thread.h (DPU thread device-side entity)

`CpuDeviceThread` is the device-side entity of a DPU thread; its host-side counterpart is the thin-shell `CpuThread`, and the two sides are paired by the `threadType` in the delivered param block. The Thread protocol surface keeps the same value conventions as the host-side `CpuThread` (no device stream / direct notify operations).

| Interface | Description |
|-----------|-------------|
| `HcclResult MakeCpuDeviceThread(ThreadType threadType, const char* commId, int32_t deviceLogicId, uint32_t deviceType, bool& isCpuDeviceThread, std::shared_ptr<hccl::Thread>& outThread)` | Routes by the param block's `threadType`: for non-`THREAD_TYPE_CPU`, returns success with `isCpuDeviceThread == false` and the caller follows the original `AicpuTsThread` path; otherwise builds the entity and registers it into the registry, with `outThread` guaranteed non-null; build failures must be propagated directly — falling back to the original path would create an entity of the wrong type. |
| `void SetQueueNamecard(const QueueDescriptor& sqDesc, const QueueDescriptor& cqDesc, uint32_t notifyNum, uint64_t notifyHostAddr, uint64_t notifyDevAddr, const uint32_t* notifyIds)` | Queue namecard backfill: initializes the SQ submitter, saves the CQ descriptor, notify addressing and the id table, and marks `namecardReady_` only on success; if SQ submitter initialization fails, the namecard is not marked ready. |
| `void UpdateNotifyInfo(uint32_t notifyNum, uint64_t notifyHostAddr, uint64_t notifyDevAddr, const uint32_t* notifyIds)` | Backfills the new capacity, host/device-side notify addressing and the id table after notify expansion. |
| `HcclResult GetDfxNotifyId(uint32_t notifyIdx, uint32_t& notifyId) const` | Reads the DFX identifier of a notify from the id table by index; the table is carried by the host side in the param block, and the id does not share its source with hardware notify ids. |

### cpu_device_thread_registry.h (handle → entity registry)

The `handle` is the entity's device-side address; the queue namecard stays on the entity itself — this registry only locates the entity by handle.

| Interface | Description |
|-----------|-------------|
| `void RegisterCpuDeviceThread(ThreadHandle handle, std::shared_ptr<hccl::CpuDeviceThread> entity)` | Registers the entity by handle; duplicate registration of the same handle logs an error without overwriting. |
| `std::shared_ptr<hccl::CpuDeviceThread> FindCpuDeviceThread(ThreadHandle handle)` | Looks up the entity by handle: returns the entity on hit (holding a reference so it cannot be pulled away by the destroying side during the call), or `nullptr` if not registered. |
| `bool EraseCpuDeviceThread(ThreadHandle handle)` | Removes the registration by handle; returning true means the handle was indeed a registered DPU thread (the destroyer skips the AICPU thread container lookup accordingly). |
| `void ClearCpuDeviceThread()` | Clears the registry (currently used by UT cleanup). |

### Device kernel entries (extern "C", launched by name from the host side)

Launched by the host side (`AicpuThreadLaunchMgr::CpuQueueNamecardLaunch`/`CpuNotifyAddrUpdateLaunch`) via `AicpuAclKernelLaunch`, resolving the function handle by name and synchronizing until completion.

| Interface | Description |
|-----------|-------------|
| `uint32_t RunDpuQueueNamecardRestore(void* args)` | Queue namecard delivery entry (param block `DpuQueueNamecardParam`, followed by `notifyNum` notify ids): validates the SQ/CQ descriptors and the handle, looks up the entity by `threadHandle`, and backfills the namecard (`SetQueueNamecard`); an unregistered entity (race between thread destruction and delivery) only logs a warning and returns success. |
| `uint32_t RunCpuThreadNotifyAddrUpdate(void* args)` | Notify address update entry (param block `CpuThreadNotifyAddrUpdateParam`, also followed by the notify id table): validates that handle/capacity/addresses are non-zero, looks up the entity by `threadHandle`, and backfills the new notify addressing and id table (`UpdateNotifyInfo`); an unregistered entity is an error. |

### device_thread_pub.h (device-side thread C interface family)

Declared in `comm_engine/thread/device/device_thread_pub.h`, implemented in `thread.cc`. The host side (without `CCL_KERNEL_AICPU` defined) uniformly returns `HCOMM_E_NOT_SUPPORT`; the device-side (with `CCL_KERNEL_AICPU` defined) error-code contract is as follows:

| Interface | Description |
|-----------|-------------|
| `HcommResult HcommThreadCreateAicpu(const char* uniqueId, size_t uniqueIdLen, ThreadHandle* handle)` | Creates and initializes an AICPU thread, registers it in the global thread table, and returns the handle. Null `uniqueId`/`handle` returns `HCOMM_E_PTR`; a thread `Init` failure propagates its return code. |
| `HcommResult HcommThreadFillEntityRtsq(ThreadHandle handle, HcommThreadEntity* entity)` | Refreshes the RTSQ runtime snapshot in a preallocated `ThreadEntity`. Null `entity` returns `HCOMM_E_PTR`; `handle==0` returns `HCOMM_E_PARA`; unregistered handle returns `HCOMM_E_NOT_FOUND`; non-`AicpuTsThread` handle type returns `HCOMM_E_PTR`. |
| `HcommResult HcommThreadUnwrapHandle(ThreadHandle* handle)` | Unwraps the handle in place to `compatThreadHandle`. The caller checks for a zero result. A null `handle` returns `HCOMM_E_PTR`; the input must be a valid entity address because unwrapping dereferences it (a zero handle is not intercepted). |
| `HcommResult HcommThreadGetStreamLite(ThreadHandle handle, void** streamLite)` | Queries the `StreamLite` pointer associated with a thread. Null `streamLite` out-param returns `HCOMM_E_PTR`; `handle==0` returns `HCOMM_E_PARA`; unregistered handle returns `HCOMM_E_NOT_FOUND`; null `StreamLite` returns `HCOMM_E_PTR`. |
| `HcommResult HcommThreadIsFakeDeviceRes(ThreadHandle handle, bool* isFake)` | Queries whether a thread is a GE-exported stub thread. Null `isFake` out-param returns `HCOMM_E_PTR`; `handle==0` returns `HCOMM_E_PARA`; unregistered handle returns `HCOMM_E_NOT_FOUND`. |
| `HcommResult HcommThreadSetStatus(ThreadHandle handle, ThreadStatus status)` | Sets the AICPU TS thread status (taskexception sets `THREAD_EXCEPTION` on detecting an error CQE; one-way, no reset path). `handle==0` returns `HCOMM_E_PARA`; unregistered handle returns `HCOMM_E_NOT_FOUND`; non-`AicpuTsThread` handle type returns `HCOMM_E_PTR`. |
| `HcommResult HcommThreadRegisterCacheCallback(ThreadHandle handle)` | Registers the RTSQ task cache callback. `handle==0` returns `HCOMM_E_PARA`; unregistered handle returns `HCOMM_E_NOT_FOUND`; non-`AicpuTsThread` handle type returns `HCOMM_E_PTR`. |
| `HcommResult HcommThreadDestroy(ThreadHandle handle)` | Destroys a thread and removes it from the global table. `handle==0` returns `HCOMM_E_PARA`; unregistered handle (`erase==0`) returns `HCOMM_E_NOT_FOUND`. |
| `HcommResult HcommThreadRegisterDestroyCallback(HcommThreadDestroyCallback callback)` | Registers a process-level destroy callback (single slot; a later registration overwrites the previous one). |

**Error-code semantics**: Interfaces that resolve handles via the `GetThreadByHandle` helper (`FillEntityRtsq`/`GetStreamLite`/`IsFakeDeviceRes`/`SetStatus`/`RegisterCacheCallback`) uniformly return `HCOMM_E_PARA` (invalid parameter) for `handle==0` and `HCOMM_E_NOT_FOUND` (resource not found) for an unregistered handle. Although `Destroy` does not go through `GetThreadByHandle` (it performs `erase` rather than `find`), its `handle==0` and unregistered error codes are aligned with the above.

---

## Call Cycle

```mermaid
sequenceDiagram
    autonumber
    participant Runtime as Runtime
    participant Kernel as aicpu_thread_kernel
    participant TP as AicpuThreadProcess
    participant Svc as AicpuDaemonService
    participant Daemon as RtsqPollCompletionDaemon
    participant DP as Data Plane (UbConnLite)
    participant Rtsq as RtsqBase

    rect rgb(230, 245, 255)
    Note over Runtime, TP: Thread initialization phase
    Runtime->>Kernel: RunAicpuThreadInit(args)
    Kernel->>TP: AicpuThreadInit(param)
    TP->>TP: InitThreads(param) [write lock]
    TP->>Svc: Register(&RtsqPollCompletionDaemon::GetInstance())
    TP->>Svc: StartMC2MaintenanceThread(ServiceRun, ...)
    end

    rect rgb(230, 255, 230)
    Note over Daemon, Rtsq: Background thread periodic invocation
    loop Each Daemon cycle
    alt Full round (>= 10ms since last full round)
    Svc->>Daemon: Call()
    else Early-woken round (< 10ms since last full round)
    Note over Svc, Daemon: Only tasks with GetFuncType()==DAEMON_FUNC_TYPE_TIME_SENSITIVE run
    Svc->>Daemon: Call()
    end
    Daemon->>TP: GetThreads() [shared_lock]
    loop Each AICPU thread
    Daemon->>Rtsq: GetRtsq()
    Daemon->>Rtsq: PollCompletion()
    end
    end
    end

    rect rgb(255, 245, 220)
    Note over DP, Daemon: Data-plane watermark early wake and SQ-full wait-loop wake
    DP->>Svc: AicpuDaemonService::GetInstance().Wake() [merged semaphore]
    Svc->>Daemon: Early-woken round runs only time-sensitive Call()
    DP->>Svc: AicpuDaemonService::GetInstance().Wake() [SQ-full wait loop early wake]
    Svc->>Daemon: Early-woken round runs only time-sensitive Call()
    Daemon->>Rtsq: PollCompletion()
    end

    rect rgb(255, 230, 230)
    Note over Runtime, TP: Thread destruction phase
    Runtime->>Kernel: RunAicpuThreadDestroy(args)
    Kernel->>TP: AicpuThreadDestroy(param) [write lock]
    alt threads_ is empty
    TP->>Svc: Unregister(&RtsqPollCompletionDaemon::GetInstance())
    end
    end
```

---

## Usage Constraints

| Category | Constraint |
|----------|------------|
| **Platform dependency** | Background thread only enabled on `DEV_TYPE_950` / `DEV_TYPE_960` devices (checked in `AicpuThreadInit`). |
| **Threading model** | Daemon `Call()` executes in the background thread started by `StartMC2MaintenanceThread`, separated from data-plane threads. |
| **Exception containment** | The `PollCompletion` chain inside `Call()` (e.g., hal query failure in `QuerySqHead -> QuerySqStatusByType`) may THROW; a per-RTSQ `EXCEPTION_CATCH` logs and skips only that thread while the rest continue polling; the outer `TRY_CATCH_PRINT_ERROR` catches all remaining exceptions, logs only without rethrowing, the background thread keeps running and the next tick retries automatically. |
| **Wake and cadence** | Data-plane watermark early wake and SQ-full wait-loop wake (`AicpuDaemonService::Wake`, merged-semaphore semantics) execute only tasks with `GetFuncType() == DAEMON_FUNC_TYPE_TIME_SENSITIVE` (this daemon); full rounds (including non-time-sensitive daemons) keep the 10ms cadence anchored at `lastFullRoundTime_`. |
| **Concurrency safety** | `AicpuThreadProcess::mutex_` (`shared_mutex`) protects `threads_`; `Call()` holds the read lock during iteration, and `Init/Destroy` hold the write lock during modification. |
| **Background thread start/stop** | `InitBackGroundThread` is guarded by `daemonFuncRegistered_`, idempotent; the first execution performs esched attach (local dev id sourced the same way as the CheckExceptionCqe exception path: the thread StreamLite's host-delivered phyId converted via `drvGetLocalDevIDByHostDevID`, falling back to the userDevId when no usable stream exists), and sets `bgEschedAttached_` only on real attach success. `StopBackGroundThread`, at last-thread destruction: esched teardown notify + esched detach (using `bgEschedDevId_` cached at init, strictly 1:1 with attach) + Daemon unregistration; does not stop the background thread itself (managed by runtime). |
| **Layer attribution** | L3 (`base_comm`), symmetric with the L2-layer `CollRtsqPollCompletionDaemon`; the difference is the source of thread enumeration (`AicpuThreadProcess` vs `CollCommAicpuMgr`). |
| **Dependency direction** | Depends on `legacy/ascend950` headers `daemon/aicpu_daemon_service.h`, `daemon/daemon_func.h`, `unified_platform/resource/stream/aicpu/stream_lite.h` and `base_comm/inc` header `comm_engine/thread/device/device_thread_pub.h`, complying with layered dependency direction constraints. |
| **DPU entity resources** | `CpuDeviceThread` holds no device stream resources (no `StreamLite`/`pImpl_`/`Rtsq`); the constructor sets `fakeDeviceRes_` immediately, and resource registration and task submission are uniformly intercepted and skipped by this flag, sharing the same policy as GE ordering stub threads (see `SetFakeDeviceRes` in `thread.h`); DFX registration in `InitThreads` is skipped via `IsFakeDeviceRes()`. |
| **DPU local primitives** | Single-argument `LocalNotifyRecord(notifyId)`/`LocalNotifyWait(notifyId)` and `LocalReduce` are unsupported and return `HCCL_E_NOT_SUPPORT`; cross-thread notify, notify wait with timeout, channel-level primitives and local copy are converted to SQEs and submitted to the DPU via the SQ submitter. |
| **DPU namecard timing** | `IsNamecardReady()` returning false means the queue kernel has not been launched yet and consumers must spin idle; if SQ submitter initialization fails, the namecard is not marked ready, with no recovery path. |
| **DPU queue descriptor validation** | `RunDpuQueueNamecardRestore` requires the CQ depth to be the constant single slot (`DPU_CQ_DEPTH = 1`), SQ/CQ `elemSize` to match `DPU_SQE_SIZE`/`DPU_CQE_SIZE` (both 64), and SQ `depth` to be non-zero and a power of two; violations fail the delivery. |
| **DPU kernel entry alignment** | The two device kernel entries are resolved by name on the host side (the symbols are not linked on the host side); the entry names must match the `ccl_kernel.ini` section names and the `.map` whitelist in all three places — any mismatch only reports "function resolution failure" at Release runtime. |
