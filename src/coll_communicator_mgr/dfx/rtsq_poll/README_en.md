# CollRtsqPollCompletionDaemon RTSQ Completion Polling Daemon Module Description

---

## Function Description

`CollRtsqPollCompletionDaemon` is the AICPU RTSQ completion polling daemon module of HCOMM under the `coll_communicator_mgr/dfx/rtsq_poll/` path (L2 layer), used for **periodically polling the RTSQ completion events of all AICPU Streams associated with collective communication domains (Communicators) during runtime, via a background thread, to advance the CI (Consumer Index)**.

Core capabilities:

1. **Enumerate communication domains**: Obtains all registered `CollCommAicpu` instances via `CollCommAicpuMgr::GetAllComms`.
2. **Status filtering**: Skips communication domains in `INVALID` and `SUSPENDING` states, only polls active communication domains.
3. **Thread-level polling**: For each communication domain's `CommEngineResAicpuMgr`, iterates all AICPU threads, obtains the `StreamLite`'s `RtsqBase`, and calls `PollCompletion()` to advance CI.
4. **Read-write lock protection**: Uses two-level read locks (`CollCommAicpuMgr`'s `shared_mutex` and `CommEngineResAicpuMgr`'s `ThreadMutex`) to ensure that communication domains and thread lists are not concurrently modified during polling.
5. **Time-sensitive marking and watermark early wake**: `GetFuncType()` returns `DAEMON_FUNC_TYPE_TIME_SENSITIVE`; when the data-plane JFS watermark is reached, it directly calls `AicpuDaemonService::GetInstance().Wake()` to wake the background thread early, and a woken round less than 10ms since the last full round executes only time-sensitive tasks (this daemon); in the SQ-full wait loop, the data plane also calls `AicpuDaemonService::GetInstance().Wake()` to wake the background thread early and refresh CI.

The module belongs to the DFX (Design For X) category and is the L2-layer entry point for the AICPU software CI polling mechanism.

---

## Directory Description

```text
rtsq_poll/
├── CMakeLists.txt                          # Top-level build script, only add_subdirectory(aicpu)
└── aicpu/
    ├── CMakeLists.txt                      # Adds coll_rtsq_poll_completion_daemon.cc to the ccl_kernel target
    ├── coll_rtsq_poll_completion_daemon.h  # Class declaration (singleton, inherits Hccl::DaemonFunc)
    └── coll_rtsq_poll_completion_daemon.cc  # Call() implementation: enumerate domains → enumerate threads → PollCompletion
```

**Position and dependency declaration**: **Layer Affiliation**: L2 (`coll_communicator_mgr/dfx/rtsq_poll/`); **Build Affiliation**: device-side `ccl_kernel` (`aicpu/CMakeLists.txt` adds `coll_rtsq_poll_completion_daemon.cc` to `ccl_kernel`); **Dependency Headers**: `src/legacy/ascend950/framework/communicator/aicpu/daemon/daemon_func.h`, `src/legacy/ascend950/unified_platform/resource/stream/aicpu/stream_lite.h` and `src/coll_communicator_mgr/communicator/device/coll_comm_aicpu_mgr.h`; **Upstream Callers**: `AicpuDaemonService` (registered by `CollCommAicpuMgr::InitBackGroundThread`, invoked periodically by the background thread via `Call()`).

**Directory features**:

- Located in `coll_communicator_mgr/dfx/rtsq_poll/`, belongs to L2-layer DFX functionality;
- Singleton instance registered to `AicpuDaemonService` via `CollCommAicpuMgr::InitBackGroundThread`;
- External dependencies: `daemon_func.h` (base class), `coll_comm_aicpu_mgr.h` (communication domain manager), `stream_lite.h` (RTSQ access).

---

## Interface Description

### Public Interfaces

| Interface | Description |
|-----------|-------------|
| `static CollRtsqPollCompletionDaemon& GetInstance()` | Returns the singleton reference. |
| `void Call() override` | Daemon cycle entry point: iterates all active communication domains' AICPU threads, calls `PollCompletion()` on each thread's RTSQ; a per-RTSQ `EXCEPTION_CATCH` logs and skips only that thread without affecting the rest; the outer `TRY_CATCH_PRINT_ERROR` catches all exceptions, logs only without rethrowing, the next tick retries automatically and the process does not exit. |
| `DaemonFuncType GetFuncType() const override` | Returns `DAEMON_FUNC_TYPE_TIME_SENSITIVE` (time-sensitive): only tasks of this type run in an early-woken round triggered by the data-plane watermark. |

### Daemon Registration and Unregistration

| Timing | Caller | Operation |
|--------|--------|-----------|
| Communication domain initialization | `CollCommAicpuMgr::InitBackGroundThread(devId)` | `AicpuDaemonService::Register(&CollRtsqPollCompletionDaemon::GetInstance())` |

After registration, `AicpuDaemonService::ServiceRun` periodically calls `Call()` in a background thread. The background thread is started by `StartMC2MaintenanceThread` (runtime weak symbol), shared across multiple Daemons.

When the data-plane `UbConnLite::MakeSureAvailableSpace` reaches the JFS watermark (`sqDepth_ * JFS_WAKE_WATERMARK_RATIO`, default 0.5), it directly calls `AicpuDaemonService::GetInstance().Wake()` (merged-semaphore semantics) to wake the background thread early; a woken round less than 10ms since the last full round executes only tasks with `GetFuncType() == DAEMON_FUNC_TYPE_TIME_SENSITIVE` (this daemon), while other daemons keep the 10ms full-round cadence. In the SQ-full wait loop, the data plane also calls `AicpuDaemonService::GetInstance().Wake()` to wake the background thread early and refresh CI.

> **Note**: This module has no explicit `Unregister` call; the Daemon lifecycle matches the process lifecycle.

---

## Call Cycle

```mermaid
sequenceDiagram
    autonumber
    participant Mgr as CollCommAicpuMgr
    participant Svc as AicpuDaemonService
    participant Daemon as CollRtsqPollCompletionDaemon
    participant Comm as CollCommAicpu
    participant Thread as AICPU Thread
    participant DP as Data Plane (UbConnLite)
    participant Rtsq as RtsqBase

    rect rgb(230, 245, 255)
    Note over Mgr: Communication domain initialization phase
    Mgr->>Svc: Register(&CollRtsqPollCompletionDaemon::GetInstance())
    Mgr->>Svc: StartMC2MaintenanceThread(ServiceRun, ...)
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
    Daemon->>Mgr: GetAllComms(aicpuCommInfo) [shared_lock]
    loop Each active communication domain
    Daemon->>Comm: GetCommEngineResMgr()
    Daemon->>Comm: GetAllThread() [shared_lock]
    loop Each AICPU thread
    Daemon->>Thread: GetStreamLitePtr()
    Daemon->>Rtsq: GetRtsq()
    Daemon->>Rtsq: PollCompletion()
    end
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
```

---

## Usage Constraints

| Category | Constraint |
|----------|------------|
| **Platform dependency** | Only enabled on `DEV_TYPE_950` / `DEV_TYPE_960` devices (determined by `CollCommAicpuMgr::InitBackGroundThread` invocation timing). |
| **Threading model** | Daemon `Call()` executes in the background thread started by `StartMC2MaintenanceThread`, separated from data-plane threads. |
| **Exception containment** | The `PollCompletion` chain inside `Call()` (e.g., hal query failure in `QuerySqHead -> QuerySqStatusByType`) may THROW; a per-RTSQ `EXCEPTION_CATCH` logs and skips only that thread while the rest continue polling; the outer `TRY_CATCH_PRINT_ERROR` catches all remaining exceptions, logs only without rethrowing, the background thread keeps running and the next tick retries automatically. |
| **Wake and cadence** | Data-plane watermark early wake and SQ-full wait-loop wake (`AicpuDaemonService::Wake`, merged-semaphore semantics) execute only tasks with `GetFuncType() == DAEMON_FUNC_TYPE_TIME_SENSITIVE` (this daemon); full rounds (including non-time-sensitive daemons) keep the 10ms cadence anchored at `lastFullRoundTime_`. |
| **Concurrency safety** | Protected by two-level read locks: `CollCommAicpuMgr`'s `shared_mutex` (domain-level) and `CommEngineResAicpuMgr`'s `ThreadMutex` (thread-level), ensuring lists are not modified during iteration. |
| **Status filtering** | Communication domains in `INVALID` and `SUSPENDING` states are skipped. |
| **Layer attribution** | L2 (`coll_communicator_mgr`), symmetric with the L3-layer `RtsqPollCompletionDaemon`; the difference is the source of communication domain enumeration (`CollCommAicpuMgr` vs `AicpuThreadProcess`). |
| **Dependency direction** | Depends on `legacy/ascend950` headers `daemon/daemon_func.h`, `unified_platform/resource/stream/aicpu/stream_lite.h` and L2 header `communicator/device/coll_comm_aicpu_mgr.h`, complying with layered dependency direction constraints. |
