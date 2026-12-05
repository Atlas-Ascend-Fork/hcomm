# Esched Event Listener Module Description

---

## Function Description

This module lives in `base_comm/dfx/esched_listener/` (L3 layer) and provides host-side esched event listening: it receives exception/teardown events delivered cross-device from the device side and dispatches them to registered callback consumers (hixl, etc.).

Core capabilities:
1. **Event reception** (`ListenerLoop`): a resident single thread performs bounded waits on waitEvent, receives all events delivered by devices to the hostId, and routes them by subevent.
2. **Callback dispatch** (`HandleExceptionEvent`): assembles the compact `HcommExceptionInfo` (header plus thread/taskId/retCode/deviceId; header carries magicWord/version/size for ABI validation), snapshots the callback table, releases the lock, then invokes callbacks.
3. **Lifecycle management** (`OnHostThreadAlloc` / `OnHostThreadFree` / `HandleTearDownEvent`): the first `HcommThreadAlloc` brings the listener up (attach + createGrp + subscribe + start thread) and increments the device thread count; when a teardown event arrives, the listener stops only if all device counts are zero, and is restarted by the next alloc after reclamation. The stop criterion trusts only the host-side synchronous count (teardown events carry no session generation; late events with count > 0 are identified as stale and ignored).
4. **Public API** (`HcommExceptionRegisterCallback` / `HcommExceptionUnregisterCallback`): host-side registration/unregistration of exception callbacks.

---

## Directory Description

```text
esched_listener/
├── CMakeLists.txt           # Adds the module source file to the hcomm_base_obj target
├── esched_listener.h        # Listener singleton class declaration (Register/Unregister/OnHostThreadAlloc/OnHostThreadFree/Deinit)
└── esched_listener.cc       # Listener implementation (SDK-header direct calls + hrt wrappers, thread start/stop, event routing and dispatch)
```

**External dependencies**:
- `ascend_hal.h` (driver SDK, delivered by runtime): esched driver symbol declarations; subscribe/wait/getHostID are invoked directly as weak symbols with null-check degradation
- `adapter/adapter_hal.h` (legacy platform): attach/dettach/createGrp go through the `hrtHalEsched*` dlopen wrappers
- `hcomm_exception.h` (include/): shared public API header (host/device same-name different-implementation; unified struct and callback type definitions)
- `esched_event_pub.h` (base_comm/dfx): bilateral event contract (message structure, constants)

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

```mermaid
stateDiagram-v2
    [*] --> Idle: initial
    Idle --> Running: OnHostThreadAlloc<br/>(first alloc: attach + createGrp + subscribe + start thread)
    Running --> Running: OnHostThreadAlloc / OnHostThreadFree<br/>(increment/decrement device thread counts)
    Running --> Stopped: HandleTearDownEvent<br/>(all device counts reach zero, stop immediately)
    Stopped --> Running: OnHostThreadAlloc<br/>(restart after reclamation)
    Running --> [*]: Deinit<br/>(process exit path)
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
| `callbacks_` | listener private | Callback table (manipulated by Register/Unregister; snapshot-then-unlock dispatch) |
| `DeviceThreadRegistry` | module-level (one per device) | handle registration and thread count in one table (RegisterHandles/UnregisterHandles/GetCount, maintained synchronously by alloc/free hooks; non-AI CPU threads are never registered and are skipped, so engine filtering is implicit; serves as the stop criterion, late teardown events with count > 0 are identified as stale and ignored) |
| `listenerThread_` | listener private | Listener thread (prctl name `Hccl_Esched_Listener`) |
| `running_` | listener private | `std::atomic<bool>` (acquire/release, controls the thread loop) |
| `listenerStarted_` | listener private | Listener thread registration flag (paired with reclamation) |
| driver esched symbols | SDK header / legacy wrappers | subscribe/wait/getHostID invoked directly as weak symbols with null checks; attach/dettach/createGrp via the `hrtHalEsched*` dlopen wrappers |

---

## Interface Description

| Interface | Signature | Description |
|---|---|---|
| `HcommExceptionRegisterCallback` | `HcommResult(cb, userData)` | Register a callback (idempotent; same cb only refreshes userData); returns `HCOMM_E_NOT_SUPPORT` when the esched channel is known unavailable (`eschedFatal_` latched, caller falls back to device side); the first call (before listener startup) always succeeds — the degradation signal is only visible on subsequent calls |
| `HcommExceptionUnregisterCallback` | `HcommResult(cb)` | Unregister a callback |
| `EschedEventListener::OnHostThreadAlloc` | `void(userDevId, threadNum, threads)` | Host-side thread allocation hook (registers handles and increments the count after HcommThreadAlloc succeeds) |
| `EschedEventListener::OnHostThreadFree` | `void(userDevId, threads, threadNum)` | Host-side thread release hook (before HcommThreadFree launches the destroy kernel, decrements the count by handle-table lookup) |
| `EschedEventListener::Deinit` | `HcclResult()` | Stop the listener on the process exit path (join outside the lock) |

---

## Limitations and Degradation

1. **esched symbols missing**: in legacy environments without esched extension symbols, weak references resolve to null, `StartListenerLocked` returns `HCOMM_E_NOT_SUPPORT` and sets `eschedFatal_` (never restarted within this process; subsequent `Register` calls return `HCOMM_E_NOT_SUPPORT`). The first `Register` (before listener startup) always succeeds; callers needing early detection should probe again after the first `HcommThreadAlloc`. `CreateGrp` returning 66 (group already exists) is tolerated idempotently.
2. **No platform gating**: this module (Register/listener start-stop) performs no product-generation checks; the `HcommThreadAlloc` hook only distinguishes engine type. Non-esched environments (e.g. Atlas A2 series and earlier products) degrade naturally: at the first `HcommThreadAlloc`, weak-symbol null checks cause listener startup to fail and set `eschedFatal_`; subsequent `Register` calls return `HCOMM_E_NOT_SUPPORT` (caller can fall back to device-side registration; the first `Register` before listener startup always succeeds). Attach/subscribe failures set `eschedFatal_`: the listener is never started again within this process, and subsequent `Register` calls return `HCOMM_E_NOT_SUPPORT`. The platform difference of the event source is on the device side: the CQE-detection background thread is only enabled on `DEV_TYPE_950`/`960` (see the threads/device module); earlier-generation products deliver no events and the host listener idles until teardown.
3. **createGrp residue**: the stop path only detaches without destroying the group; restart relies on the `DRV_ERROR_GROUP_EXIST` (66) tolerance.
4. **waitEvent exits on first error**: on any error code other than timeout/no-event, the thread exits immediately (detach + loop exit) and sets `eschedFatal_`; it is never restarted within this process.
5. **Per-event anomaly tolerance**: events with msg_len mismatch or copy failure are dropped and listening continues (only the first failure logs an ERROR, avoiding excessive logging or false channel failure detection on malformed events); channel-level waitEvent errors remain fatal.
6. **Concurrency safety**: callback dispatch uses a snapshot (unlocked after snapshot, so Register/Unregister inside callbacks never deadlock); `running_` acquire/release guarantees thread-safe start/stop.
