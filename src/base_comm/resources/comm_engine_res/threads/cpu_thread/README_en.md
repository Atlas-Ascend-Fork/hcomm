# Host DPU (cpu_thread) Module Description

---

## Function Description

This module is located at `base_comm/resources/comm_engine_res/threads/cpu_thread/` (L3 layer), providing the resource model and execution segment of the host-side DPU thread:

- **Thread objects** (`CpuThread` / `CpuThreadBase`): held by the host, destroyed with the communication domain; responsible for shared memory allocation, kernel launch and the terminate handshake.
- **Queue execution segment** (`CpuTaskPipe` + `CpuDeviceSqSubmitter`): one instance per communication domain, holding both SQ (fetch task) and CQ (receipt); the host side submits SQEs, the kernel side polls and executes.
- **Legacy channel** (`legacy_dpu_thread/`): the task service channel, delivered over a shared-memory request/response model.
- **DFX outlets**: task identity is carried through with the SQE; the reporting implementation is injected by the upper layer, so this module does not depend on `coll_communicator_mgr`.

---

## Directory Description

```text
cpu_thread/
├── cpu_thread_base.h/.cc                       # Thread base class: XPU context switching, kernel launch, terminate handshake
├── cpu_thread.h/.cc                            # Host-side DPU thread: shared memory, notify id table, CpuTaskPipe creation and launch
├── cpu_task_pipe.h/.cc                         # SQ/CQ queue execution segment: poll and execute, write receipts, failure trail, DFX reporting
├── cpu_abort_flag.h/.cc                        # Thread-local registration and query of the abort flag, checked by data-plane poll points
├── cpu_device_sq_submitter.h                   # Header-only: SQ producer side; assigns taskId, waits for room, writes the slot, publishes pi
├── cpu_queue_kernel_entrance.h/.cc             # Queue polling kernel entry (RunDpuRpcSrvLaunchNew)
├── dpu_sync_layout.h                           # SQ/CQ shared-memory layout contract (shared by host / kernel / device)
├── dpu_queue_copy.h                            # SQ/CQ element copy (fixed-size load/store)
└── legacy_dpu_thread/                          # Legacy task service channel
    ├── legacy_dpu_thread.h/.cc                 # Legacy entity: DPUTAG shared memory and kernel launch
    ├── task_service.h/.cc                      # Task service: reads tasks by shared-memory flag, executes, reports
    ├── dpu_kernel_entrance.h/.cc               # Legacy kernel entry
    ├── dpu_shmem_mgr.h/.cc                     # Shared-memory allocation and host/device address translation
    ├── dpu_types.h                             # Legacy control header layout
    └── ccl_dpu.ini                             # Kernel entry name registration
```

**Directory characteristics**:

- `cpu_task_pipe.cc` is compiled into both `ccl_dpu` (kernel side) and the host-side target — one source, built twice.
- `cpu_abort_flag.cc` is compiled into the host-side target only; `SetCpuAbortFlag`/`UnsetCpuAbortFlag` are exported via `hcomm.map` and resolved by the `ccl_dpu` side main loop at load time. The thread-local registration exists only once; compiling it into both libraries would leave the query side always reading null.
- `dpu_sync_layout.h` is a contract shared by host / kernel / device; everything in it is fixed-size POD with `static_assert`.
- This directory does not include any header from `coll_communicator_mgr`; DFX reporting is injected through plain POD structures.

---

## Key Mechanisms

### 1. SQ/CQ queue

- **SQ producer side** (`CpuDeviceSqSubmitter`, host side): assigns `taskId`, waits for room (`WaitRoom`), writes the whole slot, then release-stores `pi`. On ring-full it first flushes the calling thread's pending batch (which depends on the calling thread's `LaunchContext`, i.e., the batch launch context); the wait limit is the per-op `fullTimeout` (0 means no limit).
- **SQ consumer side** (`CpuTaskPipe::RunLoop`, kernel side): acquire-loads `pi`/`ci`, takes the slot, executes, and release-stores `ci` on success.
- **CQ**: written only on failure, single slot (`DPU_CQ_DEPTH == 1`); a full CQ drops the event and logs a warning.
- **Failure trail**: on failure the `taskId`/`streamId`/`opIndex`/`errCode` are stored into the err fields of `DpuCqMeta` — the CQE is consumed by the AICPU-side guard, while the metadata stays readable.
- **Layout selected by connect type** (`dpu_sync_layout.h` / `CpuThread::InitQueueShmem`): `HrtHalGetDeviceInfo` reads `INFO_TYPE_HD_CONNECT_TYPE`; UB uses `DPU_TAG_LAYOUT_UB` (SQ depth 65536, compact layout: 4KB Meta + 4MB elements + 4KB CQ Meta + 64B CQE, layout footprint 4202560B, allocation size rounded up to 4K = 4206592B), other links (PCIE) use `DPU_TAG_LAYOUT_PCIE` (SQ depth 1024, legacy 2×128KB halves, 256KB in total). The half sizes and depth come from `DpuTagLayoutSpec`.

### 2. DFX reporting injection

This module does not know the DFX implementation; it only exposes outlets:

| Outlet | Injected by | Purpose |
|---|---|---|
| `CpuTaskPipe::SetDfxReporter(TaskDfxReporter)` | `ThreadMgr` (at thread acquire) | Time source and reporting for thread-level tasks |
| `TaskDfxReporter::report` | the callback injected by `CollComm::InitThreadTaskDfxReporter` | Enqueue a single task |
| `TaskDfxReporter::reportAll` | same as above | Batch export of enqueued tasks: flushed once after a successful completion record, after abort clears the SQ, and before kernel exit (incremental, no duplicates) |
| `TaskDfxReporter::getChannelDfxId` | same as above | Returns the DFX-mapped stream id for a channel handle (not `TaskParam::reportDfxId`); `TASK_DFX_INVALID_STREAM_ID` when unmapped |
| `TaskDfxReporter::convertToReportDfxId` | same as above | Converts a DFX-mapped stream id to the report-domain stream id for logging; other stream ids are returned unchanged |

- `dfxReporter_` is guarded by `dfxReporterMtx_`: the execution side copies it to a local under the lock and calls it outside, so a repeated injection into a pooled thread cannot race.
- The reporter is always injected; the DFX switch is evaluated inside the outlet on every call, so enabling profiling at run time also works.
- The executing-task identity (`dfxCurrTaskId_`/`dfxCurrOpIndex_`) is valid only within one SQE's execution window; `ExecuteByOpKind` clears it on return so callbacks outside the execution path do not attribute reports to the previous task.

### 3. notify id lifecycle

Each `CpuThread` holds a notify-index → DFX-id table (`notifyIds_`), allocated from the global `CpuThreadNotifyIdManager`:

- **Allocation**: `AllocNotifyIds` (first time) / `SupplementNotifyIds` (incremental on expansion).
- **Expansion**: `SupplementNotify` rebuilds the notify shared memory but **keeps the ids of existing indices** and only allocates for the newly added indices. The old ids are not released, so they cannot be reused by another thread and the device side still gets the same id for an old index.
- **Release**: `ReleaseNotifyIds` is called only on full teardown (`DeInit` / `ResetQueueModeResources`).
- The real notifies under old indices are zeroed and rebuilt when shared memory is reallocated, but the ids stay the same, so the DFX identity remains stable.

---

## Usage Limitations

- Queue mode targets one DPU thread per communication domain (`THREAD_TYPE_CPU` is acquired with a count of 1); `AttachThreadTaskDfxReporter` logs a WARNING when `threadNum > 1`, in which case only the last thread's dpu stream id is kept, while channel task identity still uses the channel-handle mapped stream id. Supporting multiple threads requires a thread-level rework of stream id attribution and deduplication.
- The terminate handshake has no timeout: returning on timeout would let the caller free resources while the kernel is still touching shared memory (UAF), so it deliberately waits forever. A kernel killed by the runtime before writing back the flag is a known gap.
- The `CpuTaskPipe` instance is constructed by the host; the kernel only holds a raw pointer. Both sides must be in the same process and address space.
- Shared-memory budget depends on the link: per DPU thread the DPUTAG takes about 4.2MB on UB (4206592B after 4K alignment) and 256KB on PCIE, i.e. about 128.4MB / 8MB for 32 threads; account for this when adding threads or changing the layout.
