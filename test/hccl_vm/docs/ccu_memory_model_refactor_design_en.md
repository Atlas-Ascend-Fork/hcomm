# CCU Modeling and Refactoring Design Document

**Version:** v0.1 (analysis + solution design, no code landed yet)
**Date:** 2026-10-28
**Scope:** `asset/cluster_model/config/device/` (new), `src/proxy/level1/ccu`, `src/proxy/level2`, `src/plugin/runner`, `src/plugin/checker`, `src/store`, `src/topo`

---

## 1. Background and Goals

### 1.1 Background

hccl-vm's modeling of the CCU is currently "three separate skins":

- **hccl-vm/proxy side**: exposes a set of **fake base addresses** to the northbound hcomm (die0 = `0x123123123`, die1 = `0x456456456`); these addresses do not correspond to any real memory;
- **runner side**: emulates Variable/Address/Event/CcuBuffer with process-private C++ arrays (`std::array<uint64_t, N>` / `std::vector<char>`); execution results exist only in the runner process heap;
- **checker side**: **keeps a copy** of the proxy's fake base addresses + the runner's address mapping constants and independently performs address↔id reverse lookup.

The three are kept consistent by "agreeing on the same magic numbers". There is no single data source, nor any real memory entity.

### 1.2 Goals

| No. | Goal | Acceptance Criteria |
|---|---|---|
| G1 | Establish a **single device specification configuration source** shared by hccl-vm / runner / checker / third-party plugins | The literals `0x123123123`, `0x456456456`, and A6 region offsets no longer appear in the code |
| G2 | **Materialize CCU resources in memory**: during the hccl-vm stage, actually allocate shm and bind it to canonical device virtual addresses | The Variable/Event/CcuBuffer written by the runner can be read through the same VA by hccl-vm, proxy, and checker |
| G3 | Addresses are **unique per rank** and fall within the rank memory window, conforming to real-machine addressing semantics | `ccuBase(rank,die)` is derived from configuration and differs across ranks |
| G4 | rtMalloc **never falls into the CCU window**, and the user_mem quota equals the **entire space** of the rank window minus the CCU | **Guaranteed structurally by per-segment first-fit segmented mapping** (no reliance on quota constants); when the cumulative total exceeds 1022 GiB, return failure and print ERROR — no silent wrap-around, no intrusion into the next rank's window (§4.5.7) |
| G5 | Eliminate the **duplicate implementations** of address↔id conversion and resource specifications | The three conversion codebases (runner/checker/light_performance) converge into one library |
| G6 | Third-party plugins (performance simulation, etc.) can directly use the **real CCU base addresses** | No secondary address conversion is needed on the plugin side |

### 1.3 Non-Goals

- Do not change CCU instruction semantics or add new instruction support;
- Do not change the existing field layout of the current binary on-disk formats (`*_hcclvm_syn_data.bin` etc.) (see §9);
- Do not refactor the checker's graph construction/verification algorithms; only replace its address resolution layer.

---

## 2. Current-State Analysis (Code Facts)

### 2.1 Components and Code Map

```
                          ┌─────────────────────────────────────────────┐
                          │  hcomm (libhcomm.so / ccu_dataplane.so)     │
                          └───────┬─────────────────────┬───────────────┘
                  northbound HcommCcu*│                │southbound TLV / rtCCULaunch
                ┌────────────────▼─────┐  ┌──────────▼──────────────────┐
                │ src/proxy/level1/ccu/ │  │ src/proxy/level2/           │
                │  ccu_level1_res.cc     │  │  hccp_ccu_stub.cc           │
                │  ★real alloc model    │  │  hccp_stub.cc:GetCcuMemInfo │
                │    (bump)              │  │  ★no resource model,       │
                │  DIE_BASE_ADDR[2]      │  │    caps only:               │
                └───────────┬───────────┘  │  0x123123123/0x456456456    │
                            │              └──────────┬──────────────────┘
                            │  DB (Ccu / CcuInstrResTab / CcuChannelTab)
                            ▼                         │
                ┌───────────────────────┐             ▼
                │ src/store/            │  ┌─────────────────────────────┐
                │  store_dump_shm_data  │  │ rtMalloc → AllocVirMem      │
                │  ★ccu0/1_base_addr    │  │  0x8000000000 + (devPk-1)*1T│
                │   (placeholder,       │  │  → /dev/shm/hvm_*/ (real)  │
                │    never read)        │  └─────────────────────────────┘
                └───────────┬───────────┘
                            │
             ┌──────────────┴───────────────┐
             ▼                              ▼
 ┌───────────────────────────┐  ┌──────────────────────────────┐
 │ src/plugin/runner/        │  │ src/plugin/checker/           │
 │  ccu_resource_manager.cc   │  │  ccu_all_rank_param_         │
 │  ★XN/GSA/CKE/MS = heap     │  │  recorder_v3.cc              │
 │  ★A6 addr table (copy)     │  │  ★A6 addr table (copy)       │
 │  not externally queryable  │  │  curXn/curCKE/curHBM = map   │
 └───────────────────────────┘  └──────────────────────────────┘
```

### 2.2 Fact 1: CCU base addresses are independently hardcoded in 8 places

| # | Location | Form | Notes |
|---|---|---|---|
| 1 | `src/proxy/level2/hccp_ccu_stub.cc:73,75` | `baseinfo.resourceAddr` | `SetCcuV1ResourceBasicInfo`, with `// todo: set different resourceAddr later according to dieId` |
| 2 | `src/proxy/level2/hccp_ccu_stub.cc:102,104` | Same as above | `SetCcuV2ResourceBasicInfo` (A6) |
| 3 | `src/proxy/level2/hccp_stub.cc:2098-2099` | `ccu_die0/1_base_addr` | `GetCcuMemInfo` region table base addresses |
| 4 | `src/proxy/level1/ccu/ccu_level1_res.cc:37` | `DIE_BASE_ADDR[2]` | level1 uses it to **derive the real VA** returned to hcomm |
| 5 | `src/store/store_dump_shm_data.cc:497-498` | `ccu0/1_resource_base_addr` | Comment says "kept as placeholder (consistent with the checker side)"; **written but never read** |
| 6 | `src/plugin/runner/runner_worker/hccl_task_sequential_execute_v2.cc:39` | `CCU_RESOURCE_BASE_ADDR` | Comment says "consistent with SetCcuResourceBasicInfo on the proxy side" — **consistency maintained by comments** |
| 7 | `src/plugin/runner/runner_utils/storage_manager.cc:321-322` | `push_back(...)` | This path is currently dead code (`RunVirtualRuntime` has no caller) |
| 8 | `src/plugin/checker/src/utils/storage_manager.cc:761-762` | `InitCcuInfo` | Feeds `AllRankParamRecorder::ccu_resource_base_addr_` |

There are also 2 carriers whose **structure is ready but not enabled**:

- `sim::runtime::Ccu.resource_addr` (`include/runtime_state/sim_models.h:167`): the field and its comments are complete; `FillCcu()` in `src/topo/topo_ascend_cluster_parser.cc:970` **only fills device_id/die_id/status/id**, and `resource_addr` is always 0; the only reader is the table printing in `src/cmd/cmd_table_utils.cc:135`.
- `ModelInfoCommInner.ccu0/ccu1_resource_base_addr` (`include/sim_binary_data_type_pub.h:151-152`): serialized to the syn files on disk, but runner/checker **both ignore it and hardcode the values again**.

> **Conclusion**: the data paths were in fact reserved long ago (DB columns + on-disk fields); what is missing is the "writer" and the "reader". This is the lowest-cost entry point for this refactoring.

### 2.3 Fact 2: 4 mutually conflicting CCU address layouts exist

This is a more serious problem than "fake addresses" — **even if the base addresses were unified, the region offsets would still not match**.

| Layout | Source | INS | GSA | XN | CKE | MS |
|---|---|---|---|---|---|---|
| **L2 `GetCcuMemInfo`** | `hccp_stub.cc:2089-2209` | base+0 (1MB) | base+0x100000 | base+0x108000 | base+0x110000 | Not reported |
| **L1 `CcuResLayout` V1** | `ccu_level1_res.cc:44-46` | base+0x100000 | base+0x900000 | base+0x908000 | base+0x910000 | — |
| **L1 `CcuResLayout` V2 (A6)** | `ccu_level1_res.cc:47-48` | base+0 | 0 (A6 has no GSA) | base+0x100000 | base+0x140000 | — |
| **runner/checker A6 table** | `ccu_resource_manager.cc:378-396`<br>`ccu_all_rank_param_recorder_v3.cc:259-277` | base+0 | — | base+0x100000 | base+0x140000 | Starts at base+0x4000000, 4×CCUA, 2MB spacing |
| **level1 MS window (5th layout)** | `ccu_kernel_sim.cc:66` | — | — | — | — | `0x08000000` (128MB), 32MB per die |

Key defects:

1. **`GetCcuMemInfo` does not distinguish A5/A6**. `hccp_stub.cc:2089` has no `soc_version` branch and returns the V1-style `+0x8000`-stride table even for A6 chips; on A6, however, Variable actually lives at `+0x100000`. The offsets hcomm receives and the offsets used by runner/checker for reverse lookup **are not the same set**.
2. **The stride of `GetCcuMemInfo` contradicts its own comments**: the comment says "actually 32 KByte reserved"; the Address→Variable stride is `0x8000` (32KB) but `mem_size` only reports `0x6000` (24KB), leaving an 8KB hole in between, while PFE reports `0x100` yet occupies a `0x8000` stride. The `size` and `stride` semantics of a region are mixed up.
3. **The level1 CcuBuffer base `0x08000000` is 2× the runner/checker value `0x4000000`**, and level1 uses "evenly split 64MB window per die" while runner/checker use "4×CCUA×8-way interleaved". The same msId yields different addresses on the two sides.
4. `hccp_ccu_stub.cc:400-410` also uses the fake base addresses **after shifting** as the remote-die discriminator: `dstVa == 0x456000000 → die1`, `0x123000000 → die0`. This check is now gated by `devType == DEV_TYPE_950` (**effective only on the A5 path**, and accessed through the `GetRemoteCcuVa()` wrapper). This treats magic numbers as protocol fields; once the base addresses change, the check must be rewritten in sync.

### 2.4 Fact 3: the address↔id conversion code exists in 4 implementations

| Implementation | Location | Size | Differences |
|---|---|---|---|
| runner | `ccu_resource_manager.cc:378-531` | ~154 lines | Returns `bool` |
| checker | `ccu_all_rank_param_recorder_v3.cc:259-445` | ~187 lines | Returns `HcclResult` + error codes |
| proxy level1 | `ccu_level1_res.cc:504-555` (forward id→addr) | ~50 lines | Forward only, no reverse lookup |
| light_performance | `ccu_graph_builder.py:221-294`, `register_model.py` | Rewritten in Python | Comment says "ported from checker ...a6_v3.cc" |

The constant blocks, the `findBaseAddr` / `findTypeByAddr` / `findBaseSize` function names, and the function bodies of the four implementations are **completely identical** (even the typo `CcuComponerntType` is the same: runner `ccu_resource_manager.h:41-50`, checker `ccu_all_rank_param_recorder_v3.h:37-46`).

Meanwhile, the loop-offset helper group `UpdateXnId/UpdateCkeId/UpdateMSId/GetXnId/UpdateAddress(WithoutStride)` also exists in two copies — runner (`ccu_executor_base.cc:90-140`) and checker (`ccu_task_transform_instruct_a6_v3.cc:205-277`) — with identical semantics (bit15 = offset mode).

> **Measured risk**: `ccu_resource_manager.cc:512` and `:522` both contain `// need to check bounds todo`, i.e. `GetXnIdByAddr` / `GetAddrByXnId` have **no upper-bound validation**. The same functions on the checker side have `GRAPH_OUT_OF_RANGE` validation. One logic, two implementations, inconsistent robustness.

### 2.5 Fact 4: resource specification constants are duplicated and contradictory

| Resource | runner array limit | Proxy-reported capacity | checker validation bound | Global default | Contradiction |
|---|---|---|---|---|---|
| XN (A6/V2) | `SimCcuV2::CCU_RESOURCE_XN_MAX = 4096`<br>`ccu_microcode_common_v2.h:83` | `xnNum = 16384`<br>`hccp_ccu_stub.cc:114` | `MAX_LOADX_STOREX_ID_NUM = 16383`<br>`ccu_task_transform_instruct_a6_v3.cc:77` | `CCU_RESOURCE_XN_MAX = 3072`<br>`sim_common_defs.h:41` | **4096 vs 16384**: the proxy allows hcomm to allocate up to id 16383, but the runner array has only 4096 entries → out-of-bounds write |
| Loop Engine (V2) | `CCU_RESOURCE_LOOP_ENGINE_MAX = 200`<br>`_v2.h:85` | `loopEngineNum = 512`<br>`hccp_ccu_stub.cc:110` | — | 200 | **200 vs 512** |
| Channel | `MAX_CCU_CHANNEL_NUM = 128`<br>`_v1.h:66` (runner array width) | V1=128 / **V2=1024**<br>`hccp_ccu_stub.cc:90,119` | `CCU_MAX_CHANNEL_NUM = 16` (profiling) | — | **V2 reports 1024, runner has only 128 slots** |
| GSA | V2 array still has 4096 entries | V2 `gsaNum = 0` | `curGSA` comment says "A6 has no GSA" | 3072 | Whether V2 retains GSA is inconsistent |
| CKE | 1024 | 1024 | 1024 | 1024 | Consistent ✓ |
| MS | 1536×4KB = 6MB | 1536 | `msId*4096`, **no capacity validation** | 1536 | checker lacks validation |

In addition, `DumpCcuCkeResouceInfo` (`ccu_resource_manager.cc:677`) uses `CCU_RESOURCE_MS_NUM` (1536) to traverse the 1024-entry `cke_` array — an out-of-bounds read as soon as it is enabled.

`GetXnAddr` (`ccu_resource_manager.cc:364-376`) steps by `xnId * 64` `uint64_t`s (= 512B/XN), contradicting the 8B stride used elsewhere, and its comment is copied from `GetMsAddr` ("one MS has a capacity of 4KB"). For a 3072/4096-entry array, `xnId ≥ 48/64` already goes out of bounds. The callers `load_executor.cc:59` / `store_executor.cc:59` pass the **value** of XN rather than its id.

> These contradictions have "not exploded" so far only because the amounts hcomm actually allocates are far below the limits. **The unified configuration source must also unify the capacity figures**, otherwise G1 solves only half the problem.

### 2.6 Fact 5: the runner's CCU state is process-private heap memory

`CcuResourceV1/V2` (`ccu_resource_v1.h:42-46`):

```cpp
std::array<uint64_t, SimCcuV1::CCU_RESOURCE_XN_MAX>  xn_[HcclSim::DIE_NUM];
std::array<uint64_t, SimCcuV1::CCU_RESOURCE_GSA_MAX> gsa_[HcclSim::DIE_NUM];
std::array<uint64_t, SimCcuV1::CCU_RESOURCE_CKE_MAX> cke_[HcclSim::DIE_NUM];
std::array<std::vector<char>, HcclSim::DIE_NUM>      ms_;   // 6MB per die
```

`runner` is a **standalone executable** (`src/plugin/runner/CMakeLists.txt:19`); these arrays live in the runner process heap.

Currently the runner exposes only three kinds of artifacts, none of which is programmatically queryable:

| Artifact | Trigger | Limitation |
|---|---|---|
| JSON trace | `HCCLVM_ENABLE_TRACE=1` | **Initialized only in the legacy `SequentialExecutor::Execute()`** (`hccl_task_sequential_execute.cc:95-111`); the production path `SequentialExecutorV2::Execute()` (`_v2.cc:182-238`) never calls `SetEnabled/StartRun` → the collector stays disabled, and all `RecordEntry` calls are short-circuited |
| input/output dump | `HCCLVM_ENABLE_DUMP_DATA` | Only buffers are visible; Variable/Event/CcuBuffer are not |
| Logs | — | Not programmatically queryable |

`enableDump_` (`ccu_resource_manager.h:121`) is **never assigned**, so `DumpCcuInstructions` (`:607`) / `DumpChannelId2RmtRank` (`:714`) are always no-ops; the only call sites of `DumpCcuXn/Gsa/Cke/ChannelResouceInfo` (`ccu_simulator.cc:459`) have been commented out.

> **This is the root cause of problems 1.1 and 2.2**: the runner's execution results are physically invisible to a second process. The CCU interface test cases of `hcomm` (e.g. reading back Variable/Event after launch to determine whether synchronization has completed) are **untestable in principle** on the simulator.

By contrast, **the on-chip memory buffer path has long been cross-process queryable**: `rtMalloc` → `AllocPhyMem` (`/dev/shm/hvm_*/`) + registration of `PhyMemBlock`/`VirtualMemBlock` → the runner uses `sim::AcquireDevPtrInNoHostProcess` (`store_sim_shm_memory_common.cc:22`) to query by DB range and obtain the host pointer. CCU resources only need to reuse the same mechanism — **no new IPC needs to be invented**.

The cross-process shm root directory is also ready: `HCCL_VM_RESOURCE_ROOT` is setenv'd by the main process during the `start` stage and inherited throughout the chain (`include/store/store_sim_resource_root.h:26`; `src/proxy/common/hccl_proxy_round_slot.h:57` is an existing precedent), defaulting to `/dev/shm/hvm_<pid>`.

### 2.7 Fact 6: rank memory addressing already has the embryo of a 1 TiB window

`src/store/store_sim_device_memory_manager.cc:47-62`:

```cpp
void* DeviceMemoryManager::AllocVirMem(uint64_t devPhyId, size_t size)
{
    size_t alignedSize = (size + 7) & ~7;
    constexpr uint64_t deviceBase     = 0x8000000000;    // = 2^39 = 512 GiB
    constexpr uint64_t deviceAddrStep = 0x10000000000;   // = 2^40 = 1 TiB
    virAddr = deviceBase + ((devPhyId - 1) * deviceAddrStep) + m_deviceMemSizes[devPhyId];
    m_deviceMemSizes[devPhyId] += alignedSize;
}
```

Call sites `aclrt_memory_stub.cc:277,293`: `curDeviceId = GetCurrDeviceId()`, and `GetCurrDeviceId()` (`db_sim_runner_ops.cc:154-171`) returns `Context.device_id`, i.e. the **Device table primary key** (auto-increment, starting from 1). `virMem.rank_id = curDeviceId` likewise stores the primary key.

**This matches the solution in requirement 3.1 exactly**:

| Requirement | Existing code | Conclusion |
|---|---|---|
| rank0 base = `0x8000000000` | `deviceBase = 0x8000000000`, devPk=1 → `(1-1)*stride` | ✅ Already consistent |
| rank window = 1T | `deviceAddrStep = 0x10000000000` | ✅ Already consistent |
| rank1 base = `0x18000000000` | devPk=2 → `0x8000000000 + 0x10000000000` | ✅ Already consistent |

The checker side also has the corresponding constants (`src/plugin/checker/header/internal/sim_common.h:38-39`: `SIM_MEM_BLOCK_SIZE = 0x10000000000`, `SIM_MEM_MASKER = 0xFFFFFF0000000000`), **but nobody uses them yet**.

**Existing gaps**:
- `AllocVirMem` has **no upper-bound check at all**, and `m_deviceMemSizes` has no limit → allocations beyond 1 TiB for a single rank overflow into the next rank's window; once the CCU window (at 56 GiB) is introduced, exceeding 56 GiB would silently trample the CCU.
- `m_deviceMemSizes` is an **in-process map** (`DeviceMemoryManager` is a process-level singleton). In the multi-process-per-rank scenario, each process indexes by a different devPk, so there is no conflict; but for cross-rank allocation within the same process the watermark is shared, and the semantics need to be confirmed.
- The window index is `devPk - 1`, whereas the hcomm **rankId comes from the ranktable**; the two are not guaranteed to be equal (the repository already has `docs/ranktable_rankid_device_conflict_analysis.md` specifically discussing this kind of conflict).

---

## 3. Problem List

| ID | Problem | Root Cause | Impact | Evidence |
|---|---|---|---|---|
| P1 | runner is disconnected from hccl-vm; CCU execution results are not queryable | The runner models CCU with process-private arrays (§2.6) | The hcomm CCU interface test cases (reading back Variable/Event after launch) are **untestable in principle**; the proxy cannot answer "how far has instruction execution progressed" | `ccu_resource_v1.h:42-46` |
| P2 | Fake base addresses are meaningless to third parties and require secondary conversion | Magic numbers hardcoded in 8 places, no configuration source (§2.2) | Plugins such as performance simulation must carry their own conversion table; when delivered externally, the addresses are unexplainable | `hccp_ccu_stub.cc:73` and 7 more places |
| P3 | CCU base addresses are identical across ranks, inconsistent with real machines | `DIE_BASE_ADDR[2]` is indexed only by die and **has no rank dimension** | Cross-rank addresses cannot be distinguished; remote notify target addresses are semantically ambiguous; `hccp_ccu_stub.cc:400-410` (A5-only) can only use shifted magic numbers as the die discriminator | `ccu_level1_res.cc:37,549` |
| P4 | 4 address layouts conflict with each other | No unified layout definition (§2.3) | `GetCcuMemInfo` returns V1 offsets for A6; the level1 CcuBuffer base differs from runner/checker by 2×; the same msId yields different addresses on the two sides | `hccp_stub.cc:2089` (no version branch), `ccu_kernel_sim.cc:66` vs `ccu_resource_manager.cc:385` |
| P5 | 4 duplicate implementations of address↔id conversion | No shared library (§2.4) | Fixing one place misses three others; the runner side lacks bounds validation while the checker side has it | The `todo` at `ccu_resource_manager.cc:512,522` |
| P6 | Resource capacity figures contradict each other | No unified specification source (§2.5) | The proxy allows XN ids up to 16383, but the runner array has only 4096 entries → **potential out-of-bounds write**; Channel V2 reports 1024 while the runner has only 128 slots | `_v2.h:83` vs `hccp_ccu_stub.cc:114` |
| P7 | The `Ccu.resource_addr` field is left empty | `FillCcu()` does not fill it | The existing DB path is wasted, and every party can only hardcode its own values | `topo_ascend_cluster_parser.cc:970-975` |
| P8 | The syn files' `ccu0/1_resource_base_addr` are written but never read | Consumers hardcode the values again | On-disk formats and runtime figures may diverge without any warning | `store_dump_shm_data.cc:497` (the comment itself says "placeholder") |
| P9 | rtMalloc has no upper-bound protection | `AllocVirMem` has no checks | After the CCU window is introduced, it would silently trample CCU memory | `store_sim_device_memory_manager.cc:57` |
| P10 | `CcuResourceManager` has no bounds checks across the entire chain | Accessors only `switch(version)` | Out-of-range `rankId/dieId/xnId/...` is instant UB; `GetCkeValue` also truncates `uint64_t` to `uint16_t` | `ccu_resource_manager.cc:134-237` |
| P11 | The runner's trace is broken on the production path | `SequentialExecutorV2` does not initialize the collector | CCU debugging capability is unavailable on the most commonly used path | `_v2.cc:182-238` |
| P12 | Two same-named but different `StorageManager` implementations | One copy each in checker/runner | ~150-200 lines of duplicated boilerplate; `FindRootPath`/`IsDirExists`/`GetRankSize` duplicated verbatim | See §2.1 and the exploration conclusions |

---

## 4. Refactoring Design

### 4.1 Overall Architecture

Introduce three layers: **a single data source + a single resolution library + a single memory entity**:

```
┌──────────────────────────────────────────────────────────────────────┐
│ ① Config layer  asset/cluster_model/config/device/<soc>.yaml          │
│    Address space partitioning / CCU region table / resource capacity  │
│    / MS layout                                                        │
└───────────────────────────┬──────────────────────────────────────────┘
                            │ Parsing (yaml-cpp, guarded by HAVE_YAML_CPP)
┌───────────────────────────▼──────────────────────────────────────────┐
│ ② Model layer  new static library device_spec (src/device_spec/)    │
│    DeviceSpecRegistry : soc_version → DeviceSpec                     │
│    RankAddressSpace   : rank/devPk  → rankBase / ccuDieBase          │
│    CcuAddressSpace    : (rank,die)  ↔ (region,type,id) bidirectional │
│    ★ The only place that owns region offsets/stride geometry         │
└───────────┬─────────────────────────┬────────────────┬───────────────┘
            │                         │                │
┌───────────▼──────────┐  ┌───────────▼──────┐  ┌──────▼──────────────┐
│ ③ Entity layer      │  │ proxy L1/L2      │  │ runner / checker /  │
│ CcuMemoryService     │  │ returns real     │  │ third-party plugins │
│  shm + PhyMemBlock   │  │ base addresses;  │  │ read/write directly │
│  + VirtualMemBlock   │  │ writes Ccu.      │  │ by VA; the same     │
│                      │  │   resource_addr  │  │ CcuAddressSpace     │
└──────────────────────┘  └──────────────────┘  └─────────────────────┘
```

Design points: **the ② model layer is pure computation, stateless, and IO-free** (except for loading the configuration), so runner/checker/proxy/Python plugins can all safely depend on it; **the ③ entity layer is created only on the hccl-vm side**; other processes map it through the existing DB + shm mechanism, introducing no new IPC.

### 4.2 Device Configuration File Design

#### 4.2.1 Directory and Naming

```
asset/cluster_model/config/device/
├── ascend950.yaml      # A5 / CCU V1
└── ascend960.yaml      # A6 / CCU V2
```

The naming keeps the same style as `cluster/` and `server_or_pod/`. **A reference implementation has landed**: `asset/cluster_model/config/device/device_spec_yaml_demo_ascend950.yaml` (A5) and `device_spec_yaml_demo_ascend960.yaml` (A6); they will be renamed to `ascend950.yaml` / `ascend960.yaml` at formal delivery.

**Matching rules (two states)**:

| | Phase 0 (this iteration) | Target state (phases 1-3, see §4.7) |
|---|---|---|
| Basis for spec selection | `name` (= file name) matched against the `soc_version` of `cluster/*.yaml` using **case-insensitive longest-prefix** matching | **Explicit reference** via `device: "ascend950"` in `server_or_pod/*.yaml` |
| Rule | `lower(soc_version).startswith(lower(spec.name))`; on multiple hits, take the longest name; if the longest is still tied → fail-fast; zero hits → fail-fast and list the candidates | Look up directly by name; a miss fails fast |
| Live-network values covered | `ascend950` ↔ `Ascend950DT_95A1`, `Ascend950`; `ascend960` ↔ `Ascend960DT_961BY`, `Ascend960`; `ascend910b` ↔ `Ascend910B3` | Same as left (values provided by the device yaml) |

Case-insensitive prefix matching is chosen over the existing `strncmp(soc_version, "Ascend950", 9)` in order to cover both SKU-level and family-level granularity and to avoid the defect that `ParseDevType` (`topo_cluster_ir.cc:137-152`) only recognizes `ascend950/ASCEND950/950` and therefore always returns `UNKNOWN` for real values (that function is deleted in S2).

**The 5 hardcoded `strncmp` sites to be deleted after convergence**: `hccp_ccu_stub.cc:134,258,513`, `ccu_level1_res.cc:494-498`, `aclrt_new_stub.cc:47-52`, `hccl_task_sequential_execute_v2.cc:103-105` (switch to querying `DeviceSpec.ccu_version`).

> ⚠ Although the device yaml contains the `soc.soc_version` field, **the phase-0 loader completely ignores it** (decision (i)); matching uses only `name`. See §4.7.4 for details.

#### 4.2.2 Schema (taking A6/Ascend960 as an example)

> The authoritative implementation is `asset/cluster_model/config/device/device_spec_yaml_demo_ascend960.yaml` (with per-field hcomm evidence line numbers and hand-verified calculations). What follows is a condensed view.

```yaml
type: "device_spec"
spec_version: 1                       # schema version, for consumers' compatibility checks
name: "ascend960"                     # = file name = spec identifier = phase-0 matching key
description: "Ascend960(A6) device spec: address space partitioning and CCU resource layout"

soc:
  soc_version: "Ascend960"            # ⚠ completely ignored by the phase-0 loader, see §4.7.4 decision (i)
  ccu_version: "CCU_V2"               # CCU_V1 | CCU_V2 | CCU_V3 (V3 reserved)
  die_num: 2

# ---------------- Global address space partitioning (chip-agnostic; A5/A6 identical field by field) ----------------
address_space:
  rank_base:        0x8000000000      # rank0 window start (= 512 GiB)
  rank_stride:      0x10000000000     # 1 TiB per rank
  rank_window_size: 0x10000000000     # must be ≤ rank_stride (validation 5)
  # Sorted by offset ascending, non-overlapping, fully tiling [0, rank_window_size); **the same name may appear in multiple segments**
  partitions:
    - {name: "user_mem",  offset: 0x0,          size: 0xE00000000}   # segment 0:   0 ~   56 GiB
    - {name: "ccu",       offset: 0xE00000000,  size: 0x80000000}    #             56 ~   58 GiB (2 die × 1 GiB)
    - {name: "user_mem",  offset: 0xE80000000,  size: 0xF180000000}  # segment 1:  58 ~ 1024 GiB
  ccu:
    die_offsets: [0x0, 0x40000000]    # explicitly listed, not derived by stride (D10); length must == soc.die_num
    die_size:    0x40000000           # 1 GiB address window per die
  # ★ No alloc_guard / user_mem_limit: the available quota = Σ user_mem segments = 0xFF80000000 (1022 GiB),
  #   derived from partitions. That rtMalloc avoids the CCU is **structurally guaranteed** by per-segment first-fit (§4.5.7).

# ---------------- CCU region layout (offsets relative to ccuDieBase) --------------------
ccu:
  # Authoritative total resource space size = backingSize (hcomm ccu_res_specs.h:24
  # CCU_V1_V2_RESOURCE_SIZE; .cc:765 GetResourceSpaceSize()). Both A5 and A6 are 72 MiB.
  # **Do not** derive it as max(region ∪ ms end).
  resource_space_size: 0x4800000

  # entry_size: byte stride of a single resource; count: hardware capacity (caps are derived from this)
  # No backed field — see §4.5.2 and §6.2 O3 (closed)
  regions:
    - {name: "instruction", type: "INSTR",   offset: 0x0,       size: 0x100000, entry_size: 32, count: 32768}
    - {name: "xn",          type: "XN",      offset: 0x100000,  size: 0x40000,  entry_size: 8,  count: 16384}
    - {name: "cke",         type: "CKE",     offset: 0x140000,  size: 0x8000,   entry_size: 8,  count: 1024}
    - {name: "pfe",         type: "PFE",     offset: 0x148000,  size: 0x8000,   entry_size: 8,  count: 20}
    - {name: "channel",     type: "CHANNEL", offset: 0x150000,  size: 0x20000,  entry_size: 32, count: 1024}
    - {name: "jetty",       type: "JETTY",   offset: 0x170000,  size: 0x8000,   entry_size: 32, count: 128}
    - {name: "mission",     type: "MISSION", offset: 0x178000,  size: 0x8000,   entry_size: 64, count: 16}
    - {name: "loop",        type: "LOOP",    offset: 0x180000,  size: 0x8000,   entry_size: 32, count: 512}
  # A6 has no GSA register file → the regions contain no GSA entry, and GetCaps().gsa_num derives to 0.
  # ★ No standalone gsa: key (avoids redundancy with regions; T6 resolved).
  # ⚠ However, the gsaOffset **bit field is still in use** on A6 (ccu_microcode_v1.h:630, the "gsaOffset[52:21]"
  #   of the CcuV2-segment xmId); its semantics are the **address stride** of loop unrolling rather than a
  #   register index (ccu_simulator.cc:47-65 → ccu_executor_base.cc:127-136), so it must not be cleaned up
  #   along with count=0.

  # MS layout: A5/A6 **geometry is completely identical** (4 CCUA × 2 MiB × interleave 8); only the base differs
  ms:
    ms_size:    4096                  # hcomm ccu_microcode_v1.h:28 CCU_MS_SIZE
    ms_num:     1536
    ccua_num:   4                     # ccu_block_res_strategy.cc:23 CCU_V1_V2_CCUA_NUM
    interleave: 8                     # ccu_microcode_v1.h:29 CCU_MS_INTERLEAVE
    ccua_windows:                     # A6 base 0x4000000; **A5 base 0x0**
      - {index: 0, offset: 0x4000000, size: 0x200000}
      - {index: 1, offset: 0x4200000, size: 0x200000}
      - {index: 2, offset: 0x4400000, size: 0x200000}
      - {index: 3, offset: 0x4600000, size: 0x200000}

  reserved_sync_slots: 4              # L1 SYNC_SLOT_NUM semantics (ccu_level1_res.h:250)
  count_xn_num: 4                     # A6-specific: ccu_res_specs.h:59
                                       # CCU_V2_RESOURCE_TOTAL_CNT_XNS_NUM (0.5RTT, 4 groups); 0 on A5
  # ★ No caps section: the 10 capacity figures can be 100% derived from regions[*].count / ms.ms_num,
  #   returned by DeviceSpec::GetCaps() (§4.2.3).
  # ★ No WQE / SQ buffer region: their real locations and offsets are not confirmed by hardware specs
  #   and are not modeled in this iteration (O12).

compute:                              # T10 placeholder, not consumed this iteration (O7)
  ai_core_num: 0
  vector_core_num: 0
  ai_cpu_num: 0
bandwidth:                            # T11 landed: converged in the second phase of light_performance (consumed on the Python side; the C++ loader still does not parse it)
  port_gbps:                          # Port-rate constant table linktype × port_type → GBps; per-port bandwidth derived at runtime
                                       # (port width x2/x4 is determined solely by port_type — declared at the server level, defaulting to x4,
                                       #  regardless of whether the port has a Link record; ports without a record default linktype to clos)
    direct: {x4: 53.125, x2: 26.5625} # A5: {direct: {x4: 48.0}, clos: {x4: 53.125}}
    clos:   {x4: 53.125, x2: 26.5625}
  hbm_gbps: 4000.0
  hbm_utilization: 0.7
  hbm_latency_us: 0.05
  d2h_gbps: 50.0
  d2h_utilization: 0.8
  notify_latency_us:                  # the original 4 items of sim_config.json (file deleted)
    local_record: 0.03
    remote_record: 1.0
    local_wait: 0.03
    remote_wait: 1.0
  utilization:                        # the original bw_profile.json (file deleted); calibrated per chip generation,
    multi_port_utilization_low: {32: 0.000012, ...}   # A5/A6 currently happen to share values; the two evolve independently
    multi_port_utilization_high: {32: 0.000012, ...}
    single_port_utilization: 1.0
    jetty_utilization_step: 0.02745
```

**Differences for A5/`ascend950.yaml`** (the `address_space` section is **identical field by field** to A6):

| Item | A5 | A6 | Evidence |
|---|---|---|---|
| `ccu_version` | `CCU_V1` | `CCU_V2` | — |
| **CCUM/CCUA order** | CCUM comes **after** CCUA (`CCU_V1_CCUM_OFFSET = 0x800000`) | CCUM comes **before** CCUA (`CCU_V2_CCUM_OFFSET = 0x0`) | `ccu_res_specs.h:26-27` |
| `regions` | **9 entries**: INSTR@`0x800000`, **GSA@`0x900000`**, XN@`0x908000`, CKE@`0x910000`, PFE/CHANNEL/JETTY/MISSION/LOOP starting at `0x918000` with 0x8000 stride | **8 entries** (no GSA) | `ccu_res_specs.cc:372-373,499-500`; matches the proxy L1 `V1_*_OFFSET` (`ccu_level1_res.cc:44-46`) one by one |
| XN reservation | `CCU_RESOURCE_XN_V1_RESERVE_SIZE` = 32K = `0x8000` | `..._V2_...` = 256K = `0x40000` | `ccu_res_specs.h:55-56` |
| `ms.ccua_windows` base | **`0x0`** (4 banks occupy `[0, 0x800000)`) | `0x4000000` | Inferred from the CCUM position |
| `count_xn_num` | 0 | 4 | `ccu_res_specs.h:59` |
| caps (derived values) | instr 0x8000 / mission 16 / loop **200** / gsa **3072** / xn **3072** / cke 1024 / ms 1536 / channel **128** / jetty 128 / pfe **16** | loop 512 / gsa 0 / xn 16384 / channel 1024 / pfe 20 | Matches `hccp_ccu_stub.cc:69-96` (V1) / `:98-125` (V2) with **10/10 hits each** |
| `backingSize` | **72 MiB** (same as A6) | 72 MiB | `CCU_V1_V2_RESOURCE_SIZE` |

⚠ **A5 leftover TODO (T5)**: the five offsets PFE/CHANNEL/JETTY/MISSION/LOOP have **no definition found** in hcomm `ccu_res_specs.{h,cc}` (a whole-repository grep for `0x148000`/`0x150000`/`0x170000`/`0x178000`/`0x180000` yields zero hits); the yaml takes proposed values that "continue the hcomm V1 chain's 0x8000 reservation convention". The impact is limited: A5 instructions use **id addressing**, and runner/checker do not do `AddrToResId` reverse lookup, so these five items currently affect only the values reported by `GetCcuMemInfo` and **do not affect backingSize** (already pinned by `resource_space_size`).

> **Parsing note (correcting an erroneous statement in an earlier version)**: integers with the `0x` prefix are correctly parsed as integers under both parsers — yaml-cpp's `convert<T>::decode` internally does `unsetf(ios::dec)` for base-0 semantics (`third_party/yaml-cpp/include/yaml-cpp/node/convert.h:180-190`), and PyYAML natively supports it per YAML 1.1; **no `strtoull` special-casing is needed**. The real pitfall: all address/size fields **must be read as `uint64_t`** — `rank_stride` (0x10000000000), `user_mem segment-1 size` (0xF180000000), and `rank_base` (0x8000000000) are all ≥ 2^32; reading them with a 32-bit type makes `num_get` set the failbit and throw `TypedBadConversion`. The `device_spec` library should encapsulate a unified `ReadU64(node, keyPath)` and report the full key path on failure.

#### 4.2.3 Schema Design Trade-offs

| Decision | Choice | Rationale |
|---|---|---|
| `regions` uses an **explicit list** rather than fixed fields | List | The A5/A6 region sets differ (A5 has GSA, A6 does not); future chips may add or remove regions; a list is naturally extensible and avoids repeated schema changes |
| `offset` and `size` are separate, not derived via `stride` | Give everything explicitly | Fixes defect 2 of §2.3 (size and stride conflated in `GetCcuMemInfo`); `entry_size × count ≤ size` is validated by the loader |
| **No `caps` section**; capacity figures are derived by `DeviceSpec::GetCaps()` from `regions[*].count` / `ms.ms_num` | Write a parallel `caps` in the yaml and have the loader assert equality | Item-by-item verification: the 8 items `instruction/xn/cke/pfe/channel/jetty/mission/loop` == the corresponding `regions[*].count`, `ms_num` == `ms.ms_num`, `gsa_num` == `regions[GSA].count` (0 when absent) — **10/10 derivable**, and A5/A6 each match the current V1/V2 values in `hccp_ccu_stub.cc` 10/10. The decoupling of "reported figures vs array figures" is already expressed by separating a region's `size` (address-space slots) from `count` (capacity) — e.g. A6 XN has `size=0x40000` (32768 slots) but `count=16384`. Keeping another `caps` copy just writes the same number twice and adds one more anti-drift check, violating the D10 single authority |
| **No standalone `gsa:` key**; GSA is expressed via `regions[type=="GSA"]` | A5 writes a region + standalone `gsa: {count:3072}`, A6 writes `gsa: {count:0}` | The standalone key and `regions[GSA].count` are two copies of the same number (measured redundant on A5); and when A6 has no GSA, "standalone key count:0" and "no such entry in regions" express the same fact in two different forms — an inconsistent schema. Unify as "one region if present, nothing if absent"; `GetCaps().gsa_num` derives as "0 when the entry is missing" |
| **user_mem uses multiple `partitions` explicitly tiling the window** (option A), not "complement derivation" (option B) | B: delete `partitions`, `ccu.window_offset` is self-describing, user_mem is computed by the library as the complement | With A, the window partitioning is auditable at a glance in the yaml; adding a future reserved region (AIV UB etc.) is just **manually adding one partition**, with no need for an extension field like `other_reserved` (Q1 decision); A's only weakness (possibly not fully tiled / overlapping) is fully covered by the tiling assertion of validation 5 |
| **No `alloc_guard` / `user_mem_limit`** | Keep `user_mem_limit: 0xE00000000` as a hard upper bound | That value is a **compensating bound for when a linear bump allocator cannot skip the ccu hole**; it becomes obsolete once per-segment first-fit lands. Keeping it would artificially cut the available quota from 1022 GiB to 56 GiB (wasting 94.3%) and contradict the sum of the two user_mem segments. The available quota is instead derived from `Σ user_mem segments` |
| **No `regions[*].backed`** | A boolean switch marking "not backed" regions | The benefit is always 0 (regions occupy only 2.13% of backingSize; tmpfs is sparsely billed by touched pages), and it is mutually exclusive with premises C-1/C-3 of option C. See §4.5.2 and §6.2 O3 (closed) |
| **No WQE / SQ buffer region** | Add an entry with `offset 0x1000000, size 32 MiB` following hcomm's `CCU_V1_WQE_BASIC_BLOCK_OFFSET` | That offset is reverse-engineered from hcomm code (`ccu_res_specs.h:32` + `ccu_jetty_ctx_mgr.cc:149,172,222`) and **not confirmed by hardware specs**; putting it into the configuration would be mistaken as authoritative. Deleting it is safe: the authoritative `backingSize` of 72 MiB already fully covers `[0x1000000, 0x3000000)`; hcomm's writes land inside the backing and the simulator does not interpret them. Tracking: O12 |
| Addresses use `0x` hexadecimal scalars | Yes | Consistent with real-machine documentation, easy to compare manually. yaml-cpp (`convert<T>::decode` does `unsetf(ios::dec)` internally for base-0) and PyYAML (YAML 1.1) **both parse them correctly**; no `strtoull` special-casing is needed; but they **must be read as `uint64_t`** (see the parsing note at the end of §4.2.2) |
| `compute`/`bandwidth` keep only placeholders this iteration | Yes | Converging `light_performance/sim_config.json` and the not-yet-landed `TaskSchedulerDevice` is an independent benefit that does not block the main line (O7) |
| Add `spec_version` | Yes | The same repository's `topo.json` has a `version` precedent (`topo_cluster_parser.cc:218-309` reads it). The device yaml has 4 classes of C++ consumers + Python plugins; without a version number, compatibility checks are impossible when fields are added in the future |

#### 4.2.4 Device YAML Description Checklist (TODO Tracking)

**Convention**: the device specifications of A5/A6 and all future chip types — address space partitioning, device base and die offsets, CCU region layout, **MS layout**, resource capacities and reported figures — **take the device yaml as the single authority** (D10). The table below enumerates the items each `asset/cluster_model/config/device/ascend*.yaml` must describe and their current status; check them one by one when delivering a new chip. **Any missing item fails startup (loader fail-fast); falling back to in-code hardcoding is forbidden**.

> **Status note**: A5's T5/T6/T7 were TODOs and have now been **verified** against the authoritative hcomm sources (`<hcomm>/src/base_comm/resources/ccu/ccu_device/ccu_res_specs.{h,cc}`, `ccu_block_res_strategy.cc:23`, `ccu_microcode/ccu_microcode_v1.h:28-29`); both reference implementations have landed and pass all loader validations.

| ID | yaml section | Items that must be described | ascend960 (A6) | ascend950 (A5) | Status / source |
|---|---|---|---|---|---|
| T1 | `soc` | `soc_version` (single value, **ignored by the phase-0 loader**) / `ccu_version` / `die_num` | ✅ `"Ascend960"`, `CCU_V2`, 2 | ✅ `"Ascend950DT_95A1"`, `CCU_V1`, 2 | Phase-0 matching relies on `name` longest-prefix (§4.2.1); `soc_version` normalization awaits **O8**; field semantics in §4.7.4 decision (i) |
| T2 | `address_space` | `rank_base` / `rank_stride` / `rank_window_size` | ✅ Defined | ✅ **Identical field by field** | Same origin as the current `AllocVirMem` `deviceBase/deviceAddrStep` (§2.7); cross-file consistency asserted by UT |
| T3 | `address_space.partitions` | Multiple `user_mem` segments + one `ccu` segment, **fully tiling** the window | ✅ 3 segments (56G + 2G + 966G) | ✅ Same partitioning | Validation 5: tiling + unique ccu segment + `userMemTotal = 0xFF80000000` (1022 GiB) > 0. **No more `alloc_guard`** (§4.2.3) |
| T4 | `address_space.ccu` | `die_offsets` (explicit per-die offsets) + `die_size` | ✅ `[0x0, 0x40000000]` / `0x40000000` | ✅ Same | D10: explicitly listed, not stride-derived; validation 4 additionally checks non-overlapping die windows |
| T5 | `ccu.regions` | Region table: name/type/offset/size/entry_size/count (**no `backed`**, see §4.5.2) | ✅ **8 entries** (no GSA) | ✅ **9 entries** (incl. GSA@`0x900000`); ⚠ **leftover TODO**: the five offsets PFE/CHANNEL/JETTY/MISSION/LOOP have no hcomm definition; proposed values with 0x8000 stride taken | Verified per `ccu_res_specs.cc:372-373,499-500`; the five A5 leftovers affect only `GetCcuMemInfo` reporting and **not backingSize** (A5 uses id addressing and does no `AddrToResId` reverse lookup) |
| T6 | ~~`ccu.gsa`~~ → `regions[GSA]` | GSA capacity is **expressed by regions**, no standalone key | ✅ No GSA entry → `GetCaps().gsa_num` derives 0 | ✅ One GSA region (count 3072) | Resolved. ⚠ The A6 `gsaOffset` **bit field** is still used by V2 microcode (`ccu_microcode_v1.h:630`); its semantics are an address stride rather than a register index and must not be cleaned up along with count=0 |
| T7 | `ccu.ms` | **MS layout**: `ms_size`/`ms_num`/`ccua_num`/`interleave`/`ccua_windows` | ✅ Base `0x4000000` | ✅ Base **`0x0`** | **Verified: A5/A6 geometry is completely identical** (4 CCUA × 2 MiB × interleave 8, `ccu_block_res_strategy.cc:23` + `ccu_microcode_v1.h:28-29`); only the base differs. Based on this, level1's `CCU_MS_BASE = 0x08000000` (`ccu_kernel_sim.cc:65`) is ruled **wrong** and is deleted with §4.5.6 |
| T8 | `ccu.reserved_sync_slots` | Reserved slots for cross-rank synchronization | ✅ 4 | ✅ 4 | Follows L1 `SYNC_SLOT_NUM=4` (`ccu_level1_res.h:250`). ⚠ L1 actually uses three per-type watermarks (`:293-295`, 4 each for xn/gsa/cke); this scalar means "uniformly applied to all three"; if per-type configuration is needed in the future it must become a mapping |
| T9 | ~~`caps`~~ → `DeviceSpec::GetCaps()` | The capacity figures reported to hcomm **are not in yaml**; derived by the library | ✅ Derived values match `hccp_ccu_stub.cc:98-125` **10/10** | ✅ Matches `:69-96` **10/10** | Eliminates "the same number maintained in two places"; the original validation 6 is cancelled. The derived values also serve as **cross-validation** for T5/T7: a mismatch means the regions were filled in wrong |
| T10 | `compute` | `ai_core_num` / `vector_core_num` / `ai_cpu_num` | ⏸ Placeholder (0, not consumed) | ⏸ Placeholder | O7: the `TaskSchedulerDevice`/`ComputeDie` tables land in phase 2 |
| T11 | `bandwidth` | `port_gbps` (linktype×port_type rate constant table) / `hbm_gbps` / `hbm_utilization` / `hbm_latency_us` / `d2h_gbps` / `d2h_utilization` / `notify_latency_us` (4 items) / `utilization` (utilization calibration, per chip generation) | ✅ Landed | ✅ Landed (placeholder 0.0 → converged values) | **Phase 2 has converged `light_performance/sim_config.json` and `bw_profile.json` (both files deleted)**: the Python plugin reads the yaml directly via `device_spec.py` (the per-port static table is abolished; bandwidth = `port_gbps[linktype][port_type]` derived at runtime, linktype from the db `Link.type`+`EndPointPortMapping`+`Port` join; notify latency and utilization calibration injected from the same section; ~~`default_port_gbps`~~ — the static default-bandwidth key has been deleted: the device spec is mandatory, lookup failure fails fast, and there is no default fallback); the C++ loader still does not parse this section (to be added when S6 lands in the DB) |
| T12 | Future chips | New soc files / `die_num>2` / regions added or removed / **CCU_V3** | — | — | O4: this iteration supports `die_num` 1/2 only. **V3 extension slots**: `CCU_V3_RESOURCE_SIZE=128 MiB`, CCUA 4→8, `XN_TOTAL_NUM_LIMIT=16K`, `CKE_TOTAL_NUM_LIMIT=2048`, private/shared dual regions + per-block starting id (`CcuResSpecInfo`, `ccu_res_specs.h:95-135`). The existing `regions` list + `ms.ccua_num` can express CCUA and capacity changes, but the blocking semantics need new `ccu.blocks`/`ccu.shared` sections (reserved by S1, not filled, not consumed); the `ccu_version` enum must include `CCU_V3` |
| **T13** | ~~`ccu.regions[WQE]`~~ | **WQE / SQ buffer region**: location and offsets **not confirmed by hardware specs**; **not modeled** this iteration | ➖ Not modeled | ➖ Not modeled | ⚠ **TODO (O12)**: hcomm does have a computation path — `ccu_res_specs.h:32` `CCU_V1_WQE_BASIC_BLOCK_OFFSET = 0x1000000`; `ccu_jetty_ctx_mgr.cc:149` `GetSqeBuffVa` → `:172` `sqeBuffVa = ccuResBaseVa + 0x1000000 + jettyCtxId × CCU_SQ_BUFFER_SIZE(256K)`; `:222` triggered by `jettyType == CCUM_CACHED_JETTY`, **not version-gated** (shared by V1/V2). Once confirmed, manually add a region (`offset 0x1000000, size 128×256K = 32 MiB, entry_size 0x40000, count 128`) and re-check validation 8 |

**Out-of-scope list (drawing the boundary of D10's "single authority")** — the following CCU-related address/id spaces are **not governed by the device yaml**, to preempt repeated "why isn't this constant in the yaml" questions:

| Item | Location | Nature |
|---|---|---|
| `CCU_CHANNEL_NOTIFY_ID_BASE = 0xD000000000000000` | `ccu_kernel_sim.cc:61` | **id-encoding** base (isolated from the event-bit id and DB notifyId spaces), not a memory address |
| notify id 17-bit space | `sim_capacity_limits.h:86-88` | id space partitioning |
| AICPU jetty hardware id segments (CCU `[1024,1151]` etc.) | `sim_capacity_limits.h:133-147` | Hardware id allocation, corresponding to `CCU_START_TA_JETTY_ID=1024` |
| AIV comm buffer layout (65 MiB fixed offset) | `sim_common_defs.h:144-157` | AIV side, not CCU; if address space needs to be reserved in the future, manually add a `partitions` entry (Q1) |
| Host-side shm naming / root directory | `store_sim_resource_root.cc:29-42` | Host resource, not device address space |
| **WQE / SQ buffer region** | See T13 / O12 | Location unconfirmed, not modeled this iteration (but already covered by the 72 MiB backing) |

### 4.3 Configuration Loading and Distribution

#### 4.3.1 Loading

- **Path resolution**: `InstallPath::ResolveToInstallRoot("config/device/<name>.yaml")` (`include/sim_common_api.h:21`, `src/utils/sim_common_api.cc:41-78`); the root is determined by `HCCL_VM_INSTALL_ROOT` or by searching upward for `config/log_config.yaml`.
- **New library** `src/device_spec/` (static library, `HCCL_VM_MODULE="DEVSPEC"`):
  ```cpp
  namespace sim::devspec {

  enum class CcuResType : uint16_t {   // replaces runner/checker's own CcuComponerntType
      UNKNOWN = 0, INSTR, CCUM, GSA, XN, CKE, PFE, CHANNEL, JETTY, MISSION, LOOP, WQE, MS
  };                                   // ★ drops the _A6 suffix, fixes the "Componernt" typo, adds INSTR/CCUM/GSA/WQE/MS
  enum class CcuVersion : uint8_t { CCU_V1 = 0, CCU_V2 = 1, CCU_V3 = 2 };

  struct RegionSpec { std::string name; CcuResType type; uint64_t offset, size; uint32_t entrySize, count; };
  struct MsWindow   { uint32_t index; uint64_t offset, size; };
  struct MsSpec     { uint32_t msSize, msNum, ccuaNum, interleave; std::vector<MsWindow> windows; };
  struct Partition  { std::string name; uint64_t offset, size; };
  struct AddrSpace  {
      uint64_t rankBase, rankStride, rankWindowSize;
      std::vector<Partition> partitions;          // kept as is (schema A, multi-segment user_mem)
      std::vector<uint64_t>  ccuDieOffsets;  uint64_t ccuDieSize;
      // derived (computed inside the loader)
      uint64_t ccuWindowOffset, ccuWindowSize;
      std::vector<Partition> userMemSegs;         // entries of partitions with name=="user_mem", offset-ascending
      uint64_t userMemTotal;                      // Σ userMemSegs.size = 0xFF80000000
  };
  struct CcuCaps { uint32_t instructionNum, missionNum, loopEngineNum, gsaNum, xnNum,
                              ckeNum, msNum, channelNum, jettyNum, pfeNum; };

  struct DeviceSpec {
      uint32_t    specVersion{0};
      std::string name;             // = file name = phase-0 matching key
      std::string socVersion;       // ★ not read by the phase-0 loader (decision (i)); always empty
      CcuVersion  ccuVersion{CcuVersion::CCU_V1};
      uint32_t    dieNum{2};
      AddrSpace   addr;
      std::vector<RegionSpec> regions;
      MsSpec      ms;
      uint32_t    reservedSyncSlots{4};
      uint32_t    countXnNum{0};
      uint64_t    resourceSpaceSize{0};

      CcuCaps           GetCaps() const;       // all derived from regions/ms; no caps section in yaml
      uint64_t          BackingSize() const;   // == resourceSpaceSize (§4.5.2)
      const RegionSpec* FindRegion(CcuResType) const;
      bool              HasGsa() const;        // == FindRegion(GSA) != nullptr
      bool              SupportsAddrDecode() const;  // V2/V3 true; V1 uses id addressing and does no reverse lookup (§4.4.3)
  };

  class DeviceSpecRegistry {          // process-level singleton, read-only after loading
  public:
      static DeviceSpecRegistry& GetInstance();
      bool LoadAll();                                   // scans config/device/*.yaml + the 9 validations
      bool LoadFromFile(const std::string& absPath);
      const DeviceSpec* FindByName(const std::string& specName) const;
      const DeviceSpec* FindBySocVersion(const std::string& socVersion) const;  // the only matching entry point in phase 0
      const DeviceSpec* FindByDeviceKey(uint64_t deviceKey) const;   // looks up DB Device.soc_version then forwards
      std::vector<const DeviceSpec*> All() const;
      std::string LastError() const;
  };

  class RankAddressSpace {            // pure computation, no IO
  public:
      explicit RankAddressSpace(const AddrSpace& a);
      uint64_t RankBase(uint32_t rankIdx) const;
      uint64_t RankWindowSize() const;                  // 0x10000000000
      // ★ No MaxRankSlots(): the number of rank slots has no scale limit (the former HCCL_VM_MAX_RANKS/GetMaxRanks deleted);
      //   rankIdx validity is backstopped by RankBase()'s uint64 overflow guard; the 47-bit width is diagnostic only (Va47BitRankLimit).
      // CCU
      uint64_t CcuWindowOffset() const;                 // 0xE00000000
      uint64_t CcuWindowSize() const;                   // 0x80000000
      uint64_t CcuDieBase(uint32_t rankIdx, uint32_t dieId) const;
      bool     IsInCcuWindow(uint64_t va, uint32_t& rankIdx, uint32_t& dieId) const;
      // user_mem (multi-segment; allocation uses per-segment first-fit, see §4.5.7)
      size_t   UserMemSegCount() const;                 // = 2 in this iteration
      uint64_t UserMemSegOffset(size_t i) const;        // 0x0 / 0xE80000000
      uint64_t UserMemSegSize(size_t i) const;          // 0xE00000000 / 0xF180000000
      uint64_t UserMemTotal() const;                    // 0xFF80000000, for reporting/logging only
      bool     IsUserMemVa(uint64_t va, uint32_t rankIdx) const;
      // rankIdx ↔ deviceKey ↔ hcclRankId (semantics in §4.4.4)
      static uint32_t RankIdxOfDeviceKey(uint64_t deviceKey);   // == physical_id - 1
  };
  // ★ No UserMemVaFromLinear(rankIdx, linear): a single global linear watermark would make allocated
  //   blocks straddle the ccu hole (counter-example in §4.5.7). Allocation must iterate segments at the call site.

  class CcuAddressSpace {             // pure computation, replaces the 4 duplicate implementations
  public:
      explicit CcuAddressSpace(const DeviceSpec& spec);
      bool AddrToResId(uint64_t dieBase, uint64_t addr, CcuResType& type, uint64_t& id) const;
      bool ResIdToAddr(uint64_t dieBase, CcuResType type, uint64_t id, uint64_t& addr) const;
      bool MsAddrToId (uint64_t dieBase, uint64_t addr, uint32_t& msId) const;
      bool MsIdToAddr (uint64_t dieBase, uint32_t msId, uint64_t& addr) const;
      CcuResType TypeByOffset(uint64_t offset) const;   // replaces findTypeByAddr
      uint32_t   EntrySize(CcuResType) const;           // replaces findBaseSize
      uint64_t   RegionOffset(CcuResType) const;        // replaces findBaseAddr
      // ★ All methods carry full bounds checks, fixing the "need to check bounds todo" at
      //   ccu_resource_manager.cc:512,522 (the same functions are validated on the checker side
      //   but not on the runner side → two implementations with inconsistent robustness)
  };
  }
  ```
- **Loader validations** (fail-fast; a wrong configuration must not start; both reference implementations have passed hand calculation):
  1. Intervals are mutually non-overlapping and `[offset, offset+size)` ⊂ `[0, die_size)`. ★ **The scope must be the union of `regions[] ∪ ms.ccua_windows[]`** — MS is not in `regions[]`; checking them separately would miss "some region overlapping an MS window";
  2. `entry_size × count ≤ size` (opaque blocks with `entry_size == 0` are skipped);
  3. MS **per-window** coverage (★ **do not** use the summation form `ms_num ≤ Σ window slots` — under heterogeneous windows the summation form under-judges: with window capacities `[256,512,512,512]`, `Σ=1792 ≥ 1536` passes, but `localIdx_max=383 > 255` makes window 0 overflow):
     `localIdx_max = ((ms_num-1)/(ccua_num×interleave))×interleave + (interleave-1)`, requiring `∀i: localIdx_max × ms_size < ccua_windows[i].size`;
     additionally `ccua_num == len(ccua_windows)`, `ccua_windows[i].index == i` (ordered, no duplicates), and mutually non-overlapping windows;
  4. `len(ccu.die_offsets) == soc.die_num`; die windows are mutually non-overlapping (after sorting, `die_offsets[i] + die_size ≤ die_offsets[i+1]`);
  5. **partitions tiling and user_mem derivation**: offset-ascending, mutually non-overlapping, **fully tiling** `[0, rank_window_size)` (first segment `offset == 0`; last segment `offset+size == rank_window_size`; adjacent segments abut); exactly one `name=="ccu"` segment; `name` allows only `user_mem`/`ccu` (this iteration's whitelist); `partitions[ccu].offset + max(die_offsets) + die_size ≤ partitions[ccu].offset + partitions[ccu].size`; `userMemTotal = Σ user_mem segments > 0` with at least 1 segment; `rank_window_size ≤ rank_stride`.
     ★ No more `alloc_guard.user_mem_limit == partitions[user_mem].size` (field deleted, §4.2.3);
  6. ~~`caps.*` consistent with the corresponding `regions[*].count`~~ — **cancelled**: `caps` is not in yaml and is instead derived by `DeviceSpec::GetCaps()` (§4.2.3); there is no second copy of data to validate (numbering retained so cross-references stay valid);
  7. Bit-width check of `rank_base + number of ranks × rank_stride` → exceeding 47 bits prints **WARN** (see §6.1 R4). Note: the number of ranks is the **actual topology value** (total cluster ranks); the simulator sets no rank scale limit (the former `HCCL_VM_MAX_RANKS`/`GetMaxRanks()` deleted), so this validation must run in the `start` stage (after the topology is known) and cannot be done inside `LoadAll()`;
  8. `max(regions ∪ ms end) ≤ ccu.resource_space_size ≤ ccu.die_size` (hand-computed: A5 `0x940000 ≤ 0x4800000`, 62.75 MiB of slack; A6 `0x4800000 ≤ 0x4800000`, equality);
  9. Scan all `soc_version` values appearing in `config/cluster/*.yaml` + `config/server_or_pod/*.yaml`; each must **uniquely match** one spec (case-insensitive longest prefix); conversely, each spec's `name` must be matched by at least one `soc_version` (to prevent spec rot). Note: the `soc.soc_version` field inside a spec does **not** participate in this validation (decision (i)).
- **Dependencies**: `device_spec` depends only on `log` + `yaml-cpp`. **Both checker and runner already link `yaml-cpp::yaml-cpp`** (`src/plugin/checker/CMakeLists.txt:58`, `src/plugin/runner/CMakeLists.txt:62`), so no new third-party dependency. The library skeleton copies `src/topo/CMakeLists.txt` (`add_library(... STATIC "")` + `target_sources` + `hcclvm_apply_common_flags` + `HCCL_VM_MODULE`).

#### 4.3.2 Distribution (three paths, covering three classes of consumers)

| Path | Carrier | Consumers | Notes |
|---|---|---|---|
| **T1 read the config directly** | `config/device/*.yaml` | hccl-vm main process, runner, checker, C++ plugins, third parties | Every party can obtain the install root; simplest, no format-change risk. **The single authoritative source** |
| **T2 into the DB** | `Ccu.resource_addr` (already exists, filled in by `FillCcu()`) + **4 new `DeviceSpec*` tables** (see §4.8) | proxy stubs, runner/checker (DB preferred when available), Python plugins, third parties | `GetCcuFromDeviceByDieId` (`db_sim_runner_common.cc:768`) already reads the `Ccu` row — **zero new query code**; `light_performance/db_reader.py:25,566` already connects directly to `hccl_sim.db` via `sqlite3.connect(mode=ro)`, just add reads |
| **T3 on-disk files** | `ModelInfoCommInner.ccu0/1_resource_base_addr` (already exists) | offline checker, third-party tools | Change from "placeholder" to "real value" (`store_dump_shm_data.cc:497-498`); consumers read instead of hardcoding |

**The single authoritative source for specification/layout information is the yaml (T1)**: the DB and on-disk files are both **runtime artifacts** and are not specification sources. After loading, **cross-validation** must be performed: if the DB's `Ccu.resource_addr` or the `DeviceSpec*` tables disagree with the locally yaml-derived values → print ERROR and refuse to start (to guard against "the config changed but the topology was not regenerated"). Third parties reading the DB directly must handle "the tables are empty (`start` has not run)" by falling back to reading the yaml.

**Unified consumer fallback chain** (hard requirement, due to the mock-comm gap in §4.8.7):
```
Query the DB DeviceSpec → use it on a hit; on a miss (tables empty / start not run) → DeviceSpecRegistry::FindBySocVersion() reads the yaml
```

#### 4.3.3 Installation and Packaging

In `config_hcclvm_install()` of `CMakeLists.txt` (`:154-204`), add a fourth block modeled on `server_or_pod` (`:182-192`):

```cmake
install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/asset/cluster_model/config/device"
        DESTINATION "config"
        FILE_PERMISSIONS OWNER_READ OWNER_WRITE GROUP_READ WORLD_READ
        DIRECTORY_PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE GROUP_READ GROUP_EXECUTE WORLD_READ WORLD_EXECUTE)
```

Companion changes:
- `test/topo/CMakeLists.txt:21-22` and `test/cmd/CMakeLists.txt:19-20` already copy `asset/cluster_model/config/` wholesale — **automatically covered**;
- `test/topo/sqlite/topo_golden_test.cc:399-409` uses explicit symlinks; if the generation script needs to read `device/`, add `linkConfig("device")`;
- `asset/generate_cluster_topo.sh:100-113` adds `DEVICE_CONFIG_DIR` (only if the generation script needs to validate soc↔device config existence).

### 4.4 Address Space Partitioning Scheme

#### 4.4.1 Canonical Formulas

```
rankBase(r)          = RANK_BASE + r × RANK_STRIDE
ccuDieBase(r, d)     = rankBase(r) + CCU_WINDOW_OFFSET + CCU_DIE_OFFSET[d]
resAddr(r, d, t, id) = ccuDieBase(r, d) + regionOffset(t) + id × entrySize(t)
msAddr(r, d, id)     = ccuDieBase(r, d) + ccuaOffset(id) + localIdx(id) × ms_size   // see the interleaving in 4.4.3
userMemVa(r, seg, off) = rankBase(r) + userMemSegs[seg].offset + off               // see the segmented allocation in §4.5.7
```

Here `RANK_BASE = 0x8000000000`, `RANK_STRIDE = 0x10000000000`, `CCU_WINDOW_OFFSET = 0xE00000000`, `CCU_DIE_OFFSET = [0x0, 0x40000000]` (i.e. the yaml `ccu.die_offsets`, explicitly listed, not stride-derived, see D10); `userMemSegs = [(0x0, 0xE00000000), (0xE80000000, 0xF180000000)]`, derived from the `name=="user_mem"` segments of `partitions` in offset-ascending order.

#### 4.4.2 Consistency Check Against Requirements 3.1/3.2

| Item | Required value | Formula derivation | Check |
|---|---|---|---|
| rank0 base | `0x8000000000` | `0x8000000000 + 0` | ✅ |
| rank1 base | `0x18000000000` | `0x8000000000 + 0x10000000000` | ✅ |
| rank0 die0 ccu | `0x8e00000000` | `0x8000000000 + 0xE00000000` | ✅ |
| rank0 die1 ccu | `0x8e40000000` | `0x8e00000000 + 0x40000000` | ✅ |
| rank1 die0 ccu | `0x18e00000000` | `0x18000000000 + 0xE00000000` | ✅ |
| ccu size | 1 GiB | `0x40000000` | ✅ |
| rank size | 1 TiB | `0x10000000000` | ✅ |
| Requirement 3.3 (rtMalloc avoids the CCU) | — | **Constructively guaranteed by segmented first-fit**, independent of any quota constant | ✅ See §4.5.7 |

**Conclusion: the required scheme and the existing `AllocVirMem`'s `deviceBase`/`deviceAddrStep` are of exactly the same origin — this is "making an existing implicit convention explicit + opening a CCU window at 56 GiB", not a teardown.** This is the most important feasibility basis of this design.

Layout inside the rank window:

```
rank r window (1 TiB)
0x000000000 ┌─────────────────────────────────────────────┐
            │  user_mem segment 0 (rtMalloc allocatable)  56 GiB │
0xE00000000 ├─────────────────────────────────────────────┤
            │  CCU die0                        1 GiB      │  ← never returned by rtMalloc
0xE40000000 ├─────────────────────────────────────────────┤
            │  CCU die1                        1 GiB      │  ← never returned by rtMalloc
0xE80000000 ├─────────────────────────────────────────────┤
            │  user_mem segment 1 (rtMalloc allocatable) 966 GiB │
0x10000000000 └───────────────────────────────────────────┘
              user_mem total = 0xFF80000000 = 1022 GiB (1 TiB − 2 GiB CCU)
```

> ★ **The CCU window position is pinned at 56 GiB**: third-party components impose hard requirements on the CCU base addresses, so they cannot be moved to the end of the window to make user_mem single-segment (moving them to the end would remove the need for segmented jumps and simplify the allocator, but would change the external commitments of `0x8e00000000`/`0x8e40000000`). If the base addresses change in the future, this section and the allocator in §4.5.7 must be re-adapted.

Actual usage inside a die (A6):

```
ccuDieBase + 0x0000000  instruction   1 MiB
           + 0x0100000  XN          256 KiB   (16384 × 8B = 128 KiB effective)
           + 0x0140000  CKE          32 KiB   (1024 × 8B = 8 KiB effective)
           + 0x0148000  PFE          32 KiB
           + 0x0150000  CHANNEL     128 KiB   (1024 × 32B = 32 KiB effective)
           + 0x0170000  JETTY        32 KiB
           + 0x0178000  MISSION      32 KiB
           + 0x0180000  LOOP         32 KiB
           + 0x4000000  MS CCUA0      2 MiB ┐
           + 0x4200000  MS CCUA1      2 MiB │ 8 MiB in total
           + 0x4400000  MS CCUA2      2 MiB │
           + 0x4600000  MS CCUA3      2 MiB ┘
           + 0x4800000  ── actual usage upper bound ≈ 72 MiB ≪ 1 GiB ✅
```

#### 4.4.3 MS Interleaved Address↔id Formulas

Keep the existing semantics (`ccu_resource_manager.cc:398-423`, same on the checker), but **all parameters come from the configuration**:

```
addr → id:
  off       = addr - ccuDieBase
  find ccuaIndex such that ccuaWindows[i].offset ≤ off < offset + size
  localIdx  = (off - ccuaWindows[i].offset) / ms_size
  groupIdx  = localIdx / interleave
  posInGrp  = localIdx % interleave
  msId      = groupIdx × (interleave × ccua_num) + ccuaIndex × interleave + posInGrp

id → addr:
  groupIdx  = msId / (interleave × ccua_num)
  ccuaIndex = (msId % (interleave × ccua_num)) / interleave
  posInGrp  = msId % interleave
  localIdx  = groupIdx × interleave + posInGrp
  addr      = ccuDieBase + ccuaWindows[ccuaIndex].offset + localIdx × ms_size
```

Coverage (per-window; both reference implementations have traversed `msId ∈ [0,1536)` to verify invertibility):
`localIdx_max = ((1536-1)/(4×8))×8 + 7 = 383`, window slots `0x200000/4096 = 512` → `383 ≤ 511` ✅

> ★ **The MS geometry of A5/A6 is completely identical** (verified against hcomm): `ccua_num = 4` (`ccu_block_res_strategy.cc:23` `CCU_V1_V2_CCUA_NUM`; `ccu_res_specs.h:28` notes "V3 CCUA count, 4 for V1/V2"), `ms_size = 4096` and `interleave = 8` (`ccu_microcode_v1.h:28-29`, the **V1 header**), 2 MiB per bank. **Only the base differs**: A5 = `0x0` (CCUM after CCUA), A6 = `0x4000000` (CCUM before CCUA).
>
> ⇒ **Conclusion**: proxy level1's `CCU_MS_BASE = 0x08000000` (128 MiB, `ccu_kernel_sim.cc:65`) is **definitely wrong** — it lies outside both the V1 CCUA range `[0, 0x800000)` and the entire 72 MiB resource space; it looks like `CCU_V1_CCUM_OFFSET = 0x800000` with an extra 0 written. This "5th MS address space" is deleted with §4.5.6.

> ⚠ **An existing defect that must be fixed (on both A5/A6)**: `GetMSIdByAddr` does 4-bank × 8-way **de-interleaving**, while `GetMsAddr` (`ccu_resource_manager.cc:350-362`) and the checker's `GenSliceFromMs` (`ccu_task_common_v3.cc:1071-1080`) both use **flat** `msId × 4096` — the same msId has **inconsistent** semantics between the "address reverse lookup" and "direct addressing" paths. Also: `GetMSIdByAddr` has **no caller** on the runner side (only the checker uses it), and `addr → id` and `id → addr` are one-way only.
>
> After the S2 unification, the following must also change: the checker's MS slice offset and the semantic check's `MsKey` bucketing (`task_graph_semantic_check_v3.cc:47-48` buckets by `address/4096`). This is **the same issue** as the leftover confirmation item in `docs/ccu_resource_statistics_design.md` §3.4 ("whether msId is a die-global number or a bank-local number") and should be merged into a single S0 ruling (see the A9 coordination item in §4.7.6).
>
> Semantic convention: `GetMsAddr` returns the "**host pointer** within the MS pool", `MsIdToAddr` returns the "**device VA**"; the two are related through the materialized region base (the `CcuDieView` of §4.5.4).

#### 4.4.4 rank Index Semantics (must be explicitly defined)

Today `AllocVirMem` uses `devPhyId - 1` as the window index, where `devPhyId` = the **Device table primary key** (starting at 1). Meanwhile the hcomm rankId comes from the ranktable; the two are not guaranteed to be equal.

**Design decision**: introduce `RankIndexResolver`, explicitly defining

```
rankIdx := Device.physical_id - 1     // fully consistent with the existing AllocVirMem, guaranteeing no already-allocated address is broken
```

and requiring:
- the CCU window index, the rtMalloc window index, and `VirtualMemBlock.rank_id` **must use the same rankIdx**;
- provide three-way mapping queries `rankIdx ↔ hcclRankId ↔ deviceKey` (data from the `Communicator` table; `store_dump_shm_data.cc` already builds the `deviceToRank` mapping);
- perform a **uniqueness assertion** once in the `InitClusterStaticTopoData` stage: `physical_id` is unique and contiguous across all Devices, otherwise rank windows would overlap.

> If "windows indexed by hcclRankId" is required in the future, that is a breaking change (it would alter every already-allocated VA) and needs its own project.

### 4.5 CCU Memory Materialization

This is the core of solving P1/P2/P3.

#### 4.5.1 Scheme: Reuse the Existing shm + DB Registration Mechanism

**Do not invent new IPC**. Let CCU memory go through exactly the same path as the on-chip memory buffers:

```
CcuMemoryService::EnsureCcuDieMemory(deviceKey, dieId)
  1. Query DB: Ccu(device_id, die_id).resource_addr != 0 ? → already created, go to Acquire
  2. rankIdx = Device.physical_id - 1
     dieBase = RankAddressSpace.CcuDieBase(rankIdx, dieId)
  3. memName = "CCU_R<rankIdx>_D<dieId>"
     hostPtr = MemoryManager::AllocMemByName(memName, backingSize)   // → /dev/shm/$HCCL_VM_RESOURCE_ROOT/
  4. MapDevPtrHostPtr(dieBase, hostPtr)                              // this process's VA→host cache
  5. insert PhyMemBlock{device_id, name=memName, size=backingSize, ref_count=1}
     insert VirtualMemBlock{start_ptr = dev_mapped_ptr = dieBase,
                            dev_mapped_end_ptr = dieBase + backingSize,
                            rank_id = rankIdx, device_id = deviceKey,
                            phy_mem_id, owner_pid, src_type = VIR_MEM_TYPE_CCU}
  6. UPDATE Ccu SET resource_addr = dieBase WHERE id = ccuId
```

**Benefits** (all existing capabilities, zero new code):
- on the runner side, `sim::AcquireDevPtrInNoHostProcess(ccuVa)` (`store_sim_shm_memory_common.cc:22`) queries directly by the `VirtualMemBlock.start_ptr` range and hits → returns the host pointer;
- on the proxy side, `GetRealPtrByAddr(ccuVa)` (`aclrt_memory_stub.cc:129`) hits directly by the `dev_mapped_ptr` range → **`LoadMicrocodeInstructionStub` no longer needs any special handling**;
- cross-process sharing is guaranteed by `HCCL_VM_RESOURCE_ROOT` (setenv'd by the main process, inherited through the chain).

> **⚠ Hard constraint 1: CCU shm must go through `MemoryManager::AllocMemByName`; switching to `DeviceMemoryManager::AllocPhyMem/AcquirePhyMem` is forbidden.**
> The latter embeds `CommPoolPolicy` (`store_sim_device_memory_manager.cc:72-90`): `kBigBlockThreshold = 200MB`, `kPoolSize = 4GB` (`include/store/store_sim_comm_pool_policy.h:19-21`); **in check-only mode, size ≥ 200MB gets diverted by `ShouldRedirect` into the all-rank shared `HcclCommPool`**. Once CCU memory is diverted, the CCU state of all ranks would alias onto the same pool → **cross-rank mutual overwriting**, reproducing only in check-only mode (precisely the checker's usual mode), at very high troubleshooting cost.
> The current headroom is ample, but the **constraint must be pinned in writing**: the `backingSize` of both A5/A6 is **72 MiB** (`resource_space_size`, §4.5.2), 128 MiB below the 200MB threshold.
> ⚠ That headroom **depends on two premises**; if either breaks, the risk immediately returns: ① `backingSize` takes the authoritative value rather than `max(regions ∪ ms)` (D10-supplement); ② if, after O12 confirms the WQE, `resource_space_size` is raised to ≥ 200MB.
> (An early version once estimated A5 = 192 MiB from level1's `CCU_MS_BASE=0x08000000`, only 8 MiB from the threshold — that MS base has been ruled **wrong** in §4.4.3, the estimate is void accordingly, and R1b drops from "high" to "low".)

> **⚠ Hard constraint 2: `GetRealPtrByAddr` filters by `device_id` and holds only for "this rank's CCU addresses".**
> Its query condition includes `Eq(&VirtualMemBlock::device_id, GetCurrDeviceKey())` (`aclrt_memory_stub.cc:133-138`), and the CCU row's `device_id` is the **owner rank**. Therefore the proxy's resolution of a **remote rank's** CCU VA inevitably returns nullptr; the runner side is unaffected (the query of `AcquireDevPtrInNoHostProcess` has **no device filter**, `store_sim_shm_memory_common.cc:28-31`; cross-rank works normally). If the proxy later needs to read a remote CCU (e.g. online reconciliation), a branch for `VIR_MEM_TYPE_CCU` that "skips the device filter" must be added, or the CCU row's `device_id` must be recorded as a wildcard.

> **Key prerequisite to confirm**: today `LoadMicrocodeInstructionStub` (`hccp_ccu_stub.cc:238`) calls `GetRealPtrByAddr` on `insinfo.resourceAddr`, and `0x123123123` **cannot** hit any `VirtualMemBlock`. This indicates that what hcomm passes back today is actually the address from its own `rtMalloc` (`resourceAddr` is only used to compute Variable/Event VAs; the instruction space goes through a separate malloc). This assumption must be verified before landing (see §6 O1); if it holds, after materialization the **simulator should provide the instruction space** instead, with hcomm directly using `ccuDieBase + 0`, eliminating one malloc and one address conversion.

#### 4.5.2 Backing Strategy: Sparse vs Partitioned (key decision)

| Scheme | Description | Memory cost (128 ranks) | VA cost | Complexity | Assessment |
|---|---|---|---|---|---|
| **A. Full-window backing** | One 1 GiB shm per die | `ftruncate` 256 GiB (tmpfs sparse, actually ≈ touched pages) | 256 GiB/process | Low | Sparse tmpfs files occupy no real memory, but both the `refCount`/`size` header fields of `ShmCreate` and the DB `size` become 1 GiB, and size-based logic such as `ExceedsCeiling` (`CommPoolPolicy`) would be falsely triggered |
| **B. Region-granularity backing** | One shm per region (9 per die) | ≈ 9.6 MiB × 2 × 128 = 2.4 GiB | Same | High (9×128×2 files + DB rows) | File-count explosion: at 1024 ranks ≈ 18k shm files |
| **C. Single-die sparse backing (recommended)** | One shm per die, `size = backingSize = ccu.resource_space_size` (A5/A6 **both** `0x4800000` = 72 MiB), `mmap` without `MAP_POPULATE` | Actually ≈ touched pages (typically < 12 MiB/die); `ftruncate` 72 MiB × 2 × 128 = 18 GiB sparse | 18 GiB/process | **Low** | ✅ Address translation unifies as `host = regionBase + (va - dieBase)`; any offset can hit, never failing due to an "unbacked hole" |

**C is recommended**, with the supplement:

- **`backingSize` takes the hcomm authoritative value `ccu.resource_space_size`; ★ do not derive it as `max(regions ∪ ms end)`**:

  Per `ccu_res_specs.h:24` `CCU_V1_V2_RESOURCE_SIZE = 72 * 1024 * 1024` and `ccu_res_specs.cc:765` `GetResourceSpaceSize()` returning that value (128 MiB for V3). Hand-computed comparison:

  | Chip | `max(regions ∪ ms end)` | hcomm authoritative value | Difference (unmodeled but must be backed) |
  |---|---|---|---|
  | A6 | `0x4800000` (72 MiB) | `0x4800000` (72 MiB) | 0 — **coincidentally equal** |
  | A5 | `0x940000` (**9.25 MiB**) | `0x4800000` (72 MiB) | **62.75 MiB** |

  On A6 the two derivations happen to coincide — **by luck**; on A5 they differ by 62.75 MiB. If derived as max, A5's backing would be only 9.25 MiB, while hcomm accesses space above `0x940000` (e.g. the SQ buffer region `[0x1000000, 0x3000000)`, see O12) → it would fall outside the mmap → `GetRealPtrByAddr` / `AcquireDevPtrInNoHostProcess` range queries fail and return nullptr, or the `CcuDieView` typed accessor dereferences a wild pointer into SIGSEGV.

  Loader validation 8: `max(regions ∪ ms end) ≤ resource_space_size ≤ die_size`.

  Composition of A6's 72 MiB: regions 1.53 MiB + unmodeled space `0x188000..0x4000000` of **62.47 MiB** + MS 8 MiB. This space and the untouched regions **occupy no real memory** (tmpfs sparse, billed by touched pages); they occupy only the `ftruncate` nominal length and VA reservation.

- ★ **The semantics of `regions[]` and `resource_space_size` must be kept distinct (D10 semantic supplement)**: `regions[]` describes the regions the **simulator needs to model/decode**, while `resource_space_size` is the **complete size of the resource space**; the difference between them is **intentional slack** (62.75 MiB on A5). It is **forbidden** to shrink `resource_space_size` just because the slack is large — it must equal hcomm's `CCU_V1_V2_RESOURCE_SIZE`, otherwise hcomm's accesses to unmodeled regions would go out of bounds.

- ⚠ **CCU shm must go through `MemoryManager::AllocMemByName`; going through `DeviceMemoryManager::AllocPhyMem/AcquirePhyMem` is forbidden** (hard constraint 1 of §4.5.1). The latter carries `CommPoolPolicy`; with `size ≥ kBigBlockThreshold (200MB)` in check-only mode it would be diverted into the all-rank shared `HcclCommPool` → cross-rank CCU states overwrite each other. The 72 MiB of A5/A6 leaves ample headroom below that threshold, but the constraint must be pinned in writing (see R1b).

- **No `regions[*].backed` field** (the original O3 is closed; see §6.2 for details). Scheme C relies on three interlocking premises: **C-1** one contiguous mmap per die covering `[0, backingSize)`; **C-2** VA→host is a single subtraction `hostBase + (va - dieBase)`; **C-3** the `CcuDieView` typed accessor of §4.5.4 has **no bounds checks**. If `backed:false` participated in the `backingSize` computation it would break C-1/C-3 (wild-pointer SIGSEGV); if it did not participate it would be dead configuration. And its benefit is always 0 — regions occupy only **2.13%** of `backingSize`; nobody writes PFE/JETTY/MISSION/LOOP/CHANNEL, so their resident memory is already 0 pages.

- **Lazy creation**: create only on first touch of that (rank,die) (trigger points: level2 `CCU_U_OP_GET_BASIC_INFO` / `SET_INSTRUCTION`, level1 `HcommCcuInsCreate`, runner `EnsureCcuResource`). In a 1024-rank scenario, only the ranks actually scheduled get created;
- provide `HCCL_VM_CCU_MEM_PREALLOC=1` to support pre-creation in the `start` stage on small topologies (to surface configuration errors earlier);
- provide `HCCL_VM_CCU_MEM_DISABLE=1` to fall back to the old process-private array mode (gray-release switch, see §9);
- **if VA/page-table/quota pressure is ever measured**, the correct convergence direction is a `backing_segments` segment model (explicitly declaring the contiguous segments to map, e.g. A6 `[{0x0, 0x188000}, {0x4000000, 0x800000}]`, skipping the 62.47 MiB of unmodeled space), with `CcuDieView` holding N segments + accessor segment lookup and bounds checks (which incidentally solves P10). **Note that it saves the `ftruncate` nominal length and VA reservation, not resident memory**, so it is not done without measured evidence.

#### 4.5.3 DB Row Lifecycle Isolation (must be handled)

`aclrt_memory_stub.cc` calls `PurgeFreedRowsOfDevice<PhyMemBlock/VirtualMemBlock>(deviceId)` before every `aclrtMalloc`, and `cmd_base_utils.cc:1540` also has `DeleteAll`. If CCU region rows were purged by mistake, the runner would instantly lose all CCU memory mappings.

**Countermeasure**: add `src_type = VIR_MEM_TYPE_CCU` (the existing enum has only `VIR_MEM_TYPE_DEV` etc.), and:
1. relax the `src_type` filter of `AcquireDevPtrInNoHostProcess` / `GetRealPtrByAddr` to `IN (DEV, CCU)`;
2. `PurgeFreedRowsOfDevice` explicitly excludes `VIR_MEM_TYPE_CCU`;
3. the `DeleteAll` path distinguishes by mode: allowed to clear on topology rebuild (because Ensure runs again), forbidden to clear when re-running a single operator;
4. the CCU row's `ref_count` semantics are defined as "number of mapping processes", maintained by `AcquireMemByName`/`ReleaseMemByName` (an existing mechanism).

#### 4.5.4 Runner-Side Refactoring: Backend Replacement, Not a Rewrite

Keep `CcuResourceManager`'s **external API unchanged** (none of the 35 executors need modification); only swap the storage backend from arrays to shm views:

```cpp
// Before refactoring (ccu_resource_v1.h:42-46)
std::array<uint64_t, XN_MAX> xn_[DIE_NUM];
std::vector<char>            ms_[DIE_NUM];

// After refactoring: hold a view onto the shm
struct CcuDieView {
    uint64_t dieBaseVa{0};     // device VA (ccuDieBase)
    char*    hostBase{nullptr};// shm host pointer
    uint64_t backingSize{0};
    // typed accessors built on CcuAddressSpace's region table
    uint64_t* Xn(uint16_t id)   { return reinterpret_cast<uint64_t*>(hostBase + xnOffset)   + id; }
    uint64_t* Cke(uint16_t id)  { return reinterpret_cast<uint64_t*>(hostBase + ckeOffset)  + id; }
    char*     Ms(uint16_t id)   { return hostBase + MsRegionOffset(id); }
    hcomm::CcuRep::CcuInstr* Instr(uint32_t id) { ... }
};
std::array<CcuDieView, DIE_NUM> views_;
```

Companion fixes (technical debt that must be handled together in this change, otherwise it would surface immediately after materialization):
- **P10**: all accessors get `rankId/dieId/id` bounds checks; out-of-range returns failure instead of UB;
- the `uint64_t → uint16_t` truncation of `GetCkeValue` (`ccu_resource_manager.cc:160-171`): clarify the CKE bit-width semantics (on real machines CKE is a 16-bit mask, but storage is 8B/entry);
- the wrong `xnId * 64` stride of `GetXnAddr` (`:364-376`): change to `entry_size` from the configuration, and fix the calls in `load_executor.cc:59` / `store_executor.cc:59` that pass the "value" as the "id";
- the out-of-bounds traversal of `cke_` (1024 entries) with `MS_NUM` (1536) by `DumpCcuCkeResouceInfo` (`:677`);
- `Init` overwriting `ccuResourceBaseAddr_` every time (`:62`, last-writer-wins): change to per-(rank,die) storage;
- `ccuExecutorMutex` (`ccu_resource_manager.h:123`) is declared but never locked: after materialization CCU memory becomes **cross-process shared**, so the concurrency model must be clarified (see §6 R2).

#### 4.5.5 Checker-Side Refactoring

- Delete the constant block and the 4 conversion functions in `ccu_all_rank_param_recorder_v3.cc:259-445`; hold a `const CcuAddressSpace*` instead;
- `StorageManager::InitCcuInfo` (`checker/.../storage_manager.cc:757-763`) fills, from configuration/DB, a base-address table **indexed by (rankIdx,die)** (the current `std::vector<uint64_t>` has only the die dimension — a direct manifestation of P3); the type of `AllRankParamRecorder::ccu_resource_base_addr_` is upgraded accordingly;
- new capability (previously impossible): the checker can optionally **directly read the shm the runner has laid down**, reconciling "static graph-construction verification + dynamic execution results";
- fill in missing validations: `msId < ms_num`, `ckeId < cke_num`, `xnId < xn_num` (today only LoadX/StoreX have the 0..16383 check, see §2.5); the MS slice of `GenSliceFromMs` currently **bypasses** the bounds check of `CheckSingleSlice` (`task_graph_single_task_check_v3.cc:557-559`) and should validate against the configured capacity after materialization.

#### 4.5.6 Proxy-Side Refactoring

| Location | Refactoring |
|---|---|
| `hccp_ccu_stub.cc:69-125` | `SetCcuV1/V2ResourceBasicInfo` → caps are derived and filled from `DeviceSpec::GetCaps()` (no longer reads a yaml `caps` section), and `resourceAddr` takes `Ccu.resource_addr` (real, per-rank) |
| `hccp_stub.cc:2089-2209` | `GetCcuMemInfo` → **branch on ccu_version**; the region table is generated from `DeviceSpec.regions` (fixing defects 1 and 2 of §2.3); `mem_va` uses the real dieBase+offset |
| `hccp_ccu_stub.cc:400-410` | Delete the `0x456000000/0x123000000` magic-number discrimination; use `CcuAddressSpace::IsInCcuWindow(addr) → (rankIdx, dieId)` instead (which also removes a derived hack of P3). Note: that check currently exists only in the A5 branch (gated by `devType == DEV_TYPE_950`), so the refactoring scope is correspondingly limited to the A5 path |
| `ccu_level1_res.cc:33-48` | Delete all literals `CCU_V1_CAPACITY`/`CCU_V2_CAPACITY`/`DIE_BASE_ADDR`/`V1_*_OFFSET`/`V2_*_OFFSET`; read `DeviceSpec` instead; `GetLayout()` is generated from configuration |
| `ccu_level1_res.cc:386-481` | The bump allocator stays unchanged (`SYNC_SLOT_NUM=4` now reads `reserved_sync_slots`); the `baseVa` computation switches to `CcuAddressSpace::ResIdToAddr` |
| `ccu_kernel_sim.cc:66-72` | **Delete the 5th MS address space** (`CCU_MS_BASE=0x08000000`, `CCU_MS_WINDOW_CAP=64MB`, die-even-split); use `CcuAddressSpace::MsIdToAddr` (fixing defect 3 of §2.3) |
| `topo_ascend_cluster_parser.cc:970` | `FillCcu()` fills in `resource_addr = ccuDieBase(rankIdx, dieId)` (fixing P7); at the same time the hardcoded `dieId < 2U` (`:1129`) reads `soc.die_num` instead |
| `store_dump_shm_data.cc:497-498` | Remove the "placeholder" comment and write the real value (fixing P8) |
| **5 sites of `strncmp(soc_version, "Ascend9xx", 9)`** | `hccp_ccu_stub.cc:134,258,513`, `ccu_level1_res.cc:494-498`, `aclrt_new_stub.cc:47-52`, `hccl_task_sequential_execute_v2.cc:103-105` → all switch to querying `DeviceSpec.ccu_version` (single-point mapping, eliminating the duplicated A5/A6 branches) |
| **`ParseDevType`** | `topo_cluster_ir.cc:137-152` **deleted entirely** — it only recognizes the exact `ascend950`/`ASCEND950`/`950` and **always returns `UNKNOWN`** for the real values `Ascend950DT_95A1`/`Ascend950`, and has **no 960 branch** (only 950/910B/910C/910D); it has rotted since A6 was introduced. Also delete the `devType` output at the call sites `topo_cluster_parser.cc:710` and `topo_cluster_dumper.cc:105`, and evaluate whether the `SimDevType` enum and the `Device.devType` field are removed together. `DevType` is derived from `DeviceSpec` instead |
| `ccu_resource_manager.h:41-50` + `ccu_all_rank_param_recorder_v3.h:37-46` | The two duplicate `CcuComponerntType` enums (all members carrying the `_A6` suffix and the "Componernt" typo) → unified as `devspec::CcuResType`. Also change the 8+ call sites: runner `sync_xn_wt_executor.cc:63,64,70,72,84`, `trans_mem_executor.cc:130`; checker `ccu_task_transform_instruct_a6_v3.cc:2312-2323,2366,2453-2463,2519` |

#### 4.5.7 rtMalloc Protection (P9 / Requirement 3.3)

##### 4.5.7.1 Triple Guarantee

| # | Guarantee | Mechanism | On violation |
|---|---|---|---|
| ① | The VA never falls into this rank's 2 GiB CCU | **per-segment first-fit** (a block must fall entirely within a single user_mem segment) + `IsInCcuWindow` assertions at both head and tail | Jump to the next segment; an assertion firing = internal error |
| ② | `VA + size` does not exceed this rank's 1 TiB ceiling | Still no fit after traversing all segments → **ERROR log + return nullptr** | ✅ Explicit error, no silent wrap-around |
| ③ | No intrusion into the next rank's window | Follows from ②: `maxVA = rankBase + 1TiB − 1 < next rankBase` (`0x8000000000 + 0x10000000000 = 0x18000000000` is exactly rank1's start — seamless, non-overlapping) | Same as ② |

★ Requirement 3.3 is **constructively guaranteed** by ①, no longer relying on any quota constant — this is the premise for deleting `alloc_guard.user_mem_limit`.

##### 4.5.7.2 ⚠ Why a "single global linear watermark" must not be used

A natural implementation concatenates the two user_mem segments into one linear space with a single scalar watermark and one mapping:

```
UserMemVaFromLinear(rankIdx, linear):  subtract linear segment by segment; on a hit, rankBase + seg.offset + linear
```

**It has a hole — allocated blocks would straddle the CCU gap**. Precise counter-example:

```
seg0 = [0, 0xE00000000)                        # 56 GiB
cur  = 0xDFFFFFF00                               # 0x100 bytes left in seg0
request alignedSize = 0x400

linear total check: 0xDFFFFFF00 + 0x400 = 0xE000000300 ≤ userMemTotal(0xFF80000000)   → ✅ passes
VA = rankBase + 0xDFFFFFF00
block = [rankBase+0xDFFFFFF00, rankBase+0xE000000300)
CCU window = [rankBase+0xE00000000, rankBase+0xE80000000)
→ the block tail intrudes 0x300 bytes into CCU die0 ❌
```

Therefore `RankAddressSpace` **does not provide** `UserMemVaFromLinear`; allocation must be done by the caller **iterating segments** (first-fit). The skip waste = `seg.size − cur`; since a request that does not fit implies `seg.size − cur < alignedSize` → **the waste is strictly smaller than a single request** (≤ `CommPoolPolicy::kPoolSize` 4 GB; typically KB–MB in practice). At the measured peak of 0.405 GiB vs seg0's 56 GiB, the normal path **never skips a segment; the waste is 0**.

##### 4.5.7.3 `AllocVirMem` Refactoring (`store_sim_device_memory_manager.cc:47-62`)

> ⚠ **A pre-existing defect discovered during implementation (O14)**: the call sites of `AllocVirMem` feed in **two different id spaces** —
> `aclrtMalloc:277` passes `GetCurrDeviceId()` (= `Context.device_id`, the DB primary key, **1-based**),
> while `aclrtReserveMemAddress:972`, `:444`, `:1040` pass `Device.physical_id` (the in-server local id, **0-based**;
> the first card legally being 0). Both share the same window sequence → the device with `physical_id=0` and the device
> with `PK=1` land in **the same rank window**. This problem predates the refactoring (`rankIdx = devPhyId - 1`
> uint64-wraps when `devPhyId==0`, producing junk VAs like `0xFFFFFF8000000000` that were never noticed because they
> are non-null). **S4 deliberately does not fix it** (it belongs to S2-2/O14); it only: ① takes the degraded path when
> `devPhyId == 0`, keeping behavior **bit-for-bit identical** to before the refactoring to avoid regressions; ② prints
> one WARN stating the problem. Measured evidence: the fixture of `test_aclrt_memory_stub` is exactly `physical_id = 0`
> (`:199`); if G0 rejected it outright, 4 test cases would flip from pass to fail.

```cpp
void* DeviceMemoryManager::AllocVirMem(uint64_t devPhyId, size_t size)
{
    // ── G2 size validity (★ fixes latent bug B3: size==0 used to return a non-null pointer and insert a
    //    zero-length VirtualMemBlock with start_end_ptr == start_ptr, which range queries Le&&Gt never hit) ──
    const uint64_t alignedSize = (static_cast<uint64_t>(size) + 7ULL) & ~7ULL;
    if (alignedSize == 0) { HCCL_VM_ERROR(...); return nullptr; }

    std::lock_guard<std::mutex> lock(m_virSizeLock);

    // ── G0 devPhyId == 0: the pre-existing id-space mismatch (O14); keep old behavior + warn ──────
    const bool devKeyIsZero = (devPhyId == 0);
    if (devKeyIsZero) { HCCL_VM_WARN("...physical_id(0-based) and Device PK(1-based) share the window sequence, see O14"); }

    const devspec::AddrSpace* addrSpace = devKeyIsZero ? nullptr : ResolveAddrSpace(devPhyId);
    if (addrSpace == nullptr || addrSpace->userMemSegs.empty() || addrSpace->rankStride == 0) {
        // ── Degraded path: no spec available, or devPhyId == 0 ───────────────────────
        // Fall back to the pre-refactoring linear bump (VA bit-for-bit identical, including the uint64 wrap of (0-1)),
        // but **newly add** a rank-window ceiling check (strictly better than before the refactoring: previously there was no ceiling at all).
        // ⚠ This path does not skip the CCU window; under normal conditions the spec can always be loaded from config/device/*.yaml
        //   (LoadAll reads only yaml and does not depend on the DB).
        constexpr uint64_t kFallbackBase = 0x8000000000;      // = yaml address_space.rank_base
        constexpr uint64_t kFallbackStride = 0x10000000000;   // = yaml address_space.rank_stride
        auto& cursor = m_deviceMemCursors[devPhyId];
        if (cursor.empty()) { cursor.assign(1, 0); }
        const uint64_t used = cursor[0];
        if (used > kFallbackStride || alignedSize > kFallbackStride - used) { HCCL_VM_ERROR(...); return nullptr; }
        const uint64_t va = kFallbackBase + (devPhyId - 1) * kFallbackStride + used;
        cursor[0] = used + alignedSize;
        return reinterpret_cast<void*>(va);
    }

    const uint64_t rankIdx = devPhyId - 1;                    // semantics unchanged (D5)

    // ── G1 (deleted) rank slot ceiling ─────────────────────────────────────────
    // ★ The original implementation failed outright on `rankIdx >= MaxRankSlots()` (= GetMaxRanks(), default 1024).
    //   That ceiling conflated "the cluster's rank count" with "the Device table primary key": rankIdx here is devPhyId-1,
    //   while aclrtMalloc passes the global Device primary key (= (serverKey-1)×cards + logicId + 1),
    //   so as soon as the cluster picks the 129th or later server (crossing superpods), the primary key exceeds 1024,
    //   and even 8-card cases would be judged "rank out of range" and fail allocation (measured: in a 32-card
    //   cross-superpod case, ranks 16~31 all failed).
    //   Now instead: no rank scale ceiling; the only hard constraint is that the VA computation must not overflow uint64
    //   (RankBase() returns 0 on overflow → allocation fails); the 47-bit width only warns per R4 (Va47BitRankLimit).
    const devspec::RankAddressSpace ras(*addrSpace);

    // ── G2 size validity (★ fixes latent bug B3: size==0 would return a non-null pointer and insert a
    //    zero-length block with start_end_ptr == start_ptr, which range queries Le&&Gt never hit) ──
    const uint64_t alignedSize = (static_cast<uint64_t>(size) + 7ULL) & ~7ULL;
    if (alignedSize == 0) {
        HCCL_VM_ERROR("alloc vir mem failed: devPhyId:{} invalid size {}", devPhyId, size);
        return nullptr;
    }

    std::lock_guard<std::mutex> lock(m_virSizeLock);
    // ★ Fixes latent bug B2: the original member was std::map<int, uint64_t>; the key is int but was
    //   indexed with uint64_t devPhyId → implicit narrowing; with devPhyId > INT_MAX the keys truncate/collide.
    //   Changed to per-segment cursors (semantics shift from "VA offset within the window" to "linear watermark within a segment").
    auto& cursors = m_deviceMemCursors[devPhyId];
    if (cursors.size() != ras->UserMemSegCount()) { cursors.assign(ras->UserMemSegCount(), 0ULL); }

    // ── G3 segmented first-fit: a block must fall entirely within a single user_mem segment (guaranteeing ①) ──────
    const uint64_t rankBase  = ras->RankBase(rankIdx);
    const uint64_t windowTop = rankBase + ras->RankWindowSize();
    for (size_t i = 0; i < ras->UserMemSegCount(); ++i) {
        const uint64_t segOff = ras->UserMemSegSegOffset(i);
        const uint64_t segSize = ras->UserMemSegSize(i);
        const uint64_t cur = cursors[i];
        if (cur > segSize || alignedSize > segSize - cur) { continue; }   // does not fit in this segment → next
        const uint64_t va = rankBase + segOff + cur;

        // ── G4 invariant assertions (defensive; the normal path should never trigger; guarantees ①③) ───────────
        uint32_t hitRank = 0, hitDie = 0;
        if (va < rankBase || va + alignedSize > windowTop ||
            ras->IsInCcuWindow(va, hitRank, hitDie) ||
            ras->IsInCcuWindow(va + alignedSize - 1, hitRank, hitDie)) {
            HCCL_VM_ERROR("alloc vir mem INTERNAL ERROR: devPhyId:{} va={:#x} size={:#x} "
                          "violates window/ccu invariant", devPhyId, va, alignedSize);
            return nullptr;
        }
        cursors[i] = cur + alignedSize;
        HCCL_VM_INFO("dev:{} rankIdx:{} seg:{} alloc vir mem:{:#x} size:{} (seg used {:#x}/{:#x})",
                     devPhyId, rankIdx, i, va, alignedSize, cursors[i], segSize);
        return reinterpret_cast<void*>(va);
    }

    // ── G5 exhaustion = guarantee ② "VA exceeding the device's 1 TiB ceiling must error out" ─────────────
    uint64_t used = 0, cap = 0;
    for (size_t i = 0; i < ras->UserMemSegCount(); ++i) { used += cursors[i]; cap += ras->UserMemSegSize(i); }
    HCCL_VM_ERROR(
        "alloc vir mem FAILED: devPhyId:{} rankIdx:{} req:{:#x} exceeds device address budget. "
        "rank window [{:#x},{:#x}) = {} GiB; ccu reserved {} GiB; "
        "user_mem total {:#x} ({} GiB), used {:#x} ({} GiB), all {} segment(s) full",
        devPhyId, rankIdx, alignedSize, rankBase, windowTop, ras->RankWindowSize() >> 30,
        ras->CcuWindowSize() >> 30, cap, cap >> 30, used, used >> 30, ras->UserMemSegCount());
    return nullptr;
}
```

Companion changes: delete the in-function `constexpr uint64_t deviceBase/deviceAddrStep` local constants (now provided by the spec); periodically log the per-segment watermarks (for capacity assessment, replacing the once-envisioned `HCCL_VM_STAT_USER_MEM_PEAK`).

##### 4.5.7.4 Zero-Regression Argument

| Argument | Data |
|---|---|
| Peak watermark of existing workloads | **0.405 GiB / rank** (measured from `log.txt`, 112 allocations, dev 1/9/10) |
| Distance to the segment-0 boundary (56 GiB) | **138× headroom** → all existing allocations land in segment 0 |
| VA formula inside segment 0 | `rankBase + 0 + cursors[0]`, **bit-for-bit identical** to the current `deviceBase + (devPhyId-1)*deviceAddrStep + m_deviceMemSizes[devPhyId]` |
| Conclusion | Already-allocated addresses are unchanged; the 19 golden `servers_info.json` files are unaffected |
| Rank-affinity extraction | `(va - rank_base) / rank_stride` remains correct — segment jumps change only the offset within the window, not the window affiliation; the checker's unused `SIM_MEM_MASKER = 0xFFFFFF0000000000` (`sim_common.h:39`) is also semantically unaffected |
| Reverse-computation consumer audit | The whole repository has exactly one producer of `rankBase + linear` (`store_sim_device_memory_manager.cc:57`); there is **no** `(va - rank_base) % rank_stride`-style reverse computation anywhere. All 7 VA→host resolutions go **by DB block**, not by window-linear: `AcquireDevPtrInNoHostProcess` (`store_sim_shm_memory_common.cc:37` `offset = devPtr - virMem.start_ptr`), `GetRealPtrByAddr` (`aclrt_memory_stub.cc:152`), checker `GetSlice` (`storage_manager.cc:247,252`) |
| Single-allocation ceiling | `CommPoolPolicy::kPoolSize = 4GB` + `ExceedsCeiling` remain in place; no giant-block risk |

##### 4.5.7.5 `FreeVirMem` Intentionally Does Not Reclaim VAs (option a)

`FreeVirMem` (`:65-68`) stays an empty implementation, but **a comment explaining why is mandatory**, otherwise later readers will take it for an omission:

> The free path only sets `is_freed=1` while **keeping the DB row** — a design documented at `aclrt_memory_stub.cc:474-482` and backed by production incident forensics (FR1 128p / R3K4 256p: during teardown, 43/48 remote address resolutions that missed did so more than 16.7s after the target row's deletion; keeping the rows lets slow ranks' late resolutions still hit). Its invariant is **"a marked row and an active row never coexist at the same address"**, and that invariant holds precisely because the bump allocator **never reuses addresses** — the 7 range queries (`store_sim_shm_memory_common.cc:28`, `aclrt_memory_stub.cc:97/139/1232/1321`, `device_arm/common/hccl_device_pub.cc:169/274`) all **deliberately omit the `is_freed` filter**. Once VAs were reclaimed and reused, the same address would be covered simultaneously by a "freed old row" and a "new active row"; `GetOneByPred` would return nondeterministically → resolution to the wrong shm block.

Budget adequacy: user_mem 1022 GiB vs a measured peak of 0.405 GiB (**2523× headroom**); the real first-failure points are `CommPoolPolicy::kPoolSize` (4GB) and the `/dev/shm` capacity. If reclamation is truly needed in the future, it must go through a "quarantine period / epoch barrier" scheme and re-verify the invariant above — the cost table of four candidate schemes is in **O13**.

#### 4.5.8 Third-Party Plugin Integration (Requirement 2.3 / G6)

- **C++ plugins**: link `device_spec` and use `RankAddressSpace` / `CcuAddressSpace` directly;
- **Python plugins (light_performance)**: a new `device_spec.py` loads the same yaml (`pyyaml` is already an existing dependency — `generate_cluster_topo.sh` already uses it); delete the constants and decoding logic ported from the checker in `ccu_graph_builder.py:221-294` / `register_model.py`;
- provide CLI export capability (reusing the existing subcommand framework of `src/cmd/`: inherit `CommandBase` + put one `CommandAutoRegister<T>` static instance in the file and it is automatically included in `CommandRegistry::CreateAll()`, **no registry change needed**):
  ```
  hccl-vm device spec show [<soc>]              # print the parsed specification + the 9 validation results
  hccl-vm device spec export <soc> -o x.json    # export JSON for non-C++/Python third parties
  hccl-vm device addr decode 0x18e00140008      # VA → (rank, die, region=CKE, id=1)
  hccl-vm device addr encode --rank 1 --die 0 --type CKE --id 1   # inverse → 0x18e00140008
  ```
  `decode` is extremely valuable for troubleshooting "where did this address come from"; `encode` gains value once user_mem becomes segmented mapping (computing VAs by hand gets harder). Both cost almost nothing to implement (reuse `CcuAddressSpace::AddrToResId` / `ResIdToAddr`).
- **DB path**: third parties can directly read the 6 `DeviceSpec*` tables of `hccl_sim.db` (§4.8), or dump via `hccl-vm table show DeviceSpec`; they must handle "tables empty (`start` has not run)" by falling back to the yaml.

### 4.6 The Unified Call Chain

```
hcomm initialization
  → RaTlvRequest(MSG_TYPE_CCU_GET_MEM_INFO)
      → GetCcuMemInfo: DeviceSpec(soc).regions × ccuDieBase(rank,die)   ★real addresses
      → CcuMemoryService.EnsureCcuDieMemory(devKey, die)                ★actually allocates shm
      → UPDATE Ccu.resource_addr = ccuDieBase
  → SimRaCustomChannel(CCU_U_OP_GET_BASIC_INFO)
      → baseinfo.resourceAddr = Ccu.resource_addr; caps = DeviceSpec::GetCaps()
  → HcommCcuVariableAlloc / EventAlloc (level1)
      → baseVa = CcuAddressSpace.ResIdToAddr(dieBase, XN|CKE, id)       ★real VA
  → CCU_U_OP_SET_INSTRUCTION
      → GetRealPtrByAddr(dieBase + 0) → shm host ptr                    ★direct hit, no special handling
  → rtCCULaunch → DB(task) → runner

runner (standalone process)
  → EnsureCcuResource: Ccu.device_id/die_id → dieBase
      → AcquireDevPtrInNoHostProcess(dieBase) → the same shm            ★shared with hccl-vm
      → CcuDieView directly reads/writes XN/CKE/MS
  → executor->Run(): write XN[id] = v  →  lands in shm

hcomm / proxy / checker (any process)
  → read XN[id]: AcquireDevPtrInNoHostProcess(dieBase + xnOff + id*8)     ★sees the runner's writes
```

### 4.7 soc_version Configuration Convergence (target state decided, implemented in phases)

#### 4.7.1 Current state: 5 occurrence sites, only 1 active

| # | Location | Current values | Actual downstream | Status |
|---|---|---|---|---|
| 1 | `cluster/*.yaml`<br>`server_list[].soc_version` | `Ascend950DT_95A1`<br>`Ascend960`<br>`Ascend960DT_961BY` | → `servers_info.json` → `topo_cluster_parser.cc:703-710` → `Device.socVersion` → DB `Device.soc_version` → 3 external APIs (§4.7.6) + the 5 `strncmp` sites | ✅ **The only active one** |
| 2 | `server_or_pod/*.yaml`<br>top-level `soc_version` (16 files) | `Ascend950` / `Ascend960` | Feeds only one log line in `generate_server_topo.sh:300`. The `:1439` fallback `hardware_type = soc_version.upper()` is **unreachable** (16/16 files have an explicit `hardware_type`); and the `topo_json` dict (`:1441-1448`) **contains no `soc_version` key at all** | ❌ **Dead configuration** |
| 3 | `generate_cluster_topo.sh:629-646`<br>fallback chain | — | `:637` by rootinfo filename regex `(ascend\d+)` (`extract_soc_version`, `:584-588`); `:643` reads `topo.json`'s `soc_version` → inherits #2; **that key does not exist — dead code**. And every `server_list` entry of the 22 cluster files explicitly writes the value, so the fallback chain **has never triggered** | ❌ **Half-dead** |
| 4 | `topo_meta/*.yaml` top-level `soc_version` | **None** of the 33 files in the repository have it | The C++ `ParseTopoMetaYaml` (`sim_common_api.cc:173-215`) reads only `meta`/`topology`, not `soc_version`. It exists only in the examples of `ai_skills/.../Ascend_ranktable_file_generation.md:68,83` and in `generate_ranktable.sh:287` (default `'unknown'`) | ❌ **Documentation ghost** |
| 5 | `device/*.yaml` (new in this design) | Single value | The sole authority in the target state; **completely ignored by the phase-0 loader** (§4.7.4) | 🆕 |

> The users' "can't tell the difference" confusion comes mainly from #2/#3/#4, the three **dead configurations** — they look authoritative but have no effect whatsoever.

**Verified key fact**: `server_topo ↔ soc_version` is **strictly 1:1** (16 groups, no crossing), so pushing the authority down to the server_or_pod / device layers **loses no information**:

| server_or_pod file | soc_version actually used by cluster | That file's hardware_type |
|---|---|---|
| `ascend960_server_topo_clos` / `pod_topo_clos` / `nc16_topo_clos` | `Ascend960` | `960D-clos-{8,72,16}P-topo` ✅ |
| `ascend960_server_topo_normal` / `_normal_hostdpu` / `x2_128p_..._normal` | `Ascend960DT_961BY` | **`950D-normal-...`** ❌ see R10 |
| `ascend950_server_topo_*` (10 files) | `Ascend950DT_95A1` | `950D-*` ✅ |

#### 4.7.2 Target State: Single Authority + Three-Layer Reference Chain

```
asset/cluster_model/config/
├── device/                     ★ the sole soc_version authority
│   ├── ascend950.yaml            soc_version: "Ascend950DT_95A1" + the full CCU specification
│   └── ascend960.yaml            soc_version: "Ascend960" (pending O8 normalization)
├── server_or_pod/              drop soc_version, add a device reference
│   └── ascend950_server_topo_normal.yaml
│         device: "ascend950"
├── cluster/                    drop server_list[].soc_version
│   └── ascend950_cluster_4_server_hf.yaml
│         server_list:
│           - {super_pod_id: 0, id_range: [0,3], server_topo: "ascend950_server_topo_hf.yaml"}
└── topo_meta/                  ★ needed by the mock-comm path (§4.8.7)
    └── 112.yaml
          device: "ascend950"   ← replaces the soc_version ghost field in the ai_skills docs
```

Resolution chain: `cluster.server_topo` → `server_or_pod/<x>.yaml` → `.device` → `device/<y>.yaml` → `soc_version` + the full CCU specification.

Reference resolution has an existing precedent: `find_server_topo()` (`generate_cluster_topo.sh:345-361`). And the `topo_bank/` and `config/super_pod/` directories **do not actually exist** (verified), so `find_server_topo`'s `'bank'` branch is a dead end → reference resolution needs to handle only the yaml case.

**Incidental benefit**: once the device spec hangs off the server_or_pod layer, **heterogeneous clusters (one cluster mixing different socs) become expressible** — today `soc_version`, though at the `server_list[]` entry level, is homogeneous across all 22 cluster files, so that capability has never been used.

#### 4.7.3 Phased Implementation

| Phase | Content | Change surface | When |
|---|---|---|---|
| **Phase 0 (this iteration)** | **Three-way coexistence**: cluster / server_or_pod / device each keep `soc_version`; the device yaml writes the field but **the loader completely ignores it** (§4.7.4); `server_or_pod` gains no `device:` reference; matching still uses `name` longest-prefix (§4.2.1) | **Zero topology-configuration changes, zero changes to the 19 goldens, zero external API changes** | S1 |
| Phase 1 | Delete the three dead configurations #2/#3/#4 (drop the field from 16 `server_or_pod` files; delete `extract_soc_version` and the `:637-646` dead fallback chain; clean the ai_skills ghosts); `server_or_pod` gains the `device:` reference | 16 yamls + 2 scripts + 2 docs | After the main scheme lands |
| Phase 2 | `cluster` drops `soc_version`; `generate_cluster_topo.sh` resolves via `server_or_pod.device` → the device yaml and writes the value into `servers_info.json` (suggest also adding a `device_spec` key, O11); the 19 goldens regenerate | 22 yamls + 1 script + 19 goldens | After phase 1 |
| Phase 3 | `topo_meta` gains the `device:` reference, wiring up mock-comm (33 files + `ParseTopoMetaYaml` + `generate_ranktable.sh`); the **O8 normalization ruling lands** | 33 yamls + 2 code sites | After phase 2 |

#### 4.7.4 Field Semantics of Phase 0 (decision (i))

The device yaml's `soc.soc_version` field **exists but is completely ignored by the loader** — not parsed, not used in matching, not used in validation, not written to the DB; it is for human reading only; the `DeviceSpec::socVersion` member is always the empty string.

⚠ **This must be recorded explicitly**: it is a known "exists but ineffective" field, of the **same kind** as #2 of §4.7.1 (the dead `soc_version` of `server_or_pod`). Both reference implementations carry a prominent comment at the top of the `soc:` section stating this and pointing to O8; this section is the design-side counterpart. If it is not written down in both places, later readers will mistakenly assume it takes effect (which is exactly how #2 became dead configuration).

In phase 0 the matching authority is still the `soc_version` of `cluster/*.yaml` + `name` longest-prefix (§4.2.1); validation 9 also scans the values from the topology configuration and **does not read** the `soc_version` inside the spec.

#### 4.7.5 Normalization TODO

See **O8**: choose one of `Ascend960` vs `Ascend960DT_961BY` for A6 (together with R10's `hardware_type` data error); to be handled after the main scheme lands.

#### 4.7.6 External Contracts That Must Be Preserved

`Device.soc_version` is **not an internal key** — it passes through verbatim to 3 external APIs. No convergence phase may break them unless O8 explicitly rules and accepts golden changes:

| API | Location | Notes |
|---|---|---|
| `aclrtGetSocName()` | `aclrt_device_stub.cc:477-497` | **Public ACL API**; `memcpy(SocName, devRes->soc_version, ...)` returns it verbatim to the application |
| `halGetSocVersion()` / `halGetChipInfo()` | `ascend_hal_stub.cc:237-247`, `device_arm/level2/proxy/ascend_hal_stub.cc:122-123` | **Driver HAL API**; `chipInfo->name` returned verbatim |
| `fe::PlatformInfoManager::InitRuntimePlatformInfos(device.soc_version)` | `aclrt_device_stub.cc:90` (comment `:77` "load platform_config ini") | Passed to the **CANN frontend** to look up platform configuration by soc name; the `HCCL_VM_ENABLE_PYTORCH=1` path (`docs/pytorch_guide.md`), **failure only WARNs → silent degradation** |

Also: `Device.soc_version` is a **CLI-writable column** and is used as a documentation example — the help text of `subcmd_table.cc:47` is literally `"Column to update (e.g., soc_version)"`, `cmd_table_utils.cc:600-604` has a TEXT-column special case for it, and `test/cmd/subcmd/subcmd_table_test.cc:123` uses it in test cases.

⇒ **The DB column is retained permanently**; only the **configuration source** converges.

#### 4.7.7 Coordination with `ccu_resource_statistics_design.md` (A9)

The resource taxonomy enumerated by that document (channel / instruction / Xn / GSA / CKE / MS / loop / mission) and this design's `regions[] + ms` are **the same taxonomy**, yet the two documents have **zero cross-references** (verified by grep: it contains no occurrence of `device_spec` / `config/device` / `resource_addr`), and it hard-references the region constants of `recorder .cc:259-269` and `MAX_LOADX_STOREX_ID_NUM(16383)` that S2 deletes.

**Requirements**: ① the statistics feature's "capacity denominator" (utilization = used / capacity) takes `DeviceSpec::GetCaps()` directly; ② the leftover confirmation item in `ccu_resource_statistics_design.md` §3.4 ("whether the msId converted out by `GetMSIdByAddr` is a die-global number or a bank-local number") is **the same issue** as §4.4.3 of this document — merge them into a single S0 ruling; ③ that document adds a dependency declaration. Otherwise, after the refactoring, "the address tables are unified, but the statistics side copied yet another set of constants" would recur (a 5th implementation).

### 4.8 Persisting DeviceSpec into the DB

#### 4.8.1 When and Where to Persist

```
hccl-vm start <cluster.yaml>
  → subcmd_start.cc:70   GenerateClusterTopo (bash+python generates JSON)
  → subcmd_start.cc:94   InitHvmEnv
  → cmd_base_utils.cc:503 InitClusterTopo
  → topo_ascend_cluster_parser.cc:303-334 → InitClusterStaticTopoData(:1010-1167)
       already batch-inserts Server / Host / Device / Ccu / Port / EndPoint / EndPointPortMapping
       ★ new: insert the 4 DeviceSpec* tables after the Device batch and before the Ccu batch
```

Incidentally removes the `// todo: get soc version from yaml file` hanging in `FillDevice` (`:956-968`).

#### 4.8.2 Table Structures (`Scope::Static` → RunnerDB `hccl_sim.db`)

```cpp
// include/runtime_state/sim_models.h, adjacent to Ccu(:156-162)
typedef struct {
    uint64_t id;                     // PK
    char     name[64];               // spec identifier = yaml file name ("ascend950"), UNIQUE
    uint8_t  ccu_version;            // 0=CCU_V1 1=CCU_V2 2=CCU_V3
    uint8_t  die_num;
    uint32_t spec_version;
    uint64_t rank_base, rank_stride, rank_window_size;
    uint64_t ccu_window_offset, ccu_die_size;
    uint64_t resource_space_size;    // = backingSize
    uint32_t reserved_sync_slots, count_xn_num;
    // ★ No user_mem_limit column (field deleted; user_mem derived from partitions)
    // ★ No soc_version column (decision (i): the phase-0 loader does not read that key)
    // ★ No gsa_count column (expressed by the GSA row of DeviceSpecRegion)
} DeviceSpec;

typedef struct { uint64_t id, spec_id; char name[32]; uint16_t type;
                 uint64_t offset, size; uint32_t entry_size, count; } DeviceSpecRegion;
typedef struct { uint64_t id, spec_id; uint32_t ccua_index; uint64_t offset, size; } DeviceSpecMsWindow;
typedef struct { uint64_t id, spec_id; uint32_t die_id; uint64_t offset; } DeviceSpecDie;
typedef struct { uint64_t id, spec_id; uint64_t offset, size; } DeviceSpecPartition;  // multi-segment user_mem + ccu
typedef struct { uint64_t id, device_id, spec_id; } DeviceSpecBinding;               // ★ see 4.8.4
```

Append 6 entries to the `Table(...)` list (currently 66 tables) of `db_sim_runner_ops.h`; the DDL macros are all in place (`Field/Version/PrimaryKey/Unique/Index/Text/Blob/Scope/AutoIncrement`, `:48-57`).

**Zero backend cost**: sqlite (`sqlite_engine.cc:984`) and mariadb (`mariadb_engine.cc:1063,1070`) both render DDL from the same metadata via `RenderCreateTable` — **no need to write two sets of CREATE TABLE statements**.

#### 4.8.3 Query Interfaces

Added to `db_sim_runner_common.{h,cc}` (adjacent to `GetCcuFromDeviceByDieId`, `:768`):

```cpp
HcclVmResult GetDeviceSpecByName(const std::string& name, sim::runtime::DeviceSpec& out);
HcclVmResult GetDeviceSpecByDeviceKey(uint64_t deviceKey, sim::runtime::DeviceSpec& out);  // via Binding
HcclVmResult GetDeviceSpecRegions(uint64_t specId, std::vector<DeviceSpecRegion>& out);
HcclVmResult GetDeviceSpecMsWindows(uint64_t specId, std::vector<DeviceSpecMsWindow>& out);
HcclVmResult GetDeviceSpecPartitions(uint64_t specId, std::vector<DeviceSpecPartition>& out);
bool LoadDeviceSpecFromDb(uint64_t deviceKey, sim::devspec::DeviceSpec& out);  // DB → in-memory object
```

#### 4.8.4 `Device` ⟷ `DeviceSpec` Association Choice

| Option | Approach | Assessment |
|---|---|---|
| ~~soc_version join~~ | `Device.soc_version` ⟷ `DeviceSpec.soc_version` (UNIQUE) | ❌ **Excluded by decision (i)** — the loader does not read the spec's `soc_version`; that column is always empty and cannot be joined |
| **Binding table (recommended)** | New `DeviceSpecBinding {device_id, spec_id}`, one row per device when `InitClusterStaticTopoData` persists (≤1024 rows) | ✅ Zero ambiguity, **does not touch the `Device` table** (avoids the unclear `Version(3)→(4)` semantics); the Python side can join directly |
| FK column | `Device` gains `device_spec_id`, `Version(3)→(4)` | Semantically the cleanest, but depends on O10 confirming the behavior of `Table(Version(n))` changes (the repository has no `ALTER TABLE` migration mechanism; only `ALTER ... AUTO_INCREMENT` was found, used for reset) |

This iteration adopts the **Binding table**; if O10 confirms that a version bump is safe, it can later be upgraded to an FK column and the Binding deprecated.

#### 4.8.5 Consumers

| Consumer | Approach |
|---|---|
| proxy L1/L2 | Query the DB directly (already in DB context; `GetCcuFromDeviceByDieId` is a precedent) |
| runner / checker | Prefer the DB (`LoadDeviceSpecFromDb`); on a miss fall back to `DeviceSpecRegistry` reading the yaml |
| light_performance | `db_reader.py` adds `DeviceSpec*` reads, reusing the read-only `hccl_sim.db` connection at `:566` (that file already uses `sqlite3.connect(f"file:{path}?mode=ro", uri=True)`); delete the constants ported from the checker in `ccu_graph_builder.py:221-294` / `register_model.py` |
| Third parties | Read the DB (6 tables) **or** `config/device/*.yaml`; also the `hccl-vm device spec show/export` CLI and `hccl-vm table show DeviceSpec` |

**★ Resolution caching (added during implementation, must-read)**: the `Db::` thin layer by contract **does not cache** (`db_sim_runner_ops.h`: every interface forwards exactly once to an atomic interface); every `GetById/GetOneByPred` is one SQL statement (one prepare+step for SQLite, one round trip for MariaDB), and all processes on the same machine share `data/hccl_sim.db` (WAL + busy_timeout 60s). Specification resolution happens to sit on the CCU hot path; querying directly every time would scale the read count with cards/channels/allocations (measured: L1 does 18 lookups per resource allocation and 6 per event addressing; checker startup does 385 for dual-die 128 cards and 3073 for 1024 cards; on A5 each channel costs 2 and cross-device channels' results are discarded). Hence the conventions:

| Layer | Approach |
|---|---|
| `GetDeviceSpec` / `GetCcuResourceBaseAddr` | Process-level cache (`Device.soc_version`, `(device,die) → base`); cache successful results only. Invalidation entry `ResetDeviceSpecCache()`, called after `InitClusterStaticTopoData` commits, on `hccl-vm table update Device.soc_version`, and on UT DB rebuild |
| `GetCurrDeviceId` | Thread-local memo (`ctxId → device_id`; `Context.device_id` is never rewritten once the row exists). Invalidation points: `SetCurrCtxTls`, `InvalidateCurrDeviceTls` (callers that bypass the former by directly deleting Context rows must call it explicitly, e.g. `aclrtDestroyContext`) |
| checker `ResolveAllCcuBaseAddrs` | Do **not** call the above per (device,die); instead do one full-table scan each of `Device` / `Ccu` + a resident `DeviceSpecRegistry` for the spec — 2 DB reads total (independent of card count) |
| Address-space objects of runner / store / checker | Each caches `CcuAddressSpace` per rank/device (`CcuResourceManager::AddrSpace`, `GetCcuAddrSpaceByDeviceId`, `DeviceMemoryManager::ResolveAddrSpace`) |
| A5 `ConfigChannelInfo` | First check `locDevice.id == rmtEndPoint.device_id` before resolving the die base (cross-device channels skip the lookup); the target state is still the pure computation `IsInCcuWindow` of §4.5.6 |

Basis for caching legitimacy: `Device.soc_version`, `Ccu.resource_addr`, and `DeviceSpec*` are all `Scope::Static`, written once by `InitClusterStaticTopoData` during the start stage, with no runtime rewrite path (the whole repository has only `ref_cnt` increments and whole-row deletions).

#### 4.8.6 Authoritative-Source Constraint

**The yaml is authoritative; the DB is a runtime artifact.** When the two disagree, the yaml wins and we fail-fast (cross-validation in §4.3.2). Third parties reading the DB must handle "tables empty (`start` has not run)" by falling back to the yaml.

#### 4.8.7 ⚠ The mock-comm Path Gap

Verified: `hccl-vm mock-comm <topo_meta>` → `InitHvmCommEnv` (`cmd_base_utils.cc:523`) → `ParseRanktableAndInitCommDomain` (`topo_ascend_cluster_parser.cc:346-370`) → `ParseRanktable` (`:1265-1355`, producing only `TopoMeta` = pod/server/device id mapping) → `InitCommunicationDomain` (`:382-421`).

**This path completely bypasses `InitClusterStaticTopoData`** → in mock-comm mode the `DeviceSpec*` tables cannot be persisted (the origin of the `Device`/`Ccu` rows on this path also needs confirming, see O9). Yet mock-comm is the main entry for the checker's single-operator verification.

The solution is self-consistent with the target state: `topo_meta/*.yaml` gains the `device:` reference (§4.7.2), landing in phase 3, which also cleans up the documentation ghost of #4. **Phase 0 / this iteration**: mock-comm goes through the "DB miss → fall back to reading the yaml" chain of §4.3.2; functionality is not blocked.

---

## 5. Key Design Decisions and Trade-offs

| # | Decision | Alternatives | Rationale |
|---|---|---|---|
| D1 | Configuration lives in `asset/cluster_model/config/device/`, YAML format | JSON; putting it in the `config/` root | Isomorphic with `cluster/`, `server_or_pod/`, `topo_meta/`, so install rules/test copies/golden cases can all be reused; YAML supports comments, and a specification file needs plenty of them |
| D2 | New `device_spec` static library, **pure computation with no IO side effects** | Stuffing the logic into `src/topo/` or `src/utils/` | runner/checker/proxy all link it; `topo` depends on the DB and IR, and plugins should not pull in heavy dependencies for that; a pure-computation library eases UT and Python alignment |
| D3 | CCU memory reuses `MemoryManager` + `PhyMemBlock`/`VirtualMemBlock` | A new dedicated shm table / anonymous shared mmap | The existing `AcquireDevPtrInNoHostProcess`, `GetRealPtrByAddr`, cross-process root, and refcount are all ready; **zero new IPC semantics**, lowest risk |
| D4 | Backing scheme C (single-die sparse, `size = max(regions ∪ MS windows)`) | A (full 1 GiB) / B (one file per region) / a `regions[*].backed` boolean switch | See the table in §4.5.2: A gets falsely hit by size-based policies, B explodes the file count, C balances translation simplicity with controlled residency. The `backed` switch was rejected — the benefit is always 0 (regions occupy only 2.13% of backingSize; sparse files are billed by touched pages), and it is mutually exclusive with premises C-1 (single contiguous mmap) / C-3 (accessor without bounds checks) of scheme C; O3 closed |
| D5 | rankIdx := `Device.physical_id - 1` | Use hcclRankId | Fully consistent with the existing `AllocVirMem`, **changing no already-allocated VA**; the hcclRankId approach is a breaking change with unclear benefit |
| D6 | CCU base addresses are **derived** from configuration, not hardcoded in yaml | yaml directly lists absolute addresses per rank | Rank counts can reach 1024 — enumeration is infeasible; the derivation formula needs only 4 constants and naturally guarantees per-rank uniqueness (solving P3) |
| D7 | Three-path distribution (yaml / DB / on-disk) + cross-validation | yaml only | proxy stubs are most natural in DB context (`GetCcuFromDeviceByDieId` already reads that row); the offline checker has only the on-disk files; cross-validation catches "the config changed but the topology was not regenerated" at the earliest moment |
| D8 | `CcuResourceManager`'s external API stays unchanged; only the backend is swapped | Rewrite the executor layer | The 35 executors + simulator are the parts this refactoring **does not need to touch**; freezing the API confines the change surface to 1 class |
| D9 | Keep the `HCCL_VM_CCU_MEM_DISABLE` gray-release switch | Switch directly | CCU memory materialization has a large blast radius (proxy/runner/checker); a revertible gray path is needed |
| D10 | **The device yaml is the single authority for device specifications**: address space partitioning, device base and die offsets, CCU region layout, MS layout, and capacity figures are all derived from yaml, and the four internal layout tables of L1/L2/runner/checker are all deleted | Keep one side's live tables (e.g. "A5 replicates the current `GetCcuMemInfo` table") | The macro scheme (device base + die offsets) and the fine partitioning (CCU-internal region/MS layout) share one origin — the same yaml; the adjudication of A5's two existing layouts thereby shifts from "which side to keep" to "all yield to the yaml" (initial values verified against hcomm's `ccu_res_specs`, already done; see §4.2.4/R5) |
| **D10-supplement** | ⚠ **The semantic boundary of D10**: `ccu.regions[]` describes the regions the **simulator needs to model/decode**, while `ccu.resource_space_size` is the **complete size of the resource space**; the difference between them is **intentional slack** (62.75 MiB on A5, 0 on A6). It is **forbidden** to shrink `resource_space_size` just because the slack is large | Also deriving `resource_space_size` as `max(regions ∪ ms)` | It must equal hcomm's `CCU_V1_V2_RESOURCE_SIZE` (`ccu_res_specs.h:24`), otherwise hcomm's accesses to unmodeled regions (e.g. the SQ buffer `[0x1000000,0x3000000)`, O12) would fall outside the mmap. Validation 8 guarantees only `max ≤ resource_space_size`, not equality |
| D11 | **The single authority for soc_version is the device yaml**, reference chain `cluster → server_or_pod → device` (three isomorphic layers) | Keep cluster as the authority (the device yaml declares no soc_version); or the device yaml lists a soc_version list | Eliminates the users' "3 soc_versions, can't tell them apart" confusion; `server_topo ↔ soc_version` verified **strictly 1:1** (16 groups, no crossing) → pushing down loses no information; hanging the device spec off the server_or_pod layer also makes **heterogeneous clusters expressible**; reference resolution has the `find_server_topo()` precedent (`generate_cluster_topo.sh:345-361`), and the `topo_bank`/`super_pod` directories do not exist, so only the yaml case needs handling |
| D12 | **Phased implementation**: phase 0 (this iteration) keeps three-way coexistence; the device yaml's `soc_version` field exists but **the loader completely ignores it**; normalization waits until after the main scheme (phases 1-3) | One-shot convergence (this iteration would change 22 cluster + 16 server_or_pod + 33 topo_meta + 19 goldens) | One-shot convergence drags in 3 external APIs (§4.7.6), 19 goldens, 2 generation scripts, and ai_skills docs, and depends on O8's A6 normalization ruling (itself dependent on measuring CANN's `InitRuntimePlatformInfos`) — it should not be coupled with the CCU main scheme. Phase 0 achieves **zero topology-configuration changes, zero golden changes, zero external API changes** |
| D13 | `Device` ⟷ `DeviceSpec` associated via a **Binding table** | `Device.soc_version` join (excluded by decision (i), the column is always empty); adding an FK column to `Device` (needs `Version(3)→(4)`) | Zero ambiguity, does not touch the `Device` table, avoids the unclear `Table(Version(n))` change semantics (the repository has no `ALTER TABLE` migration mechanism); the Python side can join directly. If O10 confirms version bumps are safe, it can later be upgraded to an FK column |
| D14 | **user_mem uses multiple `partitions` explicitly tiling (option A)**, `alloc_guard` is deleted, the available quota = `Σ user_mem segments` = 1022 GiB; allocation uses **per-segment first-fit** | Option B: delete `partitions`, make `ccu.window_offset` self-describing, user_mem computed by the library as the complement; or keep `alloc_guard.user_mem_limit = 0xE00000000` (56 GiB) | With A the window partitioning is auditable at a glance in the yaml; adding a future reserved region (AIV UB etc.) is just manually adding a partition, consistent with "no `other_reserved` field" (Q1); A's only weakness (possibly not tiled / overlapping) is fully covered by validation 5. **The 56 GiB ceiling is a compensating value for when a linear bump allocator cannot skip the ccu hole**; it becomes obsolete with per-segment first-fit and would artificially cut the available quota by 94.3% |
| D15 | **GSA has no standalone `gsa:` key**, expressed by `regions[type=="GSA"]` (one region if present, nothing if absent); `GetCaps().gsa_num` derives as "0 when the entry is missing" | A5 writes a region + standalone `gsa:{count:3072}`, A6 writes `gsa:{count:0}` | The standalone key and `regions[GSA].count` are two copies of the same number (measured redundant on A5); and "A6 has no GSA" would be expressed in two forms (standalone count:0 vs no region entry) — an inconsistent schema |
| D16 | **The WQE / SQ buffer region is not modeled** (no such entry in `regions`) | Add a `size 32 MiB` region per hcomm's `CCU_V1_WQE_BASIC_BLOCK_OFFSET=0x1000000` | That offset is reverse-engineered from hcomm code and **not confirmed by hardware specs**; putting it into the configuration would be mistaken as authoritative (better to omit than to err). Deleting it is safe: its full range `[0x1000000,0x3000000)` is already fully covered by `resource_space_size = 72 MiB`; hcomm's writes land inside the backing and the simulator does not interpret them. ⚠ But that safety **depends on D10-supplement** (backingSize takes the authoritative value) — if it reverted to max derivation, A5's backing would be only 9.25 MiB and would inevitably go out of bounds. Tracking: O12/T13 |
| D17 | **Do not reclaim freed device VAs** (`FreeVirMem` stays an empty implementation); only guarantee the 1022 GiB budget + watermark logging | Implement VA reclamation (free list / tail rollback) | Reclamation would break the invariant documented at `aclrt_memory_stub.cc:474-482` and backed by production incident forensics — "a marked row and an active row never coexist at the same address" (the FR1 128p / R3K4 256p fixes), while the 7 range queries **deliberately omit the `is_freed` filter**. Budget adequacy: 1022 GiB vs a measured peak of 0.405 GiB = **2523× headroom**; the real first-failure points are `kPoolSize` (4GB) and `/dev/shm`. The cost table of four reclamation schemes is in **O13** |

---

## 6. Risks and Open Questions

### 6.1 Risks

| ID | Risk | Level | Mitigation |
|---|---|---|---|
| R1 | **shm residency/nominal length exceeding expectations**. The `backingSize` of both A5/A6 is **72 MiB** (`CCU_V1_V2_RESOURCE_SIZE`); 128 ranks × 2 dies = **18 GiB** of sparse files; when MS is touched at scale the residency approaches that value. `/dev/shm` defaults to 50% of memory | Medium | ① Lazy creation (only scheduled ranks); ② `backingSize` takes `resource_space_size` (72 MiB) — full backing by the 1 GiB die window is **forbidden**; ③ provide `HCCL_VM_CCU_MEM_DISABLE`; ④ in the `start` stage, check `/dev/shm` free space and warn by `ranks × die_num × backingSize`; ⑤ if VA/page-table pressure is measured, evaluate the `backing_segments` segment model (§4.5.2).<br>★ An early version once estimated "A5 = 192 MiB → 48 GiB (2.7× A6)"; that estimate was based on level1's **wrong** `CCU_MS_BASE=0x08000000` (ruled wrong in §4.4.3) and has been corrected |
| R1b | **If CCU shm mistakenly goes through `AllocPhyMem`, it gets diverted by `CommPoolPolicy`**. `kBigBlockThreshold = 200MB` (`store_sim_comm_pool_policy.h:19`); in check-only mode `ShouldRedirect` diverts large blocks into the all-rank shared `HcclCommPool` → **cross-rank CCU states overwrite each other**, reproducing only in check-only (the checker's usual mode), extremely hard to troubleshoot | Low (72 MiB is well below the threshold) → but the constraint must be pinned | CCU shm **must** go directly through `MemoryManager::AllocMemByName`; going through `DeviceMemoryManager::AllocPhyMem/AcquirePhyMem` is forbidden (hard constraint 1 of §4.5.1); add a UT asserting that in check-only mode the CCU row's `phy_mem_id` does not point to `HcclCommPool`; if, after O12 confirms the WQE, `resource_space_size` is raised to ≥200MB, this risk immediately returns to high |
| R2 | **Cross-process concurrent writes to CCU memory**. After materialization, runner and proxy/checker can access the same shm simultaneously; `ccuExecutorMutex` (`ccu_resource_manager.h:123`) is declared but never used | High | Clarify the concurrency model: the runner is the **sole writer** of CCU state; other processes are read-only. If online checker reconciliation is needed, go through `ShmHead.lock` (`store_sim_shm_ops.h:20` already has the field) or read-write snapshots. **Must be settled at design review** |
| R3 | **DB rows purged by mistake** (`PurgeFreedRowsOfDevice` / `DeleteAll`) | High | Add `VIR_MEM_TYPE_CCU` and explicitly exclude it on all cleanup paths (§4.5.3); add UT coverage for "after malloc the CCU row is still there" |
| R4 | **VA bit width**. `rank_base + 1024 × 1TiB = 0x4008000000000` needs 51 bits, exceeding the 47-bit canonical user VA (< 2^47). Exact boundary: the window **start** exceeds 47 bits at rank ≥ 128 (rank127 starts at `0x7F8000000000` < 2^47; rank128 starts at `0x808000000000` > 2^47); the window **top** exceeds from rank ≥ 127 | Medium | The current `AllocVirMem` **already has the same problem** — not introduced by this change. To confirm: whether these values were ever dereferenced on the host side or used for `mmap` (the exploration conclusion is token-only, mapped via the DB). Measures: loader validation 7 emits a bit-width warning; the documentation states "simulated device VAs are not host-dereferenceable"; if real semantics for >127 ranks are needed, consider shrinking `rank_stride`.<br>★ **Extending user_mem to 1022 GiB does not change the threshold**: even with the old 56 GiB ceiling, rank127's top `0x7F8000000000 + 56GiB = 0x806000000000` already exceeds 2^47; and rank-affinity extraction `(va - rank_base)/rank_stride` is unaffected by segmented jumps (§4.5.7.4) |
| R5 | **hcomm behavior changes after the A5/A6 region layouts are unified**. A single A5 today has two CCU-internal layouts (the L2 `GetCcuMemInfo` table vs L1 `CcuResLayout` V1, §2.3 defect 1); after unification one side's output must change | Medium | **The layout takes the device yaml as the single authority (D10)**: the four internal tables of L1/L2/runner/checker are all deleted, unified to read `DeviceSpec.regions`, with no "A5 replicates the current table" branch; S0 measures how hcomm consumes the table returned for `MSG_TYPE_CCU_GET_MEM_INFO` (`hccp_stub.cc:2220`) — if it is informational reporting only, the yaml takes full effect; if hcomm has a built-in layout expectation (`ccu_res_specs.{h,cc}`), calibrate the yaml values against it; golden tests pin the byte sequence of `ccu_mem_rsp` **after unification** |
| R6 | **hcomm allocation failures after capacity figures are unified**. If the proxy-reported `xnNum` drops from 16384 to the runner's 4096, hcomm's CCU→AICPU fallback might trigger (`ccu_northbound_call_sequence.md:224-343`) | Medium | Unify to the **real-machine value 16384** and expand the runner array to 16384 (16384 × 8B × 2 dies = 256 KiB, acceptable). The direction is "raise the runner", not "lower the proxy" |
| R7 | **Channel array out of bounds**. V2 reports `channelNum=1024`; runner `MAX_CCU_CHANNEL_NUM=128` | Medium | Same as R6: array widths become configuration-driven; `RankChannelInfo` changes from `std::array<...,128>` to a container sized by configuration |
| R8 | On-disk format changes affect the offline checker and historical data | Low | The `ccu0/1_resource_base_addr` fields' **position and type are unchanged**; only the values change from magic numbers to real values; old files remain parseable (see §9) |
| R9 | **soc_version convergence breaking external contracts**. `Device.soc_version` passes through verbatim to 3 external APIs (`aclrtGetSocName`, `halGetSocVersion`/`halGetChipInfo`, CANN `InitRuntimePlatformInfos`); the third one **fails with only a WARN → silent degradation**, and CANN's acceptance of family-level names cannot be verified on this machine | Medium | Phased (D12): phase 0 has zero topology-configuration and zero value changes; before phase 2 changes values it **must** first measure the return values of `InitRuntimePlatformInfos("Ascend960")` vs `("Ascend960DT_961BY")` (S0-a); after phase 2, compare the 19 goldens and `aclrtGetSocName` output byte by byte |
| R10 | **A6 topology configuration self-contradictory**. 3 `ascend960_*_normal*` files have `hardware_type` written as **`950D-*`** (A5's), while the 3 `*_clos` files correctly have `960D-clos-*`; and the soc_version split (`Ascend960DT_961BY` vs `Ascend960`) **aligns exactly** with this error → strong suspicion that `Ascend960DT_961BY` is a leftover copied from an A5 template in the same batch, not fully cleaned up. `hardware_type` has real consumers: `aclrt_device_stub.cc:793-796` searches it for `"POD"/"pod"` via `ACL_DEV_ATTR_DEVICE_FORM_FACTOR` to determine the form (via `db_sim_runner_common.cc:1024` → `Server.hardware_type`); `950D-normal-0plus8-8P-topo` contains no POD → judged `ACL_DEVICE_FORM_FACTOR_A_K` | Medium | **Possibly a live bug**: if these A6 configs were meant to be POD form, the form judgment is wrong. Rule together with S0-a; when O8 normalizes, also fix `hardware_type`'s `950D` → `960D`. Note this issue is **independent of this refactoring** — it exists even without soc_version convergence |

### 6.2 Open Questions (to be settled at review)

| ID | Question | Impact | Suggestion |
|---|---|---|---|
| O1 | Is the `insinfo.resourceAddr` that `LoadMicrocodeInstructionStub` passes today an address hcomm malloc'd itself, or `resourceAddr + offset` returned by `GET_BASIC_INFO`? If the latter, it currently must return `nullptr` and fail — yet the test cases pass | Determines whether the instruction space can be provided directly by the simulator | Add logging and measure the A5/A6 `SET_INSTRUCTION` inputs once; decide based on the result whether the optimization at the end of §4.5.1 is feasible |
| O2 | In multi-process-per-rank deployment, does `DeviceMemoryManager`'s per-segment watermark (`m_deviceMemCursors`, formerly `m_deviceMemSizes`) need to be shared across processes? | Affects in-rank address uniqueness | Confirm the deployment form: one process per rank (different devPk per process) → not needed; single process with multiple ranks → already in-process shared, also not needed |
| ~~O3~~ | ~~Whether "partial regions not backed" needs support~~ | — | **Closed (no `backed` field)**. Reasons: ① tmpfs sparse files are billed by **touched pages**, not by the `ftruncate` length; the resident memory of PFE/JETTY/MISSION/LOOP/CHANNEL, which the simulator never reads or writes, is naturally 0 — marking them false saves 0 bytes; ② on A6 the 8 regions together occupy only **2.13%** of `backingSize` (1.53 MiB / 72 MiB), and `backingSize` is determined by the **MS window end**, independent of regions; ③ if `backed` participated in the `backingSize` computation, the excluded regions' VAs would fall outside the mmap — paths going through DB queries fail gracefully (return nullptr), but the `CcuDieView` typed accessor of §4.5.4 has **no bounds checks** → wild-pointer SIGSEGV, directly violating premises C-1/C-3 of scheme C; ④ making it actually work would require per-region segmented mmap, i.e. degrading to scheme B already rejected by D4 (file-count explosion + the "one subtraction" translation formula voided). **If VA/quota pressure is measured later, switch to the `backing_segments` segment model (which also solves P10 bounds checks), not a boolean switch.** |
| O4 | The `Ccu` table currently has exactly 2 rows per device (`topo_ascend_cluster_parser.cc:1125-1133` hardcodes `dieId < 2U`). If `die_num` becomes configurable in the future, the DB row count must follow | Affects G1 completeness | Change to read `soc.die_num` this iteration, but support only 1/2; >2 reports "not yet supported" |
| O5 | `CcuResourceManager`'s first parameter is **deviceId** on the `EnsureCcuResource` path but **rankId** on the legacy path (`_v2.cc:44-45,123` vs `storage_manager.cc:326`). After materialization these must be unified | Determines the CCU memory index key | Unify on `deviceKey` (DB primary key) and rename the API parameter to remove ambiguity; the legacy path (`RunVirtualRuntime`) has no caller — recommend deleting it in the same pass |
| O6 | Does the checker need the new capability of "online reading of the runner's shm for dynamic/static reconciliation"? | Affects the R2 concurrency model | **Not this iteration** (the checker stays read-only on configuration + on-disk data); unify the address model first; reconciliation is a later, separate feature |
| O7 | Do the `compute` / `bandwidth` sections land this iteration? | Affects workload | Suggest only schema placeholders this iteration (values 0 / not consumed), converging `light_performance/sim_config.json` and `TaskSchedulerDevice` in phase 2. **Progress**: the `bandwidth` section landed in phase 2 (T11 ✅; `sim_config.json`/`bw_profile.json` fully converged into the device yaml and **deleted**, `light_performance/device_spec.py` reads the yaml directly); the `compute` section and C++-side persistence remain placeholders |
| **O8** | ⚠ **TODO: A6 soc_version normalization**. Two values exist live for A6 — `Ascend960` (3 `*_clos` configs) and `Ascend960DT_961BY` (3 `*_normal*` configs) — while one device spec can declare only one. Three ways out: **(a) normalize** to a single value (recommended, but changes `aclrtGetSocName()` return values + 19 goldens, and requires first measuring CANN's `InitRuntimePlatformInfos` acceptance, see R9); **(b) build two A6 specs** + an `inherits:` mechanism (the CCU layouts are 100% identical; copy-maintenance must be avoided); **(c) list variants inside the spec, selected by server_or_pod** (❌ soc_version again exists in two places, violating D11). **Along with this**: fix R10's `hardware_type` written as `950D-*` data error | Blocks §4.7.3 phases 2/3; does not block phase 0 (this iteration) | **Handle after the main scheme (S1-S6) completes**. Phase 0 relies on `name` longest-prefix matching; both values hit `ascend960`, so functionality is unblocked |
| **O9** | **The mock-comm path** (`InitHvmCommEnv` → `ParseRanktableAndInitCommDomain` → `ParseRanktable` → `InitCommunicationDomain`) **bypasses `InitClusterStaticTopoData`**, so in that mode the `DeviceSpec*` tables cannot be persisted; the origin of the `Device`/`Ccu` rows on this path also needs confirming | mock-comm is the main entry for the checker's single-operator verification | Phase 0: covered by the "DB miss → fall back to reading the yaml" chain of §4.3.2 (**a hard requirement, not an optional optimization**). Phase 3: `topo_meta/*.yaml` gains the `device:` reference (§4.8.7), incidentally cleaning the documentation ghost of §4.7.1 #4 |
| **O10** | What are the semantics of changing n in `Table(..., Version(n))`? Table rebuild or migration? (The repository has no `ALTER TABLE` migration mechanism; only `ALTER ... AUTO_INCREMENT` was found at `mariadb_engine.cc:3691`, used for reset) | Determines whether D13 can upgrade from a Binding table to an FK column on `Device` | Read the `RenderCreateTable` call chain of `sqlite_engine.cc:984` / `mariadb_engine.cc:1063` + try one version bump and observe. **This iteration uses the Binding table and does not depend on this conclusion** |
| **O11** | Should `servers_info.json` gain a `device_spec` key? | With it, C++ needs no prefix matching (cleaner), but all 19 goldens change | Suggest adding in phase 2. Note `ParseServersInfoJson` (`topo_cluster_parser.cc:670-724`) must read it in sync |
| **O12** | ⚠ **TODO: the WQE / SQ buffer region's location and offsets are not confirmed by hardware specs; not modeled this iteration (D16)**.<br>**hcomm-side evidence**: `ccu_res_specs.h:32` `CCU_V1_WQE_BASIC_BLOCK_OFFSET = CCU_V1_CCUM_OFFSET + 0x800000 = 0x1000000`; `ccu_jetty_ctx_mgr.cc:149` `GetSqeBuffVa` → `:172` `sqeBuffVa = ccuResBaseVa + 0x1000000 + jettyCtxId × CCU_SQ_BUFFER_SIZE(256K)`; `:222` triggered by `jettyType == CcuJettyType::CCUM_CACHED_JETTY`, **not version-gated** (shared by V1/V2). Full range `[0x1000000, 0x3000000)` = 32 MiB (128 jettys × 256K)<br>**Safety**: that range is fully covered by `resource_space_size = 72 MiB` → hcomm's writes land inside the backing and the simulator does not interpret them — **no out-of-bounds risk**. ⚠ But this conclusion **depends on D10-supplement** (backingSize takes the authoritative value, not max derivation) — A5's `max(regions ∪ ms)` is only 9.25 MiB, and deriving by max would inevitably go out of bounds<br>**Follow-ups**: ① after confirming the offset, manually add a region at `offset 0x1000000` (`size 0x2000000`, `entry_size 0x40000`, `count 128`) and re-check validation 8; ② confirm whether CheckerL2's `ConfigJettyInfo` (`hccp_ccu_stub.cc:467`) reaches the `CCUM_CACHED_JETTY` branch<br>**Related constants for reference**: `CCU_ONE_WQE_SIZE=64`, `CCU_WQE_NUM_PER_SQE=4` (URMA constraint: each SQE contains 4 WQEBBs), `CCU_MIN/MAX_SQ_DEPTH=16/256`, `CCU_WQEBB_RESOURCE_NUM=4096`, `CCU_START_TA_JETTY_ID=1024` (consistent with "CCU [1024,1151]" of `sim_capacity_limits.h:133-147`) | Blocks no phase (the 72 MiB backing already covers it) | Adapt separately after confirmation (user decision: do not modify for now, since the exact location and offsets are unconfirmed) |
| **O13** | **Whether to implement device VA reclamation** (`FreeVirMem` is currently an empty implementation; the watermark only grows). This iteration's decision is **not to do it** (D17); the costs of four schemes are recorded here to avoid repeated re-proposals:<br>**c1** add `Eq(is_freed, 0)` to the 7 range queries → ❌ **directly reverts the FR1/R3K4 fixes** (slow ranks' late cross-rank resolutions miss again)<br>**c2** add a `generation`/`epoch` column; queries take the latest generation → ❌ semantics cannot be made self-consistent ("late resolutions need old rows" directly contradicts "take the latest generation"), and needs 7 query changes + a column + a version bump<br>**c3** **quarantine-period reclamation**: freed ranges go into quarantine until all ranks pass a round/epoch barrier before reuse (can reuse the existing `<RESOURCE_ROOT>/round_slots` of `hccl_proxy_round_slot.h`) → ⚠ feasible but an **independent project**, comparable in size to S3<br>**c4** tail-only rollback (roll the watermark back when the freed block happens to be the topmost) → ❌ after rollback the next allocation reuses that range anyway, equally breaking the invariant, unless the row is hard-deleted at the same time (which reverts the fixes again) | VA accumulation over long-running case sequences | **Not this iteration**. The budget is ample (1022 GiB vs a measured peak of 0.405 GiB = 2523× headroom); the real first-failure points are `kPoolSize` (4GB) and `/dev/shm`. If exhaustion is ever measured, go with **c3** and re-verify the invariant of §4.5.7.5 |
| **O14** | ⚠ **The call sites of `AllocVirMem` feed two different id spaces** (discovered during S4 implementation; predates the refactoring): `aclrtMalloc:277` passes `GetCurrDeviceId()` (= `Context.device_id`, the DB primary key, **1-based**), while `aclrtReserveMemAddress:972`, `aclrt_memory_stub.cc:444`, `:1040` pass `Device.physical_id` (the in-server local id, **0-based**, the first card legally 0; from `topo_ascend_cluster_parser.cc:959` `physical_id = deviceIn.localId`). Both share the same rank window sequence ⇒ the device with `physical_id=0` and the device with `PK=1` land in **the same window**, and addresses may overwrite each other; and `rankIdx = devPhyId - 1` uint64-wraps when `devPhyId==0`, producing junk VAs like `0xFFFFFF8000000000` (long unnoticed because they are non-null).<br>**Evidence**: the fixture of `test/proxy/sqlite/aclrt_memory_stub_test.cc:199` is exactly `physical_id = 0`; S4's first draft rejected `devPhyId==0` outright, flipping 4 cases of that suite from pass to fail.<br>**Same-origin issue**: comments at `src/device_arm/level1/data_op_device_stub.cc:243,267` already recorded a similar mis-passing ("the host side's TryLaunchAicpuDevProcForRank mistakenly passes GetCurrDeviceId()..."); `docs/ranktable_rankid_device_conflict_analysis.md` also discusses rankId/deviceId semantic conflicts | VA window affiliation may be mismatched; directly conflicts with §4.4.4's definition `rankIdx := Device.physical_id - 1` | **S4 deliberately does not fix it**; it only: ① takes the degraded path when `devPhyId==0`, keeping bit-for-bit pre-refactoring behavior to avoid regressions; ② prints one WARN stating the problem. The real fix belongs in **S2-2**: unify the three call sites to pass `deviceKey` (the DB primary key) and assert per §4.4.4 that `physical_id` is globally unique and contiguous; when fixing, also evaluate whether the addresses of `aclrtReserveMemAddress` are reverse-looked-up by other modules using the `physical_id` window |

---

## 7. Phased Implementation Plan

| Phase | Content | Deliverable | Depends on | Risk |
|---|---|---|---|---|
| **S0 Preliminary confirmations** | ① Measure **O1** (the origin of `SET_INSTRUCTION`'s `insinfo.resourceAddr`); ② **O2** (process/rank deployment form → whether the watermark needs cross-process sharing); ③ **R5** (how hcomm consumes the `GET_MEM_INFO` region table); ④ **R9/R10 prerequisite**: measure the return values of CANN `InitRuntimePlatformInfos("Ascend960")` vs `("Ascend960DT_961BY")` and rule whether A6's `hardware_type` `950D-*` is a bug; ⑤ **O9** (the origin of `Device`/`Ccu` rows on the mock-comm path); ⑥ **O10** (`Table(Version(n))` change semantics); ⑦ **S0-6/O12** (the real WQE offset + whether `ConfigJettyInfo` triggers `CCUM_CACHED_JETTY`); ⑧ re-verify the per-rank user_mem peak watermark on a larger case set (measured 0.405 GiB from logs); ⑨ **A5 leftover T5**: verify the five offsets PFE/CHANNEL/JETTY/MISSION/LOOP against the CCU driver/hardware specs.<br>★ T6/T7 have been verified against hcomm `ccu_res_specs` and are **no longer exit criteria**; the former "A5 backingSize < 200MB" hard condition was cancelled with R1b's downgrade (A5/A6 are both 72 MiB) | Conclusions memo | — | Low |
| **S1 Configuration and model layer** | ✅ **Two device yaml reference implementations have landed** (`asset/cluster_model/config/device/device_spec_yaml_demo_ascend950.yaml` / `_ascend960.yaml`; all 9 loader validations pass hand calculation; `GetCaps()` matches the current V1/V2 values of `hccp_ccu_stub` 10/10 each).<br>TODO: the `src/device_spec/` library (Registry + RankAddressSpace + CcuAddressSpace + **the 9 validations**); CMake install rules (§4.3.3) + 4 link integrations; CLI `device spec show/export` and `device addr decode/encode`; `test/device_spec/` UT.<br>★ The yaml contains the `soc.soc_version` field but **the loader completely ignores it** (decision (i), §4.7.4) | New library + UT (yaml ready) | — | Low (pure addition, no behavior change) |
| **S2-1 DeviceSpec persistence** | Add 6 tables (`DeviceSpec`/`Region`/`MsWindow`/`Die`/`Partition`/`Binding`, §4.8.2) + query interfaces (§4.8.3); `InitClusterStaticTopoData` persists; `FillCcu` writes `resource_addr`; `dieId < 2U` reads `soc.die_num`; `cmd_table_utils.cc` table-print integration | Specifications queryable in the DB | S1 | Medium |
| **S2-2 Consumer convergence (reads)** | proxy L1/L2 delete literals and read `DeviceSpec`; `GetCcuMemInfo` gains a version branch; runner/checker delete their own address tables and use `CcuAddressSpace`; `store_dump_shm_data` writes real values; **delete the 5 `strncmp(soc_version,...)` sites + `ParseDevType`**; **`CcuComponerntType` → `devspec::CcuResType`** (incl. 8+ call sites); **delete level1's `CCU_MS_BASE=0x08000000` 5th MS address space** | 8 magic numbers zeroed; 4 conversion implementations converge into 1 | S2-1 | Medium (R5/R6/R7) |
| **S3 CCU memory materialization** | `CcuMemoryService`; `VIR_MEM_TYPE_CCU` + cleanup-path isolation; `CcuDieView` replaces arrays (**also changing the capacity constants of `ccu_microcode_common_v{1,2}.h` from `std::array` template parameters to spec-driven**, avoiding changing the same thing twice); lazy creation + gray-release switch | Runner writes become readable by proxy/checker | S2-2 | High (R1/R2/R3) |
| **S4 rtMalloc protection** | `AllocVirMem` becomes **per-segment first-fit** + the G0~G5 six guards (§4.5.7.3); fix latent bugs **B1** (underflow at `devPhyId==0`) / **B2** (`std::map<int,...>` key narrowing) / **B3** (`size==0` returns non-null); `m_deviceMemSizes` → `m_deviceMemCursors`; per-segment watermark logging. `FreeVirMem` **stays an empty implementation** with an invariant comment added (D17/O13) | Requirement 3.3 achieved (structural guarantee) | S1 | **Low** (measured peak 0.405 GiB, 138× headroom in segment 0 → zero regression, §4.5.7.4) |
| **S5 Technical debt and plugins** | P10 (accessor bounds checks) / P11 (enable trace on the V2 path); `GetXnAddr`'s wrong `xnId*64` stride + `load_executor.cc:59`/`store_executor.cc:59` passing the "value" as the "id"; `DumpCcuCkeResouceInfo` traversing the 1024-entry `cke_` with `MS_NUM` (1536) out of bounds; `enableDump_` never assigned; delete legacy `RunVirtualRuntime` and the runner `StorageManager` dead code (⚠ including the trace channel registration at `hccl_task_thread.cc:229-255`); ~~`light_performance` adds `device_spec.py`~~ (**done**: landed with the T11 bandwidth convergence, reading the device yaml bandwidth section); unify MS flat addressing vs de-interleaving (§4.4.3, merged ruling with `ccu_resource_statistics_design.md` §3.4) | — | S3 | Low |
| **S6 Specification extension (optional)** | Persist `compute`/`bandwidth` and drive `TaskSchedulerDevice`/`ComputeDie` (production code currently **never inserts** these two tables); ~~converge `sim_config.json`~~ (**done**: the Python plugin reads the device yaml directly; `sim_config.json`/`bw_profile.json` deleted; C++ `ParseBandwidth` + `DeviceSpec*` bandwidth persistence still to do); the `ccu.blocks`/`ccu.shared` sections for CCU_V3 (T12) | — | S1 | Low |
| **S7 soc_version convergence** | **Phases 1-3** of §4.7.3: delete the 3 dead configurations (the field in 16 `server_or_pod` files, `extract_soc_version` and the `:637-646` dead fallback chain, the ai_skills ghosts) → `server_or_pod` gains the `device:` reference → `cluster` drops the field + `servers_info.json` gains the `device_spec` key + the 19 goldens regenerate → `topo_meta` gains `device:` wiring up mock-comm + **the O8 normalization ruling lands** (together with R10's `hardware_type` fix) | soc_version declaration sites across the project: 3 → **1** | **After the main scheme (S1-S6) completes** | Medium (R9: 3 external APIs) |

**S1+S2 is recommended as an independently releasable milestone**: even without S3, S2 already eliminates "fake addresses needing secondary conversion" (P2), "identical CCU bases across ranks" (P3), "4 conflicting layouts" (P4), "4 duplicate implementations" (P5), and "capacity contradictions" (P6) — the best benefit/risk ratio.

**"Zero regression" proof per phase**:

| Phase | Proof method |
|---|---|
| S1 | `hccl-vm start` behavior unchanged byte for byte (pure addition, no consumers wired); the 19 goldens unchanged |
| S2-1 | `Ccu.resource_addr` changes from 0 to the real value; the 6 `DeviceSpec*` tables dump-able; the other tables unchanged |
| S2-2 | After golden regeneration, **manually review the diff** (the `GetCcuMemInfo` output necessarily changes — that is fixing §2.3 defect 1); run the existing case set once each on A5/A6 |
| S3 | New cross-process visibility tests pass; with `HCCL_VM_CCU_MEM_DISABLE=1` behavior falls back to the S2 state |
| S4 | All existing cases land in user_mem segment 0; allocated VAs bit-for-bit identical to the old formula (§4.5.7.4); the 19 goldens unchanged |

---

## 8. Acceptance Criteria and Test Plan

### 8.1 Acceptance Criteria

| No. | Criterion | Verification method |
|---|---|---|
| A1 | No more `0x123123123` / `0x456456456` literals in the repository (test goldens excepted) | `grep -rn` assertion + CI gate script |
| A2 | A6 region offset literals (`0x100000`/`0x140000`/`0x4000000` etc.) no longer scattered across runner/checker/proxy | Same as above |
| A3 | `ccuBase(rank,die)` is unique for any (rank,die) and falls within `[rankBase+56G, rankBase+58G)` | UT traversing rank 0..N-1 × die 0..1 with assertions |
| A4 | After the runner executes `SetCKBit`, another process can read the CKE bit through the same VA | New cross-process integration test (main process + runner) |
| A5 | **rtMalloc segmented mapping** (requirement 3.3): ① VAs allocated in segment 0 are **bit-for-bit identical** to the old formula `rankBase + used` (zero regression); ② when the requested size > segment 0's remainder, jump to segment 1, and **the 2 GiB CCU window in between is never returned** (rank0: `0x8DFFFFFFF8` → `0x8E80000000`); ③ both ends of any successful allocation's `[va, va+size)` are false under `IsInCcuWindow()`; ④ when all segments are exhausted (cumulative > 1022 GiB), return nullptr with ERROR, the log containing rank window / ccu reserved / user_mem used-total; ⑤ `devPhyId == 0` (B1) and `size == 0` (B3) both return nullptr | UT (`test/store/`) |
| A6 | `GetCcuMemInfo` returns different region tables for A5/A6, each consistent with its own configuration | Golden byte-sequence comparison (★ this function currently has **zero test coverage**; a "pre-change behavior" characterization golden must be added first, see M3) |
| A7 | Startup fails with localization information on invalid configuration | UT covering the **9** validations of §4.3.1 (incl. validation 3's heterogeneous-window counter-example, validation 5's tiling, validation 8's `resource_space_size` upper bound) |
| A8 | `hccl-vm device addr decode <VA>` correctly outputs (rank, die, region, id); `device addr encode` is its inverse | CLI test |
| A9 | Full regression of the existing checker/runner cases passes | Existing UT + `install.sh`'s `run_test` |
| A10 | Under a 128-rank topology, `/dev/shm` residency is measurable and within expectations (18 GiB sparse) | Stress test + `du /dev/shm/hvm_*` |
| **A11** | **soc_version declaration-site count**: phase 0 = 3 coexisting (cluster / server_or_pod / device) with the device side ignored by the loader; phase 3 complete = **1** (the device yaml) | `grep -rn "soc_version" asset/cluster_model/config/` count |
| **A12** | **At the end of phase 0, the 19 golden `servers_info.json` files are byte-for-byte unchanged** (proof of zero topology-configuration changes) | Full comparison of `test/topo` goldens |
| **A13** | The 6 `DeviceSpec*` tables can be dumped via `hccl-vm table show`; runner / checker / light_performance all read **exactly the same** specification (cross-validated against the yaml) | Run each of the three and compare; the JSON of `hccl-vm device spec export` matches the DB content |
| **A14** | The `address_space` sections of the two device yamls are **identical field by field** (chip-agnostic); `resource_space_size` identical; MS geometry parameters (`ms_size`/`ms_num`/`ccua_num`/`interleave`) identical, with only `ccua_windows[].offset` differing | UT (already verified by script; needs to be pinned as a C++ UT) |
| **A15** | `GetCaps()` derived results match the current values of `hccp_ccu_stub.cc:69-96` (V1) / `:98-125` (V2) **10/10 each** | UT (as cross-validation of T5/T7 correctness) |

### 8.2 Test Plan

- **UT (`test/device_spec/`, new)**
  - yaml parsing: normal / missing fields / reading values ≥2^32 with a 32-bit type (must throw `TypedBadConversion`, verifying the parsing note in §4.2.2) / overlapping regions / a region overlapping an MS window (the necessity of validation 1's merged check) / mismatched interleave parameters;
  - **validation 3's heterogeneous-window counter-example**: with window capacities `[256,512,512,512]` slots, the summation form passes but per-window fails → assert the loader fail-fasts;
  - **validation 5 tiling**: a missing segment / overlapping segments / first segment offset≠0 / last segment not reaching the window end / two ccu segments → each fail-fasts;
  - **validation 8**: `max(regions ∪ ms) > resource_space_size` and `resource_space_size > die_size` → fail-fast;
  - `RankAddressSpace`: exact assertions of the 6 expected values of requirements 3.1/3.2 (§4.4.2 table); `userMemTotal == 0xFF80000000`; segment 0's end == the CCU's start, segment 1's start == the CCU's end, segment 1's end + 1 == rank1's start;
  - `CcuAddressSpace`: invertibility of `AddrToResId` and `ResIdToAddr` (random-id all-region fuzz); MS-interleave `id↔addr` invertibility **traversing 0..1535**; boundaries (id=0, id=count-1, out-of-range returns false instead of UB); `SupportsAddrDecode()` returns false for V1;
  - **`GetCaps()` cross-validation (A15)**: A5 → the current V1 values of `hccp_ccu_stub.cc:69-96`, 10/10; A6 → the current V2 values of `:98-125`, 10/10; including the "0 when the entry is missing" derivation of `gsa_num` (A5=3072 / A6=0);
  - **two-file consistency (A14)**: `address_space` sections identical field by field, `resource_space_size` identical, MS geometry identical (only `ccua_windows[].offset` differing);
  - **matching rules**: 4 real soc_version values (`Ascend950DT_95A1`/`Ascend950`/`Ascend960`/`Ascend960DT_961BY`) → the correct spec; unknown values fail-fast; ties fail-fast; ★ assert that the spec's `soc.soc_version` does **not participate** in matching (decision (i));
  - **alignment test**: feed the same yaml to the C++ and Python implementations and assert that `BackingSize()`/`GetCaps()`/MS mapping outputs agree (preventing a 5th implementation from drifting again).
- **UT (extensions to existing directories)**
  - `test/plugin/checker/storage_manager_checker_test.cc:841-861` currently asserts `resourceBaseAddr[0] == 0x123123123`; change it to configuration-derived expectations (and upgrade to per-(rank,die) assertions);
  - ★ `test/plugin/runner/ccu_resource_manager_test.cc`: the 4th argument of every current `Init(...)` is **`{}`** (an empty base list, `:59,66,73,80,92,104,116,131…`) → `ccuResourceBaseAddr_` is empty, and the 4 address-conversion functions all return false at the entry `dieId >= size()` — **the function bodies never execute = zero coverage** (which is exactly why the `// need to check bounds todo` at `ccu_resource_manager.cc:512,522` stayed hidden so long). S2-2 means **building runner tests from scratch**, not modifying existing ones;
  - `test/topo/sqlite/topo_golden_test.cc`: goldens of the `Ccu.resource_addr` and the persisted values of the 6 `DeviceSpec*` tables; `:399-409` adds `linkConfig("device")`;
  - `test/store/`: `AllocVirMem` segmented mapping (the 5 items of A5) + **the cross-gap counter-example** (segment-0 cursor `0xDFFFFFF00`, request `0x400` → must land in segment 1 at `rankBase+0xE80000000`, not `rankBase+0xDFFFFFF00`) + skip waste < request size + the three guards B1/B2/B3 + `VIR_MEM_TYPE_CCU` not purged by `PurgeFreedRowsOfDevice` + in check-only mode the CCU row's `phy_mem_id` not pointing to `HcclCommPool` (R1b);
  - `test/proxy/`: ★ `GetCcuMemInfo` / `SetCcuResourceBasicInfo` currently have **zero test coverage** (verified: no related files under `test/`); a **characterization golden must be added in S1 first** (recording pre-change behavior), then in S2-2 new V1/V2-branch goldens, so the diff is reviewable and provably an intentional fix rather than an accidental regression (M3).
- **Integration**
  - Cross-process visibility (A4): main process Ensure → runner writes → main process reads;
  - hcomm CCU interface cases (previously **untestable in principle**): `HcommCcuVariableAlloc` → launch → read back XN;
  - run the existing case set once each on A5 and A6;
  - **the mock-comm path** (O9): with no `DeviceSpec*` rows in the DB under `hccl-vm mock-comm 112`, consumers must fall back to the yaml and remain functional.
- **Stress test**: shm residency and VA usage at 128 / 1024 ranks (A10, R1, R4).
- **Gate scripts (CI, preventing magic-number recurrence)**
  ```bash
  # Expect all-zero hits (except test/topo/golden and docs)
  grep -rn "0x123123123\|0x456456456" src/ include/
  grep -rn "XN_OFFSET_ADDR_A6\|XN_CKB_ADDR_A6\|XN_CCUA0_MS_ADDR_A6\|CCU_MS_BASE" src/ include/
  grep -rn 'strncmp(.*soc_version.*"Ascend9' src/
  grep -rn "findTypeByAddr\|findBaseSize\|findBaseAddr\|CcuComponerntType\|ParseDevType" src/ include/
  grep -rn "alloc_guard\|user_mem_limit\|soc_family\|soc_aliases" asset/cluster_model/config/device/
  grep -rni "wqe\|sq_buffer" asset/cluster_model/config/device/     # D16/O12: zero traces in yaml
  ```

---

## 9. Compatibility Notes

| Item | Impact | Handling |
|---|---|---|
| On-disk binary formats | The `ModelInfoCommInner.ccu0/1_resource_base_addr` fields' position/type unchanged; only the values change from magic numbers to real values | Old files remain parseable; the new checker WARNs on seeing a magic number and overrides it from configuration (transition-period compatibility) |
| DB schema | **6 new `DeviceSpec*` tables** (§4.8.2, `Scope::Static` → `hccl_sim.db`); the `Ccu.resource_addr` column already exists, no change; new `src_type` enum value `VIR_MEM_TYPE_CCU` (**appended at the end**, not changing existing numeric values); the `Device` table **untouched** (D13 associates via a Binding table) | Tables are auto-created by the `Table(...)` macro metadata (sqlite/mariadb share `RenderCreateTable`), zero backend DDL; in old DBs `resource_addr = 0` is treated as "uninitialized" and triggers lazy creation |
| Already-allocated device VAs | `rankIdx = physical_id - 1` and `RANK_BASE`/`RANK_STRIDE` unchanged; user_mem expands from the "56 GiB ceiling" to "1022 GiB / 2 segments" | **On-chip memory addresses completely unchanged** (the measured 0.405 GiB peak all lands in segment 0, where VAs are bit-for-bit identical to the old formula, §4.5.7.4); the 19 goldens unaffected |
| `m_deviceMemSizes` → `m_deviceMemCursors` | Semantics shift from "VA offset within the window" to "per-segment linear watermark", and the key type is fixed from `int` to `uint64_t` (B2) | **In-process state, not persisted** → no cross-version compatibility issue; verified to have no external readers (only 2 places inside `AllocVirMem`) |
| Device VA reclamation | `FreeVirMem` stays an empty implementation (D17) | Same as the status quo, no behavior change; the invariant and rationale are in §4.5.7.5, and the costs of four reclamation schemes are in O13 |
| hcomm interactions | The values of `resourceAddr` / `ccu_mem_rsp.mem_va` change | The hcomm side only passes through and computes offsets, not depending on concrete values; the region table is generated uniformly from `DeviceSpec.regions` (D10/R5); the A5 output changes with the yaml's initial values, and S0 measures hcomm's consumption |
| `soc_version` external contracts | **Phase 0 zero changes** (no topology-configuration or value changes); values may change only in phase 2 | The 3 external APIs are in §4.7.6; the `Device.soc_version` DB column is **retained permanently** (CLI-writable, used as a documentation example); before changing values, R9's CANN measurement must pass first |
| Gray-release fallback | — | `HCCL_VM_CCU_MEM_DISABLE=1` returns to the process-private array mode (introduced with S3, removable after S5) |
| Third parties | The secondary-conversion logic for fake addresses becomes void | The release notes give the `old magic number → new formula` mapping explanation, and provide the `device addr decode` CLI and the `device spec export` JSON to aid integration |

---

## 10. Appendix: Current-State Code Index (for locating during implementation)

**Magic numbers and address tables**
- `src/proxy/level2/hccp_ccu_stub.cc:69-143` (V1/V2 caps + resourceAddr), `:201-305` (`LoadMicrocodeInstructionStub`), `:400-410` (magic-number shift for die discrimination, A5-only)
- `src/proxy/level2/hccp_stub.cc:2077-2229` (`ccu_mem_info`/`GetCcuMemInfo`/`RaTlvRequest`)
- `src/proxy/level1/ccu/ccu_level1_res.cc:31-48` (constants), `:386-481` (bump alloc), `:504-578` (layout/addr/remaining)
- `src/proxy/level1/ccu/ccu_level1_res.h:38-135` (structs), `:250,293-295` (`SYNC_SLOT_NUM`/watermarks)
- `src/proxy/level1/ccu/ccu_kernel_sim.cc:60-75,1085-1113` (the 5th MS address space)
- `src/plugin/runner/ccu_executor/ccu_resource_manager.cc:378-531` (A6 address table + the 4 conversion functions), `:45-63` (`Init`), `:134-237` (accessors, no bounds checks), `:350-376` (`GetMsAddr`/`GetXnAddr`)
- `src/plugin/checker/src/framework/task_graph_generator_v3/ccu_graph_generator_v3/ccu_all_rank_param_recorder_v3.cc:259-445` (the copy)
- `src/plugin/runner/runner_worker/hccl_task_sequential_execute_v2.cc:35-180` (`EnsureCcuResource`)
- `src/plugin/runner/runner_utils/storage_manager.cc:309-342` (dead-code path)
- `src/plugin/checker/src/utils/storage_manager.cc:757-763` (`InitCcuInfo`)
- `src/store/store_dump_shm_data.cc:454-540` (`CreateSimSynData`; `:497-498` placeholder)

**Memory and addresses**
- `src/store/store_sim_device_memory_manager.cc:47-62` (`AllocVirMem`, the 1 TiB window)
- `src/proxy/level2/aclrt_memory_stub.cc:129-155` (`GetRealPtrByAddr`), `:212-252` (`GetDevMappedMemPtr`), `:253-350` (`aclrtMalloc`)
- `src/store/store_sim_shm_memory_common.cc:22-64` (`AcquireDevPtrInNoHostProcess`)
- `src/store/store_sim_shm_ops.cc:91-136` (`ShmCreate`)
- `src/store/store_sim_resource_root.cc:29-42` (`HCCL_VM_RESOURCE_ROOT`)

**Specification constants**
- `include/sim_common_defs.h:34-47` (`DIE_NUM`/`CCU_*_MAX`/`MS_NUM`)
- `src/plugin/plugin_common/ccu_microcode_v1.h:20-50,847-853` (`CcuInstr` 32B)
- `src/plugin/runner/ccu_executor/ccu_microcode_common_v1.h:64-79` / `_v2.h:72-87` (`SimCcuV1`/`SimCcuV2` capacities)
- `include/sim_capacity_limits.h` (`HCCL_VM_MAX_CHANNEL_JETTIES`, the notify id bit-width contract, the AICPU jetty numbering contract; ★ the former `HCCL_VM_MAX_RANKS=1024`/`GetMaxRanks()` deleted — no rank scale ceiling)
- `include/runtime_state/sim_models.h:164-170` (`Ccu`), `:429-443` (`SimModelData`)
- `include/sim_binary_data_type_pub.h:140-196` (`ModelInfoCommInner`/`HcclVmSynData`)

**Configuration and packaging**
- `CMakeLists.txt:154-204` (`config_hcclvm_install`; a 4th block installs `config/device`)
- `asset/generate_cluster_topo.sh:100-113` (config directory resolution; needs `DEVICE_CONFIG_DIR`), `:345-361` (`find_server_topo`, the reference-resolution precedent), `:442,502` (server_list expansion), `:584-588` (`extract_soc_version`, **dead code to delete`), `:627-654` (`servers_info.json` generation + the dead fallback chain)
- `asset/generate_server_topo.sh:280,300` (reads `soc_version`, logging only), `:1425-1439` (the `hardware_type` derivation chain; the `soc_version.upper()` fallback is **unreachable**), `:1441-1448` (the `topo_json` dict, **contains no `soc_version` key**)
- `src/utils/sim_common_api.cc:41-78` (install root), `:173-265` (`ParseTopoMetaYaml`, a YAML parsing example, **does not read `soc_version`**)
- `src/utils/sim_yaml_config.cc` (`LoadYamlStringMap`, an example of `HAVE_YAML_CPP` guarding)
- `src/topo/topo_cluster_parser.cc:670-724` (`ParseServersInfoJson`; `:703-710` reads `soc_version`), `:218-309` (`ParseTopoJson`, reads `hardware_type`)
- `src/topo/topo_ascend_cluster_parser.cc:956-975` (`FillDevice`/`FillCcu`), `:1010-1167` (`InitClusterStaticTopoData`; `:1125-1133` hardcodes `dieId < 2U`), `:346-370` (`ParseRanktableAndInitCommDomain`, the mock-comm path), `:382-421` (`InitCommunicationDomain`), `:1265-1355` (`ParseRanktable`)
- `src/cmd/cmd_base_utils.cc:503` (the `InitClusterTopo` call site), `:523` (`InitHvmCommEnv`, the mock-comm entry), `:1540` (`DeleteAll`)
- `src/cmd/subcmd/subcmd_start.cc:70,77,94` (generate → config directory → InitHvmEnv)
- `src/cmd/cmd_base.h:24-49` (`CommandBase` / `CommandRegistry` / `CommandAutoRegister`, the integration pattern for a new `subcmd_device`), `src/cmd/cmd_base_utils.cc:1358-1367` (`ParseCommand`)
- `include/runtime_state/db_sim_runner_ops.h:48-57` (DDL macros), `:65-…` (the 66-table `Table(...)` list; 6 entries added)
- `src/storage_backends/sqlite/engine/sqlite_engine.cc:984` / `mariadb/engine/mariadb_engine.cc:1063,1070` (`RenderCreateTable`, both backends share the metadata)
- `test/topo/CMakeLists.txt:17-24`, `test/cmd/CMakeLists.txt:15-22`, `test/topo/sqlite/topo_golden_test.cc:374-410`
- `test/topo/golden/cluster/*/servers_info.json` (19 files, containing `soc_version`)
- `ai_skills/skills/generate-ranktable-json/references/Ascend_ranktable_file_generation.md:68,83` + `scripts/generate_ranktable.sh:287,303,451,457` (the `soc_version` **documentation ghost** of topo_meta)
- `ai_skills/skills/generate-cluster-json/references/ascend950_super_node_demo.yaml`, `generate-server-topo-json/references/server_topo_description.yaml` (schema docs, to be synced in phases 1-2)

**soc_version consumption sites (the complete list for S7 convergence)**
- External APIs (§4.7.6, **must not break**): `src/proxy/level2/aclrt_device_stub.cc:477-497` (`aclrtGetSocName`), `:78-96` (`InitRuntimePlatformInfoFromDevice` → `fe::PlatformInfoManager::InitRuntimePlatformInfos`), `:785-800` (`ACL_DEV_ATTR_DEVICE_FORM_FACTOR` judging POD/A_K via `hardware_type`); `src/proxy/level3/ascend_hal_stub.cc:237-247` (`halGetSocVersion`); `src/device_arm/level2/proxy/ascend_hal_stub.cc:122-123` (`halGetChipInfo`)
- Version checks (deleted in S2-2; query `DeviceSpec.ccu_version` instead): `src/proxy/level2/hccp_ccu_stub.cc:134,258,513`, `src/proxy/level1/ccu/ccu_level1_res.cc:494-498`, `src/proxy/level2/aclrt_new_stub.cc:47-52`, `src/plugin/runner/runner_worker/hccl_task_sequential_execute_v2.cc:103-105`
- The string-matching table to delete: `src/topo/topo_cluster_ir.cc:137-152` (`ParseDevType`, always returns `UNKNOWN` for real values and has no 960 branch), call sites `topo_cluster_parser.cc:710`, `topo_cluster_dumper.cc:105`
- The CLI-writable column (**retained**): `src/cmd/subcmd/subcmd_table.cc:47` (help example), `src/cmd/cmd_table_utils.cc:44-50,600-604` (TEXT-column special case), `test/cmd/subcmd/subcmd_table_test.cc:123`
- DB columns: `Device.soc_version[32]` and `Server.hardware_type[128]` in `include/runtime_state/sim_models.h`; reads at `src/runtime_state/db_sim_runner_common.cc:1018-1026` (`GetHardwareTypeByDevice`)

**hcomm authoritative sources (external repository, the verification basis for S0/S2)**
Paths relative to `<hcomm>/src/base_comm/resources/ccu/`:
- `ccu_device/ccu_res_specs.h:24-25` (`CCU_V1_V2_RESOURCE_SIZE = 72 MiB`, `CCU_V3_RESOURCE_SIZE = 128 MiB`), `:26-27` (`CCU_V1/V2_CCUM_OFFSET`, **CCUM and CCUA in opposite orders**), `:28-31` (V3: CCUA 8 / Variable 16K / Event 2048), `:32` (`CCU_V1_WQE_BASIC_BLOCK_OFFSET = 0x1000000`, O12), `:34-46` (WQE/SQ/jetty/PFE constants), `:50-59` (INS/Address/Variable reservation sizes, per-size, `CCU_V2_RESOURCE_TOTAL_CNT_XNS_NUM = 4`), `:95-135` (`CcuResSpecInfo`, V3 private/shared blocking), `:238` (`serveMode_` defaults to ARMX86, "to avoid using some ccuas")
- `ccu_device/ccu_res_specs.cc:353-395` (`GetXnBaseAddr`, V1/V2 branches), `:397-440` (`GetCkeBaseAddr`), `:765` (`GetResourceSpaceSize`)
- `ccu_device/ccu_block_res_strategy.cc:23` (`CCU_V1_V2_CCUA_NUM = 4`), `:253` (`avoidCcu0Flag`), `:436-438` (V1/V2 use GlobalId, V3 uses RelativeId strategy)
- `ccu_device/ccu_comp/ccu_channel/ccu_jetty_ctx_mgr.cc:149-175` (`GetSqeBuffVa`), `:222` (triggered by `jettyType == CCUM_CACHED_JETTY`, **not version-gated**)
- `ccu_microcode/ccu_microcode_v1.h:28-29` (`CCU_MS_SIZE = 4096`, `CCU_MS_INTERLEAVE = 8`), `:630` (the `gsaOffset[52:21]` bit field of the CcuV2-segment `xmId`, used on A6 as an address stride), `:857,859` (V1-specific GSA instruction encoders)
- `src/legacy/ascend950/unified_platform/ccu/ccu_device/ccu_res_specs_legacy.h:19-21` (the A5 legacy copy, identical to the base_comm version)

**Related documents**
- `ccu_dataplane_architecture.md` (hcomm control-plane/data-plane layering)
- `ccu_northbound_call_sequence.md` (northbound calls and the CCU→AICPU fallback)
- `docs/hccl_vm_binary_file_format.md:88-105,229-256` (syn/instr file formats)
- `docs/checker_quick_intro.md`, `docs/faq/modules/checker_faq.md` (semantics of error codes 102-113)
- `docs/light_performance/simulator_design.md:1061-1080,1534` (the Python-side porting notes and simplification declaration)
- `docs/ranktable_rankid_device_conflict_analysis.md` (the rankId vs deviceId semantic conflict, related to §4.4.4)
- ★ `docs/ccu_resource_statistics_design.md` (the CCU resource statistics feature; shares the same resource taxonomy as this design, coordination requirements in §4.7.7 / A9; its §3.4 leftover question is the same as §4.4.3)
- ★ `asset/cluster_model/config/device/device_spec_yaml_demo_ascend950.yaml` / `device_spec_yaml_demo_ascend960.yaml` (**the landed reference implementations**, with per-field hcomm evidence line numbers and the hand-calculated results of the 9 validations)
