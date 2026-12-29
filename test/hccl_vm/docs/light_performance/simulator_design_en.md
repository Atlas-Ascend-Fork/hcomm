# light_performance Plugin Design Document (including the Simulator Design)

> Document location: `docs/light_performance/simulator_design.md`
> Requirement source: `docs/light_performance/HCCLSIM/需求描述`
> Reference implementations: `src/plugin/checker/src/framework/task_graph_generator_v3/` (graph construction principles),
> `docs/light_performance/HCCLSIM/hccl_sim/` (simulator prototype, **the authoritative baseline of the simulation module**)
> Alignment leftovers and to-be-matched list: chapter 10
> Full mapping table of db tasks / CCU instructions → JSON task types: chapter 11

---

## 1. Requirement Background and Document Notes

### 1.1 End-to-End Requirement

Integrate light_performance (a lightweight performance simulation tool) into the current project as a standalone plugin, completing the following flow end to end:

```
hccl-vm flow execution ──generates──> task sequences / instructions and other db files
        │
        ▼
light_performance plugin reads the db files ──generates──> the task graph needed by performance simulation
        │
        ▼
The performance simulation module simulates performance according to the task graph
        │
        ▼
Outputs the performance profiling json file
```

### 1.2 Sub-requirement Breakdown and Chapter Mapping

| Sub-requirement | Content | Status | Chapter |
|--------|------|------|---------|
| Sub-requirement 1 | Plugin engineering: CLI, build/installation, complete plugin architecture | CLI and installation design refined (the @estimate one-shot execution channel) | Chapter 3 |
| Sub-requirement 2 | Integration with hccl-vm: db file reading, task graph generation | **Detailed design in this iteration** | Chapters 4, 5 |
| Sub-requirement 3 | CCU-mode task graph generation (SQE queues + microcode instruction sequences → task graph) | **Detailed design in this iteration** | Chapter 6 |
| Sub-requirement 4 | Performance simulation module (task graph parsing, performance simulation) | **Aligned and absorbed in this iteration against the HCCLSIM baseline** | Chapter 7 |
| Sub-requirement 5 | Performance profiling json output (performance metrics, task graph) | Outline design | Chapter 8 |

> Chapter 10 records the **field gaps, type mismatches, and other conflict points** found during this alignment (the differences between the db graph-construction path and the HCCLSIM simulation model), for later matching reference. Section 11.4 of chapter 11 maps the v3-collected profInfo (the three `HcclTaskProfInfo` fields) to JSON display types and gives the target switching state.

### 1.3 Delivery Scope of This Iteration

This requirement focuses only on **db file reading/parsing and the graph construction module**:

- **Input**: the db files under the hccl_vm_install/data directory (format and data reference `hccl_vm_install/data/hccl_vm_data.db`).
- **Output**: the task graph `DependencyGraph` and `SimConfig` needed by the performance module (hccl_sim).
- **Reference code**:
  - Basic graph construction logic: `src/plugin/checker/src/framework/task_graph_generator_v3/task_graph_generator_v3.cc/h`;
  - CCU microcode instructions to task graph: `src/plugin/checker/src/framework/task_graph_generator_v3/ccu_graph_generator_v3/`;
  - AIV-mode graph construction: already supported (`AIV_GRAPH` taskType=5 → the task snapshot JSON expanded into a swimlane subgraph, ported from the checker's `aiv_graph_generator_v3`, see **section 12.6**); the collection-side support for AIV under single-card estimate evaluation (rank→device loopback, task-list fidelity) is covered in **chapter 12**.
- **Graph construction scope (core design premise)**: the db contains **single-rank task data**, and this plugin does **single-rank graph construction** — one of the main differences from the checker (multi-rank joint graph construction). **Cross-rank task edges (post-wait relations) are all ignored** during graph construction: only the post-wait edges within a single rank matter; cross-rank ones are not considered (see sections 5.1, 5.4, and 6.6 for details).
- **Relationship with the checker**: the output structure of the light_performance graph construction module is not identical to the checker's, but the basic graph construction and instruction conversion principles are the same; the former does not need the checker's subsequent memory conflict verification / semantic verification, so appropriate simplification is possible (difference comparisons in sections 5.8 and 6.7).

---

## 2. Overall Plugin Design

### 2.1 End-to-End Data Flow and Module Division

```
┌────────────────────────── light_performance plugin ──────────────────────────┐
│                                                                           │
│  ┌───────────┐   ┌───────────────┐   ┌───────────┐   ┌────────────────┐  │
│  │ db_reader  │──>│ graph_builder │──>│ simulator │──>│ profiling      │  │
│  │ (ch. 4)    │   │ (ch. 5, 6)   │   │ (ch. 7)   │   │ (ch. 8)        │  │
│  └───────────┘   └───────────────┘   └───────────┘   └────────────────┘  │
│   sqlite reading      SQE→Task mapping     simpy discrete-event    json + trace    │
│   BLOB decoding       notify pairing       port bandwidth sharing                 │
│   operator grouping   CCU microcode expansion   on-chip memory dynamic sharing           │
│                                        eid→port resolution                       │
│  Input: data/hccl_vm_data.db (+ data/hccl_sim.db, ranktable.json)          │
│  Output: (SimConfig, DependencyGraph, TopoResolver) → makespan →            │
│        perf_profiling.json (+ graph dump: DOT/JSON/HTML)                  │
└───────────────────────────────────────────────────────────────────────────┘
```

Data contracts between the modules:

```
db_reader     ──OpExecutionGroup(intermediate data model, section 4.5)──────────>  graph_builder
graph_builder ──(SimConfig, DependencyGraph)─────────────────>  simulator   [the output of this requirement]
simulator     ──result dict(tasks with start/end + makespan + ports)──>  profiling/report
```

### 2.2 Plugin Directory Structure (source location: `src/plugin/light_performance`)

```
src/plugin/light_performance/
├── __init__.py
├── __main__.py             # standalone CLI entry (section 3.3)
├── main.py                 # @estimate plugin one-shot execution entry (sections 3.1/3.2)
├── manifest.json           # plugin manifest (name=estimate; installed with the package)
├── pipeline.py             # shared pipeline: db → graph → simulation → perf_profiling.json
│                           #   (shared by run_perf_sim.py and main.py, section 3.1)
├── db_reader.py            # sub-requirement 2: db reading and BLOB decoding (chapter 4)
├── device_spec.py          # device yaml (config/device/*.yaml) bandwidth section loading and matching
│                           #   (notify latency/bandwidth/utilization calibration + port rate constant table, section 7.2)
├── sqe_group_merge.py      # SQE batch merge preprocessing: UDMA data tasks within the same (stream, sqeGroupId) batch merged into 1 (section 5.1.1)
├── graph_builder.py        # sub-requirement 2: SQE → DependencyGraph (chapter 5)
├── graph_dumper.py         # task graph dump: DOT + JSON + HTML
├── ccu_graph_builder.py    # sub-requirement 3: CCU microcode → task graph (chapter 6)
├── register_model.py       # CCU register/Event execution model (section 6.4)
└── simulator/              # sub-requirement 4: simulation module (migrated from HCCLSIM, chapter 7)
    ├── config.py           #   SimConfig (JSON units us/GBps)
    ├── task_model.py       #   Task / TaskType / TRANSFER_TYPES / INVALID
    ├── dependency_graph.py #   DependencyGraph (int stream ids)
    ├── task_timing.py      #   task latency formulas (single point of maintenance)
    ├── bandwidth_profile.py#   bandwidth utilization tables
    ├── topo_resolver.py    #   eid→ports topology resolution (ranktable.json)
    ├── input_builder.py    #   JSON task file construction + load_config
    ├── simulator.py        #   HcclSimulator / NetworkPort / _BandwidthManager
    ├── report.py           #   text report + Chrome trace
    └── __main__.py         #   hccl_sim-compatible CLI (independent of the db path)
```

> The `simulator/` subpackage is migrated from `docs/light_performance/HCCLSIM/hccl_sim/`, with the interfaces baselined on HCCLSIM (chapter 7). The repository root's `dump_graph.py` is the one-shot dump entry (db → DOT/JSON/HTML, optionally with simulation timestamps).
> `manifest.json` and `main.py` (the one-shot execution entry, chapter 3) sit directly inside this package directory; at installation the whole directory becomes the `plugin/light_performance` plugin directory (installation layout in section 3.1, CMake rules in section 3.4).

### 2.3 Relationship with Existing Plugins

| Plugin | Responsibility | Relationship to light_performance |
|------|------|---------------------------|
| checker | Communication correctness verification (deadlock/memory conflict/semantics) | Reuses its graph construction principles; main differences: the checker does **multi-rank joint graph construction** while light_performance does **single-rank graph construction** (no pairing edges across ranks; remote synchronization tasks are kept and approximated with a fixed remote latency), and no verification post-processing is done |
| runner | Virtual runtime (simulates the data plane task by task) | Also consumes opTask/ccuInstr; light_performance is read-only, never writes, and never advances isDone |
| insight | Visualization | light_performance's profiling json / chrome trace can be consumed by it (later) |

> **Plugin tag vs directory/module name**: this plugin's installation tag is `estimate` (the host's `@estimate` command channel and mode gating are hardcoded by tag, see section 3.1), while the plugin directory and Python package name are both `light_performance` (`plugin/light_performance`) — the tag corresponds to the "host routing identity", and the directory/package name to the "code organization identity".

---

## 3. Plugin Engineering Design (Sub-requirement 1)

### 3.1 Plugin Identity and manifest.json

**The plugin tag is fixed as `estimate`** (not the module name light_performance): the host CLI applies hardcoded gating and path conventions to this plugin —

- The execution channel of `hccl-vm plugin run @estimate` special-cases `estimate` in `RunUserPlugin` (`src/cmd/cmd_base_utils.cc:599-680`): available only in estimate mode (`sim::IsEstimateMode()`), with the plugin directory fixed to `<installRoot>/plugin/light_performance` (the tag is decoupled from the directory name); it reads that `manifest.json` directly and executes the `entry` command synchronously (see section 3.2);
- Mode mutual exclusion: `@checker` is unavailable in estimate mode (`cmd_base_utils.cc:618-624`), and `@estimate` is unavailable outside estimate mode — correctness verification and performance simulation are the closing actions of two different run modes;
- The plugin scan/resident model (`src/plugin/hccl_plugin_manager.cc:94-169`, `src/plugin/hccl_plugin.cc`) matches the tag by the manifest's `name` field (scanning `<installRoot>/plugin`, depth ≤ 2).

manifest.json (in the package directory both in source and installed: `src/plugin/light_performance/manifest.json` → `plugin/light_performance/manifest.json`):

```json
{
    "name": "estimate",
    "version": "1.0.0",
    "entry": "python3 main.py",
    "dependency": {
        "min_core_version": "1.0.0"
    },
    "setting": {
        "db": "../../data/hccl_vm_data.db",
        "device": null,
        "iter": null,
        "sim_config": "",
        "bw_profile": "",
        "device_spec_dir": "",
        "ranktable": "",
        "out_dir": "data",
        "per_op_mode": true,
        "enable_trace": true,
        "dump_graph": false,
        "max_trace_events": 0
    }
}
```

- `name`: the plugin tag; the host routes by it (`hccl-vm plugin run @estimate`).
- `entry`: the start command inside the plugin directory. @estimate goes through the one-shot synchronous execution channel (section 3.2); the cwd at execution is the plugin directory, and relative paths are resolved against it.
- `setting`: plugin-private configuration key-values, read by main.py itself (following the checker's `SettingManager` self-managed-configuration idea; on the Python side, plain json parsing). Path-type settings resolve relative to the plugin directory (i.e. the package directory): `db` defaults to `<installRoot>/data/hccl_vm_data.db` (same origin as the checker's `Loader::LoadOpTaskFile`); `sim_config`/`bw_profile` are **optional debug override** channels (legacy JSON format, section 7.2, units us/GBps; empty default = not loaded) — the single authority for simulation parameters (notify latency, bandwidth, utilization calibration) has moved to the device yaml's `bandwidth` section, and the previously bundled `sim_config.json`/`bw_profile.json` have been deleted; `device_spec_dir` overrides the device yaml directory (defaults to auto-locating `<installRoot>/config/device`, source-tree fallback `asset/cluster_model/config/device`, see `device_spec.py`); `ranktable` defaults to `ranktable.json` in the db's directory; `device`/`iter` correspond to the CLI's `--device`/`--iter`; `out_dir` is the output root (a timestamped subdirectory is created under it per run); `per_op_mode` currently supports per-operator only (false logs a warning and runs per-operator anyway); `enable_trace`/`dump_graph`/`max_trace_events` control the additional artifacts.

Source and installation layout (the plugin directory is the package directory, no nesting):

```
Source = installed artifact structure (src/plugin/light_performance → hccl_vm_install/plugin/light_performance):
plugin(light_performance)/            # plugin directory = light_performance package directory
├── manifest.json                     # plugin manifest (name=estimate)
├── main.py                           # @estimate one-shot execution entry (reuses pipeline.py)
├── __init__.py / __main__.py / db_reader.py / device_spec.py / graph_builder.py / pipeline.py / ...
├── simulator/                        # simulation subpackage (chapter 7)
└── data/                             # runtime output (perf_profiling.json etc., chapter 8;
                                       #   produced only in the installation tree; absent in the source tree)
```

> Simulation parameters (notify latency, bandwidth, utilization calibration) are no longer carried as JSON configuration inside the plugin directory; the single authority is the `bandwidth` section of `<installRoot>/config/device/*.yaml` (section 7.2).

> main.py lives in the package directory but executes as a script (`python3 main.py`): it adds the package's **parent directory** (`plugin/`, or `src/plugin/` in the source tree) to `sys.path` before doing `from light_performance.pipeline import ...` — intra-package relative imports are unaffected, and the source and installation trees share the same layout.
> The repository root's `run_perf_sim.py` (the manual entry) and `main.py` share the same pipeline implementation: main.py adds "installation-tree path conventions + manifest setting reading" on top of it.
> Source-tree debugging still uses run_perf_sim.py (section 3.3); in the installation tree, `hccl-vm plugin run @estimate` triggers main.py.

### 3.2 Invocation Chain and Process Model (the @estimate one-shot execution)

The host side needs only one path adaptation — the one-shot execution channel for `@estimate` already existed (`cmd_base_utils.cc:599-680`); this change points the special-case branch's plugin directory from `plugin/estimate` to `plugin/light_performance` (the tag stays `estimate`; the directory is the package directory):

```
hccl-vm plugin run @estimate
    │
    ▼
RunUserPlugin("@estimate")                                  # subcmd_plugin.cc:55-57 routing
    ├─ Gate: must be in estimate mode, otherwise error out    # cmd_base_utils.cc:611-617
    ├─ Read <installRoot>/plugin/light_performance/manifest.json  # missing file/missing entry field → error
    └─ system("cd <installRoot>/plugin/light_performance && python3 main.py")   # synchronous blocking execution
       └─ non-zero exit code → HCCL_VM_ERROR, the whole command returns failure
```

**Client wait strategy for long-running commands** (`StartHostClient`/`ServerListen` in `cmd_base_utils.cc`): within a session, `hccl-vm` sends via POSIX message queue to the host, and **the host acknowledges only after `ParseCommand` returns (i.e. the command has finished)**; after CCU CcuBuffer-mode microcode expansion the task count can reach 10^5 (measured: 192,005 tasks, ~54s of software simulation), far beyond the 5s acknowledgment ceiling of ordinary commands. Therefore:

- The client, upon recognizing `plugin run @estimate`, uses a long wait ceiling (default 30 minutes, overridable via the environment variable `HVM_CLIENT_RESP_TIMEOUT_MS`); during the sharded wait it prints a "command still executing on the host" hint to the terminal every 30s (first at 5s), and a clear warning on timeout; other commands keep the 5s ceiling.
- The acknowledgment carries the original command string (`ACK:<cmd>`); the client drains the acknowledgment queue before sending and accepts only acknowledgments strictly matching this command — avoiding misreading a late acknowledgment of a previously timed-out command and returning early (especially when the same command is retried after interruption).
- The host prints `[HVM] @estimate performance simulation start/end` markers to the terminal (stdout, along with the report) at the start and end of the simulation; this mechanism guarantees **the prompt returns only after the simulation has truly finished**, eliminating the "simulation already ended" misunderstanding.

main.py (plugin side) execution flow:

```
RunEstimate():
    setting   ← parse the setting section of manifest.json (paths resolved against the plugin directory)
    db        ← setting.db (default <installRoot>/data/hccl_vm_data.db, derived via __file__ as ../../data)
    config    ← injected from the device yaml bandwidth section (single authority: notify latency/bandwidth/
                utilization calibration; setting.device_spec_dir overrides the directory; device_spec.py
                matches by Device.soc_version longest-prefix, section 7.2) + setting.sim_config / bw_profile
                (optional debug overrides; empty default = not loaded)
    ranktable ← ranktable.json in the db's directory (the _find_ranktable default rule; consistent with
                data/ranktable.json written by the host's InitHvmCommEnv, cmd_base_utils.cc:437-450; no
                configuration needed)
    groups    ← db_reader.load_op_executions(db)            # chapter 4
    topo      ← TopoResolver(ranktable)                     # section 7.6
    for group in groups:                                    # per operator (section 5.1)
        config, dep_graph = graph_builder.build(group)      # chapters 5, 6
        result = HcclSimulator(config, dep_graph, topo).run()   # chapter 7
    profiling.dump(<plugin>/light_performance/data/<timestamp>/perf_profiling.json)   # chapter 8
```

Comparison with the checker's resident process model (a stdin single-line JSON command loop), and the rationale for the choice:

| Dimension | checker (resident model) | estimate (one-shot model) |
|------|--------------------|----------------------|
| Launch | fork+pipe resident at `plugin install` (`hccl_plugin.cc:74-156`) | `cd && entry` synchronous execution at `plugin run` (`cmd_base_utils.cc:655-660`) |
| Trigger protocol | stdin JSON: `{"action":"status","payload":{"status":"finish","data_id":...}}` | No protocol: entry is the start; input paths all follow conventions + manifest settings |
| data_id | Carried by the message (generated by the host's `DumpData`) | Not passed; the output directory is identified by the run timestamp (section 10.3 #13) |
| Lifecycle | Reclaimed on stop command / pipe EOF / host exit | The process exits naturally; the exit code is the result |
| Why it fits | Verification must be triggered by the host at flow end, possibly multiple times | Simulation is offline batch processing: consume the persisted db, run once, exit |

> **Evolution direction** (not implemented this iteration): if "the host automatically triggering simulation at flow end" (resident model) is needed later, main.py just adds a stdin command loop to reuse the same pipeline — the host's message channel (`SendMessageToPlugin`) and resident launch (`RegisterPlugin`) are both ready; at that point the @estimate special case in `RunUserPlugin` only needs to switch back to the generic message path.

Data contracts (fixed conventions inside the installation tree, all aligned with existing mechanisms):

| Path | Source | Notes |
|------|------|------|
| `data/hccl_vm_data.db` | Written by the host during flow execution | The simulation's main input; estimate mode produces **single-rank task data** (phantom peers), naturally aligned with the single-rank graph construction premise of sections 4.6/5.1 |
| `data/ranktable.json` | Written by `InitHvmCommEnv` | eid→port resolution (section 7.6); `_find_ranktable` defaults to the db's directory; no explicit configuration needed |
| The `bandwidth` section of `config/device/*.yaml` | Installed from `asset/cluster_model/config/device` by CMake (root CMakeLists) | The single authority for simulation parameters (notify latency/bandwidth/utilization calibration, section 7.2); the plugin loads it via `device_spec.py` auto-location; the previously bundled `sim_config.json`/`bw_profile.json` have been deleted (`--config`/`--bw-profile` remain as debug override channels) |
| `plugin/light_performance/data/<timestamp>/` | Created by main.py at runtime | The output directory. **It must not live under `data/`**: the host does `remove_all("data")` on every start (`src/main.cc:32`), so the data directory's contents do not survive sessions |

### 3.3 Command-Line Design

Host-integrated mode (`plugin run` is the simulation entry, replacing manual run_perf_sim.py execution):

```bash
# ① Start the environment in estimate mode (choose one)
hccl-vm start <topo> --estimate             # interactive mode, PS1 shows (estimate)$>
hccl-vm run <topo> --estimate <case command>     # one-shot mode
# (an already-started session can also switch with hccl-vm mode estimate, subcmd_mode.cc)

# ② Run the workload → produces data/hccl_vm_data.db (single-rank task list)

# ③ One-shot performance simulation (available only in estimate mode, the gate in section 3.2)
hccl-vm plugin run @estimate
# Artifacts: plugin/light_performance/data/<timestamp>/perf_profiling.json (+ trace / graph dump)
```

- The one-shot execution channel does not pass through command-line arguments; simulation parameters (target device, opIter filtering, trace/dump switches, etc.) are configured via the manifest `setting` section (section 3.1); after changing the configuration, rerun `plugin run @estimate` for it to take effect.
- `plugin install @estimate` also works (via the `RegisterPlugin` resident-launch channel); main.py exiting after one run is acceptable degraded behavior (section 10.3 #14); regular use needs no install.

Standalone debugging mode (host-independent, convenient for offline db analysis; already implemented):

```bash
# Simulation + report (optional trace export, task graph dump)
python3 -m light_performance \
    --db hccl_vm_install/data/hccl_vm_data.db \
    [--config override.json] [--bw-profile override.json] \
    [--device-spec-dir config/device] \
    [--ranktable ranktable.json] [--device 1] [--iter 0] \
    [--trace trace.json] [--dump-dir graph_dump] \
    [--max-trace-events 0] [-v] [-s]

# One-shot simulation (run_perf_sim.py, outputs perf_profiling.json; shares the pipeline with main.py)
python3 run_perf_sim.py hccl_vm_install/data/hccl_vm_data.db \
    [-o perf_profiling.json] [--config ...] [--bw-profile ...] [--trace-dir ...] [--dump-dir ...]

# One-shot task graph dump (DOT + JSON, optional HTML; --no-sim skips simulation)
python3 dump_graph.py hccl_vm_install/data/hccl_vm_data.db [--html] [--no-sim]
```

| Parameter | Description |
|------|------|
| `--db` | Path of hccl_vm_data.db (required) |
| `--config` | Latency calibration configuration (section 7.2 format, units us/GBps; built-in defaults when omitted. The bandwidth-spec authority is the device yaml bandwidth section; explicit JSON bandwidth fields serve only as overrides/legacy compatibility) |
| `--bw-profile` | Bandwidth utilization configuration (default utilization 100%) |
| `--device-spec-dir` | Device yaml directory override (defaults to auto-locating `<installRoot>/config/device`, source-tree fallback `asset/cluster_model/config/device`, see the "port bandwidth derivation" in section 7.2) |
| `--jetty-num` | Override the number of UB multi-channels (jettys) parsed from the db, used for multi-jetty utilization conversion (default per operator: "the db's actual values (task jettyId hits > CCU graph transfer hits > `RaJetty` > `ccuChannels`) take priority, `opDetails.ubMultiChannelNum` only as a legacy-db fallback; a modern db never falls back to env, and with no multi-jetty evidence it is converted as a single jetty with a warning", see section 7.2) |
| `--soc-version` / `--port-type` | Override the chip version / port type persisted in the db (soc_version matches the device yaml; port_type is the rate-table width key, see section 7.2) |
| `--ranktable` | Topology file for eid → physical port resolution (defaults to `ranktable.json` in the db's directory; if network tasks exist without topology, **skip simulation and dump only**) |
| `--device` | The target device (deviceId) for single-rank graph construction; defaults to the first device in opDetails; needed only when the db contains multi-device data |
| `--iter` | Simulate only the operators of the specified opIter (default: all) |
| `--trace` | Export Chrome tracing JSON (per operator, split into files by `_<commId>_<opIter>`) |
| `--dump-dir` | Task graph dump directory (each operator outputs .dot/.json/.html, including simulation timestamps) |
| `-v` / `-s` | Per-task detail / summary only |

### 3.4 Build and Installation Design (hccl_vm_install/plugin/light_performance)

Add an install rule to `src/plugin/CMakeLists.txt` (following insight's directory-installation precedent; a Python plugin needs no build target. The plugin directory is the package directory, with manifest.json/main.py/default configuration all inside it — a single DIRECTORY rule carries everything):

```cmake
# estimate performance simulation plugin: the plugin directory is the light_performance package
# directory; the whole directory is installed
install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/light_performance"
    DESTINATION "plugin"
    FILE_PERMISSIONS OWNER_READ GROUP_READ WORLD_READ
    PATTERN "__pycache__" EXCLUDE
    PATTERN "data" EXCLUDE)      # the runtime output directory does not go into the package
```

Comparison with existing plugin installation:

| Plugin | Installation | Artifacts |
|------|---------|------|
| checker | `install(TARGETS checker DESTINATION plugin/checker)` + `install(FILES manifest.json)` (`src/plugin/checker/CMakeLists.txt:67-82`) | Build output + manifest |
| insight | `install(DIRECTORY insight DESTINATION plugin/visualization PATTERN frontend EXCLUDE)` (`src/plugin/CMakeLists.txt:26-39`) | Python directory + manifest |
| **estimate (this iteration)** | `install(DIRECTORY light_performance DESTINATION plugin)` (single rule; manifest/main.py/default configuration all installed with the package) | `plugin/light_performance/`: Python package + manifest (plugin directory and package directory unified, no nesting) |

Build and verify: after `bash build.sh` (internally `cmake && make && make install`; the install prefix defaults to the in-repository `hccl_vm_install/`, `CMakeLists.txt:89-92`), check the installed artifacts:

```
hccl_vm_install/plugin/light_performance/
├── manifest.json
├── main.py
├── __init__.py / __main__.py / db_reader.py / device_spec.py / graph_builder.py / pipeline.py / ...
└── simulator/ ...
```

- Packaging path: `build.sh --pkg` packs the entire `hccl_vm_install` into a tarball, distributing the estimate plugin with it.
- Dependencies: python3 (≥3.8, with the sqlite3 standard library) and **simpy** (the discrete-event simulation engine, currently 4.1.2, imported by `simulator/simulator.py`); the deployment environment must have them preinstalled (the insight plugin likewise depends on python3 — a consistent convention), see section 10.3 #16.

---

## 4. db File Reading and Parsing (Sub-requirement 2 · first half, the focus of this iteration)

### 4.1 db Location and Opening

- The path is fixed to `<installRoot>/data/hccl_vm_data.db` (consistent with the checker's `Loader::LoadOpTaskFile`).
- Open read-only: the Python `sqlite3` standard library with the `mode=ro` URI, avoiding conflicts with a running hccl-vm's writes:
  ```python
  conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
  ```
- Auxiliary library `hccl_sim.db` (same directory): resolves `opDetails.commId` into a communication-domain identity (the `Communicator` table; `comm_id[128] + comm_hash` uniquely identifies); the eid→rank index (the `RankEidMap` table, section 4.7); `Server.port_type` / `Device.soc_version` (device yaml matching and port bandwidth derivation); **per-device port roles** (the `Link.type` + `EndPointPortMapping` + `Port` join, `load_port_roles`, direct/clos determination feeding the rate-table derivation, section 7.2); **the fallback path for the actual jetty count** (the `RaJetty`/`RaContext`/`EndPoint` tables, the fallback when the task meta has no jetty/eid; the master data source is the network-task jettyId hits, see section 7.2). All optional; each falls back individually when absent.

### 4.2 Table List and Association Model

hccl_vm_data.db has its tables created by `OpDbOps::InitSchema()` (`src/runnerdb/modeldb/db_hccl_op_db_ops.cc:76-184`); the tables consumed by light_performance:

| Table | Primary key/association | Content | Use |
|----|----------|------|------|
| `opDetails` | `id`; `pid` → opTask table name | One row per operator per rank: pid/deviceId/rankId/commId/opIter/syncIter/streamId (main stream)/root/rankSize/srcRank/dstRank + the `opDetail` BLOB (operator parameters) + `algorithmName` (the algorithm selection result, backfilled by the DFX interception/log dual path, see the note below) + `ubMultiChannelNum` (the number of UB multi-channels/jettys; the proxy level0 stub persists the environment variable `HCCL_UB_MULTI_CHANNEL_NUM` into this column, 1 when unset/invalid; this is the **business configuration intent** — during conversion the db's actual values (task jettyId hits > CCU graph transfer hits > RaJetty > ccuChannels) take priority, and this column only serves as a legacy-db fallback (a modern db never falls back to env), see the multi-jetty conversion in section 7.2) | Operator grouping, main-stream identification, operator parameters, algorithm selection result, bandwidth utilization conversion |
| `opMemInfo` | `opDetailId` → opDetails.id | Addresses and sizes of the input/output/ccl memory segments | Direction determination (section 5.5), data-volume checking |
| `opTask_P_<pid>` | `opDetailId` → opDetails.id | SQE task queue: deviceId/streamId/taskType/isDone + the `opTaskMeta` BLOB | **The main input of graph construction** |
| `ccuChannels` | `(deviceId, dieId, channelId)` | CCU channels: src/dst die/device/rank + leid/reid (16B EIDs) + protocol + jettyNum + the jettyId array | CCU channel → peer/jetty mapping (chapter 6) |
| `ccuInstrRes` | `(deviceId, dieId)` | The per-die microcode instruction space: instrCount + the instrSpace BLOB (32K×32B) | The CCU microcode source (chapter 6) |
| `ccuInstr` | `ccuInstrResId` → ccuInstrRes.id | One row per microcode dispatch (startId/instrInfoSize) | Used only to sense "new microcode was dispatched"; decoding does not depend on it |
| `syncRecords` | — | Host-side stream synchronization records | Not used this time |
| `JettyMaps` | `opDetailId` | The per-operator eid mapping | Reserve (unused when ccuChannels covers it) |

> Table structure definitions are in `include/runnerdb/sim_op_db_types.h`; writer semantics in `src/runnerdb/tracedb/db_sim_op_db_ops.cc`.

> **Origin of the algorithmName column (algorithm selection result interception)**: a dual-path interception, both last-wins backfilling `sim::UpdateOpDetailAlgName`, mutually backing each other up and writing the same value.
>
> 1. **DFX interception stub (main path)**: after algorithm selection completes, the workload calls `HcclDfxRegOpInfoByCommId(commName, &HcclDfxOpInfoCompat)` per operator (the hccl repository's op_common.cc); its `algTag` carries the selected algorithm name (format `{opType_commName}_{algName}_{host|device}[_{dataType}...]`, graph mode `Graph_{algName}_{...}`). In Level=2 mode (the default) only level0+level2 are mounted; level1's dfx_stub is not in the process, and `src/proxy/level2/hcomm_api_stub.cc` preempts resolution with the level2 strong symbol (the preload order precedes the real libhcomm.so loaded by the workload via the python plugin chain); it extracts the algorithm name from algTag, backfills it, and then **forwards to the real implementation via `DlsymRealWithFallback` (RTLD_NEXT + libhcomm.so SONAME fallback + dladdr self-call guard), passing the return value through and leaving the call semantics unchanged**. The struct layout replicates hccl_res_dl.h (`static_assert` pins the algTag offset at 68); content validation (commId prefix + host/device suffix) filters out registrations without algorithm names such as op-begin, and backstops workload header drift. In Level=1 mode this stub is shadowed by the level1 dfx_stub (behavior as in the old version) and interception falls back to the log path.
> 2. **Log interception (backup path)**: the tool itself implements the workload's logging low-level interface (the workload's `DlogRecord` weak symbol resolves to `src/proxy/level2/log_stub.cc`). The level0 stub `RecordOpDbInfo` first inserts the opDetails row (setting the runnerdb global `g_currOpDetailId`) and then calls the real workload; the INFO-level algorithm-selection logs emitted by the in-workload selector (the three marker types `[HcclGetAlgRes] algName=` / `SelectMinCost: selected algName=` / the legacy selector `the selected algo type is `, overwritten by later matches for the same operator) are matched and extracted at the `DlogPrintStub` entry. The interception runs before the message enters the tool's log output (immune to `log_config.yaml` levels); the proxy layer additionally provides an `acllogCheckDebugLevel` always-pass stub (immune to the workload-side log-level gate).
>
> Old databases get the column added automatically by `OpDbOps::InitSchema()` via `ALTER TABLE`; the plugin's reads fall back to empty values for old databases without the column.

**Operator grouping model**: one operator instance = the rankSize opDetails rows under the same `(commId, opIter)` (one per rank), each carrying one opMemInfo and a set of tasks (`WHERE opDetailId=?`, the table name derived from that row's `pid` column as `opTask_P_<pid>`, following the checker's `QueryCompositeOpDetailByOpIter`).

### 4.3 The opTask Dynamic Tables and Multi-pid Handling

- Each task-writing process creates its own table `"opTask_P_" + getpid()`; the AICPU device-side process uses `getppid()` to share the table with the host.
- **Discovering all task tables** (enumeration is mandatory; multiple pids are the norm — an early sample db already had two, `opTask_P_477776`/`opTask_P_477780`; the current sample has one):
  ```sql
  SELECT name FROM sqlite_master WHERE type='table' AND name LIKE 'opTask_P_%'
  ```
- Consumption order: within one operator, by `id` auto-increment order (= the SQE dispatch order, which is the basis of first-come-first-served notify pairing).

### 4.4 BLOB Decoding Specification (pack(1), little-endian)

All BLOBs are raw memcpys of C structs (no serialization framework); the Python side decodes them with the `struct` module. The layouts below have all been verified against `hccl_vm_install/data/hccl_vm_data.db` (the v5 collection sample has opTaskMeta length 190B; historical samples 189B/188B).

#### 4.4.1 opTaskMeta (190 bytes)

The struct definition is shared with the writer: `include/sim_profiling_defs.h` (the single-source definition of the profiling reconciliation information) and `src/plugin/checker/header/internal/task_meta_defs.h` (HcclTaskMetaData).

v5 collection layout (vs. the 189B v4): after `sqeGroupId` a new `taskSrc` (1 byte) — the task source marker (`HcclTaskSrc`: 0 = the default SQE/aclrt native path, 1 = DPU, i.e. the host CPU RoCE `ibv_dpu_stub` collection path), letting the performance simulation's DPU sequence merging pass split precisely by source (section 5.1.2); the taskData start offset moves 69 → 70.

v4 collection layout (vs. the 188B v3): after `jettyId` a new `sqeGroupId` (1 byte) — the UDMA SQE batch-group marker (all WQEs within one doorbell share a group), letting the performance simulation entry merge by batch (section 5.1.1); the taskData start offset moves 68 → 69. Group-number semantics: **a ring-incrementing doorbell batch number 1..255** (wrapping at 255; the collection side's `device_sqe_parse_stub.cc` maintains the global `g_currSqeGroupId`, `% 255 + 1`) — the batch number is unique within a 255 window; other operators' doorbells, though not visible in this operator's task list, also consume batch numbers, so within the list the same stream with the same number is necessarily the same doorbell; **0 is reserved as "unlabeled"** (the HcclTaskMetaData constructor default) — the counter never takes 0, and the merging entry treats any `sqeGroupId <= 0` as non-participating (section 5.1.1).

v3 collection layout (vs. the 185B v2): after `taskType` a new `HcclTaskProfInfo` sub-struct (3 consecutive bytes, passed through opaquely by checker/runner): `profTaskType` (aligned with the hcomm TaskParamType value range 0~22) and `linkType`/`transportType` (aligned with the hcomm DfxLinkType value range 0~9 / DfxTransportType value range 0~4, used for reconciliation with profiling data); the taskData start offset moves 65 → 68.

> **Implementation status**: `db_reader.py` auto-identifies the layout by BLOB length — `>= 190B` as v5 (`<BBBBQIQQIBB16s16s`, taskSrc decoded into `HcclTaskMetaData.src_type`; this branch **must be checked before the v4 branch**, otherwise 190B would first hit the `>= 189` v4 branch and the eid/taskData offsets would misalign), `>= 189B` as v4 (`<BBBBQIQQIBB16s16s`, sqeGroupId decoded into `RawTask.sqe_group_id`, src_type=0), `188B` as v3 (`<BBBBQIQQI16s16s`, sqe_group_id set to -1, not participating in merging), `185~187B` as the legacy v2 (`<BQIQQI16s16s`, profInfo set to 0xFF=UNKNOWN) for backward compatibility, `< 185B` dropped with a warning. Consumption of profInfo (`task_type` display names + link/transport) **has landed** (#18, section 11.4).

v2 collection layout (vs. the early 169B version): the header gained `lcEid[16]` (the explicit local EID), and the taskData members once carried `srcRankId/dstRankId` fields.

> **Rank-field rollback: srcRankId/dstRankId are deprecated (current convention)**: the `srcRankId/dstRankId` fields once added to the taskData members have been rolled back and deleted, replaced uniformly by `srcDeviceId/dstDeviceId` — the collection side (estimate mode, `device_sqe_parse_stub.cc` etc.) writes the communication-domain rankId directly into the `srcDeviceId/dstDeviceId` fields, i.e. **the deviceId fields carry the rankId** (`0xFFFFFFFF` when the peer rank is unresolved). `db_reader.py` consumes them right after unpacking, named `src_rank_id/dst_rank_id` (reading `srcDeviceId` as `srcRankId`). This is a hard switch: old BLOBs collected before the field rollback (the dual rank/device field layout) are no longer supported.

```
Header 70B:  struct.unpack_from("<BBBBQIQQIBB16s16s", blob, 0)
┌──────┬──────┬──────────────┬────────┬───────────┬──────────────────────┐
│ Off  │ Len  │ Field        │ Type   │ Sentinel  │ Notes                │
├──────┼──────┼──────────────┼────────┼───────────┼──────────────────────┤
│ 0    │ 1    │ taskType     │ u8 enum│ —         │ redundant with the table's taskType column │
│ 1~3  │ 3    │ profInfo     │ sub    │ 0xFF      │ HcclTaskProfInfo:   │
│      │  1   │ .profTaskType│ u8 enum│ 0xFF      │ aligned with hcomm TaskParamType │
│      │  1   │ .linkType    │ u8 enum│ 0xFF      │ aligned with hcomm DfxLinkType │
│      │  1   │ .transportType│u8 enum│ 0xFF      │ aligned with hcomm DfxTransportType │
│ 4    │ 8    │ commId       │ u64    │ —         │ communication domain ID │
│ 12   │ 4    │ rankId       │ u32    │ 0xFFFFFFFF│ backfilled via device→rank when default │
│ 16   │ 8    │ deviceId     │ u64    │ —         │ physical device ID   │
│ 24   │ 8    │ streamId     │ u64    │ —         │ stream ID            │
│ 32   │ 4    │ jettyId      │ u32    │ 0xFFFFFFFF│ invalid = does not go over the network │
│ 36   │ 1    │ sqeGroupId   │ u8     │ 0         │ doorbell batch number, ring 1..255 (added in v4, section 5.1.1); 0 = unlabeled │
│ 37   │ 1    │ taskSrc      │ u8 enum│ 0         │ task source (added in v5, section 11.4.6): 0=default, 1=DPU (host ibv) │
│ 38   │ 16   │ rmEid[16]    │ bytes  │ all 0     │ remote EID          │
│ 54   │ 16   │ lcEid[16]    │ bytes  │ all 0     │ local EID (added in v2) │
│ 70   │ 120  │ taskData     │ union  │ interpreted by taskType, see below    │
└──────┴──────┴──────────────┴────────┴───────────┴──────────────────────┘
```

Inner layout of the taskData union (relative offset 69):

| taskType | Member | Format string | Fields (in order) |
|----------|------|--------|------|
| 0/1 (notify) | `NotifyTask` | `<IQIBB` | srcDeviceId (carries rankId), notifyId, dstDeviceId (carries rankId), notifyCount, protocol |
| 3 (transMem) | `TransMemTask` | `<IQIQQB` | srcDeviceId (carries rankId), srcOffset, dstDeviceId (carries rankId), dstOffset, len, protocol |
| 2 (reduce) | `ReduceTask` | `<IQIQQBBBB` | srcDeviceId (carries rankId), srcOffset, dstDeviceId (carries rankId), dstOffset, dataCount (actually a byte size), dataType, reduceOp, protocol, resv |
| 4 (ccu) | `CcuTask` | `<BBHHHII` + `<13Q` | dieId, missionId, timeout, instStartId, instCnt, key, argSize, args[13] |
| 5 (aiv) | `AivTask` | `<Q` | launchIdx |
| 6 (sync) | `SyncStreamTask` | `<Q` | syncIdx |
| 7 (writeWithNotify) | `WriteWithNotifyTask` | `<IQIQQQBBBBB` | srcDeviceId (carries rankId), srcOffset, dstDeviceId (carries rankId), dstOffset, len, notifyId, isReduce, dataType, reduceOp, protocol, notifyCount |

> `len` and `dataCount` are both **byte sizes** (the reduce field name is historical; it is actually used as a size).
> `WriteWithNotifyTask.len` is likewise a byte size; `isReduce=1` means the write payload is reduction data (`dataType`/`reduceOp` are valid then), mapped to a single `Write_With_Notify` task (section 5.2).

#### 4.4.2 The Complete taskType Enum Table

`HccLTaskMetaType` (`include/sim_common_defs.h:184-193`):

| Value | Enum | light_performance handling |
|----|------|----------------------|
| 0 | `NOTIFY_WAIT` | → local_wait / remote_wait (section 5.2) |
| 1 | `NOTIFY_RECORD` | → local_record / remote_record |
| 2 | `REDUCE` | → memcpy / local_copy (reduction computation approximation, section 5.7) |
| 3 | `MEM_CPY` | → memcpy / local_copy (determined by jettyId) |
| 4 | `CCU_GRAPH` | → CCU subgraph expansion (chapter 6) |
| 5 | `AIV_GRAPH` | → AIV subgraph expansion (section 12.6): launchIdx locates the task snapshot JSON, expanded into a (block, pipe) swimlane subgraph |
| 6 | `SYNC_STREAM` | → skipped, no node generated (section 5.6) |
| 7 | `WRITE_WITH_NOTIFY` | → single-task mapping to `Write_With_Notify` (network write + attached notify, not split, section 5.2) |

#### 4.4.3 opDetails.opDetail (28 bytes)

`OpDetails` (`task_meta_defs.h:141-165`): `<HHH` header + union:

```
opType u16@0 | dataType u16@2 | reduceType u16@4
opV1: count u64@6 | dataType u16@14 | reduceOpType u32@16          (28B total)
opV2: sendCount u64@6 | sendDataType u16@14 | recvCount u64@16
      | recvDataType u16@24 | extInfo u16@26                       (AllToallV-like)
```

opType is `HcclCMDType` (ALLREDUCE=2, ALLGATHER=6, REDUCE_SCATTER=7, ALLTOALL=10, etc.; the full enum is in `src/plugin/checker/header/external/hccl_types.h:162-189`), used for the operator annotation in the profiling report. The `opExtInfo` BLOB (optional) holds V-operator counts/displs, the AllToallV send matrix, etc.; this iteration only passes it through.

The V1/V2 layouts are distinguished by opType (a writer-side convention of the level0 stub, `hccl_op_stub.cc`):
**V2 covers only AllToAll(10)/AllToAllV(8)/AllToAllVC(9)** (`BuildOpDetailsV2`; sendCount/recvCount are this rank's total sent/received element counts); **AllGatherV(16)/ReduceScatterV(17) are V1 + opExtInfo** (count = this rank's element count). db_reader selects the layout by opType when decoding; for V2 operators it extracts the element counts and types of both send and receive sides (`send_count/recv_count/send_data_type/recv_data_type`); `data_size/data_type` keep the send side for old-consumer compatibility, and `reduce_op` is set to 0.

#### 4.4.4 The ccuChannels BLOB

| Field | Format | Notes |
|------|------|------|
| `leid` / `reid` | 16B raw bytes each | Source/destination endpoint EIDs (`URMA_EID_LEN=16`) |
| `jettyId` | `jettyNum × u32` little-endian | The consecutive jetty number array (the C struct reserves `u32[64]`; the measured sample has jettyNum=1, jettyId=(1024,)) |
| `protocol` | int column | CommProtocol: HCCS=0/TCP=1/ROCE=2/UB_CTP=3/UB_TP=4/PCIE=5/SIO=6 |

Note: the `srcRankId/dstRankId` columns actually contain device_ids (channels are established before communication domains, see the writer's comment at `hccp_ccu_stub.cc:401-405`); rank semantics must be corrected via opDetails.

#### 4.4.5 The ccuInstrRes instrSpace

- `instrSpace` = one die's **complete microcode instruction space snapshot**: `32K entries × 32B = 1 MiB` (`CCU_INSTRUCTION_NUM=32*1024`, `CCU_INSTRUCTION_SIZE=32`, `include/sim_common_defs.h:35-36`).
- Instruction i sits at byte offset `i*32`; `instrCount = max(historical, startId+instrCnt)`, **holes allowed**.
- On reading, take only the first `instrCount` entries; a CCU task's `instStartId/instCnt` are used directly as index ranges.
- The `ccuInstr` table is for run-time sensing only (the runner polls `COUNT(ccuInstr)+COUNT(ccuInstrRes)` changes); light_performance's decoding does not depend on it.

### 4.5 Intermediate Data Model (db_reader output)

```python
@dataclass
class OpExecutionGroup:          # one operator instance (single-rank view: only the target device's task data)
    comm_id: int
    op_iter: int
    op_type: int                 # HcclCMDType
    rank_size: int
    main_stream_ids: dict[int, int]      # deviceId → main-stream streamId (opDetails.streamId)
    tasks: list[RawTask]         # all SQEs of this operator, globally ordered
    mem_info: dict[int, MemInfo]         # deviceId → input/output/ccl ranges
    channels: dict[tuple, ChannelInfo]   # (srcDev, srcDie, channelId) → channel info
    instr_space: dict[tuple, list[bytes]]# (deviceId, dieId) → list of 32B instructions
    algorithm_name: str          # algorithm selection result (opDetails.algorithmName, backfilled by the DFX/log dual path; empty string for old dbs)
    ub_multi_channel_num: int    # UB multi-channel (jetty) count persisted from env (opDetails.ubMultiChannelNum; old db/zero → 1); configuration intent only — conversion takes the db's actual values (task jettyId hits first) as authoritative, and this value only serves as a legacy-db fallback (section 7.2)
    send_count / recv_count: int # element counts of both sides (V2-layout operators; V1 same as count)
    send_data_type / recv_data_type: int # data types of both sides (same)

@dataclass
class RawTask:
    global_id: int               # global order across opTask_P_* tables (sorted by table pid numerically + in-table id)
    op_detail_id: int
    device_id: int
    stream_id: int
    meta: HcclTaskMetaData       # decoding result of 4.4.1 (dataclass form)
```

`meta` contains the v2 additions: the header's `lc_eid` (the explicit local EID, used preferentially for local eid resolution in section 5.5); NotifyTaskData/TransMemTaskData both carry `src_rank_id/dst_rank_id` (under the estimate collection convention, unpacked from the rankId values carried in the deviceId fields, see the rank-field rollback in section 4.4.1).

### 4.6 Data Integrity Checks

For each `OpExecutionGroup`:

1. **Single-rank filtering (design premise)**: the performance plugin consumes **single-rank task data** only (the sample db contains only device 1 — the design norm, not missing data). If the db contains multi-device data, filter opDetails and their tasks by the target deviceId (`--rank`, defaulting to the first device); `rank_size` is passed through as metadata only, and `len(opDetails rows) == rankSize` is not required.
2. **Notify peers** (no backfill):
    - The estimate collection convention (`device_sqe_parse_stub.cc`, uniform for both task types): a notify's `srcDeviceId` (carrying rankId) = the record side and `dstDeviceId` (carrying rankId) = the wait side, both filled in explicitly by the sending side; `0xFFFFFFFF` when the peer rank is unresolved.
    - The early `dstDeviceId == 0` backfill fallback has been removed with the rank-field rollback (the 0 sentinel conflicts with the legitimate rank 0, and once the sending side always fills explicitly there is nothing to backfill).
    - The notify carried by `WRITE_WITH_NOTIFY` (7) targets the **write peer** (the wait side is not in this db — the single-rank simulation premise) and does not participate in local pairing; its `dstDeviceId` (carrying rankId) is the write destination.
    - Note: the runner/checker consumers (`DecodeAndExpandTaskMeta`) split 7 into [write, NOTIFY_RECORD] sub-tasks at the decoding boundary; light_performance **does not split** — single-task mapping to `Write_With_Notify` (section 5.2), keeping simulated tasks in one-to-one correspondence with db tasks.
3. **Decoding length checks**: `len(opTaskMeta) >= 185` (length-adaptive v4/v3/v2 layouts, section 4.4.1), `len(opDetail) >= 28`, `len(instrSpace) >= instrCount*32`; on failure the row is dropped with a warning (the checker does a raw memcpy; this is more lenient).

### 4.7 Decoding Example (measured against hccl_vm_data.db)

Sample db (REDUCE_SCATTER, opType=7, dataType=4/FP32, count=8, rankSize=2, devType=6/950), measured decoding results:

- The `opTaskMeta` length is consistently 188B (a v3 collection sample; 189B from v4 collection on, section 4.4.1); taskType distribution: 4 (CCU_GRAPH) alternating with 6 (SYNC_STREAM).
- opDetails contains only device 1 (rank 0) → single-rank data (the design norm); the main stream is stream 2.
- Task sequence (main stream per opIter):

```
stream 2 (main stream):  CCU_GRAPH(die=1, mission=0, instStartId=14, instCnt=100, argSize=13)
                         SYNC_STREAM(syncIdx=n)          # microcode dispatch + stream sync
```

- The CCU task's args match the data directory's `sqe_info_device_1_die_1_mission_0_startId_14.txt` item by item (args[0]=281475405602881, args[1]=281475405602945 …); `args[0]/args[1]` measured as opMemInfo's inputAddr/outputAddr.
- `ccuInstrRes` (dev 1, die 1) instrCount=114 = instStartId(14) + instCnt(100).
- In the early 169B sample containing MEM_CPY/NOTIFY, it was measured that a MEM_CPY's srcOffset/dstOffset can both fall into opMemInfo's input/output/ccl ranges (`input ⊃ output`; ReduceScatter's output is the first 1/rankSize segment of the input); a network copy with a jettyId also has its offsets appear as "local-range addresses" (communication-domain memory is symmetrically laid out — the peer buffer has the same VA as the local one), so **direction determination must not rely on addresses alone** (see section 5.5). This conclusion also holds for v2 data.

#### 4.7.1 The v2 AICPU-Mode Sample (opTask_P_118800)

REDUCE_SCATTER, rankSize=8, count=32768 (FP32, output=128KB), 76 tasks, streams 2 (main)/6 (dispatch)/7..13 (one stream per peer). Key differences from the CCU-mode sample:

- taskType distribution: NOTIFY_WAIT×30, NOTIFY_RECORD×30, MEM_CPY×8 (7 network writes jet=1..7 + 1 local), REDUCE×7 (local), SYNC_STREAM×1; no CCU_GRAPH, `ccuChannels` empty.
- **Directions are all determined by the rank dimension** (rule 1 of section 5.5): the 7 network MEM_CPYs are all `srcRank=0/dstRank=1..7` (write); their offsets do not intersect the opMemInfo ranges (range inference fails), `direction_inferred=0`.
- **notifyId reuse across ranks**: e.g. `RECORD(nid=30, dst=dev2)` (wait side on the peer, skipped) pairs with the local `WAIT(nid=30)` (record side on the peer, not in this db), 7×2 each across two rounds; 16 local pairs (nid 3/13 main↔dispatch stream, 15..27 dispatch→peer streams, 6..12 peer→dispatch), 14 unpaired local WAITs → charged as `remote_wait_delay` (section 5.4).
- lcEid/rmEid match ranktable.json verbatim (`…0040…01010001` → port `1/0` etc.); the network tasks' ports are all resolvable.

### 4.8 The eid→rank Index (`build_rank_index`, peer rank resolution)

Peer rank resolution (the SQE fallback of section 5.5, the CCU main path of section 6.7) shares one eid(hex) → rank_id index, with construction priority and basis:

1. **The RankEidMap table (main path)**: the `RankEidMap` table of the runnerdb `hccl_sim.db` (same directory as hccl_vm_data.db). In estimate mode the Communicator table has only this rank's row, so the peer rank is authoritative here (`sim_models.h` comment; host precedent `GetRmtRankIdByEid`, `device_sqe_parse_stub.cc:889`). The table is a column-wise store of `sim::RankEidMap` (`id INTEGER PK + rank_id INTEGER + eid BLOB(16B)`); the eid is in "hex-string byte order", same origin and order as `ccuChannels.leid/reid`; the Python side matches directly by `bytes.hex()` equality, reading `SELECT rank_id, eid FROM RankEidMap`. The table is written from the ranktable.json parse (`topo_ascend_cluster_parser.cc:229`) and wholly rewritten with communication-domain initialization in the mock-comm scenario, hence authoritative.
2. **ranktable.json (fallback)**: when RankEidMap is empty/`hccl_sim.db` is missing/the table is absent, expand `rank_list[].rank_id ↔ level_list[].rank_addr_list[].addr` (addr_type=EID) to build an isomorphic index. Measured: both paths yield exactly the same index (8 ranks × 9 eids = 72 entries).

Opened read-only (`file:…?mode=ro` URI); read failures (including a missing table) degrade to the fallback instead of erroring.
Note that **`ccuChannels.srcRankId/dstRankId` must not be used directly as communication-domain ranks**: the writer (`hccp_ccu_stub.cc:401-405`) explicitly fills in the global endpoint deviceId (channels are established before communicators; one channel can be reused by multiple domains), which is offset from the opDetails.rankId numbering system — precisely why the checker abandoned that field (`g_allRankChannelInfo` stores only dstDeviceId/dstDieId).

---

## 5. SQE Task Graph Generation (Sub-requirement 2 · second half, the focus of this iteration)

### 5.1 Overall Pipeline

```
OpExecutionGroup
   │
   ▼
 ⓪ SQE batch merging (sqe_group_merge.py, section 5.1.1): UDMA data tasks within the same (stream, sqeGroupId) batch merged into 1
   │
   ▼
 ⓪' DPU sequence merging (sqe_group_merge.py, section 5.1.2): a DPU large-message N-1 prefix blocks + the tail WRITE_WITH_NOTIFY merged into 1
   │
   ▼
 ① Per-SQE → Task nodes (the mapping table of 5.2; CCU_GRAPH handed to chapter 6 for expansion)
   │     stream_id: int (SQE streams use the raw streamId; CCU skeleton tasks return to their SQE's original stream, section 6.5)
   ▼
 ② stream serial chains: grouped by (deviceId, streamId), global_id ascending → dep_graph.add_stream_chain
   ▼
  ③ notify pairing: cross-rank tasks do not participate in pairing (nodes kept); local notify only, first-come-first-served → dep_graph.add_match (section 5.4)
   ▼
 ④ Network task parameter completion: direction inference / eid resolution (section 5.5)
   ▼
 ⑤ CCU subgraph expansion (chapter 6): CCU_GRAPH placeholder → microcode instruction interpretation → inner nodes + Event pairing
   ▼
 ⑥ Output assembly: (SimConfig, DependencyGraph) → HcclSimulator(config, dep, topo)
```

### 5.1.1 SQE Batch Merging (pre-graph preprocessing)

On the collection side, one UDMA doorbell (SQE) can carry multiple WQEs; tasks are still persisted per WQE and marked with `sqeGroupId` for batch membership (a ring-incrementing doorbell batch number 1..255, wrapping at 255, never 0; 0 = the construction default "unlabeled", section 4.4.1). Before graph construction, batches are split by **(streamId, sqeGroupId)** — the split key explicitly includes the stream — merging all data tasks of a batch (MEM_CPY/REDUCE/WRITE_WITH_NOTIFY) into a single entry, aligned with hcomm's bulk-transfer profiling `ExecProfilingAll` semantics. The three entries (`pipeline.py`/`__main__.py`/`dump_graph.py`) call it uniformly, keeping simulation and dump consistent:

- **Isolation guaranteed by per-stream grouping**: the split key contains streamId, so **tasks across streams are never merged into the same batch** (a doorbell belongs to exactly one stream anyway, and a single-doorbell batch is never split by the key); the group number (doorbell batch number) is unique within a 255 window — other operators' doorbells, though not visible in this operator's task list, also consume batch numbers, so **the same stream with the same number is necessarily the same doorbell**, with no cross-doorbell mis-merging (safe for multi-operator dbs).
- **Descriptor information** (type/address/endpoint/notifyId/reduction parameters/profInfo) is taken from the **last** data task of the batch, and **the length is the batch total** — field-by-field consistent with `ExecProfilingAll(loc[insNum-1], rmt[insNum-1], totalSize, transferOp[insNum-1])`; the trace/dump display name likewise takes the last task's op name (section 11.4.1). When a batch mixes write/read directions or different dataTypes, it follows the last task as well (a single SQE batch is usually homogeneous; mixing is a rare scenario).
- **Not participating in merging**: notify/SDMA/synchronization tasks (notifyIds are unique and pairing depends on order; local tasks are kept as-is and do not affect batch boundaries); unlabeled/numberless tasks (`sqeGroupId <= 0`: 0 = unlabeled, -1 = v3 and earlier BLOBs without the field) are kept as-is and **cut off the current batch** (batch membership undeterminable; conservatively close the current batch); UDMA non-data tasks (inline write-with-notify) participate only in batch splitting, and those interspersed within a batch are placed after the merged task (notify causality).
- The merged task occupies the slot of the batch's first data task (the batch head); the stream-containing split key guarantees that tasks within a batch share stream and jetty, so the relative order of the stream serial chains (section 5.3) and notify pairing (section 5.4) is unaffected; local (non-UDMA) tasks do not participate in merging and do not reset batch boundaries (kept in place, not affecting batch continuity).

### 5.1.2 DPU Sequence Merging (pre-graph preprocessing)

Merging of the DPU (host CPU RoCE) path's large-message WriteWithNotify sequences, executed after 5.1.1 (called uniformly by `pipeline.py`). Rules and semantics are in section 11.4.6: scanning along the DPU stream order for MEM_CPY chains with **consecutive src/dst double addresses** (only data tasks with `src_type==1` of DPU origin participate; other tasks are kept as-is without cutting the chain), merged into a single entry terminated by an address-consecutive WRITE_WITH_NOTIFY — **the terminating task is a natural terminator**: two independent WriteWithNotify calls can never be mis-merged (each call's tail block necessarily closes the current chain), leaving only the one theoretical scenario of "an independent pure write happening to abut a WriteWithNotify's start address" (semantically equivalent to one stretch of consecutive data + a tail notification, with no difference in the simulation result). Chains without a terminator are not merged (independent pure writes stay per-task `RDMASend`s); the merged task occupies the terminator's slot (notify causality), the merged prefix blocks are removed from their positions, and unmerged tasks keep their original stream order.

**Single-rank graph construction strategy (design premise, the main difference from the checker)**: the db contains only single-rank task data, and the DependencyGraph describes only that rank's tasks and dependencies. **Cross-rank pairing edges (post-wait relations) are never built (task nodes are kept, approximated with a fixed remote latency)**:

- SQE level: a RECORD with waitDev ≠ this device (cross-rank post) and a WAIT with recordDev ≠ this device (cross-rank wait) **keep their task nodes** — graphed normally in stream order (src≠dst expresses the remote end, charged a fixed remote latency) — but **no pairing edge is built**; only the post-wait pairing within the single rank matters (section 5.4).
- CCU level: instructions posting to remote Events and waits depending on remote Event setting **likewise generate task nodes** (Notify_Record/Notify_Wait, src=local, dst=INVALID → fixed remote latency) but build no cross-rank pairing edges (sections 6.4/6.6).
- **Cross-rank data transfers are kept** (MEMCPY with direction=write/read): they are the main body of this rank's network bandwidth usage; only the synchronization dependency edges are ignored, never the transfers themselves.
- makespan semantics: an operator's end-to-end time from the single-rank view = this rank's computation/copying + the network transfers initiated locally + the synchronization waits within this rank; when the remote side becomes ready is not modeled (equivalent to assuming the remote side is instantly ready).

**Simulation granularity**: per-operator by default (one DependencyGraph, one simulation, one record per `(commId, opIter)`), consistent with the checker's per-operator verification; `--all-in-one` offers an optional all-in-one mode (multiple operators on the same stream are naturally serial).

### 5.2 taskType → hccl_sim Task Mapping

Aligned with HCCLSIM's new task model (`TaskType`: `NOTIFY_RECORD`/`NOTIFY_WAIT`/`REDUCE_INLINE`/`MEMCPY`/`UB_INLINE_WRITE`/`UB_WRITE_OR_READ`/`WRITE_WITH_NOTIFY`, see section 7.3):

| db taskType | Condition | hccl_sim TaskType | Task parameters | Latency model |
|-------------|---------|-------------------|-----------|---------|
| NOTIFY_RECORD (1) | waitRank == local rank | `NOTIFY_RECORD` | notify_id=int, src=dst=local_rank | Fixed + triggers an Event |
| NOTIFY_RECORD (1) | waitRank != local rank | `NOTIFY_RECORD` (cross-rank post: node kept, not paired) | notify_id=int, src=local_rank, dst=peer rank (INVALID if unresolved) | Fixed remote_record_delay, no Event triggered |
| NOTIFY_WAIT (0) | recordRank == local rank | `NOTIFY_WAIT` | Same as above | Waits for an Event |
| NOTIFY_WAIT (0) | recordRank != local rank | `NOTIFY_WAIT` (cross-rank wait: node kept, not paired) | notify_id=int, src=peer rank (INVALID if unresolved), dst=local_rank | Fixed remote_wait_delay |
| MEM_CPY (3) | jettyId == INVALID | `MEMCPY` | size=len, src/dst_rank = the taskData endpoint ranks (local if unfilled) | On-chip memory dynamic shared bandwidth |
| MEM_CPY (3) | jettyId valid, write direction | `UB_WRITE_OR_READ` | size=len, src_rank=local, dst_rank=peer rank, src/dst_eid, jetty_id, protocol, is_write=True | Port write-direction shared bandwidth |
| MEM_CPY (3) | jettyId valid, read direction | `UB_WRITE_OR_READ` | size=len, src_rank=peer rank, dst_rank=local, src/dst_eid, jetty_id, protocol, is_write=False | Port read-direction shared bandwidth |
| REDUCE (2) | jettyId == INVALID | `REDUCE_INLINE` | size=dataCount, data_type=the task-level dataType enum name, src/dst_rank as in MEMCPY's local branch | On-chip memory dynamic shared bandwidth |
| REDUCE (2) | jettyId valid | Same as MEM_CPY's network branch (the approximation of section 5.7) | Same as above (incl. data_type) | Same as above |
| WRITE_WITH_NOTIFY (7) | Always the write direction (local src → remote dst, no direction inference) | `WRITE_WITH_NOTIFY` (**single task, not split**) | size=len, notify_id=notifyId, src_rank=local, dst_rank=peer rank (falling back via the eid→rank index if unresolved), src/dst_eid, jetty_id, protocol, is_write=True; when isReduce=1, data_type=dataType enum name | Port write-direction shared bandwidth + fixed record latency (remote) for the notify after the write lands |
| CCU_GRAPH (4) | — | (expanded, chapter 6) | — | — |
| AIV_GRAPH (5) | — | (expanded, section 12.6) | — | — |
| SYNC_STREAM (6) | — | **Skipped** (host-side stream sync point, section 5.6) | — | — |

> waitRank/recordRank are the taskData endpoint rankIds (carried in the deviceId fields; src = record side, dst = wait side, sections 4.4.1/4.6), used only to **determine local vs cross-rank**: cross-rank notify tasks keep their nodes at the mapping stage but do not enter pairing (the strategy of section 5.1); pairing happens only between local notifies. A notify's local/remote status is expressed in the new model by `src_rank == dst_rank` (`is_local_notify`).
> **WRITE_WITH_NOTIFY (7) single-task mapping** (one-to-one with db tasks; not split into write + NOTIFY_RECORD sub-tasks): the direction is always write (the sender-side convention src local → dst peer, no direction inference of section 5.5), going through port write-direction shared bandwidth; after the write lands, a notify is sent to the peer and charged a fixed record latency (the peer's wait is not in this db — the single-rank simulation premise, same as cross-rank record semantics; the self-write src==dst edge case is charged local record latency); `notifyId` is kept with the task (trace/dump display), and `isReduce=1` affects only the `data_type` display (same enum-name mapping as the REDUCE branch).
> **Network tasks consume taskData ranks directly** (the deviceId fields carry rankIds; sender-side convention: write = src local/dst peer, read = src peer/dst local): write fills `dst_rank=peer rank`, read fills `src_rank=peer rank`; an unresolved peer rank (`0xFFFFFFFF` or equal to local) degrades to INVALID (section 10.1). The direction is carried explicitly by `is_write`; the simulator no longer relies on the `src_rank==0` heuristic (fixed in section 10.3 #1; the legacy task.txt input path still uses the heuristic).
> The local eid takes the SQE's explicit lcEid first (added in v2 collection), falling back to derivation via jettyId → the ccuChannels channel's leid (sections 5.5 and 10.1).
> The TaskType in this table is the internal latency-model classification; the trace/dump task display names have switched to profInfo.profTaskType's op names (the mapping in section 11.4.1; section 10.3 #18 landed), with their correspondence to this table's TaskType governed by the "simulated TaskType" column of section 11.4.1.

### 5.3 Stream Serial Chain Construction

- Group by `(deviceId, streamId)`; within a group, order by `global_id` ascending (= the SQE dispatch order) to form the chain.
- The simulator starts one simpy process per chain, executing serially (chapter 7) — **no need for the checker's mainStart virtual origin and main-stream special-casing**: the simulation cares about end-to-end makespan, and each chain may start in parallel from time 0; synchronization with the main stream arises naturally from the WAITs at the chain heads.

### 5.4 The Notify Pairing Algorithm (local only)

**Cross-rank post-wait edges are all ignored** (the strategy of section 5.1): before pairing, classify by the peer backfill results of section 4.6; cross-rank notify tasks (a RECORD with waitDev ≠ this device, a WAIT with recordDev ≠ this device) keep their nodes at the mapping stage of section 5.2 (graphed in stream order) but do not enter pairing. Hence the pairing key simplifies from the checker's triple to the single notifyId:

```
checker semantics:  pairing key = (recordDeviceId, waitDeviceId, notifyId)   ← multi-rank
this plugin:        filter cross-rank first → pairing key = notifyId          ← single rank
```

Consistent in principle with the checker's `AddLocalNotifyEdges` (dispatch-order simulation + first-come-first-served consumption, `task_graph_generator_v3.cc:847-946`); light_performance simplifies it to **two scanning passes + first-come-first-served**:

```
Input: all local notify tasks of an operator (cross-rank nodes kept but not participating)
Pass 1: scan in global_id ascending order
    RECORD → pending_records[notifyId].append(task_id)                        # queue
    WAIT   → if pending_records[notifyId] is non-empty:
                 rec = pop the queue head; dep_graph.add_match(wait_id, rec_id)  # first-come-first-served
             else:
                 unmatched_waits.append(wait_id)                              # waits for a "later" record
Pass 2: handle unmatched_waits (the case of a WAIT appearing before its RECORD)
    Replay in global_id order: a WAIT hangs when unmatched; when a RECORD arrives, pair it with the earliest hung WAIT
    (successfully paired RECORDs are also removed from pending_records, keeping diagnostic counts accurate)
Wrap-up: leftover WAITs → normal (see below); leftover RECORDs → warning, normal data should not have any
```

Notes:

- The db's id order is the dispatch order, and the stream serial chains already guarantee that "a task after a WAIT on the same stream cannot run first", so the checker's full queue simulation and deadlock detection are unnecessary (deadlock surfaces in the simulation as an anomalous makespan / unexecuted tasks).
- Multiple RECORD/WAIT for the same notifyId (e.g. n11/n15 appearing repeatedly on stream 6 in the early 169B sample, two main-stream rounds) pair naturally under the first-come-first-served rule; **notifyId reuse is allowed**.
- **Unpaired local WAITs are normal semantics**: in the v2 AICPU sample (section 4.7), notifyIds are reused across ranks — the local `RECORD(nid=30, dst=dev2)` (wait side on the peer; node kept but not paired) and the local `WAIT(nid=30)` (record side on the peer, not in this db) appear in pairs; that WAIT is charged a fixed `remote_wait_delay` in the simulation (section 7.6), with the warning being informational only.
- In the early 169B sample, the cross-rank pairs `RECORD(n18, s1→d2)` (notifying dev2) and `WAIT(n18)` (backfilled recordDev=2) both keep their nodes and build no cross-rank pairing edge: graphed in stream order, `src≠dst` with a fixed remote latency; the data-transfer tasks on stream 8 (MEMCPY(jet=3) etc.) are unaffected.

### 5.5 Direction and eid Resolution for Network Tasks

**Direction determination** — network data tasks map uniformly to `UB_WRITE_OR_READ`; the direction decides the port charging direction (is_write) and the rank endpoint values. The taskData endpoint rankIds are carried in the deviceId fields (the rank-field rollback of section 4.4.1), with the sender-side convention (`device_sqe_parse_stub.cc`): write = src local/dst peer, read = src peer/dst local:

| Priority | Rule | Basis |
|--------|------|------|
| 1 | srcRank == local and dstRank ≠ local → write; dstRank == local and srcRank ≠ local → read | The collected endpoint rankIds (carried in the deviceId fields, section 4.4.1); the measured samples (section 4.7) are all determined this way, with no inference |
| 2 | When ranks are undifferentiated (equal or both unfilled), use the memory ranges: dst falls into the local output range → read; src falls into the local input range → write | Generalized from the measured samples (section 4.7); fails when task offsets do not intersect the opMemInfo ranges |
| 3 | Fallback: default write, counted by the `direction_inferred` diagnostic | — |

> Network tasks carry `is_write` explicitly on the Task (fixed in section 10.3 #1; the CCU path of section 6.7 fixed in sync); the simulator uses it to choose the write/read charging direction and the port-query eid (`src_eid`/`dst_eid`), no longer relying on the `src_rank==0` heuristic; the legacy task.txt input path lacks the field and falls back to the heuristic.
> `WRITE_WITH_NOTIFY` (7) **does not participate in direction determination**: its semantics are always write (local src → remote dst), with `is_write=True` set directly at graph construction.

**eid resolution** — network tasks look up physical ports via eids in the ranktable (`TopoResolver.get_ports_by_eid`):

```
SQE:        the local eid takes the SQE's explicit lcEid first (added in v2); by default via jettyId
            ──ccuChannels (this device's outbound channel)──> leid (local eid)
            the peer takes the channel's reid first, falling back to the SQE's rmEid; when the channel is missing, the local eid degrades to any local channel's leid
CCU microcode: channelId → channels[(dev,die,channelId)] → leid/reid + jettyId list
            when the channel is missing, the local eid takes that mission's SQE lcEid first, degrading to any same-die channel's leid
write direction: the simulator queries task.src_eid → ports; read direction queries task.dst_eid → ports
```

- `protocol`: the channel's protocol column → HCCS/TCP/ROCE/UB_CTP/UB_TP/PCIE/SIO (CommProtocol names, display only); `link_type`/`transport_type`: the task's profInfo (DfxLinkType/ProfTransportType names, sections 11.4.2/11.4.3, filled uniformly by `_add_task`, reconciled with msprof L1).
- An unresolvable local eid warns + increments `eid_unresolved`; if network tasks exist without a ranktable, the simulation is skipped entirely (TopoResolver raises on missing eids, see section 10.3).

**Peer rank resolution** — the peer rank (`_peer_rank`) of an SQE network task: the taskData endpoint rankId (carried in the deviceId fields, already resolved by the sender via `GetRmtRankIdByEid`) takes priority; when unresolved (UINT32_MAX/local value), fall back via the eid→rank index (section 4.8) by the peer eid; still nothing → INVALID + a `rank_unresolved` count.

### 5.6 SYNC_STREAM Handling

A host-side stream synchronization point (appearing once per round on the sample's main stream), meaning the host waits for this stream to finish — **it does not represent a device-side task**: no task node is generated and no time is consumed (the makespan is simply the end time of the stream chain's last task).

- The `skipped_sync` diagnostic is counted;
- it was once approximated by "an unpaired local `NOTIFY_RECORD` fixed-latency placeholder", removed because it would introduce a spurious `local_record_delay` at the chain tail (and appear in the trace as a pseudo-notify task with notify_id=invalid).

### 5.7 The REDUCE Approximation

Reduction = network transfer + computation. The current model approximates it by data movement:

- Network (jettyId valid): charged port-bandwidth latency as `UB_WRITE_OR_READ` (direction per the determination in section 5.5).
- Non-network (jettyId INVALID): mapped to `REDUCE_INLINE`, charged via on-chip memory dynamic shared bandwidth (`size / hbm_bandwidth`); computation latency is not yet itemized (it can later be calibrated by `dataType×dataCount`, see the data_type field gap in section 10.1).

### 5.8 Comparison and Simplification vs. the Checker's Graph Construction

| Checker step | light_performance | Rationale |
|--------------|-------------------|------|
| mainStart virtual node + main-stream in-edge special-casing | Removed | The simulation needs only the makespan; the chain-head WAIT already expresses the synchronization |
| AddLocalNotifyEdges queue simulation + deadlock detection (GRAPH_DEADLOCK) | Two-pass first-come-first-served scanning, no deadlock detection | No verification requirement; anomalies surface as simulation results |
| AddInterRankNotifyEdges cross-rank pairing (whole-graph BFS simulation) | **Fully removed**: all cross-rank post-wait pairing edges ignored (notify task nodes kept, graphed in stream order) | Single-rank graph construction (the core difference) |
| MemSlice address resolution + memory layout tables | Range attribution for direction determination only (optional) | The simulation needs only len, not an exact memory model |
| CheckSlaveTaskQueue structural verification of streams | Removed | Not a verification tool |
| Memory conflict/semantic verification/synchronization conflict/reachability/single-task checks | All removed | Not a verification tool |
| CompactSyncNodes (SYNC_STREAM merging) | Skipped, no node generated (a host-side sync point, not a device-side task) | The makespan is the stream chain's last-task end time (section 5.6) |
| AIV subgraph expansion | Ported (section 12.6, single-rank trimmed: no boundary nodes, no CpGM loop merging, cross-rank flags unpaired) | Task snapshot JSON → swimlane subgraph |
| CCU subgraph: queue parallelization rework, loop merge, resource conflict verification | A simplified implementation of queue parallelization (section 7.4.1: assembly-time skeleton/unit splitting + fork/completion-set joining with extra edges + the `#v` virtual stream); loop merge implemented identically (section 6.5); resource conflict verification removed | Parallelization eliminates queue serialization distortion (section 7.4.1); verification-free with a controllable node count |

### 5.9 Output Assembly

```python
def build(group: OpExecutionGroup, sim_config: SimConfig | None = None
          ) -> tuple[SimConfig, DependencyGraph]:
    dep = DependencyGraph()
    # ① SQE → Task (CCU_GRAPH stashed as a placeholder)
    # ② stream chains (int stream ids)
    # ③ notify pairing (add_match)
    # ④ direction/eid completion
    # ⑤ CCU expansion (ccu_graph_builder.expand_ccu_graph(..., local_rank, alloc_stream))
    return sim_config, dep
```

- `SimConfig` source: the JSON specified by `--config` / the manifest setting (the format of section 7.2, units us/GBps), plus the bandwidth utilization configuration.
- Topology: `TopoResolver` is built by the CLI layer (ranktable location in section 3.3) and passed into the simulator.
- The output can go straight into `HcclSimulator(config, dep_graph, topo).run()` (returns a dict, see section 7.1).

---

## 6. CCU-Mode Task Graph Generation (Sub-requirement 3, the focus of this iteration)

### 6.1 Organization of CCU Data in the db

```
The SQEs with taskType=4 (CCU_GRAPH) in opTask_P_<pid>
    └─ taskData.ccu: {dieId, missionId, timeout, instStartId, instCnt, key, argSize, args[13]}
           │  instStartId/instCnt bound the instruction window [instStartId, instStartId+instCnt)
           │  args[13] consumed one by one by LOAD-class instructions (every 13 args read advances sqeIndex)
           ▼
ccuInstrRes (deviceId, dieId) → instrSpace: the 32K × 32B microcode instruction space
ccuChannels (deviceId, dieId, channelId) → {dstDeviceId, dstDieId, leid/reid, jettyId[]}
    └─ channel register values → peer location and jetty
```

- SQEs are merged into dispatch contexts by `(dieId, missionId, queue)` (single-device graph construction, deviceId constant; the queue is the SQE's stream) following the checker's `CcuMissionKey` + latest-node-append semantics (`task_meta_translator_v3.h:47-62`): an SQE with the same key joins the same context only when **contiguous with the previous one** (the previous one's `instCnt==13` and its `instStartId` abuts; `IsContiguousCcuSqe`, `task_meta_translator_v3.cc:213-231`); otherwise a **new context** is created — multiple dispatches of the same mission (instruction-window wrap-and- resend, typically "head SQE (13 Load SqeArgs) + body SQE" sent twice in a row) each expand independently: each context fully replays its own instruction window (including the Load SqeArgs header, re-initializing loop counters and other registers with **this dispatch's args**), avoiding the later dispatch inheriting the previous one's residual register state and losing data movements (section 10.3 #20).
  - **args consumption** (the checker's `CcuGraphStateV3::GetSqe` semantics): SQEs within a context are ordered by dispatch, and args are consumed slot by slot — every 13 args read (reaching the last slot `sqeArgsId==12`) advances the cursor to the next SQE; under the typical layout, the head SQE's 13 Load SqeArgs consume the head SQE's args[0..12], and the subsequent Load instructions within the body SQE's window consume the body SQE's args.
  - **The register/Event bitmaps are shared globally across contexts** (the checker's `AllRankParamRecorder::Global()` semantics): a later dispatch's wait can be resolved by an Event bit left over by, or residual post accounting from, an earlier dispatch — consistent with the checker's behavior of sharing the recorder across graphs.
  - **Dispatch contexts on the same queue advance strictly serially in dispatch order** (checker queue semantics: a single queue advances strictly in instruction order; a later TaskCcuGraph on the same stream must wait for the previous one); across queues they advance jointly by round-robin (section 6.6).
- Subgraph attachment point: the CCU_GRAPH SQE's position in the stream chain is the subgraph entry; after expansion the placeholder is removed (no placeholder nodes are introduced into the task graph), and the subgraph is attached to the SQE's predecessor/successor tasks via extra edges (section 7.4.1).

### 6.2 Microcode Instruction Format (fixed 32B)

Same origin as `${HCOMM_CODE_ROOT}/src/base_comm/resources/ccu/ccu_microcode` (this repository's reference copy: `ai_skills/skills/convert-ccu-microcode/references/ccu_microcode_v1.h`):

```
CcuInstr = CcuInstrHeader (2B) + union { V1(A5) | V2(A6) | V3 } (30B)

CcuInstrHeader bitfields (little-endian u16):
    code     : 11 bit   (header & 0x7FF)      instruction code
    type     :  4 bit   ((header >> 11) & 0xF) instruction class
    reserved :  1 bit

Instruction classes: LOAD_TYPE=0x0 | CTRL_TYPE=0x1 | TRANS_TYPE=0x2 | REDUCE_TYPE=0x3
```

Chip-generation → instruction-set version mapping (the checker's `GetCcuInstrVersion`, `ccu_task_transform_v3.cc:175-184`): `Ascend950 → A5/V1`, `Ascend960 → A6/V2`, other devTypes fall back to A5; derived from the Device's soc_version (hccl_sim.db) or `opDetails.devType` (`expand_ccu_graph` picks the `_MissionContext`/`_MissionContextA6` interpreter by `dev_type`). **Both generations' instruction sets are implemented** (A6 ported from the checker's `ccu_task_transform_instruct_a6_v3.cc`, section 11.3.3); an overview of the A5/A6 instruction-set differences is in section 6.8.

### 6.3 Instruction Type → Task Mapping

#### 6.3.1 Master Table

| Instruction class | Representative instructions | light_performance behavior | Produced Task |
|----------|---------|----------------------|-----------|
| LOAD (register writes) | LoadSqeArgsToXn/GSA, LoadImd, LoadX, arithmetic (A6 Add/Sub/…) | Updates the register model; the data plane **produces no nodes**; A6 LOAD-class instructions generally carry a `setCKE` tail field (non-zero mask → a local `NOTIFY_RECORD`, the checker's `ProcessSetMask` semantics); A6 Load/Store (on-chip memory↔Variable data plane) does not model on-chip memory contents, and registers are not backfilled (only the setCKE synchronization semantics are kept, with a warning for the record) | — (Notify_Record when an A6 setCKE is non-zero) |
| CTRL: SetCKE/SetCKBit | Set an Event bit | Local → `NOTIFY_RECORD` (Event accounting registered, with mask); remote target (cross-rank post, SyncCKE etc.) → remote `NOTIFY_RECORD` (unpaired, section 6.6) | Notify_Record |
| CTRL: Wait/Jmp/Fence | Wait for an Event bit / jump / fence | Event wait (A5 embeds a waitCKE field): insufficient bits pause that queue's pointer; sufficient bits generate a `NOTIFY_WAIT` (split by contributing bits, with mask); waits depending on remote bits → remote `NOTIFY_WAIT` (unpaired, fixed latency, section 6.6). The A6 standalone Wait instruction (Variable-value compare-and-spin, the checker's `TransformWaitInstr`): satisfied passes through with no node; unsatisfied = depends on the peer's remote register write (SyncWtX/TransMem notify) → at top level, resolved via stall handling into a remote `NOTIFY_WAIT` (fixed `remote_wait_delay`); inside a loop body, generate the node and continue. Jmp: A5 evaluates by `Xn[conditionXnId] != expectData` (the checker's `TransformJmpInstrA5` semantics); A6 supports 6 condition codes (==/!=/>/>=/</<=, ≥6 unconditional) + relative/absolute modes (jumpMode, target `Xn[relTarInstrXnId]`); the target is limited to the current instruction window, out-of-range warns and passes through; inside loop bodies it passes through; backward jumps are guarded by a step budget against infinite loops. Fence (A6 only): unsupported by the checker, warns and passes through (ordering is naturally guaranteed under the queue-serial model) | Notify_Wait |
| CTRL: ClearCKE | wait + clear bits | wait semantics; A6 clears the wait bits consumed this time per the checker's `ClearWaitMask` semantics (`clearMask != 0` is a checker-unsupported scenario: warn + leniently clear the target bits) | Notify_Wait |
| CTRL: Loop/LoopGroup | Loops | loopCnt comes from a register; **merged expansion** (section 6.5, falling back to full expansion on failure); an A6 Loop with `mode==1` is conditional expansion (executed only when `wishCKEBit == Xp.loopCtxId + 1024` hits; always takes the full-expansion path) | None (in-body instructions map per this table; under the merged path, data-task size × total iterations) |
| TRANS (movement) | LocMem↔LocMS/RmtMem/RmtMS (A5), local 4 codes + the unified TransMem dmaOpCode (A6) | Mapped by role (6.3.2) | `Memcpy`/`Ub_Write_Or_Read` |
| TRANS: Sync (cross-rank synchronization) | SyncCKE/GSA/Xn (A5), SyncXnWtx/SyncAtx (A6) | Remote set/notify → remote `NOTIFY_RECORD` (unpaired, section 6.6); value synchronization is a remote register write, no node built | Notify_Record (remote) |
| REDUCE | Add/Max/Min | Same as the SQE REDUCE approximation (section 5.7); CcuBuffer is a rank-local buffer, always a local on-chip-memory reduction | `Reduce_Inline` |

#### 6.3.2 TRANS Transfer-Role Determination (consistent with the checker's `ccu_loop_merge_v3.cc:73-144`)

By device affiliation of src/dst:

| src | dst | Role | hccl_sim Task |
|-----|-----|------|---------------|
| Local | Local | LOCAL_COPY | `Memcpy` (on-chip memory dynamic sharing) |
| Local | Remote | WRITE | `Ub_Write_Or_Read` (src_rank=local, dst_rank=peer, is_write=True) |
| Remote | Local | READ | `Ub_Write_Or_Read` (src_rank=peer, dst_rank=local, is_write=False) |

> Cross-die/cross-card reads and writes both map uniformly to `Ub_Write_Or_Read`, with the direction expressed by `is_write`/the trace `direction` field, and ports charged independently per write/read direction; the peer rank is resolved via the channel's reid → the eid→rank index (INVALID if unresolved). To preserve buffer information distinguishable in the microcode, transfer tasks produced by CCU conversion carry `src_buf_type`/`dst_buf_type` (mem/ms, determined by the instruction's source/destination operands); same-named tasks on the SQE/CLI paths lack this information and output the invalid value N/A.

> Cross-rank **data movements** (WRITE/READ roles) are kept — they are the main body of network bandwidth usage; only the cross-rank **synchronization edges** (post-wait, see sections 6.4/6.6) are ignored.

Key field sources:

- `size`: the length register (A5 reads `lengthXnId` directly / A6 goes through `xlId` and `GetXnId` — with bit15=1 the register number is offset by the loop's `xnIdOffset`) → looked up in the register model.
- Peer location: an A6 channel goes through a **register value** (the value of `Xn[GetXnId(xcId)]` is the channelId) → `channels[(dev,die,channelId)]` → `{dstDeviceId, dstDieId}`; an A5 channel is an instruction immediate field. For A5 CcuBuffer-class instructions, `msId / 0x8000` = rank and `msId % 0x8000` = the CcuBuffer offset (CcuBuffer page 4KB) — **addressing encoding only**: CcuBuffer is a rank-directly-accessible local buffer (the checker's `GenSliceFromMs` + `AddLocalBatchReduce` are always local for all msIds), and the high bits of msId are **not** a criterion for local/remote task typing; cross-rank data movement is expressed by Rmt*-role instructions (via channels). An A6 TransMem's `msIdMode==1` marks the CcuBuffer end (for a write, the source; for a read, the destination is the local CcuBuffer, `src/dst_buf_type=ms`).
- eid: the channel's leid/reid (hex strings); the local eid takes that mission's SQE `lcEid` first (added in v2), defaulting to approximating with a same-die channel's leid.
- An A6 `TransMem`'s `dmaOpCode` (implemented, the checker's `TransformTransMemInstr`): 3=write, 5=write-with-notify (the notify value is written to the remote Variable/Event; the target type is unresolvable single-rank → approximated as a remote record), 6=read, 0x1A=remote atomic counter (no data plane, approximated as a remote record), 0x19 (compressed write + atomic) and the rest unsupported (warn and skip the data plane; the setCKE local post still executes, keeping the synchronization skeleton); `udfEnable` (network reduction) is charged as an ordinary UB transfer (the section 5.7 approximation, not modeling the peer's reduction); `udfType != 0` warns and skips the data plane.

### 6.4 Execution Model: Registers + Event Accounting (register_model.py)

A Python simplification of the checker's `AllRankParamRecorder` (`ccu_all_rank_param_recorder_v3.h:27-110`):

```python
class CcuRegisterModel:
    xn:    dict[(dev, die, id)] -> int      # general registers (lengths/loop counters etc.)
    cke:   dict[(dev, die, ckeId)] -> int   # CKE bitmaps (set/clear)
    gsa:   dict[(dev, die, id)] -> int      # A5 GSA registers (A6 has no GSA; xn/cke only)
    seen_post: dict[key, list[PostRecord]]  # CKE post accounting (for pairing)

    key = (waitDeviceId, dieId, ckeId)
    PostRecord = {record_device_id, cke_mask, remaining_mask, task_id, is_local}
```

- LOAD/arithmetic instructions "execute" on this model (reading/writing registers); an uninitialized read → warn and treat as 0 (the checker errors out; this is lenient to accommodate incomplete data). A6 arithmetic instructions (Add/Sub/Mul/And/Or/Not/Xor/Shl/Shr/Popcnt) execute with 64-bit wraparound semantics (Mul takes the low 32 bits of the product, shift amounts truncate at 0x3F, arithmetic shifts interpret as signed); an out-of-range indirect-addressing target register number (>16383) in LoadX/StoreX warns and skips the write (the checker aborts).
- **In-loop register-number offsetting (A6)** (the checker's `GetXnId`/`UpdateXnId`): when bit15 of a register-number field in the payload is 1, within the expansion region (`curLoopIdx >= expandOffset`) the register number is offset by `xnIdOffset × curExpandCnt`; bit15=0 uses the raw number. Loop offsetting of Event/CcuBuffer ids follows the same rule across both generations (`UpdateId`).
- **Event pairing rules** (consistent with the checker's `GenWaitNode`, `ccu_task_transform_v3.cc:56-121`):
  ```
  post matches wait ⇔ post.waitDeviceId == wait.waitDeviceId
                   && post.dieId == wait.dieId
                   && post.ckeId == wait.ckeId
                   && (post.ckeMask & wait.ckeMask) != 0        # bits intersect
  After matching: one wait instruction aggregates into at most 1 local wait node (mask = the bit-or of
                 all contributing posts) + 1 remote wait node (bits set by the remote)
                 post.remaining_mask &= ~wait.ckeMask                  # a post's bits may be consumed by several waits
                 fully consumed → removed from seen_post
  Node dependencies: the aggregated wait node builds edges with all contributing posts — the first
                 contributing post goes through notify pairing (add_match, Event semantics), the rest
                 via extra edges (child=wait, parent=post, a purely temporal "wait for all parents" constraint)
  ```
- **Event accounting registers only this rank's posts** (single-rank graph construction): a cross-rank post generates a remote `Notify_Record` node (src=local, dst=INVALID → fixed remote latency) but is not registered in `seen_post` (the setting happens on the peer rank's Event); wait bits depending on remote setting generate remote `Notify_Wait` nodes (fixed latency, unpaired), see section 6.6.
- When bits are insufficient, that queue's pointer pauses (waiting for posts from this rank's other queues to unlock it) — the multi-queue joint advancement is the algorithm of section 6.6; when a queue has multiple dispatch contexts (multiple dispatches of the same mission, section 6.1), a later context must wait for the previous one to complete before advancing.
- Wrap-up check: leftover `seen_post` → warn and count in the diagnostics (the checker reports GRAPH_UNMATCHED; downgraded here).

### 6.5 Queue Model and Loop Handling

- **queue**: `CcuSqeParam` groups by the SQE's stream (the checker uses ccuParams[queueId]); one serial chain per queue. In the new task model `stream_id` is an **int**: SQE streams use the raw streamId; **CCU queue chains likewise belong to their SQE's original stream** — whatever stream a CCU-type SQE is on, the expanded skeleton tasks are on that stream (the `queue` is the original stream number; `alloc_stream("ccu_d{die}_q{queue}")` resolves back to the original stream number via `ccu_queue_origin_stream`, reusing the name to merge multiple missions on the same queue); only the virtual streams newly created by queue parallelization are allocated sequentially from the base `1<<20`; logical names are kept in `stream_labels` for dump/report display.
  Exception: when the same original stream is occupied by **another die**'s queue, the latter falls back to a synthetic stream allocated from the base and warns (chaining would serialize cross-die parallel execution); the stream's kind=ccu in `stream_meta` then. Within one queue, instructions are strictly ordered (checker semantics: `ccu_task_transform_v3.cc:189`, "a single queue advances strictly in instruction order; cross-queue coordination is expressed only through the generated wait/post edges").
- **Assembly-stage queue-parallelization splitting** (section 7.4.1): after interpretive execution completes, each CCU queue chain is further split into skeletons (waits / free-floating sets / remote synchronization nodes — a free-floating set is a record node not immediately following a data task) and asynchronous data-movement units: the skeleton stays on the queue's serial chain (= the SQE's original stream chain, spliced back in dispatch order where the placeholder was) expressing the temporal framework, while asynchronous units are re-attached to the virtual stream `ccu_d{die}_q{queue}#v{n}` (allocated sequentially from the base `1<<20`), reused across missions but not within one, and connected to the skeleton via fork extra edges — the serial chain constrains only the skeleton and the units' interiors, eliminating the distortion of "the entire queue serializing task by task".
- **loop expansion** (merge-first, aligned with the checker's `ccu_loop_merge_v3.cc`):
  - The iteration counts of `Loop`/`LoopGroup` instructions come from registers and are known at interpretive-execution time:
    - A5: LoopGroup parameters live in Variable (LoopNum[61:55]/RepeatNum[54:48]/NoRepeatNum[47:41]) and Xm (gsaOffset/CcuBufferOffset/ckeOffset); a Loop's iteration count is in the low 13 bits of Variable[xmId];
    - A6: LoopGroup parameters are carried instead by the **Variable/Xm/Xp triple** (the checker's `LoopGroupXnA6/XmA6/XpA6`) — Variable: `loopInsCnt:10 | expandOffset:9 | expandCnt:9`; Xm: `ckOffset:10 | msOffset:11 | gsaOffset:32`; Xp: `xnIdOffset:32` (the GetXnId offset, section 6.4); a Loop's iteration count is in the low 13 bits of `Variable[GetXnId(xmId)]`, its Address stride in the low 32 bits of `Variable[xnId]`, and its context id in the low 9 bits of `Variable[xpId]`; `mode==1` is a **conditional Loop** — expanded only when the instruction's `wishCKEBit == loopCtxId + 1024` (`A6_LOOP_BOARD_ENTRY`), otherwise this expansion is skipped (the checker's `ProcessLoopIns`), and a conditional Loop always takes the full-expansion path (the checker's `CollectLoopExpandA6` rejects merging).
    Each Loop inside a LoopGroup first tries the **merged path** (the checker's `TryProcessMergedLoopA5/A6` → the `LoopIterationMerge` / `LoopExpandMerge` semantics), falling back to full per-iteration expansion when validation fails.
  - **Merge pre-checks** (any failure → WARN and fall back; same semantics as the checker's "Skip merged-loop optimization"):
    1. The loop body contains only mergeable instructions:
       - A5: simple TRANS / SYNC TRANS (SyncCKE/GSA/Xn) / REDUCE / ClearCKE (the `CollectLoopCkeOpsA5` rules; SetCKE, LOAD, LOOP, JMP, TransMem with `setRmtCKEMask != 0`, and ClearCKE with `clearMask != 0` are all rejected);
       - A6 (the `CollectLoopCkeOpsA6` + `Collect*LoopInstrA6` rules): local TRANS 4 codes / TransMem (`udfType==0` and `dmaOpCode ∈ {3,6}` — 5, write-with-notify, triggers a remote post per iteration and is rejected; the channel must be resolvable, `IsExistRemoteDieInfo`) / REDUCE (a TransMem with `udfEnable` — network reduction — likewise folds into a trans slot) / ClearCKE (`clearMask==0`); SetCKBit, LOAD, LOOP, JMP, and Wait are all rejected;
    2. The wait/set masks are **balanced** within the loop body (`ConsumeProducedMask`/`ProduceMask`: each wait's bits must be produced by an earlier set, and at the end of the sequence all produced bits are consumed);
     3. No cross-expansion Event/CcuBuffer resource conflicts (`CheckResourceConflict`: Event/CcuBuffer numbers offset by ckOffset/msOffset across expansions must not be reused; the A6 CcuBuffer conflict check covers the local-movement/TransMem `msIdMode` CcuBuffer end and the reduction msId list);
     4. Movement/reduction lengths > 0 (`ValidateLoopLen`) and expansions × iterations > 0;
     5. **A6 addition**: wait Event IDs inside the loop body must not be reused (`CheckA6LoopWaitCkeIdUnique`, a hardware constraint; the checker errors out, here downgraded to falling back to full expansion); each expansion's iteration counts/lengths/channel values must be consistent (the checker's per-expansion `loopCnt` equality + a performance-side approximation of `InstrMerge`/`MemMerge` mergeability — register numbers may point to different registers after the xnIdOffset offset).
  - **Merged emission** (the `EmitMergedLoopInstrsV3` semantics): the loop body is expanded once as the sample (curExpandCnt=0) and executed **once**, per slot: wait → data task → set → clear the wait bits; the data-task size = single length × (expansions × iterations) (a temporal-equivalent fold, consistent with the checker's AddBatchTransMem/AddBatchReduce batch tasks); the other expansions' Event register bitmaps are replayed with or/clear idempotence, guaranteeing that the register state after the loop matches full expansion (only the PostRecord task accounting is not redundantly established). All tasks within the emission window (data tasks and the folded notify tasks) carry `loop_cnt` (the post-expansion loop count = N+1 after expanding N times) and `loop_iter_cnt` (a single loop's own iteration count), with total iterations = `loop_cnt` × `loop_iter_cnt`, preserving pre-merge loop detail for later simulation; straight-line instructions, the full-expansion fallback, and the SQE/CLI paths have both fields as 0 (invalid; the trace uniformly outputs N/A).
  - **Quantified effect** (the measured REDUCE_SCATTER db, 128 expansions × 50 iterations × 13 instructions): task count 192,005 → 66 (10 data tasks, several local post/waits, 35 remote synchronization nodes — 21 remote posts + 14 remote waits, section 6.6); graph construction + simulation end to end ~55 s → ~6 ms; makespan 70,113.650 us → 2,753.711 us (this section's merging eliminates 128K task-level notify overheads and 64K small movements' per-task latencies; the final value including queue parallelization and the remote synchronization nodes is in section 7.4.1).
  - A6 LoopGroup configuration validation (`loopInsCnt≤512`, `expandCnt≤511`, `expandOffset≤511` and `expandOffset≤loopInsCnt`, the checker's `TransformLoopGroupInstr`) — on failure, warn and skip the whole LoopGroup (defensive against runaway expansion from anomalous register values); the "waitCKE inside a loop must not reuse Event IDs" check is merge pre-check #5 above (`ccu_task_transform_instruct_a6_v3.cc:1126-1146`).

### 6.5.1 Restoring Pipelined Concurrency in Merged Loops (loop tagging + characteristic-chain resolution)

**The problem — fold-induced pseudo-serialization (the merge is not temporally equivalent for the notify structure)**: the section 6.5 merge is a temporally equivalent fold for **data tasks** (size × total iterations; the total time is unchanged under bandwidth-bound conditions), but not for the Event wait/set handshakes inside the loop body. In real microcode execution, a LoopGroup's N expansions are issued concurrently, and within each expansion the M inner iterations advance in a pipeline (typically ~4KB per iteration); the loop body's `TransMemToMs → setCKE → waitCKE → TransLocMsToRmtMem / TransLocMsToLocMem` is a **per-iteration fine-grained handshake**: iteration k+1's on-chip-memory→CcuBuffer prefetch (memcpy engine) overlaps with iteration k's network write + local copy-out (channel / memcpy engine), with a steady-state throughput ≈ max(per-phase totals). After the merged fold, the per-iteration handshake degenerates into a **single pair** of wait/record nodes, and the semantics become a **full barrier** of "all the front segment's data (× N × M iterations) done → only then may the back segment start" — pipelined concurrency is folded into serialization.

Taking the first loop template of `hccl_vm_install/data/hccl_vm_data.db` as an example (microcode 0–10: `TransMemToLocMs(4KB, set 0:1) → waitCKE(0:1) → 7× TransLocMsToRmtMem(4KB each, set 0:1..0x40) → TransLocMsToLocMem(4KB, set 0x80) → waitCKE(0:ff)`; LoopGroup 128 expansions × 256 inner iterations = 32768 × 4KB = 128MB/task):

```
Current graph (after the 7.4.1 parallelization;  AA = representative of the LoopGroup's
                             preceding tasks, i.e. the last node before the loop's
                             emission window in the queue skeleton):
  AA -> memcpy(mem->ms) -> record(0:1)                     ← prefetch unit (128MB, 95.95us)
  record(0:1) →[paired]→ wait(0:1) → 7× ub_write + memcpy(ms->mem)
                                    ↑ fully serial: the back segment's 8 units fork from wait(0:1),
                                      waiting via the pairing edge for the whole 128MB prefetch
  several { record(0:xx) / record(0x80) -> wait(0:ff) }       ← end-of-loop barrier (kept)
```

- Real execution: steady state ≈ max(prefetch 95.95, 7-port write 2526.48) us;
- Current graph: serial 95.95 + 2526.48 us.
- **Quantified** (the sample db ALLGATHER, measured before and after this fix): makespan **2657.52 → 2561.54 us**. The 95.95 us serial prefetch phase is eliminated; after the prefetch and local copy-out run concurrently they take 191.79 us each through on-chip memory dynamic sharing (the correct expression of pipeline steady state, section 7.5), and the 7-port network write of 2526.48 us becomes the only critical path. Error bound: when the two phases belong to different engines (on-chip-memory prefetch vs. network write) and have comparable durations, the loop-body time is overestimated by nearly **2×** (serial t1+t2 vs. steady state max(t1,t2)); same-engine phases (e.g. a purely on-chip-memory prefetch + copy-out) have their serialization error absorbed by on-chip memory dynamic sharing (the total is unchanged); the error accumulates linearly with the number of merged loops.

**Correctness premise — merge-validation invariants**: merge pre-check #2 of section 6.5 (wait/set masks balanced in-body) guarantees that within a merged loop body **all wait bits are produced by earlier in-body sets and are exhausted at the end** — i.e. all Event dependencies inside the merged emission window are intra-loop, per-iteration pipeline handshakes, with no real cross-loop data dependencies (otherwise validation fails and it falls back to full expansion). Therefore resolving away "the in-body intermediate waits and the sets they consume" does not break the loop's synchronization with the outside: the **end-of-loop wait** (the last wait in the emission window, with no same-loop data task after it) and the **mission completion set** (skeleton tail + all unit tails, section 7.4.1) continue to carry the queue-level serial semantics of post-loop instructions / SQE successors / the next mission on the same queue.

#### The scheme (loop tagging + characteristic-chain recognition + delete-and-rejoin, iterate to convergence)

1. **Loop tagging**: `_MissionContext` maintains the current emission window's `_loop_tag`, named `loopgroup_{i}_loop_{j}` (i = the LoopGroup instruction's execution ordinal within the dispatch context, 0-based; j = the in-group cur_loop_idx, 0-based; nested LoopGroups inside a loop body each get tagged per emission window, forming no hierarchy). Set inside the `_emit_merged_loop` window and inherited by default by `add_task` into the new field `Task.loop_tag` (same pattern as `loop_cnt`). **Only the merged path tags**; the full-expansion fallback / SQE / CLI / straight-line instructions have the empty string (the trace outputs N/A). The tag serves both scoping the resolution (no cross-loop / cross-mission mis-deletion) and trace/dump provenance.
2. **Characteristic-chain recognition** (recorded at emission + determined before assembly, avoiding reverse lookup of the graph result): when a `_gen_waits` pairing succeeds, (wait_task_id → all contributing post task_ids) is recorded into `ctx.wait_posts` (the aggregated wait's match + extra, all contributors, section 6.4). At assembly (inside `expand_ccu_graph`'s assembly loop, **before** the skeleton/unit split), scan the ctx.nodes sequence; a characteristic chain hits only when all hold:
   - W is a locally paired `Notify_Wait` with `loop_tag == T` (no remote waits exist inside a merged window — check #2 guarantees all in-body wait bits are locally produced);
   - all of W's contributing posts R* are `Notify_Record`s with `loop_tag == T`, and each **immediately follows a same-tag data task** M\* in ctx.nodes (a unit-tail record, i.e. the folded producer task, such as the memcpy folded from TransMemToMs; data tasks ⊆ `_QUEUE_DATA_TYPES`, not limited to Ub_Write_Or_Read — Memcpy/Reduce_Inline exhibit the same pseudo-serialization);
   - **a same-tag data task exists after W** (in ctx.nodes order) (the mid-body determination; an end-of-loop wait has no same-loop data task after it and is naturally exempt; a later loop's data tasks have different tags and are likewise not misjudged);
   - no R* immediately follows a non-data node (a free-floating set / a local set in a sync slot **does not hit** — it waits on a real dependency such as remote synchronization, and must not be resolved away).
3. **Deletion and rejoining** (pruning ctx.nodes, not graph surgery after assembly):
   - **W is always deleted**: removed from ctx.nodes and the dep task table, its pairing edge (`remove_match`) and aggregated extra edges (`extra_edges[W]`) revoked — this is the essential barrier-breaking operation;
   - **R\* depends on its consumers**: an R not appearing in any other wait's `wait_posts` values → deleted along with it (the sample db's set24 is consumed only by wt25, so deleted directly); otherwise **keep R and delete only W** (its retained edges are unaffected, and the end-of-loop wait waits as usual — a temporally equivalent, semantically lossless conservative branch; taken when a post's bits are partially consumed by multiple waits);
   - **the rejoining of successor units is automatic**: after pruning, the assembly logic rescans ctx.nodes; a data unit originally forked from W automatically forks from W's preceding skeleton node (i.e. the LoopGroup's preceding task AA); if W was the skeleton head (no preceding skeleton), the unit becomes an entry unit, its entry dependency expressed by the SQE attachment edge (section 7.4.1). **No edge-rejoining graph surgery of any kind** — fork parents / skeleton chains / completion sets are naturally generated by the existing assembly rules from the pruned sequence.
   - Register / Event accounting is **untouched**: the pairing consumption already happened at emission, and pruning is purely a graph-structure operation; the wait matching of post-loop instructions uses the accounting result as before (the deleted post's bits were already consumed by W, leaving no waiting party).
4. **Iteration and statistics**: repeat 2–3 until no new matches (handling multi-level chains in the body, e.g. prefetch→wait→middle segment→wait→tail: after deleting the first layer, the next layer becomes the new chain head); `CcuBuildStats` gains `pipeline_chains_broken`, presented as `pb=N` in the summary line.

The fixed sample task graph (compare with the start of this section; the deleted nodes are record(0:1)/wait(0:1), and the original gating of "wait(0:1) → ub_write" is taken over by AA, temporally equivalent):

```
AA -> wait(0:ff)                                        ← end-of-loop barrier (skeleton)
AA -> memcpy(mem->ms)                                   ← prefetch unit (record deleted)
AA -> several { ub_write_or_read -> record(0:xx) }       ← 7-way writes, concurrent with the prefetch
AA -> memcpy(ms->mem) -> record(0x80)                   ← copy-out unit, concurrent with the prefetch
several { record(0:xx) / record(0x80) -> wait(0:ff) }    ← end-of-loop waits for all data to finish
```

#### Implementation details (code locations)

- `simulator/task_model.py`: `Task` gains a `loop_tag` slot (default empty string); `to_trace_args` outputs `loop_tag` (empty string → `N/A`, same treatment as `loop_cnt`);
- `ccu_graph_builder.py`:
  - `_MissionContext.__init__`: `_loop_tag = ""`, `_lg_seq = 0`, `wait_posts = {}`;
  - `_exec_loop_group`: on entry, record `lg_tag = f"loopgroup_{self._lg_seq}_loop_{cur_loop_idx}"` (passed through to `_emit_merged_loop`); after the LoopGroup is processed, `self._lg_seq += 1`;
  - `_emit_merged_loop`: inside the window set `self._loop_tag = lg_tag` (reset in `finally`, same pattern as `_loop_cnt`);
  - `_gen_waits`: after a successful pairing, `self.wait_posts[wait_task.task_id] = [p.task_id for p in posts]`;
  - `expand_ccu_graph` calls `_break_pipeline_chains(ctx, dep)` at the start of the assembly loop (returning the number of deleted chains, accumulated into `stats.pipeline_chains_broken`);
- `graph_dumper.py` / `simulator/report.py`: dump `nodes[]` and trace args gain `loop_tag`; DOT/HTML legends updated in sync (optional, presented alongside loop_cnt).

Trace presentation (`export_trace`, display layer only, no simulation impact): a task on a virtual secondary stream carrying a `loop_tag` has its display row re-hung on this stream's loop-tag row (the row name is the tag, e.g. `loopgroup_0_loop_0`), indicating it derives from an in-loop instruction; the other tasks of the same secondary stream keep their original display rows — so a mixed secondary stream reused across missions splits into original row + tag row. Display rows are partitioned by `(stream_id, loop_tag)`; tasks of different virtual streams never share a row (preserving the inter-secondary-stream task partition); main-stream tasks (including the end-of-loop wait) always keep their original rows; a task's `args.stream_id` keeps the real stream number.

```
_break_pipeline_chains(ctx, dep):
    broken = 0; changed = True
    while changed:
        changed = False
        for W in [n for n in ctx.nodes if type == Notify_Wait and n.loop_tag]:
            posts = ctx.wait_posts.get(W.task_id);  T = W.loop_tag
            if not posts:                              continue   # unpaired / remote
            if any R ∈ posts: R.loop_tag != T:        continue   # cross-loop source
            if any R ∈ posts: R's preceding ctx.nodes node is not a same-tag data task: continue
                                                                # free-floating set/sync
            if no same-tag data task after W:          continue   # end-of-loop barrier
            for R in posts:                                        # --- hit ---
                if R ∈ some other wait's wait_posts values: continue  # has a retaining consumer
                dep delete R; ctx.nodes remove R                    # the unit tail is taken over by M
            dep.remove_match(W); pop W from dep.extra_edges
            dep delete W; ctx.nodes remove W
            broken += 1; changed = True; break                     # rescan
    return broken
```

Acyclicity guarantee: the pruning only deletes nodes and edges, never adds them, and the deleted W/R are nodes within the emission window; fork/join edges are recomputed by the assembly stage from the pruned sequence (the acyclicity argument of section 7.4.1 continues to hold); the `_drop_cyclic_matches` backstop (section 5.4) and the simulator's runtime deadlock detection are unchanged.

#### Scheme Assessment (pros and cons) and Alternatives

**Advantages**:

1. It does not touch the section 6.5 merge semantics or the checker-alignment logic — an after-the-fact resolution, with isolated risk;
2. Pruning ctx.nodes before assembly (rather than graph surgery on the assembled result): fork parents / skeleton chains / completion sets are naturally generated by the existing assembly rules, avoiding the correctness burden of "rejoining edges after deleting nodes" (post-assembly surgery requires manually rejoining fork edges, skeleton chains, and completion sets — error-prone);
3. The wait→posts pairing is recorded at emission, so recognition does not depend on the dependency shape of the graph result — insensitive to the evolution of the 7.4.1 assembly rules (fork-parent selection, unit-split adjustments);
4. Loop tags scope the resolution (same loop, same mission), eliminating cross-loop / cross-mission mis-deletion; the tags also feed trace/dump provenance;
5. Deleting nodes rather than only the pairing edge: avoids keeping a semantically dangling unpaired local wait (although it would in practice take `local_wait_delay` = 30ns with no temporal difference, the trace accounting stays clean).

**Disadvantages / risks**:

1. The characteristic chain is a structural heuristic; its recognition conditions are coupled to the emission/assembly logic and must be maintained as they evolve (the coupling surface is already compressed to the ctx.nodes sequence alone by "record at emission + prune before assembly");
2. The `Task` model gains a field, and trace/dump/JSON presentation must follow (the conventions of chapter 11);
3. "Fully concurrent + bandwidth-manager arbitration" is a pipeline **steady-state** approximation: it ignores pipeline fill/drain latency (single iterations are ~4KB, sub-microsecond, negligible) and the **rate** overhead of the per-iteration handshake (if the Event engine's throughput is the bottleneck, a dedicated rate model is needed; the current fold/deletion both charge a single occurrence, consistent with the pre-fix treatment, registered as section 10.3 #21);
4. The full-expansion fallback path (`mf > 0`) does not go through this resolution — its per-iteration wait/records are real 4KB-granularity handshakes, but inter-iteration overlap is likewise serialized by the queue chain; that path has a large node count and is not triggered by the current samples — a known leftover (section 10.3 #21).

**Alternative comparison**:

| Alternative | Idea | Pros | Cons | Conclusion |
|------|------|------|------|------|
| B. Decide at emission (no tags / no recognition) | `_emit_merged_loop` directly determines mid-body waits from the slot structure (data slots still follow) and skips emitting their wait/pairing | Simplest to implement, no Task field additions; the decision information (slot order) is at hand, no heuristics | Loses the handshake nodes and loop provenance in the trace; skipping emission changes register pairing accounting (the end-of-loop wait absorbs the prefetch sets — temporally harmless but diverging further from checker behavior); free-floating set / sync scenarios need extra exclusions | A feasible simplified variant; an option if trace presentation is not needed |
| C. Segmented pipeline modeling | Data tasks folded into K segments (8~16), with wait/record kept between segments, explicitly modeling fill/drain | Captures pipeline fill effects, more refined | Node count × K with no physical basis for K; in steady state it differs from full concurrency only by one head-and-tail segment | Over-engineering, not adopted |
| D. Simulator soft dependency edges | A new edge type "pipeline edge" (child starts after the parent completes X%) | Graph structure unchanged | Complicates simulator semantics, no physical basis for X; and the serial-chain structure (units forking from the wait) still needs graph-layer changes | Rejected |

Conclusion: adopt the original scheme (tagging + characteristic chain + deletion), with the implementation locations and safety conditions of steps 2/3 above reinforced (record at emission + prune before assembly + mid-body determination + the consumer-conservative branch).

**Implementation status (landed)**: the `Task.loop_tag` field (task_model / trace args / dump `nodes[]` / the input_builder round-trip) + `DependencyGraph.remove_task()` (also cleaning extra edges and notify pairings) + `_break_pipeline_chains()` (called at the start of the assembly loop, counting `pipeline_chains_broken`, presented as `pb=N` in the summary) + the trace's loop secondary-stream renaming (see above in `export_trace`). Verification: the sample ALLGATHER db cross-engine scenario makespan 2657.521 → 2561.541 us (56 → 54 tasks, pb=1; all 9 units' forks rejoined to the preceding skeleton node rwt22, matching the hand prototype item by item); archived-library regression — the same-engine-phase scenario (mv→mv, all on-chip memory) has an unchanged makespan (the zero-error scenario, as theoretically expected), and the SQE-only library is unaffected with pb=0. `loop_tag` is retained as a persistent task attribute for later performance simulation (e.g. per-loop bandwidth/rate modeling, section 10.3 #21).

### 6.6 The Graph Construction Algorithm (pseudocode)

```
expand_ccu(device_id, die_id, sqe_params, instr_space, dep_graph, reg_model):
    SQEs merged into dispatch contexts by contiguous segments (section 6.1: non-contiguous = a new dispatch, independent window)
    contexts of the same queue serial by dispatch order; each queue's first context enters the active set
    while the active set is non-empty:
        progress = False
        for q in the active set's each queue's current context:        # cross-queue round-robin
            while ptr[q] has not reached the window end:
                instr = decode(instr_space[ptr[q]])
                if instr is WAIT and reg_model.cke bits are insufficient:
                    break                              # this queue pauses; another queue's turn
                nodes = transform(instr, reg_model)   # the mapping of 6.3; LOAD only changes registers
                for node in nodes: attach to queue q's chain tail
                if instr is SET_CKE: reg_model.seen_post register
                if instr is WAIT:     pair with seen_post → aggregated wait node (section 6.4)
                if instr is LOOP:     merged path (section 6.5 checks) or interpret the body repeatedly per iteration
                ptr[q] += 1; progress = True
            if ptr[q] at window end: the current context completes; the same queue's next context enters the active set
        if not progress:
            # Stalled = a wait exists that depends on remote CKEs (cross-rank, invisible in a single-rank graph)
            For the stalled queue: generate a remote Notify_Wait node (notify_id+mask, fixed latency),
                then replay the rest of that instruction (local sets / data movement), and continue advancing
    SQE stream attachment (section 7.4.1): the placeholder is removed from the SQE stream (no placeholder nodes
        introduced into the task graph);
        entry edges (SQE predecessor → queue skeleton head) / exit edges (mission completion set → SQE successor)
        expressed via extra edges
    Assembly splitting (section 7.4.1): each mission's queue sequence → skeleton (kept on the queue chain)
        + asynchronous units (hung on #v virtual streams, stream_id repointed to the virtual stream);
        fork (preceding skeleton → unit head) / completion-set joining (skeleton tail + all unit tails →
        SQE successor / the next same-queue mission's entry) connected via extra edges
```

- **Cross-rank post-waits build no edges but keep the synchronization task nodes** (single-rank graph construction, the main difference from the checker): the checker's `GenerateRawCcuGraphsV3` (`ccu_task_transform_v3.cc:1275-1406`) lets multiple ranks' CCU graphs advance alternately, unlocking each other's cross-rank posts; this plugin has only single-rank instruction data:
    - Instructions posting to remote Events / remote register notifications → generate remote `Notify_Record` nodes (src=local, dst=INVALID → fixed `remote_record_delay`, not registered in local Event accounting, not participating in pairing):
      - A5: SyncCKE's `rmtCKEId/locCKEMask`, SyncGSA/SyncXn's `setRmtCKEId/setRmtCKEMask`, TransLocMSToRmtMS's `setRmtCKE` (consistent with the checker's `AddPost` trigger conditions);
      - A6: TransMem `dmaOpCode=5`'s post-write notify and `0x1A` remote atomic counter, SyncXnWtx's `notifyValid=1` notify, SyncAtx's atomic synchronization — the remote target type (Variable/Event) is resolved by the peer's address mapping (the checker's `GetXnAndTypeIdByAddr`), unavailable single-rank, so all are approximated as remote records (the mask takes the notification value's low 16 bits for trace display only).
      The value synchronization of SyncGSA/SyncXn (A5) and SyncXnWtx's main write (A6) is only a remote register write (the checker builds nodes/writes state on the peer's graph); no separate task is generated locally.
    - A wait whose bits cannot be satisfied by this rank's posts (found by stall detection) → that wait depends on the remote → generate a remote `Notify_Wait` node (fixed `remote_wait_delay`, unpaired), and replay the rest of the instruction; unsatisfied waits inside loop bodies likewise generate remote wait nodes and continue. On partial satisfaction: the satisfied bits pair normally with local posts (aggregated into 1 local wait node, section 6.4), and the unsatisfied bits generate one remote wait node. An unsatisfied A6 standalone Wait instruction (Variable-value comparison) uses the same mechanism: top-level stall → stall resolution generates a remote `Notify_Wait` (task id labeled `xwt`) and passes through.
    - The task graph conjures no nodes out of thin air: all nodes come from the raw db data or microcode-instruction conversion (attachment dependencies are expressed via extra edges, see section 7.4.1).
- In-rank post-waits pair normally: multiple queues of the same device, and Events of multiple dies, are all within the local graph, with edges built per the section 6.4 rules.

### 6.7 Simplification Comparison with the Checker's CCU Graph Construction

**Rank/eid/direction semantics of CCU tasks**:

- **Channel-class network tasks** (write/read): the local rank takes opDetails.rankId; the peer rank is looked up in the eid→rank index (section 4.8) via the channel peer's eid (reid), filling INVALID + a `rank_unresolved` count when not found. Equivalent to the checker's `GetRemoteRankByChannel` (`g_allRankChannelInfo`: channelId → peer), but with RankEidMap's communication-domain rank replacing the checker's physical dstDeviceId.
- **Reduction tasks** (REDUCE microcode): CcuBuffer is a rank-local buffer (the checker is always `GenSliceFromMs` + `AddLocalBatchReduce` for all msIds), so the reduction is always a local on-chip-memory operation, with src/dst both the local rank; the cross-rank data was already charged in the preceding Rmt*-role movement, and the reduction does not double-charge the network.
- **Local tasks** (local movements Memcpy, local reductions Reduce_Inline): src/dst both the local rank.
- **is_write**: UB tasks produced by CCU carry it explicitly (write=True / read=False), not relying on the simulator's rank heuristic.
- **Local rank self-check**: if the rank resolved from the channel leid ↔ the index disagrees with opDetails.rankId, opDetails wins with a warning (protection against eid numbering misalignment, e.g. an offset between deviceId and rankId).

| Checker step | light_performance | Rationale |
|--------------|-------------------|------|
| Two stages (raw graph construction → queue parallelization → reattachment) | Single-stage interpretive execution + assembly-stage queue-parallelization splitting (section 7.4.1: a simplified port of `ApplyCcuQueueParallelizationV3` — skeleton/unit splitting + fork/join and attachment extra edges + the `#v` virtual streams) | Verification-free, no need to keep a reworkable raw intermediate form; parallelization is done once at the assembly stage (reuse granularity and other differences are in section 7.4.1) |
| Loop merging (BatchTransMem/BatchReduce, resource conflict checks, producedMasks balancing) | **Implemented identically** (section 6.5: pre-checks + folded emission + fallback to full expansion; memory-slice merging is not needed — the simulation cares only about data volume and timing) | Aligns with the checker's semantics to eliminate node inflation |
| SQE merging into TaskCcuGraph (`IsContiguousCcuSqe` contiguous-only merging + `CcuMissionKey` latest-node append) | **Implemented identically** (section 6.1: contiguous-segment dispatch contexts, each replaying its window independently + consuming args in order; registers/Events shared across contexts; same-queue contexts serial by dispatch order) | Aligns with the checker's multiple-dispatch (window wrap-and-resend) semantics; merging into a single context once lost the second dispatch's data movements (fixed as section 10.3 #20) |
| GetRemoteRankByChannel (channelId → dstDeviceId/dstDieId, mapped to rank via the Communicator table) | The peer eid (reid) → RankEidMap/ranktable index → communication-domain rank (sections 4.8/6.7) | In estimate mode the Communicator table has only this rank's row; the ccuChannels.rankId field holds endpoint deviceIds and is unusable |
| AllRankParamRecorder's full address-space mapping (Variable/Event/PFE/CHANNEL/JETTY/MISSION/CcuBuffer …) + on-chip memory data contents + remote address→register reverse lookup (`GetXnAndTypeIdByAddr`) | Only xn/cke/gsa/channels kept; the A6 Load/Store on-chip-memory data plane and remote-target reverse lookup are not modeled (section 6.4, the `_MissionContextA6` deviation list) | The simulation needs only lengths and peers; data contents / remote register numbers do not affect timing |
| Checker abort-on-error scenarios (unsupported dmaOpCode/dstType, clearType!=1, clearMask!=0, illegal LoopGroup configuration, out-of-range LoadX/StoreX indirect numbers, etc.) | Downgraded to warn + skip the data plane (the synchronization semantics still execute) or skip the instruction | A performance tool tolerates incomplete/anomalous data while keeping the queue skeleton intact |
| CcuTraceInfo provenance, ccu_convert_config.json generation | Removed | Exclusive to the verification/rewrite tools |
| CheckAllPostMatch errors | Downgraded to warn + diagnostics | Adapting to single-rank data |
| Cross-rank posts unlocking others' waits (multi-rank joint advancement) | **No cross-rank edges**: cross-rank post/waits generate remote synchronization nodes (fixed latency), with remote readiness approximated by a fixed latency | Single-rank graph construction (the core difference) |

### 6.8 Overview of the A5 and A6 Instruction-Set Differences

| Dimension | A5 (V1/Ascend950) | A6 (V2/Ascend960) |
|------|--------------------|--------------------|
| LOAD class | 7 instructions, incl. the Address family | 18: unified X registers + LoadX/StoreX/ClearX/Nop + arithmetic (Add/Sub/Mul/And/Or/Not/Xor/Shl/Shr/Popcnt) |
| CTRL class | 5: Loop/LoopGroup/SetCKE/ClearCKE/Jmp | 7: + SetCKBit/Wait/Fence |
| TRANS class | 12: all Mem↔CcuBuffer combinations + SyncCKE/GSA/Xn | 7: 4 local kinds + the unified TransMem (distinguished by dmaOpCode) + SyncWtX/SyncAtX |
| REDUCE class | Add/Max/Min (msId-list addressing, ≤8 CcuBuffers) | ReduceAdd/Max/Min (same structure, no embedded waitCKE) |
| Loop registers | v1.loop{xnId, startInstrId, endInstrId}, loopCnt in Variable | v2.loop{xpId (context), xnId, xmId (iteration count), mode}, mode==1 conditional expansion (section 6.5) |
| LoopGroup parameters | Variable: LoopNum[61:55]/RepeatNum[54:48]/NoRepeatNum[47:41]; Xm: gsaOffset/CcuBufferOffset/ckeOffset | Variable: loopInsCnt:10/expandOffset:9/expandCnt:9; Xm: ckOffset:10/msOffset:11/gsaOffset:32; Xp: xnIdOffset:32 |
| Register-number addressing | Payload fields used directly | `GetXnId`: with bit15=1, offset by the loop's xnIdOffset (section 6.4) |
| Embedded synchronization fields | TRANS/REDUCE generally carry waitCKE + setCKE + clearType | Local TRANS/REDUCE carry only setCKE (waits are borne by the standalone SetCKBit/ClearCKE/Wait instructions) |
| Channel/length sourcing | Channels are instruction immediate fields | Channels/lengths are both Variable register values (`Xn[xcId]`/`Xn[xlId]`) |

Both generations' instruction sets have landed in graph construction (the A6 interpreter `_MissionContextA6` reuses A5's task-emission/Event-pairing/advancement/merged-emission infrastructure, overriding only instruction decoding and loop organization); the master table of A6 instructions → task types is in section 11.3.3, and the established deviation list from the checker is in the `_MissionContextA6` class docstring and the comparison table of section 6.7.

---

## 7. Performance Simulation Module (Sub-requirement 4, absorbed against the HCCLSIM baseline)

> This chapter is the design description of the `simulator/` subpackage (migrated from `docs/light_performance/HCCLSIM/hccl_sim/`), with the interfaces baselined on HCCLSIM. Differences from the old version and leftovers are in chapter 10.

### 7.1 Overview

```python
sim = HcclSimulator(config, dep_graph, topo_resolver)
result = sim.run(trace_filepath=None, max_trace_events=0)   # → dict
```

The simulator takes three parameters:

| Parameter | Type | Content | Built by |
|------|------|------|--------|
| `config` | `SimConfig` | Latency, bandwidth, utilization configuration | The caller |
| `dep_graph` | `DependencyGraph` | Task nodes + dependencies | `graph_builder` (db path) / `input_builder` (JSON path) |
| `topo_resolver` | `TopoResolver` | eid → physical port resolution (ranktable.json) | The caller |

`run()` returns a result dict (no longer a bare makespan):

```python
{
    "makespan": float,        # end-to-end time (seconds)
    "makespan_us": float,     # (microseconds)
    "trace_file": str|None,   # trace output path
    "trace_events": int,      # number of trace events
    "sim_time_s": float,      # software runtime (seconds)
    "tasks": list[Task],      # all tasks (with start/end_time)
    "tasks_by_stream": dict,  # int stream id → [Task] (chain order)
    "ports": dict,            # tuple(ports) → NetworkPort
}
```

The simulator takes no task-sequence list and infers no dependencies — everything comes from `dep_graph`.

### 7.2 Parameter 1: `config: SimConfig`

**Unit conventions**: internally, latency = seconds and bandwidth = B/s; **JSON configuration units are latency = us and bandwidth = GBps** (`from_dict`/`to_dict` convert automatically). Ports are identified by `"die_id/port_number"` strings (e.g. `"1/0"`), consistent with ranktable.json.

**The single authority for simulation parameters**: the device yaml's `bandwidth` section (`asset/cluster_model/config/device/*.yaml`; installation tree `<installRoot>/config/device`) — the former in-plugin-directory `sim_config.json` (notify latencies + hbm/d2h/port bandwidth tables) and `bw_profile.json` (utilization calibration) have been fully converged into the device yaml and **deleted** (design document `ccu_memory_model_refactor_design.md` T11/O7 phase 2). Loading and matching are in `device_spec.py` (PyYAML; matches the yaml `name` by **case-insensitive longest prefix** against `Device.soc_version`, the same rule as the C++ `DeviceSpecRegistry`).

#### Field Definitions

| Field | Type | Default | Description |
|------|------|--------|------|
| `local_record_delay` | float | `30e-9` | Fixed cost of a local record; injected from device yaml `bandwidth.notify_latency_us.local_record` (unit us) |
| `remote_record_delay` | float | `1e-6` | Fixed cost of a remote record; injected from device yaml `notify_latency_us.remote_record` |
| `local_wait_delay` | float | `30e-9` | Fixed cost of a local wait; injected from device yaml `notify_latency_us.local_wait` |
| `remote_wait_delay` | float | `1e-6` | Fixed cost of a remote / unmatched local wait; injected from device yaml `notify_latency_us.remote_wait` |
| `port_bandwidth` | dict | `{}` | `"die/port"` → bandwidth (B/s). In derived mode, generated per device by `with_device_ports()` from the device yaml rate table × the db port roles (covering only ports with role records; the remaining ports are derived by `get_port_bandwidth()` from the rate table by `port_type`); one eid may map to multiple ports, with the total bandwidth summed |
| `port_gbps` | dict? | `None` | The device yaml `bandwidth.port_gbps` rate constant table `{linktype: {port_type: GBps}}` (injected by `apply_bandwidth_spec`); None means not injected (legacy JSON static tables / explicit per-port configuration), in which case a query for a port outside the table raises a **fail-fast error** (no static default-bandwidth fallback; the device spec is mandatory) |
| `soc_version` | str | `"Ascend950"` | Chip version; authoritative source is the db's `Device.soc_version` (the cluster configuration's `soc_version` field persisted via servers_info.json). Matched against the device yaml by longest prefix (`device_spec.match_device_spec`); zero hits error out |
| `port_type` | str | `"x4"` | Port type (`x2`/`x4`); authoritative source is the db's `Server.port_type` (the server/pod topology configuration's `port_type` field persisted via servers_info.json). Serves as the rate-table width key `port_gbps[linktype][port_type]`; ascend950 has only x4 ports, and a missing `x2` combination errors out |
| `hbm_bandwidth` | float | `4e12` | On-chip memory bandwidth, used for Reduce_Inline/Memcpy; injected from device yaml `bandwidth.hbm_gbps` (JSON unit GBps) |
| `hbm_utilization` | float | `0.7` | HBM bandwidth utilization; effective bandwidth = `hbm_bandwidth × hbm_utilization`; injected from the device yaml |
| `hbm_latency` | float | `50e-9` | Fixed HBM latency; injected from device yaml `bandwidth.hbm_latency_us` |
| `d2h_bandwidth` / `d2h_utilization` | float | `32e9` / `0.8` | DPU d2h port bandwidth and utilization (the per-card available bandwidth); injected from device yaml `bandwidth.d2h_gbps`/`d2h_utilization`; unaffected by `port_type` |
| `bw_profile_set` | BandwidthProfileSet? | `None` | The bandwidth utilization configuration set; injected from the device yaml `bandwidth.utilization` (the former `bw_profile.json`, identical key names, `BandwidthProfileSet.from_dict` reused directly); None (no device yaml and not explicitly provided) means 100% utilization (incl. the multi-jetty conversion step `jetty_utilization_step`, see below) |

Priority: **explicit JSON (`--config`/`--bw-profile` debug overrides) > device yaml > code defaults** (`from_dict` records the keys the JSON provided; an already explicitly loaded `bw_profile_set` is not overwritten by the yaml; `apply_bandwidth_spec` injects only fields not explicitly provided).

#### Port Bandwidth Derivation (`port_gbps[linktype][port_type]`, replacing the static tables)

Per-port bandwidth is **no longer statically configured**; it is derived at runtime as a pure function (`SimConfig.with_device_ports` / `SimConfig.get_port_bandwidth`):

```
bw(port) = port_gbps[linktype][port_type]        # GBps → ×1e9 → B/s
```

**The port width (x2/x4) is determined solely by `port_type`, regardless of whether the port has a Link/role record** (`port_type` is a server-level topology configuration field that declares the width of all ports on the server; when unset or set to x4, all ports are computed as x4):

| Input | Source | Notes |
|------|------|------|
| `linktype` (direct/clos) | The db's `Link.type` (0=peer2peer→direct, 1=peer2net→clos; written by `topo_ascend_cluster_parser.cc AddLinkInfo`) joined with `EndPointPortMapping` + `Port` → **per-device** port roles (`db_reader.load_port_roles`) | The topology authority is the server/pod configuration's `pin_map` (1=direct, 2=switched, 3=d2h); for old dbs where `Link.type` is always 0, compatibly determined by `remote_endpoint_id != 0`. **Covering only ports with `Link` records**; ports without a record take the default linktype `clos` (switched-fabric form; when no clos tier exists, any tier containing that width is taken, `SimConfig._default_link_type`) |
| `port_type` (x2/x4) | The db's `Server.port_type` (the server/pod topology configuration's `port_type` field; a server-level declaration, default `x4`) | The rate-table width key, **uniformly effective for all ports** (no distinction by whether a record exists) |
| Rate constants | The device yaml `bandwidth.port_gbps` | ascend950: `{direct: {x4: 48.0}, clos: {x4: 53.125}}`; ascend960: `{direct/clos: {x4: 53.125, x2: 26.5625}}` (x2 is half of x4; direct and clos equally fast) |

- **d2h ports** do not enter the role table (the HOST layer creates no `Link` rows); `get_port_bandwidth("d2h")` always uses `d2h_bandwidth`;
- A `(linktype, port_type)` combination missing from the rate table → **fail-fast error** (e.g. ascend950+x2); a queried port with unknown role / no established link → **is likewise derived from the rate table by `port_type`** (linktype defaults to clos, with an INFO log) — fixing the old version's issue where "ports with `Link` records used the `port_type` width while ports without a record fell back to the x4-calibrated `default_port_gbps` static value" caused inconsistent bandwidth accounting under x2 topologies (`default_port_gbps`/`default_port_bandwidth` are removed accordingly, with no static default-bandwidth fallback retained);
- Derivation is **per-device** (`port_roles[device_id]`), fixing the old static tables' distortion for multi-device_group topologies like 1dpod64, where only one table could be taken (group2's switch ports were once mis-assigned the direct rate 48);
- Without a db (standalone `simulator/__main__.py`) or with no Link data in an old db, no per-device role derivation happens; port bandwidth is still looked up in the rate table as `port_gbps[default linktype][port_type]` (unless the JSON provides an explicit per-port table); when the rate table is not injected (legacy JSON), there is no default-bandwidth fallback and a query for a port outside the table directly raises a fail-fast error.
- **The device spec is mandatory for performance simulation**: a directory-location failure (no `config/device`, an invalid explicitly specified or environment-variable path, or the automatic two-level upward search missing at both levels) or a yaml parsing/matching failure → aborts directly with an error (`load_bandwidth_spec_for_soc` raises; the entries no longer "fall back to built-in defaults"); a leftover `default_port_bandwidth` key in legacy JSON or a leftover `default_port_gbps` key in the device yaml both raise a "no longer supported" error (to help migration).

The server/pod topology configuration's `port_type` field (`x2`/`x4`, default `x4`, invalid values error; ascend950 topologies with `x2` are rejected by `generate_server_topo.sh`/`generate_cluster_topo.sh` and the C++ cluster parser) is written by `generate_cluster_topo.sh` into each **leaf node** entry of the cluster-level `servers_info.json` (one entry per server in server form; one per board in POD form, with an explicit `super_pod_id`/`server_id`/`board_id` triple id so the parser matches by id rather than by positional order; that file is tool-specific and does not enter hccl's native formats like topo.json/rootinfo/ranktable), then persisted by the C++ cluster parser (`ParseServersInfoJson`) into the `Server.port_type` column (`sim_models.h`/`db_sim_runner_ops.h`, RunnerDB v5; from v5 the `Server` table gains a `board_id` column — one `Server` row per board in POD form, `board_id` always 0 in server form).

At simulation time, the `pipeline`/`__main__`/`dump_graph` entries call `db_reader.load_soc_version(db_path, device_id)` to read the chip version from `hccl_sim.db`'s `Device` table (defaulting to `Ascend950` for old dbs without the `soc_version` column) and `db_reader.load_port_type(db_path, device_id)` to read the port type from the `Server` table (locating the target device's server by `Device.id → server_id → Server.id`; falling back to the table's unique value when not located; defaulting to `x4` for old dbs without the `port_type` column), applied once to the configuration via `SimConfig.with_soc_and_port_type()` (in derived mode, validating that the rate table covers that width), then `device_spec.load_bandwidth_spec_for_soc()` matches the device yaml and `apply_bandwidth_spec()` injects the bandwidth spec, and finally `with_device_ports(load_port_roles(db)[device_id])` derives the per-device port bandwidths per operator. The command line `--soc-version`/`--port-type`/`--device-spec-dir` can override.

#### Legacy Format Compatibility (legacy static tables, deprecated)

When the JSON provides `"<table>_port_bandwidth"` grouped tables (ascend950 selects the `ascend950_<topo_type>` table by `topo_type`; ascend960 selects `ascend960_<port_type>` by `port_type`) or a single `"port_bandwidth"` table, the old table-selection logic still applies (with a deprecation warning), and it is **not overridden** by device yaml derivation (`apply_bandwidth_spec` does not inject `port_gbps`; `with_device_ports` does not derive). The bundled `sim_config.json` has been deleted; this channel is only for debugging with an explicitly passed legacy file via `--config`.

#### Bandwidth Utilization Configuration (`bw_profile_set`)

```
BandwidthProfileSet
├── profile_low:   BandwidthProfile  ← used when the shared-port concurrency < 7
├── profile_high:  BandwidthProfile  ← used when the shared-port concurrency ≥ 7
└── THRESHOLD: 7
```

Each `BandwidthProfile` maps data volume (32B~128MB) → utilization (0~1); lookups floor to the largest tier not exceeding the data volume (floor matching).

The configuration source is the device yaml's `bandwidth.utilization` section (the former `bw_profile.json`'s key names migrated verbatim; `BandwidthProfileSet.from_dict` is reused directly, zero algorithm changes; **calibrated per chip generation** — A5/A6 currently happen to share values, the two yamls evolving independently):

```yaml
bandwidth:
  utilization:
    multi_port_utilization_low:  {32: 0.000012, 64: 0.000033, ..., 134217728: 0.764377}
    multi_port_utilization_high: {32: 0.000012, ..., 134217728: 0.8361}
    single_port_utilization: 1.0
    jetty_utilization_step: 0.02745
```

> `from_dict` also accepts the legacy `profile_low` / `profile_high` key names; an explicit `--bw-profile` JSON (same key names) can wholly override the yaml injection.

#### Multi-Jetty Conversion (`jetty_utilization_step`)

`multi_port_utilization_low` is calibrated for the regular **one channel, one jetty** configuration. With `HCCL_UB_MULTI_CHANNEL_NUM=n`, one channel carries n jettys, and the concurrent transfer capacity rises roughly linearly; the lightweight simulation builds no jetty-level model (jettys serve only eid/protocol resolution, see section 5.5) and instead converts the jetty count into an overall uplift of the `profile_low` table:

```
util'(size) = min(1.0, util(size) + (n - 1) × jetty_utilization_step)
```

- `n` is resolved per operator with priority **CLI > the db's actual value > the env-persisted value** (`db_reader.resolve_group_jetty_num`):
  - **The db's actual value (master data source)**: env is only the business's configuration intent — whether hcomm actually establishes multiple jettys per channel depends on the expansion mode/algorithm path; if `HCCL_UB_MULTI_CHANNEL_NUM` is configured but the reality is still "one channel, one jetty", converting by env would be too optimistic. Paths for the actual value (all actual persisted results from the proxy; take the first path with a result by priority, and take the **minimum** over multiple eid pairs/channels — conservative, never overestimating):
    - **Task path (the AICPU master data source)**: `resolve_task_jetty_num` — the count of **distinct jetty_id** values hit when the network-task meta is aggregated by `(lc_eid, rm_eid)` pairs (with multiple channels, N parallel channels of the same eid pair appear as N distinct jetty_id values). This is the first-hand evidence of "whether the actual flow used multiple jettys, and how many" (the same semantics as the checker matching the dump's `ChannelData.jettyId[]` by `task.jettyId`); it is chip-independent: it depends neither on the RaJetty bind state (the real link-setup path does not call `RaCtxQpBind`, so `peer_jetty_handle` stays 0) nor on the eid registration semantics (the A6 device-level aggregated eid differs from the tasks' per-peer eids); dead jettys are never hit by tasks, so dead rows from communicator destroy/rebuild are naturally excluded. Enabled only when the runnerdb provides it (legacy dbs keep the env-fallback compatibility behavior);
    - **CCU graph path (the CCU master data source)**: `resolve_ccu_graph_jetty_num` — in CCU mode the SQE tasks are CCU_GRAPH placeholders (the meta has no jetty/eid, so the task path necessarily yields no result); network transfers are produced by CCU instruction expansion, and their jetty/eid are backfilled per the `CcuChannelTab` channel during graph construction (`ccu_graph_builder._channel_eids`). It aggregates the **distinct jetty_id** hits of the graphed transfer tasks by unordered eid pair, joins the jetty list of the channels on this device, and takes for each eid pair `max(distinct hit count, the maximum jetty-list length among the hit channels)` — covering both link-setup shapes: "one channel with N jettys" (graph construction hits only the first jetty, so the channel-list length prevails) and "N channels with one jetty each" (the distinct hits prevail). The entry point converts after graph construction and directly reuses `dep.tasks` (the pipeline / `__main__` passes `graph_tasks`);
    - **RaJetty path (fallback, when the task meta has no jetty/eid)**: the runnerdb (`hccl_sim.db`) `RaJetty` table, aggregating `mode=3` (USER_CTL_NORMAL) jetty rows whose attribution is backfilled (`peer_endpoint_id≠0`) by "local eid (ctx → `RaContext.endpoint_id` → `EndPoint.eid`) → peer eid (`peer_endpoint_id`)" (`load_pair_jetty_counts`, the same semantics as the dump side's `CreateJettyInfo`). **Do not filter by `peer_jetty_handle`**: that field is written only by `QpBind` and cleared to 0 only by `QpUnbind`; the real link-setup path calls neither (it stays 0), and `QpDestroy` is a pure soft delete that does not clear the field either — filtering on it would exclude all live rows while failing to block dead ones. Note that on A6 (UBOE/clos) the eid is device-level aggregated, so eid pairs do not map one-to-one to rank pairs; this path may fail to match an operator group's eid pairs on such topologies and serves only as a fallback;
    - **CCU channel path (SQE jetty hits)**: `ccuChannels.jettyNum` (the per-channel jetty list actually delivered by hcomm's AddChannel command), taking `len(jettyId[])` after matching the in-use channel by the task's `jettyId`;
  - **Invariant (fail-closed)**: a modern db (the `RaJetty` table is available or CCU channel data exists) **never falls back to env** — when none of the paths yields a result, convert with `n=1` (no uplift); if the group has network traffic (determined by the graphed transfer tasks, falling back to the SQE meta when there is no graph), log a `[JETTY][WARN]`; purely local operators have nothing consuming the conversion and silently use 1. Any mode or path added in the future but missed here can only make the result pessimistic and visible, never silently optimistic;
  - **env fallback**: fall back to `opDetails.ubMultiChannelNum` only for a legacy db (missing `hccl_sim.db`/tables/columns and no CCU channel data) (persisted by the proxy level0 stub from the environment variable, section 4.2); when both the actual value and env are available and disagree, the actual value wins with a `[JETTY][WARN]`;
  - For `n ≤ 1` (unconfigured/invalid falling back to 1, and the reality being a single jetty), use the original table directly with no uplift;
- `jetty_utilization_step` ranges over `[0.0109, 0.044]`, defaulting to the midpoint `0.02745`, configured by the device yaml's `bandwidth.utilization` (formerly `bw_profile.json`; out-of-range values clamp to the boundary after a WARNING);
- It applies only to `profile_low`: `profile_high` is the high-concurrency tier (the port is already saturated by multiple transfers — extra jettys bring no additional gain), and single-port/`d2h` use constant utilizations (`single_port_utilization` / `d2h_utilization`), none converted;
- Entry point: `SimConfig.for_jetty_num(n)` → `BandwidthProfileSet.for_jetty_num(n)` (`bandwidth_profile.py`); the pipeline produces one converted config copy per operator; for debugging, `--jetty-num` can wholly override the above resolution (`run_perf_sim.py` / `python -m light_performance`).

### 7.3 Parameter 2: `dep_graph: DependencyGraph`

#### Four Layers of Content

```
DependencyGraph
├── tasks: dict[str, Task]                       ← task nodes (with all parameters)
├── stream_chains: dict[int, list[str]]          ← serial dependencies (int stream ids)
├── notify_matches: dict[str, str]               ← notify dependencies (wait_task_id → record_task_id)
└── extra_edges: dict[str, list[str]]            ← extra dependency edges (child_task_id → [parent_task_id, ...])
                                                   ← sources: CCU queue-parallelization fork/join edges and
                                                     SQE attachment edges (section 7.4.1)
```

#### Layer 1: task nodes (`Task`)

Each Task carries all parameters needed for execution (invalid values uniformly `INVALID = 0xFFFFFFFF`, empty eid string, string attributes `""`):

| Field | Type | Applicable task types | Simulator use |
|------|------|------------|-----------|
| `task_id` | str | All | Dependency-graph index |
| `task_type` | TaskType | All | Decides the latency model (internal classification, section 7.3) |
| `task_name` | str | Display | trace/dump display name: the op name from profInfo.profTaskType (filled uniformly by `_add_task`, section 11.4.1); when empty, `display_name` falls back to `task_type.value` (CCU subtasks / CLI input) |
| `stream_id` | **int** | All | Serial-chain affiliation |
| `notify_id` | int? | Notify_Record/Wait/Write_With_Notify | Dependency-pairing identifier (CCU path = cke id); Write_With_Notify is display only (its notify targets the peer and does not participate in pairing) |
| `mask` | int | Notify_Record/Wait | The notify bit mask (CCU path): notify_id + mask uniquely identifies one notify action; a wait node carries the aggregated mask (the or of the consumed bits of all contributing posts of one wait instruction, section 6.4); the SQE path uses 0 = unfilled |
| `src_rank` / `dst_rank` | int? | notify/transfers | Locality determination (src==dst); local-endpoint determination for the read direction |
| `size` | int | Memcpy/Reduce_Inline/Ub_*/Write_With_Notify | Latency computation + utilization lookup |
| `port` | str/list? | (reserved field) | Ports are resolved live from the eid; unfilled on the db path |
| `src_eid` / `dst_eid` | str | Ub_*/Write_With_Notify | eid → ranktable → physical port |
| `transport_type` / `link_type` | str | Display | msprof reconciliation dimensions (profInfo transportType/linkType names, sections 11.4.2/11.4.3, filled uniformly by `_add_task`; not filled for CCU subtasks) |
| `data_type` | str | Display | trace/report annotation |
| `protocol` | str | Display | The channel's CommProtocol name (note in section 11.4.2; empty when no channel info) |
| `jetty_id` | int? | Ub_*/Write_With_Notify | trace annotation |
| `is_write` | bool? | Network tasks | Charging direction and port-query eid selection (section 10.3 #1) |
| `start_time` / `end_time` | float | All | Filled by the simulator (-1 = not executed) |

The 7 TaskTypes:

| TaskType | Latency model | Notes |
|----------|---------|------|
| `NOTIFY_RECORD` | Fixed latency (local additionally triggers an Event) | Local = `is_local_notify` (src==dst); an unpaired local record has only the fixed latency |
| `NOTIFY_WAIT` | Wait for Event / fixed latency | matched → waits for the record's Event; unmatched/remote → fixed `remote_wait_delay` |
| `REDUCE_INLINE` | On-chip memory dynamic sharing | `size / hbm_bandwidth`, sharing bandwidth with other on-chip-memory tasks |
| `MEMCPY` | On-chip memory dynamic sharing | Same as above (an on-chip-memory copy, not a network transfer) |
| `UB_INLINE_WRITE` | Fixed latency (same as Notify_Record: local/remote record_delay) | notify inline write; not produced by the SQE graph path; only the legacy input path (task.txt) uses it |
| `UB_WRITE_OR_READ` | Port bandwidth sharing (write/read charged independently) | Network data send/receive; `is_write` carried explicitly by graph construction (both directions of SQE network tasks map uniformly to this type) |
| `WRITE_WITH_NOTIFY` | Port write-direction sharing + a fixed post-write notify latency | Network write + attached notify as a single task, one-to-one with the db's `WRITE_WITH_NOTIFY` (7); the notify is charged a fixed remote record latency (the peer's wait is not in this db) |

#### Layer 2: serial dependencies (`stream_chains`)

```
int stream id → [task_id_0, task_id_1, ..., task_id_n]
```

- List order = execution order: task[i+1] can execute only after task[i] completes
- One simpy process is started per stream_id, executing along the chain with `yield`
- Different streams are naturally parallel
- Stream-id addressing on the db path: SQE streams use the raw streamId, and **CCU queue skeleton chains belong to their SQE's original stream** (section 6.5 — whatever stream a CCU-type SQE is on, the expanded tasks are on that stream; a synthetic stream is allocated only when the original stream is occupied by another die's queue); virtual streams are allocated from the base `1<<20` (section 6.5, virtual-stream logical names carrying the `#v{n}` suffix), with logical names kept in `stream_labels`; on top of this, `GraphBuilder.stream_meta` gives the real/ccu/virtual classification and a virtual stream's parent_sid (section 7.4.1, pointing to its queue's stream id — normally the SQE's original stream), for report/trace/dump annotation

#### Layer 3: notify dependencies (`notify_matches`)

```
wait_task_id → record_task_id
```

Explicit 1:1 pairing: which wait waits on which record. When one notify_id has multiple records, only one pairs with the wait; unpaired records take the fixed latency.

#### Layer 4: extra dependency edges (`extra_edges`)

```
child_task_id → [parent_task_id, ...]
```

- Semantics: the child must wait for **all** parents to complete before starting (a purely temporal constraint carrying no record/wait event semantics — event pairing is still expressed by `notify_matches`).
- Current sources: the CCU queue-parallelization fork edges (preceding skeleton → unit head), the mission completion-set join edges (skeleton tail + unit tails → SQE successor / the next same-queue mission's entry), the CCU subgraph's attachment edges on the SQE stream (entry/exit, see section 7.4.1), and the multi-parent edges of aggregated wait nodes (wait → all contributing posts, section 6.4 — the first contributing post goes through `notify_matches`, the rest through this layer).
- The writer's `add_edge` deduplicates automatically (one child-parent pair recorded once); the simulator queries via `get_extra_parents` / `extra_parent_ids`.
- Acyclicity: these edges always connect "forward" along the original instruction order (skeleton before units, units before the join point, attachment before/after the placeholder position, posts registered before the wait instructions consuming them); the construction direction guarantees acyclicity, with the cycle-detection backstop of `_drop_cyclic_matches` also counting these (section 5.4).

### 7.4 Simulator Consumption Flow

```python
def run(self, trace_filepath=None, max_trace_events=0):
    # 1. Take out all task nodes
    tasks = list(dep_graph.tasks.values())

    # 2. Create synchronization primitives: only matched waits get Events
    for wait_task_id in dep_graph.matched_wait_ids:
        notify_events[wait_task_id] = env.event()
    for parent_id in dep_graph.extra_parent_ids:  # all parents of extra edges
        task_done_events[parent_id] = env.event() # must be pre-created before the stream processes
                                                   # start: if the parent finishes first and the child
                                                   # creates its Event later, it would wait forever (7.4.1)

    # 3. HBM bandwidth manager (Reduce_Inline + Memcpy shared, utilization always 1.0)
    hbm_mgr = _BandwidthManager(env, config.hbm_bandwidth, empty utilization table)

    # 4. One simpy process per stream, executing serially along the chain
    for task in chain:
        for pid in dep_graph.get_extra_parents(task.task_id):
            yield task_done_events[pid]           # extra edges (7.4.1); start_time excludes the waiting
        if NOTIFY_RECORD:
            yield timeout(calc_notify_record_delay(task, config))
            if local and matched: trigger the matched wait's Event
        elif NOTIFY_WAIT:
            if local and matched: yield notify_events[task_id]   # wait for the Event
            else:              yield timeout(remote_wait_delay)
        elif REDUCE_INLINE / MEMCPY:
            yield hbm_mgr.send(task_id, size)                 # HBM dynamic sharing
        elif UB_INLINE_WRITE / UB_WRITE_OR_READ / WRITE_WITH_NOTIFY:
            is_write = task.is_write  # explicit direction; the legacy input path with None falls back to the heuristic
            eid = src_eid if is_write else dst_eid
            ports = topo_resolver.get_ports_by_eid(eid)       # raises when missing
            port = look up / create NetworkPort(ports, total bandwidth)
            yield port.send(task_id, size, is_write)          # port bandwidth sharing
            if WRITE_WITH_NOTIFY:
                yield timeout(calc_write_with_notify_delay(task, config))
                                                            # notify after the write lands:
                                                            # fixed record latency
                                                            # (the peer's wait is not in this db)
        task.end_time = env.now
        if task_id in task_done_events: task_done_events[task_id].succeed(env.now)
    # 5. makespan = max(end_time); assemble the result dict (incl. trace export)
```

The latency formulas are converged in `task_timing.py` for single-point maintenance.

#### 7.4.1 CCU Queue Parallelization and Virtual Streams (extra edges)

**The problem** — the CCU queue chains produced by sections 6.5/6.6 are task-by-task serial flows: all data movements, waits, and sets of a queue execute in order. On real hardware, a queue's asynchronous movement units execute concurrently; serialization causes a triple distortion:

| Distortion | Mechanism |
|------|------|
| makespan overestimated | Asynchronous movements are separated one by one by the skeleton (waits/sets) and cannot overlap |
| Utilization-tier distortion | Concurrent movements of one queue degenerate into sequential execution; the port concurrency observed by `_BandwidthManager` is always 1, forever looking up the profile_low tier (section 7.5) |
| Port peak-concurrency statistics distorted | `peak_concurrency` is always 1, unable to reflect concurrent bandwidth sharing (the port-level metrics of section 8.2) |

**Checker reference** — `ApplyCcuQueueParallelizationV3` (`ccu_task_transform_v3.cc:1052`): a second pass reworks the raw graph; `CollectAsyncBoundRecordNodesV3` collects asynchronous movement nodes, and `QueueIdReuseAllocatorV3` reuses virtual queue ids by `[startNodeId, afterNode]` intervals, with fork/join edges reattached to the skeleton.

**Simplified port** (the assembly loop of `ccu_graph_builder.py`, done once at the assembly stage, with no raw intermediate form) — splitting each mission's queue node sequence:

1. **Unit identification**: `_QUEUE_DATA_TYPES` (`Memcpy`/`Ub_Inline_Write`/`Ub_Write_Or_Read`/`Reduce_Inline`) data tasks + the immediately following consecutive `NOTIFY_RECORD` chain = one **asynchronous unit**; the other nodes (waits / free-floating sets / remote synchronization nodes) form the **skeleton**, staying on the queue's serial chain — the queue chain is the skeleton itself, with no head/tail placeholder nodes introduced.
2. **Fork edges**: `add_edge(unit head, preceding skeleton node)` — a unit must wait for the queue to advance to its preceding skeleton before starting (adjacent units share the same fork parent); a unit appearing before any skeleton (the mission's first node being a data task) has no skeleton predecessor, and its entry dependency is instead expressed by attachment edges.
3. **Completion-set joining**: a mission's completion set = the skeleton tail + all unit tails, joined via extra edges to — the next same-queue mission's entry (skeleton head + the pre-skeleton unit heads, the queue-serial semantics; the ordering among skeleton tails is already covered by the queue chain's serialization) and the SQE stream's successor tasks (exit edges, added at graph_builder's attachment stage).
4. **Virtual-stream reattachment**: one counter/reuse pool per queue (`vstream_seq`/`vstream_free`/`vstream_busy`); a unit task's `stream_id` is repointed to `ccu_d{die}_q{queue}#v{n}` (the same `1<<20` base space), the unit chain registered into `result.virtual_chains` and via `add_stream_chain` — the serial chain constrains only the skeleton and the units' internal task order.
5. **SQE stream attachment** (`graph_builder._expand_ccu` consuming `result.attach`): the CCU placeholder is removed from the SQE stream chain (no placeholder/conjured nodes in the task graph); entry edges = the SQE predecessor tasks (incl. the immediately preceding CCU mission's completion set) → the skeleton head and the pre-skeleton unit heads; exit edges = the mission completion set → the SQE successor tasks. All expressed via extra edges, with the temporal semantics: the subgraph can start only after the SQE predecessors (and the preceding missions' completion sets) finish, and the SQE successor tasks can start only after the subgraph's mission completion sets all finish. SQE streams whose tasks are all placeholders have their empty chains removed.

**Event timing preserved**: the splitting does not touch `add_match` pairings — which unit a record falls into and which skeleton a wait stays in do not affect event pairing (waits wait across streams via notify_events). In the measured sample, the final memcpy unit's fork parent wt28 sits exactly on the accounting wait of the preceding read unit's tail set; the cross-stream events + fork edges together preserve the original timing of "read done → final copy". **Exception**: the mid-body wait/record pairings inside a merged loop's emission window are fold-induced pseudo-serial barriers (per-iteration pipeline handshakes folded into a full barrier), pruned before assembly via the characteristic-chain resolution of section 6.5.1 — this section's splitting is based on the pruned sequence, with the skeleton/unit/fork structures unaffected.

**Reuse-rule differences vs. the checker**:

| Dimension | checker (V3) | light_performance |
|------|--------------|-------------------|
| Reuse granularity | afterNode-interval (join successor node) level | mission level (all prior ones released when entering a new mission) |
| In-mission reuse | Allowed (explicit DAG edges, no pseudo-dependencies) | Not reused (units of the same mission are mutually concurrent; reusing the same stream under the chain model would introduce pseudo-serialization) |
| Leftover strictness | GRAPH_UNMATCHED errors out | Tolerated (a performance tool; the section 6.4 downgraded warning) |

Safety of cross-mission reuse: units reusing the same virtual stream are serial within that stream's chain (the later mission's unit chain links after the earlier mission's unit chain), with no overlap on the time axis.

**Acyclicity guarantee**: the fork (skeleton → unit head) and completion-set join edges (unit tail → SQE successor / next mission entry) always connect "forward" along the original instruction order, and the splitting changes no original order; `_drop_cyclic_matches`' cycle detection also counts the extra edges (section 5.4) as a backstop; the simulator additionally has runtime deadlock detection (erroring out when a task's `end_time<0`).

**Statistics and tagging**: `CcuBuildStats` carries the parallelization (`parallel_units`/`virtual_streams`/`fork_edges`/`join_edges` — join_edges now counts completion-set joins and SQE attachment edges), remote synchronization (`local_posts`/`remote_posts`/`wait_matched`/`remote_waits`), and other counters, presented as `pu/vs/lp/rp/wm/rw` in the summary line; `GraphBuilder.stream_meta` classifies by logical stream name — `s{n}` → real, containing `#` → virtual (with parent_sid attached), the rest → ccu — consumed in three places: the report (`Streams: N (incl. M virtual)`, virtual-stream rows labeled `vir_stream {n} (label)`, n numbered from 0 by allocation order, detail folded beyond 64 streams), the trace (virtual-stream thread_name `vir_stream {n} ({label})` + task args `virtual_stream: true`), and the dump (streams[] with kind/virtual/parent_sid, the extra_edges list; DOT purple-dashed clusters + blue-dotted extra edges, HTML badges + dotted arcs). Without stream_meta (the simulator's standalone CLI legacy input), nothing is annotated — backward compatible.

**Quantified effect** (sample db REDUCE_SCATTER iter0, 66 tasks): queue parallelization takes the makespan 20,404.20 → 5,149.36 us (≈3.96x); two subsequent corrections take it further down to **2,753.71 us**: ① the remote CcuBuffer reduction correction (section 6.3.2 — the reduction is always local on-chip memory): the original second phase's 128MB reduction was charged as a network read at ~2526 us, corrected to on-chip memory at ~96 us; ② the cross-rank synchronization node completion (section 6.6): 14 waits depending on remote setting were previously skipped (the read units firing as early as t≈0), now simulated with fixed remote latencies. The 10 asynchronous units are re-hung on 10 virtual streams (10 fork edges; attachment/join edges generated per the SQE neighbors and queue serialization) — the first phase's 8 units concurrent (7 network-read units at ~2526 us each, on 7 independent ports `1/0`..`1/6`, + 1 local memcpy at ~96 us), followed serially by the reduction at ~96 us and the final memcpy at ~96 us. Note that the single-port read peak concurrency is still 1 — the gain comes from **cross-port overlap**, not from improved single-port concurrency.

### 7.5 Bandwidth Sharing Mechanism (`_BandwidthManager`)

#### The common manager (ports and on-chip memory reuse the same model)

- **Single-manager-process model**: a new transfer `interrupt`s the manager process, which splits the bandwidth evenly by the current concurrency N: `bw_per = total bandwidth / N`.
- **The utilization lookup basis is `sum_remaining`**: the same group of concurrent tasks looks up the utilization table using the "sum of remaining data volumes" (concurrency <7 uses profile_low, ≥7 uses profile_high), one shared basis per group; when the total remaining volume is <8MB, it falls back to the sum of the active tasks' original data volumes (a guard to avoid tail-tier collapse). The basis aligns with the "channel/port total data volume" calibration (Plan C of 2026-12-11; for the spec, see `docs/superpowers/specs/2026-12-10-utilization-sum-lookup-design.md`).
- **profile_low is already jetty-converted**: before the lookup, the pipeline has produced a config copy via `SimConfig.for_jetty_num(n)`, with `n` resolved per operator by "the db's actual values (task jettyId hits > `RaJetty` > `ccuChannels`) first, `opDetails.ubMultiChannelNum` (env `HCCL_UB_MULTI_CHANNEL_NUM`) only as a legacy-db fallback; on a modern db with no multi-jetty evidence, convert as a single jetty and raise a warning"; with multiple jettys (`n>1`) the table is uplifted overall, and the manager itself is unaware of jettys (the "multi-jetty conversion" of section 7.2).
- Effective bandwidth = `(total bandwidth / N) × utilization(sum_remaining or sum_original, N)`; the earliest completion time is computed, and a timeout settles the progress; recomputed on joins/completions.
- **On-chip memory dynamic sharing**: `Reduce_Inline` and `Memcpy` share one on-chip-memory manager (utilization always 1.0) — concurrent on-chip-memory tasks split the on-chip memory bandwidth evenly (unlike the old version's independent `size / hbm_bandwidth` per task, see section 10.3).

#### Independent directions

Each `NetworkPort` contains two independent managers, write and read, with independent, non-interfering bandwidths: when the port bandwidth B is configured, the write direction has B available while the read direction also has B available.

#### Multi-port aggregation

When one eid maps to multiple physical ports, `port_key = tuple(port_ids)` acts as a logical port, with the total bandwidth = the sum of the per-port bandwidths (`get_ports_total_bandwidth`).

### 7.6 Parameter 3: `topo_resolver: TopoResolver`

- Input `ranktable.json` (`TopoResolver(ranktable_path=...)`), providing **eid (16B hex string) → physical port list (`["die/port", ...]`)** resolution.
- Transfer-task routing: the write direction queries `task.src_eid`; the read direction queries `task.dst_eid`.
- **An eid with no resolvable port raises directly** (no jettyId fallback, no default port) — hence the db path skips the simulation entirely when "network tasks exist without a ranktable" (section 3.3), and db graph construction counts and warns for tasks whose eids cannot be resolved (section 5.5).
- The port bandwidth is looked up per resolved port in `SimConfig.port_bandwidth` and summed.

### 7.7 Construction Methods and CLI

All input methods uniformly construct `(config, dep_graph)`:

| Input source | Construction function | Returns | Status |
|--------|---------|------|------|
| **hccl-vm db (new this time)** | `graph_builder.build(group)` | `(config, dep_graph)` | Chapters 5, 6; the main input |
| JSON task files | `load_dep_graph(filepath)` + `load_config(...)` | `(config, dep_graph)` | Kept (hccl_sim compatibility) |
| task.txt / algorithm-generated and other legacy input sources | — | — | **Removed with the HCCLSIM version** (see section 10.3) |

The construction flow is unified as:
1. Create `Task` nodes, calling `dep_graph.add_task(task)`
2. Call `dep_graph.add_stream_chain(stream_id, task_ids)` per the in-stream task order
3. Call `dep_graph.add_match(wait_task_id, record_task_id)` per the notify pairing results

CLI entries:

```bash
# db input (the light_performance main entry, see section 3.3; simulation parameters are auto-injected
# from the device yaml bandwidth section; --config/--bw-profile are optional debug overrides only)
python3 -m light_performance --db data/hccl_vm_data.db \
    --ranktable ranktable.json -v

# One-shot task graph dump (repository root)
python3 dump_graph.py data/hccl_vm_data.db --html

# hccl_sim-compatible entry (JSON task files)
python -m simulator --tasks tasks.json \
    --ranktable ranktable.json -v --trace trace.json
```

`--config` overrides the per-mode default latencies/bandwidths (units us/GBps); `--bw-profile` loads the utilization configuration separately; the report and trace are generated from the `run()` result dict by `report.py`'s `generate_report` / `export_trace`.

The trace file is Chrome Trace Event format: `ts`/`dur` values are in **us** (per the format spec), and the file's top level carries `"displayTimeUnit": "ns"` to set the viewer's (chrome://tracing etc.) Start/Wall Duration **display** unit to ns (default ms).

`export_trace`'s display adaptation conventions:

- **tid sequential numbering**: thread rows are mapped to tid `0,1,2,...` by ascending stream id (with the raw streamIds 2/6..13 used directly as tids, a string-sorting viewer would order 10..13 before 2); the real stream id is kept in the thread_name label and `args.stream_id`.
- **Endpoint rounding**: `ts`/`end` are each rounded and their difference taken as `dur` — rounding `ts` and `dur` independently would produce 0.001us pseudo-overlaps, and same-tid overlapping slices would be nested into sub-rows by the viewer (line-wrapped display).
- **Virtual-stream annotation** (section 7.4.1): the db path passes stream metadata via `export_trace(..., stream_meta=...)`; a virtual stream's thread_name becomes `vir_stream {n} ({label})` (n numbered from 0 by ascending sid, i.e. allocation order, shedding the huge stream numbers starting at the 2^20 base; the real stream number is in the row's task `args.stream_id`), and its tasks' args gain `virtual_stream: true`; real/ccu stream names are unchanged (a ccu queue chain's logical name appears only in the text-report rows). Without stream_meta (the simulator's standalone CLI legacy input), nothing is annotated — backward compatible.
- **notify tasks' args carry the mask**: on the CCU path, `Notify_Record`/`Notify_Wait` tasks' args gain `mask: "0x…"` (notify_id + mask uniquely identifies one notify action, section 7.3); the SQE path and mask=0 do not output the field.
- **Operator summary first row (op_summary)**: when the pipeline calls `export_trace(..., op_summary=...)` per operator, each operator (per pid process group when multiple operators are merged into one export) keeps an `op_summary` first row at tid 1 + `thread_sort_index` 0, with the task rows' tid and sort_index shifted after it (presentation layer only; tid avoids 0 — some viewers like Perfetto treat tid 0 as the idle thread, and `thread_sort_index` is the standard Chrome Trace row-order control); the summary event is placed at the very front of the event array, triply guaranteeing that op_summary is always the first row. The first row carries one `X` summary slice spanning the operator's start and end (its ts/dur being the slice's own, taken from the earliest task start to the latest end), with the row label `"<op_name> | <algorithm_name>"`, and args carrying: `algorithm_name` (the algorithm selection result, opDetails.algorithmName backfilled by log interception (the DFX main path, the note in section 4.2)), `data_type`/`data_count` (element counts; V2-layout operators have both sides' element counts and types, others have count and a one-side type), `task_count` (the total task count after graph construction — in CCU mode, after translating the microcode instructions into the task graph), plus the op_type/comm_id/op_iter/rank/rank_size/input_bytes/output_bytes (opMemInfo's inputSize/outputSize, computed from the business API parameters at collection time) context; the summary event is not counted toward `max_events`.

### 7.8 Alignment Adaptation Status

The differences between the old version (before this repository's changes) and the HCCLSIM baseline have been absorbed in this alignment:

| # | Item | Handling |
|---|----|------|
| 1 | Task model 6 types → the new 6 types (local/remote record/wait merged into Notify_*, LOCAL_COPY split into Memcpy/Reduce_Inline, network transfers changed to Ub_*; later expanded to 7 types with the db's WRITE_WITH_NOTIFY, section 10.3 #19) | `task_model.py` replaced per HCCLSIM |
| 2 | stream_id str → **int**; notify_id str → **int** (INVALID=0xFFFFFFFF) | `dependency_graph.py`/graph side in sync |
| 3 | Ports specified by the `port` int field → **live eid resolution** (write queries src_eid / read queries dst_eid) | `topo_resolver.py` + the graph side filling eids |
| 4 | Unit system: JSON latency s → **us**, bandwidth B/s → **GBps**, port key int → **"die/port"** | `config.py` from_dict conversion |
| 5 | On-chip memory latency `size/bw` independent → **dynamic sharing** (Reduce_Inline+Memcpy sharing one manager) | `_BandwidthManager` reused |
| 6 | `run()` returns makespan → **result dict**; simulator two parameters → **three** (+topo_resolver) | `simulator.py` |
| 7 | Latency formulas scattered → single-point `task_timing.py` | Absorbed |

Leftover unmatched items (incl. the `src_rank==0` hardcoding, no eid fallback, broadcast pairing triggering only the first wait, etc.) are uniformly tracked in chapter 10.

---

## 8. Performance Profiling Output (Sub-requirement 5, outline)

### 8.1 Output Location and Files

```
<installRoot>/plugin/light_performance/data/<timestamp>/
├── perf_profiling.json      # main artifact: performance metrics + task-graph summary
├── trace_<commId>_<opIter>.json   # (optional) Chrome tracing, viewable at chrome://tracing
└── light_performance.log    # run log
```

- Directory naming: the `hccl-vm plugin run @estimate` one-shot execution channel passes no data_id (section 3.2), so the run timestamp serves instead; the standalone debugging mode (run_perf_sim.py) specifies the output path via `-o`.
- Output is fixed to the plugin's data directory rather than `data/`: the host clears `data/` on every start (`src/main.cc:32`), while the artifacts under the plugin directory survive across sessions; `archive.sh` archiving covers only logs/ and data/, and the plugin's artifacts do not participate in automatic archiving (section 10.3 #15).

### 8.2 Metric Definitions (draft)

| Level | Metric | Source |
|------|------|------|
| Operator | opType/opIter/rankSize/dataSize, makespan, software simulation time | opDetails + the `sim.run()` result dict |
| Operator | The operator summary first row (algorithm_name/data_type/data_count; start/end and duration carried by the slice's ts/dur, the op_summary of section 7.5) | opDetails.algorithmName (DFX/log dual-path interception) + the simulated tasks' time axis |
| Operator | Total transferred bytes, effective bandwidth utilization (total bytes / (makespan × port bandwidth)) | Aggregated from result["tasks"] |
| Stream | Per-stream start/end times, durations, task counts + virtual-stream annotation (section 7.4.1) | result["tasks_by_stream"] + stream_meta |
| Graph | Asynchronous unit count, virtual stream count, fork edge count, completion-set/attachment edge count (section 7.4.1); local/remote post counts (lp/rp), local wait pairing count (wm), remote wait count (rw) | CcuBuildStats (parallel_units / virtual_streams / fork_edges / join_edges / local_posts / remote_posts / wait_matched / remote_waits, the summary line's `lp/rp/wm/rw`) |
| Port | Per-port peak concurrency, write/read bytes and average bandwidth | result["ports"] (NetworkPort) |
| Task | Per-task start/end/duration, average bandwidth of transfer tasks | result["tasks"] (existing trace logic) |

### 8.3 perf_profiling.json Format Draft

```json
{
  "meta": {"data_id": "1234", "db": "...", "sim_config": {...}, "generated_at": "..."},
  "ops": [
    {
      "comm_id": 1, "op_iter": 0, "op_type": 7, "op_name": "REDUCE_SCATTER",
      "rank_size": 4, "data_size": 33554432,
      "makespan_us": 15230.5,
      "total_bytes": 522190080,
      "streams": [{"stream_id": 2, "label": "s2", "kind": "real", "start_us": 0.0, "end_us": 15230.5, "task_count": 30}],
      "ports": [{"ports": ["1/0"], "write_bytes": 272629760, "read_bytes": 0,
                 "peak_concurrency": 3, "avg_bw_Gbps": 143.2}],
      "graph": {"task_count": 40, "stream_count": 5, "notify_match_count": 44,
                "cross_rank_notify": 40,
                "virtual_stream_count": 10, "extra_edge_count": 20,
                "dump_files": ["graph_comm1_iter0_dev1.dot"],
                "trace_file": "trace_1_0.json"}
    }
  ]
}
```

> `cross_rank_notify` is the count of kept cross-rank notify nodes (diagnostic information): these nodes are graphed normally in stream order with fixed remote latencies but do not participate in local pairing (no cross-rank record-wait edges); the count is for troubleshooting data/classification anomalies (e.g. a local notify misjudged as cross-rank). `kind`/`virtual_stream_count`/`extra_edge_count` are new fields of the CCU queue parallelization (section 7.4.1): the real/ccu/virtual stream classification, the virtual stream count, and the extra-edge (fork/join/attachment) count.

---

## 9. Appendix

### 9.1 Master Comparison: checker Graph Modules → light_performance Graph Modules

| Aspect | checker (C++) | light_performance (Python) |
|------|---------------|---------------------------|
| Goal | A correctness-verification DAG (mainStart reachability, supporting all checks) | A simulation DependencyGraph (three layers: tasks / stream_chains / notify_matches) |
| Input | The db (via StorageManager/sim::Query) | The same db (direct sqlite3 reads + struct decoding) |
| Graph scope | **Multi-rank joint graph construction** (all ranks' tasks in one DAG) | **Single-rank graph construction** (no cross-rank pairing edges; remote synchronization tasks kept) |
| SQE translation | TaskMetaTranslatorV3 (incl. MemSlice address resolution) | The mapping table of section 5.2 (taking only len/jettyId/notify fields) |
| WRITE_WITH_NOTIFY consumption | Split at the decoding boundary: `DecodeAndExpandTaskMeta` expands it into [write, NOTIFY_RECORD] sub-tasks | **Not split**: single-task mapping to `Write_With_Notify` (section 5.2), one-to-one with db tasks, with consistent trace/dump/statistics granularity |
| Dependency edges | Stream chains + local/cross-rank notify edges (queue simulation) | Stream chains + local-only first-come-first-served notify (two-pass scanning) + extra edges (CCU fork/join/attachment, section 7.4.1) |
| CCU | Two-stage expansion + queue parallelization + loop merging + Event accounting | Single-stage interpretive execution + assembly-stage queue parallelization (section 7.4.1) + loop merging (section 6.5) + Event accounting (chapter 6) |
| Verification post-processing | Memory conflict/semantic/synchronization conflict/reachability/single-task checks | None |
| Output | Verification conclusions + dump | (SimConfig, DependencyGraph) → makespan → profiling json |

### 9.2 Glossary

| Term | Description |
|------|------|
| SQE | Submit Queue Element, the task unit submitted by the AICPU/SDMA side, i.e. one row of the opTask table |
| WQE | Work Queue Element (UB/DB mode); not involved this time |
| notify | The AICPU-side event synchronization primitive — record sets / wait waits — paired by (recordDev, waitDev, notifyId) |
| Event | The CCU-side event synchronization register (bitmap) — post sets / wait waits — paired by (waitDev, dieId, ckeId, mask) |
| jetty | The network card (communication engine) port number; determines a memcpy's bandwidth attribution |
| die | A chip die; CCU microcode space and Events are organized per (device, die) |
| mission | One CCU task dispatch (instStartId/instCnt bound the instruction window; args[13] passes parameters) |
| makespan | The task graph's end-to-end time (the latest task's end time) |
| Main stream/secondary streams | The operator's main stream marked by opDetails.streamId; the rest are secondary streams (the head-WAIT tail-RECORD structure) |

---

## 10. HCCLSIM Alignment Leftovers and To-Be-Matched List

> This chapter records the **field gaps, task-type mismatches, and other conflict points** confirmed while aligning the "db graph-construction path + design document" with the HCCLSIM baseline. The current implementation has landed everything as "invalid defaults / approximate mappings"; this is kept on file for later item-by-item digestion together with the collection side and the simulation module.

### 10.1 Task Field Availability Table (db graph path)

Sources and defaults of the new model's Task fields on the db graph path (invalid-value conventions: int fields `INVALID=0xFFFFFFFF`, empty eid string, other strings `""`):

| Task field | db source | Availability | Default/approximation | Later matching path |
|-----------|--------|--------|------------|-------------|
| `task_id` / `stream_id` | Global order / streamId + synthetic base | Available | — | — |
| `notify_id` | opTaskMeta `NotifyTask.notifyId` | Available | — | — |
| `size` | MEM_CPY `len` / REDUCE `dataCount` / CCU length register | Available | — | — |
| `jetty_id` | SQE table column / ccuChannels.jettyId array | Available | INVALID (non-network tasks) | — |
| `link_type` | opTaskMeta `HcclTaskProfInfo.linkType` (v3, enum-name mapping in section 11.4.2) | Available (v3) | "" (old v2 BLOBs without profInfo display `Unknown`) | — (consumed in section 11.4) |
| `protocol` | ccuChannels.protocol (CommProtocol enum-name mapping) | Available | "" (no channel info; the trace shows `N/A`) | — (migrated from `link_type`, the option-a scheme of section 11.1) |
| `src_eid` (local, write) | SQE `lcEid` (added in v2 collection, section 4.4.1) first; by default jettyId → this device's outbound channel `leid` derivation | Available (v2) / approximated (fallback) | Empty → any local channel's leid as backstop | — (v2 has added the explicit field) |
| `dst_eid` (peer) | The channel's `reid` first, falling back to the SQE's `rmEid` | Approximated | "" (tasks without channel info) | The collection side adds an explicit peer eid |
| `src_rank` / `dst_rank` | The taskData endpoint rankIds (carried in the deviceId fields, the rank-field rollback of section 4.4.1) consumed directly: write = src local/dst peer, read = src peer/dst local; CCU/unresolved falls back via the eid→rank index (section 4.8) | Available / index fallback | INVALID + a `rank_unresolved` count when neither the explicit value nor the index resolves | — (sections 5.2/5.5/6.7) |
| `transport_type` | opTaskMeta `HcclTaskProfInfo.transportType` (v3, enum-name mapping in section 11.4.3) | Available (v3) | "" (old v2 BLOBs without profInfo display `Unknown`) | — (consumed in section 11.4) |
| `data_type` | The REDUCE task-level `dataType` (added in v2, enum-name mapping int8..bfp16); MEM_CPY has no task-level source | Partially available (v2) | REDUCE fills the enum name; MEM_CPY "" | The MEM_CPY collection side adds it |
| `port` | (reserved field) | Unfilled | None | The simulator resolves ports live via the eid (section 7.6) |

**Instruction-level gaps (CCU microcode expansion)**: the peer rank of channel-class network tasks is resolved by the eid→rank index (sections 4.8/6.7); reduction tasks are always local (CcuBuffer is a rank-local buffer, section 6.3.2), with no peer-eid need. UB tasks produced by CCU all carry `is_write` explicitly (section 6.7), so direction determination does not depend on rank values.

### 10.2 Task-Type Mismatch Table

| db taskType / legacy type | New-model TaskType | Mismatch handling |
|---------------------|----------------|-----------|
| SYNC_STREAM (taskType=6) | **No corresponding type** | Skipped, no node generated (a host-side stream sync point, not a device-side task, section 5.6); counted by `skipped_sync` |
| AIV_GRAPH (taskType=5) | None (a placeholder; after expansion Memcpy/Reduce_Inline/Notify_* nodes) | Supported: expanded into a swimlane subgraph (section 12.6, ported from the checker's aiv_graph_generator_v3) |
| WRITE_WITH_NOTIFY (taskType=7, new in db) | `WRITE_WITH_NOTIFY` (new, the 7th) | Single-task mapping (**not split** into write + NOTIFY_RECORD): the write is always the write direction through port bandwidth sharing, and the attached notify takes a fixed record latency (section 5.2; supported as section 10.3 #19) |
| Legacy `REMOTE_RECORD` / `REMOTE_WAIT` | Merged into `NOTIFY_RECORD` / `NOTIFY_WAIT` (src≠dst expresses the remote) | The db single-rank path's cross-rank notifies generate remote nodes with `src≠dst` (section 5.2; nodes kept, unpaired) |
| Legacy `MEMCPY` (network transfer) | Semantic change: the new `Memcpy` = an on-chip-memory copy | Network transfers are expressed by `Ub_Write_Or_Read` (write/read direction distinguished); `Ub_Inline_Write` keeps only the notify inline-write semantics (fixed latency) |
| Legacy `LOCAL_COPY` | Split into `Memcpy` (pure copy) / `Reduce_Inline` (reduction) | REDUCE not over the network → Reduce_Inline |
| Legacy `MemcpyDirection` enum (the direction field) | Deleted | Direction is expressed by the task type + rank/eid values (section 5.5) |
| Legacy `sync_stream_delay` configuration item | Cancelled with the type gap | Merged into local_record_delay for reuse |

### 10.3 Other Conflict Points (later matching)

1. ~~**`src_rank == 0` local-hardcoding** (the TRANSFER branch of `simulator.py`): for a read-direction task whose peer happens to be rank 0 and is explicitly filled, it would be misjudged as write.~~ **Fixed**: Task gained an explicit `is_write` field (filled on the db graph path; the legacy task.txt path is None and falls back to the heuristic), consumed first by the simulator; the taskData peer rankIds (carried in the deviceId fields) are also filled directly into src/dst_rank (sections 5.2/5.5).
2. **TopoResolver has no fallback**: an eid not found in the ranktable raises directly (no jettyId→port mapping, no default port). The db path avoids this by "network tasks exist without a ranktable → skip the simulation and dump only" (section 3.3); later, ccuChannels/JettyMaps could be wired in to build a fallback mapping.
3. **Broadcast pairing triggers only the first wait** (the matched record's `break`): when multiple waits pair with the same record, the later waits' Events are never triggered and end_time stays -1 (tasks silently lost).
4. **`is_matched_record` linear scan**: `dependency_graph.py` does an O(R×M) traversal over matches; large dbs (tens of thousands of tasks) carry a performance risk; maintaining a record→wait reverse index is recommended (also solving #3).
5. **SimConfig unit system and port-key changes**: JSON latency s→**us**, bandwidth B/s→**GBps**, port key int→**"die/port"** string; old configuration files are incompatible (a sample was once synced to `src/plugin/light_performance/sim_config.json`; that file was later deleted with the bandwidth/calibration convergence into the device yaml `bandwidth` section, see section 7.2).
6. **On-chip memory dynamic-sharing semantics change**: the old version did an independent `size / hbm_bandwidth` per task; the new version has Reduce_Inline+Memcpy splitting the on-chip-memory bandwidth when concurrent (a manager with utilization always 1.0); the result figures differ.
7. **The utilization lookup basis `sum_remaining` (Plan C of 2026-12-11)**: the same concurrent group looks up the utilization tier by the sum of remaining data volumes (a total remaining <8MB falls back to the sum of original volumes), aligning with the "channel total data volume" calibration basis; the side effect of the old min_remaining version — small tasks in a group dragging down the large tasks' utilization tier — is eliminated. Known trade-off: after an unequal-volume group shrinks, survivors look up by the remaining sum, one tier lower than under the strict batch basis (the sum of original volumes, Plan A); the calibration owners chose the conservative dynamic structure and accepted this cost. Single-task behavior is identical before and after the change (a single slice completes, and utilization is looked up once by the original volume).
8. **Legacy input sources removed**: task.txt parsing, the AllToAll generator, and the built-in demo were removed from input_builder with the HCCLSIM version; log-replay debugging would need separate restoration.
9. **TopoResolver has no net_type filter**: when one eid has entries of multiple network types, there is no priority rule.
10. **profiling json not implemented** (sub-requirement 5): the current output is a task-graph dump (DOT/JSON/HTML) + text report + Chrome trace; the perf_profiling.json format is the draft of chapter 8.
11. ~~**local_rank fallback convention**: when opDetails.rankId is missing, fall back by `deviceId−1` (following the task.txt path convention); deviceId and rank numbering have no necessary relationship, and the ranktable can make this precise.~~ The peer rank is now resolved by the eid→rank index (RankEidMap main path + ranktable fallback, section 4.8), no longer relying on numbering conventions; the local end still uses opDetails.rankId (cross-checked against the channel leid, section 6.7).
12. ~~**CCU queue parallelism not modeled**: CCU queue chains execute in parallel as independent synthetic streams; the real hardware's queue concurrency resource constraint is not modeled (the checker has a queue-parallelization rework; this plugin's section 6.7 simplified it).~~ **Queue parallelization implemented** (section 7.4.1: assembly-time skeleton/unit splitting + fork/join/attachment extra edges + `#v` virtual streams reused across missions). Still not modeled: the real hardware's queue concurrency ceiling — the virtual stream count is unlimited (checker V3 is likewise unlimited); a per-chip-generation cap can be added later.
13. **The @estimate one-shot channel passes no data_id**: the `plugin run @estimate` special-case branch executes entry directly (`cmd_base_utils.cc:626-663`), bypassing the generic message path's `DumpData` (whose generated `data_id` is currently the fixed value "1234"), so the output directory is named by the run timestamp (section 8.1); if the resident model is adopted later, the data_id semantics can be aligned.
14. **`plugin install @estimate` semantic degradation**: install goes through the `RegisterPlugin` resident launch (fork+pipe); main.py exits after one run at stdin EOF, and the MonitorThread reclaims it — harmless behavior, but inconsistent with install's resident semantics; a true residency would require a stdin command loop (the evolution direction of section 3.2).
15. **Plugin artifacts not in automatic archiving**: `archive.sh` archives only `logs/` and `data/`; the perf_profiling.json and other artifacts under `plugin/light_performance/data/` do not enter the archive directory (the upside: unaffected by the `remove_all("data")` at start); archiving them would require extending archive.sh.
16. **simpy deployment dependency**: the target environment needs simpy preinstalled (no offline wheel distributed with hccl_vm_install); an import failure at main.py startup should produce a clear error and installation hint (section 3.4).
17. ~~**db_reader.py not synced to the v3 collection layout**: the C-side `HcclTaskMetaData` had grown to 188B (3 new `HcclTaskProfInfo` bytes after taskType, section 4.4.1), but `db_reader.py` still decoded per 185B (`TASK_META_LEN=185`, `<BQIQQI16s16s`) — the length gate `len(blob) >= 185` cannot stop a 188B BLOB, and reading a v3-collected db would **misalign all fields** (from commId on). Needs syncing to 188B/`<BBBBQIQQI16s16s` with the three profInfo fields decoded (value ranges/names in section 11.4).~~ **Synced**: `db_reader.py` auto-identifies the v3 (188B/`<BBBBQIQQI16s16s`, the three profInfo fields into `HcclTaskMetaData`) and old v2 (185B) layouts by BLOB length; see the implementation status in section 4.4.1.
18. ~~**JSON task types not consuming profInfo** (narrowed leftover): the trace args' `transport_type`/`link_type` have switched to profInfo-driven and CommProtocol migrated to the new field `protocol` (sections 11.4.2/11.4.3, option a of section 11.1 landed); **the remaining item** was the `task_type` field — still derived from the TaskType enum + jettyId/direction conditions (section 11.2), with a **semantic misalignment** against the collection side's profInfo hcomm op names (e.g. `Ub_Inline_Write` pointing two ways at different tasks, section 11.4.4); switching to `profInfo.profTaskType`-driven enables a one-to-one correspondence with the msprof timeline op names, with the target-state mapping (incl. each value's correspondence to the simulated TaskType) in section 11.4.1.~~ **Landed (all leftovers closed out)**: `Task` gained the `task_name` display name (`task_model.py`; `display_name` = `task_name or task_type.value`), and `graph_builder._add_task` uniformly injects `prof_task_type_name(profInfo.profTaskType)`; the trace event name/`cat` (`report.py export_trace`), `args.task_type` (`to_trace_args`), verbose details, and dump (DOT/JSON/HTML legends) all switched to op names. The internal `TaskType` retired into the latency-model classification (section 11.4.5 #3), with zero changes to latency/pairing/charging. Old v2 BLOBs (profInfo=0xFF) display `Unknown` (same treatment as link/transport); CCU microcode subtasks have no profInfo and fall back to internal names (section 11.3). The misalignment-elimination comparison is the implementation record of section 11.4.4.
19. ~~**WRITE_WITH_NOTIFY (taskType=7) decoding missing**: `db_reader.py`'s `HccLTaskMetaType` IntEnum covered only 0~6; `decode_op_task_meta` raised and dropped 7 (counted as a warning).~~ **Supported (single-task mapping)**: `db_reader.py` decodes `WriteWithNotifyTask` (section 4.4.1) and passes it through as a single task; `graph_builder` maps it to the `WRITE_WITH_NOTIFY` TaskType (trace display name `Write_With_Notify`, section 5.2), **one-to-one** with db tasks; latency = port write-direction bandwidth sharing + a fixed post-write notify record latency (sections 7.3/7.4). **The split strategy is not adopted** (the checker/runner side's "split into [write, NOTIFY_RECORD] sub-tasks" and this plugin's early decoding-boundary split are both abandoned): splitting would break task granularity, making trace/dump/statistics unable to correspond one-to-one with db tasks. The collection side's profInfo = TASK_WRITE_(REDUCE_)WITH_NOTIFY (op names `Write_With_Notify` / `Reduce_With_Notify`; the hcomm source misspells the latter as `Reuce_With_Notify`, see 11.4.5); both profInfo values map to the same `Write_With_Notify` task (isReduce affects only the data_type display).
 20. ~~**SQEs of multiple dispatches of the same mission merged into a single context**: CCU expansion merged all SQEs of the same `(dieId, missionId, queue)` into one dispatch context (a single instruction window [first instStartId, end), a single SQE-args consumption) — violating the checker `IsContiguousCcuSqe`'s "merge only when contiguous" constraint (`task_meta_translator_v3.cc:213-231`). Typical victim scenario: instruction-window wrap-and-resend (head SQE 13 Load SqeArgs + body SQE sent twice, the second pass with new args); under the old implementation the second dispatch: ① the window start was computed from the head SQE, and the tail JMP skipped past the whole data-movement block; ② the SQE args were already exhausted by the first pass, so later Loads read 0 (addresses all 0); ③ the loop counters/Events kept the first pass's state — the second dispatch's Ub/Memcpy/local posts were lost entirely, with the network data volume only 3/10 of the checker's.~~ **Fixed (contiguous-segment splitting)**: split into multiple dispatch contexts by `instStartId`/`instCnt` contiguity (section 6.1), each context replaying its window independently (incl. the Load SqeArgs header) + consuming args independently in order (`GetSqe` semantics); registers/Event bitmaps shared across contexts (`AllRankParamRecorder` semantics); same-queue contexts serial by dispatch order, multi-segment task ids disambiguated by an `_s{ordinal}` suffix (`ccu_graph_builder.expand_ccu_graph`). After the fix, aligned with the checker's single-pass graph stream by stream: records local/remote 54/54, waits local/remote 27/36, Ub 39/39, Memcpy 6/6, network+local data volume 1088MB (ALLGATHER dev1, environment 2333).
      The same-root-cause **wait-node emission deviation** was fixed together: the old implementation split by "one wait node per contributing post" (one wait instruction could yield N nodes, inconsistent with the checker `GenWaitNode`'s "at most 1 local + 1 remote node per instruction" — in this environment, local waits 48 vs 27); now aggregated into a single node (mask = the bit-or of all contributing posts; the first contributing post goes through notify pairing, the rest via extra edges, section 6.4); after the fix, local waits 27/27 aligned.
 21. **Residual gaps of the merged-loop fold pseudo-serialization**: the characteristic-chain resolution of section 6.5.1 covers the merged path's mid-body wait/records (the fold pseudo-serial barrier), but two leftovers: ① the full-expansion fallback path's (`mf > 0`) per-iteration wait/records are real 4KB-granularity handshakes whose inter-iteration overlap is likewise serialized by the queue chain (large node count, not triggered by current samples; not handled for now); ② the **rate** overhead of the per-iteration handshake is not modeled — the fold and the resolution both charge a single occurrence (if the Event engine's throughput is the bottleneck, a dedicated rate model is needed, e.g. evaluating ns/occurrence × on the order of 32768 occurrences).

---

## 11. Master Mapping Table: db Task Types → JSON Artifact Task Types

> This chapter is a type-mapping quick reference answering three questions:
> ① which task types in the JSON artifact the db tasks (the taskType column of `opTask_P_<pid>` tables) ultimately become (sections 11.1, 11.2); ② the correspondence between microcode instructions and JSON task types in CCU mode (section 11.3); ③ the correspondence — and target state — between the collection side's profiling reconciliation info (`HcclTaskProfInfo`) and the JSON display types (section 11.4). Implementation basis: `src/plugin/light_performance/graph_builder.py` (SQE mapping, `_map_tasks`/`_map_transfer`), `src/plugin/light_performance/ccu_graph_builder.py` (CCU instruction mapping, the `transform` family), `src/plugin/light_performance/simulator/task_model.py` (the TaskType enum). Same origin as section 5.2 (SQE mapping + latency model) and section 6.3 (instruction-class mapping), reorganized here by the "db → JSON" correspondence, with a reverse index added.
>
> **profInfo background**: from v3 collection on, the db task's opTaskMeta BLOB carries the `HcclTaskProfInfo` sub-struct (section 4.4.1, single-source-defined in `include/sim_profiling_defs.h`, passed through opaquely by checker/runner); the value ranges and names of its three fields `profTaskType`/`linkType`/`transportType` align one-to-one with hcomm's `TaskParamType`/`DfxLinkType`/`DfxTransportType` — i.e. the msprof timeline op names and the L1 detail linkType/transportType fields. Sections 11.1~11.3 of this chapter describe the **current TaskType implementation** (not yet consuming profInfo), and 11.4 gives the complete mapping of the three fields and the target switching state (todos in section 10.3 #17~#18).

### 11.1 Task-Type Carriers in the JSON Artifacts

The current implementation has three JSON artifact kinds, whose task types all take `TaskType` enum values (string form, `task_model.py:20-26`):

| JSON artifact | Format | Field carrying the task type | Generating module |
|-----------|------|----------------|---------|
| `perf_profiling.json` (main artifact, section 8.1) | Chrome Trace Event | `traceEvents[].name` / `.cat` / `.args.task_type` | `simulator/report.py` (`export_trace`; the event name is the task display name: the profInfo op name, section 11.4) |
| `trace_comm<commId>_iter<opIter>.json` (optional per-operator trace) | Chrome Trace Event | Same as above | Same |
| Task-graph dump `graph_comm<commId>_iter<opIter>_dev<dev>.json` (optional, `--dump-dir`) | `light_perf.graph_dump/2` | `nodes[].type` | `graph_dumper.py` |

> The dump JSON's notify nodes carry `nodes[].mask` when the mask is non-zero (Task.mask of section 7.3), shown in the HTML view's tooltip in sync; the task args of `perf_profiling.json`/trace also contain `mask` (section 7.7).

The complete set of task types appearing in the JSON (7 kinds):

| TaskType value (as presented in JSON) | Latency model | Semantics |
|--------------------------|---------|------|
| `Notify_Record` | Fixed latency (local additionally triggers an Event) | notify set (record / Event post) |
| `Notify_Wait` | Wait for Event / fixed latency | notify wait (wait / Event wait) |
| `Reduce_Inline` | On-chip memory dynamic sharing | Local reduction (computation approximated as movement, section 5.7) |
| `Memcpy` | On-chip memory dynamic sharing | Local copy (on-chip memory, not network) |
| `Ub_Inline_Write` | Fixed latency (same as Notify_Record) | notify inline write (legacy input path only) |
| `Ub_Write_Or_Read` | Port bandwidth sharing (write/read charged independently) | Network data send/receive (both directions of SQE network tasks map uniformly) |
| `Write_With_Notify` | Port write-direction bandwidth sharing + a fixed post-write notify latency | Network write + attached notify (one-to-one with the db's `WRITE_WITH_NOTIFY`, section 5.2) |

> The structured `perf_profiling.json` format (meta/ops arrays) of section 8.3 is a draft; the current main artifact is actually Chrome tracing format (section 10.3 #10); in either format, the task types are the 7 TaskType values above, and this chapter's mapping tables apply to them uniformly.

**Type-related fields in trace args (status and profInfo consumption)**: Task's `to_trace_args` (`task_model.py`) outputs four type-related fields; all four have switched to profInfo-driven (section 10.3 #18 fully landed, section 11.4):

| trace args field | Current source | Status |
|----------------|---------|--------------------------|
| `task_type` | The op name of `profInfo.profTaskType` (`prof_task_type_name`, uniformly filled by `graph_builder._add_task` as `Task.task_name`; `display_name` falls back to the internal TaskType name when empty) | **Landed** (one-to-one with the msprof timeline op names, section 11.4.1; old v2 BLOBs give `Unknown`) |
| `transport_type` | The `profInfo.transportType` name (`ProfTransportTypeName`, section 11.4.3, uniformly filled by `graph_builder._add_task`) | **Landed** |
| `link_type` | The `profInfo.linkType` name (`ProfLinkTypeName`, section 11.4.2, uniformly filled by `graph_builder._add_task`) — **note this and `protocol` (CommProtocol) are two different concepts** | **Landed** (option a: overridden with the DfxLinkType name) |
| `protocol` (new field) | The channel's `CommProtocol` enum name (HCCS/TCP/ROCE/UB_CTP/UB_TP/PCIE/SIO, filled via `graph_builder._resolve_eids` / the CCU `_channel_eids`) | **Landed** (CommProtocol migrated from `link_type`; `N/A` without channel info) |

> The `link_type` override (option a) is implemented: the semantics align with the msprof L1 detail field names, avoiding same-name-different-meaning; the existing CommProtocol information is not lost, moved into the `protocol` field. CCU microcode subtasks are simulator-semantic products without profInfo (section 11.3); their `link_type`/`transport_type` are `N/A`, and `protocol` keeps the channel's CommProtocol name.

### 11.2 SQE Path: Master Table of db taskType → JSON Task-Type Mapping

Forward mapping (db tasks → JSON task display names). The "JSON task type" column is the op name shown in trace/dump (switched to `profInfo.profTaskType`-driven, section 10.3 #18 landed); the "internal TaskType" (the latency-model classification deciding charging/pairing) keeps the determination conditions of 11.2 as-is (jettyId/direction/recordDev), with its correspondence to the op names given by the "simulated TaskType" column of section 11.4.1:

| db taskType (opTask.taskType column) | Condition | JSON task type (op name) | Collection-side profInfo.profTaskType (op name) | Notes |
|----------------------------------|---------|--------------|--------------------------------------|------|
| `NOTIFY_WAIT` (0) | recordDev == this device | `Notify_Wait` | `TASK_NOTIFY_WAIT` → `Notify_Wait` ✓ | Local wait: participates in first-come-first-served pairing (section 5.4), waits for an Event |
| `NOTIFY_WAIT` (0) | recordDev != this device | `Notify_Wait` | `TASK_NOTIFY_WAIT` → `Notify_Wait` ✓ | Cross-rank wait: node kept unpaired, src≠dst → fixed `remote_wait_delay` |
| `NOTIFY_RECORD` (1) | waitDev == this device (SDMA/local notify) | `Notify_Record` | `TASK_NOTIFY_RECORD` → `Notify_Record` ✓ | Local record: participates in pairing, triggers an Event |
| `NOTIFY_RECORD` (1) | waitDev != this device (SDMA/local notify) | `Notify_Record` | `TASK_NOTIFY_RECORD` → `Notify_Record` ✓ | Cross-rank post: node kept unpaired, src≠dst → fixed `remote_record_delay` |
| `NOTIFY_RECORD` (1) | UBDMA WQE `inlineEn==1` (notify inline write) | `Ub_Inline_Write` | `TASK_UB_INLINE_WRITE` → `Ub_Inline_Write` ✓ | notify inline write (name restored, section 11.4.4); internal TaskType stays Notify_Record (fixed record latency) |
| `REDUCE` (2) | jettyId == INVALID | `Reduce_Inline` | `TASK_REDUCE_INLINE` → `Reduce_Inline` ✓ | Local reduction: on-chip memory dynamic-sharing charging |
| `REDUCE (2)` | jettyId valid + write direction | `Ub_Reduce_Inline` | `TASK_UB_REDUCE_INLINE` → `Ub_Reduce_Inline` ✓ | Network-reduction approximation (section 5.7); internal TaskType = Ub_Inline_Write, port write-direction charging |
| `REDUCE` (2) | jettyId valid + read direction | `Ub_Reduce_Inline` | `TASK_UB_REDUCE_INLINE` → `Ub_Reduce_Inline` ✓ | Same as above; internal TaskType = Ub_Write_Or_Read, read-direction charging |
| `MEM_CPY` (3) | jettyId == INVALID (same device) | `Memcpy` | `TASK_SDMA` → `Memcpy` ✓ | Local copy: on-chip memory dynamic-sharing charging; profInfo.linkType = ONCHIP |
| `MEM_CPY` (3) | jettyId == INVALID (cross-device SDMA SQE) | `Memcpy` | `TASK_SDMA` → `Memcpy` ✓ | Cross-chip SDMA movement; likewise Memcpy, the difference expressed by profInfo.linkType = PCIE / transportType = SDMA (section 11.4) |
| `MEM_CPY` (3) | jettyId valid + write direction | `Ub_Write_Or_Read` | `TASK_UB` → `Ub_Write_Or_Read` ✓ | Network send (the direction is not encoded in the type name, expressed by direction/is_write); internal TaskType = Ub_Inline_Write |
| `MEM_CPY` (3) | jettyId valid + read direction | `Ub_Write_Or_Read` | `TASK_UB` → `Ub_Write_Or_Read` ✓ | Network receive; internal TaskType = Ub_Write_Or_Read |
| `WRITE_WITH_NOTIFY` (7) | Always write direction (no direction inference, section 5.5) | `Write_With_Notify` (single task, not split); with `udfFlag==1`, `Reduce_With_Notify` | `TASK_WRITE_WITH_NOTIFY` → `Write_With_Notify`; with `udfFlag==1`, `TASK_WRITE_REDUCE_WITH_NOTIFY` → `Reduce_With_Notify` (the hcomm source misspells it `Reuce_With_Notify`, section 11.4.5) | Write + notify combined task (`WriteWithNotifyTask`, section 4.4.1): port write-direction bandwidth sharing + a fixed post-write notify record latency; both profInfo values map to the same internal WRITE_WITH_NOTIFY (same latency model; display name and isReduce distinguish) |
| `CCU_GRAPH` (4) | — | (placeholder, not directly produced) | `TASK_CCU` → `Ccu` | Expanded into a CCU subgraph; the final products are in section 11.3 |
| `AIV_GRAPH` (5) | — | (placeholder, expanded into a swimlane subgraph, section 12.6) | `TASK_AIV` → `AivKernel` | Expansion products classified by the internal latency model (Memcpy/Reduce_Inline/Notify_*), display names prefixed `Aiv*` (section 12.6) |
| `SYNC_STREAM` (6) | — | None (skipped) | `UNKNOWN` → `Unknown` | A host-side stream sync point, not a device-side task (section 5.6); hcomm profiling has no corresponding type |

> Cross-rank determination (waitDev/recordDev) is in section 4.6; network direction determination (write/read) is in section 5.5.

Reverse index (JSON task display names ← all sources, incl. the CCU path and the profInfo dimension; SQE-path display names = profInfo op names, CCU-path display names = internal TaskType names, section 11.3):

| JSON task display name | SQE source (db taskType) | Collection-side profInfo source (op name) | CCU source (microcode instructions, section 11.3) |
|--------------|------------------------|------------------------------|------------------------------|
| `Notify_Record` | `NOTIFY_RECORD` (1), local/cross-rank (SDMA/local notify) | `Notify_Record` (TASK_NOTIFY_RECORD ✓) | SetCKE/SetCKBit local posts; the embedded `setCKE` fields of TRANS/REDUCE/LOAD-class instructions (A6 LOAD class also carries them); cross-rank setting/notification (A5 Sync-family setRmtCKE; A6 TransMem notify/0x1A atomic, SyncWtX notify, SyncAtx — remote approximation); subgraph attachment launch-record / completion-record |
| `Notify_Wait` | `NOTIFY_WAIT` (0), local/cross-rank | `Notify_Wait` ✓ | The embedded `waitCKE` fields of various instructions; ClearCKE; the A6 standalone Wait instruction (Variable-value compare, unsatisfied → remote wait); subgraph attachment completion-wait / launch-wait |
| `Reduce_Inline` | `REDUCE` (2), jettyId invalid | `Reduce_Inline` ✓ | REDUCE-class instructions (msId lists all local) |
| `Memcpy` | `MEM_CPY` (3), jettyId invalid (incl. cross-chip SDMA) | `Memcpy` ✓ | TRANS local-movement instructions (A5 4 codes: 0x0/0x2/0x5/0xA; A6 4 codes: 0x0/0x2/0x5/0x6) |
| `Ub_Inline_Write` | `NOTIFY_RECORD` (1) + `inlineEn==1` (notify inline write) | `Ub_Inline_Write` (TASK_UB_INLINE_WRITE ✓, name restored) | — (CCU network movements map uniformly to `Ub_Write_Or_Read`, 11.3.1) |
| `Ub_Write_Or_Read` | `MEM_CPY` (3) / `REDUCE` (2), jettyId valid (write/read direction) | `Ub_Write_Or_Read` (TASK_UB ✓, direction expressed by direction/is_write) | TRANS network-movement instructions (A5 write-role 3 codes: 0x3/0x7/0x9, read-role 4 codes: 0x1/0x4/0x6/0x8; A6 unified TransMem 0x10: dmaOpCode 3/5=write, 6=read, incl. udfEnable network-reduction approximation); REDUCE class incl. remote CcuBuffer |
| `Ub_Reduce_Inline` | `REDUCE` (2), jettyId valid (network reduction) | `Ub_Reduce_Inline` (TASK_UB_REDUCE_INLINE ✓) | — |
| `Write_With_Notify` | `WRITE_WITH_NOTIFY` (7), isReduce=0 | `Write_With_Notify` (TASK_WRITE_WITH_NOTIFY ✓) | — |
| `Reduce_With_Notify` | `WRITE_WITH_NOTIFY` (7), udfFlag==1 | `Reduce_With_Notify` (TASK_WRITE_REDUCE_WITH_NOTIFY ✓) | — |

### 11.3 CCU Path: Microcode Instructions → JSON Task-Type Mapping

A `CCU_GRAPH` (4) SQE in the db is itself only a placeholder (`CcuPlaceholder`, section 6.1); the final JSON tasks come from interpreting the microcode in the `ccuInstrRes` instruction space (chapter 6). **Both generations' instruction sets — A5 (V1, Ascend950, devType=6) and A6 (V2, Ascend960, devType=8) — are implemented** (selected by `opDetails.devType`; other devTypes fall back to A5): the A5 master table is in section 11.3.1, the A6 master table in section 11.3.3.

> profInfo correspondence: the CCU placeholder SQE's `HcclTaskProfInfo` is wholly `TASK_CCU`→`Ccu` (linkType/transportType UNKNOWN; microcode has no link dimension). The expanded microcode subtasks (`Memcpy`/`Ub_Write_Or_Read`/`Notify_*` etc.) are simulator semantic products with **no corresponding ProfTaskParamType**, and their display names fall back to internal TaskType names (the established trade-off when implementing section 10.3 #18, section 11.4.4); on the msprof side, CCU tasks express equivalent-granularity information via microcode-level details (`CcuProfilingInfo`: the CCU_TASK/WAITCKE/LOOPGROUP kinds, reported with TASK_CCU), with the whole SQE's `Ccu` as the alignment anchor in reconciliation.

#### 11.3.1 A5 Instruction Master Table (instruction → JSON task type)

A microcode instruction = a 2B header (type: 4-bit class + code: 11-bit instruction code, section 6.2) + a 30B payload:

| Instruction class (type) | Instruction (code) | JSON task type | Notes |
|----------------|------------|--------------|------|
| LOAD (0x0) | LoadSqeArgsToGSA (0x0), LoadSqeArgsToXn (0x1), LoadImdToGSA (0x2), LoadImdToXn (0x3), LoadGsaXn (0x4), LoadGsaGsa (0x5), LoadXx (0x6) | **None** (no nodes generated) | Only reads/writes the register model (xn/gsa), supplying later instructions with lengths, loop counters, etc. |
| CTRL (0x1) | SetCKE (0x2) | `Notify_Record` | Local Event post (ckeId as notify_id, ckeMask as mask, src=dst=local); the embedded `waitCKE` field can additionally produce `Notify_Wait` |
| CTRL (0x1) | ClearCKE (0x4) | `Notify_Wait` | wait semantics (the embedded `waitCKE` field); the clear action itself produces no node |
| CTRL (0x1) | Loop (0x0) | **None** | Must be triggered by a LoopGroup; appearing alone is anomalous — warn and skip |
| CTRL (0x1) | LoopGroup (0x1) | (no direct nodes) | Loop control: merges/expands the loop body (section 6.5); the in-body instructions map per this table; under the merged path, data-task size × total iterations, and the emitted tasks carry loop_cnt (post-expansion loop count) / loop_iter_cnt (a single loop's own iteration count), with total iterations = the product of the two |
| CTRL (0x1) | Jmp (0x5) | **None** | Conditional jump: when `Xn[conditionXnId] != expectData`, the pc jumps to the instruction pointed to by `Xn[dstInstrXnId]` (checker `TransformJmpInstrA5` semantics; the target is limited to the current instruction window, out-of-range warns and passes through); inside loop bodies it passes through (the merge pre-checks already reject bodies containing JMP); guarded by a step budget against backward-jump infinite loops |
| TRANS (0x2) | LocMemToLocMs (0x0), LocMsToLocMem (0x2), LocMsToLocMs (0x5), LocMemToLocMem (0xA) | `Memcpy` (src/dst_buf_type marking mem/ms) | Local movements (LOCAL_COPY role, section 6.3.2), on-chip memory dynamic sharing |
| TRANS (0x2) | LocMsToRmtMem (0x3), LocMemToRmtMem (0x9), LocMsToRmtMs (0x7), RmtMemToLocMs (0x1), RmtMsToLocMem (0x4), RmtMsToLocMs (0x6), RmtMemToLocMem (0x8) | `Ub_Write_Or_Read` (is_write distinguishing direction; src/dst_buf_type marking mem/ms) | Cross-die/cross-card movements (write/read roles, unified type, section 6.3.2); the peer rank resolved via the channel's reid → the eid→rank index (sections 4.8/6.7) |
| TRANS (0x2) | SyncCKE (0xB), SyncGSA (0xC), SyncXN (0xD) | Local post part → `Notify_Record`; remote post part → `Notify_Record` (remote, unpaired) | The remote-setting fields (SyncCKE's `rmtCKEId/locCKEMask`, SyncGSA/SyncXN's `setRmtCKEId/setRmtCKEMask`) generate remote record nodes (src=local, dst=INVALID → fixed `remote_record_delay`, not registered in local accounting), counted in `remote_posts` (section 6.6); SyncGSA/SyncXN carrying a second remote post likewise generates; the embedded `waitCKE` can produce `Notify_Wait` |
| REDUCE (0x3) | Add (0x0), Max (0x1), Min (0x2) | `Reduce_Inline` | Reduction computation approximated as movement (section 5.7); CcuBuffer is always a rank-local buffer (the msId high bits are addressing encoding only, section 6.3.2), charged as local on-chip memory |
| (subgraph attachment) | — (synthesized at graph-construction time, not microcode) | None (no task nodes produced) | Attachment dependencies are all expressed via extra edges (section 7.4.1): entry edges SQE predecessor → skeleton head / pre-skeleton unit head, exit edges mission completion set → SQE successor; no nodes are conjured into the task graph |

#### 11.3.2 Embedded Synchronization Fields (common across instructions)

The payloads of TRANS / REDUCE / SetCKE / Sync-class instructions generally carry synchronization fields, **additionally producing** JSON tasks on top of the main semantics:

| Payload field | JSON task type | Behavior |
|---------|--------------|------|
| `waitCKEId` / `waitCKEMask` | `Notify_Wait` | With the bits already satisfied, pairs with the local post accounting (aggregated into a single node: mask = the bit-or of the consumed bits of all contributing posts; the first post add_match, the rest extra edges, section 10.3 #20); with insufficient bits: the top-level instruction blocks this queue (after stall detection discovers it, a remote wait node is generated and the rest of the instruction replayed, `remote_waits`); inside loop bodies blocking is impossible, so a remote wait node is generated directly and execution continues |
| `setCKEId` / `setCKEMask` | `Notify_Record` | Local Event post, registered in the seen_post accounting (section 6.4) |
| The `clearType` bit / SetCKE's clear flag | None (register bit clearing only) | Clears the bits after the wait completes; produces no node |

> Hence one TRANS instruction can produce 1 data-movement task (`Memcpy`/`Ub_Write_Or_Read`), plus — per its embedded fields — several `Notify_Wait`s (paired per bit, 0..n) and 1 `Notify_Record`. Under a merged loop (section 6.5), each slot likewise keeps the wait/set tasks; only the data tasks fold into size × total iterations.
>
> **A6 differences**: the embedded `waitCKE` exists only in SetCKBit/ClearCKE (CTRL class); local TRANS/REDUCE and the TransMem/Sync classes carry only the tail `setCKEId/setCKEMask` (@26/28, additionally producing `Notify_Record`); waiting semantics are borne by the standalone Wait instruction (Variable-value comparison).

#### 11.3.3 A6 (Ascend960) Instruction Master Table (instruction → JSON task type)

devType=960 (`DEV_TYPE_960`) corresponds to the V2/A6 instruction set, **implemented** (ported from the checker's `ccu_task_transform_instruct_a6_v3.cc`; the interpreter `_MissionContextA6`). A microcode instruction = a 2B header (isomorphic with A5) + a 30B V2 payload (the CcuV2 struct of `ccu_microcode_v1.h`, pack(1)); register numbers generally go through `GetXnId` (the bit15 addressing mode, section 6.4).

| Instruction class (type) | Instruction (code) | JSON task type | Notes |
|----------------|------------|--------------|------|
| LOAD (0x0) | LoadSqeArgsToX (0x1), LoadImdToX (0x2), LoadX (0x6), StoreX (0x7), ClearX (0x8), Nop (0x9), arithmetic Add (0xD)/Sub (0xE)/Mul (0xF)/And (0x10)/Or (0x11)/Not (0x12)/Xor (0x13)/Shl (0x14)/Shr (0x15)/Popcnt (0x16) | Data plane **none**; with `setCKEMask != 0`, additionally `Notify_Record` | Unified Variable register reads/writes (no Address): SQE args consumed in order (section 6.1), immediate loads, indirect reads/writes (LoadX/StoreX; oMode 0 = immediate offset / 1 = register offset), range zeroing (ClearX), 64-bit wraparound arithmetic (Mul takes the low 32 bits of the product, shift amounts truncated at 0x3F, Shl/Shr supporting logical/arithmetic/rotating forms); all but Nop carry the tail setCKE field (checker `ProcessSetMask`; a non-zero mask → a local post node) |
| LOAD (0x0) | Load (0xA), Store (0xB) | Data plane **none**; setCKE additionally `Notify_Record` | On-chip memory ↔ Variable data plane: on-chip memory contents are not modeled (the checker reads/writes data via AllRankParamRecorder), registers are not backfilled, a warning is kept; only the synchronization semantics are kept |
| CTRL (0x1) | SetCKBit (0x2) | `Notify_Record` (+ the embedded `waitCKE` additionally `Notify_Wait`) | wait → local post → with clearType==1, clears the wait bits (the checker supports only clearType=1; otherwise warn and skip the clearing) |
| CTRL (0x1) | ClearCKE (0x4) | `Notify_Wait` (embedded `waitCKE`) | After the wait, clears the consumed wait bits per the checker's `ClearWaitMask` semantics; `clearMask != 0` is a checker-unsupported scenario (warn + leniently clear the target bits) |
| CTRL (0x1) | Loop (0x0) | **None** | Must be triggered by a LoopGroup; appearing alone warns and skips. `mode==1` conditional Loop: expanded only when `wishCKEBit == Xp.loopCtxId + 1024` hits (section 6.5) |
| CTRL (0x1) | LoopGroup (0x1) | (no direct nodes) | Loop control: parameters from the Variable/Xm/Xp triple (loopInsCnt:10/expandOffset:9/expandCnt:9 etc., section 6.5); merging/expansion as in A5 (the merge checks include the A6 additions: wait Event IDs not reused, iteration counts/lengths/channels consistent across expansions); illegal configuration (loopInsCnt>512 etc.) warns and skips |
| CTRL (0x1) | Jmp (0x5) | **None** | Conditional jump: conditionType 0~5 (==/!=/>/>=/</<=), ≥6 unconditional; jumpMode 0 = relative to pc (mod 0x10000) / 1 = absolute instruction number, the target taken from `Xn[relTarInstrXnId]`; limited to the current instruction window, out-of-range warns and passes through; inside loop bodies passes through; a step budget guards against infinite loops |
| CTRL (0x1) | Wait (0x7) | When unsatisfied, remote `Notify_Wait` | Variable-value compare-and-spin (conditionType as in Jmp, defaulting to equals): satisfied passes through with no node; unsatisfied = depends on the peer's remote register write → at top level resolved via stall handling / inside loop bodies generating a remote wait node directly (fixed `remote_wait_delay`, task id labeled `xwt`, counted in `remote_waits`) |
| CTRL (0x1) | Fence (0x8) | **None** | Unsupported by the checker (errors out); here warns and passes through (ordering is naturally guaranteed under the queue-serial model) |
| TRANS (0x2) | TransLocMemToLocMS (0x0), TransLocMSToLocMem (0x2), TransLocMSToLocMS (0x5), TransLocMemToLocMem (0x6) | `Memcpy` (src/dst_buf_type marking mem/ms) | Local movements (length `Variable[GetXnId(xlId)]`); no embedded waitCKE; the tail setCKE additionally produces `Notify_Record` |
| TRANS (0x2) | TransMem (0x10) | `Ub_Write_Or_Read` (dmaOpCode 3/5=write, 6=read); notify/atomic → remote `Notify_Record` | Unified network movement: channel = the register value `Variable[GetXnId(xcId)]` → peer rank/eid resolution as in A5 (sections 4.8/6.7); with `msIdMode==1`, the write source / read destination is the local CcuBuffer (buf_type=ms); dmaOpCode 5's post-write notify and 0x1A remote atomic counter (no data plane) approximated as remote records (mask = the notification value's low 16 bits); `udfEnable` network reduction charged as an ordinary UB movement (the section 5.7 approximation); 0x19 and other dmaOpCodes / `udfType != 0` warn and skip the data plane (the setCKE post still executes) |
| TRANS (0x2) | SyncXnWtx (0xD), SyncAtx (0xE) | Remote `Notify_Record` (approximation); SyncAtx additionally has setCKE → local `Notify_Record` | Cross-rank register synchronization: SyncWtX's `notifyValid==1` notify and SyncAtx's atomic write approximated as remote records (the remote target type is unresolvable single-rank, section 6.6); the main value synchronization is a remote register write with no node built (same treatment as A5's SyncXn); SyncWtX's tail setCKE field is not consumed by the checker (no local post); an unresolvable channel warns and skips (`eid_unresolved`) |
| REDUCE (0x3) | ReduceAdd (0x0), ReduceMax (0x1), ReduceMin (0x2) | `Reduce_Inline` | Local CcuBuffer batch reduction (msId[8] list + the `Variable[XnIdLength]` length); no embedded waitCKE; the tail setCKE additionally produces `Notify_Record`; CcuBuffer is always charged as local on-chip memory (section 6.3.2) |
| (subgraph attachment) | — (synthesized at graph-construction time, not microcode) | None (no task nodes produced) | Same as A5 (extra-edge attachment in section 7.4.1) |

> The established deviations of A6 from the checker (the on-chip-memory data plane, remote target type resolution, lenient degradation of checker error scenarios, etc.) are summarized in the `_MissionContextA6` class docstring and the comparison table of section 6.7; the framework mechanisms — loop merging/pipeline concurrency restoration (sections 6.5/6.5.1), queue parallelization (section 7.4.1), SQE merging and stall resolution (sections 6.1/6.6) — are shared by both generations.

---

### 11.4 HcclTaskProfInfo Three-Field Mapping (profInfo → JSON Display)

From v3 collection on, db tasks carry `HcclTaskProfInfo` (section 4.4.1, single-source definition in `include/sim_profiling_defs.h`). This section gives the complete "value → enum → JSON display string" mapping for the three fields and each value's correspondence with the simulated TaskType (latency-model classification, section 7.3); the C++ name functions (`ProfTaskParamTypeName`/`ProfLinkTypeName`/`ProfTransportTypeName`) are the single authoritative source of the display strings.

> **Implementation status**: all four fields `task_type`/`transport_type`/`link_type`/`protocol` have landed per this section's mapping (the Python-side display-name mappings live in `db_reader.py`'s `PROF_*_NAMES`, character-for-character identical to the C++ name functions, section 11.4.5; uniformly filled by `graph_builder._add_task` — `task_type` via `Task.task_name`/`display_name`, the wrap-up of section 10.3 #18).

#### 11.4.1 profTaskType (ProfTaskParamType, 0~22 → msprof timeline op names)

This table supplements each value's correspondence with the simulated TaskType (`task_model.py`, latency-model classification) — previously db tasks were matched to simulated task types via the db taskType column (section 11.2); after profInfo consumption, this table's `profTaskType → simulated TaskType` serves as the second matching dimension (the determination conditions are unchanged; rows where the same db taskType branches into different TaskTypes by jettyId/direction are annotated):

| Value | Enum | JSON display string (op name) | Simulated TaskType (latency-model class) | light_perf occurrence scenario |
|---|---|---|---|---|
| 0 | TASK_SDMA | `Memcpy` | `Memcpy` (jettyId invalid, on-chip-memory charging) / `Ub_Inline_Write`·`Ub_Write_Or_Read` (jettyId valid by direction, port charging) | Local copy, cross-die SDMA SQE (distinguished by linkType, 11.4.2) ✓ |
| 1 | TASK_RDMA | `RDMASend` | `Memcpy` (jettyId invalid, on-chip-memory charging approximation) | DPU host ibv plain read/write (`RDMASend`, same treatment as hcomm UbMemTransport::Write/Read) ✓ |
| 2 | TASK_REDUCE_INLINE | `Reduce_Inline` | `Reduce_Inline` (jettyId invalid, on-chip-memory charging) / `Ub_Inline_Write`·`Ub_Write_Or_Read` (network approximation, section 5.7, port charging) | Local reduction ✓ |
| 3 | TASK_REDUCE_TBE | `Reduce_TBE` | — (does not occur) | 910-generation reserved, does not occur |
| 4 | TASK_NOTIFY_RECORD | `Notify_Record` | `Notify_Record` | SDMA/local notify record ✓ |
| 5 | TASK_NOTIFY_WAIT | `Notify_Wait` | `Notify_Wait` | notify wait ✓ |
| 6/7 | TASK_SEND_NOTIFY / TASK_SEND_PAYLOAD | `Send_Notify` / `Send_Payload` | — (does not occur) | hcomm reserved, does not occur |
| 8 | TASK_WRITE_WITH_NOTIFY | `Write_With_Notify` | `Write_With_Notify` | WRITE_WITH_NOTIFY (7) whole task (single-task mapping, supported as section 10.3 #19) ✓ |
| 9 | TASK_WRITE_REDUCE_WITH_NOTIFY | `Reduce_With_Notify` (tool-side corrected spelling; the hcomm source/msprof misspell it `Reuce_With_Notify`, section 11.4.5) | `Write_With_Notify` (isReduce=1 reduction-write payload, data_type distinguishes the display) | WRITE_WITH_NOTIFY (7) isReduce=1 |
| 10 | TASK_CCU | `Ccu` | (the CCU placeholder SQE as a whole, expanded into the chapter-6 subgraph, section 11.3) | CCU placeholder SQE ✓ |
| 11/12 | TASK_AICPU_KERNEL / TASK_AICPU_REDUCE | `AicpuKernel` / `Aicpu_Reduce` | — (not consumed) | AICPU kernel launch (via the device process; currently no collection landing point/not consumed) |
| 13 | TASK_AIV | `AivKernel` | (the placeholder SQE as a whole, expanded into the section-12.6 swimlane subgraph) | AIV kernel launch placeholder (taskType=5, taskData=launchIdx) ✓ |
| 14 | TASK_UB_INLINE_WRITE | `Ub_Inline_Write` | `Notify_Record` (notify fixed record latency; display name returned to the op name ✓) | UBDMA `inlineEn==1` notify inline write |
| 15 | TASK_UB_REDUCE_INLINE | `Ub_Reduce_Inline` | `Ub_Inline_Write` (write) / `Ub_Write_Or_Read` (read) (network reduction approximation, port charging) | UBDMA `udfFlag==1` network reduction |
| 16 | TASK_UB | `Ub_Write_Or_Read` | `Ub_Inline_Write` (write direction) / `Ub_Write_Or_Read` (read direction) (direction expressed by direction/is_write) | UBDMA plain read/write WQE (write/read both directions, same value) |
| 17~22 | TASK_DPU_KERNEL / THREAD_FENCE / CHANNEL_FENCE / INLINE_WRITE / NOTIFY_WAIT / WRITE_WITH_NOTIFY | `DpuKernel` / `Dpu_ThreadFence` / `Dpu_ChannelFence` / `Dpu_Notify_Record` / `Dpu_Notify_Wait` / `Dpu_Write_With_Notify` | `Dpu_Notify_Record`→`Notify_Record`, `Dpu_Notify_Wait`→`Notify_Wait` (cross-rank fixed latency), `Dpu_Write_With_Notify`→`Write_With_Notify` (single-task port charging, section 11.4.6); `DpuKernel`/Fence classes are not produced by the current collection path | host CPU RoCE (ibv_dpu_stub) tasks ✓ (section 11.4.6) |
| 0xFF | UNKNOWN | `Unknown` | — (SYNC_STREAM etc. already skipped, no nodes) | SYNC_STREAM, level1 channel-API tasks, old v2 BLOBs and other unannotated sources |

> `task_type` has switched to op names (the wrap-up of section 10.3 #18); this table's "simulated TaskType" column now serves as the internal latency-model classification index (section 11.4.5 #3); the ✓ rows have op names identical to the TaskType values.
> After SQE batch merging (section 5.1.1), a merged task's op name and link/transport take the profInfo of the batch's **last** data task (description follows the last task, length is the whole batch's sum); v3 and earlier BLOBs have no sqeGroupId and are not merged, displayed task by task.

#### 11.4.2 linkType (ProfLinkType, 0~9 → hcomm DfxLinkType enum names)

| Value | Enum | JSON display string | light_perf occurrence scenario |
|---|---|---|---|
| 0 | LINK_ONCHIP | `ONCHIP` | Local Memcpy/Reduce_Inline/Notify_* |
| 1 | LINK_HCCS | `HCCS` | Reserved (not produced by the current collection path) |
| 2 | LINK_PCIE | `PCIE` | Cross-die SDMA SQE (same-device determined as local ONCHIP, the collection rule of section 4.4.1) |
| 3 | LINK_ROCE | `ROCE` | host CPU RoCE (DPU, ibv_dpu_stub) tasks ✓ (section 11.4.6) |
| 4/5/6 | LINK_SIO / HCCS_SW / STANDARD_ROCE | `SIO` / `HCCS_SW` / `STANDARD_ROCE` | Reserved |
| 7 | LINK_UB | `UB` | Network tasks (the whole UBDMA WQE class) |
| 8 | LINK_UBoE | `UBoE` | UBoE channels (collection does not yet distinguish UB/UBoE; does not occur for now) |
| 9 | LINK_RESERVED | `RESERVED` | Reserved |
| 0xFF | UNKNOWN | `Unknown` | CCU/AIV/SYNC_STREAM, level1 channel-API tasks |

> **Implementation status**: trace args' `link_type` field is filled per this table (`prof_link_type_name`, uniformly injected by `graph_builder._add_task`, option a of section 11.1); this table and the `CommProtocol` channel protocol (HCCS/TCP/ROCE/UB_CTP/UB_TP/PCIE/SIO) carried by the original `link_type` are **two different concepts**: CommProtocol describes the channel link-establishment protocol, DfxLinkType describes the task execution link (the profiling dimension). The CommProtocol names have been migrated to the `protocol` field (`N/A` when there is no channel info).

#### 11.4.3 transportType (ProfTransportType, 0~4 → the msprof L1 detail transportType value range)

| Value | Enum | JSON display string | light_perf occurrence scenario |
|---|---|---|---|
| 0 | TRANSPORT_SDMA | `SDMA` | Cross-die SDMA SQE |
| 1 | TRANSPORT_RDMA | `RDMA` | Reserved (910-generation RDMA semantics) |
| 2 | TRANSPORT_LOCAL | `LOCAL` | Local tasks (Memcpy/Reduce_Inline/Notify_*) |
| 3 | TRANSPORT_UB | `UB` | Network tasks (**latency-model anchor**: port bandwidth-sharing charging, section 5.5) |
| 4 | TRANSPORT_ROCE | `ROCE` | host CPU RoCE (DPU, ibv_dpu_stub) tasks ✓ (section 11.4.6) |
| 0xFF | UNKNOWN | `Unknown` | Unannotated tasks |

> **Implementation status**: trace args' `transport_type` field is filled per this table
> (`prof_transport_type_name`, uniformly injected by `graph_builder._add_task`).
> The local/cross-die difference of same-named `Memcpy` tasks is expressed by linkType+transportType:
> ONCHIP+LOCAL (local) vs PCIE+SDMA (cross-die) — trace args can now losslessly distinguish these
> two task classes that were previously indistinguishable in the JSON.

#### 11.4.4 The Ub_Inline_Write Bidirectional Semantic Misalignment and the Switch Implementation Record

**Historical problem**: before the switch, the JSON's `Ub_Inline_Write` (network write-direction send) and hcomm profiling's `Ub_Inline_Write` (TASK_UB_INLINE_WRITE, notify inline write) **referred to different tasks**, and were mutually cross-misaligned:

| Task (collection semantics) | db taskType | ProfTaskParamType (op name) | Pre-switch JSON type |
|---|---|---|---|
| UBDMA plain write WQE (network send, write direction) | MEM_CPY (3) | `TASK_UB` → `Ub_Write_Or_Read` | `Ub_Inline_Write` ← name misaligned |
| UBDMA network reduction (write/read direction) | REDUCE (2) | `TASK_UB_REDUCE_INLINE` → `Ub_Reduce_Inline` | `Ub_Inline_Write` / `Ub_Write_Or_Read` ← name misaligned |
| UBDMA inline write notify (`inlineEn==1`) | NOTIFY_RECORD (1) | `TASK_UB_INLINE_WRITE` → `Ub_Inline_Write` | `Notify_Record` ← name misaligned |

**Implemented (the wrap-up of section 10.3 #18)** — the trace/dump display names are switched to the op names of `profInfo.profTaskType` (`Task.task_name`, uniformly injected by `graph_builder._add_task`), and all three misalignments are eliminated:
1. Network data tasks (TASK_UB) write/read uniformly display `Ub_Write_Or_Read`; **the direction is no longer encoded in the type name**, expressed by trace args' existing `direction` (write/read) and `is_write` fields — the latency model is unchanged, still charged separately by port write/read-direction bandwidth sharing (section 5.5).
2. The `Ub_Inline_Write` name is **returned** to the notify inline write task (db taskType=NOTIFY_RECORD + inlineEn==1), one-to-one with the msprof timeline.
3. Network reduction displays `Ub_Reduce_Inline` (TASK_UB_REDUCE_INLINE), keeping the reduction semantics recognizable.
4. `Notify_Record`/`Notify_Wait`/`Reduce_Inline`/`Memcpy` were already identical to the op names; the switch made no change to them (`Memcpy` corresponds to TASK_SDMA).

**Implementation trade-offs (established decisions)**:
- Old v2 BLOBs (no profInfo, profTaskType=0xFF) display `Unknown` — the same treatment as the v2 behavior of `link_type`/`transport_type` (strict semantics, no internal-name fallback).
- CCU microcode subtasks (section 11.3) have no profInfo, and their display names fall back to the internal TaskType names — simulator semantic products have no reconciliation need; the status quo is kept (network movements uniformly `Ub_Write_Or_Read`, direction expressed by `direction`/`is_write`, section 11.3.1).
- The internal `TaskType` enum retires into the latency-model classification (section 11.4.5 #3), with zero changes to simulation/pairing/charging.

#### 11.4.5 String Consistency Conventions (the Reconciliation Basis)

1. **The Python-side display strings must be character-for-character identical to the outputs of the three C++ name functions**
   (the `sim_profiling_defs.h` single source), including hcomm's existing spellings in the source
   (`Ub_Write_Or_Read`, `Dpu_Notify_Record`, etc.) — this is the basis for field-by-field reconciliation
   with the msprof timeline / L1 details.
   **The sole exception**: the op name of `TASK_WRITE_REDUCE_WITH_NOTIFY` is unified on the tool side
   to the corrected spelling `Reduce_With_Notify` (both occurrences in the hcomm source are misspelled
   `Reuce_With_Notify`: `profiling_common.h:42` and `dfx_profiling_handler_lite.cc:67`; the msprof raw
   data displays the misspelled version); when cross-system reconciliation encounters that string, a
   `Reuce_With_Notify ↔ Reduce_With_Notify` difference mapping is needed.
2. Field-level trace args switches (**all landed**, the wrap-up of section 10.3 #18):
   `transport_type` ← the transportType name, `link_type` ← the linkType name
   (uniformly injected by `graph_builder._add_task`, the value-range tables in 11.4.2/11.4.3),
   CommProtocol migrated to the new field `protocol` (option a, section 11.1);
   `task_type` ← the profTaskType op name
   (`Task.task_name`/`display_name`, the implementation record of section 11.4.4).
3. The `TaskType` enum has retired into the internal latency-model classification (`task_name` bears
   the display duty); the trace event names (`traceEvents[].name`) and `args.task_type` have both
   switched to op names; CCU microcode subtasks/CLI input have no profInfo, and `display_name`
   falls back to the internal names.

#### 11.4.6 DPU (host CPU RoCE) Task Collection and Merging

The ibv interception tasks of the host DPU transport (hcomm `HostCpuRoceChannel`, the cross-node path of pod networking) in `ibv_dpu_stub.cc` previously had no profInfo annotation (displayed `Unknown`), WriteWithNotify split into two tasks, and the peer resolution looped back to the local end. This section is the alignment implementation record for that path.

**profInfo annotation** (aligned with hcomm's `host_cpu_roce_channel.cc` DFX conventions; link/transport always ROCE/ROCE):

| ibv operation | db taskType | profTaskType (op name) |
|---|---|---|
| Pure imm notify (len=0 WRITE_WITH_IMM / hybrid) | NOTIFY_RECORD | `TASK_DPU_INLINE_WRITE` → `Dpu_Notify_Record` |
| Write+imm (len>0 WRITE_WITH_IMM) | **WRITE_WITH_NOTIFY (7) single task** | `TASK_DPU_WRITE_WITH_NOTIFY` → `Dpu_Write_With_Notify` |
| Plain RDMA write/read (no imm) | MEM_CPY | `TASK_RDMA` → `RDMASend` (aligned with the hcomm `UbMemTransport::Write/Read` precedent) |
| poll_cq pairing | NOTIFY_WAIT | `TASK_DPU_NOTIFY_WAIT` → `Dpu_Notify_Wait` |

**WriteWithNotify merged into a single task**: the whole operation produces only one taskType=7 task
(`WriteWithNotifyTaskData`: src/dst rank, offsets, len, notifyId, protocol),
aligned with hcomm's convention of reporting only one `Dpu_Write_With_Notify` for a whole operation;
the `DpuPendingNotify` pairing mechanism is unchanged. On the simulation side, `_map_write_with_notify`
goes through the port write-direction bandwidth sharing
(the local RoCE eid → the ranktable `d2h` port; the `d2h` port always goes through
`d2h_bandwidth × d2h_utilization` — injected from the device yaml `bandwidth.d2h_gbps` /
`d2h_utilization`, not participating in the port rate-table derivation).

**Real peer resolution (the phantom echo problem, socket-timing binding)**: the estimate-mode socket layer constructs phantom peers (the local Send mirrored and replayed as Recv, `hccp_ra_socket_stub.cc`), the "remote gid" exchanged back in the QP handshake is really our own end, and `RaTypicalQpModify`'s gid→IP resolution loops back to the local end. The fix
(zero-byte reads, relying only on API call timing):
- `RaGetSockets` resolves the real peer EndPoint from `SocketInfoT.remoteIp` (the hcomm link
  configuration, carried by both client/server roles) and stores it in FdInfo
  (peerDeviceId/peerEid/localEid);
- The `RaGetQpAttr` anchor (hccp_stub, executed only inside the estimate branch) records the
  QPs pending binding (`DpuRecordPendingBindQp`; `bindAttempted` prevents a misbind when Modify
  queries the attr again);
- The next same-thread `RaSocketSend` (i.e. hcomm ExchangeData's attr-pack→Send timing) binds the
  QPs to that socket's real peer via `BindDpuPendingQps`: `DpuQpInfo` gains
  `peerRankId`/`lcEid` (the peer rank looked up from FdInfo's peerEid in `RankEidMap`; the
  estimate communicator table has only the local rank; lcEid serves the WRITE_WITH_NOTIFY port
  charging).
`RaTypicalQpModify` keeps the loopback-plane semantics of `remoteDeviceId`
(a `DpuPendingNotify` pairing dependency; under estimate = the local end), and task metadata always
takes the bound fields.

**NotifyWait exact synthesis (hcomm primitive interception)**: the correct semantics are "only a pending inserted by the peer's post should generate a NotifyWait for me"; under the phantom, the peer does not run, that notification has no real source, and hcomm's `NotifyWait` hard-validates the poll result against the imm (`wc.imm_data == dpuNotifyId`, a mismatch errors out immediately). The implementation (`hcomm_api_stub.cc` intercepts 5 hcomm northbound primitives, the real pointers resolved once via static dlsym, **the first line in normal mode short-circuits into a pure forward, zero overhead**):
- Post-class primitives (`HcommChannelNotifyRecordOnThread` / `HcommWriteWithNotify(±Nbi)
  OnThread`, the inputs carrying `remoteNotifyIdx`) → `InsertDpuPendingNotifyEstimate`
  records the `channelSlots[channel][idx] = (imm, notifyId)` slot mapping — under the echo,
  `remoteDpuNotifyIds_ == localDpuNotifyIds_`, so the post side's idx→imm mapping is exactly the
  wait side's expected mapping (same idx, same slot value);
- Wait-class primitives (`HcommChannelNotifyWaitOnThread(±WithDefaultTimeout)`, the inputs
  carrying `localNotifyIdx`) → `ConsumeDpuPendingNotifyAndEmit` exact path: the expected
  imm = `channelSlots[channel][idx]` is **precisely known**, directly synthesizing a "virtual peer
  post" to construct the wc return, and the imm always passes hcomm's hard validation; the
  NotifyWait node records a real local wait event — only the external fact of "notification
  arrival" is virtualized (isomorphic to the socket echo virtualizing the "peer response");
- Design constraint: wait consumption in evaluation mode **goes only through the exact path** —
  every wait entry must be intercepted (under the single-card phantom, FIFO loopback consumption
  is unreliable: with asymmetric send/receive, imm mismatches/timeouts, removed along with the
  old mechanism); an unintercepted entry → `pollCq::miss` **ERROR** (deduplicated once per qpn+idx
  combination, to prevent a busy loop flooding the log) → the hcomm timeout surfaces, upon which
  the interception is patched up in `hcomm_api_stub.cc`.

**taskSrc source marker (BLOB v5)**: `HcclTaskMetaData` gains `taskSrc`
(0=default, 1=DPU); tasks emitted by the DPU stub set 1, so the Python side can split precisely
by source (without relying on link-semantics criteria like transport==ROCE; future sources such as
AICPU RoCE are unaffected).

**DPU sequence merge pass (section 5.1.2, `sqe_group_merge.py::merge_dpu_write_sequences`)**:
hcomm `WriteWithNotify` splits a large message with len > maxMsgSize into N-1 plain RDMA_WRITE +
1 trailing WRITE_WITH_IMM (the whole operation still reports only one); the collection side lands
this per WR as N-1 MEM_CPY + 1 WRITE_WITH_NOTIFY. The pass scans the MEM_CPY chains with
src/dst dual-address continuity in DPU stream order, merging those finalized by an
address-continuous WRITE_WITH_NOTIFY into a single task (len accumulated over the whole chain,
the description carried by the finalizing task incl. notifyId, occupying the finalizing slot);
chains without a finalizer are not merged (independent plain writes stay per-task `RDMASend`);
only data tasks with `src_type==1` participate, other tasks are kept as-is without cutting the
chain.

> **Verification** (222 networking, 8MB all_reduce): first round (20260921) 15 `Unknown` → 0
> (`Dpu_Notify_Record` ×5 / `Dpu_Notify_Wait` ×9 / `Dpu_Write_With_Notify` ×4,
> link=ROCE), peer ranks = 2/4/6 (real cross-pod peers), `eid_unresolved=0`,
> WRITE_WITH_NOTIFY enters the `d2h` port charging. Final version (20260922, after primitive
> interception): estimate (-np 1) makespan 166.596us, 16 primitive interceptions, 11 exact
> syntheses, miss=0; normal (-np 8) checker All Success (primitives purely forwarded, 0
> interception log lines); the single-machine 8p (118) SQE path regression unchanged.

---

## 12. AIV-Mode Lightweight Performance Simulation Scheme (estimate Single-Card Evaluation)

> This chapter records the **collection-side** design, implementation landing points, task-list
> fidelity verification, and leftover constraints for bringing the AIV mode into the estimate
> single-card evaluation. The graph side (light_performance) previously still skipped
> `AIV_GRAPH` (see sections 4.4.2/5.2/11.2, `graph_builder.py:334`); this chapter focuses on
> the prerequisite capability of "making AIV correctly produce a **single-rank task list**
> under estimate", paving the way for later AIV graph construction/simulation.

### 12.1 Background: the estimate Single-Card Evaluation Premise and AIV's Blocking Point

The purpose of estimate mode is **to evaluate full-mode performance with a single-card (rank0) flow**, and its premise is:
**for rank0, the flows traversed by the estimate and normal modes must be identical** — otherwise a
single-card task list cannot represent the full run. estimate is a single-process phantom evaluation:
the `Communicator` table has only one row for the local rank
(`include/runtime_state/sim_models.h:38`); peer ranks are not registered and are synthesized by phantoms.

AIV previously **errored out and blocked directly** under estimate (unable to produce a task list):

```
[aiv_model_init.cc][InitRankDeviceIds] failed to resolve rank communicator, commId=1, commName=hccl_world_group, rankId=1
[aclrt_kernel_stub.cc][VirtualExecuteAivKernel] AIV environment initialization failed, kernel=aiv_reduce_scatter_int32_t
→ aclrtLaunchKernelWithHostArgs error[500000] → hcclRet 15 → HcclReduceScatter failed
```

Root cause: `InitRankDeviceIds` (introduced by the multi-communicator rework, commit `33268178`)
**unconditionally iterates `[0, rankSize)` looking up the `Communicator` table** to resolve the
deviceId for every rank, lacking an estimate branch;
whereas under estimate the peer-rank rows simply do not exist. That lookup's results are used for:
① `TransDevMappedAddrToVirtual` translating each rank's dev-mapped addresses in the buffIn table
into host pointers and `SetCommBuffer`; ② the deviceId of the task/slice
metadata. If any rank is missing, `aiv_env_init` fails and the whole AIV kernel cannot execute.

### 12.2 Why AIV Has a Flow Divergence While CCU/AICPU Do Not (Architecture Comparison)

Trigger point: the hcomm `RemoteIpcRmaBuffer` constructor picks one of two branches by
`myPid == remotePid` (`remote_rma_buffer.cc:44/48`):

```cpp
myPid = HrtDeviceGetBareTgid();
if (myPid == remotePid) {        // estimate: single process, local rank and phantom peer share the PID
    HrtMemPrefetchToDevice(...);  // → aclrtMemP2PMap (orion_adapter_rts.cc:1400)
    addr = ipcAddr + ipcOffset;
} else {                          // normal: rank0/rank1 belong to different processes
    OpenIpcMemory();              // IPC import, does not touch P2PMap
}
```

And `RemoteIpcRmaBuffer` **is used only by the AIV data plane `UbMemoryTransport`**
(`ascend950/unified_platform/aiv/ub_memory_transport.cc`; the consumers are all in `framework/aiv/`,
method names like `GetAllRankId2AivTagBufAddrList`). The three modes' mechanisms for "accessing peer
data" are fundamentally different:

| Mode | Kernel execution location | How peer data is accessed | estimate phantomization layer | Whether it forks by process topology |
|---|---|---|---|---|
| **AIV** | **inside the host process** (x86 simulation stub) | `GetGmIn/GetGmOut(rank)` → `*(ptr+offset)` **directly dereferences the peer's host pointer**, so the peer's UB/GM/tag buffer must first be **materialized into this process's address space** (`UbMemoryTransport`→`RemoteIpcRmaBuffer`) | the host-buffer mapping layer | **Yes** (`myPid==remotePid`) |
| **AICPU** | device subprocess | Moves data over RPC/transport sockets; the host does not map the peer buffer | the socket layer (phantom slot) | No |
| **CCU** | records SQE microcode tasks | RDMA/EID transport tasks (`ParseDavidSDMASqe`); the host does not map the peer buffer | the SQE/EID layer (`GetRmtDeviceIdByEidEstimate`, `ParseDavidSDMASqeEstimate`) | No |

Conclusion: AIV is **the only mode that directly dereferences peer buffer addresses inside the host process**, so it must do host-side buffer materialization, and the materialization action naturally forks by process topology. CCU/AICPU's peer access is uniformly abstracted as "going over the wire" (RPC/RDMA/SQE), independent of process topology; estimate phantomization happens uniformly at the socket/EID layer, and rank0's flow is identical across the two modes — which is exactly why they never exposed this problem.

### 12.3 Collection-Side Adaptation Implementation (Code Landing Points)

**① estimate single-communicator guard** (`EnsureEstimateSingleCommDomain`,
`src/runtime_state/db_sim_runner_common.cc:283`, declared at `include/runtime_state/db_sim_runner_common.h:73`):
under estimate, when the same rank has already registered another communicator (different
commName/commHash), refuse with a clear message; repeated initialization of the same domain
(idempotent) is allowed through; non-estimate passes through directly. Integration points:
`GetOrInsertCommunicator` (:324), `InsertOperatorMember` (`hccl_comm_stub.cc:95`, covering world +
sub-domain level0/2), `CreateLevel1Communicator` (:309), `CreateLevel1CommAll` (:416); the
sub-domain API `HcclCreateSubCommConfig` rejects early at the entry (:824, returning
`HCCL_E_NOT_SUPPORT`). Rationale: estimate with multiple communicators has many fatal problems
(the rankid+commid→physical-card correspondence, performance simulation not supporting multiple
domains); converge to a single domain first to control the risk.

**② AIV rank→device loopback mapping** (`aiv_model_init.cc:80` estimate branch): the local rank's row
is validated as usual (the table row always exists); the peer ranks **do not look up the table** —
all ranks map uniformly to the local `g_cur_device_key`. Basis: the hcomm phantom link setup
already **loop-allocates the peers' cclBuffer/aivCommInfo back to the local device** (measured:
`HcclAllocAlgResourceAiv`'s `local` and `remoteRank[1]` cclBufferAddr are identical), so address
translation and slice resolution all hit local memory, `SetCommBuffer` succeeds, and the AIV kernel
executes normally and records the full task list. This unifies the estimate convention with
AICPU/CCU as "the dynamic registry looks up only the local rank; peers are always
phantom/loopback".

**③ `aclrtMemP2PMap` no-op stub** (`src/proxy/level2/aclrt_memory_stub.cc:512`): this ACL API
was previously unstubbed; estimate's `myPid==remotePid` branch would pass through to the real CANN
runtime, which — lacking a bound real device context — reports `EE1018 / ret 107002 "context is a
null pointer"` (error-level log noise, non-fatal; the flow still gets `Alloc res success`). Made
a no-op success with the same treatment as `aclrtMemFlush`/`aclrtMemInvalidate` — in the
simulation environment all device memory is host shared memory directly accessible by this
process, so P2P mapping/prefetch has no actual semantics. normal mode never takes that branch;
the stub has zero impact on it.

**④ runner/checker plugin estimate gating** (`src/cmd/cmd_base_utils.cc`): under estimate,
`plugin install/run @runner` and `@checker` are both refused with the message "estimate supports
only the @estimate performance-simulation plugin; please use normal mode" (install :869,
run :917); `@estimate` is available only in estimate. Under estimate, checker/runner do not run;
only the performance-simulation plugin consumes the artifacts.

### 12.4 Task-List Fidelity Verification (rank0: normal vs estimate)

For `aiv_reduce_scatter_int32_t` (rankSize=2, 4 cores, launchIndex=0), comparing task by task normal
(`hccl_vm_install/data/<ts>/hcclvm_aiv_device1_launch0_task.json`) against estimate
(`data/<ts>/hcclvm_aiv_device1_launch0_task.json`):

- **Structure 100% identical**: 785 tasks; the type sequences, ordering, and per-core per-pipe counts
  (40/106/107, 35/96/97, 7/72/73, 7/72/73) are completely identical; the top-level metadata and
  `curOp` (kernelName/dataType/len/stride/reduceOp/root/sliceId) are all equal.
- **Only 7 tasks differ**, all on core1 (the core responsible for communicating with rank1), and in
  **only 2 fields**:

| # | Task | Differing fields | normal | estimate | offset/size/bufferType/targetRank |
|---|---|---|---|---|---|
| 1,3 | RecvFlag | `flagBuffer.deviceId` / `virtualAddr` | 2 / the peer's real address | 1 / the local loopback address | **all identical, targetRank=1** |
| 2,4,5,6 | SendFlag | `flagBuffer.deviceId` / `virtualAddr` | 2 / the peer's real address | 1 / the local loopback address | **all identical, targetRank=1** |
| 7 | MemCopy | `src.deviceId` / `virtualAddr` | 2 / the peer's real address | 1 / the local loopback address | **all identical** |

- `virtualAddr` is a runtime host pointer (different on every run/process, **no performance
  meaning**); `deviceId` (2→1) is the expected result of the loopback mapping.
- **The cross-rank semantics are fully carried by `targetRank=1`** (identical in both modes), not
  lost by the deviceId loopback.
- `aivCommInfoBuffers`: normal is `[{rank0,dev1},{rank1,dev2}]`, estimate is
  `[{rank0,dev1},{rank1,dev1(loopback)}]`.

> **Conclusion**: rank0's AIV task sequence is identical item by item across the two modes; **the
> premise "single-card evaluates the full run" holds**. The hcomm branch divergence of §12.2
> (`OpenIpcMemory` vs `PrefetchToDevice`) sits in the one-time buffer-establishment phase and
> **produces no performance-relevant tasks**, so the `aclrtMemP2PMap` stub only removes the error
> log and does not harm fidelity.

### 12.5 Leftover Issues and Constraints

1. **Graph/simulation-side AIV support**: landed (section 12.6) — the `AIV_GRAPH` (taskType=5)
   placeholder is expanded via `aiv_graph_builder.py` into a swimlane subgraph that enters the
   simulation and is no longer skipped.
2. **Cross-card cost criterion**: the graph side now decides local/remote by **`targetRank`**
   (the section-12.6 mapping table), not using the loopbacked `slice.deviceId`, consistent with
   the section-12.4 fidelity conclusion. Leftover refinement item: remote
   SEND/RECV_FLAG is currently charged a fixed remote latency
   (remote_record/wait_delay) and does not go through the port bandwidth model (a 4B flag write is
   a small order of magnitude, so the approximation is reasonable); the MEM_COPY HBM ×2 charging
   does not distinguish UB↔GM (the on-chip side does not occupy HBM), and the data-plane bandwidth
   is a conservative approximation.
3. **Alternative for deviceId fidelity (A2)**: if `slice.deviceId` fidelity is later truly needed,
   it can be changed to "the peer deviceId takes the true value from the ranktable/RankEidMap
   (devKey=device_id+1), with only the address translation looping back to the local end" (add an
   estimate fallback to `TransDevMappedAddrToVirtual`). The current graph/simulation decides
   cross-card by targetRank, so there is no such need for now; the loopback mapping (option A) is
   kept.
4. **Multiple communicators unsupported in estimate**: refused explicitly by the §12.3① guard.
   Before lifting it, the fatal problems — the rankid+commid→physical-card correspondence and
   performance simulation with multiple domains — must be solved.
5. **checker/runner do not run in estimate** (the §12.3④ gate): correctness validation of the AIV
   task list (checker `aiv_snapshot_json_loader_v3`/`aiv_task_transform_v3`, locating files by
   deviceId, pairing flags) happens only in normal/check-only mode; estimate artifacts serve only
   the performance simulation.
6. **Unported checker optimizations/validations** (the section-12.6 cut items): CpGM2GM
   double-buffer loop merging (graph-size optimization), TaskStart/TaskEnd boundary nodes,
   barrier/syncAll member-completeness hard validation (downgraded to a warning on the Python
   side), cross-rank SendRecvFlag whole-graph pairing (inapplicable under the single-rank premise).

> **Verification** (reduce_scatter int32, rankSize=2, estimate vs normal): the estimate single
> process (-np 1) looped the AIV env init back successfully (`looped back to local deviceKey=1`),
> `AIV launch task inserted`, 0 `[error]` lines (the P2PMap stub in effect), and finished
> normally; the rank0 task list of 785 entries aligns with normal item by item, with only 7
> deviceId/virtualAddr differences (targetRank/offset/size all identical).

### 12.6 The Python Port of AIV Graph Construction (the light_performance Side)

> Ported from the checker's `aiv_graph_generator_v3` (a 287-line loader + 2305 lines of C++
> transform), trimmed per this plugin's single-rank graph-construction constraint (sections
> 1.3/5.1/5.4). Landing points:
> `src/plugin/light_performance/aiv_graph_builder.py` (new), `db_reader.py`
> (AIV_GRAPH decoding + a RankEidMap lookup fix), `graph_builder.py`
> (placeholder/expansion/attachment), `pipeline.py`/`__main__.py` (snapshot-directory
> parameter passing).

**Input chain**: opTask table rows with `taskType=5` (`taskData=<Q launchIdx`, decoded as
`AivGraphTaskData`) → a placeholder marker into the SQE stream chain (the same pattern as the CCU
placeholder) → `_expand_aiv` locates the snapshot
`data/hcclvm_aiv_device{dev}_launch{idx}_task.json` by `(deviceId, launchIdx)` (in the db's
directory and its first-level timestamp subdirectories; on multiple hits, take the newest by mtime;
validate deviceId/launchIndex consistency, the same treatment as the checker's
`LoadByDeviceAndLaunch`) → expand the subgraph → remove the placeholder and hang the extra edges
back onto the original SQE stream (entry edges: SQE predecessor + the preceding launches'
completion set → each lane head; exit edges: completion set → SQE successor, the same attachment
semantics as section 7.4.1).

**Swimlane model**: one virtual-stream serial chain per `(block, pipe)` (pipe 0=SCALAR/1=MTE2/2=MTE3),
the stream label `s{orig stream}#a{launch}b{block}p{pipe}` (containing `#` → stream_meta
classifies it virtual, the parent resolving back to the original SQE stream holding the
placeholder); this corresponds to the checker's parallel-swimlane semantics of
`queueId = launch*3072 + block*3 + pipe`.

**Task mapping and latencies** (reusing the existing models; no new TaskType or simulator changes):

| Snapshot taskType | → internal TaskType | Key attributes | Latency model |
|---|---|---|---|
| MEM_COPY (0) | `Memcpy` | size=payload bytes, src/dst_buf_type=bufferTypeName | hbm_latency + size×2/HBM effective bandwidth |
| REDUCE (1) | `Reduce_Inline` | size, data_type (HcclDataType name) | hbm_latency + size×3/HBM effective bandwidth |
| SET_FLAG (2) | `Notify_Record` (local) | notify_id=eventId | 30ns fixed + triggers the paired wait event |
| WAIT_FLAG (3) | `Notify_Wait` (local) | same as above | waits for the event + 30ns |
| PIPE_BARRIER (4) | merged within the group into a single join node (unpaired local `Notify_Record`, occupying its own virtual stream) | — | 30ns fixed synchronization overhead |
| SYNC_ALL (5) | merged across cores by syncRound into a single join node (same as above) | — | same as above |
| SEND_FLAG (6) | `Notify_Record`; targetRank≠local → remote | notify_id=flagBuffer.offset | local 30ns / remote 1us fixed |
| RECV_FLAG (7) | `Notify_Wait`; targetRank≠local → remote (**unpaired**, the peer node is not in this db) | same as above | local 30ns / remote 1us fixed |

Display names (trace/dump `task_name`): `AivMemCopy`/`AivReduce`/`AivSetFlag`/
`AivWaitFlag`/`AivPipeBarrier`/`AivSyncAll`/`AivSendFlag`/`AivRecvFlag`.

**Edge generation** (aligned with the checker; an equivalent simplification of the algorithm):
- SET/WAIT pairing: key `(block, srcPipe, dstPipe, eventId)`; program-order FIFO zip then
  `add_match(wait, set)` (an equivalent simplification of the checker's Kahn executability
  simulation, identical for well-formed kernels; with more waits than sets, the surplus takes a
  fixed latency and increments the warning counter `unmatched_waits`);
- PIPE_BARRIER: union-find groups by `barrierGroupTaskIds` (members do not enter chains), join ←
  each member's on-chain predecessor, each member's on-chain successor ← join (the same semantics
  as the checker's `RewireGroupMember`); cross-block/duplicate-pipe warnings do not abort (hard
  errors in the checker, downgraded on the performance side);
- SYNC_ALL: groups across cores by syncRound; a member count ≠ blocks×3 warns;
- A chain-head barrier (no member predecessor) → its join goes into the entry set, driven by the
  SQE predecessor;
- Cross-rank SEND/RECV_FLAG **build no pairing edges** (the single-rank premise: peer nodes are
  dropped, remote takes a fixed latency).

**Cut items** (differences from the checker, see 12.5.6): no TaskStart/TaskEnd boundary nodes (the
CCU expansion precedent: placeholders produce no nodes); no CpGM2GM double-buffer loop merging (a
graph-size optimization, unnecessary at the 785-task scale); the completion set = the subgraph's
nodes with no successors (the checker `ConnectCurrentTailsToEnd` tails semantics).

**Statistics**: `GraphBuildStats.aiv` (summary appends `aiv(l=launches/t=tasks/
lane=lanes/pb=barrier join/sa=syncAll join/sw=set-wait pairs/uw=unpaired waits/
rf=remote flags/lf=local flags/miss=missing snapshots)`; the semantics of `skipped_aiv` changed to
the count of missing snapshots).

> **Verification** (reduce_scatter int32 estimate data, run 1437050): opTask 2 rows
> (AIV_GRAPH+SYNC_STREAM) → 637 simulation nodes, reconciling precisely with the snapshot's 785
> entries (581 runtime nodes = MemCopy187+Reduce1+SetFlag188+WaitFlag184+SendFlag13+
> RecvFlag8; +52 barrier joins (156 members/3 pipes) + 4 syncAll joins (48 members/
> 4 blocks×3 pipes)); 10 lanes, 184 set/wait all paired, 0 unpaired, 6 remote flags
> (consistent with the 6 cross-rank flags among the 7 differing tasks of section 12.4),
> 0 missing snapshots; makespan 24.334us, 772 trace events, no deadlock/unfinished nodes; a
> rerun on the install tree (`hccl-vm plugin run @estimate`, the same code path) gives identical
> results.
