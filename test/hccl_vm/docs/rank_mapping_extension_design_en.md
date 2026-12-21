# Communicator Rank Mapping Extension Design (hostfile Order / hltRankInfo / pytorch Consolidation)

> Status: **Implemented** (S0 through S8 are all complete, all unit tests (UTs) pass, and the failure set is a subset of the baseline; see Appendix A "Implementation Records" for the implementation locations and deviations).
> Line number baseline: this repository (CheckerL2_9742, main branch). The test side (hccl_test / hlt / qqtest) and the official HCCL documentation use external workspace paths; see the appendix for details.
> Related documents: [ranktable_rankid_device_conflict_analysis.md](./ranktable_rankid_device_conflict_analysis.md), [pytorch_guide.md](./pytorch_guide.md), [../README.md](../README.md)

---

## 1. Background

### 1.1 Inherent Limitations of the Simulation Tool

In a real NPU Ascend environment, eight cards are typically grouped into one server, or 64 cards are grouped into one POD. Each server/POD corresponds to an independent host CPU terminal, and service processes naturally run on "their own" host. The logicId in `aclrtSetDevice(logicId)` can uniquely locate an NPU within that host.

The HCCL-VM simulation tool, in contrast, **runs the entire cluster on a single CPU terminal** (which may contain multiple servers/PODs). When a service process calls `aclrtSetDevice(logicId)`, the same logicId (for example, 0) exists on every server. The process must rely on **additional information** (MPI rank / environment variables / configuration files) to determine:

1. Which superpod / server the current process belongs to (for the POD form, which board leaf node);
2. The globally unique deviceKey corresponding to the logicId (the primary key of the Device table).

The current solution of the tool: use the mapping between rankid and device in the ranktable to derive the server ownership and deviceKey of the current process from the MPI rank allocated by mpirun. This solution relies on three implicit assumptions (see §2.3) and covers only the default modulo scenario of hccl_test.

### 1.2 Two Core Problems

All requirements boil down to two core problems:

| # | Core Problem | Description |
|---|---------|------|
| P1 | **Rankid ordering** | The order in which global rankids (0..N-1) are allocated, and to which superpod/server/board leaf nodes they are allocated |
| P2 | **Mapping between rankid and device key** | Which card of which leaf node each rankid is bound to (logicId/phyDevId/deviceKey) |

P2 is further decomposed into **two layers of mapping** (clarified in review; the decision sources of the two layers are independent of each other):

```
rankid ─(Layer 1)→ phyDevId ─(Layer 2, nodeMeta reverse lookup)→ logicId ─(Device table)→ deviceKey
```

> **Convention correction (the first column of hltRankInfo = the device physic id)**: the first column of the hltRankInfo
> file is the **physical id within a leaf** rather than the logicId. After reading the physical id, the hlt test case
> converts it to the logicId through `drvDeviceGetIndexByPhyId` and then calls `aclrtSetDevice(logicId)`; on the tool
> side (generation/runtime), the logicId is likewise obtained by reverse lookup of the nodeMeta index from the physical id.

| Layer | Mapping | Decision Source |
|----|------|---------|
| Layer 1 | rankid ↔ phyDevId | **When an hltRankInfo file exists, the file takes precedence** (the first column is the physical id within a leaf, bound explicitly line by line; see §5); **when no file exists, the current modulo method applies** `logicId = rankid % D` (D = the number of cards of the leaf node enrolled in the communicator, equivalent to phyDevId = nodeMeta[logicId]); the pytorch mode uses local-order (see §6) |
| Layer 2 | phyDevId ↔ logicId | **Always determined by the list order of ranks/ranks_range in the communicator yaml**: the yaml provides the list of device phy IDs selected within a server (nodeMeta), where logicId = the list index (0..D-1) and phyDevId = nodeMeta[logicId]. This is the existing `UpdateDeviceLogicId` behavior (logic_id = deviceIdx, topo_ascend_cluster_parser.cc:611) and **does not change with the mode**; in the hlt file scenario, a reverse lookup applies: logicId = the index of the physical id in nodeMeta |

### 1.3 Requirement Feature List and Scope Decisions

| Feature | Description | Scope Decision |
|------|------|---------|
| F1 hostfile order | hlt/pytorch real-machine test cases use a hostfile to specify the rankid block order of each server/POD, which enables "non-contiguous NPU rankids within the same superpod and contiguous NPU rankids across different superpods" | **Included in this phase** |
| F2 hltRankInfo | hlt test cases do not use the modulo method. Instead, they explicitly specify the physical id (phyDevId) ↔ rankId mapping through the hltRankInfo configuration file. The simulation environment uses one **global** file (on a real machine, each server/POD has its own file) | **Included in this phase** (including combinations with the estimate mode) |
| F3 pytorch environment variable consolidation | The behavior of `HCCL_VM_ENABLE_PYTORCH` / `HCCL_VM_SERVER_INDEX` remains unchanged; the internals are consolidated into a unified parsing chain to eliminate the dual-track logic | **Included in this phase** (pure refactoring) |
| F4 hccl_test environment variable method (`HCCL_TEST_USE_DEVS`) | `dev_id = sorted_devs[proc_rank % size]` | **Deferred to a later phase** (to be revisited after the three-input solution stabilizes; see the scope principles in §7); only a policy interface slot is reserved |
| F5 Device view difference in the POD form (simulation 8 vs real machine 64) | In the POD form, the simulated service process `aclrtGetDeviceCount()` returns 8 (board view), while a real 64-card POD host returns 64 | **Not included in this phase** (it has been proven that this does not affect the correctness of P1/P2; see §4.6) |

The following is a hostfile requirement example (F1). Note that the hostfile itself **carries only `ip:num`** (for the server form, the server host IP; for the POD form, the pod host IP). The file does not contain superpod/server names or device ranges. The "Ownership" column in the following example is for illustration only (in practice, it is obtained through reverse lookup in the static topology Host table):

```
# hostfile content    Ownership (illustrative, not in the file)    Global rankid
10.11.12.11:8         superpod0/server1 (8 cards)                  0-7
10.11.12.12:8         superpod0/server2 (8 cards)                  8-15
10.11.13.11:64        superpod1/pod1 (64 cards)                    16-79
10.11.12.13:64        superpod0/pod2 (64 cards)                    80-143
```

Effect: the rankid set of superpod0 is {0-15, 80-143} (non-contiguous), and that of superpod1 is {16-79} (contiguous), while the global rank space is still numbered contiguously in row order. The current tool allocates rankids in fixed ascending (podId, serverId, boardId) order and cannot express this.

---

## 2. Analysis of the Current Workflow

### 2.1 Configuration Side (`hccl-vm mock-comm`, single-process database creation)

```
mock-comm <yaml|ranktable>  (src/cmd/subcmd/subcmd_mock_comm.cc)
  → ParseTopoMetaYaml (src/utils/sim_common_api.cc:266)
      yaml: meta{podNum,serNum,rankNum,boardNum?} + topology[podId][servers[serId|ranks/ranks_range|boards]]
      Note: in the yaml, ranks/ranks_range indicates the [physical device id] list that joins the communicator within the server/board
  → RefreshTopoMetaConfig (src/runtime_state/db_sim_runner_common.cc:1502)
      Writes the TopoMetaConfig table (file_name) + refreshes the process cache g_comm_config_data
  → BuildCommConfigFromTopoMeta (db_sim_runner_common.cc:214-256)
      Iterates over leaf nodes in the map iteration order of topoMeta (ascending podId,serverId,boardId)
      rankOffset accumulates per leaf: entry.rankOffset = rankOffset(:244); rankOffset += entry.devNum(:246)  ← P1 hard-coded point
  → InitCommunicationDomain (src/topo/topo_ascend_cluster_parser.cc:597-639)
      UpdateDeviceLogicId(:611): Device.logic_id = deviceIdx (nodeMeta index)
  → CreateRankTableFile (topo_ascend_cluster_parser.cc:1103-1215, yaml mode only)
      rank_id increments from 0 in traversal order (:1139 comment)
      logicDevId = pytorchMode ? deviceIdx : rankId % nodeMeta.size()   ← P2 hard-coded point(:1181)
      Generates data/ranktable.json + setenv RANK_TABLE_FILE
  → RecordRankEidMapFromRankTableFile (topo_ascend_cluster_parser.cc:431)
      rank_id (explicit value in the file) → EID; writes the RankEidMap table (parsed by the peer in estimate mode)
```

### 2.2 Runtime Side (each service process, LD_PRELOAD stub)

```
aclrtSetDevice(logicId)  (src/proxy/level2/aclrt_device_stub.cc:98-215)
  → GetCurServerId (db_sim_runner_common.cc:1597-1622)
      → GetRankIdByMPI (:1417-1480)
          pytorch branch (:1419-1457): HCCL_VM_SERVER_INDEX directly selects the server;
                                        global rankId = input parameter (logical device number within the server) + servers[idx].rankOffset(:1454)
          MPI branch (:1459-1478):     rankId = OMPI_COMM_WORLD_RANK / PMI_RANK
          No MPI env:                 single-server fallback (serverId=1); 0xFFFF sentinel
      → GetServerKeyByRankId (:1559-1573)
          Iterates over g_comm_config_data.servers and matches rankOffset <= rankId < rankOffset+devNum   ← P1 contiguous-block assumption
  → GetRankIdByMPI(rankId=input logicId) parses the rank once more (in MPI mode, the input parameter is overridden by the MPI rank, :110)
  → Device table query (server_id==serverKey && logic_id==logicId, :125-133) → deviceKey = g_cur_device_key
  → payload.rankId is passed to the AICPU child process (CreateAicpuDeviceConfig :145 / PIPE_CMD_SET_DEV_ID :153-166)

HcclCommInitRootInfo/ClusterInfoConfig(rank)  (src/proxy/level0/hccl_comm_stub.cc:799/926)
  → Passes through to the real HCCL (RANK_TABLE_FILE)
  → BuildWorldMember (:138-160): HcclGetRankId(comm) obtains the [real rankId] and writes it to the Communicator table
     (This path is naturally immune to rankid disorder and requires no modification)
```

### 2.3 Three Implicit Assumptions (to Be Broken by This Design)

| # | Assumption | Location | Broken By |
|---|------|------|---------------|
| A1 | The leaf order is fixed to map ascending order (podId,serverId,boardId) | Traversal order of `BuildCommConfigFromTopoMeta` / `CreateRankTableFile` | F1 hostfile order |
| A2 | mpiRankid == hcclRankid (numerically identical) | The MPI branch of `GetRankIdByMPI` directly treats the MPI rank as the rankId | F2 hltRankInfo (rankId can be any permutation) |
| A3 | logicDevId = rankId % D (or deviceIdx in pytorch mode) | `CreateRankTableFile:1181` | F2 (line-by-line file binding) and F4 (list mapping, deferred) |

Note: `ranktable_rankid_device_conflict_analysis.md` has established the consistency requirement: the device actually selected by the application's `aclrtSetDevice`, the `rank_id↔device_id` pairing in the ranktable, and the EID must be self-consistent among the three parties. Otherwise, the real hcomm `CheckRankGraphAddrs` (communicator_impl.cc:1291-1338) reports an error. All policies in this design treat satisfying this consistency as the acceptance baseline.

### 2.4 Current Key Data Structures

```cpp
// include/runtime_state/db_sim_runner_common.h:49-63
struct CommConfigServer {
    uint64_t serverKey;  uint32_t podId, serverId, boardId;
    uint32_t devNum;
    uint32_t rankOffset{0};   // First rankId of this leaf (cumulative devNum of the preceding leaves) ← contiguous-block model (:55)
    std::vector<PhyDeviceId> phyIds;
};
struct CommConfigData { std::string fileName; std::vector<CommConfigServer> servers; };  // :60

// include/runtime_state/sim_models.h
TopoMetaConfig (:31-36)  { id, file_name[128] }      // Points to the yaml name or "ranktable"
RankEidMap     (:39-45)  { id, rank_id, eid[16] }    // Explicit rank_id in the ranktable → EID
Server         (:47-67)  { id, pod_id, server_id, board_id, used_dev_num, ... }
Host           (:79-85)  { id, server_id(FK), ip_addr[40], arch }  // One row per leaf; the IP comes from board.hostEid
```

---

## 3. Allocation Logic of Real-Machine Test Cases (Research Conclusions)

### 3.1 hccl_test (`${ASCEND_HOME_PATH}/tools/hccl_test`)

`HcclTest::get_mpi_proc` (common/src/hccl_test_common.cc:717-757):

- **P1**: `rank_id = proc_rank` (:735), that is, rankid == MPI rank. The order is determined by mpirun, which fills the slots of each host in hostfile row order (the code does not parse the hostfile; the hostfile uses only the `ip:processes per node` format).
- **P2** provides two methods:
  - Modulo (default): `dev_id = proc_rank % npus` (:753), where npus = `aclrtGetDeviceCount()` or the `-p` parameter;
  - Environment variable (`HCCL_TEST_USE_DEVS`, :738-751): after the list is sorted, `local_rank = proc_rank % size; dev_id = dev_ids[local_rank]`. **Adaptation is deferred in this phase (F4)**.
- Finally, `aclrtSetDevice(dev_id)` (:884) is called, and dev_id is the logicId.

### 3.2 hlt (hlt/hccl/ccl_hlt)

**Path A: hltRankInfo file method (`new_hlt_test_main`, the MPI main entry of qqtest/gstool)**

- The entry point is `hlt_test_main.cc:623`, which reads the **hard-coded `./hltRankInfo`** (:638/:679; the same applies to `hlt_hccl_interface_test.cc:1793/2264/3071/3740`). In the entire library, only `hlt_procs_test_main.cpp:298-316` (`#ifdef TORINO`) supports `getenv("HLT_RANK_INFO")`; the qqtest distribution side does not set this environment variable (it directly copies the file to the running directory of each machine).
- `mpiGetRankInfo` (hlt_hccl_base_comm.cc:1921-2020):
  - **Both P1 and P2 are determined by the file**: `devId = dev_ids[local_rank]; rankId = ran_ids[local_rank]` (:1988-1990);
  - `local_rank` = the number of preceding ranks on the same host, counted after MPI_Allgather of the hashed hostname (:1939-1969);
  - Builds `mpiRankmap` (hcclRank→mpiRank, :2002-2016), which **means hlt itself acknowledges that rankId ≠ MPI rank**.
- File format (`gethltRankInfo`, hlt_procs_test_main.cpp:412-462): the first line is rankSize (the global total), and each subsequent line is `devId,rankId` (comma-separated; empty lines are skipped).
- **Real-machine form**: each server/POD has one file, which contains only the local entries. qqtest generation logic (mpi_gstool_utils.py:1746-1795 `generate_hlt_rank_info`): in host order (dev_info_list, that is, the order of user_configure.json), rank_id accumulates contiguously across hosts, and rank_num lines of `device_id,rank_id` are written for each host (device_id comes from /etc/hccl_rootinfo.json or defaults to 0..rank_num-1).
- **Simulation form**: a single machine shares the same hostname → `local_rank == proc_rank`; therefore, one **global** file in row order corresponds to the MPI rank order. The global file = the real-machine files concatenated in leaf order (isomorphic to the qqtest generation logic).

**Path B: formula method (`mpi_get_para`, hlt_hccl_mpi_op_base_test.cc:107-186)**

- P1: `rank_id = proc_rank` (:177), consistent with hccl_test;
- P2 has multiple tiers: env list `dev_ids[local_rank]`; `local_rank%16` when `proc_size>16`; `proc_rank%16` when `id_calc==0`; otherwise `(proc_rank+4)%16` (offset modulo, SERVER_MAX_DEV_NUM=16, .h:19).
- No dedicated adaptation is made for the offset formula in this phase (the tool generates the ranktable according to the file/default policy; if a test case takes this formula path, the problem is of the same type as F4 and will be resolved together with F4).

**Non-MPI path (ranktable + server_ip + fork, hlt_hccl_op_base_test.cc:2405-2501)**: rank_id/device_id is taken directly from the ranktable entries, which is naturally compatible with the `mock-comm ranktable` mode of the tool and is out of the scope of this phase.
### 3.3 pytorch (docs/pytorch_guide.md)

- No MPI: one python main process per server (`HCCL_VM_SERVER_INDEX=i`) + `torch.multiprocessing.spawn`;
- P1: global rank = server base + local_rank (the script computes it based on the equal card count); on the tool side, the pytorch branch of `GetRankIdByMPI` computes `rankId = the input logicDev + servers[i].rankOffset` (:1454);
- P2: in pytorchMode, `CreateRankTableFile` sets `logicDevId = deviceIdx` (cards are selected in local_rank order, and non-equal-card topologies are supported).

### 3.4 Physical-machine hostfile / POD-form IP granularity (key research for F1)

| Evidence source | Conclusion |
|--------|------|
| A5 official documents rank_table_config_a5.md:67/:69 | `peer_count` (the number of NPUs contained in the current AI Server) ranges over **[1,65]**; `local_id` ranges over **[0,64]** → **one AI Server (host) holds at most 64 cards**, and a 64-card POD = a single host = a single IP |
| A3 official documents rank_table_config_a3.md:10-52 | host_ip is configured on each AI Server (the example has four servers, each with one IP); the supernode (super_pod_list) level has **no** host_ip field; rank_id does not support cross configuration across different servers (:90) |
| hlt cloud ranktable (hlt_hccl_cloud_cfg_json.cc:743-860) | Ranks are grouped by server_id (`SUPPORT_RANK_IN_SERVER_COUNT_MAX=8`, hlt_hccl_cloud_config.h:145); rankIds are assigned consecutively in serverId lexicographic order → deviceId order; pod_name is only a grouping label, without a pod-level IP |
| qqtest (mpi_gstool_utils.py:1700-1713/1176-1183) | Each hostfile line is `ip:rank_num` (MPICH format), with line granularity = physical host; `mpirun -f hostfile -n rank_size` |
| Simulation status (asset/generate_cluster_topo.sh:795-799 on the servers_info side, generate_server_topo.sh:2214 on the rootinfo side, and the Server comment in sim_models.h:47-67) | The POD form is modeled as 8 boards × 8 cards, with **one independent host IP per board** (AA.BB.{board_id}.0); **a POD-level host IP is missing** |
| Simulation ranktable local_id convention (the comment at db_sim_runner_common.cc:166-168) | In POD form, local_id = board_id × cards per board + physical id within the board (the value range for 1dpod64 is [0,63]), which **fully matches** the A5 physical-machine local_id convention → the simulated "POD" is the physical-machine "64-card AI Server host", and the board is only an internal simulation subdivision |

**Conclusion (confirmed in review)**: on a physical machine, the hostfile for the POD form has one line per POD (`ip:64`); the simulation cluster generation logic must be supplemented with a **POD-level host IP** (the Q2 decision), and the storage carrier is the **extended existing Host table** (the Q4 decision).

---

## 4. Feature F1: rankid allocation in hostfile order

### 4.1 Input and semantics

- CLI: `hccl-vm mock-comm <yaml> [--hostfile <path>]`
- File format: consistent with the MPICH/qqtest physical-machine hostfile, with each line in `ip:rankNum` format; `#` comments and blank lines are supported:

```
# Training node ip:rank count per node
10.11.12.12:2
10.11.12.13:4
```

- **Line granularity = physical-machine host**:
  - Server form: the ip hits the server-level record in the Host table → a single leaf (that server);
  - POD form: the ip hits the **pod-level record in the Host table (newly added)** → expands in ascending board order into all board leaves of the POD (for example, `ip:64` → 8 board leaves × 8 ranks).
- **Line order = rank block order**: global rankids are blocked consecutively from 0 in line order (including the POD expansion order).
- **Without a hostfile**: the current behavior is fully preserved (ascending topoMeta map order), with zero behavior change.

### 4.1.1 Division of responsibilities among configuration inputs (clarified in review, important)

The hostfile contains **only `ip:num`**. The finer-grained configuration corresponding to num (which specific cards and the card order) is not carried by the hostfile and has nowhere else to be carried; fine-grained allocation must be combined with the communicator configuration file (yaml) of mock-comm. That is, **the hostfile determines the mapping between rankids and servers (/PODs)**. The responsibilities of the three inputs are as follows:

| Input | Responsibility |
|------|------|
| **hostfile** | Determines the **rankid ↔ server(/POD) mapping** (P1): line order = rankid block order; num = the number of ranks on the host; ip = the host identity (the server host ip in server form, and the pod host ip in POD form) |
| **Communicator yaml** (a mock-comm input) | Determines which leaves participate in the communicator and the list of selected device phy ids within each server (ranks/ranks_range), that is, **layer 2: the logicId ↔ phyDevId mapping** (logicId = the list index). See the two-layer model in §1.2. |
| **hltRankInfo** (when present, F2) | **The preferred source of layer 1**: the fine-grained rankid ↔ phyDevId (the physical id within a leaf) mapping explicitly follows the file line by line, and logicDevId is obtained by reverse lookup of the index of the physical id in the yaml ranks list (when absent, layer 1 falls back to the modulo method) |
| **Static cluster topology** (loaded by start, Host/Server tables) | Determines the ip ↔ (pod_id, server_id[, board_id]) identity mapping and provides the basis for V1/V2 validation |

Inference: num itself cannot tell "which cards are involved" — rankid↔phyDevId is determined by hltRankInfo (preferred) or the modulo method (default), and phyDevId↔logicId is always determined by the yaml ranks list (nodeMeta). Therefore, V4 requires num to be **strictly equal** to the card count in the yaml (otherwise the ranks on that host cannot complete layer 1 allocation).

### 4.2 POD-level host IP supplement (a change to the cluster generation logic, refined to the field level)

**Existing host IP flow chain** (research conclusion):

```
generate_cluster_topo.sh Step E(:775-828)
  compute_host_aa_bb(:668): in default mode, AA=sp_idx+1 and BB=srv_idx+1
  Per leaf: host_ip = AA.BB.{board_id}.0, host_eid = build_eid_string(host_ip, sp, 0, 0)
  → servers_info.json: server_ip_list[]{super_pod_id, server_id, board_id, addr(=host_eid), form_type...}
  → topo_cluster_parser.cc:963-964 applyEntry: entry["addr"] → IR Board.hostEid(topo_cluster_ir.h:147)
  → InitServer(topo_ascend_cluster_parser.cc:1720-1762): Host table ip_addr = eidToIP(board.hostEid)(:1755)
```

**IP segment usage**: host = `AA.BB.{cc}.0` (cc=board_id, DD=0); device = `AA.BB.{board}.{dd≥1}` (generate_server_topo.sh:1211/:2207, DEVICE_PORT_START=1). The board values in the CC segment are far from exhausted. **CC=255 is selected as the reserved segment for pod-level hosts**: the pod-level host IP = `AA.BB.255.0` (AA/BB are in the same segment as the board-level IP of that POD). During generation, board_num is validated to be ≤ 254, and an error is reported if the value exceeds the limit.

**Change points (4 items, all on the tool side, with zero changes to service-native format files)**:

1. **Generation side** `asset/generate_cluster_topo.sh` (Step E): for PODs with `form_type=="pod"`, additionally output the **new top-level array** `pod_host_list`:
   ```json
   "pod_host_list": [
     {"super_pod_id": 0, "server_id": 3, "addr": "<build_eid_string(AA.BB.255.0, sp, 0, 0)>", "form_type": "pod"}
   ]
   ```
   An independent array rather than mixing into `server_ip_list`: this does not pollute the existing semantics of `server_count` = leaf count, and old parsers naturally ignore unknown top-level keys (backward compatible).
   **Note**: `generate_server_topo.sh` / `allocate_eid.sh` / rootinfo.json / topo.json **require no changes** — the pod-level IP enters only the tool-specific servers_info.json (the same precedent as `port_type`: "a field specific to the hccl-vm tool, which does not enter hccl service-native format files such as topo.json", the comment at :690), and the hcomm service side is not aware of it.
2. **IR/parsing side** `include/topo/topo_cluster_ir.h` + `src/topo/topo_cluster_parser.cc`: the IR `Server` adds a `podHostEid` field (in POD form, the Server is the POD grouping node; the comment already clarifies that "per-leaf attributes are moved down to Board", so pod-level attributes properly belong to the Server layer); parse `pod_host_list` → `Server.podHostEid`.
   Compatibility: an old cluster model without this array → podHostEid is empty → when a hostfile POD line is matched, an error is reported: `The cluster model lacks a pod-level host IP. Regenerate the cluster topology.`
3. **Database population side** `src/topo/topo_ascend_cluster_parser.cc` `InitServer`(:1720): in POD form, after the Server/Host rows of all boards of the POD are inserted into the database, append one **pod-level Host record**:
   `ip_addr = eidToIP(Server.podHostEid)`, `level=1`, **`server_id = 0` (sentinel)**, and `pod_id/srv_id = (super_pod_id, server_id) of the POD` (redundant fields for the reverse lookup of all boards: `Server table Eq(pod_id)+Eq(server_id)` → the set of serverKeys in ascending board order).
4. **Host table extension** `include/runtime_state/sim_models.h`(:79-85) + `include/runtime_state/db_sim_runner_ops.h`(:71): add `uint8_t level` (0 = leaf level [the server in server form / the board in POD form], 1 = pod level) and `uint32_t pod_id/srv_id` (valid only for level=1 rows), and bump the table Version.

**Compatibility with existing Host queries (risk R3, already mitigated by the design)**:
- `InsertRunner` (db_sim_runner_ops.cc:98) `GetOneByPred<Host>(Eq(server_id, serverKey))`: serverKey auto-increments from 1, so a pod-level row with `server_id=0` **never matches**, and no change is required (the sentinel scheme is better than "adding a level=0 filter to every query" — future new queries are naturally immune);
- `GetHostSize` (db_sim_runner_ops.cc:82-85) `Count<Host>(All)`: **must be changed** by adding a level=0 filter (the semantics of "the number of leaf hosts" are preserved);
- `cmd_table_utils.cc:65` full-table display: pod rows are displayed with the table, and the output marks the level column (acceptable, and it has troubleshooting value).

**Query helper (for mock-comm validation)**: `GetHostByIp(ip)` →
- level=0 and form_type=server → a single leaf (that server);
- level=0 and form_type=pod → the row is a **board-level IP**: a POD-form hostfile line must use a pod-level IP, and hitting a board-level IP immediately reports an error (this keeps the line granularity of a hostfile uniform and prevents the "partial pod participation" ambiguity);
- level=1 → queries the Server table through (pod_id, srv_id) to obtain all board leaves of the POD (expanded in ascending board_id order).

### 4.3 mock-comm validation rules (all fail-fast)

| # | Rule | Error example |
|---|------|---------|
| V1 | The ip must hit the Host table (at the server level or pod level), that is, belong to the static topology that has been `start`ed | `hostfile ip X is not in the cluster topology` |
| V2 | The (pod_id, server_id[, board_id]) obtained through the reverse lookup of the ip must match the communicator configuration of this run (the yaml leaf set) | `ip X corresponds to spY/srvZ, which is not declared in the communicator configuration` (that is, "validate whether the ip matches the superpod id/server id") |
| V3 | An ip must not appear more than once in the hostfile | `hostfile ip X is duplicated` |
| V4 | **rankNum must be strictly equal** (the Q1 decision): a server line == the yaml card count of that server; a pod line == the total yaml card count of the POD (after expansion, every board is fully configured) | `hostfile ip X rankNum=N is inconsistent with the card count M in the communicator configuration` |
| V5 | **The sets must be fully consistent** (the Q3 decision): the leaf set expanded from the hostfile == the yaml leaf set, no more and no less | `spY/srvZ declared in the yaml does not appear in the hostfile` / `the hostfile contains leaves not declared in the yaml` |
| V6 | Σ rankNum == yaml meta.rankNum | `The total rank count in the hostfile is inconsistent with meta.rankNum` |
| V7 | **ranktable mode permutation validation** (added in the completeness review): when a user-supplied file is used with `mock-comm ranktable`, the explicit `rank_id` set must be a permutation of `[0, rank_count)` (duplicates, out-of-range values, and missing values all report errors) — out-of-order values are legal, and non-permutations are illegal | `ranktable rank_id is invalid: duplicate value X / out-of-range value Y / missing value Z` |

**V4/V5 error message guidance requirements (added in the completeness review)**: mpirun on a physical machine allows `-n` to be smaller than the sum of slots (partial participation), while V4/V5 of this tool require the hostfile and the yaml to be **strictly consistent as full sets** — the entry point for trimming the member boundary is the yaml rather than the hostfile. Therefore, the V4/V5 error messages must carry guidance:
`This tool uses the communicator yaml as the member boundary (the hostfile determines only the order); if only some servers or some cards need to participate, first trim the leaf declarations or the ranks list in the yaml to make it consistent with the hostfile`.
The README usage instructions must also document this difference from physical machines.

### 4.4 Internal data flow transformation

```
ParseHostfile (newly added, in the same layer as src/utils/sim_common_api.cc)
  → ordered leaf list [(podId, serverId, boardId, rankNum)]   (POD lines are expanded in ascending board order)
  → BuildCommConfigFromTopoMeta / CreateRankTableFile: the traversal order is changed to consume this ordered list
     (without a hostfile, it degrades to ascending map order, and the behavior remains unchanged)
  → The rank_id in ranktable.json is blocked consecutively in line order (rank_list is output in ascending rank_id order)
```

The runtime side does not need to perceive the hostfile: `ParseTopoMetaFromRankTableFile` (db_sim_runner_common.cc:145) and `ParseRanktable` (topo_ascend_cluster_parser.cc:1841) are changed to build the mapping **based on the explicit `rank_id` field in the ranktable** (this fixes the current defect of "discarding rank_id and rebuilding in map order", that is, the known issue noted in the RecordRankEidMapFromRankTableFile comment), and the ranktable becomes the only source of truth on the runtime side.

### 4.4.1 Runtime-side mapping source switch (a key specification, added in the completeness review)

**Current defect**: in yaml mode, `RefreshTopoMetaConfig` writes the **yaml name** into `TopoMetaConfig.file_name`. On the runtime side, the service process calls `LoadCommConfigData` (db_sim_runner_common.cc:259-278) → `ParseCommConfigData` (:1482-1500); when it finds that fileName≠"ranktable", it goes through `ParseTopoMetaYaml` and **re-parses in map order** — the hostfile (a CLI parameter, not persisted to the database) and the hlt mapping (which exists only in the generated data/ranktable.json) are lost entirely on this path. Without the switch, in hostfile/hlt mode every service process still obtains the map-order mapping and locates the **wrong server** by rank.

**Specification (must be implemented)**:

1. When mock-comm completes in yaml mode, `TopoMetaConfig.file_name` is uniformly changed to record **`"ranktable"`** (in yaml mode, `data/ranktable.json` has necessarily been generated — `CreateRankTableFile` is executed when `COMM_DOMAIN_UNINIT && !withRanktable`, and the two modes converge on the same carrier); the original yaml name can be stored in a separate information field or in logs for manual tracing.
2. The runtime-side `LoadCommConfigData` therefore always goes through `ParseTopoMetaFromRankTableFile` (the enhanced S1: the explicit rank_id is kept, and the leaf order = the first-appearance order of rank_id) to build `servers[]` and `ranks[]`; **the direct parsing path of `ParseTopoMetaYaml` is retained only on the mock-comm generation side** (the host process).
3. Derived benefit: the `servers[]` order = the ranktable leaf order = the hostfile line order → the `HCCL_VM_SERVER_INDEX` semantics (§4.5) are automatically consistent and require no additional transfer.
4. Rejected alternative: extending TopoMetaConfig to store the hostfile/hltRankInfo paths and "replaying" the generation logic on the runtime side — this introduces a second source of truth, complicates consistency validation on both sides, and violates the principle of "the ranktable as the only source of truth".

The corresponding changes fall under the `db_sim_runner_common.cc` rows and the S1/S4 steps in §8; the UT anchor is UT-S1-07 (§12.1).

### 4.5 Impact on existing mechanisms

- `HCCL_VM_SERVER_INDEX` (pytorch): it indexes `g_comm_config_data.servers`, and the subscript order is the leaf order → when a hostfile exists, it automatically becomes the hostfile line order (the documentation must note: server number = leaf number = the order after the hostfile lines are expanded).
- `GetServerKeyByRankId` (:1559): changes from the consecutive rankOffset block query to an explicit per-rank query (the RankEntry in §5.2).
- The total rank count calculation for process monitoring RoundSlotArm (subcmd_mock_comm.cc:23/:97 `ResolveTotalRankNum`) is not affected (the total count remains unchanged).

### 4.6 Known modeling differences (F5, not included in this phase)

In POD form, the simulated service process `aclrtGetDeviceCount()` returns 8 (the board view, per the comment at topo_ascend_cluster_parser.cc:647-649), while a 64-card POD host on a physical machine returns 64.
**Argument that P1/P2 correctness is not affected**: hccl_test computes `dev_id = rank % 64` on a physical machine and `dev_id = rank % 8` in simulation; after the simulation locates the serverKey through the rank→board block, the logic_id within the board hit by `rank % 8` and the POD-level local_id derived from `rank % 64` on a physical machine point to **the same physical NPU** (local_id = board×8 + the id within the board, and the conventions on both sides are structurally identical). Only cases that branch on the dev_count value itself can perceive the difference.
**Applicable boundary (added in the completeness review)**: the preceding "formula self-adaptation" argument covers only **expressions computed at runtime** (for example, `rank % aclrtGetDeviceCount()` in hccl_test); it does not hold for **fixed configuration files** (the devId hard-coded in hltRankInfo) — a POD-form file from a physical machine uses the host-global convention (0..63) and must be converted to the board-leaf convention per §5.3 before entering the simulation.

---
## 5. Feature F2: Global hltRankInfo Mapping

### 5.1 Mode Determination and File Discovery (Q6 decision: pure file existence check, no new mock-comm parameters)

mock-comm and the runtime-side stubs share **the same mode determination helper** (to keep both sides consistent):

```
1. HCCL_VM_ENABLE_PYTORCH=1        → pytorch mode (if hltRankInfo is discoverable at this point → mutual exclusion error)
2. The path specified by $HLT_RANK_INFO exists → hlt mode
3. ./hltRankInfo exists (cwd)      → hlt mode
4. Otherwise                       → default mode (modulo, current behavior)
```

- For the current status of the `HLT_RANK_INFO` environment variable, see §3.2: hlt consumes it only on the TORINO procs path, and the MPI main entry hard-codes
  `./hltRankInfo`. The tool side supports both discovery methods. **Users are advised to run `export HLT_RANK_INFO=<absolute path>`**
  (mock-comm and mpirun inherit it in the same (hvm) shell, so both sides resolve the same file) and to place
  `./hltRankInfo` in the service cwd following real-machine conventions for the hlt service code to read on its own.
- **Explicit printing at startup (risk R4 mitigation)**: The file existence check acts as an implicit global switch. To prevent a silent switch to
  "one-sided/wrong-side resolution" caused by cwd leftovers or different cwds on the two sides, mock-comm prints
  **once explicitly** when it runs, and each service process prints **once explicitly** at its first mode determination:
  `rank mapping mode = default|hlt|pytorch`, the discovery method (env/cwd), and **the absolute path of the resolved file**.
  If the mock-comm and runtime-side prints disagree, users can spot it visually.
- Mode consistency fallback: After the runtime side resolves (devId, rankId) from the file, it **cross-validates** them
  against the rank mapping derived from the ranktable (the rankId must exist, and the device must match); any mismatch
  triggers an error. This covers the confusion scenarios of "the file is modified after mock-comm runs / the two sides
  read different files". No mode-flag field is introduced.

### 5.2 Unified Memory Model: Explicit RankEntry (replacing the contiguous rankOffset block)

```cpp
// include/runtime_state/db_sim_runner_common.h (CommConfigData extension)
struct RankEntry {
    uint32_t rankId;        // hcclRankid (explicit ranktable value; == mpiRank in default mode)
    uint32_t mpiRank;       // == rankId in default/hostfile mode; == file row number in hlt mode
    uint64_t serverKey;     // leaf node
    uint32_t logicDevId;    // == Device.logic_id == nodeMeta index
    uint32_t phyDevId;      // nodeMeta[logicDevId]
};
struct CommConfigData {
    std::string fileName;
    std::vector<CommConfigServer> servers;  // in leaf order (hostfile row order or map order)
    std::vector<RankEntry> ranks;           // indexed by rankId; built from explicit ranktable rank_id
};
```

- The model remains a **process-level in-memory cache** (LoadCommConfigData is loaded once per process). The persistent
  carriers reuse ranktable.json + hltRankInfo + the Device/Host tables, and **no new DB tables/JSON carriers are added**
  (review conclusion).
- `GetServerKeyByRankId`: iterates over ranks or indexes directly by rankId (rankId is a permutation of [0, N)).
- The rankOffset field is retained (for the pytorch branch and compatibility purposes) but is no longer the basis for
  runtime-side lookup.

### 5.3 Global hltRankInfo File Contract

```
16            ← first row: global rankSize
0,3           ← row i (0-based): devId,rankId; row order == MPI rank order
1,2
...
```

- Rationale for row order = MPI rank: in single-machine simulation all hostnames are identical, so hlt
  `local_rank == proc_rank` (degenerated hash counting, hlt_hccl_base_comm.cc:1939-1969).
- **File convention = simulation leaf convention (corrected in the completeness review; the first column is the physical
  id)**: `devId` is the **physical id within a leaf** (the device physic id; server form = 0..D-1 within a server;
  POD form = **0..7 within a board**), and the hlt test case converts it to the logicId through
  `drvDeviceGetIndexByPhyId` and then calls `aclrtSetDevice(logicId)`. The row order is the concatenation in
  **leaf order** (hostfile rows expanded; yaml map order when no hostfile exists). The two forms relate differently
  to real-machine artifacts:
  - **Server form**: a real-machine host is a leaf. The per-host files from qqtest `generate_hlt_rank_info`
    (devId 0..rank_num-1) can be **concatenated directly with `cat`** to obtain the global file.
  - **POD form**: a real-machine POD host file has 64 rows with devId 0..63 (**host-global convention**;
    qqtest defaults to `range(rank_num)`, mpi_gstool_utils.py:481-489) and **cannot be concatenated directly with
    `cat`** (devId 8..63 falls outside the board-leaf physical id domain [0, 8)). A **convention conversion** is required:
    ```
    Split the 64 rows of the POD host into 8 board blocks in rank order
    (block b = the b-th board of the POD; the block partition matches the rank
    blocks of the communicator configuration); for each row within a block:
      Verify devId / 8 == b (otherwise the rank is bound to a card across boards,
      which conflicts with the simulation board-leaf model; report an error)
      devId' = devId % 8
    ```
    The conversion + concatenation utility is upgraded from "optional" to a **mandatory companion for the POD-form
    hlt scenario** (see §7), and the conversion rules are also documented in the user documentation.
  - Note: The "formula self-adaptation" equivalence argument in §4.6 holds only for **expressions computed at
    runtime** (`rank % aclrtGetDeviceCount()` in hccl_test). It does not hold for a **fixed file** such as
    hltRankInfo, whose convention must be converted explicitly.
- **Concatenation contract (solution A, review-confirmed)**: The row segments of the global file align with the leaf
  rank blocks; rankId allows an arbitrary permutation (this is the essential difference between hlt and the modulo
  approach).
- W3 error-message enhancement: when `phyDevId` is not in the physical id set of the leaf nodeMeta and the leaf is a
  POD board, append the hint "A POD host-global convention (devId 0..63) appears not to have been converted. Check
  whether devId has been taken modulo the board (§5.3 conversion rules)."
- The tool parsing rules are **semantically aligned item by item** with hlt `gethltRankInfo`
  (hlt_procs_test_main.cpp:412-462) (first-row rankSize, comma-separated `devId,rankId`, blank rows skipped, and a
  stoi exception reported as an error), which prevents the tool and the service from interpreting the same file
  differently.

### 5.4 mock-comm Side: Synthesis and Validation

Synthesis process (hlt mode):

1. Determine the ordered leaf list (hostfile first; otherwise yaml map order) → MPI rank block partitioning;
2. Parse the global hltRankInfo → `[(phyDevId_i, rankId_i)]` (i = mpiRank; the first column is the physical id within
   a leaf);
3. Validation (W series, fail-fast):

| # | Rule |
|---|------|
| W1 | Row count == first-row rankSize == Σ leaf card counts == yaml meta.rankNum |
| W2 | `{rankId_i}` is a permutation of `[0, N)` (hcomm requires rank_id to be globally unique and within range) |
| W3 | `phyDevId_i` ∈ the **physical id set** of the leaf nodeMeta (row segments align with leaf blocks, that is, the concatenation contract) |
| W4 | phyDevId values do not repeat within the same leaf block (otherwise two ranks are bound to the same card) |

4. Generate `data/ranktable.json`: the entry of MPI rank i → `rank_id = rankId_i` (layer 1, following the file) and
   `phyDevId = phyDevId_i` (the original value in the first column of the file); `logicDevId` = the index of the
   physical id in nodeMeta (layer 2 reverse lookup; the assertion `nodeMeta[logicDevId] == phyDevId_i` inside
   `CreateRankTableFile` closes the loop); `Device.logic_id` remains the nodeMeta index (the Device table needs no
   change); rank_list is output in ascending rank_id order;
5. `RecordRankEidMapFromRankTableFile` (:431) works as usual (rank_id is already the true value, so peer resolution
   in estimate is automatically correct).

### 5.5 Runtime-Side Resolution Chain (hlt mode)

```
mpiRank (env OMPI_COMM_WORLD_RANK / PMI_RANK)
  → hltRankInfo[mpiRank] → (phyDevId, true rankId)
  → true rankId → CommConfigData.ranks[true rankId] → serverKey / logicDevId / phyDevId
  → the hlt test case converts the id through drvDeviceGetIndexByPhyId(phyDevId) → aclrtSetDevice(logicId)
    → Device(serverKey, logic_id==the converted logicId) → deviceKey
```

Modification points:

| Location | Change |
|----------|--------|
| `GetRankIdByMPI` (db_sim_runner_common.cc:1417) | Adds an hlt branch: reads the file to obtain the true rankId (fixes defect ④: AICPU payload / device-side identity) |
| `GetServerKeyByRankId` (:1559) | Contiguous block → RankEntry lookup (fixes lookup under permutation) |
| `aclrtSetDevice` (aclrt_device_stub.cc:98) | Cross-validates the input logicId against "the logicId converted from the file phyDevId" (the logicDevId derived from the ranktable; when ranks[] is not built yet, fall back to a reverse lookup through the phyIds cached for the communicator); **reports an error fail-fast on mismatch** (Q7 decision); payload.rankId = true rankId |
| `HcclCommInit*` / `BuildWorldMember` (hccl_comm_stub.cc:138) | No change required (HcclGetRankId takes the true value, so it is naturally correct; for the mismatch protection boundary, see §5.7) |
| ranktable rank_id | mock-comm already generates true values → hcomm `GetPeer(myRank)` hits the correct entry (fixes defect ③, and CheckRankGraphAddrs passes) |

### 5.6 estimate Mode Support (Q8 decision: included in this phase)

- estimate single process with `-np 1`: mpiRank=0 → row 0 of hltRankInfo → `ran_ids[0]/dev_ids[0]`;
- The `MPI_Comm_size` interception (src/proxy/level0/mpi_stub.cc:99, reads ranktable rank_count) is unaffected;
- Peer rank resolution goes through `RankEidMap` (rank_id is already the true value) and is automatically compatible;
- The 0xFFFF sentinel and single-server fallback logic of `GetRankIdByMPI` are retained;
- **Direct-run boundary (added in the completeness review)**: when the hlt branch cannot obtain mpiRank (no mpirun
  and no `OMPI_COMM_WORLD_RANK`/`PMI_RANK`, for example a direct python/script run):
  - **estimate mode**: resolves with mpiRank=0 by default (consistent with the semantics that estimate constructs
    only the rank0 execution path) and prints a WARN;
  - **normal mode**: **reports the error** `hlt mode relies on MPI environment variables to locate the hltRankInfo
    row number. Start through mpirun (or confirm estimate mode).` No silent fallback is performed (to prevent the
    confusion where all processes land on row 0 in a multi-process direct run);
- New estimate+hlt integration cases are added for verification (covering both the `-np 1` and direct-run branches).

### 5.7 Boundaries and Mutual Exclusion

- hlt mode and pytorch mode are mutually exclusive (determination order in §5.1; hitting both triggers an error);
- The hlt non-MPI fork path (§3.2) is out of scope for this phase;
- hltRankInfo exists but the service is not hlt (for example, hccl_test is running): mode determination treats file
  presence as hlt. The documentation must state clearly "do not leave hltRankInfo in the cwd or environment before
  running hccl_test", and cross-validation reports a fallback error.
  **Review decision (closed during P2 verification)**: no runtime second interception of rankId at the `HcclCommInit*`
  layer. Rationale: with an identity-form file, hccl_test and an hlt service pass exactly the same parameters at the
  API boundary, so "whether the current service is hccl_test" cannot be reliably determined; with a permutation-form
  file, the `aclrtSetDevice` devId cross-validation already covers observable mismatches.
  Deep crashes on mismatch (for example, rankId permuted while devId happens to match the modulo result) are the
  **user's configuration responsibility**. A prominent warning in README §4.3.5 replaces runtime interception, and
  such issues are not fixed as tool defects.

---

## 6. Feature F3: Pytorch Environment Variable Consolidation (zero behavior change)

The external contract is unchanged: the semantics of `HCCL_VM_ENABLE_PYTORCH` / `HCCL_VM_SERVER_INDEX`, the setup
timing (export before start), and the usage described in pytorch_guide.md all remain the same.

Internal consolidation:

1. **Policy unification**: `logicDevId = pytorchMode ? deviceIdx : rankId % N`
   (topo_ascend_cluster_parser.cc:1181) is split into two policy values of RankPlanGenerator:
   - `sequential-modulo` (shared by default/hlt/hostfile): `rankId % N`
   - `local-order` (pytorch): `deviceIdx`
   The two differ only under non-uniform-card topologies (the original motivation for introducing pytorchMode), and
   their outputs are bit-for-bit identical in uniform-card scenarios.
2. **Resolution-chain unification**: the pytorch branch `global rankId = input logicDev + servers[idx].rankOffset`
   (:1454) is changed to `RankEntry(serverKey==servers[idx].serverKey && logicDevId==input).rankId`
   (equivalent under contiguous uniform cards and more general under permutation/non-uniform cards).
3. **hostfile compatibility is gained automatically**: servers[] is arranged in leaf order, and
   `HCCL_VM_SERVER_INDEX` indexes that order.
4. estimate combination: pytorch uses no MPI and does not stack with estimate, so the status quo is kept.

Regression baseline: the 118 (single server)/128 (dual server) cases in pytorch_guide.md produce bit-for-bit
identical outputs.

---

## 7. Deferred and Excluded Items

**Scope principle (review clarification)**: this phase focuses only on the compatibility solution for the
**three configuration inputs: hostfile, hltRankInfo, and the communicator yaml** (corresponding to the P1 order,
the layer 1 priority source, and layer 2 card selection respectively; see §1.2 / §4.1.1).
Adapting service-side environment variables — `HCCL_TEST_USE_DEVS`, `HCCL_USE_DEVS`,
`ASCEND_RT_VISIBLE_DEVICES`, and `HCCL_LOGIC_SUPERPOD_ID` — is **set aside as a whole and not adapted for now**:
the tool currently does not consume these variables, so setting them aside does not affect existing features.
Compatibility work starts after the three-input solution is delivered and stable (Appendix B serves only as
background reference). The only exception is `HLT_RANK_INFO`, which is the file discovery mechanism of hltRankInfo
and falls within the F2 scope (§5.1).

| Item | Status | Description |
|------|--------|------|
| `HCCL_TEST_USE_DEVS` (F4) | Deferred | RankPlanGenerator reserves the `use_devs` policy slot: `logicDevId = sorted_devs[rank % size]`. At implementation time, mock-comm reads this environment variable and validates that the list ⊆ the leaf logicId domain and len == the rank block size per leaf. For details of the variables, see Appendix B.2.2 (for the hlt variant `HCCL_USE_DEVS`, see B.2.3) |
| hlt `mpi_get_para` offset formula `(rank+4)%16` | Deferred | Also a P2 policy extension, to be resolved together with F4 |
| POD-form device view 8 vs 64 (F5) | Not included in this phase | See the argument in §4.6. For full alignment (Server row = pod, physical_id 0-63, used_dev_num=64), a separate project is recommended |
| hlt non-MPI fork path | Not included | Naturally compatible with the `mock-comm ranktable` mode |
| Global hltRankInfo concatenation/conversion utility | **Mandatory for the POD form** | Server form: the real-machine per-host files concatenate directly with cat. POD form: a real-machine host file uses the devId 0..63 global convention and **must be converted** (board blocks + devId%8, see §5.3) before use. The conversion + concatenation script is delivered with S5 and is not optional |

---

## 8. Change List

| File | Change | Feature |
|------|------|------|
| `asset/generate_cluster_topo.sh` (Step E :775-828) | servers_info.json adds the top-level `pod_host_list` (pod-level host IP/EID, `AA.BB.255.0` reserved segment, board_num≤254 validation); `generate_server_topo.sh`/`allocate_eid.sh`/rootinfo/topo.json need zero changes | F1 |
| `include/topo/topo_cluster_ir.h`, `src/topo/topo_cluster_parser.cc` | The IR `Server` adds `podHostEid`; parses `pod_host_list` (empty by default, backward compatible) | F1 |
| `include/runtime_state/sim_models.h` (Host :79-85), `include/runtime_state/db_sim_runner_ops.h` (:71) | The Host table adds `level` (0=leaf level/1=pod level) and the `pod_id/srv_id` fields (Version bump; the release notes state that running start again is required) | F1 |
| `src/runtime_state/db_sim_runner_ops.cc` | `GetHostSize`(:82) adds a level=0 filter (R3); `InsertRunner`(:98) is naturally immune through the sentinel design and needs no change | F1 |
| `include/runtime_state/db_sim_runner_common.h` (:49-63) | CommConfigData adds `std::vector<RankEntry> ranks`; RankEntry definition | Foundation |
| `src/topo/topo_ascend_cluster_parser.cc` | `InitServer`(:1720) appends pod-level Host rows; `CreateRankTableFile`(:1103) becomes policy-based + leaf order; `ParseRanktable`(:1841) retains explicit rank_id | F1/F2/F3 |
| `src/utils/sim_common_api.cc` | Adds `ParseHostfile` (ip:rankNum, including pod IP expansion); `ParseTopoMetaYaml`(:266) unchanged | F1 |
| `src/runtime_state/db_sim_runner_common.cc` | `BuildCommConfigFromTopoMeta`(:214) in leaf order + builds RankEntry; `ParseTopoMetaFromRankTableFile`(:145) by explicit rank_id; **`RefreshTopoMetaConfig`(:1502) records "ranktable" in yaml mode + `LoadCommConfigData`(:259) always rebuilds through ranktable (§4.4.1 mapping-source switch, gap 1 fixed)**; `GetRankIdByMPI`(:1417) unifies the three modes (including the estimate direct-run boundary in §5.6); `GetServerKeyByRankId`(:1559) per-rank lookup; shared mode determination helper; hltRankInfo parsing (semantically aligned with gethltRankInfo) | F1/F2/F3 |
| `src/cmd/subcmd/subcmd_mock_comm.cc` | `--hostfile` parameter; V1~V7 / W1~W4 fail-fast validation (V4/V5 messages contain trimming guidance; V7 = rank_id permutation validation in ranktable mode) | F1/F2 |
| `src/proxy/level2/aclrt_device_stub.cc` | **Actually zero changes** (see implementation-record deviation 2 in Appendix A: the devId fail-fast is consolidated in GetRankIdByMPI) | F2 |
| `asset/convert_hlt_rank_info.py` (new) | Real-machine per-host hltRankInfo → simulation global file: server-form concatenation / POD-form `--pod` conversion (devId%cbp + cross-board validation) | F2 |
| `src/proxy/level0/mpi_stub.cc` | Unchanged (the estimate interception logic is compatible) | — |
| `docs/rank_mapping_extension_design.md` (this document) | New | — |
| `README.md`, `docs/pytorch_guide.md`, `docs/faq/` | Usage updates: hostfile usage (including **differences from real-machine mpirun**: membership boundaries are trimmed by yaml and hostfile determines only the order), HLT_RANK_INFO conventions, **POD-form hltRankInfo convention conversion instructions (§5.3)**, SERVER_INDEX = leaf-index explanation, and hltRankInfo leftover warning | F1/F2/F3 |
| Test scripts/cases | See §10 | All |

---
## 9. Compatibility Matrix

| Scenario | Current State | After Modification | Behavior |
|------|------|--------|------|
| hccl_test default modulo (yaml, without hostfile) | ✓ | default mode | **Bitwise identical** |
| hccl_test unequal card counts (1-card + 2-card documented scenario) | ✓ | default mode | **Bitwise identical** (the modulo policy is retained) |
| pytorch 118/128 | ✓ | local-order policy + RankEntry lookup | **Bitwise identical** |
| mock-comm ranktable mode | ✓ | ParseRanktable is changed to retain rank_id + V7 permutation validation | Equivalent for sequential input; an out-of-order ranktable changes from "incorrect reconstruction" to "correct parsing"; illegal permutations (duplicated/out-of-range/missing) are rejected by V7 |
| estimate mode (default) | ✓ | Unchanged | Bitwise identical |
| estimate + hlt | ✗ | **Newly supported** | Row 0 parsing |
| hostfile ordering (out-of-order across supernodes) | ✗ | **Newly supported** | V1–V6 validation |
| hltRankInfo (identity file where rankId==mpiRank) | ✗ (ranktable pairing may be incorrect) | **Newly supported** | Consistent with the default result (when validation passes) |
| hltRankInfo (out-of-order rankId) | ✗ | **Newly supported** | W1–W4 validation + fail-fast |
| HCCL_TEST_USE_DEVS | ✗ | Deferred | Policy bit reserved |

---

## 10. Verification Plan

### 10.0 Core Requirement Acceptance Regression (A/B scenarios, run throughout development, highest priority)

The two original requirements of this modification — **① out-of-order rankid (hostfile-driven) and ② hltRankInfo file mapping** —
are solidified into three acceptance scenarios. After each related Step is completed during development, you must regress the
corresponding scenarios with focus; run them in full at milestones (M2/M3/M5). Any assertion failure blocks the merge.

**Scenario A: out-of-order rankid (hostfile-driven, acceptance requirement 1.1)**

- Topology: reduced equivalent scenario (fast, run with every commit) — 2 superpods × 2 servers each × 2 cards each = 8 ranks,
  hostfile rows interleaved: `sp0/srv0 → sp1/srv0 → sp0/srv1 → sp1/srv1`;
  full scenario (run at milestones) — the example topology in §1.3 (superpod0: server1(8)+server2(8)+pod2(64),
  superpod1: pod1(64), 144 ranks in total, including pod-level IP rows).
- Assertions:
  - A1 The rank_id values in ranktable.json form consecutive blocks following the hostfile row order (reduced scenario:
    the srv block order equals the row order; full scenario: server1=0-7, server2=8-15, pod1=16-79, pod2=80-143);
  - A2 **Required by the original requirement**: the rankid set of the same supernode is non-consecutive (superpod0={0-15,80-143}),
    and the rankid set of a different supernode is consecutive (superpod1={16-79});
  - A3 For each rank_id, the net_instance_id/device_id correctly pairs with the leaf it belongs to (no misalignment in rank_id→device);
  - A4 End to end: run hccl_test alltoall with `mpirun -np N`; CheckRankGraphAddrs passes, the Communicator table
    rank_id/deviceKey values are correct, and the checker is green;
  - A5 Runtime logs verify that rank→server resolution follows the hostfile block order (GetCurServerId hits the correct serverKey).
- Execution timing: when S4 is completed (reduced + full); after each of S5/S6/S7 is completed, rerun the reduced scenario
  (to prevent regression); full run in S8.

**Scenario B: hltRankInfo file mapping (acceptance requirement 1.2)**

- Input: global hltRankInfo (16 ranks, `ran_ids` is a **non-identity permutation** and `dev_ids` is non-sequential,
  for example `rankId sequence = [5,0,7,1,...]`), with a matching yaml (2 servers × 8 cards);
  control group: identity file (`i,i` on each row).
- Assertions:
  - B1 W1–W4 validation passes (legal file); the ranktable generated from the identity file is **bitwise identical** to the default mode;
  - B2 Out-of-order file: the ranktable rank_id equals the true value from the file, and the rank_id↔device pairing follows the file
    (`rank_id=ran_ids[i]` ↔ `(leaf L(i), nodeMeta[dev_ids[i]])`);
  - B3 End to end: run hlt with `mpirun` (`gstool ccl_hlt_test.so new_hlt_test_main,...`);
    the service rankId of each process equals the file value; CheckRankGraphAddrs passes; **the Communicator table rank_id equals
    the true rankId (≠MPI rank, proving the out-of-order mapping)**; AICPU payload.rankId equals the true value;
  - B4 estimate+hlt: runs successfully with `-np 1`; the peer rank is resolved correctly through RankEidMap (true values);
  - B5 All negative cases are triggered: W2 (non-permutation) / W3 (devId out of range) / W4 (duplicate cards on the same leaf) /
    fail-fast on aclrtSetDevice devId mismatch / the cross-validation error after the file is tampered with following mock-comm.
- Execution timing: run B1/B2/B5 when S5 is completed (generation-side assertions); run all when S6 is completed;
  rerun in S7/S8 to prevent regression.

**Scenario C: A+B combination (hlt test cases use hostfile, the complete form of the two stacked requirements)**

- Out-of-order hostfile leaves + out-of-order hltRankInfo rankId (row segments aligned with the hostfile block partitioning,
  per the §5.3 splicing contract);
- Assertions: C1 the ranktable satisfies both A1–A3 and B2; C2 the hlt end-to-end test passes (same as B3);
  C3 W3 validation is aligned with the hostfile block partitioning (files with misaligned blocks are rejected).
- Execution timing: first run when S6 is completed; full run in S8.

### 10.1 Regular Verification Items

**Regression (zero-change commitment)**
1. default: run `mock-comm 112/118/128` + hccl_test alltoall/reduce_scatter with `mpirun -np N`,
   and verify that ranktable.json, the Communicator table, and the checker results are bitwise identical to those before the modification;
2. unequal card counts: rerun the (1-card, 2-card) topology from `ranktable_rankid_device_conflict_analysis.md`;
   CheckRankGraphAddrs passes;
3. pytorch: run the full pytorch_guide.md 118/128 workflow; the output is consistent.

**New features**
4. hostfile: build the example topology in §1.3 (superpod0×2 servers + superpod1×1 pod + superpod0×1 pod),
   and verify that rank blocks follow the row order (non-consecutive within the same supernode / consecutive across supernodes)
   and that each V1–V6 error branch is triggered;
5. POD-level IP: an `ip:64` row hits the pod-level Host record (level=1) and expands in ascending board order;
   in POD mode, a row using a board-level IP reports an error (the §4.2 query helper rule); an old cluster model
   (without pod_host_list) reports an error prompting you to regenerate the cluster topology;
6. hlt: run `gstool ccl_hlt_test.so new_hlt_test_main,...` (mpirun) separately with a global hltRankInfo identity file
   (result==default) and an out-of-order file (ran_ids shuffled), verifying the ranktable rank_id, the AICPU payload rankId,
   the Communicator table, CheckRankGraphAddrs, and the mpiRankmap semantics;
7. hlt negative cases: each W1–W4 validation branch; fail-fast on the devId cross-validation; the cross-validation fallback
   for files tampered with after mock-comm;
8. estimate+hlt: runs successfully with `-np 1`; RankEidMap resolves peers correctly.

**Consistency self-check (recommended to implement as built-in assertions in mock-comm)**
9. After the ranktable is generated, read it back and verify that `rank_id → (server, phyDev)` fully matches RankEntry
   (that is, the "path A/path B" consistency requirement in the conflict analysis document is closed at generation time).

---

## 11. Step-by-Step Code Development Workflow

### 11.0 Overview and Dependencies

```
S0 Baseline preparation (no code changes, archive the comparison baseline)
   │
S1 Basic data model (RankEntry + ranktable retains rank_id)        ←pure refactoring, zero behavior change
   │
S2 Generation-side strategization (RankPlanGenerator skeleton, F3 generation-side normalization)    ←pure refactoring, zero behavior change
   │
   ├─ S3 F1 static topology side (pod-level host IP data link)            ←backward-compatible extension
   │     │
   │     └─ S4 F1 mock-comm side (ParseHostfile + V validation + order integration)
   │           │
   ├─ S5 F2 hltRankInfo generation side (mode determination + W validation + ranktable synthesis)
   │     │
   │     └─ S6 F2 hltRankInfo runtime side (GetRankIdByMPI hlt branch + fail-fast + estimate)
   │
   └─ S7 F3 pytorch runtime-side normalization (depends on S1 RankEntry)          ←pure refactoring, zero behavior change
               │
S8 Documentation wrap-up + consistency self-check + full regression (run all of verification plan items 1–9 in §10)
```

- Recommended serial order: S0→S1→S2→S3→S4→S5→S6→S7→S8 (consistent with the review discussion order);
  S7 depends only on S1 and can run in parallel with S4–S6.
- Unified workflow for each step: coding → compile with `./build.sh` → `test/run_ut.sh` (related directories) →
  integration verification for the step → gate comparison (against the S0 baseline) → commit (one commit per Step, for easy rollback).
- Risk control principles: S1/S2/S7 are pure refactoring (gate = bitwise identical to the baseline); S3 is a backward-compatible
  extension (old cluster models / old servers_info.json must keep working as usual); S4/S5/S6 are new features
  (the original path must be taken when there is no hostfile / no hltRankInfo; the switches are naturally isolated).

---

### S0 Baseline Preparation (0.5 days, no code changes)

| Item | Content |
|----|------|
| Purpose | Solidify the comparison baseline for the "bitwise identical" regression |
| Actions | ① Full build with `./build.sh` + full UTs with `test/run_ut.sh`, confirming the baseline is green; ② run `mock-comm 112/118/128` + `mpirun -np N hccl_test` (the README §3.2.2 workflow), archiving `data/ranktable.json`, the Communicator/Device/Host table dumps from `hccl_sim.db`, and service logs; ③ run and archive one round of the unequal-card-count topology (the 1-card + 2-card scenario in the conflict analysis document); ④ pytorch 118/128 — **record SKIP + reason when the environment is unavailable**; logical equivalence is covered by the UT-S7-01 matrix that does not depend on the torch environment (risk R7) |
| Comparison normalization (R7) | "Bitwise identical" applies only to **deterministic artifacts**: ranktable.json is compared in full (no timestamp/auto-increment fields); DB dumps compare only the **service field projections** (strip the auto-increment primary key id and compare semantic columns such as pod_id/server_id/board_id/logic_id/physical_id/rank_id/device); after timestamps/PIDs are stripped from logs, only key assertion lines are compared (Init Rank/deviceKey/CheckRankGraphAddrs result lines) |
| Output | Baseline artifacts in `archive/baseline_<date>/` |
| Gate | The baseline itself is fully green |

### S1 Basic Data Model: RankEntry + ranktable Retains Explicit rank_id (2–3 days)

| Item | Content |
|----|------|
| Purpose | Break the runtime dependency of A2/A1: change the rank mapping from "rankOffset consecutive-block derivation" to an "explicit per-rank table" |
| Prerequisites | S0 |
| Changes | ① `db_sim_runner_common.h`: add `RankEntry{rankId, mpiRank, serverKey, logicDevId, phyDevId}`, and add `ranks` to `CommConfigData` (§5.2); ② `db_sim_runner_common.cc`: `ParseTopoMetaFromRankTableFile`(:145) parses the explicit `rank_id` (net_instance_id locates the leaf and device_id locates the phyId) and produces ranks[]; `BuildCommConfigFromTopoMeta`(:214) fills ranks[] synchronously under the default traversal order (rankId=mpiRank=ordinal, logicDevId=rankId%D); `GetServerKeyByRankId`(:1559) is changed to look up ranks[] (falls back to the old rankOffset logic for defense when it is empty); ③ `topo_ascend_cluster_parser.cc`: `ParseRanktable`(:1841) likewise retains rank_id (host-side ranktable mode) and adds **V7 permutation validation** (the rank_id set is a permutation of [0,rank_count)); ④ **mapping source switch (§4.4.1, gap 1 fix)**: `RefreshTopoMetaConfig`(:1502) in yaml mode records `"ranktable"` instead; the runtime-side `LoadCommConfigData`(:259) always rebuilds servers[]/ranks[] through the enhanced `ParseTopoMetaFromRankTableFile` (direct yaml parsing remains only on the generation side) |
| Unit tests | UT-S1-01~08 (§12.1): out-of-order rank_id parsing, ranks[] construction, old/new path equivalence, zero golden diff, **proxy rebuild through ranktable (UT-S1-07)**, V7 negative cases (UT-S1-08) |
| Integration verification | Rerun S0 baseline regressions 1/2: ranktable.json bitwise identical, test cases pass, Communicator table consistent |
| Gate | **Zero behavior change in default mode** (bitwise comparison) |

### S2 Generation-Side Strategization: RankPlanGenerator Skeleton (1–2 days)

| Item | Content |
|----|------|
| Purpose | Break A3: parameterize the rank→device decision in `CreateRankTableFile`, and complete the F3 generation-side normalization |
| Prerequisites | S1 |
| Changes | `topo_ascend_cluster_parser.cc`: ① define the policy enum `RankDevStrategy{SequentialModulo, LocalOrder, /*reserved UseDevs, HltRankInfo*/}`; ② extract the formula at `:1181` of `CreateRankTableFile`(:1103-1215) into a policy function (pytorchMode env → LocalOrder, otherwise SequentialModulo); ③ parameterize the traversal order: the function signature accepts an "ordered leaf list" (map order is passed by default in this step, reserving the interface for the S4 hostfile) |
| Unit tests | UT-S2-01~04 (§12.2): golden bitwise comparison of the output matrix of both policies (equal/unequal card counts) |
| Integration verification | S0 baseline regressions 1/2/3 are bitwise identical |
| Gate | The output after strategization is bitwise identical to the current state |

### S3 F1 Static Topology Side: Pod-Level Host IP Data Link (2 days)

| Item | Content |
|----|------|
| Purpose | Provide ip↔POD matching data for hostfile POD rows (the four changes in §4.2) |
| Prerequisites | S0 (no hard dependency on S1/S2; can run in parallel) |
| Changes | ① `asset/generate_cluster_topo.sh` Step E(:775-828): board_num≤254 validation + output of the top-level `pod_host_list` (IP=`AA.BB.255.0`, EID=build_eid_string(ip, sp, 0, 0)); ② `include/topo/topo_cluster_ir.h`: add `podHostEid` to `Server`; ③ `src/topo/topo_cluster_parser.cc`: parse `pod_host_list` (missing → empty, WARN only, backward compatible); ④ `sim_models.h`(:79-85) + `db_sim_runner_ops.h`(:71): add `uint8_t level` (0=leaf level / 1=pod level) and the redundant `pod_id/srv_id` fields to the Host table, with a Version bump; ⑤ `topo_ascend_cluster_parser.cc` `InitServer`(:1720): in POD mode, append level=1 Host rows (**server_id=0 sentinel + pod_id/srv_id association**, R3 mitigation: the existing `Eq(server_id,serverKey)` query never hits pod rows); ⑥ `db_sim_runner_ops.cc` `GetHostSize`(:82): add a level=0 filter (mandatory R3 change); ⑦ add a `GetHostByIp` helper (returns level + leaf ownership, consumed by S4 validation) |
| Unit tests | UT-S3-01~07 (§12.3): pod_host_list golden, IR/Host table insertion, old model compatibility, four GetHostByIp branches |
| Integration verification | Regenerate the 1dpod64 cluster (`ascend950_cluster_16_server_1dpod64.yaml`) → `start` → query the Host table for level=1 rows; the full start/mock-comm/mpirun workflow of old cluster models is not affected |
| Gate | Zero behavior change for old cluster models (without pod_host_list); the DB schema upgrade path works (old databases are rebuilt after the Version bump); **the release notes must list**: Host table Version 2→3; after the upgrade, old installed databases are incompatible, and `hccl-vm start` must be rerun to rebuild the static topology (risk R5); UT-S3-08 passes (InsertRunner/GetHostSize are immune to pod rows) |

### S4 F1 mock-comm Side: ParseHostfile + Validation + Order Integration (3 days)

| Item | Content |
|----|------|
| Purpose | Land P1: the rankid block order is determined by the hostfile row order |
| Prerequisites | S2 (ordered leaf list interface), S3 (GetHostByIp) |
| Changes | ① `src/utils/sim_common_api.cc`: add `ParseHostfile` (`ip:num`, # comments, blank lines, fail-fast on format errors; POD-level ip → expands in ascending board order); ② `subcmd_mock_comm.cc`: `--hostfile <path>` CLI11 option + V1–V6 validation (§4.3, including the rule that hitting a board-level IP in POD mode reports an error); ③ inject the validated ordered leaf list into `BuildCommConfigFromTopoMeta` / `CreateRankTableFile` (map order is passed when there is no hostfile, leaving the path unchanged); ④ error messages follow the §4.3 table |
| Unit tests | UT-S4-01~16 (§12.4): ParseHostfile formats/negative cases, each V1–V6 error branch, out-of-order golden (including the core acceptance test ★UT-S4-15) |
| Integration verification | Build the example topology in §1.3 (2 superpods in interleaved order, including the pod row `ip:64`): ranktable rank_id blocks follow the row order (non-consecutive within the same supernode / consecutive across supernodes) → run hccl_test alltoall with `mpirun -np 144` → CheckRankGraphAddrs passes → the checker is green; the no-hostfile regression is bitwise identical |
| Gate | The hostfile end-to-end path works; zero change when there is no hostfile |

### S5 F2 hltRankInfo Generation Side: Mode Determination + Synthesis + W Validation (2–3 days)

| Item | Content |
|----|------|
| Purpose | Land the layer-1 preferred source (configuration side): the ranktable rank_id follows the file |
| Prerequisites | S2 (policy bit); depends on S4 (leaf order) when combined with S4; can be implemented independently using map order first |
| Changes | ① shared helpers (place them in `db_sim_runner_common` or a standalone util; note the proxy so link level): mode determination (the four-level rule in §5.1: pytorch env → $HLT_RANK_INFO → ./hltRankInfo → default) + the hltRankInfo parser (**semantically aligned line by line** with `gethltRankInfo`: rankSize on the first row, `devId,rankId`, blank lines skipped, stoi exceptions reported as errors); ② mock-comm: W1–W4 validation in hlt mode (§5.4) + ranktable synthesis (`rank_id=ran_ids[i]`, `phyDevId=nodeMeta[devId_i]`, rank_list output in ascending rank_id order) + a pytorch/hlt mutual-exclusion error; enhanced W3 message (prompt the §5.3 conversion rule when a POD board leaf appears not to have been converted to the simulation convention); ③ **POD-mode conversion + splicing script** (delivered under `asset/` or `tools/`, gap 2 fix): real-machine POD host file (devId 0..63 in the host global convention) → split it by board, validate `devId/8==block index`, `devId%=8`, and output the global file in the simulation leaf convention |
| Unit tests | UT-S5-01~18 (§12.5): parser boundaries, mode determination, W1–W4 negative cases, identity file==default golden, out-of-order synthesis (core acceptance tests ★UT-S5-14/15), **POD convention conversion positive/negative cases (UT-S5-17/18)** |
| Integration verification | Identity file: the ranktable is bitwise identical to default; out-of-order file (ran_ids shuffled): the rank_id↔device pairing follows the file, and `RecordRankEidMapFromRankTableFile` records the true values into the table |
| Gate | **Merge S5 and S6 into the same delivery milestone M3 (risk R6)**: landing S5 alone creates a "silent wrong result" window — mock-comm already generates a ranktable with true rank_id values from the file, while the runtime side still looks up ranks[] by MPI rank; in the out-of-order case, the lookup locates the wrong server instead of reporting an error. If the delivery must be split, S5 must also land the **runtime-side placeholder protection**: report the error `hlt runtime-side support is not enabled (S6 not completed)` as soon as hlt mode is detected — prefer an error over a mismatch; entering the main branch in an "intermediate state, noted in the commit message" manner is prohibited |

### S6 F2 hltRankInfo Runtime Side + estimate (2–3 days)

| Item | Content |
|----|------|
| Purpose | Break A2: the runtime-side process identity = mpiRank → file → true rankId |
| Prerequisites | S1 (ranks[] lookup), S5 (the file and ranktable are generated from the same source) |
| Changes | ① `GetRankIdByMPI`(:1417): hlt branch — mpiRank(env) → hltRankInfo[mpiRank] → returns the true rankId; also perform **consistency cross-validation** (file mapping vs ranktable-derived ranks[]; report an error on mismatch, covering the "file modified after mock-comm" scenario); ② `aclrt_device_stub.cc` `aclrtSetDevice`(:98): cross-validate the devId input against `dev_ids[mpiRank]` and fail fast on mismatch (Q7); `payload.rankId` = the true rankId (fixing the AICPU/device-side identity); ③ estimate: with `-np 1`, mpiRank=0 → row 0 path verification (the MPI_Comm_size hijack and RankEidMap require no changes); ④ **direct-run boundary (§5.6, boundary ① fix)**: the hlt branch without MPI env — estimate mode uses mpiRank=0 + WARN; normal mode reports an error prompting you to start through mpirun |
| Unit tests | UT-S6-01~10 (§12.6): the GetRankIdByMPI three-mode matrix, cross-validation negative cases, aclrtSetDevice fail-fast (core acceptance tests ★UT-S6-01/06), **the estimate direct-run branch without MPI env (UT-S6-10)** |
| Integration verification | Run hlt with mpirun (`gstool ccl_hlt_test.so new_hlt_test_main,...`): the identity file result==default; with an out-of-order file, CheckRankGraphAddrs passes, the Communicator table rank_id equals the true value, and the AICPU payload rankId equals the true value; estimate+hlt runs successfully with `-np 1`; negative case: the cross-validation reports an error when hccl_test runs with a residual hltRankInfo |
| Gate | The full hlt link (including estimate) works; the default/pytorch regressions are not affected |
### S7 F3 pytorch runtime-side consolidation (1 day)

| Item | Content |
|----|------|
| Purpose | Eliminate the dual-track approach: the pytorch branch switches to RankEntry-based query |
| Prerequisite | S1 |
| Change | `GetRankIdByMPI` pytorch branch (:1419-1457): `rankId = input logicDev + servers[idx].rankOffset`(:1454) → `query ranks[] for the rankId where (serverKey==servers[idx].serverKey && logicDevId==input)`; if the entry is not found, the error message stays aligned with the current implementation |
| Unit tests | UT-S7-01~04 (§12.7): old/new equivalence matrix for the pytorch branch, consistent out-of-range error messages, hostfile-order indexing |
| Integration verification | Full pytorch_guide 118/128 workflow, bit-for-bit identical against the S0 baseline |
| Gate | Zero behavior change |

### S8 Documentation wrap-up + consistency self-check + full regression (1~2 days)

| Item | Content |
|----|------|
| Prerequisite | S1~S7 all complete |
| Actions | ① Built-in consistency assertions for mock-comm (§10 test 9: ranktable readback vs ranks[] must match exactly); ② README updates (hostfile usage, `HLT_RANK_INFO` conventions, the `HCCL_VM_SERVER_INDEX` = leaf sequence number explanation, and the "do not leave a residual hltRankInfo file before running hccl_test" warning); ③ additions to pytorch_guide.md / docs/faq; ④ review of the `asset/hccl_config.sh` comments and Appendix B; ⑤ full execution of verification plan items 1~9 in §10; ⑥ `pre-commit_check.sh` passes |
| Gate | Full regression green + line-by-line sign-off of the compatibility matrix (§9) |

---

### Workload and milestone summary

| Stage | Content | Estimate | Milestone |
|------|------|------|--------|
| S0 | Baseline | 0.5d | M0: baseline archived |
| S1+S2 | Infrastructure (pure refactoring) | 3~5d | M1: RankEntry/policy skeleton ready, zero regression change |
| S3+S4 | F1 hostfile | 5d | M2: hostfile ordering end to end |
| S5+S6 | F2 hltRankInfo | 4~6d | M3: full hlt chain (including estimate) |
| S7 | F3 pytorch consolidation | 1d | M4: dual-track approach eliminated |
| S8 | Wrap-up | 1~2d | M5: full regression + documentation finalized |

The total is about 15~20 person-days. Each milestone is independently deliverable and revertible (committed at Step granularity).

---

## 12. UT case design

### 12.0 Infrastructure conventions and new file plan

Reuse the four existing UT facility categories of this repository (driven uniformly by `test/run_ut.sh`, gtest, `TEST_F(Fixture, function_scenario)` naming):

| Layer | Location | Mechanism | Coverage |
|----|------|------|---------|
| Pure-function parsing layer (no DB) | `test/utils/` (2 new files) | Direct invocation + parameterized negative cases | ParseHostfile, hltRankInfo parser, mode determination helpers |
| Golden comparison layer | `test/topo/` (extend topo_cases.json + golden) | Semantic comparison of `InitClusterTopo + InitCommunicationDomain` outputs against golden files; `TOPO_UT_UPDATE_GOLDEN=1` refreshes all golden files | Cluster script outputs (servers_info.json), ranktable.json generation |
| DB integration layer (sqlite) | `test/runtime_state/sqlite/` (new directory, following the `cmd/subcmd/sqlite` pattern), `test/cmd/subcmd/sqlite/` (new mock_comm tests) | Independent sqlite DB per case + env fixture | RankEntry construction, GetRankIdByMPI/GetServerKeyByRankId, end-to-end mock-comm V/W validation |
| Stub behavior layer | `test/proxy/` (1 new file) | level2 stub fixture (modeled on aclrt_stub_test.cc) | aclrtSetDevice in three modes + fail-fast |

**New file list**:

```
test/utils/hostfile_parse_test.cc            # S4: ParseHostfile
test/utils/hlt_rank_info_test.cc             # S5: hltRankInfo parsing + mode determination
test/runtime_state/sqlite/rank_mapping_test.cc(+CMakeLists)  # S1/S6/S7: RankEntry/GetRankIdByMPI/GetServerKeyByRankId
test/cmd/subcmd/sqlite/subcmd_mock_comm_test.cc              # S4/S5: end-to-end V/W validation
test/proxy/aclrt_set_device_rank_test.cc                     # S6: aclrtSetDevice hlt/fail-fast
test/topo/topo_cases.json                    # extension: optional fields added to mock_comm_cases entries
                                              #   "hostfile": <content or file>, "hlt_rank_info": <content or file>
test/topo/golden/ranktable/                  # new hostfile/hlt series golden files
asset/cluster_model/topo_meta/               # new reduced scenario A topology yaml (2 superpod×2 server×2 cards, interleaved order)
```

**Common fixtures**:
- `EnvGuard`: RAII setenv/unsetenv (`OMPI_COMM_WORLD_RANK`/`PMI_RANK`/`HCCL_VM_ENABLE_PYTORCH`/
  `HCCL_VM_SERVER_INDEX`/`HLT_RANK_INFO`), zero residue between test cases;
- `TempCwdGuard`: writes `./hltRankInfo`/hostfile into a temporary directory and chdirs there (covering the cwd discovery rule); restores the original directory on destruction;
- Assertion outputs uniformly go through JSON semantic comparison (reusing the comparator of topo_golden_test).

**Tag system** (linked to the §10.0 acceptance scenarios; the gate-mandatory run sets are listed in §12.8):
- **[A]** core requirement of shuffled rankid (scenario A); **[B]** core requirement of hltRankInfo (scenario B);
  **[C]** combination (scenario C); **[R]** zero-change regression (against the S0 baseline/existing golden files).

### 12.1 S1 basic data model (rank_mapping_test.cc + golden)

| ID | Case | Input/precondition | Assertion | Tag |
|----|------|----------|------|------|
| UT-S1-01 | ParseRankTable_ShuffledRankId | rank_list entries shuffled, rank_id=[3,1,0,2] (with net_instance_id/device_id) | ranks[] builds the mapping from the explicit rank_id: rankId→(serverKey,logicDevId,phyDevId) all correct, independent of entry order | [A][B] |
| UT-S1-02 | ParseRankTable_LegacyNoRankId | legacy ranktable without the rank_id field | WARN + fallback to traversal-order construction, no crash | [R] |
| UT-S1-03 | BuildCommConfig_DefaultOrderEquivalence | topology matrix: uniform-card (128), non-uniform-card (12_1_2/12_2_1), POD (dpod64_11_64) | ranks[] is bit-for-bit equivalent to the legacy rankOffset semantics (rankId=mpiRank=ordinal, logicDevId=rankId%D, serverKey identical) | [R] |
| UT-S1-04 | GetServerKeyByRankId_PerRank | same matrix as S1-03 | the new per-rank query matches the legacy contiguous-block query for every rank; an out-of-range rankId raises an error | [R] |
| UT-S1-05 | ParseRanktable_HostSide_Shuffled | mock-comm ranktable mode + file with shuffled rank_id | topoMeta and ranks[] correct (fixes the "explicit rank_id discarded" defect) | [A] |
| UT-S1-06 | Golden_ZeroDiff | rerun of all existing mock_comm_cases (33 cases) | ranktable golden files bit-for-bit identical, **golden files not refreshed** | [R] |
| UT-S1-07 | Proxy_RebuildFromRanktable_YamlMode | after mock-comm in yaml mode (with a shuffled hostfile), a **new process** executes LoadCommConfigData with a cleared cache | TopoMetaConfig.file_name=="ranktable"; servers[] leaf order == first-appearance order in ranktable (== hostfile line order); ranks[] follows the explicit rank_id — it must **not** fall back to the yaml map order (gap 1 regression-prevention anchor) | [A][B]★ |
| UT-S1-08 | MockComm_RanktableMode_V7 | user-supplied shuffled ranktable (valid permutation) / invalid permutation (duplicated/out-of-range/missing) | a valid shuffled input builds the mapping normally; an invalid permutation triggers the V7 error (boundary ③) | [A] |

### 12.2 S2 policy-based generation (golden + policy function unit tests)

| ID | Case | Input/precondition | Assertion | Tag |
|----|------|----------|------|------|
| UT-S2-01 | Strategy_Modulo_Matrix | (rank, D) matrix, including the non-uniform-card doc scenario (rack0=1 card, rack1=2 cards) | SequentialModulo output == the legacy formula `rankId % D`, identical at every point | [R] |
| UT-S2-02 | Strategy_LocalOrder_Matrix | same matrix | LocalOrder output == deviceIdx; differs from modulo only on non-uniform-card topologies (difference points explicitly asserted) | [R] |
| UT-S2-03 | Golden_PytorchMode | `HCCL_VM_ENABLE_PYTORCH=1` + non-uniform-card topo_meta | ranktable matches the current pytorchMode golden file | [R] |
| UT-S2-04 | LeafOrderParam_Default | ordered leaf list parameter receives map order | output is bit-for-bit identical to the pre-refactoring parameterless version (lossless interface refactoring) | [R] |

### 12.3 S3 pod-level host IP (golden cluster + parsing/DB-building unit tests)

| ID | Case | Input/precondition | Assertion | Tag |
|----|------|----------|------|------|
| UT-S3-01 | Golden_ClusterPodHostList | regenerate the `1dpod64`/`pod_clos` clusters | servers_info.json gains the top-level `pod_host_list` (addr is an EID in the `AA.BB.255.0` segment); **server_ip_list is bit-for-bit identical to the legacy golden file** | [R] |
| UT-S3-02 | Golden_ServerForm_NoPodList | pure server-form cluster | no pod_host_list (or empty); all other golden files show zero difference | [R] |
| UT-S3-03 | ParseServersInfo_PodHostList | JSON containing pod_host_list | `Server.podHostEid` correct; multiple PODs do not interfere with each other | — |
| UT-S3-04 | ParseServersInfo_LegacyCompat | legacy servers_info.json (without this key) | podHostEid empty + WARN, no error | [R] |
| UT-S3-05 | InitServer_PodLevelHostRow | build the DB for a POD-form cluster | Host table: 8 board-level rows (level=0) + 1 pod-level row (level=1, **server_id=0 sentinel, pod_id/srv_id correct**, ip=AA.BB.255.0) | [A] |
| UT-S3-06 | GetHostByIp_Branches | four input categories | server-level IP→(level0, single leaf); pod-level IP→(level1, full set of boards in ascending order); board-level IP in POD form→recognizable (for error reporting); unknown IP→no match | [A] |
| UT-S3-07 | BoardNum_Overflow | constructed board_num=255 configuration | the generation script raises an error (the CC segment conflicts with the 255 reserved segment) | — |
| UT-S3-08 | HostQuery_PodRowImmunity | after DB construction in POD form (a level=1 row exists) | `GetOneByPred<Host>(Eq(server_id))` of `InsertRunner(board0 serverKey)` **uniquely matches** the level=0 row (the server_id=0 sentinel is never matched, R3 regression prevention); `GetHostSize()` == number of leaf rows (pod row excluded) | [R] |

### 12.4 S4 hostfile (hostfile_parse_test.cc + subcmd_mock_comm_test.cc + golden)

| ID | Case | Input/precondition | Assertion | Tag |
|----|------|----------|------|------|
| UT-S4-01 | ParseHostfile_Normal | multiple `ip:num` lines | ordered (ip,num) list, line order preserved | — |
| UT-S4-02 | ParseHostfile_CommentsBlank | `#` comments, blank lines, trailing spaces, CRLF | correctly skipped/tolerated | — |
| UT-S4-03 | ParseHostfile_Malformed | parameterized: missing colon/extra colons/non-numeric num/num=0/negative/empty ip/garbage characters | error raised with the line number | — |
| UT-S4-04 | ParseHostfile_FileNotExist | nonexistent path | error raised | — |
| UT-S4-05 | MockComm_V1_IpUnknown | ip not in the Host table | error raised (message includes the ip) | — |
| UT-S4-06 | MockComm_V2_IpNotInDomain | ip in the cluster but not declared in the yaml | error raised (the "validate that the ip matches superpod/server" requirement point) | [A] |
| UT-S4-07 | MockComm_V3_DupIp | two lines with the same ip | error raised | — |
| UT-S4-08 | MockComm_V4_NumMismatch | server line num≠yaml card count; pod line num≠total POD card count | both branches raise errors, **messages include trimming guidance** (§4.3, boundary ②) | — |
| UT-S4-09 | MockComm_V5_SetMismatch | yaml leaf missing / hostfile has extra leaves | both branches raise errors, **messages include trimming guidance** (partial participation requires trimming the yaml first; differs from the physical machine where `-n`<slots) | — |
| UT-S4-10 | MockComm_V6_TotalMismatch | Σnum ≠ meta.rankNum | error raised | — |
| UT-S4-11 | MockComm_PodBoardLevelIp | POD-form line uses a board-level IP | error raised (§4.2 unified line-granularity rule) | [A] |
| UT-S4-12 | MockComm_PodExpand | pod line `ip:64` (1dpod64 cluster) | expands into 8 leaves in ascending board order, with contiguous rank blocks | [A] |
| UT-S4-13 | MockComm_OldClusterNoPodIp | legacy cluster model + pod line | error "regenerate the cluster topology" | — |
| UT-S4-14 | Golden_HostfileShuffled | **reduced scenario A**: 2 superpod×2 server×2 cards, line order interleaved `sp0/s0→sp1/s0→sp0/s1→sp1/s1` | ranktable rank_id is blocked by line order; assert that the superpod0 rankid set is non-contiguous and the superpod1 set is contiguous | [A] |
| UT-S4-15 | Golden_HostfileFull | **full scenario A** (§1.3 example: server1/server2/pod1/pod2) | block order 0-7/8-15/16-79/80-143; net_instance/device pairing correct. Note: if the cluster model does not support mixed server/POD forms, split into two equivalent coverage groups: "pure server shuffling" + "pure POD shuffling" | [A]★ |
| UT-S4-16 | NoHostfile_ZeroDiff | all existing mock_comm_cases | golden files show zero difference | [R] |

### 12.5 S5 hltRankInfo generation side (hlt_rank_info_test.cc + subcmd_mock_comm_test.cc + golden)

| ID | Case | Input/precondition | Assertion | Tag |
|----|------|----------|------|------|
| UT-S5-01 | Parse_Normal | first line 16 + 16 lines of `devId,rankId` | rankSize=16; the (devId,rankId) sequence is correct line by line | [B] |
| UT-S5-02 | Parse_BlankLines | contains blank lines/trailing blank line | skipped (semantically identical to the hlt gethltRankInfo behavior) | [B] |
| UT-S5-03 | Parse_BadFirstLine | first line non-numeric/empty/stoi out of range | error raised (aligned with the hlt invalid_argument/out_of_range semantics) | — |
| UT-S5-04 | Parse_BadEntry | parameterized: missing comma/non-numeric devId or rankId/negative | error raised with the line content | — |
| UT-S5-05 | Parse_CountMismatch | line count ≠ rankSize on the first line | W1 error | — |
| UT-S5-06 | Mode_PytorchExclusive | `HCCL_VM_ENABLE_PYTORCH=1` + hltRankInfo discoverable | mutual-exclusion error | — |
| UT-S5-07 | Mode_EnvPath | `HLT_RANK_INFO`=valid path / =nonexistent path | the former→hlt mode; the latter→WARN and continuation to lower-level checks (./hltRankInfo→default) | — |
| UT-S5-08 | Mode_CwdFile | TempCwdGuard places `./hltRankInfo` | hlt mode | — |
| UT-S5-09 | Mode_Default | no env, no file | default mode (modulo) | [R] |
| UT-S5-10 | MockComm_W2_NotPermutation | duplicated / out-of-range rankId | both branches raise errors | — |
| UT-S5-11 | MockComm_W3_DevIdOutOfRange | devId_i ≥ devNum(L(i)) (including misaligned line-segment and leaf-block constructions) | error raised | [B] |
| UT-S5-12 | MockComm_W4_DupDevInLeaf | two lines with the same devId in one leaf block | error raised | — |
| UT-S5-13 | Golden_HltIdentity | identity file (line i is `i% D,i`) | the generated ranktable is **bit-for-bit identical** to default mode | [R] |
| UT-S5-14 | Golden_HltShuffled | **scenario B input**: 16 ranks, ran_ids a non-identity permutation, dev_ids non-sequential | rank_id=the true value from the file; rank_id↔(net_instance,device_id) pairing follows the file lines entry by entry; rank_list is output in ascending rank_id order | [B]★ |
| UT-S5-15 | Golden_HltWithHostfile | **scenario C**: shuffled hostfile + shuffled hltRankInfo (line segments aligned to hostfile blocks) | leaf order follows the hostfile, rank_id follows the file; W3 is validated by hostfile block partitioning | [C]★ |
| UT-S5-16 | RankEidMap_TrueRankId | query the RankEidMap table after S5-14 | rank_id=the true value, EID pairing correct (the data foundation for estimate peer resolution) | [B] |
| UT-S5-17 | PodFile_Convert_Positive | POD form: a physical-machine-convention file (64 lines, devId 0..63) processed by the conversion script → a leaf-convention global file (8 blocks×8 lines, devId%8) | the conversion output passes W1~W4; the rank_id↔(board,phyDev) pairing of the synthesized ranktable matches physical-machine semantics (gap 2) | [B] |
| UT-S5-18 | PodFile_Raw_Negative | POD form: an unconverted physical-machine-convention file fed directly to mock-comm | W3 raises an error and the message includes the "the input appears to be an unconverted POD host global-convention file" guidance; the conversion script raises an error for input where `devId/8≠block order` | [B] |

### 12.6 S6 hltRankInfo runtime side (rank_mapping_test.cc + aclrt_set_device_rank_test.cc)

| ID | Case | Input/precondition | Assertion | Tag |
|----|------|----------|------|------|
| UT-S6-01 | GetRankIdByMPI_HltMode | `OMPI_COMM_WORLD_RANK=i` + shuffled hltRankInfo + ranktable loaded | returns `ran_ids[i]` (case points where the value ≠ i must be tested); serverKey=L(i) | [B]★ |
| UT-S6-02 | GetRankIdByMPI_PMI | `PMI_RANK` branch, same as above | same as S6-01 (MPICH env equivalence) | [B] |
| UT-S6-03 | GetRankIdByMPI_DefaultRegression | no hltRankInfo | returns the MPI rank, consistent with the current implementation | [R] |
| UT-S6-04 | GetRankIdByMPI_NoMpiFallback | no MPI env, single server | serverId=1 fallback unchanged | [R] |
| UT-S6-05 | CrossValidate_TamperedFile | file tampered after mock-comm (rankId set changed) | runtime-side cross-validation raises an error (file vs ranktable mapping mismatch) | [B] |
| UT-S6-06 | SetDevice_HltMode_Match | env rank=i, `aclrtSetDevice(dev_ids[i])` | deviceKey=the expected card; the rankId input parameter of `CreateAicpuDeviceConfig`=the true value (captured by a stub) | [B]★ |
| UT-S6-07 | SetDevice_HltMode_DevMismatch | `aclrtSetDevice(devId not in the file)` | returns `ACL_ERROR_INVALID_PARAM`; the message contains both values (Q7 fail-fast) | [B] |
| UT-S6-08 | SetDevice_DefaultRegression | full chain in default mode | Device query/Context/Stream creation is bit-for-bit identical to the current implementation | [R] |
| UT-S6-09 | Estimate_Hlt | estimate mode + hltRankInfo | mpiRank=0→line 0 parsed; `MPI_Comm_size` hijacked to return the ranktable rank_count; RankEidMap peer resolution uses true values | [B] |
| UT-S6-10 | Hlt_NoMpiEnv_Branches | hlt mode + no OMPI/PMI env: ① estimate runs directly ② normal runs directly | ① parsed with mpiRank=0 + WARN; ② error "start through mpirun" (§5.6 direct-run boundary, boundary ①) | [B] |

### 12.7 S7 pytorch consolidation (rank_mapping_test.cc)

| ID | Case | Input/precondition | Assertion | Tag |
|----|------|----------|------|------|
| UT-S7-01 | PytorchBranch_Equivalence | (uniform-card/non-uniform-card) × server_index × logicDev full matrix | new RankEntry query results == legacy rankOffset addition results | [R] |
| UT-S7-02 | PytorchBranch_IndexOutOfRange | `HCCL_VM_SERVER_INDEX` ≥ servers.size() | error message consistent with the current implementation | [R] |
| UT-S7-03 | PytorchBranch_LocalDevOutOfRange | input logicDev ≥ devNum | error message consistent with the current implementation | [R] |
| UT-S7-04 | Pytorch_HostfileOrder | hostfile present + SERVER_INDEX=i | indexes leaves in hostfile line order (the new "server sequence number = leaf sequence number" semantics) | [A] |

### 12.8 Tag-to-step gate mapping and core acceptance anchors

| Step | Gate-mandatory UT set |
|------|---------------|
| S1 | all UT-S1-* + UT-S1-06 golden zero difference |
| S2 | all UT-S2-* + rerun of the S1 [R] subset |
| S3 | all UT-S3-* (golden refresh limited to the new pod_host_list field; server_ip_list must show zero difference) |
| S4 | all UT-S4-* + rerun of the S1~S3 [R] subsets |
| S5 | all UT-S5-* |
| S6 | all UT-S6-* + rerun of the [A][B] reduced scenarios |
| S7 | all UT-S7-* + rerun of the pytorch golden files |
| S8 | full UT set + §10.0 integration scenarios A/B/C |

**Core UT anchors for the two original requirements (★, mandatory to rerun after any change)**:
- Requirement ①, shuffled rankid (hostfile): **UT-S4-15** (generation-side block order) + **UT-S1-07** (runtime-side proxy
  rebuilds from ranktable without falling back to map order — gap 1 regression prevention) + integration scenario A;
- Requirement ②, hltRankInfo: **UT-S5-14** (ranktable follows the file) + **UT-S6-01/06** (runtime-side true rankId) +
  **UT-S6-07** (fail-fast) + **UT-S5-17/18** (POD convention conversion — gap 2 regression prevention) + integration scenario B;
- The full combined form of the two requirements: **UT-S5-15** + **UT-S1-07** + integration scenario C.

---

## Appendix A: key code index and review decision records
### Tool side (this repository; line numbers are based on the main branch)

| Location | Content |
|------|------|
| `src/runtime_state/db_sim_runner_common.cc:214-256` | BuildCommConfigFromTopoMeta (rankOffset contiguous block :227/:244/:246, A1) |
| `src/runtime_state/db_sim_runner_common.cc:145-210` | ParseTopoMetaFromRankTableFile (discards explicit rank_id) |
| `src/runtime_state/db_sim_runner_common.cc:1417-1480` | GetRankIdByMPI (pytorch branch :1419-1457, rankId+=rankOffset :1454; MPI env :1459-1478, A2) |
| `src/runtime_state/db_sim_runner_common.cc:1482/1502` | ParseCommConfigData / RefreshTopoMetaConfig |
| `src/runtime_state/db_sim_runner_common.cc:1559-1573` | GetServerKeyByRankId (contiguous block query) |
| `src/runtime_state/db_sim_runner_common.cc:1597-1622` | GetCurServerId |
| `src/topo/topo_ascend_cluster_parser.cc:597-639` | InitCommunicationDomain (UpdateDeviceLogicId :611: logic_id=deviceIdx) |
| `src/topo/topo_ascend_cluster_parser.cc:641-685` | InitDynamicModelData (used_dev_num comment :647-649) |
| `src/topo/topo_ascend_cluster_parser.cc:1103-1215` | CreateRankTableFile (:1135-1136 pytorchMode; :1139 rank_id allocation order comment; :1181 logicDevId formula, A3) |
| `src/topo/topo_ascend_cluster_parser.cc:431-495` | RecordRankEidMapFromRankTableFile (explicit rank_id→EID) |
| `src/topo/topo_ascend_cluster_parser.cc:1720-1762` | InitServer (Server row + Host row :1753-1760, ip=eidToIP(board.hostEid)) |
| `src/topo/topo_ascend_cluster_parser.cc:1841-1965` | ParseRanktable (discards explicit rank_id) |
| `src/proxy/level2/aclrt_device_stub.cc:98-215` | aclrtSetDevice (:110 GetRankIdByMPI; :125-133 Device query; :145/:153-166 AICPU payload.rankId) |
| `src/proxy/level2/aclrt_device_stub.cc:391-428` | aclrtGetDeviceCount (per-leaf used_dev_num) |
| `src/proxy/level0/hccl_comm_stub.cc:116/138` | QueryCommunicator / BuildWorldMember (HcclGetRankId ground truth) |
| `src/proxy/level0/hccl_comm_stub.cc:799/926` | HcclCommInitClusterInfoConfig / HcclCommInitRootInfo stub |
| `src/proxy/level0/mpi_stub.cc:99` | MPI_Comm_size hijack (estimate) |
| `include/runtime_state/db_sim_runner_common.h:49-63` | CommConfigServer / CommConfigData (rankOffset :55) |
| `include/runtime_state/sim_models.h:31/39/47/79` | TopoMetaConfig / RankEidMap / Server / Host |
| `src/utils/sim_common_api.cc:266` | ParseTopoMetaYaml (with the strict parameter) |
| `src/cmd/subcmd/subcmd_mock_comm.cc:23/:97` | ResolveTotalRankNum / RoundSlotArm |
| `asset/generate_server_topo.sh:2214-2216` | host IP/EID allocation (one per board in POD form) |

### Test case side (external workspace; paths are relative to `/home/teamserver/workspace/`)

| Location | Content |
|------|------|
| `Ascend/cann/tools/hccl_test/common/src/hccl_test_common.cc:717-757` | get_mpi_proc (:735 rank_id=proc_rank; :738-751 HCCL_TEST_USE_DEVS; :753 modulo; :884 aclrtSetDevice) |
| `cann-hccl/hlt/hccl/ccl_hlt/hlt_hccl_base_comm.cc:1921-2020` | mpiGetRankInfo (:1939-1969 local_rank hash; :1988-1990 devId/rankId taken from the file; :2002-2016 mpiRankmap) |
| `cann-hccl/hlt/hccl/ccl_hlt/hlt_procs_test_main.cpp:412-462` | gethltRankInfo (authoritative parsing of the file format) |
| `cann-hccl/hlt/hccl/ccl_hlt/hlt_procs_test_main.cpp:298-316` | HLT_RANK_INFO environment variable (TORINO only) |
| `cann-hccl/hlt/hccl/ccl_hlt/hlt_test_main.cc:623-660` | new_hlt_test_main (./hltRankInfo hard-coded :638/:679) |
| `cann-hccl/hlt/hccl/ccl_hlt/hlt_hccl_mpi_op_base_test.cc:107-186` | mpi_get_para (:160-175 formula path; :177 rank_id=proc_rank; SERVER_MAX_DEV_NUM=16, see .h:19) |
| `cann-hccl/hlt/hccl/ccl_hlt/hlt_hccl_cloud_cfg_json.cc:743-860` | get_cloud_hcomInfo (serverId sequentially assigns rankId in a continuous manner) |
| `cann-hccl/hlt/hccl/ccl_hlt/hlt_hccl_cloud_config.h:84-91/:145` | RankInfo_t / SUPPORT_RANK_IN_SERVER_COUNT_MAX=8 |
| `cann-hccl/hlt/hccl/ccl_hlt/hlt_hccl_op_base_test.cc:2405-2501` | Non-MPI fork path |
| `cann-hccl/qqtest/utils/hccl_utils/mpi_gstool_utils/mpi_gstool_utils.py:1700-1713` | generate_hostfile (ip:rank_num, in host order) |
| `cann-hccl/qqtest/utils/hccl_utils/mpi_gstool_utils/mpi_gstool_utils.py:1746-1795` | generate_hlt_rank_info (generated per host for real machines; rank_id accumulates across hosts) |
| `cann-hccl/qqtest/utils/hccl_utils/mpi_gstool_utils/mpi_gstool_utils.py:1176-1183` | mpirun -f hostfile -n rank_size command generation |

### Official documentation (external workspace)

| Location | Content |
|------|------|
| `cann-hccl/hlt/hccl/platform_test/build_src/hccl/docs/zh/user_guide/cluster_info_config/rank_table_config_a5.md:67/:69` | peer_count [1,65], local_id [0,64] (an A5 single host has at most 64 cards) |
| `cann-hccl/hlt/hccl/platform_test/build_src/hccl/docs/zh/user_guide/cluster_info_config/rank_table_config_a3.md:10-52/:90` | host_ip is one per AI Server; rank_id does not support cross-server interleaved configuration |
| `docs/ranktable_rankid_device_conflict_analysis.md` in this repository | hcclRankid vs mpiRankid; consistency requirements of CheckRankGraphAddrs |
| `docs/pytorch_guide.md` in this repository | Usage of HCCL_VM_ENABLE_PYTORCH / HCCL_VM_SERVER_INDEX |

### Review decision records

| Decision point | Conclusion |
|--------|------|
| Overall solution | Solution A: explicit per-rank mapping (RankEntry), delivered in one step |
| Mapping carrier | Reuse ranktable.json + hltRankInfo + Device/Host tables; no new persistent carrier |
| Strategy selection method | mock-comm explicit parameter (--hostfile) + file existence check (hltRankInfo) |
| Q1 rankNum inconsistent with yaml | Strict equality is required; otherwise an error is reported |
| hostfile responsibility boundary (clarified in review) | A hostfile contains only `ip:num` (`num` is the pod host IP in POD form) and **determines only the rankid↔server mapping**; `num` provides no finer-grained configuration, and fine-grained device allocation is determined by the communication domain yaml (see §4.1.1) |
| Two-layer mapping model (clarified in review) | P2 is decomposed into: layer 1 rankid↔logicId—**when hltRankInfo exists, the file takes precedence; otherwise the current modulo method applies**; layer 2 logicId↔phyDevId—**the order is always taken from ranks (the selected device phy id list) of the communication domain yaml**, regardless of the mode (see §1.2) |
| Environment variable compatibility scope (clarified in review) | Adaptation of service-side environment variables (HCCL_TEST_USE_DEVS / HCCL_USE_DEVS / ASCEND_RT_VISIBLE_DEVICES / HCCL_LOGIC_SUPERPOD_ID) is **all deferred** (zero consumption points in the tool, no impact on existing features); this phase focuses on the three inputs: hostfile / hltRankInfo / communication domain yaml, and the rest will be revisited after stabilization; HLT_RANK_INFO is excluded (F2 file discovery mechanism, within scope) |
| Implementation path for pod-level host IP (clarified in review) | A hostfile line in POD form provides the **pod-level host IP**, which requires additions on top of the existing cluster: `generate_cluster_topo.sh` Step E outputs the top-level `pod_host_list` in servers_info.json (IP uses the reserved `AA.BB.255.0` segment) → IR `Server.podHostEid` → `InitServer` inserts a level=1 Host row; service-native files such as rootinfo/topo.json and generate_server_topo.sh require **zero changes** (see §4.2 for details) |
| Q2 hostfile row granularity in POD form | Consistent with real machines: one row per POD (ip:64); cluster generation logic adds pod-level host IP |
| Q3 leaf set coverage | After hostfile expansion, the result is fully consistent with the yaml |
| Q4 storage carrier for pod-level IP | Extend the existing Host table (level/scope fields) |
| Q5 device visibility difference (8 vs 64) | Not included in this phase |
| Q6 source of hltRankInfo | Provided by the user; the path is resolved through the HLT_RANK_INFO environment variable or ./hltRankInfo; the check is pure file existence—existence indicates hlt mode, and absence falls back to modulo |
| Q7 devId inconsistency | Error and fail-fast |
| Q8 estimate+hlt | Included in this phase |
| Round 3 scope | Incorporate the pytorch environment variables (behavior unchanged); HCCL_TEST_USE_DEVS is deferred |
| Document location | docs/ directory of this repository (CheckerL2_9742) |
| Completeness review (round 4 revision) | Gap 1: **mapping source switch on the runtime side**—in yaml mode, TopoMetaConfig now records "ranktable"; the proxy process always rebuilds servers[]/ranks[] through the ranktable (explicit rank_id), and direct yaml parsing exists only on the generation side (§4.4.1, UT-S1-07 prevents regression); Gap 2: **hltRankInfo conventions in POD form**—the real-machine POD host file uses the global convention devId 0..63 and cannot be used directly; it must be split by board and converted to devId%8 (§5.3), and the conversion script is upgraded to a mandatory deliverable for the POD scenario (S5); boundary ①: estimate running directly without MPI env—estimate proceeds with rank0+WARN, and normal reports an error (§5.6); boundary ②: V4/V5 error messages include yaml trimming guidance (§4.3); boundary ③: new V7—rank_id permutation validation in ranktable mode (§4.3) |
| Risk list review (round 5, R1~R7) | R1/R2 = Gap 1/2 of round 4, closed (the R2 conversion script is mandatory, not optional); **R3 adopted**: the pod-level Host row uses `server_id=0 sentinel + pod_id/srv_id redundant fields` (InsertRunner is naturally immune), and `GetHostSize` adds a level=0 filter (§4.2, UT-S3-08); **R4 adopted**: mock-comm and the service process explicitly print the mode + absolute file path during startup (§5.1); **R5 adopted**: the S3 gate + release notes state that a Host table Version bump requires restarting with start; **R6 adopted (tightened)**: S5/S6 are merged into milestone M3, and if they are split, S5 must carry a runtime-side "hlt not enabled" placeholder error—because the intermediate state is a **silent wrong-server** rather than an explicit failure; **R7 adopted**: S0 adds normalized comparison rules (full-text comparison for ranktable / DB projection comparison / timestamp stripping for logs), and a missing pytorch baseline environment is recorded as SKIP and covered by UT-S7-01 |

### Implementation records (2026-12-07, S0~S8 completed)

**Deliverables and verification results**:

| Step | Status | Verification |
|------|------|------|
| S0 baseline | ✅ `archive/baseline_20261207/` (failure/pass lists + README) | The 29 failures in the test_topo_golden baseline are **pre-existing** golden drift (`level_list golden=2/actual=1` + golden missing the `form_type` field); test_cmd_base_utils also shows 2 failures on a clean tree (`InitHvmEnvTest.FailsWhenCommPoolNameAlreadyExists`/`RunUserPluginTest.EmptyTag`, confirmed by git stash comparison) |
| S1 basic model | ✅ RankEntry/ranks[], explicit rank_id in ranktable, TopoMetaConfig always records "ranktable", V7 | Zero golden changes (MockComm 0-15/17/18/22/26 all green) |
| S2 strategization | ✅ RankDevStrategy{SequentialModulo,LocalOrder}+ComputeLogicDevId+LeafOrder parameterization | Zero golden changes; AsymmetricRankMappingTest passes with both parameters |
| S3 pod-level IP | ✅ pod_host_list (AA.BB.255.0) →Server.podHostEid→Host(level=1, server_id=0 sentinel, pod_id/srv_id)→GetHostByIp; GetHostSize filters level=0 | BoardLevelStaticTopoAndRanktable upgraded assertions (128+16 rows, sentinel, CC=255, all 16 PODs covered) pass |
| S4 hostfile | ✅ ParseHostfile + `mock-comm --hostfile` + V1~V6 + leafOrder running through InitHvmCommEnv→InitCommunicationDomain→CreateRankTableFile | HostfileLeafOrderTest.RankBlockFollowsLeafOrder (interleaved order→rankids within the same supernode are non-contiguous) /DefaultMapOrderUnchanged pass |
| S5 hlt generation side | ✅ DetectRankMapMode/ParseHltRankInfo (shared), W1~W4, RankPlan synthesis, convert_hlt_rank_info.py | HltRankPlanTest.SeqPlanOverridesModulo (with unequal cards, the file convention ≠ the modulo convention) /ShuffledRankIds (shuffled input + ascending output) pass; the conversion script passes positive and negative case verification |
| S6 hlt runtime side | ✅ GetRankIdByMPI hlt branch (real rankId + cross-validation + devId fail-fast + estimate direct-run boundary) | RankMappingRuntimeTest.HltMode_RuntimeResolution/DevIdMismatch_FailFast/TamperedFileCrossValidation/NoMpiEnv_Branches pass |
| S7 pytorch unification | ✅ ranks[] query replaces rankOffset addition (inline traversal while holding the lock to prevent deadlock; the legacy fallback path is retained) | RankMappingRuntimeTest.PytorchBranch_Equivalence (full matrix with unequal cards 3+6) passes |
| S8 wrap-up | ✅ SelfCheckRankMapping (built-in assertion in mock-comm, triggered in hostfile/hlt mode); README §4.3.5, pytorch_guide, and hccl_config.sh updated | Full regression: the failure set ⊆ baseline (no new failures) |

**Implementation deviations from the design (all are convergent adjustments)**:
1. **UT placement**: the new files planned in §12.0 (test/utils/hostfile_parse_test.cc, test/runtime_state/sqlite/rank_mapping_test.cc, and so on) were merged into
   `test/topo/sqlite/topo_golden_test.cc` (Part 2b HostfileLeafOrderTest / Part 2c HltRankPlanTest /
   Part 2d RankMappingRuntimeTest), reusing the existing InitClusterTopo/ResetSimulatorStorage/TopoUtEnv infrastructure and avoiding a new CMake directory;
   the correspondence between test case semantics and the §12 numbering is shown in the table above.
2. **Zero changes to aclrt_device_stub.cc**: devId cross-validation and real rankId injection are converged inside `GetRankIdByMPI`
   (aclrtSetDevice calls it with the deviceId parameter, which naturally completes the Q7 fail-fast and the payload.rankId correction), which is more convergent than the original plan of changing two places.
3. **Dual V7 implementation**: on the host side, `ParseRanktable` raises a hard error (the entry point for mock-comm ranktable mode); on the runtime side,
   `BuildCommConfigFromTopoMeta` logs an ERROR and clears ranks[] to fall back to the rankOffset contiguous block when permutation insertion into the database fails (defensive, does not block the service).
4. **Deadlock prevention in the pytorch branch**: this branch holds `g_comm_config_mutex`, so the ranks[] query uses inline traversal instead of `GetRankEntry` (the latter locks again).
5. The conversion script was delivered as `asset/convert_hlt_rank_info.py` (server-form concatenation / POD-form `--pod` conversion, including cross-board card binding validation).

---

## Appendix B: Description of related environment variables

> This appendix is maintained in sync with the comments in `asset/hccl_config.sh` (the script provides them as an enableable comment template).
> **Positioning: background reference material**—except for B.2.5 `HLT_RANK_INFO` (the F2 file discovery rule, within scope) and
> B.3 tool-owned variables, adaptation of the other environment variables is deferred to a later phase (see the scope principles in §7).

### B.1 Overview of service-side/library-layer environment variables

| Variable | Layer | Consumer | What it determines | In ranktable mode | HCCL-VM simulation behavior |
|------|------|--------|---------|-----------------|------------------|
| `ASCEND_RT_VISIBLE_DEVICES` | CANN runtime/driver | runtime, `aclrtGetDeviceCount` | The set of devices visible to a process and renumbering (userId) | Still takes effect (independent of ranktable) | **Not consumed**; visible cards are determined by the communication domain yaml, and logic_id is the index of yaml ranks (equivalent to mask renumbering semantics) |
| `HCCL_TEST_USE_DEVS` | Test tool convention | hccl_test, some hlt test cases, the platform_test common library | The rank→card selection list (modulo card selection) | Still takes effect (tool layer) | **Not supported for now** (F4 deferred; the strategy slot is reserved) |
| `HCCL_USE_DEVS` | Test tool convention (hlt variant) | the hlt `mpi_get_para` path | Same as above (only this path recognizes the name) | Still takes effect (tool layer) | **Not supported for now** (follows F4) |
| `HCCL_LOGIC_SUPERPOD_ID` | HCCL library (official) | hcomm externalinput/topo | Logical supernode membership → serverId grouping and link selection | **Ignored** (ranktable takes precedence) | **Not consumed**; supernode membership is explicitly built from the cluster model/yaml |
| `HLT_RANK_INFO` | hlt test cases + this tool (F2, planned) | the hlt TORINO procs path; mode determination of this tool | Global file path of hltRankInfo | — | **One of the F2 feature discovery rules** (see §5.1) |

Layer chain (real-machine view):

```
Physical card phyId
    │  ASCEND_RT_VISIBLE_DEVICES (runtime layer: mask + renumbering → userId 0..k-1)
    ▼
Cards visible to the process (userId)
    │  HCCL_TEST_USE_DEVS / HCCL_USE_DEVS (test layer: rank % list length selects the card; if unset, rank % number of visible cards)
    ▼
Card selected by the service → aclrtSetDevice
    │  HCCL_LOGIC_SUPERPOD_ID (HCCL library layer: declares logical supernode membership in rootinfo mode,
    ▼                            determines serverId grouping and intra-supernode/inter-supernode link selection)
Communication domain networking and route selection
```

### B.2 Details of each variable

#### B.2.1 ASCEND_RT_VISIBLE_DEVICES (CANN runtime layer: device visibility mask)

- Equivalent to CUDA_VISIBLE_DEVICES; it is not HCCL-specific and is consumed by the CANN runtime/driver.
- Semantics (comment in hcomm `hal.h:118-121`): when configured, the number of visible devices equals the list length; when not configured, it equals the real device count from the driver;
  this number is the upper bound of the service **userId values**; visible devices are renumbered 0..k-1 according to the list, and the runtime provides
  `hal_get_phyid_from_userdevid` / `hal_get_logicid_from_userdevid` for conversion.
- It affects the return value of `aclrtGetDeviceCount`; the A3 co-rail feature requires both Dies serving as primary and backup to be within the visible range
  (the backup_device_ip description in rank_table_config_a3.md).
- Real-machine usage: qqtest exports it per server in run.sh on each host (hccltest_utils.py:393-399,
  mpi_gstool_utils.py:1817, values come from comm_configure); the multi-server pytorch script does the same
  (hccl_pytorch_test_mul_server_host.sh:33).

#### B.2.2 HCCL_TEST_USE_DEVS (test tool layer: card selection convention)

- **Not an official HCCL library variable** (the hccl_env documentation directory does not contain it, and the library does not consume it); it is a test tool convention.
- Format: a comma-separated list of device numbers (in the process-visible numbering convention, that is, userId after the B.2.1 mask).
- Consumption logic of hccl_test (hccl_test_common.cc:738-751 `get_mpi_proc`): after sorting,
  `local_rank = proc_rank % size; dev_id = dev_ids[local_rank]`; when unset, it falls back to
  `dev_id = proc_rank % npus` (:753). The platform_test common library `get_dev_id`
  (hccl_helpers.cc:23-38) uses the same logic.
- Multi-server scripts require `mpirun -x HCCL_TEST_USE_DEVS` forwarding (run_mpi.sh mode).
- Implicit constraint: the list length must equal the number of processes per host (hostfile slots); otherwise `proc_rank % size`
  misaligns across servers.
- Simulation status: F4 deferred; the future implementation is the `use_devs` strategy of RankPlanGenerator
  (`logicDevId = sorted_devs[rank % size]`, read and validated during mock-comm, see §7).

#### B.2.3 HCCL_USE_DEVS (hlt-specific variant; note the absence of the TEST prefix)

- Its semantics are the same as those of HCCL_TEST_USE_DEVS, but **only the `mpi_get_para` path of hlt recognizes this name**:
  `getHltDavicAviDevs` (hlt_hccl_mpi_op_base_test.cc:38-40) reads `getenv("HCCL_USE_DEVS")`,
  and on a hit `dev_id = dev_ids[local_rank]`; otherwise the formula path applies (`proc_rank%16` / `(proc_rank+4)%16`, and so on).
- The other hlt test cases (hlt_hccl_opbase_thread_test.cc:224,
  multiple places in hlt_hccl_opbase_oneserver_multi_thread_test.cc, and hlt_hccl_op_base_test.cc:34134)
  recognize `HCCL_TEST_USE_DEVS`.
- **Both names coexist in hlt**; when configuring them, confirm the specific test case path, and if necessary export both at the same time.

#### B.2.4 HCCL_LOGIC_SUPERPOD_ID (HCCL library layer: logical supernode identity)

- An official variable (hccl_env/HCCL_LOGIC_SUPERPOD_ID.md): for A3 / Ascend 950PR&DT supernode networking
  **without ranktable (rootinfo mode)**, it specifies the logical supernode ID of the current process,
  implementing "one physical supernode divided into multiple logical supernodes". The string is ≤128 bytes, empty by default;
  when not configured, the physical Super Pod ID from the driver is used (`npu-smi info -t spod-info`).
- hcomm consumption chain: `ParseLogicSuperPodId` (externalinput.cc:1987-2007) →
  `TopoInfoDetect::GetSuperPodInfo` (topoinfo_detect.cc:1260-1270, logical ID takes precedence) →
  `ConstructRankTableServerId` (topoinfo_exchange_agent.cc:604-612,
  `serverId = hostIP + "_" + logical ID`) → transport_manager.cc:1307 link selection.
  Within the same logical supernode → intra-supernode links (UB/HCCS); across different ones → cross-supernode vnic/RDMA.
- Constraints: ignored when ranktable is used (super_pod_list in the file takes precedence); combining ranks of different
  physical supernodes into the same logical supernode is not supported. Typical failures caused by misconfiguration: EI0006 link timeout and
  EI0014 duplicate superDeviceId (see the official troubleshooting documentation).
- Real-machine usage: qqtest run.sh exports it per host (hccltest_utils.py:393-394),
  with the value being the first-dimension index of topo_configure.
- Simulation status: not consumed—HCCL-VM takes the ranktable path, and supernode membership is explicitly
  built from the cluster model / communication domain yaml (sp/srv/board); no environment variable declaration is needed.

#### B.2.5 HLT_RANK_INFO (hlt test cases + F2 discovery rule of this tool, planned)

- hlt status: only the TORINO-built procs path consumes it (hlt_procs_test_main.cpp:298-316);
  the MPI main entry hard-codes `./hltRankInfo` (hlt_test_main.cc:638/679).
- F2 design of this tool: file discovery rule `$HLT_RANK_INFO` → `./hltRankInfo` → default modulo (§5.1);
  exporting an absolute path is recommended to ensure that mock-comm and the service process resolve to the same file.
- **This support is not yet implemented** (see the implementation order in §11); before it is implemented, configuring this variable has no effect on this tool.
### B.3 Environment Variables Specific to This Tool (Related to Rank Mapping, All Already Available)

| Variable | Description | See |
|------|------|------|
| `RANK_TABLE_FILE` | Path to ranktable.json (exported by hccl_config.sh, pointing to the path generated by mock-comm) | README §4.3.4 |
| `HCCL_VM_ENABLE_PYTORCH` | Set to 1 to enable the pytorch adaptation (ranktable generated based on local-order + SERVER_INDEX resolution on the runtime side) | §6, pytorch_guide.md |
| `HCCL_VM_SERVER_INDEX` | In pytorch mode, the sequence number of the current server (leaf), which indexes the leaf order of the communicator (it is the line number when hostfile exists) | §4.5, §6 |
