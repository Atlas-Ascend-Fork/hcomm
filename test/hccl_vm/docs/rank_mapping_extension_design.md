# 通信域 Rank 映射扩展设计（hostfile 顺序 / hltRankInfo / pytorch 收编）

> 状态：**已实施**（S0~S8 全部完成，UT 全绿、失败集⊆基线；实现落点与偏差见附录A"实施记录"）。
> 行号基准：本仓库（CheckerL2_9742，main 分支）。用例侧（hccl_test / hlt / qqtest）与
> 官方 HCCL 文档为外部工作区路径，见附录说明。
> 关联文档：[ranktable_rankid_device_conflict_analysis.md](./ranktable_rankid_device_conflict_analysis.md)、[pytorch_guide.md](./pytorch_guide.md)、[../README.md](../README.md)

---

## 1. 需求背景

### 1.1 仿真工具的天生缺陷

真实 NPU 昇腾环境中，一般 8 张卡合并为一个 server，或 64 张卡合并为一个 POD，
每个 server/POD 对应一个独立的 host CPU 终端，业务进程天然运行在"自己的" host 上，
`aclrtSetDevice(logicId)` 的 logicId 在本 host 内即可唯一定位 NPU。

HCCL-VM 仿真工具则在**一个 CPU 终端上运行整个集群**（可能包含多个 server/POD）。
业务进程调用 `aclrtSetDevice(logicId)` 时，同一个 logicId（如 0）在每个 server 上都存在，
进程必须借助**额外信息**（MPI rank / 环境变量 / 配置文件）才能确定：

1. 当前进程属于哪个 superpod / server（POD 形态下为哪个 board 叶子节点）；
2. logicId 对应的全局唯一 deviceKey（Device 表主键）。

当前工具的解法：利用 ranktable 中 rankid 与 device 的对应关系，从 mpirun 分配的
MPI rank 推导出当前进程的 server 归属与 deviceKey。该方案依赖三条隐含假设（见 §2.3），
只覆盖了 hccl_test 默认取余场景。

### 1.2 两个核心问题

全部需求归结为两个核心问题：

| # | 核心问题 | 含义 |
|---|---------|------|
| P1 | **rankid 的顺序问题** | 全局 rankid（0..N-1）按什么顺序分配给哪些 superpod/server/board 叶子节点 |
| P2 | **rankid 与 device key 的对应关系问题** | 每个 rankid 绑定到哪个叶子节点的哪张卡（logicId/phyDevId/deviceKey） |

P2 进一步分解为**两层映射**（评审澄清，各层决定来源相互独立）：

```
rankid ─(层1)→ phyDevId ─(层2, nodeMeta 反查)→ logicId ─(Device 表)→ deviceKey
```

> **口径修正（hltRankInfo 首列 = device physic id）**：hltRankInfo 文件首列为**叶子内物理id**
> 而非逻辑id。hlt 用例读取物理id后经 `drvDeviceGetIndexByPhyId` 换算逻辑id，再调
> `aclrtSetDevice(逻辑id)`；工具侧（生成/运行）同样由物理id反查 nodeMeta 下标得 logicId。

| 层 | 映射 | 决定来源 |
|----|------|---------|
| 层1 | rankid ↔ phyDevId | **存在 hltRankInfo 文件时优先遵从文件**（首列为叶子内物理id，逐行显式绑定，见 §5）；**不存在时按当前取余方式** `logicId = rankid % D`（D = 该叶子编入通信域的卡数，等价于 phyDevId = nodeMeta[logicId]）；pytorch 模式为 local-order（见 §6） |
| 层2 | phyDevId ↔ logicId | **始终由通信域 yaml 的 ranks/ranks_range 列表顺序决定**：yaml 给定一个 server 内选定的 device phy id 列表（nodeMeta），logicId = 列表下标（0..D-1），phyDevId = nodeMeta[logicId]。即现有 `UpdateDeviceLogicId`（logic_id = deviceIdx，topo_ascend_cluster_parser.cc:611）行为，**不随模式变化**；hlt 文件场景则反查：logicId = nodeMeta 中物理id的下标 |

### 1.3 需求特性清单与范围决策

| 特性 | 描述 | 范围决策 |
|------|------|---------|
| F1 hostfile 顺序 | hlt/pytorch 真机用例通过 hostfile 指定每个 server/POD 的 rankid 块顺序，可实现"同一超节点的 NPU rankid 不连续、不同超节点的 NPU rankid 连续" | **纳入本期** |
| F2 hltRankInfo | hlt 用例不走取余方式，通过 hltRankInfo 配置文件显式指定 物理id(phyDevId)↔rankId 对应关系；仿真环境使用一份**全局**文件（真机为每 server/POD 一份） | **纳入本期**（含 estimate 模式组合） |
| F3 pytorch 环境变量收编 | `HCCL_VM_ENABLE_PYTORCH` / `HCCL_VM_SERVER_INDEX` 行为不变，内部收敛到统一解析链路，消除双轨逻辑 | **纳入本期**（纯重构） |
| F4 hccl_test 环境变量方式（`HCCL_TEST_USE_DEVS`） | `dev_id = sorted_devs[proc_rank % size]` | **暂缓至后期**（三输入方案稳定后再议，见 §7 范围原则），仅预留策略接口位 |
| F5 POD 形态设备视野差异（仿真 8 vs 真机 64） | POD 形态下仿真业务进程 `aclrtGetDeviceCount()` 返回 8（board 视角），真机 64 卡 POD host 返回 64 | **不纳入本期**（已论证不影响 P1/P2 正确性，见 §4.6） |

hostfile 需求示例（F1）。注意：hostfile 文件本身**只承载 `ip:num`**（server 形态为
server host ip，POD 形态为 pod host ip），文件中不出现 superpod/server 名称与设备范围，
下例的"归属"列仅为示意（实际由静态拓扑 Host 表反查得出）：

```
# hostfile 内容        归属(示意, 不在文件中)         全局 rankid
10.11.12.11:8         superpod0/server1(8卡)         0-7
10.11.12.12:8         superpod0/server2(8卡)         8-15
10.11.13.11:64        superpod1/pod1(64卡)           16-79
10.11.12.13:64        superpod0/pod2(64卡)           80-143
```

效果：superpod0 的 rankid 集合为 {0-15, 80-143}（不连续），superpod1 为 {16-79}（连续），
全局 rank 空间仍按行序连续编号。当前工具固定按 (podId, serverId, boardId) 升序分配，无法表达。

---

## 2. 现状链路分析

### 2.1 配置侧（`hccl-vm mock-comm`，单进程建库）

```
mock-comm <yaml|ranktable>  (src/cmd/subcmd/subcmd_mock_comm.cc)
  → ParseTopoMetaYaml (src/utils/sim_common_api.cc:266)
      yaml: meta{podNum,serNum,rankNum,boardNum?} + topology[podId][servers[serId|ranks/ranks_range|boards]]
      注: yaml 中 ranks/ranks_range 语义为该 server/board 内参与通信域的【物理设备id】列表
  → RefreshTopoMetaConfig (src/runtime_state/db_sim_runner_common.cc:1502)
      写 TopoMetaConfig 表(file_name) + 刷新进程缓存 g_comm_config_data
  → BuildCommConfigFromTopoMeta (db_sim_runner_common.cc:214-256)
      按 topoMeta 的 map 迭代序(podId,serverId,boardId 升序)遍历叶子节点
      rankOffset 逐叶子累加: entry.rankOffset = rankOffset(:244); rankOffset += entry.devNum(:246)  ← P1 硬编码点
  → InitCommunicationDomain (src/topo/topo_ascend_cluster_parser.cc:597-639)
      UpdateDeviceLogicId(:611): Device.logic_id = deviceIdx(nodeMeta 下标)
  → CreateRankTableFile (topo_ascend_cluster_parser.cc:1103-1215, 仅 yaml 模式)
      rank_id 从 0 按遍历序递增(:1139 注释)
      logicDevId = pytorchMode ? deviceIdx : rankId % nodeMeta.size()   ← P2 硬编码点(:1181)
      生成 data/ranktable.json + setenv RANK_TABLE_FILE
  → RecordRankEidMapFromRankTableFile (topo_ascend_cluster_parser.cc:431)
      rank_id(文件显式值) → EID，写 RankEidMap 表(estimate 模式对端解析用)
```

### 2.2 运行侧（每个业务进程，LD_PRELOAD 桩）

```
aclrtSetDevice(logicId)  (src/proxy/level2/aclrt_device_stub.cc:98-215)
  → GetCurServerId (db_sim_runner_common.cc:1597-1622)
      → GetRankIdByMPI (:1417-1480)
          pytorch 分支(:1419-1457): HCCL_VM_SERVER_INDEX 直选 server;
                                    全局rankId = 入参(server内逻辑设备号) + servers[idx].rankOffset(:1454)
          MPI 分支(:1459-1478):     rankId = OMPI_COMM_WORLD_RANK / PMI_RANK
          无 MPI env:              单 server 回退(serverId=1); 0xFFFF 哨兵
      → GetServerKeyByRankId (:1559-1573)
          遍历 g_comm_config_data.servers, 命中 rankOffset <= rankId < rankOffset+devNum   ← P1 连续块假设
  → GetRankIdByMPI(rankId=入参logicId) 再解析一次(MPI 模式下入参被 MPI rank 覆盖, :110)
  → Device 表查询 (server_id==serverKey && logic_id==logicId, :125-133) → deviceKey = g_cur_device_key
  → payload.rankId 传 AICPU 子进程 (CreateAicpuDeviceConfig :145 / PIPE_CMD_SET_DEV_ID :153-166)

HcclCommInitRootInfo/ClusterInfoConfig(rank)  (src/proxy/level0/hccl_comm_stub.cc:799/926)
  → 透传真实 HCCL(RANK_TABLE_FILE)
  → BuildWorldMember (:138-160): HcclGetRankId(comm) 取【真实 rankId】写 Communicator 表
     （此路径天然免疫 rankid 乱序，无需改动）
```

### 2.3 三条隐含假设（本设计要打破的）

| # | 假设 | 位置 | 被哪个特性打破 |
|---|------|------|---------------|
| A1 | 叶子顺序固定为 map 升序 (podId,serverId,boardId) | `BuildCommConfigFromTopoMeta` / `CreateRankTableFile` 遍历序 | F1 hostfile 顺序 |
| A2 | mpiRankid == hcclRankid（数值恒等） | `GetRankIdByMPI` MPI 分支直接把 MPI rank 当 rankId | F2 hltRankInfo（rankId 可为任意排列） |
| A3 | logicDevId = rankId % D（或 pytorch 的 deviceIdx） | `CreateRankTableFile:1181` | F2（文件逐行绑定）、F4（列表映射，暂缓） |

注：`ranktable_rankid_device_conflict_analysis.md` 已论证一致性要求——
应用 `aclrtSetDevice` 实际选卡、ranktable 的 `rank_id↔device_id` 配对、EID 三方必须自洽，
否则真实 hcomm `CheckRankGraphAddrs`（communicator_impl.cc:1291-1338）报错。
本设计所有策略均以满足该一致性为验收底线。

### 2.4 关键数据结构现状

```cpp
// include/runtime_state/db_sim_runner_common.h:49-63
struct CommConfigServer {
    uint64_t serverKey;  uint32_t podId, serverId, boardId;
    uint32_t devNum;
    uint32_t rankOffset{0};   // 该叶子首个rankId(前序叶子devNum累计) ← 连续块模型(:55)
    std::vector<PhyDeviceId> phyIds;
};
struct CommConfigData { std::string fileName; std::vector<CommConfigServer> servers; };  // :60

// include/runtime_state/sim_models.h
TopoMetaConfig (:31-36)  { id, file_name[128] }      // 指向 yaml 名或 "ranktable"
RankEidMap     (:39-45)  { id, rank_id, eid[16] }    // ranktable 显式 rank_id → EID
Server         (:47-67)  { id, pod_id, server_id, board_id, used_dev_num, ... }
Host           (:79-85)  { id, server_id(FK), ip_addr[40], arch }  // 每叶子一行, ip来自board.hostEid
```

---

## 3. 真机用例的分配逻辑（调研结论）

### 3.1 hccl_test（`${ASCEND_HOME_PATH}/tools/hccl_test`）

`HcclTest::get_mpi_proc`（common/src/hccl_test_common.cc:717-757）：

- **P1**：`rank_id = proc_rank`（:735），即 rankid == MPI rank；顺序由 mpirun 按 hostfile
  行序逐台填满 slots 决定（代码不解析 hostfile，hostfile 仅 `ip:每节点进程数` 格式）。
- **P2** 两种方式：
  - 取余（默认）：`dev_id = proc_rank % npus`（:753），npus = `aclrtGetDeviceCount()` 或 `-p` 参数；
  - 环境变量（`HCCL_TEST_USE_DEVS`，:738-751）：列表排序后 `local_rank = proc_rank % size;
    dev_id = dev_ids[local_rank]`。**本期暂缓适配（F4）**。
- 最终 `aclrtSetDevice(dev_id)`（:884），dev_id 即 logicId。

### 3.2 hlt（hlt/hccl/ccl_hlt）

**路径A：hltRankInfo 文件方式（`new_hlt_test_main`，qqtest/gstool 的 MPI 主入口）**

- 入口 `hlt_test_main.cc:623`，读 **硬编码 `./hltRankInfo`**（:638/:679；
  `hlt_hccl_interface_test.cc:1793/2264/3071/3740` 同）。
  全库仅 `hlt_procs_test_main.cpp:298-316`（`#ifdef TORINO`）支持 `getenv("HLT_RANK_INFO")`；
  qqtest 分发侧不设置该环境变量（直接拷贝文件到各机运行目录）。
- `mpiGetRankInfo`（hlt_hccl_base_comm.cc:1921-2020）：
  - **P1/P2 均由文件决定**：`devId = dev_ids[local_rank]; rankId = ran_ids[local_rank]`（:1988-1990）；
  - `local_rank` = hostname 哈希 MPI_Allgather 后统计同 host 前序 rank 数（:1939-1969）；
  - 构建 `mpiRankmap`（hcclRank→mpiRank，:2002-2016），**hlt 自身即承认 rankId ≠ MPI rank**。
- 文件格式（`gethltRankInfo`，hlt_procs_test_main.cpp:412-462）：
  首行 rankSize（全局总数），后续每行 `devId,rankId`（逗号分隔，空行跳过）。
- **真机形态**：每 server/POD 一份文件，仅含本机条目；qqtest 生成逻辑
  （mpi_gstool_utils.py:1746-1795 `generate_hlt_rank_info`）：按 host 顺序（dev_info_list，
  即 user_configure.json 顺序）rank_id 跨 host 连续累加，每 host 写 rank_num 行
  `device_id,rank_id`（device_id 来自 /etc/hccl_rootinfo.json 或默认 0..rank_num-1）。
- **仿真形态**：单机同 hostname → `local_rank == proc_rank`，故一份**全局**文件按行序
  即对应 MPI rank 序。全局文件 = 各真机文件按叶子顺序拼接（与 qqtest 生成逻辑同构）。

**路径B：公式方式（`mpi_get_para`，hlt_hccl_mpi_op_base_test.cc:107-186）**

- P1：`rank_id = proc_rank`（:177），与 hccl_test 一致；
- P2 多档：env 列表 `dev_ids[local_rank]`；`proc_size>16` 时 `local_rank%16`；
  `id_calc==0` 时 `proc_rank%16`；否则 `(proc_rank+4)%16`（偏移取余，SERVER_MAX_DEV_NUM=16，.h:19）。
- 本期不为偏移公式做专门适配（工具按文件/默认策略生成 ranktable；若用例走该公式路径，
  属于 F4 同类问题，随 F4 一并解决）。

**非 MPI 路径（ranktable + server_ip + fork，hlt_hccl_op_base_test.cc:2405-2501）**：
rank_id/device_id 直接取自 ranktable 条目，与工具 `mock-comm ranktable` 模式天然兼容，不在本期改造范围。

### 3.3 pytorch（docs/pytorch_guide.md）

- 无 MPI：每 server 一个 python 主进程（`HCCL_VM_SERVER_INDEX=i`）+ `torch.multiprocessing.spawn`；
- P1：全局 rank = server 基址 + local_rank（脚本按等卡数计算）；工具侧
  `GetRankIdByMPI` pytorch 分支 `rankId = 入参logicDev + servers[i].rankOffset`（:1454）；
- P2：`CreateRankTableFile` pytorchMode 下 `logicDevId = deviceIdx`（local_rank 顺序选卡，支持非等卡拓扑）。

### 3.4 真机 hostfile / POD 形态 IP 粒度（F1 关键调研）

| 证据源 | 结论 |
|--------|------|
| A5 官方文档 rank_table_config_a5.md:67/:69 | `peer_count`（当前 AI Server 包含的 NPU 个数）取值 **[1,65]**；`local_id` 取值 **[0,64]** → **一个 AI Server（host）最多容纳 64 卡**，64 卡 POD = 单 host = 单 IP |
| A3 官方文档 rank_table_config_a3.md:10-52 | host_ip 配置在每个 AI Server 上（示例 4 个 server 各一个 IP）；超节点(super_pod_list)层级**无** host_ip 字段；rank_id 不同 server 间不支持交叉配置(:90) |
| hlt cloud ranktable（hlt_hccl_cloud_cfg_json.cc:743-860） | rank 按 server_id 分组（`SUPPORT_RANK_IN_SERVER_COUNT_MAX=8`，hlt_hccl_cloud_config.h:145），serverId 字典序 → deviceId 序连续分配 rankId；pod_name 仅为分组标签，无 pod 级 IP |
| qqtest（mpi_gstool_utils.py:1700-1713/1176-1183） | hostfile 每行 `ip:rank_num`（MPICH 格式），行粒度=物理 host；`mpirun -f hostfile -n rank_size` |
| 仿真现状（asset/generate_cluster_topo.sh:795-799 servers_info 侧、generate_server_topo.sh:2214 rootinfo 侧、sim_models.h:47-67 Server 注释） | POD 形态按 8 board × 8 卡建模，**每 board 一个独立 host IP**（AA.BB.{board_id}.0）；**缺少 POD 级 host IP** |
| 仿真 ranktable local_id 口径（db_sim_runner_common.cc:166-168 注释） | POD 形态 local_id = board_id×每board卡数 + board内物理id（1dpod64 值域 [0,63]），与 A5 真机 local_id 口径**完全一致** → 仿真"POD"即真机"64 卡 AI Server host"，board 仅为仿真内部细分 |

**结论（评审确认）**：真机 POD 形态 hostfile 每 POD 一行（`ip:64`）；仿真集群生成逻辑
需补充 **POD 级 host IP**（Q2 决策），存储载体为**扩展现有 Host 表**（Q4 决策）。

---

## 4. 特性 F1：hostfile 顺序 rankid 分配

### 4.1 输入与语义

- CLI：`hccl-vm mock-comm <yaml> [--hostfile <path>]`
- 文件格式：与 MPICH/qqtest 真机 hostfile 一致，每行 `ip:rankNum`，支持 `#` 注释与空行：

```
# 训练节点ip:每节点rank数
10.11.12.12:2
10.11.12.13:4
```

- **行粒度 = 真机 host**：
  - server 形态：ip 命中 Host 表 server 级记录 → 单叶子（该 server）；
  - POD 形态：ip 命中 Host 表 **pod 级记录（新增）** → 按 board 升序展开为该 POD 的
    全部 board 叶子（如 `ip:64` → 8 个 board 叶子 × 8 rank）。
- **行序 = rank 块顺序**：全局 rankid 从 0 起按行序（含 POD 展开序）连续分块。
- **无 hostfile**：完全维持现状（topoMeta map 升序），零行为变化。

### 4.1.1 配置输入职责划分（评审澄清，重要）

hostfile 中**只有 `ip:num`**，对 num 对应的更细粒度配置（具体哪些卡、卡内顺序）
hostfile 不承载也无处承载；细粒度分配必须结合 mock-comm 的通信域配置文件（yaml）。
即：**hostfile 决定的是 rankid 与 server(/POD) 的对应关系**，三份输入职责如下：

| 输入 | 职责 |
|------|------|
| **hostfile** | 决定 **rankid ↔ server(/POD) 对应关系**（P1）：行序 = rankid 块顺序；num = 该 host 的 rank 数；ip = host 身份（server 形态为 server host ip，POD 形态为 pod host ip） |
| **通信域 yaml**（mock-comm 入参） | 决定哪些叶子参与通信域，以及每个 server 内选定的 device phy id 列表（ranks/ranks_range），即**层2：logicId ↔ phyDevId 对应关系**（logicId = 列表下标），见 §1.2 两层模型 |
| **hltRankInfo**（存在时，F2） | **层1 的优先来源**：rankid ↔ phyDevId（叶子内物理id）的细粒度对应关系逐行显式遵从文件，logicDevId 由物理id反查 yaml ranks 列表下标得到（不存在时层1 回退取余方式） |
| **静态集群拓扑**（start 加载，Host/Server 表） | 决定 ip ↔ (pod_id, server_id[, board_id]) 身份映射，为 V1/V2 校验提供依据 |

推论：num 本身读不出"对应哪些卡"——rankid↔phyDevId 由 hltRankInfo（优先）或取余方式（默认）
决定，phyDevId↔logicId 始终由 yaml ranks 列表（nodeMeta）决定；因此 V4 要求 num 与 yaml 卡数
**严格相等**（否则该 host 的 rank 无法完成层1 分配）。

### 4.2 POD 级 host IP 补充（集群生成逻辑改动，已细化到字段级）

**现有 host IP 流转链路**（调研结论）：

```
generate_cluster_topo.sh Step E(:775-828)
  compute_host_aa_bb(:668): default模式 AA=sp_idx+1, BB=srv_idx+1
  每叶子: host_ip = AA.BB.{board_id}.0, host_eid = build_eid_string(host_ip, sp, 0, 0)
  → servers_info.json: server_ip_list[]{super_pod_id, server_id, board_id, addr(=host_eid), form_type...}
→ topo_cluster_parser.cc:963-964 applyEntry: entry["addr"] → IR Board.hostEid(topo_cluster_ir.h:147)
→ InitServer(topo_ascend_cluster_parser.cc:1720-1762): Host表 ip_addr = eidToIP(board.hostEid)(:1755)
```

**IP 段位占用**：host = `AA.BB.{cc}.0`（cc=board_id，DD=0）；device = `AA.BB.{board}.{dd≥1}`
（generate_server_topo.sh:1211/:2207，DEVICE_PORT_START=1）。CC 段 board 取值远未用满，
**选定 CC=255 为 pod 级 host 保留段**：pod 级 host IP = `AA.BB.255.0`（AA/BB 与该 POD
的 board 级同段），生成期校验 board_num ≤ 254，超出报错。

**改动点（4 处，均在工具侧，业务原生格式文件零改动）**：

1. **生成侧** `asset/generate_cluster_topo.sh`（Step E）：对 `form_type=="pod"` 的 POD
   额外输出**顶层新数组** `pod_host_list`：
   ```json
   "pod_host_list": [
     {"super_pod_id": 0, "server_id": 3, "addr": "<build_eid_string(AA.BB.255.0, sp, 0, 0)>", "form_type": "pod"}
   ]
   ```
   独立数组而非混入 `server_ip_list`：不污染 `server_count`=叶子数 的既有语义，
   旧解析器对未知顶层键天然忽略（向后兼容）。
   **注意**：`generate_server_topo.sh` / `allocate_eid.sh` / rootinfo.json / topo.json
   **无需改动**——pod 级 IP 仅进工具专属的 servers_info.json（与 `port_type` 同先例：
   "hccl-vm工具专属字段, 不进topo.json等hccl业务原生格式文件"，:690 注释），
   hcomm 业务侧不感知。
2. **IR/解析侧** `include/topo/topo_cluster_ir.h` + `src/topo/topo_cluster_parser.cc`：
   IR `Server` 新增 `podHostEid` 字段（POD 形态下 Server 即 POD 分组节点，
   注释已明确"每叶子一份的属性下沉到 Board"，pod 级属性归 Server 层正合适）；
   解析 `pod_host_list` → `Server.podHostEid`。
   兼容：旧集群模型无该数组 → podHostEid 为空 → hostfile POD 行匹配时报
   `集群模型缺少 pod 级 host IP，请重新生成集群拓扑`。
3. **建库侧** `src/topo/topo_ascend_cluster_parser.cc` `InitServer`(:1720)：
   POD 形态在该 POD 各 board 的 Server/Host 行入库后，追加插入一行 **pod 级 Host 记录**：
   `ip_addr = eidToIP(Server.podHostEid)`、`level=1`、**`server_id = 0`（哨兵）**、
   `pod_id/srv_id = 该 POD 的 (super_pod_id, server_id)`（冗余字段，供反查全部 board：
   `Server 表 Eq(pod_id)+Eq(server_id)` → board 升序 serverKey 集合）。
4. **Host 表扩展** `include/runtime_state/sim_models.h`(:79-85) +
   `include/runtime_state/db_sim_runner_ops.h`(:71)：新增 `uint8_t level`
   （0=叶子级[server 形态的 server / POD 形态的 board]，1=pod 级）与
   `uint32_t pod_id/srv_id`（仅 level=1 行有效），表 Version bump。

**与现有 Host 查询的兼容性（风险 R3，设计已规避）**：
- `InsertRunner`（db_sim_runner_ops.cc:98）`GetOneByPred<Host>(Eq(server_id, serverKey))`：
  serverKey 自增从 1 起，pod 级行 `server_id=0` **永不命中**，无需改动（哨兵方案优于
  "逐查询加 level=0 过滤"——未来新增查询天然免疫）；
- `GetHostSize`（db_sim_runner_ops.cc:82-85）`Count<Host>(All)`：**必改**，加 level=0
  过滤（语义保持"叶子 host 数"）；
- `cmd_table_utils.cc:65` 全表展示：pod 行随表显示，输出标注 level 列（可接受，且有排查价值）。

**查询 helper（mock-comm 校验用）**：`GetHostByIp(ip)` →
- level=0 且 form_type=server → 单叶子（该 server）；
- level=0 且 form_type=pod → 该行为 **board 级 IP**：POD 形态 hostfile 行必须用 pod 级 IP，
  命中 board 级即报错（保证同一 hostfile 行粒度统一，防"半 pod 参与"歧义）；
- level=1 → 经 (pod_id, srv_id) 查 Server 表取该 POD 全部 board 叶子（board_id 升序展开）。

### 4.3 mock-comm 校验规则（全部 fail-fast）

| # | 规则 | 报错示例 |
|---|------|---------|
| V1 | ip 必须命中 Host 表（server 级或 pod 级），即属于已 `start` 的静态拓扑 | `hostfile ip X 不在集群拓扑中` |
| V2 | ip 反查出的 (pod_id, server_id[, board_id]) 必须与本次通信域配置（yaml 叶子集合）匹配 | `ip X 对应 spY/srvZ，未在通信域配置中声明`（即"校验 ip 与 superpod id/server id 是否匹配"） |
| V3 | hostfile 内 ip 不得重复 | `hostfile ip X 重复` |
| V4 | **rankNum 严格相等**（Q1 决策）：server 行 == 该 server yaml 卡数；pod 行 == 该 POD yaml 总卡数（展开后每 board 满配） | `hostfile ip X rankNum=N 与通信域配置卡数 M 不一致` |
| V5 | **集合完全一致**（Q3 决策）：hostfile 展开后的叶子集合 == yaml 叶子集合，不多不少 | `yaml 声明的 spY/srvZ 未出现在 hostfile` / `hostfile 存在 yaml 未声明的叶子` |
| V6 | Σ rankNum == yaml meta.rankNum | `hostfile 总rank数与 meta.rankNum 不一致` |
| V7 | **ranktable 模式排列校验**（完备性评审补齐）：`mock-comm ranktable` 用户自带文件时，显式 `rank_id` 集合必须是 `[0, rank_count)` 的排列（重复/越界/缺失均报错）——乱序合法，非排列非法 | `ranktable rank_id 非法: 重复值X / 越界值Y / 缺失值Z` |

**V4/V5 报错指引要求（完备性评审补齐）**：真机 mpirun 允许 `-n` 小于 slots 总和
（部分参与），而本工具 V4/V5 要求 hostfile 与 yaml **全集严格一致**——成员边界的裁剪
入口在 yaml 而非 hostfile。因此 V4/V5 报错文案必须附指引：
`本工具以通信域yaml为成员边界(hostfile仅决定顺序)；如需部分server/部分卡参与，
请先裁剪yaml的叶子声明或ranks列表，使其与hostfile一致`。
README 使用说明中同步写明该与真机的差异。

### 4.4 内部数据流改造

```
ParseHostfile(新增, src/utils/sim_common_api.cc 同层)
  → 有序叶子列表 [(podId, serverId, boardId, rankNum)]   (POD 行按 board 升序展开)
  → BuildCommConfigFromTopoMeta / CreateRankTableFile 的遍历序改为消费该有序列表
     (无 hostfile 时退化为 map 升序，行为不变)
  → ranktable.json 的 rank_id 按行序连续分块（rank_list 按 rank_id 升序输出）
```

运行侧无需感知 hostfile：`ParseTopoMetaFromRankTableFile`（db_sim_runner_common.cc:145）与
`ParseRanktable`（topo_ascend_cluster_parser.cc:1841）改为**按 ranktable 显式 `rank_id`
字段**构建映射（修复现状"丢弃 rank_id、按 map 序重建"的缺陷，即
RecordRankEidMapFromRankTableFile 注释中已知问题），ranktable 成为运行侧唯一事实源。

### 4.4.1 运行侧映射来源切换（关键规格，完备性评审补齐）

**现状缺陷**：yaml 模式下 `RefreshTopoMetaConfig` 把 **yaml 名**写入 `TopoMetaConfig.file_name`，
运行侧业务进程的 `LoadCommConfigData`（db_sim_runner_common.cc:259-278）→
`ParseCommConfigData`（:1482-1500）发现 fileName≠"ranktable" 时走 `ParseTopoMetaYaml`
**按 map 序重解析**——hostfile（CLI 参数，不落库）与 hlt 映射（只存在于生成的
data/ranktable.json）在这条路径上全部丢失。若不切换，hostfile/hlt 模式下每个业务进程
仍拿 map 序映射，按 rank 定位到**错误 server**。

**规格（必须实现）**：

1. yaml 模式下 mock-comm 完成时，`TopoMetaConfig.file_name` 统一改记 **`"ranktable"`**
   （yaml 模式必然已生成 `data/ranktable.json`——`CreateRankTableFile` 在
   `COMM_DOMAIN_UNINIT && !withRanktable` 时执行，两种模式收敛到同一载体）；
   yaml 原名可另存信息字段或日志，供人工追溯。
2. 运行侧 `LoadCommConfigData` 因此恒走 `ParseTopoMetaFromRankTableFile`（S1 增强版：
   保留显式 rank_id、叶子序=rank_id 首现序）构建 `servers[]` 与 `ranks[]`；
   **`ParseTopoMetaYaml` 直解析路径仅保留在 mock-comm 生成侧**（host 进程）。
3. 派生收益：`servers[]` 顺序 = ranktable 叶子序 = hostfile 行序 →
   `HCCL_VM_SERVER_INDEX` 语义（§4.5）自动一致，无需额外传递。
4. 已否决备选：TopoMetaConfig 扩展存 hostfile/hltRankInfo 路径、运行侧"重放"生成逻辑
   ——引入第二事实源，两侧一致性校验复杂化，违背"ranktable 唯一事实源"原则。

对应改动落入 §8 `db_sim_runner_common.cc` 行与 S1/S4 步骤；UT 锚点 UT-S1-07（§12.1）。

### 4.5 对既有机制的影响

- `HCCL_VM_SERVER_INDEX`（pytorch）：索引 `g_comm_config_data.servers` 下标，
  该下标序即叶子序 → hostfile 存在时自动变为 hostfile 行序（文档需注明：
  server 序号 = 叶子序号 = hostfile 行序展开后的顺序）。
- `GetServerKeyByRankId`（:1559）：从 rankOffset 连续块查询改为显式 per-rank 查询（§5.2 RankEntry）。
- 进程监控 RoundSlotArm 的 rank 总数计算（subcmd_mock_comm.cc:23/:97 `ResolveTotalRankNum`）不受影响（总数不变）。

### 4.6 已知建模差异（F5，本期不纳入）

POD 形态下仿真业务进程 `aclrtGetDeviceCount()` 返回 8（board 视角，
topo_ascend_cluster_parser.cc:647-649 注释），真机 64 卡 POD host 返回 64。
**不影响 P1/P2 正确性的论证**：hccl_test 在真机算 `dev_id = rank % 64`、在仿真算
`dev_id = rank % 8`；仿真按 rank→board 块定位 serverKey 后，`rank % 8` 命中的 board 内
logic_id 与真机 `rank % 64` 的 POD 级 local_id 指向**同一物理 NPU**
（local_id = board×8 + board内id，两侧口径同构）。仅依赖 dev_count 数值本身分支的用例可感知差异。
**适用边界（完备性评审补充）**：上述"公式自适应"论证仅覆盖**运行期计算的表达式**
（如 hccl_test `rank % aclrtGetDeviceCount()`）；对**固定配置文件**（hltRankInfo 中
写死的 devId）不成立——POD 形态真机文件是 host 全局口径（0..63），进仿真前必须
按 §5.3 换算为 board 叶子口径。

---

## 5. 特性 F2：hltRankInfo 全局映射

### 5.1 模式判定与文件发现（Q6 决策：纯文件存在性判断，无新增 mock-comm 参数）

mock-comm 与运行侧桩共用**同一个模式判定 helper**（保证两侧一致）：

```
1. HCCL_VM_ENABLE_PYTORCH=1        → pytorch 模式（此时若 hltRankInfo 可发现 → 报错互斥）
2. $HLT_RANK_INFO 指定路径存在      → hlt 模式
3. ./hltRankInfo 存在(cwd)         → hlt 模式
4. 否则                            → default 模式（取余，现状）
```

- `HLT_RANK_INFO` 环境变量现状见 §3.2：hlt 仅 TORINO procs 路径消费，MPI 主入口硬编码
  `./hltRankInfo`。工具侧同时支持两种发现方式；**推荐用户 `export HLT_RANK_INFO=<绝对路径>`**
  （mock-comm 与 mpirun 在同一 (hvm) shell 中继承，两侧解析到同一文件），并按真机习惯
  在业务 cwd 放置 `./hltRankInfo` 供 hlt 业务代码自读。
- **启动期显式打印（风险 R4 缓解）**：文件存在性判定是隐式全局开关，为防 cwd 残留/
  两侧 cwd 不同导致的"单边/错边解析"静默切换——mock-comm 执行时与每个业务进程首次
  模式判定时，各**显式打印一次**：`rank 映射模式 = default|hlt|pytorch`、发现方式
  （env/cwd）、**解析后的文件绝对路径**；mock-comm 与运行侧打印不一致时用户可直接目视发现。
- 模式一致性兜底：运行侧从文件解析出 (devId, rankId) 后，与 ranktable 派生的 rank 映射
  **交叉验证**（rankId 必须存在、设备必须吻合），不吻合即报错——覆盖
  "mock-comm 之后文件被改 / 两侧读到不同文件"的错乱场景。不引入模式标志字段。

### 5.2 统一内存模型：显式 RankEntry（取代 rankOffset 连续块）

```cpp
// include/runtime_state/db_sim_runner_common.h（CommConfigData 扩展）
struct RankEntry {
    uint32_t rankId;        // hcclRankid（ranktable 显式值；default 模式 == mpiRank）
    uint32_t mpiRank;       // default/hostfile 模式 == rankId；hlt 模式 == 文件行号
    uint64_t serverKey;     // 叶子节点
    uint32_t logicDevId;    // == Device.logic_id == nodeMeta 下标
    uint32_t phyDevId;      // nodeMeta[logicDevId]
};
struct CommConfigData {
    std::string fileName;
    std::vector<CommConfigServer> servers;  // 按叶子序（hostfile 行序或 map 序）
    std::vector<RankEntry> ranks;           // 按 rankId 索引；从 ranktable 显式 rank_id 构建
};
```

- 仍为**进程级内存缓存**（LoadCommConfigData 每进程加载一次），持久载体复用
  ranktable.json + hltRankInfo + Device/Host 表，**不新增 DB 表/JSON 载体**（评审结论）。
- `GetServerKeyByRankId`：遍历 ranks 或按 rankId 直接下标（rankId 为 [0,N) 排列）。
- rankOffset 字段保留（pytorch 分支与兼容用途），但不再是运行侧定位依据。

### 5.3 全局 hltRankInfo 文件契约

```
16            ← 首行: 全局 rankSize
0,3           ← 第 i 行(0起): devId,rankId; 行序 == MPI rank 序
1,2
...
```

- 行序 = MPI rank 的依据：仿真单机同 hostname → hlt `local_rank == proc_rank`
  （hlt_hccl_base_comm.cc:1939-1969 哈希计数退化）。
- **文件口径 = 仿真叶子口径（完备性评审修正；首列为物理id）**：`devId` 为**叶子内物理id**
  （device physic id；server 形态 = server 内 0..D-1；POD 形态 = **board 内 0..7**），
  hlt 用例经 `drvDeviceGetIndexByPhyId` 把它换算为逻辑id后调 `aclrtSetDevice(逻辑id)`；
  行序 = 按**叶子顺序**（hostfile 行序展开，无 hostfile 则 yaml map 序）拼接。
  两种形态与真机产物的关系不同：
  - **server 形态**：真机 host = 叶子，qqtest `generate_hlt_rank_info` 各 host 文件
    （devId 0..rank_num-1）**直接 `cat` 拼接即得**全局文件；
  - **POD 形态**：真机 POD host 文件为 64 行、devId 0..63（**host 全局口径**，
    qqtest 默认 `range(rank_num)`，mpi_gstool_utils.py:481-489），**不可直接 cat**
    （devId 8..63 超出 board 叶子物理id域 [0,8)）。须做**口径换算**：
    ```
    将 POD host 的 64 行按 rank 序切成 8 个 board 块（块 b = 该 POD 第 b 个 board，
    块划分与通信域配置的 rank 块一致）；块内每行:
      校验 devId / 8 == b（否则该 rank 绑卡跨 board，与仿真 board 叶子模型冲突，报错）
      devId' = devId % 8
    ```
    换算 + 拼接小工具由"可选"升级为 **POD 形态 hlt 场景的必备配套**（见 §7）；
    换算规则同时写入用户文档。
  - 注：§4.6 的"公式自适应"等价论证仅对**运行期计算的表达式**（hccl_test 的
    `rank % aclrtGetDeviceCount()`）成立；对 hltRankInfo 这类**固定文件**不成立，
    必须显式换算口径。
- **拼接契约（方案A，评审确认）**：全局文件行段与叶子 rank 块对齐；rankId 允许任意排列
  （这正是 hlt 与取余方式的本质区别）。
- W3 报错文案增强：`phyDevId` 不在叶子 nodeMeta 物理id集合且叶子为 POD board 时，追加提示
  "疑似 POD host 全局口径（devId 0..63）未换算，请检查 devId 是否已按 board 取模（§5.3 换算规则）"。
- 工具解析规则与 hlt `gethltRankInfo`（hlt_procs_test_main.cpp:412-462）**逐语义对齐**
  （首行 rankSize、`devId,rankId` 逗号分隔、空行跳过、stoi 异常即报错），
  避免工具与业务对同一文件理解不一致。

### 5.4 mock-comm 侧：合成与校验

合成流程（hlt 模式）：

1. 确定有序叶子列表（hostfile 优先，否则 yaml map 序）→ MPI rank 块划分；
2. 解析全局 hltRankInfo → `[(phyDevId_i, rankId_i)]`（i = mpiRank，首列为叶子内物理id）；
3. 校验（W 系列，fail-fast）：

| # | 规则 |
|---|------|
| W1 | 行数 == 首行 rankSize == Σ叶子卡数 == yaml meta.rankNum |
| W2 | `{rankId_i}` 是 `[0, N)` 的排列（hcomm 要求 rank_id 全局唯一且在范围内） |
| W3 | `phyDevId_i` ∈ 该叶子 nodeMeta **物理id集合**（行段与叶子块对齐，即拼接契约） |
| W4 | 同一叶子块内 phyDevId 互不重复（否则两个 rank 绑定同一张卡） |

4. 生成 `data/ranktable.json`：MPI rank i 的条目 → `rank_id = rankId_i`（层1，遵从文件）、
   `phyDevId = phyDevId_i`（文件首列原值）；`logicDevId = nodeMeta 中物理id的下标`
   （层2 反查，`CreateRankTableFile` 内断言 `nodeMeta[logicDevId] == phyDevId_i` 闭环）；
   `Device.logic_id` 仍 = nodeMeta 下标（Device 表无需改动）；rank_list 按 rank_id 升序输出；
5. `RecordRankEidMapFromRankTableFile`（:431）照常（rank_id 已为真值，estimate 对端解析自动正确）。

### 5.5 运行侧解析链（hlt 模式）

```
mpiRank (env OMPI_COMM_WORLD_RANK / PMI_RANK)
  → hltRankInfo[mpiRank] → (phyDevId, 真rankId)
  → 真rankId → CommConfigData.ranks[真rankId] → serverKey / logicDevId / phyDevId
  → hlt 用例经 drvDeviceGetIndexByPhyId(phyDevId) 换算 → aclrtSetDevice(逻辑id)
    → Device(serverKey, logic_id==换算后逻辑id) → deviceKey
```

改造点：

| 位置 | 改动 |
|------|------|
| `GetRankIdByMPI`（db_sim_runner_common.cc:1417） | 新增 hlt 分支：读文件得真 rankId（修复坏点④：AICPU payload / device 侧身份） |
| `GetServerKeyByRankId`（:1559） | 连续块 → RankEntry 查询（修复乱序定位） |
| `aclrtSetDevice`（aclrt_device_stub.cc:98） | 入参逻辑id与"文件 phyDevId 换算出的逻辑id"交叉校验（ranktable 派生 logicDevId；ranks[] 未构建时按通信域缓存 phyIds 反查兜底），**不一致报错 fail-fast**（Q7 决策）；payload.rankId = 真 rankId |
| `HcclCommInit*` / `BuildWorldMember`（hccl_comm_stub.cc:138） | 无需改动（HcclGetRankId 取真值，天然正确；错配防护边界见 §5.7） |
| ranktable rank_id | mock-comm 已按真值生成 → hcomm `GetPeer(myRank)` 命中正确条目（修复坏点③，CheckRankGraphAddrs 通过） |

### 5.6 estimate 模式支持（Q8 决策：纳入本期）

- estimate 单进程 `-np 1`：mpiRank=0 → hltRankInfo 第 0 行 → `ran_ids[0]/dev_ids[0]`；
- `MPI_Comm_size` 劫持（src/proxy/level0/mpi_stub.cc:99，读 ranktable rank_count）不受影响；
- 对端 rank 解析走 `RankEidMap`（rank_id 已是真值）自动兼容；
- `GetRankIdByMPI` 的 0xFFFF 哨兵 / 单 server 回退逻辑保持；
- **直跑边界（完备性评审补齐）**：hlt 分支拿不到 mpiRank（无 mpirun、无
  `OMPI_COMM_WORLD_RANK`/`PMI_RANK`，如 python/脚本直跑）时——
  - **estimate 模式**：默认按 mpiRank=0 解析（与"estimate 仅构造 rank0 执行路径"语义一致），
    打 WARN 提示；
  - **normal 模式**：**报错** `hlt 模式依赖 MPI 环境变量定位 hltRankInfo 行号，
    请经 mpirun 启动（或确认 estimate 模式）`，不做静默回退（防止多进程直跑时
    全部进程落到第 0 行的错乱）；
- 新增 estimate+hlt 集成用例验证（含 `-np 1` 与直跑两个分支）。

### 5.7 边界与互斥

- hlt 模式与 pytorch 模式互斥（判定顺序见 §5.1，同时命中报错）；
- hlt 非 MPI fork 路径（§3.2）不在本期范围；
- hltRankInfo 存在但非 hlt 业务（如跑 hccl_test）：模式判定按文件存在即 hlt——
  文档需明确"运行 hccl_test 前勿在 cwd/环境残留 hltRankInfo"，交叉验证可兜底报错。
  **评审决策（P2 验证期关闭）**：不做 `HcclCommInit*` 层的运行期 rankId 二次拦截。
  理由：恒等形态文件下 hccl_test 与 hlt 业务在 API 边界传参完全一致，无法可靠判定
  "当前业务是否 hccl_test"；乱序形态下 `aclrtSetDevice` devId 交叉校验已覆盖可观察错配。
  错配（如 rankId 乱序且 devId 恰与取余一致）时的深层崩溃属**用户配置责任**，
  以 README §4.3.5 显著警示替代运行期拦截，不作为工具缺陷修复。

---

## 6. 特性 F3：pytorch 环境变量收编（行为零变化）

对外契约不变：`HCCL_VM_ENABLE_PYTORCH` / `HCCL_VM_SERVER_INDEX` 语义、设置时机
（start 前 export）、pytorch_guide.md 使用方式全部保持。

内部收敛：

1. **策略归一**：`logicDevId = pytorchMode ? deviceIdx : rankId % N`
   （topo_ascend_cluster_parser.cc:1181）拆为 RankPlanGenerator 的两个策略值：
   - `sequential-modulo`（default/hlt/hostfile 共用）：`rankId % N`
   - `local-order`（pytorch）：`deviceIdx`
   二者仅在非等卡拓扑下有差异（pytorchMode 引入初衷），等卡场景输出逐位一致。
2. **解析链归一**：pytorch 分支 `全局rankId = 入参logicDev + servers[idx].rankOffset`（:1454）
   改为 `RankEntry(serverKey==servers[idx].serverKey && logicDevId==入参).rankId`
   （连续等卡下等价，乱序/非等卡下更通用）。
3. **hostfile 兼容自动获得**：servers[] 按叶子序排列，`HCCL_VM_SERVER_INDEX` 即索引该顺序。
4. estimate 组合：pytorch 无 MPI，不与 estimate 叠加，维持现状。

回归基线：pytorch_guide.md 的 118（单 server）/128（双 server）用例输出逐位一致。

---

## 7. 暂缓与不纳入项

**范围原则（评审澄清）**：本期仅专注 **hostfile、hltRankInfo、通信域 yaml 三份配置输入**的
兼容方案（分别对应 P1 顺序、层1 优先来源、层2 选卡，见 §1.2 / §4.1.1）。
业务侧环境变量适配——`HCCL_TEST_USE_DEVS`、`HCCL_USE_DEVS`、`ASCEND_RT_VISIBLE_DEVICES`、
`HCCL_LOGIC_SUPERPOD_ID`——**整体撇开、暂不适配**：工具当前不消费这些变量，撇开不影响
现有功能；待三输入方案落地稳定后再启动兼容（附录B 仅作背景参考）。
唯一例外：`HLT_RANK_INFO` 是 hltRankInfo 的文件发现机制，属于 F2 范围内项（§5.1）。

| 项 | 状态 | 说明 |
|----|------|------|
| `HCCL_TEST_USE_DEVS`（F4） | 暂缓 | RankPlanGenerator 预留 `use_devs` 策略位：`logicDevId = sorted_devs[rank % size]`；实现时 mock-comm 读取该环境变量并校验列表 ⊆ 叶子 logicId 域、len == 每叶子 rank 块大小。变量详解见附录 B.2.2（hlt 变体 `HCCL_USE_DEVS` 见 B.2.3） |
| hlt `mpi_get_para` 偏移公式 `(rank+4)%16` | 暂缓 | 同属 P2 策略扩展，随 F4 一并解决 |
| POD 形态设备视野 8 vs 64（F5） | 不纳入本期 | 见 §4.6 论证；如需彻底对齐（Server行=pod、physical_id 0-63、used_dev_num=64）建议单独立项 |
| hlt 非 MPI fork 路径 | 不纳入 | 与 `mock-comm ranktable` 模式天然兼容 |
| 全局 hltRankInfo 拼接/换算工具 | **POD 形态必备** | server 形态：真机分 host 文件直接 cat 拼接；POD 形态：真机 host 文件为 devId 0..63 全局口径，**必须换算**（按 board 切块 + devId%8，见 §5.3）后才可用——换算+拼接脚本随 S5 交付，非可选 |

---

## 8. 改动文件清单

| 文件 | 改动 | 特性 |
|------|------|------|
| `asset/generate_cluster_topo.sh`（Step E :775-828） | servers_info.json 新增顶层 `pod_host_list`（pod 级 host IP/EID，`AA.BB.255.0` 保留段，board_num≤254 校验）；`generate_server_topo.sh`/`allocate_eid.sh`/rootinfo/topo.json 零改动 | F1 |
| `include/topo/topo_cluster_ir.h`、`src/topo/topo_cluster_parser.cc` | IR `Server` 增 `podHostEid`；解析 `pod_host_list`（缺省为空，向后兼容） | F1 |
| `include/runtime_state/sim_models.h`（Host :79-85）、`include/runtime_state/db_sim_runner_ops.h`（:71） | Host 表增 `level`（0=叶子级/1=pod级）与 `pod_id/srv_id` 字段（Version bump，发布说明注明需重新 start） | F1 |
| `src/runtime_state/db_sim_runner_ops.cc` | `GetHostSize`(:82) 加 level=0 过滤（R3）；`InsertRunner`(:98) 经哨兵设计天然免疫、不改 | F1 |
| `include/runtime_state/db_sim_runner_common.h`（:49-63） | CommConfigData 增 `std::vector<RankEntry> ranks`；RankEntry 定义 | 基础 |
| `src/topo/topo_ascend_cluster_parser.cc` | `InitServer`(:1720) 追加 pod 级 Host 行；`CreateRankTableFile`(:1103) 策略化+叶子序；`ParseRanktable`(:1841) 保留显式 rank_id | F1/F2/F3 |
| `src/utils/sim_common_api.cc` | 新增 `ParseHostfile`（ip:rankNum，含 pod IP 展开）；`ParseTopoMetaYaml`(:266) 不变 | F1 |
| `src/runtime_state/db_sim_runner_common.cc` | `BuildCommConfigFromTopoMeta`(:214) 按叶子序+构建 RankEntry；`ParseTopoMetaFromRankTableFile`(:145) 按显式 rank_id；**`RefreshTopoMetaConfig`(:1502) yaml 模式改记 "ranktable" + `LoadCommConfigData`(:259) 恒经 ranktable 重建（§4.4.1 映射来源切换，缺口1修复）**；`GetRankIdByMPI`(:1417) 三模式统一（含 estimate 直跑边界 §5.6）；`GetServerKeyByRankId`(:1559) per-rank 查询；共享模式判定 helper；hltRankInfo 解析（与 gethltRankInfo 语义对齐） | F1/F2/F3 |
| `src/cmd/subcmd/subcmd_mock_comm.cc` | `--hostfile` 参数；V1~V7 / W1~W4 校验 fail-fast（V4/V5 文案含裁剪指引；V7=ranktable 模式 rank_id 排列校验） | F1/F2 |
| `src/proxy/level2/aclrt_device_stub.cc` | **实际零改动**（见附录A实施记录偏差2：devId fail-fast 收敛在 GetRankIdByMPI） | F2 |
| `asset/convert_hlt_rank_info.py`（新增） | 真机分 host hltRankInfo → 仿真全局文件：server 形态拼接 / POD 形态 `--pod` 换算（devId%cbp + 跨board校验） | F2 |
| `src/proxy/level0/mpi_stub.cc` | 不改（estimate 劫持逻辑兼容） | — |
| `docs/rank_mapping_extension_design.md`（本文档） | 新增 | — |
| `README.md`、`docs/pytorch_guide.md`、`docs/faq/` | 使用方式更新：hostfile 用法（含**与真机 mpirun 差异**：成员边界由 yaml 裁剪、hostfile 仅决定顺序）、HLT_RANK_INFO 约定、**POD 形态 hltRankInfo 口径换算说明（§5.3）**、SERVER_INDEX=叶子序号说明、hltRankInfo 残留告警 | F1/F2/F3 |
| 测试脚本/用例 | 见 §10 | 全部 |

---

## 9. 兼容性矩阵

| 场景 | 现状 | 改造后 | 行为 |
|------|------|--------|------|
| hccl_test 默认取余（yaml，无 hostfile） | ✓ | default 模式 | **逐位一致** |
| hccl_test 非等卡（1卡+2卡文档场景） | ✓ | default 模式 | **逐位一致**（modulo 策略保留） |
| pytorch 118/128 | ✓ | local-order 策略 + RankEntry 查询 | **逐位一致** |
| mock-comm ranktable 模式 | ✓ | ParseRanktable 改为保留 rank_id + V7 排列校验 | 顺序输入下等价；乱序 ranktable 由"错误重建"变为"正确解析"；非法排列（重复/越界/缺失）被 V7 拒绝 |
| estimate 模式（default） | ✓ | 不变 | 逐位一致 |
| estimate + hlt | ✗ | **新增支持** | 第 0 行解析 |
| hostfile 顺序（跨超节点乱序） | ✗ | **新增支持** | V1~V6 校验 |
| hltRankInfo（rankId==mpiRank 恒等文件） | ✗（ranktable 配对可能错） | **新增支持** | 与 default 结果一致（校验通过时） |
| hltRankInfo（乱序 rankId） | ✗ | **新增支持** | W1~W4 校验 + fail-fast |
| HCCL_TEST_USE_DEVS | ✗ | 暂缓 | 策略位预留 |

---

## 10. 验证计划

### 10.0 核心需求验收回归（A/B 场景，贯穿开发全程，最高优先级）

本次修改的两个最初需求——**① rankid 乱序（hostfile 驱动）、② hltRankInfo 文件映射**——
固化为三个验收场景。开发过程中每完成相关 Step 必须重点回归对应场景，
里程碑（M2/M3/M5）时全量执行；任何一项断言失败即阻塞合入。

**场景 A：rankid 乱序（hostfile 驱动，验收需求 1.1）**

- 拓扑：缩减等价场景（快，随每次提交跑）——2 superpod × 各 2 server × 各 2 卡 = 8 rank，
  hostfile 行序交叉：`sp0/srv0 → sp1/srv0 → sp0/srv1 → sp1/srv1`；
  全量场景（里程碑跑）——§1.3 示例拓扑（superpod0: server1(8)+server2(8)+pod2(64)，
  superpod1: pod1(64)，共 144 rank，含 pod 级 IP 行）。
- 断言：
  - A1 ranktable.json 的 rank_id 按 hostfile 行序连续分块（缩减场景：srv 块序 = 行序；
    全量场景：server1=0-7、server2=8-15、pod1=16-79、pod2=80-143）；
  - A2 **需求原文性质**：同一超节点的 rankid 集合不连续（superpod0={0-15,80-143}），
    不同超节点的 rankid 连续（superpod1={16-79}）；
  - A3 每条 rank_id 的 net_instance_id/device_id 与所属叶子正确配对（rank_id→device 无错位）；
  - A4 端到端：`mpirun -np N` 跑 hccl_test alltoall，CheckRankGraphAddrs 通过、
    Communicator 表 rank_id/deviceKey 正确、checker 绿；
  - A5 运行侧日志验证 rank→server 解析按 hostfile 块序（GetCurServerId 命中正确 serverKey）。
- 执行时机：S4 完成时（缩减+全量）；S5/S6/S7 每步完成后复跑缩减场景（防回归）；S8 全量。

**场景 B：hltRankInfo 文件映射（验收需求 1.2）**

- 输入：全局 hltRankInfo（16 rank，`ran_ids` 为**非恒等排列**、`dev_ids` 非顺序，
  如 `rankId 序 = [5,0,7,1,...]`），配套 yaml（2 server × 8 卡）；
  对照组：恒等文件（`i,i` 逐行）。
- 断言：
  - B1 W1~W4 校验通过（合法文件）；恒等文件生成的 ranktable 与 default 模式**逐位一致**；
  - B2 乱序文件：ranktable 的 rank_id=文件真值，rank_id↔device 配对遵从文件
    （`rank_id=ran_ids[i]` ↔ `(叶子L(i), nodeMeta[dev_ids[i]])`）；
  - B3 端到端：`mpirun` 跑 hlt（`gstool ccl_hlt_test.so new_hlt_test_main,...`），
    每进程业务 rankId=文件值；CheckRankGraphAddrs 通过；**Communicator 表 rank_id=真 rankId
    （≠MPI rank，乱序得证）**；AICPU payload.rankId=真值；
  - B4 estimate+hlt：`-np 1` 跑通，对端 rank 经 RankEidMap（真值）解析正确；
  - B5 负例全触发：W2（非排列）/W3（devId 越界）/W4（同叶子重复卡）/
    aclrtSetDevice devId 不一致 fail-fast / mock-comm 后篡改文件交叉验证报错。
- 执行时机：S5 完成时跑 B1/B2/B5（生成侧断言）；S6 完成时跑全部；S7/S8 复跑防回归。

**场景 C：A+B 组合（hlt 用例走 hostfile，两需求叠加的完整形态）**

- hostfile 乱序叶子 + hltRankInfo 乱序 rankId（行段与 hostfile 块划分对齐，§5.3 拼接契约）；
- 断言：C1 ranktable 同时满足 A1~A3 与 B2；C2 hlt 端到端通过（同 B3）；
  C3 W3 校验按 hostfile 块划分对齐（块错位文件被拒绝）。
- 执行时机：S6 完成时首跑；S8 全量。

### 10.1 常规验证项

**回归（零变化承诺）**
1. default：`mock-comm 112/118/128` + `mpirun -np N` 跑 hccl_test alltoall/reduce_scatter，
   比对 ranktable.json、Communicator 表、checker 结果与改造前逐位一致；
2. 非等卡：按 `ranktable_rankid_device_conflict_analysis.md` 的 (1卡,2卡) 拓扑复跑，
   CheckRankGraphAddrs 通过；
3. pytorch：pytorch_guide.md 118/128 全流程，输出一致。

**新增功能**
4. hostfile：构造 §1.3 示例拓扑（superpod0×2 server + superpod1×1 pod + superpod0×1 pod），
   验证 rank 块按行序（同超节点不连续/跨超节点连续）、V1~V6 各报错分支逐一触发；
5. POD 级 IP：`ip:64` 行命中 pod 级 Host 记录（level=1）并按 board 升序展开；
   POD 形态下使用 board 级 IP 的行报错（§4.2 查询 helper 规则）；旧集群模型
   （无 pod_host_list）报"请重新生成集群拓扑"；
6. hlt：全局 hltRankInfo 恒等文件（结果==default）与乱序文件（ran_ids 打乱）各跑
   `gstool ccl_hlt_test.so new_hlt_test_main,...`（mpirun），验证 ranktable rank_id、
   AICPU payload rankId、Communicator 表、CheckRankGraphAddrs、mpiRankmap 语义；
7. hlt 负例：W1~W4 各校验分支；devId 交叉校验 fail-fast；mock-comm 后篡改文件的交叉验证兜底；
8. estimate+hlt：`-np 1` 跑通，RankEidMap 对端解析正确。

**一致性自检（建议实现为 mock-comm 内置断言）**
9. 生成 ranktable 后回读，验证 `rank_id → (server, phyDev)` 与 RankEntry 完全一致
   （即冲突分析文档"路径A/路径B"一致性要求在生成期即闭环）。

---

## 11. 分步骤代码开发实施流程

### 11.0 总览与依赖关系

```
S0 基线准备（无代码改动，归档比对基准）
   │
S1 基础数据模型（RankEntry + ranktable 保留 rank_id）        ←纯重构，行为零变化
   │
S2 生成侧策略化（RankPlanGenerator 骨架，F3 生成侧归一）    ←纯重构，行为零变化
   │
   ├─ S3 F1 静态拓扑侧（pod 级 host IP 数据链路）            ←向后兼容扩展
   │     │
   │     └─ S4 F1 mock-comm 侧（ParseHostfile + V校验 + 顺序贯通）
   │           │
   ├─ S5 F2 hltRankInfo 生成侧（模式判定 + W校验 + ranktable 合成）
   │     │
   │     └─ S6 F2 hltRankInfo 运行侧（GetRankIdByMPI hlt分支 + fail-fast + estimate）
   │
   └─ S7 F3 pytorch 运行侧归一（依赖 S1 RankEntry）          ←纯重构，行为零变化
              │
S8 文档收尾 + 一致性自检 + 全量回归（§10 验证计划 1~9 全跑）
```

- 推荐串行顺序：S0→S1→S2→S3→S4→S5→S6→S7→S8（与评审讨论顺序一致）；
  S7 仅依赖 S1，可与 S4~S6 并行。
- 每步统一工作流：编码 → `./build.sh` 编译 → `test/run_ut.sh`（相关目录）→
  本步集成验证 → 门禁比对（对照 S0 基线）→ 提交（一个 Step 一个 commit，便于回退）。
- 风险控制原则：S1/S2/S7 为纯重构（门禁=基线逐位一致）；S3 为向后兼容扩展
 （旧集群模型/旧 servers_info.json 必须照常工作）；S4/S5/S6 为新功能
 （无 hostfile / 无 hltRankInfo 时必须走原路径，开关天然隔离）。

---

### S0 基线准备（0.5 天，无代码改动）

| 项 | 内容 |
|----|------|
| 目的 | 固化"逐位一致"回归的比对基准 |
| 动作 | ① `./build.sh` 全量构建 + `test/run_ut.sh` 全量 UT，确认基线绿；② 跑 `mock-comm 112/118/128` + `mpirun -np N hccl_test`（README §3.2.2 流程），归档 `data/ranktable.json`、`hccl_sim.db` 的 Communicator/Device/Host 表 dump、业务 log；③ 非等卡拓扑（冲突分析文档的 1卡+2卡 场景）跑一轮归档；④ pytorch 118/128——**环境不可用时记 SKIP+原因**，逻辑等价性由不依赖 torch 环境的 UT-S7-01 矩阵兜底（风险 R7） |
| 比对规范化（R7） | "逐位一致"仅对**确定性产物**成立：ranktable.json 全文比对（无时间戳/自增字段）；DB dump 只比**业务字段投影**（剥除自增主键 id，按 pod_id/server_id/board_id/logic_id/physical_id/rank_id/device 关联等语义列比对）；日志剥时间戳/PID 后仅比对关键断言行（Init Rank/deviceKey/CheckRankGraphAddrs 结果行） |
| 产出 | `archive/baseline_<date>/` 基线工件 |
| 门禁 | 基线本身全绿 |

### S1 基础数据模型：RankEntry + ranktable 保留显式 rank_id（2~3 天）

| 项 | 内容 |
|----|------|
| 目的 | 打破 A2/A1 的运行时依赖：rank 映射从"rankOffset 连续块推导"改为"显式 per-rank 表" |
| 前置 | S0 |
| 改动 | ① `db_sim_runner_common.h`：新增 `RankEntry{rankId, mpiRank, serverKey, logicDevId, phyDevId}`，`CommConfigData` 增 `ranks`（§5.2）；② `db_sim_runner_common.cc`：`ParseTopoMetaFromRankTableFile`(:145) 解析显式 `rank_id`（net_instance_id 定位叶子 + device_id 定位 phyId），产出 ranks[]；`BuildCommConfigFromTopoMeta`(:214) 在默认遍历序下同步填充 ranks[]（rankId=mpiRank=序数，logicDevId=rankId%D）；`GetServerKeyByRankId`(:1559) 改为查 ranks[]（空则回退旧 rankOffset 逻辑作防御）；③ `topo_ascend_cluster_parser.cc`：`ParseRanktable`(:1841) 同样保留 rank_id（host 侧 ranktable 模式），并新增 **V7 排列校验**（rank_id 集合==[0,rank_count) 排列）；④ **映射来源切换（§4.4.1，缺口1修复）**：`RefreshTopoMetaConfig`(:1502) yaml 模式改记 `"ranktable"`，运行侧 `LoadCommConfigData`(:259) 恒经增强版 `ParseTopoMetaFromRankTableFile` 重建 servers[]/ranks[]（yaml 直解析仅存于生成侧） |
| 单测 | UT-S1-01~08（§12.1）：乱序 rank_id 解析、ranks[] 构建、新旧路径等价性、golden 零差异、**proxy 重建走 ranktable（UT-S1-07）**、V7 负例（UT-S1-08） |
| 集成验证 | S0 基线回归 1/2 复跑：ranktable.json 逐位一致、用例通过、Communicator 表一致 |
| 门禁 | **default 模式行为零变化**（逐位比对） |

### S2 生成侧策略化：RankPlanGenerator 骨架（1~2 天）

| 项 | 内容 |
|----|------|
| 目的 | 打破 A3：`CreateRankTableFile` 的 rank→device 决策参数化，同时完成 F3 生成侧归一 |
| 前置 | S1 |
| 改动 | `topo_ascend_cluster_parser.cc`：① 定义策略枚举 `RankDevStrategy{SequentialModulo, LocalOrder, /*预留 UseDevs, HltRankInfo*/}`；② `CreateRankTableFile`(:1103-1215) 的 `:1181` 公式拆到策略函数（pytorchMode env → LocalOrder，否则 SequentialModulo）；③ 遍历序参数化：函数签名接受"有序叶子列表"（本步默认传 map 序，为 S4 hostfile 预留接口） |
| 单测 | UT-S2-01~04（§12.2）：两策略输出矩阵（等卡/非等卡）golden 逐位比对 |
| 集成验证 | S0 基线回归 1/2/3 逐位一致 |
| 门禁 | 策略化后输出与现状逐位一致 |

### S3 F1 静态拓扑侧：pod 级 host IP 数据链路（2 天）

| 项 | 内容 |
|----|------|
| 目的 | 为 hostfile POD 行提供 ip↔POD 匹配数据（§4.2 四处改动） |
| 前置 | S0（与 S1/S2 无强依赖，可并行） |
| 改动 | ① `asset/generate_cluster_topo.sh` Step E(:775-828)：board_num≤254 校验 + 输出顶层 `pod_host_list`（IP=`AA.BB.255.0`，EID=build_eid_string(ip, sp, 0, 0)）；② `include/topo/topo_cluster_ir.h`：`Server` 增 `podHostEid`；③ `src/topo/topo_cluster_parser.cc`：解析 `pod_host_list`（缺失→空，仅 WARN，向后兼容）；④ `sim_models.h`(:79-85) + `db_sim_runner_ops.h`(:71)：Host 表增 `uint8_t level`（0=叶子级/1=pod级）与 `pod_id/srv_id` 冗余字段，Version bump；⑤ `topo_ascend_cluster_parser.cc` `InitServer`(:1720)：POD 形态追加 level=1 Host 行（**server_id=0 哨兵 + pod_id/srv_id 关联**，R3 规避：现有 `Eq(server_id,serverKey)` 查询永不命中 pod 行）；⑥ `db_sim_runner_ops.cc` `GetHostSize`(:82)：加 level=0 过滤（R3 必改点）；⑦ 新增 `GetHostByIp` helper（返回 level + 叶子归属，供 S4 校验消费） |
| 单测 | UT-S3-01~07（§12.3）：pod_host_list golden、IR/Host 表入库、旧模型兼容、GetHostByIp 四分支 |
| 集成验证 | 重新生成 1dpod64 集群（`ascend950_cluster_16_server_1dpod64.yaml`）→ `start` → 查 Host 表 level=1 行；旧集群模型 start/mock-comm/mpirun 全流程不受影响 |
| 门禁 | 旧集群模型（无 pod_host_list）行为零变化；DB schema 升级路径正常（Version bump 后旧库重建）；**发布说明必须列出**：Host 表 Version 2→3，升级后旧安装库不兼容，需重新执行 `hccl-vm start` 重建静态拓扑（风险 R5）；UT-S3-08 通过（InsertRunner/GetHostSize 对 pod 行免疫） |

### S4 F1 mock-comm 侧：ParseHostfile + 校验 + 顺序贯通（3 天）

| 项 | 内容 |
|----|------|
| 目的 | P1 落地：rankid 块顺序由 hostfile 行序决定 |
| 前置 | S2（有序叶子列表接口）、S3（GetHostByIp） |
| 改动 | ① `src/utils/sim_common_api.cc`：新增 `ParseHostfile`（`ip:num`、#注释、空行、格式错误 fail-fast；POD 级 ip → 按 board 升序展开）；② `subcmd_mock_comm.cc`：`--hostfile <path>` CLI11 选项 + V1~V6 校验（§4.3，含"POD 形态命中 board 级 IP 报错"规则）；③ 校验通过的有序叶子列表注入 `BuildCommConfigFromTopoMeta` / `CreateRankTableFile`（无 hostfile 时传 map 序，路径不变）；④ 报错文案按 §4.3 表格 |
| 单测 | UT-S4-01~16（§12.4）：ParseHostfile 格式/负例、V1~V6 各报错分支、乱序 golden（含核心验收 ★UT-S4-15） |
| 集成验证 | 构造 §1.3 示例拓扑（2 superpod 交叉顺序，含 pod 行 `ip:64`）：ranktable rank_id 按行序分块（同超节点不连续/跨超节点连续）→ `mpirun -np 144` 跑 hccl_test alltoall → CheckRankGraphAddrs 通过 → checker 绿；无 hostfile 回归逐位一致 |
| 门禁 | hostfile 端到端打通；无 hostfile 零变化 |

### S5 F2 hltRankInfo 生成侧：模式判定 + 合成 + W 校验（2~3 天）

| 项 | 内容 |
|----|------|
| 目的 | 层1 优先来源落地（配置侧）：ranktable 的 rank_id 遵从文件 |
| 前置 | S2（策略位）；与 S4 组合时依赖 S4（叶子序），可先按 map 序独立实现 |
| 改动 | ① 共享 helper（建议放 `db_sim_runner_common` 或独立 util，注意 proxy so 链接层级）：模式判定（§5.1 四级规则：pytorch env → $HLT_RANK_INFO → ./hltRankInfo → default）+ hltRankInfo 解析器（**逐语义对齐** `gethltRankInfo`：首行 rankSize、`devId,rankId`、空行跳过、stoi 异常报错）；② mock-comm：hlt 模式下 W1~W4 校验（§5.4）+ 合成 ranktable（`rank_id=ran_ids[i]`、`phyDevId=nodeMeta[devId_i]`、rank_list 按 rank_id 升序输出）+ pytorch/hlt 互斥报错；W3 文案增强（POD board 叶子疑似未换算口径时提示 §5.3 换算规则）；③ **POD 形态换算+拼接脚本**（`asset/` 或 `tools/` 下交付，缺口2修复）：真机 POD host 文件（devId 0..63 host 全局口径）→ 按 board 切块、校验 `devId/8==块序`、`devId%=8`，输出仿真叶子口径全局文件 |
| 单测 | UT-S5-01~18（§12.5）：解析器边界、模式判定、W1~W4 负例、恒等文件==default golden、乱序合成（核心验收 ★UT-S5-14/15）、**POD 口径换算正/负例（UT-S5-17/18）** |
| 集成验证 | 恒等文件：ranktable 与 default 逐位一致；乱序文件（ran_ids 打乱）：rank_id↔device 配对符合文件、`RecordRankEidMapFromRankTableFile` 真值入表 |
| 门禁 | **与 S6 合并为同一交付里程碑 M3（风险 R6）**：S5 单独落地会形成"静默错结果"窗口——mock-comm 已按文件生成真 rank_id 的 ranktable，而运行侧仍按 MPI rank 查 ranks[]，乱序时定位到错误 server 而非报错。若交付上必须拆分，则 S5 须同时落**运行侧占位保护**：检测到 hlt 模式即报错 `hlt 运行侧支持未启用（S6 未完成）`，宁报错不错配；禁止以"中间态、commit message 注明"方式进入主干 |

### S6 F2 hltRankInfo 运行侧 + estimate（2~3 天）

| 项 | 内容 |
|----|------|
| 目的 | 打破 A2：运行侧进程身份 = mpiRank → 文件 → 真 rankId |
| 前置 | S1（ranks[] 查询）、S5（文件与 ranktable 已同源生成） |
| 改动 | ① `GetRankIdByMPI`(:1417)：hlt 分支——mpiRank(env) → hltRankInfo[mpiRank] → 返回真 rankId；并做**一致性交叉验证**（文件映射 vs ranktable 派生 ranks[]，不吻合报错，覆盖"mock-comm 后文件被改"场景）；② `aclrt_device_stub.cc` `aclrtSetDevice`(:98)：devId 入参与 `dev_ids[mpiRank]` 交叉校验，不一致 fail-fast（Q7）；`payload.rankId` = 真 rankId（修复 AICPU/device 侧身份）；③ estimate：`-np 1` 下 mpiRank=0 → 第 0 行路径验证（MPI_Comm_size 劫持与 RankEidMap 无需改动）；④ **直跑边界（§5.6，边界①修复）**：无 MPI env 时 hlt 分支——estimate 模式按 mpiRank=0 + WARN，normal 模式报错提示经 mpirun 启动 |
| 单测 | UT-S6-01~10（§12.6）：GetRankIdByMPI 三模式矩阵、交叉验证负例、aclrtSetDevice fail-fast（核心验收 ★UT-S6-01/06）、**estimate 直跑无 MPI env 分支（UT-S6-10）** |
| 集成验证 | mpirun 跑 hlt（`gstool ccl_hlt_test.so new_hlt_test_main,...`）：恒等文件结果==default；乱序文件 CheckRankGraphAddrs 通过、Communicator 表 rank_id=真值、AICPU payload rankId=真值；estimate+hlt `-np 1` 跑通；负例：残留 hltRankInfo 跑 hccl_test 时交叉验证报错 |
| 门禁 | hlt 全链路（含 estimate）打通；default/pytorch 回归不受影响 |

### S7 F3 pytorch 运行侧归一（1 天）

| 项 | 内容 |
|----|------|
| 目的 | 消除双轨：pytorch 分支改用 RankEntry 查询 |
| 前置 | S1 |
| 改动 | `GetRankIdByMPI` pytorch 分支(:1419-1457)：`rankId = 入参logicDev + servers[idx].rankOffset`(:1454) → `ranks[] 中查 (serverKey==servers[idx].serverKey && logicDevId==入参) 的 rankId`；查不到时报错文案与现状对齐 |
| 单测 | UT-S7-01~04（§12.7）：pytorch 分支新旧等价矩阵、越界文案一致、hostfile 序索引 |
| 集成验证 | pytorch_guide 118/128 全流程，对照 S0 基线逐位一致 |
| 门禁 | 行为零变化 |

### S8 文档收尾 + 一致性自检 + 全量回归（1~2 天）

| 项 | 内容 |
|----|------|
| 前置 | S1~S7 全部完成 |
| 动作 | ① mock-comm 内置一致性断言（§10 测试9：ranktable 回读 vs ranks[] 完全一致）；② README 更新（hostfile 用法、`HLT_RANK_INFO` 约定、`HCCL_VM_SERVER_INDEX`=叶子序号说明、"跑 hccl_test 前勿残留 hltRankInfo"告警）；③ pytorch_guide.md / docs/faq 增补；④ `asset/hccl_config.sh` 注释与附录B 复核；⑤ §10 验证计划 1~9 全量执行；⑥ `pre-commit_check.sh` 通过 |
| 门禁 | 全量回归绿 + 兼容性矩阵（§9）逐行核销 |

---

### 工作量与里程碑汇总

| 阶段 | 内容 | 预估 | 里程碑 |
|------|------|------|--------|
| S0 | 基线 | 0.5d | M0：基线归档 |
| S1+S2 | 基础设施（纯重构） | 3~5d | M1：RankEntry/策略骨架就绪，回归零变化 |
| S3+S4 | F1 hostfile | 5d | M2：hostfile 顺序端到端 |
| S5+S6 | F2 hltRankInfo | 4~6d | M3：hlt 全链路（含 estimate） |
| S7 | F3 pytorch 归一 | 1d | M4：双轨消除 |
| S8 | 收尾 | 1~2d | M5：全量回归 + 文档定稿 |

合计约 15~20 人天。每个里程碑独立可交付、可回退（按 Step 粒度提交）。

---

## 12. UT 用例设计

### 12.0 基础设施约定与新增文件规划

复用仓库现有四类 UT 设施（`test/run_ut.sh` 统一驱动，gtest，`TEST_F(Fixture, 函数_场景)` 命名）：

| 层 | 位置 | 机制 | 覆盖对象 |
|----|------|------|---------|
| 纯函数解析层（无 DB） | `test/utils/`（新增 2 文件） | 直接调用 + 参数化负例 | ParseHostfile、hltRankInfo 解析器、模式判定 helper |
| golden 比对层 | `test/topo/`（扩展 topo_cases.json + golden） | `InitClusterTopo + InitCommunicationDomain` 生成产物与 golden 语义比对；`TOPO_UT_UPDATE_GOLDEN=1` 全量刷新 | 集群脚本产物（servers_info.json）、ranktable.json 生成 |
| DB 集成层（sqlite） | `test/runtime_state/sqlite/`（新建目录，参照 `cmd/subcmd/sqlite` 模式）、`test/cmd/subcmd/sqlite/`（新增 mock_comm 测试） | 每用例独立 sqlite DB + env fixture | RankEntry 构建、GetRankIdByMPI/GetServerKeyByRankId、mock-comm V/W 校验端到端 |
| 桩行为层 | `test/proxy/`（新增 1 文件） | level2 桩 fixture（参照 aclrt_stub_test.cc） | aclrtSetDevice 三模式 + fail-fast |

**新增文件清单**：

```
test/utils/hostfile_parse_test.cc            # S4: ParseHostfile
test/utils/hlt_rank_info_test.cc             # S5: hltRankInfo 解析 + 模式判定
test/runtime_state/sqlite/rank_mapping_test.cc(+CMakeLists)  # S1/S6/S7: RankEntry/GetRankIdByMPI/GetServerKeyByRankId
test/cmd/subcmd/sqlite/subcmd_mock_comm_test.cc              # S4/S5: V/W 校验端到端
test/proxy/aclrt_set_device_rank_test.cc                     # S6: aclrtSetDevice hlt/fail-fast
test/topo/topo_cases.json                    # 扩展: mock_comm_cases 条目增可选字段
                                             #   "hostfile": <内容或文件>, "hlt_rank_info": <内容或文件>
test/topo/golden/ranktable/                  # 新增 hostfile/hlt 系列 golden
asset/cluster_model/topo_meta/               # 新增缩减场景A拓扑 yaml(2 superpod×2 server×2卡 交叉序)
```

**公共 fixture**：
- `EnvGuard`：RAII setenv/unsetenv（`OMPI_COMM_WORLD_RANK`/`PMI_RANK`/`HCCL_VM_ENABLE_PYTORCH`/
  `HCCL_VM_SERVER_INDEX`/`HLT_RANK_INFO`），用例间零残留；
- `TempCwdGuard`：临时目录写入 `./hltRankInfo`/hostfile 并 chdir（覆盖 cwd 发现规则），析构还原；
- 断言产物统一走 JSON 语义比对（沿用 topo_golden_test 的比对器）。

**标签体系**（与 §10.0 验收场景挂钩，门禁必跑集见 §12.8）：
- **[A]** rankid 乱序核心需求（场景A）；**[B]** hltRankInfo 核心需求（场景B）；
  **[C]** 组合（场景C）；**[R]** 零变化回归（对照 S0 基线/现有 golden）。

### 12.1 S1 基础数据模型（rank_mapping_test.cc + golden）

| ID | 用例 | 输入/前置 | 断言 | 标签 |
|----|------|----------|------|------|
| UT-S1-01 | ParseRankTable_ShuffledRankId | rank_list 条目乱序、rank_id=[3,1,0,2]（含 net_instance_id/device_id） | ranks[] 按显式 rank_id 建映射：rankId→(serverKey,logicDevId,phyDevId) 全部正确，与条目顺序无关 | [A][B] |
| UT-S1-02 | ParseRankTable_LegacyNoRankId | 无 rank_id 字段的旧 ranktable | WARN + 回退遍历序构建，不崩溃 | [R] |
| UT-S1-03 | BuildCommConfig_DefaultOrderEquivalence | 拓扑矩阵：等卡(128)、非等卡(12_1_2/12_2_1)、POD(dpod64_11_64) | ranks[] 与旧 rankOffset 语义逐位等价（rankId=mpiRank=序数、logicDevId=rankId%D、serverKey 一致） | [R] |
| UT-S1-04 | GetServerKeyByRankId_PerRank | 同 S1-03 矩阵 | 新 per-rank 查询与旧连续块查询逐 rank 一致；越界 rankId 报错 | [R] |
| UT-S1-05 | ParseRanktable_HostSide_Shuffled | mock-comm ranktable 模式 + rank_id 乱序文件 | topoMeta 与 ranks[] 正确（修复"丢弃显式 rank_id"缺陷） | [A] |
| UT-S1-06 | Golden_ZeroDiff | 现有全部 mock_comm_cases（33 例）重跑 | ranktable golden 逐位一致，**不刷新 golden** | [R] |
| UT-S1-07 | Proxy_RebuildFromRanktable_YamlMode | yaml 模式 mock-comm（含 hostfile 乱序）后，**新进程**清缓存执行 LoadCommConfigData | TopoMetaConfig.file_name=="ranktable"；servers[] 叶子序==ranktable 首现序（==hostfile 行序）；ranks[] 按显式 rank_id——**不得**回到 yaml map 序（缺口1防回归锚点） | [A][B]★ |
| UT-S1-08 | MockComm_RanktableMode_V7 | 用户自带乱序 ranktable（合法排列）/ 非法排列（重复/越界/缺失） | 合法乱序正常建映射；非法排列 V7 报错（边界③） | [A] |

### 12.2 S2 生成侧策略化（golden + 策略函数单测）

| ID | 用例 | 输入/前置 | 断言 | 标签 |
|----|------|----------|------|------|
| UT-S2-01 | Strategy_Modulo_Matrix | (rank, D) 矩阵，含非等卡文档场景（rack0=1卡, rack1=2卡） | SequentialModulo 输出 == 旧公式 `rankId % D` 逐点一致 | [R] |
| UT-S2-02 | Strategy_LocalOrder_Matrix | 同矩阵 | LocalOrder 输出 == deviceIdx；与 modulo 仅在非等卡拓扑产生差异（差异点显式断言） | [R] |
| UT-S2-03 | Golden_PytorchMode | `HCCL_VM_ENABLE_PYTORCH=1` + 非等卡 topo_meta | ranktable 与现状 pytorchMode golden 一致 | [R] |
| UT-S2-04 | LeafOrderParam_Default | 有序叶子列表参数传 map 序 | 输出与改造前无参版本逐位一致（接口重构无损） | [R] |

### 12.3 S3 pod 级 host IP（golden cluster + 解析/建库单测）

| ID | 用例 | 输入/前置 | 断言 | 标签 |
|----|------|----------|------|------|
| UT-S3-01 | Golden_ClusterPodHostList | 重新生成 `1dpod64`/`pod_clos` 集群 | servers_info.json 新增顶层 `pod_host_list`（addr 为 `AA.BB.255.0` 段 EID）；**server_ip_list 与旧 golden 逐位一致** | [R] |
| UT-S3-02 | Golden_ServerForm_NoPodList | 纯 server 形态集群 | 无 pod_host_list（或空），其余 golden 零差异 | [R] |
| UT-S3-03 | ParseServersInfo_PodHostList | 含 pod_host_list 的 JSON | `Server.podHostEid` 正确；多 POD 互不串扰 | — |
| UT-S3-04 | ParseServersInfo_LegacyCompat | 旧 servers_info.json（无该键） | podHostEid 为空 + WARN，不报错 | [R] |
| UT-S3-05 | InitServer_PodLevelHostRow | POD 形态集群建库 | Host 表：8 行 board 级(level=0) + 1 行 pod 级(level=1，**server_id=0 哨兵，pod_id/srv_id 正确**，ip=AA.BB.255.0) | [A] |
| UT-S3-06 | GetHostByIp_Branches | 四类输入 | server级IP→(level0,单叶子)；pod级IP→(level1,board 升序全集)；POD形态board级IP→可识别（供报错）；未知IP→未命中 | [A] |
| UT-S3-07 | BoardNum_Overflow | 构造 board_num=255 配置 | 生成脚本报错（CC 段与 255 保留段冲突） | — |
| UT-S3-08 | HostQuery_PodRowImmunity | POD 形态建库后（存在 level=1 行） | `InsertRunner(board0 serverKey)` 的 `GetOneByPred<Host>(Eq(server_id))` **唯一命中** level=0 行（哨兵 server_id=0 不被命中，R3 防回归）；`GetHostSize()` == 叶子行数（不含 pod 行） | [R] |

### 12.4 S4 hostfile（hostfile_parse_test.cc + subcmd_mock_comm_test.cc + golden）

| ID | 用例 | 输入/前置 | 断言 | 标签 |
|----|------|----------|------|------|
| UT-S4-01 | ParseHostfile_Normal | 多行 `ip:num` | 有序 (ip,num) 列表，行序保持 | — |
| UT-S4-02 | ParseHostfile_CommentsBlank | `#` 注释、空行、行尾空格、CRLF | 正确跳过/容错 | — |
| UT-S4-03 | ParseHostfile_Malformed | 参数化：无冒号/多冒号/num非数字/num=0/负数/ip为空/垃圾字符 | 报错且带行号 | — |
| UT-S4-04 | ParseHostfile_FileNotExist | 不存在路径 | 报错 | — |
| UT-S4-05 | MockComm_V1_IpUnknown | ip 不在 Host 表 | 报错（文案含 ip） | — |
| UT-S4-06 | MockComm_V2_IpNotInDomain | ip 在集群但 yaml 未声明 | 报错（"校验 ip 与 superpod/server 匹配"需求点） | [A] |
| UT-S4-07 | MockComm_V3_DupIp | 同 ip 两行 | 报错 | — |
| UT-S4-08 | MockComm_V4_NumMismatch | server 行 num≠yaml 卡数；pod 行 num≠POD 总卡数 | 两分支均报错，**文案含裁剪指引**（§4.3，边界②） | — |
| UT-S4-09 | MockComm_V5_SetMismatch | yaml 叶子缺席 / hostfile 多出叶子 | 两分支均报错，**文案含裁剪指引**（部分参与须先裁剪 yaml，与真机 `-n`<slots 差异） | — |
| UT-S4-10 | MockComm_V6_TotalMismatch | Σnum ≠ meta.rankNum | 报错 | — |
| UT-S4-11 | MockComm_PodBoardLevelIp | POD 形态行使用 board 级 IP | 报错（§4.2 行粒度统一规则） | [A] |
| UT-S4-12 | MockComm_PodExpand | pod 行 `ip:64`（1dpod64 集群） | 按 board 升序展开 8 叶子，rank 块连续 | [A] |
| UT-S4-13 | MockComm_OldClusterNoPodIp | 旧集群模型 + pod 行 | 报错"请重新生成集群拓扑" | — |
| UT-S4-14 | Golden_HostfileShuffled | **缩减场景A**：2 superpod×2 server×2卡，行序交叉 `sp0/s0→sp1/s0→sp0/s1→sp1/s1` | ranktable rank_id 按行序分块；断言 superpod0 rankid 集合不连续、superpod1 连续 | [A] |
| UT-S4-15 | Golden_HostfileFull | **全量场景A**（§1.3 示例：server1/server2/pod1/pod2） | 块序 0-7/8-15/16-79/80-143；net_instance/device 配对正确。注：若集群模型不支持 server/POD 形态混布，拆为"纯 server 乱序"+"纯 POD 乱序"两组等价覆盖 | [A]★ |
| UT-S4-16 | NoHostfile_ZeroDiff | 现有全部 mock_comm_cases | golden 零差异 | [R] |

### 12.5 S5 hltRankInfo 生成侧（hlt_rank_info_test.cc + subcmd_mock_comm_test.cc + golden）

| ID | 用例 | 输入/前置 | 断言 | 标签 |
|----|------|----------|------|------|
| UT-S5-01 | Parse_Normal | 首行 16 + 16 行 `devId,rankId` | rankSize=16，(devId,rankId) 序列逐行正确 | [B] |
| UT-S5-02 | Parse_BlankLines | 含空行/末尾空行 | 跳过（与 hlt gethltRankInfo 行为逐语义一致） | [B] |
| UT-S5-03 | Parse_BadFirstLine | 首行非数字/空/stoi 越界 | 报错（对齐 hlt invalid_argument/out_of_range 语义） | — |
| UT-S5-04 | Parse_BadEntry | 参数化：无逗号/devId或rankId非数字/负数 | 报错并带行内容 | — |
| UT-S5-05 | Parse_CountMismatch | 行数 ≠ 首行 rankSize | W1 报错 | — |
| UT-S5-06 | Mode_PytorchExclusive | `HCCL_VM_ENABLE_PYTORCH=1` + hltRankInfo 可发现 | 互斥报错 | — |
| UT-S5-07 | Mode_EnvPath | `HLT_RANK_INFO`=有效路径 / =不存在路径 | 前者→hlt 模式；后者→WARN 并继续下级判定（./hltRankInfo→default） | — |
| UT-S5-08 | Mode_CwdFile | TempCwdGuard 放置 `./hltRankInfo` | hlt 模式 | — |
| UT-S5-09 | Mode_Default | 无 env 无文件 | default 模式（取余） | [R] |
| UT-S5-10 | MockComm_W2_NotPermutation | rankId 重复 / 越界 | 两分支报错 | — |
| UT-S5-11 | MockComm_W3_DevIdOutOfRange | devId_i ≥ devNum(L(i))（含行段与叶子块错位构造） | 报错 | [B] |
| UT-S5-12 | MockComm_W4_DupDevInLeaf | 同叶子块两行相同 devId | 报错 | — |
| UT-S5-13 | Golden_HltIdentity | 恒等文件（第 i 行 `i% D,i`） | 生成 ranktable 与 default 模式**逐位一致** | [R] |
| UT-S5-14 | Golden_HltShuffled | **场景B输入**：16 rank，ran_ids 非恒等排列、dev_ids 非顺序 | rank_id=文件真值；rank_id↔(net_instance,device_id) 配对逐条遵从文件行；rank_list 按 rank_id 升序输出 | [B]★ |
| UT-S5-15 | Golden_HltWithHostfile | **场景C**：乱序 hostfile + 乱序 hltRankInfo（行段按 hostfile 块对齐） | 叶子序按 hostfile、rank_id 按文件；W3 按 hostfile 块划分校验 | [C]★ |
| UT-S5-16 | RankEidMap_TrueRankId | S5-14 之后查 RankEidMap 表 | rank_id=真值、EID 配对正确（estimate 对端解析的数据基础） | [B] |
| UT-S5-17 | PodFile_Convert_Positive | POD 形态：真机口径文件（64 行 devId 0..63）经换算脚本 → 叶子口径全局文件（8 块×8 行，devId%8） | 换算产物通过 W1~W4；合成 ranktable 的 rank_id↔(board,phyDev) 配对与真机语义一致（缺口2） | [B] |
| UT-S5-18 | PodFile_Raw_Negative | POD 形态：未换算的真机口径文件直接投喂 mock-comm | W3 报错且文案含"疑似 POD host 全局口径未换算"指引；换算脚本对 `devId/8≠块序` 的输入报错 | [B] |

### 12.6 S6 hltRankInfo 运行侧（rank_mapping_test.cc + aclrt_set_device_rank_test.cc）

| ID | 用例 | 输入/前置 | 断言 | 标签 |
|----|------|----------|------|------|
| UT-S6-01 | GetRankIdByMPI_HltMode | `OMPI_COMM_WORLD_RANK=i` + 乱序 hltRankInfo + ranktable 已加载 | 返回 `ran_ids[i]`（≠i 的用例点必测）；serverKey=L(i) | [B]★ |
| UT-S6-02 | GetRankIdByMPI_PMI | `PMI_RANK` 分支同上 | 同 S6-01（MPICH env 等价） | [B] |
| UT-S6-03 | GetRankIdByMPI_DefaultRegression | 无 hltRankInfo | 返回 MPI rank，与现状一致 | [R] |
| UT-S6-04 | GetRankIdByMPI_NoMpiFallback | 无 MPI env、单 server | serverId=1 回退不变 | [R] |
| UT-S6-05 | CrossValidate_TamperedFile | mock-comm 后篡改文件（改 rankId 集合） | 运行侧交叉验证报错（文件 vs ranktable 映射不吻合） | [B] |
| UT-S6-06 | SetDevice_HltMode_Match | env rank=i，`aclrtSetDevice(dev_ids[i])` | deviceKey=预期卡；`CreateAicpuDeviceConfig` 入参 rankId=真值（挂桩捕获） | [B]★ |
| UT-S6-07 | SetDevice_HltMode_DevMismatch | `aclrtSetDevice(非文件devId)` | 返回 `ACL_ERROR_INVALID_PARAM`，文案含两值（Q7 fail-fast） | [B] |
| UT-S6-08 | SetDevice_DefaultRegression | default 模式全链路 | Device 查询/Context/Stream 创建与现状逐位一致 | [R] |
| UT-S6-09 | Estimate_Hlt | estimate 模式 + hltRankInfo | mpiRank=0→第 0 行解析；`MPI_Comm_size` 劫持返回 ranktable rank_count；RankEidMap 对端解析用真值 | [B] |
| UT-S6-10 | Hlt_NoMpiEnv_Branches | hlt 模式 + 无 OMPI/PMI env：①estimate 直跑 ②normal 直跑 | ①按 mpiRank=0 解析 + WARN；②报错"请经 mpirun 启动"（§5.6 直跑边界，边界①） | [B] |

### 12.7 S7 pytorch 归一（rank_mapping_test.cc）

| ID | 用例 | 输入/前置 | 断言 | 标签 |
|----|------|----------|------|------|
| UT-S7-01 | PytorchBranch_Equivalence | (等卡/非等卡) × server_index × logicDev 全矩阵 | 新 RankEntry 查询结果 == 旧 rankOffset 加法结果 | [R] |
| UT-S7-02 | PytorchBranch_IndexOutOfRange | `HCCL_VM_SERVER_INDEX` ≥ servers.size() | 报错文案与现状一致 | [R] |
| UT-S7-03 | PytorchBranch_LocalDevOutOfRange | 入参 logicDev ≥ devNum | 报错文案与现状一致 | [R] |
| UT-S7-04 | Pytorch_HostfileOrder | hostfile 存在 + SERVER_INDEX=i | 索引 hostfile 行序叶子（"server 序号=叶子序号"新语义） | [A] |

### 12.8 标签-步骤门禁映射与核心验收锚点

| 步骤 | 门禁必跑 UT 集 |
|------|---------------|
| S1 | UT-S1-* 全部 + UT-S1-06 golden 零差异 |
| S2 | UT-S2-* 全部 + S1 [R] 子集复跑 |
| S3 | UT-S3-* 全部（golden 刷新仅限新增 pod_host_list 字段，server_ip_list 必须零差异） |
| S4 | UT-S4-* 全部 + S1~S3 [R] 子集复跑 |
| S5 | UT-S5-* 全部 |
| S6 | UT-S6-* 全部 + [A][B] 缩减场景复跑 |
| S7 | UT-S7-* 全部 + pytorch golden 复跑 |
| S8 | 全量 UT + §10.0 集成场景 A/B/C |

**两个最初需求的 UT 核心锚点（★，任何改动后必跑）**：
- 需求① rankid 乱序（hostfile）：**UT-S4-15**（生成侧块序）+ **UT-S1-07**（运行侧 proxy
  经 ranktable 重建、不回退 map 序——缺口1防回归）+ 集成场景 A；
- 需求② hltRankInfo：**UT-S5-14**（ranktable 遵从文件）+ **UT-S6-01/06**（运行侧真 rankId）+
  **UT-S6-07**（fail-fast）+ **UT-S5-17/18**（POD 口径换算——缺口2防回归）+ 集成场景 B；
- 两需求叠加完整形态：**UT-S5-15** + **UT-S1-07** + 集成场景 C。

---

## 附录A：关键代码索引与评审决策记录

### 工具侧（本仓库，行号以 main 分支为准）

| 位置 | 内容 |
|------|------|
| `src/runtime_state/db_sim_runner_common.cc:214-256` | BuildCommConfigFromTopoMeta（rankOffset 连续块 :227/:244/:246，A1） |
| `src/runtime_state/db_sim_runner_common.cc:145-210` | ParseTopoMetaFromRankTableFile（丢弃显式 rank_id） |
| `src/runtime_state/db_sim_runner_common.cc:1417-1480` | GetRankIdByMPI（pytorch 分支 :1419-1457，rankId+=rankOffset :1454；MPI env :1459-1478，A2） |
| `src/runtime_state/db_sim_runner_common.cc:1482/1502` | ParseCommConfigData / RefreshTopoMetaConfig |
| `src/runtime_state/db_sim_runner_common.cc:1559-1573` | GetServerKeyByRankId（连续块查询） |
| `src/runtime_state/db_sim_runner_common.cc:1597-1622` | GetCurServerId |
| `src/topo/topo_ascend_cluster_parser.cc:597-639` | InitCommunicationDomain（UpdateDeviceLogicId :611: logic_id=deviceIdx） |
| `src/topo/topo_ascend_cluster_parser.cc:641-685` | InitDynamicModelData（used_dev_num 注释 :647-649） |
| `src/topo/topo_ascend_cluster_parser.cc:1103-1215` | CreateRankTableFile（:1135-1136 pytorchMode；:1139 rank_id 分配顺序注释；:1181 logicDevId 公式，A3） |
| `src/topo/topo_ascend_cluster_parser.cc:431-495` | RecordRankEidMapFromRankTableFile（显式 rank_id→EID） |
| `src/topo/topo_ascend_cluster_parser.cc:1720-1762` | InitServer（Server 行 + Host 行 :1753-1760，ip=eidToIP(board.hostEid)） |
| `src/topo/topo_ascend_cluster_parser.cc:1841-1965` | ParseRanktable（丢弃显式 rank_id） |
| `src/proxy/level2/aclrt_device_stub.cc:98-215` | aclrtSetDevice（:110 GetRankIdByMPI；:125-133 Device 查询；:145/:153-166 AICPU payload.rankId） |
| `src/proxy/level2/aclrt_device_stub.cc:391-428` | aclrtGetDeviceCount（per-leaf used_dev_num） |
| `src/proxy/level0/hccl_comm_stub.cc:116/138` | QueryCommunicator / BuildWorldMember（HcclGetRankId 真值） |
| `src/proxy/level0/hccl_comm_stub.cc:799/926` | HcclCommInitClusterInfoConfig / HcclCommInitRootInfo 桩 |
| `src/proxy/level0/mpi_stub.cc:99` | MPI_Comm_size 劫持（estimate） |
| `include/runtime_state/db_sim_runner_common.h:49-63` | CommConfigServer / CommConfigData（rankOffset :55） |
| `include/runtime_state/sim_models.h:31/39/47/79` | TopoMetaConfig / RankEidMap / Server / Host |
| `src/utils/sim_common_api.cc:266` | ParseTopoMetaYaml（含 strict 参数） |
| `src/cmd/subcmd/subcmd_mock_comm.cc:23/:97` | ResolveTotalRankNum / RoundSlotArm |
| `asset/generate_server_topo.sh:2214-2216` | host IP/EID 分配（POD 形态每 board 一个） |

### 用例侧（外部工作区，路径相对 `/home/teamserver/workspace/`）

| 位置 | 内容 |
|------|------|
| `Ascend/cann/tools/hccl_test/common/src/hccl_test_common.cc:717-757` | get_mpi_proc（:735 rank_id=proc_rank；:738-751 HCCL_TEST_USE_DEVS；:753 取余；:884 aclrtSetDevice） |
| `cann-hccl/hlt/hccl/ccl_hlt/hlt_hccl_base_comm.cc:1921-2020` | mpiGetRankInfo（:1939-1969 local_rank 哈希；:1988-1990 devId/rankId 取自文件；:2002-2016 mpiRankmap） |
| `cann-hccl/hlt/hccl/ccl_hlt/hlt_procs_test_main.cpp:412-462` | gethltRankInfo（文件格式权威解析） |
| `cann-hccl/hlt/hccl/ccl_hlt/hlt_procs_test_main.cpp:298-316` | HLT_RANK_INFO 环境变量（仅 TORINO） |
| `cann-hccl/hlt/hccl/ccl_hlt/hlt_test_main.cc:623-660` | new_hlt_test_main（./hltRankInfo 硬编码 :638/:679） |
| `cann-hccl/hlt/hccl/ccl_hlt/hlt_hccl_mpi_op_base_test.cc:107-186` | mpi_get_para（:160-175 公式档；:177 rank_id=proc_rank；SERVER_MAX_DEV_NUM=16 见 .h:19） |
| `cann-hccl/hlt/hccl/ccl_hlt/hlt_hccl_cloud_cfg_json.cc:743-860` | get_cloud_hcomInfo（serverId 序连续分配 rankId） |
| `cann-hccl/hlt/hccl/ccl_hlt/hlt_hccl_cloud_config.h:84-91/:145` | RankInfo_t / SUPPORT_RANK_IN_SERVER_COUNT_MAX=8 |
| `cann-hccl/hlt/hccl/ccl_hlt/hlt_hccl_op_base_test.cc:2405-2501` | 非 MPI fork 路径 |
| `cann-hccl/qqtest/utils/hccl_utils/mpi_gstool_utils/mpi_gstool_utils.py:1700-1713` | generate_hostfile（ip:rank_num，host 顺序） |
| `cann-hccl/qqtest/utils/hccl_utils/mpi_gstool_utils/mpi_gstool_utils.py:1746-1795` | generate_hlt_rank_info（真机分 host 生成，rank_id 跨 host 累加） |
| `cann-hccl/qqtest/utils/hccl_utils/mpi_gstool_utils/mpi_gstool_utils.py:1176-1183` | mpirun -f hostfile -n rank_size 命令生成 |

### 官方文档（外部工作区）

| 位置 | 内容 |
|------|------|
| `cann-hccl/hlt/hccl/platform_test/build_src/hccl/docs/zh/user_guide/cluster_info_config/rank_table_config_a5.md:67/:69` | peer_count [1,65]、local_id [0,64]（A5 单 host 最多 64 卡） |
| `cann-hccl/hlt/hccl/platform_test/build_src/hccl/docs/zh/user_guide/cluster_info_config/rank_table_config_a3.md:10-52/:90` | host_ip 每 AI Server 一个；rank_id 不同 server 间不支持交叉配置 |
| 本仓库 `docs/ranktable_rankid_device_conflict_analysis.md` | hcclRankid vs mpiRankid；CheckRankGraphAddrs 一致性要求 |
| 本仓库 `docs/pytorch_guide.md` | HCCL_VM_ENABLE_PYTORCH / HCCL_VM_SERVER_INDEX 使用方式 |

### 评审决策记录

| 决策点 | 结论 |
|--------|------|
| 总体方案 | 方案A：显式 per-rank 映射（RankEntry），一次到位 |
| 映射载体 | 复用 ranktable.json + hltRankInfo + Device/Host 表，不新增持久载体 |
| 策略选择方式 | mock-comm 显式参数（--hostfile）+ 文件存在性判定（hltRankInfo） |
| Q1 rankNum 与 yaml 不一致 | 严格相等，否则报错 |
| hostfile 职责边界（评审澄清） | hostfile 只有 `ip:num`（POD 形态为 pod host ip），**仅决定 rankid↔server 对应关系**；num 无更细粒度配置，细粒度设备分配由通信域 yaml 决定（见 §4.1.1） |
| 两层映射模型（评审澄清） | P2 分解为：层1 rankid↔logicId——**hltRankInfo 存在时优先遵从文件，不存在时按当前取余方式**；层2 logicId↔phyDevId——**始终从通信域 yaml 的 ranks（选定 device phy id 列表）顺序获取**，与模式无关（见 §1.2） |
| 环境变量兼容范围（评审澄清） | 业务侧环境变量（HCCL_TEST_USE_DEVS / HCCL_USE_DEVS / ASCEND_RT_VISIBLE_DEVICES / HCCL_LOGIC_SUPERPOD_ID）**全部暂缓不适配**（工具零消费点、不影响现功能）；本期专注 hostfile / hltRankInfo / 通信域 yaml 三输入，稳定后再议；HLT_RANK_INFO 除外（F2 文件发现机制，范围内） |
| pod 级 host IP 实现路径（评审澄清） | hostfile POD 形态行给的是 **pod 层级 host IP**，需在现有集群基础上新增：`generate_cluster_topo.sh` Step E 输出 servers_info.json 顶层 `pod_host_list`（IP=`AA.BB.255.0` 保留段）→ IR `Server.podHostEid` → `InitServer` 插 level=1 Host 行；rootinfo/topo.json 等业务原生文件与 generate_server_topo.sh **零改动**（详见 §4.2） |
| Q2 POD 形态 hostfile 行粒度 | 与真机一致：每 POD 一行（ip:64）；集群生成逻辑补充 pod 级 host IP |
| Q3 叶子集合覆盖 | hostfile 展开后与 yaml 完全一致 |
| Q4 pod 级 IP 存储载体 | 扩展现有 Host 表（level/scope 字段） |
| Q5 设备视野差异（8 vs 64） | 不纳入本期 |
| Q6 hltRankInfo 来源 | 用户提供；路径经 HLT_RANK_INFO 环境变量或 ./hltRankInfo；纯文件存在性判定，存在即 hlt 模式，不存在走取余 |
| Q7 devId 不一致 | 报错 fail-fast |
| Q8 estimate+hlt | 纳入本期 |
| 第3轮范围 | pytorch 环境变量收编（行为不变）；HCCL_TEST_USE_DEVS 暂缓 |
| 文档位置 | 本仓库（CheckerL2_9742）docs/ 目录 |
| 完备性评审（第4轮修订） | 缺口1：**运行侧映射来源切换**——yaml 模式 TopoMetaConfig 改记 "ranktable"，proxy 进程恒经 ranktable（显式 rank_id）重建 servers[]/ranks[]，yaml 直解析仅存生成侧（§4.4.1，UT-S1-07 防回归）；缺口2：**POD 形态 hltRankInfo 口径**——真机 POD host 文件为 devId 0..63 全局口径，不可直接 cat，须按 board 切块换算 devId%8（§5.3），换算脚本升级为 POD 场景必备交付（S5）；边界①：estimate 直跑无 MPI env——estimate 按 rank0+WARN，normal 报错（§5.6）；边界②：V4/V5 报错文案附 yaml 裁剪指引（§4.3）；边界③：新增 V7——ranktable 模式 rank_id 排列校验（§4.3） |
| 风险清单评审（第5轮，R1~R7） | R1/R2=第4轮缺口1/2，已闭环（R2 换算脚本为必备而非可选）；**R3 采纳**：pod 级 Host 行改 `server_id=0 哨兵 + pod_id/srv_id 冗余字段`（InsertRunner 天然免疫），`GetHostSize` 加 level=0 过滤（§4.2，UT-S3-08）；**R4 采纳**：mock-comm 与业务进程启动期显式打印模式+文件绝对路径（§5.1）；**R5 采纳**：S3 门禁+发布说明注明 Host 表 Version bump 需重新 start；**R6 采纳（加严）**：S5/S6 合并为里程碑 M3 交付，拆分时 S5 必须带运行侧"hlt 未启用"占位报错——因中间态是**静默错 server**而非显式失败；**R7 采纳**：S0 增比对规范化规则（ranktable 全文比/DB 投影比/日志剥时间戳），pytorch 基线环境缺失记 SKIP 由 UT-S7-01 兜底 |

### 实施记录（2026-12-07，S0~S8 完成）

**交付物与验证结果**：

| 步骤 | 状态 | 验证 |
|------|------|------|
| S0 基线 | ✅ `archive/baseline_20261207/`（失败/通过清单+README） | test_topo_golden 基线 29 失败为**预存** golden 漂移（`level_list golden=2/actual=1` + golden 缺 `form_type` 字段）；test_cmd_base_utils 干净树同样 2 失败（`InitHvmEnvTest.FailsWhenCommPoolNameAlreadyExists`/`RunUserPluginTest.EmptyTag`，git stash 对照确认） |
| S1 基础模型 | ✅ RankEntry/ranks[]、ranktable 显式 rank_id、TopoMetaConfig 恒记 "ranktable"、V7 | golden 零变化（MockComm 0-15/17/18/22/26 全绿） |
| S2 策略化 | ✅ RankDevStrategy{SequentialModulo,LocalOrder}+ComputeLogicDevId+LeafOrder 参数化 | golden 零变化；AsymmetricRankMappingTest 双参数通过 |
| S3 pod级IP | ✅ pod_host_list（AA.BB.255.0）→Server.podHostEid→Host(level=1,server_id=0哨兵,pod_id/srv_id)→GetHostByIp；GetHostSize level=0 过滤 | BoardLevelStaticTopoAndRanktable 升级断言（128+16 行、哨兵、CC=255、16 POD 全覆盖）通过 |
| S4 hostfile | ✅ ParseHostfile + `mock-comm --hostfile` + V1~V6 + leafOrder 贯穿 InitHvmCommEnv→InitCommunicationDomain→CreateRankTableFile | HostfileLeafOrderTest.RankBlockFollowsLeafOrder（交错序→同超节点 rankid 不连续）/DefaultMapOrderUnchanged 通过 |
| S5 hlt生成侧 | ✅ DetectRankMapMode/ParseHltRankInfo（共享）、W1~W4、RankPlan 合成、convert_hlt_rank_info.py | HltRankPlanTest.SeqPlanOverridesModulo（**非等卡下文件口径≠取余口径判别**）/ShuffledRankIds（乱序+升序输出）通过；换算脚本正/负例验证 |
| S6 hlt运行侧 | ✅ GetRankIdByMPI hlt 分支（真 rankId+交叉验证+devId fail-fast+estimate 直跑边界） | RankMappingRuntimeTest.HltMode_RuntimeResolution/DevIdMismatch_FailFast/TamperedFileCrossValidation/NoMpiEnv_Branches 通过 |
| S7 pytorch归一 | ✅ ranks[] 查询替代 rankOffset 加法（持锁内联遍历防死锁，旧路径回退保留） | RankMappingRuntimeTest.PytorchBranch_Equivalence（非等卡 3+6 全矩阵）通过 |
| S8 收尾 | ✅ SelfCheckRankMapping（mock-comm 内置断言，hostfile/hlt 模式触发）；README §4.3.5、pytorch_guide、hccl_config.sh 更新 | 全量回归：失败集⊆基线（无新增失败） |

**与设计的实现偏差（均为收敛性调整）**：
1. **UT 落点**：§12.0 规划的新文件（test/utils/hostfile_parse_test.cc、test/runtime_state/sqlite/rank_mapping_test.cc 等）合并落入
   `test/topo/sqlite/topo_golden_test.cc`（Part 2b HostfileLeafOrderTest / Part 2c HltRankPlanTest /
   Part 2d RankMappingRuntimeTest），复用现成 InitClusterTopo/ResetSimulatorStorage/TopoUtEnv 设施，避免新建 CMake 目录；
   用例语义与 §12 编号对应关系见上表。
2. **aclrt_device_stub.cc 零改动**：devId 交叉校验与真 rankId 注入收敛在 `GetRankIdByMPI` 内
   （aclrtSetDevice 以入参 deviceId 调用它，天然完成 Q7 fail-fast 与 payload.rankId 修正），比原计划改两处更收敛。
3. **V7 双实现**：host 侧 `ParseRanktable` 硬报错（mock-comm ranktable 模式入口）；运行侧
   `BuildCommConfigFromTopoMeta` 排列入库失败时 ERROR+清空 ranks[] 回退 rankOffset 连续块（防御式，不阻断业务）。
4. **pytorch 分支防死锁**：该分支持有 `g_comm_config_mutex`，ranks[] 查询用内联遍历而非 `GetRankEntry`（后者会重复加锁）。
5. ConvertScript 落地为 `asset/convert_hlt_rank_info.py`（server 形态拼接 / POD 形态 `--pod` 换算，含跨 board 绑卡校验）。

---

## 附录B：相关环境变量说明

> 本附录与 `asset/hccl_config.sh` 中的注释同步维护（脚本中为可启用的注释模板）。
> **定位：背景参考资料**——除 B.2.5 `HLT_RANK_INFO`（F2 文件发现规则，本期范围内）与
> B.3 工具自有变量外，其余环境变量的适配均暂缓至后期（见 §7 范围原则）。

### B.1 业务侧/库层环境变量总览

| 变量 | 层级 | 消费者 | 决定什么 | ranktable 模式下 | HCCL-VM 仿真行为 |
|------|------|--------|---------|-----------------|------------------|
| `ASCEND_RT_VISIBLE_DEVICES` | CANN runtime/驱动 | runtime、`aclrtGetDeviceCount` | 进程可见设备集合与重编号（userId） | 仍生效（与 ranktable 无关） | **不消费**；可见卡由通信域 yaml 决定，logic_id=yaml ranks 下标（等价掩码重编号语义） |
| `HCCL_TEST_USE_DEVS` | 测试工具约定 | hccl_test、hlt 部分用例、platform_test 公共库 | rank→卡 的选取列表（取模选卡） | 仍生效（工具层） | **暂不支持**（F4 暂缓，策略位已预留） |
| `HCCL_USE_DEVS` | 测试工具约定（hlt 变体） | hlt `mpi_get_para` 路径 | 同上（仅该路径识别此名） | 仍生效（工具层） | **暂不支持**（随 F4） |
| `HCCL_LOGIC_SUPERPOD_ID` | HCCL 库（官方） | hcomm externalinput/topo | 逻辑超节点归属 → serverId 分组与链路选择 | **被忽略**（ranktable 优先） | **不消费**；超节点归属由集群模型/yaml 显式建库 |
| `HLT_RANK_INFO` | hlt 用例 + 本工具（F2，规划中） | hlt TORINO procs 路径；本工具模式判定 | hltRankInfo 全局文件路径 | — | **F2 特性发现规则之一**（见 §5.1） |

层级链（真机视角）：

```
物理卡 phyId
   │  ASCEND_RT_VISIBLE_DEVICES（runtime层: 掩码+重编号 → userId 0..k-1）
   ▼
进程可见卡 userId
   │  HCCL_TEST_USE_DEVS / HCCL_USE_DEVS（测试层: rank % 列表长 选卡; 不设则 rank % 可见卡数）
   ▼
业务选定的卡 → aclrtSetDevice
   │  HCCL_LOGIC_SUPERPOD_ID（HCCL库层: rootinfo模式下声明逻辑超节点归属,
   ▼                          决定 serverId 分组与 超节点内/间 链路选择）
通信域组网与选路
```

### B.2 各变量详述

#### B.2.1 ASCEND_RT_VISIBLE_DEVICES（CANN 运行时层：设备可见性掩码）

- 等价 CUDA_VISIBLE_DEVICES，非 HCCL 专属，由 CANN runtime/驱动消费。
- 语义（hcomm `hal.h:118-121` 注释）：配置后可见设备数 = 列表长度，未配置 = 驱动真实设备数；
  该数即业务 **userId 取值上界**；可见设备按列表重编号 0..k-1，runtime 提供
  `hal_get_phyid_from_userdevid` / `hal_get_logicid_from_userdevid` 换算。
- 影响 `aclrtGetDeviceCount` 返回值；A3 借轨特性要求互为主备的两个 Die 均在可见范围内
  （rank_table_config_a3.md backup_device_ip 说明）。
- 真机用法：qqtest 在每 host 的 run.sh 中按 server 导出（hccltest_utils.py:393-399、
  mpi_gstool_utils.py:1817，值来自 comm_configure）；pytorch 多机脚本同
  （hccl_pytorch_test_mul_server_host.sh:33）。

#### B.2.2 HCCL_TEST_USE_DEVS（测试工具层：选卡约定）

- **非 HCCL 库官方变量**（hccl_env 文档目录无此项，库不消费），是测试工具约定。
- 格式：逗号分隔设备号列表（进程可见编号口径，即 B.2.1 掩码后的 userId）。
- hccl_test 消费逻辑（hccl_test_common.cc:738-751 `get_mpi_proc`）：排序后
  `local_rank = proc_rank % size; dev_id = dev_ids[local_rank]`；未设置时回退
  `dev_id = proc_rank % npus`（:753）。platform_test 公共库 `get_dev_id`
  （hccl_helpers.cc:23-38）同款逻辑。
- 多机脚本需 `mpirun -x HCCL_TEST_USE_DEVS` 转发（run_mpi.sh 模式）。
- 隐含约束：列表长度 == 每 host 进程数（hostfile slots），否则 `proc_rank % size`
  跨 server 错位。
- 仿真现状：F4 暂缓；未来实现为 RankPlanGenerator 的 `use_devs` 策略
  （`logicDevId = sorted_devs[rank % size]`，mock-comm 时读取并校验，见 §7）。

#### B.2.3 HCCL_USE_DEVS（hlt 专用变体，注意无 TEST 前缀）

- 语义与 HCCL_TEST_USE_DEVS 相同，但**仅 hlt 的 `mpi_get_para` 路径识别此名**：
  `getHltDavicAviDevs`（hlt_hccl_mpi_op_base_test.cc:38-40）读 `getenv("HCCL_USE_DEVS")`，
  命中则 `dev_id = dev_ids[local_rank]`，未命中走公式档（`proc_rank%16` / `(proc_rank+4)%16` 等）。
- hlt 其余用例（hlt_hccl_opbase_thread_test.cc:224、
  hlt_hccl_opbase_oneserver_multi_thread_test.cc 多处、hlt_hccl_op_base_test.cc:34134）
  识别的是 `HCCL_TEST_USE_DEVS`。
- **两个名字在 hlt 中并存**，配置时须按具体用例路径确认，必要时两者同时导出。

#### B.2.4 HCCL_LOGIC_SUPERPOD_ID（HCCL 库层：逻辑超节点身份）

- 官方变量（hccl_env/HCCL_LOGIC_SUPERPOD_ID.md）：A3 / Ascend 950PR&DT 超节点组网、
  **不使用 ranktable（rootinfo 模式）**时，指定当前进程所属逻辑超节点 ID，
  实现"一个物理超节点划分为多个逻辑超节点"。string ≤128 字节，默认空；
  未配置时取驱动物理 Super Pod ID（`npu-smi info -t spod-info`）。
- hcomm 消费链：`ParseLogicSuperPodId`（externalinput.cc:1987-2007）→
  `TopoInfoDetect::GetSuperPodInfo`（topoinfo_detect.cc:1260-1270，优先逻辑 ID）→
  `ConstructRankTableServerId`（topoinfo_exchange_agent.cc:604-612，
  `serverId = hostIP + "_" + 逻辑ID`）→ transport_manager.cc:1307 链路选择。
  同逻辑超节点 → 超节点内链路（UB/HCCS）；不同 → 跨超节点 vnic/RDMA。
- 约束：使用 ranktable 时被忽略（以文件内 super_pod_list 优先）；不支持把不同
  物理超节点的 rank 合入同一逻辑超节点。配错典型故障：EI0006 链路超时、
  EI0014 superDeviceId 重复（见官方故障诊断文档）。
- 真机用法：qqtest run.sh 按 host 导出（hccltest_utils.py:393-394），
  值 = topo_configure 第一维下标。
- 仿真现状：不消费——HCCL-VM 走 ranktable 路径，超节点归属由集群模型/通信域 yaml
  显式建库（sp/srv/board），无需环境变量声明。

#### B.2.5 HLT_RANK_INFO（hlt 用例 + 本工具 F2 发现规则，规划中）

- hlt 现状：仅 TORINO 编译的 procs 路径消费（hlt_procs_test_main.cpp:298-316）；
  MPI 主入口硬编码 `./hltRankInfo`（hlt_test_main.cc:638/679）。
- 本工具 F2 设计：文件发现规则 `$HLT_RANK_INFO` → `./hltRankInfo` → 默认取余（§5.1）；
  推荐 export 绝对路径，保证 mock-comm 与业务进程解析到同一文件。
- **该支持尚未实现**（见 §11 实施顺序），实现前配置此变量对本工具无效果。

### B.3 本工具自有环境变量（与 rank 映射相关，均已存在）

| 变量 | 作用 | 详见 |
|------|------|------|
| `RANK_TABLE_FILE` | ranktable.json 路径（hccl_config.sh 已导出，指向 mock-comm 生成路径） | README §4.3.4 |
| `HCCL_VM_ENABLE_PYTORCH` | =1 启用 pytorch 适配（ranktable 按 local-order 生成 + 运行侧 SERVER_INDEX 解析） | §6、pytorch_guide.md |
| `HCCL_VM_SERVER_INDEX` | pytorch 模式下当前 server（叶子）序号，索引通信域叶子顺序（hostfile 存在时即行序） | §4.5、§6 |
