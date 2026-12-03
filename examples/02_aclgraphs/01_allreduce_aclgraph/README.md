# ACL Graph - AllReduce 捕获与重放（HCCL + ACL Graph）

## 样例介绍

本样例展示如何在 ACL Graph 中捕获 HCCL 集合通信并多次重放，对应文档 [ACL Graph 介绍](../../../docs/zh/aclgraph/aclgraph_introduction.md) §2.1 的 4 步生命周期：

- 通信域初始化部分与 [每个进程管理一个 NPU 设备](../../01_communicators/01_one_device_per_process) 样例相同：rank0 通过 `HcclGetRootInfo()` 生成 rootinfo，经 MPI 广播后各 rank 通过 `HcclCommInitRootInfoConfig()` 初始化通信域。
- 在非默认 stream 上调用 `aclmdlRICaptureBegin()` 开始捕获（§2.3 约束：捕获必须在同一个非默认 stream 上 Begin/End）。
- 在捕获期内调用 `HcclAllReduce()`，通信任务被记录进图而不立即执行；HCCL 内部的通信主 stream / 通信 kernel 下发 stream 由框架自动纳入图（§5.3），用户无需关心内部多 stream 拓扑。
- 调用 `aclmdlRICaptureEnd()` 结束捕获，产出可执行图对象 `aclmdlRI`。
- 调用 `aclmdlRIExecuteAsync()` 整体重放 `REPLAY_TIMES`（默认 4）次，每次重放 Host 侧只有一次任务下发开销。
- 取回结果并打印后释放资源：先 `aclmdlRIDestroy()` 销毁图对象（图持有捕获期引用的 stream 与收发 buffer，必须最先销毁），再依次释放 stream / buffer → `HcclCommDestroy()` → `aclrtResetDevice()`。

> 注意：捕获期内 `aclrtMemcpy` / `aclrtMemset` 等同步内存操作在 GLOBAL 捕获模式下非法，因此本样例把显存分配与 H2D 初始化全部放在 `aclmdlRICaptureBegin()` 之前完成。

## 目录结构

```text
├── main.cc               # 样例源文件
├── Makefile              # 编译/构建配置文件
└── allreduce_aclgraph    # 编译生成的可执行文件
```

## 环境准备

### 环境要求

本样例依赖 ACL Graph 能力，要求 **CANN >= 8.5**（通信 kernel 下发 stream 可进入捕获图 `model_ri`）。

本样例支持以下产品，集群拓扑为单机 2 卡：

- Ascend 950PR&950DT系列产品

本样例支持以下产品，集群拓扑为单机 8 卡：

- Atlas A3系列产品
- Atlas A2系列产品
- Atlas训练系列产品
- Atlas推理系列产品

### 软件依赖

本样例运行依赖安装CANN ops算子包，详细安装步骤可参见 [源码构建](../../../docs/zh/build/build.md) 中的 “安装CANN软件包” 章节。ACL Graph 接口（`aclmdlRICaptureBegin` / `aclmdlRICaptureEnd` / `aclmdlRIExecuteAsync` / `aclmdlRIDestroy`）由 CANN Toolkit 提供，需 CANN Toolkit >= 8.5。

若需使用本源码仓编译的HCOMM软件包替换CANN Toolkit中的HCOMM组件（体验master开发能力），必须以全量方式构建并安装，样例方可正常运行（以下命令需在本代码仓根目录执行）：

```bash
# 编译 host + device 全量包（包含 ccl_kernel.json、aicpu_hcomm.tar.gz 等通信域初始化必需文件）
bash build.sh --pkg --full
# 安装
bash ./build_out/cann-hcomm_<version>_linux-<arch>.run --full
```

> 注意：仅执行 `bash build.sh --pkg` 编译的host包不包含 `ccl_kernel.json`、`aicpu_hcomm.tar.gz` 等文件。在从未安装过全量包的干净环境下，若只安装host包，样例会在通信域初始化阶段报 `ccl_kernel.json is not a valid real path`（hccl initialize failed）而失败，因为源码版HCOMM的通信域初始化依赖 `ccl_kernel.json` 与其配套的AI CPU通信基础包。

### 安装 MPI

本样例依赖 MPI 软件在每个 Device 上拉起进程，所以执行本样例前需要安装 MPI，详细安装步骤可参见配套版本的[《HCCL 性能测试工具用户指南》][1]中的 “MPI安装与配置” 章节。

[1]: https://hiascend.com/document/redirect/CannCommunityToolHcclTest

### 关闭验签

本源码仓编译生成的`cann-hcomm_<version>_linux-<arch>.run`软件包中包含如下tar.gz子包：

  - `cann-hcomm-compat.tar.gz`: HCOMM兼容升级包。
  - `cann-hccd-compat.tar.gz`: DataFlow兼容升级包。
  - `aicpu_hcomm.tar.gz`: AI CPU通信基础包。

上述tar.gz包会在业务启动时加载至Device，加载过程中默认会由驱动进行安全验签，确保包可信。由于开发者通过本源码仓自行编译生成的tar.gz包中并不含签名头，所以需要关闭驱动安全验签的机制。关闭验签方式参考[关闭验签](../../../docs/zh/build/build.md)中的 “关闭验签” 章节。

### 配置环境变量

```bash
# 设置 CANN 环境变量，以 root 用户默认安装路径为例
source /usr/local/Ascend/cann/set_env.sh
# 设置 MPI 安装目录，请根据实际情况进行设置
export MPI_HOME=/usr/local/mpich
```

## 编译执行样例

在本样例代码目录下执行如下命令：

```bash
make
make test N=${RANK_SIZE}
```

其中，`RANK_SIZE` 为集群设备数量。针对Ascend 950PR&950DT系列产品，`RANK_SIZE` 为 2，其他系列产品为8。

> 注意：可通过设置 `HCCL_OP_EXPANSION_MODE` 环境变量配置通信算子的展开模式，不同产品型号支持的范围可参考[环境变量列表](https://hiascend.com/document/redirect/CannCommunityEnvRef)中该环境变量的使用方法。

```bash
# 设置通信算子的展开模式为AI CPU通信引擎
export HCCL_OP_EXPANSION_MODE=AI_CPU
```

## 结果示例

每个 rank 的输入数据全为 rankId（数据个数为卡数），捕获一次 AllReduce(sum) 后重放 4 次。AllReduce 不修改 sendBuf，因此每次重放结果相同：每个 rank 的 recvBuf 为所有 rank 输入之和 sum(0..N-1)，8 卡时为 28。

```text
[rank 0] AllReduce(sum) replayed 4 times, recvBuf = [ 28 28 28 28 28 28 28 28 ]
[rank 1] AllReduce(sum) replayed 4 times, recvBuf = [ 28 28 28 28 28 28 28 28 ]
[rank 2] AllReduce(sum) replayed 4 times, recvBuf = [ 28 28 28 28 28 28 28 28 ]
[rank 3] AllReduce(sum) replayed 4 times, recvBuf = [ 28 28 28 28 28 28 28 28 ]
[rank 4] AllReduce(sum) replayed 4 times, recvBuf = [ 28 28 28 28 28 28 28 28 ]
[rank 5] AllReduce(sum) replayed 4 times, recvBuf = [ 28 28 28 28 28 28 28 28 ]
[rank 6] AllReduce(sum) replayed 4 times, recvBuf = [ 28 28 28 28 28 28 28 28 ]
[rank 7] AllReduce(sum) replayed 4 times, recvBuf = [ 28 28 28 28 28 28 28 28 ]
```

> 注意：各 rank 独立打印，实际输出顺序可能与上述不同。
