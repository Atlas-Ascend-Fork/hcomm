# ACL Graph - AllReduce 捕获与重放（torch_npu + torch.distributed）

## 样例介绍

本样例从 PyTorch 框架层展示如何在 ACL Graph 中捕获 `torch.distributed` 集合通信并多次重放，与 [C++ 版样例](../01_allreduce_aclgraph) 互为对照，对应文档 [ACL Graph 介绍](../../../docs/zh/aclgraph/aclgraph_introduction.md) 的以下章节：

- §2.1 捕获生命周期：`torch.npu.NPUGraph` 把 `aclmdlRICaptureBegin` / `aclmdlRICaptureEnd` / `aclmdlRIExecuteAsync` 封装为 `with torch.npu.graph(g):` 上下文与 `g.replay()`。
- §2.2 / §2.3 捕获前准备与捕获期约束：输入 tensor 在捕获前静态分配，捕获期内不做同步内存操作，也不查询已入图的 event。
- §5 多 stream 拓扑：HCCL 内部的通信主 stream / 通信 kernel 下发 stream 由框架自动纳入图，用户只需在上下文内调用 `dist.all_reduce()`。
- §2.4 销毁顺序：先 `graph.reset()` 释放 ACL mempool，再 `destroy_process_group()` 走 HCCL watchdog join。

流程：rank k 的静态输入全为 k（长度为卡数），捕获 `static_input * 2.0` 与 `all_reduce(sum)`，重放 `REPLAY_TIMES`（默认 4）次后取回结果。

## 目录结构

```text
├── allreduce_aclgraph_demo.py   # 样例源文件
└── Makefile                     # 运行配置文件（无需编译）
```

## 环境准备

### 环境要求

本样例依赖 ACL Graph 能力，要求 **CANN >= 8.5**。支持产品与集群拓扑同 [C++ 版样例](../01_allreduce_aclgraph)。

### 软件依赖

- PyTorch 与 torch_npu：版本配套关系见[Ascend/pytorch 仓](https://gitcode.com/Ascend/pytorch/blob/master/COMPATIBILITY.md)的版本兼容表；torch_npu 需 2.6.0 及以上版本（支持 NPUGraph）。
- CANN >= 8.5，并安装 CANN ops 算子包，安装步骤参见[源码构建](../../../docs/zh/build/build.md)中的 “安装CANN软件包” 章节。

若需使用本源码仓编译的 HCOMM 软件包替换 CANN Toolkit 中的 HCOMM 组件，须以全量方式构建安装并关闭验签，具体参见[C++ 版样例](../01_allreduce_aclgraph)的 “软件依赖” 与 “关闭验签” 章节。

### 配置环境变量

```bash
# 设置 CANN 环境变量，以 root 用户默认安装路径为例
source /usr/local/Ascend/cann/set_env.sh
```

## 运行样例

本样例为 Python 脚本，无需编译。在本样例代码目录下执行如下命令，通过 torchrun 在每个 Device 上拉起一个进程：

```bash
make run N=${RANK_SIZE}
```

等价于：

```bash
torchrun --nproc_per_node=${RANK_SIZE} allreduce_aclgraph_demo.py
```

其中，`RANK_SIZE` 为集群设备数量，`make run` 默认值为 8。

## 结果示例

每个 rank 的输入全为 rankId，`all_reduce(sum)` 对 `2 * rankId` 求和，期望结果为 `2 * sum(0..N-1) = N * (N-1)`，8 卡时为 56；张量长度为卡数。

```text
[rank 0] AllReduce(sum) replayed 4 times, out = [56.0, 56.0, 56.0, 56.0, 56.0, 56.0, 56.0, 56.0]
[rank 1] AllReduce(sum) replayed 4 times, out = [56.0, 56.0, 56.0, 56.0, 56.0, 56.0, 56.0, 56.0]
[rank 2] AllReduce(sum) replayed 4 times, out = [56.0, 56.0, 56.0, 56.0, 56.0, 56.0, 56.0, 56.0]
[rank 3] AllReduce(sum) replayed 4 times, out = [56.0, 56.0, 56.0, 56.0, 56.0, 56.0, 56.0, 56.0]
[rank 4] AllReduce(sum) replayed 4 times, out = [56.0, 56.0, 56.0, 56.0, 56.0, 56.0, 56.0, 56.0]
[rank 5] AllReduce(sum) replayed 4 times, out = [56.0, 56.0, 56.0, 56.0, 56.0, 56.0, 56.0, 56.0]
[rank 6] AllReduce(sum) replayed 4 times, out = [56.0, 56.0, 56.0, 56.0, 56.0, 56.0, 56.0, 56.0]
[rank 7] AllReduce(sum) replayed 4 times, out = [56.0, 56.0, 56.0, 56.0, 56.0, 56.0, 56.0, 56.0]
```

> 注意：各 rank 独立打印，实际输出顺序可能与上述不同。
