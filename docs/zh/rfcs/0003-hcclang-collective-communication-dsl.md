# RFC：将 HCCLang 引入 HCOMM 实验性生态

- 起始日期：2026-09-17
- 更新日期：2026-12-14
- RFC PR编号：#5542
- 相关Issue：#923
- 目标目录：`cann/hcomm/experimental/eco_system/hcclang`

---

## 概要

本 RFC 提议将 HCCLang 作为实验性生态项目引入 `cann/hcomm/experimental/eco_system/hcclang`。HCCLang 是面向 HCCL 集合通信算法开发的 Python DSL 与工具链。

方案评审已确认 HCCLang 的开源归属为 `cann/hcomm`。实现 PR [#7150](https://gitcode.com/cann/hcomm/pull/7150) 将项目放在 `experimental/eco_system/hcclang/`。HCCLang 的 AICPU 后端直接调用 HCOMM L3 原语，维护人需随 HCOMM 接口演进验证兼容性。该项目独立安装，与 HCOMM 和 HCCL 的默认构建、发布及运行流程隔离。

HCCLang 提供以下能力。

- 使用 Python DSL 描述 buffer 布局、数据切分、本地搬运、跨 rank 通信和规约操作，由 lowering 识别通信模式并安排流与同步
- 通过 `group`、`submit` 和 `StreamPolicy` 组织通信组及其调度
- 将 submission lowering 为按 rank、stream/queue 组织的 HCCL 指令队列
- 导出 XML/JSON 指令产物
- 使用内存 Checker 或 XML 离线 Checker 验证集合通信语义
- 通过 `toAICPU()` 将 HCCL 指令队列进一步 lowering 为 AICPU IR，按所选 API 生成 HCOMM 或 legacy910 AICPU 自定义算子工程

HCCLang 以独立 Python 包和工具链形式接入，不进入 HCCL 默认构建与运行流程，不修改 HCCL 现有公共 C/C++ API、ABI、默认算法选择或运行时语义。HCCLang 的安装和 Python 侧工程生成不依赖 HCOMM；AICPU 生成工程的编译与运行依赖兼容的 Linux、已安装 CANN toolkit/HCOMM 公共接口与库、`cann-cmake`、AICPU 工具链和 Ascend 硬件。

## 背景与动机

AI 算法开发通常以 Python 为主，而集合通信算法实现、后端适配和性能调优通常依赖 C/C++、设备侧接口及复杂的 stream、notify、buffer 和 transport 管理。开发者直接编写底层通信指令时，需要同时处理数据布局、rank 间依赖、并发调度、同步资源和后端 API，开发与验证成本较高。

HCCLang 通过嵌入式 Python DSL 将集合通信算法表达与具体后端生成解耦，使开发者能够：

- 用结构化 DSL 描述 AllReduce、AllGather、ReduceScatter、Scatter、All2All、Broadcast 等算法
- 在生成真实后端工程之前检查数据切片、通信方向、规约语义和同步关系
- 复用 ring、mesh、dual-ring、pipeline 等通信模式
- 导出可复现的 XML/JSON 指令
- 生成 AICPU 自定义算子工程，作为从算法描述到真实后端集成的实验性路径

本次引入的重点不只是算法样例，而是形成以下闭环：

```text
Python DSL 描述
    -> 通信组提交与调度
    -> HCCL 指令队列
    -> XML/JSON 导出、Checker/Simulator 验证或 AICPU 工程生成
```

## 术语表

| 术语 | 含义 |
|------|------|
| HCCLang | 面向 HCCL 集合通信算法开发的 Python DSL 与工具链 |
| DSL | 用于描述 buffer、数据切片、本地操作、跨 rank 通信、规约和调度关系的 Python 接口集合 |
| Program / `HCCLANG` context | 一次算法构建的上下文，持有 buffer、通信、submission 和指令 lowering 状态 |
| `BufferRange` | 由缓冲区类型、元素偏移和元素个数确定的连续区间。切分或本地操作时，由调用方通过 `ranks` 指定适用的 rank |
| `Block` | 对指定 rank 上某个缓冲区中逻辑数据块的引用。跨 rank 通信用它指定源块和目标块 |
| Communication descriptor | 描述一次 rank 间 copy/reduce 通信的不可直接执行对象，包含源数据块、目标数据块、方向、规约和可选 stream/link 信息 |
| Group | 收集一组可以并发推进的通信 descriptor。组内传输的源数据应在本次提交期间保持稳定 |
| Submission | 包含一个或多个 Group 的调度单元。组内模式分别识别，流和同步在提交范围内统一安排 |
| HCCL instruction queue | lowering 后按 rank 和 queue/stream 组织的本地操作、远端通信与同步指令 |
| Lowering | 将上层 descriptor/group/submission 逐步转换为 HCCL 指令或 AICPU IR 的过程 |
| Checker | 读取内存指令或 XML 指令，模拟执行并与集合通信参考结果比较的正确性检查工具 |
| Simulator | Checker 使用的线程执行模型，按 rank 和指令队列模拟指令执行 |
| AICPU IR | 从 HCCL 指令进一步转换得到的 AICPU buffer、copy/reduce、channel/thread 同步和调度表示 |
| Runtime count | 生成 AICPU 工程时记录的逻辑数据量基准，用于运行期按正整数倍缩放 offset 和传输长度 |
| HCOMM | HCCLang 生成的 AICPU 工程所调用的通信、线程、同步和通信域管理接口提供方 |

## 目标与非目标

### 目标

- 提供面向集合通信算法的 Python DSL
- 提供明确的通信 group、submission、stream policy 和依赖表达
- 支持 XML/JSON 指令导出
- 支持内存指令校验和 XML 离线校验
- 支持按所选 API 生成 HCOMM 或 legacy910 AICPU 自定义算子工程
- 通过算法样例、测试和文档支持社区学习与扩展

### 非目标

本次引入不承诺以下能力：

- AIV、CCU、NCCL 或独立 AscendC backend
- simulator 结果与真实硬件性能完全等价
- 所有算法样例均达到生产级性能
- XML、JSON、AICPU 工程结构已经具备长期稳定的兼容性承诺
- 在 Windows 环境中编译或运行生成的 AICPU 工程
- 修改 HCCL 默认算法选择或将 HCCLang 接入默认运行流程

## 架构与接口契约

HCCLang 是面向集合通信算法开发的 Python DSL 与工具链。用户通过 DSL 描述 buffer 布局、本地数据操作、跨 rank 通信及其组合关系，而不直接构造 stream、notify 或 HCOMM 调用。通信描述与后端执行相互分离：`submit()` 将一个或多个通信组提交到当前 program，系统在校验、导出、本地指令旁路或 context 正常退出等触发边界完成 lowering。这样，同一份算法描述可以先验证语义，再生成 XML、JSON 或 AICPU 工程。

### 整体架构

HCCLang 作为独立生态工具存在，主要代码位于 `python/hcclang/`。系统按职责分为四层：

```text
用户接口层：HCCLang Python DSL
  HCCLANG / Buffer / 本地操作 / descriptor / Group / submit()
  用户操作止于本层：只调用公共 API，不直接操作 IR 或资源。
        │ submit() 请求
        ▼
调度层：Submission 队列 / lowering / queue assignment
  通信模式识别、组合及 StreamPolicy 在此落实为调度。
        │ HCCL Instruction Queues
        ▼
产出层：XML / JSON / AICPU 自定义算子工程（三类产物）
  验证路径：CHECK 消费内存指令；离线 Checker 消费 XML。
        │ 仅 AICPU 工程编译与运行依赖下层
        ▼
依赖层：HCOMM primitive / CANN / Linux / Ascend 硬件
```

主要模块包括：

- `python/hcclang/language/`：公共类型、DSL、program context、通信模式和调度策略；
- `python/hcclang/language/manager/`：buffer、通信 group、submission、IR 和 HCCL 指令 lowering；
- `python/hcclang/language/manager/lowering/`：AICPU IR、调度、资源规划与代码生成；
- `python/hcclang/tools/checker/`：XML parser、集合通信参考实现和线程化 Checker；
- `algos/`：可运行的集合通信算法示例；
- `tests/`：DSL、通信、checker、collective 和 AICPU 测试；
- `docs/`、`tutorials/`：接口、设计、示例和教程。

### 编程模型

HCCLang 以当前 `HCCLANG` program 为边界组织算法。Buffer 和 Block 定义数据布局，通信 descriptor 引用源、目标 Block，声明一次跨 rank copy 或 reduce。用户将可以并发推进的传输组织成 Group，可以用 `reverse_copy()` 复用通信图。`submit()` 将一个或多个 Group 及其调度策略提交到当前 program，形成 Submission。触发 lowering 后，HCCLang 按提交列表顺序在各组内自动识别通信模式，再为整次提交安排流与同步，生成供校验和导出的 HCCL 指令队列。

第一次阅读时，可以先用下面这张表理解各概念在一次算法构建中的角色：

| 概念 | 它是什么 | 用户为什么需要它 |
|------|------|------|
| Program context | `with HCCLANG(...):` 建立的一次算法构建边界 | 保存本次构建的布局、配置和待处理 Submission，保证接口作用于同一个 program |
| Buffer | 每个 rank 上按 `BufferType` 管理的连续逻辑存储空间，容量由 `BufferSize` 定义 | 通过 `chunkInit()` 初始化各 rank 的缓冲区 |
| `BufferRange` | 与分块方式无关的元素区间，不包含 rank | 通过 `buf.range(offset=..., size=...)` 选择要切分或在本地处理的区间 |
| `Block` | 指定 rank 和缓冲区内的逻辑块引用，块编号从 0 开始 | 通过 `buf.block(rank=..., block_id=...)` 选择跨 rank 通信的源块或目标块 |
| communication descriptor | 一次 copy 或 reduce 的声明 | 只记录“从哪里到哪里、执行什么通信”，创建时不执行 |
| Group | 用户根据数据访问关系组织的一组可并发传输 | 划定模式识别范围。按完成顺序消费数据的阶段分别提交 |
| 通信模式识别 | lowering 根据各组的传输方向、操作属性和缓冲区访问识别 Duplex 和简单 Ring | 匹配的传输作为组合结构调度，未匹配的传输沿用原有结构 |
| Submission | 在当前 `HCCLANG` program 中由 `submit(group, stream_policy)` 提交的一个或多个 Group 及其调度策略 | 确定一次独立或联合调度的范围，等待 lowering |
| lowering | 把 Submission 转换为按 rank、queue/stream 排列的 HCCL 指令 | 为校验、XML、JSON 和 AICPU 产出提供统一执行表示 |
| 本地操作 | 同一 rank 内的 copy 或 reduce 指令旁路 | 绕过 descriptor/Group 链路。先对所有 pending Submission 执行 lowering，再追加本地指令。此时设备尚未执行该指令 |

#### 核心对象与关系

```text
HCCLANG program
├─ Buffer / Block 布局 ──提供源块和目标块───┐
│                                           ▼
├─ communication descriptor → Group → submit(Group, StreamPolicy)
│                                      └─ Submission
│                                           └─ lowering → HCCL Instruction Queues
│                                                          ├─ 语义验证：CHECK
│                                                          ├─ 产物一：XML → 离线 Checker
│                                                          ├─ 产物二：JSON
│                                                          └─ 产物三：AICPU IR → AICPU 自定义算子工程（HCOMM / legacy910）
└─ 本地操作旁路
     └─ 校验区间，对所有 pending Submission 执行 lowering，再追加本地指令
```

这里的箭头表示对象被引用、组织或 lowering 的关系，并不表示 Buffer 会被转换为 descriptor。用户直接操作的范围是公共 Python API；HCCL 指令、AICPU IR、thread、notify 和 HCOMM 调用由工具链生成。图中的“立即追加本地指令”是相对于 descriptor 延迟 lowering 而言，不表示 Python 接口调用时已经在真实设备上完成数据搬运；指令只有被 Checker 模拟消费或进入实际后端后才会执行。

#### 指令生成与触发时机

| 操作 | 调用后的立即效果 | 何时生成或追加 HCCL 指令 | 异常行为 |
|------|------|------|------|
| `chunkInit()`、`chunkSlice()` | 建立或更新 Buffer/Block 布局 | 不生成指令 | `chunkInit()` 拒绝负容量。`chunkSlice()` 校验切片参数及所有指定 rank 的 Buffer 容量，全部通过后才替换分块 |
| `chunkCopy()`、`chunkReduce()` | 返回 communication descriptor | 不生成指令；等待所属 Group 被提交并触发 lowering | 不能跨 program 使用；提交时源、目标块必须有效且等长 |
| Group 的 `add()`、`reverse_copy()` | 添加 descriptor 或反转通信图 | 不生成指令 | 非法成员或重复 descriptor 立即报错 |
| `submit()` | 将一个或多个 Group 及其策略加入待调度队列 | 本次调用不生成指令 | 提交失败不加入队列；后续 lowering 失败不发布半成品，Submission 保持 pending |
| `chunkLocalCopy()`、`chunkLocalReduce()` | 以区间描述本地操作 | 区间校验通过后，先对所有 pending Submission 执行 lowering，再追加本地指令 | 区间校验失败不触发 lowering，先前的 lowering 失败时不追加本地指令 |
| `CHECK()`、`toXML()`、`toJSON()`、`toAICPU()` | 请求校验或产出 | 先 lowering 所有 pending Submission，再消费完整指令队列 | lowering 或校验/生成错误向调用方传播 |
| `HCCLANG` context 正常退出 | 结束当前 program | 自动 lowering 所有 pending Submission | 用户代码已抛异常时保留原异常，不额外 lowering |

#### 标准调用链

不使用高级调度能力时，最小必需调用链如下：

```text
HCCLANG context
    → chunkInit / chunkSlice
    → chunkCopy / chunkReduce
    → group.add
    → submit
    → CHECK 或 toXML / toJSON / toAICPU
```

直接调用 `submit(g)` 提交通信组，默认模式识别在 lowering 时完成。可用 `g.reverse_copy()` 反转并复用通信图，也可在提交时指定 `StreamPolicy`。本地操作按[指令生成与触发时机](#指令生成与触发时机)所示的旁路语义保持与此前通信的程序顺序。

#### 最小完整示例（双 rank AllGather）

下面的示例展示一个最小闭环：两个 rank 各持有一个 input block，互相发送数据，并把本地 input 搬到 output 的对应位置，最后在内存中校验 AllGather 结果。

```python
from hcclang.language import BufferSize, BufferType, CommType
from hcclang.language.nn import (
    CHECK,
    chunkCopy,
    chunkInit,
    chunkLocalCopy,
    chunkSlice,
    group,
    submit,
)
from hcclang.language.program import HCCLANG


rank_count = 2
rank_list = list(range(rank_count))
block_size = 4
buffer_size = BufferSize({
    BufferType.input: block_size,
    BufferType.output: rank_count * block_size,
})

with HCCLANG(topology=None, stream_num=1):
    # 1. 初始化每个 rank 的 buffer，并显式建立 input/output block。
    chunkInit(rank_list, buffer_size)
    chunkSlice(
        rank_list,
        buffer=BufferType.input.range(offset=0, size=block_size),
        sliceSize=block_size,
    )
    chunkSlice(
        rank_list,
        buffer=BufferType.output.range(offset=0, size=rank_count * block_size),
        sliceSize=block_size,
    )

    # 2. 创建跨 rank 通信 descriptor，并加入同一个 group。
    communication_group = group()
    for src_rank, dst_rank in ((0, 1), (1, 0)):
        descriptor = chunkCopy(
            src=BufferType.input.block(rank=src_rank, block_id=0),
            dst=BufferType.output.block(rank=dst_rank, block_id=src_rank),
        )
        communication_group.add(descriptor)

    # 3. 提交 group，等待后续指令生成。
    submit(communication_group)

    # 4. 把每个 rank 的本地 input 放到自己的 output 位置。
    #    第一次本地操作按触发时机表先 lowering 上面的 pending submission。
    for rank in rank_list:
        chunkLocalCopy(
            [rank],
            src=BufferType.input.range(offset=0, size=block_size),
            dst=BufferType.output.range(offset=rank * block_size, size=block_size),
        )

    # 5. 校验当前内存中的指令队列。
    if not CHECK(
        rank_list,
        buffer_size,
        ref=CommType.ALL_GATHER,
    ):
        raise RuntimeError("AllGather 校验失败")
```

如果需要产物而不是内存校验，可在 `HCCLANG` context 退出前调用 `toXML()`、`toJSON()` 或 `toAICPU()`；触发时机见[指令生成与触发时机](#指令生成与触发时机)。

### 对外接口

本节按“程序与数据”“通信声明与提交”“验证与产出”三类职责定义公共接口契约。每组先说明接口角色，再给出签名、参数和限制。

#### 公共接口索引

| 接口组 | 角色 | 主要接口 |
|------|------|------|
| 程序与数据 | 建立一次算法构建及其数据布局，表达同一 rank 内调用即追加指令的旁路操作 | `HCCLANG`、`BufferSize`、`BufferType`、`buf.range()`、`buf.block()`、`chunkInit()`、`chunkSlice()`、`chunkLocalCopy()`、`chunkLocalReduce()` |
| 通信声明与提交 | 声明跨 rank 通信，组织并提交待调度的通信组 | `chunkCopy()`、`chunkReduce()`、`group()`、`g.reverse_copy()`、`submit()`、`StreamPolicy` |
| 验证与产出 | 验证集合通信语义或生成三类产物 | `CHECK()`、`Checker`、`CommType`、`toXML()`、`toJSON()`、`toAICPU()` |

上述接口的公共导入入口如下：

```python
from hcclang.language import Block, BufferRange, BufferSize, BufferType, CommType, StreamPolicy
from hcclang.language.nn import (
    CHECK,
    chunkCopy,
    chunkInit,
    chunkLocalCopy,
    chunkLocalReduce,
    chunkReduce,
    chunkSlice,
    group,
    submit,
    toAICPU,
    toJSON,
    toXML,
)
from hcclang.language.program import HCCLANG
from hcclang.tools.checker import Checker
```

> **Python API 命名约定：** 本 RFC 保留 HCCLang 当前公开接口的既有拼写。类、枚举和类型通常使用 PascalCase；核心算法 DSL 中的 `chunk*`、`to*` 函数沿用 lowerCamelCase；普通辅助函数和对象方法使用 snake_case；`HCCLANG` 和 `CHECK()` 的全大写名称作为既有 DSL 入口保留。上述命名属于当前实验性 API 契约；后续如统一为 PEP 8 风格，必须通过独立兼容性变更同步修改实现、测试、算法样例和教程，并提供兼容别名、弃用周期及迁移说明，不得只修改文档或直接破坏已有算法脚本。

**程序与数据**

#### 程序上下文

**角色：** `HCCLANG` context 建立一次算法构建的 program 边界，并承载布局、调度、校验和导出所共享的配置。

**签名与参数：**

```python
HCCLANG(
    topology=None,
    stream_num=-1,
    notify_num=-1,
    reduce_op="SUM",
    data_type="FP32",
    logical_count=None,
)
```

| 参数 | 含义 |
|------|------|
| `topology` | 预留参数。本次开源不提供拓扑建模能力，使用时保持默认值 `None` |
| `stream_num` | program 可使用的 stream 数量；`-1` 表示不显式限定 |
| `notify_num` | 本地同步资源数量。默认值为 `-1`。`stream_num=-1` 时为 `0`，否则为 `stream_num * 2`。指定 `stream_num` 时，显式 `notify_num` 必须至少为 `stream_num * 2` |
| `reduce_op`、`data_type` | `chunkLocalReduce()` 和 `chunkReduce()` 未单独指定时使用的规约操作与数据类型默认值 |
| `logical_count` | AICPU runtime count 的逻辑基准值，用于运行时按整数倍缩放 offset 和传输长度 |

> **限制：** 依赖当前 program 状态的 DSL 操作必须在 `HCCLANG` context 内调用，包括 buffer 初始化与切分、通信声明、Group 操作、`submit()`、`CHECK()` 和产物导出。`BufferSize`、`StreamPolicy` 等配置对象可以在进入 context 前构造；基于 XML 的离线 `Checker` 不依赖当前 context。进入 context 后，它成为当前 program；退出和异常行为遵循[指令生成与触发时机](#指令生成与触发时机)表。

#### Buffer 布局与切片

**角色：** Buffer API 为每个 rank 建立连续存储空间，并把其中的 range 切分为可被通信 descriptor 引用的 Block。

**签名与参数：**

```python
buffer_size = BufferSize({BufferType.input: 4, BufferType.output: 8})
chunkInit(rank_list, buffer_size)
```

`BufferType` 当前包含 `input`、`output`、`scratch`、`ccl_input`、`ccl_output` 和 `aiv_buffer`。Checker 和 AICPU 后端均不支持访问 `aiv_buffer` 的指令。`BufferSize` 以 `BufferType → 非负容量` 的映射描述每个 rank 的 buffer。未提供的 buffer 类型容量为 0。

`chunkInit()` 用同一份 `BufferSize` 初始化指定的各个 rank，每种缓冲区的初始块编号为 0。`buf` 表示 `BufferType.input`、`BufferType.output` 等缓冲区类型。`buf.range()` 和 `buf.block()` 只接受非负整数关键字参数，返回的对象不可变，可以在进入 `HCCLANG` 前构造。

| 返回类型 | 构造方式 | 对象字段 | 使用场景 |
|------|------|------|------|
| `BufferRange` | `buf.range(offset=..., size=...)` | `buffer`, `offset`, `size` | `chunkSlice()` 的 `buffer` 参数，以及 `chunkLocalCopy()`、`chunkLocalReduce()` 的 `src` 和 `dst` |
| `Block` | `buf.block(rank=..., block_id=...)` | `buffer`, `rank`, `block_id` | `chunkCopy()`、`chunkReduce()` 的 `src` 和 `dst` |

`BufferRange` 以元素为单位指定区间 `[offset, offset + size)`。切分和本地操作的第一个参数 `ranks` 决定该区间应用于哪些 rank。`Block` 直接指定一个 rank 和块编号。无论使用 `group()` 配合 `add()`，还是使用 `group(mask, map_fn)` 创建通信组，`submit()` 都根据该 rank 上对应缓冲区的分块确定块的偏移和长度。

```python
output_range = BufferType.output.range(offset=0, size=8)
chunkSlice(rank_list, buffer=output_range, sliceSize=4)
```

`sliceSize` 可以是正整数，也可以是正整数序列。整数表示按固定大小连续切分，末尾可产生较小 block；序列表示显式指定各 block 大小。

**同一段输入的本地复制与跨 rank 复制**

沿用[双 rank AllGather 示例](#最小完整示例双-rank-allgather)的布局，每个 rank 的输入块 0 覆盖 `[0, 4)`，输出块 0 和 1 分别覆盖 `[0, 4)` 和 `[4, 8)`。下面两次复制都以 rank 0 的前 4 个输入元素为源。

```python
src_range: BufferRange = BufferType.input.range(offset=0, size=4)
chunkLocalCopy(
    [0],
    src=src_range,
    dst=BufferType.output.range(offset=0, size=4),
)

src_block: Block = BufferType.input.block(rank=0, block_id=0)
descriptor = chunkCopy(
    src=src_block,
    dst=BufferType.output.block(rank=1, block_id=0),
)
```

`chunkLocalCopy()` 的第一个参数 `[0]` 指定源区间和目标区间都在 rank 0 上。`chunkCopy()` 通过两个 `Block` 分别指定源 rank 0 和目标 rank 1，并返回通信 descriptor。若将 `src_block` 换成 `src_range`，`chunkCopy()` 会抛出 `TypeError`。

> **限制：** `BufferSize` 容量必须非负。构造器本身不校验负值，`chunkInit()` 会在建立初始 block 时拒绝负容量。`sliceSize` 必须是正整数或正整数序列，序列总和不能超过 range 大小。`chunkSlice()` 要求每个指定 rank 的 `offset + size` 不超过声明容量。全部校验通过后，从 `offset` 处开始切分，块编号从 0 递增，并替换该类型的原有分块。校验失败时，所有指定 rank 保留原有分块。重新切分不改变声明容量。

#### 本地操作（调用即追加指令的旁路）

**角色：** 本地操作表达同一 rank 内的 copy 或 reduce，是不经过 descriptor、Group 和 Submission、调用时立即追加 HCCL 指令的旁路；这里的“立即”不表示已经在设备上执行。

**签名与参数：**

```python
chunkLocalCopy(rank_list, src, dst, stream=0)
chunkLocalReduce(
    rank_list,
    src,
    dst,
    stream=0,
    reduce_op=None,
    data_type=None,
)
```

`src` 和 `dst` 均使用 `buf.range(offset=..., size=...)`，操作会应用于 `rank_list` 中的每个 rank。reduce 使用 `reduce_op` 和 `data_type`，省略时继承 `HCCLANG` 默认值；`stream` 指定本地指令使用的 stream。

> **限制：** 复制和规约的源区间与目标区间必须等长。初始化后，两个区间在各指定 rank 上都必须在声明容量内。本地操作不返回 communication descriptor，不能加入 Group，也不调用 `submit()`。其与 pending Submission 的顺序关系以[指令生成与触发时机](#指令生成与触发时机)表为准。

**通信声明与提交**

#### 通信 descriptor

**角色：** `chunkCopy()` 和 `chunkReduce()` 声明一次跨 rank 数据传输或规约，只产生通信意图，不立即生成 HCCL 指令。

**签名与参数：**

```python
chunkCopy(
    src,
    dst,
    stream=None,
    comm_id=None,
    link=None,
    mode="write",
)
chunkReduce(
    src,
    dst,
    op,
    *,
    stream=None,
    comm_id=None,
    link=None,
    mode="write",
    data_type=None,
)
```

`buf.block(rank=..., block_id=...)` 返回逻辑数据块 `Block`。`src` 和 `dst` 分别选择源数据块和目标数据块。例如，下面的复制将 rank 1 的输入块写入 rank 0 的第二个输出块。

```python
descriptor = chunkCopy(
    src=BufferType.input.block(rank=1, block_id=0),
    dst=BufferType.output.block(rank=0, block_id=1),
)
```

默认情况下，`submit()` 按提交时的分块解析块编号。后续切分不影响已提交的通信。对已提交的 Group 调用 `reverse_copy()` 时，沿用该组上一次提交的布局。

旧算法可以继续使用三元组或三元素列表。区间采用 `(BufferType, offset, size)`，数据块采用 `(rank, block_id, BufferType)`。同一次调用中可混用新旧写法。将区间传给需要数据块的参数或反向混用时，DSL 会在调用处报错。

| 参数 | 含义 |
|------|------|
| `src`、`dst` | 源数据块和目标数据块，大小必须相同 |
| `op` | `chunkReduce()` 的规约操作，例如 `"SUM"` |
| `data_type` | 规约数据类型；省略时使用 program 默认值 |
| `stream` | 可选的显式 stream 提示；`None` 表示交给 queue 策略分配 |
| `comm_id` | 预留的 descriptor 依赖参数；当前实现仅接受 `None`，传入非空值会抛出 `NotImplementedError` |
| `link` | 预留参数，保持默认值 `None`。模式识别会比较候选描述符的 `link` 值，远端路由选择和 Checker 执行均不使用该值 |
| `mode` | 可取 `"write"`（默认，由源 rank 执行写入）或 `"read"`（由目标 rank 执行读取）。数据均从 `src` 传到 `dst` |

`chunkCopy()` 的可选参数可以按位置传入。
`chunkReduce()` 在 `op` 之后的可选参数仅支持关键字传参，例如 `chunkReduce(src, dst, "SUM", stream=0)`。

`chunkCopy()` 和 `chunkReduce()` 返回当前 program 的通信描述符句柄。该句柄不暴露内部结构，可直接传给 `g.add()`。创建描述符时尚未生成 HCCL 指令。

> **限制：** descriptor 必须加入 Group 并经 `submit()` 提交，且不能跨 `HCCLANG` program 使用。`link` 是预留字段，当前不能用于指定实际路由，应保持默认值 `None`。

当前版本尚未实现 descriptor 级依赖，因此不得使用 `comm_id` 表达执行顺序。需要确定顺序时，应通过 Submission 边界、显式 stream 以及当前已支持的 Group 组合关系表达；后续若实现 `comm_id`，必须同步定义其与通信组合、queue 分配和同步指令的关系。

#### 通信组的组合与复用

**角色：** Group 收集可以并发推进的通信 descriptor。`g.reverse_copy()` 反转并复用通信图。

**签名与参数：**

```python
communication_group = group()
communication_group.add(descriptor)

communication_group = group(mask, map_fn)
```

Group 的基础用法只有 `group()` 和 `add()`；其余接口用于可选的构图或调度增强：

| 使用目的 | 接口 | 是否为最小调用链必需 |
|------|------|------|
| 收集准备共同提交的 descriptor | `group()`、`g.add()` | 是 |
| 按二维 mask 规则化构图 | `group(mask, map_fn)` | 否 |
| 反转并复用已有通信图 | `g.reverse_copy()` | 否 |

`group()` 创建空 group，`g.add(descriptor)` 把 descriptor 的私有副本加入 group，并返回 `g`，因此可以链式调用。descriptor 必须来自同一 program，且同一 descriptor 不能在同一 group 中重复加入。

例如，下面三条复制分别读取 rank 0、1、2 的 input block 0，并写入下一个 rank 的 output block 0。它们读取的 input 与写入的 output 分离，且目标块互不相同，因此可以共同推进，用户将它们加入同一组。本节的构组与提交示例均在同一个 `HCCLANG` context 内使用，并假定相关 rank 已通过 `chunkInit()`、`chunkSlice()` 建立等大的 input/output block 0。

```python
communication_group = group()
for src_rank, dst_rank in ((0, 1), (1, 2), (2, 0)):
    descriptor = chunkCopy(
        src=BufferType.input.block(rank=src_rank, block_id=0),
        dst=BufferType.output.block(rank=dst_rank, block_id=0),
    )
    communication_group.add(descriptor)
```

**`group(mask, map_fn)`：从 mask 到通信图。**

`group(mask, map_fn)` 用于规则化构图。`mask` 必须是由布尔值或 0/1 组成的矩形二维列表或 NumPy 数组；active cell 按 row-major 顺序访问，`map_fn(i, j)` 必须为每个 active cell 返回一个 descriptor。坐标 `(i, j)` 本身没有固定的 rank 语义，具体含义由 `map_fn` 决定；下面的示例把行、列分别解释为源 rank 和目标 rank：

```python
mask = [
    [0, 1, 0],
    [0, 0, 1],
    [1, 0, 0],
]

communication_group = group(
    mask,
    lambda i, j: chunkCopy(
        src=BufferType.input.block(rank=i, block_id=0),
        dst=BufferType.output.block(rank=j, block_id=0),
    ),
)
```

这段 mask 写法是前面逐条 `add()` 的另一种表达，创建相同的三条传输；两种构组方式选择一种即可。`map_fn` 的调用顺序和构图结果为：

```text
(0, 1) → Single(0 → 1)
(1, 2) → Single(1 → 2)
(2, 0) → Single(2 → 0)
```

**自动识别通信模式**

直接提交上述通信组。在默认流策略下，lowering 会识别出 `0 → 1 → 2 → 0` 构成的 Ring。

```python
submit(communication_group)
```

lowering 先识别 Duplex，再从剩余传输中识别 Ring。匹配成功后，将这些传输作为一个组合结构编排收发和同步，保留每条传输的源、目标和操作。

| 模式 | 当前自动识别范围 |
|------|------|
| Duplex | 属性兼容且唯一的一对反向传输，成员可以不相邻 |
| Ring | 属性兼容的一组未组合传输形成由三个或更多 rank 构成的简单闭环 |

候选传输的操作类型、读写模式、规约操作、数据类型、`stream` 和 `link` 配置须一致。多个传输可以共享只读区间。普通覆盖写的目标区间应互不重叠。`writeReduce` 指使用 `chunkReduce(..., mode="write")` 声明的写规约，其中 `"write"` 为默认模式。不同源 rank 可以并发对同一目标 rank、同一 CCL 缓冲区内完全相同的区间执行 `FP32` `SUM` 写规约。设备执行要求对应后端与传输路径支持并发归约。消费写入结果的传输应放到有完成顺序保证的后续提交。组内存在其他访问冲突或匹配不明确时，lowering 保留原调度。

对可以共同调度的多组传输，例如两个独立的环，可用 `submit([g1, g2])` 一次提交。lowering 按列表顺序分别识别每个 Group 的模式，再统一安排本次提交的流与同步。候选涉及跨组访问冲突时，lowering 保留相关 rank 的原调度，rank 独立的其他组仍可采用识别结果。

复用接口为：

```python
g.reverse_copy(
    src_buffer_type=None,
    dst_buffer_type=None,
    send_mode=None,
)
```

`reverse_copy()` 原地交换 group 中各传输的源数据块与目标数据块并转换为 copy 语义，返回该 group；可选参数用于覆盖反转后的 buffer 类型和 mode。`send_mode=None` 保留各传输原有的模式，也可以指定 `"write"` 或 `"read"`。后续反转不影响已经提交的通信。

例如，以下片段在当前 context 中使用 rank 0、1 已建立的等大 input block 0。先将 rank 0 的数据累加到 rank 1 的块中，再沿反向路径将求和结果复制回 rank 0：

```python
reduction_group = group()
reduction_group.add(chunkReduce(
    src=BufferType.input.block(rank=0, block_id=0),
    dst=BufferType.input.block(rank=1, block_id=0),
    op="SUM",
))
submit(reduction_group)  # 提交归约步骤
reduction_group.reverse_copy()
submit(reduction_group)  # 提交反向复制步骤
```

两次提交保留默认同步策略，以保持先归约、后复制的数据次序。若复用多个组，用户还需按结果分发所需的次序提交反转后的组；`reverse_copy()` 只变换当前组，不会自动调整其他组的提交顺序。

> **Group 与复用约束**：descriptor 必须来自同一 program，且同一 descriptor 在同一 Group 内只能添加一次。后续修改原 Group 仅影响之后的提交。

#### Submission 与 StreamPolicy

**角色：** `submit()` 将一个或多个 Group 提交到当前 program，等待调度；`StreamPolicy` 指定队列分配策略及自动分配时是否使用主流。为隔离提交后的对象修改，每个 Submission 会在内部记录已提交 Group、其引用的 Buffer/Block 布局和调度策略的快照。

**签名与参数：**

```python
submit(communication_group, stream_policy=None)
submit([group1, group2], stream_policy=None)
```

`submit()` 将通信组加入待调度队列，不立即生成或执行通信指令。提交方式如下：

- 传入一个 group 时创建独立 submission；
- 传入非空 group 列表时创建 joint submission，使这些 group 共享通信图和 stream policy；
- 传入空列表 `submit([])` 时抛出 `ValueError`；
- 同一 joint submission 不能重复包含同一个 group；
- group 必须属于当前 program；
- 若要执行同一 group 两次，应分别调用两次 `submit()`。

用户提交的参数是 Group 或 Group 列表，接收提交的是当前 `HCCLANG` program。下面两种写法表示不同的调度范围，应按算法需要选择一种；`g1`、`g2` 均为当前 program 中已构造的组。

```python
# 两次独立提交，分别安排各组的流与同步。
submit(g1)
submit(g2)
```

```python
# 一次联合提交，共同安排两组的流与同步。
submit([g1, g2])
```

例如，若 `g2` 消费 `g1` 产生的数据，可分别提交并保留默认同步，使前序结果就绪后再使用。若两组的输入均已就绪，且数据访问没有冲突，则可联合提交，让调度器在同一范围内安排通信；即使两组共享某些 rank，也可以表达这一共同调度意图。联合提交本身不消除数据依赖，也不保证实际重叠执行；需要流水的算法仍须保证所用块的数据次序。

公开 DSL 可通过 `StreamPolicy` 配置队列分配和主流使用方式，例如：

```python
StreamPolicy(
    queue_strategy=None,
    use_main_stream=True,
)
```

| 参数 | 含义 |
|------|------|
| `queue_strategy` | queue 分配策略对象或名称；当前支持 `"default"`、`"round_robin"` 和 `"type_based"` |
| `use_main_stream` | 为 `False` 时，自动分配跳过主 stream，对应旧 `NO_MAIN_STREAM` 选项。仍可显式指定 `stream=0` |

当 Submission 使用子流时，lowering 默认生成主流与子流之间的开始和完成同步。

> **限制：** Submission 的统一 lowering 边界和失败行为见编程模型中的[指令生成与触发时机](#指令生成与触发时机)表。`submit()` 本身不发布最终 HCCL 指令；同一 joint submission 不得重复包含 Group，跨 program 的 Group 也会被拒绝。

**验证与产出**

#### 校验与模拟

**角色：** `CHECK()` 校验当前内存指令，`Checker` 则从 XML 构造离线模拟；二者都以 `CommType` 指定期望的集合通信语义。

**签名与参数：**

```python
CHECK(rank_list, buffer_size, ref, root=None)

checker = Checker(path, rank_list, buffer_size, ref, root=None)
ok = checker.execute_simu()
```

`CHECK()` 直接校验当前 program 的内存 HCCL 指令队列并返回布尔结果。`Checker` 从 `path` 下的 `nprank*.xml` 构造离线模拟器，`execute_simu()` 执行后返回布尔结果。调用前的统一 lowering 行为见[指令生成与触发时机](#指令生成与触发时机)表。

> **当前规约校验限制：** 内存 `CHECK()` 和离线 `Checker` 的本地和远程规约仅支持 `SUM`。遇到 `MAX`、`MIN` 等其他规约操作时，在启动模拟线程前抛出 `NotImplementedError`。其他规约需要独立的设备结果校验。

| 参数 | 含义 |
|------|------|
| `rank_list` | 参与校验的 rank ID 可迭代序列；必须与当前 program 指令或 XML 文件覆盖的 rank 一致 |
| `buffer_size` | 与生成指令时相同的 `BufferSize` |
| `ref` | `CommType` 成员或与枚举值完全相同的字符串 |
| `root` | Broadcast、Scatter、Reduce、Gather 等 root-based collective 的根 rank；其他类型可省略 |

`CommType` 的成员和值如下：

| `CommType` 成员 | 字符串值 |
|------|------|
| `ALL_GATHER` | `all_gather` |
| `REDUCE_SCATTER` | `reduce_scatter` |
| `ALL_REDUCE` | `all_reduce` |
| `ALL2ALL` | `all2all` |
| `REDUCE` | `reduce` |
| `GATHER` | `gather` |
| `SCATTER` | `scatter` |
| `BROADCAST` | `broadcast` |

`BROADCAST`/`broadcast` 表示标准 Broadcast 集合通信。

`CommType` 仅用于 Checker 选择生成预期输出的 reference/校验函数，不限制 HCCLang DSL 可以描述或生成的算子。若自定义算子只是采用新的调度或实现方式，但最终语义仍属于上述标准集合通信之一，应复用对应的 `CommType` 进行校验。例如，自定义 AllReduce 实现仍使用 `CommType.ALL_REDUCE`。

> **限制：** 若算子定义了上述列表之外的新通信语义，则必须同步扩展 Checker：在 `CommType` 中增加新成员，实现对应的 reference/校验函数，并将二者注册到 Checker 的 reference-function 映射；root-based 语义还需增加相应的 `root` 处理，同时补充测试和文档。完成这些扩展后，`CHECK()` 和 `Checker` 才能自动校验该算子。当前版本不提供在运行时注册自定义校验函数的公共接口；未扩展 Checker 的未知 `ref` 会被拒绝。

#### 产物导出

**角色：** 三类导出接口把同一份完整指令队列分别转换为 XML、JSON 或 AICPU 自定义算子工程。

**签名与参数：** 三类接口共享[指令生成与触发时机](#指令生成与触发时机)中定义的 lowering 边界：

```python
toXML(dir="")
toJSON(dir="", split_by_rank=True, resource_mode="split")
toAICPU(
    dir="",
    *,
    op_name="HcclLangAicpuComm",
    kernel_name="HcclLangAicpuCommKernel",
    api="hcomm",
) -> pathlib.Path
```

| 参数 | 适用接口 | 含义与取值 |
|------|------|------|
| `dir` | `toXML()`、`toJSON()`、`toAICPU()` | 产物输出根目录。默认空字符串按调用进程的当前工作目录解析；为避免覆盖既有产物，建议调用方显式指定新的或已确认可写的目录 |
| `split_by_rank` | `toJSON()` | 是否按 rank 拆分 JSON。默认 `True`，生成 `nprank<rank>.json`；`False` 时将所有 rank 合并到 `nprank_all_in_one.json`。为兼容旧调用，传入字符串时该字符串会被解释为 `resource_mode`，同时按 `False` 处理；除该兼容分支外的非布尔值会被拒绝 |
| `resource_mode` | `toJSON()` | 资源信息组织方式，可取 `"split"` 或 `"combined"`。默认 `"split"`，指令 JSON 与 `resource/` 目录下的资源分析 JSON 分开生成；`"combined"` 将每个 rank 的指令和资源信息写入同一 JSON payload。其他值会被拒绝 |
| `op_name` | `toAICPU()` | 生成工程中的自定义算子名称，用于生成 host 侧公开函数和相关工程元数据；默认 `"HcclLangAicpuComm"`。必须是合法的非 C++ 关键字标识符 |
| `kernel_name` | `toAICPU()` | 生成工程中的 AICPU kernel 名称，用于 kernel 入口和 kernel 元数据；默认 `"HcclLangAicpuCommKernel"`。必须是合法的非 C++ 关键字标识符 |
| `api` | `toAICPU()` | 选择生成工程使用的 API。取值为 `"hcomm"`（默认）或 `"legacy910"`，其他值会被拒绝 |

| 接口 | 产物与行为 |
|------|------|
| `toXML()` | 按 rank 生成 `nprank0.xml`、`nprank1.xml` 等指令文件，用于离线 Checker、人工检查或后续集成 |
| `toJSON()` | 生成调试、分析和可视化用 JSON；`split_by_rank` 控制是否按 rank 拆分，`resource_mode` 控制资源信息组织方式 |
| `toAICPU()` | 将 HCCL 指令 lowering 为 AICPU IR，生成 host、kernel、runtime count、CMake、示例 runner 和 build/run 脚本，并返回工程目录的 `pathlib.Path` |

> **限制：** XML/JSON 当前是实验性格式，不承诺长期 schema 稳定。向同一目录重复生成可能覆盖同名文件，两种 AICPU 工程应写入不同目录。`toAICPU()` 不修改 XML/JSON 使用的原始 HCCL 指令队列。Python 侧生成不要求安装 HCOMM、CANN 或连接设备。编译和运行要求见[依赖接口](#依赖接口)。

### 依赖接口

本节面向 AICPU 生成工程的下游消费者，说明生成代码在编译和运行阶段依赖的接口与环境；只需快速了解 DSL 或验证算法语义的读者可以跳过本节。

#### HCOMM 数据面与同步接口

`api="hcomm"` 生成路径通过安装环境中的 `include/hcomm/hcomm_primitives.h` 使用 HCOMM L3 primitive 接口。HCCLang 不复制这些接口的声明或 ABI。生成工程在编译时以目标 CANN/HCOMM 环境提供的头文件和库为准。

| 接口类别 | 依赖接口/类型 | HCCLang 用途 | 约束 |
|------|------|------|------|
| 通信域生命周期 | `HcommAcquireComm`、`HcommReleaseComm` | AICPU kernel 执行前获取通信域，结束或失败路径释放通信域 | HCOMM 头文件注明当前仅支持 AICPU 模式；获取与释放必须成对处理 |
| 批量执行边界 | `HcommBatchModeStart`、`HcommBatchModeEnd` | 包围同一批 AICPU 通信与同步指令 | Start、End 及中间任务必须在同一线程执行 |
| 本地操作 | `HcommLocalCopyOnThread`、`HcommLocalReduceOnThread` | 生成本地 buffer 搬运与本地规约 | 源、目的内存必须可被执行引擎访问；规约受数据类型与操作组合限制 |
| 远端写/读 | `HcommWriteOnThread`、`HcommWriteReduceOnThread`、`HcommReadOnThread`、`HcommReadReduceOnThread` | 生成 channel 上的 copy/reduce 通信 | 依赖有效的 `ThreadHandle`、`ChannelHandle` 和远端 buffer；具体产品支持范围以目标 HCOMM 版本为准 |
| Channel 同步 | `HcommChannelNotifyRecordOnThread`、`HcommChannelNotifyWaitOnThread` | 表达通信 channel 的跨端 signal/wait | notify 索引、channel 和 thread 由 AICPU 调度器统一分配并校验 |
| Thread 同步 | `HcommThreadNotifyRecordOnThread`、`HcommThreadNotifyWaitOnThread` | 表达本地线程之间的 signal/wait | record/wait 必须配对；wait timeout 的单位和语义以 HCOMM 接口契约为准 |
| 公共类型 | `ThreadHandle`、`ChannelHandle`、`HcommDataType`、`HcommReduceOp` | 生成函数签名、资源表和数据类型/规约映射 | HCCLang 只生成目标头文件中存在且通过组合校验的值 |

上述接口存在于公开头文件不等同于所有 CANN 版本和 Ascend 产品均支持全部组合。本 RFC 暂不声明超出目标 HCOMM 发布版本的兼容范围。生成工程应先执行接口兼容性编译探测；缺少必需符号、类型或签名不匹配时，在正式 kernel 构建前失败。实际产品支持范围必须通过对应 CANN/HCOMM 版本的 native AICPU 编译与上板测试确认，并在发布文档中记录验证矩阵。

#### legacy910 数据面与同步接口

`api="legacy910"` 生成调用 Ascend 910 旧通信原语的 AICPU 内核。Device 侧使用 HCOMM 源码树中的内部头文件（如 `transport_pub.h`、`hccl_primitive_local.h`、`hccl_primitive_remote.h`）及匹配的 `libccl_kernel.so`、`libccl_kernel_plf.so`。Host 侧用 ACLRT 加载并启动 Device 内核。远程 copy/reduce 的远端必须位于 CCL 缓冲区，可用本地 copy 在 CCL 缓冲区与用户输入输出间搬运。

构建时通过 `HCCLANG_HCOMM_SOURCE_ROOT` 指定与已安装 Device 库配套的 HCOMM 源码树。生成工程会先用 AArch64 Device C++ 工具链编译并链接 ABI 探针。此路径依赖 HCOMM 内部接口，兼容范围按实际通过原生构建和上板验证的 CANN/HCOMM 版本与设备记录。

#### CANN、HCCL 与设备环境

- Python DSL、XML/JSON 导出和 Python 侧工程生成不依赖已安装的 CANN 或 Ascend 设备。
- 生成工程的编译依赖 CANN toolkit 提供的 AICPU 编译工具链、算子注册/运行时头文件和库。
- 两种工程均依赖兼容的已安装 CANN/HCOMM 头文件和库、`cann-cmake`、AICPU 工具链及运行环境。`cann-cmake` 可通过 `HCCLANG_CANN_CMAKE_ROOT` 提供，或复用 HCOMM 源码树的缓存。`hcomm` 仅在选用该缓存时需要源码树，`legacy910` 构建始终需要匹配的 HCOMM 源码树。两者均无需检出 HCCL 源码。
- 真实功能与性能验证依赖受支持的 Ascend 硬件，CPU/fake SDK 编译只能验证生成代码的结构和接口契约，不能替代 native 验证。

## 影响分析

### 构建与运行环境

#### Python 包

- Python 3.9 或更高版本；
- `lxml>=4.9`；
- `numpy>=1.23`。

开发与发布验证还需要 `pytest`、`build` 和 `twine`。

#### AICPU 生成工程

- 生成阶段：Python 环境即可；安装 HCCLang 和生成工程均不要求预先安装或构建 HCOMM；
- 编译/运行阶段：需要 Linux、兼容的已安装 CANN/HCOMM、`cann-cmake`、AICPU 工具链和 Ascend 硬件。`legacy910` 还需匹配的 HCOMM 源码树，详见[依赖接口](#依赖接口)。

### 影响矩阵

| 影响维度 | 影响与控制措施 |
|------|------|
| HCOMM 默认构建与运行 | HCCLang 位于 `cann/hcomm/experimental/eco_system/hcclang`，安装其 Python 包无需构建 HCOMM。本次设计不把它加入 HCOMM 默认 CMake、`build.sh`、动态加载或运行流程。未主动安装或调用 HCCLang 时，不改变现有 HCOMM 二进制、API、ABI、启动时间和运行时资源占用 |
| 仓库体积 | 当前候选版本的 `hcclang/` 目录包含 171 个文件，按 Git 中保存的换行格式统计约 1.21 MiB。合入时不提交运行生成的 XML/JSON、AICPU 工程、wheel、`build/` 或 `dist/` 产物 |
| Python 依赖 | `lxml`、`numpy` 仅在安装或使用 HCCLang 时引入；`pytest`、`build`、`twine` 仅用于开发验证。HCOMM 默认 C/C++ 构建不得隐式联网安装或全局安装这些 Python 包 |
| CI/验证时间 | 复用 HCOMM 现有门禁体系，不建立独立发布门禁。启用 HCCLang 验证时会增加 pytest、包构建和元数据检查时间；依赖 CANN/HCCL/设备的 native AICPU 测试按环境条件执行。合入前应记录实际耗时及条件跳过项 |
| 发布方式 | 初始阶段以实验目录中的源码和 Python 包元数据交付，用户显式进入项目目录安装/调用。本次不将 HCCLang 自动打入 HCOMM 默认 `.run` 包，也不自动发布到 PyPI；发布范围变化需单独评审 |
| 运行时与性能 | DSL、Checker 和代码生成均为用户显式调用，对未使用 HCCLang 的 HCOMM 任务无运行时影响。生成的 AICPU 算法可能使用额外 stream、notify、channel、scratch 和通信资源，其正确性与性能必须按具体算法和产品单独验证 |
| 维护责任 | HCCLang 目录的维护人负责 Python API、依赖升级、算法样例、生成器、文档和测试；HCOMM 接口变化时需同步验证并更新兼容矩阵。正式合入前必须明确维护人及 Issue/PR 路由，避免实验代码无人维护 |

## 兼容性考虑

### HCCL 主流程

HCCLang 作为 `cann/hcomm/experimental/eco_system/hcclang` 下的独立工具，不进入 HCCL 默认构建和运行流程，因此不改变现有 HCCL 公共 API、ABI、默认算法选择及用户行为。

### 产物兼容性

XML/JSON 和 AICPU 工程当前为实验性产物，尚未建立稳定 schema/version。AICPU 工程依赖兼容的 HCCLang、HCOMM 和 CANN 版本，其环境兼容风险高于纯 XML/JSON 导出。

### 特性开关、发布与使用方式

本次不增加 HCCL 主流程特性开关。HCCLang 初始阶段以 **Alpha/experimental 源码包**交付，可从独立源码仓或集成后的 `cann/hcomm/experimental/eco_system/hcclang` 目录获取，并由源码根目录中的 `pyproject.toml` 标识 Python 包版本。当前候选源码的包版本为 `0.1.0`；正式使用时应以所下载源码中的版本元数据和兼容说明为准。本阶段不发布到 PyPI，也不随 HCOMM `.run` 包提供预构建 wheel。

生态目录 `experimental/eco_system/` 的中英文 README 提供各项目入口和维护规则。项目目录 `experimental/eco_system/hcclang/` 下的 `README.md` 和 `README_en.md` 说明适用范围、实验性状态、独立安装方式及兼容性边界，并列出维护职责、Issue 和 PR 提交方式，以及项目转为正式支持或移除时的评审流程。

仅下载源码并不会把 HCCLang 注册到 Python 环境。用户需安装 Python 3.9 或更高版本，下载或检出所需 HCCLang 版本后，在包含 `pyproject.toml` 的源码根目录执行：

```bash
cd path/to/hcclang
python3 -m pip install .
```

该安装过程不依赖 HCOMM，也不要求 HCOMM 已经完成构建；命令会安装 `hcclang` 及其 `lxml`、`numpy` 依赖。开发者如需运行测试，可使用 `python3 -m pip install -e ".[dev]"` 进行 editable 安装。安装完成后，用户可以运行源码中的算法示例，例如 `python3 algos/Scatter_Dual_node_16P_DualRing_910C.py`，也可以按照[对外接口](#对外接口)在 Python 代码中导入 `hcclang`、构造算法并调用 `CHECK()`、`toXML()`、`toJSON()` 或 `toAICPU()`。

DSL 构造、Checker、XML/JSON 导出以及 AICPU 工程的 Python 侧生成不进入 HCCL 默认构建流程，不依赖 HCOMM，也不要求连接 Ascend 设备。用户显式编译生成工程时按所选 API 准备环境，详见[依赖接口](#依赖接口)。发布文档必须分别列明两种 API 的版本、设备和功能验证范围。

## 详细设计

本节描述 HCCLang 各模块的内部数据流、lowering 过程和生成机制；面向使用者的函数签名与行为以[架构与接口契约](#架构与接口契约)为准。

### Submission 生命周期与一致性语义

HCCLang 在 lowering 阶段生成这批通信的指令，并发布到 HCCL 队列。在 lowering 之前，每次调用 `submit()` 都会捕获以下快照：

- descriptor 和 group 结构；
- buffer/block 布局；
- stream 配置和 `StreamPolicy`。

pending submission 会在以下操作之前被 lowering：

- `toXML()`；
- `toJSON()`；
- `toAICPU()`；
- `CHECK()`；
- `chunkLocalCopy()`、`chunkLocalReduce()` 等需要与当前 HCCL 指令队列保持顺序、调用时立即追加指令的本地旁路操作；
- `HCCLANG` context 正常退出。

生命周期保证如下：

- submission 后修改原 group、buffer 布局或 policy 对象，不改变已捕获快照；
- 重复导出复用已发布指令，不重复追加；
- lowering 只有完整成功后才发布结果，失败时不发布半成品；
- 已完成 submission 保持有效，失败 submission 保持 pending，直到重试或 program 被丢弃；
- 用户代码抛异常时，context exit 保留原异常，不额外 drain pending submission。

### AICPU 自定义算子生成

#### AICPU lowering 流程

AICPU lowering 将 HCCL 指令转换为以下主要 IR：

- `AicpuProgram`、`AicpuRankProgram`
- `AicpuBufferRef`、`AicpuBufferSpace`
- `AicpuCopyOp`
- channel signal/wait
- thread signal/wait
- 远程操作类型与可选的路由元数据

路由元数据来自 HCCL 指令的可选字段，公开 DSL 生成的指令通常不填充这些字段。`link` 参数应保留为 `None`。模式识别会比较候选描述符的 `link` 值，AICPU lowering 不使用它选择路由。

lowering 和 AICPU 调度器执行以下校验。

- rank、stream 和 thread 映射；
- notify、peer、queue 等资源限制；
- local/remote buffer endpoint 合法性；
- read/write 方向与 remote operation kind；
- reduce operation 与 data type 组合；
- runtime count、buffer extent 和整数溢出；
- remote operation、buffer、stream 和资源组合的合法性。

不支持的 operation、buffer、规约类型或资源组合在生成阶段报错，避免生成已知无效工程。

#### 生成工程

生成工程包括但不限于：

- host 侧算子注册、kernel 加载与 launch 代码；
- per-rank AICPU 指令和 kernel entry；
- kernel metadata/json；
- runtime count 头文件；
- 根目录、host、kernel 和 testcase 的 CMake 配置；
- 示例 runner；
- build/run 脚本。

Python 侧生成工程不要求 HCOMM、设备或 CANN 安装。构建时可通过 `HCCLANG_ASCEND_INSTALL_PATH` 或 `ASCEND_HOME_PATH` 指定 Toolkit，具体依赖以所选 API 的[依赖接口](#依赖接口)说明为准。

#### 运行时元素数

`HCCLANG(logical_count=N)` 记录每 rank DSL 的逻辑基准 count。生成 runner 接受该 count 的正整数倍，buffer offset 与传输长度按相同比例缩放。非法倍数、整数溢出和 buffer 越界会被拒绝。

当 scratch 或 CCL buffer 容量大于逻辑输入大小时，应显式指定 `logical_count`。若省略，AICPU backend 尝试从 user-input 指令范围推导基准值。

### 核心数据结构

1. **Program 与 manager**：`HCCLANG` 管理当前 program，`ProgramManager` 持有 buffer、communication、submission、instruction lowering 等状态。
2. 每个 `BufferLayout` 记录一个 rank 上一个缓冲区的容量和分块。`StaticBufferManager` 校验区间、更新各 rank 的布局，并将逻辑数据块解析为带偏移和长度的 `DataBlock`。
3. **Communication descriptor 与 group**：表达 copy/reduce 通信和组内并发范围，支持反转通信图。
4. **Submission snapshot**：冻结 group、buffer 布局、策略和 program 配置，作为独立或联合调度单元。
5. **HCCL instruction queue**：按 rank 和 queue/stream 组织本地搬运、规约、远端通信和同步指令。
6. **AICPU IR 与 schedule**：表达设备 buffer、remote operation、channel/thread 同步和 per-rank resource plan。
7. **Checker/simulator state**：模拟各 rank buffer 和队列执行，并与 collective reference 比较。

## 测试方案

### 标准测试与包构建

完整测试使用 pytest，而不是仅运行 unittest 子集：

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
python -m build
python -m twine check dist/*
```

### DSL 与 submission 测试

- `buf.range()` 和 `buf.block()` 的参数校验、新旧写法混用及导出结果一致性，以及缓冲区初始化、切分和本地操作。
- `chunkInit()` 拒绝负容量。`chunkSlice()` 拒绝超出声明容量的范围及非法切片参数，失败时保留全部 rank 的既有分块。
- `chunkCopy`、`chunkReduce` descriptor。
- `group(mask, map_fn)` 输入校验和 row-major 行为。
- descriptor ownership、重复 descriptor 和跨 program 拒绝。
- independent/joint submission。
- 提交后修改原对象不影响已提交内容、重复提交、reverse 后再次提交。
- 正常退出 flush、异常退出不 flush。
- lowering 失败不发布半成品。
- `StreamPolicy` 与旧调度选项等价性。
- Duplex 和简单 Ring 的自动识别、联合提交的逐组识别、兼容同址写规约，以及有访问冲突时保留相关组的原调度。

### XML/JSON 与 Checker

- XML/JSON 按 rank、resource mode 和 split mode 导出；
- 导出前自动 flush；
- 重复导出不重复追加指令；
- `CHECK()` 内存验证；
- `Checker` XML 离线验证；
- 集合通信参考结果比对，包括检测错误结果和校验指定 root；
- 拒绝未知 `ref`、缺少 root 以及内存和 XML 检查中的非 `SUM` 规约；
- 拒绝 `split_by_rank` 的非布尔、非兼容字符串取值，以及非法 `resource_mode`。

### AICPU 测试

- HCCL instruction 到 AICPU IR lowering；
- rank/stream/thread/notify/peer schedule；
- 拒绝超出资源限制的调度、非法端点、未知 `api` 及非法 `op_name`、`kernel_name`；
- 同一份 DSL 分别导出 HCOMM 和 legacy910 AICPU 工程，核对各自的内核入口和构建脚本；
- host/kernel 代码生成 contract；
- runtime count 缩放、溢出和 buffer extent；
- XML/JSON 在 AICPU 导出前后保持不变；
- fake SDK C++ 编译；
- 从构建后的 wheel 在源码树外执行公共 API smoke test；
- 两种 API 的 Linux/CANN 原生构建测试，`legacy910` 构建还需匹配的 HCOMM 源码树。

按 API、CANN/HCOMM 版本和设备记录工程生成、原生构建和多 rank 上板正确性结果。实验分支的 legacy910 实测作为参考，开源候选版本的上板结果单独记录。

### 算法回归

运行 `algos/` 下所有默认入口和主要非默认变体，覆盖 AllReduce、AllGather、ReduceScatter、Scatter、All2All 和 Broadcast。记录每个入口的生成结果、Checker 结果和已知失败，避免只列算法名称而没有可复现结果。

## 风险评估

### 潜在风险

- **API 迁移风险**：旧公开入口虽大多保留，但错误拼写和内部名称已删除。
- **Buffer 校验风险**：`BufferSize` 构造时不拒绝负容量，错误会在 `chunkInit()` 建立初始 block 时报告。
- **通信模式识别范围**：lowering 在 Group 内识别 Duplex 和简单 Ring。访问冲突或候选歧义可能使相关传输沿用原调度。
- **全局 program 状态风险**：当前 program 采用进程内全局状态，嵌套、并发线程和重入场景需要限制和测试。
- **格式演进风险**：XML/JSON 和生成工程尚无稳定 schema/version。
- **模拟精度风险**：Checker 只验证集合通信结果，不能等价替代设备功能和性能验证。
- **AICPU 兼容风险**：生成代码受 CANN、HCCL、编译工具链和设备版本影响。
- **Runtime count 风险**：缩放不当可能导致 buffer extent、整数溢出或资源问题。
- **输出目录风险**：重复生成可能覆盖既有产物，需要在文档中明确目录管理方式。
- **依赖风险**：Python 和第三方依赖版本差异可能影响安装和模拟行为。

### 风险应对

- 代码放置在 `cann/hcomm/experimental/eco_system/hcclang`，不纳入 HCOMM 默认构建和发布流程，也不进入 HCCL 默认构建和运行流程。
- 文档以公开 DSL 为主。命名约定和兼容入口分别见[对外接口](#对外接口)和[产物导出](#产物导出)。
- 通过结构测试阻止算法样例重新使用旧版 communication API。
- 在脱离 Alpha 阶段前评估是否在 `BufferSize` 构造时提前拒绝负容量。
- 对 submission、failure atomicity、调度同步和导出不变性建立自动化测试。
- AICPU 在生成阶段执行严格 IR、资源、buffer、route 和规约校验。
- 后续为 XML/JSON 和生成工程增加版本标识与兼容策略。

## 替代方案

### 直接集成到 HCCL 主体代码

优点是与 HCCL 构建、运行和设备环境结合更紧密。缺点是当前 DSL、产物格式和 AICPU backend 仍处于 Alpha 阶段，直接进入主流程会扩大 API、ABI 和维护风险，不利于快速迭代。

### 只提交 DSL、XML/JSON 和 Checker，不提交 AICPU

优点是依赖较少，评审范围更小。缺点是当前仓库已经形成从 DSL 到 AICPU 自定义算子工程的完整路径；移除 AICPU 会使提交内容、文档、示例和测试与实际版本不一致，也无法呈现后端落地能力。

### 只提交算法样例和文档

优点是变更规模小。缺点是缺少 DSL、submission、指令生成、Checker 和 AICPU lowering，社区无法复现完整开发和验证流程。

### 作为独立实验性生态项目引入

本次采用该方案。它能够保持 Python DSL、验证工具和 AICPU 生成链路的完整性，同时通过目录隔离控制对 HCCL 主流程的影响。后续根据 API 稳定性、集成验证结果和社区反馈，再评估是否与 HCCL 主体能力进一步集成。

## 开放问题

以下问题需要在 PR 评审或后续 RFC 中明确：

- HCCLang 的维护人和 Issue/PR 路由；
- XML/JSON 是否增加 schema version 及兼容承诺；
- AICPU 生成工程是否作为稳定公共产物；
- HCOMM 支持的 CANN/HCCL 版本范围；
- HCCLang 当前全局 program 状态对嵌套和多线程使用的约束；
- XML/JSON、Checker 与 HCCL Test、真实 AICPU 执行流程的长期衔接方式。

上述问题不应被笼统标记为“均不影响合入”。PR 评审时应分别标记为本次阻塞项、已接受限制或后续工作，并指定负责人和计划版本。

---

## 评审记录

- 评审状态。方案评审已确认项目归属 `cann/hcomm`。实现目录为 `experimental/eco_system/hcclang/`，RFC 合入结论待定。
- 设计调整。公开 DSL 通过 Group 表达并发传输，提交后由 lowering 逐组识别通信模式。拓扑参数仅保留 `None`，AICPU 生成提供 `hcomm` 和 `legacy910` 两种路径。
- 验证记录。实现候选提交 `7025dc7` 在 Windows 和 Python 3.11.7 上通过 413 项测试及 172 项子测试。两项需要 Linux 的 AICPU 原生构建测试按条件跳过。此前实现提交 `d3f4b94` 的 HCOMM CI 通过了双语配对与许可证检查。[CI #14395](https://gitcode.com/cann/hcomm/actions/runs/eb5bcc791eee460c9675a5d97b7cdabb)
- 风险及后续事项见[风险评估](#风险评估)和[开放问题](#开放问题)。接受结论及对应跟踪 Issue 在评审确认后补充。
