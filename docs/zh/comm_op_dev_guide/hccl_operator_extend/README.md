# HCCL算子与算法扩展

在 **`cann/hccl` 仓库**内扩展内置算子集合、新增或改造通信算法（含算法选择逻辑），合入主仓、面向全社区生效。

- **适用**：要把新能力合入HCCL主仓；或改造现有内置算子/算法选择行为。
- **产出**：合入主仓的PR。

> 与「自定义通信算子开发」的区别：本场景改的是 **HCCL本体**（内置算子、算法、选择逻辑），要遵循hccl仓的分层约束与社区贡献流程；前者用HCOMM API造独立算子，不进主仓。
> 在深入本文之前，建议先了解HCCL与HCOMM的整体定位与系统能力，见 [多卡协同通信底座｜HCCL与HCOMM系统能力介绍](../hcc_hcomm_overview.md)。

## 新增算法：Template与Executor

### HCCL新增算法流程简介

新增一个算法可以分成几个部分：**一个template、一套costmodel、一份算法属性、一次executor注册**。下面按实现依赖从底往上讲：template是地基，executor做编排，注册机制把两者打包成selector可见的“算法名”，属性声明它的使用限制，costmodel让selector估得出它的耗时。

### template：一个“通信步骤”的设备侧封装

**template是什么**：把一次通信按拓扑切成几段，每段就是一个template。单机mesh直连是 `InsTempxxxMesh1D`，跨机NHR是 `InsTempxxxNHR`，一个Sequence算法 = intra一段mesh + inter一段NHR，两个template串起来。它封装的是“这一段怎么算资源、怎么切数据、怎么下发kernel”，是设备侧执行的最小编排单元。

**在流程中的环节**：executor `Orchestrate` 算好每轮loop的buff/offset之后，调用template的 `KernelRun` 下发；`CalcRes` 阶段（算channel/thread/buffer资源）也发生在template里。**注意它没有独立的运行期注册表**——template是executor注册宏的C++ 模板参数，编译期就绑定了，selector全程感知不到它，只知道算法名。

**写什么**：

| 函数 | 干什么 |
| --- | --- |
| CalcRes | 算本段需要资源数量 |
| KernelRun | 核心：具体的通信步骤 |
| CalcCostCoeff（静态） | 预估本段的通信耗时 |

### executor：编排层

**executor是什么**：编排层。决定用哪些template、按什么顺序跑、每段用哪级拓扑的子通信域。如果说template是积木块，executor层做的事情就是把不同积木拼接起来，并加上不同积木之间的同步关系，用来将算法名和通信任务编排联系起来。

**写什么**：

| 函数 | 干什么 | 典型实现 |
| --- | --- | --- |
| CalcAlgHierarchyInfoV2 | 拓扑匹配（纯虚） | 一行：topoMatch.MatchTopo(...) |
| CalcRes | 算资源 | 调用template的资源计算函数 |
| CalcCostCoeff | 耗时估算 | 调用template的CalcCostCoeffParam |
| GetAlgNetMeta | 段元信息 | 填netTypes/dataRatios/聚合方式（见costmodel一节） |
| Orchestrate | 数据面执行 | 设channels/threads，按loop编排调模板KernelRun |

### 算法的注册机制：把template和executor打包成“算法名”

**在哪注册**：executor的 `.cc` 文件末尾：

```cpp
REGISTER_EXEC_V2(HcclCMDType::HCCL_CMD_ALLREDUCE, AicpuAllReduceSoleMeshOneShot,
                 InsV2AllReduceSoleExecutor, TopoMatchOneLevel, InsTempAllReduceMesh1DOneShot);
```

宏会同时干两件事：往executor工厂表注册 `(opType, 算法名)`，并把算法名连同template类名清单登记进全局清单 `AllAlgos`（selector的候选池）。**注册即入池，selector流水线本身零改动。**

**算法名的命名规则**：注册名 = `Engine·Op·Com·Algo` 四段驼峰拼接，四段词元全部来自这四个映射函数（定义于 `src/common/alg_parse.cc`）各自返回的映射表（`EngineTypes()` / `OpTypes()` / `ExecutorTypes()` / `AlgoTypes()`，均为 `std::map<std::string, std::string>`，key小写、value驼峰）：

| 段 | 词元映射函数 | 取值示例（key → 驼峰value） |
| --- | --- | --- |
| Engine | `EngineTypes()` | aicpu→Aicpu / aiv→Aiv / aivurma→AivUrma / dpu→Dpu / ccums→CcuMS / ccusched→CcuSched |
| Op | `OpTypes()` | allreduce→AllReduce / allgather→AllGather / broadcast→Broadcast ... |
| Com（编排） | `ExecutorTypes()` | sole→Sole / sequence→Sequence / parallel→Parallel / pipeline→PipeLine / concur→Concur / strictordered→StrictOrdered |
| Algo（算法） | `AlgoTypes()` | mesh→Mesh / nhr→NHR / hd→HD / meshoneshot→MeshOneShot ... |

### 算法的属性注册机制：算法的“准入条件”

算法属性除了描述算法自身的使用限制（支持什么拓扑、支持什么数据类型、能不能inplace），主要是给**算法选择器**用的。

```text
注册表全量算法 AllAlgos
  → 按 HCCL_OP_EXPANSION_MODE 过滤引擎
  → 属性过滤：topo 匹配 + op 匹配        ← REGISTER_ALG_ATTRS 声明的东西在这里生效
  → 逐算法调 executor->CalcCostCoeff 标定
  → 生成 cost table，HCCL_ALGO 优先级收敛（正向指定跳过 customCheck）
  → topoPriority 排他
  → SelectMinCost：按当次 dataSize 算总耗时，取最小
```

也就是说：**注册让算法进候选池，属性决定它过不过滤，costmodel决定它的耗时有没有竞争力。**

**写什么**：在executor `.cc` 末尾（注册宏旁边）用 `REGISTER_ALG_ATTRS` 声明，本质是填一张属性表（宏定义见 `alg_attrs_registry.h`，字段全表见 `alg_attrs.h`）：

```cpp
REGISTER_ALG_ATTRS(AicpuAllGatherSoleNHR,
    topo.isSupportLevel1Nhr = true;
    topo.supportLevel0Topos = LEVEL0_TOPO_MESH_1D | LEVEL0_TOPO_MESH_1D_CLOS;
    op.isSupportInplace = false;
    op.unsupportedDataTypes = {HCCL_DATA_TYPE_INT8, HCCL_DATA_TYPE_FP64};
    topo.topoCustomCheck = [](...) { return ...; }; // 软策略：特殊组网下的去留
    op.opPriorityCheck  = [](...) { return ...; }); // 满足条件时优先选中
```

### costmodel的计算方式：让selector估得出你算法的耗时

**为什么需要**：selector靠估算耗时来选算法，耗时估算就是costmodel。它是一个线性时间模型：

```text
单段耗时  t = (A/util + B) × dataSize + C
算法总耗时 cost = max( Σ各组段耗时 , ΣD )        # 各组按 SUM 或 MAX 聚合
```

四个系数的物理含义：

- **A —— 跨卡传输斜率**（秒/字节）：数据走网络的时间随数据量的增长趋势，会被UB带宽利用率 `util` 折损（按netType + 传输块大小查实测表）；
- **B —— 本地传输斜率**（秒/字节）：host/UB内拷贝和规约的时间，不受util影响；
- **C —— 常数时延**：用来描述静态时延；
- **D —— aicpu展开开销**：用来描述aicpu展开耗时，一般和task数量成正比。非aicpu模式此项为0。

**一般怎么算**：不用自己拍数，`CostModelManager` 提供了一组标定好的原语，在模板的静态 `CalcCostCoeff` 里组合它们。以 `InsTempAllReduceMesh1DOneShot` 为例，核心逻辑如下（为便于说明有删减）：

```cpp
// 省略：portNum / kernelNum / taskNum 的推导，见源码
// 超出支持规模，返回空 → 该算法本轮不参选（规模门槛就这么设）
if (param.rankSize > 8) { return {}; }
float n = param.dataRatio * param.rankSize;         // 单卡实际要传输的数据份数
CostModelManager::Global()->CalcMeshParam(n, netType, portNum, rankSize, A, isPod);
//   → A = n × (rankSize-1) / (portNum × 跨卡带宽)   CLOS；1D mesh 则 A = n/带宽
CostModelManager::Global()->CalcLocalCopyParams(n, engine, B1);     // → B1 = n/本地拷贝带宽
CostModelManager::Global()->CalcLocalReduceParams(n, engine, B2);   // → B2 = n/本地规约带宽
B = B1 + (rankSize - 1) * B2;                       // 有几份规约就叠几份
CostModelManager::Global()->CalcLatencyParams(kernelNum, engine, C);  // → C = 2μs × kernelNum
CostModelManager::Global()->CalcLaunchParams(taskNum, engine, D);     // → D = 0.5μs × taskNum
return {{A, B, C, D}};
```

**多段怎么办**：返回 `vector<CostModelParam>`，一段一个条目；同时在executor的 `GetAlgNetMeta` 里声明每段的 `netTypes`（查util用）、`dataRatios`、`groupSizes` 和组内/组间聚合方式（SUM串行 / MAX并行段取最长）——这就是“sequence两段求和、parallel并行取max”在costmodel里的表达。selector的 `CalcAlgCost` 按这些元信息把所有段组装成总耗时。

## 完整示例：以 AicpuAllGatherSequenceNHRRHD 为例

目标算法 `AicpuAllGatherSequenceNHRRHD`，按注册机制一节的规则拆解：Engine=Aicpu、Op=AllGather、Com=Sequence（两段串行）、Algo=NHR+RHD。为演示「新增一个算法」的完整流程，下面以 RHD template 为例，**假设当前仓内还没有这个 template**，走一遍从零新增的完整过程。

**1. 新增InsTempAllGatherRHD**

- 假设 RHD 尚未登记词元，对主干是全新算法类别，需要先做词元登记：`AlgoType` 枚举末尾追加 `RHD`（追加在末尾保持既有枚举值不变），`AlgoTypes()` 登记 `{"rhd","RHD"}`，`GetAlgoNameToTypeMap()` 登记 `{"RHD", AlgoType::RHD}`——两张表都要登记，`ParseAlgName` 解析算法名时读的是后者，只改 `AlgoTypes()` 会引用不到；
- 新建 `ins_temp_all_gather_rhd.h/.cc`，类 `InsTempAllGatherRHD` 继承 `InsAlgTemplateBase`；
- 按template一节的表格实现三个函数：`CalcRes`（按log2(N) 步 + PRE/POST相位推channel/thread/buffer规格）、`KernelRun`（每步与对端交换折半区间的数据、步长逐步倍增；前 2r 个 rank（r = p − 2^⌊log₂p⌋）的非均衡区段增加在PRE/POST阶段的前处理）、`CalcCostCoeff`（见第2步）；

**2. 给RHD template写costmodel**

RHD没有2的幂要求，任意rankSize都可参选，超限门槛只剩最小规模判断：

```cpp
// 省略：portNum / kernelNum / taskNum 的推导，见源码
if (param.rankSize < 2) {
    return {};                                        // 不足 2 卡不参选（超限返回空的机制就设在这）
}
float n = param.dataRatio * param.rankSize;
CostModelManager::Global()->CalcMeshParam(n, param.netType, portNum, param.rankSize, A, param.isPod);
CostModelManager::Global()->CalcLocalCopyParams(n, EngineType::AICPU, B);
// RHD 主体 log2(N) 步 + PRE/POST 相位，kernelNum/taskNum 按步数量级放大
CostModelManager::Global()->CalcLatencyParams(kernelNum, EngineType::AICPU, C);
CostModelManager::Global()->CalcLaunchParams(taskNum, EngineType::AICPU, D);
return {{A, B, C, D}};
```

**3. 注册 + 声明属性**

在 `ins_v2_all_gather_sequence_executor_aicpu.cc` 尾部追加：

```cpp
REGISTER_EXECUTOR_BY_TWO_TEMPS(
    HcclCMDType::HCCL_CMD_ALLGATHER, AicpuAllGatherSequenceNHRRHD, InsV2AllGatherSequenceExecutorAicpu,
    TopoMatchTwoLevel, InsTempAllGatherNHR, InsTempAllGatherRHD);
REGISTER_ALG_ATTRS(AicpuAllGatherSequenceNHRRHD,
    topo.maxTopoLevelNum = 2;
    topo.isSupportLevel1Nhr = true;
    // 视场景补 topo/op 字段
);
```

executor侧零新增：Aicpu 的 Sequence 编排器 `InsV2AllGatherSequenceExecutorAicpu` 已有，直接把两个template当模板参数填进去；executor的 `.cc` 已在CMake列表里，也不动。

### 验证

```bash
export HCCL_ALGO="allgather:sequence{level0=nhr,level1=rhd}"
```

跑一轮AllGather后在日志里确认该算法被正向指定选中；没被选中看 `LogAlgoNotMatchDetails`——它按“引擎→topo→executor→op”四层打印被过滤的原因，是属性写漏了还是cost系数给大了，一眼可辨。若希望RHD默认不参与自动选路、仅显式配置时启用（默认选路零变化），学Reduce侧RHD注册的做法：`topo.topoCustomCheck` 恒返回false，配合HCCL_ALGO正向指定跳过软检查的机制。

## 扩展开发流程总结

一句话串联：**template负责“一段通信怎么跑”，costmodel负责估算这段的耗时，算法属性负责描述使用限制并供选择器做准入过滤，executor注册把三者打包成一个算法名交给selector**。

| # | 步骤 | 做什么 | 产出 |
| --- | --- | --- | --- |
| 1 | 理解架构与分层约束 | 明确改动落在哪一层、哪个模块（参考 [HCCL & HCOMM软件架构简介](../../architecture/architecture-brief.md)） | 改动方案 |
| 2 | 盘点家底 | 梳理现有template / executor / 算法名，判断哪些可复用、哪些需新增 | 复用与新增清单 |
| 3 | 新增Template | 新建模板类，实现CalcRes / KernelRun / CalcCostCoeff | 算法模板 |
| 4 | 写CostModel | 组合CostModelManager原语算耗时 | 耗时模型 |
| 5 | 注册 + 声明属性 | REGISTER_EXEC注册算法名、REGISTER_ALG_ATTRS声明准入条件；构建 + HCCL_ALGO正向指定验证 | 可合入实现 |
| 6 | 提交PR并响应检视 | 走CONTRIBUTING流程 | 合入的PR |

## 配套资源

- **代码仓**：[HCOMM](https://gitcode.com/cann/hcomm) · [HCCL](https://gitcode.com/cann/hccl)
- **贡献流程**：[CONTRIBUTING](../../../../CONTRIBUTING.md) · [AGENTS.md约束](../../../../AGENTS.md)
