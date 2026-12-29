# HCCL与HCOMM系统能力介绍

多张NPU协同工作，离不开通信。一次AllReduce梯度同步、一轮权重更新，卡与卡之间都要交换数据、汇总结果；面对具体业务，开发者也会关注如何组合通信资源、数据操作与同步，扩展适合场景的通信能力。

HCCL与HCOMM共同构成CANN通信软件栈中的重要部分——HCCL是集合通信算子的统一入口，其内置算子基于HCOMM提供的域管理、基础通信资源与操作实现；HCOMM（Huawei Communication）将昇腾通信相关能力抽象为可复用的接口，提供通信域管理、拓扑信息、基础通信资源与操作能力，同时也是可直接使用的独立能力层。**本文重点介绍HCOMM：先了解它是什么、能做什么、谁适合使用，再逐步看懂其通信抽象。**

先记住一条选型口诀：调现成集合通信算子，优先用HCCL；要自己组织通信资源与通信原语，则来了解HCOMM。

![HCCL与HCOMM在CANN通信软件栈中的关系](figures/hccl_hcomm_architecture.drawio.svg)

## 从整体看HCCL与HCOMM

一次集合通信由HCCL集合通信算子提供算子入口、完成算法选择与执行组织：选择器根据集群拓扑和硬件形态挑出合适的算法，Executor是集合通信算法的具体代码实现，可组合多个Template，最底层的Template负责任务编排，直接调用HCOMM的基础通信API。对于需要扩展通信逻辑的开发者，HCOMM也提供面向通信资源与原语的接口，不只服务于HCCL内置的集合通信路径。

![集合通信算法的组成：Executor与Template](figures/executor_template_relation.drawio.svg)

HCOMM向下依赖CANN Runtime、Driver以及相应的通信设备和执行引擎；具体能使用的资源、协议和操作由目标芯片及软件版本决定。向上，集合通信域管理能力面向集合通信域与拓扑资源的组织，Base Comm面向更通用的基础资源和通信原语抽象。

![HCOMM为HCCL与扩展通信开发提供基础能力](figures/hcomm_internal_modules.drawio.svg)

HCOMM对上不仅支持HCCL，也支持自定义通信算子：通算融合、单边通信等场景，都可以在HCOMM的基础通信能力之上构建（具体能力以目标芯片及CANN版本为准）——上图中“自定义通信算子”正是这条路径。

为什么要单独一层HCOMM？它解决三个问题：

- **自定义算子/算法开发**：无需fork HCCL，也能写自己的通信算子；
- **业务与底层解耦**：上层换算法，不牵动底层资源管理；
- **屏蔽硬件差异**：一套接口适配不同芯片与通信引擎。

如果你是以下开发者，HCOMM正为你提供这些能力：

- **AI框架或通信软件适配开发者**：需要创建、管理通信域，查询拓扑或获取集合通信资源；
- **通信算子开发者**：需要编排本地操作、远端读写、规约与同步，扩展通信逻辑；
- **通信库及CCU（集合通信加速单元，一种通信引擎）开发者**：需要直接使用基础通信资源、通信原语或CCU实例能力。

## 集合通信域管理：组织通信参与者与拓扑资源

集合通信需要先明确“哪些Rank在同一个通信域中”“这些Rank的拓扑关系是什么”以及“上层操作需要哪些资源”。HCOMM的集合通信域管理部分围绕这些问题提供接口：通信域（Communicator）确定参与通信的Rank及其归属，RankGraph描述通信成员及连接拓扑，相关资源接口供集合通信原语按需获取。

**通信域（Communicator）** 管理域内参与者信息；**RankGraph** 以图结构描述Rank之间的拓扑关系，并提供层级、实例和连接信息查询。它们帮助上层算法了解通信成员和拓扑，不代表具体数据通道已经建立。

| 接口类别 | 主要接口示例 |
| --- | --- |
| 通信域 / Communicator | `HcclCommInitClusterInfo`、`HcclCommDestroy`、`HcclGetRankSize`、`HcclGetRankId`（`hccl/hccl_comm.h`） |
| RankGraph / 拓扑查询 | `HcclRankGraphGetLayers`、`HcclRankGraphGetRanksByLayer`、`HcclRankGraphGetLinks`（`hccl/hccl_rank_graph.h`） |
| 集合通信资源 | `HcclThreadAcquire`、`HcclChannelAcquire`、HCCL Buffer获取等（`hccl/hccl_res.h`、`hccl/hccl_channel.h`） |

创建和管理通信域、查询拓扑、获取所需资源，从相应的对外接口开始查阅。

## Base Comm：提供通用通信资源与操作

Base Comm是HCOMM的基础通信模块，封装底层硬件与协议，为上层提供统一的通信抽象。它不负责具体业务算法，而是提供可复用的资源管理和通信原语，使通信算子或通信库能够按需要组织读写、规约和同步。

### 基础资源接口

Endpoint、Channel、CommMem和Thread是理解基础资源接口的几个入口。Endpoint描述通信端点；Channel建立本端与远端端点之间的通道；CommMem描述可由通信端点访问的注册内存；Thread提供组织通信任务的执行上下文——你在PyTorch里调AllReduce时传进去的那个stream，到HCOMM里就是一条Thread。Thread与CCU实例（ccu instance）同属通信引擎的主要资源：CCU本身是一种通信引擎，HCOMM在软件侧将它抽象为CCU实例，实例资源申请类接口如 `HcommCcuInsCreate`（具体开放范围以目标芯片及CANN版本为准）。

| 接口类别 | 主要接口示例 |
| --- | --- |
| Endpoint | `HcommEndpointCreate`、`HcommEndpointDestroy` 等（`hcomm_res.h`） |
| 通信内存 / CommMem | `HcommMemReg`、`HcommMemUnreg`、`HcommMemExport` / `HcommMemImport` 等（`hcomm_res.h`） |
| Thread资源 | `HcommThreadAlloc`、`HcommThreadFree` 等（`hcomm_res.h`） |
| CCU实例资源 | `HcommCcuInsCreate` 等CCU实例资源申请与任务启动接口（`ccu/ccu_res.h`、`ccu/ccu_launch.h`） |
| Channel | `HcommChannelCreate`、`HcommChannelDestroy`、配置及查询接口（`hcomm_channel.h`） |

### 通信原语与同步接口

资源准备好后，可通过通信原语执行数据操作，并通过Notify协调操作顺序。接口示例包括本地Copy / Reduce、远端Read / Write，以及Thread或Channel上的通知与等待。

| 接口类别 | 主要接口示例 |
| --- | --- |
| 本地操作 | `HcommLocalCopyOnThread`、`HcommLocalReduceOnThread`（`hcomm_primitives.h`） |
| 远端Write | `HcommWriteOnThread`、`HcommWriteReduceOnThread` 及带同步的 `HcommWriteWithNotifyOnThread` 等变体（`hcomm_primitives.h`） |
| 远端Read | `HcommReadOnThread`、`HcommReadReduceOnThread` 等变体（`hcomm_primitives.h`） |
| Notify / 同步 | `HcommThreadNotifyRecordOnThread` / `HcommThreadNotifyWaitOnThread`、`HcommChannelNotifyRecordOnThread` / `HcommChannelNotifyWaitOnThread`（`hcomm_primitives.h`） |

## HCOMM内部组成

从模块视角看，HCOMM包含面向集合通信的域管理部分，以及提供底层资源和原语能力的Base Comm；域管理部分提供通信域、拓扑管理、资源管理以及DFX、配置管理能力。下方全景图可作为模块与对象的索引，帮助把前面的接口类别放回架构中理解。图中具体标注仅作概念参考，接口类别以当前公开头文件为准。

![HCOMM内部模块与主要通信抽象对象](figures/hcomm_comm_engine_detail.drawio.svg)

## 深入理解HCOMM的通信抽象

本节面向希望进一步阅读接口和代码的读者，各对象可对照下图与概念表阅读。

![HCOMM通信抽象的对象关系](figures/comm_abstraction_objects.drawio.svg)

| 概念 | 中文名称 | 含义与关系 |
| --- | --- | --- |
| **Communicator** | 通信域 | 确定参与通信的Rank，并关联相应拓扑和资源信息。 |
| **RankGraph** | 集合通信拓扑 | 描述通信域内Rank的连接关系；回答“谁与谁如何连接”，但本身不是实际通信通道。 |
| **Endpoint** | 通信设备 | 通信实体上的逻辑通信端点，包含通信所需的设备、协议或地址信息；Channel基于本端与远端Endpoint建立。 |
| **Channel** | 通信通道 | 本端与远端Endpoint之间的通信通道，可承载远端读写以及相关同步操作。 |
| **CommMem** | 通信内存 | 注册到通信体系、可被相应Endpoint访问的内存对象，为通信原语提供可访问的数据区域。 |
| **CommEngine / Thread** | 通信引擎 / 通信线程 | CommEngine提供通信任务的执行载体；Thread是任务执行上下文，可组织本地操作、远端读写与同步等通信原语。 |
| **Notify** | 同步信号 | 通知与等待类同步原语，用于协调Thread之间或Channel两端操作的先后关系。 |

更多并发模型与通信原语的细节，可查阅文末延伸阅读中的软件架构简介与通信算子开发指南。

## 如何开始

按诉求选入口：查拓扑看通信域与集合通信拓扑，管资源生命周期看Endpoint、Channel、CommMem、Thread，做数据操作与同步看Copy、Read、Write、Reduce、Notify；比如要把远端Read与本地处理衔接，可查阅对应版本的Read、本地操作和Notify接口，再按算法顺序组合。资料入口见文末延伸阅读；接口名称、参数与调用约束以目标版本公开头文件和文档为准。

## 总结

HCOMM把昇腾通信相关能力抽象为可复用的接口，一次完整的通信可以理解为：**先通过通信域与RankGraph了解参与者和拓扑，再使用Endpoint、Channel与CommMem准备通信资源，由CommEngine / Thread组织操作，并用Notify协调执行顺序**（这是帮助理解概念的路径，不意味着所有场景都必须按完全相同的API顺序调用）。

## 延伸阅读

- **软件架构简介**：[HCCL & HCOMM软件架构简介](../architecture/architecture-brief.md)
- **通信算子开发指南**：[通信算子开发指南](README.md)
