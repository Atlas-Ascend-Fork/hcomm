# 简介

## 技术背景与价值

随着大语言模型逐步向万卡级集群部署演进，传统的集合通信库面临以下挑战：

- 内置通信算法难以在多样化场景中持续保持较优性能。
- 通算融合趋势下，用户对灵活通信算子编程语义的需求日益凸显。

传统集合通信库封闭的黑盒设计限制了研究者探索新型通信原语，因此，HCCL开放了底层通信能力，提供轻量级通信算子开发接口，实现通信算子全栈可编程性，利于研究者开展通信方案创新。

HCCL通信算子开发接口具备以下关键特性：

- 支持昇腾设备上的多种通信引擎，充分发挥硬件能力。
- 支持多种通信协议，包括：PCIe、HCCS、RoCE、UB。
- 通信平台能力与通信算子开发解耦，支持通信算子独立开发。

## 软件架构

HCCL是CANN的核心组件，为NPU集群提供高性能、高可靠性的通信方案。HCCL向上支持多种AI框架，向下实现多款昇腾AI处理器之间的高效互联，其架构如下图所示。

**图1**  集合通信库软件架构图  
![集合通信库软件架构图](figures/hccl_software_architecture.png)

HCCL包含HCCL集合通信库与HCOMM（Huawei Communication）通信基础库：

- **HCCL集合通信库**：包含内置通信算子和扩展通信算子，提供对外的通信算子接口。
  - 内置通信算子：HCCL提供的基础通信算子，包含集合通信算子和点对点通信算子。
  - 扩展通信算子：用户可以使用HCOMM通信基础库提供的接口自定义扩展通信算子。

- **HCOMM通信基础库**：采用分层解耦的设计思路，将通信能力划分为控制面和数据面两部分。

  - 控制面：提供拓扑信息查询与通信资源管理功能。
  - 数据面：提供本地操作、算子间同步、通信操作等数据搬运和计算功能。

    控制面提供通信资源，数据面提供操作资源的方法，提供的相关接口可以让通信算子开发人员聚焦于业务创新，而无需关注芯片底层复杂的实现细节。

## 支持的产品型号

通信算子自定义开发功能当前支持以下产品：

<!-- npu="960" id1 -->
- Ascend 960DT系列产品
<!-- end id1 -->
- Ascend 950PR&950DT系列产品
- Atlas A3系列产品
- Atlas A2系列产品（针对Atlas A2系列产品，仅支持Atlas 800I A2推理服务器、Atlas 300I A2推理卡、A200I A2 Box异构组件。）

---

## 开发场景选择

通信算子开发不是一条路，而是**职责边界不同**的两条路径。先分清你在哪条路上：

| 你的意图 | 场景 | 一句话边界 |
| --- | --- | --- |
| 用HCOMM API造一个HCCL没有的**新算子**，独立打包，不进内置集合 | [**自定义通信算子开发**](custom_comm_op_dev_intro/README.md) | 造新算子，不碰HCCL本体 |
| 在hccl仓里**扩展内置算子 / 改造算法**，合入主仓、面向全社区 | [**HCCL算子与算法扩展**](hccl_operator_extend/README.md) | 改HCCL本体，走社区流程 |

> **两者的根本区别**：前者不进主仓、独立打包；后者要合入主仓、遵循社区贡献流程。先分清自己在哪条路，再往下走。

---

## 学习路径：从入门到进阶

<div style="display: flex; gap: 20px; margin: 30px 0; flex-wrap: wrap;">

<div style="flex: 1; min-width: 300px; border: 2px solid #e5e7eb; border-radius: 10px; padding: 8px; background: linear-gradient(135deg, #e9edff 0%, #ffffff 100%);">
<h2 style="color: #1a1a1a; margin-top: 0; border-bottom: 2px solid #e5e7eb; padding-bottom: 10px;">🚀 前置准备</h2>
<p style="color: #555; font-size: 14px; line-height: 1.6; min-height: 65px; margin-bottom: 10px;">无论走哪条路径，都先备好环境、建立对通信算子的全景认知。</p>
<div style="margin: 5px 0; padding: 8px; background: #fff; border-left: 3px solid #3b82f6; border-radius: 4px;">
<strong style="color: #1a1a1a;">📖 整体介绍</strong><br/>
<a href="hcc_hcomm_overview.md" style="color: #3b82f6; font-size: 14px;">HCCL与HCOMM系统能力介绍</a> ·
<a href="../architecture/architecture-brief.md" style="color: #3b82f6; font-size: 14px;">HCCL & HCOMM软件架构简介</a>
</div>
<div style="margin: 5px 0; padding: 8px; background: #fff; border-left: 3px solid #3b82f6; border-radius: 4px;">
<strong style="color: #1a1a1a;">🔧 环境准备</strong><br/>
<a href="env_prep.md" style="color: #3b82f6; font-size: 14px;">安装驱动固件与CANN软件包</a>
</div>
<div style="margin: 5px 0; padding: 8px; background: #fff; border-left: 3px solid #3b82f6; border-radius: 4px;">
<strong style="color: #1a1a1a;">📖 编程模型概览</strong><br/>
<a href="prog_models_concepts/_dump_node.md" style="color: #3b82f6; font-size: 14px;">通信引擎、通信模型、拓扑模型、并发模型</a>
</div>
</div>

<div style="flex: 1; min-width: 300px; border: 2px solid #e5e7eb; border-radius: 10px; padding: 8px; background: linear-gradient(135deg, #caeaf8 0%, #ffffff 100%);">
<h2 style="color: #1a1a1a; margin-top: 0; border-bottom: 2px solid #e5e7eb; padding-bottom: 10px;">⚡ 快速上手</h2>
<p style="color: #555; font-size: 14px; line-height: 1.6; min-height: 65px; margin-bottom: 10px;">第一次接触通信算子开发，在最短时间内跑通一个样例。</p>
<div style="margin: 5px 0; padding: 8px; background: #fff; border-left: 3px solid #3b82f6; border-radius: 4px;">
<strong style="color: #1a1a1a;">💻 动手实践</strong><br/>
<a href="aicpu_quick_start.md" style="color: #3b82f6; font-size: 14px;">AI CPU自定义算子开发样例</a> ·
<a href="ccu_quick_start.md" style="color: #3b82f6; font-size: 14px;">CCU自定义算子开发样例</a>
</div>
</div>

<div style="flex: 1; min-width: 300px; border: 2px solid #e5e7eb; border-radius: 10px; padding: 8px; background: linear-gradient(135deg, #eae8fb 0%, #ffffff 100%);">
<h2 style="color: #1a1a1a; margin-top: 0; border-bottom: 2px solid #e5e7eb; padding-bottom: 10px;">🏆 完整开发</h2>
<p style="color: #555; font-size: 14px; line-height: 1.6; min-height: 65px; margin-bottom: 10px;">掌握编程模型后，按场景选择所选路径，从零写出可部署算子。</p>
<div style="margin: 5px 0; padding: 8px; background: #fff; border-left: 3px solid #3b82f6; border-radius: 4px;">
<strong style="color: #1a1a1a;">📚 API参考</strong><br/>
<a href="../api_ref/comm_opdev/README.md" style="color: #3b82f6; font-size: 14px;">通信算子开发API参考</a>
</div>
<div style="margin: 5px 0; padding: 8px; background: #fff; border-left: 3px solid #3b82f6; border-radius: 4px;">
<strong style="color: #1a1a1a;">场景1：自定义通信算子</strong><br/>
<a href="custom_comm_op_dev_intro/README.md" style="color: #3b82f6; font-size: 14px;">引擎选型 + 三引擎完整开发流程</a>
</div>
<div style="margin: 5px 0; padding: 8px; background: #fff; border-left: 3px solid #3b82f6; border-radius: 4px;">
<strong style="color: #1a1a1a;">场景2：HCCL算子与算法扩展</strong><br/>
<a href="hccl_operator_extend/README.md" style="color: #3b82f6; font-size: 14px;">算法Template / Executor / costmodel / 属性注册</a>
</div>
</div>

</div>

<div style="border: 2px solid #e5e7eb; border-radius: 10px; padding: 20px; margin: 30px 0; background: linear-gradient(135deg, #e0e5ff 0%, #ffffff 100%);">
<h2 style="color: #1a1a1a; margin-top: 0; border-bottom: 2px solid #e5e7eb; padding-bottom: 10px;">✅ 验证与调优</h2>
<div style="display: flex; gap: 20px; flex-wrap: wrap; margin-top: 15px;">
<div style="flex: 1; min-width: 200px;">
<a href="npu_test.md" style="display: block; padding: 10px; background: #fff; border-radius: 5px; color: #3b82f6; text-decoration: none; margin-bottom: 10px; font-size: 14px;">✅ 功能验证</a>
</div>
<div style="flex: 1; min-width: 200px;">
<a href="https://gitcode.com/cann/hccl/blob/master/docs/zh/user_guide/perf_analysis/README.md" style="display: block; padding: 10px; background: #fff; border-radius: 5px; color: #3b82f6; text-decoration: none; margin-bottom: 10px; font-size: 14px;">📈 性能分析</a>
</div>
<div style="flex: 1; min-width: 200px;">
<a href="https://gitcode.com/cann/hccl/blob/master/docs/zh/user_guide/fault_diagnosis/README.md" style="display: block; padding: 10px; background: #fff; border-radius: 5px; color: #3b82f6; text-decoration: none; margin-bottom: 10px; font-size: 14px;">🔍 故障诊断</a>
</div>
</div>
</div>
