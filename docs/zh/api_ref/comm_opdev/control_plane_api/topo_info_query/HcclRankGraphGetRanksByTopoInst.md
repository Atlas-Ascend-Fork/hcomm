# HcclRankGraphGetRanksByTopoInst

## 产品支持情况

<!-- npu="960" id6 -->
- Ascend 960DT系列产品：支持
<!-- end id6 -->
<!-- npu="950" id1 -->
- Ascend 950PR&950DT系列产品：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- Atlas A3系列产品：不支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- Atlas A2系列产品：不支持
<!-- end id3 -->
<!-- npu="910" id4 -->
- Atlas训练系列产品：不支持
<!-- end id4 -->
<!-- npu="310p" id5 -->
- Atlas推理系列产品：不支持
<!-- end id5 -->

## 功能说明

给定通信域和拓扑层级编号，查询当前rank对应的指定拓扑实例中包含的rank信息。

## 函数原型

```c
HcclResult HcclRankGraphGetRanksByTopoInst(HcclComm comm, uint32_t netLayer, uint32_t topoInstId, uint32_t **ranks, uint32_t *rankNum)
```

## 参数说明

| 参数名 | 输入/输出 | 描述 |
| --- | --- | --- |
| comm | 输入 | 通信域。<br>HcclComm类型的定义如下：<br>typedef void *HcclComm; |
| netLayer | 输入 | 拓扑层级编号。 |
| topoInstId | 输入 | 拓扑实例ID。（拓扑文件中存在的） |
| ranks | 输出 | 对应拓扑实例中包含的rank列表。 |
| rankNum | 输出 | 列表数量。 |

## 返回值

[HcclResult](../../../comm_mgr_c/data_type_definition/HcclResult.md)：接口成功返回HCCL_SUCCESS，其他失败。

## 约束说明

- 启用虚拟分组且查询层存在虚拟分组时，仅返回指定拓扑实例与当前rank所在虚拟分组的成员交集。交集为空时返回HCCL_E_NOT_FOUND，调用者应先检查返回码再使用输出参数。
<!-- npu="960,950" id7 -->
- 针对如下产品，配置选层后，查询被禁用层（包括`netLayer=0`）返回`HCCL_E_PARA`，不会用保留的本地分组成员替代该层拓扑实例的成员：
  <!-- npu="960" id8 -->
  - Ascend 960DT系列产品
  <!-- end id8 -->
  <!-- npu="950" id9 -->
  - Ascend 950PR&950DT系列产品
  <!-- end id9 -->
<!-- end id7 -->
- 返回的内存由库内管理，调用者严禁释放。
- 返回结果为通信域内按参数缓存的只读数据。每次调用返回的结果不再变化；同一通信域内后续调用（无论参数是否相同）不会使已返回的结果失效。各通信域独立缓存，互不影响。
- comm必须为有效的通信域句柄（由通信域创建接口获得，调用期间保持有效）。禁止传入空指针、野指针或已销毁的句柄。
- 指针仅在快照恢复重建或通信域销毁时失效，且快照恢复/销毁不得与查询并发。
- 不得修改返回的内存；跨线程使用前无需深拷贝。
<!-- npu="960,950" id10 -->
- 线程安全：针对如下产品，同一通信域多线程并发调用本接口是安全的：
  <!-- npu="960" id11 -->
  - Ascend 960DT系列产品
  <!-- end id11 -->
  <!-- npu="950" id12 -->
  - Ascend 950PR&950DT系列产品
  <!-- end id12 -->
<!-- end id10 -->
- 线程安全：Atlas A2系列与Atlas A3系列产品不支持多线程并发调用。
- 通信域销毁（HcclCommDestroy）不得与本接口并发，销毁前须确保所有查询线程已结束对该通信域的所有调用。

## 调用示例

```c
 //8卡通信域，同一个8p Mesh
HcclComm comm;
uint32_t netLayer = 0;
uint32_t topoInstId = 0;
uint32_t *ranks;
uint32_t rankNum;
HcclRankGraphGetRanksByTopoInst(comm, netLayer, topoInstId, &ranks, &rankNum);
 // ranks = [0,1,2,…,7],  rankNum=8
```
