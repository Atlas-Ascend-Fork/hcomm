# HcclRankGraphGetTopoType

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

给定通信域和拓扑层级编号，查询当前rank在指定拓扑实例中对应的拓扑类型。

## 函数原型

```c
HcclResult HcclRankGraphGetTopoType(HcclComm comm, uint32_t netLayer, uint32_t topoInstId, CommTopo *topoType)
```

## 参数说明

| 参数名 | 输入/输出 | 描述 |
| --- | --- | --- |
| comm | 输入 | 通信域。<br>HcclComm类型的定义如下：<br>typedef void *HcclComm; |
| netLayer | 输入 | 拓扑层级编号。 |
| topoInstId | 输入 | 拓扑实例ID。 |
| topoType | 输出 | 拓扑类型。<br>CommTopo类型的定义请参见[CommTopo](../../datatype_definition/CommTopo.md)。 |

## 返回值

[HcclResult](../../../comm_mgr_c/data_type_definition/HcclResult.md)：接口成功返回HCCL_SUCCESS，其他失败。

## 约束说明

<!-- npu="960,950" id7 -->
- 针对如下产品，配置选层后，查询被禁用层（包括`netLayer=0`）返回`HCCL_E_PARA`；保留本地分组信息不代表该层拓扑实例及其类型仍可查询：
  <!-- npu="960" id8 -->
  - Ascend 960DT系列产品
  <!-- end id8 -->
  <!-- npu="950" id9 -->
  - Ascend 950PR&950DT系列产品
  <!-- end id9 -->
<!-- end id7 -->
- comm必须为有效的通信域句柄（由通信域创建接口获得，调用期间保持有效）。禁止传入空指针、野指针或已销毁的句柄。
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
- 通信域销毁（HcclCommDestroy）不得与本接口并发。

## 调用示例

```c
HcclComm comm;
CommTopo topoType;
HcclRankGraphGetTopoType(comm, 0, 0, &topoType); // topoType=1 (1DMesh)
```
