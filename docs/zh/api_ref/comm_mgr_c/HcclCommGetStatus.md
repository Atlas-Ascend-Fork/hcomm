# HcclCommGetStatus

## 产品支持情况

<!-- npu="960" id1 -->
- Ascend 960DT系列产品：支持
<!-- end id1 -->
<!-- npu="950" id2 -->
- Ascend 950PR&950DT系列产品：支持
<!-- end id2 -->
<!-- npu="A3" id3 -->
- Atlas A3系列产品：不支持
<!-- end id3 -->
<!-- npu="910b" id4 -->
- Atlas A2系列产品：不支持
<!-- end id4 -->
<!-- npu="310p" id5 -->
- Atlas推理系列产品：不支持
<!-- end id5 -->
<!-- npu="910" id6 -->
- Atlas训练系列产品：不支持
<!-- end id6 -->

## 功能说明

算子下发时获取通信域状态，判断能否下发算子。

## 函数原型

```c
HcclResult HcclCommGetStatus(const char *commId, HcclCommStatus *status)
```

## 参数说明

| 参数名 | 输入/输出 | 描述 |
| --- | --- | --- |
| commId | 输入 | 通信域名称。<br>const char*类型，最大长度支持128。 |
| status | 输出 | 通信域状态，HcclCommStatus类型的定义可参见[HcclCommStatus](./data_type_definition/HcclCommStatus.md)。 |

## 返回值

[HcclResult](./data_type_definition/HcclResult.md)：接口成功返回HCCL_SUCCESS，其他失败。

## 约束说明

自定义通信算子场景使用。

开启算子重执行时，AI CPU侧可能返回HCCL_SUCCESS，并将status设置为HCCL_COMM_STATUS_OP_RETRYING。调用方应同时检查接口返回值和status，按重执行流程处理该状态。普通新算子下发可等待状态恢复为HCCL_COMM_STATUS_READY后继续。

## 调用示例

```c
HcclComm comm;
char commName[128];
HcclCommStatus commStatus = HCCL_COMM_STATUS_INVALID;

... //创建通信域

HCCLCHECK(HcclGetCommName(comm, commName));
HCCLCHECK(HcclCommGetStatus(commName, &commStatus));
```
