# HcclGetConfig

## 产品支持情况

<!-- npu="960" id1 -->
- Ascend 960DT系列产品：支持
<!-- end id1 -->
<!-- npu="950" id2 -->
- Ascend 950PR&950DT系列产品：支持
<!-- end id2 -->
<!-- npu="A3" id3 -->
- Atlas A3系列产品：支持
<!-- end id3 -->
<!-- npu="910b" id4 -->
- Atlas A2系列产品：支持
<!-- end id4 -->
<!-- npu="310p" id5 -->
- Atlas推理系列产品：支持
<!-- end id5 -->
<!-- npu="910" id6 -->
- Atlas训练系列产品：支持
<!-- end id6 -->

## 功能说明

获取集合通信相关配置。

## 函数原型

```c
HcclResult HcclGetConfig(HcclConfig config, HcclConfigValue *configValue)
```

## 参数说明

| 参数名 | 输入/输出 | 描述 |
| --- | --- | --- |
| config | 输入 | 集合通信配置参数。<br>[HcclConfig](./data_type_definition/HcclConfig.md)类型，当前版本仅支持配置为“HCCL_DETERMINISTIC”。 |
| configValue | 输出 | 获取config中配置的参数的值。<br>请参见[HcclConfigValue](./data_type_definition/HcclConfigValue.md)类型。 |

## 返回值

[HcclResult](./data_type_definition/HcclResult.md)：接口成功返回HCCL_SUCCESS，其他失败。

## 约束说明

本接口返回进程级确定性配置，不用于查询单个通信域的有效配置。如需查询指定通信域的有效配置，请调用[HcclConfigGetInfo](HcclConfigGetInfo.md)。

## 调用示例

```c
// 查询确定性计算开关
HcclConfig config = HCCL_DETERMINISTIC;
union HcclConfigValue configValue;
HcclGetConfig(HCCL_DETERMINISTIC, &configValue);
```
