# HcclCommUnsetMemoryRange

> [!NOTE]说明
> 本接口为试用接口，后续可能存在变更，暂不支持应用于生产环境。

## 产品支持情况

<!-- npu="960" id1 -->
- Ascend 960DT系列产品：不支持
<!-- end id1 -->
<!-- npu="950" id2 -->
- Ascend 950PR&950DT系列产品：不支持
<!-- end id2 -->
<!-- npu="A3" id3 -->
- Atlas A3系列产品：支持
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

该接口用于通知HCCL通信域取消使用预留的虚拟内存。

## 函数原型

```c
HcclResult HcclCommUnsetMemoryRange(HcclComm comm, void *baseVirPtr)
```

## 参数说明

| 参数名 | 输入/输出 | 描述 |
| --- | --- | --- |
| comm | 输入 | HCCL通信域，建议使用Server内最大的通信域，即覆盖最大卡数的通信域。 |
| baseVirPtr | 输入 | 预留的虚拟内存基地址。<br>指定的基地址需已成功执行[HcclCommSetMemoryRange](HcclCommSetMemoryRange.md)，否则会报错。 |

## 返回值

[HcclResult](./data_type_definition/HcclResult.md)：接口成功返回HCCL_SUCCESS，其他失败。

## 约束说明

如果本虚拟地址空间内仍存在激活的内存，此接口会执行失败。

- comm必须为有效的通信域句柄（由通信域创建接口获得，调用期间保持有效）。禁止传入空指针、野指针或已销毁的句柄。

## 调用示例

```c
// 假设已通过HcclCommSetMemoryRange设置了虚拟内存范围
// baseVirPtr为HcclCommSetMemoryRange传入的虚拟内存基地址

// 确保该地址范围内所有已激活的内存均已反激活
// HcclCommDeactivateCommMemory(hcclComm, activatedVirPtr);

// 取消预留的虚拟内存
HcclCommUnsetMemoryRange(hcclComm, baseVirPtr);
```
