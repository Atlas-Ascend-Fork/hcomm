# HcclThreadExportToCommEngine

## 产品支持情况

<!-- npu="960" id9 -->
- Ascend 960DT系列产品：支持
<!-- end id9 -->
<!-- npu="950" id1 -->
- Ascend 950PR&950DT系列产品：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- Atlas A3系列产品：支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- Atlas A2系列产品：支持
<!-- end id3 -->
<!-- npu="910" id4 -->
- Atlas训练系列产品：不支持
<!-- end id4 -->
<!-- npu="310p" id5 -->
- Atlas推理系列产品：不支持
<!-- end id5 -->

## 功能说明

将通信域内已申请的通信线程导出到指定通信引擎，返回可在目标通信引擎中直接使用的线程句柄。

## 函数原型

```c
HcclResult HcclThreadExportToCommEngine(HcclComm comm, uint32_t threadNum, const ThreadHandle *threads,
    CommEngine dstCommEngine, ThreadHandle *exportedThreads)
```

## 参数说明

| 参数名 | 输入/输出 | 描述 |
| --- | --- | --- |
| comm | 输入 | 通信域句柄。<br>HcclComm类型的定义可参见[HcclComm](../../../comm_mgr_c/data_type_definition/HcclComm.md)。 |
| threadNum | 输入 | 通信线程数量。 |
| threads | 输入 | 待导出的通信线程句柄数组，长度须与threadNum一致。 |
| dstCommEngine | 输入 | 目标通信引擎类型。<br>CommEngine类型的定义可参见[CommEngine](../../datatype_definition/CommEngine.md)。 |
| exportedThreads | 输出 | 导出的通信线程句柄数组，长度须与threadNum一致。<br>调用成功后，数组元素为可在目标通信引擎中直接使用的线程句柄。 |

## 返回值

[HcclResult](../../../comm_mgr_c/data_type_definition/HcclResult.md)：接口成功返回HCCL_SUCCESS，其他失败。

- `HCCL_E_PTR`：`comm`、`threads`或`exportedThreads`为空指针。
- `HCCL_E_PARA`：`threadNum`或`dstCommEngine`取值非法。
- `HCCL_E_NOT_FOUND`：`threads`中存在未创建、已释放或无法映射到目标引擎的线程句柄。

## 约束说明

1. 返回的通信线程句柄由库内管理，调用者严禁释放。

2. 当前各产品形态支持的CommEngine范围：

   <!-- npu="960" id10 -->
   - Ascend 960DT系列产品：
     - COMM_ENGINE_CPU_TS
     - COMM_ENGINE_AICPU_TS
   <!-- end id10 -->

   <!-- npu="950" id6 -->
   - Ascend 950PR&950DT系列产品：
     - COMM_ENGINE_CPU_TS
     - COMM_ENGINE_AICPU_TS
   <!-- end id6 -->

   <!-- npu="A3" id7 -->
   - Atlas A3系列产品：
     - COMM_ENGINE_CPU_TS
     - COMM_ENGINE_AICPU_TS
   <!-- end id7 -->

   <!-- npu="910b" id8 -->
   - Atlas A2系列产品：
     - COMM_ENGINE_CPU_TS
     - COMM_ENGINE_AICPU_TS
   <!-- end id8 -->

3. comm必须为有效的通信域句柄（由通信域创建接口获得，调用期间保持有效）。禁止传入空指针、野指针或已销毁的句柄。
4. 该接口仅支持THREAD_TYPE_TS（TS类型）通信线程.
5. 同一通信线程重复导出到相同目标引擎时，返回相同的导出线程句柄，不重复创建。
6. 同一ThreadHandle的导出操作需串行调用；不同ThreadHandle的导出操作可并发调用。

## 调用示例

```c
// comm和aicpuThread为已申请的通信域和待导出的通信线程
ThreadHandle threads[1] = {aicpuThread};
ThreadHandle exportedThreads[1];
HcclResult ret = HcclThreadExportToCommEngine(comm, 1, threads, COMM_ENGINE_CPU_TS, exportedThreads);
if (ret != HCCL_SUCCESS) {
    // 错误处理
}
```

更完整的调用示例可参见[HcclThreadAcquire](./HcclThreadAcquire.md)。
