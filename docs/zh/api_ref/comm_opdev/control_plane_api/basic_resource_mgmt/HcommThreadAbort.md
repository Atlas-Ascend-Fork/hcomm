# HcommThreadAbort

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

中止Host CPU线程当前正在执行的任务，并清空其任务队列，线程本身继续服务后续提交的任务。

## 函数原型

```c
HcommResult HcommThreadAbort(ThreadHandle thread, uint32_t timeout)
```

## 参数说明

| 参数名 | 输入/输出 | 描述 |
| --- | --- | --- |
| thread | 输入 | 通信线程句柄，须为Host CPU线程（`THREAD_TYPE_CPU`），可通过[HcclThreadAcquireWithConfig](../comms_domain_resource_mgmt/HcclThreadAcquireWithConfig.md)接口申请；传入其他类型线程返回`HCOMM_E_NOT_SUPPORT`。<br>ThreadHandle类型的定义可参见[ThreadHandle](../../datatype_definition/ThreadHandle.md)。 |
| timeout | 输入 | 等待中止回执的超时时间，单位：毫秒。<br>  - 0：表示不设上限，一直等待。<br>  - >0：配置的具体超时时间。<br> |

## 返回值

HcommResult：接口成功返回0，其他失败。

## 约束说明

- 同一个`ThreadHandle`不支持多线程并发访问。

## 调用示例

```c
// 通信域句柄
HcclComm comm;
// Host CPU线程须使用COMM_ENGINE_AICPU引擎
CommEngine engine = COMM_ENGINE_AICPU;
uint32_t threadNum = 1;
ThreadConfig configs[1];
ThreadConfigInit(configs, threadNum);
configs[0].notifyNumPerThread = 2;
ThreadHandle threads[1];
HcclThreadAcquireWithConfig(comm, engine, threadNum, THREAD_TYPE_CPU, configs, threads);

// 向该线程提交数据面任务

// 中止当前任务并清空任务队列，最多等待5000ms中止回执
HcommResult ret = HcommThreadAbort(threads[0], 5000);
```
