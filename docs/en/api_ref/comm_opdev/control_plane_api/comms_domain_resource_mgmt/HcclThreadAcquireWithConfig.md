# HcclThreadAcquireWithConfig

<!-- md-trans-meta sourceCommit=ff859314160f3be24b3f7cae496a84dacac33697 translatedAt=2026-12-07T11:42:41.879Z pushedAt=2026-12-18T03:12:45.345Z nl=2 -->

## Supported Products

<!-- npu="950" id1 -->
- Ascend 950PR&950DT products: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- Atlas A3 products: Supported
<!-- end id2 -->
<!-- npu="910b" id3 -->
- Atlas A2 products: Supported
<!-- end id3 -->
<!-- npu="910" id4 -->
- Atlas training products: Not supported
<!-- end id4 -->
<!-- npu="310p" id5 -->
- Atlas inference products: Not supported
<!-- end id5 -->

## Description

Obtains communication threads based on the communicator and thread configuration, and allocates a specified number of synchronization resources (Notify) to each communication thread. For related concepts, see [Communication Operator Development Guide - Concurrency Model](../../../../comm_op_dev_guide/prog_models_concepts/concurrency_model.md).

> [!NOTE] Note
> Compared with [HcclThreadAcquire](./HcclThreadAcquire.md), this API supports configuring the number of synchronization resources (Notify) per thread through the **ThreadConfig** structure, which is suitable for scenarios where different threads need different numbers of Notify resources. It also supports allocating host CPU threads (`type = THREAD_TYPE_CPU`).

## Function Prototype

```c
HcclResult HcclThreadAcquireWithConfig(HcclComm comm, CommEngine engine, uint32_t threadNum, ThreadType type, const ThreadConfig *config, ThreadHandle *threads)
```

## Parameters

| Parameter | Input/Output | Description |
| --- | --- | --- |
| comm | Input | Communicator handle.<br>For the definition of the HcclComm type, see [HcclComm](../../../comm_mgr_c/data_type_definition/HcclComm.md). |
| engine | Input | Communication engine type.<br>For the definition of the CommEngine type, see [CommEngine](../../datatype_definition/CommEngine.md). |
| threadNum | Input | Number of communication threads. |
| type | Input | Thread type. **THREAD_TYPE_TS** and **THREAD_TYPE_CPU** are supported (Host CPU threads can be allocated only on Ascend 950PR&950DT products).<br>For the definition of the **ThreadType** type, see [ThreadType](../../datatype_definition/ThreadType.md). |
| config | Input | Array of thread configuration information. The array length must be the same as **threadNum**. Before calling this API, call [ThreadConfigInit](./ThreadConfigInit.md) to initialize the parameters.<br>For the definition of the ThreadConfig type, see [ThreadConfig](../../datatype_definition/ThreadConfig.md). |
| threads | Output | Returned communication thread handle. A **ThreadHandle** array of **threadNum** size needs to be passed in. The handle of a host CPU thread can be directly delivered to the device side as a kernel parameter.<br>For the definition of the **ThreadHandle** type, see [ThreadHandle](../../datatype_definition/ThreadHandle.md). |

## Return Value

[HcclResult](../../../comm_mgr_c/data_type_definition/HcclResult.md): The API return values are described as follows:

## Constraints

1. The returned communication thread and synchronization resources are managed by the library. Callers must not release them.

2. The CommEngine ranges supported by each product form are as follows:

   <!-- npu="950" id6 -->
   - Ascend 950PR&950DT products:
     - COMM_ENGINE_CPU
     - COMM_ENGINE_AICPU
   <!-- end id6 -->

   <!-- npu="A3" id7 -->
   - Atlas A3 products:
     - COMM_ENGINE_CPU
     - COMM_ENGINE_AICPU
   <!-- end id7 -->

   <!-- npu="910b" id8 -->
   - Atlas A2 products:
     - COMM_ENGINE_CPU
     - COMM_ENGINE_AICPU
   <!-- end id8 -->

3. This API does not support the **COMM_ENGINE_AIV**, **COMM_ENGINE_CCU**, **COMM_ENGINE_CPU_TS**, and **COMM_ENGINE_AICPU_TS** communication engines.

   > To create a TS-type thread, pass the **COMM_ENGINE_CPU** or **COMM_ENGINE_AICPU** communication engine and set `type` to **THREAD_TYPE_TS**.

4. **comm** must be a valid communicator handle (obtained through the communicator creation API and kept valid during the call). Do not pass a null pointer, wild pointer, or destroyed handle.

5. When allocating again with the same engine and type within the same communicator, the API returns the handle of the already created communication thread without creating a duplicate. When multiple threads are needed, allocate them in a single call.

6. When subsequent allocation within the same communicator carries a **notifyNumPerThread** greater than the current Notify quantity of the thread, scale-out is triggered, and the Notify capacity only increases, never decreases.

   <!-- npu="950" id9 -->
7. Host CPU threads (`type = THREAD_TYPE_CPU`) are only supported on Ascend 950PR&950DT products and must use the `COMM_ENGINE_AICPU` engine.

8. Data plane tasks on a Host CPU thread are executed by the Host side in submission order and must be submitted sequentially by a single orchestration kernel. After a task fails, this thread stops executing subsequent submitted tasks, and the error is reported through the task exception mechanism.

9. After a Host CPU thread is scaled out, its Notify state is cleared as a whole. Scale-out should be performed when this thread has no in-flight tasks.
   <!-- end id9 -->

## Example

The following shows an example of creating thread resources:

```c
// Communicator handle.
HcclComm comm;
CommEngine engine = COMM_ENGINE_AICPU;
uint32_t threadNum = 5;
ThreadConfig configs[5];
ThreadConfigInit(configs, threadNum);
for (uint32_t i = 0; i < threadNum; i++) {
    configs[i].notifyNumPerThread = 2;
}
ThreadHandle threads[5];
HcclThreadAcquireWithConfig(comm, engine, threadNum, THREAD_TYPE_TS, configs, threads);
```

The following shows an example of configuring different numbers of Notify resources for different threads:

```c
// Communicator handle.
HcclComm comm;
CommEngine engine = COMM_ENGINE_CPU;
uint32_t threadNum = 3;
ThreadConfig configs[3];
ThreadConfigInit(configs, threadNum);
configs[0].notifyNumPerThread = 2;
configs[1].notifyNumPerThread = 4;
configs[2].notifyNumPerThread = 1;
ThreadHandle threads[3];
HcclThreadAcquireWithConfig(comm, engine, threadNum, THREAD_TYPE_TS, configs, threads);
```

The following is an example of allocating a host CPU thread:

```c
// Communicator handle.
HcclComm comm;
CommEngine engine = COMM_ENGINE_AICPU;
ThreadConfig config;
ThreadConfigInit(&config, 1);
config.notifyNumPerThread = 2;
ThreadHandle dpuThread;
HcclThreadAcquireWithConfig(comm, engine, 1, THREAD_TYPE_CPU, &config, &dpuThread);
// After delivering dpuThread as a kernel parameter to orchestrate the kernel, submit data plane tasks on the Device side using a Host CPU thread.
```
