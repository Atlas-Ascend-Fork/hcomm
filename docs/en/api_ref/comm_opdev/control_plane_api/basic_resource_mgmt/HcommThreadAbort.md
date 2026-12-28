# HcommThreadAbort

<!-- md-trans-meta sourceCommit=0f4fad65b828e471ddca14a7442b23825a5f4d93 translatedAt=2026-12-07T11:27:46.328Z pushedAt=2026-12-18T03:12:45.318Z nl=2 -->

## Supported Products

<!-- npu="950" id1 -->
- Ascend 950PR&950DT products: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- Atlas A3 products: Not supported
<!-- end id2 -->
<!-- npu="910b" id3 -->
- Atlas A2 products: Not supported
<!-- end id3 -->
<!-- npu="910" id4 -->
- Atlas training products: Not supported
<!-- end id4 -->
<!-- npu="310p" id5 -->
- Atlas inference products: Not supported
<!-- end id5 -->

## Function Description

Aborts the task currently being executed by the host CPU thread and clears its task queue. The thread itself continues to serve subsequently submitted tasks.

## Prototype

```c
HcommResult HcommThreadAbort(ThreadHandle thread, uint32_t timeout)
```

## Parameters

| Parameter | Input/Output | Description |
| --- | --- | --- |
| thread | Input | Communication thread handle, which must be a host CPU thread (`THREAD_TYPE_CPU`). It can be obtained by calling the [HcclThreadAcquireWithConfig](../comms_domain_resource_mgmt/HcclThreadAcquireWithConfig.md) API. If a thread of another type is passed, `HCOMM_E_NOT_SUPPORT` is returned.<br>For the definition of the **ThreadHandle** type, see [ThreadHandle](../../datatype_definition/ThreadHandle.md). |
| timeout | Input | Timeout for waiting for the abort receipt, in milliseconds.<br>  - **0**: No upper limit is set, and the API keeps waiting.<br>  - >0: The configured timeout.<br> |

## Return Value

**HcommResult**: The API returns **0** on success and other values on failure.

## Constraints

- The same `ThreadHandle` does not support concurrent access from multiple threads.

## Example

```c
// Communicator handle.
HcclComm comm;
// The host CPU thread must use the COMM_ENGINE_AICPU engine.
CommEngine engine = COMM_ENGINE_AICPU;
uint32_t threadNum = 1;
ThreadConfig configs[1];
ThreadConfigInit(configs, threadNum);
configs[0].notifyNumPerThread = 2;
ThreadHandle threads[1];
HcclThreadAcquireWithConfig(comm, engine, threadNum, THREAD_TYPE_CPU, configs, threads);

// Submit data plane tasks to this thread.

// Abort the current task and clear the task queue, waiting up to 5000 ms for the abort receipt.
HcommResult ret = HcommThreadAbort(threads[0], 5000);
```
