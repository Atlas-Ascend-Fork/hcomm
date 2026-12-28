# HcommThreadNotifyWaitOnThread

<!-- md-trans-meta sourceCommit=0f4fad65b828e471ddca14a7442b23825a5f4d93 translatedAt=2026-12-07T12:15:44.239Z pushedAt=2026-12-18T03:12:45.403Z nl=2 -->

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

Waits for a synchronous signal. This API blocks and waits for the thread to run until the specified Notify is recorded. In host CPU thread mode, this API waits for the task to be submitted to the host CPU thread's task queue and returns immediately after the thread's task queue. A successful API return only indicates that the submission was successful.

## Function Prototype

```c
int32_t HcommThreadNotifyWaitOnThread(ThreadHandle thread, uint32_t notifyIdx, uint32_t timeOut)
```

## Parameters

| Parameter | Input/Output | Description |
| --- | --- | --- |
| thread | Input | Thread handle, which is the threads obtained through the [HcclThreadAcquire](../../../control_plane_api/comms_domain_resource_mgmt/HcclThreadAcquire.md) or [HcclThreadAcquireWithConfig](../../../control_plane_api/comms_domain_resource_mgmt/HcclThreadAcquireWithConfig.md) API. A host CPU thread (`THREAD_TYPE_CPU`) can be requested only through the [HcclThreadAcquireWithConfig](../../../control_plane_api/comms_domain_resource_mgmt/HcclThreadAcquireWithConfig.md) API.<br>For the definition of the ThreadHandle type, see [ThreadHandle](../../../datatype_definition/ThreadHandle.md). |
| notifyIdx | Input | Notify index to wait for.<br>Value range: [0, the value of the notifyNumPerThread parameter configured when the thread is requested). |
| timeOut | Input | Timeout duration, in seconds.<br>  - **0**: waits indefinitely.<br>  - > 0: the configured timeout duration.<br> |

## Return Value

**int32_t**: This API returns **0** on success and a non-zero value on failure.

## Constraints

- This API must be used together with [HcommThreadNotifyRecordOnThread](HcommThreadNotifyRecordOnThread.md).

<!-- npu="950" id6 -->
- On Ascend 950PR&950DT products, this API supports being called on the device side in AICPU_TS mode, and also supports being called on the device side as a host CPU thread (the `THREAD_TYPE_CPU` thread requested by the [HcclThreadAcquireWithConfig](../../../control_plane_api/comms_domain_resource_mgmt/HcclThreadAcquireWithConfig.md) API).
- In host CPU thread mode, this API waits for the task to be submitted to the host CPU thread's task queue and returns immediately after the thread's task queue. The host side executes the tasks in the order of submission. A successful API return only indicates that the submission was successful.
<!-- end id6 -->

- The same `ThreadHandle` does not support concurrent access from multiple threads.

## Example

```c
HcclComm comm;
CommEngine engine = COMM_ENGINE_CPU_TS;
aclrtStream streams[2];
ThreadHandle threads[2];
// Allocate two streams, each with two Notify resources.
aclrtCreateStream(&streams[0]);
aclrtCreateStream(&streams[1]);
HcclResult result = HcclThreadAcquireWithStream(comm, engine, streams[0], 2, &threads[0]);
result = HcclThreadAcquireWithStream(comm, engine, streams[1], 2, &threads[1]);
uint32_t notifyIdx = 0;
// Send the synchronization signal.
HcommThreadNotifyRecordOnThread(threads[0], threads[1], notifyIdx);
uint32_t timeout = 1;
// Wait for the synchronization signal.
HcommThreadNotifyWaitOnThread(threads[1], notifyIdx, timeout);
```

<!-- npu="950" id7 -->
On Ascend 950PR&950DT products, this function must be compiled for use on the device side:

```c
HcclComm comm;
CommEngine engine = COMM_ENGINE_AICPU_TS;
ThreadHandle threads[2];
uint32_t notifyNumPerThread = 2;
HcclThreadAcquire(comm, engine, 2, notifyNumPerThread, threads);

// Allocate the remaining resources.
// Copy the parameters and launch the kernel.

// Orchestrate the algorithm on the device side.
uint32_t notifyIdx = 0;
// Send the synchronization signal.
HcommThreadNotifyRecordOnThread(threads[0], threads[1], notifyIdx);
uint32_t timeout = 1;
// Wait for the synchronization signal.
HcommThreadNotifyWaitOnThread(threads[1], notifyIdx, timeout);
```
<!-- end id7 -->
