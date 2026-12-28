# HcommChannelNotifyWaitOnThreadWithDefaultTimeout

<!-- md-trans-meta sourceCommit=ff859314160f3be24b3f7cae496a84dacac33697 translatedAt=2026-12-07T12:07:55.344Z pushedAt=2026-12-18T03:12:45.389Z nl=2 -->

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

Waits for the synchronization signal and blocks until the Notify on the specified Channel is complete. **Uses the default timeout duration set through HcommSetNotifyWaitTimeOut**, with no need to pass in a timeout parameter manually. In host CPU thread mode, this API waits for the task to be submitted to the host CPU thread's task queue and then returns immediately. A successful API return only indicates that the submission was successful.

## Function Prototype

```c
int32_t HcommChannelNotifyWaitOnThreadWithDefaultTimeout(ThreadHandle thread, ChannelHandle channel, uint32_t localNotifyIdx)
```

## Parameters

| Parameter | Input/Output | Description |
| --- | --- | --- |
| thread | Input | Communication thread handle. In the CPU_TS/AICPU_TS scenario, threads obtained by the [HcclThreadAcquire](../../../control_plane_api/comms_domain_resource_mgmt/HcclThreadAcquire.md) or [HcclThreadAcquireWithConfig](../../../control_plane_api/comms_domain_resource_mgmt/HcclThreadAcquireWithConfig.md) API; it has no effect when calling from the Host CPU side, and 0 can be passed in; a Host CPU thread (`THREAD_TYPE_CPU`) can only be requested by the [HcclThreadAcquireWithConfig](../../../control_plane_api/comms_domain_resource_mgmt/HcclThreadAcquireWithConfig.md) API.<br>For the definition of the ThreadHandle type, see [ThreadHandle](../../../datatype_definition/ThreadHandle.md). |
| channel | Input | Communication channel handle, which is the channel obtained through [HcclChannelAcquire](../../../control_plane_api/comms_domain_resource_mgmt/HcclChannelAcquire.md).<br>For the definition of the ChannelHandle type, see [ChannelHandle](../../../datatype_definition/ChannelHandle.md). |
| localNotifyIdx | Input | Local Notify index.<br>Value range: [0, notifyNum).<br>**notifyNum** is the **notifyNum** in the **channelDescs** parameter passed to the [HcommChannelCreate](../../../control_plane_api/basic_resource_mgmt/HcommChannelCreate.md) or [HcclChannelAcquire](../../../control_plane_api/comms_domain_resource_mgmt/HcclChannelAcquire.md) API. |

<!-- npu="950" id7 -->
**Supplementary description**:

**thread parameter**: For Ascend 950PR&950DT products, when calling from the host CPU side in the CPU engine RoCE scenario, the "thread" parameter has no effect and 0 can be passed in. In the CPU_TS/AICPU_TS scenario, the "thread" parameter is the threads obtained by the [HcclThreadAcquire](../../../control_plane_api/comms_domain_resource_mgmt/HcclThreadAcquire.md) or [HcclThreadAcquireWithConfig](../../../control_plane_api/comms_domain_resource_mgmt/HcclThreadAcquireWithConfig.md) API. In host CPU thread mode, the "thread" parameter is the host CPU thread, which can only be requested by the [HcclThreadAcquireWithConfig](../../../control_plane_api/comms_domain_resource_mgmt/HcclThreadAcquireWithConfig.md) API.
<!-- end id7 -->

## Return Value

**int32_t**: This API returns **0** on success and a non-zero value on failure.

## Default Timeout Description

- The default timeout duration is set through the [HcommSetNotifyWaitTimeOut](./HcommSetNotifyWaitTimeOut.md) API.
- If it is not set, in AICPU_TS mode, the default timeout duration on the device side is 1836 seconds; in host CPU thread mode, the default timeout duration is 1836 seconds.
- Setting it to **0** indicates a permanent wait. In host CPU thread mode, **0** does not indicate a permanent wait: a channel whose peer is the host CPU side times out and returns immediately, and a channel whose peer is the NPU side falls back to a fixed 30-second timeout.
- Setting it to a value greater than 0 indicates a specific timeout duration (unit: second).

## Constraints

- This API must be used together with [HcommChannelNotifyRecordOnThread](HcommChannelNotifyRecordOnThread.md).
<!-- npu="950" id6 -->
- On Ascend 950PR&950DT products, calling on the device side in AICPU_TS mode is supported, and calling on the device side with a host CPU thread (a `THREAD_TYPE_CPU` thread requested by the [HcclThreadAcquireWithConfig](../../../control_plane_api/comms_domain_resource_mgmt/HcclThreadAcquireWithConfig.md) API) is also supported.
- In host CPU thread mode, `thread` is the host CPU thread handle. This API waits for the task to be submitted to the host CPU thread's task queue and then returns immediately, and the host side executes the tasks in submission order. A successful API return only indicates that the submission was successful. The input parameter `channel` must be a channel requested with the `COMM_ENGINE_CPU` engine and with `channelDesc.remoteEndpoint.protocol` set to `COMM_PROTOCOL_ROCE`. When the default timeout duration is set to 0, it does not indicate a permanent wait (a channel whose peer is the host CPU side times out and returns immediately, and a channel whose peer is the NPU side falls back to a fixed 30-second timeout).
- In AICPU_TS mode, before calling this API on the device side, if you need to set the timeout duration, call [HcommSetNotifyWaitTimeOut](./HcommSetNotifyWaitTimeOut.md). If the setting API is not called, the default timeout duration is 1836 seconds.
- For the AICPU_TS mode of Ascend 950PR&950DT products, `localNotifyIdx` must be smaller than the number of Notify resources of the local communication channel, and `notifyNum` must be greater than 0 when the communication channel is created.
<!-- end id6 -->
- The same `ThreadHandle` does not support concurrent access from multiple threads.
- The same `ChannelHandle` does not support concurrent access from multiple threads.

## Example

```c
// 1. Set the default timeout duration (optional; the default value of 1836 seconds is used if not set).
uint32_t defaultTimeout = 1800;  // 30 minutes.
HcommSetNotifyWaitTimeOut(defaultTimeout);

// 2. Allocate communication thread resources.
CommEngine engine = COMM_ENGINE_AICPU_TS;  // Configuration for Ascend 950PR&950DT products.
uint32_t threadNum = 1;
uint32_t notifyNumPerThread = 1;
ThreadHandle thread;
HcclComm comm;
HcclThreadAcquire(comm, engine, threadNum, notifyNumPerThread, &thread);

// 3. Allocate communication channel resources.
uint32_t channelNum = 1;
HcclChannelDesc channelDesc;
HcclChannelDescInit(&channelDesc, channelNum);
ChannelHandle channel;
HcclChannelAcquire(comm, engine, &channelDesc, channelNum, &channel);

// 4. Record the notification on the device side.
HcommChannelNotifyRecordOnThread(thread, channel, 0);

// 5. Perform data plane operations.
// ...

// 6. Wait for the remote end notification (using the default timeout duration, no need to pass it manually).
HcommChannelNotifyWaitOnThreadWithDefaultTimeout(thread, channel, 0);
```
