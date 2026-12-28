# HcommChannelNotifyRecordOnThread

<!-- md-trans-meta sourceCommit=ff859314160f3be24b3f7cae496a84dacac33697 translatedAt=2026-12-07T12:05:44.112Z pushedAt=2026-12-18T03:12:45.387Z nl=2 -->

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

Sends a synchronization signal and records a Notify on a specified channel. This API is asynchronous and is mainly used in scenarios where both ends of a channel wait for synchronization.

## Function Prototype

```c
int32_t HcommChannelNotifyRecordOnThread(ThreadHandle thread, ChannelHandle channel, uint32_t remoteNotifyIdx)
```

## Parameters

| Parameter | Input/Output | Description |
| --- | --- | --- |
| thread | Input | Communication thread handle. For the CPU engine RoCE scenario of Ascend 950PR&950DT products, this parameter has no effect when calling on the host CPU side, and 0 can be passed in. In the CPU_TS/AICPU_TS scenario, it is the threads obtained through the [HcclThreadAcquire](../../../control_plane_api/comms_domain_resource_mgmt/HcclThreadAcquire.md) or [HcclThreadAcquireWithConfig](../../../control_plane_api/comms_domain_resource_mgmt/HcclThreadAcquireWithConfig.md) API. A host CPU thread (`THREAD_TYPE_CPU`) can only be requested through the [HcclThreadAcquireWithConfig](../../../control_plane_api/comms_domain_resource_mgmt/HcclThreadAcquireWithConfig.md) API.<br>For the definition of the ThreadHandle type, see [ThreadHandle](../../../datatype_definition/ThreadHandle.md). |
| channel | Input | Communication channel handle, which is the channel obtained through [HcclChannelAcquire](../../../control_plane_api/comms_domain_resource_mgmt/HcclChannelAcquire.md). For constraints on the channel, see the constraints.<br>For the definition of the ChannelHandle type, see [ChannelHandle](../../../datatype_definition/ChannelHandle.md). |
| remoteNotifyIdx | Input | Notify index at the other end of the communication channel.<br>Value range: [0, notifyNum).<br>notifyNum is the notifyNum in the channelDescs parameter passed to the [HcommChannelCreate](../../../control_plane_api/basic_resource_mgmt/HcommChannelCreate.md) or [HcclChannelAcquire](../../../control_plane_api/comms_domain_resource_mgmt/HcclChannelAcquire.md) API. |

## Return Value

**int32_t**: This API returns **0** on success and a non-zero value on failure.

## Constraints

- This API must be used together with [HcommChannelNotifyWaitOnThread](HcommChannelNotifyWaitOnThread.md).
<!-- npu="950" id6 -->
- For Ascend 950PR&950DT products, the AICPU_TS scenario supports side call on the device, the CPU engine RoCE scenario supports side call on the host CPU, and the host CPU thread (the `THREAD_TYPE_CPU` thread requested by the [HcclThreadAcquireWithConfig](../../../control_plane_api/comms_domain_resource_mgmt/HcclThreadAcquireWithConfig.md) API) supports side call on the device.
- In host CPU thread mode, `thread` is the host CPU thread handle. This API submits the record task to the task queue of the host CPU thread and returns immediately. The host side executes the tasks in submission order. A success return from this API indicates only that the submission succeeded. The input parameter `channel` must meet the channel constraints of the CPU engine RoCE scenario described below.
- For the CPU engine RoCE scenario on Ascend 950PR&950DT products, when calling [HcclChannelAcquire](../../../control_plane_api/comms_domain_resource_mgmt/HcclChannelAcquire.md) to allocate the input parameter `channel`, set `engine = COMM_ENGINE_CPU` and `channelDesc.remoteEndpoint.protocol = COMM_PROTOCOL_ROCE`. This API is not supported for channels using protocols such as URMA or UBC.
- For the CPU engine RoCE scenario of Ascend 950PR&950DT products, `remoteNotifyIdx` must be smaller than the number of Notify resources on the other end of the communication channel, and `notifyNum` must be greater than 0 when the communication channel is created.
<!-- end id6 -->
- When called on the host CPU, the `thread` parameter has no effect and can be set to **0**.
- The same `ThreadHandle` does not support concurrent access from multiple threads.
- The same `ChannelHandle` does not support concurrent access from multiple threads.

## Example

```c
// Allocate communication thread resources.
CommEngine engine = CommEngine::COMM_ENGINE_CPU_TS;
// Configuration for Ascend 950PR&950DT products.
// CommEngine engine = CommEngine::COMM_ENGINE_AICPU_TS;
uint32_t threadNum = 1;
uint32_t notifyNumPerThread = 1;
ThreadHandle thread;
HcclComm comm;
HcclThreadAcquire(comm, engine, threadNum, notifyNumPerThread, &thread);

// Allocate communication channel resources.
uint32_t channelNum = 1;
HcclChannelDesc channelDesc;
HcclChannelDescInit(&channelDesc, channelNum);
ChannelHandle channel;
HcclChannelAcquire(comm, engine, &channelDesc, channelNum, &channel);

// For Ascend 950PR&950DT products, call the following APIs on the device side.

// Notify the remote end.
HcommChannelNotifyRecordOnThread(thread, channel, 0);

// Perform data plane operations.
// ...

// Wait for the remote end to notify the local end.
uint32_t notifyTimeout = 1800;
HcommChannelNotifyWaitOnThread(thread, channel, 0, notifyTimeout);
```
