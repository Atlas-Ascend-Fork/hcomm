# HcommWriteReduceWithNotifyOnThread

<!-- md-trans-meta sourceCommit=8e6429ce52315c2dee39acbce2ce8c5753423e85 translatedAt=2026-12-07T12:12:33.566Z pushedAt=2026-12-18T03:12:45.396Z nl=2 -->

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

Writes data to the specified memory on a channel, performs the reduceOp operation on the memory data of length **count\*sizeof\(dataType\)** in **src** and the memory data of the same length pointed to by **dst**, outputs the result to **dst**, and sends a synchronization signal to the node where **dst** resides. The API caller is the node where **src** resides. This API is asynchronous.

## Prototype

```c
int32_t HcommWriteReduceWithNotifyOnThread(ThreadHandle thread, ChannelHandle channel, void *dst, const void *src, uint64_t count, HcommDataType dataType, HcommReduceOp reduceOp, uint32_t remoteNotifyIdx)
```

## Parameters

| Parameter | Input/Output | Description |
| --- | --- | --- |
| thread | Input | Communication thread handle, which is the threads obtained through the [HcclThreadAcquire](../../../control_plane_api/comms_domain_resource_mgmt/HcclThreadAcquire.md) API.<br>For the definition of the ThreadHandle type, see [ThreadHandle](../../../datatype_definition/ThreadHandle.md). |
| channel | Input | Communication channel handle, which is the channel obtained through the [HcclChannelAcquire](../../../control_plane_api/comms_domain_resource_mgmt/HcclChannelAcquire.md) API.<br>For the definition of the ChannelHandle type, see [ChannelHandle](../../../datatype_definition/ChannelHandle.md). |
| dst | Output | Destination memory address. The HCCL communication memory of the remote end of the specified channel is used. |
| src | Input | Source memory address. The HCCL communication memory of the local rank in the communicator is used. |
| count | Input | Number of elements. |
| dataType | Input | Data type.<br>For the definition of the HcommDataType type, see [HcommDataType](../../../datatype_definition/HcommDataType.md).<br>Different product models support different data type definitions. For details, see [dataType Description](#datatype-description). |
| reduceOp | Input | Reduction operation type. The AICPU_TS path supports: sum, max, min, and prod; the built-in host channel path only supports: sum, max, and min.<br>For the definition of the HcommReduceOp type, see [HcommReduceOp](../../../datatype_definition/HcommReduceOp.md). |
| remoteNotifyIdx | Input | Notify index of the other end of the communication channel.<br>Value range: [0, notifyNum in the **channelDescs** parameter passed to [HcclChannelAcquire](../../../control_plane_api/comms_domain_resource_mgmt/HcclChannelAcquire.md)). |

### dataType Description

The support range of this API depends on the calling engine.

<!-- npu="950" id6 -->
For Ascend 950PR&950DT products:

- AICPU_TS path: supports int8, int16, int32, uint8, uint16, uint32, int64, uint64, float16, float32, float64, bfp16, as well as int128, hif8, fp8e4m3, fp8e5m2, and fp8e8m0 (some types are trimmed by product form); the reduction operation supports sum, max, min, and prod.
- Built-in host channel path (COMM_ENGINE_CPU, HostCpuRoceChannel): supports int8, int16, int32, float16, float32, and bfp16; the reduction operation supports sum, max, and min. If this matrix is not satisfied, **HCCL_E_PARA** is returned.
<!-- end id6 -->

## Return Value

**int32_t**: This API returns **0** on success and a non-zero value on failure.

## Constraints

- This API must be used together with [HcommChannelNotifyWaitOnThread](HcommChannelNotifyWaitOnThread.md).
- AICPU_TS path: On the Ascend 950PR&950DT products, this API can be called only in AICPU_TS mode on the device side.
- Built-in host channel path: On the Ascend 950PR&950DT products, **COMM_ENGINE_CPU** (host DPU proxy thread) is supported for calling on the host side. **HostCpuRoceChannel** delivers inline-reduce through the hns driver extension API. Ensure that the driver extension library (**libhrn5.so**) is loaded on the host side; otherwise, **HCCL_E_NOT_SUPPORT** is returned.

- The same `ThreadHandle` does not support concurrent access from multiple threads.
- The same `ChannelHandle` does not support concurrent access from multiple threads.

## Example

```c
// Allocate communication thread resources.
CommEngine engine = CommEngine::COMM_ENGINE_AICPU_TS;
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

// Obtain local communication memory information.
void * localBuffer;
uint64_t localBufferSize;
HcclGetHcclBuffer(comm, &localBuffer, &localBufferSize);

// Obtain peer communication memory information.
void * remoteBuffer;
uint64_t remoteBufferSize;
HcclChannelGetHcclBuffer(comm, channel, &remoteBuffer, &remoteBufferSize);

// Copy parameters and launch the kernel.
// Device-side algorithm orchestration.
uint64_t len = std::min(localBufferSize, remoteBufferSize);
uint64_t sizeOfFP32 = 4;
uint64_t count = len / sizeOfFP32;

// Write the local memory content to the peer memory and notify the peer end.
uint32_t rmtNotifyIdx = 0;
HcommWriteReduceWithNotifyOnThread(thread, channel, remoteBuffer, localBuffer, count, HCOMM_DATA_TYPE_FP32, HCOMM_REDUCE_SUM, rmtNotifyIdx);

// Data plane operation.
// ...

// Wait for the peer end to notify the local end.
uint32_t lclNotifyIdx = 0;
uint32_t notifyTimeout = 0;
HcommChannelNotifyWaitOnThread(thread, channel, lclNotifyIdx, notifyTimeout);
```

Example of calling the built-in host channel path (**COMM_ENGINE_CPU**) (continuing from the previous example, `comm`, `channelDesc`, `remoteBuffer`, `localBuffer`, and `count` follow the definitions above):

```c
// Allocate thread and channel resources for COMM_ENGINE_CPU.
CommEngine engine = CommEngine::COMM_ENGINE_CPU;
ThreadHandle thread;
HcclThreadAcquire(comm, engine, 1, 1, &thread);
ChannelHandle channel;
HcclChannelAcquire(comm, engine, &channelDesc, 1, &channel);

// Directly deliver inline-reduce write on the host side (for the supported dataType/reduceOp matrix, see "dataType Description").
uint32_t rmtNotifyIdx = 0;
HcommWriteReduceWithNotifyOnThread(thread, channel, remoteBuffer, localBuffer, count, HCOMM_DATA_TYPE_FP32, HCOMM_REDUCE_SUM, rmtNotifyIdx);
```
