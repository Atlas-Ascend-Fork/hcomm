# HcclGroupStart

<!-- md-trans-meta sourceCommit=94af7203e6f86bd6bf4d5f5472d4b5fa0925964c translatedAt=2026-12-07T11:18:20.088Z pushedAt=2026-12-18T03:12:45.302Z nl=2 -->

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
<!-- npu="310p" id4 -->
- Atlas inference products: Not supported
<!-- end id4 -->
<!-- npu="910" id5 -->
- Atlas training products: Not supported
<!-- end id5 -->

## Description

Starts a group call.

Multiple functions called between **HcclGroupStart** and **HcclGroupEnd** are supported as a group call in the following three scenarios:

- Managing NPUs in a single process with multiple threads: supports calling the communicator management APIs [HcclCommInitClusterInfo](HcclCommInitClusterInfo.md), [HcclCommInitClusterInfoConfig](HcclCommInitClusterInfoConfig.md), [HcclCommInitRootInfo](HcclCommInitRootInfo.md), [HcclCommInitRootInfoConfig](HcclCommInitRootInfoConfig.md), and [HcclCommDestroy](HcclCommDestroy.md).
- Supports collective communication (not supported on Ascend 950PR&950DT products).
- Supports point-to-point communication with merged processing.

## Function Prototype

```c
HcclResult HcclGroupStart()
```

## Parameters

None

## Return Value

[HcclResult](./data_type_definition/HcclResult.md): The API returns **HCCL_SUCCESS** on success, and other values on failure.

## Constraints

- The group call APIs can be used for communicator management only in a single-server environment.
- Within a single group call, APIs for communicator management, collective communication, and point-to-point communication cannot be mixed.
- When the group call API is used, the [HcclBatchSendRecv](https://gitcode.com/cann/hccl/blob/9.3.0/docs/en/api_ref/comm_op_interface/HcclBatchSendRecv.md) API is not supported.
- When the group call API is used, ensure that there are no dependencies between collective communication operations.
- **HcclGroupStart** must be used together with **HcclGroupEnd**, with **HcclGroupStart** called first and **HcclGroupEnd** called last.

## Example

- Example 1: Managing NPUs in a single process with multiple threads

    ```c
    HcclComm hccl_comms[devCount];
    HcclGroupStart();
    for(int i = 0; i < ndev; i++){
        //
            aclrtSetDevice(i);
            HcclCommInitRootInfo(devCount, &rootInfo, global_rank, &(hccl_comms[i]));
        }
    HcclGroupEnd();
    ```

- Example 2: collective communication example call

    ```c
    HcclGroupStart();
        HCCLCHECK(HcclReduceScatter(sendBuf, recvBuf, 1, HCCL_DATA_TYPE_FP32, HCCL_REDUCE_SUM, hcclComm, stream));
        HCCLCHECK(HcclAllGather(recvBuf, sendBuf, 1, HCCL_DATA_TYPE_FP32, hcclComm, stream));
    HcclGroupEnd();
    ```

- Example 3: point-to-point communication example call

    ```c
    HcclGroupStart();
    for(int i = 0; i < devCount; i++){
        HCCLCHECK(HcclSend(sendBuf[i], count, HCCL_DATA_TYPE_FP32, i, hcclComm, stream));
        }
    for(int i = 0; i < devCount; i++){
        HCCLCHECK(HcclRecv(recvBuf[i], count, HCCL_DATA_TYPE_FP32, i, hcclComm, stream));
        }
    HcclGroupEnd();
    ```
