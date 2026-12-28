# HcclGroupEnqueueOp

<!-- md-trans-meta sourceCommit=2245f13481d5ecc0cbf31e0ee3a9d4186fe25995 translatedAt=2026-12-07T11:17:50.975Z pushedAt=2026-12-18T03:12:45.300Z nl=2 -->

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
<!-- npu="310p" id4 -->
- Atlas inference products: Not supported
<!-- end id4 -->
<!-- npu="910" id5 -->
- Atlas training products: Not supported
<!-- end id5 -->

## Function Description

The Send/Receive operator entry checks the group status. When the group is enabled, the operator information is added to the queue cache in order.

This API must be called after [HcclGroupStart](HcclGroupStart.md). During [HcclGroupEnd](HcclGroupEnd.md), the operator information is dequeued in order, and the Send/Receive operator information in [HcclOpDesc](./data_type_definition/HcclOpDesc.md) is converted to a [HcclSendRecvItem](./data_type_definition/HcclSendRecvItem.md) array. Then the batch execution function specified at enqueue is called for unified execution, implementing merged delivery of multiple point-to-point communication tasks within the group.

## Prototype

```c
HcclResult HcclGroupEnqueueOp(HcclComm comm, const HcclOpDesc* opDesc, aclrtStream stream, void* func)
```

## Parameters

| Parameter | Input/Output | Description |
| --- | --- | --- |
| comm | Input | Communicator handle. See [HcclComm](./data_type_definition/HcclComm.md) for the type definition. |
| opDesc | Input | Operator descriptor pointer. Only Send/Receive operators are supported. The p2p member can be filled after initialization by [HcclOpDescInit](HcclOpDescInit.md). See [HcclOpDesc](./data_type_definition/HcclOpDesc.md) for the type definition. |
| stream | Input | Stream used by this rank. During **HcclGroupEnd** batch execution, the stream of the first task within the same communicator takes effect. |
| func | Input | Function pointer for batch execution during **HcclGroupEnd**. The enqueued tasks are converted to a **sendRecvInfo** array in order and passed in. |

## Return Value

[HcclResult](./data_type_definition/HcclResult.md): Returns **HCCL_SUCCESS** on success; otherwise, returns a failure value. Main failure scenarios:

- **HCCL_E_INTERNAL**: The group is not enabled (**HcclGroupStart** is not called), or the total number of enqueued tasks within the group reaches the upper limit of 2048.
- **HCCL_E_PTR**: A parameter is a null pointer, or the communicator has no queue instance (that is, it is not a V2 communicator).
- **HCCL_E_PARA**: The operator type in **opDesc** is not Send/Receive.

## Constraints

- This API must be called between **HcclGroupStart** and **HcclGroupEnd**. Enqueue fails when the group is not enabled.
- **opDesc.p2p.cmdType** only supports **HCCL_CMD_SEND** and **HCCL_CMD_RECEIVE**. See [HcclCMDType](./data_type_definition/HcclCMDType.md) for the type definition.
- Only V2 communicators are supported (Ascend 950PR&950DT products). A non-V2 communicator returns **HCCL_E_PTR**.
- The upper limit of the total number of operator tasks enqueued within the group is 2048 (accumulated across communicators). Exceeding this limit returns **HCCL_E_INTERNAL**.
- The signature of func must be `HcclResult (*)(HcclSendRecvItem* sendRecvInfo, uint32_t itemNum, HcclComm comm, aclrtStream stream)`.
- The func passed in for multiple enqueues within the same communicator must be the same function. Otherwise, **HCCL_E_PARA** is returned during **HcclGroupEnd** batch execution.
- Different streams can be passed in for multiple enqueues within the same communicator, but only the stream specified at the enqueue of the first task takes effect during batch execution.
- Within a single group call, APIs for communicator management, collective communication, and point-to-point communication cannot be mixed.

## Example

```c
// Header files to include: hccl/hccl_comm.h (HcclGroupStart/HcclGroupEnqueueOp/HcclGroupEnd),
// hccl/hccl_launch.h (HcclOpDesc/HcclOpDescInit), acl/acl.h (aclrtStream)
// Return value check macro
#define HCCLCHECK(cmd) do { HcclResult ret = (cmd); if (ret != HCCL_SUCCESS) { return ret; } } while (0)

// Function for batch execution during HcclGroupEnd. The signature must meet the convention.
HcclResult BatchSendRecvExec(HcclSendRecvItem* sendRecvInfo, uint32_t itemNum,
    HcclComm comm, aclrtStream stream)
{
    // Deliver the Send/Receive communication tasks in the sendRecvInfo array in batch.
    // (Implement your own batch delivery here.)
    return HCCL_SUCCESS;
}

// Deliver multiple Send/Receive tasks in a merged manner within the group.
HcclResult GroupEnqueueExample(HcclComm hcclComm, aclrtStream stream, void* sendBuf, void* recvBuf,
    uint64_t count, uint32_t peerRank)
{
    HcclOpDesc sendDesc;
    HcclOpDescInit(&sendDesc);
    sendDesc.p2p.cmdType = HCCL_CMD_SEND;
    sendDesc.p2p.buffer = sendBuf;
    sendDesc.p2p.count = count;
    sendDesc.p2p.dataType = HCCL_DATA_TYPE_FP32;
    sendDesc.p2p.remoteRank = peerRank;

    HcclOpDesc recvDesc;
    HcclOpDescInit(&recvDesc);
    recvDesc.p2p.cmdType = HCCL_CMD_RECEIVE;
    recvDesc.p2p.buffer = recvBuf;
    recvDesc.p2p.count = count;
    recvDesc.p2p.dataType = HCCL_DATA_TYPE_FP32;
    recvDesc.p2p.remoteRank = peerRank;

    HCCLCHECK(HcclGroupStart());
    HCCLCHECK(HcclGroupEnqueueOp(hcclComm, &sendDesc, stream, (void*)BatchSendRecvExec));
    HCCLCHECK(HcclGroupEnqueueOp(hcclComm, &recvDesc, stream, (void*)BatchSendRecvExec));
    HCCLCHECK(HcclGroupEnd());

    return HCCL_SUCCESS;
}
```
