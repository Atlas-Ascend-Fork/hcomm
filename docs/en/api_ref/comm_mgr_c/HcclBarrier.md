# HcclBarrier

<!-- md-trans-meta sourceCommit=6edcbcca3aa662530512e7caaa92ac1a14dec51e translatedAt=2026-12-07T11:05:26.241Z pushedAt=2026-12-18T03:12:45.278Z nl=2 -->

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
- Atlas training products: Supported
<!-- end id5 -->

## Description

Blocks the streams of all ranks in the specified communicator until all ranks have dispatched and executed this operation.

## Function Prototype

```c
HcclResult HcclBarrier(HcclComm comm, aclrtStream stream)
```

## Parameters

| Parameter | Input/Output | Description |
| --- | --- | --- |
| comm | Input | Communicator where the collective communication operation is performed.<br>For the definition of the HcclComm type, see [HcclComm](./data_type_definition/HcclComm.md). |
| stream | Input | Stream used by this rank. |

## Return Value

[HcclResult](./data_type_definition/HcclResult.md): The API returns **HCCL_SUCCESS** on success, and other values on failure.

## Constraints

- **comm** must be a valid communicator handle (obtained through the communicator creation API and kept valid during the call). Do not pass a null pointer, wild pointer, or destroyed handle.

## Example

```c
HcclComm comm;
aclrtStream stream;
aclrtCreateStream(&stream);

// Submit the communication task to this stream, for example, HcclAllReduce.
// ...

// Block until all ranks have performed the Barrier operation.
HcclBarrier(comm, stream);
```
