# HcclGetRankSize

<!-- md-trans-meta sourceCommit=8e6429ce52315c2dee39acbce2ce8c5753423e85 translatedAt=2026-12-07T11:16:22.832Z pushedAt=2026-12-18T03:12:45.298Z nl=2 -->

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
- Atlas inference products: Supported
<!-- end id4 -->
<!-- npu="910" id5 -->
- Atlas training products: Supported
<!-- end id5 -->

## Description

Queries the total number of ranks in a specified communicator.

## Function Prototype

```c
HcclResult HcclGetRankSize(HcclComm comm, uint32_t* rankSize)
```

## Parameters

| Parameter | Input/Output | Description |
| --- | --- | --- |
| comm | Input | Communicator in which the collective communication operation is performed.<br>For the definition of the HcclComm type, see [HcclComm](./data_type_definition/HcclComm.md). |
| rankSize | Output | Output address pointer to the total number of ranks in the specified communicator. |

## Return Value

[HcclResult](./data_type_definition/HcclResult.md): The API returns **HCCL_SUCCESS** on success, and other values on failure.

## Constraints

- **comm** must be a valid communicator handle (obtained through the communicator creation API and kept valid during the call). Do not pass a null pointer, wild pointer, or destroyed handle.
<!-- npu="950" id6 -->
- For Ascend 950PR&950DT products, the same communicator supports concurrent calls to this API from multiple threads.
<!-- end id6 -->
<!-- npu="A3,910b" id7 -->
- For Atlas A2 products and Atlas A3 products, concurrent calls to this API from multiple threads are not supported.
<!-- end id7 -->
- Communicator destruction (**HcclCommDestroy**) must not run concurrently with this API.

## Example

```c
// Initialize the communicator.
HcclComm comm;
// Obtain the number of ranks in the communicator.
uint32_t rankSize;
HcclGetRankSize(comm, &rankSize);
```
