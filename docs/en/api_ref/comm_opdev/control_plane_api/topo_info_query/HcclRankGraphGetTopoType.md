# HcclRankGraphGetTopoType

<!-- md-trans-meta sourceCommit=ab5449dfa640ed05c084d2f7322ca48b3dddf3ac translatedAt=2026-12-07T11:48:21.364Z pushedAt=2026-12-18T03:12:45.354Z nl=2 -->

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

## Description

Given a communicator and a topology layer ID, queries the topology type corresponding to the current rank in the specified topology instance.

## Function Prototype

```c
HcclResult HcclRankGraphGetTopoType(HcclComm comm, uint32_t netLayer, uint32_t topoInstId, CommTopo *topoType)
```

## Parameters

| Parameter | Input/Output | Description |
| --- | --- | --- |
| comm | Input | Communicator.<br>The HcclComm type is defined as follows:<br>typedef void *HcclComm; |
| netLayer | Input | Topology layer ID. |
| topoInstId | Input | Topology instance ID. |
| topoType | Output | Topology type.<br>For the definition of the CommTopo type, see [CommTopo](../../datatype_definition/CommTopo.md). |

## Return Value

[HcclResult](../../../comm_mgr_c/data_type_definition/HcclResult.md): The API returns **HCCL_SUCCESS** on success, and other values on failure.

## Constraints

- On Ascend 950PR&950DT products, after layer selection is configured, querying a disabled layer (including `netLayer=0`) returns `HCCL_E_PARA`; retaining local group information does not mean that the topology instance and its type at that layer can still be queried.
- **comm** must be a valid communicator handle (obtained through the communicator creation API and kept valid during the call). Do not pass a null pointer, wild pointer, or destroyed handle.
- Thread safety: On Ascend 950PR&950DT products, concurrent calls to this API from multiple threads within the same communicator are safe; Atlas A2 products and Atlas A3 products do not support concurrent calls from multiple threads.
- Communicator destruction (**HcclCommDestroy**) must not run concurrently with this API.

## Example

```c
HcclComm comm;
CommTopo topoType;
HcclRankGraphGetTopoType(comm, 0, 0, &topoType); // topoType=1 (1DMesh)
```
