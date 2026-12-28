# HcclRankGraphGetTopoInstsByLayer

<!-- md-trans-meta sourceCommit=ab5449dfa640ed05c084d2f7322ca48b3dddf3ac translatedAt=2026-12-07T11:48:10.087Z pushedAt=2026-12-18T03:12:45.354Z nl=2 -->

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

Given a communicator and a topology layer ID, queries the set of topology instances where the current rank resides.

## Prototype

```c
HcclResult HcclRankGraphGetTopoInstsByLayer(HcclComm comm, uint32_t netLayer, uint32_t **topoInsts, uint32_t *topoInstNum)
```

## Parameters

| Parameter | Input/Output | Description |
| --- | --- | --- |
| comm | Input | Communicator.<br>The HcclComm type is defined as follows:<br>typedef void *HcclComm; |
| netLayer | Input | Topology layer ID. |
| topoInsts | Output | Topology instance list. |
| topoInstNum | Output | Number of topology instances. |

## Return Value

[HcclResult](../../../comm_mgr_c/data_type_definition/HcclResult.md): The API returns **HCCL_SUCCESS** on success, and other values on failure.

## Constraints

- On Ascend 950PR&950DT products, after layer selection is configured, querying a disabled layer (including `netLayer=0`) returns `HCCL_E_PARA`, and the retained local grouping information will not be returned as the topology instance of that layer.
- The returned memory is managed by the library. The caller must not release it.
- The returned result is read-only data cached by parameter within the communicator. The result returned by each call does not change; subsequent calls within the same communicator (regardless of whether the parameters are the same) will not invalidate the already returned result. Each communicator caches independently and does not affect the others.
- **comm** must be a valid communicator handle (obtained through the communicator creation API and kept valid during the call). Do not pass a null pointer, wild pointer, or destroyed handle.
- The pointer becomes invalid only when the snapshot is restored and rebuilt or when the communicator is destroyed, and snapshot restoration/destruction must not be used with concurrent queries.
- The returned memory must not be modified; no deep copy is required before cross-thread use.
- Thread safety: On Ascend 950PR&950DT products, concurrent calls to this API by multiple threads in the same communicator are safe; Atlas A2 and Atlas A3 products do not support concurrent calls by multiple threads.
- Communicator destruction (**HcclCommDestroy**) must not be used with concurrent calls to this API. Before destruction, ensure that all query threads have finished all calls to the communicator.

## Example

```c
HcclComm comm;
uint32_t netLayer = 0;
uint32_t *topoInsts = nullptr;
uint32_t topoInstNum = 0;
// Defaults to 0 when topoInstanceId is not configured in the topo file.
HcclRankGraphGetTopoInstsByLayer(comm, netLayer, &topoInsts, &topoInstNum); 
// topoInsts = [0], topoInstNum = 1
```
