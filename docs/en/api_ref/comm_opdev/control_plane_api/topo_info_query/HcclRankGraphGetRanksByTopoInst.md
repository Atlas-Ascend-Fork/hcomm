# HcclRankGraphGetRanksByTopoInst

<!-- md-trans-meta sourceCommit=ab5449dfa640ed05c084d2f7322ca48b3dddf3ac translatedAt=2026-12-07T11:47:20.988Z pushedAt=2026-12-18T03:12:45.352Z nl=2 -->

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

Given a communicator and a topology layer ID, queries the rank information contained in the specified topology instance corresponding to the current rank.

## Prototype

```c
HcclResult HcclRankGraphGetRanksByTopoInst(HcclComm comm, uint32_t netLayer, uint32_t topoInstId, uint32_t **ranks, uint32_t *rankNum)
```

## Parameters

| Parameter | Input/Output | Description |
| --- | --- | --- |
| comm | Input | Communicator.<br>The HcclComm type is defined as follows:<br>typedef void *HcclComm; |
| netLayer | Input | Topology layer ID. |
| topoInstId | Input | Topology instance ID (existing in the topology file). |
| ranks | Output | List of ranks contained in the corresponding topology instance. |
| rankNum | Output | Number of ranks. |

## Return Value

[HcclResult](../../../comm_mgr_c/data_type_definition/HcclResult.md): The API returns **HCCL_SUCCESS** on success, and other values on failure.

## Constraints

- When virtual grouping is enabled and a virtual group exists at the query layer, only the intersection of the specified topology instance and the virtual group to which the current rank belongs is returned. If the intersection is empty, **HCCL_E_NOT_FOUND** is returned. The caller must check the return code before using the output parameters.
- On Ascend 950PR&950DT products, after layer selection is configured, querying a disabled layer (including `netLayer=0`) returns `HCCL_E_PARA`, and the reserved local group members are not used to replace the members of the topology instance at that layer.
- The returned memory is managed by the library. The caller must not release it.
- The returned result is read-only data cached by parameters within the communicator. The result returned by each call does not change thereafter. Subsequent calls within the same communicator (regardless of whether the parameters are the same) will not invalidate the previously returned result. Each communicator caches data independently and does not affect others.
- **comm** must be a valid communicator handle (obtained through the communicator creation API and kept valid during the call). Do not pass a null pointer, wild pointer, or destroyed handle.
- The pointer becomes invalid only when the snapshot is restored and rebuilt or when the communicator is destroyed, and snapshot restoration/destruction must not be concurrent with the query.
- The returned memory must not be modified. No deep copy is required before cross-thread use.
- Thread safety: On Ascend 950PR&950DT products, concurrent calls to this API by multiple threads within the same communicator are safe. Atlas A2 and Atlas A3 products do not support concurrent calls by multiple threads.
- Communicator destruction (**HcclCommDestroy**) must not be concurrent with this API. Before destruction, ensure that all query threads have finished all calls to the communicator.

## Example

```c
 //8-device communicator, the same 8p Mesh
HcclComm comm;
uint32_t netLayer = 0;
uint32_t topoInstId = 0;
uint32_t *ranks;
uint32_t rankNum;
HcclRankGraphGetRanksByTopoInst(comm, netLayer, topoInstId, &ranks, &rankNum);
 // ranks = [0,1,2,…,7],  rankNum=8
```
