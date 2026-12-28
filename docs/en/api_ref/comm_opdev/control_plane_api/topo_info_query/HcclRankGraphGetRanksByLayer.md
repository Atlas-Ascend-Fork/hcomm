# HcclRankGraphGetRanksByLayer

<!-- md-trans-meta sourceCommit=ab5449dfa640ed05c084d2f7322ca48b3dddf3ac translatedAt=2026-12-07T11:46:50.630Z pushedAt=2026-12-18T03:12:45.352Z nl=2 -->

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

## Function Description

Given a communicator and a topology layer ID, returns the list of all rank IDs and the number of ranks in the topology instance where the current rank resides at this layer.

![Topology model](figures/topo_model.png)

Take the preceding topology model as an example:

- Layer 0 contains two topology instances. For ease of understanding, the topology instance IDs are defined as 0 and 1.
- Layer 1 contains one topology instance.

Assume that this API is called on rank 0. If layer 0 is specified, the API returns the rank ID list \[0,1,2\] and the rank quantity 3. If layer 1 is specified, the API returns the rank ID list \[0,1,2,3,4,5\] and the rank quantity 6.

## Prototype

```c
HcclResult HcclRankGraphGetRanksByLayer(HcclComm comm, uint32_t netLayer, uint32_t **ranks, uint32_t *rankNum)
```

## Parameters

| Parameter | Input/Output | Description |
| --- | --- | --- |
| comm | Input | Communicator.<br>The HcclComm type is defined as follows:<br>typedef void *HcclComm; |
| netLayer | Input | Topology layer ID. |
| ranks | Output | Rank ID list. |
| rankNum | Output | Number of ranks. |

## Return Value

[HcclResult](../../../comm_mgr_c/data_type_definition/HcclResult.md): The API returns **HCCL_SUCCESS** on success, and other values on failure.

## Constraints

- On Ascend 950PR&950DT products, after layer 0 is disabled, when local ownership information is retained, `netLayer=0` still returns the members and number of the group to which this rank belongs (a subdomain contains only its subdomain members); this does not mean that layer 0 can be used for communication. When no local ownership information exists, `HCCL_E_PARA` is returned.
- The returned memory is managed by the library. The caller must not release it.
- The returned result is read-only data cached by parameter within the communicator. The result returned by each call does not change thereafter; subsequent calls within the same communicator (regardless of whether the parameters are the same) do not invalidate the already returned result. Each communicator caches independently and does not affect the others.
- **comm** must be a valid communicator handle (obtained through the communicator creation API and kept valid during the call). Do not pass a null pointer, wild pointer, or destroyed handle.
- The pointer is invalidated only upon snapshot restore/rebuild or communicator destruction, and snapshot restore/destruction must not be concurrent with queries.
- The returned memory must not be modified; no deep copy is required before use across threads.
- Thread safety: On Ascend 950PR&950DT products, concurrent calls to this API from multiple threads within the same communicator are safe; Atlas A2 and Atlas A3 products do not support concurrent calls from multiple threads.
- Communicator destruction (**HcclCommDestroy**) must not be concurrent with this API. Before destruction, ensure that all query threads have finished all calls to the communicator.

## Example

Take the topology model in [Function Description](#function-description) as an example.

For rank 0:

```c
HcclComm commTp;
uint32_t* ranks = nullptr;
uint32_t rankNum;
HcclRankGraphGetRanksByLayer(commTp, 0, &ranks, &rankNum);
// For level-0 topology, ranks=[0,1,2], rankNum=3
HcclRankGraphGetRanksByLayer(commTp, 1, &ranks, &rankNum);
// For level-1 topology, ranks=[0,1,2,3,4,5], rankNum=6
```

For rank 3:

```c
HcclComm commTp;
uint32_t* ranks = nullptr;
uint32_t rankNum;
HcclRankGraphGetRanksByLayer(commTp, 0, &ranks, &rankNum);
// For level-0 topology, ranks=[3,4,5], rankNum=3
HcclRankGraphGetRanksByLayer(commTp, 1, &ranks, &rankNum);
// For level-1 topology, ranks=[0,1,2,3,4,5], rankNum=6
```
