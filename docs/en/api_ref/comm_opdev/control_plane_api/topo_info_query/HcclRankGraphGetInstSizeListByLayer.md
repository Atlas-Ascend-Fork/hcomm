# HcclRankGraphGetInstSizeListByLayer

<!-- md-trans-meta sourceCommit=e64bd70089bc3d9159172d10449f83bb101b0f43 translatedAt=2026-12-07T11:45:19.036Z pushedAt=2026-12-18T03:12:45.350Z nl=2 -->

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

Given a communicator and a topology layer number, queries the number of topology instances at this layer and the number of ranks contained in each instance.

<!-- npu="950" id6 -->
When a virtual group view is created at this layer, the API returns the list of rank numbers contained in each virtual segment group, and `listSize` is the number of virtual groups. A virtual segment group is formed within each original topology instance by sorting ranks in ascending order of rank ID and then dividing them based on contiguity, without merging across instances. The returned list is sorted in ascending order of the starting rank ID of each group. Layers without a virtual group view retain the semantics of the original topology instance.

For example, two topology instances at an intermediate layer contain ranks `{0,1,2,3,8,9,10,11}` and `{4,5,6,7,12,13,14,15}`, respectively. After a virtual group view is created, the API returns `instSizeList=[4,4,4,4]` and `listSize=4`, instead of `[8,8]` and `2` corresponding to the original topology instances.
<!-- end id6 -->

![Topology model](figures/topo_model.png)

Take the preceding topology model as an example:

- Layer 0 contains two topology instances. For ease of understanding, the topology instance IDs are defined as 0 and 1, and each instance contains three ranks.
- Layer 1 contains one topology instance, which contains six ranks.

## Prototype

```c
HcclResult HcclRankGraphGetInstSizeListByLayer(HcclComm comm, uint32_t netLayer, uint32_t **instSizeList, uint32_t *listSize)
```

## Parameters

| Parameter | Input/Output | Description |
| --- | --- | --- |
| comm | Input | Communicator.<br>The **HcclComm** type is defined as follows:<br>typedef void *HcclComm; |
| netLayer | Input | Topology layer ID. |
| instSizeList | Output | List of the number of ranks contained in each topology instance at this layer. |
| listSize | Output | Size of `instSizeList`, that is, the number of topology instances contained at this layer. |

<!-- npu="950" id7 -->
When a virtual group view is created at this layer, `instSizeList` is the list of rank numbers contained in each contiguous virtual segment group, and `listSize` is the number of virtual groups.
<!-- end id7 -->

## Return Value

[HcclResult](../../../comm_mgr_c/data_type_definition/HcclResult.md): The API returns **HCCL_SUCCESS** on success, and other values on failure.

## Constraints

<!-- npu="950" id8 -->
- On Ascend 950PR&950DT products, the virtual grouping policy is enabled when the communicator rank graph is built through the **RootInfoDetect** path, and is not enabled when it is built through the rank table file path. Sub-communicators inherit this policy. When a snapshot contains the grouping policy, the policy is retained upon restore. Snapshots saved by earlier versions do not contain the grouping policy; upon restore, virtual grouping is disabled and the size list of the original topology instance is returned.
- The current virtual grouping policy skips the lowest level that the current rank joins, and uses the physical SuperPoD layer as the upper bound of segmentation: for the remaining joined levels not exceeding the upper bound (including the upper bound layer itself), the API determines whether a virtual group needs to be created, while levels exceeding the upper bound retain the semantics of the original topology instance. A virtual group view is created for a layer only when at least one topology instance at that layer contains non-contiguous rank IDs. When querying the lowest level, a level exceeding the upper bound, or a layer where rank IDs within each instance are all contiguous, the API still returns the size list of the original topology instance. When the current rank joins only one level, the API also returns the size list of the original topology instance.
- The virtual group view is built before rank graph initialization completes, and is not rebuilt after initialization completes. The following constraints on parameter cache, unchanged results, and pointer validity also apply to virtual grouping results.
<!-- end id8 -->

- On Ascend 950PR&950DT products, after layer 0 is disabled, when local ownership information is retained, `netLayer=0` still returns the member number list and the number of groups of each group in the current communicator (a sub-communicator counts only its own members). This does not mean that layer 0 has communicable topology instances. When there is no local ownership information, `HCCL_E_PARA` is returned.
- The returned memory is managed by the library. The caller must not release it.
- The returned result is read-only data cached by the `netLayer` parameter within the communicator. The result returned by each call no longer changes. Subsequent calls within the same communicator (regardless of whether the parameters are the same) do not invalidate the result already returned. Each communicator caches data independently and does not affect other communicators.
- **comm** must be a valid communicator handle (obtained through the communicator creation API and kept valid during the call). Do not pass a null pointer, wild pointer, or destroyed handle.
- The pointer becomes invalid only when the snapshot is restored and rebuilt or when the communicator is destroyed, and snapshot restore/destruction must not be concurrent with queries.
- The returned memory must not be modified. No deep copy is required before cross-thread use.
- Thread safety: On Ascend 950PR&950DT products, concurrent calls to this API by multiple threads in the same communicator are safe. Atlas A2 products and Atlas A3 products do not support concurrent calls by multiple threads.
- Communicator destruction (**HcclCommDestroy**) must not be concurrent with this API. Before destruction, ensure that all query threads have finished all calls to this communicator.

## Example

Take the topology model in [Function Description](#function-description) as an example:

```c
HcclComm comm;
uint32_t *instSizeList;
uint32_t listSize;
HcclRankGraphGetInstSizeListByLayer(comm, 0, &instSizeList, &listSize);
// instSizeList=[3,3], listSize=2
HcclRankGraphGetInstSizeListByLayer(comm, 1, &instSizeList, &listSize);
// instSizeList=[6], listSize=1
```
