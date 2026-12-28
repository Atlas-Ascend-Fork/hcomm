# HcclRankGraphGetLayers

<!-- md-trans-meta sourceCommit=ab5449dfa640ed05c084d2f7322ca48b3dddf3ac translatedAt=2026-12-07T11:45:46.111Z pushedAt=2026-12-18T03:12:45.350Z nl=2 -->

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

Queries the list of topology layer IDs containing the current rank and the number of topology layers.

![Topology model](figures/topo_model.png)

Taking the preceding topology model as an example, it contains two topology layers: Layer 0 and Layer 1. After this API is called, the returned topology layer ID list is \[0,1\], and the number of topology layers is 2.

## Prototype

```c
HcclResult HcclRankGraphGetLayers(HcclComm comm, uint32_t **netLayers, uint32_t *netLayerNum)
```

## Parameters

| Parameter | Input/Output | Description |
| --- | --- | --- |
| comm | Input | Communicator where the current rank resides.<br>The HcclComm type is defined as follows:<br>typedef void *HcclComm; |
| netLayers | Output | Topology layer ID list. |
| netLayerNum | Output | Number of topology layer IDs. |

## Return Value

[HcclResult](../../../comm_mgr_c/data_type_definition/HcclResult.md): The API returns **HCCL_SUCCESS** on success, and other values on failure.

## Constraints

- On Ascend 950PR&950DT products, after layer selection is configured, only the allowed layers actually built for the current rank are returned. Disabled layers (including layer 0) are not included, and layer numbers are not renumbered.
- The returned memory is managed by the library. The caller must not release it.
- The returned result is read-only data cached by parameter within the communicator. The result returned by each call does not change. Subsequent calls within the same communicator (regardless of whether the parameters are the same) do not invalidate the returned result. Each communicator caches data independently without affecting others.
- **comm** must be a valid communicator handle (obtained through the communicator creation API and kept valid during the call). Do not pass a null pointer, wild pointer, or destroyed handle.
- The pointer becomes invalid only when the snapshot is restored and rebuilt or when the communicator is destroyed. Snapshot restoration/destruction must not be concurrent with queries.
- The returned memory must not be modified. No deep copy is required before cross-thread use.
- Thread safety: On Ascend 950PR&950DT products, concurrent calls to this API by multiple threads within the same communicator are safe. Atlas A2 and Atlas A3 products do not support concurrent calls by multiple threads.
- Communicator destruction (**HcclCommDestroy**) must not be used with this API concurrently. Before destruction, ensure that all query threads have finished all calls to the communicator.

## Example

Take the topology model in [Function Description](#function-description) as an example:

```c
HcclComm comm;
uint32_t *netLayers;
uint32_t layerNum;
HcclRankGraphGetLayers(comm, &netLayers, &layerNum);
// netLayers=[0,1], layerNum=2
```
