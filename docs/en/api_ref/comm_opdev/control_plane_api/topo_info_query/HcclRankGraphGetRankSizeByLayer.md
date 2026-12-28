# HcclRankGraphGetRankSizeByLayer

<!-- md-trans-meta sourceCommit=ab5449dfa640ed05c084d2f7322ca48b3dddf3ac translatedAt=2026-12-07T11:47:33.228Z pushedAt=2026-12-18T03:12:45.353Z nl=2 -->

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

## Description

Given a communicator and a topology layer ID, returns the number of ranks in the topology instance where the current rank resides at this layer.

![Topology model](figures/topo_model.png)

Take the preceding topology model as an example:

- Layer 0 contains two topology instances. For ease of understanding, the topology instance IDs are defined as 0 and 1.
- Layer 1 contains one topology instance.

Assume that this API is called on rank 0. If layer 0 is specified, the API returns 3 as the number of ranks. If layer 1 is specified, the API returns 6 as the number of ranks.

## Function Prototype

```c
HcclResult HcclRankGraphGetRankSizeByLayer(HcclComm comm, uint32_t netLayer, uint32_t *rankNum)
```

## Parameters

| Parameter | Input/Output | Description |
| --- | --- | --- |
| comm | Input | Communicator.<br>The HcclComm type is defined as follows:<br>typedef void *HcclComm; |
| netLayer | Input | Topology layer ID. |
| rankNum | Output | Number of ranks. |

## Return Value

[HcclResult](../../../comm_mgr_c/data_type_definition/HcclResult.md): The API returns **HCCL_SUCCESS** on success, and other values on failure.

## Constraints

- On Ascend 950PR&950DT products, after layer 0 is disabled, when local ownership information is retained, `netLayer=0` still returns the number of members in the group where this rank is located (a subdomain counts only its own members); this does not mean that layer 0 can be used for communication. When no local ownership information exists, `HCCL_E_PARA` is returned.
- **comm** must be a valid communicator handle (obtained through the communicator creation API and kept valid during the call). Do not pass a null pointer, wild pointer, or destroyed handle.
- Thread safety: On Ascend 950PR&950DT products, concurrent calls to this API by multiple threads in the same communicator are safe; Atlas A2 products and Atlas A3 products do not support concurrent calls by multiple threads.
- Communicator destruction (**HcclCommDestroy**) must not run concurrently with this API.

## Example

Take the topology model in [Description](#description) as an example:

```c
HcclComm comm;
uint32_t rankNum;
HcclRankGraphGetRankSizeByLayer(comm, 0, &rankNum);
// rankNum=3
HcclRankGraphGetRankSizeByLayer(comm, 1, &rankNum);
// rankNum=6
```
