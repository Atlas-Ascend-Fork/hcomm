# HcclRankGraphGetLinks

<!-- md-trans-meta sourceCommit=001d6f6c81afb2b9bdc1841e6408d6a6936b1447 translatedAt=2026-12-07T11:45:57.645Z pushedAt=2026-12-18T03:12:45.351Z nl=2 -->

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

Given a communicator and a topology layer ID, queries the communication link information between the source rank and the destination rank.

Take Atlas A3 products as an example:

- Example 1: The source rank and destination rank are in two different SuperPoDs.

  netLayer = 0, no connection.

  netLayer = 1, no connection.

  netLayer = 2, RDMA connection.

- Example 2: The source rank and destination rank are in the same SuperPoD but not in the same AI server.

  netLayer = 0, no connection.

  netLayer = 1, HCCS connection.

  netLayer = 2, no connection.

- Example 3: The source rank and destination rank are in the same AI server but not in the same NPU.

  netLayer = 0, HCCS connection.

  netLayer = 1, no connection.

  netLayer = 2, no connection.

## Prototype

```c
HcclResult HcclRankGraphGetLinks(HcclComm comm, uint32_t netLayer, uint32_t srcRank, uint32_t dstRank, CommLink **links, uint32_t *linkNum)
```

## Parameters

| Parameter | Input/Output | Description |
| --- | --- | --- |
| comm | Input | Communicator.<br>The HcclComm type is defined as follows:<br>typedef void *HcclComm; |
| netLayer | Input | Topology layer ID. |
| srcRank | Input | Source rank ID. |
| dstRank | Input | Destination rank ID. |
| links | Output | Communication link list.<br>For the definition of the CommLink type, see [CommLink](../../datatype_definition/CommLink.md). |
| linkNum | Output | Number of communication links. |

## Return Value

[HcclResult](../../../comm_mgr_c/data_type_definition/HcclResult.md): The API returns **HCCL_SUCCESS** on success, and other values on failure.

## Constraints

- On Ascend 950PR&950DT products, when querying any layer, if `srcRank == dstRank`, the API returns `HCCL_E_PARA`.
- On Ascend 950PR&950DT products, after layer 0 is disabled, when querying `netLayer=0`, if local ownership information is retained and the source and destination ranks are valid and different, the API returns `HCCL_SUCCESS`, but `links=NULL` and `linkNum=0`, and no layer 0 communication link is provided; if there is no local ownership information, the API returns `HCCL_E_PARA`.
- The returned memory is managed by the library. The caller must not release it.
- The returned result is read-only data cached by parameter within the communicator. The result returned by each call does not change; subsequent calls within the same communicator (regardless of whether the parameters are the same) do not invalidate the already returned result. Each communicator caches data independently and does not affect others.
- On Ascend 950PR&950DT products, the order of the returned links list is as follows: P2P links come first and keep their original relative order; CLOS links are appended in descending order of the number of source endpoint ports.
- **comm** must be a valid communicator handle (obtained through the communicator creation API and kept valid during the call). Do not pass a null pointer, wild pointer, or destroyed handle.
- The pointer is invalidated only upon snapshot restore/rebuild or communicator destruction, and snapshot restore/destruction must not be concurrent with the query.
- The returned memory must not be modified; no deep copy is required before cross-thread use.
- Thread safety: On Ascend 950PR&950DT products, concurrent calls to this API by multiple threads within the same communicator are safe; Atlas A2 products and Atlas A3 products do not support concurrent calls by multiple threads.
- Communicator destruction (**HcclCommDestroy**) must not be concurrent with this API. Before destruction, ensure that all query threads have finished all calls to the communicator.

## Example

```c
HcclComm comm;
CommLink *links;
uint32_t linkNum;
uint32_t netlayer = 0;
// Query the links between rank0 and rank1 within the machine.
HcclRankGraphGetLinks(comm, netlayer, 0, 1, &links, &linkNum);
```
