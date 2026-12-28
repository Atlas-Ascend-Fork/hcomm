# HcommAicpuTsTaskCacheStart

<!-- md-trans-meta sourceCommit=3de7d4b5ffd7a7a9557c126819f17d2e46a5845f translatedAt=2026-12-07T12:19:36.854Z pushedAt=2026-12-18T03:12:45.411Z nl=2 -->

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

Notifies the AI CPU Task Cache to start caching tasks in the cache miss scenario. This API is called before operator expansion. It saves the passed-in memory base address and size information to a cache entry. The SQE/WQE issued during subsequent operator expansion are then captured and cached.

## Function Prototype

```c
HcommResult HcommAicpuTsTaskCacheStart(const char *tag, void **addrs, uint64_t *sizes, uint64_t count)
```

## Parameters

| Parameter | Input/Output | Description |
| --- | --- | --- |
| tag | Input | Cache identifier, which must be consistent with the **tag** passed to **HcommAicpuTsTaskCacheLookup**. |
| addrs | Input | Array of memory addresses. The first two entries are the local-end user input/output base addresses. In the non-V format, when carrying remote memory, subsequent entries are arranged in input/output pairs by rank. In the V format, the send address and receive address of each rank are appended. See below for details. Both formats all allow base address values of 0. The array pointer itself cannot be null. |
| sizes | Input | Byte counts corresponding to addrs one by one. In the non-V format, each entry is the size of the corresponding memory segment. In the V format, the first two entries are the complete user buffer size, and subsequent entries are the byte count of each rank. |
| count | Input | In the non-V format, the array length: 2 when it is local-end memory only, or `2 + 2 * rankSize` when carrying remote memory, which must be even. In the V format, `(UINT64_C(1) << 63) \| (2 + 2 * rankSize)`. |

### V Format and Byte Unit

The most significant bit of count is the V format flag, and the lower 63 bits indicate the actual array length. For the V format, the rankSize range is `1~262144`. The resource limit of this parameter covers the current 256K rank scale, and the four V metadata arrays total at most 8 MiB; if the limit is exceeded, **HCCL_E_PARA** is returned before reading peer metadata or allocating the parse array. The caller must still ensure that the actual array length is consistent with count. The arrays are arranged in rank order as follows:

| Array Subscript | addrs | sizes |
| --- | --- | --- |
| 0 | input base address | input complete byte count |
| 1 | output base address | output complete byte count |
| 2 + r | input base address + sdisplsBytes[r] | sendCountsBytes[r] |
| 2 + rankSize + r | output base address + rdisplsBytes[r] | recvCountsBytes[r] |

HCOMM does not perceive the operator data type. The caller must multiply the send-side count/displ by the sendType byte count and the receive-side count/displ by the recvType byte count, and check for overflow in the multiplication and address addition before passing them in. HCOMM recovers sendCounts/recvCounts through sizes and recovers sdispls/rdispls by subtracting the corresponding base address from the address; all four arrays are in bytes. The appended items are metadata only and do not participate in address matching as remote memory segments.

The range corresponding to a non-zero count must be within the complete user buffer. The offset of a zero count may be outside the buffer, but the address arithmetic must not overflow; this item does not indicate actual memory access. Both recording and [Execute playback](HcommAicpuTsTaskCacheExecute.md#constraints) allow a base address of 0, and whether a side has data is not determined by whether the base address is 0.

### Non-V Format and Remote Memory Layout

When the most significant bit of count is not set, the format is non-V, and the V format is not inferred from the array length. When count is 2, only the local input/output is included. When count is greater than 2, the remote memory layout in graph mode is used, count must be even, and `rankSize = (count - 2) / 2` must not exceed 262144; otherwise, HCCL_E_PARA is returned. The limit check is performed before reading memory segments and allocating the cache array. The arrays are arranged as follows, where `0 <= r < rankSize` and r is the rank number of the channel peer end:

| Array Subscript/Index | addrs | sizes |
| --- | --- | --- |
| 0 | Local input base address | Local input byte count |
| 1 | Local output base address | Local output byte count |
| 2 + 2 * r | Input base address of rank r | Input byte count of rank r |
| 3 + 2 * r | Output base address of rank r | Output byte count of rank r |

Remote slots are indexed by rank number, not compressed by the actually accessed peer permutation, and must cover all peer ranks used by the recorded task. When recording the WQE, the peer rank is queried through the channel, and remote addresses are matched only within the two slots corresponding to that rank, avoiding ownership confusion when different ranks use the same virtual address. The remote rank query callback is registered by **HcommAcquireComm** in the calling thread, and recording must be completed between **HcommAcquireComm** and **HcommReleaseComm** in the same thread. The registration of channel-to-peer-rank is written by the channel recording process, and the channel must be established and recorded before recording.

In normal format, a zero-base-address memory segment participates in address matching as `[0, sizes[i])`. A base address of 0 does not indicate that other addresses are automatically filled in; the caller must ensure that the addresses and communication resources ultimately accessed by the task are valid.

During playback in normal format, for memory segments whose addresses need to be refreshed, the registration information is queried by the new base address, and the local token id and remote objId/token value in the WQE are refreshed. Tokens that do not match a dynamic memory segment maintain their recorded values. During playback in V format, the tokens in the recorded WQE are reused. Notification tokens are not refreshed along with data addresses, and communication resources and notification tokens must remain valid during cache reuse. In V format, the recorded data tokens must also remain valid.

## Return Value

**HcommResult**: This API returns **0** on success and other values on failure.

## Constraints

1. This API can be called only on the device side in AI CPU mode.
2. This API is called only in the cache miss scenario (that is, when **HcommAicpuTsTaskCacheLookup** returns **isHit** as **false**). Otherwise, an error is returned.
3. The **tag** must be consistent with the **tag** passed to **HcommAicpuTsTaskCacheLookup**. Otherwise, an error is returned.
4. This API must be used together with **HcommAicpuTsTaskCacheEnd**, with the operator expansion performed between the two calls.
5. If the AI CPU Task Cache is full, no new cache entry is added. In this case, operator expansion still executes normally but is not cached.
6. For the V format, the caller must use a warm-up operator with non-zero send and receive counts for all peers to record a complete task template, and must ensure through admission that each remote peer has at most one valid channel, that data does not require loop splitting, and that communication resources remain unchanged during cache reuse.
7. The non-V format supports input/output that are fully at the same address or partially overlapping, and the caller must ensure that the operator and algorithm support this layout. The input/output of the local end and of each rank when carrying remote memory must maintain the overlap layout from recording during playback. For details, see [Execute constraint description](HcommAicpuTsTaskCacheExecute.md#constraints).
8. When parameter parsing or entry initialization returns an error code, the uncommitted entries and recording context of this tag are cleaned up, allowing Lookup and recording to be performed again. Committed entries are unaffected.

## Example

```c
const char *tag = "op_tag_example";
void *addrs[] = {inputAddr, outputAddr};
uint64_t sizes[] = {inputSize, outputSize};
uint64_t count = 2;

// Start caching on a cache miss.
if (HcommAicpuTsTaskCacheStart(tag, addrs, sizes, count) != HCCL_SUCCESS) {
    return 1;
}

// Perform operator expansion (issue SQE/WQE, etc.).
// ...

// End caching.
HcommAicpuTsTaskCacheEnd(tag);
```
