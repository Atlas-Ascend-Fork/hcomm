# HcommAicpuTsTaskCacheExecute

<!-- md-trans-meta sourceCommit=3de7d4b5ffd7a7a9557c126819f17d2e46a5845f translatedAt=2026-12-07T12:18:16.892Z pushedAt=2026-12-18T03:12:45.409Z nl=2 -->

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

In the cache hit scenario, this API refreshes the cached task based on the newly passed in memory address information and delivers it for execution. The API refreshes the address fields in SQE/WQE based on the new memory base address. In normal format, it queries registration information by the new base address and refreshes the local token id and remote objId/token value in the data WQEs that require address change. In V format, it follows the recorded token, and then submits all tasks for execution in the delivery order.

## Function Prototype

```c
HcommResult HcommAicpuTsTaskCacheExecute(const char *tag, void **addrs, uint64_t *sizes, uint64_t count)
```

## Parameters

| Parameter | Input/Output | Description |
| --- | --- | --- |
| tag | Input | Cache identifier, which must be consistent with the **tag** passed to **HcommAicpuTsTaskCacheLookup**. |
| addrs | Input | New memory address array, with the same layout as [Start](HcommAicpuTsTaskCacheStart.md). For the non-V format, the first two items are the local input/output; when carrying remote memory, `addrs[2 + 2 * r]` and `addrs[3 + 2 * r]` are the input/output base addresses of rank r, respectively. For the V format, the first two items are input/output, followed by the addresses of each rank for sending and receiving. Both formats allow base address values of 0; the array pointer itself cannot be null. |
| sizes | Input | Byte count corresponding to addrs. For the non-V format, each item must be consistent with recording; for the V format, the appended items are used to restore sendCounts/recvCounts, and the addresses minus the corresponding base addresses restore sdispls/rdispls in bytes. |
| count | Input | Same format and length as Start. For the non-V format, it is the array length: 2 when only local memory is used, and `2 + 2 * rankSize` when carrying remote memory; if it is odd and greater than 2, HCCL_E_PARA is returned; if count is less than 2 or its length is inconsistent with recording, HCCL_E_INTERNAL is returned. For the V format, it is `(UINT64_C(1) << 63) \| (2 + 2 * rankSize)`. |

## Return Value

**HcommResult**: This API returns **0** on success and other values on failure.

V format supports refreshing count, displ, and user buffer size on the complete task template, and does not return **HCCL_E_NOT_SUPPORT** when these parameters change. Unsupported devices still return **HCCL_E_NOT_SUPPORT**. Invalid addresses, ranges, or V parameters return **HCCL_E_PARA**. Corrupted cache metadata or count/non-V sizes inconsistent with recording return **HCCL_E_INTERNAL**. For both V format and non-V remote memory layouts, rankSize must not exceed 262144; if exceeded, **HCCL_E_PARA** is returned before reading peer entries or allocating metadata. On replay failure, it is not guaranteed that no task has been delivered. The caller should propagate the error and must not re-expand this operator from scratch.

## Constraints

1. This API can be called only on the device side in AI CPU mode.
2. This API is called only in the cache hit scenario (that is, when **HcommAicpuTsTaskCacheLookup** returns **isHit** as **true**). Otherwise, an error is returned.
3. The tag must be consistent with the tag passed to **HcommAicpuTsTaskCacheLookup**. Otherwise, an error is returned.
4. In V format, the caller records the complete task template through all-peer non-zero warm-up, and must ensure that each remote peer has at most one valid channel, data does not require loop splitting, and communication resources remain unchanged during cache reuse. Within this range, refreshing the base address, count, displ, and complete buffer size is supported. rankSize must be consistent with recording.
5. After the internal RefreshAndLaunch returns, the cache context of this call is reset while the cache entry is retained. When entry checks such as device, API parameters, or V format parsing fail early, this reset is not performed. When entry parsing fails, cacheTag, isHit, cacheEntryPtr, and the submitted template are retained, and no task is delivered, allowing Execute to be called again after the parameters are corrected.
6. HCOMM is not aware of the data type. The caller must complete the conversion from element count to byte count before passing in, and must comply with the range and overflow constraints of Start. Non-V format requires count and each item of sizes to be consistent with recording. When carrying remote memory, slots are arranged in pairs by rank number. For details, see [Start non-V format and remote memory layout](HcommAicpuTsTaskCacheStart.md#non-v-format-and-remote-memory-layout).
7. V format replay allows a base address of 0, including the case where non-zero count exists on that side. The range corresponding to a non-zero count must still be within the complete buffer, and the address addition must not overflow. Zero-count items may retain non-zero displ. Zero-data tasks are replayed as NOP or placeholder tasks. A WRITE with notification retains the synchronization notification and clears the data SGE.
8. Both normal format and V format calculate the refresh address as this base address plus the offset. When the base address is 0, the result is the offset value, and no other address is automatically added. The caller must ensure that the final accessed address and communication resources are valid. Normal format still requires the replay length to be consistent with recording.
9. Non-V format supports input/output being completely at the same address or partially overlapping. The caller must ensure that the operator and algorithm support this layout. An overlapping layout is described by three items of information: the number of overlapping bytes, the offset of the overlap start relative to input, and the offset of the overlap start relative to output. When generating the tag, the caller must distinguish different overlapping layouts so that they do not reuse the same cache entry. HCOMM treats the tag as an opaque identifier and does not parse the layout information in it. Before replay, the local input/output, and the input/output of each rank when carrying remote memory, are verified item by item to check whether these three items are consistent with recording. When there is no overlap or the size of either side is 0, all three items are treated as 0, allowing independent address change on both sides. When the layout is inconsistent, HCCL_E_PARA is returned before refreshing and delivering the task, and it will not automatically fall back to re-expand. This constraint does not extend the inplace support range of V format.
10. Non-V format recording and replay must use the same local memory or carry remote memory layout. When they are inconsistent, **HCCL_E_PARA** is returned. A cache entry that carries remote memory queries and saves the peer rank through the channel during the recording phase. The query callback is registered internally by **HcommAcquireComm**, and the caller has no registration API. Recording must be completed between **HcommAcquireComm** and **HcommReleaseComm** on the same thread, and the channel must be established and the peer rank recorded before recording. Replay follows the rank ownership saved during recording and does not query the callback again.
11. In normal format, the newly passed in local and remote dynamic memory must be registered. During replay, the corresponding data token is queried and refreshed by the new base address. Tokens that do not match any dynamic memory segment and tokens of inline write retain the recorded values. V format does not re-query data tokens. Both formats keep the notification token unchanged. The caller must ensure that communication resources and all followed tokens remain valid during cache reuse.

## Example

```c
const char *tag = "op_tag_example";
bool isHit = false;
void *addrs[] = {inputAddr, outputAddr};
uint64_t sizes[] = {inputSize, outputSize};
uint64_t count = 2;

// Look up the cache.
HcommAicpuTsTaskCacheLookup(tag, &isHit);

if (isHit) {
    // Cache hit: update the addresses and dispatch.
    if (HcommAicpuTsTaskCacheExecute(tag, addrs, sizes, count) != HCCL_SUCCESS) {
        return 1;
    }
} else {
    // Cache miss: start caching.
    HcommAicpuTsTaskCacheStart(tag, addrs, sizes, count);
    // Expand the operator...
    HcommAicpuTsTaskCacheEnd(tag);
}
```
