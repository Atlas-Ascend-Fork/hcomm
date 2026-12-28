# HcommAicpuTsTaskCacheClear

<!-- md-trans-meta sourceCommit=8e6429ce52315c2dee39acbce2ce8c5753423e85 translatedAt=2026-12-07T12:16:17.320Z pushedAt=2026-12-18T03:12:45.404Z nl=2 -->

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

Clears the cache entry corresponding to the specified tag in the AI CPU Task Cache and releases the cache space occupied by the cache entry. This API is used to clear caches that are no longer needed in scenarios such as communicator destruction or fast fault recovery.

## Function Prototype

```c
HcommResult HcommAicpuTsTaskCacheClear(const char *tag)
```

## Parameters

| Parameter | Input/Output | Description |
| --- | --- | --- |
| tag | Input | Cache identifier, specifying the tag corresponding to the cache entry to be cleared. |

## Return Value

**HcommResult**: This API returns **0** on success and other values on failure.

## Constraints

1. This API can be called only on the device side in AI CPU mode.
2. If the cache entry corresponding to the specified **tag** does not exist, the API still returns success.

## Example

```c
const char *tag = "op_tag_example";

// Clear the cache of the specified tag.
if (HcommAicpuTsTaskCacheClear(tag) != HCCL_SUCCESS) {
    return 1;
}
```
