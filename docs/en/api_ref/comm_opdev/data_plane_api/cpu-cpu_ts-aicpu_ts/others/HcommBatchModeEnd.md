# HcommBatchModeEnd

<!-- md-trans-meta sourceCommit=520ea3821dbddb6bfa807c5a66e4dd4fecf532bc translatedAt=2026-12-07T12:18:16.808Z pushedAt=2026-12-18T03:12:45.407Z nl=2 -->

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

Submits and triggers the execution of all operations cached in batch mode. All data plane API calls made between **HcommBatchModeStart** and **HcommBatchModeEnd** are executed at this point.

## Function Prototype

```c
int32_t HcommBatchModeEnd(const char *batchTag)
```

## Parameters

| Parameter | Input/Output | Description |
| --- | --- | --- |
| batchTag | Input | Batch task identifier, which must be consistent with the **batchTag** passed to **HcommBatchModeStart**. |

## Return Value

**int32_t**: This API returns **0** on success and a non-zero value on failure.

## Constraints

- **HcommBatchModeStart** and **HcommBatchModeEnd** must be called in pairs and executed in the same thread.
- Concurrency note: This API must be called serially.

<!-- npu="950" id6 -->
- Only the Ascend 950PR&950DT products support batch mode and immediate execution mode (without calling the batch APIs). Other products must use batch mode.
<!-- end id6 -->

## Example

```c
char *tag = "";
// Start batch mode (temporary batch task).
HcommBatchModeStart(tag);

// Data plane APIs called in batch mode are not executed immediately.
// ...

// End batch mode and trigger execution.
HcommBatchModeEnd(tag);
```
