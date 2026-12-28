# HcclEngineCtxGet

<!-- md-trans-meta sourceCommit=ac76075b4e82a5cb6959aac96ab3ed758405c241 translatedAt=2026-12-07T11:37:27.129Z pushedAt=2026-12-18T03:12:45.338Z nl=2 -->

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

Specifies a communicator and a communication engine, and obtains the corresponding communication engine context by using the communication engine context tag.

## Function Prototype

```c
HcclResult HcclEngineCtxGet(HcclComm comm, const char *ctxTag, CommEngine engine, void **ctx, uint64_t *size)
```

## Parameters

| Parameter | Input/Output | Description |
| --- | --- | --- |
| comm | Input | Communicator handle.<br>The HcclComm type is defined as follows:<br>typedef void *HcclComm; |
| ctxTag | Input | Communication engine context tag. The maximum character length is **HCCL_RES_TAG_MAX_LEN**.<br>const uint32_t HCCL_RES_TAG_MAX_LEN = 255; |
| engine | Input | Communication engine type. |
| ctx | Output | Communication engine context handle. |
| size | Output | Memory size corresponding to the communication engine context. |

## Return Value

[HcclResult](../../../comm_mgr_c/data_type_definition/HcclResult.md): The API returns **HCCL_SUCCESS** on success, and other values on failure.

## Constraints

- **comm** must be a valid communicator handle (obtained through the communicator creation API and kept valid during the call). Do not pass a null pointer, wild pointer, or destroyed handle.
- Thread safety: Concurrent calls to this API from multiple threads on the same communicator are safe (protected by an internal lock).
- The returned ctx pointer must not be used after **HcclEngineCtxDestroy** is called; the communicator must not be destroyed while ctx is in use.

## Example

```c
HcclComm comm;
uint64_t size = 0;
void *ctx = nullptr;
const char *ctxTag = "ctxTag";
CommEngine engine = CommEngine::COMM_ENGINE_CPU_TS;
HcclResult ret = HcclEngineCtxGet(comm, ctxTag, engine, &ctx, &size);
```
