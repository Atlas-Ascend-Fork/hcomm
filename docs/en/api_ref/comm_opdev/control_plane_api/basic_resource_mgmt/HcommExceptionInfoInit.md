# HcommExceptionInfoInit

<!-- md-trans-meta sourceCommit=c8ca63249c3927ba5ccec53695fd683eea82e093 translatedAt=2026-12-07T11:26:53.328Z pushedAt=2026-12-18T03:12:45.316Z nl=2 -->

## Supported Products

<!-- npu="950" id1 -->
- Ascend 950PR&950DT products: Supported<!-- end id1 -->
<!-- npu="A3" id2 -->
- Atlas A3 products: Supported<!-- end id2 -->
<!-- npu="910b" id3 -->
- Atlas A2 products: Supported<!-- end id3 -->
<!-- npu="310p" id4 -->
- Atlas inference products: Supported<!-- end id4 -->
<!-- npu="910" id5 -->
- Atlas training products: Supported<!-- end id5 -->

## Function Description

Initializes the [HcommExceptionInfo](../../datatype_definition/HcommExceptionInfo.md) structure. This API clears all fields of the structure and fills the ABI check header (**header.version** is fixed to **HCOMM_EXCEPTION_VERSION**, **header.magicWord** is fixed to **HCOMM_EXCEPTION_MAGIC_WORD**, and **header.size** is fixed to **sizeof(HcommExceptionInfo)**), and sets **expandInfo.type** to **HCOMM_EXCEPTION_INVALID**, ensuring that the structure is in a well-defined initial state.

In scenarios where the device side assembles exception information on its own (such as local callback chain distribution), this API should be used for initialization to avoid version drift caused by manually assembling the check header.

## Prototype

```c
static inline HcommResult HcommExceptionInfoInit(HcommExceptionInfo* exceptionInfo)
```

## Parameters

| Parameter | Input/Output | Description |
| --- | --- | --- |
| exceptionInfo | Output | Pointer to the exception information structure to be initialized. The function clears and fills this structure. Returns an error when it is NULL.<br>For the definition of the **HcommExceptionInfo** type, see [HcommExceptionInfo](../../datatype_definition/HcommExceptionInfo.md). |

## Return Value

[HcommResult](../../datatype_definition/HcommResult.md): The API returns **0** on success and other values on failure.

- The API returns **HCOMM_SUCCESS** on success.
- **HCOMM_E_PTR** is returned when **exceptionInfo** is a null pointer.

## Constraints

- This API is a static inline function defined in **hcomm/hcomm_exception.h**. It is expanded inline with the header file and introduces no additional link dependency.
- After initialization, the caller fills the payload fields according to the actual scenario. For the valid field scope in the host scenario, see [HcommExceptionInfo](../../datatype_definition/HcommExceptionInfo.md).

## Example

```c
#include "hcomm/hcomm_exception.h"

HcommExceptionInfo info;
HcommResult ret = HcommExceptionInfoInit(&info);
if (ret == 0) {
    // Initialization succeeded. Fill the payload fields according to the scenario (host scenario: thread/taskId/retCode/deviceId).
}
```
