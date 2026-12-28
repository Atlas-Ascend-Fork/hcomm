# HcommExceptionUnregisterCallback

<!-- md-trans-meta sourceCommit=c8ca63249c3927ba5ccec53695fd683eea82e093 translatedAt=2026-12-07T11:27:25.672Z pushedAt=2026-12-18T03:12:45.317Z nl=2 -->

## Supported Products

<!-- npu="950" id1 -->
- Ascend 950PR&950DT products: Supported<!-- end id1 -->
<!-- npu="A3" id2 -->
- Atlas A3 products: Not supported<!-- end id2 -->
<!-- npu="910b" id3 -->
- Atlas A2 products: Not supported<!-- end id3 -->
<!-- npu="310p" id4 -->
- Atlas inference products: Not supported<!-- end id4 -->
<!-- npu="910" id5 -->
- Atlas training products: Not supported<!-- end id5 -->

## Function Description

Unregisters a registered host-side task exception callback. After unregistering, subsequent exception events are no longer dispatched to this callback.

## Prototype

```c
HcommResult HcommExceptionUnregisterCallback(HcommExceptionCallback cb)
```

## Parameters

| Parameter | Input/Output | Description |
| --- | --- | --- |
| cb | Input | Callback function pointer to unregister, of type [HcommExceptionCallback](../../datatype_definition/HcommExceptionCallback.md), which cannot be null. |

## Return Value

[HcommResult](../../datatype_definition/HcommResult.md): The API returns **0** on success and other values on failure.

- Returns **HCOMM_SUCCESS** on success.
- Returns **HCOMM_E_PTR** when **cb** is a null pointer.

## Constraints

- Unregistering only guarantees that subsequent exception events are no longer dispatched to this callback; in-flight callbacks still run to completion. For the constraint on when **userData** is released, see [HcommExceptionRegisterCallback](HcommExceptionRegisterCallback.md).
- Unregistering a callback function that was never registered is an idempotent operation and returns **HCOMM_SUCCESS**.

## Example

```c
#include "hcomm/hcomm_exception.h"

static void MyExceptionHandler(const HcommExceptionInfo* info, void* userData) { /* ... */ }

void UnregisterExceptionHandler(void)
{
    // No new exception events are received after unregistering; release userData after in-flight callbacks complete.
    HcommExceptionUnregisterCallback(MyExceptionHandler);
}
```
