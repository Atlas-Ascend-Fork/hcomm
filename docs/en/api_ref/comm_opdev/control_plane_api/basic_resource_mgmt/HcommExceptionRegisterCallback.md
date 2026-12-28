# HcommExceptionRegisterCallback

<!-- md-trans-meta sourceCommit=c8ca63249c3927ba5ccec53695fd683eea82e093 translatedAt=2026-12-07T11:26:51.206Z pushedAt=2026-12-18T03:12:45.315Z nl=2 -->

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

Registers a task exception callback on the host side. When an exception occurs while an AI CPU thread executes a communication task, HCOMM asynchronously notifies the caller of the exception information (the thread handle, task ID, error code, and device ID required to locate the failed task) through the callback, so that the asynchronous communication caller can be migrated from the waiting state to the failure state.

The host-side registration API depends on the cross-device event reporting mechanism at the driver layer and is supported only on Ascend 950PR&950DT products and subsequent generation products. After an esched channel fault (startup failure or channel-level error), this API returns **HCOMM_E_NOT_SUPPORT**, and the caller can degrade to device-side registration based on this (the API of the same name, where exception information is dispatched in the device-side callback). Note: The listener has not been started when this API is called for the first time, so it always returns success; the degradation signal can only be perceived in subsequent calls. For details, see the constraints.

## Prototype

```c
HcommResult HcommExceptionRegisterCallback(HcommExceptionCallback cb, void* userData)
```

## Parameters

| Parameter | Input/Output | Description |
| --- | --- | --- |
| cb | Input | Exception callback function pointer, of type [HcommExceptionCallback](../../datatype_definition/HcommExceptionCallback.md), which cannot be null. |
| userData | Input | User-defined data pointer, which is passed through to the callback function as-is when the callback is triggered. It can be null. |

## Return Value

[HcommResult](../../datatype_definition/HcommResult.md): The API returns **0** on success and other values on failure.

- The API returns **HCOMM_SUCCESS** on success.
- **HCOMM_E_PTR** is returned when **cb** is a null pointer.
- **HCOMM_E_NOT_SUPPORT** is returned when the esched channel has been determined to be unavailable (a previous listener startup failure or channel-level error), and the caller can degrade to device-side registration based on this.

## Constraints

- Registering the same callback function repeatedly is an idempotent operation: it is not added to the table again, and only the passed-through **userData** is refreshed to the latest value.
- The callback is dispatched asynchronously after a snapshot: after calling [HcommExceptionUnregisterCallback](HcommExceptionUnregisterCallback.md) to unregister, in-flight callbacks may still be executing. The caller must guarantee that **userData** remains alive until the callback is no longer referenced (for example, through delayed release or reference counting); otherwise, a use-after-free occurs.
- Calling [HcommExceptionRegisterCallback](HcommExceptionRegisterCallback.md)/[HcommExceptionUnregisterCallback](HcommExceptionUnregisterCallback.md) is allowed inside the callback function (HCOMM internally guarantees that no deadlock occurs through the snapshot mechanism).
- In the [HcommExceptionInfo](../../datatype_definition/HcommExceptionInfo.md) structure received by the callback, only header/thread/taskId/retCode/deviceId are valid in the host scenario; fields such as channel/rsvd/expandInfo are all invalid values (**expandInfo.type** is **HCOMM_EXCEPTION_INVALID**).
- The listener lifecycle is managed internally by HCOMM: the listener is started when an AI CPU thread is allocated for the first time, and it automatically stops after all device threads are destroyed and a teardown notification is received. The caller does not need to care about the start/stop timing.
- **Timing semantics of the NOT_SUPPORT return**: the listener has not been started when this API is called for the first time (HCOMM attempts to start the listener only on the first **HcommThreadAlloc**), so this call always returns success; if the listener startup fails, subsequent calls to this API return **HCOMM_E_NOT_SUPPORT**. A caller that needs to detect whether the environment is available as early as possible during the initialization phase is advised to call this API again after the first **HcommThreadAlloc** succeeds (idempotent, only refreshing **userData**), or to determine this based on the product generation.

## Example

```c
#include "hcomm/hcomm_exception.h"

/* MyContext/OnTaskFailed/FallbackToDeviceRegister are defined by the caller's business logic and are shown here only for illustration. */
static void MyExceptionHandler(const HcommExceptionInfo* info, void* userData)
{
    // Look up the service slot by the thread handle and migrate the asynchronous caller from WAITING to FAILED.
    MyContext* ctx = (MyContext*)(userData);
    ctx->OnTaskFailed(info->thread, info->taskId, info->retCode, info->deviceId);
}

int RegisterExceptionHandler(MyContext* ctx)
{
    HcommResult ret = HcommExceptionRegisterCallback(MyExceptionHandler, ctx);
    if (ret == HCOMM_E_NOT_SUPPORT) {
        // The environment does not support the host-side callback, so degrade to device-side registration.
        return FallbackToDeviceRegister();
    }
    return (ret == HCOMM_SUCCESS) ? 0 : -1;
}
```
