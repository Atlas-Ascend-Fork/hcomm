# HcommExceptionCallback

<!-- md-trans-meta sourceCommit=c8ca63249c3927ba5ccec53695fd683eea82e093 translatedAt=2026-12-07T12:24:17.684Z pushedAt=2026-12-18T03:12:45.417Z nl=2 -->

## Function Description

Prototype of the callback function for host-side task exceptions. When an exception occurs while an AI CPU thread executes a communication task, HCOMM asynchronously notifies the caller of the exception information through this callback.

The callback function is registered by the caller in [HcommExceptionRegisterCallback](../control_plane_api/basic_resource_mgmt/HcommExceptionRegisterCallback.md). After receiving an exception event delivered from the device side, HCOMM calls the callback functions one by one.

## Prototype

```c
typedef void (*HcommExceptionCallback)(const HcommExceptionInfo* exceptionInfo, void* userData);
```

## Parameters

| Parameter | Input/Output | Description |
| --- | --- | --- |
| exceptionInfo | Input | Pointer to the exception information structure, which points to a stack snapshot during HCOMM internal dispatch. It becomes invalid after the callback returns, and the caller must not retain this pointer. In the host scenario, only the **header**, **thread**, **taskId**, **retCode**, and **deviceId** fields are valid (**header** contains **magicWord**, **version**, and **size** for ABI verification), and the remaining fields are invalid values. See [HcommExceptionInfo](HcommExceptionInfo.md) for the structure definition. |
| userData | Input | User-defined data pointer passed through at registration. HCOMM passes it to the callback as is during dispatch. Modifications made by the callback to this pointer are not passed back to HCOMM. |

## Constraints

- The callback runs in the context of the HCOMM listener thread and must return as soon as possible. It must not execute blocking or time-consuming operations; otherwise, the processing of subsequent exception events is delayed.
- [HcommExceptionRegisterCallback](../control_plane_api/basic_resource_mgmt/HcommExceptionRegisterCallback.md)/[HcommExceptionUnregisterCallback](../control_plane_api/basic_resource_mgmt/HcommExceptionUnregisterCallback.md) may be called within the callback.
- Errors generated within the callback are caught and logged by HCOMM and do not interrupt the listener thread. However, the caller should not rely on this fallback behavior.
