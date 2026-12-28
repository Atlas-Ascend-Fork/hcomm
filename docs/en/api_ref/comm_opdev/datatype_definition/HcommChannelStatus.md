# HcommChannelStatus

<!-- md-trans-meta sourceCommit=6f6a47596387afbe3c80d3ae475af2f04bde6ed9 translatedAt=2026-12-07T12:23:32.173Z pushedAt=2026-12-18T03:12:45.417Z nl=2 -->

## Function Description

Enumerates channel link establishment statuses. It is used to parse the link establishment status value of each channel in the **statusList** output parameter of the [HcommChannelGetStatus](../control_plane_api/basic_resource_mgmt/HcommChannelGetStatus.md) API.

## Type Definition

```c
typedef enum {
    HCOMM_CHANNEL_STATUS_READY = 0,
    HCOMM_CHANNEL_STATUS_CONNECTING = 1,
    HCOMM_CHANNEL_STATUS_FAILED_INTERNAL = 2,
} HcommChannelStatus;
```

## Enum Value Description

| Enum Value | Value | Description |
| --- | --- | --- |
| HCOMM_CHANNEL_STATUS_READY | 0 | The channel link is ready. Communication operations can only be performed after all channels are ready. |
| HCOMM_CHANNEL_STATUS_CONNECTING | 1 | Link establishment is in progress. Continue calling the [HcommChannelGetStatus](../control_plane_api/basic_resource_mgmt/HcommChannelGetStatus.md) API to drive link establishment. |
| HCOMM_CHANNEL_STATUS_FAILED_INTERNAL | 2 | Link establishment failed. |

## Usage

- After a channel is created through [HcommChannelCreate](../control_plane_api/basic_resource_mgmt/HcommChannelCreate.md) or [HcommChannelCreateWithConfig](../control_plane_api/basic_resource_mgmt/HcommChannelCreateWithConfig.md), link establishment is not completed immediately. The caller must call [HcommChannelGetStatus](../control_plane_api/basic_resource_mgmt/HcommChannelGetStatus.md) in a loop and use this enum to check the link establishment progress. Communication operations can be performed only after all channels are ready.
- When the status is **HCOMM_CHANNEL_STATUS_CONNECTING**, link establishment is still in progress, and the API must be called again to drive link establishment. When the status is **HCOMM_CHANNEL_STATUS_READY**, the channel link is ready.
- Link establishment is considered as failure if the status value greater than or equal to **HCOMM_CHANNEL_STATUS_FAILED_INTERNAL**. In addition to the enum values above, the current version may also return more granular status values such as link establishment timeout, insufficient local resources, and insufficient remote resources. These values are provided only to help the caller locate the cause of the failure and should not be used as the basis for determination.
