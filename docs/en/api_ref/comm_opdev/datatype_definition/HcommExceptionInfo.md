# HcommExceptionInfo

<!-- md-trans-meta sourceCommit=c8ca63249c3927ba5ccec53695fd683eea82e093 translatedAt=2026-12-07T12:25:18.034Z pushedAt=2026-12-18T03:12:45.419Z nl=2 -->

## Function Description

Structure that describes task exception information, with a single definition shared by the callbacks on both the host and device sides:

- **Host scenario** (received by the callback registered through [HcommExceptionRegisterCallback](../control_plane_api/basic_resource_mgmt/HcommExceptionRegisterCallback.md)): assembled from the cross-device event payload. Only **header**/**thread**/**taskId**/**retCode**/**deviceId** are valid information; **channel**/**rsvd**/**expandInfo** are invalid values (**expandInfo.type** is **HCOMM_EXCEPTION_INVALID**).
- **Device scenario** (received by the local callback registered on the device side): assembled from the CQE exception detection path, carrying complete information (**expandInfo** contains device-side error details).

## Prototype

```c
typedef struct tagHcommExceptionInfo {
    CommAbiHeader header;                  /* Host scenario: contains magicWord/version/size validation; Device scenario: invalid value 0 */
    uint64_t thread;                       /* Host scenario: thread handle returned by HcommThreadAlloc, used as the key for the caller to look up the business context;
                                              Device scenario: address of the thread object on the device side */
    uint64_t channel;                      /* Host scenario: invalid value 0; Device scenario: 0 */
    uint32_t taskId;                       /* ID of the failed task */
    uint32_t retCode;                      /* Error code (converted to the HcclResult definition) */
    uint32_t deviceId;                     /* Host scenario: ID of the sender device, used by the caller to locate the failed device;
                                              Device local dispatch scenario: invalid value 0 */
    uint8_t rsvd[36];                      /* Reserved */
    HcommExceptionExpandInfo expandInfo;   /* Host scenario: invalid value (type is HCOMM_EXCEPTION_INVALID);
                                              Device scenario: device-side error details (currently supports the STARS type) */
} HcommExceptionInfo;
```

### HcommExceptionExpandInfo (expandInfo Field Type)

```c
typedef enum tagHcommExceptionExpandType {
    HCOMM_EXCEPTION_INVALID = -1, /* No device-side details carried */
    HCOMM_EXCEPTION_STARS,        /* STARS exception details */
    HCOMM_EXCEPTION_ROCE,         /* Reserved */
    HCOMM_EXCEPTION_URMA,         /* Reserved */
} HcommExceptionExpandType;

typedef struct tagStarsExDetailInfo {
    uint32_t starsErrcode;
    uint8_t sqeType;
    uint8_t statusMerged;
    uint8_t rsvd[122];
} StarsExDetailInfo;

typedef struct tagHcommExceptionExpandInfo {
    HcommExceptionExpandType type;
    union {
        StarsExDetailInfo starsInfo;
    } detail;
} HcommExceptionExpandInfo;
```

| expandInfo Field | Type | Host Scenario Validity | Description |
| --- | --- | --- | --- |
| type | HcommExceptionExpandType | Invalid value | Type of the exception details. In the host scenario, it is always `HCOMM_EXCEPTION_INVALID`; in the device scenario, it is `HCOMM_EXCEPTION_STARS` (the only detail type currently supported). |
| detail.starsInfo | StarsExDetailInfo | Invalid value | STARS exception details (valid only when type is `HCOMM_EXCEPTION_STARS` in the device scenario): `starsErrcode` is the STARS error code, `sqeType` is the SQE type, and `statusMerged` is the merged status code value. |

## Field Description

| Field | Type | Host Scenario Validity | Description |
| --- | --- | --- | --- |
| header | [CommAbiHeader](CommAbiHeader.md) | Valid | ABI validation header, containing **magicWord**/**version**/**size**. |
| thread | uint64_t | **Valid** | Thread location key: in the host scenario, it is the handle value returned by `HcommThreadAlloc` to the caller, which can be directly compared with the handle held by the caller. |
| taskId | uint32_t | **Valid** | ID of the failed task. |
| retCode | uint32_t | **Valid** | Error code, in the HcclResult definition. |
| deviceId | uint32_t | **Valid** | ID of the sender device. |
| channel/rsvd/expandInfo | - | Invalid value | Reserved or device-side-specific fields, which should not be read in the host scenario. |

## Constraints

- Structure initialization should be performed using [HcommExceptionInfoInit](../control_plane_api/basic_resource_mgmt/HcommExceptionInfoInit.md), which uniformly fills the ABI validation header (**magicWord**/**version**/**size**) to avoid version drift caused by manually assembling the validation header.
- The structure is defined in `hcomm/hcomm_exception.h` and is shared by both the host and device sides. Fields may be extended in later versions as functions evolve.
- The `exceptionInfo` pointer received by the callback points to a stack snapshot during HCOMM internal dispatch and **becomes invalid after the callback returns**. The caller must not save this pointer or use it across callbacks. To retain the data, copy the required field values within the callback.
