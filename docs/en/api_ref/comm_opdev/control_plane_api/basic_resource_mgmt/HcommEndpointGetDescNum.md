# HcommEndpointGetDescNum

<!-- md-trans-meta sourceCommit=ad62d1fa1a289cc037d44e34fc0aabbbfb90b60b translatedAt=2026-12-07T11:24:37.150Z pushedAt=2026-12-18T03:12:45.313Z nl=2 -->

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

Queries the number of network-semantic `Endpoint` objects on a specified NPU device. The caller can allocate an `Endpoint` description array based on the returned number, and then call [`HcommEndpointGetDescs`](HcommEndpointGetDescs.md) to obtain the `Endpoint` descriptions.

## Function Prototype

```c
HcommResult HcommEndpointGetDescNum(int32_t userDevId, uint32_t *descNum)
```

## Parameters

| Parameter | Input/Output | Description |
| --- | --- | --- |
| `userDevId` | Input | NPU user device ID. |
| `descNum` | Output | When the API is called successfully, the number of network-semantic `Endpoint` objects is returned. When this pointer is non-null but the API call fails, the value is `0`. This parameter cannot be a null pointer. |

## Return Value

`HcommResult`: The API returns `0` on success and other values on failure.

## Constraints

- Currently, this API is supported only on Ascend 950PR&950DT products.
- The query scope includes only network-semantic `Endpoint` objects. Supported communication protocols include `COMM_PROTOCOL_UBC_CTP`, `COMM_PROTOCOL_UBG`, and `COMM_PROTOCOL_UBOE`. Memory-semantic `Endpoint` objects such as `COMM_PROTOCOL_UB_MEM` and `COMM_PROTOCOL_HCCS` are not returned.
- `userDevId` must be a valid and present NPU user device ID.
- If the NPU device has no EID configured, the API returns a not-found error, and `descNum` is `0`.

## Example

```c
#include <stdio.h>

#include "hcomm_res.h"

int main(void)
{
    /* Input: ID of the NPU user device to query. */
    const int32_t userDevId = 0;

    /* Output: number of network-semantic endpoints. */
    uint32_t descNum = 0;
    HcommResult result = HcommEndpointGetDescNum(userDevId, &descNum);
    if (result != 0) {
        (void)fprintf(stderr, "HcommEndpointGetDescNum failed, result = %d\n", (int)result);
        return 1;
    }

    (void)printf("Endpoint description count: %u\n", descNum);
    return 0;
}
```
