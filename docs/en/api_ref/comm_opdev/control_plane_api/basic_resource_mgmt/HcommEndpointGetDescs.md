# HcommEndpointGetDescs

<!-- md-trans-meta sourceCommit=cca54d1cd891f10b71bb835d788da440620115a5 translatedAt=2026-09-28T06:58:09.682Z pushedAt=2026-09-29T06:15:55.242Z -->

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

Queries the network-semantic `Endpoint` description on a specified NPU device, including the communication protocol, communication address, and location of the `Endpoint`.

## Function Prototype

```c
HcommResult HcommEndpointGetDescs(
    int32_t userDevId, uint32_t *descNum, EndpointDesc *endpointDescs)
```

## Parameters

| Parameter | Input/Output | Description |
| --- | --- | --- |
| `userDevId` | Input | User device ID of the NPU. |
| `descNum` | Input/Output | On input, this parameter indicates the number of `EndpointDesc` elements that the `endpointDescs` array can actually hold. On success of the API call, it outputs the number of `Endpoint` elements actually returned. On failure of the API call, the parameter value remains the input array capacity. This parameter cannot be a null pointer. |
| `endpointDescs` | Output | This parameter returns the `Endpoint` description array, whose memory is allocated and released by the caller. On success of the API call, the first `descNum` elements are valid. On failure of the API call, the array content must not be used. This parameter cannot be a null pointer.<br>For the definition of the `EndpointDesc` type, see [`EndpointDesc`](../../datatype_definition/EndpointDesc.md). |

> [!CAUTION] Caution
>
> - The input value of `descNum` indicates the actual available capacity of the `endpointDescs` array.
> - It is recommended to allocate the array based on the number returned by [`HcommEndpointGetDescNum`](HcommEndpointGetDescNum.md) and pass that number as-is to this API.
> - If the device configuration changes between two calls, the actual number may still exceed the allocated capacity. In this case, query the number again, allocate the array, and retry.

On success, the key fields returned by the API are as follows.

| `protocol` | `commAddr.type` | Valid Address Field |
| --- | --- | --- |
| `COMM_PROTOCOL_UBC_CTP` | `COMM_ADDR_TYPE_EID` | `commAddr.eid` |
| `COMM_PROTOCOL_UBG` | `COMM_ADDR_TYPE_EID` | `commAddr.eid` |
| `COMM_PROTOCOL_UBOE` | `COMM_ADDR_TYPE_IP_V4` | `commAddr.addr` |
| `COMM_PROTOCOL_ROCE` | `COMM_ADDR_TYPE_IP_V4` | `commAddr.addr` |
| `COMM_PROTOCOL_ROCE` | `COMM_ADDR_TYPE_IP_V6` | `commAddr.addr6` |

For all returned items, `loc.locType` is `ENDPOINT_LOC_TYPE_DEVICE`, and `loc.device.devPhyId` indicates the physical ID of the NPU device where the `Endpoint` resides.

## Return Value

`HcommResult`: The API returns `0` on success and other values on failure.

## Constraints

- Currently, Ascend 950PR&950DT products, Atlas A3 products, and Atlas A2 products are supported.
- The query scope includes only network-semantic `Endpoint` objects. Ascend 950PR&950DT products return `COMM_PROTOCOL_UBC_CTP`, `COMM_PROTOCOL_UBG`, and `COMM_PROTOCOL_UBOE`; Atlas A3/A2 products return `COMM_PROTOCOL_ROCE` (`COMM_ADDR_TYPE_IP_V4` or `COMM_ADDR_TYPE_IP_V6`). Memory-semantic `Endpoint` objects such as `COMM_PROTOCOL_UB_MEM` and `COMM_PROTOCOL_HCCS` are not returned.
- `userDevId` must be the user device ID of a valid and in-place NPU device.
- `endpointDescs` must be allocated by the caller in advance. It is recommended to call [`HcommEndpointGetDescNum`](HcommEndpointGetDescNum.md) first to query the array capacity.
- The input value of `descNum` should be the actual available capacity of the `endpointDescs` array.
- When the capacity of the `endpointDescs` array is smaller than the actual number of `Endpoint` objects, the API returns a parameter error and `descNum` remains unchanged from its input value. The caller must call [`HcommEndpointGetDescNum`](HcommEndpointGetDescNum.md) again, reallocate the array, and retry.
- When an Ascend 950PR&950DT device is not configured with an EID, or an Atlas A3/A2 device is not configured with a NIC IP, the API returns a not-found error. The NIC IP query capability for Atlas A3/A2 devices is provided by the driver package, and the API returns a not-supported error if the driver package does not support it.
- For Atlas A3/A2 products, call this API before creating a ROCE `Endpoint`: the HDC session used by the query remains resident until the device is reset or the process exits. The NIC addresses are cached by `devicePhyId` and are invalidated on device reset/refresh, after which they are queried again.
- Link-local IPv6 addresses (fe80::/10) are not returned for Atlas A3/A2 products: `CommAddr` does not carry `scopeId`, so such addresses cannot be uniquely identified or used to establish links.

## Example

```c
#include <stdio.h>
#include <stdlib.h>

#include "hcomm_res.h"

int main(void)
{
    /* Step 1: Query the number of endpoints. */
    const int32_t userDevId = 0;
    uint32_t descNum = 0;
    HcommResult result = HcommEndpointGetDescNum(userDevId, &descNum);
    if (result != 0) {
        (void)fprintf(stderr, "HcommEndpointGetDescNum failed, result = %d\n", (int)result);
        return 1;
    }
    if (descNum == 0) {
        (void)printf("No endpoint description found.\n");
        return 0;
    }

    /* Step 2: Allocate the description array based on the queried number. */
    EndpointDesc *endpointDescs = (EndpointDesc *)calloc(descNum, sizeof(*endpointDescs));
    if (endpointDescs == NULL) {
        (void)fprintf(stderr, "Allocate endpoint description array failed.\n");
        return 1;
    }

    /* Step 3: Input the array capacity. On success, descNum is updated to the actual number returned. */
    result = HcommEndpointGetDescs(userDevId, &descNum, endpointDescs);
    if (result != 0) {
        (void)fprintf(stderr, "HcommEndpointGetDescs failed, result = %d\n", (int)result);
        free(endpointDescs);
        return 1;
    }

    /* Step 4: Use the returned descriptions. */
    for (uint32_t i = 0; i < descNum; ++i) {
        const EndpointDesc *desc = &endpointDescs[i];
        (void)printf("endpoint[%u]: protocol=%d, addrType=%d, devPhyId=%u\n",
            i, (int)desc->protocol, (int)desc->commAddr.type, desc->loc.device.devPhyId);
    }

    free(endpointDescs);
    return 0;
}
```
