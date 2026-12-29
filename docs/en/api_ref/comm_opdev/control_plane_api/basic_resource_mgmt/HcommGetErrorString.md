# HcommGetErrorString

## Supported Products

<!-- npu="960" id1 -->
- Ascend 960DT products: Supported
<!-- end id1 -->
<!-- npu="950" id2 -->
- Ascend 950PR&950DT products: Supported
<!-- end id2 -->
<!-- npu="A3" id3 -->
- Atlas A3 products: Supported
<!-- end id3 -->
<!-- npu="910b" id4 -->
- Atlas A2 products: Supported
<!-- end id4 -->
<!-- npu="910" id5 -->
- Atlas training products: Not supported
<!-- end id5 -->
<!-- npu="310p" id6 -->
- Atlas inference products: Not supported
<!-- end id6 -->

## Description

Parses an error code of the HcommResult type.

## Function Prototype

```c
const char *HcommGetErrorString(HcommResult code)
```

## Parameters

| Parameter | Input/Output | Description |
| --- | --- | --- |
| code | Input | Error code to be parsed, of the [HcommResult](../../datatype_definition/HcommResult.md) type. |

## Return Value

`const char *`: points to the string description of the error code of the HcommResult type. For unrecognized error codes, `unknown error` is returned.

## Constraints

- The error codes that can be parsed are those defined in [HcommResult](../../datatype_definition/HcommResult.md). Unrecognized error codes return `unknown error`.

## Example

```c
// Parse the error code returned when a HCOMM basic communication API fails
EndpointHandle endpointHandle;
HcommResult result = HcommEndpointCreate(&endpointDesc, &endpointHandle);
if (result != HCOMM_SUCCESS) {
    const char *errStr = HcommGetErrorString(result);
    printf("HcommEndpointCreate failed: %s\n", errStr);
}
```
