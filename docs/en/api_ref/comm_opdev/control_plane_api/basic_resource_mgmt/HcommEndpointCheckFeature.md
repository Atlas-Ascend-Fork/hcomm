# HcommEndpointCheckFeature

<!-- md-trans-meta sourceCommit=63d7d74de785a5d1dd7cfa1cfdbcf12888a20d4e translatedAt=2026-12-07T11:24:23.855Z pushedAt=2026-12-18T03:12:45.312Z nl=2 -->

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

Queries whether a specified network endpoint supports a certain feature, without actually creating the endpoint.

By passing in the endpoint description and the feature type, it queries whether the underlying hardware/network driver supports the feature, and returns the result through the value parameter. This API is mainly used for capability detection before creating an endpoint, so that the upper layer can select different communication strategies based on hardware capabilities.

Currently, two types of features are supported for query: NDA (NPU Direct RDMA Async) and Inline-Reduce (host NIC inline reduction).

## Function Prototype

```c
HcommResult HcommEndpointCheckFeature(HcommEndpointFeatureType featureType, const EndpointDesc *endpointDesc, bool *value);
```

## Parameters

| Parameter | Input/Output | Description |
| --- | --- | --- |
| featureType | Input | Feature type to be queried.<br>For the definition of the HcommEndpointFeatureType type, see [HcommEndpointFeatureType](../../datatype_definition/HcommEndpointFeatureType.md). |
| endpointDesc | Input | Endpoint description, used to specify the endpoint attributes (such as protocol, address, and location) to be queried. The feature can be queried without actually creating the endpoint.<br>For the definition of the EndpointDesc type, see [EndpointDesc](../../datatype_definition/EndpointDesc.md).<br>This parameter cannot be a null pointer. |
| value | Output | Result of the feature support status.<br>**true** indicates that this feature is supported, and **false** indicates that it is not supported. If the API returns a non-zero value, the **value** parameter has no actual meaning.<br>This parameter cannot be a null pointer. |

## Return Value

**HcommResult**: The API returns **0** (**HCCL_SUCCESS**) on success. Returning **5** (**HCCL_E_NOT_SUPPORT**) only indicates that the device does not support this API, in which case no query result is returned (value has no actual meaning). When an unsupported value is passed in for **featureType**, **0** (**HCCL_SUCCESS**) is returned and **value** is **false**. For other failures, the corresponding error code is returned.

## Constraints

- When querying the **HCOMM_ENDPOINT_FEATURE_NDA** and **HCOMM_ENDPOINT_FEATURE_INLINE_REDUCE** features, only Ascend 950 products and subsequent generation products are supported. Calling this API on other product models returns **5** (**HCCL_E_NOT_SUPPORT**).
- You do not need to create an endpoint before calling this API. You only need to fill in the **EndpointDesc** description information.
- When querying the **HCOMM_ENDPOINT_FEATURE_NDA** feature, the protocol in **EndpointDesc** must be **COMM_PROTOCOL_ROCE** and the endpoint location type must be **ENDPOINT_LOC_TYPE_HOST**. Otherwise, **false** is returned.
- When querying the **HCOMM_ENDPOINT_FEATURE_INLINE_REDUCE** feature, the protocol in **EndpointDesc** must be **COMM_PROTOCOL_ROCE** and the endpoint location type must be **ENDPOINT_LOC_TYPE_HOST**. Otherwise, **false** is returned.
- When an unsupported value is passed in for **featureType**, **0** (**HCCL_SUCCESS**) is returned and **value** is **false**, which keeps compatibility with callers using feature enum values added in subsequent versions.
- Returning **5** (**HCCL_E_NOT_SUPPORT**) only indicates that the device does not support this API. The caller should treat it as "does not support this feature", process and fall back to other communication methods, rather than treating it as a failure and aborting.
- This API is mainly used in the capability detection phase and should not be called frequently during communication.

## Example

```c
// Fill in the endpoint description.
EndpointDesc endpointDesc;
// Fill in EndpointDesc by referring to HcommEndpointCreate.
...

// Query whether the NDA feature is supported.
bool isNdaSupported = false;
HcommResult ret = HcommEndpointCheckFeature(HCOMM_ENDPOINT_FEATURE_NDA, &endpointDesc, &isNdaSupported);
if (ret == HCCL_E_NOT_SUPPORT) {
    // The device does not support this API. The value has no actual meaning. Process as not supported and fall back.
    isNdaSupported = false;
} else if (ret != HCCL_SUCCESS) {
    printf("Failed to check feature, ret = %d\n", ret);
    return ret;
}

if (isNdaSupported) {
    // Communicate using the NDA feature.
    // ...
} else {
    // Fall back to other communication methods.
    // ...
}
```

```c
// Fill in the endpoint description information.
EndpointDesc endpointDesc;
// Reference HcommEndpointCreate for the filling of EndpointDesc.
...

// Query whether it supports the Inline-Reduce feature.
bool isInlineSupported = false;
HcommResult ret = HcommEndpointCheckFeature(HCOMM_ENDPOINT_FEATURE_INLINE_REDUCE, &endpointDesc, &isInlineSupported);
if (ret == HCCL_E_NOT_SUPPORT) {
    // The device does not support this API. value has no actual meaning. Process as not supported and fall back.
    isInlineSupported = false;
} else if (ret != HCCL_SUCCESS) {
    printf("Failed to check feature, ret = %d\n", ret);
    return ret;
}

if (isInlineSupported) {
    // Use the Inline-Reduce feature to perform read and write.
    // ...
} else {
    // Fall back to other communication methods.
    // ...
}
```
