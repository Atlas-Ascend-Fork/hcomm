# HcommEndpointFeatureType

<!-- md-trans-meta sourceCommit=63d7d74de785a5d1dd7cfa1cfdbcf12888a20d4e translatedAt=2026-12-07T12:23:33.131Z pushedAt=2026-12-18T03:12:45.416Z nl=2 -->

## Description

Defines the underlying feature types, used to specify the feature type to be queried in the [HcommEndpointCheckFeature](../control_plane_api/basic_resource_mgmt/HcommEndpointCheckFeature.md) API.

## Prototype

```c
typedef enum {
    HCOMM_ENDPOINT_FEATURE_INVALID = -1,       /* Invalid feature type. Configuration is not supported. */
    HCOMM_ENDPOINT_FEATURE_NDA = 0,            /* NPU Direct RDMA Async */
    HCOMM_ENDPOINT_FEATURE_INLINE_REDUCE = 1,  /* Inline-Reduce feature of the Host NIC */
} HcommEndpointFeatureType;
```
