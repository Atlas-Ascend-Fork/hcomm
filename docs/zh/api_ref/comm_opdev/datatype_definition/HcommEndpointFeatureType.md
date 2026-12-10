# HcommEndpointFeatureType

## 功能说明

底层特性枚举定义，用于[HcommEndpointCheckFeature](../control_plane_api/basic_resource_mgmt/HcommEndpointCheckFeature.md)接口中指定待查询的特性类型。

## 定义原型

```c
typedef enum {
    HCOMM_ENDPOINT_FEATURE_INVALID = -1,           /* 无效特性类型，暂不支持配置 */
    HCOMM_ENDPOINT_FEATURE_NDA = 0,                /* NPU Direct RDMA Async */
    HCOMM_ENDPOINT_FEATURE_PROXY_INLINEREDUCE = 1, /* Host网卡Proxy Inline-Reduce特性 */
    HCOMM_ENDPOINT_FEATURE_INLINE_REDUCE = HCOMM_ENDPOINT_FEATURE_PROXY_INLINEREDUCE, /* Host网卡Inline-Reduce特性，等价于Proxy Inline-Reduce */
    HCOMM_ENDPOINT_FEATURE_NDA_INLINEREDUCE = 2,   /* Host网卡NDA Inline-Reduce特性 */
    HCOMM_ENDPOINT_FEATURE_PROXY = 3,              /* Host网卡Proxy特性 */
} HcommEndpointFeatureType;
```
