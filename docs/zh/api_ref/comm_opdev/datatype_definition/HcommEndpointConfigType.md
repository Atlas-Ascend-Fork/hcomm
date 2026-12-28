# HcommEndpointConfigType

## 功能说明

Endpoint配置属性类型，用于[HcommEndpointConfigSet](../control_plane_api/basic_resource_mgmt/HcommEndpointConfigSet.md)接口指定待设置的配置项。

## 定义原型

```c
typedef enum {
    HCOMM_ENDPOINT_CONFIG_TYPE_INVALID = -1,    /* 无效配置类型 */
    HCOMM_ENDPOINT_CONFIG_TYPE_CTRL_PLANE_IP = 0, /* 控制面IP地址 */
} HcommEndpointConfigType;
```

## 枚举值说明

| 枚举值 | 值 | 描述 | 适用接口 |
| --- | --- | --- | --- |
| HCOMM_ENDPOINT_CONFIG_TYPE_INVALID | -1 | 无效配置类型。 | - |
| HCOMM_ENDPOINT_CONFIG_TYPE_CTRL_PLANE_IP | 0 | 设置Endpoint的控制面IP地址，`info`指向的`CommAddr`类型必须为`COMM_ADDR_TYPE_IP_V4`或`COMM_ADDR_TYPE_IP_V6`。 | [HcommEndpointConfigSet](../control_plane_api/basic_resource_mgmt/HcommEndpointConfigSet.md) |
