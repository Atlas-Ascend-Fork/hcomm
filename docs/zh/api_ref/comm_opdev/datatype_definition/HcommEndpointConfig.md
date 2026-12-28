# HcommEndpointConfig

## 功能说明

Endpoint配置对象的不透明句柄，用于[HcommEndpointCreateWithConfig](../control_plane_api/basic_resource_mgmt/HcommEndpointCreateWithConfig.md)接口传入控制面地址等配置。

配置对象通过[HcommEndpointConfigCreate](../control_plane_api/basic_resource_mgmt/HcommEndpointConfigCreate.md)创建，通过[HcommEndpointConfigSet](../control_plane_api/basic_resource_mgmt/HcommEndpointConfigSet.md)设置属性，使用完毕后通过[HcommEndpointConfigDestroy](../control_plane_api/basic_resource_mgmt/HcommEndpointConfigDestroy.md)销毁。

配置对象的生命周期由调用方维护：调用方须保证在调用`HcommEndpointConfigSet`和`HcommEndpointCreateWithConfig`时配置对象仍有效；调用`HcommEndpointConfigDestroy`后句柄立即失效，接口不跟踪已销毁状态，销毁后再次使用或重复销毁属于未定义行为。

## 定义原型

```c
typedef void* HcommEndpointConfig;
```
