# HcommEndpointConfigCreate

## 产品支持情况

<!-- npu="960" id6 -->
- Ascend 960DT系列产品：支持
<!-- end id6 -->
<!-- npu="950" id1 -->
- Ascend 950PR&950DT系列产品：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- Atlas A3系列产品：支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- Atlas A2系列产品：支持
<!-- end id3 -->
<!-- npu="910" id4 -->
- Atlas训练系列产品：不支持
<!-- end id4 -->
<!-- npu="310p" id5 -->
- Atlas推理系列产品：不支持
<!-- end id5 -->

## 功能说明

创建Endpoint配置对象，用于[HcommEndpointCreateWithConfig](HcommEndpointCreateWithConfig.md)接口传入控制面地址等配置。

配置对象创建后，可通过[HcommEndpointConfigSet](HcommEndpointConfigSet.md)设置属性，使用完毕后须通过[HcommEndpointConfigDestroy](HcommEndpointConfigDestroy.md)销毁。

## 函数原型

```c
HcommResult HcommEndpointConfigCreate(HcommEndpointConfig *config)
```

## 参数说明

| 参数名 | 输入/输出 | 描述 |
| --- | --- | --- |
| config | 输出 | Endpoint配置对象的不透明句柄。<br>HcommEndpointConfig类型的定义请参见[HcommEndpointConfig](../../datatype_definition/HcommEndpointConfig.md)。<br>调用者仅需传入指针，由接口内部分配并返回句柄。 |

## 返回值

HcommResult：接口成功返回0，其他失败。

- `0`（`HCOMM_SUCCESS`）：创建成功。
- `2`（`HCOMM_E_PTR`）：`config`为空指针，或配置对象内存分配失败。

## 约束说明

- 调用者须确保传入的`config`指针有效。
- 创建的配置对象使用完毕后必须调用[HcommEndpointConfigDestroy](HcommEndpointConfigDestroy.md)销毁，否则会导致内存泄漏。
- 配置对象在[HcommEndpointCreateWithConfig](HcommEndpointCreateWithConfig.md)调用完成后即可销毁，不影响已创建的Endpoint。
- 配置对象的生命周期由调用方维护：调用方须保证在调用[HcommEndpointConfigSet](HcommEndpointConfigSet.md)和[HcommEndpointCreateWithConfig](HcommEndpointCreateWithConfig.md)时配置对象仍有效；接口不跟踪已销毁状态，调用[HcommEndpointConfigDestroy](HcommEndpointConfigDestroy.md)后再次使用或重复销毁属于未定义行为。
- 配置对象默认未设置控制面地址；未通过[HcommEndpointConfigSet](HcommEndpointConfigSet.md)设置控制面地址即用于[HcommEndpointCreateWithConfig](HcommEndpointCreateWithConfig.md)，会返回`HCOMM_E_PARA`。

## 调用示例

```c
HcommEndpointConfig config = nullptr;
HcommResult ret = HcommEndpointConfigCreate(&config);
if (ret != 0) {
    printf("Failed to create endpoint config, ret = %d\n", ret);
    return ret;
}

// 设置控制面IP地址
CommAddr ctrlAddr = {0};
ctrlAddr.type = COMM_ADDR_TYPE_IP_V4;
inet_pton(AF_INET, "192.168.1.101", &ctrlAddr.addr);
HcommEndpointConfigSet(config, HCOMM_ENDPOINT_CONFIG_TYPE_CTRL_PLANE_IP, sizeof(ctrlAddr), &ctrlAddr);

// 使用配置创建Endpoint（endpointDesc按需填充）
EndpointDesc endpointDesc = {0};
EndpointHandle endpointHandle = nullptr;
HcommEndpointCreateWithConfig(&endpointDesc, config, &endpointHandle);

// 配置对象使用完毕后销毁
HcommEndpointConfigDestroy(config);
```
