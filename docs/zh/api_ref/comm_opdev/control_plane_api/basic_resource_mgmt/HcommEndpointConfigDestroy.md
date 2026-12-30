# HcommEndpointConfigDestroy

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

销毁Endpoint配置对象，释放[HcommEndpointConfigCreate](HcommEndpointConfigCreate.md)创建的对象。

## 函数原型

```c
HcommResult HcommEndpointConfigDestroy(HcommEndpointConfig config)
```

## 参数说明

| 参数名 | 输入/输出 | 描述 |
| --- | --- | --- |
| config | 输入 | Endpoint配置对象句柄，须通过[HcommEndpointConfigCreate](HcommEndpointConfigCreate.md)创建。<br>HcommEndpointConfig类型的定义请参见[HcommEndpointConfig](../../datatype_definition/HcommEndpointConfig.md)。 |

## 返回值

HcommResult：接口成功返回0，其他失败。

- `0`（`HCOMM_SUCCESS`）：销毁成功。
- `2`（`HCOMM_E_PTR`）：`config`为空指针。

## 约束说明

- `config`不可为空指针。
- 销毁后`config`句柄失效，不得再次用于[HcommEndpointConfigSet](HcommEndpointConfigSet.md)或[HcommEndpointCreateWithConfig](HcommEndpointCreateWithConfig.md)，也不得重复销毁。
- 配置对象在[HcommEndpointCreateWithConfig](HcommEndpointCreateWithConfig.md)调用完成后即可销毁，不影响已创建的Endpoint。
- 配置对象的生命周期由调用方维护：接口不跟踪已销毁状态，调用方须保证配置对象只销毁一次；销毁后再次使用或重复销毁属于未定义行为。
- 不得与[HcommEndpointConfigSet](HcommEndpointConfigSet.md)并发调用。

## 调用示例

```c
HcommEndpointConfig config = nullptr;
HcommEndpointConfigCreate(&config);

CommAddr ctrlAddr = {0};
ctrlAddr.type = COMM_ADDR_TYPE_IP_V4;
inet_pton(AF_INET, "192.168.1.101", &ctrlAddr.addr);
HcommEndpointConfigSet(config, HCOMM_ENDPOINT_CONFIG_TYPE_CTRL_PLANE_IP, sizeof(ctrlAddr), &ctrlAddr);

EndpointDesc endpointDesc = {0};
EndpointHandle endpointHandle = nullptr;
HcommEndpointCreateWithConfig(&endpointDesc, config, &endpointHandle);

// Endpoint创建完成后即可销毁配置对象
HcommResult ret = HcommEndpointConfigDestroy(config);
if (ret != 0) {
    printf("Failed to destroy endpoint config, ret = %d\n", ret);
}
```
