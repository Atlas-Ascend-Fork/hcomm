# HcommEndpointConfigSet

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

设置Endpoint配置对象的属性。当前支持的属性类型请参见[HcommEndpointConfigType](../../datatype_definition/HcommEndpointConfigType.md)。

目前仅支持设置`HCOMM_ENDPOINT_CONFIG_TYPE_CTRL_PLANE_IP`，即控制面IP地址。接口会将`info`指向的`CommAddr`内容按值拷贝到配置对象中，调用返回后调用方可释放`info`指向的内存。

## 函数原型

```c
HcommResult HcommEndpointConfigSet(
    HcommEndpointConfig config, HcommEndpointConfigType type, uint32_t infoLen, const void *info)
```

## 参数说明

| 参数名 | 输入/输出 | 描述 |
| --- | --- | --- |
| config | 输入 | Endpoint配置对象句柄，须通过[HcommEndpointConfigCreate](HcommEndpointConfigCreate.md)创建。 |
| type | 输入 | 配置属性类型。<br>HcommEndpointConfigType类型的定义请参见[HcommEndpointConfigType](../../datatype_definition/HcommEndpointConfigType.md)。<br>当前仅支持`HCOMM_ENDPOINT_CONFIG_TYPE_CTRL_PLANE_IP`。 |
| infoLen | 输入 | `info`指向数据的长度，单位：字节。<br>须满足`infoLen >= sizeof(CommAddr)`。 |
| info | 输入 | 配置属性数据指针。<br>`type`为`HCOMM_ENDPOINT_CONFIG_TYPE_CTRL_PLANE_IP`时，`info`须指向`CommAddr`结构体，且`CommAddr.type`为`COMM_ADDR_TYPE_IP_V4`或`COMM_ADDR_TYPE_IP_V6`。<br>CommAddr类型的定义请参见[CommAddr](../../datatype_definition/CommAddr.md)。 |

## 返回值

HcommResult：接口成功返回0，其他失败。

- `0`（`HCOMM_SUCCESS`）：设置成功。
- `1`（`HCOMM_E_PARA`）：`type`非法、`infoLen`不足。
- `2`（`HCOMM_E_PTR`）：`config`或`info`为空指针。
- `5`（`HCOMM_E_NOT_SUPPORT`）：`CommAddr.type`非`IP_V4/IP_V6`。

## 约束说明

- `config`须通过[HcommEndpointConfigCreate](HcommEndpointConfigCreate.md)创建，且未调用[HcommEndpointConfigDestroy](HcommEndpointConfigDestroy.md)销毁。
- 当前`type`仅支持`HCOMM_ENDPOINT_CONFIG_TYPE_CTRL_PLANE_IP`，其他类型返回参数错误。
- 控制面地址仅支持`COMM_ADDR_TYPE_IP_V4`和`COMM_ADDR_TYPE_IP_V6`，不支持`GID`/`EID`/`ID`/`RESERVED`。
- `infoLen`须不小于`sizeof(CommAddr)`；`info`指向的`CommAddr`中与当前`type`无关的union字节会被忽略，接口内部会先清零再拷贝对应地址字段。
- 本接口只拷贝`CommAddr`的值，不保存`info`指针；调用返回后调用方可释放`info`指向的内存。
- 本接口须在调用[HcommEndpointCreateWithConfig](HcommEndpointCreateWithConfig.md)之前完成；Endpoint创建完成后，配置对象可立即销毁。
- 不得与[HcommEndpointConfigDestroy](HcommEndpointConfigDestroy.md)并发调用。

## 调用示例

```c
HcommEndpointConfig config = nullptr;
HcommEndpointConfigCreate(&config);

// 设置控制面IPv4地址
CommAddr ctrlAddr = {0};
ctrlAddr.type = COMM_ADDR_TYPE_IP_V4;
inet_pton(AF_INET, "192.168.1.101", &ctrlAddr.addr);
HcommResult ret = HcommEndpointConfigSet(
    config, HCOMM_ENDPOINT_CONFIG_TYPE_CTRL_PLANE_IP, sizeof(ctrlAddr), &ctrlAddr);
if (ret != 0) {
    printf("Failed to set ctrl plane addr, ret = %d\n", ret);
    HcommEndpointConfigDestroy(config);
    return ret;
}

// 使用配置创建Endpoint
EndpointDesc endpointDesc = {0};
EndpointHandle endpointHandle = nullptr;
HcommEndpointCreateWithConfig(&endpointDesc, config, &endpointHandle);
HcommEndpointConfigDestroy(config);
```
