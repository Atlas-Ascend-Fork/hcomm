# HcommEndpointCreateWithConfig

## 产品支持情况

<!-- npu="960" id10 -->
- Ascend 960DT系列产品：支持
<!-- end id10 -->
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

带配置创建通信设备Endpoint。

- `config`为`nullptr`时，行为与[HcommEndpointCreate](HcommEndpointCreate.md)完全等价（包含NIC插件探测流程）。
- `config`非空时，必须已通过[HcommEndpointConfigSet](HcommEndpointConfigSet.md)设置控制面IP地址；接口只创建内置（builtin）Endpoint，不走NIC插件流程。配置的控制面地址用于控制面socket监听与建链。
- 数据面仍使用`EndpointDesc.commAddr`中的地址（可为`COMM_ADDR_TYPE_GID`），从而实现控制通道与数据通道分离。
- 配置对象在接口返回后即可销毁，Endpoint不持有配置对象指针。

## 函数原型

```c
HcommResult HcommEndpointCreateWithConfig(
    const EndpointDesc *endpoint, HcommEndpointConfig config, EndpointHandle *endpointHandle)
```

## 参数说明

| 参数名 | 输入/输出 | 描述 |
| --- | --- | --- |
| endpoint | 输入 | Endpoint初始化配置信息。<br>必填成员：`protocol`、`commAddr`、`loc`。<br>EndpointDesc类型的定义请参见[EndpointDesc](../../datatype_definition/EndpointDesc.md)。<br>数据面地址可为`COMM_ADDR_TYPE_GID`，此时`commAddr.hcaNameGidIndex`指向`hca_name:gid_index`字符串。 |
| config | 输入 | Endpoint配置对象句柄，可为`nullptr`（等价于[HcommEndpointCreate](HcommEndpointCreate.md)）。<br>非空时须通过[HcommEndpointConfigCreate](HcommEndpointConfigCreate.md)创建，并通过[HcommEndpointConfigSet](HcommEndpointConfigSet.md)设置`HCOMM_ENDPOINT_CONFIG_TYPE_CTRL_PLANE_IP`。<br>HcommEndpointConfig类型的定义请参见[HcommEndpointConfig](../../datatype_definition/HcommEndpointConfig.md)。 |
| endpointHandle | 输出 | 返回的Endpoint句柄。<br>EndpointHandle类型的定义请参见[EndpointHandle](../../datatype_definition/EndpointHandle.md)。 |

## 返回值

HcommResult：接口成功返回0，其他失败。

- `0`（`HCOMM_SUCCESS`）：创建成功。
- `1`（`HCOMM_E_PARA`）：`endpoint`描述非法，或非空`config`未调用[HcommEndpointConfigSet](HcommEndpointConfigSet.md)设置控制面地址。
- `2`（`HCOMM_E_PTR`）：`endpoint`、`endpointHandle`为空指针。
- `5`（`HCOMM_E_NOT_SUPPORT`）：非空config用于非HOST侧（如DEVICE侧）Endpoint，或GID数据面地址用于创建非HOST侧RoCE的Endpoint。
- 其他错误码：Endpoint创建或初始化失败返回的错误码。

## 约束说明

- 当config为nullptr时，行为与[HcommEndpointCreate](HcommEndpointCreate.md)完全等价。

<!-- npu="A3,910b" id6 -->
- 针对如下产品，仅支持config配置为nullptr。
  <!-- npu="A3" id7 -->
  - Atlas A3系列产品
  <!-- end id7 -->
  <!-- npu="910b" id8 -->
  - Atlas A2系列产品
  <!-- end id8 -->
<!-- end id6 -->

<!-- npu="960" id11 -->
- 针对Ascend 960DT系列产品，支持配置config。

  当配置了config时，有以下额外约束：
    - 仅HOST侧的Endpoint支持配置config用于设置控制通道地址。DEVICE侧Endpoint不支持设置控制通道地址。
    - 控制面地址仅支持IPv4/IPv6；config中的GID/EID/ID/RESERVED类型地址会被`HcommEndpointConfigSet`拒绝。
    - 仅HOST侧且protocol为RoCE时支持使用GID作为数据面创建Endpoint。
<!-- end id11 -->

<!-- npu="950" id9 -->
- 针对Ascend 950PR&950DT系列产品，支持配置config。

  当配置了config时，有以下额外约束：
    - 仅HOST侧的Endpoint支持配置config用于设置控制通道地址。DEVICE侧Endpoint不支持设置控制通道地址。
    - 控制面地址仅支持IPv4/IPv6；config中的GID/EID/ID/RESERVED类型地址会被`HcommEndpointConfigSet`拒绝。
    - 仅HOST侧且protocol为RoCE时支持使用GID作为数据面创建Endpoint。
<!-- end id9 -->

- config对象在本接口调用完成后即可通过[HcommEndpointConfigDestroy](HcommEndpointConfigDestroy.md)销毁，不影响已创建的Endpoint。

## 调用示例

```c
/* 1. 构造GID数据面EndpointDesc（hca_name:gid_index） */
static char gidText[] = "mlnx5_1:1";
EndpointDesc endpointDesc = {0};
endpointDesc.protocol = COMM_PROTOCOL_ROCE;
endpointDesc.commAddr.type = COMM_ADDR_TYPE_GID;
endpointDesc.commAddr.hcaNameGidIndex = gidText;
endpointDesc.loc.locType = ENDPOINT_LOC_TYPE_HOST;
endpointDesc.loc.host.id = 0;

/* 2. 创建配置对象并设置控制面IPv4地址 */
HcommEndpointConfig config = nullptr;
HcommEndpointConfigCreate(&config);
CommAddr ctrlAddr = {0};
ctrlAddr.type = COMM_ADDR_TYPE_IP_V4;
inet_pton(AF_INET, "192.168.1.101", &ctrlAddr.addr);
HcommEndpointConfigSet(
    config, HCOMM_ENDPOINT_CONFIG_TYPE_CTRL_PLANE_IP, sizeof(ctrlAddr), &ctrlAddr);

/* 3. 带配置创建Endpoint */
EndpointHandle endpointHandle = nullptr;
HcommResult ret = HcommEndpointCreateWithConfig(&endpointDesc, config, &endpointHandle);
if (ret != 0) {
    printf("Failed to create endpoint with config, ret = %d\n", ret);
    HcommEndpointConfigDestroy(config);
    return ret;
}

/* 4. 配置对象可立即销毁 */
HcommEndpointConfigDestroy(config);

/* 5. 查询控制面监听端口 */
uint32_t listenPort = 0;
HcommEndpointGetListenPort(endpointHandle, &listenPort);
```
