# HcommEndpointCreate

## 产品支持情况

<!-- npu="960" id9 -->
- Ascend 960DT系列产品：支持
<!-- end id9 -->
<!-- npu="950" id1 -->
- Ascend 950PR&950DT系列产品：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- Atlas A3 训练系列产品/Atlas A3 推理系列产品：支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- Atlas A2 训练系列产品/Atlas A2 推理系列产品：支持
<!-- end id3 -->
<!-- npu="910" id4 -->
- Atlas训练系列产品：不支持
<!-- end id4 -->
<!-- npu="310p" id5 -->
- Atlas推理系列产品：不支持
<!-- end id5 -->

## 功能说明

创建通信设备Endpoint。

## 函数原型

```c
HcommResult HcommEndpointCreate(const EndpointDesc *endpoint, EndpointHandle *endpointHandle)
```

## 参数说明

| 参数名 | 输入/输出 | 描述 |
| --- | --- | --- |
| endpoint | 输入 | Endpoint初始化配置信息。<br>必填成员：protocol、commAddr、loc。<br>EndpointDesc类型的定义请参见[EndpointDesc](../../datatype_definition/EndpointDesc.md)。 |
| endpointHandle | 输出 | 返回的Endpoint句柄。<br>EndpointHandle类型的定义请参见[EndpointHandle](../../datatype_definition/EndpointHandle.md)。 |

## 返回值

HcommResult：接口返回0表示成功，其他失败。

## 约束说明

支持的protocol与Endpoint位置（loc）、芯片型号有关，具体如下。协议与芯片类型不匹配时，接口返回失败。

<!-- npu="960" id10 -->
针对Ascend 960DT系列产品：

- Endpoint位置（loc）可为HOST侧或DEVICE侧。
- HOST侧支持的protocol为RoCE、UB_CTP。
- DEVICE侧支持的protocol为UB_CTP、UB_MEM、PCIe、UBoE、UB_RTP。
- 仅HOST侧且protocol为RoCE时支持使用GID作为数据面创建Endpoint。

不支持HCCS协议。
<!-- end id10 -->

<!-- npu="950" id6 -->
针对Ascend 950PR/Ascend 950DT：

- Endpoint位置（loc）可为HOST侧或DEVICE侧。
- HOST侧支持的protocol为RoCE、UB_CTP。
- DEVICE侧支持的protocol为UB_CTP、UB_MEM、PCIe、UBoE、UB_RTP。
- 仅HOST侧且protocol为RoCE时支持使用GID作为数据面创建Endpoint。

不支持HCCS协议。
<!-- end id6 -->

<!-- npu="A3" id7 -->
针对Atlas A3 训练系列产品/Atlas A3 推理系列产品：

- 仅支持Endpoint位于DEVICE侧。
- DEVICE侧支持的protocol为RoCE、HCCS。

不支持Endpoint位于HOST侧；不支持UB_CTP、UB_MEM、PCIe、UBoE、UB_RTP等协议。
<!-- end id7 -->

<!-- npu="910b" id8 -->
针对Atlas A2 训练系列产品/Atlas A2 推理系列产品：

- 仅支持Endpoint位于DEVICE侧。
- DEVICE侧支持的protocol为RoCE、HCCS。

不支持Endpoint位于HOST侧；不支持UB_CTP、UB_MEM、PCIe、UBoE、UB_RTP等协议。
<!-- end id8 -->

## 调用示例

```c
struct in_addr ipAddr;
inet_pton(AF_INET, "192.168.1.100", &ipAddr);
const EndpointDesc endpointDesc = {
    .protocol = COMM_PROTOCOL_UB_RTP,
    .commAddr = {
        .type = COMM_ADDR_TYPE_IP_V4,
        .addr = ipAddr
    },
    .loc = {
        .locType = ENDPOINT_LOC_TYPE_DEVICE,
        .device = {
            .devPhyId = 0,
            .superDevId = 0,
            .serverIdx = 0,
            .superPodIdx = 0
        }
    },
    .raws = {0}
};
EndpointHandle endpointHandle = nullptr;
HcommResult result = HcommEndpointCreate(&endpointDesc, &endpointHandle);
```
