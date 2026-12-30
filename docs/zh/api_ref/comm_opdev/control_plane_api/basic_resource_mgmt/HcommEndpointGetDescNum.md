# HcommEndpointGetDescNum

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

查询指定NPU设备上的网络语义`Endpoint`数量。调用方可根据返回的数量申请`Endpoint`描述数组，再调用[`HcommEndpointGetDescs`](HcommEndpointGetDescs.md)获取`Endpoint`描述。

## 函数原型

```c
HcommResult HcommEndpointGetDescNum(int32_t userDevId, uint32_t *descNum)
```

## 参数说明

| 参数名 | 输入/输出 | 描述 |
| --- | --- | --- |
| `userDevId` | 输入 | NPU用户设备ID。 |
| `descNum` | 输出 | 接口调用成功时，返回网络语义`Endpoint`的数量；当该指针非空但接口调用失败时，值为`0`。该参数不能为空指针。 |

## 返回值

`HcommResult`：接口返回`0`表示成功，其他值表示失败。

## 约束说明

- 当前支持Ascend 950PR&950DT系列产品、Ascend 960DT系列产品、Atlas A3系列产品和Atlas A2系列产品。
- 查询范围仅包含网络语义`Endpoint`。Ascend 950PR&950DT系列产品和Ascend 960DT系列产品返回的通信协议包括`COMM_PROTOCOL_UBC_CTP`、`COMM_PROTOCOL_UBG`和`COMM_PROTOCOL_UBOE`；Atlas A3/A2系列产品返回`COMM_PROTOCOL_ROCE`。不返回`COMM_PROTOCOL_UB_MEM`、`COMM_PROTOCOL_HCCS`等内存语义`Endpoint`。
- `userDevId`必须是有效且在位的NPU用户设备ID。
- Ascend 950PR&950DT系列产品和Ascend 960DT系列产品未配置EID，或Atlas A3/A2系列产品未配置网卡IP时，接口返回未找到错误，此时`descNum`为`0`；Atlas A3/A2系列产品网卡IP查询能力由驱动包提供，驱动包不支持时接口返回不支持错误。

## 调用示例

```c
#include <stdio.h>

#include "hcomm_res.h"

int main(void)
{
    /* 输入：待查询的NPU用户设备ID。 */
    const int32_t userDevId = 0;

    /* 输出：网络语义Endpoint的数量。 */
    uint32_t descNum = 0;
    HcommResult result = HcommEndpointGetDescNum(userDevId, &descNum);
    if (result != 0) {
        (void)fprintf(stderr, "HcommEndpointGetDescNum failed, result = %d\n", (int)result);
        return 1;
    }

    (void)printf("Endpoint description count: %u\n", descNum);
    return 0;
}
```
