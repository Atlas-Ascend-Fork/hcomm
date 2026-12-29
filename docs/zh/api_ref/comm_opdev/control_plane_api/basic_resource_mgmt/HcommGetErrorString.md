# HcommGetErrorString

## 产品支持情况

<!-- npu="960" id1 -->
- Ascend 960DT系列产品：支持
<!-- end id1 -->
<!-- npu="950" id2 -->
- Ascend 950PR&950DT系列产品：支持
<!-- end id2 -->
<!-- npu="A3" id3 -->
- Atlas A3系列产品：支持
<!-- end id3 -->
<!-- npu="910b" id4 -->
- Atlas A2系列产品：支持
<!-- end id4 -->
<!-- npu="910" id5 -->
- Atlas训练系列产品：不支持
<!-- end id5 -->
<!-- npu="310p" id6 -->
- Atlas推理系列产品：不支持
<!-- end id6 -->

## 功能说明

解析HcommResult类型的错误码。

## 函数原型

```c
const char *HcommGetErrorString(HcommResult code)
```

## 参数说明

| 参数名 | 输入/输出 | 描述 |
| --- | --- | --- |
| code | 输入 | 需要解析的错误码，[HcommResult](../../datatype_definition/HcommResult.md)类型。 |

## 返回值

`const char *` 指针，指向 HcommResult 类型错误码对应的字符串描述；未识别的错误码返回 `unknown error`。

## 约束说明

- 本接口可解析的错误码即[HcommResult](../../datatype_definition/HcommResult.md)中定义的取值；未定义的错误码返回`unknown error`。

## 调用示例

```c
// 调用HCOMM基础通信接口失败时，解析返回的错误码
EndpointHandle endpointHandle;
HcommResult result = HcommEndpointCreate(&endpointDesc, &endpointHandle);
if (result != HCOMM_SUCCESS) {
    const char *errStr = HcommGetErrorString(result);
    printf("HcommEndpointCreate failed: %s\n", errStr);
}
```
