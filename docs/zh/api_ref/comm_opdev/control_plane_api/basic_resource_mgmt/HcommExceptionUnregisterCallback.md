# HcommExceptionUnregisterCallback

## 产品支持情况

<!-- npu="960" id6 -->
- Ascend 960DT系列产品：支持<!-- end id6 -->
<!-- npu="950" id1 -->
- Ascend 950PR&950DT系列产品：支持<!-- end id1 -->
<!-- npu="A3" id2 -->
- Atlas A3系列产品：不支持<!-- end id2 -->
<!-- npu="910b" id3 -->
- Atlas A2系列产品：不支持<!-- end id3 -->
<!-- npu="310p" id4 -->
- Atlas推理系列产品：不支持<!-- end id4 -->
<!-- npu="910" id5 -->
- Atlas训练系列产品：不支持<!-- end id5 -->

## 功能说明

注销已注册的Host侧task exception回调。注销后，后续异常事件不再分发到该回调。

## 函数原型

```c
HcommResult HcommExceptionUnregisterCallback(HcommExceptionCallback cb)
```

## 参数说明

| 参数名 | 输入/输出 | 描述 |
| --- | --- | --- |
| cb | 输入 | 需要注销的回调函数指针，类型为[HcommExceptionCallback](../../datatype_definition/HcommExceptionCallback.md)，不可为空。 |

## 返回值

[HcommResult](../../datatype_definition/HcommResult.md)：接口成功返回0，其他失败。

- 接口成功返回HCOMM_SUCCESS。
- cb为空指针时返回HCOMM_E_PTR。

## 约束说明

- 注销仅保证后续异常事件不再分发到该回调；已在途的回调仍会执行完毕。userData的释放时机约束见[HcommExceptionRegisterCallback](HcommExceptionRegisterCallback.md)。
- 注销未注册过的回调函数为幂等操作，返回HCOMM_SUCCESS。

## 调用示例

```c
#include "hcomm/hcomm_exception.h"

static void MyExceptionHandler(const HcommExceptionInfo* info, void* userData) { /* ... */ }

void UnregisterExceptionHandler(void)
{
    // 注销后不再收到新的异常事件；在途回调执行完毕后再释放userData
    HcommExceptionUnregisterCallback(MyExceptionHandler);
}
```
