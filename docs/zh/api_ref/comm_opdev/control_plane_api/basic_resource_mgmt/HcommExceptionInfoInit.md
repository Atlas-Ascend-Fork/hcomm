# HcommExceptionInfoInit

## 产品支持情况

<!-- npu="960" id6 -->
- Ascend 960DT系列产品：支持<!-- end id6 -->
<!-- npu="950" id1 -->
- Ascend 950PR&950DT系列产品：支持<!-- end id1 -->
<!-- npu="A3" id2 -->
- Atlas A3系列产品：支持<!-- end id2 -->
<!-- npu="910b" id3 -->
- Atlas A2系列产品：支持<!-- end id3 -->
<!-- npu="310p" id4 -->
- Atlas推理系列产品：支持<!-- end id4 -->
<!-- npu="910" id5 -->
- Atlas训练系列产品：支持<!-- end id5 -->

## 功能说明

初始化[HcommExceptionInfo](../../datatype_definition/HcommExceptionInfo.md)结构体。该接口将结构体全部字段清零并填充ABI校验头（header.version固定为HCOMM_EXCEPTION_VERSION、header.magicWord固定为HCOMM_EXCEPTION_MAGIC_WORD、header.size固定为sizeof(HcommExceptionInfo)），expandInfo.type置为HCOMM_EXCEPTION_INVALID，确保结构体处于明确的初始状态。

Device侧需自行组装异常信息的场景（如本地回调链分发）应使用本接口完成初始化，避免手工拼装校验头导致版本漂移。

## 函数原型

```c
static inline HcommResult HcommExceptionInfoInit(HcommExceptionInfo* exceptionInfo)
```

## 参数说明

| 参数名 | 输入/输出 | 描述 |
| --- | --- | --- |
| exceptionInfo | 输出 | 待初始化的异常信息结构体指针，函数会清零并填充该结构体；为NULL时返回错误。<br>HcommExceptionInfo类型的定义可参见[HcommExceptionInfo](../../datatype_definition/HcommExceptionInfo.md)。 |

## 返回值

[HcommResult](../../datatype_definition/HcommResult.md)：接口成功返回0，其他失败。

- 接口成功返回HCOMM_SUCCESS。
- exceptionInfo为空指针时返回HCOMM_E_PTR。

## 约束说明

- 本接口为static inline函数，定义于hcomm/hcomm_exception.h，随头文件内联展开，不引入额外链接依赖。
- 初始化后，调用方按实际场景填充有效载荷字段；Host场景有效字段口径参见[HcommExceptionInfo](../../datatype_definition/HcommExceptionInfo.md)。

## 调用示例

```c
#include "hcomm/hcomm_exception.h"

HcommExceptionInfo info;
HcommResult ret = HcommExceptionInfoInit(&info);
if (ret == 0) {
    // 初始化成功，按场景填充有效载荷字段（Host场景：thread/taskId/retCode/deviceId）
}
```
