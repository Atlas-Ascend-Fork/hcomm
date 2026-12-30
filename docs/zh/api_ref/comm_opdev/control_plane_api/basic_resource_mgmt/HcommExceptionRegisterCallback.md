# HcommExceptionRegisterCallback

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

注册Host侧task exception回调。AI CPU线程执行通信任务出现异常时，HCOMM通过回调将异常信息（失败任务定位所需的线程句柄、任务ID、错误码、设备ID）异步通知给调用方，用于将异步通信调用方从等待状态迁移为失败状态。

Host侧注册接口依赖驱动底层的跨设备事件上报机制，仅支持Ascend 950PR&950DT系列产品和Ascend 960DT系列产品及后续代际产品。本接口首次调用即探测esched（Event Scheduler，驱动事件调度器）扩展符号可用性：符号缺失时返回HCOMM_E_NOT_SUPPORT，调用方可据此降级走Device侧注册（同名接口，异常信息在Device侧回调中分发）；esched通道故障（启动失败或通道级错误）后，后续调用同样返回HCOMM_E_NOT_SUPPORT。

## 函数原型

```c
HcommResult HcommExceptionRegisterCallback(HcommExceptionCallback cb, void* userData)
```

## 参数说明

| 参数名 | 输入/输出 | 描述 |
| --- | --- | --- |
| cb | 输入 | 异常回调函数指针，类型为[HcommExceptionCallback](../../datatype_definition/HcommExceptionCallback.md)，不可为空。 |
| userData | 输入 | 用户自定义数据指针，回调触发时原样透传给回调函数，可为空。 |

## 返回值

[HcommResult](../../datatype_definition/HcommResult.md)：接口成功返回0，其他失败。

- 接口成功返回HCOMM_SUCCESS。
- cb为空指针时返回HCOMM_E_PTR。
- esched扩展符号缺失（首次调用即可检测）或esched通道已判定不可用（此前的监听启动失败或通道级错误）时返回HCOMM_E_NOT_SUPPORT，调用方可据此降级走Device侧注册。

## 约束说明

- 同一回调函数重复注册为幂等操作：不会重复入表，仅刷新透传的userData为最新值。
- 回调为快照后异步分发：调用[HcommExceptionUnregisterCallback](HcommExceptionUnregisterCallback.md)注销后，仍可能有在途回调正在执行；调用方须保证userData在回调不再被引用前保持存活（如延迟释放或引用计数），否则构成use-after-free。
- 回调函数内允许调用[HcommExceptionRegisterCallback](HcommExceptionRegisterCallback.md)/[HcommExceptionUnregisterCallback](HcommExceptionUnregisterCallback.md)（HCOMM内部已通过快照机制保证不发生死锁）。
- 回调收到的[HcommExceptionInfo](../../datatype_definition/HcommExceptionInfo.md)结构体中，Host场景仅header/thread/taskId/retCode/deviceId为有效信息，channel/rsvd/expandInfo等字段均为无效值（expandInfo.type为HCOMM_EXCEPTION_INVALID）。
- 监听生命周期由HCOMM内部管理：首次分配AI CPU线程时拉起监听，所有设备线程全部销毁且收到teardown通知后自动停止，调用方无需关心启停时序。
- **NOT_SUPPORT返回的时序语义**：esched扩展符号缺失在首次调用本接口时即可检测（弱符号在动态链接期已解析）；attach/subscribe等启动失败在首次`HcommThreadAlloc`后才发生，需通过后续调用本接口（幂等，仅刷新userData）感知。

## 调用示例

```c
#include "hcomm/hcomm_exception.h"

/* MyContext/OnTaskFailed/FallbackToDeviceRegister为调用方业务定义，此处仅示意 */
static void MyExceptionHandler(const HcommExceptionInfo* info, void* userData)
{
    // 按thread句柄反查业务slot，将异步调用方从WAITING迁移为FAILED
    MyContext* ctx = (MyContext*)(userData);
    ctx->OnTaskFailed(info->thread, info->taskId, info->retCode, info->deviceId);
}

int RegisterExceptionHandler(MyContext* ctx)
{
    HcommResult ret = HcommExceptionRegisterCallback(MyExceptionHandler, ctx);
    if (ret == HCOMM_E_NOT_SUPPORT) {
        // 环境不支持Host侧回调，降级走Device侧注册
        return FallbackToDeviceRegister();
    }
    return (ret == HCOMM_SUCCESS) ? 0 : -1;
}
```
