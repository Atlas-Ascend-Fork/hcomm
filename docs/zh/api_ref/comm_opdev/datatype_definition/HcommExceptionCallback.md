# HcommExceptionCallback

## 功能说明

Host侧task exception回调函数原型。AI CPU线程执行通信任务出现异常时，HCOMM通过该回调将异常信息异步通知给调用方。

回调函数由调用方在[HcommExceptionRegisterCallback](../control_plane_api/basic_resource_mgmt/HcommExceptionRegisterCallback.md)注册，HCOMM在收到Device侧投递的异常事件后逐个调用。

## 定义

```c
typedef void (*HcommExceptionCallback)(const HcommExceptionInfo* exceptionInfo, void* userData);
```

## 参数说明

| 参数名 | 输入/输出 | 描述 |
| --- | --- | --- |
| exceptionInfo | 输入 | 异常信息结构体指针，指向HCOMM内部分发期的栈上快照，回调返回后失效，调用方不得持有该指针；Host场景仅header/thread/taskId/retCode/deviceId五个字段为有效信息（header含magicWord/version/size，供ABI校验），其余字段为无效值。结构体定义参见[HcommExceptionInfo](HcommExceptionInfo.md)。 |
| userData | 输入 | 注册时透传的用户自定义数据指针，HCOMM分发时原样传入回调；回调对该指针的修改不会回传给HCOMM。 |

## 约束说明

- 回调运行在HCOMM监听线程上下文中，应尽快返回，不得执行阻塞或长耗时操作，否则会延迟后续异常事件的处理。
- 回调内允许调用[HcommExceptionRegisterCallback](../control_plane_api/basic_resource_mgmt/HcommExceptionRegisterCallback.md)/[HcommExceptionUnregisterCallback](../control_plane_api/basic_resource_mgmt/HcommExceptionUnregisterCallback.md)。
- 回调内产生的错误由HCOMM捕获并记录日志，不会中断监听线程，但调用方不应依赖该兜底行为。
