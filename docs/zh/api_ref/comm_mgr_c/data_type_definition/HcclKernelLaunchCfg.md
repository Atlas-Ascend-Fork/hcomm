# HcclKernelLaunchCfg

## 功能说明

用于描述AI CPU运行核函数的配置信息，包含超时时间等配置参数，结构体总大小为128字节。

## 定义原型

```c
typedef struct {
    CommAbiHeader header;
    uint64_t timeOut;
    uint32_t execTimeOut;
    uint8_t reserved[100];
} HcclKernelLaunchCfg;
```

## 参数说明

- **header**：ABI头部，包含版本等信息。类型定义请参见[CommAbiHeader](../../comm_opdev/datatype_definition/CommAbiHeader.md) 。
- **timeOut**：AICPU kernel下发/调度等待超时时间，单位为秒，对应`aclrtLaunchKernelWithConfig`的`ACL_RT_LAUNCH_KERNEL_ATTR_TIMEOUT`属性。
- **execTimeOut**：用户配置的kernel基础执行超时时间，单位为秒。HCOMM据此派生设备侧软件超时和重执行等待超时；0表示不启用设备侧软件超时，调用HcclKernelLaunchCfgInit后默认值为0。该字段与timeOut对应不同计时阶段，不能互相替代。
- **reserved**：预留字段，长度100字节，用于未来扩展。
