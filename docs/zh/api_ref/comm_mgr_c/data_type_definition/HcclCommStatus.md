# HcclCommStatus

## 功能说明

通信域状态信息。

## 定义原型

```c
typedef enum {
    HCCL_COMM_STATUS_READY = 0,
    HCCL_COMM_STATUS_SUSPENDING = 1,
    HCCL_COMM_STATUS_OP_RETRYING = 2,
    HCCL_COMM_STATUS_INVALID = 254,
    HCCL_COMM_STATUS_RESERVED = 255
} HcclCommStatus;
```

## 状态说明

`HCCL_COMM_STATUS_OP_RETRYING`（2）用于算子重执行流程。AICPU在重新展开故障算子前进入该状态。重新展开和队列状态查询成功且未检测到新的可重执行故障后，通信域恢复为`HCCL_COMM_STATUS_READY`。

调用方应识别该状态，并由既有重执行流程继续处理故障算子。普通新算子下发可等待状态恢复为`HCCL_COMM_STATUS_READY`后继续。算子执行完成仍应通过原有同步机制确认。
