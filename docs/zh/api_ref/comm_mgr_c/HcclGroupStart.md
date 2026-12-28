# HcclGroupStart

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
<!-- npu="310p" id5 -->
- Atlas推理系列产品：不支持
<!-- end id5 -->
<!-- npu="910" id6 -->
- Atlas训练系列产品：不支持
<!-- end id6 -->

## 功能说明

开始一个组调用。

在HcclGroupStart和HcclGroupEnd之间调用多个函数，组调用支持以下三种场景：

- 单进程多线程管理NPU：支持调用通信域管理接口[HcclCommInitClusterInfo](HcclCommInitClusterInfo.md)、[HcclCommInitClusterInfoConfig](HcclCommInitClusterInfoConfig.md)、[HcclCommInitRootInfo](HcclCommInitRootInfo.md)、[HcclCommInitRootInfoConfig](HcclCommInitRootInfoConfig.md)  、[HcclCommDestroy](HcclCommDestroy.md)。
- 除以下产品暂不支持外，其余产品均支持集合通信：
  <!-- npu="960,950" id7 -->
  <!-- npu="960" id8 -->
  - Ascend 960DT系列产品
  <!-- end id8 -->
  <!-- npu="950" id9 -->
  - Ascend 950PR&950DT系列产品
  <!-- end id9 -->
  <!-- end id7 -->
- 支持点对点通信，并合并处理。

## 函数原型

```c
HcclResult HcclGroupStart()
```

## 参数说明

无

## 返回值

[HcclResult](./data_type_definition/HcclResult.md)：接口成功返回HCCL_SUCCESS，其他失败。

## 约束说明

- 仅支持在单机环境中使用组调用接口进行通信域管理。
- 在一个组调用中，通信域管理、集合通信、点对点通信类型的接口不可混用。
- 组调用接口使用时，不支持调用[HcclBatchSendRecv](https://gitcode.com/cann/hccl/blob/master/docs/zh/api_ref/comm_op_interface/HcclBatchSendRecv.md)接口。
- 组调用接口使用时，须确保各集合通信间无依赖关系。
- HcclGroupStart必须和HcclGroupEnd配套使用，HcclGroupStart在前，HcclGroupEnd在后。

## 调用示例

- 示例一：单进程多线程管理NPU

    ```c
    HcclComm hccl_comms[devCount];
    HcclGroupStart();
    for(int i = 0; i < ndev; i++){
        //
            aclrtSetDevice(i);
            HcclCommInitRootInfo(devCount, &rootInfo, global_rank, &(hccl_comms[i]));
        }
    HcclGroupEnd();
    ```

- 示例二：集合通信调用示例

    ```c
    HcclGroupStart();
        HCCLCHECK(HcclReduceScatter(sendBuf, recvBuf, 1, HCCL_DATA_TYPE_FP32, HCCL_REDUCE_SUM, hcclComm, stream));
        HCCLCHECK(HcclAllGather(recvBuf, sendBuf, 1, HCCL_DATA_TYPE_FP32, hcclComm, stream));
    HcclGroupEnd();
    ```

- 示例三：点对点通信调用示例

    ```c
    HcclGroupStart();
    for(int i = 0; i < devCount; i++){
        HCCLCHECK(HcclSend(sendBuf[i], count, HCCL_DATA_TYPE_FP32, i, hcclComm, stream));
        }
    for(int i = 0; i < devCount; i++){
        HCCLCHECK(HcclRecv(recvBuf[i], count, HCCL_DATA_TYPE_FP32, i, hcclComm, stream));
        }
    HcclGroupEnd();
    ```
