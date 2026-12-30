# HcommWriteReduceWithNotifyOnThread

## 产品支持情况

<!-- npu="960" id7 -->
- Ascend 960DT系列产品：支持
<!-- end id7 -->
<!-- npu="950" id1 -->
- Ascend 950PR&950DT系列产品：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- Atlas A3系列产品：不支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- Atlas A2系列产品：不支持
<!-- end id3 -->
<!-- npu="910" id4 -->
- Atlas训练系列产品：不支持
<!-- end id4 -->
<!-- npu="310p" id5 -->
- Atlas推理系列产品：不支持
<!-- end id5 -->

## 功能说明

向channel上的指定内存写数据，将src中长度为count\*sizeof\(dataType\)的内存数据，与dst所指向的相同长度的内存数据进行reduceOp操作，并将结果输出到dst中，并向dst所在节点发送同步信号。接口调用方为src所在节点，该接口为异步接口。

## 函数原型

```c
int32_t HcommWriteReduceWithNotifyOnThread(ThreadHandle thread, ChannelHandle channel, void *dst, const void *src, uint64_t count, HcommDataType dataType, HcommReduceOp reduceOp, uint32_t remoteNotifyIdx)
```

## 参数说明

| 参数名 | 输入/输出 | 描述 |
| --- | --- | --- |
| thread | 输入 | 通信线程句柄，为通过[HcclThreadAcquire](../../../control_plane_api/comms_domain_resource_mgmt/HcclThreadAcquire.md)接口获取到的threads。<br>ThreadHandle类型的定义可参见[ThreadHandle](../../../datatype_definition/ThreadHandle.md)。 |
| channel | 输入 | 通信通道句柄，为通过[HcclChannelAcquire](../../../control_plane_api/comms_domain_resource_mgmt/HcclChannelAcquire.md)接口获取到的channels。<br>ChannelHandle类型的定义可参见[ChannelHandle](../../../datatype_definition/ChannelHandle.md)。 |
| dst | 输出 | 目的内存地址，使用指定channel对端的HCCL通信内存。 |
| src | 输入 | 源内存地址，使用通信域中本端rank的HCCL通信内存。 |
| count | 输入 | 元素个数。 |
| dataType | 输入 | 数据类型。<br>HcommDataType类型的定义请参见[HcommDataType](../../../datatype_definition/HcommDataType.md)。<br>不同产品型号支持的数据类型定义不同，详细请参见[dataType说明](#datatype说明)。|
| reduceOp | 输入 | 归约操作类型。AICPU_TS路径支持：sum、max、min、prod；内置Host通道路径仅支持：sum、max、min。<br>HcommReduceOp类型的定义请参见[HcommReduceOp](../../../datatype_definition/HcommReduceOp.md)。 |
| remoteNotifyIdx | 输入 | 通信通道另一端的Notify索引。<br>取值范围：[0, [HcclChannelAcquire](../../../control_plane_api/comms_domain_resource_mgmt/HcclChannelAcquire.md)接口传入的channelDescs参数中的notifyNum)。 |

### dataType说明

本接口的支持范围与调用引擎相关。

<!-- npu="960,950" id6 -->
- 针对如下产品：

  <!-- npu="960" id8 -->
  - Ascend 960DT系列产品
  <!-- end id8 -->

  <!-- npu="950" id9 -->
  - Ascend 950PR&950DT系列产品
  <!-- end id9 -->

  - AICPU_TS路径：支持int8、int16、int32、uint8、uint16、uint32、int64、uint64、float16、float32、float64、bfp16，以及int128、hif8、fp8e4m3、fp8e5m2、fp8e8m0（部分类型按产品形态裁剪）；归约操作支持sum、max、min、prod。
  - 内置Host通道路径（COMM_ENGINE_CPU，HostCpuRoceChannel）：支持int8、int16、int32、float16、float32、bfp16；归约操作支持sum、max、min。不满足该矩阵时返回HCCL_E_PARA。
  <!-- end id6 -->

## 返回值

int32_t：接口成功返回0，其他失败。

## 约束说明

- 该接口需要配合[HcommChannelNotifyWaitOnThread](HcommChannelNotifyWaitOnThread.md)使用。
- AICPU_TS路径：在Ascend 950PR&950DT系列产品上，仅支持AICPU_TS模式下、在Device侧调用该接口。
- 内置Host通道路径：在Ascend 950PR&950DT系列产品上，支持COMM_ENGINE_CPU（Host DPU代理线程）在Host侧调用，由HostCpuRoceChannel通过hns驱动扩展接口下发inline-reduce，需保证Host侧已加载驱动扩展库（libhrn5.so），否则返回HCCL_E_NOT_SUPPORT。

- 同一个`ThreadHandle`不支持多线程并发访问。
- 同一个`ChannelHandle`不支持多线程并发访问。

## 调用示例

```c
// 申请通信线程资源
CommEngine engine = CommEngine::COMM_ENGINE_AICPU_TS;
uint32_t threadNum = 1;
uint32_t notifyNumPerThread = 1;
ThreadHandle thread;
HcclComm comm;
HcclThreadAcquire(comm, engine, threadNum, notifyNumPerThread, &thread);

// 申请通信通道资源
uint32_t channelNum = 1;
HcclChannelDesc channelDesc;
HcclChannelDescInit(&channelDesc, channelNum);
ChannelHandle channel;
HcclChannelAcquire(comm, engine, &channelDesc, channelNum, &channel);

// 获取本端通信内存信息
void * localBuffer;
uint64_t localBufferSize;
HcclGetHcclBuffer(comm, &localBuffer, &localBufferSize);

// 获取对端通信内存信息
void * remoteBuffer;
uint64_t remoteBufferSize;
HcclChannelGetHcclBuffer(comm, channel, &remoteBuffer, &remoteBufferSize);

// 拷贝参数并Launch Kernel
// Device侧算法编排
uint64_t len = std::min(localBufferSize, remoteBufferSize);
uint64_t sizeOfFP32 = 4;
uint64_t count = len / sizeOfFP32;

// 将本端内存的内容写到对端内存上并通知对端
uint32_t rmtNotifyIdx = 0;
HcommWriteReduceWithNotifyOnThread(thread, channel, remoteBuffer, localBuffer, count, HCOMM_DATA_TYPE_FP32, HCOMM_REDUCE_SUM, rmtNotifyIdx);

// 数据面操作
// ...

// 等待对端通知本端
uint32_t lclNotifyIdx = 0;
uint32_t notifyTimeout = 0;
HcommChannelNotifyWaitOnThread(thread, channel, lclNotifyIdx, notifyTimeout);
```

内置Host通道路径（COMM_ENGINE_CPU）调用示例（接续上一示例，`comm`、`channelDesc`、`remoteBuffer`、`localBuffer`、`count` 沿用上方定义）：

```c
// 申请COMM_ENGINE_CPU的线程与通道资源
CommEngine engine = CommEngine::COMM_ENGINE_CPU;
ThreadHandle thread;
HcclThreadAcquire(comm, engine, 1, 1, &thread);
ChannelHandle channel;
HcclChannelAcquire(comm, engine, &channelDesc, 1, &channel);

// Host侧直接下发inline-reduce写（支持的dataType/reduceOp矩阵见“dataType说明”）
uint32_t rmtNotifyIdx = 0;
HcommWriteReduceWithNotifyOnThread(thread, channel, remoteBuffer, localBuffer, count, HCOMM_DATA_TYPE_FP32, HCOMM_REDUCE_SUM, rmtNotifyIdx);
```
