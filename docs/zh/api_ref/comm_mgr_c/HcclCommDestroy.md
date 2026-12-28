# HcclCommDestroy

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
- Atlas推理系列产品：支持
<!-- end id5 -->
<!-- npu="910" id6 -->
- Atlas训练系列产品：支持
<!-- end id6 -->

## 功能说明

销毁指定的HCCL通信域。

## 函数原型

```c
HcclResult HcclCommDestroy(HcclComm comm)
```

## 参数说明

| 参数名 | 输入/输出 | 描述 |
| --- | --- | --- |
| comm | 输入 | 指向需要销毁的通信域的指针。<br>HcclComm类型的定义可参见[HcclComm](./data_type_definition/HcclComm.md)。 |

## 返回值

[HcclResult](./data_type_definition/HcclResult.md)：接口成功返回HCCL_SUCCESS，其他失败。

## 约束说明

<!-- npu="960,950" id7 -->
- 以下产品暂不支持跨线程调用本接口：
  <!-- npu="960" id8 -->
  - Ascend 960DT系列产品
  <!-- end id8 -->
  <!-- npu="950" id9 -->
  - Ascend 950PR&950DT系列产品
  <!-- end id9 -->
<!-- end id7 -->
- 在其他产品中，此接口支持跨线程调用：
  - 当通信域状态处于建链卡住或者未被占用状态时，支持跨线程调用此接口销毁通信域，并返回HCCL_SUCCESS。

    通信域销毁成功后，正在处于建链卡住状态的通信算子无需等待超时时间会直接报错退出，并打印ERROR级别日志，日志关键字为“Terminating operation due to external request”。

  - 当通信域处于通信算子展开过程中，跨线程调用此接口时会返回HCCL_E_AGAIN错误，并打印WARNING级别日志，日志关键字为“\[HcclCommDestroy\] comm is in use, please try again later”。

- 在UB Memory场景，建议先调用[HcclCommSymWinDeregister](HcclCommSymWinDeregister.md)解注册对称内存窗口，再调用本接口销毁通信域。
  如果仍有未解注册的UB Memory窗口，本接口会在销毁通信域时兜底释放其本地资源。A3和URMA场景同样不要求先解注册对称内存窗口：销毁通信域时，内部资源管理会遍历所有已注册的对称内存窗口，自动执行解注册并释放对应资源（对称虚拟地址、设备侧窗口副本等），无需用户调用解注册接口，销毁也不会因存在未解注册窗口而失败。

- 通信域销毁不得与任何查询类接口（HcclGetRankId、HcclGetRankSize、HcclRankGraphGet系列、HcclGetHcclBuffer系列、HcclChannelGet系列、HcclGetHeterogMode、HcclCommQuery系列、HcclThreadResGetInfo、HcclEngineCtxGet等）在同一通信域上并发；销毁前须确保所有使用该通信域的线程已结束对该通信域的所有调用。
- 多线程场景下，需要确保HCCL接口的调用时序，调用此接口销毁通信域后不再支持调用其他集合通信相关接口。
- 传入的comm必须为未被销毁的有效通信域句柄，禁止传入野指针或已销毁的通信域句柄。

## 调用示例

```c
// 设备资源初始化
aclInit(NULL);
uint32_t rankSize = 2;
int32_t devices[rankSize] = {0, 1};
HcclComm comms[rankSize];
// 指定集合通信操作使用的设备
for (uint32_t i = 0; i < rankSize; i++) {
    aclrtSetDevice(devices[i]);
}
// 初始化通信域
HcclCommInitAll(rankSize, devices, comms);
// 销毁通信域
for (uint32_t i = 0; i < rankSize; i++) {
    HcclCommDestroy(comms[i]);
}
// 设备资源去初始化
aclFinalize();
```
