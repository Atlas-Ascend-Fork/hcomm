# HcommMemImport

## 产品支持情况

<!-- npu="960" id9 -->
- Ascend 960DT系列产品：支持
<!-- end id9 -->
<!-- npu="950" id1 -->
- Ascend 950PR&950DT系列产品：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- Atlas A3系列产品：支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- Atlas A2系列产品：支持
<!-- end id3 -->
<!-- npu="910" id4 -->
- Atlas训练系列产品：不支持
<!-- end id4 -->
<!-- npu="310p" id5 -->
- Atlas推理系列产品：不支持
<!-- end id5 -->

## 功能说明

本端通过导入对端导出的内存描述，获取相应的内存描述信息。

若同一`memDesc`被同一Endpoint多次导入，调用`HcommMemImport`仅复用已导入的内存并返回0。调用方需按导入次数调用`HcommMemUnimport`，当最后一处引用释放时，才会真正关闭该内存的导入。

## 函数原型

```c
HcommResult HcommMemImport(EndpointHandle endpointHandle, const void *memDesc, uint32_t descLen, CommMem *outMem)
```

## 参数说明

| 参数名 | 输入/输出 | 描述 |
| --- | --- | --- |
| endpointHandle | 输入 | Endpoint句柄。<br>EndpointHandle类型的定义请参见[EndpointHandle](../../datatype_definition/EndpointHandle.md)。 |
| memDesc | 输入 | 描述信息指针。 |
| descLen | 输入 | 描述信息长度。 |
| outMem | 输出 | 内存段元数据描述符。<br>CommMem类型的定义请参见[CommMem](../../datatype_definition/CommMem.md)。 |

## 返回值

HcommResult：接口成功返回0，其他失败。

## 约束说明

- NIC插件类型的Endpoint默认不支持本接口：调用时日志中打印not supported告警。

- Endpoint对本接口的支持情况与其位置、protocol及芯片型号有关，具体如下。

   <!-- npu="960" id10 -->
   - 针对Ascend 960DT系列产品：
     - 当Endpoint位于HOST侧时，支持通信协议为RoCE、UB_CTP的Endpoint。
     - 当Endpoint位于DEVICE侧时，支持通信协议为UB_CTP、UBoE、UB_RTP的Endpoint。
     - 通信协议为UB_MEM、PCIe的Endpoint（仅DEVICE侧可创建）不支持本接口：调用时返回HCOMM_E_PTR（不支持远端内存导入）。
   <!-- end id10 -->

   <!-- npu="950" id6 -->
   - 针对Ascend 950PR&950DT系列产品：
     - 当Endpoint位于HOST侧时，支持通信协议为RoCE、UB_CTP的Endpoint。
     - 当Endpoint位于DEVICE侧时，支持通信协议为UB_CTP、UBoE、UB_RTP的Endpoint。
     - 通信协议为UB_MEM、PCIe的Endpoint（仅DEVICE侧可创建）不支持本接口：调用时返回HCOMM_E_PTR（不支持远端内存导入）。
   <!-- end id6 -->

   <!-- npu="A3" id7 -->
   - 针对Atlas A3系列产品：仅支持Endpoint位于DEVICE侧，支持通信协议为RoCE、HCCS的Endpoint。
   <!-- end id7 -->

   <!-- npu="910b" id8 -->
   - 针对Atlas A2系列产品：仅支持Endpoint位于DEVICE侧，支持通信协议为RoCE、HCCS的Endpoint。
   <!-- end id8 -->

## 调用示例

```c
// export端操作
const EndpointDesc endpointDesc = {
    .protocol = COMM_PROTOCOL_ROCE,
    .commAddr = {
        .type = COMM_ADDR_TYPE_IP_V4,
        .addr = {{192, 168, 1, 100}}
    },
    .loc = {
        .locType = ENDPOINT_LOC_TYPE_DEVICE,
        .device = {
            .devPhyId = 0,
            .superDevId = 0,
            .serverIdx = 0,
            .superPodIdx = 0
        }
    },
    .raws = {0}
};
EndpointHandle endpointHandle = nullptr;
HcommResult result = HcommEndpointCreate(&endpointDesc, &endpointHandle);
const char *memTag = "HcclBuffer";
CommMem mem = {
    .type = COMM_MEM_TYPE_DEVICE,
    .addr = reinterpret_cast<void*>(0x1111),
    .size = 100
};
HcommMemHandle memHandle;
result = HcommMemReg(endpointHandle, memTag, &mem, &memHandle);

uint32_t memDescLen = 0;
void* memDesc = nullptr;
result = HcommMemExport(endpointHandle, memHandle, &memDesc, &memDescLen);

// import端操作
CommMem outMem;
result = HcommMemImport(endpointHandle, memDesc, memDescLen, &outMem);
```
