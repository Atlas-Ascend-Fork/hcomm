# HcclOpDescInit

## 产品支持情况

<!-- npu="960" id1 -->
- Ascend 960DT系列产品：支持
<!-- end id1 -->
<!-- npu="950" id2 -->
- Ascend 950PR&950DT系列产品：支持
<!-- end id2 -->
<!-- npu="A3" id3 -->
- Atlas A3系列产品：不支持
<!-- end id3 -->
<!-- npu="910b" id4 -->
- Atlas A2系列产品：不支持
<!-- end id4 -->
<!-- npu="310p" id5 -->
- Atlas推理系列产品：不支持
<!-- end id5 -->
<!-- npu="910" id6 -->
- Atlas训练系列产品：不支持
<!-- end id6 -->

## 功能说明

初始化HcclOpDesc结构体，用于描述AI CPU运行核函数时的算子信息。该结构体的设置与使用均为HCCL内置通信算子（Send和Recv）的内部实现流程，用户无需自行调用。

该接口会先用0xFF填充整个结构体，再设置ABI头部信息（包含版本号、魔数、结构体大小），使结构体处于可用初始状态。HCCL内部调用该接口后，会根据实际通信任务按需设置opDescType、opName及联合体成员（如p2p）等字段，再传入[HcclAicpuKernelLaunch](./HcclAicpuKernelLaunch.md)接口下发任务。

## 函数原型

```c
static inline HcclResult HcclOpDescInit(HcclOpDesc *opDesc)
```

## 参数说明

| 参数名 | 输入/输出 | 描述 |
| --- | --- | --- |
| opDesc | 输出 | 需要初始化的算子描述参数。<br>HcclOpDesc类型的定义可参见数据类型[HcclOpDesc](./data_type_definition/HcclOpDesc.md)。 |

## 返回值

[HcclResult](./data_type_definition/HcclResult.md)：接口成功返回HCCL_SUCCESS；传入空指针时返回HCCL_E_PTR。

## 约束说明

- 该接口设置ABI头部信息，并将opDescType初始化为HCCL_OP_DESC_TYPE_INVALID；其余字段被填充为0xFF，调用者需在初始化后按需设置业务字段（如opDescType、p2p.buffer、p2p.cmdType等）。
- 传入的指针必须指向已分配内存的HcclOpDesc对象，不能为空指针。

## 调用示例

以下示例为HCCL内置Send算子的内部实现示意，用户无需自行构造并下发。

```c
HcclComm comm;
CommEngine engine = COMM_ENGINE_AICPU_TS;
aclrtStream userStream;
aclrtCreateStream(&userStream);
ThreadHandle aicpuThreadHandle;
HcclResult ret = HcclThreadAcquire(comm, engine, 1, 1, &aicpuThreadHandle);
if (ret != HCCL_SUCCESS) {
    // 处理错误
}

// 初始化算子描述参数，下发内置Send算子
HcclOpDesc opInfo;
HcclOpDescInit(&opInfo);
opInfo.opDescType = HCCL_OP_DESC_TYPE_P2P;  // 代表Send或Recv算子
opInfo.p2p.buffer = sendBuffer;
opInfo.p2p.cmdType = HCCL_CMD_SEND;
opInfo.p2p.dataType = HCCL_DATA_TYPE_FP32;
opInfo.p2p.count = dataSize;
opInfo.p2p.remoteRank = destRank;
opInfo.p2p.unfoldStream = userStream;

// 初始化核函数信息（动态库名与核函数名均为HCCL内置Send算子的固定实现，非用户自定义）
HcclKernelFuncInfo funcInfo;
strncpy_s(funcInfo.kernelSoName, HCCL_KERNEL_SO_NAME_MAX_LEN, "libhccl_aicpu_kernel.so", strlen("libhccl_aicpu_kernel.so") + 1);
strncpy_s(funcInfo.kernelFuncName, HCCL_KERNEL_FUNC_NAME_MAX_LEN, "HcclLaunchP2pAicpuKernel", strlen("HcclLaunchP2pAicpuKernel") + 1);
funcInfo.args = kernelArgs;  // Send算子任务上下文，由HCCL内部构造
funcInfo.argSize = argsSize;

// 初始化核函数配置
HcclKernelLaunchCfg kernelLaunchCfg;
HcclKernelLaunchCfgInit(&kernelLaunchCfg);
kernelLaunchCfg.timeOut = 60;

// 运行AI CPU核函数
ret = HcclAicpuKernelLaunch(comm, &opInfo, &funcInfo, aicpuThreadHandle, userStream, &kernelLaunchCfg);
if (ret != HCCL_SUCCESS) {
    // 处理错误
}
```
