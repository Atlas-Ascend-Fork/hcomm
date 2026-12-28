# HcclAicpuKernelLaunch

<!-- md-trans-meta sourceCommit=32491d169c8e400d6ed13d171cd0985bfd0963d9 translatedAt=2026-12-07T11:05:24.327Z pushedAt=2026-12-18T03:12:45.278Z nl=2 -->

## Supported Products

<!-- npu="950" id1 -->
- Ascend 950PR&950DT products: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- Atlas A3 products: Not supported
<!-- end id2 -->
<!-- npu="910b" id3 -->
- Atlas A2 products: Not supported
<!-- end id3 -->
<!-- npu="310p" id4 -->
- Atlas inference products: Not supported
<!-- end id4 -->
<!-- npu="910" id5 -->
- Atlas training products: Not supported
<!-- end id5 -->

## Description

Runs a kernel function on the AI CPU. This API is used to deliver HCCL built-in communication operators to the AI CPU for execution, and supports both group communication scenarios and non-group communication scenarios.

In group communication scenarios (where **HcclGroupStart** is called), this API adds the task to the group task queue and waits for **HcclGroupEnd** to execute it collectively. In non-group communication scenarios, the kernel function is directly run on the AI CPU.

## Function Prototype

```c
HcclResult HcclAicpuKernelLaunch(HcclComm comm, const HcclOpDesc *opInfo, const HcclKernelFuncInfo *funcInfo, ThreadHandle aicpuThreadHandle, aclrtStream userStream, const HcclKernelLaunchCfg *kernelLaunchCfg);
```

## Parameters

| Parameter | Input/Output | Description |
| --- | --- | --- |
| comm | Input | Communicator where the collective communication operation resides.<br>For the definition of the HcclComm type, see [HcclComm](./data_type_definition/HcclComm.md). |
| opInfo | Input | Operator description parameters, including parameters related to the operator type and name.<br>For the definition of the HcclOpDesc type, see the data type [HcclOpDesc](./data_type_definition/HcclOpDesc.md). |
| funcInfo | Input | Kernel function information, including the dynamic library name, function name, parameters, and parameter size.<br>For the definition of the HcclKernelFuncInfo type, see the data type [HcclKernelFuncInfo](./data_type_definition/HcclKernelFuncInfo.md). |
| aicpuThreadHandle | Input | Handle of the AI CPU communication main thread.<br>For the definition of the ThreadHandle type, see [ThreadHandle](../comm_opdev/datatype_definition/ThreadHandle.md) |
| userStream | Input | Stream used by this rank. |
| kernelLaunchCfg | Input | Configuration for running the kernel function, including parameters such as the timeout period.<br>For the definition of the HcclKernelLaunchCfg type, see the data type [HcclKernelLaunchCfg](./data_type_definition/HcclKernelLaunchCfg.md). |

## Return Value

[HcclResult](./data_type_definition/HcclResult.md): The API returns **HCCL_SUCCESS** on success, and other values on failure.

## Constraints

- This API is intended only for the built-in Send and Recv operators of HCCL.
- **comm** must be a valid communicator handle (obtained through the communicator creation API and kept valid during the call). Do not pass a null pointer, wild pointer, or destroyed handle.

## Example

```c
HcclComm comm;
CommEngine engine = COMM_ENGINE_AICPU_TS;
aclrtStream userStream;
aclrtCreateStream(&userStream);
ThreadHandle aicpuThreadHandle;
HcclResult ret = HcclThreadAcquire(comm, engine, 1, 1, &aicpuThreadHandle);
if (ret != HCCL_SUCCESS) {
    // Handle the error.
}

// Initialize the operator description parameter and deliver the built-in Send operator.
HcclOpDesc opInfo;
HcclOpDescInit(&opInfo);
opInfo.opDescType = 1;  // Represents the Send or Recv operator.
opInfo.p2p.buffer = sendBuffer;
opInfo.p2p.cmdType = HCCL_CMD_SEND;
opInfo.p2p.dataType = HCCL_DATA_TYPE_FP32;
opInfo.p2p.count = dataSize;
opInfo.p2p.remoteRank = destRank;
opInfo.p2p.unfoldStream = userStream;

// Initialize the kernel function information. (The dynamic library name and kernel function name are both fixed implementations of the HCCL built-in Send operator, not user-defined.)
HcclKernelFuncInfo funcInfo;
strncpy_s(funcInfo.kernelSoName, HCCL_KERNEL_SO_NAME_MAX_LEN, "libhccl_aicpu_kernel.so", strlen("libhccl_aicpu_kernel.so") + 1);
strncpy_s(funcInfo.kernelFuncName, HCCL_KERNEL_FUNC_NAME_MAX_LEN, "HcclLaunchP2pAicpuKernel", strlen("HcclLaunchP2pAicpuKernel") + 1);
funcInfo.args = kernelArgs;  // Task context of the Send operator, constructed internally by HCCL.
funcInfo.argSize = argsSize;

// Initialize the kernel function configuration.
HcclKernelLaunchCfg kernelLaunchCfg;
HcclKernelLaunchCfgInit(&kernelLaunchCfg);
kernelLaunchCfg.timeOut = 60;  // Timeout duration, in seconds.

// Run the AI CPU kernel function.
ret = HcclAicpuKernelLaunch(comm, &opInfo, &funcInfo, aicpuThreadHandle, userStream, &kernelLaunchCfg);
if (ret != HCCL_SUCCESS) {
    // Handle the error.
}
```
