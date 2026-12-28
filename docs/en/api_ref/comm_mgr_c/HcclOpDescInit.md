# HcclOpDescInit

<!-- md-trans-meta sourceCommit=32491d169c8e400d6ed13d171cd0985bfd0963d9 translatedAt=2026-12-07T11:20:13.490Z pushedAt=2026-12-18T03:12:45.303Z nl=2 -->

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

Initializes the **HcclOpDesc** structure, which describes the operator information when the AI CPU runs the kernel function. Setting and using this structure are part of the internal implementation of the HCCL built-in communication operators (Send and Recv), and users do not need to call it.

This API first fills the entire structure with 0xFF and then sets the ABI header information (including the version number, magic number, and structure size) to put the structure into a usable initial state. After HCCL internally calls this API, it sets fields such as **opDescType**, **opName**, and union members (for example, p2p) as required by the actual communication task, and then passes the structure to [HcclAicpuKernelLaunch](./HcclAicpuKernelLaunch.md) to deliver the task.

## Function Prototype

```c
static inline HcclResult HcclOpDescInit(HcclOpDesc *opDesc)
```

## Parameters

| Parameter | Input/Output | Description |
| --- | --- | --- |
| opDesc | Output | Operator description parameter to be initialized.<br>For the definition of the HcclOpDesc type, see [HcclOpDesc](./data_type_definition/HcclOpDesc.md). |

## Return Value

[HcclResult](./data_type_definition/HcclResult.md): The API returns **HCCL_SUCCESS** on success, and **HCCL_E_PTR** when a null pointer is passed in.

## Constraints

- This API only initializes the ABI header information. The remaining fields of the structure are filled with 0xFF. After initialization, callers need to set the service fields (such as **opDescType**, **p2p.buffer**, and **p2p.cmdType**) as required.
- The pointer passed in must point to an **HcclOpDesc** object with allocated memory and cannot be a null pointer.

## Example

The following example shows the internal implementation of the HCCL built-in Send operator. Users do not need to construct and deliver it.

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

// Initialize the operator description parameters and deliver the built-in Send operator.
HcclOpDesc opInfo;
HcclOpDescInit(&opInfo);
opInfo.opDescType = 1;  // Represents the Send or Recv operator.
opInfo.p2p.buffer = sendBuffer;
opInfo.p2p.cmdType = HCCL_CMD_SEND;
opInfo.p2p.dataType = HCCL_DATA_TYPE_FP32;
opInfo.p2p.count = dataSize;
opInfo.p2p.remoteRank = destRank;
opInfo.p2p.unfoldStream = userStream;

// Initialize the kernel function information (the dynamic library name and kernel function name are all fixed implementations of the HCCL built-in Send operator, not user-defined).
HcclKernelFuncInfo funcInfo;
strncpy_s(funcInfo.kernelSoName, HCCL_KERNEL_SO_NAME_MAX_LEN, "libhccl_aicpu_kernel.so", strlen("libhccl_aicpu_kernel.so") + 1);
strncpy_s(funcInfo.kernelFuncName, HCCL_KERNEL_FUNC_NAME_MAX_LEN, "HcclLaunchP2pAicpuKernel", strlen("HcclLaunchP2pAicpuKernel") + 1);
funcInfo.args = kernelArgs;  // Send operator task context, constructed internally by HCCL.
funcInfo.argSize = argsSize;

// Initialize the kernel function configuration.
HcclKernelLaunchCfg kernelLaunchCfg;
HcclKernelLaunchCfgInit(&kernelLaunchCfg);
kernelLaunchCfg.timeOut = 60;

// Run the AI CPU kernel function.
ret = HcclAicpuKernelLaunch(comm, &opInfo, &funcInfo, aicpuThreadHandle, userStream, &kernelLaunchCfg);
if (ret != HCCL_SUCCESS) {
    // Handle the error.
}
```
