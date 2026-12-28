# HcclKernelFuncInfo

<!-- md-trans-meta sourceCommit=8e6429ce52315c2dee39acbce2ce8c5753423e85 translatedAt=2026-12-07T11:03:11.907Z pushedAt=2026-12-18T03:12:45.273Z nl=2 -->

## Description

Describes AI CPU kernel function information, including the dynamic library name, kernel function name, parameter address, and parameter size. This structure is used to specify the kernel function to be launched and its parameters.

## Prototype

```c
typedef struct {
    char kernelSoName[HCCL_KERNEL_SO_NAME_MAX_LEN];
    char kernelFuncName[HCCL_KERNEL_FUNC_NAME_MAX_LEN];
    void *args;
    uint32_t argSize;
} HcclKernelFuncInfo;
```

## Parameters

- **kernelSoName**: dynamic library name, used to specify the file name of the dynamic library that contains the kernel function. The maximum length is 256 bytes (**HCCL_KERNEL_SO_NAME_MAX_LEN**).
- **kernelFuncName**: kernel function name, used to specify the name of the kernel function to be called in the dynamic library. The maximum length is 256 bytes (**HCCL_KERNEL_FUNC_NAME_MAX_LEN**).
- **args**: kernel function parameter address, a pointer to the parameter data. When **argSize** is greater than **0**, this parameter cannot be a null pointer.
- **argSize**: size of the kernel function parameter, in bytes.

## Related Constants

```c
const uint32_t HCCL_KERNEL_SO_NAME_MAX_LEN = 256;    // Maximum length of the dynamic library name.
const uint32_t HCCL_KERNEL_FUNC_NAME_MAX_LEN = 256;  // Maximum length of the function name.
```
