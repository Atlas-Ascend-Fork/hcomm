# HcclKernelLaunchCfg

<!-- md-trans-meta sourceCommit=8e6429ce52315c2dee39acbce2ce8c5753423e85 translatedAt=2026-12-07T11:03:18.120Z pushedAt=2026-12-18T03:12:45.274Z nl=2 -->

## Description

Describes the configuration information for running a kernel function on AI CPU, including configuration parameters such as the timeout period.

## Prototype

```c
typedef struct {
    CommAbiHeader header;
    uint64_t timeOut;
    uint8_t reserved[104];
} HcclKernelLaunchCfg;
```

## Parameters

- **header**: ABI header, which contains information such as the version. For the type definition, see [CommAbiHeader](../../comm_opdev/datatype_definition/CommAbiHeader.md).
- **timeOut**: timeout period for the task scheduler to wait for task execution, in seconds.
- **reserved**: reserved field, 104 bytes in length, for future extension.
