# HcclKernelLaunchCfg

<!-- md-trans-meta sourceCommit=80101cd3106bc42b522595efad5c56429d70fbeb translatedAt=2026-09-28T06:38:20.483Z pushedAt=2026-09-28T08:25:39.647Z -->

## Description

Describes the configuration information for running a kernel function on AI CPU, including configuration parameters such as the timeout period.

## Prototype

```c
typedef struct {
    CommAbiHeader header;
    uint64_t timeOut;
    uint32_t execTimeOut;
    uint8_t reserved[100];
} HcclKernelLaunchCfg;
```

## Parameters

- **header**: ABI header, which contains information such as the version. For the type definition, see [CommAbiHeader](../../comm_opdev/datatype_definition/CommAbiHeader.md).
- **timeOut**: timeout for AICPU kernel launch/scheduling waits, in seconds. It corresponds to the **ACL_RT_LAUNCH_KERNEL_ATTR_TIMEOUT** attribute of `aclrtLaunchKernelWithConfig`.
- **execTimeOut**: user-configured base kernel execution timeout, in seconds. HCOMM derives the device-side software timeout and operator retry wait timeout from this value. **0** indicates that the device-side software timeout is disabled. After **HcclKernelLaunchCfgInit** is called, the default value is **0**. This field and **timeOut** apply to different timing stages and cannot replace each other.
- **reserved**: reserved field, 100 bytes in length, for future extension.

The structure occupies 128 bytes in total.
