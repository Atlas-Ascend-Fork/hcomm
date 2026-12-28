# CcuBufferHandle

<!-- md-trans-meta sourceCommit=0f7cb130eea721405607033c7ce8c5b1d4b27fb7 translatedAt=2026-12-07T12:19:31.735Z pushedAt=2026-12-18T03:12:45.409Z nl=2 -->

## Description

Handle type of CcuBuffer, used to identify the CcuBuffer created through [CcuBuffer](../data_plane_api/ccu/resource_allocation_operation/CcuBuffer.md) within the CCU kernel. CcuBuffer is an on-chip high-speed scratchpad area in the CCU die, used to transfer data between on-chip memory and the remote end.

## Prototype

```c
typedef uint64_t CcuBufferHandle;
```
