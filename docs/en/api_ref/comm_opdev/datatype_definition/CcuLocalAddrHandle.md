# CcuLocalAddrHandle

<!-- md-trans-meta sourceCommit=0f7cb130eea721405607033c7ce8c5b1d4b27fb7 translatedAt=2026-12-07T12:20:04.343Z pushedAt=2026-12-18T03:12:45.410Z nl=2 -->

## Description

Handle type of the CCU LocalAddr (local address), used to identify the local on-chip memory address resource created in the CCU kernel through the [LocalAddr](../data_plane_api/ccu/resource_allocation_operation/LocalAddr.md) resource. This handle is used as the local address parameter in CCU data plane APIs (such as **LocalCopy**, **LocalReduce**, **Read**, and **Write**).

## Prototype

```c
typedef uint64_t CcuLocalAddrHandle;
```
