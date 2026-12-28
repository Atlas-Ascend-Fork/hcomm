# HcclOpExpansionMode

<!-- md-trans-meta sourceCommit=76e21389c199ade0cebd285c5eebfa718e5e70f0 translatedAt=2026-12-07T11:04:00.476Z pushedAt=2026-12-18T03:12:45.276Z nl=2 -->

## Description

Defines the expansion mode of a communication operator.

## Prototype

```c
typedef enum {
    HCCL_OP_EXPANSION_MODE_INVALID  = -1,  /* Invalid mode, uninitialized or reserved. */
    HCCL_OP_EXPANSION_MODE_AI_CPU   = 0,   /* Expanded on the AI CPU on the device side. */
    HCCL_OP_EXPANSION_MODE_AIV      = 1,   /* Expanded on the Vector Core (AIV) on the device side. */
    HCCL_OP_EXPANSION_MODE_HOST     = 2,   /* Expanded on the CPU on the host side. The device side automatically selects the scheduler based on the hardware model. */
    HCCL_OP_EXPANSION_MODE_HOST_TS  = 3,   /* Expanded on the CPU on the host side. The host delivers tasks to the Device Task Scheduler, and the device side performs scheduling and execution. */
    HCCL_OP_EXPANSION_MODE_CCU_MS   = 4,   /* Expanded on the CCU (collective communication acceleration unit) on the device side, using CcuBuffer to perform memory read/write. */
    HCCL_OP_EXPANSION_MODE_CCU_SCHED = 5,  /* Expanded on the CCU on the device side, using the scheduling mode (the CCU acts as a scheduler to schedule tasks to the UB engine). */
    HCCL_OP_EXPANSION_AIV_ONLY      = 6,   /* Expanded only on the Vector Core (AIV) on the device side, without performing mode switching based on changes in data size. */
    HCCL_OP_EXPANSION_MODE_CCU_MS_ONLY   = 7, /* Expanded only on the CCU on the device side, using CcuBuffer to perform memory read/write, without performing mode switching based on changes in data size or resource status. */
    HCCL_OP_EXPANSION_MODE_CCU_SCHED_ONLY = 8, /* Expanded only on the CCU on the device side, using the scheduling mode, without performing mode switching based on changes in data size or resource status. */
    HCCL_OP_EXPANSION_MODE_AIV_URMA = 9, /* Expanded on the Vector Core (AIV) on the device side, driving communication directly through URMA (unified remote memory access). Only supported on Ascend 950PR&950DT products. */
} HcclOpExpansionMode;

typedef HcclOpExpansionMode HcclConfigTypeOpExpansionMode;
```
