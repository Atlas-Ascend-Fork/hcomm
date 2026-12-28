# HcclHeterogMode

<!-- md-trans-meta sourceCommit=8e6429ce52315c2dee39acbce2ce8c5753423e85 translatedAt=2026-12-07T12:21:53.811Z pushedAt=2026-12-18T03:12:45.413Z nl=2 -->

## Description

Defines the heterogeneous networking mode.

## Prototype

```c
typedef enum {
    HCCL_HETEROG_MODE_INVALID = -1,    /* Invalid/uninitialized. */
    HCCL_HETEROG_MODE_HOMOGENEOUS = 0, /* Homogeneous networking: a single AI processor type. */
    HCCL_HETEROG_MODE_MIX_A2_A3,       /* Heterogeneous networking: a mix of Atlas A2 products and Atlas A3 products. This mode is not supported currently. */
} HcclHeterogMode;
```
