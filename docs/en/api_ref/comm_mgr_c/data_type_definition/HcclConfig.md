# HcclConfig

<!-- md-trans-meta sourceCommit=51516cfe5907ec49c2024f975145ceff7ebfcccb translatedAt=2026-12-07T11:02:21.198Z pushedAt=2026-12-18T03:12:45.272Z nl=2 -->

## Description

Defines the configuration related to collective communication.

## Prototype

```c
typedef enum {
    HCCL_DETERMINISTIC = 0, /* 0: non-deterministic, 1: deterministic, 2: strict(order-preserving) */
    HCCL_CONFIG_RESERVED
} HcclConfig;
```

## Parameters

- **HCCL_DETERMINISTIC**: Whether to enable deterministic computation.

  - **0**: Disables deterministic computation. For Ascend 950PR&950DT products, reduction communication operators still use deterministic computation.
  - **1**: Enables deterministic computation.
  - **2**: Enables the order-preserving function, supported on Ascend 950PR&950DT products, Atlas A3 products, and Atlas A2 products. For the operators supported by each product and usage constraints, see [HCCL_DETERMINISTIC](https://gitcode.com/cann/hccl/blob/9.3.0/docs/en/user_guide/hccl_env/HCCL_DETERMINISTIC.md).

- **HCCL_CONFIG_RESERVED**: Reserved parameter.
