# HcclConfigType

<!-- md-trans-meta sourceCommit=2797ad213321a801b83aabf69151e011aeb281f3 translatedAt=2026-12-07T11:02:35.769Z pushedAt=2026-12-18T03:12:45.272Z nl=2 -->

## Description

Configures the operator expansion mode, communication algorithm configuration string, UB multi-channel quantity, deterministic computation level, UDI (user-defined identifier), and AI CPU order-preserving task dispatch switch.

## Prototype

```c
typedef enum {
    HCCL_CONFIG_TYPE_INVALID                    = -1,   /* Invalid configuration item type. */
    HCCL_CONFIG_TYPE_OP_EXPANSION_MODE          = 0,    /* Operator expansion mode. The corresponding type is hcclOpExpansionMode. */
    HCCL_CONFIG_TYPE_HCCL_ALGO                  = 1,    /* Communication algorithm configuration string. The corresponding type is a char array of length HCCL_COMM_ALGO_MAX_LENGTH. Newly added enum fields are backward compatible and do not affect code of earlier versions. */
    HCCL_CONFIG_TYPE_UB_MULTI_CHANNEL_NUM       = 2,    /* Number of UB multi-channels. The corresponding type is uint32_t. */
    HCCL_CONFIG_TYPE_DETERMINISTIC              = 3,    /* Deterministic computation level. The corresponding type is uint32_t. */
    HCCL_CONFIG_TYPE_UDI                        = 4,    /* User-defined identifier (UDI). The corresponding type is a char array of length UDI_MAX_LENGTH. Currently, only Atlas training products support querying. */
    HCCL_CONFIG_TYPE_AICPU_ORDER_LAUNCH_ENABLE  = 5,    /* AI CPU order-preserving task dispatch switch, obtained from the environment variable HCCL_AICPU_ORDER_LAUNCH_ENABLE. The corresponding type is uint32_t (1 = enabled, 0 = disabled). Enabled by default. */
} HcclConfigType;
```
