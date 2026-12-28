# HcclSetConfig

<!-- md-trans-meta sourceCommit=35a03f7817dc31d476f7e1ac1125be78a1c4d189 translatedAt=2026-12-07T11:19:47.692Z pushedAt=2026-12-18T03:12:45.302Z nl=2 -->

## Supported Products

<!-- npu="950" id1 -->
- Ascend 950PR&950DT products: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- Atlas A3 products: Supported
<!-- end id2 -->
<!-- npu="910b" id3 -->
- Atlas A2 products: Supported
<!-- end id3 -->
<!-- npu="310p" id4 -->
- Atlas inference products: Supported
<!-- end id4 -->
<!-- npu="910" id5 -->
- Atlas training products: Supported
<!-- end id5 -->

## Description

Performs collective communication-related configuration. Currently, only whether deterministic computation is supported can be configured.

When deterministic computation is not enabled, the results of multiple executions may differ. This difference generally arises because asynchronous multi-thread execution exists in the operator implementation, which causes the order of floating-point accumulation to change. When deterministic computation is enabled, the operator produces the same output across multiple executions under the same hardware and input.

By default, deterministic computation or the order-preservation function does not need to be enabled. However, when the results of multiple model executions differ or during precision tuning, you can enable deterministic computation or the order-preservation function to assist in debugging and tuning. Note that after these functions are enabled, the operator execution time increases, leading to performance degradation.

## Function Prototype

```c
HcclResult HcclSetConfig(HcclConfig config, HcclConfigValue configValue)
```

## Parameters

| Parameter | Input/Output | Description |
| --- | --- | --- |
| config | Input | Parameters that can be configured in **config**.<br>Type: [HcclConfig](./data_type_definition/HcclConfig.md). In the current version, only **HCCL_DETERMINISTIC** can be configured. |
| configValue | Input | Value of the parameter configured in **config**.<br>See the [HcclConfigValue](./data_type_definition/HcclConfigValue.md) type. |

## Return Value

[HcclResult](./data_type_definition/HcclResult.md): The API returns **HCCL_SUCCESS** on success, and other values on failure.

## Constraints

- When **config** is **HCCL_DETERMINISTIC**, **configValue.value** only supports **0**, **1**, or **2**. If any other value is configured, **HCCL_E_PARA** is returned.
- If deterministic computing has been configured through the **HCCL_DETERMINISTIC** environment variable, calling this API does not override the environment variable configuration.
- This API configures process-level deterministic computing. When deterministic computing is explicitly configured for a communicator through **hcclDeterministic** in **HcclCommConfig**, the communicator configuration takes precedence during communicator creation.

## Example

```c
// Enable deterministic computation.
HcclConfig config = HCCL_DETERMINISTIC;
union HcclConfigValue configValue;
configValue.value = 1;
HcclSetConfig(config, configValue);
```
