# HcclGetConfig

<!-- md-trans-meta sourceCommit=35a03f7817dc31d476f7e1ac1125be78a1c4d189 translatedAt=2026-12-07T11:15:59.624Z pushedAt=2026-12-18T03:12:45.296Z nl=2 -->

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

Obtains the configuration related to collective communication.

## Function Prototype

```c
HcclResult HcclGetConfig(HcclConfig config, HcclConfigValue *configValue)
```

## Parameters

| Parameter | Input/Output | Description |
| --- | --- | --- |
| config | Input | Collective communication configuration parameter.<br>Type: [HcclConfig](./data_type_definition/HcclConfig.md). In the current version, only **HCCL_DETERMINISTIC** is supported. |
| configValue | Output | Value of the parameter configured in **config**.<br>For details, see [HcclConfigValue](./data_type_definition/HcclConfigValue.md). |

## Return Value

[HcclResult](./data_type_definition/HcclResult.md): The API returns **HCCL_SUCCESS** on success, and other values on failure.

## Constraints

This API returns the process-level deterministic configuration and is not used to query the effective configuration of a single communicator. To query the effective configuration of a specified communicator, call [HcclConfigGetInfo](HcclConfigGetInfo.md).

## Example

```c
// Query the deterministic computation switch.
HcclConfig config = HCCL_DETERMINISTIC;
union HcclConfigValue configValue;
HcclGetConfig(HCCL_DETERMINISTIC, &configValue);
```
