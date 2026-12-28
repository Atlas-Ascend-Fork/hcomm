# HcclConfigGetInfo

<!-- md-trans-meta sourceCommit=2797ad213321a801b83aabf69151e011aeb281f3 translatedAt=2026-12-07T11:15:14.056Z pushedAt=2026-12-18T03:12:45.295Z nl=2 -->

## Supported Products

<!-- npu="950" id1 -->
- Ascend 950PR&950DT products: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- Atlas A3 products: Not supported
<!-- end id2 -->
<!-- npu="910b" id3 -->
- Atlas A2 products: Not supported
<!-- end id3 -->
<!-- npu="310p" id4 -->
- Atlas inference products: Not supported
<!-- end id4 -->
<!-- npu="910" id5 -->
- Atlas training products: Not supported
<!-- end id5 -->

## Description

Obtains the HCCL configuration information of a specified communicator.

Queries the corresponding configuration information based on the configuration item type and writes it into the buffer provided by the caller. Currently, it supports querying the expansion mode of communication operators, the communication algorithm configuration string, the number of UB multi-channels, the deterministic computing level, and the UDI and AI CPU order-preserving task delivery switch.

## Function Prototype

```c
HcclResult HcclConfigGetInfo(HcclComm comm, HcclConfigType cfgType, uint32_t infoLen, void *info);
```

## Parameters

| Parameter | Input/Output | Description |
| --- | --- | --- |
| comm | Input | Communicator handle.<br>For the definition of the HcclComm type, see [HcclComm](./data_type_definition/HcclComm.md). |
| cfgType | Input | Type of the configuration item to query. For the definition of HcclConfigType, see [HcclConfigType](./data_type_definition/HcclConfigType.md). |
| infoLen | Input | Size (in bytes) of the target configuration type. When querying **HCCL_CONFIG_TYPE_OP_EXPANSION_MODE**, it must be equal to the actual size of the configuration type to be queried; when querying **HCCL_CONFIG_TYPE_HCCL_ALGO**, it must be no less than **HCCL_COMM_ALGO_MAX_LENGTH**; when querying **HCCL_CONFIG_TYPE_UB_MULTI_CHANNEL_NUM**, **HCCL_CONFIG_TYPE_DETERMINISTIC**, or **HCCL_CONFIG_TYPE_AICPU_ORDER_LAUNCH_ENABLE**, it must be equal to sizeof(uint32_t); when querying **HCCL_CONFIG_TYPE_UDI**, it must be no less than **UDI_MAX_LENGTH** bytes (this configuration item currently supports query only on Atlas training products). |
| info | Output | Output buffer for the configuration information, which must be aligned to the target configuration type and writable. |

## Return Value

[HcclResult](./data_type_definition/HcclResult.md): The API returns **HCCL_SUCCESS** on success, and other values on failure.

## Constraints

- **comm** must be a valid communicator handle (obtained through the communicator creation API and kept valid during the call). Do not pass a null pointer, wild pointer, or destroyed handle.
- When querying **HCCL_CONFIG_TYPE_DETERMINISTIC**, returns the valid configuration of the specified communicator: 0 or 1 indicates normal deterministic computing, and 2 indicates strict deterministic computing, that is, the order-preserving function.
- When querying **HCCL_CONFIG_TYPE_AICPU_ORDER_LAUNCH_ENABLE**, returns the AI CPU order-preserving task delivery switch (1 = enabled, 0 = disabled), which is obtained from the process-level environment variable **HCCL_AICPU_ORDER_LAUNCH_ENABLE**. The value range is 1 or 0, and the default value is **1** (enabled). This environment variable is parsed during communicator initialization, and an invalid configuration causes communicator initialization to fail.

## Example

```c
HcclConfigTypeOpExpansionMode mode;
uint32_t size = sizeof(HcclConfigTypeOpExpansionMode); // Must be equal to the target type size.
HcclResult ret = HcclConfigGetInfo(comm, HCCL_CONFIG_TYPE_OP_EXPANSION_MODE, size, &mode);

// Query the communication algorithm string.
char algoInfo[HCCL_COMM_ALGO_MAX_LENGTH];
uint32_t algoSize = HCCL_COMM_ALGO_MAX_LENGTH; // Must be no less than HCCL_COMM_ALGO_MAX_LENGTH.
ret = HcclConfigGetInfo(comm, HCCL_CONFIG_TYPE_HCCL_ALGO, algoSize, algoInfo);

// Query the number of UB multi-channels.
uint32_t multiChannelNum = 0;
uint32_t numSize = sizeof(uint32_t); // Must be equal to the target type size.
ret = HcclConfigGetInfo(comm, HCCL_CONFIG_TYPE_UB_MULTI_CHANNEL_NUM, numSize, &multiChannelNum);

// Query the deterministic computing level.
uint32_t deterministic = 0;
uint32_t deterministicSize = sizeof(uint32_t); // Must be equal to the size of the target type.
ret = HcclConfigGetInfo(comm, HCCL_CONFIG_TYPE_DETERMINISTIC, deterministicSize, &deterministic);

// Query UDI.
char udiInfo[UDI_MAX_LENGTH];
uint32_t udiSize = UDI_MAX_LENGTH; // Must be no less than UDI_MAX_LENGTH.
ret = HcclConfigGetInfo(comm, HCCL_CONFIG_TYPE_UDI, udiSize, udiInfo);

// Query the AI CPU order-preserving task delivery switch.
uint32_t aicpuOrderLaunchEnable = 0;
uint32_t enableSize = sizeof(uint32_t); // Must be equal to the size of the target type.
ret = HcclConfigGetInfo(comm, HCCL_CONFIG_TYPE_AICPU_ORDER_LAUNCH_ENABLE, enableSize, &aicpuOrderLaunchEnable);
```
