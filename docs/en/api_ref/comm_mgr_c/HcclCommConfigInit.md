# HcclCommConfigInit

<!-- md-trans-meta sourceCommit=d7b71072680826d9bb8caaefd4dfc0ccf98e994a translatedAt=2026-12-07T11:06:37.094Z pushedAt=2026-12-18T03:12:45.280Z nl=2 -->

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

## Function Description

Initializes the communicator configuration.

The current configuration version is V13. `hcclUseNetLayer` defaults to an empty string (not configured). For the layer selection rule, see [HcclCommConfig](./data_type_definition/HcclCommConfig.md).

## Prototype

```c
static inline void HcclCommConfigInit(HcclCommConfig *config)
```

## Parameters

| Parameter | Input/Output | Description |
| --- | --- | --- |
| config | Output | Communicator configuration to be initialized.<br>For the definition of the HcclCommConfig type, see [HcclCommConfig](./data_type_definition/HcclCommConfig.md). |

## Return Value

None

## Constraints

None

## Example

```c
uint32_t rankSize = 8;
uint32_t deviceId = 0;
// Generate the rank identifier information of the root node.
HcclRootInfo rootInfo;
HcclGetRootInfo(&rootInfo);

// Create and initialize the communicator configuration item.
HcclCommConfig config;
HcclCommConfigInit(&config);
// Modify the communicator configuration as needed.
config.hcclBufferSize = 1024;  // Size of the shared data buffer, in MB. The value must be greater than or equal to 1. The default value is 200.
config.hcclDeterministic = 1;  // Enable deterministic computation for reduction-type communication operators.
strncpy(config.hcclCommName, "comm_1", COMM_NAME_MAX_LENGTH - 1);
config.hcclCommName[COMM_NAME_MAX_LENGTH - 1] = '\0';
// Initialize the collective communicator.
HcclComm hcclComm;
HCCLCHECK(HcclCommInitRootInfoConfig(rankSize, &rootInfo, deviceId, &config, &hcclComm));

// Destroy the communicator.
HcclCommDestroy(hcclComm);
```
