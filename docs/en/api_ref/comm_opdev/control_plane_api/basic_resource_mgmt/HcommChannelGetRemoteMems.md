# HcommChannelGetRemoteMems

<!-- md-trans-meta sourceCommit=df2fc127c1958b5d82989159b3b2fdb7bacd35d5 translatedAt=2026-12-07T11:22:41.769Z pushedAt=2026-12-18T03:12:45.310Z nl=2 -->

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
<!-- npu="910" id4 -->
- Atlas training products: Not supported
<!-- end id4 -->
<!-- npu="310p" id5 -->
- Atlas inference products: Not supported
<!-- end id5 -->

## Function Description

Obtains the remote memory information exchanged in the communication channel.

Before calling this API, call [HcommChannelCreate](HcommChannelCreate.md) to create a communication channel, and repeatedly call [HcommChannelGetStatus](HcommChannelGetStatus.md) until the channel enters the ready state.

## Prototype

```c
HcommResult HcommChannelGetRemoteMems(ChannelHandle channelHandle, uint32_t* memNum, CommMem** remoteMem, char*** memInfos);
```

## Parameters

| Parameter | Input/Output | Description |
| --- | --- | --- |
| channelHandle | Input | Channel handle.<br>For details about the **ChannelHandle** type, see [ChannelHandle](../../datatype_definition/ChannelHandle.md). |
| memNum | Output | Number of remote memories. |
| remoteMem | Output | Remote memory array. The addresses and lengths in the array come from the remote memory information exchanged during link establishment.<br>For details about the **CommMem** type, see [CommMem](../../datatype_definition/CommMem.md). |
| memInfos | Output | Array of remote memory tag strings. |

## Return Value

[HcommResult](../../datatype_definition/HcommResult.md): The API returns **0** on success and other values on failure.

## Constraints

- **remoteMem** and **memInfos** point to the internal buffer of the channel. The caller must not release or modify them.

## Example

```c
EndpointHandle endpointHandle = nullptr;
// ... Code for creating the endpoint (omitted)

// Create multiple channels.
const uint32_t channelNum = 1;
HcommChannelDesc channelDescs[channelNum] = {0};
ChannelHandle channels[channelNum] = {0};

// ... Fill in channelDescs (omitted)

CommEngine engine = COMM_ENGINE_AIV;
HcommResult ret = HcommChannelCreate(endpointHandle, engine,
                                     channelDescs, channelNum, channels);
if (ret != 0) {
    printf("Failed to create channels, ret = %d\n", ret);
    HcommEndpointDestroy(endpointHandle);
    return ret;
}

// ... Wait for the channels to become ready (omitted)

uint32_t memNum = 0;
CommMem* remoteMem = NULL;
char** memInfos = NULL;

ret = HcommChannelGetRemoteMems(channels[0], &memNum, &remoteMem, &memInfos);
if (ret != 0) {
    return ret;
}
```
