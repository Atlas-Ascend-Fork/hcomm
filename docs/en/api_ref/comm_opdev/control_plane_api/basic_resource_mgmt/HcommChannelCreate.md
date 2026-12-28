# HcommChannelCreate

<!-- md-trans-meta sourceCommit=6f6a47596387afbe3c80d3ae475af2f04bde6ed9 translatedAt=2026-12-07T11:22:34.941Z pushedAt=2026-12-18T03:12:45.309Z nl=2 -->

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
<!-- npu="910" id4 -->
- Atlas training products: Not supported
<!-- end id4 -->
<!-- npu="310p" id5 -->
- Atlas inference products: Not supported
<!-- end id5 -->

## Function Description

Creates communication channels. This API is a resource management API. Based on the created network endpoints, it creates communication channels in batches according to the given channel description information, providing the data transmission infrastructure for point-to-point communication or collective communication.

After this API is executed, only the channel objects are created, and **link connections are not established immediately**. The caller needs to subsequently drive the link establishment state machine through the [HcommChannelGetStatus](HcommChannelGetStatus.md) API and perform communication operations after the entire batch of channels becomes ready.

## Prototype

```c
HcommResult HcommChannelCreate(EndpointHandle endpointHandle, CommEngine engine, HcommChannelDesc *channelDescs, uint32_t channelNum, ChannelHandle *channels);
```

## Parameters

| Parameter | Input/Output | Description |
| --- | --- | --- |
| endpointHandle | Input | Handle of the network device endpoint, which identifies a created local network device endpoint.<br>For the definition of the EndpointHandle type, see [EndpointHandle](../../datatype_definition/EndpointHandle.md). This handle must be successfully created through [HcommEndpointCreate](HcommEndpointCreate.md) and must not be destroyed. |
| engine | Input | Communication engine type, which specifies the execution location of the channel.<br>For the definition of the CommEngine type, see [CommEngine](../../datatype_definition/CommEngine.md).<br>Note: It must be a valid engine type. |
| channelDescs | Input | Array of channel descriptors, where each element describes the attribute information of a channel to be created.<br>For the definition of the HcommChannelDesc type, see [HcommChannelDesc](../../datatype_definition/HcommChannelDesc.md).<br>The number of array elements must be equal to **channelNum**, and each element must be correctly filled with the required fields. |
| channelNum | Input | Number of channels to be created.<br>Unit: count, value range: [1, 1048576].<br>This parameter must be greater than 0. |
| channels | Output | Array of channel handles, used to return the list of handles of successfully created channels.<br>For the definition of the ChannelHandle type, see [ChannelHandle](../../datatype_definition/ChannelHandle.md).<br>An array allocated by the caller, which must contain space for at least **channelNum** elements. |

## Return Value

**HcommResult**: The API returns **0** on success and other values on failure.

## Constraints

- The length of the **channelDescs** array must be consistent with the **channelNum** parameter.
- The **remoteEndpoint** in **HcommChannelDesc** must be correctly filled with the remote endpoint information.
- When **exchangeAllMems** in **HcommChannelDesc** is **false**, **memHandles** and **memHandleNum** must be configured.
- In the RoCE scenario, **roceAttr.sqDepth**/**scqDepth** must be configured in pairs (configuring only one of them returns a parameter error). When both sides are explicitly configured, **scqDepth** must be no less than **sqDepth**. For the value range and default values of the fields, see [HcommChannelDesc](../../datatype_definition/HcommChannelDesc.md).
- The **port** field in **HcommChannelDesc** (listening port or target port) must not overlap with the port range used when creating the communicator; otherwise, it conflicts with the listening port occupied internally by the communicator, causing channel link establishment failure.
- In the AIV direct-drive URMA scenario, the number of memory regions participating in the exchange on the local and remote ends must be consistent; otherwise, channel creation fails.
- When the current **CommEngine** is configured as CCU, only one **memHandle** can be exchanged.
- When the current **CommEngine** is configured as CCU, external configuration of **NotifyNum** is not supported, and the default is 4 CCU Notify.
- The communication protocols supported by each **CommEngine** depend on the chip model, as described below:

  <!-- npu="950" id6 -->
  For the Ascend 950PR&950DT products, the communication protocols supported by each communication engine are as follows:

  - COMM_ENGINE_CPU
    - COMM_PROTOCOL_ROCE
    - COMM_PROTOCOL_UB_CTP
  - COMM_ENGINE_AICPU_TS
    - COMM_PROTOCOL_UBOE
    - COMM_PROTOCOL_UB_CTP
    - COMM_PROTOCOL_UB_RTP
    - COMM_PROTOCOL_ROCE
  - COMM_ENGINE_AIV
    - COMM_PROTOCOL_UB_CTP
    - COMM_PROTOCOL_UB_MEM
    - COMM_PROTOCOL_ROCE

  - In the scenario where the **AICPU_TS** or AIV engine uses the host RoCE NIC, ensure that:
    - The NIC driver supports NDA (NPU Direct Asynchronous, which means the NPU directly operates the NIC without requiring host CPU proxy implementation, reducing fixed overhead), for example, the SP561 series NICs based on the Hi1825 chip.
    - The bus architecture and engine support it. For example, the AIV engine supports NDA under the PCIe bus architecture, but the AICPU_TS engine does not support NDA under the PCIe bus architecture.
  <!-- end id6 -->

  <!-- npu="A3" id7 -->
  For the Atlas A3 products, the communication protocols supported by each communication engine are as follows:

  - COMM_ENGINE_AICPU_TS
    - COMM_PROTOCOL_HCCS
    - COMM_PROTOCOL_ROCE

  - Only creating a channel based on the device-side endpoint is supported. For the protocols supported by the endpoint, see [HcommEndpointCreate](HcommEndpointCreate.md).
  - The HCCS protocol is used for link establishment between chips on the same host, and the RoCE protocol is used for cross-host link establishment. The listening port for link establishment is determined by the port field in **HcommChannelDesc**. When port is 0, the default port 16666 is used. Cross-host link establishment requires the peer to complete listening first and the network to be reachable.
  - Creating a channel does not support the **COMM_ENGINE_CPU**, **COMM_ENGINE_CPU_TS**, **COMM_ENGINE_AIV**, and **COMM_ENGINE_CCU** engines.
  - When creating a channel based on an endpoint of the NIC plugin type, the supported engine and protocol combinations depend on the plugin implementation.
  <!-- end id7 -->

  <!-- npu="910b" id8 -->
  For Atlas A2 products, the communication protocols supported by each communication engine are as follows:

  - COMM_ENGINE_AICPU_TS
    - COMM_PROTOCOL_HCCS
    - COMM_PROTOCOL_ROCE

  - Only creating a channel based on the device-side endpoint is supported. For the protocols supported by the endpoint, see [HcommEndpointCreate](HcommEndpointCreate.md).
  - The HCCS protocol is used for link establishment between chips on the same host, and the RoCE protocol is used for cross-host link establishment. The listening port for link establishment is determined by the port field in **HcommChannelDesc**. When port is 0, the default port 16666 is used. Cross-host link establishment requires the peer to complete listening first and the network to be reachable.
  - Creating a channel does not support the **COMM_ENGINE_CPU**, **COMM_ENGINE_CPU_TS**, **COMM_ENGINE_AIV**, and **COMM_ENGINE_CCU** engines.
  - When creating a channel based on an endpoint of the NIC plugin type, the supported engine and protocol combinations depend on the plugin implementation.
  <!-- end id8 -->

  **Note:**
    - The Atlas 350 accelerator card does not support the **COMM_ENGINE_CPU** communication engine and its corresponding communication protocols.
    - The Atlas 350 accelerator card does not support the **COMM_PROTOCOL_ROCE** communication protocol of the **COMM_ENGINE_AICPU_TS** communication engine.

## Example

```c
EndpointHandle endpointHandle = nullptr;
 // ... Code for creating the endpoint (omitted)

 // Create multiple channels
 const uint32_t CHANNEL_NUM = 4;
 HcommChannelDesc channelDescs[CHANNEL_NUM] = {0};
 ChannelHandle channels[CHANNEL_NUM] = {0};

 // Prepare the channel descriptors and create the channels
 for (uint32_t i = 0; i < CHANNEL_NUM; i++) {
     // ... Fill channelDescs[i]
 }

 HcommResult ret = HcommChannelCreate(endpointHandle, COMM_ENGINE_CPU,
                                      channelDescs, CHANNEL_NUM, channels);
 if (ret != 0) {
     printf("Failed to create channels, ret = %d\n", ret);
     HcommEndpointDestroy(endpointHandle);
     return ret;
 }

 printf("%u channels created successfully\n", CHANNEL_NUM);
```
