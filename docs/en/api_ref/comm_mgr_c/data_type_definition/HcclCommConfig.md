# HcclCommConfig

<!-- md-trans-meta sourceCommit=76e21389c199ade0cebd285c5eebfa718e5e70f0 translatedAt=2026-12-07T11:03:24.208Z pushedAt=2026-12-18T03:12:45.280Z nl=2 -->

## Function Description

When initializing a communicator with specific configurations, this data type is used to define the communicator configuration information, including multiple configuration items such as the buffer size, deterministic computation switch, communicator name, communication operator expansion mode, communication algorithm, and symmetric memory reservation.

## Prototype

```c
const uint32_t HCCL_COMM_CONFIG_INFO_BYTES = 24;
const uint32_t HCCL_COMM_NET_LAYER_MAX_LENGTH = 32;
const uint32_t COMM_NAME_MAX_LENGTH = 128;
const uint32_t BUFFER_NAME_MAX_LENGTH = 128;
const uint32_t UDI_MAX_LENGTH = 128;
const uint32_t HCCL_COMM_ALGO_MAX_LENGTH = 1600;
const uint32_t HCCL_COMM_RETRY_ENABLE_MAX_LENGTH = 50;
const uint32_t HCCL_COMM_RETRY_PARAMS_MAX_LENGTH = 128;
typedef struct HcclCommConfigDef {
    char reserved[HCCL_COMM_CONFIG_INFO_BYTES];    /* Reserved field, which cannot be modified. */
    uint32_t hcclBufferSize;
    uint32_t hcclDeterministic;
    char hcclCommName[COMM_NAME_MAX_LENGTH];
    char hcclUdi[UDI_MAX_LENGTH];
    uint32_t hcclOpExpansionMode;
    uint32_t hcclRdmaTrafficClass;
    uint32_t hcclRdmaServiceLevel;
    uint32_t hcclWorldRankID;
    uint64_t hcclJobID;
    uint8_t aclGraphZeroCopyEnable;
    int32_t hcclExecTimeOut;
    char hcclAlgo[HCCL_COMM_ALGO_MAX_LENGTH];
    char hcclRetryEnable[HCCL_COMM_RETRY_ENABLE_MAX_LENGTH];
    char hcclRetryParams[HCCL_COMM_RETRY_PARAMS_MAX_LENGTH];
    char hcclBufferName[BUFFER_NAME_MAX_LENGTH];
    uint32_t hcclQos;
    uint64_t hcclSymWinMaxMemSizePerRank;
    uint32_t hcclChannelSqDepth;
    uint32_t hcclChannelScqDepth;
    char hcclUseNetLayer[HCCL_COMM_NET_LAYER_MAX_LENGTH];
} HcclCommConfig;
```

## Parameters

- **hcclBufferSize**: buffer size of the shared data. It must be configured as an integer greater than or equal to 1, in MB. For the value range and usage constraints for different product types, see the environment variable [HCCL_BUFFSIZE](https://gitcode.com/cann/hccl/blob/9.3.0/docs/en/user_guide/hccl_env/HCCL_BUFFSIZE.md).

  Note the following:

  - This configuration item has a higher priority than the **HCCL_BUFFSIZE** environment variable.
  - The memory requested by this configuration item is exclusively used by HCCL and cannot be reused by other service memory.
  - When **hcclBufferName** is not configured, the communicator created based on this configuration item exclusively occupies memory of "2\*hcclBufferSize" size, ensuring that concurrent operators of multiple communicators do not affect each other. When **hcclBufferName** is configured to share a CCLBuffer, this memory is shared by communicators with the same name.
  - For collective communication operators, performance may degrade when the data size exceeds this configured value. It is recommended that the **hcclBufferSize** value be greater than the data size.
  - When **hcclBufferName** is configured to share a CCLBuffer, the effective value of **hcclBufferSize** is determined by the first communicator that creates the shared CCLBuffer: Ascend 950PR&950DT products require that communicators with the same name be configured with the same **hcclBufferSize**.
- **hcclDeterministic**: deterministic computation switch, supported on the following models:

  The following lists the supported values and their meanings for different AI processors. Values not listed are not supported.

  <!-- npu="950" id1 -->
  - For Ascend 950PR&950DT products, the supported values and their meanings are as follows:
    - **0**: deterministic computation is not enabled. For Ascend 950PR&950DT products, all reduction-type communication operators forcibly use deterministic computation and are not affected by this configuration.
    - **1** (default value): enables deterministic computation for reduction-type communication operators.
    - **2**: enables strict deterministic computation for reduction-type communication operators, that is, the ordering guarantee function (ensuring that the reduction order of all bits is consistent on the basis of determinism). The AllReduce and ReduceScatter operators are supported. When this parameter is set to this value, the following conditions must be met:
      - The communication scale requires rank size ≥ 3.
      - Only the INF/NaN mode is supported; the saturation mode is not supported.
      - Only the AI CPU and AIV expansion modes are supported. When an HCCL operator uses the **CCU_MS** or **CCU_SCHED** expansion mode, it falls back to the AI CPU expansion mode for delivery. When an HCCL operator uses the **CCU_MS_ONLY** or **CCU_SCHED_ONLY** expansion mode, if the strict deterministic computation requirements cannot be satisfied, it exits with an error and does not fall back automatically. For the exceptional behavior of legacy communicators, see the description of the corresponding expansion mode.
      - Links using the RoCE protocol are not supported.

    After calling [HcclCommConfigInit](../HcclCommConfigInit.md), if **hcclDeterministic** is not modified, the communicator inherits the process-level deterministic configuration. When the **HCCL_DETERMINISTIC** environment variable is configured, the environment variable configuration is used; when the environment variable is not configured but **HcclSetConfig** has been called, the API configuration is used; when neither is configured, ordinary deterministic computation is used. When 0, 1, or 2 is explicitly configured, the communicator configuration takes precedence. When other values are configured, communicator creation fails and **HCCL_E_PARA** is returned.
  <!-- end id1 -->

  <!-- npu="910b,A3" id2 -->
  - Atlas A2 products and Atlas A3 products: The supported values and their meanings are as follows:
    - **0** (default): Disables deterministic computation.
    - **1**: Enables deterministic computation for reduction communication operators, including AllReduce, ReduceScatter, Reduce, and ReduceScatterV.
    - **2**: Enables strict deterministic computation for reduction communication operators, that is, the order preservation function (ensuring that the reduction order of all bits is consistent on the basis of determinism). The supported communication operators are AllReduce, ReduceScatter, and ReduceScatterV. When this parameter is set to this value, the following conditions must be met:
      - Only multi-server symmetric distribution scenarios are supported. Asymmetric distribution scenarios are not supported.
      - When order preservation is enabled, the saturation mode is not supported. Only the INF/NaN mode is supported.
      - Compared with deterministic computation, enabling order preservation causes a certain degree of performance degradation. It is recommended to use this function in inference scenarios.
  <!-- end id2 -->

    > [!NOTE] Note
    > When deterministic computation is not enabled, the results of multiple executions may differ. This difference generally comes from asynchronous multi-thread execution in the operator implementation, which causes the accumulation order of floating-point numbers to change. When deterministic computation is enabled, the operator produces the same output across multiple executions under the same hardware and input.
    > By default, deterministic computation does not need to be enabled. However, when you find that a model produces different results across multiple executions or during precision tuning, you can enable deterministic computation to assist debugging and tuning. Note that after it is enabled, the operator execution time increases, causing performance degradation.

- **hcclCommName**: communicator name, with a maximum length of 128.

  **Note:**

  - The specified communicator name must be unique among all communicators. If it is not specified, HCCL automatically generates one.
  - When the communicator operator expansion mode is configured as CCU, the operator internally creates a communicator with the suffix "_negotiation" to ensure the consistency of CCU resource usage across different ranks. When specifying a communicator name, avoid ending it with "_negotiation" to prevent duplicate communicator names.

- **hcclUdi**: User-defined information, with a maximum length of 128. It is left empty by default.
- **hcclOpExpansionMode**: Configures the expansion mode of communication operators. This is a communicator-level configuration.

  The following lists the supported values and their meanings for different AI processors. Values not listed are not supported.

  <!-- npu="950" id4 -->
  **For Ascend 950PR&950DT products, the supported values and their meanings are as follows:**

  - **0**: Uses the default operator expansion mode. For **Ascend 950PR&950DT products**, communication operators are expanded on the AI CPU compute unit by default.
  - **2**: Communication operators are expanded on the AI CPU compute unit and scheduled by the STARS scheduler.

    This configuration item supports the Broadcast, Reduce, AllReduce, Scatter, ReduceScatter, ReduceScatterV, AllGather, AllGatherV, AlltoAll, AlltoAllV, AlltoAllVC, Send, Recv, and BatchSendRecv operators.

    In the graph mode (Ascend IR) or graph capture (**aclgraph**) scenario, when the communication algorithm uses the AI CPU mode, the number of concurrent graphs on a single device must not exceed the AI CPU upper limit reserved by the system for collective communication (the default upper limit is 6, but the actual available amount may be reduced due to occupation by other services). Otherwise, communication may be blocked because the AI CPU cores are fully occupied.

  - **3**: Communication operators are expanded on the Vector Core compute unit on the device side.
    - This configuration only supports the inference feature.
    - Some HCCL operators automatically fall back to the default expansion mode for delivery when the data size does not meet the Vector Core running requirements.
    - This configuration supports only the Broadcast, Reduce, AllReduce, ReduceScatter, Scatter, AllGather, AlltoAll, AlltoAllV, and AlltoAllVC operators, and currently supports only the single-server scenario.
      - For the Reduce, AllReduce, and ReduceScatter operators, the supported data types are int8, int16, int32, int64, float16, float32, and bfp16.

    - Under this configuration item, the core control capability is supported. It is recommended that you configure the number of Vector Cores based on the concurrency of computation operators and communication operators in the actual usage scenario.

  - **4**: The communication operator is expanded on the Vector Core compute unit on the device side, but mode switching does not occur as the data size changes. Vector Core is always used for computation. If the running conditions of Vector Core are not met, an error is reported and the process exits.
    - This configuration only supports the inference feature.
    - For the operators supported by this configuration and the constraints, see configuration "3".
    - The maximum communicator scale supported by this configuration item: the **rankSize** of a single communicator does not exceed 1024, and for the AlltoAllV and AlltoAllVC operators it does not exceed 256. When the upper limit is exceeded, the operator execution exits with an error and does not automatically switch modes.

  - **5**: The communication operator is expanded on the CCU (Collective Communication Unit) and uses CcuBuffer for memory read/write (that is, the **CCU_MS** mode). Ascend 950PR does not support this configuration.

    In this mode, when the CCU communicates with multiple remote ends, CcuBuffer is used as an intermediate buffer to save memory read/write bandwidth. CcuBuffer is characterized by a small size but high speed.

    When CCU resources are insufficient, an HCCL operator first attempts to fall back from the **CCU_MS** mode to the **CCU_SCHED** mode for delivery; if the **CCU_SCHED** mode still cannot satisfy the running conditions, it falls back to the AI CPU expansion mode for delivery.

    This configuration supports only the Broadcast, Reduce, AllReduce, ReduceScatter, and AllGather operators, and currently supports only the single-server scenario.
    - For the Broadcast and AllGather operators, the supported data types are int8, uint8, int16, uint16, int32, uint32, int64, uint64, float16, float32, float64, and bfp16.
    - For the Reduce, AllReduce, and ReduceScatter operators, the supported data types are int16, int32, float16, float32, and bfp16.

    For the rules of CCU resource expansion and reuse of extra instances, see the description of the CCU scheduling mode below.

  - **6**: The communication operator is expanded on the CCU and uses the scheduling mode (that is, the **CCU_SCHED** mode).

    The scheduling mode uses the CCU as a scheduler to schedule UB WQE tasks to the UB engine. In the scheduling mode, CcuBuffer is not used, and data is directly transferred from on-chip memory to on-chip memory between two ranks.

    In the single-device communication scenario, when the data size exceeds a certain threshold, the HCCL AllReduce, ReduceScatter, and Reduce operators automatically fall back to the AI CPU expansion mode for delivery to avoid performance degradation. This threshold is not fixed and is adjusted according to factors such as the operator running mode and the network scale.

    In this mode, the ReduceScatterV and AllGatherV operators support only the single-server scenario.

    When AlltoAllV is executed in the CCU scheduling mode, if the capacity of the existing CCU instance in the communicator cannot satisfy its resource requirements, HCCL automatically applies for an extra CCU instance when the remaining device resources allow, and uses this instance to execute the operator without additional configuration.

    - Each communicator creates at most one extra CCU instance. The original instance and the extra instance each carry the complete operator resource requirements, and their capacities are not combined.
    - When subsequent HCCL operators allocate CCU resources in the same communicator, the existing extra instance is reused first; if the capacity of the extra instance is insufficient, it is not expanded further, and the capacity of the original instance is not checked again. Instead, the existing fallback process is followed.
    - Resource application in the single operator mode, graph mode (Ascend IR), and graph capture (aclgraph) is supported. Graph replay does not repeatedly create extra instances. Extra instances are released when the communicator is destroyed, and the service does not need to release them separately.

    For the usage constraints of expansion and the matching version requirements, see the description of the **CCU_SCHED** configuration item in [HCCL_OP_EXPANSION_MODE](https://gitcode.com/cann/hccl/blob/9.3.0/docs/en/user_guide/hccl_env/HCCL_OP_EXPANSION_MODE.md).

    When an HCCL operator cannot obtain CCU resources that satisfy the requirements, it automatically falls back to the AI CPU expansion mode for delivery.

  - **8**: The communication operator is expanded on the CCU, and the execution method is the same as that of "5". The difference is that it does not switch modes according to the data size or resource status, and exits with an error when the running conditions are not satisfied.

    For the operators supported by this configuration item and the constraints, see configuration "5".

    Exception: when the CCU is unavailable, a legacy communicator automatically falls back to "2: AI CPU mode" and does not exit with an error.

  - **9**: The communication operator is expanded on the CCU and uses the scheduling mode. The execution method is the same as that of "6". The difference is that it does not switch modes according to the data size or resource status, and exits with an error when the running conditions are not satisfied.

    For the operators supported by this configuration item and the constraints, see configuration "6".

    Exception: when the CCU is unavailable, a legacy communicator automatically falls back to "2: AI CPU mode" and does not exit with an error.

  - **10**: The communication operator is expanded on the Vector Core compute unit on the device side, and drives communication directly through URMA (Unified Remote Memory Access). The host side orchestrates, and the kernel directly reads and writes the peer memory.
    - This configuration item only supports the AllGather and AlltoAllV operators, and supports both single-device and multi-machine networking.
    - This configuration requires CANN and the matching HCOMM version to be no earlier than 9.2.0. If this requirement is not satisfied, it is treated as unsupported.
    - This configuration is an explicit configuration at the communicator granularity: after it is enabled, the corresponding operators prioritize the URMA algorithm and do not switch modes as the data size changes.
  <!-- end id4 -->

  <!-- npu="A3" id5 -->
  **For Atlas A3 products, the supported values and their meanings are as follows:**

  - **0**: The default operator expansion mode is used. Atlas A3 products use the AI CPU Compute unit on the device side by default.
  - **2**: The communication operator is expanded on the AI CPU compute unit.
  - **3**: Communication operators are expanded on the Vector Core compute unit on the device side.
    - This configuration supports only symmetric networking and the inference feature.
    - Some HCCL operators automatically fall back to the default expansion mode for delivery when the data size does not meet the Vector Core running requirements.
    - This configuration item supports only the Broadcast, AllReduce, ReduceScatter, AllGather, AlltoAll, AlltoAllV, and AlltoAllVC operators.
      - For the Broadcast operator, the supported data types are int8, uint8, int16, uint16, int32, uint32, float16, float32, bfp16, int64, uint64, and float64. Only single-server/multi-server communication within a SuperPoD is supported, and only the single-operator mode and Ascend IR graph mode are supported. Cross-SuperPoD communication is not supported.
      - For the AllReduce operator, the supported data types are int8, int16, int32, float16, float32, and bfp16. The reduce operation types support only sum, max, and min. Only single-server and multi-server communication within a SuperPoD is supported. Cross-SuperPoD communication is not supported.
      - For the ReduceScatter operator, the supported data types are int8, int16, int32, float16, float32, and bfp16. The reduce operation types support only sum, max, and min. Only single-server and multi-server communication within a SuperPoD is supported. Cross-SuperPoD communication is not supported.
      - For the AllGather, AlltoAll, AlltoAllV, and AlltoAllVC operators, the supported data types are int8, uint8, int16, uint16, int32, uint32, float16, float32, and bfp16. Only single-server and multi-server communication within a SuperPoD is supported. Cross-SuperPoD communication is not supported.

    - In the single-device communication scenario, when the data size exceeds a certain threshold, the HCCL Broadcast, AllReduce, ReduceScatter, AllGather, and AlltoAll operators automatically fall back to the AI CPU expansion mode for delivery to avoid performance degradation. This threshold is not fixed and is adjusted according to factors such as the operator running mode, whether deterministic computation is enabled, and the network scale.
    - The HCCL AlltoAllV, AlltoAllVC, and AlltoAll (multi-machine communication scenario) operators do not automatically fall back to the AI CPU expansion mode for delivery. To avoid performance degradation, when the maximum communication data size between any two ranks does not exceed 1 MB, it is recommended to configure "3: AIV mode"; otherwise, use "2: AI CPU mode".
    - Under this configuration item, collective communication supports the core control capability. It is recommended that you configure the number of Vector Cores based on the concurrency of computation operators and communication operators in the actual usage scenario.

      - For the Broadcast operator, it is recommended to allocate at least ranksize Vector Cores.
      - For the AllGather and non-deterministic ReduceScatter operators, it is recommended to allocate at least max\(2, ceil\(ranksize/20\)\) Vector Cores.
      - For the AllReduce, deterministic ReduceScatter, AlltoAll, AlltoAllV, and AlltoAllVC operators, it is recommended to allocate at least max\(2, ceil\(ranksize/20\)\) Vector Cores, and the number of cores must be an even number (if the calculated result is an odd number, round it up to the next even number).

      If the number of Vector Cores allocated during service compilation cannot meet the algorithm orchestration requirements, HCCL reports an error and prompts the minimum number of Vector Cores required.

  - **4**: The communication operator is expanded on the Vector Core compute unit on the device side, but mode switching does not occur as the data size changes. Vector Core is always used for computation. If the running conditions of Vector Core are not met, an error is reported and the process exits.
    - This configuration supports only symmetric networking and the inference feature.
    - This configuration supports the AllReduce, ReduceScatter, AllGather, AlltoAll, AlltoAllV, and AlltoAllVC operators. For the supported data types and scenario restrictions of the related operators, see configuration "3".
    - Under this configuration, collective communication supports the core control capability. The Vector Core quantity requirements of different operators are the same as those of configuration "3".
  <!-- end id5 -->

  <!-- npu="910b" id6 -->
   **For Atlas A2 products, the supported values and their meanings are as follows:**

  - **0**: The default operator expansion mode is used. Atlas A2 products use the host-side CPU by default.
  - **1**: Communication operators are expanded on the host CPU.
  - **2**: The communication operator is expanded on the AI CPU compute unit.

    This configuration item supports only the AllGather, AlltoAll, AlltoAllV, and AlltoAllVC operators.

    In graph mode (Ascend IR) or graph capture (aclgraph) scenarios, when the communication algorithm uses the AI CPU mode, the number of concurrent graphs on a single card cannot exceed 6. Otherwise, communication may be blocked because the AI CPU cores are fully occupied.

  - **3**: Communication operators are expanded on the Vector Core compute unit on the device side.
    - This configuration supports only symmetric networking and the inference feature.
    - Some HCCL operators automatically fall back to the default expansion mode for delivery when the data size does not meet the Vector Core running requirements.
    - This configuration item supports only the Broadcast, AllReduce, AlltoAll, AlltoAllV, AlltoAllVC, AllGather, ReduceScatter, AllGatherV, and ReduceScatterV operators.
      - For the Broadcast operator, the supported data types are int8, uint8, int16, uint16, int32, uint32, float16, float32, and bfp16. Only the single-operator mode with 8 or fewer devices in a single-server scenario is supported.
      - For the AllReduce operator, the supported data types are int8, int16, int32, float16, float32, and bfp16. The reduce operation types support only sum, max, and min.
      - For the AlltoAll, AlltoAllV, and AlltoAllVC operators, the supported data types are int8, uint8, int16, uint16, int32, uint32, float16, float32, and bfp16. For the AlltoAllV and AlltoAllVC operators, only the single-server scenario is supported. For the AlltoAll operator in graph mode, only the single-server scenario is supported.
      - For the AllGather operator, the supported data types are int8, uint8, int16, uint16, int32, uint32, float16, float32, and bfp16. For this operator in graph mode, only the single-server scenario is supported.
      - For the ReduceScatter operator, the supported data types are int8, int16, int32, float16, float32, and bfp16. The reduction operation types support only sum, max, and min. For this operator in graph mode, only the single-server scenario is supported.
      - For the AllGatherV operator, the supported data types are int8, uint8, int16, uint16, int32, uint32, float16, float32, and bfp16, and only the single-operator mode is supported.
      - For the ReduceScatterV operator, the supported data types are int8, int16, int32, float16, float32, and bfp16, and the reduce operation types support only sum, max, and min.

    - Under this configuration item, collective communication supports the core control capability. It is recommended that you configure the number of Vector Cores based on the concurrency of computation operators and communication operators in the actual usage scenario.

      - For the AllReduce, ReduceScatter, and ReduceScatterV operators, it is recommended to allocate at least 24 cores.
      - For the Broadcast, AlltoAll, AlltoAllV, AlltoAllVC, AllGather, and AllGatherV operators, it is recommended to allocate at least 16 cores.

      If the number of Vector Cores allocated during service compilation cannot meet the algorithm orchestration requirements, HCCL reports an error and prompts the minimum number of Vector Cores required.

  - **4**: The communication operator is expanded on the Vector Core compute unit on the device side, but mode switching does not occur as the data size changes. Vector Core is always used for computation. If the running conditions of Vector Core are not met, an error is reported and the process exits.
    - This configuration supports only symmetric networking and the inference feature.
    - This configuration item supports only the AllReduce, AlltoAll, AlltoAllV, AlltoAllVC, AllGather, and ReduceScatter operators. For the data types and scenario restrictions supported by the related operators, see configuration "3".
    - Under this configuration, collective communication supports the core control capability. The Vector Core quantity requirements of different operators are the same as those of configuration "3".
  <!-- end id6 -->

    > [!NOTE]Description
    > - In the multi-communicator parallel scenario, multiple communicators cannot be configured as "3" or "4" (AIV Only mode) at the same time.
    > <!-- npu="910b" id7 -->
    > - For Atlas A2 products, when the communication operator expansion mode is set to "3" or "4" and hcclDeterministic is set to "1" (enable deterministic computation), in the single-device single operator and graph mode scenarios, when the data size is ≤ 8 MB, deterministic computation takes effect only for the AllReduce and ReduceScatter operators. For other scenarios and operators, the hcclDeterministic configuration prevails.
    > - For Atlas A2 products, if hcclDeterministic is configured as "2" (enable the ordering guarantee function), hcclOpExpansionMode does not support configuration as "3" or "4", and the ordering guarantee function prevails.
    > <!-- end id7 -->
    > <!-- npu="A3" id8 -->
    > - For Atlas A3 products, when the communication operator expansion mode is set to "3" or "4", if hcclDeterministic is also set to "1" (enable deterministic computation) or "2" (enable the ordering guarantee function), when the data size is < 8 MB, deterministic computation takes effect only for the AllReduce and ReduceScatter operators. For other scenarios and operators, the hcclDeterministic configuration prevails.
    > <!-- end id8 -->

- **hcclRdmaTrafficClass**: Configures the traffic class of the RDMA NIC. The value range is \[0, 255\], and the value must be an integer multiple of 4.

  In the RoCE V2 protocol, this value corresponds to the Type of Service (ToS) field in the IP packet header. It has 8 bits in total, where bits\[0,1\] are fixed to 0 and bits\[2,7\] are the DSCP. Therefore, dividing this value by 4 yields the DSCP value.

  **Note:**

  - 0xFFFFFFFF is used as the priority determination flag. When this value is configured as 0xFFFFFFFF, the configuration of this communicator is invalid, and the environment variable configuration or the default value **132** is used according to the priority.

- **hcclRdmaServiceLevel**: Configures the service level of the RDMA NIC. The value must be consistent with the PFC priority configured on the NIC. Inconsistent configuration may cause performance deterioration.

  The value must be an unsigned integer in the range \[0, 7\].

  **Note:**

  - 0xFFFFFFFF is used as the priority determination flag. When the value is configured as 0xFFFFFFFF, this communicator configuration is invalid, and the environment variable configuration or the default value **4** is used according to the priority.

- **hcclWorldRankID**: a field used in Network Scale Load Balance-Data Plane (NSLB-DP) scenarios. It represents the global rank ID of the current process in the AI framework (such as PyTorch).

  **Note:**

  - Ascend 950PR&950DT products do not support this configuration.

- **hcclJobID**: a field used in NSLB-DP scenarios, representing the unique identifier of the current distributed service, generated by the AI framework.

  **Note:**

  - Ascend 950PR&950DT products do not support this configuration.

- **aclGraphZeroCopyEnable**: This parameter takes effect only for Reduce-type operators in graph capture mode (aclgraph) and controls whether to enable zero-copy.
  - **0** (default): Disables zero-copy.
  - **1**: Enables zero-copy.

  **Note:**

  - Ascend 950PR&950DT products do not support this configuration.

- **hcclExecTimeOut**: During distributed training or inference, different device processes may execute tasks inconsistently across devices (for example, only specific processes save checkpoint data). This parameter controls the synchronization wait time between devices during execution, within which each device process waits for other devices to perform communication synchronization. The unit is s. For the value range and usage constraints for different product types, see the environment variable [HCCL_EXEC_TIMEOUT](https://gitcode.com/cann/hccl/blob/9.3.0/docs/en/user_guide/hccl_env/HCCL_EXEC_TIMEOUT.md).

  **Configuration example:**

    ```text
    # Integer seconds configuration, configured as 1800s
    hcclExecTimeOut = 1800
    ```

  **Note:**

  - 0xFFFFFFFF is used as the priority determination flag. When it is configured as 0xFFFFFFFF, this communicator configuration is invalid, and the environment variable configuration or the default value **1836** is used according to the priority.
  - Ascend 950PR&950DT products do not support this configuration. You can configure the global timeout through the **HCCL_EXEC_TIMEOUT** environment variable.

- **hcclAlgo**: used to configure the inter-server communication algorithm and the inter-SuperPoD communication algorithm for collective communication. It supports two configuration modes: configuring the algorithm type globally and configuring the algorithm type by operator. Note that HCCL provides an adaptive algorithm selection function, which selects an appropriate algorithm by default based on the product form, data size, and number of servers. Generally, you do not need to specify an algorithm manually. If you specify an inter-server communication algorithm through this parameter, the adaptive algorithm selection function no longer takes effect.

  For the parameter information of the configuration methods and the algorithm types supported by different product types, see the environment variable [HCCL_ALGO](https://gitcode.com/cann/hccl/blob/9.3.0/docs/en/user_guide/hccl_env/HCCL_ALGO.md).

- **hcclRetryEnable**: used to configure whether to enable the retry feature of HCCL operators. Retry means that when a communication operator reports an SDMA or RDMA CQE error during execution, HCCL attempts to retry this communication operator. **It is supported only on Atlas A3 products.**

  Through this parameter, developers can configure whether to enable the retry feature in communicators at two physical levels: inter-server and inter-SuperPoD. Each level supports two states: enabled or disabled. For usage constraints, see the environment variable [HCCL_OP_RETRY_ENABLE](https://gitcode.com/cann/hccl/blob/9.3.0/docs/en/user_guide/hccl_env/HCCL_OP_RETRY_ENABLE.md). The configuration format is `hcclRetryEnable = "L1:1, L2:0"`. The parameter values are as follows:

  - L1 indicates that the physical scope of the communicator is the inter-server communicator. Value **0** indicates that retry is not enabled for inter-server communication tasks within the communicator, and value **1** indicates that retry is enabled for inter-server communication tasks within the communicator. The default value is **0**.
  - L2 indicates that the physical scope of the communicator is the inter-SuperPoD communicator. Value **0** indicates that retry is not enabled for inter-SuperPoD communication tasks within the communicator, and value **1** indicates that retry is enabled for inter-SuperPoD communication tasks within the communicator. The default value is **0**.

- **hcclRetryParams**: This parameter can be used to configure the wait time before the first retry, the maximum number of retries, and the interval between two retries only when developers have enabled the HCCL operator retry feature through the **hcclRetryEnable** parameter. **It is supported only on Atlas A3 products.**

  For usage constraints, see the environment variable [HCCL_OP_RETRY_PARAMS](https://gitcode.com/cann/hccl/blob/9.3.0/docs/en/user_guide/hccl_env/HCCL_OP_RETRY_PARAMS.md). The configuration format is `hcclRetryParams = "MaxCnt:3, HoldTime:5000, IntervalTime:1000"`. The parameter values are as follows:

  - **MaxCnt**: maximum number of retries. The value is of the uint32 type, the value range is \[1, 10\], and the default value is **1**.
  - **HoldTime**: waiting time from the detection of a communication operator execution failure to the start of the first retry. The value is of the uint32 type, the value range is \[0, 60000\], the default value is **5000**, and the unit is ms.
  - **IntervalTime**: interval between two retries of the same communication operator. The value is of the uint32 type, the value range is \[0, 60000\], the default value is **1000**, and the unit is ms.

- **hcclBufferName**: CCLBuffer name. Multiple communicators that use the same buffer name share the same CCLBuffer. If this parameter is not specified, the buffer is not shared by default. The maximum length is 128. Note that communicators that pass in the same CCLBuffer name must deliver operators to the same stream.

- **hcclQos**: Used to configure the hyperplane QoS level. Value range: \[0, 7\].

   For Ascend 950PR&950DT products, the default value is **4**.
   For Atlas A3 products and Atlas A2 products, the default value is **6**.

- **hcclSymWinMaxMemSizePerRank**: used to configure the size of the symmetric virtual address space reserved for each rank in the current communicator, in GB, with a default value of 16. This parameter applies to the HCCS scenario of Atlas A3 products and the UB Memory scenario of Ascend 950PR&950DT products. In the HCCS scenario of Atlas A3 products, the value range is: \[1, the maximum physical memory that can be allocated in the current environment\]. In the UB Memory scenario of Ascend 950PR&950DT products, the configuration value must be greater than 0, the converted number of bytes must not exceed the total HBM capacity of the device, and the alignment requirements of the runtime memory allocation granularity must be satisfied. This parameter configures the virtual address space capacity and does not represent the actual allocated physical memory size. In the URMA scenario of Ascend 950PR&950DT products, the applied Device memory is used to register the symmetric memory window, and it does not depend on the symmetric memory size reserved by this parameter.

- **hcclChannelSqDepth**: used to configure the depth of the communication send queue (SQ). Currently, it only supports Ascend 950PR&950DT products and can be configured only in the AIV expansion mode and under the UB_CTP and UB_RTP protocols. The configuration value is rounded up to the nearest power of 2, and the adjusted valid value range is [16, the device's max_jfs_depth]. In other scenarios, it remains an invalid value. When **hcclChannelSqDepth** and **hcclChannelScqDepth** are configured at the same time, **hcclChannelScqDepth** must not be less than **hcclChannelSqDepth** (HOST and AIV scenarios); otherwise, channel creation returns **HCCL_E_PARA**.

- **hcclChannelScqDepth**: used to configure the depth of the communication send completion queue (SCQ). Currently, it only supports Ascend 950PR&950DT products and can be configured only in the AIV expansion mode and under the UB_CTP, UBC_TP, and UB_RTP protocols. The configuration value is rounded up to the nearest power of 2, and the adjusted valid value range is [64, 32768]. When this field is not configured for an exclusive queue, the default depth is 32768. In the shared jetty mode, the configured depth is verified, and the actual depth is determined by the shared queue. In scenarios where this field is not supported for configuration, this field does not take effect. When **hcclChannelSqDepth** and **hcclChannelScqDepth** are configured at the same time, **hcclChannelScqDepth** must not be less than **hcclChannelSqDepth** (HOST and AIV scenarios); otherwise, channel creation returns **HCCL_E_PARA**.

- **hcclUseNetLayer**: configures the Net Layer allowed for the communicator. It only supports Ascend 950PR&950DT products. This is a field added in V13, defaulting to an empty string (not configured). Older versions do not read this field. The capacity is 32 bytes, including the string terminator, and the expression is at most 31 bytes.

  **Precautions:**

  - Layer numbers `0` to `7` are supported, separated by English commas, for example, `2` and `0,2`. `not(0)` means excluding layer 0 and keeping other candidate layers. Duplicate layer numbers and ASCII whitespace between tokens are allowed. Chinese punctuation, ranges, and nested expressions are not supported. The list order does not represent priority.
  - The layers mentioned in both the positive selection and exclusion expressions must exist, and the explicit layer selection result cannot be empty. Overlong, unterminated, whitespace-only, or other invalid configurations return `HCCL_E_PARA` and do not fall back to the default configuration.
  - When the independent domain parameter is non-empty, it is used first, and the environment variable is neither read nor verified. When the parameter is empty, `HCCL_USE_NET_LAYER` is read. When neither is configured, the original behavior is maintained. The environment variable has the same syntax and should be set before starting the application, for example, `export HCCL_USE_NET_LAYER='not(0)'`.
  - When the subdomain parameter is empty, it inherits the intersection of the parent domain's allowed range and the subdomain's candidate layers. Explicit configuration can only narrow this range and does not re-read the environment variable.
  - Communicator creation and subdomain creation through RootInfo and ClusterInfo/RankTable are supported. InitAll and Scalable do not currently support explicit layer selection. A valid explicit configuration returns `HCCL_E_NOT_SUPPORT`, and the environment variable configuration is subject to the same restriction.
  - The configuration takes effect at initialization and does not support dynamic modification. After the environment variable is successfully parsed for the first time, it is reused within the process, including the unconfigured state. All ranks in the same domain should ensure consistent valid layer selection. When the selected layers cannot satisfy the operator requirements, an error is reported by the subsequent matching, routing, or execution, and it does not fall back to disabled layers.

## Configuration Priority

The preceding configurations are at the communicator level. For some parameters, HCCL also provides global environment variable configuration. The priority is as follows:

- The communicator-level configuration (**HcclCommConfig**) takes precedence over environment variables.

  If a parameter is configured in **HcclCommConfig**, the configured value takes effect.

- Environment variables have the next highest priority.

  If the corresponding parameter is not configured in **HcclCommConfig** but the environment variable is set, the value of the environment variable is used.

- The default value takes effect last.

  If neither **HcclCommConfig** nor the environment variable is configured, the default value listed in the following table is used.

**Table 1** Configuration priority details

| Configuration Item | Configuration Priority |
| --- | --- |
| hcclBufferSize | Configuration item **hcclBufferSize** (communicator-level configuration) > environment variable [HCCL_BUFFSIZE](https://gitcode.com/cann/hccl/blob/9.3.0/docs/en/user_guide/hccl_env/HCCL_BUFFSIZE.md) (global configuration) > default value 200. |
| hcclDeterministic | Configuration item **hcclDeterministic** (communicator-level configuration) > environment variable [HCCL_DETERMINISTIC](https://gitcode.com/cann/hccl/blob/9.3.0/docs/en/user_guide/hccl_env/HCCL_DETERMINISTIC.md) (global configuration) > default deterministic switch (same as the default value of the environment variable **HCCL_DETERMINISTIC**). |
| hcclOpExpansionMode | Configuration item **hcclOpExpansionMode** (communicator-level configuration) > environment variable [HCCL_OP_EXPANSION_MODE](https://gitcode.com/cann/hccl/blob/9.3.0/docs/en/user_guide/hccl_env/HCCL_OP_EXPANSION_MODE.md) (global configuration) > default operator expansion mode (same as the default value of the environment variable **HCCL_OP_EXPANSION_MODE**). |
| hcclRdmaTrafficClass | Configuration item **hcclRdmaTrafficClass** (communicator-level configuration) > environment variable [HCCL_RDMA_TC](https://gitcode.com/cann/hccl/blob/9.3.0/docs/en/user_guide/hccl_env/HCCL_RDMA_TC.md) (global configuration) > default value 132. |
| hcclRdmaServiceLevel | Configuration item **hcclRdmaServiceLevel** (communicator-level configuration) > environment variable [HCCL_RDMA_SL](https://gitcode.com/cann/hccl/blob/9.3.0/docs/en/user_guide/hccl_env/HCCL_RDMA_SL.md) (global configuration) > default value 4. |
| hcclExecTimeOut | Configuration item **hcclExecTimeOut** (communicator-level configuration) > environment variable [HCCL_EXEC_TIMEOUT](https://gitcode.com/cann/hccl/blob/9.3.0/docs/en/user_guide/hccl_env/HCCL_EXEC_TIMEOUT.md) (global configuration) > default timeout (same as the default value of the environment variable **HCCL_EXEC_TIMEOUT**). |
| hcclAlgo | Configuration item **hcclAlgo** (communicator-level configuration) > environment variable [HCCL_ALGO](https://gitcode.com/cann/hccl/blob/9.3.0/docs/en/user_guide/hccl_env/HCCL_ALGO.md) (global configuration) > adaptive algorithm selection. |
| hcclRetryEnable | Configuration item **hcclRetryEnable** (communicator-level configuration) > environment variable [HCCL_OP_RETRY_ENABLE](https://gitcode.com/cann/hccl/blob/9.3.0/docs/en/user_guide/hccl_env/HCCL_OP_RETRY_ENABLE.md) (global configuration) > default value 0. |
| hcclRetryParams | Configuration item **hcclRetryParams** (communicator-level configuration) > environment variable [HCCL_OP_RETRY_PARAMS](https://gitcode.com/cann/hccl/blob/9.3.0/docs/en/user_guide/hccl_env/HCCL_OP_RETRY_PARAMS.md) (global configuration) > default configuration (MaxCnt: 1, HoldTime: 5000, IntervalTime: 1000). |
| hcclUseNetLayer | Independent communicator: non-empty communicator parameter > environment variable [HCCL_USE_NET_LAYER](https://gitcode.com/cann/hccl/blob/9.3.0/docs/en/user_guide/hccl_env/HCCL_USE_NET_LAYER.md) > original default behavior. Sub-communicator: non-empty subdomain parameter > inherit from the parent domain, without re-reading the environment variable. |
