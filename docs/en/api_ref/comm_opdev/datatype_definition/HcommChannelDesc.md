# HcommChannelDesc

<!-- md-trans-meta sourceCommit=8e6429ce52315c2dee39acbce2ce8c5753423e85 translatedAt=2026-12-07T12:23:47.213Z pushedAt=2026-12-18T03:12:45.421Z nl=2 -->

## Description

Defines inter-component channel parameters.

## Prototype

```c
typedef struct {
    CommAbiHeader header;             /* ABI header, containing version and other information. */
    EndpointDesc remoteEndpoint;      /* Remote network device endpoint description. */
    uint32_t notifyNum;               /* Number of synchronization signals used on the channel. */

    // When exchangeAllMems is True, memHandle does not need to be configured.
    bool exchangeAllMems;             /* Whether to exchange the memory information registered on the local network device. */
    HcommMemHandle *memHandles;       /* Memory handle to be exchanged registered to the communicator; invalid when exchangeAllMems is True. */
    uint32_t memHandleNum;            /* Number of memory handles to be exchanged registered to the communicator; invalid when exchangeAllMems is True. */
    HcommSocket socket;               /* Socket handle. */
    HcommSocketRole role;             /* Local role (SERVER or CLIENT). */
    uint16_t port;                    /* Socket listening on the specified port. */
    union {
        uint8_t raws[128];            /* General-purpose buffer. */
        struct {
            uint32_t queueNum;        /* QP quantity, value range: [1, 32], recommended configuration range: [1, 8]; defaults to 1 when not configured (0xFFFFFFFF). */
            uint32_t retryCnt;        /* Maximum number of retransmissions. Range: 0 to 7. Default: 7. */
            uint32_t retryInterval;   /* Retransmission interval, range is 5 to 24, defaults to 20 (corresponding to 4.096*2^20 us). */
            uint8_t tc;               /* Traffic class (QoS), range is 0 to 255, defaults to 132. */
            uint8_t sl;               /* Service level (QoS), range is 0 to 7, defaults to 4. */
            uint32_t qpThreshold;     /* Minimum data volume per QP (B) in the multi-QP scenario. */
            uint32_t cqAttrFlags;     /* CQ attribute flags, used to configure the flags of ibv_cq_init_attr_ex. Default: 0.
                                         Note: NPU NICs do not support this configuration. Whether it takes effect for third-party NICs depends on the capabilities of each NIC. */
            uint16_t* srcPortList;    /* QP source port number list, used for RoCE network hash-based traffic distribution. NULL means not configured.
                                         A field added in ABI v4. HCOMM sets it to NULL when lower-version callers do not set it.
                                         The array length must be equal to queueNum. The i-th QP uses srcPortList[i % array length] as the UDP source port number.
                                         When a channel is created through HcclChannelAcquire, HCOMM automatically fills this field based on the environment variable
                                         MultiQpSrcPort.cfg configuration file pointed to by HCCL_RDMA_QP_PORT_CONFIG_PATH.
                                         When exchangeAllMems is true (that is, in one-sided communication scenario), this field does not take effect (udpSport is set to 0). */
             uint32_t sqDepth;            /* SQ queue depth, must be configured in pair with scqDepth (configuring only one of them returns a parameter error). 0/0xffffffff indicates not configured; default values vary by scenario when not configured: 1024 in the host scenario, 2048 in the device scenario (AICPU_TS RoCE), and this value also constrains the RQ depth in the host scenario.
                                          The valid range for explicit configuration is [64, 32K] and is 2^n (the host scenario upper limit depends on NIC specifications, validated against maxQpWr); when both sides are explicitly configured, scqDepth >= sqDepth is required, otherwise a parameter error is returned. */
             uint32_t scqDepth;           /* CQ queue depth, constraining the send/receive CQ in the host scenario and only the send CQ in the device scenario; must be configured in pair with sqDepth (configuring only one of them returns a parameter error). 0/0xffffffff indicates not configured; default values vary by scenario when not configured: 65535 in the host scenario (not 2^n, cannot be explicitly configured), 2048 in the device scenario (AICPU_TS RoCE).
                                         The valid range for explicit configuration is [64, 32K] and is 2^n (the host scenario upper limit depends on NIC specifications, validated against maxCqe); when both sides are explicitly configured, it must not be less than sqDepth (insufficient CQ entries cause runtime CQ overrun). */
        } roceAttr;
        struct {
            uint32_t qos;             /* HCCS QoS */
        } hccsAttr;
        struct {
            uint32_t sqDepth;         /* UB queue depth. 0 and 0xffffffff mean using the default value. */
            uint32_t scqDepth;        /* UB SCQ queue depth, 0 and 0xffffffff indicate using the default value; when a valid value is set, JFC creates it in exclusive mode; value range is [64, 32768] in the HOST scenario, [64, 16384] in the AI CPU scenario, and [64, 32768] in the AIV scenario. */
        } ubAttr;
        struct {
            uint8_t pathMode;         /* UB_MEM access path mode, value range: 0, 1, 2, and 0xFF (default value is 0; 0xFF is treated as 0 when configured). 0: automatic mode (single path preferred, multi-path used if unavailable), 1: forced single-path mode, 2: forced multi-path mode. */
        } ubMemAttr;
    };
    uint32_t qos;             /* Channel QoS (decoupled from the protocol; in collective communication scenarios, it usually comes from the communicator hcclQos). Value range: [0, 7], or 0xFFFFFFFF meaning not configured.
                                 When not configured: RoCE does not rewrite roceAttr.sl/tc; the internal default QoS (4) is used for UB-type protocols. */
    const char *channelName;  /* Channel service matching identifier, which must be the same on both ends; NULL indicates an anonymous channel. */
                              /* If there are multiple channel descriptors with the same remoteEndpoint, port, and other fields, their channelName must be different. */
} HcommChannelDesc;
```
