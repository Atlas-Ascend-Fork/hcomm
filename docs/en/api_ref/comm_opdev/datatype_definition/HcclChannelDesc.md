# HcclChannelDesc

<!-- md-trans-meta sourceCommit=e9037473f0725c0ca746e0c10a606f2a668b06f5 translatedAt=2026-12-07T12:21:16.055Z pushedAt=2026-12-18T03:12:45.412Z nl=2 -->

## Description

Defines communication channel parameters.

## Prototype

```c
typedef struct {
    CommAbiHeader header;
    uint32_t remoteRank;              /* Remote rankId */
    CommProtocol channelProtocol;     /* Communication protocol. */
    EndpointDesc localEndpoint;       /* Local network device endpoint description. Supported only on Ascend 950PR&950DT products. */
    EndpointDesc remoteEndpoint;      /* Remote network device endpoint description. Supported only on Ascend 950PR&950DT products. */
    uint32_t notifyNum;               /* Number of synchronization signals used on the channel, ranging from 0 to 64, defaulting to 0. */
    HcclMemHandle *memHandles;        /* Memory handles to be exchanged that are registered to the communicator. Supported only by the AIV engine of Ascend 950PR&950DT products. */
    uint32_t memHandleNum;            /* Number of memory handles to be exchanged that are registered to the communicator. Supported only by the AIV engine of Ascend 950PR&950DT products. */
    union {
        uint8_t raws[128];            /* General-purpose buffer. */
        struct {
            uint32_t queueNum;        /* QP quantity, value range: [1,32], recommended configuration range: [1,8]; defaults to 1 when not configured (0xFFFFFFFF). */
            uint32_t retryCnt;        /* Maximum number of retransmissions, ranging from 0 to 7, defaulting to 7. */
            uint32_t retryInterval;   /* Retransmission interval, ranging from 5 to 24, defaulting to 20 (corresponding to 4.096*2^20 us). */
            uint8_t tc;               /* Traffic class (QoS), ranging from 0 to 255, defaulting to 132. Supported only on Atlas A2 products and Atlas A3 products. */
            uint8_t sl;               /* Service level (QoS), ranging from 0 to 7, defaulting to 4. Supported only on Atlas A2 products and Atlas A3 products. */
        } roceAttr;
        struct {
            uint8_t pathMode;         /* UB_MEM access path mode. Value range: 0, 1, 2, and 0xFF (default value 0; when configured as 0xFF, it is processed as 0). 0: automatic mode (prefer single path; use multi-path if unavailable), 1: forced single-path mode, 2: forced multi-path mode. */
        } ubMemAttr;
    };
} HcclChannelDesc;
```
