# HcclChannelDesc

## 功能说明

定义通信通道参数。

## 定义原型

```c
typedef struct {
    CommAbiHeader header;
    uint32_t remoteRank;              /* 远端rankId */
    CommProtocol channelProtocol;     /* 通信协议 */
    EndpointDesc localEndpoint;       /* 本地网络设备端侧描述 */
    EndpointDesc remoteEndpoint;      /* 远端网络设备端侧描述 */
    uint32_t notifyNum;               /* channel上使用的同步信号数量，范围为0~64，默认为0 */
    HcclMemHandle *memHandles;        /* 注册到通信域的待交换内存句柄 */
    uint32_t memHandleNum;            /* 注册到通信域的待交换内存句柄数量 */
    union {
        uint8_t raws[128];            /* 通用缓存 */
        struct {
            uint32_t queueNum;        /* QP数量，取值范围：[1,32]，建议配置范围：[1,8]。
                                         未配置（0xFFFFFFFF）时按规则（左边优先级最高）取默认值：
                                         配置文件/etc/hcomm.cfg > 环境变量HCCL_RDMA_QP_PORT_CONFIG_PATH > 环境变量HCCL_RDMA_QPS_PER_CONNECTION（默认值为1）。
                                         host侧RoCE网卡在queueNum为1时，QP数量以RoCE网卡支持的总线数量为准 */
            uint32_t retryCnt;        /* 最大重传次数，范围为0~7，默认为7 */
            uint32_t retryInterval;   /* 重传间隔，范围为5~24，默认为20(对应时间4.096*2^20us) */
            uint8_t tc;               /* 流量类别(QoS)，范围为0~255，默认为132, 仅Atlas A2系列产品、Atlas A3系列产品支持 */
            uint8_t sl;               /* 服务等级(QoS)，范围为0~7，默认为4, 仅Atlas A2系列产品、Atlas A3系列产品支持 */
        } roceAttr;
        struct {
            uint8_t pathMode;         /* UB_MEM访问路径模式，取值范围：0、1、2和0xFF(默认值为0，配置为0xFF时按照0处理）。0：自动模式(优先单路径，若无则使用多路径），1：强制单路径模式，2：强制多路径模式 */
        } ubMemAttr;
    };
} HcclChannelDesc;
```

其中localEndpoint、remoteEndpoint仅支持如下产品：
<!-- npu="960" id1 -->
- Ascend 960DT系列产品
<!-- end id1 -->
<!-- npu="950" id2 -->
- Ascend 950PR&950DT系列产品
<!-- end id2 -->

其中memHandles、memHandleNum仅在如下产品的AIV引擎支持：
<!-- npu="960" id3 -->
- Ascend 960DT系列产品
<!-- end id3 -->
<!-- npu="950" id4 -->
- Ascend 950PR&950DT系列产品
<!-- end id4 -->