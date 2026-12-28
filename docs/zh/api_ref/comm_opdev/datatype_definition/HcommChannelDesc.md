# HcommChannelDesc

## 功能说明

定义组件间通道参数。

## 定义原型

```c
typedef struct {
    CommAbiHeader header;             /* ABI头部，包含版本等信息 */
    EndpointDesc remoteEndpoint;      /* 远端网络设备端侧描述 */
    uint32_t notifyNum;               /* channel上使用的同步信号数量 */

    // exchangeAllMems = True时不需要配置memHandle
    bool exchangeAllMems;             /* 表示是否交换本地网络设备端注册的内存信息 */
    HcommMemHandle *memHandles;       /* 注册到通信域的待交换内存句柄，exchangeAllMems为True时无效 */
    uint32_t memHandleNum;            /* 注册到通信域的待交换内存句柄数量，exchangeAllMems为True时无效 */
    HcommSocket socket;               /* Socket句柄 */
    HcommSocketRole role;             /* 本端角色（SERVER或CLIENT） */
    uint16_t port;                    /* Socket监听指定端口*/
    union {
        uint8_t raws[128];            /* 通用缓存 */
        struct {
            uint32_t queueNum;        /* QP数量，取值范围：[1,32]，建议配置范围：[1,8]。
                                         未配置（0xFFFFFFFF）时按1处理。
                                         host侧RoCE网卡在queueNum为1时，QP数量以RoCE网卡支持的总线数量为准 */
            uint32_t retryCnt;        /* 最大重传次数，范围为0~7，默认为7 */
            uint32_t retryInterval;   /* 重传间隔，范围为5~24，默认为20（对应时间4.096*2^20us） */
            uint8_t tc;               /* 流量类别（QoS），范围为0~255，默认为132 */
            uint8_t sl;               /* 服务等级（QoS），范围为0~7，默认为4 */
            uint32_t qpThreshold;     /* 多QP场景下，每个QP最小数据量（B） */
            uint32_t cqAttrFlags;     /* CQ属性标志位，用于配置ibv_cq_init_attr_ex的flags标志位，默认0。
                                         备注：NPU网卡不支持该配置；第三方网卡场景下是否有效，与各自网卡能力相关 */
            uint16_t* srcPortList;    /* QP源端口号列表，用于RoCE网络哈希分流。NULL表示不配置。
                                         ABI v4新增字段，低版本调用方未设置时HCOMM置NULL
                                         数组长度需等于queueNum，第i个QP使用srcPortList[i % 数组长度]作为UDP源端口号。
                                         当通过HcclChannelAcquire创建通道时，HCOMM根据环境变量
                                         HCCL_RDMA_QP_PORT_CONFIG_PATH指向的MultiQpSrcPort.cfg配置文件自动填充此字段。
                                         exchangeAllMems为true时（即单边通信场景）此字段不生效（udpSport置0）。 */
             uint32_t sqDepth;            /* SQ队列深度，须与scqDepth成对配置（仅配置其一返回参数错误）。0/0xffffffff表示未配置；未配置默认值分场景：host场景默认1024，device场景（AICPU_TS RoCE）默认2048，host场景下该值同时约束RQ深度。
                                          显式配置有效范围[64, 32K]且为2^n（host场景上限按网卡规格maxQpWr校验）；双边显式配置时要求scqDepth >= sqDepth，否则返回参数错误。 */
             uint32_t scqDepth;           /* CQ队列深度，host场景约束发送/接收CQ，device场景仅约束发送CQ；须与sqDepth成对配置（仅配置其一返回参数错误）。0/0xffffffff表示未配置；未配置默认值分场景：host场景默认65535（非2^n，不可显式配置），device场景（AICPU_TS RoCE）默认2048。
                                         显式配置有效范围[64, 32K]且为2^n（host场景上限按网卡规格maxCqe校验）；双边显式配置时须不小于sqDepth（CQ条目数不足会导致运行期CQ overrun）。 */
        } roceAttr;
        struct {
            uint32_t qos;             /* HCCS QoS */
        } hccsAttr;
        struct {
            uint32_t sqDepth;         /* UB队列深度，0和0xffffffff表示使用默认值 */
            uint32_t scqDepth;        /* UB SCQ队列深度，0和0xffffffff表示使用默认值；有效值时JFC以独占模式创建；HOST场景取值范围[64, 32768]，AI CPU场景[64, 16384]，AIV场景[64, 32768] */
        } ubAttr;
        struct {
            uint8_t pathMode;         /* UB_MEM访问路径模式，取值范围：0、1、2和0xFF（默认值为0，配置为0xFF时按照0处理）。0：自动模式（优先单路径，若无则使用多路径），1：强制单路径模式，2：强制多路径模式 */
        } ubMemAttr;
    };
    uint32_t qos;             /* 通道 QoS（与协议解耦；集合通信场景通常来自通信域 hcclQos）；取值范围：[0, 7]，或 0xFFFFFFFF 表示未配置。
                                 未配置时：RoCE 不改写 roceAttr.sl/tc；UB 类协议由内部默认 QoS（4）决定。 */
    const char *channelName;  /* channel业务匹配标识，两端需相同；NULL表示匿名channel。
                                 非NULL时最大长度为HCOMM_CHANNEL_NAME_MAX_LEN = 191字节（不含字符串终止符'\0'） */
                              /* 如果有多个channel描述符，描述符的remoteEndpoint、port等字段相同，它们的channelName必须不同 */
    CommAddr remoteCtrlPlaneAddr; /* 远端控制面地址，ABI v5新增；未配置时为COMM_ADDR_TYPE_RESERVED。
                                     仅当header.version不小于HCOMM_CHANNEL_VERSION_FIVE（通过HcommChannelDescInit初始化或显式设置header.version）时生效；
                                     低版本描述符中该字段按COMM_ADDR_TYPE_RESERVED处理 */
} HcommChannelDesc;
```
