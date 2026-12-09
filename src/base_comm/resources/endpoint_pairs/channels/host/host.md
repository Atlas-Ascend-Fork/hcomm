# host 模块代码解析

## 功能描述

host模块是HCOMM基础通信层（`src/base_comm`）的 **Host CPU侧通道实现**，位于`src/base_comm/resources/endpoint_pairs/channels/host/`，负责在Host CPU上建立RoCE（RDMA over Converged Ethernet）与URMA（Unified Remote Memory Access）通道，并向通道框架提供读写、通知与完成等待能力。

**分侧职责**

- 本模块仅运行在Host侧，由CPU执行；Device侧通道实现位于同级的`aicpu/`、`aiv/`等目录，不在本模块范围内。
- RoCE通道基于verbs接口（`ibv_post_send`/`ibv_poll_cq`）完成数据面搬运；QP的创建、改配与QoS设置由HCCP RA（RDMA Agent）接口完成。
- URMA通道基于URMA jetty完成数据面搬运，建链与远端内存查询复用`UbMemTransport`。

**使用场景**

- 上层通过`CommEngine = COMM_ENGINE_CPU`创建通道时，由`Channel::CreateChannel`按远端协议分派（源码：`src/base_comm/resources/endpoint_pairs/channels/channel.cc:461-487`）：`COMM_PROTOCOL_ROCE`创建`HostCpuRoceChannel`，`COMM_PROTOCOL_UB_CTP`/`COMM_PROTOCOL_UBC_TP`创建`HostCpuUrmaChannel`。
- 通信域管理、算子与通信库通过`Channel`虚接口发起建链（`Init`/`GetStatus`）和数据面操作（`Write`/`Read`/`WriteWithNotify`/`WriteReduceWithNotify`/`NotifyRecord`/`NotifyWait`/`ChannelFence`/`ChannelDrain`）。
- HIXL等需要交换全部用户内存的场景通过`channelDesc.exchangeAllMems = true`使用RoCE通道，此时本端内存句柄从Endpoint全量获取。

**与周边模块的关系**

- 依赖Endpoint：`CpuRoceEndpoint::GetCapabilities`提供`maxMsgSize`/`lbMax`（源码：`src/base_comm/resources/endpoints/cpu_roce_endpoint.cc:164-191`，能力最终来自`RaRdevGetAttr`）。
- 依赖Socket与SocketMgr：建链阶段交换QP、内存、notify描述，并完成QP改配后的同步握手。
- 依赖HCCP RA：`RaCreateCompChannel`、`HrtRaCreateQpWithCq`、`RaSetQpAttrQos`、`RaSetQpAttrTimeout`、`RaSetQpAttrRetryCnt`、`RaGetQpAttr`、`RaTypicalQpModify`、`RaSetQpLbValue`、`HrtRaQpConnectAsync`。
- 依赖verbs与URMA：RoCE数据面使用`ibv_post_send`/`ibv_poll_cq`；URMA数据面使用`HrtUrmaPostJettySendWr`/`HrtUrmaPollJfc`。
- 被调用：`Channel::CreateChannel`由通道处理流程调用（源码：`src/base_comm/resources/endpoint_pairs/channels/channel_process.cc:105`）；`SetDfxCallback`由C API适配层调用（源码：`src/base_comm/primitives/api_c_adpt/cpu_primitives_c_adpt.cc:913`）。

**核心能力**

1. 建立Host RoCE通道并推进建链状态机（socket状态、能力协商、QP创建、信息交换、QP改配）。
2. 按QP-first两级切片实现`Write`/`Read`：先按QP划分数据，再按硬件单WR上限逐片单次下发。
3. 实现`WriteWithNotify`：每个QP的尾片使用`IBV_WR_RDMA_WRITE_WITH_IMM`，保证对端每个QP收到一个通知。
4. 实现`WriteReduceWithNotify`：QP-first两级切片并按元素大小对齐，尾片通过hns驱动扩展接口`ibv_ext_post_send`下发inline-reduce WR，同时携带notify。
5. 实现`NotifyRecord`/`NotifyWait`：原生模式基于DPU notify id与CQE的`imm_data`完成通知记录与等待；Hybrid模式基于对端notify内存轮询。
6. 实现`ChannelFence`/`ChannelDrain`：按`wqeNums_`等待尾片CQE。
7. 支持混合模式（Hybrid）：与`TransportIbverbs`通过`RoCECapability`协商，切换为Notify内存轮询语义。
8. 实现Host URMA通道的`Write`/`Read`/`ChannelFence`/`ChannelDrain`与按URMA单WR上限切片。
9. 通过`DpuNotifyManager`位图池化分配/回收DPU notify id。
10. 通过`SetDfxCallback`/`ReportDfxTaskEnd`上报数据面任务耗时。

## 目录描述

**目录树**

```text
host/
├── CMakeLists.txt                     # 源文件清单与 include 目录配置
├── exchange_data_format.h             # Hybrid 能力协商结构（RoCECapability）与交换数据格式
├── exchange_rdma_conn_dto.h           # QP 属性交换 DTO（qpn/psn/gid/feature）
├── host_cpu_roce_channel.h            # Host RoCE 通道类声明
├── host_cpu_roce_channel.cc           # RoCE 建链、数据面、通知、DFX 实现
├── host_rdma_connection.h             # 单 QP 连接类声明（QP 属性、RoceAttr）
├── host_rdma_connection.cc            # QP 创建/改配/销毁与远端 QP 属性交换
├── host_cpu_urma_channel.h            # Host URMA 通道类声明
├── host_cpu_urma_channel.cc           # URMA 建链、jetty 读写、完成等待
└── dpu_notify/
    ├── dpu_notify_manager.h           # DPU notify id 位图管理器声明
    └── dpu_notify_manager.cc          # notify id 分配/回收实现
```

**文件间关系表**

| 文件 | 功能 | 依赖关系 |
|------|------|---------|
| `host_cpu_roce_channel.h/.cc` | Host RoCE通道：建链状态机、QP管理、数据面读写、通知、Fence/Drain、DFX | 依赖`host_rdma_connection.h`管理每QP连接；依赖`exchange_data_format.h`的`RoCECapability`完成Hybrid协商；依赖`exchange_rdma_conn_dto.h`交换QP属性；依赖`dpu_notify/dpu_notify_manager.h`分配notify id |
| `host_rdma_connection.h/.cc` | 单QP连接：创建comp channel/CQ/QP、设置QoS/重试、交换与改配QP属性、销毁QP | 依赖HCCP RA接口；依赖`exchange_rdma_conn_dto.h`的`ExchangeRdmaConnDto`序列化远端QP属性 |
| `host_cpu_urma_channel.h/.cc` | Host URMA通道：UB连接构建、jetty读写切片、JFC完成等待 | 依赖`HostUbConnection`（`host_ub_connection.h`）与`UbMemTransport`；依赖`devBaseAttr_`的单WR上限 |
| `dpu_notify/dpu_notify_manager.h/.cc` | DPU notify id位图池：批量申请/回收 | 被`HostCpuRoceChannel`通过`GetDpuNotifyManager()`使用；实例由`NotifyMgrProc`持有（源码：`src/base_comm/resources/comm_engine_res/notify_mgr_proc.h:40`） |
| `exchange_data_format.h` | Hybrid能力协商与交换数据格式定义 | 被`host_cpu_roce_channel.cc`引用；字段布局需与对端`TransportIbverbs`保持一致 |
| `exchange_rdma_conn_dto.h` | QP属性交换DTO | 被`host_rdma_connection.cc`序列化/反序列化 |

**组件交互图**

```mermaid
graph TB
    subgraph 外部调用者
        CP[ChannelProcess]
        CA[CPU C API Adapter]
    end

    subgraph host模块
        HR[HostCpuRoceChannel]
        HC[HostRdmaConnection]
        HU[HostCpuUrmaChannel]
        DN[DpuNotifyManager]
    end

    subgraph 外部组件
        EP[CpuRoceEndpoint]
        SK[Socket / SocketMgr]
        RA[HCCP RA]
        VB[verbs ibv_post_send / ibv_poll_cq]
        UR[URMA jetty / jfc]
        UB[UbMemTransport / HostUbConnection]
    end

    CP -->|Channel::CreateChannel| HR
    CP -->|Channel::CreateChannel| HU
    CA -->|SetDfxCallback / 数据面接口| HR
    HR -->|GetCapabilities| EP
    HR -->|Send / Recv| SK
    HR -->|CreateQp / ModifyQp| HC
    HC -->|RaCreateCompChannel / HrtRaCreateQpWithCq / RaTypicalQpModify| RA
    HR -->|ibv_post_send / ibv_poll_cq| VB
    HR -->|AllocNotifyIds / FreeNotifyIds| DN
    HU -->|HrtUrmaPostJettySendWr / HrtUrmaPollJfc| UR
    HU -->|GetRemoteMems / GetRemoteSeg| UB
```

## 流程描述

### 通道创建与初始化（`Channel::Init`）

`Channel::Init`是基类提供的模板方法，按固定顺序调用子类覆写点（源码：`src/base_comm/resources/endpoint_pairs/channels/channel.cc:122-140`）。Host RoCE与URMA通道均复用该流程，差异在各覆写点内。

```mermaid
sequenceDiagram
    participant CF as ChannelFactory
    participant CH as Channel
    participant HR as HostCpuRoceChannel
    participant EP as CpuRoceEndpoint
    participant SM as SocketMgr
    participant HC as HostRdmaConnection
    participant DN as DpuNotifyManager

    CF->>CH: CreateChannel(COMM_ENGINE_CPU, 远端协议)
    CH->>HR: 构造 HostCpuRoceChannel
    CF->>CH: Init()
    CH->>CH: hrtGetDevice / hrtGetDevicePhyIdByIndex
    CH->>HR: ParseInputParam()
    HR->>HR: 收集 localRmaBuffers_
    HR->>EP: GetCapabilities(caps)
    Note right of HR: 保存 maxMsgSize_/lbMax_
    CH->>HR: StartListen()
    CH->>HR: BuildSocket()
    HR->>SM: GetSocket(socketConfig)
    CH->>HR: BuildConnection()
    loop queueNum 或 lbMax_ 次
        HR->>HC: 构造并 Init()
    end
    Note right of HR: wqeNums_.resize(connNum_, 0)
    CH->>HR: BuildNotify()
    HR->>DN: AllocNotifyIds(local_.notifyNum)
    CH->>HR: BuildBuffer()
    Note right of HR: bufferNum_ = localRmaBuffers_.size()
```

`HostCpuUrmaChannel`在同一模板下的差异：`BuildConnection`初始化URMA函数库、查询`HccpRaGetDevBaseAttr`、按`UB_CTP`/`UBC_TP`创建`HostUbConnection`；`BuildBuffer`创建`UbMemTransport`（源码：`src/base_comm/resources/endpoint_pairs/channels/host/host_cpu_urma_channel.cc:60-128`）。

### RoCE建链状态推进（`HostCpuRoceChannel::GetStatus`）

建链由调用方轮询`GetStatus`推进；每次调用推进**一个阶段**：`INIT` 阶段会在**同一次调用内**先检查 socket 状态、再完成能力交换并推进到 `CAP_EXCHANGED`（socket 未就绪时原地保持 `INIT`，下一轮重试），建 QP 仍在下一轮；`DATA_EXCHANGE` 会在同一次调用内经 `QP_MODIFIED` 直接推进到 `CONN_OK`。能力交换、信息交换与 `SyncAfterModifyQp` 返回 `HCCL_E_AGAIN` 时原地保持当前状态、下一轮重试；建 QP 内部仍把 `E_AGAIN` 吞成 `SUCCESS`（源码：`src/base_comm/resources/endpoint_pairs/channels/host/host_cpu_roce_channel.cc:375-443`）。

```mermaid
sequenceDiagram
    participant UP as 上层调用者
    participant HR as HostCpuRoceChannel
    participant HC as HostRdmaConnection
    participant SK as Socket
    participant RA as HCCP RA

    UP->>HR: GetStatus()
    alt rdmaStatus_ = INIT
        HR->>SK: CheckSocketStatus()
        Note right of HR: socket 未就绪则原地保持 INIT，下一轮重试；socket TIMEOUT 时返回 HCCL_E_ROCE_CONNECT，通道状态转为 FAILED，不再重试
        HR->>SK: ExchangeCapability()
        Note right of HR: socket 就绪时同轮完成能力交换并置 CAP_EXCHANGED；魔数不匹配则回退原生模式，commStack=IBVERBS 则进入 Hybrid
    else rdmaStatus_ = SOCKET_OK（能力交换失败后的重试入口）
        HR->>SK: ExchangeCapability()
        Note right of HR: 仅重试能力交换，不再做 socket 检查（守卫只在 INIT 首入执行）
    else rdmaStatus_ = CAP_EXCHANGED
        HR->>HC: CreateQp()
        HC->>RA: RaCreateCompChannel / HrtRaCreateQpWithCq / RaSetQpAttr*
    else rdmaStatus_ = QP_CREATED
        alt isHybridMode_
            HR->>HR: ExchangeDataHybird()
        else 原生模式
            HR->>SK: Send/Recv QP、buffer、notify 信息
        end
    else rdmaStatus_ = DATA_EXCHANGE
        alt isHybridMode_
            HR->>HR: ConnectSingleQpHybrid()
        else 原生模式
            HR->>HC: ParseRmtExchangeDto / ModifyQp()
        end
        HR->>SK: SyncAfterModifyQp()
        alt 原生模式
            HR->>RA: IbvPostRecv() × SEND_RQE_COUNT
        end
    end
    HR-->>UP: ChannelStatus::READY
```

**关键分支**

- 原生模式交换数据包长度上限`MAX_EXCHANGE_DATA_SIZE = 64MB`，对端声明为0或超限时返回`HCCL_E_PARA`（源码：`src/base_comm/resources/endpoint_pairs/channels/channel.h:231、src/base_comm/resources/endpoint_pairs/channels/step_transfer.cc:98-101`）。
- 对端buffer数量上限`MAX_BUFFER_NUM`，超限返回`HCCL_E_PARA`（源码：`src/base_comm/resources/endpoint_pairs/channels/host/host_cpu_roce_channel.cc:1198-1199`）。
- 两端`connNum_`、`queueNum`必须一致，否则返回`HCCL_E_ROCE_CONNECT`（源码：`src/base_comm/resources/endpoint_pairs/channels/host/host_cpu_roce_channel.cc:1230-1242`）。

### QP-first两级切片读写（`Write`/`Read`/`WriteWithNotify`）

数据面入口统一走`PostRdmaOpAllQps`，第一级按QP划分数据，第二级在每个QP内按硬件单WR上限逐片单次下发（源码：`src/base_comm/resources/endpoint_pairs/channels/host/host_cpu_roce_channel.cc:829-879`、`881-957`）。

```mermaid
sequenceDiagram
    participant UP as 上层调用者
    participant HR as HostCpuRoceChannel
    participant AQ as PostRdmaOpAllQps
    participant OP as PostRdmaMemOp
    participant PS as PostAndCheckSend
    participant VB as ibv_post_send
    participant CQ as sendCq

    UP->>HR: Write / Read / WriteWithNotify
    alt len==0 且入口为 Write/Read
        HR-->>UP: 直接返回成功（不 post、不产生 CQE、不清 fenceFlag_）
    else 非 0 长度
        HR->>AQ: PostRdmaOpAllQps(caller, opcode, localAddr, remoteAddr, len, immData)
        AQ->>AQ: qpInfos = GetQpInfos()
        AQ->>AQ: FindLocalBuffer / FindRemoteBuffer（整段一次，得到 lkey/rmtIdx）
        AQ->>AQ: chunkSizePerQp = max(qpThreshold, ceil(len/qpNum))
        loop 每个 QP
            AQ->>OP: PostRdmaMemOp(qpRef, 本 QP 的 [offset, chunkLen), lkey, rmtIdx)
            OP->>OP: sliceSize = maxMsgSize_
            loop 每个 WR 片
                OP->>PS: PostAndCheckSend(signaled = isTail)
                PS->>VB: ibv_post_send
                alt isTail
                    PS->>PS: wqeNums_[qpIdx]++
                end
            end
        end
        AQ->>AQ: fenceFlag_ = false
    end
```

**切片与标志规则**

- 第一级：`chunkSizePerQp = max(qpThreshold, ceil(len/qpNum))`；分配不到数据的QP仍需下发一个空WR，保证每个QP都有CQE（源码：`src/base_comm/resources/endpoint_pairs/channels/host/host_cpu_roce_channel.cc:850-852`）。整段`[localAddr, len)`/`[remoteAddr, len)`的`FindLocalBuffer`/`FindRemoteBuffer`在切片前一次性完成（源码：`src/base_comm/resources/endpoint_pairs/channels/host/host_cpu_roce_channel.cc:841-846`）。
- 第二级：`wrNum = (len == 0) ? 1 : DivCeil(len, maxMsgSize_)`；尾片使用入口传入的`opcode`，中间片统一为普通`IBV_WR_RDMA_WRITE`/`IBV_WR_RDMA_READ`（源码：`src/base_comm/resources/endpoint_pairs/channels/host/host_cpu_roce_channel.cc:905-951`）。
- 标志位：尾片固定`IBV_SEND_SIGNALED`（产生CQE）；`FENCE`规则：多WR（`len > maxMsgSize_`）时尾片置`IBV_SEND_FENCE`；强制保序（`fenceFlag_ == true`，`ChannelFence`后首个操作）时，单WR的唯一片、多WR的首片额外置`IBV_SEND_FENCE`；中间片无标志（源码：`src/base_comm/resources/endpoint_pairs/channels/host/host_cpu_roce_channel.cc:916-925`）。
- CQE契约：只有尾片产生CQE，`PostAndCheckSend`仅在`signaled == true`时累加`wqeNums_`（源码：`src/base_comm/resources/endpoint_pairs/channels/host/host_cpu_roce_channel.cc:790-827`）。
- `len == 0`：通道已初始化（`maxMsgSize_`非0）时`Write`/`Read`直接返回成功，不产生WR/CQE，也不清`fenceFlag_`；上限为0时返回`HCCL_E_INTERNAL`（源码：`src/base_comm/resources/endpoint_pairs/channels/host/host_cpu_roce_channel.cc:965`、`:981`）；`WriteWithNotify`的`len == 0`仍按每QP空WR下发。
- `imm_data`编码（仅原生模式的notify WR）：`WriteWithNotify`/`WriteReduceWithNotify`/`NotifyRecord`在原生模式下携带的notify WR直接用原始`dpuNotifyId`作为`imm_data`；仅`WriteReduceWithNotify`的尾片在原始值上置bit24表示record语义（源码：`src/base_comm/resources/endpoint_pairs/channels/host/host_cpu_roce_channel.cc:1903`）。`NotifyWait`原生模式仅比较低24bit（忽略bit24与驱动高位）。Hybrid模式的`NotifyRecord`/`WriteWithNotify`走内存语义（普通`IBV_WR_RDMA_WRITE`写对端notify内存），不携带immediate。

### inline-reduce 写（`WriteReduceWithNotify`）

`WriteReduceWithNotify`在QP-first两级切片的基础上做元素对齐，并通过hns驱动扩展接口`ibv_ext_post_send`下发带inline-reduce属性的WR（源码：`src/base_comm/resources/endpoint_pairs/channels/host/host_cpu_roce_channel.cc:1957-2083`）。

```mermaid
sequenceDiagram
    participant UP as 上层调用者
    participant HR as HostCpuRoceChannel
    participant PR as PrepareReduceWrResource
    participant PS as PostAndCheckSendExt
    participant VB as ibv_ext_post_send

    UP->>HR: WriteReduceWithNotify(dst, src, len, dataType, reduceOp, remoteNotifyIdx)
    HR->>HR: 校验指针/建链状态/Hybrid/reduce 映射与 len（len == 0 或 len % elemSize != 0 返回 HCCL_E_PARA）
    HR->>HR: FindLocalBuffer 与 FindRemoteBuffer 整段预校验
    HR->>HR: chunkSizePerQp = max(qpThreshold, ceil(len/qpNum))，按元素上取整
    loop 每个 QP
        alt 本 QP 无数据
            HR->>HR: 复用 PostRdmaMemOp 下发空 WRITE_WITH_IMM（仅传 notify）
        else 有数据
            loop 本 QP 内按 maxReduceChunk 切片
                HR->>PR: PrepareReduceWrResource(..., withNotify = isTail)
                HR->>PS: PostAndCheckSendExt(...)
                PS->>VB: ibv_ext_post_send(qp, wr, extAttr{reduce_op, reduce_type})
                PS->>PS: wqeNums_[qpIdx]++（仅尾片置 SIGNALED）
            end
        end
    end
    HR-->>UP: HCCL_SUCCESS（失败时整任务上报一次 DFX 并返回错误）
```

**inline-reduce 规则**

- 切片：第一级每QP承担`max(qpThreshold, ceil(len/qpNum))`字节，并按`elemSize`上取整到元素边界，保证各QP容量之和覆盖全部`len`（源码：`src/base_comm/resources/endpoint_pairs/channels/host/host_cpu_roce_channel.cc:2085-2087`）；第二级在本QP内按`maxReduceChunk = (maxMsgSize_ / elemSize) * elemSize`切片（源码：`...:1916`）。
- opcode：中间片为`IBV_WR_RDMA_WRITE`，尾片为`IBV_WR_RDMA_WRITE_WITH_IMM`，两者的bit8同时置inline-reduce语义位；`reduce_op`/`reduce_type`经`ibv_post_send_ext_attr`传入驱动（源码：`...:1881-1907`、`...:2113-2175`）。
- 完成标志：仅尾片（`withNotify == true`）置`IBV_SEND_SIGNALED | IBV_SEND_FENCE`并计入`wqeNums_`，中间片无完成标志、不计入，保证`wqeNums_`与CQE数一致（源码：`...:1898`、`...:2169-2173`）。
- 不可重放：只要已有WR成功下发，后续`HCCL_E_AGAIN`统一转为`HCCL_E_NETWORK`，避免上层重放导致同一区间重复规约与重复递增notify（源码：`...:2099-2104`）。
- 驱动依赖：`ibv_ext_post_send`按`libhrn5.so`懒加载（`RTLD_NOW | RTLD_GLOBAL`），库缺失时返回`HCCL_E_NOT_SUPPORT`（源码：`...:84-105`）。

### 通知记录与等待（`NotifyRecord`/`NotifyWait`）

```mermaid
sequenceDiagram
    participant UP as 上层调用者
    participant HR as HostCpuRoceChannel
    participant VB as ibv_post_send
    participant RCQ as recvCq
    participant DFX as dfxCallback_

    UP->>HR: NotifyRecord(remoteNotifyIdx)
    alt isHybridMode_
        HR->>HR: BuildNotifyWrHybird()
    else 原生模式
        HR->>HR: PrepareNotifyWrResource()
        Note right of HR: 每 QP 一条 length=0 的 WRITE_WITH_IMM，imm_data=dpuNotifyId
    end
    loop 每个 QP
        HR->>VB: ibv_post_send(qp, wr)
        alt ret == ENOMEM
            HR-->>UP: HCCL_E_AGAIN
        else ret != 0
            HR->>DFX: ReportDfxTaskEnd(failed=true)
            HR-->>UP: HCCL_E_NETWORK
        else 成功
            HR->>HR: wqeNums_[qpIdx]++
        end
    end
    HR->>DFX: ReportDfxTaskEnd(success)

    UP->>HR: NotifyWait(localNotifyIdx, timeout)
    alt isHybridMode_
        HR->>HR: NotifyWaitHybrid()
        Note right of HR: 原子轮询 localMemMsg_ 的 notify 值，默认 30s
    else 原生模式
        loop 每个 QP
            HR->>RCQ: ibv_poll_cq(recvCq, 1)
            Note right of HR: 校验 wc.status，且 (wc.imm_data & 0xffffff) == (dpuNotifyId & 0xffffff)
        end
        HR->>VB: IbvPostRecv() 补充 RQE
    end
```

- 原生模式下`NotifyRecord`的WR为`IBV_WR_RDMA_WRITE_WITH_IMM`，`send_flags = IBV_SEND_SIGNALED`、`length = 0`，`imm_data`为远端DPU notify id原始值（源码：`src/base_comm/resources/endpoint_pairs/channels/host/host_cpu_roce_channel.cc:505-559`（`NotifyRecord`本体）、原生模式 WR 构造见 `...:1800-1841`（`PrepareNotifyWrResource`））。Hybrid模式下`NotifyRecord`由`...:1497-1513，WR 构造 1501-1510`（`BuildNotifyWrHybird`）构造普通`IBV_WR_RDMA_WRITE`写入对端notify内存（长度取自`localMemMsg_[NOTIFY_SRC_MEM]`，非0），不携带immediate。
- `NotifyWait`原生模式按QP轮询`recvCq`，CQE的`imm_data`低24bit必须等于`dpuNotifyId`的低24bit（`(wc.imm_data & 0xffffff) == (dpuNotifyId & 0xffffff)`，忽略bit24 record标志与驱动高位）；超时时间在`timeout > 5`时减5秒；中止标志（`IsCpuAbortFlagSet`）置位时提前返回`HCCL_E_SUSPENDING`，不再等超时（源码：`src/base_comm/resources/endpoint_pairs/channels/host/host_cpu_roce_channel.cc:562-675`）。

### 完成等待（`ChannelFence`/`ChannelDrain`）

```mermaid
sequenceDiagram
    participant UP as 上层调用者
    participant HR as HostCpuRoceChannel
    participant WQ as WaitForWqeCompletion
    participant PQ as WaitForSingleQpWqeCompletion
    participant VB as ibv_poll_cq

    UP->>HR: ChannelFence() / ChannelDrain()
    HR->>HR: 加 sendCq_mutex
    HR->>WQ: WaitForWqeCompletion()
    alt 所有 wqeNums_[i] == 0
        WQ-->>HR: 直接返回成功
    else 存在未完成尾片
        loop 每个 QP
            WQ->>PQ: WaitForSingleQpWqeCompletion(qpInfo, i, timeoutMs)
            PQ->>VB: ibv_poll_cq(sendCq, wqeNums_[i])
            alt wc.status != IBV_WC_SUCCESS
                PQ-->>HR: HCCL_E_NETWORK
            else actualNum > 0
                PQ->>PQ: wqeNums_[i] -= actualNum
            else 超时
                PQ-->>HR: HCCL_E_TIMEOUT
            end
        end
    end
    HR->>HR: ChannelFence 成功时置 fenceFlag_ = true
```

- `ChannelDrain`只等待并返回`WaitForWqeCompletion`的结果（源码：`src/base_comm/resources/endpoint_pairs/channels/host/host_cpu_roce_channel.cc:971-983`）。
- `WaitForWqeCompletion`的超时取`ExecTimeOut`减5秒；`WaitForSingleQpWqeCompletion`在中止标志（`IsCpuAbortFlagSet`）置位时提前返回`HCCL_E_SUSPENDING`（源码：`src/base_comm/resources/endpoint_pairs/channels/host/host_cpu_roce_channel.cc:2236-2237`、`:2253-2258`）。

### Hybrid模式建链与数据面

```mermaid
sequenceDiagram
    participant HR as HostCpuRoceChannel
    participant SK as Socket
    participant RA as HCCP RA
    participant TB as TransportIbverbs

    HR->>SK: Send(RoCECapability)
    SK->>TB: 转发能力信息
    TB-->>SK: 远端 RoCECapability
    SK-->>HR: Recv(recvCap)
    alt 魔数不匹配
        HR->>HR: isHybridMode_ = false，回退原生模式
    else commStack = COMM_STACK_TRANSPORT_IBVERBS
        HR->>HR: isHybridMode_ = true
    end
    HR->>RA: RegisterUserMemHybird() / CreateNotify*Hybird()
    HR->>SK: Send/Recv exchangeDataForSend_/ForRecv_
    HR->>RA: HrtRaQpConnectAsync(QP[0])
    Note right of HR: 轮询 QP 状态，最长 120s
    HR->>HR: WriteWithNotifyHybrid()
    Note right of HR: QP[0] 上一条 data WR + 一条 notify WR，wqeNums_[0] += 2
    HR->>HR: NotifyWaitHybrid()
    Note right of HR: 原子轮询 notify 内存，默认 30s
```

- 能力协商结构`RoCECapability`使用魔数`EXCHANGE_DATA_MAGIC = 0x48434C52`、版本`ROCE_CAPABILITY_VERSION = 1`（源码：`src/base_comm/resources/endpoint_pairs/channels/host/exchange_data_format.h:22-24`、`45-125`）。
- Hybrid模式仅使用`connections_[0]`（单QP）；`WriteWithNotifyHybrid`一次下发data+notify两条WR（源码：`src/base_comm/resources/endpoint_pairs/channels/host/host_cpu_roce_channel.cc:1516-1591`）。

### URMA数据面（`HostCpuUrmaChannel::Write`/`Read`）

```mermaid
sequenceDiagram
    participant UP as 上层调用者
    participant HU as HostCpuUrmaChannel
    participant JW as UrmaPostJettySendWr
    participant UT as UbMemTransport
    participant UJ as urma jetty / jfc

    UP->>HU: Write / Read
    HU->>JW: UrmaPostJettySendWr(opcode, dst, src, len)
    JW->>JW: maxJettyWrDataLen = WRITE ? maxWriteSize : maxReadSize
    JW->>JW: GetSplitNum(len, maxJettyWrDataLen)
    JW->>UT: GetRemoteSeg(dst 或 src, len)
    loop 每个切片
        JW->>UJ: HrtUrmaPostJettySendWr(jetty, wr)
        Note right of JW: fenceFlag_=true 时所有切片 STRONG_ORDER+fence；最后一片固定 complete_enable=1、place_order=STRONG_ORDER
    end
    JW->>HU: wqeNum_++
    UP->>HU: ChannelFence() / ChannelDrain()
    HU->>UJ: HrtUrmaPollJfc(jfc, wqeNum_) 直到 wqeNum_ == 0 或超时
```

- URMA切片上限来自`devBaseAttr_.maxWriteSize`/`maxReadSize`；`len == 0`或上限为0返回`HCCL_E_PARA`（源码：`src/base_comm/resources/endpoint_pairs/channels/host/host_cpu_urma_channel.cc:255-268`）。
- `ChannelFence`在`wqeNum_ == 0`时直接返回成功，否则等待完成后置`fenceFlag_ = true`（源码：`src/base_comm/resources/endpoint_pairs/channels/host/host_cpu_urma_channel.cc:172-189`）。
- URMA数据面只使用`connections_[0]`的jetty与CQ（源码：`src/base_comm/resources/endpoint_pairs/channels/host/host_cpu_urma_channel.cc:203-244`、`312-358`）。

### DPU notify id分配与回收（`DpuNotifyManager`）

```mermaid
sequenceDiagram
    participant HR as HostCpuRoceChannel
    participant DN as DpuNotifyManager
    participant BM as notifyIdBitMap

    HR->>DN: AllocNotifyIds(notifyNum)
    DN->>DN: 加 mtxAlloc_
    loop notifyNum 次
        DN->>BM: AllocSingleNotifyId()
        Note right of BM: 逐字节查 freeBit，置位后更新 freeBit
    end
    alt 位图耗尽
        DN->>DN: FreeNotifyIds(已申请数量)
        DN-->>HR: HCCL_E_MEMORY
    else 成功
        DN-->>HR: 返回 notifyIds
    end
    HR->>DN: FreeNotifyIds(notifyNum, notifyIds)
    DN->>DN: 加 mtxFree_ 并逐位清零
```

## 数据描述

**核心类图**

```mermaid
classDiagram
    class Channel {
        +Init() HcclResult
        +GetStatus() ChannelStatus
        +GetRemoteMems(uint32_t*, CommMem**, char***) HcclResult
        +Write(void*, const void*, uint64_t) HcclResult
        +Read(void*, const void*, uint64_t) HcclResult
        +WriteWithNotify(void*, const void*, uint64_t, uint32_t) HcclResult
        +WriteReduceWithNotify(void*, const void*, uint64_t, HcclDataType, HcclReduceOp, uint32_t) HcclResult
        +NotifyRecord(uint32_t) HcclResult
        +NotifyWait(uint32_t, uint32_t) HcclResult
        +ChannelFence() HcclResult
        +ChannelDrain() HcclResult
        #local_ ChannelLocal
        #remote_ ChannelRemote
    }

    class HostCpuRoceChannel {
        -vector~HostRdmaConnection~ connections_
        -vector~LocalRdmaRmaBuffer~ localRmaBuffers_
        -vector~RemoteRdmaRmaBuffer~ rmtRmaBuffers_
        -vector~uint32_t~ localDpuNotifyIds_
        -vector~uint32_t~ remoteDpuNotifyIds_
        -vector~int~ wqeNums_
        -uint64_t maxMsgSize_
        -uint32_t lbMax_
        -bool fenceFlag_
        -bool isHybridMode_
        +Write() HcclResult
        +Read() HcclResult
        +WriteWithNotify() HcclResult
        +WriteReduceWithNotify() HcclResult
        +NotifyRecord() HcclResult
        +NotifyWait() HcclResult
        +ChannelFence() HcclResult
        +ChannelDrain() HcclResult
        -PostRdmaOpAllQps() HcclResult
        -PostRdmaMemOp(PostRdmaOpCtx) HcclResult
        -PrepareReduceWrResource() HcclResult
        -PostReduceOp(ReduceOpCtx) HcclResult
        -PostAndCheckSend() HcclResult
        -PostAndCheckSendExt() HcclResult
        -WaitForWqeCompletion() HcclResult
    }

    class HostRdmaConnection {
        -QpInfo qpInfo_
        -RoceAttr roceAttr_
        -RdmaConnStatus rdmaConnStatus_
        +Init() HcclResult
        +CreateQp() HcclResult
        +ModifyQp() HcclResult
        +GetExchangeDto() HcclResult
        +ParseRmtExchangeDto() HcclResult
    }

    class HostCpuUrmaChannel {
        -UbMemTransport memTransport_
        -vector~HostUbConnection~ connections_
        -urma_jetty_t jetty_
        -urma_jfc_t jfc_
        -uint32_t wqeNum_
        -bool fenceFlag_
        +Write() HcclResult
        +Read() HcclResult
        +ChannelFence() HcclResult
        +ChannelDrain() HcclResult
        -UrmaPostJettySendWr() HcclResult
        -WaitForWqeCompletion() HcclResult
    }

    class DpuNotifyManager {
        -vector~unsigned char~ notifyIdBitMap
        -vector~uint32_t~ freeBit
        -uint32_t byteSize
        +AllocNotifyIds(uint32_t, vector~uint32_t~&) HcclResult
        +FreeNotifyIds(uint32_t, vector~uint32_t~&) HcclResult
    }

    class CpuRoceEndpoint {
        +GetCapabilities(Capabilities&) HcclResult
    }

    class Socket {
        +Send(void*, uint64_t) bool
        +Recv(void*, uint64_t) bool
    }

    class HCCP_RA {
        +RaCreateCompChannel()
        +HrtRaCreateQpWithCq()
        +RaTypicalQpModify()
        +RaGetQpAttr()
    }

    class Verbs {
        +ibv_post_send()
        +ibv_poll_cq()
    }

    class URMA {
        +HrtUrmaPostJettySendWr()
        +HrtUrmaPollJfc()
    }

    Channel <|-- HostCpuRoceChannel
    Channel <|-- HostCpuUrmaChannel
    HostCpuRoceChannel o-- HostRdmaConnection : 每个 QP 一个连接
    HostCpuRoceChannel ..> CpuRoceEndpoint : GetCapabilities 查询单 WR 上限
    HostCpuRoceChannel ..> DpuNotifyManager : AllocNotifyIds / FreeNotifyIds
    HostCpuRoceChannel ..> Socket : 建链交换数据
    HostCpuRoceChannel ..> Verbs : 数据面 post/poll
    HostRdmaConnection ..> HCCP_RA : QP 创建/改配/查询
    HostCpuUrmaChannel ..> URMA : jetty 下发与 JFC 轮询
```

**关键数据结构**

| 结构 | 位置 | 说明 |
|------|------|------|
| `Hccl::QpInfo` | `src/legacy/ascend950/unified_platform/external_system/orion_adapter_hccp.h:156` | QP句柄、CQ、QP属性与QoS字段；Host RoCE通道的数据面寻址与轮询依据 |
| `HostRdmaConnection::QpAttrDto` | `src/base_comm/resources/endpoint_pairs/channels/host/host_rdma_connection.h:29-42` | 交换用的QP属性：`qpn`/`psn`/`gid_idx`/`gid`/`feature`；`IsValid`要求`qpn`与`psn`非`UINT32_MAX` |
| `HostRdmaConnection::RoceAttr` | `src/base_comm/resources/endpoint_pairs/channels/host/host_rdma_connection.h:44-52` | 通道级RoCE配置：`queueNum`/`retryCnt`/`retryInterval`/`tc`/`sl`/`sqDepth`/`scqDepth` |
| `RoCECapability` | `src/base_comm/resources/endpoint_pairs/channels/host/exchange_data_format.h:45-125` | Hybrid能力协商结构：魔数、版本、`commStack`、`syncMode`、`nicDeploy`；`__attribute__((packed))`保证跨模块二进制兼容 |
| `ExchangeRdmaConnDto` | `src/base_comm/resources/endpoint_pairs/channels/host/exchange_rdma_conn_dto.h:20-41` | QP属性序列化DTO：`qpn_`/`psn_`/`gid_idx_`/`gid_`/`feature_` |
| `ExchangeDataFmt` | `src/base_comm/resources/endpoint_pairs/channels/host/exchange_data_format.h:127-133` | 基础交换格式：`qpn`/`psn`/`gid`/`gidIdx` |
| `ChannelLocal` / `ChannelRemote` | `src/base_comm/resources/endpoint_pairs/channels/channel.h:109-164` | 通道本端/对端端点、socket、notify、远端内存缓存 |
| `hccl::MemMsg` | `src/legacy/ascend910/platform/inc/private_types.h:23-43` | Hybrid交换数据成员：描述远端buffer与notify的`addr`/`len`/`lkey`/`notifyId` |

## 接口描述

**对外接口总表**

| 接口 | 所属类或头文件 | 调用方 | 一句话功能 |
|------|----------------|--------|-----------|
| `Channel::CreateChannel` | `../channel.cc` | 通道处理流程 | 按引擎与远端协议创建Host RoCE/URMA通道 |
| `HostCpuRoceChannel::GetStatus` | `host_cpu_roce_channel.h` | 通道框架/上层 | 推进并查询RoCE建链状态 |
| `HostCpuRoceChannel::Write` | `host_cpu_roce_channel.h` | 上层通信库 | QP-first两级切片写 |
| `HostCpuRoceChannel::Read` | `host_cpu_roce_channel.h` | 上层通信库 | QP-first两级切片读 |
| `HostCpuRoceChannel::WriteWithNotify` | `host_cpu_roce_channel.h` | 上层通信库 | 写数据并在每QP尾片携带立即数通知 |
| `HostCpuRoceChannel::WriteReduceWithNotify` | `host_cpu_roce_channel.h` | 上层通信库 | 写数据并在每QP尾片携带立即数通知，对端按inline-reduce累加 |
| `HostCpuRoceChannel::NotifyRecord` | `host_cpu_roce_channel.h` | 上层通信库 | 向对端记录DPU notify |
| `HostCpuRoceChannel::NotifyWait` | `host_cpu_roce_channel.h` | 上层通信库 | 等待本地DPU notify |
| `HostCpuRoceChannel::ChannelFence`/`ChannelDrain` | `host_cpu_roce_channel.h` | 上层通信库 | 等待已计数尾片CQE |
| `HostCpuRoceChannel::GetRemoteMems` | `host_cpu_roce_channel.h` | 通道框架/上层 | 查询对端内存缓存 |
| `HostCpuRoceChannel::SetDfxCallback` | `host_cpu_roce_channel.h` | C API适配层 | 注册数据面耗时回调 |
| `HostCpuUrmaChannel::Write`/`Read` | `host_cpu_urma_channel.h` | 上层通信库 | URMA jetty读写 |
| `HostCpuUrmaChannel::ChannelFence`/`ChannelDrain` | `host_cpu_urma_channel.h` | 上层通信库 | 等待URMA JFC完成 |
| `DpuNotifyManager::AllocNotifyIds`/`FreeNotifyIds` | `dpu_notify/dpu_notify_manager.h` | Host RoCE通道 | DPU notify id批量分配/回收 |

### HostCpuRoceChannel

| 接口 | 类型 | 参数 | 返回值 | 功能说明 |
|------|------|------|--------|---------|
| `GetStatus` | 公有（对外） | 无 | `ChannelStatus` | 将`GetStatus(ChannelStatus&)`的内部错误码转为通道状态；`FAILED`用于异常 |
| `GetStatus(ChannelStatus&)` | 公有（对外） | [out] `status` | `HcclResult` | 建链状态机入口，按`rdmaStatus_`推进一个阶段（`INIT` 阶段内含 socket 检查与能力交换两小步）并返回当前通道状态 |
| `Read` | 公有（对外） | [out] `dst`、[in] `src`、[in] `len` | `HcclResult` | `len==0`且通道已初始化时直接成功（上限为0返回`HCCL_E_INTERNAL`）；否则按`maxMsgSize_`两级切片下发READ |
| `Write` | 公有（对外） | [in] `dst`、[in] `src`、[in] `len` | `HcclResult` | `len==0`且通道已初始化时直接成功（上限为0返回`HCCL_E_INTERNAL`）；否则按`maxMsgSize_`两级切片下发WRITE |
| `WriteWithNotify` | 公有（对外） | [in] `dst`、[in] `src`、[in] `len`、[in] `remoteNotifyIdx` | `HcclResult` | 每QP尾片使用`WRITE_WITH_IMM`；`len==0`且`src`/`dst`非空时按每QP空WR下发（空指针返回`HCCL_E_PTR`） |
| `WriteReduceWithNotify` | 公有（对外） | [in] `dst`、[in] `src`、[in] `len`、[in] `dataType`、[in] `reduceOp`、[in] `remoteNotifyIdx` | `HcclResult` | QP-first两级切片并按元素对齐，尾片经`ibv_ext_post_send`下发inline-reduce WR并携带notify；分配不到数据的QP复用`PostRdmaMemOp`下发空`WRITE_WITH_IMM`（仅传notify），整段`len==0`返回`HCCL_E_PARA`；Hybrid模式、参数映射失败、`len % elemSize != 0`分别返回`HCCL_E_NOT_SUPPORT`/`HCCL_E_PARA` |
| `NotifyRecord` | 公有（对外） | [in] `remoteNotifyIdx` | `HcclResult` | 原生模式每QP下发length=0的`WRITE_WITH_IMM`；Hybrid模式每QP下发`RDMA_WRITE`（长度取`NOTIFY_SRC_MEM`）；`ENOMEM`返回`HCCL_E_AGAIN` |
| `NotifyWait` | 公有（对外） | [in] `localNotifyIdx`、[in] `timeout` | `HcclResult` | 原生模式轮询`recvCq`校验`imm_data`；Hybrid模式委托`NotifyWaitHybrid` |
| `ChannelFence` | 公有（对外） | 无 | `HcclResult` | 等待尾片CQE，成功后置`fenceFlag_ = true` |
| `ChannelDrain` | 公有（对外） | 无 | `HcclResult` | 等待尾片CQE，不修改`fenceFlag_` |
| `GetNotifyNum` | 公有（对外） | [out] `notifyNum` | `HcclResult` | 返回`local_.notifyNum` |
| `GetRemoteMems` | 公有（对外） | [out] `memNum`、[out] `remoteMem`、[out] `memInfos` | `HcclResult` | 通过`RemoteMemCache`查询对端内存并缓存 |
| `Clean`/`Resume` | 公有（对外） | 无 | `HcclResult` | 当前为空实现，直接返回成功 |
| `GetHcclBuffer` | 公有（对外） | [out] `addr`、[out] `size` | `HcclResult` | 返回第0个远端buffer的地址与大小 |
| `GetStatus`/`ProcessStatus`/`Describe` | 公有（对外） | 见上/无 | `HcclResult`/`std::string` | 状态转换、状态判定与调试描述 |
| `SetDfxCallback` | 公有（对外） | [in] `callback` | `HcclResult` | 保存DFX回调，后续`ReportDfxTaskEnd`调用 |
| `PostRdmaOpAllQps` | 私有 | [in] `caller`、`opcode`、`localAddr`、`remoteAddr`、`len`、`immData` | `HcclResult` | 先对整段做`FindLocalBuffer`/`FindRemoteBuffer`，再按QP划分数据并逐QP调用`PostRdmaMemOp` |
| `PostRdmaMemOp` | 私有 | [in] `ctx`（`PostRdmaOpCtx`：caller/opcode/qpRef/地址/len/immData/lkey/rmtIdx） | `HcclResult` | 第二级按`maxMsgSize_`切片并逐WR下发；`qpRef`复用`PostRdmaOpAllQps`已取的QP句柄，`lkey`/`rmtIdx`由整段一次性查找传入 |
| `PostAndCheckSend` | 私有 | [in] `qp`、`qpIdx`、`caller`、`wr`、`signaled` | `HcclResult` | 封装`ibv_post_send`；仅在`signaled`为true时累加`wqeNums_` |
| `PrepareReduceWrResource` | 私有 | [in] `dst`、`src`、`len`、`withNotify`、`dpuNotifyId`、`lkey`、`rmtIdx`、[out] `reduceWr` | `HcclResult` | 构造inline-reduce WR：尾片（`withNotify`）用`WRITE_WITH_IMM`并编码notify imm且置`SIGNALED\|FENCE`；中间片为普通`WRITE`、无完成标志 |
| `PostReduceOp` | 私有 | [in] `ctx`（`ReduceOpCtx`：caller/qpRef/地址/len/elemSize/reduce映射/notifyId/lkey/rmtIdx/anyPosted） | `HcclResult` | 在单QP内按`maxReduceChunk`元素对齐切片并逐WR通过`PostAndCheckSendExt`下发；`elemSize==0`前置校验 |
| `PostAndCheckSendExt` | 私有 | [in] `qp`、`qpIdx`、`caller`、`wr`、`attr`（`PostExtAttr`：`reduceOp`/`reduceType`/`signaled`） | `HcclResult` | 按 `PostExtAttr` 携带 inline-reduce 属性经 `ExtPostSend` 下发；`ENOMEM`→`HCCL_E_AGAIN`，其他失败→`HCCL_E_NETWORK`；仅在 `attr.signaled` 为 true（尾片）时累加 `wqeNums_` |
| `ExtPostSend` | 私有 | [in] `qp`、`wr`、`mappedReduceOp`、`mappedReduceType`；[out] `badWr`、`driverRet` | `HcclResult` | 懒加载 `ibv_ext_post_send` 并携带 `ibv_post_send_ext_attr` 下发；符号不可用返回 `HCCL_E_NOT_SUPPORT`，驱动原始返回值经 `driverRet` 透传；抽为成员函数便于 UT 打桩 |
| `BuildRdmaWr` | 私有 | [in] `caller`、`opcode`、`localAddr`、`remoteAddr`、`len`、`localKey`、`rmtIdx`、`sendFlags`、`immData`、[out] `wr`、[out] `sg` | 无 | 填充单个`ibv_send_wr`与`ibv_sge` |
| `WaitForWqeCompletion`/`WaitForSingleQpWqeCompletion` | 私有 | 见实现 | `HcclResult` | 按`wqeNums_`轮询每个QP的`sendCq` |
| `FindLocalBuffer` | 私有 | [in] `addr`、`len`、[out] `buffer`（`std::shared_ptr<Hccl::LocalRdmaRmaBuffer>`） | `HcclResult` | 经`local_.epPtr->FindLocalBuffer`查询endpoint本地注册账本，定位整段覆盖`[addr, addr+len)`的注册内存；未注册/已注销返回`HCCL_E_NOT_FOUND`，建链后新注册内存对已建channel立即可见 |
| `FindRemoteBuffer` | 私有 | [in] `addr`、`len`、[out] `targetIdx` | `HcclResult` | 在`rmtRmaBuffers_`中定位整段地址范围，未命中返回`HCCL_E_NOT_FOUND` |
| `IbvPostRecv` | 私有 | 无 | `HcclResult` | 为每个QP补充一个128B的`ibv_post_recv` |

### HostRdmaConnection

| 接口 | 类型 | 参数 | 返回值 | 功能说明 |
|------|------|------|--------|---------|
| `Init` | 公有 | 无 | `HcclResult` | 校验设备类型并确定QP模式；状态从`CLOSED`进入`INIT` |
| `CreateQp` | 公有 | 无 | `HcclResult` | 创建comp channel、CQ、QP并设置QoS/超时/重试；状态进入`QP_CREATED` |
| `GetExchangeDto` | 公有 | [out] `serial` | `HcclResult` | 读取本地QP属性并序列化为`ExchangeRdmaConnDto` |
| `ParseRmtExchangeDto` | 公有 | [in] `rmtDto` | `HcclResult` | 解析对端QP属性到`rmtQpAttr_` |
| `ModifyQp` | 公有 | 无 | `HcclResult` | 调用`RaTypicalQpModify`完成QP改配；必要时设置`RaSetQpLbValue` |
| `GetQpInfo`/`SetLbValue`/`SetUdpSport`/`SetRoceAttr`/`GetRoceAttr` | 公有 | 见头文件 | 引用/无 | 纯参数存取与配置设置（从略） |
| `Describe` | 公有 | 无 | `std::string` | 输出连接状态描述 |

### HostCpuUrmaChannel

| 接口 | 类型 | 参数 | 返回值 | 功能说明 |
|------|------|------|--------|---------|
| `Write` | 公有（对外） | [in] `dst`（远端目的）、[in] `src`（本端源）、[in] `len` | `HcclResult` | 调用`UrmaPostJettySendWr`按单WR上限切片下发WRITE |
| `Read` | 公有（对外） | [out] `dst`（本端接收）、[in] `src`（远端源）、[in] `len` | `HcclResult` | 调用`UrmaPostJettySendWr`按单WR上限切片下发READ |
| `ChannelFence` | 公有（对外） | 无 | `HcclResult` | `wqeNum_==0`直接成功；否则等待完成并置`fenceFlag_ = true` |
| `ChannelDrain` | 公有（对外） | 无 | `HcclResult` | 等待所有URMA完成 |
| `GetRemoteMems` | 公有（对外） | [out] `memNum`、`remoteMem`、`memInfos` | `HcclResult` | 委托`UbMemTransport::GetRemoteMems` |
| `GetStatus` | 公有（对外） | 无 | `ChannelStatus` | 由`UbMemTransport`状态转换 |
| `Clean`/`Resume` | 公有（对外） | 无 | `HcclResult` | 未覆写，继承基类`Channel`默认实现，返回`HCCL_E_NOT_SUPPORT` |
| `GetNotifyNum` | 公有（对外） | [out] `notifyNum` | `HcclResult` | 当前未使用，返回成功 |
| `UrmaPostJettySendWr` | 私有 | [in] `opcode`、`dst`、`src`、`len` | `HcclResult` | 构造URMA WR并按`devBaseAttr_`上限切片下发 |
| `GetSplitNum` | 私有 | [in] `len`、`maxJettyWrDataLen`、[out] `splitNum` | `HcclResult` | `len==0`或上限为0返回`HCCL_E_PARA` |
| `GetLocSeg`/`GetLocalAndRemoteSeg` | 私有 | 见实现 | `HcclResult` | 在本地/远端buffer中定位URMA target segment |
| `WaitForWqeCompletion` | 私有 | 无 | `HcclResult` | 轮询JFC，校验WR状态并扣减`wqeNum_` |

### DpuNotifyManager

| 接口 | 类型 | 参数 | 返回值 | 功能说明 |
|------|------|------|--------|---------|
| `AllocNotifyIds` | 公有 | [in] `notifyNum`、[out] `notifyIds` | `HcclResult` | 批量分配notify id；位图耗尽时回滚已申请并返回`HCCL_E_MEMORY` |
| `FreeNotifyIds` | 公有 | [in] `notifyNum`、[in] `notifyIds` | `HcclResult` | 批量回收notify id；数量超过`notifyIds`长度返回`HCCL_E_PARA` |

## 使用限制

**支持的场景**

| 场景 | 引擎 | 协议 | 通道实现 | 说明 |
|------|------|------|---------|------|
| Host RoCE原生模式 | `COMM_ENGINE_CPU` | `COMM_PROTOCOL_ROCE` | `HostCpuRoceChannel` | 基于verbs的QP读写，支持多QP |
| Host RoCE全内存交换 | `COMM_ENGINE_CPU` | `COMM_PROTOCOL_ROCE` | `HostCpuRoceChannel` | `exchangeAllMems = true`时从Endpoint获取全部内存句柄 |
| Host RoCE Hybrid模式 | `COMM_ENGINE_CPU` | `COMM_PROTOCOL_ROCE` | `HostCpuRoceChannel` | 与`TransportIbverbs`协商，单QP，Notify内存轮询 |
| Host URMA | `COMM_ENGINE_CPU` | `COMM_PROTOCOL_UB_CTP`/`COMM_PROTOCOL_UBC_TP` | `HostCpuUrmaChannel` | 单连接jetty读写 |
| Device侧通道 | `COMM_ENGINE_AICPU`/`COMM_ENGINE_AIV`等 | 见各协议 | 不在本模块 | 位于同级`aicpu/`、`aiv/`目录 |

**RoCE 端口绑定**

`exchangeAllMems = false` 时，Host RoCE 通道使用 `/etc/hcomm.cfg` 中的以下可选列表，键名后缀为物理设备 ID。每个列表最多 32 项，以逗号分隔，从 QP 0 起独立循环使用；首次成功读取后按设备缓存。

- `qp_net_port_index_0=0,1`：设备 0 的网络侧 bond 成员端口，索引从 0 开始，支持的端口由网卡驱动决定；空列表或未配置时不绑定。
- `qp_bus_port_index_0=0,1`：设备 0 的总线侧端口。`lbMax > 0` 时，使用的端口须小于 `lbMax`，空列表或未配置时按 `qpIndex % lbMax` 轮转；`lbMax = 0` 时跳过总线侧设置。

**规格约束**

1. **单WR上限**：Read/Write/WRITE_WITH_IMM共用`maxMsgSize_`；来自`CpuRoceEndpoint::GetCapabilities`（最终由`RaRdevGetAttr`查询），为0时`ParseInputParam`返回`HCCL_E_PARA`（源码：`src/base_comm/resources/endpoint_pairs/channels/host/host_cpu_roce_channel.cc:252-259`）。
2. **QP数量**：`lbMax_ > 0`且`queueNum == 1`时按`lbMax_`建立连接，否则按`queueNum`建立；`wqeNums_`初始化为`connNum_`个0（源码：`HostCpuRoceChannel::BuildConnection()`）。
3. **第一级切片**：`chunkSizePerQp = max(qpThreshold, ceil(len/qpNum))`，分配到0长度的QP仍下发空WR（源码：`src/base_comm/resources/endpoint_pairs/channels/host/host_cpu_roce_channel.cc:850-852`）；整段`[localAddr, len)`/`[remoteAddr, len)`的`FindLocalBuffer`/`FindRemoteBuffer`在切片前一次性完成（源码：`src/base_comm/resources/endpoint_pairs/channels/host/host_cpu_roce_channel.cc:841-846`），因此`Write`/`Read`/`WriteWithNotify`要求整段落在同一条已注册本地/远端buffer内，跨多条注册记录时返回`HCCL_E_NOT_FOUND`。
4. **第二级切片**：`wrNum = DivCeil(len, maxMsgSize_)`；`len == 0`时`wrNum = 1`（源码：`src/base_comm/resources/endpoint_pairs/channels/host/host_cpu_roce_channel.cc:905`）。
5. **尾片标志**：尾片固定`IBV_SEND_SIGNALED`（产生CQE）；`FENCE`规则：多WR（`len > maxMsgSize_`）时尾片置`IBV_SEND_FENCE`；强制保序时（`fenceFlag_ == true`，`ChannelFence`后首个操作），单WR的唯一片、多WR的首片额外置`IBV_SEND_FENCE`；中间片无标志（源码：`src/base_comm/resources/endpoint_pairs/channels/host/host_cpu_roce_channel.cc:916-925`）。
6. **CQE记账**：`wqeNums_`只统计会产生CQE的尾片WR；`ChannelFence`/`ChannelDrain`按该计数轮询`sendCq`（源码：`src/base_comm/resources/endpoint_pairs/channels/host/host_cpu_roce_channel.cc:790-827`、`:2220-2277`、`:991-1020`）。
7. **零长度语义**：`Write`/`Read`的`len == 0`在通道已初始化（`maxMsgSize_`非0）时为no-op（不post、不产生CQE、不清`fenceFlag_`），上限为0时返回`HCCL_E_INTERNAL`；`WriteWithNotify`的`len == 0`仍按每QP空WR下发；`WriteReduceWithNotify`的`len == 0`视为非法参数返回`HCCL_E_PARA`（源码：`src/base_comm/resources/endpoint_pairs/channels/host/host_cpu_roce_channel.cc:965`、`:981`、`:905`、`:2024`）。
8. **inline-reduce切片**：`elemSize`由`dataType`映射得到，`len % elemSize != 0`返回`HCCL_E_PARA`；第一级每QP字节数按`elemSize`上取整，第二级按`maxReduceChunk = (maxMsgSize_ / elemSize) * elemSize`对齐，保证各QP容量之和覆盖全部`len`（源码：`src/base_comm/resources/endpoint_pairs/channels/host/host_cpu_roce_channel.cc:2024`、`2085-2087`、`1916`）。
9. **inline-reduce完成记账**：仅尾片置`IBV_SEND_SIGNALED | IBV_SEND_FENCE`并计入`wqeNums_`，中间片无完成标志、不计入；`inline-reduce`不可重放，已下发WR后的`E_AGAIN`转为`HCCL_E_NETWORK`（源码：`src/base_comm/resources/endpoint_pairs/channels/host/host_cpu_roce_channel.cc:1898`、`2169-2173`、`2099-2104`）。
10. **交换数据上限**：`MAX_EXCHANGE_DATA_SIZE = 64MB`；对端buffer数量上限为`MAX_BUFFER_NUM`；对端`connNum_`、`queueNum`必须与本端一致（源码：`src/base_comm/resources/endpoint_pairs/channels/channel.h:231、src/base_comm/resources/endpoint_pairs/channels/step_transfer.cc:98-101`、`1198-1199`、`1230-1242`）。
11. **URMA切片**：单WR上限为`devBaseAttr_.maxWriteSize`/`maxReadSize`；`len == 0`或上限为0返回`HCCL_E_PARA`；默认`place_order = RELAX_ORDER`、`fence = 0`，`fenceFlag_ == true`时所有切片`place_order = STRONG_ORDER`、`fence = 1`；最后一片固定`complete_enable = 1`且`place_order = STRONG_ORDER`（源码：`src/base_comm/resources/endpoint_pairs/channels/host/host_cpu_urma_channel.cc:193-268`）。
12. **URMA单连接**：数据面固定使用`connections_[0]`的jetty与CQ（源码：`src/base_comm/resources/endpoint_pairs/channels/host/host_cpu_urma_channel.cc:203-244`、`312-358`）。
13. **Hybrid单QP**：`WriteWithNotifyHybrid`仅使用`qpInfo[0]`，一次下发data+notify两条WR，`wqeNums_[0] += 2`（源码：`src/base_comm/resources/endpoint_pairs/channels/host/host_cpu_roce_channel.cc:1516-1591`）。
14. **通知超时**：原生`NotifyWait`在`timeout > 5`时减5秒；Hybrid默认超时为`DEFAULT_NOTIFY_WAIT_TIMEOUT_S = 30`秒（源码：`src/base_comm/resources/endpoint_pairs/channels/host/host_cpu_roce_channel.cc:45`、`562-675`、`1593-1601`）。
15. **DPU notify池**：`DpuNotifyManager`使用位图管理notify id，分配失败会回滚本次已申请项（源码：`src/base_comm/resources/endpoint_pairs/channels/host/dpu_notify/dpu_notify_manager.cc:53-84`）。

**已知限制**

1. `HostCpuRoceChannel::Clean`/`Resume`当前为空实现（直接返回成功），不支持通道资源清理与恢复（源码：`src/base_comm/resources/endpoint_pairs/channels/host/host_cpu_roce_channel.cc:445-447`）。
2. `HostCpuUrmaChannel`未覆写`Clean`/`Resume`，继承基类`Channel`的默认实现，返回`HCCL_E_NOT_SUPPORT`（源码：`src/base_comm/resources/endpoint_pairs/channels/channel.h:194-195`）。
3. Hybrid模式仅支持单QP，不支持多QP扩展（源码：`src/base_comm/resources/endpoint_pairs/channels/host/host_cpu_roce_channel.cc:1516-1591`）。
4. `Channel`基类声明不支持多线程并发访问，调用方需串行化（源码：`src/base_comm/resources/endpoint_pairs/channels/channel.h:180`）。
5. 逐WR下发引入部分下发失败状态：失败时已下发的WR中仅尾片（置了`IBV_SEND_SIGNALED`）计入`wqeNums_`，中间片无CQE、不计入；剩余分片不再下发、notify可能缺失，需上层按错误路径终止。
6. RoCE建链状态机由调用方轮询`GetStatus`推进，模块内无后台线程代为推进（源码：`src/base_comm/resources/endpoint_pairs/channels/host/host_cpu_roce_channel.cc:375-443`）。
7. `WriteReduceWithNotify`依赖hns驱动ULD扩展库提供`ibv_ext_post_send`（按`libhrn5.so`懒加载），库缺失或符号缺失时返回`HCCL_E_NOT_SUPPORT`；Hybrid模式不支持该接口。该接口为驱动侧确认的独立ABI（4参数、扩展属性1字节），结构体与函数指针统一收敛于`ibv_ext_post_send_abi.h`并以`sizeof`静态断言约束。
8. DFX上`TASK_DPU_WRITE_REDUCE_WITH_NOTIFY`不参与`DpuCommDfx`的W+Notify聚合缓存（`taskPara.Reduce`与`taskPara.DMA`布局不同），入队前会先刷出该通道已缓存的W+Notify，保证任务顺序与实际下发一致（源码：`src/coll_communicator_mgr/dfx/dpu_comm_dfx.cc`）。
