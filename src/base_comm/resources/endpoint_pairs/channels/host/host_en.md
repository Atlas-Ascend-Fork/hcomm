# host Module Code Analysis

## Feature Description

The host module is the **Host CPU side channel implementation** of the HCOMM base communication layer (`src/base_comm`). It is located in `src/base_comm/resources/endpoint_pairs/channels/host/` and is responsible for establishing RoCE (RDMA over Converged Ethernet) and URMA (Unified Remote Memory Access) channels on the Host CPU, and for providing read, write, notification, and completion-wait capabilities to the channel framework.

**Responsibilities by side**

- This module runs only on the Host side and is executed by the CPU. Device-side channel implementations are located in sibling directories such as `aicpu/` and `aiv/` and are outside the scope of this module.
- The RoCE channel uses the verbs interface (`ibv_post_send`/`ibv_poll_cq`) for data-plane transfer; QP creation, modification, and QoS configuration are performed through HCCP RA (RDMA Agent) interfaces.
- The URMA channel uses URMA jetty for data-plane transfer, and reuses `UbMemTransport` for link establishment and remote memory lookup.

**Usage scenarios**

- When the upper layer creates a channel with `CommEngine = COMM_ENGINE_CPU`, `Channel::CreateChannel` dispatches by remote protocol (source: `Channel::CreateChannel`): `COMM_PROTOCOL_ROCE` creates `HostCpuRoceChannel`, and `COMM_PROTOCOL_UB_CTP`/`COMM_PROTOCOL_UBC_TP` creates `HostCpuUrmaChannel`.
- The communicator manager, operators, and communication libraries initiate link establishment (`Init`/`GetStatus`) and data-plane operations (`Write`/`Read`/`WriteWithNotify`/`WriteReduceWithNotify`/`NotifyRecord`/`NotifyWait`/`ChannelFence`/`ChannelDrain`) through the `Channel` virtual interface.
- Scenarios such as HIXL that need to exchange all user memory use the RoCE channel with `channelDesc.exchangeAllMems = true`; in this case local memory handles are obtained from the Endpoint in full.

**Relationships with surrounding modules**

- Depends on the Endpoint: `CpuRoceEndpoint::GetCapabilities` provides `maxMsgSize`/`lbMax` (source: `CpuRoceEndpoint::GetCapabilities`; the capabilities ultimately come from `RaRdevGetAttr`).
- Depends on Socket and SocketMgr: exchanges QP, memory, and notify descriptions during link establishment, and completes the synchronization handshake after QP modification.
- Depends on HCCP RA: `RaCreateCompChannel`, `HrtRaCreateQpWithCq`, `RaSetQpAttrQos`, `RaSetQpAttrTimeout`, `RaSetQpAttrRetryCnt`, `RaGetQpAttr`, `RaTypicalQpModify`, `RaSetQpLbValue`, `HrtRaQpConnectAsync`.
- Depends on verbs and URMA: the RoCE data plane uses `ibv_post_send`/`ibv_poll_cq`; the URMA data plane uses `HrtUrmaPostJettySendWr`/`HrtUrmaPollJfc`.
- Called by: `Channel::CreateChannel` is invoked by the channel processing flow (source: `ChannelProcess::CreateChannelsLoop`); `SetDfxCallback` is invoked by the C API adapter (source: `HcommThreadRegisterCheckExecStatus`).

**Core capabilities**

1. Establish Host RoCE channels and advance the link-establishment state machine (socket status, capability negotiation, QP creation, information exchange, QP modification).
2. Implement `Write`/`Read` with QP-first two-level slicing: first partition data by QP, then post each hardware single-WR chunk individually.
3. Implement `WriteWithNotify`: the tail slice of each QP uses `IBV_WR_RDMA_WRITE_WITH_IMM`, ensuring that each peer QP receives one notification.
4. Implement `WriteReduceWithNotify`: QP-first two-level slicing aligned to the element size; the tail slice posts an inline-reduce WR through the hns driver extension `ibv_ext_post_send` and carries the notification.
5. Implement `NotifyRecord`/`NotifyWait`: in native mode, record and wait for notifications based on DPU notify IDs and the CQE `imm_data`; in Hybrid mode, poll the peer notify memory.
6. Implement `ChannelFence`/`ChannelDrain`: wait for tail-slice CQEs according to `wqeNums_`.
7. Support Hybrid mode: negotiate with `TransportIbverbs` through `RoCECapability` and switch to the notify-memory polling semantics.
8. Implement `Write`/`Read`/`ChannelFence`/`ChannelDrain` for the Host URMA channel with slicing by the URMA single-WR limit.
9. Allocate and release DPU notify IDs through the bitmap pool in `DpuNotifyManager`.
10. Report data-plane task latency through `SetDfxCallback`/`ReportDfxTaskEnd`.

## Directory Description

**Directory tree**

```text
host/
├── CMakeLists.txt                     # Source file list and include directory configuration
├── exchange_data_format.h             # Hybrid capability negotiation structure (RoCECapability) and exchange data format
├── exchange_rdma_conn_dto.h           # QP attribute exchange DTO (qpn/psn/gid/feature)
├── host_cpu_roce_channel.h            # Host RoCE channel class declaration
├── host_cpu_roce_channel.cc           # RoCE link establishment, data plane, notifications, DFX
├── host_rdma_connection.h             # Single-QP connection class declaration (QP attributes, RoceAttr)
├── host_rdma_connection.cc            # QP creation/modification/destruction and remote QP attribute exchange
├── host_cpu_urma_channel.h            # Host URMA channel class declaration
├── host_cpu_urma_channel.cc           # URMA link establishment, jetty read/write, completion wait
└── dpu_notify/
    ├── dpu_notify_manager.h           # DPU notify ID bitmap manager declaration
    └── dpu_notify_manager.cc          # Notify ID allocation/release implementation
```

**File relationships**

| File | Function | Dependencies |
|------|----------|--------------|
| `host_cpu_roce_channel.h/.cc` | Host RoCE channel: link-establishment state machine, QP management, data-plane read/write, notifications, Fence/Drain, DFX | Depends on `host_rdma_connection.h` for per-QP connections; depends on `RoCECapability` in `exchange_data_format.h` for Hybrid negotiation; depends on `exchange_rdma_conn_dto.h` for QP attribute exchange; depends on `dpu_notify/dpu_notify_manager.h` for notify ID allocation |
| `host_rdma_connection.h/.cc` | Single-QP connection: creates comp channel/CQ/QP, configures QoS/retry, exchanges and modifies QP attributes, destroys QP | Depends on HCCP RA interfaces; depends on `ExchangeRdmaConnDto` in `exchange_rdma_conn_dto.h` to serialize remote QP attributes |
| `host_cpu_urma_channel.h/.cc` | Host URMA channel: UB connection construction, jetty read/write slicing, JFC completion wait | Depends on `HostUbConnection` (`host_ub_connection.h`) and `UbMemTransport`; depends on the single-WR limit in `devBaseAttr_` |
| `dpu_notify/dpu_notify_manager.h/.cc` | DPU notify ID bitmap pool: batch allocation/release | Used by `HostCpuRoceChannel` through `GetDpuNotifyManager()`; the instance is held by `NotifyMgrProc` (source: `NotifyMgrProc`) |
| `exchange_data_format.h` | Hybrid capability negotiation and exchange data format definitions | Referenced by `host_cpu_roce_channel.cc`; the field layout must match the peer `TransportIbverbs` |
| `exchange_rdma_conn_dto.h` | QP attribute exchange DTO | Serialized/deserialized by `host_rdma_connection.cc` |

**Component interaction diagram**

```mermaid
graph TB
    subgraph External Callers
        CP[ChannelProcess]
        CA[CPU C API Adapter]
    end

    subgraph host Module
        HR[HostCpuRoceChannel]
        HC[HostRdmaConnection]
        HU[HostCpuUrmaChannel]
        DN[DpuNotifyManager]
    end

    subgraph External Components
        EP[CpuRoceEndpoint]
        SK[Socket / SocketMgr]
        RA[HCCP RA]
        VB[verbs ibv_post_send / ibv_poll_cq]
        UR[URMA jetty / jfc]
        UB[UbMemTransport / HostUbConnection]
    end

    CP -->|Channel::CreateChannel| HR
    CP -->|Channel::CreateChannel| HU
    CA -->|SetDfxCallback / data-plane interfaces| HR
    HR -->|GetCapabilities| EP
    HR -->|Send / Recv| SK
    HR -->|CreateQp / ModifyQp| HC
    HC -->|RaCreateCompChannel / HrtRaCreateQpWithCq / RaTypicalQpModify| RA
    HR -->|ibv_post_send / ibv_poll_cq| VB
    HR -->|AllocNotifyIds / FreeNotifyIds| DN
    HU -->|HrtUrmaPostJettySendWr / HrtUrmaPollJfc| UR
    HU -->|GetRemoteMems / GetRemoteSeg| UB
```

## Flow Description

### Channel Creation and Initialization (`Channel::Init`)

`Channel::Init` is a template method provided by the base class; it invokes subclass override points in a fixed order (source: `Channel::Init`). Both the Host RoCE and URMA channels reuse this flow, with differences inside the individual override points.

```mermaid
sequenceDiagram
    participant CF as ChannelFactory
    participant CH as Channel
    participant HR as HostCpuRoceChannel
    participant EP as CpuRoceEndpoint
    participant SM as SocketMgr
    participant HC as HostRdmaConnection
    participant DN as DpuNotifyManager

    CF->>CH: CreateChannel(COMM_ENGINE_CPU, remote protocol)
    CH->>HR: Construct HostCpuRoceChannel
    CF->>CH: Init()
    CH->>CH: hrtGetDevice / hrtGetDevicePhyIdByIndex
    CH->>HR: ParseInputParam()
    HR->>HR: Collect localRmaBuffers_
    HR->>EP: GetCapabilities(caps)
    Note right of HR: Save maxMsgSize_/lbMax_
    CH->>HR: StartListen()
    CH->>HR: BuildSocket()
    HR->>SM: GetSocket(socketConfig)
    CH->>HR: BuildConnection()
    loop queueNum or lbMax_ times
        HR->>HC: Construct and Init()
    end
    Note right of HR: wqeNums_.resize(connNum_, 0)
    CH->>HR: BuildNotify()
    HR->>DN: AllocNotifyIds(local_.notifyNum)
    CH->>HR: BuildBuffer()
    Note right of HR: bufferNum_ = localRmaBuffers_.size()
```

The difference of `HostCpuUrmaChannel` under the same template: `BuildConnection` initializes the URMA function library, queries `HccpRaGetDevBaseAttr`, and creates a `HostUbConnection` according to `UB_CTP`/`UBC_TP`; `BuildBuffer` creates `UbMemTransport` (source: `HostCpuUrmaChannel::BuildConnection`/`BuildBuffer`).

### RoCE Link-Establishment State Progression (`HostCpuRoceChannel::GetStatus`)

Link establishment is advanced by the caller polling `GetStatus`. Each call advances **one stage**: within the `INIT` stage the same call first checks the socket status and then completes the capability exchange (advancing to `CAP_EXCHANGED`); if the socket is not ready the state stays at `INIT` and retries on the next call, while QP creation still occupies the following call. `DATA_EXCHANGE` can advance directly to `CONN_OK` through `QP_MODIFIED` within the same call. When the capability exchange, the information exchange, or `SyncAfterModifyQp` returns `HCCL_E_AGAIN`, the state is kept unchanged and retried on the next call; QP creation still turns `E_AGAIN` into `SUCCESS` internally (source: `HostCpuRoceChannel::GetStatus`).

```mermaid
sequenceDiagram
    participant UP as Upper-layer Caller
    participant HR as HostCpuRoceChannel
    participant HC as HostRdmaConnection
    participant SK as Socket
    participant RA as HCCP RA

    UP->>HR: GetStatus()
    alt rdmaStatus_ = INIT
        HR->>SK: CheckSocketStatus()
        Note right of HR: Stay at INIT and retry on the next call when the socket is not ready; on socket TIMEOUT it returns HCCL_E_ROCE_CONNECT and the channel becomes FAILED (no retry)
        HR->>SK: ExchangeCapability()
        Note right of HR: When the socket is ready the same call completes the capability exchange and sets CAP_EXCHANGED; fall back to native mode on magic mismatch, enter Hybrid when commStack=IBVERBS
    else rdmaStatus_ = SOCKET_OK (re-entry after a capability-exchange failure)
        HR->>SK: ExchangeCapability()
        Note right of HR: Retries the capability exchange only; the socket check runs on INIT entry only
    else rdmaStatus_ = CAP_EXCHANGED
        HR->>HC: CreateQp()
        HC->>RA: RaCreateCompChannel / HrtRaCreateQpWithCq / RaSetQpAttr*
    else rdmaStatus_ = QP_CREATED
        alt isHybridMode_
            HR->>HR: ExchangeDataHybird()
        else Native mode
            HR->>SK: Send/Recv QP, buffer, and notify information
        end
    else rdmaStatus_ = DATA_EXCHANGE
        alt isHybridMode_
            HR->>HR: ConnectSingleQpHybrid()
        else Native mode
            HR->>HC: ParseRmtExchangeDto / ModifyQp()
        end
        HR->>SK: SyncAfterModifyQp()
        alt Native mode
            HR->>RA: IbvPostRecv() × SEND_RQE_COUNT
        end
    end
    HR-->>UP: ChannelStatus::READY
```

**Key branches**

- The maximum length of the exchange data packet in native mode is `MAX_EXCHANGE_DATA_SIZE = 64MB`; if the peer declares 0 or an over-limit length, `HCCL_E_PARA` is returned (source: `MAX_EXCHANGE_DATA_SIZE`, `StepTransfer::StepExchange`).
- The maximum number of peer buffers is `MAX_BUFFER_NUM`; exceeding it returns `HCCL_E_PARA` (source: `HostCpuRoceChannel::RmtBufferVecUnpackProc`).
- The `connNum_` and `queueNum` of both ends must match; otherwise `HCCL_E_ROCE_CONNECT` is returned (source: `HostCpuRoceChannel::ConnVecUnpackProc`).

### QP-First Two-Level Sliced Read/Write (`Write`/`Read`/`WriteWithNotify`)

The data-plane entry points all go through `PostRdmaOpAllQps`: it first looks up the whole `[localAddr, len)`/`[remoteAddr, len)` range with `FindLocalBuffer`/`FindRemoteBuffer`, then the first level partitions data by QP, and the second level posts each hardware single-WR chunk individually within each QP (source: `HostCpuRoceChannel::PostRdmaOpAllQps`, `HostCpuRoceChannel::PostRdmaMemOp`).

```mermaid
sequenceDiagram
    participant UP as Upper-layer Caller
    participant HR as HostCpuRoceChannel
    participant AQ as PostRdmaOpAllQps
    participant OP as PostRdmaMemOp
    participant PS as PostAndCheckSend
    participant VB as ibv_post_send
    participant CQ as sendCq

    UP->>HR: Write / Read / WriteWithNotify
    alt len==0 and entry is Write/Read
        HR-->>UP: Return success directly (no post, no CQE, fenceFlag_ unchanged)
    else Non-zero length
        HR->>AQ: PostRdmaOpAllQps(caller, opcode, localAddr, remoteAddr, len, immData)
        AQ->>AQ: qpInfos = GetQpInfos()
        AQ->>AQ: FindLocalBuffer / FindRemoteBuffer (whole range once, yielding lkey/rmtIdx)
        AQ->>AQ: [qpThreshold>0] usedQpNum = min(qpNum, max(1, len/qpThreshold)); chunkSizePerQp = floor(len/usedQpNum); for qpThreshold==0, usedQpNum = qpNum and chunkSizePerQp = ceil(len/qpNum)
        loop Each QP
            AQ->>OP: PostRdmaMemOp(qpRef, [offset, chunkLen) of this QP, lkey, rmtIdx)
            OP->>OP: sliceSize = maxMsgSize_
            loop Each WR slice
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

**Slicing and flag rules**

- First level (with `qpThreshold>0`): `usedQpNum = min(qpNum, max(1, len/qpThreshold))`; the first `usedQpNum-1` QPs each carry `floor(len/usedQpNum)` and the `usedQpNum`-th QP carries the remainder, so when `usedQpNum>1` every data-carrying QP stays at or above `qpThreshold` (with `qpThreshold>len` a single QP carries everything); a QP that receives no data still posts an empty WR so that every QP has a CQE; when `qpThreshold == 0` the split stays `ceil(len/qpNum)` (source: `HostCpuRoceChannel::PostRdmaOpAllQps`). `FindLocalBuffer`/`FindRemoteBuffer` are performed once for the whole `[localAddr, len)`/`[remoteAddr, len)` range before slicing (source: `HostCpuRoceChannel::PostRdmaOpAllQps`).
- Second level: `wrNum = (len == 0) ? 1 : DivCeil(len, maxMsgSize_)`; the tail slice uses the `opcode` passed to the entry point, while intermediate slices uniformly use ordinary `IBV_WR_RDMA_WRITE`/`IBV_WR_RDMA_READ` (source: `HostCpuRoceChannel::PostRdmaMemOp`).
- Flags: the tail slice always uses `IBV_SEND_SIGNALED` (generating a CQE). `FENCE` rule: for multiple WRs (`len > maxMsgSize_`), the tail slice sets `IBV_SEND_FENCE`; when strict ordering is required (`fenceFlag_ == true`, the first operation after `ChannelFence`), the only slice of a single WR or the first slice of multiple WRs additionally sets `IBV_SEND_FENCE`; intermediate slices have no flags (source: `HostCpuRoceChannel::PostRdmaMemOp`).
- CQE contract: only the tail slice generates a CQE, and `PostAndCheckSend` increments `wqeNums_` only when `signaled == true` (source: `HostCpuRoceChannel::PostAndCheckSend`).
- `len == 0`: when the channel is initialized (`maxMsgSize_` non-zero), `Write`/`Read` return success directly without generating WRs/CQEs or clearing `fenceFlag_`; a zero limit returns `HCCL_E_INTERNAL` (source: `HostCpuRoceChannel::Write`, `HostCpuRoceChannel::Read`); for `WriteWithNotify`, `len == 0` still posts an empty WR per QP.
- `imm_data` encoding (native-mode notify WRs only): in native mode, the notify WRs carried by `WriteWithNotify`/`NotifyRecord` use the raw `dpuNotifyId` as `imm_data`; only the tail slice of `WriteReduceWithNotify` sets bit 24 on the raw value to mark the record semantics (source: `HostCpuRoceChannel::PrepareReduceWrResource`). Native-mode `NotifyWait` compares only the low 24 bits (ignoring bit 24 and driver high bits). In Hybrid mode, `NotifyRecord`/`WriteWithNotify` use memory semantics (a plain `IBV_WR_RDMA_WRITE` to the peer notify memory) and carry no immediate.

### Inline-Reduce Write (`WriteReduceWithNotify`)

`WriteReduceWithNotify` extends the QP-first two-level slicing with element alignment and posts inline-reduce WRs through the hns driver extension `ibv_ext_post_send` (source: `HostCpuRoceChannel::WriteReduceWithNotify`/`PostWriteReduceChunks`).

```mermaid
sequenceDiagram
    participant UP as Upper Layer
    participant HR as HostCpuRoceChannel
    participant PR as PrepareReduceWrResource
    participant PS as PostAndCheckSendExt
    participant VB as ibv_ext_post_send

    UP->>HR: WriteReduceWithNotify(dst, src, len, dataType, reduceOp, remoteNotifyIdx)
    HR->>HR: Validate pointers/link status/Hybrid/reduce mapping and len (len == 0 or len % elemSize != 0 returns HCCL_E_PARA)
    HR->>HR: Pre-validate the whole range with FindLocalBuffer and FindRemoteBuffer
    HR->>HR: [qpThreshold>0] usedQpNum = min(qpNum, max(1, units/minElemsPerQp)); chunkElemsPerQp = floor(units/usedQpNum); for qpThreshold==0, usedQpNum = qpNum and chunkElemsPerQp = ceil(units/qpNum)
    loop Each QP
        alt This QP has no data
            HR->>HR: Reuse PostRdmaMemOp to post an empty WRITE_WITH_IMM (notify only)
        else Data present
            loop Slice by maxReduceChunk inside this QP
                HR->>PR: PrepareReduceWrResource(..., withNotify = isTail)
                HR->>PS: PostAndCheckSendExt(...)
                PS->>VB: ibv_ext_post_send(qp, wr, extAttr{reduce_op, reduce_type})
                PS->>PS: wqeNums_[qpIdx]++ (only the tail slice is SIGNALED)
            end
        end
    end
    HR-->>UP: HCCL_SUCCESS (on failure, report DFX once for the whole task and return the error)
```

**Inline-reduce rules**

- Slicing: at the first level the split is computed in element units (with `qpThreshold>0`: `units = len/elemSize`, `minElemsPerQp = ceil(qpThreshold/elemSize)` and `usedQpNum = min(qpNum, max(1, units/minElemsPerQp))`; the first `usedQpNum-1` QPs each carry `floor(units/usedQpNum)` elements and the `usedQpNum`-th QP carries the remainder, so when `usedQpNum>1` every data-carrying QP stays at or above `qpThreshold` (with `qpThreshold>len` a single QP carries everything) and every slice is a whole number of elements) (with `qpThreshold == 0`, `usedQpNum=qpNum` and the split uses `chunkElemsPerQp = max(1, ceil(units/qpNum))` elements: the first `usedQpNum-1` QPs take `min(chunkElemsPerQp*elemSize, len-offset)` each and the `usedQpNum`-th QP takes the remainder) (source: `HostCpuRoceChannel::PostWriteReduceChunks`); at the second level the QP chunk is split by `maxReduceChunk = (maxMsgSize_ / elemSize) * elemSize` (source: `HostCpuRoceChannel::PostReduceOp`).
- Opcode: intermediate slices use `IBV_WR_RDMA_WRITE` and the tail slice uses `IBV_WR_RDMA_WRITE_WITH_IMM`; both set the inline-reduce semantic bit at bit 8, and `reduce_op`/`reduce_type` are passed to the driver through `ibv_post_send_ext_attr` (source: `HostCpuRoceChannel::PrepareReduceWrResource`, `HostCpuRoceChannel::ExtPostSend`/`PostAndCheckSendExt`).
- Completion flags: only the tail slice (`withNotify == true`) sets `IBV_SEND_SIGNALED | IBV_SEND_FENCE` and is counted in `wqeNums_`; intermediate slices carry no completion flag and are not counted, keeping `wqeNums_` consistent with the number of CQEs (source: `HostCpuRoceChannel::PrepareReduceWrResource`, `HostCpuRoceChannel::PostAndCheckSendExt`).
- No replay: once any WR has been posted successfully, a later `HCCL_E_AGAIN` is converted to `HCCL_E_NETWORK` to prevent the upper layer from replaying and reducing the same range twice or incrementing the notify twice (source: `HostCpuRoceChannel::PostWriteReduceChunks`).
- Driver dependency: `ibv_ext_post_send` is lazily loaded from `libhrn5.so` (`RTLD_NOW | RTLD_GLOBAL`); when the library is missing the API returns `HCCL_E_NOT_SUPPORT` (source: `GetIbvExtPostSendFunc`).

### Notification Record and Wait (`NotifyRecord`/`NotifyWait`)

```mermaid
sequenceDiagram
    participant UP as Upper-layer Caller
    participant HR as HostCpuRoceChannel
    participant VB as ibv_post_send
    participant RCQ as recvCq
    participant DFX as dfxCallback_

    UP->>HR: NotifyRecord(remoteNotifyIdx)
    alt isHybridMode_
        HR->>HR: BuildNotifyWrHybird()
    else Native mode
        HR->>HR: PrepareNotifyWrResource()
        Note right of HR: One length=0 WRITE_WITH_IMM per QP, imm_data=dpuNotifyId
    end
    loop Each QP
        HR->>VB: ibv_post_send(qp, wr)
        alt ret == ENOMEM
            HR-->>UP: HCCL_E_AGAIN
        else ret != 0
            HR->>DFX: ReportDfxTaskEnd(failed=true)
            HR-->>UP: HCCL_E_NETWORK
        else Success
            HR->>HR: wqeNums_[qpIdx]++
        end
    end
    HR->>DFX: ReportDfxTaskEnd(success)

    UP->>HR: NotifyWait(localNotifyIdx, timeout)
    alt isHybridMode_
        HR->>HR: NotifyWaitHybrid()
        Note right of HR: Atomically poll the notify value in localMemMsg_, default 30s
    else Native mode
        loop Each QP
            HR->>RCQ: ibv_poll_cq(recvCq, 1)
            Note right of HR: Verify wc.status and (wc.imm_data & 0xffffff) == (dpuNotifyId & 0xffffff)
        end
        HR->>VB: IbvPostRecv() to replenish RQEs
    end
```

- In native mode, the `NotifyRecord` WR is `IBV_WR_RDMA_WRITE_WITH_IMM` with `send_flags = IBV_SEND_SIGNALED` and `length = 0`, and `imm_data` is the raw remote DPU notify ID (source: `HostCpuRoceChannel::NotifyRecord`, `HostCpuRoceChannel::PrepareNotifyWrResource`). In Hybrid mode, `NotifyRecord` builds a plain `IBV_WR_RDMA_WRITE` in `HostCpuRoceChannel::BuildNotifyWrHybird` that writes the peer notify memory (length taken from `localMemMsg_[NOTIFY_SRC_MEM]`, non-zero) and carries no immediate.
- In native mode, `NotifyWait` polls `recvCq` per QP, and the low 24 bits of the CQE `imm_data` must equal the low 24 bits of `dpuNotifyId` (`(wc.imm_data & 0xffffff) == (dpuNotifyId & 0xffffff)`, ignoring bit 24 and driver high bits); the timeout is reduced by 5 seconds when `timeout > 5`; when the abort flag (`IsCpuAbortFlagSet`) is set, it returns `HCCL_E_SUSPENDING` early instead of waiting for the timeout (source: `HostCpuRoceChannel::NotifyWait`).

### Completion Wait (`ChannelFence`/`ChannelDrain`)

```mermaid
sequenceDiagram
    participant UP as Upper-layer Caller
    participant HR as HostCpuRoceChannel
    participant WQ as WaitForWqeCompletion
    participant PQ as WaitForSingleQpWqeCompletion
    participant VB as ibv_poll_cq

    UP->>HR: ChannelFence() / ChannelDrain()
    HR->>HR: Acquire sendCq_mutex
    HR->>WQ: WaitForWqeCompletion()
    alt All wqeNums_[i] == 0
        WQ-->>HR: Return success directly
    else Pending tail slices exist
        loop Each QP
            WQ->>PQ: WaitForSingleQpWqeCompletion(qpInfo, i, timeoutMs)
            PQ->>VB: ibv_poll_cq(sendCq, wqeNums_[i])
            alt wc.status != IBV_WC_SUCCESS
                PQ-->>HR: HCCL_E_NETWORK
            else actualNum > 0
                PQ->>PQ: wqeNums_[i] -= actualNum
            else Timeout
                PQ-->>HR: HCCL_E_TIMEOUT
            end
        end
    end
    HR->>HR: Set fenceFlag_ = true when ChannelFence succeeds
```

- `ChannelDrain` only waits for and returns the result of `WaitForWqeCompletion` (source: `HostCpuRoceChannel::ChannelDrain`).
- The timeout of `WaitForWqeCompletion` is `ExecTimeOut` minus 5 seconds; `WaitForSingleQpWqeCompletion` returns `HCCL_E_SUSPENDING` early when the abort flag (`IsCpuAbortFlagSet`) is set (source: `HostCpuRoceChannel::WaitForWqeCompletion`, `HostCpuRoceChannel::WaitForSingleQpWqeCompletion`).

### Hybrid Mode Link Establishment and Data Plane

```mermaid
sequenceDiagram
    participant HR as HostCpuRoceChannel
    participant SK as Socket
    participant RA as HCCP RA
    participant TB as TransportIbverbs

    HR->>SK: Send(RoCECapability)
    SK->>TB: Forward capability information
    TB-->>SK: Remote RoCECapability
    SK-->>HR: Recv(recvCap)
    alt Magic mismatch
        HR->>HR: isHybridMode_ = false, fall back to native mode
    else commStack = COMM_STACK_TRANSPORT_IBVERBS
        HR->>HR: isHybridMode_ = true
    end
    HR->>RA: RegisterUserMemHybird() / CreateNotify*Hybird()
    HR->>SK: Send/Recv exchangeDataForSend_/ForRecv_
    HR->>RA: HrtRaQpConnectAsync(QP[0])
    Note right of HR: Poll QP status for up to 120s
    HR->>HR: WriteWithNotifyHybrid()
    Note right of HR: One data WR plus one notify WR on QP[0], wqeNums_[0] += 2
    HR->>HR: NotifyWaitHybrid()
    Note right of HR: Atomically poll notify memory, default 30s
```

- The capability negotiation structure `RoCECapability` uses the magic value `EXCHANGE_DATA_MAGIC = 0x48434C52` and version `ROCE_CAPABILITY_VERSION = 1` (source: `EXCHANGE_DATA_MAGIC`/`ROCE_CAPABILITY_VERSION`, `RoCECapability`).
- Hybrid mode uses only `connections_[0]` (single QP); `WriteWithNotifyHybrid` posts two WRs (data + notify) in one call (source: `HostCpuRoceChannel::WriteWithNotifyHybrid`).

### URMA Data Plane (`HostCpuUrmaChannel::Write`/`Read`)

```mermaid
sequenceDiagram
    participant UP as Upper-layer Caller
    participant HU as HostCpuUrmaChannel
    participant JW as UrmaPostJettySendWr
    participant UT as UbMemTransport
    participant UJ as urma jetty / jfc

    UP->>HU: Write / Read
    HU->>JW: UrmaPostJettySendWr(opcode, dst, src, len)
    JW->>JW: maxJettyWrDataLen = WRITE ? maxWriteSize : maxReadSize
    JW->>JW: GetSplitNum(len, maxJettyWrDataLen)
    JW->>UT: GetRemoteSeg(dst or src, len)
    loop Each slice
        JW->>UJ: HrtUrmaPostJettySendWr(jetty, wr)
        Note right of JW: when fenceFlag_=true all slices use STRONG_ORDER+fence; the last slice always sets complete_enable=1 and place_order=STRONG_ORDER
    end
    JW->>HU: wqeNum_++
    UP->>HU: ChannelFence() / ChannelDrain()
    HU->>UJ: HrtUrmaPollJfc(jfc, wqeNum_) until wqeNum_ == 0 or timeout
```

- The URMA slice limit comes from `devBaseAttr_.maxWriteSize`/`maxReadSize`; `len == 0` or a zero limit returns `HCCL_E_PARA` (source: `HostCpuUrmaChannel::GetSplitNum`).
- `ChannelFence` returns success directly when `wqeNum_ == 0`; otherwise it waits for completion and then sets `fenceFlag_ = true` (source: `HostCpuUrmaChannel::ChannelFence`).
- The URMA data plane uses only the jetty and CQ of `connections_[0]` (source: `HostCpuUrmaChannel::UrmaPostJettySendWr`, `HostCpuUrmaChannel::WaitForWqeCompletion`).

### DPU Notify ID Allocation and Release (`DpuNotifyManager`)

```mermaid
sequenceDiagram
    participant HR as HostCpuRoceChannel
    participant DN as DpuNotifyManager
    participant BM as notifyIdBitMap

    HR->>DN: AllocNotifyIds(notifyNum)
    DN->>DN: Acquire mtxAlloc_
    loop notifyNum times
        DN->>BM: AllocSingleNotifyId()
        Note right of BM: Scan freeBit byte by byte, set the bit, then update freeBit
    end
    alt Bitmap exhausted
        DN->>DN: FreeNotifyIds(already allocated count)
        DN-->>HR: HCCL_E_MEMORY
    else Success
        DN-->>HR: Return notifyIds
    end
    HR->>DN: FreeNotifyIds(notifyNum, notifyIds)
    DN->>DN: Acquire mtxFree_ and clear bits one by one
```

## Data Description

**Core class diagram**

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
    HostCpuRoceChannel o-- HostRdmaConnection : one connection per QP
    HostCpuRoceChannel ..> CpuRoceEndpoint : GetCapabilities queries the single-WR limit
    HostCpuRoceChannel ..> DpuNotifyManager : AllocNotifyIds / FreeNotifyIds
    HostCpuRoceChannel ..> Socket : link-establishment data exchange
    HostCpuRoceChannel ..> Verbs : data-plane post/poll
    HostRdmaConnection ..> HCCP_RA : QP creation/modification/query
    HostCpuUrmaChannel ..> URMA : jetty post and JFC polling
```

**Key data structures**

| Structure | Location | Description |
|-----------|----------|-------------|
| `Hccl::QpInfo` | `src/legacy/ascend950/unified_platform/external_system/orion_adapter_hccp.h` | QP handle, CQs, QP attributes, and QoS fields; the basis for data-plane addressing and polling in the Host RoCE channel |
| `HostRdmaConnection::QpAttrDto` | `src/base_comm/resources/endpoint_pairs/channels/host/host_rdma_connection.h` | QP attributes for exchange: `qpn`/`psn`/`gid_idx`/`gid`/`feature`; `IsValid` requires `qpn` and `psn` to be not `UINT32_MAX` |
| `HostRdmaConnection::RoceAttr` | `src/base_comm/resources/endpoint_pairs/channels/host/host_rdma_connection.h` | Channel-level RoCE configuration: `queueNum`/`retryCnt`/`retryInterval`/`tc`/`sl`/`sqDepth`/`scqDepth` |
| `RoCECapability` | `src/base_comm/resources/endpoint_pairs/channels/host/exchange_data_format.h` | Hybrid capability negotiation structure: magic, version, `commStack`, `syncMode`, `nicDeploy`; `__attribute__((packed))` ensures cross-module binary compatibility |
| `ExchangeRdmaConnDto` | `src/base_comm/resources/endpoint_pairs/channels/host/exchange_rdma_conn_dto.h` | QP attribute serialization DTO: `qpn_`/`psn_`/`gid_idx_`/`gid_`/`feature_` |
| `ExchangeDataFmt` | `src/base_comm/resources/endpoint_pairs/channels/host/exchange_data_format.h` | Basic exchange format: `qpn`/`psn`/`gid`/`gidIdx` |
| `ChannelLocal` / `ChannelRemote` | `src/base_comm/resources/endpoint_pairs/channels/channel.h` | Channel local/remote endpoints, socket, notify, and remote memory cache |
| `hccl::MemMsg` | `src/legacy/ascend910/platform/inc/private_types.h` | Hybrid exchange data member: describes the `addr`/`len`/`lkey`/`notifyId` of a remote buffer or notify |

## Interface Description

**External interface summary**

| Interface | Class or Header | Caller | One-line Function |
|-----------|-----------------|--------|-------------------|
| `Channel::CreateChannel` | `src/base_comm/resources/endpoint_pairs/channels/channel.cc` | Channel processing flow | Creates a Host RoCE/URMA channel by engine and remote protocol |
| `HostCpuRoceChannel::GetStatus` | `host_cpu_roce_channel.h` | Channel framework/upper layer | Advances and queries the RoCE link-establishment state |
| `HostCpuRoceChannel::Write` | `host_cpu_roce_channel.h` | Upper-layer communication library | QP-first two-level sliced write |
| `HostCpuRoceChannel::Read` | `host_cpu_roce_channel.h` | Upper-layer communication library | QP-first two-level sliced read |
| `HostCpuRoceChannel::WriteWithNotify` | `host_cpu_roce_channel.h` | Upper-layer communication library | Writes data and carries an immediate notification on each QP tail slice |
| `HostCpuRoceChannel::WriteReduceWithNotify` | `host_cpu_roce_channel.h` | Upper-layer communication library | Writes data with an immediate notification on each QP tail slice while the peer accumulates via inline-reduce |
| `HostCpuRoceChannel::NotifyRecord` | `host_cpu_roce_channel.h` | Upper-layer communication library | Records a DPU notification to the peer |
| `HostCpuRoceChannel::NotifyWait` | `host_cpu_roce_channel.h` | Upper-layer communication library | Waits for a local DPU notification |
| `HostCpuRoceChannel::ChannelFence`/`ChannelDrain` | `host_cpu_roce_channel.h` | Upper-layer communication library | Waits for counted tail-slice CQEs |
| `HostCpuRoceChannel::GetRemoteMems` | `host_cpu_roce_channel.h` | Channel framework/upper layer | Queries the remote memory cache |
| `HostCpuRoceChannel::SetDfxCallback` | `host_cpu_roce_channel.h` | C API adapter | Registers the data-plane duration callback |
| `HostCpuUrmaChannel::Write`/`Read` | `host_cpu_urma_channel.h` | Upper-layer communication library | URMA jetty read/write |
| `HostCpuUrmaChannel::ChannelFence`/`ChannelDrain` | `host_cpu_urma_channel.h` | Upper-layer communication library | Waits for URMA JFC completion |
| `DpuNotifyManager::AllocNotifyIds`/`FreeNotifyIds` | `dpu_notify/dpu_notify_manager.h` | Host RoCE channel | Batch allocation/release of DPU notify IDs |

### HostCpuRoceChannel

| Interface | Type | Parameters | Return Value | Description |
|-----------|------|------------|--------------|-------------|
| `GetStatus` | public (external) | None | `ChannelStatus` | Converts internal errors from `GetStatus(ChannelStatus&)` into channel status; `FAILED` indicates an exception |
| `GetStatus(ChannelStatus&)` | public (external) | [out] `status` | `HcclResult` | Entry of the link-establishment state machine; advances one stage according to `rdmaStatus_` (the `INIT` stage contains the socket check and the capability exchange) and returns the current channel status |
| `Read` | public (external) | [out] `dst`, [in] `src`, [in] `len` | `HcclResult` | Returns success directly when `len==0` and the channel is initialized (a zero limit returns `HCCL_E_INTERNAL`); otherwise posts READ with two-level slicing by `maxMsgSize_` |
| `Write` | public (external) | [in] `dst`, [in] `src`, [in] `len` | `HcclResult` | Returns success directly when `len==0` and the channel is initialized (a zero limit returns `HCCL_E_INTERNAL`); otherwise posts WRITE with two-level slicing by `maxMsgSize_` |
| `WriteWithNotify` | public (external) | [in] `dst`, [in] `src`, [in] `len`, [in] `remoteNotifyIdx` | `HcclResult` | Uses `WRITE_WITH_IMM` for each QP tail slice; with `len==0`, posts empty WRs per QP provided `src`/`dst` are non-null (null pointers return `HCCL_E_PTR`) |
| `WriteReduceWithNotify` | public (external) | [in] `dst`, [in] `src`, [in] `len`, [in] `dataType`, [in] `reduceOp`, [in] `remoteNotifyIdx` | `HcclResult` | QP-first two-level slicing aligned to the element size; the tail slice posts an inline-reduce WR through `ibv_ext_post_send` and carries the notification; QPs that receive no data reuse `PostRdmaMemOp` to post an empty `WRITE_WITH_IMM` (notification only), and a whole-length `len==0` returns `HCCL_E_PARA`; Hybrid mode, failed reduce mapping and `len % elemSize != 0` return `HCCL_E_NOT_SUPPORT`/`HCCL_E_PARA` |
| `NotifyRecord` | public (external) | [in] `remoteNotifyIdx` | `HcclResult` | Posts a length=0 `WRITE_WITH_IMM` per QP in native mode; posts `RDMA_WRITE` (length from `NOTIFY_SRC_MEM`) per QP in Hybrid mode; `ENOMEM` returns `HCCL_E_AGAIN` |
| `NotifyWait` | public (external) | [in] `localNotifyIdx`, [in] `timeout` | `HcclResult` | Polls `recvCq` and verifies `imm_data` in native mode; delegates to `NotifyWaitHybrid` in Hybrid mode |
| `ChannelFence` | public (external) | None | `HcclResult` | Waits for tail-slice CQEs and sets `fenceFlag_ = true` on success |
| `ChannelDrain` | public (external) | None | `HcclResult` | Waits for tail-slice CQEs without modifying `fenceFlag_` |
| `GetNotifyNum` | public (external) | [out] `notifyNum` | `HcclResult` | Returns `local_.notifyNum` |
| `GetRemoteMems` | public (external) | [out] `memNum`, [out] `remoteMem`, [out] `memInfos` | `HcclResult` | Queries and caches remote memory through `RemoteMemCache` |
| `Clean`/`Resume` | public (external) | None | `HcclResult` | Currently empty implementations that return success directly |
| `GetHcclBuffer` | public (external) | [out] `addr`, [out] `size` | `HcclResult` | Returns the address and size of the 0th remote buffer |
| `GetStatus`/`ProcessStatus`/`Describe` | public (external) | See above / none | `HcclResult`/`std::string` | Status conversion, status decision, and debug description |
| `SetDfxCallback` | public (external) | [in] `callback` | `HcclResult` | Stores the DFX callback for later `ReportDfxTaskEnd` calls |
| `PostRdmaOpAllQps` | private | [in] `caller`, `opcode`, `localAddr`, `remoteAddr`, `len`, `immData` | `HcclResult` | Looks up the whole range with `FindLocalBuffer`/`FindRemoteBuffer`, then partitions data by QP and calls `PostRdmaMemOp` for each QP |
| `PostRdmaMemOp` | private | [in] `ctx` (`PostRdmaOpCtx`: caller/opcode/qpRef/addresses/len/immData/lkey/rmtIdx) | `HcclResult` | Second level: slices by `maxMsgSize_` and posts WRs one by one; `qpRef` reuses the QP handle obtained by `PostRdmaOpAllQps`, and `lkey`/`rmtIdx` come from the whole-range lookup |
| `PostAndCheckSend` | private | [in] `qp`, `qpIdx`, `caller`, `wr`, `signaled` | `HcclResult` | Wraps `ibv_post_send`; increments `wqeNums_` only when `signaled` is true |
| `PrepareReduceWrResource` | private | [in] `dst`, `src`, `len`, `withNotify`, `dpuNotifyId`, `lkey`, `rmtIdx`, [out] `reduceWr` | `HcclResult` | Builds an inline-reduce WR: the tail slice (`withNotify`) uses `WRITE_WITH_IMM` with the encoded notify imm and sets `SIGNALED\|FENCE`; intermediate slices use plain `WRITE` with no completion flag |
| `PostReduceOp` | private | [in] `ctx` (`ReduceOpCtx`: caller/qpRef/addrs/len/elemSize/reduce mapping/notifyId/lkey/rmtIdx/anyPosted) | `HcclResult` | Slices the QP chunk by `maxReduceChunk` with element alignment and posts each WR through `PostAndCheckSendExt`; `elemSize==0` is validated up front |
| `PostAndCheckSendExt` | private | [in] `qp`, `qpIdx`, `caller`, `wr`, `attr` (`PostExtAttr`: `reduceOp`/`reduceType`/`signaled`) | `HcclResult` | Posts with inline-reduce attributes from `PostExtAttr` through `ExtPostSend`; `ENOMEM`→`HCCL_E_AGAIN`, other failures→`HCCL_E_NETWORK`; increments `wqeNums_` only when `attr.signaled` is true (tail slice) |
| `ExtPostSend` | private | [in] `qp`, `wr`, `mappedReduceOp`, `mappedReduceType`; [out] `badWr`, `driverRet` | `HcclResult` | Lazily loads `ibv_ext_post_send` and posts with `ibv_post_send_ext_attr`; returns `HCCL_E_NOT_SUPPORT` when the symbol is unavailable and passes the raw driver return value through `driverRet`; kept as a member function for UT stubbing |
| `BuildRdmaWr` | private | [in] `caller`, `opcode`, `localAddr`, `remoteAddr`, `len`, `localKey`, `rmtIdx`, `sendFlags`, `immData`, [out] `wr`, [out] `sg` | None | Fills one `ibv_send_wr` and `ibv_sge` |
| `WaitForWqeCompletion`/`WaitForSingleQpWqeCompletion` | private | See implementation | `HcclResult` | Polls the `sendCq` of each QP according to `wqeNums_` |
| `FindLocalBuffer` | private | [in] `addr`, `len`, [out] `buffer` (`std::shared_ptr<Hccl::LocalRdmaRmaBuffer>`) | `HcclResult` | Queries the endpoint's local registration ledger via `local_.epPtr->FindLocalBuffer` for a registered buffer fully covering `[addr, addr+len)`; returns `HCCL_E_NOT_FOUND` if the memory is unregistered/deregistered, and memory registered after link establishment is immediately visible to established channels |
| `FindRemoteBuffer` | private | [in] `addr`, `len`, [out] `targetIdx` | `HcclResult` | Locates the whole address range within `rmtRmaBuffers_`; returns `HCCL_E_NOT_FOUND` on miss |
| `IbvPostRecv` | private | None | `HcclResult` | Posts one 128B `ibv_post_recv` for each QP |

### HostRdmaConnection

| Interface | Type | Parameters | Return Value | Description |
|-----------|------|------------|--------------|-------------|
| `Init` | public | None | `HcclResult` | Verifies the device type and determines the QP mode; moves the state from `CLOSED` to `INIT` |
| `CreateQp` | public | None | `HcclResult` | Creates comp channels, CQs, and QPs, and configures QoS/timeout/retry; moves the state to `QP_CREATED` |
| `GetExchangeDto` | public | [out] `serial` | `HcclResult` | Reads local QP attributes and serializes them into `ExchangeRdmaConnDto` |
| `ParseRmtExchangeDto` | public | [in] `rmtDto` | `HcclResult` | Parses peer QP attributes into `rmtQpAttr_` |
| `ModifyQp` | public | None | `HcclResult` | Calls `RaTypicalQpModify` to modify the QP; sets `RaSetQpLbValue` when needed |
| `GetQpInfo`/`SetLbValue`/`SetUdpSport`/`SetRoceAttr`/`GetRoceAttr` | public | See header | Reference/none | Pure parameter access and configuration setters (omitted for brevity) |
| `Describe` | public | None | `std::string` | Outputs the connection status description |

### HostCpuUrmaChannel

| Interface | Type | Parameters | Return Value | Description |
|-----------|------|------------|--------------|-------------|
| `Write` | public (external) | [in] `dst` (remote destination), [in] `src` (local source), [in] `len` | `HcclResult` | Calls `UrmaPostJettySendWr` and posts WRITE slices by the single-WR limit |
| `Read` | public (external) | [out] `dst` (local receive buffer), [in] `src` (remote source), [in] `len` | `HcclResult` | Calls `UrmaPostJettySendWr` and posts READ slices by the single-WR limit |
| `ChannelFence` | public (external) | None | `HcclResult` | Returns success when `wqeNum_==0`; otherwise waits and sets `fenceFlag_ = true` |
| `ChannelDrain` | public (external) | None | `HcclResult` | Waits for all URMA completions |
| `GetRemoteMems` | public (external) | [out] `memNum`, `remoteMem`, `memInfos` | `HcclResult` | Delegates to `UbMemTransport::GetRemoteMems` |
| `GetStatus` | public (external) | None | `ChannelStatus` | Converts the `UbMemTransport` status |
| `Clean`/`Resume` | public (external) | None | `HcclResult` | Not overridden; inherits the default implementation of the base class `Channel`, which returns `HCCL_E_NOT_SUPPORT` |
| `GetNotifyNum` | public (external) | [out] `notifyNum` | `HcclResult` | Currently unused; returns success |
| `UrmaPostJettySendWr` | private | [in] `opcode`, `dst`, `src`, `len` | `HcclResult` | Builds URMA WRs and slices by `devBaseAttr_` |
| `GetSplitNum` | private | [in] `len`, `maxJettyWrDataLen`, [out] `splitNum` | `HcclResult` | Returns `HCCL_E_PARA` when `len==0` or the limit is 0 |
| `GetLocSeg`/`GetLocalAndRemoteSeg` | private | See implementation | `HcclResult` | Locates URMA target segments in local/remote buffers |
| `WaitForWqeCompletion` | private | None | `HcclResult` | Polls the JFC, verifies WR status, and decrements `wqeNum_` |

### DpuNotifyManager

| Interface | Type | Parameters | Return Value | Description |
|-----------|------|------------|--------------|-------------|
| `AllocNotifyIds` | public | [in] `notifyNum`, [out] `notifyIds` | `HcclResult` | Batch-allocates notify IDs; rolls back allocated entries and returns `HCCL_E_MEMORY` when the bitmap is exhausted |
| `FreeNotifyIds` | public | [in] `notifyNum`, [in] `notifyIds` | `HcclResult` | Batch-releases notify IDs; returns `HCCL_E_PARA` when the count exceeds the length of `notifyIds` |

## Usage Limitations

**Supported scenarios**

| Scenario | Engine | Protocol | Channel Implementation | Description |
|----------|--------|----------|------------------------|-------------|
| Host RoCE native mode | `COMM_ENGINE_CPU` | `COMM_PROTOCOL_ROCE` | `HostCpuRoceChannel` | Verbs-based QP read/write with multi-QP support |
| Host RoCE full memory exchange | `COMM_ENGINE_CPU` | `COMM_PROTOCOL_ROCE` | `HostCpuRoceChannel` | Obtains all memory handles from the Endpoint when `exchangeAllMems = true` |
| Host RoCE Hybrid mode | `COMM_ENGINE_CPU` | `COMM_PROTOCOL_ROCE` | `HostCpuRoceChannel` | Negotiates with `TransportIbverbs`; single QP; notify-memory polling |
| Host URMA | `COMM_ENGINE_CPU` | `COMM_PROTOCOL_UB_CTP`/`COMM_PROTOCOL_UBC_TP` | `HostCpuUrmaChannel` | Single-connection jetty read/write |
| Device-side channel | `COMM_ENGINE_AICPU`/`COMM_ENGINE_AIV`, etc. | See each protocol | Not in this module | Located in sibling `aicpu/` and `aiv/` directories |

**RoCE port binding**

When `exchangeAllMems = false`, Host RoCE channels use these optional lists in `/etc/hcomm.cfg`, with the physical device ID as the key suffix. Each list accepts up to 32 comma-separated values and is cycled independently starting with QP 0. Configuration is cached per device after the first successful read.

- `qp_net_port_index_0=0,1`: network-side bond member ports for device 0, indexed from 0. The NIC driver determines which ports are supported. An empty or absent list skips binding.
- `qp_bus_port_index_0=0,1`: bus-side ports for device 0. When `lbMax > 0`, each port used must be less than `lbMax`; an empty or absent list selects `qpIndex % lbMax`. When `lbMax = 0`, the bus-side setting is skipped.

**Constraint specifications**

1. **Single-WR limit**: Read/Write/WRITE_WITH_IMM share `maxMsgSize_`, which comes from `CpuRoceEndpoint::GetCapabilities` (ultimately queried through `RaRdevGetAttr`). If it is 0, `ParseInputParam` returns `HCCL_E_PARA` (source: `HostCpuRoceChannel::ParseInputParam`).
2. **QP count**: when `lbMax_ > 0` and `queueNum == 1`, connections are created according to `lbMax_`; otherwise according to `queueNum`. `wqeNums_` is initialized to `connNum_` zeros (source: `HostCpuRoceChannel::BuildConnection()`).
3. **First-level slicing** (with `qpThreshold>0`): `usedQpNum = min(qpNum, max(1, len/qpThreshold))`; the first `usedQpNum-1` QPs each carry `floor(len/usedQpNum)`, the `usedQpNum`-th QP carries the remainder, and a QP assigned zero length still posts an empty WR; with `qpThreshold == 0`, `usedQpNum=qpNum` and the split stays `ceil(len/qpNum)` (source: `HostCpuRoceChannel::PostRdmaOpAllQps`). `FindLocalBuffer`/`FindRemoteBuffer` are performed once for the whole range before slicing (source: `HostCpuRoceChannel::PostRdmaOpAllQps`), so `Write`/`Read`/`WriteWithNotify` require the whole range to fall within a single registered local/remote buffer and return `HCCL_E_NOT_FOUND` when it spans multiple registration records.
4. **Second-level slicing**: `wrNum = DivCeil(len, maxMsgSize_)`; when `len == 0`, `wrNum = 1` (source: `HostCpuRoceChannel::PostRdmaMemOp`).
5. **Tail-slice flags**: the tail slice always uses `IBV_SEND_SIGNALED` (generating a CQE). `FENCE` rule: for multiple WRs (`len > maxMsgSize_`), the tail slice sets `IBV_SEND_FENCE`; when strict ordering is required (`fenceFlag_ == true`, the first operation after `ChannelFence`), the only slice of a single WR or the first slice of multiple WRs additionally sets `IBV_SEND_FENCE`; intermediate slices have no flags (source: `HostCpuRoceChannel::PostRdmaMemOp`).
6. **CQE accounting**: `wqeNums_` counts only tail-slice WRs that generate CQEs; `ChannelFence`/`ChannelDrain` poll `sendCq` according to this count (source: `HostCpuRoceChannel::PostAndCheckSend`, `HostCpuRoceChannel::WaitForWqeCompletion`/`WaitForSingleQpWqeCompletion`, `HostCpuRoceChannel::ChannelFence`/`ChannelDrain`).
7. **Zero-length semantics**: when the channel is initialized (`maxMsgSize_` non-zero), `Write`/`Read` with `len == 0` are no-ops (no post, no CQE, `fenceFlag_` unchanged); a zero limit returns `HCCL_E_INTERNAL`; `WriteWithNotify` with `len == 0` still posts an empty WR per QP, while `WriteReduceWithNotify` with `len == 0` returns `HCCL_E_PARA` (source: `HostCpuRoceChannel::Write`, `HostCpuRoceChannel::Read`, `HostCpuRoceChannel::PostRdmaMemOp`, `HostCpuRoceChannel::MapAndCheckReduceParam`).
8. **Inline-reduce slicing**: `elemSize` comes from the `dataType` mapping and `len % elemSize != 0` returns `HCCL_E_PARA`; the first level divides the transfer in element units (with `qpThreshold>0`: `units = len/elemSize`, `minElemsPerQp = ceil(qpThreshold/elemSize)`, `usedQpNum = min(qpNum, max(1, units/minElemsPerQp))`, the first `usedQpNum-1` QPs take `floor(units/usedQpNum)` elements and the `usedQpNum`-th QP takes the remainder; with `qpThreshold == 0`, `usedQpNum=qpNum` and `chunkElemsPerQp = max(1, ceil(units/qpNum))`, the `usedQpNum`-th QP takes the remainder), so every slice is a whole number of elements, and the second level splits by `maxReduceChunk = (maxMsgSize_ / elemSize) * elemSize`, so the slices of all QPs cover the whole `len` (source: `HostCpuRoceChannel::MapAndCheckReduceParam`, `HostCpuRoceChannel::PostWriteReduceChunks`, `HostCpuRoceChannel::PostReduceOp`).
9. **Inline-reduce completion accounting**: only the tail slice sets `IBV_SEND_SIGNALED | IBV_SEND_FENCE` and is counted in `wqeNums_`; intermediate slices carry no completion flag and are not counted; inline-reduce is not replayable, so `E_AGAIN` after any WR has been posted becomes `HCCL_E_NETWORK` (source: `HostCpuRoceChannel::PrepareReduceWrResource`, `HostCpuRoceChannel::PostAndCheckSendExt`, `HostCpuRoceChannel::PostWriteReduceChunks`).
10. **Exchange data limits**: `MAX_EXCHANGE_DATA_SIZE = 64MB`; the maximum number of peer buffers is `MAX_BUFFER_NUM`; the peer `connNum_` and `queueNum` must match the local values (source: `MAX_EXCHANGE_DATA_SIZE`, `StepTransfer::StepExchange`, `HostCpuRoceChannel::RmtBufferVecUnpackProc`, `HostCpuRoceChannel::ConnVecUnpackProc`).
11. **URMA slicing**: the single-WR limit is `devBaseAttr_.maxWriteSize`/`maxReadSize`; `len == 0` or a zero limit returns `HCCL_E_PARA`; by default `place_order = RELAX_ORDER` and `fence = 0`, while `fenceFlag_ == true` makes all slices use `place_order = STRONG_ORDER` and `fence = 1`; the last slice always sets `complete_enable = 1` and `place_order = STRONG_ORDER` (source: `HostCpuUrmaChannel::UrmaPostJettySendWr`/`GetLocalAndRemoteSeg`).
12. **URMA single connection**: the data plane always uses the jetty and CQ of `connections_[0]` (source: `HostCpuUrmaChannel::UrmaPostJettySendWr`, `HostCpuUrmaChannel::WaitForWqeCompletion`).
13. **Hybrid single QP**: `WriteWithNotifyHybrid` uses only `qpInfo[0]` and posts two WRs (data + notify) in one call, with `wqeNums_[0] += 2` (source: `HostCpuRoceChannel::WriteWithNotifyHybrid`).
14. **Notification timeout**: native `NotifyWait` subtracts 5 seconds when `timeout > 5`; the Hybrid default timeout is `DEFAULT_NOTIFY_WAIT_TIMEOUT_S = 30` seconds (source: `DEFAULT_NOTIFY_WAIT_TIMEOUT_S`, `HostCpuRoceChannel::NotifyWait`, `HostCpuRoceChannel::NotifyWaitHybrid`).
15. **DPU notify pool**: `DpuNotifyManager` manages notify IDs with a bitmap and rolls back the allocations of the current request on failure (source: `DpuNotifyManager::AllocNotifyIds`).

**Known limitations**

1. `HostCpuRoceChannel::Clean`/`Resume` are currently empty implementations (return success directly) and do not support channel resource cleanup or recovery (source: `HostCpuRoceChannel::Clean`/`Resume`).
2. `HostCpuUrmaChannel` does not override `Clean`/`Resume`; it inherits the default implementation of the base class `Channel`, which returns `HCCL_E_NOT_SUPPORT` (source: `Channel::Clean`/`Resume`).
3. Hybrid mode supports only a single QP and does not support multi-QP expansion (source: `HostCpuRoceChannel::WriteWithNotifyHybrid`).
4. The `Channel` base class declares that concurrent multi-threaded access is not supported; callers must serialize access (source: `Channel`).
5. Per-WR posting introduces a partial-post failure state: among the WRs already posted, only the tail slice (with `IBV_SEND_SIGNALED`) is counted in `wqeNums_`, while intermediate slices generate no CQE and are not counted; the remaining slices are not posted and the notify may be missing, so the upper layer must terminate on the error path.
6. The RoCE link-establishment state machine is advanced by the caller polling `GetStatus`; there is no background thread inside the module (source: `HostCpuRoceChannel::GetStatus`).
7. `WriteReduceWithNotify` depends on the hns driver ULD library providing `ibv_ext_post_send` (lazily loaded from `libhrn5.so`); when the library or symbol is missing it returns `HCCL_E_NOT_SUPPORT`, and Hybrid mode does not support this API. The interface uses a separate ABI confirmed with the driver team (four parameters, one-byte extended attribute); the structure and function pointer are unified in `ibv_ext_post_send_abi.h` and constrained by `sizeof` static assertions.
8. For DFX, `TASK_DPU_WRITE_REDUCE_WITH_NOTIFY` does not participate in the W+Notify aggregation cache of `DpuCommDfx` (`taskPara.Reduce` and `taskPara.DMA` have different layouts); before enqueueing, the cached W+Notify of the same channel is flushed so task order matches the actual posting order (source: `src/coll_communicator_mgr/dfx/dpu_comm_dfx.cc`).
