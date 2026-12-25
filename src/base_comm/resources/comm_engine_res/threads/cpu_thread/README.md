# Host DPU（cpu_thread）模块说明

---

## 功能描述

本模块位于 `base_comm/resources/comm_engine_res/threads/cpu_thread/`（L3 层），提供 Host 侧 DPU 线程的资源模型与执行段：

- **线程对象**（`CpuThread` / `CpuThreadBase`）：host 侧持有、随通信域析构，负责共享内存申请、kernel 下发与终止握手。
- **队列执行段**（`CpuTaskPipe` + `CpuDeviceSqSubmitter`）：一个通信域一个实例，同时持 SQ（取任务）与 CQ（回执）两端；host 侧提交 SQE，kernel 侧轮询执行。
- **legacy 通道**（`legacy_dpu_thread/`）：任务服务通道，按共享内存请求/响应模型下发。
- **DFX 出口**：任务标识随 SQE 透传，上报实现由上层注入，本模块不依赖 `coll_communicator_mgr`。

---

## 目录描述

```text
cpu_thread/
├── cpu_thread_base.h/.cc                       # 线程基类：XPU 上下文切换、kernel 下发、终止握手
├── cpu_thread.h/.cc                            # Host 侧 DPU 线程：共享内存、notify id 表、CpuTaskPipe 创建与拉起
├── cpu_task_pipe.h/.cc                         # SQ/CQ 队列执行段：轮询取任务、执行、写回执、失败留痕、DFX 上报
├── cpu_abort_flag.h/.cc                        # 中止标志的线程局部登记与查询，供数据面轮询点检查
├── cpu_device_sq_submitter.h                   # 纯头：SQ 生产侧入口，补 taskId、判环满、落格、发布 pi
├── cpu_queue_kernel_entrance.h/.cc             # 队列轮询 kernel 入口（RunDpuRpcSrvLaunchNew）
├── dpu_sync_layout.h                           # SQ/CQ 共享内存布局契约（host / kernel / device 三方共用）
├── dpu_queue_copy.h                            # SQ/CQ 元素拷贝（定长 load/store）
└── legacy_dpu_thread/                          # legacy 任务服务通道
    ├── legacy_dpu_thread.h/.cc                 # legacy 实体：DPUTAG 共享内存与 kernel 拉起
    ├── task_service.h/.cc                      # 任务服务：按共享内存 flag 收任务、执行、上报
    ├── dpu_kernel_entrance.h/.cc               # legacy kernel 入口
    ├── dpu_shmem_mgr.h/.cc                     # 共享内存申请与 host/device 地址换算
    ├── dpu_types.h                             # legacy 侧控制头布局
    └── ccl_dpu.ini                             # kernel 入口名注册
```

**目录特征**：

- `cpu_task_pipe.cc` 同时编入 `ccl_dpu`（kernel 侧）与 host 侧目标，同一份源码编两遍。
- `cpu_abort_flag.cc`只编入host侧目标，`SetCpuAbortFlag`/`UnsetCpuAbortFlag`经`hcomm.map`导出，供`ccl_dpu`侧主循环在加载期解析；`thread_local`登记只有一份，两库各编一份会让查询端永远读到空。
- `dpu_sync_layout.h` 是 host / kernel / device 三方共用契约，全部为定长 POD + `static_assert`。
- 本目录不 include `coll_communicator_mgr` 的任何头；DFX 上报通过纯 POD 结构注入。

---

## 关键机制

### 1. SQ/CQ 队列

- **SQ 生产侧**（`CpuDeviceSqSubmitter`，host 侧提交）：每条任务补 `taskId`、判环满（`WaitRoom`）、整格写 SQE、release 发布 `pi`。环满时先冲刷调用线程的待发批次（依赖线程的 `LaunchContext`，即批量下发上下文），等待上限取每算子下发的 `fullTimeout`（0 按不设上限处理）。
- **SQ 消费侧**（`CpuTaskPipe::RunLoop`，kernel 侧）：acquire 读 `pi`/`ci`，取格执行，成功后 release 推进 `ci`。
- **CQ**：仅失败时写回执，单槽（`DPU_CQ_DEPTH == 1`），满则丢弃并告警。
- **失败留痕**：失败时把 `taskId`/`streamId`/`opIndex`/`errCode` 另存到 `DpuCqMeta` 的 err 字段（CQE 会被 AIPCPU 侧守护消费，元数据持久可读）。
- **布局按连接类型分档**（`dpu_sync_layout.h` / `CpuThread::InitQueueShmem`）：`HrtHalGetDeviceInfo` 查 `INFO_TYPE_HD_CONNECT_TYPE`，UB 取 `DPU_TAG_LAYOUT_UB`（SQ 深度 65536，紧凑布局：4KB Meta + 4MB 元素区 + 4KB CQ Meta + 64B CQE，布局占用 4202560B，申请尺寸按 4K 对齐为 4206592B）；其余链路（PCIE）取 `DPU_TAG_LAYOUT_PCIE`（SQ 深度 1024，保留旧 2×128KB 半区，共 256KB）。半区尺寸与深度由 `DpuTagLayoutSpec` 给出。

### 2. DFX 上报注入

本模块不感知 DFX 实现，只暴露出口：

| 出口 | 注入方 | 用途 |
|---|---|---|
| `CpuTaskPipe::SetDfxReporter(TaskDfxReporter)` | `ThreadMgr`（申请线程时） | 线程级任务的取时与上报 |
| `TaskDfxReporter::report` | `CollComm::InitThreadTaskDfxReporter` 注入的回调 | 单条任务入队 |
| `TaskDfxReporter::reportAll` | 同上 | 已入队任务的批量导出：完成 record 成功后、abort 清空 SQ 后、kernel 退出前各冲刷一次（增量，不重复导出） |
| `TaskDfxReporter::getChannelDfxId` | 同上 | 按 channel 句柄取 DFX 映射的 stream id（不是 `TaskParam::reportDfxId`）；未映射返回 `TASK_DFX_INVALID_STREAM_ID` |
| `TaskDfxReporter::convertToReportDfxId` | 同上 | 将 DFX 映射的 stream id 转为上报域 stream id，仅用于日志展示；其余 stream id 原样返回 |

- reporter 整体受 `dfxReporterMtx_` 保护：执行侧持锁拷贝到局部、锁外调用，避免与复用池线程的重复注入并发。
- 上报实现恒注入，DFX 开关由出口内每次判定，支持运行期开关 profiling。
- 执行段标识 `dfxCurrTaskId_`/`dfxCurrOpIndex_` 只在一条 SQE 的执行窗口内有效，`ExecuteByOpKind` 返回即清，非执行路径的回调不会误挂。

### 3. notify id 生命周期

`CpuThread` 每线程持一张 notify 下标 → DFX id 的表（`notifyIds_`），由全局 `CpuThreadNotifyIdManager` 分配：

- **分配**：`AllocNotifyIds`（首次）/ `SupplementNotifyIds`（扩容增量）。
- **扩容**：`SupplementNotify` 会重建 notify 共享内存，但**保留老下标的 id**，只给新下标追加分配；扩容不释放老 id，避免释放后被其他线程复用、device 侧按老下标取到别家的 id。
- **释放**：只在 `DeInit` / `ResetQueueModeResources` 等整体回收时调用 `ReleaseNotifyIds`。
- 旧下标对应的真实 notify 内容被清零重建（共享内存重新分配），但 id 不变，DFX 标识因此保持稳定。

---

## 使用限制

- 队列模式按每通信域一条 DPU 线程（`THREAD_TYPE_CPU` 申请数量为 1）适配；`AttachThreadTaskDfxReporter` 在 `threadNum > 1` 时打 WARNING，此时 dpu stream id 归属仅保留最后一条线程，channel 任务身份仍按 channel handle 映射的 DFX stream id。若将来支持多线程，需要把 stream id 归属与去重按线程粒度统一改造。
- 终止握手不设超时：超时返回会让调用方在 kernel 仍在访问共享内存时释放资源（UAF），因此刻意无限等待；kernel 被 runtime 强杀的情况属已知缺口。
- `CpuTaskPipe` 实例由 host 构造、kernel 只取裸指针，两侧必须同进程同地址空间。
- 共享内存预算按链路分档：每个 DPU 线程的 DPUTAG 在 UB 约 4.2MB（4K 对齐后 4206592B）、PCIE 256KB，32 线程合计分别约 128.4MB / 8MB；新增线程或调整布局时需按此评估 host 内存。
