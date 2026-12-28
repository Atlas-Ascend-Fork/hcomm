# HcclCommSymWinRegister

## 产品支持情况

<!-- npu="960" id1 -->
- Ascend 960DT系列产品：支持
<!-- end id1 -->
<!-- npu="950" id2 -->
- Ascend 950PR&950DT系列产品：支持
<!-- end id2 -->
<!-- npu="A3" id3 -->
- Atlas A3系列产品：支持
<!-- end id3 -->
<!-- npu="910b" id4 -->
- Atlas A2系列产品：不支持
<!-- end id4 -->
<!-- npu="310p" id5 -->
- Atlas推理系列产品：不支持
<!-- end id5 -->
<!-- npu="910" id6 -->
- Atlas训练系列产品：不支持
<!-- end id6 -->

## 功能说明

用户可调用此接口将业务内存注册为对称内存窗口，使HCCL在支持的集合通信算子中直接使用该内存。

对称内存是一种内存管理模型，允许并行处理单元（例如每个rank）以一种“全局可见”但“无需显式地址交换”的方式访问彼此的内存。

当前对称内存支持如下场景：

<!-- npu="960,950" id7 -->
- 通信引擎为AIV，通信协议为URMA：用户将已申请的Device内存注册为对称内存窗口，该场景需要配合[HcclTeamCreate](../comm_opdev/control_plane_api/comms_domain_resource_mgmt/HcclTeamCreate.md)接口使用。

- 通信引擎为AI CPU，通信协议为URMA：用户将已申请的Device内存注册为对称内存窗口。该场景下，[HcclCommSymWinRegister](HcclCommSymWinRegister.md)完成本端对称内存窗口登记后，按通信域内是否已存在相关UB/URMA通道分两种时序：已存在时，注册接口在既有通道上即刻完成跨rank的内存注册、memHandle交换和远端内存信息更新，注册返回后即可查询远端地址；不存在时，上述交换延迟到相关UB/URMA通信通道创建时完成，使用集合通信接口时该流程由集合通信算子内部触发。在远端内存信息更新完成前，不应调用[HcclSymWinGetRemoteAddr](HcclSymWinGetRemoteAddr.md)获取远端地址。

- 通信引擎为AIV，通信协议为UB Memory：用户在申请虚拟内存和物理内存并完成映射后，将虚拟内存注册为对称内存。该场景通过提前预留相同大小、相同布局的虚拟地址来实现对称内存。

- 如上场景仅适用于如下产品：

  <!-- npu="960" id8 -->
  - Ascend 960DT系列产品
  <!-- end id8 -->
  <!-- npu="950" id9 -->
  - Ascend 950PR&950DT系列产品
  <!-- end id9 -->
<!-- end id7 -->
<!-- npu="A3" id10 -->
- Atlas A3系列产品的HCCS场景：用户在申请虚拟内存和物理内存并完成映射后，将虚拟内存注册为对称内存。该场景通过提前预留相同大小、相同布局的虚拟地址来实现对称内存。
<!-- end id10 -->

<!-- npu="A3" id11 -->
Atlas A3系列产品HCCS场景的对称内存基本实现模型如下图所示。

![对称内存实现模型](./figures/symmetric_memory.png)

- 为每个rank申请虚拟内存，假设每个rank对应的虚拟内存大小为heap_size，通信域中的rank数量为rank_size，则通信域中总虚拟内存大小为heap_size\*rank_size。
- 每个rank的虚拟地址布局都是相同的。
- 不同rank的物理地址映射到每个rank对应位置的虚拟地址，实现对其他rank内存的访问。
<!-- end id11 -->

对称内存功能使得HCCL可以直接对业务传入的内存进行操作，无需经过中间缓冲区（HCCL buffer），从而减少内存拷贝开销。

## 函数原型

```c
HcclResult HcclCommSymWinRegister(HcclComm comm, void *addr, uint64_t size, HcclCommSymWindow *winHandle, uint32_t flag)
```

## 参数说明

| 参数名 | 输入/输出 | 描述 |
| --- | --- | --- |
| comm | 输入 | HCCL通信域。<br>不同产品型号下此参数的配置说明请参见[comm说明](#comm说明)。|
| addr | 输入 | 对称内存窗口的起始地址。<br>不同产品型号下此参数的配置说明请参见[addr说明](#addr说明)。|
| size | 输入 | 对称内存窗口的大小。<br>不同产品型号下此参数的配置说明请参见[size说明](#size说明)。|
| winHandle | 输出 | 存放“对称内存窗口资源句柄“的指针。<br>HcclCommSymWindow类型的定义请参见[HcclCommSymWindow](./data_type_definition/HcclCommSymWindow.md)。 |
| flag | 输入 | 是否启用对称内存，当前仅支持传入1。 |

### comm说明

<!-- npu="960,950" id12 -->
- 针对comm配置，要求如下：
  - URMA场景下，无需通过hcclSymWinMaxMemSizePerRank配置预留的对称内存大小。
  - UB Memory场景下，初始化通信域时可通过[HcclCommConfig](./data_type_definition/HcclCommConfig.md)的hcclSymWinMaxMemSizePerRank参数配置每个rank预留的对称虚拟地址空间大小，单位GB，默认值16，取值约束请参见该参数说明。当前通信域在本进程中预留的对称虚拟地址空间总大小为：当前通信域的LSA WorldTeam成员数 × HcclCommConfig.hcclSymWinMaxMemSizePerRank，单位GB。同一进程内多个通信域分别预留各自的对称虚拟地址空间，进程内的总预留量为各通信域预留量之和。
- comm配置的如上约束仅适用于如下产品：

  <!-- npu="960" id13 -->
  - Ascend 960DT系列产品
  <!-- end id13 -->
  <!-- npu="950" id14 -->
  - Ascend 950PR&950DT系列产品
  <!-- end id14 -->

<!-- end id12 -->
<!-- npu="A3" id15 -->
- Atlas A3系列产品的HCCS场景下，建议使用超节点内最大的通信域，即覆盖最大卡数的通信域。初始化通信域时可以通过[HcclCommConfig](./data_type_definition/HcclCommConfig.md)的hcclSymWinMaxMemSizePerRank参数设置每个rank预留的对称内存大小，若不设置hcclSymWinMaxMemSizePerRank，使用默认值16GB。当前通信域预留的总虚拟对称内存大小为：rankSize * HcclCommConfig.hcclSymWinMaxMemSizePerRank。
<!-- end id15 -->

### addr说明

<!-- npu="960,950" id16 -->
- 针对addr配置，要求如下：
  - URMA场景下，该地址需为预留虚拟地址并完成物理内存映射的Device内存地址，建议通过[HcommMemAlloc](HcommMemAlloc.md)接口申请。内存需要在调用[HcclCommSymWinDeregister](HcclCommSymWinDeregister.md)解注册前保持有效。
  - UB Memory场景下，该地址为预留并完成物理内存映射的虚拟地址。
- addr配置的如上要求仅适用于如下产品：

  <!-- npu="960" id17 -->
  - Ascend 960DT系列产品
  <!-- end id17 -->
  <!-- npu="950" id18 -->
  - Ascend 950PR&950DT系列产品
  <!-- end id18 -->

<!-- end id16 -->
<!-- npu="A3" id19 -->
- Atlas A3系列产品的HCCS场景下，该地址为预留的虚拟内存地址，虚拟内存需要调用aclrtReserveMemAddress接口预留。
<!-- end id19 -->

### size说明

<!-- npu="960,950" id20 -->
- 针对size配置，要求如下：
  - URMA场景下，size需要大于0，且所有rank调用该接口时输入的size需要保持一致。
  - UB Memory场景下，size需要大于0，且`[addr, addr+size)`必须完整位于已映射的物理内存范围内。
- size配置的如上要求仅适用于如下产品：

  <!-- npu="960" id21 -->
  - Ascend 960DT系列产品
  <!-- end id21 -->
  <!-- npu="950" id22 -->
  - Ascend 950PR&950DT系列产品
  <!-- end id22 -->

<!-- end id20 -->
<!-- npu="A3" id23 -->
- Atlas A3系列产品的HCCS场景下，0 < size <= HcclCommConfig.hcclSymWinMaxMemSizePerRank，并且size不能超过“与addr做映射的物理内存”大小（即调用aclrtMallocPhysical接口申请的Device物理内存）。对称内存注册按物理内存的大小对齐，实际注册的对称内存窗口大小等于“与addr做映射的物理内存”的大小。
<!-- end id23 -->

## 返回值

[HcclResult](./data_type_definition/HcclResult.md)：接口成功返回HCCL_SUCCESS，其他失败。

## 约束说明

<!-- npu="960,950" id24 -->
- 约束如下：
  - 通信引擎为AI CPU的URMA场景下，仅支持集合通信算子ReduceScatter、AllReduce、AllGather、Broadcast、AlltoAll、AlltoAllVC。
  - URMA场景不要求对称组网。
  - UB Memory场景下，需确保同一通信域内所有LSA WorldTeam成员同时调用本接口。各成员的注册调用次序及每次注册的输入地址所映射的物理内存大小必须保持一致，否则注册失败。
  - UB Memory场景的注册包含LSA WorldTeam成员间的集合操作。若集合操作完成后成员本地执行失败（如本地映射失败、资源不足），本通信域的UB Memory对称内存将进入不可用状态，后续注册直接返回错误；此时需解注册已注册的窗口并销毁、重建通信域。
- 如上约束仅适用于如下产品：

  <!-- npu="960" id25 -->
  - Ascend 960DT系列产品
  <!-- end id25 -->
  <!-- npu="950" id26 -->
  - Ascend 950PR&950DT系列产品
  <!-- end id26 -->

<!-- end id24 -->
<!-- npu="A3" id27 -->
- 针对Atlas A3系列产品：
  - 仅支持HCCS链路通信场景。
  - 仅支持对称组网，即每个Server内卡数相同的场景。
  - 仅支持超节点内AI Server间使用HCCS链路进行SDMA通信的场景，不支持使用RoCE进行RDMA通信的场景（即不支持设置环境变量HCCL_INTER_HCCS_DISABLE为"TRUE"，单机场景该环境变量无效）。
  - 仅支持集合通信算子AllGather、ReduceScatter、AllReduce、AlltoAll。
  - 需确保通信域中的所有rank同时调用本接口。
  - 所有rank的输入地址映射的物理内存大小一致（对称内存注册按物理内存的大小对齐）。
<!-- end id27 -->
- 使用对称内存功能时，算子的输入、输出内存必须调用此接口注册为对称内存。
- 调用该接口注册的内存需要使用[HcclCommSymWinDeregister](HcclCommSymWinDeregister.md)接口解注册。
- 当前不支持将已解注册的同一块用户内存再次注册为对称内存窗口。例如，用户申请内存buffer，注册窗口win1并完成通信后，将该buffer对应的所有窗口解注册；即使尚未释放buffer，也不支持再使用它注册窗口win2。若需使用同一buffer进行多次通信，请保持窗口注册状态，在全部通信完成后再解注册窗口并释放buffer。
- 本接口不支持多线程并发调用。调用方须保证不同线程对本接口的调用串行执行。
- comm必须为有效的通信域句柄（由通信域创建接口获得，调用期间保持有效）。禁止传入空指针、野指针或已销毁的句柄。

## 调用示例

<!-- npu="960,950" id28 -->
### URMA场景

如需根据本地地址查询窗口及偏移，请参见[HcclCommSymWinGet](HcclCommSymWinGet.md)；如需在URMA场景下显式获取远端地址，请参见[HcclSymWinGetRemoteAddr](HcclSymWinGetRemoteAddr.md)。

```c
// 返回值检查宏
#define HCCLCHECK(cmd) do { HcclResult ret = (cmd); if (ret != HCCL_SUCCESS) { return ret; } } while (0)
#define ACLCHECK(cmd) do { aclError ret = (cmd); if (ret != ACL_SUCCESS) { return (HcclResult)ret; } } while (0)

// 创建并初始化通信域配置项
HcclCommConfig config;
HcclCommConfigInit(&config);

// 获取通信域参数
uint32_t rankSize = 4;
uint32_t rankId = 0;
HcclRootInfo rootInfo;
HCCLCHECK(HcclGetRootInfo(&rootInfo));

// 初始化集合通信域
HcclComm hcclComm;
HCCLCHECK(HcclCommInitRootInfoConfig(rankSize, &rootInfo, rankId, &config, &hcclComm));

// 创建任务流
aclrtStream stream;
ACLCHECK(aclrtCreateStream(&stream));

size_t sendBytes = 1024;
size_t recvBytes = rankSize * sendBytes;
size_t memSize = sendBytes + recvBytes;

// 申请Device内存
void *devPtr = nullptr;
HCCLCHECK(static_cast<HcclResult>(HcommMemAlloc(&devPtr, memSize)));

HcclCommSymWindow symWin;
// 注册对称内存。返回的symWin用于标识该窗口，并在使用完成后进行解注册
HCCLCHECK(HcclCommSymWinRegister(hcclComm, devPtr, memSize, &symWin, 1));

// 使用对称内存
void *sendBuff = devPtr;
void *recvBuff = static_cast<char*>(sendBuff) + sendBytes;

// 集合通信算子通过sendBuff和recvBuff自动查找对应的对称内存窗口及窗口内偏移，
// 并在内部使用对端内存信息，用户无需显式调用HcclCommSymWinGet或HcclSymWinGetRemoteAddr
HCCLCHECK(HcclAllGather(sendBuff, recvBuff, sendBytes, HCCL_DATA_TYPE_INT8, hcclComm, stream));

// 阻塞等待任务流中的集合通信任务执行完成
ACLCHECK(aclrtSynchronizeStream(stream));

// 解注册对称内存
HCCLCHECK(HcclCommSymWinDeregister(symWin));

// 释放内存
HCCLCHECK(static_cast<HcclResult>(HcommMemFree(devPtr)));

// 销毁任务流
ACLCHECK(aclrtDestroyStream(stream));

// 销毁通信域
HCCLCHECK(HcclCommDestroy(hcclComm));
```
<!-- end id28 -->

<!-- npu="A3" id29 -->
### Atlas A3系列产品HCCS场景

```c
// 返回值检查宏
#define HCCLCHECK(cmd) do { HcclResult ret = (cmd); if (ret != HCCL_SUCCESS) { return ret; } } while (0)
#define ACLCHECK(cmd) do { aclError ret = (cmd); if (ret != ACL_SUCCESS) { return (HcclResult)ret; } } while (0)

// 创建并初始化通信域配置项
HcclCommConfig config;
HcclCommConfigInit(&config);
// 按需修改通信域配置
config.hcclSymWinMaxMemSizePerRank = 10; //单位GB, 默认值为16。设置当前通信域预留的总虚拟对称内存大小 = rankSize * config.hcclSymWinMaxMemSizePerRank;

// 获取通信域参数
uint32_t rankSize = 4;
uint32_t rankId = 0;
int32_t deviceId;
ACLCHECK(aclrtGetDevice(&deviceId));
HcclRootInfo rootInfo;
HCCLCHECK(HcclGetRootInfo(&rootInfo));

// 初始化集合通信域
HcclComm hcclComm;
HCCLCHECK(HcclCommInitRootInfoConfig(rankSize, &rootInfo, rankId, &config, &hcclComm));

// 创建任务流
aclrtStream stream;
ACLCHECK(aclrtCreateStream(&stream));

// 物理内存属性配置
aclrtPhysicalMemProp prop;
prop.handleType = ACL_MEM_HANDLE_TYPE_NONE;
prop.allocationType = ACL_MEM_ALLOCATION_TYPE_PINNED;
prop.memAttr = ACL_HBM_MEM_HUGE;
prop.location.id = deviceId;
prop.location.type = ACL_MEM_LOCATION_TYPE_DEVICE;
prop.reserve = 0;

// 获取对齐粒度，通常为2MB
size_t granularity;
ACLCHECK(aclrtMemGetAllocationGranularity(&prop, ACL_RT_MEM_ALLOC_GRANULARITY_RECOMMENDED, &granularity));

// size按粒度对齐
size_t size = 2 * 1024 * 1024;
size_t allocSize = (size + granularity - 1) / granularity * granularity;

// 预留虚拟内存
void *virPtr;
ACLCHECK(aclrtReserveMemAddress(&virPtr, allocSize, 0, nullptr, 1));

// 申请物理内存
aclrtDrvMemHandle memHandle;
ACLCHECK(aclrtMallocPhysical(&memHandle, allocSize, &prop, 0));

// 建立物理到虚拟的映射
ACLCHECK(aclrtMapMem(virPtr, allocSize, 0, memHandle, 0));

size_t sendBytes = 1024;
size_t recvBytes = rankSize * sendBytes;
HcclCommSymWindow symWin;
// 注册对称内存
HCCLCHECK(HcclCommSymWinRegister(hcclComm, virPtr, sendBytes + recvBytes, &symWin, 1));

// 使用对称内存
void *sendBuff = virPtr;
void *recvBuff = static_cast<char*>(sendBuff) + sendBytes;

// 调用集合通信算子
HCCLCHECK(HcclAllGather(sendBuff, recvBuff, sendBytes, HCCL_DATA_TYPE_INT8, hcclComm, stream));

// 阻塞等待任务流中的集合通信任务执行完成
ACLCHECK(aclrtSynchronizeStream(stream));

// 解注册对称内存
HCCLCHECK(HcclCommSymWinDeregister(symWin));

// 释放内存
ACLCHECK(aclrtUnmapMem(virPtr));
ACLCHECK(aclrtFreePhysical(memHandle));
ACLCHECK(aclrtReleaseMemAddress(virPtr));

// 销毁任务流
ACLCHECK(aclrtDestroyStream(stream));

// 销毁通信域
HCCLCHECK(HcclCommDestroy(hcclComm));
```
<!-- end id29 -->
