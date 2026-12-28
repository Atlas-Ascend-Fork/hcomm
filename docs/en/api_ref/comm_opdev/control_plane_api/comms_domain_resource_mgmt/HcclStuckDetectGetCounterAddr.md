# HcclStuckDetectGetCounterAddr

<!-- md-trans-meta sourceCommit=0b7cd39d774c00a01e14160e713321f8f2f2f4cf translatedAt=2026-12-07T11:38:23.060Z pushedAt=2026-12-18T03:12:45.343Z nl=2 -->

## Supported Products

<!-- npu="950" id1 -->
- Ascend 950PR&950DT products: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- Atlas A3 products: Not supported
<!-- end id2 -->
<!-- npu="910b" id3 -->
- Atlas A2 products: Not supported
<!-- end id3 -->
<!-- npu="910" id4 -->
- Atlas training products: Not supported
<!-- end id4 -->
<!-- npu="310p" id5 -->
- Atlas inference products: Not supported
<!-- end id5 -->

## Function Description

This API is called on the host side to obtain the device addresses of the stuck detection counters for a specified communicator. The host side is only responsible for obtaining and passing the addresses and cannot directly dereference these device addresses. The device-side kernel reads the counters through these addresses.

Counter semantics:

- `headOpCounterAddr`: head counter address. The operator adds 1 before execution starts on the device side.
- `tailOpCounterAddr`: tail counter address. The operator adds 1 after execution completes on the device side.
- `head - tail` indicates the number of in-flight operators that have not yet completed.
- `addOneMemAddr`: address pointing to the constant 1 on the device side. The kernel adds 1 to head/tail through atomic add or LocalReduce.

Typical usage:

1. The host side creates and initializes a V2 communicator and ensures that `stuck_detection` is enabled.
2. The host side calls this API to obtain `headOpCounterAddr`, `tailOpCounterAddr`, and `addOneMemAddr`.
3. The host side writes these three values into the kernel input parameters, and supplements the counter size `counterMemSize = sizeof(int32_t)` and the enable flag `isEnableCounter`.
4. The device-side kernel adds 1 to head/tail according to the addresses, and determines whether the communicator continues to advance according to `head - tail`.

In the AIV/CCU/AICPU integration of the HCCL repository, the values are typically mapped to kernel input parameters as follows:

| API Output | Typical Kernel Input Parameter | Device-side Purpose |
| --- | --- | --- |
| `headOpCounterAddr` | `headCountMem` | Head counter address. The operator adds 1 before it starts, and the detection side reads it. |
| `tailOpCounterAddr` | `tailCountMem` | Tail counter address. The operator adds 1 after it completes, and the detection side reads it. |
| `addOneMemAddr` | `addOneMem` | Address of the constant 1, used as the source address for atomic add or LocalReduce. |

An address of 0 indicates that detection is not enabled or that address acquisition failed, and the kernel should skip the counting logic. The host side is recommended to cache the result of this API by communicator to avoid querying on every kernel input parameter delivery. The result should be re-obtained after communicator destruction or resumption. The detection threshold should be greater than the time consumed by normal queuing, NotifyWait, and other operations; otherwise, false positives may occur during normal waiting.

## Prototype

```c
HcclResult HcclStuckDetectGetCounterAddr(
    HcclComm comm, uint64_t *headOpCounterAddr, uint64_t *tailOpCounterAddr, uint64_t *addOneMemAddr)
```

## Parameters

| Parameter | Input/Output | Description |
| --- | --- | --- |
| comm | Input | Communicator handle. Only V2 communicators are supported.<br>For the definition of the **HcclComm** type, see [HcclComm](../../../comm_mgr_c/data_type_definition/HcclComm.md). |
| headOpCounterAddr | Output | Device address of the head counter. Returns **0** when detection is not enabled or an exception occurs during acquisition. |
| tailOpCounterAddr | Output | Device address of the tail counter. Returns **0** when detection is not enabled or an exception occurs during acquisition. |
| addOneMemAddr | Output | Device address of the constant 1, used for count reduction. Returns **0** when detection is not enabled or an exception occurs during acquisition. |

## Return Value

[HcclResult](../../../comm_mgr_c/data_type_definition/HcclResult.md): Returns `HCCL_SUCCESS` on success; otherwise, returns the corresponding error code.

- `HCCL_E_PTR`: `comm` or any output pointer is null, or the internal communicator/manager is null.
- `HCCL_E_NOT_SUPPORT`: A legacy communicator is passed in.
- `HCCL_E_INTERNAL`: The communicator information is invalid/unavailable, the counter address is invalid, or an exception occurs during the counter query process.
- `HCCL_E_MEMORY`: Counter pool allocation fails or slots are exhausted.
- When the detection switch is off, `HCCL_SUCCESS` is returned and all three output parameters are 0.

## Constraints

- Only V2 communicators are supported. A legacy communicator returns `HCCL_E_NOT_SUPPORT`.
- This API can only be called on the host side. The returned addresses are device virtual addresses. The host side must not directly dereference them and should pass them to the device side through kernel input parameters.
- It is recommended to place the three outputs into the same kernel input parameter structure for delivery. When the device side reads head/tail, it processes them as `int32_t`. `addOneMemAddr` is passed only as the address of the constant 1.
- Even if a non-zero address has been obtained, the host side cannot read the counter through ordinary memory access. The counter is accessed by the device-side kernel or CCU.
- Whether stuck detection is enabled is controlled by `stuck_detection:on/off` in `HCCL_DFS_CONFIG`, and it is enabled by default. The value is case-sensitive.
- When `cluster_heartbeat` is closed, the heartbeat link is not established and no broadcast is sent to the peer. However, the `ClusterMonitor` monitoring thread may still be started or reused, and the API may still return a valid address and participate in local detection.
- Stuck detection depends on the `ClusterMonitor` background thread for sampling. Currently, a communicator with `rankSize == 1` is not registered with `ClusterMonitor`. A pure single-rank process does not start the detection thread, and the count is not sampled. If another multi-rank communicator on the same device has started the thread, the lazily allocated count of the single-rank communicator may be sampled by that thread, but this is not guaranteed. A valid address returned by the API alone cannot be used to conclude that detection has taken effect.
- The returned addresses are valid only while `comm` is alive. They must not be used after communicator destruction. After slots are reclaimed, they may be reused by other communicators.
- This API must not be called concurrently with `HcclCommDestroy`.

## Example

### Obtaining and Passing on the Host Side

The host side obtains the addresses and delivers them as kernel input parameters:

```c
// Kernel input parameters: filled by the host side and used by the device-side kernel.
typedef struct {
    uint64_t headCountMem;
    uint64_t tailCountMem;
    uint64_t addOneMem;
    uint32_t counterMemSize;
    uint32_t isEnableCounter;
} StuckDetectKernelArgs;

// Precondition: comm has been initialized as a V2 communicator by the communicator creation API.
HcclComm comm = nullptr; // Placeholder: replace with an initialized V2 communicator handle.
if (comm == nullptr) {
    return HCCL_E_PTR;
}
uint64_t headOpCounterAddr = 0;
uint64_t tailOpCounterAddr = 0;
uint64_t addOneMemAddr = 0;

HcclResult ret = HcclStuckDetectGetCounterAddr(
    comm, &headOpCounterAddr, &tailOpCounterAddr, &addOneMemAddr);
if (ret != HCCL_SUCCESS) {
    // Error handling.
    return ret;
}

StuckDetectKernelArgs args = {};
args.headCountMem = headOpCounterAddr;
args.tailCountMem = tailOpCounterAddr;
args.addOneMem = addOneMemAddr;
args.counterMemSize = sizeof(int32_t);
args.isEnableCounter =
    (headOpCounterAddr != 0 && tailOpCounterAddr != 0 && addOneMemAddr != 0) ? 1 : 0;

// Deliver args as kernel input parameters. The host side must not directly dereference these addresses.
```

### Use on the Device Side

The device-side kernel reads the counters (pseudocode):

```c
// args is the kernel input parameter delivered by the host side.
if (args->isEnableCounter != 0) {
    volatile int32_t *head = (volatile int32_t *)(uintptr_t)args->headCountMem;
    volatile int32_t *tail = (volatile int32_t *)(uintptr_t)args->tailCountMem;
    int32_t headValue = *head;
    int32_t tailValue = *tail;
    // Determine whether the communicator continues to advance according to head - tail.
}

// args->addOneMem points to the constant 1, used as the source address for adding 1 to the head/tail count.
```
