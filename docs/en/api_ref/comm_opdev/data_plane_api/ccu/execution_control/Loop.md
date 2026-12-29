# Loop

<!-- md-trans-meta sourceCommit=ae8853368d7d40349ca3d85c71c85b4c03169bf6 translatedAt=2026-09-28T08:03:08.752Z pushedAt=2026-10-08T10:16:59.031Z -->

## Supported Products

<!-- npu="960" id6 -->
- Ascend 960DT products: Supported
<!-- end id6 -->
<!-- npu="950" id1 -->
- Ascend 950PR&950DT products: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- Atlas A3 products: Not Supported
<!-- end id2 -->
<!-- npu="910b" id3 -->
- Atlas A2 products: Not Supported
<!-- end id3 -->
<!-- npu="910" id4 -->
- Atlas training products: Not Supported
<!-- end id4 -->
<!-- npu="310p" id5 -->
- Atlas inference products: Not Supported
<!-- end id5 -->

## Description

Hands the loop body to the CCU LoopEngine hardware unit for automatic iteration. This API is a hardware loop class in the CCU kernel. When a `ccu::Loop` object is constructed, the body is recorded immediately (the body lambda is executed once during construction). At runtime, the hardware automatically advances the iteration, so there is no need to manually write address increment or counter update logic in the body.

Compared with a software loop ([CCU_WHILE](CCU_WHILE.md)), a hardware loop does not re-execute the body instructions in each iteration. Instead, the LoopEngine hardware unit automatically advances the address/buffer/event by offset. It is suitable for scenarios with a large number of iterations of the same structure where the body contains only local data movement operations, with minimal instruction overhead.

> [!CAUTION] Caution
> Constructing `ccu::Loop` alone only records the body and does not actually deliver the hardware loop instruction. You must add `Loop` to [`ccu::LoopGroup`](LoopGroup.md). During the registration phase, `LoopGroup` writes parameters such as `iterNum / addrOffset` and synthesizes the hardware loop instruction, after which the hardware actually iterates according to the configuration. If you write `Loop l(cfg, body);` directly without adding it to any LoopGroup, the body is executed only once (during recording at registration), and no loop effect is produced at runtime.

## Class Definition

```cpp
namespace hcomm {
namespace ccu {

class Loop {
public:
    // Construction method: config-based (iteration parameters are known at registration).
    Loop(const CcuLoopConfig &loopCfg, const Func &func);
    // Construction method: cfg-based (iteration parameters are known at registration).
    Loop(const CcuLoopCfg &loopCfg, const Func &func);

    // Construction method: var-based (iteration parameters are determined by a Variable at runtime).
    Loop(Variable &loopCfg, const Func &func);
    // Construction method: var-based (iteration count and address offset are configurable).
    Loop(Variable &iterNum, Variable &addrOffset, const Func &func);
};

} // namespace ccu
} // namespace hcomm
```

## Parameters

### Construction: config-based

| Parameter | Input/Output | Description |
| --- | --- | --- |
| `loopCfg` | Input | Loop configuration. The type is `CcuLoopConfig`. For the meaning of each field, see the following table. The iteration count and address offset are determined during kernel registration. |
| `func` | Input | Loop body. The type is `ccu::Func`, which must be a `Func` with no input parameters (a lambda with no parameters). During construction, the body lambda is executed once immediately. |

### Construction: cfg-based

<!-- npu="950" id7 -->
> [!NOTE] Note
> Ascend 950PR&950DT products do not support this construction method.
<!-- end id7 -->

| Parameter | Input/Output | Description |
| --- | --- | --- |
| `loopCfg` | Input | Loop configuration. The type is `CcuLoopCfg`. For the meaning of each field, see [CcuLoopCfg](#cculoopcfg). The iteration count and address offset are determined during kernel registration. |
| `func` | Input | Loop body. The type is `ccu::Func`, which must be a `Func` with no input parameters (a lambda with no parameters). During construction, the body lambda is executed once immediately. |

### Construction: var-based (iteration parameters determined by Variable at runtime)

| Parameter | Input/Output | Description |
| --- | --- | --- |
| `loopCfg` | Input | Loop configuration. The type is `ccu::Variable`. Parameters such as the iteration count are determined by the variable value at runtime. This parameter contains 64 bits, where [12:0] indicates the iteration count of the loop (must be greater than 0), [44:13] indicates the address offset used by data transfer instructions in each iteration of the loop, data address = value of the address register + [44:13] × iteration count, and [52:45] indicates **EngineID** used by the loop. The user must fill in 0, and the runtime framework fills in this value. |
| `func` | Input | Same as construction: config-based. |

### Construction: var-based (iterations and offset configurable)

<!-- npu="950" id8 -->
> [!NOTE] Note
> Ascend 950PR&950DT products do not support this construction method.
<!-- end id8 -->

| Parameter | Input/Output | Description |
| --- | --- | --- |
| `iterNum` | Input | Loop iteration count configuration, of the `ccu::Variable` type. This parameter contains 64 bits, where [12:0] are the valid bits (must be greater than 0). |
| `addrOffset` | Input | Loop address offset configuration, of the `ccu::Variable` type. This parameter contains 64 bits, where [31:0] are the valid bits. |
| `func` | Input | Loop body. The type is `ccu::Func`, which must be a `Func` with no input parameters (a lambda with no parameters). During construction, the body lambda is executed once immediately. |

### CcuLoopConfig

Fields in the parameter structure used by the config-based construction method are as follows:

| Field | Type | Description |
| --- | --- | --- |
| `addrOffset` | `uint64_t` | Number of bytes by which `Address` in the body is automatically offset per iteration. The value range is 0 to 4294967295. |
| `iterNum` | `uint64_t` | Total number of iterations. Must be greater than 0. The value range is 1 to 8191. |

### CcuLoopCfg

Fields in the parameter structure used by the cfg-based construction method are as follows:

| Field | Type | Description |
| --- | --- | --- |
| `header` | `CcuCfgHeader` | Version header structure. Users do not need to set it; it is automatically initialized when the Loop is constructed. |
| `addrOffset` | `uint64_t` | Number of bytes by which `Address` in the body is automatically offset per iteration. The value range is 0 to 4294967295. |
| `iterNum` | `uint64_t` | Total number of iterations. Must be greater than 0, and the value range is 1 to 8191. |

## Exceptions

When `ccu::Loop` fails to be constructed, an exception is thrown (carrying the [CcuResult](../../../datatype_definition/CcuResult.md) error code). Common causes:

| Cause | Error Code |
| --- | --- |
| The lambda of `func` has input parameters (Loop requires a lambda with no parameters). | `CCU_E_PARA` |
| Constructed inside a hardware Loop body or a Func body. | `CCU_E_INTERNAL` |
| Insufficient hardware resources, etc. | `CCU_E_UNAVAIL`, etc. |

## Constraints

- During construction of `ccu::Loop`, the body is recorded immediately. After construction is complete, no more content can be appended to the loop.
- The `Func` lambda of the body must have no input parameters. If it has input parameters, an exception is thrown during construction.
- `ccu::Loop` cannot be constructed inside a hardware Loop body or a Func body; otherwise, an exception carrying `CCU_E_INTERNAL` is thrown.
- The loop body has the following restrictions:
  - Will be rejected (returns `CCU_E_NOT_SUPPORT`): calling [EventRecord](../synchronization/EventRecord.md) (both overloads: `EventRecord(Event)` and `EventRecord(const char*)`, that is, [LocalNotifyRecord](../synchronization/LocalNotifyRecord.md)), [NotifyRecord](../synchronization/NotifyRecord.md), or [WriteVariableWithNotify](../synchronization/WriteVariableWithNotify.md) in the body. An exception carrying `CCU_E_NOT_SUPPORT` is thrown when the loop body exits (caught uniformly at the kernel registration entry, and the registration API returns `CCU_E_INTERNAL`).
  - Will throw an exception (error code `CCU_E_INTERNAL`): calling [CallFunc](CallFunc.md) (`ccu::CallFunc<F>`) in the body, or nesting software control flow macros such as [CCU_IF](CCU_IF.md), [CCU_ELSE](CCU_ELSE.md), [CCU_WHILE](CCU_WHILE.md), and [CCU_DO](CCU_DO.md) in the body.
- `ccu::Loop` must be added to `ccu::LoopGroup` before a hardware loop instruction can be delivered (for details, see [Description](#description)). Do not use it alone.
- Different `ccu::LoopGroup` objects can reuse the same `ccu::Loop` object; multiple groups share the instructions and resources corresponding to that loop.
- The same `ccu::Loop` object must not be used more than once in the same `ccu::LoopGroup`; otherwise, a resource conflict occurs at execution time.
- When constructing `ccu::Loop` in the single-Variable (var-based, `loopCfg`) manner, ensure that the value of `loopCfg` meets the runtime expectation, where bits [12:0] indicate the expected number of iterations (must be greater than 0), bits [44:13] indicate the expected address offset per iteration, and bits [52:45] indicate the **EngineID**. This **EngineID** must be reserved as 0 and the framework automatically assigns the **EngineID**.
- When constructing `ccu::Loop` with `CcuLoopConfig` (config-based) or `CcuLoopCfg` (cfg-based), ensure that `iterNum` is greater than 0; when constructing it in the single-Variable (var-based, `loopCfg`) manner, ensure that `loopCfg[12:0]` is greater than 0; when constructing it in the dual-Variable (`iterNum` + `addrOffset`) manner, ensure that `iterNum[12:0]` is greater than 0.

<!-- npu="960" id9 -->
- The cfg-based (`CcuLoopCfg`) and dual-Variable var-based (`iterNum` + `addrOffset`) construction methods are supported only on Ascend 960DT products (see [Supported Products](#supported-products)).
- When constructing `ccu::Loop` with `CcuLoopCfg` (cfg-based), `iterNum` must be greater than 0 with a value range of 1 to 8191, and `addrOffset` ranges from 0 to 4294967295.
- When constructing `ccu::Loop` in the dual-Variable (`iterNum` + `addrOffset`) manner, `iterNum[12:0]` must be greater than 0, and `addrOffset[31:0]` are the valid bits.
<!-- end id9 -->

## Example

```cpp
using namespace hcomm::ccu;

// Scenario: Move four consecutive 4 KB data blocks from HBM to the MS Buffer in sequence.
// The hardware loop automatically advances the address by addrOffset, so there is no need to manually increment the address.
CcuResult MyKernel(CcuKernelArg arg) {
    Variable r1, numA, numB;
    numA = 10;
    numB = 20;

    // Define the body: a lambda with no input parameters.
    Func body([&] {
        r1 = numA + numB;   // Perform addition in each iteration.
    });

    // config-based: fix 4 iterations, with the address offset by 4096 bytes per iteration.
    CcuLoopConfig cfg;
    cfg.addrOffset = 4096;
    cfg.iterNum = 4;
    Loop l(cfg, body);   // The body is recorded immediately at construction (but only the IR is recorded, and no hardware loop instruction is issued).

    // Key: It must be added to a LoopGroup before the loop instruction is actually issued.
    CcuLoopGroupConfig grpCfg{};   // In a single-Loop scenario, set all fields to 0.
    LoopGroup g(grpCfg, /*maxLoopNum=*/1, {l});

    return CCU_SUCCESS;
}
```
