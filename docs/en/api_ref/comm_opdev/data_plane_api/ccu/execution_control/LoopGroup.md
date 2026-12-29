# LoopGroup

<!-- md-trans-meta sourceCommit=ae8853368d7d40349ca3d85c71c85b4c03169bf6 translatedAt=2026-09-28T08:04:06.890Z pushedAt=2026-09-30T06:46:42.938Z -->

## Supported Products

<!-- npu="960" id6 -->
- Ascend 960DT products: Supported
<!-- end id6 -->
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

## Description

Organizes multiple `ccu::Loop` objects into a group to share the same **LoopEngine** resource pool, preventing resource exhaustion caused by multiple independent `Loop` objects each exclusively occupying the LoopEngine. This API is a hardware LoopGroup class in the CCU kernel.

When constructing `ccu::LoopGroup`, each `Loop` in the passed `loops` list is automatically added to the group.

## Class Definition

```cpp
namespace hcomm {
namespace ccu {

class LoopGroup {
public:
    // Construction method: config-based (group parameters are known at registration time).
    LoopGroup(const CcuLoopGroupConfig &loopGroupCfg, uint32_t maxLoopNum,
              const std::vector<Loop> &loops);
    // Construction method: cfg-based (group parameters are known at registration time).
    LoopGroup(const CcuLoopGroupCfg &loopGroupCfg, uint32_t maxLoopNum, const std::vector<Loop>& loops);

    // Construction method: V1 var-based (group parameters are determined by variables at runtime).
    LoopGroup(Variable &parallelCfg, Variable &offsetCfg, uint32_t maxLoopNum,
              const std::vector<Loop> &loops);
    // Construction method: V2 var-based (register offsets are configurable).
    LoopGroup(Variable &parallelCfgV2, Variable &offsetCfgV2, Variable &varOffsetCfg, uint32_t maxLoopNum,
              const std::vector<Loop> &loops);
};

} // namespace ccu
} // namespace hcomm
```

## Parameters

### Construction: config-based

| Parameter | Input/Output | Description |
| --- | --- | --- |
| `loopGroupCfg` | Input | LoopGroup configuration, of the `CcuLoopGroupConfig` type. See the following table for the field descriptions. |
| `maxLoopNum` | Input | Maximum number of loops that this group can hold. The framework reserves the LoopEngine resource pool capacity accordingly. |
| `loops` | Input | List of `ccu::Loop` objects to be added to this group. Each loop in the list is automatically registered to the group in the `LoopGroup` constructor. |

### Construction: cfg-based

<!-- npu="950" id7 -->
> [!NOTE] Note
> Ascend 950PR&950DT products do not support this construction method.
<!-- end id7 -->

| Parameter | Input/Output | Description |
| --- | --- | --- |
| `loopGroupCfg` | Input | LoopGroup configuration, of the `CcuLoopGroupCfg` type. For the meaning of each field, see [CcuLoopGroupCfg](#cculoopgroupcfg). |
| `maxLoopNum` | Input | Maximum number of loops that this group can hold. The framework reserves the LoopEngine resource pool capacity accordingly. |
| `loops` | Input | List of `ccu::Loop` objects to be added to this group. Each loop in the list is automatically registered to the group in the `LoopGroup` constructor. |

### Construction: V1 var-based

| Parameter | Input/Output | Description |
| --- | --- | --- |
| `parallelCfg` | Input | Parallel configuration variable, which determines the parallel parameters at runtime. This parameter contains 64 bits, where [47:41] indicates the number of loop instructions contained in the loop group, [54:48] indicates the loop offset at which the loop instructions contained in the loop group start automatic loop unrolling, and [61:55] indicates the number of times the loop needs to be unrolled. For example, parallelCfg[47:41]=4 indicates that the program contains 4 loop instructions, parallelCfg[54:48]=1 indicates that unrolling starts from the loop numbered 1, and parallelCfg[61:55]=3 indicates that loop1, loop2, and loop3 are each copied and unrolled 3 times, while loop0 is not copied. After unrolling, the total number of loops is 4 + (4-1) * 3 = 13. |
| `offsetCfg` | Input | Offset configuration variable, which determines the offset parameters at runtime. This parameter contains 64 bits, where [9:0] indicates the event resource offset used after the loop is unrolled, [20:10] indicates the CcuBuffer resource offset used after the loop is unrolled, and [52:21] indicates the address accumulation offset used by each data transfer instruction after the loop is unrolled. |
| `maxLoopNum` | Input | Same as construction: config-based. |
| `loops` | Input | Same as construction: config-based. |

### Construction: V2 var-based

<!-- npu="950" id8 -->
> [!NOTE] Note
> Ascend 950PR&950DT products do not support this construction method.
<!-- end id8 -->

| Parameter | Input/Output | Description |
| --- | --- | --- |
| `parallelCfgV2` | Input | V2 parallel configuration variable, which determines the parallel parameters at runtime. This parameter contains 64 bits, where [9:0] indicates the number of loop instructions contained in the loop group, [18:10] indicates the offset at which automatic unrolling starts among the loop instructions contained in the loop group (that is, from which loop the automatic unrolling needs to be performed), and [27:19] indicates the number of times the loop needs to be unrolled. For example, parallelCfgV2[9:0]=4 indicates that the program contains 4 loop instructions, parallelCfgV2[18:10]=1 indicates that unrolling starts from the loop numbered 1, and parallelCfgV2[27:19]=3 indicates that loop1, loop2, and loop3 are each copied and unrolled 3 times, while loop0 is not copied. After unrolling, the total number of loops is 4 + (4-1) * 3 = 13. |
| `offsetCfgV2` | Input | V2 offset configuration variable, which determines the offset parameters at runtime. This parameter contains 64 bits, where [9:0] indicates the event resource offset used after the loop is unrolled, [20:10] indicates the CcuBuffer resource offset used after the loop is unrolled, and [52:21] indicates the address accumulation offset used by each data transfer instruction after the loop is unrolled. |
| `varOffsetCfg` | Input | Register offset configuration variable. Only [31:0] are the valid bits. |
| `maxLoopNum` | Input | Maximum number of loops that this group can hold. The framework reserves the LoopEngine resource pool capacity accordingly. |
| `loops` | Input | List of `ccu::Loop` objects to be added to this group. Each loop in the list is automatically registered to the group in the `LoopGroup` constructor. |

### CcuLoopGroupConfig

Fields in the parameter structure used by the config-based construction method are as follows:

| Field | Type | Description |
| --- | --- | --- |
| `cloneNum` | `uint32_t` | Number of parallel clones, specifying the number of instances executed concurrently within the group. |
| `cloneLoopOffset` | `uint32_t` | Loop offset between clone instances. |
| `addrOffset` | `uint32_t` | Byte offset of `Address` between clone instances. |
| `ccuBufferOffset` | `uint32_t` | Slice offset of `CcuBuffer` between clone instances. |
| `eventOffset` | `uint32_t` | Bit offset of `Event` slots between clone instances. |

### CcuLoopGroupCfg

Parameter structure used by the cfg-based construction method. The fields are as follows:

| Field | Type | Description |
| --- | --- | --- |
| `header` | `CcuCfgHeader` | Version header structure. Users do not need to set it; it is automatically initialized when the LoopGroup is constructed. |
| `cloneNum` | `uint32_t` | Number of parallel clones, specifying the number of instances executed concurrently within the group. |
| `cloneLoopOffset` | `uint32_t` | Loop offset between clone instances. |
| `addrOffset` | `uint32_t` | Byte offset of `Address` between clone instances. |
| `ccuBufferOffset` | `uint32_t` | Slice offset of `CcuBuffer` between clone instances. |
| `eventOffset` | `uint32_t` | Bit offset of `Event` slots between clone instances. |
| `varOffset` | `uint32_t` | Bit offset of register slots between clone instances. |

## Exceptions

When `ccu::LoopGroup` fails to be constructed, an exception is thrown (carrying a [CcuResult](../../../datatype_definition/CcuResult.md) error code). Common causes:

| Cause | Error Code |
| --- | --- |
| `maxLoopNum` is 0, or the runtime configuration variable for var-based construction is empty. | `CCU_E_PARA` |
| The number of loops actually added exceeds `maxLoopNum` (insufficient LoopEngine pool capacity). | `CCU_E_PARA` |
| Insufficient physical resources (XN/GSA/CKE/MS, etc.). | `CCU_E_UNAVAIL`, etc. |
| Constructed inside a hardware Loop body or a Func body. | `CCU_E_INTERNAL` |

## Constraints

- When `ccu::LoopGroup` is constructed, it immediately traverses the `loops` list and registers each loop to the group. After registration, the group members cannot be modified.
- `ccu::LoopGroup` cannot be constructed inside a hardware Loop body or a Func body; otherwise, an exception carrying `CCU_E_INTERNAL` is thrown.
- The `ccu::Loop` objects in the `loops` list must have been constructed (that is, the body has been recorded) before the `ccu::LoopGroup` is constructed.
- Different `ccu::LoopGroup` objects can reuse the same `ccu::Loop` object; multiple groups share the instructions and resources corresponding to that loop.
- The same `ccu::Loop` object must not be used more than once in the same `ccu::LoopGroup`; otherwise, a resource conflict occurs at execution time.
- The body constraints of each loop in a group are the same as those of an independent `ccu::Loop` (see the constraints in [Loop](Loop.md)).
- `maxLoopNum` must be greater than 0. If it is 0, construction fails directly (`CCU_E_PARA`).
- `maxLoopNum` should be greater than or equal to the actual size of the `loops` list (that is, the number of loops that will actually be added to the group, including those reused by unrolling). If it is too small, adding loops later will fail due to insufficient LoopEngine pool capacity (`CCU_E_PARA`).
- When constructing `ccu::LoopGroup` in a var-based manner, ensure that the value of `parallelCfg` meets the runtime expectations. Bits [47:41] indicate the number of `ccu::Loop` objects contained in `loops` at construction time, and this value must equal the size of `loops`. Bits [54:48] indicate the loop ID to be automatically unrolled, and this ID must be less than or equal to the number of `ccu::Loop` objects. Bits [61:55] indicate the unrolling count. After unrolling all loops that need to be unrolled according to this value, the total number of loops obtained must be less than or equal to the value of `maxLoopNum`.
<!-- npu="950" id9 -->
- For Ascend 950PR&950DT products: the number of `ccu::Loop` objects directly defined in `loops` (`parallelCfg[47:41]`) must not exceed 127. The total number of `ccu::Loop` objects after unrolling must not exceed 128 (that is, the total after unrolling must be less than or equal to `maxLoopNum`, and the upper limit of `maxLoopNum` is 128).
<!-- end id9 -->
<!-- npu="960" id10 -->
- For Ascend 960DT products: the V2 var-based construction uses `parallelCfgV2`, in which bits [9:0] indicate the number of `ccu::Loop` objects directly defined in `loops`. The upper limit of the LoopEngine resource pool is 512; both the number of directly defined loops and the total number of `ccu::Loop` objects after unrolling must be less than or equal to `maxLoopNum`, and the upper limit of `maxLoopNum` is 512.
<!-- end id10 -->

## Example

```cpp
using namespace hcomm::ccu;

// Scenario: Two loops share the LoopEngine resource pool.
CcuResult MyKernel(CcuKernelArg arg) {
    Variable r1, r2, numA, numB;
    numA = 10; numB = 20;

    Func body1([&] { r1 = numA + numB; });
    Func body2([&] { r2 = numA + numA; });

    CcuLoopConfig cfg1;
    cfg1.addrOffset = 0;
    cfg1.iterNum = 2;
    Loop l1(cfg1, body1);

    CcuLoopConfig cfg2;
    cfg2.addrOffset = 0;
    cfg2.iterNum = 3;
    Loop l2(cfg2, body2);

    // Organize l1 and l2 into a LoopGroup to share the LoopEngine resource pool.
    CcuLoopGroupConfig grpCfg;
    grpCfg.cloneNum = 0;
    grpCfg.cloneLoopOffset = 0;
    grpCfg.addrOffset = 0;
    grpCfg.ccuBufferOffset = 0;
    grpCfg.eventOffset = 0;
    LoopGroup g(grpCfg, /*maxLoopNum=*/2, {l1, l2});

    return CCU_SUCCESS;
}
```

When constructing a loop or loop group directly based on a variable, ensure that the value of the variable meets the instruction requirements.

```cpp
CcuResult CcuLoopAddDemoKernel(CcuKernelArg arg)
{
    using namespace ccu;
    auto* args = static_cast<CcuLoopAddKernelArg*>(arg);

    Variable numA{}, numB{}, r1{}, r2{};
    numA = args->numA;
    numB = args->numB;

    // ========== LoopGroup variable-based ==========
    Variable varLoopParam1{}, varLoopParam2{}, varParallel{}, varOffset{};

    // loopParam: ctxId[52:45] | gsaOffset[44:13] | iterNum[12:0]
    varLoopParam1 = 0x0000000002000003ULL; // gsaOffset=4096, iterNum=3
    varLoopParam2 = 0x0000000002000004ULL; // gsaOffset=4096, iterNum=4

    // repeatNum=2, repeatLoopIndex=1, totalLoopNum=2
    varParallel = 0x0101040000000000ULL;

    // gsaOffset=4096, msOffset=1, ckeOffset=1
    varOffset = 0x0000000200000401ULL;

    Func body1([&]() {
        r1 = numA + numB;
    });
    Func body2([&]() {
        r2 = numA + numB;
    });

    Loop loop1(varLoopParam1, body1);
    Loop loop2(varLoopParam2, body2);

    LoopGroup group(varParallel, varOffset, /*maxLoopNum=*/4, {loop1, loop2});

    return CcuResult::CCU_SUCCESS;
}
```
