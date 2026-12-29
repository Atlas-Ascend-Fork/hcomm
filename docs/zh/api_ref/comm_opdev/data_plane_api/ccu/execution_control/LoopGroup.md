# LoopGroup

## 产品支持情况

<!-- npu="960" id6 -->
- Ascend 960DT系列产品：支持
<!-- end id6 -->
<!-- npu="950" id1 -->
- Ascend 950PR&950DT系列产品：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- Atlas A3系列产品：不支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- Atlas A2系列产品：不支持
<!-- end id3 -->
<!-- npu="910" id4 -->
- Atlas训练系列产品：不支持
<!-- end id4 -->
<!-- npu="310p" id5 -->
- Atlas推理系列产品：不支持
<!-- end id5 -->

## 功能说明

CCU kernel内的硬件LoopGroup类，将多个`ccu::Loop`对象组织为一组，共享同一份LoopEngine资源池，避免多个独立`Loop`各自独占LoopEngine导致资源耗尽。

构造`ccu::LoopGroup`时，自动将传入的`loops`列表中的每个`Loop`加入该Group。

## 类定义

```cpp
namespace hcomm {
namespace ccu {

class LoopGroup {
public:
    // 构造方式：config-based（Group参数在注册期已知）
    LoopGroup(const CcuLoopGroupConfig &loopGroupCfg, uint32_t maxLoopNum,
              const std::vector<Loop> &loops);
    // 构造方式：cfg-based（Group参数在注册期已知）
    LoopGroup(const CcuLoopGroupCfg &loopGroupCfg, uint32_t maxLoopNum, const std::vector<Loop>& loops);

    // 构造方式：V1版本var-based（Group参数在运行期由Variable决定）
    LoopGroup(Variable &parallelCfg, Variable &offsetCfg, uint32_t maxLoopNum,
              const std::vector<Loop> &loops);
    // 构造方式：V2版本var-based（寄存器偏移可配置）
    LoopGroup(Variable &parallelCfgV2, Variable &offsetCfgV2, Variable &varOffsetCfg, uint32_t maxLoopNum,
              const std::vector<Loop> &loops);
};

} // namespace ccu
} // namespace hcomm
```

## 参数说明

### 构造方式：config-based

| 参数名 | 输入/输出 | 描述 |
| --- | --- | --- |
| `loopGroupCfg` | 输入 | LoopGroup配置，类型为`CcuLoopGroupConfig`，字段含义见下表。 |
| `maxLoopNum` | 输入 | 本Group最多容纳的Loop数量，框架据此预留LoopEngine资源池容量。 |
| `loops` | 输入 | 要加入本Group的`ccu::Loop`对象列表。列表中每个Loop会在`LoopGroup`构造函数内自动被注册到Group。 |

### 构造方式：cfg-based

<!-- npu="950" id7 -->
> [!NOTE]说明
> Ascend 950PR&950DT系列产品不支持此构造方式。
<!-- end id7 -->

| 参数名 | 输入/输出 | 描述 |
| --- | --- | --- |
| `loopGroupCfg` | 输入 | LoopGroup配置，类型为`CcuLoopGroupCfg`，字段含义见[CcuLoopGroupCfg](#cculoopgroupcfg)。 |
| `maxLoopNum` | 输入 | 本Group最多容纳的Loop数量，框架据此预留LoopEngine资源池容量。 |
| `loops` | 输入 | 加入本Group的`ccu::Loop`对象列表。列表中每个Loop会在`LoopGroup`构造函数内自动被注册到Group。 |

### 构造方式：V1版本var-based

| 参数名 | 输入/输出 | 描述 |
| --- | --- | --- |
| `parallelCfg` | 输入 | 并行配置Variable，运行期决定并行参数。该参数包含64bit，其中[47:41]表示loopgroup内包含的Loop指令个数，其中[54:48]表示Loopgroup中包含的Loop指令需要完成Loop自动展开的Loop偏移，其中[61:55]表示Loop需要展开的次数。举例：parallelCfg[47:41]=4表示程序中包含4个Loop指令，parallelCfg[54:48]=1表示从编号为1的Loop开始展开，parallelCfg[61:55]=3表示loop1，loop2，loop3分别复制展开3次，loop0不进行复制，经过展开后总Loop个数为4 + (4-1) * 3 = 13 |
| `offsetCfg` | 输入 | 偏移配置Variable，运行期决定偏移参数。 该参数包含64bit，其中[9:0]表示Loop进行展开后使用的Event资源偏移量，[20:10]表示Loop进行展开后使用的CcuBuffer资源偏移量，[52:21]表示Loop进行展开后各个数据传输类指令使用的Address累加的偏移量。|
| `maxLoopNum` | 输入 | 同构造方式：config-based。 |
| `loops` | 输入 | 同构造方式：config-based。 |

### 构造方式：V2版本var-based

<!-- npu="950" id8 -->
> [!NOTE]说明
> Ascend 950PR&950DT系列产品不支持此构造方式。
<!-- end id8 -->

| 参数名 | 输入/输出 | 描述 |
| --- | --- | --- |
| `parallelCfgV2` | 输入 | V2版本并行配置Variable，运行期决定并行参数。该参数包含64bit，其中[9:0]表示loopgroup内包含的Loop指令个数，其中[18:10]表示Loopgroup中包含的Loop指令中开始自动展开的偏移（即从第几个Loop开始需要完成自动展开），其中[27:19]表示Loop需要展开的次数。举例：parallelCfgV2[9:0]=4表示程序中包含4个Loop指令，parallelCfgV2[18:10]=1表示从编号为1的Loop开始展开，parallelCfgV2[27:19]=3表示loop1，loop2，loop3分别复制展开3次，loop0不进行复制，经过展开后总Loop个数为4 + (4-1) * 3 = 13 |
| `offsetCfgV2` | 输入 | V2版本偏移配置Variable，运行期决定偏移参数。该参数包含64bit，其中[9:0]表示Loop进行展开后使用的Event资源偏移量，[20:10]表示Loop进行展开后使用的CcuBuffer资源偏移量，[52:21]表示Loop进行展开后各个数据传输类指令使用的Address累加的偏移量。 |
| `varOffsetCfg` | 输入 | 寄存器偏移配置Variable，仅[31:0]为有效位。 |
| `maxLoopNum` | 输入 | 本Group最多容纳的Loop数量，框架据此预留LoopEngine资源池容量。 |
| `loops` | 输入 | 加入本Group的`ccu::Loop`对象列表。列表中每个Loop会在`LoopGroup`构造函数内自动被注册到Group。 |

### CcuLoopGroupConfig

config-based构造使用的参数结构，字段如下：

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `cloneNum` | `uint32_t` | 并行克隆数量，指定Group内并发执行的实例数。 |
| `cloneLoopOffset` | `uint32_t` | 克隆实例间Loop的偏移量。 |
| `addrOffset` | `uint32_t` | 克隆实例间`Address`的偏移字节数。 |
| `ccuBufferOffset` | `uint32_t` | 克隆实例间`CcuBuffer`切片的偏移片数。 |
| `eventOffset` | `uint32_t` | 克隆实例间`Event`槽位的偏移位数。 |

### CcuLoopGroupCfg

cfg-based构造使用的参数结构，字段如下：

| 字段 | 类型 | 描述 |
| --- | --- | --- |
| `header` | `CcuCfgHeader` | 版本头结构体，用户无需设置，构造LoopGroup时自动初始化。 |
| `cloneNum` | `uint32_t` | 并行克隆数量，指定Group内并发执行的实例数。 |
| `cloneLoopOffset` | `uint32_t` | 克隆实例间Loop的偏移量。 |
| `addrOffset` | `uint32_t` | 克隆实例间`Address`的偏移字节数。 |
| `ccuBufferOffset` | `uint32_t` | 克隆实例间`CcuBuffer`切片的偏移片数。 |
| `eventOffset` | `uint32_t` | 克隆实例间`Event`槽位的偏移位数。 |
| `varOffset` | `uint32_t` | 克隆实例间寄存器槽位的偏移位数。 |

## 异常

`ccu::LoopGroup`构造失败时抛出异常（携带[CcuResult](../../../datatype_definition/CcuResult.md)错误码）。常见原因：

| 原因 | 错误码 |
| --- | --- |
| `maxLoopNum`为0，或var-based构造的运行期配置Variable为空 | `CCU_E_PARA` |
| 实际加入的Loop数超过`maxLoopNum`（LoopEngine池容量不足） | `CCU_E_PARA` |
| 物理资源不足 | `CCU_E_UNAVAIL` 等 |
| 在硬件Loop body或Func body内构造 | `CCU_E_INTERNAL` |

## 约束说明

- `ccu::LoopGroup`构造时会立即遍历`loops`列表，将每个Loop注册到Group，注册后不可再修改Group成员。
- `ccu::LoopGroup`不可在硬件Loop body或Func body内构造，否则抛出携带`CCU_E_INTERNAL`的异常。
- `loops`列表中的`ccu::Loop`对象必须已在`ccu::LoopGroup`构造前完成构造（即body已记录）。
- 不同`ccu::LoopGroup`可复用同一个`ccu::Loop`对象，多个Group共享该Loop对应的指令与资源。
- 同一`ccu::LoopGroup`内不可重复使用同一个`ccu::Loop`对象，否则会导致执行时发生资源冲突。
- Group内各Loop的body约束与独立`ccu::Loop`相同（参见[Loop](Loop.md)的约束说明）。
- `maxLoopNum`必须大于0，为0时构造直接失败（`CCU_E_PARA`）。
- `maxLoopNum`应 ≥ `loops`列表实际大小（即真正会加入Group的Loop数，含展开复用）；偏小会导致后续加入Loop时因LoopEngine池容量不足而失败（`CCU_E_PARA`）。
- 通过var-based方式构造`ccu::LoopGroup`时，需要保证`parallelCfg`的值符合运行时预期，其中[47:41]位表示构造时`loops`中包含的`ccu::Loop`个数，该值需要等于`loops`的size；[54:48]位表示需要自动展开Loop ID，该ID的值需要小于等于`ccu::Loop`的个数；[61:55]位表示的展开次数，按照该值将所有需要展开的loop展开后，得到的loop总数需要小于等于`maxLoopNum`值。
<!-- npu="950" id9 -->
- Ascend 950PR&950DT系列产品：`loops`中直接定义的`ccu::Loop`个数（`parallelCfg[47:41]`）不可超过127，Loop展开后的总`ccu::Loop`个数不可超过128（即展开后总数需小于等于`maxLoopNum`，且`maxLoopNum`上限为128）。
<!-- end id9 -->
<!-- npu="960" id10 -->
- Ascend 960DT系列产品：V2版本var-based构造使用`parallelCfgV2`，其中[9:0]位表示`loops`中直接定义的`ccu::Loop`个数；LoopEngine资源池上限为512，直接定义与展开后的总`ccu::Loop`个数均须小于等于`maxLoopNum`，且`maxLoopNum`上限为512。
<!-- end id10 -->

## 调用示例

```cpp
using namespace hcomm::ccu;

// 场景：两个Loop共享LoopEngine资源池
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

    // 将l1, l2 组织成LoopGroup，共享LoopEngine 资源池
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

基于variable直接构建loop/loopgroup，要保证variable的值符合指令要求。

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

    // loopParam: ctxId[52:45] | addrOffset[44:13] | iterNum[12:0]
    varLoopParam1 = 0x0000000002000003ULL; // addrOffset=4096, iterNum=3
    varLoopParam2 = 0x0000000002000004ULL; // addrOffset=4096, iterNum=4

    // repeatNum=2, repeatLoopIndex=1, totalLoopNum=2
    varParallel = 0x0101040000000000ULL;

    // addrOffset=4096, ccuBufferOffset=1, eventOffset=1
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
