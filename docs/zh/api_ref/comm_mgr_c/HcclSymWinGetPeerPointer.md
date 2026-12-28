# HcclSymWinGetPeerPointer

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

根据对称内存窗口资源句柄、偏移和对端标识，获取对称内存窗口中对应的地址指针。

<!-- npu="960,950" id7 -->
针对如下产品，在UB Memory场景下，对端标识为LSA WorldTeam的member ID，接口返回该LSA成员在对称VA空间中的地址指针。URMA场景不支持本接口，应使用[HcclSymWinGetRemoteAddr](HcclSymWinGetRemoteAddr.md)获取远端地址。若需在HOST侧获取对端Device地址，请参见[HcclSymWinGetPeerDevicePointer](HcclSymWinGetPeerDevicePointer.md)：
<!-- npu="960" id8 -->
- Ascend 960DT系列产品
<!-- end id8 -->
<!-- npu="950" id9 -->
- Ascend 950PR&950DT系列产品
<!-- end id9 -->
<!-- end id7 -->

<!-- npu="A3" id10 -->
针对Atlas A3系列产品，本接口支持HCCS链路通信场景，返回对应的有效地址指针；若窗口为URMA模式，本接口将返回错误并将*ptr置为nullptr，此时应改用[HcclSymWinGetRemoteAddr](HcclSymWinGetRemoteAddr.md)获取地址。
<!-- end id10 -->

## 函数原型

```c
HcclResult HcclSymWinGetPeerPointer(HcclCommSymWindow winHandle, size_t offset, uint32_t peerRank, void** ptr)
```

## 参数说明

| 参数名 | 输入/输出 | 描述 |
| --- | --- | --- |
| winHandle | 输入 | 对称内存窗口资源句柄。<br>HcclCommSymWindow类型的定义可参见[HcclCommSymWindow](./data_type_definition/HcclCommSymWindow.md)。 |
| offset | 输入 | 使用[HcclCommSymWinGet](HcclCommSymWinGet.md)获取到的偏移量。 |
| peerRank | 输入 | 对端标识。A3场景下为通信域rank ID，取值范围为[0, rankSize)；UB Memory场景下为LSA WorldTeam的member ID，取值范围为[0, lsaTeamSize)。 |
| ptr | 输出 | 指向“对称内存窗口中对应地址”的指针。 |

## 返回值

[HcclResult](./data_type_definition/HcclResult.md)：接口成功返回HCCL_SUCCESS，其他失败。

## 约束说明

<!-- npu="A3" id11 -->
- 针对Atlas A3系列产品，仅支持HCCS链路通信场景。
<!-- end id11 -->
<!-- npu="960,950" id12 -->
- UB Memory场景会在运行时校验输入参数，member ID超出`[0, lsaTeamSize)`时返回`HCCL_E_PARA`。
- 上述约束仅适用于如下产品：
  <!-- npu="960" id13 -->
  - Ascend 960DT系列产品
  <!-- end id13 -->
  <!-- npu="950" id14 -->
  - Ascend 950PR&950DT系列产品
  <!-- end id14 -->
<!-- end id12 -->
- 该接口仅支持通信算子展开模式为AI CPU的场景。
- 该接口仅支持在Device侧调用。

## 调用示例

HOST侧注册完对称内存window以后，将window作为AI CPU kernel的参数传递到AI CPU kernel，该函数需要编译到Device AI CPU侧执行，以下是伪代码描述：

```c
AicpuKernelFunc(param)：
// 从param中获取对称window
HcclCommSymWindow temp_win = param.win;
void *src_ptr;
void *dest_ptr;
int srcRankId = 0;
int destRankId = 1;
// A3场景使用win + offset + rank ID获取对应地址
HcclSymWinGetPeerPointer(temp_win, 0, srcRankId, &src_ptr);
HcclSymWinGetPeerPointer(temp_win, 0, destRankId, &dest_ptr);
// 获取出来的地址可以使用数据面local copy直接读写，thread和size需调用者准备好
HcommLocalCopyOnThread(thread, dest_ptr, src_ptr, size);
```
