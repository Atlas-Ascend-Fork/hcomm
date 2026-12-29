# ReadReduce

<!-- md-trans-meta sourceCommit=cca54d1cd891f10b71bb835d788da440620115a5 translatedAt=2026-09-28T07:55:06.119Z pushedAt=2026-09-30T04:04:07.673Z -->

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

Initiates a cross-rank read and in-place reduction operation in a CCU kernel. It reads data from the remote HBM through the established `ChannelHandle`, and merges the data with the existing data in the local HBM using the specified operator (`local = reduce(local, fetch_from_remote, opType)`). When the hardware completes the operation, bit `mask` of `event` is automatically set to 1. This API is asynchronous.

> [!NOTE] Note
> The parameter order follows the "destination first, source last" convention: `ReadReduce(ch, local, remote, ...)`, where `local` (the destination, which is also the accumulation end of the reduction) is in the second position, and `remote` (the source) is in the third position.

<!-- -->

> [!CAUTION] Caution
> All `ChannelHandle` objects used in the same kernel must belong to the same die. This API does not perform die verification at the call site, so it does not fail due to die inconsistency (the call site may still return `CCU_E_PTR` because no kernel is being registered, or `CCU_E_NOT_FOUND` because the handle is invalid; for details, see the return value table). Die consistency is uniformly verified by `HcommCcuKernelRegister` (based on all channels used during this kernel). If they are inconsistent, `HcommCcuKernelRegister` returns `CCU_E_PARA` instead of the return value of this API.

## Function Prototype

```cpp
namespace hcomm {
namespace ccu {
CcuResult ReadReduce(ChannelHandle ch, LocalAddr local, RemoteAddr remote,
                     Variable len, HcclDataType dataType, HcclReduceOp opType,
                     Event event, uint16_t mask = 1);
} // namespace ccu
} // namespace hcomm
```

## Parameters

| Parameter | Input/Output | Description |
| --- | --- | --- |
| ch | Input | Cross-rank channel handle (`ChannelHandle`). The die bound to the channel must belong to the same die as all channels in this kernel (uniformly verified in `HcommCcuKernelRegister`; for details, see the caution above). |
| local | Input/Output | Local HBM destination address (`LocalAddr`). A valid initial value must be written before the call; after the hardware completes, it is updated to the reduction result. |
| remote | Input | Remote HBM source address (`RemoteAddr`). |
| len | Input | Number of bytes to operate on, of type `Variable` (variable length at runtime). |
| dataType | Input | Data type. For values, see the `HcclDataType` enumeration. Only the following seven types are supported: `HCCL_DATA_TYPE_INT8`, `HCCL_DATA_TYPE_INT16`, `HCCL_DATA_TYPE_INT32`, `HCCL_DATA_TYPE_UINT32`, `HCCL_DATA_TYPE_FP16`, `HCCL_DATA_TYPE_FP32`, and `HCCL_DATA_TYPE_BFP16`. Other values are rejected and an exception is thrown (with an error code). |
| opType | Input | Reduction operator. For values, see the `HcclReduceOp` enumeration. Only `HCCL_REDUCE_SUM` (sum), `HCCL_REDUCE_MAX` (maximum), and `HCCL_REDUCE_MIN` (minimum) are supported. `HCCL_REDUCE_PROD` is not supported; passing it is rejected and an exception is thrown (with an error code). When the SUM operation is used, the sum result of low-precision input data is first promoted to a higher precision and then adjusted back to the same precision as the input data. |
| event | Input | Completion event object. When the hardware reduction read completes, `event[mask]` is automatically set. Downstream calls `EventWait(event, mask)` to wait. |
| mask | Input | 16-bit event mask. The default value is `1` (that is, bit0). |

## Return Value

[CcuResult](../../../datatype_definition/CcuResult.md): The API returns `CCU_SUCCESS` on success, and other values on failure.

| Return Value | Description |
| --- | --- |
| `CCU_SUCCESS` | The operation succeeds. |
| `CCU_E_PTR` | No kernel is currently in the registration phase (the API is called outside the kernel registration phase). |
| `CCU_E_NOT_FOUND` | The passed `local`/`remote`/`len`/`event` handle is not registered in the current kernel. |

> [!NOTE] Note
> This API does not return `CCU_E_PARA`; channel die inconsistency is reported by `HcommCcuKernelRegister` with `CCU_E_PARA`. If `dataType`/`opType` is outside the supported range (see the parameter description), an exception (carrying an error code) is thrown at runtime.

## Constraints

- `local` must have a valid initial value (such as 0 or negative infinity) written before the call; otherwise, the reduction result is undefined.
- The parameter order is local end (destination) first and remote end (source) second: `ReadReduce(ch, local, remote, ...)`.
- All `ChannelHandle` objects in the same kernel must belong to the same die. Channels of different dies cannot be mixed in the same kernel.
- The data volume (`len`) must satisfy `0 < len ≤ 256 MB` (256 MB = 268435456 bytes). If `len` is 0 or greater than 256 MB, the hardware does not support it and reports an error.
- This API is asynchronous. You must wait for the reduction to complete by calling `EventWait(event, mask)` before reading the result.

## Example

```cpp
using namespace hcomm::ccu;

// Scenario: Read from the remote HBM and perform FP16 SUM reduction with the local data.
CcuResult MyKernel(CcuKernelArg arg) {
    auto *params = static_cast<MyKernelArg *>(arg);  // CcuKernelArg is void*. Cast it to the user input parameter structure first.
    ChannelHandle ch = params->channelHandle;
    LocalAddr dst;      // dst must be pre-initialized with an initial value (such as 0.0).
    RemoteAddr remote;
    Variable len;
    Event evt;

    ReadReduce(ch, dst, remote, len, HCCL_DATA_TYPE_FP16, HCCL_REDUCE_SUM, evt);
    EventWait(evt);
    return CCU_SUCCESS;
}
```
