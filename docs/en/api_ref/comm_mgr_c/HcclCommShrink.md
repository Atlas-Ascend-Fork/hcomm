# HcclCommShrink

<!-- md-trans-meta sourceCommit=70d211f5ae602c3b3eabf6c820310b3215136bc3 translatedAt=2026-12-07T11:12:22.331Z pushedAt=2026-12-18T03:12:45.291Z nl=2 -->

> [!NOTE] Note
> This API is an experimental feature identified by the `HCCL_EXPERIMENTAL` macro. Future versions may adjust, rename, or remove it without prior notice, and backward compatibility is not promised. It does not generate compile-time warnings by default. To enable experimental feature warnings, define `HCCL_ENABLE_EXPERIMENTAL_WARNING`. After warnings are enabled, if the compilation option also enables `-Werror` (or MSVC `/WX`), the warning must be suppressed locally at the call site.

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
<!-- npu="310p" id4 -->
- Atlas inference products: Not supported
<!-- end id4 -->
<!-- npu="910" id5 -->
- Atlas training products: Not supported
<!-- end id5 -->

## Function Description

Removes specified ranks from an existing communicator and creates a smaller new communicator from the alive ranks. This API does not modify the communicator passed in in place; instead, it returns a new communicator handle through `newComm`.

After shrinking, rank numbers are renumbered consecutively in ascending order of the original communicator rank IDs. For example, if the original communicator contains ranks 0 to 7 and ranks 2 and 5 are removed, the original rank 3 becomes number 2 in the new communicator.

## Prototype

```c
HcclResult HcclCommShrink(
    HcclComm comm,
    const uint32_t *excludeRanksList,
    const uint32_t excludeRanksCount,
    const HcclCommConfig *config,
    uint32_t shrinkFlags,
    HcclComm *newComm)
```

## Parameters

| Parameter | Input/Output | Description |
| --- | --- | --- |
| comm | Input | Communicator handle to be shrunk. The communicator must be created by **rootInfo** and must be the current latest-generation communicator.<br>For the definition of the **HcclComm** type, see [HcclComm](./data_type_definition/HcclComm.md). |
| excludeRanksList | Input | Array of rank IDs to be removed. A rank ID is the number in the current communicator.<br>The array cannot be empty and cannot contain duplicate rank IDs or the caller itself. All alive ranks must pass in the same content. It is recommended to arrange the rank IDs in ascending order. |
| excludeRanksCount | Input | Number of ranks to be removed. The value range is (0, number of ranks in the current communicator). |
| config | Input | New communicator configuration.<br>When `NULL` is passed in, the parent communicator configuration is inherited. When it is not `NULL`, it is recommended to call [HcclCommConfigInit](HcclCommConfigInit.md) first to initialize it. Fields that are not explicitly set use default values. All alive ranks must pass in the same configuration.<br>For the definition of the **HcclCommConfig** type, see [HcclCommConfig](./data_type_definition/HcclCommConfig.md). |
| shrinkFlags | Input | Shrink flag. This is a reserved parameter and must be set to **0**. |
| newComm | Output | New communicator handle after shrinking. It is valid when the API succeeds.<br>For the definition of the **HcclComm** type, see [HcclComm](./data_type_definition/HcclComm.md). |

## Return Value

[HcclResult](./data_type_definition/HcclResult.md): The API returns **HCCL_SUCCESS** on success, and other values on failure.

| Return Value | Description |
| --- | --- |
| HCCL_SUCCESS | Shrink succeeds, and `newComm` returns a new communicator handle. |
| HCCL_E_PTR | `comm`, `excludeRanksList`, or `newComm` is a null pointer, or an internal object of the communicator is abnormal. |
| HCCL_E_PARA | The removal list is empty, the number of removed ranks is invalid, a rank ID is out of range, the removal list includes the caller itself, the configuration is invalid, or the derived communicator name is too long. |
| HCCL_E_NOT_SUPPORT | The communicator is created by rankTable, or the communicator passed in is not the current latest-generation communicator. |
| HCCL_E_INTERNAL | Failed to create the new communicator or initialize internal resources. |

## Constraints

- Only the Ascend 950PR&950DT products are supported.
- Only communicators created by **rootInfo** are supported. Communicators created by [HcclCommInitClusterInfo](HcclCommInitClusterInfo.md) or [HcclCommInitClusterInfoConfig](HcclCommInitClusterInfoConfig.md) do not support shrinking.
- Before shrinking, all related streams must be synchronized to ensure that there are no in-flight collective communication, point-to-point communication, or resource operations on `comm`.
- All alive ranks must call this API and pass in the same `excludeRanksList`, `excludeRanksCount`, and `config`.
- All participants must complete the call in the same round of shrinking. If any alive rank does not call the API or the parameters are inconsistent, the communicator member views of the ranks will be inconsistent.
- Removed ranks must not call this API.
- Each shrinking must be based on the current latest-generation communicator. After successful shrinking, the old communicator no longer supports further shrinking or expansion.
- If shrinking removes the root of the original communicator, the new communicator has no valid root after successful shrinking. Before subsequent expansion, an alive rank must call [HcclCommGetRootInfo](HcclCommGetRootInfo.md) to trigger root re-selection and distribute the new `rootInfo` to all expansion participants.
- This API does not support concurrent calls by multiple threads. The caller must ensure that calls to this API from different threads are executed serially.
- Compile-time warnings are not generated by default. If `HCCL_ENABLE_EXPERIMENTAL_WARNING` is defined to enable experimental feature warnings and the compilation option also enables `-Werror` (or MSVC `/WX`), the warning will cause compilation failure. Suppress the warning only near the call site and restore the warning setting after the call. For example, GCC/Clang can use `#pragma GCC diagnostic ignored "-Wattribute-warning"`, and MSVC can use `#pragma warning(disable: 4996)`.
- This API will not automatically destroy the old communicator. The business side should call [HcclCommDestroy](HcclCommDestroy.md) after confirming that the old communicator is no longer in use.
- After shrinking, resources such as symmetric memory windows, CCU instances, channels, and threads will not automatically migrate to the new communicator. They must be re-registered or re-obtained on the new communicator.
- `comm` must be a valid communicator handle. Passing in a null pointer, a wild pointer, or a destroyed handle is prohibited.

## Example

```c
// Experimental feature: This API may be adjusted or removed in future versions, and backward compatibility is not promised.
#define HCCLCHECK(cmd) do { HcclResult ret = (cmd); if (ret != HCCL_SUCCESS) { return ret; } } while (0)
#define ACLCHECK(cmd) do { aclError ret = (cmd); if (ret != ACL_SUCCESS) { return (HcclResult)ret; } } while (0)

// The communicator to be shrunk and the task stream are set by the service side based on the actual scenario.
HcclComm comm = NULL;
aclrtStream stream = NULL;
HcclComm newComm = NULL;

// Ensure that there are no in-flight tasks on the old communicator.
ACLCHECK(aclrtSynchronizeStream(stream));

// Remove ranks 2 and 5 from the original communicator. All surviving ranks must pass in the same list.
uint32_t excludeRanksList[] = {2, 5};
const uint32_t excludeRanksCount = 2;

// When config is NULL, the parent communicator configuration is inherited.
HCCLCHECK(HcclCommShrink(comm, excludeRanksList, excludeRanksCount, NULL, 0, &newComm));

// Use the new communicator to query rank information after shrinking.
uint32_t rankId = 0;
uint32_t rankSize = 0;
HCCLCHECK(HcclGetRankId(newComm, &rankId));
HCCLCHECK(HcclGetRankSize(newComm, &rankSize));
```
