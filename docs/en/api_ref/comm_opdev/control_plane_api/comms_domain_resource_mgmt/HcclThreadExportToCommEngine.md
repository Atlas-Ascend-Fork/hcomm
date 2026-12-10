# HcclThreadExportToCommEngine

## Supported Products

<!-- npu="950" id1 -->
- Ascend 950PR&950DT products: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- Atlas A3 products: Supported
<!-- end id2 -->
<!-- npu="910b" id3 -->
- Atlas A2 products: Supported
<!-- end id3 -->
<!-- npu="910" id4 -->
- Atlas training products: Not supported
<!-- end id4 -->
<!-- npu="310p" id5 -->
- Atlas inference products: Not supported
<!-- end id5 -->

## Description

Exports allocated communication threads in a communicator to a specified communication engine and returns thread handles that can be directly used by the target engine.

## Function Prototype

```c
HcclResult HcclThreadExportToCommEngine(HcclComm comm, uint32_t threadNum, const ThreadHandle *threads,
    CommEngine dstCommEngine, ThreadHandle *exportedThreads)
```

## Parameters

| Parameter | Input/Output | Description |
| --- | --- | --- |
| comm | Input | Communicator handle.<br>For the definition of the HcclComm type, see [HcclComm](../../../comm_mgr_c/data_type_definition/HcclComm.md). |
| threadNum | Input | Number of communication threads to export. |
| threads | Input | Array of communication thread handles to export. The length must be **threadNum**. |
| dstCommEngine | Input | Target communication engine type.<br>For the definition of the CommEngine type, see [CommEngine](../../datatype_definition/CommEngine.md). |
| exportedThreads | Output | Array of exported communication thread handles. The length must be **threadNum**.<br>On success, each element is a thread handle that can be directly used by the target communication engine. |

## Return Value

[HcclResult](../../../comm_mgr_c/data_type_definition/HcclResult.md): The API returns **HCCL_SUCCESS** on success, and other values on failure.

- `HCCL_E_PTR`: `comm`, `threads`, or `exportedThreads` is a null pointer.
- `HCCL_E_PARA`: `threadNum` or `dstCommEngine` is invalid.
- `HCCL_E_NOT_FOUND`: A thread handle in `threads` is not created, has been released, or cannot be mapped to the target engine.

## Constraints

1. The returned communication thread handles are managed by the library. Callers must not release them.

2. The CommEngine ranges supported by each product form are as follows:

   <!-- npu="950" id6 -->
   - Ascend 950PR&950DT products:
     - COMM_ENGINE_CPU_TS
     - COMM_ENGINE_AICPU_TS
   <!-- end id6 -->

   <!-- npu="A3" id7 -->
   - Atlas A3 products:
     - COMM_ENGINE_CPU_TS
     - COMM_ENGINE_AICPU_TS
   <!-- end id7 -->

   <!-- npu="910b" id8 -->
   - Atlas A2 products:
     - COMM_ENGINE_CPU_TS
     - COMM_ENGINE_AICPU_TS
   <!-- end id8 -->

3. `comm` must be a valid communicator handle (obtained from a communicator creation API and remain valid during the call). Do not pass null pointers, dangling pointers, or destroyed handles.
4. This API supports only `THREAD_TYPE_TS` (TS type) communication threads.
5. Exporting the same communication thread to the same target engine repeatedly returns the same exported thread handle and does not create a duplicate.
6. Export operations for the same ThreadHandle must be serialized. Export operations for different ThreadHandles can be performed concurrently.

## Example

```c
// comm and aicpuThread are the allocated communicator and communication thread to export.
ThreadHandle threads[1] = {aicpuThread};
ThreadHandle exportedThreads[1];
HcclResult ret = HcclThreadExportToCommEngine(comm, 1, threads, COMM_ENGINE_CPU_TS, exportedThreads);
if (ret != HCCL_SUCCESS) {
    // Error handling.
}
```

For a more complete example, see [HcclThreadAcquire](./HcclThreadAcquire.md).
