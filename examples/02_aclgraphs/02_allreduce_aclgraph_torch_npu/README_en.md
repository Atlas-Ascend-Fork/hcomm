# ACL Graph - AllReduce Capture and Replay (torch_npu + torch.distributed)

## Sample Overview

This sample demonstrates, at the PyTorch framework layer, how to capture `torch.distributed` collective communication into an ACL Graph and replay it multiple times. It is the counterpart of the [C++ sample](../01_allreduce_aclgraph) and relates to the following sections of the [ACL Graph Introduction](../../../docs/en/aclgraph/aclgraph_introduction.md):

- Section 2.1 capture lifecycle: `torch.npu.NPUGraph` wraps `aclmdlRICaptureBegin` / `aclmdlRICaptureEnd` / `aclmdlRIExecuteAsync` into the `with torch.npu.graph(g):` context and `g.replay()`.
- Sections 2.2 / 2.3 preparation and capture-time constraints: input tensors are statically allocated before capture; no synchronous memory operations and no queries of events already captured into the graph during capture.
- Section 5 multi-stream topology: HCCL's internal communication main stream and communication kernel dispatch stream are automatically included in the graph by the framework, so the user only needs to call `dist.all_reduce()` inside the context.
- Section 2.4 destruction order: call `graph.reset()` to release the ACL mempool first, then `destroy_process_group()` to go through the HCCL watchdog join.

Flow: the static input of rank k is filled with k (length equals the number of devices). `static_input * 2.0` and `all_reduce(sum)` are captured, and the result is copied back after `REPLAY_TIMES` (4 by default) replays.

## Directory Structure

```text
├── allreduce_aclgraph_demo.py   # Sample source file
└── Makefile                     # Run configuration file (no compilation needed)
```

## Environment Preparation

### Requirements

This sample depends on the ACL Graph capability and requires **CANN >= 8.5**. Supported products and cluster topologies are the same as the [C++ sample](../01_allreduce_aclgraph).

### Software Dependencies

- PyTorch and torch_npu: for the version compatibility matrix, see the [Ascend/pytorch repository](https://gitcode.com/Ascend/pytorch/blob/master/COMPATIBILITY.en.md). torch_npu must be 2.6.0 or later (NPUGraph support).
- CANN >= 8.5 with the CANN ops operator package installed. For installation steps, see the "Install the CANN Software Package" section in [Source Code Build](../../../docs/en/build/build.md).

If the HCOMM package built from this source repository is used to replace the HCOMM components in the CANN Toolkit, it must be built and installed in full mode and signature verification must be disabled. For details, see the "Software Dependencies" and "Disabling Signature Verification" sections of the [C++ sample](../01_allreduce_aclgraph).

### Configuring Environment Variables

```bash
# Set CANN environment variables, using the root user default installation path as an example
source /usr/local/Ascend/cann/set_env.sh
```

## Running the Sample

This sample is a Python script and does not need to be compiled. Execute the following command in the sample code directory to launch one process per Device through torchrun:

```bash
make run N=${RANK_SIZE}
```

Equivalent to:

```bash
torchrun --nproc_per_node=${RANK_SIZE} allreduce_aclgraph_demo.py
```

`RANK_SIZE` is the number of cluster devices. The default value of `make run` is 8.

## Sample Output

The input of each rank is filled with its rankId. `all_reduce(sum)` sums `2 * rankId` across ranks, so the expected result is `2 * sum(0..N-1) = N * (N-1)`, which is 56 for 8 devices. The tensor length equals the number of devices.

```text
[rank 0] AllReduce(sum) replayed 4 times, out = [56.0, 56.0, 56.0, 56.0, 56.0, 56.0, 56.0, 56.0]
[rank 1] AllReduce(sum) replayed 4 times, out = [56.0, 56.0, 56.0, 56.0, 56.0, 56.0, 56.0, 56.0]
[rank 2] AllReduce(sum) replayed 4 times, out = [56.0, 56.0, 56.0, 56.0, 56.0, 56.0, 56.0, 56.0]
[rank 3] AllReduce(sum) replayed 4 times, out = [56.0, 56.0, 56.0, 56.0, 56.0, 56.0, 56.0, 56.0]
[rank 4] AllReduce(sum) replayed 4 times, out = [56.0, 56.0, 56.0, 56.0, 56.0, 56.0, 56.0, 56.0]
[rank 5] AllReduce(sum) replayed 4 times, out = [56.0, 56.0, 56.0, 56.0, 56.0, 56.0, 56.0, 56.0]
[rank 6] AllReduce(sum) replayed 4 times, out = [56.0, 56.0, 56.0, 56.0, 56.0, 56.0, 56.0, 56.0]
[rank 7] AllReduce(sum) replayed 4 times, out = [56.0, 56.0, 56.0, 56.0, 56.0, 56.0, 56.0, 56.0]
```

> NOTE: Each rank prints independently, so the actual output order may differ from the above.
