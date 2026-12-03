# ACL Graph - AllReduce Capture and Replay (HCCL + ACL Graph)

## Sample Overview

This sample demonstrates how to capture an HCCL collective communication into an ACL Graph and replay it multiple times. It follows the 4-step lifecycle described in section 2.1 of the [ACL Graph Introduction](../../../docs/en/aclgraph/aclgraph_introduction.md):

- Communicator initialization is the same as in the [One NPU Device per Process](../../01_communicators/01_one_device_per_process) sample: rank0 generates rootinfo through `HcclGetRootInfo()`, broadcasts it through MPI, and each rank initializes the communicator through `HcclCommInitRootInfoConfig()`.
- Call `aclmdlRICaptureBegin()` on a non-default stream to start capture (section 2.3 constraint: capture must begin and end on the same non-default stream).
- Call `HcclAllReduce()` during capture. The communication task is recorded into the graph instead of being executed immediately. HCCL's internal communication main stream and communication kernel dispatch stream are automatically included in the graph by the framework (section 5.3), so the user does not need to handle the internal multi-stream topology.
- Call `aclmdlRICaptureEnd()` to end capture and obtain the executable graph object `aclmdlRI`.
- Call `aclmdlRIExecuteAsync()` to replay the whole graph `REPLAY_TIMES` (4 by default) times, with only one host-side dispatch per replay.
- Copy the result back and print it, then release resources: call `aclmdlRIDestroy()` first to destroy the graph object (it holds the stream and send/receive buffers referenced during capture, so it must be destroyed first), then release the stream and buffers, call `HcclCommDestroy()`, and finally call `aclrtResetDevice()`.

> NOTE: Synchronous memory operations such as `aclrtMemcpy` / `aclrtMemset` are illegal during capture in GLOBAL capture mode. Therefore, this sample completes device memory allocation and H2D initialization before `aclmdlRICaptureBegin()`.

## Directory Structure

```text
├── main.cc               # Sample source file
├── Makefile              # Build or configuration file
└── allreduce_aclgraph    # Compiled executable
```

## Environment Preparation

### Requirements

This sample depends on the ACL Graph capability and requires **CANN >= 8.5** (so that the communication kernel dispatch stream can be included in the captured graph `model_ri`).

This sample supports the following products with a single-node 2-card cluster topology:

- Ascend 950PR&950DT products

This sample supports the following products with a single-node 8-card cluster topology:

- Atlas A3 products
- Atlas A2 products
- Atlas training products
- Atlas inference products

### Software Dependencies

Running this sample requires the CANN ops operator package to be installed. For detailed installation steps, see the "Install the CANN Software Package" section in [Source Code Build](../../../docs/en/build/build.md). The ACL Graph APIs (`aclmdlRICaptureBegin` / `aclmdlRICaptureEnd` / `aclmdlRIExecuteAsync` / `aclmdlRIDestroy`) are provided by the CANN Toolkit, which must be version 8.5 or later.

If the HCOMM package built from this source repository is used to replace the HCOMM components in the CANN Toolkit (to experience master capabilities), it must be built and installed in full mode before the sample can run properly (run the following commands in the root directory of this repository):

```bash
# Build the host + device full package (including ccl_kernel.json, aicpu_hcomm.tar.gz, and other files
# required for communicator initialization)
bash build.sh --pkg --full
# Install
bash ./build_out/cann-hcomm_<version>_linux-<arch>.run --full
```

> NOTE: The host-only package built by `bash build.sh --pkg` does not contain `ccl_kernel.json`, `aicpu_hcomm.tar.gz`, or other files. In a clean environment where the full package has never been installed, installing only the host package causes the sample to fail during communicator initialization with `ccl_kernel.json is not a valid real path` (hccl initialize failed), because the communicator initialization of the source-built HCOMM depends on `ccl_kernel.json` and its accompanying AI CPU communication base package.

### Installing MPI

This sample depends on MPI to launch processes on each Device. Before running this sample, install MPI. For detailed installation steps, see the "MPI Installation and Configuration" section in the corresponding version of the [HCCL Performance Test Tool User Guide][1].

[1]: https://hiascend.com/document/redirect/CannCommunityToolHcclTest

### Disabling Signature Verification

The `cann-hcomm_<version>_linux-<arch>.run` software package generated from this source repository contains the following tar.gz subpackages:

  - `cann-hcomm-compat.tar.gz`: HCOMM compatibility upgrade package.
  - `cann-hccd-compat.tar.gz`: DataFlow compatibility upgrade package.
  - `aicpu_hcomm.tar.gz`: AI CPU communication base package.

These tar.gz packages are loaded to the Device when the service starts. During the loading process, the driver performs security signature verification by default to ensure the package is trusted. Because the tar.gz packages compiled from this source repository do not contain a signature header, the driver security signature verification mechanism needs to be disabled. For the method to disable signature verification, refer to the "Disable Signature Verification" section in [Source Code Build](../../../docs/en/build/build.md).

### Configuring Environment Variables

```bash
# Set CANN environment variables, using the root user default installation path as an example
source /usr/local/Ascend/cann/set_env.sh
# Set the MPI installation directory. Adjust it based on the actual situation.
export MPI_HOME=/usr/local/mpich
```

## Compiling and Running the Sample

Execute the following commands in the sample code directory:

```bash
make
make test N=${RANK_SIZE}
```

`RANK_SIZE` is the number of cluster devices. For Ascend 950PR&950DT products, `RANK_SIZE` is 2. For other product series, it is 8.

> Note: You can set the `HCCL_OP_EXPANSION_MODE` environment variable to configure the expansion mode of communication operators. For the range supported by different product models, refer to the usage of this environment variable in the [Environment Variable List](https://hiascend.com/document/redirect/CannCommunityEnvRef).

```bash
# Set the expansion mode of communication operators to AI CPU communication engine
export HCCL_OP_EXPANSION_MODE=AI_CPU
```

## Sample Output

The input of each rank is filled with its rankId (the number of elements equals the number of devices). AllReduce(sum) is captured once and replayed 4 times. AllReduce does not modify sendBuf, so every replay yields the same result: recvBuf of each rank is the sum of all rank inputs, sum(0..N-1), which is 28 for 8 devices.

```text
[rank 0] AllReduce(sum) replayed 4 times, recvBuf = [ 28 28 28 28 28 28 28 28 ]
[rank 1] AllReduce(sum) replayed 4 times, recvBuf = [ 28 28 28 28 28 28 28 28 ]
[rank 2] AllReduce(sum) replayed 4 times, recvBuf = [ 28 28 28 28 28 28 28 28 ]
[rank 3] AllReduce(sum) replayed 4 times, recvBuf = [ 28 28 28 28 28 28 28 28 ]
[rank 4] AllReduce(sum) replayed 4 times, recvBuf = [ 28 28 28 28 28 28 28 28 ]
[rank 5] AllReduce(sum) replayed 4 times, recvBuf = [ 28 28 28 28 28 28 28 28 ]
[rank 6] AllReduce(sum) replayed 4 times, recvBuf = [ 28 28 28 28 28 28 28 28 ]
[rank 7] AllReduce(sum) replayed 4 times, recvBuf = [ 28 28 28 28 28 28 28 28 ]
```

> NOTE: Each rank prints independently, so the actual output order may differ from the above.
