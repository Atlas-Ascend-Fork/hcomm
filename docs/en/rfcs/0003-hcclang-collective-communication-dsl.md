# RFC: Introduce HCCLang into the HCOMM Experimental Ecosystem

- Start Date: 2026-09-17
- Last Updated: 2026-12-14
- RFC PR Number: #5542
- Related Issue: #923
- Target directory: `cann/hcomm/experimental/eco_system/hcclang`

---

## Summary

This RFC proposes introducing HCCLang into `cann/hcomm/experimental/eco_system/hcclang` as an experimental ecosystem project. HCCLang is a Python DSL and toolchain for developing HCCL collective communication algorithms.

The design review confirmed that HCCLang belongs in `cann/hcomm`. Implementation PR [#7150](https://gitcode.com/cann/hcomm/pull/7150) places the project in `experimental/eco_system/hcclang/`. The AICPU backend calls HCOMM L3 primitives, so maintainers check compatibility as HCOMM interfaces evolve. HCCLang installs separately from the default HCOMM and HCCL build, release, and runtime flows.

HCCLang provides the following capabilities.

- describing buffer layouts, data partitioning, local copies, cross-rank communication, and reductions in Python, with pattern recognition and stream scheduling during lowering
- organizing communication groups and their scheduling through `group`, `submit`, and `StreamPolicy`
- lowering submissions into HCCL instruction queues organized by rank and stream/queue
- exporting XML/JSON instruction artifacts
- validating collective communication semantics with either the in-memory Checker or the offline XML Checker
- further lowering HCCL instruction queues into AICPU IR through `toAICPU()` and generating an AICPU custom-operator project for the selected HCOMM or legacy910 API

HCCLang is integrated as an independent Python package and toolchain. It does not participate in the default HCCL build or runtime flow and does not change any existing public HCCL C/C++ API, ABI, default algorithm selection, or runtime semantics. Installing HCCLang and generating a project on the Python side do not depend on HCOMM; compiling and running a generated AICPU project require compatible Linux, an installed CANN toolkit with the public HCOMM interfaces and libraries, `cann-cmake`, an AICPU toolchain, and Ascend hardware.

## Background and Motivation

AI algorithm development is usually Python-centric, while implementing collective communication algorithms, adapting backends, and tuning performance generally depend on C/C++, device-side interfaces, and complex management of streams, notifies, buffers, and transports. When developers write low-level communication instructions directly, they must handle data layouts, cross-rank dependencies, concurrent scheduling, synchronization resources, and backend APIs at the same time, resulting in high development and validation costs.

HCCLang uses an embedded Python DSL to decouple collective algorithm representation from concrete backend generation, enabling developers to:

- describe algorithms such as AllReduce, AllGather, ReduceScatter, Scatter, All2All, and Broadcast using a structured DSL
- validate data slices, communication directions, reduction semantics, and synchronization relationships before generating a real backend project
- reuse communication patterns such as ring, mesh, dual-ring, and pipeline
- export reproducible XML/JSON instructions
- generate an AICPU custom-operator project as an experimental path from algorithm description to real backend integration

The purpose of this introduction is not merely to add algorithm examples, but to establish the following end-to-end workflow:

```text
Python DSL description
    -> communication-group submission and scheduling
    -> HCCL instruction queues
    -> XML/JSON export, Checker/Simulator validation, or AICPU project generation
```

## Terminology

| Term | Definition |
|------|------|
| HCCLang | A Python DSL and toolchain for developing HCCL collective communication algorithms |
| DSL | A collection of Python interfaces for describing buffers, data slices, local operations, cross-rank communication, reductions, and scheduling relationships |
| Program / `HCCLANG` context | The context of one algorithm build, holding buffer, communication, submission, and instruction-lowering state |
| `BufferRange` | A contiguous range defined by a buffer type, an element offset, and an element count. The caller supplies `ranks` when partitioning the range or performing a local operation |
| `Block` | A reference to a logical block in a specific buffer on one rank. Cross-rank operations use these references to identify the source and destination blocks |
| Communication descriptor | A non-executable object describing one cross-rank copy/reduce operation, including the source and destination blocks, direction, reduction, and optional stream/link information |
| Group | Collects descriptors for transfers that can progress concurrently. Keep their source data stable during the submission |
| Submission | A scheduling unit containing one or more Groups. Lowering recognizes patterns within each Group and schedules streams and synchronization for the whole submission |
| HCCL instruction queue | Local operations, remote communication, and synchronization instructions organized by rank and queue/stream after lowering |
| Lowering | The process of progressively transforming high-level descriptors, groups, and submissions into HCCL instructions or AICPU IR |
| Checker | A correctness-validation tool that reads in-memory or XML instructions, simulates execution, and compares the result with a collective communication reference result |
| Simulator | The Checker's threaded execution model, which simulates instructions by rank and instruction queue |
| AICPU IR | An AICPU representation of buffers, copy/reduce operations, channel/thread synchronization, and scheduling derived from HCCL instructions |
| Runtime count | The logical data-count baseline recorded when generating an AICPU project and used to scale offsets and transfer sizes by a positive integer multiple at runtime |
| HCOMM | The provider of communication, threading, synchronization, and communication-domain management interfaces called by HCCLang-generated AICPU projects |

## Goals and Non-goals

### Goals

- Provide a Python DSL for collective communication algorithm development
- Provide explicit representations for communication groups, submissions, stream policies, and dependencies
- Support XML/JSON instruction export
- Support in-memory instruction validation and offline XML validation
- Support generating AICPU custom-operator projects for the HCOMM and legacy910 APIs
- Support community learning and extension through algorithm examples, tests, and documentation

### Non-goals

This introduction does not commit to the following capabilities:

- AIV, CCU, NCCL, or an independent AscendC backend
- simulator results that are fully equivalent to real hardware performance
- production-level performance for every algorithm example
- long-term stability guarantees for the XML, JSON, or AICPU project structures
- compiling or running generated AICPU projects on Windows
- changing HCCL's default algorithm selection or integrating HCCLang into the default runtime flow

## Architecture and Interface Contract

HCCLang is a Python DSL and toolchain for collective communication algorithm development. Users describe buffer layouts, local data operations, cross-rank communication, and composition relationships without directly constructing streams, notifies, or HCOMM calls. Communication description is separated from backend execution: `submit()` submits one or more communication groups to the current program, and lowering occurs at defined boundaries such as validation, export, a local-instruction bypass, or normal context exit. The same algorithm description can therefore be validated first and then emitted as XML, JSON, or an AICPU project.

### Overall Architecture

HCCLang exists as an independent ecosystem tool, with its main code under `python/hcclang/`. The system is divided into four responsibility layers:

```text
User API layer: HCCLang Python DSL
  HCCLANG / Buffer / local operations / descriptor / Group / submit()
  User actions stop here: public APIs only, never IR or backend resources directly.
        | submit() request
        v
Scheduling layer: Submission queue / lowering / queue assignment
  Pattern recognition, communication composition, and StreamPolicy are applied here.
        | HCCL Instruction Queues
        v
Output layer: XML / JSON / AICPU custom-operator project (three output paths)
  Validation: CHECK consumes in-memory queues; the offline Checker consumes XML.
        | only AICPU project build and execution use the dependency layer
        v
Dependency layer: HCOMM primitives / CANN / Linux / Ascend hardware
```

The main modules are:

- `python/hcclang/language/`: public types, the DSL, program context, communication patterns, and scheduling policies;
- `python/hcclang/language/manager/`: buffers, communication groups, submissions, IR, and HCCL instruction lowering;
- `python/hcclang/language/manager/lowering/`: AICPU IR, scheduling, resource planning, and code generation;
- `python/hcclang/tools/checker/`: XML parser, collective communication reference implementations, and the threaded Checker;
- `algos/`: runnable collective communication algorithm examples;
- `tests/`: DSL, communication, checker, collective, and AICPU tests;
- `docs/` and `tutorials/`: interface documentation, design documentation, examples, and tutorials.

### Programming Model

HCCLang organizes an algorithm within the current `HCCLANG` program. Buffers and blocks define the data layout. A communication descriptor references source and destination blocks and declares one cross-rank copy or reduction. Users put transfers that can progress together in a Group and can call `reverse_copy()` to reuse its communication graph. `submit()` submits one or more Groups and their scheduling policy to the current program. At the lowering boundary, HCCLang recognizes communication patterns within each Group in list order, then schedules streams and synchronization for the whole Submission and produces HCCL instruction queues for validation and export.

For a first reading, the following table summarizes the role of each concept in one algorithm build:

| Concept | What it is | Why the user needs it |
|------|------|------|
| Program context | One algorithm-build boundary established by `with HCCLANG(...):` | Holds the layout, configuration, and pending Submissions for the build so that APIs operate on the same program |
| Buffer | Contiguous logical storage per rank, identified by `BufferType` with capacity set by `BufferSize` | Initialize the buffers on each rank with `chunkInit()` |
| `BufferRange` | An element range independent of partitioning, with no rank field | Select a range for partitioning or local operations with `buf.range(offset=..., size=...)` |
| `Block` | A reference to a logical block numbered from zero within a specific rank and buffer | Select the source or destination block for cross-rank communication with `buf.block(rank=..., block_id=...)` |
| Communication descriptor | A declaration of one copy or reduction | Records what communicates from where to where without executing when created |
| Group | A set of transfers that can progress concurrently, organized by the user according to their data accesses | Defines the scope for pattern recognition. Submit stages separately when a later stage consumes an earlier result |
| Communication pattern recognition | Lowering identifies Duplex pairs and simple Rings from transfer directions, operation attributes, and buffer accesses within each Group | Matched transfers are scheduled as a composite. Unmatched transfers retain their original structure |
| Submission | One or more Groups and their scheduling policy submitted to the current `HCCLANG` program through `submit(group, stream_policy)` | Defines the scope of independent or joint scheduling and awaits lowering |
| Lowering | Conversion of a Submission into HCCL instructions arranged by rank and queue/stream | Provides the common execution representation consumed by validation, XML, JSON, and AICPU output |
| Local operation | A copy or reduction instruction bypass within one rank | Bypasses descriptors and Groups; first lowers earlier pending Submissions, then immediately appends a local instruction, without implying device execution has completed |

#### Core Objects and Relationships

```text
HCCLANG program
|- Buffer / Block layout -- source and destination blocks --+
|                                                           v
|- communication descriptor -> Group -> submit(Group, StreamPolicy)
|                                      `- Submission
|                                           `- lowering -> HCCL Instruction Queues
|                                                          |- validation: CHECK
|                                                          |- artifact 1: XML -> offline Checker
|                                                          |- artifact 2: JSON
|                                                          `- artifact 3: AICPU IR -> AICPU project (HCOMM / legacy910)
`- local-operation bypass
     `- validate ranges, lower pending Submissions, then append local instructions
```

The arrows describe reference, composition, or lowering relationships; a Buffer is not converted into a descriptor. Users operate only through the public Python API. HCCL instructions, AICPU IR, threads, notifies, and HCOMM calls are generated by the toolchain. “Immediately appends” distinguishes the local bypass from deferred descriptor lowering; it does not mean that the Python call has already moved data on a real device. Instructions execute only when consumed by the Checker or an actual backend.

#### Instruction Generation and Trigger Boundaries

| Operation | Immediate effect | When HCCL instructions are generated or appended | Failure behavior |
|------|------|------|------|
| `chunkInit()`, `chunkSlice()` | Establishes or updates the Buffer/Block layout | No instructions are generated | `chunkInit()` rejects negative capacities. `chunkSlice()` checks the slicing parameters and Buffer capacity on every requested rank before replacing any partition |
| `chunkCopy()`, `chunkReduce()` | Returns a communication descriptor | No instructions are generated until its Group is submitted and lowering is triggered | Descriptors cannot cross programs; source and destination blocks must exist and have equal sizes at submission |
| Group `add()`, `reverse_copy()` | Adds descriptors or reverses the communication graph | No instructions are generated | Invalid members and duplicate descriptors are rejected |
| `submit()` | Enqueues one or more Groups and their policy for scheduling | This call does not generate instructions | A failed submit adds no queue entry; a later lowering failure publishes no partial result and leaves the Submission pending |
| `chunkLocalCopy()`, `chunkLocalReduce()` | Describe a local operation using ranges | Validate the ranges, lower all pending Submissions, then append the local instruction | Invalid ranges do not trigger lowering. If earlier lowering fails, no local instruction is appended |
| `CHECK()`, `toXML()`, `toJSON()`, `toAICPU()` | Requests validation or output | Lowers all pending Submissions, then consumes the complete instruction queues | Lowering, validation, or generation errors propagate to the caller |
| Normal `HCCLANG` context exit | Ends the current program | Automatically lowers all pending Submissions | If user code is already raising an exception, the original exception is preserved and no additional lowering occurs |

#### Standard Call Chain

Without advanced scheduling features, the minimum required call chain is:

```text
HCCLANG context
    → chunkInit / chunkSlice
    → chunkCopy / chunkReduce
    → group.add
    → submit
    → CHECK or toXML / toJSON / toAICPU
```

Call `submit(g)` directly. Lowering recognizes supported patterns by default. Use `g.reverse_copy()` to reverse and reuse the communication graph, and supply a `StreamPolicy` at submission when needed. Local operations preserve program order with earlier communications through the bypass described in [Instruction Generation and Trigger Boundaries](#instruction-generation-and-trigger-boundaries).

#### Minimal End-to-end Example (Two-rank AllGather)

The following example shows a minimal closed loop. Each of two ranks owns one input block, sends it to the peer, copies its local input into the corresponding output position, and finally validates the AllGather result in memory.

```python
from hcclang.language import BufferSize, BufferType, CommType
from hcclang.language.nn import (
    CHECK,
    chunkCopy,
    chunkInit,
    chunkLocalCopy,
    chunkSlice,
    group,
    submit,
)
from hcclang.language.program import HCCLANG


rank_count = 2
rank_list = list(range(rank_count))
block_size = 4
buffer_size = BufferSize({
    BufferType.input: block_size,
    BufferType.output: rank_count * block_size,
})

with HCCLANG(topology=None, stream_num=1):
    # 1. Initialize buffers and explicitly establish input/output blocks.
    chunkInit(rank_list, buffer_size)
    chunkSlice(
        rank_list,
        buffer=BufferType.input.range(offset=0, size=block_size),
        sliceSize=block_size,
    )
    chunkSlice(
        rank_list,
        buffer=BufferType.output.range(offset=0, size=rank_count * block_size),
        sliceSize=block_size,
    )

    # 2. Create cross-rank descriptors and add them to one group.
    communication_group = group()
    for src_rank, dst_rank in ((0, 1), (1, 0)):
        descriptor = chunkCopy(
            src=BufferType.input.block(rank=src_rank, block_id=0),
            dst=BufferType.output.block(rank=dst_rank, block_id=src_rank),
        )
        communication_group.add(descriptor)

    # 3. Submit the group for subsequent instruction generation.
    submit(communication_group)

    # 4. Place each rank's local input in its own output position.
    #    Per the trigger table, the first local operation lowers the pending submission above.
    for rank in rank_list:
        chunkLocalCopy(
            [rank],
            src=BufferType.input.range(offset=0, size=block_size),
            dst=BufferType.output.range(offset=rank * block_size, size=block_size),
        )

    # 5. Validate the in-memory instruction queues.
    if not CHECK(
        rank_list,
        buffer_size,
        ref=CommType.ALL_GATHER,
    ):
        raise RuntimeError("AllGather validation failed")
```

To generate artifacts instead of performing in-memory validation, call `toXML()`, `toJSON()`, or `toAICPU()` before leaving the `HCCLANG` context. See [Instruction Generation and Trigger Boundaries](#instruction-generation-and-trigger-boundaries) for when lowering occurs.

### External Interfaces

This section defines the public contract in three responsibility groups: “Program and Data,” “Communication Declaration and Submission,” and “Validation and Outputs.” Each group starts with its role and then gives signatures, parameters, and restrictions.

#### Public Interface Index

| Interface group | Role | Main interfaces |
|------|------|------|
| Program and data | Establishes one algorithm build and its data layout; expresses same-rank bypass operations that append instructions when called | `HCCLANG`, `BufferSize`, `BufferType`, `buf.range()`, `buf.block()`, `chunkInit()`, `chunkSlice()`, `chunkLocalCopy()`, `chunkLocalReduce()` |
| Communication declaration and submission | Declares cross-rank communication and organizes and submits groups for scheduling | `chunkCopy()`, `chunkReduce()`, `group()`, `g.reverse_copy()`, `submit()`, `StreamPolicy` |
| Validation and outputs | Validates collective semantics or generates one of three output forms | `CHECK()`, `Checker`, `CommType`, `toXML()`, `toJSON()`, `toAICPU()` |

The public import paths for these interfaces are:

```python
from hcclang.language import Block, BufferRange, BufferSize, BufferType, CommType, StreamPolicy
from hcclang.language.nn import (
    CHECK,
    chunkCopy,
    chunkInit,
    chunkLocalCopy,
    chunkLocalReduce,
    chunkReduce,
    chunkSlice,
    group,
    submit,
    toAICPU,
    toJSON,
    toXML,
)
from hcclang.language.program import HCCLANG
from hcclang.tools.checker import Checker
```

> **Python API naming convention:** This RFC preserves the existing spellings of HCCLang's current public interfaces. Classes, enums, and types generally use PascalCase; the core algorithm DSL retains lowerCamelCase for `chunk*` and `to*` functions; general helper functions and object methods use snake_case; and the uppercase `HCCLANG` and `CHECK()` names are retained as existing DSL entry points. These names form part of the current experimental API contract. Any future migration to a uniform PEP 8 style must be handled as a separate compatibility change that updates the implementation, tests, algorithm examples, and tutorials together and provides compatibility aliases, a deprecation period, and migration guidance; changing only the documentation or directly breaking existing algorithm scripts is not acceptable.

**Program and Data**

#### Program Context

**Role:** The `HCCLANG` context establishes the program boundary for one algorithm build and carries the configuration shared by layout, scheduling, validation, and export.

**Signature and parameters:**

```python
HCCLANG(
    topology=None,
    stream_num=-1,
    notify_num=-1,
    reduce_op="SUM",
    data_type="FP32",
    logical_count=None,
)
```

| Parameter | Meaning |
|------|------|
| `topology` | Reserved parameter. This open-source release does not provide topology modeling; keep the default value `None` |
| `stream_num` | Number of streams available to the program; `-1` means no explicit limit |
| `notify_num` | Number of local synchronization resources. The default `-1` selects `0` when `stream_num=-1`, or `stream_num * 2` otherwise. With an explicit `stream_num`, an explicit `notify_num` must be at least `stream_num * 2` |
| `reduce_op`, `data_type` | Default reduction operation and data type used when local or communication reductions do not override them |
| `logical_count` | Logical baseline for AICPU runtime counts, used to scale offsets and transfer lengths by integer multiples |

> **Restrictions:** DSL operations that depend on current-program state must be called inside an `HCCLANG` context, including buffer initialization and slicing, communication declarations, Group operations, `submit()`, `CHECK()`, and artifact export. Configuration objects such as `BufferSize` and `StreamPolicy` may be constructed before entering the context; the XML-based offline `Checker` does not depend on the current context. On entry, the context becomes the current program. Exit and exception behavior follow the [Instruction Generation and Trigger Boundaries](#instruction-generation-and-trigger-boundaries) table.

#### Buffer Layout and Slicing

**Role:** The Buffer APIs establish contiguous storage for each rank and partition its ranges into Blocks that communication descriptors can reference.

**Signature and parameters:**

```python
buffer_size = BufferSize({BufferType.input: 4, BufferType.output: 8})
chunkInit(rank_list, buffer_size)
```

`BufferType` currently contains `input`, `output`, `scratch`, `ccl_input`, `ccl_output`, and `aiv_buffer`. Neither the Checker nor the AICPU backend supports instructions that access `aiv_buffer`. `BufferSize` maps `BufferType` values to non-negative capacities for each rank. Omitted buffer types have capacity 0.

`chunkInit()` initializes the specified ranks from the same `BufferSize`. The initial block in each buffer has ID 0. Here `buf` is a buffer type such as `BufferType.input` or `BufferType.output`. Both `buf.range()` and `buf.block()` require non-negative integer keyword arguments and return immutable objects that can be created before entering `HCCLANG`.

| Return type | Construction | Fields | Where to use it |
|------|------|------|------|
| `BufferRange` | `buf.range(offset=..., size=...)` | `buffer`, `offset`, `size` | `buffer` in `chunkSlice()` and `src` and `dst` in `chunkLocalCopy()` and `chunkLocalReduce()` |
| `Block` | `buf.block(rank=..., block_id=...)` | `buffer`, `rank`, `block_id` | `src` and `dst` in `chunkCopy()` and `chunkReduce()` |

A `BufferRange` specifies the element interval `[offset, offset + size)`. For partitioning and local operations, the first argument, `ranks`, determines which ranks the range applies to. A `Block` identifies one rank and a block ID. Whether you build a Group with `group()` and `add()` or with `group(mask, map_fn)`, `submit()` uses the buffer partition on that rank to determine the block's offset and size.

```python
output_range = BufferType.output.range(offset=0, size=8)
chunkSlice(rank_list, buffer=output_range, sliceSize=4)
```

`sliceSize` can be a positive integer or a sequence of positive integers. An integer creates consecutive fixed-size blocks, with a potentially smaller final block. A sequence specifies each block size explicitly.

**Local and cross-rank copies of the same input**

In the [two-rank AllGather example](#minimal-end-to-end-example-two-rank-allgather), input block 0 covers `[0, 4)` on each rank. Output blocks 0 and 1 cover `[0, 4)` and `[4, 8)`, respectively. Both copies below use the first four input elements on rank 0 as their source.

```python
src_range: BufferRange = BufferType.input.range(offset=0, size=4)
chunkLocalCopy(
    [0],
    src=src_range,
    dst=BufferType.output.range(offset=0, size=4),
)

src_block: Block = BufferType.input.block(rank=0, block_id=0)
descriptor = chunkCopy(
    src=src_block,
    dst=BufferType.output.block(rank=1, block_id=0),
)
```

In `chunkLocalCopy()`, the first argument, `[0]`, selects rank 0 for both ranges. `chunkCopy()` uses two `Block` objects to specify source rank 0 and destination rank 1 and returns a communication descriptor. Passing `src_range` in place of `src_block` raises a `TypeError`.

> **Restrictions:** `BufferSize` capacities must be non-negative. The constructor itself does not check negative values. `chunkInit()` rejects negative capacities when creating initial blocks. `sliceSize` must be a positive integer or a sequence of positive integers. The sequence sum must not exceed the range size. `chunkSlice()` requires `offset + size` to fit the declared capacity on every requested rank. Once all checks pass, it partitions the range starting at `offset`, numbers blocks from zero, and replaces the partition for that buffer type. Failed validation leaves the partitions unchanged on all requested ranks. Repartitioning preserves the declared capacity.

#### Local Operations (Append-on-call Bypass)

**Role:** Local operations express copy or reduction within one rank and bypass descriptors, Groups, and Submissions by appending an HCCL instruction when called. “Immediate” does not mean that the operation has already executed on a device.

**Signature and parameters:**

```python
chunkLocalCopy(rank_list, src, dst, stream=0)
chunkLocalReduce(
    rank_list,
    src,
    dst,
    stream=0,
    reduce_op=None,
    data_type=None,
)
```

Both `src` and `dst` use `buf.range(offset=..., size=...)`, and the operation is applied to every rank in `rank_list`. A reduction additionally uses `reduce_op` and `data_type`, inheriting the `HCCLANG` defaults when omitted. `stream` selects the stream for the local instruction.

> **Restrictions:** Copies and reductions require equal source and destination lengths. After initialization, both ranges must fit the declared capacities on every requested rank. Local operations return no communication descriptor, cannot be added to a Group, and are not submitted. Their ordering with pending Submissions is defined by the [Instruction Generation and Trigger Boundaries](#instruction-generation-and-trigger-boundaries) table.

**Communication Declaration and Submission**

#### Communication Descriptors

**Role:** `chunkCopy()` and `chunkReduce()` declare one cross-rank transfer or reduction. They create communication intent without immediately emitting HCCL instructions.

**Signature and parameters:**

```python
chunkCopy(
    src,
    dst,
    stream=None,
    comm_id=None,
    link=None,
    mode="write",
)
chunkReduce(
    src,
    dst,
    op,
    *,
    stream=None,
    comm_id=None,
    link=None,
    mode="write",
    data_type=None,
)
```

`buf.block(rank=..., block_id=...)` returns a logical `Block`. Use `src` and `dst` to select the source and destination blocks. This copy writes the input block of rank 1 to the second output block of rank 0.

```python
descriptor = chunkCopy(
    src=BufferType.input.block(rank=1, block_id=0),
    dst=BufferType.output.block(rank=0, block_id=1),
)
```

By default, `submit()` resolves block IDs using the partition in effect at submission time. Repartitioning does not change submitted transfers. For a submitted Group, `reverse_copy()` reuses its last submitted layout.

Existing algorithms can still pass tuples or three-element lists in the order `(BufferType, offset, size)` for ranges and `(rank, block_id, BufferType)` for blocks. A call may mix the new and legacy forms. Passing a range where a block is required, or vice versa, raises an error at the call site.

| Parameter | Meaning |
|------|------|
| `src`, `dst` | Source and destination blocks of equal size |
| `op` | Reduction operation for `chunkReduce()`, for example `"SUM"` |
| `data_type` | Reduction data type; inherits the program default when omitted |
| `stream` | Optional explicit stream hint; `None` delegates allocation to the queue policy |
| `comm_id` | Reserved descriptor-dependency parameter; the current implementation accepts only `None` and raises `NotImplementedError` for a non-null value |
| `link` | Reserved parameter. Keep the default value `None`. Pattern recognition compares candidates' `link` values. Route selection and Checker execution do not use it |
| `mode` | `"write"` (default) lets the source rank perform the write. `"read"` lets the destination rank perform the read. Data moves from `src` to `dst` in both modes |

Optional arguments to `chunkCopy()` can be passed by position.
Optional arguments after `op` in `chunkReduce()` are keyword-only, as in `chunkReduce(src, dst, "SUM", stream=0)`.

`chunkCopy()` and `chunkReduce()` return opaque descriptor handles owned by the current program and accepted by `g.add()`. They describe communication without immediately publishing HCCL instructions.

> **Restrictions:** A descriptor must be added to a Group and submitted, and it cannot cross `HCCLANG` programs. The reserved `link` field cannot currently select a physical route; keep the default value `None`.

Descriptor-level dependencies are not implemented in this version, so `comm_id` must not be used to express execution order. Required ordering must instead be expressed through Submission boundaries, explicit streams, and the currently supported Group composition relationships. If `comm_id` is implemented later, its interaction with communication composition, queue assignment, and synchronization instructions must be defined at the same time.

#### Communication Group Composition and Reuse

**Role:** A Group collects descriptors for transfers that can progress concurrently. `g.reverse_copy()` reverses and reuses the communication graph.

**Signature and parameters:**

```python
communication_group = group()
communication_group.add(descriptor)

communication_group = group(mask, map_fn)
```

Only `group()` and `add()` are needed for basic Group use; the other interfaces provide optional graph-construction or scheduling features:

| Purpose | Interface | Required by the minimum path |
|------|------|------|
| Collect descriptors to submit together | `group()`, `g.add()` | Yes |
| Build a regular graph from a two-dimensional mask | `group(mask, map_fn)` | No |
| Reverse and reuse an existing communication graph | `g.reverse_copy()` | No |

`group()` creates an empty group. `g.add(descriptor)` adds a private copy of a descriptor and returns `g`, so calls may be chained. The descriptor must belong to the same program and cannot be added to the same group twice.

For example, the following three copies read input block 0 on ranks 0, 1, and 2, respectively, and write output block 0 on the next rank. Their input reads are separate from their output writes, and their destination blocks are distinct, so the transfers can progress together and are placed in one group. The group construction and submission snippets in this section run within the same `HCCLANG` context and assume that `chunkInit()` and `chunkSlice()` have established equally sized input/output block 0 on the relevant ranks.

```python
communication_group = group()
for src_rank, dst_rank in ((0, 1), (1, 2), (2, 0)):
    descriptor = chunkCopy(
        src=BufferType.input.block(rank=src_rank, block_id=0),
        dst=BufferType.output.block(rank=dst_rank, block_id=0),
    )
    communication_group.add(descriptor)
```

**`group(mask, map_fn)`: from a mask to a communication graph.**

`group(mask, map_fn)` provides regular graph construction. `mask` must be a rectangular two-dimensional list or NumPy array containing booleans or 0/1 values. Active cells are visited in row-major order, and `map_fn(i, j)` must return a descriptor for each active cell. Coordinates `(i, j)` have no inherent rank semantics; `map_fn` defines their meaning. The following example interprets rows as source ranks and columns as destination ranks:

```python
mask = [
    [0, 1, 0],
    [0, 0, 1],
    [1, 0, 0],
]

communication_group = group(
    mask,
    lambda i, j: chunkCopy(
        src=BufferType.input.block(rank=i, block_id=0),
        dst=BufferType.output.block(rank=j, block_id=0),
    ),
)
```

This mask form is an alternative to the preceding individual `add()` calls and creates the same three transfers; choose either construction. The mapping invocation order and resulting graph are:

```text
(0, 1) → Single(0 → 1)
(1, 2) → Single(1 → 2)
(2, 0) → Single(2 → 0)
```

**Automatic pattern recognition**

Submit the group directly. With the default stream policy, lowering recognizes the Ring `0 → 1 → 2 → 0`.

```python
submit(communication_group)
```

Lowering recognizes Duplex pairs first, then looks for Rings among the remaining transfers. It schedules the matched sends, receives, and synchronization as a composite while preserving each transfer's source, destination, and operation.

| Pattern | Current automatic recognition |
|------|------|
| Duplex | A unique pair of opposite transfers with compatible attributes, regardless of adjacency |
| Ring | A component of compatible remaining transfers forming a simple cycle of three or more ranks |

Candidates must agree on operation type, read/write mode, reduction operation, data type, `stream`, and `link`. Transfers may share read-only ranges. Ordinary writes must use disjoint destination ranges. A `writeReduce` is declared with `chunkReduce(..., mode="write")`, the default mode. Different source ranks may concurrently contribute `FP32` `SUM` write reductions to the identical range in the same CCL buffer on one destination rank. Device execution requires concurrent reduction support on the selected backend and transport path. Put consumers of a written result in a later submission with a completion boundary. Lowering retains the original schedule when other accesses conflict within a group or the match is ambiguous.

Use `submit([g1, g2])` for groups that can be scheduled together, such as two independent rings. Lowering recognizes patterns in each Group in list order, then schedules streams and synchronization for the submission. If a candidate involves ranks with conflicting accesses across Groups, lowering retains the original schedule for the affected ranks. Groups on independent ranks can still use their matches.

Reuse interfaces are:

```python
g.reverse_copy(
    src_buffer_type=None,
    dst_buffer_type=None,
    send_mode=None,
)
```

`reverse_copy()` swaps the source and destination blocks of each transfer in place, converts the group to copy semantics, and returns the group. Optional arguments override the reversed buffer types and mode. `send_mode=None` preserves the original mode of each transfer. Use `"write"` or `"read"` to override it. A later reversal does not affect communications already submitted.

For example, the following snippet uses equally sized input block 0 already established on ranks 0 and 1 in the current context. It first adds rank 0's data to rank 1's block, then copies the sum back to rank 0 along the reverse path:

```python
reduction_group = group()
reduction_group.add(chunkReduce(
    src=BufferType.input.block(rank=0, block_id=0),
    dst=BufferType.input.block(rank=1, block_id=0),
    op="SUM",
))
submit(reduction_group)  # Submit the reduction step.
reduction_group.reverse_copy()
submit(reduction_group)  # Submit the reverse-copy step.
```

Both submissions retain the default synchronization policy to preserve the reduction-before-copy order. When reusing multiple groups, the user must also submit the reversed groups in the order required for result distribution; `reverse_copy()` transforms only the current group and does not reorder other submissions.

> **Group and reuse constraints.** A descriptor must belong to the same program and may be added to a Group only once. Later changes to the original Group affect subsequent submissions only.

#### Submissions and StreamPolicy

**Role:** `submit()` submits one or more Groups to the current program for scheduling; `StreamPolicy` sets the queue assignment policy and controls whether automatic assignment can use the main stream. To isolate submitted content from later mutations, each Submission internally records a snapshot of the submitted Groups, their referenced Buffer/Block layout, and the scheduling policy.

**Signature and parameters:**

```python
submit(communication_group, stream_policy=None)
submit([group1, group2], stream_policy=None)
```

`submit()` enqueues communication groups for scheduling without immediately generating or executing communication instructions. Submission forms are:

- one group creates an independent submission;
- a non-empty group list creates a joint submission whose groups share a communication graph and stream policy;
- an empty list, `submit([])`, raises `ValueError`;
- the same group cannot appear twice in one joint submission;
- every group must belong to the current program;
- to execute the same group twice, call `submit()` twice.

The argument to `submit()` is a Group or a list of Groups; the current `HCCLANG` program receives the submission. The following alternatives define different scheduling scopes. Choose one according to the algorithm; both `g1` and `g2` must already have been constructed in the current program.

```python
# Two independent submissions, each with its own stream and synchronization scheduling.
submit(g1)
submit(g2)
```

```python
# One joint submission, with stream and synchronization scheduling across both groups.
submit([g1, g2])
```

For example, if `g2` consumes data produced by `g1`, submit them separately and retain default synchronization so that the preceding results are ready before use. If both groups' inputs are ready and their accesses do not conflict, a joint submission lets the scheduler arrange their communications in one scope, including when the groups share some ranks. Joint submission alone neither removes data dependencies nor guarantees execution overlap; a pipelined algorithm must still preserve the required data order for its blocks.

The public DSL uses `StreamPolicy` to configure queue assignment and use of the main stream, as shown below.

```python
StreamPolicy(
    queue_strategy=None,
    use_main_stream=True,
)
```

| Parameter | Meaning |
|------|------|
| `queue_strategy` | Queue-assignment strategy object or name; current names are `"default"`, `"round_robin"`, and `"type_based"` |
| `use_main_stream` | `False` excludes the main stream from automatic allocation and corresponds to the legacy `NO_MAIN_STREAM` option. Explicit `stream=0` assignments remain valid |

When a Submission uses substreams, lowering generates start and completion synchronization between the main stream and the substreams by default.

> **Restrictions:** The unified lowering boundaries and failure behavior for a Submission are defined by the [Instruction Generation and Trigger Boundaries](#instruction-generation-and-trigger-boundaries) table. `submit()` itself does not publish final HCCL instructions; a joint Submission cannot contain the same Group twice, and Groups from another program are rejected.

**Validation and Outputs**

#### Validation and Simulation

**Role:** `CHECK()` validates the current in-memory instructions, while `Checker` constructs an offline simulation from XML; both use `CommType` to select the expected collective semantics.

**Signature and parameters:**

```python
CHECK(rank_list, buffer_size, ref, root=None)

checker = Checker(path, rank_list, buffer_size, ref, root=None)
ok = checker.execute_simu()
```

`CHECK()` validates the current program's in-memory HCCL instruction queues and returns a Boolean result. `Checker` creates an offline simulator from `nprank*.xml` files under `path`, and `execute_simu()` returns a Boolean result after execution. The lowering performed before validation follows the [Instruction Generation and Trigger Boundaries](#instruction-generation-and-trigger-boundaries) table.

> **Current reduction-validation limitation:** In-memory `CHECK()` and offline `Checker` support only `SUM` for local and remote reductions. They raise `NotImplementedError` for other operations, including `MAX` and `MIN`, before starting simulation threads. Validate other reduction operations independently on the target device.

| Parameter | Meaning |
|------|------|
| `rank_list` | Iterable of rank IDs participating in validation; it must match the ranks covered by the current program instructions or XML files |
| `buffer_size` | The same `BufferSize` used to generate the instructions |
| `ref` | A `CommType` member or a string exactly equal to an enum value |
| `root` | Root rank for root-based collectives such as Broadcast, Scatter, Reduce, and Gather; omitted for other collectives |

`CommType` members and values are:

| `CommType` member | String value |
|------|------|
| `ALL_GATHER` | `all_gather` |
| `REDUCE_SCATTER` | `reduce_scatter` |
| `ALL_REDUCE` | `all_reduce` |
| `ALL2ALL` | `all2all` |
| `REDUCE` | `reduce` |
| `GATHER` | `gather` |
| `SCATTER` | `scatter` |
| `BROADCAST` | `broadcast` |

`BROADCAST`/`broadcast` denotes the standard Broadcast collective.

`CommType` is used only by the Checker to select the reference/validation function that produces expected outputs; it does not limit the operators that the HCCLang DSL can describe or generate. A custom operator that uses a new schedule or implementation but retains the semantics of one of the standard collectives above should reuse the corresponding `CommType`. For example, a custom AllReduce implementation still uses `CommType.ALL_REDUCE`.

> **Restrictions:** An operator that defines a new communication semantic outside this list requires a corresponding Checker extension: add a member to `CommType`, implement its reference/validation function, and register the mapping between them. A root-based semantic must also define its `root` handling, and the extension must include tests and documentation. Only after these changes can `CHECK()` and `Checker` validate the operator automatically. The current version provides no public runtime API for registering custom validation functions; an unknown `ref` is rejected unless the Checker is extended.

#### Artifact Export

**Role:** The three export interfaces transform the same complete instruction queues into XML, JSON, or an AICPU custom-operator project.

**Signature and parameters:** All three interfaces share the boundary defined in [Instruction Generation and Trigger Boundaries](#instruction-generation-and-trigger-boundaries):

```python
toXML(dir="")
toJSON(dir="", split_by_rank=True, resource_mode="split")
toAICPU(
    dir="",
    *,
    op_name="HcclLangAicpuComm",
    kernel_name="HcclLangAicpuCommKernel",
    api="hcomm",
) -> pathlib.Path
```

| Parameter | Interfaces | Meaning and accepted values |
|------|------|------|
| `dir` | `toXML()`, `toJSON()`, `toAICPU()` | Root output directory. The default empty string resolves to the calling process's current working directory. Callers should explicitly select a new or confirmed writable directory to avoid overwriting existing artifacts |
| `split_by_rank` | `toJSON()` | Whether to split JSON output by rank. The default is `True`, which generates `nprank<rank>.json`; `False` combines all ranks in `nprank_all_in_one.json`. For legacy-call compatibility, a string is interpreted as `resource_mode` and also selects the `False` behavior; non-Boolean values outside that compatibility branch are rejected |
| `resource_mode` | `toJSON()` | How resource information is organized; accepted values are `"split"` and `"combined"`. The default `"split"` emits instruction JSON separately from resource-analysis JSON under `resource/`; `"combined"` places each rank's instructions and resource information in the same JSON payload. Other values are rejected |
| `op_name` | `toAICPU()` | Custom-operator name in the generated project, used to generate host-side public functions and related project metadata; defaults to `"HcclLangAicpuComm"`. It must be a valid identifier that is not a C++ keyword |
| `kernel_name` | `toAICPU()` | AICPU kernel name in the generated project, used by the kernel entry and kernel metadata; defaults to `"HcclLangAicpuCommKernel"`. It must be a valid identifier that is not a C++ keyword |
| `api` | `toAICPU()` | Selects the API used by the generated project. Accepted values are `"hcomm"` (default) and `"legacy910"`. Other values are rejected |

| Interface | Artifact and behavior |
|------|------|
| `toXML()` | Generates per-rank instruction files such as `nprank0.xml` and `nprank1.xml` for offline Checker validation, inspection, or later integration |
| `toJSON()` | Generates JSON for debugging, analysis, and visualization; `split_by_rank` controls rank splitting and `resource_mode` controls resource organization |
| `toAICPU()` | Lowers HCCL instructions into AICPU IR, generates host code, a kernel, runtime-count data, CMake configuration, an example runner, and build/run scripts, and returns the project directory as `pathlib.Path` |

> **Restrictions:** XML/JSON are experimental formats without a long-term schema-stability commitment. Repeated generation into the same directory may overwrite files. Use separate output directories for the two AICPU APIs. `toAICPU()` does not modify the original HCCL queues used by XML/JSON. Python-side generation requires neither HCOMM, CANN, nor a connected device. See [Dependency Interfaces](#dependency-interfaces) for build and runtime requirements.

### Dependency Interfaces

This section is for downstream consumers of a generated AICPU project and defines the interfaces and environment required at build and runtime. Readers who only need a quick understanding of the DSL or algorithm-semantic validation may skip it.

#### HCOMM Data-plane and Synchronization Interfaces

The `api="hcomm"` generation path uses the HCOMM L3 primitive interfaces from `include/hcomm/hcomm_primitives.h` in the installed environment. HCCLang does not copy the declarations or ABI of these interfaces. At compile time, a generated project uses the headers and libraries supplied by the target CANN/HCOMM environment.

| Interface category | Dependent interfaces/types | HCCLang usage | Constraints |
|------|------|------|------|
| Communication-domain lifecycle | `HcommAcquireComm`, `HcommReleaseComm` | Acquire the communication domain before AICPU kernel execution and release it on completion or failure | The HCOMM header states that these interfaces currently support AICPU mode only; acquire and release must be paired |
| Batch execution boundaries | `HcommBatchModeStart`, `HcommBatchModeEnd` | Enclose a batch of AICPU communication and synchronization instructions | Start, End, and the tasks between them must execute on the same thread |
| Local operations | `HcommLocalCopyOnThread`, `HcommLocalReduceOnThread` | Generate local buffer copies and local reductions | Source and destination memory must be accessible to the execution engine; reductions are limited by supported data-type and operation combinations |
| Remote write/read | `HcommWriteOnThread`, `HcommWriteReduceOnThread`, `HcommReadOnThread`, `HcommReadReduceOnThread` | Generate copy/reduce communication on a channel | Requires valid `ThreadHandle` and `ChannelHandle` values and a valid remote buffer; concrete product support depends on the target HCOMM version |
| Channel synchronization | `HcommChannelNotifyRecordOnThread`, `HcommChannelNotifyWaitOnThread` | Represent cross-endpoint signal/wait operations on a communication channel | Notify indices, channels, and threads are allocated and validated centrally by the AICPU scheduler |
| Thread synchronization | `HcommThreadNotifyRecordOnThread`, `HcommThreadNotifyWaitOnThread` | Represent signal/wait operations between local threads | Record and wait operations must be paired; the unit and semantics of the wait timeout follow the HCOMM interface contract |
| Public types | `ThreadHandle`, `ChannelHandle`, `HcommDataType`, `HcommReduceOp` | Generate function signatures, resource tables, and data-type/reduction mappings | HCCLang emits only values that exist in the target header and pass combination validation |

The presence of these interfaces in a public header does not mean that every combination is supported by every CANN version and Ascend product. This RFC does not claim compatibility beyond the target HCOMM release. A generated project should first run an interface-compatibility compile probe and fail before the formal kernel build if a required symbol or type is absent or a signature does not match. Actual product support must be confirmed by native AICPU compilation and on-device tests against the relevant CANN/HCOMM version, with the verified matrix recorded in the release documentation.

#### legacy910 Data-plane and Synchronization Interfaces

`api="legacy910"` generates an AICPU kernel that calls the legacy Ascend 910 communication primitives. The device code uses internal headers from the HCOMM source tree, including `transport_pub.h`, `hccl_primitive_local.h`, and `hccl_primitive_remote.h`, and matching `libccl_kernel.so` and `libccl_kernel_plf.so` libraries. The host loads and launches the device kernel through ACLRT. The remote endpoint of a copy or reduction must be in a CCL buffer. A local copy can move data between CCL buffers and user input or output.

Set `HCCLANG_HCOMM_SOURCE_ROOT` at build time to the HCOMM source tree matching the installed device libraries. The generated project uses an AArch64 device C++ toolchain to compile and link an ABI probe before building the kernel. This path depends on HCOMM internal interfaces. Record compatibility for the CANN/HCOMM versions and devices that pass native builds and on-device tests.

#### CANN, HCCL, and Device Environment

- The Python DSL, XML/JSON export, and Python-side project generation do not require an installed CANN environment or an Ascend device.
- Compiling a generated project depends on the AICPU compilation toolchain and operator registration/runtime headers and libraries provided by the CANN toolkit.
- Both APIs require compatible installed CANN/HCOMM headers and libraries, `cann-cmake`, an AICPU toolchain, and a runtime environment. Provide `cann-cmake` through `HCCLANG_CANN_CMAKE_ROOT` or reuse the cache from an HCOMM source tree. The `hcomm` build requires that tree only when reusing its cache. The `legacy910` build always requires the matching HCOMM source tree. Neither build requires an HCCL source checkout.
- Real functional and performance validation requires supported Ascend hardware. A CPU/fake-SDK compile can validate only generated-code structure and interface contracts; it cannot replace native validation.

## Impact Analysis

### Build and Runtime Environment

#### Python Packages

- Python 3.9 or later;
- `lxml>=4.9`;
- `numpy>=1.23`.

Development and release validation also require `pytest`, `build`, and `twine`.

#### Generated AICPU Project

- Generation: a Python environment is sufficient; installing HCCLang and generating a project do not require HCOMM to be installed or built first.
- Compilation and execution require Linux, compatible installed CANN/HCOMM, `cann-cmake`, an AICPU toolchain, and Ascend hardware. The `legacy910` build also requires the matching HCOMM source tree. See [Dependency Interfaces](#dependency-interfaces).

### Impact Matrix

| Impact area | Impact and mitigation |
|------|------|
| Default HCOMM build and runtime | HCCLang lives in `cann/hcomm/experimental/eco_system/hcclang`. Installing its Python package does not require building HCOMM. This design does not add it to the default HCOMM CMake, `build.sh`, dynamic-loading, or runtime flows. Unless HCCLang is explicitly installed or invoked, existing HCOMM binaries, APIs, ABI, startup time, and runtime resource consumption remain unchanged |
| Repository size | The current candidate contains 171 files in `hcclang/` totaling approximately 1.21 MiB with Git-normalized line endings. Runtime-generated XML/JSON files, AICPU projects, wheels, `build/`, and `dist/` artifacts will not be committed |
| Python dependencies | `lxml` and `numpy` are introduced only when HCCLang is installed or used; `pytest`, `build`, and `twine` are used only for development validation. The default HCOMM C/C++ build must not install these Python packages implicitly over the network or system-wide |
| CI/validation time | HCCLang reuses the existing HCOMM gate system and does not establish an independent release gate. Enabling HCCLang validation adds time for pytest, package builds, and metadata checks. Native AICPU tests that depend on CANN, HCCL, or a device run only when the required environment is available. Actual duration and conditionally skipped items should be recorded before integration |
| Release method | Initially, the source and Python package metadata are delivered from the experimental directory, and users explicitly enter the project directory to install or invoke HCCLang. This change does not automatically include HCCLang in the default HCOMM `.run` package or publish it to PyPI. Any change to the release scope requires separate review |
| Runtime and performance | The DSL, Checker, and code generator are all invoked explicitly and have no runtime impact on HCOMM tasks that do not use HCCLang. Generated AICPU algorithms may consume additional stream, notify, channel, scratch, and communication resources; correctness and performance must be validated separately for each algorithm and product |
| Maintenance responsibility | Maintainers of the HCCLang directory are responsible for the Python API, dependency upgrades, algorithm examples, generators, documentation, and tests. Changes to HCOMM interfaces require corresponding validation and compatibility-matrix updates. A maintainer and Issue/PR routing must be defined before formal integration to avoid unowned experimental code |

## Compatibility Considerations

### HCCL Main Flow

As an independent tool under `cann/hcomm/experimental/eco_system/hcclang`, HCCLang does not enter the default HCCL build or runtime flow and therefore does not change existing public HCCL APIs, ABI, default algorithm selection, or user-visible behavior.

### Artifact Compatibility

XML/JSON and AICPU projects are currently experimental artifacts without a stable schema/version. An AICPU project depends on compatible HCCLang, HCOMM, and CANN versions, so its environmental compatibility risk is higher than that of pure XML/JSON export.

### Feature Flags, Release, and Usage

This change adds no feature flag to the HCCL main flow. HCCLang is initially delivered as an **Alpha/experimental source package**, obtainable either from its standalone source repository or from the integrated `cann/hcomm/experimental/eco_system/hcclang` directory. The `pyproject.toml` at the source root identifies the Python package version. The current candidate source declares version `0.1.0`; users must rely on the version metadata and compatibility notes in the source they download. At this stage, HCCLang is neither published to PyPI nor shipped as a prebuilt wheel in the HCOMM `.run` package.

The Chinese and English READMEs in `experimental/eco_system/` link to each project and describe maintenance responsibilities. The project files `README.md` and `README_en.md` in `experimental/eco_system/hcclang/` describe the scope, experimental status, separate installation, and compatibility requirements. They also explain who maintains the project, how to submit issues and pull requests, and how the SIG reviews proposals to promote or remove the project.

Downloading the source alone does not register HCCLang in a Python environment. Users need Python 3.9 or later and must download or check out the desired HCCLang version, then run the following command from the source root that contains `pyproject.toml`:

```bash
cd path/to/hcclang
python3 -m pip install .
```

This installation does not depend on HCOMM and does not require HCOMM to have been built. The command installs `hcclang` together with its `lxml` and `numpy` dependencies. Developers who need to run the tests can use `python3 -m pip install -e ".[dev]"` for an editable installation. After installation, a user may run a bundled algorithm example such as `python3 algos/Scatter_Dual_node_16P_DualRing_910C.py`, or import `hcclang` and construct an algorithm using `CHECK()`, `toXML()`, `toJSON()`, or `toAICPU()` as described in [External Interfaces](#external-interfaces).

DSL construction, the Checker, XML/JSON export, and Python-side AICPU project generation remain outside the default HCCL build flow, do not depend on HCOMM, and do not require an attached Ascend device. To build a generated project, prepare the environment for the selected API as described in [Dependency Interfaces](#dependency-interfaces). Release documentation must record version, device, and functional validation coverage for each API.

## Detailed Design

This section describes HCCLang's internal data flow, lowering pipeline, and generation mechanisms. User-facing function signatures and behavior are defined by [Architecture and Interface Contract](#architecture-and-interface-contract).

### Submission Lifecycle and Consistency Semantics

During lowering, HCCLang generates the instructions for these communications and publishes them to the HCCL queues. Before lowering, each call to `submit()` captures a snapshot of:

- descriptor and group structures;
- buffer/block layouts;
- stream configuration and `StreamPolicy`.

Pending submissions are lowered before the following operations:

- `toXML()`;
- `toJSON()`;
- `toAICPU()`;
- `CHECK()`;
- append-on-call local bypass operations such as `chunkLocalCopy()` and `chunkLocalReduce()` that must preserve ordering with the current HCCL instruction queues;
- normal exit from the `HCCLANG` context.

The lifecycle provides the following guarantees:

- modifying the original group, buffer layout, or policy object after submission does not change the captured snapshot;
- repeated exports reuse published instructions and do not append them again;
- results are published only after lowering succeeds completely; no partial result is published on failure;
- completed submissions remain valid, while a failed submission remains pending until it is retried or the program is discarded;
- if user code raises an exception, context exit preserves the original exception and does not additionally drain pending submissions.

### AICPU Custom-operator Generation

#### AICPU Lowering

AICPU lowering converts HCCL instructions into the following principal IR entities:

- `AicpuProgram` and `AicpuRankProgram`
- `AicpuBufferRef` and `AicpuBufferSpace`
- `AicpuCopyOp`
- channel signal/wait operations
- thread signal/wait operations
- remote-operation kinds and optional route metadata

Route metadata comes from optional HCCL instruction fields, which the public DSL normally leaves unset. Keep the reserved `link` parameter at `None`. Pattern recognition compares candidates' `link` values. AICPU lowering does not use the parameter to select a route.

The lowering process and AICPU scheduler validate the following.

- rank, stream, and thread mappings;
- resource limits for notifies, peers, queues, and related resources;
- the validity of local/remote buffer endpoints;
- read/write direction and remote-operation kind;
- reduction-operation and data-type combinations;
- runtime count, buffer extents, and integer overflow;
- combinations of remote operations, buffers, streams, and resources.

Unsupported operations, buffers, reduction types, or resource combinations fail during generation so that a project known to be invalid is not emitted.

#### Generated Project

The generated project includes, but is not limited to:

- host-side operator registration, kernel loading, and launch code;
- per-rank AICPU instructions and kernel entries;
- kernel metadata/JSON;
- a runtime-count header;
- root, host, kernel, and testcase CMake configurations;
- an example runner;
- build/run scripts.

Python-side project generation requires neither HCOMM, a device, nor an installed CANN environment. Set `HCCLANG_ASCEND_INSTALL_PATH` or `ASCEND_HOME_PATH` to locate the Toolkit at build time and follow the requirements for the selected API in [Dependency Interfaces](#dependency-interfaces).

#### Runtime Count

`HCCLANG(logical_count=N)` records the logical baseline count of the DSL for each rank. The generated runner accepts a positive integer multiple of this count, and buffer offsets and transfer lengths are scaled by the same factor. Invalid multiples, integer overflow, and buffer overruns are rejected.

When scratch or CCL buffer capacity is greater than the logical input size, `logical_count` should be specified explicitly. If omitted, the AICPU backend attempts to infer the baseline from the user-input instruction range.

### Core Data Structures

1. **Program and manager**: `HCCLANG` manages the current program, while `ProgramManager` holds buffer, communication, submission, and instruction-lowering state.
2. `BufferLayout` holds the capacity and partition of one buffer on one rank. `StaticBufferManager` validates ranges, updates layouts across ranks and resolves each logical block to a `DataBlock` with an offset and length.
3. **Communication descriptor and group**: represent copy/reduce transfers and the scope of concurrent execution, and support communication graph reversal.
4. **Submission snapshot**: freezes groups, buffer layouts, policies, and program configuration as an independent or joint scheduling unit.
5. **HCCL instruction queue**: organizes local copies, reductions, remote communication, and synchronization instructions by rank and queue/stream.
6. **AICPU IR and schedule**: represent device buffers, remote operations, channel/thread synchronization, and per-rank resource plans.
7. **Checker/simulator state**: simulates buffer and queue execution for each rank and compares it with a collective reference result.

## Test Plan

### Standard Tests and Package Build

The complete test suite uses pytest rather than only running a unittest subset:

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
python -m build
python -m twine check dist/*
```

### DSL and Submission Tests

- argument validation for `buf.range()` and `buf.block()`, mixed legacy and new operands, equivalent exports, buffer initialization, partitioning and local operations.
- rejection of negative capacities by `chunkInit()`. `chunkSlice()` rejects ranges outside the declared capacity and invalid slicing parameters, preserving existing partitions on every rank when validation fails.
- `chunkCopy` and `chunkReduce` descriptors.
- `group(mask, map_fn)` input validation and row-major behavior.
- descriptor ownership, duplicate descriptors, and cross-program rejection.
- independent and joint submissions.
- later changes to original objects leaving submitted content unaffected, repeated submission, and resubmission after reverse.
- flush on normal exit and no flush on exceptional exit.
- no partial publication after lowering failure.
- equivalence between `StreamPolicy` and legacy scheduling options.
- automatic identification of Duplex pairs and simple Rings, per-Group recognition in joint submissions, compatible reductions to a shared destination, and preservation of affected schedules when accesses conflict.

### XML/JSON and Checker

- XML/JSON export by rank, resource mode, and split mode;
- automatic flush before export;
- no duplicate instruction append on repeated export;
- `CHECK()` in-memory validation;
- `Checker` offline XML validation;
- comparison against collective references, including detection of incorrect results and validation with a specified root;
- rejection of unknown `ref` values, missing roots, and non-`SUM` reductions in memory and XML checks;
- rejection of invalid `split_by_rank` values outside the Boolean and legacy string forms, and invalid `resource_mode` values.

### AICPU Tests

- lowering HCCL instructions to AICPU IR;
- rank/stream/thread/notify/peer scheduling;
- rejection of resource-limit violations, invalid endpoints, unknown `api` values, and invalid `op_name` and `kernel_name` values;
- generation of HCOMM and legacy910 projects from the same DSL, including checks of kernel entries and build scripts;
- host/kernel code-generation contracts;
- runtime-count scaling, overflow, and buffer extents;
- unchanged XML/JSON before and after AICPU export;
- fake-SDK C++ compilation;
- public-API smoke tests from a built wheel outside the source tree;
- native Linux/CANN build tests for each API, using the matching HCOMM source tree for legacy910.

Record generation, native build, and multi-rank device results by API, CANN/HCOMM version, and device. Keep experimental-branch legacy910 measurements as reference evidence and record on-device results for the open-source candidate separately.

### Algorithm Regression

Run all default entry points and major non-default variants under `algos/`, covering AllReduce, AllGather, ReduceScatter, Scatter, All2All, and Broadcast. Record each entry point's generated artifacts, Checker result, and known failures so that the test report contains reproducible results rather than only a list of algorithm names.

## Risk Assessment

### Potential Risks

- **API migration risk**: Although most legacy public entry points remain, misspelled and internal names have been removed.
- **Buffer-validation risk**: `BufferSize` construction accepts negative capacities. `chunkInit()` reports the error when creating the initial blocks.
- **Pattern recognition scope**: Lowering identifies Duplex pairs and simple Rings within a Group. A conflict or ambiguous candidate can leave affected transfers in their original schedule.
- **Global program-state risk**: The current program uses process-global state; nested, multithreaded, and reentrant scenarios require restrictions and tests.
- **Format-evolution risk**: XML/JSON and generated projects do not yet have a stable schema/version.
- **Simulation-accuracy risk**: The Checker validates collective results only and cannot replace device-side functional or performance validation.
- **AICPU compatibility risk**: Generated code is affected by CANN, HCCL, compilation-toolchain, and device versions.
- **Runtime-count risk**: Incorrect scaling can cause buffer-extent, integer-overflow, or resource issues.
- **Output-directory risk**: Repeated generation may overwrite existing artifacts; directory-management behavior must be documented.
- **Dependency risk**: Differences in Python and third-party dependency versions may affect installation and simulation behavior.

### Risk Mitigation

- Place the code in `cann/hcomm/experimental/eco_system/hcclang`, without adding it to the default HCOMM build or release flow or to the default HCCL build or runtime flow.
- Document the public DSL as the primary interface. See [External Interfaces](#external-interfaces) for naming conventions and [Artifact Export](#artifact-export) for compatibility entry points.
- Use structural tests to prevent algorithm examples from reverting to the legacy communication API.
- Before promotion from Alpha, evaluate rejecting negative capacities earlier in the `BufferSize` constructor.
- Add automated tests for submissions, failure atomicity, scheduling synchronization, and export invariance.
- Perform strict validation of IR, resources, buffers, routes, and reductions during AICPU generation.
- Add version identifiers and compatibility policies to XML/JSON and generated projects in the future.

## Alternative Solutions

### Integrate Directly into the Main HCCL Codebase

This would provide tighter integration with the HCCL build, runtime, and device environment. However, the DSL, artifact formats, and AICPU backend are still at the Alpha stage. Direct integration into the main flow would expand API, ABI, and maintenance risks and make rapid iteration more difficult.

### Submit Only the DSL, XML/JSON, and Checker, Without AICPU

This would reduce dependencies and the review scope. However, the current repository already provides a complete path from the DSL to an AICPU custom-operator project. Removing AICPU would make the submitted content inconsistent with the actual implementation, documentation, examples, and tests, and it would fail to demonstrate backend realization.

### Submit Only Algorithm Examples and Documentation

This would keep the change small. However, without the DSL, submissions, instruction generation, Checker, and AICPU lowering, the community could not reproduce the complete development and validation workflow.

### Introduce HCCLang as an Independent Experimental Ecosystem Project

This RFC selects this alternative. It preserves the complete Python DSL, validation tools, and AICPU generation path while controlling the impact on the HCCL main flow through directory isolation. Further integration with the main HCCL capabilities can be evaluated later based on API stability, integration-validation results, and community feedback.

## Open Issues

The following questions must be resolved during PR review or in follow-up RFCs:

- the HCCLang maintainer and Issue/PR routing;
- whether to add schema versions and compatibility commitments for XML/JSON;
- whether the generated AICPU project should become a stable public artifact;
- the range of CANN/HCCL versions supported by HCOMM;
- constraints imposed by HCCLang's current global program state on nested and multithreaded use;
- long-term integration among XML/JSON, the Checker, HCCL Test, and real AICPU execution flows.

These questions must not be labeled collectively as “non-blocking.” During PR review, each item should be classified as a blocker for this change, an accepted limitation, or follow-up work, with an owner and target release assigned.

---

## Review Records

- Review status. The design review confirmed `cann/hcomm` as the host repository. The implementation uses `experimental/eco_system/hcclang/`. The final RFC decision is pending.
- Design changes. The public DSL groups concurrent transfers, and lowering recognizes patterns within each submitted Group. The reserved topology argument accepts only `None`. AICPU generation supports both `hcomm` and `legacy910`.
- Validation. Implementation candidate `7025dc7` passed 413 tests and 172 subtests on Windows with Python 3.11.7. Two Linux-only native AICPU build tests were skipped. HCOMM CI verified bilingual pairing and license compliance for the earlier implementation revision `d3f4b94`. [CI #14395](https://gitcode.com/cann/hcomm/actions/runs/eb5bcc791eee460c9675a5d97b7cdabb)
- See [Risk Assessment](#risk-assessment) and [Open Issues](#open-issues) for risks and follow-up items. Record accepted risks and tracking issues once the review confirms them.
