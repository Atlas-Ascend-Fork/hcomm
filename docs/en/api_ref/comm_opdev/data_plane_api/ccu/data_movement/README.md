# Introduction

<!-- md-trans-meta sourceCommit=0f7cb130eea721405607033c7ce8c5b1d4b27fb7 translatedAt=2026-12-07T11:51:25.718Z pushedAt=2026-12-18T03:12:45.362Z nl=2 -->

This section provides data movement APIs for moving bytes within the CCU kernel between local on-chip memory, local CcuBuffer, and peer on-chip memories across ranks, with an optional reduction operation during the movement.

All data movement APIs are asynchronous. When the hardware completes a movement, it automatically sets bit `mask` of `event` to 1, and the downstream waits for the completion signal through `EventWait`. Based on the data path, the APIs are divided into the following two categories:

| Type | Applicable Scenario | API |
| --- | --- | --- |
| Local operation | Copy and reduction between local on-chip memory and local on-chip memory, or between local on-chip memory and local CcuBuffer | [LocalCopy](LocalCopy.md), [LocalReduce](LocalReduce.md) |
| Cross-rank operation | Read and write data between local and peer on-chip memories through a channel, with optional reduction | [Read](Read.md), [ReadReduce](ReadReduce.md), [Write](Write.md), [WriteReduce](WriteReduce.md) |

Cross-rank operations require that all `ChannelHandle` belong to the same die, which is uniformly validated by the framework.

## API List

- [LocalCopy](LocalCopy.md)
- [LocalReduce](LocalReduce.md)
- [Read](Read.md)
- [ReadReduce](ReadReduce.md)
- [Write](Write.md)
- [WriteReduce](WriteReduce.md)
