# Selecting Algorithms

<!-- md-trans-meta sourceCommit=8e6429ce52315c2dee39acbce2ce8c5753423e85 translatedAt=2026-12-07T10:59:23.833Z pushedAt=2026-12-18T03:16:17.615Z nl=2 -->

## Selection Policy

The AI CPU communication operator should select a communication algorithm based on the actual physical topology, for example:

- For a single-server multi-device mesh topology, the Mesh algorithm is recommended to leverage direct inter-device links for parallel communication.
- For a topology with multiple servers and a single device per server, the NHR algorithm is recommended for communication along cross-server links.

The following figure shows the AI CPU communication algorithm selection:

![](./figures/algo_select_new.png)

> [!NOTE] Note
>
> 1. Algorithm selection should be based on the actual physical topology queried from the runtime environment, rather than determining the topology solely by the number of ranks.
> 2. If a custom operator supports only one physical topology and one algorithm implementation, you can skip the algorithm selection step and directly use that algorithm.

## Sample Code

```c
CommEngine engine;
if (engine == CommEngine::COMM_ENGINE_AICPU_TS) {
    algName = "AicpuMesh";  // Select the Mesh algorithm expanded by the AI CPU.
} else {
    return HCCL_E_NOT_SUPPORT;
}
```
