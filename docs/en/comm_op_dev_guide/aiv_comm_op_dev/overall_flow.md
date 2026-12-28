# Overall Process

<!-- md-trans-meta sourceCommit=8e6429ce52315c2dee39acbce2ce8c5753423e85 translatedAt=2026-12-07T11:02:38.347Z pushedAt=2026-12-18T03:16:17.622Z nl=2 -->

The development process of HCCL communication operators is as follows:

![AIV communication operator development process](figures/aiv_dev_flow.png)

1. **Defining the operator API**: Based on the function of the communication operator, define the communication operator API.
2. **Querying topology information**: Obtain information such as the network hierarchy and number of nodes in the communicator.
3. **(Optional) Selecting algorithms**: To maximize communication performance, different algorithms are often used for different topologies and data sizes. Therefore, select the optimal communication algorithm based on topology information.
4. **Creating resources**: Allocate the memory, thread, Notify, channel, and other resources required by the communication algorithm.
5. **Scheduling tasks**: Use communication resources to coordinate each rank for synchronization and data movement, completing the collective communication operation.
6. **Dispatching the operator**: Dispatch the operator kernel to the communication engine for execution.
