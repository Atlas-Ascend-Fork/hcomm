# Overall Process

<!-- md-trans-meta sourceCommit=8e6429ce52315c2dee39acbce2ce8c5753423e85 translatedAt=2026-12-07T11:04:24.141Z pushedAt=2026-12-18T03:16:17.625Z nl=2 -->

The development process of HCCL communication operators is as follows:

![](figures/ccu_dev_flow.png)

1. **Defining the operator API**: The communication operator API is defined based on the function of the communication operator.
2. **Querying topology information**: Obtain information such as the network hierarchy and number of nodes in the communicator.
3. **(Optional) Selecting algorithms**: To maximize communication performance, different algorithms are often used for different topologies and data sizes. Therefore, the optimal communication algorithm needs to be selected based on topology information.
4. **Creating resources**: Allocate resources such as memory, threads, Notify, and channels required by the communication algorithm, and complete CCU kernel registration and resource allocation.
5. **Dispatching the operator**: Dispatch the operator kernel to the communication engine for execution.
6. **Executing the algorithm**: Communication resources are used to synchronize and transfer data among ranks through the CCU, thereby completing the collective communication operation.
