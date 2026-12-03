# HCCL Code Examples

English | [简体中文](./README.md)

This directory provides example code for implementing collective communication using HCCL interfaces in different scenarios.

## Communicator Management

- [One NPU Device per Process (Initialize Communicator Based on Root Node Information)](./01_communicators/01_one_device_per_process)
- [One NPU Device per Process (Initialize Communicator Based on Rank Table)](./01_communicators/02_one_device_per_process_rank_table)
- [One NPU Device per Thread (Initialize Communicator Based on Root Node Information)](./01_communicators/03_one_device_per_pthread)

## ACL Graph (Capture and Replay)

- [AllReduce Capture and Replay (C++, HCCL + ACL Graph)](./02_aclgraphs/01_allreduce_aclgraph)
- [AllReduce Capture and Replay (Python, torch_npu + torch.distributed)](./02_aclgraphs/02_allreduce_aclgraph_torch_npu)
