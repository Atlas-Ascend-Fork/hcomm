# Defining Operator APIs

<!-- md-trans-meta sourceCommit=8e6429ce52315c2dee39acbce2ce8c5753423e85 translatedAt=2026-12-07T10:59:10.122Z pushedAt=2026-12-18T03:16:17.614Z nl=2 -->

Developers need to first create an operator API definition header file based on the functionality of the communication operator. Subsequent calls to this communication operator depend on this header file.

Take the custom point-to-point communication operators Send and Receive as an example. The Send operator sends data at a specified location on the local rank to the remote end, while the Receive operator receives data from the remote end to a specified location on the local rank. The two must be used in pairs. Therefore, in addition to communicator information and stream information, this type of operator API also requires the data address, data size, data type, and remote rank ID. The API is defined as follows:

```c
HcclResult HcclSendCustom(void *sendBuf, uint64_t count, HcclDataType dataType, uint32_t destRank, HcclComm comm, aclrtStream stream);
HcclResult HcclRecvCustom(void *recvBuf, uint64_t count, HcclDataType dataType, uint32_t srcRank, HcclComm comm, aclrtStream stream);
```
