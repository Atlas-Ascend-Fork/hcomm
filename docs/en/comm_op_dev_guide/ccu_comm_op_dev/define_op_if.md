# Defining Operator APIs

<!-- md-trans-meta sourceCommit=8e6429ce52315c2dee39acbce2ce8c5753423e85 translatedAt=2026-12-07T11:03:46.963Z pushedAt=2026-12-18T03:16:17.624Z nl=2 -->

Developers need to first create an operator API definition header file based on the functionality of the communication operator. Subsequent calls to this communication operator depend on this header file.

Take the custom communication operator AllGather as an example. This type of operator API requires the source address, destination address, source data size, data type, as well as the communicator and stream information. Its API definition is as follows:

```c
HcclResult HcclAllGatherCustom(void *sendBuf, void *recvBuf, uint64_t sendCount, HcclDataType dataType, HcclComm comm, aclrtStream stream);
```
