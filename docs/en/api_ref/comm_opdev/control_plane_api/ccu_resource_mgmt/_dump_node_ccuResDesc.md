# Resource Descriptor

<!-- md-trans-meta sourceCommit=6e7bd2fdb1d97363bcf3915165e807900e848153 translatedAt=2026-12-07T11:31:38.612Z pushedAt=2026-12-18T03:12:45.324Z nl=2 -->

The CCU resource descriptor describes the quantity specifications of various resources required by a CCU instance, such as loops, buffers, variables, addresses, events, threads, and instructions. It supports creating and destroying the descriptor, setting and querying resource quantities by type, querying the owning IO die ID, counting the resource requirements of a kernel, and querying the maximum contiguous remaining resources on an IO die.

- [HcommCcuInsResDescCreate](HcommCcuInsResDescCreate.md)
- [HcommCcuInsResDescDestroy](HcommCcuInsResDescDestroy.md)
- [HcommCcuInsResDescSetNum](HcommCcuInsResDescSetNum.md)
- [HcommCcuInsResDescQueryNum](HcommCcuInsResDescQueryNum.md)
- [HcommCcuInsResDescQueryDieId](HcommCcuInsResDescQueryDieId.md)
- [HcommCcuKernelQueryResReq](HcommCcuKernelQueryResReq.md)
- [HcommCcuQueryRemainResDesc](HcommCcuQueryRemainResDesc.md)
