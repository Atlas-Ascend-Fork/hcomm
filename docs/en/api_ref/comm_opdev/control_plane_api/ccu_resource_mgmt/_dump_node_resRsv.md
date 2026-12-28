# Variable/Event Resource Reservation

<!-- md-trans-meta sourceCommit=6e7bd2fdb1d97363bcf3915165e807900e848153 translatedAt=2026-12-07T11:31:37.794Z pushedAt=2026-12-18T03:12:45.324Z nl=2 -->

Reserve variable (scalar register) or event (completion event unit) resources with consecutive physical numbers on a CCU instance and obtain a reservation handle. Then query the cached virtual addresses of the resources in the segment through the handle for binding within the kernel or sharing with target modules outside the CCU.

- [HcommCcuVariableAlloc](HcommCcuVariableAlloc.md)
- [HcommCcuEventAlloc](HcommCcuEventAlloc.md)
- [HcommCcuVariableGetAddr](HcommCcuVariableGetAddr.md)
- [HcommCcuEventGetAddr](HcommCcuEventGetAddr.md)
