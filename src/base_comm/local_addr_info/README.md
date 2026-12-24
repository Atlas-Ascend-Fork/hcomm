# topo addr info

## 简介

昇腾芯片在950代际中, 超平面使用Unified Bus总线组网，在不同产品形态中使用多种不同的拓扑组网方式, 本模块用于在发现在不同拓扑下每条边的端点地址

## 组网介绍

组网主要采用了MESH和CLOS两种类型组网。相关介绍可参考论文：https://arxiv.org/abs/2503.20377  

### mesh组网

即每个NPU之间均有一条直连的物理链路，因此有一对独立的通信地址。 例如在同一个NPU板上有8个NPU，因此存在8*7/2 = 28条物理路径，即28对通信地址

### CLOS组网

任意两个NPU之间通过交换芯片转发。 因此一个NPU址需要一个地址。 在常见组网中，由于可靠性等原因，CLOS组网通常可以分为多个平面，每个平面对应一个地址。例如在液冷POD中，NPU使用两个独立的逻辑口连接两个分开的网络平面

## 组网规划

### 网络层级说明

在950芯片代际中，按通信质量和范围，将网络划分为多层

| 网络层级| 说明 |
|:-------| :-----------|
|0  |通信质量最高，时延最低。多为MESH组网，主要是同一个NPU单板内的fullmesh网络和POD形态的框级网络|
|1  |通信质量次高，时延中等。为CLOS组网， 通信范围较大，为超节点范围， 仍然在scale up范围内    |
|2  |通信质量最低，CLOS组网， 通信范围为整个集群，主要是ROCE或者UBOE这类scale out网络|

### 网络地址说明

| 网络层级| 说明 |
|:-------| :-----------|
|0  | 由于是mesh组网为主，因此有多对通信地址， 在topo addr info中表达为每个NPU上每个端口的地址， 地址类型为EID |
|1  | 根据组网平面填写地址， 多平面组网时，地址数量与平面数量相同 ， 集合通信在不同平面之间做流量分担 ，地址类型为EID|
|2  |地址规划与层1相同， 地址类型为IP地址。 RoCE IP地址来源：优先解析拓扑XML（按顺序尝试 /var/run/ascend-topologyd/virtualTopology.xml、/etc/virtualTopology.xml）提取NPU×NIC亲和分组；仅当主路径文件缺失或解析失败时才尝试 /etc，两处均不可用或解析结果无任何亲和时回退到驱动topo接口，先通过 libibverbs 的 ibv_get_device_list 枚举本进程可见的 HCA 名，再逐个查询各NPU与该 HCA 的拓扑类型（驱动接口dcmiv2_get_topo_info_by_device_id_and_nic_name），类型为DCMI_TOPO_TYPE_UB的NPU×HCA记为亲和并构建亲和矩阵；最终依据亲和关系为各 NPU 分配 RoCE IP：可分配网卡少的 NPU 优先分配，同数量按 phyId 升序；每个 NPU 只在自身亲和且地址可解析的网卡中，从由 phyId 算出的起点开始回环，选择当前已分配 NPU 最少的网卡，使同一网卡尽量平均分给亲和它的 NPU；分不到网卡的 NPU 返回失败，不影响其他 NPU。解析 IP 前先将网卡名统一转为 HCA 名（eth 名优先通过 /sys/class/net/&lt;eth&gt;/device/infiniband 反查，bond 主口则遍历 bonding/slaves 中的成员口、按其 device/infiniband 反查，均失败再按 HCA 名原样处理），再校验该 HCA 是否可用（能否在 libibverbs 设备列表中找到并可被 ibv_open_device 打开）；不可用则不分配 IP。解析 IP 时先按 name 取网卡自身地址，失败（输入为 HCA 名或网卡无地址）再按 HCA 解析：优先读取该 HCA 的 GID 表（/sys/class/infiniband/&lt;hca&gt;/ports/&lt;port&gt;/gids），仅采用端口 state 为 ACTIVE、GID 类型为 RoCE v2（gid_attrs/types）的条目，过滤全零、环回、链路本地地址，IPv4（v4-mapped）优先、IPv6 兜底；解析前校验 device/net 下网卡可用性：普通网卡与 bond 主口需 carrier=1、operstate=up 且 IFF_UP 与 IFF_RUNNING 同时满足；bond 从口按主口 carrier=1 且 operstate=up 判定，GID 表无可用地址或网卡不可用时回退 device/net + getifaddrs（IPv4 优先，其次首个非链路本地 IPv6）|
