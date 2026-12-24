# Topo Address Info

## Introduction

In the Ascend 950 chip generation, the hyperplane uses the Unified Bus for networking. Multiple different topology networking methods are used across different product forms. This module is used to discover the endpoint addresses of each edge under different topologies.

## Networking Introduction

Two main types of networking are used: MESH and CLOS. For related information, refer to the paper: https://arxiv.org/abs/2503.20377

### MESH Networking

Each NPU has a direct physical link to every other NPU, so there is a pair of independent communication addresses. For example, if there are 8 NPUs on the same NPU board, there are 8 * 7 / 2 = 28 physical paths, that is, 28 pairs of communication addresses.

### CLOS Networking

Any two NPUs communicate through a switch chip. Therefore, one NPU requires one address. In common networking scenarios, due to reliability and other reasons, CLOS networking can usually be divided into multiple planes, with each plane corresponding to one address. For example, in a liquid-cooled POD, NPUs use two independent logical ports to connect to two separate network planes.

## Networking Planning

### Network Layer Description

In the 950 chip generation, the network is divided into multiple layers based on communication quality and range.

| Network Layer | Description |
|:-------| :-----------|
| 0 | Highest communication quality and lowest latency. Mostly MESH networking, mainly the fullmesh network within the same NPU board and the box-level network in POD form. |
| 1 | Second-highest communication quality and medium latency. CLOS networking with a larger communication range, at the super node level, still within the scale-up range. |
| 2 | Lowest communication quality. CLOS networking with the entire cluster as the communication range. Mainly scale-out networks such as ROCE or UBOE. |

### Network Address Description

| Network Layer | Description |
|:-------| :-----------|
| 0 | Because MESH networking is the primary method, there are multiple pairs of communication addresses. In topo_addr_info, this is expressed as the address of each port on each NPU. The address type is EID. |
| 1 | Fill in the address based on the networking plane. In multi-plane networking, the number of addresses is the same as the number of planes. Traffic is distributed among different planes during collective communication. The address type is EID. |
| 2 | The address planning is the same as layer 1. The address type is IP address. RoCE IP source: prefer parsing the topology XML (trying /var/run/ascend-topologyd/virtualTopology.xml first, then /etc/virtualTopology.xml) to extract the NPU×NIC affinity groups; switch to /etc/virtualTopology.xml only when the primary file is missing or fails to parse; when neither XML is available, or the parsed result contains no affinity, fall back to the driver topo interface — enumerate the HCA names visible to this process via libibverbs ibv_get_device_list, then query the topo type of each NPU and HCA pair one by one via the driver interface dcmiv2_get_topo_info_by_device_id_and_nic_name; an NPU×HCA pair whose topo type is DCMI_TOPO_TYPE_UB is treated as affined and used to build the affinity matrix; finally assign a RoCE IP to each NPU based on affinity: NPUs with fewer available NICs are assigned first, with ties broken by ascending phyId; each NPU considers only its affined NICs with resolvable addresses, starts from an offset derived from its phyId, scans in a ring, and picks the NIC currently assigned to the fewest NPUs, so that a NIC is shared as evenly as possible among the NPUs affined to it; an NPU with no assignable NIC fails without affecting other NPUs. Before resolving the IP, the NIC name is first mapped to its HCA name (eth names first via /sys/class/net/&lt;eth&gt;/device/infiniband; for a bond master, via its member ports listed in bonding/slaves and their device/infiniband; if both fail, the name is treated as an HCA name), and the HCA is checked for usability (present in the libibverbs device list and openable via ibv_open_device); unusable NICs are not assigned an IP. When resolving the IP, the netdev's own address is tried first; if that fails (the input is an HCA name, or the netdev has no address), resolution proceeds on the HCA: its GID table is read first (/sys/class/infiniband/&lt;hca&gt;/ports/&lt;port&gt;/gids), using only entries whose port state is ACTIVE and GID type is RoCE v2 (gid_attrs/types), filtering out all-zero, loopback, and link-local addresses, with IPv4 (v4-mapped) preferred and IPv6 as fallback. Before resolution, the netdev under device/net must be usable: a normal NIC and a bond master must satisfy carrier=1, operstate=up, and IFF_UP/IFF_RUNNING, and a bond slave is judged by its bond master's carrier=1 and operstate=up; when no usable GID exists or the netdev is unavailable, fall back to device/net + getifaddrs (IPv4 preferred, otherwise the first non-link-local IPv6). |
