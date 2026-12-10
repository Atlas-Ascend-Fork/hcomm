/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef LEVEL1_PROXY_COMMON_H
#define LEVEL1_PROXY_COMMON_H

#include <cstdint>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

/*
 * CANN 公共类型头（9.3 起全部以 CANN 包为准，不再维护本地兜底副本）。
 *
 * hcomm_res_defs.h / hcomm_channel.h / hccl_comm.h 内含 static inline 函数
 * HcommChannelDescInit / HcclCommConfigInit / ThreadConfigInit 等；北向代理保留了
 * 前两者的同名导出桩（劫持契约）。这里在包含期间临时重命名头文件内联函数，
 * 避免公共头的所有使用者与导出桩发生重复定义。宏在包含完成后立即取消，
 * 导出桩所在翻译单元仍以真实函数名定义外部符号。
 *
 * 另：CANN 头把北向 API 声明为 HCOMM_WEAK_SYMBOL（弱符号，服务于真实链接场景）。
 * 弱声明若先于桩定义出现，GCC 会把桩定义本身也标成 weak，静态链接时可被测试 TU 的
 * 同名 fake 顶掉（LD_PRELOAD 场景则不受影响，但回归测试依赖强符号语义）。北向劫持
 * 契约要求桩导出强符号，故包含期间统一中和该属性，包含完成后恢复宏原状。
 * 注意：本头被包含的 TU 中，凡需要以 HCOMM_WEAK_SYMBOL 属性声明外部符号的（如
 * level2 拦截层以弱符号转调真身），必须在本头包含之后自行重新定义该宏。
 */
#define HcommChannelDescInit HcommChannelDescInitHeaderInline
#define HcclCommConfigInit HcclCommConfigInitHeaderInline
#define HCOMM_WEAK_SYMBOL
#include "hccl/hccl_types.h"
#include "hccl/hcomm_res_defs.h"
#include "hccl/hcomm_channel.h"
#include "hccl/hccl_res.h"
#include "hccl/hccl_comm.h"
#include "hccl/hccl_rank_graph.h"
#include "hccl/hcomm_primitives.h"
#undef HCOMM_WEAK_SYMBOL
#undef HcommChannelDescInit
#undef HcclCommConfigInit

#include "runtime_state/sim_models.h"

namespace sim {

// Level1 task generation uses its original single-communicator model rather
// than level2's HcclComm handle mapping.
uint32_t GetCurrRankId();

/**
 * @brief Rank table中记录的网络拓扑类型。
 */
enum class RankTableTopoType { CLOS = 0, MESH_1D, MESH_2D, A3_SERVER, A2_AX_SERVER, CUSTOM };

/**
 * @brief 拓扑文件中一条边的连接类型。
 */
enum class TopoLinkType { PEER_TO_PEER = 0, PEER_TO_NETWORK };

/**
 * @brief 拓扑文件中连接接口所在的位置。
 */
enum class TopoAddressPosition { DEVICE = 0, HOST };

/**
 * @brief topo.json中一条连接边的结构化信息。
 */
struct TopoEdgeInfo {
    uint32_t netLayer = 0;                /**< 连接所属网络层 */
    uint32_t topoInstanceId = 0;          /**< 连接所属拓扑实例 */
    RankTableTopoType topoType;           /**< 拓扑实例类型 */
    TopoLinkType linkType;                /**< 点到点或点到网络连接 */
    TopoAddressPosition position;         /**< 接口位于Device侧或Host侧 */
    uint32_t localA = 0;                  /**< A端本地ID */
    std::vector<std::string> localAPorts; /**< A端使用的端口 */
    uint32_t localB = 0;                  /**< B端本地ID，仅点到点连接使用 */
    std::vector<std::string> localBPorts; /**< B端使用的端口，仅点到点连接使用 */
    std::vector<std::string> protocols;   /**< 连接支持的协议，已去重 */
};

/**
 * @brief Rank在一个网络层中使用的一条通信地址信息。
 */
struct RankAddressInfo {
    std::string address;            /**< 地址文本，对应addr字段 */
    std::string addressType;        /**< 地址类型，对应addr_type字段 */
    std::string planeId;            /**< 网络平面标识，对应plane_id字段 */
    std::vector<std::string> ports; /**< 该地址对应的端口列表 */
};

/**
 * @brief Rank在一个网络层中的完整拓扑信息。
 *
 * rank table字段和topo.json连接边在Load阶段合并到同一个结构中，
 * 查询阶段只需要读取m_rankList。
 */
struct RankLevelInfo {
    uint32_t netLayer = 0;                        /**< 网络层编号，对应net_layer字段 */
    std::string netInstanceId;                    /**< 网络实例标识，对应net_instance_id字段 */
    std::string netType;                          /**< 网络类型，对应net_type字段 */
    std::string netAttr;                          /**< 网络属性，对应net_attr字段 */
    std::vector<RankAddressInfo> rankAddressList; /**< 对应rank_addr_list数组 */
    std::vector<TopoEdgeInfo> topoEdgeList;       /**< 该网络实例从topo.json获得的连接边 */
    /**
     * 本 rank 在该网络层所属的拓扑实例 ID 列表（来自 topo.json 的实例声明）。
     *
     * 归属判定依据是实例的 local id 集合是否包含本 rank 的 localId，而**不是**本 rank
     * 是否在该实例内有物理边：单 rank 网络实例（如独占 server 的 rank）没有边，但仍是
     * 一个合法的拓扑实例（HComm 记为 0 号实例）。
     */
    std::vector<uint32_t> topoInstanceIds;
};

/**
 * @brief Rank表中单个rank的信息结构体。
 */
struct RankInfo {
    uint32_t rankId = 0;                  /**< rank的ID，对应rank_id字段 */
    uint32_t deviceId = 0;                /**< 设备ID，对应device_id字段 */
    uint32_t localId = 0;                 /**< 本地ID，对应local_id字段 */
    std::vector<RankLevelInfo> levelList; /**< rank table和topo.json合并后的层信息 */
};

/**
 * @brief RankTable拓扑信息查询结果。
 */
enum class RankTableQueryStatus {
    SUCCESS = 0,
    LOAD_FAILED,
    RANK_NOT_FOUND,
    LAYER_NOT_FOUND,
    TOPO_INSTANCE_NOT_FOUND,
    ENDPOINT_NOT_FOUND,
    UNSUPPORTED_TYPE,
    INVALID_PARAMETER,
    INVALID_DATA
};

/**
 * @brief 一个可以对外描述的rank通信端点。
 *
 * 每条记录对应“一个通信接口上的一个协议”。同一接口支持两个协议时，
 * 会生成两条端点记录。
 */
struct RankEndpointInfo {
    std::string address;            /**< 地址文本 */
    std::string addressType;        /**< EID、IPV4、IPV6或ID */
    std::string protocol;           /**< 该端点使用的通信协议 */
    std::vector<std::string> ports; /**< 接口包含的端口 */
    TopoAddressPosition position;   /**< 接口位置 */
    uint32_t deviceId = 0;          /**< rank对应的物理设备ID */
    uint32_t localDieId = 0;        /**< 从端口编号得到的本地Die ID */
};

/**
 * @brief 一条源rank到目的rank的结构化通信连接。
 */
struct RankLinkInfo {
    RankEndpointInfo sourceEndpoint;      /**< 源端点 */
    RankEndpointInfo destinationEndpoint; /**< 目的端点 */
    std::string protocol;                 /**< 链路协议 */
    uint8_t hop = 1;                      /**< 链路跳数 */
};

/**
 * @brief RankTable单例类，用于解析和管理rank_table.json。
 *
 * Rank table文件是一个JSON格式的文件，配置了参与集合通信的NPU资源信息。
 * 该类在Load阶段完成解析和数据合并，后续查询只读取缓存。
 * 当前实现按照单线程调用场景设计，只有Load阶段使用互斥锁。
 *
 * 使用示例：
 * @code
 *   sim::RankTable& rt = sim::RankTable::Instance();
 *   if (rt.Load(rankTableFile)) {
 *       uint32_t rankSize = rt.GetRankSize();
 *       int deviceId = rt.GetDeviceId(rank);
 *   }
 * @endcode
 */
class RankTable {
public:
    /**
     * @brief 获取RankTable单例实例。
     * @return RankTable单例引用。
     */
    static RankTable& Instance();

    RankTable(const RankTable&) = delete;
    RankTable& operator=(const RankTable&) = delete;

    /**
     * @brief 加载rank table数据。
     * @param clusterInfo Rank table的JSON内容（以'{'开头）或文件路径。
     * @return 成功返回true，失败返回false。
     * @note 已加载后再次调用为no-op，返回true。多次调用是线程安全的。
     */
    bool Load(const char* clusterInfo);

    /**
     * @brief 确保rank table已经加载。
     * @return 已加载或从RANK_TABLE_FILE加载成功返回true，否则返回false。
     * @note 若尚未加载，则读取RANK_TABLE_FILE环境变量指定的文件。
     */
    bool EnsureLoaded();

    /**
     * @brief 查询rank table是否已加载。
     * @return 已加载返回true，否则返回false。
     */
    bool IsLoaded() const;

    /**
     * @brief 获取指定rank包含的网络层编号。
     * @param rankId rank的ID。
     * @param netLayers 输出参数，成功时保存排序并去重后的网络层编号。
     * @return RankTable拓扑信息查询结果，可区分加载失败、rank不存在和数据异常。
     * @note 返回的是数据副本，调用者不接触RankTable内部容器。
     */
    RankTableQueryStatus GetNetLayers(uint32_t rankId, std::vector<uint32_t>& netLayers);

    /**
     * @brief 获取指定rank在指定网络层所属网络实例中的所有rank。
     * @param rankId 当前rank的ID。
     * @param netLayer 网络层编号。
     * @param ranks 输出参数，成功时保存排序并去重后的rank编号。
     * @return RankTable拓扑信息查询结果。
     * @note 返回的是数据副本，调用者不接触RankTable内部容器。
     */
    RankTableQueryStatus GetRanksByLayer(uint32_t rankId, uint32_t netLayer, std::vector<uint32_t>& ranks);

    /**
     * @brief 获取指定rank在指定网络层所属网络实例中的rank数量。
     * @param rankId 当前rank的ID。
     * @param netLayer 网络层编号。
     * @param rankNum 输出参数，成功时保存当前网络实例中的rank数量。
     * @return RankTable拓扑信息查询结果。
     */
    RankTableQueryStatus GetRankSizeByLayer(uint32_t rankId, uint32_t netLayer, uint32_t& rankNum);

    /**
     * @brief 获取指定网络层中所有网络实例的rank数量列表。
     * @param rankId 当前rank的ID，用于确认当前通信域包含指定网络层。
     * @param netLayer 网络层编号。
     * @param instSizeList 输出参数，成功时按网络实例ID排序保存各实例的rank数量。
     * @return RankTable拓扑信息查询结果。
     * @note 返回的是数据副本，调用者不接触RankTable内部容器。
     */
    RankTableQueryStatus
    GetInstSizeListByLayer(uint32_t rankId, uint32_t netLayer, std::vector<uint32_t>& instSizeList);

    /**
     * @brief 获取指定rank在指定网络层中的拓扑类型。
     * @param rankId 当前rank的ID。
     * @param netLayer 网络层编号。
     * @param topoType 输出参数，成功时保存该网络层的拓扑类型。
     * @return RankTable拓扑信息查询结果。
     * @note TOPO_FILE_DESC表示用户自定义拓扑，对外对应CUSTOM类型。
     */
    RankTableQueryStatus GetTopoTypeByLayer(uint32_t rankId, uint32_t netLayer, RankTableTopoType& topoType);

    /**
     * @brief 获取指定rank在指定网络层中的拓扑实例ID列表。
     * @param rankId 当前rank的ID。
     * @param netLayer 网络层编号。
     * @param topoInstanceIds 输出参数，成功时保存排序并去重后的拓扑实例ID。
     * @return RankTable拓扑信息查询结果。
     * @note 该查询只支持rank table中net_type为TOPO_FILE_DESC的网络层，
     *       拓扑实例ID从配套的topo.json中读取。
     */
    RankTableQueryStatus
    GetTopoInstsByLayer(uint32_t rankId, uint32_t netLayer, std::vector<uint32_t>& topoInstanceIds);

    /**
     * @brief 获取指定网络层和拓扑实例的拓扑类型。
     * @param rankId 当前rank的ID。
     * @param netLayer 网络层编号。
     * @param topoInstanceId 拓扑实例ID。
     * @param topoType 输出参数，成功时保存拓扑实例类型。
     * @return RankTable拓扑信息查询结果。
     * @note 该查询只支持rank table中net_type为TOPO_FILE_DESC的网络层，
     *       实例ID和实例类型从配套的topo.json中读取。
     */
    RankTableQueryStatus
    GetTopoType(uint32_t rankId, uint32_t netLayer, uint32_t topoInstanceId, RankTableTopoType& topoType);

    /**
     * @brief 获取当前rank所在的指定拓扑实例包含的rank列表。
     * @param rankId 当前rank的ID。
     * @param netLayer 网络层编号。
     * @param topoInstanceId 拓扑实例ID。
     * @param ranks 输出参数，保存排序并去重后的rank编号。
     * @return RankTable拓扑信息查询结果。
     */
    RankTableQueryStatus
    GetRanksByTopoInst(uint32_t rankId, uint32_t netLayer, uint32_t topoInstanceId, std::vector<uint32_t>& ranks);

    /**
     * @brief 获取当前rank在指定拓扑实例上的端点数量。
     * @param rankId 当前rank的ID。
     * @param netLayer 网络层编号。
     * @param topoInstanceId 拓扑实例ID。
     * @param endpointNum 输出参数，保存匹配接口所支持的协议数量之和。
     * @return RankTable拓扑信息查询结果。
     * @note 拓扑实例没有匹配端点时返回SUCCESS，并将endpointNum设为0。
     */
    RankTableQueryStatus
    GetEndpointNum(uint32_t rankId, uint32_t netLayer, uint32_t topoInstanceId, uint32_t& endpointNum);

    /**
     * @brief 获取当前rank在指定拓扑实例上的端点描述数据。
     * @param rankId 当前rank的ID。
     * @param netLayer 网络层编号。
     * @param topoInstanceId 拓扑实例ID。
     * @param endpoints 输出参数，每项对应一个接口协议组合。
     * @return RankTable拓扑信息查询结果。
     */
    RankTableQueryStatus GetEndpointList(
        uint32_t rankId, uint32_t netLayer, uint32_t topoInstanceId, std::vector<RankEndpointInfo>& endpoints);

    /**
     * @brief 根据地址和协议查找指定rank的端点信息。
     * @param rankId 端点所属rank的ID。
     * @param addressType 地址类型。
     * @param address 地址文本。
     * @param protocol 通信协议名称。
     * @param endpoint 输出参数，保存匹配的端点信息。
     * @return RankTable拓扑信息查询结果。
     */
    RankTableQueryStatus FindEndpoint(
        uint32_t rankId, const std::string& addressType, const std::string& address, const std::string& protocol,
        RankEndpointInfo& endpoint);

    /**
     * @brief 查询两个rank在指定网络层中的通信连接。
     * @param rankId 当前通信域的本rank，用于检查网络层是否合法。
     * @param netLayer 网络层编号。
     * @param sourceRank 源rank编号。
     * @param destinationRank 目的rank编号。
     * @param links 输出参数，保存结构化链路列表。
     * @return RankTable拓扑信息查询结果。
     */
    RankTableQueryStatus GetLinks(
        uint32_t rankId, uint32_t netLayer, uint32_t sourceRank, uint32_t destinationRank,
        std::vector<RankLinkInfo>& links);

    /**
     * @brief 查询网络层拓扑类型，并直接转换成HComm公开类型。
     */
    RankTableQueryStatus GetCommTopoTypeByLayer(uint32_t rankId, uint32_t netLayer, CommTopo& topoType);

    /**
     * @brief 查询拓扑实例类型，并直接转换成HComm公开类型。
     */
    RankTableQueryStatus
    GetCommTopoType(uint32_t rankId, uint32_t netLayer, uint32_t topoInstanceId, CommTopo& topoType);

    /**
     * @brief 查询结构化链路，并直接转换成HComm的CommLink列表。
     */
    RankTableQueryStatus GetCommLinks(
        uint32_t rankId, uint32_t netLayer, uint32_t sourceRank, uint32_t destinationRank,
        std::vector<CommLink>& links);

    /**
     * @brief 查询端点，并直接转换成HComm的EndpointDesc列表。
     */
    RankTableQueryStatus GetCommEndpointDescList(
        uint32_t rankId, uint32_t netLayer, uint32_t topoInstanceId, std::vector<EndpointDesc>& endpointDescList);

    /**
     * @brief 根据HComm端点描述查询并返回指定端点属性。
     */
    RankTableQueryStatus GetCommEndpointInfo(
        uint32_t rankId, const EndpointDesc& endpointDesc, EndpointAttr endpointAttr, uint32_t infoLen, void* info);

    /**
     * @brief 获取rank table中的rank总数。
     * @return rank的总数。
     */
    uint32_t GetRankSize() const;

    /**
     * @brief 根据rank获取对应的device_id。
     * @param rank rank的ID。
     * @return 对应的device_id，失败返回-1。
     */
    int GetDeviceId(uint32_t rank) const;

    /**
     * @brief 根据device_id获取对应的rank_id。
     * @param deviceId 设备ID。
     * @return 对应的rank_id，未找到返回-1。
     */
    int GetRankIdByDeviceId(uint32_t deviceId) const;

    /**
     * @brief 根据rank获取完整的RankInfo信息。
     * @param rank rank的ID。
     * @param info 输出参数，成功时填充RankInfo结构体。
     * @return RankTable拓扑信息查询结果。
     */
    RankTableQueryStatus GetRankInfo(uint32_t rank, RankInfo& info) const;

    /**
     * @brief 重置内部状态，清除已加载的数据。
     * @note 主要用于单元测试场景。
     */
    void Reset();

private:
    RankTable();
    ~RankTable() = default;

    /**
     * @brief 从JSON字符串解析rank table。
     * @param jsonStr JSON格式的字符串。
     * @return 成功返回true，失败返回false。
     */
    bool ParseFromJsonString(const std::string& jsonStr);

    /**
     * @brief 在Load阶段解析配套topo.json，并将边信息合并进m_rankList。
     */
    bool LoadTopologyIntoRankList();

    static bool HexCharToValue(char character, uint8_t& value);
    static HcclResult SetCommAddress(const RankEndpointInfo& endpoint, CommAddr& commAddr);
    static CommProtocol GetCommProtocol(const std::string& protocol);
    static HcclResult SetEndpointDesc(const RankEndpointInfo& endpoint, EndpointDesc& endpointDesc);
    static std::string GetProtocolName(CommProtocol protocol);
    static HcclResult GetCommAddressText(const CommAddr& commAddr, std::string& addressType, std::string& address);
    static RankTableQueryStatus ConvertTopoType(RankTableTopoType internalType, bool allowCustom, CommTopo& topoType);

    std::mutex m_mutex;               /**< 仅保护Load阶段的初始化 */
    bool m_loaded = false;            /**< 是否已成功加载 */
    bool m_topologyLoaded = false;    /**< 配套拓扑文件是否已成功加载 */
    uint32_t m_rankSize = 0;          /**< rank的总数 */
    std::vector<RankInfo> m_rankList; /**< rank table和topo.json的唯一数据容器 */
    std::string m_rankTablePath;      /**< rank table文件路径 */
    /** topo.json 声明的拓扑实例类型：(netLayer, topoInstanceId) -> 拓扑类型。 */
    std::map<std::pair<uint32_t, uint32_t>, RankTableTopoType> m_topoInstanceTypes;
};

} // namespace sim

/**
 * @brief 将 ctxTag 字符串哈希为 uint64_t，nullptr 返回 0。
 */
inline uint64_t HashCtxTag(const char* tag)
{
    if (tag == nullptr) {
        return 0;
    }
    return static_cast<uint64_t>(std::hash<std::string>{}(std::string(tag)));
}

/**
 * @brief 通信引擎上下文全局注册表（单例）。
 *
 * 以逻辑身份 (commId, ctxTagHash, engine) 为 key、sim::runtime::HcclEngineCtx 为 value
 * 维护全局 map，替代原有的 DB 表存储。负责 aclrtMalloc/aclrtFree 以及 map 的增删查。
 *
 * 为什么不用设备地址做 key：单进程多 rank 场景下，各 device 子进程的地址布局相同，
 * 相同大小/顺序的 aclrtMalloc 会返回数值相同的设备地址；若以其为进程级 map 的 key，
 * 不同 rank 的上下文会互相覆盖（本仓 EngineCtxRegistry 与外部 HcclTeamMgr 同类问题）。
 * 而 (commId, ctxTagHash, engine) 已是全部查询入口使用的逻辑身份，且 commId 为
 * Communicator 主键（HcclComm 句柄即其数值），进程内唯一，无需再叠加 device 维度。
 *
 * 线程安全，所有方法内部加锁。
 */
class EngineCtxRegistry {
public:
    static EngineCtxRegistry& Instance();

    HcclResult Create(uint64_t commId, const char* ctxTag, CommEngine engine, uint64_t size, void** ctx);
    bool Get(uint64_t commId, uint64_t ctxTag, uint64_t engineVal, void** ctx, uint64_t* size);
    HcclResult Copy(
        uint64_t commId, uint64_t ctxTag, uint64_t engineVal, const void* srcCtx, uint64_t size, uint64_t dstCtxOffset);
    uint32_t Destroy(uint64_t commId, uint64_t ctxTag, uint64_t engineVal);
    void DestroyByCommId(uint64_t commId);
    void ResetAll();

private:
    /// 逻辑身份：(commId, ctxTagHash, engine)，三者组合进程内唯一。
    using EngineCtxKey = std::tuple<uint64_t, uint64_t, uint64_t>;

    /**
     * @brief 释放一条上下文占用的内存。
     * @param addr 上下文地址（对 AICPU/AIV 为 aclrtMalloc 结果）。
     * @param engineVal CommEngine 枚举数值，决定用 aclrtFree 还是 free。
     */
    static void ReleaseCtxAddr(uint64_t addr, uint64_t engineVal);

    std::mutex m_mutex;
    std::map<EngineCtxKey, sim::runtime::HcclEngineCtx> m_map;
};

void EngineCtxDestroyByCommId(uint64_t commId);

#endif // LEVEL1_PROXY_COMMON_H
