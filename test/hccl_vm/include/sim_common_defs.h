/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef HCCL_COMMON_DEFS_H
#define HCCL_COMMON_DEFS_H

#include <array>
#include <cstdint>
#include <cstring>
#include <map>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#include "sim_task_identity.h"
#include "sim_profiling_defs.h"

#define RT_CCU_SQE_ARGS_LEN (13U)

namespace HcclSim {
enum class HcommMemoryType : uint8_t {
    UNKNOWN = 0U,
    DEVICE = 1U,
};
constexpr uint64_t DEFAULT_KPOOL_SIZE = 4ULL * 1024 * 1024 * 1024; // 4G

constexpr uint32_t MOVE_TOW_BYTES = 16;
constexpr uint32_t MOVE_THREE_BYTES = 24;
constexpr uint32_t SOCKET_VNIC_IP_INFOS_INTERFACE = 55;
constexpr uint32_t GET_NOTIFY_BA = 14;
constexpr uint32_t MOVE_20_BITS = 20;
constexpr uint32_t MOVE_16_BITS = 16;

constexpr int DIE_NUM = 2;
constexpr uint32_t BYTE_NUM_4K = 4096;

constexpr uint32_t SIM_FILE_NAME_MAX_LEN = 256;

constexpr uint32_t CCU_INSTRUCTION_NUM = 32 * 1024;
constexpr uint32_t CCU_INSTRUCTION_SIZE = 32;
constexpr uint32_t AI_CORE_NUM = 16;  // 模拟昇腾 AI CORE 数量
constexpr uint32_t AIV_CORE_NUM = 64; // 模拟昇腾 VECTOR CORE 数量

constexpr uint16_t CCU_RESOURCE_GSA_MAX = 3072;
constexpr uint16_t CCU_RESOURCE_XN_MAX = 3072;
constexpr uint16_t CCU_RESOURCE_CKE_MAX = 1024;
constexpr uint16_t CCU_RESOURCE_LOOP_ENGINE_MAX = 200;
constexpr uint16_t CCU_RESOURCE_MEM_SLICE_4K = 4096;

constexpr uint16_t CCU_RESOURCE_MS_NUM = 1536;
constexpr uint32_t CCU_RESOURCE_MS_SIZE = CCU_RESOURCE_MS_NUM * BYTE_NUM_4K;

constexpr uint32_t URMA_EID_LEN = 16;
using SimEid = std::array<uint8_t, URMA_EID_LEN>;

constexpr uint8_t DEVICE_WAIT = 0;
constexpr uint8_t DEVICE_RUN = 1;

inline uint32_t g_aivCoreNum = AIV_CORE_NUM;

typedef struct {
    uint8_t dieId;
    uint8_t missionId;
    uint16_t timeout;
    uint32_t instStartId;
    uint32_t instCnt;
    uint32_t key;
    uint32_t argSize;
    uint64_t args[RT_CCU_SQE_ARGS_LEN];
} CcuTaskParam;

enum ProtocolType {
    SIM_PROTOCOL_RESERVED = -1,
    SIM_PROTOCOL_HCCS = 0,
    SIM_PROTOCOL_ROCE = 1,
    SIM_PROTOCOL_PCIE = 2,
    SIM_PROTOCOL_SIO = 3,
    SIM_PROTOCOL_UBC_CTP = 4,
    SIM_PROTOCOL_UBC_TP = 5,
    SIM_PROTOCOL_UB_MEM = 6
};

enum HcclVmResult {
    // 0 ~ 4095: HCCL业务错误码
    HCCL_SIM_SUCCESS = 0,              /**< success */
    HCCL_SIM_E_PARA = 1,               /**< parameter error */
    HCCL_SIM_E_PTR = 2,                /**< empty pointer */
    HCCL_SIM_E_MEMORY = 3,             /**< memory error */
    HCCL_SIM_E_INTERNAL = 4,           /**< internal error */
    HCCL_SIM_E_NOT_SUPPORT = 5,        /**< not support feature */
    HCCL_SIM_E_NOT_FOUND = 6,          /**< not found specific resource */
    HCCL_SIM_E_UNAVAIL = 7,            /**< resource unavailable */
    HCCL_SIM_E_SYSCALL = 8,            /**< call system interface error */
    HCCL_SIM_E_TIMEOUT = 9,            /**< timeout */
    HCCL_SIM_E_OPEN_FILE_FAILURE = 10, /**< open file fail */
    HCCL_SIM_E_TCP_CONNECT = 11,       /**< tcp connect fail */
    HCCL_SIM_E_ROCE_CONNECT = 12,      /**< roce connect fail */
    HCCL_SIM_E_TCP_TRANSFER = 13,      /**< tcp transfer fail */
    HCCL_SIM_E_ROCE_TRANSFER = 14,     /**< roce transfer fail */
    HCCL_SIM_E_RUNTIME = 15,           /**< call runtime api fail */
    HCCL_SIM_E_DRV = 16,               /**< call driver api fail */
    HCCL_SIM_E_PROFILING = 17,         /**< call profiling api fail */
    HCCL_SIM_E_CCE = 18,               /**< call cce api fail */
    HCCL_SIM_E_NETWORK = 19,           /**< call network api fail */
    HCCL_SIM_E_AGAIN = 20,             /**< try again */
    HCCL_SIM_E_REMOTE = 21,            /**< error cqe */
    HCCL_SIM_E_SUSPENDING = 22,        /**< error communicator suspending */
    HCCL_SIM_E_OPRETRY_FAIL = 23,      /**< retry constraint */
    HCCL_SIM_E_IN_STATUS = 1041,       /**< The error information is in the status. */
    HCCL_SIM_E_RESERVED,               /**< reserved */
    HCCL_SIM_E_SKIP,                   /**< skip */

    // 4096 ~ 8191: HCCL_SIM错误码
    // 4096 ~ 5119: HCCL_SIM Host错误码
    HCCL_SIM_HOST_ERROR_CMD = 4096,
    HCCL_SIM_HOST_SUCCESS_CMD = 4097,
    HCCL_SIM_HOST_ERROR_PARSE_CMD = 4098,
    HCCL_SIM_HOST_ERROR_RESOURCE = 4099,
    HCCL_SIM_HOST_EXIT = 4100,
    HCCL_SIM_HOST_ERROR_EXE = 4101,
    HCCL_SIM_HOST_RESERVED = 5119,

    // 5120 ~ 6143: HCCL_SIM Porxy错误码
    HCCL_SIM_PROXY_ERROR_CMD = 5120,
    HCCL_SIM_PROXY_ERROR_STAT,
    HCCL_SIM_PROXY_RESERVED = 6143,

    // 6144 ~ 7167: HCCL_SIM SHM错误码
    HCCL_SIM_SHM_ERROR_CMD = 6144,
    HCCL_SIM_SHM_TASK_COLLECTION_ERROR,
    HCCL_SIM_SHM_NOT_INIT,
    HCCL_SIM_SHM_BUFFER_OUT_OF_MEMORY,
    HCCL_SIM_SHM_PROXY_OUT_OF_RANGE,
    HCCL_SIM_SHM_OBJ_NOT_FOUND,
    HCCL_SIM_SHM_FAIL,

    // 8192 ~ 9215: HCCL_SIM VIRTUAL_RUNTIME错误码
    HCCL_SIM_VRT_ERROR_CMD = 8192,
    HCCL_SIM_VRT_HOLD_CMD = 8193,
    HCCL_SIM_VRT_CONTINUE_CMD = 8194,
    HCCL_SIM_VRT_RESERVED = 9215
};

enum HcclVmMode { CHECKER = 0, RUNNER = 1 };

enum CcuVersion { CCU_V1 = 0, CCU_V2 = 1 };

} // namespace HcclSim

// AIV communication information buffer layout shared by the proxy, runner and checker.
namespace AivCommInfoLayout {
constexpr uint64_t SIZE_BYTES = 65ULL * 1024ULL * 1024ULL;
constexpr uint64_t GM_IN_TABLE_OFFSET = 0;
constexpr uint64_t GM_OUT_TABLE_OFFSET = 16ULL * 1024ULL;
constexpr uint64_t TAG_OFFSET = 512ULL * 1024ULL;
constexpr uint64_t FLAG1_OFFSET = 1ULL * 1024ULL * 1024ULL;
constexpr uint64_t FLAG2_OFFSET = 5ULL * 1024ULL * 1024ULL;
constexpr uint64_t BASE_FLAG_OFFSET = 9ULL * 1024ULL * 1024ULL;
constexpr uint64_t EMPTY_CLEAR_OFFSET = 10ULL * 1024ULL * 1024ULL;
constexpr uint64_t PING_OFFSET = 18ULL * 1024ULL * 1024ULL;
constexpr uint64_t PONG_OFFSET = 34ULL * 1024ULL * 1024ULL;
constexpr uint64_t SYNC_CELL_BYTES = 128ULL;

// ---- AIV 直驱 URMA（Hcomm 层打桩）新增的三段布局 ----
// 与 hccl 侧 aiv_defines.h / hccl_aiv_utils.h 以及设备侧 AivUrmaCommBase 一致。
constexpr uint64_t URMA_CHANNEL_INFO_OFFSET = 32ULL * 1024ULL;         // AivUrmaChannelInfo
constexpr uint64_t URMA_SUBCOMM_RANKS_START_OFFSET = 256ULL * 1024ULL; // 分级 rank 表起点
constexpr uint64_t URMA_SUBCOMM_RANKS_PER_LEVEL_BYTES = 16ULL * 1024ULL;
constexpr uint64_t URMA_SUBCOMM_RANKS_AREA_END = 512ULL * 1024ULL;
constexpr uint64_t URMA_OUTPUT_ADDR_SLOT_OFFSET = 50ULL * 1024ULL * 1024ULL; // output 地址槽

constexpr uint32_t URMA_MAX_RANK_SIZE = 1024;
constexpr uint32_t URMA_MAX_CHANNELS_PER_RANK = 8;
constexpr uint64_t URMA_NOTIFY_BYTES = 8ULL;
} // namespace AivCommInfoLayout

// 通信域拓扑元数据(mock-comm配置/ranktable反解析结果), 4层结构:
//   TopoMeta     : superPodId → SuperPodMeta
//   SuperPodMeta : serverId(POD id) → ServerMeta
//   ServerMeta   : boardId → NodeMeta        (server形态: 只有一个boardId==0的条目)
//   NodeMeta     : 该叶子节点内参与通信域的设备物理id列表(board内物理id, 如0~7)
// 叶子节点(host节点) = server形态的server / POD形态的board, 与DB中一行Server记录一一对应
using PhyDeviceId = uint32_t;
using NodeMeta = std::vector<PhyDeviceId>;
using BoardMeta = std::map<uint32_t, NodeMeta>;
using ServerMeta = BoardMeta;
using SuperPodMeta = std::map<uint32_t, ServerMeta>;
using TopoMeta = std::map<uint32_t, SuperPodMeta>;

// 有序叶子节点列表: (podId, serverId, boardId) 三元组, 按 rankId 分配顺序排列。
// 缺省语义 = TopoMeta 的 map 迭代序(podId, serverId, boardId 升序, 与现状一致);
// hostfile 模式下由 ParseHostfile 产出、按 hostfile 行序排列(POD 行按 board 升序展开),
// 消费方(CreateRankTableFile / BuildCommConfigFromTopoMeta)按此顺序分配连续 rank 块。
// 见 docs/rank_mapping_extension_design.md §4.4。
using LeafOrder = std::vector<std::tuple<uint32_t, uint32_t, uint32_t>>;

// hlt 模式的显式 rank 生成计划条目(设计文档 §5.4): 每个 MPI rank 一条。
// rankId/phyDevId 来自全局 hltRankInfo 文件(ran_ids[i]/dev_ids[i]), 叶子(L(i))来自
// 块划分(hostfile 行序或 map 序)。logicDevId 由 phyDevId 在叶子 nodeMeta 中反查下标得到
// (文件首列为叶子内物理id而非逻辑id)。CreateRankTableFile 据此逐条生成 rank 条目并按 rankId 升序输出。
struct RankPlanEntry {
    uint32_t rankId{0};     // hcclRankid(文件 ran_ids[i])
    uint32_t podId{0};      // 叶子所属 superpod
    uint32_t serverId{0};   // 叶子所属 server(POD形态为POD序号)
    uint32_t boardId{0};    // 叶子所属 board(server形态恒0)
    uint32_t logicDevId{0}; // 叶子内 logicId(nodeMeta 下标, 由 phyDevId 反查得到)
    uint32_t phyDevId{0};   // 文件 dev_ids[i], 即叶子内物理id(device physic id)
};
using RankPlan = std::vector<RankPlanEntry>; // 按 MPI rank 下标(行序)

static inline uint32_t ShmGetPhyDeviceTotalCount(const TopoMeta& topo_meta)
{
    uint32_t total_count = 0;

    // 第一层：遍历所有 SuperPod（超级节点）
    for (const auto& [pod_id, super_pod] : topo_meta) {
        // 第二层：遍历每个 SuperPod 中的所有 Server（服务器/POD）
        for (const auto& [server_id, server] : super_pod) {
            // 第三层：遍历每个 Server 中的所有 Board（server形态只有board0）
            for (const auto& [board_id, node] : server) {
                // 第四层：累加每个叶子节点中的 PhyDeviceId 数量
                total_count += static_cast<uint32_t>(node.size());
            }
        }
    }
    return total_count;
}

enum class HccLTaskMetaType : char {
    NOTIFY_WAIT,
    NOTIFY_RECORD,
    REDUCE,
    MEM_CPY,
    CCU_GRAPH,
    AIV_GRAPH,
    SYNC_STREAM,
    MODEL_EXEC,
    WRITE_WITH_NOTIFY,
    EVENT_RECORD,
    EVENT_WAIT,
    INVALID
};

typedef enum {
    TASK_SRC_DEFAULT = 0,
    TASK_SRC_DPU = 1,
} HcclTaskSrc;

typedef enum {
    SUCCESS = 0,
    FAILURE = 1,
    PENDING = 2,
} HccLTaskStatus;

union HcclTaskCid {
    struct {
        uint64_t commId : 16;
        uint64_t rankId : 16;
        uint64_t index : 32;
    } field;
    uint64_t value;
};

#pragma pack(push, 1)

typedef struct {
    uint64_t count;
    uint16_t dataType;
    uint32_t reduceOpType;
} OpInfoV1;

typedef struct {
    uint64_t sendCount;
    uint16_t sendDataType;
    uint64_t recvCount;
    uint16_t recvDataType;
    uint16_t extInfo;
} OpInfoV2;

typedef struct {
    uint16_t opType;
    uint16_t dataType;
    uint16_t reduceType;
    union {
        OpInfoV1 opV1;
        OpInfoV2 opV2;
    };
} OpDetails;

typedef struct {
    uint32_t srcDeviceId;
    uint64_t srcOffset;
    uint32_t dstDeviceId;
    uint64_t dstOffset;
    uint64_t len;
    uint8_t protocol;
    uint8_t operation;
    uint8_t srcMemType;
    uint8_t dstMemType;
    uint64_t validationTransferId;
    uint64_t requestedSrcOffset;
    uint64_t requestedDstOffset;
    uint64_t requestedLength;

    std::string Describe() const
    {
        std::ostringstream oss;
        oss << "srcDeviceId=" << srcDeviceId << " srcOffset=" << srcOffset << " dstDeviceId=" << dstDeviceId
            << " dstOffset=" << dstOffset << " len=" << len << " protocol=" << static_cast<uint32_t>(protocol)
            << " operation=" << static_cast<uint32_t>(operation) << " srcMemType=" << static_cast<uint32_t>(srcMemType)
            << " dstMemType=" << static_cast<uint32_t>(dstMemType);
        return oss.str();
    }
} TransMemTask;

typedef struct {
    uint64_t syncIdx;

    std::string Describe() const
    {
        std::ostringstream oss;
        oss << "syncIdx=" << syncIdx;
        return oss.str();
    }
} SyncStreamTask;

// ACLGraph 和显式 GE 共用启动任务对，模型结束由 Notify Record/Wait 表达。
typedef struct {
    enum : uint8_t { START = 0, START_SUB = 1 };
    uint32_t execSeq; // 同一进程内区分不同轮次
    uint8_t role;
    uint64_t modelId;
    uint64_t peerStreamId; // START 填 EndGraph 所在流，START_SUB 填触发流

    std::string Describe() const
    {
        std::ostringstream oss;
        oss << "execSeq=" << execSeq << " role=" << static_cast<uint32_t>(role) << " modelId=" << modelId
            << " peerStreamId=" << peerStreamId;
        return oss.str();
    }
} ModelExecTask;

typedef struct {
    uint32_t srcDeviceId;
    uint64_t srcOffset;
    uint32_t dstDeviceId;
    uint64_t dstOffset;
    uint64_t dataCount;
    uint8_t dataType; // HcclDataType from hccl_types.h
    uint8_t reduceOp; // HcclReduceOp from hccl_types.h
    uint8_t protocol;
    uint8_t resv;

    std::string Describe() const
    {
        std::ostringstream oss;
        oss << "srcDeviceId=" << srcDeviceId << " srcOffset=" << srcOffset << " dstDeviceId=" << dstDeviceId
            << " dstOffset=" << dstOffset << " dataCount=" << dataCount
            << " dataType=" << static_cast<uint32_t>(dataType) << " reduceOp=" << static_cast<uint32_t>(reduceOp);
        return oss.str();
    }
} ReduceTask;

typedef struct {
    uint32_t srcDeviceId;
    uint64_t notifyId;
    uint32_t dstDeviceId;
    uint8_t notifyCount;
    uint8_t protocol;

    std::string Describe() const
    {
        std::ostringstream oss;
        oss << "srcDeviceId=" << srcDeviceId << " dstDeviceId=" << dstDeviceId << " notifyId=" << notifyId;
        return oss.str();
    }
} NotifyTask;

typedef struct {
    uint32_t srcDeviceId;
    uint64_t srcOffset;
    uint32_t dstDeviceId;
    uint64_t dstOffset;
    uint64_t len; // MEM_CPY/REDUCE: 传输长度
    uint64_t notifyId;
    uint8_t isReduce; // 0: 写部分为MEM_CPY; 1: 写部分为REDUCE
    uint8_t dataType; // REDUCE 载荷: HcclDataType
    uint8_t reduceOp; // REDUCE 载荷: HcclReduceOp
    uint8_t protocol;
    uint8_t notifyCount;

    std::string Describe() const
    {
        std::ostringstream oss;
        oss << "srcDeviceId=" << srcDeviceId << " srcOffset=" << srcOffset << " dstDeviceId=" << dstDeviceId
            << " dstOffset=" << dstOffset << " len=" << len << " notifyId=" << notifyId
            << " isReduce=" << static_cast<uint32_t>(isReduce);
        return oss.str();
    }
} WriteWithNotifyTask;

typedef struct {
    uint8_t dieId;
    uint8_t missionId;
    uint16_t timeout;
    uint16_t instStartId;
    uint16_t instCnt;
    uint32_t key;
    uint32_t argSize;
    uint64_t args[RT_CCU_SQE_ARGS_LEN];

    std::string Describe() const
    {
        std::ostringstream oss;
        oss << "dieId=" << static_cast<uint32_t>(dieId) << " missionId=" << static_cast<uint32_t>(missionId)
            << " timeout=" << timeout << " instStart=" << instStartId << " instCnt=" << instCnt << " key=" << key
            << " argSize=" << argSize;
        return oss.str();
    }
} CcuTask;

typedef struct {
    uint64_t launchIdx;

    std::string Describe() const
    {
        std::ostringstream oss;
        oss << "launchIdx=" << launchIdx;
        return oss.str();
    }
} AivTask;

// 同设备按 (eventId, recordSeq) 关联 Record 与 Wait。
// 同一 Event 可重复 Record，recordSeq 标识代次；每代最多由一个 Wait 消费，完成代次仍可查询。
typedef struct {
    uint64_t eventId;
    uint64_t recordSeq;

    std::string Describe() const
    {
        std::ostringstream oss;
        oss << "eventId=" << eventId << " recordSeq=" << recordSeq;
        return oss.str();
    }
} EventTask;

typedef struct HcclTaskMetaData {
    HccLTaskMetaType taskType;
    HcclTaskProfInfo profInfo; // 整体3字节, checker/runner不使用
    uint64_t commId;
    uint32_t rankId;
    uint64_t deviceId;
    uint64_t streamId;
    uint32_t jettyId;
    uint8_t sqeGroupId; // 多wqe分组标记，环形递增1~255(0=未打标)
    uint8_t taskSrc;
    uint8_t rmEid[16];
    uint8_t lcEid[16];
    uint8_t captureLevel;
    uint8_t validationPhase;
    uint8_t captureKind; // 0=runtime internal, 1=HiXL payload, 2=completion control
    union {
        TransMemTask transMem;
        ReduceTask reduce;
        NotifyTask notify;
        CcuTask ccu;
        AivTask aiv;
        SyncStreamTask syncStreamTask;
        ModelExecTask modelExec;
        WriteWithNotifyTask writeWithNotify;
        EventTask event;
    } taskData;

    HcclTaskMetaData()
    {
        taskType = HccLTaskMetaType::INVALID;
        profInfo = HcclTaskProfInfo();
        commId = 0;
        rankId = UINT32_MAX;
        deviceId = UINT64_MAX;
        streamId = UINT64_MAX;
        jettyId = UINT32_MAX;
        sqeGroupId = 0;
        taskSrc = TASK_SRC_DEFAULT;
        memset(rmEid, 0, sizeof(rmEid));
        memset(lcEid, 0, sizeof(lcEid));
        captureLevel = 0U;
        validationPhase = 0U;
        captureKind = 0U;
        memset(&taskData, 0, sizeof(taskData));
    }

    std::string TaskTypeName() const
    {
        static const std::map<HccLTaskMetaType, std::string> TASK_NAMES{
            {HccLTaskMetaType::NOTIFY_WAIT, "NOTIFY_WAIT"},
            {HccLTaskMetaType::NOTIFY_RECORD, "NOTIFY_RECORD"},
            {HccLTaskMetaType::REDUCE, "REDUCE"},
            {HccLTaskMetaType::MEM_CPY, "MEM_CPY"},
            {HccLTaskMetaType::CCU_GRAPH, "CCU_GRAPH"},
            {HccLTaskMetaType::AIV_GRAPH, "AIV_GRAPH"},
            {HccLTaskMetaType::SYNC_STREAM, "SYNC_STREAM"},
            {HccLTaskMetaType::MODEL_EXEC, "MODEL_EXEC"},
            {HccLTaskMetaType::WRITE_WITH_NOTIFY, "WRITE_WITH_NOTIFY"},
            {HccLTaskMetaType::EVENT_RECORD, "EVENT_RECORD"},
            {HccLTaskMetaType::EVENT_WAIT, "EVENT_WAIT"},
        };
        auto it = TASK_NAMES.find(taskType);
        return it != TASK_NAMES.end() ? it->second : "INVALID";
    }

    std::string Describe() const
    {
        std::ostringstream oss;
        oss << "taskType=" << TaskTypeName() << " " << profInfo.Describe() << " commId=" << commId
            << " rankId=" << rankId << " deviceId=" << deviceId << " streamId=" << streamId << " jettyId=" << jettyId;
        switch (taskType) {
            case HccLTaskMetaType::NOTIFY_WAIT:
            case HccLTaskMetaType::NOTIFY_RECORD:
                oss << " taskData={" << taskData.notify.Describe() << "}";
                break;
            case HccLTaskMetaType::REDUCE:
                oss << " taskData={" << taskData.reduce.Describe() << "}";
                break;
            case HccLTaskMetaType::MEM_CPY:
                oss << " taskData={" << taskData.transMem.Describe() << "}";
                break;
            case HccLTaskMetaType::CCU_GRAPH:
                oss << " taskData={" << taskData.ccu.Describe() << "}";
                break;
            case HccLTaskMetaType::AIV_GRAPH:
                oss << " taskData={" << taskData.aiv.Describe() << "}";
                break;
            case HccLTaskMetaType::SYNC_STREAM:
                oss << " taskData={" << taskData.syncStreamTask.Describe() << "}";
                break;
            case HccLTaskMetaType::MODEL_EXEC:
                oss << " taskData={" << taskData.modelExec.Describe() << "}";
            case HccLTaskMetaType::WRITE_WITH_NOTIFY:
                oss << " taskData={" << taskData.writeWithNotify.Describe() << "}";
                break;
            case HccLTaskMetaType::EVENT_RECORD:
            case HccLTaskMetaType::EVENT_WAIT:
                oss << " taskData={" << taskData.event.Describe() << "}";
                break;
            default:
                break;
        }
        return oss.str();
    }
} HcclTaskMetaData;

typedef struct {
    uint64_t taskCid;
    uint16_t dispatchId;
} HcclTaskReq;

typedef struct {
    uint64_t taskCid;
    uint16_t status;
} HcclTaskRsp;

#pragma pack(pop)

// WRITE_WITH_NOTIFY 复合任务展开: 拆为 [写子任务(MEM_CPY/REDUCE), NOTIFY_RECORD] 两个子任务,
inline void SplitWriteWithNotify(const HcclTaskMetaData& task, HcclTaskMetaData& outWrite, HcclTaskMetaData& outNotify)
{
    const WriteWithNotifyTask& wn = task.taskData.writeWithNotify;
    outWrite = task;
    outNotify = task;
    if (wn.isReduce == 1) {
        outWrite.taskType = HccLTaskMetaType::REDUCE;
        outWrite.taskData.reduce.srcDeviceId = wn.srcDeviceId;
        outWrite.taskData.reduce.srcOffset = wn.srcOffset;
        outWrite.taskData.reduce.dstDeviceId = wn.dstDeviceId;
        outWrite.taskData.reduce.dstOffset = wn.dstOffset;
        outWrite.taskData.reduce.dataCount = wn.len;
        outWrite.taskData.reduce.dataType = wn.dataType;
        outWrite.taskData.reduce.reduceOp = wn.reduceOp;
        outWrite.taskData.reduce.protocol = wn.protocol;
        outWrite.taskData.reduce.resv = 0;
    } else {
        outWrite.taskType = HccLTaskMetaType::MEM_CPY;
        outWrite.taskData.transMem.srcDeviceId = wn.srcDeviceId;
        outWrite.taskData.transMem.srcOffset = wn.srcOffset;
        outWrite.taskData.transMem.dstDeviceId = wn.dstDeviceId;
        outWrite.taskData.transMem.dstOffset = wn.dstOffset;
        outWrite.taskData.transMem.len = wn.len;
        outWrite.taskData.transMem.protocol = wn.protocol;
    }
    outNotify.taskType = HccLTaskMetaType::NOTIFY_RECORD;
    outNotify.taskData.notify.srcDeviceId = wn.srcDeviceId;
    outNotify.taskData.notify.notifyId = wn.notifyId;
    outNotify.taskData.notify.dstDeviceId = wn.dstDeviceId;
    outNotify.taskData.notify.notifyCount = wn.notifyCount;
    outNotify.taskData.notify.protocol = wn.protocol;
}

// SCRATCH: 通信域持有的 DFX/临时内存（如卡死检测计数槽 head/tail/addOne），
// 取值须与 checker 内部 BufferType（src/plugin/checker/header/internal/sim_common.h）保持一致。
enum BufferType { INPUT = 0, OUTPUT, CCL, SCRATCH, RESERVED };

class DataSlice {
public:
    DataSlice() : type_(BufferType::INPUT), offset_(0), size_(0) {}
    DataSlice(BufferType type, uint64_t offset, uint64_t size) : type_(type), offset_(offset), size_(size) {}
    std::string Describe() const
    {
        return "BufferType: " + std::to_string(static_cast<int>(type_)) + ", Offset: " + std::to_string(offset_)
               + ", Size: " + std::to_string(size_);
    }
    inline BufferType GetType() const { return type_; }
    inline uint64_t GetOffset() const { return offset_; }
    inline uint64_t GetSize() const { return size_; }
    void SetBufferType(const BufferType type) { type_ = type; }
    void SetOffset(uint64_t offset) { offset_ = offset; }
    void SetSize(uint64_t size) { size_ = size; }

private:
    BufferType type_;
    uint64_t offset_;
    uint64_t size_;
};

/**
 * @brief 获取当前编译目标架构字符串
 *
 * 返回值为编译期常量, 用于拼接 lib/<arch>/ 目录下的动态库路径.
 * 与运行时 uname() 不同, 编译期宏不受 QEMU 用户态仿真影响:
 *   - Host 侧 (hccl-vm):   本地 gcc 编译,  返回 "x86_64"
 *   - Device 侧 (device):  交叉编译 aarch64, 返回 "aarch64"
 *
 * @return "x86_64" 或 "aarch64"
 */
inline std::string GetArchStr()
{
#if defined(__aarch64__)
    return "aarch64";
#else
    return "x86_64";
#endif
}

struct ErrorInfo {
    unsigned int errIndex;
    int errCode;
};

struct RmaConnErrorInfo {
    struct ErrorInfo errInfo;
    int resType;
};

#endif
