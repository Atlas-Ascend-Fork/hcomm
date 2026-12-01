/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "dag_graphviz_dump.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <queue>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "runtime_state/db_sim_runner_ops.h"
#include "file_utils.h"
#include "sim_log.h"

namespace HcclSim {
namespace {
    using namespace TaskGraphGeneratorV3;

    using V3TaskNode = TaskNode;
    using V3DotEdge = std::pair<size_t, size_t>;
    using V3DotEdgeSet = std::set<V3DotEdge>;
    using V3DotEdgeList = std::vector<V3DotEdge>;
    using V3DotEdgeGroupMap = std::map<std::string, V3DotEdgeList>;
    using V3CommNameMap = std::map<CommId, std::string>;

    constexpr const char* V3_DOT_SOLID_EDGE_COLOR = "#2f3f4f";
    constexpr const char* V3_DOT_DASHED_EDGE_COLOR = "#1f77d0";
    constexpr const char* V3_DOT_SOLID_EDGE_PENWIDTH = "1.8";
    constexpr const char* V3_DOT_DASHED_EDGE_PENWIDTH = "1.25";
    constexpr const char* V3_DOT_EDGE_ARROWSIZE = "0.7";
    // AIV 的 pipe 数（scalar/MTE2/MTE3）。与 transform 侧保持一致，仅本文件使用。
    constexpr uint32_t V3_DOT_AIV_PIPE_NUM = 3U;
    // URMA 通道 queueId 的命名空间标记与低位通道号。
    constexpr uint32_t V3_DOT_URMA_QUEUE_FLAG = 0x80000000U;
    constexpr uint32_t V3_DOT_URMA_QUEUE_MASK = 0x0000FFFFU;
    // 基准间距（紧凑值，可用环境变量覆盖）。实际间距取 max(基准, 标签所需)：
    // 节点框高度 ≈ 标签行数 × 行高，宽度 ≈ 最长行字符数 × 字符宽；
    // 间距小于框尺寸就必然叠压，所以按标签自适应放大——基准只作为下限，
    // 正常图（5~8 行标签）会被自动抬到能容纳节点框的值。
    constexpr double V3_DOT_COL_GAP = 8.0;
    constexpr double V3_DOT_ROW_GAP = 3.0;
    constexpr double V3_DOT_LINE_HEIGHT = 17.0;
    // 字符宽必须按实际渲染算：节点默认 font-size=14、Courier 字宽 0.6em ≈ 8.4pt，
    // 再加 graphviz 默认 margin(≈16pt) 才是框宽。取 8.0 会估小约 17pt，导致相邻列的
    // 节点框"相接"，splines=ortho 检测到框重叠就整图回退成直线边
    // （告警：the bounding boxes of some nodes touch - falling back to straight line edges）。
    constexpr double V3_DOT_CHAR_WIDTH = 8.6;
    // 上限：避免极个别超长标签（如带完整地址的 TRANS_MEM 行）把整张图撑爆。
    constexpr double V3_DOT_ROW_GAP_MAX = 240.0;
    constexpr double V3_DOT_COL_GAP_MAX = 800.0;
    // 宽度按“单行字符数的 P99”估算，忽略离群值。
    constexpr double V3_DOT_CHAR_PERCENTILE = 0.99;
    constexpr const char* V3_DOT_ROW_GAP_ENV = "HCCL_VM_DAG_DOT_ROW_GAP";
    constexpr const char* V3_DOT_COL_GAP_ENV = "HCCL_VM_DAG_DOT_COL_GAP";
    constexpr const char* DAG_GRAPHVIZ_DUMP_ANCHOR = "hccl_vm_install";
    constexpr const char* DAG_GRAPHVIZ_DUMP_SUBDIR = "data";

    // lane 类别。行的层级顺序即枚举顺序：
    //   STREAM     —— host stream 行：AIV_GRAPH / AIV_SUB_GRAPH 边界 / SYNC_STREAM 等“入口”节点；
    //   AIV_PIPE   —— AIV 某次 launch 内某 block 的某条 pipe（含合并后的 SyncAll/Barrier 锚点）；
    //   AIV_CHANNEL—— URMA 通道行，每个通道一条，跨 launch 复用；
    //   LEGACY     —— 其余节点（CCU/AICPU/无 stream 的普通队列），保持原有 (stream,queue) 语义。
    enum class LaneKind : uint32_t { STREAM = 0, AIV_PIPE = 1, AIV_CHANNEL = 2, LEGACY = 3 };

    struct LaneKey {
        DeviceId deviceId{INVALID_DEVICE_ID};
        LaneKind kind{LaneKind::LEGACY};
        // AIV_PIPE 专用：missed launch 会与其它 launch 混行，因此必须入键。
        uint64_t launchIdx{std::numeric_limits<uint64_t>::max()};
        uint32_t blockId{std::numeric_limits<uint32_t>::max()};
        uint32_t pipe{std::numeric_limits<uint32_t>::max()};
        // AIV_CHANNEL 专用。
        uint32_t channelId{std::numeric_limits<uint32_t>::max()};
        // STREAM / LEGACY 专用（AIV 的 streamId 为 INVALID，queue 为 block*3+pipe）。
        StreamId streamId{INVALID_STREAM_ID};
        QueueId queueId{INVALID_QUEUE_ID};

        bool operator<(const LaneKey& rhs) const
        {
            return std::tie(deviceId, kind, streamId, launchIdx, blockId, pipe, channelId, queueId) < std::tie(
                       rhs.deviceId, rhs.kind, rhs.streamId, rhs.launchIdx, rhs.blockId, rhs.pipe, rhs.channelId,
                       rhs.queueId);
        }

        bool operator==(const LaneKey& rhs) const
        {
            return deviceId == rhs.deviceId && kind == rhs.kind && launchIdx == rhs.launchIdx && blockId == rhs.blockId
                   && pipe == rhs.pipe && channelId == rhs.channelId && streamId == rhs.streamId
                   && queueId == rhs.queueId;
        }
    };

    struct NodeLayoutInfo {
        const V3TaskNode* node{nullptr};
        int laneId{-1};
        uint32_t streamSeq{0};
        uint32_t semanticStep{0};
        uint32_t col{0};
    };

    struct LaneLayoutInfo {
        LaneKey laneKey;
        int laneId{-1};
        uint32_t row{0};
    };

    struct FormalGraphLayout {
        std::map<const V3TaskNode*, NodeLayoutInfo> nodeLayoutByPtr;
        std::map<NodeId, NodeLayoutInfo> nodeLayoutById;
        std::map<int, LaneLayoutInfo> laneLayoutById;
        // 本次渲染实际使用的间距，由 ApplyAdaptiveDotGaps 按标签尺寸确定。
        double colGap{V3_DOT_COL_GAP};
        double rowGap{V3_DOT_ROW_GAP};
    };

    std::vector<const V3TaskNode*> BfsGraphV3(const V3TaskNode* start)
    {
        std::vector<const V3TaskNode*> result;
        if (start == nullptr) {
            return result;
        }

        std::queue<const V3TaskNode*> nodeQue;
        std::set<const V3TaskNode*> visited;
        nodeQue.push(start);
        visited.insert(start);

        while (!nodeQue.empty()) {
            const V3TaskNode* currNode = nodeQue.front();
            nodeQue.pop();
            result.push_back(currNode);

            for (const V3TaskNode* childNode : currNode->GetChildren()) {
                if (childNode == nullptr || visited.count(childNode) != 0) {
                    continue;
                }
                visited.insert(childNode);
                nodeQue.push(childNode);
            }
        }

        return result;
    }

    bool IsV3Boundary(const V3TaskNode* node, BoundaryType boundaryType)
    {
        if (node == nullptr) {
            return false;
        }
        if (node->GetType() == TaskType::START) {
            auto* start = dynamic_cast<const TaskStart*>(node);
            return start != nullptr && start->GetBoundaryType() == boundaryType;
        }
        if (node->GetType() == TaskType::END) {
            auto* end = dynamic_cast<const TaskEnd*>(node);
            return end != nullptr && end->GetBoundaryType() == boundaryType;
        }
        return false;
    }

    bool IsMainGraphStartNode(const V3TaskNode* node)
    {
        return node != nullptr && node->GetNodeId() == MAIN_START_NODE_ID
               && IsV3Boundary(node, BoundaryType::MAIN_GRAPH);
    }

    bool GetV3BoundaryType(const V3TaskNode* node, BoundaryType& boundaryType)
    {
        if (node == nullptr) {
            return false;
        }
        if (node->GetType() == TaskType::START) {
            auto* start = dynamic_cast<const TaskStart*>(node);
            if (start == nullptr) {
                return false;
            }
            boundaryType = start->GetBoundaryType();
            return true;
        }
        if (node->GetType() == TaskType::END) {
            auto* end = dynamic_cast<const TaskEnd*>(node);
            if (end == nullptr) {
                return false;
            }
            boundaryType = end->GetBoundaryType();
            return true;
        }
        return false;
    }

    bool IsCcuDagLayoutNode(const V3TaskNode* node)
    {
        if (node == nullptr) {
            return false;
        }
        return node->HasCcuTrace() || IsV3Boundary(node, BoundaryType::CCU_SUB_GRAPH);
    }

    std::string EscapeGraphvizLabel(const std::string& label)
    {
        std::string escaped;
        escaped.reserve(label.size());
        for (char ch : label) {
            switch (ch) {
                case '\\':
                    escaped += "\\\\";
                    break;
                case '"':
                    escaped += "\\\"";
                    break;
                case '\n':
                    escaped += "\\n";
                    break;
                case '\r':
                    break;
                default:
                    escaped += ch;
                    break;
            }
        }
        return escaped;
    }

    std::string FormatGraphvizIdValue(uint64_t value, uint64_t invalidValue)
    {
        if (value == invalidValue) {
            return "-";
        }
        return std::to_string(value);
    }

    std::string FormatGraphvizHexValue(uint64_t value, uint64_t invalidValue)
    {
        if (value == invalidValue) {
            return "-";
        }

        std::ostringstream os;
        os << "0x" << std::hex << value;
        return os.str();
    }

    const char* HcclDataTypeKeyName(uint8_t dataType)
    {
        switch (dataType) {
            case 0U:
                return "int8";
            case 1U:
                return "int16";
            case 2U:
                return "int32";
            case 3U:
                return "float16";
            case 4U:
                return "float32";
            case 5U:
                return "int64";
            case 6U:
                return "uint64";
            case 7U:
                return "uint8";
            case 8U:
                return "uint16";
            case 9U:
                return "uint32";
            case 10U:
                return "float64";
            case 11U:
                return "bfloat16";
            case 12U:
                return "int128";
            case 14U:
                return "hif8";
            case 15U:
                return "fp8e4m3";
            case 16U:
                return "fp8e5m2";
            case 17U:
                return "fp8e8m0";
            case 18U:
                return "reserved";
            default:
                return "unknown";
        }
    }

    const char* HcclReduceOpKeyName(uint8_t reduceOp)
    {
        switch (reduceOp) {
            case 0U:
                return "sum";
            case 1U:
                return "prod";
            case 2U:
                return "max";
            case 3U:
                return "min";
            case 4U:
                return "reserved";
            default:
                return "unknown";
        }
    }

    const char* TaskTypeKeyName(TaskType type)
    {
        switch (type) {
            case TaskType::TRANS_MEM:
                return "TRANS_MEM";
            case TaskType::BATCH_TRANS_MEM:
                return "BATCH_TRANS_MEM";
            case TaskType::REDUCE:
                return "REDUCE";
            case TaskType::BATCH_REDUCE:
                return "BATCH_REDUCE";
            case TaskType::RECORD:
                return "RECORD";
            case TaskType::WAIT:
                return "WAIT";
            case TaskType::CCU_GRAPH:
                return "CCU_GRAPH";
            case TaskType::AIV_GRAPH:
                return "AIV_GRAPH";
            case TaskType::AIV_SET_FLAG:
                return "AIV_SET_FLAG";
            case TaskType::AIV_WAIT_FLAG:
                return "AIV_WAIT_FLAG";
            case TaskType::AIV_PIPE_BARRIER:
                return "AIV_PIPE_BARRIER";
            case TaskType::AIV_SYNC_ALL:
                return "AIV_SYNC_ALL";
            case TaskType::AIV_SEND_FLAG:
                return "AIV_SEND_FLAG";
            case TaskType::AIV_RECV_FLAG:
                return "AIV_RECV_FLAG";
            case TaskType::AIV_URMA_TRANS_VALUE:
                return "AIV_URMA_TRANS_VALUE";
            case TaskType::AIV_URMA_COMMIT_START:
                return "AIV_URMA_COMMIT_START";
            case TaskType::AIV_URMA_COMMIT_END:
                return "AIV_URMA_COMMIT_END";
            case TaskType::AIV_URMA_DRAIN_START:
                return "AIV_URMA_DRAIN_START";
            case TaskType::AIV_URMA_DRAIN_END:
                return "AIV_URMA_DRAIN_END";
            case TaskType::START:
                return "START";
            case TaskType::END:
                return "END";
            case TaskType::SYNC_STREAM:
                return "SYNC_STREAM";
            case TaskType::MODEL_EXEC_START:
                return "MODEL_EXEC_START";
            case TaskType::MODEL_EXEC_START_SUB:
                return "MODEL_EXEC_START_SUB";
            case TaskType::MODEL_EXEC_END_SUB:
                return "MODEL_EXEC_END_SUB";
            case TaskType::MODEL_EXEC_END:
                return "MODEL_EXEC_END";
            default:
                return "INVALID";
        }
    }

    const char* BoundaryTypeKeyName(BoundaryType type)
    {
        switch (type) {
            case BoundaryType::MAIN_GRAPH:
                return "MAIN_GRAPH";
            case BoundaryType::CCU_SUB_GRAPH:
                return "CCU_SUB_GRAPH";
            case BoundaryType::AIV_SUB_GRAPH:
                return "AIV_SUB_GRAPH";
            case BoundaryType::LOOP:
                return "LOOP";
            default:
                return "INVALID";
        }
    }

    std::string MakeCompactMemSliceLabel(const MemSlice& slice)
    {
        std::ostringstream os;
        os << "{device=" << FormatGraphvizIdValue(slice.deviceId, INVALID_DEVICE_ID)
           << ", type=" << DescribeMemType(slice.memType) << ",offset=0x" << std::hex << slice.offset << ",len=0x"
           << slice.len << std::dec << "}";
        return os.str();
    }

    std::string MakeAicpuNotifyLabel(const AicpuNotify& notify)
    {
        std::ostringstream os;
        os << "notify{srcDevice=" << FormatGraphvizIdValue(notify.recordDeviceId, INVALID_DEVICE_ID)
           << ", dstDevice=" << FormatGraphvizIdValue(notify.waitDeviceId, INVALID_DEVICE_ID)
           << ", notifyId=" << FormatGraphvizIdValue(notify.notifyId, INVALID_NOTIFY_ID) << "}";
        return os.str();
    }

    std::string MakeCcuNotifyLabel(const CcuNotify& notify)
    {
        std::ostringstream os;
        os << "notify{srcDevice=" << FormatGraphvizIdValue(notify.recordDeviceId, INVALID_DEVICE_ID)
           << ", dstDevice=" << FormatGraphvizIdValue(notify.waitDeviceId, INVALID_DEVICE_ID)
           << ", cke=" << FormatGraphvizIdValue(notify.ckeId, INVALID_CCU_CKE)
           << ", mask=" << FormatGraphvizHexValue(notify.ckeMask, INVALID_CCU_CKE_MASK) << "}";
        return os.str();
    }

    QueueId GetV3GraphvizQueueId(const V3TaskNode* node)
    {
        if (node == nullptr) {
            return INVALID_QUEUE_ID;
        }
        if (node->HasCcuTrace() && node->GetCcuTrace().queueId != INVALID_QUEUE_ID) {
            return node->GetCcuTrace().queueId;
        }
        return node->GetPosition().queueId;
    }

    std::string GetV3GraphvizCommLabel(const TaskPosition& position, const V3CommNameMap& commNames)
    {
        if (position.commId == INVALID_COMM_ID) {
            return "-";
        }

        const auto iter = commNames.find(position.commId);
        if (iter != commNames.end() && !iter->second.empty()) {
            return iter->second;
        }
        return "-";
    }

    void AppendV3GraphvizPositionLine(std::ostringstream& os, const V3TaskNode* node, const V3CommNameMap& commNames)
    {
        if (node == nullptr) {
            return;
        }

        const auto& loc = node->GetPosition();
        const QueueId queueId = GetV3GraphvizQueueId(node);
        os << "\nop=" << FormatGraphvizIdValue(loc.operatorId, INVALID_OPERATOR_ID)
           << ", comm=" << GetV3GraphvizCommLabel(loc, commNames)
           << "\ndevice=" << FormatGraphvizIdValue(loc.deviceId, INVALID_DEVICE_ID)
           << ", stream=" << FormatGraphvizIdValue(loc.streamId, INVALID_STREAM_ID);
        if (queueId != INVALID_QUEUE_ID) {
            os << ", queue=" << queueId;
        }
        if (loc.launchIdx != std::numeric_limits<uint64_t>::max()) {
            os << ", launch=" << loc.launchIdx;
        }
        if (loc.blockId != std::numeric_limits<uint32_t>::max()) {
            os << ", block=" << loc.blockId;
        }
        if (loc.pipe != std::numeric_limits<uint32_t>::max()) {
            os << ", pipe=" << loc.pipe;
        }
        if (loc.taskId != std::numeric_limits<uint32_t>::max()) {
            os << ", taskId=" << loc.taskId;
        }
    }

    bool AppendV3GraphvizBoundaryLabel(std::ostringstream& os, const V3TaskNode* node)
    {
        BoundaryType boundaryType = BoundaryType::INVALID;
        if (!GetV3BoundaryType(node, boundaryType)) {
            return false;
        }

        os << "\nboundary=" << BoundaryTypeKeyName(boundaryType);
        return true;
    }

    void AppendV3GraphvizTraceSummary(std::ostringstream& os, const V3TaskNode* node)
    {
        if (node == nullptr || !node->HasCcuTrace()) {
            return;
        }

        const auto& trace = node->GetCcuTrace();
        os << "\ninstr=" << trace.instrId << ", die=" << FormatGraphvizIdValue(trace.dieId, INVALID_DIE_ID)
           << ", mission=" << FormatGraphvizIdValue(trace.missionId, INVALID_MISSION_ID);
    }

    bool AppendV3GraphvizTaskLabel(std::ostringstream& os, const V3TaskNode* node)
    {
        if (node == nullptr) {
            return false;
        }

        switch (node->GetType()) {
            case TaskType::TRANS_MEM: {
                auto* transMem = dynamic_cast<const TaskTransMem*>(node);
                if (transMem == nullptr) {
                    return false;
                }
                os << "\nsrc" << MakeCompactMemSliceLabel(transMem->GetSrc()) << "\ndst"
                   << MakeCompactMemSliceLabel(transMem->GetDst());
                break;
            }
            case TaskType::BATCH_TRANS_MEM: {
                auto* batchTransMem = dynamic_cast<const TaskBatchTransMem*>(node);
                if (batchTransMem == nullptr) {
                    return false;
                }
                const auto& srcs = batchTransMem->GetSrcs();
                const auto& dsts = batchTransMem->GetDsts();
                if (!srcs.empty()) {
                    os << "\nsrc0" << MakeCompactMemSliceLabel(srcs.front());
                }
                if (!dsts.empty()) {
                    os << "\ndst0" << MakeCompactMemSliceLabel(dsts.front());
                }
                break;
            }
            case TaskType::REDUCE: {
                auto* reduce = dynamic_cast<const TaskReduce*>(node);
                if (reduce == nullptr) {
                    return false;
                }
                os << "\nsrc" << MakeCompactMemSliceLabel(reduce->GetSrc()) << "\ndst"
                   << MakeCompactMemSliceLabel(reduce->GetDst())
                   << "\ndtype=" << HcclDataTypeKeyName(reduce->GetDataType())
                   << ", op=" << HcclReduceOpKeyName(reduce->GetReduceOp());
                break;
            }
            case TaskType::BATCH_REDUCE: {
                auto* batchReduce = dynamic_cast<const TaskBatchReduce*>(node);
                if (batchReduce == nullptr) {
                    return false;
                }
                const auto& srcGroups = batchReduce->GetSrcs();
                const auto& dsts = batchReduce->GetDsts();
                if (!srcGroups.empty() && !srcGroups.front().empty()) {
                    os << "\nsrc0" << MakeCompactMemSliceLabel(srcGroups.front().front());
                }
                if (!dsts.empty()) {
                    os << "\ndst0" << MakeCompactMemSliceLabel(dsts.front());
                }
                os << "\ndtype=" << HcclDataTypeKeyName(batchReduce->GetDataType())
                   << ", op=" << HcclReduceOpKeyName(batchReduce->GetReduceOp());
                break;
            }
            case TaskType::RECORD: {
                if (auto* record = dynamic_cast<const TaskRecordAICPU*>(node)) {
                    os << "\n" << MakeAicpuNotifyLabel(record->GetNotify());
                    break;
                }
                if (auto* record = dynamic_cast<const TaskRecordCCU*>(node)) {
                    os << "\n" << MakeCcuNotifyLabel(record->GetNotify());
                    break;
                }
                return false;
            }
            case TaskType::WAIT: {
                if (auto* wait = dynamic_cast<const TaskWaitAICPU*>(node)) {
                    os << "\n" << MakeAicpuNotifyLabel(wait->GetNotify());
                    break;
                }
                if (auto* wait = dynamic_cast<const TaskWaitCCU*>(node)) {
                    os << "\n" << MakeCcuNotifyLabel(wait->GetNotify());
                    break;
                }
                return false;
            }
            case TaskType::CCU_GRAPH:
                break;
            case TaskType::AIV_GRAPH: {
                const auto* aivGraph = dynamic_cast<const TaskAivGraph*>(node);
                if (aivGraph == nullptr) {
                    return false;
                }
                os << "\ndevice=" << FormatGraphvizIdValue(aivGraph->GetDeviceId(), INVALID_DEVICE_ID)
                   << ", launch=" << aivGraph->GetLaunchIdx();
                // hostStream 与 position.streamId 同源（都取自 taskMeta.streamId），重复打印会让
                // 读图者误以为是两个不同概念。只在与所在 stream 不一致时补打（例如 slave task
                // 的 mainStream），保证信息不丢、又不制造噪声。
                if (aivGraph->GetHostStreamId() != static_cast<uint64_t>(node->GetPosition().streamId)) {
                    os << ", hostStream=" << aivGraph->GetHostStreamId();
                }
                break;
            }
            case TaskType::AIV_SET_FLAG:
            case TaskType::AIV_WAIT_FLAG: {
                const auto* flag
                    = node->GetType() == TaskType::AIV_SET_FLAG ? dynamic_cast<const TaskAivSetFlag*>(node) : nullptr;
                const auto* wait
                    = node->GetType() == TaskType::AIV_WAIT_FLAG ? dynamic_cast<const TaskAivWaitFlag*>(node) : nullptr;
                const AivPipeEvent* event
                    = flag == nullptr ? (wait == nullptr ? nullptr : &wait->GetEvent()) : &flag->GetEvent();
                if (event == nullptr) {
                    return false;
                }
                os << "\nsrcPipe=" << event->srcPipe << ", dstPipe=" << event->dstPipe
                   << ", eventId=" << event->eventId;
                break;
            }
            case TaskType::AIV_PIPE_BARRIER: {
                const auto* barrier = dynamic_cast<const TaskAivPipeBarrier*>(node);
                if (barrier == nullptr) {
                    return false;
                }
                const auto& info = barrier->GetInfo();
                os << "\npipeType=" << info.pipeType << ", merged=" << info.merged
                   << ", memberTaskCount=" << info.memberTaskIds.size();
                break;
            }
            case TaskType::AIV_SYNC_ALL: {
                const auto* syncAll = dynamic_cast<const TaskAivSyncAll*>(node);
                if (syncAll == nullptr) {
                    return false;
                }
                const auto& info = syncAll->GetInfo();
                os << "\nsyncRound=" << info.syncRound << ", merged=" << info.merged
                   << ", memberTaskCount=" << info.memberTaskIds.size();
                break;
            }
            case TaskType::AIV_SEND_FLAG:
            case TaskType::AIV_RECV_FLAG: {
                const auto* send
                    = node->GetType() == TaskType::AIV_SEND_FLAG ? dynamic_cast<const TaskAivSendFlag*>(node) : nullptr;
                const auto* recv
                    = node->GetType() == TaskType::AIV_RECV_FLAG ? dynamic_cast<const TaskAivRecvFlag*>(node) : nullptr;
                const AivFlagSync* flag
                    = send == nullptr ? (recv == nullptr ? nullptr : &recv->GetFlag()) : &send->GetFlag();
                if (flag == nullptr) {
                    return false;
                }
                os << "\nflagOwnerDevice=" << FormatGraphvizIdValue(flag->flagOwnerDevice, INVALID_DEVICE_ID)
                   << ", commInfoOffset=" << flag->commInfoOffset << ", value=" << flag->value;
                break;
            }
            case TaskType::SYNC_STREAM: {
                const auto* syncStream = dynamic_cast<const TaskSyncStream*>(node);
                if (syncStream == nullptr) {
                    return false;
                }
                os << "\nsyncIdx=" << syncStream->GetSyncIdx();
                break;
            }
            case TaskType::AIV_URMA_TRANS_VALUE: {
                const auto* transValue = dynamic_cast<const TaskAivUrmaTransValue*>(node);
                if (transValue == nullptr) {
                    return false;
                }
                os << "\nvalue=" << transValue->GetValue() << ", valueSize=" << transValue->GetValueSize()
                   << ", targetRank=" << FormatGraphvizIdValue(transValue->GetTargetRank(), INVALID_RANK_ID);
                break;
            }
            case TaskType::AIV_URMA_COMMIT_START:
            case TaskType::AIV_URMA_COMMIT_END:
            case TaskType::AIV_URMA_DRAIN_START:
            case TaskType::AIV_URMA_DRAIN_END: {
                const auto* boundary = dynamic_cast<const TaskAivUrmaBoundary*>(node);
                if (boundary == nullptr) {
                    return false;
                }
                if (boundary->GetChannelHandle() != 0U) {
                    os << "\nchannelHandle=0x" << std::hex << boundary->GetChannelHandle() << std::dec;
                }
                break;
            }
            case TaskType::MODEL_EXEC_START:
            case TaskType::MODEL_EXEC_START_SUB:
            case TaskType::MODEL_EXEC_END_SUB:
            case TaskType::MODEL_EXEC_END: {
                const auto* modelExec = dynamic_cast<const TaskModelExec*>(node);
                if (modelExec == nullptr) {
                    return false;
                }
                os << "\nexecSeq=" << modelExec->GetExecSeq() << ", peerStreamId=" << modelExec->GetPeerStreamId();
                break;
            }
            default:
                return false;
        }
        return true;
    }

    std::string MakeV3GraphvizNodeLabel(const V3TaskNode* node, const V3CommNameMap& commNames)
    {
        std::ostringstream os;
        const NodeId nodeId = (node == nullptr) ? INVALID_NODE_ID : node->GetNodeId();
        os << "nodeId=" << nodeId;

        if (node != nullptr) {
            AppendV3GraphvizPositionLine(os, node, commNames);
            os << "\ntype=" << TaskTypeKeyName(node->GetType());
        }

        const bool isBoundaryNode = AppendV3GraphvizBoundaryLabel(os, node);
        if (!isBoundaryNode && !AppendV3GraphvizTaskLabel(os, node) && node == nullptr) {
            os << "\n<invalid v3 node>";
        }
        if (!isBoundaryNode) {
            AppendV3GraphvizTraceSummary(os, node);
        }
        return os.str();
    }

    V3CommNameMap BuildV3CommNameMap()
    {
        V3CommNameMap commNames;
        auto communicatorsResult = sim::runtime::Db::GetByPred<sim::runtime::Communicator>(
            HcclSim::Storage::All<sim::runtime::Communicator>());
        const std::vector<sim::runtime::Communicator> communicators
            = communicatorsResult.value_or(std::vector<sim::runtime::Communicator>{});
        for (const sim::runtime::Communicator& communicator : communicators) {
            const size_t commNameLen = ::strnlen(communicator.comm_id, sizeof(communicator.comm_id));
            if (commNameLen == 0U || commNameLen == sizeof(communicator.comm_id)) {
                continue;
            }
            commNames.emplace(communicator.id, std::string(communicator.comm_id, commNameLen));
        }
        return commNames;
    }

    QueueId NormalizeQueueId(QueueId queueId) { return queueId == INVALID_QUEUE_ID ? 0U : queueId; }

    // 把节点归到一条 lane。分类只依赖节点自身属性，保证同一份图内不会出现
    // “同一 (device,stream,queue) 被拆成两条 lane” 的非预期分裂：
    //   · 有真实 stream  → STREAM（AIV_GRAPH / 子图边界 / SYNC_STREAM / AICPU / CCU 的 stream 任务）
    //   · 无 stream 且 queue 带 URMA 标记 → AIV_CHANNEL（每通道一条，跨 launch 共用）
    //   · 无 stream 且 pipe 有效，或“合并锚点” → AIV_PIPE（按 launch→block→pipe 分层）
    //   · 其余（无 stream 的普通队列，如 CCU 队列） → LEGACY
    LaneKey MakeLaneKey(const V3TaskNode* node)
    {
        LaneKey laneKey;
        if (node == nullptr) {
            return laneKey;
        }
        const TaskLocation& taskLoc = node->GetLocation();
        laneKey.deviceId = taskLoc.deviceId;

        if (taskLoc.streamId != INVALID_STREAM_ID) {
            laneKey.kind = LaneKind::STREAM;
            laneKey.streamId = taskLoc.streamId;
            laneKey.queueId = NormalizeQueueId(taskLoc.queueId);
            return laneKey;
        }

        laneKey.streamId = INVALID_STREAM_ID;
        laneKey.queueId = NormalizeQueueId(taskLoc.queueId);

        if ((static_cast<uint32_t>(laneKey.queueId) & V3_DOT_URMA_QUEUE_FLAG) != 0U) {
            laneKey.kind = LaneKind::AIV_CHANNEL;
            laneKey.channelId = static_cast<uint32_t>(laneKey.queueId) & V3_DOT_URMA_QUEUE_MASK;
            return laneKey;
        }

        const bool isValidPipe = taskLoc.pipe < V3_DOT_AIV_PIPE_NUM;
        const bool isMergedBarrier = taskLoc.pipe == std::numeric_limits<uint32_t>::max()
                                     && taskLoc.blockId != std::numeric_limits<uint32_t>::max();
        const bool isMergedSyncAll = node->GetType() == TaskType::AIV_SYNC_ALL;
        if (isValidPipe || isMergedBarrier || isMergedSyncAll) {
            laneKey.kind = LaneKind::AIV_PIPE;
            laneKey.launchIdx = taskLoc.launchIdx;
            // 合并节点没有自己的 pipe：统一锚到 scalar。合并 SyncAll 没有 block，按既有约定锚到 block0。
            laneKey.blockId = (taskLoc.blockId == std::numeric_limits<uint32_t>::max()) ? 0U : taskLoc.blockId;
            laneKey.pipe = isValidPipe ? taskLoc.pipe : 0U;
            return laneKey;
        }

        laneKey.kind = LaneKind::LEGACY;
        return laneKey;
    }

    bool PreferRecordCandidate(const std::pair<LaneKey, NodeId>& lhs, const std::pair<LaneKey, NodeId>& rhs)
    {
        // 直接复用 lane 的排序：保证“主 producer”的选择与行序同源，launch0 优先。
        if (!(lhs.first == rhs.first)) {
            return lhs.first < rhs.first;
        }
        return lhs.second < rhs.second;
    }

    bool IsNotifyEdge(const V3TaskNode* srcNode, const V3TaskNode* dstNode)
    {
        return srcNode != nullptr && dstNode != nullptr && srcNode->GetType() == TaskType::RECORD
               && dstNode->GetType() == TaskType::WAIT;
    }

    FormalGraphLayout BuildFormalGraphLayout(const std::vector<const V3TaskNode*>& nodes)
    {
        FormalGraphLayout layout;
        std::map<NodeId, const V3TaskNode*> nodeById;
        std::vector<const V3TaskNode*> layoutNodes;
        std::set<NodeId> seenNodeIds;
        layoutNodes.reserve(nodes.size());
        for (const V3TaskNode* node : nodes) {
            if (node == nullptr) {
                continue;
            }
            const NodeId nodeId = node->GetNodeId();
            if (seenNodeIds.count(nodeId) != 0) {
                continue;
            }
            seenNodeIds.insert(nodeId);
            nodeById[nodeId] = node;
            if (!IsMainGraphStartNode(node)) {
                layoutNodes.push_back(node);
            }
        }

        std::map<NodeId, uint32_t> indegreeById;
        std::map<NodeId, std::vector<NodeId>> childIdsById;
        for (const V3TaskNode* node : layoutNodes) {
            const NodeId nodeId = node->GetNodeId();
            indegreeById[nodeId] = 0U;
        }
        for (const V3TaskNode* node : layoutNodes) {
            const NodeId nodeId = node->GetNodeId();
            for (const V3TaskNode* child : node->GetChildren()) {
                if (child == nullptr || IsMainGraphStartNode(child)) {
                    continue;
                }
                const NodeId childId = child->GetNodeId();
                if (indegreeById.count(childId) == 0) {
                    continue;
                }
                childIdsById[nodeId].push_back(childId);
                ++indegreeById[childId];
            }
        }

        std::queue<NodeId> readyNodeIds;
        for (const V3TaskNode* node : layoutNodes) {
            const NodeId nodeId = node->GetNodeId();
            if (indegreeById[nodeId] == 0U) {
                readyNodeIds.push(nodeId);
            }
        }

        std::vector<const V3TaskNode*> topoNodes;
        topoNodes.reserve(layoutNodes.size());
        while (!readyNodeIds.empty()) {
            const NodeId nodeId = readyNodeIds.front();
            readyNodeIds.pop();
            const auto nodeIter = nodeById.find(nodeId);
            if (nodeIter == nodeById.end() || nodeIter->second == nullptr) {
                HCCL_VM_WARN(
                    "[TaskGraphGeneratorV3][GraphvizDot][v3] Topo node is missing in BFS map, nodeId={}", nodeId);
                continue;
            }
            topoNodes.push_back(nodeIter->second);

            auto childIter = childIdsById.find(nodeId);
            if (childIter == childIdsById.end()) {
                continue;
            }
            for (NodeId childId : childIter->second) {
                auto indegreeIter = indegreeById.find(childId);
                if (indegreeIter == indegreeById.end() || indegreeIter->second == 0U) {
                    continue;
                }
                --indegreeIter->second;
                if (indegreeIter->second == 0U) {
                    readyNodeIds.push(childId);
                }
            }
        }
        if (topoNodes.size() != layoutNodes.size()) {
            HCCL_VM_WARN(
                "[TaskGraphGeneratorV3][GraphvizDot][v3] Failed to build full topo order, use BFS order, "
                "topoCount={}, nodeCount={}",
                topoNodes.size(), layoutNodes.size());
            topoNodes = layoutNodes;
        }

        std::map<LaneKey, int> laneIdByKey;
        for (const V3TaskNode* node : topoNodes) {
            const LaneKey laneKey = MakeLaneKey(node);
            if (laneIdByKey.count(laneKey) != 0) {
                continue;
            }
            const int laneId = static_cast<int>(laneIdByKey.size());
            laneIdByKey[laneKey] = laneId;
        }

        std::map<int, uint32_t> laneStreamSeq;
        for (size_t index = 0; index < topoNodes.size(); ++index) {
            const V3TaskNode* node = topoNodes[index];
            const int laneId = laneIdByKey[MakeLaneKey(node)];
            NodeLayoutInfo nodeInfo;
            nodeInfo.node = node;
            nodeInfo.laneId = laneId;
            nodeInfo.streamSeq = laneStreamSeq[laneId]++;
            nodeInfo.semanticStep = static_cast<uint32_t>(index + 1U);
            layout.nodeLayoutByPtr[node] = nodeInfo;
            layout.nodeLayoutById[node->GetNodeId()] = nodeInfo;
        }

        std::map<NodeId, std::pair<LaneKey, NodeId>> primaryRecordByWait;
        for (const V3TaskNode* node : topoNodes) {
            for (const V3TaskNode* child : node->GetChildren()) {
                if (child == nullptr || child->GetNodeId() == MAIN_START_NODE_ID) {
                    continue;
                }
                if (layout.nodeLayoutById.count(node->GetNodeId()) == 0
                    || layout.nodeLayoutById.count(child->GetNodeId()) == 0 || !IsNotifyEdge(node, child)) {
                    continue;
                }

                const std::pair<LaneKey, NodeId> candidate(MakeLaneKey(node), node->GetNodeId());
                const auto primaryIter = primaryRecordByWait.find(child->GetNodeId());
                if (primaryIter == primaryRecordByWait.end() || PreferRecordCandidate(candidate, primaryIter->second)) {
                    primaryRecordByWait[child->GetNodeId()] = candidate;
                }
            }
        }

        std::map<NodeId, std::vector<std::pair<NodeId, uint32_t>>> incomingLayoutEdges;
        std::map<int, NodeId> lastNodeByLaneId;
        for (const V3TaskNode* node : topoNodes) {
            const NodeId nodeId = node->GetNodeId();
            const int laneId = layout.nodeLayoutById[nodeId].laneId;
            const auto lastLaneIter = lastNodeByLaneId.find(laneId);
            if (lastLaneIter != lastNodeByLaneId.end()) {
                incomingLayoutEdges[nodeId].push_back(std::make_pair(lastLaneIter->second, 1U));
            }
            lastNodeByLaneId[laneId] = nodeId;

            for (const V3TaskNode* parent : node->GetParents()) {
                if (parent == nullptr || parent->GetNodeId() == MAIN_START_NODE_ID) {
                    continue;
                }
                if (layout.nodeLayoutById.count(parent->GetNodeId()) == 0) {
                    continue;
                }

                uint32_t colStep = 1U;
                if (IsNotifyEdge(parent, node)) {
                    const auto primaryIter = primaryRecordByWait.find(nodeId);
                    if (primaryIter != primaryRecordByWait.end() && primaryIter->second.second == parent->GetNodeId()) {
                        colStep = 0U;
                    }
                }
                incomingLayoutEdges[nodeId].push_back(std::make_pair(parent->GetNodeId(), colStep));
            }
        }

        // 按 launch 分行后，同一 (block,pipe) 在不同 launch 之间不再共享 lane，
        // 也就失去了“同 lane 相邻节点自动 +1”的串行化边。这里补一条跨 launch 边，
        // 保证 launch k 整组排在 launch k+1 左侧，图面不出现交叉。
        {
            struct PipeLaneSpan {
                NodeId first{INVALID_NODE_ID};
                NodeId last{INVALID_NODE_ID};
            };
            std::map<std::tuple<DeviceId, uint32_t, uint32_t, uint64_t>, PipeLaneSpan> spanByPipeLaunch;
            for (const V3TaskNode* node : topoNodes) {
                const NodeLayoutInfo& info = layout.nodeLayoutById[node->GetNodeId()];
                const auto laneIter = layout.laneLayoutById.find(info.laneId);
                if (laneIter == layout.laneLayoutById.end() || laneIter->second.laneKey.kind != LaneKind::AIV_PIPE) {
                    continue;
                }
                const LaneKey& laneKey = laneIter->second.laneKey;
                PipeLaneSpan& span = spanByPipeLaunch[std::make_tuple(
                    laneKey.deviceId, laneKey.blockId, laneKey.pipe, laneKey.launchIdx)];
                if (span.first == INVALID_NODE_ID) {
                    span.first = node->GetNodeId();
                }
                span.last = node->GetNodeId();
            }
            std::map<std::tuple<DeviceId, uint32_t, uint32_t>, std::pair<uint64_t, PipeLaneSpan>> previous;
            for (const auto& entry : spanByPipeLaunch) {
                const auto pipeKey
                    = std::make_tuple(std::get<0>(entry.first), std::get<1>(entry.first), std::get<2>(entry.first));
                const uint64_t launchIdx = std::get<3>(entry.first);
                auto prevIter = previous.find(pipeKey);
                if (prevIter == previous.end()) {
                    previous[pipeKey] = std::make_pair(launchIdx, entry.second);
                    continue;
                }
                if (launchIdx <= prevIter->second.first) {
                    continue;
                }
                if (prevIter->second.second.last != INVALID_NODE_ID && entry.second.first != INVALID_NODE_ID) {
                    incomingLayoutEdges[entry.second.first].push_back(std::make_pair(prevIter->second.second.last, 1U));
                }
                prevIter->second = std::make_pair(launchIdx, entry.second);
            }
        }

        for (const V3TaskNode* node : topoNodes) {
            NodeLayoutInfo& nodeInfo = layout.nodeLayoutById[node->GetNodeId()];
            uint32_t col = 0U;
            const auto incomingIter = incomingLayoutEdges.find(node->GetNodeId());
            if (incomingIter != incomingLayoutEdges.end()) {
                for (const auto& entry : incomingIter->second) {
                    const auto parentInfoIter = layout.nodeLayoutById.find(entry.first);
                    if (parentInfoIter == layout.nodeLayoutById.end()) {
                        continue;
                    }
                    col = std::max(col, parentInfoIter->second.col + entry.second);
                }
            }
            nodeInfo.col = col;
            layout.nodeLayoutByPtr[node] = nodeInfo;
        }

        uint32_t row = 0U;
        for (const auto& lanePair : laneIdByKey) {
            LaneLayoutInfo laneInfo;
            laneInfo.laneKey = lanePair.first;
            laneInfo.laneId = lanePair.second;
            laneInfo.row = row++;
            layout.laneLayoutById[lanePair.second] = laneInfo;
        }

        return layout;
    }

    std::string FormatV3DotGroupValue(uint64_t value, uint64_t invalidValue)
    {
        if (value == invalidValue) {
            return "x";
        }
        return std::to_string(value);
    }

    // Graphviz 的 group 属性会把同名节点强行排到一行，因此 lane 拆分后必须保证
    // 每类 lane 的 group 字符串唯一：不同 launch 的同 (block,pipe) 不能同名。
    std::string MakeGenericLaneGroup(const LaneKey& laneKey)
    {
        std::ostringstream os;
        os << "lane_d" << FormatV3DotGroupValue(laneKey.deviceId, INVALID_DEVICE_ID);
        switch (laneKey.kind) {
            case LaneKind::STREAM:
                os << "_s" << FormatV3DotGroupValue(laneKey.streamId, INVALID_STREAM_ID) << "_q"
                   << FormatV3DotGroupValue(laneKey.queueId, INVALID_QUEUE_ID);
                break;
            case LaneKind::AIV_PIPE:
                os << "_l" << laneKey.launchIdx << "_b" << laneKey.blockId << "_p" << laneKey.pipe;
                break;
            case LaneKind::AIV_CHANNEL:
                os << "_ch" << laneKey.channelId;
                break;
            case LaneKind::LEGACY:
            default:
                os << "_legacy_q" << FormatV3DotGroupValue(laneKey.queueId, INVALID_QUEUE_ID);
                break;
        }
        return os.str();
    }

    std::string MakeV3DotNodeGroup(const V3TaskNode* node, const FormalGraphLayout& layout)
    {
        if (node == nullptr) {
            return "";
        }

        const auto layoutIter = layout.nodeLayoutByPtr.find(node);
        if (layoutIter != layout.nodeLayoutByPtr.end()) {
            const auto laneIter = layout.laneLayoutById.find(layoutIter->second.laneId);
            if (laneIter != layout.laneLayoutById.end()) {
                return MakeGenericLaneGroup(laneIter->second.laneKey);
            }
        }

        const auto& loc = node->GetPosition();
        std::ostringstream os;
        os << "node_d" << FormatV3DotGroupValue(loc.deviceId, INVALID_DEVICE_ID) << "_s"
           << FormatV3DotGroupValue(loc.streamId, INVALID_STREAM_ID) << "_q"
           << FormatV3DotGroupValue(NormalizeQueueId(GetV3GraphvizQueueId(node)), INVALID_QUEUE_ID);
        return os.str();
    }

    double GetDefaultLaneY(const FormalGraphLayout& layout)
    {
        if (layout.laneLayoutById.empty()) {
            return 0.0;
        }
        return -static_cast<double>(layout.laneLayoutById.size() - 1U) * layout.rowGap / 2.0;
    }

    std::pair<double, double>
    GetV3DotNodePosition(const V3TaskNode* node, const FormalGraphLayout& layout, size_t fallbackIndex)
    {
        const auto layoutIter = layout.nodeLayoutByPtr.find(node);
        if (layoutIter == layout.nodeLayoutByPtr.end()) {
            if (IsMainGraphStartNode(node)) {
                return {-layout.colGap, GetDefaultLaneY(layout)};
            }
            return {static_cast<double>(fallbackIndex) * layout.colGap, GetDefaultLaneY(layout)};
        }

        const NodeLayoutInfo& nodeInfo = layoutIter->second;
        const auto laneIter = layout.laneLayoutById.find(nodeInfo.laneId);
        const uint32_t row = (laneIter == layout.laneLayoutById.end()) ? 0U : laneIter->second.row;
        return {static_cast<double>(nodeInfo.col) * layout.colGap, -static_cast<double>(row) * layout.rowGap};
    }

    bool
    IsV3DotSameLane(const std::vector<const V3TaskNode*>& nodes, const V3DotEdge& edge, const FormalGraphLayout& layout)
    {
        if (edge.first >= nodes.size() || edge.second >= nodes.size()) {
            return false;
        }
        const auto fromIter = layout.nodeLayoutByPtr.find(nodes[edge.first]);
        const auto toIter = layout.nodeLayoutByPtr.find(nodes[edge.second]);
        return fromIter != layout.nodeLayoutByPtr.end() && toIter != layout.nodeLayoutByPtr.end()
               && fromIter->second.laneId == toIter->second.laneId;
    }

    bool IsV3DotSolidEdge(
        const std::vector<const V3TaskNode*>& nodes, const V3DotEdge& edge, const FormalGraphLayout& layout)
    {
        if (edge.first >= nodes.size() || edge.second >= nodes.size()) {
            return false;
        }
        return IsV3DotSameLane(nodes, edge, layout);
    }

    std::string MakeV3DotSolidEdgeGroupKey(
        const std::vector<const V3TaskNode*>& nodes, const V3DotEdge& edge, const FormalGraphLayout& layout)
    {
        const auto laneIter = (edge.first < nodes.size()) ? layout.nodeLayoutByPtr.find(nodes[edge.first]) :
                                                            layout.nodeLayoutByPtr.end();
        const auto laneLayoutIter = (laneIter == layout.nodeLayoutByPtr.end()) ?
                                        layout.laneLayoutById.end() :
                                        layout.laneLayoutById.find(laneIter->second.laneId);
        if (laneLayoutIter != layout.laneLayoutById.end()) {
            return "queue_" + MakeGenericLaneGroup(laneLayoutIter->second.laneKey);
        }
        return "queue_unknown";
    }

    void EmitV3DotSolidEdgeAttrs(std::ostringstream& os)
    {
        os << " [constraint=true, color=\"" << V3_DOT_SOLID_EDGE_COLOR << "\", penwidth=" << V3_DOT_SOLID_EDGE_PENWIDTH
           << ", arrowhead=normal, arrowsize=" << V3_DOT_EDGE_ARROWSIZE << "]";
    }

    void EmitV3DotDashedEdgeAttrs(std::ostringstream& os)
    {
        os << " [constraint=false, color=\"" << V3_DOT_DASHED_EDGE_COLOR
           << "\", penwidth=" << V3_DOT_DASHED_EDGE_PENWIDTH
           << ", arrowhead=normal, arrowsize=" << V3_DOT_EDGE_ARROWSIZE << ", style=dashed]";
    }

    void EmitV3DotSolidChain(std::ostringstream& os, const std::vector<size_t>& chain, const std::string& nodePrefix)
    {
        if (chain.size() < 2U) {
            return;
        }

        os << "  " << nodePrefix << chain.front();
        for (size_t index = 1U; index < chain.size(); ++index) {
            os << " -> " << nodePrefix << chain[index];
        }
        EmitV3DotSolidEdgeAttrs(os);
        os << ";\n";
    }

    void EmitV3DotSolidEdgeGroup(std::ostringstream& os, const V3DotEdgeList& edges, const std::string& nodePrefix)
    {
        std::map<size_t, std::vector<size_t>> childrenByNode;
        std::map<size_t, size_t> indegreeByNode;
        std::map<size_t, size_t> outdegreeByNode;
        V3DotEdgeSet pendingEdges;
        for (const V3DotEdge& edge : edges) {
            childrenByNode[edge.first].push_back(edge.second);
            ++outdegreeByNode[edge.first];
            ++indegreeByNode[edge.second];
            pendingEdges.insert(edge);
        }
        for (auto& item : childrenByNode) {
            std::sort(item.second.begin(), item.second.end());
        }

        auto emitFromEdge = [&](const V3DotEdge& startEdge) {
            std::vector<size_t> chain;
            chain.push_back(startEdge.first);
            chain.push_back(startEdge.second);
            pendingEdges.erase(startEdge);

            size_t curr = startEdge.second;
            while (outdegreeByNode[curr] == 1U && indegreeByNode[curr] == 1U) {
                const size_t next = childrenByNode[curr].front();
                const V3DotEdge nextEdge(curr, next);
                if (pendingEdges.count(nextEdge) == 0) {
                    break;
                }
                chain.push_back(next);
                pendingEdges.erase(nextEdge);
                curr = next;
            }
            EmitV3DotSolidChain(os, chain, nodePrefix);
        };

        for (const V3DotEdge& edge : edges) {
            if (pendingEdges.count(edge) == 0) {
                continue;
            }
            if (indegreeByNode[edge.first] != 1U) {
                emitFromEdge(edge);
            }
        }

        while (!pendingEdges.empty()) {
            emitFromEdge(*pendingEdges.begin());
        }
    }

    void EmitV3DotDependencyEdges(
        std::ostringstream& os, const V3DotEdgeSet& edgeIndexes, const std::vector<const V3TaskNode*>& nodes,
        const FormalGraphLayout& layout, const std::string& nodePrefix)
    {
        V3DotEdgeGroupMap solidEdgesByGroup;
        V3DotEdgeList dashedEdges;
        for (const auto& edge : edgeIndexes) {
            if (IsV3DotSolidEdge(nodes, edge, layout)) {
                solidEdgesByGroup[MakeV3DotSolidEdgeGroupKey(nodes, edge, layout)].push_back(edge);
            } else {
                dashedEdges.push_back(edge);
            }
        }

        os << "\n  // Same queue DAG edges are emitted as solid chains.\n";
        for (const auto& edgeGroup : solidEdgesByGroup) {
            os << "  // " << edgeGroup.first << "\n";
            EmitV3DotSolidEdgeGroup(os, edgeGroup.second, nodePrefix);
        }

        os << "\n  // Other real DAG edges are shown as dashed semantic dependencies.\n";
        for (const auto& edge : dashedEdges) {
            os << "  " << nodePrefix << edge.first << " -> " << nodePrefix << edge.second;
            EmitV3DotDashedEdgeAttrs(os);
            os << ";\n";
        }
    }

    // 读取间距环境变量；未设置或非法时返回 fallback。
    double ReadDotGapEnv(const char* name, double fallback)
    {
        const char* text = std::getenv(name);
        if (text == nullptr || text[0] == '\0') {
            return fallback;
        }
        char* end = nullptr;
        const double value = std::strtod(text, &end);
        if (end == text || !(value > 0.0)) {
            HCCL_VM_WARN("[GraphvizDot][v3] invalid {} value '{}', fallback to {}", name, text, fallback);
            return fallback;
        }
        return value;
    }

    // 按标签实际尺寸决定间距：默认取 max(基准间距, 标签所需)，环境变量可直接覆盖。
    // 这样“图很大时节点标签更长”会自动加大行距/列距，不再需要手工注释/反注释常量。
    void ApplyAdaptiveDotGaps(
        FormalGraphLayout& layout, const std::vector<const V3TaskNode*>& nodes, const V3CommNameMap& commNames)
    {
        size_t maxLines = 1U;
        std::vector<size_t> lineCharCounts;
        for (const V3TaskNode* node : nodes) {
            const std::string label = MakeV3GraphvizNodeLabel(node, commNames);
            size_t lineCount = 1U;
            size_t currentChars = 0U;
            for (const char ch : label) {
                if (ch == '\n') {
                    lineCharCounts.push_back(currentChars);
                    currentChars = 0U;
                    ++lineCount;
                    continue;
                }
                ++currentChars;
            }
            lineCharCounts.push_back(currentChars);
            maxLines = std::max(maxLines, lineCount);
        }

        // 宽度取 P99 而不是最大值：个别超长行（整段地址）不应把每列都撑到几千点。
        size_t typicalChars = 0U;
        if (!lineCharCounts.empty()) {
            std::sort(lineCharCounts.begin(), lineCharCounts.end());
            const size_t index
                = static_cast<size_t>(static_cast<double>(lineCharCounts.size() - 1U) * V3_DOT_CHAR_PERCENTILE);
            typicalChars = lineCharCounts[index];
        }

        const double labelRowGap = static_cast<double>(maxLines) * V3_DOT_LINE_HEIGHT + 8.0;
        const double labelColGap = static_cast<double>(typicalChars) * V3_DOT_CHAR_WIDTH + 16.0;
        layout.rowGap
            = ReadDotGapEnv(V3_DOT_ROW_GAP_ENV, std::min(std::max(V3_DOT_ROW_GAP, labelRowGap), V3_DOT_ROW_GAP_MAX));
        layout.colGap
            = ReadDotGapEnv(V3_DOT_COL_GAP_ENV, std::min(std::max(V3_DOT_COL_GAP, labelColGap), V3_DOT_COL_GAP_MAX));
    }

    std::string BuildV3GraphvizDot(const std::vector<const V3TaskNode*>& nodes)
    {
        const V3CommNameMap commNames = BuildV3CommNameMap();
        std::map<const V3TaskNode*, size_t> nodeIndexByPtr;
        for (size_t i = 0; i < nodes.size(); ++i) {
            nodeIndexByPtr[nodes[i]] = i;
        }
        FormalGraphLayout layout = BuildFormalGraphLayout(nodes);
        ApplyAdaptiveDotGaps(layout, nodes, commNames);

        V3DotEdgeSet edgeIndexes;
        for (const V3TaskNode* node : nodes) {
            const auto parentIter = nodeIndexByPtr.find(node);
            if (parentIter == nodeIndexByPtr.end() || node == nullptr) {
                continue;
            }

            for (const V3TaskNode* childNode : node->GetChildren()) {
                const auto childIter = nodeIndexByPtr.find(childNode);
                if (childIter == nodeIndexByPtr.end()) {
                    continue;
                }
                edgeIndexes.insert(std::make_pair(parentIter->second, childIter->second));
            }
        }

        std::ostringstream os;
        os << "digraph v3_task_graph {\n";
        os << "  // Coordinates come from the dump_v3 DAG lane/column layout. Render with neato -n2 to honor pos.\n";
        os << "  graph [layout=neato, label=\"v3 graph fixed-lane DAG\", labelloc=t, fontsize=20, "
           << "splines=ortho, overlap=false, outputorder=nodesfirst];\n";
        os << "  node [shape=box, style=\"rounded,filled\", fillcolor=\"#eef7ff\", fontname=\"Courier\", pin=true];\n";
        os << "  edge [fontname=\"Courier\", arrowhead=normal, arrowsize=" << V3_DOT_EDGE_ARROWSIZE << "];\n\n";
        for (size_t i = 0; i < nodes.size(); ++i) {
            const std::string group = MakeV3DotNodeGroup(nodes[i], layout);
            os << "  v3_" << i << " [label=\"" << EscapeGraphvizLabel(MakeV3GraphvizNodeLabel(nodes[i], commNames))
               << "\"";
            const auto pos = GetV3DotNodePosition(nodes[i], layout, i);
            os << std::fixed << std::setprecision(3) << ", pos=\"" << pos.first << "," << pos.second << "!\"";
            if (!group.empty()) {
                os << ", group=\"" << group << "\"";
            }
            os << "];\n";
        }

        EmitV3DotDependencyEdges(os, edgeIndexes, nodes, layout, "v3_");
        os << "}\n";
        return os.str();
    }

    std::string MakeDagGraphvizTimestamp()
    {
        const auto now = std::chrono::system_clock::now();
        const std::time_t nowTime = std::chrono::system_clock::to_time_t(now);
        std::tm localTime{};
        localtime_r(&nowTime, &localTime);

        char timeBuffer[32]{};
        (void)std::strftime(timeBuffer, sizeof(timeBuffer), "%Y%m%d%H%M%S", &localTime);
        return timeBuffer;
    }

    std::string ResolveDagGraphvizDumpDir()
    {
        const std::string rootPath = GetRootPath(DAG_GRAPHVIZ_DUMP_ANCHOR, 8);
        if (!rootPath.empty()) {
            return JoinPath(JoinPath(rootPath, DAG_GRAPHVIZ_DUMP_ANCHOR), DAG_GRAPHVIZ_DUMP_SUBDIR);
        }
        return "";
    }

    std::string MakeDagGraphvizDumpPath()
    {
        return JoinPath(ResolveDagGraphvizDumpDir(), "TaskGraph_" + MakeDagGraphvizTimestamp() + ".dot");
    }

} // namespace

HcclResult DumpDagGraphvizDot(const TaskGraphGeneratorV3::TaskNode* start, std::string* dumpPath)
{
    if (start == nullptr) {
        HCCL_VM_WARN("[TaskGraphGeneratorV3][GraphvizDot][v3] Skip DAG dot dump, start is null.");
        return HCCL_E_PTR;
    }

    const std::vector<const V3TaskNode*> v3BfsNodes = BfsGraphV3(start);
    const std::string outputDir = ResolveDagGraphvizDumpDir();
    HcclResult ret = EnsureDirectory(outputDir);
    if (ret != HCCL_SUCCESS) {
        HCCL_VM_WARN(
            "[TaskGraphGeneratorV3][GraphvizDot][v3] Failed to create dump dir: {}, ret={}", outputDir,
            static_cast<uint32_t>(ret));
        return ret;
    }

    const std::string path = MakeDagGraphvizDumpPath();
    std::ofstream out(path.c_str(), std::ios::out | std::ios::trunc);
    if (!out.is_open()) {
        HCCL_VM_WARN("[TaskGraphGeneratorV3][GraphvizDot][v3] Failed to open graph file: {}", path);
        return HCCL_E_INTERNAL;
    }

    out << BuildV3GraphvizDot(v3BfsNodes);
    out.close();
    if (!out) {
        HCCL_VM_WARN("[TaskGraphGeneratorV3][GraphvizDot][v3] Failed to write graph file: {}", path);
        return HCCL_E_INTERNAL;
    }

    if (dumpPath != nullptr) {
        *dumpPath = path;
    }
    HCCL_VM_INFO(
        "[TaskGraphGeneratorV3][GraphvizDot][v3] Graphviz DAG dumped, path={}, nodeCount={}", path, v3BfsNodes.size());
    return HCCL_SUCCESS;
}

} // namespace HcclSim
