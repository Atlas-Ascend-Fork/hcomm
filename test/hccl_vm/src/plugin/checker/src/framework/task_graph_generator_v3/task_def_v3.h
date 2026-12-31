/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CHECKER_TASK_GRAPH_GENERATOR_V3_TASK_DEF_V3_H
#define CHECKER_TASK_GRAPH_GENERATOR_V3_TASK_DEF_V3_H

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace HcclSim {
namespace TaskGraphGeneratorV3 {
    using NodeId = int32_t;
    using OperatorId = uint32_t;
    using RankId = uint32_t;
    using DeviceId = uint32_t;
    using CommId = uint64_t;
    using StreamId = uint32_t;
    using QueueId = uint32_t;
    using ChannelId = uint16_t; // for CCU mode

    constexpr NodeId MAIN_START_NODE_ID = -1;
    constexpr NodeId INVALID_NODE_ID = std::numeric_limits<NodeId>::min();
    constexpr OperatorId INVALID_OPERATOR_ID = std::numeric_limits<OperatorId>::max();
    constexpr size_t MAX_NODE_COUNT = static_cast<size_t>(std::numeric_limits<NodeId>::max());
    constexpr RankId INVALID_RANK_ID = std::numeric_limits<RankId>::max();
    constexpr DeviceId INVALID_DEVICE_ID = std::numeric_limits<DeviceId>::max();
    constexpr CommId INVALID_COMM_ID = std::numeric_limits<CommId>::max();
    constexpr StreamId INVALID_STREAM_ID = std::numeric_limits<StreamId>::max();
    constexpr QueueId INVALID_QUEUE_ID = std::numeric_limits<QueueId>::max();

    // AIV 展开节点 queueId 编码常量（MakeAivPosition/MakeUrmaPosition 的唯一口径，
    // 内存冲突的 FIFO 剪枝身份校验依赖同一组常量，禁止各处再自行定义副本）：
    //   core pipe   : blockId * AIV_PIPE_NUM + pipe      → 0 .. blockCount*3+2
    //   URMA channel: URMA_QUEUE_ID_FLAG | channelId     → 0x80000000 | (1..URMA_QUEUE_ID_MAX)
    // 两个命名空间不撞号；queueId 不编码 launch，launch 由 position.launchIdx 独立表达。
    constexpr uint32_t AIV_PIPE_NUM = 3U;
    constexpr uint32_t URMA_QUEUE_ID_FLAG = 0x80000000U;
    constexpr uint32_t URMA_QUEUE_ID_MAX = 0x0000FFFFU;
    constexpr ChannelId INVALID_CHANNEL_ID = std::numeric_limits<ChannelId>::max();
    constexpr uint32_t INVALID_DIE_ID = std::numeric_limits<uint32_t>::max();
    constexpr uint32_t INVALID_MISSION_ID = std::numeric_limits<uint32_t>::max();
    constexpr uint64_t INVALID_NOTIFY_ID = std::numeric_limits<uint64_t>::max();
    constexpr uint16_t INVALID_CCU_CKE = std::numeric_limits<uint16_t>::max();
    constexpr uint16_t INVALID_CCU_CKE_MASK = std::numeric_limits<uint16_t>::max();
    constexpr uint32_t CCU_SQE_ARGS_LEN = 13;

    extern uint64_t g_checkerAivUbBufferSize;
    extern uint64_t g_checkerAivCommInfoSize;

    enum class MemType : uint8_t {
        INPUT = 0,
        OUTPUT,
        CCL,
        AIV_UB,
        AIV_COMM,
        MS_CCU,
        // DFX 计数内存（卡死检测 head/tail/addOne 计数槽）：由业务按通信域分配，
        // 不属于算子的 input/output/CCL 数据面，仅承载 4 字节计数归约。
        SCRATCH,
        // 冲突检查内部的物理内存桶标记：INPUT/OUTPUT/CCL 三种逻辑视图按绝对地址统一归桶。
        // 仅用于冲突检查的 MemoryKey，不会写入 MemSlice.memType。
        PHYSICAL_GLOBAL,
        INVALID = UINT8_MAX,
    };

    inline const char* DescribeMemType(MemType memType)
    {
        switch (memType) {
            case MemType::INPUT:
                return "INPUT";
            case MemType::OUTPUT:
                return "OUTPUT";
            case MemType::CCL:
                return "CCL";
            case MemType::AIV_UB:
                return "AIV_UB";
            case MemType::AIV_COMM:
                return "AIV_COMM";
            case MemType::MS_CCU:
                return "MS_CCU";
            case MemType::SCRATCH:
                return "SCRATCH";
            case MemType::PHYSICAL_GLOBAL:
                return "PHYSICAL_GLOBAL";
            default:
                return "invalid";
        }
    }

    enum class BoundaryType : uint8_t { MAIN_GRAPH = 0, CCU_SUB_GRAPH, AIV_SUB_GRAPH, LOOP, INVALID = UINT8_MAX };

    enum class TaskType : uint8_t {
        TRANS_MEM = 0,
        BATCH_TRANS_MEM,
        REDUCE,
        BATCH_REDUCE,
        // 只表示同步方向。TaskEvent 使用事件代次，AICPU / CCU Notify 使用各自的通知资源。
        RECORD,
        WAIT,
        CCU_GRAPH,
        AIV_GRAPH,
        AIV_SET_FLAG,
        AIV_WAIT_FLAG,
        AIV_PIPE_BARRIER,
        AIV_SYNC_ALL,
        AIV_SEND_FLAG,
        AIV_RECV_FLAG,
        START,
        END,
        SYNC_STREAM,
        // 模型仅生成启动任务对，执行流完成后通过普通 Notify 唤醒触发流。
        MODEL_EXEC_START,
        MODEL_EXEC_START_SUB,
        // AIV 直驱 URMA：WriteValueNbi 的内联写值（只写 dst，无源内存）。
        AIV_URMA_TRANS_VALUE,
        AIV_URMA_COMMIT_START,
        AIV_URMA_COMMIT_END,
        AIV_URMA_DRAIN_START,
        AIV_URMA_DRAIN_END,
        INVALID = UINT8_MAX
    };

    enum class ProtocolType : uint8_t { SDMA = 0, RDMA, CCU, INVALID = UINT8_MAX };

    struct TaskPosition {
        OperatorId operatorId{INVALID_OPERATOR_ID};
        // 通信域名不再逐节点存储（每节点省 ~32B）；需要时由 commId 经
        // StorageManager::GetCommNameById(commId) 解析（加载阶段已缓存，只读）。
        uint32_t opIter{0};
        CommId commId{INVALID_COMM_ID};
        DeviceId deviceId{INVALID_DEVICE_ID};
        RankId rankId{INVALID_RANK_ID};
        StreamId streamId{INVALID_STREAM_ID};
        // Sourced from opDetails.streamId; may differ from streamId for slave tasks.
        StreamId mainStreamId{INVALID_STREAM_ID};
        QueueId queueId{INVALID_QUEUE_ID};
        uint64_t launchIdx{std::numeric_limits<uint64_t>::max()};
        uint32_t blockId{std::numeric_limits<uint32_t>::max()};
        uint32_t pipe{std::numeric_limits<uint32_t>::max()};
        uint32_t taskId{std::numeric_limits<uint32_t>::max()};
        bool isAivSendRecv{false};
        uint64_t commHash{std::numeric_limits<uint64_t>::max()};
    };

    using TaskLocation = TaskPosition;

    struct MemSlice {
        DeviceId deviceId{INVALID_DEVICE_ID};
        RankId rankId{INVALID_RANK_ID};
        MemType memType{MemType::INVALID};
        uint64_t offset{0};
        uint64_t len{0};
        uint64_t rawAddr{0};

        // 绝对地址身份：rawAddr 非零视为具备绝对地址。
        inline bool HasAbsoluteAddress() const { return rawAddr != 0; }
        inline uint64_t AbsoluteBegin() const { return rawAddr; }
        inline uint64_t AbsoluteEnd() const { return rawAddr + len; }

        // CCU MS 使用独立槽位地址空间，生产端仅提供 offset，0 号槽位合法。
        // 其余切片必须携带绝对地址，不能用逻辑偏移掩盖全局地址缺失。
        inline bool HasMemoryAddress() const { return memType == MemType::MS_CCU || HasAbsoluteAddress(); }
        inline uint64_t MemoryBegin() const { return memType == MemType::MS_CCU ? offset : rawAddr; }
        inline uint64_t MemoryEnd() const { return MemoryBegin() + len; }
    };

    // 全局物理内存（INPUT/OUTPUT/CCL/SCRATCH）：同一设备上多种逻辑视图可能互为别名（inplace），
    // 冲突/别名判定必须按绝对地址归桶；SCRATCH（DFX 计数槽）同为设备物理内存，按绝对地址归桶后
    // 与 CCL 缓冲区天然不重叠，避免计数偏移与 CCL 偏移互相别名。
    // MS_CCU/AIV_UB/AIV_COMM 属于独立地址空间，维持逻辑身份。
    inline bool IsGlobalPhysicalMemoryType(MemType memType)
    {
        return memType == MemType::INPUT || memType == MemType::OUTPUT || memType == MemType::CCL
               || memType == MemType::SCRATCH;
    }

    // 两个切片的物理区间是否完全相同（inplace src==dst 的判定依据）。
    inline bool ArePhysicalRangesEqual(const MemSlice& lhs, const MemSlice& rhs)
    {
        return lhs.HasAbsoluteAddress() && rhs.HasAbsoluteAddress() && lhs.deviceId == rhs.deviceId
               && lhs.AbsoluteBegin() == rhs.AbsoluteBegin() && lhs.len == rhs.len;
    }

    // 两个切片的物理区间是否相交（任一方无物理身份时返回 false；全局切片缺失地址由边界校验报错）。
    // 前提：rawAddr + len 无溢出；该前提由切片边界校验（CheckSingleSlice）在比较前先行保证。
    inline bool DoPhysicalRangesOverlap(const MemSlice& lhs, const MemSlice& rhs)
    {
        return lhs.HasAbsoluteAddress() && rhs.HasAbsoluteAddress() && lhs.deviceId == rhs.deviceId
               && lhs.AbsoluteBegin() < rhs.AbsoluteEnd() && rhs.AbsoluteBegin() < lhs.AbsoluteEnd();
    }

    struct AivPipeEvent {
        uint32_t srcPipe{std::numeric_limits<uint32_t>::max()};
        uint32_t dstPipe{std::numeric_limits<uint32_t>::max()};
        int32_t eventId{0};
    };

    struct AivFlagSync {
        DeviceId flagOwnerDevice{INVALID_DEVICE_ID};
        uint64_t commInfoOffset{0};
        int32_t value{0};
        // 通知槽宽度：旧 AIV 为 4B/128B 同步格，AIV URMA 的 notify 槽是 8B。
        uint32_t width{4U};
        // 等待成功后是否把该通知槽写回 0（消费通知）。仅同步语义，不产生数据搬运节点。
        bool clearAfter{false};
    };

    struct AivFlagCellKey {
        // 64 位字段前置，消除 bool 后的对齐空洞；比较字段顺序保持不变。
        uint64_t commHash{0};
        uint64_t scopeIndex{0};
        uint64_t commInfoOffset{0};
        DeviceId flagOwnerDevice{INVALID_DEVICE_ID};
        bool isSendRecv{false};

        bool operator<(const AivFlagCellKey& rhs) const
        {
            return std::tie(isSendRecv, commHash, scopeIndex, flagOwnerDevice, commInfoOffset)
                   < std::tie(rhs.isSendRecv, rhs.commHash, rhs.scopeIndex, rhs.flagOwnerDevice, rhs.commInfoOffset);
        }
    };

    inline AivFlagCellKey
    MakeAivFlagCellKey(const TaskPosition& position, DeviceId flagOwnerDevice, uint64_t commInfoOffset)
    {
        if (position.isAivSendRecv) {
            // 配对后的 opIter 由两端共享，各 rank 的本地 launchIdx 可以不同。
            return {position.commHash, position.opIter, commInfoOffset, flagOwnerDevice, true};
        }
        return {position.commHash, position.opIter, commInfoOffset, flagOwnerDevice, false};
    }

    struct AivBarrierInfo {
        uint32_t pipeType{std::numeric_limits<uint32_t>::max()};
        bool merged{false};
        std::vector<NodeId> memberNodeIds;
        std::vector<uint32_t> memberTaskIds;
        std::vector<uint32_t> memberPipes;
    };

    struct AivSyncAllInfo {
        uint32_t syncRound{std::numeric_limits<uint32_t>::max()};
        bool merged{false};
        std::vector<NodeId> memberNodeIds;
        std::vector<uint32_t> memberTaskIds;
        std::vector<uint32_t> memberPipes;
    };

    struct AicpuNotify {
        DeviceId recordDeviceId{INVALID_DEVICE_ID};
        DeviceId waitDeviceId{INVALID_DEVICE_ID};
        uint64_t notifyId{INVALID_NOTIFY_ID};
    };

    struct CcuNotify {
        ChannelId channelId{INVALID_CHANNEL_ID};
        DeviceId recordDeviceId{INVALID_DEVICE_ID};
        DeviceId waitDeviceId{INVALID_DEVICE_ID};
        uint32_t dieId{INVALID_DIE_ID};
        uint16_t ckeId{INVALID_CCU_CKE};
        uint16_t ckeMask{INVALID_CCU_CKE_MASK};
    };

    struct CcuSqeParam {
        uint8_t dieId{0};
        uint8_t missionId{0};
        uint16_t timeout{0};
        uint32_t instStartId{0};
        uint32_t instCnt{0};
        uint32_t key{0};
        uint32_t argSize{0};
        std::array<uint64_t, CCU_SQE_ARGS_LEN> args{};
    };

    struct CcuSubGraphDesc {
        CommId commId{INVALID_COMM_ID};
        DeviceId deviceId{INVALID_DEVICE_ID};
        std::vector<std::vector<CcuSqeParam>> ccuParams;
    };

    struct CcuRegisterSnapshot {
        std::map<uint16_t, uint64_t> xn;
        std::map<uint16_t, uint64_t> gsa;
        std::map<uint16_t, uint16_t> cke;
    };

    struct CcuTraceInfo {
        bool valid{false};
        std::string opName;
        std::string nodeRole;
        uint32_t instrId{0};
        TaskPosition position;
        TaskLocation taskLoc;
        QueueId queueId{INVALID_QUEUE_ID};
        uint32_t dieId{INVALID_DIE_ID};
        uint32_t missionId{INVALID_MISSION_ID};
        CcuRegisterSnapshot registerState;
        // loop start 节点的专属元数据
        uint16_t loopInstrIdStart{UINT16_MAX};
        uint16_t loopInstrIdEnd{UINT16_MAX};
        uint64_t loopCnt{UINT64_MAX};
        uint64_t loopExpandCnt{UINT64_MAX};
        NodeId loopEndNodeId{INVALID_NODE_ID};
        // loop 体内节点：所属 loop start 的 nodeId（INVALID_NODE_ID 表示不在 loop 内）
        NodeId loopStartNodeId{INVALID_NODE_ID};
    };

    class TaskEvent;

    class TaskNode {
    public:
        explicit TaskNode(TaskType type) : type_(type) {}
        TaskNode(TaskType type, const TaskPosition& position) : type_(type), loc_(position) {}
        virtual ~TaskNode() = default;

        TaskNode(TaskNode&&) = default;
        TaskNode& operator=(TaskNode&&) = default;
        TaskNode(const TaskNode&) = delete;
        TaskNode& operator=(const TaskNode&) = delete;

        virtual std::string Describe() const = 0;
        virtual std::string DescribeShort() const { return Describe(); }
        // Event 和 Notify 共用 RECORD / WAIT。只有 TaskEvent 返回自身，避免反复做 RTTI 查询。
        virtual const TaskEvent* AsEvent() const { return nullptr; }

        TaskType GetType() const { return type_; }
        OperatorId GetOperatorId() const { return operatorId_; }
        void SetOperatorId(OperatorId operatorId)
        {
            operatorId_ = operatorId;
            loc_.operatorId = operatorId;
        }
        NodeId GetNodeId() const { return nodeId_; }
        void SetNodeId(NodeId id) { nodeId_ = id; }

        const TaskPosition& GetPosition() const { return loc_; }
        void SetPosition(const TaskPosition& position)
        {
            loc_ = position;
            operatorId_ = position.operatorId;
            if (ccuTrace_ != nullptr && ccuTrace_->valid) {
                ccuTrace_->position = position;
                ccuTrace_->taskLoc = position;
                ccuTrace_->queueId = position.queueId;
            }
        }
        const TaskLocation& GetLocation() const { return loc_; }
        void SetLocation(const TaskLocation& location) { SetPosition(location); }
        bool HasCcuTrace() const { return ccuTrace_ != nullptr && ccuTrace_->valid; }
        const CcuTraceInfo& GetCcuTrace() const
        {
            // 未 Set/Clear 后的空态：返回静态默认实例，保持"可取空值"的既有语义。
            static const CcuTraceInfo kEmptyTrace{};
            return ccuTrace_ != nullptr ? *ccuTrace_ : kEmptyTrace;
        }
        void SetCcuTrace(CcuTraceInfo trace)
        {
            if (trace.position.rankId == INVALID_RANK_ID && trace.taskLoc.rankId != INVALID_RANK_ID) {
                trace.position = trace.taskLoc;
            }
            if (trace.taskLoc.rankId == INVALID_RANK_ID && trace.position.rankId != INVALID_RANK_ID) {
                trace.taskLoc = trace.position;
            }
            if (trace.position.queueId == INVALID_QUEUE_ID && trace.queueId != INVALID_QUEUE_ID) {
                trace.position.queueId = trace.queueId;
            }
            if (trace.taskLoc.queueId == INVALID_QUEUE_ID && trace.queueId != INVALID_QUEUE_ID) {
                trace.taskLoc.queueId = trace.queueId;
            }
            if (trace.queueId == INVALID_QUEUE_ID) {
                trace.queueId = trace.position.queueId;
            }
            if (trace.position.queueId == INVALID_QUEUE_ID) {
                trace.position.queueId = trace.taskLoc.queueId;
            }
            if (trace.taskLoc.queueId == INVALID_QUEUE_ID) {
                trace.taskLoc.queueId = trace.position.queueId;
            }
            if (ccuTrace_ == nullptr) {
                ccuTrace_ = std::make_unique<CcuTraceInfo>();
            }
            *ccuTrace_ = std::move(trace);
        }
        void ClearCcuTrace() { ccuTrace_.reset(); }

        const std::vector<TaskNode*>& GetParents() const { return parents_; }
        const std::vector<TaskNode*>& GetChildren() const { return children_; }
        bool AddParent(TaskNode* parentNode);
        bool AddChild(TaskNode* childNode);
        bool RemoveParent(const TaskNode* parentNode);
        bool RemoveChild(const TaskNode* childNode);

    protected:
        TaskType type_{TaskType::INVALID};
        OperatorId operatorId_{INVALID_OPERATOR_ID};
        NodeId nodeId_{INVALID_NODE_ID};
        TaskPosition loc_;
        // M4 惰性分配：CcuTraceInfo 约 424B，绝大多数节点（非 CCU loop）用不到，
        // 内嵌是全量节点的常驻内存死重；仅 SetCcuTrace 时分配。HasCcuTrace/GetCcuTrace/
        // ClearCcuTrace/SetPosition 同步的可观测语义与内嵌版逐位一致（裁判 UT 钉死）。
        std::unique_ptr<CcuTraceInfo> ccuTrace_;

    private:
        std::vector<TaskNode*> parents_;
        std::vector<TaskNode*> children_;
    };

    class TaskTransMem : public TaskNode {
    public:
        TaskTransMem(const MemSlice& src, const MemSlice& dst, ProtocolType protocol = ProtocolType::INVALID)
            : TaskNode(TaskType::TRANS_MEM),
              src_(src),
              dst_(dst),
              protocol_(protocol)
        {}

        ~TaskTransMem() override = default;
        std::string Describe() const override;
        std::string DescribeShort() const override;

        const MemSlice& GetSrc() const { return src_; }
        const MemSlice& GetDst() const { return dst_; }
        ProtocolType GetProtocol() const { return protocol_; }

    private:
        MemSlice src_;
        MemSlice dst_;
        ProtocolType protocol_{ProtocolType::INVALID};
    };

    class TaskBatchTransMem : public TaskNode {
    public:
        explicit TaskBatchTransMem(ProtocolType protocol = ProtocolType::INVALID)
            : TaskNode(TaskType::BATCH_TRANS_MEM),
              protocol_(protocol)
        {}

        ~TaskBatchTransMem() override = default;
        std::string Describe() const override;
        std::string DescribeShort() const override;

        const std::vector<MemSlice>& GetSrcs() const { return srcs_; }
        const std::vector<MemSlice>& GetDsts() const { return dsts_; }
        const std::vector<MemSlice>& GetMergedSrcs() const { return mergedSrcs_; }
        const std::vector<MemSlice>& GetMergedDsts() const { return mergedDsts_; }
        void AddSrcMemSlice(const MemSlice& slice) { srcs_.push_back(slice); }
        void AddDstMemSlice(const MemSlice& slice) { dsts_.push_back(slice); }
        void AddMergedSrcMemSlice(const MemSlice& slice) { mergedSrcs_.push_back(slice); }
        void AddMergedDstMemSlice(const MemSlice& slice) { mergedDsts_.push_back(slice); }
        void SetSrcMemSlices(const std::vector<MemSlice>& srcs) { srcs_ = srcs; }
        void SetSrcMemSlices(std::vector<MemSlice>&& srcs) { srcs_ = std::move(srcs); }
        void SetDstMemSlices(const std::vector<MemSlice>& dsts) { dsts_ = dsts; }
        void SetDstMemSlices(std::vector<MemSlice>&& dsts) { dsts_ = std::move(dsts); }
        void SetMergedSrcMemSlices(const std::vector<MemSlice>& mergedSrcs) { mergedSrcs_ = mergedSrcs; }
        void SetMergedSrcMemSlices(std::vector<MemSlice>&& mergedSrcs) { mergedSrcs_ = std::move(mergedSrcs); }
        void SetMergedDstMemSlices(const std::vector<MemSlice>& mergedDsts) { mergedDsts_ = mergedDsts; }
        void SetMergedDstMemSlices(std::vector<MemSlice>&& mergedDsts) { mergedDsts_ = std::move(mergedDsts); }
        ProtocolType GetProtocol() const { return protocol_; }

    private:
        std::vector<MemSlice> srcs_{};
        std::vector<MemSlice> dsts_{};
        std::vector<MemSlice> mergedSrcs_{};
        std::vector<MemSlice> mergedDsts_{};
        ProtocolType protocol_{ProtocolType::INVALID};
    };

    class TaskReduce : public TaskNode {
    public:
        TaskReduce(
            const MemSlice& src, const MemSlice& dst, uint8_t dataType, uint8_t reduceOp,
            ProtocolType protocol = ProtocolType::INVALID)
            : TaskNode(TaskType::REDUCE),
              srcs_{src},
              dst_(dst),
              dataType_(dataType),
              reduceOp_(reduceOp),
              protocol_(protocol)
        {}
        TaskReduce(
            const std::vector<MemSlice>& srcs, const MemSlice& dst, uint8_t dataType, uint8_t reduceOp,
            ProtocolType protocol = ProtocolType::INVALID)
            : TaskNode(TaskType::REDUCE),
              srcs_(srcs),
              dst_(dst),
              dataType_(dataType),
              reduceOp_(reduceOp),
              protocol_(protocol)
        {}

        ~TaskReduce() override = default;
        std::string Describe() const override;
        std::string DescribeShort() const override;

        const MemSlice& GetSrc() const
        {
            if (!srcs_.empty()) {
                return srcs_.front();
            }
            static const MemSlice empty{};
            return empty;
        }
        const std::vector<MemSlice>& GetSrcs() const { return srcs_; }
        const MemSlice& GetDst() const { return dst_; }
        uint8_t GetDataType() const { return dataType_; }
        uint8_t GetReduceOp() const { return reduceOp_; }
        ProtocolType GetProtocol() const { return protocol_; }

    private:
        std::vector<MemSlice> srcs_;
        MemSlice dst_;
        uint8_t dataType_{0};
        uint8_t reduceOp_{0};
        ProtocolType protocol_{ProtocolType::INVALID};
    };

    enum class BatchReduceOperandOrder : uint8_t {
        UNKNOWN = 0,
        // CCU 本地多 MS 归约：msId[0] 是累积目标，msId[1..] 按槽序参与归约。
        CCU_MS_SLOT_SEQUENTIAL,
    };

    class TaskBatchReduce : public TaskNode {
    public:
        TaskBatchReduce(uint8_t dataType, uint8_t reduceOp, ProtocolType protocol = ProtocolType::INVALID)
            : TaskNode(TaskType::BATCH_REDUCE),
              dataType_(dataType),
              reduceOp_(reduceOp),
              protocol_(protocol)
        {}

        ~TaskBatchReduce() override = default;
        std::string Describe() const override;
        std::string DescribeShort() const override;

        const std::vector<std::vector<MemSlice>>& GetSrcs() const { return srcs_; }
        const std::vector<MemSlice>& GetDsts() const { return dsts_; }
        const std::vector<std::vector<MemSlice>>& GetMergedSrcs() const { return mergedSrcs_; }
        const std::vector<MemSlice>& GetMergedDsts() const { return mergedDsts_; }
        void AddSrcMemSlice(const std::vector<MemSlice>& slices) { srcs_.push_back(slices); }
        void AddDstMemSlice(const MemSlice& slice) { dsts_.push_back(slice); }
        void AddMergedSrcMemSlice(const std::vector<MemSlice>& slices) { mergedSrcs_.push_back(slices); }
        void AddMergedDstMemSlice(const MemSlice& slice) { mergedDsts_.push_back(slice); }
        void SetSrcMemSlices(const std::vector<std::vector<MemSlice>>& srcs) { srcs_ = srcs; }
        void SetSrcMemSlices(std::vector<std::vector<MemSlice>>&& srcs) { srcs_ = std::move(srcs); }
        void SetDstMemSlices(const std::vector<MemSlice>& dsts) { dsts_ = dsts; }
        void SetDstMemSlices(std::vector<MemSlice>&& dsts) { dsts_ = std::move(dsts); }
        void SetMergedSrcMemSlices(const std::vector<std::vector<MemSlice>>& mergedSrcs) { mergedSrcs_ = mergedSrcs; }
        void SetMergedSrcMemSlices(std::vector<std::vector<MemSlice>>&& mergedSrcs)
        {
            mergedSrcs_ = std::move(mergedSrcs);
        }
        void SetMergedDstMemSlices(const std::vector<MemSlice>& mergedDsts) { mergedDsts_ = mergedDsts; }
        void SetMergedDstMemSlices(std::vector<MemSlice>&& mergedDsts) { mergedDsts_ = std::move(mergedDsts); }
        uint8_t GetDataType() const { return dataType_; }
        uint8_t GetReduceOp() const { return reduceOp_; }
        ProtocolType GetProtocol() const { return protocol_; }
        BatchReduceOperandOrder GetOperandOrder() const { return operandOrder_; }
        void SetOperandOrder(BatchReduceOperandOrder order) { operandOrder_ = order; }
        bool HasValidCcuMsSlotSequentialShape(DeviceId deviceId) const;

    private:
        std::vector<std::vector<MemSlice>> srcs_{};
        std::vector<MemSlice> dsts_{};
        std::vector<std::vector<MemSlice>> mergedSrcs_{};
        std::vector<MemSlice> mergedDsts_{};
        uint8_t dataType_{0};
        uint8_t reduceOp_{0};
        ProtocolType protocol_{ProtocolType::INVALID};
        BatchReduceOperandOrder operandOrder_{BatchReduceOperandOrder::UNKNOWN};
    };

    class TaskRecordAICPU : public TaskNode {
    public:
        explicit TaskRecordAICPU(const AicpuNotify& notify, ProtocolType protocol = ProtocolType::INVALID)
            : TaskNode(TaskType::RECORD),
              notify_(notify),
              protocol_(protocol)
        {}

        ~TaskRecordAICPU() override = default;
        std::string Describe() const override;

        const AicpuNotify& GetNotify() const { return notify_; }
        ProtocolType GetProtocol() const { return protocol_; }

    private:
        AicpuNotify notify_;
        ProtocolType protocol_{ProtocolType::INVALID};
    };

    class TaskWaitAICPU : public TaskNode {
    public:
        explicit TaskWaitAICPU(const AicpuNotify& notify, ProtocolType protocol = ProtocolType::INVALID)
            : TaskNode(TaskType::WAIT),
              notify_(notify),
              protocol_(protocol)
        {}

        ~TaskWaitAICPU() override = default;
        std::string Describe() const override;

        const AicpuNotify& GetNotify() const { return notify_; }
        ProtocolType GetProtocol() const { return protocol_; }

    private:
        AicpuNotify notify_;
        ProtocolType protocol_{ProtocolType::INVALID};
    };

    class TaskRecordCCU : public TaskNode {
    public:
        explicit TaskRecordCCU(const CcuNotify& notify, ProtocolType protocol = ProtocolType::INVALID)
            : TaskNode(TaskType::RECORD),
              notify_(notify),
              protocol_(protocol)
        {}

        ~TaskRecordCCU() override = default;
        std::string Describe() const override;

        const CcuNotify& GetNotify() const { return notify_; }
        ProtocolType GetProtocol() const { return protocol_; }

    private:
        CcuNotify notify_;
        ProtocolType protocol_{ProtocolType::INVALID};
    };

    class TaskWaitCCU : public TaskNode {
    public:
        explicit TaskWaitCCU(const CcuNotify& notify, ProtocolType protocol = ProtocolType::INVALID)
            : TaskNode(TaskType::WAIT),
              notify_(notify),
              protocol_(protocol)
        {}

        ~TaskWaitCCU() override = default;
        std::string Describe() const override;

        const CcuNotify& GetNotify() const { return notify_; }
        ProtocolType GetProtocol() const { return protocol_; }

    private:
        CcuNotify notify_;
        ProtocolType protocol_{ProtocolType::INVALID};
    };

    class TaskCcuGraph : public TaskNode {
    public:
        explicit TaskCcuGraph(const CcuSubGraphDesc& ccuDesc) : TaskNode(TaskType::CCU_GRAPH), ccuDesc_(ccuDesc) {}
        explicit TaskCcuGraph(CcuSubGraphDesc&& ccuDesc) : TaskNode(TaskType::CCU_GRAPH), ccuDesc_(std::move(ccuDesc))
        {}

        ~TaskCcuGraph() override = default;
        std::string Describe() const override;

        const CcuSubGraphDesc& GetCcuDesc() const { return ccuDesc_; }
        size_t GetQueueNum() const { return ccuDesc_.ccuParams.size(); }
        CommId GetCommId() const { return ccuDesc_.commId; }
        DeviceId GetDeviceId() const { return ccuDesc_.deviceId; }

        void AddCcuParam(size_t queueId, const CcuSqeParam& param)
        {
            if (ccuDesc_.ccuParams.size() <= queueId) {
                ccuDesc_.ccuParams.resize(queueId + 1);
            }
            ccuDesc_.ccuParams[queueId].push_back(param);
        }

        bool IsValidQueue(size_t queueId) const { return queueId < ccuDesc_.ccuParams.size(); }

        uint32_t GetMissionEndInstrId(size_t queueId) const
        {
            if (!IsValidQueue(queueId) || ccuDesc_.ccuParams[queueId].empty()) {
                return 0;
            }
            const auto& lastParam = ccuDesc_.ccuParams[queueId].back();
            return lastParam.instStartId + lastParam.instCnt;
        }

        uint32_t GetDieId(size_t queueId) const
        {
            if (!IsValidQueue(queueId) || ccuDesc_.ccuParams[queueId].empty()) {
                return INVALID_DIE_ID;
            }
            return ccuDesc_.ccuParams[queueId][0].dieId;
        }

        uint64_t GetSqeArg(size_t queueId, size_t sqeIndex, size_t sqeArgsId) const
        {
            if (!IsValidQueue(queueId) || sqeArgsId >= CCU_SQE_ARGS_LEN
                || sqeIndex >= ccuDesc_.ccuParams[queueId].size()) {
                return 0;
            }
            return ccuDesc_.ccuParams[queueId][sqeIndex].args[sqeArgsId];
        }

    private:
        CcuSubGraphDesc ccuDesc_;
    };

    class TaskAivGraph : public TaskNode {
    public:
        TaskAivGraph(DeviceId deviceId, uint64_t launchIdx, uint64_t hostStreamId)
            : TaskNode(TaskType::AIV_GRAPH),
              deviceId_(deviceId),
              launchIdx_(launchIdx),
              hostStreamId_(hostStreamId)
        {}
        ~TaskAivGraph() override = default;
        std::string Describe() const override;
        std::string DescribeShort() const override;

        DeviceId GetDeviceId() const { return deviceId_; }
        uint64_t GetLaunchIdx() const { return launchIdx_; }
        uint64_t GetHostStreamId() const { return hostStreamId_; }

    private:
        DeviceId deviceId_{INVALID_DEVICE_ID};
        uint64_t launchIdx_{0};
        uint64_t hostStreamId_{0};
    };

    class TaskAivSetFlag : public TaskNode {
    public:
        explicit TaskAivSetFlag(const AivPipeEvent& event) : TaskNode(TaskType::AIV_SET_FLAG), event_(event) {}
        ~TaskAivSetFlag() override = default;
        std::string Describe() const override;
        std::string DescribeShort() const override;
        const AivPipeEvent& GetEvent() const { return event_; }

    private:
        AivPipeEvent event_;
    };

    class TaskAivWaitFlag : public TaskNode {
    public:
        explicit TaskAivWaitFlag(const AivPipeEvent& event) : TaskNode(TaskType::AIV_WAIT_FLAG), event_(event) {}
        ~TaskAivWaitFlag() override = default;
        std::string Describe() const override;
        std::string DescribeShort() const override;
        const AivPipeEvent& GetEvent() const { return event_; }

    private:
        AivPipeEvent event_;
    };

    class TaskAivPipeBarrier : public TaskNode {
    public:
        explicit TaskAivPipeBarrier(AivBarrierInfo info) : TaskNode(TaskType::AIV_PIPE_BARRIER), info_(std::move(info))
        {}
        ~TaskAivPipeBarrier() override = default;
        std::string Describe() const override;
        std::string DescribeShort() const override;
        const AivBarrierInfo& GetInfo() const { return info_; }

    private:
        AivBarrierInfo info_;
    };

    // AIV 直驱 URMA：把 8B 内联值直接写进 dst（WriteValueNbi）。
    // 它没有源内存切片，冲突检查只登记写区间；若 dst 落在 notify 槽，
    // 由 flag 配对逻辑把它当作 RecvFlag 的生产者
    class TaskAivUrmaTransValue : public TaskNode {
    public:
        TaskAivUrmaTransValue(const MemSlice& dst, uint64_t value, uint32_t valueSize, RankId targetRank)
            : TaskNode(TaskType::AIV_URMA_TRANS_VALUE),
              dst_(dst),
              value_(value),
              valueSize_(valueSize),
              targetRank_(targetRank)
        {}
        ~TaskAivUrmaTransValue() override = default;

        std::string Describe() const override;
        std::string DescribeShort() const override;

        const MemSlice& GetDst() const { return dst_; }
        uint64_t GetValue() const { return value_; }
        uint32_t GetValueSize() const { return valueSize_; }
        RankId GetTargetRank() const { return targetRank_; }

    private:
        MemSlice dst_;
        uint64_t value_{0};
        uint32_t valueSize_{0};
        RankId targetRank_{INVALID_RANK_ID};
    };

    // 写 notify 槽的 URMA 值写（WriteValueNbi 落到 aivCommInfo 的 flag 区）只表达同步：
    //   - 内存冲突分析据此不把它登记为普通数据写；
    //   - 同步冲突分析据此把它当作该 flag cell 的生产者，与 TaskAivSendFlag 同构。
    // 判据集中在此处，避免两处各写一份 1MB~5MB 的区间常量。
    inline bool IsUrmaNotifySyncSlice(const MemSlice& dst)
    {
        constexpr uint64_t flag1Offset = 1ULL * 1024ULL * 1024ULL;
        constexpr uint64_t flag2Offset = 5ULL * 1024ULL * 1024ULL;
        return dst.memType == MemType::AIV_COMM && dst.offset >= flag1Offset && dst.offset < flag2Offset;
    }

    // Commit/Drain 的统一同步锚点：无源/目的数据切片，不表达数据搬运效果。
    class TaskAivUrmaBoundary : public TaskNode {
    public:
        TaskAivUrmaBoundary(TaskType type, uint64_t channelHandle) : TaskNode(type), channelHandle_(channelHandle) {}
        ~TaskAivUrmaBoundary() override = default;

        std::string Describe() const override;
        std::string DescribeShort() const override;

        uint64_t GetChannelHandle() const { return channelHandle_; }

    private:
        uint64_t channelHandle_{0};
    };

    class TaskAivSyncAll : public TaskNode {
    public:
        explicit TaskAivSyncAll(AivSyncAllInfo info) : TaskNode(TaskType::AIV_SYNC_ALL), info_(std::move(info)) {}
        ~TaskAivSyncAll() override = default;
        std::string Describe() const override;
        std::string DescribeShort() const override;
        const AivSyncAllInfo& GetInfo() const { return info_; }

    private:
        AivSyncAllInfo info_;
    };

    class TaskAivSendFlag : public TaskNode {
    public:
        explicit TaskAivSendFlag(const AivFlagSync& flag) : TaskNode(TaskType::AIV_SEND_FLAG), flag_(flag) {}
        ~TaskAivSendFlag() override = default;
        std::string Describe() const override;
        std::string DescribeShort() const override;
        const AivFlagSync& GetFlag() const { return flag_; }

    private:
        AivFlagSync flag_;
    };

    class TaskAivRecvFlag : public TaskNode {
    public:
        explicit TaskAivRecvFlag(const AivFlagSync& flag) : TaskNode(TaskType::AIV_RECV_FLAG), flag_(flag) {}
        ~TaskAivRecvFlag() override = default;
        std::string Describe() const override;
        std::string DescribeShort() const override;
        const AivFlagSync& GetFlag() const { return flag_; }

    private:
        AivFlagSync flag_;
    };

    class TaskSyncStream : public TaskNode {
    public:
        explicit TaskSyncStream(uint64_t syncIdx) : TaskNode(TaskType::SYNC_STREAM), syncIdx_(syncIdx) {}
        ~TaskSyncStream() override = default;
        std::string Describe() const override;
        std::string DescribeShort() const override;

        uint64_t GetSyncIdx() const { return syncIdx_; }

    private:
        uint64_t syncIdx_{0};
    };

    // Runtime Event 以进程、设备、事件和代次配对。Record 可以单独供 Host 查询。
    class TaskEvent : public TaskNode {
    public:
        TaskEvent(TaskType type, uint32_t pid, uint64_t eventId, uint64_t recordSeq)
            : TaskNode(type),
              pid_(pid),
              eventId_(eventId),
              recordSeq_(recordSeq)
        {}
        std::string Describe() const override;
        const TaskEvent* AsEvent() const override { return this; }
        uint32_t GetPid() const { return pid_; }
        uint64_t GetEventId() const { return eventId_; }
        uint64_t GetRecordSeq() const { return recordSeq_; }
        auto Key() const { return std::make_tuple(pid_, GetPosition().deviceId, eventId_, recordSeq_); }

    private:
        uint32_t pid_;
        uint64_t eventId_;
        uint64_t recordSeq_;
    };

    // 先按方向过滤，遍历大图时跳过搬运、计算等非同步节点的虚函数调用。
    inline const TaskEvent* AsTaskEvent(const TaskNode* node)
    {
        if (!node || (node->GetType() != TaskType::RECORD && node->GetType() != TaskType::WAIT)) {
            return nullptr;
        }
        return node->AsEvent();
    }

    // 仅 Notify 参与通知资源冲突检测和绘图中的通知对齐。不能仅凭 RECORD → WAIT 判断通知边。
    inline bool IsNotifyRecord(const TaskNode* node)
    {
        return node && node->GetType() == TaskType::RECORD && !node->AsEvent();
    }

    inline bool IsNotifyWait(const TaskNode* node)
    {
        return node && node->GetType() == TaskType::WAIT && !node->AsEvent();
    }

    inline bool IsNotifyEdge(const TaskNode* src, const TaskNode* dst)
    {
        return IsNotifyRecord(src) && IsNotifyWait(dst);
    }

    class TaskModelExec : public TaskNode {
    public:
        TaskModelExec(TaskType type, uint32_t execSeq, uint64_t peerStreamId, uint64_t modelId)
            : TaskNode(type),
              execSeq_(execSeq),
              peerStreamId_(peerStreamId),
              modelId_(modelId)
        {}
        ~TaskModelExec() override = default;
        std::string Describe() const override;
        std::string DescribeShort() const override;

        auto Key() const { return std::make_tuple(GetPosition().deviceId, modelId_, execSeq_); }
        uint32_t GetExecSeq() const { return execSeq_; }
        uint64_t GetPeerStreamId() const { return peerStreamId_; }

    private:
        uint32_t execSeq_{0};
        uint64_t peerStreamId_{0};
        uint64_t modelId_;
    };

    class TaskStart : public TaskNode {
    public:
        explicit TaskStart(BoundaryType boundaryType) : TaskNode(TaskType::START), boundaryType_(boundaryType) {}
        ~TaskStart() override = default;
        std::string Describe() const override;
        std::string DescribeShort() const override;

        BoundaryType GetBoundaryType() const { return boundaryType_; }

    private:
        BoundaryType boundaryType_{BoundaryType::INVALID};
    };

    class TaskEnd : public TaskNode {
    public:
        explicit TaskEnd(BoundaryType boundaryType) : TaskNode(TaskType::END), boundaryType_(boundaryType) {}
        ~TaskEnd() override = default;
        std::string Describe() const override;
        std::string DescribeShort() const override;

        BoundaryType GetBoundaryType() const { return boundaryType_; }

    private:
        BoundaryType boundaryType_{BoundaryType::INVALID};
    };

    // “是否同一执行队列”的唯一判定口径，供内存冲突与同步冲突分析共用。
    inline bool IsSameTaskQueue(const TaskNode* lhs, const TaskNode* rhs)
    {
        if (lhs == nullptr || rhs == nullptr) {
            return false;
        }
        const TaskPosition& lhsPosition = lhs->GetPosition();
        const TaskPosition& rhsPosition = rhs->GetPosition();
        return lhsPosition.deviceId == rhsPosition.deviceId && lhsPosition.streamId == rhsPosition.streamId
               && lhsPosition.launchIdx == rhsPosition.launchIdx && lhsPosition.queueId == rhsPosition.queueId;
    }

    // “数据搬运/写入”节点的唯一判定口径，供可达性（全图与分片）和内存冲突分析共用。
    //
    // 之前三处各自维护一份：内存冲突侧收了 AIV_URMA_TRANS_VALUE，两个可达性侧没收，
    // 于是冲突候选节点交给分片可达性时被判为“非数据搬运目标”，抛出
    // ErrorCode 301 (Sharded reachability only covers data-move task nodes)。
    // 收敛到一处后，新增任务类型只需改这里，不会再出现口径漂移。
    inline bool IsDataMoveTaskNode(const TaskNode* node)
    {
        if (node == nullptr) {
            return false;
        }
        const TaskType type = node->GetType();
        return type == TaskType::TRANS_MEM || type == TaskType::BATCH_TRANS_MEM || type == TaskType::REDUCE
               || type == TaskType::BATCH_REDUCE || type == TaskType::AIV_URMA_TRANS_VALUE;
    }
} // namespace TaskGraphGeneratorV3
} // namespace HcclSim

#endif // CHECKER_TASK_GRAPH_GENERATOR_V3_TASK_DEF_V3_H
