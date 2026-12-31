/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "task_graph_sync_conflict_v3.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <queue>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "sim_log.h"
#include "stage_timer.h"
#include "utils/error_codes.h"

namespace HcclSim {
namespace TaskGraphGeneratorV3 {
    namespace {
        StageTimer MakeSyncConflictStageTimer(const char* stage, const char* parent)
        {
            StageTimerOptions options;
            options.logPrefix
                = std::strcmp(parent, "SyncCheck") == 0 ? "Big graph stage finished" : "CheckerV3 stage finished";
            options.defaultStatus = "failed";
            options.parent = parent;
            return StageTimer(stage, options);
        }

        enum class SyncResourceKind : uint8_t {
            AICPU_NOTIFY = 0,
            CCU_CKE,
            AIV_EVENT,
            AIV_FLAG,
        };

        struct SyncResourceKey {
            // 按对齐从大到小布局；operator< 的逻辑字段顺序不变。
            uint64_t notifyId{0};
            uint64_t launchIdx{0};
            AivFlagCellKey flagCell;
            DeviceId deviceId{INVALID_DEVICE_ID};
            uint32_t dieId{INVALID_DIE_ID};
            uint32_t blockId{std::numeric_limits<uint32_t>::max()};
            uint32_t srcPipe{std::numeric_limits<uint32_t>::max()};
            uint32_t dstPipe{std::numeric_limits<uint32_t>::max()};
            int32_t eventId{0};
            int32_t flagValue{0};
            uint16_t ckeId{INVALID_CCU_CKE};
            SyncResourceKind kind{SyncResourceKind::AICPU_NOTIFY};
            uint8_t ckeBit{0};

            bool operator<(const SyncResourceKey& rhs) const
            {
                return std::tie(
                           kind, notifyId, deviceId, dieId, ckeId, ckeBit, launchIdx, blockId, srcPipe, dstPipe,
                           eventId, flagCell, flagValue)
                       < std::tie(
                           rhs.kind, rhs.notifyId, rhs.deviceId, rhs.dieId, rhs.ckeId, rhs.ckeBit, rhs.launchIdx,
                           rhs.blockId, rhs.srcPipe, rhs.dstPipe, rhs.eventId, rhs.flagCell, rhs.flagValue);
            }

            bool operator==(const SyncResourceKey& rhs) const { return !(*this < rhs) && !(rhs < *this); }
        };

        enum class CopyNodeRole : uint8_t {
            NORMAL = 0,
            START_WAIT,
            RECEIVE_WAIT,
        };

        struct CopyNode {
            const TaskNode* origin{nullptr};
            CopyNodeRole role{CopyNodeRole::NORMAL};
            size_t index{0};
            std::vector<CopyNode*> parents;
            std::vector<CopyNode*> children;
        };

        struct CopiedGraph {
            std::vector<std::unique_ptr<CopyNode>> nodes;
            // [A4a] 三张节点查找表由 pointer-keyed hash map 改 NodeId 直索引数组：
            // 槽位 = NodeId + 1（MAIN_START=-1 占槽位 0），nullptr 为空洞哨兵，
            // 等价于原 map 的 find-miss。全部使用点均为点查无迭代（裁判 UT 钉死），
            // NodeId 由 GenGraph 保证稠密（nodes_ 下标即 id），数组开销 3×8B×节点，
            // 替代原 hash 表 ~48B×条目的内存与 N 次 hash 插入/查找开销。
            std::vector<CopyNode*> normalById;
            std::vector<CopyNode*> startWaitById;
            std::vector<CopyNode*> receiveWaitById;
            CopyNode* start{nullptr};
        };

        // NodeId → 槽位下标：合法 id ∈ [-1, maxId]，-1 为 MAIN_START 专属槽位 0。
        // 被查询的 origin 全部来自 originalNodes，其 id 必落在该区间内（BuildCopiedGraph
        // 以观察到的 maxId 分配数组），id < -1 属非法输入，由构建阶段防御性拒绝。
        inline size_t CopySlotOf(NodeId id) { return static_cast<size_t>(static_cast<int64_t>(id) + 1); }

        struct SyncPair {
            // 指向 buckets 中稳定的 std::map key，避免每个 pair 重复保存完整资源键。
            // map 插入不使既有 key 失效；pairs 的扩容/排序仅移动指针，不影响指向。
            const SyncResourceKey* resource{nullptr};
            const TaskNode* post{nullptr};
            const TaskNode* wait{nullptr};
            CopyNode* postCopy{nullptr};
            CopyNode* startWaitCopy{nullptr};
            CopyNode* receiveWaitCopy{nullptr};
            size_t order{0};
        };

        struct SyncBucket {
            std::vector<SyncPair> pairs;
            std::set<const TaskNode*> originalPosts;
            std::set<const TaskNode*> originalWaits;
            std::set<CopyNode*> postCopies;
        };

        struct AivFlagGroup {
            const TaskNode* post{nullptr};
            CopyNode* postCopy{nullptr};
            int32_t flagValue{0};
            std::vector<const SyncPair*> pairs;
        };

        using SyncBuckets = std::map<SyncResourceKey, SyncBucket>;
        // [优化] syncParents 仅在边遍历中按 wait 节点做 find/count（512p 下千万次），
        // 不依赖迭代序，外层改哈希表；内层 std::set 保持不变（元素数很小）。
        using SyncParentMap = std::unordered_map<const TaskNode*, std::set<const TaskNode*>>;

        // 将 SyncResourceKind 枚举转换为可读名称，供日志/诊断输出使用。
        const char* SyncResourceKindName(SyncResourceKind kind)
        {
            switch (kind) {
                case SyncResourceKind::AICPU_NOTIFY:
                    return "AICPU_NOTIFY";
                case SyncResourceKind::CCU_CKE:
                    return "CCU_CKE";
                case SyncResourceKind::AIV_EVENT:
                    return "AIV_EVENT";
                case SyncResourceKind::AIV_FLAG:
                    return "AIV_FLAG";
                default:
                    return "INVALID";
            }
        }

        const char* SyncPostTaskTypeName(SyncResourceKind kind)
        {
            switch (kind) {
                case SyncResourceKind::AICPU_NOTIFY:
                case SyncResourceKind::CCU_CKE:
                    return "RECORD";
                case SyncResourceKind::AIV_EVENT:
                    return "AIV_SET_FLAG";
                case SyncResourceKind::AIV_FLAG:
                    return "AIV_SEND_FLAG";
                default:
                    return "POST";
            }
        }

        const char* SyncWaitTaskTypeName(SyncResourceKind kind)
        {
            switch (kind) {
                case SyncResourceKind::AICPU_NOTIFY:
                case SyncResourceKind::CCU_CKE:
                    return "WAIT";
                case SyncResourceKind::AIV_EVENT:
                    return "AIV_WAIT_FLAG";
                case SyncResourceKind::AIV_FLAG:
                    return "AIV_RECV_FLAG";
                default:
                    return "WAIT";
            }
        }

        std::string DescribeAivFlagCell(const AivFlagCellKey& cell)
        {
            std::ostringstream os;
            os << "flagOwnerDevice=" << cell.flagOwnerDevice;
            if (cell.isSendRecv) {
                os << ", commHash=" << cell.commHash << ", opIter=" << cell.scopeIndex;
            } else {
                os << ", launchIdx=" << cell.scopeIndex;
            }
            os << ", commInfoOffset=0x" << std::hex << cell.commInfoOffset;
            return os.str();
        }

        // 生成同步资源的单行描述，只输出与该资源 kind 相关的字段。
        // 所有冲突/错误日志都通过它输出资源标识，保证可读性一致。
        std::string DescribeResource(const SyncResourceKey& resource)
        {
            std::ostringstream os;
            os << "kind=" << SyncResourceKindName(resource.kind);
            if (resource.kind == SyncResourceKind::AICPU_NOTIFY) {
                os << ", notifyId=" << resource.notifyId;
            } else if (resource.kind == SyncResourceKind::CCU_CKE) {
                os << ", waitRankId=" << resource.deviceId << ", dieId=" << resource.dieId
                   << ", ckeId=" << resource.ckeId << ", bit=" << static_cast<uint32_t>(resource.ckeBit);
            } else if (resource.kind == SyncResourceKind::AIV_EVENT) {
                os << ", rankId=" << resource.deviceId << ", launchIdx=" << resource.launchIdx
                   << ", blockId=" << resource.blockId << ", srcPipe=" << resource.srcPipe
                   << ", dstPipe=" << resource.dstPipe << ", eventId=" << resource.eventId;
            } else {
                os << ", " << DescribeAivFlagCell(resource.flagCell) << ", value=" << resource.flagValue;
            }
            return os.str();
        }

        // Runtime Event 已按代次连边，在冲突检测拷贝图中保留为普通依赖节点。
        // 不能把 Event Wait 拆成 StartWait / ReceiveWait，也不能把 Event Record 计入 Notify 资源。
        bool IsWaitNode(const TaskNode* node)
        {
            if (node == nullptr) {
                return false;
            }
            const TaskType type = node->GetType();
            return IsNotifyWait(node) || type == TaskType::AIV_WAIT_FLAG || type == TaskType::AIV_RECV_FLAG;
        }

        // 判断一个任务节点是否在 post/wait 同步对中扮演"生产者"角色
        // （AICPU Record、AIV SetFlag、AIV SendFlag，以及写 notify 槽的 URMA 值写）。
        bool IsPostNode(const TaskNode* node)
        {
            if (node == nullptr) {
                return false;
            }
            const TaskType type = node->GetType();
            if (type == TaskType::AIV_URMA_TRANS_VALUE) {
                // WriteValueNbi 写到 aivCommInfo 的 flag 区时，语义就是该 cell 的生产者
                // （SendRecvOutputAddr 的"地址就绪"通知即此形态），与 SendFlag 同构。
                const auto* transValue = dynamic_cast<const TaskAivUrmaTransValue*>(node);
                return transValue != nullptr && IsUrmaNotifySyncSlice(transValue->GetDst());
            }
            return IsNotifyRecord(node) || type == TaskType::AIV_SET_FLAG || type == TaskType::AIV_SEND_FLAG;
        }

        // 推导节点所生产（post）或消费（wait）的同步资源 key。
        // 一个节点可能映射到多个资源：带 16 位 ckeMask 的 CCU Record/Wait 会按每个置位 bit
        // 展开成一个资源；其余 kind 各映射到单个资源。
        // 对非同步或非法节点返回空 vector。
        std::vector<SyncResourceKey> GetSyncResources(const TaskNode* node)
        {
            std::vector<SyncResourceKey> resources;
            if (node == nullptr) {
                return resources;
            }

            if (const auto* record = dynamic_cast<const TaskRecordAICPU*>(node)) {
                if (record->GetNotify().notifyId != INVALID_NOTIFY_ID) {
                    SyncResourceKey resource;
                    resource.kind = SyncResourceKind::AICPU_NOTIFY;
                    resource.notifyId = record->GetNotify().notifyId;
                    resources.push_back(resource);
                }
                return resources;
            }
            if (const auto* wait = dynamic_cast<const TaskWaitAICPU*>(node)) {
                if (wait->GetNotify().notifyId != INVALID_NOTIFY_ID) {
                    SyncResourceKey resource;
                    resource.kind = SyncResourceKind::AICPU_NOTIFY;
                    resource.notifyId = wait->GetNotify().notifyId;
                    resources.push_back(resource);
                }
                return resources;
            }
            if (const auto* record = dynamic_cast<const TaskRecordCCU*>(node)) {
                const CcuNotify& notify = record->GetNotify();
                if (notify.ckeId == INVALID_CCU_CKE) {
                    return resources;
                }
                for (uint32_t bit = 0; bit < 16; ++bit) {
                    if ((notify.ckeMask & (static_cast<uint16_t>(1U << bit))) == 0) {
                        continue;
                    }
                    SyncResourceKey resource;
                    resource.kind = SyncResourceKind::CCU_CKE;
                    resource.deviceId = notify.waitDeviceId;
                    resource.dieId = notify.dieId;
                    resource.ckeId = notify.ckeId;
                    resource.ckeBit = static_cast<uint8_t>(bit);
                    resources.push_back(resource);
                }
                return resources;
            }
            if (const auto* wait = dynamic_cast<const TaskWaitCCU*>(node)) {
                const CcuNotify& notify = wait->GetNotify();
                if (notify.ckeId == INVALID_CCU_CKE) {
                    return resources;
                }
                for (uint32_t bit = 0; bit < 16; ++bit) {
                    if ((notify.ckeMask & (static_cast<uint16_t>(1U << bit))) == 0) {
                        continue;
                    }
                    SyncResourceKey resource;
                    resource.kind = SyncResourceKind::CCU_CKE;
                    resource.deviceId = notify.waitDeviceId;
                    resource.dieId = notify.dieId;
                    resource.ckeId = notify.ckeId;
                    resource.ckeBit = static_cast<uint8_t>(bit);
                    resources.push_back(resource);
                }
                return resources;
            }
            if (const auto* setFlag = dynamic_cast<const TaskAivSetFlag*>(node)) {
                const AivPipeEvent& event = setFlag->GetEvent();
                const TaskPosition& position = node->GetPosition();
                SyncResourceKey resource;
                resource.kind = SyncResourceKind::AIV_EVENT;
                resource.deviceId = position.deviceId;
                resource.launchIdx = position.launchIdx;
                resource.blockId = position.blockId;
                resource.srcPipe = event.srcPipe;
                resource.dstPipe = event.dstPipe;
                resource.eventId = event.eventId;
                resources.push_back(resource);
                return resources;
            }
            if (const auto* waitFlag = dynamic_cast<const TaskAivWaitFlag*>(node)) {
                const AivPipeEvent& event = waitFlag->GetEvent();
                const TaskPosition& position = node->GetPosition();
                SyncResourceKey resource;
                resource.kind = SyncResourceKind::AIV_EVENT;
                resource.deviceId = position.deviceId;
                resource.launchIdx = position.launchIdx;
                resource.blockId = position.blockId;
                resource.srcPipe = event.srcPipe;
                resource.dstPipe = event.dstPipe;
                resource.eventId = event.eventId;
                resources.push_back(resource);
                return resources;
            }
            if (const auto* sendFlag = dynamic_cast<const TaskAivSendFlag*>(node)) {
                const AivFlagSync& flag = sendFlag->GetFlag();
                SyncResourceKey resource;
                resource.kind = SyncResourceKind::AIV_FLAG;
                resource.flagCell = MakeAivFlagCellKey(node->GetPosition(), flag.flagOwnerDevice, flag.commInfoOffset);
                resource.flagValue = flag.value;
                resources.push_back(resource);
                return resources;
            }
            if (const auto* transValue = dynamic_cast<const TaskAivUrmaTransValue*>(node)) {
                // 写 notify 槽的 URMA 值写等价于 SendFlag
                const MemSlice& dst = transValue->GetDst();
                if (!IsUrmaNotifySyncSlice(dst)) {
                    return resources;
                }
                SyncResourceKey resource;
                resource.kind = SyncResourceKind::AIV_FLAG;
                resource.flagCell = MakeAivFlagCellKey(node->GetPosition(), dst.deviceId, dst.offset);
                resource.flagValue = static_cast<int32_t>(transValue->GetValue());
                resources.push_back(resource);
                return resources;
            }
            if (const auto* recvFlag = dynamic_cast<const TaskAivRecvFlag*>(node)) {
                const AivFlagSync& flag = recvFlag->GetFlag();
                SyncResourceKey resource;
                resource.kind = SyncResourceKind::AIV_FLAG;
                resource.flagCell = MakeAivFlagCellKey(node->GetPosition(), flag.flagOwnerDevice, flag.commInfoOffset);
                resource.flagValue = flag.value;
                resources.push_back(resource);
                return resources;
            }
            return resources;
        }

        // 线性成员判定，用于在为 wait 节点配对时检查其父节点投递的资源集合。
        bool ContainsResource(const std::vector<SyncResourceKey>& resources, const SyncResourceKey& resource)
        {
            return std::find(resources.begin(), resources.end(), resource) != resources.end();
        }

        // 广度优先收集从 `start` 可达的所有节点到 `nodes`，保持 BFS 顺序。
        // 同步冲突检查器基于这个扁平化遍历结果工作，而非直接操作原始 DAG。
        HcclResult CollectOriginalNodes(const TaskNode* start, std::vector<const TaskNode*>& nodes)
        {
            nodes.clear();
            if (start == nullptr) {
                return HCCL_E_PTR;
            }

            std::queue<const TaskNode*> pending;
            std::set<const TaskNode*> visited;
            pending.push(start);
            visited.insert(start);
            while (!pending.empty()) {
                const TaskNode* node = pending.front();
                pending.pop();
                nodes.push_back(node);
                for (const TaskNode* child : node->GetChildren()) {
                    if (child == nullptr) {
                        HCCL_VM_ERROR(
                            "{} Sync DAG is invalid because a child node is null, parent={}",
                            MakeErrorCodeText(ErrorCode::SYNC_DAG_INVALID), node->Describe());
                        return HCCL_E_PTR;
                    }
                    if (visited.insert(child).second) {
                        pending.push(child);
                    }
                }
            }
            return HCCL_SUCCESS;
        }

        // 基于遍历结果构建 post/wait 配对模型：
        //  1. 把每个 Post 节点按其投递的每个资源注册到 originalPosts。
        //  2. 对每个 Wait 节点，按其消费的每个资源注册到 originalWaits；并对每个 Post 类型
        //     且其资源与该 Wait 消费资源匹配的父节点，同时在 bucket 中记录 (post,wait) 的
        //     SyncPair，并把该父节点记入 syncParents[wait]。
        // 单个 Post 合法地可与多个 Wait 配对（如 AIV SendFlag 的扇出），因此配对本身是多对多
        // 的；顺序正确性留待后续校验。
        HcclResult
        BuildSyncPairs(const std::vector<const TaskNode*>& nodes, SyncBuckets& buckets, SyncParentMap& syncParents)
        {
            buckets.clear();
            syncParents.clear();
            // [优化] syncParents 的键集合至多为 wait 节点数，预置桶避免渐进式 rehash。
            size_t waitNodeCount = 0U;
            for (const TaskNode* node : nodes) {
                if (IsWaitNode(node)) {
                    ++waitNodeCount;
                }
            }
            syncParents.reserve(waitNodeCount);

            // 保留每一次出现，包括图匹配器在 flag cell 被覆盖后可能遗留的未配对 post。
            for (const TaskNode* node : nodes) {
                if (IsPostNode(node)) {
                    for (const SyncResourceKey& resource : GetSyncResources(node)) {
                        buckets[resource].originalPosts.insert(node);
                    }
                }
            }

            for (const TaskNode* wait : nodes) {
                if (!IsWaitNode(wait)) {
                    continue;
                }
                const std::vector<SyncResourceKey> waitResources = GetSyncResources(wait);
                for (const SyncResourceKey& resource : waitResources) {
                    buckets[resource].originalWaits.insert(wait);
                }
                for (const TaskNode* parent : wait->GetParents()) {
                    if (parent == nullptr) {
                        HCCL_VM_ERROR(
                            "{} Sync DAG is invalid because a parent node is null, childWait={}",
                            MakeErrorCodeText(ErrorCode::SYNC_DAG_INVALID), wait->Describe());
                        return HCCL_E_PTR;
                    }
                    if (!IsPostNode(parent)) {
                        continue;
                    }
                    const std::vector<SyncResourceKey> postResources = GetSyncResources(parent);
                    for (const SyncResourceKey& resource : postResources) {
                        if (!ContainsResource(waitResources, resource)) {
                            continue;
                        }
                        syncParents[wait].insert(parent);
                        const auto bucket = buckets.find(resource);
                        if (bucket == buckets.end()) {
                            return HCCL_E_INTERNAL;
                        }
                        bucket->second.pairs.push_back(SyncPair{&bucket->first, parent, wait});
                    }
                }
            }
            return HCCL_SUCCESS;
        }

        // 定位代表原始节点"完成点"的拷贝节点：
        // wait 节点返回 ReceiveWait 拷贝（被等待资源已到达的时刻），其余返回唯一的 normal 拷贝。
        // 直索引空洞哨兵 nullptr 与原 hash map 的 find-miss 语义等价。
        CopyNode* FindCompletionCopy(const CopiedGraph& graph, const TaskNode* node)
        {
            if (IsWaitNode(node)) {
                return graph.receiveWaitById[CopySlotOf(node->GetNodeId())];
            }
            return graph.normalById[CopySlotOf(node->GetNodeId())];
        }

        // 定位代表原始节点"起始点"的拷贝节点：
        // wait 节点返回 StartWait 拷贝（wait 可以开始的时刻），其余返回 normal 拷贝。
        CopyNode* FindStartCopy(const CopiedGraph& graph, const TaskNode* node)
        {
            if (IsWaitNode(node)) {
                return graph.startWaitById[CopySlotOf(node->GetNodeId())];
            }
            return graph.normalById[CopySlotOf(node->GetNodeId())];
        }

        // 向拷贝图追加 parent->child 边，两端均做去重。
        void AddCopyEdge(CopyNode* parent, CopyNode* child)
        {
            if (parent == nullptr || child == nullptr || parent == child) {
                return;
            }
            if (std::find(parent->children.begin(), parent->children.end(), child) == parent->children.end()) {
                parent->children.push_back(child);
            }
            if (std::find(child->parents.begin(), child->parents.end(), parent) == child->parents.end()) {
                child->parents.push_back(parent);
            }
        }

        // 构造可达性检查所用的"拷贝"DAG。
        // 每个 wait 节点被拆成两份拷贝：StartWait（wait 可开始的时刻）与 ReceiveWait（被等待
        // 资源已到达的时刻），并固定连一条 StartWait->ReceiveWait 边，使"经过 wait 可达"即意味
        // 着"等待已完成"；非 wait 节点只生成一份 normal 拷贝。
        // 随后按父节点是否为该 wait 的匹配生产者、以及是否与 wait 同通道，独立地为 parent 连
        // 到 StartWait 和/或 ReceiveWait 的边：
        //   - 匹配生产者且同通道 -> 同时连 StartWait 和 ReceiveWait（post 完成既解锁 wait 开始，
        //     又送达资源）；
        //   - 匹配生产者但不同通道 -> 只连 ReceiveWait（资源远端到达）；
        //   - 非匹配父节点 -> 只连 StartWait（纯控制序，回退到开始点）。
        HcclResult BuildCopiedGraph(
            const std::vector<const TaskNode*>& nodes, const SyncParentMap& syncParents, CopiedGraph& graph)
        {
            graph = CopiedGraph{};
            // [优化] 先数一遍 wait 节点，再一次性精确 reserve：拷贝节点总数 =
            // nodes.size() + waitNodeCount（wait 节点拆成两份拷贝），避免大 vector
            // 中途翻倍搬移。
            size_t waitNodeCount = 0U;
            NodeId maxNodeId = MAIN_START_NODE_ID;
            for (const TaskNode* origin : nodes) {
                if (origin == nullptr) {
                    return HCCL_E_PTR;
                }
                const NodeId originId = origin->GetNodeId();
                if (originId < MAIN_START_NODE_ID) {
                    // id < -1（INVALID_NODE_ID 等）不在直索引槽位域内，防御性拒绝。
                    return HCCL_E_PARA;
                }
                maxNodeId = std::max(maxNodeId, originId);
                if (IsWaitNode(origin)) {
                    ++waitNodeCount;
                }
            }
            graph.nodes.reserve(nodes.size() + waitNodeCount);
            // [A4a] 三张查找表按 maxNodeId 一次性分配直索引数组（空洞槽位 nullptr）。
            const size_t slotCount = CopySlotOf(maxNodeId) + 1;
            graph.normalById.resize(slotCount, nullptr);
            graph.startWaitById.resize(slotCount, nullptr);
            graph.receiveWaitById.resize(slotCount, nullptr);
            for (const TaskNode* origin : nodes) {
                const size_t originSlot = CopySlotOf(origin->GetNodeId());
                if (IsWaitNode(origin)) {
                    auto startWait = std::make_unique<CopyNode>();
                    startWait->origin = origin;
                    startWait->role = CopyNodeRole::START_WAIT;
                    startWait->index = graph.nodes.size();
                    CopyNode* startWaitPtr = startWait.get();
                    graph.nodes.emplace_back(std::move(startWait));
                    graph.startWaitById[originSlot] = startWaitPtr;

                    auto receiveWait = std::make_unique<CopyNode>();
                    receiveWait->origin = origin;
                    receiveWait->role = CopyNodeRole::RECEIVE_WAIT;
                    receiveWait->index = graph.nodes.size();
                    CopyNode* receiveWaitPtr = receiveWait.get();
                    graph.nodes.emplace_back(std::move(receiveWait));
                    graph.receiveWaitById[originSlot] = receiveWaitPtr;
                    AddCopyEdge(startWaitPtr, receiveWaitPtr);
                    continue;
                }

                auto copy = std::make_unique<CopyNode>();
                copy->origin = origin;
                copy->role = CopyNodeRole::NORMAL;
                copy->index = graph.nodes.size();
                CopyNode* copyPtr = copy.get();
                graph.nodes.emplace_back(std::move(copy));
                graph.normalById[originSlot] = copyPtr;
            }

            graph.start = graph.normalById[CopySlotOf(nodes.front()->GetNodeId())];
            if (graph.start == nullptr) {
                return HCCL_E_INTERNAL;
            }

            for (const TaskNode* parent : nodes) {
                for (const TaskNode* child : parent->GetChildren()) {
                    const auto syncIter = syncParents.find(child);
                    const bool childIsWait = IsWaitNode(child);
                    if (childIsWait) {
                        CopyNode* parentCopy = FindCompletionCopy(graph, parent);
                        if (parentCopy == nullptr) {
                            return HCCL_E_INTERNAL;
                        }
                        const bool isSyncParent = syncIter != syncParents.end() && syncIter->second.count(parent) != 0;
                        // 同一执行通道判定统一到 task_def_v3.h::IsSameTaskQueue（含 launchIdx）。
                        const bool isSameQueue = IsSameTaskQueue(parent, child);

                        // 独立决定连向 StartWait 与 ReceiveWait 的边。配对 post 若与 wait 同通道，
                        // 则有意同时连到两份拷贝；非匹配父节点则只回退连到 StartWait。
                        // child 为 wait 节点，构建阶段必已写入两份拷贝槽位（等价原 .at() 必然命中）。
                        CopyNode* startWaitCopy = graph.startWaitById[CopySlotOf(child->GetNodeId())];
                        CopyNode* receiveWaitCopy = graph.receiveWaitById[CopySlotOf(child->GetNodeId())];
                        if (startWaitCopy == nullptr || receiveWaitCopy == nullptr) {
                            return HCCL_E_INTERNAL;
                        }
                        if (isSameQueue || !isSyncParent) {
                            AddCopyEdge(parentCopy, startWaitCopy);
                        }
                        if (isSyncParent) {
                            AddCopyEdge(parentCopy, receiveWaitCopy);
                        }
                        continue;
                    }

                    CopyNode* parentCopy = FindCompletionCopy(graph, parent);
                    CopyNode* childCopy = FindCompletionCopy(graph, child);
                    if (parentCopy == nullptr || childCopy == nullptr) {
                        return HCCL_E_INTERNAL;
                    }
                    AddCopyEdge(parentCopy, childCopy);
                }
            }
            return HCCL_SUCCESS;
        }

        // Kahn 算法配合最小索引优先队列，得到稳定的、索引从小到大的拓扑序。
        // 若出现环（拓扑结果数量少于节点数）则报 DAG 错误。
        HcclResult BuildTopologicalOrder(const CopiedGraph& graph, std::vector<CopyNode*>& topoOrder)
        {
            topoOrder.clear();
            std::vector<size_t> indegree(graph.nodes.size(), 0);
            for (const auto& node : graph.nodes) {
                if (node == nullptr) {
                    return HCCL_E_PTR;
                }
                for (const CopyNode* child : node->children) {
                    if (child == nullptr || child->index >= indegree.size()) {
                        return HCCL_E_INTERNAL;
                    }
                    ++indegree[child->index];
                }
            }

            std::priority_queue<size_t, std::vector<size_t>, std::greater<size_t>> ready;
            for (size_t index = 0; index < indegree.size(); ++index) {
                if (indegree[index] == 0) {
                    ready.push(index);
                }
            }
            while (!ready.empty()) {
                const size_t index = ready.top();
                ready.pop();
                topoOrder.push_back(graph.nodes[index].get());
                for (const CopyNode* child : graph.nodes[index]->children) {
                    if (--indegree[child->index] == 0) {
                        ready.push(child->index);
                    }
                }
            }
            if (topoOrder.size() != graph.nodes.size()) {
                HCCL_VM_ERROR(
                    "{} Sync conflict check failed because the copied sync DAG contains a cycle, "
                    "copiedNodeCount={}, topoNodeCount={}",
                    MakeErrorCodeText(ErrorCode::SYNC_DAG_INVALID), graph.nodes.size(), topoOrder.size());
                return HCCL_E_INTERNAL;
            }
            return HCCL_SUCCESS;
        }

        // 拷贝图中 parent 是否直接连到 child（children 已去重且规模很小，线性查找即可）。
        bool HasDirectEdge(const CopyNode* parent, const CopyNode* child)
        {
            return parent != nullptr && child != nullptr
                   && std::find(parent->children.begin(), parent->children.end(), child) != parent->children.end();
        }

        // 跨流可达性索引：首次真实查询才懒建。普通流和 AIV 虚拟 FIFO 都只使用
        // “相邻拓扑节点间确有直接边”的顺序链，跨流只使用真实边。
        // 索引只能证明“可达”；无有效队列、断链、逆序、未命中或超预算时都回退原 DFS。
        class StreamTransferIndex {
        public:
            StreamTransferIndex(const std::vector<CopyNode*>& topoOrder, const std::vector<size_t>& topoIndex)
                : topoOrder_(topoOrder),
                  topoIndex_(topoIndex)
            {
                const char* modeEnv = std::getenv("CHECKER_SYNC_HIGHWAY_MODE");
                const std::string mode = modeEnv == nullptr ? std::string() : std::string(modeEnv);
                enabled_ = mode != "0";
                auditEnabled_ = mode == "2"; // 仅诊断：每个快路 TRUE 再用原 DFS 复核
            }

            // [诊断] miss 原因与命中计数，30s 限速由调用方日志输出，不影响语义。
            struct HasPathDiag {
                size_t query{0};
                size_t hit{0};
                size_t missDisabled{0};
                size_t missNoStream{0};
                size_t missSameStream{0};
                size_t missBudget{0};
                size_t missScanEnd{0};
            };
            const HasPathDiag& Diag() const { return diag_; }
            bool AuditEnabled() const { return auditEnabled_; }

            // `targetTopo` 是目标的拓扑位置，用于剪掉落点已在目标之后的跨流边
            // （与下方 DFS 的拓扑剪枝是同一条规则）。
            bool HasPath(const CopyNode* from, const CopyNode* to, size_t targetTopo)
            {
                ++diag_.query;
                if (from == nullptr || to == nullptr) {
                    ++diag_.missDisabled;
                    return false;
                }
                EnsureBuilt();
                if (!enabled_ || from->index >= nodePos_.size() || to->index >= nodePos_.size()) {
                    ++diag_.missDisabled;
                    return false;
                }
                const NodePos source = nodePos_[from->index];
                const NodePos target = nodePos_[to->index];
                if (source.stream == kNoStream || target.stream == kNoStream) {
                    ++diag_.missNoStream;
                    return false;
                }
                if (source.stream == target.stream) {
                    // 同流快路：建表时已对相邻同流拓扑节点逐对验证直接边（streamOrdered），
                    // 链上任意前后位置可经已验证链边证明可达。逆序不证明，回退原 DFS，语义不变。
                    if (source.pos < target.pos) {
                        ++diag_.hit;
                        return true;
                    }
                    ++diag_.missSameStream;
                    return false;
                }

                if (queryStamp_ == std::numeric_limits<size_t>::max()) {
                    std::fill(visitStamp_.begin(), visitStamp_.end(), 0);
                    queryStamp_ = 0;
                }
                ++queryStamp_;
                pending_.clear();
                pending_.emplace_back(source.stream, source.pos);
                visitStamp_[source.stream] = queryStamp_;
                earliestPos_[source.stream] = source.pos;

                size_t scanCount = 0;
                while (!pending_.empty()) {
                    const auto [stream, fromPos] = pending_.back();
                    pending_.pop_back();
                    // 同一流若已取得更早位置，较晚的过期状态及其整个后缀都被支配，无需重复扫描。
                    if (visitStamp_[stream] != queryStamp_ || earliestPos_[stream] < fromPos) {
                        continue;
                    }
                    const std::vector<Transfer>& transfers = out_[stream];
                    auto iter = std::lower_bound(
                        transfers.begin(), transfers.end(), fromPos, [](const Transfer& transfer, uint32_t pos) {
                            return transfer.fromPos < pos;
                        });
                    for (; iter != transfers.end(); ++iter) {
                        if (++scanCount > kMaxScanCount) {
                            ++diag_.missBudget;
                            return false;
                        }
                        if (iter->toStream == target.stream && iter->toPos <= target.pos) {
                            ++diag_.hit;
                            return true;
                        }
                        // 落点已在目标之后（拓扑序），不可能通到目标。必须先判命中再剪枝：
                        // 落点正好是目标时两个条件同时成立。
                        if (iter->toTopo >= targetTopo) {
                            continue;
                        }
                        const uint32_t next = iter->toStream;
                        // 同流只能向后走，更早的可达位置覆盖更晚的位置。
                        if (visitStamp_[next] == queryStamp_ && earliestPos_[next] <= iter->toPos) {
                            continue;
                        }
                        visitStamp_[next] = queryStamp_;
                        earliestPos_[next] = iter->toPos;
                        pending_.emplace_back(next, iter->toPos);
                    }
                }
                ++diag_.missScanEnd;
                return false;
            }

        private:
            // 建表时有节点数上限保护，流号/流内位置/拓扑位置都能用 32 位存储，索引内存减半。
            static constexpr uint32_t kNoStream = std::numeric_limits<uint32_t>::max();
            static constexpr size_t kMaxScanCount = 16384;

            struct NodePos {
                uint32_t stream{kNoStream};
                uint32_t pos{0};
            };

            struct Transfer {
                uint32_t fromPos{0};
                uint32_t toStream{kNoStream};
                uint32_t toPos{0};
                uint32_t toTopo{0};
            };

            using StreamKey = std::tuple<DeviceId, StreamId, uint64_t, QueueId>;

            void EnsureBuilt()
            {
                if (built_) {
                    return;
                }
                built_ = true;
                if (enabled_) {
                    Build(topoOrder_, topoIndex_);
                }
            }

            void Build(const std::vector<CopyNode*>& topoOrder, const std::vector<size_t>& topoIndex)
            {
                if (topoOrder.size() >= static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
                    enabled_ = false;
                    return;
                }
                std::map<StreamKey, uint32_t> streamIds;
                std::vector<uint32_t> streamSizes;
                std::vector<const CopyNode*> streamTails;
                std::vector<bool> streamOrdered;
                size_t diagNullNodes = 0;        // [诊断] origin 缺失/越界的节点
                size_t diagInvalidPosNodes = 0;  // [诊断] 无有效 device/stream/virtual queue 的节点
                size_t diagUnorderedStreams = 0; // [诊断] 断链流数
                size_t diagUnorderedNodes = 0;   // [诊断] 因断链被整体退出的节点数
                nodePos_.resize(topoOrder.size());
                for (const CopyNode* node : topoOrder) {
                    if (node == nullptr || node->origin == nullptr || node->index >= nodePos_.size()) {
                        ++diagNullNodes;
                        continue;
                    }
                    const TaskPosition& position = node->origin->GetPosition();
                    const bool hasDevice = position.deviceId != INVALID_DEVICE_ID;
                    const bool hasStream = position.streamId != INVALID_STREAM_ID;
                    const bool hasVirtualQueue = position.launchIdx != std::numeric_limits<uint64_t>::max()
                                                 && position.queueId != INVALID_QUEUE_ID;
                    // 普通任务使用 (device, stream, launch, queue)；AIV 内部节点没有 streamId，
                    // 使用已有的 (device, launch, queue) 虚拟 FIFO。两者都必须再经真实边验链。
                    if (!hasDevice || (!hasStream && !hasVirtualQueue)) {
                        ++diagInvalidPosNodes;
                        continue;
                    }
                    const StreamKey key{position.deviceId, position.streamId, position.launchIdx, position.queueId};
                    auto [iter, inserted] = streamIds.emplace(key, static_cast<uint32_t>(streamSizes.size()));
                    if (inserted) {
                        streamSizes.push_back(0);
                        streamTails.push_back(nullptr);
                        streamOrdered.push_back(true);
                    }
                    const uint32_t stream = iter->second;
                    // 同流相邻拓扑节点之间必须确有直接边，这条流才能当顺序链使用；
                    // 一旦断链就把整条流退回 DFS，避免证明原图中不存在的路径。
                    if (streamTails[stream] != nullptr && !HasDirectEdge(streamTails[stream], node)) {
                        if (streamOrdered[stream]) {
                            ++diagUnorderedStreams;
                        }
                        streamOrdered[stream] = false;
                    }
                    streamTails[stream] = node;
                    nodePos_[node->index] = NodePos{stream, streamSizes[stream]++};
                }
                for (NodePos& nodePos : nodePos_) {
                    if (nodePos.stream != kNoStream && !streamOrdered[nodePos.stream]) {
                        ++diagUnorderedNodes;
                        nodePos = NodePos{};
                    }
                }

                out_.resize(streamSizes.size());
                for (const CopyNode* node : topoOrder) {
                    if (node == nullptr || node->index >= nodePos_.size()) {
                        continue;
                    }
                    const NodePos source = nodePos_[node->index];
                    if (source.stream == kNoStream) {
                        continue;
                    }
                    for (const CopyNode* child : node->children) {
                        if (child == nullptr || child->index >= nodePos_.size()) {
                            continue;
                        }
                        const NodePos target = nodePos_[child->index];
                        if (target.stream != kNoStream && target.stream != source.stream) {
                            const uint32_t toTopo
                                = child->index < topoIndex.size() ? static_cast<uint32_t>(topoIndex[child->index]) : 0;
                            out_[source.stream].push_back(Transfer{source.pos, target.stream, target.pos, toTopo});
                        }
                    }
                }
                // 没有跨流边只意味着跨流搜索不会命中；同流已验证链仍可给 O(1) TRUE 证书。
                // 空 transfer 表照常保留，跨流查询会自然 miss 并回退原 DFS。
                for (std::vector<Transfer>& transfers : out_) {
                    std::sort(transfers.begin(), transfers.end(), [](const Transfer& lhs, const Transfer& rhs) {
                        return std::tie(lhs.fromPos, lhs.toStream, lhs.toPos)
                               < std::tie(rhs.fromPos, rhs.toStream, rhs.toPos);
                    });
                }
                earliestPos_.resize(streamSizes.size());
                visitStamp_.resize(streamSizes.size());
                // [诊断] 建表一次性画像：规模/排除量/断链量/跨流边量，用于解释查询期 miss 分布。
                size_t diagTransferCount = 0;
                for (const auto& transfers : out_) {
                    diagTransferCount += transfers.size();
                }
                HCCL_VM_INFO(
                    "TransferIndex build, enabled={}, topoNodes={}, streams={}, transfers={}, "
                    "diagNullNodes={}, diagInvalidPosNodes={}, diagUnorderedStreams={}, "
                    "diagUnorderedNodes={}",
                    enabled_, topoOrder.size(), streamSizes.size(), diagTransferCount, diagNullNodes,
                    diagInvalidPosNodes, diagUnorderedStreams, diagUnorderedNodes);
            }

            const std::vector<CopyNode*>& topoOrder_;
            const std::vector<size_t>& topoIndex_;
            bool built_{false};
            bool enabled_{false};
            bool auditEnabled_{false};
            HasPathDiag diag_;
            std::vector<NodePos> nodePos_;
            std::vector<std::vector<Transfer>> out_;
            std::vector<uint32_t> earliestPos_;
            std::vector<size_t> visitStamp_;
            std::vector<std::pair<uint32_t, uint32_t>> pending_;
            size_t queryStamp_{0};
        };

        // 拷贝 DAG 上的可达性 oracle。预计算的拓扑索引使每次查询都能剪掉拓扑位置 >= 目标
        // 的后继（它们不可能到达目标），把每次 IsReachable 退化为有界前向 DFS。单调递增的
        // query stamp 避免在查询之间反复清零 visited 数组（仅溢出时重置）。
        class ReachabilityChecker {
        public:
            ReachabilityChecker(
                const std::vector<CopyNode*>& topoOrder, const std::vector<size_t>& topoIndex,
                SyncConflictCheckStats& stats)
                : nodeCount_(topoOrder.size()),
                  topoIndex_(topoIndex),
                  visitStamp_(nodeCount_, 0),
                  fwdStamp_(nodeCount_, 0),
                  bwdStamp_(nodeCount_, 0),
                  transferIndex_(topoOrder, topoIndex),
                  stats_(stats)
            {}

            // 当 `to` 可经 child 边从 `from` 到达时返回 true，使用上述拓扑剪枝。
            bool IsReachable(const CopyNode* from, const CopyNode* to)
            {
                // 只回答被查询的那一对；拓扑剪枝避免探索目标之后的节点。
                if (from == nullptr || to == nullptr || from->index >= nodeCount_ || to->index >= nodeCount_) {
                    return false;
                }
                if (from == to) {
                    return true;
                }
                if (from->index >= topoIndex_.size() || to->index >= topoIndex_.size()
                    || topoIndex_[from->index] >= topoIndex_[to->index]) {
                    return false;
                }
                ++stats_.transferIndexQueryCount;
                const size_t budgetBefore = transferIndex_.Diag().missBudget;
                const bool indexHit = transferIndex_.HasPath(from, to, topoIndex_[to->index]);
                if (transferIndex_.Diag().missBudget != budgetBefore) {
                    ++stats_.transferIndexBudgetFallbackCount;
                }
                if (indexHit) {
                    ++stats_.transferIndexHitCount;
                    if (!transferIndex_.AuditEnabled()) {
                        return true;
                    }
                    ++stats_.transferIndexAuditCount;
                } else {
                    ++stats_.transferIndexFallbackCount;
                }
                ++dfsQueryCount_;
                // [优化] 源闭包记忆：扇出类校验（如 CheckAivFlagFanOutOrdering）会让同一源
                // 连续应答大量查询，而每次回退 DFS 在大图上代价高昂（512p 1G 实测
                // ~0.3ms/次且几乎全部 missNoStream 走 DFS）。同一源连续第 3 次查询起，
                // 一次性 BFS 构建该源的正向可达位图（nodeCount 个 bit，56.7M 节点约 7MB），
                // 后续同源查询退化为 O(1) 位测试；仅被查询 1-2 次的源保持原有拓扑剪枝
                // DFS 路径，语义完全不变（audit 模式下闭包答案仍会用原 DFS 复核）。
                if (from == closureFrom_) {
                    ++closureStreak_;
                } else {
                    closureFrom_ = from;
                    closureStreak_ = 1;
                    closureValid_ = false;
                }
                if (closureStreak_ >= 3U && !closureDisabled_) {
                    if (!closureValid_) {
                        // 熔断：若闭包构建次数已多但均摊服务查询数很低（平均每次构建
                        // 不足 64 个查询），说明源重复度不足、闭包不划算，退回纯 DFS。
                        if (closureRebuildCount_ >= 32U && closureQueryCount_ < (closureRebuildCount_ * 64U)) {
                            closureDisabled_ = true;
                            HCCL_VM_INFO(
                                "ClosureCache disabled, rebuild={}, closureQuery={} (low hit amortization)",
                                closureRebuildCount_, closureQueryCount_);
                        } else {
                            const auto buildBegin = std::chrono::steady_clock::now();
                            BuildForwardClosure(from);
                            closureBuildMs_ += std::chrono::duration_cast<std::chrono::milliseconds>(
                                                   std::chrono::steady_clock::now() - buildBegin)
                                                   .count();
                            closureValid_ = true;
                        }
                    }
                }
                bool reached = false;
                if (closureValid_) {
                    ++closureQueryCount_;
                    LogProgress();
                    reached = IsClosureBitSet(to->index);
                    if (transferIndex_.AuditEnabled() && DfsQuery(from, to) != reached) {
                        // mode=2 差分审计：闭包答案与原 DFS 不一致必须显式暴露。
                        ++closureAuditMismatchCount_;
                        HCCL_VM_ERROR(
                            "Closure audit mismatch, from={}, to={}", from->origin->Describe(), to->origin->Describe());
                    }
                } else {
                    LogProgress();
                    // [优化] 双向搜索替代单向 DFS：语义与 DfsQuery 完全一致（audit 模式复核）。
                    reached = BidirQuery(from, to);
                    if (transferIndex_.AuditEnabled() && DfsQuery(from, to) != reached) {
                        // mode=2 差分审计：双向答案与原 DFS 不一致必须显式暴露。
                        ++bidirAuditMismatchCount_;
                        HCCL_VM_ERROR(
                            "Bidir audit mismatch, from={}, to={}", from->origin->Describe(), to->origin->Describe());
                    }
                }
                if (!reached && indexHit) {
                    // mode=2 只用于差分审计：快路给出 TRUE 而原 DFS 未复现时必须显式暴露。
                    ++stats_.transferIndexMismatchCount;
                    HCCL_VM_ERROR(
                        "TransferIndex audit mismatch, from={}, to={}", from->origin->Describe(),
                        to->origin->Describe());
                }
                return reached;
            }

            ~ReachabilityChecker()
            {
                if (stats_.transferIndexQueryCount == 0U) {
                    return;
                }
                const auto& diag = transferIndex_.Diag();
                HCCL_VM_INFO(
                    "ReachSummary, query={}, hit={}, fallback={}, dfsQuery={}, closureQuery={}, closureRebuild={}, "
                    "closureBuildMs={}, closureAuditMismatch={}, bidirMeet={}, bidirExhaust={}, bidirMismatch={}, "
                    "budgetFallback={}, "
                    "audit={}, mismatch={}, missDisabled={}, missNoStream={}, missSameStream={}, missScanEnd={}",
                    stats_.transferIndexQueryCount, stats_.transferIndexHitCount, stats_.transferIndexFallbackCount,
                    dfsQueryCount_, closureQueryCount_, closureRebuildCount_, closureBuildMs_,
                    closureAuditMismatchCount_, bidirMeetCount_, bidirExhaustCount_, bidirAuditMismatchCount_,
                    stats_.transferIndexBudgetFallbackCount, stats_.transferIndexAuditCount,
                    stats_.transferIndexMismatchCount, diag.missDisabled, diag.missNoStream, diag.missSameStream,
                    diag.missScanEnd);
            }

        private:
            // [诊断] 30s 限速进度日志：长耗时 run 到不了收尾统计，必须周期性落盘 miss 分布。
            // 每 1024 次查询才检查一次时钟，避免给大量短查询增加系统调用开销。
            void LogProgress()
            {
                if ((dfsQueryCount_ & 1023U) != 0U) {
                    return;
                }
                const auto now = std::chrono::steady_clock::now();
                if (now - lastProgressLog_ < std::chrono::seconds(30)) {
                    return;
                }
                lastProgressLog_ = now;
                const auto& diag = transferIndex_.Diag();
                HCCL_VM_INFO(
                    "ReachProgress, dfsQuery={}, closureQuery={}, closureRebuild={}, closureBuildMs={}, "
                    "highwayQuery={}, highwayHit={}, missDisabled={}, "
                    "missNoStream={}, missSameStream={}, missBudget={}, missScanEnd={}, reachHit={}",
                    dfsQueryCount_, closureQueryCount_, closureRebuildCount_, closureBuildMs_, diag.query, diag.hit,
                    diag.missDisabled, diag.missNoStream, diag.missSameStream, diag.missBudget, diag.missScanEnd,
                    stats_.transferIndexHitCount);
            }

            // 原有单查询拓扑剪枝 DFS：与优化前行为逐位一致，作为闭包未命中/低重复源
            // 场景的执行路径，以及 audit 模式下闭包答案的复核基准。
            bool DfsQuery(const CopyNode* from, const CopyNode* to)
            {
                if (queryStamp_ == std::numeric_limits<size_t>::max()) {
                    std::fill(visitStamp_.begin(), visitStamp_.end(), 0);
                    queryStamp_ = 1;
                } else {
                    ++queryStamp_;
                }

                const size_t targetTopo = topoIndex_[to->index];
                dfsPending_.clear();
                dfsPending_.push_back(from);
                visitStamp_[from->index] = queryStamp_;
                while (!dfsPending_.empty()) {
                    const CopyNode* node = dfsPending_.back();
                    dfsPending_.pop_back();
                    for (const CopyNode* child : node->children) {
                        if (child == nullptr || child->index >= nodeCount_ || child->index >= topoIndex_.size()) {
                            continue;
                        }
                        if (child == to) {
                            return true;
                        }
                        if (topoIndex_[child->index] >= targetTopo || visitStamp_[child->index] == queryStamp_) {
                            continue;
                        }
                        visitStamp_[child->index] = queryStamp_;
                        dfsPending_.push_back(child);
                    }
                }
                return false;
            }

            // [优化] 双向可达性搜索：正向从 from 沿 children、反向从 to 沿 parents 交替扩展
            // （每轮各弹一个节点）。任一侧碰到另一侧已访问节点，即把两侧各自走过的真实边
            // 路径拼接为 from→to，回答 TRUE——即使两侧都只做了部分探索，拼接依然可靠；
            // 两侧均穷尽而未相遇则两锥不相交，精确回答 FALSE。拓扑序沿任一边严格递增，
            // 故正向仍剪 topo>=target、反向剪 topo<=source（与 DfsQuery 同一剪枝规则）。
            // 代价 ~O(min(cone(from), ancestors(to)))：pair→next 类局部查询的 target 祖先
            // 锥很小，相遇远早于单向 DFS 穷尽。语义与 DfsQuery 完全一致，audit 模式下仍
            // 用原 DFS 复核。
            bool BidirQuery(const CopyNode* from, const CopyNode* to)
            {
                if (bidirStamp_ == std::numeric_limits<uint32_t>::max()) {
                    std::fill(fwdStamp_.begin(), fwdStamp_.end(), 0U);
                    std::fill(bwdStamp_.begin(), bwdStamp_.end(), 0U);
                    bidirStamp_ = 1U;
                } else {
                    ++bidirStamp_;
                }
                const uint32_t stamp = bidirStamp_;
                const size_t sourceTopo = topoIndex_[from->index];
                const size_t targetTopo = topoIndex_[to->index];
                fwdPending_.clear();
                bwdPending_.clear();
                fwdStamp_[from->index] = stamp;
                fwdPending_.push_back(from);
                bwdStamp_[to->index] = stamp;
                bwdPending_.push_back(to);
                while (!fwdPending_.empty() || !bwdPending_.empty()) {
                    if (!fwdPending_.empty()) {
                        const CopyNode* node = fwdPending_.back();
                        fwdPending_.pop_back();
                        for (const CopyNode* child : node->children) {
                            if (child == nullptr || child->index >= nodeCount_ || child->index >= topoIndex_.size()) {
                                continue;
                            }
                            if (child == to || bwdStamp_[child->index] == stamp) {
                                ++bidirMeetCount_;
                                return true;
                            }
                            if (topoIndex_[child->index] >= targetTopo || fwdStamp_[child->index] == stamp) {
                                continue;
                            }
                            fwdStamp_[child->index] = stamp;
                            fwdPending_.push_back(child);
                        }
                    }
                    if (!bwdPending_.empty()) {
                        const CopyNode* node = bwdPending_.back();
                        bwdPending_.pop_back();
                        for (const CopyNode* parent : node->parents) {
                            if (parent == nullptr || parent->index >= nodeCount_
                                || parent->index >= topoIndex_.size()) {
                                continue;
                            }
                            if (parent == from || fwdStamp_[parent->index] == stamp) {
                                ++bidirMeetCount_;
                                return true;
                            }
                            if (topoIndex_[parent->index] <= sourceTopo || bwdStamp_[parent->index] == stamp) {
                                continue;
                            }
                            bwdStamp_[parent->index] = stamp;
                            bwdPending_.push_back(parent);
                        }
                    }
                }
                ++bidirExhaustCount_;
                return false;
            }

            // 一次性构建 from 的正向可达闭包位图（不剪枝，含 from 自身）。后续同源查询
            // 直接做位测试。节点守卫与 DfsQuery 完全一致，保证答案等价。
            void BuildForwardClosure(const CopyNode* from)
            {
                ++closureRebuildCount_;
                closureBits_.assign((nodeCount_ + 63U) / 64U, 0U);
                closurePending_.clear();
                SetClosureBit(from->index);
                closurePending_.push_back(from);
                while (!closurePending_.empty()) {
                    const CopyNode* node = closurePending_.back();
                    closurePending_.pop_back();
                    for (const CopyNode* child : node->children) {
                        if (child == nullptr || child->index >= nodeCount_ || child->index >= topoIndex_.size()) {
                            continue;
                        }
                        if (IsClosureBitSet(child->index)) {
                            continue;
                        }
                        SetClosureBit(child->index);
                        closurePending_.push_back(child);
                    }
                }
            }

            bool IsClosureBitSet(size_t nodeIndex) const
            {
                return (closureBits_[nodeIndex >> 6U] & (1ULL << (nodeIndex & 63U))) != 0ULL;
            }

            void SetClosureBit(size_t nodeIndex) { closureBits_[nodeIndex >> 6U] |= (1ULL << (nodeIndex & 63U)); }

            size_t nodeCount_{0};
            const std::vector<size_t>& topoIndex_;
            std::vector<size_t> visitStamp_;
            size_t queryStamp_{0};
            size_t dfsQueryCount_{0}; // [诊断] 实际执行查询数（闭包、DFS、审计共用计数）
            std::chrono::steady_clock::time_point lastProgressLog_{std::chrono::steady_clock::now()};
            // 源闭包记忆：仅当同一源连续第 3 次被查询时才构建，1-2 次的源零额外成本。
            const CopyNode* closureFrom_{nullptr};
            size_t closureStreak_{0};
            bool closureValid_{false};
            bool closureDisabled_{false};
            std::vector<uint64_t> closureBits_;
            std::vector<const CopyNode*> closurePending_;
            std::vector<const CopyNode*> dfsPending_;
            size_t closureQueryCount_{0};
            size_t closureRebuildCount_{0};
            size_t closureBuildMs_{0};
            size_t closureAuditMismatchCount_{0};
            // 双向搜索状态：32 位 stamp 两张（前向/后向），溢出整体重置；挂起栈复用。
            std::vector<uint32_t> fwdStamp_;
            std::vector<uint32_t> bwdStamp_;
            std::vector<const CopyNode*> fwdPending_;
            std::vector<const CopyNode*> bwdPending_;
            uint32_t bidirStamp_{0};
            size_t bidirMeetCount_{0};
            size_t bidirExhaustCount_{0};
            size_t bidirAuditMismatchCount_{0};
            StreamTransferIndex transferIndex_;
            SyncConflictCheckStats& stats_;
        };

        // 薄包装：使调用点写作 IsReachable(from, to, checker) 而非 checker.IsReachable(from, to)，
        // 仅为下方校验点的可读性保留。
        bool IsReachable(const CopyNode* from, const CopyNode* to, ReachabilityChecker& reachable)
        {
            return reachable.IsReachable(from, to);
        }

        // 拷贝图中 parent->child 边的总数（仅供统计/诊断使用）。
        size_t CountCopyEdges(const CopiedGraph& graph)
        {
            size_t count = 0;
            for (const auto& node : graph.nodes) {
                if (node != nullptr) {
                    count += node->children.size();
                }
            }
            return count;
        }

        // 检测同一 bucket 内是否有单个 Post（byPost=true）或 ReceiveWait（byPost=false）
        // 被配对了多于一个对端。对 CheckBuckets 处理的通用 1:1 资源而言，这种多对一配对是非法的
        // （AIV SendFlag 扇出已在别处单独处理，不进入此处）。
        bool HasMultiplePeer(const std::vector<SyncPair>& pairs, bool byPost)
        {
            std::map<const CopyNode*, std::set<const CopyNode*>> peers;
            for (const SyncPair& pair : pairs) {
                if (!byPost && pair.receiveWaitCopy == nullptr) {
                    continue;
                }
                const CopyNode* key = byPost ? pair.postCopy : pair.receiveWaitCopy;
                const CopyNode* peer = byPost ? pair.receiveWaitCopy : pair.postCopy;
                peers[key].insert(peer);
            }
            return std::any_of(peers.begin(), peers.end(), [](const auto& entry) {
                return entry.second.size() > 1;
            });
        }

        // 判断资源是否为 AIV SendFlag/RecvFlag（基于 flag cell 的）类型，该类型由专用扇出
        // 检查器校验，而非通用 bucket 检查器。
        bool IsAivFlagResource(SyncResourceKind kind) { return kind == SyncResourceKind::AIV_FLAG; }

        HcclResult CheckAivFlagProducerOrdering(
            const AivFlagCellKey& cell, const AivFlagGroup& previousGroup, const AivFlagGroup& nextGroup,
            ReachabilityChecker& reachable, SyncConflictCheckStats& stats, bool silent)
        {
            for (const SyncPair* previousPair : previousGroup.pairs) {
                if (previousPair == nullptr || previousPair->wait == nullptr) {
                    return HCCL_E_INTERNAL;
                }
                if (IsReachable(previousPair->receiveWaitCopy, nextGroup.postCopy, reachable)) {
                    continue;
                }
                ++stats.conflictCount;
                if (!silent) {
                    HCCL_VM_ERROR(
                        "{} AIV flag resource has a many-to-one ordering conflict, "
                        "conflictType=many-to-one, producerTaskType=AIV_SEND_FLAG, "
                        "consumerTaskType=AIV_RECV_FLAG, cell={}, recvFlag={}, previousSendFlag={}, "
                        "nextSendFlag={}",
                        MakeErrorCodeText(ErrorCode::SYNC_RESOURCE_CONFLICT), DescribeAivFlagCell(cell),
                        previousPair->wait->Describe(), previousPair->post->Describe(), nextGroup.post->Describe());
                }
                return HCCL_E_INTERNAL;
            }
            return HCCL_SUCCESS;
        }

        HcclResult CheckAivFlagFanOutOrdering(
            const AivFlagCellKey& cell, const AivFlagGroup& previousGroup, const AivFlagGroup& nextGroup,
            ReachabilityChecker& reachable, SyncConflictCheckStats& stats, bool silent)
        {
            for (const SyncPair* previousPair : previousGroup.pairs) {
                if (previousPair == nullptr || previousPair->wait == nullptr) {
                    return HCCL_E_INTERNAL;
                }
                for (const SyncPair* nextPair : nextGroup.pairs) {
                    if (nextPair == nullptr || nextPair->wait == nullptr) {
                        return HCCL_E_INTERNAL;
                    }
                    if (IsReachable(previousPair->receiveWaitCopy, nextPair->startWaitCopy, reachable)) {
                        continue;
                    }
                    ++stats.conflictCount;
                    if (!silent) {
                        HCCL_VM_ERROR(
                            "{} AIV flag resource has a one-to-many ordering conflict, "
                            "conflictType=one-to-many, producerTaskType=AIV_SEND_FLAG, "
                            "consumerTaskType=AIV_RECV_FLAG, cell={}, flagValue={}, sendFlag={}, previousRecvFlag={}, "
                            "nextRecvFlag={}",
                            MakeErrorCodeText(ErrorCode::SYNC_RESOURCE_CONFLICT), DescribeAivFlagCell(cell),
                            nextGroup.flagValue, previousPair->post->Describe(), previousPair->wait->Describe(),
                            nextPair->wait->Describe());
                    }
                    return HCCL_E_INTERNAL;
                }
            }
            return HCCL_SUCCESS;
        }

        // AIV SendFlag/RecvFlag 资源的专用校验器。该类型允许一对多扇出（一个 SendFlag 可满足
        // 多个 RecvFlag），因此不能用通用 1:1 的 CheckBuckets 规则。同一 flag cell 的不同取值
        // 聚合在一起。不同 value 之间检查上一轮消费者到下一轮生产者的覆盖顺序，
        // 同一 value 的跨组之间还检查一对多的消费者启动顺序。
        //
        // 每个 cell 的检查分两阶段：
        //   1. 配对校验：在每个有等待方的 bucket 内，每个 RecvFlag 必须恰好匹配一个 SendFlag
        //      （无匹配或多匹配均判为冲突）。整个 cell 内没有任何 RecvFlag 的 SendFlag 是合法的
        //      仅生产方操作，跳过。
        //   2. 跨组顺序：把配对按 Post 折叠成带 value 的组，再按 post 的拓扑序排序后遍历。全局
        //      检查每个已匹配组的 ReceiveWait 是否能到达下一组的 Post；同一 value 内再检查其
        //      ReceiveWait 是否能到达下一组各 RecvFlag 的 StartWait。残留的（无 wait）post 也
        //      必须排在上一已匹配组之后。
        // 单个 flag cell 的完整校验（与原串行逻辑逐行一致）。cell 之间互不共享状态，
        // 供串行驱动与并行扫描共用；silent=true 时只判冲突不落错误日志（并行扫描用，
        // 出错后由串行复跑统一复现首个冲突的完整日志）。
        HcclResult CheckOneAivFlagCell(
            const AivFlagCellKey& cell, const std::vector<const SyncBucket*>& cellOwnedBuckets,
            const std::vector<size_t>& topoIndex, ReachabilityChecker& reachable, SyncConflictCheckStats& stats,
            bool silent)
        {
            std::map<const TaskNode*, AivFlagGroup> groupsByPost;
            bool cellHasWait = false;

            for (const SyncBucket* bucket : cellOwnedBuckets) {
                if (bucket == nullptr) {
                    return HCCL_E_INTERNAL;
                }

                if (!bucket->originalWaits.empty()) {
                    cellHasWait = true;
                    ++stats.checkedBucketCount;
                    std::map<const TaskNode*, std::set<const TaskNode*>> waitPosts;
                    for (const SyncPair& pair : bucket->pairs) {
                        if (pair.wait != nullptr) {
                            waitPosts[pair.wait].insert(pair.post);
                        }
                    }
                    for (const TaskNode* wait : bucket->originalWaits) {
                        const auto iter = waitPosts.find(wait);
                        if (iter == waitPosts.end() || iter->second.empty()) {
                            ++stats.conflictCount;
                            if (!silent) {
                                HCCL_VM_ERROR(
                                    "{} AIV flag resource has an unmatched consumer task, cell={}, "
                                    "consumerTaskType=AIV_RECV_FLAG, recvFlag={}",
                                    MakeErrorCodeText(ErrorCode::SYNC_RESOURCE_CONFLICT), DescribeAivFlagCell(cell),
                                    wait->Describe());
                            }
                            return HCCL_E_INTERNAL;
                        }
                        if (iter->second.size() > 1U) {
                            ++stats.conflictCount;
                            if (!silent) {
                                HCCL_VM_ERROR(
                                    "{} AIV flag resource has a many-to-one conflict, "
                                    "conflictType=many-to-one, producerTaskType=AIV_SEND_FLAG, "
                                    "consumerTaskType=AIV_RECV_FLAG, cell={}, recvFlag={}, matchingSendFlagCount={}",
                                    MakeErrorCodeText(ErrorCode::SYNC_RESOURCE_CONFLICT), DescribeAivFlagCell(cell),
                                    wait->Describe(), iter->second.size());
                            }
                            return HCCL_E_INTERNAL;
                        }
                    }
                }
            }

            // 同一 flag cell 内没有任何 RecvFlag 的 SendFlag 是合法的仅生产方操作，
            // 不存在需要校验的顺序关系。
            if (!cellHasWait) {
                return HCCL_SUCCESS;
            }

            // 阶段 2：跨组顺序。把该 cell 的所有配对按共享的 Post 折叠成 AivFlagGroup
            // （每个 Post 一组），再按 post 的拓扑序排序，以便按执行顺序遍历生产方组。
            for (const SyncBucket* bucket : cellOwnedBuckets) {
                for (const SyncPair& pair : bucket->pairs) {
                    auto iter = groupsByPost.find(pair.post);
                    if (iter == groupsByPost.end()) {
                        if (pair.resource == nullptr) {
                            return HCCL_E_INTERNAL;
                        }
                        AivFlagGroup group;
                        group.post = pair.post;
                        group.postCopy = pair.postCopy;
                        group.flagValue = pair.resource->flagValue;
                        iter = groupsByPost.emplace(pair.post, std::move(group)).first;
                    }
                    iter->second.pairs.push_back(&pair);
                }
            }

            std::vector<const AivFlagGroup*> groups;
            groups.reserve(groupsByPost.size());
            for (const auto& entry : groupsByPost) {
                const AivFlagGroup& group = entry.second;
                if (group.post == nullptr || group.postCopy == nullptr || group.postCopy->index >= topoIndex.size()) {
                    return HCCL_E_INTERNAL;
                }
                groups.push_back(&group);
            }
            std::sort(groups.begin(), groups.end(), [&topoIndex](const AivFlagGroup* lhs, const AivFlagGroup* rhs) {
                const size_t lhsTopo = topoIndex[lhs->postCopy->index];
                const size_t rhsTopo = topoIndex[rhs->postCopy->index];
                if (lhsTopo != rhsTopo) {
                    return lhsTopo < rhsTopo;
                }
                return lhs->post->GetNodeId() < rhs->post->GetNodeId();
            });

            // `lastMatchedGroup` 用于保留同一 cell 上全局的生产顺序检查；不同 value 的 RecvFlag
            // 可以并发启动，因此一对多顺序单独按 value 记录最近的 matched group。
            const AivFlagGroup* lastMatchedGroup = nullptr;
            std::map<int32_t, const AivFlagGroup*> lastMatchedGroupByValue;
            for (const AivFlagGroup* group : groups) {
                // 一组是否"已匹配"取决于其配对是否携带 wait。由构造（groupsByPost）可知同组所有
                // 配对共享同一 Post 且 wait 是否存在一致，故检查首条配对即可判定整组。
                const bool hasWait = !group->pairs.empty() && group->pairs.front()->wait != nullptr;
                if (!hasWait) {
                    if (lastMatchedGroup == nullptr) {
                        ++stats.conflictCount;
                        if (!silent) {
                            HCCL_VM_ERROR(
                                "{} AIV flag resource has an unmatched producer task before the first "
                                "matched pair, producerTaskType=AIV_SEND_FLAG, consumerTaskType=AIV_RECV_FLAG, "
                                "cell={}, sendFlag={}",
                                MakeErrorCodeText(ErrorCode::SYNC_RESOURCE_CONFLICT), DescribeAivFlagCell(cell),
                                group->post->Describe());
                        }
                        return HCCL_E_INTERNAL;
                    }
                    HcclResult ret
                        = CheckAivFlagProducerOrdering(cell, *lastMatchedGroup, *group, reachable, stats, silent);
                    if (ret != HCCL_SUCCESS) {
                        return ret;
                    }
                    continue;
                }

                if (lastMatchedGroup != nullptr) {
                    HcclResult ret
                        = CheckAivFlagProducerOrdering(cell, *lastMatchedGroup, *group, reachable, stats, silent);
                    if (ret != HCCL_SUCCESS) {
                        return ret;
                    }
                }

                const auto previousSameValue = lastMatchedGroupByValue.find(group->flagValue);
                if (previousSameValue != lastMatchedGroupByValue.end()) {
                    HcclResult ret = CheckAivFlagFanOutOrdering(
                        cell, *previousSameValue->second, *group, reachable, stats, silent);
                    if (ret != HCCL_SUCCESS) {
                        return ret;
                    }
                }
                lastMatchedGroup = group;
                lastMatchedGroupByValue[group->flagValue] = group;
            }
            return HCCL_SUCCESS;
        }

        HcclResult CheckAivFlagBuckets(
            const SyncBuckets& buckets, const std::vector<size_t>& topoIndex, ReachabilityChecker& reachable,
            SyncConflictCheckStats& stats, bool silent)
        {
            // 阶段 0：按 flag cell 收集 AIV_FLAG bucket（折叠 flagValue）。
            std::map<AivFlagCellKey, std::vector<const SyncBucket*>> cellBuckets;
            for (const auto& entry : buckets) {
                if (IsAivFlagResource(entry.first.kind)) {
                    cellBuckets[entry.first.flagCell].push_back(&entry.second);
                }
            }

            for (const auto& cellEntry : cellBuckets) {
                const HcclResult ret
                    = CheckOneAivFlagCell(cellEntry.first, cellEntry.second, topoIndex, reachable, stats, silent);
                if (ret != HCCL_SUCCESS) {
                    return ret;
                }
            }
            return HCCL_SUCCESS;
        }

        // 针对 1:1 严格 post/wait 资源（AICPU Notify、CCU CKE、AIV pipe-event SetFlag/WaitFlag）
        // 的通用逐 bucket 校验器。对每个资源 bucket 强制：
        //   - Post 数不少于 Wait 数；
        //   - 没有任何 Post/Wait 参与多于一个对端配对（HasMultiplePeer）；
        //   - 顺序覆盖约束：每个已匹配对的 ReceiveWait 必须能到达下一对的 Post 以及下一对的
        //     StartWait，使后继的生产/消费方不能越过先前同资源的操作；残留（未匹配）的 Post 也
        //     必须排在上一已匹配对的 ReceiveWait 之后。
        // AIV SendFlag/RecvFlag 因允许一对多扇出而在此排除（由 CheckAivFlagBuckets 处理）。
        // 单个 1:1 资源 bucket 的完整校验（与原串行逻辑逐行一致）。bucket 之间互不共享
        // 状态，供串行驱动与并行扫描共用；silent 语义同 CheckOneAivFlagCell。
        HcclResult CheckOneBucket(
            const SyncResourceKey& resource, const SyncBucket& bucket, ReachabilityChecker& reachable,
            SyncConflictCheckStats& stats, bool silent)
        {
            const std::vector<SyncPair>& pairs = bucket.pairs;

            const size_t postCount = bucket.originalPosts.size();
            const size_t waitCount = bucket.originalWaits.size();

            // AIV SendFlag/RecvFlag 由上方的专用扇出检查器处理。
            if (IsAivFlagResource(resource.kind)) {
                return HCCL_SUCCESS;
            }

            if (postCount < waitCount) {
                ++stats.checkedBucketCount;
                ++stats.conflictCount;
                if (!silent) {
                    HCCL_VM_ERROR(
                        "{} Sync resource has fewer producer tasks than consumer tasks, "
                        "producerTaskType={}, consumerTaskType={}, resource={}, producerCount={}, consumerCount={}",
                        MakeErrorCodeText(ErrorCode::SYNC_RESOURCE_CONFLICT), SyncPostTaskTypeName(resource.kind),
                        SyncWaitTaskTypeName(resource.kind), DescribeResource(resource), postCount, waitCount);
                }
                return HCCL_E_INTERNAL;
            }

            if (waitCount == 0U || pairs.size() <= 1U) {
                return HCCL_SUCCESS;
            }
            ++stats.checkedBucketCount;

            if (HasMultiplePeer(pairs, true) || HasMultiplePeer(pairs, false)) {
                ++stats.conflictCount;
                if (!silent) {
                    HCCL_VM_ERROR(
                        "{} Sync resource has multiple producer/consumer peers, "
                        "producerTaskType={}, consumerTaskType={}, resource={}, producerCount={}, consumerCount={}, "
                        "pairCount={}",
                        MakeErrorCodeText(ErrorCode::SYNC_RESOURCE_CONFLICT), SyncPostTaskTypeName(resource.kind),
                        SyncWaitTaskTypeName(resource.kind), DescribeResource(resource), postCount, waitCount,
                        pairs.size());
                }
                return HCCL_E_INTERNAL;
            }

            const SyncPair* lastPaired = nullptr;
            for (const SyncPair& pair : pairs) {
                if (pair.wait == nullptr) {
                    if (lastPaired == nullptr) {
                        ++stats.conflictCount;
                        if (!silent) {
                            HCCL_VM_ERROR(
                                "{} Sync resource has an unmatched producer task before the first matched "
                                "pair, producerTaskType={}, consumerTaskType={}, resource={}, producer={}",
                                MakeErrorCodeText(ErrorCode::SYNC_RESOURCE_CONFLICT),
                                SyncPostTaskTypeName(resource.kind), SyncWaitTaskTypeName(resource.kind),
                                DescribeResource(resource), pair.post->Describe());
                        }
                        return HCCL_E_INTERNAL;
                    }
                    if (!IsReachable(lastPaired->receiveWaitCopy, pair.postCopy, reachable)) {
                        ++stats.conflictCount;
                        if (!silent) {
                            HCCL_VM_ERROR(
                                "{} Sync resource has a many-to-one ordering conflict, "
                                "conflictType=many-to-one, producerTaskType={}, consumerTaskType={}, resource={}, "
                                "consumer={}, previousProducer={}, nextProducer={}",
                                MakeErrorCodeText(ErrorCode::SYNC_RESOURCE_CONFLICT),
                                SyncPostTaskTypeName(resource.kind), SyncWaitTaskTypeName(resource.kind),
                                DescribeResource(resource), lastPaired->wait->Describe(), lastPaired->post->Describe(),
                                pair.post->Describe());
                        }
                        return HCCL_E_INTERNAL;
                    }
                    continue;
                }

                if (lastPaired == nullptr) {
                    lastPaired = &pair;
                    continue;
                }

                const SyncPair& current = *lastPaired;
                const SyncPair& next = pair;
                if (current.receiveWaitCopy == nullptr) {
                    ++stats.conflictCount;
                    if (!silent) {
                        HCCL_VM_ERROR(
                            "{} Sync conflict checker has an invalid pair without a consumer completion node, "
                            "producerTaskType={}, consumerTaskType={}, resource={}, producer={}, consumer={}",
                            MakeErrorCodeText(ErrorCode::SYNC_RESOURCE_CONFLICT), SyncPostTaskTypeName(resource.kind),
                            SyncWaitTaskTypeName(resource.kind), DescribeResource(resource), current.post->Describe(),
                            current.wait->Describe());
                    }
                    return HCCL_E_INTERNAL;
                }
                if (!IsReachable(current.receiveWaitCopy, next.postCopy, reachable)) {
                    ++stats.conflictCount;
                    if (!silent) {
                        HCCL_VM_ERROR(
                            "{} Sync resource has a many-to-one ordering conflict, "
                            "conflictType=many-to-one, producerTaskType={}, consumerTaskType={}, resource={}, "
                            "order={}, "
                            "consumer={}, previousProducer={}, nextProducer={}",
                            MakeErrorCodeText(ErrorCode::SYNC_RESOURCE_CONFLICT), SyncPostTaskTypeName(resource.kind),
                            SyncWaitTaskTypeName(resource.kind), DescribeResource(resource), next.order,
                            current.wait->Describe(), current.post->Describe(), next.post->Describe());
                    }
                    return HCCL_E_INTERNAL;
                }
                if (!IsReachable(current.receiveWaitCopy, next.startWaitCopy, reachable)) {
                    ++stats.conflictCount;
                    if (!silent) {
                        HCCL_VM_ERROR(
                            "{} Sync resource has a one-to-many ordering conflict, "
                            "conflictType=one-to-many, producerTaskType={}, consumerTaskType={}, resource={}, "
                            "order={}, "
                            "producer={}, previousConsumer={}, nextConsumer={}",
                            MakeErrorCodeText(ErrorCode::SYNC_RESOURCE_CONFLICT), SyncPostTaskTypeName(resource.kind),
                            SyncWaitTaskTypeName(resource.kind), DescribeResource(resource), next.order,
                            current.post->Describe(), current.wait->Describe(), next.wait->Describe());
                    }
                    return HCCL_E_INTERNAL;
                }
                lastPaired = &pair;
            }
            return HCCL_SUCCESS;
        }

        HcclResult CheckBuckets(
            const SyncBuckets& buckets, ReachabilityChecker& reachable, SyncConflictCheckStats& stats, bool silent)
        {
            for (const auto& entry : buckets) {
                const HcclResult ret = CheckOneBucket(entry.first, entry.second, reachable, stats, silent);
                if (ret != HCCL_SUCCESS) {
                    return ret;
                }
            }
            return HCCL_SUCCESS;
        }
    } // namespace

    // 同步资源冲突检查的入口。
    // 流水线（从此处起最大调用深度 2）：收集遍历 -> 构建 post/wait bucket 与拷贝 DAG -> 对
    // DAG 做拓扑排序 -> 为每个配对绑定其拷贝节点 -> 先运行 AIV flag 扇出校验器，再运行通用
    // 1:1 校验器。统计经 `stats` 输出。
    HcclResult CheckSyncResourceConflict(const TaskNode* start, SyncConflictCheckStats* stats, const char* stageParent)
    {
        SyncConflictCheckStats localStats;
        if (start == nullptr) {
            return HCCL_E_PTR;
        }

        std::vector<const TaskNode*> originalNodes;
        HcclResult ret = HCCL_SUCCESS;
        {
            auto stageTimer = MakeSyncConflictStageTimer("CollectOriginalNodes", stageParent);
            ret = CollectOriginalNodes(start, originalNodes);
            if (ret != HCCL_SUCCESS) {
                return ret;
            }
            localStats.originalNodeCount = originalNodes.size();
            stageTimer.SetStatus("success");
        }

        SyncBuckets buckets;
        SyncParentMap syncParents;
        {
            auto stageTimer = MakeSyncConflictStageTimer("BuildSyncPairs", stageParent);
            ret = BuildSyncPairs(originalNodes, buckets, syncParents);
            if (ret != HCCL_SUCCESS) {
                return ret;
            }
            stageTimer.SetStatus("success");
        }

        CopiedGraph copiedGraph;
        {
            auto stageTimer = MakeSyncConflictStageTimer("BuildCopiedGraph", stageParent);
            ret = BuildCopiedGraph(originalNodes, syncParents, copiedGraph);
            if (ret != HCCL_SUCCESS) {
                return ret;
            }
            localStats.copiedNodeCount = copiedGraph.nodes.size();
            localStats.copiedEdgeCount = CountCopyEdges(copiedGraph);
            localStats.resourceBucketCount = buckets.size();
            stageTimer.SetStatus("success");
        }

        {
            auto stageTimer = MakeSyncConflictStageTimer("BindPairCopies", stageParent);
            for (auto& entry : buckets) {
                SyncBucket& bucket = entry.second;
                for (const TaskNode* post : bucket.originalPosts) {
                    CopyNode* postCopy = FindCompletionCopy(copiedGraph, post);
                    if (postCopy == nullptr) {
                        return HCCL_E_INTERNAL;
                    }
                    bucket.postCopies.insert(postCopy);
                }
                for (SyncPair& pair : bucket.pairs) {
                    pair.postCopy = FindCompletionCopy(copiedGraph, pair.post);
                    if (pair.postCopy == nullptr) {
                        return HCCL_E_INTERNAL;
                    }
                    if (pair.wait != nullptr) {
                        pair.startWaitCopy = FindStartCopy(copiedGraph, pair.wait);
                        pair.receiveWaitCopy = FindCompletionCopy(copiedGraph, pair.wait);
                        if (pair.startWaitCopy == nullptr || pair.receiveWaitCopy == nullptr) {
                            return HCCL_E_INTERNAL;
                        }
                    }
                }

                std::set<const TaskNode*> pairedPosts;
                for (const SyncPair& pair : bucket.pairs) {
                    pairedPosts.insert(pair.post);
                }
                for (const TaskNode* post : bucket.originalPosts) {
                    if (pairedPosts.count(post) == 0) {
                        SyncPair unmatchedPair;
                        unmatchedPair.resource = &entry.first;
                        unmatchedPair.post = post;
                        unmatchedPair.postCopy = FindCompletionCopy(copiedGraph, post);
                        if (unmatchedPair.postCopy == nullptr) {
                            return HCCL_E_INTERNAL;
                        }
                        bucket.pairs.push_back(unmatchedPair);
                    }
                }
                localStats.pairCount += bucket.pairs.size();
            }
            stageTimer.SetStatus("success");
        }

        std::vector<CopyNode*> topoOrder;
        std::vector<size_t> topoIndex;
        {
            auto stageTimer = MakeSyncConflictStageTimer("SortSyncPairs", stageParent);
            ret = BuildTopologicalOrder(copiedGraph, topoOrder);
            if (ret != HCCL_SUCCESS) {
                return ret;
            }
            topoIndex.resize(copiedGraph.nodes.size(), 0);
            for (size_t index = 0; index < topoOrder.size(); ++index) {
                topoIndex[topoOrder[index]->index] = index;
            }

            for (auto& entry : buckets) {
                std::vector<SyncPair>& pairs = entry.second.pairs;
                std::sort(pairs.begin(), pairs.end(), [&topoIndex](const SyncPair& lhs, const SyncPair& rhs) {
                    const size_t lhsPost = topoIndex[lhs.postCopy->index];
                    const size_t rhsPost = topoIndex[rhs.postCopy->index];
                    if (lhsPost != rhsPost) {
                        return lhsPost < rhsPost;
                    }
                    const size_t lhsWait = lhs.receiveWaitCopy == nullptr ? std::numeric_limits<size_t>::max() :
                                                                            topoIndex[lhs.receiveWaitCopy->index];
                    const size_t rhsWait = rhs.receiveWaitCopy == nullptr ? std::numeric_limits<size_t>::max() :
                                                                            topoIndex[rhs.receiveWaitCopy->index];
                    if (lhsWait != rhsWait) {
                        return lhsWait < rhsWait;
                    }
                    if (lhs.post->GetNodeId() != rhs.post->GetNodeId()) {
                        return lhs.post->GetNodeId() < rhs.post->GetNodeId();
                    }
                    const NodeId lhsWaitId = lhs.wait == nullptr ? INVALID_NODE_ID : lhs.wait->GetNodeId();
                    const NodeId rhsWaitId = rhs.wait == nullptr ? INVALID_NODE_ID : rhs.wait->GetNodeId();
                    return lhsWaitId < rhsWaitId;
                });
                for (size_t index = 0; index < pairs.size(); ++index) {
                    pairs[index].order = index + 1U;
                }
            }
            stageTimer.SetStatus("success");
        }

        // [优化] 校验阶段按 AIV flag cell 与 1:1 bucket 并行扫描。两类工作项互不共享可变
        // 状态（图结构/topoIndex 只读），每个工作线程各持一个 ReachabilityChecker。
        // 512p 1G 下可达性查询单线程 ~0.28ms/次、总计数千万级，是 SyncCheck/SyncConflict
        // 超时的主因；并行扫描后查询吞吐按核数扩展（上限 48 线程，224 核机器实测仍有富余）。
        // 语义保持：并行扫描以 silent 模式仅判定冲突；一旦发现冲突即丢弃并行统计，串行
        // 复跑原校验路径，保证首个冲突的错误日志、计数与返回值与纯串行版本完全一致。
        // 健康路径仅把各线程计数合并进 localStats（结果与串行一致：冲突数为 0、
        // checkedBucketCount 等为全量求和）。
        HcclResult checkRet = HCCL_SUCCESS;
        {
            auto stageTimer = MakeSyncConflictStageTimer("CheckSyncBuckets", stageParent);
            // 工作项 1：AIV flag cell；工作项 2：非 AIV flag 的 1:1 bucket。
            std::map<AivFlagCellKey, std::vector<const SyncBucket*>> cellBuckets;
            std::vector<std::pair<const SyncResourceKey*, const SyncBucket*>> bucketItems;
            bucketItems.reserve(buckets.size());
            for (const auto& entry : buckets) {
                if (IsAivFlagResource(entry.first.kind)) {
                    cellBuckets[entry.first.flagCell].push_back(&entry.second);
                } else {
                    bucketItems.emplace_back(&entry.first, &entry.second);
                }
            }
            std::vector<std::pair<const AivFlagCellKey*, const std::vector<const SyncBucket*>*>> cellItems;
            cellItems.reserve(cellBuckets.size());
            for (const auto& entry : cellBuckets) {
                cellItems.emplace_back(&entry.first, &entry.second);
            }

            const size_t totalItems = cellItems.size() + bucketItems.size();
            if (totalItems == 0U) {
                checkRet = HCCL_SUCCESS;
            } else {
                constexpr size_t syncScanWorkerCount = 48U;
                const size_t workerCount = std::min(syncScanWorkerCount, totalItems);
                std::atomic<size_t> nextItemIndex{0};
                std::atomic<bool> anyConflict{false};
                // 每线程独立统计；仅在整轮扫描无冲突时合并进 localStats。
                std::vector<SyncConflictCheckStats> workerStats(workerCount);
                std::vector<std::thread> workers;
                workers.reserve(workerCount);
                for (size_t worker = 0; worker < workerCount; ++worker) {
                    workers.emplace_back([&, worker]() {
                        // 惰性建 checker：无工作可做/快速退出的线程不付构建成本。
                        std::unique_ptr<ReachabilityChecker> checker;
                        auto ensureChecker = [&]() {
                            if (checker == nullptr) {
                                checker
                                    = std::make_unique<ReachabilityChecker>(topoOrder, topoIndex, workerStats[worker]);
                            }
                        };
                        while (!anyConflict.load(std::memory_order_relaxed)) {
                            const size_t index = nextItemIndex.fetch_add(1U);
                            if (index >= totalItems) {
                                break;
                            }
                            ensureChecker();
                            const HcclResult itemRet = index < cellItems.size() ?
                                                           CheckOneAivFlagCell(
                                                               *cellItems[index].first, *cellItems[index].second,
                                                               topoIndex, *checker, workerStats[worker], true) :
                                                           CheckOneBucket(
                                                               *bucketItems[index - cellItems.size()].first,
                                                               *bucketItems[index - cellItems.size()].second, *checker,
                                                               workerStats[worker], true);
                            if (itemRet != HCCL_SUCCESS) {
                                anyConflict.store(true, std::memory_order_relaxed);
                                break;
                            }
                        }
                    });
                }
                for (std::thread& worker : workers) {
                    worker.join();
                }
                if (anyConflict.load()) {
                    // 串行复跑：完整复现首个冲突的错误日志与统计口径（并行统计作废）。
                    ReachabilityChecker reachable(topoOrder, topoIndex, localStats);
                    checkRet = CheckAivFlagBuckets(buckets, topoIndex, reachable, localStats, false);
                    if (checkRet == HCCL_SUCCESS) {
                        checkRet = CheckBuckets(buckets, reachable, localStats, false);
                    }
                } else {
                    for (const SyncConflictCheckStats& workerStat : workerStats) {
                        localStats.checkedBucketCount += workerStat.checkedBucketCount;
                        localStats.conflictCount += workerStat.conflictCount;
                        localStats.transferIndexQueryCount += workerStat.transferIndexQueryCount;
                        localStats.transferIndexHitCount += workerStat.transferIndexHitCount;
                        localStats.transferIndexFallbackCount += workerStat.transferIndexFallbackCount;
                        localStats.transferIndexBudgetFallbackCount += workerStat.transferIndexBudgetFallbackCount;
                        localStats.transferIndexAuditCount += workerStat.transferIndexAuditCount;
                        localStats.transferIndexMismatchCount += workerStat.transferIndexMismatchCount;
                    }
                    checkRet = HCCL_SUCCESS;
                }
            }
            stageTimer.SetStatus(checkRet == HCCL_SUCCESS ? "success" : "failed");
        }
        ret = checkRet;
        if (stats != nullptr) {
            *stats = localStats;
        }
        return ret;
    }
} // namespace TaskGraphGeneratorV3
} // namespace HcclSim
