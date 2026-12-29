/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CHECKER_TASK_GRAPH_GENERATOR_V3_TASK_GRAPH_REACHABILITY_SHARD_V3_H
#define CHECKER_TASK_GRAPH_GENERATOR_V3_TASK_GRAPH_REACHABILITY_SHARD_V3_H

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <vector>

#include "hccl_types.h"
#include "task_def_v3.h"
#include "task_graph_reachability_v3.h"

namespace HcclSim {
namespace TaskGraphGeneratorV3 {

    /**
     * @brief 阶段一（压缩图构建）模式，由 REACHABILITY_COMPRESSED_MODE 控制，默认 auto。
     *
     * 生产路径不设置环境变量即走 auto，代码按图规模自动分流，无需人工配置。
     * fold/hub/verify 保留为工程手段（回退/强制/裁判），生产均不需要设置。
     *
     * auto ：默认模式（按图自动选择）：全图节点数 ≥ HUB_AUTO_MIN_GRAPH_NODES 时按
     *        hub 构建（大图收益所在），不足时按 fold 构建（AICPU/CCU 窄图保持与旧
     *        路径逐位一致的既有行为，连 refs 统计趟都省掉）。GetCompressedMode()
     *        返回自动解析后的实际模式。
     * hub  ：选择性折叠。refs≥2 且 frontier≥阈值的非内存节点（hub）保留为压缩行，
     *        其父引用只留一条到 hub 的边；refs1 链照旧折叠。边数从乘法放大降为
     *        加法量级，传播矩阵行数 = 内存节点数 + hub 行数。窄图无节点达标时
     *        hubRowCount=0，逐位退化为 fold。
     * fold ：旧折叠路径（永久保留，一键回退）。压缩图只给内存节点分配行，非内存节点的
     *        frontier 折叠进每个父引用，边数 = Σ refs×slice，大图下可达十亿级。
     * verify：双跑逐位裁判。同时构建 fold/hub 两份压缩图，每次闭包构建两边各跑一遍并
     *        逐位比对，不一致即报错返回——hub 已在真实 128 卡数据上验收通过（零
     *        mismatch）；本模式保留为回归/排障手段（构图逻辑变更后临时复核）。
     *
     * raw  ：[隔离实验项] 不压缩（原图 CSR 直传，行数=全图节点数）。仅作 hub 的
     *        对拍对照与研究用途，默认关闭；其传播固定搭配 plain 矩阵（惰性物化）。
     *        旧写法 REACHABILITY_COMPRESSED_MODE=plain 作别名兼容（WARN 引导到
     *        raw + REACHABILITY_PLAIN_MODE=1）。
     *
     * 【阶段二：矩阵分配策略】与压缩策略正交，由 REACHABILITY_PLAIN_MODE 控制：
     * 预分配（默认）：传播矩阵 行数×stride 连续预分配+清零，行直取（行号×stride）。
     * plain（=1）  ：矩阵按需分配——先 reserve 虚拟空间，行首写时才物化该行的零化
     *        区域占物理页，冷行（本片不可达任何目标的行）永不物化零成本。只决定
     *        "行的物理内存何时分配、放在哪"，不碰传播数学与行空间语义，可叠加在
     *        fold/hub/auto/verify 任意压缩策略之上，结论与预分配逐位一致。
     */
    enum class ReachabilityCompressedMode : uint8_t { FOLD = 0U, HUB = 1U, VERIFY = 2U, RAW = 3U, AUTO = 4U };

    /**
     * @brief auto 模式按 hub 构建的全图节点数下限。
     *
     * 低于该规模视为窄图（AICPU/CCU/UT 合成图典型形态）：hub 收益（扇入复印消除）
     * 在小图上无感，且 fold 是久经验证的旧路径——按 fold 构建保证小图行为与历史
     * 逐位一致。128 卡 AIV 大图节点数百万级，稳定高于阈值走 hub。
     */
    constexpr size_t HUB_AUTO_MIN_GRAPH_NODES = 10000U;

    /**
     * @brief 分片闭包矩阵的线程级复用缓冲区（支持两种矩阵分配策略）。
     *
     * 大图按卡分片校验时，BuildClosureForNodes 每卡调用一次。历史实现每次
     * 调用都新建 内存节点数×wordCount 的逐行零散矩阵并全量清零，判完即
     * 析构，内存节点数百万级时 malloc/memset/free 与可达传播同量级。
     * 本缓冲区在一个线程内跨卡复用，矩阵分配策略（阶段二）二选一：
     *
     *   - 预分配（默认）：matrixData 单块连续分配，行 i 起始于 i*strideWords
     *     （stride 单调增长，扩容时整块重建清零）；rowArenaOffset 为空；
     *   - plain（按需分配，REACHABILITY_PLAIN_MODE=1）：matrixData 作 arena，
     *     虚拟空间一次 reserve（不触物理页），行首写时才把该行零化区域
     *     resize 物化，行地址经 rowArenaOffset 间接；冷行永不物化零成本。
     *
     * 两种策略共用热行机制：传播只写"热行"（能到达本卡任一目标节点的行），
     * 调用结束仅按 hotRows/touchedTargetCols 精确复位，不做全量清零。
     *
     * 【核心不变量】任意两次 BuildClosureForNodes 调用之间：预分配策略下
     * matrixData 全零；plain 策略下 matrixData 逻辑清空（空）、rowArenaOffset
     * 全 NONE；rowHotFlags 全 0、targetCols 全 INVALID、hotRows/
     * touchedTargetCols 为空。调用内只写热行与受管条目，结束后按清单精确
     * 复位，不变量闭合。
     *
     * 线程安全：每个工作线程必须持有自己的 scratch，禁止跨线程共享；
     * builder 本体仍保持 Init 后只读，scratch 由调用侧注入。
     */
    struct ShardMatrixScratch {
        std::vector<uint64_t> matrixData; /**< 预分配：连续矩阵行 i 位于 i*strideWords；plain：物化行 arena */
        std::vector<uint8_t> rowHotFlags;        /**< 行热标记：本次调用内该行是否写过非零位 */
        std::vector<uint32_t> hotRows;           /**< 本次调用写热的行号清单（复位依据） */
        std::vector<uint32_t> targetCols;        /**< 压缩行号 -> 分片列号查找表（调用间复位） */
        std::vector<uint32_t> touchedTargetCols; /**< 本次调用写过的 targetCols 条目清单 */
        std::vector<size_t> rowArenaOffset; /**< plain 矩阵：行在 arena 中的偏移（预分配时为空） */
        size_t strideWords{0};              /**< 行步长（word 数），单调增长 */
        size_t rowCount{0};                 /**< 行数，与 builder 上下文一致 */
    };

    /**
     * @brief 可达闭包按卡分块构建的节点数阈值。
     *
     * 主图可达节点总数超过该阈值时，内存冲突检查不再走全图一次性闭包，
     * 而是按内存归属卡拆成 全部内存节点×单卡宽度 的分片矩阵逐卡构建、
     * 即算即查即释放，降低峰值内存。
     */
    // constexpr size_t REACHABILITY_SHARD_NODE_THRESHOLD = 10000U;
    constexpr size_t REACHABILITY_SHARD_NODE_THRESHOLD = 1U;

    /**
     * @brief 按卡分片校验启用多线程并行的卡数阈值。
     *
     * 参与校验的内存归属卡数超过该值时，分片闭包构建与候选对判定按卡
     * 多线程并行执行，线程数 = min(空余线程数, 卡数, 工作线程数上限)
     * 动态决定（空余线程数见 task_graph_mem_conflict_v3.cc 的
     * GetIdleThreadCount）；不超过该值时保持串行逐卡，避免小规模场景
     * 引入线程创建开销。各卡分片相互独立、零交互，结果按卡序合并，
     * 结论与串行一致。
     */
    constexpr size_t SHARDED_REACHABILITY_PARALLEL_RANK_THRESHOLD = 1U;

    /**
     * @brief 按卡分片校验多线程并行的工作线程数上限。
     *
     * 并行时线程数 = min(空余线程数, 卡数, 该上限)（主线程同样参与）。
     * 上限固定为 8：数百卡大图场景限制并发构建分片矩阵的内存峰值与
     * 线程调度开销，避免空载主机上一次创建过多线程挤占其他流程。
     */
    constexpr size_t SHARDED_REACHABILITY_MAX_WORKER_THREADS = 8U;

    /**
     * @brief 大图分块可达闭包构建器。
     *
     * 全图 BFS 收集、Kahn 拓扑排序与数据搬运节点编号只执行一次，随后构建
     * 内存节点诱导压缩图（只在数据搬运节点之间保留边，非内存同步节点折叠进
     * 压缩边，构建全程迭代无递归）。之后可按目标节点子集反复构建闭包：
     * 每个分片的临时矩阵为 全部内存节点×目标节点数（行数不随非内存同步
     * 节点数增长），输出闭包（复用 ReachabilityClosure）只包含目标节点
     * 之间的可达性，查询走老文件已有的 IsReachable()。
     *
     * 线程安全：Init 完成后内部上下文只读（压缩图 CSR 同样只读），
     * BuildClosureForNodes 为 const 方法且不修改共享状态，可安全地按卡
     * 多线程并发调用；卡数超过 SHARDED_REACHABILITY_PARALLEL_RANK_THRESHOLD
     * 时内存冲突检查即按此方式并行。
     *
     * 使用示例：
     * @code
     *   ReachabilityShardBuilder builder;
     *   ret = builder.Init(mainStart);
     *   ReachabilityClosure closure;
     *   ret = builder.BuildClosureForNodes({nodeId1, nodeId2}, closure);
     *   ret = IsReachable(closure, nodeId1, nodeId2, isReachable);
     * @endcode
     */
    class ReachabilityShardBuilder {
    public:
        ReachabilityShardBuilder();
        ~ReachabilityShardBuilder();
        ReachabilityShardBuilder(const ReachabilityShardBuilder&) = delete;
        ReachabilityShardBuilder& operator=(const ReachabilityShardBuilder&) = delete;

        /**
         * @brief 构建全图上下文（BFS 收集可达节点、Kahn 拓扑排序、数据搬运节点编号）。
         * @param start 输入：主图起始节点。
         * @return 成功返回 HCCL_SUCCESS，图结构非法返回相应错误码。
         * @note 重复调用会丢弃上一次结果并重新构建；不要与其他方法并发调用。
         */
        HcclResult Init(const TaskNode* start);

        /**
         * @brief 获取主图可达的任务节点总数（不含起始节点）。
         * @return 节点总数；尚未初始化时返回 0。
         */
        size_t GetNodeCount() const;

        /**
         * @brief 为目标节点子集构建分片可达闭包。
         * @param targetNodeIds 输入：目标节点 ID 列表，允许重复，必须均为数据搬运任务节点。
         * @param closure       输出：目标节点之间的可达闭包，单个分片用完即弃以释放内存。
         * @return 成功返回 HCCL_SUCCESS，未初始化或目标节点非法返回相应错误码。
         * @note 目标节点按 nodeId 升序去重后顺序编号，保证分片闭包的列顺序确定；
         *       Init 后可多线程并发调用本方法（内部状态只读）。
         *       本重载每次调用使用一份临时矩阵缓冲（建完即弃），行为与历史一致；
         *       按卡逐次调用的大图路径请使用带 ShardMatrixScratch 的重载以复用矩阵。
         */
        HcclResult BuildClosureForNodes(const std::vector<NodeId>& targetNodeIds, ReachabilityClosure& closure) const;

        /**
         * @brief 为目标节点子集构建分片可达闭包（复用外部注入的矩阵缓冲区）。
         * @param targetNodeIds 输入：目标节点 ID 列表，允许重复，必须均为数据搬运任务节点。
         * @param closure       输出：目标节点之间的可达闭包，单个分片用完即弃以释放内存。
         * @param scratch       输入/输出：线程级复用的矩阵缓冲区（见 ShardMatrixScratch 不变量），
         *                      同一线程内跨卡复用可省掉逐次 malloc/全量清零/free。
         * @return 成功返回 HCCL_SUCCESS，未初始化或目标节点非法返回相应错误码。
         * @note 与无 scratch 重载的结果逐位一致；scratch 必须为本线程独占，禁止跨线程共享。
         */
        HcclResult BuildClosureForNodes(
            const std::vector<NodeId>& targetNodeIds, ReachabilityClosure& closure, ShardMatrixScratch& scratch) const;

        /**
         * @brief 按最大目标节点数预分配 scratch 矩阵，避免逐次按需扩容。
         * @param scratch        输出：线程级复用的矩阵缓冲区。
         * @param maxTargetCount 输入：本线程将处理的各分片中最大的目标节点数。
         * @return 成功返回 HCCL_SUCCESS；builder 未初始化返回相应错误码。
         * @note 预分配后各分片（targetCount ≤ maxTargetCount）全程零重建，buffer 尺寸
         *       恒为 压缩行数 × maxWordCount；行数取 builder 固定的压缩行数（hub 模式
         *       为 内存节点数+hub 行数），列 stride = ceil(maxTargetCount/64)，列数更小的
         *       分片按 stride 复用，只读写前 wordCount 个 word，语义与按需扩容完全一致。
         */
        HcclResult PrepareScratch(ShardMatrixScratch& scratch, size_t maxTargetCount) const;

        /**
         * @brief 获取压缩图的行数（fold 模式 = 内存节点数；hub 模式 = 内存节点数 + hub 行数）。
         * @return 压缩行数；尚未初始化时返回 0。
         */
        size_t GetCompressedRowCount() const;

        /**
         * @brief 获取压缩图的 CSR 边数（hub 模式收益的核心指标）。
         * @return 压缩边数；尚未初始化时返回 0。
         */
        size_t GetCompressedEdgeCount() const;

        /**
         * @brief 获取压缩图中 hub 行数（fold 模式恒为 0）。
         * @return hub 行数；尚未初始化时返回 0。
         */
        size_t GetHubRowCount() const;

        /**
         * @brief 获取当前压缩图构建模式（环境变量解析结果）。
         * @return 构建模式；尚未初始化时返回默认 AUTO。
         */
        ReachabilityCompressedMode GetCompressedMode() const;

        /**
         * @brief 获取阶段二矩阵分配策略是否为 plain（按需分配/惰性物化）。
         *
         * 由 REACHABILITY_PLAIN_MODE=1 启用，与压缩策略正交；raw 实验路径
         * 的传播固定使用惰性物化矩阵，与该开关状态无关。
         * @return true=plain 矩阵（按需分配）；false=预分配连续矩阵（默认）。
         */
        bool IsPlainMatrixEnabled() const;

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_; /**< pimpl 实现指针，屏蔽内部上下文结构 */
    };

} // namespace TaskGraphGeneratorV3
} // namespace HcclSim

#endif // CHECKER_TASK_GRAPH_GENERATOR_V3_TASK_GRAPH_REACHABILITY_SHARD_V3_H
