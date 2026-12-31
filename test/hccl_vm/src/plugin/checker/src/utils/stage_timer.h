/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CHECKER_STAGE_TIMER_H
#define CHECKER_STAGE_TIMER_H

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "sim_log.h"

namespace HcclSim {

/** @brief 进程内存快照（单位 KB），读取失败时各字段保持 0。 */
struct ProcessMemoryKb {
    uint64_t rssKb{0}; /**< 当前驻留物理内存（VmRSS）。 */
    uint64_t hwmKb{0}; /**< 历史峰值物理内存（VmHWM），单调递增。 */
};

/**
 * @brief 从 /proc/self/status 一次性读取进程当前与峰值物理内存（VmRSS/VmHWM）。
 * 读取失败（非 Linux 环境等）返回全 0，不影响正常流程；多线程并发调用安全（只读系统文件）。
 * 相邻阶段 hwmKb 的差值即该阶段新推高的峰值内存，可用于定位哪个阶段的峰值贡献最大。
 */
inline ProcessMemoryKb ReadProcessMemoryKb()
{
    ProcessMemoryKb memory;
    std::ifstream statusFile("/proc/self/status");
    std::string line;
    while (std::getline(statusFile, line)) {
        const size_t valueBegin = line.find_first_of("0123456789");
        if (valueBegin == std::string::npos) {
            continue;
        }
        if (line.compare(0, 6, "VmRSS:") == 0) {
            memory.rssKb = static_cast<uint64_t>(std::strtoull(line.c_str() + valueBegin, nullptr, 10));
        } else if (line.compare(0, 6, "VmHWM:") == 0) {
            memory.hwmKb = static_cast<uint64_t>(std::strtoull(line.c_str() + valueBegin, nullptr, 10));
        }
    }
    return memory;
}

/** @brief 单个阶段的计时记录：日志输出与聚合统计共用同一数据结构。 */
struct StageRecord {
    std::string stage;
    std::string status;
    uint64_t costNs{0};
    uint64_t rssKb{0};     // 阶段结束时 VmRSS
    uint64_t hwmKb{0};     // 阶段结束时 VmHWM
    int64_t rssDeltaKb{0}; // 阶段结束 RSS 减去阶段开始 RSS
    std::string extra;     // 计数明细（可选）
};

/** @brief StageTimer 的可配选项：日志级别/前缀、父阶段、是否带内存、是否写入聚合 sink。 */
struct StageTimerOptions {
    bool infoLevel{true};                    // false 时走 DEBUG（高频阶段防刷屏）
    bool withMemory{true};                   // 是否采集 rssKb/hwmKb/rssDeltaKb
    const char* logPrefix{"Stage finished"}; // 日志前缀，保留各调用方的可 grep 性
    const char* defaultStatus{"success"};    // 析构前未 SetStatus 时使用的状态
    const char* parent{""};                  // 父阶段；空表示最外层，分析工具据此区分大小阶段
    std::vector<StageRecord>* sink{nullptr}; // 非空时额外把记录写入该容器，供跨图聚合
};

/**
 * @brief checker 专用统一阶段计时器（RAII）。
 *
 * 覆盖三类用法：
 *  1. RAII 作用域计时（算子级外层阶段、AIV 分阶段展开）；
 *  2. 手动起点计时（静态 Log，适用于 start 已提前保存的场景，如内存冲突检查）；
 *  3. 聚合计时（options.sink 收集 StageRecord，配合 SummarizeStageRecords 打汇总）。
 *
 * 日志格式统一："{logPrefix}, stage=..., status=..., costMs=..., rssKb=..., hwmKb=...,
 * rssDeltaKb=..., parent=..., {extra}"，parent 和 extra 为空时省略。parent 非空表示小阶段，
 * 分析工具只对 parent 为空的大阶段计算总耗时；新增子阶段只需设置 parent，无需修改分析脚本。
 */
class StageTimer {
public:
    using Clock = std::chrono::steady_clock;

    explicit StageTimer(std::string stage, StageTimerOptions options = {})
        : options_(options),
          stage_(std::move(stage)),
          status_(options.defaultStatus),
          start_(Clock::now()),
          startRssKb_(options.withMemory ? ReadProcessMemoryKb().rssKb : 0)
    {}

    ~StageTimer() { End(); }

    StageTimer(const StageTimer&) = delete;
    StageTimer& operator=(const StageTimer&) = delete;

    void SetStatus(const char* status) { status_ = status; }

    void SetExtra(std::string extra) { extra_ = std::move(extra); }

    void End()
    {
        if (finished_) {
            return;
        }
        finished_ = true;
        EmitRecord(BuildRecord(Clock::now()), options_);
    }

    /**
     * @brief 手动起点变体：start 由调用方提前保存（例如同一函数内顺序执行的多个子阶段）。
     * 语义与 RAII 版本一致：打一行日志，可选写 sink。手动起点没有记录起点 RSS，rssDeltaKb 保持 0。
     */
    static void
    Log(const char* stage, const char* status, Clock::time_point start, std::string extra = "",
        StageTimerOptions options = {})
    {
        StageRecord record;
        record.stage = stage;
        record.status = status;
        record.costNs
            = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count());
        if (options.withMemory) {
            const ProcessMemoryKb memory = ReadProcessMemoryKb();
            record.rssKb = memory.rssKb;
            record.hwmKb = memory.hwmKb;
        }
        record.extra = std::move(extra);
        EmitRecord(record, options);
    }

private:
    StageRecord BuildRecord(Clock::time_point end) const
    {
        StageRecord record;
        record.stage = stage_;
        record.status = status_;
        record.costNs
            = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(end - start_).count());
        if (options_.withMemory) {
            const ProcessMemoryKb memory = ReadProcessMemoryKb();
            record.rssKb = memory.rssKb;
            record.hwmKb = memory.hwmKb;
            record.rssDeltaKb = static_cast<int64_t>(memory.rssKb) - static_cast<int64_t>(startRssKb_);
        }
        record.extra = extra_;
        return record;
    }

    static void EmitRecord(const StageRecord& record, const StageTimerOptions& options)
    {
        if (options.sink != nullptr) {
            options.sink->push_back(record);
        }
        constexpr uint64_t nsPerMs = 1000000ULL;
        const uint64_t costMs = record.costNs / nsPerMs;
        std::string extra;
        if (options.parent != nullptr && options.parent[0] != '\0') {
            extra = std::string("parent=") + options.parent;
        }
        if (!record.extra.empty()) {
            if (!extra.empty()) {
                extra += ", ";
            }
            extra += record.extra;
        }
        if (options.infoLevel) {
            if (extra.empty()) {
                HCCL_VM_INFO(
                    "{}, stage={}, status={}, costMs={}, rssKb={}, hwmKb={}, rssDeltaKb={}", options.logPrefix,
                    record.stage, record.status, costMs, record.rssKb, record.hwmKb, record.rssDeltaKb);
            } else {
                HCCL_VM_INFO(
                    "{}, stage={}, status={}, costMs={}, rssKb={}, hwmKb={}, rssDeltaKb={}, {}", options.logPrefix,
                    record.stage, record.status, costMs, record.rssKb, record.hwmKb, record.rssDeltaKb, extra);
            }
        } else {
            if (extra.empty()) {
                HCCL_VM_DEBUG(
                    "{}, stage={}, status={}, costMs={}, rssKb={}, hwmKb={}, rssDeltaKb={}", options.logPrefix,
                    record.stage, record.status, costMs, record.rssKb, record.hwmKb, record.rssDeltaKb);
            } else {
                HCCL_VM_DEBUG(
                    "{}, stage={}, status={}, costMs={}, rssKb={}, hwmKb={}, rssDeltaKb={}, {}", options.logPrefix,
                    record.stage, record.status, costMs, record.rssKb, record.hwmKb, record.rssDeltaKb, extra);
            }
        }
    }

    StageTimerOptions options_;
    std::string stage_;
    const char* status_{nullptr};
    Clock::time_point start_;
    uint64_t startRssKb_{0};
    bool finished_{false};
    std::string extra_;
};

/** @brief 同名阶段跨记录聚合后的汇总项。 */
struct StageSummaryItem {
    uint64_t totalNs{0};
    size_t count{0};
    uint64_t peakHwmKb{0};
};

/** @brief 按阶段名聚合 StageRecord：跨图累计耗时、次数、峰值内存（VmHWM 最大值）。 */
inline std::map<std::string, StageSummaryItem> SummarizeStageRecords(const std::vector<StageRecord>& records)
{
    std::map<std::string, StageSummaryItem> summaries;
    for (const StageRecord& record : records) {
        StageSummaryItem& item = summaries[record.stage];
        item.totalNs += record.costNs;
        ++item.count;
        item.peakHwmKb = std::max(item.peakHwmKb, record.hwmKb);
    }
    return summaries;
}

/** @brief 把聚合结果渲染成多行文本（每行 "  stage: costMs=X, count=N, peakHwmKb=Y"）。 */
inline std::string DescribeStageSummaries(const std::map<std::string, StageSummaryItem>& summaries)
{
    std::ostringstream text;
    bool first = true;
    constexpr uint64_t nsPerMs = 1000000ULL;
    for (const auto& entry : summaries) {
        if (!first) {
            text << "\n";
        }
        first = false;
        text << "  " << entry.first << ": costMs=" << (entry.second.totalNs / nsPerMs)
             << ", count=" << entry.second.count << ", peakHwmKb=" << entry.second.peakHwmKb;
    }
    return text.str();
}

} // namespace HcclSim

#endif // CHECKER_STAGE_TIMER_H
