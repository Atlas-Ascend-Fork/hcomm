/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SIM_OP_DB_TYPES_H
#define SIM_OP_DB_TYPES_H

#include <string>
#include <vector>

#include "sim_capacity_limits.h"

// 本 DB 头不 include sim_common_defs.h：checker 内部头 task_meta_defs.h 与它共用
// include guard（HCCL_COMMON_DEFS_H，二者互斥）
// 值必须与 AivCommInfoLayout::URMA_MAX_RANK_SIZE 一致。
constexpr uint32_t AIV_URMA_OUTPUT_PEER_OFFSET_CAP = 1024;

namespace sim::operation {
enum class OpTaskStatus : uint8_t {
    PENDING = 0U,
    SUCCESS = 1U,
    FAILED = 2U,
};

inline bool IsOpTaskPending(uint8_t status) { return status == static_cast<uint8_t>(OpTaskStatus::PENDING); }
inline bool IsOpTaskSuccess(uint8_t status) { return status == static_cast<uint8_t>(OpTaskStatus::SUCCESS); }
inline bool IsOpTaskFailed(uint8_t status) { return status == static_cast<uint8_t>(OpTaskStatus::FAILED); }
enum class DbType {
    SQLITE3,
};
struct DBConfig {
    DbType type = DbType::SQLITE3;
    std::string dbPath = "data/hccl_vm_data.db";
    std::string host;
    uint16_t port = 0;
    std::string user;
    std::string password;
    std::string database;
};

struct OpDetailTab {
    uint32_t id;       // PK (自增)
    uint32_t pid;      // proxy 进程 ID
    uint32_t deviceId; // 物理设备 ID（全局唯一，内部逻辑统一使用）
    uint32_t rankId;   // 通信域内 rank ID
    uint64_t commId;   // 通信域成员 ID，FK -> Communicator.id
    uint32_t opIter;   // 算子迭代次数 (从 0 开始)
    uint32_t syncIter; // 所属 sync 周期 (从 0 开始)   // todo 可删

    uint64_t streamId;              // streamId
    uint32_t root;                  // root
    uint32_t opExpansionMode;       // 算子执行模式 0: ccu, 1: aicpu, 2: aiv
    uint32_t devType;               // 设备类型
    uint32_t rankSize;              // ransize
    uint32_t srcRank;               // srcRank
    uint32_t dstRank;               // dstRank
    std::vector<uint8_t> opDetail;  // BLOB
    std::vector<uint8_t> opExtInfo; // BLOB
    char algorithmName[128];        // 算法选择结果(日志截取回填, last-wins)
    // UB 多 channel(jetty)数, proxy 侧取环境变量 HCCL_UB_MULTI_CHANNEL_NUM
    // (未设置/非法回落 1 = 不使能多 jetty); 轻量性能仿真插件按该值折算端口带宽利用率
    uint32_t ubMultiChannelNum{HcclSim::HCCL_VM_UB_MULTI_CHANNEL_NUM_DEFAULT};
    // 算子完成(出栈)序号: 算子桩退栈时按进程内单调递增计数器打标(从 1 起, 0=未打标)。
    // 嵌套调用(如算子内部 LaunchWarmupVOperator 再入 alltoallv)时 opIter 是入栈/开始序,
    // 与真实执行完成序相反; checker 按 endSeq 聚簇排序保证"先出栈的任务图在前"。
    uint32_t endSeq{0};
    // 算子实际生效的确定性等级：0=非确定 1=确定 2=严格保序，0xFFFFFFFF=未知。
    uint32_t deterministicLevel{0xFFFFFFFFu};
    // ACLGraph 仅捕获、尚未回放的记录不属于执行序列。普通算子和已开始回放的算子为 0。
    uint32_t captureOnly{0};
};

struct OpMemInfoTab {
    uint32_t id;         // PK (自增)
    uint32_t opDetailId; // FK，关联 OpDetailTab
    uint64_t inputAddr;
    uint64_t inputSize;
    uint64_t outputAddr;
    uint64_t outputSize;
    uint64_t cclAddr;
    uint64_t cclSize;
    // 卡死检测计数槽(head/tail/addOne)地址与大小: 业务(hcomm)按通信域分配的 DFX 内存,
    // 算子会对它做 4 字节 int32 SUM 归约并产生 task, 未登记时 checker 无法解析该地址。
    // counterAddr 为仿真设备虚拟地址(与 input/output/ccl 同口径), counterDevAddr 为业务侧
    // 持有的 device 进程映射址(CCU 指令立即数用的是它); 两者均为 0 表示未开启卡死检测。
    uint64_t counterAddr{0};
    uint64_t counterSize{0};
    uint64_t counterDevAddr{0};
};

// AIV URMA output 注册项：每 rank、每轮算子一行。
//
// 它是本 rank 在记录期下发 kernel 时写入的一张"多方约定汇合表：
//   1. 汇合（rendezvous）：每个 rank 的 proxy 先写入自己这一行，再轮询等待本轮
//      (commHash, opIter) 下 rankId 覆盖满 rankSize —— 各 rank 进程异步下发，必须有一个
//      约定好的汇合点才能拿到"全部 rank 的输出地址"，这是纯等待，不是数据同步；
//   2. 偏移交换：peerOffsets 让写入方知道"我该写到对方输出的哪个偏移"。这是 owner 的私有
//      信息（AllToAllV 的 recvDispls），请求方的 opDetail 里没有，opMemInfo 也不表达切片；
//   3. 记录期预填：仿真只记录不执行，kernel 内生成的地址交换任务不会真的把地址写进对端
//      通信区，所以记录期读"对端 output 地址槽"必须靠这里预填，否则 ReadPeerOutputAddr 无值。
//
// 行键 (commHash, opIter, rankId) 每次注册先删后插，保证每轮独立、可重入；commHash 是跨进程
// 唯一键（OpDetailTab.commId 是进程内行号，无法跨 rank 关联）。
// peerOffsets 是 64 位偏移数组（与 hccl 侧 recvDispls / 地址槽同为 uint64_t），
// 按“请求方 rank”索引，单位为字节；peerOffsetCount 给有效元素个数（= 参与汇合的 rank 数）。
// AllGather 全为 0；AllToAllV 可表达 recvDispls[peer] * dataTypeSize。
struct AivUrmaOutputTab {
    uint32_t id;
    uint64_t commHash;
    uint32_t opIter;
    uint32_t rankId; // 输出所属 rank
    uint32_t deviceId;
    // 多级算法的级号（对应 kernel 入参 subCommRankLevel）。同一轮算子的各级视图不同，
    // 汇合必须按级隔离，否则会读到对端上一级留下的行（视图偏移不同 → 写到错位地址）。
    uint32_t subCommRankLevel;
    // op 级基址：算子入口申请的整个 output buffer，各级相同（由 opMemInfo 的 output 区间确定）。
    uint64_t outputBaseAddr;
    // 本级视图：本级 kernel 的 output 入参（= outputBaseAddr + levelOffset）。多级算法会按级平移
    uint64_t outputViewAddr;
    uint64_t outputViewSize;
    // 本级视图相对 op 基址的偏移；读侧用它校验 view == base + levelOffset。
    uint64_t levelOutputOffset;
    uint32_t peerOffsetCount;
    uint64_t peerOffsets[AIV_URMA_OUTPUT_PEER_OFFSET_CAP];
};

struct SyncRecordTab {
    uint32_t id;  // PK (自增)
    uint32_t pid; // proxy 进程 ID
    uint32_t rankId;
    uint32_t rankSize;
    uint32_t syncIter; // sync 迭代次数 (从 0 开始)
    uint64_t streamId; // streamId
    uint8_t status;    // 0=pending, 2=completed
};

struct OpTaskTab {
    uint32_t id; // PK (自增)
    uint32_t pid{0};
    uint32_t opDetailId{0};        // FK，关联 OpDetailTables
    uint64_t deviceId{0};          // FK，关联 Device
    uint64_t streamId{0};          // FK，关联 Stream
    uint32_t taskType{UINT32_MAX}; // 任务类型
    uint8_t isDone{static_cast<uint8_t>(OpTaskStatus::PENDING)};
    std::vector<uint8_t> optaskMeta; // BLOB，动态大小
};

struct CcuChannelTab {
    uint32_t id;        // PK (自增)
    uint32_t channelId; // ccuChannelId
    uint32_t srcDieId;
    uint32_t dstDieId;
    uint32_t srcDeviceId; // 源端物理设备 ID
    uint32_t dstDeviceId; // 目的端物理设备 ID
    uint32_t srcRankId;   // 源端通信域 rank ID
    uint32_t dstRankId;   // 目的端通信域 rank ID
    uint8_t leid[16];
    uint8_t reid[16];
    uint16_t protocol;
    uint16_t jettyNum;
    uint32_t jettyId[HcclSim::HCCL_VM_MAX_CHANNEL_JETTIES];
};

struct JettyMapTab {
    uint32_t id;         // PK (自增)
    uint32_t opDetailId; // FK，关联 OpDetailTab
    uint32_t srcDieId;
    uint32_t dstDieId;
    uint32_t srcRankId;
    uint32_t dstRankId;
    uint8_t leid[16];
    uint8_t reid[16];
    uint16_t protocol;
};

struct CcuInstrResTab {
    uint32_t id; // PK (自增)
    uint32_t deviceId;
    uint32_t dieId;
    uint32_t instrCount;
    uint8_t instrSpace[32 * 1024][32]; // 指令空间1M: 32K个指令
};

struct CcuInstrTab {
    uint32_t id; // PK (自增)
    uint32_t ccuInstrResId;
    uint32_t startId;
    uint32_t instrInfoSize;
};

// 定义包含单卡完整信息的复合结构体
struct CompositeOpDetail {
    uint32_t deviceId; // 物理设备 ID（关键键值，用于 Map 排序）
    uint32_t rankId;   // 通信域内 rank ID
    uint64_t commId;   // 通信域成员 ID，用于解析所属通信域
    OpDetailTab detail;
    OpMemInfoTab memInfo;
    std::vector<OpTaskTab> tasks;
};

struct OpExecutionKey {
    std::string commName;
    uint64_t commHash{0};
    uint32_t opIter{0};

    bool operator<(const OpExecutionKey& other) const
    {
        if (commName != other.commName) {
            return commName < other.commName;
        }
        if (commHash != other.commHash) {
            return commHash < other.commHash;
        }
        return opIter < other.opIter;
    }
};

struct OpExecutionIndexEntry {
    uint32_t opDetailId{0};
    uint32_t deviceId{0};
    uint32_t rankId{0};
    uint64_t commId{0};
    uint32_t opIter{0};
    uint32_t rankSize{0};
    uint32_t endSeq{0}; // 算子完成(出栈)序号; 0=未打标, checker 聚簇排序用
    uint32_t srcRank{0};
    uint32_t dstRank{0};
    uint16_t opType{UINT16_MAX};
    uint16_t dataType{0};
    uint64_t dataCount{0};
};

struct DeviceOpExecutionRecord {
    uint32_t deviceId{0};
    uint32_t rankId{0};
    OpDetailTab detail;
    OpMemInfoTab memInfo;
    std::vector<OpTaskTab> tasks;
};

// BatchSendRecv 的 opExtInfo 按 API 入参顺序存储定长任务记录。
struct BatchSendRecvItemRecord {
    uint64_t address;
    uint64_t count;
    uint64_t bytes;
    uint32_t remoteRank;
    uint16_t dataType;
    uint8_t direction;
    uint8_t reserved;
};
static_assert(sizeof(BatchSendRecvItemRecord) == 32);

struct OpExecution {
    OpExecutionKey key;
    // deviceId can be non-contiguous; use rankId for communication semantics.
    std::vector<DeviceOpExecutionRecord> deviceRecords;
};

// 0.5RTT特性数据信息
struct HalfRTTTab {
    uint32_t id; // PK (自增)
    uint32_t deviceId;
    uint16_t dieId;
    uint32_t wishCntXnIdBegin;
    uint32_t wishCntXnIdEnd;
    uint32_t totalCntId;
};
} // namespace sim::operation
#endif
