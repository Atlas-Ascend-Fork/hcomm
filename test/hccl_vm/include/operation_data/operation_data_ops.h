/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// 文件职责：OperationData（OP_DATA_DB）的统一逻辑 DDL 目录与 OpDB 领域操作声明。
// 8 张表在一个 master catalog 中登记（OpTaskTab 为 PID 动态 scope 表）；
// 每张表只有一个紧凑 Table entry，字段/属性/约束/索引/外键写在同一 entry，
// 公共生成器从这里派生全部表契约产物。短宏区段结束立即 #undef。
// 领域声明与 DDL 分区共存于本文件（唯一声明事实源，不设第三个声明入口）。
#ifndef _OPERATION_DATA_OPS_H_
#define _OPERATION_DATA_OPS_H_

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "operation_data/operation_data_types.h"
#include "storage/storage_catalog.h"

// ==== OpDB 唯一 DDL 区（master catalog；短别名区段结束立即 #undef） ====
#define Field HCCL_VM_DDL_FIELD
#define Version HCCL_VM_DDL_VERSION
#define PrimaryKey HCCL_VM_DDL_PRIMARY_KEY
#define Unique HCCL_VM_DDL_UNIQUE
#define Index HCCL_VM_DDL_INDEX
#define ForeignKey HCCL_VM_DDL_FOREIGN_KEY
#define Scope Ddl::ScopeKind
#define AutoIncrement Ddl::AutoIncrement
#define Text Ddl::Text
#define Blob Ddl::Blob
#define Derived Ddl::Derived
#define OnDelete Ddl::OnDelete

#define HCCL_VM_OPDATA_DATABASE(Table)                                                                                                                    \
    /* (deviceId,id)：设备维度最新算子定位（deviceId 过滤 + id 倒序取首条），                                                        \
       服务 QueryLatestOpDetailStreamByDeviceId；id 命中索引列，streamId 回表 */                                                               \
    /* (pid,deviceId,streamId,endSeq)：流同步定位最近完成的主流算子；索引隐含主键 id，不加载 BLOB */                            \
    /* Version(2)：新增列 ubMultiChannelNum（proxy 侧 HCCL_UB_MULTI_CHANNEL_NUM，每 channel 的 jetty 数），                                   \
       轻量性能仿真插件据此折算端口带宽利用率；仅加列不改索引 */                                                               \
    /* Version(3)：新增列 endSeq（算子完成/出栈序号，算子桩退栈时打标；嵌套调用场景 opIter 为入栈序，                   \
       checker 依 endSeq 按完成序成图）；仅加列不改索引。数据库每次 hccl-vm start 随 data 目录重建，无存量迁移 */        \
    /* Version(4)：新增列 deterministicLevel（算子实际生效的确定性等级），batch 一致性门禁只消费该值；仅加列不改索引 \
     */                                                                                                                                                   \
    Table(                                                                                                                                         \
        sim::operation::OpDetailTab,                                                                                                               \
        (Version(4), Scope::Static, Field(id, AutoIncrement), Field(pid), Field(deviceId), Field(rankId),                                          \
         Field(commId), Field(opIter), Field(syncIter), Field(streamId), Field(root), Field(opExpansionMode),                                      \
         Field(devType), Field(rankSize), Field(srcRank), Field(dstRank), Field(opDetail), Field(opExtInfo),                                       \
         Field(algorithmName, Text), Field(ubMultiChannelNum), Field(endSeq), Field(deterministicLevel),                                             \
         PrimaryKey(id), Index(pid, syncIter),                                                                                                      \
         Index(commId, deviceId, id), Index(syncIter), Index(deviceId, id), Index(pid, deviceId, streamId, endSeq)))                               \
        /* Version(2)：新增列 counterAddr/counterSize（卡死检测计数槽 head/tail/addOne 的地址与大小，                    \
           算子桩按通信域向业务查询后回填）；计数归约 task 的地址落在该区间，checker 据此解析为 SCRATCH 切片。            \
           仅加列不改索引；数据库每次 hccl-vm start 随 data 目录重建，无存量迁移 */                                     \
        /* Version(3)：新增列 counterDevAddr（计数槽的 device 进程映射址）。CCU 指令把该映射址作为立即数                 \
           烧进指令流，绕开 SQE args 的 dev→vir 翻译链，checker 需据此识别/换算计数指令地址。仅加列不改索引 */          \
        Table(                                                                                                                                     \
            sim::operation::OpMemInfoTab,                                                                                                          \
            (Version(3), Scope::Static, Field(id, AutoIncrement), Field(opDetailId), Field(inputAddr),                                             \
             Field(inputSize), Field(outputAddr), Field(outputSize), Field(cclAddr), Field(cclSize), Field(counterAddr),                           \
             Field(counterSize), Field(counterDevAddr), PrimaryKey(id), Index(opDetailId),                                                         \
             ForeignKey(opDetailId, sim::operation::OpDetailTab::id, OnDelete::Cascade)))                                                          \
            Table(                                                                                                                                 \
                sim::operation::AivUrmaOutputTab,                                                                                                  \
                /* Version(5)：levelOffset 改名 levelOutputOffset（语义=本级视图相对 op 基址的偏移），
                   peerOffsets 改为 uint64_t 定长数组 + peerOffsetCount（64 位语义，BYTES 列）；仅改列名不改索引 */ \
                (Version(5), Scope::Static, Field(id, AutoIncrement), Field(commHash), Field(opIter), Field(rankId),                               \
                 Field(deviceId), Field(subCommRankLevel), Field(outputBaseAddr),                                                                  \
                 Field(outputViewAddr), Field(outputViewSize), Field(levelOutputOffset), Field(peerOffsetCount), Field(peerOffsets, Blob), PrimaryKey(id),                             \
                 Index(commHash, opIter, subCommRankLevel, rankId)))                                                                               \
                Table(                                                                                                                             \
                    sim::operation::SyncRecordTab,                                                                                                 \
                    (Version(1), Scope::Static, Field(id, AutoIncrement), Field(pid), Field(rankId), Field(rankSize),                              \
                     Field(syncIter), Field(streamId), Field(status), PrimaryKey(id), Index(status)))                                              \
                    Table(                                                                                                                         \
                        sim::operation::CcuChannelTab,                                                                                             \
                        (Version(1), Scope::Static, Field(id, AutoIncrement), Field(channelId), Field(srcDieId),                                   \
                         Field(dstDieId), Field(srcDeviceId), Field(dstDeviceId), Field(srcRankId), Field(dstRankId),                              \
                         Field(leid, Blob), Field(reid, Blob), Field(protocol), Field(jettyNum), Field(jettyId, Blob),                             \
                         PrimaryKey(id), Index(channelId)))                                                                                        \
                        Table(                                                                                                                     \
                            sim::operation::JettyMapTab,                                                                                           \
                            (Version(1), Scope::Static, Field(id, AutoIncrement), Field(opDetailId), Field(srcDieId),                              \
                             Field(dstDieId), Field(srcRankId), Field(dstRankId), Field(leid, Blob),                                               \
                             Field(reid, Blob), Field(protocol), PrimaryKey(id), Index(opDetailId),                                                \
                             Index(srcDieId, dstDieId)))                                                                                           \
                            Table(                                                                                                                 \
                                sim::operation::CcuInstrResTab,                                                                                    \
                                (Version(1), Scope::Static, Field(id, AutoIncrement), Field(deviceId), Field(dieId),                               \
                                 Field(instrCount), Field(instrSpace, Blob), PrimaryKey(id), Index(deviceId, dieId)))                              \
                                Table(                                                                                                             \
                                    sim::operation::CcuInstrTab,                                                                                   \
                                    (Version(1), Scope::Static, Field(id, AutoIncrement), Field(ccuInstrResId),                                    \
                                     Field(startId), Field(instrInfoSize), PrimaryKey(id),                                                         \
                                     ForeignKey(                                                                                                   \
                                         ccuInstrResId, sim::operation::CcuInstrResTab::id,                                                        \
                                         OnDelete::Cascade))) /* (streamId,isDone)：任务完成度聚合（streamId 过滤 +                     \
                                                                 isDone 匹配计数）的 覆盖索引；独立 isDone                            \
                                                                 索引仍服务只按完成态过滤的查询 */                                  \
        Table( \
            sim::operation::OpTaskTab, \
            (Version(2), Scope::DynamicPid, Field(id, AutoIncrement), Field(pid), Field(opDetailId), Field(deviceId), \
             Field(streamId), Field(taskType), Field(isDone), Field(optaskMeta), PrimaryKey(id), \
             Index(opDetailId), /* 流同步回退：最近任务的归属只读索引，避免按流历史排序/读取 optaskMeta */ \
             Index(streamId, isDone), Index(isDone), Index(deviceId, streamId, id, opDetailId))) \
            Table(                                                                                                                                 \
                sim::operation::HalfRTTTab, (Version(1), Scope::Static, Field(id, AutoIncrement), Field(deviceId),                                 \
                                             Field(dieId), Field(wishCntXnIdBegin), Field(wishCntXnIdEnd),                                         \
                                             Field(totalCntId), PrimaryKey(id), Index(deviceId, dieId)))

// 发布 OperationData 逻辑库目录：展开全部 9 个表条目并派生只读 manifest
// （表数量/fingerprint/类型擦除通道均由 catalog 派生，不另写第二份清单）。
#define HCCL_VM_DDL_CURRENT_DATABASE "OP_DATA_DB"
HCCL_VM_DEFINE_DATABASE(kOpDataDatabase, OP_DATA_DB, HCCL_VM_OPDATA_DATABASE)
#undef HCCL_VM_DDL_CURRENT_DATABASE
#undef HCCL_VM_OPDATA_DATABASE

#undef OnDelete
#undef Derived
#undef Blob
#undef Text
#undef AutoIncrement
#undef Scope
#undef ForeignKey
#undef Index
#undef Unique
#undef PrimaryKey
#undef Version
#undef Field

namespace HcclSim::Storage::Ddl {
// CcuChannelTab 记录语义 hook：jettyId 只编码 jettyNum 个有效元素（有效数组长度
// 由同记录另一字段决定），不是固定数组全部容量。
template <>
struct RecordCodecHooks<sim::operation::CcuChannelTab> : DefaultRecordCodecHooks<sim::operation::CcuChannelTab> {
    static int64_t EffectiveBytesLength(const sim::operation::CcuChannelTab& record, uint16_t fieldId)
    {
        if (fieldId != 10) {
            return -1;
        }
        return static_cast<int64_t>(record.jettyNum) * static_cast<int64_t>(sizeof(record.jettyId[0]));
    }
};
} // namespace HcclSim::Storage::Ddl

// ==== OpDB 领域操作声明区（与实现文件分区顺序一致） ====
// 本域已有语义完整的业务接口（InsertOpDetail/Query.../Update... 等），不再建立
// 第二套 Db 薄门面；业务优先使用这些领域接口，简单或特殊场景仍可直接使用
// HcclSim::Storage 原子接口。后端、会话、lease、SQL 均不可见。
namespace sim::operation {
/**
 * @brief 取当前 deviceKey 对应的“进程当前 OpDetail 序号”槽位（可读可写引用）。
 *
 * 作用域与 AICPU device 子进程管理器一致，是“每 deviceKey（= rank 身份）一份”：
 * 单进程多线程 examples 中每个 rank 线程独立计数；多进程 hccl_test 中同 rank 的
 * 主线程与 hcomm 工作线程共享同一槽位（回退到历史“进程级全局”语义，避免工作线程
 * 读到自己的 0 而丢失算子身份）。未登记 deviceKey 的线程在全进程仅有一个非零槽位
 * 时复用该槽位。
 *
 * @return 槽位引用（注册表生命周期内稳定，可跨线程共享；初始值为 0）。
 */
uint32_t& CurrOpDetailId();

/**
 * @brief 当前 rank 正在处理的算子迭代（= 最近一次 InsertOpDetail 分配的 opIter）。
 *
 * 用途：CCU 交换表（CcuSyncResTab）需要跨 rank 一致的 op 身份来隔离不同算子的交换值。
 *       opIter 由 InsertOpDetail 按 (commName, commHash, deviceKey) 槽位自增——同一 rank
 *       内多通信域各有序列、异 rank 互不发号；两侧进程按同一算子序列推进时天然对齐。
 *       多进程形态（hccl_test）每 rank 独立 deviceKey，等效原进程级语义、行为不变。
 *
 * @return 本 rank 最新分配的 opIter；尚无算子插入时为 0。
 */
uint32_t GetCurOpIter();

/**
 * @brief “当前算子”上下文快照（用于嵌套算子调用的 save/restore，即栈式进出）。
 *
 * 背景：CurrOpDetailId/opIter/opMem 均为“每 deviceKey 单槽、后写覆盖”，隐含
 * “算子首尾不重叠（顺序执行）”的假设。当算子内部再入另一算子（如 alltoallv
 * 执行期 LaunchWarmupVOperator 触发嵌套 warmup alltoallv）时，内层会覆盖这些槽位
 * 且不还原，导致外层算子后续任务被错误归属（opDetailId 落到内层或 0），外层
 * OpDetail 变成无任务的空壳，checker 按 opIter 加载即失败。
 *
 * 解决：算子桩入口 SaveOpContext() 压栈快照、出口 RestoreOpContext() 弹栈还原，
 * 使嵌套调用满足 LIFO 语义，外层算子上下文在内层返回后被完整恢复。
 */
struct OpContextSnapshot {
    uint32_t opDetailId{0};
    uint32_t opIter{0};
    uint32_t opMemId{0};
};

/// 压栈：捕获当前 deviceKey 的算子上下文（opDetailId/opIter/opMem）。
OpContextSnapshot SaveOpContext();
/// 弹栈：把当前 deviceKey 的算子上下文还原为快照值（嵌套返回后恢复外层身份）。
void RestoreOpContext(const OpContextSnapshot& snapshot);

/**
 * @brief 为指定 OpDetail 分配“完成(出栈)序号”并落库（endSeq 列）。
 *
 * 语义：进程内单调递增（从 1 起），在算子桩退栈（算子真正结束）时打标。opIter 是
 * 入栈/开始序，嵌套场景下与完成序相反（外层 opIter 更小但更晚完成）；checker 依
 * endSeq 聚簇排序 data_.operators，保证“先出栈的任务图在前、后出栈的在后”，与真实
 * 执行顺序一致。opDetailId==0 视为无效，直接返回 0（不打标）。
 *
 * @param opDetailId 目标 OpDetail 主键。
 * @return 0 成功（含 opDetailId==0 的跳过）；非 0 失败（诊断已打出）。
 */
int AssignOpEndSeq(uint32_t opDetailId);

// ==== Stream Sync 迭代分区（纯进程内状态，不落库） ====
// 迁移前语义：以 streamId 为键维护各流独立的 sync 迭代计数。
void AddSyncStreamIter(uint64_t streamId);
void RemoveSyncStreamIter(uint64_t streamId);
bool NextStreamSyncIdx(uint64_t streamId, uint64_t& syncIdx);

// ==== Op Detail / Memory 分区 ====
int InsertOpDetail(OpDetailTab& rec);
int InsertOpMem(OpMemInfoTab& rec);
// OpDetail 与 OpMem 同事务原子提交（多表流程）。
int InsertOpDetailAndMem(OpDetailTab& detail, OpMemInfoTab& mem);
// DFX 上报信息回填: 算法名（algTag）+ 展开模式（engine）一次 UPDATE 写同一行，last-wins。
// 只管写入——algName 非空、expansionMode 非 RESERVED 由调用方（HcclDfxRegOpInfoByCommId）保证。
int UpdateOpDetailAlgNameAndExpansionMode(const std::string& algName, uint8_t expansionMode);
int QueryNewestOpDeatailIdByPid(uint64_t pid, uint32_t& OpDetailId);
// 同 syncIter 下目标 rank 的最新算子内存信息（组合查询）。
int QueryCurrentOpMemInfoByRank(uint32_t rankId, OpMemInfoTab& out);
// 按通信域成员 + 设备维度定位最新算子内存信息（迁移前 JOIN opDetails+opMemInfo 语义）。
int QueryCurrentOpMemInfo(uint64_t commId, uint32_t deviceId, OpMemInfoTab& out);
// 由 opDetailId 定位对应算子内存信息（图模式录制/重放复制内存上下文用）。
int QueryOpMemInfoByOpDetailId(uint32_t opDetailId, OpMemInfoTab& out);
// AIV URMA output 注册：同一 (commHash, opIter, subCommRankLevel, rankId) 重复下发时覆盖，供全 rank 预填。
// 级号必须参与键：同一轮算子的各级 output 视图不同，跨级复用行会把数据写到错位地址。
int RegisterAivUrmaOutput(AivUrmaOutputTab& rec);
int QueryAivUrmaOutputs(
    uint64_t commHash, uint32_t opIter, uint32_t subCommRankLevel, std::vector<AivUrmaOutputTab>& out);
// 查询全部已登记计数槽的内存行（counterAddr!=0 && counterSize>0），供 runner 私有地址匹配建表。
int QueryAllCounterOpMemInfos(std::vector<OpMemInfoTab>& out);
int UpdateOpMemCclBuffer(uint64_t cclAddr, uint64_t cclSize);
// 卡死检测计数槽（head/tail/addOne）地址与大小回填：counterAddr 为仿真设备虚拟地址，
// counterDevAddr 为业务侧持有的 device 进程映射址（CCU 指令立即数用的是它）。
// 业务未开启卡死检测时不调用，计数列保持 0；checker 侧按 0 跳过该段布局。
int UpdateOpMemCounterBuffer(uint64_t counterAddr, uint64_t counterSize, uint64_t counterDevAddr);
// 把指定算子的主流 streamId 回写（graph 模式流绑定）。
int UpdateOpDetailMainStream(uint32_t opDetailId, uint64_t streamId);
int QueryLatestOpExpansionMode();
int QueryCompositeOpDetailBySyncIter(uint32_t syncIter, std::map<uint32_t, std::vector<CompositeOpDetail>>& detail);
// 算子执行索引：全部 opDetails 的执行身份快照（id/deviceId/rankId/commId/opIter/rankSize）。
int QueryOpExecutionIndexEntries(std::vector<OpExecutionIndexEntry>& out);
// 算子明细身份解析：由 opDetailId 反查通信域成员/rank/设备。
int QueryOpDetailIdentity(uint32_t opDetailId, uint64_t& commId, uint32_t& rankId, uint32_t& deviceId);
// 按主键取完整算子明细行（含 opDetail/opExtInfo BLOB；图模式录制复制用）。
int QueryOpDetailById(uint32_t opDetailId, OpDetailTab& out);
// 按明细 ID 读取同一次调用的算子参数、内存布局和任务。
int QueryCompositeOpDetailById(uint32_t opDetailId, CompositeOpDetail& out);
// 设备维度最新算子明细（graph 模式主流发现；空表 WARN 不 ERROR）。
int QueryLatestOpDetailByDeviceId(uint32_t deviceId, OpDetailTab& out);
// 设备维度最新算子的主流摘要：只取 id/streamId 两列（不读 opDetail/opExtInfo
// BLOB）；排序（id 降序取首条）与空表/失败的 -1 + WARN 处理同完整行接口。
int QueryLatestOpDetailStreamByDeviceId(uint32_t deviceId, uint32_t& opDetailId, uint64_t& streamId);
// 设备维度最新算子的属性摘要：只取 id/opDetail 两列（不读 opExtInfo 大 BLOB），
// opDetail 为定长 OpDetails（opType/dataType/reduceType）序列化字节。返回：1=命中
// （出参有效）；0=该设备尚无算子行（合法业务状态，静默）；-1=后端错误。
int QueryLatestOpDetailBlobByDeviceId(uint32_t deviceId, uint32_t& opDetailId, std::vector<uint8_t>& opDetail);
// 按确切 id 取算子属性摘要：只取 id/opDetail 两列（不读 opExtInfo 大 BLOB）。
// device 屏障真等门控在 kernel 上下文（HandlePipeCmdExecKernel 已校验过的显式
// opDetailId）首次判定时使用——按确切行读取，不按时间/设备猜"最新行"。返回：
// 1=命中（出参有效）；0=行不存在（清库/越界窗口，静默——上下文入口已做过身份
// 校验，正常路径必命中，不刷屏）；-1=后端错误。
int QueryOpDetailBlobById(uint32_t opDetailId, std::vector<uint8_t>& opDetail);
// 按通信域 (commName, commHash) 解析全部成员，汇总各成员在指定 opIter 的复合算子明细
// （detail + memInfo + 动态 opTask 表任务），上游 QueryCompositeOpDetailByOpIter 语义。
int QueryCompositeOpDetailByOpIter(
    const std::string& commName, uint64_t commHash, uint32_t opIter, std::vector<CompositeOpDetail>& details);

// ==== Sync Record 分区 ====
int InsertSyncRecord(SyncRecordTab& rec);
int QuerySyncRecordAll(std::vector<SyncRecordTab>& out);
int QuerySyncRecordByStatus(uint8_t status, std::vector<SyncRecordTab>& out);
// 全部状态更新在同一事务内提交（批量流程）。
int UpdateSyncRecordStatus(std::vector<SyncRecordTab>& syncRecord);

// ==== CCU / Jetty 分区 ====
int InsertCcuChannel(CcuChannelTab& rec);
int InsertJettyMap(JettyMapTab& rec);
int QueryCcuChannelAll(std::vector<CcuChannelTab>& out);
int QueryJettyMapAll(std::vector<JettyMapTab>& out);
int InsertCcuInstrRes(CcuInstrResTab& rec);
int InsertCcuInstr(CcuInstrTab& rec);
// 按 device+die 读改写整块指令空间，不存在则插入（状态机入口）。
// mergedInstrSpace/totalInstrCount 非空时返回合并后的完整指令空间与总指令数：
// 更新路径取 max(已存指令数, startId + instrCount)，插入路径为 startId + instrCount。
int UpdateAndInsertByCcuId(
    uint64_t& ccuId, uint32_t deviceId, uint32_t dieId, uint32_t startId, uint32_t instrCount, uint32_t instrOffset,
    uint32_t instrInfoSize, const void* instrInfo, std::vector<uint8_t>* mergedInstrSpace = nullptr,
    uint32_t* totalInstrCount = nullptr);
int QueryCcuInstrResAll(std::vector<CcuInstrResTab>& out);
// 指令/通道资源元数据计数（轮询感知微码下发与资源行补齐的中间状态）。
int QueryCcuResourceMetaCount(uint32_t& instrLoadCnt, uint32_t& channelCnt);
// 0.5RTT 半程往返数据表。
int InsertHalfRTT(HalfRTTTab& rec);
int QueryHalfRTTAll(std::vector<HalfRTTTab>& out);

// ==== Dynamic Task 分区 ====
enum class OpBinding { Current, None };
// 动态 PID scope 表：host 用 pid、AICPU 模式 device 进程用 ppid 解析物理表。
int InsertOpTask(OpTaskTab& rec, bool isDevice = false, OpBinding binding = OpBinding::Current);
// ACLGraph 和显式 GE 在触发流和模型执行流各写一个定长启动任务。
int InsertModelExecStart(uint64_t device, uint64_t trigger, uint64_t model, uint64_t endStream);
// 按提交顺序读取指定进程中 opDetailId == 0 的 MODEL_EXEC、Event 和 Notify 任务。
// 这里只按任务类型和算子归属筛选，是否加入大图由 Checker 根据设备和通信域决定。
int QueryModelExecEventNotifyTasksWithoutOp(uint32_t pid, std::vector<OpTaskTab>& tasks);
// 按当前进程 pid 解析动态表，按 streamId 查任务（迁移前 getpid() 语义）。
int QueryOpTasksByStreamId(uint64_t streamId, std::vector<OpTaskTab>& tasks);
// 同一聚合语句返回 stream 上任务总数与终态数（SUCCESS 或 FAILED）：
// 统计在数据库端完成，不加载任务行（optaskMeta BLOB 不回传）。仅成功后
// 写入两个输出，失败输出不构成有效完成度。
int QueryOpTaskCompletionByStreamId(uint64_t streamId, uint64_t& total, uint64_t& done);
// device 屏障真等专用（方案二穿刺）：按 ppid（即 host 进程 pid）解析动态表——与
// InsertOpTask(isDevice=true) 的选表约定一致——统计本 rank 任务总数与未完成
// （isDone=PENDING）任务数。用于 device 进程内 HcommThreadJoin 桩轮询"本 rank 已下发
// 任务是否被 runner 全部回放完成"。仅成功后写入两个输出。
int QueryPendingOpTaskCountDev(uint64_t& total, uint64_t& pending);
// 同上，叠加 streamId 过滤（per-SQ 粒度）：供 level2 halSqCqQuery(SQ_HEAD) 按流真等
// （2a′ 形态，streamId 与任务表 streamId 同空间=device SQ id）。仅成功后写入两个输出。
int QueryPendingOpTaskCountByStreamDev(uint64_t streamId, uint64_t& total, uint64_t& pending);
// 把指定任务在动态 opTask_P_<pid> 表中标记为完成（isDone=1）。
int FinishOpTask(const OpTaskTab& task, uint8_t status = static_cast<uint8_t>(OpTaskStatus::SUCCESS));
// 枚举 OP_DATA_DB 全部动态 opTask 物理表名（迁移前 sqlite_master LIKE 'opTask_P_%' 语义）。
int QueryOpTaskTabNames(std::vector<std::string>& names);
// 汇总全部动态 opTask 表记录（filterDone 时仅未完成任务；迁移前 QueryAllOpTasks 语义）。
int QueryAllOpTasks(std::vector<OpTaskTab>& tasks, bool filterDone = false);

// ==== Lifecycle / Maintenance 分区 ====
// 确保进程存储会话已安装（解析安装根下的基线库路径并完成建表；幂等）。
// 迁移前语义：Host start/run 与 device 子进程在首次业务访问前的 fail-fast 建连时机。
int EnsureProcessStorageSession();

// 领域维护接口：换库（加载备份文件）、生成 OP_DATA_DB 物理备份、
// 清空全部静态操作数据表（保留自增序列）、销毁全部动态任务表。
int SetDbConfig(DBConfig& config);
int BackupOperationData(const std::string& destinationPath);
int ClearStaticData();
int DropDynamicData();
} // namespace sim::operation

#endif
