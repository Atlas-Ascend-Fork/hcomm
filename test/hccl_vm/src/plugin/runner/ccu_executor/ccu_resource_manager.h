/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * Description: ccu executor resource manager
 * Author: caiyifan
 */

#ifndef HCCL_SIM_CCU_RESOURCE_MANAGER_H
#define HCCL_SIM_CCU_RESOURCE_MANAGER_H

#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "ccu_resource_v1.h"
#include "ccu_resource_v2.h"
#include "device_spec/ccu_address_space.h"
#include "runtime_state/sim_models.h"

constexpr uint16_t U16_INVALID = UINT16_MAX;
constexpr uint32_t U32_INVALID = UINT32_MAX;
constexpr uint32_t S32_INVALID = INT32_MAX;
constexpr uint64_t U64_INVALID = UINT64_MAX;

struct CcuResData {
    RunnerCcuVersion version{RunnerCcuVersion::CCU_V1};
    std::vector<std::unique_ptr<CcuResourceV1>> v1Res;
    std::vector<std::unique_ptr<CcuResourceV2>> v2Res;
};

// DFX 计数槽区间（口径对齐 checker StorageManager::DfxCounterRange）
struct DfxCounterRange {
    uint32_t deviceId{0};
    uint64_t virAddr{0};
    uint64_t devMappedAddr{0};
    uint64_t size{0};
};
// 映射址→设备虚拟地址换算区间（口径对齐 checker DevMappedVirRange）
struct DevMappedVirRange {
    uint64_t devMappedAddr{0};
    uint64_t virAddr{0};
    uint64_t size{0};
    uint64_t deviceId{0};
};

// 记录CCU中偏移地址的类型
enum class CcuComponerntType : uint16_t {
    UNKNOWN = 0,
    XN_A6 = 1,
    CKE_A6 = 2,
    PFE_A6 = 3,
    CHANNEL_A6 = 4,
    JETTY_A6 = 5,
    MISSION_A6 = 6,
    LOOP_A6 = 7,
};

class CcuResourceManager {
public:
    CcuResourceManager(const CcuResourceManager&) = delete;
    CcuResourceManager& operator=(const CcuResourceManager&) = delete;

    static CcuResourceManager& GetInstance()
    {
        static CcuResourceManager instance;
        return instance;
    }

    void Reset();
    void Init(
        int rankId, int rankSize, RunnerCcuVersion version, const std::vector<uint64_t>& ccuResourceBaseAddr,
        const sim::devspec::CcuCaps& caps);
    void InitInstrInfo(int rankId, int dieId, const CcuInstrData& ccuInstrInfo);
    void InitChannelInfo(int rankId, const RankChannelInfo& channelInfo);
    void InitChannelId2RmtRankMap(int rankId, int dieId, uint16_t channelId, int rmtRank, uint16_t rmtDieId);
    // 私有地址两表整表重建（EnsureCcuResource 签名变化时调用；失败 WARN 不致命）
    void RefreshPrivateAddrTables();
    // 指定索引处是否已创建资源（用于增量初始化，避免重建已有资源丢失运行状态）
    bool HasResource(int index) const;

    void AddTaskInfo(int rankId, const HcclTaskMetaData& task); // 收集SQE参数信息
    uint64_t GetXnValue(int rankId, int dieId, uint16_t xnId) const;
    uint64_t GetGsaValue(int rankId, int dieId, uint16_t gsaId) const;
    uint16_t GetCkeValue(int rankId, int dieId, uint16_t ckeId) const;
    char* GetMsAddr(int rankId, int dieId, uint16_t msId) const;
    std::pair<int, int> GetRmtCcu(int rankId, int dieId, uint16_t channelId) const;
    uint64_t* GetXnAddr(int rankId, int dieId, uint16_t xnId) const;
    void UpdateXnValue(int rankId, int dieId, uint16_t xnId, uint64_t value);
    void UpdateGsaValue(int rankId, int dieId, uint16_t gsaId, uint64_t value);
    void UpdateCkeValue(int rankId, int dieId, uint16_t ckeId, uint16_t value);
    void
    TransMemToMem(void* srcBuf, void* dstBuf, uint64_t length, bool reduceEn, uint16_t reduceOp, uint16_t dataType);
    // 带 (rankId, dieId) 执行上下文的通用搬移：任一端地址落在该 CCU 资源空间内时，
    // 将地址解码为 (区域类型, 资源id) 直接读写模拟资源向量（XN/GSA 寄存器堆），
    // 不再走 GM 注册表解析——修复 Store/Load 类指令编译出的寄存器堆映射地址 DMA 无法解析的问题。
    // 返回 false 表示搬运失败（跨度非法/GM 端未注册），调用方应置 EXEC_FAIL。
    bool TransMemToMem(
        int rankId, int dieId, void* srcBuf, void* dstBuf, uint64_t length, bool reduceEn, uint16_t reduceOp,
        uint16_t dataType);
    void
    TransMSToMS(int srcRank, int srcDie, int dstRank, int dstDie, uint16_t srcMsId, uint16_t dstMsId, uint16_t length);
    bool TransMemToXn(int rankId, int dieId, uint16_t xnId, uint64_t buf, uint16_t length);
    bool TransXnToMem(int rankId, int dieId, uint16_t xnId, uint64_t buf, uint16_t length);
    bool TransMSToMem(int rankId, int dieId, uint16_t msId, void* buf, uint16_t length);
    bool TransMemToMS(int rankId, int dieId, uint16_t msId, void* buf, uint16_t length);

    // 地址↔id 反查：addr 属于 (rankId, dieId) 的 CCU 资源空间；基址/区域偏移/MS 几何
    // 全部来自 device 规格（CcuAddressSpace），不再有本地常量表（设计文档 §4.5.4）。
    // ★ 解码的是"对端地址"时，rankId/dieId 必须传对端 (rmtRankId, rmtDieId)——真实基址
    //   per-rank per-die 唯一，用本端基址解对端地址会错（修 P3 last-writer-wins）。
    // 通过MS的地址找到MS的Id
    bool GetMSIdByAddr(int rankId, uint32_t dieId, uint64_t addr, uint16_t& msId);
    // 通过XnId所在的地址值来找到XnId以及寄存器的类型
    bool GetXnAndTypeIdByAddr(int rankId, uint32_t dieId, uint64_t xnAddr, CcuComponerntType& type, uint16_t& xnId);
    // 通过XnId所在的地址值来找到XnId
    bool GetXnIdByAddr(int rankId, uint32_t dieId, CcuComponerntType type, uint64_t xnAddr, uint16_t& xnId);
    // 通过XnId所在的地址值来找到XnId
    bool GetAddrByXnId(int rankId, uint32_t dieId, CcuComponerntType type, uint16_t xnId, uint64_t& xnAddr);

    uint64_t GetSqeArgValue(int rankId, int dieId, uint16_t argId) const;
    uint16_t GetInstrCnt(int rankId, int dieId) const;
    std::vector<hcomm::CcuRep::CcuInstr> GetInstrData(int rankId, int dieId) const;
    std::string GetInstrDescribe(int rankId, int dieId, int instrId) const;
    std::shared_ptr<CcuSimulator>
    InitSimulator(int rankId, int dieId, uint16_t instrStartId, uint16_t endInstrId, uint16_t instCnt);

    RunnerCcuVersion GetVersion() const { return ccuResData_.version; }

    void DumpChannelId2RmtRank(int rankId, int dieId) const;
    void DumpCcuInstructions(int rankId) const;
    void DumpCcuAllResouceInfo(int rankId) const;
    void DumpCcuXnResouceInfo(int rankId) const;
    void DumpCcuGsaResouceInfo(int rankId) const;
    void DumpCcuCkeResouceInfo(int rankId) const;
    void DumpCcuChannelResouceInfo(int rankId) const;

private:
    CcuResourceManager() = default;
    ~CcuResourceManager() = default;

    // (rankId, dieId) 的 CCU 资源基址（越界/未初始化返回 0）。基址由 Init 从 device 规格解析写入。
    uint64_t BaseAddr(int rankId, uint32_t dieId) const;
    // rankId 对应 device 规格的地址空间计算器（懒加载 + 缓存；未命中返回 nullptr）。
    const sim::devspec::CcuAddressSpace* AddrSpace(int rankId);
    bool IsDfxCounterRange(uint64_t addr, uint64_t len) const;
    bool TranslateDevMappedAddr(uint64_t addr, uint64_t& virAddr) const;
    void* ResolveGmBuf(void* buf, sim::runtime::PhyMemBlock& phyMem);
    // 地址是否落在 (rankId, dieId) 的 CCU 资源空间内（静默探测，不产日志）
    bool IsAddrInCcuResSpace(int rankId, uint32_t dieId, uint64_t addr);
    // CCU 资源区地址段 → (类型, 起始id, 条目数)：含条目对齐/整段跨度校验，仅支持 XN/GSA（8B 条目）
    bool DecodeCcuResSpan(
        int rankId, uint32_t dieId, uint64_t addr, uint64_t length, sim::devspec::CcuResType& type, uint64_t& startId,
        uint64_t& entryCount);
    // 按 (类型, id) 读单个资源条目（XN/GSA）
    uint64_t ReadCcuResEntry(int rankId, int dieId, sim::devspec::CcuResType type, uint64_t id) const;
    // 按 (类型, id) 写单个资源条目（XN/GSA）
    bool WriteCcuResEntry(int rankId, int dieId, sim::devspec::CcuResType type, uint64_t id, uint64_t value);
    // GM↔GM 常规搬移（注册表解析 + reduce/memcpy），失败返回 false；被两个 TransMemToMem 共用
    bool
    TransGmMemToMem(void* srcBuf, void* dstBuf, uint64_t length, bool reduceEn, uint16_t reduceOp, uint16_t dataType);

private:
    bool enableDump_{false};
    CcuResData ccuResData_{}; // ccu资源数据
    std::mutex ccuExecutorMutex;
    // ★ per-(rankId, dieId) 基址表（取代原 last-writer-wins 的单一 vector，设计文档 §4.5.4 P3）。
    std::map<int, std::vector<uint64_t>> ccuResourceBaseAddr_{};
    // rankId → 该 device 规格的 CCU 地址空间计算器（进程级常驻，只读，可缓存）。
    std::map<int, std::unique_ptr<sim::devspec::CcuAddressSpace>> addrSpaces_{};
    std::vector<DfxCounterRange> dfxCounterRanges_;
    std::vector<DevMappedVirRange> devMappedRanges_;
    mutable std::mutex privateAddrMutex_;
};

#endif // HCCL_SIM_CCU_RESOURCE_MANAGER_H
