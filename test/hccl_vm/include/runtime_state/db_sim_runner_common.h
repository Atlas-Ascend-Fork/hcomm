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
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 * https://www.huawei.com/en/software/cann/license
 * Unless required by applicable law or agreed to in writing, software distributed under the License is
 * distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and limitations under the License.
 */

#ifndef _SIM_RUNNER_COMMOM_H_
#define _SIM_RUNNER_COMMOM_H_

#include <cstdint>
#include <string>
#include <thread>
#include <vector>

#include "acl/acl_base.h"
#include "runtime_state/db_sim_communicator.h"
#include "runtime_state/sim_models.h"
#include "sim_common_defs.h"
#include "sim_ip_address.h"

namespace sim {
namespace devspec {
    struct DeviceSpec;
}
} // namespace sim

namespace sim::runtime {
extern thread_local uint64_t g_cur_device_key;
// 当前线程正在执行算子的本地 Communicator 表行 id; 它不是 HcclComm 句柄, 也不是整个通信域共用的 id.
extern thread_local uint64_t g_cur_comm_key;
// 本设备 DPU 线程的虚拟流槽位号：Launch 孵化时分配并快照传递（与 g_cur_comm_key 同机制）
extern thread_local uint32_t g_dpuThreadSlot;

// 通信域叶子节点信息: 由TopoMetaConfig表项指向的topo_meta配置解析生成, 按rankId分配顺序排列。
// 叶子节点 = server形态的server / POD形态的board(每board一个独立host节点, 对应一行Server表记录)
struct CommConfigServer {
    uint64_t serverKey{0};           // Server表主键(叶子节点)
    uint32_t podId{0};               // 超级节点id
    uint32_t serverId{0};            // server id(POD形态下为POD id)
    uint32_t boardId{0};             // board id(server形态恒为0)
    uint32_t devNum{0};              // 通信域内该叶子节点的device数
    uint32_t rankOffset{0};          // 该叶子节点首个rankId(前面叶子节点的device累计数)
    std::vector<PhyDeviceId> phyIds; // 叶子节点内按rank顺序的物理device id(POD形态即board内物理id)
};

// 单个rank的显式映射条目(设计文档 docs/rank_mapping_extension_design.md §5.2 RankEntry)。
// 构建来源:
//   - 运行侧(proxy/checker进程): data/ranktable.json 的显式 rank_id + net_instance_id/device_id,
//     此时 mpiRank 默认等于 rankId(default/hostfile模式恒等; hlt模式的 mpiRank→rankId
//     映射由运行侧按 hltRankInfo 文件解析, 不经本表);
//   - 生成侧(mock-comm进程缓存): 按叶子遍历序 + 当前策略公式填充。
// ranks[] 以 rankId 为下标(rankId 为 [0,N) 排列); 构建失败/非法排列时为空,
// 消费方(GetServerKeyByRankId)回退到 servers[] 的 rankOffset 连续块推导。
struct RankEntry {
    uint32_t rankId{0};     // hcclRankid(ranktable显式值; default/hostfile模式下==mpiRank)
    uint32_t mpiRank{0};    // MPI rank(从ranktable构建时与rankId相等)
    uint64_t serverKey{0};  // 所属叶子节点(Server表主键)
    uint32_t logicDevId{0}; // == Device.logic_id == 叶子内物理id列表下标
    uint32_t phyDevId{0};   // board内物理device id
};

// 进程级通信域配置缓存(TopoMetaConfig指向的配置解析结果)
struct CommConfigData {
    std::string fileName;                  // topo_meta yaml文件名; "ranktable"表示ranktable.json模式
    std::vector<CommConfigServer> servers; // 叶子序(ranktable首现序/map升序), 与rankId分配顺序一致
    std::vector<RankEntry> ranks;          // 按rankId下标的显式per-rank映射(见RankEntry注释)
};

bool GetOrInsertCommunicator(
    const char* commName, uint32_t rankSize, uint32_t rankId, uint64_t deviceId, uint64_t commHash, uint64_t& commId);
bool WaitCommunicatorReady(const char* commName, uint64_t commHash, uint32_t rankSize);
// estimate 专用: 单通信域防护。estimate 模式当前仅支持单通信域场景（多通信域下
// rankid+commid 与物理卡的对应关系、性能仿真支持等均有致命问题待解决）：同一 rank
// 已注册其他通信域（commName/commHash 不同）时拒绝再次注册并明确提示用户；
// 同一通信域重复初始化（幂等）放行。非 estimate 模式直接放行。
bool EnsureEstimateSingleCommDomain(const char* commName, uint64_t commHash, uint32_t rankId);
// level 1 专用: 通信域销毁栅栏, 全部 rank 到齐才放行
bool WaitCommunicatorDestroyReady(uint64_t commId);
// level 0 专用: 避免快卡提前销毁, 标记本 rank 已调用销毁接口并等待同通信域全部成员到达后再返回
bool MarkAndSyncCommunicatorDestroy(uint64_t commId);

aclError GetDeviceByLogicId(uint32_t deviceId, Device& device);
aclError GetDeviceByCommRank(uint64_t commId, uint32_t rankId, Device& device);
aclError GetDeviceIdByCommRank(
    uint64_t commId, uint32_t rankId, uint32_t& deviceId); // 把 (commId, rankId) 解析为物理 deviceId（DB Device.id）
aclError GetDeviceByPhysicalId(uint32_t deviceId, Device& device);
aclError GetServerByKey(uint64_t serverKey, Server& server);
aclError UpdateDeviceLogicId(uint64_t serverKey, uint32_t phyDevId, uint32_t logicDevId, uint32_t userId);
aclError UpdateSuperDeviceId(uint32_t logicDevId, uint32_t superDeviceId);
aclError GetCcuFromDeviceByDieId(uint64_t deviceKey, uint8_t dieId, Ccu& ccu);

/*==================== device 规格查询（设计文档 §4.8.3）====================
 * 数据源是 config/device/*.yaml，由 InitClusterStaticTopoData 落库为运行时产物。
 * ★ 消费方必须实现回退链：DB 未命中（表空 / mock-comm 路径不经落库，见 §4.8.7 / O9）
 *   → 回退 DeviceSpecRegistry 直接读 yaml。
 */
/// 按 spec 名（= yaml 文件名主干）查头信息。
aclError GetDeviceSpecByName(const std::string& name, DeviceSpec& out);
/// 按 device 主键查其绑定的 spec 头信息（经 DeviceSpecBinding）。
aclError GetDeviceSpecByDeviceKey(uint64_t deviceKey, DeviceSpec& out);
/// 取某 spec 的全部区域行（按 offset 升序）。
bool GetDeviceSpecRegions(uint64_t specId, std::vector<DeviceSpecRegion>& out);
/// 取某 spec 的全部 MS bank 窗口行（按 ccua_index 升序）。
bool GetDeviceSpecMsWindows(uint64_t specId, std::vector<DeviceSpecMsWindow>& out);
/// 取某 spec 的全部 die 偏移行（按 die_id 升序）。
bool GetDeviceSpecDies(uint64_t specId, std::vector<DeviceSpecDie>& out);
/// 取某 spec 的全部分区段行（按 offset 升序）。
bool GetDeviceSpecPartitions(uint64_t specId, std::vector<DeviceSpecPartition>& out);
/// 取全部已落库的 spec 头信息。
bool GetAllDeviceSpecs(std::vector<DeviceSpec>& out);

/**
 * @brief 取某 (device, die) 的 CCU 资源空间基址 —— **全项目唯一入口**。
 *
 * 取代此前散落在 8 处的 `0x123123123` / `0x456456456` 硬编码（设计文档 §2.2）。
 *
 * 解析顺序：
 *   ① DB `Ccu.resource_addr`（拓扑初始化时由 FillCcu 按 device 规格写入，per-rank per-die 唯一）
 *   ② 回退：按 `Device.soc_version` → DeviceSpecRegistry 读 yaml 推导
 *      （mock-comm 路径不经 InitClusterStaticTopoData，DB 无行，见 §4.8.7 / O9）
 *
 * @param deviceKey Device 表主键
 * @param dieId     die 序号
 * @param baseAddr  [out] CCU 资源空间基址，如 rank0 die0 = 0x8e00000000
 * @return 两条路径都拿不到时返回 false（调用方须显式处理，不得回退到硬编码常量）
 *
 * ★ 成功结果按 (deviceKey, dieId) 进程级缓存，重复调用不产生 SQL（见 ResetDeviceSpecCache）。
 */
bool GetCcuResourceBaseAddr(uint64_t deviceKey, uint32_t dieId, uint64_t& baseAddr);

/**
 * @brief 取某 device 绑定的 device 规格（yaml 权威源）—— CCU 资源规格的**唯一读取入口**。
 *
 * 取代此前散落在 proxy level1 / runner / checker 三侧、各自硬编码的容量表与区域偏移表
 * （`CCU_V1_CAPACITY`/`CCU_V2_CAPACITY`/`V1_*_OFFSET`/`XN_*_ADDR_A6`/`CCU_MS_START_ADDR` 等，
 * 设计文档 §2.5 / §4.5.4-4.5.6）。容量、区域偏移/步长、MS 交织几何全部由本规格的
 * regions/ms 派生，不再出现字面量。
 *
 * 解析顺序（与 GetCcuResourceBaseAddr 同源）：
 *   ① DB `DeviceSpecBinding` → `DeviceSpec`（拓扑初始化时由 PersistDeviceSpecs 落库）
 *   ② 回退：按 `Device.soc_version` → DeviceSpecRegistry 读 yaml（mock-comm 路径不落库）
 *
 * @param deviceKey Device 表主键
 * @return 命中返回规格指针（进程级常驻、只读，可安全长期持有）；两条路径都拿不到返回 nullptr，
 *         调用方须显式处理，**不得回退到任何硬编码常量**（设计文档 §2.2）。
 *
 * ★ 本函数与 GetCcuResourceBaseAddr 的结果均进程级缓存（见 ResetDeviceSpecCache 注释），
 *   重复调用不产生 SQL。
 */
const sim::devspec::DeviceSpec* GetDeviceSpec(uint64_t deviceKey);
// 只读获取硬件默认核数，不回写 g_aivCoreNum/g_cubeCoreNum
bool GetHardwareCoreCounts(uint64_t deviceKey, uint32_t& vectorCoreNum, uint32_t& cubeCoreNum);
/**
 * @brief 清空 device 规格解析缓存（Device.soc_version 与 (device,die) → CCU 基址）。
 *
 * 缓存前提：两者都是 `Scope::Static` 数据 —— 由 InitClusterStaticTopoData 在 start 阶段
 * 一次性写入，运行期不再变更；而 `Db::` 薄层按其合同**不缓存**（db_sim_runner_ops.h），
 * 每次 GetById/GetOneByPred 都是一条 SQL。规格解析又处在 CCU 的热点路径上
 * （proxy L1 每次资源分配 / 每次取址、A5 每条通道、checker 每卡启动解析），
 * 故在此按 key 常驻，把重复解析降为 0 次读库（设计文档 §4.5.5/§4.5.6 的"规格只解析一次"口径）。
 *
 * 需要显式清空的场景：① 同一进程内重新初始化拓扑；② 经 `hccl-vm table update` 改了
 * Device.soc_version；③ UT 重置 DB / DeviceSpecRegistry。
 */
void ResetDeviceSpecCache();

aclError GetContextByDevId(uint32_t deviceId, Context& context);
aclError GetPortByName(uint64_t serverKey, uint32_t phyDevId, const std::string& name, Port& port);
aclError GetEndPointByIpAddr(const std::string& ip, EndPoint& endPoint);
aclError GetEndPointByEid(const IpAddress& addr, EndPoint& endPoint);
// EID精确匹配失败时, 若为可转化为IPv4的EID(IPv4兼容格式::1.1.0.1, 高12字节全0; 或IPv4映射格式::ffff:a.b.c.d),
// 按低32位IPv4回退匹配EndPoint.ip_addr(与真实驱动v4->EID解析语义一致)
aclError GetEndPointByEidOrIpV4(const IpAddress& addr, EndPoint& endPoint);
// 按EID查ranktable.json记录的rankId(RankEidMap表); estimate模式Communicator表无对端行, 对端rank以此为准
bool GetRankIdByEid(const IpAddress& addr, uint32_t& rankId);
aclError GetPortById(uint64_t portId, Port& port);

uint32_t GetAICpuCount(uint64_t deviceId);
uint32_t GetAICoreCount(uint64_t deviceId);
uint32_t GetVectorCoreCount(uint64_t deviceId);
uint32_t GetCubeCoreCount(uint64_t deviceId);
std::string GetHardwareTypeByDevice(uint64_t deviceId);
bool GetCommRankByDeviceId(uint64_t commId, uint64_t deviceId, uint32_t& rankId);
bool ResetAllDeviceLogicId();
bool GetRankIdByMPI(uint32_t& rankId, uint64_t& serverId);
uint64_t GetCurServerId();

// ==================== rank 映射模式判定与 hltRankInfo 解析(设计文档 §5.1/§5.3) ====================
// mock-comm(生成侧)与 proxy 桩(运行侧)共用同一判定/解析, 保证两侧对同一环境得出同一模式。
enum class RankMapMode : uint8_t {
    Default = 0, // 取余方式(现状): rankId==mpiRank, logicDevId=rankId%D
    Pytorch = 1, // HCCL_VM_ENABLE_PYTORCH=1: local-order 选卡 + SERVER_INDEX 定位
    Hlt = 2, // HLT_RANK_INFO 环境变量指定的 hltRankInfo: rankId/phyDevId 逐行遵从文件(首列为叶子内物理id)
    Conflict = 3 // pytorch env 与 HLT_RANK_INFO 同时存在(§5.7 互斥), 调用方必须 fail-fast
};

// hltRankInfo 单行(与 hlt gethltRankInfo 的 RankInfo_t 对应字段一致)
struct HltRankLine {
    uint32_t phyDevId{0}; // 文件首列: 叶子内物理id(device physic id); hlt 用例经 drvDeviceGetIndexByPhyId
                          // 换算为逻辑id后调 aclrtSetDevice(逻辑id), 故工具侧需先反查 nodeMeta 下标得 logicDevId
    uint32_t rankId{0}; // 文件第二列: hcclRankid
};

// 模式判定: pytorch env → $HLT_RANK_INFO(文件存在则命中) → default。
// 不探测业务 cwd 的 ./hltRankInfo(接口用例不使用该文件, cwd 残留曾致误判);
// hlt 模式必须显式 export HLT_RANK_INFO 指定文件路径。
// 返回 Hlt 时 hltFilePath 输出命中的文件路径(供解析与日志); 每次调用显式打印判定结果(R4)。
RankMapMode DetectRankMapMode(std::string& hltFilePath);

// 解析全局 hltRankInfo: 首行 rankSize, 后续每行 "devId,rankId"(devId 为叶子内物理id)。
// 与 hlt gethltRankInfo(hlt_procs_test_main.cpp) 逐语义对齐: 空行跳过、无逗号行跳过(WARN,
// 由 W1 行数校验兜底)、stoi 异常报错、负数报错。行序==MPI rank 序契约由调用方校验(W系列)。
bool ParseHltRankInfo(const std::string& path, uint32_t& rankSize, std::vector<HltRankLine>& lines, std::string& err);

// 公共解析函数: 解析topo_meta yaml(或ranktable模式下的data/ranktable.json)生成通信域server有序表.
// topoMeta非空时直接使用调用方已解析的结果, 避免重复读文件
bool ParseCommConfigData(const std::string& fileName, const TopoMeta* topoMeta, CommConfigData& data);
// mock-comm每次执行时调用: 覆盖TopoMetaConfig表项并刷新本进程通信域配置缓存
bool RefreshTopoMetaConfig(const std::string& fileName, const TopoMeta* topoMeta = nullptr);
// 通信域重置时清空进程缓存, 下次使用时按TopoMetaConfig表项重新加载
void ResetCommConfigData();
// 获取通信域配置中的总rank数，加载失败时返回0
uint32_t GetCommConfigTotalRankNum();
// rankId → 所属server的serverKey
bool GetServerKeyByRankId(uint32_t rankId, uint64_t& serverKey);
// rankId → 完整映射条目(serverKey/logicDevId/phyDevId); ranks[]未构建或越界时返回false
bool GetRankEntry(uint32_t rankId, RankEntry& entry);
// serverKey + 物理device id → 通信域内device序号(与Device.logic_id一致)
aclError GetDevIndexByPhyId(uint64_t serverKey, uint32_t phyId, uint32_t& devIndex);

} // namespace sim::runtime

#endif // _SIM_RUNNER_COMMOM_H_
