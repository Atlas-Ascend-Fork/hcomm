/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// 日志染色: 模块 tag (须在 include sim_log.h 之前)
#define HCCL_VM_MODULE "TOPO_ADDR_STUB"

#include <cstddef>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>

#include <nlohmann/json.hpp>

#include "sim_common_api.h"
#include "sim_log.h"
#include "runtime_state/db_sim_runner_common.h"
#include "runtime_state/db_sim_runner_ops.h"
#include "runtime_state/sim_models.h"

namespace {

/**
 * @brief 定位当前业务进程所属 server 的 hccl_rootinfo.json 绝对路径。
 *
 * hcomm 的 TopoAddrInfoGetSize/Get 原本按 phyId 走 hal_get_mainboard_id -> dcmi 采集链现造 rootinfo；
 * 虚拟环境无 dcmi 库，整条链必然失败。模拟器早已为每个 server 生成了结构一致的 rootinfo.json
 * （与 hcomm RootInfoToString 输出同构），此处直接重定向过去：
 *   server形态: config/network/cluster/<cluster>/superpod<pod_id>/server<server_id>/hccl_rootinfo.json
 *   POD形态   : config/network/cluster/<cluster>/superpod<pod_id>/server<server_id>/board<board_id>/hccl_rootinfo.json
 *               (generate_server_topo.sh: POD形态rootinfo每board一份, 输出到board{b}/子目录)
 * 形态分派依据Server.form_type(servers_info.json透传, 缺省"server")。
 * cluster 名来自 host fork 子 bash 时注入的 HCCL_VM_CLUSTER_NAME；
 * pod_id/server_id 由 GetCurServerId() 反查 Server 表得到。
 */
std::string ResolveLocalRootinfoPath(int phyId)
{
    const char* cluster = std::getenv("HCCL_VM_CLUSTER_NAME");
    if (cluster == nullptr || cluster[0] == '\0') {
        HCCL_VM_ERROR("[TopoAddrInfo] HCCL_VM_CLUSTER_NAME not set, cannot locate rootinfo.json");
        return {};
    }

    const uint64_t serverKey = sim::runtime::GetCurServerId();
    if (serverKey == 0) {
        HCCL_VM_ERROR("[TopoAddrInfo] GetCurServerId failed, phyId={}", phyId);
        return {};
    }

    // 校验 phyId 确实属于当前 server（与真实 TopoAddrInfo* 按 phyId 取本机拓扑的语义对齐）；
    // 查不到不致命，仍按 server 返回，仅告警。
    auto devRet = sim::runtime::Db::GetOneByPred<sim::runtime::Device>(HcclSim::Storage::And(
        HcclSim::Storage::Eq(&sim::runtime::Device::server_id, serverKey),
        HcclSim::Storage::Eq(&sim::runtime::Device::physical_id, static_cast<uint32_t>(phyId))));
    if (!devRet.ok()) {
        HCCL_VM_WARN(
            "[TopoAddrInfo] device not found by phyId={} serverKey={}, fallback to server rootinfo", phyId, serverKey);
    }

    const auto serverRet = sim::runtime::Db::GetById<sim::runtime::Server>(serverKey);
    if (!serverRet.ok()) {
        HCCL_VM_ERROR("[TopoAddrInfo] server not found by serverKey={}", serverKey);
        return {};
    }

    // rootinfo.json布局按拓扑形态分派(Server.form_type, servers_info.json透传):
    // server形态位于server根目录; POD形态每board一份, 位于board{board_id}/子目录
    std::string rel = std::string("config/network/cluster/") + cluster + "/superpod" + std::to_string(serverRet->pod_id)
                      + "/server" + std::to_string(serverRet->server_id);
    if (std::strcmp(serverRet->form_type, "pod") == 0) {
        rel += "/board" + std::to_string(serverRet->board_id);
    } else if (std::strcmp(serverRet->form_type, "server") != 0 && serverRet->form_type[0] != '\0') {
        HCCL_VM_WARN("[TopoAddrInfo] unknown form_type={}, fallback to server layout", serverRet->form_type);
    }
    rel += "/hccl_rootinfo.json";
    const std::string absPath = InstallPath::ResolveToInstallRoot(rel);
    HCCL_VM_INFO("[TopoAddrInfo] resolved rootinfo path: phyId={} serverKey={} -> {}", phyId, serverKey, absPath);
    return absPath;
}

/**
 * @brief 原样读取 rootinfo 文件内容（不做任何改写，格式正确性由 rootinfo 生成侧保证）。
 * @return 文件内容；失败返回空串
 */
std::string ReadRootinfoRaw(const std::string& path)
{
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        HCCL_VM_ERROR("[TopoAddrInfo] open failed: path={}", path);
        return {};
    }
    std::stringstream ss;
    ss << ifs.rdbuf();
    return ss.str();
}

/**
 * @brief 读取 server rootinfo 并按 phyId 过滤出本 rank 单条 device。
 *
 * 模拟器侧整 server rootinfo 的 netLayer=0 含全部 device（local_id 0..N-1）。
 * 而 hcomm RankInfoDetectClient::ConstructRankTable 对每个业务进程：
 *   1) 拿本桩返回的整份 rootinfo；
 *   2) GetLocalDevInfoJson 按 device_id==devPhyId_ 过滤出本 rank 一条；
 *   3) 只把这一条 push 进 rank_list，再 Deserialize 建 rank_graph。
 * 单机多 rank 时各进程 devPhyId_ 不同（0/1/...），最终 rank_list 只含本 rank，
 * 不会把整 server 的 Peer 全加进同一 netLayer=0 netInstance → 不会撞 localId。
 * 但真实 libacl_rt 的 aclrtGetPhyDevIdByUserDevId 在虚拟环境拿不到硬件 phyId，
 * 模拟器已补桩让 devPhyId_ 正确（见 aclrt_device_stub.cc）。
 * 为让 hcomm 消费语义与真实环境完全对齐，本桩直接把 rootinfo 过滤成单 device：
 *   - rank_list 只保留 device_id==phyId 的一条；
 *   - rank_count 同步改 1，否则 CheckRootInfoJson 的 rank_count==rank_list.size() 校验失败。
 * 真实环境 hcomm 拿到的 rootinfo 本就只含本机可见 device，此处与真实环境语义一致。
 * @return 过滤后的 rootinfo 内容；失败返回空串
 */
std::string ReadRootinfoFilteredByPhyId(const std::string& path, int phyId)
{
    const std::string content = ReadRootinfoRaw(path);
    if (content.empty()) {
        return {};
    }

    nlohmann::json j;
    try {
        j = nlohmann::json::parse(content);
    } catch (const std::exception& e) {
        HCCL_VM_ERROR("[TopoAddrInfo] rootinfo json parse failed: path={} err={}", path, e.what());
        return {};
    }

    if (!j.contains("rank_list") || !j["rank_list"].is_array()) {
        HCCL_VM_ERROR("[TopoAddrInfo] rootinfo missing rank_list array: path={}", path);
        return {};
    }

    nlohmann::json filtered = nlohmann::json::array();
    bool found = false;
    for (const auto& rank : j["rank_list"]) {
        const int devId = rank.value("device_id", -1);
        if (devId == phyId) {
            filtered.push_back(rank);
            found = true;
            break;
        }
    }
    if (!found) {
        HCCL_VM_ERROR("[TopoAddrInfo] no device_id==phyId={} in rank_list: path={}", phyId, path);
        return {};
    }

    j["rank_list"] = filtered;
    j["rank_count"] = 1; // 与过滤后 rank_list.size() 对齐，否则 CheckRootInfoJson 校验失败

    const std::string out = j.dump(4);
    HCCL_VM_INFO("[TopoAddrInfo] filtered rootinfo for phyId={} path={}", phyId, path);
    return out;
}

} // namespace

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief 拦截 hcomm 的 topo_addr_info 模块, 直接返回模拟器安装目录下的 topo.json 路径。
 * @param phyId    NPU 物理 ID (模拟器统一拓扑, 忽略)
 * @param filePath [out] 拓扑文件路径输出缓冲
 * @param bufSize  filePath 的最大长度
 * @return 0 成功, 非 0 失败 (与 hcomm 约定一致)
 */
int TopoAddrInfoGetTopoFilePath(int phyId, char* filePath, size_t bufSize)
{
    (void)phyId;

    if (filePath == nullptr || bufSize == 0) {
        HCCL_VM_ERROR(
            "[TopoAddrInfoGetTopoFilePath] invalid args: filePath={:p}, bufSize={}", static_cast<void*>(filePath),
            bufSize);
        return -1;
    }

    const std::string topoPath = InstallPath::ResolveToInstallRoot("data/topo.json");
    if (topoPath.size() + 1 > bufSize) {
        HCCL_VM_ERROR(
            "[TopoAddrInfoGetTopoFilePath] topo path too long: path={}, len={}, bufSize={}", topoPath, topoPath.size(),
            bufSize);
        return -1;
    }

    (void)std::memcpy(filePath, topoPath.c_str(), topoPath.size() + 1);
    HCCL_VM_INFO("[TopoAddrInfoGetTopoFilePath] return topo path directly: {}", topoPath);
    return 0;
}

/**
 * @brief 拦截 hcomm 的 TopoAddrInfoGetSize，返回本 server rootinfo.json 的实际文件大小。
 * @param phyId NPU 物理 ID（用于定位所属 server）
 * @param size  [out] rootinfo 内容字节数
 * @return 0 成功, 非 0 失败 (与 hcomm 约定一致)
 */
int TopoAddrInfoGetSize(int phyId, size_t* size)
{
    if (size == nullptr) {
        HCCL_VM_ERROR("[TopoAddrInfoGetSize] invalid args: size is null");
        return -1;
    }

    const std::string rootinfoPath = ResolveLocalRootinfoPath(phyId);
    if (rootinfoPath.empty()) {
        return -1;
    }

    // 返回"按 phyId 过滤成单 device 后"的内容大小，与 TopoAddrInfoGet 实际写出的字节数严格一致。
    const std::string content = ReadRootinfoFilteredByPhyId(rootinfoPath, phyId);
    if (content.empty()) {
        HCCL_VM_ERROR("[TopoAddrInfoGetSize] read/filter failed: path={} phyId={}", rootinfoPath, phyId);
        return -1;
    }
    *size = content.size();
    HCCL_VM_INFO("[TopoAddrInfoGetSize] phyId={} size={} path={}", phyId, *size, rootinfoPath);
    return 0;
}

/**
 * @brief 拦截 hcomm 的 TopoAddrInfoGet，读取本 server rootinfo.json 内容填入 rankInfo。
 * @param phyId    NPU 物理 ID（用于定位所属 server）
 * @param rankInfo [out] 输出缓冲
 * @param bufSize  [in/out] 入参为缓冲容量，出参为实际写入字节数
 * @return 0 成功, 非 0 失败 (与 hcomm 约定一致)
 */
int TopoAddrInfoGet(int phyId, char* rankInfo, size_t* bufSize)
{
    if (rankInfo == nullptr || bufSize == nullptr) {
        HCCL_VM_ERROR(
            "[TopoAddrInfoGet] invalid args: rankInfo={:p}, bufSize={:p}", static_cast<void*>(rankInfo),
            static_cast<void*>(bufSize));
        return -1;
    }

    const std::string rootinfoPath = ResolveLocalRootinfoPath(phyId);
    if (rootinfoPath.empty()) {
        return -1;
    }

    const std::string content = ReadRootinfoFilteredByPhyId(rootinfoPath, phyId);
    if (content.empty()) {
        HCCL_VM_ERROR("[TopoAddrInfoGet] read/filter failed: path={} phyId={}", rootinfoPath, phyId);
        return -1;
    }
    if (content.size() > *bufSize) {
        HCCL_VM_ERROR(
            "[TopoAddrInfoGet] buffer too small: path={}, contentSize={}, bufSize={}", rootinfoPath, content.size(),
            *bufSize);
        return -1;
    }

    (void)std::memcpy(rankInfo, content.data(), content.size());
    *bufSize = content.size();
    HCCL_VM_INFO("[TopoAddrInfoGet] phyId={} read {} bytes from {}", phyId, content.size(), rootinfoPath);
    return 0;
}

#ifdef __cplusplus
}
#endif
