/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <thread>
#include "internal_exception.h"
#include <cstdlib>
#include <fstream>
#include <limits.h>
#include <cstring>
#include <algorithm>
#include <set>
#include <string>
#include <vector>
#include "rank_info_detect_client.h"
#include "ip_address.h"
#include "bootstrap_ip.h"
#include "env_logic_superpod_config.h"
#include "root_handle_v2.h"
#include "env_config/env_config_v2.h"
#include "host_buffer.h"
#include "binary_stream.h"
#include "hccp_peer_manager.h"
#include "orion_adapter_hccp.h"
#include "orion_adapter_rts.h"
#include "host_socket_handle_manager.h"
#include "topo_addr_info.h"
#include "adapter_error_manager_pub.h"
#include "common/hccl_log_keywords_pub.h"
#include "network_api_exception.h"
#include "not_support_exception.h"
#include "phy_topo_builder.h"
#include "preempt_port_manager_v2.h"
#include "sal.h"
#include "json/json_api.h"
#include "rank_table_report_macro.h"
#include "server_socket/server_socket_mgr.h"
#include "port.h"

namespace Hccl {
namespace {
    constexpr u32 HOST_DATA_BASE_PORT = 60000;
    constexpr u32 HOST_DATA_PORT_COUNT = 15;
    // 无UB场景下level0的兜底netInstId前缀，仅用于日志辨识实例用途；
    // 下游识别兜底层一律依据pcie_fallback标记字段，不依赖此名称。
    // 后缀拼接本机host ip：同一服务器内rank共享同一level0实例（PCIe fullmesh），跨服务器实例隔离，
    // 与原始level0按server划分（server mac）的语义一致，跨机流量走上层网络（RoCE等）
    constexpr const char* PCIE_FALLBACK_NET_INST_ID = "l0_pcie_fallback";

    // agent 侧遗言日志的失败列表打印前缀长度上限
    bool ParseFailedId(const std::string& str, u32& value)
    {
        if (str.empty() || str.find_first_not_of("0123456789") != std::string::npos) {
            return false;
        }
        return SalStrToULong(str, HCCL_BASE_DECIMAL, value) == HCCL_SUCCESS;
    }

    // 解析区间压缩失败列表（"a-b,c" 格式）
    bool ParseFailedIdListCount(const std::string& failedList, u64& failedCount)
    {
        failedCount = 0;
        if (failedList.empty()) {
            return false;
        }
        size_t pos = 0;
        while (pos < failedList.size()) {
            size_t segEnd = failedList.find(',', pos);
            if (segEnd == std::string::npos) {
                segEnd = failedList.size();
            }
            const std::string segment = failedList.substr(pos, segEnd - pos);
            const size_t dashPos = segment.find('-');
            if (dashPos == std::string::npos) {
                u32 rankId = 0;
                if (!ParseFailedId(segment, rankId)) {
                    return false;
                }
                failedCount += 1;
            } else {
                u32 first = 0;
                u32 last = 0;
                if (!ParseFailedId(segment.substr(0, dashPos), first)
                    || !ParseFailedId(segment.substr(dashPos + 1), last) || last < first) {
                    return false;
                }
                failedCount += static_cast<u64>(last - first) + 1;
            }
            pos = segEnd + 1;
        }
        return true;
    }

    // 读满 dataLen 字节：收得到就一直收，收不到且到点才失败（0 字节视为对端关闭）
    bool
    RecvWithDeadline(Socket& socket, void* data, u64 dataLen, const std::chrono::steady_clock::time_point& deadline)
    {
        u8* recvBuf = static_cast<u8*>(data);
        u64 recvLen = 0;
        while (recvLen < dataLen) {
            u64 recvSize = 0;
            HcclResult ret = socket.IRecv(recvBuf + recvLen, dataLen - recvLen, recvSize);
            if (ret != HCCL_SUCCESS && ret != HCCL_E_AGAIN) {
                HCCL_ERROR(
                    "[RankInfoDetectClient::%s] IRecv fail, ret[%d], dataLen[%llu], recvLen[%llu].", __func__,
                    static_cast<int>(ret), dataLen, recvLen);
                return false;
            }
            if (ret == HCCL_SUCCESS) {
                if (recvSize == 0) {
                    HCCL_ERROR(
                        "[RankInfoDetectClient::%s] recv fail, peer closed, dataLen[%llu], recvLen[%llu].", __func__,
                        dataLen, recvLen);
                    return false;
                }
                recvLen += recvSize;
                continue;
            }
            if (std::chrono::steady_clock::now() >= deadline) {
                HCCL_ERROR(
                    "[RankInfoDetectClient::%s] recv timeout, dataLen[%llu], recvLen[%llu].", __func__, dataLen,
                    recvLen);
                return false;
            }
            SaluSleep(ONE_MILLISECOND_OF_USLEEP);
        }
        return true;
    }

    // 打印临终遗言：格式化（截断 + 计数）
    void PrintFailedAgentIdList(const std::string& failedAgentIdList)
    {
        u64 failedCount = 0;
        bool parseOk = false;
        const std::string printList = FormatFailedAgentIdList(failedAgentIdList, failedCount, parseOk);
        if (parseOk) {
            HCCL_ERROR(
                "[%s][%s] Failed to connect agent, failedRankIdList[%s], failedCount[%llu]",
                LOG_KEYWORDS_INIT_GROUP.c_str(), LOG_KEYWORDS_RANKTABLE_DETECT.c_str(), printList.c_str(),
                static_cast<unsigned long long>(failedCount));
            return;
        }
        HCCL_ERROR(
            "[%s][%s] Failed to connect agent, failedRankIdList[%s]", LOG_KEYWORDS_INIT_GROUP.c_str(),
            LOG_KEYWORDS_RANKTABLE_DETECT.c_str(), printList.c_str());
    }

    // 无UB场景兜底：探测不到UB时rootinfo中rank无level0，插入一个带本卡vnic地址的兜底level0，
    // 保证rankGraph按level0建图不抛异常；链路由RankGraphBuilder按PCIE兜底合成。
    // rank_addr_list需填入本卡vnic IP：SocketManager的端口map按各层rank_addr_list的addr索引，
    // 缺失会导致设备端口查询返回0，server随机监听、client连0端口，建链失败。
    HcclResult InsertPcieFallbackLevel0(std::string& localDevInfoJson, u32 devPhyId)
    {
        const std::string fallbackNetInstId
            = StringFormat("%s_%s", PCIE_FALLBACK_NET_INST_ID, GetBootstrapIp(devPhyId).GetIpStr().c_str());
        IpAddress vnicIp;
        bool vnicQueryOk = false;
        try {
            HrtRaSocketGetVnicIpInfos(devPhyId, DeviceIdType::DEVICE_ID_TYPE_PHY_ID, devPhyId, vnicIp);
            vnicQueryOk = true;
        } catch (const HcclException& e) {
            HCCL_ERROR(
                "[%s] get local vnic ip failed, pcie fallback level0 has no rank_addr entry, devPhyId[%u], reason[%s].",
                __func__, devPhyId, e.what());
        }
        return hccl::AddRootInfoPcieFallbackLevel0(localDevInfoJson, fallbackNetInstId, vnicQueryOk, vnicIp);
    }

    std::string QueryTopoFilePathByDevice()
    {
        const size_t bufSize = 1024;
        s32 userDevId = 0;
        CHK_RET_THROW(InternalException, "[QueryTopoFilePathByDevice] HrtGetDevice failed", HrtGetDevice(userDevId));
        DevId devPhyIdOut = 0;
        CHK_RET_THROW(
            InternalException, "[QueryTopoFilePathByDevice] HrtGetDevicePhyIdByUserDevId failed",
            HrtGetDevicePhyIdByUserDevId(userDevId, devPhyIdOut));
        auto devPhyId = static_cast<uint32_t>(devPhyIdOut);
        std::vector<char> buffer(bufSize, '\0');
        int result = TopoAddrInfoGetTopoFilePath(devPhyId, buffer.data(), buffer.size());
        CHK_PRT_THROW(
            result != 0, HCCL_ERROR("[%s] Get topo file path failed.", __func__), InvalidParamsException,
            "Get topo file path failed.");
        return std::string(buffer.data());
    }

    HcclResult CheckTopoFilePath(const std::string& topoFilePath)
    {
        char resolvedPath[PATH_MAX] = {0};
        CHK_PRT_RET(
            realpath(topoFilePath.c_str(), resolvedPath) == nullptr,
            HCCL_ERROR("[%s] topo_file_path[%s] is not a valid real path", __func__, topoFilePath.c_str()),
            HCCL_E_PARA);
        return HCCL_SUCCESS;
    }

    std::string QueryRootInfoTopoFilePath()
    {
        std::string filePath = "/etc/hccl_rootinfo.json";
        std::string configJson{};
        std::string topoFilePath{};
        std::ifstream file(filePath);
        if (file.good()) {
            HcclResult parseRet = hccl::ParseRootInfoConfigFile(filePath, configJson);
            if (parseRet == HcclResult::HCCL_E_PARA) {
                THROW<InvalidParamsException>(StringFormat("[%s] ParseFileToJson failed with param error", __func__));
            } else if (parseRet != HcclResult::HCCL_SUCCESS) {
                THROW<InternalException>(StringFormat("[%s] ParseFileToJson failed, ret[%d]", __func__, parseRet));
            }
            HcclResult jsonRet = hccl::GetRootInfoTopoFilePathFromConfig(configJson, topoFilePath);
            if (jsonRet != HCCL_SUCCESS) {
                THROW<InvalidParamsException>(
                    StringFormat("error occurs when parser object of propName \"topo_file_path\""));
            }
        } else {
            topoFilePath = QueryTopoFilePathByDevice();
        }

        HcclResult topoRet = CheckTopoFilePath(topoFilePath);
        CHK_PRT_THROW(
            topoRet != HCCL_SUCCESS, HCCL_ERROR("[%s] CheckTopoFilePath failed, ret[%d]", __func__, topoRet),
            InvalidParamsException, "CheckTopoFilePath failed");
        return topoFilePath;
    }
} // namespace

// 遗言日志格式化：超长列表截断为 MAX_FAILED_LIST_PRINT_LEN 前缀 + "..."
std::string FormatFailedAgentIdList(const std::string& failedAgentIdList, u64& failedCount, bool& parseOk)
{
    std::string printList = failedAgentIdList;
    if (printList.size() > MAX_FAILED_LIST_PRINT_LEN) {
        printList = printList.substr(0, MAX_FAILED_LIST_PRINT_LEN) + "...";
    }
    parseOk = ParseFailedIdListCount(failedAgentIdList, failedCount);
    return printList;
}

// 失败 agent 上报等待窗口：min(max(linkTimeOutSec, 0) + SOCKET_LINK_EXTRA_TIMEOUT, MAX_ERROR_BROADCAST_WAIT_SEC)。
u32 GetErrorBroadcastWaitSeconds(s32 linkTimeOutSec)
{
    const u32 baseSec = (linkTimeOutSec > 0) ? static_cast<u32>(linkTimeOutSec) : 0U;
    const u32 waitSec = baseSec + SOCKET_LINK_EXTRA_TIMEOUT;
    return (waitSec > MAX_ERROR_BROADCAST_WAIT_SEC) ? MAX_ERROR_BROADCAST_WAIT_SEC : waitSec;
}

HcclResult RankInfoDetectClient::Setup(RankTableInfo& rankTable)
{
    // 1. 构造localRankTable
    RankTableInfo localRankTable{};
    HcclResult ret = ConstructRankTable(localRankTable);
    CHK_PRT_RET(
        ret != HCCL_SUCCESS,
        HCCL_ERROR("[RankInfoDetectClient::%s] ConstructRankTable failed, ret[%d].", __func__, ret), ret);

    // 有效层解析失败也参与控制面汇总，使其他 rank 能收到同一失败结果。
    PrepareNetLayerCheck(localRankTable.ranks.front());

    // 若启用单卡多进程抢占端口则执行
    TRY_CATCH_RETURN(hcomm::GetServerSocketMgr().ServerInitAll(localRankTable.ranks[0]););
    ret = HostListenPortDetect(localRankTable.ranks[0]);
    CHK_PRT_RET(
        ret != HCCL_SUCCESS,
        HCCL_ERROR("[RankInfoDetectClient::%s] HostListenPortDetect failed, ret[%d].", __func__, ret), ret);

    // 2. 连接root节点
    CHK_RET(Connect());

    // 3. 发送本端agentId和rankSize
    CHK_RET(SendAgentIdAndRankSize());

    // 4. 发送给root节点
    CHK_RET(SendLocalRankTable(localRankTable));

    // 5. 接收完整 rankTable
    CHK_RET(RecvRankTable());
    rankTable = std::move(rankTable_);
    return HCCL_SUCCESS;
}

HcclResult RankInfoDetectClient::WaitForNextBroadcast(RankTableInfo& rankTable, uint32_t expectedRankCount)
{
    HCCL_INFO("[RankInfoDetectClient::%s] start.", __func__);
    vector<char> rankInfoMsg{};
    HcclResult ret = RecvRankTableMsg(rankInfoMsg);
    CHK_PRT_RET(
        ret != HCCL_SUCCESS, HCCL_ERROR("[RankInfoDetectClient::%s] RecvRankTableMsg failed, ret[%d].", __func__, ret),
        ret);
    TRY_CATCH_RETURN(CHK_RET(ParseRankTable(rankInfoMsg)););
    // Grow 只接收本轮汇总失败，不使用初始建域的本地选层状态重新比较。
    CHK_PRT_RET(
        remoteNetLayerCheck_.result != HCCL_SUCCESS,
        HCCL_ERROR(
            "[NetLayerConsistency] grow rejected, rank[%u], expectedRankCount[%u], result[%u]", rankId_,
            expectedRankCount, remoteNetLayerCheck_.result),
        static_cast<HcclResult>(remoteNetLayerCheck_.result));
    // 校验 rankTable 有效性，防止空表/0 rankCount 被当合法结果使用
    CHK_PRT_RET(
        rankTable_.rankCount == 0,
        HCCL_ERROR("[RankInfoDetectClient::%s] parsed rankTable rankCount is 0, invalid.", __func__), HCCL_E_INTERNAL);
    // Grow rankCount 变化：先用预期值校验，通过后再更新 rankSize_
    rankSize_ = expectedRankCount;
    ret = VerifyRankTable();
    CHK_PRT_RET(
        ret != HCCL_SUCCESS, HCCL_ERROR("[RankInfoDetectClient::%s] VerifyRankTable failed, ret[%d].", __func__, ret),
        ret);
    rankTable = rankTable_;
    HCCL_INFO("[RankInfoDetectClient::%s] end, rankCount[%u].", __func__, rankTable_.rankCount);
    return HCCL_SUCCESS;
}

HcclResult RankInfoDetectClient::Connect()
{
    TRY_CATCH_RETURN(clientSocket_->Connect(););
    HcclResult ret = CheckStatus();
    CHK_PRT_RET(
        ret != HCCL_SUCCESS, HCCL_ERROR("[RankInfoDetectClient::%s] CheckStatus failed, ret[%d].", __func__, ret), ret);
    return HCCL_SUCCESS;
}

HcclResult RankInfoDetectClient::CheckStatus()
{
    HCCL_DEBUG("[RankInfoDetectClient::%s] start.", __func__);

    auto startTime = std::chrono::steady_clock::now();
    auto timeout = std::chrono::seconds(EnvConfig::GetInstance().GetSocketConfig().GetLinkTimeOut());

    while (true) {
        bool isTimeout = ((std::chrono::steady_clock::now() - startTime) >= timeout);
        if (isTimeout) {
            const auto elapsed
                = std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now() - startTime);
            RPT_INPUT_ERR(
                isTimeout, "EI0015", std::vector<std::string>({"error_reason"}),
                std::vector<std::string>({StringFormat(
                    "Receiving message from the root node timed out "
                    "after %lld seconds. Timeout was set to %lld seconds. "
                    "Check whether node rankId[%u] reports an error",
                    static_cast<long long>(elapsed.count()), static_cast<long long>(timeout.count()), rankId_)}));
            HCCL_ERROR(
                "[%s][%s] errNo[0x%016llx] topo exchange agent get socket timeout, timeout[%lld s], rankId[%u]",
                LOG_KEYWORDS_INIT_GROUP.c_str(), LOG_KEYWORDS_RANKTABLE_DETECT.c_str(),
                HCOM_ERROR_CODE(HcclResult::HCCL_E_TIMEOUT), static_cast<long long>(timeout.count()), rankId_);
            // 建链超时后 sleep，避免上层应用提前退出，确保其他正常 client 能够收到 server 发出的临终遗言。
#ifdef OPEN_HCCL_TEST
            sleep(WAIT_ERROR_BROADCAST_TIME);
#else
            sleep(GetErrorBroadcastWaitSeconds(EnvConfig::GetInstance().GetSocketConfig().GetLinkTimeOut()));
#endif
            return HCCL_E_TIMEOUT;
        }

        if (clientSocket_->GetStatus() == SocketStatus::OK) {
            HCCL_DEBUG("[RankInfoDetectClient::%s] client get socket connection success.", __func__);
            break;
        }
    }

    HCCL_INFO("[RankInfoDetectClient::%s] end, connect ok.", __func__);
    return HCCL_SUCCESS;
}

HcclResult RankInfoDetectClient::SendAgentIdAndRankSize()
{
    HCCL_DEBUG("[RankInfoDetectClient::%s] start.", __func__);

    // 发送agentId
    std::string rankID = std::to_string(rankId_);
    std::string agentID = std::string(16 - rankID.length(), '0') + rankID;
    CHK_RET(socketAgent_.SendMsg(agentID.c_str(), agentID.size()));

    // 发送rankSize
    CHK_RET(socketAgent_.SendMsg(&rankSize_, sizeof(rankSize_)));

    HCCL_INFO(
        "[RankInfoDetectClient::%s] send agentID[%s] and rankSize_[%u] end.", __func__, agentID.c_str(), rankSize_);
    return HCCL_SUCCESS;
}

HcclResult RankInfoDetectClient::SendLocalRankTable(const RankTableInfo& localRankTable)
{
    HCCL_DEBUG("[RankInfoDetectClient::%s] start.", __func__);

    // 消息体: [RankTable序列化数据][step(u32)][NetLayerCheckInfo]；旧版客户端不带尾帧。
    BinaryStream binaryStream;
    CHK_RET(localRankTable.GetBinStream(true, binaryStream));
    binaryStream << currentStep_;
    localNetLayerCheck_.Serialize(binaryStream);

    // 字节流转换为vector<char>格式
    vector<char> sendMsg;
    TRY_CATCH_RETURN(binaryStream.Dump(sendMsg););

    // 发送
    CHK_RET(socketAgent_.SendMsg(sendMsg.data(), sendMsg.size()));

    HCCL_INFO("[RankInfoDetectClient::%s] end, currentStep_[%u].", __func__, currentStep_);
    currentStep_++;
    return HCCL_SUCCESS;
}

void RankInfoDetectClient::ConstructSingleRank(RankTableInfo& localRankTable)
{
    localRankTable.version = "2.0";
    localRankTable.rankCount = 1;
    hccl::NewRankInfo rankInfo{};
    rankInfo.rankId = rankId_;
    rankInfo.deviceId = devPhyId_;
    rankInfo.rankLevelInfos.emplace_back(hccl::RankLevelInfo{});
    CHK_PRT_CONT(GetLocalTlsStatus(rankInfo.tlsStatus), HCCL_WARNING("[GetLocalTlsStatus] Can not get TlsStatus"));
    CHK_PRT_CONT(
        GetLocalHostDpuTlsStatus(rankInfo.hostDpuTlsStatus),
        HCCL_WARNING("[GetLocalHostDpuTlsStatus] Can not get Host DPU TlsStatus"));
    localRankTable.ranks.emplace_back(rankInfo);

    // 打印
    localRankTable.Dump();
    HCCL_INFO(
        "[RankInfoDetectClient::%s] end, single rank, localRankTable[%s].", __func__,
        localRankTable.Describe().c_str());
}

HcclResult RankInfoDetectClient::ConstructRankTable(RankTableInfo& localRankTable)
{
    HCCL_INFO("[RankInfoDetectClient::%s] start.", __func__);

    // 探测及单rank构造前获取进程配置，后续建域复用首次成功解析的值。
    auto& logicSuperPodConfig = hccl::EnvLogicSuperPodConfig::GetInstance();
    CHK_RET(logicSuperPodConfig.Parse());
    const std::string& logicSuperPodId = logicSuperPodConfig.GetLogicSuperPodId();

    // 单rank建域时，RankTable也要携带本rank的逻辑超节点ID，供root汇总。
    if (rankSize_ == 1
        && (!logicSuperPodId.empty() || netLayerSelection_.GetMode() == hccl::NetLayerSelectionMode::DEFAULT)) {
        ConstructSingleRank(localRankTable);
        localRankTable.ranks.front().logicSuperPodId = logicSuperPodId;
        return HCCL_SUCCESS;
    }

    // 1. 解析文件topoInfo.json
    std::string filePath = "/etc/hccl_rootinfo.json";
    std::string configJson{};
    std::ifstream file(filePath);
    if (file.good()) {
        HcclResult parseRet = hccl::ParseRootInfoConfigFile(filePath, configJson);
        if (parseRet != HCCL_SUCCESS) {
            HCCL_ERROR(
                "[%s][%s] errNo[0x%016llx] ParseFileToJson failed, filePath[%s], ret[%d]",
                LOG_KEYWORDS_INIT_GROUP.c_str(), LOG_KEYWORDS_RANKTABLE_CHECK.c_str(), HCOM_ERROR_CODE(parseRet),
                filePath.c_str(), parseRet);
            return parseRet;
        }
    } else {
        size_t bufSize = 0;
        s32 result = TopoAddrInfoGetSize(devPhyId_, &bufSize); // 获取rankInfo大小，用于提前分配内存
        if (result != 0) {
            RPT_INPUT_ERR(
                true, "EI0015", std::vector<std::string>({"error_reason"}),
                std::vector<std::string>({StringFormat(
                    "Failed to obtain the topology address information of device %u (internal status %d)", devPhyId_,
                    result)}));
        } else if (bufSize > MAX_BUFFER_LEN) {
            RPT_INPUT_ERR(
                true, "EI0015", std::vector<std::string>({"error_reason"}),
                std::vector<std::string>(
                    {StringFormat("bufSize[%zu] exceeds max[%u], devPhyId[%u]", bufSize, MAX_BUFFER_LEN, devPhyId_)}));
        }
        CHK_PRT_RET(
            result != 0 || bufSize > MAX_BUFFER_LEN,
            HCCL_ERROR(
                "[%s][%s] errNo[0x%016llx] Get rankinfo size failed, devPhyId[%u], result[%d], bufSize[%zu]",
                LOG_KEYWORDS_INIT_GROUP.c_str(), LOG_KEYWORDS_RANKTABLE_CHECK.c_str(),
                HCOM_ERROR_CODE(HcclResult::HCCL_E_PARA), devPhyId_, result, bufSize),
            HCCL_E_PARA);
        std::vector<char> buffer(bufSize, '\0');
        result = TopoAddrInfoGet(devPhyId_, buffer.data(), &bufSize); // 获取rankInfo 并更新大小
        RPT_INPUT_ERR(
            result != 0, "EI0015", std::vector<std::string>({"error_reason"}),
            std::vector<std::string>({StringFormat(
                "Failed to obtain the topology address information of device %u (buffer size %zu bytes, internal "
                "status %d)",
                devPhyId_, bufSize, result)}));
        CHK_PRT_RET(
            result != 0,
            HCCL_ERROR(
                "[%s][%s] errNo[0x%016llx] Get rankinfo failed, devPhyId[%u], bufSize[%zu], result[%d]",
                LOG_KEYWORDS_INIT_GROUP.c_str(), LOG_KEYWORDS_RANKTABLE_CHECK.c_str(),
                HCOM_ERROR_CODE(HcclResult::HCCL_E_PARA), devPhyId_, bufSize, result),
            HCCL_E_PARA);
        std::string jsonString(buffer.data(), bufSize);
        CHK_RET(hccl::ParseRootInfoConfigJson(jsonString, configJson));
    }
    CHK_RET(hccl::CheckRootInfoConfig(configJson));

    // 2. 获取当前devPhyId_对应的devInfo
    std::string localDevInfoJson{};
    CHK_RET(hccl::SelectRootInfoLocalDevInfo(configJson, devPhyId_, rankId_, localDevInfoJson));
    // 3. 在反序列化和上报本地 RankTable 前改写 addr，确保后续全局 RankTable 和 RankGraph 使用选中地址
    CHK_RET(hccl::SelectRootInfoHostAddr(
        localDevInfoJson,
        [this](const IpAddress& addr) {
            return ProbeHostRoceAddr(addr);
        },
        devPhyId_, rankId_));

    // 无UB兜底：探测不到level0时插入PCIe兜底层，仅在level_list存在（RoCE主备探测已通过）后执行
    CHK_RET(InsertPcieFallbackLevel0(localDevInfoJson, devPhyId_));

    // 4. 组本地 RankTableInfo。rootinfo 不走 Check()，与旧 isCheck=false 一致。
    CHK_RET(hccl::BuildRootInfoLocalRankTable(configJson, localDevInfoJson, rankSize_, localRankTable));
    RPT_INPUT_ERR(
        localRankTable.ranks.empty(), "EI0016", std::vector<std::string>({"value", "variable", "expect"}),
        std::vector<std::string>({"0", "rank_list", "non-empty"}));
    CHK_PRT_RET(
        localRankTable.ranks.empty(),
        HCCL_ERROR(
            "[%s][%s] errNo[0x%016llx] local rank table has no rank", LOG_KEYWORDS_INIT_GROUP.c_str(),
            LOG_KEYWORDS_RANKTABLE_CHECK.c_str(), HCOM_ERROR_CODE(HcclResult::HCCL_E_PARA)),
        HCCL_E_PARA);
    // 逻辑超节点ID非空时随本地表上报，供建图入口在Build前做表侧改写。
    if (!logicSuperPodId.empty()) {
        localRankTable.ranks[0].logicSuperPodId = logicSuperPodId;
    }
    CHK_PRT_CONT(
        GetLocalTlsStatus(localRankTable.ranks[0].tlsStatus),
        HCCL_WARNING("[GetLocalTlsStatus] Can not get TlsStatus"));
    CHK_PRT_CONT(
        GetLocalHostDpuTlsStatus(localRankTable.ranks[0].hostDpuTlsStatus),
        HCCL_WARNING("[GetLocalHostDpuTlsStatus] Can not get Host DPU TlsStatus"));
    HCCL_INFO("[RankInfoDetectClient::%s] end.", __func__);
    return HCCL_SUCCESS;
}

s32 RankInfoDetectClient::ProbeHostRoceAddr(const IpAddress& hostAddr) const
{
    // hostAddr 来自 netLayer3 的 rank_addr_list，是 RoCE 数据通信地址；它不同于 RootInfoDetect
    // 使用的 rootHandle.ip，后者只负责控制面 socket 建链。
    RaInterface raInterface{devPhyId_, hostAddr};
    RdmaHandle rdmaHandle = nullptr;
    const s32 ret = HrtRaRdmaInit(HrtNetworkMode::PEER, raInterface, rdmaHandle);
    if (ret != 0) {
        return ret;
    }
    if (rdmaHandle != nullptr) {
        // RDMA handle 仅用于可用性探测，不参与后续通信，探测成功后立即释放。
        HrtRaRdmaDeInit(rdmaHandle, HrtNetworkMode::PEER);
    }
    HCCL_INFO(
        "[%s] host addr probe success, devPhyId[%u], rankId[%u], hostAddr[%s].", __func__, devPhyId_, rankId_,
        hostAddr.Describe().c_str());
    return 0;
}

HcclResult RankInfoDetectClient::RecvRankTableMsg(vector<char>& rankInfoMsg)
{
    HCCL_INFO("[RankInfoDetectClient::%s] start.", __func__);

    // 接收数据
    u64 revMsgLen = 0;
    std::unique_ptr<HostBuffer> msg = std::make_unique<HostBuffer>(MAX_BUFFER_LEN);
    char* msgAddr = reinterpret_cast<char*>(msg->GetAddr());
    // 多等 SOCKET_LINK_EXTRA_TIMEOUT：root 建链超时后还要做 mesh 和广播，遗言会晚于 linkTimeOut 才到。
    const s32 linkTimeOut = EnvConfig::GetInstance().GetSocketConfig().GetLinkTimeOut();
    const auto deadline
        = std::chrono::steady_clock::now()
          + std::chrono::seconds((linkTimeOut > 0 ? linkTimeOut : 0) + static_cast<s32>(SOCKET_LINK_EXTRA_TIMEOUT));
    bool recvOk = RecvWithDeadline(*clientSocket_, &revMsgLen, sizeof(revMsgLen), deadline);
    if (recvOk && (revMsgLen == 0 || revMsgLen > MAX_BUFFER_LEN)) {
        HCCL_ERROR("[RankInfoDetectClient::%s] Invalid length[%llu].", __func__, revMsgLen);
        recvOk = false;
    }
    if (recvOk) {
        recvOk = RecvWithDeadline(*clientSocket_, msgAddr, revMsgLen, deadline);
    }
    CHK_PRT_RET(!recvOk, HCCL_ERROR("RankInfoDetectClient::%s, recv rankTable error.", __func__), HCCL_E_NETWORK);

    // 以vector<char>格式保存
    rankInfoMsg.resize(revMsgLen);
    rankInfoMsg.assign(msgAddr, msgAddr + revMsgLen);

    HCCL_INFO("[RankInfoDetectClient::%s] end, revMsgLen[%llu].", __func__, revMsgLen);
    return HCCL_SUCCESS;
}

// 解析接收到的rank table信息
HcclResult RankInfoDetectClient::ParseRankTable(vector<char>& rankInfoMsg)
{
    HCCL_INFO("[RankInfoDetectClient::%s] start.", __func__);

    BinaryStream binStream(rankInfoMsg);

    // 解析localRankInfo
    rankTable_ = RankTableInfo(binStream);
    // source_不随二进制序列化，重建后回落默认RANKTABLE；本表来自RootInfo探测交换，
    // 补回标记，供建图入口按来源决定是否应用HCCL_LOGIC_SUPERPOD_ID改写
    rankTable_.SetSource(RankTableSource::ROOTINFO);
    rankTable_.Dump();

    // 解析step
    u32 receivedStep;
    binStream >> receivedStep;

    binStream >> rootRankId_;

    // 解析failedAgentIdList
    std::string failedAgentIdList;
    binStream >> failedAgentIdList;
    if (failedAgentIdList.size() > 0) {
        // 建链失败时，打印 root 节点发来的临终遗言（区间压缩编码 + 截断保护 + 失败总数）
        PrintFailedAgentIdList(failedAgentIdList);
    }
    const HcclResult checkRet = remoteNetLayerCheck_.Deserialize(binStream);
    CHK_PRT_RET(
        checkRet == HCCL_E_NOT_SUPPORT,
        HCCL_ERROR(
            "[RankInfoDetectClient::%s] Unsupported netLayer consistency response version, rank[%u], rankSize[%u], "
            "reportedRankCount[%u], supportedVersion[%u]",
            __func__, rankId_, rankSize_, rankTable_.rankCount, NetLayerCheckInfo::VERSION),
        checkRet);
    CHK_PRT_RET(
        checkRet != HCCL_SUCCESS,
        HCCL_ERROR(
            "[RankInfoDetectClient::%s] Invalid netLayer consistency response, rank[%u], rankSize[%u], "
            "reportedRankCount[%u], result[%d]",
            __func__, rankId_, rankSize_, rankTable_.rankCount, checkRet),
        checkRet);

    HCCL_INFO("[RankInfoDetectClient::%s] end.", __func__);
    return HCCL_SUCCESS;
}

HcclResult RankInfoDetectClient::RecvRankTable()
{
    // 获取rankTable
    vector<char> rankInfoMsg{};
    CHK_RET(RecvRankTableMsg(rankInfoMsg));

    // 解析rankTable
    TRY_CATCH_RETURN(CHK_RET(ParseRankTable(rankInfoMsg)););

    CHK_RET(VerifyNetLayerConsistency());

    // 校验
    CHK_RET(VerifyRankTable());
    return HCCL_SUCCESS;
}

HcclResult RankInfoDetectClient::VerifyRankTable()
{
    HCCL_INFO("[RankInfoDetectClient::%s] start.", __func__);

    // 校验rankCount符合预期
    if (rankTable_.rankCount != rankSize_) {
        RPT_INPUT_ERR(
            true, "EI0016", std::vector<std::string>({"value", "variable", "expect"}),
            std::vector<std::string>({std::to_string(rankTable_.rankCount), "rank_count", std::to_string(rankSize_)}));
        HCCL_ERROR(
            "[%s][%s] errNo[0x%016llx] rank_count[%u] does not match rankSize_[%u]", LOG_KEYWORDS_INIT_GROUP.c_str(),
            LOG_KEYWORDS_RANKTABLE_CHECK.c_str(), HCOM_ERROR_CODE(HcclResult::HCCL_E_PARA), rankTable_.rankCount,
            rankSize_);
        return HCCL_E_PARA;
    }
    CHK_PRT_RET(
        rootRankId_ != INVALID_RANK_ID && rootRankId_ >= rankSize_,
        HCCL_ERROR(
            "[RankInfoDetectClient::%s] invalid rootRankId[%u], rankSize[%u].", __func__, rootRankId_, rankSize_),
        HCCL_E_INTERNAL);

    // 校验rankTable内容
    CHK_RET(rankTable_.Check());
    // TLS开关一致性校验
    HcclResult ret = VerifyTlsConsistency();
    CHK_PRT_RET(
        ret != HCCL_SUCCESS,
        HCCL_ERROR("[RankInfoDetectClient::%s] tls consistency verify failed, ret[%d]", __func__, ret), HCCL_E_PARA);

    HcclResult hostDpuRet = VerifyHostDpuTlsConsistency();
    CHK_PRT_RET(
        hostDpuRet != HCCL_SUCCESS,
        HCCL_ERROR("[RankInfoDetectClient::%s] hostDpuTls consistency verify failed, ret[%d]", __func__, hostDpuRet),
        HCCL_E_PARA);

    HCCL_INFO("[RankInfoDetectClient::%s] end.", __func__);
    return HCCL_SUCCESS;
}

void RankInfoDetectClient::PrepareNetLayerCheck(const hccl::NewRankInfo& rankInfo)
{
    localNetLayerCheck_ = {};
    localNetLayerCheck_.version = NetLayerCheckInfo::VERSION;
    localNetLayerCheck_.explicitSelection = netLayerSelection_.GetMode() != hccl::NetLayerSelectionMode::DEFAULT;
    localAvailableLayers_ = 0;
    for (const auto& level : rankInfo.rankLevelInfos) {
        if (level.netLayer > hccl::MAX_VALUE_NETLAYER) {
            HCCL_ERROR(
                "[NetLayerConsistency] invalid netLayer[%u], rank[%u], maximum[%u]", level.netLayer, rankId_,
                hccl::MAX_VALUE_NETLAYER);
            localNetLayerCheck_.result = HCCL_E_PARA;
            return;
        }
        localAvailableLayers_ |= 1U << level.netLayer;
    }
    localNetLayerCheck_.result = netLayerSelection_.TryResolve(localAvailableLayers_, localNetLayerCheck_.layers);
}

HcclResult RankInfoDetectClient::VerifyNetLayerConsistency() const
{
    // root因逻辑超节点ID忽略选层后，本rank直接通过选层一致性校验，继续建域。
    if (localNetLayerCheck_.explicitSelection != 0 && remoteNetLayerCheck_.result == HCCL_SUCCESS
        && remoteNetLayerCheck_.explicitSelection == 0 && rankTable_.HasLogicSuperPodId()) {
        // root已打印全域告警，其他请求选层的rank在本地记录被忽略的表达式。
        if (rankId_ != rootRankId_) {
            HCCL_RUN_WARNING(
                "[NetLayerConsistency] HCCL_LOGIC_SUPERPOD_ID is configured; "
                "ignoring net layer selection[%s], rank[%u].",
                netLayerSelection_.GetNormalizedExpression().c_str(), rankId_);
        }
        return HCCL_SUCCESS;
    }
    if (remoteNetLayerCheck_.version == 0) {
        CHK_PRT_RET(
            localNetLayerCheck_.explicitSelection != 0,
            HCCL_ERROR(
                "[NetLayerConsistency] root did not return a selected-layer verification result, rank[%u], "
                "rankSize[%u], "
                "effectiveLayers[%s]",
                rankId_, rankSize_, hccl::NetLayerSelection::FormatLayers(localNetLayerCheck_.layers).c_str()),
            HCCL_E_NOT_SUPPORT);
        CHK_PRT_RET(
            localNetLayerCheck_.result != HCCL_SUCCESS,
            HCCL_ERROR(
                "[NetLayerConsistency] local verification failed without a root verification result, "
                "rank[%u], rankSize[%u], result[%u]",
                rankId_, rankSize_, localNetLayerCheck_.result),
            static_cast<HcclResult>(localNetLayerCheck_.result));
        return HCCL_SUCCESS;
    }
    // 只有本rank选层失败且root拒绝建域时，才打印具体的选层失败原因。
    if (localNetLayerCheck_.result == HCCL_E_PARA && remoteNetLayerCheck_.result == HCCL_E_PARA) {
        netLayerSelection_.LogResolveFailure(localAvailableLayers_);
    }
    CHK_PRT_RET(
        remoteNetLayerCheck_.result != HCCL_SUCCESS,
        HCCL_ERROR(
            "[NetLayerConsistency] initialization rejected, rank[%u], rankSize[%u], result[%u], "
            "rootVersion[%u], localExplicit[%u], expression[%s], localLayers[%s], rootLayers[%s]",
            rankId_, rankSize_, remoteNetLayerCheck_.result, remoteNetLayerCheck_.version,
            localNetLayerCheck_.explicitSelection, netLayerSelection_.GetNormalizedExpression().c_str(),
            hccl::NetLayerSelection::FormatLayers(localNetLayerCheck_.layers).c_str(),
            hccl::NetLayerSelection::FormatLayers(remoteNetLayerCheck_.layers).c_str()),
        static_cast<HcclResult>(remoteNetLayerCheck_.result));
    CHK_PRT_RET(
        (localNetLayerCheck_.explicitSelection != 0 && remoteNetLayerCheck_.explicitSelection == 0)
            || (remoteNetLayerCheck_.explicitSelection != 0
                && localNetLayerCheck_.layers != remoteNetLayerCheck_.layers),
        HCCL_ERROR(
            "[NetLayerConsistency] result mismatch, rank[%u], rankSize[%u], localLayers[%s], rootLayers[%s], "
            "localExplicit[%u], rootExplicit[%u]",
            rankId_, rankSize_, hccl::NetLayerSelection::FormatLayers(localNetLayerCheck_.layers).c_str(),
            hccl::NetLayerSelection::FormatLayers(remoteNetLayerCheck_.layers).c_str(),
            localNetLayerCheck_.explicitSelection, remoteNetLayerCheck_.explicitSelection),
        HCCL_E_PARA);
    return HCCL_SUCCESS;
}

HcclResult RankInfoDetectClient::GetLocalTlsStatus(TlsStatus& tlsStatus) const
{
    struct RaInfo raInfo {};
    raInfo.mode = NetworkMode::NETWORK_OFFLINE;
    raInfo.phyId = devPhyId_;
    return HrtRaGetTlsStatus(&raInfo, tlsStatus);
}

HcclResult RankInfoDetectClient::GetLocalHostDpuTlsStatus(TlsStatus& tlsStatus) const
{
    struct RaInfo raInfo {};
    raInfo.mode = NetworkMode::NETWORK_PEER_ONLINE;
    raInfo.phyId = devPhyId_;
    return HrtRaGetTlsStatus(&raInfo, tlsStatus);
}

void RankInfoDetectClient::GenerateTlsStatusStr(std::string& tlsStatusStr, const std::vector<u32>& tlsStatusRanks) const
{
    tlsStatusStr.clear();
    for (const auto& rank : tlsStatusRanks) {
        tlsStatusStr += std::to_string(rank) + ",";
    }
    if (!tlsStatusStr.empty() && tlsStatusStr.back() == ',') {
        tlsStatusStr.pop_back();
    }
}

void RankInfoDetectClient::ReportTlsConfigurationError(
    const std::string& tlsType, const std::string& tlsInconsistentTlsType, const std::string& tlsEnableRankStr,
    const std::string& tlsDisableRankStr, const std::string& tlsUnknownRankStr) const
{
    std::string expectMessage = "\"All ranks are consistent. Current status: rankList for enabled tls: "
                                + tlsEnableRankStr + "; rankList for disabled tls: " + tlsDisableRankStr;
    if (!tlsUnknownRankStr.empty()) {
        expectMessage += "; rankList for query failure tls: " + tlsUnknownRankStr;
    }
    expectMessage += "\"";
    std::string errormessage = "Value \"" + tlsInconsistentTlsType + "\" for config \"" + tlsType
                               + "\" is invalid. Expected: " + expectMessage;

    RPT_INPUT_ERR(
        true, "EI0016", std::vector<std::string>({"value", "variable", "expect"}),
        std::vector<std::string>({tlsInconsistentTlsType, "\"" + tlsType + "\"", expectMessage}));

    HCCL_ERROR(
        "[%s][%s] errNo[0x%016llx] %s", LOG_KEYWORDS_INIT_GROUP.c_str(), LOG_KEYWORDS_RANKTABLE_CHECK.c_str(),
        HCOM_ERROR_CODE(HcclResult::HCCL_E_PARA), errormessage.c_str());
}

HcclResult RankInfoDetectClient::VerifyTlsConsistency() const
{
    auto getTlsStatus = [](const hccl::NewRankInfo& rankInfo) {
        return rankInfo.tlsStatus;
    };
    return VerifyTlsConsistencyByTlsType("tls", getTlsStatus);
}

HcclResult RankInfoDetectClient::VerifyHostDpuTlsConsistency() const
{
    auto getTlsStatus = [](const hccl::NewRankInfo& rankInfo) {
        return rankInfo.hostDpuTlsStatus;
    };
    return VerifyTlsConsistencyByTlsType("hostDpuTls", getTlsStatus);
}

HcclResult RankInfoDetectClient::VerifyTlsConsistencyByTlsType(
    const std::string& tlsType, const std::function<TlsStatus(const hccl::NewRankInfo&)>& getTlsStatus) const
{
    bool isSupportCheckTlsStatus = true; // 用于标识是否存在不支持查询Tls开关状态的情况
    bool isTlsConsistent = true;         // 用于标识TLS开关状态是否一致
    std::vector<u32> tlsEnableRank;
    std::vector<u32> tlsDisableRank;
    std::vector<u32> tlsUnknownRank;

    for (const auto& rankInfo : rankTable_.ranks) {
        const TlsStatus tlsStatus = getTlsStatus(rankInfo);
        if (tlsStatus == TlsStatus::ENABLE) {
            tlsEnableRank.push_back(rankInfo.rankId);
        } else if (tlsStatus == TlsStatus::DISABLE) {
            tlsDisableRank.push_back(rankInfo.rankId);
        } else {
            isSupportCheckTlsStatus = false;
            tlsUnknownRank.push_back(rankInfo.rankId);
        }
    }

    // 将卡的信息汇总成string
    std::string tlsEnableRankStr;
    std::string tlsDisableRankStr;
    std::string tlsUnknownRankStr;
    GenerateTlsStatusStr(tlsEnableRankStr, tlsEnableRank);
    GenerateTlsStatusStr(tlsDisableRankStr, tlsDisableRank);
    if (!isSupportCheckTlsStatus) {
        GenerateTlsStatusStr(tlsUnknownRankStr, tlsUnknownRank);
    }

    std::string tlsInconsistentTlsType;
    if (!tlsEnableRank.empty() && !tlsDisableRank.empty()) {
        isTlsConsistent = false;
        tlsInconsistentTlsType = (tlsDisableRank.size() <= tlsEnableRank.size()) ? "Disable" : "Enable";
    }

    // 四种不同情况
    if (isTlsConsistent && isSupportCheckTlsStatus) {
        // 1.通信域所有卡都支持查询TLS开关状态，并且TLS开关状态都是一致的。
        HCCL_INFO("[Verify][%sConsistency] All ranks %sStatus are consistent", tlsType.c_str(), tlsType.c_str());
    } else if (!isTlsConsistent && isSupportCheckTlsStatus) {
        // 2.通信域所有卡都支持查询TLS开关状态，但是TLS开关状态存在不一致，报错。
        ReportTlsConfigurationError(
            tlsType, tlsInconsistentTlsType, tlsEnableRankStr, tlsDisableRankStr, tlsUnknownRankStr);
        return HCCL_E_PARA;
    } else if (isTlsConsistent && !isSupportCheckTlsStatus) {
        // 3.通信域内的部分卡不支持查询TLS开关状态，目前能查询到的卡的TLS开关状态是一致的，打印warning提醒
        HCCL_WARNING(
            "[Verify][%sConsistency] Some ranks do not support to check %sStatus, "
            "not support rankId: [%s]",
            tlsType.c_str(), tlsType.c_str(), tlsUnknownRankStr.c_str());
    } else {
        // 4.通信域内的部分卡不支持查询TLS开关状态，但是目前能查询到的卡的TLS开关状态已经不一致，报错
        ReportTlsConfigurationError(
            tlsType, tlsInconsistentTlsType, tlsEnableRankStr, tlsDisableRankStr, tlsUnknownRankStr);
        return HCCL_E_PARA;
    }

    return HCCL_SUCCESS;
}

HcclResult RankInfoDetectClient::HostListenPortDetect(hccl::NewRankInfo& rankInfo)
{
    std::string topoPath;
    TRY_CATCH_RETURN(topoPath = QueryRootInfoTopoFilePath(););
    if (hccl::PhyTopoBuilder::GetInstance().Build(topoPath) != HCCL_SUCCESS) {
        HCCL_ERROR("[%s] PhyTopoBuilder Build failed", __func__);
        return HCCL_E_INTERNAL;
    }
    s32 devLogicId = 0;
    CHK_RET(HrtGetDevice(devLogicId));
    u32 devPhyId = rankInfo.deviceId;
    for (auto& rankLevelInfo : rankInfo.rankLevelInfos) {
        shared_ptr<hccl::Graph<hccl::PhyTopo::Node, hccl::PhyTopo::Link>> graph
            = hccl::PhyTopo::GetInstance()->GetTopoGraph(rankLevelInfo.netLayer);
        if (graph == nullptr) {
            HCCL_DEBUG("[RankInfoDetectClient::%s]Can't find the layout %u Graph!", __func__, rankLevelInfo.netLayer);
            continue;
        }
        std::vector<std::shared_ptr<hccl::PhyTopo::Link>> links = graph->GetEdges(rankInfo.localId);
        for (auto& link : links) {
            if (link->GetSourceIFace()->GetPos() != AddrPosition::HOST) {
                continue;
            }
            const std::set<LinkProtocol>& protocols = link->GetLinkProtocols();
            for (auto& protocol : protocols) {
                LinkProtoType protoType = LinkProtocol2LinkProtoType(protocol);
                if (protoType != LinkProtoType::RDMA || rankLevelInfo.rankAddrs.empty()) {
                    continue;
                }
                HCCL_DEBUG("[SocketManager::%s] find the host rdma link %s", __func__, link->Describe().c_str());
                const IpAddress& hostIp = rankLevelInfo.rankAddrs[0].addr;
                const bool isHostSocketPortRangeConfigured
                    = !EnvConfig::GetInstance().GetHostNicConfig().GetHostSocketPortRange().empty();
                if (isHostSocketPortRangeConfigured) {
                    // Primary/backup candidate selection is completed by SelectRootInfoHostAddr.
                    // This check only validates the selected address for host socket listening.
                    // It does not switch candidates: linkdown skips listening; other errors terminate initialization.
                    const s32 probeRet = ProbeHostRoceAddr(hostIp);
                    if (probeRet == HCCP_ELINKDOWN) {
                        HCCL_RUN_WARNING(
                            "[RankInfoDetectClient::%s] host dpu address[%s] is linkdown, skip host socket listen and "
                            "continue communication domain initialization.",
                            __func__, hostIp.Describe().c_str());
                        return HCCL_SUCCESS;
                    }
                    CHK_PRT_RET(
                        probeRet != 0,
                        HCCL_ERROR(
                            "[RankInfoDetectClient::%s] probe host dpu address[%s] failed, ret[%d].", __func__,
                            hostIp.Describe().c_str(), probeRet),
                        HCCL_E_NETWORK);
                }
                uint32_t hostPort = 0;
                TRY_CATCH_RETURN(SetupHostListenPort(devLogicId, devPhyId, hostIp, hostPort););
                rankInfo.hostPort = hostPort;
                return HCCL_SUCCESS;
            }
        }
    }
    return HCCL_SUCCESS;
}

void RankInfoDetectClient::SetupHostListenPort(
    u32 devLogicId, u32 devPhyId, const IpAddress& hostIp, uint32_t& hostPort)
{
    std::lock_guard<std::mutex> lock(hostSocketLock_);
    u32 listenPort = HCCL_INVALID_PORT;
    auto portRange = EnvConfig::GetInstance().GetHostNicConfig().GetHostSocketPortRange();
    u32 basePort = EnvConfig::GetInstance().GetHostNicConfig().GetIfBasePort();
    if (portRange.empty() && basePort != HCCL_INVALID_PORT) {
        listenPort = basePort + devPhyId;
        HCCL_INFO("[RankInfoDetectClient::%s] BasePort is configured, listenPort[%u].", __func__, listenPort);
        hostPort = listenPort;
        return;
    }

    if (portRange.empty()) {
        HCCL_INFO(
            "[RankInfoDetectClient::%s] No port configuration, using default port range[%u, %u]", __func__,
            HOST_DATA_BASE_PORT, HOST_DATA_BASE_PORT + HOST_DATA_PORT_COUNT);
        SocketPortRange defaultRange = {HOST_DATA_BASE_PORT, HOST_DATA_BASE_PORT + HOST_DATA_PORT_COUNT};
        portRange.push_back(defaultRange);
    } else {
        // 数据面使用前半端口范围
        std::vector<SocketPortRange> frontHalf;
        std::vector<SocketPortRange> backHalf;
        SplitPortRange(portRange, frontHalf, backHalf);
        portRange = frontHalf;
    }

    HccpPeerManager::GetInstance().Init(devLogicId); // 进行dpu端口抢占，需要peer模式，与探测时分开计数。
    SocketHandle hostSocketHandle = HostSocketHandleManager::GetInstance().Create(devPhyId, hostIp);
    hostSocket_ = std::make_shared<Socket>(
        hostSocketHandle, hostIp, HCCL_INVALID_PORT, hostIp, "hostport_preempt", SocketRole::SERVER,
        NicType::HOST_NIC_TYPE);
    PreemptPortManager::GetInstance(devLogicId).ListenPreempt(hostSocket_, portRange, listenPort);
    HCCL_INFO("[RankInfoDetectClient::%s] preempt hostPort[%u] success.", __func__, listenPort);

    // 登记到进程级 ServerSocketMgr，供算子下发阶段复用，避免跨阶段端口竞争
    DevNetPortType portType(ConnectProtoType::RDMA);
    PortData portData(static_cast<RankId>(devPhyId), portType, 0, hostIp);
    std::shared_ptr<Socket> registeredSocket = hostSocket_;
    uint32_t registeredPort = 0;
    hostSocketRegistered_ = hcomm::GetServerSocketMgr().RegisterHostListen(portData, registeredSocket, registeredPort);
    hostSocket_ = registeredSocket;
    // 上报端口取实际登记监听的端口
    hostPort = registeredPort;
}

void RankInfoDetectClient::SocketTearDown(u32 devPhyId)
{
    std::lock_guard<std::mutex> lock(hostSocketLock_);
    if (hostSocket_ == nullptr) {
        HCCL_INFO("[RankInfoDetectClient::%s] hostSocket is null, skip.", __func__);
        return;
    }
    const IpAddress& hostIp = hostSocket_->GetLocalIp();
    s32 devLogicId = devLogicId_;
    if (devLogicId < 0 && HrtGetDevice(devLogicId) != HCCL_SUCCESS) {
        HCCL_WARNING("[RankInfoDetectClient::SocketTearDown] HrtGetDevice failed");
    }
    if (hostSocketRegistered_) {
        // 已登记到 ServerSocketMgr：所有权已转移，由算子下发阶段 StopListen refcount 归 0 时清理，
        // 此处只释放本地引用
        HCCL_INFO(
            "[RankInfoDetectClient::%s] hostSocket already registered to ServerSocketMgr, "
            "skip Release/Destroy, only release local ref.",
            __func__);
    } else {
        // 未转移所有权的 hostSocket_ 均持有 HostSocketHandleManager 引用；抢占端口需先 Release
        if (EnvConfig::GetInstance().GetHostNicConfig().GetHostSocketPortRange().size() > 0
            || EnvConfig::GetInstance().GetHostNicConfig().GetIfBasePort() == HCCL_INVALID_PORT) {
            EXCEPTION_CATCH(
                PreemptPortManager::GetInstance(devLogicId).Release(hostSocket_),
                HCCL_ERROR("[RankInfoDetectClient::%s] PreemptPort Release exception", __func__));
        }
        EXCEPTION_CATCH(
            HostSocketHandleManager::GetInstance().Destroy(devPhyId, hostIp),
            HCCL_ERROR("[RankInfoDetectClient::%s] HostSocketHandle Destroy exception", __func__));
    }
    hostSocket_ = nullptr;
}

HcclResult RankInfoDetectClient::TearDown()
{
    bool expected = false;
    if (!shutdownDone_.compare_exchange_strong(expected, true)) {
        HCCL_INFO("[RankInfoDetectClient::%s] already torn down, skip.", __func__);
        return HCCL_SUCCESS;
    }
    HCCL_INFO("[RankInfoDetectClient::%s] start.", __func__);
    SocketTearDown(devPhyId_);

    if (clientSocket_ != nullptr) {
        IpAddress localIp = clientSocket_->GetLocalIp();
        EXCEPTION_CATCH(
            clientSocket_->Close(), HCCL_ERROR("[RankInfoDetectClient::%s] clientSocket Close exception", __func__));
        if (HostSocketHandleManager::GetInstance().Get(devPhyId_, localIp) != nullptr) {
            EXCEPTION_CATCH(
                HostSocketHandleManager::GetInstance().Destroy(devPhyId_, localIp),
                HCCL_ERROR("[RankInfoDetectClient::%s] HostSocketHandle Destroy exception", __func__));
        }
        clientSocket_.reset();
    }

    // 同步释放 RA 引用：detach 线程无法保证在进程退出前完成，也会与 manager 静态析构产生竞态。
    s32 logicDevId = devLogicId_;
    // 如果 logicDevId > 0，则不会调用 HrtGetDevice
    if (logicDevId < 0 && HrtGetDevice(logicDevId) != HCCL_SUCCESS) {
        HCCL_WARNING("[%s] HrtGetDevice failed", __func__);
    }
    EXCEPTION_CATCH(
        HccpPeerManager::GetInstance().DeInit(logicDevId),
        HCCL_ERROR("[RankInfoDetectClient::TearDown] DeInit exception"));

    HCCL_INFO("[RankInfoDetectClient::%s] end.", __func__);
    return HCCL_SUCCESS;
}

// 析构零副作用：TearDown() 由 RankInfoDetect::Shutdown() 在运行期显式调用（RA、runtime 一定存活）。
// 不在析构链中调 TearDown，避免 exit() 静态析构阶段 RA/runtime 已 finalize 导致 core。
RankInfoDetectClient::~RankInfoDetectClient() {}

} // namespace Hccl
