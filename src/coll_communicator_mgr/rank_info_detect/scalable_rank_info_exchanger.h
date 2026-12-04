/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef HCCL_SCALABLE_RANK_INFO_EXCHANGER_H
#define HCCL_SCALABLE_RANK_INFO_EXCHANGER_H

#include <atomic>
#include <chrono>
#include <memory>
#include <string>
#include <vector>

#include "ip_address.h"
#include "rank_table_info.h"
#include "scalable_server_info.h"
#include "socket.h"
#include "types.h"

namespace Hccl {

// mesh 对端交换结果分类
enum class MeshPeerState : u8 {
    PENDING = 0,     // 尚未尝试（预算耗尽提前退出）：状态未知
    UNREACHABLE,     // 建链被明确拒绝（TCP_CONNECT，对端 root 进程不在）
    CONNECT_TIMEOUT, // 建链等待超时/未知失败
    EXCHANGE_FAILED, // 已建链但交换未收齐：对端组状态未知，只告警
};

// 职责：scalable 多 root 场景下 root 间交换
class ScalableRankInfoExchanger {
public:
    ScalableRankInfoExchanger(s32 devLogicId, u32 devPhyId);
    ~ScalableRankInfoExchanger();

    HcclResult SetupListen(const IpAddress& localIp, u32& meshPort, u32 serverPort);

    void SetInfo(const ScalableServerInfo& info);

    HcclResult AddWhiteList(const ScalableServerInfo& info);

    HcclResult MeshExchangeRankInfo(
        const RankTableInfo& localRankTable, const std::string& localFailedList, u32 totalRankNum,
        std::chrono::steady_clock::time_point acceptStartTime);

    HcclResult MergePartials(RankTableInfo& rankTable, std::string& failedList);

    void Release();

private:
    HcclResult DeleteWhiteList(const ScalableServerInfo& info) const;
    HcclResult RunPeerExchange(u32 timeoutSec);
    HcclResult BuildGlobalFailedList(std::string& globalFailedList) const;
    HcclResult BuildMergedRankTable(RankTableInfo& merged) const;
    HcclResult ConnectToLargerRoots(u32 timeoutSec);
    HcclResult AcceptSmallerRoots(u32 timeoutSec);
    HcclResult AcceptSmallerRootsCore(u32 timeoutSec);
    HcclResult ExchangePartial(Socket& socket, u32 peer, bool sendFirst);
    HcclResult SendPartial(Socket& socket) const;
    HcclResult RecvPartial(Socket& socket, u32 peer);
    void FillAbsentRootRankIds(const std::vector<u32>& absentRoots, std::string& globalFailedList) const;
    std::shared_ptr<Socket> MakeSocket(u32 peer);

    s32 devLogicId_{0};
    u32 devPhyId_{0};
    std::shared_ptr<Socket> meshListenSocket_{nullptr};
    IpAddress localIp_{};
    ScalableServerInfo info_{};
    std::vector<std::vector<char>> partials_{};
    std::vector<std::string> peerFailedLists_{};
    std::vector<MeshPeerState> peerMeshStates_{};
    std::string localFailedList_{}; // 本组失败列表
    u32 totalRankNum_{0};
    std::atomic<u32> meshRecvCount_{0};
};

} // namespace Hccl

#endif // HCCL_SCALABLE_RANK_INFO_EXCHANGER_H
