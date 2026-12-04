/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef HCCL_RANK_INFO_DETECT_SCALABLE_H
#define HCCL_RANK_INFO_DETECT_SCALABLE_H

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "ip_address.h"
#include "rank_info_detect.h"
#include "rank_table_info.h"
#include "root_handle_v2.h"
#include "root_info_detect_bridge.h"
#include "scalable_server_info.h"
#include "scalable_rank_info_exchanger.h"
#include "socket.h"
#include "types.h"
#include "universal_concurrent_map.h"

namespace Hccl {

// scalable 多 root 探测本体。仅 root rank 在 HcclGetRootInfoScalableV2 阶段创建
class RankInfoDetectScalable : public std::enable_shared_from_this<RankInfoDetectScalable> {
public:
    explicit RankInfoDetectScalable(s32 devLogicId, s32 userDevId, u32 devPhyId);
    ~RankInfoDetectScalable() = default;

    // Get 阶段：组内 server 监听 + mesh 监听，拉起 server 线程
    HcclResult SetupScalableRoot(HcclScalableRootHandleV2& outHandle);

    // Init 阶段（root rank）：按 accept 侧链路 tag 下发 mesh 白名单
    HcclResult AddMeshSocketWhiteList(const ScalableServerInfo& info);

    // Init 阶段（root rank）：设置全量 root 信息并唤醒 server 线程
    HcclResult SetScalableServerInfo(const ScalableServerInfo& info);

    // server 线程内阻塞等待设置 ScalableServerInfo
    HcclResult WaitScalableInfoReady();

private:
    void ScalableServerWorker(ErrContextPub errorContext);
    HcclResult SetupServerListen(IpAddress& hostIp, u32& hostPort);
    HcclResult BuildRootHandle(const IpAddress& hostIp, u32 hostPort);
    HcclResult AddServerSocketWhiteList();

    // 线程出口清理资源
    void ReleaseServerResources();
    void ReleaseMeshResources();
    void EraseFromRegistry();
    // SetupScalableRoot 失败路径回滚
    void CleanupOnSetupFailure();
    // server 线程失败/捕获异常统一收尾
    void CleanupWorkerOnFailure(u32 serverPort);
    void ReleaseListenResources();

    HcclResult SetDetectServerFinalStatus(u32 serverPort, bool failed) const;

    s32 devLogicId_{0};
    s32 userDevId_{0};
    u32 devPhyId_{0};
    bool deviceSet_{false};
    std::shared_ptr<Socket> serverListenSocket_{nullptr}; // 组内 server 监听
    vector<RaSocketWhitelist> serverWlistInfo_{};         // server 白名单
    HcclRootHandleV2 rootHandle_{};
    std::unique_ptr<ScalableRankInfoExchanger> scalableExchanger_; // root 间 mesh 监听/白名单/交换/合并
    ScalableServerInfo scalableInfo_{};
    std::mutex scalableInfoMutex_{}; // 保护scalableInfo_设置
    std::condition_variable scalableInfoReadyCv_{};
    std::atomic<bool> scalableInfoReady_{false};
};

// 进程级注册表：Get 阶段按 identifier 存 root 探测对象，Init 阶段按 identifier 查找对象后注入
UniversalConcurrentMap<std::string, std::shared_ptr<RankInfoDetectScalable>>& GetScalableDetectRegistry();

// 注册表外层串行锁：注册表 Find/插入/删除及 Find 返回值（shared_ptr）的取出须全程持同一把锁。
std::mutex& GetScalableDetectRegistryMutex();

} // namespace Hccl

#endif // HCCL_RANK_INFO_DETECT_SCALABLE_H
