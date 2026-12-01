/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// 本文件提供 HCCP host socket mode 注册表的跨编译单元接口。
//
// 背景: PEER_ONLINE 直通语义要求"数据面/控制面族按 socketHandle 查 mode 分派",
// 注册表(RaSocketInit 时登记)此前为 hccp_ra_socket_stub.cc 私有的 static,
// 仅其内部可见; 而 RaSocketWhiteListAdd/Del 等符号的空桩定义在 hccp_stub.cc,
// 无法判别 handle 归属, 只能整体空桩——导致 PEER_ONLINE 场景白名单从未进真
// libra、server 端 RsFindWhiteList 全量拒绝(hostport 建链超时根因).
//
// 实现取舍: 采用 header-only inline 而非"头文件声明 + 单一 .cc 定义"——
// 后者要求每个链接 hccp_stub.cc 的测试 target 额外登记实现文件(实际已漏过
// test/proxy/mariadb 与 test/proxy/backend_tests/sqlite 两批 target);
// inline 函数的 static 局部变量由标准保证全程序唯一实例, 注册/查询天然共享
// 同一份表, 且各编译单元零额外链接成本. 跨 so 边界时各方持有进程内同一份
// 状态的前提不变(注册与查询均发生在加载本头的同一镜像内).

#ifndef HCCP_SOCKET_MODE_H
#define HCCP_SOCKET_MODE_H

#include <mutex>
#include <unordered_map>

namespace HcclSim {
namespace HccpSocketMode {

    // socketHandle→mode 登记表。使用不析构的堆对象，而非直接持有函数局部 static
    // map：hcomm 可能在进程退出阶段的静态析构中才执行 ListenStop/Deinit；若 map
    // 先析构，后续 QuerySocketMode 会把所有已登记句柄误报为 unregistered。
    // 指针本身 trivially destructible，map 刻意不 delete，由进程退出统一回收。
    inline std::unordered_map<void*, int>& SocketModeMap()
    {
        static auto* const map = new std::unordered_map<void*, int>;
        return *map;
    }

    inline std::mutex& SocketModeMutex()
    {
        // 与 map 同为 process-lifetime，保证晚期清理查询时 mutex 也已存活。
        static auto* const mutex = new std::mutex;
        return *mutex;
    }

} // namespace HccpSocketMode
} // namespace HcclSim

// 注册 socketHandle→mode (Init 族调用)
inline void RegisterSocketMode(void* socketHandle, int mode)
{
    std::lock_guard<std::mutex> lock(HcclSim::HccpSocketMode::SocketModeMutex());
    HcclSim::HccpSocketMode::SocketModeMap()[socketHandle] = mode;
}

// 查询 socketHandle→mode, 未登记返回 -1 (调用方报错拒绝/维持桩语义)
inline int QuerySocketMode(void* socketHandle)
{
    std::lock_guard<std::mutex> lock(HcclSim::HccpSocketMode::SocketModeMutex());
    auto it = HcclSim::HccpSocketMode::SocketModeMap().find(socketHandle);
    return (it != HcclSim::HccpSocketMode::SocketModeMap().end()) ? it->second : -1;
}

// 擦除 socketHandle 登记 (Deinit 族调用)
inline void UnregisterSocketMode(void* socketHandle)
{
    std::lock_guard<std::mutex> lock(HcclSim::HccpSocketMode::SocketModeMutex());
    HcclSim::HccpSocketMode::SocketModeMap().erase(socketHandle);
}

#endif // HCCP_SOCKET_MODE_H
