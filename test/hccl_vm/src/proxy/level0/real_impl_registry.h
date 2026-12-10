/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the license.
 */

#ifndef _SIM_REAL_IMPL_REGISTRY_H_
#define _SIM_REAL_IMPL_REGISTRY_H_

#include <mutex>
#include <string>
#include <unordered_map>

namespace sim {

/*
 * 北向接口 "桩符号 -> 真实实现地址" 运行时映射表。
 *
 * hccl PR4135 (配套 hcomm PR6761) 起, libhccl.so 以同名强符号导出 HcclGetRootInfo 等
 * 北向接口, 本体只是经 HcclDlsym(libhcomm 句柄, name) 取真实现的转发壳。模拟器桩若按
 * 名字转发到壳, 壳再经被劫持的 HcclDlsym 解析, 存在 "桩 -> 壳 -> HcclDlsym -> 桩" 的
 * 回环风险。
 *
 * 本表在 __HcclDlsymSub 代壳解析成功时记录 (name, 真实实现地址)——handle 为调用方
 * 显式持有的真实 libhcomm.so, dlsym 沿其依赖闭包查找, 不经过 LD_PRELOAD 符号插入,
 * 结果必为本体; level0 桩自身转发时优先查表直取本体, 不再绕经同名壳。映射由运行时
 * 解析自然生成, 与上游接口清单解耦, 无需按符号白名单静态维护。
 *
 * 生命周期: 本体地址的存活由 __HcclDlcloseSub 强制不卸载(no-op)保证——真实库
 * 的卸载都经自有 HcclDlclose, 拦截后 libhcomm.so 进程期内存驻留, 表内地址不悬垂。
 *
 * 必须 header-only(inline + 函数内 static): 本头被 hccl_dlsym_stub.cc 与
 * hccl_comm_stub.cc 共同包含且编译进同一个 libhccl_proxy_level0.so, 内联保证两处
 * 使用同一份表; 若拆成独立 .cpp 需同步改测试目标源文件列表, 得不偿失。
 */

/* 表本体与锁: Record/Find/Pin 共用同一把锁与同一份表。 */
inline std::unordered_map<std::string, void*>& RealImplRegistry()
{
    static std::unordered_map<std::string, void*> registry;
    return registry;
}

inline std::mutex& RealImplRegistryMutex()
{
    static std::mutex registryMutex;
    return registryMutex;
}

/* 登记一条 "符号 -> 真实实现本体" 映射; 重复登记以首次为准。 */
inline void RecordRealImpl(const char* funcName, void* addr)
{
    if (funcName == nullptr || addr == nullptr) {
        return;
    }
    std::lock_guard<std::mutex> lock(RealImplRegistryMutex());
    RealImplRegistry().emplace(funcName, addr);
}

/* 查询符号对应的真实实现本体地址; 未登记返回 nullptr。 */
inline void* FindRealImpl(const char* funcName)
{
    if (funcName == nullptr) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(RealImplRegistryMutex());
    auto iter = RealImplRegistry().find(funcName);
    return iter != RealImplRegistry().end() ? iter->second : nullptr;
}

} // namespace sim

#endif // _SIM_REAL_IMPL_REGISTRY_H_
