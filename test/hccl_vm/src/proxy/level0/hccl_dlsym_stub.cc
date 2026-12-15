/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// libhccl 经 HcclDlopen("libhcomm.so") + HcclDlsym(handle, ...) 取 hcomm 符号。
// 本文件以强别名拦截 HcclDlopen/HcclDlclose/HcclDlsym。__HcclDlsymSub 的契约:
//   ① 全局链(RTLD_DEFAULT)命中(桩链/壳/其它)即优先返回该地址, 并在能解析到
//      真实现时登记 "桩符号 -> 真实实现" 映射(real_impl_registry)——登记是
//      回环断路器: 命中 level0 转发器时其查表直取本体即终结, 防止死锁;
//   ② 全局链未命中: 返回句柄真实现(如 hcomm 内部符号), 不做任何处理。
// 该拦截仅依赖 dlfcn, 不含 hcomm 头文件, 必须在所有构建模式(含 level1 裁剪)下编译,
// 否则 level1 假 HcclComm 句柄会被直通进真实 libhcomm 解引用导致段错误。
// 置于 level0: LD_PRELOAD("level0:level1:level2") 的最前层级, 保证全局符号
// 解析最优先命中本拦截。
//
// 注: 本文件曾经拦截裸 dlopen("libascend_hal.so") 返回主程序句柄, 以堵句柄内 dlsym
// 旁路 LD_PRELOAD 的问题。现改为方案①——提供同名假库 lib/x86_64/stub/libascend_hal.so
// 并 prepend 到 LD_LIBRARY_PATH, 使编译时 DT_NEEDED 与运行时 dlopen 都按搜索序命中假库,
// 系统 dlopen 符号不再被劫持。__HcclDlopenSub 等仍仅拦截 hcomm 自有的 HcclDl* 系列符号。

// 日志染色: 模块 tag (须在 include sim_log.h 之前)
#define HCCL_VM_MODULE "DLSYM_STUB"

#include <dlfcn.h>
#include <string>
#include <cstring>

#include "real_impl_registry.h"
#include "sim_log.h"

#ifdef __cplusplus
extern "C" {
#endif // __cplusplus

#if !defined(strong_alias)
#define strong_alias(name, aliasname) _strong_alias(name, aliasname)
#define _strong_alias(name, aliasname) extern __typeof(name) aliasname __attribute__((alias(#name)));
#endif

/*
 * 拦截 HcclDlopen: 直通系统 dlopen, 仅补日志。
 *
 * @param libName 输入：待加载库名(当前仅拦截 libhcomm.so 场景)。
 * @param mode 输入：dlopen 加载模式标志。
 * @return void* 成功返回库句柄；失败打印错误日志并返回 nullptr。
 */
void* __HcclDlopenSub(const char* libName, int mode)
{
    const char* showLib = (libName != nullptr) ? libName : "(nullptr)";

    void* handle = dlopen(libName, mode);
    if (handle == nullptr) {
        HCCL_VM_ERROR("dlopen {} failed: {}", libName, dlerror());
        return nullptr;
    }
    HCCL_VM_INFO("dlopen libName={} handle={}", showLib, handle);
    return handle;
}

/*
 * 拦截 HcclDlsym: 白名单(劫持库桩)命中返回桩地址保留 VM 覆盖语义, 名单外一律返回句柄真实现。
 *
 * 流程:
 *   ① 全局链(RTLD_DEFAULT)命中且归属劫持库(libhccl_proxy_level{0,1,2}.so)——
 *      白名单内, VM 语义替换 hcomm: 返回桩地址; 同时登记 "桩符号 -> 真实实现"
 *      映射(回环断路器), level0 转发器经 FindRealImpl 命中真实现即终结;
 *   ② 全局链命中其它归属(libhccl 的 PR4135 转发壳/libhcomm 本体/主程序)或
 *      未命中——白名单外, 一律返回句柄真实现: 回壳自身会造成"壳缓存自身 ->
 *      尾调自身"的死循环, 必须避开; 真实现缺失时返回 nullptr 让壳按失败值兜底;
 *   ③ 全局链未命中且句柄有真实现: 返回真实现, 不做任何处理。
 *
 * @param handle 输入：调用方显式持有的 libhcomm.so 句柄。
 * @param funcName 输入：待解析符号名。
 * @return void* 可调用地址；白名单内为桩地址，名单外为 hcomm 本体，均无则 nullptr。
 */
void* __HcclDlsymSub(void* handle, const char* funcName)
{
    if (handle == nullptr || funcName == nullptr) {
        HCCL_VM_ERROR("invalid args: handle={:p}, funcName={:p}", handle, funcName);
        return nullptr;
    }
    HCCL_VM_DEBUG("handle={:p}, funcName={}", handle, funcName);

    dlerror();
    void* real = dlsym(handle, funcName);
    // dlerror() 返回的字符串在下一次 dlerror() 调用后失效, 取回后立即拷贝
    std::string handleErr;
    if (real == nullptr) {
        const char* err = dlerror();
        if (err != nullptr) {
            handleErr = err;
        }
    }
    void* chainAddr = dlsym(RTLD_DEFAULT, funcName);
    std::string rtldErr;
    if (chainAddr == nullptr) {
        const char* err = dlerror();
        if (err != nullptr) {
            rtldErr = err;
        }
    }

    if (chainAddr != nullptr) {
        // ① 白名单内(归属劫持库): VM 覆盖语义优先, 返回桩地址并登记回环断路器
        if (sim::IsProxyStubAddr(chainAddr)) {
            if (real != nullptr) {
                sim::RecordRealImpl(funcName, real);
            }
            return chainAddr;
        }
        // ② 白名单外(壳/本体/主程序): 一律返回句柄真实现, 壳绝不可回给自身
        if (real != nullptr) {
            HCCL_VM_INFO("non-stub symbol {} resolved outside proxy libs, redirect to hcomm impl", funcName);
            return real;
        }
        HCCL_VM_WARN(
            "symbol {} hit global chain outside proxy libs but no hcomm impl: handle({})", funcName, handleErr);
        return nullptr;
    }

    // ③ 全局链未命中: 返回句柄真实现, 不做任何处理
    if (real != nullptr) {
        return real;
    }

    // dlerror() 是单次消费语义: 同一日志语句里二次调用必返回 NULL, 直传 logger 的
    // 字符串实参会触发 "string pointer is null" 且该 WARN 整行被 logger 丢弃;
    // 逐次取回拷贝并判空兜底, 保证未命中符号名与失败原因必然可见
    HCCL_VM_WARN(
        "not find {}: handle({}), rtld default({})", funcName, handleErr.empty() ? "no error" : handleErr,
        rtldErr.empty() ? "no error" : rtldErr);
    return nullptr;
}

/*
 * HcclDlclose 强制不关闭(no-op): 真实 hccl/hcomm 的库卸载都经自有 HcclDlclose
 * (与 HcclDlopen 配对), 拦截后 libhcomm.so 等真实库进程期内存驻留。
 * 目的: ① "桩符号 -> 真实实现" 映射表(real_impl_registry)中的函数地址永不悬垂,
 * 无需登记时再 dlopen 钉库; ② 避免卸载后其他旁路(裸 dlopen 句柄、壳内缓存的
 * HcommFunctionCache 地址)继续调用已 unmap 代码段导致段错误。
 * 模拟器场景进程生命周期即会话生命周期, 泄漏引用计数无实际影响。
 */
int __HcclDlcloseSub(void* handle)
{
    if (handle == nullptr) {
        return 0;
    }
    HCCL_VM_INFO("dlclose suppressed, keep lib resident: handle={:p}", handle);
    return 0;
}

strong_alias(__HcclDlopenSub, HcclDlopen);
strong_alias(__HcclDlcloseSub, HcclDlclose);
strong_alias(__HcclDlsymSub, HcclDlsym);

#ifdef __cplusplus
}
#endif // __cplusplus
