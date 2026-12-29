/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "sim_kernel_lib_mgr.h"
#include <dlfcn.h>
#include <cstring>
#include "sim_log.h"
#include "sim_common_defs.h"
#include "sim_common_api.h"

namespace sim {

bool IsDeviceHcommProvider(const char* libraryPath)
{
    if (libraryPath == nullptr) {
        return false;
    }
    const char* separator = std::strrchr(libraryPath, '/');
    const char* fileName = separator == nullptr ? libraryPath : separator + 1;
    return std::strcmp(fileName, "libccl_kernel.so") == 0 || std::strcmp(fileName, "libbase_comm_aicpu.so") == 0;
}

KernelLibManager::KernelLibManager() { LoadBaseLibs(); }

KernelLibManager& KernelLibManager::GetInstance()
{
    static KernelLibManager instance;
    return instance;
}

void* KernelLibManager::LoadKernelSo(const std::string& libName)
{
    auto it = m_soHandles.find(libName);
    if (it != m_soHandles.end()) {
        return it->second;
    }

    void* handle = dlopen(libName.c_str(), RTLD_NOW | RTLD_GLOBAL);
    if (!handle) {
        HCCL_VM_ERROR("dlopen({}) failed:{}", libName, dlerror());
        return nullptr;
    }

    if (libName.find("libcann_hixl_kernel.so") != std::string::npos) {
        for (const char* symbol : {"HcommBatchTransferOnThread", "HcommReadOnThread", "HcommChannelFenceOnThread"}) {
            void* address = dlsym(handle, symbol);
            Dl_info provider{};
            if (address == nullptr || dladdr(address, &provider) == 0 || !IsDeviceHcommProvider(provider.dli_fname)) {
                HCCL_VM_ERROR(
                    "HiXL requires real Device HCOMM symbol: {}, library={}", symbol,
                    provider.dli_fname == nullptr ? "<unresolved>" : provider.dli_fname);
                dlclose(handle);
                return nullptr;
            }
            HCCL_VM_INFO("HiXL real Device HCOMM: symbol={} library={}", symbol, provider.dli_fname);
        }
    }

    m_soHandles[libName] = handle;
    HCCL_VM_INFO("so loaded: {}", libName);
    return handle;
}

KernelFn KernelLibManager::GetOrLoadFunc(const std::string& libName, const std::string& symbolName)
{
    std::lock_guard<std::mutex> lock(m_mutex);
    void* handle = LoadKernelSo(libName);
    if (!handle) {
        return nullptr;
    }

    std::string key = libName + "::" + symbolName;
    auto it = m_symbolCache.find(key);
    if (it != m_symbolCache.end()) {
        return it->second;
    }

    void* fn = dlsym(handle, symbolName.c_str());
    if (!fn) {
        HCCL_VM_ERROR("dlsym({}) in {} failed: {}", symbolName, libName, dlerror());
        return nullptr;
    }

    KernelFn func = reinterpret_cast<KernelFn>(fn);
    m_symbolCache[key] = func;
    HCCL_VM_DEBUG("dlsym({}) in {}", symbolName, libName);
    return func;
}

void KernelLibManager::Cleanup()
{
    HCCL_VM_INFO("cleanup: {} SOs, {} symbols", m_soHandles.size(), m_symbolCache.size());

    m_symbolCache.clear();

    // kernel 库内含 detach 的后台线程，dlclose 卸载后线程会踩空导致 SIGSEGV；
    // Cleanup 仅在设备进程退出路径调用，随后 _exit(0) 统一回收，跳过 dlclose 安全。
    for (auto& [name, handle] : m_soHandles) {
        if (handle != nullptr) {
            HCCL_VM_INFO("skip dlclose on exit, keep [{}] mapped", name);
        }
    }
    m_soHandles.clear();
}

void KernelLibManager::LoadBaseLibs()
{
    if (m_baseLoaded) {
        return;
    }

    std::string libName = "libslog.so";
    std::string archStr = GetArchStr();
    std::string libPath = InstallPath::ResolveToInstallRoot("lib/" + archStr + "/" + libName);

    void* handle = LoadKernelSo(libPath);
    if (handle == nullptr) {
        HCCL_VM_ERROR("Load base library {} failed, path:{}", libName, libPath);
        return;
    }

    HCCL_VM_INFO("Base library {} loaded successfully", libName);
    m_baseLoaded = true;
    return;
}

KernelLibManager::~KernelLibManager() { Cleanup(); }

} // namespace sim
