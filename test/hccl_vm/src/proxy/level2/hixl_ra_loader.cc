/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under
 * the terms and conditions of CANN Open Software License Agreement Version 2.0
 * (the "License"). Please refer to the License for details. You may not use
 * this file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON
 * AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS
 * FOR A PARTICULAR PURPOSE. See LICENSE in the root of the software repository
 * for the full text of the License.
 */

#include <cstdlib>
#include <cstring>
#include <dlfcn.h>

namespace {
bool IsHixlLibrary(const char* path)
{
    if (path == nullptr) {
        return false;
    }
    const char* filename = std::strrchr(path, '/');
    filename = filename == nullptr ? path : filename + 1;
    constexpr const char* name = "libcann_hixl.so";
    const size_t len = std::strlen(name);
    return std::strncmp(filename, name, len) == 0 && (filename[len] == '\0' || filename[len] == '.');
}
} // namespace

extern "C" void* dlopen(const char* filename, int flags)
{
    using DlopenFn = void* (*)(const char*, int);
    auto* realDlopen = reinterpret_cast<DlopenFn>(dlsym(RTLD_NEXT, "dlopen"));
    if (realDlopen == nullptr) {
        return nullptr;
    }
    if (filename != nullptr && std::strcmp(filename, "libra.so") == 0) {
        Dl_info caller{};
        const char* proxy = std::getenv("HCCL_VM_HIXL_RA_PROXY");
        if (proxy != nullptr && proxy[0] != '\0' && dladdr(__builtin_return_address(0), &caller) != 0
            && IsHixlLibrary(caller.dli_fname)) {
            return realDlopen(proxy, flags);
        }
    }
    return realDlopen(filename, flags);
}
