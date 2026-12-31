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
#define HCCL_VM_MODULE "KERNEL_STUB"

#include <errno.h>
#include <signal.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <dlfcn.h>
#include <elf.h>
#include <filesystem>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <new>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <unistd.h>
#include <sys/uio.h>
#include <functional>
#include <vector>
#include <thread>
#include <mutex>

#include "acl/acl_base.h"
#include "acl/acl_rt.h"
#include "runtime/base.h"
#include "aiv_host_args_abi.h"
#include "aiv_kernel/aiv_mode_stub/aiv_mode_stub_base.h"
#include "hccl/hccl_types.h"
#include "runtime_model_stub.h"
#include "compute_copy.h"
#include "sim_common_defs.h"
#include "sim_log.h"
#include "store_sim_comm_pool_policy.h"
#include "stat/res_stat.h"
#include "store_sim_device_memory_manager.h"
#include "store_sim_memory_manager.h"
#include "store_sim_run_mode.h"
#include "store_sim_store_pub.h"
#include "operation_data/operation_data_ops.h"
#include "runtime_state/db_sim_runner_ops.h"
#include "runtime_state/db_sim_runner_common.h"
#include "sim_common_api.h"
#include "hccl_proxy_common.h"
#include "sim_sub_process_manager.h"
#include "sim_dpu_kernel_lib_mgr.h"
#include "sim_capacity_limits.h"
#include "device_spec/device_spec_types.h"
#include "resource_limit_manager.h"

namespace fs = std::filesystem;

// 首参类型随 CANN 版本变化(9.3 起由 aclrtFuncHandle 改为 const void*)，按头文件声明自身推导以兼容新旧
namespace {
template <typename F>
struct AclFuncHandleArg;
template <typename R, typename A0, typename... Rest>
struct AclFuncHandleArg<R (*)(A0, Rest...)> {
    using Type = A0;
};
using AclrtGetFunctionAddrArg = AclFuncHandleArg<decltype(&aclrtGetFunctionAddr)>::Type;
using AclrtGetFunctionNameArg = AclFuncHandleArg<decltype(&aclrtGetFunctionName)>::Type;
} // namespace

// ===== DPU kernel launch support (hostdpu mode) =====
const std::string DPU_KERNEL_SO = "libccl_dpu.so";
struct ArgsBuffer {
    void* data;
    uint64_t size;
};

thread_local pid_t g_devicePid = 0;

static bool CheckDeviceProcStatus()
{
    if (g_devicePid == 0) {
        return false;
    }
    int status = 0;
    pid_t result = waitpid(g_devicePid, &status, WNOHANG);
    if (result == 0) {
        return true;
    }
    if (result == g_devicePid) {
        if (WIFSIGNALED(status)) {
            HCCL_VM_ERROR("device process[{}] killed by signal {}", g_devicePid, WTERMSIG(status));
        } else {
            HCCL_VM_ERROR("device process[{}] exited with status {}", g_devicePid, WEXITSTATUS(status));
        }
    } else {
        HCCL_VM_ERROR("waitpid failed for pid {}, errno: {} ({})", g_devicePid, errno, strerror(errno));
    }
    FlushLog();
    exit(EXIT_FAILURE);
    g_devicePid = 0;
    return false;
}

namespace sim {
// 与 Runtime 的 ArgsHandleAllocator 一致。普通初始化在同一线程内复用一份参数区。
constexpr size_t MAX_ARGS_BUFF_SIZE = 64 * 1024U;
constexpr size_t MAX_PARAM_COUNT = 128;

// 普通 Init 和 InitByUserMem 都只借用参数区。描述符内嵌，paramHandle 在追加时保持有效。
struct FuncArgs {
    struct Param {
        size_t offset;
        size_t size; // 普通参数非空，0 表示占位指针槽。
    };

    uint8_t* buffer;
    size_t capacity;
    size_t used;
    uint32_t count;
    bool hasPlaceholder;
    bool hasPlaceholderData;
    bool finalized;
    std::array<Param, MAX_PARAM_COUNT> params;

    void Init(void* data, size_t size)
    {
        buffer = static_cast<uint8_t*>(data);
        capacity = size;
        used = 0;
        count = 0;
        hasPlaceholder = false;
        hasPlaceholderData = false;
        finalized = false;
    }

    // AICPU 参数紧密排列。占位指针与普通参数一起排布，实际数据追加在参数表之后。
    aclError Append(const void* data, size_t size, aclrtParamHandle* handle)
    {
        if (finalized || hasPlaceholderData) {
            return ACL_ERROR_RT_FEATURE_NOT_SUPPORT;
        }
        const size_t bytes = data ? size : sizeof(uint64_t);
        if (count == params.size() || bytes > capacity - used) {
            return ACL_ERROR_INVALID_PARAM;
        }
        auto& param = params[count++];
        param = {used, size};
        if (data) {
            std::memcpy(buffer + used, data, bytes);
        } else {
            hasPlaceholder = true;
            std::memset(buffer + used, 0, bytes);
        }
        used += bytes;
        *handle = &param;
        return ACL_SUCCESS;
    }

    // 参数句柄必须指向当前参数表中完整的一个描述符。
    const Param* Find(aclrtParamHandle handle) const
    {
        const auto offset = reinterpret_cast<uintptr_t>(handle) - reinterpret_cast<uintptr_t>(params.data());
        if (offset % sizeof(Param) || offset >= count * sizeof(Param)) {
            return nullptr;
        }
        return &params[offset / sizeof(Param)];
    }

    // 管道只传普通参数和尾部数据。保留原始布局，便于更新后再次下发。
    std::vector<uint8_t> PackForAicpu() const
    {
        std::vector<uint8_t> packed;
        packed.reserve(used);
        size_t begin = 0;
        for (size_t i = 0; i < count; ++i) {
            if (params[i].size == 0) {
                packed.insert(packed.end(), buffer + begin, buffer + params[i].offset);
                begin = params[i].offset + sizeof(uint64_t);
            }
        }
        packed.insert(packed.end(), buffer + begin, buffer + used);
        return packed;
    }
};

// ACL 返回的函数句柄就是这个对象的地址。加载时确定名称、入口和计算属性，
// 下发直接读取这些字段。CPU 注册的逻辑函数名与实际入口名可以不同。
struct FuncHandle {
    std::string funcName;
    std::string kernelName;
    std::string soName;
    std::optional<uint64_t> entry; // 0 是有效入口。仅按名称注册的函数没有 entry。
    ComputeCopyType copy;
};

// 每次 Load 创建一个独立的 Program，直到 UnLoad 才释放。deque 只在尾部追加，
// 已返回的地址保持稳定。两个索引只借用地址，同一个函数无论用哪种方式查找都返回同一句柄。
struct Program {
    std::deque<FuncHandle> functions;
    std::map<std::string, FuncHandle*> byName;
    std::map<uint64_t, FuncHandle*> byEntry;
    std::string fallbackName;
    // 已识别的计算程序和明确禁用 entry 的程序只接受登记过的编号。
    bool strictEntries = false;

    // 同名的多个入口分别保存，按名称取首次注册的函数。重复 entry 同样保留首次映射。
    FuncHandle* Register(const std::string& name, std::optional<uint64_t> entry = std::nullopt)
    {
        auto& fn = functions.emplace_back();
        fn.funcName = fn.kernelName = name;
        fn.entry = entry;
        byName.emplace(name, &fn);
        if (entry) {
            byEntry.emplace(*entry, &fn);
        }
        return &fn;
    }

    // 部分 HCCL AIV 内核由上层直接给出符号名，ELF 没有对应的入口信息，首次查询时补注册。
    FuncHandle* GetByName(const char* name)
    {
        auto it = byName.find(name);
        return it == byName.end() ? Register(name) : it->second;
    }

    aclError GetByEntry(uint64_t entry, aclrtFuncHandle* result)
    {
        auto it = byEntry.find(entry);
        if (it != byEntry.end()) {
            *result = it->second;
            return ACL_SUCCESS;
        }
        if (strictEntries) {
            return ACL_ERROR_INVALID_PARAM;
        }
        if (fallbackName.empty()) {
            return ACL_ERROR_RT_FEATURE_NOT_SUPPORT;
        }
        // 首个符号或文件名只能辅助分类，无法证明多个 entry 对应同一函数。
        // 每个未知入口单独缓存，不写入名称索引，也不继承任何搬运属性。
        auto& fn = functions.emplace_back();
        fn.funcName = fn.kernelName = fallbackName;
        fn.entry = entry;
        byEntry.emplace(entry, &fn);
        *result = &fn;
        return ACL_SUCCESS;
    }
};

// CreateBinary 只保存输入字节。DestroyBinary 不影响从该描述符加载的 Program。
struct DevBinary {
    std::vector<uint8_t> data;
};
} // namespace sim

namespace {
// g_binaries 管理 Create/Destroy 的描述符，g_programs 管理三种 Load/UnLoad 的程序。
// 这把锁防止查询或补注册时另一个线程卸载程序。解析 ELF 时还未发布程序，下发时只读
// 已注册的函数属性，都无需持锁。调用方应在最后一次使用函数句柄之后再 UnLoad。
std::mutex binaryMutex;
std::map<aclrtBinary, std::shared_ptr<sim::DevBinary>> g_binaries;
std::map<aclrtBinHandle, std::unique_ptr<sim::Program>> g_programs;

// ELF 节和 TLV 字段可能未对齐，调用处先检查整个字段的范围。
template <class T>
T ReadElf(const uint8_t* data, size_t offset)
{
    T value;
    std::memcpy(&value, data + offset, sizeof(value));
    return value;
}

// 普通内存加载的 Fill 等内核可能没有入口元数据。仅用第一个已定义函数作分类名称，
// 不把 st_value 当成 tiling key，也不凭这个名字选择搬运算法。
std::string FirstKernelSymbol(const uint8_t* bytes, size_t size, const Elf64_Shdr& symbols, const Elf64_Shdr& strings)
{
    if (symbols.sh_entsize != sizeof(Elf64_Sym) || strings.sh_type != SHT_STRTAB || strings.sh_offset > size
        || strings.sh_size > size - strings.sh_offset) {
        return {};
    }
    for (size_t i = 0; i < symbols.sh_size / sizeof(Elf64_Sym); ++i) {
        const auto sym = ReadElf<Elf64_Sym>(bytes, symbols.sh_offset + i * sizeof(Elf64_Sym));
        if (ELF64_ST_TYPE(sym.st_info) != STT_FUNC || sym.st_shndx == SHN_UNDEF || sym.st_name >= strings.sh_size) {
            continue;
        }
        const auto* name = reinterpret_cast<const char*>(bytes + strings.sh_offset + sym.st_name);
        const auto available = strings.sh_size - sym.st_name;
        const auto length = strnlen(name, available);
        if (length && length < available) {
            return {name, length};
        }
    }
    return {};
}

struct KernelMetadata {
    std::optional<uint64_t> entry;
    bool disabled = false;
    sim::TensorDescriptors tensors;
};

// TLV 4 可能在入口之后，扫描整个节并校验边界，保留首次出现的描述和入口。
bool ParseKernelMetadata(std::string_view name, const uint8_t* data, size_t size, KernelMetadata& meta)
{
    bool hasEntry = false;
    while (size >= 4) {
        const auto type = ReadElf<uint16_t>(data, 0);
        const auto length = ReadElf<uint16_t>(data, 2);
        if (length > size - 4) {
            return false;
        }
        if (type == 4 && !meta.tensors.data) {
            meta.tensors = {data + 4, length};
        } else if (type == 14 && !hasEntry) {
            // 载荷含 1 字节标志、3 字节保留位和 8 字节入口号。
            if (length != 12 || (data[4] != 0 && data[4] != 0x80)) {
                return false;
            }
            hasEntry = true;
            meta.disabled = data[4] == 0x80;
            if (!meta.disabled) {
                meta.entry = ReadElf<uint64_t>(data, 8);
            }
        }
        data += 4 + length;
        size -= 4 + length;
    }
    const auto split = name.rfind('_');
    if (!hasEntry && split != std::string_view::npos) {
        uint64_t key;
        const auto* end = name.data() + name.size();
        const auto parsed = std::from_chars(name.data() + split + 1, end, key);
        if (parsed.ec == std::errc{} && parsed.ptr == end) {
            meta.entry = key;
        }
    }
    return size == 0;
}

// 仅解析小端 ELF64。sh_name 相对节名表，sh_offset 相对文件起点。
// 每个 .ascend.meta.<函数名> 独立注册，允许同一 ELF 混合普通内核和不同的搬运内核。
// 所有名称、入口和搬运信息在 Load 返回前复制完成，不依赖调用方保留 ELF。
void RegisterKernelsFromElf(sim::Program& program, const void* data, size_t size)
{
    if (!data || size < sizeof(Elf64_Ehdr)) {
        return;
    }
    const auto* bytes = static_cast<const uint8_t*>(data);
    auto h = ReadElf<Elf64_Ehdr>(bytes, 0);
    if (std::memcmp(h.e_ident, ELFMAG, SELFMAG) || h.e_ident[EI_CLASS] != ELFCLASS64
        || h.e_ident[EI_DATA] != ELFDATA2LSB || h.e_shentsize != sizeof(Elf64_Shdr) || h.e_shstrndx >= h.e_shnum
        || h.e_shoff > size || h.e_shnum > (size - h.e_shoff) / sizeof(Elf64_Shdr)) {
        return;
    }
    auto section = [&](size_t i) {
        return ReadElf<Elf64_Shdr>(bytes, h.e_shoff + i * sizeof(Elf64_Shdr));
    };
    auto table = section(h.e_shstrndx);
    if (table.sh_type != SHT_STRTAB || table.sh_offset > size || table.sh_size > size - table.sh_offset) {
        return;
    }
    const auto* enabled = std::getenv("HCCL_VM_ENABLE_PYTORCH");
    // 三种运行模式都需要函数名和入口。仅 PyTorch 精度模拟额外识别计算属性。
    const bool simulateCompute
        = enabled && !std::strcmp(enabled, "1") && !sim::IsCheckOnlyMode() && !sim::IsEstimateMode();
    constexpr std::string_view prefix = ".ascend.meta.";
    for (size_t i = 0; i < h.e_shnum; ++i) {
        auto s = section(i);
        if (s.sh_offset > size || s.sh_size > size - s.sh_offset) {
            continue;
        }
        if (program.fallbackName.empty() && s.sh_type == SHT_SYMTAB && s.sh_link < h.e_shnum) {
            program.fallbackName = FirstKernelSymbol(bytes, size, s, section(s.sh_link));
        }
        if ((s.sh_type != SHT_NOTE && s.sh_type != SHT_PROGBITS) || s.sh_name >= table.sh_size) {
            continue;
        }
        auto name = reinterpret_cast<const char*>(bytes + table.sh_offset + s.sh_name);
        const auto len = strnlen(name, table.sh_size - s.sh_name);
        if (len == table.sh_size - s.sh_name) {
            continue;
        }
        std::string_view kernel(name, len);
        if (kernel.size() <= prefix.size() || kernel.substr(0, prefix.size()) != prefix) {
            continue;
        }
        kernel.remove_prefix(prefix.size());
        KernelMetadata meta;
        if (!ParseKernelMetadata(kernel, bytes + s.sh_offset, s.sh_size, meta)) {
            continue;
        }
        auto* fn = program.Register(std::string(kernel), meta.entry);
        if (simulateCompute && meta.entry) {
            fn->copy = sim::IdentifyComputeCopy(kernel, *meta.entry, meta.tensors);
        }
        // 不用未知入口猜测参数布局，也不能通过符号回退恢复被禁用的入口。
        if (meta.disabled || fn->copy.kernel != sim::ComputeCopyKernel::Unknown) {
            program.strictEntries = true;
        }
    }
}

aclError PublishProgram(std::unique_ptr<sim::Program> program, aclrtBinHandle* handle)
{
    std::lock_guard lock(binaryMutex);
    *handle = program.get();
    g_programs.emplace(*handle, std::move(program));
    return ACL_SUCCESS;
}
} // namespace

extern "C" {
aclrtBinary aclrtCreateBinary(const void* data, size_t dataLen)
{
    if (!data || !dataLen) {
        return nullptr;
    }
    auto binary = std::make_shared<sim::DevBinary>();
    const auto* bytes = static_cast<const uint8_t*>(data);
    binary->data.assign(bytes, bytes + dataLen);
    aclrtBinary handle = binary.get();
    std::lock_guard lock(binaryMutex);
    g_binaries.emplace(handle, std::move(binary));
    return handle;
}

aclError aclrtDestroyBinary(aclrtBinary binary)
{
    std::lock_guard lock(binaryMutex);
    return g_binaries.erase(binary) ? ACL_SUCCESS : ACL_ERROR_RT_FEATURE_NOT_SUPPORT;
}

aclError aclrtBinaryLoad(const aclrtBinary binary, aclrtBinHandle* binHandle)
{
    // 临时持有描述符，锁外解析期间即使另一个线程 DestroyBinary，字节仍然有效。
    std::shared_ptr<sim::DevBinary> descriptor;
    {
        std::lock_guard lock(binaryMutex);
        auto it = g_binaries.find(binary);
        if (it == g_binaries.end()) {
            return ACL_ERROR_INVALID_PARAM;
        }
        descriptor = it->second;
    }
    return aclrtBinaryLoadFromData(descriptor->data.data(), descriptor->data.size(), nullptr, binHandle);
}

aclError aclrtBinaryUnLoad(aclrtBinHandle binHandle)
{
    std::lock_guard lock(binaryMutex);
    g_programs.erase(binHandle);
    return ACL_SUCCESS;
}

void TryLaunchAicpuDevProcForRank(int32_t rankId, uint32_t deviceKey);

aclError aclrtBinaryLoadFromFile(const char* binPath, aclrtBinaryLoadOptions* options, aclrtBinHandle* binHandle)
{
    if (!binPath || !binHandle) {
        return ACL_ERROR_INVALID_PARAM;
    }
    // device 进程启动检查，CCU\AIV 退化场景在此处拉起
    if (options != nullptr && options->options != nullptr) {
        for (size_t i = 0; i < options->numOpt; ++i) {
            if (options->options[i].type == ACL_RT_BINARY_LOAD_OPT_CPU_KERNEL_MODE) {
                if (sim::runtime::GetCurrDeviceKey() != 0) {
                    HCCL_VM_INFO(
                        "CPU kernel mode binary load, binPath:{}, ensure device process before kernel args alloc.",
                        binPath);
                    TryLaunchAicpuDevProcForRank(
                        (int32_t)sim::runtime::GetCurrDeviceId(), (uint32_t)sim::runtime::GetCurrDeviceKey());
                }
                break;
            }
        }
    }

    // 同一路径的两次 Load 也可独立卸载。JSON 只在加载时用于取得 CPU 函数对应的 so。
    auto program = std::make_unique<sim::Program>();
    program->fallbackName = fs::path(binPath).stem().string();
    std::map<std::string, std::string> kernelSos;
    sim::ParseKernelJson(binPath, kernelSos);
    for (const auto& [name, so] : kernelSos) {
        program->Register(name)->soName = so;
    }
    return PublishProgram(std::move(program), binHandle);
}

aclError aclrtBinaryLoadFromData(
    const void* data, size_t length, const aclrtBinaryLoadOptions* options, aclrtBinHandle* binHandle)
{
    (void)options;
    if (!binHandle || !data || !length) {
        return ACL_ERROR_INVALID_PARAM;
    }
    auto program = std::make_unique<sim::Program>();
    RegisterKernelsFromElf(*program, data, length);
    return PublishProgram(std::move(program), binHandle);
}

rtError_t rtRegisterFuncSymbol(void* binHandle, const void* symbol, const char* kernelName, void* reserve)
{
    (void)binHandle;
    (void)symbol;
    (void)kernelName;
    (void)reserve;
    HCCL_VM_DEBUG("is empty.");
    return 0;
}

// 两种查询都只访问当前 Program。entry 有值时按编号查找，否则按名称查找。
// 加载时已将同一函数放入两个索引，这里无需识别算子或在两个 ACL 接口间相互调用。
static aclError
GetProgramFunction(aclrtBinHandle handle, const char* name, std::optional<uint64_t> entry, aclrtFuncHandle* result)
{
    if (!result) {
        return ACL_ERROR_INVALID_PARAM;
    }
    *result = nullptr;
    std::lock_guard lock(binaryMutex);
    auto it = g_programs.find(handle);
    if (it == g_programs.end() || (!entry && !name)) {
        return ACL_ERROR_INVALID_PARAM;
    }
    if (entry) {
        return it->second->GetByEntry(*entry, result);
    }
    *result = it->second->GetByName(name);
    return ACL_SUCCESS;
}

aclError aclrtBinaryGetFunction(const aclrtBinHandle binHandle, const char* kernelName, aclrtFuncHandle* funcHandle)
{
    return GetProgramFunction(binHandle, kernelName, std::nullopt, funcHandle);
}

aclError aclrtBinaryGetFunctionByEntry(aclrtBinHandle binHandle, uint64_t funcEntry, aclrtFuncHandle* funcHandle)
{
    return GetProgramFunction(binHandle, nullptr, funcEntry, funcHandle);
}

aclError aclrtGetFunctionAddr(AclrtGetFunctionAddrArg funcHandle, void** aicAddr, void** aivAddr)
{
    (void)funcHandle;
    (void)aicAddr;
    (void)aivAddr;
    HCCL_VM_DEBUG("is empty.");
    return ACL_SUCCESS;
}

aclError aclrtGetFunctionName(AclrtGetFunctionNameArg funcHandle, uint32_t maxLen, char* name)
{
    if (!funcHandle || !maxLen || !name) {
        return ACL_ERROR_INVALID_PARAM;
    }
    const auto* funcHandlePtr = static_cast<const sim::FuncHandle*>(funcHandle);

    size_t copyLen = std::min(static_cast<size_t>(maxLen - 1), funcHandlePtr->funcName.length());
    memcpy(name, funcHandlePtr->funcName.data(), copyLen);
    name[copyLen] = '\0';
    HCCL_VM_INFO(" funcName{}", funcHandlePtr->funcName.data());
    return ACL_SUCCESS;
}

aclError aclrtRegisterCpuFunc(
    const aclrtBinHandle handle, const char* funcName, const char* kernelName, aclrtFuncHandle* funcHandle)
{
    if (!funcName || !kernelName || !funcHandle) {
        return ACL_ERROR_INVALID_PARAM;
    }
    std::lock_guard lock(binaryMutex);
    auto it = g_programs.find(handle);
    if (it == g_programs.end()) {
        return ACL_ERROR_INVALID_PARAM;
    }
    if (it->second->byName.count(funcName)) {
        return ACL_ERROR_RT_FEATURE_NOT_SUPPORT;
    }
    auto* func = it->second->Register(funcName);
    func->kernelName = kernelName;
    *funcHandle = func;
    return ACL_SUCCESS;
}

aclError aclrtKernelArgsInit(aclrtFuncHandle funcHandle, aclrtArgsHandle* argsHandle)
{
    if (!funcHandle || !argsHandle) {
        return ACL_ERROR_INVALID_PARAM;
    }
    // 同线程下一次 Init 会重用句柄和参数区。立即下发时管道已复制数据，
    // 图捕获时 DeferOrLaunchAicpu 单独保存有效字节，重放不依赖本线程的内存。
    static thread_local sim::FuncArgs args;
    static thread_local auto buffer = std::make_unique<uint8_t[]>(sim::MAX_ARGS_BUFF_SIZE);
    args.Init(buffer.get(), sim::MAX_ARGS_BUFF_SIZE);
    *argsHandle = &args;
    return ACL_SUCCESS;
}

aclError aclrtKernelArgsInitByUserMem(
    aclrtFuncHandle funcHandle, aclrtArgsHandle argsHandle, void* userHostMem, size_t actualArgsSize)
{
    if (!funcHandle || !argsHandle || !userHostMem || !actualArgsSize
        || reinterpret_cast<uintptr_t>(argsHandle) % alignof(sim::FuncArgs) != 0) {
        return ACL_ERROR_INVALID_PARAM;
    }
    // 两块内存都归调用方。argsHandle 可以是未初始化的原始内存，定位 new 只在原址构造，
    // 不读取旧内容、不分配内存，也不影响普通 Init 使用的线程内缓冲区。
    auto* args = ::new (argsHandle) sim::FuncArgs;
    args->Init(userHostMem, actualArgsSize);
    return ACL_SUCCESS;
}

aclError aclrtKernelArgsGetMemSize(aclrtFuncHandle funcHandle, size_t userArgsSize, size_t* actualArgsSize)
{
    if (!funcHandle || !actualArgsSize) {
        return ACL_ERROR_INVALID_PARAM;
    }
    // 当前 WithConfig 路径下发 AICPU 参数，按字节紧密排列。
    *actualArgsSize = userArgsSize;
    return ACL_SUCCESS;
}

aclError aclrtKernelArgsGetHandleMemSize(aclrtFuncHandle funcHandle, size_t* memSize)
{
    if (!funcHandle || !memSize) {
        return ACL_ERROR_INVALID_PARAM;
    }
    // 只包含句柄和参数描述符，实际参数内容由独立的 userHostMem 保存。
    *memSize = sizeof(sim::FuncArgs);
    return ACL_SUCCESS;
}

aclError aclrtKernelArgsAppend(aclrtArgsHandle argsHandle, void* param, size_t paramSize, aclrtParamHandle* paramHandle)
{
    if (!argsHandle || !param || !paramSize || !paramHandle) {
        return ACL_ERROR_INVALID_PARAM;
    }
    return static_cast<sim::FuncArgs*>(argsHandle)->Append(param, paramSize, paramHandle);
}

aclError aclrtKernelArgsAppendPlaceHolder(aclrtArgsHandle argsHandle, aclrtParamHandle* paramHandle)
{
    if (!argsHandle || !paramHandle) {
        return ACL_ERROR_INVALID_PARAM;
    }
    return static_cast<sim::FuncArgs*>(argsHandle)->Append(nullptr, 0, paramHandle);
}

aclError aclrtKernelArgsGetPlaceHolderBuffer(
    aclrtArgsHandle argsHandle, aclrtParamHandle paramHandle, size_t dataSize, void** bufferAddr)
{
    if (!argsHandle || !dataSize || !bufferAddr) {
        return ACL_ERROR_INVALID_PARAM;
    }
    auto* args = static_cast<sim::FuncArgs*>(argsHandle);
    const auto* param = args->Find(paramHandle);
    if (!param || param->size != 0 || dataSize > args->capacity - args->used) {
        return ACL_ERROR_INVALID_PARAM;
    }
    if (args->finalized) {
        return ACL_ERROR_RT_FEATURE_NOT_SUPPORT;
    }
    // 返回的地址指向参数区尾部。开始填充数据后，不能再向前面的参数表追加条目。
    args->hasPlaceholderData = true;
    *bufferAddr = args->buffer + args->used;
    args->used += dataSize;
    return ACL_SUCCESS;
}

aclError
aclrtKernelArgsParaUpdate(aclrtArgsHandle argsHandle, aclrtParamHandle paramHandle, void* param, size_t paramSize)
{
    if (!argsHandle || !param || !paramSize) {
        return ACL_ERROR_INVALID_PARAM;
    }
    auto* args = static_cast<sim::FuncArgs*>(argsHandle);
    const auto* detail = args->Find(paramHandle);
    if (!detail || detail->size != paramSize) {
        return ACL_ERROR_INVALID_PARAM;
    }
    std::memcpy(args->buffer + detail->offset, param, paramSize);
    return ACL_SUCCESS;
}

aclError aclrtKernelArgsFinalize(aclrtArgsHandle argsHandle)
{
    if (!argsHandle) {
        return ACL_ERROR_INVALID_PARAM;
    }
    // Finalize 结束参数排布。之后仍可按原大小更新普通参数并再次下发。
    static_cast<sim::FuncArgs*>(argsHandle)->finalized = true;
    return ACL_SUCCESS;
}

aclError aclrtLaunchKernel(
    aclrtFuncHandle funcHandle, uint32_t blockDim, const void* argsData, size_t argsSize, aclrtStream stream)
{
    (void)funcHandle;
    (void)blockDim;
    (void)argsData;
    (void)argsSize;
    (void)stream;
    HCCL_VM_DEBUG("is empty.");

    return ACL_SUCCESS;
}

// GE 的设备参数区由模型刷新。仅为识别出的搬运核登记回放动作，不保留函数句柄。
aclError aclrtLaunchKernelV2(
    aclrtFuncHandle funcHandle, uint32_t numBlocks, const void* argsData, size_t argsSize, aclrtLaunchKernelCfg* cfg,
    aclrtStream stream)
{
    (void)cfg;
    const auto* func = static_cast<const sim::FuncHandle*>(funcHandle);
    if (func && func->copy.UsesDeviceArgs()) {
        const auto copy = func->copy;
        const auto id = reinterpret_cast<uint64_t>(stream);
        const auto key = *func->entry;
        const auto launch = [=] {
            return sim::ComputeCopyDeviceLaunch(copy, key, stream, argsData, argsSize);
        };
        if (!graph::ShouldDeferTaskToModel(id)) {
            return launch();
        }
        return graph::AddTaskToModel(
                   id,
                   [launch] {
                       return launch() == ACL_SUCCESS;
                   },
                   sim::operation::OpBinding::None, /*readsDeviceSlots=*/true) ?
                   ACL_SUCCESS :
                   ACL_ERROR_RT_FEATURE_NOT_SUPPORT;
    }
    HCCL_VM_INFO(
        "device args kernel={} stream={} blocks={} bytes={}, skipped", func ? func->kernelName : "<unknown>",
        reinterpret_cast<uint64_t>(stream), numBlocks, argsSize);
    return aclrtLaunchKernel(funcHandle, numBlocks, argsData, argsSize, stream);
}

void TryLaunchAicpuDevProcForRank(int32_t rankId, uint32_t deviceKey)
{
    auto& procMgr = sim::GetAicpuProcMgr(deviceKey);
    if (procMgr.IsAlive()) {
        return;
    }

    auto config = sim::CreateAicpuDeviceConfig(rankId, deviceKey);
    if (procMgr.CreateProcess(config) != 0) {
        HCCL_VM_ERROR("failed to create device process.");
        exit(EXIT_FAILURE);
    }

    g_devicePid = procMgr.GetPid();
    HCCL_VM_INFO("device process for rankId[{}] launched, pid={}", rankId, g_devicePid);
}

// 返回 0 成功；非 0 失败（kernel symbol 解析失败 / pipe 请求失败或 device 子进程
// 异常退出 / device 侧执行返回错误状态）。调用方必须检查返回值并向 host 业务层
// 传播，禁止失败后仍返回 ACL_SUCCESS。
static int LaunchAICPUKernelWithRawArgs(
    const std::string& kernelName, const std::string& soName, const void* argsData, size_t argsSize)
{
    uint32_t deviceId = (uint32_t)sim::runtime::GetCurrDeviceId();
    uint32_t devKey = (uint32_t)sim::runtime::GetCurrDeviceKey();
    HCCL_VM_DEBUG("deviceId:{}, devKey:{}, kernelName:{}.", deviceId, devKey, kernelName);

    TryLaunchAicpuDevProcForRank(deviceId, devKey);

    // 零拷贝发送：ExecKernelPayload 头与 args 分段，一次 writev 直写管道，不再拼连续 msgBuf
    ExecKernelPayload payload{};
    strncpy(payload.kernelName, kernelName.c_str(), sizeof(payload.kernelName) - 1);
    strncpy(payload.soName, soName.c_str(), sizeof(payload.soName) - 1);

    struct iovec segs[2];
    uint32_t segCnt = 1;
    segs[0].iov_base = &payload;
    segs[0].iov_len = sizeof(payload);
    if (argsSize > 0 && argsData != nullptr) {
        segs[1].iov_base = const_cast<void*>(argsData);
        segs[1].iov_len = argsSize;
        segCnt = 2;
    }
    // 只有当前仍处于 HCCL 算子调用期间，才把当前 opDetail 绑定到 device。
    payload.opDetailId = sim::runtime::g_cur_comm_key == 0 ? 0 : sim::operation::CurrOpDetailId();
    const char* phase = std::getenv("HCCL_VM_HIXL_OPERATION");
    if (payload.opDetailId == 0 && HcclSim::IsHixlCtpEnabled() && phase != nullptr) {
        if (std::strcmp(phase, "write") != 0 && std::strcmp(phase, "read") != 0) {
            HCCL_VM_ERROR("invalid HiXL capture phase: {}", phase);
            return -1;
        }
        uint32_t rankId = 0U;
        uint64_t serverId = 0U;
        if (!sim::runtime::GetRankIdByMPI(rankId, serverId)) {
            HCCL_VM_ERROR("cannot resolve HiXL capture rank");
            return -1;
        }
        payload.validationRankId = rankId;
        payload.validationDeviceId = devKey;
        payload.validationPhase = std::strcmp(phase, "write") == 0 ? 1U : 2U;
    }

    uint8_t rspCmd;
    RspExecKernelPayload rspPayload{};
    uint32_t rspLen = 0;
    // AICPU Kernel 下发未单独记录为任务，Checker 暂不支持保序流（OrderLaunch）的依赖校验。
    if (sim::GetAicpuProcMgr().RequestV(
            PIPE_CMD_EXEC_KERNEL, segs, segCnt, rspCmd, &rspPayload, sizeof(rspPayload), rspLen)
        != 0) {
        HCCL_VM_ERROR("Request EXEC_KERNEL failed (pipe error or device process abnormal), kernel:{}.", kernelName);
        return -1;
    }

    if (rspCmd != PIPE_RSP_EXEC_KERNEL) {
        HCCL_VM_ERROR("unexpected response cmd: 0x{:02x}, kernel:{}", rspCmd, kernelName);
        return -1;
    }

    if (rspPayload.status != 0) {
        HCCL_VM_ERROR("kernel returned error status: {}, kernel:{}", rspPayload.status, kernelName);
        return static_cast<int>(rspPayload.status);
    }
    return 0;
}

// 普通参数直接下发。图捕获需要保留有效字节，已去掉占位指针的参数可以直接移交给模型。
static int DeferOrLaunchAicpu(
    const sim::FuncHandle& func, aclrtStream stream, const void* data, size_t size, const sim::FuncArgs* args = nullptr)
{
    const auto id = reinterpret_cast<uint64_t>(stream);
    const bool defer = graph::ShouldDeferTaskToModel(id);
    std::vector<uint8_t> saved;
    if (args && args->hasPlaceholder) {
        saved = args->PackForAicpu();
        data = saved.data();
        size = saved.size();
    } else if (defer && size) {
        if (!data) {
            return -1;
        }
        const auto* bytes = static_cast<const uint8_t*>(data);
        saved.assign(bytes, bytes + size);
    }
    if (!defer) {
        return LaunchAICPUKernelWithRawArgs(func.kernelName, func.soName, data, size);
    }
    HCCL_VM_INFO("Defer AICPU kernel={} stream={}", func.kernelName, id);
    return graph::AddTaskToModel(
               id,
               [kernel = func.kernelName, so = func.soName, args = std::move(saved)] {
                   return LaunchAICPUKernelWithRawArgs(kernel, so, args.data(), args.size()) == 0;
               }) ?
               0 :
               -1;
}

aclError aclrtLaunchKernelWithConfig(
    aclrtFuncHandle funcHandle, uint32_t blockDim, aclrtStream stream, aclrtLaunchKernelCfg* cfg,
    aclrtArgsHandle argsHandle, void* reserve)
{
    (void)blockDim;
    (void)cfg;
    (void)reserve;
    const auto* func = static_cast<const sim::FuncHandle*>(funcHandle);
    const auto* args = static_cast<const sim::FuncArgs*>(argsHandle);
    if (!func || !args) {
        HCCL_VM_ERROR("invalid input argsHandle or funcHandle");
        return ACL_ERROR_INVALID_PARAM;
    }

    HCCL_VM_DEBUG(
        "funcName:{}, kernelName:{}, func:{:p} stream:{:p} args:{:p}", func->funcName, func->kernelName,
        (void*)funcHandle, (void*)stream, (void*)argsHandle);

    if (func->kernelName.empty() || func->soName.empty()) {
        HCCL_VM_ERROR(
            "Launch kernel failed: invalid param, kernelName='{}', soName='{}'", func->kernelName, func->soName);
        return ACL_ERROR_INVALID_PARAM;
    }

    return DeferOrLaunchAicpu(*func, stream, args->buffer, args->used, args) == 0 ? ACL_SUCCESS :
                                                                                    ACL_ERROR_INTERNAL_ERROR;
}

void LaunchDpuRpcKernel(sim::FuncHandle* func, void* hostArgs, size_t argsSize)
{
    DpuKernelFunc kernelFunc = sim::DpuKernelLibManager::GetInstance().GetOrLoadFunc(func->soName, func->kernelName);
    if (kernelFunc == nullptr) {
        HCCL_VM_ERROR("get DPU kernel {} from {} failed", func->kernelName, func->soName);
        return;
    }

    sim::DpuKernelLibManager::GetInstance().Launch(func->kernelName, kernelFunc, hostArgs, argsSize);
    return;
}

void LaunchAicpuDpuKernel(aclrtFuncHandle funcHandle, aclrtStream stream, void* hostArgs, size_t argsSize)
{
    uint32_t streamId = (uint32_t)(uintptr_t)stream;
    sim::FuncHandle* func = (sim::FuncHandle*)(uintptr_t)funcHandle;
    HCCL_VM_INFO(
        "kernelName:{}, soName:{} stream:{:p}, streamId is {}, argsSize is {}", func->kernelName, func->soName,
        (void*)stream, streamId, argsSize);

    // 1.DPU场景处理
    if (func->soName == DPU_KERNEL_SO) {
        LaunchDpuRpcKernel(func, hostArgs, argsSize);
        return;
    }

    // 2.非DPU场景，如HcclDpuTaskexpShmemRestore先不处理
    HCCL_VM_INFO(
        "AICPU kernel {} (so={}) skipped as no-op in simulation (consumer is defensive)", func->kernelName,
        func->soName);
    return;
}

} // extern "C"

// ===== AIV virtual-kernel support scope begin =====
// AIV作用范围：这里保留HCCL AIV ExecuteKernelLaunch的C++ hook链路，并在真实
// aclrtLaunchKernelWithHostArgs launch点记录AIV_GRAPH任务、分配launchIndex、执行x86 AIV stub。
extern "C" bool GetPhyMemBlockByVirPtr(void* virPtr, uint64_t& offset, sim::runtime::PhyMemBlock& phyMem);

namespace {
// AIV 快照文件用 (deviceId, launchIdx) 定位。同一进程内，同一设备的所有线程共用计数器，
// 避免预执行时的 torch_npu 下发线程和调用模型重放的线程各从 0 编号，覆盖同一份快照。
// 锁只保护一次取号。两级算法的两次 launch 之间可能插入其他算子，各 rank 的取号顺序可能不同。
// 多线程并行下发时还需进一步设计
uint32_t NextAivLaunchIndex(uint64_t deviceId)
{
    static std::mutex mutex;
    static std::map<uint64_t, uint32_t> nextIndexByDevice;
    std::lock_guard lock(mutex);
    return nextIndexByDevice[deviceId]++;
}
} // namespace

namespace ops_hccl {
constexpr uint32_t AIV_STUB_MAX_RANK_SIZE = 512;
// AIV_STUB_MAX_RANK_SIZE_V / _V_LARGE / _BY_PTR 与 ExtraArgs/ExtraArgsLarge/AivKernelArgs/
// AivExtraKernelArgs/AivExtraLargeKernelArgs/AivByPtrKernelArgs 及 ABI 分派见 aiv_host_args_abi.h
constexpr uint32_t AIV_STUB_MAX_NUM_BLOCKS = 48;
constexpr int32_t AIV_STUB_TOPO_LEN = AIV_STUB_MAX_RANK_SIZE;
constexpr uint64_t AIV_STUB_GM_IN_TABLE_OFFSET = AivCommInfoLayout::GM_IN_TABLE_OFFSET;
constexpr uint64_t AIV_STUB_GM_OUT_TABLE_OFFSET = AivCommInfoLayout::GM_OUT_TABLE_OFFSET;
constexpr uint64_t AIV_STUB_TOPO_OFFSET = 32 * 1024;
constexpr uint64_t AIV_STUB_FLAG1_OFFSET = AivCommInfoLayout::FLAG1_OFFSET;
constexpr uint64_t AIV_STUB_FLAG2_OFFSET = AivCommInfoLayout::FLAG2_OFFSET;
constexpr uint64_t AIV_STUB_TAG_CLEAR_OFFSET = AivCommInfoLayout::TAG_OFFSET;
constexpr uint64_t AIV_STUB_BASE_FLAG_OFFSET = AivCommInfoLayout::BASE_FLAG_OFFSET;
constexpr uint64_t AIV_STUB_FLAG_EMPTY_OFFSET = AivCommInfoLayout::EMPTY_CLEAR_OFFSET;
constexpr uint64_t AIV_STUB_GM_OUT_PING_OFFSET = AivCommInfoLayout::PING_OFFSET;
constexpr uint64_t AIV_STUB_GM_OUT_PONG_OFFSET = AivCommInfoLayout::PONG_OFFSET;
constexpr uint64_t AIV_STUB_COMM_INFO_SIZE = AivCommInfoLayout::SIZE_BYTES;
constexpr uint64_t AIV_STUB_UB_ALIGN_SIZE = 32;
constexpr uint64_t AIV_STUB_FLAG_SLOT_SIZE = 128;
constexpr uint32_t AIV_STUB_FLAG_SLOT_PRINT_NUM = 16;
constexpr uint32_t AIV_STUB_TAG_PRINT_NUM = 16;

enum class KernelArgsType { ARGS_TYPE_SERVER = 0, ARGS_TYPE_TWO_SHOT = 1, ARGS_TYPE_DEFAULT };

struct OpCounterInfo {
    uint64_t headCountMem = 0;
    uint64_t tailCountMem = 0;
    uint64_t addOneMem = 0;
    uint32_t memSize = 0;
    bool isEnableCounter = false;
};

struct AivOpArgs {
    HcclCMDType cmdType = HcclCMDType::HCCL_CMD_MAX;
    std::string comm = {};
    HcclComm hcclComm = nullptr;
    uint32_t numBlocks = AIV_STUB_MAX_NUM_BLOCKS;
    void* stream = nullptr;
    uint64_t beginTime = 0;
    OpCounterInfo counter = {};
    void* buffersIn = nullptr;
    uint64_t input = 0;
    uint64_t output = 0;
    uint32_t rank = 0;
    uint32_t sendRecvRemoteRank = 0;
    uint32_t rankSize = 0;
    uint64_t count = 0;
    HcclDataType dataType = HcclDataType::HCCL_DATA_TYPE_INT32;
    HcclReduceOp op = HcclReduceOp::HCCL_REDUCE_SUM;
    uint32_t root = 0;
    uint32_t sliceId = 0;
    uint64_t inputSliceStride = 0;
    uint64_t outputSliceStride = 0;
    uint64_t repeatNum = 0;
    uint64_t inputRepeatStride = 0;
    uint64_t outputRepeatStride = 0;
    bool isOpBase = false;
    ExtraArgs extraArgs = {};
    uint64_t topo_[AIV_STUB_TOPO_LEN] = {0};
    AivOpArgs() {}
    KernelArgsType argsType = KernelArgsType::ARGS_TYPE_SERVER;
};

// AivKernelArgs / AivExtraKernelArgs 镜像定义已移至 aiv_host_args_abi.h（与新增的
// AivExtraLargeKernelArgs / AivByPtrKernelArgs 及 ABI 分派统一收口）。

struct AivHostLaunchArgs {
    const void* buffersIn = nullptr;
    uint64_t input = 0;
    uint64_t output = 0;
    uint32_t rank = 0;
    uint32_t sendRecvRemoteRank = 0;
    uint32_t rankSize = 0;
    uint64_t len = 0;
    uint32_t dataType = 0;
    uint32_t reduceOp = 0;
    uint32_t root = 0;
    uint32_t tag = 0;
    uint64_t inputSliceStride = 0;
    uint64_t outputSliceStride = 0;
    uint64_t repeatNum = 0;
    uint64_t inputRepeatStride = 0;
    uint64_t outputRepeatStride = 0;
    uint32_t numBlocks = 0;
    bool isOpBase = false;
    const void* headCountMem = nullptr;
    const void* tailCountMem = nullptr;
    const void* addOneMem = nullptr;
    uint32_t counterMemSize = 0;
    bool isEnableCounter = false;
    bool isWrite = false;
    ExtraArgs extraArgs = {};
    bool hasExtraArgs = false;
    // 内联大表形态（256 < rankSize <= 768）：与 extraArgs 互斥
    ExtraArgsLarge extraArgsLarge = {};
    bool hasExtraArgsLarge = false;
    // 混合传参形态（by-ptr）：devBuf 槽四段表的设备地址，执行期翻译为 host 指针后传给 kernel。
    // 存设备地址而非 host 指针：采集/重放序列化后地址依然稳定（与 input/output 同一处理方式）。
    uint64_t tablesAddr = 0;
    bool hasTablesAddr = false;
    // AIV URMA 分层参数：真机由 hccl host 侧按「框间 level=1 / 框内 level=0」分别下发，
    // 记录期必须原样透传，否则两趟 launch 在快照里无法区分。
    uint32_t subCommRankLevel = 0;
    uint32_t level0ChannelNumPerRank = 0;
};

using AivOpKernelFunc = void (*)(
    uint8_t* buffIn, uint64_t input, uint64_t output, uint32_t rank, uint32_t sendRecvRemoteRank, uint32_t rankSize,
    uint64_t len, uint32_t dataType, uint32_t reduceOp, uint32_t root, uint32_t sliceId, uint64_t inputSliceStride,
    uint64_t outputSliceStride, uint64_t repeatNum, uint64_t inputRepeatStride, uint64_t outputRepeatStride,
    uint32_t numBlocks, bool isOpBase, uint8_t* headCountMem, uint8_t* tailCountMem, uint8_t* addOneMem,
    uint32_t counterMemSize, bool isEnableCounter, bool isWrite, uint32_t subCommRankLevel,
    uint32_t level0ChannelNumPerRank);
using AivExtraOpKernelFunc = void (*)(
    uint8_t* buffIn, uint64_t input, uint64_t output, uint32_t rank, uint32_t sendRecvRemoteRank, uint32_t rankSize,
    uint64_t len, uint32_t dataType, uint32_t reduceOp, uint32_t root, uint32_t sliceId, uint64_t inputSliceStride,
    uint64_t outputSliceStride, uint64_t repeatNum, uint64_t inputRepeatStride, uint64_t outputRepeatStride,
    uint32_t numBlocks, bool isOpBase, uint8_t* headCountMem, uint8_t* tailCountMem, uint8_t* addOneMem,
    uint32_t counterMemSize, bool isEnableCounter, bool isWrite, uint32_t subCommRankLevel,
    uint32_t level0ChannelNumPerRank, ExtraArgs extraArgs);
// 内联大表 kernel（aiv_alltoallv_large_*，256 < rankSize <= 768）：标量段同上，尾参为 ExtraArgsLarge 值传递
using AivExtraLargeOpKernelFunc = void (*)(
    uint8_t* buffIn, uint64_t input, uint64_t output, uint32_t rank, uint32_t sendRecvRemoteRank, uint32_t rankSize,
    uint64_t len, uint32_t dataType, uint32_t reduceOp, uint32_t root, uint32_t sliceId, uint64_t inputSliceStride,
    uint64_t outputSliceStride, uint64_t repeatNum, uint64_t inputRepeatStride, uint64_t outputRepeatStride,
    uint32_t numBlocks, bool isOpBase, uint8_t* headCountMem, uint8_t* tailCountMem, uint8_t* addOneMem,
    uint32_t counterMemSize, bool isEnableCounter, bool isWrite, uint32_t subCommRankLevel,
    uint32_t level0ChannelNumPerRank, ExtraArgsLarge extraArgs);
// 混合传参 kernel（*_by_ptr_*）：标量段同上，尾参为四段表的 host 地址（对应设备侧 GM_ADDR tablesAddr）
using AivByPtrOpKernelFunc = void (*)(
    uint8_t* buffIn, uint64_t input, uint64_t output, uint32_t rank, uint32_t sendRecvRemoteRank, uint32_t rankSize,
    uint64_t len, uint32_t dataType, uint32_t reduceOp, uint32_t root, uint32_t sliceId, uint64_t inputSliceStride,
    uint64_t outputSliceStride, uint64_t repeatNum, uint64_t inputRepeatStride, uint64_t outputRepeatStride,
    uint32_t numBlocks, bool isOpBase, uint8_t* headCountMem, uint8_t* tailCountMem, uint8_t* addOneMem,
    uint32_t counterMemSize, bool isEnableCounter, bool isWrite, uint32_t subCommRankLevel,
    uint32_t level0ChannelNumPerRank, void* tablesAddr);
using AivEnvInitFunc = bool (*)(
    uint64_t commId, uint32_t rankId, size_t blockNum, const void* buffIn, uint32_t rankSize, uint64_t input,
    uint64_t inputSize, uint64_t output, uint64_t outputSize, uint64_t inputGlobalOffsetBase,
    uint64_t outputGlobalOffsetBase, uint64_t cclBufferSize, uint64_t aivCommInfoSize, AivSim::AivOpParam opParam,
    const uint64_t* urmaPeerOutputAddrs, const uint64_t* urmaOwnerOutputBases, const uint64_t* urmaOwnerOutputSizes,
    uint32_t urmaOutputCount);
using AivSetBlockIdxFunc = void (*)(int64_t blockIdx);
using AivDumpTasksFunc = void (*)(uint32_t launchIndex);
using AivHasRecordErrorFunc = bool (*)();
using AivGetRecordErrorFunc = const char* (*)();

constexpr const char* AIV_STUB_ENV_INIT_SYMBOL = "aiv_env_init";
constexpr const char* AIV_STUB_SET_BLOCK_IDX_SYMBOL = "aiv_set_block_idx";
constexpr const char* AIV_STUB_DUMP_TASKS_SYMBOL = "aiv_dump_tasks";
// 记录期首错的查询必须走 kernel DSO 的导出符号：错误状态由 AivKernelExecutor 持有，
// 而该实例只存在于 libhccl_aiv_kernel.so 内。直接跨 DSO 调用 C++ 符号会在运行时
// 解析失败（undefined symbol），且即使链上也会拿到另一份 thread_local 单例。
constexpr const char* AIV_STUB_HAS_RECORD_ERROR_SYMBOL = "aiv_has_record_error";
constexpr const char* AIV_STUB_GET_RECORD_ERROR_SYMBOL = "aiv_get_record_error";
constexpr const char* AIV_STUB_SO_NAME = "libhccl_aiv_kernel.so";
constexpr uint64_t INVALID_MEMORY_LAYOUT_SIZE = static_cast<uint64_t>(-1);

struct ResolvedHostPtrHandle {
    const uint8_t* hostPtr = nullptr;
    sim::runtime::PhyMemBlock phyMem = {};
    uint64_t offsetInPhyMem = 0;
    bool needRelease = false;
};

struct ResolvedKernelLaunchArgs {
    AivHostLaunchArgs args = {};
    ResolvedHostPtrHandle buffersInHandle = {};
    // by-ptr 四段表的 host 视图（hasTablesAddr 时有效；与 buffersIn 同一翻译机制与生命周期）
    ResolvedHostPtrHandle tablesHandle = {};
};

struct OpMemInfoMatchInfo {
    uint64_t offsetInLayout = 0;
    uint64_t remainingSize = 0;
};

static ResolvedHostPtrHandle ResolveHostPtr(const void* devPtr)
{
    ResolvedHostPtrHandle handle{};
    if (devPtr == nullptr) {
        return handle;
    }

    sim::runtime::PhyMemBlock phyMem{};
    uint64_t offset = 0;
    if (!::GetPhyMemBlockByVirPtr(const_cast<void*>(devPtr), offset, phyMem)) {
        return handle;
    }

    handle.phyMem = phyMem;
    handle.offsetInPhyMem = offset;
    auto* devStartPtr = reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(devPtr) - offset);
    // 按 (deviceKey, devPtr) 复合键反查；未命中时走 AcquirePhyMem 按名兜底（原有语义）。
    auto* hostBasePtr = static_cast<const uint8_t*>(
        sim::DeviceMemoryManager::GetInstance().GetHostPtrByDevPtr(phyMem.device_id, devStartPtr));
    if (hostBasePtr == nullptr) {
        hostBasePtr = static_cast<const uint8_t*>(
            sim::DeviceMemoryManager::GetInstance().AcquirePhyMem(phyMem.name, phyMem.device_id, phyMem.size));
        if (hostBasePtr == nullptr) {
            return handle;
        }
        handle.phyMem = phyMem;
        handle.needRelease = true;
    }
    handle.hostPtr = hostBasePtr + offset;
    return handle;
}

static void ReleaseHostPtr(ResolvedHostPtrHandle& handle)
{
    if (!handle.needRelease) {
        return;
    }

    // needRelease 仅在走 AcquirePhyMem 时置位；按 size 判定是否走了复用区（与申请同一判据）
    if (sim::CommPoolPolicy::ShouldRedirect(handle.phyMem.size, sim::IsCheckOnlyMode())) {
        sim::MemoryManager::GetInstance().ReleaseMemByName(sim::CommPoolPolicy::kPoolName);
    } else {
        sim::DeviceMemoryManager::GetInstance().ReleasePhyMem(handle.phyMem.name, handle.phyMem.device_id);
    }
    handle.hostPtr = nullptr;
    handle.phyMem = {};
    handle.offsetInPhyMem = 0;
    handle.needRelease = false;
}

static void DumpAivExtraArgs(const ExtraArgs& extraArgs)
{
    std::ostringstream oss;
    oss << "[virtual-aiv-ExecuteKernelLaunch] extraArgs:\n";
    for (uint32_t i = 0; i < AIV_STUB_MAX_RANK_SIZE_V; ++i) {
        oss << "  extraArgs.sendCounts[" << i << "] = " << static_cast<unsigned long long>(extraArgs.sendCounts[i])
            << '\n';
    }
    for (uint32_t i = 0; i < AIV_STUB_MAX_RANK_SIZE_V; ++i) {
        oss << "  extraArgs.sendDispls[" << i << "] = " << static_cast<unsigned long long>(extraArgs.sendDispls[i])
            << '\n';
    }
    for (uint32_t i = 0; i < AIV_STUB_MAX_RANK_SIZE_V; ++i) {
        oss << "  extraArgs.recvCounts[" << i << "] = " << static_cast<unsigned long long>(extraArgs.recvCounts[i])
            << '\n';
    }
    for (uint32_t i = 0; i < AIV_STUB_MAX_RANK_SIZE_V; ++i) {
        oss << "  extraArgs.recvDispls[" << i << "] = " << static_cast<unsigned long long>(extraArgs.recvDispls[i])
            << '\n';
    }
    HCCL_VM_DEBUG("{}", oss.str());
}

static void DumpAivExtraArgsLarge(const ExtraArgsLarge& extraArgs, uint32_t usedCount)
{
    // 大表形态按实际 rankSize 截断打印（全量 768×4 行调试噪音过大，越界段恒为 0 无信息量）
    const uint32_t count = usedCount > AIV_STUB_MAX_RANK_SIZE_V_LARGE ? AIV_STUB_MAX_RANK_SIZE_V_LARGE : usedCount;
    std::ostringstream oss;
    oss << "[virtual-aiv-ExecuteKernelLaunch] extraArgsLarge (first " << count << " of "
        << AIV_STUB_MAX_RANK_SIZE_V_LARGE << "):\n";
    for (uint32_t i = 0; i < count; ++i) {
        oss << "  extraArgsLarge.sendCounts[" << i << "] = " << static_cast<unsigned long long>(extraArgs.sendCounts[i])
            << ", sendDispls = " << static_cast<unsigned long long>(extraArgs.sendDispls[i])
            << ", recvCounts = " << static_cast<unsigned long long>(extraArgs.recvCounts[i])
            << ", recvDispls = " << static_cast<unsigned long long>(extraArgs.recvDispls[i]) << '\n';
    }
    HCCL_VM_DEBUG("{}", oss.str());
}

static void DumpAivTopo(const uint64_t topo[AIV_STUB_TOPO_LEN])
{
    std::ostringstream oss;
    oss << "[virtual-aiv-ExecuteKernelLaunch] topo:\n";
    for (uint32_t i = 0; i < static_cast<uint32_t>(AIV_STUB_TOPO_LEN); ++i) {
        oss << "  opArgs.topo_[" << i << "] = " << static_cast<unsigned long long>(topo[i]) << '\n';
    }
    HCCL_VM_DEBUG("{}", oss.str());
}

static void DumpFlagSlots(
    std::ostringstream& oss, const uint8_t* flagBase, uint64_t byteOffset, uint32_t slotCount, const char* label)
{
    const uint64_t slotBase = byteOffset / AIV_STUB_UB_ALIGN_SIZE;
    const uint64_t slotStride = AIV_STUB_FLAG_SLOT_SIZE / AIV_STUB_UB_ALIGN_SIZE;
    oss << "    " << label << " byteOffset=0x" << std::hex << static_cast<unsigned long long>(byteOffset) << std::dec
        << " slotBase=" << static_cast<unsigned long long>(slotBase)
        << " slotStride=" << static_cast<unsigned long long>(slotStride) << " slotCount=" << slotCount << '\n';
    for (uint32_t i = 0; i < slotCount; ++i) {
        const uint64_t slotIndex = slotBase + static_cast<uint64_t>(i) * slotStride;
        const auto* slotHead = reinterpret_cast<const int32_t*>(
            flagBase + byteOffset + static_cast<uint64_t>(i) * AIV_STUB_FLAG_SLOT_SIZE);
        oss << "      slot[" << static_cast<unsigned long long>(slotIndex)
            << "] addr=" << static_cast<const void*>(slotHead) << " words=[" << slotHead[0] << ", " << slotHead[1]
            << ", " << slotHead[2] << ", " << slotHead[3] << "]\n";
    }
}

static void DumpBuffersInParsedDeviceView(const void* buffersInDev, uint32_t rankSize, uint32_t numBlocks)
{
    std::ostringstream oss;
    oss << "[virtual-aiv-ExecuteKernelLaunch] buffersIn-parse:\n";
    oss << "  [buffersIn-parse] aivCommInfoPtr base(dev) = " << buffersInDev << '\n';
    if (buffersInDev == nullptr) {
        oss << "  [buffersIn-parse] buffersIn is null, skip device-side parse dump.\n";
        HCCL_VM_DEBUG("{}", oss.str());
        return;
    }

    ResolvedHostPtrHandle buffersInHandle = ResolveHostPtr(buffersInDev);
    auto* buffersInHost = buffersInHandle.hostPtr;
    oss << "  [buffersIn-parse] aivCommInfoPtr base(host) = " << static_cast<const void*>(buffersInHost) << '\n';
    if (buffersInHost == nullptr) {
        oss << "  [buffersIn-parse] failed to translate device ptr to host ptr.\n";
        HCCL_VM_DEBUG("{}", oss.str());
        return;
    }

    const uint32_t parsedRankSize = (rankSize < AIV_STUB_MAX_RANK_SIZE) ? rankSize : AIV_STUB_MAX_RANK_SIZE;
    const auto* gmInTable = reinterpret_cast<const uint64_t*>(buffersInHost + AIV_STUB_GM_IN_TABLE_OFFSET);
    const auto* gmOutTable = reinterpret_cast<const uint64_t*>(buffersInHost + AIV_STUB_GM_OUT_TABLE_OFFSET);
    const auto* topoTable = reinterpret_cast<const uint64_t*>(buffersInHost + AIV_STUB_TOPO_OFFSET);
    const auto* flag1Base = buffersInHost + AIV_STUB_FLAG1_OFFSET;
    const auto* tagTable = reinterpret_cast<const int32_t*>(buffersInHost + AIV_STUB_TAG_CLEAR_OFFSET);
    const auto* emptyClearTable = reinterpret_cast<const int32_t*>(buffersInHost + AIV_STUB_FLAG_EMPTY_OFFSET);
    const uint64_t nonPingpongBaseFlagOffset = AIV_STUB_BASE_FLAG_OFFSET - AIV_STUB_FLAG1_OFFSET;

    oss << "  [buffersIn-parse] device-side parsed results from buffersIn (not a raw buffersIn pointer dump):\n";
    oss << "    AIV comm layout: commInfoSize=0x" << std::hex
        << static_cast<unsigned long long>(AIV_STUB_COMM_INFO_SIZE) << ", GM_OUT_TABLE=0x"
        << static_cast<unsigned long long>(AIV_STUB_GM_OUT_TABLE_OFFSET) << ", TOPO=0x"
        << static_cast<unsigned long long>(AIV_STUB_TOPO_OFFSET) << ", TAG/CLEAR=0x"
        << static_cast<unsigned long long>(AIV_STUB_TAG_CLEAR_OFFSET) << ", FLAG1=0x"
        << static_cast<unsigned long long>(AIV_STUB_FLAG1_OFFSET) << ", FLAG2=0x"
        << static_cast<unsigned long long>(AIV_STUB_FLAG2_OFFSET) << ", BASE_FLAG=0x"
        << static_cast<unsigned long long>(AIV_STUB_BASE_FLAG_OFFSET) << ", EMPTY_CLEAR=0x"
        << static_cast<unsigned long long>(AIV_STUB_FLAG_EMPTY_OFFSET) << ", PING=0x"
        << static_cast<unsigned long long>(AIV_STUB_GM_OUT_PING_OFFSET) << ", PONG=0x"
        << static_cast<unsigned long long>(AIV_STUB_GM_OUT_PONG_OFFSET) << std::dec << '\n';
    oss << "    Checker AIV mode models the complete per-rank aivCommInfo region.\n";
    oss << "    GM_IN parsed entries count=" << parsedRankSize << " from +0x" << std::hex
        << static_cast<unsigned long long>(AIV_STUB_GM_IN_TABLE_OFFSET) << std::dec << '\n';
    for (uint32_t i = 0; i < parsedRankSize; ++i) {
        oss << "      GM_IN[" << i << "] dev=0x" << std::hex << static_cast<unsigned long long>(gmInTable[i])
            << std::dec << '\n';
    }
    if (parsedRankSize == 0) {
        oss << "      rankSize is 0, device would not populate GM_IN[].\n";
    }

    oss << "    GM_OUT parsed entries count=" << parsedRankSize << " from (+0x" << std::hex
        << static_cast<unsigned long long>(AIV_STUB_GM_OUT_TABLE_OFFSET) << " table) + FLAG1_OFFSET(0x"
        << static_cast<unsigned long long>(AIV_STUB_FLAG1_OFFSET) << ')' << std::dec << '\n';
    for (uint32_t i = 0; i < parsedRankSize; ++i) {
        const uint64_t commInfoDev = gmOutTable[i];
        const uint64_t flagDev = (commInfoDev == 0) ? 0 : (commInfoDev + AIV_STUB_FLAG1_OFFSET);
        oss << "      GM_OUT[" << i << "] dev=0x" << std::hex << static_cast<unsigned long long>(flagDev)
            << " (src commInfoDev=0x" << std::hex << static_cast<unsigned long long>(commInfoDev) << std::dec << ")\n";
    }
    if (parsedRankSize == 0) {
        oss << "      rankSize is 0, device would not populate GM_OUT[].\n";
    }

    oss << "    TOPO_ parsed entries [0.." << static_cast<unsigned>(AIV_STUB_TOPO_LEN - 1) << "] from +0x" << std::hex
        << static_cast<unsigned long long>(AIV_STUB_TOPO_OFFSET) << std::dec << '\n';
    for (uint32_t i = 0; i < static_cast<uint32_t>(AIV_STUB_TOPO_LEN); ++i) {
        oss << "      TOPO_[" << i << "] = " << static_cast<unsigned long long>(topoTable[i]) << '\n';
    }

    const uint32_t barrierSlotPrintNum = (rankSize < AIV_STUB_MAX_RANK_SIZE) ? rankSize : AIV_STUB_MAX_RANK_SIZE;
    oss << "  [buffersIn-parse] follow-up work areas derived from the same base:\n";
    oss << "    FLAG1 non-pingpong GM_OUT @ +0x" << std::hex << static_cast<unsigned long long>(AIV_STUB_FLAG1_OFFSET)
        << ", flagSlotSize=" << std::dec << AIV_STUB_FLAG_SLOT_SIZE << ", baseFlagOffset relative to GM_OUT=0x"
        << std::hex << static_cast<unsigned long long>(nonPingpongBaseFlagOffset) << ", absoluteBaseFlag=0x"
        << static_cast<unsigned long long>(AIV_STUB_BASE_FLAG_OFFSET) << std::dec << '\n';
    oss << "    FLAG2 pingpong alt @ +0x" << std::hex << static_cast<unsigned long long>(AIV_STUB_FLAG2_OFFSET)
        << ", PING data @ +0x" << static_cast<unsigned long long>(AIV_STUB_GM_OUT_PING_OFFSET) << ", PONG data @ +0x"
        << static_cast<unsigned long long>(AIV_STUB_GM_OUT_PONG_OFFSET) << std::dec << '\n';
    oss << "    FLAG1 bytes=[0x0, 0x" << std::hex
        << static_cast<unsigned long long>(AIV_STUB_FLAG_EMPTY_OFFSET - AIV_STUB_FLAG1_OFFSET) << ')'
        << ", flagSlotSize=" << std::dec << AIV_STUB_FLAG_SLOT_SIZE << std::dec << '\n';
    DumpFlagSlots(oss, flag1Base, 0, AIV_STUB_FLAG_SLOT_PRINT_NUM, "FLAG1 operator slots[0..15]");
    DumpFlagSlots(
        oss, flag1Base, nonPingpongBaseFlagOffset, barrierSlotPrintNum,
        "BASE_FLAG_OFFSET - FLAG1_OFFSET barrier slots");

    oss << "    TAG/CLEAR ints[0.." << (AIV_STUB_TAG_PRINT_NUM - 1) << "] @ +0x" << std::hex
        << static_cast<unsigned long long>(AIV_STUB_TAG_CLEAR_OFFSET) << std::dec << '\n';
    oss << "      Checker AIV mode keeps tag_ fixed at 1; ping-pong kernels therefore select FLAG2 and PONG.\n";
    for (uint32_t i = 0; i < AIV_STUB_TAG_PRINT_NUM; ++i) {
        oss << "      TAG_CLEAR[" << i << "] = " << tagTable[i] << '\n';
    }
    oss << "    EMPTY_CLEAR ints[0.." << (AIV_STUB_TAG_PRINT_NUM - 1) << "] @ +0x" << std::hex
        << static_cast<unsigned long long>(AIV_STUB_FLAG_EMPTY_OFFSET) << std::dec << '\n';
    for (uint32_t i = 0; i < AIV_STUB_TAG_PRINT_NUM; ++i) {
        oss << "      EMPTY_CLEAR[" << i << "] = " << emptyClearTable[i] << '\n';
    }

    HCCL_VM_DEBUG("{}", oss.str());
    ReleaseHostPtr(buffersInHandle);
}

static void DumpLaunchKernelCfg(const aclrtLaunchKernelCfg* cfg)
{
    std::ostringstream oss;
    oss << "[virtual-aiv-aclrtLaunchKernelWithHostArgs] cfg:\n";
    oss << "  cfg = " << cfg << '\n';
    if (cfg == nullptr) {
        HCCL_VM_DEBUG("{}", oss.str());
        return;
    }

    oss << "  cfg->attrs = " << cfg->attrs << '\n';
    oss << "  cfg->numAttrs = " << cfg->numAttrs << '\n';
    for (size_t i = 0; i < cfg->numAttrs; ++i) {
        const auto& attr = cfg->attrs[i];
        oss << "    cfg->attrs[" << i << "].id = " << static_cast<int>(attr.id) << '\n';
        switch (attr.id) {
            case ACL_RT_LAUNCH_KERNEL_ATTR_SCHEM_MODE:
                oss << "      schemMode = " << static_cast<unsigned>(attr.value.schemMode) << '\n';
                break;
            case ACL_RT_LAUNCH_KERNEL_ATTR_DYN_UBUF_SIZE:
                oss << "      dynUBufSize = " << attr.value.dynUBufSize << '\n';
                break;
            case ACL_RT_LAUNCH_KERNEL_ATTR_ENGINE_TYPE:
                oss << "      engineType = " << static_cast<unsigned>(attr.value.engineType) << '\n';
                break;
            case ACL_RT_LAUNCH_KERNEL_ATTR_BLOCKDIM_OFFSET:
                oss << "      blockDimOffset = " << attr.value.blockDimOffset << '\n';
                break;
            case ACL_RT_LAUNCH_KERNEL_ATTR_BLOCK_TASK_PREFETCH:
                oss << "      isBlockTaskPrefetch = " << static_cast<unsigned>(attr.value.isBlockTaskPrefetch) << '\n';
                break;
            case ACL_RT_LAUNCH_KERNEL_ATTR_DATA_DUMP:
                oss << "      isDataDump = " << static_cast<unsigned>(attr.value.isDataDump) << '\n';
                break;
            case ACL_RT_LAUNCH_KERNEL_ATTR_TIMEOUT:
                oss << "      timeout = " << static_cast<unsigned>(attr.value.timeout) << "(s)\n";
                break;
            case ACL_RT_LAUNCH_KERNEL_ATTR_TIMEOUT_US:
                oss << "      timeoutUs.low = " << attr.value.timeoutUs.timeoutLow << '\n';
                oss << "      timeoutUs.high = " << attr.value.timeoutUs.timeoutHigh << '\n';
                break;
            default:
                oss << "      raw rsv = [" << attr.value.rsv[0] << ", " << attr.value.rsv[1] << ", "
                    << attr.value.rsv[2] << ", " << attr.value.rsv[3] << "]\n";
                break;
        }
    }
    HCCL_VM_DEBUG("{}", oss.str());
}

static void DumpPlaceHolderArray(const aclrtPlaceHolderInfo* placeHolderArray, size_t placeHolderNum)
{
    std::ostringstream oss;
    oss << "[virtual-aiv-aclrtLaunchKernelWithHostArgs] placeHolderArray:\n";
    oss << "  placeHolderArray = " << placeHolderArray << '\n';
    oss << "  placeHolderNum = " << placeHolderNum << '\n';
    if (placeHolderArray == nullptr) {
        HCCL_VM_DEBUG("{}", oss.str());
        return;
    }

    for (size_t i = 0; i < placeHolderNum; ++i) {
        oss << "    placeHolderArray[" << i << "].addrOffset = " << placeHolderArray[i].addrOffset << '\n';
        oss << "    placeHolderArray[" << i << "].dataOffset = " << placeHolderArray[i].dataOffset << '\n';
    }
    HCCL_VM_DEBUG("{}", oss.str());
}

static bool IsAivExtraArgsCmdType(HcclCMDType cmdType) { return cmdType == HcclCMDType::HCCL_CMD_ALLTOALLV; }

// 四种 ABI 镜像结构（AivKernelArgs / AivExtraKernelArgs / AivExtraLargeKernelArgs /
// AivByPtrKernelArgs）的标量段字段名完全同构（aiv_host_args_abi.h static_assert 锁偏移），
// 统一用模板拷贝公共标量段，避免四份手写重复。
template <typename T>
static void CopyCommonKernelArgsToHostArgs(const T& src, AivHostLaunchArgs& dst)
{
    dst.buffersIn = src.buffersIn;
    dst.input = src.input;
    dst.output = src.output;
    dst.rank = src.rank;
    dst.sendRecvRemoteRank = src.sendRecvRemoteRank;
    dst.rankSize = src.rankSize;
    dst.len = src.len;
    dst.dataType = src.dataType;
    dst.reduceOp = src.reduceOp;
    dst.root = src.root;
    dst.tag = src.tag;
    dst.inputSliceStride = src.inputSliceStride;
    dst.outputSliceStride = src.outputSliceStride;
    dst.repeatNum = src.repeatNum;
    dst.inputRepeatStride = src.inputRepeatStride;
    dst.outputRepeatStride = src.outputRepeatStride;
    dst.numBlocks = src.numBlocks;
    dst.isOpBase = src.isOpBase;
    dst.headCountMem = src.headCountMem;
    dst.tailCountMem = src.tailCountMem;
    dst.addOneMem = src.addOneMem;
    dst.counterMemSize = src.counterMemSize;
    dst.isEnableCounter = src.isEnableCounter;
    dst.isWrite = src.isWrite;
    dst.subCommRankLevel = src.subCommRankLevel;
    dst.level0ChannelNumPerRank = src.level0ChannelNumPerRank;
}

static bool ParseAivHostLaunchArgs(
    const void* hostArgs, size_t argsSize, const std::string& kernelName, AivHostLaunchArgs& parsedArgs)
{
    parsedArgs = {};
    if (hostArgs == nullptr) {
        HCCL_VM_ERROR("hostArgs is null, can not virtual execute kernel.");
        return false;
    }

    // 形态判定唯一入口（aiv_host_args_abi.h）：名称/大小不符时显式拒绝，绝不按猜测布局解析。
    // 历史教训：by-ptr（1024p）未被识别时按无表形态调用 kernel，tablesAddr 落到 0，全 rank 段错误。
    const AivHostArgsAbi abi = ClassifyAivHostArgs(kernelName, argsSize);
    switch (abi) {
        case AivHostArgsAbi::kByPtrTables: {
            const auto& rawArgs = *static_cast<const AivByPtrKernelArgs*>(hostArgs);
            CopyCommonKernelArgsToHostArgs(rawArgs, parsedArgs);
            parsedArgs.tablesAddr = reinterpret_cast<uint64_t>(rawArgs.tablesAddr);
            parsedArgs.hasTablesAddr = true;
            return true;
        }
        case AivHostArgsAbi::kInlineExtraLarge: {
            HCCL_VM_WARN(
                "parse AIV host args as AivExtraLargeKernelArgs, kernel={}, argsSize={}, "
                "sizeof(AivExtraLargeKernelArgs)={}",
                kernelName, argsSize, sizeof(AivExtraLargeKernelArgs));
            const auto& rawArgs = *static_cast<const AivExtraLargeKernelArgs*>(hostArgs);
            CopyCommonKernelArgsToHostArgs(rawArgs, parsedArgs);
            parsedArgs.extraArgsLarge = rawArgs.extraArgs;
            parsedArgs.hasExtraArgsLarge = true;
            return true;
        }
        case AivHostArgsAbi::kInlineExtra: {
            HCCL_VM_WARN(
                "parse AIV host args as AivExtraKernelArgs, argsSize={}, "
                "sizeof(AivExtraKernelArgs)={}",
                argsSize, sizeof(AivExtraKernelArgs));
            const auto& rawArgs = *static_cast<const AivExtraKernelArgs*>(hostArgs);
            CopyCommonKernelArgsToHostArgs(rawArgs, parsedArgs);
            parsedArgs.extraArgs = rawArgs.extraArgs;
            parsedArgs.hasExtraArgs = true;
            return true;
        }
        case AivHostArgsAbi::kPlain: {
            const auto& rawArgs = *static_cast<const AivKernelArgs*>(hostArgs);
            CopyCommonKernelArgsToHostArgs(rawArgs, parsedArgs);
            parsedArgs.hasExtraArgs = false;
            return true;
        }
        case AivHostArgsAbi::kMismatch:
        default:
            HCCL_VM_ERROR(
                "AIV host args ABI mismatch, kernel={}, argsSize={}, sizeof(plain)={}, sizeof(extra)={}, "
                "sizeof(extraLarge)={}, sizeof(byPtr)={}; stop virtual execution.",
                kernelName, argsSize, sizeof(AivKernelArgs), sizeof(AivExtraKernelArgs),
                sizeof(AivExtraLargeKernelArgs), sizeof(AivByPtrKernelArgs));
            return false;
    }
}

static void DumpHostLaunchArgs(const AivHostLaunchArgs* hostArgs, size_t argsSize)
{
    std::ostringstream oss;
    oss << "[virtual-aiv-aclrtLaunchKernelWithHostArgs] hostArgs:\n";
    oss << "  hostArgs = " << hostArgs << '\n';
    oss << "  argsSize = " << argsSize << '\n';
    oss << "  sizeof(AivKernelArgs) = " << sizeof(AivKernelArgs) << '\n';
    oss << "  sizeof(AivExtraKernelArgs) = " << sizeof(AivExtraKernelArgs) << '\n';
    oss << "  sizeof(AivHostLaunchArgs normalized) = " << sizeof(AivHostLaunchArgs) << '\n';
    if (hostArgs == nullptr) {
        HCCL_VM_DEBUG("{}", oss.str());
        return;
    }

    oss << "  hostArgs.buffersIn = " << hostArgs->buffersIn << '\n';
    oss << "  hostArgs.input = 0x" << std::hex << static_cast<unsigned long long>(hostArgs->input) << std::dec << '\n';
    oss << "  hostArgs.output = 0x" << std::hex << static_cast<unsigned long long>(hostArgs->output) << std::dec
        << '\n';
    oss << "  hostArgs.rank = " << hostArgs->rank << '\n';
    oss << "  hostArgs.sendRecvRemoteRank = " << hostArgs->sendRecvRemoteRank << '\n';
    oss << "  hostArgs.rankSize = " << hostArgs->rankSize << '\n';
    oss << "  hostArgs.len = " << static_cast<unsigned long long>(hostArgs->len) << '\n';
    oss << "  hostArgs.dataType = " << hostArgs->dataType << '\n';
    oss << "  hostArgs.reduceOp = " << hostArgs->reduceOp << '\n';
    oss << "  hostArgs.root = " << hostArgs->root << '\n';
    oss << "  hostArgs.tag = " << hostArgs->tag << '\n';
    oss << "  hostArgs.inputSliceStride = " << static_cast<unsigned long long>(hostArgs->inputSliceStride) << '\n';
    oss << "  hostArgs.outputSliceStride = " << static_cast<unsigned long long>(hostArgs->outputSliceStride) << '\n';
    oss << "  hostArgs.repeatNum = " << static_cast<unsigned long long>(hostArgs->repeatNum) << '\n';
    oss << "  hostArgs.inputRepeatStride = " << static_cast<unsigned long long>(hostArgs->inputRepeatStride) << '\n';
    oss << "  hostArgs.outputRepeatStride = " << static_cast<unsigned long long>(hostArgs->outputRepeatStride) << '\n';
    oss << "  hostArgs.numBlocks = " << hostArgs->numBlocks << '\n';
    oss << "  hostArgs.isOpBase = " << static_cast<int>(hostArgs->isOpBase) << '\n';
    oss << "  hostArgs.headCountMem = " << hostArgs->headCountMem << '\n';
    oss << "  hostArgs.tailCountMem = " << hostArgs->tailCountMem << '\n';
    oss << "  hostArgs.addOneMem = " << hostArgs->addOneMem << '\n';
    oss << "  hostArgs.counterMemSize = " << hostArgs->counterMemSize << '\n';
    oss << "  hostArgs.isEnableCounter = " << static_cast<int>(hostArgs->isEnableCounter) << '\n';
    oss << "  hostArgs.hasExtraArgs = " << static_cast<int>(hostArgs->hasExtraArgs) << '\n';
    oss << "  hostArgs.hasExtraArgsLarge = " << static_cast<int>(hostArgs->hasExtraArgsLarge) << '\n';
    oss << "  hostArgs.hasTablesAddr = " << static_cast<int>(hostArgs->hasTablesAddr) << '\n';
    if (hostArgs->hasTablesAddr) {
        oss << "  hostArgs.tablesAddr = 0x" << std::hex << static_cast<unsigned long long>(hostArgs->tablesAddr)
            << std::dec << '\n';
    }
    HCCL_VM_DEBUG("{}", oss.str());
    if (hostArgs->hasExtraArgs) {
        DumpAivExtraArgs(hostArgs->extraArgs);
    } else if (hostArgs->hasExtraArgsLarge) {
        DumpAivExtraArgsLarge(hostArgs->extraArgsLarge, hostArgs->rankSize);
    }
}

static std::string GetAivLibraryPath(const std::string& soName, const std::string& kernelName)
{
    const char* kernelNameCStr = kernelName.empty() ? "<empty>" : kernelName.c_str();
    const std::string& installDir = InstallPath::GetHcclVmInstallAbsPath();
    if (installDir.empty()) {
        HCCL_VM_ERROR("install root is empty, can not locate {} for kernel {}", soName, kernelNameCStr);
        return {};
    }

    std::error_code ec;
    const fs::path soPath = fs::path(installDir) / "lib" / GetArchStr() / soName;
    if (!fs::exists(soPath, ec)) {
        if (ec) {
            HCCL_VM_ERROR(
                "failed to stat aiv library path, kernel={}, installDir={}, so={}, err={}", kernelNameCStr, installDir,
                soPath.string(), ec.message());
            return {};
        }
        HCCL_VM_ERROR(
            "missing aiv stub shared library, kernel={}, installDir={}, expectedSo={}", kernelNameCStr, installDir,
            soPath.string());
        return {};
    }

    return soPath.string();
}

static ResolvedKernelLaunchArgs PrepareResolvedKernelLaunchArgs(const AivHostLaunchArgs& rawArgs)
{
    ResolvedKernelLaunchArgs resolvedArgs{};
    resolvedArgs.args = rawArgs;
    // before launch, trans dev_map_addr to vir addr
    if (rawArgs.input != 0) {
        resolvedArgs.args.input = sim::GetVirPtrByDevPtr(rawArgs.input);
    }
    if (rawArgs.output != 0) {
        resolvedArgs.args.output = sim::GetVirPtrByDevPtr(rawArgs.output);
    }
    resolvedArgs.buffersInHandle = ResolveHostPtr(rawArgs.buffersIn);
    if (resolvedArgs.buffersInHandle.hostPtr == nullptr && rawArgs.buffersIn != nullptr) {
        HCCL_VM_ERROR(
            "buffersIn translation failed, translated host ptr is null, "
            "raw={:p}",
            rawArgs.buffersIn);
    }
    resolvedArgs.args.buffersIn = resolvedArgs.buffersInHandle.hostPtr;
    // by-ptr 四段表：hccl 在 launch 前经同流 aclrtMemcpyAsync(H2D) 写入 devBuf 槽，
    // 仿真侧 launch 同步执行时表内容已就绪；此处只翻译地址（失败由调用方防呆报错）。
    if (rawArgs.hasTablesAddr && rawArgs.tablesAddr != 0) {
        resolvedArgs.tablesHandle = ResolveHostPtr(reinterpret_cast<const void*>(rawArgs.tablesAddr));
        if (resolvedArgs.tablesHandle.hostPtr == nullptr) {
            HCCL_VM_ERROR(
                "tablesAddr translation failed, translated host ptr is null, dev=0x{:x}",
                static_cast<unsigned long long>(rawArgs.tablesAddr));
        }
    }
    return resolvedArgs;
}

enum class OpMemInfoLookupStatus { RESOLVED, MISSING, INVALID };

static bool
TryMatchOpMemInfoRange(uint64_t queryVirtualAddr, uint64_t baseAddr, uint64_t size, OpMemInfoMatchInfo& matchInfo)
{
    matchInfo = {};
    if (size == 0 || queryVirtualAddr < baseAddr) {
        return false;
    }

    const uint64_t offsetInLayout = queryVirtualAddr - baseAddr;
    if (offsetInLayout >= size) {
        return false;
    }

    matchInfo.offsetInLayout = offsetInLayout;
    matchInfo.remainingSize = size - offsetInLayout;
    return true;
}

static bool StartsWith(const std::string& value, const char* prefix) { return value.rfind(prefix, 0) == 0; }

static bool IsAivBroadcastKernel(const std::string& kernelName) { return StartsWith(kernelName, "aiv_broadcast_"); }

static bool IsAivScatterKernel(const std::string& kernelName) { return StartsWith(kernelName, "aiv_scatter_"); }

static OpMemInfoLookupStatus LookupOpMemInfoByVirtualAddr(
    uint32_t rankId, uint64_t queryVirtualAddr, BufferType bufType, const sim::operation::OpMemInfoTab& opMemInfo,
    OpMemInfoMatchInfo& matchInfo)
{
    matchInfo = {};
    if (queryVirtualAddr == 0) {
        return OpMemInfoLookupStatus::RESOLVED;
    }

    uint64_t baseAddr = 0;
    uint64_t size = 0;
    if (bufType == BufferType::INPUT) {
        baseAddr = opMemInfo.inputAddr;
        size = opMemInfo.inputSize;
    } else if (bufType == BufferType::OUTPUT) {
        baseAddr = opMemInfo.outputAddr;
        size = opMemInfo.outputSize;
    } else {
        HCCL_VM_ERROR(
            "unsupported opMemInfo buffer type, rankId={}, baseAddr=0x{:x}, bufType={}", rankId, queryVirtualAddr,
            static_cast<uint32_t>(bufType));
        return OpMemInfoLookupStatus::INVALID;
    }

    if (!TryMatchOpMemInfoRange(queryVirtualAddr, baseAddr, size, matchInfo)) {
        HCCL_VM_DEBUG(
            "queryAddr=0x{:x} did not match opMemInfo range. "
            "rankId={}, bufType={}, opMemBase=0x{:x}, opMemSize={}",
            queryVirtualAddr, rankId, static_cast<uint32_t>(bufType), baseAddr, size);
        return OpMemInfoLookupStatus::MISSING;
    }

    return OpMemInfoLookupStatus::RESOLVED;
}

static bool ResolveVirtualAivBufferSizes(
    const std::string& kernelName, ResolvedKernelLaunchArgs& resolvedArgs, uint64_t commId, uint32_t deviceId,
    uint64_t& inputSize, uint64_t& outputSize, uint64_t& inputGlobalOffsetBase, uint64_t& outputGlobalOffsetBase,
    uint64_t& cclBufferSize, uint64_t& aivCommInfoSize)
{
    inputGlobalOffsetBase = 0;
    outputGlobalOffsetBase = 0;
    cclBufferSize = 0;
    aivCommInfoSize = AIV_STUB_COMM_INFO_SIZE;

    sim::operation::OpMemInfoTab opMemInfo{};
    // 同一张图可能包含多个算子，按当前动作关联的算子查地址，不能取通信域最后一条。
    const auto opId = sim::operation::CurrOpDetailId();
    const bool hasOpMemInfo = (opId ? sim::operation::QueryOpMemInfoByOpDetailId(opId, opMemInfo) :
                                      sim::operation::QueryCurrentOpMemInfo(commId, deviceId, opMemInfo))
                              == 0;
    if (!hasOpMemInfo) {
        HCCL_VM_ERROR(
            "failed to query current opMemInfo for kernel {}, rank={}, commId={}, deviceId={}", kernelName,
            resolvedArgs.args.rank, commId, deviceId);
    }

    // 仅当数据面 buffer（input 与 output）同时为 0 时，才等同 count=0 的空算子：
    // 打警告后直接跳过 AIV 执行，不再走后续 baseAddr 匹配与 insert task。
    //
    // size 为 0 属正常且该算子仍必须执行，否则数据面行为缺失：
    //   - Scatter 非 root rank：input 只由 root 使用（level0 桩对非 root 记 inputSize=0），
    //     但每个 rank 都要把 root 写入自己 CCL 区的数据搬进 output；
    //   - Send：output 不使用；Recv：input 不使用。
    // 这些场景分别由下方 IsAivScatterKernel / IsAivBroadcastKernel 的缺失分支处理。
    //
    // cclSize 不参与本判断：CCL buffer 非法属错误而非空算子，由下方 cclAddr/cclSize 校验显式报错。
    if (hasOpMemInfo && opMemInfo.inputSize == 0 && opMemInfo.outputSize == 0) {
        HCCL_VM_WARN(
            "skip AIV kernel execution: zero-size buffer recorded, kernel={}, rank={}, commId={}, deviceId={}, "
            "opDetailId={}, inputAddr=0x{:x}, inputSize={}, outputAddr=0x{:x}, outputSize={}, cclAddr=0x{:x}, "
            "cclSize={} (equivalent to count=0)",
            kernelName, resolvedArgs.args.rank, commId, deviceId, opMemInfo.opDetailId, opMemInfo.inputAddr,
            opMemInfo.inputSize, opMemInfo.outputAddr, opMemInfo.outputSize, opMemInfo.cclAddr, opMemInfo.cclSize);
        return true;
    }

    const uint64_t inputAddr = resolvedArgs.args.input;
    OpMemInfoMatchInfo inputMatchInfo{};
    const OpMemInfoLookupStatus inputStatus
        = hasOpMemInfo ? LookupOpMemInfoByVirtualAddr(
                             resolvedArgs.args.rank, inputAddr, BufferType::INPUT, opMemInfo, inputMatchInfo) :
                         OpMemInfoLookupStatus::MISSING;
    if (inputStatus == OpMemInfoLookupStatus::MISSING) {
        // in-place 别名：多级 sequence 算法的第二趟（典型是 all-gather 的框内一级）直接在上一趟
        // 写好的 output/CCL 区里原地重排，kernel 的 input 指针因此落在 output 区间内。
        // 这里只"放行"本次 launch，不把该区间注册成输入：ResolveGlobalDataSlice 的匹配顺序是
        // INPUT 先于 OUTPUT
        OpMemInfoMatchInfo inputAliasInfo{};
        const bool inputAliasedToOutput
            = hasOpMemInfo
              && LookupOpMemInfoByVirtualAddr(
                     resolvedArgs.args.rank, inputAddr, BufferType::OUTPUT, opMemInfo, inputAliasInfo)
                     == OpMemInfoLookupStatus::RESOLVED;
        if (inputAliasedToOutput) {
            HCCL_VM_INFO(
                "in-place alias: input 0x{:x} falls in output range, offset={}, rank={}, kernel={}; "
                "output stays the only registered region",
                inputAddr, inputAliasInfo.offsetInLayout, resolvedArgs.args.rank, kernelName);
            inputSize = 0;
            inputGlobalOffsetBase = 0;
        } else if (IsAivScatterKernel(kernelName) && resolvedArgs.args.rank != resolvedArgs.args.root) {
            HCCL_VM_INFO(
                "skip missing input opMemInfo for kernel {}, rank={}, root={}, baseAddr=0x{:x}", kernelName,
                resolvedArgs.args.rank, resolvedArgs.args.root, inputAddr);
            resolvedArgs.args.input = 0;
            inputSize = 0;
        } else {
            HCCL_VM_ERROR(
                "expected exactly one opMemInfo range, rankId={}, baseAddr=0x{:x}, bufType={}, matchedCount={}",
                resolvedArgs.args.rank, inputAddr, static_cast<uint32_t>(BufferType::INPUT), 0);
            inputSize = INVALID_MEMORY_LAYOUT_SIZE;
        }
    } else if (inputStatus == OpMemInfoLookupStatus::INVALID) {
        inputSize = INVALID_MEMORY_LAYOUT_SIZE;
    } else {
        inputSize = inputMatchInfo.remainingSize;
        inputGlobalOffsetBase = inputMatchInfo.offsetInLayout;
    }

    const uint64_t outputAddr = resolvedArgs.args.output;
    OpMemInfoMatchInfo outputMatchInfo{};
    const OpMemInfoLookupStatus outputStatus
        = hasOpMemInfo ? LookupOpMemInfoByVirtualAddr(
                             resolvedArgs.args.rank, outputAddr, BufferType::OUTPUT, opMemInfo, outputMatchInfo) :
                         OpMemInfoLookupStatus::MISSING;
    if (outputStatus == OpMemInfoLookupStatus::MISSING) {
        // 反向的 in-place 别名：output 落在 input 区间内。与输入侧对称，只放行不注册。
        OpMemInfoMatchInfo outputAliasInfo{};
        const bool outputAliasedToInput
            = hasOpMemInfo
              && LookupOpMemInfoByVirtualAddr(
                     resolvedArgs.args.rank, outputAddr, BufferType::INPUT, opMemInfo, outputAliasInfo)
                     == OpMemInfoLookupStatus::RESOLVED;
        if (outputAliasedToInput) {
            HCCL_VM_INFO(
                "in-place alias: output 0x{:x} falls in input range, offset={}, rank={}, kernel={}; "
                "input stays the only registered region",
                outputAddr, outputAliasInfo.offsetInLayout, resolvedArgs.args.rank, kernelName);
            outputSize = 0;
            outputGlobalOffsetBase = 0;
        } else if (IsAivBroadcastKernel(kernelName)) {
            HCCL_VM_INFO(
                "skip missing output opMemInfo for kernel {}, rank={}, baseAddr=0x{:x}", kernelName,
                resolvedArgs.args.rank, outputAddr);
            resolvedArgs.args.output = 0;
            outputSize = 0;
        } else {
            HCCL_VM_ERROR(
                "expected exactly one opMemInfo range, rankId={}, baseAddr=0x{:x}, bufType={}, matchedCount={}",
                resolvedArgs.args.rank, outputAddr, static_cast<uint32_t>(BufferType::OUTPUT), 0);
            outputSize = INVALID_MEMORY_LAYOUT_SIZE;
        }
    } else if (outputStatus == OpMemInfoLookupStatus::INVALID) {
        outputSize = INVALID_MEMORY_LAYOUT_SIZE;
    } else {
        outputSize = outputMatchInfo.remainingSize;
        outputGlobalOffsetBase = outputMatchInfo.offsetInLayout;
    }

    if (!hasOpMemInfo) {
        cclBufferSize = INVALID_MEMORY_LAYOUT_SIZE;
        return false;
    }
    if (opMemInfo.cclAddr == 0 || opMemInfo.cclSize == 0) {
        HCCL_VM_ERROR(
            "current opMemInfo has invalid CCL buffer, kernel={}, rank={}, commId={}, deviceId={}, "
            "opMemId={}, opDetailId={}, cclAddr=0x{:x}, cclSize={}",
            kernelName, resolvedArgs.args.rank, commId, deviceId, opMemInfo.id, opMemInfo.opDetailId, opMemInfo.cclAddr,
            opMemInfo.cclSize);
        cclBufferSize = INVALID_MEMORY_LAYOUT_SIZE;
        return false;
    }
    cclBufferSize = opMemInfo.cclSize;
    return false;
}

static void DumpVirtualKernelExtraArgsWithSource(std::ostringstream& oss, const ExtraArgs& extraArgs)
{
    oss << "    kernelFunc.extraArgs <- aclrtLaunchKernelWithHostArgs(hostArgs->extraArgs)\n";
    for (uint32_t i = 0; i < AIV_STUB_MAX_RANK_SIZE_V; ++i) {
        oss << "      kernelFunc.extraArgs.sendCounts[" << i
            << "] = " << static_cast<unsigned long long>(extraArgs.sendCounts[i])
            << " <- hostArgs->extraArgs.sendCounts[" << i << "]\n";
    }
    for (uint32_t i = 0; i < AIV_STUB_MAX_RANK_SIZE_V; ++i) {
        oss << "      kernelFunc.extraArgs.sendDispls[" << i
            << "] = " << static_cast<unsigned long long>(extraArgs.sendDispls[i])
            << " <- hostArgs->extraArgs.sendDispls[" << i << "]\n";
    }
    for (uint32_t i = 0; i < AIV_STUB_MAX_RANK_SIZE_V; ++i) {
        oss << "      kernelFunc.extraArgs.recvCounts[" << i
            << "] = " << static_cast<unsigned long long>(extraArgs.recvCounts[i])
            << " <- hostArgs->extraArgs.recvCounts[" << i << "]\n";
    }
    for (uint32_t i = 0; i < AIV_STUB_MAX_RANK_SIZE_V; ++i) {
        oss << "      kernelFunc.extraArgs.recvDispls[" << i
            << "] = " << static_cast<unsigned long long>(extraArgs.recvDispls[i])
            << " <- hostArgs->extraArgs.recvDispls[" << i << "]\n";
    }
}

static void DumpVirtualKernelFuncArgs(
    const std::string& kernelName, uint32_t numBlocks, const AivHostLaunchArgs& rawArgs,
    const ResolvedKernelLaunchArgs& resolvedArgs)
{
    HCCL_VM_STAT_AIV_CORE_USED(sim::runtime::GetCurrDeviceId(), numBlocks);

    std::ostringstream oss;
    oss << "[virtual-aiv-VirtualExecuteAivKernel] kernelFunc shared args:\n";
    oss << "    launchContext.kernelName = " << kernelName << " <- aclrtLaunchKernelWithHostArgs(funcHandle)\n";
    oss << "    launchContext.numBlocks = " << numBlocks << " <- aclrtLaunchKernelWithHostArgs(numBlocks)\n";
    oss << "    kernelFunc.buffIn = " << resolvedArgs.args.buffersIn
        << " <- aclrtLaunchKernelWithHostArgs(hostArgs->buffersIn=" << rawArgs.buffersIn
        << "), checker translates only buffersIn to host address\n";
    oss << "    kernelFunc.input = 0x" << std::hex << static_cast<unsigned long long>(resolvedArgs.args.input)
        << " <- aclrtLaunchKernelWithHostArgs(hostArgs->input=0x" << static_cast<unsigned long long>(rawArgs.input)
        << "), checker translates input to global virtual address\n"
        << std::dec;
    oss << "    kernelFunc.output = 0x" << std::hex << static_cast<unsigned long long>(resolvedArgs.args.output)
        << " <- aclrtLaunchKernelWithHostArgs(hostArgs->output=0x" << static_cast<unsigned long long>(rawArgs.output)
        << "), checker translates output to global virtual address\n"
        << std::dec;
    oss << "    kernelFunc.rank = " << resolvedArgs.args.rank << " <- aclrtLaunchKernelWithHostArgs(hostArgs->rank)\n";
    oss << "    kernelFunc.sendRecvRemoteRank = " << resolvedArgs.args.sendRecvRemoteRank
        << " <- aclrtLaunchKernelWithHostArgs(hostArgs->sendRecvRemoteRank)\n";
    oss << "    kernelFunc.rankSize = " << resolvedArgs.args.rankSize
        << " <- aclrtLaunchKernelWithHostArgs(hostArgs->rankSize)\n";
    oss << "    kernelFunc.len = " << static_cast<unsigned long long>(resolvedArgs.args.len)
        << " <- aclrtLaunchKernelWithHostArgs(hostArgs->len)\n";
    oss << "    kernelFunc.dataType = " << resolvedArgs.args.dataType
        << " <- aclrtLaunchKernelWithHostArgs(hostArgs->dataType)\n";
    oss << "    kernelFunc.reduceOp = " << resolvedArgs.args.reduceOp
        << " <- aclrtLaunchKernelWithHostArgs(hostArgs->reduceOp)\n";
    oss << "    kernelFunc.root = " << resolvedArgs.args.root << " <- aclrtLaunchKernelWithHostArgs(hostArgs->root)\n";
    oss << "    kernelFunc.sliceId = " << resolvedArgs.args.tag << " <- aclrtLaunchKernelWithHostArgs(hostArgs->tag)\n";
    oss << "    kernelFunc.inputSliceStride = " << static_cast<unsigned long long>(resolvedArgs.args.inputSliceStride)
        << " <- aclrtLaunchKernelWithHostArgs(hostArgs->inputSliceStride)\n";
    oss << "    kernelFunc.outputSliceStride = " << static_cast<unsigned long long>(resolvedArgs.args.outputSliceStride)
        << " <- aclrtLaunchKernelWithHostArgs(hostArgs->outputSliceStride)\n";
    oss << "    kernelFunc.repeatNum = " << static_cast<unsigned long long>(resolvedArgs.args.repeatNum)
        << " <- aclrtLaunchKernelWithHostArgs(hostArgs->repeatNum)\n";
    oss << "    kernelFunc.inputRepeatStride = " << static_cast<unsigned long long>(resolvedArgs.args.inputRepeatStride)
        << " <- aclrtLaunchKernelWithHostArgs(hostArgs->inputRepeatStride)\n";
    oss << "    kernelFunc.outputRepeatStride = "
        << static_cast<unsigned long long>(resolvedArgs.args.outputRepeatStride)
        << " <- aclrtLaunchKernelWithHostArgs(hostArgs->outputRepeatStride)\n";
    oss << "    kernelFunc.numBlocks = " << resolvedArgs.args.numBlocks
        << " <- aclrtLaunchKernelWithHostArgs(hostArgs->numBlocks)\n";
    oss << "    kernelFunc.isOpBase = " << (resolvedArgs.args.isOpBase ? "true" : "false")
        << " <- aclrtLaunchKernelWithHostArgs(hostArgs->isOpBase)\n";
    oss << "    kernelFunc.headCountMem = " << resolvedArgs.args.headCountMem
        << " <- aclrtLaunchKernelWithHostArgs(hostArgs->headCountMem=" << rawArgs.headCountMem
        << "), checker keeps raw headCountMem pointer unchanged\n";
    oss << "    kernelFunc.tailCountMem = " << resolvedArgs.args.tailCountMem
        << " <- aclrtLaunchKernelWithHostArgs(hostArgs->tailCountMem=" << rawArgs.tailCountMem
        << "), checker keeps raw tailCountMem pointer unchanged\n";
    oss << "    kernelFunc.addOneMem = " << resolvedArgs.args.addOneMem
        << " <- aclrtLaunchKernelWithHostArgs(hostArgs->addOneMem=" << rawArgs.addOneMem
        << "), checker keeps raw addOneMem pointer unchanged\n";
    oss << "    kernelFunc.counterMemSize = " << resolvedArgs.args.counterMemSize
        << " <- aclrtLaunchKernelWithHostArgs(hostArgs->counterMemSize)\n";
    oss << "    kernelFunc.isEnableCounter = " << (resolvedArgs.args.isEnableCounter ? "true" : "false")
        << " <- aclrtLaunchKernelWithHostArgs(hostArgs->isEnableCounter)\n";
    if (resolvedArgs.args.hasExtraArgs) {
        DumpVirtualKernelExtraArgsWithSource(oss, resolvedArgs.args.extraArgs);
    } else if (resolvedArgs.args.hasExtraArgsLarge) {
        oss << "    kernelFunc.extraArgsLarge <- aclrtLaunchKernelWithHostArgs(hostArgs->extraArgsLarge), "
            << "inline large tables, rankSize=" << resolvedArgs.args.rankSize << '\n';
    } else if (resolvedArgs.args.hasTablesAddr) {
        oss << "    kernelFunc.tablesAddr = " << static_cast<const void*>(resolvedArgs.tablesHandle.hostPtr)
            << " <- aclrtLaunchKernelWithHostArgs(hostArgs->tablesAddr=0x" << std::hex
            << static_cast<unsigned long long>(resolvedArgs.args.tablesAddr) << std::dec
            << "), checker translates by-ptr tables dev addr to host address, rankSize=" << resolvedArgs.args.rankSize
            << '\n';
    } else {
        oss << "    kernelFunc.extraArgs <- not present in aclrtLaunchKernelWithHostArgs host args\n";
    }
    HCCL_VM_DEBUG("{}", oss.str());
}

struct VirtualAivLibrary {
    void* handle = nullptr;
    std::string soName{};
    std::string soPath{};
    AivEnvInitFunc envInit = nullptr;
    AivSetBlockIdxFunc setBlockIdx = nullptr;
    AivDumpTasksFunc dumpTasks = nullptr;
    AivHasRecordErrorFunc hasRecordError = nullptr;
    AivGetRecordErrorFunc getRecordError = nullptr;
};

// 统一出口：so 未导出查询符号时视为“无记录期错误”，保持对旧 so 的兼容。
static bool HasAivRecordError(const VirtualAivLibrary& lib)
{
    return lib.hasRecordError != nullptr && lib.hasRecordError();
}

static const char* GetAivRecordError(const VirtualAivLibrary& lib)
{
    return lib.getRecordError == nullptr ? "record error (detail unavailable)" : lib.getRecordError();
}

static void CloseVirtualAivLibrary(VirtualAivLibrary& lib)
{
    if (lib.handle != nullptr) {
        dlclose(lib.handle);
        lib.handle = nullptr;
    }

    lib.envInit = nullptr;
    lib.setBlockIdx = nullptr;
    lib.dumpTasks = nullptr;
    lib.hasRecordError = nullptr;
    lib.getRecordError = nullptr;
}

static VirtualAivLibrary LoadVirtualAivLibrary(const std::string& soName, const std::string& kernelName)
{
    VirtualAivLibrary lib{};
    lib.soName = soName;
    if (lib.soName.empty()) {
        HCCL_VM_ERROR("empty soName for kernel {}", kernelName.empty() ? "<empty>" : kernelName.c_str());
        return lib;
    }

    lib.soPath = GetAivLibraryPath(lib.soName, kernelName);
    if (lib.soPath.empty()) {
        return lib;
    }

    dlerror();
    lib.handle = dlopen(lib.soPath.c_str(), RTLD_NOW | RTLD_LOCAL);
    const char* dlopenErr = dlerror();
    if (lib.handle == nullptr || dlopenErr != nullptr) {
        HCCL_VM_ERROR("dlopen {} failed, err = {}", lib.soPath, dlopenErr == nullptr ? "unknown" : dlopenErr);
        CloseVirtualAivLibrary(lib);
        return lib;
    }

    dlerror();
    lib.envInit = reinterpret_cast<AivEnvInitFunc>(dlsym(lib.handle, AIV_STUB_ENV_INIT_SYMBOL));
    const char* envInitErr = dlerror();
    if (lib.envInit == nullptr || envInitErr != nullptr) {
        // 仿真 ABI 符号缺失按"该 so 无 x86 仿真"处理（调用方降级为只落任务），WARN 避免干扰。
        HCCL_VM_WARN(
            "dlsym {} from {} failed, err = {}", AIV_STUB_ENV_INIT_SYMBOL, lib.soPath,
            envInitErr == nullptr ? "unknown" : envInitErr);
        lib.envInit = nullptr;
    }

    dlerror();
    lib.setBlockIdx = reinterpret_cast<AivSetBlockIdxFunc>(dlsym(lib.handle, AIV_STUB_SET_BLOCK_IDX_SYMBOL));
    const char* setBlockIdxErr = dlerror();
    if (lib.setBlockIdx == nullptr || setBlockIdxErr != nullptr) {
        // 同上：仿真 ABI 符号缺失走降级路径，WARN 避免干扰。
        HCCL_VM_WARN(
            "dlsym {} from {} failed, err = {}", AIV_STUB_SET_BLOCK_IDX_SYMBOL, lib.soPath,
            setBlockIdxErr == nullptr ? "unknown" : setBlockIdxErr);
        lib.setBlockIdx = nullptr;
    }

    dlerror();
    lib.dumpTasks = reinterpret_cast<AivDumpTasksFunc>(dlsym(lib.handle, AIV_STUB_DUMP_TASKS_SYMBOL));
    const char* dumpTasksErr = dlerror();
    if (lib.dumpTasks == nullptr || dumpTasksErr != nullptr) {
        // dumpTasks 只影响 checker 快照产物，so 未导出时按缺省跳过处理，WARN 避免干扰。
        HCCL_VM_WARN(
            "dlsym {} from {} failed, err = {}", AIV_STUB_DUMP_TASKS_SYMBOL, lib.soPath,
            dumpTasksErr == nullptr ? "unknown" : dumpTasksErr);
        lib.dumpTasks = nullptr;
    }

    dlerror();
    lib.hasRecordError = reinterpret_cast<AivHasRecordErrorFunc>(dlsym(lib.handle, AIV_STUB_HAS_RECORD_ERROR_SYMBOL));
    const char* hasErr = dlerror();
    if (lib.hasRecordError == nullptr || hasErr != nullptr) {
        // 旧 so 未导出该符号：退化为“不拦截”，但打 WARN 说明记录期首错保护失效。
        HCCL_VM_WARN(
            "dlsym {} from {} failed, err = {}; record-error guard disabled for this so",
            AIV_STUB_HAS_RECORD_ERROR_SYMBOL, lib.soPath, hasErr == nullptr ? "unknown" : hasErr);
        lib.hasRecordError = nullptr;
    }

    dlerror();
    lib.getRecordError = reinterpret_cast<AivGetRecordErrorFunc>(dlsym(lib.handle, AIV_STUB_GET_RECORD_ERROR_SYMBOL));
    const char* getErr = dlerror();
    if (lib.getRecordError == nullptr || getErr != nullptr) {
        lib.getRecordError = nullptr;
    }

    return lib;
}

class VirtualAivLibraryManager {
public:
    static VirtualAivLibraryManager& GetInstance()
    {
        static VirtualAivLibraryManager instance;
        return instance;
    }

    VirtualAivLibraryManager(const VirtualAivLibraryManager&) = delete;
    VirtualAivLibraryManager& operator=(const VirtualAivLibraryManager&) = delete;

    // WARNING: This manager intentionally has no internal synchronization. The
    // current simulator guarantees that AIV launches are time-ordered. Add
    // synchronization here before allowing concurrent AIV launch entry.
    VirtualAivLibrary* GetOrLoad(const std::string& soName, const std::string& kernelName)
    {
        if (library_.handle == nullptr) {
            library_ = LoadVirtualAivLibrary(soName, kernelName);
        } else if (library_.soName != soName) {
            HCCL_VM_ERROR(
                "AIV library {} is already loaded; refusing to replace it with {} during one simulator lifecycle",
                library_.soName, soName);
            return nullptr;
        }
        return &library_;
    }

    ~VirtualAivLibraryManager()
    {
        // For the preloaded level2 DSO this runs at normal process shutdown, or
        // earlier if level2 itself is explicitly unloaded.
        CloseVirtualAivLibrary(library_);
    }

private:
    VirtualAivLibraryManager() = default;

    VirtualAivLibrary library_{};
};

// DB 层的 peerOffsets 容量与 kernel 布局的 rank 上限必须一致（见 operation_data_types.h 的说明）。
static_assert(
    AIV_URMA_OUTPUT_PEER_OFFSET_CAP == AivCommInfoLayout::URMA_MAX_RANK_SIZE,
    "peerOffsets capacity must match AivCommInfoLayout::URMA_MAX_RANK_SIZE");

// AIV URMA output 汇合
// output 的注册、跨 rank 汇合与校验都在本层完成（aiv_env_init 之前），结果以三个平铺数组直传 kernel：
//   · urmaPeerOutputAddrs[owner]：本 rank 该往 owner 写的地址（已含本 rank 的偏移）；
//   · urmaOwnerOutputBases[owner]：owner 的本级 output 视图基址；
//   · urmaOwnerOutputSizes[owner]：owner 的本级 output 视图大小。
namespace {
    // AIV 直驱 URMA kernel 的命名口径。proxy 侧按前缀识别本趟是否需要做 output 汇合；
    // kernel 侧（aiv_model_init.cc）另有一份同口径实现，两者改动必须同步。
    bool IsAivUrmaKernelName(const char* kernelName)
    {
        constexpr const char* URMA_KERNEL_PREFIX = "aiv_urma";
        return kernelName != nullptr && std::strncmp(kernelName, URMA_KERNEL_PREFIX, 8) == 0;
    }

    constexpr auto URMA_OUTPUT_POLL_INTERVAL = std::chrono::milliseconds(10);
    constexpr auto URMA_OUTPUT_WAIT_TIMEOUT = std::chrono::seconds(60);

    bool ReadUrmaOutputIdentity(uint64_t commId, std::string& commName, uint64_t& commHash, uint32_t& opIter)
    {
        if (!sim::runtime::GetCommunicatorIdentity(commId, commName, commHash)) {
            HCCL_VM_ERROR("failed to resolve communicator identity for URMA output, commId={}", commId);
            return false;
        }
        sim::operation::OpDetailTab detail{};
        if (sim::operation::QueryOpDetailById(sim::operation::CurrOpDetailId(), detail) != 0) {
            HCCL_VM_ERROR(
                "failed to resolve current opIter for URMA output, opDetailId={}", sim::operation::CurrOpDetailId());
            return false;
        }
        opIter = detail.opIter;
        return true;
    }

    // 记录前等待本轮全 rank 注册完成：按 (commHash, opIter, level) 轮询，直到 rankId 覆盖满 rankSize。
    bool WaitAllUrmaOutputRegistrations(
        uint64_t commHash, uint32_t opIter, uint32_t subCommRankLevel, uint32_t rankSize,
        std::vector<sim::operation::AivUrmaOutputTab>& registrations)
    {
        const auto deadline = std::chrono::steady_clock::now() + URMA_OUTPUT_WAIT_TIMEOUT;
        while (true) {
            if (sim::operation::QueryAivUrmaOutputs(commHash, opIter, subCommRankLevel, registrations) != 0) {
                return false;
            }
            std::vector<bool> seen(rankSize, false);
            bool complete = true;
            for (const auto& entry : registrations) {
                if (entry.rankId >= rankSize || seen[entry.rankId]) {
                    HCCL_VM_ERROR("invalid/duplicate URMA output rank={}, opIter={}", entry.rankId, opIter);
                    return false;
                }
                seen[entry.rankId] = true;
            }
            for (bool present : seen) {
                complete = complete && present;
            }
            if (complete) {
                return true;
            }
            if (std::chrono::steady_clock::now() >= deadline) {
                HCCL_VM_ERROR(
                    "URMA output registration timeout, opIter={}, level={}, registered={}, expected={}", opIter,
                    subCommRankLevel, registrations.size(), rankSize);
                return false;
            }
            std::this_thread::sleep_for(URMA_OUTPUT_POLL_INTERVAL);
        }
    }

    // 单行登记校验：偏移表长度、视图/基址自洽、本请求方的偏移是否落在 owner 的输出视图内。
    bool ValidateUrmaOutputRegistration(
        const sim::operation::AivUrmaOutputTab& entry, uint32_t requesterRank, uint32_t rankSize,
        uint64_t& requesterOffset)
    {
        // peerOffsetCount==0：该算法没有 per-peer 偏移（如 AllGather），交换值就是视图基址；
        if (entry.peerOffsetCount != 0U && entry.peerOffsetCount != rankSize) {
            HCCL_VM_ERROR(
                "URMA output offset count mismatch, rank={}, count={}, expected={}", entry.rankId,
                entry.peerOffsetCount, rankSize);
            return false;
        }
        // 行内自洽性检查：视图基址必须等于 op 基址加本级偏移。视图随级平移是算法行为，
        // 一旦登记口径或平移规则变了，这里会立刻报错，而不是让后续按错误地址下发。
        if (entry.outputBaseAddr > UINT64_MAX - entry.levelOutputOffset
            || entry.outputViewAddr != entry.outputBaseAddr + entry.levelOutputOffset) {
            HCCL_VM_ERROR(
                "URMA output view/base mismatch, ownerRank={}, view=0x{:x}, base=0x{:x}, levelOutputOffset=0x{:x}",
                entry.rankId, entry.outputViewAddr, entry.outputBaseAddr, entry.levelOutputOffset);
            return false;
        }
        requesterOffset = (entry.peerOffsetCount == 0U) ? 0U : entry.peerOffsets[requesterRank];
        if (requesterOffset > entry.outputViewSize || entry.outputViewAddr > UINT64_MAX - requesterOffset) {
            HCCL_VM_ERROR(
                "URMA output address overflows, ownerRank={}, requesterRank={}, offset={}", entry.rankId, requesterRank,
                requesterOffset);
            return false;
        }
        return true;
    }

    // 与 kernel 侧 InitRankDeviceIds 同一套口径：Communicator 表按 (rank_id, comm_hash, comm_id) 取 device。
    // 只用于给登记行填 deviceId（DFX），不参与汇合键。
    bool ResolveRankDeviceIds(
        const std::string& commName, uint64_t commHash, uint32_t rankSize, std::vector<uint32_t>& deviceIds)
    {
        deviceIds.assign(rankSize, UINT32_MAX);
        if (sim::IsEstimateMode()) {
            // estimate 单进程只有本 rank 一行，对端一律回环到本地 deviceKey（与 kernel 侧一致）。
            const uint32_t localDeviceKey = static_cast<uint32_t>(sim::runtime::g_cur_device_key);
            if (localDeviceKey == 0 || localDeviceKey >= UINT32_MAX) {
                HCCL_VM_ERROR("estimate URMA rank device mapping failed, local deviceKey={}", localDeviceKey);
                return false;
            }
            std::fill(deviceIds.begin(), deviceIds.end(), localDeviceKey);
            return true;
        }
        for (uint32_t rankId = 0; rankId < rankSize; ++rankId) {
            const auto rankComm = sim::runtime::Db::GetOneByPred<sim::runtime::Communicator>(HcclSim::Storage::And(
                HcclSim::Storage::Eq(&sim::runtime::Communicator::rank_id, rankId),
                HcclSim::Storage::Eq(&sim::runtime::Communicator::comm_hash, commHash),
                HcclSim::Storage::Eq(&sim::runtime::Communicator::comm_id, commName)));
            if (!rankComm.ok() || rankComm->device_id >= UINT32_MAX) {
                HCCL_VM_ERROR("failed to resolve URMA rank device, commName={}, rankId={}", commName, rankId);
                return false;
            }
            deviceIds[rankId] = static_cast<uint32_t>(rankComm->device_id);
        }
        return true;
    }

    // 与 kernel 侧 effectiveRankSize 同算法：URMA kernel 的 rankSize 入参是"本级子通信域大小"，
    // 总 rank 数取 host 写入 ChannelInfo 的那一份（两者取大）。
    uint32_t ResolveUrmaTotalRankSize(const void* buffIn, uint32_t levelRankSize)
    {
        uint32_t channelRankSize = 0;
        if (buffIn != nullptr) {
            std::memcpy(
                &channelRankSize, static_cast<const uint8_t*>(buffIn) + AivCommInfoLayout::URMA_CHANNEL_INFO_OFFSET,
                sizeof(uint32_t));
        }
        const uint32_t totalRankSize = std::max(channelRankSize, levelRankSize);
        // URMA kernel 的 rankSize 入参是本级子通信域大小，全局数在 aivCommInfo 的 ChannelInfo 里；
        // 两者不一致是正常现象（两级算法），这里把三个值都打出来便于核对。
        HCCL_VM_INFO(
            "URMA rankSize resolve: levelRankSize(args)={}, aivCommInfo.rankSize={}, total={}", levelRankSize,
            channelRankSize, totalRankSize);
        return totalRankSize;
    }

    // 记录期 URMA output 汇合：注册本 rank 行 → 等全 rank 齐 → 校验 → 预填 buffIn 的两张表。
    bool PrepareUrmaOutputs(
        uint64_t commId, uint32_t rankId, uint32_t levelRankSize, uint32_t subCommRankLevel, uint32_t dataType,
        const uint64_t* recvDispls, uint32_t recvDisplsSize, uint64_t output, uint64_t outputSize,
        uint64_t outputGlobalOffsetBase, const void* buffIn, std::vector<uint64_t>& peerOutputAddrs,
        std::vector<uint64_t>& ownerOutputBases, std::vector<uint64_t>& ownerOutputSizes)
    {
        if (buffIn == nullptr) {
            HCCL_VM_ERROR("URMA output registration requires aivCommInfo buffer, rankId={}", rankId);
            return false;
        }
        const uint32_t totalRankSize = ResolveUrmaTotalRankSize(buffIn, levelRankSize);
        if (totalRankSize == 0 || totalRankSize > AivCommInfoLayout::URMA_MAX_RANK_SIZE) {
            HCCL_VM_ERROR("invalid URMA output rankSize={}", totalRankSize);
            return false;
        }

        std::string commName;
        uint64_t commHash = 0;
        uint32_t opIter = 0;
        if (!ReadUrmaOutputIdentity(commId, commName, commHash, opIter)) {
            return false;
        }
        std::vector<uint32_t> deviceIds;
        if (!ResolveRankDeviceIds(commName, commHash, totalRankSize, deviceIds)) {
            return false;
        }

        uint32_t dataTypeSize = 0;
        if (sim::GetDataTypeSize(static_cast<HcclDataType>(dataType), dataTypeSize) != 0 || dataTypeSize == 0) {
            HCCL_VM_ERROR("invalid URMA output dataType={}", dataType);
            return false;
        }
        if (recvDispls != nullptr && recvDisplsSize < totalRankSize) {
            HCCL_VM_ERROR("URMA recvDispls array is shorter than rankSize={}, size={}", totalRankSize, recvDisplsSize);
            return false;
        }
        if (recvDispls != nullptr) {
            std::string displsText;
            for (uint32_t peerRank = 0; peerRank < totalRankSize; ++peerRank) {
                displsText += (peerRank == 0 ? "" : ", ") + std::to_string(recvDispls[peerRank]);
            }
            HCCL_VM_INFO(
                "URMA recvDispls: rankId={}, level={}, size={}, values=[{}]", rankId, subCommRankLevel, recvDisplsSize,
                displsText);
        }

        // 偏移交换：owner 的 recvDispls 决定"某个 peer 写到 owner 输出的哪个偏移"。
        // AllGather 恒 0；AllToAllV 为 recvDispls[peer] * dataTypeSize。
        std::vector<uint64_t> peerOffsets(totalRankSize, 0);
        for (uint32_t peerRank = 0; peerRank < totalRankSize; ++peerRank) {
            if (recvDispls == nullptr) {
                continue;
            }
            const uint64_t countOffset = recvDispls[peerRank];
            if (countOffset > std::numeric_limits<uint64_t>::max() / dataTypeSize) {
                HCCL_VM_ERROR(
                    "URMA output offset overflow, rank={}, peer={}, countOffset={}, dataTypeSize={}", rankId, peerRank,
                    countOffset, dataTypeSize);
                return false;
            }
            peerOffsets[peerRank] = countOffset * dataTypeSize;
        }

        // 级号参与汇合键：各级 output 视图不同，必须按级等待/按级取用。
        sim::operation::AivUrmaOutputTab registration{};
        registration.commHash = commHash;
        registration.opIter = opIter;
        registration.subCommRankLevel = subCommRankLevel;
        registration.rankId = rankId;
        registration.deviceId = deviceIds[rankId];
        // output 是本级视图基址；op 级基址由"视图 - 本级偏移"还原（偏移来自 ResolveVirtualAivBufferSizes）。
        if (output < outputGlobalOffsetBase) {
            HCCL_VM_ERROR(
                "URMA output view base underflows level output offset, rank={}, view=0x{:x}, "
                "levelOutputOffset=0x{:x}",
                rankId, output, outputGlobalOffsetBase);
            return false;
        }
        registration.outputBaseAddr = output - outputGlobalOffsetBase;
        registration.outputViewAddr = output;
        registration.outputViewSize = outputSize;
        registration.levelOutputOffset = outputGlobalOffsetBase;
        // 只有 AllToAllV 这类"owner 按 peer 预留不同偏移"的算法才存在 per-peer 偏移；
        // AllGather 的 recvDispls 为空，交换值就是视图基址本身，这里记 count=0 表示"无 per-peer 偏移"。
        registration.peerOffsetCount = (recvDispls == nullptr) ? 0U : totalRankSize;
        for (uint32_t peerRank = 0; peerRank < totalRankSize; ++peerRank) {
            registration.peerOffsets[peerRank] = peerOffsets[peerRank];
        }
        if (sim::operation::RegisterAivUrmaOutput(registration) != 0) {
            return false;
        }

        // 记录前等待本轮全 rank 注册完成。地址交换 TransValue 仍会在后续正常生成。
        std::vector<sim::operation::AivUrmaOutputTab> registrations;
        if (!WaitAllUrmaOutputRegistrations(commHash, opIter, subCommRankLevel, totalRankSize, registrations)) {
            return false;
        }

        peerOutputAddrs.assign(totalRankSize, 0);
        ownerOutputBases.assign(totalRankSize, 0);
        ownerOutputSizes.assign(totalRankSize, 0);
        for (const auto& entry : registrations) {
            uint64_t requesterOffset = 0;
            if (!ValidateUrmaOutputRegistration(entry, rankId, totalRankSize, requesterOffset)) {
                return false;
            }
            // 本 rank 该往 owner 写的地址（= owner 视图 + 本 rank 的偏移），与真机交换值同义。
            peerOutputAddrs[entry.rankId] = entry.outputViewAddr + requesterOffset;
            // owner 的本级视图基址与大小：给记录期把"写到对端 output"的地址解析成 OUTPUT 切片。
            ownerOutputBases[entry.rankId] = entry.outputViewAddr;
            ownerOutputSizes[entry.rankId] = entry.outputViewSize;
        }
        HCCL_VM_INFO(
            "URMA output prepared, rankId={}, level={}, opIter={}, ranks={}", rankId, subCommRankLevel, opIter,
            totalRankSize);
        return true;
    }
} // namespace

static aclError VirtualExecuteAivKernel(
    const std::string& kernelName, const std::string& soName, uint32_t numBlocks, const AivHostLaunchArgs& rawArgs,
    uint32_t launchIndex, uint64_t commId, uint32_t deviceId, bool& isNoop)
{
    isNoop = false;
    // The function-local singleton loads the AIV DSO on the first launch and
    // keeps it alive for all later launches in the same simulator lifecycle.
    auto* lib = VirtualAivLibraryManager::GetInstance().GetOrLoad(soName, kernelName);
    if (lib == nullptr || lib->handle == nullptr || lib->envInit == nullptr || lib->setBlockIdx == nullptr) {
        return ACL_ERROR_RT_FEATURE_NOT_SUPPORT;
    }
    if (kernelName.empty()) {
        HCCL_VM_ERROR("empty kernelName, can not virtual execute AIV kernel.");
        return ACL_ERROR_INVALID_PARAM;
    }

    dlerror();
    void* kernelSymbol = dlsym(lib->handle, kernelName.c_str());
    const char* kernelErr = dlerror();
    if (kernelSymbol == nullptr || kernelErr != nullptr) {
        // kernel 符号缺失是"该 kernel 无 x86 仿真"的常规信号（典型如自定义算子），
        // 调用方 aclrtLaunchKernelWithHostArgs 会降级为只落任务不执行，故用 WARN 避免干扰。
        HCCL_VM_WARN(
            "dlsym {} from {} failed, err = {}", kernelName, lib->soPath, kernelErr == nullptr ? "unknown" : kernelErr);
        return ACL_ERROR_RT_FEATURE_NOT_SUPPORT;
    }

    ResolvedKernelLaunchArgs resolvedArgs = PrepareResolvedKernelLaunchArgs(rawArgs);
    // 所有退出路径统一释放 buffersIn 与 by-ptr 表两个 host 视图句柄
    auto releaseAllHandles = [&resolvedArgs]() {
        ReleaseHostPtr(resolvedArgs.buffersInHandle);
        ReleaseHostPtr(resolvedArgs.tablesHandle);
    };
    // 防呆守卫：ABI 容量越界 / by-ptr 表翻译失败必须显式报错终止本次 launch，
    // 绝不带着越界布局或空表指针进 kernel（历史教训：1024p by-ptr 未识别 → 全 rank 段错误）。
    if (resolvedArgs.args.hasExtraArgs && resolvedArgs.args.rankSize > AIV_STUB_MAX_RANK_SIZE_V) {
        HCCL_VM_ERROR(
            "inline ExtraArgs ABI capacity exceeded, kernel={}, rankSize={}, max={}", kernelName,
            resolvedArgs.args.rankSize, AIV_STUB_MAX_RANK_SIZE_V);
        releaseAllHandles();
        return ACL_ERROR_INVALID_PARAM;
    }
    if (resolvedArgs.args.hasExtraArgsLarge && resolvedArgs.args.rankSize > AIV_STUB_MAX_RANK_SIZE_V_LARGE) {
        HCCL_VM_ERROR(
            "inline ExtraArgsLarge ABI capacity exceeded, kernel={}, rankSize={}, max={}", kernelName,
            resolvedArgs.args.rankSize, AIV_STUB_MAX_RANK_SIZE_V_LARGE);
        releaseAllHandles();
        return ACL_ERROR_INVALID_PARAM;
    }
    if (resolvedArgs.args.hasTablesAddr) {
        if (resolvedArgs.args.rankSize > AIV_STUB_MAX_RANK_SIZE_BY_PTR) {
            HCCL_VM_ERROR(
                "by-ptr tables ABI capacity exceeded, kernel={}, rankSize={}, max={}", kernelName,
                resolvedArgs.args.rankSize, AIV_STUB_MAX_RANK_SIZE_BY_PTR);
            releaseAllHandles();
            return ACL_ERROR_INVALID_PARAM;
        }
        if (resolvedArgs.tablesHandle.hostPtr == nullptr) {
            HCCL_VM_ERROR(
                "by-ptr tables address unavailable, kernel={}, tablesAddr dev=0x{:x}, rank={}", kernelName,
                static_cast<unsigned long long>(resolvedArgs.args.tablesAddr), resolvedArgs.args.rank);
            releaseAllHandles();
            return ACL_ERROR_INTERNAL_ERROR;
        }
        if (!IsAivByPtrTablesRangeValid(
                resolvedArgs.tablesHandle.offsetInPhyMem, resolvedArgs.tablesHandle.phyMem.size,
                resolvedArgs.args.rankSize)) {
            HCCL_VM_ERROR(
                "by-ptr tables range overflow, kernel={}, tablesAddr dev=0x{:x}, offset={}, phyMemSize={}, "
                "tableBytes={}, rankSize={}",
                kernelName, static_cast<unsigned long long>(resolvedArgs.args.tablesAddr),
                resolvedArgs.tablesHandle.offsetInPhyMem, resolvedArgs.tablesHandle.phyMem.size,
                AivByPtrTablesBytes(resolvedArgs.args.rankSize), resolvedArgs.args.rankSize);
            releaseAllHandles();
            return ACL_ERROR_INVALID_PARAM;
        }
    }
    uint64_t inputSize = 0;
    uint64_t outputSize = 0;
    uint64_t inputGlobalOffsetBase = 0;
    uint64_t outputGlobalOffsetBase = 0;
    uint64_t cclBufferSize = 0;
    uint64_t aivCommInfoSize = 0;
    if (ResolveVirtualAivBufferSizes(
            kernelName, resolvedArgs, commId, deviceId, inputSize, outputSize, inputGlobalOffsetBase,
            outputGlobalOffsetBase, cclBufferSize, aivCommInfoSize)) {
        // 三种 buffer 任一 size=0（等同 count=0 空算子）：已在 ResolveVirtualAivBufferSizes 内打出警告；isNoop=true
        // 通知调用方跳过 insert task。
        releaseAllHandles();
        isNoop = true;
        return ACL_SUCCESS;
    }
    DumpVirtualKernelFuncArgs(kernelName, numBlocks, rawArgs, resolvedArgs);
    if (inputSize == INVALID_MEMORY_LAYOUT_SIZE || outputSize == INVALID_MEMORY_LAYOUT_SIZE
        || cclBufferSize == INVALID_MEMORY_LAYOUT_SIZE) {
        HCCL_VM_ERROR("failed to resolve opMemInfo size for kernel {}, rank={}", kernelName, resolvedArgs.args.rank);
        releaseAllHandles();
        return ACL_ERROR_INVALID_PARAM;
    }
    AivSim::AivOpParam curOpParam{};
    curOpParam.dataType = resolvedArgs.args.dataType;
    curOpParam.len = resolvedArgs.args.len;
    curOpParam.reduceOp = resolvedArgs.args.reduceOp;
    curOpParam.root = resolvedArgs.args.root;
    curOpParam.sliceId = resolvedArgs.args.tag;
    curOpParam.inputStride = resolvedArgs.args.inputSliceStride;
    curOpParam.outputStride = resolvedArgs.args.outputSliceStride;
    curOpParam.subCommRankLevel = resolvedArgs.args.subCommRankLevel;
    curOpParam.level0ChannelNumPerRank = resolvedArgs.args.level0ChannelNumPerRank;
    if (resolvedArgs.args.hasExtraArgs) {
        curOpParam.recvDispls = resolvedArgs.args.extraArgs.recvDispls;
        curOpParam.recvDisplsSize = AIV_STUB_MAX_RANK_SIZE_V;
    } else if (resolvedArgs.args.hasExtraArgsLarge) {
        curOpParam.recvDispls = resolvedArgs.args.extraArgsLarge.recvDispls;
        curOpParam.recvDisplsSize = AIV_STUB_MAX_RANK_SIZE_V_LARGE;
    } else if (resolvedArgs.args.hasTablesAddr && resolvedArgs.tablesHandle.hostPtr != nullptr) {
        // by-ptr 四段表 [sendCounts][sendDispls][recvCounts][recvDispls]，每段 rankSize × u64；
        // HCCL AllToAllV（含 URMA）当前为单级算法，host 固定 subCommRankLevel=0，DSO 同样按 launch
        // rankSize 计算段宽；recvDispls 段起点 = 表基址 + 3 × rankSize 个元素。
        curOpParam.recvDispls = reinterpret_cast<const uint64_t*>(resolvedArgs.tablesHandle.hostPtr)
                                + AivByPtrRecvDisplsElemOffset(resolvedArgs.args.rankSize);
        curOpParam.recvDisplsSize = resolvedArgs.args.rankSize;
    }
    size_t kernelNameCopyLen = kernelName.size();
    if (kernelNameCopyLen >= AivSim::AIV_OP_KERNEL_NAME_MAX_LEN) {
        kernelNameCopyLen = AivSim::AIV_OP_KERNEL_NAME_MAX_LEN - 1;
    }
    std::memcpy(curOpParam.kernelName, kernelName.data(), kernelNameCopyLen);
    curOpParam.kernelName[kernelNameCopyLen] = '\0';
    HCCL_VM_DEBUG(
        "aiv_env_init and curOp:\n"
        "  rank = {}\n"
        "  blockNum = {}\n"
        "  buffIn = {:p}\n"
        "  rankSize = {}\n"
        "  input = 0x{:x}\n"
        "  inputSize = {}\n"
        "  output = 0x{:x}\n"
        "  outputSize = {}\n"
        "  inputGlobalOffsetBase = {}\n"
        "  outputGlobalOffsetBase = {}\n"
        "  cclBufferSize = {}\n"
        "  aivCommInfoSize = {}\n"
        "  curOp.dataType = {}\n"
        "  curOp.len = {}\n"
        "  curOp.reduceOp = {}\n"
        "  curOp.root = {}\n"
        "  curOp.sliceId = {}\n"
        "  curOp.inputStride = {}\n"
        "  curOp.outputStride = {}\n"
        "  curOp.kernelName = {}",
        resolvedArgs.args.rank, numBlocks, resolvedArgs.args.buffersIn, resolvedArgs.args.rankSize,
        static_cast<unsigned long long>(resolvedArgs.args.input), static_cast<unsigned long long>(inputSize),
        static_cast<unsigned long long>(resolvedArgs.args.output), static_cast<unsigned long long>(outputSize),
        static_cast<unsigned long long>(inputGlobalOffsetBase), static_cast<unsigned long long>(outputGlobalOffsetBase),
        static_cast<unsigned long long>(cclBufferSize), static_cast<unsigned long long>(aivCommInfoSize),
        curOpParam.dataType, static_cast<unsigned long long>(curOpParam.len), curOpParam.reduceOp, curOpParam.root,
        curOpParam.sliceId, static_cast<unsigned long long>(curOpParam.inputStride),
        static_cast<unsigned long long>(curOpParam.outputStride), curOpParam.kernelName);
    // URMA：output 的注册/汇合/校验与 buffIn 预填必须在 env_init 之前完成
    // （kernel 侧要在 aiv_env_init 里解析地址槽与视图表）。
    std::vector<uint64_t> urmaPeerOutputAddrs;
    std::vector<uint64_t> urmaOwnerOutputBases;
    std::vector<uint64_t> urmaOwnerOutputSizes;
    if (IsAivUrmaKernelName(curOpParam.kernelName)) {
        uint8_t* aivCommInfo = const_cast<uint8_t*>(static_cast<const uint8_t*>(resolvedArgs.args.buffersIn));
        if (!PrepareUrmaOutputs(
                commId, resolvedArgs.args.rank, resolvedArgs.args.rankSize, curOpParam.subCommRankLevel,
                curOpParam.dataType, curOpParam.recvDispls, curOpParam.recvDisplsSize, resolvedArgs.args.output,
                outputSize, outputGlobalOffsetBase, aivCommInfo, urmaPeerOutputAddrs, urmaOwnerOutputBases,
                urmaOwnerOutputSizes)) {
            HCCL_VM_ERROR("AIV URMA output preparation failed, kernel={}, rank={}", kernelName, resolvedArgs.args.rank);
            releaseAllHandles();
            return ACL_ERROR_INTERNAL_ERROR;
        }
    }

    const bool envInitSuccess = lib->envInit(
        commId, resolvedArgs.args.rank, numBlocks, resolvedArgs.args.buffersIn, resolvedArgs.args.rankSize,
        resolvedArgs.args.input, inputSize, resolvedArgs.args.output, outputSize, inputGlobalOffsetBase,
        outputGlobalOffsetBase, cclBufferSize, aivCommInfoSize, curOpParam, urmaPeerOutputAddrs.data(),
        urmaOwnerOutputBases.data(), urmaOwnerOutputSizes.data(), static_cast<uint32_t>(urmaPeerOutputAddrs.size()));
    if (!envInitSuccess) {
        HCCL_VM_ERROR(
            "AIV environment initialization failed, kernel={}, rank={}, blockNum={}", kernelName,
            resolvedArgs.args.rank, numBlocks);
        releaseAllHandles();
        return ACL_ERROR_INTERNAL_ERROR;
    }

    if (numBlocks == 0) {
        HCCL_VM_DEBUG("numBlocks is 0, skip kernel invocation.");
        releaseAllHandles();
        return ACL_SUCCESS;
    }

    for (uint32_t blockIdx = 0; blockIdx < numBlocks; ++blockIdx) {
        HCCL_VM_DEBUG(
            "launch kernel {}, blockIdx={} <- "
            "aclrtLaunchKernelWithHostArgs(numBlocks) loop index; shared kernelFunc args are printed above",
            kernelName, blockIdx);
        lib->setBlockIdx(static_cast<int64_t>(blockIdx));
        if (resolvedArgs.args.hasTablesAddr) {
            // 混合传参（*_by_ptr_*）：尾参传翻译后的四段表 host 地址（设备侧 GM_ADDR tablesAddr）
            auto kernelFunc = reinterpret_cast<AivByPtrOpKernelFunc>(kernelSymbol);
            kernelFunc(
                const_cast<uint8_t*>(static_cast<const uint8_t*>(resolvedArgs.args.buffersIn)), resolvedArgs.args.input,
                resolvedArgs.args.output, resolvedArgs.args.rank, resolvedArgs.args.sendRecvRemoteRank,
                resolvedArgs.args.rankSize, resolvedArgs.args.len, resolvedArgs.args.dataType,
                resolvedArgs.args.reduceOp, resolvedArgs.args.root, resolvedArgs.args.tag,
                resolvedArgs.args.inputSliceStride, resolvedArgs.args.outputSliceStride, resolvedArgs.args.repeatNum,
                resolvedArgs.args.inputRepeatStride, resolvedArgs.args.outputRepeatStride, resolvedArgs.args.numBlocks,
                resolvedArgs.args.isOpBase,
                const_cast<uint8_t*>(static_cast<const uint8_t*>(resolvedArgs.args.headCountMem)),
                const_cast<uint8_t*>(static_cast<const uint8_t*>(resolvedArgs.args.tailCountMem)),
                const_cast<uint8_t*>(static_cast<const uint8_t*>(resolvedArgs.args.addOneMem)),
                resolvedArgs.args.counterMemSize, resolvedArgs.args.isEnableCounter, resolvedArgs.args.isWrite,
                resolvedArgs.args.subCommRankLevel, resolvedArgs.args.level0ChannelNumPerRank,
                const_cast<uint8_t*>(resolvedArgs.tablesHandle.hostPtr));
        } else if (resolvedArgs.args.hasExtraArgsLarge) {
            // 内联大表（256 < rankSize <= 768）：尾参值传 ExtraArgsLarge
            auto kernelFunc = reinterpret_cast<AivExtraLargeOpKernelFunc>(kernelSymbol);
            kernelFunc(
                const_cast<uint8_t*>(static_cast<const uint8_t*>(resolvedArgs.args.buffersIn)), resolvedArgs.args.input,
                resolvedArgs.args.output, resolvedArgs.args.rank, resolvedArgs.args.sendRecvRemoteRank,
                resolvedArgs.args.rankSize, resolvedArgs.args.len, resolvedArgs.args.dataType,
                resolvedArgs.args.reduceOp, resolvedArgs.args.root, resolvedArgs.args.tag,
                resolvedArgs.args.inputSliceStride, resolvedArgs.args.outputSliceStride, resolvedArgs.args.repeatNum,
                resolvedArgs.args.inputRepeatStride, resolvedArgs.args.outputRepeatStride, resolvedArgs.args.numBlocks,
                resolvedArgs.args.isOpBase,
                const_cast<uint8_t*>(static_cast<const uint8_t*>(resolvedArgs.args.headCountMem)),
                const_cast<uint8_t*>(static_cast<const uint8_t*>(resolvedArgs.args.tailCountMem)),
                const_cast<uint8_t*>(static_cast<const uint8_t*>(resolvedArgs.args.addOneMem)),
                resolvedArgs.args.counterMemSize, resolvedArgs.args.isEnableCounter, resolvedArgs.args.isWrite,
                resolvedArgs.args.subCommRankLevel, resolvedArgs.args.level0ChannelNumPerRank,
                resolvedArgs.args.extraArgsLarge);
        } else if (resolvedArgs.args.hasExtraArgs) {
            auto kernelFunc = reinterpret_cast<AivExtraOpKernelFunc>(kernelSymbol);
            kernelFunc(
                const_cast<uint8_t*>(static_cast<const uint8_t*>(resolvedArgs.args.buffersIn)), resolvedArgs.args.input,
                resolvedArgs.args.output, resolvedArgs.args.rank, resolvedArgs.args.sendRecvRemoteRank,
                resolvedArgs.args.rankSize, resolvedArgs.args.len, resolvedArgs.args.dataType,
                resolvedArgs.args.reduceOp, resolvedArgs.args.root, resolvedArgs.args.tag,
                resolvedArgs.args.inputSliceStride, resolvedArgs.args.outputSliceStride, resolvedArgs.args.repeatNum,
                resolvedArgs.args.inputRepeatStride, resolvedArgs.args.outputRepeatStride, resolvedArgs.args.numBlocks,
                resolvedArgs.args.isOpBase,
                const_cast<uint8_t*>(static_cast<const uint8_t*>(resolvedArgs.args.headCountMem)),
                const_cast<uint8_t*>(static_cast<const uint8_t*>(resolvedArgs.args.tailCountMem)),
                const_cast<uint8_t*>(static_cast<const uint8_t*>(resolvedArgs.args.addOneMem)),
                resolvedArgs.args.counterMemSize, resolvedArgs.args.isEnableCounter, resolvedArgs.args.isWrite,
                resolvedArgs.args.subCommRankLevel, resolvedArgs.args.level0ChannelNumPerRank,
                resolvedArgs.args.extraArgs);
        } else {
            auto kernelFunc = reinterpret_cast<AivOpKernelFunc>(kernelSymbol);
            kernelFunc(
                const_cast<uint8_t*>(static_cast<const uint8_t*>(resolvedArgs.args.buffersIn)), resolvedArgs.args.input,
                resolvedArgs.args.output, resolvedArgs.args.rank, resolvedArgs.args.sendRecvRemoteRank,
                resolvedArgs.args.rankSize, resolvedArgs.args.len, resolvedArgs.args.dataType,
                resolvedArgs.args.reduceOp, resolvedArgs.args.root, resolvedArgs.args.tag,
                resolvedArgs.args.inputSliceStride, resolvedArgs.args.outputSliceStride, resolvedArgs.args.repeatNum,
                resolvedArgs.args.inputRepeatStride, resolvedArgs.args.outputRepeatStride, resolvedArgs.args.numBlocks,
                resolvedArgs.args.isOpBase,
                const_cast<uint8_t*>(static_cast<const uint8_t*>(resolvedArgs.args.headCountMem)),
                const_cast<uint8_t*>(static_cast<const uint8_t*>(resolvedArgs.args.tailCountMem)),
                const_cast<uint8_t*>(static_cast<const uint8_t*>(resolvedArgs.args.addOneMem)),
                resolvedArgs.args.counterMemSize, resolvedArgs.args.isEnableCounter, resolvedArgs.args.isWrite,
                resolvedArgs.args.subCommRankLevel, resolvedArgs.args.level0ChannelNumPerRank);
        }
        // 每个 block 后立刻检查：任务是在 host CPU 上“假装执行”的，出错不会 Trap，
        // 只会少生成任务；越早中止，越不会把错误扩散到后续 block。
        if (HasAivRecordError(*lib)) {
            HCCL_VM_ERROR(
                "stop AIV launch on record error, kernel={}, blockIdx={}, reason={}", kernelName, blockIdx,
                GetAivRecordError(*lib));
            releaseAllHandles();
            return ACL_ERROR_INTERNAL_ERROR;
        }
    }
    // 落盘前再检查一次：防止“全部 block 都跑完但中途某步失败”时仍产出残缺快照。
    if (HasAivRecordError(*lib)) {
        HCCL_VM_ERROR("reject AIV snapshot on record error, kernel={}, reason={}", kernelName, GetAivRecordError(*lib));
        releaseAllHandles();
        return ACL_ERROR_INTERNAL_ERROR;
    }
    if (lib->dumpTasks != nullptr) {
        lib->dumpTasks(launchIndex);
    }
    // 落盘自身也可能失败（写文件/序列化），dump 之后再查一次。
    if (HasAivRecordError(*lib)) {
        HCCL_VM_ERROR("AIV snapshot dump reported failure, kernel={}, reason={}", kernelName, GetAivRecordError(*lib));
        releaseAllHandles();
        return ACL_ERROR_INTERNAL_ERROR;
    }

    releaseAllHandles();
    return ACL_SUCCESS;
}

HcclResult ExecuteKernelLaunch(const AivOpArgs& opArgs)
{
    HCCL_VM_DEBUG(
        "called with parameters:\n"
        "  cmdType = {}\n"
        "  comm = {}\n"
        "  hcclComm = {:p}\n"
        "  numBlocks = {}\n"
        "  stream = {:p}\n"
        "  beginTime = {}\n"
        "  counter.headCountMem = 0x{:x}\n"
        "  counter.tailCountMem = 0x{:x}\n"
        "  counter.addOneMem = 0x{:x}\n"
        "  counter.memSize = {}\n"
        "  counter.isEnableCounter = {}\n"
        "  input = 0x{:x}\n"
        "  output = 0x{:x}\n"
        "  rank = {}\n"
        "  sendRecvRemoteRank = {}\n"
        "  rankSize = {}\n"
        "  count = {}\n"
        "  dataType = {}\n"
        "  op = {}\n"
        "  root = {}\n"
        "  sliceId = {}\n"
        "  inputSliceStride = {}\n"
        "  outputSliceStride = {}\n"
        "  repeatNum = {}\n"
        "  inputRepeatStride = {}\n"
        "  outputRepeatStride = {}\n"
        "  isOpBase = {}\n"
        "  argsType = {}\n"
        "  buffersIn(base aivCommInfoPtr, raw pointer only; parsed results below) = {:p}",
        static_cast<int>(opArgs.cmdType), opArgs.comm, opArgs.hcclComm, opArgs.numBlocks, opArgs.stream,
        static_cast<unsigned long long>(opArgs.beginTime), static_cast<unsigned long long>(opArgs.counter.headCountMem),
        static_cast<unsigned long long>(opArgs.counter.tailCountMem),
        static_cast<unsigned long long>(opArgs.counter.addOneMem), opArgs.counter.memSize,
        static_cast<int>(opArgs.counter.isEnableCounter), static_cast<unsigned long long>(opArgs.input),
        static_cast<unsigned long long>(opArgs.output), opArgs.rank, opArgs.sendRecvRemoteRank, opArgs.rankSize,
        static_cast<unsigned long long>(opArgs.count), static_cast<int>(opArgs.dataType), static_cast<int>(opArgs.op),
        opArgs.root, opArgs.sliceId, static_cast<unsigned long long>(opArgs.inputSliceStride),
        static_cast<unsigned long long>(opArgs.outputSliceStride), static_cast<unsigned long long>(opArgs.repeatNum),
        static_cast<unsigned long long>(opArgs.inputRepeatStride),
        static_cast<unsigned long long>(opArgs.outputRepeatStride), static_cast<int>(opArgs.isOpBase),
        static_cast<int>(opArgs.argsType), opArgs.buffersIn);
    if (IsAivExtraArgsCmdType(opArgs.cmdType)) {
        DumpAivExtraArgs(opArgs.extraArgs);
    } else {
        HCCL_VM_DEBUG("extraArgs are not used for cmdType={}.", static_cast<int>(opArgs.cmdType));
    }
    DumpAivTopo(opArgs.topo_);
    DumpBuffersInParsedDeviceView(opArgs.buffersIn, opArgs.rankSize, opArgs.numBlocks);

    using ExecuteKernelLaunchFunc = HcclResult (*)(const AivOpArgs&);
    constexpr const char* executeKernelLaunchSymbol = "_ZN8ops_hccl19ExecuteKernelLaunchERKNS_9AivOpArgsE";

    // RTLD_NEXT 无法穿透 torch_npu 等场景中以 RTLD_LOCAL 方式加载的真实 HCCL 库链,
    // 失败时按 SONAME 显式加载 libhccl.so (导出 ops_hccl::ExecuteKernelLaunch) 后重试.
    auto executeKernelLaunchFunc = reinterpret_cast<ExecuteKernelLaunchFunc>(
        sim::DlsymRealWithFallback(executeKernelLaunchSymbol, "libhccl.so"));
    if (executeKernelLaunchFunc == nullptr) {
        return HcclResult::HCCL_E_NOT_SUPPORT;
    }

    if (sim::runtime::g_cur_comm_key == 0) {
        HCCL_VM_ERROR("has no current communicator ID");
        return HcclResult::HCCL_E_PARA;
    }

    HcclResult ret = executeKernelLaunchFunc(opArgs);
    HCCL_VM_INFO("returned {}", static_cast<int>(ret));
    return ret;
}
} // namespace ops_hccl

// aclrtLaunchKernelWithHostArgs 的下发方分类（按注册来源）：
//   AICPU       json 注册的算法内核（soName 非空，如 libccl_kernel.so libhccl_aicpu_kernel.so）
//   AIV         .o 内嵌内核（soName 为空或无注册信息）
//   HOST_DPU    libccl_dpu.so 的 DPU 内核
enum class HostArgsLaunchKind { AICPU, AIV, HOST_DPU };

// 注册来源判定：json 注册（soName 非空）为 AICPU/DPU；其余（含无注册信息）为 AIV
static HostArgsLaunchKind ClassifyHostArgsLaunch(const sim::FuncHandle* funcView)
{
    if (funcView == nullptr) {
        return HostArgsLaunchKind::AIV;
    }
    if (funcView->soName == DPU_KERNEL_SO) {
        return HostArgsLaunchKind::HOST_DPU;
    }
    if (!funcView->soName.empty()) {
        return HostArgsLaunchKind::AICPU;
    }
    return HostArgsLaunchKind::AIV;
}

// 自定义算子（如 hccl 自定义 AIV 算子 example）绕过 level0 集合算子入口、直接
// aclrtLaunchKernelWithHostArgs 下发 kernel，全程没有 op 上下文（g_cur_comm_key==0）。
// 本函数按当前 deviceKey 反查本进程 Communicator 表补齐 commId/rankId，
// 使 AIV_GRAPH 任务仍能挂到通信域下落库；集合算子路径（上下文非 0）不经过这里。
// 参数 deviceKey：当前 rank 的 device 主键（sim::runtime::GetCurrDeviceKey()）；
// 参数 deviceId：当前 device Id（sim::runtime::GetCurrDeviceId()），用于正查 rankId；
// 出参 commId/rankId：反查 + 正查成功后填充，供任务元数据使用；
// 返回：true=上下文补齐成功；false=查不到匹配通信域，调用方维持原报错路径。
static bool TryFallbackCommContextByDevice(uint32_t deviceKey, uint32_t deviceId, uint64_t& commId, uint32_t& rankId)
{
    const auto comm = sim::runtime::Db::GetOneByPred<sim::runtime::Communicator>(
        HcclSim::Storage::Eq(&sim::runtime::Communicator::device_id, deviceKey));
    if (!comm.ok()) {
        HCCL_VM_WARN("fallback comm lookup failed: no Communicator row for deviceKey={}", deviceKey);
        return false;
    }
    if (!sim::runtime::GetCommRankByDeviceId(comm.value->id, deviceId, rankId)) {
        HCCL_VM_WARN("fallback comm lookup failed: commId={} has no member on deviceId={}", comm.value->id, deviceId);
        return false;
    }
    commId = comm.value->id;
    return true;
}

static aclError LaunchAiv(
    const std::string& kernelName, const std::string& soName, uint32_t numBlocks,
    const ops_hccl::AivHostLaunchArgs& parsedHostArgs, aclrtStream stream)
{
    // 模拟AIV核函数执行, 然后插入Task
    HcclTaskMetaData taskMetaData{};
    taskMetaData.taskType = HccLTaskMetaType::AIV_GRAPH;
    taskMetaData.profInfo = HcclTaskProfInfo(
        ProfTaskParamType::TASK_AIV, ProfLinkType::UNKNOWN, ProfTransportType::UNKNOWN); // AIV kernel 无链路维度
    taskMetaData.deviceId = static_cast<uint32_t>(sim::runtime::GetCurrDeviceId());
    taskMetaData.commId = sim::runtime::g_cur_comm_key;
    if (taskMetaData.commId == 0) {
        // 自定义算子直 launch 场景无 op 上下文，按 device 反查通信域兜底补 commId/rankId；
        // 仍查不到则由下方统一报错，不静默放行。
        const uint32_t devKey = static_cast<uint32_t>(sim::runtime::GetCurrDeviceKey());
        uint64_t fallbackComm = 0;
        uint32_t fallbackRank = 0;
        if (TryFallbackCommContextByDevice(devKey, taskMetaData.deviceId, fallbackComm, fallbackRank)) {
            taskMetaData.commId = fallbackComm;
            taskMetaData.rankId = fallbackRank;
        }
    }
    if (taskMetaData.commId == 0
        || !sim::runtime::GetCommRankByDeviceId(
            taskMetaData.commId, static_cast<uint32_t>(taskMetaData.deviceId), taskMetaData.rankId)) {
        HCCL_VM_ERROR("AIV task has no valid communicator, deviceId={}", taskMetaData.deviceId);
        return ACL_ERROR_INVALID_PARAM;
    }
    taskMetaData.jettyId = 0;
    taskMetaData.streamId = reinterpret_cast<uint64_t>(stream);
    const uint32_t launchIndex = NextAivLaunchIndex(taskMetaData.deviceId);
    taskMetaData.taskData.aiv.launchIdx = launchIndex;

    bool isNoop = false; // 处理算子入口数据量为0的场景
    aclError ret = ops_hccl::VirtualExecuteAivKernel(
        kernelName, soName, numBlocks, parsedHostArgs, launchIndex, taskMetaData.commId,
        static_cast<uint32_t>(sim::runtime::g_cur_device_key), isNoop);
    if (ret == ACL_ERROR_RT_FEATURE_NOT_SUPPORT) {
        // 该 kernel 无 x86 仿真（stub so 缺仿真 ABI 符号或 kernel 符号未导出，典型如自定义算子）：
        // 降级为只落 AIV_GRAPH 任务、跳过虚拟执行，level1 任务落库不受影响。
        // 内置 kernel 的 stub so 齐全不会进入此分支。
        HCCL_VM_WARN(
            "AIV kernel {} has no x86 simulation (stub missing), record task only, deviceId={}, launchIndex={}",
            kernelName, taskMetaData.deviceId, launchIndex);
    } else if (ret != ACL_SUCCESS) {
        HCCL_VM_INFO("VirtualExecuteAivKernel failed, ret = {}", static_cast<int>(ret));
        return ACL_ERROR_INTERNAL_ERROR;
    }
    if (isNoop) {
        HCCL_VM_WARN(
            "AIV kernel {} is a no-op (zero-size buffer), skip task insert, deviceId={}, launchIndex={}", kernelName,
            taskMetaData.deviceId, launchIndex);
        return ACL_SUCCESS;
    }

    uint32_t unusedIndex = 0;
    auto insertRet = InsertTaskToCollection(&taskMetaData, &unusedIndex);
    if (insertRet != HcclSim::HcclVmResult::HCCL_SIM_SUCCESS) {
        HCCL_VM_ERROR(
            "failed to insert AIV launch task, ret={}, deviceId={}", static_cast<uint32_t>(insertRet),
            taskMetaData.deviceId);
        return ACL_ERROR_INTERNAL_ERROR;
    }
    HCCL_VM_INFO(
        "AIV launch task inserted, deviceId={}, launchIndex={}, streamId={}", taskMetaData.deviceId, launchIndex,
        taskMetaData.streamId);

    return ACL_SUCCESS;
}

extern "C" aclError aclrtLaunchKernelWithHostArgs(
    aclrtFuncHandle funcHandle, uint32_t numBlocks, aclrtStream stream, aclrtLaunchKernelCfg* cfg, void* hostArgs,
    size_t argsSize, aclrtPlaceHolderInfo* placeHolderArray, size_t placeHolderNum)
{
    HCCL_VM_DEBUG(
        "called with parameters:\n"
        "  funcHandle = {:p}\n"
        "  numBlocks = {}\n"
        "  stream = {:p}\n"
        "  hostArgs = {:p}\n"
        "  argsSize = {}\n"
        "  placeHolderArray = {:p}\n"
        "  placeHolderNum = {}",
        funcHandle, numBlocks, stream, hostArgs, argsSize, static_cast<const void*>(placeHolderArray), placeHolderNum);

    if (funcHandle == nullptr) {
        HCCL_VM_WARN(
            "invalid parameters: funcHandle={:p}, stream={:p}, hostArgs={:p}, argsSize={}", funcHandle, stream,
            hostArgs, argsSize);
        return ACL_SUCCESS;
    }

    // 只有加载时确认了入口和计算类型的函数才进行数值模拟。模型保存解码后的搬运任务，
    // 或后续通信路径复制出的名称和参数，不保留可能在重放前卸载的函数句柄。
    const auto* funcView = static_cast<const sim::FuncHandle*>(funcHandle);
    if (funcView->copy.kernel != sim::ComputeCopyKernel::Unknown) {
        return sim::ComputeCopyLaunch(
            funcView->copy, *funcView->entry, numBlocks, stream, hostArgs, argsSize, placeHolderArray, placeHolderNum);
    }

    const HostArgsLaunchKind kind = ClassifyHostArgsLaunch(funcView);

    // HostDPU 和 AICPU 下发的 kernel 在此提前返回
    if (kind == HostArgsLaunchKind::HOST_DPU) {
        LaunchAicpuDpuKernel(funcHandle, stream, hostArgs, argsSize);
        return ACL_SUCCESS;
    }
    if (kind == HostArgsLaunchKind::AICPU) {
        if (DeferOrLaunchAicpu(*funcView, stream, hostArgs, argsSize) != 0) {
            return ACL_ERROR_INTERNAL_ERROR;
        }
        return ACL_SUCCESS;
    }

    // AIV 落到下方解析/虚拟执行路径
    ops_hccl::DumpLaunchKernelCfg(cfg);
    ops_hccl::DumpPlaceHolderArray(placeHolderArray, placeHolderNum);

    const std::string kernelName = funcView->kernelName;
    // 普通计算内核（如 Fill）也走 HostArgs，没有 HCCL 的参数布局和核数限制。
    // 此处仅对通信入口继续解析；ACLGraph 的原始 AIV 仍交给模型按轮次下发。
    if (kernelName.rfind("aiv_", 0) != 0 && kernelName.rfind("sk_", 0) != 0
        && kernelName.rfind("te_superkernel", 0) != 0) {
        if (kernelName.find("static_kernel_TensorMove_") == 0) {
            HCCL_VM_WARN(
                "unsupported static TensorMove {} size={} placeholders={}", kernelName, argsSize, placeHolderNum);
        }
        HCCL_VM_DEBUG("skip non-communication kernel {}", kernelName);
        return ACL_SUCCESS;
    }
    if (!HCCL_VM_CHECK_AIV_CORE_CAPACITY(numBlocks)) {
        return ACL_ERROR_RT_OVER_LIMIT;
    }

    ops_hccl::AivHostLaunchArgs parsedHostArgs{};
    if (!ops_hccl::ParseAivHostLaunchArgs(hostArgs, argsSize, kernelName, parsedHostArgs)) {
        return ACL_ERROR_INVALID_PARAM;
    }
    ops_hccl::DumpHostLaunchArgs(&parsedHostArgs, argsSize);

    const std::string soName = ops_hccl::AIV_STUB_SO_NAME;
    HCCL_VM_INFO("resolved kernelName = {}, soName = {}", kernelName, soName);

    const auto id = reinterpret_cast<uint64_t>(stream);
    if (graph::ShouldDeferTaskToModel(id)) {
        return graph::AddTaskToModel(
                   id,
                   [=] {
                       return LaunchAiv(kernelName, soName, numBlocks, parsedHostArgs, stream) == ACL_SUCCESS;
                   }) ?
                   ACL_SUCCESS :
                   ACL_ERROR_INTERNAL_ERROR;
    }
    return LaunchAiv(kernelName, soName, numBlocks, parsedHostArgs, stream);
}
// ===== AIV 虚拟内核支持范围结束 =====
