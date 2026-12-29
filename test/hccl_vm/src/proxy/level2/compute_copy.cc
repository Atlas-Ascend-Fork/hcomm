/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#define HCCL_VM_MODULE "COMPUTE_COPY"
#include "compute_copy.h"
#include <cstring>
#include <endian.h>
#include <string_view>
#include "sim_log.h"

namespace sim {
namespace {
    // 从已校验长度的参数区按字节偏移取值，避免非对齐访问。
    template <class T>
    T ComputeCopyRead(const uint8_t* base, size_t offset)
    {
        T value;
        std::memcpy(&value, base + offset, sizeof(T));
        return value;
    }

    // Ascend 950 的 OPP 配置按输入输出类型和格式选取二进制。这里只接收同类型 ND 变体，
    // 依据 kernel/ascend950 下各文件的 supportInfo，排除 ForeachCast 和打包的 4 位类型。
    ComputeCopyType IdentifyDynamicCopy(std::string_view name)
    {
        constexpr std::string_view mode = "_high_performance";
        auto split = name.rfind('_');
        if (split == std::string_view::npos || split < mode.size()
            || name.substr(split - mode.size(), mode.size()) != mode) {
            return {};
        }
        // 白名单只覆盖带十进制后缀的高性能变体。实际入口已由加载器确定，可被 TLV 14 覆盖。
        if (split + 1 == name.size() || name.find_last_not_of("0123456789") != split) {
            return {};
        }
        const auto stem = name.substr(0, split - mode.size());
        static constexpr struct {
            std::string_view name;
            ComputeCopyType type;
        } variants[] = {
            {"TensorMove_1d2fd313763487259859439d7e9b41cf", {ComputeCopyKernel::TensorMove, 8}},   // int64
            {"TensorMove_2060cf8d69781f9a7462e2f67555909f", {ComputeCopyKernel::TensorMove, 1}},   // int8
            {"TensorMove_5c5e58e043224cccf51a06108010ae13", {ComputeCopyKernel::TensorMove, 4}},   // float32
            {"TensorMove_d2db1a80c523e7e59a032c95969880af", {ComputeCopyKernel::TensorMove, 2}},   // float16
            {"ForeachCopy_167d5cc684f04ce6aab527b81535dc79", {ComputeCopyKernel::ForeachCopy, 1}}, // bool
            {"ForeachCopy_1934a9f794385455e2923ed71bee73ec", {ComputeCopyKernel::ForeachCopy, 4}}, // float32
            {"ForeachCopy_1a986c74711d379a5b0fe09904f9190d", {ComputeCopyKernel::ForeachCopy, 2}}, // bfloat16
            {"ForeachCopy_239fa0aee897b2a5b018e6dbda303fa1", {ComputeCopyKernel::ForeachCopy, 2}}, // uint16
            {"ForeachCopy_443b955361d756daf1495e40c8dfee0b", {ComputeCopyKernel::ForeachCopy, 8}}, // int64
            {"ForeachCopy_58692b18bdab30aab0c92b691b360b40", {ComputeCopyKernel::ForeachCopy, 2}}, // float16
            {"ForeachCopy_76144a93c69ec3c7d4ad5c630f9655d9", {ComputeCopyKernel::ForeachCopy, 4}}, // int32
            {"ForeachCopy_85da23c7c4f679e41ca80bc18f8c14d8", {ComputeCopyKernel::ForeachCopy, 1}}, // int8
            {"ForeachCopy_cd647e35c978264ca913b4df5454e460", {ComputeCopyKernel::ForeachCopy, 2}}, // int16
            {"ForeachCopy_cf7bc559888ac7530dc1e3ebb0fcdcd5", {ComputeCopyKernel::ForeachCopy, 1}}, // uint8
            {"ForeachCopy_d352cc839cc9cf38d3898facf84a2f1f", {ComputeCopyKernel::ForeachCopy, 8}}, // uint64
            {"ForeachCopy_e3881e3199656c43ea170bfe813ad0f5", {ComputeCopyKernel::ForeachCopy, 8}}, // double
            {"ForeachCopy_ff19858e92178d0d8202c92cbd45b4fd", {ComputeCopyKernel::ForeachCopy, 4}}, // uint32
            {"ConcatD_ddafbeaeee4ee3a848734c13e000266d1", {ComputeCopyKernel::ConcatD, 1}},        // int8
            {"ConcatD_ddafbeaeee4ee3a848734c13e000266d2", {ComputeCopyKernel::ConcatD, 2}},        // int16
            {"ConcatD_ddafbeaeee4ee3a848734c13e000266d3", {ComputeCopyKernel::ConcatD, 4}},        // int32
            {"ConcatD_ddafbeaeee4ee3a848734c13e000266d4", {ComputeCopyKernel::ConcatD, 8}},        // int64
        };
        for (const auto& variant : variants) {
            if (stem == variant.name) {
                return variant.type;
            }
        }
        return {};
    }

    // 1216 静态 TensorMove 的 HostArgs 只有 src、dst 和 workspace，无动态 tiling。
    // .ascend.meta 的类型 4 描述输入和输出。TLV 头为小端，内部描述用大端。
    // 每条张量描述为 28 字节定长字段和 rank 个 64 位维度。只接受同形、等长的连续搬运。
    uint64_t StaticTensorMoveBytes(const uint8_t* data, size_t size, uint64_t width)
    {
        if (width != 1 && width != 2 && width != 4 && width != 8) {
            return 0;
        }
        while (size >= 4) {
            auto type = ComputeCopyRead<uint16_t>(data, 0);
            auto length = ComputeCopyRead<uint16_t>(data, 2);
            if (length > size - 4) {
                return 0;
            }
            if (type == 4) {
                data += 4;
                if (length < 56) {
                    return 0;
                }
                const auto rank = be64toh(ComputeCopyRead<uint64_t>(data, 20));
                if (rank > (length / 2U - 28) / 8) {
                    return 0;
                }
                const auto stride = 28 + rank * 8;
                const auto* output = data + stride;
                if (be16toh(ComputeCopyRead<uint16_t>(data, 10)) != 2
                    || be16toh(ComputeCopyRead<uint16_t>(output, 10)) != 3 || std::memcmp(data, output, 10)
                    || std::memcmp(data + 12, output + 12, stride - 12)) {
                    return 0;
                }
                const auto bytes = be64toh(ComputeCopyRead<uint64_t>(data, 12));
                uint64_t total = width;
                for (uint64_t i = 0; i < rank; ++i) {
                    const auto dim = be64toh(ComputeCopyRead<uint64_t>(data, 28 + 8 * i));
                    if (!dim || dim > UINT64_MAX / total) {
                        return 0;
                    }
                    total *= dim;
                }
                return total == bytes ? total : 0;
            }
            data += 4 + length;
            size -= 4 + length;
        }
        return 0;
    }

    // addrOffset 是待回填的指针槽偏移，dataOffset 是内联数据偏移，两者均从 hostArgs 起算。
    // 下发前槽内尚无可靠设备地址。按占位符定位张量列表和切分参数，不假设二者的排列顺序。
    struct ComputeCopyArgs {
        const uint8_t* base;
        size_t size;
        size_t offsets[4]{};

        // 建立指针槽到内联数据的偏移表，拒绝槽重复、越界和未对齐的数据。
        bool Parse(const aclrtPlaceHolderInfo* items, size_t count)
        {
            if (!base || !items || size < 40 || count > 3) {
                return false;
            }
            for (size_t i = 0; i < count; ++i) {
                const auto slot = items[i].addrOffset;
                const auto pos = items[i].dataOffset;
                if (slot > 24 || slot % 8 || offsets[slot / 8] || pos < 40 || pos >= size || pos % 8) {
                    return false;
                }
                offsets[slot / 8] = pos;
            }
            return true;
        }

        // 返回本槽的内联数据首地址。请求范围不能越过参数块或覆盖下一个槽的数据。
        const uint8_t* Data(size_t slot, size_t bytes) const
        {
            size_t start = offsets[slot];
            if (!start || bytes > size - start) {
                return nullptr;
            }
            for (auto pos : offsets) {
                if (pos > start && pos - start < bytes) {
                    return nullptr;
                }
            }
            for (size_t i = 0; i < 4; ++i) {
                if (i != slot && offsets[i] == start) {
                    return nullptr;
                }
            }
            return base + start;
        }
    };

    // 先用除法检查乘加上界，防止无符号回绕后将过小的长度误判为合法值。
    bool ComputeCopyMultiplyAdd(uint64_t a, uint64_t b, uint64_t addend, uint64_t& result)
    {
        if (b != 0 && a > (UINT64_MAX - addend) / b) {
            return false;
        }
        result = a * b + addend;
        return true;
    }

    // TensorMove，入口 1/2/4/8 分别搬运同等字节宽度的元素，实测参数块 104 字节。以下偏移均以字节计。
    // hostArgs 的 +0/+8 为源/目标地址，+16 为工作区，+24 由占位符定位切分参数 t（实测 +40）。
    // t 中每项 8 字节，按日志和实参对照：+0 总核数，+8 使用核数，+16 普通核循环数，+24 尾核循环数，
    // +32 每次搬运元素数，+40 尾次元素数。+48 与实测入口号一致，仅作布局校验。
    bool ComputeCopyDecodeTensorMove(
        const ComputeCopyArgs& args, uint32_t blocks, uint64_t width, std::vector<ComputeCopySpan>& copySpans)
    {
        const auto* t = args.Data(3, 64);
        if (!t || args.size != 104) {
            return false;
        }
        const auto cores = ComputeCopyRead<uint64_t>(t, 8);
        const auto loops = ComputeCopyRead<uint64_t>(t, 16);
        const auto tailLoops = ComputeCopyRead<uint64_t>(t, 24);
        const auto ub = ComputeCopyRead<uint64_t>(t, 32);
        const auto tail = ComputeCopyRead<uint64_t>(t, 40);
        if (!cores || cores != blocks || cores > ComputeCopyRead<uint64_t>(t, 0) || !tailLoops || tailLoops > loops
            || !tail || tail > ub || ComputeCopyRead<uint64_t>(t, 48) != width) {
            return false;
        }
        // 普通核全部搬满，尾核最后一次只搬有效元素。
        uint64_t fullTransfers;
        uint64_t elements;
        if (!ComputeCopyMultiplyAdd(cores - 1, loops, tailLoops - 1, fullTransfers)
            || !ComputeCopyMultiplyAdd(fullTransfers, ub, tail, elements) || elements > UINT64_MAX / width) {
            return false;
        }
        const auto src = ComputeCopyRead<uint64_t>(args.base, 0);
        const auto dst = ComputeCopyRead<uint64_t>(args.base, 8);
        copySpans.push_back({src, dst, elements * width});
        return true;
    }

    struct ComputeCopyTensor {
        uint64_t addr;
        uint64_t elements;
    };

    // 列表首个 64 位字为地址表相对列表起点的字节偏移。随后逐个读取形状描述，
    // 描述首字的低 32 位为维数，后跟各维的 64 位长度。地址表按同一顺序存放张量地址。
    bool
    ComputeCopyReadList(const ComputeCopyArgs& args, size_t slot, std::vector<ComputeCopyTensor>& list, bool singleRow)
    {
        auto p = args.Data(slot, 8);
        if (!p) {
            return false;
        }
        const auto offset = ComputeCopyRead<uint64_t>(p, 0);
        if (offset < 24 || offset > args.size - 8 || offset % 8 || !args.Data(slot, offset)) {
            return false;
        }
        size_t pos = 8;
        while (pos < offset) {
            const auto dims = ComputeCopyRead<uint32_t>(p, pos);
            pos += 8;
            if (!dims || dims > 8 || dims > (offset - pos) / 8 || list.size() >= 256) {
                return false;
            }
            uint64_t n = 1;
            for (uint32_t i = 0; i < dims; ++i, pos += 8) {
                const auto dim = ComputeCopyRead<uint64_t>(p, pos);
                if (!dim || (singleRow && i + 1 < dims && dim != 1) || n > UINT64_MAX / dim) {
                    return false;
                }
                n *= dim;
            }
            if (!args.Data(slot, offset + (list.size() + 1) * 8)) {
                return false;
            }
            list.push_back({ComputeCopyRead<uint64_t>(p, offset + list.size() * 8), n});
        }
        return !list.empty();
    }

    // foreach_copy.cpp 的入口 1 至 12 为同类型拷贝，13 至 16 涉及类型转换，禁止当作字节拷贝。
    // ForeachCopy 的 hostArgs +0/+8 为源/目标列表占位符，
    // +16 为工作区，+24 为切分参数占位符。实测两对张量时，三个数据区分别始于 +3112、+3208、+40。
    // t 为 ForeachCommonTilingData，+0 是片上缓冲区大小，+8 起每个 int64 为一对张量的元素数。
    // 按列表下标配对，逐项核对两端形状的元素总数。列表长度和起点都从本次下发参数读取。
    bool
    ComputeCopyDecodeForeachCopy(const ComputeCopyArgs& args, uint64_t width, std::vector<ComputeCopySpan>& copySpans)
    {
        const auto* t = args.Data(3, 3064);
        std::vector<ComputeCopyTensor> src, dst;
        if (!t || !ComputeCopyReadList(args, 0, src, false) || !ComputeCopyReadList(args, 1, dst, false)
            || src.size() != dst.size()) {
            return false;
        }
        for (size_t i = 0; i < src.size(); ++i) {
            const uint64_t n = ComputeCopyRead<uint64_t>(t, 8 + 8 * i); // 第 i 对张量的元素数
            if (src[i].elements != n || dst[i].elements != n || n > UINT64_MAX / width) {
                return false;
            }
            copySpans.push_back({src[i].addr, dst[i].addr, n * width});
        }
        return true;
    }

    // ConcatD 紧凑等宽分支。hostArgs +0 为源列表占位符，+8 为目标基址，+16 为工作区，
    // +24 为切分参数占位符。列表和 t 可交换顺序，按本次占位符定位，不写死总参数长度。
    // t+0/+2/+4/+6 按 16 位读取 ubSplitDim1、dim、输入个数、搬运单位。t+88/+96 为 64 位的总列数和单片列数。
    // ubSplitDim1 只影响核内切分，同一入口的 0 和 1 对应相同的连续拼接语义。
    // 列数以搬运单位计。实测 1 个 int64 可拆成 2 个 4 字节单位，42 个 uint8 可合成 21 个 2 字节单位。
    // 上述偏移由 950 样本推定，只接受等宽连续单行，逐片核对列表形状与切分结果的字节数。
    bool ComputeCopyDecodeConcatD(
        const ComputeCopyArgs& args, uint64_t key, uint64_t width, std::vector<ComputeCopySpan>& copySpans)
    {
        // concat_d_apt.cpp 中 22xxx 不带数组，32xxx 带数组，20003/20004 为紧凑纯搬运。
        const auto branch = key / 10;
        const bool noArray = branch == 2211 || branch == 2221 || branch == 2231;
        const bool array = branch == 3211 || branch == 3221 || branch == 3231;
        if (!noArray && !array && key != 20003 && key != 20004) {
            return false;
        }
        const auto* t = args.Data(3, noArray || key == 20003 ? 640 : 1216);
        std::vector<ComputeCopyTensor> src;
        if (!t || !ComputeCopyReadList(args, 0, src, true)) {
            return false;
        }
        const auto unit = ComputeCopyRead<uint16_t>(t, 6);
        const auto cols = ComputeCopyRead<uint64_t>(t, 96);
        const auto total = ComputeCopyRead<uint64_t>(t, 88);
        auto dst = ComputeCopyRead<uint64_t>(args.base, 8);
        if ((unit != 1 && unit != 2 && unit != 4 && unit != 8) || ((array || noArray) && key % 10 != unit)
            || ComputeCopyRead<uint16_t>(t, 0) > 1 || ComputeCopyRead<uint16_t>(t, 2) != 0
            || ComputeCopyRead<uint16_t>(t, 4) != src.size() || total % src.size() || total / src.size() != cols
            || total > (UINT64_MAX - dst) / unit) {
            return false;
        }
        const auto bytes = cols * unit;
        for (const auto& input : src) {
            if (input.elements > UINT64_MAX / width || input.elements * width != bytes) {
                return false;
            }
            copySpans.push_back({input.addr, dst, bytes});
            dst += bytes;
        }
        return true;
    }

    // 查询模拟设备分配范围，保证从 addr 开始的整个搬运段均位于同一块内存内。
    bool ComputeCopyValidRange(uint64_t addr, uint64_t bytes)
    {
        void* base = nullptr;
        size_t size = 0;
        if (aclrtMemGetAddressRange(reinterpret_cast<void*>(addr), &base, &size) != ACL_SUCCESS) {
            return false;
        }
        auto start = reinterpret_cast<uintptr_t>(base);
        return addr >= start && bytes <= size && addr - start <= size - bytes;
    }
} // namespace

ComputeCopyType IdentifyComputeCopy(std::string_view name, uint64_t entry, const uint8_t* metadata, size_t size)
{
    constexpr std::string_view staticMove = "static_kernel_TensorMove_";
    if (name.substr(0, staticMove.size()) != staticMove) {
        return IdentifyDynamicCopy(name);
    }
    // 静态 TensorMove 的入口号表示搬运宽度，实际字节数还要与输入、输出描述交叉校验。
    const auto bytes = StaticTensorMoveBytes(metadata, size, entry);
    return bytes ? ComputeCopyType{ComputeCopyKernel::TensorMove, entry, bytes} : ComputeCopyType{};
}

// 按二进制类型、入口号和占位符解码整个调用。检查地址回绕及区间重叠后再发布结果，
// 失败时保留调用者原来的 spans，避免部分成功的数据被下发。
bool ComputeCopyDecode(
    ComputeCopyType type, uint64_t key, uint32_t blocks, const void* data, size_t size,
    const aclrtPlaceHolderInfo* placeholders, size_t count, std::vector<ComputeCopySpan>& spans)
{
    ComputeCopyArgs args{static_cast<const uint8_t*>(data), size};
    std::vector<ComputeCopySpan> copySpans;
    const auto width = type.width;
    const bool staticMove = type.kernel == ComputeCopyKernel::TensorMove && type.staticBytes != 0;
    if ((width != 1 && width != 2 && width != 4 && width != 8) || !blocks
        || (!staticMove && !args.Parse(placeholders, count))) {
        return false;
    }
    bool ok = false;
    switch (type.kernel) {
        case ComputeCopyKernel::TensorMove:
            if (staticMove) {
                // ELF 声明 3 个指针（24 字节），1216 HostArgs 实际传入 32 字节，只读取前两个地址。
                if (!data || (size != 24 && size != 32) || count || key != width) {
                    return false;
                }
                copySpans.push_back(
                    {ComputeCopyRead<uint64_t>(args.base, 0), ComputeCopyRead<uint64_t>(args.base, 8),
                     type.staticBytes});
                ok = true;
            } else {
                ok = key == width && count == 1 && ComputeCopyDecodeTensorMove(args, blocks, width, copySpans);
            }
            break;
        case ComputeCopyKernel::ForeachCopy: {
            // 下标为 foreach_copy.cpp 的入口号，0 为无效入口。
            constexpr uint8_t widths[] = {0, 2, 4, 4, 2, 2, 2, 1, 1, 4, 8, 8, 1};
            ok = key < std::size(widths) && widths[key] == width && count == 3
                 && ComputeCopyDecodeForeachCopy(args, width, copySpans);
            break;
        }
        case ComputeCopyKernel::ConcatD:
            ok = count == 2 && ComputeCopyDecodeConcatD(args, key, width, copySpans);
            break;
        default:
            return false;
    }
    if (!ok) {
        return false;
    }
    for (const auto& i : copySpans) {
        if (!i.src || !i.dst || i.src > UINT64_MAX - i.bytes || i.dst > UINT64_MAX - i.bytes) {
            return false;
        }
    }
    for (const auto& i : copySpans) {
        for (const auto& j : copySpans) {
            if ((i.dst < j.src + j.bytes && j.src < i.dst + i.bytes && !(&i == &j && i.src == i.dst))
                || (&i != &j && i.dst < j.dst + j.bytes && j.dst < i.dst + i.bytes)) {
                return false;
            }
        }
    }
    spans = std::move(copySpans);
    return true;
}

// 先验证全部搬运区间，再按原流调用 D2D 桩。建图时只保存源址、目的址和长度，
// 回放时使用当前设备内存内容，避免持有生命周期仅到本次 Launch 为止的 Host 参数指针。
aclError ComputeCopyLaunch(
    ComputeCopyType type, uint64_t key, uint32_t blocks, aclrtStream stream, const void* data, size_t size,
    const aclrtPlaceHolderInfo* placeholders, size_t count)
{
    std::vector<ComputeCopySpan> copySpans;
    if (!ComputeCopyDecode(type, key, blocks, data, size, placeholders, count, copySpans)) {
        HCCL_VM_ERROR(
            "Unsupported copy kernel={} key={} argsSize={} placeholders={}", int(type.kernel), key, size, count);
        return ACL_ERROR_RT_FEATURE_NOT_SUPPORT;
    }
    for (const auto& span : copySpans) {
        if (!ComputeCopyValidRange(span.src, span.bytes) || !ComputeCopyValidRange(span.dst, span.bytes)) {
            return ACL_ERROR_INVALID_PARAM;
        }
    }
    // 整个计划校验通过后才在原流上提交。捕获时由 D2D 路径保存动作，回放时再生成任务。
    HCCL_VM_INFO("Compute copy kernel={} key={} spans={}", int(type.kernel), key, copySpans.size());
    for (const auto& span : copySpans) {
        if (span.src == span.dst) {
            continue;
        }
        auto ret = aclrtMemcpyAsync(
            reinterpret_cast<void*>(span.dst), span.bytes, reinterpret_cast<const void*>(span.src), span.bytes,
            ACL_MEMCPY_DEVICE_TO_DEVICE, stream);
        if (ret != ACL_SUCCESS) {
            return ret;
        }
    }
    return ACL_SUCCESS;
}
} // namespace sim
