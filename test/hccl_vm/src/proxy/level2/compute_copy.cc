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
#include "runtime_model_stub.h"
#include "sim_log.h"

extern "C" void* GetRealPtrByAddr(const void* virPtr);
extern "C" aclError WaitStreamTasksDone(uint64_t streamId);

namespace sim {
namespace {
    // 从已校验长度的参数区按字节偏移取值，避免非对齐访问。
    template <class T>
    T Read(const uint8_t* base, size_t offset)
    {
        T value;
        std::memcpy(&value, base + offset, sizeof(T));
        return value;
    }

    using Kernel = ComputeCopyKernel;

    bool ValidWidth(uint64_t width) { return width == 1 || width == 2 || width == 4 || width == 8; }

    constexpr uint64_t kEqualNormal = 121;
    constexpr uint64_t kEqualDifferentShape = 111;
    constexpr uint64_t kEqualEmpty = 101;

    constexpr ComputeCopyType TensorEqualType(uint64_t width, uint32_t infinity = 0)
    {
        ComputeCopyType type{Kernel::TensorEqual, width};
        type.equalInfinity = infinity;
        return type;
    }

    // 按 Ascend 950 OPP 配套 JSON 的 supportInfo 登记 ND 变体，按名称精确匹配。
    ComputeCopyType LookupOppVariant(std::string_view name, uint64_t entry)
    {
        constexpr std::string_view mode = "_high_performance_";
        const auto pos = name.rfind(mode);
        if (pos == std::string_view::npos) {
            return {};
        }
        const auto stem = name.substr(0, pos);
        const auto suffix = name.substr(pos + mode.size());
        if (stem.rfind("TensorEqual_", 0) == 0) {
            // 混合核后缀中的 tiling key 必须与 ELF 登记的入口号一致。
            if (!((entry == kEqualNormal && suffix == "121_mix_aiv")
                  || (entry == kEqualDifferentShape && suffix == "111_mix_aiv")
                  || (entry == kEqualEmpty && suffix == "101_mix_aiv"))) {
                return {};
            }
        } else if (stem.rfind("Cast_", 0) == 0) {
            if (entry != 0 || suffix != "0") {
                return {};
            }
        } else if (suffix.empty() || suffix.find_first_not_of("0123456789") != std::string_view::npos) {
            return {};
        }
        static constexpr struct {
            std::string_view name;
            ComputeCopyType type;
        } variants[] = {
            {"TensorMove_2060cf8d69781f9a7462e2f67555909f", {Kernel::TensorMove, 1}}, // int8
            {"TensorMove_d2db1a80c523e7e59a032c95969880af", {Kernel::TensorMove, 2}}, // float16
            {"TensorMove_5c5e58e043224cccf51a06108010ae13", {Kernel::TensorMove, 4}}, // float32
            {"TensorMove_1d2fd313763487259859439d7e9b41cf", {Kernel::TensorMove, 8}}, // int64

            {"ForeachCopy_167d5cc684f04ce6aab527b81535dc79", {Kernel::ForeachCopy, 1}}, // bool
            {"ForeachCopy_85da23c7c4f679e41ca80bc18f8c14d8", {Kernel::ForeachCopy, 1}}, // int8
            {"ForeachCopy_cf7bc559888ac7530dc1e3ebb0fcdcd5", {Kernel::ForeachCopy, 1}}, // uint8
            {"ForeachCopy_1a986c74711d379a5b0fe09904f9190d", {Kernel::ForeachCopy, 2}}, // bfloat16
            {"ForeachCopy_239fa0aee897b2a5b018e6dbda303fa1", {Kernel::ForeachCopy, 2}}, // uint16
            {"ForeachCopy_58692b18bdab30aab0c92b691b360b40", {Kernel::ForeachCopy, 2}}, // float16
            {"ForeachCopy_cd647e35c978264ca913b4df5454e460", {Kernel::ForeachCopy, 2}}, // int16
            {"ForeachCopy_1934a9f794385455e2923ed71bee73ec", {Kernel::ForeachCopy, 4}}, // float32
            {"ForeachCopy_76144a93c69ec3c7d4ad5c630f9655d9", {Kernel::ForeachCopy, 4}}, // int32
            {"ForeachCopy_ff19858e92178d0d8202c92cbd45b4fd", {Kernel::ForeachCopy, 4}}, // uint32
            {"ForeachCopy_443b955361d756daf1495e40c8dfee0b", {Kernel::ForeachCopy, 8}}, // int64
            {"ForeachCopy_d352cc839cc9cf38d3898facf84a2f1f", {Kernel::ForeachCopy, 8}}, // uint64
            {"ForeachCopy_e3881e3199656c43ea170bfe813ad0f5", {Kernel::ForeachCopy, 8}}, // double

            {"ConcatD_ddafbeaeee4ee3a848734c13e000266d1", {Kernel::ConcatD, 1}}, // int8
            {"ConcatD_ddafbeaeee4ee3a848734c13e000266d2", {Kernel::ConcatD, 2}}, // int16
            {"ConcatD_ddafbeaeee4ee3a848734c13e000266d3", {Kernel::ConcatD, 4}}, // int32
            {"ConcatD_ddafbeaeee4ee3a848734c13e000266d4", {Kernel::ConcatD, 8}}, // int64

            // StridedSliceV2 每项依次标明数据类型和索引类型（begin、end、axes、strides）。
            {"StridedSliceV2_8718d91a23117e913953e3ab89948c4b", {Kernel::StridedSliceV2, 1}}, // x=int8, idx=int32
            {"StridedSliceV2_7490650dd97f5e4548021cb4506f0d4e", {Kernel::StridedSliceV2, 1}}, // x=int8, idx=int64
            {"StridedSliceV2_254d839ed33e44f451e85119dab0fa8f", {Kernel::StridedSliceV2, 2}}, // x=float16, idx=int32
            {"StridedSliceV2_fe1356028fd63a9c01264cc463911705", {Kernel::StridedSliceV2, 2}}, // x=float16, idx=int64
            {"StridedSliceV2_b158827c9d53cd3fa3485ce82fa44431", {Kernel::StridedSliceV2, 4}}, // x=float32, idx=int32
            {"StridedSliceV2_aef728132f2d1812781b44bc51eff970", {Kernel::StridedSliceV2, 4}}, // x=float32, idx=int64
            {"StridedSliceV2_2286343e1d5d50d060c7ea95ad350475", {Kernel::StridedSliceV2, 8}}, // x=int64, idx=int32
            {"StridedSliceV2_cdf37eb65b6890974d5e7534bdcdf716", {Kernel::StridedSliceV2, 8}}, // x=int64, idx=int64

            // torch_npu 比较 BF16 张量时，会先分别将两路输入转换为 FP32。
            {"Cast_b2717900ea7de2d41ea9c63d23aa269b", {Kernel::CastBf16ToFp32, 2}},
            {"TensorEqual_91d2a3cdd75d915a368582ec5f440af1", TensorEqualType(1)},             // bool
            {"TensorEqual_0262143f28c225f32e8f17cbb4a72117", TensorEqualType(1)},             // int8
            {"TensorEqual_76abb10ae8abf4802a64b153261f0acd", TensorEqualType(1)},             // uint8
            {"TensorEqual_95a3fbd1c6616ab9d71522b00f8e6c8b", TensorEqualType(2)},             // int16
            {"TensorEqual_4d682ec4eed27c53849758bc13b6e179", TensorEqualType(2)},             // uint16
            {"TensorEqual_db689a08d53f9c09c59c06b9caeb956b", TensorEqualType(4)},             // int32
            {"TensorEqual_9fba564e229a2c83496c7ee12d96bb64", TensorEqualType(4)},             // uint32
            {"TensorEqual_3ac75a6d60271efab41eb1747d172619", TensorEqualType(8)},             // int64
            {"TensorEqual_17cabade1f6212fc0bec52e64e366add", TensorEqualType(8)},             // uint64
            {"TensorEqual_493c5303765d8d03bed3dd3e01206ee8", TensorEqualType(2, 0x7c00)},     // float16
            {"TensorEqual_b59ec32576b93bdcc97e3adbf0e0da26", TensorEqualType(2, 0x7f80)},     // bfloat16
            {"TensorEqual_3efaad932f458d7892fdb0715ec85b2b", TensorEqualType(4, 0x7f800000)}, // float32
        };
        for (const auto& variant : variants) {
            if (stem == variant.name) {
                return variant.type;
            }
        }
        return {};
    }

    // TLV 4 内每个 DFX 参数以大端 u16 类型 5 和 u16 长度（8 字节为单位）开头。
    // 随后的 u64 args_type 在 +8 和 +10 处分别给出指针层级和参数角色。+12 为字节数，-1 表示未知。
    // 已知形状的一级指针在 +20 存秩、+28 起存各维长度。带形状的列表在 +20 存元素位宽。
    constexpr uint16_t INPUT = 2;
    constexpr uint16_t OUTPUT = 3;
    struct TensorDesc {
        uint64_t bytes;
        uint64_t rank;
        uint64_t elements;
        uint64_t elementBytes;
        uint64_t elementsPerRow;
    };

    bool ReadTensor(TensorDescriptors& desc, uint16_t io, TensorDesc& tensor)
    {
        const auto* p = desc.data;
        if (desc.size < 28 || be16toh(Read<uint16_t>(p, 8)) != 1 || be16toh(Read<uint16_t>(p, 10)) != io) {
            return false;
        }
        const auto bytes = be64toh(Read<uint64_t>(p, 12));
        const auto rank = be64toh(Read<uint64_t>(p, 20));
        if (!bytes || bytes == UINT64_MAX || rank > (desc.size - 28) / 8) {
            return false;
        }
        uint64_t elements = 1;
        for (size_t i = 0; i < rank; ++i) {
            const auto dim = be64toh(Read<uint64_t>(p, 28 + i * 8));
            if (!dim || elements > UINT64_MAX / dim) {
                return false;
            }
            elements *= dim;
        }
        if (bytes % elements || !ValidWidth(bytes / elements)) {
            return false;
        }
        tensor = {bytes, rank, elements, bytes / elements, rank == 2 ? be64toh(Read<uint64_t>(p, 36)) : 1};
        desc.data += 28 + rank * 8;
        desc.size -= 28 + rank * 8;
        return true;
    }

    uint64_t ReadListWidth(TensorDescriptors& desc, uint16_t io)
    {
        const auto* p = desc.data;
        if (desc.size < 28 || be16toh(Read<uint16_t>(p, 8)) != 3 || be16toh(Read<uint16_t>(p, 10)) != io
            || be64toh(Read<uint64_t>(p, 12)) != UINT64_MAX) {
            return 0;
        }
        const auto bits = be64toh(Read<uint64_t>(p, 20));
        desc.data += 28;
        desc.size -= 28;
        return bits % 8 == 0 && ValidWidth(bits / 8) ? bits / 8 : 0;
    }

    ComputeCopyType TensorMoveLayout(TensorDescriptors desc, uint64_t entry)
    {
        const auto* input = desc.data;
        TensorDesc x{}, y{};
        if (!ReadTensor(desc, INPUT, x) || x.elementBytes != entry) {
            return {};
        }
        // 除方向字段外，输入和输出的格式、长度和完整形状必须相同。
        const auto* output = desc.data;
        if (!ReadTensor(desc, OUTPUT, y) || x.rank != y.rank || std::memcmp(input, output, 10)
            || std::memcmp(input + 12, output + 12, 16 + x.rank * 8)) {
            return {};
        }
        return {Kernel::TensorMove, entry, x.bytes};
    }

    ComputeCopyType ConcatDLayout(TensorDescriptors desc)
    {
        const auto width = ReadListWidth(desc, INPUT);
        TensorDesc y{};
        if (!width || !ReadTensor(desc, OUTPUT, y) || y.rank != 1 || y.elementBytes != width) {
            return {};
        }
        return {Kernel::ConcatD, width, 0, y.elements};
    }

    ComputeCopyType SplitVLayout(TensorDescriptors desc, bool hasKernel0Suffix)
    {
        if (!hasKernel0Suffix) {
            // 从 HostArgs 读取输出列表的 SplitV，三个输入描述均为 20 字节，字节数字段为 -1。
            for (size_t i = 0; i < 3; ++i) {
                const auto* p = desc.data;
                if (desc.size < 20 || be16toh(Read<uint16_t>(p, 8)) != 1 || be16toh(Read<uint16_t>(p, 10)) != INPUT
                    || be64toh(Read<uint64_t>(p, 12)) != UINT64_MAX) {
                    return {};
                }
                desc.data += 20;
                desc.size -= 20;
            }
            const auto width = ReadListWidth(desc, OUTPUT);
            return width ? ComputeCopyType{Kernel::SplitV, width} : ComputeCopyType{};
        }
        TensorDesc x{}, sizes{}, axis{};
        if (!ReadTensor(desc, INPUT, x) || x.rank != 1 || !ReadTensor(desc, INPUT, sizes) || sizes.rank != 1
            || sizes.elements > 256 || sizes.elementBytes != 8 || !ReadTensor(desc, INPUT, axis) || axis.rank != 1
            || axis.elements != 1 || axis.elementBytes != 4 || ReadListWidth(desc, OUTPUT) != x.elementBytes) {
            return {};
        }
        return {Kernel::SplitV, x.elementBytes, 0, x.elements, 0, sizes.elements};
    }

    ComputeCopyType StridedSliceV2Layout(TensorDescriptors desc)
    {
        TensorDesc x{}, index{}, y{};
        if (!ReadTensor(desc, INPUT, x) || (x.rank != 1 && x.rank != 2)) {
            return {};
        }
        // begin、end、axes、strides 均为单个 int64，输出须保留完整行。
        for (size_t i = 0; i < 4; ++i) {
            if (!ReadTensor(desc, INPUT, index) || index.rank != 1 || index.elements != 1 || index.elementBytes != 8) {
                return {};
            }
        }
        if (!ReadTensor(desc, OUTPUT, y) || y.rank != x.rank || y.elementsPerRow != x.elementsPerRow
            || y.elements > x.elements || y.elementBytes != x.elementBytes) {
            return {};
        }
        return {Kernel::StridedSliceV2, x.elementBytes, y.bytes, x.elements, x.elementsPerRow};
    }

    // addrOffset 是待回填的指针槽偏移，dataOffset 是内联数据偏移，两者均从 hostArgs 起算。
    // 下发前槽内尚无可靠设备地址。按占位符定位张量列表和切分参数，不假设二者的排列顺序。
    struct CopyArgs {
        const uint8_t* base;
        size_t size;
        size_t offsets[8]{};

        // 建立指针槽到内联数据的偏移表，拒绝槽重复、越界和未对齐的数据。
        bool Parse(const aclrtPlaceHolderInfo* items, size_t count)
        {
            if (!base || !items || size < 40 || count > 3) {
                return false;
            }
            for (size_t i = 0; i < count; ++i) {
                const auto slot = items[i].addrOffset;
                const auto pos = items[i].dataOffset;
                if (slot / 8 >= std::size(offsets) || slot % 8 || offsets[slot / 8] || pos < 40 || pos >= size
                    || pos % 8) {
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
            for (size_t i = 0; i < std::size(offsets); ++i) {
                if (i != slot && offsets[i] == start) {
                    return nullptr;
                }
            }
            return base + start;
        }
    };

    // 先用除法检查乘加上界，防止无符号回绕后将过小的长度误判为合法值。
    bool MultiplyAdd(uint64_t a, uint64_t b, uint64_t addend, uint64_t& result)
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
    bool DecodeTensorMove(const CopyArgs& args, uint32_t blocks, uint64_t width, std::vector<ComputeCopySpan>& plan)
    {
        const auto* t = args.Data(3, 64);
        if (!t || args.size != 104) {
            return false;
        }
        const auto cores = Read<uint64_t>(t, 8);
        const auto loops = Read<uint64_t>(t, 16);
        const auto tailLoops = Read<uint64_t>(t, 24);
        const auto ub = Read<uint64_t>(t, 32);
        const auto tail = Read<uint64_t>(t, 40);
        if (!cores || cores != blocks || cores > Read<uint64_t>(t, 0) || !tailLoops || tailLoops > loops || !tail
            || tail > ub || Read<uint64_t>(t, 48) != width) {
            return false;
        }
        // 普通核全部搬满，尾核最后一次只搬有效元素。
        uint64_t fullTransfers;
        uint64_t elements;
        if (!MultiplyAdd(cores - 1, loops, tailLoops - 1, fullTransfers)
            || !MultiplyAdd(fullTransfers, ub, tail, elements) || elements > UINT64_MAX / width) {
            return false;
        }
        const auto src = Read<uint64_t>(args.base, 0);
        const auto dst = Read<uint64_t>(args.base, 8);
        plan.push_back({src, dst, elements * width});
        return true;
    }

    struct ListTensor {
        uint64_t addr;
        uint64_t elements;
        uint64_t firstDimSize; // shape[0]。ConcatD 的 PURE_COPY 分支用它乘以拼接轴后的倍率。
    };

    // 列表首个 64 位字为地址表相对列表起点的字节偏移。随后逐个读取形状描述，
    // 描述首字的低 32 位为维数，后跟各维的 64 位长度。地址表按同一顺序存放张量地址。
    bool
    ReadTensorList(const CopyArgs& args, size_t slot, std::vector<ListTensor>& list, bool singleRow, size_t count = 0)
    {
        auto p = args.Data(slot, 8);
        if (!p) {
            return false;
        }
        const auto offset = Read<uint64_t>(p, 0);
        if (offset < 24 || offset > args.size - 8 || offset % 8 || !args.Data(slot, offset)) {
            return false;
        }
        size_t pos = 8;
        // SplitV 的形状区可含预留空间，按有效输出数停止。
        while (pos < offset && (!count || list.size() < count)) {
            const auto dims = Read<uint32_t>(p, pos);
            pos += 8;
            if (!dims || dims > 8 || dims > (offset - pos) / 8 || list.size() >= 256) {
                return false;
            }
            const auto first = Read<uint64_t>(p, pos);
            uint64_t n = 1;
            for (uint32_t i = 0; i < dims; ++i, pos += 8) {
                const auto dim = Read<uint64_t>(p, pos);
                if (!dim || (singleRow && i + 1 < dims && dim != 1) || n > UINT64_MAX / dim) {
                    return false;
                }
                n *= dim;
            }
            if (!args.Data(slot, offset + (list.size() + 1) * 8)) {
                return false;
            }
            list.push_back({Read<uint64_t>(p, offset + list.size() * 8), n, first});
        }
        return !list.empty() && (!count || list.size() == count);
    }

    // foreach_copy.cpp 的入口 1 至 12 为同类型拷贝，13 至 16 涉及类型转换，禁止当作字节拷贝。
    // ForeachCopy 的 hostArgs +0/+8 为源/目标列表占位符，
    // +16 为工作区，+24 为切分参数占位符。实测两对张量时，三个数据区分别始于 +3112、+3208、+40。
    // t 为 ForeachCommonTilingData，+0 是片上缓冲区大小，+8 起每个 int64 为一对张量的元素数。
    // 按列表下标配对，逐项核对两端形状的元素总数。列表长度和起点都从本次下发参数读取。
    bool DecodeForeachCopy(const CopyArgs& args, uint64_t width, std::vector<ComputeCopySpan>& plan)
    {
        const auto* t = args.Data(3, 3064);
        std::vector<ListTensor> src, dst;
        if (!t || !ReadTensorList(args, 0, src, false) || !ReadTensorList(args, 1, dst, false)
            || src.size() != dst.size()) {
            return false;
        }
        for (size_t i = 0; i < src.size(); ++i) {
            const uint64_t n = Read<uint64_t>(t, 8 + 8 * i); // 第 i 对张量的元素数
            if (src[i].elements != n || dst[i].elements != n || n > UINT64_MAX / width) {
                return false;
            }
            plan.push_back({src[i].addr, dst[i].addr, n * width});
        }
        return true;
    }

    // ConcatD 紧凑分支。hostArgs +0 为源列表占位符，+8 为目标基址，+16 为工作区，
    // +24 为切分参数占位符。列表和 t 可交换顺序，按本次占位符定位，不写死总参数长度。
    // t+0/+2/+4/+6 按 16 位读取 ubSplitDim1、dim、输入个数、搬运单位。
    // ubSplitDim1 只影响核内切分，同一入口的 0 和 1 对应相同的连续拼接语义。
    // 列数以搬运单位计。实测 1 个 int64 可拆成 2 个 4 字节单位，42 个 uint8 可合成 21 个 2 字节单位。
    // 上述偏移由 950 样本推定，只接受连续单行，逐片核对列表形状与切分结果的字节数。
    bool DecodeConcatD(const CopyArgs& args, uint64_t key, uint64_t width, std::vector<ComputeCopySpan>& plan)
    {
        // concat_d_apt.cpp 中 22xxx 不带数组，32xxx 带数组，20003/20004 为紧凑纯搬运。
        const auto branch = key / 10;
        const bool noArray = branch == 2211 || branch == 2221 || branch == 2231;
        const bool array = branch == 3211 || branch == 3221 || branch == 3231;
        if (!noArray && !array && key != 20003 && key != 20004) {
            return false;
        }
        const auto* t = args.Data(3, noArray || key == 20003 ? 640 : 1216);
        std::vector<ListTensor> src;
        if (!t || !ReadTensorList(args, 0, src, true)) {
            return false;
        }
        const auto unit = Read<uint16_t>(t, 6);
        const auto cols = Read<uint64_t>(t, 96);
        const auto total = Read<uint64_t>(t, 88);
        auto dst = Read<uint64_t>(args.base, 8);
        if (!ValidWidth(unit) || ((array || noArray) && key % 10 != unit) || Read<uint16_t>(t, 0) > 1
            || Read<uint16_t>(t, 2) != 0 || Read<uint16_t>(t, 4) != src.size() || !cols || !total
            || total > (UINT64_MAX - dst) / unit) {
            return false;
        }
        // PURE_COPY 的 +96 是拼接维之后的倍率，前两个输入预载了完整列数。
        // SAME 分支的 +96 则直接给出等宽片长。统一用列表实长和总量交叉验证。
        const bool pure = key == 20003 || key == 20004;
        uint64_t remaining = total;
        for (size_t i = 0; i < src.size(); ++i) {
            const auto& input = src[i];
            uint64_t units = cols;
            if (pure && i < 2) {
                units = Read<uint32_t>(t, 104 + i * 4);
            } else if (pure && !MultiplyAdd(input.firstDimSize, cols, 0, units)) {
                return false;
            }
            if (units > remaining || input.elements > UINT64_MAX / width || input.elements * width != units * unit) {
                return false;
            }
            plan.push_back({input.addr, dst, units * unit});
            dst += units * unit;
            remaining -= units;
        }
        return remaining == 0;
    }

    // 生成连续分段计划。列表元素数与总量必须完全吻合，拒绝空片、越界或不等长的 SAME_LEN。
    bool CopySegments(
        const std::vector<ListTensor>& list, uint64_t base, uint64_t width, uint64_t total, bool split,
        std::vector<ComputeCopySpan>& plan)
    {
        if (list.empty() || total > (UINT64_MAX - base) / width) {
            return false;
        }
        for (const auto& item : list) {
            if (item.elements > total || (split && item.elements != list.front().elements)) {
                return false;
            }
            const auto bytes = item.elements * width;
            plan.push_back({split ? base : item.addr, split ? item.addr : base, bytes});
            base += bytes;
            total -= item.elements;
        }
        return !total;
    }

    // SplitVSlimTilingData，key 100。gSize 个输出，只有一个外层行，每片 nBlockFactorNum 个元素。
    bool DecodeSplitV(const CopyArgs& args, uint64_t width, std::vector<ComputeCopySpan>& plan)
    {
        const auto* t = args.Data(5, 136);
        if (!t || args.offsets[5] < 48 || args.offsets[3] < 48) {
            return false;
        }
        const auto parts = Read<uint64_t>(t, 8);
        const auto len = Read<uint64_t>(t, 16);
        std::vector<ListTensor> outputs;
        if (!parts || parts > 256 || !len || len > UINT64_MAX / parts || Read<uint64_t>(t, 24) != 1
            || Read<uint64_t>(t, 40) != 1 || !ReadTensorList(args, 3, outputs, true, parts)) {
            return false;
        }
        return CopySegments(outputs, Read<uint64_t>(args.base, 0), width, parts * len, true, plan);
    }

    bool SliceSpan(
        uint64_t src, uint64_t dst, uint64_t total, uint64_t start, uint64_t len, uint64_t width,
        std::vector<ComputeCopySpan>& plan)
    {
        if (!len || start > total || len > total - start || !src || total > (UINT64_MAX - src) / width) {
            return false;
        }
        plan.push_back({src + start * width, dst, len * width});
        return true;
    }

    // StridedSliceBaseTilingData，key 101。仅接受已合并为一维、正向步长 1 的连续片。
    bool DecodeStridedSliceV2(const CopyArgs& args, uint32_t blocks, uint64_t width, std::vector<ComputeCopySpan>& plan)
    {
        const auto* t = args.Data(7, 376);
        if (!t || args.offsets[7] < 64 || Read<uint16_t>(t, 48) != blocks || Read<uint16_t>(t, 50) != 1
            || Read<uint64_t>(t, 184) != 1) {
            return false;
        }
        return SliceSpan(
            Read<uint64_t>(args.base, 0), Read<uint64_t>(args.base, 40), Read<uint64_t>(t, 248), Read<uint64_t>(t, 120),
            Read<uint64_t>(t, 56), width, plan);
    }

    bool ReadDevice(uint64_t src, void* dst, size_t bytes)
    {
        return src
               && aclrtMemcpy(dst, bytes, reinterpret_cast<const void*>(src), bytes, ACL_MEMCPY_DEVICE_TO_HOST)
                      == ACL_SUCCESS;
    }

    // 设备参数区的内容可能在回放前刷新。每次重新读取地址，列表指针必须指向本次参数区。
    bool DecodeDeviceCopy(ComputeCopyType type, uint64_t addr, size_t size, std::vector<ComputeCopySpan>& plan)
    {
        if (size < 16 || size > 65536 || size % 8 || !type.UsesDeviceArgs() || !ValidWidth(type.elementBytes)) {
            return false;
        }
        std::vector<uint64_t> slots(size / 8);
        if (!ReadDevice(addr, slots.data(), size)) {
            return false;
        }
        if (type.kernel == Kernel::StridedSliceV2) {
            if (size != 64 || !type.elementsPerRow || type.contiguousElements % type.elementsPerRow) {
                return false;
            }
            uint64_t v[4]{};
            for (size_t i = 0; i < 4; ++i) {
                if (!ReadDevice(slots[i + 1], &v[i], sizeof(v[i]))) {
                    return false;
                }
            }
            const auto rows = type.contiguousElements / type.elementsPerRow;
            if (v[2] != 0 || v[3] != 1 || v[0] >= v[1] || v[1] > rows) {
                return false;
            }
            const auto len = (v[1] - v[0]) * type.elementsPerRow;
            return SliceSpan(
                       slots[0], slots[5], type.contiguousElements, v[0] * type.elementsPerRow, len, type.elementBytes,
                       plan)
                   && plan.front().bytes == type.outputBytesFromElf;
        }
        const bool split = type.kernel == Kernel::SplitV;
        const size_t slot = split ? 3 : 0;
        if ((!split && type.kernel != Kernel::ConcatD) || slots.size() <= slot || slots[slot] < addr
            || slots[slot] - addr < (split ? 32U : 16U) || slots[slot] - addr >= size || slots[slot] % 8) {
            return false;
        }
        CopyArgs args{reinterpret_cast<const uint8_t*>(slots.data()), size};
        args.offsets[slot] = slots[slot] - addr;
        std::vector<ListTensor> list;
        if (!ReadTensorList(args, slot, list, true) || (split && list.size() != type.splitOutputCount)) {
            return false;
        }
        if (split) {
            int32_t axis = -1;
            std::vector<uint64_t> sizes(list.size());
            if (!ReadDevice(slots[2], &axis, sizeof(axis)) || axis != 0
                || !ReadDevice(slots[1], sizes.data(), sizes.size() * sizeof(uint64_t))) {
                return false;
            }
            for (size_t i = 0; i < sizes.size(); ++i) {
                if (sizes[i] != list[i].elements) {
                    return false;
                }
            }
        }
        return CopySegments(list, slots[split ? 0 : 1], type.elementBytes, type.contiguousElements, split, plan);
    }

    // 查询模拟设备分配范围，保证从 addr 开始的整个搬运段均位于同一块内存内。
    bool ValidDeviceRange(uint64_t addr, uint64_t bytes)
    {
        void* base = nullptr;
        size_t size = 0;
        if (aclrtMemGetAddressRange(reinterpret_cast<void*>(addr), &base, &size) != ACL_SUCCESS) {
            return false;
        }
        auto start = reinterpret_cast<uintptr_t>(base);
        return addr >= start && bytes <= size && addr - start <= size - bytes;
    }

    // 只在本次调用内借用共享内存映射，切片的起始地址可以位于分配块内部。
    void* MapRange(uint64_t addr, size_t bytes)
    {
        return ValidDeviceRange(addr, bytes) ? GetRealPtrByAddr(reinterpret_cast<void*>(addr)) : nullptr;
    }

    template <typename T>
    bool EqualFloat(const void* x, const void* y, size_t elements, uint32_t infinity)
    {
        const auto* lhs = static_cast<const T*>(x);
        const auto* rhs = static_cast<const T*>(y);
        constexpr T magnitude = static_cast<T>(~T{0}) >> 1;
        for (size_t i = 0; i < elements; ++i) {
            const auto a = lhs[i] & magnitude;
            const auto b = rhs[i] & magnitude;
            // 任一 NaN 均不等，即使两指针相同。+0 和 -0 相等。
            if (a > infinity || b > infinity || (lhs[i] != rhs[i] && (a || b))) {
                return false;
            }
        }
        return true;
    }

    // TensorEqual 的 HostArgs 前三个槽为 x、y、out。+32 的占位符指向 +48 的 tiling。
    aclError
    LaunchTensorEqual(ComputeCopyType type, uint64_t key, uint32_t blocks, aclrtStream stream, const CopyArgs& args)
    {
        const auto width = type.elementBytes;
        if (args.size != 144 || args.offsets[4] != 48 || Read<uint64_t>(args.base, 120) != key
            || (key != kEqualNormal && key != kEqualDifferentShape && key != kEqualEmpty) || !ValidWidth(width)
            || (type.equalInfinity && width != 2 && width != 4)) {
            return ACL_ERROR_INVALID_PARAM;
        }
        const auto xAddr = Read<uint64_t>(args.base, 0);
        const auto yAddr = Read<uint64_t>(args.base, 8);
        const auto outAddr = Read<uint64_t>(args.base, 16);
        const auto elements = Read<uint64_t>(args.base, 48);
        if (!outAddr
            || (key == kEqualNormal
                && (!xAddr || !yAddr || xAddr % width || yAddr % width || !elements || elements > SIZE_MAX / width
                    || Read<uint64_t>(args.base, 56) != width || Read<uint64_t>(args.base, 64) != blocks))) {
            return ACL_ERROR_INVALID_PARAM;
        }
        const auto ret = WaitStreamTasksDone(reinterpret_cast<uint64_t>(stream));
        if (ret != ACL_SUCCESS) {
            return ret;
        }
        auto* out = static_cast<uint8_t*>(MapRange(outAddr, 1));
        if (!out) {
            return ACL_ERROR_INVALID_PARAM;
        }
        if (key != kEqualNormal) {
            *out = key == kEqualEmpty;
            return ACL_SUCCESS;
        }
        const auto bytes = elements * width;
        const auto* x = MapRange(xAddr, bytes);
        const auto* y = MapRange(yAddr, bytes);
        if (!x || !y) {
            return ACL_ERROR_INVALID_PARAM;
        }
        if (!type.equalInfinity) {
            *out = std::memcmp(x, y, bytes) == 0;
        } else if (width == 2) {
            *out = EqualFloat<uint16_t>(x, y, elements, type.equalInfinity);
        } else {
            *out = EqualFloat<uint32_t>(x, y, elements, type.equalInfinity);
        }
        HCCL_VM_INFO("TensorEqual elements={} width={} result={}", elements, width, unsigned(*out));
        return ACL_SUCCESS;
    }

    // Cast 的 +24 占位符指向 +40 的 CastTilingData，前两项为 shapeSize 和 coreNum。
    aclError LaunchCastBf16ToFp32(uint64_t key, uint32_t blocks, aclrtStream stream, const CopyArgs& args)
    {
        if (key != 0 || args.size != 72 || args.offsets[3] != 40 || Read<uint32_t>(args.base, 48) != blocks) {
            return ACL_ERROR_INVALID_PARAM;
        }
        const auto src = Read<uint64_t>(args.base, 0);
        const auto dst = Read<uint64_t>(args.base, 8);
        const auto n = Read<uint64_t>(args.base, 40);
        if (!n || n > SIZE_MAX / 4 || !src || !dst || src % 2 || dst % 4
            || (src <= dst ? dst - src < n * 2 : src - dst < n * 4)) {
            return ACL_ERROR_INVALID_PARAM;
        }
        const auto ret = WaitStreamTasksDone(reinterpret_cast<uint64_t>(stream));
        if (ret != ACL_SUCCESS) {
            return ret;
        }
        const auto* x = static_cast<const uint16_t*>(MapRange(src, n * 2));
        auto* y = static_cast<uint32_t*>(MapRange(dst, n * 4));
        if (!x || !y) {
            return ACL_ERROR_INVALID_PARAM;
        }
        for (size_t i = 0; i < n; ++i) {
            y[i] = static_cast<uint32_t>(x[i]) << 16;
        }
        HCCL_VM_INFO("Cast BF16 to FP32 elements={}", n);
        return ACL_SUCCESS;
    }

    bool ValidCopyPlan(const std::vector<ComputeCopySpan>& plan)
    {
        for (const auto& i : plan) {
            if (!i.src || !i.dst || !i.bytes || i.src > UINT64_MAX - i.bytes || i.dst > UINT64_MAX - i.bytes) {
                return false;
            }
        }
        for (const auto& i : plan) {
            for (const auto& j : plan) {
                if ((i.dst < j.src + j.bytes && j.src < i.dst + i.bytes && !(&i == &j && i.src == i.dst))
                    || (&i != &j && i.dst < j.dst + j.bytes && j.dst < i.dst + i.bytes)) {
                    return false;
                }
            }
        }
        return !plan.empty();
    }

    aclError
    SubmitCopyPlan(ComputeCopyType type, uint64_t key, aclrtStream stream, const std::vector<ComputeCopySpan>& plan)
    {
        for (const auto& span : plan) {
            if (!ValidDeviceRange(span.src, span.bytes) || !ValidDeviceRange(span.dst, span.bytes)) {
                return ACL_ERROR_INVALID_PARAM;
            }
        }
        // 整个计划校验通过后才在原流上提交。捕获时由 D2D 路径保存动作，回放时再生成任务。
        HCCL_VM_INFO("Compute copy kernel={} key={} spans={}", int(type.kernel), key, plan.size());
        for (const auto& span : plan) {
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

} // namespace

// 加载时识别入口。te_* 名称中的编译哈希可变，按名称特征、入口号和张量布局联合匹配。
// __kernel0 仅用于选择已验证的参数布局，不推断上层图模式。
ComputeCopyType IdentifyComputeCopy(std::string_view name, uint64_t entry, TensorDescriptors desc)
{
    if (!desc.data && desc.size) {
        return {};
    }
    if (name.rfind("static_kernel_TensorMove_", 0) == 0) {
        return TensorMoveLayout(desc, entry);
    }
    if (name.rfind("te_", 0) != 0) {
        return LookupOppVariant(name, entry);
    }
    constexpr std::string_view suffix = "__kernel0";
    const bool hasKernel0Suffix = name.size() >= suffix.size() && name.substr(name.size() - suffix.size()) == suffix;
    if (hasKernel0Suffix && name.rfind("te_concatd_", 0) == 0 && (entry == 20003 || entry == 20004)) {
        return ConcatDLayout(desc);
    }
    if (name.rfind("te_splitv_", 0) == 0 && entry == 100) {
        return SplitVLayout(desc, hasKernel0Suffix);
    }
    if (hasKernel0Suffix && name.rfind("te_stridedslicev2_", 0) == 0 && entry == 101) {
        return StridedSliceV2Layout(desc);
    }
    return {};
}

// 按二进制类型、入口号和占位符解码整个调用。检查地址回绕及区间重叠后再发布结果，
// 失败时保留调用者原来的 spans，避免部分成功的数据被下发。
bool ComputeCopyDecode(
    ComputeCopyType type, uint64_t key, uint32_t blocks, const void* data, size_t size,
    const aclrtPlaceHolderInfo* placeholders, size_t count, std::vector<ComputeCopySpan>& spans)
{
    CopyArgs args{static_cast<const uint8_t*>(data), size};
    std::vector<ComputeCopySpan> plan;
    const auto width = type.elementBytes;
    const bool fixedSizeMove = type.kernel == Kernel::TensorMove && type.outputBytesFromElf != 0;
    if (!ValidWidth(width) || !blocks || type.UsesDeviceArgs()
        || (!fixedSizeMove && !args.Parse(placeholders, count))) {
        return false;
    }
    bool ok = false;
    switch (type.kernel) {
        case Kernel::TensorMove:
            if (fixedSizeMove) {
                // ELF 声明 3 个指针（24 字节），1216 HostArgs 实际传入 32 字节，只读取前两个地址。
                if (!data || (size != 24 && size != 32) || count || key != width) {
                    return false;
                }
                plan.push_back({Read<uint64_t>(args.base, 0), Read<uint64_t>(args.base, 8), type.outputBytesFromElf});
                ok = true;
            } else {
                ok = key == width && count == 1 && DecodeTensorMove(args, blocks, width, plan);
            }
            break;
        case Kernel::ForeachCopy: {
            // 下标为 foreach_copy.cpp 的入口号，0 为无效入口。
            constexpr uint8_t widths[] = {0, 2, 4, 4, 2, 2, 2, 1, 1, 4, 8, 8, 1};
            ok = key < std::size(widths) && widths[key] == width && count == 3 && DecodeForeachCopy(args, width, plan);
            break;
        }
        case Kernel::SplitV:
            ok = key == 100 && count == 2 && DecodeSplitV(args, width, plan);
            break;
        case Kernel::StridedSliceV2:
            ok = key == 101 && count == 1 && DecodeStridedSliceV2(args, blocks, width, plan);
            break;
        case Kernel::ConcatD:
            ok = count == 2 && DecodeConcatD(args, key, width, plan);
            break;
        default:
            return false;
    }
    if (!ok || !ValidCopyPlan(plan)) {
        return false;
    }
    spans = std::move(plan);
    return true;
}

aclError
ComputeCopyDeviceLaunch(ComputeCopyType type, uint64_t key, aclrtStream stream, const void* deviceArgs, size_t size)
{
    std::vector<ComputeCopySpan> spans;
    if (!DecodeDeviceCopy(type, reinterpret_cast<uintptr_t>(deviceArgs), size, spans) || !ValidCopyPlan(spans)) {
        HCCL_VM_ERROR("Unsupported device copy kernel={} size={}", int(type.kernel), size);
        return ACL_ERROR_RT_FEATURE_NOT_SUPPORT;
    }
    return SubmitCopyPlan(type, key, stream, spans);
}

// HostArgs 仅在本次下发期间有效。普通搬运按区间提交 D2D，比较和转换直接读写共享内存。
aclError ComputeCopyLaunch(
    ComputeCopyType type, uint64_t key, uint32_t blocks, aclrtStream stream, const void* data, size_t size,
    const aclrtPlaceHolderInfo* placeholders, size_t count)
{
    if (type.kernel == Kernel::TensorEqual || type.kernel == Kernel::CastBf16ToFp32) {
        // batch 校验在图外执行。捕获时不能提前读取通信结果，普通 Cast 沿用跳过逻辑。
        if (graph::ShouldDeferTaskToModel(reinterpret_cast<uint64_t>(stream))) {
            return type.kernel == Kernel::TensorEqual ? ACL_ERROR_RT_FEATURE_NOT_SUPPORT : ACL_SUCCESS;
        }
        CopyArgs args{static_cast<const uint8_t*>(data), size};
        if (!blocks || count != 1 || !args.Parse(placeholders, count)) {
            return ACL_ERROR_INVALID_PARAM;
        }
        if (type.kernel == Kernel::TensorEqual) {
            return LaunchTensorEqual(type, key, blocks, stream, args);
        }
        return LaunchCastBf16ToFp32(key, blocks, stream, args);
    }

    std::vector<ComputeCopySpan> plan;
    if (!ComputeCopyDecode(type, key, blocks, data, size, placeholders, count, plan)) {
        HCCL_VM_ERROR(
            "Unsupported copy kernel={} key={} argsSize={} placeholders={}", int(type.kernel), key, size, count);
        return ACL_ERROR_RT_FEATURE_NOT_SUPPORT;
    }
    return SubmitCopyPlan(type, key, stream, plan);
}
} // namespace sim
