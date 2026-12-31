/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <array>
#include <cstddef>
#include <cstring>
#include <string>
#include <elf.h>
#include <gtest/gtest.h>
#include <utility>
#include "compute_copy.h"

namespace sim {
TEST(ComputeCopy, UsesMetadataEntriesAndRejectsMalformedElf)
{
    struct Image {
        Elf64_Ehdr header{};
        Elf64_Shdr sections[3]{};
        uint8_t metadata[20]{};
        char names[96] = ".ascend.meta.TensorMove_5c5e58e043224cccf51a06108010ae13_high_performance_4";
    } image;
    auto& h = image.header;
    std::memcpy(h.e_ident, ELFMAG, SELFMAG);
    h.e_ident[EI_CLASS] = ELFCLASS64;
    h.e_ident[EI_DATA] = ELFDATA2LSB;
    h.e_shoff = offsetof(Image, sections);
    h.e_shnum = 3;
    h.e_shentsize = sizeof(Elf64_Shdr);
    h.e_shstrndx = 1;
    auto& table = image.sections[1];
    table.sh_type = SHT_STRTAB;
    table.sh_offset = offsetof(Image, names);
    table.sh_size = std::strlen(image.names) + 1;
    image.sections[2].sh_type = SHT_NOTE;
    // 通过公开 ACL 接口验证解析结果，避免依赖 Program 的内部存储。
    const auto lookup = [&](uint64_t key, size_t size = sizeof(Image)) {
        aclrtBinHandle program = nullptr;
        EXPECT_EQ(aclrtBinaryLoadFromData(&image, size, nullptr, &program), ACL_SUCCESS);
        aclrtFuncHandle byEntry = nullptr;
        auto ret = aclrtBinaryGetFunctionByEntry(program, key, &byEntry);
        if (ret == ACL_SUCCESS) {
            aclrtFuncHandle byName = nullptr;
            EXPECT_EQ(aclrtBinaryGetFunction(program, image.names + sizeof(".ascend.meta.") - 1, &byName), ACL_SUCCESS);
            EXPECT_EQ(byName, byEntry);
        }
        EXPECT_EQ(aclrtBinaryUnLoad(program), ACL_SUCCESS);
        return ret == ACL_SUCCESS;
    };
    EXPECT_TRUE(lookup(4));
    EXPECT_FALSE(lookup(4, table.sh_offset + table.sh_size - 1));
    // Runtime 同时解析 PROGBITS 和 NOTE 的元数据节，但忽略其他类型以及没有 .ascend.meta. 前缀的节。
    image.sections[2].sh_type = SHT_PROGBITS;
    EXPECT_TRUE(lookup(4));
    image.sections[2].sh_type = SHT_STRTAB;
    EXPECT_FALSE(lookup(4));
    image.sections[2].sh_type = SHT_NOTE;
    image.sections[2].sh_name = 1;
    EXPECT_FALSE(lookup(4));
    image.sections[2].sh_name = 0;
    // 显式入口优先，0 是合法的入口，禁用的入口不可按编号查询。
    image.sections[2].sh_offset = offsetof(Image, metadata);
    image.sections[2].sh_size = sizeof(image.metadata);
    image.metadata[0] = 14;
    image.metadata[2] = 12;
    EXPECT_TRUE(lookup(0));
    EXPECT_FALSE(lookup(4));
    image.metadata[8] = 8;
    EXPECT_TRUE(lookup(8));
    // TLV 14 之后仍须扫描张量描述。截断的 TLV 4 不能注册该函数。
    image.metadata[16] = 4;
    image.metadata[18] = 1;
    EXPECT_FALSE(lookup(8));
    image.metadata[18] = 0;
    image.metadata[4] = 0x80;
    EXPECT_FALSE(lookup(8));
    EXPECT_FALSE(lookup(4));
    image.metadata[4] = 1;
    EXPECT_FALSE(lookup(8));
    image.metadata[4] = 0;
    image.metadata[2] = 13;
    EXPECT_FALSE(lookup(8));
    image.sections[2].sh_size = 0;
    image.names[table.sh_size - 2] = 'x';
    EXPECT_FALSE(lookup(4));
    image.names[table.sh_size - 2] = '4';
    --table.sh_size;
    EXPECT_FALSE(lookup(4));
    h.e_shoff = UINT64_MAX;
    EXPECT_FALSE(lookup(4));
}

TEST(ComputeCopy, StaticTensorMoveValidatesBothDescriptorsAndUsesOnlyThreePointers)
{
    struct Image {
        Elf64_Ehdr header{};
        Elf64_Shdr sections[3]{};
        uint8_t meta[128]{};
        char name[64] = ".ascend.meta.static_kernel_TensorMove_test__kernel0";
    } image;
    auto& h = image.header;
    std::memcpy(h.e_ident, ELFMAG, SELFMAG);
    h.e_ident[EI_CLASS] = ELFCLASS64;
    h.e_ident[EI_DATA] = ELFDATA2LSB;
    h.e_shoff = offsetof(Image, sections);
    h.e_shnum = 3;
    h.e_shentsize = sizeof(Elf64_Shdr);
    h.e_shstrndx = 1;
    auto& names = image.sections[1];
    names.sh_type = SHT_STRTAB;
    names.sh_offset = offsetof(Image, name);
    names.sh_size = sizeof(image.name);
    auto& note = image.sections[2];
    note.sh_type = SHT_NOTE;
    note.sh_offset = offsetof(Image, meta);
    note.sh_size = sizeof(image.meta);
    // 类型 4 中包含输入、输出两个 [1, 262144] FP32 描述和 32 字节的 workspace。
    image.meta[0] = 4;
    image.meta[2] = 108;
    for (int i = 0; i < 2; ++i) {
        auto* desc = image.meta + 4 + 44 * i;
        desc[1] = desc[3] = 5;
        desc[9] = 1;
        desc[11] = 2 + i;
        desc[17] = 16;
        desc[27] = 2;
        desc[35] = 1;
        desc[41] = 4;
    }
    image.meta[92 + 11] = 4;
    image.meta[92 + 19] = 32;
    image.meta[112] = 14;
    image.meta[114] = 12;
    image.meta[120] = 4;
    const char* name = image.name + sizeof(".ascend.meta.") - 1;
    const auto identify = [&] {
        return IdentifyComputeCopy(name, 4, {image.meta + 4, 108});
    };
    const auto type = identify();
    ASSERT_EQ(type.kernel, ComputeCopyKernel::TensorMove);
    EXPECT_EQ(type.outputBytesFromElf, 1048576U);

    // 先按名再按 entry 查询。两个 Load 互不影响，销毁输入描述符后程序仍可使用。
    auto descriptor = aclrtCreateBinary(&image, sizeof(image));
    ASSERT_NE(descriptor, nullptr);
    aclrtBinHandle first = nullptr;
    aclrtBinHandle second = nullptr;
    ASSERT_EQ(aclrtBinaryLoad(descriptor, &first), ACL_SUCCESS);
    ASSERT_EQ(aclrtBinaryLoad(descriptor, &second), ACL_SUCCESS);
    EXPECT_NE(first, second);
    ASSERT_EQ(aclrtDestroyBinary(descriptor), ACL_SUCCESS);
    aclrtFuncHandle byName = nullptr;
    aclrtFuncHandle byEntry = nullptr;
    ASSERT_EQ(aclrtBinaryGetFunction(first, name, &byName), ACL_SUCCESS);
    ASSERT_EQ(aclrtBinaryGetFunctionByEntry(first, 4, &byEntry), ACL_SUCCESS);
    EXPECT_EQ(byName, byEntry);
    ASSERT_EQ(aclrtBinaryUnLoad(first), ACL_SUCCESS);
    EXPECT_EQ(aclrtBinaryGetFunction(first, name, &byName), ACL_ERROR_INVALID_PARAM);
    EXPECT_EQ(aclrtBinaryGetFunctionByEntry(first, 4, &byEntry), ACL_ERROR_INVALID_PARAM);
    ASSERT_EQ(aclrtBinaryGetFunctionByEntry(second, 4, &byEntry), ACL_SUCCESS);
    ASSERT_EQ(aclrtBinaryUnLoad(second), ACL_SUCCESS);

    uint64_t args[] = {0x100000, 0x200000, 0};
    std::vector<ComputeCopySpan> spans;
    ASSERT_TRUE(ComputeCopyDecode(type, 4, 5, args, sizeof(args), nullptr, 0, spans));
    ASSERT_EQ(spans.size(), 1U);
    EXPECT_EQ(spans.front().bytes, 1048576U);
    uint64_t hostArgs[] = {args[0], args[1], 0, 0};
    ASSERT_TRUE(ComputeCopyDecode(type, 4, 5, hostArgs, sizeof(hostArgs), nullptr, 0, spans));
    EXPECT_EQ(spans.front().src, args[0]);
    EXPECT_EQ(spans.front().dst, args[1]);
    EXPECT_FALSE(ComputeCopyDecode(type, 4, 5, args, 16, nullptr, 0, spans));
    image.meta[48 + 17] = 8;
    EXPECT_EQ(identify().kernel, ComputeCopyKernel::Unknown);
    image.meta[4 + 17] = 8;
    EXPECT_EQ(identify().kernel, ComputeCopyKernel::Unknown);
    image.meta[4 + 27] = 255;
    EXPECT_EQ(identify().kernel, ComputeCopyKernel::Unknown);
}

TEST(ComputeCopy, GenericKernelUsesTilingKeyAndBoundedSymbolName)
{
    struct Image {
        Elf64_Ehdr header{};
        Elf64_Shdr sections[4]{};
        Elf64_Sym symbol{};
        uint16_t metadata[8]{14, 12, 0, 0, 3};
        char names[64] = ".ascend.meta.Fill_3\0Fill";
    } image;
    auto& h = image.header;
    std::memcpy(h.e_ident, ELFMAG, SELFMAG);
    h.e_ident[EI_CLASS] = ELFCLASS64;
    h.e_ident[EI_DATA] = ELFDATA2LSB;
    h.e_shoff = offsetof(Image, sections);
    h.e_shnum = 4;
    h.e_shentsize = sizeof(Elf64_Shdr);
    h.e_shstrndx = 1;
    auto& table = image.sections[1];
    table.sh_type = SHT_STRTAB;
    table.sh_offset = offsetof(Image, names);
    table.sh_size = sizeof(".ascend.meta.Fill_3\0Fill");
    auto& symbols = image.sections[2];
    symbols.sh_type = SHT_SYMTAB;
    symbols.sh_link = 1;
    symbols.sh_offset = offsetof(Image, symbol);
    symbols.sh_size = symbols.sh_entsize = sizeof(Elf64_Sym);
    image.symbol.st_info = STT_FUNC;
    image.symbol.st_shndx = 3;
    image.symbol.st_value = 42;
    image.symbol.st_name = sizeof(".ascend.meta.Fill_3");
    image.sections[3].sh_type = SHT_NOTE;
    image.sections[3].sh_offset = offsetof(Image, metadata);
    image.sections[3].sh_size = sizeof(image.metadata);

    aclrtBinHandle program = nullptr;
    ASSERT_EQ(aclrtBinaryLoadFromData(&image, sizeof(image), nullptr, &program), ACL_SUCCESS);
    aclrtFuncHandle byName = nullptr;
    aclrtFuncHandle byEntry = nullptr;
    ASSERT_EQ(aclrtBinaryGetFunction(program, "Fill_3", &byName), ACL_SUCCESS);
    ASSERT_EQ(aclrtBinaryGetFunctionByEntry(program, 3, &byEntry), ACL_SUCCESS);
    EXPECT_EQ(byName, byEntry);
    EXPECT_EQ(IdentifyComputeCopy("Fill_3", 3).kernel, ComputeCopyKernel::Unknown);
    // st_value 不是入口号。未知 entry 仅借用符号名称，不能与已注册函数或其他未知入口混用。
    aclrtFuncHandle fallback = nullptr;
    ASSERT_EQ(aclrtBinaryGetFunctionByEntry(program, 42, &fallback), ACL_SUCCESS);
    EXPECT_NE(fallback, byEntry);
    char buffer[32]{};
    ASSERT_EQ(aclrtGetFunctionName(fallback, sizeof(buffer), buffer), ACL_SUCCESS);
    EXPECT_STREQ(buffer, "Fill");
    ASSERT_EQ(aclrtBinaryGetFunctionByEntry(program, 43, &byEntry), ACL_SUCCESS);
    EXPECT_NE(fallback, byEntry);
    ASSERT_EQ(aclrtBinaryGetFunctionByEntry(program, 42, &byEntry), ACL_SUCCESS);
    EXPECT_EQ(fallback, byEntry);
    ASSERT_EQ(aclrtBinaryUnLoad(program), ACL_SUCCESS);
    --table.sh_size;
    ASSERT_EQ(aclrtBinaryLoadFromData(&image, sizeof(image), nullptr, &program), ACL_SUCCESS);
    EXPECT_EQ(aclrtBinaryGetFunctionByEntry(program, 42, &fallback), ACL_ERROR_RT_FEATURE_NOT_SUPPORT);
    EXPECT_EQ(fallback, nullptr);
    ASSERT_EQ(aclrtBinaryUnLoad(program), ACL_SUCCESS);
}

TEST(ComputeCopy, RecognizesOnlySupportedVariants)
{
    const std::string prefix = "TensorMove_5c5e58e043224cccf51a06108010ae13_high_performance_";
    const auto type = IdentifyComputeCopy(prefix + "4", 4);
    EXPECT_EQ(type.kernel, ComputeCopyKernel::TensorMove);
    EXPECT_EQ(type.elementBytes, 4U);
    EXPECT_EQ(IdentifyComputeCopy(prefix + "x", 4).kernel, ComputeCopyKernel::Unknown);
    EXPECT_EQ(IdentifyComputeCopy(prefix, 4).kernel, ComputeCopyKernel::Unknown);
}

TEST(ComputeCopy, TensorEqualAndCastRequireMatchingOppEntry)
{
    const std::string prefix = "TensorEqual_493c5303765d8d03bed3dd3e01206ee8_high_performance_";
    for (uint64_t key : {121, 111, 101}) {
        const auto name = prefix + std::to_string(key) + "_mix_aiv";
        const auto type = IdentifyComputeCopy(name, key);
        EXPECT_EQ(type.kernel, ComputeCopyKernel::TensorEqual);
        EXPECT_EQ(type.elementBytes, 2U);
        EXPECT_EQ(type.equalInfinity, 0x7c00U);
        EXPECT_FALSE(type.UsesDeviceArgs());
        EXPECT_EQ(IdentifyComputeCopy(name, key + 1).kernel, ComputeCopyKernel::Unknown);
    }
    EXPECT_EQ(IdentifyComputeCopy(prefix + "121_mix_aiv", 111).kernel, ComputeCopyKernel::Unknown);
    EXPECT_EQ(IdentifyComputeCopy(prefix + "121", 121).kernel, ComputeCopyKernel::Unknown);
    EXPECT_EQ(
        IdentifyComputeCopy("TensorEqual_unknown_high_performance_121_mix_aiv", 121).kernel,
        ComputeCopyKernel::Unknown);
    constexpr auto cast = "Cast_b2717900ea7de2d41ea9c63d23aa269b_high_performance_0";
    EXPECT_EQ(IdentifyComputeCopy(cast, 0).kernel, ComputeCopyKernel::CastBf16ToFp32);
    EXPECT_EQ(IdentifyComputeCopy(cast, 1).kernel, ComputeCopyKernel::Unknown);
}

TEST(ComputeCopy, MultipleEntriesInOneProgramKeepStableHandles)
{
    struct Image {
        Elf64_Ehdr header{};
        Elf64_Shdr sections[5]{};
        char names[128] = ".ascend.meta.Fill_2\0.ascend.meta.Fill_3\0.ascend.meta.Other_2";
    } image;
    auto& h = image.header;
    std::memcpy(h.e_ident, ELFMAG, SELFMAG);
    h.e_ident[EI_CLASS] = ELFCLASS64;
    h.e_ident[EI_DATA] = ELFDATA2LSB;
    h.e_shoff = offsetof(Image, sections);
    h.e_shnum = 5;
    h.e_shentsize = sizeof(Elf64_Shdr);
    h.e_shstrndx = 1;
    auto& table = image.sections[1];
    table.sh_type = SHT_STRTAB;
    table.sh_offset = offsetof(Image, names);
    table.sh_size = sizeof(image.names);
    for (size_t i = 2; i < h.e_shnum; ++i) {
        image.sections[i].sh_type = SHT_NOTE;
        image.sections[i].sh_name = (i - 2) * sizeof(".ascend.meta.Fill_2");
    }
    aclrtBinHandle program = nullptr;
    ASSERT_EQ(aclrtBinaryLoadFromData(&image, sizeof(image), nullptr, &program), ACL_SUCCESS);
    std::memset(image.names, 0, sizeof(image.names));
    aclrtFuncHandle first = nullptr;
    aclrtFuncHandle next = nullptr;
    ASSERT_EQ(aclrtBinaryGetFunctionByEntry(program, 2, &first), ACL_SUCCESS);
    ASSERT_EQ(aclrtBinaryGetFunctionByEntry(program, 3, &next), ACL_SUCCESS);
    ASSERT_NE(first, next);
    aclrtFuncHandle fn = nullptr;
    // 重复 entry 优先使用首次登记的函数。后续补注册更多函数也不能改变已有句柄。
    ASSERT_EQ(aclrtBinaryGetFunction(program, "Other_2", &fn), ACL_SUCCESS);
    EXPECT_NE(first, fn);
    for (int i = 0; i < 64; ++i) {
        auto name = "aiv_op_" + std::to_string(i);
        ASSERT_EQ(aclrtBinaryGetFunction(program, name.c_str(), &fn), ACL_SUCCESS);
    }
    ASSERT_EQ(aclrtBinaryGetFunction(program, "Fill_2", &fn), ACL_SUCCESS);
    EXPECT_EQ(fn, first);
    ASSERT_EQ(aclrtBinaryGetFunction(program, "Fill_3", &fn), ACL_SUCCESS);
    EXPECT_EQ(fn, next);
    ASSERT_EQ(aclrtBinaryUnLoad(program), ACL_SUCCESS);
}

TEST(ComputeCopy, TensorMoveHandlesShortLastCoreAndRejectsInvalidLengths)
{
    // 三个核，普通核各循环两次，尾核只剩五个元素。
    uint64_t args[13]{0x1000, 0x2000, 0, 0, 0, 64, 3, 2, 1, 32, 5, 4};
    aclrtPlaceHolderInfo tiling{24, 40};
    std::vector<ComputeCopySpan> plan;
    auto decode = [&] {
        return ComputeCopyDecode({ComputeCopyKernel::TensorMove, 4}, 4, 3, args, sizeof(args), &tiling, 1, plan);
    };
    ASSERT_TRUE(decode());
    ASSERT_EQ(plan.size(), 1U);
    EXPECT_EQ(plan[0].bytes, 532U);
    for (uint64_t width : {1, 2, 4, 8}) {
        args[11] = width;
        ASSERT_TRUE(
            ComputeCopyDecode({ComputeCopyKernel::TensorMove, width}, width, 3, args, sizeof(args), &tiling, 1, plan));
        EXPECT_EQ(plan[0].bytes, 133 * width);
    }
    EXPECT_FALSE(decode());
    args[11] = 4;
    args[1] = 0x1001;
    EXPECT_FALSE(decode());
    args[1] = 0x2000;
    args[7] = UINT64_MAX;
    EXPECT_FALSE(decode());
    args[7] = 2;
    args[9] = UINT64_MAX / 4;
    EXPECT_FALSE(decode()); // 完整块加尾块时溢出。
    args[9] = UINT64_MAX / 8;
    EXPECT_FALSE(decode()); // 元素数合法，换算字节时溢出。
    args[9] = 32;
    tiling.dataOffset = 48;
    EXPECT_FALSE(decode());
}

TEST(ComputeCopy, ForeachCopyUsesBothPointerTablesAndChecksAllLengths)
{
    // 两个列表各含两个长度不同的一维张量，切分参数紧随其后。
    uint64_t args[5 + 7 + 7 + 383]{};
    aclrtPlaceHolderInfo ph[]{{8, 96}, {0, 40}, {24, 152}};
    for (auto start : {5, 12}) {
        args[start] = 40;
        args[start + 1] = args[start + 3] = 1;
        args[start + 2] = 3;
        args[start + 4] = 7;
    }
    args[10] = 0x1000;
    args[11] = 0x2000;
    args[17] = 0x3000;
    args[18] = 0x4000;
    args[20] = 3;
    args[21] = 7;
    std::vector<ComputeCopySpan> plan;
    auto decode = [&] {
        return ComputeCopyDecode({ComputeCopyKernel::ForeachCopy, 4}, 2, 1, args, sizeof(args), ph, 3, plan);
    };
    ASSERT_TRUE(decode());
    ASSERT_EQ(plan.size(), 2U);
    EXPECT_EQ(plan[0].src, 0x1000U);
    EXPECT_EQ(plan[1].dst, 0x4000U);
    EXPECT_EQ(plan[0].bytes, 12U);
    EXPECT_EQ(plan[1].bytes, 28U);
    const uint64_t widths[] = {0, 2, 4, 4, 2, 2, 2, 1, 1, 4, 8, 8, 1};
    for (uint64_t key = 1; key <= 12; ++key) {
        ASSERT_TRUE(
            ComputeCopyDecode({ComputeCopyKernel::ForeachCopy, widths[key]}, key, 1, args, sizeof(args), ph, 3, plan));
        EXPECT_EQ(plan[1].bytes, 7 * widths[key]);
    }
    EXPECT_FALSE(ComputeCopyDecode({ComputeCopyKernel::ForeachCopy, 4}, 13, 1, args, sizeof(args), ph, 3, plan));
    EXPECT_FALSE(ComputeCopyDecode({ComputeCopyKernel::ForeachCopy, 4}, 1, 1, args, sizeof(args), ph, 3, plan));
    args[21] = 8;
    EXPECT_FALSE(decode());
    args[21] = 7;
    args[18] = args[10];
    EXPECT_FALSE(decode());
    args[18] = 0x4000;
    ph[0].dataOffset = 40;
    EXPECT_FALSE(decode());
}

TEST(ComputeCopy, ConcatDConcatenatesSingleRowsInListOrder)
{
    uint64_t args[5 + 9 + 152]{0, 0x3000, 0, 0, 0, 56, 2, 1, 16, 2, 1, 16, 0x2000, 0x1000};
    aclrtPlaceHolderInfo ph[]{{0, 40}, {24, 112}};
    args[25] = 32;
    args[26] = 16;
    args[27] = (16ULL << 32) | 16; // PURE_COPY 的前两个预载长度。
    std::vector<ComputeCopySpan> plan;
    auto decode = [&](int key) {
        return ComputeCopyDecode({ComputeCopyKernel::ConcatD, 4}, key, 1, args, sizeof(args), ph, 2, plan);
    };
    // ACLGraph ReduceScatter 的 64K 和 1M 输入都使用 32114，ubSplitDim1 分别为 0 和 1。
    for (auto [key, ubSplitDim1] : {std::pair{32114, 0}, std::pair{32114, 1}, std::pair{20004, 0}}) {
        args[14] = 0x4000200000000ULL + ubSplitDim1;
        ASSERT_TRUE(decode(key));
        ASSERT_EQ(plan.size(), 2U);
        EXPECT_EQ(plan[0].src, 0x2000U);
        EXPECT_EQ(plan[1].src, 0x1000U);
        EXPECT_EQ(plan[1].dst, 0x3040U);
        EXPECT_EQ(plan[1].bytes, 64U);
    }
    args[14] = 0x4000200000002ULL;
    EXPECT_FALSE(decode(32114));
    // 逻辑宽度与搬运单位可能不同，分别复现 Gather 中的长度表和字节流。
    args[14] = 0x4000200000000ULL;
    args[25] = 64;
    args[26] = 32;
    ASSERT_TRUE(ComputeCopyDecode({ComputeCopyKernel::ConcatD, 8}, 22314, 1, args, sizeof(args), ph, 2, plan));
    EXPECT_EQ(plan[1].bytes, 128U);
    args[14] = 0x2000200000000ULL;
    args[25] = 16;
    args[26] = 8;
    ASSERT_TRUE(ComputeCopyDecode({ComputeCopyKernel::ConcatD, 1}, 22312, 1, args, sizeof(args), ph, 2, plan));
    EXPECT_EQ(plan[1].bytes, 16U);
    EXPECT_FALSE(decode(22312));
    args[14] = 0x4000200000000ULL;
    args[25] = 32;
    args[26] = 16;
    EXPECT_FALSE(decode(42));
    args[7] = 2;
    args[8] = 8;
    EXPECT_FALSE(decode(20004));
    args[5] = UINT64_MAX - 7;
    EXPECT_FALSE(decode(20004));
}

TEST(ComputeCopy, StaticConcatChecksListAndOutputMetadata)
{
    // TLV 4 载荷，输入列表和输出的每元素字节数必须吻合。
    uint8_t desc[64]{};
    desc[9] = 3;
    desc[11] = 2;
    std::memset(desc + 12, 0xff, 8);
    desc[37] = 1;
    desc[39] = 3;
    desc[55] = 1;
    desc[63] = 16;
    auto identify = [&](size_t size) {
        return IdentifyComputeCopy("te_concatd_test__kernel0", 20004, {desc, size});
    };
    for (uint64_t width : {1, 2, 4, 8}) {
        desc[27] = 8 * width;
        desc[47] = 16 * width;
        const auto type = identify(sizeof(desc));
        ASSERT_EQ(type.kernel, ComputeCopyKernel::ConcatD);
        EXPECT_EQ(type.elementBytes, width);
        EXPECT_EQ(type.contiguousElements, 16U);
        EXPECT_TRUE(type.UsesDeviceArgs());
    }
    EXPECT_EQ(identify(63).kernel, ComputeCopyKernel::Unknown);
    desc[27] = 16;
    EXPECT_EQ(identify(sizeof(desc)).kernel, ComputeCopyKernel::Unknown);
}

TEST(ComputeCopy, PureCopyUsesPreloadedLengthsAndAxisMultiplier)
{
    // 一维输入 [16]，sameShapeTensorDim1=1。原来的等宽判断会误拒绝。
    uint64_t a[5 + 152 + 13]{0, 0x8000};
    aclrtPlaceHolderInfo ph[]{{0, 1256}, {24, 40}};
    a[16] = 64;
    a[17] = 1;
    a[18] = 16 | (16ULL << 32);
    auto* list = a + 157;
    list[0] = 72;
    for (int i = 0; i < 4; ++i) {
        list[1 + 2 * i] = 0x100000001ULL;
        list[2 + 2 * i] = 16;
        list[9 + i] = 0x1000 + i * 256;
    }
    std::vector<ComputeCopySpan> plan;
    auto decode = [&](uint64_t key, uint64_t width = 4) {
        a[5] = (width << 48) | (4ULL << 32);
        return ComputeCopyDecode({ComputeCopyKernel::ConcatD, width}, key, 64, a, sizeof(a), ph, 2, plan);
    };
    for (uint64_t width : {1, 2, 4, 8}) {
        for (uint64_t key : {20003, 20004}) {
            ASSERT_TRUE(decode(key, width));
            ASSERT_EQ(plan.size(), 4U);
            EXPECT_EQ(plan.back().dst, 0x8000 + 48 * width);
            EXPECT_EQ(plan.back().bytes, 16 * width);
        }
    }
    a[17] = UINT64_MAX;
    EXPECT_FALSE(decode(20004));
    a[17] = 1;
    ++a[18];
    EXPECT_FALSE(decode(20004));
    --a[18];
    ++a[16];
    EXPECT_FALSE(decode(20004));
    EXPECT_EQ(plan.size(), 4U);
}

TEST(ComputeCopy, SplitVUsesActiveOutputCountAndChecksWholePlan)
{
    uint64_t a[6 + 17 + 12]{0x1000};
    aclrtPlaceHolderInfo ph[]{{24, 184}, {40, 48}};
    a[7] = 2;
    a[8] = 16;
    a[9] = a[11] = 1;
    auto* out = a + 23;
    out[0] = 80;
    out[1] = out[3] = 1;
    out[2] = out[4] = 16;
    out[10] = 0x2000;
    out[11] = 0x3000;
    std::vector<ComputeCopySpan> plan;
    auto decode = [&](uint64_t width = 4) {
        return ComputeCopyDecode({ComputeCopyKernel::SplitV, width}, 100, 1, a, sizeof(a), ph, 2, plan);
    };
    for (uint64_t width : {1, 2, 4, 8}) {
        ASSERT_TRUE(decode(width));
        ASSERT_EQ(plan.size(), 2U);
        EXPECT_EQ(plan.back().src, 0x1000 + 16 * width);
        EXPECT_EQ(plan.back().dst, 0x3000U);
        EXPECT_EQ(plan.back().bytes, 16 * width);
    }
    out[11] = out[10] + 4;
    EXPECT_FALSE(decode());
    out[11] = 0x3000;
    ++out[4];
    EXPECT_FALSE(decode());
    --out[4];
    a[9] = 2;
    EXPECT_FALSE(decode());
    a[9] = 1;
    a[7] = 3;
    EXPECT_FALSE(decode());
    EXPECT_EQ(plan.back().dst, 0x3000U);
}

// 48 个元素中从第 36 个偏移开始取 12 个，4 个核，步长为 1。
static std::array<uint64_t, 55> DenseSliceArgs()
{
    std::array<uint64_t, 55> a{0x1000, 0, 0, 0, 0, 0x4000};
    a[14] = 0x10004;
    a[15] = 12;
    a[23] = 36;
    a[31] = 1;
    a[39] = 48;
    return a;
}

TEST(ComputeCopy, SliceVariantsUseElementWidthForBothOffsetAndLength)
{
    // 相同的 101 入口和 tiling，索引类型不改变数据宽度。
    constexpr struct {
        const char* id;
        uint64_t width;
    } cases[] = {
        {"7490650dd97f5e4548021cb4506f0d4e", 1}, {"8718d91a23117e913953e3ab89948c4b", 1},
        {"254d839ed33e44f451e85119dab0fa8f", 2}, {"fe1356028fd63a9c01264cc463911705", 2},
        {"aef728132f2d1812781b44bc51eff970", 4}, {"b158827c9d53cd3fa3485ce82fa44431", 4},
        {"2286343e1d5d50d060c7ea95ad350475", 8}, {"cdf37eb65b6890974d5e7534bdcdf716", 8},
    };
    auto a = DenseSliceArgs();
    aclrtPlaceHolderInfo ph{56, 64};
    for (const auto& item : cases) {
        SCOPED_TRACE(item.id);
        const auto name = std::string("StridedSliceV2_") + item.id + "_high_performance_101";
        const auto type = IdentifyComputeCopy(name, 101);
        ASSERT_EQ(type.kernel, ComputeCopyKernel::StridedSliceV2);
        ASSERT_EQ(type.elementBytes, item.width);
        std::vector<ComputeCopySpan> plan;
        ASSERT_TRUE(ComputeCopyDecode(type, 101, 4, a.data(), sizeof(a), &ph, 1, plan));
        ASSERT_EQ(plan.size(), 1U);
        EXPECT_EQ(plan[0].src, a[0] + 36 * item.width);
        EXPECT_EQ(plan[0].bytes, 12 * item.width);
        EXPECT_FALSE(ComputeCopyDecode(type, 102, 4, a.data(), sizeof(a), &ph, 1, plan));
    }
    EXPECT_EQ(
        IdentifyComputeCopy("StridedSliceV2_unknown_high_performance_101", 101).kernel, ComputeCopyKernel::Unknown);
}

TEST(ComputeCopy, DynamicSplitUsesListWidthAndValidatesEachInput)
{
    uint8_t desc[88]{};
    for (size_t i = 0; i < 4; ++i) {
        auto* p = desc + 20 * i;
        p[9] = i == 3 ? 3 : 1;
        p[11] = i == 3 ? 3 : 2;
        std::memset(p + 12, 0xff, 8);
    }
    auto identify = [&](size_t size) {
        return IdentifyComputeCopy("te_splitv_hash_100", 100, {desc, size});
    };
    for (uint64_t width : {1, 2, 4, 8}) {
        desc[87] = width * 8;
        const auto type = identify(sizeof(desc));
        ASSERT_EQ(type.kernel, ComputeCopyKernel::SplitV);
        EXPECT_EQ(type.elementBytes, width);
        EXPECT_FALSE(type.UsesDeviceArgs());
    }
    EXPECT_EQ(identify(87).kernel, ComputeCopyKernel::Unknown);
    desc[87] = 4;
    EXPECT_EQ(identify(sizeof(desc)).kernel, ComputeCopyKernel::Unknown);
    desc[87] = 8;
    desc[31] = 3;
    EXPECT_EQ(identify(sizeof(desc)).kernel, ComputeCopyKernel::Unknown);
}

TEST(ComputeCopy, SliceValidatesDenseIntervalAndTilingBounds)
{
    auto a = DenseSliceArgs();
    aclrtPlaceHolderInfo ph{56, 64};
    const auto type = IdentifyComputeCopy("StridedSliceV2_aef728132f2d1812781b44bc51eff970_high_performance_101", 101);
    std::vector<ComputeCopySpan> plan;
    auto decode = [&] {
        return ComputeCopyDecode(type, 101, 4, a.data(), sizeof(a), &ph, 1, plan);
    };
    ASSERT_TRUE(decode());
    ASSERT_EQ(plan.size(), 1U);
    EXPECT_EQ(plan[0].src, 0x1090U);
    EXPECT_EQ(plan[0].bytes, 48U);
    a[31] = 2;
    EXPECT_FALSE(decode());
    a[31] = 1;
    ++a[23];
    EXPECT_FALSE(decode());
    --a[23];
    a[14] = 0x20004;
    EXPECT_FALSE(decode());
    a[14] = 0x10004;
    ph.dataOffset += 8;
    EXPECT_FALSE(decode());
}
} // namespace sim
