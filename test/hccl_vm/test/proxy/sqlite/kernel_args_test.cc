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
#include <cstdint>
#include <cstring>
#include <memory>
#include <thread>
#include <gtest/gtest.h>
#include "acl/acl_rt.h"

namespace {
class KernelArgsTest : public testing::Test {
protected:
    void SetUp() override
    {
        const uint8_t image[] = {1};
        ASSERT_EQ(aclrtBinaryLoadFromData(image, sizeof(image), nullptr, &program), ACL_SUCCESS);
        ASSERT_EQ(aclrtBinaryGetFunction(program, "args_test", &func), ACL_SUCCESS);
    }

    void TearDown() override { EXPECT_EQ(aclrtBinaryUnLoad(program), ACL_SUCCESS); }

    aclrtBinHandle program = nullptr;
    aclrtFuncHandle func = nullptr;
};

TEST_F(KernelArgsTest, ReusesStorageOnlyOnTheCallingThread)
{
    aclrtArgsHandle args = nullptr;
    aclrtParamHandle param = nullptr;
    uint32_t value = 42;
    ASSERT_EQ(aclrtKernelArgsInit(func, &args), ACL_SUCCESS);
    ASSERT_EQ(aclrtKernelArgsAppend(args, &value, sizeof(value), &param), ACL_SUCCESS);
    ASSERT_EQ(aclrtKernelArgsFinalize(args), ACL_SUCCESS);

    std::thread other([&] {
        aclrtArgsHandle local = nullptr;
        aclrtParamHandle localParam = nullptr;
        ASSERT_EQ(aclrtKernelArgsInit(func, &local), ACL_SUCCESS);
        EXPECT_NE(local, args);
        EXPECT_EQ(aclrtKernelArgsAppend(local, &value, sizeof(value), &localParam), ACL_SUCCESS);
        EXPECT_NE(localParam, param);
    });
    other.join();

    aclrtArgsHandle next = nullptr;
    ASSERT_EQ(aclrtKernelArgsInit(func, &next), ACL_SUCCESS);
    EXPECT_EQ(next, args);
    EXPECT_NE(aclrtKernelArgsParaUpdate(next, param, &value, sizeof(value)), ACL_SUCCESS);
    std::array<uint8_t, 64 * 1024> full{};
    EXPECT_EQ(aclrtKernelArgsAppend(next, full.data(), full.size(), &param), ACL_SUCCESS);
    EXPECT_NE(aclrtKernelArgsAppend(next, &value, sizeof(value), &param), ACL_SUCCESS);
}

TEST_F(KernelArgsTest, InitializesRawUserMemoryAndUpdatesWithoutOwningIt)
{
    size_t handleSize = 0;
    size_t dataSize = 0;
    ASSERT_EQ(aclrtKernelArgsGetHandleMemSize(func, &handleSize), ACL_SUCCESS);
    ASSERT_EQ(aclrtKernelArgsGetMemSize(func, 8, &dataSize), ACL_SUCCESS);
    ASSERT_GT(handleSize, 0U);
    ASSERT_EQ(dataSize, 8U);
    auto raw = std::make_unique<uint8_t[]>(handleSize);
    std::memset(raw.get(), 0xA5, handleSize);
    aclrtArgsHandle args = raw.get();
    uint32_t data[2] = {};
    uint32_t value = 7;
    aclrtParamHandle first = nullptr;
    aclrtParamHandle second = nullptr;
    ASSERT_EQ(aclrtKernelArgsInitByUserMem(func, args, data, dataSize), ACL_SUCCESS);
    ASSERT_EQ(aclrtKernelArgsAppend(args, &value, sizeof(value), &first), ACL_SUCCESS);
    ASSERT_EQ(aclrtKernelArgsAppend(args, &value, sizeof(value), &second), ACL_SUCCESS);
    ASSERT_EQ(aclrtKernelArgsFinalize(args), ACL_SUCCESS);
    aclrtArgsHandle local = nullptr;
    ASSERT_EQ(aclrtKernelArgsInit(func, &local), ACL_SUCCESS);
    EXPECT_NE(aclrtKernelArgsParaUpdate(local, first, &value, sizeof(value)), ACL_SUCCESS);
    value = 19;
    EXPECT_NE(aclrtKernelArgsParaUpdate(args, first, &value, 1), ACL_SUCCESS);
    ASSERT_EQ(aclrtKernelArgsParaUpdate(args, first, &value, sizeof(value)), ACL_SUCCESS);
    EXPECT_EQ(aclrtKernelArgsFinalize(args), ACL_SUCCESS);
    EXPECT_EQ(data[0], 19U);
    EXPECT_EQ(data[1], 7U);

    uint32_t replacement = 0;
    ASSERT_EQ(aclrtKernelArgsInitByUserMem(func, args, &replacement, sizeof(replacement)), ACL_SUCCESS);
    EXPECT_NE(aclrtKernelArgsParaUpdate(args, second, &value, sizeof(value)), ACL_SUCCESS);
    EXPECT_EQ(aclrtKernelArgsAppend(args, &value, sizeof(value), &first), ACL_SUCCESS);
    EXPECT_EQ(replacement, 19U);
}

TEST_F(KernelArgsTest, PlaceholderDataFollowsParameterSlots)
{
    size_t handleSize = 0;
    ASSERT_EQ(aclrtKernelArgsGetHandleMemSize(func, &handleSize), ACL_SUCCESS);
    auto raw = std::make_unique<uint8_t[]>(handleSize);
    aclrtArgsHandle args = raw.get();
    uint8_t data[sizeof(uint32_t) + sizeof(uint64_t) + 1] = {};
    ASSERT_EQ(aclrtKernelArgsInitByUserMem(func, args, data, sizeof(data)), ACL_SUCCESS);
    aclrtParamHandle normal = nullptr;
    aclrtParamHandle placeholder = nullptr;
    uint32_t value = 3;
    ASSERT_EQ(aclrtKernelArgsAppend(args, &value, sizeof(value), &normal), ACL_SUCCESS);
    ASSERT_EQ(aclrtKernelArgsAppendPlaceHolder(args, &placeholder), ACL_SUCCESS);
    void* addr = nullptr;
    EXPECT_NE(aclrtKernelArgsGetPlaceHolderBuffer(args, normal, 1, &addr), ACL_SUCCESS);
    EXPECT_NE(aclrtKernelArgsGetPlaceHolderBuffer(args, placeholder, 2, &addr), ACL_SUCCESS);
    ASSERT_EQ(aclrtKernelArgsGetPlaceHolderBuffer(args, placeholder, 1, &addr), ACL_SUCCESS);
    EXPECT_EQ(addr, &data[sizeof(data) - 1]);
    EXPECT_NE(aclrtKernelArgsAppendPlaceHolder(args, &placeholder), ACL_SUCCESS);
    EXPECT_EQ(aclrtKernelArgsFinalize(args), ACL_SUCCESS);
}

TEST_F(KernelArgsTest, UpdatesBetweenPlaceholdersKeepBothPayloadsIntact)
{
    size_t handleSize = 0;
    ASSERT_EQ(aclrtKernelArgsGetHandleMemSize(func, &handleSize), ACL_SUCCESS);
    auto raw = std::make_unique<uint8_t[]>(handleSize);
    aclrtArgsHandle args = raw.get();
    std::array<uint8_t, 24> data{};
    ASSERT_EQ(aclrtKernelArgsInitByUserMem(func, args, data.data(), data.size()), ACL_SUCCESS);
    aclrtParamHandle first = nullptr, normal = nullptr, last = nullptr;
    uint8_t value = 7;
    ASSERT_EQ(aclrtKernelArgsAppendPlaceHolder(args, &first), ACL_SUCCESS);
    ASSERT_EQ(aclrtKernelArgsAppend(args, &value, 1, &normal), ACL_SUCCESS);
    ASSERT_EQ(aclrtKernelArgsAppendPlaceHolder(args, &last), ACL_SUCCESS);
    void* payload = nullptr;
    ASSERT_EQ(aclrtKernelArgsGetPlaceHolderBuffer(args, first, 1, &payload), ACL_SUCCESS);
    ASSERT_EQ(payload, data.data() + 17);
    *static_cast<uint8_t*>(payload) = 11;
    ASSERT_EQ(aclrtKernelArgsGetPlaceHolderBuffer(args, last, 1, &payload), ACL_SUCCESS);
    ASSERT_EQ(payload, data.data() + 18);
    *static_cast<uint8_t*>(payload) = 12;
    ASSERT_EQ(aclrtKernelArgsFinalize(args), ACL_SUCCESS);
    EXPECT_NE(aclrtKernelArgsGetPlaceHolderBuffer(args, last, 1, &payload), ACL_SUCCESS);
    EXPECT_NE(aclrtKernelArgsParaUpdate(args, first, &value, 0), ACL_SUCCESS);
    EXPECT_NE(aclrtKernelArgsParaUpdate(args, static_cast<uint8_t*>(normal) + 1, &value, 1), ACL_SUCCESS);
    value = 9;
    ASSERT_EQ(aclrtKernelArgsParaUpdate(args, normal, &value, 1), ACL_SUCCESS);
    EXPECT_EQ(data[8], 9);
    EXPECT_EQ(data[17], 11);
    EXPECT_EQ(data[18], 12);
}

TEST_F(KernelArgsTest, DescriptorLimitAndFinalizePreventFurtherAppend)
{
    aclrtArgsHandle args = nullptr;
    aclrtParamHandle param = nullptr;
    uint8_t value = 1;
    ASSERT_EQ(aclrtKernelArgsInit(func, &args), ACL_SUCCESS);
    for (size_t i = 0; i < 128; ++i) {
        ASSERT_EQ(aclrtKernelArgsAppend(args, &value, sizeof(value), &param), ACL_SUCCESS);
    }
    EXPECT_NE(aclrtKernelArgsAppendPlaceHolder(args, &param), ACL_SUCCESS);
    ASSERT_EQ(aclrtKernelArgsInit(func, &args), ACL_SUCCESS);
    ASSERT_EQ(aclrtKernelArgsFinalize(args), ACL_SUCCESS);
    EXPECT_NE(aclrtKernelArgsAppend(args, &value, sizeof(value), &param), ACL_SUCCESS);
}
} // namespace
