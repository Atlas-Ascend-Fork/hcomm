/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include <cstring>
#include <iostream>
#include <array>
#include <limits>
#include <string>
#include <vector>
#include <mockcpp/mokc.h>
#include <mockcpp/mockcpp.hpp>

#include "gtest/gtest.h"
#include "binary_stream.h"

using namespace Hccl;

class BinaryStreamTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "BinaryStream tests set up." << std::endl; }

    static void TearDownTestCase() { std::cout << "BinaryStream tests tear down." << std::endl; }

    virtual void SetUp() { std::cout << "A Test case in BinaryStream SetUP" << std::endl; }

    virtual void TearDown()
    {
        GlobalMockObject::verify();
        std::cout << "A Test case in BinaryStream TearDown" << std::endl;
    }
};

TEST_F(BinaryStreamTest, test_binarystream_input)
{
    BinaryStream bs;
    char varChar = 'r', varCharOut;
    unsigned varUChar = 0x78, varUCharOut;
    int varInt = 2344, varIntOut;
    unsigned int varUInt = 3427897, varUIntOut;
    char varArray[8]{"ui83jks"}, varArrayOut[8];

    bs << varChar << varUChar << varInt << varUInt << varArray;

    bs >> varCharOut >> varUCharOut >> varIntOut >> varUIntOut >> varArrayOut;

    EXPECT_EQ(varChar, varCharOut);
    EXPECT_EQ(varUChar, varUCharOut);
    EXPECT_EQ(varInt, varIntOut);
    EXPECT_EQ(varUInt, varUIntOut);
    EXPECT_EQ(strcmp(varArray, varArrayOut), 0);
}

TEST_F(BinaryStreamTest, test_binarystream_dump)
{
    BinaryStream bs;
    unsigned char bytes[10]{0x92, 0x3e, 0x8e, 0x45, 0xa7, 0xc3, 0x4d, 0xff, 0x3e, 0xa3};

    for (auto byte : bytes) {
        bs << byte;
    }
    std::vector<char> buf;
    bs.Dump(buf);
    EXPECT_EQ(memcmp(buf.data(), bytes, sizeof(bytes)), 0);
}

TEST_F(BinaryStreamTest, test_binarystream_vector_roundtrip)
{
    std::vector<u32> src = {1, 2, 3, 4, 5};
    BinaryStream writer;
    writer << src;
    std::vector<char> data;
    writer.Dump(data);

    BinaryStream reader(data);
    std::vector<u32> dst;
    reader >> dst;
    EXPECT_FALSE(reader.IsReadFailed());
    EXPECT_EQ(dst, src);
}

TEST_F(BinaryStreamTest, test_binarystream_string_roundtrip)
{
    std::string src = "hello world";
    BinaryStream writer;
    writer << src;
    std::vector<char> data;
    writer.Dump(data);

    BinaryStream reader(data);
    std::string dst;
    reader >> dst;
    EXPECT_FALSE(reader.IsReadFailed());
    EXPECT_EQ(dst, src);
}

TEST_F(BinaryStreamTest, test_binarystream_vector_read_exhausted_boundary)
{
    std::vector<u32> src = {7, 8, 9};
    BinaryStream writer;
    writer << src;
    std::vector<char> data;
    writer.Dump(data);

    BinaryStream reader(data);
    std::vector<u32> dst;
    reader >> dst;
    EXPECT_FALSE(reader.IsReadFailed());
    EXPECT_EQ(static_cast<long long>(reader.GetRemainingSize()), 0);
    EXPECT_EQ(dst, src);
}

TEST_F(BinaryStreamTest, test_binarystream_vector_read_large_count_clear)
{
    std::vector<char> data(sizeof(size_t), 0);
    size_t huge = std::numeric_limits<size_t>::max();
    std::memcpy(data.data(), &huge, sizeof(size_t));

    BinaryStream reader(data);
    std::vector<u32> dst;
    reader >> dst;
    EXPECT_TRUE(reader.IsReadFailed());
    EXPECT_TRUE(dst.empty());
}

TEST_F(BinaryStreamTest, test_binarystream_vector_read_item_larger_than_remaining_clear)
{
    std::vector<char> data(sizeof(size_t) + 8, 0);
    size_t count = 2;
    std::memcpy(data.data(), &count, sizeof(size_t));

    BinaryStream reader(data);
    std::vector<std::array<char, 64>> dst;
    reader >> dst;
    EXPECT_TRUE(reader.IsReadFailed());
    EXPECT_TRUE(dst.empty());
}

TEST_F(BinaryStreamTest, test_binarystream_string_read_large_length_clear)
{
    std::vector<char> data(sizeof(size_t), 0);
    size_t huge = std::numeric_limits<size_t>::max();
    std::memcpy(data.data(), &huge, sizeof(size_t));

    BinaryStream reader(data);
    std::string dst = "keep";
    reader >> dst;
    EXPECT_TRUE(reader.IsReadFailed());
    EXPECT_TRUE(dst.empty());
}
