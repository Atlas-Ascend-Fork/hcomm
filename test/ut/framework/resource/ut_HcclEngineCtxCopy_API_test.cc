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
#include <vector>
#include "hccl_api_base_test.h"
#include "hccl/hccl_res.h"

using namespace hccl;

// 覆盖 HcclEngineCtxCopy 在 legacy ContextManager 路径上的入参边界校验
class HcclEngineCtxCopyTest : public BaseInit {
public:
    void SetUp() override
    {
        BaseInit::SetUp();
        UT_USE_RANK_TABLE_910_1SERVER_1RANK;
        UT_COMM_CREATE_DEFAULT(comm);
    }
    void TearDown() override
    {
        Ut_Comm_Destroy(comm);
        BaseInit::TearDown();
        GlobalMockObject::verify();
    }
};

namespace {
constexpr uint64_t CTX_SIZE = 256;
constexpr uint8_t FILL_BYTE = 0x5A;
} // namespace

TEST_F(HcclEngineCtxCopyTest, ut_HcclEngineCtxCopy_When_Normal_Expect_OnlyTargetRangeWritten)
{
    const char* ctxTag = "copy_normal";
    CommEngine engine = COMM_ENGINE_CPU;
    void* ctx = nullptr;
    ASSERT_EQ(HcclEngineCtxCreate(comm, ctxTag, engine, CTX_SIZE, &ctx), HCCL_SUCCESS);
    ASSERT_NE(ctx, nullptr);

    const uint64_t dstCtxOffset = 100;
    const size_t copySize = 100;
    std::vector<uint8_t> src(copySize, FILL_BYTE);

    EXPECT_EQ(HcclEngineCtxCopy(comm, engine, ctxTag, src.data(), copySize, dstCtxOffset), HCCL_SUCCESS);

    const uint8_t* dst = static_cast<const uint8_t*>(ctx);
    EXPECT_EQ(dst[dstCtxOffset - 1], 0);
    EXPECT_EQ(dst[dstCtxOffset], FILL_BYTE);
    EXPECT_EQ(dst[dstCtxOffset + copySize - 1], FILL_BYTE);
    EXPECT_EQ(dst[dstCtxOffset + copySize], 0);

    EXPECT_EQ(HcclEngineCtxDestroy(comm, ctxTag, engine), HCCL_SUCCESS);
}

TEST_F(HcclEngineCtxCopyTest, ut_HcclEngineCtxCopy_When_OffsetPlusSizeExceedsCtxSize_Expect_ReturnIsEPARA)
{
    const char* ctxTag = "copy_overflow";
    CommEngine engine = COMM_ENGINE_CPU;
    void* ctx = nullptr;
    ASSERT_EQ(HcclEngineCtxCreate(comm, ctxTag, engine, CTX_SIZE, &ctx), HCCL_SUCCESS);
    ASSERT_NE(ctx, nullptr);

    const uint64_t dstCtxOffset = 100;
    const size_t copySize = 200; // 100 + 200 > 256
    std::vector<uint8_t> src(copySize, FILL_BYTE);

    EXPECT_EQ(HcclEngineCtxCopy(comm, engine, ctxTag, src.data(), copySize, dstCtxOffset), HCCL_E_PARA);

    // 校验失败时不得产生任何写入
    const uint8_t* dst = static_cast<const uint8_t*>(ctx);
    for (uint64_t i = 0; i < CTX_SIZE; ++i) {
        ASSERT_EQ(dst[i], 0) << "ctx byte[" << i << "] was overwritten";
    }

    EXPECT_EQ(HcclEngineCtxDestroy(comm, ctxTag, engine), HCCL_SUCCESS);
}

TEST_F(HcclEngineCtxCopyTest, ut_HcclEngineCtxCopy_When_OffsetExceedsCtxSize_Expect_ReturnIsEPARA)
{
    const char* ctxTag = "copy_offset_out";
    CommEngine engine = COMM_ENGINE_CPU;
    void* ctx = nullptr;
    ASSERT_EQ(HcclEngineCtxCreate(comm, ctxTag, engine, CTX_SIZE, &ctx), HCCL_SUCCESS);
    ASSERT_NE(ctx, nullptr);

    std::vector<uint8_t> src(8, FILL_BYTE);
    EXPECT_EQ(HcclEngineCtxCopy(comm, engine, ctxTag, src.data(), src.size(), CTX_SIZE + 1), HCCL_E_PARA);

    EXPECT_EQ(HcclEngineCtxDestroy(comm, ctxTag, engine), HCCL_SUCCESS);
}

TEST_F(HcclEngineCtxCopyTest, ut_HcclEngineCtxCopy_When_OffsetPlusSizeWrapsAround_Expect_ReturnIsEPARA)
{
    const char* ctxTag = "copy_wrap_around";
    CommEngine engine = COMM_ENGINE_CPU;
    void* ctx = nullptr;
    ASSERT_EQ(HcclEngineCtxCreate(comm, ctxTag, engine, CTX_SIZE, &ctx), HCCL_SUCCESS);
    ASSERT_NE(ctx, nullptr);

    const size_t copySize = 8;
    std::vector<uint8_t> src(copySize, FILL_BYTE);
    // dstCtxOffset + copySize 在 uint64 上回绕为 7：只有「先比偏移、再比剩余空间」的写法能拦住
    EXPECT_EQ(HcclEngineCtxCopy(comm, engine, ctxTag, src.data(), copySize, UINT64_MAX), HCCL_E_PARA);

    const uint8_t* dst = static_cast<const uint8_t*>(ctx);
    for (uint64_t i = 0; i < CTX_SIZE; ++i) {
        ASSERT_EQ(dst[i], 0) << "ctx byte[" << i << "] was overwritten";
    }

    EXPECT_EQ(HcclEngineCtxDestroy(comm, ctxTag, engine), HCCL_SUCCESS);
}

TEST_F(HcclEngineCtxCopyTest, ut_HcclEngineCtxCopy_When_EngineInvalid_Expect_ReturnIsEPARA)
{
    const char* ctxTag = "copy_bad_engine";
    CommEngine engine = COMM_ENGINE_CPU;
    void* ctx = nullptr;
    ASSERT_EQ(HcclEngineCtxCreate(comm, ctxTag, engine, CTX_SIZE, &ctx), HCCL_SUCCESS);
    ASSERT_NE(ctx, nullptr);

    std::vector<uint8_t> src(8, FILL_BYTE);
    CommEngine invalidEngine = static_cast<CommEngine>(99);
    EXPECT_EQ(HcclEngineCtxCopy(comm, invalidEngine, ctxTag, src.data(), src.size(), 0), HCCL_E_PARA);

    EXPECT_EQ(HcclEngineCtxDestroy(comm, ctxTag, engine), HCCL_SUCCESS);
}
