/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software: you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <mockcpp/mockcpp.hpp>

#include "ccu_ins_generator_v2.h"
#include "ccu_rep_v1.h"
#include "ccu_rep_context_v1.h"
#include "ccu_api_exception.h"
#include "ccu_assist_v1.h"
#include "hcomm_c_adpt.h"
#include "src/base_comm/resources/ccu/ccu_kernel/ccu_kernel.h"
#include "src/base_comm/resources/endpoint_pairs/channels/ccu/ccu_urma_channel.h"

namespace hcomm {
namespace CcuRep {
    namespace {

        // Read/Write/LocCpy(环回) 三处 TransMem 翻译用例: 用字面量钉住地址偏移模式的指令语义。
        // src_mode/dst_mode=1: loop 迭代时地址按 iterParam 步进(hccl_vm checker/runner 的 UpdateAddress 分支);
        // =0: 绝对地址不步进。该模式缺省 0 曾导致 loop 内 MemToMem 读写地址不步进, 断言固化防止回归。
        constexpr ChannelHandle CHANNEL_HANDLE = 0xCCAA8802ULL;
        constexpr uint32_t CHANNEL_ID = 0x17;
        constexpr uint16_t MASK = 0x0004;
        uint32_t g_rmtTokenId = 0x41;
        uint32_t g_rmtTokenValue = 0x6B6B;

        CcuUrmaChannel* g_channel = nullptr;

        HcommResult StubChannelGet(ChannelHandle handle, void** channel)
        {
            if (channel == nullptr || handle != CHANNEL_HANDLE) {
                return HCCL_E_NOT_FOUND;
            }
            *channel = static_cast<Channel*>(g_channel);
            return HCCL_SUCCESS;
        }

        class CcuInsGeneratorV2TransMemTest : public ::testing::Test {
        protected:
            CcuInsGeneratorV2 insGen{};
            CcuRepContext context{};
            CcuKernel kernel{};
            HcommChannelDesc channelDesc{};
            CcuUrmaChannel channel{nullptr, channelDesc, COMM_ENGINE_RESERVED};
            TransDep dep{};
            uint64_t rmtToken{GetToken(g_rmtTokenId, g_rmtTokenValue, 1)};

            void SetUp() override
            {
                g_channel = &channel;
                // 常量登记经 CreateVariable 按 dieId 记录资源，默认值 UINT32_MAX 会越界
                kernel.SetDieId(0);
                MOCKER(HcommChannelGet).stubs().will(invoke(StubChannelGet));
                MOCKER_CPP(&CcuUrmaChannel::GetChannelId).stubs().will(returnValue(CHANNEL_ID));
                MOCKER_CPP(&CcuUrmaChannel::GetRmtCcuBufferTokenInfo)
                    .stubs()
                    .with(outBound(g_rmtTokenId), outBound(g_rmtTokenValue))
                    .will(returnValue(HCCL_SUCCESS));
            }

            void TearDown() override
            {
                GlobalMockObject::verify();
                g_channel = nullptr;
            }

            uint16_t ConstId(uint64_t value) { return kernel.GetConstValue2VarMap().at(value).Id(); }

            // 位域不能绑定到 EXPECT_EQ 的引用参数, 先拷出再断言
            void ExpectOffsetMode(const CcuInstr& instr, uint16_t expectSrcMode, uint16_t expectDstMode)
            {
                const uint16_t srcMode = instr.v2.transMem.src_mode;
                const uint16_t dstMode = instr.v2.transMem.dst_mode;
                EXPECT_EQ(srcMode, expectSrcMode);
                EXPECT_EQ(dstMode, expectDstMode);
            }
        };

        TEST_F(CcuInsGeneratorV2TransMemTest, WriteTranslate_Expect_TransMemWithOffsetModeStepping)
        {
            // 源/目的各用独立地址与 token, 翻译时字段接错(如 src/dst 互换)可被识别
            Address remAddr{&context};
            Variable remToken{&context};
            Address locAddr{&context};
            Variable locToken{&context};
            RemoteAddr rem{remAddr, remToken};
            LocalAddr loc{locAddr, locToken};
            Variable len{&context};
            CompletedEvent sem{&context};

            CcuRepWrite rep(&insGen, CHANNEL_HANDLE, rem, loc, len, sem, MASK);
            ASSERT_EQ(insGen.PrepareConstValue(&rep, dep, &kernel), HCCL_SUCCESS);

            CcuInstr instr{};
            CcuInstr* instrPtr = &instr;
            uint16_t instrId = 0;
            ASSERT_TRUE(rep.Translate(&kernel, instrPtr, instrId, dep));
            EXPECT_EQ(instrPtr, &instr + 1);

            // 搬运字段: dst=rem(对端), src=loc(本端), len, channel; notify 目的 token 为对端资源 token
            const auto& transMem = instr.v2.transMem;
            EXPECT_EQ(transMem.xdId, rem.addr.Id());
            EXPECT_EQ(transMem.xdtId, rem.token.Id());
            EXPECT_EQ(transMem.xsId, loc.addr.Id());
            EXPECT_EQ(transMem.xstId, loc.token.Id());
            EXPECT_EQ(transMem.xlId, len.Id());
            EXPECT_EQ(transMem.xcId, ConstId(CHANNEL_ID));
            EXPECT_EQ(transMem.xntId, ConstId(rmtToken));
            EXPECT_EQ(transMem.setCKEId, sem.Id());
            EXPECT_EQ(transMem.setCKEMask, MASK);
            // config 字段用字面量固化指令语义: write opcode 与偏移模式(1=loop 迭代地址步进)
            EXPECT_EQ(transMem.dmaOpCode, 0x3);
            ExpectOffsetMode(instr, 1u, 1u);
        }

        TEST_F(CcuInsGeneratorV2TransMemTest, ReadTranslate_Expect_TransMemWithOffsetModeStepping)
        {
            Address remAddr{&context};
            Variable remToken{&context};
            Address locAddr{&context};
            Variable locToken{&context};
            RemoteAddr rem{remAddr, remToken};
            LocalAddr loc{locAddr, locToken};
            Variable len{&context};
            CompletedEvent sem{&context};

            CcuRepRead rep(&insGen, CHANNEL_HANDLE, loc, rem, len, sem, MASK);
            ASSERT_EQ(insGen.PrepareConstValue(&rep, dep, &kernel), HCCL_SUCCESS);

            CcuInstr instr{};
            CcuInstr* instrPtr = &instr;
            uint16_t instrId = 0;
            ASSERT_TRUE(rep.Translate(&kernel, instrPtr, instrId, dep));
            EXPECT_EQ(instrPtr, &instr + 1);

            // 搬运字段: read 的 src=rem(对端), dst=loc(本端); 无 notify
            const auto& transMem = instr.v2.transMem;
            EXPECT_EQ(transMem.xdId, loc.addr.Id());
            EXPECT_EQ(transMem.xdtId, loc.token.Id());
            EXPECT_EQ(transMem.xsId, rem.addr.Id());
            EXPECT_EQ(transMem.xstId, rem.token.Id());
            EXPECT_EQ(transMem.xlId, len.Id());
            EXPECT_EQ(transMem.xcId, ConstId(CHANNEL_ID));
            EXPECT_EQ(transMem.xnId, 0u);
            EXPECT_EQ(transMem.xntId, 0u);
            EXPECT_EQ(transMem.setCKEId, sem.Id());
            EXPECT_EQ(transMem.setCKEMask, MASK);
            // config 字段用字面量固化指令语义: read opcode 与偏移模式(1=loop 迭代地址步进)
            EXPECT_EQ(transMem.dmaOpCode, 0x6);
            ExpectOffsetMode(instr, 1u, 1u);
        }

        TEST_F(CcuInsGeneratorV2TransMemTest, LocCpyTranslate_Expect_TransMemWithOffsetModeStepping)
        {
            // 旧接口(不带 bufs): useCcuBuffer=false, 走环回 TransMem 分支
            dep.reserveChannalId[0] = static_cast<uint16_t>(CHANNEL_ID);
            Address dstAddr{&context};
            Variable dstToken{&context};
            Address srcAddr{&context};
            Variable srcToken{&context};
            LocalAddr dst{dstAddr, dstToken};
            LocalAddr src{srcAddr, srcToken};
            Variable len{&context};
            CompletedEvent sem{&context};

            CcuRepLocCpy rep(&insGen, dst, src, len, sem, MASK);
            ASSERT_EQ(insGen.PrepareConstValue(&rep, dep, &kernel), HCCL_SUCCESS);

            CcuInstr instr{};
            CcuInstr* instrPtr = &instr;
            uint16_t instrId = 0;
            ASSERT_TRUE(rep.Translate(&kernel, instrPtr, instrId, dep));
            EXPECT_EQ(instrPtr, &instr + 1);

            // 环回搬运字段: dst/src 为本端两段内存, channel 为环回通道常量
            const auto& transMem = instr.v2.transMem;
            EXPECT_EQ(transMem.xdId, dst.addr.Id());
            EXPECT_EQ(transMem.xdtId, dst.token.Id());
            EXPECT_EQ(transMem.xsId, src.addr.Id());
            EXPECT_EQ(transMem.xstId, src.token.Id());
            EXPECT_EQ(transMem.xlId, len.Id());
            EXPECT_EQ(transMem.xcId, ConstId(CHANNEL_ID));
            EXPECT_EQ(transMem.setCKEId, sem.Id());
            EXPECT_EQ(transMem.setCKEMask, MASK);
            // config 字段用字面量固化指令语义: 环回 write opcode 与偏移模式(1=loop 迭代地址步进)
            EXPECT_EQ(transMem.dmaOpCode, 0x3);
            ExpectOffsetMode(instr, 1u, 1u);
        }

        TEST_F(CcuInsGeneratorV2TransMemTest, WriteTranslate_When_ConstValueNotRegistered_Expect_ThrowCcuApiException)
        {
            // 不调用 PrepareConstValue, 常量表为空: 翻译取常量失败应报 CcuApiException, 而非 map::at 的
            // std::out_of_range
            Address remAddr{&context};
            Variable remToken{&context};
            Address locAddr{&context};
            Variable locToken{&context};
            RemoteAddr rem{remAddr, remToken};
            LocalAddr loc{locAddr, locToken};
            Variable len{&context};
            CompletedEvent sem{&context};

            CcuRepWrite rep(&insGen, CHANNEL_HANDLE, rem, loc, len, sem, MASK);

            CcuInstr instr{};
            CcuInstr* instrPtr = &instr;
            uint16_t instrId = 0;
            EXPECT_THROW(rep.Translate(&kernel, instrPtr, instrId, dep), Hccl::CcuApiException);
        }

    }; // namespace
}; // namespace CcuRep
}; // namespace hcomm
