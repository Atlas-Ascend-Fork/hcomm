/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gtest/gtest.h"
#include <mockcpp/mockcpp.hpp>
#include <mockcpp/MockObject.h>
#define private public
#include "virtual_topo.h"
#include "dev_ub_connection.h"
#include "task.h"
#include "ub_transport_lite_impl.h"
#include "ub_mem_transport.h"
#include "mem_transport_lite.h"
#include "ub_local_notify.h"
#include "local_ub_rma_buffer.h"
#include "socket.h"
#include "rtsq_a5.h"
#include "ascend_hal.h"
#include "drv_api_exception.h"
#include "ub_conn_lite_mgr.h"
#include "ub_conn_lite.h"
#include "ins_to_sqe_rule.h"
#include "stream_lite.h"
#include "mem_transport_callback.h"
#include "endpoint_pair/channel/ub_unique_id_pub.h" // UB_UNIQUE_ID_EXT_*：V2 扩展区契约（零依赖薄头）
#include "internal_exception.h"
#undef private

using namespace Hccl;

static int memcpy_stub(void* dest, int dest_max, const void* src, int count)
{
    memcpy(dest, src, count);
    return 0;
}

class UbTransportLiteImplTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "UbTransportLiteImplTest tests set up." << std::endl; }

    static void TearDownTestCase() { std::cout << "UbTransportLiteImplTest tests tear down." << std::endl; }

    virtual void SetUp()
    {
        GlobalMockObject::reset();
        MOCKER(HrtGetDeviceType)
            .stubs()
            .with(outBound(Hccl::DevType((DevType)DevType::DEV_TYPE_910A2)))
            .will(returnValue(HcclResult::HCCL_SUCCESS));
        MOCKER_CPP(&RtsqBase::QuerySqBaseAddr)
            .stubs()
            .with(mockcpp::any())
            .will(returnValue(reinterpret_cast<u64>(&mockSq)));
        MOCKER_CPP(&RtsqBase::QuerySqDepth)
            .stubs()
            .with(mockcpp::any())
            .will(returnValue(static_cast<u32>(AC_SQE_MAX_CNT)));
        MOCKER_CPP(&RtsqBase::QuerySqStatusByType).stubs().with(mockcpp::any()).will(returnValue(static_cast<u32>(0)));
        MOCKER_CPP(&RtsqBase::ConfigSqStatusByType).stubs();
        std::cout << "A Test case in UbTransportLiteImplTest SetUP" << std::endl;
    }

    virtual void TearDown()
    {
        std::cout << "A Test case in UbTransportLiteImplTest TearDown" << std::endl;
        GlobalMockObject::verify();
        GlobalMockObject::reset();
    }

    std::vector<char> GetNotifyUniqueId(u32 notifyId, u32 devPhyId)
    {
        BinaryStream binaryStream;
        binaryStream << notifyId;
        binaryStream << devPhyId;
        std::vector<char> result;
        binaryStream.Dump(result);
        return result;
    }

    std::vector<char> GetRmtBufferUniqueId(u64 addr, u64 size, u32 tokenId, u32 tokenValue, u32 notifyId = 0)
    {
        BinaryStream binaryStream;
        binaryStream << addr;
        binaryStream << size;
        binaryStream << tokenId;
        binaryStream << tokenValue;
        binaryStream << notifyId;
        std::vector<char> result;
        binaryStream.Dump(result);
        return result;
    }

    std::vector<char> GetConnUniqueId()
    {
        u32 dieId = 0;
        u32 funcId = 0;
        u32 jettyId = 0;
        u32 jfcPollMode = 0;          // 待修改，0代表STARS POLL，1代表software Poll
        bool dwqeCacheLocked = false; // 待修改，该jetty是否支持dwqeCachedLocked，默认不支持
        u64 dbAddr = 0x100;
        u64 sqVa = 0x100;
        u32 sqDepth = 100;
        u32 tpn = 100;
        Eid rmtEid;

        BinaryStream binaryStream;
        binaryStream << dieId;
        binaryStream << funcId;
        binaryStream << jettyId;

        binaryStream << jfcPollMode;
        binaryStream << dwqeCacheLocked;
        binaryStream << dbAddr;
        binaryStream << sqVa;
        binaryStream << sqDepth;
        binaryStream << tpn;
        binaryStream << rmtEid.raw;

        std::vector<char> result;
        binaryStream.Dump(result);
        return result;
    }

    std::vector<char> BuildUbTransportLiteUniqueId()
    {
        auto locNotify0 = GetNotifyUniqueId(1, 1);
        auto locNotify1 = GetNotifyUniqueId(2, 2);
        auto rmtNotify0 = GetRmtBufferUniqueId(1, 1, 1, 1);
        auto rmtNotify1 = GetRmtBufferUniqueId(2, 2, 2, 2);

        u32 notifyNum = 2;
        auto rmtBuffer0 = GetRmtBufferUniqueId(300, 200, 3, 3);
        auto rmtBuffer1 = GetRmtBufferUniqueId(300, 200, 4, 4);
        u32 buffeNum = 2;
        u32 rmtbufferNum = 2;

        auto conn0 = GetConnUniqueId();
        u32 connNum = 1;

        BinaryStream binaryStream;

        u32 type = (u32)TransportType::UB;
        binaryStream << type;
        binaryStream << notifyNum;
        binaryStream << buffeNum;
        binaryStream << rmtbufferNum;
        binaryStream << connNum;

        std::vector<char> data0;
        data0.insert(data0.end(), locNotify0.begin(), locNotify0.end());
        data0.insert(data0.end(), locNotify1.begin(), locNotify1.end());
        std::cout << "size0=" << data0.size() << endl;
        binaryStream << data0;

        std::vector<char> data1;
        data1.insert(data1.end(), rmtNotify0.begin(), rmtNotify0.end());
        data1.insert(data1.end(), rmtNotify1.begin(), rmtNotify1.end());
        std::cout << "size1=" << data1.size() << endl;
        binaryStream << data1;

        std::vector<char> data2;
        data2.insert(data2.end(), rmtBuffer0.begin(), rmtBuffer0.end());
        data2.insert(data2.end(), rmtBuffer1.begin(), rmtBuffer1.end());
        std::cout << "size2=" << data2.size() << endl;
        binaryStream << data2;

        std::vector<char> data4;
        data4.insert(data4.end(), conn0.begin(), conn0.end());
        binaryStream << data4;

        std::vector<char> liteData;
        binaryStream.Dump(liteData);
        return liteData;
    }
    u8 mockSq[AC_SQE_SIZE * AC_SQE_MAX_CNT]{0};
};

TEST_F(UbTransportLiteImplTest, construct_test)
{
    std::vector<char> liteData = BuildUbTransportLiteUniqueId();

    RmaConnLite rmaConnLite;
    RmaConnLite* connLite = &rmaConnLite;
    MOCKER_CPP(&UbConnLiteMgr::Get).stubs().will(returnValue(connLite));
    MOCKER_CPP(static_cast<void (MirrorTaskManager::*)(std::unique_ptr<TaskInfo>&&)>(&MirrorTaskManager::AddTaskInfo))
        .stubs()
        .with(mockcpp::any());
    LinkData linkData(BasePortType(PortDeploymentType::DEV_NET, ConnectProtoType::UB), 0, 1, 0, 1);
    MirrorTaskManager mirrorTaskMgr(0, &GlobalMirrorTasks::Instance(), true);
    auto transportCallback = MemTransportCallback(linkData, mirrorTaskMgr);
    MemTransportLite transportLite(liteData, transportCallback);
    auto& ubTransportLite = *(dynamic_cast<UbTransportLiteImpl*>(transportLite.impl.get()));
    transportLite.Describe();

    std::cout << ubTransportLite.Describe() << std::endl;

    std::cout << ubTransportLite.locNotifyVec[0]->Describe() << std::endl;
    std::cout << ubTransportLite.locNotifyVec[1]->Describe() << std::endl;

    std::cout << ubTransportLite.rmtNotifyVec[0].Describe() << std::endl;
    std::cout << ubTransportLite.rmtNotifyVec[1].Describe() << std::endl;

    std::cout << ubTransportLite.rmtBufferVec[0].Describe() << std::endl;
    std::cout << ubTransportLite.rmtBufferVec[1].Describe() << std::endl;

    u32 fakeStreamId = 1;
    u32 fakeSqId = 1;
    u32 fakedevPhyId = 1;
    BinaryStream liteBinaryStream;
    liteBinaryStream << fakeStreamId;
    liteBinaryStream << fakeSqId;
    liteBinaryStream << fakedevPhyId;
    std::vector<char> uniqueId{};
    liteBinaryStream.Dump(uniqueId);

    StreamLite stream(uniqueId);
    static uint32_t s_mockTailSlot = 0; // 直接共享账本 mock 槽位
    if (auto* rtsqA5 = dynamic_cast<Hccl::RtsqA5*>(stream.GetRtsq()); rtsqA5 != nullptr) {
        rtsqA5->SetSqTailShared(&s_mockTailSlot);
    }
    stream.rtsq = std::make_unique<RtsqA5>(fakedevPhyId, fakeStreamId, fakeSqId);
    RtsqA5& rtsq = *static_cast<RtsqA5*>(stream.rtsq.get());
    rtsq.SetSqTailShared(&s_mockTailSlot);
    MOCKER_CPP_VIRTUAL(rtsq, &RtsqA5::SdmaCopy)
        .stubs()
        .with(mockcpp::any(), mockcpp::any(), mockcpp::any(), mockcpp::any());

    MOCKER_CPP(&UbTransportLiteImpl::BuildNotifyWaitTask).stubs();
    MOCKER_CPP(&UbTransportLiteImpl::BuildUbDbSendTask).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&UbTransportLiteImpl::PreLaunchWqe).stubs().will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&UbTransportLiteImpl::PostLaunchWqe).stubs().will(returnValue(HCCL_SUCCESS));

    transportLite.Post(0, stream);
    transportLite.Wait(0, stream);

    auto rmtBuffer = transportLite.GetRmtBuffer(0);

    RmaBufferLite locBuffer(100, 200, 300, 400);
    WithNotifyIn withNotify{TransportNotifyType::NORMAL, 0};

    transportLite.Read(locBuffer, rmtBuffer, stream);
    transportLite.Write(locBuffer, rmtBuffer, stream);
    ReduceIn reduceIn(DataType::INT8, ReduceOp::MAX);
    transportLite.ReadReduce(locBuffer, rmtBuffer, reduceIn, stream);
    transportLite.WriteReduce(locBuffer, rmtBuffer, reduceIn, stream);
    transportLite.WriteWithNotify(locBuffer, rmtBuffer, withNotify, stream);

    vector<RmaBufferLite> localRmaBufferVec;
    localRmaBufferVec.push_back(locBuffer);
    vector<Buffer> rmtBufferVec;
    rmtBufferVec.push_back(rmtBuffer);
    vector<BaseTransportLiteImpl::TransferOp> transferOpVec;
    transferOpVec.push_back({TransferType::READ, {DataType::INVALID, ReduceOp::INVALID}});
    transferOpVec.push_back({TransferType::READ, {DataType::INT8, ReduceOp::MAX}});
    transferOpVec.push_back({TransferType::WRITE, {DataType::INVALID, ReduceOp::INVALID}});
    transferOpVec.push_back({TransferType::WRITE, {DataType::INT8, ReduceOp::MAX}});
    transportLite.BatchTransfer(localRmaBufferVec, rmtBufferVec, transferOpVec, stream);

    RmaBufSliceLite locRmaBufferLite(100, 200, 300, 400);
    RmtRmaBufSliceLite rmtRmaBufferLite(100, 200, 300, 400, 500, UINT32_MAX);
    transportLite.BatchOneSidedRead({locRmaBufferLite}, {rmtRmaBufferLite}, stream);
    transportLite.BatchOneSidedWrite({locRmaBufferLite}, {rmtRmaBufferLite}, stream);
}

// ExecuteBatchTransfer 分段编排：多 desc 超预算时按 WQEBB 预算切段并逐段下发。
// mock ExecuteBatchTransferRange 捕获逐段下发参数，断言分段边界与逐段下发顺序。
namespace {
struct SegCallRec {
    const HcommBatchTransferDesc* descs;
    uint32_t num;
};
std::vector<SegCallRec> g_segCalls;

// mockcpp::invoke 对成员函数：首参为 this 指针，其后为成员函数形参
HcclResult RecordSegCall(UbTransportLiteImpl*, StreamLite*, const HcommBatchTransferDesc* descs, uint32_t num)
{
    g_segCalls.push_back({descs, num});
    return HCCL_SUCCESS;
}
} // namespace

TEST_F(UbTransportLiteImplTest, ExecuteBatchTransfer_MultiDescOverBudget_ExpectSegmentedDispatch)
{
    // 1. 构造 UbConnLite，sqDepth=8 -> segBudget = sqDepth/4 = 2（每段至多 2 个 1-wqe desc）
    UbJettyLiteId id(1, 1, 1);
    UbJettyLiteAttr attr(1, 1, 8, 1, false);
    Eid rmtEid;
    auto ubConn = std::make_unique<UbConnLite>(id, attr, rmtEid);
    uint32_t mockPiSlot{};
    uint32_t mockCiSlot{};
    ubConn->SetSqPiCi(&mockPiSlot, &mockCiSlot);
    ubConn->sqDepth_ = 8; // 显式锁定 sqDepth：segBudget = 2

    // 2. mock UbConnLiteMgr::Get 复用该 conn（构造期 ParseConnVec 经它取 conn）
    MOCKER_CPP(&UbConnLiteMgr::Get).stubs().will(returnValue(static_cast<RmaConnLite*>(ubConn.get())));
    MOCKER_CPP(static_cast<void (MirrorTaskManager::*)(std::unique_ptr<TaskInfo>&&)>(&MirrorTaskManager::AddTaskInfo))
        .stubs()
        .with(mockcpp::any());

    // 3. 构造 transport（含 conn）
    std::vector<char> liteData = BuildUbTransportLiteUniqueId();
    LinkData linkData(BasePortType(PortDeploymentType::DEV_NET, ConnectProtoType::UB), 0, 1, 0, 1);
    MirrorTaskManager mirrorTaskMgr(0, &GlobalMirrorTasks::Instance(), true);
    auto transportCallback = MemTransportCallback(linkData, mirrorTaskMgr);
    MemTransportLite transportLite(liteData, transportCallback);
    auto& ubTransportLite = *(dynamic_cast<UbTransportLiteImpl*>(transportLite.impl.get()));

    // 4. 构造 4 个 NOTIFY_RECORD desc（无需地址查表，每个展开 1 个 WQEBB），
    //    总 4 > segBudget 2 -> 切 [0,2) [2,4)
    HcommBatchTransferDesc descs[4] = {};
    for (uint32_t i = 0; i < 4; i++) {
        descs[i].transType = HCOMM_TRANSFER_TYPE_NOTIFY_RECORD;
        descs[i].transferInfo.notifyRecord.notifyIdx = i;
    }

    // 5. mock ExecuteBatchTransferRange 记录逐段下发参数
    g_segCalls.clear();
    MOCKER_CPP(&UbTransportLiteImpl::ExecuteBatchTransferRange).stubs().will(mockcpp::invoke(RecordSegCall));

    // 6. 调用（stream 交给 mock 的 range 不真正下发，可为 nullptr）
    EXPECT_EQ(HCCL_SUCCESS, ubTransportLite.ExecuteBatchTransfer(nullptr, descs, 4));

    // 7. 断言分段边界与逐段下发顺序：两段 [0,2) [2,4)
    ASSERT_EQ(2u, g_segCalls.size());
    EXPECT_EQ(&descs[0], g_segCalls[0].descs);
    EXPECT_EQ(2u, g_segCalls[0].num);
    EXPECT_EQ(&descs[2], g_segCalls[1].descs);
    EXPECT_EQ(2u, g_segCalls[1].num);
}

// 版本化（V2）数据误入 V1 解析路径（带 callback 构造）：固定头后的魔数岗哨快速失败，
// 而非把表指针 8 字节当 vector 长度前缀（超大分配/越界读）
TEST_F(UbTransportLiteImplTest, construct_v2_blob_into_v1_path_expect_throw)
{
    BinaryStream binaryStream;
    u32 type = static_cast<u32>(TransportType::UB);
    u32 zero = 0;
    binaryStream << type;
    binaryStream << zero; // notifyNum
    binaryStream << zero; // bufferNum
    binaryStream << zero; // rmtbufferNum
    binaryStream << zero; // connNum
    binaryStream << UB_UNIQUE_ID_EXT_MAGIC_WORD;
    binaryStream << UB_UNIQUE_ID_EXT_VERSION;
    binaryStream << static_cast<u64>(0); // devEpMemTablePtr
    std::vector<char> emptyVector;
    binaryStream << emptyVector; // notifyUniqueIds
    binaryStream << emptyVector; // rmtNotifyUniqueIds
    binaryStream << emptyVector; // locBufferUniqueIds
    binaryStream << emptyVector; // rmtBufferUniqueIds
    binaryStream << emptyVector; // drainBufferUniqueIds
    binaryStream << emptyVector; // connUniqueIds
    std::vector<char> liteData;
    binaryStream.Dump(liteData);

    LinkData linkData(BasePortType(PortDeploymentType::DEV_NET, ConnectProtoType::UB), 0, 1, 0, 1);
    MirrorTaskManager mirrorTaskMgr(0, &GlobalMirrorTasks::Instance(), true);
    auto transportCallback = MemTransportCallback(linkData, mirrorTaskMgr);
    EXPECT_THROW(MemTransportLite transportLite(liteData, transportCallback), InternalException);
}

TEST_F(UbTransportLiteImplTest, data_plane_empty_conn_vec_expect_throw)
{
    BinaryStream binaryStream;
    u32 type = static_cast<u32>(TransportType::UB);
    u32 zero = 0;
    binaryStream << type;
    binaryStream << zero; // notifyNum
    binaryStream << zero; // bufferNum
    binaryStream << zero; // rmtbufferNum
    binaryStream << zero; // connNum
    std::vector<char> emptyVector;
    binaryStream << emptyVector; // notifyUniqueIds
    binaryStream << emptyVector; // rmtNotifyUniqueIds
    binaryStream << emptyVector; // rmtBufferUniqueIds
    binaryStream << emptyVector; // connUniqueIds
    std::vector<char> liteData;
    binaryStream.Dump(liteData);

    LinkData linkData(BasePortType(PortDeploymentType::DEV_NET, ConnectProtoType::UB), 0, 1, 0, 1);
    MirrorTaskManager mirrorTaskMgr(0, &GlobalMirrorTasks::Instance(), true);
    auto transportCallback = MemTransportCallback(linkData, mirrorTaskMgr);
    MemTransportLite transportLite(liteData, transportCallback);
    auto& ubTransportLite = *(dynamic_cast<UbTransportLiteImpl*>(transportLite.impl.get()));
    EXPECT_THROW(ubTransportLite.GetTpn(), InternalException);
    EXPECT_EQ(ubTransportLite.SetSqPiCi(nullptr, nullptr), HCCL_E_PTR);
    uint32_t pi = 0;
    uint32_t ci = 0;
    EXPECT_EQ(ubTransportLite.SetSqPiCi(&pi, &ci), HCCL_E_INTERNAL);
}

/* ---------- UbConnLiteMgr AppendCompletedCis ---------- */

TEST_F(UbTransportLiteImplTest, UbConnLiteMgr_AppendCompletedCis_ExpectCiUpdated)
{
    UbJettyLiteId id(1, 1, 1);
    UbJettyLiteAttr attr(1, 1, 8, 1, false);
    Eid rmtEid;
    auto ubConn = std::make_unique<UbConnLite>(id, attr, rmtEid);
    uint32_t mockPiSlot{};
    uint32_t mockCiSlot{};
    ubConn->SetSqPiCi(&mockPiSlot, &mockCiSlot);

    UbTransportLiteImpl* fakeKey = reinterpret_cast<UbTransportLiteImpl*>(0x500);
    {
        std::unique_lock<std::shared_mutex> lock(UbConnLiteMgr::GetInstance().mtx_);
        UbConnLiteMgr::GetInstance().ciTrackerMap_[fakeKey] = ubConn.get();
    }

    std::vector<std::pair<u16, u16>> slots = {{0, 10}, {1, 20}};
    UbConnLiteMgr::GetInstance().AppendCompletedCis(fakeKey, slots.data(), slots.size());
    EXPECT_EQ(20u, ubConn->GetCi());

    {
        std::unique_lock<std::shared_mutex> lock(UbConnLiteMgr::GetInstance().mtx_);
        UbConnLiteMgr::GetInstance().ciTrackerMap_.erase(fakeKey);
    }
}

TEST_F(UbTransportLiteImplTest, UbConnLiteMgr_AppendCompletedCis_InvalidInput_ExpectNoCrash)
{
    // transport未注册（已销毁场景）
    UbTransportLiteImpl* fakeKey = reinterpret_cast<UbTransportLiteImpl*>(0x900);
    std::vector<std::pair<u16, u16>> slots = {{0, 10}};
    EXPECT_NO_THROW(UbConnLiteMgr::GetInstance().AppendCompletedCis(fakeKey, slots.data(), slots.size()));
    // slots为空
    EXPECT_NO_THROW(UbConnLiteMgr::GetInstance().AppendCompletedCis(fakeKey, nullptr, 0));
}
