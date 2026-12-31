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
#include <algorithm>
#include <chrono>
#include <cstring>
#include <future>
#include <map>
#include <memory>
#include <fstream>
#include <string>
#include <cstdlib>
#include <unistd.h>
#include <nlohmann/json.hpp>
#define private public
#include "cfg_field.h"
#include "base_config_legacy.h"
#include "env_config_v2.h"
#undef private
#include "hccl_params_pub.h"
#include "hccl_common_v2.h"
#include "param_check_v2.h"
#include "comm_manager.h"
#include "binary_stream.h"
#include "snap_shot_parse.h"
#include "op_base_v2.h"
#include "orion_adapter_rts.h"
#include "rank_graph_builder_bridge.h"
#include "root_info_detect_bridge.h"
#include "hccl_comm.h"
#define private public
#include "hccl_communicator.h"
#include "communicator_impl.h"
#include "communicator_callback.h"
#include "task_abort_handler_v2.h"
#include "internal_exception.h"
#include "task_service.h"
#include "dpu_kernel_entrance.h"
#include "dtype_common.h" // 全局 hrtGetDeviceType 声明（补桩真值源切换后的全局符号）
#undef private

using namespace Hccl;
using namespace std;

namespace {
HcclResult g_getRootInfoResult = HCCL_SUCCESS;
HcclResult g_detectRankTableResult = HCCL_SUCCESS;
bool g_keepDetectContextForUt = false;
RootInfoDetectBridge::DetectContext g_detectContextFromRankTableForUt;
RootInfoDetectBridge::DetectContext g_detectContextAtInitForUt;
std::string g_detectNetLayerExpression;
bool g_detectHasSelection = false;

HcclResult GetRootInfoForUt(HcclRootInfo* rootInfo, RootInfoDetectBridge::DetectContext& detectContext)
{
    (void)detectContext;
    if (g_getRootInfoResult != HCCL_SUCCESS) {
        return g_getRootInfoResult;
    }
    if (rootInfo == nullptr) {
        return HCCL_E_PTR;
    }
    *rootInfo = {};
    detectContext.reset();
    return HCCL_SUCCESS;
}

HcclResult DetectRankTableForUt(
    u32 nRanks, u32 rank, const HcclRootHandleV2& rootHandle, RankTableInfo& rankTable,
    RootInfoDetectBridge::DetectContext& detectContext, const char* netLayerExpression)
{
    (void)nRanks;
    (void)rank;
    (void)rootHandle;
    (void)rankTable;
    g_detectContextFromRankTableForUt = detectContext;
    if (!g_keepDetectContextForUt) {
        detectContext.reset();
    }
    g_detectHasSelection = netLayerExpression != nullptr;
    g_detectNetLayerExpression.clear();
    if (netLayerExpression != nullptr) {
        g_detectNetLayerExpression.assign(
            netLayerExpression,
            std::find(netLayerExpression, netLayerExpression + HCCL_COMM_NET_LAYER_MAX_LENGTH, '\0'));
    }
    return g_detectRankTableResult;
}

HcclResult GetRootInfoWithDerivationForUt(
    HcclRootInfo* rootInfo, const char* topParentId, uint32_t generationIndex,
    RootInfoDetectBridge::DetectContext& detectContext)
{
    (void)topParentId;
    (void)generationIndex;
    return GetRootInfoForUt(rootInfo, detectContext);
}

HcclResult InsertDetectRootForUt(
    RootInfoDetectBridge::DetectContextMap& rootDetectContexts, std::mutex& detectContextMutex,
    const std::string& identifier, RootInfoDetectBridge::DetectContext rootDetectContext)
{
    std::lock_guard<std::mutex> lock(detectContextMutex);
    auto it = rootDetectContexts.find(identifier);
    if (it != rootDetectContexts.end()) {
        rootDetectContexts.erase(it);
    }
    rootDetectContexts.insert({identifier, rootDetectContext});
    return HCCL_SUCCESS;
}

HcclResult InsertDetectAgentForUt(
    RootInfoDetectBridge::DetectContextMap& rootDetectContexts,
    RootInfoDetectBridge::DetectContextMap& agentDetectContexts, std::mutex& detectContextMutex,
    const std::string& identifier, RootInfoDetectBridge::DetectContext agentDetectContext)
{
    std::lock_guard<std::mutex> lock(detectContextMutex);
    if (identifier == "ut_agent_insert_failure") {
        return HCCL_E_NETWORK;
    }
    if (rootDetectContexts.find(identifier) != rootDetectContexts.end()) {
        return HCCL_SUCCESS;
    }
    auto it = agentDetectContexts.find(identifier);
    if (it != agentDetectContexts.end()) {
        agentDetectContexts.erase(it);
    }
    agentDetectContexts.insert({identifier, agentDetectContext});
    return HCCL_SUCCESS;
}

HcclResult ReplaceDetectRootForUt(
    RootInfoDetectBridge::DetectContextMap& rootDetectContexts, std::mutex& detectContextMutex,
    const std::string& defaultIdentifier, const std::string& identifier)
{
    std::lock_guard<std::mutex> lock(detectContextMutex);
    auto it = rootDetectContexts.find(defaultIdentifier);
    if (defaultIdentifier != identifier && it != rootDetectContexts.end()) {
        rootDetectContexts.insert({identifier, it->second});
        if (identifier == "ut_root_rename_failure") {
            return HCCL_E_NETWORK;
        }
        rootDetectContexts.erase(it);
    }
    return HCCL_SUCCESS;
}

HcclResult GetCommConnectionsForUt(
    RootInfoDetectBridge::DetectContextMap& rootDetectContexts,
    RootInfoDetectBridge::DetectContextMap& agentDetectContexts, std::mutex& detectContextMutex,
    const std::string& identifier, hcomm::CollCommConnections& commConnections)
{
    (void)agentDetectContexts;
    std::lock_guard<std::mutex> lock(detectContextMutex);
    // UT只需保持isRoot和上下文表语义。
    commConnections.isRoot = rootDetectContexts.find(identifier) != rootDetectContexts.end();
    if (identifier == "ut_detect_get_connections_failure" || identifier == "ut_detect_config_connection_failure") {
        return HCCL_E_NETWORK;
    }
    return HCCL_SUCCESS;
}

void CloseCommConnectionsForUt(
    RootInfoDetectBridge::DetectContextMap& rootDetectContexts,
    RootInfoDetectBridge::DetectContextMap& agentDetectContexts, std::mutex& detectContextMutex,
    const std::string& identifier)
{
    std::lock_guard<std::mutex> lock(detectContextMutex);
    agentDetectContexts.erase(identifier);
    rootDetectContexts.erase(identifier);
}

} // namespace

class OpbaseTestV2 : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "OpbaseTestV2 tests set up." << std::endl;
        RootInfoDetectBridge bridge{};
        bridge.getRootInfo = GetRootInfoForUt;
        bridge.detectRankTable = DetectRankTableForUt;
        bridge.getRootInfoWithDerivation = GetRootInfoWithDerivationForUt;
        bridge.insertDetectRoot = InsertDetectRootForUt;
        bridge.insertDetectAgent = InsertDetectAgentForUt;
        bridge.replaceDetectRoot = ReplaceDetectRootForUt;
        bridge.getCommConnections = GetCommConnectionsForUt;
        bridge.closeCommConnections = CloseCommConnectionsForUt;
        ASSERT_EQ(RegisterRootInfoDetectBridge(bridge, ROOT_INFO_DETECT_BRIDGE_VERSION, sizeof(bridge)), HCCL_SUCCESS);
    }

    static void TearDownTestCase() { std::cout << "OpbaseTestV2 tests tear down." << std::endl; }

    virtual void SetUp()
    {
        std::cout << "A Test case in OpbaseTestV2 SetUP" << std::endl;
        g_getRootInfoResult = HCCL_SUCCESS;
        g_detectRankTableResult = HCCL_SUCCESS;
        g_keepDetectContextForUt = false;
        g_detectContextFromRankTableForUt.reset();
        g_detectContextAtInitForUt.reset();
        g_detectNetLayerExpression.clear();
        g_detectHasSelection = false;
        unsetenv("HCCL_DETERMINISTIC");
        SetDeterministicState(HCCL_DETERMINISTIC_ENABLE, false);
    }

    virtual void TearDown()
    {
        std::cout << "A Test case in OpbaseTestV2 TearDown" << std::endl;
        g_keepDetectContextForUt = false;
        g_detectContextFromRankTableForUt.reset();
        g_detectContextAtInitForUt.reset();
        GlobalMockObject::verify();
    }

    void SetDeterministicState(u8 level, bool fromEnvironment)
    {
        EnvAlgoConfig& algoConfig = EnvConfig::GetInstance().algoCfg;
        algoConfig.SetDeterministic(level);
        algoConfig.hcclDeterministic_.isSetByEnvironment_ = fromEnvironment;
    }
};

TEST_F(OpbaseTestV2, Ut_HcclGetCommConfigCapabilityV2_When_Normal_Expect_Reserved)
{
    // A5 能力位返回 RESERVED：按枚举顺序覆盖到全部配置项，保证 BUFFER_NAME(11) 可被判定为支持；
    // retry/worldRankID/jobID 等实际不支持项以 HcclCommConfigCapability 文档说明为准
    uint32_t capability = HcclGetCommConfigCapabilityV2();
    EXPECT_EQ(capability, static_cast<uint32_t>(HCCL_COMM_CONFIG_RESERVED));
    EXPECT_GT(capability, static_cast<uint32_t>(HCCL_COMM_CONFIG_BUFFER_NAME));
}

TEST_F(OpbaseTestV2, Ut_HcclSetAndGetConfigV2_WhenLevelIsValid_ExpectSameLevel)
{
    for (int32_t level = 0; level <= 2; ++level) {
        HcclConfigValue input{};
        input.value = level;
        HcclConfigValue output{};
        EXPECT_EQ(HcclSetConfigV2(HCCL_DETERMINISTIC, input), HCCL_SUCCESS);
        EXPECT_EQ(HcclGetConfigV2(HCCL_DETERMINISTIC, &output), HCCL_SUCCESS);
        EXPECT_EQ(output.value, level);
    }
}

TEST_F(OpbaseTestV2, Ut_HcclSetConfigV2_WhenEnvironmentConfigured_ExpectEnvironmentValueKept)
{
    SetDeterministicState(2, true);
    HcclConfigValue input{};
    input.value = 1;
    EXPECT_EQ(HcclSetConfigV2(HCCL_DETERMINISTIC, input), HCCL_SUCCESS);

    HcclConfigValue output{};
    ASSERT_EQ(HcclGetConfigV2(HCCL_DETERMINISTIC, &output), HCCL_SUCCESS);
    EXPECT_EQ(output.value, 2);
}

TEST_F(OpbaseTestV2, Ut_HcclSetConfigV2_WhenLevelIsInvalid_ExpectErrorAndValueUnchanged)
{
    HcclConfigValue validValue{};
    validValue.value = 1;
    ASSERT_EQ(HcclSetConfigV2(HCCL_DETERMINISTIC, validValue), HCCL_SUCCESS);

    for (const int32_t invalidLevel : {-1, 3}) {
        HcclConfigValue invalidValue{};
        invalidValue.value = invalidLevel;
        EXPECT_EQ(HcclSetConfigV2(HCCL_DETERMINISTIC, invalidValue), HCCL_E_PARA);
    }

    HcclConfigValue output{};
    ASSERT_EQ(HcclGetConfigV2(HCCL_DETERMINISTIC, &output), HCCL_SUCCESS);
    EXPECT_EQ(output.value, validValue.value);
}

TEST_F(OpbaseTestV2, Ut_HcclSetConfigV2_WhenEnvironmentSetAndLevelInvalid_ExpectError)
{
    SetDeterministicState(2, true);
    HcclConfigValue input{};
    input.value = 3;
    EXPECT_EQ(HcclSetConfigV2(HCCL_DETERMINISTIC, input), HCCL_E_PARA);

    HcclConfigValue output{};
    ASSERT_EQ(HcclGetConfigV2(HCCL_DETERMINISTIC, &output), HCCL_SUCCESS);
    EXPECT_EQ(output.value, 2);
}

TEST_F(OpbaseTestV2, Ut_HcclGetConfigV2_WhenOutputIsNull_ExpectPointerError)
{
    EXPECT_EQ(HcclGetConfigV2(HCCL_DETERMINISTIC, nullptr), HCCL_E_PTR);
}

TEST_F(OpbaseTestV2, Ut_HcclGetConfigV2_WhenConfigTypeUnsupported_ExpectParameterError)
{
    HcclConfigValue output{};
    EXPECT_EQ(HcclGetConfigV2(HCCL_CONFIG_RESERVED, &output), HCCL_E_PARA);
}

TEST_F(OpbaseTestV2, Ut_RootInfoDetectBridge_WhenRegistrationRejected_ExpectExistingCallbacksUnchanged)
{
    const auto* registered = GetRootInfoDetectBridge();
    ASSERT_NE(nullptr, registered);
    const auto original = *registered;
    auto replacement = original;
    replacement.getRootInfo = [](HcclRootInfo*, RootInfoDetectBridge::DetectContext&) {
        return HCCL_E_PARA;
    };
    constexpr auto version = ROOT_INFO_DETECT_BRIDGE_VERSION;
    constexpr uint32_t size = sizeof(RootInfoDetectBridge);
    const struct {
        uint32_t version;
        uint32_t size;
        RootInfoDetectBridge bridge;
        HcclResult expected;
    } cases[] = {
        {0, size, replacement, HCCL_E_NOT_SUPPORT},
        {version, size - 1, replacement, HCCL_E_NOT_SUPPORT},
        {version, size, {nullptr, original.detectRankTable}, HCCL_E_PTR},
        {version, size, {replacement.getRootInfo, nullptr}, HCCL_E_PTR},
        {version, size, replacement, HCCL_E_INTERNAL},
    };
    for (const auto& item : cases) {
        SCOPED_TRACE(::testing::Message() << "version=" << item.version << ", size=" << item.size);
        EXPECT_EQ(item.expected, RegisterRootInfoDetectBridge(item.bridge, item.version, item.size));
        ASSERT_EQ(registered, GetRootInfoDetectBridge());
        EXPECT_EQ(original.getRootInfo, registered->getRootInfo);
        EXPECT_EQ(original.detectRankTable, registered->detectRankTable);
    }
}

TEST_F(OpbaseTestV2, Ut_RankGraphBuilderBridgeAdoptRankGraph_WhenValid_ExpectSuccess)
{
    const RankGraphBuilderBridge* bridge = GetRankGraphBuilderBridge();
    ASSERT_NE(bridge, nullptr);
    ASSERT_NE(bridge->adoptRankGraph, nullptr);

    std::unique_ptr<RankGraph> uniqueRankGraph = std::make_unique<RankGraph>(0);
    std::shared_ptr<RankGraph> sharedRankGraph;
    EXPECT_EQ(bridge->adoptRankGraph(std::move(uniqueRankGraph), sharedRankGraph), HCCL_SUCCESS);
    EXPECT_EQ(uniqueRankGraph, nullptr);
    ASSERT_NE(sharedRankGraph, nullptr);
    EXPECT_EQ(sharedRankGraph->GetMyRank(), 0);
}

const std::string rankTable_ut_stub_4p = R"(
    {
        "version": "2.0",
        "rank_count" : "4",
        "rank_list": [
            {
                "rank_id": 0,
                "local_id": 0,
                "level_list":  [
                    {
                        "level": 0,
                        "id" : "az0-rack0", 
                        "fabric_type": "INNER", 
                        "rank_addr_type": "",
                        "rank_addrs": []
                    }
                ]
            },
            {
                "rank_id": 1,
                "local_id": 1,
                "level_list":  [
                    {
                        "level": 0,
                        "id" : "az0-rack0", 
                        "fabric_type": "INNER", 
                        "rank_addr_type": "",
                        "rank_addrs": []
                    }
                ]
            },
            {
                "rank_id": 2,
                "local_id": 2,
                "level_list":  [
                    {
                        "level": 0,
                        "id" : "az0-rack0", 
                        "fabric_type": "INNER", 
                        "rank_addr_type": "",
                        "rank_addrs": []
                    }
                ]
            },
            {
                "rank_id": 3,
                "local_id": 3,
                "level_list":  [
                    {
                        "level": 0,
                        "id" : "az0-rack0", 
                        "fabric_type": "INNER", 
                        "rank_addr_type": "",
                        "rank_addrs": []
                    }
                ]
            }
        ],
 
        "replace_count" : 1,
        "replace_list" : [ 
            {"level": 0,  "group_id" : "az0-rack0", "backup_local_id": 64, "target_local_id": 1}
        ]
    }
)";

// ranktable 910 8p
static nlohmann::json rank_table_950_1server_8rank = nlohmann::json::object(
    {{"version", "2.0"},
     {"rank_count", "4"},
     {"rank_list", nlohmann::json::array(
                       {nlohmann::json::object(
                            {{"rank_id", 0},
                             {"local_id", 0},
                             {"level_list", nlohmann::json::array({nlohmann::json::object(
                                                {{"level", 0},
                                                 {"id", "az0-rack0"},
                                                 {"fabric_type", "INNER"},
                                                 {"rank_addr_type", ""},
                                                 {"rank_addrs", nlohmann::json::array()}})})}}),
                        nlohmann::json::object(
                            {{"rank_id", 1},
                             {"local_id", 1},
                             {"level_list", nlohmann::json::array({nlohmann::json::object(
                                                {{"level", 0},
                                                 {"id", "az0-rack0"},
                                                 {"fabric_type", "INNER"},
                                                 {"rank_addr_type", ""},
                                                 {"rank_addrs", nlohmann::json::array()}})})}}),
                        nlohmann::json::object(
                            {{"rank_id", 2},
                             {"local_id", 2},
                             {"level_list", nlohmann::json::array({nlohmann::json::object(
                                                {{"level", 0},
                                                 {"id", "az0-rack0"},
                                                 {"fabric_type", "INNER"},
                                                 {"rank_addr_type", ""},
                                                 {"rank_addrs", nlohmann::json::array()}})})}}),
                        nlohmann::json::object(
                            {{"rank_id", 3},
                             {"local_id", 3},
                             {"level_list", nlohmann::json::array({nlohmann::json::object(
                                                {{"level", 0},
                                                 {"id", "az0-rack0"},
                                                 {"fabric_type", "INNER"},
                                                 {"rank_addr_type", ""},
                                                 {"rank_addrs", nlohmann::json::array()}})})}})})}});

TEST_F(OpbaseTestV2, HcclBatchSendRecvV2)
{
    Hccl::CommParams commParams;
    std::unique_ptr<Hccl::HcclCommunicator> communicator = std::make_unique<Hccl::HcclCommunicator>(commParams);
    HcclComm comm = static_cast<HcclComm>(communicator.get());
    int a = 0;
    aclrtStream stream = static_cast<aclrtStream>(&a);

    u32 itemNum = 10;
    unique_ptr<HcclSendRecvItem> sendRecvInfo = make_unique<HcclSendRecvItem>();

    MOCKER_CPP(&HcclCommunicator::LoadOpbasedCollOp)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(static_cast<HcclResult (*)(const char*, u64, HcclDataType, const void*)>(&HcomCheckOpParamV2))
        .stubs()
        .with(mockcpp::any(), mockcpp::any(), mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    MOCKER(&HcomCheckUserRankV2).stubs().with(mockcpp::any(), mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    HcclResult result = HcclBatchSendRecvV2(sendRecvInfo.get(), itemNum, comm, stream);
    EXPECT_EQ(result, HCCL_SUCCESS);
}

TEST_F(OpbaseTestV2, HcclBatchSendRecvV2_With_Log)
{
    EnvConfig::GetInstance().logCfg.entryLogEnable = CfgField<bool>({"HCCL_ENTRY_LOG_ENABLE", true, CastBin2Bool});
    EnvConfig::GetInstance().logCfg.entryLogEnable.isParsed = true;
    MOCKER(HrtGetDevice).stubs().with(outBound(0)).will(returnValue(HcclResult::HCCL_SUCCESS));

    Hccl::CommParams commParams;
    std::unique_ptr<Hccl::HcclCommunicator> communicator = std::make_unique<Hccl::HcclCommunicator>(commParams);
    HcclComm comm = static_cast<HcclComm>(communicator.get());
    int a = 0;
    aclrtStream stream = static_cast<aclrtStream>(&a);

    u32 itemNum = 10;
    unique_ptr<HcclSendRecvItem> sendRecvInfo = make_unique<HcclSendRecvItem>();

    MOCKER_CPP(&HcclCommunicator::LoadOpbasedCollOp)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(static_cast<HcclResult (*)(const char*, u64, HcclDataType, const void*)>(&HcomCheckOpParamV2))
        .stubs()
        .with(mockcpp::any(), mockcpp::any(), mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    MOCKER(&HcomCheckUserRankV2).stubs().with(mockcpp::any(), mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    HcclResult result = HcclBatchSendRecvV2(sendRecvInfo.get(), itemNum, comm, stream);
    EXPECT_EQ(result, HCCL_SUCCESS);

    EnvConfig::GetInstance().logCfg.entryLogEnable.value = false;
}

TEST_F(OpbaseTestV2, HcclAlltoAllV2)
{
    Hccl::CommParams commParams;
    std::unique_ptr<Hccl::HcclCommunicator> communicator = std::make_unique<Hccl::HcclCommunicator>(commParams);
    HcclComm comm = static_cast<HcclComm>(communicator.get());
    void* sendBuf = nullptr;
    uint64_t sendCount = 10;
    HcclDataType sendType = HCCL_DATA_TYPE_INT32;
    void* recvBuf = nullptr;
    uint64_t recvCount = 10;
    HcclDataType recvType = HCCL_DATA_TYPE_INT32;
    int a = 0;
    aclrtStream stream = static_cast<aclrtStream>(&a);

    MOCKER_CPP(&HcclCommunicator::LoadOpbasedCollOp)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    HcclResult result = HcclAlltoAllV2(sendBuf, sendCount, sendType, recvBuf, recvCount, recvType, comm, stream);
    EXPECT_EQ(result, HCCL_SUCCESS);
}

TEST_F(OpbaseTestV2, HcclAlltoAllV2_With_Log)
{
    EnvConfig::GetInstance().logCfg.entryLogEnable = CfgField<bool>({"HCCL_ENTRY_LOG_ENABLE", true, CastBin2Bool});
    EnvConfig::GetInstance().logCfg.entryLogEnable.isParsed = true;
    MOCKER(HrtGetDevice).stubs().with(outBound(0)).will(returnValue(HcclResult::HCCL_SUCCESS));

    Hccl::CommParams commParams;
    std::unique_ptr<Hccl::HcclCommunicator> communicator = std::make_unique<Hccl::HcclCommunicator>(commParams);
    HcclComm comm = static_cast<HcclComm>(communicator.get());
    void* sendBuf = nullptr;
    uint64_t sendCount = 10;
    HcclDataType sendType = HCCL_DATA_TYPE_INT32;
    void* recvBuf = nullptr;
    uint64_t recvCount = 10;
    HcclDataType recvType = HCCL_DATA_TYPE_INT32;
    int a = 0;
    aclrtStream stream = static_cast<aclrtStream>(&a);

    MOCKER_CPP(&HcclCommunicator::LoadOpbasedCollOp)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    HcclResult result = HcclAlltoAllV2(sendBuf, sendCount, sendType, recvBuf, recvCount, recvType, comm, stream);
    EXPECT_EQ(result, HCCL_SUCCESS);

    EnvConfig::GetInstance().logCfg.entryLogEnable.value = false;
}

TEST_F(OpbaseTestV2, HcclAlltoAllVV2)
{
    Hccl::CommParams commParams;
    std::unique_ptr<Hccl::HcclCommunicator> communicator = std::make_unique<Hccl::HcclCommunicator>(commParams);
    HcclComm comm = static_cast<HcclComm>(communicator.get());
    void* sendBuf = nullptr;
    void* sendCounts = (void*)0x1000000;
    HcclDataType sendType = HCCL_DATA_TYPE_INT32;
    void* recvBuf = nullptr;
    void* recvCounts = (void*)0x1000001;
    void* sdispls = nullptr;
    void* rdispls = nullptr;

    HcclDataType recvType = HCCL_DATA_TYPE_INT32;
    int a = 0;
    aclrtStream stream = static_cast<aclrtStream>(&a);

    MOCKER_CPP(&HcclCommunicator::LoadOpbasedCollOp)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    HcclResult result
        = HcclAlltoAllVV2(sendBuf, sendCounts, sdispls, sendType, recvBuf, recvCounts, rdispls, recvType, comm, stream);
    EXPECT_EQ(result, HCCL_SUCCESS);
}

TEST_F(OpbaseTestV2, HcclAlltoAllVV2_With_Log)
{
    EnvConfig::GetInstance().logCfg.entryLogEnable = CfgField<bool>({"HCCL_ENTRY_LOG_ENABLE", true, CastBin2Bool});
    EnvConfig::GetInstance().logCfg.entryLogEnable.isParsed = true;
    MOCKER(HrtGetDevice).stubs().with(outBound(0)).will(returnValue(HcclResult::HCCL_SUCCESS));

    Hccl::CommParams commParams;
    std::unique_ptr<Hccl::HcclCommunicator> communicator = std::make_unique<Hccl::HcclCommunicator>(commParams);
    HcclComm comm = static_cast<HcclComm>(communicator.get());
    void* sendBuf = nullptr;
    void* sendCounts = (void*)0x1000000;
    HcclDataType sendType = HCCL_DATA_TYPE_INT32;
    void* recvBuf = nullptr;
    void* recvCounts = (void*)0x1000001;
    void* sdispls = nullptr;
    void* rdispls = nullptr;

    HcclDataType recvType = HCCL_DATA_TYPE_INT32;
    int a = 0;
    aclrtStream stream = static_cast<aclrtStream>(&a);

    MOCKER_CPP(&HcclCommunicator::LoadOpbasedCollOp)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    HcclResult result
        = HcclAlltoAllVV2(sendBuf, sendCounts, sdispls, sendType, recvBuf, recvCounts, rdispls, recvType, comm, stream);
    EXPECT_EQ(result, HCCL_SUCCESS);

    EnvConfig::GetInstance().logCfg.entryLogEnable.value = false;
}

TEST_F(OpbaseTestV2, HcclCommInitClusterInfoV2_1)
{
    string clusterInfo = "clusterInfo";
    uint32_t rank = 0;
    Hccl::CommParams commParams;
    std::unique_ptr<Hccl::HcclCommunicator> communicator = std::make_unique<Hccl::HcclCommunicator>(commParams);
    HcclComm comm = static_cast<HcclComm>(communicator.get());
    MOCKER_CPP(&HcclCommunicator::Init, HcclResult(HcclCommunicator::*)(const std::string&))
        .stubs()
        .with(mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    HcclResult ret = HcclCommInitClusterInfoV2(clusterInfo.c_str(), rank, &comm);
    EXPECT_EQ(ret, HCCL_E_PARA);
}

TEST_F(OpbaseTestV2, HcclCommInitClusterInfoV2)
{
    HcclComm comm;
    CommManager::GetInstance(0).GetCommInfoV2().hcclGroupMap.clear();
    CommManager::GetInstance(0).GetCommInfoV2().pComm = nullptr;
    MOCKER(HrtGetDevice).stubs().with(outBound(0)).will(returnValue(HcclResult::HCCL_SUCCESS));

    nlohmann::json rank_table = rank_table_950_1server_8rank;
    char file_name_t[] = "./st_hcom_test_rank_table_1server_8rank_950.json";
    std::ofstream outfile(file_name_t, std::ios::out | std::ios::trunc | std::ios::binary);

    if (outfile.is_open()) {
        outfile << std::setw(1) << rank_table << std::endl;
        HCCL_INFO("open %s success", file_name_t);
    } else {
        HCCL_ERROR("open %s failed", file_name_t);
    }

    outfile.close();
    s32 deviceId = 0;
    char* identify = "0";
    s32 rankSize = 1;
    s32 rank = atoi(identify);
    Hccl::DevType devType = Hccl::DevType::DEV_TYPE_950;

    char* clusterInfo = "./st_hcom_test_rank_table_1server_8rank_950.json";
    MOCKER(HrtGetDeviceType).stubs().with(outBound(devType)).will(returnValue(HcclResult::HCCL_SUCCESS));
    MOCKER_CPP(&HcclCommunicator::Init, HcclResult(HcclCommunicator::*)(const std::string&))
        .stubs()
        .with(mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&CommunicatorImpl::SetCommExecuteConfig).stubs().will(ignoreReturnValue());
    auto ret = HcclCommInitClusterInfoV2(clusterInfo, rank, &comm);
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

void PrepareCommConfig(
    HcclCommConfig& config, uint32_t hcclBufferSize = 200, string worldgroup = "hccl_world_group",
    uint32_t hcclDeterministic = 1, uint32_t hcclOpExpansionMode = 0)
{
    config.hcclBufferSize = hcclBufferSize;
    const size_t worldgroupSize = worldgroup.size() + 1;
    size_t commNameCopySize = worldgroupSize;
    if (commNameCopySize > sizeof(config.hcclCommName)) {
        commNameCopySize = sizeof(config.hcclCommName);
    }
    std::strncpy(config.hcclCommName, worldgroup.c_str(), commNameCopySize);
    if (worldgroupSize > sizeof(config.hcclCommName)) {
        config.hcclCommName[sizeof(config.hcclCommName) - 1] = '\0';
    }

    size_t reservedCopySize = worldgroupSize;
    if (reservedCopySize > sizeof(config.reserved)) {
        reservedCopySize = sizeof(config.reserved);
    }
    std::strncpy(config.reserved, worldgroup.c_str(), reservedCopySize);
    if (worldgroupSize > sizeof(config.reserved)) {
        config.reserved[sizeof(config.reserved) - 1] = '\0';
    }
    config.hcclDeterministic = hcclDeterministic;
    config.hcclOpExpansionMode = hcclOpExpansionMode;
    std::strncpy(config.hcclUdi, worldgroup.c_str(), worldgroup.size() + 1);
}

static void MockSubCommConfigV2Dependencies(HcclGroupParamsV2& groupParamsV2Tem)
{
    MOCKER(HrtGetDevice).stubs().with(outBound(0)).will(returnValue(HcclResult::HCCL_SUCCESS));

    groupParamsV2Tem.groupRank = 0;
    MOCKER(GetHcomRankListV2)
        .stubs()
        .with(mockcpp::any(), mockcpp::any(), outBound(groupParamsV2Tem))
        .will(returnValue(HCCL_SUCCESS));

    MOCKER_CPP(static_cast<HcclResult (CommunicatorImpl::*)(
                   const CommParams& subCommParams, const std::vector<u32>& rankIds, CommunicatorImpl* subCommImpl,
                   HcclCommConfig& subConfig)>(&CommunicatorImpl::CreateSubComm))
        .stubs()
        .with(mockcpp::any(), mockcpp::any(), mockcpp::any(), mockcpp::any())
        .will(invoke(
            +[](CommunicatorImpl*, const CommParams&, const std::vector<u32>&, CommunicatorImpl* subCommImpl,
                HcclCommConfig&) -> HcclResult {
                // 模拟真实建域成功后的设备归属，避免后续 SetAccelerator 使用未初始化设备号。
                subCommImpl->devLogicId = 0;
                return HCCL_SUCCESS;
            }));
}

static void PrepareSubCommConfigV2WorldManagerState(bool setIdleStatus = false)
{
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> communicator = std::make_shared<Hccl::HcclCommunicator>(commParams);
    HcclGroupParamsV2 groupParams;
    groupParams.pComm = communicator;
    std::map<std::string, HcclGroupParamsV2> groupMap = {{"hccl_world_group", groupParams}};
    HcclCommInfoV2& commInfo = CommManager::GetInstance(0).GetCommInfoV2();
    commInfo.hcclGroupMap = groupMap;
    commInfo.commParams = commParams;
    commInfo.isUsed = true;
    commInfo.pComm = communicator;
    if (setIdleStatus) {
        commInfo.status = DeviceStatus::DEVICE_IDLE;
    }
}

struct SubCommConfigV2TestContext {
    std::shared_ptr<Hccl::HcclCommunicator> communicator;
    HcclComm comm;
    HcclComm subComm;
    uint32_t rankNum;
    uint32_t rankIds;
    uint64_t subCommId;
    uint32_t subCommRankId;
    HcclCommConfig config;
};

static SubCommConfigV2TestContext
ConstructSubCommConfigV2TestContext(uint64_t subCommId, const std::string& worldgroup, uint32_t hcclBufferSize = 200)
{
    SubCommConfigV2TestContext context;
    context.communicator = std::make_shared<Hccl::HcclCommunicator>(Hccl::CommParams{});
    context.comm = static_cast<HcclComm>(context.communicator.get());
    context.subComm = nullptr;
    context.rankNum = 1;
    context.rankIds = 0;
    context.subCommId = subCommId;
    context.subCommRankId = 1;
    PrepareCommConfig(context.config, hcclBufferSize, worldgroup, 1, 0);
    return context;
}

TEST_F(OpbaseTestV2, HcclCommInitClusterInfoConfigV2)
{
    nlohmann::json rank_table = rank_table_950_1server_8rank;
    char file_name_t[] = "./st_hcom_test_rank_table_1server_8rank_950.json";
    std::ofstream outfile(file_name_t, std::ios::out | std::ios::trunc | std::ios::binary);

    if (outfile.is_open()) {
        outfile << std::setw(1) << rank_table << std::endl;
        HCCL_INFO("open %s success", file_name_t);
    } else {
        HCCL_ERROR("open %s failed", file_name_t);
    }

    outfile.close();
    s32 deviceId = 0;
    char* identify = "0";
    s32 rankSize = 1;
    s32 rank = atoi(identify);

    char* clusterInfo = "./st_hcom_test_rank_table_1server_8rank_950.json";

    HcclCommConfig config;
    string worldgroup = "hccl_world_group";
    PrepareCommConfig(config, 200, worldgroup, 2, 0);
    HcclComm comm = nullptr;

    // 打桩GetCommInfoV2。
    CommManager::GetInstance(0).GetCommInfoV2().hcclGroupMap.clear();
    CommManager::GetInstance(0).GetCommInfoV2().pComm = nullptr;

    MOCKER_CPP(&HcclCommunicator::Init, HcclResult(HcclCommunicator::*)(const std::string&))
        .stubs()
        .with(mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&CommunicatorImpl::SetCommExecuteConfig).stubs().will(ignoreReturnValue());
    config.hcclDeterministic = 3U;
    EXPECT_EQ(HcclCommInitClusterInfoConfigV2(clusterInfo, rank, &config, &comm), HCCL_E_PARA);
    EXPECT_EQ(comm, nullptr);

    config.hcclDeterministic = 2U;
    auto ret = HcclCommInitClusterInfoConfigV2(clusterInfo, rank, &config, &comm);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    ASSERT_NE(comm, nullptr);
    EXPECT_EQ(static_cast<HcclCommunicator*>(comm)->config.hcclDeterministic, 2U);
}

TEST_F(OpbaseTestV2, HcclCommInitClusterInfoConfigV2_CONFIGNOTSET)
{
    nlohmann::json rank_table = rank_table_950_1server_8rank;
    char file_name_t[] = "./st_hcom_test_rank_table_1server_8rank_950.json";
    std::ofstream outfile(file_name_t, std::ios::out | std::ios::trunc | std::ios::binary);

    if (outfile.is_open()) {
        outfile << std::setw(1) << rank_table << std::endl;
        HCCL_INFO("open %s success", file_name_t);
    } else {
        HCCL_ERROR("open %s failed", file_name_t);
    }

    outfile.close();
    s32 deviceId = 0;
    char* identify = "0";
    s32 rankSize = 1;
    s32 rank = atoi(identify);

    char* clusterInfo = "./st_hcom_test_rank_table_1server_8rank_950.json";

    HcclCommConfig config;
    string worldgroup = "hccl_world_group";
    PrepareCommConfig(config, HCCL_COMM_BUFFSIZE_CONFIG_NOT_SET, worldgroup, HCCL_COMM_DETERMINISTIC_CONFIG_NOT_SET, 0);
    SetDeterministicState(2U, false);
    HcclComm comm;

    // 打桩GetCommInfoV2。
    CommManager::GetInstance(0).GetCommInfoV2().hcclGroupMap.clear();
    CommManager::GetInstance(0).GetCommInfoV2().pComm = nullptr;

    MOCKER_CPP(&HcclCommunicator::Init, HcclResult(HcclCommunicator::*)(const std::string&))
        .stubs()
        .with(mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&CommunicatorImpl::SetCommExecuteConfig).stubs().will(ignoreReturnValue());
    auto ret = HcclCommInitClusterInfoConfigV2(clusterInfo, rank, &config, &comm);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    ASSERT_NE(comm, nullptr);
    EXPECT_EQ(static_cast<HcclCommunicator*>(comm)->config.hcclDeterministic, 2U);
}

class OpbaseInvalidEnvDeathTest : public testing::Test {};

TEST_F(OpbaseInvalidEnvDeathTest, Ut_HcclCommInitClusterInfoConfigV2_WhenEnvironmentInvalid_ExpectParameterError)
{
    struct InvalidEnvCase {
        const char* name;
        const char* value;
    };
    constexpr InvalidEnvCase invalidEnvCases[]
        = {{"HCCL_RDMA_TIMEOUT", "-1"}, {"HCCL_BUFFSIZE", "-1"}, {"HCCL_DETERMINISTIC", "invalid"}};
    constexpr char rankTableFile[] = "./ut_hcomm_invalid_env_ranktable.json";
    std::ofstream file(rankTableFile);
    ASSERT_TRUE(file.is_open());
    file << R"({"rank_count":1})";
    file.close();

    // threadsafe 模式会重新启动进程，保证 EnvConfig 首次读取非法环境变量。
    const auto oldStyle = ::testing::GTEST_FLAG(death_test_style);
    ::testing::GTEST_FLAG(death_test_style) = "threadsafe";
    for (const auto& envCase : invalidEnvCases) {
        EXPECT_EXIT(
            {
                for (const auto& candidate : invalidEnvCases) {
                    unsetenv(candidate.name);
                }
                setenv(envCase.name, envCase.value, 1);
                MOCKER(CallSingletons).stubs().will(returnValue(HCCL_SUCCESS));

                HcclCommConfig config{};
                HcclCommConfigInit(&config);
                HcclComm comm = nullptr;
                HcclResult ret = HcclCommInitClusterInfoConfigV2(rankTableFile, 0, &config, &comm);
                _exit(ret == HCCL_E_PARA ? 0 : 1);
            },
            ::testing::ExitedWithCode(0), "");
    }
    ::testing::GTEST_FLAG(death_test_style) = oldStyle;
    unlink(rankTableFile);
}

TEST_F(OpbaseInvalidEnvDeathTest, Ut_HcclSetConfigV2_WhenEnvironmentInvalid_ExpectParameterError)
{
    struct InvalidEnvCase {
        const char* name;
        const char* value;
    };
    constexpr InvalidEnvCase invalidEnvCases[]
        = {{"HCCL_RDMA_TIMEOUT", "-1"}, {"HCCL_BUFFSIZE", "-1"}, {"HCCL_DETERMINISTIC", "invalid"}};
    const auto oldStyle = ::testing::GTEST_FLAG(death_test_style);
    ::testing::GTEST_FLAG(death_test_style) = "threadsafe";
    for (const auto& envCase : invalidEnvCases) {
        EXPECT_EXIT(
            {
                for (const auto& candidate : invalidEnvCases) {
                    unsetenv(candidate.name);
                }
                setenv(envCase.name, envCase.value, 1);
                HcclConfigValue configValue{};
                configValue.value = 1;
                HcclResult ret = HcclSetConfigV2(HCCL_DETERMINISTIC, configValue);
                _exit(ret == HCCL_E_PARA ? 0 : 1);
            },
            ::testing::ExitedWithCode(0), "");
    }
    ::testing::GTEST_FLAG(death_test_style) = oldStyle;
}

TEST_F(OpbaseInvalidEnvDeathTest, Ut_HcclGetConfigV2_WhenEnvironmentInvalid_ExpectParameterError)
{
    struct InvalidEnvCase {
        const char* name;
        const char* value;
    };
    constexpr InvalidEnvCase invalidEnvCases[]
        = {{"HCCL_RDMA_TIMEOUT", "-1"}, {"HCCL_BUFFSIZE", "-1"}, {"HCCL_DETERMINISTIC", "invalid"}};
    const auto oldStyle = ::testing::GTEST_FLAG(death_test_style);
    ::testing::GTEST_FLAG(death_test_style) = "threadsafe";
    for (const auto& envCase : invalidEnvCases) {
        EXPECT_EXIT(
            {
                for (const auto& candidate : invalidEnvCases) {
                    unsetenv(candidate.name);
                }
                setenv(envCase.name, envCase.value, 1);
                HcclConfigValue configValue{};
                HcclResult ret = HcclGetConfigV2(HCCL_DETERMINISTIC, &configValue);
                _exit(ret == HCCL_E_PARA ? 0 : 1);
            },
            ::testing::ExitedWithCode(0), "");
    }
    ::testing::GTEST_FLAG(death_test_style) = oldStyle;
}

TEST_F(OpbaseTestV2, HcclGetRankIdV2)
{
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    HcclComm comm = static_cast<HcclComm>(hcclComm.get());
    uint32_t rank = 0;
    MOCKER_CPP(&HcclCommunicator::GetRankId).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    HcclResult ret = HcclGetRankIdV2(comm, &rank);
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

TEST_F(OpbaseTestV2, HcclGetCommNameV2)
{
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    HcclComm comm = static_cast<HcclComm>(hcclComm.get());
    char* commName = new char[100];
    HcclResult ret = HcclGetCommNameV2(comm, commName);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    delete[] commName;
}

TEST_F(OpbaseTestV2, HcclGetRankSizeV2)
{
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    HcclComm comm = static_cast<HcclComm>(hcclComm.get());
    uint32_t rankSize;
    MOCKER_CPP(&HcclCommunicator::GetRankSize).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    HcclResult ret = HcclGetRankSizeV2(comm, &rankSize);
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

TEST_F(OpbaseTestV2, HcclAlltoAllVCV2)
{
    // Prepare test data
    void* sendBuf = nullptr;
    void* sendCountMatrix = (void*)0x1000000;
    void* recvBuf = nullptr;
    HcclDataType sendType = HCCL_DATA_TYPE_INT8;
    HcclDataType recvType = HCCL_DATA_TYPE_INT8;
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    HcclComm comm = static_cast<HcclComm>(hcclComm.get());
    int a = 0;
    rtStream_t stream = static_cast<rtStream_t>(&a);

    MOCKER_CPP(&HcclCommunicator::LoadOpbasedCollOp)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    HcclResult result = HcclAlltoAllVCV2(sendBuf, sendCountMatrix, sendType, recvBuf, recvType, comm, stream);
    EXPECT_EQ(result, HCCL_SUCCESS);
}

TEST_F(OpbaseTestV2, HcclAlltoAllVCV2_With_Log)
{
    EnvConfig::GetInstance().logCfg.entryLogEnable = CfgField<bool>({"HCCL_ENTRY_LOG_ENABLE", true, CastBin2Bool});
    EnvConfig::GetInstance().logCfg.entryLogEnable.isParsed = true;
    MOCKER(HrtGetDevice).stubs().with(outBound(0)).will(returnValue(HcclResult::HCCL_SUCCESS));

    // Prepare test data
    void* sendBuf = nullptr;
    void* sendCountMatrix = (void*)0x1000000;
    void* recvBuf = nullptr;
    HcclDataType sendType = HCCL_DATA_TYPE_INT8;
    HcclDataType recvType = HCCL_DATA_TYPE_INT8;
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    HcclComm comm = static_cast<HcclComm>(hcclComm.get());
    int a = 0;
    rtStream_t stream = static_cast<rtStream_t>(&a);

    MOCKER_CPP(&HcclCommunicator::LoadOpbasedCollOp)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    HcclResult result = HcclAlltoAllVCV2(sendBuf, sendCountMatrix, sendType, recvBuf, recvType, comm, stream);
    EXPECT_EQ(result, HCCL_SUCCESS);

    EnvConfig::GetInstance().logCfg.entryLogEnable.value = false;
}

TEST_F(OpbaseTestV2, HcclReduceV2_Sum_ShouldPass_WhenValidParams)
{
    // Mock objects and parameters
    void* sendBuf = nullptr;
    void* recvBuf = nullptr;
    uint64_t count = 10;
    HcclDataType dataType = HCCL_DATA_TYPE_INT8;
    HcclReduceOp op = HCCL_REDUCE_SUM;
    uint32_t root = 0;
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    hcclComm->pimpl->rankSize = 4;
    HcclComm comm = static_cast<HcclComm>(hcclComm.get());
    aclrtStream stream = &count;
    Hccl::DevType devType = Hccl::DevType::DEV_TYPE_950;

    MOCKER_CPP(&HcclCommunicator::LoadOpbasedCollOp)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    HcclResult result = HcclReduceV2(sendBuf, recvBuf, count, dataType, op, root, comm, stream);
    EXPECT_EQ(result, HCCL_SUCCESS);
}

TEST_F(OpbaseTestV2, HcclReduceV2_Sum_ShouldPass_WhenValidParams_With_Log)
{
    EnvConfig::GetInstance().logCfg.entryLogEnable = CfgField<bool>({"HCCL_ENTRY_LOG_ENABLE", true, CastBin2Bool});
    EnvConfig::GetInstance().logCfg.entryLogEnable.isParsed = true;
    MOCKER(HrtGetDevice).stubs().with(outBound(0)).will(returnValue(HcclResult::HCCL_SUCCESS));

    // Mock objects and parameters
    void* sendBuf = nullptr;
    void* recvBuf = nullptr;
    uint64_t count = 10;
    HcclDataType dataType = HCCL_DATA_TYPE_INT8;
    HcclReduceOp op = HCCL_REDUCE_SUM;
    uint32_t root = 0;
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    hcclComm->pimpl->rankSize = 4;
    HcclComm comm = static_cast<HcclComm>(hcclComm.get());
    aclrtStream stream = &count;
    Hccl::DevType devType = Hccl::DevType::DEV_TYPE_950;

    MOCKER_CPP(&HcclCommunicator::LoadOpbasedCollOp)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    HcclResult result = HcclReduceV2(sendBuf, recvBuf, count, dataType, op, root, comm, stream);
    EXPECT_EQ(result, HCCL_SUCCESS);

    EnvConfig::GetInstance().logCfg.entryLogEnable.value = false;
}

TEST_F(OpbaseTestV2, HcclReduceV2_PROD_ShouldFail_WhenValidParams)
{
    // Mock objects and parameters
    void* sendBuf = nullptr;
    void* recvBuf = nullptr;
    uint64_t count = 10;
    HcclDataType dataType = HCCL_DATA_TYPE_INT8;
    HcclReduceOp op = HCCL_REDUCE_PROD;
    uint32_t root = 0;
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    HcclComm comm = static_cast<HcclComm>(hcclComm.get());
    aclrtStream stream = &count;
    Hccl::DevType devType = Hccl::DevType::DEV_TYPE_950;

    MOCKER_CPP(&HcclCommunicator::LoadOpbasedCollOp)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    HcclResult result = HcclReduceV2(sendBuf, recvBuf, count, dataType, op, root, comm, stream);
    EXPECT_EQ(result, HCCL_E_NOT_SUPPORT);
}

TEST_F(OpbaseTestV2, HcclReduceV2_MAX_ShouldPass_WhenValidParams)
{
    // Mock objects and parameters
    void* sendBuf = nullptr;
    void* recvBuf = nullptr;
    uint64_t count = 10;
    HcclDataType dataType = HCCL_DATA_TYPE_INT8;
    HcclReduceOp op = HCCL_REDUCE_MAX;
    uint32_t root = 0;
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    hcclComm->pimpl->rankSize = 4;
    HcclComm comm = static_cast<HcclComm>(hcclComm.get());
    aclrtStream stream = &count;
    Hccl::DevType devType = Hccl::DevType::DEV_TYPE_950;

    MOCKER_CPP(&HcclCommunicator::LoadOpbasedCollOp)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    HcclResult result = HcclReduceV2(sendBuf, recvBuf, count, dataType, op, root, comm, stream);
    EXPECT_EQ(result, HCCL_SUCCESS);
}

TEST_F(OpbaseTestV2, HcclReduceV2_MIN_ShouldPass_WhenValidParams)
{
    // Mock objects and parameters
    void* sendBuf = nullptr;
    void* recvBuf = nullptr;
    uint64_t count = 10;
    HcclDataType dataType = HCCL_DATA_TYPE_INT8;
    HcclReduceOp op = HCCL_REDUCE_MIN;
    uint32_t root = 0;
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    hcclComm->pimpl->rankSize = 4;
    HcclComm comm = static_cast<HcclComm>(hcclComm.get());
    aclrtStream stream = &count;
    Hccl::DevType devType = Hccl::DevType::DEV_TYPE_950;

    MOCKER_CPP(&HcclCommunicator::LoadOpbasedCollOp)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    HcclResult result = HcclReduceV2(sendBuf, recvBuf, count, dataType, op, root, comm, stream);
    EXPECT_EQ(result, HCCL_SUCCESS);
}

TEST_F(OpbaseTestV2, HcclAllReduceV2_Sum_ShouldPass_WhenValidParams_v2)
{
    // Mock objects and parameters
    void* sendBuf = nullptr;
    void* recvBuf = nullptr;
    uint64_t count = 10;
    HcclDataType dataType = HCCL_DATA_TYPE_INT8;
    HcclReduceOp op = HCCL_REDUCE_SUM;
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    HcclComm comm = static_cast<HcclComm>(hcclComm.get());
    aclrtStream stream = &count;
    Hccl::DevType devType = Hccl::DevType::DEV_TYPE_950;
    MOCKER_CPP(&HcclCommunicator::LoadOpbasedCollOp)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    HcclResult result = HcclAllReduceV2(sendBuf, recvBuf, count, dataType, op, comm, stream);
    EXPECT_EQ(result, HCCL_SUCCESS);
}

TEST_F(OpbaseTestV2, HcclAllReduceV2_Sum_ShouldPass_WhenValidParams_v2_With_Log)
{
    EnvConfig::GetInstance().logCfg.entryLogEnable = CfgField<bool>({"HCCL_ENTRY_LOG_ENABLE", true, CastBin2Bool});
    EnvConfig::GetInstance().logCfg.entryLogEnable.isParsed = true;
    MOCKER(HrtGetDevice).stubs().with(outBound(0)).will(returnValue(HcclResult::HCCL_SUCCESS));

    // Mock objects and parameters
    void* sendBuf = nullptr;
    void* recvBuf = nullptr;
    uint64_t count = 10;
    HcclDataType dataType = HCCL_DATA_TYPE_INT8;
    HcclReduceOp op = HCCL_REDUCE_SUM;
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    HcclComm comm = static_cast<HcclComm>(hcclComm.get());
    aclrtStream stream = &count;
    Hccl::DevType devType = Hccl::DevType::DEV_TYPE_950;
    MOCKER_CPP(&HcclCommunicator::LoadOpbasedCollOp)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    HcclResult result = HcclAllReduceV2(sendBuf, recvBuf, count, dataType, op, comm, stream);
    EXPECT_EQ(result, HCCL_SUCCESS);

    EnvConfig::GetInstance().logCfg.entryLogEnable.value = false;
}

TEST_F(OpbaseTestV2, HcclAllReduceV2_PROD_ShouldFail_WhenValidParams_v2)
{
    // Mock objects and parameters
    void* sendBuf = nullptr;
    void* recvBuf = nullptr;
    uint64_t count = 10;
    HcclDataType dataType = HCCL_DATA_TYPE_INT8;
    HcclReduceOp op = HCCL_REDUCE_PROD;
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    HcclComm comm = static_cast<HcclComm>(hcclComm.get());
    aclrtStream stream = &count;
    Hccl::DevType devType = Hccl::DevType::DEV_TYPE_950;
    MOCKER_CPP(&HcclCommunicator::LoadOpbasedCollOp)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    HcclResult result = HcclAllReduceV2(sendBuf, recvBuf, count, dataType, op, comm, stream);
    EXPECT_EQ(result, HCCL_E_NOT_SUPPORT);
}

TEST_F(OpbaseTestV2, HcclAllReduceV2_MAX_ShouldPass_WhenValidParams_v2)
{
    // Mock objects and parameters
    void* sendBuf = nullptr;
    void* recvBuf = nullptr;
    uint64_t count = 10;
    HcclDataType dataType = HCCL_DATA_TYPE_INT8;
    HcclReduceOp op = HCCL_REDUCE_MAX;
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    HcclComm comm = static_cast<HcclComm>(hcclComm.get());
    aclrtStream stream = &count;
    Hccl::DevType devType = Hccl::DevType::DEV_TYPE_950;
    MOCKER_CPP(&HcclCommunicator::LoadOpbasedCollOp)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    HcclResult result = HcclAllReduceV2(sendBuf, recvBuf, count, dataType, op, comm, stream);
    EXPECT_EQ(result, HCCL_SUCCESS);
}

TEST_F(OpbaseTestV2, HcclAllReduceV2_MIN_ShouldPass_WhenValidParams_v2)
{
    // Mock objects and parameters
    void* sendBuf = nullptr;
    void* recvBuf = nullptr;
    uint64_t count = 10;
    HcclDataType dataType = HCCL_DATA_TYPE_INT8;
    HcclReduceOp op = HCCL_REDUCE_MIN;
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    HcclComm comm = static_cast<HcclComm>(hcclComm.get());
    aclrtStream stream = &count;
    Hccl::DevType devType = Hccl::DevType::DEV_TYPE_950;
    MOCKER_CPP(&HcclCommunicator::LoadOpbasedCollOp)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    HcclResult result = HcclAllReduceV2(sendBuf, recvBuf, count, dataType, op, comm, stream);
    EXPECT_EQ(result, HCCL_SUCCESS);
}

TEST_F(OpbaseTestV2, HcclBroadcastV2_ShouldReturnSuccess_WhenAllParamsValid)
{
    void* buf = nullptr;
    uint64_t count = 10;
    HcclDataType dataType = HCCL_DATA_TYPE_INT32;
    uint32_t root = 0;
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    hcclComm->pimpl->rankSize = 4;
    HcclComm comm = static_cast<HcclComm>(hcclComm.get());
    aclrtStream stream = &count;
    MOCKER_CPP(&HcclCommunicator::LoadOpbasedCollOp)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    HcclResult result = HcclBroadcastV2(buf, count, dataType, root, comm, stream);
    EXPECT_EQ(result, HCCL_SUCCESS);
}

TEST_F(OpbaseTestV2, HcclBroadcastV2_ShouldReturnSuccess_WhenAllParamsValid_With_Log)
{
    EnvConfig::GetInstance().logCfg.entryLogEnable = CfgField<bool>({"HCCL_ENTRY_LOG_ENABLE", true, CastBin2Bool});
    EnvConfig::GetInstance().logCfg.entryLogEnable.isParsed = true;
    MOCKER(HrtGetDevice).stubs().with(outBound(0)).will(returnValue(HcclResult::HCCL_SUCCESS));

    void* buf = nullptr;
    uint64_t count = 10;
    HcclDataType dataType = HCCL_DATA_TYPE_INT32;
    uint32_t root = 0;
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    hcclComm->pimpl->rankSize = 4;
    HcclComm comm = static_cast<HcclComm>(hcclComm.get());
    aclrtStream stream = &count;
    MOCKER_CPP(&HcclCommunicator::LoadOpbasedCollOp)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    HcclResult result = HcclBroadcastV2(buf, count, dataType, root, comm, stream);
    EXPECT_EQ(result, HCCL_SUCCESS);

    EnvConfig::GetInstance().logCfg.entryLogEnable.value = false;
}

TEST_F(OpbaseTestV2, HcclAllocComResourceByTilingV2)
{
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    HcclComm comm = static_cast<HcclComm>(hcclComm.get());
    int dd = 0;
    void* stream = static_cast<void*>(&dd);
    void* mc2Tiling = static_cast<void*>(&dd);
    void* commContext = static_cast<void*>(&dd);
    MOCKER_CPP(&HcclCommunicator::AllocCommResource)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    HcclResult ret = HcclAllocComResourceByTilingV2(comm, stream, mc2Tiling, &commContext);
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

TEST_F(OpbaseTestV2, HcclAllocComResourceByTilingV2_With_Log)
{
    EnvConfig::GetInstance().logCfg.entryLogEnable = CfgField<bool>({"HCCL_ENTRY_LOG_ENABLE", true, CastBin2Bool});
    EnvConfig::GetInstance().logCfg.entryLogEnable.isParsed = true;
    MOCKER(HrtGetDevice).stubs().with(outBound(0)).will(returnValue(HcclResult::HCCL_SUCCESS));

    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    HcclComm comm = static_cast<HcclComm>(hcclComm.get());
    int dd = 0;
    void* stream = static_cast<void*>(&dd);
    void* mc2Tiling = static_cast<void*>(&dd);
    void* commContext = static_cast<void*>(&dd);
    MOCKER_CPP(&HcclCommunicator::AllocCommResource)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    HcclResult ret = HcclAllocComResourceByTilingV2(comm, stream, mc2Tiling, &commContext);
    EXPECT_EQ(ret, HCCL_SUCCESS);

    EnvConfig::GetInstance().logCfg.entryLogEnable.value = false;
}

TEST_F(OpbaseTestV2, Ut_HcclCommSuspendV2_When_InputComm_Expect_ReturnHCCL_E_NOT_SUPPORT)
{
    HcclComm comm;
    HcclResult ret = HcclCommSuspendV2(comm);
    EXPECT_EQ(ret, HCCL_E_NOT_SUPPORT);
}

TEST_F(OpbaseTestV2, HcclCommResumeV2)
{
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    HcclComm comm = static_cast<HcclComm>(hcclComm.get());
    MOCKER(HrtGetDevice).stubs().with(outBound(0)).will(returnValue(HcclResult::HCCL_SUCCESS));
    HcclResult ret = HcclCommResumeV2(comm);
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

TEST_F(OpbaseTestV2, HcclCommOperationImplV2)
{
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    HcclComm comm = static_cast<HcclComm>(hcclComm.get());
    MOCKER(HrtGetDevice).stubs().with(outBound(0)).will(returnValue(HcclResult::HCCL_SUCCESS));
    HcclResult ret = HcclCommResumeV2(comm);
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

TEST_F(OpbaseTestV2, HcclScatterV2)
{
    // Arrange
    void* sendBuf = (void*)0x1000000;
    void* recvBuf = nullptr;
    uint64_t recvCount = 10;
    HcclDataType dataType = HCCL_DATA_TYPE_INT8;
    uint32_t root = 0;
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    hcclComm->pimpl->rankSize = 4;
    HcclComm comm = static_cast<HcclComm>(hcclComm.get());
    aclrtStream stream = &recvCount;

    MOCKER_CPP(&HcclCommunicator::LoadOpbasedCollOp)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    HcclResult result = HcclScatterV2(sendBuf, recvBuf, recvCount, dataType, root, comm, stream);
    EXPECT_EQ(result, HCCL_SUCCESS);
}

TEST_F(OpbaseTestV2, HcclScatterV2_1)
{
    EnvConfig::GetInstance().logCfg.entryLogEnable = CfgField<bool>({"HCCL_ENTRY_LOG_ENABLE", true, CastBin2Bool});
    EnvConfig::GetInstance().logCfg.entryLogEnable.isParsed = true;
    MOCKER(HrtGetDevice).stubs().with(outBound(0)).will(returnValue(HcclResult::HCCL_SUCCESS));

    // Arrange
    void* sendBuf = (void*)0x1000000;
    void* recvBuf = nullptr;
    uint64_t recvCount = 10;
    HcclDataType dataType = HCCL_DATA_TYPE_INT8;
    uint32_t root = 0;
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    hcclComm->pimpl->rankSize = 4;
    HcclComm comm = static_cast<HcclComm>(hcclComm.get());
    aclrtStream stream = &recvCount;

    MOCKER_CPP(&HcclCommunicator::LoadOpbasedCollOp)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    HcclResult result = HcclScatterV2(sendBuf, recvBuf, recvCount, dataType, root, comm, stream);
    EXPECT_EQ(result, HCCL_SUCCESS);

    EnvConfig::GetInstance().logCfg.entryLogEnable.value = false;
}

TEST_F(OpbaseTestV2, HcclAllGatherV2)
{
    // Arrange
    void* sendBuf = nullptr;
    void* recvBuf = nullptr;
    uint64_t recvCount = 10;
    HcclDataType dataType = HCCL_DATA_TYPE_INT8;
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    HcclComm comm = static_cast<HcclComm>(hcclComm.get());
    int a = 10;
    aclrtStream stream = static_cast<aclrtStream>(&a);

    MOCKER_CPP(&HcclCommunicator::LoadOpbasedCollOp)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    HcclResult result = HcclAllGatherV2(sendBuf, recvBuf, recvCount, dataType, comm, stream);
    EXPECT_EQ(result, HCCL_SUCCESS);
}

TEST_F(OpbaseTestV2, HcclAllGatherV2_With_Log)
{
    EnvConfig::GetInstance().logCfg.entryLogEnable = CfgField<bool>({"HCCL_ENTRY_LOG_ENABLE", true, CastBin2Bool});
    EnvConfig::GetInstance().logCfg.entryLogEnable.isParsed = true;
    MOCKER(HrtGetDevice).stubs().with(outBound(0)).will(returnValue(HcclResult::HCCL_SUCCESS));

    // Arrange
    void* sendBuf = nullptr;
    void* recvBuf = nullptr;
    uint64_t recvCount = 10;
    HcclDataType dataType = HCCL_DATA_TYPE_INT8;
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    HcclComm comm = static_cast<HcclComm>(hcclComm.get());
    int a = 10;
    aclrtStream stream = static_cast<aclrtStream>(&a);

    MOCKER_CPP(&HcclCommunicator::LoadOpbasedCollOp)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    HcclResult result = HcclAllGatherV2(sendBuf, recvBuf, recvCount, dataType, comm, stream);
    EXPECT_EQ(result, HCCL_SUCCESS);

    EnvConfig::GetInstance().logCfg.entryLogEnable.value = false;
}

TEST_F(OpbaseTestV2, HcclSendV2)
{
    // Arrange
    void* sendBuf = nullptr;
    void* recvBuf = nullptr;
    uint64_t recvCount = 10;
    uint32_t destRank = 1;
    HcclDataType dataType = HCCL_DATA_TYPE_INT8;
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    hcclComm->pimpl->rankSize = 2;
    HcclComm comm = static_cast<HcclComm>(hcclComm.get());
    aclrtStream stream = (void*)0x1000000;
    uint64_t count = 10;

    MOCKER_CPP(&HcclCommunicator::LoadOpbasedCollOp)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    HcclResult result = HcclSendV2(sendBuf, count, dataType, destRank, comm, stream);
    EXPECT_EQ(result, HCCL_SUCCESS);
}

TEST_F(OpbaseTestV2, HcclSendV2_With_Log)
{
    EnvConfig::GetInstance().logCfg.entryLogEnable = CfgField<bool>({"HCCL_ENTRY_LOG_ENABLE", true, CastBin2Bool});
    EnvConfig::GetInstance().logCfg.entryLogEnable.isParsed = true;
    MOCKER(HrtGetDevice).stubs().with(outBound(0)).will(returnValue(HcclResult::HCCL_SUCCESS));

    // Arrange
    void* sendBuf = nullptr;
    void* recvBuf = nullptr;
    uint64_t recvCount = 10;
    uint32_t destRank = 1;
    HcclDataType dataType = HCCL_DATA_TYPE_INT8;
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    hcclComm->pimpl->rankSize = 2;
    HcclComm comm = static_cast<HcclComm>(hcclComm.get());
    aclrtStream stream = (void*)0x1000000;
    uint64_t count = 10;

    MOCKER_CPP(&HcclCommunicator::LoadOpbasedCollOp)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    HcclResult result = HcclSendV2(sendBuf, count, dataType, destRank, comm, stream);
    EXPECT_EQ(result, HCCL_SUCCESS);

    EnvConfig::GetInstance().logCfg.entryLogEnable.value = false;
}

TEST_F(OpbaseTestV2, HcclRecvV2)
{
    // Arrange
    void* sendBuf = nullptr;
    void* recvBuf = nullptr;
    uint64_t recvCount = 10;
    uint32_t srcRank = 1;
    HcclDataType dataType = HCCL_DATA_TYPE_INT8;
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    hcclComm->pimpl->rankSize = 2;
    HcclComm comm = static_cast<HcclComm>(hcclComm.get());
    aclrtStream stream = (void*)0x1000000;
    uint64_t count = 10;

    MOCKER_CPP(&HcclCommunicator::LoadOpbasedCollOp)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    HcclResult result = HcclRecvV2(recvBuf, count, dataType, srcRank, comm, stream);
    EXPECT_EQ(result, HCCL_SUCCESS);
}

TEST_F(OpbaseTestV2, HcclRecvV2_With_Log)
{
    EnvConfig::GetInstance().logCfg.entryLogEnable = CfgField<bool>({"HCCL_ENTRY_LOG_ENABLE", true, CastBin2Bool});
    EnvConfig::GetInstance().logCfg.entryLogEnable.isParsed = true;
    MOCKER(HrtGetDevice).stubs().with(outBound(0)).will(returnValue(HcclResult::HCCL_SUCCESS));

    // Arrange
    void* sendBuf = nullptr;
    void* recvBuf = nullptr;
    uint64_t recvCount = 10;
    uint32_t srcRank = 1;
    HcclDataType dataType = HCCL_DATA_TYPE_INT8;
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    hcclComm->pimpl->rankSize = 2;
    HcclComm comm = static_cast<HcclComm>(hcclComm.get());
    aclrtStream stream = (void*)0x1000000;
    uint64_t count = 10;

    MOCKER_CPP(&HcclCommunicator::LoadOpbasedCollOp)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    HcclResult result = HcclRecvV2(recvBuf, count, dataType, srcRank, comm, stream);
    EXPECT_EQ(result, HCCL_SUCCESS);

    EnvConfig::GetInstance().logCfg.entryLogEnable.value = false;
}

TEST_F(OpbaseTestV2, HcclReduceScatterV2)
{
    void* sendBuf = nullptr;
    void* recvBuf = nullptr;
    uint64_t recvCount = 10;
    HcclDataType dataType = HCCL_DATA_TYPE_INT8;
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    HcclComm comm = static_cast<HcclComm>(hcclComm.get());
    int a = 10;
    aclrtStream stream = static_cast<aclrtStream>(&a);
    Hccl::DevType devType = Hccl::DevType::DEV_TYPE_950;
    HcclReduceOp op = HCCL_REDUCE_SUM;

    MOCKER_CPP(&HcclCommunicator::LoadOpbasedCollOp)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    HcclResult ret = HcclReduceScatterV2(sendBuf, recvBuf, recvCount, dataType, op, comm, stream);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    op = HCCL_REDUCE_MAX;
    ret = HcclReduceScatterV2(sendBuf, recvBuf, recvCount, dataType, op, comm, stream);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    op = HCCL_REDUCE_MIN;
    ret = HcclReduceScatterV2(sendBuf, recvBuf, recvCount, dataType, op, comm, stream);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    op = HCCL_REDUCE_PROD;
    ret = HcclReduceScatterV2(sendBuf, recvBuf, recvCount, dataType, op, comm, stream);
    EXPECT_EQ(ret, HCCL_E_NOT_SUPPORT);
}

TEST_F(OpbaseTestV2, HcclReduceScatterV2_With_Log)
{
    EnvConfig::GetInstance().logCfg.entryLogEnable = CfgField<bool>({"HCCL_ENTRY_LOG_ENABLE", true, CastBin2Bool});
    EnvConfig::GetInstance().logCfg.entryLogEnable.isParsed = true;
    MOCKER(HrtGetDevice).stubs().with(outBound(0)).will(returnValue(HcclResult::HCCL_SUCCESS));

    void* sendBuf = nullptr;
    void* recvBuf = nullptr;
    uint64_t recvCount = 10;
    HcclDataType dataType = HCCL_DATA_TYPE_INT8;
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    HcclComm comm = static_cast<HcclComm>(hcclComm.get());
    int a = 10;
    aclrtStream stream = static_cast<aclrtStream>(&a);
    Hccl::DevType devType = Hccl::DevType::DEV_TYPE_950;
    HcclReduceOp op = HCCL_REDUCE_SUM;

    MOCKER_CPP(&HcclCommunicator::LoadOpbasedCollOp)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    HcclResult ret = HcclReduceScatterV2(sendBuf, recvBuf, recvCount, dataType, op, comm, stream);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    op = HCCL_REDUCE_MAX;
    ret = HcclReduceScatterV2(sendBuf, recvBuf, recvCount, dataType, op, comm, stream);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    op = HCCL_REDUCE_MIN;
    ret = HcclReduceScatterV2(sendBuf, recvBuf, recvCount, dataType, op, comm, stream);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    op = HCCL_REDUCE_PROD;
    ret = HcclReduceScatterV2(sendBuf, recvBuf, recvCount, dataType, op, comm, stream);
    EXPECT_EQ(ret, HCCL_E_NOT_SUPPORT);

    EnvConfig::GetInstance().logCfg.entryLogEnable.value = false;
}

TEST_F(OpbaseTestV2, HcclGetRawCommHandle)
{
    string commName = "hccl_world_group";
    HcclGroupParamsV2 hcclGroupParamsV2;
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm_1 = std::make_shared<Hccl::HcclCommunicator>(commParams);
    hcclGroupParamsV2.pComm = hcclComm_1;
    std::map<std::string, HcclGroupParamsV2> hcclGroupMap = {{"hccl_world_group", hcclGroupParamsV2}};
    CommManager::GetInstance(0).GetCommInfoV2().hcclGroupMap = hcclGroupMap;

    CommManager::GetInstance(0).GetCommInfoV2().commParams = commParams;
    CommManager::GetInstance(0).GetCommInfoV2().isUsed = true;
    CommManager::GetInstance(0).GetCommInfoV2().pComm = hcclComm_1;
    MOCKER(HrtGetDevice).stubs().with(outBound(0)).will(returnValue(HcclResult::HCCL_SUCCESS));

    HcclComm commHandle;

    HcclResult ret = HcclGetRawCommHandle(commName.c_str(), &commHandle);
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

TEST_F(OpbaseTestV2, HcclGetCcuTaskInfoLegacy_OK)
{
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm_1 = std::make_shared<Hccl::HcclCommunicator>(commParams);

    HcclComm comm = static_cast<HcclComm>(hcclComm_1.get());

    int a = 5;
    void* ccuTaskGroup = static_cast<void*>(&a);
    void* fusionArgs = static_cast<void*>(&a);
    MOCKER_CPP(&HcclCommunicator::GetCcuTaskInfo)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    HcclResult ret = HcclGetCcuTaskInfoLegacy(comm, fusionArgs, ccuTaskGroup);
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

TEST_F(OpbaseTestV2, HcclGetCcuTaskInfoLegacy_ERR)
{
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm_1 = std::make_shared<Hccl::HcclCommunicator>(commParams);

    HcclComm comm = static_cast<HcclComm>(hcclComm_1.get());
    int a = 5;
    void* ccuTaskGroup = static_cast<void*>(&a);
    void* fusionArgs = static_cast<void*>(&a);
    MOCKER_CPP(&HcclCommunicator::GetCcuTaskInfo)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_E_INTERNAL));
    HcclResult ret = HcclGetCcuTaskInfoLegacy(comm, fusionArgs, ccuTaskGroup);
    EXPECT_EQ(ret, HCCL_E_INTERNAL);
}

TEST_F(OpbaseTestV2, HcclSnapshotSave_err)
{
    HcclGroupParamsV2 hcclGroupParamsV2;
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm_1 = std::make_shared<Hccl::HcclCommunicator>(commParams);
    hcclGroupParamsV2.pComm = hcclComm_1;
    std::map<std::string, HcclGroupParamsV2> hcclGroupMap = {{"hccl_world_group", hcclGroupParamsV2}};
    CommManager::GetInstance(0).GetCommInfoV2().hcclGroupMap = hcclGroupMap;

    CommManager::GetInstance(0).GetCommInfoV2().commParams = commParams;
    CommManager::GetInstance(0).GetCommInfoV2().isUsed = true;
    CommManager::GetInstance(0).GetCommInfoV2().pComm = hcclComm_1;
    CommManager::GetInstance(0).GetCommInfoV2().step = 0;
    MOCKER(HrtGetDevice).stubs().with(outBound(0)).will(returnValue(HcclResult::HCCL_SUCCESS));

    uint32_t step = 0;
    char* snapshot = new char[200];
    void* snapshotBuf = static_cast<void*>(snapshot);
    uint32_t size = 0;
    HcclResult ret = HcclSnapshotSave(snapshotBuf, size, step);
    EXPECT_EQ(ret, HCCL_E_PARA);

    delete[] snapshot;
}

TEST_F(OpbaseTestV2, HcclSnapshotSave_err2)
{
    HcclGroupParamsV2 hcclGroupParamsV2;
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm_1 = std::make_shared<Hccl::HcclCommunicator>(commParams);
    hcclGroupParamsV2.pComm = hcclComm_1;
    std::map<std::string, HcclGroupParamsV2> hcclGroupMap = {{"hccl_world_group", hcclGroupParamsV2}};
    CommManager::GetInstance(0).GetCommInfoV2().hcclGroupMap = hcclGroupMap;

    CommManager::GetInstance(0).GetCommInfoV2().commParams = commParams;
    CommManager::GetInstance(0).GetCommInfoV2().isUsed = true;
    CommManager::GetInstance(0).GetCommInfoV2().pComm = hcclComm_1;
    CommManager::GetInstance(0).GetCommInfoV2().step = 1;
    MOCKER(HrtGetDevice).stubs().with(outBound(0)).will(returnValue(HcclResult::HCCL_SUCCESS));

    uint32_t step = 1;
    char* snapshot = new char[200];
    void* snapshotBuf = static_cast<void*>(snapshot);
    Hccl::BinaryStream& savedSnapshotBuf = Hccl::SnapShotParser::GetInstance().GetSnapShotBuf();
    uint32_t dataLen = savedSnapshotBuf.GetSize();
    uint32_t size = dataLen + sizeof(dataLen) + sizeof(dataLen);
    ;

    HcclResult ret = HcclSnapshotSave(snapshotBuf, size, step);
    EXPECT_EQ(ret, HCCL_E_INTERNAL);

    delete[] snapshot;
}

TEST_F(OpbaseTestV2, HcclSnapshotRecoverAllComms_OK)
{
    HcclGroupParamsV2 hcclGroupParamsV2;
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm_1 = std::make_shared<Hccl::HcclCommunicator>(commParams);
    hcclGroupParamsV2.pComm = hcclComm_1;
    std::map<std::string, HcclGroupParamsV2> hcclGroupMap = {{"hccl_world_group", hcclGroupParamsV2}};
    CommManager::GetInstance(0).GetCommInfoV2().hcclGroupMap = hcclGroupMap;

    CommManager::GetInstance(0).GetCommInfoV2().commParams = commParams;
    CommManager::GetInstance(0).GetCommInfoV2().isUsed = true;
    CommManager::GetInstance(0).GetCommInfoV2().pComm = hcclComm_1;
    CommManager::GetInstance(0).GetCommInfoV2().step = 0;
    MOCKER(HrtGetDevice).stubs().with(outBound(0)).will(returnValue(HcclResult::HCCL_SUCCESS));

    std::shared_ptr<Hccl::SnapShotBuf> snapshotBuf = std::make_shared<Hccl::SnapShotBuf>();
    snapshotBuf->groupNum = 0;
    void* snapshot = static_cast<void*>(snapshotBuf.get());
    string clusterInfo = "test";
    string changedInfo = "test";
    uint32_t snapshotBufSize = 10;

    string worldgroup = "hccl_world_group";
    SnapShotBuf localBuff;
    strncpy(localBuff.snapshot.groupName, worldgroup.c_str(), worldgroup.size() + 1);
    localBuff.groupNum = 1;
    SubSnapshot sub;
    localBuff.subSnapshot.push_back(sub);
    MOCKER_CPP(&HcclCommunicator::IsCommReady).stubs().with().will(returnValue(true));
    MOCKER_CPP(&SnapShotParser::ParseSnapshotToLocalBuff)
        .stubs()
        .with(mockcpp::any(), mockcpp::any(), outBound(localBuff))
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HcclCommunicator::RecoverSubComm)
        .stubs()
        .with(mockcpp::any(), mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HcclCommunicator::RecoverComm)
        .stubs()
        .with(mockcpp::any(), mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    HcclResult ret = HcclSnapshotRecoverAllComms(clusterInfo.c_str(), changedInfo.c_str(), snapshot, snapshotBufSize);
    std::unique_lock<std::mutex> groupParaLock(CommManager::GetInstance(0).GetCommInfoV2().groupParamsLock);
    CommManager::GetInstance(0).GetCommInfoV2().hcclGroupMap.clear();
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

TEST_F(OpbaseTestV2, SnapshotGenerate)
{
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> pComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    pComm.get()->pimpl.get()->id = "hccl_world_group";
    pComm.get()->pimpl.get()->isWorldGroup = true;
    std::map<std::string, std::shared_ptr<Hccl::HcclCommunicator>> hcclGroupMap;
    hcclGroupMap["group0"] = pComm;
    uint32_t step = 0;
    uint32_t size = 0;
    HcclResult ret = SnapshotGenerate(pComm, hcclGroupMap, step, &size);
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

TEST_F(OpbaseTestV2, HcclSnapshotGetBufSize_OK)
{
    Hccl::DevType devType = Hccl::DevType::DEV_TYPE_950;

    HcclGroupParamsV2 hcclGroupParamsV2;
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm_1 = std::make_shared<Hccl::HcclCommunicator>(commParams);
    hcclGroupParamsV2.pComm = hcclComm_1;
    std::map<std::string, HcclGroupParamsV2> hcclGroupMap = {{"hccl_world_group", hcclGroupParamsV2}};
    CommManager::GetInstance(0).GetCommInfoV2().hcclGroupMap = hcclGroupMap;

    CommManager::GetInstance(0).GetCommInfoV2().commParams = commParams;
    CommManager::GetInstance(0).GetCommInfoV2().isUsed = true;
    CommManager::GetInstance(0).GetCommInfoV2().pComm = hcclComm_1;
    CommManager::GetInstance(0).GetCommInfoV2().step = 0;
    MOCKER(HrtGetDevice).stubs().with(outBound(0)).will(returnValue(HcclResult::HCCL_SUCCESS));
    MOCKER(HrtGetDeviceType).stubs().with(outBound(devType)).will(returnValue(HcclResult::HCCL_SUCCESS));
    // 生产点位真值源已切换为全局 hrtGetDeviceType，需同步补桩
    MOCKER(hrtGetDeviceType).stubs().with(outBound(::DevType::DEV_TYPE_950)).will(returnValue(HCCL_SUCCESS));

    uint32_t step = 0;
    uint32_t size = 0;
    hcclComm_1.get()->pimpl.get()->id = "hccl_world_group";
    hcclComm_1.get()->pimpl.get()->isWorldGroup = true;
    HcclResult ret = HcclSnapshotGetBufSize(step, &size);
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

TEST_F(OpbaseTestV2, HcclSnapshotGetBufSize_HCCL_SUCCESS)
{
    Hccl::DevType devType = Hccl::DevType::DEV_TYPE_950;

    HcclGroupParamsV2 hcclGroupParamsV2;
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm_1 = std::make_shared<Hccl::HcclCommunicator>(commParams);
    hcclGroupParamsV2.pComm = hcclComm_1;
    std::map<std::string, HcclGroupParamsV2> hcclGroupMap = {{"hccl_world_group", hcclGroupParamsV2}};
    CommManager::GetInstance(0).GetCommInfoV2().hcclGroupMap = hcclGroupMap;
    CommManager::GetInstance(0).GetCommInfoV2().commParams = commParams;
    CommManager::GetInstance(0).GetCommInfoV2().isUsed = true;
    CommManager::GetInstance(0).GetCommInfoV2().pComm = hcclComm_1;
    CommManager::GetInstance(0).GetCommInfoV2().step = 0;

    uint32_t step = 0;
    uint32_t size = 0;
    hcclComm_1.get()->pimpl.get()->id = "hccl_world_group";
    hcclComm_1.get()->pimpl.get()->isWorldGroup = true;
    MOCKER(HrtGetDeviceType).stubs().with(outBound(devType)).will(returnValue(HcclResult::HCCL_SUCCESS));
    // 生产点位真值源已切换为全局 hrtGetDeviceType，需同步补桩
    MOCKER(hrtGetDeviceType).stubs().with(outBound(::DevType::DEV_TYPE_950)).will(returnValue(HCCL_SUCCESS));
    HcclResult ret = HcclSnapshotGetBufSize(step, &size);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    CommManager::GetInstance(0).GetCommInfoV2().hcclGroupMap.clear();
    CommManager::GetInstance(0).GetCommInfoV2().pComm = nullptr;
    hcclComm_1 = nullptr;
}

TEST_F(OpbaseTestV2, HcclGetTopoDescV2)
{
    HcclResult ret = HcclGetTopoDescV2();
    EXPECT_EQ(ret, HCCL_E_NOT_SUPPORT);
}

TEST_F(OpbaseTestV2, HcclCreateSubCommConfigV2)
{
    auto context = ConstructSubCommConfigV2TestContext(42, "hccl_world_group_1");
    context.communicator->config.hcclDeterministic = 1U;
    context.config.hcclDeterministic = 2U;
    HcclGroupParamsV2 groupParamsV2Tem;

    PrepareSubCommConfigV2WorldManagerState();
    MockSubCommConfigV2Dependencies(groupParamsV2Tem);
    context.communicator.get()->pimpl.get()->id = "hccl_world_group";
    context.communicator.get()->pimpl.get()->isWorldGroup = true;
    HcclResult ret = HcclCreateSubCommConfigV2(
        &context.comm, context.rankNum, &context.rankIds, context.subCommId, context.subCommRankId, &context.config,
        &context.subComm);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(context.communicator->config.hcclDeterministic, 1U);
    ASSERT_NE(context.subComm, nullptr);
    EXPECT_EQ(static_cast<HcclCommunicator*>(context.subComm)->config.hcclDeterministic, 2U);
}

TEST_F(OpbaseTestV2, HcclCreateSubCommConfigV2_DefaultDoesNotInheritParentDeterministic)
{
    auto context = ConstructSubCommConfigV2TestContext(43, "hccl_world_group_default_deterministic");
    context.communicator->config.hcclDeterministic = 2U;
    context.config.hcclDeterministic = HCCL_COMM_DETERMINISTIC_CONFIG_NOT_SET;
    SetDeterministicState(0U, false);
    HcclGroupParamsV2 groupParamsV2Tem;

    PrepareSubCommConfigV2WorldManagerState();
    MockSubCommConfigV2Dependencies(groupParamsV2Tem);
    context.communicator->pimpl->id = "hccl_world_group";
    context.communicator->pimpl->isWorldGroup = true;
    HcclResult ret = HcclCreateSubCommConfigV2(
        &context.comm, context.rankNum, &context.rankIds, context.subCommId, context.subCommRankId, &context.config,
        &context.subComm);

    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(context.communicator->config.hcclDeterministic, 2U);
    ASSERT_NE(context.subComm, nullptr);
    EXPECT_EQ(static_cast<HcclCommunicator*>(context.subComm)->config.hcclDeterministic, 0U);
}

TEST_F(OpbaseTestV2, HcclCreateSubCommConfigV2_DeterministicOtherThanZeroOneTwoReturnsParameterError)
{
    auto context = ConstructSubCommConfigV2TestContext(44, "hccl_world_group_invalid_deterministic");
    context.config.hcclDeterministic = 3U;
    HcclGroupParamsV2 groupParamsV2Tem;

    PrepareSubCommConfigV2WorldManagerState();
    MockSubCommConfigV2Dependencies(groupParamsV2Tem);
    context.communicator.get()->pimpl.get()->id = "hccl_world_group";
    context.communicator.get()->pimpl.get()->isWorldGroup = true;
    HcclResult ret = HcclCreateSubCommConfigV2(
        &context.comm, context.rankNum, &context.rankIds, context.subCommId, context.subCommRankId, &context.config,
        &context.subComm);

    EXPECT_EQ(ret, HCCL_E_PARA);
    EXPECT_EQ(context.subComm, nullptr);
}

TEST_F(OpbaseTestV2, HcclCreateSubCommConfigV2_IDEL)
{
    auto context = ConstructSubCommConfigV2TestContext(42, "hccl_world_group_1");
    HcclGroupParamsV2 groupParamsV2Tem;

    PrepareSubCommConfigV2WorldManagerState(true);
    MockSubCommConfigV2Dependencies(groupParamsV2Tem);
    context.communicator.get()->pimpl.get()->id = "hccl_world_group";
    context.communicator.get()->pimpl.get()->isWorldGroup = true;
    MOCKER_CPP(&CommunicatorImpl::SetCommExecuteConfig).stubs().will(ignoreReturnValue());
    MOCKER_CPP(&CommunicatorImpl::RegisterAcceStateCallBack).stubs().will(ignoreReturnValue());
    Hccl::DevType devType = Hccl::DevType::DEV_TYPE_950;
    MOCKER(HrtGetDeviceType).stubs().with(outBound(devType)).will(returnValue(HcclResult::HCCL_SUCCESS));
    HcclResult ret = HcclCreateSubCommConfigV2(
        &context.comm, context.rankNum, &context.rankIds, context.subCommId, context.subCommRankId, &context.config,
        &context.subComm);
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

TEST_F(OpbaseTestV2, HcclCreateSubCommConfigV2_Invalided_Config)
{
    auto context = ConstructSubCommConfigV2TestContext(43, "hccl_world_group_1", HCCL_COMM_BUFFSIZE_CONFIG_NOT_SET);
    HcclGroupParamsV2 groupParamsV2Tem;

    PrepareSubCommConfigV2WorldManagerState(true);
    MockSubCommConfigV2Dependencies(groupParamsV2Tem);
    context.communicator.get()->pimpl.get()->id = "hccl_world_group";
    context.communicator.get()->pimpl.get()->isWorldGroup = true;
    MOCKER_CPP(&CommunicatorImpl::SetCommExecuteConfig).stubs().will(ignoreReturnValue());
    HcclResult ret = HcclCreateSubCommConfigV2(
        &context.comm, context.rankNum, &context.rankIds, context.subCommId, context.subCommRankId, &context.config,
        &context.subComm);
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

TEST_F(OpbaseTestV2, HcclCreateSubCommConfigV2_WhenParentIsChild_ExpectSuccess)
{
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> parentComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    parentComm->pimpl.get()->id = "child_comm";
    parentComm->pimpl.get()->isWorldGroup = false;
    parentComm->pimpl.get()->commDepth = 1;
    parentComm->pimpl.get()->myRank = 0;
    HcclComm comm = static_cast<HcclComm>(parentComm.get());

    HcclComm subComm = nullptr;
    uint32_t rankNum = 1;
    uint32_t rankIds = 0;
    uint64_t subCommId = 42;
    uint32_t subCommRankId = 0;
    HcclCommConfig config;
    PrepareCommConfig(config, 200, "grandchild_comm", 1, 0);

    HcclGroupParamsV2 hcclGroupParamsV2;
    std::shared_ptr<Hccl::HcclCommunicator> dummyComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    hcclGroupParamsV2.pComm = dummyComm;
    CommManager::GetInstance(0).GetCommInfoV2().hcclGroupMap.clear();
    CommManager::GetInstance(0).GetCommInfoV2().pComm = dummyComm;
    CommManager::GetInstance(0).GetCommInfoV2().commParams = commParams;
    CommManager::GetInstance(0).GetCommInfoV2().isUsed = true;

    HcclGroupParamsV2 groupParamsV2Tem;
    MockSubCommConfigV2Dependencies(groupParamsV2Tem);

    HcclResult ret = HcclCreateSubCommConfigV2(&comm, rankNum, &rankIds, subCommId, subCommRankId, &config, &subComm);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    ASSERT_NE(subComm, nullptr);
    HcclCommunicator* grandChildComm = static_cast<HcclCommunicator*>(subComm);
    EXPECT_EQ(grandChildComm->commParams.commDepth, 2);

    CommManager::GetInstance(0).GetCommInfoV2().hcclGroupMap.clear();
    CommManager::GetInstance(0).GetCommInfoV2().pComm = nullptr;
}

TEST_F(OpbaseTestV2, HcclCreateSubCommConfigV2_WhenParentIsGrandChild_ExpectNotSupport)
{
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> parentComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    parentComm->pimpl.get()->id = "grandchild_comm";
    parentComm->pimpl.get()->isWorldGroup = false;
    parentComm->pimpl.get()->commDepth = 2;
    HcclComm comm = static_cast<HcclComm>(parentComm.get());

    HcclComm subComm = nullptr;
    uint32_t rankNum = 1;
    uint32_t rankIds = 0;
    uint64_t subCommId = 42;
    uint32_t subCommRankId = 0;
    HcclCommConfig config;
    PrepareCommConfig(config, 200, "deeper_comm", 1, 0);

    HcclGroupParamsV2 hcclGroupParamsV2;
    std::shared_ptr<Hccl::HcclCommunicator> dummyComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    hcclGroupParamsV2.pComm = dummyComm;
    CommManager::GetInstance(0).GetCommInfoV2().hcclGroupMap.clear();
    CommManager::GetInstance(0).GetCommInfoV2().pComm = dummyComm;
    CommManager::GetInstance(0).GetCommInfoV2().commParams = commParams;
    CommManager::GetInstance(0).GetCommInfoV2().isUsed = true;

    HcclResult ret = HcclCreateSubCommConfigV2(&comm, rankNum, &rankIds, subCommId, subCommRankId, &config, &subComm);
    EXPECT_EQ(ret, HCCL_E_NOT_SUPPORT);
    EXPECT_EQ(subComm, nullptr);

    CommManager::GetInstance(0).GetCommInfoV2().hcclGroupMap.clear();
    CommManager::GetInstance(0).GetCommInfoV2().pComm = nullptr;
}

TEST_F(OpbaseTestV2, HcclCommInitClusterInfoMemConfigV2_err)
{
    Hccl::CommParams commParams;
    Hccl::HcclCommunicator communicator(commParams);
    HcclComm hcom = static_cast<HcclComm>(&communicator);

    HcclGroupParamsV2 hcclGroupParamsV2;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    hcclGroupParamsV2.pComm = hcclComm;
    std::map<std::string, HcclGroupParamsV2> hcclGroupMap = {{"hccl_world_group", hcclGroupParamsV2}};
    CommManager::GetInstance(0).GetCommInfoV2().hcclGroupMap = hcclGroupMap;

    CommManager::GetInstance(0).GetCommInfoV2().commParams = commParams;
    CommManager::GetInstance(0).GetCommInfoV2().isUsed = true;
    CommManager::GetInstance(0).GetCommInfoV2().pComm = hcclComm;
    // 打桩GetCommInfoV2。
    CommManager::GetInstance(0).GetCommInfoV2().commParams.commId = "hccl_world_group";

    MOCKER(HrtGetDevice).stubs().with(outBound(0)).will(returnValue(HcclResult::HCCL_SUCCESS));
    std::string rankTableString = "test";
    uint32_t rank = 0;
    HcclCommConfig config;
    string worldgroup = "hccl_world_group_1";
    PrepareCommConfig(config, 200, worldgroup, 1, 0);

    Hccl::CommParams commParams1;
    std::unique_ptr<Hccl::HcclCommunicator> communicator_1 = std::make_unique<Hccl::HcclCommunicator>(commParams1);
    HcclComm comm = static_cast<HcclComm>(communicator_1.get());
    MOCKER_CPP(&CommunicatorImpl::SetCommExecuteConfig).stubs().will(ignoreReturnValue());
    HcclResult ret = HcclCommInitClusterInfoMemConfigV2(rankTableString.c_str(), rank, &config, &comm);
    EXPECT_NE(ret, HCCL_SUCCESS);
}

TEST_F(OpbaseTestV2, HcclCommInitClusterInfoMemConfigV2_err_2)
{
    Hccl::CommParams commParams;
    Hccl::HcclCommunicator communicator(commParams);
    HcclComm hcom = static_cast<HcclComm>(&communicator);

    HcclGroupParamsV2 hcclGroupParamsV2;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    hcclGroupParamsV2.pComm = hcclComm;
    std::map<std::string, HcclGroupParamsV2> hcclGroupMap = {{"hccl_world_group", hcclGroupParamsV2}};
    CommManager::GetInstance(0).GetCommInfoV2().hcclGroupMap = hcclGroupMap;

    CommManager::GetInstance(0).GetCommInfoV2().commParams = commParams;
    CommManager::GetInstance(0).GetCommInfoV2().isUsed = true;
    CommManager::GetInstance(0).GetCommInfoV2().pComm = hcclComm;
    // 打桩GetCommInfoV2。
    CommManager::GetInstance(0).GetCommInfoV2().commParams.commId = "hccl_world_group";

    MOCKER(HrtGetDevice).stubs().with(outBound(0)).will(returnValue(HcclResult::HCCL_SUCCESS));

    MOCKER_CPP(&HcclCommunicator::Init, HcclResult(HcclCommunicator::*)(const std::string&))
        .stubs()
        .with(mockcpp::any())
        .will(returnValue(HCCL_E_INTERNAL));
    std::string rankTableString = rankTable_ut_stub_4p;
    uint32_t rank = 0;
    HcclCommConfig config;
    string worldgroup = "hccl_world_group_1";
    PrepareCommConfig(config, 200, worldgroup, 1, 0);

    Hccl::CommParams commParams1;
    std::unique_ptr<Hccl::HcclCommunicator> communicator_1 = std::make_unique<Hccl::HcclCommunicator>(commParams1);
    HcclComm comm = static_cast<HcclComm>(communicator_1.get());
    MOCKER_CPP(&CommunicatorImpl::SetCommExecuteConfig).stubs().will(ignoreReturnValue());
    HcclResult ret = HcclCommInitClusterInfoMemConfigV2(rankTableString.c_str(), rank, &config, &comm);
    EXPECT_NE(ret, HCCL_SUCCESS);
}

TEST_F(OpbaseTestV2, HcclCommInitClusterInfoMemConfigV2_err_3)
{
    Hccl::CommParams commParams;
    Hccl::HcclCommunicator communicator(commParams);
    HcclComm hcom = static_cast<HcclComm>(&communicator);

    HcclGroupParamsV2 hcclGroupParamsV2;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    hcclGroupParamsV2.pComm = hcclComm;
    std::map<std::string, HcclGroupParamsV2> hcclGroupMap = {{"hccl_world_group", hcclGroupParamsV2}};
    CommManager::GetInstance(0).GetCommInfoV2().hcclGroupMap = hcclGroupMap;

    CommManager::GetInstance(0).GetCommInfoV2().commParams = commParams;
    CommManager::GetInstance(0).GetCommInfoV2().isUsed = true;
    CommManager::GetInstance(0).GetCommInfoV2().pComm = hcclComm;
    // 打桩GetCommInfoV2。
    CommManager::GetInstance(0).GetCommInfoV2().commParams.commId = "hccl_world_group";

    MOCKER(HrtGetDevice).stubs().with(outBound(0)).will(returnValue(HcclResult::HCCL_SUCCESS));

    MOCKER_CPP(&HcclCommunicator::Init, HcclResult(HcclCommunicator::*)(const std::string&))
        .stubs()
        .with(mockcpp::any())
        .will(returnValue(HCCL_E_INTERNAL));
    std::string rankTableString = rankTable_ut_stub_4p;
    uint32_t rank = 0;
    HcclCommConfig config;
    string worldgroup = "hccl_world_group_1";
    PrepareCommConfig(config, 200, worldgroup, 1, 0);

    Hccl::CommParams commParams1;
    std::unique_ptr<Hccl::HcclCommunicator> communicator_1 = std::make_unique<Hccl::HcclCommunicator>(commParams1);
    HcclComm comm = static_cast<HcclComm>(communicator_1.get());
    MOCKER_CPP(&CommunicatorImpl::SetCommExecuteConfig).stubs().will(ignoreReturnValue());
    HcclResult ret = HcclCommInitClusterInfoMemConfigV2(rankTableString.c_str(), rank, &config, &comm);
    EXPECT_NE(ret, HCCL_SUCCESS);
}

TEST_F(OpbaseTestV2, HcclCommInitClusterInfoMemConfigV2)
{
    Hccl::CommParams commParams;
    Hccl::HcclCommunicator communicator(commParams);
    HcclComm hcom = static_cast<HcclComm>(&communicator);

    HcclGroupParamsV2 hcclGroupParamsV2;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    hcclGroupParamsV2.pComm = hcclComm;
    std::map<std::string, HcclGroupParamsV2> hcclGroupMap = {{"hccl_world_group", hcclGroupParamsV2}};
    CommManager::GetInstance(0).GetCommInfoV2().hcclGroupMap = hcclGroupMap;
    CommManager::GetInstance(0).GetCommInfoV2().commParams = commParams;
    CommManager::GetInstance(0).GetCommInfoV2().isUsed = true;
    CommManager::GetInstance(0).GetCommInfoV2().pComm = hcclComm;
    // 打桩GetCommInfoV2。
    CommManager::GetInstance(0).GetCommInfoV2().commParams.commId = "hccl_world_group";

    MOCKER(HrtGetDevice).stubs().with(outBound(0)).will(returnValue(HcclResult::HCCL_SUCCESS));

    MOCKER_CPP(&HcclCommunicator::Init, HcclResult(HcclCommunicator::*)(const std::string&))
        .stubs()
        .with(mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    std::string rankTableString = rankTable_ut_stub_4p;
    uint32_t rank = 0;
    HcclCommConfig config;
    string worldgroup = "hccl_world_group_1";
    PrepareCommConfig(config, 200, worldgroup, 1, 0);

    Hccl::CommParams commParams1;
    std::unique_ptr<Hccl::HcclCommunicator> communicator_1 = std::make_unique<Hccl::HcclCommunicator>(commParams1);
    HcclComm comm = static_cast<HcclComm>(communicator_1.get());
    MOCKER_CPP(&CommunicatorImpl::SetCommExecuteConfig).stubs().will(ignoreReturnValue());
    HcclResult ret = HcclCommInitClusterInfoMemConfigV2(rankTableString.c_str(), rank, &config, &comm);
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

TEST_F(OpbaseTestV2, HcclCommDestroyV2) // 验证设备号尚未初始化时的回滚路径
{
    Hccl::CommParams commParams;
    auto communicator = std::make_shared<Hccl::HcclCommunicator>(commParams);
    ASSERT_EQ(communicator->GetDeviceLogicId(), UINT32_MAX);
    s32 deviceId = 0;
    MOCKER(aclrtGetDevice).stubs().with(outBoundP(&deviceId, sizeof(deviceId))).will(returnValue(ACL_SUCCESS));
    HcclComm hcom = static_cast<HcclComm>(communicator.get());

    HcclGroupParamsV2 hcclGroupParamsV2;
    hcclGroupParamsV2.pComm = communicator;
    std::map<std::string, HcclGroupParamsV2> hcclGroupMap = {{"hccl_world_group", hcclGroupParamsV2}};
    CommManager::GetInstance(0).GetCommInfoV2().hcclGroupMap = hcclGroupMap;

    CommManager::GetInstance(0).GetCommInfoV2().commParams = commParams;
    CommManager::GetInstance(0).GetCommInfoV2().isUsed = true;
    CommManager::GetInstance(0).GetCommInfoV2().pComm = communicator;
    // 打桩GetCommInfoV2。
    CommManager::GetInstance(0).GetCommInfoV2().commParams.commId = "hccl_world_group";

    communicator.get()->pimpl.get()->id = "hccl_world_group";
    communicator.get()->pimpl.get()->isWorldGroup = true;
    MOCKER_CPP(&HcclCommunicator::IsCommReady).stubs().with().will(returnValue(true));
    HcclResult ret = HcclCommDestroyV2(hcom);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(CommManager::GetInstance(0).GetCommInfoV2().hcclGroupMap.count("hccl_world_group"), 0U);
    EXPECT_EQ(CommManager::GetInstance(0).GetCommInfoV2().pComm, nullptr);
}

TEST_F(OpbaseTestV2, HcclCommDestroyV2_2)
{
    MOCKER(aclrtGetDevice).stubs().will(returnValue(0));
    Hccl::DevType devType = Hccl::DevType::DEV_TYPE_910A;
    MOCKER(HrtGetDeviceType).stubs().with(outBound(devType)).will(returnValue(HcclResult::HCCL_SUCCESS));

    Hccl::CommParams commParams;
    std::unique_ptr<Hccl::HcclCommunicator> communicator = std::make_unique<Hccl::HcclCommunicator>(commParams);
    HcclComm hcom = static_cast<HcclComm>(communicator.get());

    HcclResult ret = HcclCommDestroyV2(hcom);
    EXPECT_EQ(ret, HCCL_E_PARA);
}

TEST_F(OpbaseTestV2, Ut_DestroyV2_WhenOwnerDeviceInvalid_ExpectParameterError)
{
    auto communicator = std::make_shared<Hccl::HcclCommunicator>(Hccl::CommParams{});
    communicator->pimpl->devLogicId = ::MAX_MODULE_DEVICE_NUM;
    EXPECT_EQ(HcclCommDestroyV2(communicator.get()), HCCL_E_PARA);
}

static void VerifyDestroyV2OwnerSlot(bool useBackup)
{
    constexpr s32 ownerDeviceId = 1;
    const std::string group = "ut_destroy_v2_owner_slot";
    auto& currentCtx = CommManager::GetInstance(0).GetCommInfoV2();
    auto& ownerCtx = CommManager::GetInstance(ownerDeviceId).GetCommInfoV2();
    auto& backupCtx = CommManager::GetInstance(::MAX_MODULE_DEVICE_NUM).GetCommInfoV2();
    ASSERT_EQ(currentCtx.hcclGroupMap.count(group), 0U);
    ASSERT_EQ(ownerCtx.hcclGroupMap.count(group), 0U);
    ASSERT_EQ(backupCtx.hcclGroupMap.count(group), 0U);
    const bool currentWasUsed = currentCtx.isUsed;
    const bool ownerWasUsed = ownerCtx.isUsed;
    const bool backupWasUsed = backupCtx.isUsed;
    currentCtx.isUsed = true;
    ownerCtx.isUsed = !useBackup;
    backupCtx.isUsed = true;
    auto& targetCtx = useBackup ? backupCtx : ownerCtx;

    Hccl::CommParams commParams;
    auto target = std::make_shared<Hccl::HcclCommunicator>(commParams);
    target->pimpl->id = group;
    target->pimpl->devLogicId = ownerDeviceId;
    HcclGroupParamsV2 params{};
    params.pComm = target;
    targetCtx.hcclGroupMap.emplace(group, params);
    auto current = std::make_shared<Hccl::HcclCommunicator>(commParams);
    current->pimpl->id = group;
    current->pimpl->devLogicId = 0;
    params.pComm = current;
    currentCtx.hcclGroupMap.emplace(group, params);
    s32 deviceId = 0;
    MOCKER(aclrtGetDevice).stubs().with(outBoundP(&deviceId, sizeof(deviceId))).will(returnValue(ACL_SUCCESS));
    MOCKER(HrtGetDevicePhyIdByUserDevId)
        .stubs()
        .with(eq(ownerDeviceId), outBound(static_cast<DevId>(ownerDeviceId)))
        .will(returnValue(HCCL_SUCCESS));

    EXPECT_EQ(HcclCommDestroyV2(target.get()), HCCL_SUCCESS);
    EXPECT_EQ(targetCtx.hcclGroupMap.count(group), 0U);
    auto currentIter = currentCtx.hcclGroupMap.find(group);
    EXPECT_TRUE(currentIter != currentCtx.hcclGroupMap.end() && currentIter->second.pComm == current);

    currentCtx.hcclGroupMap.erase(group);
    targetCtx.hcclGroupMap.erase(group);
    currentCtx.isUsed = currentWasUsed;
    ownerCtx.isUsed = ownerWasUsed;
    backupCtx.isUsed = backupWasUsed;
}

TEST_F(OpbaseTestV2, Ut_DestroyV2_WhenOwnerUsesBackup_ExpectOnlyOwnerRemoved) { VerifyDestroyV2OwnerSlot(true); }

TEST_F(OpbaseTestV2, Ut_DestroyV2_WhenOwnerUsesDeviceSlot_ExpectOnlyOwnerRemoved) { VerifyDestroyV2OwnerSlot(false); }

TEST_F(OpbaseTestV2, HcclGetCommAsyncErrorV2)
{
    HcclResult ret = HcclGetCommAsyncErrorV2();
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

TEST_F(OpbaseTestV2, HcclCommDestroyV2_3)
{
    Hccl::CommParams commParams;
    std::unique_ptr<Hccl::HcclCommunicator> communicator = std::make_unique<Hccl::HcclCommunicator>(commParams);
    HcclComm hcom = static_cast<HcclComm>(communicator.get());

    HcclGroupParamsV2 hcclGroupParamsV2;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    hcclGroupParamsV2.pComm = hcclComm;
    std::map<std::string, HcclGroupParamsV2> hcclGroupMap = {{"hccl_world_group", hcclGroupParamsV2}};
    CommManager::GetInstance(0).GetCommInfoV2().hcclGroupMap = hcclGroupMap;

    CommManager::GetInstance(0).GetCommInfoV2().commParams = commParams;
    CommManager::GetInstance(0).GetCommInfoV2().isUsed = true;
    CommManager::GetInstance(0).GetCommInfoV2().pComm = hcclComm;
    // 打桩GetCommInfoV2。
    CommManager::GetInstance(0).GetCommInfoV2().commParams.commId = "hccl_world_group";

    communicator.get()->pimpl.get()->id = "hccl_world_group";
    communicator.get()->pimpl.get()->isWorldGroup = true;
    communicator.get()->pimpl.get()->SetCommStatus(CommStatus::COMM_INUSE);
    MOCKER_CPP(&HcclCommunicator::IsCommReady).stubs().with().will(returnValue(true));
    HcclResult ret = HcclCommDestroyV2(hcom);
    EXPECT_EQ(ret, HCCL_E_AGAIN);
}

TEST_F(OpbaseTestV2, Ut_HcclCommInitClusterInfoConfigV2_When_InputInvalue_Expect_Return_HCCL_SUCCESS)
{
    nlohmann::json rank_table = rank_table_950_1server_8rank;
    char file_name_t[] = "./st_hcom_test_rank_table_1server_8rank_950.json";
    std::ofstream outfile(file_name_t, std::ios::out | std::ios::trunc | std::ios::binary);

    if (outfile.is_open()) {
        outfile << std::setw(1) << rank_table << std::endl;
        HCCL_INFO("open %s success", file_name_t);
    } else {
        HCCL_ERROR("open %s failed", file_name_t);
    }

    outfile.close();
    s32 deviceId = 0;
    char* identify = "0";
    s32 rankSize = 1;
    s32 rank = atoi(identify);

    char* clusterInfo = "./st_hcom_test_rank_table_1server_8rank_950.json";

    // 打桩GetCommInfoV2。
    CommManager::GetInstance(0).GetCommInfoV2().status = DeviceStatus::DEVICE_IDLE;
    CommManager::GetInstance(0).GetCommInfoV2().hcclGroupMap.clear();
    CommManager::GetInstance(0).GetCommInfoV2().pComm = nullptr;

    HcclCommConfig config;
    string worldgroup = "hccl_world_group";
    PrepareCommConfig(config, 200, worldgroup, 1, 0);
    HcclComm comm;

    MOCKER_CPP(&HcclCommunicator::Init, HcclResult(HcclCommunicator::*)(const std::string&))
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&CommunicatorImpl::SetCommExecuteConfig).stubs().will(ignoreReturnValue());
    auto ret = HcclCommInitClusterInfoConfigV2(clusterInfo, rank, &config, &comm);
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

TEST_F(OpbaseTestV2, Ut_HcclCommInitClusterInfoConfigV2_When_InputValue_Expect_Return_HCCL_SUCCESS)
{
    nlohmann::json rank_table = rank_table_950_1server_8rank;
    char file_name_t[] = "./st_hcom_test_rank_table_1server_8rank_950.json";
    std::ofstream outfile(file_name_t, std::ios::out | std::ios::trunc | std::ios::binary);

    if (outfile.is_open()) {
        outfile << std::setw(1) << rank_table << std::endl;
        HCCL_INFO("open %s success", file_name_t);
    } else {
        HCCL_ERROR("open %s failed", file_name_t);
    }

    outfile.close();
    s32 deviceId = 0;
    char* identify = "0";
    s32 rankSize = 1;
    s32 rank = atoi(identify);

    char* clusterInfo = "./st_hcom_test_rank_table_1server_8rank_950.json";

    HcclCommConfig config;
    string worldgroup = "hccl_world_group";
    PrepareCommConfig(config, 200, worldgroup, 1, 0);
    HcclComm comm;

    // 打桩GetCommInfoV2。
    HcclGroupParamsV2 hcclGroupParamsV2;
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    hcclGroupParamsV2.pComm = hcclComm;
    std::map<std::string, HcclGroupParamsV2> hcclGroupMap = {{"hccl_world_group", hcclGroupParamsV2}};
    CommManager::GetInstance(0).GetCommInfoV2().hcclGroupMap = hcclGroupMap;

    CommManager::GetInstance(0).GetCommInfoV2().commParams = commParams;
    CommManager::GetInstance(0).GetCommInfoV2().isUsed = true;
    CommManager::GetInstance(0).GetCommInfoV2().pComm = hcclComm;
    CommManager::GetInstance(0).GetCommInfoV2().status = DeviceStatus::DEVICE_RECOVERED;
    CommManager::GetInstance(0).GetCommInfoV2().pComm->pimpl.get()->id = worldgroup;

    MOCKER_CPP(&HcclCommunicator::Init, HcclResult(HcclCommunicator::*)(const std::string&))
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&CommunicatorImpl::SetCommExecuteConfig).stubs().will(ignoreReturnValue());
    auto ret = HcclCommInitClusterInfoConfigV2(clusterInfo, rank, &config, &comm);
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

TEST_F(OpbaseTestV2, Ut_HcclAllGatherVV2_When_Normal_Expect_Success)
{
    constexpr u64 FAKE_RANK_SIZE = 2;
    void* FAKE_PTR = (void*)0x1000000;
    constexpr HcclDataType FAKE_DATA_TYPE = HCCL_DATA_TYPE_INT32;
    Hccl::CommParams commParams;
    std::unique_ptr<Hccl::HcclCommunicator> communicator = std::make_unique<Hccl::HcclCommunicator>(commParams);
    communicator->pimpl->myRank = 0;
    communicator->pimpl->rankSize = FAKE_RANK_SIZE;
    HcclComm comm = static_cast<HcclComm>(communicator.get());
    void* sendBuf = FAKE_PTR;
    u64 sendCount = 1;
    void* recvBuf = FAKE_PTR;
    u64 recvCounts[FAKE_RANK_SIZE] = {1, 1};
    u64 recvDispls[FAKE_RANK_SIZE] = {1, 1};
    HcclDataType sendType = FAKE_DATA_TYPE;
    int a = 1;
    aclrtStream stream = static_cast<aclrtStream>(&a);

    MOCKER_CPP(&HcclCommunicator::LoadOpbasedCollOp)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    HcclResult result = HcclAllGatherVV2(sendBuf, sendCount, recvBuf, &recvCounts, &recvDispls, sendType, comm, stream);
    EXPECT_EQ(result, HCCL_SUCCESS);
}

TEST_F(OpbaseTestV2, Ut_HcclAllGatherVV2_When_DipHas0_Expect_Success)
{
    constexpr u64 FAKE_RANK_SIZE = 2;
    void* FAKE_PTR = (void*)0x1000000;
    constexpr HcclDataType FAKE_DATA_TYPE = HCCL_DATA_TYPE_INT32;
    Hccl::CommParams commParams;
    std::unique_ptr<Hccl::HcclCommunicator> communicator = std::make_unique<Hccl::HcclCommunicator>(commParams);
    communicator->pimpl->myRank = 0;
    communicator->pimpl->rankSize = FAKE_RANK_SIZE;
    HcclComm comm = static_cast<HcclComm>(communicator.get());
    void* sendBuf = FAKE_PTR;
    u64 sendCount = 1;
    void* recvBuf = FAKE_PTR;
    u64 recvCounts[FAKE_RANK_SIZE] = {1, 1};
    u64 recvDispls[FAKE_RANK_SIZE] = {0, 1};
    HcclDataType sendType = FAKE_DATA_TYPE;
    int a = 1;
    aclrtStream stream = static_cast<aclrtStream>(&a);

    MOCKER_CPP(&HcclCommunicator::LoadOpbasedCollOp)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    HcclResult result = HcclAllGatherVV2(sendBuf, sendCount, recvBuf, &recvCounts, &recvDispls, sendType, comm, stream);
    EXPECT_EQ(result, HCCL_SUCCESS);
}

TEST_F(OpbaseTestV2, Ut_HcclAllGatherVV2_When_OutputEq0_Expect_Success)
{
    constexpr u64 FAKE_RANK_SIZE = 2;
    void* FAKE_PTR = (void*)0x1000000;
    constexpr HcclDataType FAKE_DATA_TYPE = HCCL_DATA_TYPE_INT32;
    Hccl::CommParams commParams;
    std::unique_ptr<Hccl::HcclCommunicator> communicator = std::make_unique<Hccl::HcclCommunicator>(commParams);
    communicator->pimpl->myRank = 0;
    communicator->pimpl->rankSize = FAKE_RANK_SIZE;
    HcclComm comm = static_cast<HcclComm>(communicator.get());
    void* sendBuf = FAKE_PTR;
    u64 sendCount = 0;
    void* recvBuf = FAKE_PTR;
    u64 recvCounts[FAKE_RANK_SIZE] = {0, 0};
    u64 recvDispls[FAKE_RANK_SIZE] = {1, 1};
    HcclDataType sendType = FAKE_DATA_TYPE;
    int a = 1;
    aclrtStream stream = static_cast<aclrtStream>(&a);

    MOCKER_CPP(&HcclCommunicator::LoadOpbasedCollOp)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    HcclResult result = HcclAllGatherVV2(sendBuf, sendCount, recvBuf, &recvCounts, &recvDispls, sendType, comm, stream);
    EXPECT_EQ(result, HCCL_SUCCESS);
}

TEST_F(OpbaseTestV2, Ut_HcclAllGatherVV2_When_CountNotFixCounts_Expect_Error)
{
    constexpr u64 FAKE_RANK_SIZE = 2;
    void* FAKE_PTR = (void*)0x1000000;
    constexpr HcclDataType FAKE_DATA_TYPE = HCCL_DATA_TYPE_INT32;
    Hccl::CommParams commParams;
    std::unique_ptr<Hccl::HcclCommunicator> communicator = std::make_unique<Hccl::HcclCommunicator>(commParams);
    communicator->pimpl->myRank = 0;
    communicator->pimpl->rankSize = FAKE_RANK_SIZE;
    HcclComm comm = static_cast<HcclComm>(communicator.get());
    void* sendBuf = FAKE_PTR;
    u64 sendCount = 1;
    void* recvBuf = FAKE_PTR;
    u64 recvCounts[FAKE_RANK_SIZE] = {0, 1};
    u64 recvDispls[FAKE_RANK_SIZE] = {1, 1};
    HcclDataType sendType = FAKE_DATA_TYPE;
    int a = 1;
    aclrtStream stream = static_cast<aclrtStream>(&a);

    MOCKER_CPP(&HcclCommunicator::LoadOpbasedCollOp)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    HcclResult result = HcclAllGatherVV2(sendBuf, sendCount, recvBuf, &recvCounts, &recvDispls, sendType, comm, stream);
    EXPECT_EQ(result, HCCL_E_PARA);
}

TEST_F(OpbaseTestV2, Ut_HcclAllGatherVV2_When_CountTooLarge_Expect_Error)
{
    constexpr u64 FAKE_RANK_SIZE = 2;
    void* FAKE_PTR = (void*)0x1000000;
    constexpr HcclDataType FAKE_DATA_TYPE = HCCL_DATA_TYPE_INT32;
    Hccl::CommParams commParams;
    std::unique_ptr<Hccl::HcclCommunicator> communicator = std::make_unique<Hccl::HcclCommunicator>(commParams);
    communicator->pimpl->myRank = 0;
    communicator->pimpl->rankSize = FAKE_RANK_SIZE;
    HcclComm comm = static_cast<HcclComm>(communicator.get());
    void* sendBuf = FAKE_PTR;
    u64 sendCount = 0x7ffffffffff;
    void* recvBuf = FAKE_PTR;
    u64 recvCounts[FAKE_RANK_SIZE] = {1, 1};
    u64 recvDispls[FAKE_RANK_SIZE] = {1, 1};
    HcclDataType sendType = FAKE_DATA_TYPE;
    int a = 1;
    aclrtStream stream = static_cast<aclrtStream>(&a);

    MOCKER_CPP(&HcclCommunicator::LoadOpbasedCollOp)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    HcclResult result = HcclAllGatherVV2(sendBuf, sendCount, recvBuf, &recvCounts, &recvDispls, sendType, comm, stream);
    EXPECT_EQ(result, HCCL_E_PARA);
}

TEST_F(OpbaseTestV2, Ut_HcclAllGatherVV2_When_DatatypeNotSurport_Expect_Error)
{
    constexpr u64 FAKE_RANK_SIZE = 2;
    void* FAKE_PTR = (void*)0x1000000;
    constexpr HcclDataType FAKE_DATA_TYPE = HCCL_DATA_TYPE_RESERVED;
    Hccl::CommParams commParams;
    std::unique_ptr<Hccl::HcclCommunicator> communicator = std::make_unique<Hccl::HcclCommunicator>(commParams);
    communicator->pimpl->myRank = 0;
    communicator->pimpl->rankSize = FAKE_RANK_SIZE;
    HcclComm comm = static_cast<HcclComm>(communicator.get());
    void* sendBuf = FAKE_PTR;
    u64 sendCount = 1;
    void* recvBuf = FAKE_PTR;
    u64 recvCounts[FAKE_RANK_SIZE] = {1, 1};
    u64 recvDispls[FAKE_RANK_SIZE] = {1, 1};
    HcclDataType sendType = FAKE_DATA_TYPE;
    int a = 1;
    aclrtStream stream = static_cast<aclrtStream>(&a);

    MOCKER_CPP(&HcclCommunicator::LoadOpbasedCollOp)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    HcclResult result = HcclAllGatherVV2(sendBuf, sendCount, recvBuf, &recvCounts, &recvDispls, sendType, comm, stream);
    EXPECT_EQ(result, HCCL_E_NOT_SUPPORT);
}

TEST_F(OpbaseTestV2, Ut_HcclAllGatherVV2_When_SingleRank)
{
    constexpr u64 FAKE_RANK_SIZE = 1;
    void* FAKE_PTR = (void*)0x1000000;
    constexpr HcclDataType FAKE_DATA_TYPE = HCCL_DATA_TYPE_INT32;
    Hccl::CommParams commParams;
    std::unique_ptr<Hccl::HcclCommunicator> communicator = std::make_unique<Hccl::HcclCommunicator>(commParams);
    communicator->pimpl->myRank = 0;
    communicator->pimpl->rankSize = FAKE_RANK_SIZE;
    HcclComm comm = static_cast<HcclComm>(communicator.get());
    void* sendBuf = FAKE_PTR;
    u64 sendCount = 1;
    void* recvBuf = FAKE_PTR;
    u64 recvCounts[FAKE_RANK_SIZE] = {1};
    u64 recvDispls[FAKE_RANK_SIZE] = {1};
    HcclDataType sendType = FAKE_DATA_TYPE;
    int a = 1;
    aclrtStream stream = static_cast<aclrtStream>(&a);

    MOCKER_CPP(&HcclCommunicator::LoadOpbasedCollOp)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    // 回退： 空count
    sendBuf = FAKE_PTR;
    sendCount = 0;
    recvBuf = FAKE_PTR;
    HcclResult result = HcclAllGatherVV2(sendBuf, sendCount, recvBuf, &recvCounts, &recvDispls, sendType, comm, stream);
    EXPECT_EQ(result, HCCL_SUCCESS);
    // 空sendcount
    sendBuf = nullptr;
    sendCount = 1;
    recvBuf = FAKE_PTR;
    result = HcclAllGatherVV2(sendBuf, sendCount, recvBuf, &recvCounts, &recvDispls, sendType, comm, stream);
    EXPECT_EQ(result, HCCL_E_PTR);
    // 正常回退
    sendBuf = FAKE_PTR;
    sendCount = 1;
    recvBuf = FAKE_PTR;
    result = HcclAllGatherVV2(sendBuf, sendCount, recvBuf, &recvCounts, &recvDispls, sendType, comm, stream);
    EXPECT_EQ(result, HCCL_SUCCESS);
}

TEST_F(OpbaseTestV2, Ut_HcclReduceScatterVV2_When_Normal_Expect_Success)
{
    constexpr u64 FAKE_RANK_SIZE = 2;
    void* FAKE_PTR = (void*)0x1000000;
    constexpr HcclDataType FAKE_DATA_TYPE = HCCL_DATA_TYPE_INT32;
    Hccl::CommParams commParams;
    std::unique_ptr<Hccl::HcclCommunicator> communicator = std::make_unique<Hccl::HcclCommunicator>(commParams);
    communicator->pimpl->myRank = 0;
    communicator->pimpl->rankSize = FAKE_RANK_SIZE;
    HcclComm comm = static_cast<HcclComm>(communicator.get());
    void* sendBuf = FAKE_PTR;
    u64 sendCounts[FAKE_RANK_SIZE] = {1, 1};
    u64 sendDispls[FAKE_RANK_SIZE] = {1, 1};
    void* recvBuf = FAKE_PTR;
    u64 recvCount = 1;
    HcclDataType dataType = FAKE_DATA_TYPE;
    HcclReduceOp op = HCCL_REDUCE_SUM;
    int a = 1;
    aclrtStream stream = static_cast<aclrtStream>(&a);

    MOCKER_CPP(&HcclCommunicator::LoadOpbasedCollOp)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    HcclResult result
        = HcclReduceScatterVV2(sendBuf, &sendCounts, &sendDispls, recvBuf, recvCount, dataType, op, comm, stream);
    EXPECT_EQ(result, HCCL_SUCCESS);
}

TEST_F(OpbaseTestV2, Ut_HcclReduceScatterVV2_When_DipHas0_Expect_Success)
{
    constexpr u64 FAKE_RANK_SIZE = 2;
    void* FAKE_PTR = (void*)0x1000000;
    constexpr HcclDataType FAKE_DATA_TYPE = HCCL_DATA_TYPE_INT32;
    Hccl::CommParams commParams;
    std::unique_ptr<Hccl::HcclCommunicator> communicator = std::make_unique<Hccl::HcclCommunicator>(commParams);
    communicator->pimpl->myRank = 0;
    communicator->pimpl->rankSize = FAKE_RANK_SIZE;
    HcclComm comm = static_cast<HcclComm>(communicator.get());
    void* sendBuf = FAKE_PTR;
    u64 sendCounts[FAKE_RANK_SIZE] = {1, 1};
    u64 sendDispls[FAKE_RANK_SIZE] = {0, 1};
    void* recvBuf = FAKE_PTR;
    u64 recvCount = 1;
    HcclDataType dataType = FAKE_DATA_TYPE;
    HcclReduceOp op = HCCL_REDUCE_SUM;
    int a = 1;
    aclrtStream stream = static_cast<aclrtStream>(&a);

    MOCKER_CPP(&HcclCommunicator::LoadOpbasedCollOp)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    HcclResult result
        = HcclReduceScatterVV2(sendBuf, &sendCounts, &sendDispls, recvBuf, recvCount, dataType, op, comm, stream);
    EXPECT_EQ(result, HCCL_SUCCESS);
}

TEST_F(OpbaseTestV2, Ut_HcclReduceScatterVV2_When_InuputCountEq0_Expect_Success)
{
    constexpr u64 FAKE_RANK_SIZE = 2;
    void* FAKE_PTR = (void*)0x1000000;
    constexpr HcclDataType FAKE_DATA_TYPE = HCCL_DATA_TYPE_INT32;
    Hccl::CommParams commParams;
    std::unique_ptr<Hccl::HcclCommunicator> communicator = std::make_unique<Hccl::HcclCommunicator>(commParams);
    communicator->pimpl->myRank = 0;
    communicator->pimpl->rankSize = FAKE_RANK_SIZE;
    HcclComm comm = static_cast<HcclComm>(communicator.get());
    void* sendBuf = FAKE_PTR;
    u64 sendCounts[FAKE_RANK_SIZE] = {0, 0};
    u64 sendDispls[FAKE_RANK_SIZE] = {1, 1};
    void* recvBuf = FAKE_PTR;
    u64 recvCount = 0;
    HcclDataType dataType = FAKE_DATA_TYPE;
    HcclReduceOp op = HCCL_REDUCE_SUM;
    int a = 1;
    aclrtStream stream = static_cast<aclrtStream>(&a);

    MOCKER_CPP(&HcclCommunicator::LoadOpbasedCollOp)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    HcclResult result
        = HcclReduceScatterVV2(sendBuf, &sendCounts, &sendDispls, recvBuf, recvCount, dataType, op, comm, stream);
    EXPECT_EQ(result, HCCL_SUCCESS);
}

TEST_F(OpbaseTestV2, Ut_HcclReduceScatterVV2_When_CountNotFixCounts_Expect_Error)
{
    constexpr u64 FAKE_RANK_SIZE = 2;
    void* FAKE_PTR = (void*)0x1000000;
    constexpr HcclDataType FAKE_DATA_TYPE = HCCL_DATA_TYPE_INT32;
    Hccl::CommParams commParams;
    std::unique_ptr<Hccl::HcclCommunicator> communicator = std::make_unique<Hccl::HcclCommunicator>(commParams);
    communicator->pimpl->myRank = 0;
    communicator->pimpl->rankSize = FAKE_RANK_SIZE;
    HcclComm comm = static_cast<HcclComm>(communicator.get());
    void* sendBuf = FAKE_PTR;
    u64 sendCounts[FAKE_RANK_SIZE] = {1, 1};
    u64 sendDispls[FAKE_RANK_SIZE] = {1, 1};
    void* recvBuf = FAKE_PTR;
    u64 recvCount = 0;
    HcclDataType dataType = FAKE_DATA_TYPE;
    HcclReduceOp op = HCCL_REDUCE_SUM;
    int a = 1;
    aclrtStream stream = static_cast<aclrtStream>(&a);

    MOCKER_CPP(&HcclCommunicator::LoadOpbasedCollOp)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    HcclResult result
        = HcclReduceScatterVV2(sendBuf, &sendCounts, &sendDispls, recvBuf, recvCount, dataType, op, comm, stream);
    EXPECT_EQ(result, HCCL_E_PARA);
}

TEST_F(OpbaseTestV2, Ut_HcclReduceScatterVV2_When_CountTooLarge_Expect_Error)
{
    constexpr u64 FAKE_RANK_SIZE = 2;
    void* FAKE_PTR = (void*)0x1000000;
    constexpr HcclDataType FAKE_DATA_TYPE = HCCL_DATA_TYPE_INT32;
    Hccl::CommParams commParams;
    std::unique_ptr<Hccl::HcclCommunicator> communicator = std::make_unique<Hccl::HcclCommunicator>(commParams);
    communicator->pimpl->myRank = 0;
    communicator->pimpl->rankSize = FAKE_RANK_SIZE;
    HcclComm comm = static_cast<HcclComm>(communicator.get());
    void* sendBuf = FAKE_PTR;
    u64 sendCounts[FAKE_RANK_SIZE] = {1, 1};
    u64 sendDispls[FAKE_RANK_SIZE] = {1, 1};
    void* recvBuf = FAKE_PTR;
    u64 recvCount = 0xffffffff;
    HcclDataType dataType = FAKE_DATA_TYPE;
    HcclReduceOp op = HCCL_REDUCE_SUM;
    int a = 1;
    aclrtStream stream = static_cast<aclrtStream>(&a);

    MOCKER_CPP(&HcclCommunicator::LoadOpbasedCollOp)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    HcclResult result
        = HcclReduceScatterVV2(sendBuf, &sendCounts, &sendDispls, recvBuf, recvCount, dataType, op, comm, stream);
    EXPECT_EQ(result, HCCL_E_PARA);
}

TEST_F(OpbaseTestV2, Ut_HcclReduceScatterVV2_When_DatatypeNotSurport_Expect_Error)
{
    constexpr u64 FAKE_RANK_SIZE = 2;
    void* FAKE_PTR = (void*)0x1000000;
    constexpr HcclDataType FAKE_DATA_TYPE = HCCL_DATA_TYPE_RESERVED;
    Hccl::CommParams commParams;
    std::unique_ptr<Hccl::HcclCommunicator> communicator = std::make_unique<Hccl::HcclCommunicator>(commParams);
    communicator->pimpl->myRank = 0;
    communicator->pimpl->rankSize = FAKE_RANK_SIZE;
    HcclComm comm = static_cast<HcclComm>(communicator.get());
    void* sendBuf = FAKE_PTR;
    u64 sendCounts[FAKE_RANK_SIZE] = {1, 1};
    u64 sendDispls[FAKE_RANK_SIZE] = {1, 1};
    void* recvBuf = FAKE_PTR;
    u64 recvCount = 1;
    HcclDataType dataType = FAKE_DATA_TYPE;
    HcclReduceOp op = HCCL_REDUCE_SUM;
    int a = 1;
    aclrtStream stream = static_cast<aclrtStream>(&a);

    MOCKER_CPP(&HcclCommunicator::LoadOpbasedCollOp)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    HcclResult result
        = HcclReduceScatterVV2(sendBuf, &sendCounts, &sendDispls, recvBuf, recvCount, dataType, op, comm, stream);
    EXPECT_EQ(result, HCCL_E_NOT_SUPPORT);
}

TEST_F(OpbaseTestV2, Ut_HcclReduceScatterVV2_When_ReduceOpNotSurport_Expect_Error)
{
    constexpr u64 FAKE_RANK_SIZE = 2;
    void* FAKE_PTR = (void*)0x1000000;
    constexpr HcclDataType FAKE_DATA_TYPE = HCCL_DATA_TYPE_INT32;
    Hccl::CommParams commParams;
    std::unique_ptr<Hccl::HcclCommunicator> communicator = std::make_unique<Hccl::HcclCommunicator>(commParams);
    communicator->pimpl->myRank = 0;
    communicator->pimpl->rankSize = FAKE_RANK_SIZE;
    HcclComm comm = static_cast<HcclComm>(communicator.get());
    void* sendBuf = FAKE_PTR;
    u64 sendCounts[FAKE_RANK_SIZE] = {1, 1};
    u64 sendDispls[FAKE_RANK_SIZE] = {1, 1};
    void* recvBuf = FAKE_PTR;
    u64 recvCount = 1;
    HcclDataType dataType = FAKE_DATA_TYPE;
    HcclReduceOp op = HCCL_REDUCE_PROD;
    int a = 1;
    aclrtStream stream = static_cast<aclrtStream>(&a);

    MOCKER_CPP(&HcclCommunicator::LoadOpbasedCollOp)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    HcclResult result
        = HcclReduceScatterVV2(sendBuf, &sendCounts, &sendDispls, recvBuf, recvCount, dataType, op, comm, stream);
    EXPECT_EQ(result, HCCL_E_NOT_SUPPORT);
}

TEST_F(OpbaseTestV2, Ut_HcclReduceScatterVV2_When_SingleRank)
{
    constexpr u64 FAKE_RANK_SIZE = 1;
    void* FAKE_PTR = (void*)0x1000000;
    constexpr HcclDataType FAKE_DATA_TYPE = HCCL_DATA_TYPE_INT32;
    Hccl::CommParams commParams;
    std::unique_ptr<Hccl::HcclCommunicator> communicator = std::make_unique<Hccl::HcclCommunicator>(commParams);
    communicator->pimpl->myRank = 0;
    communicator->pimpl->rankSize = FAKE_RANK_SIZE;
    HcclComm comm = static_cast<HcclComm>(communicator.get());
    void* sendBuf = FAKE_PTR;
    u64 sendCounts[FAKE_RANK_SIZE] = {1};
    u64 sendDispls[FAKE_RANK_SIZE] = {1};
    void* recvBuf = FAKE_PTR;
    u64 recvCount = 1;
    HcclDataType dataType = FAKE_DATA_TYPE;
    HcclReduceOp op = HCCL_REDUCE_SUM;
    int a = 1;
    aclrtStream stream = static_cast<aclrtStream>(&a);

    MOCKER_CPP(&HcclCommunicator::LoadOpbasedCollOp)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    // 回退： 空count
    sendBuf = FAKE_PTR;
    recvCount = 0;
    recvBuf = FAKE_PTR;
    HcclResult result
        = HcclReduceScatterVV2(sendBuf, &sendCounts, &sendDispls, recvBuf, recvCount, dataType, op, comm, stream);
    EXPECT_EQ(result, HCCL_SUCCESS);
    // 空sendcount
    sendBuf = nullptr;
    recvCount = 1;
    recvBuf = FAKE_PTR;
    result = HcclReduceScatterVV2(sendBuf, &sendCounts, &sendDispls, recvBuf, recvCount, dataType, op, comm, stream);
    EXPECT_EQ(result, HCCL_E_PTR);
    // 正常回退
    sendBuf = FAKE_PTR;
    recvCount = 1;
    recvBuf = FAKE_PTR;
    result = HcclReduceScatterVV2(sendBuf, &sendCounts, &sendDispls, recvBuf, recvCount, dataType, op, comm, stream);
    EXPECT_EQ(result, HCCL_SUCCESS);
}

TEST_F(OpbaseTestV2, Ut_HcclGetRootInfoV2_When_NoNeedInput_Expect_Return_HCCL_SUCCESS)
{
    HcclRootInfo rootInfo{};
    EXPECT_EQ(HcclGetRootInfoV2(&rootInfo), HCCL_SUCCESS);
}

TEST_F(OpbaseTestV2, Ut_HcclGetRootInfoV2_When_CallSingletonsFails_Expect_ProviderNotCalled)
{
    MOCKER(CallSingletons).stubs().will(returnValue(HCCL_E_RUNTIME));
    MOCKER(GetRootInfoForUt).expects(never());
    HcclRootInfo rootInfo{};
    EXPECT_EQ(HcclGetRootInfoV2(&rootInfo), HCCL_E_RUNTIME);
}

TEST_F(OpbaseTestV2, Ut_HcclGetRootInfoV2_When_ProviderFails_Expect_Return_HCCL_E_INTERNAL)
{
    g_getRootInfoResult = HCCL_E_INTERNAL;
    HcclRootInfo rootInfo{};
    EXPECT_EQ(HcclGetRootInfoV2(&rootInfo), HCCL_E_INTERNAL);
}

TEST_F(OpbaseTestV2, Ut_HcclCommInitRootInfoV2_When_InputValue_Expect_Return_HCCL_SUCCESS)
{
    // when
    MOCKER(HrtGetDeviceType)
        .stubs()
        .with(outBound((Hccl::DevType)Hccl::DevType::DEV_TYPE_950))
        .will(returnValue(HcclResult::HCCL_SUCCESS));
    MOCKER(HrtGetDeviceCount).stubs().with(outBound(1u)).will(returnValue(HcclResult::HCCL_SUCCESS));
    MOCKER_CPP(&HcclCommunicator::Init, HcclResult(HcclCommunicator::*)(const RankTableInfo&))
        .stubs()
        .with(mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&CommunicatorImpl::SetCommExecuteConfig).stubs().will(ignoreReturnValue());

    // then
    uint32_t nRanks = 1;
    HcclRootInfo rootInfo{};
    uint32_t rank = 0;
    HcclComm comm{};
    std::string identifier{};
    g_detectHasSelection = true;
    EXPECT_EQ(HcclCommInitRootInfoV2(nRanks, &rootInfo, rank, &comm, identifier), HCCL_SUCCESS);
    EXPECT_FALSE(g_detectHasSelection);
    EXPECT_TRUE(g_detectNetLayerExpression.empty());
}

TEST_F(OpbaseTestV2, Ut_HcclCommInitRootInfoV2_When_RankSizeInvalid_Expect_Return_HCCL_E_PARA)
{
    // when
    MOCKER(HrtGetDeviceType)
        .stubs()
        .with(outBound((Hccl::DevType)Hccl::DevType::DEV_TYPE_950))
        .will(returnValue(HcclResult::HCCL_SUCCESS));
    MOCKER(HrtGetDeviceCount).stubs().with(outBound(1u)).will(returnValue(HcclResult::HCCL_SUCCESS));
    MOCKER_CPP(&HcclCommunicator::Init, HcclResult(HcclCommunicator::*)(const RankTableInfo&))
        .stubs()
        .with(mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&CommunicatorImpl::SetCommExecuteConfig).stubs().will(ignoreReturnValue());

    // then
    uint32_t nRanks{};
    HcclRootInfo rootInfo{};
    uint32_t rank{};
    HcclComm comm{};
    std::string identifier{};
    EXPECT_EQ(HcclCommInitRootInfoV2(nRanks, &rootInfo, rank, &comm, identifier), HCCL_E_PARA);
}

TEST_F(OpbaseTestV2, Ut_HcclCommInitRootInfoConfigV2_When_InputValue_Expect_Return_HCCL_SUCCESS)
{
    // when
    MOCKER(HrtGetDeviceType)
        .stubs()
        .with(outBound((Hccl::DevType)Hccl::DevType::DEV_TYPE_950))
        .will(returnValue(HcclResult::HCCL_SUCCESS));
    MOCKER(HrtGetDeviceCount).stubs().with(outBound(1u)).will(returnValue(HcclResult::HCCL_SUCCESS));
    MOCKER_CPP(&HcclCommunicator::Init, HcclResult(HcclCommunicator::*)(const RankTableInfo&))
        .stubs()
        .with(mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&CommunicatorImpl::SetCommExecuteConfig).stubs().will(ignoreReturnValue());

    // then
    uint32_t nRanks{2};
    HcclRootInfo rootInfo{};
    uint32_t rank{};
    HcclComm comm{};
    HcclCommConfig config{};
    string worldgroup = "hccl_world_group_1";
    PrepareCommConfig(config, 200, worldgroup, 2, 0);
    config.hcclDeterministic = 3U;
    EXPECT_EQ(HcclCommInitRootInfoConfigV2(nRanks, &rootInfo, rank, &config, &comm), HCCL_E_PARA);
    EXPECT_EQ(comm, nullptr);

    config.hcclDeterministic = 2U;
    EXPECT_EQ(HcclCommInitRootInfoConfigV2(nRanks, &rootInfo, rank, &config, &comm), HCCL_SUCCESS);
    EXPECT_TRUE(g_detectHasSelection);
    EXPECT_TRUE(g_detectNetLayerExpression.empty());
    ASSERT_NE(comm, nullptr);
    EXPECT_EQ(static_cast<HcclCommunicator*>(comm)->config.hcclDeterministic, 2U);
}

TEST_F(OpbaseTestV2, Ut_HcclCommInitRootInfoConfigV2_When_CommNameDiffersFromRootIdentifier_Expect_DetectReused)
{
    // Given: HcclGetRootInfo 按 rootHandle.identifier 暂存了 root 侧 detect，
    // 而调用方配置了不同的通信域名。
    constexpr char rootIdentifier[] = "ut_root_detect_identifier";
    constexpr char commName[] = "ut_config_comm_name";
    HcclCommInfoV2& commInfo = ::GetCommInfoV2();
    commInfo.hcclGroupMap.clear();
    commInfo.pComm = nullptr;
    commInfo.pendingDetectMap.clear();

    auto pendingDetect = std::make_shared<int>(1);
    commInfo.pendingDetectMap[rootIdentifier] = pendingDetect;

    HcclRootHandleV2 rootHandle{};
    std::memcpy(rootHandle.identifier, rootIdentifier, sizeof(rootIdentifier));
    rootHandle.listenPort = 60000;
    HcclRootInfo rootInfo{};
    std::memcpy(rootInfo.internal, &rootHandle, sizeof(rootHandle));

    g_keepDetectContextForUt = true;
    MOCKER(HrtGetDeviceType)
        .stubs()
        .with(outBound((Hccl::DevType)Hccl::DevType::DEV_TYPE_950))
        .will(returnValue(HcclResult::HCCL_SUCCESS));
    MOCKER(HrtGetDeviceCount).stubs().with(outBound(1u)).will(returnValue(HcclResult::HCCL_SUCCESS));
    MOCKER(HrtGetDevice).stubs().with(outBound(0)).will(returnValue(HcclResult::HCCL_SUCCESS));
    MOCKER(HrtGetDevicePhyIdByUserDevId)
        .stubs()
        .with(mockcpp::any(), outBound(static_cast<DevId>(0)))
        .will(returnValue(HcclResult::HCCL_SUCCESS));
    MOCKER_CPP(&HcclCommunicator::Init, HcclResult(HcclCommunicator::*)(const RankTableInfo&))
        .stubs()
        .with(mockcpp::any())
        .will(invoke(+[](HcclCommunicator* communicator, const RankTableInfo&) -> HcclResult {
            g_detectContextAtInitForUt = communicator->GetRankInfoDetect();
            return HCCL_SUCCESS;
        }));
    MOCKER_CPP(&HcclCommunicator::GetRankSize).stubs().with(mockcpp::any()).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&CommunicatorImpl::SetCommExecuteConfig).stubs().will(ignoreReturnValue());

    // When
    HcclComm comm{};
    HcclCommConfig config{};
    PrepareCommConfig(config, 200, commName, 1, 0);
    HcclResult ret = HcclCommInitRootInfoConfigV2(2, &rootInfo, 0, &config, &comm);

    // Then: detect 必须按 rootHandle.identifier 命中，并在 Init 前挂载到通信域。
    ASSERT_EQ(ret, HCCL_SUCCESS);
    ASSERT_NE(comm, nullptr);
    EXPECT_EQ(g_detectContextFromRankTableForUt.get(), pendingDetect.get());
    EXPECT_EQ(g_detectContextAtInitForUt.get(), pendingDetect.get());
    EXPECT_EQ(static_cast<HcclCommunicator*>(comm)->GetRankInfoDetect().get(), pendingDetect.get());
    EXPECT_EQ(commInfo.pendingDetectMap.count(rootIdentifier), 0U);
    EXPECT_EQ(commInfo.pendingDetectMap.count(commName), 0U);

    // 清理单例状态，避免影响后续用例。
    commInfo.hcclGroupMap.clear();
    commInfo.pComm = nullptr;
    commInfo.pendingDetectMap.clear();
}

TEST_F(OpbaseTestV2, GetCommConnectionsReturnsIndependentSnapshotOfRootConnections)
{
    CommParams params{};
    params.commConnections.isRoot = true;
    params.commConnections.serverConnections.emplace(3, nullptr);
    HcclCommunicator comm(params);
    MOCKER(HrtGetDevice).stubs().with(outBound(0)).will(returnValue(HCCL_SUCCESS));
    MOCKER(HrtGetDevicePhyIdByUserDevId)
        .stubs()
        .with(mockcpp::any(), outBound(static_cast<Hccl::DevId>(0)))
        .will(returnValue(HCCL_SUCCESS));
    comm.pimpl->InitCommonData(params);
    hcomm::CollCommConnections snapshot;
    ASSERT_EQ(comm.GetCommConnections(snapshot), HCCL_SUCCESS);
    EXPECT_TRUE(snapshot.isRoot);
    ASSERT_EQ(snapshot.serverConnections.erase(3), 1U);
    ASSERT_EQ(comm.GetCommConnections(snapshot), HCCL_SUCCESS);
    EXPECT_EQ(snapshot.serverConnections.count(3), 1U);
}

TEST_F(OpbaseTestV2, Ut_RootInfoInitRollsBackPartialDetectRegistration)
{
    MOCKER(HrtGetDeviceType)
        .stubs()
        .with(outBound((Hccl::DevType)Hccl::DevType::DEV_TYPE_950))
        .will(returnValue(HCCL_SUCCESS));
    MOCKER(HrtGetDeviceCount).stubs().with(outBound(1u)).will(returnValue(HCCL_SUCCESS));
    g_keepDetectContextForUt = true;

    struct FailureCase {
        bool withConfig;
        std::string rootId;
        std::string commName;
    };
    const FailureCase cases[] = {
        {false, "ut_detect_get_connections_failure", "ut_detect_get_connections_failure"},
        {true, "ut_detect_root_before_rename", "ut_detect_config_connection_failure"},
        {false, "ut_agent_insert_failure", "ut_agent_insert_failure"},
        {true, "ut_detect_root_before_rename", "ut_agent_insert_failure"},
        {true, "ut_detect_root_before_rename", "ut_root_rename_failure"},
    };
    for (const auto& [withConfig, rootId, commName] : cases) {
        SCOPED_TRACE(rootId + " -> " + commName);
        HcclRootHandleV2 handle{};
        ASSERT_LT(rootId.size(), sizeof(handle.identifier));
        std::memcpy(handle.identifier, rootId.c_str(), rootId.size() + 1);
        handle.listenPort = 60001;
        HcclRootInfo rootInfo{};
        std::memcpy(rootInfo.internal, &handle, sizeof(handle));
        HcclCommInfoV2& commInfo = ::GetCommInfoV2();
        auto detect = std::make_shared<int>(1);
        commInfo.pendingDetectMap[rootId] = detect;
        commInfo.hcclCommRankInfoDetectRoot[rootId] = detect;

        HcclComm comm = nullptr;
        HcclResult ret;
        if (withConfig) {
            HcclCommConfig config{};
            PrepareCommConfig(config, 200, commName, 1, 0);
            ret = HcclCommInitRootInfoConfigV2(2, &rootInfo, 0, &config, &comm);
        } else {
            std::string identifier;
            ret = HcclCommInitRootInfoV2(2, &rootInfo, 0, &comm, identifier);
        }
        EXPECT_EQ(ret, HCCL_E_NETWORK);
        EXPECT_EQ(comm, nullptr);
        EXPECT_EQ(commInfo.hcclCommRankInfoDetectRoot.erase(rootId), 0U);
        EXPECT_EQ(commInfo.hcclCommRankInfoDetectRoot.erase(commName), 0U);
        EXPECT_EQ(commInfo.hcclCommRankInfoDetectAgent.erase(commName), 0U);
        EXPECT_EQ(commInfo.pendingDetectMap.erase(rootId), 0U);
        EXPECT_EQ(commInfo.pendingDetectMap.erase(commName), 0U);
    }
}

TEST_F(OpbaseTestV2, Ut_HcclCommInitRootInfoConfigV2_When_NotSetBufSize_Expect_Return_HCCL_SUCCESS)
{
    // when
    MOCKER(HrtGetDeviceType)
        .stubs()
        .with(outBound((Hccl::DevType)Hccl::DevType::DEV_TYPE_950))
        .will(returnValue(HcclResult::HCCL_SUCCESS));
    MOCKER(HrtGetDeviceCount).stubs().with(outBound(1u)).will(returnValue(HcclResult::HCCL_SUCCESS));
    MOCKER_CPP(&HcclCommunicator::Init, HcclResult(HcclCommunicator::*)(const RankTableInfo&))
        .stubs()
        .with(mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&CommunicatorImpl::SetCommExecuteConfig).stubs().will(ignoreReturnValue());
    CommManager::GetInstance(0).GetCommInfoV2().hcclGroupMap.clear();
    CommManager::GetInstance(0).GetCommInfoV2().pComm = nullptr;

    // then
    uint32_t nRanks{2};
    HcclRootInfo rootInfo{};
    uint32_t rank{};
    HcclComm comm{};
    HcclCommConfig config{};
    string worldgroup = "hccl_world_group";
    PrepareCommConfig(config, HCCL_COMM_BUFFSIZE_CONFIG_NOT_SET, worldgroup, 1, 0);
    EXPECT_EQ(HcclCommInitRootInfoConfigV2(nRanks, &rootInfo, rank, &config, &comm), HCCL_SUCCESS);
}

TEST_F(OpbaseTestV2, Ut_HcclCommInitRootInfoConfigV2_When_SetBufSize_Zero_Expect_Return_HCCL_E_PARA)
{
    uint32_t nRanks{2};
    HcclRootInfo rootInfo{};
    uint32_t rank{};
    HcclComm comm{};
    HcclCommConfig config{};
    string worldgroup = "hccl_world_group";
    PrepareCommConfig(config, 0, worldgroup, 1, 0);
    EXPECT_EQ(HcclCommInitRootInfoConfigV2(nRanks, &rootInfo, rank, &config, &comm), HCCL_E_PARA);
}

TEST_F(OpbaseTestV2, Ut_HcclCommInitRootInfoConfigV2_When_ProviderFails_Expect_Return_HCCL_E_INTERNAL)
{
    // when
    g_detectRankTableResult = HCCL_E_INTERNAL;
    MOCKER(HrtGetDeviceType)
        .stubs()
        .with(outBound((Hccl::DevType)Hccl::DevType::DEV_TYPE_950))
        .will(returnValue(HcclResult::HCCL_SUCCESS));
    MOCKER(HrtGetDeviceCount).stubs().with(outBound(1u)).will(returnValue(HcclResult::HCCL_SUCCESS));
    MOCKER_CPP(&HcclCommunicator::Init, HcclResult(HcclCommunicator::*)(const RankTableInfo&))
        .stubs()
        .with(mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&CommunicatorImpl::SetCommExecuteConfig).stubs().will(ignoreReturnValue());
    CommManager::GetInstance(0).GetCommInfoV2().hcclGroupMap.clear();
    CommManager::GetInstance(0).GetCommInfoV2().pComm = nullptr;

    // then
    uint32_t nRanks{2};
    HcclRootInfo rootInfo{};
    uint32_t rank{};
    HcclComm comm{};
    HcclCommConfig config{};
    HcclCommConfigInit(&config);
    EXPECT_EQ(HcclCommInitRootInfoConfigV2(nRanks, &rootInfo, rank, &config, &comm), HCCL_E_INTERNAL);
}

TEST_F(OpbaseTestV2, Ut_RootInfoConfig_ForwardsNetLayerSelectionBeforeCommunicatorInit)
{
    g_detectRankTableResult = HCCL_E_PARA;
    const Hccl::DevType devType = Hccl::DevType::DEV_TYPE_950;
    MOCKER(HrtGetDeviceType).stubs().with(outBound(devType)).will(returnValue(HCCL_SUCCESS));
    MOCKER(HrtGetDeviceCount).stubs().with(outBound(u32(1))).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HcclCommunicator::Init, HcclResult(HcclCommunicator::*)(const RankTableInfo&)).expects(never());
    CommManager::GetInstance(0).GetCommInfoV2().hcclGroupMap.clear();
    CommManager::GetInstance(0).GetCommInfoV2().pComm = nullptr;

    HcclRootInfo rootInfo{};
    HcclComm comm{};
    HcclCommConfig config{};
    HcclCommConfigInit(&config);
    // 探测阶段失败必须原样返回，不能继续创建通信域。
    for (const auto* expression : {"", "not(0)"}) {
        SCOPED_TRACE(expression);
        ASSERT_EQ(strcpy_s(config.hcclUseNetLayer, sizeof(config.hcclUseNetLayer), expression), EOK);
        EXPECT_EQ(HcclCommInitRootInfoConfigV2(2, &rootInfo, 0, &config, &comm), HCCL_E_PARA);
        EXPECT_TRUE(g_detectHasSelection);
        EXPECT_EQ(g_detectNetLayerExpression, expression);
        EXPECT_EQ(comm, nullptr);
    }
}

namespace {
// 捕获 RptInputErr 上报内容, 用于断言通信域重复创建时触发 EI0003 规范报错
std::string g_dupRptErrorCode;
std::vector<std::string> g_dupRptKeys;
std::vector<std::string> g_dupRptValues;

void stub_RptInputErr_capture(std::string error_code, std::vector<std::string> key, std::vector<std::string> value)
{
    g_dupRptErrorCode = error_code;
    g_dupRptKeys = key;
    g_dupRptValues = value;
}
} // namespace

// op_base_v2.cc 内部接口(未在头文件中声明): 其查重分支被 HcclCommInitRootInfoConfigV2 入口查重遮蔽,
// 公共接口无法触达, 此处声明用于直接测试
HcclResult CreateCommConfigRootInfo(
    uint32_t rank, const HcclCommConfig* config, const std::string& identifier, const RankTableInfo& ranktable,
    HcclComm* comm, bool isNonRetryableComm);
HcclResult CreateCommConfig(uint32_t rank, HcclCommConfig* config, HcclComm* comm, std::string& ranktable);

TEST_F(OpbaseTestV2, Ut_CreateCommConfig_When_OldFrozenSelection_Expect_PreservePolicyAndVersion)
{
    const Hccl::DevType devType = Hccl::DevType::DEV_TYPE_950;
    MOCKER(HrtGetDeviceType).stubs().with(outBound(devType)).will(returnValue(HCCL_SUCCESS));
    MOCKER(HrtGetDevice).stubs().with(outBound(s32(0))).will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HcclCommunicator::Init, HcclResult(HcclCommunicator::*)(const std::string&))
        .stubs()
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HcclCommunicator::Init, HcclResult(HcclCommunicator::*)(const RankTableInfo&))
        .stubs()
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&CommunicatorImpl::SetCommExecuteConfig).stubs().will(ignoreReturnValue());
    auto& commInfo = ::GetCommInfoV2();
    for (bool rootInfo : {false, true}) {
        SCOPED_TRACE(rootInfo);
        commInfo.hcclGroupMap.clear();
        commInfo.pComm = nullptr;
        HcclCommConfig config{};
        HcclCommConfigInit(&config);
        config.hcclBufferSize = 200;
        config.hcclDeterministic = 1;
        ASSERT_EQ(strcpy_s(config.hcclCommName, sizeof(config.hcclCommName), "old_frozen_selection"), EOK);
        // 模拟共享入口已冻结环境选层的完整快照；旧业务版本必须保留。
        const uint32_t version = 11;
        std::memcpy(config.reserved + sizeof(size_t) + sizeof(uint32_t), &version, sizeof(version));
        ASSERT_EQ(strcpy_s(config.hcclUseNetLayer, sizeof(config.hcclUseNetLayer), "not(0)"), EOK);
        HcclComm comm = nullptr;
        std::string ranktable;
        ASSERT_EQ(
            rootInfo ? CreateCommConfigRootInfo(0, &config, config.hcclCommName, RankTableInfo{}, &comm, false) :
                       CreateCommConfig(0, &config, &comm, ranktable),
            HCCL_SUCCESS);
        ASSERT_NE(comm, nullptr);
        const auto& copied = static_cast<HcclCommunicator*>(comm)->config;
        EXPECT_STREQ(copied.hcclUseNetLayer, "not(0)");
        EXPECT_EQ(std::memcmp(copied.reserved, config.reserved, sizeof(config.reserved)), 0);
        commInfo.hcclGroupMap.clear();
        commInfo.pComm = nullptr;
    }
}

// 相同 identifier 重复创建通信域: CommInitRootInfo 查重命中, 上报 EI0003 并返回 HCCL_E_PARA
TEST_F(OpbaseTestV2, Ut_HcclCommInitRootInfoV2_When_DuplicateCreation_Expect_Return_HCCL_E_PARA)
{
    // when
    MOCKER(HrtGetDeviceType)
        .stubs()
        .with(outBound((Hccl::DevType)Hccl::DevType::DEV_TYPE_950))
        .will(returnValue(HcclResult::HCCL_SUCCESS));
    MOCKER(HrtGetDeviceCount).stubs().with(outBound(1u)).will(returnValue(HcclResult::HCCL_SUCCESS));
    MOCKER_CPP(&HcclCommunicator::Init, HcclResult(HcclCommunicator::*)(const RankTableInfo&))
        .stubs()
        .with(mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&CommunicatorImpl::SetCommExecuteConfig).stubs().will(ignoreReturnValue());
    MOCKER(RptInputErr).stubs().will(invoke(stub_RptInputErr_capture));
    CommManager::GetInstance(0).GetCommInfoV2().hcclGroupMap.clear();
    CommManager::GetInstance(0).GetCommInfoV2().pComm = nullptr;

    // then: 首次创建成功, 不触发规范报错
    uint32_t nRanks = 1;
    HcclRootInfo rootInfo{};
    uint32_t rank = 0;
    HcclComm commFirst{};
    std::string identifier{};
    g_dupRptErrorCode.clear();
    EXPECT_EQ(HcclCommInitRootInfoV2(nRanks, &rootInfo, rank, &commFirst, identifier), HCCL_SUCCESS);
    EXPECT_TRUE(g_dupRptErrorCode.empty());

    // 相同 rootInfo(即相同 identifier)重复创建: 查重命中, 上报 EI0003 并返回 HCCL_E_PARA
    HcclComm commSecond{};
    EXPECT_EQ(HcclCommInitRootInfoV2(nRanks, &rootInfo, rank, &commSecond, identifier), HCCL_E_PARA);
    EXPECT_EQ(g_dupRptErrorCode, "EI0003");
    ASSERT_EQ(g_dupRptValues.size(), 4); // ccl_op/value/parameter/expect
    EXPECT_EQ(g_dupRptValues[0], "HcclCommInitRootInfo");
    EXPECT_EQ(g_dupRptValues[2], "identifier");

    // 清理现场, 避免残留通信域信息影响后续用例
    CommManager::GetInstance(0).GetCommInfoV2().hcclGroupMap.clear();
    CommManager::GetInstance(0).GetCommInfoV2().pComm = nullptr;
}

// 相同 identifier 重复创建通信域(带 config): HcclCommInitRootInfoConfigV2 查重命中,
// 上报 EI0003 并返回 HCCL_E_PARA
TEST_F(OpbaseTestV2, Ut_HcclCommInitRootInfoConfigV2_When_DuplicateCreation_Expect_Return_HCCL_E_PARA)
{
    // when
    MOCKER(HrtGetDeviceType)
        .stubs()
        .with(outBound((Hccl::DevType)Hccl::DevType::DEV_TYPE_950))
        .will(returnValue(HcclResult::HCCL_SUCCESS));
    MOCKER(HrtGetDeviceCount).stubs().with(outBound(1u)).will(returnValue(HcclResult::HCCL_SUCCESS));
    MOCKER_CPP(&HcclCommunicator::Init, HcclResult(HcclCommunicator::*)(const RankTableInfo&))
        .stubs()
        .with(mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&CommunicatorImpl::SetCommExecuteConfig).stubs().will(ignoreReturnValue());
    MOCKER(RptInputErr).stubs().will(invoke(stub_RptInputErr_capture));
    CommManager::GetInstance(0).GetCommInfoV2().hcclGroupMap.clear();
    CommManager::GetInstance(0).GetCommInfoV2().pComm = nullptr;

    // then: 首次创建成功, 不触发规范报错
    uint32_t nRanks{2};
    HcclRootInfo rootInfo{};
    uint32_t rank{};
    HcclComm commFirst{};
    HcclCommConfig config{};
    string worldgroup = "ut_dup_rootinfo_config";
    PrepareCommConfig(config, 200, worldgroup, 1, 0);
    g_dupRptErrorCode.clear();
    EXPECT_EQ(HcclCommInitRootInfoConfigV2(nRanks, &rootInfo, rank, &config, &commFirst), HCCL_SUCCESS);
    EXPECT_TRUE(g_dupRptErrorCode.empty());

    // 相同 config(即相同 identifier)重复创建: 查重命中, 上报 EI0003 并返回 HCCL_E_PARA
    HcclComm commSecond{};
    EXPECT_EQ(HcclCommInitRootInfoConfigV2(nRanks, &rootInfo, rank, &config, &commSecond), HCCL_E_PARA);
    EXPECT_EQ(g_dupRptErrorCode, "EI0003");
    ASSERT_EQ(g_dupRptValues.size(), 4); // ccl_op/value/parameter/expect
    EXPECT_EQ(g_dupRptValues[0], "HcclCommInitRootInfo");
    EXPECT_EQ(g_dupRptValues[1], worldgroup);
    EXPECT_EQ(g_dupRptValues[2], "identifier");

    // 清理现场, 避免残留通信域信息影响后续用例
    CommManager::GetInstance(0).GetCommInfoV2().hcclGroupMap.clear();
    CommManager::GetInstance(0).GetCommInfoV2().pComm = nullptr;
}

// 相同 identifier 重复创建通信域: CreateCommConfigRootInfo 查重命中,
// 上报 EI0003 并返回 HCCL_E_PARA(该分支位于接口内部, 需预置 map 后直接调用)
TEST_F(OpbaseTestV2, Ut_CreateCommConfigRootInfo_When_DuplicateCreation_Expect_Return_HCCL_E_PARA)
{
    // 预置 identifier 已存在的通信域信息
    MOCKER(RptInputErr).stubs().will(invoke(stub_RptInputErr_capture));
    const string dupIdentifier = "ut_dup_createcommconfig_rootinfo";
    HcclGroupParamsV2 params{};
    CommManager::GetInstance(0).GetCommInfoV2().hcclGroupMap[dupIdentifier] = params;

    uint32_t rank{};
    HcclCommConfig config{};
    HcclCommConfigInit(&config);
    HcclComm comm{};
    g_dupRptErrorCode.clear();
    EXPECT_EQ(
        CreateCommConfigRootInfo(rank, &config, dupIdentifier, RankTableInfo{}, &comm, /*isNonRetryableComm=*/false),
        HCCL_E_PARA);
    EXPECT_EQ(g_dupRptErrorCode, "EI0003");
    ASSERT_EQ(g_dupRptValues.size(), 4); // ccl_op/value/parameter/expect
    EXPECT_EQ(g_dupRptValues[0], "HcclCommInitRootInfo");
    EXPECT_EQ(g_dupRptValues[1], dupIdentifier);
    EXPECT_EQ(g_dupRptValues[2], "identifier");

    // 清理现场, 避免残留通信域信息影响后续用例
    CommManager::GetInstance(0).GetCommInfoV2().hcclGroupMap.clear();
}

TEST_F(OpbaseTestV2, Ut_HcclCommInitAllV2_When_InputValue_Expect_Return_HCCL_SUCCESS)
{
    // when
    MOCKER(HrtGetDeviceCount).stubs().with(outBound(1u)).will(returnValue(HcclResult::HCCL_SUCCESS));
    MOCKER(HrtGetDeviceType)
        .stubs()
        .with(outBound((Hccl::DevType)Hccl::DevType::DEV_TYPE_950))
        .will(returnValue(HcclResult::HCCL_SUCCESS));
    MOCKER(HrtGetDeviceType)
        .stubs()
        .with(outBound((Hccl::DevType)Hccl::DevType::DEV_TYPE_950))
        .will(returnValue(HcclResult::HCCL_SUCCESS));
    MOCKER(HrtGetDeviceCount).stubs().with(outBound(1u)).will(returnValue(HcclResult::HCCL_SUCCESS));
    MOCKER_CPP(&HcclCommunicator::Init, HcclResult(HcclCommunicator::*)(const RankTableInfo&))
        .stubs()
        .with(mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&CommunicatorImpl::SetCommExecuteConfig).stubs().will(ignoreReturnValue());
    CommManager::GetInstance(0).GetCommInfoV2().hcclGroupMap.clear();
    CommManager::GetInstance(0).GetCommInfoV2().pComm = nullptr;

    // then
    uint32_t ndev = 1;
    int32_t devices;
    HcclComm comms;
    EXPECT_EQ(HcclCommInitAllV2(ndev, &devices, &comms), HCCL_SUCCESS);
}

TEST_F(OpbaseTestV2, Ut_HcclCommInitAllV2_When_ProviderFails_Expect_Return_HCCL_E_INTERNAL)
{
    // when
    g_getRootInfoResult = HCCL_E_INTERNAL;
    MOCKER(HrtGetDeviceCount).stubs().with(outBound(1u)).will(returnValue(HcclResult::HCCL_SUCCESS));
    MOCKER(HrtGetDeviceType)
        .stubs()
        .with(outBound((Hccl::DevType)Hccl::DevType::DEV_TYPE_950))
        .will(returnValue(HcclResult::HCCL_SUCCESS));
    MOCKER(HrtGetDeviceType)
        .stubs()
        .with(outBound((Hccl::DevType)Hccl::DevType::DEV_TYPE_950))
        .will(returnValue(HcclResult::HCCL_SUCCESS));
    MOCKER(HrtGetDeviceCount).stubs().with(outBound(1u)).will(returnValue(HcclResult::HCCL_SUCCESS));
    MOCKER_CPP(&HcclCommunicator::Init, HcclResult(HcclCommunicator::*)(const RankTableInfo&))
        .stubs()
        .with(mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&CommunicatorImpl::SetCommExecuteConfig).stubs().will(ignoreReturnValue());

    // then
    uint32_t ndev = 1;
    int32_t devices;
    HcclComm comms;
    EXPECT_EQ(HcclCommInitAllV2(ndev, &devices, &comms), HCCL_E_INTERNAL);
}

TEST_F(OpbaseTestV2, Ut_HcclCommInitAllV2_When_SetDeviceFails_Expect_CommsNullWithoutDeref)
{
    // when: HrtSetDevice 失败提前返回, comms[] 仍是调用方未清零的非空句柄
    MOCKER(HrtSetDevice).stubs().with(mockcpp::any()).will(returnValue(HcclResult::HCCL_E_RUNTIME));

    // then
    uint32_t ndev = 1;
    int32_t devices[1] = {0};
    int32_t dummy = 0;
    HcclComm comms[1];
    comms[0] = reinterpret_cast<HcclComm>(&dummy); // 模拟调用方未初始化的输出数组
    EXPECT_EQ(HcclCommInitAllV2(ndev, devices, comms), HCCL_E_RUNTIME);
    EXPECT_EQ(comms[0], nullptr); // 失败回滚不得解引用未初始化句柄, 且需置空
}

TEST_F(OpbaseTestV2, Ut_HcclCommInitAllV2_When_InvalidParam_Expect_ReturnError)
{
    // when
    uint32_t ndev = 1;
    int32_t devices[1] = {0};
    HcclComm comms[1] = {nullptr};

    // then
    EXPECT_EQ(HcclCommInitAllV2(0, devices, comms), HCCL_E_PARA);
    EXPECT_EQ(HcclCommInitAllV2(ndev, nullptr, comms), HCCL_E_PTR);
    EXPECT_EQ(HcclCommInitAllV2(ndev, devices, nullptr), HCCL_E_PTR);
}

TEST_F(OpbaseTestV2, Ut_HcclBarrierV2_When_Creat_Memory_Stub_SUCCESS)
{
    // Mock objects and parameters
    uint64_t count = 10;
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    HcclComm comm = static_cast<HcclComm>(hcclComm.get());
    aclrtStream stream = &count;
    MOCKER_CPP(&CommunicatorImpl::CreateBarrierMemory)
        .stubs()
        .with(mockcpp::any(), mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    MOCKER_CPP(&HcclCommunicator::LoadOpbasedCollOp)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    HcclResult result = HcclBarrierV2(comm, stream);
    EXPECT_EQ(result, HCCL_SUCCESS);
}

TEST_F(OpbaseTestV2, Ut_HcclBarrierV2_When_Creat_Memory_Fail_Return_HCCL_E_PTR)
{
    // Mock objects and parameters
    uint64_t count = 10;
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    HcclComm comm = static_cast<HcclComm>(hcclComm.get());
    aclrtStream stream = &count;
    MOCKER_CPP(&CommunicatorImpl::CreateBarrierMemory)
        .stubs()
        .with(mockcpp::any(), mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_E_PTR));
    MOCKER_CPP(&HcclCommunicator::LoadOpbasedCollOp)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    HcclResult result = HcclBarrierV2(comm, stream);
    EXPECT_EQ(result, HCCL_E_PTR);
}

TEST_F(OpbaseTestV2, Ut_HcclGetInstRanksByNetLayerV2_When_InputValue_Expect_Return_HCCL_SUCCESS)
{
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    HcclComm comm = static_cast<HcclComm>(hcclComm.get());
    uint32_t* ranks = nullptr;
    uint32_t rankNum = 0;
    MOCKER_CPP(&CommunicatorImpl::GetInstRanksByNetLayer)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    HcclResult ret = HcclGetInstRanksByNetLayerV2(comm, 0, &ranks, &rankNum);
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

TEST_F(OpbaseTestV2, Ut_HcclGetInstRanksByNetLayerV2_When_InValid_Expect_ReturnHCCL_NOT_FOUND)
{
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    HcclComm comm = static_cast<HcclComm>(hcclComm.get());
    uint32_t* ranks = nullptr;
    uint32_t rankNum = 0;
    MOCKER_CPP(&CommunicatorImpl::GetInstRanksByNetLayer)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_E_PTR));
    HcclResult ret = HcclGetInstRanksByNetLayerV2(comm, 0, &ranks, &rankNum);
    EXPECT_EQ(ret, HCCL_E_NOT_FOUND);
}

TEST_F(OpbaseTestV2, Ut_HcclGetInstTopoTypeByNetLayerV2_When_InputValue_Expect_Return_HCCL_SUCCESS)
{
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    HcclComm comm = static_cast<HcclComm>(hcclComm.get());
    uint32_t type = 0;
    MOCKER_CPP(&CommunicatorImpl::GetInstTopoTypeByNetLayer)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    HcclResult ret = HcclGetInstTopoTypeByNetLayerV2(comm, 0, &type);
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

TEST_F(OpbaseTestV2, Ut_HcclGetInstTopoTypeByNetLayerV2_When_InValid_Expect_ReturnHCCL_NOT_FOUND)
{
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    HcclComm comm = static_cast<HcclComm>(hcclComm.get());
    uint32_t type = 0;
    MOCKER_CPP(&CommunicatorImpl::GetInstTopoTypeByNetLayer)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_E_PTR));
    HcclResult ret = HcclGetInstTopoTypeByNetLayerV2(comm, 0, &type);
    EXPECT_EQ(ret, HCCL_E_NOT_FOUND);
}

TEST_F(OpbaseTestV2, Ut_HcclGetInstSizeListByNetLayerV2_When_InValid_Expect_ReturnHCCL_NOT_FOUND)
{
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    HcclComm comm = static_cast<HcclComm>(hcclComm.get());
    uint32_t* instSizeList = nullptr;
    uint32_t listSize = 0;
    MOCKER_CPP(&CommunicatorImpl::GetInstSizeListByNetLayer)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_E_NOT_FOUND));
    HcclResult ret = HcclGetInstSizeListByNetLayerV2(comm, 0, &instSizeList, &listSize);
    EXPECT_EQ(ret, HCCL_E_NOT_FOUND);
}

TEST_F(OpbaseTestV2, Ut_HcclGetInstSizeListByNetLayerV2_When_Valid_Expect_ReturnHCCL_SUCCESS)
{
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    HcclComm comm = static_cast<HcclComm>(hcclComm.get());
    uint32_t* instSizeList = nullptr;
    uint32_t listSize = 0;
    MOCKER_CPP(&CommunicatorImpl::GetInstSizeListByNetLayer)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    HcclResult ret = HcclGetInstSizeListByNetLayerV2(comm, 0, &instSizeList, &listSize);
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

TEST_F(OpbaseTestV2, Ut_HcclGetLinksV2_When_InputValue_Expect_Return_HCCL_SUCCESS)
{
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    HcclComm comm = static_cast<HcclComm>(hcclComm.get());
    CommLink* linkList = nullptr;
    uint32_t listSize = 0;
    MOCKER_CPP(&CommunicatorImpl::GetLinks)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    HcclResult ret = HcclGetLinksV2(comm, 0, 0, 1, &linkList, &listSize);
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

TEST_F(OpbaseTestV2, Ut_HcclGetLinksV2_When_InValid_Expect_ReturnHCCL_NOT_FOUND)
{
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    HcclComm comm = static_cast<HcclComm>(hcclComm.get());
    CommLink* linkList = nullptr;
    uint32_t listSize = 0;
    MOCKER_CPP(&CommunicatorImpl::GetLinks).stubs().with(mockcpp::any(), mockcpp::any()).will(returnValue(HCCL_E_PTR));
    HcclResult ret = HcclGetLinksV2(comm, 0, 0, 1, &linkList, &listSize);
    EXPECT_EQ(ret, HCCL_E_NOT_FOUND);
}

TEST_F(OpbaseTestV2, Ut_HcclGetTopoInstsByLayer_When_InputValue_Expect_Return_HCCL_SUCCESS)
{
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    HcclComm comm = static_cast<HcclComm>(hcclComm.get());
    uint32_t* topoInsts = nullptr;
    uint32_t topoInstNum = 0;
    MOCKER_CPP(&CommunicatorImpl::GetTopoInstsByLayer)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    HcclResult ret = HcclGetTopoInstsByLayerV2(comm, 0, &topoInsts, &topoInstNum);
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

TEST_F(OpbaseTestV2, Ut_HcclGetTopoInstsByLayer_When_inValid_Expect_ReturnHCCL_NOT_FOUND)
{
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    HcclComm comm = static_cast<HcclComm>(hcclComm.get());
    uint32_t* topoInsts = nullptr;
    uint32_t topoInstNum = 0;
    MOCKER_CPP(&CommunicatorImpl::GetTopoInstsByLayer)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_E_PTR));
    HcclResult ret = HcclGetTopoInstsByLayerV2(comm, 0, &topoInsts, &topoInstNum);
    EXPECT_EQ(ret, HCCL_E_NOT_FOUND);
}

TEST_F(OpbaseTestV2, Ut_HcclGetTopoType_When_InputValue_Expect_Return_HCCL_SUCCESS)
{
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    HcclComm comm = static_cast<HcclComm>(hcclComm.get());
    CommTopo topoType = COMM_TOPO_CLOS;
    uint32_t topoInstId = 0;
    MOCKER_CPP(&CommunicatorImpl::GetTopoType)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    HcclResult ret = HcclGetTopoTypeV2(comm, 0, topoInstId, &topoType);
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

TEST_F(OpbaseTestV2, Ut_HcclGetTopoType_When_inValid_Expect_ReturnHCCL_NOT_FOUND)
{
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    HcclComm comm = static_cast<HcclComm>(hcclComm.get());
    CommTopo topoType;
    uint32_t topoInstId = 0;
    MOCKER_CPP(&CommunicatorImpl::GetTopoType)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_E_PTR));
    HcclResult ret = HcclGetTopoTypeV2(comm, 0, topoInstId, &topoType);
    EXPECT_EQ(ret, HCCL_E_NOT_FOUND);
}

TEST_F(OpbaseTestV2, Ut_HcclGetRanksByTopoInst_When_InputValue_Expect_Return_HCCL_SUCCESS)
{
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    HcclComm comm = static_cast<HcclComm>(hcclComm.get());
    uint32_t topoInstId = 0;
    uint32_t* ranks = nullptr;
    uint32_t rankNum = 0;
    MOCKER_CPP(&CommunicatorImpl::GetRanksByTopoInst)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    HcclResult ret = HcclGetRanksByTopoInstV2(comm, 0, topoInstId, &ranks, &rankNum);
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

TEST_F(OpbaseTestV2, Ut_HcclGetRanksByTopoInst_When_InValid_Expect_ReturnHCCL_NOT_FOUND)
{
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    HcclComm comm = static_cast<HcclComm>(hcclComm.get());
    uint32_t topoInstId = 0;
    uint32_t* ranks = nullptr;
    uint32_t rankNum = 0;
    MOCKER_CPP(&CommunicatorImpl::GetRanksByTopoInst)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_E_PTR));
    HcclResult ret = HcclGetRanksByTopoInstV2(comm, 0, topoInstId, &ranks, &rankNum);
    EXPECT_EQ(ret, HCCL_E_NOT_FOUND);
}

TEST_F(OpbaseTestV2, Ut_HcclCommResPrepareV2_When_Normal_Expect_ReturnIsHCCL_SUCCESS)
{
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    HcclComm comm = static_cast<HcclComm>(hcclComm.get());
    char* opname = "allreduce";
    void* opArgs = nullptr;
    HcclResult ret1 = HcclGetOpArgsV2(&opArgs);
    EXPECT_EQ(ret1, HCCL_SUCCESS);
    EXPECT_NE(nullptr, opArgs);
    HcclResult ret2 = HcclSetOpSrcDataTypeV2(opArgs, 2);
    EXPECT_EQ(ret2, HCCL_SUCCESS);
    HcclResult ret3 = HcclSetOpDstDataTypeV2(opArgs, 2);
    EXPECT_EQ(ret3, HCCL_SUCCESS);
    HcclResult ret4 = HcclSetOpReduceTypeV2(opArgs, 1);
    EXPECT_EQ(ret4, HCCL_SUCCESS);
    HcclResult ret5 = HcclSetOpCountV2(opArgs, 1024);
    EXPECT_EQ(ret5, HCCL_SUCCESS);
    HcclResult ret6 = HcclSetOpCommEngineV2(opArgs, 7);
    EXPECT_EQ(ret6, HCCL_SUCCESS);
    char algConfig[128] = "xxxxxxxxxxx";
    HcclResult ret7 = HcclSetOpAlgConfigV2(opArgs, algConfig);
    EXPECT_EQ(ret7, HCCL_SUCCESS);

    void* addr = nullptr;
    MOCKER_CPP(&HcclCommunicator::AllocCollOpResource).stubs().will(returnValue(HCCL_SUCCESS));
    HcclResult ret = HcclCommResPrepareV2(comm, opname, opArgs, &addr);
    EXPECT_EQ(ret, HCCL_SUCCESS);

    HcclResult ret8 = HcclFreeOpArgsV2(opArgs);
    EXPECT_EQ(ret8, HCCL_SUCCESS);
}

TEST_F(OpbaseTestV2, Ut_HcclSetOpArgs_When_Param_Error_Expect_ReturnIsHCCL_E_PARA)
{
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    HcclComm comm = static_cast<HcclComm>(hcclComm.get());
    char* opname = "allreduce";
    void* opArgs = nullptr;
    HcclResult ret1 = HcclGetOpArgsV2(&opArgs);
    EXPECT_EQ(ret1, HCCL_SUCCESS);
    EXPECT_NE(nullptr, opArgs);

    HcclResult ret2 = HcclSetOpCountV2(opArgs, 0xFFFFFFFFF);
    EXPECT_EQ(ret2, HCCL_E_PARA);

    char algConfig[128] = "xxxxxxxxxxx";
    MOCKER(strcpy_s).stubs().will(returnValue(1));
    HcclResult ret3 = HcclSetOpAlgConfigV2(opArgs, algConfig);
    EXPECT_EQ(ret3, HCCL_E_PARA);

    HcclResult ret4 = HcclSetOpSrcDataTypeV2(opArgs, 100);
    EXPECT_EQ(ret4, HCCL_E_PARA);

    HcclResult ret5 = HcclSetOpDstDataTypeV2(opArgs, 100);
    EXPECT_EQ(ret5, HCCL_E_PARA);

    HcclResult ret6 = HcclSetOpReduceTypeV2(opArgs, 100);
    EXPECT_EQ(ret6, HCCL_E_PARA);

    HcclResult ret7 = HcclFreeOpArgsV2(opArgs);
    EXPECT_EQ(ret7, HCCL_SUCCESS);
}

TEST_F(OpbaseTestV2, Ut_HcclDevMemAcquireV2_When_Normal_Expect_ReturnIsHCCL_SUCCESS)
{
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    HcclComm comm = static_cast<HcclComm>(hcclComm.get());
    char memTag[] = "memTag";
    uint64_t size = 1024;
    void* addr = nullptr;
    bool newCreated = false;
    HcclResult ret = HcclDevMemAcquireV2(comm, memTag, &size, &addr, &newCreated);
    EXPECT_EQ(ret, HCCL_SUCCESS);

    char* memTag1 = nullptr;
    HcclResult ret1 = HcclDevMemAcquireV2(comm, memTag, &size, &addr, &newCreated);
    EXPECT_EQ(ret1, HCCL_SUCCESS);
}

TEST_F(OpbaseTestV2, Ut_HcclGetHcclBufferV2_When_Normal_Expect_ReturnIsHCCL_SUCCESS)
{
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    HcclComm comm = static_cast<HcclComm>(hcclComm.get());
    MOCKER_CPP(&HcclCommunicator::GetLocalCclBuffer).stubs().will(returnValue(HCCL_SUCCESS));
    void* addr = nullptr;
    uint64_t size = 0;
    HcclResult ret = HcclGetHcclBufferV2(comm, &addr, &size);
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

TEST_F(OpbaseTestV2, Ut_HcclGetRemoteIpcHcclBufV2_When_Normal_Expect_ReturnIsHCCL_SUCCESS)
{
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    HcclComm comm = static_cast<HcclComm>(hcclComm.get());
    uint64_t remoteRank = 1;
    void* addr = nullptr;
    uint64_t size = 0;
    HcclResult ret = HcclGetRemoteIpcHcclBufV2(comm, remoteRank, &addr, &size);
    EXPECT_EQ(ret, HCCL_E_NOT_SUPPORT);
}

TEST_F(OpbaseTestV2, Ut_HcclGetAicpuOpStreamAndNotifyV2_When_Normal_Expect_ReturnIsHCCL_SUCCESS)
{
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    HcclComm comm = static_cast<HcclComm>(hcclComm.get());
    int fakeNotify = 0;
    int fakeStream = 0;
    rtStream_t stream = static_cast<rtStream_t>(&fakeStream);
    u8 aicpuNotifyNum = 8;
    void* aicpuNotify = static_cast<void*>(&fakeNotify);
    MOCKER_CPP(&HcclCommunicator::GetAicpuOpStreamNotify)
        .stubs()
        .with(mockcpp::any(), mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    HcclResult ret = HcclGetAicpuOpStreamAndNotifyV2(comm, &stream, aicpuNotifyNum, &aicpuNotify);
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

TEST_F(OpbaseTestV2, Ut_HcclGetHeterogModeV2_When_Normal_Expect_ReturnIsHCCL_SUCCESS)
{
    Hccl::CommParams commParams;
    std::unique_ptr<Hccl::HcclCommunicator> communicator = std::make_unique<Hccl::HcclCommunicator>(commParams);
    HcclComm comm = static_cast<HcclComm>(communicator.get());

    HcclHeterogMode mode{};
    HcclResult ret = HcclGetHeterogModeV2(comm, &mode);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(mode, HcclHeterogMode::HCCL_HETEROG_MODE_HOMOGENEOUS);
}

TEST_F(OpbaseTestV2, Ut_HcclRankGraphGetEndpointNumV2_When_Valid_Expect_ReturnHCCL_SUCCESS)
{
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    HcclComm comm = static_cast<HcclComm>(hcclComm.get());

    uint32_t num = 0;
    uint32_t layer = 0;
    uint32_t topoInstId = 0;
    MOCKER_CPP(&CommunicatorImpl::GetEndpointNum)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    HcclResult ret = HcclRankGraphGetEndpointNumV2(comm, layer, topoInstId, &num);
    EXPECT_EQ(ret, HCCL_SUCCESS);
}

TEST_F(OpbaseTestV2, Ut_HcclRankGraphGetEndpointNumV2_When_InValid_Expect_ReturnHCCL_E_NOT_FOUND)
{
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    HcclComm comm = static_cast<HcclComm>(hcclComm.get());

    uint32_t num = 0;
    uint32_t layer = 0;
    uint32_t topoInstId = 0;
    MOCKER_CPP(&CommunicatorImpl::GetEndpointNum)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_E_NOT_FOUND));
    HcclResult ret = HcclRankGraphGetEndpointNumV2(comm, layer, topoInstId, &num);
    EXPECT_EQ(ret, HCCL_E_NOT_FOUND);
}

TEST_F(OpbaseTestV2, Ut_HcclRankGraphGetEndpointDescV2_When_Valid_Expect_ReturnHCCL_SUCCESS)
{
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    HcclComm comm = static_cast<HcclComm>(hcclComm.get());

    uint32_t descNum = 1;
    uint32_t layer = 0;
    uint32_t topoInstId = 0;
    EndpointDesc* endPointDesc = new EndpointDesc[descNum];
    MOCKER_CPP(&CommunicatorImpl::GetEndpointDesc)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    HcclResult ret = HcclRankGraphGetEndpointDescV2(comm, layer, topoInstId, &descNum, endPointDesc);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    delete[] endPointDesc;
}

TEST_F(OpbaseTestV2, Ut_HcclRankGraphGetEndpointDescV2_When_InValid_Expect_ReturnHCCL_E_NOT_FOUND)
{
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    HcclComm comm = static_cast<HcclComm>(hcclComm.get());

    uint32_t descNum = 1;
    uint32_t layer = 0;
    uint32_t topoInstId = 0;
    EndpointDesc* endPointDesc = new EndpointDesc[descNum];
    MOCKER_CPP(&CommunicatorImpl::GetEndpointDesc)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_E_NOT_FOUND));
    HcclResult ret = HcclRankGraphGetEndpointDescV2(comm, layer, topoInstId, &descNum, endPointDesc);
    EXPECT_EQ(ret, HCCL_E_NOT_FOUND);
    delete[] endPointDesc;
}

TEST_F(OpbaseTestV2, Ut_HcclRankGraphGetEndpointInfoV2_When_Valid_Expect_ReturnHCCL_SUCCESS)
{
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    HcclComm comm = static_cast<HcclComm>(hcclComm.get());

    uint32_t descNum = 1;
    uint32_t layer = 0;
    uint32_t topoInstId = 0;
    EndpointDesc* endPointDesc = new EndpointDesc[descNum];
    MOCKER_CPP(&CommunicatorImpl::GetEndpointDesc)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    HcclResult ret = HcclRankGraphGetEndpointDescV2(comm, layer, topoInstId, &descNum, endPointDesc);
    MOCKER_CPP(&CommunicatorImpl::GetEndpointInfo)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(returnValue(HCCL_SUCCESS));
    uint32_t infoLen = sizeof(EndpointAttrBwCoeff);
    EndpointAttrBwCoeff bwCoeff{};
    ret = HcclRankGraphGetEndpointInfoV2(comm, 0, endPointDesc, ENDPOINT_ATTR_BW_COEFF, infoLen, &bwCoeff);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    delete[] endPointDesc;
}

TEST_F(OpbaseTestV2, Ut_WaitAllCommReady_When_Timeout_Expect_Return_HCCL_E_TIMEOUT)
{
    HcclGroupParamsV2 hcclGroupParamsV2;
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm_1 = std::make_shared<Hccl::HcclCommunicator>(commParams);
    hcclGroupParamsV2.pComm = hcclComm_1;
    std::map<std::string, HcclGroupParamsV2> hcclGroupMap = {{"hccl_world_group", hcclGroupParamsV2}};
    CommManager::GetInstance(0).GetCommInfoV2().hcclGroupMap = hcclGroupMap;
    CommManager::GetInstance(0).GetCommInfoV2().pComm = hcclComm_1;
    CommManager::GetInstance(0).GetCommInfoV2().isUsed = true;

    MOCKER(HrtSetDevice).stubs().with(mockcpp::any()).will(returnValue(HcclResult::HCCL_SUCCESS));
    MOCKER_CPP(&HcclCommunicator::IsCommReady).stubs().with().will(returnValue(false));
    MOCKER_CPP(&std::chrono::steady_clock::now)
        .stubs()
        .will(returnValue(std::chrono::time_point<std::chrono::steady_clock>(std::chrono::seconds(0))))
        .then(returnValue(std::chrono::time_point<std::chrono::steady_clock>(std::chrono::seconds(11))));

    HcclResult ret = WaitAllCommReady(0);
    EXPECT_EQ(ret, HCCL_E_TIMEOUT);

    CommManager::GetInstance(0).GetCommInfoV2().hcclGroupMap.clear();
    CommManager::GetInstance(0).GetCommInfoV2().pComm = nullptr;
}

TEST_F(OpbaseTestV2, Ut_HcclAllocComResourceByTilingV2_When_CommIsNull_Expect_ReturnHCCL_E_PTR)
{
    int dd = 0;
    void* stream = static_cast<void*>(&dd);
    void* mc2Tiling = static_cast<void*>(&dd);
    void* commContext = static_cast<void*>(&dd);
    HcclResult ret = HcclAllocComResourceByTilingV2(nullptr, stream, mc2Tiling, &commContext);
    EXPECT_EQ(ret, HCCL_E_PTR);
}

TEST_F(OpbaseTestV2, Ut_HcclAllocComResourceByTilingV2_When_StreamIsNull_Expect_ReturnHCCL_E_PTR)
{
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    HcclComm comm = static_cast<HcclComm>(hcclComm.get());
    int dd = 0;
    void* mc2Tiling = static_cast<void*>(&dd);
    void* commContext = static_cast<void*>(&dd);
    HcclResult ret = HcclAllocComResourceByTilingV2(comm, nullptr, mc2Tiling, &commContext);
    EXPECT_EQ(ret, HCCL_E_PTR);
}

TEST_F(OpbaseTestV2, Ut_HcclAllocComResourceByTilingV2_When_Mc2TilingIsNull_Expect_ReturnHCCL_E_PTR)
{
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    HcclComm comm = static_cast<HcclComm>(hcclComm.get());
    int dd = 0;
    void* stream = static_cast<void*>(&dd);
    void* commContext = static_cast<void*>(&dd);
    HcclResult ret = HcclAllocComResourceByTilingV2(comm, stream, nullptr, &commContext);
    EXPECT_EQ(ret, HCCL_E_PTR);
}

TEST_F(OpbaseTestV2, Ut_HcclAllocComResourceByTilingV2_When_CommContextIsNull_Expect_ReturnHCCL_E_PTR)
{
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    HcclComm comm = static_cast<HcclComm>(hcclComm.get());
    int dd = 0;
    void* stream = static_cast<void*>(&dd);
    void* mc2Tiling = static_cast<void*>(&dd);
    HcclResult ret = HcclAllocComResourceByTilingV2(comm, stream, mc2Tiling, nullptr);
    EXPECT_EQ(ret, HCCL_E_PTR);
}

TEST_F(OpbaseTestV2, Ut_HcclGetRankGraphV2_When_RankGraphIsValid_Expect_ReturnHCCL_SUCCESS)
{
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    HcclComm comm = static_cast<HcclComm>(hcclComm.get());
    hcclComm->pimpl->rankGraph = std::make_shared<Hccl::RankGraph>(0);
    void* rankGraph = nullptr;
    HcclResult ret = HcclGetRankGraphV2(&comm, &rankGraph);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_NE(rankGraph, nullptr);
}

TEST_F(OpbaseTestV2, Ut_HcclCommWorkingDevNicSetV2_When_Call_Expect_ReturnHCCL_E_NOT_SUPPORT)
{
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    HcclComm comm = static_cast<HcclComm>(hcclComm.get());
    uint32_t ranks = 0;
    bool useBackup = false;
    HcclResult ret = HcclCommWorkingDevNicSetV2(comm, &ranks, &useBackup, 1);
    EXPECT_EQ(ret, HCCL_E_NOT_SUPPORT);
}

TEST_F(OpbaseTestV2, Ut_HcclCommSetMemoryRangeV2_When_Call_Expect_ReturnHCCL_E_NOT_SUPPORT)
{
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    HcclComm comm = static_cast<HcclComm>(hcclComm.get());
    int dd = 0;
    void* baseVirPtr = static_cast<void*>(&dd);
    HcclResult ret = HcclCommSetMemoryRangeV2(comm, baseVirPtr, 1024, 64, 0);
    EXPECT_EQ(ret, HCCL_E_NOT_SUPPORT);
}

TEST_F(OpbaseTestV2, Ut_HcclCommUnsetMemoryRangeV2_When_Call_Expect_ReturnHCCL_E_NOT_SUPPORT)
{
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    HcclComm comm = static_cast<HcclComm>(hcclComm.get());
    int dd = 0;
    void* baseVirPtr = static_cast<void*>(&dd);
    HcclResult ret = HcclCommUnsetMemoryRangeV2(comm, baseVirPtr);
    EXPECT_EQ(ret, HCCL_E_NOT_SUPPORT);
}

TEST_F(OpbaseTestV2, Ut_HcclCommActivateCommMemoryV2_When_Call_Expect_ReturnHCCL_E_NOT_SUPPORT)
{
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    HcclComm comm = static_cast<HcclComm>(hcclComm.get());
    int dd = 0;
    void* virPtr = static_cast<void*>(&dd);
    void* handle = static_cast<void*>(&dd);
    HcclResult ret = HcclCommActivateCommMemoryV2(comm, virPtr, 1024, 0, handle, 0);
    EXPECT_EQ(ret, HCCL_E_NOT_SUPPORT);
}

TEST_F(OpbaseTestV2, Ut_HcclCommDeactivateCommMemoryV2_When_Call_Expect_ReturnHCCL_E_NOT_SUPPORT)
{
    Hccl::CommParams commParams;
    std::shared_ptr<Hccl::HcclCommunicator> hcclComm = std::make_shared<Hccl::HcclCommunicator>(commParams);
    HcclComm comm = static_cast<HcclComm>(hcclComm.get());
    int dd = 0;
    void* virPtr = static_cast<void*>(&dd);
    HcclResult ret = HcclCommDeactivateCommMemoryV2(comm, virPtr);
    EXPECT_EQ(ret, HCCL_E_NOT_SUPPORT);
}
