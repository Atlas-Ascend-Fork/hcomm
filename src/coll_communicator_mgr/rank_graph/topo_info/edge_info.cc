/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "edge_info.h"
#include <cstddef>
#include "log.h"
#include "string_util.h"
#include "invalid_params_exception.h"
#include "exception_util.h"

namespace hccl {

// 本文件同时编入 hcomm/hccl_v2：静态/全局放匿名命名空间，勿用类静态成员，常量优先 constexpr
namespace {

    template <typename T>
    struct StrEnumEntry {
        const char* name;
        T value;
    };

    template <typename T, std::size_t N>
    const T* StrEnumFind(const StrEnumEntry<T> (&table)[N], const std::string& key)
    {
        for (const auto& entry : table) {
            if (key == entry.name) {
                return &entry.value;
            }
        }
        return nullptr;
    }

    constexpr StrEnumEntry<Hccl::LinkProtocol> STR_TO_LINK_PROTOCOL[]
        = {{"UB_CTP", Hccl::LinkProtocol::UB_CTP}, {"UB_TP", Hccl::LinkProtocol::UB_TP},
           {"ROCE", Hccl::LinkProtocol::ROCE},     {"HCCS", Hccl::LinkProtocol::HCCS},
           {"PCIE", Hccl::LinkProtocol::PCIE},     {"TCP", Hccl::LinkProtocol::TCP},
           {"UB_MEM", Hccl::LinkProtocol::UB_MEM}, {"UBOE", Hccl::LinkProtocol::UBOE},
           {"UB_RTP", Hccl::LinkProtocol::UB_RTP}, {"UBG", Hccl::LinkProtocol::UB_RTP}};

    constexpr StrEnumEntry<Hccl::TopoType> STR_TO_TOPO_TYPE[]
        = {{"CLOS", Hccl::TopoType::CLOS},
           {"1DMESH", Hccl::TopoType::MESH_1D},
           {"2DMESH", Hccl::TopoType::MESH_2D},
           {"A3_SERVER", Hccl::TopoType::A3_SERVER},
           {"A2_AX_SERVER", Hccl::TopoType::A2_AX_SERVER}};

    constexpr StrEnumEntry<Hccl::LinkType> STR_TO_LINK_TYPE[]
        = {{"PEER2PEER", Hccl::LinkType::PEER2PEER}, {"PEER2NET", Hccl::LinkType::PEER2NET}};

    constexpr StrEnumEntry<Hccl::AddrPosition> STR_TO_ADDR_POSITION[]
        = {{"DEVICE", Hccl::AddrPosition::DEVICE}, {"HOST", Hccl::AddrPosition::HOST}};

} // namespace

bool EdgeInfo::operator==(const EdgeInfo& other) const
{
    return netLayer == other.netLayer && linkType == other.linkType && protocols == other.protocols
           && topoType == other.topoType && topoInstId == other.topoInstId && CompareEndpoints(other)
           && position == other.position;
}

// 比较EndpointA和B
bool EdgeInfo::CompareEndpoints(const EdgeInfo& other) const
{
    // 无论什么情况，A=other.A && B=other.B时，可视为相同的连接关系
    if (localA == other.localA && localB == other.localB && localAPorts == other.localAPorts
        && localBPorts == other.localBPorts) {
        return true;
    }

    // 当连接类型是PEER2PEER时，A=other.B && B=other.A时，可视为相同的连接关系
    if (linkType == other.linkType && linkType == Hccl::LinkType::PEER2PEER && localA == other.localB
        && localAPorts == other.localBPorts && localB == other.localA && localBPorts == other.localAPorts) {
        return true;
    }

    return false;
}

Hccl::LinkProtocol EdgeInfo::GetLinkProtocol(std::string str) const
{
    CHK_PRT_THROW(
        StrEnumFind(STR_TO_LINK_PROTOCOL, str) == nullptr,
        HCCL_ERROR("[EdgeInfo::%s] string['%s'] is not type of LinkProtocol.", __func__, str.c_str()),
        Hccl::InvalidParamsException, "string is not type of LinkProtocol");
    return *StrEnumFind(STR_TO_LINK_PROTOCOL, str);
}

Hccl::TopoType EdgeInfo::GetTopoType(std::string topoTypeStr) const
{
    if (topoTypeStr.empty()) {
        return Hccl::TopoType::CLOS; // 不填写时，取默认值
    }
    CHK_PRT_THROW(
        StrEnumFind(STR_TO_TOPO_TYPE, topoTypeStr) == nullptr,
        HCCL_ERROR("[EdgeInfo::%s] string['%s'] is not type of TopoType.", __func__, topoTypeStr.c_str()),
        Hccl::InvalidParamsException, "string is not type of TopoType");
    return *StrEnumFind(STR_TO_TOPO_TYPE, topoTypeStr);
}

Hccl::LinkType EdgeInfo::GetLinkType(std::string linkTypeStr) const
{
    CHK_PRT_THROW(
        StrEnumFind(STR_TO_LINK_TYPE, linkTypeStr) == nullptr,
        HCCL_ERROR("[EdgeInfo::%s] string['%s'] is not type of LinkType.", __func__, linkTypeStr.c_str()),
        Hccl::InvalidParamsException, "string is not type of LinkType");
    return *StrEnumFind(STR_TO_LINK_TYPE, linkTypeStr);
}

Hccl::AddrPosition EdgeInfo::GetAddrPosition(std::string str) const
{
    if (str.empty()) {
        HCCL_WARNING("[EdgeInfo::%s] position is null, [default]position=DEVICE", __func__);
        return Hccl::AddrPosition::DEVICE; //  默认取值为DEVICE
    }
    CHK_PRT_THROW(
        StrEnumFind(STR_TO_ADDR_POSITION, str) == nullptr,
        HCCL_ERROR("[EdgeInfo::%s] string['%s'] is not type of AddrPosition.", __func__, str.c_str()),
        Hccl::InvalidParamsException, "string is not type of AddrPosition");
    return *StrEnumFind(STR_TO_ADDR_POSITION, str);
}

std::string EdgeInfo::Describe() const
{
    std::stringstream protocolStr;
    protocolStr << "[";
    for (auto it = protocols.begin(); it != protocols.end(); ++it) {
        if (it != protocols.begin()) {
            protocolStr << ", ";
        }
        protocolStr << it->Describe();
    }
    protocolStr << "]";

    std::string localAPortsStr = DescribePorts(localAPorts);
    std::string localBPortsStr = DescribePorts(localBPorts);

    std::string description = "EdgeInfo{";
    description += Hccl::StringFormat("netLayer=%u", netLayer);
    description += Hccl::StringFormat("topoType=%s", topoType.Describe().c_str());
    description += Hccl::StringFormat(", topoInstanceId=%u", topoInstId);
    description += Hccl::StringFormat(", protocols=%s", protocolStr.str().c_str());
    description += Hccl::StringFormat(", linkType=%s", linkType.Describe().c_str());
    description += Hccl::StringFormat(", localA=%u", localA);
    description += Hccl::StringFormat(", localAPortsStr=%s", localAPortsStr.c_str());
    description += Hccl::StringFormat(", localB=%u", localB);
    description += Hccl::StringFormat(", localBPortsStr=%s", localBPortsStr.c_str());
    description += Hccl::StringFormat(", position=%s", position.Describe().c_str());
    description += "}";
    return description;
}

std::string EdgeInfo::DescribePorts(std::set<std::string> ports) const
{
    std::stringstream portsStr;
    portsStr << "[";
    for (auto it = ports.begin(); it != ports.end(); ++it) {
        if (it != ports.begin()) {
            portsStr << ", ";
        }
        portsStr << *it;
    }
    portsStr << "]";
    return portsStr.str();
}

void EdgeInfo::GetBinStream(Hccl::BinaryStream& binaryStream) const
{
    binaryStream << netLayer << static_cast<u32>(linkType) << static_cast<u32>(topoType) << topoInstId;
    binaryStream << protocols.size();
    for (Hccl::LinkProtocol protocol : protocols) {
        binaryStream << static_cast<u32>(protocol);
    }

    binaryStream << localA << localB;

    binaryStream << localAPorts.size();
    for (std::string port : localAPorts) {
        binaryStream << port;
    }

    binaryStream << localBPorts.size();
    for (std::string port : localBPorts) {
        binaryStream << port;
    }

    binaryStream << static_cast<u32>(position);
}

EdgeInfo::EdgeInfo(Hccl::BinaryStream& binaryStream)
{
    binaryStream >> netLayer;
    u32 linkTypeTmp;
    binaryStream >> linkTypeTmp;
    linkType = static_cast<Hccl::LinkType::Value>(linkTypeTmp);
    u32 topoTypeTmp;
    binaryStream >> topoTypeTmp;
    topoType = static_cast<Hccl::TopoType::Value>(topoTypeTmp);
    binaryStream >> topoInstId;
    size_t protocolSize;
    binaryStream >> protocolSize;
    protocols.clear();
    for (size_t i = 0; i < protocolSize; i++) {
        u32 protocolTmp;
        binaryStream >> protocolTmp;
        Hccl::LinkProtocol protocol = static_cast<Hccl::LinkProtocol::Value>(protocolTmp);
        protocols.emplace(protocol);
    }

    binaryStream >> localA >> localB;

    size_t localAPortsSize;
    binaryStream >> localAPortsSize;
    localAPorts.clear();
    for (size_t i = 0; i < localAPortsSize; i++) {
        std::string port;
        binaryStream >> port;
        localAPorts.emplace(port);
    }

    size_t localBPortsSize;
    binaryStream >> localBPortsSize;
    localBPorts.clear();
    for (size_t i = 0; i < localBPortsSize; i++) {
        std::string port;
        binaryStream >> port;
        localBPorts.emplace(port);
    }

    u32 positionTmp;
    binaryStream >> positionTmp;
    position = static_cast<Hccl::AddrPosition::Value>(positionTmp);
}

} // namespace hccl
