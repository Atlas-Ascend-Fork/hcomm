/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "comm_address.h"

#include <functional>
#include <utility>

#include "common/comm_address_utils_pub.h"
#include "orion_adpt_utils.h"
#include "exception_util.h"
#include "invalid_params_exception.h"

namespace hcomm {

CommAddress::CommAddress(const CommAddr& commAddr)
{
    switch (commAddr.type) {
        case COMM_ADDR_TYPE_GID: {
            std::string gidAddr;
            const HcclResult ret = CommAddrToGidString(commAddr, gidAddr);
            if (ret != HCCL_SUCCESS) {
                const std::string msg
                    = Hccl::StringFormat("CommAddrToGidString failed, ret[%d].", static_cast<int>(ret));
                MACRO_THROW(Hccl::InvalidParamsException, msg);
            }
            type_ = COMM_ADDR_TYPE_GID;
            value_ = std::move(gidAddr);
            return;
        }
        case COMM_ADDR_TYPE_IP_V4:
        case COMM_ADDR_TYPE_IP_V6:
        case COMM_ADDR_TYPE_EID: {
            Hccl::IpAddress ipAddr;
            const HcclResult ret = CommAddrToIpAddress(commAddr, ipAddr);
            if (ret != HCCL_SUCCESS) {
                const std::string msg
                    = Hccl::StringFormat("CommAddrToIpAddress failed, ret[%d].", static_cast<int>(ret));
                MACRO_THROW(Hccl::InvalidParamsException, msg);
            }
            type_ = commAddr.type;
            value_ = ipAddr;
            return;
        }
        default: {
            const std::string msg = Hccl::StringFormat(
                "CommAddress constructor: unsupported comm address type[%s].", CommAddrTypeToStr(commAddr.type));
            MACRO_THROW(Hccl::InvalidParamsException, msg);
        }
    }
}

std::string CommAddress::Describe() const
{
    std::string desc = "type[" + std::string(CommAddrTypeToStr(type_)) + "], value[";
    if (type_ == COMM_ADDR_TYPE_GID) {
        const auto* gid = std::get_if<std::string>(&value_);
        desc += gid != nullptr ? *gid : "";
    } else {
        const auto* ip = std::get_if<Hccl::IpAddress>(&value_);
        desc += ip != nullptr ? ip->Describe() : "";
    }
    desc += "]";
    return desc;
}

bool CommAddress::operator==(const CommAddress& other) const { return type_ == other.type_ && value_ == other.value_; }

std::size_t CommAddressHash::operator()(const CommAddress& address) const
{
    const std::size_t typeHash = std::hash<int>{}(static_cast<int>(address.GetType()));
    const auto& value = address.Get();
    if (address.GetType() == COMM_ADDR_TYPE_GID) {
        const auto* gid = std::get_if<std::string>(&value);
        if (gid == nullptr) {
            return typeHash;
        }
        return Hccl::HashCombine({typeHash, std::hash<std::string>{}(*gid)});
    }
    const auto* ip = std::get_if<Hccl::IpAddress>(&value);
    if (ip == nullptr) {
        return typeHash;
    }
    return Hccl::HashCombine({typeHash, std::hash<Hccl::IpAddress>{}(*ip)});
}

} // namespace hcomm
