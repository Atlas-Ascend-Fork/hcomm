/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef COMM_ADDRESS_H
#define COMM_ADDRESS_H

#include <cstddef>
#include <string>
#include <variant>

#include "hccl/hccl_types.h"
#include "hcomm_res_defs.h"
#include "ip_address.h"

namespace hcomm {

class CommAddress {
public:
    CommAddress() = default;
    explicit CommAddress(const CommAddr& commAddr);

    CommAddrType GetType() const { return type_; }
    std::variant<Hccl::IpAddress, std::string>& Get() { return value_; }
    const std::variant<Hccl::IpAddress, std::string>& Get() const { return value_; }
    std::string Describe() const;

    bool operator==(const CommAddress& other) const;

private:
    CommAddrType type_{COMM_ADDR_TYPE_RESERVED};
    std::variant<Hccl::IpAddress, std::string> value_{Hccl::IpAddress{}};
};

struct CommAddressHash {
    std::size_t operator()(const CommAddress& address) const;
};

} // namespace hcomm

#endif // COMM_ADDRESS_H
