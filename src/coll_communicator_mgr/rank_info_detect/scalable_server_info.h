/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef HCCL_SCALABLE_SERVER_INFO_H
#define HCCL_SCALABLE_SERVER_INFO_H

#include <string>
#include <vector>

#include "root_handle_v2.h"

namespace Hccl {

constexpr u32 SCALABLE_INVALID_INDEX = 0xFFFFFFFF;

// 每个 root 的 full mesh 连接信息
struct RootMeshInfo {
    char ip[IP_ADDRESS_BUFFER_LEN]{0};
    u32 meshPort{HCCL_INVALID_PORT};
};

// 所有root的信息，用于root间mesh建链
struct ScalableServerInfo {
    u32 nRoot{0};                          // root 总数
    u32 rootIndex{SCALABLE_INVALID_INDEX}; // 本 root 序号
    u32 groupSize{0};                      // 本组 rank 个数
    u32 groupFirstRank{0};                 // 本组首 rank（组内最小 rankId，即 root 的 rankId）
    std::string identifier{};              // 本组 root 标识符
    std::string meshIdentifier{};          // 组间 root mesh 标识符
    std::vector<RootMeshInfo> meshInfos;   // 全量 root ip+meshPort，下标 = rootIndex
};

} // namespace Hccl

#endif // HCCL_SCALABLE_SERVER_INFO_H
