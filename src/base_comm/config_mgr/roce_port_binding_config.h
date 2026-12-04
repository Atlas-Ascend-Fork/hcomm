/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef HCOMM_ROCE_PORT_BINDING_CONFIG_H
#define HCOMM_ROCE_PORT_BINDING_CONFIG_H

#include <map>
#include <mutex>
#include <vector>
#include "hccl/hccl_types.h"

namespace hcomm {

HcclResult CheckRoceBusPorts(const std::vector<uint16_t>& busPorts, uint32_t qpCount, uint32_t lbMax);

// 按物理设备缓存 /etc/hcomm.cfg 中的 RoCE 端口列表，首次访问时读取。
class RocePortBindingConfig {
public:
    HcclResult Get(uint32_t devPhyId, std::vector<uint16_t>& netPorts, std::vector<uint16_t>& busPorts);

private:
    struct RocePortBinding {
        std::vector<uint16_t> netPorts;
        std::vector<uint16_t> busPorts;
    };

    std::mutex rocePortBindingsMutex_;
    std::map<uint32_t, RocePortBinding> rocePortBindings_;
};

} // namespace hcomm

#endif // HCOMM_ROCE_PORT_BINDING_CONFIG_H
