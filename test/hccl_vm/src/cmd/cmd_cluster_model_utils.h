/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef HCCL_VM_CMD_CLUSTER_MODEL_UTILS_H
#define HCCL_VM_CMD_CLUSTER_MODEL_UTILS_H

#include <cstdint>
#include <string>
#include <vector>
#include "sim_common_defs.h"

using namespace HcclSim;

// strict=true 时对配置做校验(meta计数一致性/podId/serId/local_id不重复), 规则见ParseTopoMetaYaml声明
bool ParseYamlTopo(const std::string& fileName, TopoMeta& topo, bool strict = false);

#endif
