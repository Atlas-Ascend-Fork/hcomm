/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ENDPOINT_CONFIG_H
#define ENDPOINT_CONFIG_H

#include "hcomm_res_defs.h"

namespace hcomm {

struct HcommEndpointConfigData {
    CommAddr ctrlPlaneAddr{COMM_ADDR_TYPE_RESERVED, {}};
};

} // namespace hcomm

#endif // ENDPOINT_CONFIG_H
