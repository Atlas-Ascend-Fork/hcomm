/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef HCCL_SIM_TEST_CCU_TEST_CAPS_H
#define HCCL_SIM_TEST_CCU_TEST_CAPS_H

#include <cstdint>

#include "device_spec/device_spec_types.h"

// 测试专用：显式构造 CCU 资源容量，注入 Init / 资源构造。
// 生产容量来自 device 规格 yaml 的 GetCaps，不走本工厂。
inline sim::devspec::CcuCaps MakeCcuCaps(uint32_t xnNum, uint32_t gsaNum, uint32_t ckeNum, uint32_t msNum)
{
    sim::devspec::CcuCaps caps;
    caps.xnNum = xnNum;
    caps.gsaNum = gsaNum;
    caps.ckeNum = ckeNum;
    caps.msNum = msNum;
    return caps;
}

#endif // HCCL_SIM_TEST_CCU_TEST_CAPS_H
