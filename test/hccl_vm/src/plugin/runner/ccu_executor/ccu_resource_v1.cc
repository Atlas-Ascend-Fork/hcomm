/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * Description: ccu executor resource manager
 * Author: caiyifan
 */

#include "ccu_resource_v1.h"

#include <algorithm>
#include <cstdint>

void CcuResourceV1::Reset()
{
    for (int i = 0; i < HcclSim::DIE_NUM; i++) {
        std::fill(xn_[i].begin(), xn_[i].end(), 0);
        std::fill(gsa_[i].begin(), gsa_[i].end(), 0);
        std::fill(cke_[i].begin(), cke_[i].end(), 0);
        std::fill(ms_[i].begin(), ms_[i].end(), 0);
        ccuTaskInfos_[i] = {};
        instrSpace_[i] = {};
        simulators_[i].reset();
    }
    channelId2RmtRankMap_ = {};
}

CcuResourceV1::CcuResourceV1(int rankId, uint32_t rankSize, const sim::devspec::CcuCaps& caps)
{
    rankId_ = rankId;
    rankSize_ = rankSize;
    for (int i = 0; i < HcclSim::DIE_NUM; i++) {
        ms_[i].resize(static_cast<size_t>(caps.msNum) * HcclSim::BYTE_NUM_4K);
        xn_[i].assign(caps.xnNum, 0);
        gsa_[i].assign(caps.gsaNum, 0);
        cke_[i].assign(caps.ckeNum, 0);
    }
}
