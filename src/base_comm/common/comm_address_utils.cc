/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "common/comm_address_utils_pub.h"

#include <cstring>

#include "exception_util.h"
#include "log.h"
#include "orion_adpt_utils.h"

namespace hcomm {

HcclResult CommAddrToGidString(const CommAddr& commAddr, std::string& gidAddr)
{
    gidAddr.clear();
    if (commAddr.type != COMM_ADDR_TYPE_GID) {
        HCCL_WARNING(
            "[%s] is unsuccessful, comm address type[%d][%s] is not GID.", __func__, commAddr.type,
            CommAddrTypeToStr(commAddr.type));
        return HCCL_E_NOT_SUPPORT;
    }
    const char* gidText = commAddr.hcaNameGidIndex;
    CHK_PTR_NULL(gidText);

    const char* end = static_cast<const char*>(std::memchr(gidText, '\0', HCOMM_HCA_NAME_GID_INDEX_MAX_LEN));
    if (end == nullptr) {
        HCCL_ERROR(
            "[%s] gid string is not NUL-terminated within %u bytes.", __func__,
            static_cast<u32>(HCOMM_HCA_NAME_GID_INDEX_MAX_LEN));
        return HCCL_E_PARA;
    }
    const size_t len = static_cast<size_t>(end - gidText);
    if (len == 0) {
        HCCL_ERROR("[%s] gid string is empty.", __func__);
        return HCCL_E_PARA;
    }
    EXCEPTION_CATCH(gidAddr.assign(gidText, len), return HCCL_E_MEMORY);
    return HCCL_SUCCESS;
}

HcclResult CommAddrToCommAddress(const CommAddr& commAddr, CommAddress& commAddress)
{
    TRY_CATCH_RETURN(commAddress = CommAddress(commAddr););
    return HCCL_SUCCESS;
}

} // namespace hcomm
