/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "roce_port_binding_config.h"
#include "adapter_hccp.h"

namespace hcomm {

constexpr unsigned int HCCN_CFG_BUFFER_LEN = 2048U;
constexpr uint32_t PORT_COUNT_MAX = 32U;

HcclResult CheckRoceBusPorts(const std::vector<uint16_t>& busPorts, uint32_t qpCount, uint32_t lbMax)
{
    if (lbMax == 0) {
        if (!busPorts.empty()) {
            HCCL_RUN_WARNING("[%s] configured bus ports ignored because lbMax is 0.", __func__);
        }
        return HCCL_SUCCESS;
    }
    const size_t portCount = std::min<size_t>(qpCount, busPorts.size());
    for (uint32_t i = 0; i < portCount; ++i) {
        if (busPorts[i] >= lbMax) {
            HCCL_ERROR(
                "[%s] busPorts[%u]=%u must be less than lbMax[%u].", __func__, i, static_cast<uint32_t>(busPorts[i]),
                lbMax);
            return HCCL_E_PARA;
        }
    }
    return HCCL_SUCCESS;
}

static HcclResult ReadPortList(RaInfo& info, HccnCfgKey key, uint32_t maxPort, std::vector<uint16_t>& ports)
{
    unsigned int valueLen = HCCN_CFG_BUFFER_LEN;
    std::string value(valueLen, '\0');
    const int ret = RaGetHccnCfg(&info, key, value.data(), &valueLen);
    CHK_PRT_RET(
        ret != 0, HCCL_ERROR("[%s] RaGetHccnCfg failed, phyId[%u], key[%d], ret[%d].", __func__, info.phyId, key, ret),
        HCCL_E_PARA);
    if (valueLen == 0) {
        return HCCL_SUCCESS;
    }
    CHK_PRT_RET(
        valueLen > value.size() || value[valueLen - 1] != '\0',
        HCCL_ERROR("[%s] invalid config value length[%u], phyId[%u], key[%d].", __func__, valueLen, info.phyId, key),
        HCCL_E_PARA);
    value.resize(valueLen - 1);
    const auto last = value.find_last_not_of(" \t\r\n\f\v");
    value.resize(last == std::string::npos ? 0 : last + 1);

    size_t start = 0;
    while (true) {
        const auto comma = value.find(',', start);
        const auto portValue = value.substr(start, comma - start);
        size_t parsePos = 0;
        int64_t port = 0;
        bool valid = false;
        try {
            port = std::stoll(portValue, &parsePos, 0);
            valid = parsePos == portValue.size();
        } catch (const std::exception&) {
            valid = false;
        }
        if (!valid || port < 0 || port > maxPort || ports.size() == PORT_COUNT_MAX) {
            HCCL_ERROR(
                "[%s] invalid port list, phyId[%u], key[%d]: expected at most %u ports in [0,%u].", __func__,
                info.phyId, key, PORT_COUNT_MAX, maxPort);
            return HCCL_E_PARA;
        }
        ports.push_back(static_cast<uint16_t>(port));
        if (comma == std::string::npos) {
            return HCCL_SUCCESS;
        }
        start = comma + 1;
    }
}

HcclResult
RocePortBindingConfig::Get(uint32_t devPhyId, std::vector<uint16_t>& netPorts, std::vector<uint16_t>& busPorts)
{
    CHK_PRT_RET(
        devPhyId >= MAX_MODULE_DEVICE_NUM,
        HCCL_ERROR("[%s] invalid physical device for port binding, devPhyId[%u].", __func__, devPhyId), HCCL_E_PARA);

    std::lock_guard<std::mutex> lock(rocePortBindingsMutex_);
    auto it = rocePortBindings_.find(devPhyId);
    if (it == rocePortBindings_.end()) {
        RaInfo info{NETWORK_PEER_ONLINE, devPhyId};
        RocePortBinding parsed;
        CHK_RET(ReadPortList(info, HCCN_CFG_QP_NET_PORT_INDEX, UINT16_MAX - 1U, parsed.netPorts));
        CHK_RET(ReadPortList(info, HCCN_CFG_QP_BUS_PORT_INDEX, UINT16_MAX, parsed.busPorts));
        it = rocePortBindings_.emplace(devPhyId, std::move(parsed)).first;
    }
    netPorts = it->second.netPorts;
    busPorts = it->second.busPorts;
    return HCCL_SUCCESS;
}

} // namespace hcomm
