/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef HCOMM_CONFIG_MGR_H
#define HCOMM_CONFIG_MGR_H

#include "config/base_config_pub.h"
#include "roce_port_binding_config.h"

namespace hcomm {

/**
 * @brief 基础通信配置，管理环境变量和按物理设备缓存的 RoCE 端口绑定。
 *
 * 持有基础通信层子配置对象，由各对象在首次访问时解析配置。
 * HCCL 语义的环境变量（如 HCCL_UB_MULTI_CHANNEL_NUM）在
 * coll_communicator_mgr/config_mgr 下解析，不在本层。
 * 业务侧通过 hcomm::GetConfigMgr().GetRdmaConfig()（base_comm_node_accessors.h 窄访问器）访问
 */
class ConfigMgr {
public:
    ConfigMgr();
    ~ConfigMgr() = default;

    EnvRdmaConfig& GetRdmaConfig();
    RocePortBindingConfig& GetRocePortBindingConfig();

private:
    ConfigMgr(const ConfigMgr&) = delete;
    ConfigMgr& operator=(const ConfigMgr&) = delete;

    EnvRdmaConfig rdmaCfg_;
    RocePortBindingConfig rocePortBindingCfg_;
};

} // namespace hcomm

#endif // HCOMM_CONFIG_MGR_H
