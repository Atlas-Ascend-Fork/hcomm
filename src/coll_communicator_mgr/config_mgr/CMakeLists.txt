# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

set(src_list
    coll_comm_config.cc
    coll_comm_config_mgr.cc
    env_aicpu_order_launch_config.cc
    env_aicpu_task_cache_config.cc
    env_logic_superpod_config.cc
    env_net_layer_config.cc
    env_op_retry_config.cc
    net_layer_config.cc
    env_ub_config.cc
    host_multi_qp_config.cc
)

if(TARGET hcomm_coll_comm_obj)
    target_sources(hcomm_coll_comm_obj PRIVATE
        ${src_list}
    )
    target_include_directories(hcomm_coll_comm_obj PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
    )
endif()
