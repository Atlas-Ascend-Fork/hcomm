# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
set(src_list
    ${CMAKE_CURRENT_SOURCE_DIR}/op_retry_base.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/op_retry_config_parser.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/op_retry_host_controller.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/op_retry_manager.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/op_retry_agent.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/op_retry_server.cc
)

if(TARGET hcomm_coll_comm_obj)
    target_sources(hcomm_coll_comm_obj PRIVATE
        ${src_list}
    )
    target_include_directories(hcomm_coll_comm_obj PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${HCOMM_DIR}/src/base_comm/resources/endpoint_pairs/channels
        ${HCOMM_DIR}/src/base_comm/primitives/api_c_adpt
        ${HCOMM_DIR}/src/base_comm/primitives/api_c_adpt/nic_plugin
    )
endif()