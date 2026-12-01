# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# 插件目标(checker/runner/ccu_executor)真实依赖 hcomm 仓 ccu_microcode_v1.h;
# 撤销全局下发的 HCCLVM_LEVEL1_ONLY, 使 sim_binary_data_type_pub.h 在本目录
# 走真头分支, 避免与真头同 TU 引入时 CcuInstr 重定义。插件自身不使用该宏。
if(BUILD_LEVEL1_ONLY)
    remove_definitions(-DHCCLVM_LEVEL1_ONLY)
endif()

# 插件对 hcomm 仓的全部依赖收敛于 ccu_microcode_v1.h 一个自包含头:
# hcomm 仓可用时优先使用仓内最新头, 否则回退到 plugin_common 的 vendor 副本
# (副本拷贝自 hcomm 仓 747fcb644@2026-10-16, 上游格式变更后需重新拷贝对账)
if(DEFINED HCOMM_CODE_ROOT)
    set(HCCLVM_CCU_MICROCODE_DIR ${HCOMM_CODE_ROOT}/src/base_comm/resources/ccu/ccu_microcode)
else()
    set(HCCLVM_CCU_MICROCODE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/plugin_common)
endif()
message(STATUS "CCU microcode dir: ${HCCLVM_CCU_MICROCODE_DIR}")

add_subdirectory(runner)
add_subdirectory(checker)

#install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/checker"
#    DESTINATION "plugin/validate"
#    # 文件的权限 (755)
#    FILE_PERMISSIONS
#        OWNER_READ OWNER_WRITE OWNER_EXECUTE
#        GROUP_READ GROUP_EXECUTE
#        WORLD_READ WORLD_EXECUTE
#    # 目录的权限 (755)
#    DIRECTORY_PERMISSIONS
#        OWNER_READ OWNER_WRITE OWNER_EXECUTE
#        GROUP_READ GROUP_EXECUTE
#        WORLD_READ WORLD_EXECUTE
#)

install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/insight"
    DESTINATION "plugin/visualization"
    # 文件的权限 (755)
    FILE_PERMISSIONS
        OWNER_READ OWNER_WRITE OWNER_EXECUTE
        GROUP_READ GROUP_EXECUTE
        WORLD_READ WORLD_EXECUTE
    # 目录的权限 (755)
    DIRECTORY_PERMISSIONS
        OWNER_READ OWNER_WRITE OWNER_EXECUTE
        GROUP_READ GROUP_EXECUTE
        WORLD_READ WORLD_EXECUTE
    PATTERN "frontend" EXCLUDE
    PATTERN "frontend_v3" EXCLUDE
)

# estimate 性能仿真插件 (设计文档 docs/light_performance 3.4 节):
# 插件目录即 light_performance 包目录 (plugin/light_performance), manifest.json 与
# main.py (一次性执行入口, 宿主 `hccl-vm plugin run @estimate` 触发) 均在包目录内,
# 整目录安装即可; 仿真参数 (notify 时延/带宽/利用率标定, 单位 us/GBps) 唯一权威
# 为 config/device/*.yaml 的 bandwidth 段 (根 CMakeLists 安装, 设计文档 7.2 节),
# 插件经 device_spec.py 自动定位加载, 包内不再携带缺省配置 JSON;
# 排除运行期产物 __pycache__ 与 data/
install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/light_performance"
    DESTINATION "plugin"
    FILE_PERMISSIONS
        OWNER_READ OWNER_WRITE
        GROUP_READ
        WORLD_READ
    DIRECTORY_PERMISSIONS
        OWNER_READ OWNER_WRITE OWNER_EXECUTE
        GROUP_READ GROUP_EXECUTE
        WORLD_READ WORLD_EXECUTE
    PATTERN "__pycache__" EXCLUDE
    PATTERN "data" EXCLUDE
)
