# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# Level3: 驱动/HAL接口劫持（libascend_hal.so）
# 假 libascend_hal.so（方案①：替代 dlopen 劫持）
# 以与真实库完全相同的 SONAME "libascend_hal.so" 暴露全部 HAL 桩符号。
# 消费方两种加载方式统一命中本假库：
#   - 编译时 DT_NEEDED(libhcomm.so 等): ld.so 启动时按 LD_LIBRARY_PATH 搜索, 假库目录 prepend 最先命中;
#   - 运行时 dlopen("libascend_hal.so"): 同一搜索算法, 句柄内 dlsym 天然落在假库符号上,
#     不再旁路 LD_PRELOAD(原 dlopen 劫持要解决的根因就此消除)。
# 本假库对 runtime_state/store/log 等单例符号(GetCurServerId/DeviceMemoryManager/DlogRecord...)
# 保持未定义引用(-z nodefs), 运行时经全局符号查找解析到 LD_PRELOAD 的 level2 导出,
# 与 level2 共享同一套状态单例, 避免两份静态库造成状态割裂。
# SONAME 必须无版本后缀(DT_NEEDED 记录裸字符串), 真实库无符号版本节点, 无需 version script。
add_library(ascend_hal SHARED ${CMAKE_CURRENT_SOURCE_DIR}/ascend_hal_stub.cc)
set_target_properties(ascend_hal PROPERTIES
    # 产物名 libascend_hal.so; LIBRARY_OUTPUT_NAME 去 lib 前缀由 CMake 自动处理, 这里仅需 basename "ascend_hal"
    OUTPUT_NAME "ascend_hal"
    NO_SONAME OFF
    LINK_FLAGS "-Wl,-soname,libascend_hal.so -Wl,-z,nodefs"
)
target_include_directories(ascend_hal PRIVATE ${PROXY_INC_DIRS})
target_compile_options(ascend_hal PRIVATE ${PROXY_COMPILE_OPTS})
target_link_libraries(ascend_hal PRIVATE dl rt)
install(TARGETS ascend_hal
    DESTINATION "lib/${CMAKE_SYSTEM_PROCESSOR}/stub"
    PERMISSIONS
        OWNER_READ OWNER_WRITE OWNER_EXECUTE
        GROUP_READ GROUP_EXECUTE
        WORLD_READ WORLD_EXECUTE
)
