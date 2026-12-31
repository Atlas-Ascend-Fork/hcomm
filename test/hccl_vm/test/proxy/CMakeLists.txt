# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

cmake_minimum_required(VERSION 3.14)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED True)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -pthread -D_GLIBCXX_USE_CXX11_ABI=0")

include_directories(
    ${CMAKE_SOURCE_DIR}/src/proxy/common
    ${CMAKE_SOURCE_DIR}/src
    ${CMAKE_SOURCE_DIR}/src/proxy
    ${CMAKE_SOURCE_DIR}/src/common
    ${CMAKE_SOURCE_DIR}/src/store
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/include/store
    ${CMAKE_SOURCE_DIR}/include/hccl
    ${CMAKE_SOURCE_DIR}/src/plugin/checker/header/external
    ${YAMLCPP_INCLUDE_DIR}
    ${CMAKE_SOURCE_DIR}/third_party/nlohmann_json
    # From level1 library includes
    ${ASCEND_CANN_PACKAGE_PATH}/pkg_inc
    ${ASCEND_CANN_PACKAGE_PATH}/pkg_inc/base
    ${ASCEND_CANN_PACKAGE_PATH}/pkg_inc/runtime
    ${ASCEND_CANN_PACKAGE_PATH}/include
    ${ASCEND_CANN_PACKAGE_PATH}/include/hccl
    ${ASCEND_CANN_PACKAGE_PATH}/${CANN_ARCH_DIR}/include
    ${ASCEND_CANN_PACKAGE_PATH}/${CANN_ARCH_DIR}/asc/include/adv_api
    ${HCOMM_CODE_ROOT}/test/ut/depends/include
    ${HCOMM_CODE_ROOT}/include
    ${HCOMM_CODE_ROOT}/include/hccl
    ${HCOMM_CODE_ROOT}/pkg_inc
    ${HCOMM_CODE_ROOT}/pkg_inc/hccl
    ${HCOMM_CODE_ROOT}/src/pub_inc
    ${HCOMM_CODE_ROOT}/src/framework/communicator/impl/independent_op/rank_graph
    ${HCOMM_CODE_ROOT}/src/framework/inc
    ${HCOMM_CODE_ROOT}/src/base_comm/resources/ccu/ccu_microcode
    ${HCOMM_CODE_ROOT}/src/base_comm/resources/ccu/pub_inc
    ${CMAKE_SOURCE_DIR}/include
    ${HCOMM_CODE_ROOT}/test/ut/depends/pkg_inc/profiling
    ${HCOMM_CODE_ROOT}/test/ut/depends/pkg_inc/aicpu/tsd
    ${HCOMM_CODE_ROOT}/test/ut/depends/pkg_inc/aicpu
    ${ASCEND_CANN_PACKAGE_PATH}/${CANN_ARCH_DIR}/pkg_inc/profiling
    ${HCOMM_CODE_ROOT}/src/platform/hccp/inc/network
    ${HCOMM_CODE_ROOT}/src/legacy/common
    ${ASCEND_CANN_PACKAGE_PATH}/include
    ${ASCEND_CANN_PACKAGE_PATH}/${CANN_ARCH_DIR}/pkg_inc/hccl

    ${HCOMM_CODE_ROOT}/src/base_comm/inc
    ${HCOMM_CODE_ROOT}/src/base_comm/resources/hccp
    ${HCOMM_CODE_ROOT}/src/base_comm/resources/hccp/inc
    ${HCOMM_CODE_ROOT}/src/base_comm/resources/hccp/inc/network
    ${HCOMM_CODE_ROOT}/src/base_comm/resources/hccp/external_depends/ccu
    ${HCOMM_CODE_ROOT}/src/legacy/ascend910/pub_inc
)

link_libraries(
    gtest
    stat
    log
    -Wl,--start-group
    store
    runtime_state
    operation_data
    -Wl,--end-group
    dl
    rt
)

# test_hccl_proxy_common
add_executable(test_hccl_proxy_common hccl_proxy_common_test.cc)
target_sources(test_hccl_proxy_common PRIVATE
    ${CMAKE_SOURCE_DIR}/src/proxy/common/hccl_proxy_common.cc
)
set_target_properties(test_hccl_proxy_common PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/output/bin"
)
target_link_libraries(test_hccl_proxy_common gtest_main)

# RecordOpDbInfo is included directly; discard unrelated operator entry points
# and mock its dependencies instead of linking the simulator storage/runtime.
add_executable(test_hccl_op_stub hccl_op_stub_test.cc)
set_target_properties(test_hccl_op_stub PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/output/bin"
    LINK_LIBRARIES "gtest_main;gtest;log;dl"
)
target_compile_options(test_hccl_op_stub PRIVATE -ffunction-sections -fdata-sections)
target_link_options(test_hccl_op_stub PRIVATE -Wl,--gc-sections -Wl,--wrap=dlsym)
add_test(NAME test_hccl_op_stub COMMAND test_hccl_op_stub)

# test_hccl_inner_stub
add_executable(test_hccl_inner_stub hccl_inner_stub_test.cc)
target_sources(test_hccl_inner_stub PRIVATE
    ${CMAKE_SOURCE_DIR}/src/proxy/level2/hccl_inner_stub.cc
)
set_target_properties(test_hccl_inner_stub PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/output/bin"
)
target_link_libraries(test_hccl_inner_stub gtest_main)

# test_tsd_client_stub
add_executable(test_tsd_client_stub tsd_client_stub_test.cc)
target_sources(test_tsd_client_stub PRIVATE
    ${CMAKE_SOURCE_DIR}/src/proxy/level2/tsd_client_stub.cc
)
set_target_properties(test_tsd_client_stub PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/output/bin"
)
target_link_libraries(test_tsd_client_stub gtest_main)

# test_scatter_stub
add_executable(test_scatter_stub scatter_stub_test.cc)
target_sources(test_scatter_stub PRIVATE
    ${CMAKE_SOURCE_DIR}/src/proxy/level2/scatter_stub.cc
)
set_target_properties(test_scatter_stub PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/output/bin"
)
target_link_libraries(test_scatter_stub gtest_main)

# test_log_stub
add_executable(test_log_stub log_stub_test.cc)
target_sources(test_log_stub PRIVATE
    ${CMAKE_SOURCE_DIR}/src/proxy/level2/log_stub.cc
)
set_target_properties(test_log_stub PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/output/bin"
)
target_link_libraries(test_log_stub gtest_main)

# test_aprofiling_stub
add_executable(test_aprofiling_stub aprofiling_stub_test.cc)
target_sources(test_aprofiling_stub PRIVATE
    ${CMAKE_SOURCE_DIR}/src/proxy/level2/aprofiling_stub.cc
)
set_target_properties(test_aprofiling_stub PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/output/bin"
)
target_link_libraries(test_aprofiling_stub gtest_main)

# test_aclrt_stub
add_executable(test_aclrt_stub aclrt_stub_test.cc)
target_sources(test_aclrt_stub PRIVATE
    ${CMAKE_SOURCE_DIR}/src/proxy/level2/aclrt_stub.cc
)
set_target_properties(test_aclrt_stub PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/output/bin"
)
target_link_libraries(test_aclrt_stub gtest_main)

add_executable(test_hccl_comm_stub hccl_comm_stub_test.cc)
target_sources(test_hccl_comm_stub PRIVATE
    ${CMAKE_SOURCE_DIR}/src/proxy/level0/hccl_comm_stub.cc
    ${CMAKE_SOURCE_DIR}/src/proxy/common/hccl_proxy_common.cc
    ${CMAKE_SOURCE_DIR}/src/proxy/level1/level1_proxy_common.cc
)
target_include_directories(test_hccl_comm_stub PRIVATE
    ${CMAKE_SOURCE_DIR}/src/proxy/level1
)
set_target_properties(test_hccl_comm_stub PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/output/bin"
)
target_link_libraries(test_hccl_comm_stub gtest_main
    ${ASCEND_CANN_PACKAGE_PATH}/${CANN_ARCH_DIR}/lib64/libc_sec.a
)
target_link_options(test_hccl_comm_stub PRIVATE
    -Wl,--unresolved-symbols=ignore-in-object-files
)

# test_rank_table_getlinks —— RankTable::GetLinks/GetCommLinks 同实例约束回归单测
# （跨实例返回空 / 同实例非空 / layer2 跨 server 非空 / 错误码不变）。
# 直接编入 level1_proxy_common.cc，fixture 为 data/getlinks 下的真实 2-superpod ranktable+topo。
add_executable(test_rank_table_getlinks rank_table_getlinks_test.cc)
target_sources(test_rank_table_getlinks PRIVATE
    ${CMAKE_SOURCE_DIR}/src/proxy/common/hccl_proxy_common.cc
    ${CMAKE_SOURCE_DIR}/src/proxy/level1/level1_proxy_common.cc
)
target_include_directories(test_rank_table_getlinks PRIVATE
    ${CMAKE_SOURCE_DIR}/src/proxy/level1
)
target_compile_definitions(test_rank_table_getlinks PRIVATE
    GETLINKS_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data/getlinks"
)
set_target_properties(test_rank_table_getlinks PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/output/bin"
)
target_link_libraries(test_rank_table_getlinks gtest_main
    ${ASCEND_CANN_PACKAGE_PATH}/${CANN_ARCH_DIR}/lib64/libc_sec.a
)
target_link_options(test_rank_table_getlinks PRIVATE
    -Wl,--unresolved-symbols=ignore-in-object-files
)
add_test(NAME test_rank_table_getlinks COMMAND test_rank_table_getlinks)

# test_level1_comm_domain_manage_stub —— level1 通信域管理桩（HcclConfigGetInfo 配置查询项）单测
add_executable(test_level1_comm_domain_manage_stub level1_comm_domain_manage_stub_test.cc)
target_sources(test_level1_comm_domain_manage_stub PRIVATE
    ${CMAKE_SOURCE_DIR}/src/proxy/level1/comm_domain_manage_stub.cc
)
target_include_directories(test_level1_comm_domain_manage_stub PRIVATE
    ${CMAKE_SOURCE_DIR}/src/proxy/level1
)
set_target_properties(test_level1_comm_domain_manage_stub PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/output/bin"
)
target_link_libraries(test_level1_comm_domain_manage_stub gtest_main)
target_link_options(test_level1_comm_domain_manage_stub PRIVATE
    -Wl,--unresolved-symbols=ignore-in-object-files
)

# test_ccu_control_stub —— 通信域自有 CCU 实例与 Assigned 实例的隔离语义单测
add_executable(test_ccu_control_stub ccu_control_stub_test.cc)
target_sources(test_ccu_control_stub PRIVATE
    ${CMAKE_SOURCE_DIR}/src/proxy/level0/hccl_comm_stub.cc
    ${CMAKE_SOURCE_DIR}/src/proxy/common/hccl_proxy_common.cc
    ${CMAKE_SOURCE_DIR}/src/proxy/level1/level1_proxy_common.cc
    ${CMAKE_SOURCE_DIR}/src/proxy/level1/ccu/ccu_control_stub.cc
    ${CMAKE_SOURCE_DIR}/src/proxy/level1/ccu/ccu_resource_stub.cc
    ${CMAKE_SOURCE_DIR}/src/proxy/level1/ccu/ccu_level1_res.cc
)
target_include_directories(test_ccu_control_stub PRIVATE
    ${CMAKE_SOURCE_DIR}/src/proxy/level1
    ${CMAKE_SOURCE_DIR}/src/proxy/level1/ccu
    ${CMAKE_SOURCE_DIR}/test/simulation/sqlite
    ${ASCEND_CANN_PACKAGE_PATH}/include/hcomm/ccu
)
set_target_properties(test_ccu_control_stub PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/output/bin"
)
target_compile_options(test_ccu_control_stub PRIVATE -ffunction-sections -fdata-sections)
target_link_libraries(test_ccu_control_stub PRIVATE
    gtest_main
    common
    runtime_state
    operation_data
    simulator_storage
    storage
    log
    ${ASCEND_CANN_PACKAGE_PATH}/${CANN_ARCH_DIR}/lib64/libc_sec.a
)
target_link_options(test_ccu_control_stub PRIVATE
    -Wl,--gc-sections
    -Wl,--unresolved-symbols=ignore-in-object-files
)
add_test(NAME ccu_control_stub COMMAND test_ccu_control_stub)

add_executable(test_ai_core_stub ai_core_stub_test.cc)
target_sources(test_ai_core_stub PRIVATE
    ${CMAKE_SOURCE_DIR}/src/proxy/level2/aiv_kernel/aiv_mode_stub/ai_core_stub.cc
    ${CMAKE_SOURCE_DIR}/src/proxy/level2/aiv_kernel/aiv_mode_stub/aiv_task.cc
    ${CMAKE_SOURCE_DIR}/src/proxy/level2/aiv_kernel/ascendc_stub/ascendc_base_stub.cc
)
target_include_directories(test_ai_core_stub PRIVATE
    ${CMAKE_SOURCE_DIR}/src/proxy/level2/aiv_kernel/aiv_mode_stub
    ${CMAKE_SOURCE_DIR}/src/proxy/level2/aiv_kernel/ascendc_stub
)
set_target_properties(test_ai_core_stub PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/output/bin"
)
target_link_libraries(test_ai_core_stub gtest_main)
if(TARGET hccl_aiv_kernel_base)
    target_compile_definitions(test_ai_core_stub PRIVATE HCCL_VM_TEST_AIV_KERNEL)
    target_sources(test_ai_core_stub PRIVATE aiv_urma_comm_base_test.cc)
    target_include_directories(test_ai_core_stub BEFORE PRIVATE
        $<TARGET_PROPERTY:hccl_aiv_kernel_base,INCLUDE_DIRECTORIES>
        $<TARGET_PROPERTY:hccl_aiv_all_gather_op,INCLUDE_DIRECTORIES>
        $<TARGET_PROPERTY:hccl_aiv_all_to_all_op,INCLUDE_DIRECTORIES>
    )
endif()

# test_negotiation_stub —— CCU 协商/回退接口 level0 短路桩单测
add_executable(test_negotiation_stub negotiation_stub_test.cc)
target_sources(test_negotiation_stub PRIVATE
    ${CMAKE_SOURCE_DIR}/src/proxy/level0/negotiation_stub.cc
)
set_target_properties(test_negotiation_stub PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/output/bin"
)
target_link_libraries(test_negotiation_stub gtest_main)

# test_level1_other_stub —— level1 杂项桩（含 HcclAicpuKernelLaunch）单测
add_executable(test_level1_other_stub level1_other_stub_test.cc)
target_sources(test_level1_other_stub PRIVATE
    ${CMAKE_SOURCE_DIR}/src/proxy/level1/level1_other_stub.cc
)
target_include_directories(test_level1_other_stub PRIVATE
    ${CMAKE_SOURCE_DIR}/src/proxy/level1
)
set_target_properties(test_level1_other_stub PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/output/bin"
)
target_link_libraries(test_level1_other_stub gtest_main)
target_link_options(test_level1_other_stub PRIVATE
    -Wl,--unresolved-symbols=ignore-in-object-files
)

# test_sim_sub_process_manager —— AICPU device 子进程 QEMU 启动配置合同
# （HCCL_VM_QEMU_PATH/HCCL_VM_QEMU_TB_SIZE：路径校验、TB 解析与十进制重序列化、
#  argv 顺序、PATH 同名不抢先、既有环境继承、READY 协议）。
# 自定义 main：InstallPath 首次解析即缓存安装根，夹具目录/固定环境须在用例前就绪。
add_executable(test_sim_sub_process_manager sim_sub_process_manager_test.cc)
target_sources(test_sim_sub_process_manager PRIVATE
    ${CMAKE_SOURCE_DIR}/src/common/sim_sub_process_manager.cc
    ${CMAKE_SOURCE_DIR}/src/common/sim_pipe_io.cc
    ${CMAKE_SOURCE_DIR}/src/utils/sim_common_api.cc
)
target_include_directories(test_sim_sub_process_manager PRIVATE
    ${CMAKE_SOURCE_DIR}/third_party
)
set_target_properties(test_sim_sub_process_manager PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/output/bin"
)

# test_aiv_host_args_abi —— AIV launch host 参数 ABI 镜像与防呆分派（header-only）：
# 锁死三种下发形态（内联 256 / 内联大表 768 / by-ptr 混合传参）的字节布局、
# 名称×大小分派矩阵（事故组合必须显式拒绝）与 by-ptr 四段表几何。
add_executable(test_aiv_host_args_abi aiv_host_args_abi_test.cc)
set_target_properties(test_aiv_host_args_abi PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/output/bin"
)
target_link_libraries(test_aiv_host_args_abi gtest_main)
add_test(NAME test_aiv_host_args_abi COMMAND test_aiv_host_args_abi)

# 引擎专属测试子目录（test/proxy/<模块名>/）：模块存在才接入
#（sqlite 的真实文件 fixture 用例与 mariadb 的 hccp_rmem endpoint_id 回环用例）。
include(${CMAKE_SOURCE_DIR}/src/storage_backends/CMakeLists.txt)
hcclvm_storage_backends_add_test_dir(${CMAKE_CURRENT_SOURCE_DIR})
