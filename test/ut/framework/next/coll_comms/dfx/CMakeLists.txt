# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

set(src_to_test_list
    main.cc
    hccl_api_base_test.cc
    # ut_HcommCcuProfiling_test.cc
    ut_HcommAivProfiling_test.cc
    ut_ccu_task_exception_decode_test.cc
    ut_hcclCommTaskExceptionLite.cc
    ut_dpuTaskException.cc
    ut_ndaTaskException.cc
    ut_dpu_taskexp_dev_mem_registry.cc
    ut_cluster_monitor.cc
    ut_stuck_detect_counter_test.cc
    ut_ccuTaskexception_test.cc
    ut_ccuTaskException_InitChannelMap_test.cc
    ut_ccuTaskException_GetChannelByHandle_test.cc
    ut_ccuTaskException_LoopGroup_test.cc
    ut_ccuTaskException_halfRtt_test.cc
    ut_GenerateTaskErrMsg_GetTaskParam_test.cc
    ut_hcclCommDfx.cc
    ut_hcclCommProfiling_test.cc
    ut_dfx_profiling_handler_lite.cc
    ut_dfx_profiling_reporter_lite.cc
    ut_dfx_profiling_command_handle_lite.cc
    ut_aicpu_op_retry_fsm.cc
    ut_op_retry_config.cc
    ut_op_retry_lite_state.cc
    ut_op_retry_state_factory.cc
    ut_op_retry_state_machine.cc
    detect_connection_anomalies/ut_detect_connection_anomalies.cc
    ut_socket_block_io.cc
    ${HCCL_CODE_ROOT}/src/coll_communicator_mgr/dfx/detect_connection_anomalies/detect_connection_anomalies.cc
    ${HCCL_CODE_ROOT}/src/legacy/ascend950/unified_platform/external_system/orion_adapter_hccp.cc
    ${HCCL_CODE_ROOT}/src/legacy/ascend950/unified_platform/resource/socket/socket.cc
    ${HCCL_CODE_ROOT}/test/legacy/ut/unified_platform/external_system/system/hccp_stub_ut.cc
)

add_executable(hccl_utest_test_dfx_resource ${src_to_test_list})

set_source_files_properties(
    ${HCCL_CODE_ROOT}/src/legacy/ascend950/unified_platform/external_system/orion_adapter_hccp.cc
    ${HCCL_CODE_ROOT}/src/legacy/ascend950/unified_platform/resource/socket/socket.cc
    ${HCCL_CODE_ROOT}/test/legacy/ut/unified_platform/external_system/system/hccp_stub_ut.cc
    PROPERTIES COMPILE_OPTIONS "-fvisibility=hidden"
)

# DCA 头文件与 UT_COMMON 中 ascend910 同名头冲突，BEFORE 保证解析到本模块头
target_include_directories(hccl_utest_test_dfx_resource BEFORE PRIVATE
    ${HCCL_CODE_ROOT}/src/coll_communicator_mgr/dfx/detect_connection_anomalies
)

#头文件搜索路径
target_include_directories(hccl_utest_test_dfx_resource PRIVATE
    ${UT_COMMON_INCLUDE_LIST}
    ${HCCL_CODE_ROOT}/external_depends/tsch
    ${HCCL_CODE_ROOT}/src/base_comm/resources/comm_engine_res/threads/cpu_thread
    ${HCCL_CODE_ROOT}/src/base_comm/dfx/aicpu/common
    ${HCCL_CODE_ROOT}/src/coll_communicator_mgr/communicator/device
    ${HCCL_CODE_ROOT}/src/coll_communicator_mgr/communicator/device/resource_mgr/local/my_rank/comm_engine_reses
    ${HCCL_CODE_ROOT}/src/coll_communicator_mgr/communicator/device/c_adpt
)
 
target_compile_definitions(hccl_utest_test_dfx_resource PRIVATE
    _GLIBCXX_USE_CXX11_ABI=0
    google=ascend_private
    -DOPEN_HCCL_TEST
    ORION_MODE
    OPEN_BUILD_PROJECT
)
 
target_compile_options(hccl_utest_test_dfx_resource PRIVATE
    -U_FORTIFY_SOURCE
    -fno-var-tracking-assignments
    -Os
    -O0 -g --coverage -fprofile-arcs -ftest-coverage -fno-access-control
    $<$<STREQUAL:${ENABLE_ASAN},true>:-fsanitize=address -fsanitize-recover=address,all -fno-omit-frame-pointer>
)

target_link_libraries(hccl_utest_test_dfx_resource PRIVATE
    $<BUILD_INTERFACE:intf_llt_pub>
    $<BUILD_INTERFACE:rdma_core_headers>
    $<$<STREQUAL:${ENABLE_ASAN},true>:-fsanitize=address>
    -pthread
    hccl_llt
    -Wl,--whole-archive
    -Wl,--no-whole-archive
    -lgcov
    -lrt
    -ldl
)
add_dependencies(hccl_utest_test_dfx_resource hccl_llt)

# DfxProfilingReporter真实逻辑行为断言用例与hccl_llt内空桩互斥，独立目标链入真实源文件
set(dfx_reporter_src_to_test_list
    main.cc
    ut_dfx_profiling_handler_host.cc
    ${HCCL_CODE_ROOT}/src/coll_communicator_mgr/dfx/profiling/host/dfx_profiling_reporter.cc
    ${HCCL_CODE_ROOT}/src/legacy/ascend950/framework/dfx/common/mirror_task_manager.cc
    ${HCCL_CODE_ROOT}/src/legacy/ascend950/framework/dfx/common/task_info.cc
)

add_executable(hccl_utest_test_dfx_reporter ${dfx_reporter_src_to_test_list})

target_include_directories(hccl_utest_test_dfx_reporter PRIVATE
    ${UT_COMMON_INCLUDE_LIST}
    ${HCCL_CODE_ROOT}/external_depends/tsch
    ${HCCL_CODE_ROOT}/src/base_comm/dfx/aicpu/common
    ${HCCL_CODE_ROOT}/src/coll_communicator_mgr/communicator/device
    ${HCCL_CODE_ROOT}/src/coll_communicator_mgr/communicator/device/resource_mgr/local/my_rank/comm_engine_reses
    ${HCCL_CODE_ROOT}/src/coll_communicator_mgr/communicator/device/resource_mgr/remote
    ${HCCL_CODE_ROOT}/src/coll_communicator_mgr/communicator/device/c_adpt
)

target_compile_definitions(hccl_utest_test_dfx_reporter PRIVATE
    _GLIBCXX_USE_CXX11_ABI=0
    google=ascend_private
    -DOPEN_HCCL_TEST
    ORION_MODE
    OPEN_BUILD_PROJECT
)

target_compile_options(hccl_utest_test_dfx_reporter PRIVATE
    -U_FORTIFY_SOURCE
    -fno-var-tracking-assignments
    -Os
    -O0 -g --coverage -fprofile-arcs -ftest-coverage -fno-access-control
    $<$<STREQUAL:${ENABLE_ASAN},true>:-fsanitize=address -fsanitize-recover=address,all -fno-omit-frame-pointer>
)

target_link_libraries(hccl_utest_test_dfx_reporter PRIVATE
    $<BUILD_INTERFACE:intf_llt_pub>
    $<BUILD_INTERFACE:rdma_core_headers>
    $<$<STREQUAL:${ENABLE_ASAN},true>:-fsanitize=address>
    -pthread
    hccl_llt
    -lgcov
    -lrt
    -ldl
)
add_dependencies(hccl_utest_test_dfx_reporter hccl_llt)

enable_testing()
add_test(NAME hccl_utest_test_dfx_resource COMMAND hccl_utest_test_dfx_resource)
add_test(NAME hccl_utest_test_dfx_reporter COMMAND hccl_utest_test_dfx_reporter)
