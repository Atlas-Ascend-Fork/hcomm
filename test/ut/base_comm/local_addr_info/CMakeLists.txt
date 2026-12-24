# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

set(hccl_utest_topoaddrinfo_list
    main.cc
    ut_eid.cc
    ut_npu_nic_affinity.cc
    ut_topoaddrinfo.cc
    ${HCCL_CODE_ROOT}/src/base_comm/local_addr_info/eid_util.c
    ${HCCL_CODE_ROOT}/src/base_comm/local_addr_info/hal.c
    ${HCCL_CODE_ROOT}/src/base_comm/local_addr_info/product_card.c
    ${HCCL_CODE_ROOT}/src/base_comm/local_addr_info/product_server.c
    ${HCCL_CODE_ROOT}/src/base_comm/local_addr_info/product_pod.c
    ${HCCL_CODE_ROOT}/src/base_comm/local_addr_info/rank_info_types.c
    ${HCCL_CODE_ROOT}/src/base_comm/local_addr_info/topo_addr_info.c
    ${HCCL_CODE_ROOT}/src/base_comm/local_addr_info/topo.c
    ${HCCL_CODE_ROOT}/src/base_comm/local_addr_info/topo_addr_info_log.c
    ${HCCL_CODE_ROOT}/src/base_comm/local_addr_info/xml_parser.c
    ${HCCL_CODE_ROOT}/src/base_comm/local_addr_info/npu_nic_affinity.c
)

add_executable(hccl_utest_topoaddrinfo ${hccl_utest_topoaddrinfo_list})

target_include_directories(hccl_utest_topoaddrinfo PRIVATE
    ${UT_COMMON_INCLUDE_LIST}
    ${HCCL_CODE_ROOT}/src/base_comm/local_addr_info
    ${HCCL_CODE_ROOT}/src/base_comm/inc/local_addr_info
)

target_compile_definitions(hccl_utest_topoaddrinfo PRIVATE
    _GLIBCXX_USE_CXX11_ABI=0
    HALF_T=float
    google=ascend_private
    OPEN_HCCL_TEST
    OPEN_BUILD_PROJECT
)

target_compile_options(hccl_utest_topoaddrinfo PRIVATE
    -U_FORTIFY_SOURCE
    -fno-var-tracking-assignments
    -Os
    -O0 -g --coverage -fprofile-arcs -ftest-coverage -fno-access-control
    $<$<STREQUAL:${ENABLE_ASAN},true>:-fsanitize=address -fsanitize-recover=address,all -fno-omit-frame-pointer>
)


# 覆盖路径宏，使测试在 /tmp 下构造假文件系统（HCA 枚举由 mock libibverbs 提供设备名）
target_compile_definitions(hccl_utest_topoaddrinfo PRIVATE
    XML_PATH="/tmp/ut_virtualTopology.xml"
    XML_ETC_PATH="/tmp/ut_virtualTopology_etc.xml"
    HCA_PORTS_PATH_TEMPLATE="/tmp/ut_hca/%s/ports"
    HCA_NET_PATH_TEMPLATE="/tmp/ut_hca/%s/device/net"
    NET_CLASS_PATH_TEMPLATE="/tmp/ut_sysfs/net/%s"
    NETDEV_IB_PATH_TEMPLATE="/tmp/ut_sysfs/net/%s/device/infiniband"
)

# 拦截 getifaddrs/freeifaddrs，返回假网络接口数据
# 拦截 sprintf_s, 打桩返回值
# 拦截 stat/fopen/fstat/fread/fclose，隔离 /etc/hccl_rootinfo.json，使 TopoAddrInfoGetSize 与 PassThrough 均走 mock 路径
target_link_options(hccl_utest_topoaddrinfo PRIVATE
    -Wl,--wrap=getifaddrs,--wrap=freeifaddrs,--wrap=sprintf_s
    -Wl,--wrap=stat,--wrap=fopen,--wrap=fstat,--wrap=fread,--wrap=fclose
)

target_link_libraries(hccl_utest_topoaddrinfo PRIVATE
    $<BUILD_INTERFACE:intf_llt_pub>
    $<$<STREQUAL:${ENABLE_ASAN},true>:-fsanitize=address>
    -pthread
    hccl_llt
    -Wl,--whole-archive
    -Wl,--no-whole-archive
    -lgcov
    -lrt
    -ldl
)

add_dependencies(hccl_utest_topoaddrinfo hccl_llt)
enable_testing()
add_test(NAME hccl_utest_topoaddrinfo COMMAND hccl_utest_topoaddrinfo)
