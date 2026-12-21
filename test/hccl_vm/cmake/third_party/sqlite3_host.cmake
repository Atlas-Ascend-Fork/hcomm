# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# See the License in the specific file packaged with this Software for details.

# SQLite 后端模块的客户库依赖配方（Host 架构）。
# 源码缓存归属仓库根 third_party/（复用顶层 THRID_PARTY_DIR；下载产物
# 为全仓共享缓存，根 .gitignore 忽略）；
# device 子构建经 HCCLVM_SQLITE3_SOURCE_DIR 交接变量复用同一份源码缓存
#（二进制输出各自独立，见同目录 sqlite3_device.cmake）。
#
# 下载源：SQLite 官方站点为国外源，企业网/仅有 GitCode 权限的
# 环境不可达。这里改用 GitCode 托管的 OpenHarmony 官方三方仓
# openharmony/third_party_sqlite 中的 amalgamation 明文文件（sqlite3.c /
# sqlite3.h），按 blob SHA 固定内容，与仓库内其他三方依赖
# （CLI11/spdlog/yaml-cpp 等）使用同一 raw.gitcode.com 下载通道。
include_guard(GLOBAL)

include(${CMAKE_CURRENT_LIST_DIR}/archive_utils.cmake)

set(SQLITE3_VERSION "3.44.4")
set(SQLITE3_GITCODE_REPO "openharmony/third_party_sqlite")
# blob SHA 取自 GitCode contents API 的文件对象 SHA，固定内容、不受分支推进影响
set(SQLITE3_C_BLOB_SHA "533e64c92a75a380dd745df072d197a89537e19a")
set(SQLITE3_H_BLOB_SHA "e1cd74fdb64d6fba30fb2a3be2eae434ab6866c4")
set(SQLITE3_C_URL "https://raw.gitcode.com/${SQLITE3_GITCODE_REPO}/blobs/${SQLITE3_C_BLOB_SHA}/src/sqlite3.c")
set(SQLITE3_H_URL "https://raw.gitcode.com/${SQLITE3_GITCODE_REPO}/blobs/${SQLITE3_H_BLOB_SHA}/include/sqlite3.h")
set(SQLITE3_C_SHA256 "3bb8ed960c089d4c975ae4a5981d69d9f82f0c12a82d15f5e2ab17920aa75677")
set(SQLITE3_H_SHA256 "aacb7191dc67cf8356b07d64088c4ceb421543c5c275160b96cb20f459959e15")
set(SQLITE3_MODULE_THIRD_PARTY_DIR "${THRID_PARTY_DIR}")
set(SQLITE3_TARGET_DIR ${SQLITE3_MODULE_THIRD_PARTY_DIR}/sqlite)

message(STATUS "[StorageBackends:sqlite] SQLITE3_VERSION=${SQLITE3_VERSION}")
message(STATUS "[StorageBackends:sqlite] SQLITE3_URL=${SQLITE3_C_URL}")
message(STATUS "[StorageBackends:sqlite] SQLITE3_TARGET_DIR=${SQLITE3_TARGET_DIR}")

# 统一走 hcclvm_download_verified（TLS_VERIFY OFF、.part 原子落盘、失败重试）：
# 其缓存命中路径强制 SHA256 复核，旧版本升级后遗留的过期源码会被自动重下，
# 因此无需再做存在性判断；下载失败时函数内部 FATAL，产物校验一并省去。
file(MAKE_DIRECTORY ${SQLITE3_TARGET_DIR})
hcclvm_download_verified(
    URL "${SQLITE3_C_URL}"
    DEST "${SQLITE3_TARGET_DIR}/sqlite3.c"
    SHA256 "${SQLITE3_C_SHA256}"
    TIMEOUT 600
    LABEL "sqlite3.c"
)
hcclvm_download_verified(
    URL "${SQLITE3_H_URL}"
    DEST "${SQLITE3_TARGET_DIR}/sqlite3.h"
    SHA256 "${SQLITE3_H_SHA256}"
    TIMEOUT 600
    LABEL "sqlite3.h"
)
message(STATUS "[StorageBackends:sqlite] SQLite3 source ready in ${SQLITE3_TARGET_DIR}")

# 构建期应用 WAL-reset 竞态修复（详见同目录 sqlite3_walreset_fix.cmake）：
# GitCode 锁定源 3.44.4 不含官方 check-in 2af8439a0c。下载缓存保持原样
# （SHA256 复核会重下冲掉原地改动），补丁副本生成于构建目录供 host/device 共用。
include(${CMAKE_CURRENT_LIST_DIR}/sqlite3_walreset_fix.cmake)
set(SQLITE3_COMPILE_DIR "${CMAKE_BINARY_DIR}/third_party/sqlite3-walreset")
hcclvm_apply_sqlite_walreset_fix("${SQLITE3_TARGET_DIR}" "${SQLITE3_COMPILE_DIR}")
# 交接变量：device 子构建（ExternalProject 参数）由此取得同一份补丁后源码
set(HCCLVM_SQLITE3_SOURCE_DIR "${SQLITE3_COMPILE_DIR}")

# 源码就绪后再创建 target，避免引用尚未下载的源文件
# device 顶层配置只需源码缓存与交接变量，不建 host 架构 target（避免冗余编译）
if(NOT BUILD_DEVICE_ARM AND NOT TARGET sqlite3)
    add_library(sqlite3 STATIC ${SQLITE3_COMPILE_DIR}/sqlite3.c)
    target_include_directories(sqlite3 PUBLIC ${SQLITE3_COMPILE_DIR})
    set_target_properties(sqlite3 PROPERTIES
        POSITION_INDEPENDENT_CODE ON
        CXX_STANDARD 17
    )
    target_compile_options(sqlite3 PRIVATE
        -O2
        -DSQLITE_THREADSAFE=1
        -DSQLITE_OMIT_LOAD_EXTENSION
        -DSQLITE_DEFAULT_MEMSTATUS=0
        # WAL 缺省 synchronous=NORMAL：与引擎连接 PRAGMA（sqlite_engine.cc Open）一致，
        # 未显式设 PRAGMA 的连接不再静默继承 OFF（OFF 时掉电/回写错误可静默损坏库）
        -DSQLITE_DEFAULT_WAL_SYNCHRONOUS=1
        -DSQLITE_LIKE_DOESNT_MATCH_BLOBS
        -DSQLITE_OMIT_DEPRECATED
    )
endif()
