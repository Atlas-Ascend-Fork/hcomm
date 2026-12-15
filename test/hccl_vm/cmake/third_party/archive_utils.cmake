# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# 公共归档解压工具：兼容 CMake < 3.18（file(ARCHIVE_EXTRACT) 自 3.18 引入）。
# 基于 cmake -E tar（CMake 内置 libarchive，自动识别 zip/tar.gz），零外部依赖。
function(hcclvm_archive_extract)
    cmake_parse_arguments(_ae "" "ARCHIVE;DESTINATION" "" ${ARGN})
    if(NOT _ae_ARCHIVE)
        message(FATAL_ERROR "[ThirdParty] hcclvm_archive_extract requires ARCHIVE")
    endif()
    if(NOT _ae_DESTINATION)
        message(FATAL_ERROR "[ThirdParty] hcclvm_archive_extract requires DESTINATION")
    endif()
    get_filename_component(_archive_abs "${_ae_ARCHIVE}" ABSOLUTE)
    if(NOT EXISTS "${_archive_abs}")
        message(FATAL_ERROR "[ThirdParty] archive not found: ${_archive_abs}")
    endif()
    file(MAKE_DIRECTORY "${_ae_DESTINATION}")

    if("${_archive_abs}" MATCHES "\\.zip$")
        set(_tar_flags xf)
    else()
        set(_tar_flags xzf)
    endif()

    execute_process(
        COMMAND ${CMAKE_COMMAND} -E chdir "${_ae_DESTINATION}"
                ${CMAKE_COMMAND} -E tar ${_tar_flags} "${_archive_abs}"
        RESULT_VARIABLE _extract_rc
    )
    if(NOT _extract_rc EQUAL 0)
        message(FATAL_ERROR
            "[ThirdParty] Failed to extract archive '${_archive_abs}' into "
            "'${_ae_DESTINATION}' (cmake -E tar exited with ${_extract_rc}).")
    endif()
endfunction()

# 公共下载工具：统一企业网下载策略，所有三方依赖归档/源文件下载必须经此函数。
#   1) TLS_VERIFY OFF：企业网 MITM 代理下不校验证书（与 wget --no-check-certificate 对齐）；
#   2) .part 临时落盘 + 成功后原子改名：下载中断不会留下"看似存在"的正式缓存文件；
#   3) 缓存命中强制 SHA256 复核：部分下载/损坏残留直接删除重下，杜绝存在性误判；
#   4) 失败自动重试（默认 3 次）：网络抖动一次不再直接 FATAL。
function(hcclvm_download_verified)
    cmake_parse_arguments(_dv "" "URL;DEST;SHA256;TIMEOUT;RETRIES;LABEL" "" ${ARGN})
    if(NOT _dv_URL)
        message(FATAL_ERROR "[ThirdParty] hcclvm_download_verified requires URL")
    endif()
    if(NOT _dv_DEST)
        message(FATAL_ERROR "[ThirdParty] hcclvm_download_verified requires DEST")
    endif()
    if(NOT _dv_SHA256)
        message(FATAL_ERROR "[ThirdParty] hcclvm_download_verified requires SHA256")
    endif()
    if(NOT _dv_TIMEOUT)
        set(_dv_TIMEOUT 600)
    endif()
    if(NOT _dv_RETRIES)
        set(_dv_RETRIES 3)
    endif()
    if(NOT _dv_LABEL)
        set(_dv_LABEL "archive")
    endif()

    if(IS_DIRECTORY "${_dv_DEST}")
        message(WARNING "[ThirdParty] ${_dv_LABEL}: cached path is a directory, discarding: ${_dv_DEST}")
        file(REMOVE_RECURSE "${_dv_DEST}")
    endif()
    if(EXISTS "${_dv_DEST}")
        file(SHA256 "${_dv_DEST}" _dv_cached_sha)
        if("${_dv_cached_sha}" STREQUAL "${_dv_SHA256}")
            message(STATUS "[ThirdParty] ${_dv_LABEL}: found valid local archive: ${_dv_DEST}")
            return()
        endif()
        message(STATUS "[ThirdParty] ${_dv_LABEL}: local archive incomplete/corrupted (SHA256 mismatch), re-downloading: ${_dv_DEST}")
        file(REMOVE "${_dv_DEST}")
    endif()

    set(_dv_part "${_dv_DEST}.part")
    set(_dv_attempt 0)
    while(_dv_attempt LESS _dv_RETRIES)
        math(EXPR _dv_attempt "${_dv_attempt} + 1")
        message(STATUS "[ThirdParty] ${_dv_LABEL}: downloading (attempt ${_dv_attempt}/${_dv_RETRIES}) from ${_dv_URL}")
        file(REMOVE "${_dv_part}")
        # 不用 EXPECTED_HASH：下载失败时 file(DOWNLOAD) 会直接抛致命错误而不返回
        # STATUS，重试逻辑无法生效；改为下载后手动比对，连接失败与哈希不符都可重试。
        file(DOWNLOAD
            ${_dv_URL}
            ${_dv_part}
            STATUS _dv_status
            TIMEOUT ${_dv_TIMEOUT}
            TLS_VERIFY OFF
        )
        list(GET _dv_status 0 _dv_code)
        if(_dv_code EQUAL 0)
            file(SHA256 "${_dv_part}" _dv_part_sha)
            if("${_dv_part_sha}" STREQUAL "${_dv_SHA256}")
                file(RENAME "${_dv_part}" "${_dv_DEST}")
                message(STATUS "[ThirdParty] ${_dv_LABEL}: archive saved to ${_dv_DEST}")
                return()
            endif()
            message(WARNING "[ThirdParty] ${_dv_LABEL}: downloaded file SHA256 mismatch (got ${_dv_part_sha})")
        else()
            message(WARNING "[ThirdParty] ${_dv_LABEL}: download attempt ${_dv_attempt} failed (${_dv_status})")
        endif()
        if(NOT _dv_attempt EQUAL _dv_RETRIES)
            # -E sleep 需 CMake 3.19+；更低版本静默跳过重试间隔，不影响重试本身
            execute_process(COMMAND ${CMAKE_COMMAND} -E sleep 2 ERROR_QUIET)
        endif()
    endwhile()

    file(REMOVE "${_dv_part}")
    message(FATAL_ERROR
        "[ThirdParty] Failed to download ${_dv_LABEL} after ${_dv_RETRIES} attempts.\n"
        "URL: ${_dv_URL}\n"
        "Expected SHA256: ${_dv_SHA256}\n"
        "You can manually download and place the file at: ${_dv_DEST}")
endfunction()
