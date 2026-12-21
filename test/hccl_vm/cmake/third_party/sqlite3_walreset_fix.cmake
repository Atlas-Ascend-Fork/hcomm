# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# 构建期向 GitCode 锁定的 SQLite 3.44.4 源码回移官方 WAL-reset 竞态修复
# (wal.html#walresetbug, check-in 2af8439a0c, 随 3.44.6 发布; 官方 3.51.3 修复)。
# 该竞态导致 checkpoint 跳过已提交帧(数据丢失)或回填陈旧帧(库 malformed)。
# 约束: 补丁只打构建目录副本, 不动下载缓存(SHA256 复核会重下冲掉); 锚点必须
# 恰好命中一次否则 FATAL(防源码漂移漏打); 源已含修复特征时退化为纯拷贝。
include_guard(GLOBAL)

# 锚点替换: old 必须恰好出现一次, 否则 FATAL
macro(hcclvm_walreset_replace_once var old new name)
    string(REPLACE "${old}" "" _wr_probe "${${var}}")
    string(LENGTH "${${var}}" _wr_len_full)
    string(LENGTH "${_wr_probe}" _wr_len_after)
    string(LENGTH "${old}" _wr_len_old)
    if(_wr_len_old EQUAL 0)
        message(FATAL_ERROR "[sqlite3-walreset-fix] internal: empty anchor '${name}'")
    endif()
    math(EXPR _wr_hits "(${_wr_len_full} - ${_wr_len_after}) / ${_wr_len_old}")
    if(NOT _wr_hits EQUAL 1)
        message(FATAL_ERROR
            "[sqlite3-walreset-fix] anchor '${name}' matched ${_wr_hits} times (expected 1). "
            "The pinned SQLite source drifted; re-verify the pin in cmake/third_party/sqlite3_host.cmake "
            "(3.44.4 blob), or drop this patch if the upstream source already carries the fix.")
    endif()
    string(REPLACE "${old}" "${new}" ${var} "${${var}}")
endmacro()

# 复制 source_dir 的 sqlite3.c/.h 到 target_dir 并确保含 WAL-reset 修复。
# 幂等: 产物内容不变不落盘(不触发 sqlite3.o 重编); 源未变走缓存直接返回。
function(hcclvm_apply_sqlite_walreset_fix source_dir target_dir)
    if(NOT EXISTS "${source_dir}/sqlite3.c" OR NOT EXISTS "${source_dir}/sqlite3.h")
        message(FATAL_ERROR
            "[sqlite3-walreset-fix] source directory does not contain sqlite3.c/sqlite3.h: ${source_dir}")
    endif()

    file(MAKE_DIRECTORY "${target_dir}")

    # sqlite3.h: 内容一致则跳过
    file(SHA256 "${source_dir}/sqlite3.h" _wr_h_src)
    set(_wr_h_dst "missing")
    if(EXISTS "${target_dir}/sqlite3.h")
        file(SHA256 "${target_dir}/sqlite3.h" _wr_h_dst)
    endif()
    if(NOT _wr_h_src STREQUAL _wr_h_dst)
        file(COPY "${source_dir}/sqlite3.h" DESTINATION "${target_dir}")
    endif()

    # 增量缓存: 源未变且产物已在, 跳过 9MB 读入/替换
    file(SHA256 "${source_dir}/sqlite3.c" _wr_c_src)
    set(_wr_stamp "${target_dir}/.walreset_source_sha256")
    if(EXISTS "${target_dir}/sqlite3.c" AND EXISTS "${_wr_stamp}")
        file(READ "${_wr_stamp}" _wr_stamp_value)
        if(_wr_stamp_value STREQUAL _wr_c_src)
            message(STATUS "[sqlite3-walreset-fix] ${target_dir}/sqlite3.c is up to date (source unchanged)")
            return()
        endif()
    endif()

    file(READ "${source_dir}/sqlite3.c" _walreset_src)
    # 行尾统一 LF(防 core.autocrlf 检出破坏锚点匹配)
    string(REPLACE "\r\n" "\n" _walreset_src "${_walreset_src}")

    # 上游已带修复(3.44.6+/3.50.7+/3.51.3+)则跳过打补丁, 纯复制
    string(FIND "${_walreset_src}" "int bChg = memcmp(" _walreset_upstream_pos)
    if(NOT _walreset_upstream_pos EQUAL -1)
        message(STATUS "[sqlite3-walreset-fix] source already contains the wal-reset race fix; no patching needed")
    else()

    # 锚点 1: 取得 READ_LOCK(0) 进入回填块处, 插入 salt 重验(换代则跳过回填)
    set(_walreset_open_old [=[
    if( pIter
     && (rc = walBusyLock(pWal,xBusy,pBusyArg,WAL_READ_LOCK(0),1))==SQLITE_OK
    ){
      u32 nBackfill = pInfo->nBackfill;
]=])
    set(_walreset_open_new [=[
    if( pIter
     && (rc = walBusyLock(pWal,xBusy,pBusyArg,WAL_READ_LOCK(0),1))==SQLITE_OK
    ){
      u32 nBackfill = pInfo->nBackfill;
      /* Backport of sqlite.org check-in 2af8439a0c (3.44.6): if the wal was
      ** wrapped since our header snapshot, skip this backfill -- proceeding
      ** would corrupt pInfo->nBackfill (see wal.html#walresetbug). */
      WalIndexHdr *pLive = (WalIndexHdr*)walIndexHdr(pWal);
      int bChg = memcmp(pLive->aSalt, pWal->hdr.aSalt, sizeof(pWal->hdr.aSalt));
      if( 0==bChg ){
]=])
    string(REPLACE "\r\n" "\n" _walreset_open_old "${_walreset_open_old}")
    string(REPLACE "\r\n" "\n" _walreset_open_new "${_walreset_open_new}")
    hcclvm_walreset_replace_once(_walreset_src "${_walreset_open_old}" "${_walreset_open_new}" "fix-open")

    # 锚点 2: nBackfill 写回后、释放 READ_LOCK(0) 前收口
    set(_walreset_close_old [=[
        if( rc==SQLITE_OK ){
          AtomicStore(&pInfo->nBackfill, mxSafeFrame); SEH_INJECT_FAULT;
        }
      }

      /* Release the reader lock held while backfilling */
]=])
    set(_walreset_close_new [=[
        if( rc==SQLITE_OK ){
          AtomicStore(&pInfo->nBackfill, mxSafeFrame); SEH_INJECT_FAULT;
        }
      }
      } /* END check-in 2af8439a0c */

      /* Release the reader lock held while backfilling */
]=])
    string(REPLACE "\r\n" "\n" _walreset_close_old "${_walreset_close_old}")
    string(REPLACE "\r\n" "\n" _walreset_close_new "${_walreset_close_new}")
    hcclvm_walreset_replace_once(_walreset_src "${_walreset_close_old}" "${_walreset_close_new}" "fix-close")

    # 终检: check-in 特征恰好两处(BEGIN/END)
    string(REPLACE "check-in 2af8439a0c" "" _walreset_probe "${_walreset_src}")
    string(LENGTH "${_walreset_src}" _walreset_len_full)
    string(LENGTH "${_walreset_probe}" _walreset_len_after)
    string(LENGTH "check-in 2af8439a0c" _walreset_len_marker)
    math(EXPR _walreset_marker_hits "(${_walreset_len_full} - ${_walreset_len_after}) / ${_walreset_len_marker}")
    if(NOT _walreset_marker_hits EQUAL 2)
        message(FATAL_ERROR
            "[sqlite3-walreset-fix] post-patch verification failed: marker hits=${_walreset_marker_hits} (expected 2)")
    endif()
    endif()

    # 内容变化才落盘(不刷新 mtime)
    set(_wr_tmp "${target_dir}/sqlite3.c.gen")
    file(WRITE "${_wr_tmp}" "${_walreset_src}")
    file(SHA256 "${_wr_tmp}" _wr_h_gen)
    set(_wr_h_cur "missing")
    if(EXISTS "${target_dir}/sqlite3.c")
        file(SHA256 "${target_dir}/sqlite3.c" _wr_h_cur)
    endif()
    if(_wr_h_gen STREQUAL _wr_h_cur)
        file(REMOVE "${_wr_tmp}")
        message(STATUS "[sqlite3-walreset-fix] ${target_dir}/sqlite3.c is up to date")
    else()
        file(RENAME "${_wr_tmp}" "${target_dir}/sqlite3.c")
        message(STATUS
            "[sqlite3-walreset-fix] regenerated ${target_dir}/sqlite3.c "
            "(wal-reset race fix backport, sqlite.org check-in 2af8439a0c / 3.44.6)")
    endif()
    file(WRITE "${_wr_stamp}" "${_wr_c_src}")
endfunction()
