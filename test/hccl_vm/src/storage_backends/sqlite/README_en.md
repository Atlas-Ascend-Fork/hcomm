# HCCL-VM SQLite Backend

## 1. Default Behavior

This module is used by default when HCCL_VM_STORAGE_CONFIG is not set (this module is the default candidate in the current source code combination), so no additional configuration is required. Two default files, data/hccl_sim.db and data/hccl_vm_data.db, are used under the installation root directory.

If HCCL_VM_STORAGE_CONFIG still points to another configuration file, clear the variable first. The default path without configuration takes effect only when the variable is not set. To explicitly select this backend, set only storage.backend: sqlite.

## 2. Dependencies and Cache

| Open Source Software | Version | License (SPDX) | Download URL |
| --- | --- | --- | --- |
| sqlite | 3.44.4 | Public domain | [sqlite3.c](https://raw.gitcode.com/openharmony/third_party_sqlite/blobs/533e64c92a75a380dd745df072d197a89537e19a/src/sqlite3.c) / [sqlite3.h](https://raw.gitcode.com/openharmony/third_party_sqlite/blobs/e1cd74fdb64d6fba30fb2a3be2eae434ab6866c4/include/sqlite3.h) |

The source code cache is stored in third_party/sqlite/ at the repository root (downloaded artifacts, which are ignored by git). The first build downloads sqlite3.c and sqlite3.h online from the GitCode source in China (the OpenHarmony official third-party repository openharmony/third_party_sqlite) and verifies the files by SHA256. In offline scenarios, place these two files in third_party/sqlite/ at the repository root. After the files pass the build verification, they are directly used, without requiring network access.

## 3. Returning to the Common Procedure

This module has no connection parameters to fill in. After confirming that HCCL_VM_STORAGE_CONFIG has been cleared, return to [environment configuration in the main guide](../../../README.md#321-环境配置) and complete the run as described in [usage examples in the main guide](../../../README.md#32-使用示例).

[Back to the main guide](../../../README.md)
