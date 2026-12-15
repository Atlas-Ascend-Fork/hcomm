# HCCL-VM SQLite 后端

## 1. 默认行为

未设置 HCCL_VM_STORAGE_CONFIG 时默认即使用本模块（本模块是当前源码组合中的默认候选），无需额外配置。安装根下使用 data/hccl_sim.db 和 data/hccl_vm_data.db 两个默认文件。

若 HCCL_VM_STORAGE_CONFIG 仍指向其他配置文件，先清除该变量；只有变量未设置才是无配置默认路径。需要显式选择时只设置 storage.backend: sqlite。

## 2. 依赖与缓存

| 开源软件 | 版本 | 许可证 (SPDX) | 下载地址 |
| --- | --- | --- | --- |
| sqlite | 3.44.4 | Public domain | [sqlite3.c](https://raw.gitcode.com/openharmony/third_party_sqlite/blobs/533e64c92a75a380dd745df072d197a89537e19a/src/sqlite3.c) / [sqlite3.h](https://raw.gitcode.com/openharmony/third_party_sqlite/blobs/e1cd74fdb64d6fba30fb2a3be2eae434ab6866c4/include/sqlite3.h) |

源码缓存位于仓库根 `third_party/sqlite/`（下载产物，git 忽略）。首次构建从 GitCode 国内源（OpenHarmony 官方三方仓 `openharmony/third_party_sqlite`）在线下载 `sqlite3.c` 与 `sqlite3.h`，并按 SHA256 校验；离线场景可将这两个文件放入仓库根 `third_party/sqlite/`，构建校验通过后直接使用，无需网络。

## 3. 回到公共流程

本模块没有需要填写的连接参数。确认 HCCL_VM_STORAGE_CONFIG 已清除后，回到[主指南环境配置](../../../README.md#321-环境配置)，按[主指南使用示例](../../../README.md#32-使用示例)完成运行。

[返回主指南](../../../README.md)
