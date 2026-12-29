#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""db 读取与 BLOB 解码模块 (设计文档第 4 章)。

从 hccl_vm_data.db 只读加载 SQE 任务序列、算子参数、内存布局、CCU 通道与微码,
产出 graph_builder 可消费的 OpExecutionGroup 列表 (单 rank 视角, 4.5/4.6 节)。
另提供 eid→rank 索引构建 (build_rank_index, 4.7 节): 对端 rank 解析用。
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import struct
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Optional

logger = logging.getLogger(__name__)

JETTY_INVALID = 0xFFFFFFFF
RANK_INVALID = 0xFFFFFFFF
# RaJetty.mode 取值: 对齐 include/sim_capacity_limits.h
# HCCL_VM_JETTY_MODE_USER_CTL_NORMAL (AICPU 数据面 SQ jetty, 硬件合同编号空间
# [5312, 9407]); 其余模式 (URMA/CCU/CACHE_LOCK_DWQE) 不参与多 jetty 折算统计
JETTY_MODE_USER_CTL_NORMAL = 3

# 与 task_meta_defs.h HcclTaskMetaData (pack(1)) 一致 (4.4.1 节):
#   v6 (!1282 HiXL): 头部 73B (v5 + captureLevel/validationPhase/captureKind 3B)
#   v5: 头部 70B (含 taskSrc(1B)); v4: 头部 69B (含 profInfo(3B) + sqeGroupId(1B))
#   v3 (77643105): 头部 68B; v2 (旧版): 头部 65B (按 BLOB 长度自动识别)
# taskData 布局: srcRankId/dstRankId 字段已回退删除, estimate 采集约定下
# srcDeviceId/dstDeviceId 字段承载通信域 rank (硬切换, 旧版 BLOB 不再支持)
TASK_META_LEN_V6 = 193
TASK_META_LEN_V5 = 190
TASK_META_LEN = 189
TASK_META_LEN_V3 = 188
TASK_META_LEN_LEGACY = 185
TASK_DATA_OFFSET_V6 = 73
TASK_DATA_OFFSET_V5 = 70
TASK_DATA_OFFSET = 69
TASK_DATA_OFFSET_V3 = 68
TASK_DATA_OFFSET_LEGACY = 65
OP_DETAIL_LEN = 28
CCU_INSTRUCTION_SIZE = 32

# OpDetailTab 列分组 (见 _load_op_detail_rows): 基线列各版本库都有;
# 后加列旧库可能尚未迁移, 缺失时按 None 处理
_OP_DETAIL_BASE_COLS = ("id", "deviceId", "rankId", "commId", "opIter",
                        "streamId", "rankSize", "devType", "opDetail")
_OP_DETAIL_LATE_COLS = ("algorithmName", "ubMultiChannelNum", "endSeq")


class HccLTaskMetaType(IntEnum):
    # 与 include/sim_common_defs.h HccLTaskMetaType 定义一致 (以该定义为准):
    # 7=MODEL_EXEC (模型重放边界标记, 无设备侧负载), 8=WRITE_WITH_NOTIFY,
    # 9=INVALID
    NOTIFY_WAIT = 0
    NOTIFY_RECORD = 1
    REDUCE = 2
    MEM_CPY = 3
    CCU_GRAPH = 4
    AIV_GRAPH = 5
    SYNC_STREAM = 6
    MODEL_EXEC = 7
    WRITE_WITH_NOTIFY = 8
    INVALID = 9


class DevType(IntEnum):
    # 与 HCCL dtype_common.h 中 DevType 枚举保持一致
    DEV_TYPE_950 = 6
    DEV_TYPE_960 = 8


# ---------------------------------------------------------------------------
# HcclTaskProfInfo 值域显示名 (11.4 节): 与 sim_profiling_defs.h 三个名称函数
# (ProfTaskParamTypeName/ProfLinkTypeName/ProfTransportTypeName) 逐字符一致
# (11.4.5 节对账约定)。唯一例外: 9=Reduce_With_Notify 为工具侧修正拼写
# (hcomm 源码/msprof 为错拼 Reuce_With_Notify)。
# ---------------------------------------------------------------------------
# HcclDataType (hccl_types.h) → 显示名 (v2 采集在 REDUCE 任务级填 dataType;
# AIV 快照 REDUCE payload.dataType 同一值域, aiv_graph_builder 共用)
_DATA_TYPE_NAMES = {0: "int8", 1: "int16", 2: "int32", 3: "fp16",
                    4: "fp32", 5: "int64", 6: "uint64", 7: "uint8",
                    8: "uint16", 9: "uint32", 10: "fp64", 11: "bfp16"}

PROF_TASK_TYPE_NAMES = {
    0: "Memcpy", 1: "RDMASend", 2: "Reduce_Inline", 3: "Reduce_TBE",
    4: "Notify_Record", 5: "Notify_Wait", 6: "Send_Notify", 7: "Send_Payload",
    8: "Write_With_Notify", 9: "Reduce_With_Notify", 10: "Ccu",
    11: "AicpuKernel", 12: "Aicpu_Reduce", 13: "AivKernel",
    14: "Ub_Inline_Write", 15: "Ub_Reduce_Inline", 16: "Ub_Write_Or_Read",
    17: "DpuKernel", 18: "Dpu_ThreadFence", 19: "Dpu_ChannelFence",
    20: "Dpu_Notify_Record", 21: "Dpu_Notify_Wait", 22: "Dpu_Write_With_Notify",
    0xFF: "Unknown",
}
PROF_LINK_TYPE_NAMES = {
    0: "ONCHIP", 1: "HCCS", 2: "PCIE", 3: "ROCE", 4: "SIO", 5: "HCCS_SW",
    6: "STANDARD_ROCE", 7: "UB", 8: "UBoE", 9: "RESERVED", 0xFF: "Unknown",
}
PROF_TRANSPORT_TYPE_NAMES = {
    0: "SDMA", 1: "RDMA", 2: "LOCAL", 3: "UB", 4: "ROCE", 0xFF: "Unknown",
}


def prof_task_type_name(value: int) -> str:
    return PROF_TASK_TYPE_NAMES.get(value, "")


def prof_link_type_name(value: int) -> str:
    return PROF_LINK_TYPE_NAMES.get(value, "")


def prof_transport_type_name(value: int) -> str:
    return PROF_TRANSPORT_TYPE_NAMES.get(value, "")


_TASK_META_HEAD_V6 = struct.Struct("<BBBBQIQQIBB16s16sBBB")  # v6: v5 + captureLevel/validationPhase/captureKind(3B)
_TASK_META_HEAD_V5 = struct.Struct("<BBBBQIQQIBB16s16s")   # v5: 含 profInfo(3B) + sqeGroupId(1B) + taskSrc(1B)
_TASK_META_HEAD = struct.Struct("<BBBBQIQQIB16s16s")      # v4: 含 profInfo(3B) + sqeGroupId(1B)
_TASK_META_HEAD_V3 = struct.Struct("<BBBBQIQQI16s16s")    # v3: 含 profInfo(3B)
_TASK_META_HEAD_LEGACY = struct.Struct("<BQIQQI16s16s")   # v2: 无 profInfo
_NOTIFY_TASK = struct.Struct("<IQIBB")
_TRANS_MEM_TASK = struct.Struct("<IQIQQB")
_REDUCE_TASK = struct.Struct("<IQIQQBBBB")
_WRITE_WITH_NOTIFY_TASK = struct.Struct("<IQIQQQBBBBB")
_CCU_TASK_HEAD = struct.Struct("<BBHHHII")
_SYNC_STREAM_TASK = struct.Struct("<Q")
_AIV_TASK = struct.Struct("<Q")
# ModelExecTask (include/sim_common_defs.h, pack(1)):
# execSeq(uint32) + role(uint8) + modelId(uint64) + peerStreamId(uint64)
_MODEL_EXEC_TASK = struct.Struct("<IBQQ")
_OP_DETAIL_HEAD = struct.Struct("<HHH")
_OP_DETAIL_V1 = struct.Struct("<QHI")
# OpInfoV2 (include/sim_common_defs.h, pack(1), union 起始偏移 6):
#   sendCount(u64) + sendDataType(u16) + recvCount(u64) + recvDataType(u16)
#   + extInfo(u16), 共 22B → opDetail BLOB 总长 28B
_OP_DETAIL_V2 = struct.Struct("<QHQHH")
# 使用 V2 布局的算子 (level0 桩 BuildOpDetailsV2): AllToAllV(8)/
# AllToAllVC(9)/AllToAll(10); 其余算子 (含 AllGatherV/ReduceScatterV,
# V1 + opExtInfo 计数/偏移数组) 均为 V1
V2_OP_TYPES = {8, 9, 10}


# taskData dataclass: 字段名沿用 rank 语义 —— estimate 采集约定下 BLOB 中的
# srcDeviceId/dstDeviceId 字段实际承载通信域 rank (对端未解析为 0xFFFFFFFF),
# 解包后直接以 src_rank_id/dst_rank_id 命名消费 (读 srcDeviceId 当 srcRankId)。
@dataclass
class NotifyTaskData:
    src_rank_id: int
    notify_id: int
    dst_rank_id: int
    notify_count: int
    protocol: int


@dataclass
class TransMemTaskData:
    src_rank_id: int
    src_offset: int
    dst_rank_id: int
    dst_offset: int
    length: int
    protocol: int


@dataclass
class ReduceTaskData:
    src_rank_id: int
    src_offset: int
    dst_rank_id: int
    dst_offset: int
    data_size: int
    data_type: int
    reduce_op: int
    protocol: int


@dataclass
class CcuTaskData:
    die_id: int
    mission_id: int
    timeout: int
    inst_start_id: int
    inst_cnt: int
    key: int
    arg_size: int
    args: list


@dataclass
class SyncStreamTaskData:
    sync_idx: int


@dataclass
class AivGraphTaskData:
    """AivTask (taskType=5, `<Q`): AIV kernel launch 占位。

    launch_idx 为该 device 上的 AIV launch 序号 (采集侧 NextAivLaunchIndex
    进程内自增), 与任务快照文件 hcclvm_aiv_device{dev}_launch{idx}_task.json
    的 launchIndex 一一对应; 详细任务不在 db, 由 aiv_graph_builder 读快照展开
    (第 12 章)。"""

    launch_idx: int


@dataclass
class ModelExecTaskData:
    """ModelExecTask (include/sim_common_defs.h): 模型重放触发任务,
    同一次重放的 START 和 START_SUB 共享 execSeq，Checker 按设备、模型和
    execSeq 配对建边。无设备侧负载, light_performance
    处理时跳过 (仅告警)。"""

    exec_seq: int
    role: int
    model_id: int
    peer_stream_id: int


@dataclass
class WriteWithNotifyTaskData:
    """WriteWithNotifyTask (task_meta_defs.h): 本端 src → 远端 dst 写入后发 notify。

    len: 传输长度; isReduce=1 时为规约写载荷 (data_type/reduce_op 有效)。
    WRITE_WITH_NOTIFY 为 db 原生任务类型, 解码后单任务透传成图/仿真
    (不拆分为写 + NOTIFY_RECORD 两个子任务, 与 db 任务一一对应)。
    """
    src_rank_id: int
    src_offset: int
    dst_rank_id: int
    dst_offset: int
    length: int
    notify_id: int
    is_reduce: int
    data_type: int
    reduce_op: int
    protocol: int
    notify_count: int


@dataclass
class HcclTaskMetaData:
    task_type: int
    comm_id: int
    rank_id: int
    device_id: int
    stream_id: int
    jetty_id: int
    rm_eid: bytes
    lc_eid: bytes
    data: object
    # HcclTaskProfInfo 三字段 (4.4.1 节, v3 采集新增); 旧版 BLOB 无此字段填 0xFF=UNKNOWN
    prof_task_type: int = 0xFF
    link_type: int = 0xFF
    transport_type: int = 0xFF
    # UDMA SQE批分组标记(v4新增, 门铃批号环形递增1~255); 旧版 BLOB 无此字段填 -1(不参与合并)
    sqe_group_id: int = -1
    # 任务来源 (v5新增): 0=默认(SQE/aclrt), 1=DPU(host ibv, HcclTaskSrc); 旧版缺省 0
    src_type: int = 0


@dataclass
class MemInfo:
    input_addr: int = 0
    input_size: int = 0
    output_addr: int = 0
    output_size: int = 0
    ccl_addr: int = 0
    ccl_size: int = 0

    def _contains(self, addr: int, base: int, size: int) -> bool:
        return size > 0 and base <= addr < base + size

    def in_output(self, addr: int) -> bool:
        return self._contains(addr, self.output_addr, self.output_size)

    def in_input(self, addr: int) -> bool:
        return self._contains(addr, self.input_addr, self.input_size)

    def in_ccl(self, addr: int) -> bool:
        return self._contains(addr, self.ccl_addr, self.ccl_size)

    def region_of(self, addr: int) -> Optional[str]:
        if self.in_output(addr):
            return "output"
        if self.in_input(addr):
            return "input"
        if self.in_ccl(addr):
            return "ccl"
        return None


@dataclass
class ChannelInfo:
    """CcuChannelTab 表行 (4.4.4 节)。

    注意: 表内 srcDeviceId/srcRankId 等列均为 endpoint 设备键 (通道建立早于
    通信域, srcRankId 列实际填 device_id), 与 taskData 的 deviceId 字段
    (estimate 约定承载 rank) 是两套语义, 图代码仅消费 leid/reid/jetty。
    """
    channel_id: int
    src_device_id: int
    src_die_id: int
    dst_device_id: int
    dst_die_id: int
    src_rank_id: int
    dst_rank_id: int
    leid: bytes
    reid: bytes
    protocol: int
    jetty_ids: list


@dataclass
class RawTask:
    global_id: int
    op_detail_id: int
    device_id: int
    stream_id: int
    meta: HcclTaskMetaData
    # UDMA SQE批分组标记(取自meta.sqe_group_id); -1=无组号, 不参与合并
    sqe_group_id: int = -1


@dataclass
class OpExecutionGroup:
    comm_id: int
    op_iter: int
    op_detail_id: int
    device_id: int
    rank_id: int
    rank_size: int
    dev_type: int
    main_stream_id: int
    op_type: int
    data_size: int
    data_type: int
    reduce_op: int
    tasks: list = field(default_factory=list)
    mem_info: Optional[MemInfo] = None
    channels: dict = field(default_factory=dict)
    instr_spaces: dict = field(default_factory=dict)
    # 算法选择结果 (OpDetailTab.algorithmName, 日志截取回填; 旧库无该列时空串)
    algorithm_name: str = ""
    # UB 多 channel (jetty) 数 (OpDetailTab.ubMultiChannelNum, proxy 侧取
    # HCCL_UB_MULTI_CHANNEL_NUM): 1 = 不使能多 jetty; 旧库无该列时按 1 处理。
    # 仅为业务配置意图: 折算 jetty 数以 db 实际值优先 (任务 jettyId 命中 >
    # CCU 图搬运命中 > RaJetty > CcuChannelTab, 见 resolve_group_jetty_num),
    # 本字段仅旧库兜底 (现代 db 绝不回退 env)
    ub_multi_channel_num: int = 1
    # V2 布局算子 (AllToAll/AllToAllV/AllToAllVC) 的收发两侧元素数与
    # 数据类型; V1 算子与 data_size/data_type 一致
    send_count: int = 0
    recv_count: int = 0
    send_data_type: int = 0
    recv_data_type: int = 0
    # 完成(出栈)序号 (OpDetailTab.endSeq, 算子桩退栈时按进程内单调序号打标;
    # 0=未打标/旧库无该列)。opIter 为入栈/开始序, endSeq 为出栈/完成序:
    # 嵌套 warmup 后开始(opIter 大)、先完成(endSeq 小), 据此识别嵌套关系
    # (见 drop_collection_ops)
    end_seq: int = 0


def decode_op_task_meta(blob: bytes, row_ref: str = "") -> HcclTaskMetaData:
    if len(blob) >= TASK_META_LEN_V6:
        # v6: +captureLevel/validationPhase/captureKind(3B); 分支须在 v5 前,
        # 否则 193B 按 v5 解析 taskData 偏移错位 3 字节 (size/offset 变垃圾值)
        task_type, prof_task, prof_link, prof_transport, comm_id, rank_id, \
            device_id, stream_id, jetty_id, sqe_group_id, task_src, rm_eid, \
            lc_eid, _capture_level, _validation_phase, _capture_kind = \
            _TASK_META_HEAD_V6.unpack_from(blob, 0)
        data_offset = TASK_DATA_OFFSET_V6
    elif len(blob) >= TASK_META_LEN_V5:
        # v5: +taskSrc(1B); 分支须在 v4 前, 否则 190B 按 v4 解析会偏移错位
        task_type, prof_task, prof_link, prof_transport, comm_id, rank_id, \
            device_id, stream_id, jetty_id, sqe_group_id, task_src, rm_eid, lc_eid = \
            _TASK_META_HEAD_V5.unpack_from(blob, 0)
        data_offset = TASK_DATA_OFFSET_V5
    elif len(blob) >= TASK_META_LEN:
        # v4: 含 profInfo(3B) + sqeGroupId(1B)
        task_type, prof_task, prof_link, prof_transport, comm_id, rank_id, \
            device_id, stream_id, jetty_id, sqe_group_id, rm_eid, lc_eid = \
            _TASK_META_HEAD.unpack_from(blob, 0)
        task_src = 0
        data_offset = TASK_DATA_OFFSET
    elif len(blob) >= TASK_META_LEN_V3:
        # v3: 含 profInfo(3B), 无 sqeGroupId
        task_type, prof_task, prof_link, prof_transport, comm_id, rank_id, \
            device_id, stream_id, jetty_id, rm_eid, lc_eid = \
            _TASK_META_HEAD_V3.unpack_from(blob, 0)
        sqe_group_id = -1
        task_src = 0
        data_offset = TASK_DATA_OFFSET_V3
    elif len(blob) >= TASK_META_LEN_LEGACY:
        prof_task = prof_link = prof_transport = 0xFF
        task_type, comm_id, rank_id, device_id, stream_id, jetty_id, \
            rm_eid, lc_eid = _TASK_META_HEAD_LEGACY.unpack_from(blob, 0)
        sqe_group_id = -1
        task_src = 0
        data_offset = TASK_DATA_OFFSET_LEGACY
    else:
        raise ValueError(f"opTaskMeta too short: {len(blob)} < {TASK_META_LEN_LEGACY} ({row_ref})")
    if task_type in (HccLTaskMetaType.NOTIFY_WAIT, HccLTaskMetaType.NOTIFY_RECORD):
        # estimate 采集约定: srcDeviceId/dstDeviceId 字段承载通信域 rank,
        # 解包后以 rank 命名消费 (对端未解析为 0xFFFFFFFF)
        src_rank_id, notify_id, dst_rank_id, notify_count, protocol = \
            _NOTIFY_TASK.unpack_from(blob, data_offset)
        data = NotifyTaskData(src_rank_id, notify_id, dst_rank_id,
                              notify_count, protocol)
    elif task_type == HccLTaskMetaType.REDUCE:
        src_rank_id, src_offset, dst_rank_id, dst_offset, data_size, \
            data_type, reduce_op, protocol, _resv = \
            _REDUCE_TASK.unpack_from(blob, data_offset)
        data = ReduceTaskData(src_rank_id, src_offset, dst_rank_id,
                              dst_offset, data_size, data_type, reduce_op,
                              protocol)
    elif task_type == HccLTaskMetaType.MEM_CPY:
        src_rank_id, src_offset, dst_rank_id, dst_offset, length, protocol = \
            _TRANS_MEM_TASK.unpack_from(blob, data_offset)
        data = TransMemTaskData(src_rank_id, src_offset, dst_rank_id,
                                dst_offset, length, protocol)
    elif task_type == HccLTaskMetaType.CCU_GRAPH:
        die_id, mission_id, timeout, inst_start_id, inst_cnt, key, arg_size = \
            _CCU_TASK_HEAD.unpack_from(blob, data_offset)
        args = list(struct.unpack_from(
            "<13Q", blob, data_offset + _CCU_TASK_HEAD.size))
        data = CcuTaskData(die_id, mission_id, timeout, inst_start_id,
                           inst_cnt, key, arg_size, args)
    elif task_type == HccLTaskMetaType.SYNC_STREAM:
        (sync_idx,) = _SYNC_STREAM_TASK.unpack_from(blob, data_offset)
        data = SyncStreamTaskData(sync_idx)
    elif task_type == HccLTaskMetaType.AIV_GRAPH:
        # AIV launch 占位 (4.4.2 节 taskType=5, `<Q` launchIdx):
        # 详细任务在 JSON 快照, 由 aiv_graph_builder 展开 (第 12 章)
        (launch_idx,) = _AIV_TASK.unpack_from(blob, data_offset)
        data = AivGraphTaskData(launch_idx)
    elif task_type == HccLTaskMetaType.MODEL_EXEC:
        exec_seq, role, model_id, peer_stream_id = \
            _MODEL_EXEC_TASK.unpack_from(blob, data_offset)
        data = ModelExecTaskData(exec_seq, role, model_id, peer_stream_id)
    elif task_type == HccLTaskMetaType.WRITE_WITH_NOTIFY:
        src_rank_id, src_offset, dst_rank_id, dst_offset, length, notify_id, \
            is_reduce, data_type, reduce_op, protocol, notify_count = \
            _WRITE_WITH_NOTIFY_TASK.unpack_from(blob, data_offset)
        data = WriteWithNotifyTaskData(src_rank_id, src_offset, dst_rank_id,
                                       dst_offset, length, notify_id,
                                       is_reduce, data_type, reduce_op,
                                       protocol, notify_count)
    else:
        raise ValueError(f"unsupported taskType: {task_type} ({row_ref})")
    return HcclTaskMetaData(task_type, comm_id, rank_id, device_id, stream_id,
                            jetty_id, rm_eid, lc_eid, data,
                            prof_task_type=prof_task, link_type=prof_link,
                            transport_type=prof_transport,
                            sqe_group_id=sqe_group_id,
                            src_type=task_src)


def _decode_op_detail(blob: bytes) -> tuple:
    """解包 opDetail BLOB → (op_type, count, data_type, reduce_op,
    send_count, recv_count, send_data_type, recv_data_type)。

    V1 算子: count/data_type 即收发两侧 (send/recv 同值);
    V2 算子 (AllToAll/AllToAllV/AllToAllVC): count/data_type 沿用发送侧
    (保持 data_size/data_type 旧消费方兼容), reduce_op 无语义置 0,
    收发两侧元素数与类型由 V2 布局解出。
    """
    op_type, data_type, reduce_type = _OP_DETAIL_HEAD.unpack_from(blob, 0)
    if op_type in V2_OP_TYPES:
        send_count, send_data_type, recv_count, recv_data_type, _ = \
            _OP_DETAIL_V2.unpack_from(blob, 6)
        return (op_type, send_count, send_data_type, 0,
                send_count, recv_count, send_data_type, recv_data_type)
    count, v1_data_type, reduce_op = _OP_DETAIL_V1.unpack_from(blob, 6)
    return (op_type, count, v1_data_type, reduce_op,
            count, count, v1_data_type, v1_data_type)


def _to_int(value) -> int:
    if isinstance(value, int):
        return value
    return int(str(value))


def _load_mem_info(cur: sqlite3.Cursor, op_detail_id: int) -> Optional[MemInfo]:
    cur.execute(
        "SELECT inputAddr, inputSize, outputAddr, outputSize, cclAddr, cclSize "
        "FROM OpMemInfoTab WHERE opDetailId=?", (op_detail_id,))
    row = cur.fetchone()
    if row is None:
        return None
    return MemInfo(_to_int(row[0]), int(row[1]), _to_int(row[2]), int(row[3]),
                   _to_int(row[4]), int(row[5]))


def _load_channels(cur: sqlite3.Cursor, device_id: int) -> dict:
    channels = {}
    cur.execute(
        "SELECT channelId, srcDieId, dstDieId, srcDeviceId, dstDeviceId, "
        "srcRankId, dstRankId, leid, reid, protocol, jettyNum, jettyId "
        "FROM CcuChannelTab WHERE srcDeviceId=?", (device_id,))
    for row in cur.fetchall():
        (channel_id, src_die, dst_die, src_dev, dst_dev, src_rank, dst_rank,
         leid, reid, protocol, jetty_num, jetty_blob) = row
        jetty_ids = []
        if jetty_blob is not None and jetty_num > 0:
            jetty_ids = list(struct.unpack_from(f"<{jetty_num}I", jetty_blob, 0))
        info = ChannelInfo(channel_id, src_dev, src_die, dst_dev, dst_die,
                           src_rank, dst_rank, bytes(leid or b""), bytes(reid or b""),
                           protocol, jetty_ids)
        channels[(src_dev, src_die, channel_id)] = info
    return channels


def _load_instr_spaces(cur: sqlite3.Cursor, device_id: int) -> dict:
    spaces = {}
    cur.execute(
        "SELECT dieId, instrCount, instrSpace FROM CcuInstrResTab WHERE deviceId=?",
        (device_id,))
    for die_id, instr_count, blob in cur.fetchall():
        if instr_count is None or instr_count <= 0 or blob is None:
            continue
        if len(blob) < instr_count * CCU_INSTRUCTION_SIZE:
            logger.warning("instrSpace too short, deviceId=%s dieId=%s "
                           "instrCount=%s blobLen=%s", device_id, die_id,
                           instr_count, len(blob))
            instr_count = len(blob) // CCU_INSTRUCTION_SIZE
        instrs = [bytes(blob[i * CCU_INSTRUCTION_SIZE:(i + 1) * CCU_INSTRUCTION_SIZE])
                  for i in range(instr_count)]
        spaces[(device_id, die_id)] = instrs
    return spaces


def _load_group_tasks(cur: sqlite3.Cursor, task_tables: list,
                      op_detail_id: int) -> list:
    rows = []
    for table_pid, table_name in task_tables:
        cur.execute(
            f"SELECT id, deviceId, streamId, taskType, opTaskMeta FROM {table_name} "
            "WHERE opDetailId=? ORDER BY id", (op_detail_id,))
        for row_id, device_id, stream_id, task_type, blob in cur.fetchall():
            rows.append((table_pid, row_id, device_id, stream_id, task_type, blob))
    rows.sort(key=lambda r: (r[0], r[1]))
    tasks = []
    global_id = 0
    for table_pid, row_id, device_id, stream_id, task_type, blob in rows:
        row_ref = f"OpTaskTab_P_{table_pid}#{row_id}"
        try:
            meta = decode_op_task_meta(bytes(blob or b""), row_ref)
        except ValueError as exc:
            logger.warning("Dropping task row %s: %s", row_ref, exc)
            continue
        # WRITE_WITH_NOTIFY 为 db 原生任务类型: 单任务透传 (不拆分),
        # 由 graph_builder 映射为 Write_With_Notify (与 db 任务一一对应)
        tasks.append(RawTask(global_id, op_detail_id, device_id,
                             stream_id, meta, meta.sqe_group_id))
        global_id += 1
    return tasks


def _load_op_detail_rows(cur: sqlite3.Cursor) -> list:
    """读取 OpDetailTab 全部行, 列序归一为 基线列 + 后加列 (缺失补 None)。

    后加列 (旧库可能尚未迁移):
      algorithmName     算法选择结果 (日志截取回填)
      ubMultiChannelNum HCCL_UB_MULTI_CHANNEL_NUM 落库值 (每 channel 的 jetty 数,
                        proxy level0 桩写入; 轻量仿真据此折算端口带宽利用率)
    先 PRAGMA table_info 探测再按名取值, 不受列顺序影响 (原实现按整条 SELECT
    失败回退, 后加列增多后无法逐列降级)。
    """
    existing = {row[1] for row in
                cur.execute("PRAGMA table_info(OpDetailTab)").fetchall()}
    cols = [c for c in _OP_DETAIL_BASE_COLS + _OP_DETAIL_LATE_COLS
            if c in existing]
    if not cols:
        # PRAGMA 对不存在的表返回空 (不报错), 此处显式给出可读原因
        raise ValueError("no OpDetailTab table in db (or none of its columns recognized)")
    missing = [c for c in _OP_DETAIL_LATE_COLS if c not in existing]
    if missing:
        logger.info("OpDetailTab missing late-added column(s) %s (old db), using defaults", missing)
    index = {c: i for i, c in enumerate(cols)}
    cur.execute(f"SELECT {', '.join(cols)} FROM OpDetailTab ORDER BY id")
    return [tuple(row[index[c]] if c in index else None
                  for c in _OP_DETAIL_BASE_COLS + _OP_DETAIL_LATE_COLS)
            for row in cur.fetchall()]


def _load_rank_eid_map(sim_db_path: str) -> dict:
    """读取 runnerdb (hccl_sim.db) RankEidMap 表: eid(hex) → rank_id (4.7 节)。

    estimate 模式 Communicator 表只有本 rank 一行, 对端 rank 以该表为准
    (sim_models.h 注释; 宿主先例 GetRmtRankIdByEid)。表为类型化列
    (id, rank_id, eid BLOB); eid 按字节直译为小写 hex 串, 与 ranktable.json
    回退路径的 key 口径一致。
    """
    index: dict = {}
    if not sim_db_path or not os.path.isfile(sim_db_path):
        return index
    try:
        conn = sqlite3.connect(f"file:{sim_db_path}?mode=ro", uri=True)
        try:
            cur = conn.cursor()
            cur.execute("SELECT rank_id, eid FROM RankEidMap")
            for rank_id, eid_blob in cur.fetchall():
                if eid_blob is None:
                    continue
                eid = bytes(eid_blob).hex()
                if eid:
                    index[eid] = int(rank_id)
        finally:
            conn.close()
    except sqlite3.Error as exc:
        logger.warning("failed to read RankEidMap, falling back to ranktable.json: %s (%s)",
                       sim_db_path, exc)
    return index


# Server.port_type 缺省值: server/pod 拓扑配置未配置 port_type 字段时为 x4;
# 仅影响性能仿真端口带宽表选择 (ascend960 按 port_type 选 x2/x4 表,
# ascend950 只有 x4 端口)
PORT_TYPE_DEFAULT = "x4"


def _normalize_port_type(raw) -> str:
    """端口类型归一化: 仅接受 x2/x4 (不区分大小写), 缺失/非法回退 x4。"""
    value = str(raw if raw is not None else "").strip().lower()
    if value in ("x2", "x4"):
        return value
    if value:
        logger.warning("invalid Server.port_type value %r, falling back to %s",
                       raw, PORT_TYPE_DEFAULT)
    return PORT_TYPE_DEFAULT


def load_port_type(db_path: str, device_id: Optional[int] = None) -> str:
    """读取 runnerdb (db 同目录 hccl_sim.db) Server 表的端口类型 (x2/x4)。

    port_type 来自 server/pod 拓扑配置文件的 port_type 字段 (generate_cluster_topo.sh
    写入 servers_info.json, C++ 集群解析器入库 Server.port_type)。device_id 非空时按
    Device.id → Device.server_id → Server.id 定位该设备所属 server 的 port_type;
    未定位到时回退全表唯一值。文件/表/列缺失 (旧库) 或值非法时回退默认 x4。
    """
    sim_db_path = os.path.join(
        os.path.dirname(os.path.abspath(db_path)), "hccl_sim.db")
    if not os.path.isfile(sim_db_path):
        return PORT_TYPE_DEFAULT
    raw = None
    try:
        conn = sqlite3.connect(f"file:{sim_db_path}?mode=ro", uri=True)
        try:
            cur = conn.cursor()
            server_cols = {r[1] for r in cur.execute("PRAGMA table_info(Server)")}
            if "port_type" not in server_cols:
                logger.info("Server table has no port_type column (old db), "
                            "using default %s", PORT_TYPE_DEFAULT)
                return PORT_TYPE_DEFAULT
            if device_id is not None:
                row = cur.execute(
                    "SELECT s.port_type FROM Device d "
                    "JOIN Server s ON d.server_id = s.id WHERE d.id = ? LIMIT 1",
                    (device_id,)).fetchone()
                if row is not None:
                    raw = row[0]
            if raw is None:
                rows = cur.execute(
                    "SELECT DISTINCT port_type FROM Server").fetchall()
                if len(rows) == 1:
                    raw = rows[0][0]
                elif len(rows) > 1:
                    logger.warning("Server.port_type has multiple distinct values %s, "
                                   "using default %s", [r[0] for r in rows],
                                   PORT_TYPE_DEFAULT)
        finally:
            conn.close()
    except sqlite3.Error as exc:
        logger.warning("failed to read Server.port_type from %s, using default %s: %s",
                       sim_db_path, PORT_TYPE_DEFAULT, exc)
        return PORT_TYPE_DEFAULT
    port_type = _normalize_port_type(raw)
    logger.info("server port_type: %s (device_id=%s)", port_type, device_id)
    return port_type


# Device.soc_version 缺省值: 旧库无该列/值缺失时按 Ascend950 处理 (端口带宽表
# 划分前仅 ascend950 一套表, 与旧版行为一致); 非空但不匹配 ascend950/ascend960
# 家族时由 simulator/config.py 报错
SOC_VERSION_DEFAULT = "Ascend950"


def load_soc_version(db_path: str, device_id: Optional[int] = None) -> str:
    """读取 runnerdb (db 同目录 hccl_sim.db) Device 表的芯片版本 (soc_version)。

    soc_version 来自集群配置 (server 拓扑/集群 yaml 的 soc_version 字段,
    generate_cluster_topo.sh 写入 servers_info.json, C++ 集群解析器入库
    Device.soc_version, 如 Ascend950DT_95A1/Ascend960DT_961BY)。device_id 非空时
    读该设备行; 未读到非空值时回退全表唯一值。文件/表/列缺失 (旧库)、值为空或
    全表多值时回退默认 Ascend950。性能仿真按芯片代际选择端口带宽表
    (simulator/config.py: ascend950_<topo_type> / ascend960_<port_type>)。
    """
    sim_db_path = os.path.join(
        os.path.dirname(os.path.abspath(db_path)), "hccl_sim.db")
    if not os.path.isfile(sim_db_path):
        return SOC_VERSION_DEFAULT
    raw = None
    try:
        conn = sqlite3.connect(f"file:{sim_db_path}?mode=ro", uri=True)
        try:
            cur = conn.cursor()
            device_cols = {r[1] for r in cur.execute("PRAGMA table_info(Device)")}
            if "soc_version" not in device_cols:
                logger.info("Device table has no soc_version column (old db), "
                            "using default %s", SOC_VERSION_DEFAULT)
                return SOC_VERSION_DEFAULT
            if device_id is not None:
                row = cur.execute(
                    "SELECT soc_version FROM Device WHERE id = ? LIMIT 1",
                    (device_id,)).fetchone()
                if row is not None and str(row[0] or "").strip():
                    raw = str(row[0]).strip()
            if raw is None:
                rows = cur.execute(
                    "SELECT DISTINCT soc_version FROM Device "
                    "WHERE soc_version IS NOT NULL AND soc_version != ''"
                ).fetchall()
                if len(rows) == 1:
                    raw = str(rows[0][0]).strip()
                elif len(rows) > 1:
                    logger.warning("Device.soc_version has multiple distinct values %s, "
                                   "using default %s", [r[0] for r in rows],
                                   SOC_VERSION_DEFAULT)
        finally:
            conn.close()
    except sqlite3.Error as exc:
        logger.warning("failed to read Device.soc_version from %s, using default %s: %s",
                       sim_db_path, SOC_VERSION_DEFAULT, exc)
        return SOC_VERSION_DEFAULT
    soc_version = raw or SOC_VERSION_DEFAULT
    logger.info("device soc_version: %s (device_id=%s)", soc_version, device_id)
    return soc_version


# 端口角色 (linktype): 拓扑权威为 server/pod 配置 pin_map (1=device直连→"direct",
# 2=device连交换机→"clos", 3=d2h 不入表); 运行时经 hccl_sim.db 的
# Link.type (0=peer2peer / 1=peer2net, topo_ascend_cluster_parser.cc AddLinkInfo
# 写入) + EndPointPortMapping + Port join 判定。性能仿真按角色查 device yaml
# 的 bandwidth.port_gbps[linktype][port_type] 速率常数派生端口带宽 (GBps);
# 无 Link 记录的端口不区分宽度, 同样按 port_type 查表 (linktype 缺省 clos)。
PORT_ROLE_DIRECT = "direct"
PORT_ROLE_CLOS = "clos"


def load_port_roles(db_path: str) -> Optional[dict]:
    """读取 runnerdb (db 同目录 hccl_sim.db) 的 per-device 端口角色 (直连/clos)。

    判定式: direct ⟺ Link.type==0 且 remote_endpoint_id!=0 (p2p 链路两端落库);
    其余 (type==1, 或旧库 type 恒 0 时 remote_endpoint_id==0 的 p2n 行) → clos。
    p2p 链路两端设备的端口都标记 (各自 device_id 归属)。d2h/HOST 层端口不建
    Link 行 (AddLinkInfo 跳过), 不在返回值中, 仿真恒走 d2h_bandwidth。

    Returns:
        {device_id: {port_name: "direct"|"clos"}}, port_name 与 ranktable 口径
        一致 ("die_id/port_number", Port.name 列); 文件/表/列缺失 (旧库) 或
        读取失败返回 None, 调用方对无角色记录的端口在 get_port_bandwidth 中
        同样按 port_type 查速率表派生 (端口宽度不随是否有记录变化)。
    """
    sim_db_path = os.path.join(
        os.path.dirname(os.path.abspath(db_path)), "hccl_sim.db")
    if not os.path.isfile(sim_db_path):
        return None
    try:
        conn = sqlite3.connect(f"file:{sim_db_path}?mode=ro", uri=True)
        try:
            cur = conn.cursor()
            tables = {r[0] for r in cur.execute(
                "SELECT name FROM sqlite_master WHERE type='table'")}
            missing = [t for t in ("Link", "EndPointPortMapping", "Port")
                       if t not in tables]
            if missing:
                logger.info("port role table(s) %s missing in %s (old db), "
                            "port roles unavailable", missing, sim_db_path)
                return None
            link_cols = {r[1] for r in cur.execute("PRAGMA table_info(Link)")}
            if not {"local_endpoint_id", "remote_endpoint_id"} <= link_cols:
                logger.info("Link table has no endpoint columns (old db), "
                            "port roles unavailable")
                return None
            # 旧库无 type 列时按 0 处理 (判定式退化为 remote_endpoint_id 口径)
            type_expr = "type" if "type" in link_cols else "0"
            ports = {}      # port_id → (device_id, port_name)
            for pid, dev, name in cur.execute(
                    "SELECT id, device_id, name FROM Port"):
                ports[pid] = (dev, str(name or "").strip())
            ep_ports = {}   # endpoint_id → [port_id]
            for epid, pid in cur.execute(
                    "SELECT endpoint_id, port_id FROM EndPointPortMapping"):
                ep_ports.setdefault(epid, []).append(pid)
            roles: dict = {}
            sql = (f"SELECT local_endpoint_id, remote_endpoint_id, "
                   f"{type_expr} FROM Link")
            for local_ep, remote_ep, ltype in cur.execute(sql):
                remote = int(remote_ep or 0)
                is_direct = int(ltype or 0) == 0 and remote != 0
                role = PORT_ROLE_DIRECT if is_direct else PORT_ROLE_CLOS
                endpoints = [local_ep] + ([remote] if remote != 0 else [])
                for ep in endpoints:
                    for pid in ep_ports.get(ep, ()):
                        entry = ports.get(pid)
                        if entry is None:
                            continue
                        dev, name = entry
                        if not name:
                            continue
                        dev_roles = roles.setdefault(dev, {})
                        old = dev_roles.get(name)
                        if old is None:
                            dev_roles[name] = role
                        elif old != role:
                            # pin_map 每端口单一角色, 冲突即数据异常; direct 优先
                            logger.warning(
                                "port %s (device %s) has conflicting link roles "
                                "%s/%s, keeping %s", name, dev, old, role,
                                PORT_ROLE_DIRECT)
                            dev_roles[name] = PORT_ROLE_DIRECT
        finally:
            conn.close()
    except sqlite3.Error as exc:
        logger.warning("failed to read port roles from %s: %s",
                       sim_db_path, exc)
        return None
    if not roles:
        logger.info("no port roles resolved from %s "
                    "(Link/EndPointPortMapping/Port empty)", sim_db_path)
        return None
    logger.info("port roles: %d port(s) across %d device(s)",
                sum(len(v) for v in roles.values()), len(roles))
    return roles


def load_pair_jetty_counts(db_path: str,
                           device_id: Optional[int] = None) -> Optional[dict]:
    """读取 runnerdb (db 同目录 hccl_sim.db) RaJetty 表: (leid_hex, reid_hex) → 实际 jetty 数。

    HCCL_UB_MULTI_CHANNEL_NUM 为业务配置意图, hcomm 实际是否按其建链取决于展开
    模式/算法路径; 本函数给出"实际建链结果"的兜底通路 (主通路为任务口径
    resolve_task_jetty_num)。统计口径与 store_dump_shm_data.cc CreateJettyInfo
    (AICPU 模式 dump ChannelData.jettyNum 的同源查询) 一致: 每 eid 对上 mode=3
    (USER_CTL_NORMAL) 且归属已回填的本端 jetty 行数 —— 多 channel 特性下同一对
    rank (eid 对) 建 N 条并行 channel (各 1 jetty), 该计数即实际并行 jetty 数。

    行过滤: peer_endpoint_id 由对端 RaCtxQpImport 回填 (0=未回填, 归属未知)。
    不按 peer_jetty_handle 过滤: 该字段仅 RaCtxQpBind 写入/RaCtxQpUnbind 清 0,
    而真实 hcomm AICPU 建链路径不调用 QpBind/QpUnbind (恒 0), RaCtxQpDestroy
    亦为纯软删不清该字段 —— 按其过滤会排除全部活行且防不住死行; 死行防护由
    任务口径 (死 jetty 不会被任务命中) 承担。device_id 非空时按本端 endpoint
    所属设备过滤 (RaJetty 全 rank 共库, 行带各 rank 进程的 pid)。

    注意: A6 (UBOE/clos) 的 EndPoint.eid 为设备级聚合, eid 对与 rank 对不一一
    对应且与任务 meta 的逐对端 eid 不一致, 本通路在该类拓扑下可能匹配不到算子
    组 eid 对, 仅作兜底。

    Returns:
        {(leid_hex, reid_hex): jetty_count}; hccl_sim.db 文件/表/列缺失 (旧库)
        或读取失败时返回 None (调用方回退 env 落库值); 表存在但无合格行时返回
        空 dict (现代 db 无建链证据, 调用方按单 jetty 处理)。
    """
    sim_db_path = os.path.join(
        os.path.dirname(os.path.abspath(db_path)), "hccl_sim.db")
    if not os.path.isfile(sim_db_path):
        return None
    try:
        conn = sqlite3.connect(f"file:{sim_db_path}?mode=ro", uri=True)
        try:
            cur = conn.cursor()
            tables = {name for (name,) in cur.execute(
                "SELECT name FROM sqlite_master WHERE type='table'")}
            missing = {"RaJetty", "RaContext", "EndPoint"} - tables
            if missing:
                logger.info("runnerdb missing table(s) %s (old db), "
                            "actual jetty num unavailable", sorted(missing))
                return None
            jetty_cols = {r[1] for r in cur.execute("PRAGMA table_info(RaJetty)")}
            required = {"ctx_handle", "mode", "peer_endpoint_id"}
            if not required <= jetty_cols:
                logger.info("RaJetty missing column(s) %s (old db), "
                            "actual jetty num unavailable",
                            sorted(required - jetty_cols))
                return None
            sql = ("SELECT le.eid, re.eid, COUNT(*) FROM RaJetty j "
                   "JOIN RaContext c ON j.ctx_handle = c.id "
                   "JOIN EndPoint le ON c.endpoint_id = le.id "
                   "JOIN EndPoint re ON j.peer_endpoint_id = re.id "
                   "WHERE j.mode = ? AND j.peer_endpoint_id != 0")
            params: list = [JETTY_MODE_USER_CTL_NORMAL]
            if device_id is not None:
                sql += " AND le.device_id = ?"
                params.append(device_id)
            sql += " GROUP BY le.eid, re.eid"
            counts = {}
            for leid, reid, count in cur.execute(sql, params):
                if leid and reid:
                    counts[(bytes(leid).hex(), bytes(reid).hex())] = count
            logger.info("actual jetty counts per eid pair (RaJetty, mode=3): %s",
                        counts or "empty")
            return counts
        finally:
            conn.close()
    except sqlite3.Error as exc:
        logger.warning("failed to read RaJetty from %s, actual jetty num "
                       "unavailable: %s", sim_db_path, exc)
        return None


def resolve_task_jetty_num(group) -> Optional[int]:
    """从算子组走网任务 meta 解析实际并行 jetty 数 (折算主数据源)。

    按 (lc_eid, rm_eid) 对聚合任务命中的 distinct jetty_id 数: 多 channel 特性
    下同一对 rank 间 N 条并行 channel (各 1 jetty) 在任务 meta 中表现为同一
    eid 对上 N 个不同 jetty_id。这是"实际流程是否用了多 jetty、用了几条"的
    第一手证据 (与 checker 消费 dump ChannelData.jettyId 数组按 task.jettyId
    命中的口径同源), 芯片无关: 不依赖 RaJetty 的 bind 状态 (真实建链路径不调
    RaCtxQpBind, peer_jetty_handle 恒 0), 也不依赖 eid 注册语义 (A6 设备级
    聚合 eid 与任务逐对端 eid 不一致)。死 jetty 不会被任务命中, 天然排除
    通信域销毁重建留下的死行。

    跳过 jetty_id 无效 (None/JETTY_INVALID) 或 eid 全零 (未解析) 的任务;
    取各 eid 对计数的最小值 (保守口径, 折算整体抬升不高估)。无有效任务时
    返回 None (调用方继续 RaJetty/CCU 通道兜底通路)。
    """
    pair_jetties: dict = {}
    for task in group.tasks:
        meta = task.meta
        if meta.jetty_id in (None, JETTY_INVALID):
            continue
        lc_eid = bytes(meta.lc_eid or b"")
        rm_eid = bytes(meta.rm_eid or b"")
        if not (any(lc_eid) and any(rm_eid)):
            continue
        pair_jetties.setdefault((lc_eid.hex(), rm_eid.hex()), set()).add(
            meta.jetty_id)
    if not pair_jetties:
        return None
    return min(len(ids) for ids in pair_jetties.values())


def resolve_ccu_graph_jetty_num(group, graph_tasks) -> Optional[int]:
    """从 CCU 模式成图搬运任务解析实际并行 jetty 数 (CCU 折算主数据源)。

    CCU 模式 SQE 任务为 CCU_GRAPH 占位 (meta 无 jetty/eid, 任务通路必无结果),
    走网搬运由 CCU 指令展开产生, jetty/eid 在成图时按 CcuChannelTab 通道回填
    (ccu_graph_builder._channel_eids) —— 成图搬运任务即"实际流程用了哪些
    通道"的第一手证据, 与 AICPU 任务命中口径同源且模式无关。按无序 eid 对
    聚合 distinct jetty_id 命中, 并关联本 device 通道的 jetty 列表: 每 eid 对
    取 max(distinct 命中数, 命中通道 jetty 列表长度最大值), 覆盖"一 channel
    N jetty"(成图仅命中首 jetty, 以通道列表长度为准) 与"N channel 各 1
    jetty"(以 distinct 命中为准) 两种建链形态; 各 eid 对取最小值 (保守口径,
    与任务通路一致)。未命中任何通道时仅按 distinct 命中计数。

    graph_tasks 为成图后的任务集合 (dep.tasks.values()); None 或本组无
    CCU_GRAPH 任务时返回 None (调用方继续 RaJetty/CCU 通道兜底通路)。
    """
    if graph_tasks is None:
        return None
    if not any(t.meta.task_type == HccLTaskMetaType.CCU_GRAPH
               for t in group.tasks):
        return None
    pair_jetties: dict = {}
    for task in graph_tasks:
        jetty = getattr(task, "jetty_id", JETTY_INVALID)
        if jetty in (None, JETTY_INVALID):
            continue
        src_eid = getattr(task, "src_eid", "") or ""
        dst_eid = getattr(task, "dst_eid", "") or ""
        if not (src_eid and dst_eid):
            continue
        pair = tuple(sorted((src_eid, dst_eid)))
        pair_jetties.setdefault(pair, set()).add(jetty)
    if not pair_jetties:
        return None
    pair_channel_len: dict = {}
    for (src_dev, _die, _chid), info in group.channels.items():
        if src_dev != group.device_id or not info.jetty_ids:
            continue
        if not (any(info.leid) and any(info.reid)):
            continue
        pair = tuple(sorted((info.leid.hex(), info.reid.hex())))
        if pair in pair_jetties:
            pair_channel_len[pair] = max(pair_channel_len.get(pair, 0),
                                         len(info.jetty_ids))
    return min(max(len(ids), pair_channel_len.get(pair, 0))
               for pair, ids in pair_jetties.items())


def _group_has_network(group, graph_tasks) -> bool:
    """算子组是否有走网流量 (空证据告警的门控)。

    优先按成图搬运任务判定 (jetty 有效或 eid 对非空): CCU 模式 SQE meta 无
    jetty/eid, 按 meta 判定会把 CCU 走网算子误判为纯本地算子。graph_tasks
    缺省时回退 SQE meta 口径 (兼容未传图的老调用方)。
    """
    if graph_tasks is not None:
        return any(
            getattr(t, "jetty_id", JETTY_INVALID) not in (None, JETTY_INVALID)
            or (getattr(t, "src_eid", "") and getattr(t, "dst_eid", ""))
            for t in graph_tasks)
    return any(
        t.meta.jetty_id not in (None, JETTY_INVALID)
        or any(t.meta.lc_eid or b"") or any(t.meta.rm_eid or b"")
        for t in group.tasks)


def resolve_actual_jetty_num(group, pair_counts: Optional[dict],
                             graph_tasks=None) -> Optional[int]:
    """从算子组视角解析"实际使用的并行 jetty 数" (多 jetty 折算用)。

    取该组涉及的 eid 对/通道计数中的最小值 (保守口径: 折算把 profile_low 整体
    抬升, 而实际 jetty 数可能逐对端不同, 取最小不高估)。各数据通路均为 proxy
    实际落库结果 (非 env), 按优先级取第一个有结果的:
      - 任务通路 (AICPU 主数据源): resolve_task_jetty_num, 走网任务 meta 按
        eid 对聚合 distinct jetty_id; 仅 runnerdb 可得 (pair_counts 非 None)
        时启用 —— 旧库维持 env 兜底的兼容行为;
      - CCU 图通路 (CCU 主数据源): resolve_ccu_graph_jetty_num, 成图搬运任务
        按 eid 对聚合并关联 CcuChannelTab 通道 jetty 列表 (CCU SQE meta 无
        jetty/eid, 任务通路必无结果);
      - RaJetty 通路 (兜底, 任务 meta 无 jetty/eid 时): pair_counts 中匹配本组
        eid 对的计数; eid 对从 SQE 任务 meta 的 lc_eid/rm_eid 与 ccuChannels
        的 leid/reid 收集 (全零 eid 视为未解析, 跳过);
      - ccuChannels 通路 (SQE jetty 命中): CcuChannelTab.jettyNum (hcomm
        AddChannel 命令实际下发的每 channel jetty 列表), 按任务 jetty_id 命中
        本组在用的通道; 本组无走网任务时该通路不参与 (避免无关通道引入噪声)。
    各通路均无结果时返回 None (调用方区分旧库回退 env / 现代 db 按单 jetty)。
    """
    if pair_counts is not None:
        task_num = resolve_task_jetty_num(group)
        if task_num is not None:
            return task_num
    ccu_num = resolve_ccu_graph_jetty_num(group, graph_tasks)
    if ccu_num is not None:
        return ccu_num
    candidates: list = []
    if pair_counts:
        pairs = set()
        for task in group.tasks:
            lc_eid = bytes(task.meta.lc_eid or b"")
            rm_eid = bytes(task.meta.rm_eid or b"")
            if any(lc_eid) and any(rm_eid):
                pairs.add((lc_eid.hex(), rm_eid.hex()))
        for (src_dev, _die, _chid), info in group.channels.items():
            if src_dev == group.device_id and any(info.leid) and any(info.reid):
                pairs.add((info.leid.hex(), info.reid.hex()))
        candidates.extend(pair_counts[p] for p in pairs if p in pair_counts)

    used_jetty_ids = {t.meta.jetty_id for t in group.tasks
                      if t.meta.jetty_id not in (None, JETTY_INVALID)}
    if used_jetty_ids:
        for (src_dev, _die, _chid), info in group.channels.items():
            if src_dev != group.device_id or not info.jetty_ids:
                continue
            if used_jetty_ids & set(info.jetty_ids):
                candidates.append(len(info.jetty_ids))
    return min(candidates) if candidates else None


def resolve_group_jetty_num(group, pair_counts: Optional[dict],
                            cli_jetty_num: Optional[int] = None,
                            graph_tasks=None) -> tuple:
    """综合确定算子组折算用 jetty 数: 返回 (jetty_num, source, warning)。

    优先级: CLI 显式指定 (调试) > db 实际值 (任务 jettyId 命中 > CCU 图搬运
    命中 > RaJetty > CcuChannelTab, 实际流程第一手证据) > env 落库值
    (OpDetailTab.ubMultiChannelNum, proxy 读 HCCL_UB_MULTI_CHANNEL_NUM,
    仅旧库兜底)。env 表达配置意图: 业务配置了多 jetty 但实际仍单 jetty 建链
    时, 按 env 折算会偏乐观, 故实际值可得时以实际值为准; 两者不一致时
    warning 返回提示文本 (由入口打印)。source ∈ {"cli", "db", "env"}。

    不变量 (fail-closed): 现代 db (RaJetty 表可得, pair_counts 非 None; 或有
    CCU 通道数据) 绝不回退 env —— 各通路均无结果时按 actual=1 折算 (不抬升),
    本组有走网流量 (按成图搬运任务判定, 无图时回退 SQE meta 口径) 则返回
    warning; 纯本地算子折算无消费方, 静默按 1。env 兜底仅限旧库
    (hccl_sim.db/表/列缺失且无 CCU 通道数据), 兼容行为不变。
    """
    if cli_jetty_num:
        return int(cli_jetty_num), "cli", None
    if graph_tasks is not None:
        graph_tasks = list(graph_tasks)
    env_num = int(group.ub_multi_channel_num or 1)
    actual = resolve_actual_jetty_num(group, pair_counts, graph_tasks)
    if actual is not None:
        warning = None
        if actual != env_num:
            warning = (f"HCCL_UB_MULTI_CHANNEL_NUM (opDetails.ubMultiChannelNum)="
                       f"{env_num} but actual jetty num from db={actual}, "
                       f"using actual value {actual}")
        return actual, "db", warning
    db_available = pair_counts is not None or bool(group.channels)
    if db_available:
        warning = None
        if _group_has_network(group, graph_tasks):
            warning = (f"no multi-jetty evidence in db (task jettyId/CCU graph/"
                       f"RaJetty/CcuChannelTab), using single jetty 1 "
                       f"(opDetails.ubMultiChannelNum={env_num})")
        return 1, "db", warning
    return env_num, "env", None


def drop_collection_ops(groups: list) -> tuple:
    """剔除嵌套 warmup/收集算子, 保留主算子轮次。返回 (保留列表, 剔除列表)。
    仅 estimate 性能仿真调用, checker/runner 等插件不走此路径。

    判据对齐 store 侧 PR1279 (store_dump_shm_data.cc 多轮取最小 opIter 为用户
    真实算子) 并推广到多主算子: opIter 是入栈/开始序、endSeq 是出栈/完成序
    (AssignOpIter/AssignOpEndSeq)。用户主算子先开始、后完成, 其执行期
    LaunchWarmupVOperator 再入的同类 warmup/收集算子后开始(opIter 大)、先完成
    (endSeq 小), 即 warmup 嵌套在主算子之内。故 alltoall 系 (V2) 按 (comm,
    device) 分组后, 凡被另一算子嵌套 (y.opIter < x.opIter 且 x.endSeq <
    y.endSeq) 的 x 判为 warmup 剔除, 最外层的主算子保留; 主算子调 N 次保留 N
    个。不依赖数据量/类型; 无 warmup 时不误删主算子; 非 alltoall 系不受影响。
    endSeq 未打标(0, 旧库)时无法判定嵌套, 保守保留。
    """
    by_comm_dev = {}
    for g in groups:
        if g.op_type in V2_OP_TYPES:
            by_comm_dev.setdefault((g.comm_id, g.device_id), []).append(g)
    dropped = []
    for a2a in by_comm_dev.values():
        for x in a2a:
            if x.end_seq == 0:
                continue
            # warmup ⟺ 嵌套于另一算子 y: y 先开始(opIter 小)且后完成(endSeq 大)
            if any(y is not x and y.end_seq != 0
                   and y.op_iter < x.op_iter and x.end_seq < y.end_seq
                   for y in a2a):
                dropped.append(x)
    if not dropped:
        return groups, []
    drop_ids = {id(g) for g in dropped}
    kept = [g for g in groups if id(g) not in drop_ids]
    return kept, dropped


def build_rank_index(db_path: str, ranktable_path: str = None) -> dict:
    """eid(hex) → rank_id 索引 (4.7 节, 对端 rank 解析)。

    优先 runnerdb (db 同目录 hccl_sim.db) 的 RankEidMap 表 (ranktable 解析
    产物, mock-comm 随通信域初始化整体重写, 权威); 表空/文件缺失时回退
    ranktable.json 展开 (rank_list[].rank_id ↔ rank_addr_list[].addr;
    EID 型直译, UBOE 的 IPV4 型转 v4-mapped EID)。
    """
    index = _load_rank_eid_map(os.path.join(
        os.path.dirname(os.path.abspath(db_path)), "hccl_sim.db"))
    if index:
        logger.info("eid→rank index: RankEidMap table %s entries", len(index))
        return index
    if ranktable_path and os.path.isfile(ranktable_path):
        # UBOE 层地址为 addr_type=="IPV4" 点分 IPv4, 需转 v4-mapped EID 串
        # 方可与任务 eid / RankEidMap 表口径一致; 复用 topo_resolver 的转换
        # (惰性导入: 仅回退路径需要, 不引入模块级 simulator 包依赖)
        try:
            from .simulator.topo_resolver import ipv4_to_v4mapped_eid
        except ImportError:
            ipv4_to_v4mapped_eid = None
        try:
            with open(ranktable_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            for rank_entry in data.get("rank_list", []):
                rank_id = rank_entry.get("rank_id")
                for level in rank_entry.get("level_list", []):
                    for addr in level.get("rank_addr_list", []):
                        addr_type = addr.get("addr_type")
                        raw_addr = str(addr.get("addr", ""))
                        if addr_type == "EID":
                            eid = raw_addr.lower()
                        elif addr_type == "IPV4" and ipv4_to_v4mapped_eid is not None:
                            eid = ipv4_to_v4mapped_eid(raw_addr)
                        else:
                            continue
                        if eid and rank_id is not None:
                            index[eid] = rank_id
            if index:
                logger.info("eid→rank index: ranktable.json fallback %s entries",
                            len(index))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("failed to parse ranktable: %s (%s)", ranktable_path, exc)
    return index


def load_op_executions(db_path: str,
                       target_device: Optional[int] = None) -> list:
    """读取 db, 返回按 (commId, opIter, deviceId) 组织的单 rank 算子执行分组。"""
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        cur = conn.cursor()
        cur.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name LIKE 'OpTaskTab_P_%'")
        task_tables = sorted(
            ((int(name[len("OpTaskTab_P_"):]), name) for (name,) in cur.fetchall()),
            key=lambda t: t[0])

        detail_rows = _load_op_detail_rows(cur)
        if not detail_rows:
            logger.warning("OpDetailTab is empty: %s", db_path)
            return []

        devices = []
        for row in detail_rows:
            if row[1] not in devices:
                devices.append(row[1])
        chosen = target_device if target_device is not None else devices[0]
        if target_device is not None and chosen not in devices:
            logger.warning("target device %s not in OpDetailTab, using first device %s",
                           target_device, devices[0])
            chosen = devices[0]
        other = [d for d in devices if d != chosen]
        if other:
            logger.info("db has multi-device data %s, single-rank graph "
                        "building keeps only device %s (section 4.6)",
                        devices, chosen)

        channels = _load_channels(cur, chosen)
        instr_spaces = _load_instr_spaces(cur, chosen)

        groups = []
        for (op_detail_id, device_id, rank_id, comm_id, op_iter, stream_id,
             rank_size, dev_type, op_detail_blob, algorithm_name,
             ub_multi_channel_num, end_seq) in detail_rows:
            if device_id != chosen:
                continue
            op_type = count = v1_data_type = reduce_op = 0
            send_count = recv_count = send_dt = recv_dt = 0
            if op_detail_blob is not None and len(op_detail_blob) >= OP_DETAIL_LEN:
                (op_type, count, v1_data_type, reduce_op,
                 send_count, recv_count, send_dt, recv_dt) = \
                    _decode_op_detail(bytes(op_detail_blob))
            else:
                logger.warning("invalid opDetail BLOB, opDetailId=%s", op_detail_id)
            group = OpExecutionGroup(
                comm_id=comm_id, op_iter=op_iter, op_detail_id=op_detail_id,
                device_id=device_id, rank_id=rank_id, rank_size=rank_size,
                dev_type=dev_type if dev_type is not None else 0,
                main_stream_id=stream_id, op_type=op_type, data_size=count,
                data_type=v1_data_type, reduce_op=reduce_op,
                mem_info=_load_mem_info(cur, op_detail_id),
                channels=channels, instr_spaces=instr_spaces,
                algorithm_name=(algorithm_name or ""),
                # 旧库无该列 (None) 或历史零值一律按 1 (不使能多 jetty) 处理
                ub_multi_channel_num=int(ub_multi_channel_num or 1),
                send_count=send_count, recv_count=recv_count,
                send_data_type=send_dt, recv_data_type=recv_dt,
                # 旧库无该列 (None) 按 0 (未打标) 处理
                end_seq=int(end_seq or 0))
            group.tasks = _load_group_tasks(cur, task_tables, op_detail_id)
            groups.append(group)
        return groups
    finally:
        conn.close()
