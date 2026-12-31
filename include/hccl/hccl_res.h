/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef HCCL_RES_H
#define HCCL_RES_H

#include <stdint.h>
#include "acl/acl_rt.h"
#include "hccl_types.h"
#include "hcomm_res_defs.h"
#include "hccl_channel.h"

#ifdef __cplusplus
extern "C" {
#endif // __cplusplus

/// HCCL资源标识最大长度（字节）
const uint32_t HCCL_RES_TAG_MAX_LEN = 255;

/**
 * @name 通信内存获取
 * @{
 */
/**
 * @brief 获取通信域中的Hccl缓存(HCCL Buffer)
 * @param[in] comm 通信域句柄
 * @param[out] buffer Hccl缓存地址
 * @param[out] size Hccl缓存大小
 * @return HcclResult 执行结果状态码
 * @warning 重要约束：
 * 1. 返回的buffer内存由库内管理，调用者严禁释放
 * 2. 并发查询该接口安全，不代表buffer内容可被多线程并行读写
 * 3. Ascend 960DT系列产品和Ascend 950PR&950DT系列产品支持多线程并发调用，Atlas A2系列与Atlas
 * A3系列产品不支持多线程并发调用； 通信域销毁（HcclCommDestroy）不得与本接口并发
 */
extern HcclResult HcclGetHcclBuffer(HcclComm comm, void** buffer, uint64_t* size);

/**
 * @name 清零通信内存获取
 * @{
 */
/**
 * @brief 获取通信域中的已清零Hccl缓存(HCCL Buffer)
 * @param[in] comm 通信域句柄
 * @param[out] buffer Hccl缓存地址
 * @param[out] size Hccl缓存大小
 * @return HcclResult 执行结果状态码
 * @warning 重要约束：返回的buffer内存由库内管理，调用者严禁释放
 * @note 该接口不在多线程并发支持范围内（其内部含设备内存清零写动作）；
 *       如需并发使用须由调用方自行保证串行或同步
 */
extern HcclResult HcclGetHcclBufferCleared(HcclComm comm, void** buffer, uint64_t* size);

/**
 * @defgroup 通信引擎资源管理
 * @{
 */

/**
 * @brief 获取通信线程资源
 *
 * @param[in] comm 通信域句柄
 * @param[in] engine 通信引擎类型
 * @param[in] threadNum 线程数量
 * @param[in] notifyNumPerThread 每线程的通知数量
 * @param[out] threads 返回的线程句柄
 * @return HcclResult 执行结果状态码
 */
extern HcclResult HcclThreadAcquire(
    HcclComm comm, CommEngine engine, uint32_t threadNum, uint32_t notifyNumPerThread, ThreadHandle* threads);

/**
 * @brief 获取通信线程资源
 *
 * @param[in] comm 通信域句柄
 * @param[in] engine 通信引擎类型
 * @param[in] threadNum 线程数量
 * @param[in] type 线程类型
 * @param[in] config 每线程的config
 * @param[out] threads 返回的线程句柄
 * @return HcclResult 执行结果状态码
 * @note config 的大小需要保证与 threadNum 长度一致
 */
extern HcclResult HcclThreadAcquireWithConfig(
    HcclComm comm, CommEngine engine, uint32_t threadNum, ThreadType type, const ThreadConfig* config,
    ThreadHandle* threads);

/**
 * @brief 基于已有rts stream获取指定notifyNum的通信线程资源
 * @param[in] comm 通信域句柄
 * @param[in] engine 通信引擎类型
 * @param[in] stream stream句柄
 * @param[in] notifyNum 通知数量
 * @param[out] thread 返回的线程句柄
 * @note 当前适用于CPU_TS场景
 * @return HcclResult 执行结果状态码
 */
extern HcclResult HcclThreadAcquireWithStream(
    HcclComm comm, CommEngine engine, aclrtStream stream, uint32_t notifyNum, ThreadHandle* thread);

/**
 * @brief 将Thread资源导出到指定通信引擎上
 * @param[in] comm 通信域句柄
 * @param[in] threadNum 待导出的通信线程数量
 * @param[in] threads Thread句柄列表
 * @param[in] dstCommEngine 目标通信引擎
 * @param[out] exportedThreads 导出的Thread列表
 * @return HcclResult 执行结果状态码
 * @note 导出到目标通信引擎之后，在目标通信引擎直接引用，不需要导入操作
 */
extern HcclResult HcclThreadExportToCommEngine(
    HcclComm comm, uint32_t threadNum, const ThreadHandle* threads, CommEngine dstCommEngine,
    ThreadHandle* exportedThreads);

typedef enum {
    HCCL_DED_THREAD_TYPE_INVALID = -1,
    HCCL_DED_THREAD_TYPE_AICPU_LAUNCH = 0,
    HCCL_DED_THREAD_TYPE_AICPU_LAUNCH_GE = 1,
    HCCL_DED_THREAD_TYPE_AICPU_ORDER_LAUNCH_OPBASE = 2,
    HCCL_DED_THREAD_TYPE_AICPU_ORDER_LAUNCH_ACLGRAPH = 3,
    HCCL_DED_THREAD_TYPE_AICPU_ORDER_LAUNCH_GE = 4,
    HCCL_DED_THREAD_TYPE_AICPU_ORDER_LAUNCH_DEVICE = 5
} HcclDedicatedThreadType;

/**
 * @brief 申请专用thread
 * @param[in] comm 通信域句柄
 * @param[in] useType 专用线程使用类型(HCCL_DED_THREAD_TYPE_AICPU_LAUNCH等)
 * @param[in] notifyNumPerThread 每线程的通知数量
 * @param[out] thread 返回的线程句柄
 * @return HcclResult 执行结果状态码
 * @note 内部逻辑：先判断通信域中是否已存在该useType对应的专用线程，
 *       若存在则直接返回，不存在则调用HcommThreadAlloc创建并缓存(图模式下不创建直接返回0)
 *       针对HCCL_DED_THREAD_TYPE_AICPU_LAUNCH的thread，前4个notify已被使用
 *       notify0和notify3供HCCL使用，notify1和notify2供MC2使用
 */
extern HcclResult HcclDedicatedThreadAcquire(
    HcclComm comm, HcclDedicatedThreadType useType, uint32_t notifyNumPerThread, ThreadHandle* thread);

/** @} */ // 通信引擎资源管理

/**
 * @defgroup 通信引擎上下文管理接口（编程控制面可选接口）
 * @{
 */

/**
 * @brief 创建算子通信引擎上下文
 * @param[in] comm 通信域句柄
 * @param[in] ctxTag 引擎标签（最大字符长度为HCCL_RES_TAG_MAX_LEN）
 * @param[in] engine 通信引擎类型
 * @param[in] size ctx内存大小
 * @param[out] ctx 通信引擎上下文
 * @return HcclResult 执行结果状态码
 */
extern HcclResult HcclEngineCtxCreate(HcclComm comm, const char* ctxTag, CommEngine engine, uint64_t size, void** ctx);

/**
 * @brief 获取算子通信引擎上下文
 * @param[in] comm 通信域句柄
 * @param[in] ctxTag 引擎标签（最大字符长度为HCCL_RES_TAG_MAX_LEN）
 * @param[in] engine 通信引擎类型
 * @param[out] ctx 通信引擎上下文
 * @param[out] size ctx内存大小
 * @return HcclResult 执行结果状态码
 * @note 使用者可先查询ctx是否已存在，再决定是否重新申请ctx地址
 * @warning 重要约束：接口内部查表互斥仅保护查询过程；返回的ctx在查询和后续使用期间，
 * 对应通信引擎上下文不得被销毁或释放；ctx使用期间不得销毁通信域，
 * 通信域销毁（HcclCommDestroy）不得与本接口并发
 */
extern HcclResult HcclEngineCtxGet(HcclComm comm, const char* ctxTag, CommEngine engine, void** ctx, uint64_t* size);

/**
 * @brief 拷贝算子通信引擎上下文
 * @param[in] comm 通信域句柄
 * @param[in] engine 通信引擎类型
 * @param[in] ctxTag 引擎标签（最大字符长度为HCCL_RES_TAG_MAX_LEN）
 * @param[in] srcCtx 拷贝的源引擎
 * @param[in] size 拷贝的ctx内存大小
 * @param[in] dstCtxOffset 拷贝的ctx地址偏移
 * @return HcclResult 执行结果状态码
 * @note 1、目标ctx通过ctxTag获取
 */
extern HcclResult HcclEngineCtxCopy(
    HcclComm comm, CommEngine engine, const char* ctxTag, const void* srcCtx, uint64_t size, uint64_t dstCtxOffset);

/**
 * @brief 销毁通信引擎资源上下文
 * @param[in] comm 通信域句柄
 * @param[in] ctxTag 引擎标签（最大字符长度为HCCL_RES_TAG_MAX_LEN）
 * @param[in] engine 通信引擎类型
 * @return HcclResult 执行结果状态码
 */
extern HcclResult HcclEngineCtxDestroy(HcclComm comm, const char* ctxTag, CommEngine engine);

/**
 * @brief 向通信域注册内存
 * @param[in] comm 通信域句柄
 * @param[in] memTag 内存字符串标签，以"\0"结尾，最大字符长度为HCCL_RES_TAG_MAX_LEN
 * @param[in] mem 内存信息
 * @param[out] memHandle 注册内存句柄
 * @return HcclResult 执行结果状态码
 * @note 通信域内以memTag作为key存储该内存。
 * @warning
 */
extern HcclResult HcclCommMemReg(HcclComm comm, const char* memTag, const CommMem* mem, HcclMemHandle* memHandle);

typedef aclrtStream ThreadResTypeStream;

/**
 * @brief 获取Thread底层资源信息
 * @param[in] comm 通信域句柄
 * @param[in] thread 线程句柄(软件抽象)
 * @param[in] resType 底层资源类型(如Stream)
 * @param[in] infoLen 目标资源信息长度
 * @param[out] info 资源信息输出缓冲区
 * @warning 调用者必须确保
 *   1. infoLen参数必须等于目标资源类型的大小
 *   2. info缓冲区必须按资源类型对齐且可写
 * @code {.c}
 * ThreadResTypeStream stream;
 * uint32_t size = sizeof(ThreadResTypeStream); // 必须等于目标类型大小
 * HcclThreadResGetInfo(comm, thread, ThreadResType::THREAD_RES_TYPE_STREAM, size, &stream);
 * @endcode
 * @return HcclResult 执行结果状态码
 */
extern HcclResult
HcclThreadResGetInfo(HcclComm comm, ThreadHandle thread, ThreadResType resType, uint32_t infoLen, void** info);

/**
 * @brief 获取卡住检测计数器的 device 地址
 * @param[in] comm 通信域句柄
 * @param[out] headOpCounterAddr 头计数器 device 地址（未开启返回 0）
 * @param[out] tailOpCounterAddr 尾计数器 device 地址（未开启返回 0）
 * @param[out] addOneMemAddr 常量 1 的 device 地址（未开启返回 0）
 * @return HcclResult 执行结果状态码
 * @note 未开启或者获取异常时全部返回 0
 * @warning 返回的地址仅在 comm 存活期间有效，comm 销毁后不得继续使用。
 * @warning 不得与 HcclCommDestroy 并发调用。
 */
extern HcclResult HcclStuckDetectGetCounterAddr(
    HcclComm comm, uint64_t* headOpCounterAddr, uint64_t* tailOpCounterAddr, uint64_t* addOneMemAddr);

#ifdef __cplusplus
}
#endif // __cplusplus
#endif
