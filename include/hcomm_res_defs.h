/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef HCOMM_RES_DEFS_H
#define HCOMM_RES_DEFS_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include <arpa/inet.h>
#include "securec.h"

#ifdef __cplusplus
extern "C" {
#endif // __cplusplus

// 用宏而非 static const：该值被用作数组维，C 下需要整型常量表达式（static const 非编译期常量）。
#define COMM_ADDR_EID_LEN 16U

typedef int32_t HcommResult;

typedef enum {
    HCOMM_SUCCESS = 0,       /**< success */
    HCOMM_E_PARA = 1,        /**< parameter error */
    HCOMM_E_PTR = 2,         /**< empty pointer */
    HCOMM_E_MEMORY = 3,      /**< memory error */
    HCOMM_E_INTERNAL = 4,    /**< internal error */
    HCOMM_E_NOT_SUPPORT = 5, /**< not support feature */
    HCOMM_E_NOT_FOUND = 6    /**< not found specific resource */
} HcommResultDef;

/* 网络设备句柄 */
typedef void* EndpointHandle;

/**
 * @brief 内存句柄类型（不透明结构）
 */
typedef void* HcommMemHandle;

typedef void* HcommSocket;

#ifndef CHANNEL_HANDLE_DEFINED
#define CHANNEL_HANDLE_DEFINED
/**
 * @brief 通道句柄类型
 */
typedef uint64_t ChannelHandle;
#endif

#ifndef THREAD_HANDLE_DEFINED
#define THREAD_HANDLE_DEFINED
/**
 * @brief 线程句柄类型
 */
typedef uint64_t ThreadHandle;
#endif

/**
 * @brief 线程类型枚举
 */
typedef enum {
    THREAD_TYPE_INVALID = -1,
    THREAD_TYPE_TS = 0,
    THREAD_TYPE_CPU = 1, ///< HOST CPU 线程（HostDpu kernel，1 thread 1 kernel）
} ThreadType;

static const uint32_t HCOMM_THREAD_CONFIG_MAGIC_WORD = 0x0f0f0f2f;
static const uint32_t HCOMM_THREAD_CONFIG_VERSION = 1;

typedef struct {
    uint32_t version;
    uint32_t magicWord;
    uint32_t size;
    uint32_t reserved;
} CommAbiHeader;

typedef struct {
    CommAbiHeader header;
    uint16_t notifyNumPerThread;
    uint8_t reserved[14];
} ThreadConfig;

static inline HcommResult ThreadConfigInit(ThreadConfig* config, uint32_t num)
{
    const HcommResult nullPointerErr = (HcommResult)2; // 对齐HCCL_E_PTR
    const HcommResult internalErr = (HcommResult)4;    // 对齐HCCL_E_INTERNAL

    if (config == NULL) {
        return nullPointerErr;
    }

    for (uint32_t idx = 0; idx < num; ++idx) {
        errno_t memRet = memset_s(config, sizeof(ThreadConfig), 0, sizeof(ThreadConfig));
        if (memRet != EOK) {
            return internalErr;
        }
        config->header.version = HCOMM_THREAD_CONFIG_VERSION;
        config->header.magicWord = HCOMM_THREAD_CONFIG_MAGIC_WORD;
        config->header.size = sizeof(ThreadConfig);
        config->header.reserved = 0;
        config->notifyNumPerThread = 0;
        ++config;
    }

    return 0;
}

/**
 * @brief 通信引擎类型枚举
 */
typedef enum {
    COMM_ENGINE_RESERVED = -1, ///< 保留的通信引擎
    COMM_ENGINE_CPU = 0,       ///< HOST CPU引擎
    COMM_ENGINE_CPU_TS = 1,    ///< HOST CPU TS引擎
    COMM_ENGINE_AICPU = 2,     ///< AICPU引擎
    COMM_ENGINE_AICPU_TS = 3,  ///< AICPU TS引擎
    COMM_ENGINE_AIV = 4,       ///< AIV引擎
    COMM_ENGINE_CCU = 5,       ///< CCU引擎
} CommEngine;

/**
 * @brief 通信协议类型枚举
 */
typedef enum {
    COMM_PROTOCOL_RESERVED = -1,                  ///< 保留协议类型
    COMM_PROTOCOL_HCCS = 0,                       ///< HCCS协议
    COMM_PROTOCOL_ROCE = 1,                       ///< RDMA over Converged Ethernet
    COMM_PROTOCOL_PCIE = 2,                       ///< PCIE协议
    COMM_PROTOCOL_SIO = 3,                        ///< SIO协议
    COMM_PROTOCOL_UB_CTP = 4,                     ///< 华为统一总线UB_CTP
    COMM_PROTOCOL_UBC_CTP = COMM_PROTOCOL_UB_CTP, ///< 兼容旧协议名UBC_CTP
    COMM_PROTOCOL_UBC_TP = 5,                     ///< 华为统一总线UBC_TP
    COMM_PROTOCOL_UB_MEM = 6,                     ///< UB_MEM
    COMM_PROTOCOL_UBOE = 7,                       ///< UBoE
    COMM_PROTOCOL_HCCS_ONLY = 8,                  ///< 一卡双DIE使用HCCS
    COMM_PROTOCOL_UB_RTP = 9,                     ///< UB_RTP
    COMM_PROTOCOL_UBG = COMM_PROTOCOL_UB_RTP,     ///< 兼容旧协议名UBG
} CommProtocol;

/**
 * @brief 通信设备地址类别
 */
typedef enum {
    COMM_ADDR_TYPE_RESERVED = -1, ///< 保留地址类型
    COMM_ADDR_TYPE_IP_V4 = 0,     ///< IPv4地址类型
    COMM_ADDR_TYPE_IP_V6 = 1,     ///< IPv6地址类型
    COMM_ADDR_TYPE_ID = 2,        ///< ID地址类型
    COMM_ADDR_TYPE_EID = 3,       ///< EID地址类型
    COMM_ADDR_TYPE_GID = 4,       ///< GID地址类型
} CommAddrType;

/**
 * @brief GID 字符串长度限制（均包含结尾 '\0'）
 * @note HCOMM_HCA_NAME_MAX_LEN：hca_name 部分的最大长度，含 '\0'，即最多 63 个可见字符
 * @note HCOMM_HCA_NAME_GID_INDEX_MAX_LEN：完整 "hca_name:gid_index" 的最大长度，含 '\0'，
 *       即最多 127 个可见字符；解析时从 hcaNameGidIndex 开始读，遇到 '\0' 或读满
 *       HCOMM_HCA_NAME_GID_INDEX_MAX_LEN 字节即停止，未在限长内遇到 '\0' 视为非法
 */
#define HCOMM_HCA_NAME_MAX_LEN 64U
#define HCOMM_HCA_NAME_GID_INDEX_MAX_LEN 128U

/**
 * @brief 通信设备地址描述结构体
 * @note 支持CommAddrType的扩展，地址最大长度36字节
 * @note 强制 4 字节对齐：GID 的 const char* 成员按自然对齐会把 CommAddr 撑到 48B/align 8；
 *       这里保持 CommAddr 40B/align 4，指针成员位于 offset 4（4 字节对齐，非 8 字节对齐）。
 *       禁止取 &commAddr.hcaNameGidIndex 传给按 8 字节对齐访问的接口。
 * @note hcaNameGidIndex 为gid字符串的指针，不拥有字符串；字符串必须 NUL 结尾（或在
 *       HCOMM_HCA_NAME_GID_INDEX_MAX_LEN 内遇到 '\0'），且生命周期覆盖 CommAddr 的所有使用方。
 */
#pragma pack(push, 4)
typedef struct {
    CommAddrType type; ///< 通信地址类别
    union {
        uint8_t raws[36];               ///< 通用数据
        struct in_addr addr;            ///< IPv4地址结构
        struct in6_addr addr6;          ///< IPv6地址结构
        uint32_t id;                    ///< 标识
        uint8_t eid[COMM_ADDR_EID_LEN]; ///< EID地址类型
        const char* hcaNameGidIndex;    ///< GID地址类型
    };
} CommAddr;
#pragma pack(pop)

/**
 * @brief 通信设备Endpoint位置类型枚举
 */
typedef enum {
    ENDPOINT_LOC_TYPE_RESERVED = -1, ///< 保留的Endpoint位置
    ENDPOINT_LOC_TYPE_DEVICE = 0,    ///< Endpoint在Device上
    ENDPOINT_LOC_TYPE_HOST = 1,      ///< Endpoint在Host上
} EndpointLocType;

/**
 * @brief Endpoint位置类型结构体
 * @note 支持EndpointLocType的扩展，最大60字节内容
 */
typedef struct {
    EndpointLocType locType; ///< Endpoint的位置类别
    union {
        uint8_t raws[60]; ///< 通用数据
        struct {
            uint32_t devPhyId;    ///< 设备物理Id
            uint32_t superDevId;  ///< 超节点deviceId
            uint32_t serverIdx;   ///< Server的索引
            uint32_t superPodIdx; ///< 超节点位置索引
        } device;                 ///< 当locType为DEVICE时使用
        struct {
            uint32_t id; ///< 普通Id，当locType为HOST等时可能使用
        } host;
    };
} EndpointLoc;

/**
 * @brief 通信设备端点描述结构体
 */
typedef struct {
    CommProtocol protocol; ///< 通信协议
    CommAddr commAddr;     ///< 通信地址
    EndpointLoc loc;       ///< Endpoint的位置信息
    union {
        uint8_t raws[52]; ///< 通用数据
    };
} EndpointDesc;

#ifdef __cplusplus
static_assert(sizeof(CommAddr) == 40, "CommAddr must stay 40 bytes");
static_assert(alignof(CommAddr) == 4, "CommAddr must stay 4-byte aligned");
static_assert(sizeof(EndpointDesc) == 160, "EndpointDesc must stay 160 bytes");
static_assert(alignof(EndpointDesc) == 4, "EndpointDesc must stay 4-byte aligned");
#endif

/**
 * @enum CommMemType
 * @brief 内存类型枚举定义
 */
typedef enum {
    COMM_MEM_TYPE_INVALID = -1, ///< 无效的内存类别
    COMM_MEM_TYPE_DEVICE = 0,   ///< 设备侧内存（如NPU等）
    COMM_MEM_TYPE_HOST = 1,     ///< 主机侧内存
    COMM_MEM_TYPE_CCU = 2,      ///< CCU资源空间
} CommMemType;

/**
 * @brief 内存段元数据描述结构体
 */
typedef struct {
    CommMemType type; ///< 内存物理位置类型，参见CommMemType
    void* addr;       ///< 内存地址
    uint64_t size;    ///< 内存区域字节数
} CommMem;

/**
 * @enum HcommMemMapType
 * @brief Host内存映射方式
 */
typedef enum {
    HCOMM_MEM_MAP_DEFAULT = 0, ///< 映射为Device可访问（默认）
    HCOMM_MEM_MAP_PINNED = 1,  ///< 映射并将非锁页内存转为锁页，仅ACL路径支持
} HcommMemMapType;

/**
 * @brief 内存注册标签（memTag）长度上限，HcommMemReg 入参校验使用
 */
static const uint32_t HCOMM_RES_TAG_MAX_LEN = 255U;

/**
 * @brief 套接字角色
 */
typedef enum {
    HCOMM_SOCKET_ROLE_RESERVED = -1, ///< 保留的套接字角色
    HCOMM_SOCKET_ROLE_CLIENT = 0,    ///< 客户端角色，用于发起连接
    HCOMM_SOCKET_ROLE_SERVER = 1,    ///< 服务器角色，用于监听连接
} HcommSocketRole;

/**
 * @brief 初始化EndpointDesc结构体
 *
 * @param[inout] endpoint 返回的端点描述参数
 * @param[in] num 描述数量
 * @return HcommResult 执行结果状态码
 */
static inline HcommResult EndpointDescInit(EndpointDesc* endpoint, uint32_t num)
{
    const HcommResult hcommEPointer = (HcommResult)2; // 对齐HCCL_E_PTR

    for (uint32_t idx = 0; idx < num; ++idx) {
        if (endpoint == NULL) {
            return hcommEPointer;
        }

        // 用0xFF填充整个结构体
        (void)memset_s(endpoint, sizeof(EndpointDesc), 0xFF, sizeof(EndpointDesc));

        // 显式设置关键字段为无效值
        endpoint->protocol = COMM_PROTOCOL_RESERVED;
        endpoint->commAddr.type = COMM_ADDR_TYPE_RESERVED;
        endpoint->loc.locType = ENDPOINT_LOC_TYPE_RESERVED;
        ++endpoint; // 移动到下一个描述符
    }

    return 0;
}

/**
 * @brief 底层特性枚举定义
 */
typedef enum {
    HCOMM_ENDPOINT_FEATURE_INVALID = -1,
    HCOMM_ENDPOINT_FEATURE_NDA = 0, // NPU Direct RDMA Async 特性
    HCOMM_ENDPOINT_FEATURE_PROXY_INLINEREDUCE = 1,
    HCOMM_ENDPOINT_FEATURE_INLINE_REDUCE = HCOMM_ENDPOINT_FEATURE_PROXY_INLINEREDUCE,
    HCOMM_ENDPOINT_FEATURE_NDA_INLINEREDUCE = 2,
    HCOMM_ENDPOINT_FEATURE_PROXY = 3,
} HcommEndpointFeatureType;

// 支持获取的底层资源类型
typedef enum {
    THREAD_RES_TYPE_INVALID = -1,
    THREAD_RES_TYPE_STREAM = 0,
} ThreadResType;

#ifdef __cplusplus
}
#endif // __cplusplus

#endif // HCOMM_RES_DEFS_H
