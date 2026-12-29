/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "topo_addr_info.h"
#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <syslog.h>
#include <sys/stat.h>
#include "hal.h"
#include "rank_info_types.h"
#include "topo.h"
#include "topo_addr_info_perf.h"
#include "product_card.h"
#include "product_server.h"
#include "product_pod.h"
#include "topo_addr_info_log.h"

#define MAX_DUMP_FILE_LEN (256)
#define DEFAULT_RANKINFO_FILE_PATH "/etc/hccl_rootinfo.json"
#define DEFAULT_RANKINFO_SIZE (4096)

typedef int (*GetSizeFuncType)(size_t* size);

typedef int (*GetRootinfoFuncType)(int npu_id, unsigned int mainboard_id, void* buf, size_t* len);

typedef struct {
    uint32_t mainboard_id;
    GetSizeFuncType get_size_func;
} GetSizeFuncTable;

typedef struct {
    uint32_t mainboard_id;
    GetRootinfoFuncType get_rootinfo_func;
} GetRootinfoFuncTable;

static GetSizeFuncTable g_get_size_func_table[] = {
    {MAIN_BOARD_ID_CARD_NOMESH, GetCardRankInfoLen},
    {MAIN_BOARD_ID_CARD_2PMESH, GetCardRankInfoLen},
    {MAIN_BOARD_ID_CARD_4PMESH, GetCardRankInfoLen},
    {MAIN_BOARD_ID_SERVER_8PMESH, ServerGetRootinfoLen},
    {MAIN_BOARD_ID_SERVER_TYPE1, ServerGetRootinfoLen},
    {MAIN_BOARD_ID_SERVER_550EL_100, ServerGetRootinfoLen},
    {MAIN_BOARD_ID_SERVER_550EL_200, ServerGetRootinfoLen},
    {MAIN_BOARD_ID_SERVER_550EL_100_2, ServerGetRootinfoLen},
    {MAIN_BOARD_ID_SERVER_650E_4P, ServerGetRootinfoLen},
    {MAIN_BOARD_ID_SERVER_8PMESH_UBOE, ServerGetRootinfoLen},
    {MAIN_BOARD_ID_SERVER_8PMESH_NOSP, ServerGetRootinfoLen},
    {MAIN_BOARD_ID_SERVER_8PMESH_NOSP_UBOE, ServerGetRootinfoLen},
    {MAIN_BOARD_ID_SERVER_350L, ServerGetRootinfoLen},
    {MAIN_BOARD_ID_POD, PodGetRootinfoLen},
    {MAIN_BOARD_ID_POD_2D, PodGetRootinfoLen},
    {MAIN_BOARD_ID_POD_FLEX, ServerGetRootinfoLen},
    {MAIN_BOARD_ID_POD_FLEX_RTP, ServerGetRootinfoLen},
};

static GetSizeFuncTable g_get_size_func_table_a6[] = {
    {MAIN_BOARD_ID_A6_SERVER, ServerGetRootinfoLen},
    {MAIN_BOARD_ID_A6_SERVER_ROCE_UBG, ServerGetRootinfoLen},
    {MAIN_BOARD_ID_A6_POD_UBG, ServerGetRootinfoLen},
    {MAIN_BOARD_ID_A6_POD_ROCE, ServerGetRootinfoLen},
    {MAIN_BOARD_ID_A6_POD_ROCE_1P6T_SU2, ServerGetRootinfoLen},
};

static GetRootinfoFuncTable g_get_rootinfo_func_table[] = {
    {MAIN_BOARD_ID_CARD_NOMESH, GetCardRankInfo},
    {MAIN_BOARD_ID_CARD_2PMESH, GetCardRankInfo},
    {MAIN_BOARD_ID_CARD_4PMESH, GetCardRankInfo},
    {MAIN_BOARD_ID_SERVER_8PMESH, ServerGetRootinfo},
    {MAIN_BOARD_ID_SERVER_TYPE1, ServerGetRootinfo},
    {MAIN_BOARD_ID_SERVER_550EL_100, ServerGetRootinfo},
    {MAIN_BOARD_ID_SERVER_550EL_200, ServerGetRootinfo},
    {MAIN_BOARD_ID_SERVER_550EL_100_2, ServerGetRootinfo},
    {MAIN_BOARD_ID_SERVER_650E_4P, ServerGetRootinfo},
    {MAIN_BOARD_ID_SERVER_8PMESH_UBOE, ServerGetRootinfo},
    {MAIN_BOARD_ID_SERVER_8PMESH_NOSP, ServerGetRootinfo},
    {MAIN_BOARD_ID_SERVER_8PMESH_NOSP_UBOE, ServerGetRootinfo},
    {MAIN_BOARD_ID_SERVER_350L, ServerGetRootinfo},
    {MAIN_BOARD_ID_POD, PodGetRootinfo},
    {MAIN_BOARD_ID_POD_2D, PodGetRootinfo},
    {MAIN_BOARD_ID_POD_FLEX, ServerGetRootinfo},
    {MAIN_BOARD_ID_POD_FLEX_RTP, ServerGetRootinfo},
};

static GetRootinfoFuncTable g_get_rootinfo_func_table_a6[] = {
    {MAIN_BOARD_ID_A6_SERVER, ServerGetRootinfo},
    {MAIN_BOARD_ID_A6_SERVER_ROCE_UBG, ServerGetRootinfo},
    {MAIN_BOARD_ID_A6_POD_UBG, ServerGetRootinfo},
    {MAIN_BOARD_ID_A6_POD_ROCE, ServerGetRootinfo},
    {MAIN_BOARD_ID_A6_POD_ROCE_1P6T_SU2, ServerGetRootinfo},
};

int TopoAddrInfoGetSize(int phyId, size_t* size)
{
    TopoLogInit(); /* 懒初始化日志，全部下游共用 */
    if (size == NULL) {
        TOPO_ERR("TopoAddrInfoGetSize: size is NULL");
        return -1;
    }

    struct stat st;
    if (stat(DEFAULT_RANKINFO_FILE_PATH, &st) == 0) {
        (*size) = st.st_size;
        return 0;
    }

    uint32_t mainboard_id = 0;
    int ret = hal_get_mainboard_id(phyId, &mainboard_id);
    if (ret != 0) {
        TOPO_ERR("hal_get_mainboard_id failed, NPU phyId %d", phyId);
        return ret;
    }

    ProductForm productForm = hal_get_product_form();
    const GetSizeFuncTable* table = NULL;
    size_t tableNum = 0;
    if (productForm == PRODUCT_FORM_A6) {
        table = g_get_size_func_table_a6;
        tableNum = sizeof(g_get_size_func_table_a6) / sizeof(g_get_size_func_table_a6[0]);
    } else if (productForm == PRODUCT_FORM_DEFAULT) {
        table = g_get_size_func_table;
        tableNum = sizeof(g_get_size_func_table) / sizeof(g_get_size_func_table[0]);
    } else {
        TOPO_ERR("TopoAddrInfoGetSize: get product form failed, product form %d", productForm);
        return -1;
    }
    for (size_t i = 0; i < tableNum; i++) {
        if (table[i].mainboard_id == mainboard_id) {
            return table[i].get_size_func(size);
        }
    }
    TOPO_ERR("TopoAddrInfoGetSize:MainBoardId %d not found in g_get_size_func_table, use default", mainboard_id);
    (*size) = DEFAULT_RANKINFO_SIZE;
    return 0;
}

static int PassThroughTopoFilePath(char* filePath, size_t bufSize)
{
    return GetTopoFilePathFromFile(DEFAULT_RANKINFO_FILE_PATH, filePath, bufSize);
}

/**
 *  获取拓扑文件路径
 */
int TopoAddrInfoGetTopoFilePath(int phyId, char* filePath, size_t bufSize)
{
    TopoLogInit(); /* 懒初始化日志，全部下游共用 */
    if (filePath == NULL) {
        TOPO_ERR("TopoAddrInfoGetTopoFilePath: filePath is NULL");
        return -1;
    }
    // 优先从/etc/hccl_rootinfo.json中读取
    int ret = PassThroughTopoFilePath(filePath, bufSize);
    if (ret == 0) {
        return ret;
    }
    uint32_t mainboard_id = 0;
    ret = hal_get_mainboard_id(phyId, &mainboard_id);
    if (ret != 0) {
        TOPO_ERR("hal_get_mainboard_id failed, NPU phyId %d", phyId);
        return ret;
    }
    struct dcmi_spod_info spod_info;
    ret = hal_get_spod_info(phyId, &spod_info);
    if (ret != 0) {
        return TopoGetFilePath(mainboard_id, TOPO_TYPE_IGNORE, filePath, bufSize);
    }
    return TopoGetFilePath(mainboard_id, spod_info.super_pod_type, filePath, bufSize);
}

static int PassThrough(char* rankInfo, size_t* bufSize)
{
    FILE* fp = fopen(DEFAULT_RANKINFO_FILE_PATH, "r");
    if (fp == NULL) {
        TOPO_INFO("PassThrough: cannot open %s", DEFAULT_RANKINFO_FILE_PATH);
        return -1;
    }
    struct stat stat;
    if (fstat(fileno(fp), &stat) != 0) {
        TOPO_ERR("PassThrough: failed to fstat %s, errno = %d", DEFAULT_RANKINFO_FILE_PATH, errno);
        fclose(fp);
        return -1;
    }
    if ((size_t)stat.st_size > (*bufSize)) {
        TOPO_ERR(
            "PassThrough: file %s size %lld exceeds buffer size %zu", DEFAULT_RANKINFO_FILE_PATH,
            (long long)stat.st_size, *bufSize);
        fclose(fp);
        return -1;
    }
    size_t readBytes = fread(rankInfo, 1, (size_t)stat.st_size, fp);
    if (readBytes != (size_t)stat.st_size) {
        TOPO_ERR(
            "PassThrough: short read %s, expected=%lld actual=%zu", DEFAULT_RANKINFO_FILE_PATH, (long long)stat.st_size,
            readBytes);
        fclose(fp);
        return -1;
    }
    *bufSize = (size_t)stat.st_size;
    fclose(fp);
    return 0;
}

int TopoAddrInfoGet(int phyId, char* rankInfo, size_t* bufSize)
{
    TopoLogInit(); /* 懒初始化日志，全部下游共用 */
    TOPO_PERF_BEGIN(TopoAddrInfoGet);
    if (rankInfo == NULL || bufSize == NULL) {
        TOPO_ERR("TopoAddrInfoGet: rankInfo or bufSize is NULL");
        TOPO_PERF_END(TopoAddrInfoGet);
        return -1;
    }
    // 优先读取/etc/hccl_rootinfo.json中内容
    if (PassThrough(rankInfo, bufSize) == 0) {
        TOPO_PERF_END(TopoAddrInfoGet);
        return 0;
    }
    // 若/etc/hccl_rootinfo.json中无内容，根据mainboard_id生成rootinfo
    uint32_t mainboard_id = 0;
    int ret = hal_get_mainboard_id(phyId, &mainboard_id);
    if (ret != 0) {
        TOPO_ERR("hal_get_mainboard_id failed, NPU phyId %d", phyId);
        TOPO_PERF_END(TopoAddrInfoGet);
        return ret;
    }

    ProductForm productForm = hal_get_product_form();
    const GetRootinfoFuncTable* table = NULL;
    size_t tableNum = 0;
    if (productForm == PRODUCT_FORM_A6) {
        table = g_get_rootinfo_func_table_a6;
        tableNum = sizeof(g_get_rootinfo_func_table_a6) / sizeof(GetRootinfoFuncTable);
    } else if (productForm == PRODUCT_FORM_DEFAULT) {
        table = g_get_rootinfo_func_table;
        tableNum = sizeof(g_get_rootinfo_func_table) / sizeof(GetRootinfoFuncTable);
    } else {
        TOPO_ERR("TopoAddrInfoGet: get product form failed, product form %d", productForm);
        TOPO_PERF_END(TopoAddrInfoGet);
        return -1;
    }
    bool found = false;
    for (size_t i = 0; i < tableNum; ++i) {
        if (table[i].mainboard_id != mainboard_id) {
            continue;
        }
        found = true;
        int funcRet = table[i].get_rootinfo_func(phyId, mainboard_id, rankInfo, bufSize);
        if (funcRet != 0) {
            TOPO_ERR("TopoAddrInfoGet: get_rootinfo func failed for mainboard_id %u, ret=%d", mainboard_id, funcRet);
            TOPO_PERF_END(TopoAddrInfoGet);
            return funcRet;
        }
        break;
    }
    if (!found) {
        TOPO_ERR("TopoAddrInfoGet: no get_rootinfo func for mainboard_id %u", mainboard_id);
        TOPO_PERF_END(TopoAddrInfoGet);
        return -1;
    }
    TOPO_PERF_END(TopoAddrInfoGet);
    return 0;
}
