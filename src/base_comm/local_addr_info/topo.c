/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "topo.h"
#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <string.h>
#include <errno.h>
#include <regex.h>
#include "securec.h"
#include "topo_addr_info_log.h"
#include "hal.h"
#include "rank_info_types.h"

#define MAX_TOPO_FILE_SIZE (40960)

/**
 * @brief 用正则表达式解析JSON文件中的"topo_file_path"字段值（无goto，纯C实现）
 * @param json_file_path 输入的JSON文件路径
 * @return 成功返回动态分配的字符串（需调用者手动free），失败返回NULL
 */
int GetTopoFilePathFromFile(const char* filePath, char* topoFilePath, size_t bufSize)
{
    // 初始化所有资源为NULL/初始值，便于后续释放判断
    regex_t regex;
    regmatch_t match[2]; // match[0]整体匹配，match[1]捕获路径值

    // 1. 打开JSON文件
    FILE* fp = fopen(filePath, "rb");
    if (fp == NULL) {
        TOPO_INFO("GetTopoFilePathFromFile: cannot open %s", filePath);
        return -1;
    }

    struct stat st;
    if (fstat(fileno(fp), &st) != 0) {
        TOPO_ERR("GetTopoFilePathFromFile: fstat %s failed, errno=%d(%s)", filePath, errno, strerror(errno));
        fclose(fp);
        return -1;
    }
    size_t fileSize = st.st_size;
    // 避免消耗过大内存
    if (fileSize > MAX_TOPO_FILE_SIZE) {
        TOPO_ERR("GetTopoFilePathFromFile: file %s size %zu exceeds limit %d", filePath, fileSize, MAX_TOPO_FILE_SIZE);
        fclose(fp);
        return -1;
    }
    // 3. 分配内存并读取文件全部内容
    char* fileBuf = (char*)malloc(fileSize + 1);
    if (fileBuf == NULL) {
        TOPO_ERR("GetTopoFilePathFromFile: failed to malloc %zu bytes for %s", fileSize + 1, filePath);
        fclose(fp);
        return -1;
    }
    if (memset_s(fileBuf, fileSize + 1, 0, fileSize + 1) != EOK) {
        TOPO_ERR("GetTopoFilePathFromFile: memset_s failed for %s, size=%zu", filePath, fileSize + 1);
        free(fileBuf);
        fclose(fp);
        return -1;
    }
    size_t readBytes = fread(fileBuf, 1, fileSize, fp);
    if (readBytes != fileSize) {
        TOPO_ERR("GetTopoFilePathFromFile: failed to read %s, read %zu of %zu bytes", filePath, readBytes, fileSize);
        free(fileBuf); // 释放已分配的内存
        fclose(fp);    // 释放文件
        return -1;
    }
    fclose(fp); // 文件内容已读取，提前释放文件资源

    // 4. 编译正则表达式
    const char* pattern = "\"topo_file_path\"\\s*:\\s*\"([^\"]*)\"";
    if (regcomp(&regex, pattern, REG_EXTENDED) != 0) {
        TOPO_ERR("GetTopoFilePathFromFile: failed to compile regex for %s", filePath);
        free(fileBuf);
        return -1;
    }

    // 5. 执行正则匹配
    if (regexec(&regex, fileBuf, 2, match, 0) != 0) {
        TOPO_ERR("GetTopoFilePathFromFile: no \"topo_file_path\" field in %s", filePath);
        regfree(&regex); // 释放正则编译资源
        free(fileBuf);
        return -1;
    }

    // 6. 提取匹配到的路径值
    int start = match[1].rm_so;
    int len = match[1].rm_eo - match[1].rm_so;
    int ret = strncpy_s(topoFilePath, bufSize, fileBuf + start, len);
    if (ret != 0) {
        TOPO_ERR(
            "GetTopoFilePathFromFile: strncpy_s failed for topo file path of %s, ret=%d, len=%d, bufSize=%zu", filePath,
            ret, len, bufSize);
        regfree(&regex);
        free(fileBuf);
        return -1;
    }
    topoFilePath[len] = '\0'; // 确保字符串以'\0'结尾
    // 7. 释放临时资源（仅保留result作为返回值）
    regfree(&regex);
    free(fileBuf);
    return 0;
}

typedef struct closPorts {
    unsigned int mainboardId;
    int dieId;
    int ports[32];
    int portCnt;
} ClosPortMap;

/**
 * 固定写死每种产品类型的端口
 */
static ClosPortMap closPortMap[2] = {
    {MAIN_BOARD_ID_SERVER_TYPE1, 0, {4, 5, 6, 7}, 4},
    {MAIN_BOARD_ID_SERVER_TYPE1, 1, {5, 6}, 2},
};

int TopoGetClosPort(unsigned int mainboardId, int dieId, int* ports, int* portCnt)
{
    int size = sizeof(closPortMap) / sizeof(ClosPortMap);
    for (int i = 0; i < size; ++i) {
        if (mainboardId == closPortMap[i].mainboardId && dieId == closPortMap[i].dieId) {
            if (memcpy_s(ports, (*portCnt), closPortMap[i].ports, closPortMap[i].portCnt) != EOK) {
                TOPO_ERR(
                    "TopoGetClosPort: memcpy_s failed, mainboardId=%u dieId=%d portCnt=%d", mainboardId, dieId,
                    *portCnt);
                return -1;
            }
            *portCnt = closPortMap[i].portCnt;
            return 0;
        }
    }
    TOPO_INFO("TopoGetClosPort: no clos port map for mainboardId %u dieId %d", mainboardId, dieId);
    return 0;
}

#define MAX_DRIVER_INSTALL_PATH (128)

typedef struct {
    unsigned int mainboard_id;
    unsigned int spod_type;
    const char* topo_path;
} TopoFilePathTable;

/* 同一 mainboard_id 下，特殊 spod_type 项需放在 TOPO_TYPE_IGNORE 默认项之前 */
static const TopoFilePathTable g_topo_file_path_table[] = {
    {MAIN_BOARD_ID_CARD_NOMESH, TOPO_TYPE_IGNORE, "driver/topo/950/atlas_350_1.json"},
    {MAIN_BOARD_ID_CARD_2PMESH, TOPO_TYPE_IGNORE, "driver/topo/950/atlas_350_2.json"},
    {MAIN_BOARD_ID_CARD_4PMESH, TOPO_TYPE_IGNORE, "driver/topo/950/atlas_350_3.json"},
    {MAIN_BOARD_ID_POD, TOPO_TYPE_IGNORE, "driver/topo/950/atlas_950_1.json"},
    {MAIN_BOARD_ID_POD_2D, TOPO_TYPE_IGNORE, "driver/topo/950/atlas_950_1.json"},
    {MAIN_BOARD_ID_POD_FLEX, TOPO_TYPE_IGNORE, "driver/topo/950/atlas_950_2.json"},
    {MAIN_BOARD_ID_POD_FLEX_RTP, TOPO_TYPE_IGNORE, "driver/topo/950/atlas_950_2.json"},
    {MAIN_BOARD_ID_SERVER_TYPE1, TOPO_TYPE_SERVER_16FM, "driver/topo/950/atlas_850_2.json"},
    {MAIN_BOARD_ID_SERVER_TYPE1, TOPO_TYPE_IGNORE, "driver/topo/950/atlas_850_1.json"},
    {MAIN_BOARD_ID_SERVER_8PMESH, TOPO_TYPE_SERVER_16FM, "driver/topo/950/atlas_850_2.json"},
    {MAIN_BOARD_ID_SERVER_8PMESH, TOPO_TYPE_IGNORE, "driver/topo/950/atlas_850_1.json"},
    {MAIN_BOARD_ID_SERVER_8PMESH_UBOE, TOPO_TYPE_SERVER_16FM, "driver/topo/950/atlas_850_2.json"},
    {MAIN_BOARD_ID_SERVER_8PMESH_UBOE, TOPO_TYPE_IGNORE, "driver/topo/950/atlas_850_1.json"},
    {MAIN_BOARD_ID_SERVER_8PMESH_NOSP, TOPO_TYPE_SERVER_16FM, "driver/topo/950/atlas_850_2.json"},
    {MAIN_BOARD_ID_SERVER_8PMESH_NOSP, TOPO_TYPE_IGNORE, "driver/topo/950/atlas_850_1.json"},
    {MAIN_BOARD_ID_SERVER_8PMESH_NOSP_UBOE, TOPO_TYPE_SERVER_16FM, "driver/topo/950/atlas_850_2.json"},
    {MAIN_BOARD_ID_SERVER_8PMESH_NOSP_UBOE, TOPO_TYPE_IGNORE, "driver/topo/950/atlas_850_1.json"},
    {MAIN_BOARD_ID_SERVER_350L, TOPO_TYPE_IGNORE, "driver/topo/950/atlas_850_3.json"},
    {MAIN_BOARD_ID_SERVER_550EL_100, TOPO_TYPE_IGNORE, "driver/topo/950/atlas_550EL_100.json"},
    {MAIN_BOARD_ID_SERVER_550EL_100_2, TOPO_TYPE_IGNORE, "driver/topo/950/atlas_550EL_100.json"},
    {MAIN_BOARD_ID_SERVER_550EL_200, TOPO_TYPE_IGNORE, "driver/topo/950/atlas_550EL_200.json"},
    {MAIN_BOARD_ID_SERVER_650E_4P, TOPO_TYPE_IGNORE, "driver/topo/950/atlas_650E.json"},
};

static const TopoFilePathTable g_topo_file_path_table_a6[] = {
    {MAIN_BOARD_ID_A6_SERVER, TOPO_TYPE_IGNORE, "driver/topo/960/atlas_860_1.json"},
    {MAIN_BOARD_ID_A6_SERVER_ROCE_UBG, TOPO_TYPE_IGNORE, "driver/topo/960/atlas_860_1.json"},
    {MAIN_BOARD_ID_A6_POD_UBG, TOPO_TYPE_IGNORE, "driver/topo/960/atlas_960_1.json"},
    {MAIN_BOARD_ID_A6_POD_ROCE, TOPO_TYPE_IGNORE, "driver/topo/960/atlas_960_1.json"},
    {MAIN_BOARD_ID_A6_POD_ROCE_1P6T_SU2, TOPO_TYPE_IGNORE, "driver/topo/960/atlas_960_1.json"},
};

int TopoGetFilePath(unsigned mainboard_id, unsigned int spod_type, char* buf_size, size_t buf_len)
{
    char driver_install_path[MAX_DRIVER_INSTALL_PATH] = {0};
    if (0 != hal_get_driver_install_path(driver_install_path, MAX_DRIVER_INSTALL_PATH)) {
        TOPO_ERR("TopoGetFilePath: hal_get_driver_install_path failed");
        return -1;
    }
    ProductForm productForm = hal_get_product_form();
    const TopoFilePathTable* table = NULL;
    size_t tableNum = 0;
    if (productForm == PRODUCT_FORM_A6) {
        table = g_topo_file_path_table_a6;
        tableNum = sizeof(g_topo_file_path_table_a6) / sizeof(g_topo_file_path_table_a6[0]);
    } else if (productForm == PRODUCT_FORM_DEFAULT) {
        table = g_topo_file_path_table;
        tableNum = sizeof(g_topo_file_path_table) / sizeof(g_topo_file_path_table[0]);
    } else {
        TOPO_ERR("TopoGetFilePath: get product form failed, mainboard_id=%u spod_type=%u", mainboard_id, spod_type);
        return -1;
    }
    const char* topoPath = NULL;
    for (size_t i = 0; i < tableNum; ++i) {
        if (table[i].mainboard_id == mainboard_id
            && (table[i].spod_type == spod_type || table[i].spod_type == TOPO_TYPE_IGNORE)) {
            topoPath = table[i].topo_path;
            break;
        }
    }
    if (topoPath == NULL) {
        TOPO_WARN(
            "TopoGetFilePath: unsupported mainboard_id=%u spod_type=%u product_form=%d", mainboard_id, spod_type,
            productForm);
        return -1;
    }
    int ret = sprintf_s(buf_size, buf_len, "%s/%s", driver_install_path, topoPath);
    if (ret < 0) {
        TOPO_WARN(
            "TopoGetFilePath: sprintf_s truncated, mainboard_id=%u spod_type=%u buf_len=%zu "
            "driver_install_path=%s",
            mainboard_id, spod_type, buf_len, driver_install_path);
        return -1;
    }
    return 0;
}
