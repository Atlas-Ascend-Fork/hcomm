/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "hal.h"
#include "topo_addr_info_log.h"
#include <stdint.h>
#include <stdbool.h>
#include <stdio.h>
#include <time.h>
#include <dlfcn.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <string.h>
#include <unistd.h>
#include <ifaddrs.h>
#include <sys/socket.h>
#include <net/if.h>
#include <net/if_arp.h>
#include <net/ethernet.h>
#include <netpacket/packet.h>
#include <errno.h>
#include <pthread.h>
#include <syslog.h>
#include "securec.h"
#include "topo_addr_info_log.h"

#define MAX_LINE_LENGTH 256                    // 每行最大长度
#define TARGET_KEY "Driver_Install_Path_Param" // 要查找的key

#define DRIVER_DRFAULT_INSTALL_PATH "/usr/local/Ascend"
#define DRIVER_TOPO_FILE_DIR_PATH "driver/topo/950"
#define MAX_TOPO_FILENAME_LEN (64)
#define IBV_LIB_NAME "libibverbs.so"
#define IBV_LIB_NAME_FALLBACK "libibverbs.so.1"

#define HAL_TRUE (1)
#define HAL_FALSE (0)

#define MODULE_TYPE_SYSTEM (0)
#define INFO_TYPE_SERVER_ID (27)
#define INFO_TYPE_SPOD_ID (29)
#define INFO_TYPE_MAINBOARD_ID (39)
#define INFO_TYPE_CHASSI_ID (48)
#define INFO_TYPE_SPOD_TYPE (49)

enum dcmi_main_cmd {
    DCMI_MAIN_CMD_DVPP = 0,
    DCMI_MAIN_CMD_ISP,
    DCMI_MAIN_CMD_TS_GROUP_NUM,
    DCMI_MAIN_CMD_CAN,
    DCMI_MAIN_CMD_UART,
    DCMI_MAIN_CMD_UPGRADE = 5,
    DCMI_MAIN_CMD_UFS,
    DCMI_MAIN_CMD_OS_POWER,
    DCMI_MAIN_CMD_LP,
    DCMI_MAIN_CMD_MEMORY,
    DCMI_MAIN_CMD_RECOVERY,
    DCMI_MAIN_CMD_TS,
    DCMI_MAIN_CMD_CHIP_INF,
    DCMI_MAIN_CMD_QOS,
    DCMI_MAIN_CMD_SOC_INFO,
    DCMI_MAIN_CMD_HCCS = 16,
    DCMI_MAIN_CMD_TEMP = 50,
    DCMI_MAIN_CMD_SVM = 51,
    DCMI_MAIN_CMD_VDEV_MNG,
    DCMI_MAIN_CMD_SIO = 56,
    DCMI_MAIN_CMD_DEVICE_SHARE = 0x8001,
    DCMI_MAIN_CMD_MAX
};

typedef enum {
    DCMI_CHIP_INFO_SUB_CMD_CHIP_ID,
    DCMI_CHIP_INFO_SUB_CMD_SPOD_INFO,
    DCMI_CHIP_INFO_SUB_CMD_MAX = 0xFF,
} DCMI_CHIP_INFO_SUB_CMD;

static int (*dcmi_init)(void);

static int (*dcmiv2_get_urma_device_cnt)(int npu_id, unsigned int* dev_cnt);

static int (*dcmiv2_get_eid_list_by_urma_dev_index)(
    int npu_id, int urma_dev_index, dcmi_urma_eid_info_t* eid_list, int* eid_cnt);

static int (*dcmiv2_get_device_pcie_info)(int npu_id, struct dcmi_pcie_info_all* pcie_info);

static int (*aclrtGetUserDevIdByPhyDevId)(const int32_t phyId, int32_t* const userDevId);

static int (*aclrtGetLogicDevIdByUserDevId)(const int32_t userDevId, int32_t* const logicId);

static int (*aclrtGetDeviceCount)(uint32_t* count);

static int (*aclrtGetPhyDevIdByUserDevId)(const int32_t userDevId, int32_t* const phyDevId);

static int (*halGetDeviceInfo)(unsigned int devId, uint32_t moduleType, int32_t infoType, int64_t* value);

static int (*dcmiv2_get_topo_info_by_device_id_and_nic_name)(
    int dev_id, char* nic_name, int nic_name_len, int* topo_type);

static const char* (*aclrtGetSocName)(void);

void* hal_dlopen(const char* filename, int flag) { return dlopen(filename, flag); }

void* hal_dlsym(void* handle, const char* symbol) { return dlsym(handle, symbol); }

void hal_dlclose(void* handle) { (void)dlclose(handle); }

/* dlopen 失败当场抓取 dlerror（其错误仅保留到下一次调用），并报出具体库名 */
static void* load_lib(const char* libName)
{
    void* handle = hal_dlopen(libName, RTLD_LAZY);
    if (handle == NULL) {
        const char* err = dlerror();
        TOPO_ERR("load_lib: dlopen %s failed, dlerror=%s", libName, err != NULL ? err : "unknown");
    }
    return handle;
}

/* dlsym 失败当场抓取 dlerror（其错误仅保留到下一次调用），并报出具体符号名 */
static void* load_sym(void* handle, const char* symbol)
{
    void* fn = hal_dlsym(handle, symbol);
    if (fn == NULL) {
        const char* err = dlerror();
        TOPO_ERR("load_sym: dlsym %s failed, dlerror=%s", symbol, err != NULL ? err : "unknown");
    }
    return fn;
}

// 测试代码,用于UT测试
#ifdef OPEN_HCCL_TEST
static void* dcmi = NULL;
static void* acl = NULL;
static int isInit = HAL_FALSE;
static IbvVerbsOps ibvOps = {NULL, NULL, NULL, NULL, NULL};
static int ibvLoadFailed = HAL_FALSE;
void reinit()
{
    dcmi = NULL;
    acl = NULL;
    isInit = HAL_FALSE;
}

void reinit_ibv_ops()
{
    (void)memset_s(&ibvOps, sizeof(ibvOps), 0, sizeof(ibvOps));
    ibvLoadFailed = HAL_FALSE;
}
#endif

/**
 * @brief 加载dcmi库, 添加constructor 确保在其他库加载前加载.
 *  加载过程会调用系统命令判断容器和虚机,该判断过程不能在通信初始阶段完成,因此提前初始化
 * @return int 0:成功 -1:失败
 */
__attribute__((constructor)) STATIC int load_dcmi()
{
    static pthread_mutex_t mutex = PTHREAD_MUTEX_INITIALIZER;
#ifndef OPEN_HCCL_TEST
    static void* dcmi = NULL;
    static void* acl = NULL;
    static int isInit = HAL_FALSE;
#endif
    pthread_mutex_lock(&mutex);
    if (dcmi != NULL && acl != NULL && isInit == HAL_TRUE) {
        pthread_mutex_unlock(&mutex);
        return 0;
    }
    if (dcmi == NULL || acl == NULL) {
        dcmi = load_lib("libdcmi.so");
        acl = load_lib("libacl_rt.so");
    }

    if (dcmi == NULL || acl == NULL) {
        TOPO_ERR("load_dcmi: failed to dlopen libdcmi.so or libacl_rt.so");
        pthread_mutex_unlock(&mutex);
        return -1;
    }
    dcmi_init = load_sym(dcmi, "dcmiv2_init");
    dcmiv2_get_urma_device_cnt = load_sym(dcmi, "dcmiv2_get_urma_device_cnt");
    dcmiv2_get_eid_list_by_urma_dev_index = load_sym(dcmi, "dcmiv2_get_eid_list_by_urma_dev_index");
    dcmiv2_get_device_pcie_info = load_sym(dcmi, "dcmiv2_get_device_pcie_info");

    // 兼容性处理 aclrtGetLogicDevIdByPhyDevId接口语义错误,实际返回的是UserDevId，优先使用新接口
    aclrtGetUserDevIdByPhyDevId = hal_dlsym(acl, "aclrtGetUserDevIdByPhyDevId");
    if (aclrtGetUserDevIdByPhyDevId == NULL) {
        aclrtGetUserDevIdByPhyDevId = load_sym(acl, "aclrtGetLogicDevIdByPhyDevId");
    }

    halGetDeviceInfo = load_sym(acl, "halGetDeviceInfo");
    aclrtGetLogicDevIdByUserDevId = load_sym(acl, "aclrtGetLogicDevIdByUserDevId");
    aclrtGetDeviceCount = load_sym(acl, "aclrtGetDeviceCount");

    // 兼容性处理 aclrtGetPhyDevIdByLogicDevId接口语义错误,入参实际是UserDevId，优先使用新接口
    aclrtGetPhyDevIdByUserDevId = hal_dlsym(acl, "aclrtGetPhyDevIdByUserDevId");
    if (aclrtGetPhyDevIdByUserDevId == NULL) {
        aclrtGetPhyDevIdByUserDevId = load_sym(acl, "aclrtGetPhyDevIdByLogicDevId");
    }

    if ((dcmi_init == NULL) || (dcmiv2_get_urma_device_cnt == NULL) || (dcmiv2_get_eid_list_by_urma_dev_index == NULL)
        || (halGetDeviceInfo == NULL) || (dcmiv2_get_device_pcie_info == NULL) || (aclrtGetUserDevIdByPhyDevId == NULL)
        || (aclrtGetLogicDevIdByUserDevId == NULL) || (aclrtGetDeviceCount == NULL)
        || (aclrtGetPhyDevIdByUserDevId == NULL)) {
        TOPO_ERR("load_dcmi: failed to dlsym required dcmi/acl symbols");
        pthread_mutex_unlock(&mutex);
        return -1;
    }
    if (dcmi_init() == 0) {
        isInit = HAL_TRUE;
    }
    pthread_mutex_unlock(&mutex);
    return 0;
}

/* dcmiv2_get_topo_info_by_device_id_and_nic_name 为可选能力，取不到时仅跳过亲和矩阵构建，按需加载 */
static int load_dcmiv2_get_topo_info_by_device_id_and_nic_name()
{
    static pthread_mutex_t mutex = PTHREAD_MUTEX_INITIALIZER;
    static void* dcmi = NULL;
    static int isInit = HAL_FALSE;
    pthread_mutex_lock(&mutex);
    if (dcmi != NULL && isInit == HAL_TRUE) {
        pthread_mutex_unlock(&mutex);
        return 0;
    }
    if (dcmi == NULL) {
        dcmi = hal_dlopen("libdcmi.so", RTLD_LAZY);
    }
    if (dcmi == NULL) {
        pthread_mutex_unlock(&mutex);
        return -1;
    }
    dcmiv2_get_topo_info_by_device_id_and_nic_name = hal_dlsym(dcmi, "dcmiv2_get_topo_info_by_device_id_and_nic_name");
    if (dcmiv2_get_topo_info_by_device_id_and_nic_name == NULL) {
        pthread_mutex_unlock(&mutex);
        return -1;
    }
    isInit = HAL_TRUE;
    pthread_mutex_unlock(&mutex);
    return 0;
}

/* aclrtGetSocName 为可选能力，取不到时无法判定是否为A6产品，按需加载 */
static int load_aclrt_get_soc_name()
{
    static pthread_mutex_t mutex = PTHREAD_MUTEX_INITIALIZER;
    static void* acl = NULL;
    static int isInit = HAL_FALSE;
    pthread_mutex_lock(&mutex);
    if (acl != NULL && isInit == HAL_TRUE) {
        pthread_mutex_unlock(&mutex);
        return 0;
    }
    if (acl == NULL) {
        acl = hal_dlopen("libacl_rt.so", RTLD_LAZY);
    }
    if (acl == NULL) {
        const char* err = dlerror();
        TOPO_ERR("load_aclrt_get_soc_name: dlopen libacl_rt.so failed, dlerror=%s", err != NULL ? err : "unknown");
        pthread_mutex_unlock(&mutex);
        return -1;
    }
    aclrtGetSocName = hal_dlsym(acl, "aclrtGetSocName");
    if (aclrtGetSocName == NULL) {
        const char* err = dlerror();
        TOPO_ERR("load_aclrt_get_soc_name: dlsym aclrtGetSocName failed, dlerror=%s", err != NULL ? err : "unknown");
        pthread_mutex_unlock(&mutex);
        return -1;
    }
    isInit = HAL_TRUE;
    pthread_mutex_unlock(&mutex);
    return 0;
}

int hal_get_ibv_ops(IbvVerbsOps* ops)
{
    if (ops == NULL) {
        TOPO_ERR("hal_get_ibv_ops: invalid argument, ops is NULL");
        return -1;
    }
    static pthread_mutex_t mutex = PTHREAD_MUTEX_INITIALIZER;
#ifndef OPEN_HCCL_TEST
    static IbvVerbsOps ibvOps = {NULL, NULL, NULL, NULL, NULL};
    static int ibvLoadFailed = HAL_FALSE;
#endif
    pthread_mutex_lock(&mutex);
    if (ibvOps.getDeviceList != NULL) {
        *ops = ibvOps;
        pthread_mutex_unlock(&mutex);
        return 0;
    }
    if (ibvLoadFailed == HAL_TRUE) {
        pthread_mutex_unlock(&mutex);
        return -1;
    }
    void* handle = hal_dlopen(IBV_LIB_NAME, RTLD_NOW);
    if (handle == NULL) {
        handle = hal_dlopen(IBV_LIB_NAME_FALLBACK, RTLD_NOW);
    }
    if (handle == NULL) {
        TOPO_WARN("hal_get_ibv_ops: failed to dlopen %s or %s", IBV_LIB_NAME, IBV_LIB_NAME_FALLBACK);
        ibvLoadFailed = HAL_TRUE;
        pthread_mutex_unlock(&mutex);
        return -1;
    }
    IbvVerbsOps loaded = {NULL, NULL, NULL, NULL, NULL};
    loaded.getDeviceList = hal_dlsym(handle, "ibv_get_device_list");
    loaded.getDeviceName = hal_dlsym(handle, "ibv_get_device_name");
    loaded.openDevice = hal_dlsym(handle, "ibv_open_device");
    loaded.closeDevice = hal_dlsym(handle, "ibv_close_device");
    loaded.freeDeviceList = hal_dlsym(handle, "ibv_free_device_list");
    if (loaded.getDeviceList == NULL || loaded.getDeviceName == NULL || loaded.openDevice == NULL
        || loaded.closeDevice == NULL || loaded.freeDeviceList == NULL) {
        TOPO_WARN("hal_get_ibv_ops: required ibv symbols missing");
        hal_dlclose(handle);
        ibvLoadFailed = HAL_TRUE;
        pthread_mutex_unlock(&mutex);
        return -1;
    }
    ibvOps = loaded;
    *ops = loaded;
    pthread_mutex_unlock(&mutex);
    return 0;
}

int hal_get_mainboard_id(int phyId, unsigned int* mainboardId)
{
    unsigned int logicId = 0;
    if (hal_get_logicid_from_phyid((unsigned int)phyId, &logicId) != 0) {
        return -1;
    }
    int64_t value = 0;
    int ret = halGetDeviceInfo(logicId, MODULE_TYPE_SYSTEM, INFO_TYPE_MAINBOARD_ID, &value);
    if (ret != 0) {
        TOPO_ERR("hal_get_mainboard_id: halGetDeviceInfo failed ret=%d, logicId=%u", ret, logicId);
        return ret;
    }
    *mainboardId = (unsigned int)value;
    return ret;
}

ProductForm hal_get_product_form(void)
{
    if (load_aclrt_get_soc_name() != 0) {
        TOPO_ERR("hal_get_product_form: aclrtGetSocName interface is not available");
        return PRODUCT_FORM_INVALID;
    }
    const char* socName = aclrtGetSocName();
    if (socName == NULL) {
        TOPO_ERR("hal_get_product_form: aclrtGetSocName returned NULL");
        return PRODUCT_FORM_INVALID;
    }
    ProductForm productForm = PRODUCT_FORM_DEFAULT;
    if (strstr(socName, "Ascend960") != NULL || strstr(socName, "ascend960") != NULL) {
        productForm = PRODUCT_FORM_A6;
    }
    TOPO_INFO("hal_get_product_form: socName=%s, productForm=%d", socName, productForm);
    return productForm;
}

int get_server_id(char* server_id, size_t len)
{
    struct ifaddrs* ifaddr = NULL;
    if (getifaddrs(&ifaddr) != 0) {
        TOPO_ERR("get_server_id: getifaddrs failed, errno=%d(%s)", errno, strerror(errno));
        return -1;
    }

    const unsigned char* mac = NULL;
    const char* ifName = NULL;
    /* MAC 首字节的 U/L 位，置位表示本地管理地址，由软件分配，无法保证全球唯一 */
    const unsigned char localAdminBit = 0x02;
    int packetIfNum = 0;
    for (struct ifaddrs* ifa = ifaddr; ifa != NULL; ifa = ifa->ifa_next) {
        const struct sockaddr* addr = ifa->ifa_addr;
        if (addr == NULL || addr->sa_family != AF_PACKET) {
            continue;
        }
        ++packetIfNum;
        const struct sockaddr_ll* sll = (const struct sockaddr_ll*)addr;
        /* 只接受以太网口，其他链路类型（lo、隧道等）的地址不能作为机器标识 */
        if (sll->sll_hatype != ARPHRD_ETHER) {
            continue;
        }
        /* 全零 MAC 无法区分机器，跳过 */
        bool allZero = true;
        for (size_t i = 0; i < ETH_ALEN; ++i) {
            if (sll->sll_addr[i] != 0) {
                allZero = false;
                break;
            }
        }
        if (allZero) {
            TOPO_WARN("get_server_id: skip interface %s with all-zero mac", ifa->ifa_name);
            continue;
        }
        if ((sll->sll_addr[0] & localAdminBit) == 0) {
            mac = sll->sll_addr;
            ifName = ifa->ifa_name;
            break;
        }
        if (mac == NULL) {
            mac = sll->sll_addr;
            ifName = ifa->ifa_name;
        }
    }
    if (mac != NULL && (mac[0] & localAdminBit) != 0) {
        TOPO_WARN("get_server_id: no globally administered mac found, fallback to interface %s", ifName);
    }

    int ret = -1;
    if (mac == NULL) {
        TOPO_ERR("get_server_id: no ethernet interface found, packet_if_num=%d", packetIfNum);
    } else if (
        sprintf_s(server_id, len, "%02X%02X%02X%02X%02X%02X", mac[0], mac[1], mac[2], mac[3], mac[4], mac[5]) < 0) {
        TOPO_ERR("get_server_id: format mac address failed, len=%zu", len);
    } else {
        ret = 0;
        TOPO_INFO("get_server_id: select interface %s, server_id=%s", ifName, server_id);
    }
    freeifaddrs(ifaddr);
    return ret;
}

int hal_get_eid_list_by_phy_id(int phyId, dcmi_urma_eid_info_t* eidList, size_t* eidCnt)
{
    unsigned int logicId = 0;
    if (hal_get_logicid_from_phyid((unsigned int)phyId, &logicId) != 0) {
        return -1;
    }
    unsigned int dev_cnt = 0;
    int ret = dcmiv2_get_urma_device_cnt((int)logicId, &dev_cnt);
    if (ret != 0) {
        TOPO_ERR("hal_get_eid_list_by_phy_id: dcmiv2_get_urma_device_cnt failed ret=%d, logicId=%u", ret, logicId);
        return ret;
    }
    size_t eid_current_cnt = 0;
    size_t eid_space_left = (*eidCnt);
    for (size_t i = 0; i < dev_cnt; ++i) {
        int left = (int)eid_space_left;
        ret = dcmiv2_get_eid_list_by_urma_dev_index((int)logicId, i, &eidList[eid_current_cnt], &left);
        if (ret != 0) {
            continue;
        }
        eid_space_left -= left;
        eid_current_cnt += left;
    }
    (*eidCnt) = eid_current_cnt;
    return 0;
}

int HalGetUBEntityList(int phyId, UEList* ueList)
{
    if (ueList == NULL) {
        return 0;
    }
    (void)memset_s(ueList, sizeof(UEList), 0x00, sizeof(UEList));
    unsigned int logicId = 0;
    if (hal_get_logicid_from_phyid((unsigned int)phyId, &logicId) != 0) {
        return -1;
    }
    int ret = dcmiv2_get_urma_device_cnt((int)logicId, &ueList->ueNum);
    if (ret != 0) {
        TOPO_ERR("HalGetUBEntityList: dcmiv2_get_urma_device_cnt failed ret=%d, logicId=%u", ret, logicId);
        return ret;
    }
    for (size_t i = 0; i < ueList->ueNum; ++i) {
        int num = MAX_EID_PER_UE;
        ret = dcmiv2_get_eid_list_by_urma_dev_index((int)logicId, i, ueList->ueList[i].eidList, &num);
        if (ret != 0) {
            continue;
        }
        ueList->ueList[i].eidNum = (unsigned int)num;
    }
    return 0;
}

int hal_get_device_pcie_info(int phyId, struct dcmi_pcie_info_all* pcieInfo)
{
    unsigned int logicId = 0;
    if (hal_get_logicid_from_phyid((unsigned int)phyId, &logicId) != 0) {
        return -1;
    }
    int ret = dcmiv2_get_device_pcie_info(logicId, pcieInfo);
    if (ret != 0) {
        TOPO_ERR("hal_get_device_pcie_info: dcmiv2_get_device_pcie_info failed ret=%d, logicId=%u", ret, logicId);
    }
    return ret;
}

int hal_get_spod_info(int phyId, struct dcmi_spod_info* spodInfo)
{
    unsigned int logicId = 0;
    if (hal_get_logicid_from_phyid((unsigned int)phyId, &logicId) != 0) {
        return -1;
    }
    int64_t spodId = 0;
    int64_t serverId = 0;
    int64_t chassisId = 0;
    int64_t spodType = 0;
    int ret1 = halGetDeviceInfo(logicId, MODULE_TYPE_SYSTEM, INFO_TYPE_SPOD_ID, &spodId);
    int ret2 = halGetDeviceInfo(logicId, MODULE_TYPE_SYSTEM, INFO_TYPE_SERVER_ID, &serverId);
    int ret3 = halGetDeviceInfo(logicId, MODULE_TYPE_SYSTEM, INFO_TYPE_CHASSI_ID, &chassisId);
    int ret4 = halGetDeviceInfo(logicId, MODULE_TYPE_SYSTEM, INFO_TYPE_SPOD_TYPE, &spodType);
    if (ret1 != 0 || ret2 != 0 || ret3 != 0 || ret4 != 0) {
        TOPO_ERR(
            "hal_get_spod_info: halGetDeviceInfo failed ret1=%d ret2=%d ret3=%d ret4=%d, logicId=%u", ret1, ret2, ret3,
            ret4, logicId);
        return -1;
    }
    spodInfo->super_pod_id = (unsigned int)spodId;
    spodInfo->server_index = (unsigned int)serverId;
    spodInfo->chassis_id = (unsigned int)chassisId;
    spodInfo->super_pod_type = (unsigned int)spodType;
    return 0;
}

int hal_get_visible_device_count()
{
    if (load_dcmi() != 0) {
        return -1;
    }
    uint32_t count = 0;
    int ret = aclrtGetDeviceCount(&count);
    if (ret != 0) {
        TOPO_ERR("hal_get_visible_device_count: aclrtGetDeviceCount failed ret=%d", ret);
        return -1;
    }
    if (count > (uint32_t)MAX_NPU_COUNT) {
        TOPO_ERR("hal_get_visible_device_count: invalid count=%u, max=%d", count, MAX_NPU_COUNT);
        return -1;
    }
    return (int)count;
}

int hal_get_phyid_from_userdevid(int userDevId, int* phyId)
{
    if (userDevId < 0 || phyId == NULL) {
        TOPO_ERR("hal_get_phyid_from_userdevid: invalid argument, userDevId=%d, phyId=%p", userDevId, phyId);
        return -1;
    }
    if (load_dcmi() != 0) {
        return -1;
    }
    int value = -1;
    int ret = aclrtGetPhyDevIdByUserDevId((int32_t)userDevId, &value);
    if (ret != 0) {
        TOPO_ERR(
            "hal_get_phyid_from_userdevid: aclrtGetPhyDevIdByUserDevId failed ret=%d, userDevId=%d", ret, userDevId);
        return -1;
    }
    *phyId = value;
    return 0;
}

int hal_get_logicid_from_userdevid(int userDevId, unsigned int* logicId)
{
    if (userDevId < 0 || logicId == NULL) {
        TOPO_ERR("hal_get_logicid_from_userdevid: invalid argument, userDevId=%d, logicId=%p", userDevId, logicId);
        return -1;
    }
    if (load_dcmi() != 0) {
        return -1;
    }
    int value = -1;
    int ret = aclrtGetLogicDevIdByUserDevId((int32_t)userDevId, &value);
    if (ret != 0) {
        TOPO_ERR(
            "hal_get_logicid_from_userdevid: aclrtGetLogicDevIdByUserDevId failed ret=%d, userDevId=%d", ret,
            userDevId);
        return -1;
    }
    *logicId = (unsigned int)value;
    return 0;
}

int hal_get_logicid_from_phyid(unsigned int phyId, unsigned int* logicId)
{
    if (load_dcmi() != 0) {
        return -1;
    }
    int userDevId = -1;
    int ret = aclrtGetUserDevIdByPhyDevId((int)phyId, &userDevId);
    if (ret != 0) {
        TOPO_ERR("hal_get_logicid_from_phyid: aclrtGetUserDevIdByPhyDevId failed ret=%d, phyId=%u", ret, phyId);
        return -1;
    }
    int value = -1;
    ret = aclrtGetLogicDevIdByUserDevId(userDevId, &value);
    if (ret != 0) {
        TOPO_ERR(
            "hal_get_logicid_from_phyid: aclrtGetLogicDevIdByUserDevId failed ret=%d, userDevId=%d", ret, userDevId);
        return -1;
    }
    *logicId = (unsigned int)value;
    return 0;
}

int hal_get_topo_info_by_device_id_and_nic_name(int dev_id, char* nic_name, int nic_name_len, int* topo_type)
{
    if (dev_id < 0 || nic_name == NULL || nic_name_len <= 0 || topo_type == NULL) {
        TOPO_ERR(
            "hal_get_topo_info_by_device_id_and_nic_name: invalid argument, "
            "dev_id=%d, nic_name=%p, nic_name_len=%d, topo_type=%p",
            dev_id, nic_name, nic_name_len, topo_type);
        return -1;
    }
    if (load_dcmiv2_get_topo_info_by_device_id_and_nic_name() != 0) {
        TOPO_INFO("hal_get_topo_info_by_device_id_and_nic_name: dcmi topo interface is not available");
        return -1;
    }
    int ret = dcmiv2_get_topo_info_by_device_id_and_nic_name(dev_id, nic_name, nic_name_len, topo_type);
    if (ret != 0) {
        TOPO_WARN(
            "hal_get_topo_info_by_device_id_and_nic_name: dcmi query failed ret=%d, dev_id=%d, nic_name=%s", ret,
            dev_id, nic_name);
        return -1;
    }
    return 0;
}

int hal_get_userdevid_by_phyid(int phyId, int* userDevId)
{
    if (load_dcmi() != 0) {
        return -1;
    }
    int ret = aclrtGetUserDevIdByPhyDevId(phyId, userDevId);
    if (ret != 0) {
        TOPO_ERR("hal_get_userdevid_by_phyid: aclrtGetUserDevIdByPhyDevId failed ret=%d, phyId=%d", ret, phyId);
    }
    return ret;
}

// 去除字符串首尾的空白字符
static char* trim_whitespace(char* str)
{
    char* end;

    // 去除开头空格
    while (isspace((unsigned char)*str)) {
        str++;
    }
    // 如果字符串全是空格，返回空字符串
    if (*str == 0) {
        return str;
    }

    // 去除结尾空格
    end = str + strlen(str) - 1;
    while (end > str && isspace((unsigned char)*end)) {
        end--;
    }
    // 添加字符串结束符
    end[1] = '\0';
    return str;
}

/**
 * @brief 解析ascend_install.info文件，获取指定key的value
 * @param value_buf 存储结果的缓冲区
 * @param buf_size 缓冲区大小
 * @return 成功返回0，失败返回-1值
 */
int hal_get_driver_install_path(char* value_buf, size_t buf_size)
{
    FILE* fp = NULL;
    char* line = NULL;
    size_t len = 0;
    ssize_t read;
    // 参数合法性检查
    if (value_buf == NULL || buf_size == 0) {
        return -1;
    }
    // 初始化缓冲区
    value_buf[0] = '\0';

    // 打开文件
    fp = fopen("/etc/ascend_install.info", "r");
    if (fp == NULL) {
        TOPO_INFO("hal_get_driver_install_path: cannot open /etc/ascend_install.info, use default install path");
        if (strcpy_s(value_buf, buf_size, DRIVER_DRFAULT_INSTALL_PATH) != 0) {
            TOPO_ERR("hal_get_driver_install_path: strcpy_s failed for default install path, buf_size = %zu", buf_size);
            return -1;
        }
        return 0;
    }

    // 逐行读取文件
    while ((read = getline(&line, &len, fp)) != -1) {
        // 去除换行符
        char* newline = strchr(line, '\n');
        if (newline)
            *newline = '\0';

        // 查找等号位置
        char* equal_sign = strchr(line, '=');
        if (equal_sign == NULL) {
            continue; // 跳过没有等号的行
        }

        // 分割key和value
        *equal_sign = '\0';
        char* key = trim_whitespace(line);
        char* value = trim_whitespace(equal_sign + 1);

        // 匹配目标key
        if (strcmp(key, TARGET_KEY) == 0) {
            // 检查缓冲区大小
            if (strlen(value) + 1 > buf_size) {
                break;
            }
            // 复制value到缓冲区
            errno_t ret = strcpy_s(value_buf, buf_size, value);
            if (ret != 0) {
                break;
            }
            value_buf[buf_size - 1] = '\0';
            break;
        }
    }

    // 释放资源
    if (line) {
        free(line);
    }
    if (fp) {
        fclose(fp);
    }
    if (strlen(value_buf) == 0) {
        TOPO_INFO(
            "hal_get_driver_install_path: no %s in /etc/ascend_install.info, use default install path", TARGET_KEY);
        // 默认值兜底
        if (strcpy_s(value_buf, buf_size, DRIVER_DRFAULT_INSTALL_PATH) != 0) {
            TOPO_ERR("hal_get_driver_install_path: strcpy_s failed for default install path, buf_size = %zu", buf_size);
            return -1;
        }
    }
    return 0;
}
