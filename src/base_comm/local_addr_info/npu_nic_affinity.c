/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "npu_nic_affinity.h"
#include "xml_parser.h"

#include <arpa/inet.h>
#include <dirent.h>
#include <errno.h>
#include <ifaddrs.h>
#include <net/if.h>
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>
#include <sys/socket.h>
#include <unistd.h>

#include "hal.h"
#include "securec.h"
#include "topo_addr_info_log.h"
#include "topo_addr_info_perf.h"

/* ───────── 常量 ───────── */
#ifndef XML_PATH
#define XML_PATH "/var/run/ascend-topologyd/virtualTopology.xml"
#endif
#ifndef XML_ETC_PATH
#define XML_ETC_PATH "/etc/virtualTopology.xml"
#endif
#ifndef HCA_PORTS_PATH_TEMPLATE
#define HCA_PORTS_PATH_TEMPLATE "/sys/class/infiniband/%s/ports"
#endif
#ifndef HCA_NET_PATH_TEMPLATE
#define HCA_NET_PATH_TEMPLATE "/sys/class/infiniband/%s/device/net"
#endif
#ifndef NET_CLASS_PATH_TEMPLATE
#define NET_CLASS_PATH_TEMPLATE "/sys/class/net/%s"
#endif
#ifndef NETDEV_IB_PATH_TEMPLATE
#define NETDEV_IB_PATH_TEMPLATE "/sys/class/net/%s/device/infiniband"
#endif
#define MAX_PATH_LEN 512
#define MAX_GID_TEXT_LEN 64
#define MAX_BOND_SLAVES_TEXT_LEN 1024
#define MAX_STATE_TEXT_LEN 32
#define MAX_TYPE_TEXT_LEN 32
#define MAX_GROUP_CNT 16
#define MAX_HCA_COUNT 64
#define MAX_NAME_LEN 64
#define PORT_STATE_ACTIVE 4

/* ───────── 业务结构 ───────── */
typedef struct {
    int npuIds[MAX_NPU_COUNT];
    unsigned int npuCnt;
    unsigned int nicIdx[MAX_HCA_COUNT];
    unsigned int nicCnt;
} AffinityGroup;

typedef struct {
    char nicNames[MAX_HCA_COUNT][MAX_NAME_LEN];
    unsigned int nicCount;
    bool affined[MAX_NPU_COUNT][MAX_HCA_COUNT];
} AffinityInfo;

typedef struct {
    const char (*npuBdfs)[MAX_NAME_LEN];
    AffinityInfo* info;
    AffinityGroup groups[MAX_GROUP_CNT];
    unsigned int groupCount;
    unsigned int curGroupIdx;
    bool inGroup;
    int containerDepth;
} GroupCtx;

static bool TagIs(const TagEntry* e, const char* name) { return strcmp(e->tagName, name) == 0; }

/* ─── 硬件枚举 ─── */

static void BuildNpuBdfTable(char bdfs[MAX_NPU_COUNT][MAX_NAME_LEN])
{
    int npuCnt = hal_get_visible_device_count();
    if (npuCnt <= 0 || npuCnt > (int)MAX_NPU_COUNT) {
        TOPO_ERR("BuildNpuBdfTable: invalid npuCnt=%d", npuCnt);
        return;
    }
    for (int userDevId = 0; userDevId < npuCnt; userDevId++) {
        int phyId = -1;
        int convRet = hal_get_phyid_from_userdevid(userDevId, &phyId);
        if (convRet != 0 || phyId < 0 || phyId >= (int)MAX_NPU_COUNT) {
            TOPO_INFO("BuildNpuBdfTable: skip userId=%d, ret=%d, phyId=%d", userDevId, convRet, phyId);
            continue;
        }
        struct dcmi_pcie_info_all pcieInfo;
        if (hal_get_device_pcie_info(phyId, &pcieInfo) == 0) {
            int ret = sprintf_s(
                bdfs[phyId], MAX_NAME_LEN, "%04x:%02x:%02x.%x", pcieInfo.domain, pcieInfo.bdf_busid,
                pcieInfo.bdf_deviceid, pcieInfo.bdf_funcid);
            if (ret < 0) {
                TOPO_ERR("BuildNpuBdfTable: sprintf_s failed for phyId=%d ret=%d", phyId, ret);
                bdfs[phyId][0] = '\0';
                continue;
            }
        } else {
            TOPO_INFO("BuildNpuBdfTable: hal_get_device_pcie_info unavailable, phyId=%d", phyId);
            bdfs[phyId][0] = '\0';
        }
    }
}

/* ─── 亲和分组构建 ─── */

static void TryAddNpuByBdf(const TagEntry* e, GroupCtx* ctx)
{
    const char* busId = TagFindAttr(e, "busid");
    if (busId == NULL || busId[0] == '\0') {
        return;
    }
    if (ctx->curGroupIdx >= MAX_GROUP_CNT) {
        return;
    }

    /* 遍历本进程可见 NPU 的 BDF 表，找与 busId 匹配的那个 NPU */
    int npuCount = hal_get_visible_device_count();
    if (npuCount <= 0 || npuCount > (int)MAX_NPU_COUNT) {
        TOPO_INFO("TryAddNpuByBdf: invalid npuCount=%d", npuCount);
        return;
    }
    for (int userDevId = 0; userDevId < npuCount; userDevId++) {
        int phyId = -1;
        int convRet = hal_get_phyid_from_userdevid(userDevId, &phyId);
        if (convRet != 0 || phyId < 0 || phyId >= (int)MAX_NPU_COUNT) {
            TOPO_INFO("TryAddNpuByBdf: skip userId=%d, ret=%d, phyId=%d", userDevId, convRet, phyId);
            continue;
        }
        if (ctx->npuBdfs[phyId][0] == '\0') {
            continue;
        }
        if (strcmp(busId, ctx->npuBdfs[phyId]) != 0) {
            continue;
        }

        /* busId 匹配 → 将 NPU[phyId] 加入亲和组 */
        AffinityGroup* group = &ctx->groups[ctx->curGroupIdx];
        unsigned int groupCnt = group->npuCnt;
        if (groupCnt > MAX_NPU_COUNT) {
            groupCnt = MAX_NPU_COUNT;
        }

        /* 检查该 NPU 是否已在组内，避免重复占用槽位 */
        bool alreadyInGroup = false;
        for (unsigned int existIdx = 0; existIdx < groupCnt; existIdx++) {
            if (group->npuIds[existIdx] == phyId) {
                alreadyInGroup = true;
                break;
            }
        }
        if (!alreadyInGroup && groupCnt < MAX_NPU_COUNT) {
            group->npuIds[groupCnt] = phyId;
            group->npuCnt = groupCnt + 1;
        }
        break;
    }
}

static void GroupEnterOrSkip(GroupCtx* ctx, int depth)
{
    if (ctx->inGroup && depth <= ctx->containerDepth) {
        ctx->inGroup = false;
    }
    if (!ctx->inGroup && ctx->groupCount < MAX_GROUP_CNT) {
        ctx->curGroupIdx = ctx->groupCount;
        ctx->groupCount++;
        ctx->containerDepth = depth;
        ctx->inGroup = true;
    }
}

static void HandlePciTag(const TagEntry* e, GroupCtx* ctx)
{
    if (!e->isSelfClose) {
        GroupEnterOrSkip(ctx, e->depth);
        if (ctx->inGroup) {
            TryAddNpuByBdf(e, ctx);
        }
        return;
    }
    if (ctx->inGroup) {
        TryAddNpuByBdf(e, ctx);
    }
}

static void HandleUbTag(const TagEntry* e, GroupCtx* ctx)
{
    if (!e->isSelfClose) {
        GroupEnterOrSkip(ctx, e->depth);
    }
}

static void HandleNpuTag(const TagEntry* e, GroupCtx* ctx)
{
    if (!ctx->inGroup) {
        return;
    }
    const char* chipId = TagFindAttr(e, "chipphyid");
    if (chipId == NULL) {
        TOPO_WARN("HandleNpuTag: npu tag without chipphyid");
        return;
    }
    int phyId = atoi(chipId);
    if (phyId < 0 || phyId >= (int)MAX_NPU_COUNT) {
        TOPO_WARN("HandleNpuTag: invalid chipphyid=%s, phyId=%d", chipId, phyId);
        return;
    }
    /* 跳过当前进程不可见的设备 */
    int userDevId = -1;
    if (hal_get_userdevid_by_phyid(phyId, &userDevId) != 0) {
        TOPO_INFO("HandleNpuTag: hal_get_userdevid_by_phyid unavailable, phyId=%d", phyId);
        return;
    }

    unsigned int gIdx = ctx->curGroupIdx;
    if (gIdx >= MAX_GROUP_CNT) {
        TOPO_ERR("HandleNpuTag: group index overflow, gIdx=%u >= MAX_GROUP_CNT=%d", gIdx, MAX_GROUP_CNT);
        return;
    }

    /* 去重：同组已有该 phyId 则跳过，防止重复占用 npuIds 槽位 */
    AffinityGroup* group = &ctx->groups[gIdx];
    unsigned int groupNpuCnt = group->npuCnt;
    if (groupNpuCnt > MAX_NPU_COUNT) {
        groupNpuCnt = MAX_NPU_COUNT;
    }
    for (unsigned int existIdx = 0; existIdx < groupNpuCnt; existIdx++) {
        if (group->npuIds[existIdx] == phyId) {
            return;
        }
    }
    if (groupNpuCnt < MAX_NPU_COUNT) {
        group->npuIds[groupNpuCnt] = phyId;
        group->npuCnt = groupNpuCnt + 1;
    }
}

/* 将 NIC 名去重加入 info（网卡数累计到 info->nicCount），返回 TOPO_SUCCESS 并通过 nicIdx 输出索引 */
static TopoAddrResult DedupNetNic(AffinityInfo* info, const char* name, unsigned int* nicIdx)
{
    unsigned int curCnt = info->nicCount;
    if (curCnt > MAX_HCA_COUNT) {
        curCnt = MAX_HCA_COUNT;
    }
    unsigned int idx = 0;
    for (; idx < curCnt; idx++) {
        if (strcmp(info->nicNames[idx], name) == 0) {
            *nicIdx = idx;
            return TOPO_SUCCESS;
        }
    }
    if (idx >= MAX_HCA_COUNT) {
        TOPO_INFO("DedupNetNic: NIC count overflow, nicCount=%u, dropping name=%s", info->nicCount, name);
        return TOPO_ERR_MEMORY;
    }
    int ret = strcpy_s(info->nicNames[idx], sizeof(info->nicNames[0]), name);
    if (ret != 0) {
        TOPO_ERR("DedupNetNic: strcpy_s failed for nic name=%s ret=%d", name, ret);
        return TOPO_ERR_INTERNAL;
    }
    info->nicCount++;
    *nicIdx = idx;
    return TOPO_SUCCESS;
}

static void HandleNetTag(const TagEntry* e, GroupCtx* ctx)
{
    if (!ctx->inGroup) {
        return;
    }
    const char* name = TagFindAttr(e, "name");
    if (name == NULL) {
        TOPO_WARN("HandleNetTag: net tag without name attr");
        return;
    }
    if (ctx->info == NULL) {
        return;
    }

    unsigned int nicIdx;
    if (DedupNetNic(ctx->info, name, &nicIdx) != TOPO_SUCCESS) {
        return;
    }

    unsigned int gIdx = ctx->curGroupIdx;
    if (gIdx >= MAX_GROUP_CNT) {
        TOPO_ERR("HandleNetTag: group index overflow, gIdx=%u >= MAX_GROUP_CNT=%d", gIdx, MAX_GROUP_CNT);
        return;
    }
    AffinityGroup* group = &ctx->groups[gIdx];
    /* 组内去重：同名 NIC 只加入一次，避免重复占用 nicIdx 槽位 */
    unsigned int groupNicCnt = group->nicCnt;
    if (groupNicCnt > MAX_HCA_COUNT) {
        groupNicCnt = MAX_HCA_COUNT;
    }
    for (unsigned int existIdx = 0; existIdx < groupNicCnt; existIdx++) {
        if (group->nicIdx[existIdx] == nicIdx) {
            return;
        }
    }
    if (groupNicCnt < MAX_HCA_COUNT) {
        group->nicIdx[groupNicCnt] = nicIdx;
        group->nicCnt = groupNicCnt + 1;
    }
}

/* 将 XML 解析期的分组中间态展开为 affined 二维矩阵，供 O(1) 亲和查询 */
static void BuildAffinityMatrix(AffinityInfo* info, const AffinityGroup* groups, unsigned int groupCount)
{
    TOPO_PERF_BEGIN(BuildAffinityMatrix);
    unsigned int groupCnt = groupCount;
    if (groupCnt > MAX_GROUP_CNT) {
        groupCnt = MAX_GROUP_CNT;
    }

    for (unsigned int g = 0; g < groupCnt; g++) {
        unsigned int npuCnt = groups[g].npuCnt;
        if (npuCnt > MAX_NPU_COUNT) {
            npuCnt = MAX_NPU_COUNT;
        }
        unsigned int nicCnt = groups[g].nicCnt;
        if (nicCnt > MAX_HCA_COUNT) {
            nicCnt = MAX_HCA_COUNT;
        }
        for (unsigned int ni = 0; ni < npuCnt; ni++) {
            int npuId = groups[g].npuIds[ni];
            if (npuId < 0 || npuId >= (int)MAX_NPU_COUNT) {
                continue;
            }
            for (unsigned int nci = 0; nci < nicCnt; nci++) {
                unsigned int nicIdx = groups[g].nicIdx[nci];
                if (nicIdx < MAX_HCA_COUNT) {
                    info->affined[(unsigned int)npuId][nicIdx] = true;
                }
            }
        }
    }
    TOPO_PERF_END(BuildAffinityMatrix);
}

static TopoAddrResult BuildAffinityGroups(const TagEntry* tags, unsigned int tagCount, AffinityInfo* info)
{
    if (info == NULL) {
        TOPO_ERR("BuildAffinityGroups: invalid argument (info=%p)", info);
        return TOPO_ERR_PARA;
    }
    char npuBdfs[MAX_NPU_COUNT][MAX_NAME_LEN] = {{0}};
    BuildNpuBdfTable(npuBdfs);
    (void)memset_s(info, sizeof(*info), 0, sizeof(*info));

    GroupCtx ctx = {
        .npuBdfs = (const char(*)[MAX_NAME_LEN])npuBdfs,
        .info = info,
        .groupCount = 0,
        .curGroupIdx = 0,
        .inGroup = false,
        .containerDepth = -1,
    };

    for (unsigned int i = 0; i < tagCount; i++) {
        const TagEntry* e = &tags[i];

        if (TagIs(e, "pci")) {
            HandlePciTag(e, &ctx);
            continue;
        }
        if (TagIs(e, "ub")) {
            HandleUbTag(e, &ctx);
            continue;
        }
        if (TagIs(e, "npu")) {
            HandleNpuTag(e, &ctx);
            continue;
        }
        if (TagIs(e, "net")) {
            HandleNetTag(e, &ctx);
            continue;
        }
    }

    BuildAffinityMatrix(info, ctx.groups, ctx.groupCount);

    if (info->nicCount == 0) {
        TOPO_ERR("no NICs found in XML, cannot build affinity groups");
        return TOPO_ERR_NOT_FOUND;
    }
    return TOPO_SUCCESS;
}

/* ─── 合成：ParseXml = ParseXmlTags + BuildAffinityGroups ─── */

static TopoAddrResult ParseXml(AffinityInfo* info)
{
    TagEntry tags[MAX_TAG_ENTRIES];
    unsigned int tagCount = 0;
    TopoAddrResult ret = ParseXmlTags(XML_PATH, tags, &tagCount, MAX_TAG_ENTRIES);
    if (ret != TOPO_SUCCESS) {
        TOPO_INFO("ParseXml: %s unavailable (ret=%d), try %s", XML_PATH, ret, XML_ETC_PATH);
        ret = ParseXmlTags(XML_ETC_PATH, tags, &tagCount, MAX_TAG_ENTRIES);
    }
    if (ret != TOPO_SUCCESS) {
        TOPO_INFO("ParseXml: both %s and %s unavailable (ret=%d)", XML_PATH, XML_ETC_PATH, ret);
        return ret;
    }
    return BuildAffinityGroups(tags, tagCount, info);
}

/* 枚举系统HCA名，结果写入 info->nicNames/nicCount */
static TopoAddrResult EnumerateNicNames(AffinityInfo* info)
{
    if (info == NULL) {
        TOPO_ERR("EnumerateNicNames: invalid argument (info=%p)", info);
        return TOPO_ERR_PARA;
    }
    IbvVerbsOps ops;
    if (hal_get_ibv_ops(&ops) != 0) {
        return TOPO_ERR_SYSCALL;
    }
    int numDevices = 0;
    struct ibv_device** deviceList = ops.getDeviceList(&numDevices);
    if (deviceList == NULL) {
        TOPO_WARN("EnumerateNicNames: ibv_get_device_list failed, errno=%d(%s)", errno, strerror(errno));
        return TOPO_ERR_SYSCALL;
    }
    for (int devIdx = 0; devIdx < numDevices; devIdx++) {
        const char* name = ops.getDeviceName(deviceList[devIdx]);
        if (name == NULL || name[0] == '\0') {
            continue;
        }
        if (strlen(name) >= MAX_NAME_LEN) {
            continue;
        }
        unsigned int nicIdx = 0;
        if (DedupNetNic(info, name, &nicIdx) == TOPO_ERR_MEMORY) {
            break;
        }
    }
    ops.freeDeviceList(deviceList);

    if (info->nicCount == 0) {
        TOPO_INFO("EnumerateNicNames: no HCA reported by libibverbs");
        return TOPO_ERR_NOT_FOUND;
    }
    return TOPO_SUCCESS;
}

/* 逐个查询 NPU×HCA的拓扑类型，DCMI_TOPO_TYPE_UB 记为亲和，直接填充 affined 矩阵；
   单个查询失败（驱动不识别该HCA）跳过继续，全部查询失败才整体报错 */
static TopoAddrResult BuildAffinityFromDriver(AffinityInfo* info)
{
    TOPO_PERF_BEGIN(BuildAffinityFromDriver);
    (void)memset_s(info, sizeof(*info), 0, sizeof(*info));
    TopoAddrResult ret = EnumerateNicNames(info);
    if (ret != TOPO_SUCCESS) {
        TOPO_INFO("BuildAffinityFromDriver: cannot enumerate HCAs, ret=%d", ret);
        TOPO_PERF_END(BuildAffinityFromDriver);
        return ret;
    }

    int npuCount = hal_get_visible_device_count();
    if (npuCount <= 0 || npuCount > (int)MAX_NPU_COUNT) {
        TOPO_ERR("BuildAffinityFromDriver: invalid npuCount=%d", npuCount);
        TOPO_PERF_END(BuildAffinityFromDriver);
        return TOPO_ERR_INTERNAL;
    }
    unsigned int nicCount = info->nicCount;
    if (nicCount > MAX_HCA_COUNT) {
        TOPO_ERR("BuildAffinityFromDriver: HCA count overflow, nicCount=%u (max=%d)", nicCount, MAX_HCA_COUNT);
        TOPO_PERF_END(BuildAffinityFromDriver);
        return TOPO_ERR_INTERNAL;
    }

    unsigned int totalQuery = 0;
    unsigned int skippedQuery = 0;
    for (int userDevId = 0; userDevId < npuCount; userDevId++) {
        int phyId = -1;
        int convRet = hal_get_phyid_from_userdevid(userDevId, &phyId);
        if (convRet != 0 || phyId < 0 || phyId >= (int)MAX_NPU_COUNT) {
            TOPO_INFO("BuildAffinityFromDriver: skip userId=%d, ret=%d, phyId=%d", userDevId, convRet, phyId);
            continue;
        }
        unsigned int logicId = 0;
        int logicRet = hal_get_logicid_from_userdevid(userDevId, &logicId);
        if (logicRet != 0) {
            TOPO_INFO("BuildAffinityFromDriver: skip NPU without logic id, userId=%d, ret=%d", userDevId, logicRet);
            continue;
        }
        for (unsigned int nicIdx = 0; nicIdx < nicCount; nicIdx++) {
            int topoType = DCMI_TOPO_TYPE_BUTT;
            int drvRet = hal_get_topo_info_by_device_id_and_nic_name(
                (int)logicId, info->nicNames[nicIdx], (int)strlen(info->nicNames[nicIdx]), &topoType);

            totalQuery++;
            if (drvRet != 0) {
                /* 驱动不识别该HCA（如与本产品无关的IB 设备）：跳过并继续，单个查询失败不拖垮整条回退路径 */
                skippedQuery++;
                TOPO_INFO(
                    "BuildAffinityFromDriver: skip HCA unknown to driver, drvRet=%d, phyId=%d, hca=%s", drvRet, phyId,
                    info->nicNames[nicIdx]);
                continue;
            }
            TOPO_INFO(
                "BuildAffinityFromDriver: phyId=%d, logicId=%u, drvRet=%d, topoType=%d, hca=%s", phyId, logicId, drvRet,
                topoType, info->nicNames[nicIdx]);
            /* 成功时拓扑类型在 topoType 出参，DCMI_TOPO_TYPE_UB 表示HCA与 NPU 亲和 */
            if (topoType == DCMI_TOPO_TYPE_UB) {
                info->affined[phyId][nicIdx] = true;
            }
        }
    }
    /* 全部查询均失败（含零查询）说明驱动拓扑接口不可用，才整体报错 */
    if (skippedQuery == totalQuery) {
        TOPO_INFO(
            "BuildAffinityFromDriver: no HCA topo query succeeded, totalQuery=%u, skippedQuery=%u", totalQuery,
            skippedQuery);
        TOPO_PERF_END(BuildAffinityFromDriver);
        return TOPO_ERR_INTERNAL;
    }
    TOPO_PERF_END(BuildAffinityFromDriver);
    return TOPO_SUCCESS;
}

/* ─── 打印 NPU → 网卡名 → IP 分配结果 ─── */
static void LogAssignResult(
    const AffinityInfo* info, const bool nicValid[MAX_HCA_COUNT], const NpuNicIp nicIps[MAX_HCA_COUNT],
    const NpuNicIp npuIps[MAX_NPU_COUNT])
{
    for (int ni = 0; ni < (int)MAX_NPU_COUNT; ni++) {
        if (npuIps[ni].addr[0] == '\0') {
            continue;
        }
        /* 反向查找该 IP 对应的 NIC 名 */
        const char* nicName = NULL;
        for (unsigned int j = 0; j < info->nicCount; j++) {
            if (nicValid[j] && strcmp(npuIps[ni].addr, nicIps[j].addr) == 0) {
                nicName = info->nicNames[j];
                break;
            }
        }
        TOPO_INFO("NPU %d → %s (%s)", ni, npuIps[ni].addr, nicName ? nicName : "?");
    }
}

/* ─── 按亲和分组分发全量 NPU 的 RoCE IP ─── */

/**
 * @brief 算出某个 NPU 从可用网卡列表的第几张开始找卡
 *
 * 把 phyId 当作以可用网卡数为进制的数，各位数字相加后再对可用网卡数取余。
 * 这样编号相差较大的 NPU 不会总是从同一张网卡开始。
 *
 * @param npuPhyId NPU 物理 ID
 * @param nicCount 该 NPU 的可用网卡数
 * @return 起始下标，取值 [0, nicCount)；nicCount 不超过 1 时返回 0
 */
static unsigned int GetStartNicIndex(int npuPhyId, unsigned int nicCount)
{
    if (nicCount <= 1) {
        return 0;
    }
    unsigned int sum = 0;
    unsigned int value = (unsigned int)npuPhyId;
    while (value != 0) {
        sum += value % nicCount;
        value /= nicCount;
    }
    return sum % nicCount;
}

/**
 * @brief 列出该 NPU 在本进程内可以使用的网卡编号（从小到大）
 *
 * 可用的条件是：网卡在本进程可见、IP 能解析出来，并且与该 NPU 有亲和关系。
 *
 * @param npuPhyId NPU 物理 ID
 * @param info 亲和信息
 * @param nicValid 各网卡的 IP 是否解析成功，下标为网卡编号
 * @param nics 输出可用网卡编号
 * @param nicCount 输出可用网卡数量
 * @return 正常返回 TOPO_SUCCESS，参数非法返回 TOPO_ERR_PARA
 */
static TopoAddrResult GetUsableNics(
    int npuPhyId, const AffinityInfo* info, const bool nicValid[MAX_HCA_COUNT], unsigned int nics[MAX_HCA_COUNT],
    unsigned int* nicCount)
{
    TOPO_RET_PTR_NULL(info);
    TOPO_RET_PTR_NULL(nicValid);
    TOPO_RET_PTR_NULL(nics);
    TOPO_RET_PTR_NULL(nicCount);
    TOPO_RET_IF(
        npuPhyId < 0 || npuPhyId >= (int)MAX_NPU_COUNT, TOPO_ERR_PARA, "GetUsableNics: invalid npuPhyId=%d", npuPhyId);

    unsigned int totalNicCount = info->nicCount;
    if (totalNicCount > MAX_HCA_COUNT) {
        TOPO_ERR("GetUsableNics: nicCount=%u exceeds MAX_HCA_COUNT", totalNicCount);
        return TOPO_ERR_PARA;
    }

    unsigned int count = 0;
    for (unsigned int nicIdx = 0; nicIdx < totalNicCount; nicIdx++) {
        if (nicValid[nicIdx] && info->affined[npuPhyId][nicIdx]) {
            nics[count] = nicIdx;
            count++;
        }
    }
    *nicCount = count;
    return TOPO_SUCCESS;
}

/**
 * @brief 在这些可用网卡中选一张当前分到 NPU 最少的
 *
 * 从 startIndex 开始按顺序逐个比较可用网卡（到末尾后回到开头），只保留数量更小的那张，
 * 所以数量相同时选最先遇到的那张。
 *
 * @param nics 可用网卡编号列表
 * @param nicCount 可用网卡数量
 * @param startIndex 回环比较的起始下标
 * @param npuCountPerNic 各网卡当前分到的 NPU 数量
 * @param nicIdx 输出选中的网卡编号
 * @return 选中返回 TOPO_SUCCESS，没有可用网卡返回 TOPO_ERR_NOT_FOUND
 */
static TopoAddrResult SelectLeastLoadedNic(
    const unsigned int nics[MAX_HCA_COUNT], unsigned int nicCount, unsigned int startIndex,
    const unsigned int npuCountPerNic[MAX_HCA_COUNT], unsigned int* nicIdx)
{
    TOPO_RET_PTR_NULL(nics);
    TOPO_RET_PTR_NULL(npuCountPerNic);
    TOPO_RET_PTR_NULL(nicIdx);
    TOPO_RET_IF(
        nicCount > MAX_HCA_COUNT, TOPO_ERR_PARA, "SelectLeastLoadedNic: nicCount=%u exceeds MAX_HCA_COUNT", nicCount);
    TOPO_RET_IF(nicCount == 0, TOPO_ERR_NOT_FOUND, "SelectLeastLoadedNic: no usable nic");
    TOPO_RET_IF(
        startIndex >= nicCount, TOPO_ERR_PARA, "SelectLeastLoadedNic: startIndex=%u out of range, nicCount=%u",
        startIndex, nicCount);

    bool found = false;
    unsigned int bestNic = 0;
    for (unsigned int offset = 0; offset < nicCount; offset++) {
        unsigned int index = (startIndex + offset) % nicCount;
        unsigned int nic = nics[index];
        if (nic >= MAX_HCA_COUNT) {
            TOPO_WARN("SelectLeastLoadedNic: skip nic index %u, out of range", nic);
            continue;
        }
        if (!found || npuCountPerNic[nic] < npuCountPerNic[bestNic]) {
            found = true;
            bestNic = nic;
        }
    }
    if (!found) {
        TOPO_ERR("SelectLeastLoadedNic: no valid nic in %u candidates", nicCount);
        return TOPO_ERR_NOT_FOUND;
    }
    *nicIdx = bestNic;
    return TOPO_SUCCESS;
}

/**
 * @brief 记录本进程能看到哪些 NPU
 *
 * @param npuCount 本进程可见设备数
 * @param npuVisible 输出各 phyId 是否可见，下标为 NPU 物理 ID
 */
static void MarkVisibleNpus(int npuCount, bool npuVisible[MAX_NPU_COUNT])
{
    for (int userDevId = 0; userDevId < npuCount; userDevId++) {
        int npuPhyId = -1;
        int convRet = hal_get_phyid_from_userdevid(userDevId, &npuPhyId);
        if (convRet != 0 || npuPhyId < 0 || npuPhyId >= (int)MAX_NPU_COUNT) {
            TOPO_INFO("MarkVisibleNpus: skip userId=%d, ret=%d, phyId=%d", userDevId, convRet, npuPhyId);
            continue;
        }
        npuVisible[npuPhyId] = true;
    }
}

/**
 * @brief 为本进程可见的所有 NPU 生成 IP 分配表
 *
 * 每个可见 NPU 只取一次可用网卡列表，后续分配直接使用；先给能用网卡少的 NPU 分卡，
 * 避免能用网卡多的 NPU 先把别人的卡占走，能用网卡数量相同的 NPU 按 phyId 从小到大处理。
 *
 * @param npuCount 本进程可见的 NPU 数量
 * @param info 亲和信息
 * @param nicValid 各网卡的 IP 是否解析成功，下标为网卡编号
 * @param nicIps 各网卡的 IP，下标为网卡编号
 * @param npuIps 输出分配表，下标为 NPU 的 phyId
 * @return 参数为空返回错误码，否则返回 TOPO_SUCCESS
 */
static TopoAddrResult BuildAssignmentTable(
    int npuCount, const AffinityInfo* info, const bool nicValid[MAX_HCA_COUNT], const NpuNicIp nicIps[MAX_HCA_COUNT],
    NpuNicIp npuIps[MAX_NPU_COUNT])
{
    TOPO_RET_PTR_NULL(info);
    TOPO_RET_PTR_NULL(nicValid);
    TOPO_RET_PTR_NULL(nicIps);
    TOPO_RET_PTR_NULL(npuIps);

    bool npuVisible[MAX_NPU_COUNT] = {false};
    MarkVisibleNpus(npuCount, npuVisible);

    unsigned int nicsOfNpu[MAX_NPU_COUNT][MAX_HCA_COUNT];
    unsigned int nicCounts[MAX_NPU_COUNT] = {0};
    unsigned int maxNicCount = 0;
    for (int npuPhyId = 0; npuPhyId < (int)MAX_NPU_COUNT; npuPhyId++) {
        if (!npuVisible[npuPhyId]) {
            continue;
        }
        unsigned int nicCount = 0;
        TopoAddrResult ret = GetUsableNics(npuPhyId, info, nicValid, nicsOfNpu[npuPhyId], &nicCount);
        if (ret != TOPO_SUCCESS) {
            TOPO_WARN("BuildAssignmentTable: skip phyId=%d, ret=%d", npuPhyId, ret);
            continue;
        }
        nicCounts[npuPhyId] = nicCount;
        if (nicCount > maxNicCount) {
            maxNicCount = nicCount;
        }
    }

    unsigned int npuCountPerNic[MAX_HCA_COUNT] = {0};
    for (unsigned int nicCount = 1; nicCount <= maxNicCount; nicCount++) {
        for (int npuPhyId = 0; npuPhyId < (int)MAX_NPU_COUNT; npuPhyId++) {
            if (!npuVisible[npuPhyId] || nicCounts[npuPhyId] != nicCount) {
                continue;
            }
            unsigned int startIndex = GetStartNicIndex(npuPhyId, nicCount);
            unsigned int nicIdx = 0;
            TopoAddrResult ret
                = SelectLeastLoadedNic(nicsOfNpu[npuPhyId], nicCount, startIndex, npuCountPerNic, &nicIdx);
            if (ret != TOPO_SUCCESS) {
                TOPO_WARN("BuildAssignmentTable: skip phyId=%d, ret=%d", npuPhyId, ret);
                continue;
            }

            int copyRet = strcpy_s(npuIps[npuPhyId].addr, sizeof(npuIps[0].addr), nicIps[nicIdx].addr);
            if (copyRet != 0) {
                TOPO_ERR(
                    "BuildAssignmentTable: strcpy_s failed, phyId=%d nicIdx=%u ret=%d ip=%s, skip", npuPhyId, nicIdx,
                    copyRet, nicIps[nicIdx].addr);
                continue;
            }
            npuIps[npuPhyId].type = nicIps[nicIdx].type;
            npuCountPerNic[nicIdx]++;
        }
    }
    return TOPO_SUCCESS;
}

/**
 * @brief 按亲和分组为全部 NPU 分配 RoCE IP，并返回指定 phyId 的那一条
 *
 * 每个 NPU 只在亲和网卡里选，且需要本进程可见、IP 能解析。
 * 亲和分组算法：
 * 1. 先给可用网卡少的 NPU 分，数量相同时按 phyId 从小到大分。
 *    避免这些NPU的可用网卡先被占用；
 * 2. 起始位置由 phyId 按公式算出。记该 NPU 的可用网卡数为 g，把 phyId 写成 g 进制的各位数字：
 *      phyId = d0 + d1*g + d2*g*g + ...
 *      start = (d0 + d1 + d2 + ...) % g
 *    目的是让 phyId 尽量均匀地落在 0..g-1 这几个起始位置上，同时避开直接用 phyId % g 的问题：
 *    phyId 相差 g 的整数倍时（如 g=4 时的 0 和 4），phyId % g 会算出同一个起点，这几个 NPU
 *    会同时挤向同一张网卡；改成各位数字相加后再取余，这种重合就被分开了。
 * 3. 从起始位置回环遍历全部可用网卡，选当前分到 NPU 最少的网卡，
 *    多个候选时选第一个遍历到的网卡。
 *
 * 例如 4 个 NPU、4 张网卡、每个 NPU 都能用全部 4 张：
 * NPU0 从第 0 张开始找，NPU1 从第 1 张开始找，以此类推，最终每个 NPU 各分到一张不同的网卡。
 *
 * @param phyId 要返回 IP 的 NPU 物理 ID
 * @param info 亲和信息
 * @param nicValid 各网卡的 IP 是否解析成功，下标为网卡编号
 * @param nicIps 各网卡的 IP，下标为网卡编号
 * @param out 输出该 NPU 的 RoCE IP
 * @return 分配成功返回 TOPO_SUCCESS，该 NPU 无可用网卡返回 TOPO_ERR_NOT_FOUND，其余为错误码
 */
static TopoAddrResult DispatchIpsByAffinityGroup(
    int phyId, const AffinityInfo* info, const bool nicValid[MAX_HCA_COUNT], const NpuNicIp nicIps[MAX_HCA_COUNT],
    NpuNicIp* out)
{
    TOPO_RET_PTR_NULL(info);
    TOPO_RET_PTR_NULL(nicValid);
    TOPO_RET_PTR_NULL(nicIps);
    TOPO_RET_PTR_NULL(out);
    if (phyId < 0 || phyId >= (int)MAX_NPU_COUNT) {
        TOPO_ERR("DispatchIpsByAffinityGroup: invalid phyId=%d", phyId);
        return TOPO_ERR_PARA;
    }
    int npuCount = hal_get_visible_device_count();
    if (npuCount <= 0 || npuCount > (int)MAX_NPU_COUNT) {
        TOPO_ERR("DispatchIpsByAffinityGroup: invalid npuCount=%d", npuCount);
        return TOPO_ERR_INTERNAL;
    }
    unsigned int nicCount = info->nicCount;
    if (nicCount == 0 || nicCount > MAX_HCA_COUNT) {
        TOPO_ERR("DispatchIpsByAffinityGroup: invalid nicCount=%u", nicCount);
        return TOPO_ERR_INTERNAL;
    }

    NpuNicIp npuIps[MAX_NPU_COUNT];
    (void)memset_s(npuIps, sizeof(npuIps), 0, sizeof(npuIps));
    TopoAddrResult ret = BuildAssignmentTable(npuCount, info, nicValid, nicIps, npuIps);
    if (ret != TOPO_SUCCESS) {
        TOPO_ERR(
            "DispatchIpsByAffinityGroup: build assignment table failed, phyId=%d npuCount=%d nicCount=%u ret=%d", phyId,
            npuCount, nicCount, ret);
        return ret;
    }

    LogAssignResult(info, nicValid, nicIps, npuIps);

    if (npuIps[phyId].addr[0] != '\0') {
        int copyRet = strcpy_s(out->addr, sizeof(out->addr), npuIps[phyId].addr);
        if (copyRet != 0) {
            TOPO_ERR(
                "DispatchIpsByAffinityGroup: strcpy_s failed for outIp, phyId=%d ret=%d buf=%zu ip=%s", phyId, copyRet,
                sizeof(out->addr), npuIps[phyId].addr);
            return TOPO_ERR_INTERNAL;
        }
        out->type = npuIps[phyId].type;
        return TOPO_SUCCESS;
    }
    TOPO_ERR("no IP assigned for phyId=%d", phyId);
    return TOPO_ERR_NOT_FOUND;
}

/* ─── 名称 → IP 转换 ─── */

static bool IsLinkLocalIpv6(const struct in6_addr* addr)
{
    /* 链路本地前缀 fe80::/64：前 64 位为 fe80:0000:0000:0000 */
    return addr->s6_addr32[0] == htonl(0xfe800000) && addr->s6_addr32[1] == 0UL;
}

/* 直接以 eth 名查 IP：优先 IPv4，无 IPv4 时回退到查到的第一个非链路本地 IPv6 */
static TopoAddrResult EthToIp(const char* eth, NpuNicIp* out)
{
    struct ifaddrs* ifaddr = NULL;
    if (getifaddrs(&ifaddr) == -1) {
        TOPO_ERR("EthToIp: getifaddrs failed, errno=%d(%s)", errno, strerror(errno));
        return TOPO_ERR_SYSCALL;
    }

    char ipv6[MAX_NET_ADDR_LEN] = {0};
    bool hasIpv6 = false;
    for (struct ifaddrs* ifa = ifaddr; ifa != NULL; ifa = ifa->ifa_next) {
        if (ifa->ifa_addr == NULL || ifa->ifa_name == NULL) {
            continue;
        }
        if (strcmp(ifa->ifa_name, eth) != 0) {
            continue;
        }
        /* 网卡 down / link down 了跳过，避免选中不可用网卡而不去亲和其它网卡 */
        if ((ifa->ifa_flags & (IFF_UP | IFF_RUNNING)) != (IFF_UP | IFF_RUNNING)) {
            continue;
        }
        if (ifa->ifa_addr->sa_family == AF_INET) {
            struct sockaddr_in* sin = (struct sockaddr_in*)ifa->ifa_addr;
            if (inet_ntop(AF_INET, &sin->sin_addr, out->addr, (socklen_t)sizeof(out->addr)) != NULL) {
                out->type = NPU_NIC_ADDR_TYPE_IPV4;
                freeifaddrs(ifaddr);
                return TOPO_SUCCESS;
            }
            continue;
        }
        /* 无 IPv4 时回退：记住第一个非链路本地 IPv6，遍历完仍未找到 IPv4 再返回 */
        if (ifa->ifa_addr->sa_family == AF_INET6 && !hasIpv6) {
            struct sockaddr_in6* sin6 = (struct sockaddr_in6*)ifa->ifa_addr;
            if (IsLinkLocalIpv6(&sin6->sin6_addr)) {
                continue;
            }
            /* IPv4-mapped IPv6（::ffff:a.b.c.d）本质是 IPv4，取内嵌 IPv4 按 IPv4 处理 */
            if (IN6_IS_ADDR_V4MAPPED(&sin6->sin6_addr)) {
                struct in_addr v4;
                v4.s_addr = sin6->sin6_addr.s6_addr32[3];
                if (inet_ntop(AF_INET, &v4, out->addr, (socklen_t)sizeof(out->addr)) != NULL) {
                    out->type = NPU_NIC_ADDR_TYPE_IPV4;
                    freeifaddrs(ifaddr);
                    return TOPO_SUCCESS;
                }
                continue;
            }
            if (inet_ntop(AF_INET6, &sin6->sin6_addr, ipv6, (socklen_t)sizeof(ipv6)) != NULL) {
                hasIpv6 = true;
            }
        }
    }
    freeifaddrs(ifaddr);

    if (hasIpv6) {
        if (strcpy_s(out->addr, sizeof(out->addr), ipv6) != 0) {
            return TOPO_ERR_INTERNAL;
        }
        out->type = NPU_NIC_ADDR_TYPE_IPV6;
        return TOPO_SUCCESS;
    }
    return TOPO_ERR_NOT_FOUND;
}

/* 读取目录下首个非隐藏目录项名 */
static TopoAddrResult ReadFirstDirEntry(const char* dirPath, char* out, size_t outSize)
{
    TOPO_RET_PTR_NULL(dirPath);
    TOPO_RET_PTR_NULL(out);
    if (outSize == 0) {
        TOPO_ERR("ReadFirstDirEntry: outSize is 0");
        return TOPO_ERR_PARA;
    }

    DIR* dir = opendir(dirPath);
    if (dir == NULL) {
        TOPO_INFO("ReadFirstDirEntry: cannot open %s, errno=%d(%s)", dirPath, errno, strerror(errno));
        return TOPO_ERR_NOT_FOUND;
    }

    out[0] = '\0';
    struct dirent* entry = readdir(dir);
    while (entry != NULL) {
        if (entry->d_name[0] != '.') {
            (void)strncpy_s(out, outSize, entry->d_name, outSize - 1);
            break;
        }
        entry = readdir(dir);
    }
    closedir(dir);

    if (out[0] == '\0') {
        TOPO_INFO("ReadFirstDirEntry: no entry under %s", dirPath);
        return TOPO_ERR_NOT_FOUND;
    }
    return TOPO_SUCCESS;
}

/* 读取 device/net 下首个网卡名 */
static TopoAddrResult GetHcaNetdevName(const char* hca, char* eth, size_t ethSize)
{
    TOPO_RET_PTR_NULL(hca);
    TOPO_RET_PTR_NULL(eth);
    if (ethSize == 0) {
        TOPO_ERR("GetHcaNetdevName: ethSize is 0");
        return TOPO_ERR_PARA;
    }
    char netPath[MAX_PATH_LEN];
    int ret = sprintf_s(netPath, sizeof(netPath), HCA_NET_PATH_TEMPLATE, hca);
    if (ret < 0) {
        TOPO_ERR("GetHcaNetdevName: sprintf_s failed for hca=%s ret=%d", hca, ret);
        return TOPO_ERR_INTERNAL;
    }

    TopoAddrResult dirRet = ReadFirstDirEntry(netPath, eth, ethSize);
    if (dirRet != TOPO_SUCCESS) {
        TOPO_INFO("GetHcaNetdevName: no net entry for hca=%s, ret=%d", hca, dirRet);
    }
    return dirRet;
}

/* 读取 device/infiniband 下首个 HCA 名 */
static TopoAddrResult GetNetdevHcaName(const char* eth, char* hca, size_t hcaSize)
{
    TOPO_RET_PTR_NULL(eth);
    TOPO_RET_PTR_NULL(hca);
    if (hcaSize == 0) {
        TOPO_ERR("GetNetdevHcaName: hcaSize is 0");
        return TOPO_ERR_PARA;
    }
    char ibPath[MAX_PATH_LEN];
    int ret = sprintf_s(ibPath, sizeof(ibPath), NETDEV_IB_PATH_TEMPLATE, eth);
    if (ret < 0) {
        TOPO_ERR("GetNetdevHcaName: sprintf_s failed for eth=%s ret=%d", eth, ret);
        return TOPO_ERR_INTERNAL;
    }

    TopoAddrResult dirRet = ReadFirstDirEntry(ibPath, hca, hcaSize);
    if (dirRet != TOPO_SUCCESS) {
        TOPO_INFO("GetNetdevHcaName: no infiniband entry for eth=%s, ret=%d", eth, dirRet);
    }
    return dirRet;
}

/* 读取 sysfs 单行文本并去掉行尾换行符 */
static TopoAddrResult ReadSysfsLine(const char* path, char* buf, size_t bufSize)
{
    TOPO_RET_PTR_NULL(path);
    TOPO_RET_PTR_NULL(buf);
    if (bufSize == 0) {
        TOPO_ERR("ReadSysfsLine: bufSize is 0");
        return TOPO_ERR_PARA;
    }

    FILE* fp = fopen(path, "r");
    if (fp == NULL) {
        TOPO_INFO("ReadSysfsLine: cannot open %s, errno=%d(%s)", path, errno, strerror(errno));
        return TOPO_ERR_NOT_FOUND;
    }
    bool ok = (fgets(buf, (int)bufSize, fp) != NULL);
    (void)fclose(fp);
    if (!ok) {
        return TOPO_ERR_NOT_FOUND;
    }
    buf[strcspn(buf, "\r\n")] = '\0';
    return TOPO_SUCCESS;
}

/* bond 主口：从成员口反查 HCA */
static TopoAddrResult FindBondMemberHca(const char* bond, char* hca, size_t hcaSize)
{
    TOPO_RET_PTR_NULL(bond);
    TOPO_RET_PTR_NULL(hca);
    if (hcaSize == 0) {
        TOPO_ERR("FindBondMemberHca: hcaSize is 0");
        return TOPO_ERR_PARA;
    }
    char slavesPath[MAX_PATH_LEN];
    int sprintfRet = sprintf_s(slavesPath, sizeof(slavesPath), NET_CLASS_PATH_TEMPLATE "/bonding/slaves", bond);
    if (sprintfRet < 0) {
        TOPO_ERR("FindBondMemberHca: sprintf_s failed for bond=%s ret=%d", bond, sprintfRet);
        return TOPO_ERR_INTERNAL;
    }
    char slaves[MAX_BOND_SLAVES_TEXT_LEN] = {0};
    if (ReadSysfsLine(slavesPath, slaves, sizeof(slaves)) != TOPO_SUCCESS) {
        return TOPO_ERR_NOT_FOUND;
    }

    char* save = NULL;
    for (char* member = strtok_s(slaves, " \t\r\n", &save); member != NULL; member = strtok_s(NULL, " \t\r\n", &save)) {
        TopoAddrResult ret = GetNetdevHcaName(member, hca, hcaSize);
        if (ret == TOPO_SUCCESS) {
            TOPO_INFO("FindBondMemberHca: bond=%s resolved by member=%s, hca=%s", bond, member, hca);
            return ret;
        }
        TOPO_INFO("FindBondMemberHca: bond=%s member=%s HCA not resolved, ret=%d", bond, member, ret);
    }
    return TOPO_ERR_NOT_FOUND;
}

/* 获取 bond 主口名；非从口返回 TOPO_ERR_NOT_FOUND */
static TopoAddrResult GetBondMasterName(const char* eth, char* master, size_t masterSize)
{
    TOPO_RET_PTR_NULL(eth);
    TOPO_RET_PTR_NULL(master);
    if (masterSize == 0) {
        TOPO_ERR("GetBondMasterName: masterSize is 0");
        return TOPO_ERR_PARA;
    }

    char linkPath[MAX_PATH_LEN];
    int ret = sprintf_s(linkPath, sizeof(linkPath), NET_CLASS_PATH_TEMPLATE "/master", eth);
    if (ret < 0) {
        TOPO_ERR("GetBondMasterName: sprintf_s failed for eth=%s ret=%d", eth, ret);
        return TOPO_ERR_INTERNAL;
    }

    char target[MAX_PATH_LEN];
    ssize_t len = readlink(linkPath, target, sizeof(target) - 1);
    if (len < 0) {
        if (errno == ENOENT) {
            return TOPO_ERR_NOT_FOUND;
        }
        TOPO_ERR("GetBondMasterName: readlink(%s) failed, errno=%d(%s)", linkPath, errno, strerror(errno));
        return TOPO_ERR_SYSCALL;
    }
    target[len] = '\0';

    const char* name = strrchr(target, '/');
    name = (name == NULL) ? target : (name + 1);
    if (name[0] == '\0') {
        TOPO_ERR("GetBondMasterName: invalid master link for eth=%s, target=%s", eth, target);
        return TOPO_ERR_INTERNAL;
    }
    if (strcpy_s(master, masterSize, name) != 0) {
        TOPO_ERR("GetBondMasterName: master name too long, eth=%s, name=%s", eth, name);
        return TOPO_ERR_INTERNAL;
    }
    return TOPO_SUCCESS;
}

/* 判断网卡 carrier/operstate 是否 up */
static TopoAddrResult IsNetdevLinkUp(const char* eth)
{
    TOPO_RET_PTR_NULL(eth);

    char path[MAX_PATH_LEN];
    char carrier[MAX_STATE_TEXT_LEN] = {0};
    char operstate[MAX_STATE_TEXT_LEN] = {0};

    int ret = sprintf_s(path, sizeof(path), NET_CLASS_PATH_TEMPLATE "/carrier", eth);
    if (ret < 0) {
        TOPO_ERR("IsNetdevLinkUp: sprintf_s failed for eth=%s ret=%d", eth, ret);
        return TOPO_ERR_INTERNAL;
    }
    TopoAddrResult stateRet = ReadSysfsLine(path, carrier, sizeof(carrier));
    if (stateRet != TOPO_SUCCESS) {
        return stateRet;
    }
    ret = sprintf_s(path, sizeof(path), NET_CLASS_PATH_TEMPLATE "/operstate", eth);
    if (ret < 0) {
        TOPO_ERR("IsNetdevLinkUp: sprintf_s failed for eth=%s ret=%d", eth, ret);
        return TOPO_ERR_INTERNAL;
    }
    stateRet = ReadSysfsLine(path, operstate, sizeof(operstate));
    if (stateRet != TOPO_SUCCESS) {
        return stateRet;
    }
    TOPO_INFO("IsNetdevLinkUp: eth=%s carrier=%s operstate=%s", eth, carrier, operstate);
    return ((carrier[0] == '1') && (strcmp(operstate, "up") == 0)) ? TOPO_SUCCESS : TOPO_ERR_NOT_FOUND;
}

/* 判断网卡自身 IFF_UP | IFF_RUNNING 是否满足 */
static TopoAddrResult IsNetdevSelfUp(const char* eth)
{
    TOPO_RET_PTR_NULL(eth);

    struct ifaddrs* ifaddr = NULL;
    if (getifaddrs(&ifaddr) == -1) {
        TOPO_ERR("IsNetdevSelfUp: getifaddrs failed, errno=%d(%s)", errno, strerror(errno));
        return TOPO_ERR_SYSCALL;
    }

    TopoAddrResult ret = TOPO_ERR_NOT_FOUND;
    for (struct ifaddrs* ifa = ifaddr; ifa != NULL; ifa = ifa->ifa_next) {
        if (ifa->ifa_name == NULL || strcmp(ifa->ifa_name, eth) != 0) {
            continue;
        }
        if ((ifa->ifa_flags & (IFF_UP | IFF_RUNNING)) == (IFF_UP | IFF_RUNNING)) {
            ret = TOPO_SUCCESS;
        }
        break;
    }
    freeifaddrs(ifaddr);
    return ret;
}

/* 网卡是否可用 */
static TopoAddrResult IsNetdevUp(const char* eth)
{
    TOPO_RET_PTR_NULL(eth);

    char master[MAX_NAME_LEN] = {0};
    TopoAddrResult ret = GetBondMasterName(eth, master, sizeof(master));

    if (ret == TOPO_ERR_NOT_FOUND) {
        ret = IsNetdevLinkUp(eth);
        if (ret != TOPO_SUCCESS) {
            TOPO_INFO("IsNetdevUp: eth=%s carrier/operstate not up, ret=%d", eth, ret);
            return ret;
        }
        ret = IsNetdevSelfUp(eth);
        TOPO_INFO("IsNetdevUp: eth=%s self flag ret=%d", eth, ret);
        return ret;
    }
    if (ret != TOPO_SUCCESS) {
        return ret;
    }
    ret = IsNetdevLinkUp(master);
    TOPO_INFO("IsNetdevUp: eth=%s bond master=%s, ret=%d", eth, master, ret);
    return ret;
}

/* HCA 的 device/net 网卡是否可用 */
static TopoAddrResult IsHcaNetdevUp(const char* hca)
{
    char eth[MAX_NAME_LEN] = {0};
    TopoAddrResult ret = GetHcaNetdevName(hca, eth, sizeof(eth));
    if (ret != TOPO_SUCCESS) {
        return ret;
    }
    return IsNetdevUp(eth);
}

/* ports/gids 目录下仅端口号、GID 索引为有效条目，其余名字忽略 */
static TopoAddrResult IsNumericName(const char* name)
{
    if (name == NULL) {
        return TOPO_ERR_PTR;
    }
    if (name[0] == '\0') {
        return TOPO_ERR_NOT_FOUND;
    }
    for (const char* p = name; *p != '\0'; p++) {
        if (*p < '0' || *p > '9') {
            return TOPO_ERR_NOT_FOUND;
        }
    }
    return TOPO_SUCCESS;
}

/* 读取 sysfs GID 文件（IPv6 文本）并解析为地址 */
static TopoAddrResult ReadGidFromFile(const char* gidPath, struct in6_addr* gid)
{
    FILE* fp = fopen(gidPath, "r");
    if (fp == NULL) {
        TOPO_INFO("ReadGidFromFile: cannot open %s, errno=%d(%s)", gidPath, errno, strerror(errno));
        return TOPO_ERR_OPEN_FILE;
    }
    char text[MAX_GID_TEXT_LEN] = {0};
    bool parsed = false;
    if (fgets(text, (int)sizeof(text), fp) != NULL) {
        size_t len = strlen(text);
        while (len > 0 && (text[len - 1] == '\n' || text[len - 1] == '\r')) {
            len--;
            text[len] = '\0';
        }
        parsed = (len > 0) && (inet_pton(AF_INET6, text, gid) == 1);
    }
    (void)fclose(fp);
    if (!parsed) {
        TOPO_INFO("ReadGidFromFile: invalid GID content in %s", gidPath);
        return TOPO_ERR_PARA;
    }
    return TOPO_SUCCESS;
}

/* 全零、环回、链路本地 GID 不可用 */
static bool IsUnusableGid(const struct in6_addr* gid)
{
    if (IN6_IS_ADDR_UNSPECIFIED(gid) || IN6_IS_ADDR_LOOPBACK(gid) || IN6_IS_ADDR_LINKLOCAL(gid)) {
        return true;
    }
    return IN6_IS_ADDR_V4MAPPED(gid) && ((gid->s6_addr32[3] == 0) || (gid->s6_addr[12] == 127));
}

/* 读取 ports/<port>/state，仅 ACTIVE 端口可用 */
static bool IsPortActive(const char* portPath)
{
    char statePath[MAX_PATH_LEN];
    int ret = sprintf_s(statePath, sizeof(statePath), "%s/state", portPath);
    if (ret < 0) {
        TOPO_ERR("IsPortActive: sprintf_s failed for portPath=%s ret=%d", portPath, ret);
        return false;
    }

    FILE* fp = fopen(statePath, "r");
    if (fp == NULL) {
        TOPO_INFO("IsPortActive: cannot open %s, errno=%d(%s)", statePath, errno, strerror(errno));
        return false;
    }

    char text[MAX_STATE_TEXT_LEN] = {0};
    int state = -1;
    if (fgets(text, (int)sizeof(text), fp) != NULL) {
        state = atoi(text);
    }
    (void)fclose(fp);

    if (state != PORT_STATE_ACTIVE) {
        TOPO_INFO("IsPortActive: port not ACTIVE, state=%d, path=%s", state, statePath);
        return false;
    }
    return true;
}

/* 回退路径：HCA 名 → device/net/<eth> → eth 地址 */
static TopoAddrResult HcaToIpByNetDev(const char* hca, NpuNicIp* out)
{
    TOPO_RET_PTR_NULL(hca);
    TOPO_RET_PTR_NULL(out);
    char eth[MAX_NAME_LEN] = {0};
    TopoAddrResult ret = GetHcaNetdevName(hca, eth, sizeof(eth));
    if (ret != TOPO_SUCCESS) {
        TOPO_INFO("HcaToIpByNetDev: no net entry for hca=%s, ret=%d", hca, ret);
        return ret;
    }
    ret = EthToIp(eth, out);
    if (ret != TOPO_SUCCESS) {
        TOPO_INFO("HcaToIpByNetDev: eth=%s not resolved, hca=%s, ret=%d", eth, hca, ret);
    }
    return ret;
}

/* 仅 RoCE v2 类型 GID 可用 */
static TopoAddrResult IsRoceV2Gid(const char* gidsPath, const char* idx)
{
    char typePath[MAX_PATH_LEN];
    int ret = sprintf_s(typePath, sizeof(typePath), "%s/../gid_attrs/types/%s", gidsPath, idx);
    if (ret < 0) {
        TOPO_ERR("IsRoceV2Gid: sprintf_s failed, gidsPath=%s idx=%s ret=%d", gidsPath, idx, ret);
        return TOPO_ERR_INTERNAL;
    }
    FILE* fp = fopen(typePath, "r");
    if (fp == NULL) {
        TOPO_INFO("IsRoceV2Gid: cannot open %s, errno=%d(%s)", typePath, errno, strerror(errno));
        return TOPO_ERR_OPEN_FILE;
    }
    char text[MAX_TYPE_TEXT_LEN] = {0};
    bool isRoceV2 = false;
    if (fgets(text, (int)sizeof(text), fp) != NULL) {
        isRoceV2 = (strstr(text, "RoCE v2") != NULL);
    }
    (void)fclose(fp);
    if (!isRoceV2) {
        return TOPO_ERR_NOT_FOUND;
    }
    return TOPO_SUCCESS;
}

/* 解析单个 GID 写入 out，择优由调用方负责 */
static TopoAddrResult ClassifyGid(const char* gidPath, NpuNicIp* out)
{
    TOPO_RET_PTR_NULL(gidPath);
    TOPO_RET_PTR_NULL(out);
    (void)memset_s(out, sizeof(*out), 0, sizeof(*out));
    struct in6_addr gid;
    TopoAddrResult ret = ReadGidFromFile(gidPath, &gid);
    if (ret != TOPO_SUCCESS) {
        return ret;
    }
    if (IsUnusableGid(&gid)) {
        return TOPO_ERR_NOT_FOUND;
    }
    if (IN6_IS_ADDR_V4MAPPED(&gid)) {
        struct in_addr v4;
        v4.s_addr = gid.s6_addr32[3];
        if (inet_ntop(AF_INET, &v4, out->addr, (socklen_t)sizeof(out->addr)) == NULL) {
            return TOPO_ERR_INTERNAL;
        }
        out->type = NPU_NIC_ADDR_TYPE_IPV4;
        return TOPO_SUCCESS;
    }
    if (inet_ntop(AF_INET6, &gid, out->addr, (socklen_t)sizeof(out->addr)) == NULL) {
        return TOPO_ERR_INTERNAL;
    }
    out->type = NPU_NIC_ADDR_TYPE_IPV6;
    return TOPO_SUCCESS;
}

/* 扫描单个端口的 GID 表：更新 out 中的最优候选（IPv4 优先，其次首个 IPv6） */
static TopoAddrResult ScanPortGids(const char* gidsPath, NpuNicIp* out)
{
    TOPO_RET_PTR_NULL(gidsPath);
    TOPO_RET_PTR_NULL(out);
    DIR* gidsDir = opendir(gidsPath);
    if (gidsDir == NULL) {
        TOPO_INFO("ScanPortGids: cannot open %s, errno=%d(%s)", gidsPath, errno, strerror(errno));
        return TOPO_ERR_NOT_FOUND;
    }

    (void)memset_s(out, sizeof(*out), 0, sizeof(*out));
    out->type = NPU_NIC_ADDR_TYPE_UNKNOWN;
    for (struct dirent* gidEntry = readdir(gidsDir); gidEntry != NULL; gidEntry = readdir(gidsDir)) {
        TopoAddrResult nameRet = IsNumericName(gidEntry->d_name);
        if (nameRet != TOPO_SUCCESS) {
            TOPO_INFO("ScanPortGids: skip non-numeric entry %s, ret=%d", gidEntry->d_name, nameRet);
            continue;
        }
        TopoAddrResult typeRet = IsRoceV2Gid(gidsPath, gidEntry->d_name);
        if (typeRet != TOPO_SUCCESS) {
            TOPO_INFO("ScanPortGids: skip GID %s/%s, type ret=%d", gidsPath, gidEntry->d_name, typeRet);
            continue;
        }
        char gidPath[MAX_PATH_LEN];
        int ret = sprintf_s(gidPath, sizeof(gidPath), "%s/%s", gidsPath, gidEntry->d_name);
        if (ret < 0) {
            TOPO_ERR(
                "ScanPortGids: sprintf_s failed for gidPath, gidsPath=%s idx=%s ret=%d", gidsPath, gidEntry->d_name,
                ret);
            continue;
        }
        NpuNicIp candidate = {0};
        TopoAddrResult classifyRet = ClassifyGid(gidPath, &candidate);
        if (classifyRet != TOPO_SUCCESS) {
            TOPO_INFO("ScanPortGids: skip GID %s, ret=%d", gidPath, classifyRet);
            continue;
        }
        if (candidate.type == NPU_NIC_ADDR_TYPE_IPV4) {
            *out = candidate;
            break;
        }
        if (candidate.type == NPU_NIC_ADDR_TYPE_IPV6 && out->type == NPU_NIC_ADDR_TYPE_UNKNOWN) {
            *out = candidate;
        }
    }
    closedir(gidsDir);
    return TOPO_SUCCESS;
}

/* 按 GID 表（ports/<port>/gids）解析 HCA 的 IP：IPv4 优先，其次首个可用 IPv6 */
static TopoAddrResult HcaToIpByDevGid(const char* hca, NpuNicIp* out)
{
    TOPO_RET_PTR_NULL(hca);
    TOPO_RET_PTR_NULL(out);
    TopoAddrResult netRet = IsHcaNetdevUp(hca);
    if (netRet != TOPO_SUCCESS) {
        TOPO_INFO("HcaToIpByDevGid: netdev not available, skip GID path, hca=%s, ret=%d", hca, netRet);
        return netRet;
    }
    char portsPath[MAX_PATH_LEN];
    int ret = sprintf_s(portsPath, sizeof(portsPath), HCA_PORTS_PATH_TEMPLATE, hca);
    if (ret < 0) {
        TOPO_ERR("HcaToIpByDevGid: sprintf_s failed for hca=%s ret=%d", hca, ret);
        return TOPO_ERR_INTERNAL;
    }

    DIR* portsDir = opendir(portsPath);
    if (portsDir == NULL) {
        TOPO_INFO("HcaToIpByDevGid: cannot open %s, errno=%d(%s)", portsPath, errno, strerror(errno));
        return TOPO_ERR_NOT_FOUND;
    }

    (void)memset_s(out, sizeof(*out), 0, sizeof(*out));
    out->type = NPU_NIC_ADDR_TYPE_UNKNOWN;
    for (struct dirent* portEntry = readdir(portsDir); portEntry != NULL; portEntry = readdir(portsDir)) {
        TopoAddrResult nameRet = IsNumericName(portEntry->d_name);
        if (nameRet != TOPO_SUCCESS) {
            TOPO_INFO("HcaToIpByDevGid: skip non-numeric entry %s, ret=%d", portEntry->d_name, nameRet);
            continue;
        }
        char portPath[MAX_PATH_LEN];
        ret = sprintf_s(portPath, sizeof(portPath), "%s/%s", portsPath, portEntry->d_name);
        if (ret < 0) {
            TOPO_ERR(
                "HcaToIpByDevGid: sprintf_s failed for portPath, hca=%s port=%s ret=%d", hca, portEntry->d_name, ret);
            continue;
        }
        /* 非 ACTIVE 端口 GID 可能残留，跳过 */
        if (!IsPortActive(portPath)) {
            TOPO_INFO("HcaToIpByDevGid: skip non-ACTIVE port, hca=%s port=%s", hca, portEntry->d_name);
            continue;
        }
        char gidsPath[MAX_PATH_LEN];
        ret = sprintf_s(gidsPath, sizeof(gidsPath), "%s/%s/gids", portsPath, portEntry->d_name);
        if (ret < 0) {
            TOPO_ERR(
                "HcaToIpByDevGid: sprintf_s failed for gidsPath, hca=%s port=%s ret=%d", hca, portEntry->d_name, ret);
            continue;
        }
        NpuNicIp portIp = {0};
        TopoAddrResult scanRet = ScanPortGids(gidsPath, &portIp);
        if (scanRet != TOPO_SUCCESS) {
            TOPO_INFO(
                "HcaToIpByDevGid: ScanPortGids unavailable, hca=%s port=%s ret=%d", hca, portEntry->d_name, scanRet);
            continue;
        }
        if (portIp.type == NPU_NIC_ADDR_TYPE_IPV4) {
            *out = portIp;
            break;
        }
        if (portIp.type == NPU_NIC_ADDR_TYPE_IPV6 && out->type == NPU_NIC_ADDR_TYPE_UNKNOWN) {
            *out = portIp;
        }
    }
    closedir(portsDir);

    if (out->type == NPU_NIC_ADDR_TYPE_UNKNOWN) {
        TOPO_INFO("HcaToIpByDevGid: no usable GID under %s", portsPath);
        return TOPO_ERR_NOT_FOUND;
    }
    TOPO_INFO(
        "HcaToIpByDevGid: hca=%s resolved %s %s", hca, out->type == NPU_NIC_ADDR_TYPE_IPV4 ? "ipv4" : "ipv6",
        out->addr);
    return TOPO_SUCCESS;
}

/* 判断 HCA 是否有效 */
static TopoAddrResult CheckHcaValid(const char* name)
{
    TOPO_RET_PTR_NULL(name);
    if (name[0] == '\0' || strlen(name) >= MAX_NAME_LEN) {
        TOPO_ERR("CheckHcaValid: invalid hca name, len=%zu, max=%d", strlen(name), MAX_NAME_LEN);
        return TOPO_ERR_PARA;
    }
    IbvVerbsOps ops;
    if (hal_get_ibv_ops(&ops) != 0) {
        TOPO_ERR("CheckHcaValid: hal_get_ibv_ops failed, hca=%s", name);
        return TOPO_ERR_SYSCALL;
    }
    int numDevices = 0;
    struct ibv_device** deviceList = ops.getDeviceList(&numDevices);
    if (deviceList == NULL) {
        TOPO_WARN("CheckHcaValid: ibv_get_device_list failed, errno=%d(%s)", errno, strerror(errno));
        return TOPO_ERR_SYSCALL;
    }
    TopoAddrResult ret = TOPO_ERR_NOT_FOUND;
    for (int devIdx = 0; devIdx < numDevices; devIdx++) {
        const char* devName = ops.getDeviceName(deviceList[devIdx]);
        if (devName == NULL || devName[0] == '\0') {
            continue;
        }
        if (strlen(devName) >= MAX_NAME_LEN || strcmp(devName, name) != 0) {
            continue;
        }
        /* 找到目标 HCA：open 探测是否可用，成功后立即 close，仅作探测、不持有句柄 */
        struct ibv_context* context = ops.openDevice(deviceList[devIdx]);
        if (context == NULL) {
            TOPO_WARN("CheckHcaValid: ibv_open_device failed, hca=%s, errno=%d(%s)", name, errno, strerror(errno));
            break;
        }
        int closeRet = ops.closeDevice(context);
        if (closeRet != 0) {
            TOPO_WARN("CheckHcaValid: ibv_close_device failed, hca=%s, ret=%d(%s)", name, closeRet, strerror(closeRet));
        }
        ret = TOPO_SUCCESS;
        break;
    }
    ops.freeDeviceList(deviceList);
    return ret;
}

/* 以 HCA 名查 IP：优先按 GID 表解析，GID 路径不可用时回退路径 device/net */
static TopoAddrResult HcaToIp(const char* hca, NpuNicIp* out)
{
    TopoAddrResult ret = HcaToIpByDevGid(hca, out);
    if (ret == TOPO_SUCCESS) {
        return ret;
    }
    TOPO_INFO("HcaToIp: GID path unavailable (ret=%d), fallback to net device path, hca=%s", ret, hca);
    return HcaToIpByNetDev(hca, out);
}

/* 网卡名转 HCA 名 */
static TopoAddrResult GetHcaNameByNicName(const char* nicName, char* hca, size_t hcaSize)
{
    if (GetNetdevHcaName(nicName, hca, hcaSize) == TOPO_SUCCESS) {
        TOPO_INFO("GetHcaNameByNicName: nicName=%s resolved by device/infiniband, hca=%s", nicName, hca);
        return TOPO_SUCCESS;
    }

    /* bond 主口：自身无 infiniband，尝试从成员口反查 */
    if (FindBondMemberHca(nicName, hca, hcaSize) == TOPO_SUCCESS) {
        TOPO_INFO("GetHcaNameByNicName: nicName=%s resolved by bond member, hca=%s", nicName, hca);
        return TOPO_SUCCESS;
    }

    int ret = strcpy_s(hca, hcaSize, nicName);
    if (ret != 0) {
        TOPO_ERR("GetHcaNameByNicName: strcpy_s failed, nicName=%s ret=%d", nicName, ret);
        return TOPO_ERR_INTERNAL;
    }
    TOPO_INFO("GetHcaNameByNicName: nicName=%s treated as HCA name", nicName);
    return TOPO_SUCCESS;
}

/* name 可能是 eth 名或 HCA 名：先统一转成 HCA 名并校验可用性，再做 IP 解析 */
static TopoAddrResult NameToIp(const char* name, NpuNicIp* out)
{
    char hca[MAX_NAME_LEN] = {0};
    TopoAddrResult ret = GetHcaNameByNicName(name, hca, sizeof(hca));
    if (ret != TOPO_SUCCESS) {
        TOPO_WARN("NameToIp: get HCA name failed for %s, ret=%d", name, ret);
        return ret;
    }
    ret = CheckHcaValid(hca);
    if (ret != TOPO_SUCCESS) {
        TOPO_WARN("NameToIp: HCA %s not valid, ret=%d", hca, ret);
        return ret;
    }
    if (EthToIp(name, out) == TOPO_SUCCESS) {
        return TOPO_SUCCESS;
    }
    ret = HcaToIp(hca, out);
    if (ret != TOPO_SUCCESS) {
        TOPO_WARN("NameToIp: cannot resolve IP for %s (eth+HCA)", name);
    }
    return ret;
}

/* ─── 打印 NPU-NIC 亲和关系（NIC 名 + IP） ─── */

static void LogAffinityInfo(const AffinityInfo* info, const NpuNicIp nicIps[MAX_HCA_COUNT])
{
    unsigned int nicCnt = info->nicCount;
    if (nicCnt > MAX_HCA_COUNT) {
        nicCnt = MAX_HCA_COUNT;
    }
    for (int npuId = 0; npuId < (int)MAX_NPU_COUNT; npuId++) {
        for (unsigned int nicIdx = 0; nicIdx < nicCnt; nicIdx++) {
            if (info->affined[npuId][nicIdx]) {
                TOPO_INFO(
                    "[affinity] NPU%d <- %s(%s)", npuId, info->nicNames[nicIdx],
                    (nicIps[nicIdx].addr[0] != '\0') ? nicIps[nicIdx].addr : "?");
            }
        }
    }
}

/* 解析各 NIC 的 IP 并标记是否可用，再按亲和关系为指定 NPU 分配 IP */

static TopoAddrResult SelectNpuRoceIp(int npuId, const AffinityInfo* info, NpuNicIp* out)
{
    unsigned int nicCnt = info->nicCount;
    if (nicCnt > MAX_HCA_COUNT) {
        nicCnt = MAX_HCA_COUNT;
    }

    NpuNicIp nicIps[MAX_HCA_COUNT];
    (void)memset_s(nicIps, sizeof(nicIps), 0, sizeof(nicIps));
    bool nicValid[MAX_HCA_COUNT] = {false};
    for (unsigned int i = 0; i < nicCnt; i++) {
        if (NameToIp(info->nicNames[i], &nicIps[i]) == TOPO_SUCCESS) {
            nicValid[i] = true;
        }
    }
    LogAffinityInfo(info, nicIps);
    return DispatchIpsByAffinityGroup(npuId, info, nicValid, nicIps, out);
}

/* ─── 对外接口 ─── */

static bool HasAnyAffinity(const AffinityInfo* info)
{
    unsigned int nicCnt = info->nicCount;
    if (nicCnt > MAX_HCA_COUNT) {
        nicCnt = MAX_HCA_COUNT;
    }
    for (unsigned int npuId = 0; npuId < MAX_NPU_COUNT; npuId++) {
        for (unsigned int nicIdx = 0; nicIdx < nicCnt; nicIdx++) {
            if (info->affined[npuId][nicIdx]) {
                return true;
            }
        }
    }
    return false;
}

/* 建立 NPU×NIC 亲和关系：优先解析 XML，
   XML 不可用（文件缺失/解析失败/无 NIC）或解析结果无任何亲和时回退到驱动 topo 接口 */
static TopoAddrResult BuildAffinity(AffinityInfo* info)
{
    if (info == NULL) {
        TOPO_ERR("BuildAffinity: invalid argument (info=%p)", info);
        return TOPO_ERR_PARA;
    }
    TopoAddrResult ret = ParseXml(info);
    if (ret == TOPO_SUCCESS && HasAnyAffinity(info)) {
        return TOPO_SUCCESS;
    }
    if (ret == TOPO_SUCCESS) {
        TOPO_INFO("BuildAffinity: XML parsed but no affinity, fallback to driver topo interface");
    } else {
        TOPO_INFO("BuildAffinity: XML unavailable (ret=%d), fallback to driver topo interface", ret);
    }
    return BuildAffinityFromDriver(info);
}

TopoAddrResult GetRoceIpFromXml(int npuId, NpuNicIp* out)
{
    if (out == NULL || npuId < 0) {
        TOPO_ERR("GetRoceIpFromXml: invalid params (out=%p, npuId=%d)", out, npuId);
        return TOPO_ERR_PARA;
    }

    AffinityInfo info;
    (void)memset_s(&info, sizeof(info), 0, sizeof(info));
    TopoAddrResult ret = BuildAffinity(&info);
    if (ret != TOPO_SUCCESS) {
        return ret;
    }

    /* 在亲和且地址可解析的 NIC 中为当前 NPU 选出 RoCE IP 及地址类型 */
    (void)memset_s(out, sizeof(*out), 0, sizeof(*out));
    return SelectNpuRoceIp(npuId, &info, out);
}
