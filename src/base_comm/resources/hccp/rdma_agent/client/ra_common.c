/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <stdbool.h>
#include <errno.h>
#include "securec.h"
#include "hccp_opcode.h"
#include "user_log.h"
#include "config_log.h"
#include "hccp.h"
#include "hccp_common.h"
#include "ra_client_host.h"
#include "ra.h"
#include "ra_peer.h"
#include "ra_hdc.h"
#include "ra_hdc_rdma.h"
#include "ra_rs_err.h"
#include "ra_rs_comm.h"

typedef struct {
    int code;
    const char *desc;
} RaErrcodeOverride;

static const RaErrcodeOverride gRaErrcodeOverrideList[] = {
    {0, "success"},
    {HCCP_ELINKDOWN, "init: physical port link down"},
};

static const char * const gRaModuleNameList[MODULE_NUM] = {
    "init",
    "rma",
    "socket",
    "other",
};

/* errno 编码与描述单一来源；不用 strerror（确定性/线程安全） */
const struct ErrcodeInfo gErrcodeInfoList[HCCP_ERRNO_INFO_NUM] = {
    {-EPERM, TYPE_CODE_OR_ENV_ERR, 0, "operation not permitted"},
    {-EAGAIN, TYPE_CODE_OR_ENV_ERR, 1, "try again"},
    {-EACCES, TYPE_CODE_OR_ENV_ERR, 2, "permission denied"},
    {-EINVAL, TYPE_CODE_OR_ENV_ERR, 3, "invalid argument"},
    {-ESYSFUNC, TYPE_CODE_OR_ENV_ERR, 4, "system function error"},
    {-EADDRINUSE, TYPE_CODE_OR_ENV_ERR, 5, "address already in use"},
    {-EADDRNOTAVAIL, TYPE_CODE_OR_ENV_ERR, 6, "address not available"},
    {-ESOCKCLOSED, TYPE_CODE_OR_ENV_ERR, 7, "socket has been closed"},
    {-EUSERS, TYPE_CODE_OR_ENV_ERR, 8, "too many users"},
    {-ENOENT, TYPE_CODE_MATCH_ENV_ERR, 0, "no such file or directory"},
    {-ESRCH, TYPE_CODE_MATCH_ENV_ERR, 1, "no such process"},
    {-ENODEV, TYPE_CODE_MATCH_ENV_ERR, 2, "device not exist"},
    {-ENOSPC, TYPE_CODE_MATCH_ENV_ERR, 3, "no space left on device"},
    {-EPROTONOSUPPORT, TYPE_CODE_MATCH_ENV_ERR, 4, "protocol not supported"},
    {-EFILEOPER, TYPE_CODE_MATCH_ENV_ERR, 5, "file operation error"},
    {-ENOSR, TYPE_CODE_MATCH_ENV_ERR, 6, "out of stream resources"},
    {-ENOMEM, TYPE_SERVICE_ERR, 0, "out of memory"},
    {-EFAULT, TYPE_SERVICE_ERR, 1, "bad address"},
    {-EEXIST, TYPE_SERVICE_ERR, 2, "file exists"},
    {-EPIPE, TYPE_SERVICE_ERR, 3, "broken pipe"},
    {-ENOLINK, TYPE_SERVICE_ERR, 4, "link has been severed"},
    {-ENETUNREACH, TYPE_SERVICE_ERR, 5, "network is unreachable"},
    {-ESAFEFUNC, TYPE_SERVICE_ERR, 6, "security function error"},
    {-EDEFAULT, TYPE_SERVICE_ERR, 7, "default error"},
    {-EINVALIDIP, TYPE_SERVICE_ERR, 8, "invalid ip"},
    {-EOPENSRC, TYPE_INTERNAL_ERR, 1, "open source error"},
    {-ENOTSUPP, TYPE_INTERNAL_ERR, 2, "operation not supported"},
};

static const char *RaGetErrnoDesc(int origErrcode)
{
    unsigned int num = sizeof(gErrcodeInfoList) / sizeof(gErrcodeInfoList[0]);
    unsigned int i;

    for (i = 0; i < num; i++) {
        if (origErrcode == gErrcodeInfoList[i].origErrcode) {
            return gErrcodeInfoList[i].desc;
        }
    }
    return NULL;
}

static const char *RaDecodeConvergedCode(int errorCode)
{
    unsigned int num = sizeof(gErrcodeInfoList) / sizeof(gErrcodeInfoList[0]);
    int module = (errorCode % HCCP_MODULE_ID_DIGIT) / HCCP_MODULE_DIGIT;
    static __thread char errStr[RA_ERR_STR_LEN] = {0};
    int moduleErrcode = errorCode % HCCP_MODULE_DIGIT;
    int errType = errorCode / HCCP_ERRTYPE_DIGIT;
    const char *errnoDesc;
    unsigned int i;

    if (errorCode < HCCP_ERRTYPE_DIGIT || (errorCode / HCCP_MODULE_ID_DIGIT) % HCCP_MODULE_DIGIT != HCCP_MODULE_ID ||
        module < 0 || module >= (int)(sizeof(gRaModuleNameList) / sizeof(gRaModuleNameList[0]))) {
        return NULL;
    }

    for (i = 0; i < num; i++) {
        if (errType == gErrcodeInfoList[i].errType && moduleErrcode == gErrcodeInfoList[i].moduleErrcode) {
            errnoDesc = gErrcodeInfoList[i].desc;
            if (errnoDesc == NULL) {
                return NULL;
            }
            (void)sprintf_s(errStr, sizeof(errStr), "%s: %s", gRaModuleNameList[module], errnoDesc);
            return errStr;
        }
    }
    /* 结构合法但未登记的组合：按模块打印 internal error */
    (void)sprintf_s(errStr, sizeof(errStr), "%s: internal error", gRaModuleNameList[module]);
    return errStr;
}

HCCP_ATTRI_VISI_DEF const char *RaGetErrorString(int errorCode)
{
    unsigned int num = sizeof(gRaErrcodeOverrideList) / sizeof(gRaErrcodeOverrideList[0]);
    const char *decoded;
    unsigned int i;

    for (i = 0; i < num; i++) {
        if (errorCode == gRaErrcodeOverrideList[i].code) {
            return gRaErrcodeOverrideList[i].desc;
        }
    }
    if (errorCode < 0) {
        decoded = RaGetErrnoDesc(errorCode);
        if (decoded != NULL) {
            return decoded;
        }
    }
    decoded = RaDecodeConvergedCode(errorCode);
    if (decoded != NULL) {
        return decoded;
    }
    return "unknown error";
}

int ConverReturnCode(enum ModuleType module, int erroCode)
{
    int ret = CONVER_ERROR_CODE(module, DEFAULT_ERRCODE_TYPE, DEFAULT_MODULE_ERRCODE);
    unsigned int num = sizeof(gErrcodeInfoList) / sizeof(gErrcodeInfoList[0]);
    unsigned int i;

    if (erroCode == 0) {
        return 0;
    }

    if (erroCode / HCCP_ERRTYPE_DIGIT) { /* ACL error codes are transparently transmitted */
        return erroCode;
    }

    for (i = 0; i < num; i++) {
        if (erroCode == gErrcodeInfoList[i].origErrcode) {
            ret = CONVER_ERROR_CODE(module, gErrcodeInfoList[i].errType, gErrcodeInfoList[i].moduleErrcode);
            break;
        }
    }

    if (erroCode != -EAGAIN) { // 防止刷屏
        hccp_info_others("ConverReturnCode: orig_errcode[%d] curr_errcode[%d]", erroCode, ret);
    }
    return ret;
}

/* rdma ops for ra_restore_snapshot: The use of RDMA-lite related interfaces is prohibited. */
static struct RaRdmaOps gRaRestoreRdmaOps = {
    .raRdevDeinit = RaHdcRdevRestoreDeinit,
    .raQpDestroy = RaHdcQpDestroy,
    .raDeregisterMr = RaHdcTypicalMrDereg,
};

HCCP_ATTRI_VISI_DEF int RaGetTlsEnable(struct RaInfo *info, bool *tlsEnable)
{
    int ret;

    CHK_PRT_RETURN(info == NULL || tlsEnable == NULL, hccp_err("[get][tls_enable]info or tls_enable is NULL"),
        ConverReturnCode(OTHERS, -EINVAL));
    CHK_PRT_RETURN(info->phyId >= RA_MAX_PHY_ID_NUM,
        hccp_err("[get][tls_enable]phyId(%u) must be smaller than %u", info->phyId, RA_MAX_PHY_ID_NUM),
        ConverReturnCode(OTHERS, -EINVAL));

    hccp_run_info("Input parameters: phyId[%u], nicPosition:[%d]", info->phyId, info->mode);
    if (info->mode == NETWORK_PEER_ONLINE) {
        ret = RaPeerGetTlsEnable(info->phyId, tlsEnable);
    } else if (info->mode == NETWORK_OFFLINE) {
        ret = RaHdcGetTlsEnable(info->phyId, tlsEnable);
    } else {
        hccp_err("[get][tls_enable]do not support mode(%d) phyId(%u)", info->mode, info->phyId);
        return ConverReturnCode(OTHERS, -ENOTSUPP);
    }
    return ConverReturnCode(OTHERS, ret);
}

HCCP_ATTRI_VISI_DEF int RaSaveSnapshot(struct RaInfo *info, enum SaveSnapshotAction action)
{
    struct RaRdmaHandle *rdmaHandle = NULL;
    int ret;

    CHK_PRT_RETURN(info == NULL, hccp_err("[save][snapshot]info is NULL"), ConverReturnCode(OTHERS, -EINVAL));
    CHK_PRT_RETURN(action < SAVE_SNAPSHOT_ACTION_PRE_PROCESSING || action >= SAVE_SNAPSHOT_ACTION_MAX,
        hccp_err("[save][snapshot]invalid action(%d)", action), ConverReturnCode(OTHERS, -EINVAL));

    hccp_run_info("Input parameters: phyId[%u], nicPosition:[%d], action:[%d]", info->phyId, info->mode, action);
    if (info->mode == NETWORK_PEER_ONLINE) {
        return 0;
    } else if (info->mode == NETWORK_OFFLINE) {
        ret = RaRdevGetHandle(info->phyId, (void **)&rdmaHandle);
        CHK_PRT_RETURN(ret != 0 && ret != -ENODEV, hccp_err("[save][snapshot]ra_rdev_get_handle failed, ret[%d]", ret),
            ConverReturnCode(OTHERS, ret));
        ret = RaHdcRdmaSaveSnapshot(rdmaHandle, action);
        CHK_PRT_RETURN(ret != 0, hccp_err("[save][snapshot]ra_hdc_rdma_save_snapshot failed, ret[%d]", ret),
            ConverReturnCode(OTHERS, ret));

        ret = RaHdcSaveSnapshot(info->phyId, action);
        CHK_PRT_RETURN(ret != 0, hccp_err("[save][snapshot]ra_hdc_save_snapshot failed, ret[%d]", ret),
            ConverReturnCode(OTHERS, ret));
    } else {
        hccp_err("[save][snapshot]do not support mode[%d] phyId[%u]", info->mode, info->phyId);
        return ConverReturnCode(OTHERS, -ENOTSUPP);
    }

    return ConverReturnCode(OTHERS, ret);
}

HCCP_ATTRI_VISI_DEF int RaRestoreSnapshot(struct RaInfo *info)
{
    struct RaRdmaHandle *rdmaHandle = NULL;
    int ret = 0;

    CHK_PRT_RETURN(info == NULL, hccp_err("[restore][snapshot]info is NULL"), ConverReturnCode(OTHERS, -EINVAL));

    hccp_run_info("Input parameters: phyId[%u], nicPosition:[%d]", info->phyId, info->mode);
    if (info->mode == NETWORK_PEER_ONLINE) {
        return 0;
    } else if (info->mode == NETWORK_OFFLINE) {
        ret = RaRdevGetHandle(info->phyId, (void **)&rdmaHandle);
        CHK_PRT_RETURN(ret != 0 && ret != -ENODEV,
            hccp_err("[restore][snapshot]ra_rdev_get_handle failed, ret[%d]", ret), ConverReturnCode(OTHERS, ret));
        ret = RaHdcRdmaRestoreSnapshot(rdmaHandle, &gRaRestoreRdmaOps);
        CHK_PRT_RETURN(ret != 0, hccp_err("[restore][snapshot]ra_hdc_rdma_restore_snapshot failed, ret[%d]", ret),
            ConverReturnCode(OTHERS, ret));

        ret = RaHdcRestoreSnapshot(info->phyId);
        CHK_PRT_RETURN(ret != 0, hccp_err("[restore][snapshot]ra_hdc_restore_snapshot failed, ret[%d]", ret),
            ConverReturnCode(OTHERS, ret));
    } else {
        hccp_err("[restore][snapshot]do not support mode[%d] phyId[%u]", info->mode, info->phyId);
        return ConverReturnCode(OTHERS, -ENOTSUPP);
    }

    return ConverReturnCode(OTHERS, ret);
}

HCCP_ATTRI_VISI_DEF int RaGetHccnCfg(struct RaInfo *info, enum HccnCfgKey key, char *value, unsigned int *valueLen)
{
    int ret;

    CHK_PRT_RETURN(info == NULL || value == NULL || valueLen == NULL,
        hccp_err("[get][hccn_cfg]info or value or value_len is NULL"), ConverReturnCode(OTHERS, -EINVAL));
    CHK_PRT_RETURN(*valueLen < HCCN_CFG_MSG_DATA_LEN,
        hccp_err("[get][hccn_cfg] failed, valueLen[%d] < min_len[%d]", *valueLen, HCCN_CFG_MSG_DATA_LEN),
        ConverReturnCode(OTHERS, -EINVAL));
    CHK_PRT_RETURN(info->phyId >= RA_MAX_PHY_ID_NUM,
        hccp_err("[get][hccn_cfg]phyId(%u) must be smaller than %u", info->phyId, RA_MAX_PHY_ID_NUM),
        ConverReturnCode(OTHERS, -EINVAL));

    hccp_run_info("Input parameters: phyId[%u], nicPosition:[%d], hccn_cfg_key[%d]", info->phyId, info->mode, key);
    if (info->mode == NETWORK_PEER_ONLINE) {
        ret = RaPeerGetHccnCfg(info, key, value, valueLen);
    } else if (info->mode == NETWORK_OFFLINE) {
        ret = RaHdcGetHccnCfg(info->phyId, key, value, valueLen);
    } else {
        hccp_err("[get][hccn_cfg]do not support mode(%d) phyId(%u)", info->mode, info->phyId);
        return ConverReturnCode(OTHERS, -ENOTSUPP);
    }
    if (ret != 0) {
        hccp_err("[get][hccn_cfg] failed, mode[%d], phyId[%u], ret[%d]", info->mode, info->phyId, ret);
    }

    return ConverReturnCode(OTHERS, ret);
}

HCCP_ATTRI_VISI_DEF int RaGetSecRandom(struct RaInfo *info, u32 *value)
{
    int ret;

    CHK_PRT_RETURN(info == NULL || value == NULL, hccp_err("[get][sec_random]info or value is NULL"),
        ConverReturnCode(OTHERS, -EINVAL));
    hccp_run_info("Input parameters: phy_id[%u], nic_position:[%d]", info->phyId, info->mode);

    ret = RaPeerGetSecRandom(value);
    if (ret != 0 && info->mode == NETWORK_OFFLINE) {
        CHK_PRT_RETURN(info->phyId >= RA_MAX_PHY_ID_NUM,
            hccp_err("[get][sec_random]phy_id(%u) must be smaller than %u", info->phyId, RA_MAX_PHY_ID_NUM),
            ConverReturnCode(OTHERS, -EINVAL));
        ret = RaHdcGetSecRandom(info->phyId, value);
    } else if (ret != 0 && info->mode != NETWORK_OFFLINE) {
        hccp_err("[get][sec_random] failed, mode[%u], ret[%d]", info->mode, ret);
    }

    return ConverReturnCode(OTHERS, ret);
}

HCCP_ATTRI_VISI_DEF bool RaHasCapability(struct RaInfo *info, unsigned int capability)
{
    CHK_PRT_RETURN(info == NULL, hccp_warn_rma("info is NULL"), false);
    CHK_PRT_RETURN(info->phyId >= RA_MAX_PHY_ID_NUM,
        hccp_warn_rma("phy_id(%u) must be smaller than %u", info->phyId, RA_MAX_PHY_ID_NUM), false);
    CHK_PRT_RETURN(info->mode != NETWORK_OFFLINE, hccp_warn_rma("mode:%u not support", info->mode), false);

    return RaHdcHasCapability(info->phyId, capability);
}
